# SPDX-License-Identifier: MIT
"""FlashAttention-2 backward kernel in Triton (recompute-P, LSE-only, causal + GQA).

Trades O(S^2) attention matrix storage for on-the-fly Q*K^T recomputation using
the O(S) log-sum-exp vector LSE = m + log(l) saved during forward:
    Delta_i = sum_d O[i, d] * dO[i, d]
    P_ij    = exp(S_ij - LSE_i)
    dS_ij   = P_ij * (dP_ij - Delta_i),  dP = dO @ V^T
    dV      = P^T @ dO,   dQ = scale * dS @ K,   dK = scale * dS^T @ Q

Parallelization (deterministic, zero atomics):
  - dK/dV kernel: grid = (cdiv(S, BN), B * Hkv); accumulates across GQA group in
    registers and writes back once.
  - dQ kernel:    grid = (cdiv(S, BM), B * Hq); streams K/V blocks symmetrically.
"""

import torch
import triton
import triton.language as tl


# -----------------------------------------------------------------------------
# 1. Preprocess: Delta_i = sum_d O[i, d] * dO[i, d]
# -----------------------------------------------------------------------------
@triton.jit
def _fa2_bwd_preprocess_kernel(
    O, dO, Delta,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_dob, stride_doh, stride_dom, stride_dod,
    n_ctx,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NUM_Q_HEADS
    hq = pid_bh % NUM_Q_HEADS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < n_ctx

    o_ptrs = (O + b * stride_ob + hq * stride_oh
              + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od)
    do_ptrs = (dO + b * stride_dob + hq * stride_doh
               + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod)
    o = tl.load(o_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + pid_bh * n_ctx + offs_m, delta, mask=mask_m)


# -----------------------------------------------------------------------------
# 2. dK / dV: one program per (b, hkv, N-tile), lock-free GQA accumulation
# -----------------------------------------------------------------------------
@triton.jit
def _fa2_bwd_dkdv_kernel(
    Q, K, V, dO, LSE, Delta, dK, dV,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_lb, stride_lh,
    n_ctx,
    NUM_Q_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    b = pid_bhkv // (NUM_Q_HEADS // GQA_GROUP)
    hkv = pid_bhkv % (NUM_Q_HEADS // GQA_GROUP)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < n_ctx

    # Keep K/V tile resident in registers across all query blocks and GQA heads.
    k_ptrs = (K + b * stride_kb + hkv * stride_kh
              + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd)
    v_ptrs = (V + b * stride_vb + hkv * stride_vh
              + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd)
    k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
    v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    # Causal lower bound: this N-tile is only visible to rows m >= pid_n * BLOCK_N.
    lo_m = 0
    if IS_CAUSAL:
        lo_m = (pid_n * BLOCK_N) // BLOCK_M

    for g in range(GQA_GROUP):
        hq = hkv * GQA_GROUP + g
        for blk_m in range(lo_m, tl.cdiv(n_ctx, BLOCK_M)):
            offs_m = blk_m * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < n_ctx

            q_ptrs = (Q + b * stride_qb + hq * stride_qh
                      + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
            do_ptrs = (dO + b * stride_dob + hq * stride_doh
                       + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod)
            q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
            do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE + b * stride_lb + hq * stride_lh + offs_m,
                          mask=mask_m, other=0.0)
            delta = tl.load(Delta + b * stride_lb + hq * stride_lh + offs_m,
                            mask=mask_m, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale

            # Mask both row and column bounds so padded rows get -inf -> p = 0.
            valid = mask_m[:, None] & mask_n[None, :]
            if IS_CAUSAL:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            qk = tl.where(valid, qk, float("-inf"))

            p = tl.exp(qk - lse[:, None])
            dp = tl.dot(do, tl.trans(v))

            ds = p * (dp - delta[:, None])
            ds = ds.to(K.dtype.element_ty)

            dv += tl.dot(tl.trans(p.to(V.dtype.element_ty)), do)
            # Chain rule: s = sm_scale * (q @ k^T) requires multiplying ds^T @ q by sm_scale.
            dk += sm_scale * tl.dot(tl.trans(ds), q)

    dk_ptrs = (dK + b * stride_dkb + hkv * stride_dkh
               + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd)
    dv_ptrs = (dV + b * stride_dvb + hkv * stride_dvh
               + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd)
    tl.store(dk_ptrs, dk.to(dK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(dv_ptrs, dv.to(dV.dtype.element_ty), mask=mask_n[:, None])


# -----------------------------------------------------------------------------
# 3. dQ: symmetric pass streaming K/V blocks per (b, hq, M-tile)
# -----------------------------------------------------------------------------
@triton.jit
def _fa2_bwd_dq_kernel(
    Q, K, V, dO, LSE, Delta, dQ,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    stride_lb, stride_lh,
    n_ctx,
    NUM_Q_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NUM_Q_HEADS
    hq = pid_bh % NUM_Q_HEADS
    hkv = hq // GQA_GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < n_ctx

    q_ptrs = (Q + b * stride_qb + hq * stride_qh
              + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
    do_ptrs = (dO + b * stride_dob + hq * stride_doh
               + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod)
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
    do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
    lse = tl.load(LSE + b * stride_lb + hq * stride_lh + offs_m, mask=mask_m, other=0.0)
    delta = tl.load(Delta + b * stride_lb + hq * stride_lh + offs_m, mask=mask_m, other=0.0)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, n_ctx) if IS_CAUSAL else n_ctx

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_ctx

        k_ptrs = (K + b * stride_kb + hkv * stride_kh
                  + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd)
        v_ptrs = (V + b * stride_vb + hkv * stride_vh
                  + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd)
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        valid = mask_m[:, None] & mask_n[None, :]
        if IS_CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        qk = tl.where(valid, qk, float("-inf"))

        p = tl.exp(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(K.dtype.element_ty)

        dq += sm_scale * tl.dot(ds, k)

    dq_ptrs = (dQ + b * stride_dqb + hq * stride_dqh
               + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd)
    tl.store(dq_ptrs, dq.to(dQ.dtype.element_ty), mask=mask_m[:, None])


def fa2_backward(q, k, v, o, do, lse, causal=True, sm_scale=None,
                 block_m=64, block_n=64, num_warps=4, num_stages=2):
    """FlashAttention-2 backward wrapper returning (dq, dk, dv).

    Requires contiguous inputs and lse from `fa2_forward(..., return_lse=True)`.
    Recomputes attention probabilities on the fly to maintain O(S * D) HBM traffic.
    """
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    assert Hq % Hkv == 0 and D in (64, 128) and q.is_cuda
    if sm_scale is None:
        sm_scale = D ** -0.5
    for t in (q, k, v, o, do):
        assert t.is_contiguous(), "fa2_backward requires contiguous input tensors"

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    delta = torch.empty(B, Hq, S, device=q.device, dtype=torch.float32)

    grid_pre = (triton.cdiv(S, 128), B * Hq)
    _fa2_bwd_preprocess_kernel[grid_pre](
        o, do, delta,
        *o.stride(), *do.stride(), S,
        NUM_Q_HEADS=Hq, HEAD_DIM=D, BLOCK_M=128,
        num_warps=4,
    )

    grid_kv = (triton.cdiv(S, block_n), B * Hkv)
    _fa2_bwd_dkdv_kernel[grid_kv](
        q, k, v, do, lse, delta, dk, dv, sm_scale,
        *q.stride(), *k.stride(), *v.stride(), *do.stride(),
        *dk.stride(), *dv.stride(), lse.stride(0), lse.stride(1), S,
        NUM_Q_HEADS=Hq, GQA_GROUP=Hq // Hkv, HEAD_DIM=D,
        BLOCK_M=block_m, BLOCK_N=block_n, IS_CAUSAL=causal,
        num_warps=num_warps, num_stages=num_stages,
    )

    grid_q = (triton.cdiv(S, block_m), B * Hq)
    _fa2_bwd_dq_kernel[grid_q](
        q, k, v, do, lse, delta, dq, sm_scale,
        *q.stride(), *k.stride(), *v.stride(), *do.stride(),
        *dq.stride(), lse.stride(0), lse.stride(1), S,
        NUM_Q_HEADS=Hq, GQA_GROUP=Hq // Hkv, HEAD_DIM=D,
        BLOCK_M=block_m, BLOCK_N=block_n, IS_CAUSAL=causal,
        num_warps=num_warps, num_stages=num_stages,
    )
    return dq, dk, dv
