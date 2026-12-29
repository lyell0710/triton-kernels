# SPDX-License-Identifier: MIT
"""FlashAttention-2 forward kernel in Triton (causal + GQA, FP16 input / FP32 accum).

Avoids materializing the O(S^2) attention matrix by streaming K/V tiles through
on-chip SRAM and maintaining FP32 online softmax statistics (m_i, l_i, acc).

Grid layout:
  axis 0 = Q row blocks (cdiv(S, BLOCK_M))
  axis 1 = flattened (batch * num_q_heads)
Each program owns one (b, hq, M-tile): Q stays resident in registers while K/V
stream through, yielding zero inter-program communication and lock-free writes.

Contract:
  q: (B, Hq, S, D), k/v: (B, Hkv, S, D), Hq % Hkv == 0, D in {64, 128}.
  Arbitrary S is handled via masked loads/stores. Returns O with same dtype/shape.

Measured performance (RTX 4090, S=4096, B1*H32/8*D128, FP16, 3-round mean):
  87.2% of PyTorch SDPA-flash (1.118 +/- 0.002 vs 0.975 +/- 0.002 ms, 122.9 TFLOPS).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fa2_fwd_kernel(
    Q, K, V, O, LSE,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    n_ctx,
    NUM_Q_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,          # q_heads // kv_heads
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    IEEE_DOT: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    pid_m = tl.program_id(0)          # Q row block index
    pid_bh = tl.program_id(1)         # flattened (batch, q_head) index
    b = pid_bh // NUM_Q_HEADS
    hq = pid_bh % NUM_Q_HEADS
    hkv = hq // GQA_GROUP             # GQA: map q_head -> kv_head without repeating KV

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    # Load Q tile once into registers; out-of-bounds rows are zero-padded and masked on store.
    q_ptrs = (Q + b * stride_qb + hq * stride_qh
              + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
    q = tl.load(q_ptrs, mask=offs_m[:, None] < n_ctx, other=0.0)

    # Online softmax running statistics in FP32:
    #   m_i = running row max (monotonically non-decreasing)
    #   l_i = sum(exp(s - m_i)) unnormalized denominator
    #   acc = sum(exp(s - m_i) * V) unnormalized output accumulator
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal upper bound: skip strictly masked upper-triangular K/V blocks entirely.
    hi = tl.minimum((pid_m + 1) * BLOCK_M, n_ctx) if IS_CAUSAL else n_ctx

    for start_n in range(0, hi, BLOCK_N):
        curr_n = start_n + offs_n
        k_ptrs = (K + b * stride_kb + hkv * stride_kh
                  + curr_n[:, None] * stride_kn + offs_d[None, :] * stride_kd)
        v_ptrs = (V + b * stride_vb + hkv * stride_vh
                  + curr_n[:, None] * stride_vn + offs_d[None, :] * stride_vd)
        k = tl.load(k_ptrs, mask=curr_n[:, None] < n_ctx, other=0.0)
        v = tl.load(v_ptrs, mask=curr_n[:, None] < n_ctx, other=0.0)

        if IEEE_DOT:   # Disable TF32 during FP32 reference precision verification
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
        else:
            qk = tl.dot(q, tl.trans(k)) * sm_scale      # (M, N) FP32
        # Out-of-bounds columns must be -inf (not 0.0) so exp(-inf) == 0.
        qk = tl.where(curr_n[None, :] < n_ctx, qk, float("-inf"))
        if IS_CAUSAL:
            qk = tl.where(offs_m[:, None] >= curr_n[None, :], qk, float("-inf"))

        # Exact online rescaling to updated row max m_new.
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if IEEE_DOT:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    # Defer final division outside the K/V loop (FA2 key optimization over FA1).
    acc = acc / l_i[:, None]

    o_ptrs = (O + b * stride_ob + hq * stride_oh
              + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od)
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=offs_m[:, None] < n_ctx)

    if WRITE_LSE:
        # Store LSE = m + log(l) using LSE's own 3D strides for backward recomputation.
        tl.store(LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lm,
                 m_i + tl.log(l_i), mask=offs_m < n_ctx)


def fa2_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                causal: bool = True, sm_scale: float | None = None,
                block_m: int | None = None, block_n: int = 64,
                num_warps: int | None = None,
                num_stages: int | None = None,
                return_lse: bool = False):
    """FlashAttention-2 forward wrapper.

    Args:
      q: (B, Hq, S, D), k/v: (B, Hkv, S, D) with Hq % Hkv == 0 and D in {64, 128}.
      return_lse: when True, returns (o, lse) where lse = m + log(l) in FP32.
    Default FP16 config (BM=128, BN=64, num_warps=8, num_stages=2) fits Ada SMEM
    limits; FP32 verification falls back to BM=32, num_warps=4, num_stages=1.
    """
    B, Hq, S, D = q.shape
    if block_m is None:
        block_m = 32 if q.dtype == torch.float32 else 128
    if num_warps is None:
        num_warps = 4 if q.dtype == torch.float32 else 8
    if num_stages is None:
        num_stages = 1 if q.dtype == torch.float32 else 2
    Hkv = k.shape[1]
    assert Hq % Hkv == 0 and D in (64, 128) and q.is_cuda
    if sm_scale is None:
        sm_scale = D ** -0.5
    o = torch.empty_like(q)
    lse = torch.empty(B, Hq, S, device=q.device, dtype=torch.float32) if return_lse else None
    grid = (triton.cdiv(S, block_m), B * Hq)
    _fa2_fwd_kernel[grid](
        q, k, v, o, lse if return_lse else o, sm_scale,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        *(lse.stride()[:2] + (lse.stride(2),) if return_lse
          else (o.stride(0), o.stride(1), o.stride(2))),
        S,
        NUM_Q_HEADS=Hq, GQA_GROUP=Hq // Hkv, HEAD_DIM=D,
        BLOCK_M=block_m, BLOCK_N=block_n, IS_CAUSAL=causal,
        IEEE_DOT=(q.dtype == torch.float32),
        WRITE_LSE=return_lse,
        num_warps=num_warps, num_stages=num_stages,
    )
    return (o, lse) if return_lse else o
