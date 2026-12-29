# SPDX-License-Identifier: MIT
"""Full Fused MoE FFN Layer (Permute -> Fused Gate+Up SwiGLU -> Down -> Unpermute).

Contract & Scope:
- Supports arbitrary E (1..1024), K (multiple of 32), N (multiple of 8), top_k,
  and both FP16 & BF16 (natively fits DeepSeek-V2-Lite E=64/top-6/K=2048/N=1408/bf16
  as well as Qwen1.5-MoE E=60/top-4 and Qwen3-MoE E=128/top-8).
- Consumes the exact 16B GPU GroupedTaskItem table [U, 4] = (expert_id, row_start,
  valid_rows, reserved) with zero host D2H synchronization on the critical path.
- Exposes 4 drop-in selectable backends for apples-to-apples real-model benchmarking:
  1. `hf_loop`: exact per-expert reference loop (mirrors HuggingFace MoE forward)
  2. `torch_grouped_mm`: PyTorch 2.11 native CUTLASS `torch._grouped_mm` FFN chain
  3. `triton_fused`: shared-table Triton fused Gate+Up SwiGLU (single X load, zero
     [R, 2N] intermediate HBM) + Triton Down Grouped GEMM + atomic-free gather unpermute
  4. `cuda_v3_fused`: CUDA v3 zero-D2H table + `grouped_gemm_v3_gate_up_swiglu` +
     `grouped_gemm_v3_auto` Down Proj + atomic-free gather unpermute

# vs moe_permute / triton_grouped_gemm:
  Unifies the previously standalone `moe_permute.py` gather/unpermute kernels with
  the shared-table Grouped GEMM + fused SwiGLU epilogue into a drop-in nn.Module.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

BM = 64


if HAS_TRITON:
    @triton.jit
    def _gather_rows_kernel(X, IDX, Y, D: tl.constexpr, BLOCK_D: tl.constexpr):
        # One program per packed row: coalesced write, indirect read -> race-free.
        row = tl.program_id(0)
        src = tl.load(IDX + row)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(X + src.to(tl.int64) * D + offs, mask=mask)
        tl.store(Y + row.to(tl.int64) * D + offs, v, mask=mask)

    @triton.jit
    def _unpermute_weighted_kernel(
        Y, POS, W, OUT, TOPK: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        # Gather-style weighted combine: each token gathers its own TOPK packed rows
        # and accumulates in FP32 -> completely atomic-free (vs scatter-add).
        tok = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(0, TOPK):
            p = tl.load(POS + tok * TOPK + k).to(tl.int64)
            w = tl.load(W + tok * TOPK + k).to(tl.float32)
            v = tl.load(Y + p * D + offs, mask=mask, other=0.0).to(tl.float32)
            acc += w * v
        tl.store(OUT + tok.to(tl.int64) * D + offs, acc.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _build_table_triton_kernel(
        COUNTS, TASKS, NUM_TASKS, OFFSETS,
        E: tl.constexpr, P: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        # Zero-D2H GPU exclusive scan fallback when CUDA extension is absent.
        e = tl.arange(0, P)
        valid_e = e < E
        m = tl.load(COUNTS + e, mask=valid_e, other=0).to(tl.int32)
        q = (m + BLOCK_M - 1) // BLOCK_M
        s = tl.cumsum(m, 0) - m
        p = tl.cumsum(q, 0) - q
        total_q = tl.sum(q, 0)
        total_r = tl.sum(m, 0)
        tl.store(NUM_TASKS, total_q)
        tl.store(OFFSETS + e, s, mask=valid_e)
        tl.store(OFFSETS + E, total_r)
        max_q = tl.max(q, 0)
        for j in range(0, max_q):
            active = valid_e & (j < q)
            slot = 4 * (p + j)
            tl.store(TASKS + slot + 0, e.to(tl.int32), mask=active)
            tl.store(TASKS + slot + 1, s + j * BLOCK_M, mask=active)
            tl.store(TASKS + slot + 2, tl.minimum(BLOCK_M, m - j * BLOCK_M), mask=active)
            tl.store(TASKS + slot + 3, tl.zeros((P,), dtype=tl.int32), mask=active)

    @triton.jit
    def _triton_fused_gate_up_swiglu_kernel(
        X, W_GATE, W_UP, Y, TASKS, NUM_TASKS,
        K: tl.constexpr, N: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        # Fused Gate+Up SwiGLU: pid_m indexes GroupedTaskItem; loads X tile ONCE
        # and multiplies against both W_gate and W_up, then applies silu(g)*u in
        # FP32 registers before storing [R, N] (eliminates [R, 2N] HBM traffic).
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m >= tl.load(NUM_TASKS):
            return
        slot = TASKS + pid_m * 4
        expert_id = tl.load(slot + 0).to(tl.int64)
        row_start = tl.load(slot + 1).to(tl.int64)
        valid_rows = tl.load(slot + 2).to(tl.int32)

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < valid_rows
        mask_n = offs_n < N

        x_ptrs = X + (row_start + offs_m[:, None]) * K + offs_k[None, :]
        wg_ptrs = W_GATE + (expert_id * N + offs_n[:, None]) * K + offs_k[None, :]
        wu_ptrs = W_UP + (expert_id * N + offs_n[:, None]) * K + offs_k[None, :]

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_mask = (k0 + offs_k)[None, :] < K
            a = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask, other=0.0)
            bg = tl.load(wg_ptrs, mask=mask_n[:, None] & k_mask, other=0.0)
            bu = tl.load(wu_ptrs, mask=mask_n[:, None] & k_mask, other=0.0)
            acc_g = tl.dot(a, tl.trans(bg), acc_g)
            acc_u = tl.dot(a, tl.trans(bu), acc_u)
            x_ptrs += BLOCK_K
            wg_ptrs += BLOCK_K
            wu_ptrs += BLOCK_K

        out = (acc_g * tl.sigmoid(acc_g)) * acc_u
        y_ptrs = Y + (row_start + offs_m[:, None]) * N + offs_n[None, :]
        tl.store(y_ptrs, out.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _triton_grouped_gemm_generic_kernel(
        X, W, Y, TASKS, NUM_TASKS,
        K: tl.constexpr, N: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        # Generic shared-table grouped GEMM with L2-friendly expert-clustered ordering:
        # pid 0 spans N tiles inside each M-task when grid=(n_tiles, U) so consecutive
        # CTAs sweep the same expert's rows/weights before moving on.
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        if pid_m >= tl.load(NUM_TASKS):
            return
        slot = TASKS + pid_m * 4
        expert_id = tl.load(slot + 0).to(tl.int64)
        row_start = tl.load(slot + 1).to(tl.int64)
        valid_rows = tl.load(slot + 2).to(tl.int32)

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < valid_rows
        mask_n = offs_n < N

        x_ptrs = X + (row_start + offs_m[:, None]) * K + offs_k[None, :]
        w_ptrs = W + (expert_id * N + offs_n[:, None]) * K + offs_k[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_mask = (k0 + offs_k)[None, :] < K
            a = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask, other=0.0)
            b = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask, other=0.0)
            acc = tl.dot(a, tl.trans(b), acc)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        y_ptrs = Y + (row_start + offs_m[:, None]) * N + offs_n[None, :]
        tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def permute_tokens_gpu(
    x: torch.Tensor, topk_ids: torch.Tensor, num_experts: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack tokens by expert ID. Returns (x_packed[R, K], counts[E], inv_pos[T*topk])."""
    T, K = x.shape
    topk = topk_ids.shape[1]
    flat_ids = topk_ids.reshape(-1)
    order = flat_ids.argsort(stable=True)
    counts = torch.zeros(num_experts, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, flat_ids.to(torch.int64), torch.ones_like(flat_ids, dtype=torch.int32))
    # inv_pos[orig_route_idx] = packed_row_idx for atomic-free gather unpermute
    inv_pos = torch.empty_like(order)
    inv_pos.scatter_(0, order, torch.arange(order.numel(), device=x.device, dtype=order.dtype))
    src_rows = (order // topk).to(torch.int32).contiguous()
    if HAS_TRITON and x.is_cuda:
        y = torch.empty((order.numel(), K), device=x.device, dtype=x.dtype)
        _gather_rows_kernel[(order.numel(),)](x, src_rows, y, D=K, BLOCK_D=_next_pow2(K))
    else:
        y = x.index_select(0, src_rows.to(torch.int64)).contiguous()
    return y, counts, inv_pos


def unpermute_weighted_gpu(
    y_packed: torch.Tensor, inv_pos: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    """Atomic-free gather-weighted unpermute back to [T, D]."""
    T, topk = topk_weights.shape
    D = y_packed.shape[1]
    if HAS_TRITON and y_packed.is_cuda:
        out = torch.empty((T, D), device=y_packed.device, dtype=y_packed.dtype)
        _unpermute_weighted_kernel[(T,)](
            y_packed, inv_pos.to(torch.int32).contiguous(), topk_weights.contiguous(),
            out, TOPK=topk, D=D, BLOCK_D=_next_pow2(D),
        )
        return out
    gathered = y_packed.index_select(0, inv_pos.to(torch.int64)).view(T, topk, D).float()
    return (gathered * topk_weights.float().unsqueeze(-1)).sum(dim=1).to(y_packed.dtype)


def build_task_table_gpu(
    counts: torch.Tensor, total_rows: int, cuda_mod=None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-D2H GPU exclusive-scan task table builder (CUDA ext preferred, Triton fallback)."""
    if cuda_mod is not None and hasattr(cuda_mod, "build_task_table_generic"):
        return cuda_mod.build_task_table_generic(counts, total_rows)
    E = counts.numel()
    upper = (total_rows + BM - 1) // BM + E - 1
    tasks = torch.empty((upper, 4), device=counts.device, dtype=torch.int32)
    num_tasks = torch.empty((1,), device=counts.device, dtype=torch.int32)
    offsets = torch.empty((E + 1,), device=counts.device, dtype=torch.int32)
    if HAS_TRITON and counts.is_cuda:
        _build_table_triton_kernel[(1,)](
            counts, tasks, num_tasks, offsets, E=E, P=_next_pow2(E), BLOCK_M=BM
        )
        return tasks, num_tasks, offsets
    # Pure CPU/PyTorch fallback for offline testing
    sizes = counts.tolist()
    off_list = [0]
    rows_out = []
    cur = 0
    for e, c in enumerate(sizes):
        for off in range(0, c, BM):
            rows_out.append([e, cur + off, min(BM, c - off), 0])
        cur += c
        off_list.append(cur)
    if rows_out:
        tasks[: len(rows_out)] = torch.tensor(rows_out, device=counts.device, dtype=torch.int32)
    num_tasks.fill_(len(rows_out))
    offsets.copy_(torch.tensor(off_list, device=counts.device, dtype=torch.int32))
    return tasks, num_tasks, offsets


def triton_grouped_gate_up_swiglu(
    x_packed: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor,
    tasks: torch.Tensor, num_tasks: torch.Tensor, out: torch.Tensor,
) -> torch.Tensor:
    R, K = x_packed.shape
    N = w_gate.shape[1]
    if R == 0:
        return out
    upper = tasks.shape[0]
    block_n = 64
    grid = (upper, (N + block_n - 1) // block_n)
    _triton_fused_gate_up_swiglu_kernel[grid](
        x_packed, w_gate, w_up, out, tasks, num_tasks,
        K=K, N=N, BLOCK_M=BM, BLOCK_N=block_n, BLOCK_K=32,
        num_warps=4, num_stages=3,
    )
    return out


def triton_grouped_gemm_generic(
    x_packed: torch.Tensor, w: torch.Tensor,
    tasks: torch.Tensor, num_tasks: torch.Tensor, out: torch.Tensor,
) -> torch.Tensor:
    R, K = x_packed.shape
    N = w.shape[1]
    if R == 0:
        return out
    upper = tasks.shape[0]
    block_n = 128 if R >= 1024 else 64
    num_warps = 8 if block_n == 128 else 4
    grid = ((N + block_n - 1) // block_n, upper)
    _triton_grouped_gemm_generic_kernel[grid](
        x_packed, w, out, tasks, num_tasks,
        K=K, N=N, BLOCK_M=BM, BLOCK_N=block_n, BLOCK_K=32,
        num_warps=num_warps, num_stages=3,
    )
    return out


class FusedMoEBlock(nn.Module):
    """Unified 4-backend MoE FFN block suitable for drop-in replacement in HF MoE models."""

    def __init__(
        self,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        backend: str = "triton_fused",
        cuda_mod=None,
    ):
        super().__init__()
        assert backend in ("hf_loop", "torch_grouped_mm", "triton_fused", "cuda_v3_fused")
        self.register_buffer("w_gate", w_gate.contiguous(), persistent=False)  # [E, N, K]
        self.register_buffer("w_up", w_up.contiguous(), persistent=False)      # [E, N, K]
        self.register_buffer("w_down", w_down.contiguous(), persistent=False)  # [E, K, N]
        self.num_experts = int(w_gate.shape[0])
        self.intermediate_size = int(w_gate.shape[1])
        self.hidden_size = int(w_gate.shape[2])
        self.backend = backend
        self.cuda_mod = cuda_mod

    def forward(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_size).contiguous()
        T = x2d.shape[0]
        topk = topk_ids.shape[1]
        R = T * topk
        if R == 0:
            return torch.zeros_like(x)

        if self.backend == "hf_loop":
            # Exact HuggingFace-style per-expert loop reference
            flat_ids = topk_ids.reshape(-1)
            flat_w = topk_weights.reshape(-1)
            y = torch.zeros_like(x2d)
            for e in range(self.num_experts):
                idx = torch.nonzero(flat_ids == e, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                tok_idx = idx // topk
                xe = x2d.index_select(0, tok_idx)
                h = F.silu(F.linear(xe, self.w_gate[e])) * F.linear(xe, self.w_up[e])
                ye = F.linear(h, self.w_down[e])
                y.index_add_(0, tok_idx, (ye.float() * flat_w.index_select(0, idx).float().unsqueeze(-1)).to(x2d.dtype))
            return y.view(orig_shape)

        x_packed, counts, inv_pos = permute_tokens_gpu(x2d, topk_ids, self.num_experts)

        if self.backend == "torch_grouped_mm":
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            g = torch._grouped_mm(x_packed, self.w_gate.transpose(1, 2), offs=offs)
            u = torch._grouped_mm(x_packed, self.w_up.transpose(1, 2), offs=offs)
            inter = F.silu(g) * u
            y_packed = torch._grouped_mm(inter, self.w_down.transpose(1, 2), offs=offs)
            return unpermute_weighted_gpu(y_packed, inv_pos, topk_weights).view(orig_shape)

        tasks, num_tasks, _ = build_task_table_gpu(counts, R, self.cuda_mod)
        inter = torch.empty((R, self.intermediate_size), device=x2d.device, dtype=x2d.dtype)
        y_packed = torch.empty((R, self.hidden_size), device=x2d.device, dtype=x2d.dtype)

        if self.backend == "triton_fused":
            triton_grouped_gate_up_swiglu(x_packed, self.w_gate, self.w_up, tasks, num_tasks, inter)
            triton_grouped_gemm_generic(inter, self.w_down, tasks, num_tasks, y_packed)
        elif self.backend == "cuda_v3_fused":
            assert self.cuda_mod is not None, "cuda_v3_fused requires moe_grouped_cuda module"
            self.cuda_mod.grouped_gemm_v3_gate_up_swiglu(
                x_packed, self.w_gate, self.w_up, tasks, num_tasks, inter, 3
            )
            self.cuda_mod.grouped_gemm_v3_auto(inter, self.w_down, tasks, num_tasks, y_packed, 2)

        return unpermute_weighted_gpu(y_packed, inv_pos, topk_weights).view(orig_shape)


def _self_test():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=("fp16", "bf16"), default="bf16")
    p.add_argument("--cuda-ext", action="store_true")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    cuda_mod = None
    if args.cuda_ext and device == "cuda":
        import moe_grouped_cuda
        cuda_mod = moe_grouped_cuda

    torch.manual_seed(123)
    E, topk, K, N = 64, 6, 2048, 1408
    w_g = torch.randn(E, N, K, device=device, dtype=dtype) * 0.02
    w_u = torch.randn(E, N, K, device=device, dtype=dtype) * 0.02
    w_d = torch.randn(E, K, N, device=device, dtype=dtype) * 0.02
    tol = 0.015 if dtype == torch.bfloat16 else 0.003

    for T in (1, 17, 128, 512):
        x = torch.randn(T, K, device=device, dtype=dtype)
        logits = torch.randn(T, E, device=device)
        vals, ids = logits.topk(topk, dim=-1)
        weights = torch.softmax(vals, dim=-1).to(dtype)
        ref = FusedMoEBlock(w_g, w_u, w_d, backend="hf_loop")(x, ids, weights).float()
        backends = ["triton_fused"] if (device == "cuda" and HAS_TRITON) else []
        if device == "cuda" and hasattr(torch, "_grouped_mm"):
            backends.append("torch_grouped_mm")
        if cuda_mod is not None:
            backends.append("cuda_v3_fused")
        for b in backends:
            out = FusedMoEBlock(w_g, w_u, w_d, backend=b, cuda_mod=cuda_mod)(x, ids, weights).float()
            rel = ((out - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            assert math.isfinite(rel) and rel <= tol, f"FAIL T={T} {b} rel={rel:.6f} > {tol}"
            print(f"PASS T={T:4d} {args.dtype} {b:18s} rel_L2={rel:.6f}")


if __name__ == "__main__":
    _self_test()
