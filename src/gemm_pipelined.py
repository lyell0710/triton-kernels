# SPDX-License-Identifier: MIT
"""Software-pipelined FP16 GEMM in Triton (FP32 accum) with L2-friendly swizzle.

Demonstrates how `num_stages` controls compiler software pipelining and proves
via `scripts/probe_smem_regs.py` that Triton 3.6 allocates (N - 1) SMEM buffers
for `num_stages = N` (32 / 32 / 64 / 96 KB for N = 1..4).

Measured on RTX 4090 (4096^3 FP16, 3-round mean):
  stages=1: 132.0 TFLOPS   stages=2: 133.7 TFLOPS (+1.3%, still 1 buffer)
  stages=3: 159.4 TFLOPS (+20.8%, first true double-buffer, matches cuBLAS 160.0T)
  stages=4: 158.0 TFLOPS   (17% occupancy, register-ILP latency hiding)
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(A, B, C,
                 M, N, K,
                 stride_am, stride_ak, stride_bk, stride_bn,
                 stride_cm, stride_cn,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                 BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                 IEEE_DOT: tl.constexpr):
    pid = tl.program_id(0)
    # 2D L2-friendly tile swizzling: group GROUP_M rows before advancing along N
    # to shorten B-tile reuse distance in L2 cache.
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # Main K-reduction loop software-pipelined by Triton according to num_stages.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M)
                    & (offs_k[None, :] + k0 < K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] + k0 < K)
                    & (offs_n[None, :] < N), other=0.0)
        if IEEE_DOT:
            acc += tl.dot(a, b, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def gemm(a: torch.Tensor, b: torch.Tensor,
         block_m=128, block_n=128, block_k=64, group_m=8,
         num_warps=8, num_stages=None) -> torch.Tensor:
    """Compute C = A @ B (FP16 input, FP32 accumulation).

    Default config (128x128x64, num_warps=8, num_stages=3) matches live cuBLAS on
    RTX 4090; FP32 verification narrows BN to 64 and num_stages to 2 for SMEM fit.
    """
    if num_stages is None:
        num_stages = 2 if a.dtype == torch.float32 else 3
    if a.dtype == torch.float32:
        block_n = min(block_n, 64)
    M, K = a.shape
    K2, N = b.shape
    assert K == K2 and a.is_cuda
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _gemm_kernel[grid](a, b, c, M, N, K,
                       a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                       c.stride(0), c.stride(1),
                       BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                       GROUP_M=group_m, IEEE_DOT=(a.dtype == torch.float32),
                       num_warps=num_warps, num_stages=num_stages)
    return c


def linear(x: torch.Tensor, weight: torch.Tensor, bias=None,
           **cfg) -> torch.Tensor:
    """nn.Linear wrapper (y = x @ W^T + b) with adaptive small-M tile selection."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1]).contiguous()
    if "block_m" not in cfg:
        cfg["block_m"] = 128 if x2.shape[0] >= 128 else (
            32 if x2.shape[0] >= 32 else 16)
    y = gemm(x2.to(weight.dtype), weight.t().contiguous(), **cfg)
    if bias is not None:
        y = y + bias
    return y.reshape(*shp[:-1], weight.shape[0]).to(x.dtype)
