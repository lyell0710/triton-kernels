"""Single-GPU MoE grouped GEMM for sm_89 and sm_90.

Packed contiguous fp16 X[R,2048] and W[60,1408,2048] produce fp16 Y[R,1408]
via X_e @ W_e.T with fp32 accumulation. All bases require 16-byte alignment
except the device count Q (int32[1]). CUDA's aligned int32[U,4] table holds
(expert_id, row_start, valid_rows, reserved), U = ceil(R/64) + 59.
The producer guarantees 0 <= Q <= U and disjoint tiles covering all R rows.
Short experts waste tensor-core lanes. Skew and excess static CTAs can make
scheduling dominant, while full tiles stress weight bandwidth and MMA throughput.

Calibrate tuned calls with seed=42 once per device, R and strategy in the
evaluation process. A cold evaluation raises before launching any search.
Pass a disjoint preallocated out tensor for allocation-free benchmark launches.
"""

from threading import Lock

import torch
import triton
import triton.language as tl


_E, _N, _K = 60, 1408, 2048
_BM = 64
_TUNE_SEED = 42
_calibration_lock = Lock()
_calibrated = {}


@triton.jit
def _tile(X, W, Y, tasks, pid_m, pid_n,
          N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr,
          BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # vs moe_permute / gemm_pipelined: routing already packed X. One CUDA
    # descriptor selects both the global M origin and the expert's W slab.
    descriptor = tasks + pid_m * 4
    expert = tl.load(descriptor)
    start = tl.load(descriptor + 1)
    valid = tl.load(descriptor + 2)
    local_m = tl.arange(0, BLOCK_M)
    rows = start.to(tl.int64) + local_m
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    live = local_m < valid

    # Mask relative to this expert, since the next packed row may belong to
    # another expert even inside R. All candidate N/K tiles divide N/K exactly.
    tl.static_assert(N % BLOCK_N == 0)
    tl.static_assert(K % BLOCK_K == 0)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Each K iteration loads contiguous fp16 vectors from both operands.
    # Triton lowers the staged loop, choosing shared-memory swizzles, async
    # copies and waits/barriers before consumption and stage reuse.
    for block_k in range(0, K // BLOCK_K):
        k = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(X + rows[:, None] * K + k[None, :],
                    mask=live[:, None], other=0.0)
        w = tl.load(W + (expert * N + cols[:, None]) * K + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :],
             acc.to(tl.float16), mask=live[:, None])


@triton.jit
def _matched_kernel(X, W, Y, tasks, num_tasks, N: tl.constexpr, K: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # vs v6: one CTA per (descriptor, N tile), fixed CtaTile<64,64,32,2>.
    pid_m = tl.program_id(0)
    if pid_m >= tl.load(num_tasks):
        return
    _tile(X, W, Y, tasks, pid_m, tl.program_id(1), N, K, BLOCK_M, BLOCK_N, BLOCK_K)


@triton.jit
def _tuned_kernel(X, W, Y, tasks, num_tasks, R: tl.constexpr, DEVICE: tl.constexpr,
                  PERSISTENT: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # N varies across candidates, but M is frozen by the shared table ABI.
    tiles_n = N // BLOCK_N
    count = tl.load(num_tasks)
    pid = tl.program_id(0)
    if pid // tiles_n >= count:
        return
    if PERSISTENT:
        # Neighboring programs share X. Each CTA advances by the full grid
        # stride, so each (pid_m, pid_n) has exactly one writer, even for Q=1.
        for tile in range(pid, count * tiles_n, tl.num_programs(0)):
            _tile(X, W, Y, tasks, tile // tiles_n, tile % tiles_n,
                  N, K, BLOCK_M, BLOCK_N, BLOCK_K)
    else:
        _tile(X, W, Y, tasks, pid // tiles_n, pid % tiles_n,
              N, K, BLOCK_M, BLOCK_N, BLOCK_K)


# Keep a direct JIT entry for replay. Even an autotuner cache miss on an
# evaluation input must never trigger benchmarking on that input.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages)
        for bn, bk, warps, stages in (
            (64, 32, 4, 2), (64, 32, 4, 3), (64, 64, 4, 2),
            (128, 32, 4, 3), (128, 64, 8, 2),
        )
    ],
    key=["R", "DEVICE", "PERSISTENT"],
)
@triton.jit
def _calibrate(X, W, Y, tasks, num_tasks, R: tl.constexpr, DEVICE: tl.constexpr,
               PERSISTENT: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    _tuned_kernel(X, W, Y, tasks, num_tasks, R, DEVICE, PERSISTENT, N, K,
                  BLOCK_M, BLOCK_N, BLOCK_K)


def _prepare(x, w, tasks, num_tasks, out):
    # Host metadata only. Reading Q on the CPU would serialize regime B.
    if not x.is_cuda or x.ndim != 2:
        raise ValueError("X must be a CUDA matrix")
    rows = x.shape[0]
    if rows > 2**31 - _BM:
        raise ValueError("R exceeds int32 tiling range")
    upper = triton.cdiv(rows, _BM) + _E - 1
    if out is None:
        out = torch.empty((rows, _N), dtype=torch.float16, device=x.device)
    for name, tensor, shape, dtype in (
        ("X", x, (rows, _K), torch.float16),
        ("W", w, (_E, _N, _K), torch.float16),
        ("Y", out, (rows, _N), torch.float16),
        ("tasks", tasks, (upper, 4), torch.int32),
        ("num_tasks", num_tasks, (1,), torch.int32),
    ):
        if tensor.device != x.device or tensor.dtype != dtype or tensor.shape != shape:
            raise ValueError(f"{name} requires {shape}, {dtype} on {x.device}")
        alignment = 4 if name == "num_tasks" else 16
        if not tensor.is_contiguous() or tensor.data_ptr() % alignment:
            raise ValueError(f"{name} violates layout or alignment requirements")
        if name != "Y" and rows and (tensor.data_ptr() < out.data_ptr() + out.nbytes
                                     and out.data_ptr() < tensor.data_ptr() + tensor.nbytes):
            raise ValueError("out overlaps an input")
    return out, upper


def triton_grouped_gemm_matched(x, w, tasks, num_tasks, out=None):
    """Launch the fixed static baseline on the current CUDA stream."""
    out, upper = _prepare(x, w, tasks, num_tasks, out)
    with torch.cuda.device(x.device):
        _matched_kernel[(upper, _N // 64)](
            x, w, out, tasks, num_tasks, _N, _K,
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_stages=2, num_warps=4,
        )
    return out


def triton_grouped_gemm_tuned(x, w, tasks, num_tasks, out=None, *, seed, strategy="static"):
    """Use strategy='static' or 'persistent'. Only seed=42 may populate the cache."""
    if strategy not in ("static", "persistent"):
        raise ValueError("strategy must be 'static' or 'persistent'")
    out, upper = _prepare(x, w, tasks, num_tasks, out)
    persistent = strategy == "persistent"
    key = (x.shape[0], x.device.index, persistent)
    args = (x, w, out, tasks, num_tasks, *key, _N, _K, _BM)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count if persistent else 0

    def grid(meta):
        tiles = upper * (_N // meta["BLOCK_N"])
        return (min(tiles, sms) if persistent else tiles,)

    with torch.cuda.device(x.device):
        config = _calibrated.get(key)
        if config is None:
            if seed != _TUNE_SEED:
                raise RuntimeError(f"Run seed=42 first for R={key[0]}, {x.device}, {strategy}")
            # The autotuner exposes one mutable best_config across all keys.
            with _calibration_lock:
                config = _calibrated.get(key)
                if config is None:
                    _calibrate[grid](*args)
                    _calibrated[key] = _calibrate.best_config
                    return out
        _tuned_kernel[grid](*args, **config.kwargs, num_warps=config.num_warps,
                            num_stages=config.num_stages)
    return out
