"""FP32 reference, PyTorch baselines, and full-element verifier for MoE Grouped GEMM.

Inputs: packed FP16 X[R, K], W[E, N, K], and int offsets[E + 1] marking per-expert
row boundaries. Baselines return FP16 Y[R, N]; reference computes in IEEE FP32.
Contiguous rows are 16-byte aligned (8 halfs) for vectorized CUDA/Triton kernels.
"""

import math
from operator import index

import torch


def _active_experts(expert_offsets, rows, num_experts=None):
    if isinstance(expert_offsets, torch.Tensor):
        expert_offsets = expert_offsets.tolist()
    offsets = [index(value) for value in expert_offsets]
    if num_experts is not None and len(offsets) != num_experts + 1:
        raise ValueError('expected E+1 offsets')
    if not offsets or offsets[0] != 0 or offsets[-1] != rows:
        raise ValueError('offsets must start at 0 and end at R')
    active = []
    for e, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start > end:
            raise ValueError('offsets must be nondecreasing')
        if start < end:
            active.append((e, start, end))
    return active


def _validate(x, w, expert_offsets):
    if x.ndim != 2 or w.ndim != 3 or x.size(1) != w.size(2):
        raise ValueError('expected X[R,K] and W[E,N,K]')
    if x.device != w.device or x.dtype != torch.float16 or w.dtype != x.dtype:
        raise ValueError('X and W must be FP16 on the same device')
    return _active_experts(expert_offsets, x.size(0), w.size(0))


def _expert_mm(x, w, active, dtype):
    y = x.new_empty((x.size(0), w.size(1)), dtype=dtype)
    # Loop over active experts on host; each slice maps to Y[start:end] = X[start:end] @ W[e]^T.
    with torch.autocast(x.device.type, enabled=False):
        for e, start, end in active:
            lhs = x[start:end].to(dtype)
            rhs = w[e].to(dtype).t()
            torch.mm(lhs, rhs, out=y[start:end])
    return y


@torch.no_grad()
def grouped_gemm_fp32_ref(x, w, expert_offsets):
    """Per-expert IEEE FP32 reference (TF32 disabled while computing)."""
    active = _validate(x, w, expert_offsets)
    if not x.is_cuda:
        return _expert_mm(x, w, active, torch.float32)
    # Explicitly disable TF32 on CUDA and restore previous precision afterwards.
    backend = torch.backends.cuda.matmul
    if hasattr(backend, 'fp32_precision'):
        previous = backend.fp32_precision
        try:
            backend.fp32_precision = 'ieee'
            return _expert_mm(x, w, active, torch.float32)
        finally:
            backend.fp32_precision = previous
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        return _expert_mm(x, w, active, torch.float32)
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def grouped_gemm_torch_mm(x, w, expert_offsets):
    """Launch one FP16 torch.mm per non-empty expert."""
    active = _validate(x, w, expert_offsets)
    return _expert_mm(x, w, active, torch.float16)


@torch.no_grad()
def grouped_gemm_torch_bmm_padded(x, w, expert_offsets, *, return_stats=False):
    """Pad active experts to max_count and run torch.bmm; optionally return waste stats."""
    active = _validate(x, w, expert_offsets)
    rows, k = x.shape
    n = w.size(1)
    max_count = max((end - start for _, start, end in active), default=0)
    y = x.new_empty((rows, n))
    if active:
        # Pack only active experts into [B_active, max_count, K] with zero-padded tails.
        padded = x.new_zeros((len(active), max_count, k))
        for b, (_, start, end) in enumerate(active):
            padded[b, :end - start].copy_(x[start:end])
        weights = w
        if len(active) != w.size(0):
            ids = torch.tensor([e for e, _, _ in active], device=w.device)
            weights = w.index_select(0, ids)
        with torch.autocast(x.device.type, enabled=False):
            result = torch.bmm(padded, weights.transpose(1, 2))
        for b, (_, start, end) in enumerate(active):
            y[start:end].copy_(result[b, :end - start])

    if not return_stats:
        return y
    padded_rows = len(active) * max_count
    return y, {
        'active_experts': len(active),
        'max_count': max_count,
        'effective_flops': 2 * rows * n * k,
        'padded_flops': 2 * padded_rows * n * k,
        'padding_waste_ratio': (padded_rows - rows) / padded_rows if padded_rows else 0.0,
    }


def _guard_intact(before, after):
    if before is None or after is None:
        return before is after
    if isinstance(before, (tuple, list)):
        return (isinstance(after, (tuple, list)) and len(before) == len(after)
                and all(_guard_intact(a, b) for a, b in zip(before, after)))
    if not isinstance(before, torch.Tensor) or not isinstance(after, torch.Tensor):
        raise TypeError('guards must be tensors or sequences of tensors')
    if before.shape != after.shape or before.dtype != after.dtype:
        return False
    # Bitwise comparison detects signed-zero flips and supports NaN guard patterns.
    left = before.contiguous().reshape(-1).view(torch.uint8)
    right = after.contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(left, right.to(left.device))


def _relative_l2(error_sq, ref_sq):
    # Require exact zero error when reference norm is zero.
    zero_case = torch.where(error_sq == 0, 0.0, math.inf)
    return torch.where(ref_sq == 0, zero_case, (error_sq / ref_sq).sqrt())


@torch.no_grad()
def verify_full_output(y_test, y_ref, expert_offsets, guard_before=None, guard_after=None):
    """Full-element accuracy & guard-buffer verifier.

    Checks global rel_l2 <= 0.002 and max_row_l2 <= 0.005 in FP64 accumulation,
    plus optional left/right guard-band bit equality.
    """
    if y_test.ndim != 2 or y_test.shape != y_ref.shape or y_test.device != y_ref.device:
        raise ValueError('outputs must have matching [R,N] shapes and devices')
    if y_ref.dtype != torch.float32 or y_test.dtype not in (torch.float16, torch.float32):
        raise ValueError('expected FP32 reference and FP16 or FP32 test output')
    active = _active_experts(expert_offsets, y_ref.size(0))
    guard_ok = _guard_intact(guard_before, guard_after)
    finite = bool(torch.isfinite(y_test).all() & torch.isfinite(y_ref).all())
    rel_l2 = max_row_l2 = max_expert_l2 = math.inf
    worst_row = worst_expert = None
    if finite:
        # Accumulate per-row squared error and reference norm in FP64.
        ref = y_ref.double()
        error_sq = (y_test - ref).square_().sum(dim=1)
        ref_sq = ref.square().sum(dim=1)
        rel_l2 = _relative_l2(error_sq.sum(), ref_sq.sum()).item()
        max_row_l2 = max_expert_l2 = 0.0
        if active:
            row_errors = _relative_l2(error_sq, ref_sq)
            worst_row = row_errors.argmax().item()
            max_row_l2 = row_errors[worst_row].item()
            expert_errors = torch.stack([
                _relative_l2(error_sq[start:end].sum(), ref_sq[start:end].sum())
                for _, start, end in active
            ])
            worst = expert_errors.argmax().item()
            worst_expert = active[worst][0]
            max_expert_l2 = expert_errors[worst].item()

    numerical_ok = finite and rel_l2 <= 0.002 and max_row_l2 <= 0.005
    return {
        'finite': finite,
        'guard_checked': guard_before is not None and guard_after is not None,
        'guard_ok': guard_ok,
        'rel_l2': rel_l2,
        'max_row_l2': max_row_l2,
        'worst_row': worst_row,
        'max_expert_rel_l2': max_expert_l2,
        'worst_expert_id': worst_expert,
        'pass_gate': guard_ok and numerical_ok,
        'exit_code': 21 if not guard_ok else (0 if numerical_ok else 20),
    }
