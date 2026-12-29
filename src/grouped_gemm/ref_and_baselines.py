"""单 GPU MoE 变长 grouped GEMM 的 FP32 真值、PyTorch 基线和全量校验。

X[R,K] 和 W[E,N,K] 为 FP16，整数 offsets[E+1] 给出按专家打包的行边界。
Y[R,N] 基线为 FP16，参考保留 FP32。sm_89 / sm_90 采用 E=60、R=4T、
K=2048、N=1408，连续矩阵按 8 个 half (16 B) 对齐可与向量化核共用。
逐专家 mm 受小矩阵启动开销限制，padded bmm 受长尾冗余计算和搬运限制。
GPU offsets 转主机包含同步，两条基线用于端到端计时 C。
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
    # vs gemm_pipelined: 主机选专家 e，局部 m 映到 start+m，n 对应 W[e,n,:]。
    # K 归约、CTA/warp 映射、共享内存布局、cp.async 和块内同步交给后端。
    with torch.autocast(x.device.type, enabled=False):
        for e, start, end in active:
            lhs = x[start:end].to(dtype)
            rhs = w[e].to(dtype).t()
            torch.mm(lhs, rhs, out=y[start:end])
    return y


@torch.no_grad()
def grouped_gemm_fp32_ref(x, w, expert_offsets):
    """逐专家升精度，保留 FP32 输出。切换全局精度期间应串行调用。"""
    active = _validate(x, w, expert_offsets)
    if not x.is_cuda:
        return _expert_mm(x, w, active, torch.float32)
    # FP32 输入仍可能走 TF32，按 PyTorch 版本选择精度接口并恢复原值。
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
    """每个非空专家发起一次 FP16 torch.mm。"""
    active = _validate(x, w, expert_offsets)
    return _expert_mm(x, w, active, torch.float16)


@torch.no_grad()
def grouped_gemm_torch_bmm_padded(x, w, expert_offsets, *, return_stats=False):
    """默认返回 Y，return_stats=True 返回 (Y, stats)。浪费率为补零行占比。"""
    active = _validate(x, w, expert_offsets)
    rows, k = x.shape
    n = w.size(1)
    max_count = max((end - start for _, start, end in active), default=0)
    y = x.new_empty((rows, n))
    if active:
        # vs moe_permute: batch b 只枚举非空专家。padded[b,m,k] 对应
        # X[start+m,k]，尾部清零，权重沿相同顺序压缩，解包只写有效行。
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
    # 按位比较可识别有符号零的变化，也允许守卫使用固定 NaN 位型。
    left = before.contiguous().reshape(-1).view(torch.uint8)
    right = after.contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(left, right.to(left.device))


def _relative_l2(error_sq, ref_sq):
    # 零参考只接受零误差，避免 epsilon 掩盖微小的非零写入。
    zero_case = torch.where(error_sq == 0, 0.0, math.inf)
    return torch.where(ref_sq == 0, zero_case, (error_sq / ref_sq).sqrt())


@torch.no_grad()
def verify_full_output(y_test, y_ref, expert_offsets, guard_before=None, guard_after=None):
    """guard_before 为运行前 clone 的快照，guard_after 为运行后值。

    可分别传入 (左守卫, 右守卫) 两组快照。两者均省略时跳过守卫检查。
    最差专家仅供定位，门限针对全局和最差行。空专家跳过排名。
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
        # 每行保留两个 FP64 平方和，按原始行区间聚合专家，避免平均行比值的偏差。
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
