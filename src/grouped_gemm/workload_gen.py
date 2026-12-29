"""Reproducible single-GPU MoE projection workloads and timing for sm_89/sm_90.

Router [T,4] -> counts [60] -> contiguous int32 [Q,4] descriptors (16 B aligned).
Packed X[R,2048], W[E,N,K] = W[60,1408,2048], Y[R,1408] are fp16, 16 B aligned,
with fp32 accumulation/reference. R=4*T. Small batches expose launch and
routing overhead, skew exposes tail tiles and scheduling imbalance.
# vs moe_permute / gemm_pipelined: preserve packed row order across all GEMMs.
"""
import csv
import json
import math
import random
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

E, TOP_K, K, N = 60, 4, 2048, 1408
BM, BN, BK, STAGES = 64, 64, 32, 2
TOKENS = (32, 512, 4096)
DISTS = ('balanced', 'hotspot', 'concentrated')
TUNE_SEED, EVAL_SEEDS = 42, (123, 456, 789)
ROUNDS = 5
CSV_COLUMNS = ('run_id gpu_name sm_arch git_commit seed round tokens dist regime impl '
               'total_rows active_experts total_m_tiles_Q static_upper_U latency_ms '
               'tflops_effective rel_l2 max_row_l2 pass_gate').split()


def generate_routes(tokens, dist, seed):
    """Uniform draws without replacement within each group, shuffled per token.

    Balanced uses all 60. Hotspot draws 2 or 3 of experts 0..5 with
    probabilities .6/.4, giving 2.4/4 hot assignments in expectation.
    Concentrated draws exclusively from experts 0..4. One RNG per cell.
    """
    if tokens not in TOKENS or dist not in DISTS or seed not in (TUNE_SEED, *EVAL_SEEDS):
        raise ValueError('outside frozen workload matrix')
    rng = random.Random(seed)
    routes = []
    for _ in range(tokens):
        if dist == 'hotspot':
            hot = 2 + (rng.random() < .4)
            row = rng.sample(range(6), hot) + rng.sample(range(6, E), TOP_K - hot)
            rng.shuffle(row)
        else:
            row = rng.sample(range(E if dist == 'balanced' else 5), TOP_K)
        routes.append(row)
    return routes


def generate_counts(tokens, dist, seed):
    counts = [0] * E
    for row in generate_routes(tokens, dist, seed):
        for expert in row:
            counts[expert] += 1
    return counts


def _counts(counts):
    if hasattr(counts, 'tolist'):
        counts = counts.tolist()
    if len(counts) != E or any(type(c) is not int or c < 0 for c in counts):
        raise ValueError('expected 60 nonnegative integer counts')
    if sum(counts) > 2**31 - 1:
        raise ValueError('row offset exceeds int32')
    return counts


def build_task_table(counts):
    """Offline oracle only (tolist can synchronize). Preserve input backend/device."""
    tasks = []
    base = 0
    # pid // 22 selects an M task, pid % 22 selects the 64-column N tile.
    # Exclusive row prefix skips empty experts. Mask each tail before the next expert.
    for expert, count in enumerate(_counts(counts)):
        for offset in range(0, count, BM):
            tasks.append((expert, base + offset, min(BM, count - offset), 0))
        base += count
    if hasattr(counts, 'new_tensor'):
        import torch
        table = counts.new_tensor(tasks, dtype=torch.int32).reshape(-1, 4)
        address = table.data_ptr()
    elif hasattr(counts, '__array_interface__'):
        import numpy as np
        table = np.array(tasks, dtype=np.int32).reshape(-1, 4)
        address = table.ctypes.data
    else:
        return tasks
    if address % 16:
        raise ValueError('unaligned task table')
    return table


def cell_stats(tokens, dist, seed):
    counts = generate_counts(tokens, dist, seed)
    rows = TOP_K * tokens
    q = sum((c + BM - 1) // BM for c in counts)
    return dict(tokens=tokens, dist=dist, seed=seed, total_rows=rows,
                active_experts=sum(c > 0 for c in counts), max_count=max(counts),
                Q=q, U=(rows + BM - 1) // BM + E - 1,
                padding_waste_ratio=1 - rows / (q * BM))


def export_manifest(path):
    cells = [cell_stats(t, d, s) for s in (TUNE_SEED, *EVAL_SEEDS)
             for t in TOKENS for d in DISTS]
    manifest = dict(contract_version='1.0.0', tune_seed=TUNE_SEED,
                    eval_seeds=list(EVAL_SEEDS), cells=cells)
    Path(path).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf8')
    return manifest


def _rows(matrix):
    for row in matrix:
        yield row.tolist() if hasattr(row, 'tolist') else row


def verify_full(output, reference, guards=()):
    """Return (rel_l2, max_row_l2, exit_code). Guards are (actual, snapshot) pairs."""
    for actual, expected in guards:
        if hasattr(actual, 'tolist'):
            actual = actual.tolist()
        if hasattr(expected, 'tolist'):
            expected = expected.tolist()
        if actual != expected:
            return math.inf, math.inf, 21
    if not len(reference) or len(output) != len(reference):
        return math.inf, math.inf, 21
    width = len(reference[0])
    error = norm = worst = 0.0
    for got, ref in zip(_rows(output), _rows(reference)):
        if not width or len(got) != width or len(ref) != width:
            return math.inf, math.inf, 21
        diff = math.fsum((a - b) ** 2 for a, b in zip(got, ref))
        scale = math.fsum(b * b for b in ref)
        if not math.isfinite(diff) or not math.isfinite(scale):
            return math.inf, math.inf, 20
        ratio = math.sqrt(diff / scale) if scale else (math.inf if diff else 0.)
        worst = max(worst, ratio)
        error += diff
        norm += scale
    rel = math.sqrt(error / norm) if norm else worst
    return rel, worst, 0 if rel <= .002 and worst <= .005 else 20


class CudaTimer:
    def __init__(self, stream):
        import torch
        self.stream = stream if stream is not None else torch.cuda.current_stream()
        self.context = torch.cuda.stream(self.stream)
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def measure(self, regime, operation):
        if regime == 'C':
            self.stream.synchronize()
            begin = time.perf_counter_ns()
            result = operation()
            self.stream.synchronize()
            return (time.perf_counter_ns() - begin) / 1e6, result
        self.start.record(self.stream)
        result = operation()
        self.end.record(self.stream)
        self.end.synchronize()
        return self.start.elapsed_time(self.end), result


def benchmark_interleaved_abc(*, tokens, dist, seed, run_id, gpu_name, sm_arch,
                              git_commit, counts, build_table, projections, e2e,
                              validate, stream=None, timer=None):
    """Benchmark one cell. Return (19-field rows, summaries keyed by (regime, impl)).

    counts is resident GPU data. projections maps shared CUDA/Triton names to
    packed GEMM(table) closures. e2e maps those names plus torch baselines to
    zero-argument closures including routing, reorder, packing, GEMM and unpack.
    All callbacks use the current stream. validate(regime, name, result) returns
    verify_full's triple outside timing. A timer override supports CPU mocks.
    """
    stats = cell_stats(tokens, dist, seed)
    if not projections or not projections.keys() <= e2e.keys():
        raise ValueError('each shared projection needs an end-to-end callback')
    if timer is None:
        timer = CudaTimer(stream)
    records, summaries = [], {}
    with timer.context:
        prebuilt = build_table(counts)
        jobs = {}
        for name, project in projections.items():
            # Bind each closure now. Only B rebuilds from device counts inside events.
            jobs['A', name] = lambda fn=project: fn(prebuilt)
            jobs['B', name] = lambda fn=project: fn(build_table(counts))
        for name, pipeline in e2e.items():
            jobs['C', name] = pipeline
        samples = {key: [] for key in jobs}
        order = list(jobs)
        for key in order:
            timer.measure(key[0], jobs[key])  # warm up JIT and allocator
        for index in range(ROUNDS):
            shift = index % len(order)
            for regime, name in order[shift:] + order[:shift]:
                key = regime, name
                ms, result = timer.measure(regime, jobs[key])
                if not math.isfinite(ms) or ms <= 0:
                    raise ValueError('invalid elapsed milliseconds')
                rel, worst, code = validate(regime, name, result)
                if code == 21:
                    raise SystemExit(21)
                passed = code == 0 and 0 <= rel <= .002 and 0 <= worst <= .005
                rows = stats['total_rows']
                values = (run_id, gpu_name, sm_arch, git_commit, seed, index + 1,
                          tokens, dist, regime, name, rows, stats['active_experts'],
                          stats['Q'], stats['U'], ms, 2 * rows * K * N / (ms * 1e9),
                          rel, worst, passed)
                record = dict(zip(CSV_COLUMNS, values, strict=True))
                samples[key].append(record)
                records.append(record)
    for key, group in samples.items():
        times = [row['latency_ms'] for row in group]
        cv = 100 * statistics.stdev(times) / statistics.mean(times)
        median = statistics.median(times)
        valid = all(row['pass_gate'] for row in group)
        for row in group:
            row['pass_gate'] = valid and cv <= 5
        summaries[key] = dict(median_ms=median, cv_pct=cv, pass_gate=valid and cv <= 5,
                              tflops_effective=2 * stats['total_rows'] * K * N / (median * 1e9),
                              exit_code=20 if not valid else (30 if cv > 5 else 0))
    return records, summaries


def write_csv(file, records):
    writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(records)
