# SPDX-License-Identifier: MIT
"""FlashAttention-2 backward accuracy gate (6 shapes x 3 grads) & benchmark.

Compares dQ, dK, dV against FP32 PyTorch autograd (threshold 2e-2, NaN-safe)
and benchmarks against PyTorch SDPA-flash backward across S = 512..4096.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fa2_bwd import fa2_backward  # noqa: E402
from fa2_fwd import fa2_forward  # noqa: E402


def ref_attention_torch(q, k, v, causal):
    """FP32 materialized attention for exact PyTorch autograd reference."""
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    kr = k.repeat_interleave(Hq // Hkv, dim=1).float().requires_grad_(True)
    vr = v.repeat_interleave(Hq // Hkv, dim=1).float().requires_grad_(True)
    qf = q.float().requires_grad_(True)
    s = (qf @ kr.transpose(-1, -2)) * (D ** -0.5)
    if causal:
        mask = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
        s = s.masked_fill(~mask, float("-inf"))
    o = torch.softmax(s, dim=-1) @ vr
    return o, qf, kr, vr


def check():
    torch.manual_seed(0)
    cases = [
        # (B, Hq, Hkv, S, D, causal)
        (1, 8, 8, 512, 64, True),
        (2, 16, 16, 1024, 128, True),
        (1, 16, 8, 1024, 128, True),    # GQA 2:1
        (1, 16, 4, 777, 128, True),     # GQA 4:1 + non-multiple seq len
        (1, 8, 8, 512, 64, False),
        (1, 32, 8, 2048, 128, True),    # Qwen3-8B head geometry
    ]
    print("| B | Hq | Hkv | S | D | causal | fwd_err | dq_err | dk_err | dv_err | pass |")
    ok = True
    for B, Hq, Hkv, S, D, causal in cases:
        q = torch.randn(B, Hq, S, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.float16)

        # Triton forward + backward
        o, lse = fa2_forward(q, k, v, causal=causal, return_lse=True)
        do = torch.randn_like(o)
        dq, dk, dv = fa2_backward(q, k, v, o, do, lse, causal=causal)

        # PyTorch FP32 autograd reference
        o_ref, qf, kr, vr = ref_attention_torch(q, k, v, causal)
        o_ref.backward(do.float())
        # Fold repeated KV head gradients back to Hkv for GQA
        dk_ref = (kr.grad.sum(dim=1, keepdim=True)
                  .expand(-1, Hkv, -1, -1).reshape(B, Hkv, S, D) if False
                  else kr.grad.reshape(B, Hq, S, D).reshape(B, Hkv, Hq // Hkv, S, D).sum(dim=2))
        dv_ref = (vr.grad.reshape(B, Hkv, Hq // Hkv, S, D).sum(dim=2)
                  if False else vr.grad.reshape(B, Hq, S, D)
                  .reshape(B, Hkv, Hq // Hkv, S, D).sum(dim=2))

        e_fwd = (o.float() - o_ref).abs().max().item()
        e_dq = (dq.float() - qf.grad).abs().max().item()
        e_dk = (dk.float() - dk_ref).abs().max().item()
        e_dv = (dv.float() - dv_ref).abs().max().item()
        # Explicitly reject NaN/Inf because Python max() can mask NaNs.
        errs = (e_fwd, e_dq, e_dk, e_dv)
        finite = all(v == v and abs(v) != float("inf") for v in errs)
        p = finite and max(errs) < 2e-2
        ok &= p
        print(f"| {B} | {Hq} | {Hkv} | {S} | {D} | {causal} | {e_fwd:.2e} | {e_dq:.2e} "
              f"| {e_dk:.2e} | {e_dv:.2e} | {p} |")
    return ok


def bench_one(fn, iters=100, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def flops_bwd(B, H, S, D, causal):
    """Backward FLOPs: recompute S (2 S^2 D) + dP/dV (2 S^2 D) + dS/dQ/dK (4 S^2 D) = 8 S^2 D."""
    f = 8.0 * B * H * S * S * D
    return f / 2 if causal else f


def bench():
    rows = []
    for S in (512, 1024, 2048, 4096):
        B, Hq, Hkv, D, causal = 1, 32, 8, 128, True
        q = torch.randn(B, Hq, S, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.float16)

        o, lse = fa2_forward(q, k, v, causal=True, return_lse=True)
        do = torch.randn_like(o)
        ours = bench_one(lambda: fa2_backward(q, k, v, o, do, lse, causal=True))

        # PyTorch SDPA-flash backward
        qf = q.detach().clone().requires_grad_(True)
        kf = k.detach().clone().requires_grad_(True)
        vf = v.detach().clone().requires_grad_(True)

        def sdpa_bwd():
            with torch.nn.attention.sdpa_kernel(
                    torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                oo = torch.nn.functional.scaled_dot_product_attention(
                    qf, kf, vf, is_causal=True, enable_gqa=True)
            oo.backward(do, retain_graph=True)
            qf.grad = kf.grad = vf.grad = None

        sdpa = bench_one(sdpa_bwd)

        # Naive materialized FP32 backward (small S only due to O(S^2) memory)
        if S <= 2048:
            qn = q.detach().clone().requires_grad_(True)
            kn = k.detach().clone().requires_grad_(True)
            vn = v.detach().clone().requires_grad_(True)

            def naive_bwd():
                Bs, Hs, Ss, Ds = qn.shape
                kr = kn.repeat_interleave(Hs // kn.shape[1], dim=1).float()
                vr = vn.repeat_interleave(Hs // vn.shape[1], dim=1).float()
                s = (qn.float() @ kr.transpose(-1, -2)) * (Ds ** -0.5)
                mask = torch.tril(torch.ones(Ss, Ss, device=qn.device, dtype=torch.bool))
                s = s.masked_fill(~mask, float("-inf"))
                (torch.softmax(s, dim=-1) @ vr).backward(do.float())
                qn.grad = kn.grad = vn.grad = None

            naive = bench_one(naive_bwd)
        else:
            naive = float("nan")

        tf = flops_bwd(B, Hq, S, D, causal) / 1e12
        rows.append({"S": S, "ours_ms": round(ours, 4),
                     "sdpa_flash_ms": round(sdpa, 4),
                     "naive_fp32_ms": round(naive, 4),
                     "ours_tflops": round(tf / (ours / 1e3), 1),
                     "sdpa_tflops": round(tf / (sdpa / 1e3), 1)})
        print(rows[-1])
    return rows


if __name__ == "__main__":
    passed = check()
    print("CORRECTNESS", "PASS" if passed else "FAIL")
    rows = bench()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        prov = sys.argv[2] if len(sys.argv) > 2 else ""
        json.dump({"provenance": prov, "correctness_pass": passed,
                   "bench": rows}, open(out, "w"), indent=1)
