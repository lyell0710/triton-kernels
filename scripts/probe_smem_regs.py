# SPDX-License-Identifier: MIT
"""Compile-time SMEM & register probe for Triton num_stages / BLOCK_N semantics.

Inspects compiled `metadata.shared`, `n_regs`, and `n_spills` to verify that
Triton 3.6 allocates (N - 1) shared memory buffers for `num_stages = N`
(32 / 32 / 64 / 96 KB for N = 1..4 on a 32 KB GEMM tile).

Usage: python scripts/probe_smem_regs.py [out.json] ["<provenance>"]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import torch
from gemm_pipelined import gemm, _gemm_kernel
from fa2_fwd import fa2_forward, _fa2_fwd_kernel

dev = torch.cuda.current_device()
res = {"env": {"gpu": torch.cuda.get_device_name(0),
               "triton": __import__("triton").__version__,
               "torch": torch.__version__},
       "gemm_stages": [], "fa2_blockn": []}


def drain(jit, tag, extra):
    for k in jit.device_caches[dev][0].values():
        row = {**extra, "shared_bytes": k.metadata.shared, "n_regs": k.n_regs,
               "n_spills": k.n_spills, "num_warps": k.metadata.num_warps}
        res[tag].append(row)
        print(tag, row)


# GEMM: BM128/BN128/BK64/w8 -> single-stage tile = (128 + 128) * 64 * 2B = 32 KB
a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
for st in (1, 2, 3, 4):
    _gemm_kernel.device_caches[dev][0].clear()
    gemm(a, b, num_stages=st)
    drain(_gemm_kernel, "gemm_stages", {"num_stages": st})

# FA2: B1 * H32/8 * S4096 * D128 FP16, BM=128
q = torch.randn(1, 32, 4096, 128, device="cuda", dtype=torch.float16)
k = torch.randn(1, 8, 4096, 128, device="cuda", dtype=torch.float16)
v = torch.randn(1, 8, 4096, 128, device="cuda", dtype=torch.float16)
for bn in (32, 64, 128):
    for st in (2, 3):
        _fa2_fwd_kernel.device_caches[dev][0].clear()
        try:
            fa2_forward(q, k, v, block_n=bn, num_stages=st)
            drain(_fa2_fwd_kernel, "fa2_blockn",
                  {"block_n": bn, "num_stages": st})
        except Exception as e:
            row = {"block_n": bn, "num_stages": st,
                   "error": type(e).__name__ + ": " + str(e)[:200]}
            res["fa2_blockn"].append(row)
            print("fa2_blockn", row)

if len(sys.argv) > 1:
    p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"provenance": sys.argv[2] if len(sys.argv) > 2 else "", **res},
              open(p, "w"), indent=1)
    print("saved", p)
