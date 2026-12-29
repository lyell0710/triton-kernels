<div align="center">

# triton-kernels

**Shared-Table Triton Fused MoE (26L `CUDA Graph`), FlashAttention-2 & Pipelined GEMM**

[![CI](https://github.com/lyell0710/triton-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/lyell0710/triton-kernels/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0-0969DA)](https://github.com/lyell0710/triton-kernels/releases/tag/v1.0.0)
![Triton](https://img.shields.io/badge/Triton-3.6%20%7C%203.8-00A67E)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%202.14-EE4C2C?logo=pytorch&logoColor=white)
![GPUs](https://img.shields.io/badge/GPUs-A100%20%7C%20RTX%204090%20%7C%20H100%20NVL-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-Apache--2.0-blue)

[Highlights](#highlights) · [Architecture](#architecture--zero-d2h-cuda-graph-pipeline) · [Visual Showcase](#visual-showcase) · [Mechanisms](#key-mechanisms) · [Quick Start](#repository-layout--quick-start)

</div>

Focused Triton LLM inference kernels across **A100-40GB**, **RTX 4090**, and **H100 NVL**: **Shared-Table Fused MoE** (26-layer `DeepSeek-V2-Lite` drop-in + full-model `CUDA Graph`), **FlashAttention-2 (fwd/bwd)** with CUDA `wmma` architecture-tax ablation, and **3-Stage Pipelined GEMM** with compiler `num_stages` SMEM probing.

---

## Highlights

| Module | Headline Verified Result | Hardware & Boundary | Source & Frozen Data |
|---|---|---|---|
| **Shared-Table Triton Fused MoE & 26L `CUDA Graph`** | **`250.9 TFLOPS` (`2.00×`** PyTorch 2.14.1 `torch._grouped_mm`) on H100 NVL; 26-layer **`DeepSeek-V2-Lite` `144/144`** exact greedy match (Decode **`4.76×`** vs. HF); zero-D2H full-model **`CUDA Graph` (`diff = 0.0`, `44×` launch collapse, `B=1 11.13 ms`)** | H100 NVL (`T4096_hotspot`) & A100-40GB (`bf16`, `StaticCache`); wins `vLLM`-aligned `fused_moe` **`1.07–1.28×` at `T ≤ 512`**, yields `1.25–1.41×` at `T = 2048` | [`src/grouped_gemm/`](src/grouped_gemm/README.md) · [`data/moe_e2e/`](data/moe_e2e/) |
| **FlashAttention-2 (Fwd/Bwd) & `wmma` Tax** | **`87%`** fwd (`123 TFLOPS`) / **`91.2%`** bwd of PyTorch `SDPA-flash` (`S=4096`, `6/6` autograd gates `≤4.8e-3`); ablation traces CUDA `wmma` FA2 (**`28%`**) to opaque fragment layout forcing 5 smem syncs/tile | RTX 4090 (`B1·H32/8·D128`, causal+GQA, fp16, 3-round mean±std) | [`src/fa2_fwd.py`](src/fa2_fwd.py) · [`src/fa2_bwd.py`](src/fa2_bwd.py) · [`src/cuda_wmma_fa2_ref/`](src/cuda_wmma_fa2_ref/) |
| **Pipelined GEMM & `num_stages` Probe** | **`159.4 ± 1.2 TFLOPS`** matching live `cuBLAS` (`160.0 ± 0.7`); compiler probe (`metadata.shared`) proves Triton 3.6 `num_stages = N` allocates **`N − 1`** SMEM buffers (`stages=3` is first true double-buffer) | RTX 4090 (`4096³` fp16, 3-round mean±std; `17%` occupancy, register-ILP bound) | [`src/gemm_pipelined.py`](src/gemm_pipelined.py) · [`scripts/probe_smem_regs.py`](scripts/probe_smem_regs.py) |

---

## Architecture — Zero-D2H `CUDA Graph` Pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="showcase/diagrams/triton_moe_cudagraph_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="showcase/diagrams/triton_moe_cudagraph_light.svg">
    <img alt="Shared-Table Triton Fused MoE and 26-Layer DeepSeek-V2-Lite Full-Model CUDA Graph Architecture" src="showcase/diagrams/triton_moe_cudagraph_light.svg" width="100%">
  </picture>
</p>

---

## Visual Showcase

| H100 Shared-Table Triton MoE (**`250.9 TFLOPS = 2.00×`** PyTorch 2.14.1 `torch._grouped_mm`) |
|---|
| ![H100 Triton MoE](showcase/01_moe_3gen_h100_triton.png) |

| 26-Layer `DeepSeek-V2-Lite` Full-Model `CUDA Graph` (`diff = 0.0`, `44×` Host Launch Collapse) |
|---|
| ![DeepSeek-V2-Lite CUDA Graph](showcase/02_deepseek26_cudagraph_nsys.png) |

| `vLLM`-Aligned `fused_moe` Crossover (`T ≤ 512` Win vs. `T = 2048` Prefill Boundary) |
|---|
| ![vLLM Crossover](showcase/03_vllm_fused_moe_crossover.png) |

| FlashAttention-2 Forward/Backward vs. `SDPA-flash` (`87% / 91.2%`) & CUDA `wmma` Architecture Tax (`28%`) |
|---|
| ![FA2 vs SDPA](showcase/04_fa2_vs_sdpa.png) |

| GEMM `num_stages` Sweep (`N − 1` Buffers → `159.4 TFLOPS` Live `cuBLAS` Parity) |
|---|
| ![GEMM num_stages probe](showcase/05_gemm_num_stages_probe.png) |

---

## Key Mechanisms

1. **Zero-D2H Shared Task Table (`src/grouped_gemm/`):** Consumes the exact GPU exclusive-scan task table shared with [`Kernel_Optimazation-public`](https://github.com/lyell0710/Kernel_Optimazation-public), eliminating all host-side token-count readbacks (`torch.nonzero` / unpinned copies). Unlocks **`250.9 TFLOPS` (`2.00×` `_grouped_mm`)** on H100 NVL and bit-exact (`diff = 0.0`) full-model `CUDA Graph` capture across all 26 layers of `DeepSeek-V2-Lite` (`B=1` `15.15 → 11.13 ms`, `2.00×` faster than non-capturable PyTorch 2.11 `_grouped_mm`).
2. **FlashAttention-2 Architecture Tax (`src/fa2_fwd.py`, `src/fa2_bwd.py`, `src/cuda_wmma_fa2_ref/`):** Online softmax keeps running `m/l/acc` strictly in FP32 registers (`87%` fwd / `91.2%` bwd of `SDPA-flash`, `6/6` autograd match). By contrast, hand-written CUDA `wmma` FA2 stalls at `28%` because opaque `wmma` fragment layouts force `QK^T` round-trips through SMEM plus 5 `__syncthreads()` per tile.
3. **Probing Compiler Semantics (`src/gemm_pipelined.py`, `scripts/probe_smem_regs.py`):** Inspecting `k.metadata.shared` (`32 / 32 / 64 / 96 KB` for `num_stages = 1..4`) proves Triton 3.6 allocates `N − 1` buffers: `stages=2` is still single-buffered (`+1%`), whereas `stages=3` opens true double-buffering (`+21%`, **`159.4 TFLOPS`**, matching live `cuBLAS`).

---

## Repository Layout & Quick Start

```text
├── .github/workflows/ci.yml  # Automated offline mock tests, py_compile, CSV & hygiene checks
├── showcase/                 # Dual-theme vector SVG + 5 HD benchmark figures
├── src/
│   ├── grouped_gemm/         # Shared-table Triton Fused MoE + 4-backend DeepSeek-V2-Lite FusedMoEBlock
│   ├── fa2_fwd.py            # FlashAttention-2 forward (causal + GQA + arbitrary S)
│   ├── fa2_bwd.py            # FlashAttention-2 backward (recompute-P, LSE-only, dQ/dK/dV)
│   ├── gemm_pipelined.py     # 3-stage software-pipelined GEMM (159.4 TFLOPS)
│   └── cuda_wmma_fa2_ref/    # CUDA wmma FA2 contrast kernels (fa2_v2.cu, fa2_v4.cu)
├── scripts/
│   ├── test_fa2.py           # 6-shape FA2 forward accuracy gate + bench
│   ├── test_fa2_bwd.py       # 6-shape x 3-grad FA2 backward autograd gate + bench
│   └── probe_smem_regs.py    # Triton num_stages -> SMEM buffer & register probe
└── data/
    ├── moe_e2e/              # Frozen A100 & H100 DeepSeek-V2-Lite E2E, CUDA Graph & vLLM CSVs
    └── core/                 # Frozen 3-round CSVs for FA2 fwd/bwd & GEMM num_stages
```

```bash
# Offline CPU mock test for shared-table MoE (no GPU required — runs in CI)
python3 src/grouped_gemm/test_offline_mock.py

# GPU accuracy gates, benchmarks & compiler probe (PyTorch >= 2.11, Triton >= 3.6)
python3 scripts/test_fa2.py
python3 scripts/test_fa2_bwd.py
python3 scripts/probe_smem_regs.py
```

**Companion Repo:** [**Kernel_Optimazation-public**](https://github.com/lyell0710/Kernel_Optimazation-public) — Hopper `sm_90a` WGMMA+TMA GEMM (`v8a→v8e`, `cuBLAS` parity), 3-gen CUDA MoE Grouped GEMM (`v1→v3`), and 26-layer `DeepSeek-V2-Lite` E2E scripts.
