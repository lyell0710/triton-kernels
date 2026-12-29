# Visual Showcase

Curated architecture diagrams and benchmark figures backing every headline metric in the root [`README.md`](../README.md), generated directly from frozen CSV artifacts under [`../data/`](../data/).

## Architecture Diagram (Light / Dark Adaptive SVG)

| Diagram | Light Theme | Dark Theme | Scope |
|---|---|---|---|
| Shared-Table MoE & 26L `CUDA Graph` | [`diagrams/triton_moe_cudagraph_light.svg`](diagrams/triton_moe_cudagraph_light.svg) | [`diagrams/triton_moe_cudagraph_dark.svg`](diagrams/triton_moe_cudagraph_dark.svg) | Zero-D2H GPU task table → `triton_fused_swiglu` → 26-layer `DeepSeek-V2-Lite` full-model graph capture |

## Benchmark Figures

| # | Figure | Takeaway | Frozen Data |
|---|---|---|---|
| 01 | [`01_moe_3gen_h100_triton.png`](01_moe_3gen_h100_triton.png) | Shared-table `triton_tuned` MoE hits **`250.9 TFLOPS` (`2.00×`** PyTorch 2.14.1 `torch._grouped_mm`) on H100 NVL. | [Companion H100 CSV](https://github.com/lyell0710/Kernel_Optimazation-public/blob/main/results/h100_final/h100_moe_sm90/results.csv) |
| 02 | [`02_deepseek26_cudagraph_nsys.png`](02_deepseek26_cudagraph_nsys.png) | 26-Layer `DeepSeek-V2-Lite` full-model `CUDA Graph` (`diff = 0.0`, `44×` host launch collapse, `B=1` `11.13 ms`). | [`../data/moe_e2e/a100_deepseek26_cudagraph.csv`](../data/moe_e2e/a100_deepseek26_cudagraph.csv) |
| 03 | [`03_vllm_fused_moe_crossover.png`](03_vllm_fused_moe_crossover.png) | `vLLM`-aligned `fused_moe` crossover (`E=64` & `E=128`): fused SwiGLU wins `1.07–1.28×` at `T ≤ 512`, reverses at `T = 2048`. | [`../data/moe_e2e/a100_vllm_crossover.csv`](../data/moe_e2e/a100_vllm_crossover.csv) |
| 04 | [`04_fa2_vs_sdpa.png`](04_fa2_vs_sdpa.png) | Triton FA2 forward reaches **`87%`** of `SDPA-flash` at `S=4096` (bwd **`91.2%`**, `6/6` autograd match, contrasted with `28%` CUDA `wmma` tax). | [`../data/core/fa2_fwd_3rounds.csv`](../data/core/fa2_fwd_3rounds.csv) |
| 05 | [`05_gemm_num_stages_probe.png`](05_gemm_num_stages_probe.png) | Triton 3.6 `num_stages = N` allocates `N − 1` buffers; `stages = 3` hits **`159.4 TFLOPS`**, matching live `cuBLAS`. | [`../data/core/gemm_stages_3rounds.csv`](../data/core/gemm_stages_3rounds.csv) |
