# Shared-Table Triton Fused MoE (`src/grouped_gemm/`)

Variable-length Mixture-of-Experts Grouped GEMM & fused Gate/Up SwiGLU kernels in Triton, designed to consume the **exact same zero-D2H GPU exclusive-scan task table** (`expert_id, row_start, valid_rows`) shared with the CUDA `v1–v3` backend in [`Kernel_Optimazation-public`](https://github.com/lyell0710/Kernel_Optimazation-public/tree/main/gemm/grouped).

## Modules

| File | Responsibility |
|---|---|
| `triton_grouped_gemm.py` | Shared-table `triton_equal`, `triton_tuned` (persistent/autotuned), and `triton_fused_swiglu` kernels (`fp16` / `bf16`) |
| `fused_moe_layer.py` | Drop-in `FusedMoEBlock` supporting 4 pluggable backends (`hf_loop`, `torch._grouped_mm`, `triton_fused`, `cuda_v3_fused`) for `DeepSeek-V2-Lite (E=64)` and `Qwen3-30B-A3B (E=128)` |
| `workload_gen.py` | Deterministic multi-seed balanced & Zipf/hotspot routing generator |
| `ref_and_baselines.py` | FP32 reference, padded `torch.bmm`, `torch.mm` loop, and `torch._grouped_mm` baselines |
| `test_offline_mock.py` | CPU-only offline unit test verifying routing, task-table bounds ($Q \le \lceil R/B_M \rceil + E - 1$), and scatter/gather invariance |

## Verified Results (Frozen CSVs in [`../../data/moe_e2e/`](../../data/moe_e2e/))

- **H100 NVL (`T4096_hotspot`, `E=60, fp16`, Regime B):** `triton_tuned` reaches **`250.9 TFLOPS` (`0.377 ms`) = `2.00×`** PyTorch 2.14.1 `torch._grouped_mm`.
- **A100-40GB 26-Layer `DeepSeek-V2-Lite` (`bf16`):** **`144/144`** exact greedy token match; full-model decode **`CUDA Graph` (`diff = 0.0`)** cuts `B=1` latency `15.15 → 11.13 ms` (**`89.9 tok/s`, `1.36×`** over Eager, **`2.00×`** over non-capturable PyTorch 2.11 `_grouped_mm`).
- **`vLLM`-Aligned `fused_moe` Crossover:** Wins **`1.07–1.28×` at `T ≤ 512`**, yields `1.25–1.41×` to packed `W13 + BN=128` at `T = 2048` prefill.
