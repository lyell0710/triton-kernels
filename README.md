# triton-kernels — Production-Style Triton LLM Inference Kernels & 26-Layer MoE CUDA Graph

![Triton](https://img.shields.io/badge/Triton-3.6%20%7C%203.8-00A67E)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%202.14-EE4C2C?logo=pytorch&logoColor=white)
![GPUs](https://img.shields.io/badge/GPUs-A100%20%7C%20RTX%204090%20%7C%20H100%20NVL-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-Apache--2.0-blue)

A verified suite of Triton LLM inference operators spanning **Ampere A100-40GB**, **Ada RTX 4090**, and **Hopper H100 NVL**—featuring **Shared-Table Fused MoE Grouped GEMM**, **26-Layer `DeepSeek-V2-Lite` Full-Model `CUDA Graph`**, **FlashAttention-2 (Forward & Backward)**, **Pipelined & FP8 Per-Block GEMM**, **Flash-Decoding (Split-K)**, **Lock-Free Gather MoE Unpermute**, and **Compiler Codegen / Launch Attribution**.

---

## Executive Highlights (Resume-to-Evidence Map)

| Module / Track | Headline Verified Result | Hardware & Boundary Conditions | Code & Frozen Data |
|---|---|---|---|
| **1. Shared-Table Triton Fused MoE** | **`250.9 TFLOPS` (`2.00×`** PyTorch 2.14.1 `torch._grouped_mm`) on **H100 NVL**; `146.8T / 127.7T` on RTX 4090 (`4.08×` padded `bmm`) | `E=60, T=4096 hotspot`, `fp16`, Regime B (zero-D2H GPU task table shared with CUDA backend) | [`src/grouped_gemm/`](src/grouped_gemm/README.md) · [`fig0`](figures/fig0_moe_3gen_h100_triton.png) |
| **2. 26-Layer `DeepSeek-V2-Lite` Drop-In + `CUDA Graph`** | **`144/144`** exact greedy token match; Eager Decode **`4.76×`** vs. HF; Full-Model **`CUDA Graph` `diff = 0.0`**, `nsys` launch **`20,540 → 10` (`44×`)**, `B=1` **`11.13 ms` (`89.9 tok/s`, `2.00×`** vs. non-capturable PyTorch 2.11 `_grouped_mm`) | A100-40GB (`bf16`, `StaticCache`) & H100 NVL (`2.47 ms` @ `B=1`); wins `vLLM`-style `fused_moe` **`1.07–1.28×`** at `T ≤ 512`, yields `1.25–1.41×` at `T = 2048` | [`src/grouped_gemm/fused_moe_layer.py`](src/grouped_gemm/fused_moe_layer.py) · [`data/moe_e2e/`](data/moe_e2e/) |
| **3. FlashAttention-2 Forward & Backward** | **`87%`** fwd (`123 TFLOPS`) / **`91.2%`** bwd of PyTorch `SDPA-flash` (`S=4096`); **`6/6`** shapes × 3 grads autograd pass (`≤4.8e-3`) | RTX 4090 (`B1·H32/8·D128`, causal+GQA, fp16, 3-round mean±std); contrasts with `28%` CUDA `wmma` architecture tax | [`src/fa2_fwd.py`](src/fa2_fwd.py) · [`src/fa2_bwd.py`](src/fa2_bwd.py) |
| **4. Pipelined GEMM & `num_stages` Probe** | **`159.4 ± 1.2 TFLOPS`** matching live `cuBLAS` (`160.0 ± 0.7`); Qwen3-8B `up_proj` `151.6` vs. `150.4T` | RTX 4090, `4096³` fp16; `metadata.shared` proves Triton 3.6 allocates **`N − 1`** SMEM buffers (`stages=3` is first true double-buffer) | [`src/gemm_pipelined.py`](src/gemm_pipelined.py) · [`scripts/probe_smem_regs.py`](scripts/probe_smem_regs.py) |
| **5. FP8 GEMM, Flash-Decoding, MoE Unpermute & Trio** | FP8 **`228.1T` (`1.5×` fp16 cuBLAS)**; Flash-Decoding **`2.24×`** @ 32K; Gather Unpermute **`12.5×`**; Micro Graph **`11.6×`**; Fused Trio **`89–92%`** HBM peak | RTX 4090, 3-round mean±std; honest boundaries: online FP8 quant `72.9T`, Flash-Decoding `0.86–0.88×` at `S_kv ≤ 8K` | [`src/`](src/) · [`data/derived/`](data/derived/) |

---

## Visual Showcase

### Flagship: Shared-Table MoE, 26-Layer `DeepSeek-V2-Lite` `CUDA Graph` & `vLLM` Crossover

| 3-Gen MoE Grouped GEMM (`triton_tuned` **`250.9T = 2.00×`** on H100) | 26-Layer `DeepSeek-V2-Lite` Full-Model `CUDA Graph` (`44×` Launch Collapse) |
|---|---|
| ![H100 Triton MoE 2.00x](figures/fig0_moe_3gen_h100_triton.png) | ![DeepSeek-V2-Lite CUDA Graph](figures/fig4_deepseek26_cudagraph_nsys.png) |

| Industrial `vLLM`-Aligned `fused_moe` Crossover (`T ≤ 512` vs. `T = 2048`) |
|---|
| ![vLLM Crossover Regime](figures/fig5_vllm_fused_moe_crossover.png) |

### Core Triton Kernels: FA2, `num_stages` Pipeline Probe & Micro-Launch Collapse

| FlashAttention-2 Forward vs. `SDPA-flash` | GEMM `num_stages` Sweep (`N − 1` Buffers) | Micro-Kernel `CUDA Graph` (`11.6×`) |
|---|---|---|
| ![FA2 vs SDPA](figures/fig1_fa2_vs_sdpa.png) | ![GEMM stages sweep](figures/fig2_gemm_stages.png) | ![Launch CUDA Graph](figures/fig3_launch_cudagraph.png) |

---

## Key Engineering Insights

### 1. Triton vs. CUDA: Three-Layer Attribution (Device / Launch / Fusion)
Calling Triton "slower than CUDA" without decomposing the stack is misleading:
1. **Device Layer:** On HBM-bound kernels (`8192²` softmax, `fused_add_rmsnorm`, `RoPE`, `silu_and_mul`), Triton hits `89–92%` of peak bandwidth and matches hand-written CUDA within `<2%`.
2. **Host Launch Layer:** Small-tensor `4×` gaps are almost entirely Python dispatch (`~30 µs` Triton vs. `~8 µs` PyTorch C++ vs. `~5 µs` raw CUDA).
3. **Fusion & Graph Layer:** A single fused Triton kernel (`52 µs`) beats faster unfused CUDA kernels needing 3 launches (`65 µs`). Capturing execution into a **CUDA Graph** collapses launch cost (`36.2 → 3.11 µs` micro; **`20,540 → 10` / `44×`** across 26-layer `DeepSeek-V2-Lite`), removing the Python dispatch tax completely.

```mermaid
flowchart TD
    A["Observed 4x slowdown on small-shape Triton kernel"] --> B{"Same device-side kernel time?"}
    B -->|"No"| C["Optimize kernel: tiling / num_stages / register ILP / multiple_of hints"]
    B -->|"Yes (HBM-bound parity)"| D["Bottleneck is host launch (~30us Triton vs ~8us C++ vs ~5us CUDA)"]
    D --> E{"Adjacent fusible ops?"}
    E -->|"Yes"| F["Fuse kernels first: 1 fused Triton launch (52us) beats 3 CUDA launches (65us)"]
    E -->|"No"| G["Capture into CUDA Graph: 36.2us -> 3.11us/call (44x E2E collapse on 26L MoE)"]
    F --> G
```

### 2. Probing Compiler Semantics (`num_stages = N` Allocates `N − 1` SMEM Buffers)
Sweeping `num_stages` on [`src/gemm_pipelined.py`](src/gemm_pipelined.py) gives only `+1%` at `stages=2` before jumping **`+21%`** to `cuBLAS` parity (`159.4 TFLOPS`) at `stages=3`. Inspecting compiled `metadata.shared` (`32 / 32 / 64 / 96 KB` for `stages = 1..4`) proves Triton 3.6 allocates **`N − 1` buffers**—meaning `stages=2` is still single-buffered, and `stages=3` is the first true double-buffer. Notably, this kernel achieves `98%` of peak compute at only `17%` theoretical occupancy via register-level ILP.

### 3. Zero-D2H Shared Task Table Unlocks Both H100 `2.00×` & Full-Model `CUDA Graph`
[`src/grouped_gemm/`](src/grouped_gemm/README.md) consumes the exact GPU exclusive-scan task table shared with [`Kernel_Optimazation-public`](https://github.com/lyell0710/Kernel_Optimazation-public), eliminating all host-side token-count synchronization (`torch.nonzero` or unpinned copies):
- Reaches **`250.9 TFLOPS` (`2.00×` PyTorch 2.14.1 `torch._grouped_mm`)** on H100 NVL (`T4096_hotspot`).
- Captures all 26 layers of `DeepSeek-V2-Lite` bit-exactly (`logits_max_abs_diff = 0.0`) where `hf_loop` and PyTorch 2.11 `_grouped_mm` both fail graph capture.
- Quantifies the honest crossover vs. `vLLM`-aligned block-padded `fused_moe`: register-fused SwiGLU wins **`1.07–1.28×` at `T ≤ 512`**, while packed `W13 + BN=128` wins **`1.25–1.41×` at `T = 2048`** prefill.

### 4. Lock-Free Gather Unpermute (`12.5×`) & Ada FP8 Tax (`1.5×`)
- **MoE Unpermute:** Flipping atomic `scatter-add` into token-centric `gather` removes atomic contention and enforces deterministic summation (`12.5×` speedup), exposing `argsort` index construction (`0.27 ms`) as more expensive than data movement.
- **FP8 on Ada (`sm_89`):** DeepGEMM block scaling hits `228.1 TFLOPS` (`1.5×` fp16 `cuBLAS`) on pre-quantized tensors; online quantization drops end-to-end throughput to `72.9 TFLOPS`, showing why serving engines fuse activation quantization into upstream ops.

---

## Code Highlights

<details>
<summary><b>Online Softmax Loop — 80-Line FlashAttention-2 Forward (<code>src/fa2_fwd.py</code>)</b></summary>

```python
# Running statistics kept in FP32 registers (zero O(S^2) HBM materialization)
m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

for start_n in range(0, hi, BLOCK_N):
    # Load K/V tiles, compute scaled QK^T with causal mask
    m_new = tl.maximum(m_i, tl.max(qk, 1))
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(qk - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    m_i = m_new

acc = acc / l_i[:, None]
```

</details>

<details>
<summary><b>Software-Pipelined GEMM Loop (<code>src/gemm_pipelined.py</code>)</b></summary>

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k0 in range(0, K, BLOCK_K):
    a = tl.load(a_ptrs, mask=..., other=0.0)   # num_stages=N pipelines loads with tl.dot
    b = tl.load(b_ptrs, mask=..., other=0.0)   # Triton 3.6 allocates N-1 SMEM buffers:
    acc = tl.dot(a, b, acc)                    # stages=3 is the first true double-buffer
    a_ptrs += BLOCK_K * stride_ak
    b_ptrs += BLOCK_K * stride_bk
```

</details>

---

## Repository Hierarchy & Quick Start

```text
triton-kernels/
├── src/
│   ├── grouped_gemm/         # [FLAGSHIP] Shared-table Triton Fused MoE + 4-backend FusedMoEBlock
│   ├── fa2_fwd.py / fa2_bwd.py
│   ├── gemm_pipelined.py / fp8_gemm.py
│   ├── flash_decode.py / moe_permute.py
│   └── elementwise_kernels.py / llm_fused.py / torch_ext/
├── scripts/                  # Accuracy gates, 3-round benchmarks, SMEM/reg probes, figure scripts
├── data/
│   ├── moe_e2e/              # Frozen A100 & H100 DeepSeek-V2-Lite E2E, CUDA Graph & vLLM CSVs
│   ├── derived/              # 3-round aggregated mean±std CSVs
│   └── raw/                  # Immutable raw logs with SHA-256 manifests
└── figures/                  # Generated showcase figures (fig0, fig1–fig5)
```

```bash
# Offline CPU unit test for shared-table MoE (no GPU required)
python src/grouped_gemm/test_offline_mock.py

# GPU accuracy gates & 3-round benchmarks (PyTorch >= 2.11, Triton >= 3.6)
python scripts/test_fa2.py            # FA2 fwd: 6-shape accuracy gate + S=512..4096 bench
python scripts/test_fa2_bwd.py        # FA2 bwd: 6-shape x 3-grad autograd gate + bench
python scripts/test_ew_gemm.py        # GEMM num_stages sweep + elementwise roofline
python scripts/test_fp8_gemm.py       # FP8 per-block GEMM (4 measurement regimes)
python scripts/test_moe_permute.py    # MoE permute/unpermute round-trip & bench
python scripts/test_cudagraph.py      # 4-regime launch overhead (eager/graph x triton/torch)
```

## Companion Repositories

- [**Kernel_Optimazation-public**](https://github.com/lyell0710/Kernel_Optimazation-public) — Hopper `sm_90a` WGMMA+TMA GEMM (`v8a→v8e`, `cuBLAS` parity), 3-gen CUDA MoE Grouped GEMM (`v1→v3`), full `DeepSeek-V2-Lite` E2E scripts, and 10-operator CUDA ladders.
- [**llm-engine**](https://github.com/lyell0710/llm-engine) — End-to-end inference testbed integrating the FA2, GEMM, and Flash-Decoding kernels from this repo.
- [**vllmExperience**](https://github.com/lyell0710/vllmExperience) — vLLM serving dispatch and CUDA Graph studies.
