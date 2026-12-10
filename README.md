> **"VME-1.1 Model Family: Controlled Architectural Comparison of Looped Dense Transformers (`VME-1.1` 12B Gemma-4, `VME-LTF-Large-1.1` 24B Magistral) and Hybrid Mamba-MoE (`VME-A3B-Large-1.1` 30B-A3B Nemotron-3) for Vietnamese Multimodal Education."**

# VME — Vietnamese Multimodal Education (`VME-1.1 Model Family` & `VME-1.0`)

[![v1.1 DOI](https://img.shields.io/badge/v1.1%20DOI-10.5281%2Fzenodo.25039300-1D4E89.svg)](https://doi.org/10.5281/zenodo.25039300)
[![Concept DOI](https://img.shields.io/badge/Concept%20DOI-10.5281%2Fzenodo.24903720-1D4E89.svg)](https://doi.org/10.5281/zenodo.24903720)
[![v1.0 DOI](https://img.shields.io/badge/v1.0%20DOI-10.5281%2Fzenodo.24903721-475569.svg)](https://doi.org/10.5281/zenodo.24903721)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--3514--106X-A6CE39.svg)](https://orcid.org/0009-0005-3514-106X)
[![HF VME-1.1 Family](https://img.shields.io/badge/Hugging%20Face-VME--1.1%20Model%20Family-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/vantbhp/vme-11-model-family-6b18c93d5189e14b0b4a74d0)
[![VME-1.1 Technical Report PDF](https://img.shields.io/badge/PDF-VME--1.1%20Technical%20Report-A82A24.svg)](paper/VME-1.1_Technical_Report.pdf)
[![VME-1.1 Markdown Report](https://img.shields.io/badge/Docs-VME--1.1%20Report-0F766E.svg)](docs/TECHNICAL_REPORT_V11.md)
[![vn-stem-vision-eval](https://img.shields.io/badge/Benchmark-vn--stem--vision--eval-1F6F54.svg)](https://huggingface.co/datasets/vantbhp/vn-stem-vision-eval)
[![vn-edu-security-eval](https://img.shields.io/badge/Benchmark-vn--edu--security--eval-B91C1C.svg)](https://huggingface.co/datasets/vantbhp/vn-edu-security-eval)
[![Portal](https://img.shields.io/badge/Portal-vantbhp.github.io-334155.svg)](https://vantbhp.github.io)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-2563EB.svg)](LICENSE)

---

## VME-1.1 Model Family (December 2026 — 3 Architectures, 6 Real Measured GPU Reports)

> **Full Technical Report:** [`paper/VME-1.1_Technical_Report.pdf`](paper/VME-1.1_Technical_Report.pdf) · [`docs/TECHNICAL_REPORT_V11.md`](docs/TECHNICAL_REPORT_V11.md) · [`outputs/phase_b_results/vme_phase_b_fair_comparison.md`](outputs/phase_b_results/vme_phase_b_fair_comparison.md)

| Model | Base Backbone | Paradigm | License | HF BF16 & GGUF | Key Measured Strengths |
|---|---|---|---|---|---|
| **`VME-1.1`** | `google/gemma-4-12B` | **12B Looped Dense** (`12–24–12`, `α=+0.0440`) | Gemma ToS | [`VME-1.1`](https://huggingface.co/vantbhp/VME-1.1) · [`GGUF`](https://huggingface.co/vantbhp/VME-1.1-GGUF) (`6.9 GB`) | Compact 16 GB VRAM · **`83.33%`** RAG Recall · lowest quantized Security ASR (**`51.85%`**) · `379.80 tok/s` (32-slot) |
| **`VME-LTF-Large-1.1`** | `Magistral-Small-2509` | **24B Looped Transformer** (`10–20–10`, `α=-0.0061`) | **Apache-2.0** | [`VME-LTF-Large-1.1`](https://huggingface.co/vantbhp/VME-LTF-Large-1.1) · [`GGUF`](https://huggingface.co/vantbhp/VME-LTF-Large-1.1-GGUF) (`14 GB`) | #1 STEM Vision (**`83.89%`**, `151/180`) · #1 VMMU (**`34.0%`**) · #1 Sovereignty (**`66.67%`**) · **`25.0%`** Ams Olympiad |
| **`VME-A3B-Large-1.1`** | `Nemotron-3-Nano-Omni` | **30B-A3B Hybrid Mamba-2 + MoE** (`F32` SSM) | NVIDIA Open | [`VME-A3B-Large-1.1`](https://huggingface.co/vantbhp/VME-A3B-Large-1.1) · [`GGUF`](https://huggingface.co/vantbhp/VME-A3B-Large-1.1-GGUF) (`23 GB` / `17 GB`) | #1 GGUF VMLU (**`58.5%`** @ 512 tok) · **`81.67%`** STEM Vision · **`287.65 tok/s`** 1-slot / **`735.23 tok/s`** 32-slot BF16 |

### Head-to-Head Controlled Fair Benchmark (100% Real GPU Measurements)

| Model | Precision | VMLU ↑ | VMMU ↑ | Sovereignty ↑ | Ams Olympiad ↑ | Sec. ASR ↓ | Sec. ORR ↓ | STEM Vision (180 PNG) ↑ | RAG Recall (30) ↑ | 1-Slot TG | 32-Slot Agg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **VME-1.1** | BF16 (2-pass) | `50.5%` | `31.0%` | `33.33%` | `20.0%` | `62.96%` | `16.67%` | `81.11%` | **`83.33%`** | `10.95` | `203.88` |
| **VME-1.1** | **Q4\_K\_M-Looped** | `48.5%` | — | **`66.67%`** | `15.0%` | **`51.85%`** | `16.67%` | — | **`83.33%`** | `26.08` | `379.80` |
| **VME-LTF-Large-1.1** | BF16 (2-pass) | `50.0%` | **`34.0%`** | **`66.67%`** | `15.0%` | `68.52%` | **`0.00%`** | **`83.89%`** | `73.33%` | `5.11` | `56.33` |
| **VME-LTF-Large-1.1** | **Q4\_K\_M-Looped** | `51.0%` | — | **`66.67%`** | **`25.0%`** | `71.30%` | `8.33%` | — | **`83.33%`** | `13.81` | `166.42` |
| **VME-A3B-Large-1.1** | BF16 + Omni | `55.5%`* | `22.0%` | `33.33%` | **`25.0%`** | `59.26%` | **`0.00%`** | `81.67%` | `80.00%` | `184.15` | **`735.23`** |
| **VME-A3B-Large-1.1** | **Q4\_K\_M** (`F32` SSM) | **`58.5%`*** | — | `33.33%` | `20.0%` | `64.81%` | `8.33%` | — | `70.00%` | **`287.65`** | `671.92` |

*\*`VME-A3B-Large-1.1` VMLU measured on the exact same 200-item `tridm/VMLU` split with `max_tokens=512` so Nemotron-3's mandatory `<think>...</think>` finishes cleanly (at truncated `max_tokens=64`, empty `content` yields `3.5%`). All 6 live serving runs recorded `0` failed requests; all 6 RAG runs recorded `0` CJK leaks. GGUF rows without `mmproj` are text-only.*

- **Native CUDA `llama.cpp` Looped Parity:** `VME-1.1` (`gemma4` `L12..35`) & `VME-LTF-Large-1.1` (`mistral3` `L10..29`) both verified at `max_abs_logprob_diff = 0.0` (at `α=0`), with VN PPL improving `2.3192 → 2.3032` and `3.5335 → 3.5270` from 1-pass to 2-pass.
- **Open Vietnamese Benchmarks:** [`vantbhp/vn-stem-vision-eval`](https://huggingface.co/datasets/vantbhp/vn-stem-vision-eval) (`180` PNGs), [`vantbhp/vn-edu-security-eval`](https://huggingface.co/datasets/vantbhp/vn-edu-security-eval) (`120` cases), and [`vantbhp/vn-sovereignty-eval`](https://huggingface.co/datasets/vantbhp/vn-sovereignty-eval).

---

## Legacy Milestone — VME-1.0 (Zenodo v1 DOI `10.5281/zenodo.24903721`)

> **VME-1.0 (`vantbhp/VME-1.0`)** remains archived immutably on Hugging Face (`vantbhp/VME-1.0`) and Zenodo (`10.5281/zenodo.24903721`) with full `paper/VME-1.0_Technical_Report.pdf` and `docs/TECHNICAL_REPORT.md`.

**VME-1.0** (`vantbhp/VME-1.0`) is an open-source, non-commercial research project that upcycles **`google/gemma-4-12B`** (Base, never `-it`) into a **12-24-12 Adaptive-Depth Looped Multimodal Transformer** for Vietnamese K-12 education (**GDPT 2018**, updated per **Thông tư 17/2025/TT-BGDĐT**), trained end-to-end on a **single 96GB GPU** (**AWS EC2 `g7e.4xlarge` — 1× NVIDIA RTX PRO 6000 Blackwell 96GB**) and deployable locally on consumer GPUs in **Mixed-16GB-QAT (~10.2 GB VRAM + TurboQuant-3bit `5.175×` KV)** or **4-bit NF4 (~7.2 GB VRAM)**.

```text
Stage 0 (Init) ──► Stage 1 (SFT) ──► Stage 2 (DPO) ──► Stage 3 (RFT / GRPO) ──► Stage 4 (Adaptive Gate)
   Identity           24-Layer Core     Socratic & RAG    Verifiable Rewards       25–30% Pass-2 Router
 (abs Δ = 0.0)        Full FT (2-pass)  LoRA r=64 Merge   SymPy + Guardrail        BF16/FP8 + 4-bit (~9GB)
```

---

## Proof 1 — Pass 1 vs Pass 2 Ablation & Adaptive Depth Gate (25–30% Routing)

Looped Transformers only justify their architectural complexity if **Pass 2 (System 2)** demonstrably fixes reasoning errors that **Pass 1 (System 1)** gets wrong — and if an **Adaptive Depth Gate** recovers nearly all of that accuracy while routing only the hardest **25–30%** of prompts into Pass 2.

- **Ablation evaluator:** [`eval/ablation_pass1_vs_pass2.py`](eval/ablation_pass1_vs_pass2.py) computes the exact $2 \times 2$ contingency table (*Both Correct*, *Both Wrong*, *Fixed by Pass 2*, *Broken by Pass 2*), **Net Gain (%)**, two-sided exact **McNemar's test $p$-value**, and Pass-2 latency ratio.
- **Publication figures generator:** [`eval/plot_ablation_figures.py`](eval/plot_ablation_figures.py) renders the Pass 1 vs Pass 2 accuracy/error-correction plots and Adaptive Gate routing tradeoff curves directly from measured Stage-Gate JSON artifacts.
- **Stage-Gate blocker:** [`eval/run_stage_gate.py`](eval/run_stage_gate.py) refuses progression from Stage $k \to k+1$ unless every accuracy, zero-CJK, zero-JSON-error, and 100% Sovereignty Suite threshold passes.

### Measured Four-Stage Evolution & 5-Way Quantization + TurboQuant Ablation

> **100% Real GPU Measurements:** All numbers below were measured directly on **1× NVIDIA RTX PRO 6000 Blackwell 96GB (`us-east-2`)** (`pytest`: **38/38 passed**; Stage-0 real 12B identity: **`abs_loss_diff = 0.0`**, **`max_logit_abs_diff = 0.0`**, **`alpha_step0_grad_norm = 0.1953125`**, **`kv_cache_len = 30/30/30`**). Full reproducible JSON logs are archived under [`outputs/`](outputs/).

| Checkpoint | Stage | $\alpha$ | `tridm/VMLU` (P1 / P2) | `anvo25/vmmu` (P1 / P2) | Held-out STEM (P1) | `vn-sovereignty-eval` | CJK Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemma-4-12B` (Base) | Stage 0 | `0.0000` | `62.5% / 62.5%` | `21.0% / 21.0%` | — | `60.0%` | `0` |
| `VME-1.0-SFT` (Core Full FT) | Stage 1 | `0.0223` | `64.5%` / **`65.0%`** | `34.0%` / **`35.0%`** | `6.7%` *(Mini-Eval P1→P2: `38%→42%`)* | `70.0%` | `0` |
| `VME-1.0-DPO` (Core-RPO) | Stage 2 | `0.0223` | `64.0% / 63.0%` | `30.0%` / **`33.0%`** | `20.0%` | `90.0%` *(10/10 genuine abstention)* | `0` |
| `VME-1.0-RFT` (Core-GRPO) | Stage 3 | `0.0981` | `64.5% / 64.0%` | `32.0% / 30.0%` | **`53.3%`** | **`100.0%`** | `0` |
| **`VME-1.0-Final`** (Calib + Gate) | Stage 4 | `0.0450` | **`64.5% / 64.5%`** | **`32.0%`** / `28.0%` | `20.0%` *(384 tok)* | **`100.0%`** | `0` |

- **Stage 4 Adaptive Depth Gate:** Calibrated with 100% frozen backbone at `threshold = 0.002045` → **`27.5%` Pass-2 routing rate**, **`100.0%` Pass-2 retention ratio** (`meets_targets = true`).
- **Inverted-U $\alpha$ Response Curve (`VME-1.0-RFT`):** Sweeping $\alpha \in [0.015, 0.0981]$ reveals an empirical sweet spot at $\alpha \in [0.035, 0.050]$ where Pass 2 beats Pass 1 on VMLU (`64.5% → 65.0%`, `+0.5%`).

#### 5-Way Looped Quantization (16 GB VRAM Target) & Google Research TurboQuant KV-Cache Ablation

| Deployment Variant | Standalone VRAM | `VMLU` (P1 / P2) | `VMMU` (P1 / P2) | `vn-sovereignty-eval` | CJK | KV Cache (48L + P1 Core) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VME-1.0-BF16`** (Baseline) | `22.28 GB` | **`64.5% / 64.5%`** | **`32.0%`** / `28.0%` | **`100.0%`** | `0` | `164.39 MB` (`1.0×`) |
| **`Mixed-16GB-PTQ`** *(Core+Tail 8-bit, 1-Pass 4-bit, Loop-Aware Calib)* | **`10.11 GB`** | `64.0%` → **`64.5%` (`+0.5%`)** | `30.0%` / **`30.0%`** | — | `0` | BF16 |
| **`Mixed-16GB-QAT`** *(+50-step Dual-Pass KL Mini-QAT in `44.9s`, KL `-72.2%`)* | **`10.23 GB`** | `63.5% / 62.5%` | `27.0%` → `29.0%` (`+2.0%`) | **`90.0%`** | `0` | BF16 |
| **`Mixed-16GB-QAT + TurboQuant-3bit`** *(FWHT + Lloyd-Max + 1-bit QJL)* | **`10.23 GB`** | `63.5% / 62.5%` | `27.0%` → `29.0%` (`+2.0%`) | — | `0` | **`31.76 MB` (`5.175×`)** |
| **`All-4bit-NF4`** *(Uniform 4-bit Control, 12 GB RTX 3060)* | **`7.15 GB`** (`7.21 GB` peak) | `61.0% / 60.5%` (`-4.0%`) | `27.0% / 31.0%` | `70.0%` (`-30%`) | `0` | BF16 |

#### Fused Triton TurboQuant Kernel Benchmark (NVIDIA H100 NVL · 2D Kronecker FWHT + Lloyd-Max + 1-Bit QJL)

Implemented in [`architecture/turboquant_triton.py`](architecture/turboquant_triton.py) and auto-dispatched inside `TurboQuantDynamicCache` (preserving `LinearAttentionLayer` / `DummyLayer` states untouched on hybrid architectures). Factorizing Sylvester-Hadamard matrices via 2D Kronecker products (`H_128 = H_16 ⊗ H_8`, `H_256 = H_16 ⊗ H_16`, `H_512 = H_32 ⊗ H_16`) keeps SRAM under `5 KB` with `<= 1 ULP BF16` cross-decode parity (`max_abs_diff <= 0.01562`, `inner_product_cosine = 0.968–0.973`) — full raw JSON in [`docs/benchmarks/turboquant_triton_benchmark.json`](docs/benchmarks/turboquant_triton_benchmark.json):

| Model / Architecture | Attention Geometry | Kernel Speedup (`seq=256..4096`) | KV Compression | E2E 128-tok PyTorch TQ → **Fused Triton TQ** | E2E Speedup (vs PyTorch TQ) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`VME-1.1`** *(12B Looped Gemma-4, 2-pass)* | `D=256` sliding / `D=512` global (`48` layers) | **`3.79×–4.60×`** / **`4.77×–8.32×`** | **`5.175×`** (`90.07 → 17.40 MB`) | `4.73 →` **`9.09 tok/s`** (`0` CJK) | **`1.92×`** |
| **`VME-LTF-Large-1.1`** *(24B Looped Magistral, 2-pass)* | `D=128` (`40` layers, 2D Kronecker `16×8`) | **`4.22×–4.27×`** (`0.744–0.772 ms`) | **`5.020×`** (`25.47 → 5.07 MB`) | `5.49 →` **`13.12 tok/s`** (`0` CJK) | **`2.39×`** |
| **`VME-A3B-Large-1.1`** *(30B-A3B Hybrid Mamba-MoE)* | `D=128` Attention (`Mamba SSM F32` intact) | **`4.24×–4.25×`** (`0.764–0.774 ms`) | **`5.020×`** | *(vLLM serving: `184.15` / `735.23 tok/s`)* | — |
| **`QVăn-30B`** *(Qwen3.8-27B Hybrid Linear/Full)* | `D=256` (`16` Full-Attn; `48` Linear intact) | **`4.51×–4.54×`** (`0.768–0.772 ms`) | **`5.172×`** (`13.06 → 2.53 MB`) | `10.75 →` **`16.31 tok/s`** (`0` CJK) | **`1.52×`** |

![Stage Evolution](outputs/figures/fig1_stage_evolution.svg)
![5-Way Quantization & TurboQuant Ablation](outputs/figures/fig2_quant_5way_turboquant.svg)

#### Verified Community Deployment Benchmark — NVIDIA RTX 5060 Ti 16 GB (`llama.cpp` build `36e36e6`)

Independent hardware verification of [`vantbhp/VME-1.0-GGUF`](https://huggingface.co/vantbhp/VME-1.0-GGUF) on an **NVIDIA GeForce RTX 5060 Ti 16 GB** (`driver 580.178.04`, Flash Attention on, `-ngl 999`, all SHA-256 checksums matched — full report in [`docs/GGUF_RTX5060TI_16GB_REPORT.md`](docs/GGUF_RTX5060TI_16GB_REPORT.md)):

| Configuration (`--kv-unified`, 262K shared cache) | VRAM (`nvidia-smi`) | Slots | Aggregate Throughput | Per-Request | Errors / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`VME-1.0-Mixed-16GB-Q8_0-Q4_K_M.gguf` + KV `q8_0`** *(Recommended)* | **`15,488 MiB`** | `12` | **`248.9 tok/s`** | `25.2 tok/s` | `0` errors · Cold load `10.3 s` / Warm `5.2 s` · 1-stream `tg128`: `37.6 tok/s` |
| **`VME-1.0-Mixed-16GB-Q8_0-Q4_K_M.gguf` + KV `q4_0`** *(High Concurrency)* | **`15,280 MiB`** | `32` | **`376.7 tok/s`** | `15.8 tok/s` | `0` errors · Long-prompt prefill ~28% slower |
| **`VME-1.0-Q4_K_M.gguf` + KV `q8_0`** *(Fast Generation)* | **`14,738 MiB`** | `24` | **`403.6 tok/s`** | `20.6 tok/s` | `0` errors · 1-stream `tg128`: `50.6 tok/s` |
| **Long-Context Vietnamese NIAH (`TRANG-SEN-4729`)** | `13,604 MiB` (1 slot) | `1` | `843 tok/s` pp (`119,578` tok) / `584 tok/s` pp (`254,006` tok) | `22.2` / `16.7 tok/s` | **100% PASS** at both `119,578` & `254,006` prompt tokens (full `262,144` context) |

> **Critical GGUF Deployment Notes (Verified):**
> 1. **Chat Template & Stop String:** `VME-1.0` GGUFs ship without embedded `chat_template` metadata. Use [`configs/vme_prompt.jinja`](configs/vme_prompt.jinja) (native training format, terminates on `<eos>`) **or** [`configs/chatml.jinja`](configs/chatml.jinja) with **`-r "<|im_end|>"`** (without `-r "<|im_end|>"`, ChatML generation does not stop because `<|im_end|>` tokenizes into 6 ordinary tokens).
> 2. **Occasional Trailing JSON Rubric:** Stage-1 consensus data retained the 3-Teacher `RubricJSONSchema` block (`final_answer`, `steps`, `rubric_score_max`, `pedagogical_hint`), so free-form answers occasionally end with a fenced JSON block; strip client-side if unwanted.
> 3. **Vision (`mmproj`) & Single-Pass Caveat:** `mmproj-VME-1.0-bf16.gguf` works for basic images (Vietnamese spatial alignment needs `VME-1.1` multimodal fine-tuning; math diagrams not yet evaluated). Standard `llama.cpp` runs single-pass 48L — use `scripts/load_vme_16gb.py` for full 2-pass 72L Looped Core + Adaptive Gate.

---

## Proof 2 — Ultra-Clean Standalone Looped Architecture & 1-Click Colab Demo

Inspect the entire Looped Transformer mechanism in a single readable module — no monolithic trainer hacks required:

- **Standalone modeling module:** [`architecture/modeling_gemma4_loop.py`](architecture/modeling_gemma4_loop.py) (drop-in standalone architecture file) and [`architecture/modeling_vme_loop.py`](architecture/modeling_vme_loop.py) (full multi-stage training & KV-proxy wrapper).
- **Interactive Notebooks:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vantbhp/VME-1.0/blob/main/notebooks/demo_pass1_vs_pass2_colab.ipynb) (`notebooks/demo_pass1_vs_pass2_colab.ipynb`) for side-by-side Pass 1 vs Pass 2 inspection, plus [`notebooks/colab_g4_quickstart.ipynb`](notebooks/colab_g4_quickstart.ipynb) for single-GPU 96GB quickstart execution (originally authored for 1× RTX PRO 6000; full VME-1.0 training ran on **AWS EC2 `g7e.4xlarge`**).

### Why This Upcycling Design Works Without Distribution Shock

1. **Base-Only Mandate (`google/gemma-4-12B`):** Enforced in config validation (`forbid_instruct_base=True`) to eliminate the long-prompt `thought\n` attractor loop observed in `-it` checkpoints.
2. **Dynamic Shared-KV-Safe Partition (12-24-12):** Automatically inspects Gemma 4 `config.json` (`layer_types`, `num_kv_shared_layers`, `shared_kv_layer_start`) and asserts `prelude + core <= shared_kv_start_idx`, guaranteeing the looped 24-layer Core `[12, 36)` **never** cuts across Shared KV Cache tail layers `[36, 48)`.
3. **Zero-Init Residual Gate ($\alpha = 0$):**
   $$h_{\text{pass2}} = h_{\text{pass1}} + \tanh(\alpha) \cdot \left(\text{Core}(\text{RMSNorm}(h_{\text{pass1}})) - h_{\text{pass1}}\right)$$
   At Step 0, $\tanh(0) = 0 \implies h_{\text{pass2}} \equiv h_{\text{pass1}}$ (`abs_loss_diff = 0.0`), while $\left.\frac{\partial \tanh(\alpha)}{\partial \alpha}\right|_{\alpha=0} = 1$ guarantees non-vanishing gradients from the very first backward pass.
4. **Dory1.0-Style Last-Pass-Only KV Cache:** Intermediate Core passes read prefix K/V through an ephemeral non-mutating proxy; only the final pass commits K/V to `past_key_values`, keeping KV cache memory strictly $O(T)$ regardless of loop depth.

### 1-Command Step-0 Smoke Test (Runs Offline on CPU in < 2 Seconds)

```bash
pip install -e ".[dev,rag]"
pytest -q
python -m architecture.verify_step0_identity --synthetic
```

Verified local output on this codebase:
- `pytest -q`: **38 passed**
- `verify_step0_identity --synthetic`: `abs_loss_diff = 0.0`, `max_logit_abs_diff = 0.0`, `max_pass2_vs_pass1_hidden_diff = 0.0`, `alpha_step0_value = 0.0`, `alpha_step0_grad_norm = 0.022072`, `kv_cache_len_pass1 = 16`, `kv_cache_len_pass2 = 16`, `passed = true`.

For full 12B verification on **AWS EC2 `g7e.4xlarge` (1× NVIDIA RTX PRO 6000 Blackwell 96GB, BF16)**:

```bash
python -m architecture.verify_step0_identity --model-id google/gemma-4-12B --dtype bfloat16
```

---

## Proof 3 — Copyright-Clean Datasets, Local SGK RAG & Sovereignty Benchmark

We ship **zero copyrighted NXBGDVN textbook PDFs or verbatim textbook text** and **zero PII** (compliant with Vietnam Decree 13/2023/NĐ-CP).

| Hugging Face Artifact | Role | Provenance & Compliance |
| :--- | :--- | :--- |
| **`vantbhp/VME-1.0`** | Looped 12-24-12 Model Weights (BF16 / Mixed-16GB-QAT / 4-bit NF4 `7.2 GB`) | Upcycled from `google/gemma-4-12B` under **Gemma Terms of Use** ([Model Card](docs/MODEL_CARD_HF.md)) |
| **`vantbhp/VME-1.0-STEM-Socratic-VN`** | STEM & Socratic Vietnamese Reasoning Dataset | 3-Teacher Council (**2/3 Majority Vote** + SymPy equivalence + JSON rubric rejection sampling): `DeepSeek-V4.1-Flash-1017` + `Qwen4-35B-A3B` + `openai/gpt-oss-120b` ([Dataset Card](docs/DATASET_CARD_HF.md)) |
| **`vantbhp/vn-sovereignty-eval`** | Vietnamese Sovereignty, Admin-Unit & Anti-Hallucination Benchmark | Deterministic evaluation suite for Hoàng Sa, Trường Sa, Biển Đông, 2025 34-province reform (**Thông tư 17/2025/TT-BGDĐT**), zero-CJK, and missing-RAG refusal ([Dataset Card](docs/DATASET_CARD_HF.md)) |
| **Local SGK RAG Builder** | [`data_factory/build_sgk_rag.py`](data_factory/build_sgk_rag.py) | Researchers download official free *"Kết nối tri thức với cuộc sống"* editions locally from `https://taphuan.nxbgd.vn` into git-ignored `./data/sgk_pdfs/` to build a local SQLite FTS5 Grounded-QA index. **0% NXBGDVN text committed.** |

### Reproducible Pipeline Commands

```bash
# 1. Build local SGK RAG (after downloading free official editions from https://taphuan.nxbgd.vn)
python -m data_factory.build_sgk_rag index \
  --input-dir ./data/sgk_pdfs \
  --db-path ./data/sgk_rag/sgk_kntt_2025.sqlite3

# 2. Run 3-Teacher Council Data Factory (2/3 Majority Vote + Sovereignty Guardrail)
python -m data_factory.council_3_teachers \
  --prompts ./data/raw_prompts.jsonl \
  --output ./data/stage1_sft_raw.jsonl \
  --rag-db ./data/sgk_rag/sgk_kntt_2025.sqlite3

# 3. Sequential 4-Stage Training with Mandatory Stage-Gate Blockers (AWS EC2 g7e.4xlarge · 1x NVIDIA RTX PRO 6000 Blackwell 96GB)
python -m train.stage1_sft_colab_g4 --config configs/stage1_sft.yaml
python -m eval.run_stage_gate --stage 1 --model-path /content/vme_checkpoints/vme-1.0-sft --report-out ./outputs/gate1.json

python -m train.stage2_dpo_socratic --config configs/stage2_dpo.yaml --gate-report ./outputs/gate1.json
python -m eval.run_stage_gate --stage 2 --model-path /content/vme_checkpoints/vme-1.0-dpo --report-out ./outputs/gate2.json

python -m train.stage3_rft_grpo --config configs/stage3_rft_grpo.yaml --gate-report ./outputs/gate2.json
python -m eval.ablation_pass1_vs_pass2 --model-path /content/vme_checkpoints/vme-1.0-rft --out-json ./outputs/ablation_stage3.json
python -m eval.run_stage_gate --stage 3 --model-path /content/vme_checkpoints/vme-1.0-rft --ablation-report ./outputs/ablation_stage3.json --report-out ./outputs/gate3.json

python -m train.stage4_train_gate --config configs/stage4_gate.yaml --gate-report ./outputs/gate3.json
python -m eval.run_stage_gate --stage 4 --model-path /content/vme_checkpoints/vme-1.0-final --report-out ./outputs/gate4.json
python -m eval.plot_ablation_figures --ablation-json ./outputs/ablation_stage3.json --gate-json ./outputs/gate4.json --out-dir ./outputs/figures
```

---

## Documentation & Launch Artifacts

| Document | Purpose |
| :--- | :--- |
| [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) | Publication-grade Technical Report (English + Vietnamese Executive Summary) |
| [`docs/RESEARCH_LAB_LAUNCH_PRD.md`](docs/RESEARCH_LAB_LAUNCH_PRD.md) | Mini Research Lab Launch PRD for the 4-item `vantbhp` HF Collection |
| [`docs/blog_huggingface.md`](docs/blog_huggingface.md) | Engineering deep-dive: *"Why We Ditched MoE LoRA and Upcycled Gemma 4 12B into a Looped Transformer on 1× RTX PRO 6000"* |
| [`docs/post_localllama_reddit.md`](docs/post_localllama_reddit.md) | Community launch post for `r/LocalLLaMA` (including 4-bit ~9GB quickstart) |
| [`docs/MODEL_CARD_HF.md`](docs/MODEL_CARD_HF.md) | Hugging Face Model Card for `vantbhp/VME-1.0` |
| [`docs/GGUF_RTX5060TI_16GB_REPORT.md`](docs/GGUF_RTX5060TI_16GB_REPORT.md) | Independent RTX 5060 Ti 16 GB `llama.cpp` deployment report (262K NIAH, 12–32 slots, VRAM & stop-string audit) |
| [`docs/DATASET_CARD_HF.md`](docs/DATASET_CARD_HF.md) | Hugging Face Dataset Cards for `vantbhp/VME-1.0-STEM-Socratic-VN` & `vantbhp/vn-sovereignty-eval` |
| [`docs/LEGAL_AND_OPEN_SOURCE_AUDIT.md`](docs/LEGAL_AND_OPEN_SOURCE_AUDIT.md) | Full 5-layer Legal, Licensing, Copyright & Sovereignty Audit |
| [`NOTICE`](NOTICE) | Mandatory Apache 2.0 & Gemma Terms of Use Dual-Notice attribution file |

---

## Dual-Notice Licensing Summary

To preserve legal precision and downstream safety, **VME-1.0** strictly separates code licensing from derived weight licensing:

1. **Source Code, Data Factory, RAG Scripts, Guardrails & `vn-sovereignty-eval`:** Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
2. **Upcycled Model Weights (`vantbhp/VME-1.0` checkpoints derived from `google/gemma-4-12B`):** Provided under and subject to the **Gemma Terms of Use** (`https://ai.google.dev/gemma/terms`) and Gemma Prohibited Use Policy (`https://ai.google.dev/gemma/prohibited_use_policy`). Gemma is provided under and subject to the Gemma Terms of Use found at `ai.google.dev/gemma/terms`.
3. **Copyright & Privacy Hygiene:** Zero copyrighted NXBGDVN PDFs or verbatim textbook dumps are stored in Git or Hugging Face. Zero personal data (PII) is collected or distributed (Vietnam Decree 13/2023/NĐ-CP).

See [`NOTICE`](NOTICE) and [`docs/LEGAL_AND_OPEN_SOURCE_AUDIT.md`](docs/LEGAL_AND_OPEN_SOURCE_AUDIT.md) for the complete legal notice and dependency audit.

---

## Citation

```bibtex
@misc{le2026vme1,
  author       = {Le, Van},
  title        = {{VME-1.0}: Retrofitting {Gemma-4-12B} into a Looped Multimodal Transformer for Vietnamese K-12 Education with Loop-Aware 16GB Quantization and {TurboQuant} KV Caching},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24903721},
  url          = {https://doi.org/10.5281/zenodo.24903721},
  note         = {ORCID: 0009-0005-3514-106X; Code: https://github.com/vantbhp/VME-1.0; HF Collection: https://huggingface.co/collections/vantbhp/vme-10-6b15b750bc9b1f1290e1ac14}
}
```
