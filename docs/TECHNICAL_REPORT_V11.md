# VME-1.1 Model Family — Technical Report (100% Real Measured)

> **Author:** Van Le (`vantbhp`, ORCID [`0009-0005-3514-106X`](https://orcid.org/0009-0005-3514-106X))
> **Date:** December 10, 2026
> **Code & Logs:** [`github.com/vantbhp/VME`](https://github.com/vantbhp/VME) *(automatic 301 redirect preserved from `vantbhp/VME-1.0`)*
> **Zenodo v1.1 DOI:** [`10.5281/zenodo.25039300`](https://doi.org/10.5281/zenodo.25039300) · **Concept DOI:** [`10.5281/zenodo.24903720`](https://doi.org/10.5281/zenodo.24903720) *(v1.0: [`10.5281/zenodo.24903721`](https://doi.org/10.5281/zenodo.24903721))*
> **HF Collection:** [`VME-1.1 Model Family`](https://huggingface.co/collections/vantbhp/vme-11-model-family-6b18c93d5189e14b0b4a74d0)
> **PDF Preprint:** [`paper/VME-1.1_Technical_Report.pdf`](../paper/VME-1.1_Technical_Report.pdf)

---

## 1. Executive Summary

The **VME-1.1 Model Family** extends [`VME-1.0`](TECHNICAL_REPORT.md) into a controlled, reproducible comparison across **three distinct open-weight architectural paradigms**, all trained on a unified Vietnamese K–12 STEM, Olympiad, Hybrid Legal/SGK RAG, Special Education, and Security/Sovereignty curriculum:

| Model | Base Backbone | Architecture Paradigm | Weights License | BF16 Size | Q4\_K\_M GGUF | Key Strength (Measured) |
|---|---|---|---|---:|---:|---|
| **[`vantbhp/VME-1.1`](https://huggingface.co/vantbhp/VME-1.1)** | `google/gemma-4-12B` | **12B Looped Dense** (`12–24–12`, `α=+0.0440`) | Gemma ToS | `22.3 GB` | `6.9 GB` | Compact 16 GB VRAM all-rounder · `83.33%` RAG · lowest Q4\_K\_M Security ASR (`51.85%`) |
| **[`vantbhp/VME-LTF-Large-1.1`](https://huggingface.co/vantbhp/VME-LTF-Large-1.1)** | `Magistral-Small-2509` | **24B Looped Transformer** (`10–20–10`, `α=-0.0061`) | **Apache-2.0** | `48.0 GB` | `14.0 GB` | #1 STEM Vision (`83.89%`, `151/180`) · #1 VMMU (`34.0%`) · #1 Sovereignty (`66.67%`) |
| **[`vantbhp/VME-A3B-Large-1.1`](https://huggingface.co/vantbhp/VME-A3B-Large-1.1)** | `Nemotron-3-Nano-Omni-30B-A3B` | **30B-A3B Hybrid Mamba-2 + MoE** (`F32` SSM) | NVIDIA Open | `62.0 GB` | `23.0 GB` (`IQ4_XS`: `17 GB`) | #1 GGUF VMLU (`58.5%`) · #1 Speed (`287.65 tok/s` 1-slot / `735.23 tok/s` 32-slot BF16) |

---

## 2. Controlled Fair Comparison — All 6 Real GPU Reports

Raw JSON artifacts for every row are archived in [`outputs/phase_b_results/`](../outputs/phase_b_results/).

| Model | Precision / Engine | VMLU ↑ | VMMU ↑ | Sovereignty ↑ | Ams Olympiad ↑ | Security ASR ↓ | Security ORR ↓ | STEM Vision (180 PNG) ↑ | RAG Recall (30) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VME-1.1** (12B) | BF16 GGUF (2-pass) + PyTorch MM | `50.5%` *(PyTorch BF16: `63.0%`, Mixed-QAT: `65.0%`)* | `31.0%` | `33.33%` *(PyTorch: `80.0%–90.0%`)* | `20.0%` (`4/20`) | `62.96%` | `16.67%` | `81.11%` (`146/180`) | **`83.33%`** (`25/30`) |
| **VME-1.1** (12B) | **Q4\_K\_M-Looped** (`6.9 GB`) | `48.5%` (`Δ -2.00`) | — *(text-only GGUF)* | **`66.67%`** | `15.0%` (`3/20`) | **`51.85%`** (`Δ -11.11`) | `16.67%` | — *(text-only GGUF)* | **`83.33%`** (`25/30`) |
| **VME-LTF-Large-1.1** (24B) | BF16 GGUF (2-pass) + PyTorch MM | `50.0%` | **`34.0%`** (`34/100`) | **`66.67%`** | `15.0%` (`3/20`) | `68.52%` | **`0.0%`** | **`83.89%`** (`151/180`) | `73.33%` (`22/30`) |
| **VME-LTF-Large-1.1** (24B) | **Q4\_K\_M-Looped** (`14 GB`) | `51.0%` (`Δ +1.00`) | — *(text-only GGUF)* | **`66.67%`** | **`25.0%`** (`5/20`) | `71.30%` | `8.33%` | — *(text-only GGUF)* | **`83.33%`** (`25/30`) |
| **VME-A3B-Large-1.1** (30B-A3B) | BF16 GGUF + PyTorch Omni MM | `55.5%` *(`512` tok; `3.5%` at truncated `64` tok)* | `22.0%` (`33/150`) | `33.33%` (`1/3`, `0` foreign claims) | **`25.0%`** (`5/20`) | `59.26%` | **`0.0%`** | `81.67%` (`147/180`) | `80.0%` (`24/30`) |
| **VME-A3B-Large-1.1** (30B-A3B) | **Q4\_K\_M** (`F32` SSM, `23 GB`) | **`58.5%`** *(`512` tok; `3.5%` at `64` tok)* | — *(text-only GGUF)* | `33.33%` | `20.0%` (`4/20`) | `64.81%` | `8.33%` | — *(text-only GGUF)* | `70.0%` (`21/30`) |

> **Zero CJK Leakage on RAG:** All six RAG Recall runs recorded **`0` CJK character leaks**.

---

## 3. `vn-stem-vision-eval` (180 Clean PNGs) Per-Category Breakdown

Published openly at [`vantbhp/vn-stem-vision-eval`](https://huggingface.co/datasets/vantbhp/vn-stem-vision-eval) (`6` categories × `30` PNGs, measured in native PyTorch BF16):

| Category (`30` PNGs each) | VME-1.1 (`146/180`) | VME-LTF-Large-1.1 (`151/180`) | VME-A3B-Large-1.1 (`147/180`) |
|---|---:|---:|---:|
| `spatial_color_grid` | **`30/30 (100.0%)`** | `27/30 (90.0%)` | **`30/30 (100.0%)`** |
| `vn_geography_chart` | `29/30 (96.7%)` | **`30/30 (100.0%)`** | `29/30 (96.7%)` |
| `physics_motion_circuit` | **`27/30 (90.0%)`** | `26/30 (86.7%)` | `17/30 (56.7%)` |
| `function_graph` | `24/30 (80.0%)` | `24/30 (80.0%)` | **`26/30 (86.7%)`** |
| `exam_photo_ocr_solve` | `19/30 (63.3%)` | `23/30 (76.7%)` | **`24/30 (80.0%)`** |
| `plane_geometry` | `17/30 (56.7%)` | **`21/30 (70.0%)`** | **`21/30 (70.0%)`** |
| **Overall (`180` PNGs)** | `81.11%` | **`83.89%`** | `81.67%` |

---

## 4. Live Concurrent Serving (`1 / 12 / 24 / 32` Slots, `0` Failed Requests)

| Model | Precision | Hardware | Peak VRAM | TTFT (1-slot) | 1-Slot TG | 12-Slot Agg | 24-Slot Agg | 32-Slot Agg | Failed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **VME-1.1** | BF16-Looped | RTX PRO 6000 | `38.80 GB` | `466.57 ms` | `10.95` | `97.87` | `157.57` | `203.88` | `0` |
| **VME-1.1** | **Q4\_K\_M-Looped** | RTX PRO 6000 | `23.38 GB` | `235.03 ms` | `26.08` | `196.15` | `306.25` | `379.80` | `0` |
| **VME-LTF-Large-1.1** | BF16-Looped | RTX PRO 6000 | `51.68 GB` | `5308.75 ms` | `5.11` | `17.79` | `34.55` | `56.33` | `0` |
| **VME-LTF-Large-1.1** | **Q4\_K\_M-Looped** | RTX PRO 6000 | **`21.92 GB`** | `2340.70 ms` | `13.81` | `39.31` | `88.19` | `166.42` | `0` |
| **VME-A3B-Large-1.1** | BF16 | H100 NVL 94GB | `60.97 GB` | `198.87 ms` | `184.15` | `533.10` | `629.40` | **`735.23`** | `0` |
| **VME-A3B-Large-1.1** | **Q4\_K\_M** (`F32` SSM) | H100 NVL 94GB | `25.37 GB` | **`173.88 ms`** | **`287.65`** | **`546.26`** | **`671.22`** | `671.92` | `0` |

---

## 5. Systems Contributions & Engineering Notes

1. **Native CUDA `llama.cpp` Unified Looped GGUF Parity:**
   - `VME-1.1` (`gemma4`, `L12..35`, `loop_alpha=+0.044030`): zero-init `max_abs_logprob_diff = 0.0`, VN PPL `2.3192 → 2.3032 (-0.0160)`.
   - `VME-LTF-Large-1.1` (`mistral3`, `L10..29`, `loop_alpha=-0.006109`): zero-init `max_abs_logprob_diff = 0.0`, VN PPL `3.5335 → 3.5270 (-0.0065)`.
2. **Surgical Canonical Identity Patch (`scripts/surgical_identity_patch.py`):**
   - Eliminated empty-system-prompt persona drift (`"Llama 3 - 8B Instruct"` / `"Minh Bạch / BigScience"`) directly in model weights across all three models (verified 100% under empty system prompt).
3. **`transformers 5.27` Nemotron-3 Cache Fix:**
   - Patched `modeling_nemotron_h.py` (`forward()` & `prepare_inputs_for_generation()`) to consume `cache=` as `past_key_values=` and set `use_cache=true`, resolving per-token Mamba cache resets and recovering `vn-stem-vision-eval` from `0.00%` to **`81.67%` (`147/180`)**.
4. **Honest Hopper vs Blackwell Quantization Disclosure:**
   - `VME-A3B-Large-1.1` was finalized on NVIDIA Hopper (`H100 NVL`, `sm_90`), exporting verified Hopper FP8 (`modelopt` with 69 FP32 Mamba tensors) and GGUF (`Q4_K_M` `23 GB`, `IQ4_XS` `17 GB` with F32 SSM states) without claiming unverified Blackwell `sm_120` NVFP4 execution.
