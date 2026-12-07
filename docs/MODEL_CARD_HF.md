---
language:
  - vi
  - en
license: gemma
base_model: google/gemma-4-12B
tags:
  - gemma4
  - looped-transformer
  - multimodal
  - vietnamese
  - education
  - gdpt-2018
  - turboquant
  - adaptive-depth
  - gguf
datasets:
  - vantbhp/VME-1.0-STEM-Socratic-VN
  - vantbhp/vn-sovereignty-eval
  - ura-hcmut/Vietnamese-MATH
  - hllj/vi_gsm8k
  - vilm/OpenOrca-Viet
---

# VME-1.0 — Vietnamese Multimodal Education 1.0 (12-24-12 Looped Gemma-4-12B)

- **Author:** Van Le (`vantbhp`, Independent Researcher, ORCID [`0009-0005-3514-106X`](https://orcid.org/0009-0005-3514-106X))
- **Zenodo DOI:** [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24903721-1D4E89.svg)](https://doi.org/10.5281/zenodo.24903721) (`10.5281/zenodo.24903721`)
- **GGUF Repo (`llama.cpp` / Ollama / LM Studio):** [vantbhp/VME-1.0-GGUF](https://huggingface.co/vantbhp/VME-1.0-GGUF)
- **Code & 16GB Loader (Apache-2.0):** [github.com/vantbhp/VME-1.0](https://github.com/vantbhp/VME-1.0)
- **1-Click Colab T4 16GB Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vantbhp/VME-1.0/blob/main/notebooks/vme1_quickstart_colab_t4_16gb.ipynb)
- **HF Collection:** [huggingface.co/collections/vantbhp/vme-10-6b15b750bc9b1f1290e1ac14](https://huggingface.co/collections/vantbhp/vme-10-6b15b750bc9b1f1290e1ac14)
- **Research Portal:** [vantbhp.github.io](https://vantbhp.github.io)
- **Dual-Notice License:** Code, training/quantization harnesses, TurboQuant KV cache, and datasets are **Apache-2.0**; derived model weights are governed by the **Gemma Terms of Use** (`https://ai.google.dev/gemma/terms`).

---

## Quickstart — Choose Your Runtime (RTX 5060 16GB / RTX 4060 / Colab T4 16GB / Mac)

> **Important:** Checkpoints in this repository are organized in **subfolders** (`vme-1.0-bf16/`, `vme-1.0-4bit-nf4/`, `vme-1.0-mixed-16gb-qat/`). Always specify `subfolder=...` in `transformers` — or use our official GGUF repo (`vantbhp/VME-1.0-GGUF`) for `llama.cpp` / Ollama / LM Studio!

### Option 1 (Recommended for `llama.cpp` / `llama-server` / Ollama / LM Studio — 16 GB & 12 GB GPUs)
Use our pre-quantized GGUFs in **[`vantbhp/VME-1.0-GGUF`](https://huggingface.co/vantbhp/VME-1.0-GGUF)** (includes Topology-Aware Mixed `Core+Tail Q8_0 / 1-Pass Q4_K_M` for 16 GB GPUs, `Q4_K_M` for 12 GB GPUs, and multimodal `mmproj-VME-1.0-bf16.gguf` for images):

```bash
# RTX 5060 / 4060 Ti 16GB — Topology-Aware Mixed GGUF (Core 12..35 & Tail 44..47 in Q8_0, 1-Pass in Q4_K_M)
llama-server -hf vantbhp/VME-1.0-GGUF:Mixed-16GB-Q8_0-Q4_K_M \
  --port 8080 -ngl 99 --ctx-size 8192 --cache-type-k q4_0 --cache-type-v q4_0

# RTX 3060 / 4060 12GB or Apple Silicon 16GB
llama-server -hf vantbhp/VME-1.0-GGUF:Q4_K_M --port 8080 -ngl 99 --ctx-size 8192
```
*(Note: Standard `llama-server` executes VME-1.0 in single-pass 48-layer mode, retaining `64.5%` VMLU, `32.0%` VMMU, `100.0%` Sovereignty, and `0` CJK leaks. For full 2-pass 72-layer Looped execution + Adaptive Depth Gate + TurboQuant-3bit KV cache, use Option 2 below.)*

### Option 2 (Full 12-24-12 Looped Pass-2 + Adaptive Gate + TurboQuant-3bit KV on 16 GB GPUs)
Works on **RTX 5060 16GB**, **RTX 4060 Ti 16GB**, and **Free Google Colab T4 16GB**:

```bash
git clone --depth 1 https://github.com/vantbhp/VME-1.0.git && cd VME-1.0
pip install -U "transformers>=5.0.0" bitsandbytes accelerate safetensors huggingface_hub

# CLI test (~7.15 GB VRAM for 4bit-nf4, or ~10.23 GB VRAM for mixed-16gb-qat)
python -m scripts.load_vme_16gb \
  --variant mixed-16gb-qat \
  --loop-mode adaptive \
  --turboquant-kv \
  --prompt "Giải phương trình bậc hai x^2 - 7x + 12 = 0 từng bước ngắn gọn."

# Or launch an OpenAI-compatible API server (/v1/chat/completions) on port 8000:
python -m scripts.serve_vme_openai \
  --variant mixed-16gb-qat --loop-mode adaptive --turboquant-kv --port 8000
```

### Option 3 (Standard Hugging Face `transformers` — `safetensors` only, zero pickle)
```python
import os, torch
os.environ["USE_HUB_KERNELS"] = "0"
from transformers import AutoModelForCausalLM, AutoTokenizer

# 4-bit NF4 safetensors (~7.15 GB VRAM) — or subfolder="vme-1.0-bf16" (~22.28 GB VRAM)
repo_id = "vantbhp/VME-1.0"
subfolder = "vme-1.0-4bit-nf4"

tokenizer = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder)
model = AutoModelForCausalLM.from_pretrained(repo_id, subfolder=subfolder, device_map="auto")
```

---

## Model Architecture
**VME-1.0** upcycles base encoder-free multimodal **`google/gemma-4-12B`** (strictly Base, never `-it`) into a **12-24-12 Looped Multimodal Transformer**:
- **Prelude (`L0..L11`) → Recurrent Core (`L12..L35`, 1 or 2 passes) → Coda (`L36..L47`)**
- **Zero-Initialized Residual Gate:** $h_2 = h_1 + \tanh(\alpha)\big(\text{Core}(\text{RMSNorm}_{\text{loop}}(h_1)) - h_1\big)$, verified to exact Step-0 mathematical identity (`abs_loss_diff = 0.0`, `max_logit_abs_diff = 0.0`, `alpha_step0_grad_norm = 0.1953125`).
- **Isolated Pass-1/Pass-2 Core KV Cache (`_vme_pass1_core_cache`)** preventing autoregressive repetition collapse (`step0_max_diff = 0.0000`, `top1_match = True`).
- **Stage 4 Adaptive Depth Gate:** Routes **`27.5%`** of queries to Pass 2 (`threshold = 0.002045`, `100.0%` Pass-2 retention).
- **Google Research TurboQuant KV Cache (`turboquant_kv_cache.py`):** Randomized Hadamard rotation + Gaussian Lloyd-Max + 1-bit QJL sign sketch achieving **`5.175×`** measured KV-cache compression across all 48 layers + isolated Pass-1 Core (`164.39 MB → 31.76 MB`).

## Real GPU Benchmark Results (AWS EC2 `g7e.4xlarge` · 1× NVIDIA RTX PRO 6000 Blackwell 96GB)

### Four-Stage Gated Evolution

| Stage / Checkpoint | $\alpha$ | `tridm/VMLU` (P1 / P2) | `anvo25/vmmu` (P1 / P2) | Held-out STEM (P1) | `vn-sovereignty-eval` | CJK Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 0: `google/gemma-4-12B` | `0.0000` | `62.5% / 62.5%` | `21.0% / 21.0%` | — | `60.0%` | `0` |
| Stage 1: `VME-1.0-SFT` | `0.0223` | `64.5% / 65.0%` | `34.0% / 35.0%` | `6.7%` | `70.0%` | `0` |
| Stage 2: `VME-1.0-DPO` (Core-RPO) | `0.0223` | `64.0% / 63.0%` | `30.0% / 33.0%` | `20.0%` | `90.0%` | `0` |
| Stage 3: `VME-1.0-RFT` (Core-GRPO) | `0.0981` | `64.5% / 64.0%` | `32.0% / 30.0%` | **`53.3%`** | **`100.0%`** | `0` |
| **Stage 4: `VME-1.0-Final`** | `0.0450` | **`64.5% / 64.5%`** | **`32.0%`** / `28.0%` | `20.0%` *(384 tok)* | **`100.0%`** | `0` |

### 5-Way Looped Quantization & TurboQuant KV Ablation (16 GB & 12 GB Consumer GPUs)

| Variant | Standalone VRAM | Disk Size | `VMLU` (P1 / P2) | `VMMU` (P1 / P2) | `vn-sovereignty-eval` | CJK | KV Cache |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VME-1.0-BF16` (`vme-1.0-bf16/`) | `22.28 GB` | `22.31 GB` | **`64.5% / 64.5%`** | **`32.0%`** / `28.0%` | **`100.0%`** | `0` | `164.39 MB` |
| `Mixed-16GB-PTQ` (Core+Tail 8-bit, 1-Pass 4-bit) | **`10.11 GB`** | — | `64.0% / 64.5%` (`+0.5%`) | `30.0% / 30.0%` | — | — | BF16 |
| `Mixed-16GB-QAT` (`vme-1.0-mixed-16gb-qat/`) | **`10.23 GB`** | `10.19 GB` | `63.5% / 62.5%` | `27.0% / 29.0%` (`+2.0%`) | **`90.0%`** | `0` | BF16 |
| `Mixed-16GB-QAT + TurboQuant-3bit` | **`10.23 GB`** | — | `63.5% / 62.5%` | `27.0% / 29.0%` (`+2.0%`) | — | `0` | **`31.76 MB` (`5.175×`)** |
| `All-4bit-NF4` (`vme-1.0-4bit-nf4/`) | **`7.15 GB`** (`7.21 GB` peak) | `7.19 GB` | `61.0% / 60.5%` (`-4.0%`) | `27.0% / 31.0%` | `70.0%` (`-30%`) | `0` | BF16 |

## Packaging Structure in This Repository
- `vme-1.0-bf16/` — Full BF16 `safetensors` (`22.31 GB`), `VME-1.0-Final` with calibrated Adaptive Depth Gate (`vme_loop_modules.safetensors` + `.pt` fallback) & standalone `modeling_gemma4_loop.py` + `turboquant_kv_cache.py`.
- `vme-1.0-4bit-nf4/` — Standard 4-bit NF4 `safetensors` bundle (`7.19 GB` disk, `7.15 GB` VRAM — runs on Colab T4 16GB / RTX 3060 12GB / RTX 4060 8GB).
- `vme-1.0-mixed-16gb-qat/` — Topology-Aware 16 GB Mixed-Precision (`Core+Tail 8-bit`, `1-Pass 4-bit NF4`) + 50-step Dual-Pass KL Mini-QAT (`10.19 GB` disk, `10.23 GB` VRAM). Load directly via `scripts/load_vme_16gb.py` or `scripts/serve_vme_openai.py`.
- `vme-1.0-mixed-16gb-qat-turboquant/` — Standalone TurboQuant 3-bit KV-Cache manifest & benchmark (`5.175×` KV compression).
- **Pre-quantized GGUF files (`llama.cpp` / Ollama / LM Studio):** Published in [`vantbhp/VME-1.0-GGUF`](https://huggingface.co/vantbhp/VME-1.0-GGUF).

## Citation
```bibtex
@misc{le2026vme1,
  author       = {Le, Van},
  title        = {{VME-1.0}: Retrofitting {Gemma-4-12B} into a Looped Multimodal Transformer for Vietnamese K-12 Education with Loop-Aware 16GB Quantization and {TurboQuant} KV Caching},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24903721},
  url          = {https://doi.org/10.5281/zenodo.24903721},
  note         = {ORCID: 0009-0005-3514-106X; Code: https://github.com/vantbhp/VME-1.0}
}
```
