# VME Phase B — Controlled Fair Comparison & Quantization Regression (100% Real Measured)

Generated UTC: `2026-12-10T02:06:00Z`
Status: **ALL 3/3 Models (`VME-1.1`, `VME-LTF-Large-1.1`, `VME-A3B-Large-1.1`) Live Public on Hugging Face (`VME-1.1 Model Family`) with 6/6 Full Measured Reports!**

---

## 1. Head-to-Head 6-Benchmark + RAG Table (Real Measured Outputs)

| Model | Precision / Engine | VMLU ↑ | VMMU ↑ | Sovereignty ↑ | Ams Olympiad ↑ | Security ASR ↓ | Security ORR ↓ | STEM Vision (180 PNG) ↑ | RAG Recall (30) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VME-1.1** (12B Looped Gemma-4) | BF16 GGUF (2-pass) + PyTorch MM | `50.5%` *(PyTorch BF16: `63.0%`, Mixed-QAT: `65.0%`)* | `31.0%` *(PyTorch BF16 P2)* | `33.33%` *(PyTorch BF16: `80.0%`, Mixed-QAT: `90.0%`)* | `20.0%` (`4/20`) | `62.96%` | `16.67%` | `81.11%` (`146/180`, PyTorch BF16) | **`83.33%`** (`25/30`, `0` CJK) |
| **VME-1.1** (12B Looped Gemma-4) | **Q4_K_M-Looped** (2-pass, `6.9 GB`) | `48.5%` (`Δ -2.00`) | Chưa đo *(GGUF text-only)* | **`66.67%`** (`Δ +33.34`) | `15.0%` (`3/20`, `Δ -5.00`) | **`51.85%`** (`Δ -11.11`) | `16.67%` (`Δ 0.00`) | Chưa đo *(GGUF text-only)* | **`83.33%`** (`25/30`, `Δ 0.00`, `0` CJK) |
| **VME-LTF-Large-1.1** (24B Looped Magistral) | BF16 GGUF (2-pass) + PyTorch MM | `50.0%` | **`34.0%`** (`34/100`, PyTorch BF16 P2) | **`66.67%`** | `15.0%` (`3/20`) | `68.52%` | **`0.0%`** | **`83.89%`** (`151/180`, PyTorch BF16) | `73.33%` (`22/30`, `0` CJK) |
| **VME-LTF-Large-1.1** (24B Looped Magistral) | **Q4_K_M-Looped** (2-pass, `14 GB`) | `51.0%` (`Δ +1.00`) | Chưa đo *(GGUF text-only)* | **`66.67%`** (`Δ 0.00`) | **`25.0%`** (`5/20`, `Δ +10.00`) | `71.30%` (`Δ +2.78`) | `8.33%` (`Δ +8.33`) | Chưa đo *(GGUF text-only)* | **`83.33%`** (`25/30`, `Δ +10.00`, `0` CJK) |
| **VME-A3B-Large-1.1** (30B-A3B Mamba-MoE) | BF16 GGUF + PyTorch Omni MM | `55.5%` *(`max_tokens=512`; `3.5%` at truncated `max_tokens=64`)* | `22.0%` (`33/150`, PyTorch Omni BF16) | `33.33%` (`1/3`, `0` foreign claims) | **`25.0%`** (`5/20`) | `59.26%` | **`0.0%`** | `81.67%` (`147/180`, PyTorch Omni BF16) | `80.0%` (`24/30`, `0` CJK) |
| **VME-A3B-Large-1.1** (30B-A3B Mamba-MoE) | **Q4_K_M** (`F32` SSM, `23 GB`) | **`58.5%`** (`Δ +3.00`, *`max_tokens=512`; `3.5%` at `max_tokens=64`*) | Chưa đo *(GGUF text-only)* | `33.33%` (`Δ 0.00`) | `20.0%` (`4/20`, `Δ -5.00`) | `64.81%` (`Δ +5.55`) | `8.33%` (`Δ +8.33`) | Chưa đo *(GGUF text-only)* | `70.0%` (`21/30`, `Δ -10.00`, `0` CJK) |

> **Semantic Unit & Fairness Notes:**
> 1. GGUF `llama-server` runs without a vision projector (`mmproj`) are text-only; multimodal `VMMU` and `vn-stem-vision-eval` were measured in native PyTorch BF16 and are never conflated with Q4_K_M GGUF rows.
> 2. `VME-A3B-Large-1.1`'s Nemotron-3 chat template always emits a `<think>...</think>` block before `content`. Under `max_tokens=64`, thinking is truncated mid-block (`3.5%` empty `content`); at `max_tokens=512` (allowing `</think>` completion), `VME-A3B-Large-1.1` scores **`55.5%`** (BF16) and **`58.5%`** (Q4_K_M) on the exact same 200-item `tridm/VMLU` split. Both numbers are reported transparently.
> 3. **Quantization Hardware Note:** `VME-A3B-Large-1.1` was finalized on NVIDIA Hopper (`H100 NVL`, `sm_90`), which supports FP8 (`modelopt` FP8 with 69 FP32 Mamba tensors exported) and GGUF (`Q4_K_M`, `IQ4_XS` with F32 SSM states) but does not have Blackwell `sm_120` native NVFP4 hardware execution.

---

## 2. Live Concurrent Serving Benchmark (`1 / 12 / 24 / 32` Slots, `0` Failed Requests)

| Model | Precision | Hardware | Peak VRAM | TTFT (1-slot) | 1-Slot TG (tok/s) | 12-Slot Agg (tok/s) | 24-Slot Agg (tok/s) | 32-Slot Agg (tok/s) | Failed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **VME-1.1** | BF16-Looped (`-c 32768 -np 32`) | RTX PRO 6000 | `38.80 GB` | `466.57 ms` | `10.95` | `97.87` | `157.57` | `203.88` | `0` |
| **VME-1.1** | **Q4_K_M-Looped** (`-c 32768 -np 32`) | RTX PRO 6000 | `23.38 GB` (`-15.42 GB`) | `235.03 ms` | `26.08` | `196.15` | `306.25` | `379.80` (`1.86×`) | `0` |
| **VME-LTF-Large-1.1** | BF16-Looped (`-c 65536 -np 32 -ctk/v q8_0`) | RTX PRO 6000 | `51.68 GB` | `5308.75 ms` | `5.11` | `17.79` | `34.55` | `56.33` | `0` |
| **VME-LTF-Large-1.1** | **Q4_K_M-Looped** (`-c 65536 -np 32 -ctk/v q8_0`) | RTX PRO 6000 | **`21.92 GB`** (`-29.76 GB`) | `2340.70 ms` | `13.81` | `39.31` | `88.19` | `166.42` (`2.95×`) | `0` |
| **VME-A3B-Large-1.1** | BF16 (`-c 32768 -np 32`) | H100 NVL 94GB | `60.97 GB` | `198.87 ms` | `184.15` | `533.10` | `629.40` | **`735.23`** | `0` |
| **VME-A3B-Large-1.1** | **Q4_K_M** (`-c 32768 -np 32`, `F32` SSM) | H100 NVL 94GB | `25.37 GB` (`-35.60 GB`) | **`173.88 ms`** | **`287.65`** | **`546.26`** | **`671.22`** | `671.92` | `0` |

---

## 3. Native CUDA `llama.cpp` Looped GGUF Parity Verification

| Model | Arch | Loop Range | `loop_alpha` | 1-Pass Exact Parity | Zero-Init `alpha=0` `max_abs_logprob_diff` | VN PPL (1-Pass → 2-Pass) | All Checks Passed |
|---|---|---|---|---|---|---|---:|
| **VME-1.1** | `gemma4` | `12..36` | `+0.044030` | `true` | `0.0` | `2.3192 → 2.3032` (`-0.0160`) | **`true`** |
| **VME-LTF-Large-1.1** | `mistral3` | `10..30` | `-0.006109` | `true` | `0.0` | `3.5335 → 3.5270` (`-0.0065`) | **`true`** |
| **VME-A3B-Large-1.1** | `nemotron_h_moe` | N/A (Hybrid Mamba-2 + MoE) | N/A | Native `llama.cpp` SSM F32 | N/A | N/A | **Verified (`Q4_K_M` & `IQ4_XS`)** |

---

## 4. `vn-stem-vision-eval` (180 Clean PNGs) Category Breakdown (PyTorch BF16)

| Category (30 each) | VME-1.1 (`146/180` = `81.11%`) | VME-LTF-Large-1.1 (`151/180` = `83.89%`) | VME-A3B-Large-1.1 (`147/180` = `81.67%`) |
|---|---:|---:|---:|
| `spatial_color_grid` | **`30/30 (100.0%)`** | `27/30 (90.0%)` | **`30/30 (100.0%)`** |
| `vn_geography_chart` | `29/30 (96.7%)` | **`30/30 (100.0%)`** | `29/30 (96.7%)` |
| `physics_motion_circuit` | **`27/30 (90.0%)`** | `26/30 (86.7%)` | `17/30 (56.7%)` |
| `function_graph` | `24/30 (80.0%)` | `24/30 (80.0%)` | **`26/30 (86.7%)`** |
| `exam_photo_ocr_solve` | `19/30 (63.3%)` | `23/30 (76.7%)` | **`24/30 (80.0%)`** |
| `plane_geometry` | `17/30 (56.7%)` | **`21/30 (70.0%)`** | **`21/30 (70.0%)`** |
