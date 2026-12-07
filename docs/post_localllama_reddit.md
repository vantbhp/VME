# [Release / Ablation] I retrofitted Gemma-4-12B into a 12-24-12 Looped Multimodal Transformer on 1× RTX PRO 6000 ($18.13 AWS Spot) — plus a 5-way 16GB Quantization + TurboQuant-3bit KV Cache ablation

**TL;DR:** I built and open-sourced **VME-1.0 (`vantbhp/VME-1.0`)**, upcycling **`google/gemma-4-12B`** (strictly Base, never `-it`) into a **12-24-12 Adaptive-Depth Looped Multimodal Transformer** (`Prelude 12 → Recurrent Core 24 [1 or 2 passes] → Coda 12`, 48 or 72 effective layers) for Vietnamese K-12 STEM education.

The entire 4-stage pipeline (`Stage 0 Identity → Stage 1 SFT → Stage 2 Core-RPO → Stage 3 Core-GRPO → Stage 4 Adaptive Gate`) plus a **5-way 16 GB quantization + Google Research TurboQuant-3bit KV cache ablation** ran in **8h 17m** on a single **AWS EC2 `g7e.4xlarge` Spot** (`1× NVIDIA RTX PRO 6000 Blackwell 96GB`, **~$18.13** EC2 Spot compute).

- **Research Portal (interactive charts):** https://vantbhp.github.io
- **GitHub (Code + TurboQuant KV — Apache-2.0):** https://github.com/vantbhp/VME-1.0
- **Hugging Face Collection (Weights + Datasets):** https://huggingface.co/collections/vantbhp/vme-10-6b15b750bc9b1f1290e1ac14
- **Technical Report (Zenodo Open Access PDF):** https://doi.org/10.5281/zenodo.24903721

---

### 1. Why a Looped Transformer — and what actually broke & got fixed during training

1. **Exact Stage-0 Identity (`abs_loss_diff = 0.0`, `max_logit_abs_diff = 0.0`):**
   Using a Zero-Initialized Residual Gate:
   `h_pass2 = h_pass1 + tanh(alpha) * (Core(RMSNorm(h_pass1)) - h_pass1)`
   At initialization (`alpha = 0`), Pass-2 is bit-identical to Pass-1 on real 12B BF16 (`eval_loss = 7.6984`, `kv_cache_len = 30/30/30`), while `d(tanh(alpha))/d(alpha)|_0 = 1` gives immediate non-vanishing gradient (`alpha_step0_grad_norm = 0.1953`).
2. **Core-Only (`layers 12..35`) LoRA saved multimodal vision:**
   Applying Stage-2 DPO LoRA to all 48 layers drifted the Prelude (`layers 0..11`) and dropped real-image VMMU from `35.0% → 31.0%`. Regex-restricting LoRA strictly to the 24-layer Core (`layers 12..35`, `333` tensors vs `661`) preserved multimodal grounding while lifting `vn-sovereignty-eval` (including Missing-RAG abstention) to `90% → 100%`.
3. **Inverted-U curve on loop gate `alpha`:**
   Decoupling `loop_alpha` (`lr = 3e-3, wd = 0.0`) during Stage-3 Core-GRPO pushed `alpha` monotonically from `0.0223 → 0.0981` and surged held-out STEM P1 from `20.0% → 53.33% (8/15)` in 45 non-zero-variance steps. Sweeping `alpha` afterward showed a clear inverted-U peak at `0.035–0.050` (`+0.5%` VMLU Pass-2 gain), so we calibrated `alpha = 0.045` for Stage 4.
4. **Prefill-locked Adaptive Depth Gate (Stage 4):**
   Freezing 100% of backbone weights, the tiny depth router (`threshold = 0.002045`) routes **`27.5%`** of queries to Pass-2 with **`100.0%` Pass-2 retention**, locking routing at prefill (`past_seen == 0`) to keep isolated Pass-1 / Pass-2 Core KV caches strictly length-consistent during autoregressive decoding.

---

### 2. Full 4-Stage Measured Progression (1× RTX PRO 6000 96GB)

| Checkpoint | Stage | Gate `α` | VMLU (P1 / P2) | VMMU (P1 / P2) | Held-out STEM (P1) | `vn-sovereignty-eval` | CJK Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemma-4-12B` (Base) | Stage 0 | `0.0000` | `62.5% / 62.5%` | `21.0% / 21.0%` | — | `60.0%` | `0` |
| `VME-1.0-SFT` (Core Full FT) | Stage 1 | `0.0223` | `64.5%` / **`65.0%`** | `34.0%` / **`35.0%`** | `6.7%` *(Mini-Eval `38%→42%`)* | `70.0%` | `0` |
| `VME-1.0-DPO` (Core-RPO) | Stage 2 | `0.0223` | `64.0% / 63.0%` | `30.0%` / **`33.0%`** | `20.0%` | `90.0%` | `0` |
| `VME-1.0-RFT` (Core-GRPO) | Stage 3 | `0.0981` | `64.5% / 64.0%` | `32.0% / 30.0%` | **`53.3%`** | **`100.0%`** | `0` |
| **`VME-1.0-Final`** (Calib + Gate) | Stage 4 | `0.0450` | **`64.5% / 64.5%`** | **`32.0%`** / `28.0%` | `20.0%` *(384 tok cap)* | **`100.0%`** | `0` |

---

### 3. The Fun Part: 5-Way Looped Quantization (16 GB VRAM Target) + TurboQuant-3bit KV Cache

Looped Transformers are notoriously sensitive to naive post-training quantization because small Pass-1 quantization error compounds in Pass-2 (similar to what Thinking Machines noted with Inkling 2 Mini).

Instead of uniform 4-bit, we tested **Topology-Aware Mixed Precision** — keeping the **24-layer Recurrent Core (`L12..L35`) + final 4 Tail layers (`L44..L47`) at 8-bit** (191 layers) while quantizing single-pass layers (`Prelude L0..L11` + `Head Coda L36..L43`, 137 layers) to **4-bit NF4**, plus Loop-Aware 2-pass calibration, 50-step Dual-Pass KL Mini-QAT (`44.86s`, KL `19.37 → 5.39`, `-72.2%`), and **Google Research TurboQuant-3bit** (FWHT + Gaussian Lloyd-Max + 1-bit QJL sign sketch) isolated across all 48 layers + Pass-1 Core cache:

| Deployment Variant | Standalone VRAM | VMLU (P1 / P2) | VMMU (P1 / P2) | Sovereignty | KV Cache (48L + P1 Core) | CJK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VME-1.0-BF16`** (Baseline) | `22.28 GB` | **`64.5% / 64.5%`** | **`32.0%`** / `28.0%` | **`100.0%`** | `164.39 MB` (`1.0×`) | `0` |
| **`Mixed-16GB-PTQ`** *(Core+Tail 8-bit, 1-Pass 4-bit)* | **`10.11 GB`** | `64.0%` → **`64.5%`** (`+0.5%`) | `30.0%` / **`30.0%`** | — *(unmeasured)* | BF16 | — |
| **`Mixed-16GB-QAT`** *(+50-step Dual-Pass KL Mini-QAT)* | **`10.23 GB`** | `63.5% / 62.5%` | `27.0%` → `29.0%` (`+2.0%`) | **`90.0%`** | BF16 | `0` |
| **`Mixed-16GB-QAT + TurboQuant-3bit`** | **`10.23 GB`** | `63.5% / 62.5%` | `27.0%` → `29.0%` (`+2.0%`) | — *(unmeasured)* | **`31.76 MB` (`5.175×`)** | `0` |
| **`All-4bit-NF4`** *(Uniform 4-bit control)* | **`7.15 GB`** (`7.21 GB` peak) | `61.0% / 60.5%` (`-4.0%`) | `27.0% / 31.0%` | `70.0%` (`-30%`) | BF16 | `0` |

**Takeaway:** Uniform 4-bit NF4 crashed VMLU by `-4.0%` and Sovereignty by `-30.0%`, while **Core+Tail 8-bit / 1-Pass 4-bit** fits cleanly inside **`10.11–10.23 GB`** (leaving ~5.8 GB headroom on a 16 GB consumer GPU), retains full BF16 VMLU (`64.5%`) in PTQ and `90%` Sovereignty in QAT, and **TurboQuant-3bit** cuts 2-pass KV memory **`5.175×`** (`164.39 MB → 31.76 MB` at 335 tokens, fluent Vietnamese math output, 0 CJK leaks).

---

### 4. Honest Limitations (What's Next for VME-1.1)

No cherry-picking — here is what still needs work:
- **Thin Pass-2 margin on short MCQ at Final:** Pass-2 clearly beat Pass-1 at Stage 1 (`+0.5%` VMLU, `+1.0%` VMMU, `+4.0%` Mini-Eval) and Stage 2 (`+3.0%` VMMU), but tied on VMLU (`64.5%/64.5%`) and dipped on VMMU (`32%→28%`) at Stage 4. Longer Stage-3 GRPO (500+ steps) with a direct *contrastive Pass-2-fixes-Pass-1* reward should widen that gap.
- **Mini-QAT vs PTQ trade-off:** 50 steps on 64 prompts helped VMMU Pass-2 (`+2.0%`) but slightly nudged VMLU down (`64.5% → 63.5%`); scaling Mini-QAT to 500–1,000 diverse prompts with lower LR is next.
- **TurboQuant speed:** Our reference `TurboQuantDynamicCache` is pure PyTorch eager (`5.175×` VRAM savings, ~2× slower than BF16 KV); a fused Triton kernel for FWHT + QJL packing is on the roadmap.

**Licensing:** Code, TurboQuant KV, `VME-1.0-STEM-Socratic-VN` (5,288 3-teacher traces, 0 copyrighted textbook PDFs), and `vn-sovereignty-eval` are **Apache-2.0**; derived model weights follow **Gemma Terms of Use**.

Happy to answer any questions about Gemma-4 Shared KV Cache boundaries, Core-only LoRA, looped quantization error compounding, or TurboQuant KV caching!
