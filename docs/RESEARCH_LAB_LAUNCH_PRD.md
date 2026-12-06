# Product Requirements Document (PRD): VME-1.0 Mini Research Lab Launch (`vantbhp`)

**Product Owner:** `/san-pham`  
**Release Namespace:** GitHub `vantbhp/VME-1.0` & Hugging Face Collection `vantbhp/vme-1-0`  
**Target Audience:** Open-source ML researchers, Vietnamese AI/EdTech engineers, Looped Transformer / Test-Time Compute researchers, and `r/LocalLLaMA` practitioners running 12B-class models on consumer GPUs (RTX 3060/4060 12GB via 4-bit ~9GB VRAM).  
**Status:** Launch Specification Locked — Pre-Training Verification Complete (`24/24` unit tests passing, local synthetic Step-0 `abs_loss_diff = 0.0`), Full Stage 1–4 Weights Pending Real Colab G4 Run.

---

## 1. Strategic Objective: The 4-Item `vantbhp` Hugging Face Collection

Instead of dropping an undocumented checkpoint without provenance, **VME-1.0** launches as a cohesive **Mini Research Lab Collection** (`https://huggingface.co/collections/vantbhp/vme-1-0`) comprising four synchronized, mutually linked open-research artifacts:

| # | Artifact Identifier | Type | License | Core Purpose |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `vantbhp/VME-1.0` | Model Repo | **Gemma Terms of Use** (Weights) / **Apache-2.0** (Wrapper Code) | Upcycled 12-24-12 Looped Multimodal Transformer checkpoints (`BF16`, `FP8`, `4-bit NF4 ~9GB`) + custom `modeling_gemma4_loop.py` + `MODEL_CARD_HF.md`. |
| **2** | `vantbhp/VME-1.0-STEM-Socratic-VN` | Dataset Repo | Non-Commercial Research (3-Teacher Provenance) | Majority-vote ($\ge 2/3$) Vietnamese STEM & Socratic reasoning traces with SymPy-verified final answers, structured JSON rubrics, and zero CJK / zero PII / zero copyrighted NXBGDVN text. |
| **3** | `vantbhp/vn-sovereignty-eval` | Benchmark Dataset | **Apache-2.0** | Open deterministic evaluation suite testing Vietnamese territorial sovereignty (Hoàng Sa, Trường Sa, Biển Đông), 2025 34-province reform (**Thông tư 17/2025/TT-BGDĐT**), zero-CJK output, and missing-RAG abstention. |
| **4** | **Technical Blog + Interactive Colab Demo** | Research Communication & Demo | **Apache-2.0** | `docs/blog_huggingface.md` + `docs/TECHNICAL_REPORT.md` + 1-click `notebooks/demo_pass1_vs_pass2_colab.ipynb` letting any researcher inspect Pass 1 vs Pass 2 and Adaptive Gate routing in under 60 seconds. |

---

## 2. The 60-Second ML Researcher Journey (4-State Specification)

A skeptical ML researcher arriving from GitHub, Hugging Face Daily Papers/Blog, or `r/LocalLLaMA` decides within **60 seconds** whether to star, clone, or dismiss a release. Every touchpoint is designed around a deterministic 4-phase flow:

- **0–10s (Hook & Credibility):** Immediate 1-line architectural hook at top of `README.md` + clean badges (`Open in Colab`, `HF Collection`, `Technical Report`, `vn-sovereignty-eval`, `Code: Apache-2.0`, `Weights: Gemma ToS`). Zero fabricated benchmark numbers; explicit distinction between verified Step-0 proofs and pending Colab G4 eval cells.
- **10–25s (Architectural Audit):** Researcher clicks `architecture/modeling_gemma4_loop.py` or `architecture/modeling_vme_loop.py` and immediately verifies: (a) dynamic Shared-KV boundary check, (b) `h_pass2 = h_pass1 + tanh(alpha) * (Core(RMSNorm(h_pass1)) - h_pass1)`, and (c) Last-Pass-Only KV-Cache proxy.
- **25–45s (1-Command Verification):** Runs `python -m architecture.verify_step0_identity --synthetic` locally (< 2s on CPU) or opens `notebooks/demo_pass1_vs_pass2_colab.ipynb` in Colab to compare Pass 1 (System 1) vs Pass 2 (System 2) outputs and gate probability.
- **45–60s (Artifact Adoption):** Copies 4-bit (~9GB) inference snippet from `MODEL_CARD_HF.md` or pulls `vantbhp/vn-sovereignty-eval` to test their own Vietnamese LLM.

### Mandatory 4-State Interactive UX Contract (Colab Demo & HF Hub Inspection)

Every interactive cell in `notebooks/demo_pass1_vs_pass2_colab.ipynb` and evaluation viewer (`eval/plot_ablation_figures.py` + `eval/ablation_pass1_vs_pass2.py`) MUST cleanly handle all four canonical product states:

| State | Trigger Condition | Required System & UI Behavior |
| :--- | :--- | :--- |
| **1. Loading** | Downloading `google/gemma-4-12B` or `vantbhp/VME-1.0` shards, initializing 4-bit quantization, or executing Pass 1 + Pass 2 forward passes. | Display explicit stage progress (`[1/3] Inspecting Gemma-4 layer_types...`, `[2/3] Running Pass 1 (System 1)...`, `[3/3] Evaluating Adaptive Gate & Pass 2 (System 2)...`), live VRAM usage (GB), and wall-clock latency counters so the notebook never appears frozen. |
| **2. Empty** | User submits a blank prompt, loads an empty JSONL dataset, or inspects a Stage-Gate report prior to Colab G4 training completion. | Never crash with `IndexError` or `ZeroDivisionError`. Render a clear neutral state banner (`"No prompts supplied — select a built-in GDPT 2018 STEM / Sovereignty sample"` or `"Benchmark pending real Colab G4 Stage 1–4 execution"`) with 3 preloaded one-click demo prompts (Math THPT, Multimodal Diagram, Hoàng Sa / Trường Sa Sovereignty). |
| **3. Error** | Missing `HF_TOKEN` for gated `google/gemma-4-12B`, forbidden `-it` base checkpoint passed to `VME1LoopConfig`, GPU OOM (< 9GB VRAM), or Sovereignty Guardrail violation detected. | Fail fast with a human-readable structured diagnostic card explaining **exact cause + 1-line remediation** (e.g., `"Gemma 4 weights require accepting Gemma Terms of Use and exporting HF_TOKEN"`, `"Switch to --load-in-4bit for 12GB GPUs"`, or explicit `GuardrailViolation.code` badge). Never silently swallow exceptions or fabricate fallback metrics. |
| **4. Populated** | Valid Pass 1, Pass 2, and Adaptive Gate outputs (or completed Stage-Gate JSON artifacts) are present. | Render side-by-side structured comparison: (a) **Pass 1 (System 1)** answer & latency, (b) **Adaptive Gate** probability $p_{\text{gate}} \in [0, 1]$ and routing decision (`PASS 1 ONLY` vs `ROUTED TO PASS 2`), (c) **Pass 2 (System 2)** refined answer & delta, (d) **Sovereignty & CJK Guardrail badge** (`PASS` / `FAIL`), and (e) KV-cache token length confirmation proving $O(T)$ non-bloating memory. |

---

## 3. Atomic Launch Tickets (Disjoint File Scope)

To enable parallel execution across specialized engineering roles without merge conflicts, launch readiness is decomposed into disjoint atomic tickets:

| Ticket ID | Role | Disjoint File Scope | Acceptance Criteria (Done Definition) |
| :--- | :--- | :--- | :--- |
| **VME-L01** | Architecture Lead | `architecture/modeling_gemma4_loop.py`, `architecture/modeling_vme_loop.py`, `architecture/verify_step0_identity.py` | Standalone Gemma-4 Looped wrapper passes dynamic Shared-KV check, Step-0 identity (`abs_loss_diff == 0.0` synthetic), non-zero `alpha` gradient, and constant-length Last-Pass-Only KV cache. |
| **VME-L02** | Evaluation & Viz Lead | `eval/ablation_pass1_vs_pass2.py`, `eval/run_stage_gate.py`, `eval/plot_ablation_figures.py` | Deterministic McNemar ablation + Stage-Gate blocker + publication-grade SVG/PNG figure generator reading real JSON outputs (zero hardcoded fake bars). |
| **VME-L03** | Benchmark & Demo Lead | `notebooks/demo_pass1_vs_pass2_colab.ipynb`, `notebooks/colab_g4_quickstart.ipynb`, `vn-sovereignty-eval` dataset export script | One-click Colab notebook executes cleanly with all 4 UX states (`Loading`, `Empty`, `Error`, `Populated`); `vn-sovereignty-eval` passes 100% deterministic guardrail schema tests. |
| **VME-L04** | Product, Content & Legal Lead | `README.md`, `NOTICE`, `docs/RESEARCH_LAB_LAUNCH_PRD.md`, `docs/TECHNICAL_REPORT.md`, `docs/blog_huggingface.md`, `docs/post_localllama_reddit.md`, `docs/MODEL_CARD_HF.md`, `docs/DATASET_CARD_HF.md`, `docs/LEGAL_AND_OPEN_SOURCE_AUDIT.md` | All 9 docs complete with zero stubs/TODOs, zero fabricated benchmark scores, exact Dual-Notice separation (`Apache-2.0` vs `Gemma ToS`), and valid HF YAML frontmatter. |
| **VME-L05** | Colab G4 Training Execution (Post-Code Freeze) | Colab G4 runtime -> `/content/vme_checkpoints/*` -> `vantbhp/VME-1.0` HF weights | Complete Stage 0 (12B base) -> Stage 1 (SFT) -> Stage 2 (DPO) -> Stage 3 (RFT/GRPO) -> Stage 4 (Adaptive Gate), then replace `Pending real Colab G4 run` cells with measured JSON outputs. |

---

## 4. Launch Hypothesis KPIs (Targets Only — NOT Claimed as Achieved)

> **Truthfulness & Measurement Rule:** Every metric in this section is a **pre-launch hypothesis target** for post-release tracking. **None of these numbers have been achieved or measured yet** (`current measured value = Not yet measured — pre-launch`).

### 4.1 Technical / Model Quality Gate Targets (Enforced by `eval/run_stage_gate.py`)

| Gate Metric | Target Hypothesis | Current Measured Status |
| :--- | :--- | :--- |
| Step-0 Synthetic Identity (`abs_loss_diff`) | `== 0.0` (tolerance `< 1e-4`) | **Verified locally: `0.0`** (`verify_step0_identity --synthetic`) |
| Unit & Pipeline Test Suite (`pytest`) | `100%` passing | **Verified locally: `24/24` passed** |
| Stage 1 (SFT) VMLU & VMMU vs Base | Strictly `> google/gemma-4-12B` Base; `0` JSON errors; `0%` CJK | *Not yet measured — Pending real Colab G4 run* |
| Stage 2 (DPO) Output Verbosity & Sovereignty | `30–40%` `<think>` token reduction vs Stage 1; `100%` Sovereignty Suite pass | *Not yet measured — Pending real Colab G4 run* |
| Stage 3 (RFT/GRPO) Pass 1 → Pass 2 Net Gain | `>= +3.0%` net accuracy gain (statistically significant McNemar $p < 0.05$) | *Not yet measured — Pending real Colab G4 run* |
| Stage 4 (Adaptive Gate) Routing & Retention | `25–30%` Pass-2 activation rate while retaining `>= 98%` of full Pass-2 score | *Not yet measured — Pending real Colab G4 run* |
| Consumer Deployment Footprint | 4-bit NF4 inference `<= 9.0 GB` VRAM on RTX 3060 / 4060 | *Not yet measured — Pending Stage 4 export* |

### 4.2 Community & Open-Science Adoption Hypotheses (30 Days Post-Launch)

| Adoption Metric | 30-Day Launch Hypothesis Target | Current Measured Status |
| :--- | :--- | :--- |
| GitHub Stars (`vantbhp/VME-1.0`) | Hypothesis target: `500–1,000+` stars | *Not yet measured — Pre-launch* |
| Hugging Face Collection Likes (`vantbhp/vme-1-0`) | Hypothesis target: `150+` likes across collection items | *Not yet measured — Pre-launch* |
| `vantbhp/vn-sovereignty-eval` External Evaluations | Hypothesis target: `>= 5` community PRs or third-party model reports | *Not yet measured — Pre-launch* |
| Colab Demo Reproducibility | Hypothesis target: `0` unbroken links / `0` unhandled notebook crashes | *Not yet measured — Pre-launch* |

---

## 5. Launch Go / No-Go Checklist

- [x] **Code & Mathematical Invariants:** Local `pytest` (`24/24` passed) and `verify_step0_identity --synthetic` (`abs_loss_diff = 0.0`, `alpha_step0_grad_norm = 0.022072`, `kv_cache_len = 16`).
- [x] **Legal & Copyright Audit:** Dual-Notice (`LICENSE` Apache-2.0 + `NOTICE` Gemma ToS), 24/24 permissive `pyproject.toml` dependencies, 0 copyrighted NXBGDVN PDFs, 0 PII (Decree 13/2023/NĐ-CP), Founder public/private repo boundary documented.
- [x] **Zero-Fabrication Discipline:** All unmeasured VMLU, VMMU, Pass-2 gain, and community adoption cells explicitly marked `Pending real Colab G4 run` or `Not yet measured`.
- [ ] **Colab G4 Full Run (Ticket VME-L05):** Execute Stages 0–4 on 1× RTX PRO 6000 96GB, upload checkpoints to `vantbhp/VME-1.0`, populate measured benchmark tables, and publish HF Blog + `r/LocalLLaMA` announcement.
