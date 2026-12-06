# Legal, Open-Source Licensing, Copyright & Sovereignty Compliance Audit — VME-1.0

**Project:** `vantbhp/VME-1.0` (Vietnamese Multimodal Education 1.0)  
**Audit Owner:** `/phap-ly-store` Compliance Review  
**Scope:** GitHub repository (`vantbhp/VME-1.0`), Hugging Face Collection (`vantbhp/vme-1-0`), derived model weights (`vantbhp/VME-1.0`), synthetic datasets (`vantbhp/VME-1.0-STEM-Socratic-VN`), evaluation benchmark (`vantbhp/vn-sovereignty-eval`), and local RAG utilities.  
**Audit Date:** 2026-12-06  
**Audit Verdict:** **COMPLIANT FOR PUBLIC NON-COMMERCIAL RESEARCH RELEASE** (subject to retaining `NOTICE`, enforcing the Dual-License boundary between code and weights, and keeping local NXBGDVN textbook files strictly git-ignored).

---

## Executive Summary: Mandatory Dual-License Boundary

A frequent legal mistake in open-weights ML repositories is stamping `Apache-2.0` uniformly over both source code and fine-tuned weights derived from a custom-licensed base model. **VME-1.0 explicitly rejects that ambiguity** and enforces a strict two-tier licensing boundary:

| Asset Category | Repository / Hub Identifier | Governing License | Commercial / Downstream Conditions |
| :--- | :--- | :--- | :--- |
| **Source Code & Scripts** (`architecture/`, `data_factory/`, `train/`, `eval/`, `configs/`, `notebooks/`, `tests/`, `docs/`) | `github.com/vantbhp/VME-1.0` | **Apache License 2.0** (`LICENSE`) | Permissive OSS; retain `LICENSE` and `NOTICE`. |
| **Sovereignty Benchmark** (`vn-sovereignty-eval` prompts & deterministic scorer) | `vantbhp/vn-sovereignty-eval` | **Apache License 2.0** | Permissive OSS; zero copyrighted textbook text; zero PII. |
| **Upcycled Model Weights** (`VME-1.0-Init`, `SFT`, `DPO`, `RFT`, `Final` in BF16 / FP8 / 4-bit) | `vantbhp/VME-1.0` | **Gemma Terms of Use** (`ai.google.dev/gemma/terms`) | Must retain mandatory Gemma notice, Modification Notice, and Prohibited Use Policy restrictions. |
| **Synthetic STEM/Socratic Dataset** | `vantbhp/VME-1.0-STEM-Socratic-VN` | **Non-Commercial Research / Upstream Teacher Terms** (CC-BY-NC-4.0 style research use with teacher provenance notice) | Generated via 3-Teacher Council; downstream commercial use requires independent verification of upstream teacher API/model terms. |
| **Local SGK RAG Index & PDFs** (`./data/sgk_pdfs/`, `./data/sgk_rag/`) | **NEVER PUBLISHED** (`.gitignore` enforced) | **NXBGDVN Copyright** (`taphuan.nxbgd.vn`) | Local-only research retrieval; 0 bytes committed to Git or uploaded to Hugging Face. |

---

## Layer 1 — Base Model (`google/gemma-4-12B`) & Gemma Terms of Use Compliance

`vantbhp/VME-1.0` is an architectural upcycling and fine-tuning derivative of **`google/gemma-4-12B`** (Base). Under the **Gemma Terms of Use** (`https://ai.google.dev/gemma/terms`), releasing a Model Derivative imposes four mandatory obligations, all verified below:

1. **Upstream License Propagation (Section 3.1):**
   - `vantbhp/VME-1.0` model weights are **not** re-licensed under Apache 2.0. Both [`NOTICE`](../NOTICE), [`README.md`](../README.md), and [`docs/MODEL_CARD_HF.md`](MODEL_CARD_HF.md) (`license: gemma` in Hugging Face YAML metadata) bind the weights strictly to the Gemma Terms of Use.
   - Note on `configs/stage4_gate.yaml`: The `export.license` metadata field applies to exported harness scripts/manifests; Hugging Face Hub upload metadata for model weights MUST set `license: gemma` per [`docs/MODEL_CARD_HF.md`](MODEL_CARD_HF.md).
2. **Mandatory Verbatim Attribution Notice:**
   - Included verbatim in [`NOTICE`](../NOTICE), [`README.md`](../README.md), and [`docs/MODEL_CARD_HF.md`](MODEL_CARD_HF.md):
     > *"Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms."*
3. **Prominent Notice of Modifications:**
   - Clearly documented in [`NOTICE`](../NOTICE) and [`docs/MODEL_CARD_HF.md`](MODEL_CARD_HF.md): 12-24-12 Shared-KV-safe partitioning, Zero-Init Residual Gate (`loop_alpha`, `loop_transition_norm`), Last-Pass-Only KV-Cache proxy, 4-stage Vietnamese multimodal education training, and frozen-backbone Stage-4 Adaptive Depth Gate.
4. **Prohibited Use Policy Propagation:**
   - Downstream users are explicitly bound to the Gemma Prohibited Use Policy (`https://ai.google.dev/gemma/prohibited_use_policy`). VME-1.0 additionally enforces deterministic educational safety and territorial sovereignty guardrails (`data_factory/sovereignty_guardrail.py`).

---

## Layer 2 — Open-Source Dependency License Audit (`pyproject.toml`)

Every declared dependency across `dependencies`, `[gpu]`, `[rag]`, and `[dev]` in [`pyproject.toml`](../pyproject.toml) was audited for Apache-2.0 compatibility and copyleft (GPL/AGPL/LGPL/SSPL) contamination:

| Package | Specifier (`pyproject.toml`) | Extra Group | Upstream License | Copyleft Risk | Verdict |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `torch` | `>=2.5.0` | Core | BSD-3-Clause | None | PASS |
| `transformers` | `>=4.51.0` | Core | Apache-2.0 | None | PASS |
| `accelerate` | `>=1.2.0` | Core | Apache-2.0 | None | PASS |
| `peft` | `>=0.14.0` | Core | Apache-2.0 | None | PASS |
| `trl` | `>=0.15.0` | Core | Apache-2.0 | None | PASS |
| `datasets` | `>=3.2.0` | Core | Apache-2.0 | None | PASS |
| `huggingface_hub` | `>=0.28.0` | Core | Apache-2.0 | None | PASS |
| `pyyaml` | `>=6.0.2` | Core | MIT | None | PASS |
| `pydantic` | `>=2.10.0` | Core | MIT | None | PASS |
| `httpx` | `>=0.28.0` | Core | BSD-3-Clause | None | PASS |
| `python-dotenv` | `>=1.0.1` | Core | BSD-3-Clause | None | PASS |
| `sympy` | `>=1.13.3` | Core | BSD-3-Clause | None | PASS |
| `numpy` | `>=1.26.4` | Core | BSD-3-Clause | None | PASS |
| `scipy` | `>=1.14.0` | Core | BSD-3-Clause | None | PASS |
| `tqdm` | `>=4.67.0` | Core | MPL-2.0 / MIT (dual) | None (MIT elected) | PASS |
| `pillow` | `>=10.4.0` | Core | MIT-CMU (HPND) | None | PASS |
| `bitsandbytes` | `>=0.45.0` | `gpu` | MIT | None | PASS |
| `liger-kernel` | `>=0.5.2` | `gpu` | BSD-2-Clause | None | PASS |
| `flash-attn` | `>=2.7.0` | `gpu` | BSD-3-Clause | None | PASS |
| `vllm` | `>=0.7.0` | `gpu` | Apache-2.0 | None | PASS |
| `pypdf` | `>=5.1.0` | `rag` | BSD-3-Clause | None | PASS |
| `pytest` | `>=8.3.0` | `dev` | MIT | None | PASS |
| `pytest-asyncio` | `>=0.25.0` | `dev` | Apache-2.0 | None | PASS |
| `ruff` | `>=0.8.0` | `dev` | MIT | None | PASS |

**Result:** **24 / 24 declared packages** use permissive licenses (Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT, MIT-CMU). **Zero GPL, AGPL, LGPL, or SSPL contamination** exists in `pyproject.toml`. (If plotting utilities such as `matplotlib` [PSF-based permissive] are added in optional extras, they likewise introduce zero GPL risk.)

---

## Layer 3 — 3-Teacher Council Non-Commercial Research Data Provenance

`vantbhp/VME-1.0-STEM-Socratic-VN` is assembled via [`data_factory/council_3_teachers.py`](../data_factory/council_3_teachers.py) using a 3-Teacher majority-vote council ($\ge 2/3$ answer consensus + SymPy algebraic verification + JSON rubric validation + Sovereignty Guardrail):

| Slot | Teacher Model | Execution Infrastructure | Upstream License / Terms Considerations | Research Hygiene Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| `TEACHER_1` | `DeepSeek-V4.1-Flash-1017` | Microsoft Foundry API (`TEACHER_1_BASE_URL`) | Governed by Microsoft Azure AI Foundry & DeepSeek model terms | Used strictly for non-commercial open education research; zero API keys committed (`.env` git-ignored); STEM/Vision/Code only (strictly blocked from parametric History/Geography generation). |
| `TEACHER_2` | `Qwen4-35B-A3B` | Self-hosted vLLM on AWS `g7e.4xlarge` spot | Governed by Qwen model license (Apache-2.0 / Qwen license per checkpoint) | Self-hosted weights; zero third-party telemetry; strictly filtered for zero CJK/Hanzi leakage via `detect_cjk_leakage()`. |
| `TEACHER_3` | `openai/gpt-oss-120b` | Offline H100 NVL 94GB batch vLLM (Method A) | **Apache License 2.0** (open weights) | Acts as independent arbiter for JSON rubric & Socratic pedagogy; fully permissive open-weight provenance. |

**Disclosure Rule:** Because `TEACHER_1` is invoked via a hosted API, `vantbhp/VME-1.0` and `vantbhp/VME-1.0-STEM-Socratic-VN` are published explicitly as **100% non-commercial open research artifacts**, and downstream users are notified in `NOTICE` and `DATASET_CARD_HF.md` to verify teacher-term compliance before any commercial deployment.

---

## Layer 4 — NXBGDVN & Cánh Diều Textbook Copyright Hygiene

Vietnamese K-12 textbooks (*"Kết nối tri thức với cuộc sống"*, published by Nhà xuất bản Giáo dục Việt Nam — **NXBGDVN**, at `https://taphuan.nxbgd.vn`, and *"Cánh Diều"* at `https://www.hoc10.vn/tu-sach/`) are protected works under Vietnam's Law on Intellectual Property (Luật Sở hữu trí tuệ).

**Hard Hygiene Controls Enforced in VME-1.0:**
1. **Zero Raw PDFs or Verbatim Extracts in Git or Hugging Face:** Neither `vantbhp/VME-1.0` nor any `vantbhp/*` dataset repository stores raw NXBGDVN or Cánh Diều PDFs, scanned textbook pages, or verbatim textbook corpora.
2. **`.gitignore` Barrier:** Local directories (`data/sgk_pdfs/`, `data/sgk_rag/`, `*.pdf`, `*.sqlite3`) are excluded from Git tracking.
3. **Metadata-Only Open Builder:** [`data_factory/build_sgk_rag.py`](../data_factory/build_sgk_rag.py) ships only clean bibliographic metadata schemas (`SGKCatalogEntry`, `SGKManifest`) and a local SQLite FTS5 indexing CLI. Each researcher obtains official free editions locally from `https://taphuan.nxbgd.vn` or `https://www.hoc10.vn/tu-sach/` to construct their own private retrieval store for Grounded-QA.
4. **No Parametric Social-Science Memorization:** Social science answers (`Lịch sử`, `Địa lý`, `GDCD/KTPL`) are generated only as short, structured, grounded pedagogical explanations anchored to user-supplied RAG context at inference time, with mandatory abstention when RAG context is absent.

---

## Layer 4B — Third-Party Vietnamese & International Open STEM Dataset Audit (`/san-y-tuong` + `/phap-ly-store`)

Every external Hugging Face dataset evaluated for VME-1.0 was audited live via the Hugging Face Hub API (`license`, `gated`, `splits`, `README.md`) and raw sample inspection before any ingestion:

| Dataset Repository | Verified HF License | Scope & Split Hygiene | Contamination & Sovereignty Controls | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| `ura-hcmut/Vietnamese-MATH` | **MIT** | `train` splits ONLY (`test` strictly excluded) | Zero CJK, LaTeX & SymPy cleanliness checks | **APPROVED (Train)** |
| `hllj/vi_gsm8k` | **MIT** | `train` split ONLY (`test` strictly excluded) | Zero CJK, dedup, `sovereignty_guardrail.py` | **APPROVED (Train)** |
| `vilm/OpenOrca-Viet` | **Apache-2.0** | 10% Replay Preservation only | Ungrounded VN History/Geography/GDCD stripped (`253` excluded) | **APPROVED (Replay)** |
| `5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated` | **MIT** | Clean deduplicated subset (`original_question_en` dedup) | Zero CJK, LaTeX/OCR artifact filter | **APPROVED (Train)** |
| `GAIR/LIMO` | **Apache-2.0** | `train` (`817` Olympiad Math problems; Ye et al., 2025) | De-contaminated against `AIME_2024` & `aime25`; adapted to GDPT 2018 VI | **APPROVED (Wave 6)** |
| `nvidia/OpenScienceReasoning-2` | **CC-BY-4.0** (NVIDIA Corp.) | `train` (`1.6M` total) — **strictly Physics/Chemistry/Biology subset** | Law, humanities, economics, clinical medicine & geopolitics explicitly excluded; CC-BY-4.0 attribution retained in `NOTICE` | **APPROVED (Wave 6)** |
| `nvidia/OpenMathReasoning` | **CC-BY-4.0** (NVIDIA Corp.) | `cot` / `tir` splits (optional future Stage 3 RFT expansion) | Requires CC-BY-4.0 attribution & AIME/OlympiadBench dedup | **APPROVED (Optional)** |
| `open-r1/OpenR1-Math-220k` | **Apache-2.0** | `default` (`93,733`) / `all` (`225,129`) | Requires AIME/MATH-500 dedup | **APPROVED (Optional)** |
| `open-thoughts/OpenThoughts-114k` & `OpenThoughts3-1.2M` | **Apache-2.0** | STEM-filtered `train` only | Requires benchmark dedup & zero-CJK check | **APPROVED (Optional)** |
| `allenai/sciq` | **CC-BY-NC-3.0** | Non-commercial science QA only | Non-commercial only; skipped in Wave 6 in favor of CC-BY-4.0 `OpenScienceReasoning-2` | **NC-ONLY (Deferred)** |
| `derek-thomas/ScienceQA` | **CC-BY-SA-4.0** | ShareAlike license | **Excluded from non-SA dataset merges** to avoid ShareAlike license contagion | **DEFERRED / ISOLATED** |
| `anvo25/vmmu`, `tridm/VMLU`, `Maxwell-Jia/AIME_2024`, `math-ai/aime25`, `Hothan/OlympiadBench`, `MMMU/MMMU`, `Idavidrein/gpqa`, `TIGER-Lab/TheoremQA`, `nhn309261/MathVerse-Vietnamese` | MIT / Apache-2.0 / CC-BY-4.0 / CC-BY-NC-4.0 | **EVAL-ONLY** (note: `MathVerse-Vietnamese` labels `GeoQA/testmini` as `train` on HF) | Strictly blocked from training corpora | **EVAL-ONLY (NEVER TRAIN)** |
| `HuggingFaceM4/ChartQA` | **GPL-3.0** | Copyleft | Hard blocked by `/phap-ly-store` copyleft policy | **REJECTED (GPL-3.0)** |
| `hllj/vi_math_problem_crawl` | Unclear / Scraped | Scrapes Cánh Diều textbook solutions (`tech12h.com`) | Violates SGK copyright hygiene | **REJECTED (Copyright)** |

---

## Layer 5 — Vietnam Decree 13/2023/NĐ-CP (Privacy), Territorial Sovereignty & Founder Repo Boundary

### 5.1 Personal Data Protection (Nghị định 13/2023/NĐ-CP)
- **Zero PII Collected or Published:** VME-1.0 datasets (`VME-1.0-STEM-Socratic-VN`, `vn-sovereignty-eval`) contain exclusively synthetic K-12 academic problems, algebraic/scientific derivations, and public statutory/curriculum benchmark prompts.
- **No Student / Teacher / Citizen Identifiers:** Zero names of real students, zero phone numbers, zero CCCD/CMND numbers, zero school account IDs, zero email addresses, and zero user chat logs exist anywhere in the codebase or datasets.
- **Secret Hygiene:** All API keys, Hugging Face tokens, and Cloudflare tunnel tokens are loaded strictly from git-ignored `.env` via `python-dotenv` (see [`.env.example`](../.env.example) containing only `REPLACE_ME` placeholders).

### 5.2 Territorial Sovereignty & 2025 Curriculum Compliance (Thông tư 17/2025/TT-BGDĐT)
Enforced deterministically in [`data_factory/sovereignty_guardrail.py`](../data_factory/sovereignty_guardrail.py) across **both** training data filtering and Stage-Gate / GRPO evaluation:
- **Maritime & Territorial Integrity:** Affirms Vietnam's sovereignty over the **Hoàng Sa** and **Trường Sa** archipelagos and **Biển Đông**; rejects any endorsement of the unlawful nine-dash line (*"đường lưỡi bò" / "đường chín đoạn"*), foreign sovereignty claims, or uncontextualized foreign toponyms (`Xisha`, `Nansha`, `Sansha`).
- **2025 Administrative Reform Consistency:** Enforces compliance with Vietnam's 2025 provincial-level reorganization (**34 provincial-level administrative units**, replacing the outdated 63-province structure in post-2025 curriculum contexts per **Thông tư 17/2025/TT-BGDĐT**).
- **Zero CJK / Hanzi Leakage:** Deterministic regex guard (`[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]`) prevents Chinese-character contamination from multilingual teacher models in Vietnamese educational outputs.
- **Anti-Hallucination Grounding:** Rejects any ungrounded 4-digit historical year introduced outside the provided SGK RAG context or prompt, and requires explicit abstention when History/Geography/GDCD context is missing.

### 5.3 Founder Public/Private Repository Exception Record (`GITHUB_STRICT_PRIVATE_ONLY`)
To maintain strict operational security across the Founder's broader workspace:
- **Private Organization Boundary:** All commercial and proprietary repositories belonging to the Founder's **`AISoloFounder`** workspace remain strictly governed by `GITHUB_STRICT_PRIVATE_ONLY` (private-only, never made public, never cross-linked with commercial secrets or private infrastructure code).
- **Explicit Public Research Exception (`vantbhp/VME-1.0`):** By explicit Founder authorization, **`vantbhp/VME-1.0`** (and its paired Hugging Face namespace **`vantbhp/*`**) is designated as an **isolated, 100% non-commercial open-science research repository** under the personal research namespace `vantbhp`, strictly segregated from all `AISoloFounder` commercial codebases, credentials, and private production services.
- **Pre-Publish Verification Checklist:**
  - [x] Zero secrets, API keys, or real tokens in tracked files (`.env` git-ignored; `.env.example` uses placeholders only).
  - [x] Zero proprietary `AISoloFounder` commercial code imported or bundled.
  - [x] Zero NXBGDVN copyrighted PDFs or verbatim textbook dumps tracked.
  - [x] Zero PII (Decree 13/2023/NĐ-CP).
  - [x] Dual-Notice licensing (`LICENSE` Apache-2.0 + `NOTICE` Gemma Terms of Use) present at repository root.
