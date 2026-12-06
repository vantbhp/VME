# VME-1.0: Retrofitting Gemma 4 12B Unified into a System-1/System-2 Looped Multimodal Transformer for Vietnamese Education on a Single 96GB GPU

**Authors:** `vantbhp` and VME-1.0 Open Research Contributors  
**Repository:** `https://github.com/vantbhp/VME-1.0`  
**Hugging Face Collection:** `https://huggingface.co/collections/vantbhp/vme-1-0`  
**Code License:** Apache-2.0 (`LICENSE`) | **Derived Weights License:** Gemma Terms of Use (`NOTICE`)  
**Status:** Architecture, Data Factory, Guardrail & Verification Suite Complete (`24/24` unit tests passing; local synthetic Step-0 `abs_loss_diff = 0.0`); Full 4-Stage Colab G4 Training & Benchmark Runs Pending Execution.

---

## Abstract

We present **VME-1.0 (Vietnamese Multimodal Education 1.0)**, a non-commercial open-research framework that retrofits Google's encoder-free multimodal base model **`google/gemma-4-12B`** into an **Adaptive-Depth Looped Multimodal Transformer (12-24-12)** tailored for Vietnamese K-12 education under the **GDPT 2018** curriculum (including **Thông tư 17/2025/TT-BGDĐT** updates) — engineered to train end-to-end on a **single 96GB GPU** (Google Colab G4, NVIDIA RTX PRO 6000 Blackwell Server Edition) and serve locally in **4-bit (~9GB VRAM)**. Rather than expanding parameter count via Mixture-of-Experts (MoE) upcycling—which inflates VRAM footprint, risks router collapse under small-batch LoRA, and cannot comfortably execute full-weight reinforcement learning on one 96GB GPU—VME-1.0 allocates **test-time latent depth** by looping a dynamically verified 24-layer Core block `[12, 36)` up to two passes while keeping the 12-layer Prelude `[0, 12)` and 12-layer Coda `[36, 48)` single-pass. To prevent upcycling instability, we introduce: (1) **Dynamic Shared-KV Boundary Inspection** guaranteeing the looped Core never cuts across Gemma 4's Shared KV Cache tail layers, (2) a **Zero-Initialized Residual Gate** $h_{\text{pass2}} = h_{\text{pass1}} + \tanh(\alpha)\cdot(\text{Core}(\text{RMSNorm}(h_{\text{pass1}})) - h_{\text{pass1}})$ with $\alpha = 0$ yielding exact Step-0 mathematical identity ($\Delta \mathcal{L} = 0.0$) and unit initial gradient ($\left.\partial \tanh(\alpha)/\partial \alpha\right|_0 = 1$), (3) a **Dory1.0-style Last-Pass-Only KV Cache** keeping KV memory strictly $O(T)$ across loop depth, and (4) a **frozen-backbone Stage-4 Adaptive Depth Gate** targeting 25–30% Pass-2 activation. For data provenance and legal hygiene, we pair a **3-Teacher Majority-Vote Council** (`DeepSeek-V4.1-Flash-1017`, `Qwen4-35B-A3B`, `openai/gpt-oss-120b` via offline H100 batch inference) with a **copyright-clean local SGK RAG pipeline** (0% NXBGDVN text committed) and a deterministic **Sovereignty & Anti-Hallucination Guardrail**. On local offline verification, the architecture achieves exact Step-0 identity (`abs_loss_diff = 0.0`, `max_logit_abs_diff = 0.0`, `alpha_step0_grad_norm = 0.022072`, constant KV cache length `16 == 16`) and passes `24/24` unit tests. Full 12B training and VMLU/VMMU/Pass-2 ablation evaluations are explicitly reported as *Pending real Colab G4 run*.

---

## Tóm tắt Điều hành (Vietnamese Executive Summary)

**VME-1.0 (Vietnamese Multimodal Education 1.0)** là dự án nghiên cứu mở phi thương mại tái cấu trúc mô hình đa phương thức **`google/gemma-4-12B`** (bản Base, tuyệt đối không dùng `-it`) thành kiến trúc **Looped Multimodal Transformer thích ứng độ sâu (System 1 / System 2: 12-24-12)** phục vụ giáo dục phổ thông Việt Nam (chương trình **GDPT 2018**, cập nhật theo **Thông tư 17/2025/TT-BGDĐT**). Toàn bộ lộ trình huấn luyện 4 giai đoạn (`SFT -> DPO -> RFT/GRPO -> Adaptive Gate`) được thiết kế chạy trọn vẹn trên **1 GPU 96GB duy nhất** (Colab G4 — NVIDIA RTX PRO 6000) và triển khai suy luận 4-bit (~9GB VRAM) trên GPU phổ thông (RTX 3060/4060).

Bốn đóng góp kỹ thuật cốt lõi của VME-1.0 gồm:
1. **Phân vùng 12-24-12 tự động tránh vùng Shared KV Cache:** Quét trực tiếp `config.json` của Gemma 4 để đảm bảo khối Core 24 tầng lặp `[12, 36)` không bao giờ cắt ngang các tầng đuôi dùng Shared KV Cache `[36, 48)`.
2. **Cổng thặng dư khởi tạo bằng 0 (`Zero-Init Residual Gate`):** Sử dụng $\tanh(\alpha)$ với $\alpha = 0$ giúp tại Bước 0, mô hình lặp cho kết quả đồng nhất tuyệt đối với mô hình gốc (`abs_loss_diff = 0.0`) mà vẫn giữ đạo hàm khởi điểm bằng $1$ để huấn luyện mượt ngay từ bước đầu tiên.
3. **Bộ nhớ KV chỉ ghi ở lượt cuối (`Last-Pass-Only KV Cache`):** Các lượt lặp trung gian dùng vùng đọc tạm không ghi đè, giữ bộ nhớ KV luôn cố định $O(T)$ dù lặp 1 hay 2 lượt.
4. **Dữ liệu sạch bản quyền & Chủ quyền lãnh thổ:** Kết hợp Hội đồng 3 Giáo viên bỏ phiếu quá bán 2/3 (`DeepSeek-V4.1-Flash-1017`, `Qwen4-35B-A3B`, `openai/gpt-oss-120b`), công cụ dựng SGK RAG cục bộ từ nguồn miễn phí `taphuan.nxbgd.vn` (0% tệp PDF/văn bản NXBGDVN trong Git/HF), 0% dữ liệu cá nhân (Nghị định 13/2023/NĐ-CP), và bộ lọc cứng bảo vệ chủ quyền Hoàng Sa, Trường Sa, Biển Đông cùng đơn vị hành chính 34 tỉnh/thành năm 2025.

*Minh bạch khoa học:* Ở thời điểm công bố bản báo cáo kỹ thuật này, các bất biến toán học cục bộ đã được kiểm chứng thực tế (`24/24` kiểm thử đơn vị đạt; `verify_step0_identity --synthetic` đạt `abs_loss_diff = 0.0`, `kv_cache_len = 16`). Các điểm chuẩn VMLU, VMMU và thí nghiệm so sánh Pass 1 vs Pass 2 trên trọng số 12B đầy đủ đang ở trạng thái **Chờ chạy thực tế trên Colab G4** và sẽ được cập nhật từ tệp JSON đầu ra thật sau khi hoàn tất Stage 1–4.

---

## 1. Introduction & Motivation: Why Looped Transformers Beat MoE LoRA on 1× 96GB GPU

Vietnamese K-12 education presents a distinctive multimodal reasoning challenge: a single model must handle dense symbolic math (THPT Quốc gia True/False & Short-Answer formats, Olympiad/HSG proofs), visual STEM diagrams (geometry figures, circuit schematics, chemistry graphs), Socratic pedagogical hints, and strict factual grounding in Vietnamese History, Geography, and Civic Education (GDCD/KTPL).

When building a domain-specialized 12B-class model under a **single-GPU compute budget (1× 96GB RTX PRO 6000)**, practitioners often consider sparse **Mixture-of-Experts (MoE) upcycling** with LoRA adapters. We analyzed and rejected MoE LoRA upcycling for four concrete engineering reasons:

| Engineering Dimension | MoE Upcycling + LoRA (Rejected) | VME-1.0 Looped 12-24-12 Upcycling (Adopted) |
| :--- | :--- | :--- |
| **Parameter & VRAM Footprint** | Duplicating FFN experts ($4\times$–$8\times$) rapidly exceeds 96GB during BF16 GRPO rollouts and breaks 9GB consumer 4-bit serving. | **Zero extra expert FFNs.** Reuses the existing 24-layer Core `[12, 36)` across passes; parameter overhead is `< 0.1%` (transition RMSNorm, scalar $\alpha$, and lightweight Stage-4 MLP gate). |
| **Optimization Stability on Single GPU** | Sparse routing under small micro-batches (`bsz=1–2`) suffers load-balancing collapse and noisy auxiliary losses. | Dense, deterministic 2-pass Core execution during Stages 1–3; exact Step-0 mathematical identity eliminates distribution shock. |
| **Test-Time Compute Allocation** | Static FLOPs per token regardless of problem difficulty; cannot re-examine latent visual/algebraic state. | **System 1 / System 2 Adaptive Depth:** 1 pass (48 effective layers) for easy queries; 2 passes (72 effective layers) routed only to the hardest **25–30%** queries in Stage 4. |
| **Multimodal Base Preservation** | Modifying FFN topology across all layers risks degrading Gemma 4's encoder-free vision-text alignment. | Freezing Prelude `[0, 12)` and Coda `[36, 48)` during Stage-1 SFT preserves raw visual tokenization and output decoding while specializing the 24-layer Core for iterative reasoning. |

### 1.1 Why `google/gemma-4-12B` Base (and NEVER `-it`)

`VME1LoopConfig.validate_base_model_id()` hard-blocks any checkpoint ending in `-it`, `_it`, `-instruct`, or `_instruct`. Instruction-tuned Gemma checkpoints embed strong RLHF formatting priors—specifically a long-prompt `thought\n` attractor loop where multi-paragraph Vietnamese RAG contexts or structured rubric instructions trigger runaway internal monologue loops. Starting from **`google/gemma-4-12B` (Base)** gives VME-1.0 full control over its `<think>` reasoning grammar, JSON rubric adherence, Socratic restraint, and missing-RAG refusal behavior.

---

## 2. Architecture: 12-24-12 Adaptive-Depth Looped Multimodal Transformer

Implemented in [`architecture/modeling_vme_loop.py`](../architecture/modeling_vme_loop.py) and the standalone drop-in module [`architecture/modeling_gemma4_loop.py`](../architecture/modeling_gemma4_loop.py), VME-1.0 wraps Gemma 4's multimodal embedding pipeline (`embed_tokens` + `get_image_features` masked scatter) without modifying the vision front-end or vocabulary head.

### 2.1 Dynamic Shared-KV-Safe Layer Partitioning (12-24-12)

Gemma 4 architectures interleave `sliding_attention` and `full_attention` layers and may employ **Shared KV Cache** layers in the upper tail of the 48-layer stack (e.g., layers `36..47` reusing KV projections from earlier layers). Naively looping layers that belong to a Shared KV Cache tail corrupts attention keys/values between passes.

At load time, `inspect_gemma4_layout(config)` reads `text_config.num_hidden_layers`, `layer_types`, `num_kv_shared_layers`, `shared_kv_layer_start`, and `kv_shared_layer_indices` directly from `config.json`, partitioning the 48 decoder layers into three contiguous blocks:

```text
Input (Text + Vision Tokens)
       │
       ▼
┌─────────────────────────────────────────┐
│  PRELUDE: Layers [0, 12)   — 1 Pass     │  (Commits KV cache normally)
└─────────────────────────────────────────┘
       │  h_0
       ▼
┌─────────────────────────────────────────┐
│  CORE:    Layers [12, 36)  — Pass 1     │  (Ephemeral KV proxy if Pass 2 may run)
└─────────────────────────────────────────┘
       │  h_pass1
       ├──────────────────────────┐
       │                          ▼
       │            ┌───────────────────────────┐
       │            │ Stage-4 Adaptive Gate     │  p = σ(MLP(RMSNorm(pool(h_pass1))))
       │            │ p < τ (System 1: ~70–75%) │──► Bypass Pass 2 (commit Pass-1 KV)
       │            │ p ≥ τ (System 2: ~25–30%) │
       │            └─────────────┬─────────────┘
       │                          ▼
       │            ┌───────────────────────────┐
       │            │ CORE: Layers [12, 36)     │  Core(RMSNorm(h_pass1))
       │            │ Pass 2 (Commits KV cache) │
       │            └─────────────┬─────────────┘
       │                          │
       ▼                          ▼
  h_out = h_pass1 + tanh(α) · (Core(RMSNorm(h_pass1)) - h_pass1)
       │
       ▼
┌─────────────────────────────────────────┐
│  CODA:    Layers [36, 48)  — 1 Pass     │  (Shared-KV tail preserved; commits KV)
└─────────────────────────────────────────┘
       │
       ▼
  Final Norm + LM Head -> Logits
```

**Hard Boundary Invariant:** `inspect_gemma4_layout()` asserts:
$$\text{prelude\_layers} + \text{core\_layers} \le \text{shared\_kv\_start\_idx}$$
With `12 + 24 = 36 <= 36`, the 24-layer Core `[12, 36)` is guaranteed to reside strictly below any Shared KV Cache tail `[36, 48)`. If a future checkpoint shifts `shared_kv_start_idx` downward, initialization raises an explicit `ValueError` rather than silently corrupting KV states.

### 2.2 Zero-Init Residual Gate: Mathematical Proof of Step-0 Identity & Gradient Flow

Let $h_1 = \text{Core}(h_0) \in \mathbb{R}^{B \times T \times D}$ denote the hidden state after Pass 1 of the 24-layer Core, and let $\text{RN}(\cdot)$ denote `VMERMSNorm` (computed in FP32 for numerical stability, then cast back to BF16/input dtype). The Pass-2 transition is defined as:

$$h_2 = h_1 + \tanh(\alpha) \cdot \left(\text{Core}(\text{RN}(h_1)) - h_1\right)$$

where $\alpha \in \mathbb{R}$ is a learnable FP32 scalar initialized at $\alpha_0 = 0.0$.

**Theorem 1 (Exact Step-0 Mathematical Identity).**  
At initialization ($\alpha = 0$), $\tanh(0) = 0$, hence:
$$h_2 = h_1 + 0 \cdot \left(\text{Core}(\text{RN}(h_1)) - h_1\right) \equiv h_1.$$
Passing $h_2$ through the untouched Coda `[36, 48)` and `lm_head` produces logits identically equal to the unmodified `google/gemma-4-12B` Base model:
$$\left|\mathcal{L}_{\text{CE}}(\text{VME-1.0-Init}) - \mathcal{L}_{\text{CE}}(\text{gemma-4-12B})\right| = 0.$$

**Theorem 2 (Non-Vanishing Step-0 Gradient Flow).**  
Define the iterative refinement delta $\Delta h = \text{Core}(\text{RN}(h_1)) - h_1$. Differentiating the training loss $\mathcal{L}$ with respect to $\alpha$ at $\alpha = 0$:
$$\left.\frac{\partial \mathcal{L}}{\partial \alpha}\right|_{\alpha=0} = \left\langle \frac{\partial \mathcal{L}}{\partial h_2},\; \left.\frac{\partial \tanh(\alpha)}{\partial \alpha}\right|_{\alpha=0} \cdot \Delta h \right\rangle = \left\langle \frac{\partial \mathcal{L}}{\partial h_2},\; \operatorname{sech}^2(0) \cdot \Delta h \right\rangle = \left\langle \frac{\partial \mathcal{L}}{\partial h_2},\; \Delta h \right\rangle.$$
Because $\operatorname{sech}^2(0) = 1 \neq 0$ (unlike quadratic gates such as $\alpha^2$, whose derivative vanishes at $0$), $\alpha$ receives immediate, unattenuated gradient signal at Step 0 while $\tanh(\alpha) \in (-1, 1)$ smoothly bounds the residual interpolation during Stage-1 warmup.

### 2.3 Dory1.0-Style Last-Pass-Only KV Cache ($O(T)$ Memory)

If a looped decoder naively appends keys and values to `past_key_values` on every Core pass, KV cache length doubles from $T$ to $2T$ per token for layers `[12, 36)` and breaks positional alignment for subsequent autoregressive decoding steps.

VME-1.0 implements `LastPassOnlyKVCache` and `EphemeralHFCacheProxy` (wrapping Hugging Face `DynamicCache`):
1. **Prelude `[0, 12)`:** Runs once and commits K/V normally into `past_key_values`.
2. **Core Pass 1 `[12, 36)` (when Pass 2 may execute):** Receives a non-mutating ephemeral view (`_make_ephemeral_cache(past_key_values)`) that concatenates historical prefix K/V with the current step's Pass-1 K/V solely inside scratch memory, discarding the scratch buffers immediately after Pass 1.
3. **Core Pass 2 `[12, 36)` (or Pass 1 if Adaptive Gate exits early):** Commits K/V directly into the persistent `past_key_values`.
4. **Coda `[36, 48)`:** Runs once and commits K/V normally.

**Memory Invariant:** For every layer $\ell \in [0, 48)$ and sequence length $T$, the persistent KV cache length is strictly $T$ regardless of whether $1$ or $2$ Core passes executed.

### 2.4 Stage-4 Adaptive Depth Gate

After Stages 1–3 produce `VME-1.0-RFT`, **100% of backbone weights are frozen** (`freeze_entire_backbone: true`) and a lightweight MLP router (`AdaptiveDepthGate`) is trained on Pass-1 hidden states:

$$z = \text{Pool}(h_1, \text{mask}), \qquad p_{\text{pass2}} = \sigma\!\left(W_2 \cdot \text{Dropout}\!\left(\text{SiLU}\!\left(W_1 \cdot \text{RN}(z)\right)\right)\right)$$

with bottleneck width $D_{\text{gate}} = \max(64, \lfloor 0.25 D \rfloor)$ and last-token non-padding pooling (`gate_pooling: last_token`). Training optimizes a class-weighted binary cross-entropy loss (`pos_weight = 2.5`) on oracle labels $y_i = \mathbb{I}[\text{Pass 1 wrong} \land \text{Pass 2 right}]$ plus a sparsity regularizer steering mean activation probability toward the 25–30% target band:

$$\mathcal{L}_{\text{gate}} = \text{BCE}_{\text{weighted}}(p_{\text{pass2}}, y) + \lambda_{\text{sparse}} \cdot \left(\bar{p}_{\text{pass2}} - 0.275\right)^2, \qquad \lambda_{\text{sparse}} = 0.35.$$

---

## 3. Data Factory: 3-Teacher Council, Offline H100 Batch & Copyright-Clean SGK RAG

### 3.1 3-Teacher Council with 2/3 Majority Vote & Rejection Sampling

Implemented in [`data_factory/council_3_teachers.py`](../data_factory/council_3_teachers.py), the STEM/English/Socratic data factory fans out prompts asynchronously across three diverse teacher models configured strictly via `.env`:

| Council Role | Teacher Model | Compute / Serving Strategy | Specialization |
| :--- | :--- | :--- | :--- |
| **Teacher 1** | `DeepSeek-V4.1-Flash-1017` | Async API via Microsoft Foundry | STEM derivations, visual graph reasoning, code |
| **Teacher 2** | `Qwen4-35B-A3B` | Self-hosted vLLM on AWS `g7e.4xlarge` spot | Vietnamese fluency, long-context & multimodal traces |
| **Teacher 3** | `openai/gpt-oss-120b` | **Offline H100 Batch (Method A):** vLLM on 1× NVIDIA H100 NVL 94GB | Independent arbiter, JSON pedagogical rubric & Socratic clarity |

**Offline H100 Batch Strategy (Method A for `gpt-oss-120b`):** Rather than blocking interactive training sessions on a 120B live API, Teacher 3 runs offline high-throughput batch inference on a single 94GB H100 NVL via vLLM, emitting structured JSONL shards joined by `sample_id` into the council consensus pass.

**Consensus & Rejection Sampling Criteria:**
1. Extract canonical final answers (`\boxed{...}` or rubric `final_answer`) and check mathematical equivalence using both normalized string matching and **SymPy** symbolic algebraic equivalence (`answers_equivalent()`).
2. Accept a trace **only** when $\ge 2/3$ teachers agree on the canonical answer.
3. Validate the winning response against `RubricJSONSchema` (Pydantic), zero CJK leakage (`detect_cjk_leakage()`), and `sovereignty_guardrail.validate_text()`.
4. Assemble the Stage-1 SFT mixture strictly at **75% `<think>` reasoning / 15% direct concise / 10% replay preservation** (`configs/stage1_sft.yaml`).

### 3.2 Copyright-Clean Local SGK RAG & Deterministic Sovereignty Guardrail

Parametric memory in global LLMs routinely hallucinates Vietnamese historical dates, misstates the 2025 provincial reorganization (**34 provincial-level administrative units** per **Thông tư 17/2025/TT-BGDĐT**), or leaks foreign maritime claims. VME-1.0 enforces two strict mechanisms:

1. **Zero-Parametric Rule for Social Sciences (`Lịch sử`, `Địa lý`, `GDCD / KTPL`):** `council_3_teachers.py` blocks teachers from answering social-science prompts without retrieved SGK context. Researchers download official free *"Kết nối tri thức với cuộc sống"* digital textbooks locally from `https://taphuan.nxbgd.vn` into git-ignored `./data/sgk_pdfs/` and build a local SQLite FTS5 store via [`data_factory/build_sgk_rag.py`](../data_factory/build_sgk_rag.py). **0% NXBGDVN copyrighted text is committed to Git or Hugging Face.**
2. **Deterministic Guardrail (`data_factory/sovereignty_guardrail.py`):** Applied to both dataset curation and GRPO/Stage-Gate evaluation, enforcing:
   - Zero CJK/Hanzi character leakage (`[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]`).
   - Territorial sovereignty integrity for **Hoàng Sa**, **Trường Sa**, and **Biển Đông** (rejecting nine-dash line endorsements and foreign sovereignty claims).
   - Post-2025 administrative reform consistency (**34 provincial units**, flagging outdated 63-province statements in post-2025 contexts).
   - Ungrounded 4-digit year detection against provided RAG context + prompt.
   - Mandatory explicit abstention (`is_proper_rag_refusal()`) when History/Geography/GDCD context is absent.

---

## 4. Four-Stage Sequential Curriculum (Single 96GB GPU)

All four stages share strict Colab G4 engineering safeguards (`train/colab_utils.py`): `save_total_limit = 1`, automatic `/content` disk guard (`min_free_disk_gb = 25.0`), Google Drive & Private HF checkpoint sync, and **mandatory Stage-Gate blocking** (`eval/run_stage_gate.py`) preventing Stage $k+1$ from starting unless Stage $k$ passes.

| Stage | Script & Config | Trainable Parameters | Objective & Key Hyperparameters | Mandatory Stage-Gate Exit Criteria |
| :---: | :--- | :--- | :--- | :--- |
| **Stage 0** | `verify_step0_identity.py` | None (Verification) | Verify `12-24-12` Shared-KV safety, `abs_loss_diff == 0.0`, non-zero $\nabla_\alpha$, constant KV length. | Exact Step-0 identity & KV invariant pass. |
| **Stage 1 (SFT)** | `train/stage1_sft_colab_g4.py` (`configs/stage1_sft.yaml`) | **Phase 1a (200 steps):** `loop_alpha` + `loop_transition_norm` only (`lr=5e-4`). **Phase 1b:** Full FT of 24 Core layers (`lr=1.5e-5`, Prelude/Coda/Emb/Head frozen). | Fixed 2-pass SFT (`bsz=2`, `grad_accum=16`, `max_seq=4096`, `paged_adamw_8bit`, BF16, Liger Kernel, grad ckpt). Mix: 75% `<think>`, 15% direct, 10% replay. | `VMLU > Base` AND `VMMU > Base`; `0` JSON errors; `0%` CJK leakage. |
| **Stage 2 (DPO)** | `train/stage2_dpo_socratic.py` (`configs/stage2_dpo.yaml`) | BF16 LoRA (`r=64`, `alpha=128`, all 48 layers + `loop_transition_norm`), merged on completion. | Socratic tutoring, 30–40% `<think>` verbosity reduction, missing-RAG refusal (`beta=0.1`, `lr=5e-6`, 3k–5k pairs). | `100%` Sovereignty Suite pass; output length reduced vs Stage 1 without VMLU regression. |
| **Stage 3 (RFT / GRPO)** | `train/stage3_rft_grpo.py` (`configs/stage3_rft_grpo.yaml`) | 24 Core layers (`lr=2e-6`, `beta=0.04` KL vs DPO ref). | 6 rollouts/prompt (`T=0.8`, `top_p=0.95`, budget 1280 tokens). Verifiable rewards: SymPy exact (`+1.0`), valid JSON + clean Vi (`+0.3`), over-budget (`-0.5`), RAG hallucination (`-2.0`), sovereignty violation (`-2.0`). | `100%` Sovereignty Suite pass; Pass 1 vs Pass 2 ablation proves **$\ge +3.0\%$ net gain**. |
| **Stage 4 (Adaptive Gate)** | `train/stage4_train_gate.py` (`configs/stage4_gate.yaml`) | `AdaptiveDepthGate` MLP only (**100% backbone frozen**). | 8 epochs (`lr=1e-3`, `bsz=32`, `pos_weight=2.5`, target routing `0.275`, $\lambda=0.35$). Exports BF16, FP8, and 4-bit NF4 (`~9GB` VRAM). | `100%` Sovereignty Suite pass; Pass-2 routing in `[25%, 30%]` (hard tolerance `[20%, 35%]`), retaining `>= 98%` of full Pass-2 score. |

---

## 5. Experimental Verification & Pending Benchmark Results

### 5.1 Verified Local Mathematical & Engineering Invariants (Executed Live)

The following measurements were obtained directly from live command execution on this repository (macOS Python 3.12 `.venv`, CPU):

1. **Automated Test Suite (`pytest -q`):** **`24 passed in 1.64s`** covering `test_modeling_vme_loop.py`, `test_council_and_rag.py`, `test_sovereignty_guardrail.py`, and `test_training_and_eval.py`.
2. **Offline Step-0 Identity & KV Verification (`python -m architecture.verify_step0_identity --synthetic`):**

| Verified Metric | Measured Value (Synthetic 48-Layer Gemma-4 Spec) | Expected / Invariant | Status |
| :--- | :---: | :---: | :---: |
| `num_hidden_layers` | `48` (`[0,12)` / `[12,36)` / `[36,48)`) | `12 + 24 + 12 = 48` | **PASS** |
| `shared_kv_start_idx` | `36` (`core_respects_shared_kv_boundary = true`) | `core_end <= 36` | **PASS** |
| `base_eval_loss` | `6.347680568695068` | Reference loss | **MEASURED** |
| `vme_init_eval_loss` | `6.347680568695068` | Exact match | **PASS** |
| `abs_loss_diff` | **`0.0`** | `< 1e-4` | **PASS** |
| `max_logit_abs_diff` | **`0.0`** | `< 1e-4` | **PASS** |
| `max_pass2_vs_pass1_hidden_diff` | **`0.0`** | `== 0.0` | **PASS** |
| `alpha_step0_value` | `0.0` | `== 0.0` | **PASS** |
| `alpha_step0_grad_norm` | **`0.022072266787290573`** | `> 0.0` (non-vanishing) | **PASS** |
| `kv_cache_len_pass1` / `kv_cache_len_pass2` | **`16`** / **`16`** (`expected_seq_len = 16`) | `len_p1 == len_p2 == T` | **PASS** |

### 5.2 Stage-by-Stage Full 12B Evaluation Table (Pending Real Colab G4 Run)

> **No Fabricated Numbers Policy:** Real 12B training on Colab G4 (`1x NVIDIA RTX PRO 6000 96GB`) has not yet been executed. All cells below remain explicitly marked **`Pending real Colab G4 run`** until populated from verified `eval/run_stage_gate.py` and `eval/ablation_pass1_vs_pass2.py` JSON outputs.

| Model / Stage | VMLU (%) | VMMU (%) | `vn-sovereignty-eval` (%) | CJK Leak Rate | Mean Output Tokens | Pass 1 → Pass 2 Net Gain | Pass-2 Routing Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemma-4-12B` (Base) | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending* | *Pending* | N/A | 0% |
| `VME-1.0-Init` (12B Stage 0) | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending* | *Pending* | *Pending (Expect 0.0%)* | 100% |
| `VME-1.0-SFT` (Stage 1) | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending* | *Pending* | *Pending* | 100% |
| `VME-1.0-DPO` (Stage 2) | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending* | *Pending* | *Pending* | 100% |
| `VME-1.0-RFT` (Stage 3) | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending* | *Pending* | *Pending (Gate ≥ +3.0%)* | 100% |
| `VME-1.0-Final` (Stage 4) | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending real Colab G4 run* | *Pending* | *Pending* | *Pending* | *Target 25–30%* |

### 5.3 Pass 1 vs Pass 2 Contingency & McNemar Ablation Template (`eval/ablation_pass1_vs_pass2.py`)

| Contingency Cell / Metric | Stage 3 (`VME-1.0-RFT`) | Stage 4 (`VME-1.0-Final`, Adaptive) |
| :--- | :---: | :---: |
| Both Correct (P1 ✓, P2 ✓) | *Pending real Colab G4 run* | *Pending real Colab G4 run* |
| Fixed by Pass 2 (P1 ✗ → P2 ✓) | *Pending real Colab G4 run* | *Pending real Colab G4 run* |
| Broken by Pass 2 (P1 ✓ → P2 ✗) | *Pending real Colab G4 run* | *Pending real Colab G4 run* |
| Both Wrong (P1 ✗, P2 ✗) | *Pending real Colab G4 run* | *Pending real Colab G4 run* |
| Error Correction Rate (%) | *Pending real Colab G4 run* | *Pending real Colab G4 run* |
| Exact Two-Sided McNemar $p$-value | *Pending real Colab G4 run* | *Pending real Colab G4 run* |
| Pass-2 / Pass-1 Latency Ratio | *Pending real Colab G4 run* | *Pending real Colab G4 run* |

---

## 6. Limitations, Ethics & Legal Compliance

1. **Pending Empirical 12B Training Validation:** While the architecture, Step-0 mathematical identity, KV-cache invariance, data factory consensus, and guardrails are verified locally, empirical accuracy gains on VMLU/VMMU and real Pass-2 net gain depend on completing the real Colab G4 Stage 1–4 training runs.
2. **Maximum Loop Depth ($K=2$):** VME-1.0 caps Core depth at 2 passes (72 effective layers) to preserve single-GPU GRPO throughput and predictable consumer latency. Extending to $K \ge 3$ is left for future multi-GPU ablations.
3. **Dual-License Legal Clarity:** Source code, RAG scripts, guardrails, and `vn-sovereignty-eval` are licensed under **Apache-2.0** (`LICENSE`). Derived model weights (`vantbhp/VME-1.0`) are subject to the **Gemma Terms of Use** (`ai.google.dev/gemma/terms`, see `NOTICE`). Synthetic STEM/Socratic data is released for non-commercial open research with explicit 3-Teacher provenance disclosure.
4. **Copyright & Privacy:** Zero copyrighted NXBGDVN PDFs or textbook text are redistributed; zero PII is present (Vietnam Decree 13/2023/NĐ-CP). See [`docs/LEGAL_AND_OPEN_SOURCE_AUDIT.md`](LEGAL_AND_OPEN_SOURCE_AUDIT.md).

---

## 7. Citation

```bibtex
@misc{vantbhp2026vme1,
  title        = {VME-1.0: Retrofitting Gemma 4 12B Unified into a System-1/System-2 Looped Multimodal Transformer for Vietnamese Education on a Single 96GB GPU},
  author       = {vantbhp and VME-1.0 Open Research Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/vantbhp/VME-1.0}},
  note         = {Hugging Face Collection: \url{https://huggingface.co/collections/vantbhp/vme-1-0}}
}
```
