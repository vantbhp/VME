# Why We Ditched MoE LoRA and Upcycled Gemma 4 12B into a Looped Transformer on 1× RTX PRO 6000

*An engineering postmortem & open-source blueprint for building **VME-1.0** (`vantbhp/VME-1.0`) — a 12-24-12 Adaptive-Depth Looped Multimodal Transformer for Vietnamese K-12 education on a single 96GB GPU.*

**Links:**
- **GitHub:** `https://github.com/vantbhp/VME-1.0`
- **Hugging Face Collection:** `https://huggingface.co/collections/vantbhp/vme-1-0`
- **Interactive Colab Demo (Pass 1 vs Pass 2):** `https://colab.research.google.com/github/vantbhp/VME-1.0/blob/main/notebooks/demo_pass1_vs_pass2_colab.ipynb`
- **Technical Report:** `docs/TECHNICAL_REPORT.md`
- **Code License:** Apache-2.0 | **Weights License:** Gemma Terms of Use (`NOTICE`)

---

## The Constraint That Shaped Everything: 1× 96GB GPU (and 9GB Local Serving)

When we set out to build an open-source, non-commercial multimodal tutor for Vietnamese K-12 education (**GDPT 2018**, updated for **Thông tư 17/2025/TT-BGDĐT**), we had two unforgiving constraints:

1. **Training ceiling:** One **96GB GPU** (Google Colab G4 — NVIDIA RTX PRO 6000 Blackwell Server Edition). No 8× H100 cluster, no multi-node FSDP safety net.
2. **Deployment ceiling:** Vietnamese teachers and students don't own H100s. The final model has to run locally in **4-bit (~9GB VRAM)** on a single RTX 3060 / 4060 12GB.

Our initial instinct—like half the open-source ML community—was **MoE upcycling with LoRA**. Take a strong 12B multimodal backbone, duplicate FFN layers into experts, attach a router, and slap LoRA on top.

We killed that plan on paper before burning a single GPU hour. Here is why:
- **VRAM math breaks during GRPO:** Duplicating FFN experts inflates weights immediately. Once you add a BF16 reference policy and 6 rollouts per prompt for verifiable RL (GRPO), a single 96GB GPU OOMs—and forget about fitting a 4-bit export into 9GB VRAM.
- **Small-batch router collapse:** With micro-batch size `1–2` and gradient accumulation, sparse MoE routers oscillate wildly unless you babysit auxiliary load-balancing losses across large global batches.
- **Educational reasoning needs *depth*, not just wider memorization:** A student's THPT math proof or circuit diagram doesn't need 8 parallel shallow experts; it needs a second latent pass to check algebra, catch sign flips, and verify constraints.

So we pivoted to **Looped Transformer upcycling (12-24-12 Adaptive Depth)**: keep the exact parameter count of **`google/gemma-4-12B`**, run the Prelude `[0, 12)` once, loop the middle 24-layer Core `[12, 36)` up to **2 passes** (System 1 = 48 effective layers, System 2 = 72 effective layers), and run the Coda `[36, 48)` once.

Along the way, we hit (and engineered around) **five real pitfalls** that silently ruin single-GPU upcycling projects. If you are retrofitting Gemma 4 or any modern hybrid-attention LLM into a Looped Transformer, these five lessons will save you days of wasted compute.

---

## Pitfall 1: Starting from `gemma-4-12B-it` Triggers the `thought\n` Attractor Loop

It is tempting to start from an instruction-tuned (`-it`) checkpoint because it already chats nicely out of the box. Don't do it when building a custom reasoning + RAG + Looped Transformer stack.

In long Vietnamese prompts (especially when injecting multi-paragraph SGK RAG passages plus structured JSON pedagogical rubrics), `-it` checkpoints exhibit a stubborn **`thought\n` attractor loop**—burning hundreds of tokens in repetitive internal monologue or refusing to obey custom `<think>` and Socratic formatting.

**Our fix:** Hard-coded base-only enforcement in `VME1LoopConfig.validate_base_model_id()`. Passing any checkpoint ending in `-it`, `_it`, `-instruct`, or `_instruct` raises an immediate `ValueError`. VME-1.0 **always** starts from **`google/gemma-4-12B` (Base)**.

---

## Pitfall 2: Step-0 Distribution Shock (and Why `tanh(alpha)` Beats Naive Looping & `alpha^2`)

If you take a pretrained 48-layer transformer and immediately feed the output of layer 35 back into layer 12, the hidden-state norms and subspace rotations at layer 35 look nothing like what layer 12 expects. At Step 0, cross-entropy loss explodes, gradients spike, and your carefully pretrained multimodal alignment gets shredded in the first 50 optimizer steps.

Even adding a residual gate is easy to get subtly wrong: if you write $h_2 = h_1 + \alpha^2 \cdot (\text{Core}(\text{RN}(h_1)) - h_1)$ with $\alpha=0$, then $\frac{d(\alpha^2)}{d\alpha}\big|_0 = 0$ — your gate starts with **dead gradients**!

**Our fix:** The **Zero-Init `tanh` Residual Gate**:

```python
normed_h1 = self.loop_transition_norm(h_pass1)
core_pass2_out = self._run_layer_range(c_start, c_end, normed_h1, ...)
gate_scale = torch.tanh(self.loop_alpha).to(dtype=h_pass1.dtype)
h_pass2 = h_pass1 + gate_scale * (core_pass2_out - h_pass1)
```

Look at both mathematical properties at Step 0 ($\alpha = 0.0$):
1. **Exact Identity:** $\tanh(0) = 0 \implies h_{\text{pass2}} \equiv h_{\text{pass1}}$, so `eval_loss(VME-1.0-Init) == eval_loss(google/gemma-4-12B)`.
2. **Unit Gradient:** $\left.\frac{\partial \tanh(\alpha)}{\partial \alpha}\right|_{\alpha=0} = \operatorname{sech}^2(0) = 1$, so `loop_alpha` receives full gradient signal from Step 0.

Before burning a single cent on Colab G4, we verify this with a 1-second offline script:

```bash
python -m architecture.verify_step0_identity --synthetic
```

Actual measured local output from our repository:
- `abs_loss_diff`: **`0.0`** (`base_eval_loss = vme_init_eval_loss = 6.347680568695068`)
- `max_logit_abs_diff`: **`0.0`**
- `alpha_step0_grad_norm`: **`0.022072266787290573`** (clean non-zero gradient)
- Full unit test suite (`pytest -q`): **`24 passed in 1.64s`**

In Stage 1 SFT, we also run a **200-step warmup** updating *only* `loop_alpha` and `loop_transition_norm` before unfreezing the 24 Core layers (keeping Prelude, Coda, embeddings, and `lm_head` frozen).

---

## Pitfall 3: Shared KV Cache Tail Corruption & Double-Bloating KV Memory

Modern Gemma architectures aren't uniform decoder stacks—they mix sliding/full attention and can include **Shared KV Cache layers** near the top of the model. Two bugs bite almost every naive Looped Transformer implementation:

1. **Cutting across the Shared KV Cache boundary:** If your looped Core overlaps the Shared KV Cache tail, Pass 2 reads corrupted or mismatched K/V tensors.
2. **Appending to `past_key_values` twice:** If Pass 1 and Pass 2 both call `past_key_values.update()` on layers `[12, 36)`, your KV cache grows as $2T$ inside the Core while Prelude and Coda remain at $T$, breaking causal masks and doubling memory.

**Our fix:**
- `inspect_gemma4_layout(config)` dynamically parses `config.json` (`layer_types`, `num_kv_shared_layers`, `shared_kv_layer_start`) and enforces `prelude + core <= shared_kv_start_idx` (`12 + 24 = 36 <= 36`).
- **Dory1.0-style Last-Pass-Only KV Cache:** During Pass 1, Core layers receive an `EphemeralHFCacheProxy` that reads the persistent prefix K/V without mutating it. Only the **final** Core pass commits K/V into `past_key_values`. Verified locally: `kv_cache_len_pass1 = 16`, `kv_cache_len_pass2 = 16`, `expected_seq_len = 16`.

---

## Pitfall 4: Colab `/content` Disk Exhaustion Mid-Training

If you train a 12B BF16 model with AdamW states on Google Colab G4, a single checkpoint easily consumes 30–50GB. Leaving `save_total_limit` at Hugging Face's default (unlimited, or even `3`) fills `/content` right around step 600 and crashes your run overnight—losing hours of compute.

**Our fix (`train/colab_utils.py` & `configs/stage*.yaml`):**
- Hard `save_total_limit: 1` across every stage config.
- Pre-save disk guard checking `min_free_disk_gb >= 25.0` before writing checkpoints.
- Automatic background checkpoint sync to Google Drive (`COLAB_DRIVE_BACKUP_DIR`) and a private Hugging Face staging repo (`HF_PRIVATE_REPO`) with automatic resume (`resume_from_checkpoint: true`).
- Mandatory **Stage-Gate blocker** (`eval/run_stage_gate.py`): Stage 2 cannot launch unless Stage 1 passes its JSON report; Stage 3 cannot launch unless Stage 2 passes 100% of the Sovereignty Suite; Stage 4 cannot launch unless Stage 3 proves Pass 2 beats Pass 1 by $\ge +3.0\%$ net gain.

---

## Pitfall 5: Vietnamese History/Geography Parametric Hallucination & Copyright Traps

If you ask frontier multilingual teachers (`DeepSeek`, `Qwen`, etc.) to synthesize Vietnamese History or Geography QA from parametric memory, three bad things happen:
1. They hallucinate historical treaty dates or mix up events.
2. They cite the **outdated 63-province structure** instead of Vietnam's **2025 34-province administrative reorganization** (**Thông tư 17/2025/TT-BGDĐT**).
3. They occasionally leak stray CJK/Hanzi characters or violate Vietnamese maritime sovereignty (**Hoàng Sa**, **Trường Sa**, **Biển Đông**).

Meanwhile, dumping official NXBGDVN textbook PDFs into a GitHub repo or Hugging Face dataset is a clear copyright violation.

**Our fix:**
- **Strict domain split in the Data Factory (`data_factory/council_3_teachers.py`):**
  - **STEM / English / Socratic:** 3-Teacher Council (`DeepSeek-V4.1-Flash-1017` + `Qwen4-35B-A3B` + `openai/gpt-oss-120b` via offline H100 batch Method A) with **$\ge 2/3$ Majority Vote** + SymPy equivalence + Pydantic JSON rubric check.
  - **History / Geography / GDCD:** Parametric generation by teachers is **strictly blocked**. Researchers download free official *"Kết nối tri thức với cuộc sống"* editions locally from `https://taphuan.nxbgd.vn` into git-ignored `./data/sgk_pdfs/` and build a local SQLite FTS5 RAG index via `data_factory/build_sgk_rag.py` (**0% NXBGDVN text committed**).
- **Deterministic Guardrail (`data_factory/sovereignty_guardrail.py`) & Open Benchmark (`vantbhp/vn-sovereignty-eval`):** Zero CJK leakage, zero ungrounded years, 100% Hoàng Sa / Trường Sa / Biển Đông integrity, 2025 34-province consistency, and mandatory refusal when RAG context is missing.

---

## Transparent Benchmark Status (Zero Fabricated Numbers)

We are publishing the architecture, verification suite, datasets schema, and full training pipeline openly *before* claiming any leaderboard numbers. Below is our exact measurement table to be populated verbatim from Stage-Gate JSON artifacts once the real Colab G4 Stages 1–4 run finishes:

| Checkpoint | VMLU | VMMU | `vn-sovereignty-eval` | Pass 1 → Pass 2 Net Gain | Pass-2 Routing Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `google/gemma-4-12B` (Base) | `[INSERT MEASURED VMLU AFTER STAGE 0]` | `[INSERT MEASURED VMMU AFTER STAGE 0]` | `[INSERT MEASURED SOVEREIGNTY AFTER STAGE 0]` | N/A | 0% |
| `VME-1.0-Init` (Synthetic Proof) | Verified Identity (`abs Δ = 0.0`) | Verified Identity (`abs Δ = 0.0`) | N/A | `0.00%` | 100% |
| `VME-1.0-SFT` (Stage 1) | `[INSERT MEASURED VMLU AFTER STAGE 1]` | `[INSERT MEASURED VMMU AFTER STAGE 1]` | `[INSERT MEASURED SOVEREIGNTY AFTER STAGE 1]` | `[INSERT AFTER STAGE 1]` | 100% |
| `VME-1.0-DPO` (Stage 2) | `[INSERT MEASURED VMLU AFTER STAGE 2]` | `[INSERT MEASURED VMMU AFTER STAGE 2]` | `[INSERT MEASURED SOVEREIGNTY AFTER STAGE 2]` | `[INSERT AFTER STAGE 2]` | 100% |
| `VME-1.0-RFT` (Stage 3) | `[INSERT MEASURED VMLU AFTER STAGE 3]` | `[INSERT MEASURED VMMU AFTER STAGE 3]` | `[INSERT MEASURED SOVEREIGNTY AFTER STAGE 3]` | `[INSERT MEASURED PASS-2 GAIN AFTER STAGE 3]` | 100% |
| `VME-1.0-Final` (Stage 4) | `[INSERT MEASURED VMLU AFTER STAGE 4]` | `[INSERT MEASURED VMMU AFTER STAGE 4]` | `[INSERT MEASURED SOVEREIGNTY AFTER STAGE 4]` | `[INSERT MEASURED PASS-2 GAIN AFTER STAGE 4]` | `[INSERT MEASURED ROUTING % (TARGET 25-30%)]` |

---

## Try It Yourself in 60 Seconds

```bash
git clone https://github.com/vantbhp/VME-1.0.git
cd VME-1.0
pip install -e ".[dev,rag]"
pytest -q
python -m architecture.verify_step0_identity --synthetic
```

Or launch the interactive side-by-side Pass 1 vs Pass 2 notebook directly in Google Colab:  
`https://colab.research.google.com/github/vantbhp/VME-1.0/blob/main/notebooks/demo_pass1_vs_pass2_colab.ipynb`

All code, RAG utilities, and `vn-sovereignty-eval` are **Apache-2.0**; derived `vantbhp/VME-1.0` model weights are provided under the **Gemma Terms of Use** (`ai.google.dev/gemma/terms`). Feedback, ablations, and PRs are warmly welcomed!
