# [Release / Open Research] VME-1.0: Retrofitting Gemma 4 12B into a System-1/System-2 Looped Transformer (12-24-12 Adaptive Depth) — Trains on 1× 96GB GPU, Runs 4-bit (~9GB) on RTX 3060/4060

**TL;DR:** We ditched MoE LoRA upcycling and built **VME-1.0 (`vantbhp/VME-1.0`)** — an open-source **12-24-12 Adaptive-Depth Looped Multimodal Transformer** retrofitted from **`google/gemma-4-12B` Base** for Vietnamese K-12 education (GDPT 2018). Trains end-to-end on a **single 96GB GPU** (Colab G4 / RTX PRO 6000) via `SFT -> DPO -> GRPO -> Adaptive Gate`, and targets **4-bit NF4 (~9GB VRAM)** local serving on consumer RTX 3060 / 4060 12GB cards.

- **GitHub (Code — Apache 2.0):** `https://github.com/vantbhp/VME-1.0`
- **Hugging Face Collection:** `https://huggingface.co/collections/vantbhp/vme-1-0`
- **Model Repo (Weights — Gemma ToS):** `https://huggingface.co/vantbhp/VME-1.0`
- **Interactive Colab Demo (Pass 1 vs Pass 2):** `https://colab.research.google.com/github/vantbhp/VME-1.0/blob/main/notebooks/demo_pass1_vs_pass2_colab.ipynb`
- **Technical Report:** `https://github.com/vantbhp/VME-1.0/blob/main/docs/TECHNICAL_REPORT.md`

---

### Why a Looped Transformer instead of MoE + LoRA?

1. **Zero extra FFN parameter bloat:** MoE upcycling blows up VRAM during 6-rollout GRPO on a single 96GB GPU and kills 12GB consumer 4-bit serving. Looping the middle 24 layers (`Prelude 12 -> Core 24 [1 or 2 passes] -> Coda 12`) keeps the exact 12B weight footprint while giving hard STEM/vision queries **72 effective layers** of latent reasoning.
2. **Dynamic Shared-KV-Safe partitioning:** Automatically inspects Gemma 4 `config.json` (`layer_types`, `num_kv_shared_layers`) and guarantees the looped Core `[12, 36)` **never** cuts across Shared KV Cache tail layers `[36, 48)`.
3. **Zero-Init Residual Gate ($\alpha = 0$) with unit Step-0 gradient:**
   `h_pass2 = h_pass1 + tanh(alpha) * (Core(RMSNorm(h_pass1)) - h_pass1)`
   At Step 0, `tanh(0) == 0` gives **exact mathematical identity** (`abs_loss_diff = 0.0`, no distribution shock), while `d(tanh(alpha))/d(alpha)|_0 = 1` gives immediate non-vanishing gradient flow.
4. **Dory1.0-style Last-Pass-Only KV Cache:** Pass 1 uses an ephemeral read-only prefix proxy; only the final Core pass commits to `past_key_values`, so KV memory stays strictly $O(T)$ across loop depth.
5. **Base-only mandate:** Hard-blocks `gemma-4-12B-it` in config validation to avoid the long-prompt `thought\n` attractor loop.
6. **Stage-4 Adaptive Gate:** Freezes 100% of backbone weights and trains a tiny MLP router on Pass-1 hidden states targeting **25–30% Pass-2 activation** on hard queries only.

---

### Honest Current Verification Status (Zero Fake Benchmarks)

We will **not** post fake leaderboard numbers before the real Colab G4 checkpoints finish:
- **Verified locally right now:**
  - `pytest -q`: **24/24 unit & pipeline tests passing** (`1.64s`).
  - `python -m architecture.verify_step0_identity --synthetic`: **`abs_loss_diff = 0.0`**, **`max_logit_abs_diff = 0.0`**, **`alpha_step0_grad_norm = 0.022072`**, **`kv_cache_len_pass1 == kv_cache_len_pass2 == 16`**.
- **Pending real Colab G4 run:** Full 12B Stage 1 (SFT) → Stage 2 (DPO) → Stage 3 (GRPO + McNemar Pass 1 vs Pass 2 ablation) → Stage 4 (Adaptive Gate). Once finished, measured JSON outputs from `eval/run_stage_gate.py` and `eval/ablation_pass1_vs_pass2.py` will populate the tables verbatim.

---

### Local 4-bit (~9GB VRAM) Quickstart for RTX 3060 / 4060 12GB

Once `vantbhp/VME-1.0` Stage-4 weights are published (or right now using `google/gemma-4-12B` to verify Step-0 Pass 1 vs Pass 2 wiring locally):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from architecture.modeling_vme_loop import VME1LoopConfig, VME1LoopForConditionalGeneration

model_id = "vantbhp/VME-1.0"  # Or "google/gemma-4-12B" for Step-0 identity testing

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)

loop_cfg = VME1LoopConfig(
    base_model_id="google/gemma-4-12B",
    prelude_layers=12,
    core_layers=24,
    coda_layers=12,
    adaptive_gate_enabled=True,
    gate_threshold=0.5,
)
model = VME1LoopForConditionalGeneration(base_model, loop_cfg).eval()

prompt = "Giải phương trình x^2 - 5x + 6 = 0 và gợi ý từng bước theo phương pháp Socratic."
inputs = tokenizer(prompt, return_tensors="pt").to(base_model.device)

with torch.no_grad():
    # System 1 (1 pass, 48 effective layers)
    out_p1 = model(**inputs, num_loops=1, use_adaptive_gate=False, return_loop_diagnostics=True)
    # System 2 (2 passes, 72 effective layers, Last-Pass-Only KV cache)
    out_p2 = model(**inputs, num_loops=2, use_adaptive_gate=False, return_loop_diagnostics=True)
    # Adaptive Depth Gate (routes ~25-30% hardest prompts to Pass 2)
    out_auto = model(**inputs, use_adaptive_gate=True, return_loop_diagnostics=True)

print("Pass-1 effective loops:", out_p1.effective_loops)
print("Pass-2 effective loops:", out_p2.effective_loops)
print("Adaptive gate prob:", out_auto.gate_probs.tolist(), "-> routed to Pass 2:", out_auto.routed_to_pass2.tolist())
```

---

### Bonus Open Artifacts in the `vantbhp/vme-1-0` Collection

- **`vantbhp/VME-1.0-STEM-Socratic-VN`:** 3-Teacher Council (`DeepSeek-V4.1-Flash-1017` + `Qwen4-35B-A3B` + `openai/gpt-oss-120b`) 2/3 majority-vote + SymPy-verified Vietnamese STEM & Socratic reasoning dataset.
- **`vantbhp/vn-sovereignty-eval` (Apache 2.0):** Deterministic eval suite checking Vietnamese territorial sovereignty (Hoàng Sa, Trường Sa, Biển Đông), 2025 34-province administrative updates (Thông tư 17/2025/TT-BGDĐT), zero CJK leakage, and missing-RAG abstention.
- **Copyright & privacy clean:** Zero NXBGDVN textbook PDFs/text committed (users build a local SQLite FTS5 RAG index from official free editions at `taphuan.nxbgd.vn` via `data_factory/build_sgk_rag.py`) and zero PII.

**Licensing:** Code, RAG scripts, guardrails & `vn-sovereignty-eval` are **Apache-2.0**; model weights derived from `google/gemma-4-12B` are subject to the **Gemma Terms of Use** (`ai.google.dev/gemma/terms`).

Happy to answer questions on the Zero-Init `tanh` bridge, Gemma-4 Shared KV Cache boundary inspection, or single-GPU GRPO memory budgeting!
