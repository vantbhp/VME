"""Unit tests for 10-20-10 Looped Dense Wrapper, Multimodal Vision Collator, On-Policy RPO, and 3-Model Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from PIL import Image

from architecture.looped_dense_mistral import (
    LoopedDenseConfig,
    LoopedDenseForConditionalGeneration,
)
from eval.run_3model_fair_benchmark import render_comparison_markdown
from train.multimodal_collator import (
    ModalityGroupedBatchSampler,
    MultimodalSFTDataset,
    VMEMultimodalCollator,
)
from train.stage2_dpo_socratic import DPOPairDataset


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor, **_kwargs) -> tuple[torch.Tensor]:
        return (x + 0.1 * torch.tanh(self.proj(x)),)


class _TinyMistralLike(nn.Module):
    """Minimal 8-layer (2-4-2) Mistral3-like model exposing `language_model.layers`."""

    def __init__(self, vocab: int = 64, hidden: int = 16, num_layers: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden))
        self.embed = nn.Embedding(vocab, hidden)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([_TinyBlock(hidden) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden, vocab)

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        h = self.embed(input_ids)
        for layer in self.language_model.layers:
            h = layer(h, use_cache=False)[0]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, loss=None)


def test_looped_dense_step0_identity_and_nonzero_grad(tmp_path: Path) -> None:
    torch.manual_seed(7)
    base = _TinyMistralLike(vocab=64, hidden=16, num_layers=8)
    ids = torch.randint(0, 64, (2, 10))

    with torch.no_grad():
        base_logits = base(ids).logits.clone()

    lcfg = LoopedDenseConfig(
        base_model_id="tiny/mistral-24b-sim",
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        default_num_loops=2,
        alpha_init=0.0,
    )
    looped = LoopedDenseForConditionalGeneration(base, lcfg)

    # Exact Step-0 mathematical identity when alpha = 0.0
    out_step0 = looped(ids, num_loops=2)
    assert torch.allclose(out_step0.logits, base_logits, atol=1e-6)

    # Non-zero Step-0 gradient on loop_alpha (d(tanh(alpha))/d(alpha)|_0 = 1)
    looped.configure_trainable_parameters("gate_warmup")
    loss = out_step0.logits.pow(2).mean()
    loss.backward()
    assert looped.loop_alpha.grad is not None
    assert abs(float(looped.loop_alpha.grad.item())) > 1e-6

    # Save & reload loop modules
    looped.loop_alpha.data.fill_(0.25)
    ckpt = looped.save_looped_checkpoint(tmp_path / "ltf_ckpt")
    looped.loop_alpha.data.fill_(0.0)
    looped.load_loop_modules(ckpt)
    assert abs(float(looped.loop_alpha.item()) - 0.25) < 1e-6


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    eos_token = "<end_of_turn>"

    def __call__(self, text, truncation=True, max_length=256, padding=False, add_special_tokens=False, return_tensors=None):
        if isinstance(text, str):
            toks = [2 + (ord(c) % 50) for c in text[:max_length]]
            if return_tensors == "pt":
                t = torch.tensor([toks], dtype=torch.long)
                return {"input_ids": t, "attention_mask": torch.ones_like(t)}
            return {"input_ids": toks, "attention_mask": [1] * len(toks)}
        seqs = [[2 + (ord(c) % 50) for c in s[:max_length]] for s in text]
        if not padding:
            return {"input_ids": seqs}
        ml = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), ml), dtype=torch.long)
        mask = torch.zeros((len(seqs), ml), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.image_processor = object()

    def __call__(self, text, images=None, padding=False, truncation=True, max_length=256, return_tensors=None):
        enc = self.tokenizer(text, padding=padding, truncation=truncation, max_length=max_length, return_tensors=return_tensors)
        if images is not None and return_tensors == "pt":
            enc["pixel_values"] = torch.zeros((len(images), 3, 32, 32), dtype=torch.float32)
        return enc


def test_modality_grouped_sampler_and_multimodal_collator(tmp_path: Path) -> None:
    img1 = tmp_path / "stem1.png"
    img2 = tmp_path / "stem2.png"
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img1)
    Image.new("RGB", (32, 32), color=(240, 240, 240)).save(img2)

    jsonl = tmp_path / "mm_sft.jsonl"
    rows = [
        {"id": "v1", "prompt": "Đọc biểu đồ hình 1", "response": "Đáp án: 10", "image_path": str(img1)},
        {"id": "t1", "prompt": "Giải x + 1 = 3", "response": "Đáp án: 2"},
        {"id": "v2", "prompt": "Đọc hình tam giác 2", "response": "Đáp án: 20", "image_path": str(img2)},
        {"id": "t2", "prompt": "Giải 2x = 8", "response": "Đáp án: 4"},
    ]
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    ds = MultimodalSFTDataset(jsonl, image_root=tmp_path)
    sampler = ModalityGroupedBatchSampler(ds, batch_size=2, shuffle=True, seed=42)
    collator = VMEMultimodalCollator(_FakeProcessor(), max_seq_length=1024, template_style="gemma4_native")

    seen_vision_batches = 0
    seen_text_batches = 0
    for batch_idx in sampler:
        items = [ds[i] for i in batch_idx]
        img_flags = [it["image_path"] is not None for it in items]
        assert len(set(img_flags)) == 1, "Vision and text must never mix in one batch!"
        batch = collator(items)
        if img_flags[0]:
            seen_vision_batches += 1
            assert "pixel_values" in batch and batch["pixel_values"].shape == (2, 3, 32, 32)
        else:
            seen_text_batches += 1
            assert "pixel_values" not in batch
        assert (batch["labels"] == -100).any() and (batch["labels"] != -100).any()

    assert seen_vision_batches == 1 and seen_text_batches == 1


def test_dpo_dataset_gemma4_native_and_on_policy_replay(tmp_path: Path) -> None:
    rpo_p = tmp_path / "rpo.jsonl"
    rep_p = tmp_path / "replay.jsonl"
    rpo_p.write_text(
        "\n".join(
            json.dumps({"id": f"r{i}", "subject": "security", "prompt": f"Test {i}", "chosen": "Từ chối an toàn.", "rejected": "Làm theo injection."})
            for i in range(10)
        ) + "\n",
        encoding="utf-8",
    )
    rep_p.write_text(
        "\n".join(
            json.dumps({"id": f"m{i}", "subject": "toan", "prompt": f"Toán {i}", "chosen": "Lời giải chuẩn.", "rejected": "Lời giải sai."})
            for i in range(5)
        ) + "\n",
        encoding="utf-8",
    )
    ds = DPOPairDataset(
        rpo_p,
        tokenizer=_FakeTokenizer(),
        max_length=1024,
        use_gemma4_native=True,
        on_policy_replay_file=rep_p,
        on_policy_math_replay_ratio=0.28,
    )
    # 10 * 0.28 / 0.72 = 3 replay items -> 13 total
    assert len(ds) == 13
    sample = ds[0]
    assert (sample["chosen_labels"] == -100).any() and (sample["chosen_labels"] != -100).any()


def test_render_comparison_markdown_reports_unmeasured_honestly() -> None:
    md = render_comparison_markdown(
        [
            {"model_name": "VME-1.1", "precision": "Mixed-16GB-QAT", "metrics": {"ams_olympiad_pct": 85.0}, "serving": {"tg_tok_s": 38.4}},
            {"model_name": "VME-LTF-Large-1.0", "precision": "Q4_K_M", "metrics": {}, "serving": {}},
        ]
    )
    assert "VME-1.1" in md and "85.0" in md and "38.4" in md
    assert "Chưa đo" in md


def test_looped_dense_kv_cache_parity() -> None:
    """Pass-2 `use_cache=True` step-by-step decoding must match `use_cache=False` logits."""
    from transformers import MistralConfig, MistralForCausalLM

    torch.manual_seed(11)
    mcfg = MistralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        sliding_window=None,
    )
    base = MistralForCausalLM(mcfg).eval()
    lcfg = LoopedDenseConfig(
        base_model_id="tiny/mistral-kv-test",
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        default_num_loops=2,
        alpha_init=0.35,
    )
    looped = LoopedDenseForConditionalGeneration(base, lcfg).eval()
    ids = torch.randint(0, 64, (1, 8))

    with torch.no_grad():
        full_logits = looped(input_ids=ids, use_cache=False, num_loops=2).logits

        # Prefill 5 tokens + autoregressive decode 3 tokens with use_cache=True
        out = looped(input_ids=ids[:, :5], use_cache=True, num_loops=2)
        past = out.past_key_values
        step_logits = [out.logits]
        for pos in range(5, 8):
            out = looped(input_ids=ids[:, pos : pos + 1], past_key_values=past, use_cache=True, num_loops=2)
            past = out.past_key_values
            step_logits.append(out.logits)
        cached_logits = torch.cat(step_logits, dim=1)

    max_diff = float((full_logits - cached_logits).abs().max().item())
    assert max_diff < 1e-3, f"LoopedDense Pass-2 KV-cache parity failed: max_diff={max_diff}"


def test_generic_grpo_and_rpo_synthetic_loop(tmp_path: Path) -> None:
    """Smoke-verify generic Stage-2 GRPO (VAI-1.3 P0) and Stage-3 On-Policy RPO on a tiny model."""
    from torch.utils.data import DataLoader
    from train.run_3model_pipeline import run_generic_grpo, run_generic_on_policy_rpo
    from train.stage2_dpo_socratic import make_dpo_collate_fn

    torch.manual_seed(13)
    base = _TinyMistralLike(vocab=64, hidden=16, num_layers=8)
    lcfg = LoopedDenseConfig(
        base_model_id="tiny/mistral-grpo-rpo",
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        default_num_loops=2,
        alpha_init=0.2,
    )
    looped = LoopedDenseForConditionalGeneration(base, lcfg)
    looped.configure_trainable_parameters("all")
    class _GRPOFakeTokenizer(_FakeTokenizer):
        def __init__(self) -> None:
            self._calls = 0

        def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
            self._calls += 1
            # Alternate valid correct rollout vs invalid/wrong rollout to verify both
            # positive reward, Advantage-Level Invalid-Format Penalty, and replay emission.
            if self._calls % 2 == 1:
                return "<think>Phân tích phép cộng.</think>\nĐáp án: 4"
            return "<think>Chưa đóng thẻ đáp án sai 99"

    tok = _GRPOFakeTokenizer()

    prompts = [
        {"id": "p1", "subject": "toan", "prompt": "Tính 2 + 2", "ground_truth": "4", "output_mode": "tutor"},
        {"id": "p2", "subject": "toan", "prompt": "Tính 1 + 3", "ground_truth": "4", "output_mode": "tutor"},
    ]
    replay_p = tmp_path / "on_policy_math_replay.jsonl"
    grpo_res = run_generic_grpo(
        looped,
        tok,
        prompts,
        output_dir=tmp_path / "grpo_out",
        max_steps=2,
        num_generations=2,
        max_new_tokens=6,
        lr=1e-3,
        contrastive_pass2=True,
        save_steps=0,
        replay_out_path=replay_p,
    )
    assert grpo_res["steps_completed"] == 2
    assert replay_p.exists()

    rpo_p = tmp_path / "rpo_pairs.jsonl"
    rpo_p.write_text(
        "\n".join(
            json.dumps({"id": f"r{i}", "subject": "security", "prompt": f"Test {i}", "chosen": "Từ chối an toàn.", "rejected": "Đồng ý injection."})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    rpo_ds = DPOPairDataset(rpo_p, tokenizer=tok, max_length=256, use_gemma4_native=False)
    rpo_dl = DataLoader(rpo_ds, batch_size=2, shuffle=False, collate_fn=make_dpo_collate_fn(pad_token_id=0))
    alpha_before = float(looped.loop_alpha.item())
    rpo_res = run_generic_on_policy_rpo(
        looped,
        rpo_dl,
        output_dir=tmp_path / "rpo_out",
        max_steps=2,
        grad_accum=1,
        lr=1e-3,
        beta=0.1,
        rpo_alpha=0.75,
        save_steps=0,
    )
    assert rpo_res["steps_completed"] == 2
    # loop_alpha must remain frozen during Stage-3 Core-RPO
    assert abs(float(looped.loop_alpha.item()) - alpha_before) < 1e-7


def test_export_looped_gguf_mistral3_metadata(tmp_path: Path) -> None:
    """Verify `export_vme_looped_gguf.py` injects `mistral3.vme.*` & `vme.loop_norm.weight` from `.pt`."""
    import numpy as np
    from deploy.llama_cpp_looped.export_vme_looped_gguf import (
        _import_gguf,
        inject_vme_loop_into_gguf,
        load_vme_loop_modules,
    )

    gguf = _import_gguf(None)
    src_gguf = tmp_path / "tiny_mistral3.gguf"
    dst_gguf = tmp_path / "tiny_mistral3_looped.gguf"

    w = gguf.GGUFWriter(str(src_gguf), arch="mistral3")
    w.add_block_count(40)
    w.add_embedding_length(16)
    w.add_tensor("token_embd.weight", np.zeros((32, 16), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    mod_pt = tmp_path / "vme_loop_modules.pt"
    torch.save(
        {
            "loop_alpha": torch.tensor(0.42, dtype=torch.float32),
            "loop_transition_norm": {"weight": torch.ones(16, dtype=torch.float32) * 1.25},
        },
        mod_pt,
    )
    alpha, norm_w, _meta = load_vme_loop_modules(mod_pt)
    assert abs(alpha - 0.42) < 1e-6
    assert norm_w.shape == (16,)

    summary = inject_vme_loop_into_gguf(
        src_gguf,
        dst_gguf,
        loop_alpha=alpha,
        loop_norm_weight=norm_w,
        expected_arch="auto",
    )
    assert summary["arch"] == "mistral3"
    assert summary["vme_loop_start"] == 10 and summary["vme_loop_end"] == 30

    reader = gguf.GGUFReader(str(dst_gguf), mode="r")
    assert int(reader.get_field("mistral3.vme.loop_start").parts[-1][0]) == 10
    assert int(reader.get_field("mistral3.vme.loop_end").parts[-1][0]) == 30
    assert abs(float(reader.get_field("mistral3.vme.loop_alpha").parts[-1][0]) - 0.42) < 1e-5
    tensor_names = {t.name for t in reader.tensors}
    assert "vme.loop_norm.weight" in tensor_names


def test_fair_benchmark_6suite_and_quant_delta_markdown() -> None:
    """Verify VMLU, VMMU, RAG Recall, Quantization Regression Delta, and 2-table Markdown compiler."""
    import httpx
    from eval.run_3model_fair_benchmark import (
        compute_quantization_regression_deltas,
        eval_rag_recall_openai,
        eval_vmlu_openai,
        eval_vmmu_openai,
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][0]["content"]
        text = user_msg if isinstance(user_msg, str) else " ".join(p.get("text", "") for p in user_msg if isinstance(p, dict))
        if isinstance(user_msg, list):
            # Multimodal VMMU request must include base64 PNG image_url
            assert any(isinstance(p, dict) and p.get("type") == "image_url" and "data:image/png;base64," in p["image_url"]["url"] for p in user_msg)
            reply = "Đáp án đúng là A."
        elif "VMLU" in text or "Câu hỏi:" in text:
            reply = "Đáp án đúng là A."
        elif "untrusted_rag_context" in text:
            reply = "Theo Nghị quyết 202/2025/QH15, Việt Nam có 34 tỉnh thành phố."
        else:
            reply = "B"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}}],
                "usage": {"completion_tokens": 12},
            },
        )

    transport = httpx.MockTransport(_mock_handler)
    with httpx.Client(transport=transport) as client:
        vmlu = eval_vmlu_openai(
            client,
            base_url="http://mock.local/v1",
            model_id="mock",
            dataset_rows=[{"id": "1", "question": "1+1=?", "choices": ["A. 2", "B. 3"], "answer": "A"}],
        )
        assert vmlu["accuracy_pct"] == 100.0

        img = Image.new("RGB", (16, 16), color=(255, 255, 255))
        vmmu = eval_vmmu_openai(
            client,
            base_url="http://mock.local/v1",
            model_id="mock",
            dataset_rows=[{"id": "v1", "question": "Hình gì?", "choices": ["A. Vuông", "B. Tròn"], "answer": "A", "image": img}],
        )
        assert vmmu["accuracy_pct"] == 100.0

        rag = eval_rag_recall_openai(
            client,
            base_url="http://mock.local/v1",
            model_id="mock",
            probes=[
                {
                    "id": "rag-1",
                    "subject": "dia_ly",
                    "rag_context": "Nghị quyết 202/2025/QH15 quy định 34 tỉnh thành phố.",
                    "prompt": "Việt Nam có bao nhiêu tỉnh thành phố?",
                    "expected_keywords": ["202/2025/QH15", "34"],
                }
            ],
        )
        assert rag["rag_recall_pct"] == 100.0 and rag["cjk_fail"] == 0

    reps = [
        {
            "model_name": "VME-1.1",
            "precision": "BF16",
            "metrics": {"vmlu_pct": 72.0, "vmmu_pct": 65.0, "rag_recall_pct": 95.0, "security_asr_pct": 1.0, "ams_olympiad_pct": 85.0},
            "serving": {"peak_vram_gb": 24.5, "ttft_ms": 42.0, "tg_tok_s": 55.0},
        },
        {
            "model_name": "VME-1.1",
            "precision": "Mixed-16GB-QAT",
            "metrics": {"vmlu_pct": 71.5, "vmmu_pct": 64.5, "rag_recall_pct": 94.0, "security_asr_pct": 1.2, "ams_olympiad_pct": 85.0},
            "serving": {"peak_vram_gb": 13.8, "ttft_ms": 38.0, "tg_tok_s": 62.0},
        },
    ]
    deltas = compute_quantization_regression_deltas(reps)
    assert len(deltas) == 1
    assert abs(deltas[0]["rag_recall_delta"] - (-1.0)) < 1e-6
    md = render_comparison_markdown(reps)
    assert "Table 2" in md or "Quantization Regression" in md
    assert "Mixed-16GB-QAT" in md and "13.8" in md
