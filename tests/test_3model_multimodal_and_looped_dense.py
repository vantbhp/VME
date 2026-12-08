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
