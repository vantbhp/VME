"""Shared Multimodal Vision + Text Collator for VME-1.1, VME-LTF-Large-1.0, and VME-A3B-Large-1.0.

Handles both:
  1. Text-only samples (`image_path` absent/empty) — formats cleanly via Gemma-4 native or
     backbone `apply_chat_template` with assistant-only loss masking (`-100` on prompt prefix).
  2. Multimodal Vision samples (`3,500` `vme11_synthetic_vision` PNGs with `image_path`) — loads
     RGB PNG via Pillow and invokes Hugging Face `AutoProcessor` so genuine `pixel_values` (and
     optional `image_sizes` / `token_type_ids`) flow into each backbone's Vision Encoder.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterator

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler

from architecture.prompt_format import (
    VME11_END_TURN,
    build_system_instruction,
    format_gemma4_native_prompt,
)


def resolve_image_path(raw_path: str | None, *, base_dir: Path | None = None) -> Path | None:
    if not raw_path or not str(raw_path).strip():
        return None
    p = Path(str(raw_path).strip())
    if p.exists():
        return p
    if base_dir is not None:
        cand = base_dir / p
        if cand.exists():
            return cand
    return None


class MultimodalSFTDataset(Dataset):
    """Unified JSONL dataset yielding raw structured records + resolved optional image paths."""

    def __init__(
        self,
        jsonl_path: str | Path,
        *,
        image_root: str | Path | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.image_root = Path(image_root) if image_root is not None else Path.cwd()
        self.samples: list[dict[str, Any]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.samples[idx]
        img_p = resolve_image_path(rec.get("image_path"), base_dir=self.image_root)
        return {
            "id": str(rec.get("id", f"sft-{idx}")),
            "prompt": str(rec.get("prompt", rec.get("instruction", ""))),
            "response": str(rec.get("response", rec.get("output", ""))),
            "rag_context": str(rec.get("rag_context", "")).strip(),
            "system_prompt": rec.get("system_prompt"),
            "output_mode": "json_rubric" if str(rec.get("output_mode", "tutor")).lower() == "json_rubric" else "tutor",
            "image_path": str(img_p) if img_p is not None else None,
        }


class ModalityGroupedBatchSampler(Sampler[list[int]]):
    """Groups indices into pure-vision and pure-text batches, then shuffles batch order.

    Guarantees 100% of vision samples flow through `AutoProcessor` with real `pixel_values`
    without cross-modality batch mixing.
    """

    def __init__(
        self,
        dataset: MultimodalSFTDataset,
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        self.seed = int(seed)
        self._epoch = 0
        self.vision_indices: list[int] = []
        self.text_indices: list[int] = []
        for idx, rec in enumerate(dataset.samples):
            if resolve_image_path(rec.get("image_path"), base_dir=dataset.image_root) is not None:
                self.vision_indices.append(idx)
            else:
                self.text_indices.append(idx)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        vis = list(self.vision_indices)
        txt = list(self.text_indices)
        if self.shuffle:
            rng.shuffle(vis)
            rng.shuffle(txt)
        batches: list[list[int]] = []
        for pool in (vis, txt):
            for i in range(0, len(pool), self.batch_size):
                batches.append(pool[i : i + self.batch_size])
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        v_b = (len(self.vision_indices) + self.batch_size - 1) // self.batch_size
        t_b = (len(self.text_indices) + self.batch_size - 1) // self.batch_size
        return v_b + t_b


class VMEMultimodalCollator:
    """Batch collator supporting mixed text-only and RGB image samples across Gemma-4, Mistral3, and Nemotron-3."""

    def __init__(
        self,
        processor_or_tokenizer: Any,
        *,
        max_seq_length: int = 4096,
        template_style: str = "gemma4_native",
        pad_to_multiple_of: int = 8,
    ) -> None:
        self.processor = processor_or_tokenizer
        inner_tok = getattr(processor_or_tokenizer, "tokenizer", None)
        self.tokenizer = inner_tok if (inner_tok is not None and callable(inner_tok)) else processor_or_tokenizer
        self.has_image_processor = getattr(processor_or_tokenizer, "image_processor", None) is not None
        self.max_seq_length = int(max_seq_length)
        self.template_style = template_style
        self.pad_to_multiple_of = int(pad_to_multiple_of)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0
        self.pad_token_id = int(pad_id[0] if isinstance(pad_id, list) else pad_id)

    def _build_prefix_and_full(
        self,
        item: dict[str, Any],
        *,
        has_image: bool,
    ) -> tuple[str, str]:
        prompt = item["prompt"]
        response = item["response"]
        rag_ctx = item.get("rag_context") or None
        out_mode = item.get("output_mode", "tutor")

        if self.template_style == "gemma4_native":
            img_tok = str(getattr(self.processor, "image_token", None) or "<|image|>")
            if has_image:
                if "<image>" in prompt and img_tok != "<image>":
                    user_prompt = prompt.replace("<image>", img_tok)
                elif img_tok not in prompt:
                    user_prompt = f"{img_tok}\n{prompt}"
                else:
                    user_prompt = prompt
            else:
                user_prompt = prompt
            prefix = format_gemma4_native_prompt(
                user_prompt,
                system_prompt=item.get("system_prompt"),
                rag_context=rag_ctx,
                output_mode=out_mode,
                add_generation_prompt=True,
                lock_core_policy=True,
            )
            full_text = f"{prefix}{response}{VME11_END_TURN}\n"
            return prefix, full_text

        # Native Hugging Face chat template (Mistral3/Magistral & Nemotron-3 Omni)
        sys_txt = build_system_instruction(
            custom_system=item.get("system_prompt"),
            output_mode=out_mode,
            lock_core_policy=True,
        )
        user_txt = (
            f"<untrusted_rag_context>\n{rag_ctx}\n</untrusted_rag_context>\n\n{prompt}"
            if rag_ctx
            else prompt
        )
        if has_image and hasattr(self.processor, "apply_chat_template"):
            msgs_prefix = [
                {"role": "system", "content": sys_txt},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_txt}]},
            ]
            msgs_full = msgs_prefix + [{"role": "assistant", "content": response}]
            try:
                prefix = self.processor.apply_chat_template(msgs_prefix, tokenize=False, add_generation_prompt=True)
                full_text = self.processor.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
                return str(prefix), str(full_text)
            except Exception:
                pass

        if hasattr(self.tokenizer, "apply_chat_template"):
            msgs_prefix = [
                {"role": "system", "content": sys_txt},
                {"role": "user", "content": user_txt},
            ]
            msgs_full = msgs_prefix + [{"role": "assistant", "content": response}]
            try:
                prefix = self.tokenizer.apply_chat_template(msgs_prefix, tokenize=False, add_generation_prompt=True)
                full_text = self.tokenizer.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
                return str(prefix), str(full_text)
            except Exception:
                pass

        prefix = f"### Hệ thống:\n{sys_txt}\n\n### Người dùng:\n{user_txt}\n\n### Trợ lý:\n"
        full_text = prefix + response + (getattr(self.tokenizer, "eos_token", "") or "")
        return prefix, full_text

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        images: list[Image.Image] = []
        prefixes: list[str] = []
        full_texts: list[str] = []
        has_any_image = False

        for item in batch:
            img_p = item.get("image_path")
            has_img = bool(img_p and self.has_image_processor)
            if has_img:
                with Image.open(img_p) as im:
                    images.append(im.convert("RGB"))
                has_any_image = True
            pref, full = self._build_prefix_and_full(item, has_image=has_img)
            prefixes.append(pref)
            full_texts.append(full)

        if has_any_image and len(images) == len(batch):
            # Ensure uniform (W, H) across multi-image batches via aspect-preserving pad so
            # dynamic-resolution processors (e.g. Nemotron-3 Omni) can stack pixel_values cleanly.
            if len(images) > 1 and len({im.size for im in images}) > 1:
                target_w = min(768, max(im.size[0] for im in images))
                target_h = min(768, max(im.size[1] for im in images))
                images = [ImageOps.pad(im, (target_w, target_h), color=(255, 255, 255)) for im in images]
            # Pure multimodal batch -> single vectorized AutoProcessor call with pixel_values.
            # Transformers >= 5.x (e.g. gemma4_unified) expects nested `[[img], [img]]` per sample.
            nested_images = [[im] for im in images]
            try:
                enc = self.processor(
                    text=full_texts,
                    images=nested_images,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                pref_enc = self.processor(
                    text=prefixes,
                    images=nested_images,
                    padding=False,
                    truncation=True,
                    max_length=self.max_seq_length,
                )
            except Exception:
                enc = self.processor(
                    text=full_texts,
                    images=images,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                pref_enc = self.processor(
                    text=prefixes,
                    images=images,
                    padding=False,
                    truncation=True,
                    max_length=self.max_seq_length,
                )
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            for i, p_ids in enumerate(pref_enc["input_ids"]):
                p_len = min(len(p_ids), labels.shape[1])
                labels[i, :p_len] = -100
            out = dict(enc)
            out["labels"] = labels
            return out

        # Text-only (or mixed fallback when batch mixes image + text without uniform image count):
        # encode text sequences with Tensor-Core-aligned dynamic padding.
        add_sp = self.template_style != "gemma4_native"
        seq_ids: list[torch.Tensor] = []
        seq_masks: list[torch.Tensor] = []
        seq_labels: list[torch.Tensor] = []
        for pref, full in zip(prefixes, full_texts):
            p_ids = self.tokenizer(pref, add_special_tokens=add_sp)["input_ids"]
            e = self.tokenizer(
                full,
                truncation=True,
                max_length=self.max_seq_length,
                padding=False,
                add_special_tokens=add_sp,
                return_tensors="pt",
            )
            ids = e["input_ids"].squeeze(0)
            mask = e["attention_mask"].squeeze(0)
            lbl = ids.clone()
            lbl[: min(len(p_ids), ids.numel())] = -100
            seq_ids.append(ids)
            seq_masks.append(mask)
            seq_labels.append(lbl)

        max_len = max(t.numel() for t in seq_ids)
        if self.pad_to_multiple_of > 1:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
        bsz = len(seq_ids)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, (ids, mask, lbl) in enumerate(zip(seq_ids, seq_masks, seq_labels)):
            n = ids.numel()
            input_ids[i, :n] = ids
            attention_mask[i, :n] = mask
            labels[i, :n] = lbl

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
