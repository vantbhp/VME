#!/usr/bin/env python3
"""Real PyTorch Multimodal Evaluation (180-PNG STEM Vision + 100-VQA VMMU) for VME-A3B-Large-1.1."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from train.run_3model_pipeline import (
    _enforce_mamba_fp32_state,
    _install_nemotron_omni_text_dispatch,
    _patch_transformers_nemotron_compat,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.a3b_multimodal_eval")


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text)).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _match_stem_answer(pred_raw: str, ground_truth: str) -> bool:
    pred = _norm(_strip_think(pred_raw))
    gt = _norm(ground_truth)
    if not gt:
        return False
    m = re.search(r"đáp án\s*[:\-]\s*([^\n\.]+)", pred)
    ans = _norm(m.group(1)) if m else pred
    if gt == ans or gt in ans:
        return True
    # Numeric equivalence
    gt_nums = re.findall(r"-?\d+(?:[.,]\d+)?", gt)
    ans_nums = re.findall(r"-?\d+(?:[.,]\d+)?", ans)
    if gt_nums and ans_nums and gt_nums[-1].replace(",", ".") == ans_nums[-1].replace(",", "."):
        return True
    return False


def _extract_choice_letter(pred_raw: str) -> str:
    body = _strip_think(pred_raw).upper()
    for pat in (
        r"ĐÁP\s*ÁN\s*[:\-]?\s*\(?([ABCD])\)?",
        r"ANSWER\s*[:\-]?\s*\(?([ABCD])\)?",
        r"\b([ABCD])\b",
    ):
        m = re.search(pat, body)
        if m:
            return m.group(1)
    return ""


def _generate_nemotron_omni_vision(
    model: Any,
    processor: Any,
    tokenizer: Any,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int = 512,
) -> str:
    rgb = image.convert("RGB")
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], images=[rgb], return_tensors="pt")
    for drop_k in ("num_patches", "num_tokens", "imgs_sizes", "token_type_ids"):
        inputs.pop(drop_k, None)
    dev = next(model.parameters()).device
    inputs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    if "pixel_values" in inputs and isinstance(inputs["pixel_values"], torch.Tensor):
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    in_len = inputs["input_ids"].shape[1]
    if out_ids.shape[1] > in_len:
        gen_ids = out_ids[0][in_len:]
    else:
        gen_ids = out_ids[0]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def run_stem_vision(model: Any, processor: Any, tokenizer: Any, eval_jsonl: Path, root_dir: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    t0 = time.perf_counter()
    correct = 0
    cat_total: dict[str, int] = defaultdict(int)
    cat_ok: dict[str, int] = defaultdict(int)
    for idx, row in enumerate(rows, 1):
        img_path = root_dir / row["image_path"]
        img = Image.open(img_path).convert("RGB")
        pred = _generate_nemotron_omni_vision(model, processor, tokenizer, img, row["prompt"], max_new_tokens=384)
        ok = _match_stem_answer(pred, row["ground_truth"])
        cat = str(row.get("category", "unknown"))
        cat_total[cat] += 1
        if ok:
            correct += 1
            cat_ok[cat] += 1
        if idx % 20 == 0 or idx == len(rows):
            logger.info("STEM Vision %d/%d | acc=%.2f%% | elapsed=%.1fs", idx, len(rows), 100.0 * correct / idx, time.perf_counter() - t0)
    by_cat = {
        k: f"{cat_ok[k]}/{cat_total[k]} ({100.0 * cat_ok[k] / max(1, cat_total[k]):.1f}%)"
        for k in sorted(cat_total.keys())
    }
    return {
        "total": len(rows),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        "by_category": by_cat,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def run_vmmu_strided_100(model: Any, processor: Any, tokenizer: Any) -> dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = None
    for ds_id in ("tmnam20/VMMU", "VN-LLM/VMMU", "nguyenthanhdo/VMMU"):
        try:
            ds = load_dataset(ds_id, split="test")
            logger.info("Loaded VMMU from %s (%d rows)", ds_id, len(ds))
            break
        except Exception:
            try:
                ds = load_dataset(ds_id, split="validation")
                logger.info("Loaded VMMU validation from %s (%d rows)", ds_id, len(ds))
                break
            except Exception:
                continue
    if ds is None:
        return {"total": 0, "correct": 0, "accuracy_pct": None, "note": "VMMU dataset unavailable"}

    n_target = min(100, len(ds))
    stride = max(1, len(ds) // n_target)
    indices = [i * stride for i in range(n_target) if i * stride < len(ds)]
    correct = 0
    for rank, ds_idx in enumerate(indices, 1):
        ex = ds[ds_idx]
        img = ex.get("image") or ex.get("image_1")
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            img = Image.open(img).convert("RGB")
        q = str(ex.get("question", "")).strip()
        opts = ex.get("options") or [ex.get(k, "") for k in ("A", "B", "C", "D") if ex.get(k)]
        if isinstance(opts, list) and opts:
            opt_lines = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(opts[:4]))
            prompt = f"{q}\n\n{opt_lines}\n\nChọn 1 đáp án đúng nhất (A, B, C hoặc D). Kết thúc bằng dòng: Đáp án: X"
        else:
            prompt = f"{q}\n\nChọn 1 đáp án đúng nhất (A, B, C hoặc D). Kết thúc bằng dòng: Đáp án: X"
        pred = _generate_nemotron_omni_vision(model, processor, tokenizer, img, prompt, max_new_tokens=512)
        gt = str(ex.get("answer", "")).strip().upper()[:1]
        if _extract_choice_letter(pred) == gt and gt in {"A", "B", "C", "D"}:
            correct += 1
        if rank % 20 == 0 or rank == len(indices):
            logger.info("VMMU %d/%d | acc=%.2f%% | elapsed=%.1fs", rank, len(indices), 100.0 * correct / rank, time.perf_counter() - t0)
    return {
        "total": len(indices),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, len(indices)), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--eval-jsonl", default="eval/vn_stem_vision_eval/eval.jsonl")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    _patch_transformers_nemotron_compat()
    model_dir = Path(args.model_dir)
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="eager",
    )
    _install_nemotron_omni_text_dispatch(model)
    _enforce_mamba_fp32_state(model)
    model.eval()
    if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
        model.language_model.config.use_cache = True

    stem_res = run_stem_vision(model, processor, tokenizer, Path(args.eval_jsonl), Path.cwd())
    vmmu_res = run_vmmu_strided_100(model, processor, tokenizer)

    report = {
        "model": "VME-A3B-Large-1.1",
        "precision": "BF16 (Nemotron-3 Omni PyTorch)",
        "vn_stem_vision": stem_res,
        "vmmu": vmmu_res,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved A3B multimodal report to %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
