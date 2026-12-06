"""Generate real Pass-1 vs Pass-2 oracle traces for Stage 4 Adaptive Depth Gate training.

Runs `VME-1.0-RFT` in Pass-1 and Pass-2 modes over `tridm/VMLU` (`train` split for gate
training, `validation` split for threshold calibration) using fast single-forward MCQ
log-probability scoring, emitting JSONL records with:
  - `prompt`: formatted VMLU MCQ prompt
  - `pass1_correct`: bool
  - `pass2_correct`: bool
  - `oracle_needs_pass2`: bool (`not pass1_correct and pass2_correct`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
from eval.run_vmlu_vmmu_stage_eval import _score_mcq_next_token


def _format_vmlu_prompt(row: dict[str, Any]) -> tuple[str, list[str], str]:
    q = str(row["question"]).strip()
    choices = row.get("choices") or []
    letters = ["A", "B", "C", "D", "E"][: len(choices)] or ["A", "B", "C", "D"]
    choice_lines = "\n".join(str(c).strip() for c in choices)
    prompt = (
        "Trả lời câu hỏi trắc nghiệm sau bằng đúng một chữ cái in hoa (A, B, C hoặc D).\n\n"
        f"Câu hỏi: {q}\n{choice_lines}\nĐáp án:"
    )
    gt = str(row.get("answer", "")).strip().upper()[:1]
    return prompt, letters, gt


def generate_split_traces(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    *,
    split: str,
    max_samples: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("tridm/VMLU", split=split)
    total = len(ds)
    step = max(1, total // max_samples) if max_samples > 0 else 1
    indices = list(range(0, total, step))[:max_samples] if max_samples > 0 else list(range(total))

    records: list[dict[str, Any]] = []
    p1_ok = 0
    p2_ok = 0
    fixed = 0
    broken = 0

    for idx in indices:
        row = ds[int(idx)]
        prompt, letters, gt = _format_vmlu_prompt(row)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1536)
        pred1, ms1, _ = _score_mcq_next_token(model, tokenizer, enc, letters, num_loops=1)
        pred2, ms2, _ = _score_mcq_next_token(model, tokenizer, enc, letters, num_loops=2)
        c1 = pred1 == gt
        c2 = pred2 == gt
        p1_ok += int(c1)
        p2_ok += int(c2)
        if not c1 and c2:
            fixed += 1
        elif c1 and not c2:
            broken += 1
        records.append(
            {
                "id": str(row.get("id", f"{split}-{idx}")),
                "split": split,
                "prompt": prompt,
                "ground_truth": gt,
                "pass1_pred": pred1,
                "pass2_pred": pred2,
                "pass1_correct": c1,
                "pass2_correct": c2,
                "oracle_needs_pass2": (not c1 and c2),
                "pass1_latency_ms": round(ms1, 2),
                "pass2_latency_ms": round(ms2, 2),
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    n = max(1, len(records))
    return {
        "split": split,
        "samples": len(records),
        "pass1_accuracy_pct": round(100.0 * p1_ok / n, 2),
        "pass2_accuracy_pct": round(100.0 * p2_ok / n, 2),
        "fixed_by_pass2": fixed,
        "broken_by_pass2": broken,
        "output": str(out_jsonl),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build real Stage 4 Pass-1/Pass-2 oracle traces.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-out", default="data/stage4_gate_oracle.jsonl")
    parser.add_argument("--eval-out", default="data/stage4_gate_eval.jsonl")
    parser.add_argument("--train-samples", type=int, default=303)
    parser.add_argument("--eval-samples", type=int, default=200)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = VME1LoopForConditionalGeneration.from_vme_checkpoint(
        args.model_path, torch_dtype=dtype, device_map="cuda:0" if torch.cuda.is_available() else None
    )
    model.eval()

    tr_sum = generate_split_traces(
        model, tokenizer, split="train", max_samples=args.train_samples, out_jsonl=Path(args.train_out)
    )
    ev_sum = generate_split_traces(
        model, tokenizer, split="validation", max_samples=args.eval_samples, out_jsonl=Path(args.eval_out)
    )
    print(json.dumps({"train": tr_sum, "eval": ev_sum}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
