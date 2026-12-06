"""Pass 1 (System 1) vs Pass 2 (System 2) Ablation Evaluator for VME-1.0.

Quantifies the exact reasoning gain of looping the 24-layer Core twice vs once:
  - Contingency table: Both Correct, Both Wrong, Fixed by Pass 2 (P1 wrong -> P2 right),
    Broken by Pass 2 (P1 right -> P2 wrong).
  - Net Gain (%) = Pass 2 Accuracy (%) - Pass 1 Accuracy (%).
  - Exact two-sided McNemar's test p-value (`scipy.stats.binomtest`).
  - Latency & token overhead per query.
  - Stage-Gate 3 check: Pass 2 must deliver >= +3.0% net accuracy gain over Pass 1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from scipy.stats import binomtest

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
from data_factory.council_3_teachers import answers_equivalent, extract_final_answer


@dataclass
class AblationSampleResult:
    sample_id: str
    subject: str
    ground_truth: str
    pass1_answer: str
    pass2_answer: str
    pass1_correct: bool
    pass2_correct: bool
    pass1_latency_ms: float
    pass2_latency_ms: float
    pass1_tokens: int
    pass2_tokens: int


@dataclass
class AblationSummary:
    total_samples: int
    pass1_correct_count: int
    pass2_correct_count: int
    both_correct: int
    both_wrong: int
    fixed_by_pass2: int
    broken_by_pass2: int
    pass1_accuracy_pct: float
    pass2_accuracy_pct: float
    net_gain_pct: float
    error_correction_rate_pct: float
    mcnemar_p_value: float
    mean_pass1_latency_ms: float
    mean_pass2_latency_ms: float
    latency_overhead_ratio: float
    passes_stage3_threshold: bool
    threshold_net_gain_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ablation_summary(
    records: list[AblationSampleResult],
    *,
    min_net_gain_pct: float = 3.0,
) -> AblationSummary:
    """Compute Pass 1 vs Pass 2 contingency metrics and McNemar's exact p-value."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot compute Pass 1 vs Pass 2 ablation on empty record list.")

    both_correct = sum(1 for r in records if r.pass1_correct and r.pass2_correct)
    both_wrong = sum(1 for r in records if not r.pass1_correct and not r.pass2_correct)
    fixed_by_pass2 = sum(1 for r in records if (not r.pass1_correct) and r.pass2_correct)
    broken_by_pass2 = sum(1 for r in records if r.pass1_correct and (not r.pass2_correct))

    p1_correct = both_correct + broken_by_pass2
    p2_correct = both_correct + fixed_by_pass2

    p1_acc = 100.0 * p1_correct / n
    p2_acc = 100.0 * p2_correct / n
    net_gain = p2_acc - p1_acc

    p1_errors = n - p1_correct
    err_corr_rate = (100.0 * fixed_by_pass2 / p1_errors) if p1_errors > 0 else 0.0

    discordant = fixed_by_pass2 + broken_by_pass2
    if discordant > 0:
        p_val = float(binomtest(fixed_by_pass2, n=discordant, p=0.5, alternative="two-sided").pvalue)
    else:
        p_val = 1.0

    mean_lat1 = sum(r.pass1_latency_ms for r in records) / n
    mean_lat2 = sum(r.pass2_latency_ms for r in records) / n
    lat_ratio = (mean_lat2 / mean_lat1) if mean_lat1 > 0 else 1.0

    return AblationSummary(
        total_samples=n,
        pass1_correct_count=p1_correct,
        pass2_correct_count=p2_correct,
        both_correct=both_correct,
        both_wrong=both_wrong,
        fixed_by_pass2=fixed_by_pass2,
        broken_by_pass2=broken_by_pass2,
        pass1_accuracy_pct=round(p1_acc, 4),
        pass2_accuracy_pct=round(p2_acc, 4),
        net_gain_pct=round(net_gain, 4),
        error_correction_rate_pct=round(err_corr_rate, 4),
        mcnemar_p_value=round(p_val, 6),
        mean_pass1_latency_ms=round(mean_lat1, 2),
        mean_pass2_latency_ms=round(mean_lat2, 2),
        latency_overhead_ratio=round(lat_ratio, 4),
        passes_stage3_threshold=net_gain >= min_net_gain_pct,
        threshold_net_gain_pct=min_net_gain_pct,
    )


def format_ablation_markdown(summary: AblationSummary) -> str:
    """Render a clean research-ready Markdown ablation table."""
    status = "PASS" if summary.passes_stage3_threshold else "FAIL"
    return "\n".join(
        [
            "## VME-1.0 Pass 1 (System 1) vs Pass 2 (System 2) Ablation",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Total Evaluated Samples | {summary.total_samples} |",
            f"| Pass 1 Accuracy (12-24-12 × 1) | {summary.pass1_accuracy_pct:.2f}% ({summary.pass1_correct_count}/{summary.total_samples}) |",
            f"| Pass 2 Accuracy (12-24-12 × 2) | {summary.pass2_accuracy_pct:.2f}% ({summary.pass2_correct_count}/{summary.total_samples}) |",
            f"| **Net Accuracy Gain (Pass 2 - Pass 1)** | **{summary.net_gain_pct:+.2f}%** |",
            f"| Fixed by Pass 2 (P1 Wrong → P2 Right) | {summary.fixed_by_pass2} |",
            f"| Broken by Pass 2 (P1 Right → P2 Wrong) | {summary.broken_by_pass2} |",
            f"| Error Correction Rate on Pass-1 Mistakes | {summary.error_correction_rate_pct:.2f}% |",
            f"| McNemar Exact Two-Sided p-value | {summary.mcnemar_p_value:.6f} |",
            f"| Mean Latency (Pass 1 / Pass 2) | {summary.mean_pass1_latency_ms:.1f} ms / {summary.mean_pass2_latency_ms:.1f} ms ({summary.latency_overhead_ratio:.2f}×) |",
            f"| Stage-Gate 3 Criterion (≥ +{summary.threshold_net_gain_pct:.1f}%) | **{status}** |",
            "",
        ]
    )


@torch.no_grad()
def _greedy_generate(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    prompt: str,
    *,
    num_loops: int,
    max_new_tokens: int = 512,
) -> tuple[str, int, float]:
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
    cur_ids = enc["input_ids"]
    eos_id = tokenizer.eos_token_id
    past_kv = None
    generated: list[int] = []

    t0 = time.perf_counter()
    for step in range(max_new_tokens):
        step_in = cur_ids if step == 0 else cur_ids[:, -1:]
        out = model(
            input_ids=step_in,
            past_key_values=past_kv,
            use_cache=True,
            num_loops=num_loops,
        )
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_val = int(next_tok.item())
        generated.append(tok_val)
        cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
        if eos_id is not None and tok_val == eos_id:
            break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return text, len(generated), elapsed_ms


def run_ablation_on_model(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    benchmark_items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 512,
    min_net_gain_pct: float = 3.0,
) -> tuple[AblationSummary, list[AblationSampleResult]]:
    model.eval()
    results: list[AblationSampleResult] = []
    for idx, item in enumerate(benchmark_items, start=1):
        prompt = str(item["prompt"])
        gt = str(item["ground_truth"])
        sid = str(item.get("id", f"ablation-{idx}"))
        subj = str(item.get("subject", "toan"))

        p1_txt, p1_toks, p1_ms = _greedy_generate(
            model, tokenizer, prompt, num_loops=1, max_new_tokens=max_new_tokens
        )
        p2_txt, p2_toks, p2_ms = _greedy_generate(
            model, tokenizer, prompt, num_loops=2, max_new_tokens=max_new_tokens
        )

        p1_ans = extract_final_answer(p1_txt)
        p2_ans = extract_final_answer(p2_txt)
        results.append(
            AblationSampleResult(
                sample_id=sid,
                subject=subj,
                ground_truth=gt,
                pass1_answer=p1_ans,
                pass2_answer=p2_ans,
                pass1_correct=answers_equivalent(p1_ans, gt),
                pass2_correct=answers_equivalent(p2_ans, gt),
                pass1_latency_ms=p1_ms,
                pass2_latency_ms=p2_ms,
                pass1_tokens=p1_toks,
                pass2_tokens=p2_toks,
            )
        )

    summary = compute_ablation_summary(results, min_net_gain_pct=min_net_gain_pct)
    return summary, results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pass 1 vs Pass 2 Ablation on VME-1.0 checkpoint.")
    parser.add_argument("--model-path", required=True, help="Path to VME-1.0 checkpoint directory.")
    parser.add_argument("--eval-jsonl", required=True, help="JSONL file with `prompt` and `ground_truth`.")
    parser.add_argument("--out-json", required=True, help="Output JSON report path.")
    parser.add_argument("--out-md", default="", help="Optional Markdown summary table path.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--min-net-gain-pct", type=float, default=3.0)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = VME1LoopForConditionalGeneration.from_vme_checkpoint(
        args.model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    items = [json.loads(line) for line in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    summary, per_sample = run_ablation_on_model(
        model,
        tokenizer,
        items,
        max_new_tokens=args.max_new_tokens,
        min_net_gain_pct=args.min_net_gain_pct,
    )

    out_payload = {
        "summary": summary.to_dict(),
        "samples": [asdict(s) for s in per_sample],
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = format_ablation_markdown(summary)
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")

    return 0 if summary.passes_stage3_threshold else 1


if __name__ == "__main__":
    sys.exit(main())
