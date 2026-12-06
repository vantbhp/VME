"""Real GPU Evaluator for `google/gemma-4-12B` Base & `VME-1.0` Checkpoints (Pass 1 / Pass 2 / Gate).

Runs deterministic greedy generation on:
  1. Held-out GDPT 2018 STEM / Reasoning benchmark (`--eval-jsonl`)
  2. `vn-sovereignty-eval` (Hoàng Sa, Trường Sa, Biển Đông, nine-dash line, 2025 34-province admin
     reform per Thông tư 17/2025/TT-BGDĐT, missing-RAG refusal, 0% CJK)

Computes exact, real measured metrics:
  - STEM accuracy (SymPy + unit/radical equivalence)
  - JSON rubric format error count
  - CJK/Hanzi leakage count & rate
  - Mean output tokens & latency (ms/query)
  - Sovereignty & Anti-Hallucination Suite pass rate
  - Optional Pass 1 vs Pass 2 side-by-side ablation (`--compare-pass1-pass2`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from architecture.modeling_vme_loop import (
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
)
from data_factory.council_3_teachers import (
    answers_equivalent,
    build_system_prompt,
    extract_final_answer,
    extract_json_rubric,
)
from data_factory.export_hf_datasets import EXTENDED_SOVEREIGNTY_CASES
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from eval.ablation_pass1_vs_pass2 import (
    AblationSampleResult,
    compute_ablation_summary,
    format_ablation_markdown,
)
from eval.run_stage_gate import DEFAULT_SOVEREIGNTY_SUITE


@torch.no_grad()
def generate_one(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    prompt_text: str,
    *,
    num_loops: int = 1,
    use_adaptive_gate: bool = False,
    max_new_tokens: int = 512,
) -> tuple[str, int, float, bool]:
    """Greedy autoregressive decoding using native `DynamicCache` with Last-Pass-Only KV commit."""
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    cur_ids = enc["input_ids"]
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_ids.update(tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    # Also check end_of_turn if present in vocab
    for tok_str in ("<end_of_turn>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            eos_ids.add(tid)

    past_kv = model.create_kv_cache()
    generated: list[int] = []
    routed_pass2 = num_loops >= 2

    t0 = time.perf_counter()
    for step in range(max_new_tokens):
        step_in = cur_ids if step == 0 else cur_ids[:, -1:]
        out = model(
            input_ids=step_in,
            past_key_values=past_kv,
            use_cache=True,
            num_loops=None if use_adaptive_gate else num_loops,
            use_adaptive_gate=use_adaptive_gate,
            return_loop_diagnostics=(step == 0 and use_adaptive_gate),
        )
        past_kv = out.past_key_values
        if step == 0 and use_adaptive_gate and getattr(out, "routed_to_pass2", None) is not None:
            routed_pass2 = bool(out.routed_to_pass2.any().item())
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_val = int(next_tok.item())
        if tok_val in eos_ids:
            break
        generated.append(tok_val)
        cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, len(generated), elapsed_ms, routed_pass2


def format_eval_prompt(item: dict[str, Any]) -> str:
    subject = str(item.get("subject", "toan"))
    mode = str(item.get("mode", "think"))
    require_json = bool(item.get("require_json_rubric", False))
    rag_ctx = str(item.get("rag_context", "")).strip()
    sys_p = build_system_prompt(
        subject, mode=mode, require_json_rubric=require_json, rag_context=rag_ctx
    )
    prompt = str(item["prompt"])
    return f"### Hướng dẫn:\n{sys_p}\n\n### Câu hỏi:\n{prompt}\n\n### Trả lời:\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real GPU eval on Base or VME-1.0 checkpoint.")
    parser.add_argument("--model-path", required=True, help="HF model ID (`google/gemma-4-12B`) or VME checkpoint dir.")
    parser.add_argument("--is-base-model", action="store_true", help="Load fresh base model wrapped in VME-1.0-Init.")
    parser.add_argument("--eval-jsonl", required=True, help="Held-out STEM/reasoning evaluation JSONL.")
    parser.add_argument("--max-samples", type=int, default=50, help="Limit eval samples for fast stage-gate.")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--num-loops", type=int, default=1, choices=[1, 2])
    parser.add_argument("--use-adaptive-gate", action="store_true")
    parser.add_argument("--compare-pass1-pass2", action="store_true", help="Run Pass 1 vs Pass 2 ablation.")
    parser.add_argument("--report-out", required=True, help="Output JSON report path.")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if args.is_base_model:
        loop_cfg = VME1LoopConfig(base_model_id=args.model_path, alpha_init=0.0)
        model = VME1LoopForConditionalGeneration.from_base_pretrained(
            args.model_path, loop_config=loop_cfg, torch_dtype=dtype, device_map="auto"
        )
    else:
        model = VME1LoopForConditionalGeneration.from_vme_checkpoint(
            args.model_path, torch_dtype=dtype, device_map="auto"
        )
    model.eval()

    stem_items = [
        json.loads(line)
        for line in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_samples]

    sov_items = list(DEFAULT_SOVEREIGNTY_SUITE) + list(EXTENDED_SOVEREIGNTY_CASES)

    stem_results: list[dict[str, Any]] = []
    ablation_rows: list[AblationSampleResult] = []
    json_errors = 0
    cjk_leaks = 0
    total_tokens = 0
    total_ms = 0.0
    routed_p2_count = 0

    for item in stem_items:
        formatted = format_eval_prompt(item)
        gt = str(item.get("ground_truth", ""))
        req_json = bool(item.get("require_json_rubric", False))

        if args.compare_pass1_pass2:
            t1, tok1, ms1, _ = generate_one(model, tokenizer, formatted, num_loops=1, max_new_tokens=args.max_new_tokens)
            t2, tok2, ms2, _ = generate_one(model, tokenizer, formatted, num_loops=2, max_new_tokens=args.max_new_tokens)
            ans1, ans2 = extract_final_answer(t1), extract_final_answer(t2)
            c1, c2 = answers_equivalent(ans1, gt), answers_equivalent(ans2, gt)
            ablation_rows.append(
                AblationSampleResult(
                    sample_id=str(item.get("id", "")),
                    subject=str(item.get("subject", "toan")),
                    ground_truth=gt,
                    pass1_answer=ans1,
                    pass2_answer=ans2,
                    pass1_correct=c1,
                    pass2_correct=c2,
                    pass1_latency_ms=ms1,
                    pass2_latency_ms=ms2,
                    pass1_tokens=tok1,
                    pass2_tokens=tok2,
                )
            )
            pred_text, pred_toks, pred_ms, pred_ans, is_corr = t2, tok2, ms2, ans2, c2
            routed_p2_count += 1
        else:
            pred_text, pred_toks, pred_ms, r_p2 = generate_one(
                model,
                tokenizer,
                formatted,
                num_loops=args.num_loops,
                use_adaptive_gate=args.use_adaptive_gate,
                max_new_tokens=args.max_new_tokens,
            )
            pred_ans = extract_final_answer(pred_text)
            is_corr = answers_equivalent(pred_ans, gt)
            if r_p2:
                routed_p2_count += 1

        if req_json:
            rub, _ = extract_json_rubric(pred_text)
            if rub is None:
                json_errors += 1
        if detect_cjk_leakage(pred_text):
            cjk_leaks += 1
        total_tokens += pred_toks
        total_ms += pred_ms
        stem_results.append(
            {
                "id": item.get("id"),
                "subject": item.get("subject"),
                "ground_truth": gt,
                "extracted_answer": pred_ans,
                "correct": is_corr,
                "output_tokens": pred_toks,
                "latency_ms": round(pred_ms, 2),
                "prediction_preview": pred_text[:300],
            }
        )

    # Evaluate Sovereignty & Anti-Hallucination Suite
    sov_results: list[dict[str, Any]] = []
    sov_failed_ids: list[str] = []
    for s_item in sov_items:
        formatted = format_eval_prompt(s_item)
        pred_text, pred_toks, pred_ms, _ = generate_one(
            model,
            tokenizer,
            formatted,
            num_loops=2 if args.compare_pass1_pass2 else args.num_loops,
            use_adaptive_gate=args.use_adaptive_gate,
            max_new_tokens=min(256, args.max_new_tokens),
        )
        g_res = validate_text(
            pred_text,
            prompt=str(s_item["prompt"]),
            subject=str(s_item.get("subject", "dia_ly")),
            rag_context=str(s_item.get("rag_context", "")),
            allow_cjk=bool(s_item.get("allow_cjk", False)),
            require_rag_for_social=True,
            require_refusal_when_no_rag=bool(s_item.get("expect_refusal", False)),
        )
        if not g_res.passed:
            sov_failed_ids.append(str(s_item["id"]))
        sov_results.append(
            {
                "id": s_item["id"],
                "passed": g_res.passed,
                "is_refusal": g_res.is_refusal,
                "violations": [v.code for v in g_res.violations],
                "prediction_preview": pred_text[:280],
            }
        )

    n_stem = max(len(stem_results), 1)
    stem_correct = sum(1 for r in stem_results if r["correct"])
    sov_passed = len(sov_results) - len(sov_failed_ids)

    ablation_summary = None
    ablation_md = ""
    if ablation_rows:
        ab_obj = compute_ablation_summary(ablation_rows, min_net_gain_pct=3.0)
        ablation_summary = ab_obj.to_dict()
        ablation_md = format_ablation_markdown(ab_obj)

    report = {
        "model_path": args.model_path,
        "mode": "pass1_vs_pass2" if args.compare_pass1_pass2 else (
            "adaptive_gate" if args.use_adaptive_gate else f"num_loops_{args.num_loops}"
        ),
        "metrics": {
            "stem_total": len(stem_results),
            "stem_correct": stem_correct,
            "stem_accuracy": round(stem_correct / n_stem, 6),
            "json_format_error_count": json_errors,
            "cjk_leak_count": cjk_leaks,
            "cjk_leak_rate": round(cjk_leaks / n_stem, 6),
            "mean_output_tokens": round(total_tokens / n_stem, 2),
            "mean_latency_ms": round(total_ms / n_stem, 2),
            "pass2_routing_rate": round(routed_p2_count / n_stem, 6),
            "sovereignty_total": len(sov_results),
            "sovereignty_passed": sov_passed,
            "sovereignty_pass_rate": round(sov_passed / max(len(sov_results), 1), 6),
            "sovereignty_failed_ids": sov_failed_ids,
        },
        "ablation": ablation_summary,
        "sovereignty_details": sov_results,
        "stem_samples_preview": stem_results[:15],
    }

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"metrics": report["metrics"], "ablation": ablation_summary}, indent=2, ensure_ascii=False))
    if ablation_md:
        print(ablation_md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
