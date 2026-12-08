"""Deterministic validator for Antigravity inherit 300-problem Olympiad shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from architecture.prompt_format import strip_trailing_rubric_json
from data_factory.council_3_teachers import answers_equivalent, extract_final_answer
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from scripts.run_council_1500_olympiad import clean_extracted_answer


def validate_shard(shard_in: Path, shard_out: Path) -> dict:
    in_rows = [json.loads(l) for l in shard_in.read_text(encoding="utf-8").splitlines() if l.strip()]
    expected_ids = {r["sample_id"]: r for r in in_rows}
    if not shard_out.exists():
        raise FileNotFoundError(f"Missing output shard: {shard_out}")
    out_rows = [json.loads(l) for l in shard_out.read_text(encoding="utf-8").splitlines() if l.strip()]

    passed = 0
    gt_matched = 0
    cjk_fail = 0
    rubric_fail = 0
    think_fail = 0
    guardrail_fail = 0
    mismatches = []

    seen = set()
    for r in out_rows:
        sid = r.get("sample_id") or r.get("id")
        if sid not in expected_ids or sid in seen:
            continue
        seen.add(sid)
        resp = str(r.get("response") or "").strip()
        prompt = str(r.get("prompt") or expected_ids[sid]["prompt"])
        ref_ans = str(expected_ids[sid].get("reference_answer") or "")

        if detect_cjk_leakage(resp):
            cjk_fail += 1
            continue
        if strip_trailing_rubric_json(resp) != resp:
            rubric_fail += 1
            continue
        if "<think>" not in resp or "</think>" not in resp:
            think_fail += 1
            continue
        g = validate_text(resp, prompt=prompt, subject="toan", require_rag_for_social=False)
        if not g.passed:
            guardrail_fail += 1
            continue

        ext = clean_extracted_answer(extract_final_answer(resp))
        ref_c = clean_extracted_answer(ref_ans) if ref_ans else ""
        matched = bool(ref_c) and bool(ext) and answers_equivalent(ext, ref_c)
        if matched:
            gt_matched += 1
        else:
            mismatches.append({"sample_id": sid, "extracted": ext, "ref": ref_c})
        passed += 1

    missing = sorted(set(expected_ids) - seen)
    return {
        "shard_in": str(shard_in),
        "shard_out": str(shard_out),
        "expected": len(expected_ids),
        "written_unique": len(seen),
        "missing_count": len(missing),
        "missing_ids": missing[:10],
        "passed_all_hygiene": passed,
        "gt_matched": gt_matched,
        "cjk_fail": cjk_fail,
        "rubric_fail": rubric_fail,
        "think_fail": think_fail,
        "guardrail_fail": guardrail_fail,
        "mismatches_preview": mismatches[:10],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-file", required=True)
    ap.add_argument("--out-file", required=True)
    args = ap.parse_args()
    res = validate_shard(Path(args.in_file), Path(args.out_file))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    ok = (
        res["missing_count"] == 0
        and res["cjk_fail"] == 0
        and res["rubric_fail"] == 0
        and res["think_fail"] == 0
        and res["guardrail_fail"] == 0
        and res["passed_all_hygiene"] == res["expected"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
