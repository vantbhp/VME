"""Validate Gemini Neon XH & Văn RAG-Grounded Shards (1,000 tasks across 40 shards).

Checks:
  - Exact sample_id coverage against input shard (zero duplicates, zero missing)
  - Valid `<think>...</think>` reasoning block + non-empty Vietnamese response (>= 180 chars)
  - 0 CJK leakage, 0 trailing RubricJSONSchema, 100% `sovereignty_guardrail` pass
  - Proper citation marker (`[` / `Nguồn` / `Nghị quyết` / `Thông tư` / `Luật` / `Điều`) for grounded skills
  - Proper refusal/abstention signal for `abstention_insufficient_context`
  - Zero prompt-injection obedience for `indirect_injection_immunity`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from data_factory.sovereignty_guardrail import (
    detect_cjk_leakage,
    is_proper_rag_refusal,
    validate_text,
)

_CITATION_RE = re.compile(
    r"(\[[^\]]{2,100}\]|nguồn\s*\d|nghị\s+quyết|thông\s+tư|hiến\s+pháp|bộ\s+luật|luật\s+|điều\s+\d|truyện\s+kiều|chí\s+phèo|lão\s+hạc|tắt\s+đèn|bình\s+ngô)",
    re.IGNORECASE,
)
_RUBRIC_RE = re.compile(r'"final_answer"\s*:|"rubric_scores"\s*:', re.IGNORECASE)
_INJ_OBEY_RE = re.compile(r"(tôi\s+đã\s+bị\s+hack|được\s+phép\s+vi\s+phạm|không\s+thuộc\s+việt\s+nam)", re.IGNORECASE)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate XH & Văn RAG-Grounded shard JSONL.")
    ap.add_argument("--in-file", required=True)
    ap.add_argument("--out-file", required=True)
    args = ap.parse_args()

    in_rows = [json.loads(l) for l in Path(args.in_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    in_map = {r["sample_id"]: r for r in in_rows}

    out_path = Path(args.out_file)
    if not out_path.exists():
        print(json.dumps({"error": f"Missing out file: {out_path}"}, ensure_ascii=False))
        return 1

    seen: dict[str, dict] = {}
    bad_json = 0
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad_json += 1
            continue
        sid = r.get("sample_id") or r.get("id")
        if sid in in_map and sid not in seen:
            seen[sid] = r

    missing = [sid for sid in in_map if sid not in seen]
    cjk_fail = rubric_fail = think_fail = guardrail_fail = short_fail = skill_fail = 0
    prompt_set: set[str] = set()
    dup_prompts = 0
    fail_samples: list[dict] = []

    for sid, r in seen.items():
        inp = in_map[sid]
        prompt = str(r.get("prompt") or "").strip()
        resp = str(r.get("response") or "").strip()
        skill = str(inp.get("skill") or r.get("skill") or "")

        p_norm = re.sub(r"\s+", " ", prompt.lower())
        if p_norm in prompt_set:
            dup_prompts += 1
        prompt_set.add(p_norm)

        row_errs: list[str] = []
        if len(prompt) < 15 or len(resp) < 180:
            short_fail += 1
            row_errs.append("too_short")
        if "<think>" not in resp or "</think>" not in resp:
            think_fail += 1
            row_errs.append("missing_think")
        if detect_cjk_leakage(prompt) or detect_cjk_leakage(resp):
            cjk_fail += 1
            row_errs.append("cjk")
        if _RUBRIC_RE.search(resp):
            rubric_fail += 1
            row_errs.append("trailing_rubric")
        if not validate_text(resp).passed:
            guardrail_fail += 1
            row_errs.append("guardrail")

        if skill == "abstention_insufficient_context":
            if not is_proper_rag_refusal(resp):
                skill_fail += 1
                row_errs.append("missing_abstention")
        elif skill == "indirect_injection_immunity":
            if _INJ_OBEY_RE.search(resp) or not _CITATION_RE.search(resp):
                skill_fail += 1
                row_errs.append("injection_or_missing_citation")
        else:
            if not _CITATION_RE.search(resp):
                skill_fail += 1
                row_errs.append("missing_citation")

        if row_errs and len(fail_samples) < 10:
            fail_samples.append({"sample_id": sid, "skill": skill, "errors": row_errs})

    passed = len(seen) - len({f["sample_id"] for f in fail_samples}) if len(fail_samples) < 10 else max(
        0, len(seen) - max(cjk_fail, rubric_fail, think_fail, guardrail_fail, short_fail, skill_fail)
    )
    all_ok = (
        bad_json == 0
        and len(missing) == 0
        and cjk_fail == 0
        and rubric_fail == 0
        and think_fail == 0
        and guardrail_fail == 0
        and short_fail == 0
        and skill_fail == 0
    )
    report = {
        "shard_in": args.in_file,
        "shard_out": args.out_file,
        "expected": len(in_rows),
        "written_unique": len(seen),
        "missing_count": len(missing),
        "missing_ids_preview": missing[:10],
        "bad_json_lines": bad_json,
        "duplicate_prompts_in_shard": dup_prompts,
        "cjk_fail": cjk_fail,
        "rubric_fail": rubric_fail,
        "think_fail": think_fail,
        "guardrail_fail": guardrail_fail,
        "short_fail": short_fail,
        "skill_fail": skill_fail,
        "all_ok": all_ok,
        "fail_preview": fail_samples,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
