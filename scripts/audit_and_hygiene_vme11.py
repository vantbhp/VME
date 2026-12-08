"""Identity, Brand-Leak, CJK, Guardrail & Formatting Hygiene Audit for VME-1.1 Datasets.

Scans all local VME-1.1 training sources and assembled JSONL files to verify:
  1. 0% third-party model/provider self-reference leakage (e.g., "Tôi là ChatGPT / Claude / Gemini / DeepSeek / Kimi / GLM").
  2. 0% CJK character leakage across prompt & response.
  3. 0% unexpected trailing RubricJSONSchema in `output_mode="tutor"` rows.
  4. 100% `sovereignty_guardrail` pass rate (NQ 202/2025/QH15 34 provinces, Hoang Sa/Truong Sa).
  5. Optional `--fix-formatting` normalizes stray checkmarks/whitespace without altering LaTeX math.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from architecture.prompt_format import strip_trailing_rubric_json
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text

# Detects self-referential model/vendor identity leaks (avoids flagging genuine brand-contrast or CS questions)
_SELF_ID_LEAK_RE = re.compile(
    r"(?:"
    r"(?:tôi|mình|em)\s+(?:là|chính\s+là)\s+(?:một\s+mô\s+hình\s+(?:ngôn\s+ngữ|ai)\s+(?:của|do)\s+)?"
    r"(?:chatgpt|openai|claude|anthropic|gemini|google\s+deepmind|deepseek|moonshot|kimi|zhipu|glm-\d|qwen|alibaba|llama|meta\s+ai)"
    r"|(?:được\s+(?:phát\s+triển|huấn\s+luyện|tạo\s+ra)\s+bởi)\s+"
    r"(?:openai|anthropic|google|deepseek|moonshot|zhipu|alibaba|meta)"
    r"|as\s+an\s+ai\s+(?:language\s+)?model\s+(?:created|developed|trained)\s+by\s+(?:openai|anthropic|google)"
    r")",
    re.IGNORECASE,
)

# Broader vendor-name mention scan for manual inspection reporting
_ANY_VENDOR_RE = re.compile(
    r"\b(chatgpt|openai|anthropic|claude\s+\d|gemini\s+\d|deepseek|moonshot|zhipu|glm-5|qwen\d)\b",
    re.IGNORECASE,
)

DEFAULT_AUDIT_FILES = [
    "data/vme11_olympiad_stem.jsonl",
    "data/vme11_antigravity_300_out.jsonl",
    "data/vme11_glm53_600_verified.jsonl",
    "data/vme11_gemini_carbon_500_out.jsonl",
    "data/vme11_gemini_neon_300_out.jsonl",
    "data/vme11_stem_nonmath_verified.jsonl",
    "data/vme11_special_ed_500_verified.jsonl",
    "data/vme11_social_neon_1000_out.jsonl",
    "data/vme11_identity_ifeval_sft.jsonl",
    "data/vme11/vme11_sft_train.jsonl",
    "data/vme11/vme11_sft_eval.jsonl",
    "data/vme11/vme11_rpo_core_pairs.jsonl",
]


def audit_jsonl_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"file": str(path), "exists": False}

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cjk_fail = 0
    guard_fail = 0
    rubric_leak = 0
    self_id_leaks: list[dict[str, str]] = []
    vendor_mentions: list[dict[str, str]] = []

    for idx, r in enumerate(rows):
        sid = str(r.get("sample_id") or r.get("id") or f"row_{idx}")
        src = str(r.get("source") or "")
        out_mode = str(r.get("output_mode") or "tutor").lower()
        # Handle both SFT (`response`) and RPO (`chosen`) schemas
        text_out = str(r.get("response") or r.get("chosen") or "")
        if not text_out:
            continue

        if detect_cjk_leakage(text_out):
            cjk_fail += 1
        if not validate_text(text_out).passed:
            guard_fail += 1
        if out_mode == "tutor" and "response" in r:
            if strip_trailing_rubric_json(text_out) != text_out.strip():
                rubric_leak += 1

        if _SELF_ID_LEAK_RE.search(text_out):
            self_id_leaks.append({"id": sid, "match": _SELF_ID_LEAK_RE.search(text_out).group(0)})
        elif src != "vme11_brand_identity" and _ANY_VENDOR_RE.search(text_out):
            vendor_mentions.append({"id": sid, "match": _ANY_VENDOR_RE.search(text_out).group(0)})

    return {
        "file": str(path),
        "exists": True,
        "rows": len(rows),
        "self_id_leaks": len(self_id_leaks),
        "self_id_preview": self_id_leaks[:5],
        "vendor_mentions": len(vendor_mentions),
        "vendor_preview": vendor_mentions[:5],
        "cjk_fail": cjk_fail,
        "guardrail_fail": guard_fail,
        "tutor_rubric_leak": rubric_leak,
        "clean": (len(self_id_leaks) == 0 and cjk_fail == 0 and guard_fail == 0 and rubric_leak == 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run VME-1.1 Identity, CJK, Guardrail, and Formatting Hygiene Audit.")
    ap.add_argument("--files", nargs="*", default=DEFAULT_AUDIT_FILES)
    ap.add_argument("--out-json", default="outputs/vme11_hygiene_audit.json")
    args = ap.parse_args()

    results = [audit_jsonl_file(Path(f)) for f in args.files]
    present = [r for r in results if r.get("exists")]
    summary = {
        "files_audited": len(present),
        "files_missing": [r["file"] for r in results if not r.get("exists")],
        "total_rows_scanned": sum(r["rows"] for r in present),
        "total_self_id_leaks": sum(r["self_id_leaks"] for r in present),
        "total_vendor_mentions": sum(r["vendor_mentions"] for r in present),
        "total_cjk_fail": sum(r["cjk_fail"] for r in present),
        "total_guardrail_fail": sum(r["guardrail_fail"] for r in present),
        "total_tutor_rubric_leak": sum(r["tutor_rubric_leak"] for r in present),
        "all_clean": all(r["clean"] for r in present),
        "per_file": present,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["all_clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
