"""Run a 300-Problem Disjoint Olympiad Benchmark & Distillation Batch on FPT AI GLM-5.3.

Endpoint: https://token-api.fpt.ai/v1/chat/completions (model: GLM-5.3)
Auth: Reads `GLM-5.3-key` from `/Users/starrybooapp/Desktop/AISoloFounder/.env.vault` (never logged).
Rate limiting: Strict <= 30 RPM (configurable via --rpm, default 30) with async pacing + 429/5xx backoff.
Quality gate:
  - 100% disjoint from Azure 900, Antigravity 300, Carbon 500, Neon 300, VME-1.0 5288, and eval blocklist.
  - SymPy equivalence check against reference ground-truth (`matches_reference_gt == True`).
  - Zero CJK leakage, zero trailing rubric JSON, valid `<think>...</think>` in Vietnamese,
    and 100% `sovereignty_guardrail` pass.
  - Logs real API token usage, reasoning tokens, latency, and error breakdown to
    `outputs/vme11_glm53_300_usage.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from data_factory.build_vme11_datasets import (
    DEFAULT_EVAL_BLOCK_FILES,
    load_blocked_eval_hashes,
    normalize_prompt_hash,
)
from data_factory.council_3_teachers import (
    answers_equivalent,
    extract_final_answer,
)
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from scripts.run_council_1500_olympiad import (
    SYSTEM_PROMPT_OLYMPIAD,
    _FIG_RE,
    _is_english_or_vietnamese,
    _is_single_verifiable_answer,
    clean_extracted_answer,
    ensure_think_format,
)

DEFAULT_ENDPOINT = "https://token-api.fpt.ai/v1/chat/completions"
DEFAULT_MODEL = "GLM-5.3"
DEFAULT_VAULT = Path("/Users/starrybooapp/Desktop/AISoloFounder/.env.vault")

EXISTING_BATCH_FILES = [
    Path("data/vme1_all_6waves_5288_consensus.jsonl"),
    Path("data/vme11_olympiad_stem.jsonl"),
    Path("data/vme11_olympiad_1500_prompts.jsonl"),
    Path("data/vme11_antigravity_300_out.jsonl"),
    Path("data/vme11_antigravity_300_prompts.jsonl"),
    Path("data/vme11_antigravity_opus_300_prompts.jsonl"),
    Path("data/vme11_gemini_carbon_500_prompts.jsonl"),
    Path("data/vme11_gemini_carbon_500_out.jsonl"),
    Path("data/vme11_gemini_neon_300_out.jsonl"),
    Path("data/vme11_glm53_300_prompts.jsonl"),
    Path("data/vme11_glm53_300_out.jsonl"),
    Path("data/vme11_glm53_batch2_300_prompts.jsonl"),
]


def load_glm_api_key(vault_path: Path = DEFAULT_VAULT) -> str:
    """Silently load `GLM-5.3-key` from env or `.env.vault`."""
    env_key = os.environ.get("GLM_53_KEY") or os.environ.get("GLM-5.3-key")
    if env_key:
        return env_key.strip()
    if vault_path.exists():
        for raw in vault_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "GLM-5.3-key":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("Missing `GLM-5.3-key` in environment or .env.vault")


def collect_existing_prompt_hashes() -> set[str]:
    """Collect normalized prompt hashes from all eval sets and prior Olympiad/SFT batches."""
    blocked, _ = load_blocked_eval_hashes(
        [Path(p) for p in DEFAULT_EVAL_BLOCK_FILES],
        include_hf_benchmarks=True,
    )
    for fp in EXISTING_BATCH_FILES:
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt = rec.get("prompt") or rec.get("question")
            if prompt:
                blocked.add(normalize_prompt_hash(str(prompt)))
    # Also scan shard directories if present
    for shard_dir in (
        Path("data/vme11_antigravity_300"),
        Path("data/vme11_antigravity_opus_300"),
        Path("data/vme11_gemini_carbon_rem400"),
    ):
        if shard_dir.exists():
            for sp in sorted(shard_dir.glob("shard_*.jsonl")):
                for line in sp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("prompt"):
                        blocked.add(normalize_prompt_hash(str(rec["prompt"])))
    return blocked


def build_disjoint_glm_prompts(
    *,
    target_total: int = 300,
    mathnet_quota: int = 100,
    seed: int = 2026120853,
) -> list[dict[str, Any]]:
    """Sample `target_total` fresh Olympiad problems strictly disjoint from all prior pools."""
    from datasets import load_dataset

    seen = collect_existing_prompt_hashes()
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []

    # 1. Bacon935/MathNet (CC-BY-4.0)
    mn_items: list[dict[str, Any]] = []
    if mathnet_quota > 0:
        ds_mn = load_dataset("Bacon935/MathNet", split="train", streaming=True)
        for idx, r in enumerate(ds_mn):
            if idx > 25000 or len(mn_items) >= mathnet_quota * 3:
                break
            prob = str(r.get("problem_markdown") or "").strip()
            ans = str(r.get("final_answer") or "").strip()
            imgs = r.get("images") or []
            if not prob or not ans or ans.lower() == "none" or imgs:
                continue
            if not _is_single_verifiable_answer(ans) or not _is_english_or_vietnamese(prob):
                continue
            if len(prob) < 35 or len(prob) > 1400:
                continue
            if _FIG_RE.search(prob) or "![" in prob:
                continue
            if detect_cjk_leakage(prob) or detect_cjk_leakage(ans):
                continue
            country = str(r.get("country") or "")
            comp = str(r.get("competition") or "Olympiad")
            prompt_vi = (
                f"Giải bài toán Olympiad sau đây bằng tiếng Việt chi tiết từng bước và kết luận đáp án rút gọn:\n\n{prob}"
            )
            h = normalize_prompt_hash(prompt_vi)
            if h in seen:
                continue
            seen.add(h)
            mn_items.append(
                {
                    "sample_id": f"vme11_glm53_mn_{r.get('id', idx)}",
                    "subject": "toan",
                    "source": f"Bacon935/MathNet:{country or comp}",
                    "level": "Olympiad",
                    "prompt": prompt_vi,
                    "reference_answer": ans,
                }
            )
    rng.shuffle(mn_items)
    pool.extend(mn_items[:mathnet_quota])

    # 2. ura-hcmut/Vietnamese-MATH (MIT, train split, Level 4 & 5 across all 6 topics)
    subsets = [
        "number_theory",
        "intermediate_algebra",
        "geometry",
        "counting_and_probability",
        "precalculus",
        "algebra",
    ]
    per_sub: dict[str, list[dict[str, Any]]] = {s: [] for s in subsets}
    for sub in subsets:
        ds = load_dataset("ura-hcmut/Vietnamese-MATH", sub, split="train")
        for idx, r in enumerate(ds):
            lvl = str(r.get("level") or "")
            if not (lvl.endswith("5") or lvl.endswith("4")):
                continue
            prob = str(r.get("problem_vi") or "").strip()
            sol = str(r.get("solution_vi") or r.get("solution") or "").strip()
            if not prob or len(prob) < 35 or len(prob) > 2000:
                continue
            if _FIG_RE.search(prob) or detect_cjk_leakage(prob):
                continue
            ref_ans = extract_final_answer(sol)
            if not ref_ans or not _is_single_verifiable_answer(ref_ans):
                continue
            h = normalize_prompt_hash(prob)
            if h in seen:
                continue
            seen.add(h)
            per_sub[sub].append(
                {
                    "sample_id": f"vme11_glm53_vmath_{sub}_{idx}",
                    "subject": "toan",
                    "source": f"ura-hcmut/Vietnamese-MATH/{sub}:{lvl}",
                    "level": lvl,
                    "prompt": prob,
                    "reference_answer": ref_ans,
                }
            )
        rng.shuffle(per_sub[sub])
        per_sub[sub].sort(key=lambda x: (0 if str(x["level"]).endswith("5") else 1))

    cursors = {s: 0 for s in subsets}
    while len(pool) < target_total:
        progressed = False
        for sub in subsets:
            if len(pool) >= target_total:
                break
            c = cursors[sub]
            if c < len(per_sub[sub]):
                pool.append(per_sub[sub][c])
                cursors[sub] = c + 1
                progressed = True
        if not progressed:
            break

    rng.shuffle(pool)
    return pool[:target_total]


class RateLimiter:
    """Strict token-spacing rate limiter to stay at or below `rpm` requests per minute."""

    def __init__(self, rpm: float) -> None:
        self.min_interval = 60.0 / max(1.0, float(rpm))
        self._lock = asyncio.Lock()
        self._next_slot = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_slot = max(now, self._next_slot) + self.min_interval


async def call_glm53(
    client: httpx.AsyncClient,
    limiter: RateLimiter,
    api_key: str,
    prompt: str,
    *,
    endpoint: str,
    model: str,
    max_tokens: int,
    temperature: float,
    max_retries: int = 3,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_OLYMPIAD},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    total_pt = 0
    total_ct = 0
    total_rt = 0
    retries = 0
    last_err = ""

    for attempt in range(max_retries + 1):
        await limiter.acquire()
        t0 = time.monotonic()
        try:
            resp = await client.post(endpoint, headers=headers, json=payload, timeout=180.0)
            elapsed = time.monotonic() - t0
            if resp.status_code == 200:
                data = resp.json()
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                total_pt += pt
                total_ct += ct
                total_rt += rt
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = str(msg.get("content") or "").strip()
                finish_reason = str(choice.get("finish_reason") or "")
                if content:
                    return {
                        "ok": True,
                        "content": content,
                        "finish_reason": finish_reason,
                        "latency_s": round(elapsed, 3),
                        "prompt_tokens": total_pt,
                        "completion_tokens": total_ct,
                        "reasoning_tokens": total_rt,
                        "retries": retries,
                        "error": None,
                    }
                last_err = f"empty_content(finish={finish_reason})"
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"http_{resp.status_code}"
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else min(30.0, 2.5 * (2 ** attempt))
                if attempt < max_retries:
                    retries += 1
                    await asyncio.sleep(delay)
                    continue
            else:
                last_err = f"http_{resp.status_code}:{resp.text[:160]}"
                break
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{str(exc)[:120]}"
            if attempt < max_retries:
                retries += 1
                await asyncio.sleep(min(20.0, 2.0 * (2 ** attempt)))
                continue
            break

    return {
        "ok": False,
        "content": "",
        "finish_reason": "",
        "latency_s": 0.0,
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "reasoning_tokens": total_rt,
        "retries": retries,
        "error": last_err,
    }


def _normalize_bilingual_answer(s: str) -> str:
    """Normalize LaTeX macros (`\\dfrac`, `\\sqrt 2`, `√`), ratios, and VI/EN connectors."""
    t = str(s or "").replace("$", "").strip()
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = t.replace("\\left", "").replace("\\right", "")
    # Convert Unicode square/cube roots and unbraced `\sqrt 2` -> `\sqrt{2}`
    t = re.sub(r"√\s*(\d+)", r"\\sqrt{\1}", t)
    t = re.sub(r"∛\s*(\d+)", r"(\1)**(1/3)", t)
    t = re.sub(r"\\sqrt\s+(\d+)", r"\\sqrt{\1}", t)
    t = re.sub(r"\s*=\s*", "=", t)
    t = " ".join(t.split()).lower()
    replacements = {
        " và ": " and ",
        " hoặc ": " or ",
        "vô nghiệm": "no solution",
    }
    for k, v in replacements.items():
        t = t.replace(k, v)
    if t in ("có", "đúng"):
        t = "yes"
    elif t in ("không", "sai"):
        t = "no"
    # Normalize trailing `:1` ratio like `sqrt(2):1` -> `sqrt(2)`
    if re.fullmatch(r"[^:]+:1", t):
        t = t[:-2].strip()
    return t


def _strip_lhs_var(s: str) -> str:
    """If answer is `<var> = <rhs>` (single '='), return `<rhs>`."""
    if s.count("=") == 1:
        lhs, rhs = s.split("=", 1)
        if len(lhs.strip()) <= 24:
            return rhs.strip()
    return s


def _latex_to_sympy_float(s: str) -> float | None:
    """Convert simple LaTeX math (\\frac, \\sqrt, ^, pi) into a float via SymPy for robust comparison."""
    import sympy as sp

    t = str(s or "").strip()
    if not t or any(k in t for k in ("\\begin", ",", "and", "or")):
        return None
    # Recursively expand \frac{A}{B} (handles nested \sqrt{2} cleanly)
    for _ in range(5):
        m = re.search(r"\\frac\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", t)
        if not m:
            break
        t = t[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + t[m.end() :]
    t = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
    t = t.replace("{", "(").replace("}", ")")
    try:
        expr = sp.sympify(t, locals={"sqrt": sp.sqrt, "pi": sp.pi})
        val = complex(expr.evalf())
        if abs(val.imag) < 1e-9:
            return float(val.real)
    except Exception:
        return None
    return None


def _answers_match_strict_or_latex(extracted: str, ref_clean: str) -> bool:
    """Check SymPy equivalence across raw, LaTeX-normalized, numeric-SymPy, and LHS-stripped variants."""
    a1 = _normalize_bilingual_answer(extracted)
    b1 = _normalize_bilingual_answer(ref_clean)
    a2 = _strip_lhs_var(a1)
    b2 = _strip_lhs_var(b1)
    pairs = [
        (extracted, ref_clean),
        (a1, b1),
        (a2, b1),
        (a1, b2),
        (a2, b2),
    ]
    for x, y in pairs:
        if not x or not y:
            continue
        if x == y or x.replace(" ", "") == y.replace(" ", ""):
            return True
        if answers_equivalent(x, y):
            return True
        cx, cy = clean_extracted_answer(x), clean_extracted_answer(y)
        if cx and cy and (cx == cy or answers_equivalent(cx, cy)):
            return True
        fx, fy = _latex_to_sympy_float(x), _latex_to_sympy_float(y)
        if fx is not None and fy is not None:
            tol = max(1e-4, 1e-4 * max(abs(fx), abs(fy)))
            if abs(fx - fy) <= tol:
                return True
    return False


def evaluate_solution(item: dict[str, Any], raw_content: str) -> tuple[bool, str, dict[str, Any] | None, str]:
    """Validate GLM-5.3 solution: answer extraction, SymPy GT match, CJK=0, guardrail, <think>."""
    raw_ans = extract_final_answer(raw_content)
    extracted = clean_extracted_answer(raw_ans)
    ref_raw = str(item.get("reference_answer") or "")
    ref_clean = clean_extracted_answer(ref_raw)

    if not extracted:
        return False, "no_extracted_answer", None, ""

    formatted = ensure_think_format(raw_content, extracted)
    if "<think>" not in formatted or "</think>" not in formatted:
        return False, "missing_think", None, extracted

    if detect_cjk_leakage(formatted):
        return False, "cjk_leakage", None, extracted

    g_res = validate_text(formatted)
    if not g_res.passed:
        return False, f"guardrail:{','.join(g_res.reasons)}", None, extracted

    gt_match = _answers_match_strict_or_latex(extracted, ref_clean)
    record = {
        "id": item["sample_id"],
        "sample_id": item["sample_id"],
        "subject": item.get("subject", "toan"),
        "source": f"vme11_fpt_glm53_sympy:{item.get('source', '')}",
        "level": item.get("level", "Olympiad"),
        "output_mode": "tutor",
        "prompt": item["prompt"],
        "response": formatted,
        "winning_answer": extracted,
        "reference_answer": ref_raw,
        "matches_reference_gt": gt_match,
        "votes_for_winner": 1,
        "total_valid_teachers": 1,
        "winning_teacher": "fpt-glm-5.3-sympy",
        "winning_family": "zhipu",
    }
    if not gt_match:
        return False, "gt_mismatch", record, extracted
    return True, "accepted", record, extracted


async def run_batch(args: argparse.Namespace) -> None:
    api_key = load_glm_api_key()
    prompts_path = Path(args.prompts_file)
    out_path = Path(args.out_file)
    rej_path = Path(args.rejected_file)
    usage_path = Path(args.usage_file)

    if prompts_path.exists() and not args.rebuild_prompts:
        prompts = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        print(f"[INFO] Building {args.target} disjoint Olympiad prompts...", flush=True)
        prompts = build_disjoint_glm_prompts(
            target_total=args.target,
            mathnet_quota=args.mathnet_quota,
            seed=args.seed,
        )
        prompts_path.parent.mkdir(parents=True, exist_ok=True)
        prompts_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in prompts) + "\n",
            encoding="utf-8",
        )
        print(f"[INFO] Saved {len(prompts)} prompts to {prompts_path}", flush=True)

    # Resumability: load already processed sample_ids from out_file and rejected_file
    done_ids: set[str] = set()
    accepted_existing = 0
    rejected_existing = 0
    for p, is_acc in ((out_path, True), (rej_path, False)):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    sid = rec.get("sample_id")
                    if sid:
                        done_ids.add(sid)
                        if is_acc:
                            accepted_existing += 1
                        else:
                            rejected_existing += 1
                except json.JSONDecodeError:
                    continue

    todo = [r for r in prompts if r["sample_id"] not in done_ids]
    print(
        f"[INFO] Total={len(prompts)} | Already done={len(done_ids)} (acc={accepted_existing}, rej={rejected_existing}) | Todo={len(todo)} | RPM={args.rpm} | Concurrency={args.concurrency}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.parent.mkdir(parents=True, exist_ok=True)

    limiter = RateLimiter(args.rpm)
    sem = asyncio.Semaphore(args.concurrency)
    file_lock = asyncio.Lock()

    t_start = time.monotonic()
    stats = {
        "model": args.model,
        "endpoint": args.endpoint,
        "rpm_cap": args.rpm,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "target_prompts": len(prompts),
        "already_done_before_run": len(done_ids),
        "processed_this_run": 0,
        "accepted_this_run": 0,
        "rejected_this_run": 0,
        "total_accepted_on_disk": accepted_existing,
        "total_rejected_on_disk": rejected_existing,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "retries": 0,
        "finish_reasons": Counter(),
        "outcome_counts": Counter(),
        "by_source_acc": Counter(),
        "by_source_total": Counter(),
        "latencies_s": [],
    }

    def write_usage_snapshot() -> None:
        lats = stats["latencies_s"]
        elapsed = time.monotonic() - t_start
        snap = {
            "model": stats["model"],
            "endpoint": stats["endpoint"],
            "rpm_cap": stats["rpm_cap"],
            "concurrency": stats["concurrency"],
            "max_tokens": stats["max_tokens"],
            "target_prompts": stats["target_prompts"],
            "processed_this_run": stats["processed_this_run"],
            "accepted_this_run": stats["accepted_this_run"],
            "rejected_this_run": stats["rejected_this_run"],
            "total_accepted_on_disk": stats["total_accepted_on_disk"],
            "total_rejected_on_disk": stats["total_rejected_on_disk"],
            "acceptance_rate_this_run": round(
                stats["accepted_this_run"] / max(1, stats["processed_this_run"]), 4
            ),
            "elapsed_s": round(elapsed, 2),
            "effective_rpm": round(stats["processed_this_run"] / max(elapsed / 60.0, 1e-6), 2),
            "prompt_tokens": stats["prompt_tokens"],
            "completion_tokens": stats["completion_tokens"],
            "reasoning_tokens": stats["reasoning_tokens"],
            "total_tokens": stats["total_tokens"],
            "retries": stats["retries"],
            "latency_avg_s": round(statistics.mean(lats), 2) if lats else 0.0,
            "latency_p50_s": round(statistics.median(lats), 2) if lats else 0.0,
            "latency_p95_s": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 2) if lats else 0.0,
            "finish_reasons": dict(stats["finish_reasons"]),
            "outcome_counts": dict(stats["outcome_counts"]),
            "by_source_acc": dict(stats["by_source_acc"]),
            "by_source_total": dict(stats["by_source_total"]),
        }
        usage_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    async with httpx.AsyncClient() as client:
        async def worker(item: dict[str, Any]) -> None:
            async with sem:
                res = await call_glm53(
                    client,
                    limiter,
                    api_key,
                    item["prompt"],
                    endpoint=args.endpoint,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                src_bucket = "MathNet" if "MathNet" in str(item.get("source")) else "Vietnamese-MATH"
                async with file_lock:
                    stats["processed_this_run"] += 1
                    stats["prompt_tokens"] += res["prompt_tokens"]
                    stats["completion_tokens"] += res["completion_tokens"]
                    stats["reasoning_tokens"] += res["reasoning_tokens"]
                    stats["total_tokens"] += res["prompt_tokens"] + res["completion_tokens"]
                    stats["retries"] += res["retries"]
                    stats["by_source_total"][src_bucket] += 1
                    if res["latency_s"] > 0:
                        stats["latencies_s"].append(res["latency_s"])
                    if res["finish_reason"]:
                        stats["finish_reasons"][res["finish_reason"]] += 1

                    if not res["ok"]:
                        reason = f"api_error:{res['error']}"
                        stats["rejected_this_run"] += 1
                        stats["total_rejected_on_disk"] += 1
                        stats["outcome_counts"][reason] += 1
                        rej_rec = {
                            "sample_id": item["sample_id"],
                            "source": item.get("source"),
                            "reason": reason,
                            "reference_answer": item.get("reference_answer"),
                            "extracted_answer": "",
                        }
                        with rej_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rej_rec, ensure_ascii=False) + "\n")
                    else:
                        ok, reason, rec, extracted = evaluate_solution(item, res["content"])
                        stats["outcome_counts"][reason] += 1
                        if ok and rec is not None:
                            stats["accepted_this_run"] += 1
                            stats["total_accepted_on_disk"] += 1
                            stats["by_source_acc"][src_bucket] += 1
                            with out_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        else:
                            stats["rejected_this_run"] += 1
                            stats["total_rejected_on_disk"] += 1
                            rej_rec = {
                                "sample_id": item["sample_id"],
                                "source": item.get("source"),
                                "reason": reason,
                                "finish_reason": res["finish_reason"],
                                "reference_answer": item.get("reference_answer"),
                                "extracted_answer": extracted,
                                "response_tail": res["content"][-300:],
                                "candidate_record": rec,
                            }
                            with rej_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rej_rec, ensure_ascii=False) + "\n")

                    done_now = stats["processed_this_run"]
                    if done_now % 20 == 0 or done_now == len(todo):
                        write_usage_snapshot()
                        elapsed = time.monotonic() - t_start
                        acc_rate = 100.0 * stats["accepted_this_run"] / max(1, done_now)
                        print(
                            f"[PROGRESS] {done_now}/{len(todo)} | acc={stats['accepted_this_run']} ({acc_rate:.1f}%) | "
                            f"rej={stats['rejected_this_run']} | tok={stats['total_tokens']:,} (reason={stats['reasoning_tokens']:,}) | "
                            f"retries={stats['retries']} | {elapsed:.0f}s",
                            flush=True,
                        )

        tasks = [asyncio.create_task(worker(it)) for it in todo]
        await asyncio.gather(*tasks)

    write_usage_snapshot()
    print("[DONE] Usage summary saved to", usage_path, flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run 300 disjoint Olympiad problems on FPT AI GLM-5.3")
    ap.add_argument("--target", type=int, default=300)
    ap.add_argument("--mathnet-quota", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026120853)
    ap.add_argument("--rpm", type=float, default=30.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.25)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--prompts-file", default="data/vme11_glm53_300_prompts.jsonl")
    ap.add_argument("--out-file", default="data/vme11_glm53_300_out.jsonl")
    ap.add_argument("--rejected-file", default="data/vme11_glm53_300_rejected.jsonl")
    ap.add_argument("--usage-file", default="outputs/vme11_glm53_300_usage.json")
    ap.add_argument("--rebuild-prompts", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    asyncio.run(run_batch(parse_args()))
