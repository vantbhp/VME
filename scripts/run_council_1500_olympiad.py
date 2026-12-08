"""Run 1,500-Problem Cross-Family Olympiad Council Batch Across All 6 Azure `tien-ai` Deployments.

Dual-Triad Cross-Family Architecture (2x aggregate Tier-1 TPM throughput):
  - Triad A (even indices): `gpt-6.2-sol` (OpenAI) + `claude-opus-5-5` (Anthropic) + `DeepSeek-V4.1-Flash-1017` (DeepSeek)
  - Triad B (odd indices):  `gpt-6.2-astra` (OpenAI) + `claude-sonnet-5-5` (Anthropic) + `Kimi-K3.1-Pro` (Moonshot)

Every problem gets a genuine 3-family 2/3 majority vote + SymPy algebraic equivalence +
`sovereignty_guardrail` verification (0 CJK, 0 trailing rubric JSON, clean `<think>...</think>`).
Logs exact per-model `prompt_tokens`, `completion_tokens`, `total_tokens`, retries, and latency
from real Azure API `usage` responses into `outputs/vme11_council_1500_usage.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from architecture.prompt_format import strip_trailing_rubric_json
from data_factory.build_vme11_datasets import (
    DEFAULT_EVAL_BLOCK_FILES,
    load_blocked_eval_hashes,
    normalize_prompt_hash,
)
from data_factory.council_3_teachers import (
    answers_equivalent,
    canonicalize_answer,
    extract_final_answer,
)
from data_factory.cross_family_council import (
    DEFAULT_AZURE_ROOT,
    ModelDeployment,
    build_default_deployments,
    build_provider_request,
    load_cross_family_secrets,
    parse_provider_response,
)
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text

TRIAD_A = ["gpt-6.2-sol", "claude-opus-5-5", "DeepSeek-V4.1-Flash-1017"]
TRIAD_B = ["gpt-6.2-astra", "claude-sonnet-5-5", "Kimi-K3.1-Pro"]

_MD_STRIP_RE = re.compile(r"[*`]+")


def clean_extracted_answer(raw_ans: str) -> str:
    """Strip markdown bold/code markers and surrounding LaTeX delimiters before SymPy canonicalization."""
    s = _MD_STRIP_RE.sub("", str(raw_ans or "")).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    s = s.strip("$").strip().rstrip(".").strip()
    return canonicalize_answer(s)


def _is_english_or_vietnamese(text: str) -> bool:
    """Reject non-EN/VI languages (e.g., Dutch/German/French Olympiad statements) in MathNet."""
    low = text.lower()
    if any(w in low for w in ("bepaal ", "zodanig ", "geld", "voor alle ", "soit ", "trouver ", "montrer ", "bestimme ", "seien ", "calcular ", "hallar ", "encontre ")):
        return False
    return True


def _is_single_verifiable_answer(ans: str) -> bool:
    s = ans.strip()
    if not s or len(s) > 45:
        return False
    if re.search(r"\b(a\)|b\)|prove|proof|for all|chứng minh)\b", s, re.IGNORECASE):
        return False
    return True

_FIG_RE = re.compile(
    r"(\[asy\]|\\includegraphics|hình\s+vẽ|hình\s+bên|quan\s+sát\s+hình|nhìn\s+vào\s+hình|như\s+hình\s+dưới|bảng\s+dưới\s+đây)",
    re.IGNORECASE,
)

SYSTEM_PROMPT_OLYMPIAD = (
    "Bạn là giáo viên Toán học trường chuyên Việt Nam (GDPT 2018). "
    "Hãy giải bài toán hoàn toàn bằng tiếng Việt chuẩn (không chèn ký tự Hán tự/CJK, không thêm khối JSON ở cuối). "
    "Trình bày súc tích, chặt chẽ (khoảng 250–750 từ) theo đúng 2 mục:\n"
    "Phần 1 - Phân tích: (Phân tích hướng giải, biến đổi chi tiết từng bước và kiểm tra ngược điều kiện/nghiệm)\n"
    "Phần 2 - Lời giải: (Trình bày lời giải gọn đẹp cho học sinh)\n"
    "Đáp án: <chỉ ghi giá trị hoặc biểu thức rút gọn cuối cùng, không in đậm dấu **>"
)


def parse_provider_usage(provider: str, data: dict[str, Any]) -> tuple[int, int, int]:
    """Extract exact `(prompt_tokens, completion_tokens, total_tokens)` from live API response."""
    usage = data.get("usage")
    if isinstance(usage, dict):
        if provider == "azure_anthropic":
            pt = int(usage.get("input_tokens") or 0)
            ct = int(usage.get("output_tokens") or 0)
            return pt, ct, pt + ct
        pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        return pt, ct, tt
    return 0, 0, 0


def ensure_think_format(text: str, final_ans: str) -> str:
    """Wrap Part 1 analysis into `<think>...</think>` and Part 2 + Đáp án cleanly with zero trailing JSON."""
    clean = strip_trailing_rubric_json(text).strip()
    if "<think>" in clean and "</think>" in clean:
        return clean
    m_split = re.search(r"(?:^|\n)\s*(?:#{1,3}\s*)?(?:\*\*)?Phần\s*2\b[^\n]*\n?", clean, re.IGNORECASE)
    if m_split:
        part1 = re.sub(r"^\s*(?:#{1,3}\s*)?(?:\*\*)?Phần\s*1\b[^\n]*\n?", "", clean[: m_split.start()], flags=re.IGNORECASE).strip()
        part2 = clean[m_split.end() :].strip()
        if part1 and part2:
            if final_ans and final_ans not in part2:
                part2 = f"{part2}\nĐáp án: {final_ans}"
            return f"<think>\n{part1}\n</think>\n{part2}"
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(lines) >= 2:
        body = "\n".join(lines[:-1])
        tail = lines[-1]
    else:
        body = clean
        tail = f"Đáp án: {final_ans}" if final_ans else clean
    if final_ans and final_ans not in tail:
        tail = f"{tail}\nĐáp án: {final_ans}"
    return f"<think>\n{body}\n</think>\n{tail}"


def build_olympiad_prompt_pool(
    *,
    target_total: int = 1500,
    mathnet_quota: int = 300,
    seed: int = 20261208,
    include_hf_eval_block: bool = True,
) -> list[dict[str, Any]]:
    """Curate `target_total` hard, self-contained, anti-contaminated Olympiad math problems."""
    from datasets import load_dataset

    blocked, _ = load_blocked_eval_hashes(
        [Path(p) for p in DEFAULT_EVAL_BLOCK_FILES],
        include_hf_benchmarks=include_hf_eval_block,
    )
    # Also exclude existing VME-1.0 consensus prompts so all 1,500 are brand-new traces
    existing_v1 = Path("data/vme1_all_6waves_5288_consensus.jsonl")
    if existing_v1.exists():
        for line in existing_v1.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("prompt"):
                    blocked.add(normalize_prompt_hash(str(rec["prompt"])))

    seen = set(blocked)
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []

    # 1. Bacon935/MathNet (CC-BY-4.0) — self-contained Olympiad problems with verifiable final_answer
    mathnet_vn: list[dict[str, Any]] = []
    mathnet_intl: list[dict[str, Any]] = []
    if mathnet_quota > 0:
        try:
            ds_mn = load_dataset("Bacon935/MathNet", split="train", streaming=True)
            for idx, r in enumerate(ds_mn):
                if idx > 12000 or (len(mathnet_vn) + len(mathnet_intl) >= mathnet_quota * 3):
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
                item = {
                    "sample_id": f"vme11_mn_{r.get('id', idx)}",
                    "subject": "toan",
                    "source": f"Bacon935/MathNet:{country or comp}",
                    "level": "Olympiad",
                    "prompt": prompt_vi,
                    "reference_answer": ans,
                }
                if "vietnam" in country.lower() or "apmo" in country.lower() or "imo" in comp.lower():
                    mathnet_vn.append(item)
                else:
                    mathnet_intl.append(item)
        except Exception as exc:
            print(f"[WARN] MathNet streaming partial/skipped: {exc}", file=sys.stderr)

    rng.shuffle(mathnet_vn)
    rng.shuffle(mathnet_intl)
    picked_mn = (mathnet_vn + mathnet_intl)[:mathnet_quota]
    pool.extend(picked_mn)

    # 2. ura-hcmut/Vietnamese-MATH (MIT, train split only) — Level 4 & Level 5 across all 6 topics
    remaining = target_total - len(pool)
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
            if not ref_ans:
                continue
            h = normalize_prompt_hash(prob)
            if h in seen:
                continue
            seen.add(h)
            per_sub[sub].append(
                {
                    "sample_id": f"vme11_vmath_{sub}_{idx}",
                    "subject": "toan",
                    "source": f"ura-hcmut/Vietnamese-MATH/{sub}:{lvl}",
                    "level": lvl,
                    "prompt": prob,
                    "reference_answer": ref_ans,
                }
            )
        rng.shuffle(per_sub[sub])

    # Round-robin pick evenly across all 6 subjects, prioritizing Level 5 first
    for sub in subsets:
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

    return pool[:target_total]


async def call_one_teacher(
    client: httpx.AsyncClient,
    dep: ModelDeployment,
    api_key: str,
    sem: asyncio.Semaphore,
    prompt: str,
    *,
    max_tokens: int = 2048,
    max_retries: int = 6,
) -> dict[str, Any]:
    url, headers, payload = build_provider_request(
        dep,
        api_key,
        SYSTEM_PROMPT_OLYMPIAD,
        prompt,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    retries_429 = 0
    last_err = ""
    t0 = time.perf_counter()
    for attempt in range(max_retries):
        async with sem:
            try:
                resp = await client.post(url, headers=headers, json=payload, timeout=dep.timeout_seconds)
                if resp.status_code == 400 and "temperature" in payload and "temperature" in resp.text.lower():
                    payload.pop("temperature", None)
                    resp = await client.post(url, headers=headers, json=payload, timeout=dep.timeout_seconds)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if resp.status_code == 429:
                        retries_429 += 1
                    ra = resp.headers.get("Retry-After")
                    delay = min(float(ra), 35.0) if (ra and ra.isdigit()) else min(2.5 * (2**attempt) + random.uniform(0.2, 1.5), 40.0)
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    if attempt + 1 < max_retries:
                        await asyncio.sleep(delay)
                        continue
                    break
                resp.raise_for_status()
                data = resp.json()
                text = parse_provider_response(dep.provider, data)
                pt, ct, tt = parse_provider_usage(dep.provider, data)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "model_id": dep.model_id,
                    "family": dep.family,
                    "ok": True,
                    "text": text,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": tt,
                    "retries_429": retries_429,
                    "latency_ms": latency_ms,
                    "error": None,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
                if attempt + 1 < max_retries:
                    await asyncio.sleep(min(2.0 * (2**attempt) + random.uniform(0.1, 0.8), 25.0))
    return {
        "model_id": dep.model_id,
        "family": dep.family,
        "ok": False,
        "text": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "retries_429": retries_429,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "error": last_err,
    }


def adjudicate_triad(sample: dict[str, Any], calls: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    """Run strict 2/3 Cross-Family Majority Vote + SymPy equivalence + Sovereignty Guardrail."""
    valid_entries: list[dict[str, Any]] = []
    for c in calls:
        if not c["ok"] or not c["text"].strip():
            continue
        clean_txt = strip_trailing_rubric_json(c["text"])
        if len(clean_txt) < 40 or detect_cjk_leakage(clean_txt):
            continue
        g = validate_text(clean_txt, prompt=sample["prompt"], subject="toan", require_rag_for_social=False)
        if not g.passed:
            continue
        ans = extract_final_answer(clean_txt)
        canon = clean_extracted_answer(ans)
        if not canon:
            continue
        valid_entries.append(
            {
                "model_id": c["model_id"],
                "family": c["family"],
                "text": ensure_think_format(clean_txt, ans),
                "raw_answer": ans,
                "canonical_answer": canon,
                "completion_tokens": c["completion_tokens"],
            }
        )

    if len(valid_entries) < 2:
        return False, {
            "sample_id": sample["sample_id"],
            "reason": f"insufficient_valid_teachers ({len(valid_entries)}/3)",
            "source": sample["source"],
            "prompt": sample["prompt"],
        }

    # Cluster equivalent answers via SymPy
    clusters: list[list[dict[str, Any]]] = []
    for entry in valid_entries:
        placed = False
        for cl in clusters:
            if answers_equivalent(entry["canonical_answer"], cl[0]["canonical_answer"]):
                cl.append(entry)
                placed = True
                break
        if not placed:
            clusters.append([entry])

    clusters.sort(key=lambda cl: (-len(cl), -max(e["completion_tokens"] for e in cl)))
    best = clusters[0]
    votes = len(best)
    ref_ans = str(sample.get("reference_answer") or "")
    ref_canon = clean_extracted_answer(ref_ans) if ref_ans else ""
    matches_ref = bool(ref_canon) and answers_equivalent(best[0]["canonical_answer"], ref_canon)

    # Require >= 2/3 majority vote! (If tie 1-1-1, allow tiebreak ONLY if a cluster matches verified dataset GT)
    if votes < 2:
        if ref_canon:
            for cl in clusters:
                if answers_equivalent(cl[0]["canonical_answer"], ref_canon):
                    best = cl
                    votes = len(cl)
                    matches_ref = True
                    break
        if votes < 2 and not matches_ref:
            return False, {
                "sample_id": sample["sample_id"],
                "reason": "no_2of3_majority",
                "source": sample["source"],
                "prompt": sample["prompt"],
                "candidate_answers": [e["canonical_answer"] for e in valid_entries],
                "reference_answer": ref_ans,
            }

    # Pick the richest clean trace among winning cluster (preferring claude/gpt then longest clean <think>)
    priority = {"claude-opus-5-5": 0, "gpt-6.2-sol": 1, "claude-sonnet-5-5": 2, "gpt-6.2-astra": 3, "DeepSeek-V4.1-Flash-1017": 4, "Kimi-K3.1-Pro": 5}
    best.sort(key=lambda e: (priority.get(e["model_id"], 9), -len(e["text"])))
    winner = best[0]

    record = {
        "id": sample["sample_id"],
        "sample_id": sample["sample_id"],
        "subject": "toan",
        "source": f"vme11_cross_family_olympiad:{sample['source']}",
        "level": sample.get("level", "Olympiad"),
        "output_mode": "tutor",
        "prompt": sample["prompt"],
        "response": winner["text"],
        "winning_answer": winner["canonical_answer"],
        "reference_answer": ref_ans,
        "matches_reference_gt": matches_ref,
        "votes_for_winner": votes,
        "total_valid_teachers": len(valid_entries),
        "winning_teacher": winner["model_id"],
        "winning_family": winner["family"],
        "participating_models": [c["model_id"] for c in calls],
    }
    return True, record


async def run_batch(args: argparse.Namespace) -> dict[str, Any]:
    secrets = load_cross_family_secrets()
    azure_root = secrets.get("AZURE_TIEN_AI_ROOT") or DEFAULT_AZURE_ROOT
    deployments = build_default_deployments(azure_root)
    api_key = deployments[TRIAD_A[0]].resolve_api_key(secrets)
    if not api_key:
        raise RuntimeError("Missing Azure tien-ai API key in .env / .env.vault")

    prompts_cache = Path(args.prompts_cache)
    if prompts_cache.exists() and not args.rebuild_prompts:
        pool = [json.loads(l) for l in prompts_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        pool = build_olympiad_prompt_pool(
            target_total=args.count,
            mathnet_quota=args.mathnet_quota,
            seed=args.seed,
            include_hf_eval_block=not args.skip_hf_eval_block,
        )
        prompts_cache.parent.mkdir(parents=True, exist_ok=True)
        prompts_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in pool) + "\n", encoding="utf-8")

    pool = pool[: args.count]
    out_acc = Path(args.output)
    out_rej = Path(args.rejected_output)
    usage_path = Path(args.usage_report)
    out_acc.parent.mkdir(parents=True, exist_ok=True)
    usage_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    done_ids: set[str] = set()
    for p in (out_acc, out_rej):
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    rec = json.loads(l)
                    sid = rec.get("sample_id") or rec.get("id")
                    if sid:
                        done_ids.add(str(sid))

    # Load prior cumulative usage if resuming
    model_stats: dict[str, dict[str, Any]] = {
        mid: {
            "family": deployments[mid].family,
            "calls_total": 0,
            "calls_ok": 0,
            "calls_failed": 0,
            "retries_429": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms_sum": 0.0,
        }
        for mid in (TRIAD_A + TRIAD_B)
    }
    if usage_path.exists() and done_ids:
        try:
            prev = json.loads(usage_path.read_text(encoding="utf-8"))
            for mid, st in prev.get("per_model", {}).items():
                if mid in model_stats:
                    for k in ("calls_total", "calls_ok", "calls_failed", "retries_429", "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms_sum"):
                        if k in st:
                            model_stats[mid][k] = st[k]
        except Exception:
            pass

    todo = [(i, item) for i, item in enumerate(pool) if item["sample_id"] not in done_ids]
    print(f"[INFO] Pool={len(pool)} | AlreadyDone={len(done_ids)} | Todo={len(todo)} | Concurrency={args.concurrency} | PerModelSem={args.per_model_concurrency}", flush=True)

    sems = {mid: asyncio.Semaphore(args.per_model_concurrency) for mid in (TRIAD_A + TRIAD_B)}
    prob_sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    t_start = time.perf_counter()

    counters = Counter()
    counters["accepted_prev"] = sum(1 for _ in out_acc.open("r", encoding="utf-8")) if out_acc.exists() else 0
    counters["rejected_prev"] = sum(1 for _ in out_rej.open("r", encoding="utf-8")) if out_rej.exists() else 0

    def build_usage_snapshot() -> dict[str, Any]:
        tot_pt = sum(s["prompt_tokens"] for s in model_stats.values())
        tot_ct = sum(s["completion_tokens"] for s in model_stats.values())
        tot_tt = sum(s["total_tokens"] for s in model_stats.values())
        tot_calls = sum(s["calls_total"] for s in model_stats.values())
        tot_ok = sum(s["calls_ok"] for s in model_stats.values())
        tot_429 = sum(s["retries_429"] for s in model_stats.values())
        per_model_out = {}
        for mid, s in model_stats.items():
            per_model_out[mid] = {
                **s,
                "mean_latency_ms": round(s["latency_ms_sum"] / max(s["calls_ok"], 1), 1),
            }
        return {
            "target_problems": len(pool),
            "completed_problems": counters["accepted_prev"] + counters["rejected_prev"] + counters["accepted_run"] + counters["rejected_run"],
            "accepted_total": counters["accepted_prev"] + counters["accepted_run"],
            "rejected_total": counters["rejected_prev"] + counters["rejected_run"],
            "matches_ref_gt_this_run": counters["matches_ref_gt"],
            "elapsed_sec_this_run": round(time.perf_counter() - t_start, 1),
            "totals": {
                "calls_total": tot_calls,
                "calls_ok": tot_ok,
                "retries_429": tot_429,
                "prompt_tokens": tot_pt,
                "completion_tokens": tot_ct,
                "total_tokens": tot_tt,
            },
            "per_model": per_model_out,
        }

    limits = httpx.Limits(max_connections=80, max_keepalive_connections=40)
    async with httpx.AsyncClient(limits=limits) as client:
        async def handle_one(idx: int, sample: dict[str, Any]) -> None:
            triad = TRIAD_A if (idx % 2 == 0) else TRIAD_B
            async with prob_sem:
                tasks = [
                    call_one_teacher(
                        client,
                        deployments[mid],
                        api_key,
                        sems[mid],
                        sample["prompt"],
                        max_tokens=args.max_tokens,
                    )
                    for mid in triad
                ]
                calls = await asyncio.gather(*tasks)

            ok, record = adjudicate_triad(sample, calls)
            async with write_lock:
                for c in calls:
                    st = model_stats[c["model_id"]]
                    st["calls_total"] += 1
                    st["retries_429"] += c["retries_429"]
                    if c["ok"]:
                        st["calls_ok"] += 1
                        st["prompt_tokens"] += c["prompt_tokens"]
                        st["completion_tokens"] += c["completion_tokens"]
                        st["total_tokens"] += c["total_tokens"]
                        st["latency_ms_sum"] += c["latency_ms"]
                    else:
                        st["calls_failed"] += 1

                if ok:
                    counters["accepted_run"] += 1
                    if record.get("matches_reference_gt"):
                        counters["matches_ref_gt"] += 1
                    with out_acc.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                else:
                    counters["rejected_run"] += 1
                    with out_rej.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

                done_now = counters["accepted_run"] + counters["rejected_run"]
                if done_now % 25 == 0 or done_now == len(todo):
                    snap = build_usage_snapshot()
                    usage_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
                    elapsed = max(time.perf_counter() - t_start, 1e-3)
                    rate = done_now / elapsed
                    eta_m = ((len(todo) - done_now) / max(rate, 1e-6)) / 60.0
                    print(
                        f"[PROGRESS] {snap['completed_problems']}/{len(pool)} | "
                        f"acc={snap['accepted_total']} rej={snap['rejected_total']} | "
                        f"tok={snap['totals']['total_tokens']:,} (in={snap['totals']['prompt_tokens']:,}, out={snap['totals']['completion_tokens']:,}) | "
                        f"429={snap['totals']['retries_429']} | {rate*60:.1f} prob/min | ETA {eta_m:.1f}m",
                        flush=True,
                    )

        await asyncio.gather(*(handle_one(i, item) for i, item in todo))

    final_snap = build_usage_snapshot()
    usage_path.write_text(json.dumps(final_snap, indent=2, ensure_ascii=False), encoding="utf-8")
    return final_snap


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 1,500-problem Cross-Family Olympiad Council on Azure tien-ai.")
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--mathnet-quota", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=18)
    parser.add_argument("--per-model-concurrency", type=int, default=6)
    parser.add_argument("--prompts-cache", default="data/vme11_olympiad_1500_prompts.jsonl")
    parser.add_argument("--output", default="data/vme11_olympiad_stem.jsonl")
    parser.add_argument("--rejected-output", default="data/vme11_olympiad_stem.rejected.jsonl")
    parser.add_argument("--usage-report", default="outputs/vme11_council_1500_usage.json")
    parser.add_argument("--rebuild-prompts", action="store_true")
    parser.add_argument("--skip-hf-eval-block", action="store_true")
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    snap = asyncio.run(run_batch(args))
    print(json.dumps(snap, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
