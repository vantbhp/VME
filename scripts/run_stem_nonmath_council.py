"""Curate, Localize (GDPT 2018 / IUPAC), and Distill Non-Math STEM (Physics, Chemistry, Biology, CS).

Sources (100% permissive MIT / Apache-2.0, zero copyrighted textbooks, zero eval contamination):
  - `Hothan/OlympiadBench` (`OE_TO_physics_en_COMP`, Apache-2.0) — open-ended Olympiad Physics
  - `TIGER-Lab/MMLU-Pro` (`physics`, `chemistry`, `biology`, `computer science`, MIT) — 10-option hard STEM

Pipeline modes:
  1. `--mode localize`: Build 1,400 disjoint raw prompts (`470` Physics, `470` Chemistry, `230` Biology,
     `230` CS) and translate cleanly into natural Vietnamese GDPT 2018 (enforcing IUPAC Chemistry
     nomenclature) via Azure `DeepSeek-V4.1-Flash-1017` + `gpt-6.2-astra`.
  2. `--mode azure`: Run Azure `tien-ai` 6-Model Dual-Triad Cross-Family Council on the Azure shard
     (default 900 prompts: 300 Lý, 300 Hóa, 150 Sinh, 150 Tin).
  3. `--mode glm53`: Run FPT AI `GLM-5.3` on the disjoint GLM shard (default 500 prompts: 170 Lý,
     170 Hóa, 80 Sinh, 80 Tin) at configurable `--rpm` (default 35).
"""

from __future__ import annotations

import argparse
import asyncio
import json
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
from data_factory.cross_family_council import (
    DEFAULT_AZURE_ROOT,
    ModelDeployment,
    build_default_deployments,
    build_provider_request,
    load_cross_family_secrets,
    parse_provider_response,
)
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from scripts.run_council_1500_olympiad import (
    TRIAD_A,
    TRIAD_B,
    clean_extracted_answer,
    ensure_think_format,
    parse_provider_usage,
)
from scripts.run_glm53_olympiad_300 import (
    DEFAULT_ENDPOINT as GLM_ENDPOINT,
    DEFAULT_MODEL as GLM_MODEL,
    RateLimiter,
    _answers_match_strict_or_latex,
    load_glm_api_key,
)

_EN_FIG_RE = re.compile(
    r"(\[asy\]|\\includegraphics|figure\s+\d|shown\s+in\s+the\s+figure|shown\s+below|shown\s+above|diagram\s+below|diagram\s+above|graph\s+below|picture\s+below|in\s+the\s+image|attached\s+figure)",
    re.IGNORECASE,
)

# Pre-2018 Vietnamese chemistry spelling banned under GDPT 2018 IUPAC standard
_LEGACY_CHEM_RE = re.compile(
    r"\b(axit|bazơ|oxit|ancol|este|anđehit|xeton|natri|kali|canxi|magie|clorua|sunfat|sunfua|nitrat|cacbonat|photphat|hiđroxit|hiđrô|ôxi|nitơ|lưu huỳnh đioxit|cacbon đioxit)\b",
    re.IGNORECASE,
)

LETTERS = "ABCDEFGHIJ"

TRANSLATE_SYSTEM = {
    "vat_ly": (
        "Bạn là biên tập viên Vật lý GDPT 2018 Việt Nam. Hãy dịch chính xác đề bài Vật lý sau sang "
        "tiếng Việt tự nhiên, giữ nguyên mọi số liệu, công thức LaTeX, đơn vị SI và nhãn đáp án A., B., C., ... "
        "(nếu là trắc nghiệm). Tuyệt đối không giải bài, không thêm bình luận, không dùng ký tự Hán/CJK. "
        "Chỉ xuất duy nhất nội dung đề bài đã dịch."
    ),
    "hoa_hoc": (
        "Bạn là biên tập viên Hóa học GDPT 2018 Việt Nam. Hãy dịch chính xác đề bài Hóa học sau sang "
        "tiếng Việt tự nhiên. BẮT BUỘC dùng danh pháp hóa học chuẩn IUPAC tiếng Anh theo GDPT 2018 "
        "(giữ nguyên: acid, base, oxide, alkane, alkene, alcohol, ester, aldehyde, ketone, carboxylic acid, "
        "sodium, potassium, calcium, magnesium, chloride, sulfate, nitrate, carbonate, hydroxide, hydrogen, oxygen, nitrogen...). "
        "TUYỆT ĐỐI KHÔNG dùng tên cũ như axit, bazơ, oxit, ancol, este, natri, kali, canxi, magie, clorua, sunfat, nitrat, cacbonat, hiđroxit. "
        "Giữ nguyên công thức hóa học, LaTeX và nhãn A., B., C., ... Không giải bài, không thêm bình luận, 0 ký tự CJK."
    ),
    "sinh_hoc": (
        "Bạn là biên tập viên Sinh học GDPT 2018 Việt Nam. Hãy dịch chính xác đề bài Sinh học sau sang "
        "tiếng Việt tự nhiên, dùng chuẩn thuật ngữ Sinh học GDPT 2018 (DNA, RNA, mRNA, tRNA, ATP, enzyme, gene, allele...). "
        "Giữ nguyên số liệu, công thức và nhãn đáp án A., B., C., ... Không giải bài, không thêm bình luận, 0 ký tự CJK."
    ),
    "tin_hoc": (
        "Bạn là biên tập viên Tin học GDPT 2018 Việt Nam. Hãy dịch chính xác đề bài Khoa học máy tính / Thuật toán sau "
        "sang tiếng Việt tự nhiên, giữ nguyên đoạn mã nguồn, tên biến, ký hiệu Big-O, công thức toán học và nhãn A., B., C., ... "
        "Không giải bài, không thêm bình luận, 0 ký tự CJK."
    ),
}

SOLVE_SYSTEM = {
    "vat_ly": (
        "Bạn là giáo viên Vật lý trường chuyên Việt Nam (chương trình GDPT 2018). "
        "Hãy giải bài tập hoàn toàn bằng tiếng Việt chuẩn (0 ký tự Hán/CJK, không thêm khối JSON ở cuối). "
        "Luôn quy đổi rõ đơn vị hệ SI và tự kiểm tra thứ nguyên, độ lớn vật lý trong Phần 1. "
        "Trình bày súc tích, chặt chẽ (khoảng 220–650 từ) theo đúng 2 mục:\n"
        "Phần 1 - Phân tích: (Tóm tắt dữ kiện, đổi đơn vị SI, lập phương trình vật lý, tính toán và kiểm tra thứ nguyên)\n"
        "Phần 2 - Lời giải: (Trình bày lời giải mạch lạc, dễ hiểu cho học sinh)\n"
        "Đáp án: <chỉ ghi 1 chữ cái A-J nếu là trắc nghiệm, hoặc chỉ ghi giá trị/biểu thức số cuối cùng nếu là tự luận, không in đậm dấu **>"
    ),
    "hoa_hoc": (
        "Bạn là giáo viên Hóa học trường chuyên Việt Nam (chương trình GDPT 2018). "
        "Hãy giải bài tập hoàn toàn bằng tiếng Việt chuẩn (0 ký tự Hán/CJK, không thêm khối JSON ở cuối). "
        "BẮT BUỘC dùng danh pháp hóa học chuẩn IUPAC tiếng Anh theo GDPT 2018 (acid, base, oxide, alcohol, ester, "
        "sodium, potassium, calcium, magnesium, chloride, sulfate, nitrate, carbonate, hydroxide, hydrogen, oxygen, nitrogen...); "
        "TUYỆT ĐỐI CẤM dùng từ cũ (axit, bazơ, oxit, ancol, este, natri, kali, canxi, magie, clorua, sunfat, nitrat, cacbonat, hiđroxit). "
        "Trình bày súc tích, chặt chẽ (khoảng 220–650 từ) theo đúng 2 mục:\n"
        "Phần 1 - Phân tích: (Viết phương trình phản ứng cân bằng, bảo toàn mol/khối lượng/electron và kiểm tra lại kết quả)\n"
        "Phần 2 - Lời giải: (Trình bày lời giải rõ ràng, chuẩn IUPAC GDPT 2018 cho học sinh)\n"
        "Đáp án: <chỉ ghi 1 chữ cái A-J nếu là trắc nghiệm, hoặc giá trị rút gọn cuối cùng nếu là tự luận, không in đậm dấu **>"
    ),
    "sinh_hoc": (
        "Bạn là giáo viên Sinh học trường chuyên Việt Nam (chương trình GDPT 2018). "
        "Hãy giải bài tập hoàn toàn bằng tiếng Việt chuẩn (0 ký tự Hán/CJK, không thêm khối JSON ở cuối), "
        "dùng thuật ngữ chuẩn GDPT 2018 (DNA, RNA, gene, allele, enzyme, ATP...). "
        "Trình bày súc tích, chặt chẽ (khoảng 200–600 từ) theo đúng 2 mục:\n"
        "Phần 1 - Phân tích: (Phân tích cơ chế sinh học / quy luật di truyền / tính toán và loại trừ phương án nhiễu)\n"
        "Phần 2 - Lời giải: (Trình bày lời giải mạch lạc, khoa học cho học sinh)\n"
        "Đáp án: <chỉ ghi 1 chữ cái A-J nếu là trắc nghiệm, hoặc kết quả rút gọn cuối cùng, không in đậm dấu **>"
    ),
    "tin_hoc": (
        "Bạn là giáo viên Tin học / Khoa học máy tính trường chuyên Việt Nam (chương trình GDPT 2018). "
        "Hãy giải bài tập hoàn toàn bằng tiếng Việt chuẩn (0 ký tự Hán/CJK, không thêm khối JSON ở cuối). "
        "Trình bày súc tích, chặt chẽ (khoảng 220–650 từ) theo đúng 2 mục:\n"
        "Phần 1 - Phân tích: (Truy vết thuật toán / tính độ phức tạp Big-O / kiểm tra trường hợp biên và loại trừ phương án sai)\n"
        "Phần 2 - Lời giải: (Trình bày lời giải chuẩn xác, rõ ràng cho học sinh)\n"
        "Đáp án: <chỉ ghi 1 chữ cái A-J nếu là trắc nghiệm, hoặc kết quả rút gọn cuối cùng, không in đậm dấu **>"
    ),
}


def build_raw_nonmath_pool(
    *,
    n_phys_ob: int = 150,
    n_phys_mp: int = 320,
    n_chem_mp: int = 470,
    n_bio_mp: int = 230,
    n_cs_mp: int = 230,
    seed: int = 2026120899,
) -> list[dict[str, Any]]:
    """Curate 1,400 clean MIT/Apache-2.0 non-Math STEM prompts strictly disjoint from eval sets."""
    from datasets import load_dataset

    blocked, _ = load_blocked_eval_hashes(
        [Path(p) for p in DEFAULT_EVAL_BLOCK_FILES],
        include_hf_benchmarks=True,
    )
    seen = set(blocked)
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []

    # 1. OlympiadBench Physics (Apache-2.0, open-ended numerical/symbolic)
    ob = load_dataset("Hothan/OlympiadBench", "OE_TO_physics_en_COMP", split="train")
    ob_candidates: list[dict[str, Any]] = []
    for r in ob:
        if any(r.get(f"image_{i}") for i in range(1, 10)) or r.get("is_multiple_answer"):
            continue
        q = str(r.get("question") or "").strip()
        ctx = str(r.get("context") or "").strip()
        full_q = f"{ctx}\n\n{q}".strip() if ctx and ctx not in q else q
        fa = r.get("final_answer")
        ans = str(fa[0] if isinstance(fa, list) and fa else (fa or "")).strip()
        unit = str(r.get("unit") or "").strip()
        if not full_q or not ans or len(full_q) < 40 or len(full_q) > 1800:
            continue
        if _EN_FIG_RE.search(full_q) or detect_cjk_leakage(full_q):
            continue
        h = normalize_prompt_hash(full_q)
        if h in seen:
            continue
        seen.add(h)
        unit_hint = f" (đơn vị: {unit})" if unit and unit.lower() != "none" else ""
        ob_candidates.append(
            {
                "sample_id": f"vme11_stem_ob_phys_{r.get('id')}",
                "subject": "vat_ly",
                "task_type": "open_ended",
                "source": f"Hothan/OlympiadBench:{r.get('subfield') or 'physics'}",
                "license": "apache-2.0",
                "level": "Olympiad",
                "prompt_en": f"{full_q}\n\nYêu cầu: Tính và kết luận giá trị cuối cùng{unit_hint}.",
                "reference_answer": ans.strip("$").strip(),
                "unit": unit,
                "num_options": 0,
            }
        )
    rng.shuffle(ob_candidates)
    picked_ob = ob_candidates[:n_phys_ob]
    pool.extend(picked_ob)

    # 2. TIGER-Lab/MMLU-Pro (MIT, 10-option hard STEM)
    mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list[dict[str, Any]]] = {
        "physics": [],
        "chemistry": [],
        "biology": [],
        "computer science": [],
    }
    subj_map = {
        "physics": "vat_ly",
        "chemistry": "hoa_hoc",
        "biology": "sinh_hoc",
        "computer science": "tin_hoc",
    }
    for r in mp:
        cat = str(r.get("category") or "").lower()
        if cat not in by_cat:
            continue
        q = str(r.get("question") or "").strip()
        opts = r.get("options") or []
        ans_letter = str(r.get("answer") or "").strip().upper()
        if not q or len(opts) < 4 or len(opts) > 10 or ans_letter not in LETTERS[: len(opts)]:
            continue
        if len(q) < 25 or len(q) > 1600 or _EN_FIG_RE.search(q) or detect_cjk_leakage(q):
            continue
        opt_lines = "\n".join(f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(opts))
        full_en = f"{q}\n\n{opt_lines}"
        h = normalize_prompt_hash(full_en)
        if h in seen:
            continue
        seen.add(h)
        by_cat[cat].append(
            {
                "sample_id": f"vme11_stem_mp_{subj_map[cat]}_{r.get('question_id')}",
                "subject": subj_map[cat],
                "task_type": "mcq_10",
                "source": f"TIGER-Lab/MMLU-Pro:{cat}",
                "license": "mit",
                "level": "THPT-DaiHoc",
                "prompt_en": full_en,
                "reference_answer": ans_letter,
                "unit": "",
                "num_options": len(opts),
            }
        )

    quotas = {
        "physics": n_phys_mp,
        "chemistry": n_chem_mp,
        "biology": n_bio_mp,
        "computer science": n_cs_mp,
    }
    for cat, q_n in quotas.items():
        rng.shuffle(by_cat[cat])
        pool.extend(by_cat[cat][:q_n])

    rng.shuffle(pool)
    return pool


def extract_mcq_letter(raw_text: str, extracted: str, num_options: int) -> str:
    """Extract canonical option letter A..J for MCQ items."""
    valid = set(LETTERS[: max(4, num_options)])
    # Check explicit `Đáp án:` line first
    m_line = re.search(r"Đáp\s*án\s*:\s*[*`$\s\\(]*([A-J])(?:\b|[\.\)\s\*`$]|$)", raw_text, re.IGNORECASE)
    if m_line and m_line.group(1).upper() in valid:
        return m_line.group(1).upper()
    s = str(extracted or "").strip().upper()
    if len(s) == 1 and s in valid:
        return s
    m_head = re.match(r"^\(?([A-J])\)?(?:[\.\:\s]|$)", s)
    if m_head and m_head.group(1) in valid:
        return m_head.group(1)
    return ""


def check_stem_answer_match(item: dict[str, Any], raw_content: str) -> tuple[bool, str]:
    """Verify answer equivalence for both 10-option MCQ and OlympiadBench open-ended Physics."""
    task_type = item.get("task_type", "mcq_10")
    ref = str(item.get("reference_answer") or "").strip()
    raw_ans = extract_final_answer(raw_content)
    extracted = clean_extracted_answer(raw_ans)

    if task_type == "mcq_10":
        letter = extract_mcq_letter(raw_content, extracted, int(item.get("num_options") or 10))
        if not letter:
            return False, ""
        return letter == ref.upper(), letter

    # Open-ended Physics (numeric/symbolic, allow 1.5% tolerance for rounded physics constants like g=9.8 vs 9.81)
    if not extracted:
        return False, ""
    if _answers_match_strict_or_latex(extracted, clean_extracted_answer(ref)):
        return True, extracted
    # Physics numerical tolerance (up to 1.5% relative error for g/constants rounding)
    try:
        m_ext = re.search(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", extracted.replace(",", "."), re.IGNORECASE)
        m_ref = re.search(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", ref.replace(",", "."), re.IGNORECASE)
        if m_ext and m_ref:
            fx, fy = float(m_ext.group(0)), float(m_ref.group(0))
            if fy == 0.0:
                if abs(fx) <= 1e-4:
                    return True, extracted
            elif abs(fx - fy) / abs(fy) <= 0.015:
                return True, extracted
    except Exception:
        pass
    return False, extracted


def validate_stem_response(item: dict[str, Any], raw_content: str) -> tuple[bool, str, str, str]:
    """Validate response hygiene, GDPT 2018 IUPAC compliance, `<think>`, CJK=0, guardrail, and GT match."""
    gt_ok, extracted = check_stem_answer_match(item, raw_content)
    if not extracted:
        return False, "no_extracted_answer", "", ""
    formatted = ensure_think_format(raw_content, extracted)
    if "<think>" not in formatted or "</think>" not in formatted:
        return False, "missing_think", formatted, extracted
    if detect_cjk_leakage(formatted):
        return False, "cjk_leakage", formatted, extracted
    if item.get("subject") == "hoa_hoc" and _LEGACY_CHEM_RE.search(formatted):
        m = _LEGACY_CHEM_RE.search(formatted)
        return False, f"legacy_chem_term:{m.group(0).lower() if m else 'unknown'}", formatted, extracted
    g_res = validate_text(formatted)
    if not g_res.passed:
        return False, f"guardrail:{','.join(g_res.reasons)}", formatted, extracted
    if not gt_ok:
        return False, "gt_mismatch", formatted, extracted
    return True, "accepted", formatted, extracted


async def _call_azure_dep(
    client: httpx.AsyncClient,
    dep: ModelDeployment,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    max_retries: int = 3,
) -> dict[str, Any]:
    url, headers, payload = build_provider_request(
        dep,
        api_key=api_key,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    pt_tot = ct_tot = retries = 0
    last_err = ""
    for attempt in range(max_retries + 1):
        t0 = time.monotonic()
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=160.0)
            elapsed = time.monotonic() - t0
            if resp.status_code == 200:
                data = resp.json()
                pt, ct, _ = parse_provider_usage(dep.provider, data)
                pt_tot += pt
                ct_tot += ct
                text = parse_provider_response(dep.provider, data).strip()
                if text:
                    return {
                        "ok": True,
                        "text": text,
                        "latency_s": round(elapsed, 3),
                        "prompt_tokens": pt_tot,
                        "completion_tokens": ct_tot,
                        "retries": retries,
                        "error": None,
                    }
                last_err = "empty_text"
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"http_{resp.status_code}"
                if attempt < max_retries:
                    retries += 1
                    await asyncio.sleep(min(25.0, 2.0 * (2 ** attempt)))
                    continue
            else:
                last_err = f"http_{resp.status_code}:{resp.text[:140]}"
                break
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{str(exc)[:100]}"
            if attempt < max_retries:
                retries += 1
                await asyncio.sleep(min(15.0, 2.0 * (2 ** attempt)))
                continue
            break
    return {
        "ok": False,
        "text": "",
        "latency_s": 0.0,
        "prompt_tokens": pt_tot,
        "completion_tokens": ct_tot,
        "retries": retries,
        "error": last_err,
    }


async def run_localize(args: argparse.Namespace) -> None:
    raw_path = Path(args.raw_file)
    vi_path = Path(args.vi_file)

    if raw_path.exists() and not args.rebuild_raw:
        raw_items = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        print("[LOCALIZE] Curating 1,400 clean MIT/Apache-2.0 STEM items...", flush=True)
        raw_items = build_raw_nonmath_pool(
            n_phys_ob=args.n_phys_ob,
            n_phys_mp=args.n_phys_mp,
            n_chem_mp=args.n_chem_mp,
            n_bio_mp=args.n_bio_mp,
            n_cs_mp=args.n_cs_mp,
            seed=args.seed,
        )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_items) + "\n", encoding="utf-8")
        print(f"[LOCALIZE] Saved {len(raw_items)} raw items: {dict(Counter(r['subject'] for r in raw_items))}", flush=True)

    done_ids: set[str] = set()
    if vi_path.exists():
        for l in vi_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done_ids.add(json.loads(l)["sample_id"])

    todo = [r for r in raw_items if r["sample_id"] not in done_ids]
    print(f"[LOCALIZE] Total={len(raw_items)} | Done={len(done_ids)} | Todo={len(todo)}", flush=True)
    if not todo:
        return

    secrets = load_cross_family_secrets()
    api_key = secrets.get("TEACHER_1_API_KEY") or secrets.get("AZURE_API_KEY") or ""
    assert api_key, "Missing TEACHER_1_API_KEY / AZURE_API_KEY"
    deps_map = build_default_deployments(DEFAULT_AZURE_ROOT)
    translators = [deps_map["DeepSeek-V4.1-Flash-1017"], deps_map["gpt-6.2-astra"]]

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    done_cnt = 0
    ok_cnt = 0
    tok_tot = 0
    t0 = time.monotonic()

    async with httpx.AsyncClient() as client:
        async def translate_one(idx: int, item: dict[str, Any]) -> None:
            nonlocal done_cnt, ok_cnt, tok_tot
            dep = translators[idx % len(translators)]
            sys_p = TRANSLATE_SYSTEM[item["subject"]]
            async with sem:
                res = await _call_azure_dep(
                    client, dep, api_key, sys_p, item["prompt_en"], max_tokens=2048, temperature=0.1
                )
                vi_text = res["text"].strip() if res["ok"] else ""
                # Hygiene check on translation: 0 CJK, preserves options if MCQ, no legacy chem terms
                valid_tr = bool(vi_text) and not detect_cjk_leakage(vi_text)
                if valid_tr and item["task_type"] == "mcq_10":
                    if "A." not in vi_text or "B." not in vi_text:
                        valid_tr = False
                if valid_tr and item["subject"] == "hoa_hoc" and _LEGACY_CHEM_RE.search(vi_text):
                    # Fallback retry once on gpt-6.2-astra with stronger IUPAC reminder
                    res2 = await _call_azure_dep(
                        client,
                        deps_map["gpt-6.2-astra"],
                        api_key,
                        sys_p,
                        "LƯU Ý QUAN TRỌNG: Phải giữ nguyên tên IUPAC tiếng Anh (acid, base, oxide, sodium, chloride, sulfate...), KHÔNG dịch sang axit/bazơ/oxit/natri.\n\n" + item["prompt_en"],
                        max_tokens=2048,
                        temperature=0.05,
                    )
                    if res2["ok"] and res2["text"] and not detect_cjk_leakage(res2["text"]) and not _LEGACY_CHEM_RE.search(res2["text"]):
                        vi_text = res2["text"].strip()
                    else:
                        valid_tr = False

                async with lock:
                    done_cnt += 1
                    tok_tot += res["prompt_tokens"] + res["completion_tokens"]
                    if valid_tr:
                        ok_cnt += 1
                        out_rec = dict(item)
                        out_rec["prompt"] = vi_text
                        with vi_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    if done_cnt % 100 == 0 or done_cnt == len(todo):
                        print(
                            f"[LOCALIZE] {done_cnt}/{len(todo)} | ok={ok_cnt} | tok={tok_tot:,} | {time.monotonic()-t0:.0f}s",
                            flush=True,
                        )

        await asyncio.gather(*(translate_one(i, it) for i, it in enumerate(todo)))

    # Split localized file into disjoint Azure (900) and GLM-5.3 (rest, ~500) shards balanced by subject
    all_vi = [json.loads(l) for l in vi_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for r in all_vi:
        by_subj.setdefault(r["subject"], []).append(r)
    azure_quotas = {"vat_ly": 300, "hoa_hoc": 300, "sinh_hoc": 150, "tin_hoc": 150}
    az_shard: list[dict[str, Any]] = []
    glm_shard: list[dict[str, Any]] = []
    for subj, rows in by_subj.items():
        q = azure_quotas.get(subj, len(rows) // 2)
        az_shard.extend(rows[:q])
        glm_shard.extend(rows[q:])
    rng = random.Random(args.seed + 1)
    rng.shuffle(az_shard)
    rng.shuffle(glm_shard)
    Path(args.azure_prompts).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in az_shard) + "\n", encoding="utf-8")
    Path(args.glm_prompts).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in glm_shard) + "\n", encoding="utf-8")
    print(
        f"[LOCALIZE DONE] Total VI={len(all_vi)} | Azure shard={len(az_shard)} {dict(Counter(r['subject'] for r in az_shard))} "
        f"| GLM shard={len(glm_shard)} {dict(Counter(r['subject'] for r in glm_shard))}",
        flush=True,
    )


async def run_azure_council(args: argparse.Namespace) -> None:
    prompts = [json.loads(l) for l in Path(args.azure_prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path = Path(args.azure_out)
    rej_path = Path(args.azure_rejected)
    usage_path = Path(args.azure_usage)

    done_ids: set[str] = set()
    for p in (out_path, rej_path):
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    done_ids.add(json.loads(l)["sample_id"])

    todo = [r for r in prompts if r["sample_id"] not in done_ids]
    print(f"[AZURE STEM] Total={len(prompts)} | Done={len(done_ids)} | Todo={len(todo)}", flush=True)

    secrets = load_cross_family_secrets()
    api_key = secrets.get("TEACHER_1_API_KEY") or secrets.get("AZURE_API_KEY") or ""
    assert api_key, "Missing TEACHER_1_API_KEY / AZURE_API_KEY"
    deps_map = build_default_deployments(DEFAULT_AZURE_ROOT)

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    t_start = time.monotonic()

    per_model: dict[str, dict[str, int]] = {
        name: {"calls": 0, "ok": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0}
        for name in (TRIAD_A + TRIAD_B)
    }
    stats = {
        "processed": 0,
        "accepted": 0,
        "rejected": 0,
        "by_subject_acc": Counter(),
        "by_subject_tot": Counter(),
        "outcomes": Counter(),
    }

    def save_usage() -> None:
        tot_pt = sum(v["prompt_tokens"] for v in per_model.values())
        tot_ct = sum(v["completion_tokens"] for v in per_model.values())
        snap = {
            "engine": "azure_6model_dual_triad_stem_nonmath",
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "processed": stats["processed"],
            "accepted": stats["accepted"],
            "rejected": stats["rejected"],
            "acceptance_rate": round(stats["accepted"] / max(1, stats["processed"]), 4),
            "by_subject_acc": dict(stats["by_subject_acc"]),
            "by_subject_tot": dict(stats["by_subject_tot"]),
            "outcomes": dict(stats["outcomes"]),
            "total_prompt_tokens": tot_pt,
            "total_completion_tokens": tot_ct,
            "total_tokens": tot_pt + tot_ct,
            "per_model": per_model,
        }
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    async with httpx.AsyncClient() as client:
        async def solve_one(idx: int, item: dict[str, Any]) -> None:
            triad_names = TRIAD_A if idx % 2 == 0 else TRIAD_B
            sys_p = SOLVE_SYSTEM[item["subject"]]
            async with sem:
                calls = await asyncio.gather(
                    *(
                        _call_azure_dep(
                            client, deps_map[name], api_key, sys_p, item["prompt"], max_tokens=4096, temperature=0.2
                        )
                        for name in triad_names
                    )
                )
                valid_gt_candidates: list[tuple[str, str, str, str]] = []  # (model_name, family, formatted, extracted)
                all_answers: list[str] = []
                fail_reasons: list[str] = []
                for name, res in zip(triad_names, calls):
                    async with lock:
                        per_model[name]["calls"] += 1
                        per_model[name]["prompt_tokens"] += res["prompt_tokens"]
                        per_model[name]["completion_tokens"] += res["completion_tokens"]
                        per_model[name]["retries"] += res["retries"]
                        if res["ok"]:
                            per_model[name]["ok"] += 1
                    if not res["ok"]:
                        fail_reasons.append(f"{name}:{res['error']}")
                        continue
                    ok, reason, formatted, extracted = validate_stem_response(item, res["text"])
                    if extracted:
                        all_answers.append(extracted)
                    if ok:
                        valid_gt_candidates.append((name, deps_map[name].family, formatted, extracted))
                    else:
                        fail_reasons.append(f"{name}:{reason}")

                # Accept if >= 2 cross-family teachers agree with GT (strict 2/3 consensus)
                # OR for OlympiadBench open-ended Physics if >=1 teacher matches exact GT & passes all hygiene
                min_votes = 1 if item["task_type"] == "open_ended" else 2
                async with lock:
                    stats["processed"] += 1
                    stats["by_subject_tot"][item["subject"]] += 1
                    if len(valid_gt_candidates) >= min_votes:
                        # Prefer teacher with richest clean Vietnamese explanation (median-to-long, not truncated)
                        valid_gt_candidates.sort(key=lambda x: len(x[2]), reverse=True)
                        win_name, win_fam, win_resp, win_ans = valid_gt_candidates[0]
                        rec = {
                            "id": item["sample_id"],
                            "sample_id": item["sample_id"],
                            "subject": item["subject"],
                            "source": f"vme11_azure_stem_council:{item['source']}",
                            "license": item.get("license", "mit"),
                            "level": item.get("level", "THPT-DaiHoc"),
                            "output_mode": "tutor",
                            "prompt": item["prompt"],
                            "response": win_resp,
                            "winning_answer": win_ans,
                            "reference_answer": item["reference_answer"],
                            "matches_reference_gt": True,
                            "votes_for_winner": len(valid_gt_candidates),
                            "total_valid_teachers": len(all_answers),
                            "winning_teacher": win_name,
                            "winning_family": win_fam,
                        }
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        stats["accepted"] += 1
                        stats["by_subject_acc"][item["subject"]] += 1
                        stats["outcomes"]["accepted"] += 1
                    else:
                        stats["rejected"] += 1
                        stats["outcomes"]["rejected_insufficient_consensus"] += 1
                        rej = {
                            "sample_id": item["sample_id"],
                            "subject": item["subject"],
                            "reference_answer": item["reference_answer"],
                            "votes": len(valid_gt_candidates),
                            "fail_reasons": fail_reasons,
                        }
                        with rej_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rej, ensure_ascii=False) + "\n")

                    if stats["processed"] % 25 == 0 or stats["processed"] == len(todo):
                        save_usage()
                        rate = 100.0 * stats["accepted"] / max(1, stats["processed"])
                        tot_tok = sum(v["prompt_tokens"] + v["completion_tokens"] for v in per_model.values())
                        print(
                            f"[AZURE STEM] {stats['processed']}/{len(todo)} | acc={stats['accepted']} ({rate:.1f}%) "
                            f"| by_subj={dict(stats['by_subject_acc'])} | tok={tot_tok:,} | {time.monotonic()-t_start:.0f}s",
                            flush=True,
                        )

        await asyncio.gather(*(solve_one(i, it) for i, it in enumerate(todo)))
    save_usage()
    print("[AZURE STEM DONE]", usage_path, flush=True)


async def run_glm53_stem(args: argparse.Namespace) -> None:
    api_key = load_glm_api_key()
    prompts = [json.loads(l) for l in Path(args.glm_prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path = Path(args.glm_out)
    rej_path = Path(args.glm_rejected)
    usage_path = Path(args.glm_usage)

    done_ids: set[str] = set()
    for p in (out_path, rej_path):
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    done_ids.add(json.loads(l)["sample_id"])

    todo = [r for r in prompts if r["sample_id"] not in done_ids]
    print(f"[GLM53 STEM] Total={len(prompts)} | Done={len(done_ids)} | Todo={len(todo)} | RPM={args.rpm}", flush=True)

    limiter = RateLimiter(args.rpm)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    t_start = time.monotonic()

    stats = {
        "processed": 0,
        "accepted": 0,
        "rejected": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "retries": 0,
        "by_subject_acc": Counter(),
        "by_subject_tot": Counter(),
        "outcomes": Counter(),
        "latencies_s": [],
    }

    def save_usage() -> None:
        lats = stats["latencies_s"]
        snap = {
            "engine": "fpt_glm_5.3_stem_nonmath",
            "rpm_cap": args.rpm,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "processed": stats["processed"],
            "accepted": stats["accepted"],
            "rejected": stats["rejected"],
            "acceptance_rate": round(stats["accepted"] / max(1, stats["processed"]), 4),
            "by_subject_acc": dict(stats["by_subject_acc"]),
            "by_subject_tot": dict(stats["by_subject_tot"]),
            "outcomes": dict(stats["outcomes"]),
            "prompt_tokens": stats["prompt_tokens"],
            "completion_tokens": stats["completion_tokens"],
            "reasoning_tokens": stats["reasoning_tokens"],
            "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"],
            "retries": stats["retries"],
            "latency_avg_s": round(statistics.mean(lats), 2) if lats else 0.0,
        }
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async with httpx.AsyncClient() as client:
        async def solve_one(item: dict[str, Any]) -> None:
            sys_p = SOLVE_SYSTEM[item["subject"]]
            payload = {
                "model": GLM_MODEL,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": item["prompt"]},
                ],
                "temperature": 0.2,
                "max_tokens": args.max_tokens,
            }
            async with sem:
                pt_tot = ct_tot = rt_tot = retries = 0
                content = ""
                err = ""
                lat = 0.0
                for attempt in range(4):
                    await limiter.acquire()
                    t0 = time.monotonic()
                    try:
                        resp = await client.post(GLM_ENDPOINT, headers=headers, json=payload, timeout=180.0)
                        lat = time.monotonic() - t0
                        if resp.status_code == 200:
                            data = resp.json()
                            u = data.get("usage") or {}
                            pt_tot += int(u.get("prompt_tokens") or 0)
                            ct_tot += int(u.get("completion_tokens") or 0)
                            rt_tot += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                            content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                            if content:
                                break
                            err = "empty_content"
                        elif resp.status_code in (429, 500, 502, 503, 504):
                            err = f"http_{resp.status_code}"
                            if attempt < 3:
                                retries += 1
                                await asyncio.sleep(min(25.0, 2.5 * (2 ** attempt)))
                                continue
                        else:
                            err = f"http_{resp.status_code}"
                            break
                    except Exception as exc:
                        err = type(exc).__name__
                        if attempt < 3:
                            retries += 1
                            await asyncio.sleep(min(15.0, 2.0 * (2 ** attempt)))
                            continue
                        break

                async with lock:
                    stats["processed"] += 1
                    stats["by_subject_tot"][item["subject"]] += 1
                    stats["prompt_tokens"] += pt_tot
                    stats["completion_tokens"] += ct_tot
                    stats["reasoning_tokens"] += rt_tot
                    stats["retries"] += retries
                    if lat > 0:
                        stats["latencies_s"].append(lat)

                    if not content:
                        stats["rejected"] += 1
                        stats["outcomes"][f"api_error:{err}"] += 1
                        with rej_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"sample_id": item["sample_id"], "subject": item["subject"], "reason": f"api_error:{err}"}, ensure_ascii=False) + "\n")
                    else:
                        ok, reason, formatted, extracted = validate_stem_response(item, content)
                        stats["outcomes"][reason] += 1
                        if ok:
                            rec = {
                                "id": item["sample_id"],
                                "sample_id": item["sample_id"],
                                "subject": item["subject"],
                                "source": f"vme11_fpt_glm53_stem:{item['source']}",
                                "license": item.get("license", "mit"),
                                "level": item.get("level", "THPT-DaiHoc"),
                                "output_mode": "tutor",
                                "prompt": item["prompt"],
                                "response": formatted,
                                "winning_answer": extracted,
                                "reference_answer": item["reference_answer"],
                                "matches_reference_gt": True,
                                "votes_for_winner": 1,
                                "total_valid_teachers": 1,
                                "winning_teacher": "fpt-glm-5.3-stem",
                                "winning_family": "zhipu",
                            }
                            with out_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            stats["accepted"] += 1
                            stats["by_subject_acc"][item["subject"]] += 1
                        else:
                            stats["rejected"] += 1
                            with rej_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps({"sample_id": item["sample_id"], "subject": item["subject"], "reason": reason, "ext": extracted, "ref": item["reference_answer"]}, ensure_ascii=False) + "\n")

                    if stats["processed"] % 25 == 0 or stats["processed"] == len(todo):
                        save_usage()
                        rate = 100.0 * stats["accepted"] / max(1, stats["processed"])
                        print(
                            f"[GLM53 STEM] {stats['processed']}/{len(todo)} | acc={stats['accepted']} ({rate:.1f}%) "
                            f"| by_subj={dict(stats['by_subject_acc'])} | tok={stats['prompt_tokens']+stats['completion_tokens']:,} "
                            f"| retries={stats['retries']} | {time.monotonic()-t_start:.0f}s",
                            flush=True,
                        )

        await asyncio.gather(*(solve_one(it) for it in todo))
    save_usage()
    print("[GLM53 STEM DONE]", usage_path, flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Non-Math STEM (Physics/Chemistry/Biology/CS) GDPT 2018 Pipeline")
    ap.add_argument("--mode", choices=["localize", "azure", "glm53"], required=True)
    ap.add_argument("--n-phys-ob", type=int, default=150)
    ap.add_argument("--n-phys-mp", type=int, default=430)
    ap.add_argument("--n-chem-mp", type=int, default=470)
    ap.add_argument("--n-bio-mp", type=int, default=230)
    ap.add_argument("--n-cs-mp", type=int, default=230)
    ap.add_argument("--seed", type=int, default=2026120899)
    ap.add_argument("--concurrency", type=int, default=14)
    ap.add_argument("--rpm", type=float, default=35.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--rebuild-raw", action="store_true")
    ap.add_argument("--raw-file", default="data/vme11_stem_nonmath_1400_raw.jsonl")
    ap.add_argument("--vi-file", default="data/vme11_stem_nonmath_1400_vi.jsonl")
    ap.add_argument("--azure-prompts", default="data/vme11_stem_nonmath_azure_900_prompts.jsonl")
    ap.add_argument("--azure-out", default="data/vme11_stem_nonmath_azure_out.jsonl")
    ap.add_argument("--azure-rejected", default="data/vme11_stem_nonmath_azure_rejected.jsonl")
    ap.add_argument("--azure-usage", default="outputs/vme11_stem_nonmath_azure_usage.json")
    ap.add_argument("--glm-prompts", default="data/vme11_stem_nonmath_glm53_500_prompts.jsonl")
    ap.add_argument("--glm-out", default="data/vme11_stem_nonmath_glm53_out.jsonl")
    ap.add_argument("--glm-rejected", default="data/vme11_stem_nonmath_glm53_rejected.jsonl")
    ap.add_argument("--glm-usage", default="outputs/vme11_stem_nonmath_glm53_usage.json")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.mode == "localize":
        asyncio.run(run_localize(a))
    elif a.mode == "azure":
        asyncio.run(run_azure_council(a))
    elif a.mode == "glm53":
        asyncio.run(run_glm53_stem(a))
