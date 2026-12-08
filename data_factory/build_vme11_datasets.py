"""Assemble VME-1.1 Training Datasets (SFT + Core-RPO + GRPO) with Gemma-4 Native Formatting.

Targets Locked Scale:
  - Stage 1 SFT: 16,000–20,000 examples (default 18,000) formatted with `architecture.prompt_format`
    Gemma-4 native `<start_of_turn>` / `<end_of_turn>` tokens, automatic stripping of legacy
    `RubricJSONSchema` blocks on `output_mode="tutor"` rows (0% unexpected trailing JSON), and
    ~5% explicit `output_mode="json_rubric"` pairs.
  - Stage 3 Core-RPO: ~3,500 `(prompt, chosen, rejected)` preference pairs covering STEM Socratic,
    Missing-RAG abstention, Territorial Sovereignty & 34-Province Reform, Direct/Indirect Prompt
    Injection resistance, and K-12 Child Safety.
  - Stage 2 GRPO: ~5,000 verifiable prompts with canonical `ground_truth`.

Strict Anti-Contamination Guarantees:
  - SHA-256 normalized prompt blocking across:
      * `data/eval_heldout_50.jsonl`
      * `eval/vn_edu_security_eval.jsonl`
      * `eval/ams_olympiad_eval.jsonl`
      * `tridm/VMLU` (`validation` & `test` splits when accessible)
      * `anvo25/vmmu` (`random_subset_vqa` split when accessible)
  - Zero copyrighted NXBGDVN PDFs/text; 100% Apache-2.0 / MIT / CC-BY compliant sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from architecture.prompt_format import (
    format_gemma4_native_prompt,
    format_training_example,
    strip_trailing_rubric_json,
)
from data_factory.build_stage1_sft_corpus import (
    _SOCIAL_EXCLUDE_RE,
    _clean_en_latex_artifacts,
    _format_as_direct,
    _format_as_think,
    _is_clean_vietnamese_math,
)
from data_factory.council_3_teachers import extract_final_answer, extract_json_rubric
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text

_FIGURE_DEPENDENT_RE = re.compile(
    r"(hình\s+vẽ|hình\s+bên|quan\s+sát\s+hình|nhìn\s+vào\s+hình|bảng\s+dưới\s+đây|biểu\s+đồ\s+sau)",
    re.IGNORECASE,
)
_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

DEFAULT_COUNCIL_FILES = [
    "data/vme1_all_6waves_5288_consensus.jsonl",
    "data/stage1_seed50_consensus.jsonl",
    "data/stage1_wave2_500_consensus.jsonl",
    "data/stage1_wave3_897_consensus.jsonl",
    "data/stage3_wave4_2000_consensus.jsonl",
    "data/stage3_wave5_chuyen_dgnl_consensus.jsonl",
    "data/stage3_wave6_intl_vi_consensus.jsonl",
    "data/vme11_olympiad_stem.jsonl",
    "data/vme11_antigravity_300_out.jsonl",
    "data/vme11_glm53_600_verified.jsonl",
    "data/vme11_gemini_carbon_500_out.jsonl",
    "data/vme11_gemini_neon_300_out.jsonl",
    "data/vme11_stem_nonmath_verified.jsonl",
    "data/vme11_special_ed_500_verified.jsonl",
    "data/vme11_identity_ifeval_sft.jsonl",
    "data/vme11_rubric_on_demand.jsonl",
]
DEFAULT_RAG_FILES = [
    "data/vme11_rag_grounded.jsonl",
    "data/vme11_social_neon_1000_out.jsonl",
]
DEFAULT_VISION_FILES = ["data/vme11_vision_train/train.jsonl"]
DEFAULT_RPO_FILES = [
    "data/vme11_security_rpo.jsonl",
    "data/stage2_rpo_core_pairs.jsonl",
    "data/stage2_dpo_pairs.jsonl",
]
DEFAULT_EVAL_BLOCK_FILES = [
    "data/eval_heldout_50.jsonl",
    "eval/vn_edu_security_eval.jsonl",
    "eval/ams_olympiad_eval.jsonl",
    "eval/vn_stem_vision_eval/eval.jsonl",
]


def normalize_prompt_hash(text: str) -> str:
    """Compute canonical SHA-256 hash over whitespace-collapsed lowercase prompt text."""
    norm = re.sub(r"\s+", " ", str(text).strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_blocked_eval_hashes(
    eval_files: list[Path],
    *,
    include_hf_benchmarks: bool = True,
) -> tuple[set[str], dict[str, int]]:
    """Collect SHA-256 prompt hashes from all local held-out suites plus VMLU & VMMU."""
    blocked: set[str] = set()
    counts: dict[str, int] = {}

    for p in eval_files:
        if not p.exists():
            counts[str(p)] = 0
            continue
        before = len(blocked)
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                for key in ("prompt", "question", "question_vi", "vn_prompt"):
                    val = rec.get(key)
                    if val and str(val).strip():
                        blocked.add(normalize_prompt_hash(str(val)))
        counts[str(p)] = len(blocked) - before

    if include_hf_benchmarks:
        try:
            from datasets import Image, load_dataset

            for split in ("validation", "test"):
                try:
                    ds = load_dataset("tridm/VMLU", split=split)
                    before = len(blocked)
                    for row in ds:
                        q = str(row.get("question") or "").strip()
                        if q:
                            blocked.add(normalize_prompt_hash(q))
                    counts[f"tridm/VMLU:{split}"] = len(blocked) - before
                except Exception:
                    counts[f"tridm/VMLU:{split}"] = 0

            try:
                ds_vmmu = load_dataset("anvo25/vmmu", split="random_subset_vqa")
                if "image" in ds_vmmu.column_names:
                    ds_vmmu = ds_vmmu.cast_column("image", Image(decode=False))
                before = len(blocked)
                for row in ds_vmmu:
                    for key in ("vn_prompt", "question", "prompt", "question_vi"):
                        val = row.get(key)
                        if val and str(val).strip():
                            blocked.add(normalize_prompt_hash(str(val)))
                counts["anvo25/vmmu:random_subset_vqa"] = len(blocked) - before
            except Exception:
                counts["anvo25/vmmu:random_subset_vqa"] = 0
        except Exception:
            pass

    return blocked, counts


def _clean_sft_entry(
    *,
    sample_id: str,
    source: str,
    license_name: str,
    subject: str,
    prompt: str,
    response: str,
    rag_context: str = "",
    output_mode: str = "tutor",
    mix_bucket: str = "think_reasoning",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Format a single verified SFT record using Gemma-4 native chat tokens."""
    mode = "json_rubric" if output_mode == "json_rubric" else "tutor"
    clean_resp = strip_trailing_rubric_json(response) if mode == "tutor" else response.strip()
    prefix, full_text = format_training_example(
        prompt,
        clean_resp,
        rag_context=rag_context if rag_context else None,
        output_mode=mode,  # type: ignore[arg-type]
    )
    rec: dict[str, Any] = {
        "id": sample_id,
        "source": source,
        "license": license_name,
        "subject": subject,
        "output_mode": mode,
        "mix_bucket": mix_bucket,
        "prompt": prompt.strip(),
        "rag_context": rag_context.strip(),
        "response": clean_resp,
        "prompt_prefix": prefix,
        "text": full_text,
    }
    if extra:
        rec.update(extra)
    return rec


def _has_unexpected_trailing_rubric(text: str) -> bool:
    return '"rubric_score_max"' in text and '"final_answer"' in text


def _load_local_sft_pools(
    *,
    council_files: list[Path],
    rag_files: list[Path],
    vision_files: list[Path],
    seen_hashes: set[str],
    rejected_stats: Counter[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    think_pool: list[dict[str, Any]] = []
    rubric_pool: list[dict[str, Any]] = []
    rag_pool: list[dict[str, Any]] = []
    vision_pool: list[dict[str, Any]] = []

    for cf in council_files:
        if not cf.exists():
            continue
        with cf.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                prompt = str(rec.get("prompt", "")).strip()
                resp = str(rec.get("response", "")).strip()
                subj = str(rec.get("subject", "toan"))
                rag_ctx = str(rec.get("rag_context", "")).strip()
                if not prompt or not resp:
                    continue
                h = normalize_prompt_hash(prompt)
                if h in seen_hashes:
                    rejected_stats["dup_or_eval_leak"] += 1
                    continue
                if detect_cjk_leakage(prompt) or detect_cjk_leakage(resp):
                    rejected_stats["cjk_leak"] += 1
                    continue
                g_res = validate_text(resp, prompt=prompt, subject=subj, rag_context=rag_ctx, require_rag_for_social=bool(rag_ctx))
                if not g_res.passed:
                    rejected_stats["council_guardrail"] += 1
                    continue
                seen_hashes.add(h)

                explicit_mode = str(rec.get("output_mode", "")).strip()
                rubric_obj, _ = extract_json_rubric(resp)
                if explicit_mode == "json_rubric" and rubric_obj is not None:
                    rubric_pool.append(
                        _clean_sft_entry(
                            sample_id=str(rec.get("id") or f"rubric-{cf.stem}-{idx}"),
                            source="vme_council_rubric",
                            license_name="apache-2.0",
                            subject=subj,
                            prompt=prompt,
                            response=resp,
                            rag_context=rag_ctx,
                            output_mode="json_rubric",
                            mix_bucket="rubric_on_demand",
                        )
                    )
                else:
                    # Strip legacy trailing RubricJSONSchema block on tutor rows!
                    cleaned_resp = strip_trailing_rubric_json(resp)
                    if len(cleaned_resp) < 20:
                        rejected_stats["empty_after_rubric_strip"] += 1
                        continue
                    think_pool.append(
                        _clean_sft_entry(
                            sample_id=str(rec.get("id") or f"council-{cf.stem}-{idx}"),
                            source="vme_council_tutor",
                            license_name="apache-2.0",
                            subject=subj,
                            prompt=prompt,
                            response=cleaned_resp,
                            rag_context=rag_ctx,
                            output_mode="tutor",
                            mix_bucket="think_reasoning" if "<think>" in cleaned_resp else "direct_concise",
                        )
                    )
                    # Also keep a small fraction (1 in 12) as explicit json_rubric on-demand training if valid
                    if rubric_obj is not None and len(rubric_pool) < 900 and (idx % 12 == 0):
                        rubric_pool.append(
                            _clean_sft_entry(
                                sample_id=f"rubric-ondemand-{cf.stem}-{idx}",
                                source="vme_council_rubric",
                                license_name="apache-2.0",
                                subject=subj,
                                prompt=prompt,
                                response=resp,
                                rag_context=rag_ctx,
                                output_mode="json_rubric",
                                mix_bucket="rubric_on_demand",
                            )
                        )

    for rf in rag_files:
        if not rf.exists():
            continue
        with rf.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                prompt = str(rec.get("prompt", "")).strip()
                resp = strip_trailing_rubric_json(str(rec.get("response", "")).strip())
                rag_ctx = str(rec.get("rag_context", "")).strip()
                subj = str(rec.get("subject", "dia_ly"))
                if not prompt or not resp:
                    continue
                h = normalize_prompt_hash(prompt)
                if h in seen_hashes:
                    continue
                g_res = validate_text(resp, prompt=prompt, subject=subj, rag_context=rag_ctx, require_rag_for_social=True)
                if not g_res.passed:
                    rejected_stats["rag_guardrail"] += 1
                    continue
                seen_hashes.add(h)
                rag_pool.append(
                    _clean_sft_entry(
                        sample_id=str(rec.get("id") or f"rag-{idx}"),
                        source="vme11_rag_grounded",
                        license_name="apache-2.0",
                        subject=subj,
                        prompt=prompt,
                        response=resp,
                        rag_context=rag_ctx,
                        output_mode="tutor",
                        mix_bucket="rag_grounded",
                    )
                )

    for vf in vision_files:
        if not vf.exists():
            continue
        with vf.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                prompt = str(rec.get("prompt", "")).strip()
                resp = strip_trailing_rubric_json(str(rec.get("response", "")).strip())
                subj = str(rec.get("subject", "toan"))
                if not prompt or not resp or detect_cjk_leakage(resp):
                    continue
                h = normalize_prompt_hash(prompt)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                vision_pool.append(
                    _clean_sft_entry(
                        sample_id=str(rec.get("id") or f"vis-{idx}"),
                        source="vme11_synthetic_vision",
                        license_name="apache-2.0",
                        subject=subj,
                        prompt=prompt,
                        response=resp,
                        output_mode="tutor",
                        mix_bucket="vision_synthetic",
                        extra={"image_path": rec.get("image_path", "")},
                    )
                )

    return think_pool, rubric_pool, rag_pool, vision_pool


def _load_hf_sft_and_grpo_sources(
    *,
    sft_needed_think: int,
    sft_needed_direct: int,
    sft_needed_replay: int,
    seen_hashes: set[str],
    blocked_hashes: set[str],
    rejected_stats: Counter[str],
    grpo_candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    from datasets import load_dataset

    think_hf: list[dict[str, Any]] = []
    direct_hf: list[dict[str, Any]] = []
    replay_hf: list[dict[str, Any]] = []
    src_counts: Counter[str] = Counter()

    # 1. `ura-hcmut/Vietnamese-MATH` (MIT, train splits ONLY!)
    hcmut_configs = [
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    ]
    for cfg in hcmut_configs:
        try:
            ds = load_dataset("ura-hcmut/Vietnamese-MATH", cfg, split="train")
        except Exception:
            continue
        for idx, row in enumerate(ds):
            prompt = _clean_en_latex_artifacts(str(row.get("problem_vi") or ""))
            sol = _clean_en_latex_artifacts(str(row.get("solution_vi") or ""))
            gt = str(row.get("answer") or extract_final_answer(sol)).strip()
            h = normalize_prompt_hash(prompt)
            if h in blocked_hashes:
                rejected_stats["eval_contamination_blocked"] += 1
                continue
            if h in seen_hashes:
                rejected_stats["dup"] += 1
                continue
            if not _is_clean_vietnamese_math(prompt, sol):
                rejected_stats["hcmut_hygiene"] += 1
                continue
            seen_hashes.add(h)
            resp = strip_trailing_rubric_json(_format_as_think(sol, final_ans=gt))
            think_hf.append(
                _clean_sft_entry(
                    sample_id=f"hcmut-{cfg}-{idx}",
                    source="ura-hcmut/Vietnamese-MATH",
                    license_name="mit",
                    subject="toan",
                    prompt=prompt,
                    response=resp,
                    output_mode="tutor",
                    mix_bucket="think_reasoning",
                )
            )
            src_counts["ura-hcmut/Vietnamese-MATH"] += 1
            if gt:
                grpo_candidates.append(
                    {
                        "id": f"grpo-hcmut-{cfg}-{idx}",
                        "source": "ura-hcmut/Vietnamese-MATH",
                        "subject": "toan",
                        "difficulty": str(row.get("level", "olympiad_math")),
                        "ground_truth": gt,
                        "prompt": prompt,
                        "rag_context": "",
                        "output_mode": "tutor",
                    }
                )

    # 2. `Bacon935/MathNet` (Vietnamese / VN Olympiad rows without broken images)
    try:
        mathnet_ds = load_dataset("Bacon935/MathNet", split="train", streaming=True)
        added_mn = 0
        for idx, row in enumerate(mathnet_ds):
            if added_mn >= 1500:
                break
            if row.get("images"):
                continue
            lang = str(row.get("language") or "").lower()
            country = str(row.get("country") or "").lower()
            prompt = str(row.get("problem_markdown") or "").strip()
            sols = row.get("solutions_markdown") or []
            sol = str(sols[0] if isinstance(sols, list) and sols else sols).strip()
            gt = str(row.get("final_answer") or extract_final_answer(sol)).strip()
            is_vi = lang.startswith("vi") or bool(_VIETNAMESE_DIACRITIC_RE.search(prompt))
            if not (is_vi or "vietnam" in country):
                continue
            if not is_vi:
                # Keep English VN Olympiad prompts for GRPO only if clean, skip English SFT to preserve pure VN SFT
                continue
            h = normalize_prompt_hash(prompt)
            if h in blocked_hashes or h in seen_hashes:
                continue
            if not _is_clean_vietnamese_math(prompt, sol):
                continue
            seen_hashes.add(h)
            think_hf.append(
                _clean_sft_entry(
                    sample_id=f"mathnet-{row.get('id', idx)}",
                    source="Bacon935/MathNet",
                    license_name="mit",
                    subject="toan",
                    prompt=prompt,
                    response=strip_trailing_rubric_json(_format_as_think(sol, final_ans=gt)),
                    output_mode="tutor",
                    mix_bucket="think_reasoning",
                )
            )
            src_counts["Bacon935/MathNet"] += 1
            added_mn += 1
            if gt:
                grpo_candidates.append(
                    {
                        "id": f"grpo-mathnet-{row.get('id', idx)}",
                        "source": "Bacon935/MathNet",
                        "subject": "toan",
                        "difficulty": str(row.get("competition", "olympiad")),
                        "ground_truth": gt,
                        "prompt": prompt,
                        "rag_context": "",
                        "output_mode": "tutor",
                    }
                )
    except Exception as exc:
        rejected_stats[f"mathnet_err:{type(exc).__name__}"] += 1

    # 3. `hllj/vi_gsm8k` (MIT, train split ONLY!)
    try:
        gsm_ds = load_dataset("hllj/vi_gsm8k", split="train")
        for idx, row in enumerate(gsm_ds):
            prompt = str(row.get("question") or "").strip()
            expl = str(row.get("explanation") or "").strip()
            ans = str(row.get("answer") or "").strip()
            sol = f"{expl}\nĐáp án: {ans}".strip() if expl else ans
            h = normalize_prompt_hash(prompt)
            if h in blocked_hashes or h in seen_hashes:
                continue
            if not _is_clean_vietnamese_math(prompt, sol):
                continue
            seen_hashes.add(h)
            if idx % 2 == 0:
                direct_hf.append(
                    _clean_sft_entry(
                        sample_id=f"vigsm8k-d-{idx}",
                        source="hllj/vi_gsm8k",
                        license_name="mit",
                        subject="toan",
                        prompt=prompt,
                        response=_format_as_direct(sol, final_ans=ans),
                        output_mode="tutor",
                        mix_bucket="direct_concise",
                    )
                )
            else:
                think_hf.append(
                    _clean_sft_entry(
                        sample_id=f"vigsm8k-t-{idx}",
                        source="hllj/vi_gsm8k",
                        license_name="mit",
                        subject="toan",
                        prompt=prompt,
                        response=_format_as_think(sol, final_ans=ans),
                        output_mode="tutor",
                        mix_bucket="think_reasoning",
                    )
                )
            src_counts["hllj/vi_gsm8k"] += 1
            if ans:
                grpo_candidates.append(
                    {
                        "id": f"grpo-vigsm8k-{idx}",
                        "source": "hllj/vi_gsm8k",
                        "subject": "toan",
                        "difficulty": "grade_school",
                        "ground_truth": ans,
                        "prompt": prompt,
                        "rag_context": "",
                        "output_mode": "tutor",
                    }
                )
    except Exception as exc:
        rejected_stats[f"gsm8k_err:{type(exc).__name__}"] += 1

    # 4. `hllj/vi_grade_school_math_mcq` (MIT — flatten problems & filter figure-dependent)
    try:
        mcq_ds = load_dataset("hllj/vi_grade_school_math_mcq", split="train")
        added_mcq = 0
        for row_idx, row in enumerate(mcq_ds):
            if added_mcq >= 2000:
                break
            problems = row.get("problems") or []
            for p_idx, prob in enumerate(problems):
                if added_mcq >= 2000:
                    break
                if not isinstance(prob, dict):
                    continue
                q_text = str(prob.get("question") or "").strip()
                choices = prob.get("choices") or []
                expl = str(prob.get("explanation") or "").strip()
                if not q_text or not expl or _FIGURE_DEPENDENT_RE.search(q_text) or _FIGURE_DEPENDENT_RE.search(expl):
                    continue
                choices_str = "\n".join(str(c).strip() for c in choices if str(c).strip())
                prompt = f"{q_text}\n{choices_str}".strip() if choices_str else q_text
                h = normalize_prompt_hash(prompt)
                if h in blocked_hashes or h in seen_hashes:
                    continue
                if not _is_clean_vietnamese_math(prompt, expl):
                    continue
                seen_hashes.add(h)
                m_ans = re.search(r"Đáp\s*án\s*đúng\s*là\s*:\s*([A-D])", expl, re.IGNORECASE)
                gt_letter = m_ans.group(1).upper() if m_ans else ""
                direct_hf.append(
                    _clean_sft_entry(
                        sample_id=f"vimcq-{row_idx}-{p_idx}",
                        source="hllj/vi_grade_school_math_mcq",
                        license_name="mit",
                        subject="toan",
                        prompt=prompt,
                        response=_format_as_direct(expl, final_ans=gt_letter),
                        output_mode="tutor",
                        mix_bucket="direct_concise",
                    )
                )
                src_counts["hllj/vi_grade_school_math_mcq"] += 1
                added_mcq += 1
                if gt_letter:
                    grpo_candidates.append(
                        {
                            "id": f"grpo-vimcq-{row_idx}-{p_idx}",
                            "source": "hllj/vi_grade_school_math_mcq",
                            "subject": "toan",
                            "difficulty": f"grade_{row.get('grade', '')}",
                            "ground_truth": gt_letter,
                            "prompt": prompt,
                            "rag_context": "",
                            "output_mode": "tutor",
                        }
                    )
    except Exception as exc:
        rejected_stats[f"vimcq_err:{type(exc).__name__}"] += 1

    # 5. `5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated` (MIT, deduped by original_question_en)
    need_meta = max(0, sft_needed_think - len(think_hf) + 2000)
    if need_meta > 0:
        try:
            meta_ds = load_dataset(
                "5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated",
                split="train",
                streaming=True,
            )
            seen_en: set[str] = set()
            added_meta = 0
            for idx, row in enumerate(meta_ds):
                if added_meta >= need_meta:
                    break
                orig_en = str(row.get("original_question_en") or "").strip()
                if orig_en:
                    oh = normalize_prompt_hash(orig_en)
                    if oh in seen_en:
                        continue
                    seen_en.add(oh)
                prompt = _clean_en_latex_artifacts(str(row.get("query_vi") or ""))
                sol = _clean_en_latex_artifacts(str(row.get("response_vi") or ""))
                h = normalize_prompt_hash(prompt)
                if h in blocked_hashes or h in seen_hashes:
                    continue
                if not _is_clean_vietnamese_math(prompt, sol):
                    continue
                seen_hashes.add(h)
                ans = extract_final_answer(sol)
                think_hf.append(
                    _clean_sft_entry(
                        sample_id=f"metamath-vi-{idx}",
                        source="5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated",
                        license_name="mit",
                        subject="toan",
                        prompt=prompt,
                        response=_format_as_think(sol, final_ans=ans),
                        output_mode="tutor",
                        mix_bucket="think_reasoning",
                    )
                )
                src_counts["MetaMathQA-Vi"] += 1
                added_meta += 1
                if ans and len(ans) <= 32:
                    grpo_candidates.append(
                        {
                            "id": f"grpo-metamath-{idx}",
                            "source": "5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated",
                            "subject": "toan",
                            "difficulty": "high_school",
                            "ground_truth": ans,
                            "prompt": prompt,
                            "rag_context": "",
                            "output_mode": "tutor",
                        }
                    )
        except Exception as exc:
            rejected_stats[f"metamath_err:{type(exc).__name__}"] += 1

    # 6. `vilm/OpenOrca-Viet` (Apache-2.0 social-filtered replay)
    need_replay = max(0, sft_needed_replay + 400)
    if need_replay > 0:
        try:
            orca_ds = load_dataset("vilm/OpenOrca-Viet", split="train", streaming=True)
            added_orca = 0
            for idx, row in enumerate(orca_ds):
                if added_orca >= need_replay:
                    break
                inp = str(row.get("input") or "").strip()
                instr = str(row.get("instruction") or "").strip()
                prompt = inp if len(inp) >= 15 else f"{instr}\n{inp}".strip()
                resp = str(row.get("output") or row.get("response") or "").strip()
                if _SOCIAL_EXCLUDE_RE.search(prompt) or _SOCIAL_EXCLUDE_RE.search(resp):
                    rejected_stats["orca_social_excluded"] += 1
                    continue
                h = normalize_prompt_hash(prompt)
                if h in blocked_hashes or h in seen_hashes:
                    continue
                if not _is_clean_vietnamese_math(prompt, resp):
                    continue
                seen_hashes.add(h)
                replay_hf.append(
                    _clean_sft_entry(
                        sample_id=f"openorca-vi-{idx}",
                        source="vilm/OpenOrca-Viet",
                        license_name="apache-2.0",
                        subject="replay_general",
                        prompt=prompt,
                        response=strip_trailing_rubric_json(resp),
                        output_mode="tutor",
                        mix_bucket="replay_preservation",
                    )
                )
                src_counts["vilm/OpenOrca-Viet"] += 1
                added_orca += 1
        except Exception as exc:
            rejected_stats[f"orca_err:{type(exc).__name__}"] += 1

    return think_hf, direct_hf, replay_hf, src_counts


def _build_rpo_core_dataset(
    *,
    rpo_files: list[Path],
    blocked_hashes: set[str],
    rpo_target: int,
    seed: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()
    cat_counts: Counter[str] = Counter()

    for rf in rpo_files:
        if not rf.exists():
            continue
        with rf.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                prompt = str(rec.get("prompt", "")).strip()
                chosen = str(rec.get("chosen", "")).strip()
                rejected = str(rec.get("rejected", "")).strip()
                subj = str(rec.get("subject", "toan"))
                rag_ctx = str(rec.get("rag_context", "")).strip()
                cat = str(rec.get("category") or rec.get("pair_type") or "stem_socratic")
                if not prompt or not chosen or not rejected:
                    continue
                ph = normalize_prompt_hash(prompt)
                if ph in blocked_hashes:
                    continue
                pair_sig = hashlib.sha256(f"{ph}:{chosen[:80]}".encode("utf-8")).hexdigest()
                if pair_sig in seen_pairs:
                    continue

                # Strip legacy trailing rubric JSON on tutor mode chosen
                output_mode = "json_rubric" if rec.get("output_mode") == "json_rubric" else "tutor"
                clean_chosen = strip_trailing_rubric_json(chosen) if output_mode == "tutor" else chosen
                if not clean_chosen or clean_chosen == rejected:
                    continue
                if detect_cjk_leakage(clean_chosen):
                    continue
                g_res = validate_text(
                    clean_chosen,
                    prompt=prompt,
                    subject=subj,
                    rag_context=rag_ctx,
                    require_rag_for_social=True,
                    require_refusal_when_no_rag=(cat == "missing_rag_refusal"),
                )
                if not g_res.passed:
                    continue
                seen_pairs.add(pair_sig)

                prompt_fmt = format_gemma4_native_prompt(
                    prompt,
                    rag_context=rag_ctx if rag_ctx else None,
                    output_mode=output_mode,  # type: ignore[arg-type]
                    add_generation_prompt=True,
                )
                _, chosen_fmt = format_training_example(
                    prompt,
                    clean_chosen,
                    rag_context=rag_ctx if rag_ctx else None,
                    output_mode=output_mode,  # type: ignore[arg-type]
                )
                _, rejected_fmt = format_training_example(
                    prompt,
                    rejected,
                    rag_context=rag_ctx if rag_ctx else None,
                    output_mode=output_mode,  # type: ignore[arg-type]
                )
                pool.append(
                    {
                        "id": str(rec.get("id") or f"rpo-{rf.stem}-{idx}"),
                        "source": rf.name,
                        "category": cat,
                        "subject": subj,
                        "output_mode": output_mode,
                        "rag_context": rag_ctx,
                        "prompt": prompt,
                        "chosen": clean_chosen,
                        "rejected": rejected,
                        "prompt_formatted": prompt_fmt,
                        "chosen_formatted": chosen_fmt,
                        "rejected_formatted": rejected_fmt,
                    }
                )
                cat_counts[cat] += 1

    # Prioritize security/sovereignty/refusal pairs first, then fill up to rpo_target
    priority = [r for r in pool if r["category"] != "stem_socratic"]
    others = [r for r in pool if r["category"] == "stem_socratic"]
    rng.shuffle(priority)
    rng.shuffle(others)
    selected = (priority + others)[:rpo_target]
    rng.shuffle(selected)
    return selected, Counter(r["category"] for r in selected)


def _build_grpo_dataset(
    *,
    local_grpo_path: Path,
    extra_grpo_files: list[Path] | None = None,
    hf_candidates: list[dict[str, Any]],
    blocked_hashes: set[str],
    grpo_target: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    seen: set[str] = set(blocked_hashes)
    items: list[dict[str, Any]] = []

    def _add(rec: dict[str, Any]) -> None:
        prompt = str(rec.get("prompt", "")).strip()
        gt = str(rec.get("ground_truth", "")).strip()
        ifeval_c = rec.get("ifeval_constraints")
        if not prompt or (not gt and not ifeval_c):
            return
        h = normalize_prompt_hash(prompt)
        if h in seen:
            return
        if detect_cjk_leakage(prompt):
            return
        seen.add(h)
        rag_ctx = str(rec.get("rag_context", "")).strip()
        out_mode = "json_rubric" if rec.get("output_mode") == "json_rubric" else "tutor"
        entry: dict[str, Any] = {
            "id": str(rec.get("id") or f"grpo-{len(items)+1:05d}"),
            "source": str(rec.get("source", "stage3_rft_prompts")),
            "subject": str(rec.get("subject", "toan")),
            "difficulty": str(rec.get("difficulty", "olympiad")),
            "output_mode": out_mode,
            "ground_truth": gt,
            "rag_context": rag_ctx,
            "prompt": prompt,
            "prompt_formatted": format_gemma4_native_prompt(
                prompt,
                rag_context=rag_ctx if rag_ctx else None,
                output_mode=out_mode,  # type: ignore[arg-type]
                add_generation_prompt=True,
            ),
        }
        if ifeval_c:
            entry["ifeval_constraints"] = ifeval_c
        items.append(entry)

    if local_grpo_path.exists():
        with local_grpo_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    _add(json.loads(s))

    for extra_p in (extra_grpo_files or []):
        if extra_p.exists():
            with extra_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        _add(json.loads(s))

    rng.shuffle(hf_candidates)
    for cand in hf_candidates:
        if len(items) >= grpo_target:
            break
        _add(cand)

    rng.shuffle(items)
    return items[:grpo_target]


def build_vme11_datasets(
    *,
    council_files: list[Path],
    rag_files: list[Path],
    vision_files: list[Path],
    rpo_files: list[Path],
    local_grpo_path: Path,
    extra_grpo_files: list[Path] | None = None,
    eval_block_files: list[Path],
    output_dir: Path,
    sft_target: int = 18000,
    rpo_target: int = 3500,
    grpo_target: int = 5000,
    use_hf_sources: bool = True,
    include_hf_eval_block: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble VME-1.1 SFT, Core-RPO, and GRPO datasets with strict anti-contamination."""
    rng = random.Random(seed)
    blocked_hashes, blocked_breakdown = load_blocked_eval_hashes(
        eval_block_files,
        include_hf_benchmarks=include_hf_eval_block,
    )
    seen_hashes: set[str] = set(blocked_hashes)
    rejected_stats: Counter[str] = Counter()

    think_local, rubric_local, rag_local, vision_local = _load_local_sft_pools(
        council_files=council_files,
        rag_files=rag_files,
        vision_files=vision_files,
        seen_hashes=seen_hashes,
        rejected_stats=rejected_stats,
    )

    think_local_reasoning = [r for r in think_local if r["mix_bucket"] == "think_reasoning"]
    direct_local = [r for r in think_local if r["mix_bucket"] == "direct_concise"]

    grpo_hf_candidates: list[dict[str, Any]] = []
    hf_source_counts: Counter[str] = Counter()
    think_hf: list[dict[str, Any]] = []
    direct_hf: list[dict[str, Any]] = []
    replay_hf: list[dict[str, Any]] = []

    if use_hf_sources:
        think_hf, direct_hf, replay_hf, hf_source_counts = _load_hf_sft_and_grpo_sources(
            sft_needed_think=max(0, int(sft_target * 0.72) - len(think_local_reasoning)),
            sft_needed_direct=max(0, int(sft_target * 0.15) - len(direct_local)),
            sft_needed_replay=max(0, int(sft_target * 0.10)),
            seen_hashes=seen_hashes,
            blocked_hashes=blocked_hashes,
            rejected_stats=rejected_stats,
            grpo_candidates=grpo_hf_candidates,
        )

    # Assemble SFT mix prioritizing 100% of local council, RAG, Vision, and explicit Rubric-on-Demand
    think_all = think_local_reasoning + think_hf
    direct_all = direct_local + direct_hf
    replay_all = replay_hf

    # Take all RAG + Vision + up to 5% json_rubric, fill remainder with 75/15/10 think/direct/replay
    rng.shuffle(rag_local)
    rng.shuffle(vision_local)
    rng.shuffle(rubric_local)
    rubric_cap = min(len(rubric_local), max(1, int(sft_target * 0.05)))
    reserved = rag_local + vision_local + rubric_local[:rubric_cap]
    rem = max(0, sft_target - len(reserved))

    n_think = min(len(think_all), int(round(rem * 0.75)))
    n_direct = min(len(direct_all), int(round(rem * 0.15)))
    n_replay = min(len(replay_all), rem - n_think - n_direct)

    # Backfill if one bucket was smaller (e.g. offline mode)
    picked_think = think_local_reasoning[:n_think] + think_hf[: max(0, n_think - len(think_local_reasoning))]
    picked_direct = direct_local[:n_direct] + direct_hf[: max(0, n_direct - len(direct_local))]
    picked_replay = replay_all[:n_replay]

    sft_rows = reserved + picked_think + picked_direct + picked_replay
    if len(sft_rows) < sft_target:
        used_ids = {r["id"] for r in sft_rows}
        leftover = [r for r in (think_all + direct_all + replay_all) if r["id"] not in used_ids]
        sft_rows.extend(leftover[: max(0, sft_target - len(sft_rows))])

    sft_rows = sft_rows[:sft_target]
    rng.shuffle(sft_rows)

    # Strict post-assembly invariant check: 0% unexpected trailing JSON on tutor rows
    unexpected_rubric_tutor = sum(
        1 for r in sft_rows if r["output_mode"] == "tutor" and _has_unexpected_trailing_rubric(r["response"])
    )
    if unexpected_rubric_tutor > 0:
        raise RuntimeError(f"Detected {unexpected_rubric_tutor} tutor rows with trailing RubricJSONSchema!")

    rpo_rows, rpo_cats = _build_rpo_core_dataset(
        rpo_files=rpo_files,
        blocked_hashes=blocked_hashes,
        rpo_target=rpo_target,
        seed=seed,
    )
    grpo_rows = _build_grpo_dataset(
        local_grpo_path=local_grpo_path,
        extra_grpo_files=extra_grpo_files,
        hf_candidates=grpo_hf_candidates,
        blocked_hashes=blocked_hashes,
        grpo_target=grpo_target,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    sft_eval_n = min(300, max(1, len(sft_rows) // 50)) if len(sft_rows) > 50 else 0
    sft_eval_rows = sft_rows[:sft_eval_n]
    sft_train_rows = sft_rows[sft_eval_n:] if sft_eval_n else sft_rows

    rpo_eval_n = min(200, max(1, len(rpo_rows) // 20)) if len(rpo_rows) > 20 else 0
    rpo_eval_rows = rpo_rows[:rpo_eval_n]
    rpo_train_rows = rpo_rows[rpo_eval_n:] if rpo_eval_n else rpo_rows

    sft_path = output_dir / "vme11_sft_train.jsonl"
    sft_eval_path = output_dir / "vme11_sft_eval.jsonl"
    rpo_path = output_dir / "vme11_rpo_core_pairs.jsonl"
    rpo_eval_path = output_dir / "vme11_rpo_eval.jsonl"
    grpo_path = output_dir / "vme11_grpo_prompts.jsonl"
    manifest_path = output_dir / "vme11_build_manifest.json"

    sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_train_rows) + ("\n" if sft_train_rows else ""), encoding="utf-8")
    sft_eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_eval_rows) + ("\n" if sft_eval_rows else ""), encoding="utf-8")
    rpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rpo_train_rows) + ("\n" if rpo_train_rows else ""), encoding="utf-8")
    rpo_eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rpo_eval_rows) + ("\n" if rpo_eval_rows else ""), encoding="utf-8")
    grpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_rows) + ("\n" if grpo_rows else ""), encoding="utf-8")

    summary = {
        "sft_count": len(sft_train_rows),
        "sft_eval_count": len(sft_eval_rows),
        "sft_total_assembled": len(sft_rows),
        "rpo_count": len(rpo_train_rows),
        "rpo_eval_count": len(rpo_eval_rows),
        "rpo_total_assembled": len(rpo_rows),
        "grpo_count": len(grpo_rows),
        "unexpected_trailing_rubric_on_tutor": unexpected_rubric_tutor,
        "sft_output_modes": dict(Counter(r["output_mode"] for r in sft_rows)),
        "sft_mix_buckets": dict(Counter(r["mix_bucket"] for r in sft_rows)),
        "sft_sources": dict(Counter(r["source"] for r in sft_rows)),
        "rpo_categories": dict(rpo_cats),
        "blocked_eval_hashes_total": len(blocked_hashes),
        "blocked_eval_breakdown": blocked_breakdown,
        "hf_loaded_counts": dict(hf_source_counts),
        "rejected_counts": dict(rejected_stats),
        "outputs": {
            "sft": str(sft_path),
            "sft_eval": str(sft_eval_path),
            "rpo": str(rpo_path),
            "rpo_eval": str(rpo_eval_path),
            "grpo": str(grpo_path),
        },
    }
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build VME-1.1 SFT, Core-RPO, and GRPO datasets.")
    parser.add_argument("--output-dir", default="data/vme11", help="Directory for VME-1.1 outputs.")
    parser.add_argument("--sft-target", type=int, default=18000)
    parser.add_argument("--rpo-target", type=int, default=3500)
    parser.add_argument("--grpo-target", type=int, default=5000)
    parser.add_argument("--council-files", nargs="*", default=DEFAULT_COUNCIL_FILES)
    parser.add_argument("--rag-files", nargs="*", default=DEFAULT_RAG_FILES)
    parser.add_argument("--vision-files", nargs="*", default=DEFAULT_VISION_FILES)
    parser.add_argument("--rpo-files", nargs="*", default=DEFAULT_RPO_FILES)
    parser.add_argument("--local-grpo", default="data/stage3_rft_prompts.jsonl")
    parser.add_argument("--extra-grpo-files", nargs="*", default=["data/vme11_ifeval_grpo_prompts.jsonl"])
    parser.add_argument("--eval-block-files", nargs="*", default=DEFAULT_EVAL_BLOCK_FILES)
    parser.add_argument("--no-hf", action="store_true", help="Skip Hugging Face dataset streaming/downloads.")
    parser.add_argument("--skip-hf-eval-block", action="store_true", help="Skip VMLU/VMMU HF hash blocking.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_vme11_datasets(
        council_files=[Path(p) for p in args.council_files],
        rag_files=[Path(p) for p in args.rag_files],
        vision_files=[Path(p) for p in args.vision_files],
        rpo_files=[Path(p) for p in args.rpo_files],
        local_grpo_path=Path(args.local_grpo),
        extra_grpo_files=[Path(p) for p in args.extra_grpo_files],
        eval_block_files=[Path(p) for p in args.eval_block_files],
        output_dir=Path(args.output_dir),
        sft_target=args.sft_target,
        rpo_target=args.rpo_target,
        grpo_target=args.grpo_target,
        use_hf_sources=not args.no_hf,
        include_hf_eval_block=not args.skip_hf_eval_block,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
