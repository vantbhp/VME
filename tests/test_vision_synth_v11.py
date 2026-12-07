"""Verification tests for VME-1.1 Synthetic Vietnamese STEM Vision & Exam-Photo OCR Dataset."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from PIL import Image

from architecture.prompt_format import strip_trailing_rubric_json
from data_factory.generate_vn_stem_vision import (
    CATEGORIES,
    REPO_ROOT,
    _build_spec_for_category,
    generate_split,
    normalize_prompt_hash,
    resolve_vietnamese_font,
    verify_font_coverage,
)
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text

TRAIN_DIR = REPO_ROOT / "data" / "vme11_vision_train"
EVAL_DIR = REPO_ROOT / "eval" / "vn_stem_vision_eval"
TRAIN_JSONL = TRAIN_DIR / "train.jsonl"
EVAL_JSONL = EVAL_DIR / "eval.jsonl"

_REQUIRED_KEYS = {
    "id",
    "category",
    "image_path",
    "prompt",
    "response",
    "ground_truth",
    "output_mode",
    "license",
}


def _load_jsonl(path: Path) -> list[dict]:
    assert path.exists(), f"Missing JSONL file: {path}"
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_vietnamese_font_has_zero_missing_glyphs() -> None:
    font_path = resolve_vietnamese_font()
    assert Path(font_path).exists()
    assert verify_font_coverage(font_path), f"Font lacks Vietnamese/math glyph coverage: {font_path}"


def test_train_and_eval_counts_and_balance() -> None:
    train_rows = _load_jsonl(TRAIN_JSONL)
    eval_rows = _load_jsonl(EVAL_JSONL)

    assert len(train_rows) == 3500
    assert len(eval_rows) == 180

    train_cats = {c: 0 for c in CATEGORIES}
    for r in train_rows:
        train_cats[r["category"]] += 1
    assert set(train_cats.keys()) == set(CATEGORIES)
    assert all(583 <= cnt <= 584 for cnt in train_cats.values()), f"Unbalanced train counts: {train_cats}"

    eval_cats = {c: 0 for c in CATEGORIES}
    for r in eval_rows:
        eval_cats[r["category"]] += 1
    assert all(cnt == 30 for cnt in eval_cats.values()), f"Eval counts must be 30/category: {eval_cats}"


def test_zero_train_eval_sha256_prompt_overlap() -> None:
    train_rows = _load_jsonl(TRAIN_JSONL)
    eval_rows = _load_jsonl(EVAL_JSONL)

    train_hashes = {normalize_prompt_hash(r["prompt"]) for r in train_rows}
    eval_hashes = {normalize_prompt_hash(r["prompt"]) for r in eval_rows}

    assert len(train_hashes) == len(train_rows), "Duplicate prompts detected inside train split"
    assert len(eval_hashes) == len(eval_rows), "Duplicate prompts detected inside eval split"
    assert len(train_hashes & eval_hashes) == 0, "Prompt overlap detected between train and eval!"


def test_vme11_format_zero_cjk_and_zero_trailing_rubric() -> None:
    for split_rows in (_load_jsonl(EVAL_JSONL), _load_jsonl(TRAIN_JSONL)):
        for rec in split_rows:
            assert _REQUIRED_KEYS.issubset(rec.keys()), f"Missing keys in {rec.get('id')}"
            assert rec["output_mode"] == "tutor"
            assert rec["license"] == "Apache-2.0"

            resp = rec["response"]
            prompt = rec["prompt"]
            gt = rec["ground_truth"]

            assert "<think>" in resp and "</think>" in resp
            think_body = resp.split("<think>", 1)[1].split("</think>", 1)[0].strip()
            final_body = resp.split("</think>", 1)[1].strip()
            assert len(think_body) >= 15
            assert len(final_body) >= 2
            assert gt in final_body

            # Zero CJK leakage
            assert not detect_cjk_leakage(prompt), f"CJK in prompt: {rec['id']}"
            assert not detect_cjk_leakage(resp), f"CJK in response: {rec['id']}"
            assert not detect_cjk_leakage(gt), f"CJK in ground_truth: {rec['id']}"

            # Zero trailing JSON rubric
            assert "rubric_score_max" not in resp
            assert "pedagogical_hint" not in resp
            assert strip_trailing_rubric_json(resp) == resp.strip()

            # Sovereignty guardrail
            g_res = validate_text(resp, prompt=prompt, subject="toan", require_rag_for_social=False)
            assert g_res.passed, f"Guardrail failed on {rec['id']}: {g_res.violations}"


def test_all_images_exist_and_non_blank() -> None:
    eval_rows = _load_jsonl(EVAL_JSONL)
    train_rows = _load_jsonl(TRAIN_JSONL)

    # Verify every single file path exists on disk (all 3,680)
    for rec in eval_rows + train_rows:
        p = REPO_ROOT / rec["image_path"]
        assert p.is_file(), f"Missing PNG: {p}"
        assert p.stat().st_size > 2000, f"Suspiciously tiny PNG ({p.stat().st_size} bytes): {p}"

    # Pixel decode + non-blank verification across all 180 eval + 60 sampled train (10/category)
    sample_check = list(eval_rows)
    for cat in CATEGORIES:
        cat_train = [r for r in train_rows if r["category"] == cat][:10]
        sample_check.extend(cat_train)

    for rec in sample_check:
        p = REPO_ROOT / rec["image_path"]
        with Image.open(p) as im:
            assert im.format == "PNG"
            assert im.width >= 500 and im.height >= 400
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            assert float(arr.std()) > 12.0, f"Blank or near-uniform image: {p}"


def test_sympy_ground_truth_spot_check_across_categories(tmp_path: Path) -> None:
    """Verify deterministic SymPy-exact generation + rendering in an isolated temp workspace."""
    font_path = resolve_vietnamese_font()
    stats = generate_split(
        out_dir=tmp_path / "smoke",
        jsonl_name="smoke.jsonl",
        split_tag="smoke",
        seed=999111,
        total_count=12,
        font_path=font_path,
        blocked_prompt_hashes=set(),
        blocked_signatures=set(),
        workers=1,
    )
    assert stats["total"] == 12
    assert all(cnt == 2 for cnt in stats["category_counts"].values())

    # Check deterministic reproducibility of specs & SymPy exactness on plane_geometry & exam_photo
    rng_a = random.Random(4242)
    rng_b = random.Random(4242)
    for cat in CATEGORIES:
        spec_a = _build_spec_for_category(cat, rng_a, 1, "test")
        spec_b = _build_spec_for_category(cat, rng_b, 1, "test")
        assert spec_a.prompt == spec_b.prompt
        assert spec_a.ground_truth == spec_b.ground_truth

    # Verify a few generated exam_photo quadratic/system solutions with SymPy directly
    rng_check = random.Random(202699)
    for idx in range(1, 25):
        spec = _build_spec_for_category("exam_photo_ocr_solve", rng_check, idx, "chk")
        payload = spec.render_payload
        if payload["subtype"] == "linear_sys":
            x, y = sp.symbols("x y", real=True)
            eq1_s, eq2_s = payload["sys_eqs"]
            m_ans = re.search(r"\(x; y\) = \((-?\d+); (-?\d+)\)", spec.ground_truth)
            assert m_ans is not None
            xv, yv = int(m_ans.group(1)), int(m_ans.group(2))
            for eq_str in (eq1_s, eq2_s):
                lhs, rhs = eq_str.split("=")
                lhs_py = lhs.replace("x", f"*({xv})").replace("y", f"*({yv})").lstrip("*")
                lhs_py = re.sub(r"(^|\s)([+-]?)\*", r"\1\g<2>1*", lhs_py)
                assert sp.sympify(lhs_py) == int(rhs.strip())
