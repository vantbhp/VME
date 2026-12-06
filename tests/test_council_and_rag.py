"""Unit tests for 3-Teacher Council Majority Vote, SFT 75/15/10 Mix, and Local SGK RAG."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from data_factory.build_sgk_rag import (
    SGKRAGStore,
    default_kntt_2025_manifest,
    index_local_directory,
    verify_gitignore_hygiene,
)
from data_factory.council_3_teachers import (
    CouncilOfThreeTeachers,
    TeacherEndpoint,
    TeacherResponse,
    answers_equivalent,
    build_sft_curriculum_mix,
    extract_final_answer,
    extract_json_rubric,
    resolve_majority_vote,
)


def test_repo_gitignore_copyright_hygiene_and_manifest() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    missing = verify_gitignore_hygiene(repo_root)
    assert missing == [], f"Missing required .gitignore protections: {missing}"

    manifest = default_kntt_2025_manifest()
    assert len(manifest.entries) >= 5
    assert all(
        any(dom in e.source_url for dom in ("taphuan.nxbgd.vn", "chinhphu.vn", "hoc10.vn"))
        for e in manifest.entries
    )


def test_local_sgk_rag_indexing_and_retrieval(tmp_path: Path) -> None:
    src_dir = tmp_path / "sgk_pdfs"
    src_dir.mkdir()
    (src_dir / "kntt_dia_ly_12_2025.txt").write_text(
        "Bài 1: Vị trí địa lí và phạm vi lãnh thổ\n"
        "Việt Nam có đầy đủ cơ sở lịch sử và pháp lý khẳng định chủ quyền đối với hai quần đảo Hoàng Sa và Trường Sa trên Biển Đông.\n"
        "--- PAGE 2 ---\n"
        "Bài 2: Sắp xếp đơn vị hành chính\n"
        "Theo Nghị quyết năm 2025 và Thông tư 17/2025/TT-BGDĐT, cả nước có 34 đơn vị hành chính cấp tỉnh.",
        encoding="utf-8",
    )
    db_path = tmp_path / "sgk_rag" / "test_kntt.sqlite3"
    summary = index_local_directory(src_dir, db_path)
    assert summary["files_indexed"] == 1
    assert summary["chunks_indexed"] >= 2

    store = SGKRAGStore(db_path)
    ctx, cites = store.format_grounded_context("Hoàng Sa Trường Sa Biển Đông", subject="dia_ly", top_k=2)
    assert "Hoàng Sa" in ctx
    assert len(cites) >= 1
    assert cites[0]["circular_ref"] == "Thông tư 17/2025/TT-BGDĐT"


def test_sympy_answer_equivalence_and_rubric_parsing() -> None:
    assert answers_equivalent(r"\frac{1}{2}", "0.5") is True
    assert answers_equivalent("(x - 1)*(x + 1)", "x^2 - 1") is True
    assert answers_equivalent("Đ-S-Đ-S", "T, F, T, F") is True
    assert answers_equivalent("A", "Đáp án A.") is True
    assert answers_equivalent("nghiệm thỏa mãn điều kiện x > 2 của phương trình x^2 - 5x + 6 = 0 là x = 3", "x = 3") is True
    assert answers_equivalent("x = 3", "3") is True
    assert answers_equivalent("2√3", "2*sqrt(3) ≈ 3,46") is True
    assert answers_equivalent("5√10", "15.81") is True
    assert answers_equivalent("0,1 mol", "0.10 mol") is True
    assert answers_equivalent("900 J", "900") is True
    assert answers_equivalent("3", "4") is False

    sample = (
        "<think>Ta có x^2 - 4 = 0 nên x = 2 hoặc x = -2.</think>\n"
        "```json\n"
        '{"final_answer": "2", "steps": ["Phân tích nhân tử", "Tìm nghiệm dương"], '
        '"rubric_score_max": 1.0, "pedagogical_hint": "Nhớ điều kiện x > 0"}\n'
        "```"
    )
    rubric, err = extract_json_rubric(sample)
    assert err is None and rubric is not None
    assert extract_final_answer(sample) == "2"


def test_majority_vote_2_of_3_and_rejection_sampling() -> None:
    json_ok = '```json\n{"final_answer": "1/2", "steps": ["Bước 1"], "rubric_score_max": 1.0}\n```'
    json_ok_alt = '```json\n{"final_answer": "0.5", "steps": ["Bước 1"], "rubric_score_max": 1.0}\n```'

    # 2 agree mathematically (1/2 == 0.5), 1 disagrees -> ACCEPTED
    responses = [
        TeacherResponse("TEACHER_1", "DeepSeek", json_ok, "1/2", "0.5", True, True),
        TeacherResponse("TEACHER_2", "Qwen", json_ok_alt, "0.5", "0.5", True, True),
        TeacherResponse("TEACHER_3", "gpt-oss", "Đáp án: 3", "3", "3", False, True),
    ]
    dec = resolve_majority_vote("q1", responses, min_votes=2, require_json_rubric=True)
    assert dec.accepted is True
    assert dec.votes_for_winner == 2
    assert dec.winning_answer == "0.5"

    # If one of the 2 agreeing teachers failed Sovereignty/CJK guardrail -> REJECTED
    responses_cjk = [
        TeacherResponse("TEACHER_1", "DeepSeek", json_ok, "1/2", "0.5", True, False, ["CJK_LEAKAGE"]),
        TeacherResponse("TEACHER_2", "Qwen", json_ok_alt, "0.5", "0.5", True, True),
        TeacherResponse("TEACHER_3", "gpt-oss", "Đáp án: 3", "3", "3", True, True),
    ]
    dec_rej = resolve_majority_vote("q2", responses_cjk, min_votes=2, require_json_rubric=True)
    assert dec_rej.accepted is False


def test_council_hard_blocks_ungrounded_social_science() -> None:
    teachers = [
        TeacherEndpoint("TEACHER_1", "DeepSeek", "http://unused", "k", "m", "STEM"),
        TeacherEndpoint("TEACHER_2", "Qwen", "http://unused", "k", "m", "VI"),
        TeacherEndpoint("TEACHER_3", "gpt-oss", "http://unused", "k", "m", "Arbiter"),
    ]
    council = CouncilOfThreeTeachers(teachers, rag_store=None)

    async def _run():
        async with httpx.AsyncClient() as client:
            return await council.process_sample(
                client,
                {
                    "id": "hist-no-rag",
                    "subject": "lich_su",
                    "prompt": "Trình bày diễn biến chiến dịch Hồ Chí Minh 1975.",
                    "rag_context": "",
                },
            )

    decision = asyncio.run(_run())
    assert decision.accepted is False
    assert "BLOCKED" in decision.reason


def test_sft_curriculum_mix_exact_75_15_10() -> None:
    think = [{"id": f"t-{i}"} for i in range(100)]
    direct = [{"id": f"d-{i}"} for i in range(40)]
    replay = [{"id": f"r-{i}"} for i in range(40)]

    mixed, stats = build_sft_curriculum_mix(think, direct, replay, total_size=100, seed=42)
    assert len(mixed) == 100
    assert stats["counts"]["think_reasoning"] == 75
    assert stats["counts"]["direct_concise"] == 15
    assert stats["counts"]["replay_preservation"] == 10
    assert stats["ratios"]["think_reasoning"] == pytest.approx(0.75)
    assert stats["ratios"]["direct_concise"] == pytest.approx(0.15)
    assert stats["ratios"]["replay_preservation"] == pytest.approx(0.10)
