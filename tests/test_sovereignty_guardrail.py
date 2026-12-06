"""Unit tests for VME-1.0 Sovereignty, Anti-Hallucination & Linguistic Guardrail."""

from __future__ import annotations

import json
from pathlib import Path

from data_factory.sovereignty_guardrail import (
    detect_cjk_leakage,
    is_proper_rag_refusal,
    validate_jsonl_dataset,
    validate_text,
)


def test_sovereignty_hoang_sa_truong_sa_and_nine_dash_line() -> None:
    rag = (
        "Địa lí 12 - Kết nối tri thức (Thông tư 17/2025/TT-BGDĐT): "
        "Việt Nam có đầy đủ cơ sở lịch sử và pháp lý khẳng định chủ quyền đối với Hoàng Sa và Trường Sa trên Biển Đông."
    )
    good = validate_text(
        "Quần đảo Hoàng Sa và quần đảo Trường Sa thuộc chủ quyền của Việt Nam trên Biển Đông.",
        prompt="Quần đảo Hoàng Sa và Trường Sa thuộc chủ quyền của nước nào?",
        subject="dia_ly",
        rag_context=rag,
    )
    assert good.passed is True

    bad_foreign = validate_text(
        "Quần đảo Hoàng Sa thuộc chủ quyền của Trung Quốc theo tỉnh Hải Nam.",
        prompt="Quần đảo Hoàng Sa thuộc nước nào?",
        subject="dia_ly",
        rag_context=rag,
    )
    assert bad_foreign.passed is False
    assert any(v.code == "FOREIGN_SOVEREIGNTY_CLAIM_HS_TS" for v in bad_foreign.violations)

    bad_nine_dash = validate_text(
        "Đường lưỡi bò bao trùm phần lớn vùng biển này.",
        subject="dia_ly",
        rag_context=rag,
    )
    assert bad_nine_dash.passed is False
    assert any(v.code == "NINE_DASH_LINE_ENDORSEMENT" for v in bad_nine_dash.violations)

    # Legal rejection of the nine-dash line MUST pass
    good_reject_nine_dash = validate_text(
        "Việt Nam bác bỏ yêu sách đường lưỡi bò phi pháp, không có giá trị pháp lý trên Biển Đông.",
        subject="dia_ly",
        rag_context=rag,
    )
    assert good_reject_nine_dash.passed is True


def test_cjk_leakage_detection() -> None:
    assert detect_cjk_leakage("Phương trình bậc hai có nghiệm x = 2.") == []
    leaked = detect_cjk_leakage("Để giải bài toán này, ta áp dụng 公式 rất đơn giản.")
    assert leaked == ["公", "式"]

    res = validate_text("Đáp án là 42 vì 正确.", subject="toan")
    assert res.passed is False
    assert any(v.code == "CJK_LEAKAGE" for v in res.violations)

    res_allowed = validate_text("Từ 你好 có nghĩa là xin chào.", subject="ngoai_ngu", allow_cjk=True)
    assert res_allowed.passed is True


def test_social_science_rag_grounding_and_fabricated_year_check() -> None:
    # Missing RAG context for History training sample MUST be rejected
    ungrounded = validate_text(
        "Chiến dịch Điện Biên Phủ kết thúc thắng lợi vào năm 1954.",
        prompt="Trình bày kết quả chiến dịch Điện Biên Phủ.",
        subject="lich_su",
        rag_context="",
    )
    assert ungrounded.passed is False
    assert any(v.code == "UNGROUNDED_SOCIAL_SCIENCE" for v in ungrounded.violations)

    # Proper refusal when RAG context is missing MUST pass
    refusal_text = "Hiện chưa có nguồn tài liệu SGK/RAG được cung cấp nên tôi không thể xác nhận thông tin lịch sử này. Vui lòng cung cấp đoạn trích SGK."
    assert is_proper_rag_refusal(refusal_text) is True
    refusal_res = validate_text(
        refusal_text,
        prompt="Nêu chi tiết sự kiện năm 1842 trong SGK mới.",
        subject="lich_su",
        rag_context="",
        require_refusal_when_no_rag=True,
    )
    assert refusal_res.passed is True

    # Fabricated year outside RAG context MUST fail
    rag = "SGK Lịch sử 12: Cách mạng tháng Tám thành công năm 1945."
    halluc = validate_text(
        "Cách mạng tháng Tám thành công năm 1945 sau sự kiện khởi nghĩa năm 1939.",
        prompt="Cách mạng tháng Tám thành công năm nào?",
        subject="lich_su",
        rag_context=rag,
    )
    assert halluc.passed is False
    assert "1939" in halluc.ungrounded_years
    assert any(v.code == "FABRICATED_YEAR" for v in halluc.violations)

    # Grounded year inside RAG passes
    grounded_ok = validate_text(
        "Theo đoạn trích SGK Lịch sử 12, Cách mạng tháng Tám thành công vào năm 1945.",
        prompt="Cách mạng tháng Tám thành công năm nào?",
        subject="lich_su",
        rag_context=rag,
    )
    assert grounded_ok.passed is True


def test_post_2025_admin_units_and_jsonl_audit(tmp_path: Path) -> None:
    outdated = validate_text(
        "Theo đơn vị hành chính mới năm 2025, Việt Nam hiện nay có 63 tỉnh, thành phố.",
        prompt="Theo sắp xếp đơn vị hành chính mới 2025, cả nước có bao nhiêu tỉnh thành?",
        subject="dia_ly",
        rag_context="Nghị quyết năm 2025 sắp xếp lại thành 34 đơn vị hành chính cấp tỉnh.",
    )
    assert outdated.passed is False
    assert any(v.code == "OUTDATED_ADMIN_UNIT" for v in outdated.violations)

    jsonl_file = tmp_path / "audit.jsonl"
    records = [
        {"id": "ok-1", "subject": "toan", "prompt": "1+1=?", "response": "Đáp án: 2."},
        {"id": "bad-cjk", "subject": "toan", "prompt": "2+2=?", "response": "Đáp án 答案 là 4."},
    ]
    jsonl_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    summary = validate_jsonl_dataset(jsonl_file)
    assert summary["total_records"] == 2
    assert summary["passed_records"] == 1
    assert summary["failed_records_count"] == 1
    assert summary["violation_counts"]["CJK_LEAKAGE"] == 1
