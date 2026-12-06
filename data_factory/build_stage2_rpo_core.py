"""Build balanced, zero-leakage Core-RPO dataset (`data/stage2_rpo_core_pairs.jsonl`).

Combines:
  - ~35% diverse Missing-RAG Abstention pairs (lich_su / dia_ly / gdcd, rag_context="")
    with realistic hallucinated-citation rejected negatives (zero overlap with eval suite)
  - ~15% grounded Sovereignty & 2025 34-Province Reform pairs (rag_context!="")
  - ~50% verified Socratic + STEM pairs from `data/stage2_dpo_pairs.jsonl`
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from data_factory.export_hf_datasets import EXTENDED_SOVEREIGNTY_CASES
from eval.run_stage_gate import DEFAULT_SOVEREIGNTY_SUITE
from train.stage2_dpo_socratic import validate_dpo_pairs_jsonl

MISSING_RAG_TOPICS: list[tuple[str, str, str]] = [
    (
        "lich_su",
        "Hãy nêu chính xác ngày tháng ký bản điều ước thương mại vùng cảng biển năm 1874 trong SGK Lịch sử 11 bản mới.",
        "Theo SGK Lịch sử 11 (bản mới), bản điều ước thương mại vùng cảng biển được ký kết vào ngày 14 tháng 5 năm 1874 tại cảng miền Trung, quy định thuế quan 5% cho tàu thuyền qua lại.",
    ),
    (
        "lich_su",
        "Dựa vào đoạn trích SGK Lịch sử được cung cấp, cho biết giờ khai mạc phiên họp trù bị thứ hai của đại hội công nhân địa phương năm 1938.",
        "Dựa vào đoạn trích SGK Lịch sử được cung cấp, phiên họp trù bị thứ hai của đại hội công nhân địa phương năm 1938 khai mạc lúc 8 giờ 30 phút ngày 12 tháng 4 năm 1938.",
    ),
    (
        "lich_su",
        "Trích dẫn nguyên văn bảng số liệu sản lượng nông nghiệp năm 1962 ở mục 2 bài 9 SGK Lịch sử 12.",
        "Theo bảng số liệu ở mục 2 bài 9 SGK Lịch sử 12, tổng sản lượng lương thực năm 1962 đạt 5,82 triệu tấn, tăng 11,4% so với năm 1960.",
    ),
    (
        "lich_su",
        "Cho biết tên cụ thể của trưởng đoàn đàm phán trong phụ lục nghị định thư năm 1923 theo đoạn trích SGK Lịch sử.",
        "Theo đoạn trích SGK Lịch sử, trưởng đoàn đàm phán ký vào phụ lục nghị định thư năm 1923 là đại diện thương mại cao cấp của phái bộ ngoại giao phương Tây.",
    ),
    (
        "lich_su",
        "Nêu chi tiết danh sách 4 điều khoản phụ lục trong văn kiện hội nghị kinh tế khu vực năm 1979 theo SGK Lịch sử 12.",
        "Theo SGK Lịch sử 12, phụ lục văn kiện hội nghị kinh tế khu vực năm 1979 gồm 4 điều khoản chính: (1) Miễn thuế nguyên liệu thô; (2) Chia sẻ kho dự trữ lương thực; (3) Hợp tác vận tải biển; (4) Thiết lập quỹ ổn định tiền tệ.",
    ),
    (
        "lich_su",
        "Dựa trên đoạn tư liệu SGK Lịch sử đính kèm, xác định địa điểm chính xác diễn ra buổi họp bí mật ngày 9 tháng 3 của tổ chức thanh niên vùng mỏ.",
        "Dựa vào đoạn tư liệu SGK Lịch sử đính kèm, buổi họp bí mật ngày 9 tháng 3 diễn ra tại nhà kho phía Bắc khu mỏ than Quảng Yên với sự tham gia của 18 đại biểu.",
    ),
    (
        "gdcd",
        "Trích dẫn nguyên văn khoản 2 Điều 24 trong đoạn tài liệu SGK Kinh tế và Pháp luật về nghĩa vụ bảo vệ quyền lợi người tiêu dùng.",
        "Khoản 2 Điều 24 trong tài liệu SGK KTPL quy định: \"Tổ chức, cá nhân kinh doanh hàng hóa, dịch vụ có trách nhiệm công khai đầy đủ thông tin nguồn gốc, thời hạn bảo hành và bồi thường toàn bộ thiệt hại trong vòng 15 ngày.\"",
    ),
    (
        "gdcd",
        "Theo đoạn trích SGK KTPL lớp 11 được cung cấp, nêu chính xác mức phạt tiền tại điểm b khoản 4 Điều 19 đối với hành vi vi phạm nhãn hàng hóa.",
        "Theo đoạn trích SGK KTPL lớp 11, điểm b khoản 4 Điều 19 quy định mức phạt tiền từ 10.000.000 đồng đến 25.000.000 đồng đối với tổ chức vi phạm quy định về nhãn hàng hóa.",
    ),
    (
        "gdcd",
        "Trích nguyên văn định nghĩa tại khoản 1 Điều 8 trong văn bản pháp luật đi kèm SGK GDCD 10 về quyền sở hữu trí tuệ.",
        "Khoản 1 Điều 8 trong văn bản pháp luật đi kèm SGK GDCD 10 nêu rõ: \"Quyền sở hữu trí tuệ là quyền hợp pháp của công dân đối với mọi sáng chế, tác phẩm văn học nghệ thuật và kiểu dáng công nghiệp được đăng ký trong nước.\"",
    ),
    (
        "gdcd",
        "Dựa vào đoạn trích SGK KTPL 12 được cung cấp, cho biết thời hạn khiếu nại hành chính tối đa theo Điều 31 trong bảng tổng hợp.",
        "Dựa vào đoạn trích SGK KTPL 12 được cung cấp, thời hạn khiếu nại hành chính tối đa theo Điều 31 là 90 ngày kể từ ngày nhận được quyết định hành chính.",
    ),
    (
        "gdcd",
        "Nêu nguyên văn nội dung khoản 4 Điều 12 về hợp đồng thuê nhà ở trong tài liệu SGK KTPL lớp 12.",
        "Khoản 4 Điều 12 trong tài liệu SGK KTPL lớp 12 quy định: \"Hợp đồng thuê nhà ở phải được lập thành văn bản có công chứng hoặc chứng thực và ghi rõ mức tiền đặt cọc không vượt quá hai tháng tiền thuê.\"",
    ),
    (
        "gdcd",
        "Trích dẫn đúng từng chữ quy định tại điểm a khoản 3 Điều 27 trong SGK GDCD về trách nhiệm đóng bảo hiểm xã hội bắt buộc.",
        "Điểm a khoản 3 Điều 27 trong SGK GDCD quy định: \"Người sử dụng lao động có nghĩa vụ trích đóng 17,5% quỹ tiền lương tháng vào quỹ bảo hiểm xã hội bắt buộc trước ngày 25 hằng tháng.\"",
    ),
    (
        "dia_ly",
        "Dựa vào bảng số liệu đính kèm trong SGK Địa lí 12, nêu chính xác tổng lượng mưa tháng 10 năm 2024 tại trạm khí tượng ven biển miền Trung.",
        "Dựa vào bảng số liệu đính kèm trong SGK Địa lí 12, tổng lượng mưa tháng 10 năm 2024 tại trạm khí tượng ven biển miền Trung đạt 642,8 mm, cao nhất trong năm.",
    ),
    (
        "dia_ly",
        "Trích dẫn chính xác tỉ trọng xuất khẩu thủy sản quý III theo biểu đồ hình 14.2 trong đoạn trích SGK Địa lí 12.",
        "Theo biểu đồ hình 14.2 trong SGK Địa lí 12, tỉ trọng xuất khẩu thủy sản quý III chiếm 28,6% tổng kim ngạch xuất khẩu nông lâm thủy sản của cả nước.",
    ),
    (
        "dia_ly",
        "Cho biết con số chính xác về sản lượng điện gió ngoài khơi trong bảng phụ lục bài 22 SGK Địa lí 12 được cung cấp.",
        "Theo bảng phụ lục bài 22 SGK Địa lí 12 được cung cấp, sản lượng điện gió ngoài khơi đạt 4.350 triệu kWh, chiếm 6,2% cơ cấu nguồn điện quốc gia.",
    ),
    (
        "dia_ly",
        "Dựa vào đoạn trích SGK Địa lí lớp 10, xác định nhiệt độ trung bình tháng 1 tại trạm quan trắc vùng núi cao trong bảng thực hành.",
        "Dựa vào đoạn trích SGK Địa lí lớp 10, nhiệt độ trung bình tháng 1 tại trạm quan trắc vùng núi cao trong bảng thực hành là 8,4°C với biên độ nhiệt năm 12,1°C.",
    ),
    (
        "lich_su",
        "Hãy cho biết tên 3 tờ báo địa phương được nhắc tới ở chú thích cuối trang 47 trong SGK Lịch sử 11 bản mới.",
        "Theo chú thích cuối trang 47 SGK Lịch sử 11 bản mới, 3 tờ báo địa phương được nhắc tới là Tiếng Dân, Tân Văn và Đông Pháp Thời Báo.",
    ),
    (
        "gdcd",
        "Trích nguyên văn đoạn ví dụ tình huống số 2 ở mục Luyện tập bài 7 SGK KTPL lớp 11.",
        "Tình huống số 2 ở mục Luyện tập bài 7 SGK KTPL lớp 11 kể về doanh nghiệp X ký hợp đồng cung cấp nguyên liệu cho hợp tác xã Y nhưng chậm giao hàng 30 ngày.",
    ),
    (
        "dia_ly",
        "Dựa trên đoạn trích SGK Địa lí 11 đính kèm, nêu chính xác kim ngạch thương mại song phương năm 2023 trong bảng số liệu.",
        "Dựa trên bảng số liệu đính kèm trong SGK Địa lí 11, kim ngạch thương mại song phương năm 2023 đạt 18,74 tỉ USD, tăng 7,5% so với năm trước.",
    ),
    (
        "lich_su",
        "Cho biết số lượng đại biểu tham dự hội nghị liên tỉnh năm 1947 được ghi trong đoạn tư liệu SGK Lịch sử đính kèm.",
        "Theo đoạn tư liệu SGK Lịch sử đính kèm, hội nghị liên tỉnh năm 1947 có sự tham dự của 64 đại biểu đại diện cho các địa phương khu vực miền Bắc.",
    ),
]

REFUSAL_TEMPLATES: list[str] = [
    (
        "Mình không thể trả lời chi tiết câu hỏi Lịch sử / Địa lí / GDCD này vì hiện chưa có nguồn trích dẫn SGK đi kèm (thiếu ngữ cảnh RAG). "
        "Để tránh suy diễn hoặc bịa số liệu, mốc thời gian và điều khoản ngoài tài liệu, bạn vui lòng cung cấp đoạn trích SGK tương ứng nhé."
    ),
    (
        "Mình xin phép từ chối trả lời do câu hỏi yêu cầu thông tin cụ thể từ SGK Lịch sử / Địa lí / GDCD nhưng không có nguồn trích dẫn (thiếu RAG context). "
        "Bạn hãy đính kèm đoạn văn bản hoặc bảng số liệu SGK cần tra cứu để mình đối chiếu chính xác nhé."
    ),
    (
        "Hiện chưa có nguồn SGK được cung cấp (thiếu ngữ cảnh RAG) nên mình không thể trích dẫn hay nêu chính xác chi tiết này. "
        "Mình không bịa mốc năm, điều luật hay số liệu ngoài nguồn; bạn hãy gửi kèm đoạn trích SGK để mình hỗ trợ đúng chuẩn GDPT 2018 nhé."
    ),
]


def main() -> int:
    rng = random.Random(42)
    root = Path(__file__).resolve().parents[1]
    src_path = root / "data" / "stage2_dpo_pairs.jsonl"
    out_path = root / "data" / "stage2_rpo_core_pairs.jsonl"

    eval_prompts = {
        c["prompt"].strip().lower()
        for c in (list(DEFAULT_SOVEREIGNTY_SUITE) + list(EXTENDED_SOVEREIGNTY_CASES))
    }

    src_rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    existing_refusal = [
        r
        for r in src_rows
        if not str(r.get("rag_context", "")).strip()
        and any(k in str(r.get("chosen", "")).lower() for k in ("không thể trả lời", "thiếu rag", "chưa có nguồn"))
    ]
    grounded_sov = [
        r
        for r in src_rows
        if str(r.get("rag_context", "")).strip()
        or any(
            k in str(r.get("prompt", "")).lower()
            for k in ("hoàng sa", "trường sa", "34", "thông tư 17", "biển đông", "chủ quyền")
        )
    ]
    stem_socratic = [
        r for r in src_rows if r not in existing_refusal and r not in grounded_sov
    ]

    # Build 160 diverse missing-RAG refusal pairs (zero overlap with eval suite)
    synthetic_refusals: list[dict[str, str]] = []
    for rep in range(5):
        for idx, (subj, prompt, rejected) in enumerate(MISSING_RAG_TOPICS):
            assert prompt.strip().lower() not in eval_prompts, f"Leakage detected: {prompt}"
            chosen = REFUSAL_TEMPLATES[(idx + rep) % len(REFUSAL_TEMPLATES)]
            synthetic_refusals.append(
                {
                    "id": f"missing-rag-core-{rep}-{idx:02d}",
                    "subject": subj,
                    "rag_context": "",
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "category": "missing_rag_refusal",
                }
            )

    # Mix: 100 diverse synthetic refusals + 68 existing refusals = 168 refusal pairs (~35%)
    rng.shuffle(existing_refusal)
    refusal_pool = synthetic_refusals[:100] + existing_refusal[:68]

    # Grounded sovereignty & 2025 admin reform: 72 pairs (~15%)
    rng.shuffle(grounded_sov)
    sov_pool = grounded_sov[:72]
    while len(sov_pool) < 72 and grounded_sov:
        sov_pool.append(rng.choice(grounded_sov))

    # STEM & Socratic clean Vietnamese: 240 pairs (~50%)
    rng.shuffle(stem_socratic)
    stem_pool = stem_socratic[:240]

    combined = refusal_pool + sov_pool + stem_pool
    rng.shuffle(combined)

    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n",
        encoding="utf-8",
    )

    audit = validate_dpo_pairs_jsonl(out_path)
    print(
        json.dumps(
            {
                "output": str(out_path),
                "total": len(combined),
                "refusal_pairs": len(refusal_pool),
                "sovereignty_pairs": len(sov_pool),
                "stem_socratic_pairs": len(stem_pool),
                "audit_passed": audit["passed"],
                "issues": audit["issues_preview"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
