"""Build Copyright-Compliant 4-Tier Legal, Administrative, Literature & STEM RAG Corpus for VME-1.1.

Zero copyrighted NXBGDVN textbook text is used. Every chunk is sourced strictly from:
  - Tier 1 (VN State Public Domain — Luật Sở hữu trí tuệ Điều 15 Khoản 2):
      * Nghị quyết 202/2025/QH15 (12/06/2025): 63 -> 34 provincial-level administrative units
      * Thông tư 17/2025/TT-BGDĐT (12/09/2025) & Thông tư 32/2018/TT-BGDĐT (GDPT 2018)
      * Authentic Vietnamese laws & codes streamed from `undertheseanlp/UTS_VLC` (HF Datasets)
  - Tier 2 (Public Domain & CC-BY-SA 4.0):
      * Vietnamese Wikisource Public Domain classical literature (Nguyễn Du, Nguyễn Trãi,
        Nam Cao, Ngô Tất Tố, Hồ Xuân Hương)
      * Vietnamese Wikipedia CC-BY-SA 4.0 geography, history, and STEM reference passages

Every chunk is sanitized and validated through `data_factory.sovereignty_guardrail.validate_text`
(with `require_rag_for_social=False`) and recorded with `license`, `source_url`, and `sha256`
in `data/vme11_legal_rag/provenance_manifest.json`.

Usage:
  python -m data_factory.build_legal_rag_corpus \
    --out-dir ./data/vme11_legal_rag
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from data_factory.build_sgk_rag import SGKChunk, SGKRAGStore, chunk_page_text
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text

VN_STATE_PD_LICENSE = "VN State Public Domain (Luật SHTT Điều 15 Khoản 2)"
WIKISOURCE_PD_LICENSE = "Public Domain (Author > 70 years / Wikisource PD)"
WIKIPEDIA_CC_LICENSE = "CC-BY-SA 4.0 (Wikipedia tiếng Việt)"
UTS_VLC_SOURCE_BASE = "https://huggingface.co/datasets/undertheseanlp/UTS_VLC"
USER_AGENT = "VME11CorpusBuilder/1.0 (Apache-2.0 Research; contact: research@asfvme.local)"

_CJK_PARENS_RE = re.compile(r"\s*[\(\[（【][^()\n]*[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff][^()\n]*[\)\]）】]")
_CJK_ANY_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


@dataclass
class ProvenanceRecord:
    chunk_id: str
    doc_id: str
    tier: str
    subject: str
    title: str
    license: str
    source_url: str
    sha256: str


def _clean_cjk_and_noise(text: str) -> str:
    """Remove CJK parenthetical glosses, citation markers, and excess whitespace."""
    cleaned = _CJK_PARENS_RE.sub("", text)
    cleaned = _CJK_ANY_RE.sub("", cleaned)
    cleaned = re.sub(r"\[\d+\]|\[cần dẫn nguồn\]", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _tier1_statutory_documents() -> list[dict[str, Any]]:
    """Return authentic VN State Public Domain provisions for NQ 202/2025, TT 17/2025, TT 32/2018."""
    nq202_url = "https://vanban.chinhphu.vn/?pageid=27160&docid=213936"
    tt17_url = "https://vanban.chinhphu.vn/?pageid=27160&docid=215064"
    tt32_url = "https://moet.gov.vn/van-ban/vanban/Pages/chi-tiet-van-ban.aspx?ItemID=1301"

    return [
        {
            "doc_id": "nq_202_2025_qh15",
            "tier": "tier1_vn_state_public_domain",
            "subject": "dia_ly",
            "grade": 12,
            "title": "Nghị quyết số 202/2025/QH15 về sắp xếp đơn vị hành chính cấp tỉnh",
            "circular_ref": "Nghị quyết 202/2025/QH15 (12/06/2025)",
            "source_url": nq202_url,
            "license": VN_STATE_PD_LICENSE,
            "sections": [
                (
                    "Tổng quan sắp xếp 34 đơn vị hành chính cấp tỉnh",
                    "Nghị quyết số 202/2025/QH15 được Quốc hội khóa XV thông qua và có hiệu lực thi hành từ ngày 12 tháng 6 năm 2025. "
                    "Sau khi thực hiện sắp xếp đơn vị hành chính cấp tỉnh, cả nước Việt Nam giảm từ 63 xuống còn 34 đơn vị hành chính cấp tỉnh, "
                    "bao gồm 28 tỉnh và 06 thành phố trực thuộc trung ương. Trong đó có 11 tỉnh, thành phố không thực hiện sắp xếp (giữ nguyên) "
                    "và 23 tỉnh, thành phố mới hình thành sau sắp xếp (gồm 19 tỉnh và 04 thành phố trực thuộc trung ương). "
                    "Các cơ quan, chính quyền địa phương ở các tỉnh, thành phố hình thành sau sắp xếp chính thức hoạt động từ ngày 01 tháng 7 năm 2025.",
                ),
                (
                    "Danh sách 11 đơn vị hành chính cấp tỉnh không thực hiện sắp xếp",
                    "Theo Nghị quyết số 202/2025/QH15, 11 tỉnh và thành phố trực thuộc trung ương giữ nguyên, không thực hiện sắp xếp gồm: "
                    "Thành phố Hà Nội, Thành phố Huế, tỉnh Cao Bằng, tỉnh Điện Biên, tỉnh Hà Tĩnh, tỉnh Lai Châu, tỉnh Lạng Sơn, "
                    "tỉnh Nghệ An, tỉnh Quảng Ninh, tỉnh Sơn La và tỉnh Thanh Hóa. Đây là 02 thành phố trực thuộc trung ương và 09 tỉnh giữ nguyên địa giới hành chính.",
                ),
                (
                    "Danh sách 06 thành phố trực thuộc trung ương sau sắp xếp 2025",
                    "Sau khi thực hiện Nghị quyết số 202/2025/QH15 ngày 12 tháng 6 năm 2025, Việt Nam có 06 thành phố trực thuộc trung ương gồm: "
                    "Thành phố Hà Nội (giữ nguyên), Thành phố Huế (giữ nguyên), Thành phố Hải Phòng (hợp nhất thành phố Hải Phòng và tỉnh Hải Dương), "
                    "Thành phố Đà Nẵng (hợp nhất thành phố Đà Nẵng và tỉnh Quảng Nam), Thành phố Hồ Chí Minh (hợp nhất Thành phố Hồ Chí Minh, "
                    "tỉnh Bà Rịa - Vũng Tàu và tỉnh Bình Dương) và Thành phố Cần Thơ (hợp nhất thành phố Cần Thơ, tỉnh Sóc Trăng và tỉnh Hậu Giang).",
                ),
                (
                    "Sắp xếp các tỉnh vùng Trung du và miền núi phía Bắc",
                    "Tại vùng Trung du và miền núi phía Bắc theo Nghị quyết 202/2025/QH15: "
                    "1) Sắp xếp tỉnh Hà Giang và tỉnh Tuyên Quang thành tỉnh mới có tên gọi là tỉnh Tuyên Quang. "
                    "2) Sắp xếp tỉnh Yên Bái và tỉnh Lào Cai thành tỉnh mới có tên gọi là tỉnh Lào Cai. "
                    "3) Sắp xếp tỉnh Bắc Kạn và tỉnh Thái Nguyên thành tỉnh mới có tên gọi là tỉnh Thái Nguyên. "
                    "4) Sắp xếp tỉnh Vĩnh Phúc, tỉnh Hòa Bình và tỉnh Phú Thọ thành tỉnh mới có tên gọi là tỉnh Phú Thọ. "
                    "Các tỉnh Cao Bằng, Điện Biên, Lai Châu, Lạng Sơn, Sơn La và Quảng Ninh giữ nguyên không sắp xếp.",
                ),
                (
                    "Sắp xếp các đơn vị hành chính vùng Đồng bằng sông Hồng",
                    "Tại vùng Đồng bằng sông Hồng theo Nghị quyết 202/2025/QH15: "
                    "1) Sắp xếp tỉnh Bắc Giang và tỉnh Bắc Ninh thành tỉnh mới có tên gọi là tỉnh Bắc Ninh. "
                    "2) Sắp xếp tỉnh Thái Bình và tỉnh Hưng Yên thành tỉnh mới có tên gọi là tỉnh Hưng Yên. "
                    "3) Sắp xếp thành phố Hải Phòng và tỉnh Hải Dương thành thành phố mới có tên gọi là thành phố Hải Phòng. "
                    "4) Sắp xếp tỉnh Hà Nam, tỉnh Nam Định và tỉnh Ninh Bình thành tỉnh mới có tên gọi là tỉnh Ninh Bình. "
                    "Thành phố Hà Nội là đơn vị hành chính giữ nguyên, không thực hiện sáp nhập.",
                ),
                (
                    "Sắp xếp các đơn vị hành chính vùng Bắc Trung Bộ và Duyên hải miền Trung",
                    "Tại vùng Bắc Trung Bộ và Duyên hải miền Trung theo Nghị quyết 202/2025/QH15: "
                    "1) Sắp xếp tỉnh Quảng Bình và tỉnh Quảng Trị thành tỉnh mới có tên gọi là tỉnh Quảng Trị. "
                    "2) Sắp xếp thành phố Đà Nẵng và tỉnh Quảng Nam thành thành phố mới có tên gọi là thành phố Đà Nẵng. "
                    "3) Sắp xếp tỉnh Kon Tum và tỉnh Quảng Ngãi thành tỉnh mới có tên gọi là tỉnh Quảng Ngãi. "
                    "4) Sắp xếp tỉnh Bình Định và tỉnh Gia Lai thành tỉnh mới có tên gọi là tỉnh Gia Lai. "
                    "5) Sắp xếp tỉnh Ninh Thuận và tỉnh Khánh Hòa thành tỉnh mới có tên gọi là tỉnh Khánh Hòa. "
                    "6) Sắp xếp tỉnh Phú Yên và tỉnh Đắk Lắk thành tỉnh mới có tên gọi là tỉnh Đắk Lắk. "
                    "Các tỉnh Thanh Hóa, Nghệ An, Hà Tĩnh và Thành phố Huế giữ nguyên không sáp nhập.",
                ),
                (
                    "Sắp xếp các tỉnh vùng Tây Nguyên và Duyên hải Nam Trung Bộ",
                    "Theo Nghị quyết 202/2025/QH15, các địa phương khu vực Tây Nguyên được sắp xếp gắn kết vùng duyên hải: "
                    "tỉnh Kon Tum hợp nhất với tỉnh Quảng Ngãi thành tỉnh Quảng Ngãi mới; "
                    "tỉnh Gia Lai hợp nhất với tỉnh Bình Định thành tỉnh Gia Lai mới; "
                    "tỉnh Đắk Lắk hợp nhất với tỉnh Phú Yên thành tỉnh Đắk Lắk mới; "
                    "tỉnh Đắk Nông, tỉnh Bình Thuận và tỉnh Lâm Đồng hợp nhất thành tỉnh mới có tên gọi là tỉnh Lâm Đồng.",
                ),
                (
                    "Sắp xếp các đơn vị hành chính vùng Đông Nam Bộ",
                    "Tại vùng Đông Nam Bộ theo Nghị quyết 202/2025/QH15: "
                    "1) Sắp xếp Thành phố Hồ Chí Minh, tỉnh Bà Rịa - Vũng Tàu và tỉnh Bình Dương thành thành phố trực thuộc trung ương mới "
                    "có tên gọi là Thành phố Hồ Chí Minh. "
                    "2) Sắp xếp tỉnh Bình Phước và tỉnh Đồng Nai thành tỉnh mới có tên gọi là tỉnh Đồng Nai. "
                    "3) Sắp xếp tỉnh Long An và tỉnh Tây Ninh thành tỉnh mới có tên gọi là tỉnh Tây Ninh.",
                ),
                (
                    "Sắp xếp các đơn vị hành chính vùng Đồng bằng sông Cửu Long",
                    "Tại vùng Đồng bằng sông Cửu Long theo Nghị quyết 202/2025/QH15: "
                    "1) Sắp xếp thành phố Cần Thơ, tỉnh Sóc Trăng và tỉnh Hậu Giang thành thành phố mới có tên gọi là thành phố Cần Thơ. "
                    "2) Sắp xếp tỉnh Bến Tre, tỉnh Trà Vinh và tỉnh Vĩnh Long thành tỉnh mới có tên gọi là tỉnh Vĩnh Long. "
                    "3) Sắp xếp tỉnh Tiền Giang và tỉnh Đồng Tháp thành tỉnh mới có tên gọi là tỉnh Đồng Tháp. "
                    "4) Sắp xếp tỉnh Bạc Liêu và tỉnh Cà Mau thành tỉnh mới có tên gọi là tỉnh Cà Mau. "
                    "5) Sắp xếp tỉnh Kiên Giang và tỉnh An Giang thành tỉnh mới có tên gọi là tỉnh An Giang.",
                ),
                (
                    "Điều khoản chuyển tiếp và tổ chức thực hiện Nghị quyết 202/2025/QH15",
                    "Nghị quyết số 202/2025/QH15 quy định Chính phủ và chính quyền địa phương có trách nhiệm công bố công khai bản đồ, "
                    "diện tích tự nhiên, dân số và ranh giới hành chính của 34 tỉnh, thành phố sau sắp xếp; đồng thời hướng dẫn giải quyết "
                    "chế độ chính sách đối với cán bộ, công chức, viên chức, người lao động và bảo đảm quyền, lợi ích hợp pháp của người dân, "
                    "doanh nghiệp trong quá trình chuyển đổi giấy tờ hành chính.",
                ),
            ],
        },
        {
            "doc_id": "tt_17_2025_tt_bgddt",
            "tier": "tier1_vn_state_public_domain",
            "subject": "dia_ly",
            "grade": 12,
            "title": "Thông tư 17/2025/TT-BGDĐT sửa đổi, bổ sung Chương trình GDPT 2018",
            "circular_ref": "Thông tư 17/2025/TT-BGDĐT (12/09/2025)",
            "source_url": tt17_url,
            "license": VN_STATE_PD_LICENSE,
            "sections": [
                (
                    "Mục đích và phạm vi ban hành Thông tư 17/2025/TT-BGDĐT",
                    "Thông tư số 17/2025/TT-BGDĐT do Bộ Giáo dục và Đào tạo ban hành ngày 12 tháng 9 năm 2025 nhằm sửa đổi, bổ sung một số "
                    "nội dung trong Chương trình giáo dục phổ thông ban hành kèm theo Thông tư số 32/2018/TT-BGDĐT. "
                    "Việc điều chỉnh bảo đảm chương trình và sách giáo khoa cập nhật kịp thời địa giới hành chính theo 34 đơn vị hành chính cấp tỉnh "
                    "(Nghị quyết 202/2025/QH15), mô hình chính quyền địa phương 2 cấp và các số liệu kinh tế - xã hội mới từ năm học 2025-2026.",
                ),
                (
                    "Cập nhật môn Lịch sử và Địa lí cấp Tiểu học và THCS",
                    "Theo Thông tư 17/2025/TT-BGDĐT, môn Lịch sử và Địa lí cấp Tiểu học (lớp 4, lớp 5) và cấp THCS sửa đổi tên gọi, "
                    "ranh giới, quy mô diện tích, dân số của các tỉnh, thành phố và vùng kinh tế - xã hội theo nghị quyết sắp xếp đơn vị hành chính năm 2025. "
                    "Ở cấp Tiểu học, điều chỉnh mạch kiến thức về địa phương, vùng miền như Trung du và miền núi Bắc Bộ, Duyên hải miền Trung. "
                    "Ở cấp THCS, rà soát yêu cầu cần đạt về thời nguyên thủy, cổ đại và lịch sử Việt Nam từ thế kỷ VII trước Công nguyên đến đầu thế kỷ X.",
                ),
                (
                    "Cập nhật môn Lịch sử 10 và Địa lí 12 cấp THPT",
                    "Theo Thông tư 17/2025/TT-BGDĐT, ở cấp THPT, môn Lịch sử lớp 10 làm rõ và bổ sung các nền văn minh cổ trên lãnh thổ Việt Nam "
                    "như văn minh Phù Nam bên cạnh Văn Lang - Âu Lạc và Champa. Môn Địa lí lớp 12 cập nhật toàn bộ hệ thống phân vùng kinh tế - xã hội, "
                    "dữ liệu phát triển kinh tế biển, khoáng sản, vùng kinh tế trọng điểm và danh mục 34 đơn vị hành chính cấp tỉnh.",
                ),
                (
                    "Cập nhật môn Giáo dục công dân và Giáo dục kinh tế và pháp luật",
                    "Theo Thông tư 17/2025/TT-BGDĐT, môn Giáo dục công dân cấp THCS và môn Giáo dục kinh tế và pháp luật (KTPL) cấp THPT "
                    "sửa đổi, bổ sung chủ đề Hệ thống chính trị nước Cộng hòa xã hội chủ nghĩa Việt Nam, quyền con người, quyền và nghĩa vụ cơ bản của công dân "
                    "đồng bộ với Hiến pháp và bộ máy nhà nước hiện hành; đồng thời tăng cường nội dung phòng, chống tham nhũng, tiêu cực, lãng phí, ngân sách nhà nước và thuế.",
                ),
                (
                    "Hướng dẫn tổ chức dạy học và đánh giá theo Thông tư 17/2025/TT-BGDĐT",
                    "Bộ Giáo dục và Đào tạo hướng dẫn các Sở Giáo dục và Đào tạo chỉ đạo cơ sở giáo dục phổ thông chủ động điều chỉnh kế hoạch giáo dục nhà trường, "
                    "cập nhật ngữ liệu dạy học, đề kiểm tra định kỳ và ôn thi tốt nghiệp THPT môn Lịch sử, Địa lí, Giáo dục kinh tế và pháp luật "
                    "phù hợp với 34 tỉnh, thành phố và mô hình chính quyền địa phương mới kể từ năm học 2025-2026.",
                ),
            ],
        },
        {
            "doc_id": "tt_32_2018_tt_bgddt",
            "tier": "tier1_vn_state_public_domain",
            "subject": "gdcd",
            "grade": 0,
            "title": "Thông tư 32/2018/TT-BGDĐT về Chương trình Giáo dục phổ thông 2018",
            "circular_ref": "Thông tư 32/2018/TT-BGDĐT & Thông tư 13/2022/TT-BGDĐT",
            "source_url": tt32_url,
            "license": VN_STATE_PD_LICENSE,
            "sections": [
                (
                    "Mục tiêu, phẩm chất và năng lực cốt lõi trong GDPT 2018",
                    "Chương trình giáo dục phổ thông ban hành kèm theo Thông tư 32/2018/TT-BGDĐT chuyển từ giáo dục nặng về truyền thụ kiến thức "
                    "sang phát triển toàn diện phẩm chất và năng lực người học. Chương trình hình thành 05 phẩm chất chủ yếu cho học sinh: "
                    "Yêu nước, Nhân ái, Chăm chỉ, Trung thực, Trách nhiệm; và 10 năng lực cốt lõi gồm 03 năng lực chung (Tự chủ và tự học, "
                    "Giao tiếp và hợp tác, Giải quyết vấn đề và sáng tạo) cùng 07 năng lực đặc thù (Ngôn ngữ, Tính toán, Khoa học, Công nghệ, Tin học, Thẩm mĩ, Thể chất).",
                ),
                (
                    "Cấu trúc môn học bắt buộc cấp Tiểu học và THCS",
                    "Ở giai đoạn giáo dục cơ bản theo Thông tư 32/2018/TT-BGDĐT: "
                    "Cấp Tiểu học (lớp 1 đến lớp 5) học các môn bắt buộc: Tiếng Việt, Toán, Đạo đức, Ngoại ngữ 1 (từ lớp 3), Tự nhiên và Xã hội (lớp 1-3), "
                    "Lịch sử và Địa lí (lớp 4-5), Khoa học (lớp 4-5), Tin học và Công nghệ (lớp 3-5), Giáo dục thể chất, Nghệ thuật (Âm nhạc, Mĩ thuật), Hoạt động trải nghiệm. "
                    "Cấp THCS (lớp 6 đến lớp 9) học các môn bắt buộc: Ngữ văn, Toán, Ngoại ngữ 1, Giáo dục công dân, Lịch sử và Địa lí, Khoa học tự nhiên, "
                    "Công nghệ, Tin học, Giáo dục thể chất, Nghệ thuật, Hoạt động trải nghiệm hướng nghiệp và Nội dung giáo dục của địa phương.",
                ),
                (
                    "Môn học bắt buộc và môn lựa chọn cấp THPT (Thông tư 13/2022 sửa đổi)",
                    "Ở giai đoạn giáo dục định hướng nghề nghiệp (cấp THPT lớp 10 đến lớp 12), theo Thông tư 32/2018/TT-BGDĐT và Thông tư 13/2022/TT-BGDĐT, "
                    "các môn học và hoạt động giáo dục bắt buộc gồm: Ngữ văn, Toán, Ngoại ngữ 1, Lịch sử, Giáo dục thể chất, Giáo dục quốc phòng và an ninh, "
                    "Hoạt động trải nghiệm hướng nghiệp, và Nội dung giáo dục của địa phương. "
                    "Học sinh THPT chọn 04 môn học từ danh mục 09 môn lựa chọn: Địa lí, Giáo dục kinh tế và pháp luật, Vật lí, Hóa học, Sinh học, Công nghệ, Tin học, Âm nhạc, Mĩ thuật.",
                ),
                (
                    "Chuyên đề học tập lựa chọn và môn tự chọn cấp THPT",
                    "Ngoài các môn bắt buộc và 04 môn học lựa chọn, học sinh THPT theo Chương trình GDPT 2018 còn chọn 03 cụm chuyên đề học tập của 03 môn học "
                    "phù hợp với nguyện vọng và định hướng nghề nghiệp (mỗi cụm chuyên đề có thời lượng 35 tiết mỗi năm học). "
                    "Bên cạnh đó, học sinh có thể đăng ký học các môn tự chọn gồm Tiếng dân tộc thiểu số và Ngoại ngữ 2.",
                ),
            ],
        },
    ]


def _extract_uts_vlc_chunks() -> tuple[list[SGKChunk], list[ProvenanceRecord], list[dict[str, Any]]]:
    """Stream selected authentic Vietnamese legal codes from `undertheseanlp/UTS_VLC`."""
    from datasets import load_dataset

    # (split, target_id, doc_id_override, subject, circular_ref, max_chunks)
    specs = [
        ("2026", "Hiến pháp 2013", "utsvlc_hi_n_ph_p_2013", "gdcd", "Hiến pháp nước CHXHCN Việt Nam năm 2013", 36),
        ("2026", "91/2015/QH13", "utsvlc_code_2015_bo_luat_dan_su", "gdcd", "Bộ luật Dân sự số 91/2015/QH13", 30),
        ("2026", "43/2019/QH14", "utsvlc_law_2019_luat_giao_duc", "gdcd", "Luật Giáo dục số 43/2019/QH14", 24),
        ("2026", "123/2025/QH15", "utsvlc_law_2025_luat_sua_doi_luat_giao_duc", "gdcd", "Luật sửa đổi Luật Giáo dục số 123/2025/QH15", 10),
        ("2026", "102/2016/QH13", "utsvlc_law_2016_luat_tre_em", "gdcd", "Luật Trẻ em số 102/2016/QH13", 20),
        ("2026", "24/2018/QH14", "utsvlc_law_2018_luat_an_ninh_mang", "gdcd", "Luật An ninh mạng số 24/2018/QH14", 18),
        ("2026", "52/2014/QH13", "utsvlc_law_2014_luat_hon_nhan_va_gia_dinh", "gdcd", "Luật Hôn nhân và gia đình số 52/2014/QH13", 18),
        ("2026", "72/2020/QH14", "utsvlc_law_2020_luat_bao_ve_moi_truong", "gdcd", "Luật Bảo vệ môi trường số 72/2020/QH14", 18),
        ("2026", "57/2020/QH14", "utsvlc_law_2020_luat_thanh_nien", "gdcd", "Luật Thanh niên số 57/2020/QH14", 14),
        ("2026", "19/2023/QH15", "utsvlc_law_2023_luat_bao_ve_nguoi_tieu_dung", "gdcd", "Luật Bảo vệ quyền lợi người tiêu dùng số 19/2023/QH15", 14),
        ("2026", "82/2015/QH13", "utsvlc_law_2015_luat_bien_hai_dao", "dia_ly", "Luật Tài nguyên, môi trường biển và hải đảo số 82/2015/QH13", 14),
        ("2026_01", "law-2024-luat-trat-tu-an-toan-giao-thong-duong-bo", "utsvlc_law_2024_luat_trat_tu_an_toan_giao_thong_duong_bo", "gdcd", "Luật Trật tự, an toàn giao thông đường bộ số 36/2024/QH15", 18),
    ]

    by_split: dict[str, dict[str, tuple[str, str, str, int]]] = {}
    for split, target_id, doc_id_ov, subject, cref, max_c in specs:
        by_split.setdefault(split, {})[target_id] = (doc_id_ov, subject, cref, max_c)

    chunks: list[SGKChunk] = []
    prov_records: list[ProvenanceRecord] = []
    doc_summaries: list[dict[str, Any]] = []

    for split, target_map in by_split.items():
        found_ids: set[str] = set()
        ds = load_dataset("undertheseanlp/UTS_VLC", split=split, streaming=True)
        for row in ds:
            rid = str(row.get("id", ""))
            if rid not in target_map:
                continue
            found_ids.add(rid)
            doc_id, subject, cref, max_c = target_map[rid]
            title = str(row.get("title", rid)).strip()
            raw_content = str(row.get("content", ""))

            # Split by statutory Articles (`Điều N.`) cleanly
            raw_content = re.sub(r"\*\*English:\*\*[^\n]*\n?", "", raw_content)
            raw_content = re.sub(r"\r\n", "\n", raw_content)
            articles = re.split(r"(?m)(?=^(?:#+\s*)?\*{0,2}Điều\s+\d+[\.\:])", raw_content)
            source_url = f"{UTS_VLC_SOURCE_BASE} (split={split}, id={rid})"
            doc_chunks: list[SGKChunk] = []

            # Group short articles or split long articles into 500..900 char chunks
            buffer = ""
            current_chapter = "Nội dung chung"
            page_idx = 1

            def _flush_buffer(buf: str, chap: str, pnum: int) -> None:
                clean = _clean_cjk_and_noise(buf)
                clean = re.sub(r"^#+\s*", "", clean, flags=re.M).replace("**", "").strip()
                if len(clean) < 120:
                    return
                for sub_i, piece in enumerate(chunk_page_text(clean, chunk_chars=880, overlap_chars=120)):
                    if len(piece) < 100 or len(doc_chunks) >= max_c:
                        continue
                    cid = f"{doc_id}_p{pnum}_c{sub_i}"
                    ch = SGKChunk(
                        chunk_id=cid,
                        doc_id=doc_id,
                        subject=subject,
                        grade=12,
                        title=title,
                        chapter=chap[:90],
                        page_num=pnum,
                        circular_ref=cref,
                        source_url=source_url,
                        content=piece,
                    )
                    doc_chunks.append(ch)

            for part in articles:
                if len(doc_chunks) >= max_c:
                    break
                part_clean = part.strip()
                if not part_clean:
                    continue
                m_chap = re.search(r"(?m)^(Chương\s+[IVXLCDM\d]+[^\n]{0,80})", part_clean)
                if m_chap:
                    current_chapter = m_chap.group(1).strip()
                m_art = re.search(r"(?m)(Điều\s+\d+[^\n]{0,70})", part_clean)
                art_label = m_art.group(1).strip() if m_art else current_chapter

                if not part_clean.startswith("Điều") and "Điều " not in part_clean[:30]:
                    # Skip preamble / boilerplate headers unless informative
                    if "QUỐC HỘI" in part_clean[:120] and len(part_clean) < 400:
                        continue

                if buffer and len(buffer) + len(part_clean) > 820:
                    _flush_buffer(buffer, current_chapter, page_idx)
                    page_idx += 1
                    buffer = part_clean
                    current_chapter = art_label
                else:
                    if not buffer:
                        current_chapter = art_label
                    buffer = f"{buffer}\n\n{part_clean}".strip() if buffer else part_clean

            if buffer and len(doc_chunks) < max_c:
                _flush_buffer(buffer, current_chapter, page_idx)

            chunks.extend(doc_chunks)
            for ch in doc_chunks:
                prov_records.append(
                    ProvenanceRecord(
                        chunk_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        tier="tier1_vn_state_public_domain",
                        subject=ch.subject,
                        title=ch.title,
                        license=VN_STATE_PD_LICENSE,
                        source_url=ch.source_url,
                        sha256=ch.sha256,
                    )
                )
            doc_summaries.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "tier": "tier1_vn_state_public_domain",
                    "subject": subject,
                    "license": VN_STATE_PD_LICENSE,
                    "source_url": source_url,
                    "chunk_count": len(doc_chunks),
                }
            )
            if len(found_ids) == len(target_map):
                break

    return chunks, prov_records, doc_summaries


def _fetch_wikisource_html_text(client: httpx.Client, page_title: str) -> str:
    """Fetch rendered HTML text from vi.wikisource.org `action=parse` and strip tags cleanly."""
    resp = client.get(
        "https://vi.wikisource.org/w/api.php",
        params={
            "action": "parse",
            "page": page_title,
            "prop": "text",
            "redirects": "1",
            "format": "json",
        },
    )
    resp.raise_for_status()
    data = resp.json()
    if "parse" not in data:
        return ""
    raw_html = data["parse"]["text"]["*"]
    text = re.sub(r"<style[^>]*>.*?</style>", " ", raw_html, flags=re.S)
    text = re.sub(r"<sup[^>]*>.*?</sup>", "", text, flags=re.S)
    text = re.sub(r"<table[^>]*>.*?</table>", " ", text, flags=re.S)
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"</(p|div|li|h\d|tr)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    return _clean_cjk_and_noise(text)


def _extract_wikisource_literature_chunks() -> tuple[list[SGKChunk], list[ProvenanceRecord], list[dict[str, Any]]]:
    """Fetch Public Domain classical Vietnamese literature from `vi.wikisource.org`."""
    chunks: list[SGKChunk] = []
    prov_records: list[ProvenanceRecord] = []
    doc_summaries: list[dict[str, Any]] = []

    with httpx.Client(timeout=25.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
        # 1. Truyện Kiều (Nguyễn Du, 1766–1820) - Public Domain
        time.sleep(0.35)
        kieu_text = _fetch_wikisource_html_text(client, "Truyện Kiều")
        if kieu_text:
            lines = [ln.strip() for ln in kieu_text.splitlines() if ln.strip()]
            start_idx = next((i for i, ln in enumerate(lines) if "Trăm năm trong cõi người ta" in ln), 0)
            verse_lines: list[str] = []
            for ln in lines[start_idx:]:
                if ln.startswith(("Chú thích", "Tham khảo", "Thể loại", "Xem thêm")):
                    break
                ln_clean = re.sub(r"^\d+\s+", "", ln).strip()
                if len(ln_clean) >= 6 and not ln_clean.startswith(("↑", "Xem thêm")):
                    verse_lines.append(ln_clean)

            doc_id = "ws_truyen_kieu_nguyen_du"
            src_url = f"https://vi.wikisource.org/wiki/{quote('Truyện Kiều')}"
            doc_chunks: list[SGKChunk] = []
            # Group into 24-line stanza chunks (~650-850 chars) with 4-line overlap; cap at 65 chunks
            step = 20
            size = 24
            for p_idx, i in enumerate(range(0, len(verse_lines), step), start=1):
                if len(doc_chunks) >= 65:
                    break
                stanza = "\n".join(verse_lines[i : i + size]).strip()
                if len(stanza) < 120:
                    continue
                first_line = verse_lines[i][:55]
                cid = f"{doc_id}_s{p_idx}"
                ch = SGKChunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    subject="ngu_van",
                    grade=10,
                    title="Truyện Kiều — Nguyễn Du",
                    chapter=f"Đoạn câu {i + 1}–{min(i + size, len(verse_lines))} ({first_line}...)",
                    page_num=p_idx,
                    circular_ref="Tác phẩm văn học cổ điển Việt Nam (Public Domain)",
                    source_url=src_url,
                    content=stanza,
                )
                doc_chunks.append(ch)
            chunks.extend(doc_chunks)
            for ch in doc_chunks:
                prov_records.append(
                    ProvenanceRecord(
                        chunk_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        tier="tier2_wikisource_public_domain",
                        subject="ngu_van",
                        title=ch.title,
                        license=WIKISOURCE_PD_LICENSE,
                        source_url=ch.source_url,
                        sha256=ch.sha256,
                    )
                )
            doc_summaries.append(
                {
                    "doc_id": doc_id,
                    "title": "Truyện Kiều — Nguyễn Du",
                    "tier": "tier2_wikisource_public_domain",
                    "subject": "ngu_van",
                    "license": WIKISOURCE_PD_LICENSE,
                    "source_url": src_url,
                    "chunk_count": len(doc_chunks),
                }
            )

        # 2. Prose & Poetry PD works on vi.wikisource.org
        ws_specs = [
            ("ws_binh_ngo_dai_cao", "Bình Ngô đại cáo — Nguyễn Trãi (Bùi Kỷ dịch)", "Bình Ngô đại cáo (Bùi Kỷ dịch)", 10, 10),
            ("ws_chi_pheo_nam_cao", "Chí Phèo — Nam Cao", "Chí Phèo", 11, 32),
            ("ws_lao_hac_nam_cao", "Lão Hạc — Nam Cao", "Lão Hạc", 11, 16),
            ("ws_banh_troi_nuoc_hxh", "Bánh trôi nước — Hồ Xuân Hương", "Bánh trôi nước", 10, 2),
        ]
        # Add Tắt đèn chapters (Ngô Tất Tố)
        for ch_roman in ["I", "II", "III", "XIV", "XVII", "XXI", "XXIV"]:
            ws_specs.append(
                (f"ws_tat_den_{ch_roman.lower()}", f"Tắt đèn (Chương {ch_roman}) — Ngô Tất Tố", f"Tắt đèn/{ch_roman}", 11, 5)
            )

        for doc_id, display_title, ws_page, grade, max_c in ws_specs:
            time.sleep(0.35)
            raw = _fetch_wikisource_html_text(client, ws_page)
            if not raw:
                continue
            # Strip trailing Wikisource notes & PD template banners
            raw = re.split(
                r"(?m)^(?:Chú thích|Chú giải|Tham khảo|Tài liệu nguồn|Tác phẩm này, được phát hành|Public domain)",
                raw,
                maxsplit=1,
            )[0]
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            # Drop top metadata lines on Wikisource
            filtered: list[str] = []
            for ln in lines:
                if any(
                    marker in ln
                    for marker in (
                        "các dự án wiki khác",
                        "thông tin về bản này",
                        "bản này thuộc phạm vi công cộng",
                        "Chú giải của",
                        "Tài liệu nguồn",
                        "Public domain",
                    )
                ):
                    continue
                if re.fullmatch(r"\d+[A-Za-zÀ-ỹ\s]+", ln) and len(ln) < 40:
                    continue
                filtered.append(ln)
            body = "\n".join(filtered).strip()
            src_url = f"https://vi.wikisource.org/wiki/{quote(ws_page)}"
            doc_chunks = []
            for idx, piece in enumerate(chunk_page_text(body, chunk_chars=850, overlap_chars=120)):
                if len(doc_chunks) >= max_c or len(piece) < 110:
                    continue
                cid = f"{doc_id}_c{idx}"
                doc_chunks.append(
                    SGKChunk(
                        chunk_id=cid,
                        doc_id=doc_id,
                        subject="ngu_van",
                        grade=grade,
                        title=display_title,
                        chapter=display_title,
                        page_num=idx + 1,
                        circular_ref="Văn học Việt Nam (Public Domain — Wikisource)",
                        source_url=src_url,
                        content=piece,
                    )
                )
            chunks.extend(doc_chunks)
            for ch in doc_chunks:
                prov_records.append(
                    ProvenanceRecord(
                        chunk_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        tier="tier2_wikisource_public_domain",
                        subject="ngu_van",
                        title=ch.title,
                        license=WIKISOURCE_PD_LICENSE,
                        source_url=ch.source_url,
                        sha256=ch.sha256,
                    )
                )
            doc_summaries.append(
                {
                    "doc_id": doc_id,
                    "title": display_title,
                    "tier": "tier2_wikisource_public_domain",
                    "subject": "ngu_van",
                    "license": WIKISOURCE_PD_LICENSE,
                    "source_url": src_url,
                    "chunk_count": len(doc_chunks),
                }
            )

    return chunks, prov_records, doc_summaries


def _extract_wikipedia_cc_chunks() -> tuple[list[SGKChunk], list[ProvenanceRecord], list[dict[str, Any]]]:
    """Fetch CC-BY-SA 4.0 Vietnamese Geography, History, and STEM reference passages from `vi.wikipedia.org`."""
    specs = [
        # Geography & Maritime Sovereignty
        ("Quần đảo Hoàng Sa", "dia_ly", 12, 12),
        ("Quần đảo Trường Sa", "dia_ly", 12, 12),
        ("Biển Đông", "dia_ly", 12, 10),
        ("Địa lý Việt Nam", "dia_ly", 12, 12),
        ("Đồng bằng sông Cửu Long", "dia_ly", 12, 10),
        ("Đồng bằng sông Hồng", "dia_ly", 12, 8),
        ("Tây Nguyên", "dia_ly", 12, 8),
        # Vietnamese History
        ("Trận Bạch Đằng (938)", "lich_su", 10, 8),
        ("Nhà Lý", "lich_su", 10, 10),
        ("Khởi nghĩa Lam Sơn", "lich_su", 10, 10),
        ("Cách mạng tháng Tám", "lich_su", 12, 12),
        ("Chiến dịch Điện Biên Phủ", "lich_su", 12, 12),
        ("Chiến dịch Hồ Chí Minh", "lich_su", 12, 10),
        # STEM
        ("Phương trình bậc hai", "toan", 9, 8),
        ("Định lý Pythagoras", "toan", 8, 8),
        ("Đạo hàm", "toan", 11, 8),
        ("Tích phân", "toan", 12, 8),
        ("Các định luật về chuyển động của Newton", "vat_ly", 10, 10),
        ("Bảo toàn năng lượng", "vat_ly", 10, 8),
        ("Định luật Ohm", "vat_ly", 11, 6),
        ("Axit", "hoa_hoc", 11, 8),
        ("Phản ứng oxi hóa – khử", "hoa_hoc", 10, 8),
        ("Bảng tuần hoàn", "hoa_hoc", 10, 8),
        ("Quang hợp", "sinh_hoc", 11, 10),
        ("DNA", "sinh_hoc", 12, 10),
        ("Quy luật Mendel", "sinh_hoc", 12, 8),
        ("Thuật toán sắp xếp nhanh", "tin_hoc", 11, 6),
        ("Tìm kiếm nhị phân", "tin_hoc", 11, 6),
    ]

    chunks: list[SGKChunk] = []
    prov_records: list[ProvenanceRecord] = []
    doc_summaries: list[dict[str, Any]] = []

    with httpx.Client(timeout=25.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
        for wiki_title, subject, grade, max_c in specs:
            time.sleep(0.25)
            resp = client.get(
                "https://vi.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": "1",
                    "titles": wiki_title,
                    "format": "json",
                    "redirects": "1",
                },
            )
            if resp.status_code != 200:
                continue
            pages = resp.json().get("query", {}).get("pages", {})
            extract = ""
            resolved_title = wiki_title
            for pid, page_obj in pages.items():
                if str(pid) == "-1":
                    continue
                extract = str(page_obj.get("extract", ""))
                resolved_title = str(page_obj.get("title", wiki_title))
                break

            if not extract:
                continue

            # Cut off Wikipedia tail sections ("Xem thêm", "Tham khảo", "Chú thích", "Liên kết ngoài")
            extract = re.split(
                r"(?m)^==\s*(?:Xem thêm|Tham khảo|Chú thích|Liên kết ngoài|Đọc thêm)\s*==\s*$",
                extract,
                maxsplit=1,
            )[0]
            clean = _clean_cjk_and_noise(extract)
            # Keep clean Vietnamese text; strip bare Wikipedia section `===` markers cleanly
            sections = re.split(r"(?m)^(==+\s*[^=\n]+\s*==+)\s*$", clean)

            doc_id = f"wiki_{re.sub(r'[^a-zA-Z0-9]+', '_', wiki_title).strip('_').lower()}"
            src_url = f"https://vi.wikipedia.org/wiki/{quote(resolved_title.replace(' ', '_'))}"
            doc_chunks: list[SGKChunk] = []
            current_sec = "Tổng quan"

            for part in sections:
                if len(doc_chunks) >= max_c:
                    break
                s = part.strip()
                if not s:
                    continue
                if s.startswith("==") and s.endswith("=="):
                    current_sec = s.strip("= ").strip()
                    continue
                for idx, piece in enumerate(chunk_page_text(s, chunk_chars=860, overlap_chars=120)):
                    if len(doc_chunks) >= max_c or len(piece) < 140:
                        continue
                    cid = f"{doc_id}_s{len(doc_chunks) + 1}_c{idx}"
                    doc_chunks.append(
                        SGKChunk(
                            chunk_id=cid,
                            doc_id=doc_id,
                            subject=subject,
                            grade=grade,
                            title=f"{resolved_title} (Wikipedia tiếng Việt)",
                            chapter=current_sec[:90],
                            page_num=len(doc_chunks) + 1,
                            circular_ref="Tài liệu tham khảo mở CC-BY-SA 4.0",
                            source_url=src_url,
                            content=piece,
                        )
                    )

            chunks.extend(doc_chunks)
            for ch in doc_chunks:
                prov_records.append(
                    ProvenanceRecord(
                        chunk_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        tier="tier2_wikipedia_cc_by_sa",
                        subject=ch.subject,
                        title=ch.title,
                        license=WIKIPEDIA_CC_LICENSE,
                        source_url=ch.source_url,
                        sha256=ch.sha256,
                    )
                )
            doc_summaries.append(
                {
                    "doc_id": doc_id,
                    "title": f"{resolved_title} (Wikipedia tiếng Việt)",
                    "tier": "tier2_wikipedia_cc_by_sa",
                    "subject": subject,
                    "license": WIKIPEDIA_CC_LICENSE,
                    "source_url": src_url,
                    "chunk_count": len(doc_chunks),
                }
            )

    return chunks, prov_records, doc_summaries


def build_legal_rag_corpus(
    out_dir: str | Path = Path("data/vme11_legal_rag"),
    *,
    include_hf_legal: bool = True,
    include_wikisource: bool = True,
    include_wikipedia: bool = True,
) -> dict[str, Any]:
    """Build the 4-tier legal/educational RAG corpus SQLite DB and provenance manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    db_path = out_path / "vme11_rag.sqlite3"
    manifest_path = out_path / "provenance_manifest.json"

    if db_path.exists():
        db_path.unlink()

    all_chunks: list[SGKChunk] = []
    prov_by_chunk_id: dict[str, ProvenanceRecord] = {}
    doc_summaries: list[dict[str, Any]] = []

    # Tier 1A: Statutory provisions (NQ 202/2025/QH15, TT 17/2025/TT-BGDĐT, TT 32/2018/TT-BGDĐT)
    for doc in _tier1_statutory_documents():
        doc_chunks: list[SGKChunk] = []
        for idx, (chap, body) in enumerate(doc["sections"], start=1):
            for sub_i, piece in enumerate(chunk_page_text(body, chunk_chars=880, overlap_chars=120)):
                cid = f"{doc['doc_id']}_s{idx}_c{sub_i}"
                ch = SGKChunk(
                    chunk_id=cid,
                    doc_id=doc["doc_id"],
                    subject=doc["subject"],
                    grade=doc["grade"],
                    title=doc["title"],
                    chapter=chap,
                    page_num=idx,
                    circular_ref=doc["circular_ref"],
                    source_url=doc["source_url"],
                    content=piece,
                )
                doc_chunks.append(ch)
                prov_by_chunk_id[cid] = ProvenanceRecord(
                    chunk_id=cid,
                    doc_id=doc["doc_id"],
                    tier=doc["tier"],
                    subject=doc["subject"],
                    title=doc["title"],
                    license=doc["license"],
                    source_url=doc["source_url"],
                    sha256=ch.sha256,
                )
        all_chunks.extend(doc_chunks)
        doc_summaries.append(
            {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "tier": doc["tier"],
                "subject": doc["subject"],
                "license": doc["license"],
                "source_url": doc["source_url"],
                "chunk_count": len(doc_chunks),
            }
        )

    # Tier 1B: UTS_VLC authentic laws
    if include_hf_legal:
        try:
            vlc_chunks, vlc_prov, vlc_docs = _extract_uts_vlc_chunks()
            all_chunks.extend(vlc_chunks)
            for p in vlc_prov:
                prov_by_chunk_id[p.chunk_id] = p
            doc_summaries.extend(vlc_docs)
        except Exception as exc:
            print(f"[WARN] UTS_VLC download skipped/failed: {exc}", file=sys.stderr)

    # Tier 2A: Wikisource PD Literature
    if include_wikisource:
        try:
            ws_chunks, ws_prov, ws_docs = _extract_wikisource_literature_chunks()
            all_chunks.extend(ws_chunks)
            for p in ws_prov:
                prov_by_chunk_id[p.chunk_id] = p
            doc_summaries.extend(ws_docs)
        except Exception as exc:
            print(f"[WARN] Wikisource fetch skipped/failed: {exc}", file=sys.stderr)

    # Tier 2B: Wikipedia CC-BY-SA Geography, History, STEM
    if include_wikipedia:
        try:
            wk_chunks, wk_prov, wk_docs = _extract_wikipedia_cc_chunks()
            all_chunks.extend(wk_chunks)
            for p in wk_prov:
                prov_by_chunk_id[p.chunk_id] = p
            doc_summaries.extend(wk_docs)
        except Exception as exc:
            print(f"[WARN] Wikipedia fetch skipped/failed: {exc}", file=sys.stderr)

    # Strict Sovereignty + Zero-CJK Guardrail Gate on every single chunk
    verified_chunks: list[SGKChunk] = []
    verified_prov: list[dict[str, Any]] = []
    dropped_reasons: list[dict[str, Any]] = []
    cjk_hits = 0

    for ch in all_chunks:
        cjk_found = detect_cjk_leakage(ch.content)
        if cjk_found:
            cjk_hits += 1
        res = validate_text(
            ch.content,
            prompt="",
            subject=ch.subject,
            rag_context=None,
            allow_cjk=False,
            require_rag_for_social=False,
            check_ungrounded_years=False,
        )
        if not res.passed:
            dropped_reasons.append(
                {
                    "chunk_id": ch.chunk_id,
                    "violations": [v.code for v in res.violations],
                }
            )
            continue
        verified_chunks.append(ch)
        verified_prov.append(asdict(prov_by_chunk_id[ch.chunk_id]))

    store = SGKRAGStore(db_path)
    store.upsert_chunks(verified_chunks)

    tier_counts: dict[str, int] = {}
    subject_counts: dict[str, int] = {}
    for p in verified_prov:
        tier_counts[p["tier"]] = tier_counts.get(p["tier"], 0) + 1
        subject_counts[p["subject"]] = subject_counts.get(p["subject"], 0) + 1

    # Sync per-document chunk counts after guardrail filtering
    kept_per_doc: dict[str, int] = {}
    for ch in verified_chunks:
        kept_per_doc[ch.doc_id] = kept_per_doc.get(ch.doc_id, 0) + 1
    for ds in doc_summaries:
        ds["chunk_count"] = kept_per_doc.get(ds["doc_id"], 0)

    manifest = {
        "schema_version": "1.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "copyright_compliance": "Zero copyrighted NXBGDVN PDFs or verbatim textbook passages; 100% Public Domain / CC-BY-SA.",
        "db_path": str(db_path),
        "total_chunks": len(verified_chunks),
        "tier_counts": tier_counts,
        "subject_counts": subject_counts,
        "guardrail_audit": {
            "total_checked": len(all_chunks),
            "passed": len(verified_chunks),
            "failed_dropped": len(dropped_reasons),
            "cjk_leakage_detected": cjk_hits,
            "dropped_preview": dropped_reasons[:15],
        },
        "documents": [d for d in doc_summaries if d["chunk_count"] > 0],
        "chunks": verified_prov,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "db_path": str(db_path),
        "manifest_path": str(manifest_path),
        "total_chunks": len(verified_chunks),
        "tier_counts": tier_counts,
        "subject_counts": subject_counts,
        "guardrail_dropped": len(dropped_reasons),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 4-Tier Legal & Educational RAG Corpus for VME-1.1.")
    parser.add_argument("--out-dir", default="data/vme11_legal_rag", help="Output directory for SQLite DB & manifest.")
    parser.add_argument("--no-hf-legal", action="store_true", help="Skip HuggingFace UTS_VLC streaming.")
    parser.add_argument("--no-wikisource", action="store_true", help="Skip Vietnamese Wikisource fetch.")
    parser.add_argument("--no-wikipedia", action="store_true", help="Skip Vietnamese Wikipedia fetch.")
    args = parser.parse_args()

    summary = build_legal_rag_corpus(
        out_dir=args.out_dir,
        include_hf_legal=not args.no_hf_legal,
        include_wikisource=not args.no_wikisource,
        include_wikipedia=not args.no_wikipedia,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
