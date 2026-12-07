"""50-Query Vietnamese Educational RAG Benchmark & 4-Way Live Ablation (`benchmark_hybrid_rag.py`).

Evaluates 4 retrieval pipelines over `data/vme11_legal_rag/vme11_rag.sqlite3`:
  1. `fts5_only`                           — Offline SQLite FTS5 BM25 baseline
  2. `hybrid_azure_cohere_v5_pro`          — FTS5 + Cohere-Embed-V5-Pro + RRF + Cohere-rerank-v5-pro (Azure)
  3. `hybrid_openrouter_qwen3_cohere5`     — FTS5 + qwen/qwen3-embedding-8b + RRF + cohere/rerank-5-pro (OpenRouter)
  4. `hybrid_openrouter_voyage4_rerank3`   — FTS5 + mongodb/voyage-4-large + RRF + mongodb/rerank-3 (OpenRouter)

Measures Recall@5, Hit@5, MRR@5, nDCG@5, and query latency (ms), writing exact live results to
`outputs/vme11_rag_ablation.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_factory.build_sgk_rag import SGKChunk, SGKRAGStore


@dataclass(frozen=True)
class BenchmarkQuery:
    query_id: str
    category: str
    query_type: str  # "standard" | "synonym_hard"
    query: str
    doc_ids: tuple[str, ...]
    any_substrings: tuple[str, ...]


BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    # =========================================================================
    # 1. 34-Province Administrative Reform (Nghị quyết 202/2025/QH15) — 10 queries
    # =========================================================================
    BenchmarkQuery(
        query_id="adm_01",
        category="admin_34_provinces",
        query_type="standard",
        query="Nghị quyết 202/2025/QH15 sắp xếp cả nước còn bao nhiêu tỉnh và thành phố trực thuộc trung ương?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("34 đơn vị hành chính cấp tỉnh",),
    ),
    BenchmarkQuery(
        query_id="adm_02",
        category="admin_34_provinces",
        query_type="standard",
        query="Danh sách 11 tỉnh thành phố giữ nguyên không thực hiện sắp xếp năm 2025",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("11 tỉnh và thành phố trực thuộc trung ương giữ nguyên",),
    ),
    BenchmarkQuery(
        query_id="adm_03",
        category="admin_34_provinces",
        query_type="standard",
        query="Thành phố Đà Nẵng sáp nhập với tỉnh nào theo Nghị quyết 202/2025/QH15?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("thành phố Đà Nẵng và tỉnh Quảng Nam",),
    ),
    BenchmarkQuery(
        query_id="adm_04",
        category="admin_34_provinces",
        query_type="standard",
        query="Tỉnh Lâm Đồng mới được hợp nhất từ những tỉnh nào?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("Đắk Nông, tỉnh Bình Thuận và tỉnh Lâm Đồng",),
    ),
    BenchmarkQuery(
        query_id="adm_05",
        category="admin_34_provinces",
        query_type="standard",
        query="Những địa phương nào hợp nhất thành Thành phố Cần Thơ mới ở Đồng bằng sông Cửu Long?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("Cần Thơ, tỉnh Sóc Trăng và tỉnh Hậu Giang",),
    ),
    BenchmarkQuery(
        query_id="adm_06",
        category="admin_34_provinces",
        query_type="synonym_hard",
        query="Cải cách địa giới phía Nam gom những địa phương nào thành siêu đô thị Sài Gòn mở rộng?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("Bà Rịa - Vũng Tàu và tỉnh Bình Dương",),
    ),
    BenchmarkQuery(
        query_id="adm_07",
        category="admin_34_provinces",
        query_type="synonym_hard",
        query="Những đô thị trực thuộc trung ương nào tồn tại sau cuộc tinh gọn địa giới giữa năm 2025?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("06 thành phố trực thuộc trung ương gồm",),
    ),
    BenchmarkQuery(
        query_id="adm_08",
        category="admin_34_provinces",
        query_type="synonym_hard",
        query="Thủ phủ vùng đất Tổ ở miền Bắc gom ba địa phương nào thành một?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("Vĩnh Phúc, tỉnh Hòa Bình và tỉnh Phú Thọ",),
    ),
    BenchmarkQuery(
        query_id="adm_09",
        category="admin_34_provinces",
        query_type="synonym_hard",
        query="Cụm vùng trũng châu thổ sông Hồng có những vụ nhập địa giới nào ngoài thủ đô?",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("Bắc Giang và tỉnh Bắc Ninh", "Thái Bình và tỉnh Hưng Yên"),
    ),
    BenchmarkQuery(
        query_id="adm_10",
        category="admin_34_provinces",
        query_type="synonym_hard",
        query="Chính sách giải quyết giấy tờ người dân và cán bộ dôi dư khi hợp nhất địa phương",
        doc_ids=("nq_202_2025_qh15",),
        any_substrings=("chuyển đổi giấy tờ hành chính",),
    ),
    # =========================================================================
    # 2. KTPL / Vietnamese Statutory Laws (UTS_VLC) — 12 queries
    # =========================================================================
    BenchmarkQuery(
        query_id="law_01",
        category="ktpl_laws",
        query_type="standard",
        query="Điều 1 Hiến pháp năm 2013 khẳng định chủ quyền và toàn vẹn lãnh thổ Việt Nam như thế nào?",
        doc_ids=("utsvlc_hi_n_ph_p_2013",),
        any_substrings=("Nước Cộng hòa xã hội chủ nghĩa Việt Nam là một nước độc lập",),
    ),
    BenchmarkQuery(
        query_id="law_02",
        category="ktpl_laws",
        query_type="standard",
        query="Quy định về quyền học tập và phát triển giáo dục trong Hiến pháp 2013",
        doc_ids=("utsvlc_hi_n_ph_p_2013",),
        any_substrings=("Công dân có quyền và nghĩa vụ học tập", "Phát triển giáo dục là quốc sách hàng đầu"),
    ),
    BenchmarkQuery(
        query_id="law_03",
        category="ktpl_laws",
        query_type="standard",
        query="Bộ luật Dân sự 2015 quy định năng lực hành vi dân sự của người chưa thành niên ra sao?",
        doc_ids=("utsvlc_code_2015_bo_luat_dan_su",),
        any_substrings=("Người chưa thành niên là người chưa đủ mười tám tuổi",),
    ),
    BenchmarkQuery(
        query_id="law_04",
        category="ktpl_laws",
        query_type="standard",
        query="Luật An ninh mạng 2018 quy định các biện pháp bảo vệ an ninh mạng bao gồm những gì?",
        doc_ids=("utsvlc_law_2018_luat_an_ninh_mang",),
        any_substrings=("Biện pháp bảo vệ an ninh mạng bao gồm",),
    ),
    BenchmarkQuery(
        query_id="law_05",
        category="ktpl_laws",
        query_type="standard",
        query="Luật Trẻ em quy định trẻ em là người dưới bao nhiêu tuổi và các quyền cơ bản của trẻ em?",
        doc_ids=("utsvlc_law_2016_luat_tre_em",),
        any_substrings=("Trẻ em là người dưới 16 tuổi",),
    ),
    BenchmarkQuery(
        query_id="law_06",
        category="ktpl_laws",
        query_type="standard",
        query="Luật Giáo dục 2019 quy định hệ thống giáo dục quốc dân gồm những cấp học nào?",
        doc_ids=("utsvlc_law_2019_luat_giao_duc",),
        any_substrings=("Hệ thống giáo dục quốc dân",),
    ),
    BenchmarkQuery(
        query_id="law_07",
        category="ktpl_laws",
        query_type="synonym_hard",
        query="Khái niệm pháp lý chỉ việc kết hôn khi một hoặc hai bên chưa đủ tuổi theo luật gia đình",
        doc_ids=("utsvlc_law_2014_luat_hon_nhan_va_gia_dinh",),
        any_substrings=("là việc lấy vợ, lấy chồng",),
    ),
    BenchmarkQuery(
        query_id="law_08",
        category="ktpl_laws",
        query_type="synonym_hard",
        query="Quyền được chăm sóc, vui chơi và chống bóc lột của thiếu nhi dưới 16 tuổi",
        doc_ids=("utsvlc_law_2016_luat_tre_em",),
        any_substrings=("Quyền được bảo vệ để không bị bóc lột sức lao động", "Trẻ em là người dưới 16 tuổi"),
    ),
    BenchmarkQuery(
        query_id="law_09",
        category="ktpl_laws",
        query_type="synonym_hard",
        query="Nguyên tắc bình đẳng giữa các bên khi xác lập thỏa thuận dân sự tự nguyện",
        doc_ids=("utsvlc_code_2015_bo_luat_dan_su",),
        any_substrings=("Mọi cá nhân, pháp nhân đều bình đẳng",),
    ),
    BenchmarkQuery(
        query_id="law_10",
        category="ktpl_laws",
        query_type="synonym_hard",
        query="Trách nhiệm giữ gìn hệ sinh thái xanh và kiểm soát ô nhiễm không khí nguồn nước",
        doc_ids=("utsvlc_law_2020_luat_bao_ve_moi_truong",),
        any_substrings=("Bảo vệ môi trường là quyền, nghĩa vụ và trách nhiệm", "Hoạt động bảo vệ môi trường"),
    ),
    BenchmarkQuery(
        query_id="law_11",
        category="ktpl_laws",
        query_type="synonym_hard",
        query="Quyền lợi pháp lý của cá nhân mua sắm hàng hóa và sử dụng dịch vụ phục vụ sinh hoạt hằng ngày",
        doc_ids=("utsvlc_law_2023_luat_bao_ve_nguoi_tieu_dung",),
        any_substrings=("Người tiêu dùng là người mua",),
    ),
    BenchmarkQuery(
        query_id="law_12",
        category="ktpl_laws",
        query_type="synonym_hard",
        query="Nghĩa vụ nhường đường tại ngã tư và bảo đảm an toàn khi điều khiển xe cộ",
        doc_ids=("utsvlc_law_2024_luat_trat_tu_an_toan_giao_thong_duong_bo",),
        any_substrings=("nhường đường khi qua nơi đường giao nhau", "Trật tự, an toàn giao thông đường bộ"),
    ),
    # =========================================================================
    # 3. GDPT 2018 & Thông tư 17/2025/TT-BGDĐT — 6 queries
    # =========================================================================
    BenchmarkQuery(
        query_id="edu_01",
        category="gdpt2018_tt17",
        query_type="standard",
        query="Thông tư 17/2025/TT-BGDĐT sửa đổi nội dung nào của môn Địa lí 12 và Lịch sử 10?",
        doc_ids=("tt_17_2025_tt_bgddt",),
        any_substrings=("văn minh Phù Nam", "danh mục 34 đơn vị hành chính cấp tỉnh"),
    ),
    BenchmarkQuery(
        query_id="edu_02",
        category="gdpt2018_tt17",
        query_type="standard",
        query="Thông tư 32/2018/TT-BGDĐT quy định 5 phẩm chất chủ yếu và 10 năng lực cốt lõi nào?",
        doc_ids=("tt_32_2018_tt_bgddt",),
        any_substrings=("05 phẩm chất chủ yếu",),
    ),
    BenchmarkQuery(
        query_id="edu_03",
        category="gdpt2018_tt17",
        query_type="standard",
        query="Cấp THPT phải học những môn bắt buộc nào và chọn bao nhiêu môn từ 9 môn lựa chọn?",
        doc_ids=("tt_32_2018_tt_bgddt",),
        any_substrings=("chọn 04 môn học từ danh mục 09 môn lựa chọn",),
    ),
    BenchmarkQuery(
        query_id="edu_04",
        category="gdpt2018_tt17",
        query_type="synonym_hard",
        query="Điều chỉnh sách giáo khoa công dân và kinh tế pháp luật về ngân sách, thuế, chống tham nhũng năm 2025",
        doc_ids=("tt_17_2025_tt_bgddt",),
        any_substrings=("phòng, chống tham nhũng, tiêu cực, lãng phí",),
    ),
    BenchmarkQuery(
        query_id="edu_05",
        category="gdpt2018_tt17",
        query_type="synonym_hard",
        query="Hướng dẫn các sở giáo dục điều chỉnh đề thi tốt nghiệp phù hợp bản đồ hành chính mới",
        doc_ids=("tt_17_2025_tt_bgddt",),
        any_substrings=("ôn thi tốt nghiệp THPT",),
    ),
    BenchmarkQuery(
        query_id="edu_06",
        category="gdpt2018_tt17",
        query_type="synonym_hard",
        query="Thời lượng quy định cho mỗi cụm chuyên đề tự chọn định hướng nghề nghiệp bậc trung học phổ thông",
        doc_ids=("tt_32_2018_tt_bgddt",),
        any_substrings=("35 tiết mỗi năm học",),
    ),
    # =========================================================================
    # 4. Vietnamese Classical Literature (Wikisource PD) — 10 queries
    # =========================================================================
    BenchmarkQuery(
        query_id="lit_01",
        category="wikisource_literature",
        query_type="standard",
        query="Hai câu thơ mở đầu Truyện Kiều của Nguyễn Du nói về chữ tài và chữ mệnh",
        doc_ids=("ws_truyen_kieu_nguyen_du",),
        any_substrings=("Trăm năm trong cõi người ta",),
    ),
    BenchmarkQuery(
        query_id="lit_02",
        category="wikisource_literature",
        query_type="standard",
        query="Đoạn thơ miêu tả nhan sắc Thúy Vân và Thúy Kiều với làn thu thủy nét xuân sơn",
        doc_ids=("ws_truyen_kieu_nguyen_du",),
        any_substrings=("Làn thu thủy, nét xuân sơn",),
    ),
    BenchmarkQuery(
        query_id="lit_03",
        category="wikisource_literature",
        query_type="standard",
        query="Bài thơ Bánh trôi nước của Hồ Xuân Hương thể hiện thân phận người phụ nữ",
        doc_ids=("ws_banh_troi_nuoc_hxh",),
        any_substrings=("Thân em vừa trắng lại vừa tròn",),
    ),
    BenchmarkQuery(
        query_id="lit_04",
        category="wikisource_literature",
        query_type="standard",
        query="Cảnh Chí Phèo ăn vạ trước nhà Bá Kiến và la làng tố cáo bố con thằng Kiến đâm chết tôi",
        doc_ids=("ws_chi_pheo_nam_cao",),
        any_substrings=("Bố con thằng Kiến nó đâm chết tôi",),
    ),
    BenchmarkQuery(
        query_id="lit_05",
        category="wikisource_literature",
        query_type="standard",
        query="Cảnh Lão Hạc kể với ông giáo chuyện bán cậu Vàng",
        doc_ids=("ws_lao_hac_nam_cao",),
        any_substrings=("bán con chó", "Cậu Vàng"),
    ),
    BenchmarkQuery(
        query_id="lit_06",
        category="wikisource_literature",
        query_type="synonym_hard",
        query="Áng thiên cổ hùng văn thời Lê khẳng định triết lý nhân nghĩa yên dân và độc lập Đại Việt",
        doc_ids=("ws_binh_ngo_dai_cao",),
        any_substrings=("Việc nhân-nghĩa cốt ở yên dân",),
    ),
    BenchmarkQuery(
        query_id="lit_07",
        category="wikisource_literature",
        query_type="synonym_hard",
        query="Nỗi nhớ cha mẹ và người yêu da diết khi nàng Kiều bị giam lỏng ở lầu Ngưng Bích",
        doc_ids=("ws_truyen_kieu_nguyen_du",),
        any_substrings=("Trước lầu Ngưng Bích khóa xuân", "Tưởng người dưới nguyệt chén đồng"),
    ),
    BenchmarkQuery(
        query_id="lit_08",
        category="wikisource_literature",
        query_type="synonym_hard",
        query="Cảnh nông dân nghèo ở làng quê bị thúc ép nộp thuế thân lúc tinh mơ",
        doc_ids=("ws_tat_den_i", "ws_tat_den_ii", "ws_tat_den_xiv"),
        any_substrings=("sưu thuế", "thuế"),
    ),
    BenchmarkQuery(
        query_id="lit_09",
        category="wikisource_literature",
        query_type="synonym_hard",
        query="Tâm trạng chua xót khi tình yêu tan vỡ phải nhờ em gái thay mình nối duyên cùng chàng Kim",
        doc_ids=("ws_truyen_kieu_nguyen_du",),
        any_substrings=("Cậy em em có chịu lời", "ngồi lên cho chị lạy rồi sẽ thưa"),
    ),
    BenchmarkQuery(
        query_id="lit_10",
        category="wikisource_literature",
        query_type="synonym_hard",
        query="Bi kịch đứa trẻ bị bỏ rơi ở lò gạch cũ lớn lên trở thành kẻ lưu manh rạch mặt ăn vạ",
        doc_ids=("ws_chi_pheo_nam_cao",),
        any_substrings=("lò gạch bỏ không",),
    ),
    # =========================================================================
    # 5. Vietnamese Geography, History & STEM (Wikipedia CC-BY-SA) — 12 queries
    # =========================================================================
    BenchmarkQuery(
        query_id="stem_01",
        category="geo_history_stem",
        query_type="standard",
        query="Vị trí địa lý và đặc điểm tự nhiên của quần đảo Hoàng Sa trên Biển Đông",
        doc_ids=("wiki_qu_n_o_ho_ng_sa",),
        any_substrings=("Hoàng Sa",),
    ),
    BenchmarkQuery(
        query_id="stem_02",
        category="geo_history_stem",
        query_type="standard",
        query="Chiến thắng Bạch Đằng năm 938 của Ngô Quyền đánh bại quân Nam Hán",
        doc_ids=("wiki_tr_n_b_ch_ng_938",),
        any_substrings=("Ngô Quyền", "Nam Hán"),
    ),
    BenchmarkQuery(
        query_id="stem_03",
        category="geo_history_stem",
        query_type="standard",
        query="Diễn biến và ý nghĩa lịch sử của Chiến dịch Điện Biên Phủ năm 1954",
        doc_ids=("wiki_chi_n_d_ch_i_n_bi_n_ph",),
        any_substrings=("Điện Biên Phủ",),
    ),
    BenchmarkQuery(
        query_id="stem_04",
        category="geo_history_stem",
        query_type="standard",
        query="Công thức nghiệm biệt thức Delta của phương trình bậc hai một ẩn",
        doc_ids=("wiki_ph_ng_tr_nh_b_c_hai",),
        any_substrings=("biệt thức", "ax2 + bx + c"),
    ),
    BenchmarkQuery(
        query_id="stem_05",
        category="geo_history_stem",
        query_type="standard",
        query="Nội dung ba định luật chuyển động của Isaac Newton trong cơ học cổ điển",
        doc_ids=("wiki_c_c_nh_lu_t_v_chuy_n_ng_c_a_newton",),
        any_substrings=("Newton",),
    ),
    BenchmarkQuery(
        query_id="stem_06",
        category="geo_history_stem",
        query_type="standard",
        query="Định luật Ohm về mối quan hệ giữa cường độ dòng điện, hiệu điện thế và điện trở",
        doc_ids=("wiki_nh_lu_t_ohm",),
        any_substrings=("cường độ dòng điện", "điện trở"),
    ),
    BenchmarkQuery(
        query_id="stem_07",
        category="geo_history_stem",
        query_type="synonym_hard",
        query="Hệ thức liên hệ bình phương cạnh huyền với hai cạnh góc vuông trong hình học phẳng",
        doc_ids=("wiki_nh_l_pythagoras",),
        any_substrings=("cạnh huyền", "Pythagoras"),
    ),
    BenchmarkQuery(
        query_id="stem_08",
        category="geo_history_stem",
        query_type="synonym_hard",
        query="Nguyên lý vật lý khẳng định tổng cơ năng và nhiệt năng trong hệ cô lập luôn không đổi",
        doc_ids=("wiki_b_o_to_n_n_ng_l_ng",),
        any_substrings=("bảo toàn năng lượng", "hệ cô lập"),
    ),
    BenchmarkQuery(
        query_id="stem_09",
        category="geo_history_stem",
        query_type="synonym_hard",
        query="Quá trình sinh học giúp cây xanh thu nhận ánh sáng mặt trời tổng hợp chất hữu cơ từ CO2 và nước",
        doc_ids=("wiki_quang_h_p",),
        any_substrings=("Quang hợp", "ánh sáng"),
    ),
    BenchmarkQuery(
        query_id="stem_10",
        category="geo_history_stem",
        query_type="synonym_hard",
        query="Cấu trúc xoắn kép mang thông tin di truyền trong nhân tế bào sinh vật",
        doc_ids=("wiki_dna",),
        any_substrings=("xoắn kép", "thông tin di truyền"),
    ),
    BenchmarkQuery(
        query_id="stem_11",
        category="geo_history_stem",
        query_type="synonym_hard",
        query="Thuật toán chia đôi mảng đã sắp xếp liên tiếp để đạt độ phức tạp logarit",
        doc_ids=("wiki_t_m_ki_m_nh_ph_n",),
        any_substrings=("tìm kiếm nhị phân", "thời gian logarit"),
    ),
    BenchmarkQuery(
        query_id="stem_12",
        category="geo_history_stem",
        query_type="synonym_hard",
        query="Cách nhà khoa học Nga sắp xếp các nguyên tố hóa học thành chu kỳ và nhóm theo tính chất tuần hoàn",
        doc_ids=("wiki_b_ng_tu_n_ho_n",),
        any_substrings=("Mendeleev", "chu kỳ"),
    ),
]


def resolve_ground_truth(
    chunks: list[SGKChunk],
    queries: list[BenchmarkQuery],
) -> dict[str, set[str]]:
    """Deterministically map each benchmark query to its ground-truth relevant chunk_ids."""
    rel_map: dict[str, set[str]] = {}
    for q in queries:
        matched: set[str] = set()
        for ch in chunks:
            if ch.doc_id not in q.doc_ids:
                continue
            haystack = re.sub(r"\s+", " ", f"{ch.title}\n{ch.chapter}\n{ch.content}").lower()
            if any(re.sub(r"\s+", " ", sub).lower() in haystack for sub in q.any_substrings):
                matched.add(ch.chunk_id)
        if not matched:
            raise RuntimeError(
                f"Benchmark query {q.query_id!r} matched 0 chunks in DB (doc_ids={q.doc_ids}, subs={q.any_substrings})."
            )
        rel_map[q.query_id] = matched
    return rel_map


def compute_metrics_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> dict[str, float]:
    """Compute Recall@k, Hit@k, MRR@k, and binary nDCG@k."""
    top_k = retrieved_ids[:k]
    hits_in_k = [cid for cid in top_k if cid in relevant_ids]
    recall = len(set(hits_in_k)) / float(len(relevant_ids))
    hit = 1.0 if hits_in_k else 0.0

    mrr = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant_ids:
            mrr = 1.0 / float(rank)
            break

    dcg = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall_at_5": recall,
        "hit_at_5": hit,
        "mrr_at_5": mrr,
        "ndcg_at_5": ndcg,
    }


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    latencies = [float(r["latency_ms"]) for r in rows]
    lat_sorted = sorted(latencies)
    p95_idx = min(len(lat_sorted) - 1, max(0, int(math.ceil(0.95 * len(lat_sorted))) - 1))
    return {
        "n_queries": len(rows),
        "recall_at_5": round(statistics.mean(r["recall_at_5"] for r in rows), 4),
        "hit_at_5": round(statistics.mean(r["hit_at_5"] for r in rows), 4),
        "mrr_at_5": round(statistics.mean(r["mrr_at_5"] for r in rows), 4),
        "ndcg_at_5": round(statistics.mean(r["ndcg_at_5"] for r in rows), 4),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "p50_latency_ms": round(statistics.median(latencies), 2),
        "p95_latency_ms": round(lat_sorted[p95_idx], 2),
    }


def evaluate_system(
    system_name: str,
    store: SGKRAGStore,
    queries: list[BenchmarkQuery],
    rel_map: dict[str, set[str]],
    *,
    top_k: int = 5,
    index_batch_size: int = 32,
) -> dict[str, Any]:
    """Index embeddings if needed, run all 50 queries live, and aggregate IR metrics."""
    index_stats: dict[str, Any] = {"indexed_new": 0, "index_time_s": 0.0, "total_embeddings": 0}
    if store.embed_provider != "none" or store.embed_fn is not None:
        t_idx0 = time.perf_counter()
        newly_indexed = store.index_embeddings(batch_size=index_batch_size)
        t_idx = time.perf_counter() - t_idx0
        index_stats = {
            "indexed_new": newly_indexed,
            "index_time_s": round(t_idx, 2),
            "total_embeddings": store.count_embeddings(),
        }

    per_query_results: list[dict[str, Any]] = []
    for idx, q in enumerate(queries, start=1):
        t0 = time.perf_counter()
        hits = store.search(q.query, subject=None, top_k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        top_ids = [h.chunk_id for h in hits]
        m = compute_metrics_at_k(top_ids, rel_map[q.query_id], k=top_k)
        per_query_results.append(
            {
                "query_id": q.query_id,
                "category": q.category,
                "query_type": q.query_type,
                "retrieved_ids": top_ids,
                "relevant_count": len(rel_map[q.query_id]),
                "latency_ms": round(latency_ms, 2),
                **m,
            }
        )
        if idx % 10 == 0:
            print(f"    [{system_name}] {idx}/{len(queries)} queries done (last={latency_ms:.0f}ms)", flush=True)

    standard_rows = [r for r in per_query_results if r["query_type"] == "standard"]
    synonym_rows = [r for r in per_query_results if r["query_type"] == "synonym_hard"]
    by_category: dict[str, Any] = {}
    for cat in sorted({q.category for q in queries}):
        by_category[cat] = _aggregate_rows([r for r in per_query_results if r["category"] == cat])

    return {
        "system": system_name,
        "embed_provider": store.embed_provider,
        "embed_model": store.embed_model or "none",
        "rerank_provider": store.rerank_provider,
        "rerank_model": store.rerank_model or "none",
        "rrf_k": store.rrf_k,
        "rrf_top_n": store.rrf_top_n,
        "index_stats": index_stats,
        "overall": _aggregate_rows(per_query_results),
        "by_query_type": {
            "standard": _aggregate_rows(standard_rows),
            "synonym_hard": _aggregate_rows(synonym_rows),
        },
        "by_category": by_category,
        "per_query": per_query_results,
    }


def run_benchmark(
    db_path: str | Path = Path("data/vme11_legal_rag/vme11_rag.sqlite3"),
    out_json: str | Path = Path("outputs/vme11_rag_ablation.json"),
    *,
    top_k: int = 5,
    only_systems: list[str] | None = None,
) -> dict[str, Any]:
    assert len(BENCHMARK_QUERIES) == 50, f"Expected 50 benchmark queries, got {len(BENCHMARK_QUERIES)}"
    base_store = SGKRAGStore(db_path)
    all_chunks = base_store.get_all_chunks()
    rel_map = resolve_ground_truth(all_chunks, BENCHMARK_QUERIES)

    configs: list[tuple[str, dict[str, Any]]] = [
        ("fts5_only", {"embed_provider": "none", "rerank_provider": "none"}),
        (
            "hybrid_azure_cohere_v5_pro",
            {
                "embed_provider": "azure_cohere",
                "embed_model": "Cohere-Embed-V5-Pro",
                "rerank_provider": "azure_cohere",
                "rerank_model": "Cohere-rerank-v5-pro",
            },
        ),
        (
            "hybrid_openrouter_qwen3_cohere5",
            {
                "embed_provider": "openrouter",
                "embed_model": "qwen/qwen3-embedding-8b",
                "rerank_provider": "openrouter",
                "rerank_model": "cohere/rerank-5-pro",
            },
        ),
        (
            "hybrid_openrouter_voyage4_rerank3",
            {
                "embed_provider": "openrouter",
                "embed_model": "mongodb/voyage-4-large",
                "rerank_provider": "openrouter",
                "rerank_model": "mongodb/rerank-3",
            },
        ),
    ]
    if only_systems:
        allowed = set(only_systems)
        configs = [(name, cfg) for name, cfg in configs if name in allowed]

    systems_report: dict[str, Any] = {}
    for sys_name, cfg in configs:
        print(f"[Benchmark] Running {sys_name} over {len(BENCHMARK_QUERIES)} queries...", flush=True)
        st = SGKRAGStore(db_path, **cfg)
        res = evaluate_system(sys_name, st, BENCHMARK_QUERIES, rel_map, top_k=top_k)
        systems_report[sys_name] = res
        ov = res["overall"]
        syn = res["by_query_type"]["synonym_hard"]
        print(
            f"  -> {sys_name}: Recall@5={ov['recall_at_5']:.4f}, Hit@5={ov['hit_at_5']:.4f}, "
            f"MRR@5={ov['mrr_at_5']:.4f}, nDCG@5={ov['ndcg_at_5']:.4f}, "
            f"SynonymHit@5={syn['hit_at_5']:.4f}, Latency={ov['mean_latency_ms']:.1f}ms",
            flush=True,
        )

    payload = {
        "schema_version": "1.1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "db_path": str(db_path),
        "total_corpus_chunks": len(all_chunks),
        "total_queries": len(BENCHMARK_QUERIES),
        "top_k": top_k,
        "query_distribution": {
            "standard": sum(1 for q in BENCHMARK_QUERIES if q.query_type == "standard"),
            "synonym_hard": sum(1 for q in BENCHMARK_QUERIES if q.query_type == "synonym_hard"),
        },
        "systems": systems_report,
    }

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Benchmark] Saved exact ablation report to {out_path}", flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 50-Query Live Hybrid RAG Ablation Benchmark for VME-1.1.")
    parser.add_argument("--db-path", default="data/vme11_legal_rag/vme11_rag.sqlite3")
    parser.add_argument("--out", default="outputs/vme11_rag_ablation.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--systems", nargs="*", default=None, help="Optional subset of system names.")
    args = parser.parse_args()

    run_benchmark(
        db_path=args.db_path,
        out_json=args.out,
        top_k=args.top_k,
        only_systems=args.systems,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
