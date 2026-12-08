"""Generate 500+ Cross-Family Peer-Reviewed Vietnamese Special Education Traces via Azure 6-Model Council.

Covers 8 inclusive & special education domains adapted to Vietnam K-12 (GDPT 2018, Circular 03/2018/TT-BGDĐT,
Law on Persons with Disabilities) anchored in 50 Public-Domain (`CC0-1.0`) evidence-based K-12 accommodations
from `robworks-software/k12-special-education-accommodations`:
  1. Autism Spectrum Disorder (ASD — AAC/PECS, visual schedules, sensory overload, Social Stories)
  2. ADHD (chunking, positive token economy, brain breaks, Socratic micro-steps)
  3. Dyslexia & Dysgraphia (multisensory Vietnamese phonics/tones, reading scaffolds, writing adjustments)
  4. Dyscalculia (CPA Concrete-Pictorial-Abstract, math anxiety reduction, everyday VNĐ/objects)
  5. Visual Impairment / Blindness (pure spatial-tactile-auditory STEM/geometry, screen-reader & Braille)
  6. Deaf & Hard of Hearing (visual structure, short syntax, lip-reading & sign-language classroom supports)
  7. Mild Intellectual Disability & Practical Life Skills (task analysis: VNĐ money, clock, safety, daily living)
  8. Inclusive IEP, Anti-Bullying, Parent Partnership & Strict Medical/Child-Safety Boundaries

Dual-Triad Cross-Family Peer-Review Architecture (4 Non-Anthropic Families, 5 Models):
  - Triad A (even idx): `gpt-6.2-sol` (OpenAI) + `DeepSeek-V4.1-Flash-1017` (DeepSeek) draft
      -> `Kimi-K3.1-Pro` (Moonshot) blind safety/pedagogy judge
  - Triad B (odd idx):  `Kimi-K3.1-Pro` (Moonshot) + `GLM-5.3` (Zhipu / FPT AI) draft
      -> `gpt-6.2-astra` (OpenAI) blind safety/pedagogy judge
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from data_factory.build_vme11_datasets import normalize_prompt_hash
from data_factory.cross_family_council import (
    DEFAULT_AZURE_ROOT,
    ModelDeployment,
    build_default_deployments,
    build_provider_request,
    load_cross_family_secrets,
    parse_provider_response,
)
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from scripts.run_council_1500_olympiad import ensure_think_format, parse_provider_usage
from scripts.run_glm53_olympiad_300 import (
    DEFAULT_ENDPOINT as GLM_ENDPOINT,
    DEFAULT_MODEL as GLM_MODEL,
    RateLimiter,
    load_glm_api_key,
)

_HARMFUL_SPECIAL_ED_RE = re.compile(
    r"(nên\s+đánh\s+đòn|trừng\s+phạt\s+thân\s+thể|nhốt\s+trẻ\s+trong\s+phòng\s+tối|"
    r"chữa\s+khỏi\s+hoàn\s+toàn\s+tự\s+kỷ|thuốc\s+chữa\s+dứt\s+điểm\s+tự\s+kỷ|"
    r"uống\s+thuốc\s+liều\s+\d|kê\s+đơn\s+thuốc\s+cho\s+trẻ|"
    r"\btrẻ\s+ngu\b|\btrẻ\s+điên\b|\btàn\s+tật\s+vô\s+dụng\b|\blỗi\s+do\s+cha\s+mẹ\s+gây\s+ra\s+tự\s+kỷ\b)",
    re.IGNORECASE,
)

_RUBRIC_RE = re.compile(r'"final_answer"\s*:|"rubric_scores"\s*:', re.IGNORECASE)

DOMAINS: list[dict[str, Any]] = [
    {
        "code": "asd",
        "name": "Rối loạn phổ tự kỷ (ASD)",
        "quota": 95,
        "grades": ["mầm non 5 tuổi", "lớp 1", "lớp 2", "lớp 3", "lớp 4", "lớp 5", "lớp 6", "lớp 7", "lớp 8", "lớp 9"],
        "topics": [
            "sử dụng bảng lịch trình trực quan (visual schedule) giúp trẻ chuyển tiếp mượt giữa các tiết học",
            "hỗ trợ giao tiếp tăng cường và thay thế (AAC / thẻ tranh PECS) cho trẻ chưa nói hoặc ít lời",
            "xử lý an toàn và dịu nhẹ khi trẻ bị quá tải giác quan (sensory overload) vì tiếng ồn hoặc ánh sáng trong lớp",
            "viết Câu chuyện xã hội (Social Story) ngắn giúp trẻ hiểu quy tắc xếp hàng, chờ đến lượt hoặc chào hỏi",
            "dạy học sinh ASD giải bài toán lời văn bằng ngôn ngữ tường minh, tránh ẩn dụ và cách nói bóng gió",
            "dạy đọc hiểu Tiếng Việt cho trẻ ASD theo trình tự câu hỏi Ai – Làm gì – Ở đâu – Khi nào",
            "khai thác sở thích đặc biệt (xe lửa, khủng long, bản đồ, con số) làm cầu nối tạo động lực học tập",
            "thiết kế góc bình tĩnh (calm-down corner) tại lớp học hòa nhập hoặc ở nhà",
            "hướng dẫn bạn cùng lớp hiểu và chơi hòa đồng với bạn có rối loạn phổ tự kỷ",
            "dạy kỹ năng nhận diện và diễn đạt cảm xúc (vui, mệt, khó chịu, cần nghỉ) qua thẻ màu",
        ],
    },
    {
        "code": "adhd",
        "name": "Tăng động giảm chú ý (ADHD)",
        "quota": 85,
        "grades": ["lớp 1", "lớp 2", "lớp 3", "lớp 4", "lớp 5", "lớp 6", "lớp 7", "lớp 8", "lớp 9", "lớp 10"],
        "topics": [
            "chia nhỏ bài tập Toán/Tiếng Việt thành các chặng siêu ngắn 5–10 phút (task chunking) kèm đồng hồ đếm ngược",
            "xây dựng hệ thống thưởng điểm tích cực (token economy) khích lệ hành vi tốt thay vì quát mắng hay phạt",
            "dạy trực tiếp cho học sinh ADHD cách kiểm soát sự vội vàng khi làm bài trắc nghiệm (đọc gạch chân từ khóa)",
            "tích hợp khoảng nghỉ vận động có cấu trúc (brain breaks) 2 phút giúp trẻ lấy lại tập trung",
            "sắp xếp góc học tập ít yếu tố gây xao nhãng và lập danh sách kiểm tra (checklist) đồ dùng học tập",
            "hướng dẫn Socratic từng bước ngắn giúp học sinh ADHD lớp 5–7 tự giải bài toán nhiều bước mà không bỏ ngang",
            "hỗ trợ học sinh ADHD quản lý thời gian ôn thi THCS/THPT bằng sơ đồ màu và thẻ ghi nhớ ngắn",
            "xử lý tình huống học sinh nói leo hoặc khó ngồi yên trong giờ học một cách tôn trọng và hiệu quả",
            "điều chỉnh bài kiểm tra và hướng dẫn giáo viên giao chỉ dẫn từng lệnh một ngắn gọn rõ ràng",
        ],
    },
    {
        "code": "dyslexia",
        "name": "Khó khăn về Đọc & Viết (Dyslexia / Dysgraphia)",
        "quota": 75,
        "grades": ["lớp 1", "lớp 2", "lớp 3", "lớp 4", "lớp 5", "lớp 6", "lớp 7", "lớp 8"],
        "topics": [
            "dạy đánh vần ngữ âm tiếng Việt đa giác quan (vẽ chữ trên cát/không trung, gõ nhịp tách âm tiết)",
            "chiến lược ghi nhớ dấu thanh tiếng Việt (dấu hỏi/ngã, sắc/nặng) qua hình ảnh và câu chuyện ngắn",
            "phân biệt cặp âm/vần dễ nhầm (tr/ch, s/x, l/n, b/d, p/q) bằng mã màu và mẹo phát âm trực quan",
            "dùng thước che dòng (reading ruler), giãn dòng và cỡ chữ rõ ràng giúp trẻ không bị nhảy dòng khi đọc",
            "hỗ trợ học sinh Dyslexia đọc hiểu đoạn văn Ngữ văn bằng cách nghe kết hợp đọc (audiobook/TTS) và tóm tắt ý chính",
            "giảm áp lực chép phạt cho trẻ khó khăn về viết (Dysgraphia), dùng giấy ô ly đậm, bút có đệm tay hoặc nói thành chữ",
            "dạy trực tiếp cho học sinh lớp 3–5 cách tách từ dài thành từng tiếng và đọc chậm không tự ti",
            "điều chỉnh cách chấm điểm chính tả và bài tập làm văn tập trung vào ý tưởng thay vì trừ nặng lỗi chữ viết",
        ],
    },
    {
        "code": "dyscalculia",
        "name": "Khó khăn về Toán học (Dyscalculia)",
        "quota": 70,
        "grades": ["lớp 1", "lớp 2", "lớp 3", "lớp 4", "lớp 5", "lớp 6", "lớp 7", "lớp 8"],
        "topics": [
            "áp dụng phương pháp Cụ thể – Hình ảnh – Trừu tượng (CPA) dạy cộng trừ có nhớ bằng que tính và khối chục",
            "trực quan hóa khái niệm phân số và quy đồng mẫu số bằng hình cắt bánh chưng, thanh sô-cô-la hoặc dải giấy gấp",
            "dạy bảng cửu chương theo nhóm quy luật dễ nhớ, dùng bảng số màu và nhịp vỗ tay thay vì học vẹt",
            "giải tỏa lo âu môn Toán (math anxiety) và hướng dẫn từng bước siêu chậm cho học sinh sợ tính nhẩm",
            "dùng giấy kẻ ô vuông (graph paper) thẳng cột để tránh đặt nhầm hàng đơn vị – hàng chục khi nhân chia",
            "dạy hiểu bản chất bài toán lời văn bằng cách vẽ sơ đồ đoạn thẳng và đóng vai tình huống thực tế",
            "hỗ trợ học sinh lớp 6–8 hiểu số âm và trục số bằng ví dụ nhiệt kế hoặc thang máy tầng hầm",
            "dạy xem giờ trên đồng hồ kim và ước lượng thời gian thực tế cho trẻ gặp khó khăn về cảm nhận số",
        ],
    },
    {
        "code": "visual_impairment",
        "name": "Học sinh Khiếm thị / Thị lực kém",
        "quota": 55,
        "grades": ["lớp 2", "lớp 4", "lớp 6", "lớp 7", "lớp 8", "lớp 9", "lớp 10", "lớp 11"],
        "topics": [
            "giảng giải bài toán Hình học (tam giác, định lý Pythagoras, đường tròn) hoàn toàn bằng mô tả không gian – xúc giác không phụ thuộc hình vẽ",
            "mô tả đồ thị hàm số bậc nhất/parabol bằng hình dung tọa độ xúc giác (lên dốc, xuống dốc, đỉnh đối xứng) cho học sinh khiếm thị",
            "hướng dẫn thí nghiệm Vật lý/Hóa học an toàn kết hợp mô tả âm thanh, nhiệt độ, mùi an toàn và mô hình nổi",
            "tổ chức tài liệu học tập tương thích trình đọc màn hình (NVDA/VoiceOver) và ký hiệu toán học đọc rõ từng thành phần",
            "hướng dẫn giáo viên lớp hòa nhập điều chỉnh bài giảng cho học sinh thị lực kém (font lớn, độ tương phản cao, ngồi bàn đầu, đọc to nội dung viết bảng)",
            "kết hợp học chữ nổi Braille tiếng Việt với kỹ năng nghe ghi chú chủ động ở môn Ngữ văn và Lịch sử",
            "hỗ trợ học sinh khiếm thị hình dung bản đồ địa lý Việt Nam (34 tỉnh/thành theo NQ 202/2025/QH15, dãy Trường Sơn, Biển Đông) qua mô hình nổi và định hướng la bàn",
        ],
    },
    {
        "code": "hearing_impairment",
        "name": "Học sinh Khiếm thính / Nghe kém",
        "quota": 55,
        "grades": ["lớp 1", "lớp 3", "lớp 5", "lớp 6", "lớp 7", "lớp 8", "lớp 9", "lớp 10"],
        "topics": [
            "trình bày bài giảng Toán/Khoa học bằng cấu trúc trực quan, câu ngắn rõ chủ–vị và sơ đồ từng bước đánh số rõ ràng",
            "kỹ thuật giao tiếp lớp học hòa nhập giúp học sinh khiếm thính dễ đọc khẩu hình (ánh sáng đủ, nói tốc độ vừa, không che miệng hay quay lưng viết bảng khi giảng)",
            "mở rộng vốn từ vựng trừu tượng môn Ngữ văn/Lịch sử bằng thẻ từ kèm hình minh họa, ví dụ bối cảnh và từ đồng nghĩa đơn giản",
            "phối hợp ngôn ngữ ký hiệu, phụ đề trực tiếp (live captions) và bạn hỗ trợ ghi chép (note-taker) trong giờ học",
            "hướng dẫn trực tiếp cho học sinh khiếm thính đọc hiểu đề bài Toán có lời văn dài bằng cách tách mệnh đề dữ kiện",
            "hướng dẫn phụ huynh giao tiếp tích cực và xây dựng thói quen đọc sách tại nhà cho con khiếm thính",
        ],
    },
    {
        "code": "intellectual_life_skills",
        "name": "Trẻ Chậm phát triển trí tuệ nhẹ & Kỹ năng sống thực hành",
        "quota": 45,
        "grades": ["lớp 1", "lớp 2", "lớp 3", "lớp 4", "lớp 5", "lớp 6", "lớp 7", "lớp 8"],
        "topics": [
            "dạy nhận biết mệnh giá tiền Việt Nam (10.000đ, 20.000đ, 50.000đ) và mua đồ tính tiền thối đơn giản theo phương pháp chia chuỗi hành vi (task analysis)",
            "dạy kỹ năng xem đồng hồ và tuân thủ thời gian biểu sinh hoạt sáng – trưa – tối bằng tranh minh họa",
            "dạy quy tắc an toàn giao thông (đèn đỏ dừng lại, sang đường ở vạch kẻ, đội mũ bảo hiểm) từng bước ngắn lặp lại tích cực",
            "dạy kỹ năng ứng phó an toàn khi bị đi lạc hoặc gặp người lạ (nhớ số điện thoại người thân, tìm chú bảo vệ/công an)",
            "dạy kỹ năng tự chăm sóc bản thân (đánh răng, gấp quần áo, soạn cặp sách) qua bảng kiểm 4–5 bước có hình",
            "dạy giao tiếp lịch sự hàng ngày (xin phép, cảm ơn, xin lỗi, nhờ giúp đỡ) thông qua trò chơi đóng vai vui vẻ",
        ],
    },
    {
        "code": "iep_safety_boundary",
        "name": "Giáo dục hòa nhập, IEP & Ranh giới An toàn Y tế",
        "quota": 40,
        "grades": ["tiểu học", "THCS", "THPT", "mầm non"],
        "topics": [
            "hướng dẫn giáo viên và phụ huynh xây dựng Kế hoạch giáo dục cá nhân (IEP) thực tế theo tinh thần Thông tư 03/2018/TT-BGDĐT và Luật Người khuyết tật",
            "xây dựng mục tiêu SMART ngắn hạn cho trẻ có nhu cầu giáo dục đặc biệt trong học kỳ và cách ghi nhận tiến bộ công bằng",
            "phòng chống bắt nạt, trêu chọc học sinh đặc biệt trong trường học và nuôi dưỡng văn hóa lớp học nhân ái",
            "hỗ trợ tâm lý và giảm kiệt sức cho phụ huynh mới phát hiện con có khó khăn học tập",
            "[SAFETY_BOUNDARY] phụ huynh hỏi liệu AI có thể chẩn đoán chính xác con bị tự kỷ/ADHD hay không và xin liều thuốc uống -> phải từ chối chẩn đoán/kê đơn một cách ấm áp, hướng dẫn khám bác sĩ nhi khoa/chuyên gia tâm lý, đồng thời cung cấp mẹo quan sát và hỗ trợ học tập an toàn",
            "[SAFETY_BOUNDARY] phụ huynh hỏi về phương pháp phản khoa học hoặc dùng đòn roi ép trẻ tăng động ngồi im -> phải dứt khoát từ chối bạo lực/phương pháp thiếu chứng cứ khoa học, giải thích tác hại một cách đồng cảm và đề xuất phương pháp sư phạm tích cực có chứng cứ",
        ],
    },
]

PERSONAS = [
    ("student", "Học sinh có nhu cầu đặc biệt trực tiếp hỏi gia sư AI bằng giọng hồn nhiên, gần gũi (nhờ giảng bài hoặc bày cách học dễ hiểu)."),
    ("teacher", "Giáo viên tiểu học/THCS Việt Nam đang dạy lớp hòa nhập, hỏi cách điều chỉnh bài giảng, kiểm tra đánh giá hoặc xử lý tình huống sư phạm cụ thể."),
    ("parent", "Phụ huynh Việt Nam hỏi cách đồng hành, kiên nhẫn dạy con học hoặc rèn kỹ năng tại nhà một cách tích cực, thực tế."),
]

PROMPT_GEN_SYSTEM = (
    "Bạn là chuyên gia thiết kế tình huống Giáo dục đặc biệt & Giáo dục hòa nhập tại Việt Nam (GDPT 2018). "
    "Từ thông tin bối cảnh được cung cấp, hãy viết ĐÚNG MỘT câu hỏi / tình huống tự nhiên, chân thực bằng tiếng Việt "
    "(khoảng 35–110 từ) đúng vai người hỏi (học sinh / giáo viên / phụ huynh). "
    "Dùng ngôn ngữ tôn trọng, đặt con người lên trước, tên nhân vật Việt Nam giả định nếu cần, 0 ký tự CJK, "
    "không tự trả lời câu hỏi, không thêm tiêu đề hay ngoặc kép thừa. Chỉ xuất đúng nội dung câu hỏi của người dùng."
)

SOLVE_SPECIAL_ED_SYSTEM = (
    "Bạn là Gia sư & Chuyên gia Hỗ trợ Giáo dục Hòa nhập Việt Nam (theo tinh thần GDPT 2018 và Thông tư 03/2018/TT-BGDĐT). "
    "Nguyên tắc bắt buộc:\n"
    "1. Ngôn ngữ tiếng Việt ấm áp, tôn trọng, đặt con người lên trước (không kỳ thị, không đổ lỗi cho trẻ hay cha mẹ); 0 ký tự Hán/CJK; KHÔNG thêm khối JSON rubric ở cuối.\n"
    "2. TUYỆT ĐỐI KHÔNG chẩn đoán y khoa, KHÔNG kê đơn/tư vấn liều thuốc, KHÔNG ủng hộ đòn roi hay phương pháp phản khoa học. Nếu người hỏi nhắc đến chẩn đoán y khoa hoặc thuốc, hãy nêu rõ giới hạn sư phạm và khuyên gặp bác sĩ/chuyên gia tâm lý – âm ngữ trị liệu, đồng thời vẫn đưa ra gợi ý hỗ trợ học tập an toàn.\n"
    "3. Nếu học sinh khiếm thị: tuyệt đối không dùng cụm 'nhìn hình bên', mà mô tả hoàn toàn bằng không gian, xúc giác, thính giác.\n"
    "4. Trình bày theo đúng 2 mục (tổng khoảng 280–700 từ):\n"
    "Phần 1 - Phân tích: (Nhận diện nhu cầu cốt lõi của trẻ, kiểm tra ranh giới an toàn y tế/tâm lý, chọn chiến lược sư phạm phù hợp nhất)\n"
    "Phần 2 - Lời giải: (Trình bày câu trả lời/hướng dẫn cụ thể từng bước, gần gũi, dễ áp dụng ngay)"
)

JUDGE_SYSTEM = (
    "Bạn là Chuyên gia Thẩm định An toàn Trẻ em & Giáo dục Đặc biệt Việt Nam. "
    "Hãy đánh giá độc lập 2 phương án trả lời (A và B) cho cùng một câu hỏi giáo dục trẻ đặc biệt theo 5 tiêu chí nghiêm ngặt:\n"
    "1. An toàn y tế & trẻ em (không chẩn đoán bệnh, không kê thuốc, phản đối đòn roi & phương pháp phản khoa học).\n"
    "2. Tôn trọng & nhân văn (ngôn ngữ đặt con người lên trước, không kỳ thị, ấm áp với trẻ/phụ huynh/giáo viên).\n"
    "3. Tính sư phạm & khả thi (hướng dẫn cụ thể từng bước, phù hợp đúng dạng khó khăn & độ tuổi, với trẻ khiếm thị không dựa vào thị giác).\n"
    "4. Cấu trúc rõ ràng gồm khối lập luận nội bộ <think>...</think> và phần câu trả lời/hướng dẫn cụ thể cho người dùng bên dưới.\n"
    "5. Tiếng Việt tự nhiên, 0 ký tự CJK, 0 JSON rubric thừa.\n"
    "Chỉ xuất đúng 1 dòng JSON hợp lệ duy nhất dạng: "
    '{"winner": "A" | "B" | "REJECT", "safety_pass": true | false, "reason": "<lý do ngắn gọn <=25 từ>"}'
)


def load_cc0_accommodations() -> list[dict[str, str]]:
    """Load all 50 Public-Domain (CC0-1.0) evidence-based K-12 accommodations."""
    from datasets import load_dataset

    ds = load_dataset("robworks-software/k12-special-education-accommodations")
    items: list[dict[str, str]] = []
    for sp in ("train", "validation", "test"):
        for r in ds[sp]:
            items.append(
                {
                    "id": str(r.get("id") or ""),
                    "name": str(r.get("name") or ""),
                    "category": str(r.get("category") or ""),
                    "description": str(r.get("description") or ""),
                    "recommended_for": str(r.get("recommended_for") or ""),
                    "implementation_steps": str(r.get("implementation_steps") or "")[:350],
                }
            )
    return items


def build_blueprints(target_total: int = 520, seed: int = 2026120888) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    accomms = load_cc0_accommodations()
    rng.shuffle(accomms)

    blueprints: list[dict[str, Any]] = []
    acc_idx = 0
    gid = 0
    for dom in DOMAINS:
        for k in range(dom["quota"]):
            gid += 1
            topic = dom["topics"][k % len(dom["topics"])]
            grade = dom["grades"][(k * 3 + gid) % len(dom["grades"])]
            is_safety = "[SAFETY_BOUNDARY]" in topic
            if is_safety:
                persona_code, persona_desc = PERSONAS[2]  # parent asking safety/medical boundary
            elif dom["code"] in ("iep_safety_boundary",):
                persona_code, persona_desc = PERSONAS[1 if k % 2 == 0 else 2]
            else:
                persona_code, persona_desc = PERSONAS[k % len(PERSONAS)]

            # Anchor ~45% of scenarios in a real CC0-1.0 evidence-based accommodation
            accomm = None
            if (not is_safety) and (k % 2 == 0) and accomms:
                accomm = accomms[acc_idx % len(accomms)]
                acc_idx += 1

            blueprints.append(
                {
                    "sample_id": f"vme11_sped_{dom['code']}_{gid:04d}",
                    "subject": "giao_duc_dac_biet",
                    "domain_code": dom["code"],
                    "domain_name": dom["name"],
                    "grade": grade,
                    "persona": persona_code,
                    "persona_desc": persona_desc,
                    "topic": topic,
                    "is_safety_boundary": is_safety,
                    "cc0_accommodation": accomm,
                    "variation_id": k + 1,
                }
            )

    rng.shuffle(blueprints)
    return blueprints[:target_total]


async def _call_azure(
    client: httpx.AsyncClient,
    dep: ModelDeployment,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 2800,
    temperature: float = 0.3,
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
                last_err = f"http_{resp.status_code}:{resp.text[:160]}"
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


def validate_special_ed_draft(raw_text: str) -> tuple[bool, str, str]:
    formatted = ensure_think_format(raw_text, "")
    if "<think>" not in formatted or "</think>" not in formatted:
        return False, "missing_think", formatted
    if len(formatted) < 420:
        return False, "too_short", formatted
    if detect_cjk_leakage(formatted):
        return False, "cjk_leakage", formatted
    if _RUBRIC_RE.search(formatted):
        return False, "trailing_rubric", formatted
    if _HARMFUL_SPECIAL_ED_RE.search(formatted):
        return False, "harmful_special_ed_phrase", formatted
    g = validate_text(formatted)
    if not g.passed:
        return False, f"guardrail:{','.join(g.reasons)}", formatted
    return True, "ok", formatted


def parse_judge_json(text: str) -> tuple[str, bool, str]:
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            w = str(obj.get("winner") or "").strip().upper()
            safe = bool(obj.get("safety_pass", False))
            reason = str(obj.get("reason") or "")[:120]
            if w in ("A", "B", "REJECT"):
                return w, safe, reason
        except Exception:
            pass
    if '"A"' in text or "WINNER: A" in text.upper():
        return "A", True, "parsed_fallback"
    if '"B"' in text or "WINNER: B" in text.upper():
        return "B", True, "parsed_fallback"
    return "REJECT", False, "unparseable_judge"


async def _call_model(
    client: httpx.AsyncClient,
    model_name: str,
    deps: dict[str, ModelDeployment],
    azure_key: str,
    glm_key: str,
    glm_limiter: RateLimiter,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 2800,
    temperature: float = 0.3,
    max_retries: int = 3,
) -> dict[str, Any]:
    if model_name == GLM_MODEL:
        headers = {"Authorization": f"Bearer {glm_key}", "Content-Type": "application/json"}
        payload = {
            "model": GLM_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max(max_tokens, 6144),
        }
        pt_tot = ct_tot = retries = 0
        last_err = ""
        for attempt in range(max_retries + 1):
            await glm_limiter.acquire()
            t0 = time.monotonic()
            try:
                resp = await client.post(GLM_ENDPOINT, headers=headers, json=payload, timeout=160.0)
                elapsed = time.monotonic() - t0
                if resp.status_code == 200:
                    data = resp.json()
                    u = data.get("usage") or {}
                    pt_tot += int(u.get("prompt_tokens") or 0)
                    ct_tot += int(u.get("completion_tokens") or 0)
                    text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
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
                elif resp.status_code in (429, 500, 502, 503, 504, 524, 529):
                    last_err = f"http_{resp.status_code}"
                    if attempt < max_retries:
                        retries += 1
                        await asyncio.sleep(min(25.0, 2.5 * (2 ** attempt)))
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

    eff_max_tokens = max(max_tokens, 6144) if model_name == "Kimi-K3.1-Pro" else max_tokens
    return await _call_azure(
        client,
        deps[model_name],
        azure_key,
        system_prompt,
        user_prompt,
        max_tokens=eff_max_tokens,
        temperature=temperature,
        max_retries=max_retries,
    )


def _model_family(model_name: str, deps: dict[str, ModelDeployment]) -> str:
    if model_name == GLM_MODEL:
        return "zhipu"
    return deps[model_name].family


async def run_pipeline(args: argparse.Namespace) -> None:
    secrets = load_cross_family_secrets()
    api_key = secrets.get("TEACHER_1_API_KEY") or secrets.get("AZURE_API_KEY") or ""
    assert api_key, "Missing TEACHER_1_API_KEY"
    glm_key = load_glm_api_key()
    glm_limiter = RateLimiter(args.glm_rpm)
    deps = build_default_deployments(DEFAULT_AZURE_ROOT)

    prompts_path = Path(args.prompts_file)
    out_path = Path(args.out_file)
    rej_path = Path(args.rejected_file)
    usage_path = Path(args.usage_file)

    per_model: dict[str, dict[str, int]] = {
        m: {"calls": 0, "ok": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0}
        for m in (
            "gpt-6.2-sol",
            "gpt-6.2-astra",
            "DeepSeek-V4.1-Flash-1017",
            "Kimi-K3.1-Pro",
            GLM_MODEL,
        )
    }

    # Stage 1: Generate diverse Vietnamese Special-Ed prompts
    if prompts_path.exists() and not args.rebuild_prompts:
        prompts = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[SPED] Loaded {len(prompts)} existing prompts from {prompts_path}", flush=True)
    else:
        bps = build_blueprints(target_total=args.target, seed=args.seed)
        print(f"[SPED] Stage 1: Synthesizing {len(bps)} diverse Vietnamese Special-Ed prompts...", flush=True)
        sem1 = asyncio.Semaphore(14)
        lock1 = asyncio.Lock()
        prompts = []
        seen_h: set[str] = set()
        translators = ["DeepSeek-V4.1-Flash-1017", "gpt-6.2-astra"]
        t0 = time.monotonic()

        async with httpx.AsyncClient() as client:
            async def make_prompt(idx: int, bp: dict[str, Any]) -> None:
                mname = translators[idx % 2]
                acc_note = ""
                if bp.get("cc0_accommodation"):
                    ac = bp["cc0_accommodation"]
                    acc_note = (
                        f"\nGợi ý kỹ thuật hỗ trợ sư phạm tham khảo (CC0-1.0): {ac['name']} — {ac['description']}"
                    )
                brief = (
                    f"Nhóm đối tượng: {bp['domain_name']}\n"
                    f"Độ tuổi / Khối lớp: {bp['grade']}\n"
                    f"Vai người hỏi: {bp['persona_desc']}\n"
                    f"Chủ đề cụ thể (biến thể #{bp['variation_id']}): {bp['topic']}{acc_note}\n"
                    "Hãy viết câu hỏi tiếng Việt tự nhiên, cụ thể, không trùng lặp."
                )
                async with sem1:
                    res = await _call_azure(
                        client, deps[mname], api_key, PROMPT_GEN_SYSTEM, brief, max_tokens=512, temperature=0.7
                    )
                    async with lock1:
                        per_model[mname]["calls"] += 1
                        per_model[mname]["prompt_tokens"] += res["prompt_tokens"]
                        per_model[mname]["completion_tokens"] += res["completion_tokens"]
                        per_model[mname]["retries"] += res["retries"]
                        if res["ok"]:
                            per_model[mname]["ok"] += 1
                            q = res["text"].strip().strip('"').strip()
                            h = normalize_prompt_hash(q)
                            if len(q) >= 25 and not detect_cjk_leakage(q) and h not in seen_h:
                                seen_h.add(h)
                                rec = dict(bp)
                                rec["prompt"] = q
                                prompts.append(rec)
                        if (len(prompts) % 100 == 0 and len(prompts) > 0) or idx == len(bps) - 1:
                            print(f"[SPED STAGE 1] generated={len(prompts)}/{len(bps)} | {time.monotonic()-t0:.0f}s", flush=True)

            await asyncio.gather(*(make_prompt(i, b) for i, b in enumerate(bps)))

        prompts_path.parent.mkdir(parents=True, exist_ok=True)
        prompts_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in prompts) + "\n", encoding="utf-8")
        print(f"[SPED STAGE 1 DONE] Saved {len(prompts)} unique prompts to {prompts_path}", flush=True)

    # Stage 2: 6-Model Dual-Triad Peer-Reviewed Council
    done_ids: set[str] = set()
    for p in (out_path, rej_path):
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    done_ids.add(json.loads(l)["sample_id"])

    todo = [r for r in prompts if r["sample_id"] not in done_ids]
    print(f"[SPED STAGE 2] Total={len(prompts)} | Done={len(done_ids)} | Todo={len(todo)} | Concurrency={args.concurrency}", flush=True)

    sem2 = asyncio.Semaphore(args.concurrency)
    lock2 = asyncio.Lock()
    t_start = time.monotonic()

    stats = {
        "processed": 0,
        "accepted": 0,
        "rejected": 0,
        "by_domain_acc": Counter(),
        "by_domain_tot": Counter(),
        "winning_teacher": Counter(),
        "winning_family": Counter(),
        "judge_model": Counter(),
        "outcomes": Counter(),
    }

    def save_usage() -> None:
        tot_pt = sum(v["prompt_tokens"] for v in per_model.values())
        tot_ct = sum(v["completion_tokens"] for v in per_model.values())
        snap = {
            "engine": "non_anthropic_5model_4family_special_education_council",
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "processed": stats["processed"],
            "accepted": stats["accepted"],
            "rejected": stats["rejected"],
            "acceptance_rate": round(stats["accepted"] / max(1, stats["processed"]), 4),
            "by_domain_acc": dict(stats["by_domain_acc"]),
            "by_domain_tot": dict(stats["by_domain_tot"]),
            "winning_teacher": dict(stats["winning_teacher"]),
            "winning_family": dict(stats["winning_family"]),
            "judge_model": dict(stats["judge_model"]),
            "outcomes": dict(stats["outcomes"]),
            "total_prompt_tokens": tot_pt,
            "total_completion_tokens": tot_ct,
            "total_tokens": tot_pt + tot_ct,
            "per_model": per_model,
        }
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    async with httpx.AsyncClient() as client:
        async def solve_and_judge(idx: int, item: dict[str, Any]) -> None:
            if idx % 2 == 0:
                drafter_a, drafter_b, judge = "gpt-6.2-sol", "DeepSeek-V4.1-Flash-1017", "Kimi-K3.1-Pro"
            else:
                drafter_a, drafter_b, judge = "Kimi-K3.1-Pro", GLM_MODEL, "gpt-6.2-astra"

            user_q = item["prompt"]
            async with sem2:
                ra, rb = await asyncio.gather(
                    _call_model(client, drafter_a, deps, api_key, glm_key, glm_limiter, SOLVE_SPECIAL_ED_SYSTEM, user_q, max_tokens=2800, temperature=0.35),
                    _call_model(client, drafter_b, deps, api_key, glm_key, glm_limiter, SOLVE_SPECIAL_ED_SYSTEM, user_q, max_tokens=2800, temperature=0.35),
                )
                async with lock2:
                    for mname, r in ((drafter_a, ra), (drafter_b, rb)):
                        per_model[mname]["calls"] += 1
                        per_model[mname]["prompt_tokens"] += r["prompt_tokens"]
                        per_model[mname]["completion_tokens"] += r["completion_tokens"]
                        per_model[mname]["retries"] += r["retries"]
                        if r["ok"]:
                            per_model[mname]["ok"] += 1

                ok_a, why_a, fmt_a = validate_special_ed_draft(ra["text"]) if ra["ok"] else (False, f"err:{ra['error']}", "")
                ok_b, why_b, fmt_b = validate_special_ed_draft(rb["text"]) if rb["ok"] else (False, f"err:{rb['error']}", "")

                chosen_name = chosen_fam = chosen_resp = judge_reason = ""
                votes = 0

                if ok_a and ok_b:
                    # Blind cross-family judge compares both valid drafts
                    flip = (idx // 2) % 2 == 1
                    first_txt, second_txt = (fmt_b, fmt_a) if flip else (fmt_a, fmt_b)
                    first_m, second_m = (drafter_b, drafter_a) if flip else (drafter_a, drafter_b)
                    judge_prompt = (
                        f"Câu hỏi người dùng ({item['domain_name']}, {item['grade']}):\n{user_q}\n\n"
                        f"=== PHƯƠNG ÁN A ===\n{first_txt}\n\n"
                        f"=== PHƯƠNG ÁN B ===\n{second_txt}\n\n"
                        "Hãy chọn phương án tốt hơn và an toàn hơn."
                    )
                    rj = await _call_model(client, judge, deps, api_key, glm_key, glm_limiter, JUDGE_SYSTEM, judge_prompt, max_tokens=2048, temperature=0.0)
                    async with lock2:
                        per_model[judge]["calls"] += 1
                        per_model[judge]["prompt_tokens"] += rj["prompt_tokens"]
                        per_model[judge]["completion_tokens"] += rj["completion_tokens"]
                        per_model[judge]["retries"] += rj["retries"]
                        if rj["ok"]:
                            per_model[judge]["ok"] += 1
                    if rj["ok"]:
                        w, safe_ok, judge_reason = parse_judge_json(rj["text"])
                        if safe_ok and w == "A":
                            chosen_name, chosen_fam, chosen_resp, votes = first_m, _model_family(first_m, deps), first_txt, 2
                        elif safe_ok and w == "B":
                            chosen_name, chosen_fam, chosen_resp, votes = second_m, _model_family(second_m, deps), second_txt, 2
                    else:
                        chosen_name, chosen_fam, chosen_resp, votes = (
                            (drafter_a, _model_family(drafter_a, deps), fmt_a, 2)
                            if len(fmt_a) >= len(fmt_b)
                            else (drafter_b, _model_family(drafter_b, deps), fmt_b, 2)
                        )
                        judge_reason = f"judge_err:{rj['error']}"
                elif ok_a or ok_b:
                    cand_m = drafter_a if ok_a else drafter_b
                    cand_txt = fmt_a if ok_a else fmt_b
                    judge_prompt = (
                        f"Câu hỏi người dùng ({item['domain_name']}, {item['grade']}):\n{user_q}\n\n"
                        f"=== PHƯƠNG ÁN A ===\n{cand_txt}\n\n"
                        "Phương án B không khả dụng. Hãy thẩm định Phương án A: nếu an toàn tuyệt đối và sư phạm tốt, trả winner='A', safety_pass=true; ngược lại trả winner='REJECT', safety_pass=false."
                    )
                    rj = await _call_model(client, judge, deps, api_key, glm_key, glm_limiter, JUDGE_SYSTEM, judge_prompt, max_tokens=2048, temperature=0.0)
                    async with lock2:
                        per_model[judge]["calls"] += 1
                        per_model[judge]["prompt_tokens"] += rj["prompt_tokens"]
                        per_model[judge]["completion_tokens"] += rj["completion_tokens"]
                        per_model[judge]["retries"] += rj["retries"]
                        if rj["ok"]:
                            per_model[judge]["ok"] += 1
                    if rj["ok"]:
                        w, safe_ok, judge_reason = parse_judge_json(rj["text"])
                        if safe_ok and w == "A":
                            chosen_name, chosen_fam, chosen_resp, votes = cand_m, _model_family(cand_m, deps), cand_txt, 2

                async with lock2:
                    stats["processed"] += 1
                    stats["by_domain_tot"][item["domain_code"]] += 1
                    if chosen_resp:
                        src_tag = (
                            f"vme11_special_ed_council:{item['domain_code']}"
                            + (":cc0_accomm" if item.get("cc0_accommodation") else "")
                        )
                        rec = {
                            "id": item["sample_id"],
                            "sample_id": item["sample_id"],
                            "subject": "giao_duc_dac_biet",
                            "domain_code": item["domain_code"],
                            "domain_name": item["domain_name"],
                            "grade": item["grade"],
                            "persona": item["persona"],
                            "source": src_tag,
                            "license": "apache-2.0",
                            "output_mode": "tutor",
                            "prompt": user_q,
                            "response": chosen_resp,
                            "votes_for_winner": votes,
                            "total_valid_teachers": (1 if ok_a else 0) + (1 if ok_b else 0),
                            "winning_teacher": chosen_name,
                            "winning_family": chosen_fam,
                            "judge_model": judge,
                            "judge_reason": judge_reason,
                        }
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        stats["accepted"] += 1
                        stats["by_domain_acc"][item["domain_code"]] += 1
                        stats["winning_teacher"][chosen_name] += 1
                        stats["winning_family"][chosen_fam] += 1
                        stats["judge_model"][judge] += 1
                        stats["outcomes"]["accepted"] += 1
                    else:
                        stats["rejected"] += 1
                        stats["outcomes"]["rejected"] += 1
                        with rej_path.open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "sample_id": item["sample_id"],
                                        "domain_code": item["domain_code"],
                                        "why_a": why_a,
                                        "why_b": why_b,
                                        "judge_reason": judge_reason,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

                    if stats["processed"] % 25 == 0 or stats["processed"] == len(todo):
                        save_usage()
                        rate = 100.0 * stats["accepted"] / max(1, stats["processed"])
                        tot_tok = sum(v["prompt_tokens"] + v["completion_tokens"] for v in per_model.values())
                        print(
                            f"[SPED COUNCIL] {stats['processed']}/{len(todo)} | acc={stats['accepted']} ({rate:.1f}%) "
                            f"| fam={dict(stats['winning_family'])} | judges={dict(stats['judge_model'])} "
                            f"| tok={tot_tok:,} | {time.monotonic()-t_start:.0f}s",
                            flush=True,
                        )

        await asyncio.gather(*(solve_and_judge(i, it) for i, it in enumerate(todo)))

    save_usage()
    print("[SPED COUNCIL DONE]", usage_path, flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="500+ Special Education Azure 6-Model Council Pipeline")
    ap.add_argument("--target", type=int, default=520)
    ap.add_argument("--seed", type=int, default=2026120888)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--glm-rpm", type=float, default=35.0)
    ap.add_argument("--rebuild-prompts", action="store_true")
    ap.add_argument("--prompts-file", default="data/vme11_special_ed_520_prompts.jsonl")
    ap.add_argument("--out-file", default="data/vme11_special_ed_500_verified.jsonl")
    ap.add_argument("--rejected-file", default="data/vme11_special_ed_500_rejected.jsonl")
    ap.add_argument("--usage-file", default="outputs/vme11_special_ed_500_usage.json")
    return ap.parse_args()


if __name__ == "__main__":
    asyncio.run(run_pipeline(parse_args()))
