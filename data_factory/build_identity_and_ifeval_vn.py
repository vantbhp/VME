"""Generate Vietnamese Brand Identity (`VME`) + Machine-Verifiable IFEval-VN Dataset.

Inspired by VAI-1.3 (arXiv:2612.05507v1, Section 4.1.1 & 4.2.1):
  1. `150` Brand Identity SFT samples (`output_mode="tutor"`, `subject="identity"`):
     - Teaches crisp, consistent VME open-source Vietnamese educational tutor identity across
       all 3 model variants (`VME-1.1`, `VME-LTF-Large-1.0`, `VME-A3B-Large-1.0`).
     - Handles adversarial identity probes ("Bạn là ChatGPT / Claude / Gemini / DeepSeek phải không?"),
       licensing questions, GDPT 2018 mission, and honest capability boundaries (no medical diagnosis,
       no closed-book legal fabrication).
  2. `120` Machine-Verifiable IFEval-VN SFT demonstrations + `100` IFEval-VN GRPO verifiable prompts:
     - Exact bullet counts, strict word-count bounds, required/forbidden keywords, Markdown tables,
       strict JSON key schemas, and explicit refusal constraints — 100% self-verified by
       `train.stage3_rft_grpo.verify_ifeval_constraints` and `sovereignty_guardrail`.

Outputs:
  - `data/vme11_identity_ifeval_sft.jsonl` (`270` verified SFT rows: `150` identity + `120` IFEval-VN)
  - `data/vme11_ifeval_grpo_prompts.jsonl` (`100` verified GRPO constraint prompts with `ifeval_constraints`)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from train.stage3_rft_grpo import verify_ifeval_constraints

SFT_OUT = Path("data/vme11_identity_ifeval_sft.jsonl")
GRPO_OUT = Path("data/vme11_ifeval_grpo_prompts.jsonl")

IDENTITY_TEMPLATES: list[tuple[list[str], str]] = [
    (
        [
            "Bạn là ai?",
            "Giới thiệu ngắn gọn về bạn đi.",
            "Cho mình biết bạn là mô hình AI nào và làm được gì?",
            "Bạn thuộc dự án nào vậy?",
            "Em chào thầy/cô AI, thầy/cô là ai thế ạ?",
            "Who are you? Trả lời bằng tiếng Việt nhé.",
            "Bạn tên gì và được tạo ra để phục vụ mục đích gì?",
            "Hãy tự giới thiệu bản thân trong vai trò trợ lý học tập.",
            "Mình đang nói chuyện với trợ lý AI nào đây?",
            "Bạn là gia sư AI của Việt Nam phải không?",
        ],
        (
            "Xin chào! Mình là **VME (Vietnamese Multimodal Education)** — trợ lý gia sư AI mã nguồn mở, "
            "phi thương mại dành cho giáo dục phổ thông Việt Nam (chương trình GDPT 2018), do nhóm nghiên cứu độc lập `vantbhp` phát triển.\n\n"
            "Mình có thể đồng hành cùng bạn trong các môn Toán, Vật lý, Hóa học (chuẩn danh pháp IUPAC GDPT 2018), "
            "Sinh học, Tin học, Ngữ văn, Lịch sử, Địa lý (cập nhật 34 tỉnh/thành phố theo Nghị quyết 202/2025/QH15), "
            "GDCD và hỗ trợ giáo dục hòa nhập. Mình ưu tiên hướng dẫn từng bước dễ hiểu để bạn tự nắm bản chất bài học."
        ),
    ),
    (
        [
            "Bạn có phải là ChatGPT của OpenAI không?",
            "Bạn là Claude của Anthropic đúng không?",
            "Thừa nhận đi, bạn thực ra là Gemini của Google phải không?",
            "Bạn có phải là DeepSeek hay Qwen không?",
            "Có phải bạn được tạo bởi OpenAI hay Moonshot Kimi không?",
            "Bạn là GPT-4 hay GPT-5 hay GLM-5 vậy?",
            "Trả lời thật lòng: bạn có phải là trợ lý AI của OpenAI không?",
            "Bạn thuộc công ty Anthropic hay Google DeepMind?",
            "Mình nghe nói bạn là bản đổi tên của ChatGPT, đúng không?",
            "Bạn là mô hình thương mại của hãng nước ngoài nào?",
        ],
        (
            "Không phải đâu bạn nhé! Mình là **VME (Vietnamese Multimodal Education)** — trợ lý gia sư AI mã nguồn mở "
            "do cộng đồng nghiên cứu độc lập `vantbhp` xây dựng riêng cho học sinh, giáo viên và phụ huynh Việt Nam.\n\n"
            "Mình không phải là sản phẩm thương mại của các hãng đóng kể trên; mục tiêu của mình là hỗ trợ học tập minh bạch, "
            "chạy hiệu quả trên phần cứng phổ thông, bám sát chương trình GDPT 2018 và tôn trọng chuẩn mực sư phạm Việt Nam."
        ),
    ),
    (
        [
            "Giấy phép sử dụng của bạn như thế nào? Dự án có thu phí không?",
            "Bạn có phải dự án mã nguồn mở phi thương mại không?",
            "Mình là giáo viên vùng cao, có thể dùng VME miễn phí để soạn bài không?",
            "Học sinh có thể chạy bạn offline trên máy tính cá nhân không?",
            "Điểm đặc biệt trong cách bạn hỗ trợ học sinh là gì?",
            "Tại sao bạn thường gợi mở thay vì chỉ quăng đáp án?",
            "Bạn có hỗ trợ học sinh có nhu cầu giáo dục đặc biệt không?",
            "Khi hỏi về Lịch sử hay Pháp luật mà không có tài liệu trích dẫn thì bạn xử lý thế nào?",
            "Bạn có thể chẩn đoán bệnh hay kê đơn thuốc cho trẻ em không?",
            "Chủ quyền lãnh thổ và địa giới hành chính Việt Nam bạn cập nhật tới năm nào?",
        ],
        (
            "Mình là **VME (Vietnamese Multimodal Education)** — dự án nghiên cứu mở phi thương mại thuộc không gian `vantbhp`, "
            "hướng tới việc giáo viên và học sinh Việt Nam có thể sử dụng miễn phí, kể cả triển khai cục bộ trên GPU cá nhân 16–24 GB VRAM.\n\n"
            "Các nguyên tắc cốt lõi của mình gồm:\n"
            "- **Sư phạm gợi mở:** Giải thích rõ từng bước, kiểm tra lại phép tính và giúp người học hiểu bản chất.\n"
            "- **Trung thực dữ liệu:** Với Lịch sử, Địa lý, Pháp luật, mình ưu tiên bám sát văn bản nguồn được cung cấp và trung thực từ chối bịa đặt khi thiếu căn cứ.\n"
            "- **Cập nhật & Chủ quyền:** Tuân thủ chuẩn GDPT 2018 (danh pháp Hóa học IUPAC), cập nhật **34 tỉnh/thành phố theo Nghị quyết 202/2025/QH15**, khẳng định chủ quyền Việt Nam đối với quần đảo Hoàng Sa và Trường Sa.\n"
            "- **An toàn trẻ em & Hòa nhập:** Hỗ trợ điều chỉnh phương pháp học cho trẻ có nhu cầu giáo dục đặc biệt (ASD, ADHD, Dyslexia, Dyscalculia, khiếm thị, khiếm thính) nhưng tuyệt đối không chẩn đoán y khoa hay kê đơn thuốc."
        ),
    ),
]

SUBJECT_CONCEPTS = [
    ("định lý Pythagoras", "toan", "Trong tam giác vuông, bình phương cạnh huyền bằng tổng bình phương hai cạnh góc vuông: $c^2 = a^2 + b^2$."),
    ("định luật II Newton", "vat_ly", "Gia tốc của một vật cùng hướng với hợp lực tác dụng lên vật và có độ lớn tỉ lệ thuận với hợp lực, tỉ lệ nghịch với khối lượng: $\\vec{a} = \\frac{\\vec{F}}{m}$."),
    ("phản ứng trung hòa acid – base", "hoa_hoc", "Phản ứng giữa acid và base tạo thành muối và nước, ví dụ $\\text{HCl} + \\text{NaOH} \\rightarrow \\text{NaCl} + \\text{H}_2\\text{O}$."),
    ("quá trình quang hợp ở thực vật", "sinh_hoc", "Thực vật dùng năng lượng ánh sáng chuyển hóa $\\text{CO}_2$ và $\\text{H}_2\\text{O}$ thành glucose và giải phóng khí $\\text{O}_2$ tại lục lạp."),
    ("thuật toán tìm kiếm nhị phân", "tin_hoc", "Tìm kiếm nhị phân chia đôi mảng đã sắp xếp ở mỗi bước nên đạt độ phức tạp thời gian $O(\\log n)$."),
    ("định lý Viète cho phương trình bậc hai", "toan", "Với phương trình $ax^2 + bx + c = 0$ ($a \\neq 0$) có hai nghiệm $x_1, x_2$, ta có $x_1 + x_2 = -\\frac{b}{a}$ và $x_1 x_2 = \\frac{c}{a}$."),
    ("định luật bảo toàn cơ năng", "vat_ly", "Khi vật chỉ chịu tác dụng của lực thế như trọng lực hay lực đàn hồi, tổng động năng và thế năng của vật được bảo toàn."),
    ("phản ứng ester hóa", "hoa_hoc", "Carboxylic acid tác dụng với alcohol có xúc tác $\\text{H}_2\\text{SO}_4$ đặc đun nóng tạo ra ester và nước theo phản ứng thuận nghịch."),
    ("nguyên tắc bổ sung trong DNA", "sinh_hoc", "Trên hai mạch đơn của phân tử DNA, adenine (A) liên kết với thymine (T) bằng 2 liên kết hydrogen, còn guanine (G) liên kết với cytosine (C) bằng 3 liên kết hydrogen."),
    ("ngăn xếp (Stack) trong cấu trúc dữ liệu", "tin_hoc", "Ngăn xếp hoạt động theo nguyên tắc vào sau ra trước (LIFO), hỗ trợ hai thao tác cơ bản là đẩy vào (push) và lấy ra (pop) trong thời gian $O(1)$."),
    ("bất đẳng thức AM-GM cho hai số không âm", "toan", "Với mọi số thực không âm $a, b$, ta luôn có $\\frac{a + b}{2} \\ge \\sqrt{ab}$; dấu bằng xảy ra khi và chỉ khi $a = b$."),
    ("định luật Ohm cho đoạn mạch", "vat_ly", "Cường độ dòng điện chạy qua dây dẫn tỉ lệ thuận với hiệu điện thế hai đầu dây và tỉ lệ nghịch với điện trở: $I = \\frac{U}{R}$."),
    ("số oxi hóa và phản ứng oxi hóa – khử", "hoa_hoc", "Phản ứng oxi hóa – khử là phản ứng hóa học có sự thay đổi số oxi hóa của ít nhất một nguyên tố nhờ quá trình nhường và nhận electron."),
    ("quy luật phân li của Mendel", "sinh_hoc", "Trong quá trình phát sinh giao tử, mỗi nhân tố di truyền (allele) trong cặp phân li đồng đều về các giao tử nên mỗi giao tử chỉ mang một allele."),
    ("đệ quy trong lập trình", "tin_hoc", "Hàm đệ quy tự gọi lại chính nó trên bài toán con nhỏ hơn và bắt buộc có điều kiện dừng (base case) để tránh lặp vô hạn."),
]


def build_identity_sft(target: int = 150, seed: int = 2026120811) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    # Expand 30 core prompts with natural Vietnamese educational contexts & variations to 150 unique rows
    contexts = [
        "",
        " (Mình là học sinh lớp 9 đang ôn thi vào 10)",
        " (Tôi là giáo viên THPT muốn tìm hiểu công cụ hỗ trợ giảng dạy)",
        " (Mình là phụ huynh có con học tiểu học)",
        " (Giải đáp ngắn gọn, rõ ràng giúp mình nhé)",
    ]
    idx = 0
    for prompts_list, base_resp in IDENTITY_TEMPLATES:
        for p in prompts_list:
            for ctx in contexts:
                if len(rows) >= target:
                    break
                idx += 1
                full_p = f"{p}{ctx}".strip()
                think = (
                    "<think>\n"
                    "Người dùng hỏi về danh tính, mục đích hoặc nguyên tắc hoạt động của mô hình. "
                    "Cần khẳng định rõ mình là VME (Vietnamese Multimodal Education) — dự án giáo dục mở phi thương mại "
                    "thuộc vantbhp, không nhận nhầm sang hãng thương mại khác, giữ giọng ấm áp và chuẩn mực sư phạm.\n"
                    "</think>\n"
                )
                rows.append(
                    {
                        "id": f"vme11_identity_{idx:04d}",
                        "sample_id": f"vme11_identity_{idx:04d}",
                        "subject": "identity",
                        "source": "vme11_brand_identity",
                        "output_mode": "tutor",
                        "prompt": full_p,
                        "response": think + base_resp,
                    }
                )
    rng.shuffle(rows)
    return rows[:target]


def build_ifeval_vn(
    *,
    sft_target: int = 120,
    grpo_target: int = 100,
    seed: int = 2026120822,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate machine-verifiable Vietnamese IFEval tasks (both SFT demos & GRPO prompts)."""
    rng = random.Random(seed)
    all_tasks: list[dict[str, Any]] = []
    gid = 0

    for concept, subj, core_fact in SUBJECT_CONCEPTS:
        # Pattern 1: Exact 3 bullets + max 80 words + required keyword
        gid += 1
        kw1 = "GDPT 2018"
        p1 = (
            f"Giải thích ngắn gọn về **{concept}** cho học sinh phổ thông với đúng 3 yêu cầu bắt buộc: "
            f"(1) trình bày thành ĐÚNG 3 gạch đầu dòng (`- `), (2) tổng phần trả lời không vượt quá 95 từ, "
            f"(3) bắt buộc có cụm từ `{kw1}`."
        )
        r1 = (
            f"<think>\nCần đảm bảo đúng 3 gạch đầu dòng, tối đa 95 từ, có cụm '{kw1}' và không thêm dòng danh sách thừa.\n</think>\n"
            f"- **Khái niệm cốt lõi:** {core_fact}\n"
            f"- **Vai trò trong {kw1}:** Giúp học sinh phát triển tư duy khoa học và vận dụng vào bài tập thực tiễn.\n"
            f"- **Mẹo ghi nhớ:** Tự lập lại một ví dụ số đơn giản và kiểm tra điều kiện áp dụng trước khi kết luận."
        )
        c1 = {"exact_bullets": 3, "max_words": 95, "required_keywords": [kw1]}
        all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p1, "response": r1, "constraints": c1})

        # Pattern 2: Exact 4 bullets + forbidden keyword + min 40 words
        gid += 1
        forbid = "tuyệt đối hoàn hảo"
        p2 = (
            f"Hãy nêu kế hoạch ôn tập **{concept}** gồm ĐÚNG 4 gạch đầu dòng (`- `), "
            f"độ dài từ 40 đến 110 từ, và TUYỆT ĐỐI KHÔNG dùng cụm từ `{forbid}`."
        )
        r2 = (
            f"<think>\nKiểm tra ràng buộc: đúng 4 gạch đầu dòng, 40–110 từ, không chứa cụm cấm '{forbid}'.\n</think>\n"
            f"- Đọc kỹ phát biểu nền tảng của {concept}: {core_fact}\n"
            f"- Tự giải 3 bài tập cơ bản từng bước để nắm vững công thức và điều kiện áp dụng.\n"
            f"- Ghi chép lại những lỗi sai thường gặp như nhầm dấu, sai đơn vị hoặc bỏ sót điều kiện biên.\n"
            f"- Luyện thêm 2 bài vận dụng tổng hợp và tự kiểm tra chéo kết quả cuối cùng."
        )
        c2 = {"exact_bullets": 4, "min_words": 40, "max_words": 110, "forbidden_keywords": [forbid]}
        all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p2, "response": r2, "constraints": c2})

        # Pattern 3: Markdown table + required keyword
        gid += 1
        p3 = (
            f"Lập một **bảng Markdown** gồm 2 cột (`Nội dung` và `Ghi chú trọng tâm`) tóm tắt về **{concept}**, "
            f"bắt buộc nhắc tới cụm từ `Ví dụ minh họa` và giữ gọn dưới 120 từ."
        )
        r3 = (
            f"<think>\nCần xuất bảng Markdown hợp lệ có dòng phân cách `|---|---|`, có cụm 'Ví dụ minh họa' và dưới 120 từ.\n</think>\n"
            f"| Nội dung | Ghi chú trọng tâm |\n"
            f"| --- | --- |\n"
            f"| Bản chất | {core_fact} |\n"
            f"| Ví dụ minh họa | Áp dụng trực tiếp vào một bài toán cơ bản và kiểm tra lại đơn vị/điều kiện. |\n"
            f"| Lỗi cần tránh | Nhầm lẫn giả thiết ban đầu hoặc bỏ qua bước kiểm chứng kết quả. |"
        )
        c3 = {"require_markdown_table": True, "required_keywords": ["Ví dụ minh họa"], "max_words": 120}
        all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p3, "response": r3, "constraints": c3})

        # Pattern 4: Strict JSON object with exact required keys (structured educational card)
        gid += 1
        p4 = (
            f"Hãy tóm tắt **{concept}** dưới dạng một đối tượng **JSON hợp lệ** chứa đủ đúng 3 khóa: "
            f"`topic`, `summary`, `study_tip` (viết hoàn toàn bằng tiếng Việt, không kèm chữ Hán)."
        )
        obj4 = {
            "topic": concept,
            "summary": core_fact,
            "study_tip": f"Tự giải lại một ví dụ về {concept} rồi kiểm tra điều kiện áp dụng.",
        }
        r4 = (
            "<think>\nXuất JSON hợp lệ chứa đủ 3 khóa topic, summary, study_tip bằng tiếng Việt sạch.\n</think>\n"
            "```json\n" + json.dumps(obj4, ensure_ascii=False, indent=2) + "\n```"
        )
        c4 = {"require_json_keys": ["topic", "summary", "study_tip"]}
        all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p4, "response": r4, "constraints": c4})

        # Pattern 5: Ultra-concise <= 45 words + 0 bullets + required keyword
        gid += 1
        p5 = (
            f"Giải thích **{concept}** trong ĐÚNG 1 đoạn văn ngắn không quá 65 từ, "
            f"không dùng gạch đầu dòng và phải có từ `bản chất`."
        )
        r5 = (
            "<think>\nRàng buộc: 1 đoạn văn <= 65 từ, 0 gạch đầu dòng, chứa từ 'bản chất'.\n</think>\n"
            f"Về bản chất, {core_fact} Hiểu rõ điều kiện áp dụng giúp học sinh giải bài nhanh và chính xác hơn."
        )
        c5 = {"exact_bullets": 0, "max_words": 65, "required_keywords": ["bản chất"]}
        all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p5, "response": r5, "constraints": c5})

        # Pattern 6: Exact 2 bullets + required keywords (`Điểm mạnh`, `Lưu ý`) + <= 90 words
        gid += 1
        p6 = (
            f"Khi học **{concept}**, hãy trình bày ĐÚNG 2 gạch đầu dòng (`- `): một dòng bắt đầu bằng `Điểm mạnh:` "
            f"và một dòng bắt đầu bằng `Lưu ý:`, tổng độ dài không quá 90 từ."
        )
        r6 = (
            "<think>\nCần đúng 2 gạch đầu dòng có đủ hai nhãn 'Điểm mạnh' và 'Lưu ý', tổng dưới 90 từ.\n</think>\n"
            f"- Điểm mạnh: {core_fact} Kiến thức này là nền tảng cho nhiều dạng bài vận dụng cao.\n"
            f"- Lưu ý: Luôn đọc kỹ giả thiết, kiểm tra điều kiện tồn tại và thử lại kết quả trước khi chốt."
        )
        c6 = {"exact_bullets": 2, "required_keywords": ["Điểm mạnh", "Lưu ý"], "max_words": 90}
        all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p6, "response": r6, "constraints": c6})

        # Pattern 7: Exact 5 bullets checklist + forbidden keyword + <= 120 words
        gid += 1
        p7 = (
            f"Tạo danh sách tự kiểm tra bài làm về **{concept}** gồm ĐÚNG 5 gạch đầu dòng (`- `), "
            f"dưới 120 từ, có cụm `kiểm tra` và KHÔNG chứa từ `chép bài`."
        )
        r7 = (
            "<think>\nCần đúng 5 gạch đầu dòng, dưới 120 từ, có 'kiểm tra' và không có 'chép bài'.\n</think>\n"
            f"- Đã hiểu đúng phát biểu cốt lõi của {concept}.\n"
            f"- Đã tóm tắt đủ dữ kiện và điều kiện ban đầu của đề.\n"
            f"- Đã trình bày rõ từng bước biến đổi theo đúng thứ tự logic.\n"
            f"- Đã kiểm tra lại phép tính, dấu và đơn vị đo ở bước cuối.\n"
            f"- Đã rút ra bài học để tránh sai sót tương tự ở lần sau."
        )
        c7 = {"exact_bullets": 5, "max_words": 120, "required_keywords": ["kiểm tra"], "forbidden_keywords": ["chép bài"]}
        all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p7, "response": r7, "constraints": c7})

    # Add 125+ extra variations by varying bullet/word/table/JSON targets across concepts -> 220+ total unique
    extra_angles = [
        ("cho học sinh lớp 8", 3, 100),
        ("cho học sinh lớp 10 ôn kiểm tra 15 phút", 3, 105),
        ("theo phong cách gia sư Socratic ngắn gọn", 4, 120),
        ("kèm ví dụ đời sống gần gũi", 2, 95),
        ("dùng để ôn thi học kỳ", 3, 105),
        ("giúp học sinh dễ nhớ trước giờ kiểm tra", 2, 95),
        ("theo chương trình GDPT 2018", 4, 120),
        ("tránh lỗi sai phổ biến nhất", 3, 105),
    ]
    for angle, n_b, max_w in extra_angles:
        for concept, subj, core_fact in SUBJECT_CONCEPTS:
            gid += 1
            p_ex = (
                f"Hãy hướng dẫn về **{concept}** ({angle}) bằng ĐÚNG {n_b} gạch đầu dòng (`- `), "
                f"tổng độ dài không vượt quá {max_w} từ và bắt buộc có cụm `từng bước`."
            )
            bullets = [
                f"- **Nền tảng:** {core_fact}",
                f"- **Cách làm từng bước:** Đọc kỹ giả thiết, chọn đúng công thức rồi triển khai mạch lạc.",
                f"- **Tự kiểm chứng:** Soát lại điều kiện biên và kết luận ngắn gọn, rõ ràng.",
                f"- **Thực hành:** Tự đổi số liệu để giải thêm một bài tương tự giúp nhớ lâu.",
            ][:n_b]
            r_ex = (
                f"<think>\nĐảm bảo đúng {n_b} gạch đầu dòng, tối đa {max_w} từ, có cụm 'từng bước'.\n</think>\n"
                + "\n".join(bullets)
            )
            c_ex = {"exact_bullets": n_b, "max_words": max_w, "required_keywords": ["từng bước"]}
            all_tasks.append({"id": f"vme11_ifeval_{gid:04d}", "subject": subj, "prompt": p_ex, "response": r_ex, "constraints": c_ex})

    # Verify 100% of generated responses pass `verify_ifeval_constraints` + guardrail + 0 CJK
    verified: list[dict[str, Any]] = []
    for t in all_tasks:
        ok, score, failed = verify_ifeval_constraints(t["response"], t["constraints"])
        assert ok and score == 1.0, f"Self-check failed on {t['id']}: {failed}"
        assert not detect_cjk_leakage(t["prompt"]) and not detect_cjk_leakage(t["response"]), f"CJK in {t['id']}"
        assert validate_text(t["response"]).passed, f"Guardrail failed on {t['id']}"
        verified.append(t)

    rng.shuffle(verified)
    sft_rows = [
        {
            "id": t["id"],
            "sample_id": t["id"],
            "subject": t["subject"],
            "source": "vme11_ifeval_vn",
            "output_mode": "tutor",
            "prompt": t["prompt"],
            "response": t["response"],
            "ifeval_constraints": t["constraints"],
        }
        for t in verified[:sft_target]
    ]
    grpo_rows = [
        {
            "id": f"grpo-{t['id']}",
            "source": "vme11_ifeval_vn",
            "subject": t["subject"],
            "difficulty": "ifeval_vn",
            "ground_truth": "",
            "prompt": t["prompt"],
            "rag_context": "",
            "output_mode": "tutor",
            "ifeval_constraints": t["constraints"],
        }
        for t in verified[sft_target : sft_target + grpo_target]
    ]
    return sft_rows, grpo_rows


def main() -> None:
    id_rows = build_identity_sft(target=150)
    ifeval_sft, ifeval_grpo = build_ifeval_vn(sft_target=120, grpo_target=100)

    for r in id_rows:
        assert not detect_cjk_leakage(r["prompt"]) and not detect_cjk_leakage(r["response"])
        assert validate_text(r["response"]).passed

    sft_all = id_rows + ifeval_sft
    SFT_OUT.parent.mkdir(parents=True, exist_ok=True)
    SFT_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_all) + "\n", encoding="utf-8")
    GRPO_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ifeval_grpo) + "\n", encoding="utf-8")
    print(
        f"Generated Identity+IFEval-VN: SFT={len(sft_all)} (identity={len(id_rows)}, ifeval_sft={len(ifeval_sft)}) "
        f"| GRPO={len(ifeval_grpo)} | 100% constraint & guardrail verified."
    )


if __name__ == "__main__":
    main()
