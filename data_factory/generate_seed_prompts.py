"""Generate high-grade GDPT 2018 STEM + English + Socratic seed prompts (`data/seed_prompts_v1.jsonl`).

100% original academic prompts (ZERO copyrighted NXBGDVN textbook passages, ZERO ungrounded
History/Geography/GDCD prompts). Designed for the 3-Teacher Council (Method A offline H100
batch for `openai/gpt-oss-120b` + live Microsoft Foundry DeepSeek-V4.1-Flash-1017 + live
flamo.aisolofounder.dev Qwen4-35B-A3B-FP8).
"""

from __future__ import annotations

import json
from pathlib import Path

SEED_PROMPTS: list[dict] = [
    # --- TOÁN THPT (GDPT 2018: Đại số, Giải tích, Hình học Oxyz, Xác suất, Đúng/Sai, Trả lời ngắn) ---
    {"id": "vme-toan-001", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tìm nghiệm x > 2 của phương trình x^2 - 5x + 6 = 0."},
    {"id": "vme-toan-002", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tính giá trị lớn nhất của hàm số f(x) = x^3 - 3x^2 + 2 trên đoạn [-1, 3]."},
    {"id": "vme-toan-003", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tính tích phân xác định I = ∫_0^2 (3x^2 + 2x + 1) dx."},
    {"id": "vme-toan-004", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Giải phương trình log_2(x - 1) + log_2(x + 1) = 3. Tìm nghiệm thực duy nhất x."},
    {"id": "vme-toan-005", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Trong không gian Oxyz, cho A(1, 2, 3), B(3, 0, 1). Tính độ dài đoạn thẳng AB dưới dạng căn rút gọn hoặc số thập phân chính xác (làm tròn 2 chữ số nếu vô tỉ, ưu tiên dạng căn chính xác như 2*sqrt(3))."},
    {"id": "vme-toan-006", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Một hộp có 5 bi đỏ và 3 bi xanh. Lấy ngẫu nhiên đồng thời 2 bi. Tính xác suất để lấy được 2 bi khác màu (trả lời dạng phân số tối giản a/b)."},
    {"id": "vme-toan-007", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tìm số hạng thứ 10 của cấp số cộng có u_1 = 4 và công sai d = 3."},
    {"id": "vme-toan-008", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tính tổng tất cả các nghiệm nguyên của bất phương trình x^2 - 6x + 5 <= 0."},
    {"id": "vme-toan-009", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Cho hàm số y = (2x + 1)/(x - 1). Tìm tổng giá trị của tiệm cận đứng x = a và tiệm cận ngang y = b (tính a + b)."},
    {"id": "vme-toan-010", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tính đạo hàm của hàm số y = x^4 - 4x^2 + 7 tại điểm x = 2."},
    {"id": "vme-toan-011", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Dạng THPT Đúng/Sai: Xét hàm số f(x) = x^3 - 3x. Đánh giá 4 mệnh đề sau (trả lời final_answer dạng Đ-S-Đ-S): a) f'(x) = 3x^2 - 3; b) Hàm số đồng biến trên (-1, 1); c) Điểm cực đại là x = -1; d) Giá trị cực tiểu là -2."},
    {"id": "vme-toan-012", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Trong không gian Oxyz, mặt phẳng (P): 2x - y + 2z - 9 = 0. Tính khoảng cách từ gốc tọa độ O(0,0,0) đến mặt phẳng (P)."},
    {"id": "vme-toan-013", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tìm số phức liên hợp của z = (1 + 2i)(3 - i) rồi tính phần ảo của z ngang."},
    {"id": "vme-toan-014", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Giải phương trình 3^(2x - 1) = 27. Tìm x."},
    {"id": "vme-toan-015", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Cho hình chóp S.ABCD có đáy là hình vuông cạnh a = 4, SA vuông góc với đáy và SA = 6. Tính thể tích khối chóp S.ABCD."},
    {"id": "vme-toan-016", "subject": "toan", "mode": "direct", "require_json_rubric": True, "prompt": "Tính diện tích hình phẳng giới hạn bởi đồ thị y = x^2, trục hoành và hai đường thẳng x = 0, x = 3."},
    {"id": "vme-toan-017", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Cho hai biến cố độc lập A và B với P(A) = 0.4, P(B) = 0.5. Tính xác suất P(A ∪ B)."},
    {"id": "vme-toan-018", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tìm tham số m để hàm số y = x^3 - 3x^2 + mx + 1 đạt cực tiểu tại x = 2."},
    {"id": "vme-toan-019", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Trong mặt phẳng Oxy, đường tròn (C): x^2 + y^2 - 4x + 6y - 12 = 0 có bán kính R bằng bao nhiêu?"},
    {"id": "vme-toan-020", "subject": "toan", "mode": "think", "require_json_rubric": True, "prompt": "Tính giới hạn lim_{x -> 2} (x^2 - 4)/(x - 2)."},

    # --- VẬT LÝ THPT (GDPT 2018: Dao động, Sóng, Nhiệt học, Điện từ, Hạt nhân) ---
    {"id": "vme-ly-001", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Một vật dao động điều hòa với phương trình x = 6cos(4πt + π/3) cm. Tính tốc độ cực đại của vật (đơn vị cm/s, giữ theo π dạng 24*pi)."},
    {"id": "vme-ly-002", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Một con lắc lò xo gồm vật nặng khối lượng m = 0.2 kg và lò xo có độ cứng k = 50 N/m. Tính tần số góc ω (đơn vị rad/s, chỉ ghi số)."},
    {"id": "vme-ly-003", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Truyền nhiệt lượng Q = 1500 J cho một khối khí trong xilanh, khí nở ra thực hiện công 600 J đẩy pít-tông. Tính độ biến thiên nội năng ΔU của khối khí theo Jun (J)."},
    {"id": "vme-ly-004", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Một sóng cơ có tần số f = 20 Hz truyền trong môi trường với tốc độ v = 1.6 m/s. Tính bước sóng λ theo đơn vị cm."},
    {"id": "vme-ly-005", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Một khối khí lí tưởng ở trạng thái 1 có p1 = 2 atm, V1 = 6 lít được nén đẳng nhiệt sang trạng thái 2 có V2 = 3 lít. Tính áp suất p2 theo atm."},
    {"id": "vme-ly-006", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Một đoạn dây dẫn thẳng dài l = 0.5 m mang dòng điện I = 4 A đặt vuông góc với các đường sức từ của từ trường đều có B = 0.2 T. Tính độ lớn lực từ tác dụng lên đoạn dây (đơn vị N)."},
    {"id": "vme-ly-007", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Dạng THPT Đúng/Sai: Xét quá trình đun nóng nước nguyên chất ở áp suất 1 atm. Đánh giá 4 ý (trả lời dạng Đ-S-Đ-S): a) Khi nước đang sôi ở 100°C, nhiệt độ nước giữ không đổi; b) Nội năng của nước tăng trong quá trình đun nóng; c) Nhiệt hóa hơi riêng của nước phụ thuộc vào khối lượng nước; d) Sự bay hơi chỉ xảy ra ở 100°C."},
    {"id": "vme-ly-008", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Một chất phóng xạ có chu kì bán rã T = 10 ngày. Ban đầu có N0 = 80 g chất phóng xạ. Sau 30 ngày khối lượng chất phóng xạ còn lại là bao nhiêu gam?"},
    {"id": "vme-ly-009", "subject": "vat_ly", "mode": "direct", "require_json_rubric": True, "prompt": "Một vật rơi tự do từ độ cao h = 45 m với g = 10 m/s^2. Tính thời gian rơi của vật (đơn vị giây)."},
    {"id": "vme-ly-010", "subject": "vat_ly", "mode": "think", "require_json_rubric": True, "prompt": "Mắc điện trở R1 = 6 Ω nối tiếp với R2 = 12 Ω vào hiệu điện thế U = 36 V. Tính cường độ dòng điện chạy qua mạch chính (đơn vị A)."},

    # --- HÓA HỌC THPT (GDPT 2018: Cân bằng hóa học, Ester, Pin điện hóa, Phức chất, Kim loại) ---
    {"id": "vme-hoa-001", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Tính pH của dung dịch HCl có nồng độ 0.01 M ở 25°C."},
    {"id": "vme-hoa-002", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Đốt cháy hoàn toàn 0.1 mol methane (CH4) trong oxygen dư. Tính số mol CO2 tạo thành."},
    {"id": "vme-hoa-003", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Cho thế điện cực chuẩn E°(Zn2+/Zn) = -0.76 V và E°(Cu2+/Cu) = +0.34 V. Tính sức điện động chuẩn E°_pin của pin điện hóa Zn-Cu (đơn vị V)."},
    {"id": "vme-hoa-004", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Thủy phân hoàn toàn 8.8 gam ethyl acetate (CH3COOC2H5, M = 88) bằng dung dịch NaOH dư. Tính khối lượng muối sodium acetate (CH3COONa, M = 82) thu được theo gam."},
    {"id": "vme-hoa-005", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Cho 5.6 gam sắt (Fe, M = 56) tác dụng hoàn toàn với dung dịch HCl dư. Tính số mol khí H2 sinh ra."},
    {"id": "vme-hoa-006", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Lên men 180 gam glucose (C6H12O6, M = 180) thành ethanol (C2H5OH, M = 46) với hiệu suất 80%. Tính khối lượng ethanol thu được theo gam."},
    {"id": "vme-hoa-007", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Số nguyên tử carbon trong một phân tử alanine (H2N-CH(CH3)-COOH) là bao nhiêu?"},
    {"id": "vme-hoa-008", "subject": "hoa_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Dạng THPT Đúng/Sai: Xét phản ứng tổng hợp ammonia: N2(g) + 3H2(g) ⇌ 2NH3(g), ΔrH°298 = -91.8 kJ. Đánh giá 4 ý (trả lời dạng Đ-S-Đ-S): a) Phản ứng thuận là phản ứng tỏa nhiệt; b) Tăng áp suất làm cân bằng chuyển dịch theo chiều thuận; c) Tăng nhiệt độ làm cân bằng chuyển dịch theo chiều thuận; d) Chất xúc tác làm tăng hằng số cân bằng Kc."},

    # --- SINH HỌC THPT (GDPT 2018: Di truyền phân tử, Quy luật Mendel, Tiến hóa, Sinh thái) ---
    {"id": "vme-sinh-001", "subject": "sinh_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Một phân tử DNA mạch kép có 2400 nucleotide, trong đó số nucleotide loại A chiếm 30%. Tính số nucleotide loại G của phân tử DNA này."},
    {"id": "vme-sinh-002", "subject": "sinh_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Ở đậu Hà Lan, alen A quy định hạt vàng trội hoàn toàn so với alen a quy định hạt xanh. Phép lai Aa × Aa cho tỉ lệ kiểu hình hạt vàng ở đời con F1 là bao nhiêu phần trăm (chỉ ghi số)?"},
    {"id": "vme-sinh-003", "subject": "sinh_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Một tế bào sinh dưỡng có bộ nhiễm sắc thể 2n = 16 trải qua 3 lần nguyên phân liên tiếp. Tính tổng số tế bào con được tạo thành."},
    {"id": "vme-sinh-004", "subject": "sinh_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Một quần thể cân bằng di truyền Hardy-Weinberg có tần số alen lặn a là q = 0.2. Tính tần số kiểu gen dị hợp Aa."},

    # --- TIẾNG ANH THPT & TIN HỌC (GDPT 2018) ---
    {"id": "vme-anh-001", "subject": "tieng_anh", "mode": "direct", "require_json_rubric": True, "prompt": "Chọn đáp án đúng (A, B, C, hoặc D): By the time we arrived at the station, the train ______. A. leaves  B. has left  C. had left  D. was leaving"},
    {"id": "vme-anh-002", "subject": "tieng_anh", "mode": "direct", "require_json_rubric": True, "prompt": "Chọn đáp án đúng (A, B, C, hoặc D): If she ______ harder last semester, she would have passed the scholarship exam. A. studies  B. studied  C. had studied  D. would study"},
    {"id": "vme-anh-003", "subject": "tieng_anh", "mode": "direct", "require_json_rubric": True, "prompt": "Chọn đáp án đúng (A, B, C, hoặc D): Not only ______ the math competition, but he also helped his classmates prepare. A. he won  B. did he win  C. won he  D. was he winning"},
    {"id": "vme-tin-001", "subject": "tin_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Đổi số nhị phân 101101_2 sang hệ thập phân."},
    {"id": "vme-tin-002", "subject": "tin_hoc", "mode": "think", "require_json_rubric": True, "prompt": "Trong thuật toán tìm kiếm nhị phân (Binary Search) trên mảng đã sắp xếp gồm 1024 phần tử, số phép so sánh tối đa trong trường hợp xấu nhất là bao nhiêu (tính floor(log2(1024)) + 1)?"},

    # --- SOCRATIC ERROR DIAGNOSIS (Phát hiện lỗi tư duy ẩn của học sinh) ---
    {"id": "vme-soc-001", "subject": "socratic", "mode": "think", "require_json_rubric": True, "prompt": "Một học sinh giải phương trình sqrt(x + 2) = x như sau: 'Bình phương hai vế ta được x + 2 = x^2 => x^2 - x - 2 = 0 => x = 2 hoặc x = -1. Vậy phương trình có 2 nghiệm x = 2 và x = -1.' Hãy chỉ ra lỗi tư duy ẩn của học sinh và xác định nghiệm đúng duy nhất (final_answer chỉ ghi nghiệm đúng)."},
    {"id": "vme-soc-002", "subject": "socratic", "mode": "think", "require_json_rubric": True, "prompt": "Một học sinh tính đạo hàm của y = sin(2x) và viết y' = cos(2x). Hãy chỉ ra lỗi sai (quên quy tắc đạo hàm hàm hợp) và tính giá trị đúng của y'(0) (final_answer chỉ ghi số)."},
    {"id": "vme-soc-003", "subject": "socratic", "mode": "think", "require_json_rubric": True, "prompt": "Một học sinh chia cả hai vế của bất phương trình -2x > 6 cho -2 và kết luận x > -3. Hãy chỉ ra lỗi sai về đổi chiều bất đẳng thức và tìm nghiệm nguyên lớn nhất thỏa mãn bất phương trình đúng (final_answer chỉ ghi số nguyên đó)."},
]


def main() -> None:
    out_path = Path("/Users/starrybooapp/Desktop/ASFVME/VME-1.0/data/seed_prompts_v1.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in SEED_PROMPTS:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(SEED_PROMPTS)} seed prompts to {out_path}")


if __name__ == "__main__":
    main()
