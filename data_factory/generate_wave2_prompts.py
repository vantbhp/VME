"""Generate 500 unique, mathematically verified GDPT 2018 STEM + Tin + Socratic prompts for H100 Wave 2.

100% original parametric academic problems (ZERO copyrighted NXBGDVN text, ZERO ungrounded
History/Geography/GDCD prompts). Designed for `offline_teacher3_h100.py` (`openai/gpt-oss-120b`)
and 3-Teacher Council Majority Vote 2/3.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


def generate_wave2_prompts(n_target: int = 500, seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []
    seen_prompts: set[str] = set()

    def add(prefix: str, subject: str, prompt: str, gt: str, mode: str = "think") -> None:
        if prompt in seen_prompts or len(items) >= n_target:
            return
        seen_prompts.add(prompt)
        idx = len(items) + 1
        items.append(
            {
                "id": f"w2-{prefix}-{idx:04d}",
                "subject": subject,
                "mode": mode,
                "require_json_rubric": True,
                "ground_truth": gt,
                "prompt": prompt,
            }
        )

    # 1. Toán — Phương trình bậc 2 có điều kiện nghiệm (50 câu)
    for _ in range(90):
        r1 = rng.randint(-6, 5)
        r2 = rng.randint(r1 + 2, r1 + 9)
        b = -(r1 + r2)
        c = r1 * r2
        b_str = f"+ {b}x" if b > 0 else (f"- {abs(b)}x" if b < 0 else "")
        c_str = f"+ {c}" if c > 0 else (f"- {abs(c)}" if c < 0 else "")
        prompt = f"Tìm nghiệm x > {r1} của phương trình bậc hai x^2 {b_str} {c_str} = 0."
        add("toan", "toan", prompt.replace("  ", " "), str(r2), mode="think" if rng.random() < 0.8 else "direct")
        if len(items) >= 50:
            break

    # 2. Toán — Tích phân đa thức xác định (50 câu)
    while len(items) < 100:
        a = rng.randint(1, 5)
        b = rng.randint(1, 6)
        c = rng.randint(1, 8)
        hi = rng.randint(1, 4)
        val = a * (hi**3) + b * (hi**2) + c * hi
        prompt = f"Tính tích phân xác định I = ∫_0^{hi} ({3*a}x^2 + {2*b}x + {c}) dx."
        add("toan", "toan", prompt, str(val), mode="think" if rng.random() < 0.8 else "direct")

    # 3. Toán — Cấp số cộng & Cấp số nhân (40 câu)
    while len(items) < 140:
        u1 = rng.randint(2, 15)
        d = rng.randint(2, 9)
        n = rng.randint(6, 20)
        un = u1 + (n - 1) * d
        prompt = f"Cho cấp số cộng (u_n) có u_1 = {u1} và công sai d = {d}. Tính số hạng u_{n}."
        add("toan", "toan", prompt, str(un), mode="think" if rng.random() < 0.75 else "direct")

    # 4. Toán — Đạo hàm tại điểm (40 câu)
    while len(items) < 180:
        a = rng.randint(1, 4)
        b = rng.randint(-5, 6)
        c = rng.randint(-7, 7)
        x0 = rng.randint(-2, 4)
        deriv = 3 * a * (x0**2) + 2 * b * x0 + c
        b_s = f"+ {b}x^2" if b >= 0 else f"- {abs(b)}x^2"
        c_s = f"+ {c}x" if c >= 0 else f"- {abs(c)}x"
        prompt = f"Tính giá trị đạo hàm f'({x0}) của hàm số f(x) = {a}x^3 {b_s} {c_s} + 5."
        add("toan", "toan", prompt, str(deriv), mode="think" if rng.random() < 0.8 else "direct")

    # 5. Toán — Không gian Oxyz: khoảng cách điểm tới mặt phẳng (40 câu)
    triples = [
        (1, 2, 2, 3), (2, 3, 6, 7), (3, 4, 0, 5), (2, 1, 2, 3), (4, 4, 7, 9),
        (1, 4, 8, 9), (2, 6, 3, 7), (6, 2, 3, 7), (0, 3, 4, 5), (4, 0, 3, 5),
    ]
    for _ in range(500):
        if len(items) >= 220:
            break
        a, b, c, norm = rng.choice(triples)
        k = rng.randint(1, 15)
        d = norm * k
        prompt = f"Trong không gian Oxyz, tính khoảng cách từ gốc tọa độ O(0,0,0) đến mặt phẳng (P): {a}x + {b}y + {c}z - {d} = 0."
        add("toan", "toan", prompt, str(k), mode="think")

    # 6. Toán — Thể tích khối chóp & Xác suất độc lập (40 câu)
    for _ in range(500):
        if len(items) >= 260:
            break
        if len(items) % 2 == 0:
            side = rng.randint(2, 18)
            h = rng.choice([3, 6, 9, 12, 15, 18])
            vol = (side * side * h) // 3
            prompt = f"Cho hình chóp S.ABCD có đáy là hình vuông cạnh a = {side}, SA vuông góc với mặt đáy và SA = {h}. Tính thể tích khối chóp S.ABCD."
            add("toan", "toan", prompt, str(vol), mode="think")
        else:
            pa = rng.randint(10, 85) / 100.0
            pb = rng.randint(10, 85) / 100.0
            union = round(pa + pb - pa * pb, 4)
            prompt = f"Cho hai biến cố độc lập A và B với P(A) = {pa:g} và P(B) = {pb:g}. Tính xác suất P(A ∪ B)."
            add("toan", "toan", prompt, f"{union:g}", mode="think")

    # 7. Vật lý THPT — Con lắc lò xo, Nhiệt học, Sóng cơ, Khí lí tưởng, Phóng xạ, Mạch điện (80 câu)
    for _ in range(1000):
        if len(items) >= 340:
            break
        kind = len(items) % 4
        if kind == 0:
            q_j = rng.randint(8, 60) * 100
            a_j = rng.randint(1, 7) * 100
            du = q_j - a_j
            prompt = f"Truyền nhiệt lượng Q = {q_j} J cho một khối khí trong xilanh, khí giãn nở thực hiện công {a_j} J đẩy pít-tông. Tính độ biến thiên nội năng ΔU của khối khí theo Jun (J)."
            add("ly", "vat_ly", prompt, str(du), mode="think" if rng.random() < 0.8 else "direct")
        elif kind == 1:
            f_hz = rng.choice([10, 20, 25, 40, 50, 80, 100])
            lam_cm = rng.randint(4, 50)
            v_ms = round(f_hz * lam_cm / 100.0, 4)
            prompt = f"Một sóng cơ có tần số f = {f_hz} Hz truyền trong môi trường với tốc độ v = {v_ms:g} m/s. Tính bước sóng λ theo đơn vị cm."
            add("ly", "vat_ly", prompt, str(lam_cm), mode="think")
        elif kind == 2:
            p1 = rng.randint(1, 15)
            v1 = rng.choice([4, 6, 8, 10, 12, 16, 18, 20])
            v2 = rng.choice([2, 3, 4, 5])
            if (p1 * v1) % v2 == 0:
                p2 = (p1 * v1) // v2
                prompt = f"Một lượng khí lí tưởng xác định có p1 = {p1} atm, V1 = {v1} lít được biến đổi đẳng nhiệt sang trạng thái có thể tích V2 = {v2} lít. Tính áp suất p2 theo atm."
                add("ly", "vat_ly", prompt, str(p2), mode="think")
        else:
            r1 = rng.randint(2, 20)
            r2 = rng.randint(2, 20)
            i_amp = rng.randint(1, 8)
            u_v = i_amp * (r1 + r2)
            prompt = f"Mắc nối tiếp hai điện trở R1 = {r1} Ω và R2 = {r2} Ω vào nguồn hiệu điện thế không đổi U = {u_v} V. Tính cường độ dòng điện qua mạch (đơn vị A)."
            add("ly", "vat_ly", prompt, str(i_amp), mode="think" if rng.random() < 0.8 else "direct")

    # 8. Hóa học THPT — Pin điện hóa, Ester, Kim loại + Axit (60 câu)
    for _ in range(1000):
        if len(items) >= 400:
            break
        kind = len(items) % 3
        if kind == 0:
            n_tenth = rng.randint(1, 45)  # 0.05 to 2.25 mol
            m_ester = round(n_tenth * 4.4, 2)
            m_salt = round(n_tenth * 4.1, 2)
            prompt = f"Thủy phân hoàn toàn {m_ester:g} gam ethyl acetate (CH3COOC2H5, M = 88) bằng dung dịch NaOH dư. Tính khối lượng muối CH3COONa (M = 82) thu được theo gam."
            add("hoa", "hoa_hoc", prompt, f"{m_salt:g}", mode="think")
        elif kind == 1:
            e_anode = rng.choice([-2.37, -1.66, -1.18, -0.76, -0.44, -0.25, -0.14, -0.13])
            e_cathode = rng.choice([0.00, 0.34, 0.52, 0.77, 0.80, 0.85, 1.50])
            e_pin = round(e_cathode - e_anode, 2)
            prompt = f"Cho cặp oxi hóa - khử có thế điện cực chuẩn E°_anode = {e_anode} V và E°_cathode = {e_cathode} V. Tính sức điện động chuẩn E°_pin của pin điện hóa tạo bởi hai cặp này (đơn vị V)."
            add("hoa", "hoa_hoc", prompt, f"{e_pin:g}", mode="think")
        else:
            n_fe = rng.randint(1, 40)
            m_fe = round(n_fe * 1.4, 2)
            mol_h2 = round(n_fe * 0.025, 4)
            prompt = f"Cho {m_fe:g} gam sắt (Fe, M = 56) tác dụng hoàn toàn với dung dịch HCl loãng dư. Tính số mol khí H2 thu được."
            add("hoa", "hoa_hoc", prompt, f"{mol_h2:g}", mode="think")

    # 9. Sinh học THPT — DNA, Nguyên phân (40 câu)
    for _ in range(1000):
        if len(items) >= 440:
            break
        kind = len(items) % 2
        if kind == 0:
            total_nu = rng.choice([1200, 1500, 1800, 2100, 2400, 2700, 3000, 3600, 4200, 4800])
            pct_a = rng.choice([10, 12, 15, 18, 20, 22, 25, 28, 30, 35, 40])
            pct_g = 50 - pct_a
            num_g = (total_nu * pct_g) // 100
            prompt = f"Một phân tử DNA mạch kép có tổng số {total_nu} nucleotide, trong đó loại A chiếm {pct_a}%. Tính số nucleotide loại G của phân tử DNA này."
            add("sinh", "sinh_hoc", prompt, str(num_g), mode="think")
        else:
            k_div = rng.randint(2, 8)
            n_cells = rng.randint(1, 12)
            total_cells = n_cells * (2**k_div)
            prompt = f"Có {n_cells} tế bào sinh dưỡng thực hiện nguyên phân liên tiếp {k_div} lần. Tính tổng số tế bào con tạo thành."
            add("sinh", "sinh_hoc", prompt, str(total_cells), mode="direct" if rng.random() < 0.35 else "think")

    # 10. Tin học & Socratic Error Diagnosis (60 câu)
    for _ in range(1000):
        if len(items) >= n_target:
            break
        kind = len(items) % 3
        if kind == 0:
            val = rng.randint(17, 511)
            bstr = bin(val)[2:]
            prompt = f"Chuyển đổi số nhị phân {bstr}_2 sang hệ thập phân."
            add("tin", "tin_hoc", prompt, str(val), mode="direct" if rng.random() < 0.4 else "think")
        elif kind == 1:
            k = rng.randint(2, 35)
            prompt = (
                f"Một học sinh tính đạo hàm của y = sin({k}x) và viết y' = cos({k}x). "
                f"Hãy chỉ ra lỗi sai tư duy của học sinh (quên đạo hàm hàm hợp) và tính giá trị đúng của y'(0) (final_answer chỉ ghi số)."
            )
            add("soc", "socratic", prompt, str(k), mode="think")
        else:
            a = rng.randint(2, 12)
            m = rng.randint(1, 12)
            rhs = a * m
            gt_int = -m - 1
            prompt = (
                f"Một học sinh chia hai vế bất phương trình -{a}x > {rhs} cho -{a} và kết luận x > -{m}. "
                f"Hãy chỉ ra lỗi sai về đổi chiều bất đẳng thức và tìm nghiệm nguyên lớn nhất thỏa mãn bất phương trình đúng (final_answer chỉ ghi số nguyên đó)."
            )
            add("soc", "socratic", prompt, str(gt_int), mode="think")

    return items


def main() -> None:
    out_path = Path("/Users/starrybooapp/Desktop/ASFVME/VME-1.0/data/prompts_wave2_500.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_wave2_prompts(500)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} unique Wave-2 prompts to {out_path}")


if __name__ == "__main__":
    main()
