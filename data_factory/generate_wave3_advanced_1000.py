"""Generate 1,000 unique ADVANCED (Vận dụng cao / HSG / THPT 2025) STEM & Socratic prompts (`Wave 3`).

Designed for Stage 3 RFT/GRPO & Stage 1/2 high-difficulty curriculum using H100 NVL (`openai/gpt-oss-120b`,
100% offline local batch, `--batch-size 256` to saturate H100 Tensor Cores + >300GB RAM).
100% original parametric academic problems (ZERO copyrighted NXBGDVN text, ZERO ungrounded social science).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


def generate_wave3_advanced(n_target: int = 1000, seed: int = 202603) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []
    seen: set[str] = set()

    def add(cat: str, subject: str, prompt: str, gt: str, difficulty: str = "level3_vdc") -> None:
        if prompt in seen or len(items) >= n_target:
            return
        seen.add(prompt)
        idx = len(items) + 1
        items.append(
            {
                "id": f"w3-adv-{cat}-{idx:04d}",
                "subject": subject,
                "difficulty": difficulty,
                "mode": "think",
                "require_json_rubric": True,
                "ground_truth": gt,
                "prompt": prompt,
            }
        )

    # 1. Toán VDC — Xác suất có điều kiện & Công thức Bayes (GDPT 2018 mới, 120 câu)
    for _ in range(1500):
        if len(items) >= 120:
            break
        p_a = rng.randint(20, 75) / 100.0  # P(A)
        p_b_given_a = rng.randint(50, 95) / 100.0
        p_b_given_na = rng.randint(5, 45) / 100.0
        p_b = p_a * p_b_given_a + (1.0 - p_a) * p_b_given_na
        p_a_given_b = round((p_a * p_b_given_a) / p_b, 4)
        prompt = (
            f"Bài toán xác suất có điều kiện (Bayes, GDPT 2018): Một nhà máy có hai dây chuyền I và II. "
            f"Dây chuyền I sản xuất {int(round(p_a*100))}% tổng sản lượng với tỉ lệ đạt chuẩn {int(round(p_b_given_a*100))}%; "
            f"dây chuyền II sản xuất phần còn lại với tỉ lệ đạt chuẩn {int(round(p_b_given_na*100))}%. "
            f"Chọn ngẫu nhiên 1 sản phẩm thấy đạt chuẩn. Tính xác suất sản phẩm đó thuộc dây chuyền I (làm tròn đến 4 chữ số thập phân)."
        )
        add("bayes", "toan", prompt, f"{p_a_given_b:.4f}")

    # 2. Toán VDC — Dạng THPT 2025 Đúng/Sai 4 mệnh đề về cực trị & đơn điệu hàm bậc 3 (120 câu)
    for _ in range(1500):
        if len(items) >= 240:
            break
        a = rng.choice([1, 2, -1, -2])
        r1 = rng.randint(-4, 2)
        r2 = rng.randint(r1 + 2, r1 + 6)
        # f'(x) = 3a(x - r1)(x - r2) = 3a x^2 - 3a(r1+r2)x + 3a r1 r2
        # f(x) = a x^3 - (3a(r1+r2)/2) x^2 + 3a r1 r2 x + d  -> pick r1+r2 even so integer coeffs!
        if (r1 + r2) % 2 != 0:
            continue
        b = -(3 * a * (r1 + r2)) // 2
        c = 3 * a * r1 * r2
        d = rng.randint(-5, 5)
        f_val = lambda x: a * (x**3) + b * (x**2) + c * x + d
        # Statement a: f'(r1) = 0 -> always Đ
        # Statement b: If a > 0, decreasing on (r1, r2); claim "đồng biến trên (r1, r2)" -> S if a>0 else Đ
        st_b = "S" if a > 0 else "Đ"
        # Statement c: local max at r1 if a>0 else local min at r1; claim "x = r1 là điểm cực đại"
        st_c = "Đ" if a > 0 else "S"
        # Statement d: f(r2) == f_val(r2) + offset (randomly 0 or +2)
        wrong_d = rng.choice([0, 2])
        claimed_val = f_val(r2) + wrong_d
        st_d = "Đ" if wrong_d == 0 else "S"
        gt = f"Đ-{st_b}-{st_c}-{st_d}"
        b_s = f"+ {b}x^2" if b >= 0 else f"- {abs(b)}x^2"
        c_s = f"+ {c}x" if c >= 0 else f"- {abs(c)}x"
        d_s = f"+ {d}" if d >= 0 else f"- {abs(d)}"
        prompt = (
            f"Dạng THPT 2025 Đúng/Sai: Cho hàm số f(x) = {a}x^3 {b_s} {c_s} {d_s}. "
            f"Đánh giá 4 mệnh đề sau (final_answer ghi đúng 4 chữ cái dạng Đ-S-Đ-S): "
            f"a) f'({r1}) = 0; "
            f"b) Hàm số đồng biến trên khoảng ({r1}, {r2}); "
            f"c) Điểm x = {r1} là điểm cực đại của hàm số; "
            f"d) Giá trị của hàm số tại x = {r2} bằng {claimed_val}."
        )
        add("thpt_ds", "toan", prompt, gt)

    # 3. Toán VDC — Tối ưu hóa thực tế / HSG cực trị hình học & đại số (100 câu)
    for _ in range(1500):
        if len(items) >= 340:
            break
        perim = rng.randint(12, 120) * 2  # perimeter 2P
        # Max area of rectangle with perimeter P = 2(x+y) is (P/4)^2; with 3-sided fence against wall: x + 2y = L -> max area = L^2 / 8
        kind = len(items) % 2
        if kind == 0:
            L = rng.randint(8, 120) * 4
            max_area = (L * L) // 8
            prompt = (
                f"Bài toán tối ưu thực tế (Vận dụng cao): Một nông trại dùng {L} mét lưới thép rào ba mặt của một khu đất "
                f"hình chữ nhật sát bờ tường thẳng có sẵn (mặt sát tường không cần rào). Tính diện tích lớn nhất có thể của khu đất (m^2)."
            )
            add("opt", "toan", prompt, str(max_area))
        else:
            # Box without lid from square sheet of side 6k: cut corner x -> V = x(6k - 2x)^2, max at x = k -> V = k*(4k)^2 = 16 k^3
            k = rng.randint(2, 55)
            side = 6 * k
            max_v = 16 * (k**3)
            prompt = (
                f"Bài toán tối ưu thực tế (Vận dụng cao): Từ một tấm tôn hình vuông cạnh {side} cm, người ta cắt ở bốn góc "
                f"bốn hình vuông bằng nhau cạnh x rồi gấp lên thành chiếc hộp không nắp. Tính thể tích lớn nhất của chiếc hộp (cm^3)."
            )
            add("opt", "toan", prompt, str(max_v))

    # 4. Toán VDC — Không gian Oxyz: Mặt cầu tiếp xúc mặt phẳng & Bán kính đường tròn giao tuyến (110 câu)
    triples = [
        (1, 2, 2, 3), (2, 3, 6, 7), (3, 4, 0, 5), (2, 1, 2, 3), (4, 4, 7, 9),
        (1, 4, 8, 9), (2, 6, 3, 7), (6, 2, 3, 7), (0, 3, 4, 5), (4, 0, 3, 5),
    ]
    pyth = [(3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17), (9, 12, 15)]
    for _ in range(1500):
        if len(items) >= 450:
            break
        a, b, c, norm = rng.choice(triples)
        dist_h, r_circle, R_sphere = rng.choice(pyth)
        ix, iy, iz = rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(-3, 3)
        # |a*ix + b*iy + c*iz + D| / norm = dist_h => D = norm*dist_h - (a*ix + b*iy + c*iz)
        D = norm * dist_h - (a * ix + b * iy + c * iz)
        D_s = f"+ {D}" if D >= 0 else f"- {abs(D)}"
        prompt = (
            f"Hình học không gian Oxyz nâng cao: Cho mặt cầu (S) tâm I({ix}, {iy}, {iz}), bán kính R = {R_sphere} "
            f"và mặt phẳng (P): {a}x + {b}y + {c}z {D_s} = 0. Mặt phẳng (P) cắt mặt cầu (S) theo một đường tròn giao tuyến (C). "
            f"Tính bán kính r của đường tròn (C)."
        )
        add("oxyz", "toan", prompt, str(r_circle))

    # 5. Toán VDC — Phương trình logarit & tích phân từng phần (100 câu)
    for _ in range(1500):
        if len(items) >= 550:
            break
        if len(items) % 2 == 0:
            # log_2(x - a) + log_2(x - b) = k with clean integer root x0 > max(a,b)
            p = rng.randint(1, 6)
            q = rng.randint(p + 1, p + 5)
            # (x - a)(x - b) = 2^(p+q) -> let x0 - a = 2^p, x0 - b = 2^q
            x0 = rng.randint(max(2**p, 2**q) + 1, max(2**p, 2**q) + 20)
            a_val = x0 - (2**p)
            b_val = x0 - (2**q)
            k_rhs = p + q
            prompt = (
                f"Giải phương trình logarit nâng cao: log_2(x - {a_val}) + log_2(x - {b_val}) = {k_rhs}. "
                f"Tìm nghiệm thực duy nhất x thỏa mãn điều kiện xác định."
            )
            add("log", "toan", prompt, str(x0))
        else:
            # Integral_0^1 (m*x + n)*e^x dx = (m*1 + n - m)e - (0 + n - m) = n*e + (m - n) -> pick m = n so result is n*e!
            # Better: Integral_0^pi x*sin(k*x) dx for odd k = pi/k, even k = -pi/k; or polynomial area between y=x^2 and y=k*x: k^3/6
            k = rng.choice([6, 12, 18, 24, 30, 36])
            # Wait only 6 values -> use y = a*x^2 and y = b*x -> area = b^3 / (6 a^2); pick b = 6*a*t -> area = 36*a*t^3
            a_c = rng.randint(1, 10)
            t = rng.randint(1, 6)
            b_c = 6 * a_c * t
            area = 36 * a_c * (t**3)
            prompt = (
                f"Tính diện tích hình phẳng giới hạn bởi parabol y = {a_c}x^2 và đường thẳng y = {b_c}x."
            )
            add("int", "toan", prompt, str(area))

    # 6. Vật lý VDC — Tổng hợp dao động, Nhiệt lượng pha chuyển thể, Điện xoay chiều RLC, Phóng xạ hạt nhân (150 câu)
    for _ in range(2000):
        if len(items) >= 700:
            break
        kind = len(items) % 3
        if kind == 0:
            # Perpendicular harmonic oscillations A1, A2 -> A = sqrt(A1^2 + A2^2) using Pythagorean triples
            a1, a2, a_res = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13), (9, 12, 15), (8, 15, 17), (12, 16, 20)])
            mult = rng.randint(1, 12)
            A1, A2, Ares = a1 * mult, a2 * mult, a_res * mult
            prompt = (
                f"Vật lý nâng cao: Một chất điểm thực hiện đồng thời hai dao động điều hòa cùng phương, cùng tần số, "
                f"vuông pha nhau (Δφ = π/2) với biên độ lần lượt là A1 = {A1} cm và A2 = {A2} cm. Tính biên độ dao động tổng hợp A (cm)."
            )
            add("ly_vdc", "vat_ly", prompt, str(Ares))
        elif kind == 1:
            # Thermal physics GDPT 2018: heat m kg water from T1 to 100C + vaporize (c = 4200 J/kg.K, L = 2.3e6 J/kg)
            m_g = rng.randint(1, 30) * 100  # grams (0.1 to 3.0 kg)
            m_kg = m_g / 1000.0
            t1 = rng.choice([10, 20, 25, 30, 40, 50, 60])
            q_kj = round(m_kg * (4.2 * (100 - t1) + 2300.0), 3)
            prompt = (
                f"Nhiệt học GDPT 2018 nâng cao: Tính nhiệt lượng tổng cộng (đơn vị kJ) cần cung cấp để đun sôi và làm hóa hơi hoàn toàn "
                f"{m_g} gam nước từ nhiệt độ ban đầu {t1}°C ở áp suất 1 atm. Cho nhiệt dung riêng của nước c = 4.2 kJ/(kg·K) và nhiệt hóa hơi riêng L = 2300 kJ/kg."
            )
            add("ly_vdc", "vat_ly", prompt, f"{q_kj:g}")
        else:
            # RLC circuit impedance Z = sqrt(R^2 + (ZL - ZC)^2) -> I = U / Z
            r, dx, z = rng.choice([(30, 40, 50), (60, 80, 100), (50, 120, 130), (80, 150, 170)])
            zc = rng.randint(10, 90) * 5
            zl = zc + dx
            i_eff = rng.randint(1, 6)
            u_eff = i_eff * z
            prompt = (
                f"Điện xoay chiều nâng cao: Đặt điện áp xoay chiều có giá trị hiệu dụng U = {u_eff} V vào hai đầu đoạn mạch RLC nối tiếp "
                f"gồm R = {r} Ω, cảm kháng Z_L = {zl} Ω và dung kháng Z_C = {zc} Ω. Tính cường độ dòng điện hiệu dụng I (đơn vị A)."
            )
            add("ly_vdc", "vat_ly", prompt, str(i_eff))

    # 7. Hóa học VDC — Thủy phân hỗn hợp Ester, Cân bằng hóa học Kc, Chuẩn độ axit-bazơ (120 câu)
    for _ in range(1500):
        if len(items) >= 820:
            break
        kind = len(items) % 2
        if kind == 0:
            # Titration: V_a mL H2SO4 C_a M neutralized by V_b mL NaOH C_b M -> 2*C_a*V_a = C_b*V_b
            v_a = rng.choice([10, 15, 20, 25, 30, 40, 50])
            c_a = rng.randint(1, 15) / 20.0  # 0.05 to 0.75 M
            c_b = rng.choice([0.1, 0.2, 0.25, 0.5])
            v_b = round((2.0 * c_a * v_a) / c_b, 4)
            prompt = (
                f"Chuẩn độ axit-bazơ GDPT 2018: Cần dùng bao nhiêu mL dung dịch NaOH {c_b:g} M để trung hòa hoàn toàn "
                f"{v_a} mL dung dịch H2SO4 {c_a:g} M?"
            )
            add("hoa_vdc", "hoa_hoc", prompt, f"{v_b:g}")
        else:
            # Glucose fermentation with yield H%: m_glu (180*k) -> m_ethanol = 2*46*k*(H/100)
            k_tenth = rng.randint(2, 40)  # 0.2 to 4.0 mol glucose
            m_glu = round(k_tenth * 18.0, 2)
            eff = rng.choice([60, 70, 75, 80, 85, 90])
            m_eth = round((m_glu / 180.0) * 2.0 * 46.0 * (eff / 100.0), 4)
            prompt = (
                f"Hóa học hữu cơ nâng cao: Lên men {m_glu:g} gam glucose (C6H12O6, M = 180) thành ethanol (C2H5OH, M = 46) "
                f"với hiệu suất {eff}%. Tính khối lượng ethanol thu được (gam)."
            )
            add("hoa_vdc", "hoa_hoc", prompt, f"{m_eth:g}")

    # 8. Sinh học VDC & Tin học thuật toán (80 câu)
    for _ in range(1200):
        if len(items) >= 900:
            break
        if len(items) % 2 == 0:
            # Hardy-Weinberg: recessive phenotype aa = q^2 -> Aa = 2*q*(1-q)
            q_pct = rng.randint(5, 45)
            q = q_pct / 100.0
            aa_pct = round((q * q) * 100.0, 4)
            het_pct = round((2 * q * (1 - q)) * 100.0, 2)
            prompt = (
                f"Di truyền học quần thể nâng cao: Một quần thể đang ở trạng thái cân bằng Hardy-Weinberg có tỉ lệ kiểu hình "
                f"lặn (aa) là {aa_pct:g}%. Tính tỉ lệ kiểu gen dị hợp (Aa) trong quần thể theo phần trăm (chỉ ghi số, ví dụ 32)."
            )
            add("sinh_vdc", "sinh_hoc", prompt, f"{het_pct:g}")
        else:
            # Combinatorics / DP paths on m x n grid: C(m+n, m)
            m = rng.randint(2, 6)
            n = rng.randint(2, 7)
            ways = math.comb(m + n, m)
            prompt = (
                f"Tin học & Tổ hợp nâng cao: Một robot xuất phát tại ô (0, 0) trên lưới tọa độ và chỉ được đi sang phải (+1, 0) "
                f"hoặc lên trên (0, +1). Tính tổng số đường đi ngắn nhất khác nhau để robot đến được ô ({m}, {n})."
            )
            add("tin_vdc", "tin_hoc", prompt, str(ways))

    # 9. Socratic Chẩn đoán lỗi tư duy ẩn nâng cao (100 câu)
    for _ in range(1500):
        if len(items) >= n_target:
            break
        kind = len(items) % 2
        if kind == 0:
            # Hidden extraneous root in sqrt(x + k) = x - c
            # Pick positive root r > c so r + k = (r - c)^2 => k = (r-c)^2 - r
            c_shift = rng.randint(1, 8)
            r_good = rng.randint(c_shift + 2, c_shift + 12)
            k_val = (r_good - c_shift) ** 2 - r_good
            # Other root of x^2 - (2c+1)x + (c^2 - k) = 0 is (2c+1) - r_good
            r_bad = (2 * c_shift + 1) - r_good
            if r_bad >= c_shift:
                continue
            k_s = f"+ {k_val}" if k_val >= 0 else f"- {abs(k_val)}"
            prompt = (
                f"Chẩn đoán lỗi tư duy học sinh (Socratic): Giải phương trình sqrt(x {k_s}) = x - {c_shift}, một học sinh "
                f"bình phương hai vế ra hai nghiệm x = {r_good} và x = {r_bad} rồi kết luận cả hai đều là nghiệm. "
                f"Hãy chỉ rõ lỗi tư duy ẩn (quên điều kiện không âm vế phải x >= {c_shift}) và ghi nghiệm đúng duy nhất vào final_answer."
            )
            add("soc_vdc", "socratic", prompt, str(r_good))
        else:
            # Hidden log domain error: log_2(x^2) = 2*m => student only takes x = 2^m and forgets negative root -2^m, asking sum of |roots| or count/product
            m_exp = rng.randint(2, 9)
            pos_r = 2**m_exp
            neg_r = -pos_r
            prod = pos_r * neg_r
            prompt = (
                f"Chẩn đoán lỗi tư duy học sinh (Socratic): Giải phương trình log_2(x^2) = {2*m_exp}, một học sinh biến đổi "
                f"thành 2*log_2(x) = {2*m_exp} và chỉ tìm được 1 nghiệm x = {pos_r}. Hãy phân tích lỗi sai khi bỏ dấu giá trị tuyệt đối "
                f"(log_2(x^2) = 2*log_2|x| với x != 0) và tính tích tất cả các nghiệm thực đúng của phương trình."
            )
            add("soc_vdc", "socratic", prompt, str(prod))

    return items


def main() -> None:
    out_path = Path("/Users/starrybooapp/Desktop/ASFVME/VME-1.0/data/prompts_wave3_1000_advanced.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_wave3_advanced(1000)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} unique ADVANCED Wave-3 prompts to {out_path}")


if __name__ == "__main__":
    main()
