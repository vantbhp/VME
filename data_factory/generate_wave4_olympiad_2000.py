"""Generate 2,000 unique OLYMPIAD / HSG / THPT-2025 / SOCRATIC / MULTIDISCIPLINARY prompts (`Wave 4`).

Saturates H100 NVL (`openai/gpt-oss-120b`, `--batch-size 512`, `--gpu-memory-utilization 0.92`, >300GB RAM)
to build a rich multi-thousand-sample corpus for Stage 1 SFT, Stage 2 DPO, and Stage 3 GRPO!
100% original parametric academic problems (ZERO copyrighted NXBGDVN text, ZERO ungrounded social science).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


def generate_wave4_olympiad(n_target: int = 2000, seed: int = 202604) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []
    seen: set[str] = set()

    def add(cat: str, subject: str, prompt: str, gt: str, mode: str = "think") -> None:
        if prompt in seen or len(items) >= n_target:
            return
        seen.add(prompt)
        idx = len(items) + 1
        items.append(
            {
                "id": f"w4-oly-{cat}-{idx:04d}",
                "subject": subject,
                "difficulty": "level3_olympiad",
                "mode": mode,
                "require_json_rubric": True,
                "ground_truth": gt,
                "prompt": prompt,
            }
        )

    # 1. Toán HSG — Hệ phương trình & Bất đẳng thức AM-GM / Cauchy (250 câu)
    for _ in range(3000):
        if len(items) >= 250:
            break
        a = rng.randint(1, 25)
        b = rng.randint(1, 25)
        # Min of f(x) = a*x + b/x for x > 0 is 2*sqrt(a*b); pick a*b perfect square!
        k = rng.randint(2, 35)
        # Factor k^2 into a * b: let a = rng.randint(1, 12), b = (k^2)/a when divisible
        divs = [d for d in range(1, min(k * k, 40) + 1) if (k * k) % d == 0]
        a = rng.choice(divs)
        b = (k * k) // a
        c_const = rng.randint(-10, 20)
        min_val = 2 * k + c_const
        c_s = f"+ {c_const}" if c_const >= 0 else f"- {abs(c_const)}"
        prompt = (
            f"Bất đẳng thức Cauchy (AM-GM) nâng cao: Cho số thực dương x > 0. "
            f"Tìm giá trị nhỏ nhất của biểu thức P = {a}x + {b}/x {c_s}."
        )
        add("amgm", "toan", prompt, str(min_val))

    # 2. Toán HSG — Cấp số nhân & Lãi kép tài chính (GDPT 2018 Toán ứng dụng, 250 câu)
    for _ in range(3000):
        if len(items) >= 500:
            break
        p0 = rng.randint(10, 200) * 10  # triệu đồng
        r_pct = rng.choice([4, 5, 6, 7, 8, 9, 10, 12])
        years = rng.randint(2, 6)
        final_amt = round(p0 * ((1.0 + r_pct / 100.0) ** years), 2)
        prompt = (
            f"Toán ứng dụng tài chính (GDPT 2018): Một người gửi tiết kiệm {p0} triệu đồng theo thể thức lãi kép "
            f"với lãi suất {r_pct}%/năm (nhập gốc hàng năm). Sau đúng {years} năm, tổng số tiền cả gốc và lãi thu được là bao nhiêu triệu đồng (làm tròn đến 2 chữ số thập phân)?"
        )
        add("fin", "toan", prompt, f"{final_amt:.2f}")

    # 3. Toán VDC — Tích phân đổi biến & Ứng dụng thể tích khối tròn xoay (250 câu)
    for _ in range(3000):
        if len(items) >= 750:
            break
        if len(items) % 2 == 0:
            # Integral_0^b 2x / (x^2 + k) dx = ln((b^2+k)/k) -> pick b^2 + k = k * e^m? No, pick integral of sqrt:
            # Integral_0^h 3*a*x^2 * sqrt(a*x^3 + c) dx -> clean rational!
            # Better: Integral_a^b (m*x + n)^2 dx = ((m*b+n)^3 - (m*a+n)^3) / (3*m)
            m = rng.choice([1, 2, 3])
            n = rng.randint(-3, 5)
            lo = rng.randint(0, 3)
            hi = lo + rng.randint(1, 4)
            u_hi = m * hi + n
            u_lo = m * lo + n
            if (u_hi**3 - u_lo**3) % (3 * m) != 0:
                continue
            val = (u_hi**3 - u_lo**3) // (3 * m)
            n_s = f"+ {n}" if n >= 0 else f"- {abs(n)}"
            prompt = f"Tính tích phân xác định I = ∫_{lo}^{hi} ({m}x {n_s})^2 dx."
            add("int2", "toan", prompt, str(val))
        else:
            # Volume of revolution around Ox of y = sqrt(a*x + b) from x=0 to x=h: V = pi * (a*h^2/2 + b*h), ask V/pi
            a = rng.randint(1, 10) * 2
            b = rng.randint(1, 15)
            h = rng.randint(1, 8)
            v_over_pi = (a * h * h) // 2 + b * h
            prompt = (
                f"Thể tích khối tròn xoay (GDPT 2018): Cho hình phẳng giới hạn bởi đường cong y = sqrt({a}x + {b}), "
                f"trục hoành và hai đường thẳng x = 0, x = {h} quay quanh trục Ox tạo thành khối tròn xoay có thể tích V = k*π. Tìm k."
            )
            add("vol", "toan", prompt, str(v_over_pi))

    # 4. Toán Oxyz — Góc & Tích có hướng / Diện tích tam giác trong không gian (250 câu)
    for _ in range(3000):
        if len(items) >= 1000:
            break
        # Triangle O(0,0,0), A(a,0,0), B(0,b,0) or general cross product with clean integer norm
        ax, ay, az = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
        bx, by, bz = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
        cx = ay * bz - az * by
        cy = az * bx - ax * bz
        cz = ax * by - ay * bx
        norm2 = cx * cx + cy * cy + cz * cz
        if norm2 == 0:
            continue
        r = math.isqrt(norm2)
        if r * r != norm2:
            continue
        area = r / 2.0
        prompt = (
            f"Hình học không gian Oxyz nâng cao: Cho ba điểm O(0, 0, 0), A({ax}, {ay}, {az}) và B({bx}, {by}, {bz}). "
            f"Tính diện tích tam giác OAB (ghi số nguyên hoặc số thập phân chính xác)."
        )
        add("oxyz_area", "toan", prompt, f"{area:g}")

    # 5. Vật lý nâng cao — Phóng xạ hạt nhân, Con lắc đơn, Quang điện, Sóng dừng (300 câu)
    for _ in range(4000):
        if len(items) >= 1300:
            break
        kind = len(items) % 3
        if kind == 0:
            # Decay: N = N0 * 2^(-t/T) -> ask decayed mass Δm = m0 - m_rem
            t_half = rng.choice([2, 4, 5, 8, 10, 12, 15, 20])
            k_half = rng.randint(1, 5)
            t_elapsed = t_half * k_half
            m0 = rng.randint(1, 25) * (2**k_half)
            m_decayed = m0 - (m0 // (2**k_half))
            prompt = (
                f"Vật lý hạt nhân nâng cao (GDPT 2018): Một mẫu chất phóng xạ có chu kì bán rã T = {t_half} ngày và khối lượng ban đầu m0 = {m0} gam. "
                f"Tính khối lượng chất phóng xạ ĐÃ BỊ PHÂN RÃ sau thời gian t = {t_elapsed} ngày (đơn vị gam)."
            )
            add("ly_nuc", "vat_ly", prompt, str(m_decayed))
        elif kind == 1:
            # Standing wave on string with 2 fixed ends: L = k * lambda / 2 => k antinodes, k+1 nodes
            k_loops = rng.randint(2, 15)
            v_ms = rng.choice([12, 16, 20, 24, 30, 36, 40, 48, 60])
            f_hz = rng.choice([10, 15, 20, 25, 30, 40, 50])
            L_cm = round((k_loops * v_ms / (2.0 * f_hz)) * 100.0, 2)
            prompt = (
                f"Sóng dừng nâng cao: Một sợi dây đàn hồi căng ngang có hai đầu cố định, tốc độ truyền sóng trên dây là v = {v_ms} m/s. "
                f"Khi rung với tần số f = {f_hz} Hz, trên dây xuất hiện sóng dừng với đúng {k_loops} bụng sóng. Tính chiều dài sợi dây L theo đơn vị cm."
            )
            add("ly_wave", "vat_ly", prompt, f"{L_cm:g}")
        else:
            # Ideal gas combined law: p1*V1/T1 = p2*V2/T2 (T in Kelvin)
            p1 = rng.randint(1, 8)
            v1 = rng.choice([2, 4, 6, 8, 10, 12])
            t1_c = rng.choice([27, 77, 127])  # 300K, 350K, 400K
            T1 = t1_c + 273
            t2_c = rng.choice([27, 127, 227, 327])  # 300K, 400K, 500K, 600K
            T2 = t2_c + 273
            v2 = rng.choice([2, 3, 4, 6])
            num = p1 * v1 * T2
            den = T1 * v2
            if num % den != 0:
                continue
            p2 = num // den
            prompt = (
                f"Khí lí tưởng nâng cao (GDPT 2018): Một lượng khí lí tưởng có trạng thái đầu p1 = {p1} atm, V1 = {v1} lít, t1 = {t1_c}°C "
                f"(lấy T(K) = t(°C) + 273). Biến đổi sang trạng thái có thể tích V2 = {v2} lít và nhiệt độ t2 = {t2_c}°C. Tính áp suất p2 (atm)."
            )
            add("ly_gas", "vat_ly", prompt, str(p2))

    # 6. Hóa học nâng cao — Cân bằng Kc, Đốt cháy Alkane/Alcohol, Điện phân (300 câu)
    for _ in range(4000):
        if len(items) >= 1600:
            break
        kind = len(items) % 3
        if kind == 0:
            # Complete combustion of CnH2n+2: n_CO2 = n*mol, n_H2O = (n+1)*mol => n = n_CO2 / (n_H2O - n_CO2)
            n_c = rng.randint(1, 10)
            mol_tenth = rng.randint(1, 30)  # 0.1 to 3.0 mol
            mol = mol_tenth / 10.0
            n_co2 = round(n_c * mol, 3)
            n_h2o = round((n_c + 1) * mol, 3)
            prompt = (
                f"Hóa học hữu cơ nâng cao: Đốt cháy hoàn toàn một alkane X (CnH2n+2) thu được {n_co2:g} mol CO2 và {n_h2o:g} mol H2O. "
                f"Xác định số nguyên tử carbon n trong phân tử alkane X."
            )
            add("hoa_alk", "hoa_hoc", prompt, str(n_c))
        elif kind == 1:
            # Faraday electrolysis of CuSO4: m_Cu = (A * I * t) / (n * F) with A=64, n=2, F=96500
            # Pick I * t = k * 9650 => m_Cu = 32 * k / 10 = 3.2 * k
            I_amp = rng.choice([2, 4, 5, 10])
            k_mult = rng.randint(1, 25)
            t_sec = (k_mult * 9650) // I_amp
            if (I_amp * t_sec) != k_mult * 9650:
                continue
            m_cu = round(3.2 * k_mult, 2)
            prompt = (
                f"Điện phân dung dịch nâng cao (GDPT 2018): Điện phân dung dịch CuSO4 dư với điện cực trơ bằng dòng điện cường độ I = {I_amp} A "
                f"trong thời gian t = {t_sec} giây (cho F = 96500 C/mol, M_Cu = 64). Tính khối lượng kim loại Cu bám ở cathode (gam)."
            )
            add("hoa_elec", "hoa_hoc", prompt, f"{m_cu:g}")
        else:
            # Dilution pH of strong acid HCl: V1 mL pH1 diluted to V2 mL
            ph1 = rng.choice([1, 2, 3])
            factor = rng.choice([10, 100])
            v1 = rng.randint(10, 250)
            v2 = v1 * factor
            ph2 = ph1 + (1 if factor == 10 else 2)
            prompt = (
                f"Cân bằng dung dịch nước (GDPT 2018): Pha loãng {v1} mL dung dịch HCl có pH = {ph1} bằng nước cất để thu được "
                f"đúng {v2} mL dung dịch mới ở 25°C. Tính pH của dung dịch sau khi pha loãng."
            )
            add("hoa_ph", "hoa_hoc", prompt, str(ph2), mode="direct" if rng.random() < 0.25 else "think")

    # 7. Tin học thuật toán, Sinh học phân tử & Socratic DPO-grade (400 câu)
    for _ in range(5000):
        if len(items) >= n_target:
            break
        kind = len(items) % 4
        if kind == 0:
            # mRNA codon -> amino acid count: total DNA nu -> L/2 mRNA nu -> (mRNA/3) - 1 aa (excluding stop)
            k_codons = rng.randint(50, 450)
            dna_nu = k_codons * 6  # 2 strands * 3 nu/codon
            aa_count = k_codons - 1  # excluding stop codon (counting Met)
            prompt = (
                f"Sinh học phân tử nâng cao: Một gen cấu trúc ở sinh vật nhân sơ có tổng số {dna_nu} nucleotide trên cả hai mạch. "
                f"Tính số amino acid trong chuỗi polypeptide vừa tổng hợp xong (tính cả amino acid mở đầu, trừ mã kết thúc)."
            )
            add("sinh_mrna", "sinh_hoc", prompt, str(aa_count))
        elif kind == 1:
            # Hexadecimal to decimal conversion
            val = rng.randint(32, 4095)
            hstr = hex(val)[2:].upper()
            prompt = f"Tin học nâng cao: Chuyển đổi số hệ thập lục phân (Hex) {hstr}_16 sang hệ thập phân."
            add("tin_hex", "tin_hoc", prompt, str(val), mode="direct" if rng.random() < 0.3 else "think")
        elif kind == 2:
            # Modular arithmetic / Number theory HSG: remainder of a^k mod m
            base = rng.randint(2, 19)
            exp = rng.randint(10, 99)
            mod = rng.choice([7, 9, 11, 13, 17])
            rem = pow(base, exp, mod)
            prompt = f"Số học HSG: Tìm số dư khi chia {base}^{exp} cho {mod}."
            add("num_mod", "toan", prompt, str(rem))
        else:
            # Socratic multi-step error: student uses (a+b)^2 = a^2 + b^2
            u = rng.randint(2, 20)
            v = rng.randint(2, 20)
            wrong = u * u + v * v
            correct = (u + v) ** 2
            diff = correct - wrong
            prompt = (
                f"Chẩn đoán lỗi tư duy (Socratic): Khi tính giá trị biểu thức ({u} + {v})^2, một học sinh khai triển sai thành "
                f"{u}^2 + {v}^2 = {wrong}. Hãy giải thích nhẹ nhàng lỗi quên hạng tử tích 2ab theo hằng đẳng thức đáng nhớ "
                f"và tính độ chênh lệch (giá trị đúng trừ giá trị sai) để học sinh tự nhận ra phần bị thiếu (final_answer chỉ ghi số chênh lệch)."
            )
            add("soc_alg", "socratic", prompt, str(diff))

    return items


def main() -> None:
    out_path = Path("/Users/starrybooapp/Desktop/ASFVME/VME-1.0/data/prompts_wave4_2000_olympiad.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_wave4_olympiad(2000)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} unique OLYMPIAD Wave-4 prompts to {out_path}")


if __name__ == "__main__":
    main()
