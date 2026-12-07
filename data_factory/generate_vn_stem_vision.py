"""100% Copyright-Clean Synthetic Vietnamese STEM Vision & Exam-Photo OCR Dataset Generator (VME-1.1).

Generates Apache-2.0 synthetic multimodal training & evaluation datasets across 6 STEM categories:
  1. spatial_color_grid       - Spatial reasoning over colored geometric grids (left/right/center/corners)
  2. function_graph           - Quadratic, cubic extrema, linear intersections, shaded areas (SymPy-verified)
  3. plane_geometry           - Right/isosceles/inscribed-circle/angle geometry diagrams (SymPy-verified)
  4. physics_motion_circuit   - Piecewise v(t)/x(t) kinematics graphs & series/parallel Ohm's law circuits
  5. vn_geography_chart       - Simulated 34-province (2025 NQ 202/2025/QH15) educational data charts
  6. exam_photo_ocr_solve     - Realistic tilted/lit photographed Vietnamese math exam sheets + OCR + solution

Zero copyrighted textbook images, zero PII, zero CJK leakage, zero trailing JSON rubric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent

CATEGORIES: tuple[str, ...] = (
    "spatial_color_grid",
    "function_graph",
    "plane_geometry",
    "physics_motion_circuit",
    "vn_geography_chart",
    "exam_photo_ocr_solve",
)

VN_FULL_CHARS = (
    "aáàảãạăắằẳẵặâấầẩẫậeéèẻẽẹêếềểễệiíìỉĩị"
    "oóòỏõọôốồổỗộơớờởỡợuúùủũụưứừửữựyýỳỷỹỵđ"
    "AÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬEÉÈẺẼẸÊẾỀỂỄỆIÍÌỈĨỊ"
    "OÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢUÚÙỦŨỤƯỨỪỬỮỰYÝỲỶỸỴĐ"
)
MATH_REQUIRED_CHARS = "√²³±×÷≤≥≠≈πΔ°∠⊥∥Ω→"

# 34 provincial-level units per Nghị quyết 202/2025/QH15 (28 provinces + 6 centrally governed cities)
VN_34_PROVINCES: tuple[str, ...] = (
    "Hà Nội",
    "TP. Hồ Chí Minh",
    "Hải Phòng",
    "Đà Nẵng",
    "Huế",
    "Cần Thơ",
    "Thanh Hóa",
    "Nghệ An",
    "Hà Tĩnh",
    "Quảng Ninh",
    "Quảng Trị",
    "Quảng Ngãi",
    "Gia Lai",
    "Đắk Lắk",
    "Khánh Hòa",
    "Lâm Đồng",
    "Đồng Nai",
    "Tây Ninh",
    "An Giang",
    "Cà Mau",
    "Vĩnh Long",
    "Đồng Tháp",
    "Bắc Ninh",
    "Ninh Bình",
    "Hưng Yên",
    "Phú Thọ",
    "Thái Nguyên",
    "Tuyên Quang",
    "Lào Cai",
    "Lạng Sơn",
    "Cao Bằng",
    "Sơn La",
    "Lai Châu",
    "Điện Biên",
)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def resolve_vietnamese_font() -> str:
    """Return a verified TrueType font path supporting 100% Vietnamese diacritics and math glyphs."""
    bundled_dejavu = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        bundled_dejavu,
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for cand in candidates:
        if cand.exists() and verify_font_coverage(cand):
            return str(cand)
    for cand in candidates:
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("No Vietnamese-capable TrueType font found on system.")


def verify_font_coverage(font_path: str | Path) -> bool:
    """Check TrueType cmap covers all Vietnamese diacritics and required STEM symbols."""
    try:
        from fontTools.ttLib import TTFont

        tt = TTFont(str(font_path))
        cmap = tt.getBestCmap() or {}
        tt.close()
        required = VN_FULL_CHARS + MATH_REQUIRED_CHARS
        return all(ord(ch) in cmap for ch in required)
    except Exception:
        return False


def configure_matplotlib_font(font_path: str) -> str:
    """Register the Vietnamese font with Matplotlib Agg and return the resolved family name."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    family_name = prop.get_name()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [family_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    return family_name


def normalize_prompt_hash(prompt: str) -> str:
    """Canonical SHA-256 hash used for strict train/eval deduplication."""
    norm = re.sub(r"\s+", " ", prompt.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _fmt_num(val: int | float | sp.Rational) -> str:
    """Format SymPy rational/float/int cleanly for Vietnamese display."""
    if isinstance(val, (sp.Integer, int)):
        return str(int(val))
    if isinstance(val, sp.Rational):
        if val.q == 1:
            return str(int(val.p))
        fval = float(val)
        if abs(fval * 100 - round(fval * 100)) < 1e-9:
            s = f"{fval:.2f}".rstrip("0").rstrip(".")
            return s
        return f"{val.p}/{val.q}"
    if isinstance(val, float):
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(val)


def _fmt_poly_quad(a: int, b: int, c: int) -> str:
    parts: list[str] = []
    if a == 1:
        parts.append("x²")
    elif a == -1:
        parts.append("-x²")
    else:
        parts.append(f"{a}x²")
    if b != 0:
        sign = " + " if b > 0 else " - "
        ab = abs(b)
        parts.append(f"{sign}{'x' if ab == 1 else f'{ab}x'}")
    if c != 0:
        sign = " + " if c > 0 else " - "
        parts.append(f"{sign}{abs(c)}")
    return "".join(parts)


def _fmt_poly_cubic(a: int, b: int, c: int, d: int) -> str:
    parts: list[str] = []
    parts.append("x³" if a == 1 else ("-x³" if a == -1 else f"{a}x³"))
    if b != 0:
        sign = " + " if b > 0 else " - "
        ab = abs(b)
        parts.append(f"{sign}{'x²' if ab == 1 else f'{ab}x²'}")
    if c != 0:
        sign = " + " if c > 0 else " - "
        ac = abs(c)
        parts.append(f"{sign}{'x' if ac == 1 else f'{ac}x'}")
    if d != 0:
        sign = " + " if d > 0 else " - "
        parts.append(f"{sign}{abs(d)}")
    return "".join(parts)


def _fmt_linear(m: int, n: int) -> str:
    if m == 1:
        head = "x"
    elif m == -1:
        head = "-x"
    else:
        head = f"{m}x"
    if n == 0:
        return head
    sign = " + " if n > 0 else " - "
    return f"{head}{sign}{abs(n)}"


# =============================================================================
# 1. CATEGORY 1: spatial_color_grid (PIL 2x supersampled crisp rendering)
# =============================================================================

_GRID_COLORS: list[tuple[str, tuple[int, int, int]]] = [
    ("đỏ", (229, 57, 53)),
    ("xanh dương", (30, 136, 229)),
    ("xanh lá", (67, 160, 71)),
    ("vàng", (251, 192, 45)),
    ("tím", (142, 36, 170)),
    ("cam", (245, 124, 0)),
    ("hồng", (236, 64, 122)),
    ("nâu", (121, 85, 72)),
    ("xám", (117, 117, 117)),
]

_GRID_SHAPES: tuple[str, ...] = (
    "hình tròn",
    "hình vuông",
    "hình tam giác",
    "ngôi sao",
    "hình thoi",
    "hình lục giác",
)


def _draw_pil_shape(
    draw: ImageDraw.ImageDraw,
    shape_name: str,
    cx: float,
    cy: float,
    r: float,
    fill_rgb: tuple[int, int, int],
) -> None:
    outline = (30, 41, 59)
    w = max(4, int(r * 0.08))
    if shape_name == "hình tròn":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill_rgb, outline=outline, width=w)
    elif shape_name == "hình vuông":
        s = r * 0.85
        draw.rectangle([cx - s, cy - s, cx + s, cy + s], fill=fill_rgb, outline=outline, width=w)
    elif shape_name == "hình tam giác":
        pts = [
            (cx, cy - r * 0.95),
            (cx - r * 0.92, cy + r * 0.78),
            (cx + r * 0.92, cy + r * 0.78),
        ]
        draw.polygon(pts, fill=fill_rgb, outline=outline, width=w)
    elif shape_name == "hình thoi":
        pts = [(cx, cy - r), (cx + r * 0.85, cy), (cx, cy + r), (cx - r * 0.85, cy)]
        draw.polygon(pts, fill=fill_rgb, outline=outline, width=w)
    elif shape_name == "hình lục giác":
        pts = [
            (cx + r * 0.95 * math.cos(math.radians(60 * k)), cy + r * 0.95 * math.sin(math.radians(60 * k)))
            for k in range(6)
        ]
        draw.polygon(pts, fill=fill_rgb, outline=outline, width=w)
    elif shape_name == "ngôi sao":
        pts = []
        for k in range(10):
            ang = math.radians(-90 + 36 * k)
            rad = r * (0.98 if k % 2 == 0 else 0.44)
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        draw.polygon(pts, fill=fill_rgb, outline=outline, width=w)


@dataclass
class SampleSpec:
    category: str
    prompt: str
    response: str
    ground_truth: str
    signature: str
    render_payload: dict[str, Any]


def _build_spatial_color_grid_spec(rng: random.Random, idx: int, split_tag: str) -> SampleSpec:
    layouts = [(1, 3), (3, 1), (2, 2), (2, 3), (3, 2), (3, 3)]
    rows, cols = rng.choice(layouts)
    n_cells = rows * cols

    q_mode = rng.choice(["abs_pos", "rel_anchor", "count_attr"])
    badge = f"Lưới KG-{split_tag.upper()}-{idx:04d}"

    cells: list[tuple[str, str, tuple[int, int, int]]] = []
    if q_mode == "count_attr":
        # Pick 1 target attribute (color or shape) to repeat 2..4 times
        count_type = rng.choice(["color", "shape"])
        target_count = rng.randint(2, min(4, n_cells - 1))
        if count_type == "color":
            target_c_name, target_c_rgb = rng.choice(_GRID_COLORS)
            other_colors = [c for c in _GRID_COLORS if c[0] != target_c_name]
            shapes_pool = rng.choices(_GRID_SHAPES, k=n_cells)
            indices = set(rng.sample(range(n_cells), target_count))
            for i in range(n_cells):
                if i in indices:
                    cells.append((shapes_pool[i], target_c_name, target_c_rgb))
                else:
                    oc_name, oc_rgb = rng.choice(other_colors)
                    cells.append((shapes_pool[i], oc_name, oc_rgb))
            ask_phrase = rng.choice(
                [
                    f"Quan sát {badge} trong ảnh. Có bao nhiêu hình có màu {target_c_name}?",
                    f"Dựa vào sơ đồ {badge}, hãy đếm xem có tất cả bao nhiêu hình màu {target_c_name}?",
                    f"Trong lưới hình {badge} dưới đây, số lượng hình mang màu {target_c_name} là bao nhiêu?",
                ]
            )
            gt = str(target_count)
            think = (
                f"Quan sát lưới {rows} hàng × {cols} cột ({badge}).\n"
                f"Kiểm tra từng ô từ trái sang phải, từ trên xuống dưới:\n"
                + "\n".join(
                    f"- Hàng {i // cols + 1}, cột {i % cols + 1}: {cells[i][0]} màu {cells[i][1]}"
                    + (" (khớp)" if i in indices else "")
                    for i in range(n_cells)
                )
                + f"\nTổng cộng có {target_count} hình màu {target_c_name}."
            )
            resp = f"<think>\n{think}\n</think>\nCó {target_count} hình màu {target_c_name}.\nĐáp án: {gt}"
            sig = f"grid_cnt_c:{rows}x{cols}:{target_c_name}:{[(s, c) for s, c, _ in cells]}"
        else:
            target_shape = rng.choice(_GRID_SHAPES)
            other_shapes = [s for s in _GRID_SHAPES if s != target_shape]
            indices = set(rng.sample(range(n_cells), target_count))
            for i in range(n_cells):
                c_name, c_rgb = rng.choice(_GRID_COLORS)
                sh = target_shape if i in indices else rng.choice(other_shapes)
                cells.append((sh, c_name, c_rgb))
            ask_phrase = rng.choice(
                [
                    f"Quan sát {badge}. Trong hình có bao nhiêu {target_shape}?",
                    f"Dựa vào lưới {badge}, đếm số lượng {target_shape} xuất hiện trong ảnh.",
                    f"Trong bảng hình khối {badge}, có tất cả bao nhiêu {target_shape}?",
                ]
            )
            gt = str(target_count)
            think = (
                f"Quan sát lưới {rows} hàng × {cols} cột ({badge}).\n"
                f"Liệt kê từng ô:\n"
                + "\n".join(
                    f"- Ô ({i // cols + 1}, {i % cols + 1}): {cells[i][0]} màu {cells[i][1]}"
                    + (" (đếm)" if i in indices else "")
                    for i in range(n_cells)
                )
                + f"\nVậy có {target_count} {target_shape}."
            )
            resp = f"<think>\n{think}\n</think>\nCó {target_count} {target_shape}.\nĐáp án: {gt}"
            sig = f"grid_cnt_s:{rows}x{cols}:{target_shape}:{[(s, c) for s, c, _ in cells]}"
    else:
        # Ensure all (shape, color) pairs in the grid are strictly unique
        all_pairs = [(s, c_name, c_rgb) for s in _GRID_SHAPES for c_name, c_rgb in _GRID_COLORS]
        cells = rng.sample(all_pairs, n_cells)

        if q_mode == "abs_pos":
            # Build named positions valid for this layout
            pos_map: list[tuple[str, int, int]] = []
            if rows == 1 and cols == 3:
                pos_map = [("ở bên trái", 0, 0), ("ở giữa", 0, 1), ("ở bên phải", 0, 2)]
            elif rows == 3 and cols == 1:
                pos_map = [("ở phía trên cùng", 0, 0), ("ở giữa", 1, 0), ("ở phía dưới cùng", 2, 0)]
            elif rows == 2 and cols == 2:
                pos_map = [
                    ("ở góc trên bên trái", 0, 0),
                    ("ở góc trên bên phải", 0, 1),
                    ("ở góc dưới bên trái", 1, 0),
                    ("ở góc dưới bên phải", 1, 1),
                ]
            elif rows == 3 and cols == 3:
                pos_map = [
                    ("ở góc trên bên trái", 0, 0),
                    ("ở góc trên bên phải", 0, 2),
                    ("ở chính giữa", 1, 1),
                    ("ở góc dưới bên trái", 2, 0),
                    ("ở góc dưới bên phải", 2, 2),
                    ("ở giữa hàng trên", 0, 1),
                    ("ở giữa hàng dưới", 2, 1),
                ]
            else:
                pos_map = [
                    ("ở góc trên bên trái", 0, 0),
                    ("ở góc trên bên phải", 0, cols - 1),
                    ("ở góc dưới bên trái", rows - 1, 0),
                    ("ở góc dưới bên phải", rows - 1, cols - 1),
                ]
            pos_label, tr, tc = rng.choice(pos_map)
            t_shape, t_color, _ = cells[tr * cols + tc]
            ask_attr = rng.choice(["color", "shape", "both"])
            if ask_attr == "color":
                ask_phrase = rng.choice(
                    [
                        f"Quan sát {badge}: Hình nằm {pos_label} có màu gì?",
                        f"Trong lưới {badge}, vật thể {pos_label} mang màu gì?",
                    ]
                )
                gt = t_color
                ans_line = f"Hình nằm {pos_label} có màu {t_color}."
            elif ask_attr == "shape":
                ask_phrase = rng.choice(
                    [
                        f"Quan sát {badge}: Ô {pos_label} chứa hình gì?",
                        f"Trong ảnh {badge}, đối tượng nằm {pos_label} là hình gì?",
                    ]
                )
                gt = t_shape
                ans_line = f"Ô {pos_label} chứa {t_shape}."
            else:
                ask_phrase = f"Quan sát {badge}: Xác định tên hình và màu sắc của đối tượng nằm {pos_label}."
                gt = f"{t_shape} màu {t_color}"
                ans_line = f"Đối tượng {pos_label} là {t_shape} màu {t_color}."

            think = (
                f"Xét bố cục lưới {rows} hàng × {cols} cột ({badge}).\n"
                f"Vị trí \"{pos_label}\" tương ứng với hàng {tr + 1}, cột {tc + 1}.\n"
                f"Quan sát tại ô ({tr + 1}, {tc + 1}): đó là {t_shape} màu {t_color}."
            )
            resp = f"<think>\n{think}\n</think>\n{ans_line}\nĐáp án: {gt}"
            sig = f"grid_abs:{rows}x{cols}:{pos_label}:{ask_attr}:{[(s, c) for s, c, _ in cells]}"
        else:
            # Relative position from a unique anchor cell
            dirs: list[tuple[str, int, int]] = []
            if cols > 1:
                dirs.extend([("ngay bên trái", 0, -1), ("ngay bên phải", 0, 1)])
            if rows > 1:
                dirs.extend([("ngay phía trên", -1, 0), ("ngay phía dưới", 1, 0)])
            valid_anchors: list[tuple[int, int, str, int, int]] = []
            for r in range(rows):
                for c in range(cols):
                    for d_name, dr, dc in dirs:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            valid_anchors.append((r, c, d_name, nr, nc))
            ar, ac, d_name, tr, tc = rng.choice(valid_anchors)
            a_shape, a_color, _ = cells[ar * cols + ac]
            t_shape, t_color, _ = cells[tr * cols + tc]
            ask_attr = rng.choice(["color", "shape"])
            if ask_attr == "color":
                ask_phrase = f"Quan sát {badge}: Hình nằm {d_name} {a_shape} màu {a_color} có màu gì?"
                gt = t_color
                ans_line = f"Hình nằm {d_name} {a_shape} màu {a_color} là {t_shape} có màu {t_color}."
            else:
                ask_phrase = f"Quan sát {badge}: Hình nằm {d_name} {a_shape} màu {a_color} là hình gì?"
                gt = t_shape
                ans_line = f"Hình nằm {d_name} {a_shape} màu {a_color} là {t_shape} (màu {t_color})."

            think = (
                f"Trong lưới {rows}×{cols} ({badge}), tìm mốc tham chiếu: {a_shape} màu {a_color} nằm ở hàng {ar + 1}, cột {ac + 1}.\n"
                f"Di chuyển {d_name} từ ô ({ar + 1}, {ac + 1}) ta đến ô ({tr + 1}, {tc + 1}).\n"
                f"Tại ô ({tr + 1}, {tc + 1}) có {t_shape} màu {t_color}."
            )
            resp = f"<think>\n{think}\n</think>\n{ans_line}\nĐáp án: {gt}"
            sig = f"grid_rel:{rows}x{cols}:{ar},{ac}:{d_name}:{ask_attr}:{[(s, c) for s, c, _ in cells]}"

    return SampleSpec(
        category="spatial_color_grid",
        prompt=ask_phrase,
        response=resp,
        ground_truth=gt,
        signature=sig,
        render_payload={"rows": rows, "cols": cols, "cells": cells, "badge": badge},
    )


def _render_spatial_color_grid(payload: dict[str, Any], out_path: Path, font_path: str) -> None:
    rows, cols = payload["rows"], payload["cols"]
    cells = payload["cells"]
    badge = payload["badge"]

    scale = 2
    W, H = 640 * scale, 520 * scale
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    title_font = ImageFont.truetype(font_path, 22 * scale)
    sub_font = ImageFont.truetype(font_path, 14 * scale)

    draw.text((36 * scale, 22 * scale), badge, fill=(15, 23, 42), font=title_font)
    draw.text((36 * scale, 54 * scale), f"Bố cục lưới {rows} hàng × {cols} cột", fill=(71, 85, 105), font=sub_font)

    pad_x = 48 * scale
    top_y = 92 * scale
    bot_y = H - 36 * scale
    avail_w = W - 2 * pad_x
    avail_h = bot_y - top_y
    cell_size = min(avail_w / cols, avail_h / rows)
    grid_w = cell_size * cols
    grid_h = cell_size * rows
    x0 = (W - grid_w) / 2
    y0 = top_y + (avail_h - grid_h) / 2

    for r in range(rows):
        for c in range(cols):
            cx_0 = x0 + c * cell_size
            cy_0 = y0 + r * cell_size
            cx_1 = cx_0 + cell_size
            cy_1 = cy_0 + cell_size
            draw.rectangle(
                [cx_0, cy_0, cx_1, cy_1],
                fill=(255, 255, 255),
                outline=(148, 163, 184),
                width=3 * scale,
            )
            sh_name, _, rgb = cells[r * cols + c]
            _draw_pil_shape(
                draw,
                sh_name,
                (cx_0 + cx_1) / 2,
                (cy_0 + cy_1) / 2,
                cell_size * 0.34,
                rgb,
            )

    final_img = img.resize((640, 520), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG", optimize=False)


# =============================================================================
# 2. CATEGORY 2: function_graph (Matplotlib Agg + SymPy exact)
# =============================================================================


def _build_function_graph_spec(rng: random.Random, idx: int, split_tag: str) -> SampleSpec:
    x = sp.Symbol("x", real=True)
    subtype = rng.choice(["quad_vertex", "quad_roots", "cubic_extrema", "linear_inter", "shaded_area"])
    badge = f"Hình ĐT-{split_tag.upper()}-{idx:04d}"

    if subtype == "quad_vertex":
        a = rng.choice([-3, -2, -1, 1, 2, 3])
        x0 = rng.randint(-5, 5)
        y0 = rng.randint(-6, 6)
        expr = sp.expand(a * (x - x0) ** 2 + y0)
        b = int(expr.coeff(x, 1))
        c = int(expr.coeff(x, 0))
        eq_str = f"y = {_fmt_poly_quad(a, b, c)}"

        ask_min_max = rng.choice([True, False])
        if ask_min_max:
            kind = "nhỏ nhất" if a > 0 else "lớn nhất"
            prompt = f"Quan sát đồ thị hàm số bậc hai trong {badge}. Tìm giá trị {kind} của hàm số trên ℝ."
            gt = str(y0)
            think = (
                f"Từ {badge}, đồ thị biểu diễn parabol {eq_str}.\n"
                f"Hoành độ đỉnh: x₀ = -b/(2a) = -({b})/(2·{a}) = {x0}.\n"
                f"Tung độ đỉnh: y₀ = y({x0}) = {y0}.\n"
                f"Vì a = {a} {'> 0 (bề lõm hướng lên)' if a > 0 else '< 0 (bề lõm hướng xuống)'}, "
                f"giá trị {kind} của hàm số là {y0} (đạt tại x = {x0})."
            )
            resp = f"<think>\n{think}\n</think>\nGiá trị {kind} của hàm số là {gt}.\nĐáp án: {gt}"
        else:
            prompt = f"Dựa vào đồ thị hàm số ở {badge}, hãy xác định tọa độ đỉnh I của parabol."
            gt = f"({x0}, {y0})"
            think = (
                f"Từ {badge}, phương trình parabol là {eq_str}.\n"
                f"Tính tọa độ đỉnh I(x₀, y₀):\n"
                f"x₀ = -b/(2a) = -({b})/(2·{a}) = {x0}.\n"
                f"y₀ = {a}·({x0})² + ({b})·({x0}) + ({c}) = {y0}.\n"
                f"Quan sát trực tiếp trên trục Oxy, đỉnh I nằm đúng tại ({x0}, {y0})."
            )
            resp = f"<think>\n{think}\n</think>\nTọa độ đỉnh I của parabol là {gt}.\nĐáp án: {gt}"

        xs = np.linspace(x0 - 4.0, x0 + 4.0, 240)
        ys = a * (xs - x0) ** 2 + y0
        payload = {
            "subtype": subtype,
            "badge": badge,
            "title": f"{badge}: {eq_str}",
            "curves": [{"x": xs.tolist(), "y": ys.tolist(), "color": "#1D4ED8", "label": eq_str}],
            "points": [{"x": x0, "y": y0, "label": f"I({x0}; {y0})"}],
            "xlim": [x0 - 4.5, x0 + 4.5],
            "ylim": [min(-5, y0 - 4), max(5, y0 + 6)] if a > 0 else [min(-5, y0 - 6), max(5, y0 + 4)],
        }
        sig = f"quad_v:{a}:{x0}:{y0}:{ask_min_max}"

    elif subtype == "quad_roots":
        a = rng.choice([-3, -2, -1, 1, 2, 3])
        r1 = rng.randint(-6, 2)
        r2 = rng.randint(r1 + 1, 6)
        expr = sp.expand(a * (x - r1) * (x - r2))
        b = int(expr.coeff(x, 1))
        c = int(expr.coeff(x, 0))
        roots = sorted(sp.solve(expr, x))
        assert roots == [r1, r2]
        eq_str = f"y = {_fmt_poly_quad(a, b, c)}"

        prompt = f"Quan sát {badge}. Đồ thị cắt trục hoành Ox tại hai điểm có hoành độ bằng bao nhiêu?"
        gt = f"x = {r1} và x = {r2}"
        xv = (r1 + r2) / 2
        yv = a * (xv - r1) * (xv - r2)
        think = (
            f"Từ {badge}, hàm số là {eq_str}.\n"
            f"Giao điểm với trục hoành Ox ứng với y = 0: { _fmt_poly_quad(a, b, c) } = 0.\n"
            f"Giải phương trình bậc hai: Δ = ({b})² - 4·({a})·({c}) = {b*b - 4*a*c}.\n"
            f"Suy ra hai nghiệm là x₁ = {r1} và x₂ = {r2}, khớp với hai điểm đánh dấu trên trục Ox."
        )
        resp = f"<think>\n{think}\n</think>\nHoành độ giao điểm với trục Ox là {gt}.\nĐáp án: {gt}"
        xs = np.linspace(r1 - 1.8, r2 + 1.8, 240)
        ys = a * (xs - r1) * (xs - r2)
        payload = {
            "subtype": subtype,
            "badge": badge,
            "title": f"{badge}: {eq_str}",
            "curves": [{"x": xs.tolist(), "y": ys.tolist(), "color": "#0F766E", "label": eq_str}],
            "points": [{"x": r1, "y": 0, "label": f"({r1}; 0)"}, {"x": r2, "y": 0, "label": f"({r2}; 0)"}],
            "xlim": [r1 - 2.2, r2 + 2.2],
            "ylim": [min(-4, float(yv) - 2), max(4, float(yv) + 5)],
        }
        sig = f"quad_r:{a}:{r1}:{r2}"

    elif subtype == "cubic_extrema":
        a = rng.choice([-2, -1, 1, 2])
        x1 = rng.randint(-4, 2)
        x2 = x1 + rng.choice([2, 4, 6])  # ensures x1 + x2 is even -> integer coefficients!
        b = -3 * a * (x1 + x2) // 2
        c = 3 * a * x1 * x2
        d = rng.randint(-6, 6)
        expr = a * x**3 + b * x**2 + c * x + d
        deriv = sp.diff(expr, x)
        crit = sorted(sp.solve(deriv, x))
        assert crit == [x1, x2]
        y1 = int(expr.subs(x, x1))
        y2 = int(expr.subs(x, x2))
        y_max = max(y1, y2)
        y_min = min(y1, y2)
        ask_which = rng.choice(["cực đại", "cực tiểu"])
        eq_str = f"y = {_fmt_poly_cubic(a, b, c, d)}"

        prompt = f"Dựa vào đồ thị hàm số bậc ba trong {badge}, tìm giá trị {ask_which} của hàm số."
        gt = str(y_max if ask_which == "cực đại" else y_min)
        think = (
            f"Hàm số trong {badge} là {eq_str}.\n"
            f"Đạo hàm: y' = {_fmt_poly_quad(3*a, 2*b, c)} = 0 ⇔ x = {x1} hoặc x = {x2}.\n"
            f"Tại x = {x1}: y({x1}) = {y1}.\n"
            f"Tại x = {x2}: y({x2}) = {y2}.\n"
            f"Với hệ số a = {a}, giá trị cực đại là {y_max} và giá trị cực tiểu là {y_min}.\n"
            f"Vậy giá trị {ask_which} của hàm số bằng {gt}."
        )
        resp = f"<think>\n{think}\n</think>\nGiá trị {ask_which} của hàm số là {gt}.\nĐáp án: {gt}"
        xs = np.linspace(x1 - 1.5, x2 + 1.5, 260)
        ys = a * xs**3 + b * xs**2 + c * xs + d
        payload = {
            "subtype": subtype,
            "badge": badge,
            "title": f"{badge}: {eq_str}",
            "curves": [{"x": xs.tolist(), "y": ys.tolist(), "color": "#7C3AED", "label": eq_str}],
            "points": [{"x": x1, "y": y1, "label": f"({x1}; {y1})"}, {"x": x2, "y": y2, "label": f"({x2}; {y2})"}],
            "xlim": [x1 - 2.0, x2 + 2.0],
            "ylim": [min(y_min - 3, -5), max(y_max + 3, 5)],
        }
        sig = f"cubic:{a}:{x1}:{x2}:{d}:{ask_which}"

    elif subtype == "linear_inter":
        x0 = rng.randint(-5, 5)
        y0 = rng.randint(-5, 5)
        m1 = rng.choice([-3, -2, -1, 1, 2, 3])
        m2 = rng.choice([m for m in [-3, -2, -1, 1, 2, 3, 4] if m != m1])
        n1 = y0 - m1 * x0
        n2 = y0 - m2 * x0
        sol = sp.solve([m1 * x + n1 - (m2 * x + n2)], x)
        assert int(sol[x]) == x0
        l1_str = f"d₁: y = {_fmt_linear(m1, n1)}"
        l2_str = f"d₂: y = {_fmt_linear(m2, n2)}"

        prompt = f"Quan sát hai đường thẳng trên hệ trục Oxy ở {badge}. Tìm tọa độ giao điểm của d₁ và d₂."
        gt = f"({x0}, {y0})"
        think = (
            f"Từ {badge}, ta có {l1_str} và {l2_str}.\n"
            f"Phương trình hoành độ giao điểm: {_fmt_linear(m1, n1)} = {_fmt_linear(m2, n2)} ⇔ {m1 - m2}x = {n2 - n1} ⇔ x = {x0}.\n"
            f"Thay x = {x0} vào d₁: y = {m1}·({x0}) + ({n1}) = {y0}.\n"
            f"Vậy giao điểm là ({x0}, {y0})."
        )
        resp = f"<think>\n{think}\n</think>\nTọa độ giao điểm của hai đường thẳng là {gt}.\nĐáp án: {gt}"
        xs = np.linspace(x0 - 4.0, x0 + 4.0, 120)
        payload = {
            "subtype": subtype,
            "badge": badge,
            "title": f"{badge}: Giao điểm d₁ và d₂",
            "curves": [
                {"x": xs.tolist(), "y": (m1 * xs + n1).tolist(), "color": "#DC2626", "label": l1_str},
                {"x": xs.tolist(), "y": (m2 * xs + n2).tolist(), "color": "#2563EB", "label": l2_str},
            ],
            "points": [{"x": x0, "y": y0, "label": f"M({x0}; {y0})"}],
            "xlim": [x0 - 4.5, x0 + 4.5],
            "ylim": [y0 - 5, y0 + 5],
        }
        sig = f"lin:{m1}:{n1}:{m2}:{n2}"

    else:
        # Shaded area: either linear trapezoid/triangle or parabola arch with exact integer/rational area
        if rng.choice([True, False]):
            m = rng.choice([1, 2, 3])
            a_lim = rng.randint(-1, 3)
            b_lim = a_lim + rng.randint(2, 6)
            n = rng.randint(4, 12)
            expr = m * x + n
            area = sp.integrate(expr, (x, a_lim, b_lim))
            eq_str = f"y = {_fmt_linear(m, n)}"
            xs = np.linspace(a_lim - 1.0, b_lim + 1.0, 140)
            ys = m * xs + n
            xs_fill = np.linspace(a_lim, b_lim, 80)
            ys_fill = m * xs_fill + n
            y_hi = float(m * b_lim + n)
            prompt = f"Tính diện tích phần hình phẳng được tô màu giới hạn bởi đồ thị hàm số, trục Ox và hai đường thẳng x = {a_lim}, x = {b_lim} trong {badge}."
            gt = _fmt_num(area)
            think = (
                f"Từ {badge}, đường thẳng có phương trình {eq_str}, luôn dương trên [{a_lim}, {b_lim}].\n"
                f"Diện tích hình phẳng (hình thang vuông):\n"
                f"S = ∫[{a_lim}→{b_lim}] ({_fmt_linear(m, n)}) dx = [{_fmt_num(sp.Rational(m, 2))}x² + {n}x] từ {a_lim} đến {b_lim}.\n"
                f"Tại x = {a_lim}, y = {m*a_lim + n}; tại x = {b_lim}, y = {m*b_lim + n}.\n"
                f"S = ({m*a_lim + n} + {m*b_lim + n}) · ({b_lim - a_lim}) / 2 = {gt}."
            )
        else:
            r1 = rng.randint(-4, 3)
            span = rng.choice([2, 3, 4, 5, 6])
            r2 = r1 + span
            k = 3 if span % 2 == 1 else 1
            expr = sp.expand(-k * (x - r1) * (x - r2))
            area = sp.integrate(expr, (x, r1, r2))
            a_c = int(expr.coeff(x, 2))
            b_c = int(expr.coeff(x, 1))
            c_c = int(expr.coeff(x, 0))
            eq_str = f"y = {_fmt_poly_quad(a_c, b_c, c_c)}"
            xs = np.linspace(r1 - 1.0, r2 + 1.0, 180)
            ys = -k * (xs - r1) * (xs - r2)
            xs_fill = np.linspace(r1, r2, 100)
            ys_fill = -k * (xs_fill - r1) * (xs_fill - r2)
            y_hi = float(k * (span / 2) ** 2)
            prompt = f"Quan sát {badge}. Tính diện tích phần hình phẳng tô màu giới hạn bởi parabol và trục hoành Ox."
            gt = _fmt_num(area)
            think = (
                f"Từ {badge}, parabol có phương trình {eq_str} cắt trục Ox tại x = {r1} và x = {r2}.\n"
                f"Trên [{r1}, {r2}], đồ thị nằm phía trên trục Ox nên:\n"
                f"S = ∫[{r1}→{r2}] ({_fmt_poly_quad(a_c, b_c, c_c)}) dx = {gt}."
            )
            a_lim, b_lim = r1, r2

        resp = f"<think>\n{think}\n</think>\nDiện tích phần hình phẳng tô màu là {gt} (đvdt).\nĐáp án: {gt}"
        payload = {
            "subtype": subtype,
            "badge": badge,
            "title": f"{badge}: {eq_str}",
            "curves": [{"x": xs.tolist(), "y": ys.tolist(), "color": "#0284C7", "label": eq_str}],
            "fill": {"x": xs_fill.tolist(), "y": ys_fill.tolist()},
            "points": [{"x": a_lim, "y": 0, "label": f"x={a_lim}"}, {"x": b_lim, "y": 0, "label": f"x={b_lim}"}],
            "xlim": [a_lim - 1.5, b_lim + 1.5],
            "ylim": [-1.5, y_hi + 2.5],
        }
        sig = f"area:{eq_str}:{a_lim}:{b_lim}"

    return SampleSpec(
        category="function_graph",
        prompt=prompt,
        response=resp,
        ground_truth=gt,
        signature=sig,
        render_payload=payload,
    )


def _render_function_graph(payload: dict[str, Any], fig: plt.Figure, ax: plt.Axes, out_path: Path) -> None:
    ax.clear()
    ax.axhline(0, color="#334155", linewidth=1.2)
    ax.axvline(0, color="#334155", linewidth=1.2)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#94A3B8")

    for c in payload["curves"]:
        ax.plot(c["x"], c["y"], color=c["color"], linewidth=2.3, label=c["label"])

    if "fill" in payload:
        ax.fill_between(payload["fill"]["x"], payload["fill"]["y"], 0, color="#38BDF8", alpha=0.35)

    for pt in payload.get("points", []):
        ax.scatter([pt["x"]], [pt["y"]], color="#DC2626", s=45, zorder=5)
        ax.annotate(
            pt["label"],
            (pt["x"], pt["y"]),
            textcoords="offset points",
            xytext=(7, 7),
            fontsize=9.5,
            fontweight="bold",
            color="#991B1B",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.9},
        )

    ax.set_xlim(payload["xlim"])
    ax.set_ylim(payload["ylim"])
    ax.set_xlabel("Trục hoành x", fontsize=10, color="#1E293B")
    ax.set_ylabel("Trục tung y", fontsize=10, color="#1E293B")
    ax.set_title(payload["title"], fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


# =============================================================================
# 3. CATEGORY 3: plane_geometry (Matplotlib Agg + SymPy exact)
# =============================================================================

_PYTH_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (3, 4, 5),
    (5, 12, 13),
    (8, 15, 17),
    (7, 24, 25),
    (20, 21, 29),
    (9, 40, 41),
    (12, 35, 37),
)


def _build_plane_geometry_spec(rng: random.Random, idx: int, split_tag: str) -> SampleSpec:
    subtype = rng.choice(["right_tri", "right_alt", "isosceles_tri", "inscribed_circle", "angle_sum"])
    badge = f"Hình HH-{split_tag.upper()}-{idx:04d}"

    if subtype == "right_tri":
        a0, b0, c0 = rng.choice(_PYTH_TRIPLES)
        k = rng.randint(1, 10)
        ab, ac, bc = a0 * k, b0 * k, c0 * k
        if rng.choice([True, False]):
            ab, ac = ac, ab
        assert sp.sqrt(ab**2 + ac**2) == bc

        ask_target = rng.choice(["hypotenuse", "area", "perimeter"])
        if ask_target == "hypotenuse":
            prompt = f"Quan sát tam giác ABC vuông tại A trong {badge}. Tính độ dài cạnh huyền BC (cm)."
            gt = f"{bc} cm"
            think = (
                f"Từ {badge}, tam giác ABC vuông tại A có AB = {ab} cm, AC = {ac} cm.\n"
                f"Áp dụng định lí Pythagore: BC = √(AB² + AC²) = √({ab}² + {ac}²) = √({ab*ab + ac*ac}) = {bc} cm."
            )
            resp = f"<think>\n{think}\n</think>\nĐộ dài cạnh huyền BC bằng {gt}.\nĐáp án: {gt}"
        elif ask_target == "area":
            area = sp.Rational(ab * ac, 2)
            gt = f"{_fmt_num(area)} cm²"
            prompt = f"Dựa vào hình vẽ tam giác vuông ABC tại A trong {badge}, tính diện tích tam giác ABC."
            think = (
                f"Tam giác ABC vuông tại A ({badge}) có hai cạnh góc vuông AB = {ab} cm, AC = {ac} cm.\n"
                f"Diện tích S = (1/2) · AB · AC = (1/2) · {ab} · {ac} = {_fmt_num(area)} cm²."
            )
            resp = f"<think>\n{think}\n</think>\nDiện tích tam giác ABC là {gt}.\nĐáp án: {gt}"
        else:
            perim = ab + ac + bc
            gt = f"{perim} cm"
            prompt = f"Quan sát tam giác ABC vuông tại A trong {badge}. Tính chu vi của tam giác ABC."
            think = (
                f"Từ {badge}: AB = {ab} cm, AC = {ac} cm.\n"
                f"Theo Pythagore: BC = √({ab}² + {ac}²) = {bc} cm.\n"
                f"Chu vi tam giác ABC: P = AB + AC + BC = {ab} + {ac} + {bc} = {perim} cm."
            )
            resp = f"<think>\n{think}\n</think>\nChu vi tam giác ABC là {gt}.\nĐáp án: {gt}"

        payload = {
            "subtype": subtype,
            "badge": badge,
            "ab": ab,
            "ac": ac,
            "bc": bc,
            "caption": f"ΔABC vuông tại A | AB = {ab} cm, AC = {ac} cm",
        }
        sig = f"rt:{ab}:{ac}:{ask_target}"

    elif subtype == "right_alt":
        m_scale = rng.randint(1, 10)
        p_val = rng.randint(1, 4)
        q_val = rng.randint(p_val + 1, 6)
        bh = m_scale * p_val * p_val
        ch = m_scale * q_val * q_val
        if rng.choice([True, False]):
            bh, ch = ch, bh
        ah = m_scale * p_val * q_val
        assert ah * ah == bh * ch
        bc = bh + ch
        ask_target = rng.choice(["altitude", "area"])
        if ask_target == "altitude":
            prompt = f"Quan sát tam giác ABC vuông tại A với đường cao AH trong {badge}. Tính độ dài đường cao AH."
            gt = f"{ah} cm"
            think = (
                f"Trong {badge}, ΔABC vuông tại A có đường cao AH, hình chiếu BH = {bh} cm, CH = {ch} cm.\n"
                f"Áp dụng hệ thức lượng trong tam giác vuông: AH² = BH · CH = {bh} · {ch} = {bh * ch}.\n"
                f"Suy ra AH = √{bh * ch} = {ah} cm."
            )
            resp = f"<think>\n{think}\n</think>\nĐộ dài đường cao AH là {gt}.\nĐáp án: {gt}"
        else:
            area = sp.Rational(bc * ah, 2)
            gt = f"{_fmt_num(area)} cm²"
            prompt = f"Dựa vào {badge} (ΔABC vuông tại A, đường cao AH), tính diện tích tam giác ABC."
            think = (
                f"Từ {badge}: BH = {bh} cm, CH = {ch} cm ⇒ cạnh huyền BC = {bh} + {ch} = {bc} cm.\n"
                f"Hệ thức lượng: AH = √(BH · CH) = √({bh} · {ch}) = {ah} cm.\n"
                f"Diện tích ΔABC: S = (1/2) · BC · AH = (1/2) · {bc} · {ah} = {_fmt_num(area)} cm²."
            )
            resp = f"<think>\n{think}\n</think>\nDiện tích tam giác ABC là {gt}.\nĐáp án: {gt}"

        payload = {
            "subtype": subtype,
            "badge": badge,
            "bh": bh,
            "ch": ch,
            "ah": ah,
            "caption": f"ΔABC vuông tại A, AH ⊥ BC | BH = {bh} cm, CH = {ch} cm",
        }
        sig = f"rt_alt:{bh}:{ch}:{ask_target}"

    elif subtype == "isosceles_tri":
        a0, b0, c0 = rng.choice(_PYTH_TRIPLES)
        k = rng.randint(1, 16)
        half_base, ah, side = a0 * k, b0 * k, c0 * k
        if rng.choice([True, False]):
            half_base, ah = ah, half_base
        bc = 2 * half_base
        ask_target = rng.choice(["altitude", "area"])
        if ask_target == "altitude":
            prompt = f"Quan sát tam giác cân ABC (AB = AC) có đường cao AH trong {badge}. Tính độ dài AH."
            gt = f"{ah} cm"
            think = (
                f"Trong {badge}, ΔABC cân tại A có AB = AC = {side} cm, cạnh đáy BC = {bc} cm.\n"
                f"Đường cao AH đồng thời là đường trung tuyến nên BH = BC/2 = {half_base} cm.\n"
                f"Xét ΔABH vuông tại H: AH = √(AB² - BH²) = √({side}² - {half_base}²) = √{side*side - half_base*half_base} = {ah} cm."
            )
            resp = f"<think>\n{think}\n</think>\nĐộ dài đường cao AH là {gt}.\nĐáp án: {gt}"
        else:
            area = half_base * ah
            gt = f"{area} cm²"
            prompt = f"Từ hình vẽ tam giác cân ABC (AB = AC) ở {badge}, tính diện tích tam giác ABC."
            think = (
                f"Từ {badge}: AB = AC = {side} cm, BC = {bc} cm ⇒ BH = {half_base} cm.\n"
                f"Đường cao AH = √({side}² - {half_base}²) = {ah} cm.\n"
                f"Diện tích ΔABC: S = (1/2) · BC · AH = (1/2) · {bc} · {ah} = {area} cm²."
            )
            resp = f"<think>\n{think}\n</think>\nDiện tích tam giác ABC bằng {gt}.\nĐáp án: {gt}"

        payload = {
            "subtype": subtype,
            "badge": badge,
            "side": side,
            "bc": bc,
            "ah": ah,
            "caption": f"ΔABC cân tại A (AB = AC = {side} cm), BC = {bc} cm",
        }
        sig = f"iso:{side}:{bc}:{ask_target}"

    elif subtype == "inscribed_circle":
        a0, b0, c0 = rng.choice(_PYTH_TRIPLES)
        k = rng.randint(1, 25)
        ab, ac, bc = a0 * k, b0 * k, c0 * k
        if rng.choice([True, False]):
            ab, ac = ac, ab
        r = (ab + ac - bc) // 2
        assert r > 0 and (ab + ac - bc) % 2 == 0
        prompt = f"Quan sát tam giác ABC vuông tại A có đường tròn (O) nội tiếp trong {badge}. Tính bán kính r của đường tròn (O)."
        gt = f"{r} cm"
        think = (
            f"Từ {badge}, ΔABC vuông tại A có AB = {ab} cm, AC = {ac} cm.\n"
            f"Cạnh huyền BC = √({ab}² + {ac}²) = {bc} cm.\n"
            f"Bán kính đường tròn nội tiếp tam giác vuông: r = (AB + AC - BC) / 2 = ({ab} + {ac} - {bc}) / 2 = {r} cm."
        )
        resp = f"<think>\n{think}\n</think>\nBán kính đường tròn nội tiếp (O) là {gt}.\nĐáp án: {gt}"
        payload = {
            "subtype": subtype,
            "badge": badge,
            "ab": ab,
            "ac": ac,
            "bc": bc,
            "r": r,
            "caption": f"ΔABC vuông tại A, đường tròn (O) nội tiếp | AB = {ab} cm, AC = {ac} cm",
        }
        sig = f"incircle:{ab}:{ac}"

    else:
        ang_a = rng.randrange(25, 105, 1)
        ang_b = rng.randrange(25, min(105, 155 - ang_a), 1)
        ang_c = int(180 - ang_a - ang_b)
        prompt = f"Quan sát tam giác ABC trong {badge}. Tính số đo góc C (∠ACB)."
        gt = f"{ang_c}°"
        think = (
            f"Từ {badge}, trong tam giác ABC biết ∠A = {ang_a}° và ∠B = {ang_b}°.\n"
            f"Theo định lí tổng ba góc trong một tam giác: ∠A + ∠B + ∠C = 180°.\n"
            f"Suy ra ∠C = 180° - ({ang_a}° + {ang_b}°) = {ang_c}°."
        )
        resp = f"<think>\n{think}\n</think>\nSố đo góc C bằng {gt}.\nĐáp án: {gt}"
        payload = {
            "subtype": subtype,
            "badge": badge,
            "ang_a": ang_a,
            "ang_b": ang_b,
            "ang_c": ang_c,
            "caption": f"ΔABC có ∠A = {ang_a}°, ∠B = {ang_b}°",
        }
        sig = f"ang:{ang_a}:{ang_b}"

    return SampleSpec(
        category="plane_geometry",
        prompt=prompt,
        response=resp,
        ground_truth=gt,
        signature=sig,
        render_payload=payload,
    )


def _draw_right_angle(ax: plt.Axes, vx: float, vy: float, u1: tuple[float, float], u2: tuple[float, float], size: float) -> None:
    p1 = (vx + u1[0] * size, vy + u1[1] * size)
    p2 = (vx + (u1[0] + u2[0]) * size, vy + (u1[1] + u2[1]) * size)
    p3 = (vx + u2[0] * size, vy + u2[1] * size)
    ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color="#DC2626", linewidth=1.4)


def _render_plane_geometry(payload: dict[str, Any], fig: plt.Figure, ax: plt.Axes, out_path: Path) -> None:
    ax.clear()
    ax.set_aspect("equal")
    ax.axis("off")
    subtype = payload["subtype"]

    if subtype in ("right_tri", "inscribed_circle"):
        ab, ac = float(payload["ab"]), float(payload["ac"])
        scale = 6.0 / max(ab, ac)
        w, h = ac * scale, ab * scale
        A, B, C = (0.0, 0.0), (0.0, h), (w, 0.0)
        ax.plot([A[0], B[0], C[0], A[0]], [A[1], B[1], C[1], A[1]], color="#0F172A", linewidth=2.2)
        _draw_right_angle(ax, 0.0, 0.0, (1.0, 0.0), (0.0, 1.0), 0.35)
        ax.text(-0.35, -0.35, "A", fontsize=12, fontweight="bold", color="#0F172A")
        ax.text(-0.35, h + 0.15, "B", fontsize=12, fontweight="bold", color="#0F172A")
        ax.text(w + 0.15, -0.35, "C", fontsize=12, fontweight="bold", color="#0F172A")
        ax.text(-0.95, h / 2, f"{payload['ab']} cm", fontsize=10, color="#1D4ED8", fontweight="bold")
        ax.text(w / 2 - 0.4, -0.55, f"{payload['ac']} cm", fontsize=10, color="#1D4ED8", fontweight="bold")
        if subtype == "inscribed_circle":
            r = payload["r"] * scale
            circ = mpatches.Circle((r, r), r, fill=False, edgecolor="#059669", linewidth=2.0)
            ax.add_patch(circ)
            ax.scatter([r], [r], color="#059669", s=32)
            ax.plot([r, r], [r, 0], linestyle="--", color="#059669", linewidth=1.4)
            ax.text(r + 0.12, r + 0.1, "O", fontsize=11, fontweight="bold", color="#059669")
            ax.text(r + 0.08, r / 2, "r", fontsize=10, color="#059669", fontweight="bold")
        ax.set_xlim(-1.4, w + 1.0)
        ax.set_ylim(-1.1, h + 0.9)

    elif subtype == "right_alt":
        bh, ch, ah = float(payload["bh"]), float(payload["ch"]), float(payload["ah"])
        bc = bh + ch
        scale = 7.0 / bc
        bx, hx, cx = 0.0, bh * scale, bc * scale
        hy = ah * scale
        B, C, H, A = (bx, 0.0), (cx, 0.0), (hx, 0.0), (hx, hy)
        ax.plot([B[0], A[0], C[0], B[0]], [B[1], A[1], C[1], B[1]], color="#0F172A", linewidth=2.2)
        ax.plot([A[0], H[0]], [A[1], H[1]], linestyle="--", color="#DC2626", linewidth=1.8)
        _draw_right_angle(ax, H[0], H[1], (1.0, 0.0), (0.0, 1.0), 0.28)
        # Right angle at A along AB and AC unit vectors
        u_ab = np.array([B[0] - A[0], B[1] - A[1]])
        u_ab = u_ab / np.linalg.norm(u_ab)
        u_ac = np.array([C[0] - A[0], C[1] - A[1]])
        u_ac = u_ac / np.linalg.norm(u_ac)
        _draw_right_angle(ax, A[0], A[1], tuple(u_ab), tuple(u_ac), 0.28)
        ax.text(A[0] - 0.15, A[1] + 0.22, "A", fontsize=12, fontweight="bold")
        ax.text(B[0] - 0.35, -0.35, "B", fontsize=12, fontweight="bold")
        ax.text(C[0] + 0.15, -0.35, "C", fontsize=12, fontweight="bold")
        ax.text(H[0] - 0.15, -0.42, "H", fontsize=11, fontweight="bold", color="#DC2626")
        ax.text((bx + hx) / 2 - 0.35, -0.45, f"{payload['bh']} cm", fontsize=9.5, color="#1D4ED8", fontweight="bold")
        ax.text((hx + cx) / 2 - 0.35, -0.45, f"{payload['ch']} cm", fontsize=9.5, color="#1D4ED8", fontweight="bold")
        ax.set_xlim(-0.8, cx + 0.8)
        ax.set_ylim(-0.9, hy + 0.8)

    elif subtype == "isosceles_tri":
        bc, ah = float(payload["bc"]), float(payload["ah"])
        scale = 6.0 / max(bc, ah)
        w, h = bc * scale, ah * scale
        B, C, H, A = (0.0, 0.0), (w, 0.0), (w / 2, 0.0), (w / 2, h)
        ax.plot([B[0], A[0], C[0], B[0]], [B[1], A[1], C[1], B[1]], color="#0F172A", linewidth=2.2)
        ax.plot([A[0], H[0]], [A[1], H[1]], linestyle="--", color="#DC2626", linewidth=1.8)
        _draw_right_angle(ax, H[0], H[1], (1.0, 0.0), (0.0, 1.0), 0.28)
        ax.text(A[0] - 0.12, A[1] + 0.2, "A", fontsize=12, fontweight="bold")
        ax.text(B[0] - 0.35, -0.35, "B", fontsize=12, fontweight="bold")
        ax.text(C[0] + 0.15, -0.35, "C", fontsize=12, fontweight="bold")
        ax.text(H[0] - 0.12, -0.4, "H", fontsize=11, fontweight="bold", color="#DC2626")
        ax.text(w * 0.12, h * 0.52, f"{payload['side']} cm", fontsize=10, color="#1D4ED8", fontweight="bold")
        ax.text(w * 0.72, h * 0.52, f"{payload['side']} cm", fontsize=10, color="#1D4ED8", fontweight="bold")
        ax.text(w / 2 - 0.45, -0.55, f"BC = {payload['bc']} cm", fontsize=10, color="#059669", fontweight="bold")
        ax.set_xlim(-1.0, w + 1.2)
        ax.set_ylim(-0.9, h + 0.8)

    else:
        ang_a = math.radians(payload["ang_a"])
        ang_b = math.radians(payload["ang_b"])
        # Place B at (0,0), C at (6,0), compute A via sine rule
        c_side = 6.0
        ang_c = math.pi - ang_a - ang_b
        ab = c_side * math.sin(ang_c) / math.sin(ang_a)
        # Actually base BC = 6.0 -> B=(0,0), C=(6,0), angle at B is ang_b, angle at C is ang_c
        # Wait: let's put A at top, B at bottom-left, C at bottom-right:
        # Side BC = 6.0, angle B = ang_b, angle C = ang_c -> AB = BC * sin(C) / sin(A)
        ax_pt = ab * math.cos(ang_b)
        ay_pt = ab * math.sin(ang_b)
        B, C, A = (0.0, 0.0), (c_side, 0.0), (ax_pt, ay_pt)
        ax.plot([B[0], A[0], C[0], B[0]], [B[1], A[1], C[1], B[1]], color="#0F172A", linewidth=2.2)
        ax.text(A[0] - 0.12, A[1] + 0.25, f"A ({payload['ang_a']}°)", fontsize=10.5, fontweight="bold", color="#1D4ED8")
        ax.text(B[0] - 0.65, -0.45, f"B ({payload['ang_b']}°)", fontsize=10.5, fontweight="bold", color="#1D4ED8")
        ax.text(C[0] - 0.1, -0.45, "C (?)", fontsize=10.5, fontweight="bold", color="#DC2626")
        ax.set_xlim(-1.0, max(c_side, ax_pt) + 1.0)
        ax.set_ylim(-0.9, ay_pt + 0.9)

    ax.set_title(f"{payload['badge']} — {payload['caption']}", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


# =============================================================================
# 4. CATEGORY 4: physics_motion_circuit (Kinematics v(t)/x(t) & Ohm's Law)
# =============================================================================


_PARALLEL_RESISTOR_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (r1, r2)
    for r1 in range(2, 45)
    for r2 in range(2, 45)
    if (r1 * r2) % (r1 + r2) == 0 or (2 * r1 * r2) % (r1 + r2) == 0
)


def _build_physics_spec(rng: random.Random, idx: int, split_tag: str) -> SampleSpec:
    mode = rng.choice(["kin_vt", "kin_xt", "circuit_series", "circuit_parallel"])
    badge = f"Hình VL-{split_tag.upper()}-{idx:04d}"

    if mode == "kin_vt":
        t1 = rng.choice([2, 3, 4, 5, 6])
        t2 = t1 + rng.choice([2, 3, 4, 5, 6])
        t3 = t2 + rng.choice([2, 3, 4, 5])
        v1 = rng.randint(5, 22)
        v0 = rng.choice([0, 1, 2, 3])
        v2 = rng.choice([0, 1, 2, 3])
        ts = [0, t1, t2, t3]
        vs = [v0, v1, v1, v2]

        ask_what = rng.choice(["distance", "accel"])
        if ask_what == "distance":
            s_total = (
                sp.Rational((v0 + v1) * t1, 2)
                + sp.Integer(v1 * (t2 - t1))
                + sp.Rational((v1 + v2) * (t3 - t2), 2)
            )
            gt = f"{_fmt_num(s_total)} m"
            prompt = f"Quan sát đồ thị vận tốc - thời gian v(t) ở {badge}. Tính tổng quãng đường vật đi được từ t = 0 đến t = {t3} s."
            think = (
                f"Từ đồ thị v(t) ({badge}), quãng đường đi được bằng diện tích hình phẳng dưới đường biểu diễn v(t):\n"
                f"- Giai đoạn 1 (0 đến {t1} s): hình thang (v từ {v0} lên {v1} m/s), S₁ = ({v0} + {v1})·{t1}/2 = {_fmt_num(sp.Rational((v0+v1)*t1, 2))} m.\n"
                f"- Giai đoạn 2 ({t1} đến {t2} s): chuyển động thẳng đều v = {v1} m/s, S₂ = {v1}·({t2}-{t1}) = {v1*(t2-t1)} m.\n"
                f"- Giai đoạn 3 ({t2} đến {t3} s): chậm dần (v từ {v1} xuống {v2} m/s), S₃ = ({v1} + {v2})·{t3-t2}/2 = {_fmt_num(sp.Rational((v1+v2)*(t3-t2), 2))} m.\n"
                f"Tổng quãng đường S = S₁ + S₂ + S₃ = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nTổng quãng đường vật đi được là {gt}.\nĐáp án: {gt}"
        else:
            acc = sp.Rational(v1 - v0, t1)
            gt = f"{_fmt_num(acc)} m/s²"
            prompt = f"Dựa vào đồ thị v(t) trong {badge}, tính gia tốc của vật trong giai đoạn đầu (từ 0 đến {t1} s)."
            think = (
                f"Trong giai đoạn đầu (0 ≤ t ≤ {t1} s) của {badge}, vận tốc tăng đều từ v₀ = {v0} m/s lên v₁ = {v1} m/s.\n"
                f"Gia tốc a = (v₁ - v₀) / Δt = ({v1} - {v0}) / {t1} = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nGia tốc của vật trong giai đoạn đầu là {gt}.\nĐáp án: {gt}"

        payload = {
            "mode": "kin_vt",
            "badge": badge,
            "t": ts,
            "y": vs,
            "xlabel": "Thời gian t (s)",
            "ylabel": "Vận tốc v (m/s)",
            "title": f"{badge}: Đồ thị vận tốc v(t)",
        }
        sig = f"kvt:{ts}:{vs}:{ask_what}"

    elif mode == "kin_xt":
        t1 = rng.choice([2, 3, 4, 5])
        t2 = t1 + rng.choice([2, 3, 4])
        t3 = t2 + rng.choice([2, 4, 5])
        v1 = rng.choice([2, 3, 4, 5, 6])
        v3 = rng.choice([2, 3, 4])
        x0 = rng.choice([0, 5, 10])
        x1 = x0 + v1 * t1
        x2 = x1 + v3 * (t3 - t2)
        ts = [0, t1, t2, t3]
        xs = [x0, x1, x1, x2]
        ask_what = rng.choice(["vel1", "avg_speed"])
        if ask_what == "vel1":
            gt = f"{v1} m/s"
            prompt = f"Quan sát đồ thị tọa độ - thời gian x(t) trong {badge}. Tính vận tốc của vật trong giai đoạn từ t = 0 đến t = {t1} s."
            think = (
                f"Từ {badge}, trong khoảng 0 đến {t1} s, tọa độ tăng đều từ x₀ = {x0} m đến x₁ = {x1} m.\n"
                f"Vận tốc v₁ = (x₁ - x₀) / (t₁ - 0) = ({x1} - {x0}) / {t1} = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nVận tốc của vật trong giai đoạn đầu là {gt}.\nĐáp án: {gt}"
        else:
            v_avg = sp.Rational(x2 - x0, t3)
            gt = f"{_fmt_num(v_avg)} m/s"
            prompt = f"Dựa vào đồ thị x(t) trong {badge}, tính tốc độ trung bình của vật trên cả hành trình từ t = 0 đến t = {t3} s."
            think = (
                f"Từ {badge}, tổng độ dịch chuyển (quãng đường đi theo một chiều) là Δx = {x2} - {x0} = {x2 - x0} m trong thời gian {t3} s.\n"
                f"Tốc độ trung bình v_tb = {x2 - x0} / {t3} = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nTốc độ trung bình trên cả hành trình là {gt}.\nĐáp án: {gt}"

        payload = {
            "mode": "kin_xt",
            "badge": badge,
            "t": ts,
            "y": xs,
            "xlabel": "Thời gian t (s)",
            "ylabel": "Tọa độ x (m)",
            "title": f"{badge}: Đồ thị tọa độ x(t)",
        }
        sig = f"kxt:{ts}:{xs}:{ask_what}"

    elif mode == "circuit_series":
        r1 = rng.randint(2, 24)
        r2 = rng.randint(2, 24)
        r_eq = r1 + r2
        i_val = sp.Rational(rng.choice([1, 2, 3, 4]), rng.choice([1, 2]))
        u_total = int(r_eq * i_val) if (r_eq * i_val).q == 1 else r_eq * 2
        if (r_eq * i_val).q != 1:
            u_total = r_eq * 2
        i_exact = sp.Rational(u_total, r_eq)
        u1 = i_exact * r1

        ask_what = rng.choice(["r_eq", "current", "u1"])
        if ask_what == "r_eq":
            gt = f"{r_eq} Ω"
            prompt = f"Quan sát sơ đồ mạch điện mắc nối tiếp trong {badge}. Tính điện trở tương đương của đoạn mạch."
            think = f"Từ {badge}, hai điện trở R₁ = {r1} Ω và R₂ = {r2} Ω mắc nối tiếp.\nR_tđ = R₁ + R₂ = {r1} + {r2} = {r_eq} Ω."
            resp = f"<think>\n{think}\n</think>\nĐiện trở tương đương của mạch là {gt}.\nĐáp án: {gt}"
        elif ask_what == "current":
            gt = f"{_fmt_num(i_exact)} A"
            prompt = f"Dựa vào sơ đồ mạch nối tiếp ở {badge}, tính cường độ dòng điện I chạy qua mạch chính."
            think = (
                f"Từ {badge}: U = {u_total} V, R₁ = {r1} Ω, R₂ = {r2} Ω mắc nối tiếp.\n"
                f"Điện trở tương đương: R_tđ = {r1} + {r2} = {r_eq} Ω.\n"
                f"Theo định luật Ôm: I = U / R_tđ = {u_total} / {r_eq} = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nCường độ dòng điện trong mạch là {gt}.\nĐáp án: {gt}"
        else:
            gt = f"{_fmt_num(u1)} V"
            prompt = f"Quan sát sơ đồ mạch điện trong {badge}. Tính hiệu điện thế U₁ giữa hai đầu điện trở R₁."
            think = (
                f"Từ {badge}: R₁ = {r1} Ω nối tiếp R₂ = {r2} Ω dưới hiệu điện thế U = {u_total} V.\n"
                f"R_tđ = {r_eq} Ω ⇒ I = U / R_tđ = {u_total} / {r_eq} = {_fmt_num(i_exact)} A.\n"
                f"Hiệu điện thế hai đầu R₁: U₁ = I · R₁ = {_fmt_num(i_exact)} · {r1} = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nHiệu điện thế U₁ là {gt}.\nĐáp án: {gt}"

        payload = {"mode": "circuit_series", "badge": badge, "r1": r1, "r2": r2, "u": u_total}
        sig = f"cser:{r1}:{r2}:{u_total}:{ask_what}"

    else:
        r1, r2 = rng.choice(_PARALLEL_RESISTOR_PAIRS)
        r_eq = sp.Rational(r1 * r2, r1 + r2)
        u_total = rng.choice([12, 24, 36, 48, 60, 72, 90, 120])
        i1 = sp.Rational(u_total, r1)
        i2 = sp.Rational(u_total, r2)
        i_main = i1 + i2

        ask_what = rng.choice(["r_eq", "i_main", "i1"])
        if ask_what == "r_eq":
            gt = f"{_fmt_num(r_eq)} Ω"
            prompt = f"Quan sát sơ đồ mạch điện mắc song song ở {badge}. Tính điện trở tương đương R_tđ của đoạn mạch."
            think = (
                f"Từ {badge}, hai điện trở R₁ = {r1} Ω và R₂ = {r2} Ω mắc song song.\n"
                f"R_tđ = (R₁ · R₂) / (R₁ + R₂) = ({r1} · {r2}) / ({r1} + {r2}) = {r1*r2} / {r1+r2} = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nĐiện trở tương đương là {gt}.\nĐáp án: {gt}"
        elif ask_what == "i_main":
            gt = f"{_fmt_num(i_main)} A"
            prompt = f"Dựa vào sơ đồ mạch mắc song song trong {badge}, tính cường độ dòng điện mạch chính I."
            think = (
                f"Từ {badge}: U = {u_total} V, R₁ = {r1} Ω // R₂ = {r2} Ω.\n"
                f"I₁ = U/R₁ = {u_total}/{r1} = {_fmt_num(i1)} A; I₂ = U/R₂ = {u_total}/{r2} = {_fmt_num(i2)} A.\n"
                f"Cường độ dòng điện mạch chính: I = I₁ + I₂ = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nCường độ dòng điện mạch chính là {gt}.\nĐáp án: {gt}"
        else:
            gt = f"{_fmt_num(i1)} A"
            prompt = f"Quan sát sơ đồ mạch điện song song trong {badge}. Tính cường độ dòng điện I₁ qua điện trở R₁."
            think = (
                f"Vì R₁ // R₂ nên hiệu điện thế hai đầu R₁ bằng U = {u_total} V.\n"
                f"Cường độ dòng điện qua R₁: I₁ = U / R₁ = {u_total} / {r1} = {gt}."
            )
            resp = f"<think>\n{think}\n</think>\nCường độ dòng điện I₁ bằng {gt}.\nĐáp án: {gt}"

        payload = {"mode": "circuit_parallel", "badge": badge, "r1": r1, "r2": r2, "u": u_total}
        sig = f"cpar:{r1}:{r2}:{u_total}:{ask_what}"

    return SampleSpec(
        category="physics_motion_circuit",
        prompt=prompt,
        response=resp,
        ground_truth=gt,
        signature=sig,
        render_payload=payload,
    )


def _render_physics(payload: dict[str, Any], fig: plt.Figure, ax: plt.Axes, out_path: Path) -> None:
    ax.clear()
    mode = payload["mode"]
    if mode in ("kin_vt", "kin_xt"):
        ts, ys = payload["t"], payload["y"]
        ax.plot(ts, ys, color="#1D4ED8", linewidth=2.5, marker="o", markersize=7, markerfacecolor="#DC2626")
        for ti, yi in zip(ts, ys):
            ax.annotate(f"({ti}; {yi})", (ti, yi), textcoords="offset points", xytext=(5, 7), fontsize=9, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6, color="#94A3B8")
        ax.set_xlim(-0.4, max(ts) + 1.0)
        ax.set_ylim(0, max(ys) * 1.25 + 1.5)
        ax.set_xlabel(payload["xlabel"], fontsize=10, fontweight="bold")
        ax.set_ylabel(payload["ylabel"], fontsize=10, fontweight="bold")
        ax.set_title(payload["title"], fontsize=11.5, fontweight="bold", pad=10)
    elif mode == "circuit_series":
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        # Main loop rectangle
        ax.plot([1.5, 8.5, 8.5, 1.5, 1.5], [1.2, 1.2, 4.5, 4.5, 1.2], color="#0F172A", linewidth=2.2)
        # Battery on bottom edge (centered at x=5, y=1.2)
        ax.add_patch(mpatches.Rectangle((4.4, 0.7), 1.2, 1.0, facecolor="white", edgecolor="none", zorder=3))
        ax.plot([4.7, 4.7], [0.65, 1.75], color="#DC2626", linewidth=3.0, zorder=4)
        ax.plot([5.3, 5.3], [0.9, 1.5], color="#0F172A", linewidth=3.0, zorder=4)
        ax.text(4.35, 1.65, "+", fontsize=11, fontweight="bold", color="#DC2626")
        ax.text(5.45, 1.65, "-", fontsize=12, fontweight="bold", color="#0F172A")
        ax.text(5.0, 0.25, f"Nguồn U = {payload['u']} V", ha="center", fontsize=11, fontweight="bold", color="#B91C1C")
        # R1 & R2 boxes on top wire
        for rx, lbl in [(2.6, f"R₁ = {payload['r1']} Ω"), (5.8, f"R₂ = {payload['r2']} Ω")]:
            ax.add_patch(mpatches.Rectangle((rx, 4.15), 1.6, 0.7, facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=2.0, zorder=4))
            ax.text(rx + 0.8, 4.5, lbl, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E3A8A", zorder=5)
        ax.set_title(f"{payload['badge']}: Mạch điện mắc nối tiếp", fontsize=11.5, fontweight="bold", pad=10)
    else:
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.5)
        # Outer loop with source at bottom
        ax.plot([1.5, 8.5, 8.5, 7.2], [1.0, 1.0, 4.0, 4.0], color="#0F172A", linewidth=2.2)
        ax.plot([1.5, 1.5, 2.8], [1.0, 4.0, 4.0], color="#0F172A", linewidth=2.2)
        # Parallel branches between x=2.8 and x=7.2 at y=5.1 and y=2.9
        ax.plot([2.8, 2.8], [2.9, 5.1], color="#0F172A", linewidth=2.2)
        ax.plot([7.2, 7.2], [2.9, 5.1], color="#0F172A", linewidth=2.2)
        ax.plot([2.8, 7.2], [5.1, 5.1], color="#0F172A", linewidth=2.2)
        ax.plot([2.8, 7.2], [2.9, 2.9], color="#0F172A", linewidth=2.2)
        for ry, lbl in [(5.1, f"R₁ = {payload['r1']} Ω"), (2.9, f"R₂ = {payload['r2']} Ω")]:
            ax.add_patch(mpatches.Rectangle((4.1, ry - 0.35), 1.8, 0.7, facecolor="#ECFDF5", edgecolor="#059669", linewidth=2.0, zorder=4))
            ax.text(5.0, ry, lbl, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#065F46", zorder=5)
        ax.add_patch(mpatches.Rectangle((4.4, 0.5), 1.2, 1.0, facecolor="white", edgecolor="none", zorder=3))
        ax.plot([4.7, 4.7], [0.45, 1.55], color="#DC2626", linewidth=3.0, zorder=4)
        ax.plot([5.3, 5.3], [0.7, 1.3], color="#0F172A", linewidth=3.0, zorder=4)
        ax.text(5.0, 0.1, f"Nguồn U = {payload['u']} V", ha="center", fontsize=11, fontweight="bold", color="#B91C1C")
        ax.set_title(f"{payload['badge']}: Mạch điện mắc song song", fontsize=11.5, fontweight="bold", pad=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


# =============================================================================
# 5. CATEGORY 5: vn_geography_chart (Simulated 34-province 2025 charts)
# =============================================================================

_GEO_TOPICS: tuple[tuple[str, str], ...] = (
    ("Sản lượng thủy sản mô phỏng năm 2025", "nghìn tấn"),
    ("Chỉ số sản xuất công nghiệp mô phỏng năm 2025", "điểm"),
    ("Lượng khách du lịch mô phỏng năm 2025", "nghìn lượt"),
    ("Diện tích rừng trồng mới mô phỏng năm 2025", "nghìn ha"),
    ("Doanh thu dịch vụ mô phỏng năm 2025", "nghìn tỉ đồng"),
)


def _build_vn_geography_chart_spec(rng: random.Random, idx: int, split_tag: str) -> SampleSpec:
    chart_type = rng.choice(["bar", "hbar", "line_growth"])
    badge = f"Biểu đồ ĐL-{split_tag.upper()}-{idx:04d}"
    topic, unit = rng.choice(_GEO_TOPICS)

    if chart_type in ("bar", "hbar"):
        n_prov = rng.randint(4, 5)
        provs = rng.sample(VN_34_PROVINCES, n_prov)
        vals = rng.sample(range(25, 185, 5), n_prov)
        max_i = int(np.argmax(vals))
        min_i = int(np.argmin(vals))

        q_type = rng.choice(["lookup", "max", "min", "diff", "sum_two"])
        if q_type == "lookup":
            pick = rng.randrange(n_prov)
            prompt = f"Quan sát {badge} (số liệu giáo dục mô phỏng 34 tỉnh/TP năm 2025). Giá trị của {provs[pick]} là bao nhiêu ({unit})?"
            gt = f"{vals[pick]} {unit}"
            think = f"Đọc cột/thanh tương ứng với {provs[pick]} trên {badge}, nhãn số liệu ghi nhận {vals[pick]} {unit}."
            resp = f"<think>\n{think}\n</think>\nGiá trị của {provs[pick]} là {gt}.\nĐáp án: {gt}"
        elif q_type == "max":
            prompt = f"Dựa vào {badge} (số liệu mô phỏng năm 2025), tỉnh/thành phố nào đạt giá trị cao nhất?"
            gt = provs[max_i]
            think = (
                f"So sánh các giá trị trên {badge}:\n"
                + ", ".join(f"{p}: {v} {unit}" for p, v in zip(provs, vals))
                + f".\nGiá trị lớn nhất là {vals[max_i]} {unit}, thuộc về {provs[max_i]}."
            )
            resp = f"<think>\n{think}\n</think>\nĐịa phương đạt giá trị cao nhất là {gt}.\nĐáp án: {gt}"
        elif q_type == "min":
            prompt = f"Dựa vào {badge} (số liệu mô phỏng năm 2025), tỉnh/thành phố nào có giá trị thấp nhất?"
            gt = provs[min_i]
            think = (
                f"So sánh các giá trị trên {badge}:\n"
                + ", ".join(f"{p}: {v} {unit}" for p, v in zip(provs, vals))
                + f".\nGiá trị nhỏ nhất là {vals[min_i]} {unit}, thuộc về {provs[min_i]}."
            )
            resp = f"<think>\n{think}\n</think>\nĐịa phương có giá trị thấp nhất là {gt}.\nĐáp án: {gt}"
        elif q_type == "diff":
            diff = vals[max_i] - vals[min_i]
            prompt = f"Quan sát {badge} (năm 2025). Tính mức chênh lệch giữa địa phương cao nhất và địa phương thấp nhất."
            gt = f"{diff} {unit}"
            think = (
                f"Trên {badge}, địa phương cao nhất là {provs[max_i]} ({vals[max_i]} {unit}) "
                f"và thấp nhất là {provs[min_i]} ({vals[min_i]} {unit}).\n"
                f"Chênh lệch = {vals[max_i]} - {vals[min_i]} = {diff} {unit}."
            )
            resp = f"<think>\n{think}\n</think>\nMức chênh lệch là {gt}.\nĐáp án: {gt}"
        else:
            p1, p2 = rng.sample(range(n_prov), 2)
            total = vals[p1] + vals[p2]
            prompt = f"Quan sát {badge} (năm 2025). Tính tổng giá trị của {provs[p1]} và {provs[p2]}."
            gt = f"{total} {unit}"
            think = (
                f"Từ {badge}: {provs[p1]} = {vals[p1]} {unit}; {provs[p2]} = {vals[p2]} {unit}.\n"
                f"Tổng giá trị = {vals[p1]} + {vals[p2]} = {total} {unit}."
            )
            resp = f"<think>\n{think}\n</think>\nTổng giá trị của hai địa phương là {gt}.\nĐáp án: {gt}"

        payload = {
            "chart_type": chart_type,
            "badge": badge,
            "title": f"{badge}: {topic}\n(Biểu đồ giáo dục mô phỏng — 34 tỉnh/TP, NQ 202/2025/QH15)",
            "labels": provs,
            "values": vals,
            "unit": unit,
        }
        sig = f"geo_b:{chart_type}:{provs}:{vals}:{q_type}"

    else:
        prov = rng.choice(VN_34_PROVINCES)
        quarters = ["Quý I/2025", "Quý II/2025", "Quý III/2025", "Quý IV/2025"]
        base = rng.choice([40, 50, 60, 80, 100, 120])
        pct = rng.choice([10, 15, 20, 25, 30, 40, 50])
        q1 = base
        q2 = base + rng.choice([5, 10])
        q3 = q2 + rng.choice([5, 10])
        q4 = (base * (100 + pct)) // 100
        vals = [q1, q2, q3, q4]
        prompt = f"Quan sát biểu đồ đường {badge} của {prov} trong năm 2025. Tính tỉ lệ tăng trưởng (%) từ Quý I/2025 đến Quý IV/2025."
        gt = f"{pct}%"
        think = (
            f"Từ {badge} ({prov}, số liệu mô phỏng năm 2025):\n"
            f"- Quý I/2025: {q1} {unit}.\n"
            f"- Quý IV/2025: {q4} {unit}.\n"
            f"Tỉ lệ tăng trưởng = (({q4} - {q1}) / {q1}) × 100% = ({q4 - q1} / {q1}) × 100% = {pct}%."
        )
        resp = f"<think>\n{think}\n</think>\nTỉ lệ tăng trưởng từ Quý I/2025 đến Quý IV/2025 là {gt}.\nĐáp án: {gt}"
        payload = {
            "chart_type": "line_growth",
            "badge": badge,
            "title": f"{badge}: Diễn biến mô phỏng tại {prov} (2025)\n(Biểu đồ giáo dục mô phỏng — 34 tỉnh/TP, NQ 202/2025/QH15)",
            "labels": quarters,
            "values": vals,
            "unit": unit,
        }
        sig = f"geo_l:{prov}:{vals}"

    return SampleSpec(
        category="vn_geography_chart",
        prompt=prompt,
        response=resp,
        ground_truth=gt,
        signature=sig,
        render_payload=payload,
    )


def _render_vn_geography_chart(payload: dict[str, Any], fig: plt.Figure, ax: plt.Axes, out_path: Path) -> None:
    ax.clear()
    ct = payload["chart_type"]
    labels = payload["labels"]
    vals = payload["values"]
    unit = payload["unit"]
    palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626"]

    if ct == "bar":
        bars = ax.bar(labels, vals, color=palette[: len(labels)], width=0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.025, str(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.set_ylabel(f"Đơn vị: {unit}", fontsize=9.5)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.tick_params(axis="x", labelsize=8.8)
    elif ct == "hbar":
        bars = ax.barh(labels, vals, color=palette[: len(labels)], height=0.55)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, str(v), va="center", ha="left", fontsize=9.5, fontweight="bold")
        ax.set_xlabel(f"Đơn vị: {unit}", fontsize=9.5)
        ax.set_xlim(0, max(vals) * 1.18)
        ax.tick_params(axis="y", labelsize=9)
    else:
        ax.plot(labels, vals, color="#0284C7", linewidth=2.5, marker="o", markersize=8, markerfacecolor="#EA580C")
        for lbl, v in zip(labels, vals):
            ax.annotate(str(v), (lbl, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5, fontweight="bold")
        ax.set_ylabel(f"Đơn vị: {unit}", fontsize=9.5)
        ax.set_ylim(min(vals) * 0.75, max(vals) * 1.18)

    ax.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_title(payload["title"], fontsize=10.0, fontweight="bold", color="#0F172A", pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


# =============================================================================
# 6. CATEGORY 6: exam_photo_ocr_solve (Realistic photographed Vietnamese exam)
# =============================================================================


def _build_exam_photo_spec(rng: random.Random, idx: int, split_tag: str) -> SampleSpec:
    x, y = sp.symbols("x y", real=True)
    subtype = rng.choice(["quad_eq", "linear_sys", "radical_eq", "fraction_eq", "word_algebra"])
    exam_code = f"VME-{split_tag.upper()}-{idx:04d}"

    if subtype == "quad_eq":
        r1 = rng.randint(-8, 5)
        r2 = rng.randint(r1 + 1, 9)
        a = rng.choice([1, 2, 3])
        expr = sp.expand(a * (x - r1) * (x - r2))
        b = int(expr.coeff(x, 1))
        c = int(expr.coeff(x, 0))
        sols = sorted(sp.solve(expr, x))
        assert sols == [r1, r2]
        eq_txt = f"{_fmt_poly_quad(a, b, c)} = 0"
        ask_type = rng.choice(["roots", "sum_sq"])
        if ask_type == "roots":
            prob_lines = [
                f"Câu 1 (2,0 điểm): Giải phương trình bậc hai sau trên tập số thực:",
                f"    {eq_txt}",
            ]
            ocr_text = f"Giải phương trình bậc hai: {eq_txt}"
            gt = f"x = {r1} hoặc x = {r2}"
            disc = b * b - 4 * a * c
            think = (
                f"Đọc đề bài từ ảnh ({exam_code}): {ocr_text}.\n"
                f"Giải chi tiết:\n"
                f"- Tính biệt thức Δ = b² - 4ac = ({b})² - 4·({a})·({c}) = {disc} > 0.\n"
                f"- √Δ = {int(sp.sqrt(disc))}.\n"
                f"- Nghiệm của phương trình: x₁ = {r1}, x₂ = {r2}."
            )
            resp = f"<think>\n{think}\n</think>\nPhương trình có hai nghiệm phân biệt: {gt}.\nĐáp án: {gt}"
        else:
            s_sq = r1**2 + r2**2
            prob_lines = [
                f"Câu 1 (2,0 điểm): Gọi x₁, x₂ là hai nghiệm của phương trình:",
                f"    {eq_txt}",
                f"Tính giá trị biểu thức A = x₁² + x₂².",
            ]
            ocr_text = f"Gọi x₁, x₂ là hai nghiệm của {eq_txt}. Tính A = x₁² + x₂²."
            gt = str(s_sq)
            s_v = sp.Rational(-b, a)
            p_v = sp.Rational(c, a)
            think = (
                f"Đọc đề bài từ ảnh ({exam_code}): {ocr_text}\n"
                f"Giải chi tiết:\n"
                f"- Δ = {b*b - 4*a*c} > 0 nên phương trình có 2 nghiệm phân biệt x₁, x₂.\n"
                f"- Theo hệ thức Vi-ét: x₁ + x₂ = {_fmt_num(s_v)}, x₁·x₂ = {_fmt_num(p_v)}.\n"
                f"- Ta có A = x₁² + x₂² = (x₁ + x₂)² - 2x₁x₂ = ({_fmt_num(s_v)})² - 2·({_fmt_num(p_v)}) = {s_sq}."
            )
            resp = f"<think>\n{think}\n</think>\nGiá trị biểu thức A = {gt}.\nĐáp án: {gt}"

        payload = {"exam_code": exam_code, "subtype": subtype, "lines": prob_lines}
        sig = f"ex_q:{a}:{b}:{c}:{ask_type}"

    elif subtype == "linear_sys":
        x0 = rng.randint(-4, 5)
        y0 = rng.randint(-4, 5)
        a1 = rng.choice([1, 2, 3])
        b1 = rng.choice([-2, -1, 1, 2])
        a2 = rng.choice([1, 2, -1])
        b2 = rng.choice([1, 2, 3])
        while a1 * b2 - a2 * b1 == 0:
            b2 += 1
        c1 = a1 * x0 + b1 * y0
        c2 = a2 * x0 + b2 * y0
        sol = sp.solve([a1 * x + b1 * y - c1, a2 * x + b2 * y - c2], (x, y))
        assert int(sol[x]) == x0 and int(sol[y]) == y0

        eq1 = f"{_fmt_linear(a1, 0).replace('x', '')}x {'+' if b1 > 0 else '-'} {'' if abs(b1)==1 else abs(b1)}y = {c1}".replace("1x", "x")
        eq2 = f"{_fmt_linear(a2, 0).replace('x', '')}x {'+' if b2 > 0 else '-'} {'' if abs(b2)==1 else abs(b2)}y = {c2}".replace("1x", "x")
        # Clean formatting using helper
        def _fmt_xy(ca: int, cb: int, cc: int) -> str:
            sx = "x" if ca == 1 else ("-x" if ca == -1 else f"{ca}x")
            sign = "+" if cb > 0 else "-"
            sy = "y" if abs(cb) == 1 else f"{abs(cb)}y"
            return f"{sx} {sign} {sy} = {cc}"

        eq1 = _fmt_xy(a1, b1, c1)
        eq2 = _fmt_xy(a2, b2, c2)
        prob_lines = [
            "Câu 2 (2,0 điểm): Giải hệ phương trình bậc nhất hai ẩn sau:",
        ]
        ocr_text = f"Giải hệ phương trình: {{ {eq1} ; {eq2} }}"
        gt = f"(x; y) = ({x0}; {y0})"
        think = (
            f"Đọc đề bài từ ảnh ({exam_code}): {ocr_text}.\n"
            f"Giải chi tiết bằng phương pháp thế / cộng đại số:\n"
            f"- Từ hệ phương trình: (1) {eq1} và (2) {eq2}.\n"
            f"- Giải ra ta được x = {x0}, thay vào (1) thu được y = {y0}.\n"
            f"- Thử lại: {a1}·({x0}) + ({b1})·({y0}) = {c1}; {a2}·({x0}) + ({b2})·({y0}) = {c2} (đúng)."
        )
        resp = f"<think>\n{think}\n</think>\nHệ phương trình có nghiệm duy nhất {gt}.\nĐáp án: {gt}"
        payload = {"exam_code": exam_code, "subtype": "linear_sys", "lines": prob_lines, "sys_eqs": [eq1, eq2]}
        sig = f"ex_sys:{a1}:{b1}:{c1}:{a2}:{b2}:{c2}"

    elif subtype == "radical_eq":
        k = rng.randint(2, 12)
        a = rng.choice([1, 2, 3, 4])
        x0 = rng.randint(1, 14)
        b = k * k - a * x0
        sol = sp.solve(sp.sqrt(a * x + b) - k, x)
        assert len(sol) == 1 and int(sol[0]) == x0
        inside = f"{'' if a == 1 else a}x {'+' if b >= 0 else '-'} {abs(b)}" if b != 0 else f"{'' if a == 1 else a}x"
        prob_lines = [
            "Câu 3 (1,5 điểm): Tìm x biết phương trình chứa căn thức:",
            f"    √({inside}) = {k}",
        ]
        ocr_text = f"Tìm x biết √({inside}) = {k}"
        gt = f"x = {x0}"
        think = (
            f"Đọc đề bài từ ảnh ({exam_code}): {ocr_text}.\n"
            f"Giải chi tiết:\n"
            f"- Điều kiện xác định: {inside} ≥ 0.\n"
            f"- Bình phương hai vế (do {k} > 0): {inside} = {k}² = {k*k}.\n"
            f"- Suy ra {a}x = {k*k - b} ⇔ x = {x0} (thỏa mãn điều kiện)."
        )
        resp = f"<think>\n{think}\n</think>\nNghiệm của phương trình là {gt}.\nĐáp án: {gt}"
        payload = {"exam_code": exam_code, "subtype": subtype, "lines": prob_lines}
        sig = f"ex_rad:{a}:{b}:{k}"

    elif subtype == "fraction_eq":
        # Drawn with genuine 2D fraction bars! (x + p)/d1 + (x + q)/d2 = rhs
        d1 = rng.choice([2, 3, 4, 5])
        d2 = rng.choice([2, 3, 4, 5, 6])
        x0 = rng.randint(-4, 7)
        k1 = rng.randint(-2, 3)
        k2 = rng.randint(-2, 3)
        p = k1 * d1 - x0
        q = k2 * d2 - x0
        if d1 == d2:
            off = rng.randint(1, d1 - 1)
            p += off
            q += d1 - off
        rhs_val = sp.Rational(x0 + p, d1) + sp.Rational(x0 + q, d2)
        assert rhs_val.q == 1
        rhs = int(rhs_val)
        assert sp.solve(sp.Rational(1, d1) * (x + p) + sp.Rational(1, d2) * (x + q) - rhs, x) == [x0]

        n1 = f"x + {p}" if p > 0 else ("x" if p == 0 else f"x - {abs(p)}")
        n2 = f"x + {q}" if q > 0 else ("x" if q == 0 else f"x - {abs(q)}")
        prob_lines = ["Câu 4 (1,5 điểm): Giải phương trình phân số sau:"]
        ocr_text = f"Giải phương trình: ({n1})/{d1} + ({n2})/{d2} = {rhs}"
        gt = f"x = {x0}"
        lcm = int(sp.ilcm(d1, d2))
        m1, m2 = lcm // d1, lcm // d2
        think = (
            f"Đọc đề bài từ ảnh ({exam_code}): {ocr_text}.\n"
            f"Giải chi tiết:\n"
            f"- Quy đồng mẫu chung là {lcm}:\n"
            f"  {m1}({n1}) + {m2}({n2}) = {rhs * lcm}.\n"
            f"- Khai triển: {m1 + m2}x + ({m1*p + m2*q}) = {rhs * lcm}.\n"
            f"- Suy ra {m1 + m2}x = {rhs * lcm - (m1*p + m2*q)} ⇔ x = {x0}."
        )
        resp = f"<think>\n{think}\n</think>\nNghiệm của phương trình là {gt}.\nĐáp án: {gt}"
        payload = {
            "exam_code": exam_code,
            "subtype": "fraction_eq",
            "lines": prob_lines,
            "frac": {"n1": n1, "d1": str(d1), "n2": n2, "d2": str(d2), "rhs": str(rhs)},
        }
        sig = f"ex_frac:{d1}:{d2}:{p}:{q}:{rhs}"

    else:
        # Word problem: rectangle perimeter & side difference
        width = rng.randint(5, 34)
        diff = rng.randint(2, 24)
        length = width + diff
        perim = 2 * (length + width)
        area = length * width
        prob_lines = [
            "Câu 5 (2,0 điểm): Một mảnh vườn hình chữ nhật có chu vi",
            f"bằng {perim} m. Biết chiều dài hơn chiều rộng {diff} m.",
            "Tính diện tích của mảnh vườn hình chữ nhật đó (m²).",
        ]
        ocr_text = f"Hình chữ nhật chu vi {perim} m, chiều dài hơn chiều rộng {diff} m. Tính diện tích."
        gt = f"{area} m²"
        think = (
            f"Đọc đề bài từ ảnh ({exam_code}): {ocr_text}\n"
            f"Giải chi tiết:\n"
            f"- Nửa chu vi hình chữ nhật là: {perim} / 2 = {length + width} m.\n"
            f"- Gọi chiều rộng là x (m) (x > 0), chiều dài là x + {diff} (m).\n"
            f"- Ta có: x + (x + {diff}) = {length + width} ⇔ 2x = {2 * width} ⇔ x = {width} m.\n"
            f"- Chiều dài là {width} + {diff} = {length} m.\n"
            f"- Diện tích mảnh vườn: S = {length} · {width} = {area} m²."
        )
        resp = f"<think>\n{think}\n</think>\nDiện tích mảnh vườn là {gt}.\nĐáp án: {gt}"
        payload = {"exam_code": exam_code, "subtype": subtype, "lines": prob_lines}
        sig = f"ex_word:{width}:{diff}"

    prompt = rng.choice(
        [
            f"Hãy đọc đề bài trong ảnh chụp phiếu kiểm tra ({exam_code}) và giải chi tiết.",
            f"Quan sát ảnh chụp đề thi Toán {exam_code}: chép lại đề bài và trình bày lời giải từng bước.",
            f"Đọc nội dung toán học trong ảnh đề kiểm tra {exam_code} rồi tìm đáp án chính xác.",
        ]
    )
    return SampleSpec(
        category="exam_photo_ocr_solve",
        prompt=prompt,
        response=resp,
        ground_truth=gt,
        signature=sig,
        render_payload=payload,
    )


def _render_exam_photo(payload: dict[str, Any], out_path: Path, font_path: str, seed_int: int) -> None:
    rng = random.Random(seed_int)
    W, H = 768, 576
    paper_tones = [(248, 246, 238), (244, 241, 231), (244, 247, 250), (241, 238, 229)]
    paper_rgb = rng.choice(paper_tones)
    desk_rgb = (203, 213, 225)

    img = Image.new("RGB", (W, H), paper_rgb)
    draw = ImageDraw.Draw(img)

    # Optional faint ruled lines for realism
    if rng.choice([True, False]):
        for ly in range(130, H - 30, 36):
            draw.line([(36, ly), (W - 36, ly)], fill=(224, 226, 230), width=1)

    hdr_font = ImageFont.truetype(font_path, 20)
    sub_font = ImageFont.truetype(font_path, 16)
    body_font = ImageFont.truetype(font_path, 22)
    math_font = ImageFont.truetype(font_path, 26)

    ink = (25, 30, 42)
    draw.text((48, 34), "SỞ GD&ĐT (MÔ PHỎNG) — ĐỀ KIỂM TRA MÔN TOÁN", fill=ink, font=hdr_font)
    draw.text((48, 66), f"Mã đề: {payload['exam_code']}    |    Thời gian làm bài: 45 phút", fill=(55, 65, 81), font=sub_font)
    draw.line([(48, 98), (W - 48, 98)], fill=(71, 85, 105), width=2)

    y_cur = 132
    for line in payload["lines"]:
        draw.text((48, y_cur), line, fill=ink, font=body_font)
        y_cur += 44

    if payload["subtype"] == "linear_sys":
        eq1, eq2 = payload["sys_eqs"]
        bx, by = 110, y_cur + 12
        # Draw crisp curly-like system brace
        draw.line([(bx + 12, by - 4), (bx, by + 6), (bx, by + 34), (bx - 10, by + 42), (bx, by + 50), (bx, by + 78), (bx + 12, by + 88)], fill=ink, width=3)
        draw.text((bx + 26, by + 4), eq1, fill=ink, font=math_font)
        draw.text((bx + 26, by + 48), eq2, fill=ink, font=math_font)

    elif payload["subtype"] == "fraction_eq":
        f = payload["frac"]
        fx = 96
        fy = y_cur + 18
        for idx_f, (num, den) in enumerate([(f["n1"], f["d1"]), (f["n2"], f["d2"])]):
            nw = draw.textlength(num, font=math_font)
            dw = draw.textlength(den, font=math_font)
            bw = max(nw, dw) + 18
            draw.text((fx + (bw - nw) / 2, fy), num, fill=ink, font=math_font)
            draw.line([(fx, fy + 34), (fx + bw, fy + 34)], fill=ink, width=2)
            draw.text((fx + (bw - dw) / 2, fy + 40), den, fill=ink, font=math_font)
            fx += bw + 14
            if idx_f == 0:
                draw.text((fx, fy + 16), "+", fill=ink, font=math_font)
                fx += 30
        draw.text((fx, fy + 16), f"= {f['rhs']}", fill=ink, font=math_font)

    # Photographed-paper realism: subtle tilt (-2°..+2°), mild lighting gradient, light sensor noise
    angle = rng.uniform(-2.0, 2.0)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=desk_rgb)

    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    cx = rng.uniform(0.25, 0.75) * W
    cy = rng.uniform(0.25, 0.75) * H
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / math.hypot(W, H)
    illum = np.clip(1.03 - 0.16 * dist, 0.85, 1.04)[:, :, None]
    noise_rng = np.random.default_rng(seed_int)
    noise = noise_rng.normal(0.0, 2.8, size=arr.shape).astype(np.float32)
    arr = np.clip(arr * illum + noise, 0, 255).astype(np.uint8)
    final_img = Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.25))
    final_img.save(out_path, format="PNG", optimize=False)


# =============================================================================
# Worker & Orchestrator
# =============================================================================

_WORKER_FONT_PATH: str = ""
_WORKER_FIG: plt.Figure | None = None
_WORKER_AX: plt.Axes | None = None


def _init_worker(font_path: str) -> None:
    global _WORKER_FONT_PATH, _WORKER_FIG, _WORKER_AX
    _WORKER_FONT_PATH = font_path
    configure_matplotlib_font(font_path)
    _WORKER_FIG, _WORKER_AX = plt.subplots(figsize=(6.4, 4.8), dpi=120)


def _render_task(task: tuple[dict[str, Any], str, str, int]) -> str:
    payload, category, out_str, seed_int = task
    out_path = Path(out_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if category == "spatial_color_grid":
        _render_spatial_color_grid(payload, out_path, _WORKER_FONT_PATH)
    elif category == "function_graph":
        assert _WORKER_FIG is not None and _WORKER_AX is not None
        _render_function_graph(payload, _WORKER_FIG, _WORKER_AX, out_path)
    elif category == "plane_geometry":
        assert _WORKER_FIG is not None and _WORKER_AX is not None
        _render_plane_geometry(payload, _WORKER_FIG, _WORKER_AX, out_path)
    elif category == "physics_motion_circuit":
        assert _WORKER_FIG is not None and _WORKER_AX is not None
        _render_physics(payload, _WORKER_FIG, _WORKER_AX, out_path)
    elif category == "vn_geography_chart":
        assert _WORKER_FIG is not None and _WORKER_AX is not None
        _render_vn_geography_chart(payload, _WORKER_FIG, _WORKER_AX, out_path)
    elif category == "exam_photo_ocr_solve":
        _render_exam_photo(payload, out_path, _WORKER_FONT_PATH, seed_int)
    else:
        raise ValueError(f"Unknown category: {category}")
    return out_str


def _build_spec_for_category(category: str, rng: random.Random, idx: int, split_tag: str) -> SampleSpec:
    if category == "spatial_color_grid":
        return _build_spatial_color_grid_spec(rng, idx, split_tag)
    if category == "function_graph":
        return _build_function_graph_spec(rng, idx, split_tag)
    if category == "plane_geometry":
        return _build_plane_geometry_spec(rng, idx, split_tag)
    if category == "physics_motion_circuit":
        return _build_physics_spec(rng, idx, split_tag)
    if category == "vn_geography_chart":
        return _build_vn_geography_chart_spec(rng, idx, split_tag)
    if category == "exam_photo_ocr_solve":
        return _build_exam_photo_spec(rng, idx, split_tag)
    raise ValueError(f"Unknown category: {category}")


def _allocate_category_counts(total: int) -> dict[str, int]:
    base, rem = divmod(total, len(CATEGORIES))
    return {cat: base + (1 if i < rem else 0) for i, cat in enumerate(CATEGORIES)}


def generate_split(
    *,
    out_dir: Path,
    jsonl_name: str,
    split_tag: str,
    seed: int,
    total_count: int,
    font_path: str,
    blocked_prompt_hashes: set[str],
    blocked_signatures: set[str],
    workers: int = 8,
) -> dict[str, Any]:
    """Generate a deduplicated vision split (images + JSONL) and return generation stats."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts_target = _allocate_category_counts(total_count)

    records: list[dict[str, Any]] = []
    render_tasks: list[tuple[dict[str, Any], str, str, int]] = []
    category_counts: dict[str, int] = {cat: 0 for cat in CATEGORIES}

    global_idx = 0
    for cat in CATEGORIES:
        target = counts_target[cat]
        cat_dir = out_dir / "images" / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        for local_i in range(1, target + 1):
            global_idx += 1
            for attempt in range(1000):
                spec = _build_spec_for_category(cat, rng, local_i, split_tag)
                p_hash = normalize_prompt_hash(spec.prompt)
                sig_hash = hashlib.sha256(spec.signature.encode("utf-8")).hexdigest()
                if p_hash not in blocked_prompt_hashes and sig_hash not in blocked_signatures:
                    blocked_prompt_hashes.add(p_hash)
                    blocked_signatures.add(sig_hash)
                    break
            else:
                raise RuntimeError(f"Deduplication exhausted after 250 attempts for {cat} #{local_i}")

            # Verify zero CJK leakage at generation time
            assert not _CJK_RE.search(spec.prompt), f"CJK leaked in prompt: {spec.prompt}"
            assert not _CJK_RE.search(spec.response), f"CJK leaked in response: {spec.response}"

            rec_id = f"vme11_vis_{split_tag}_{global_idx:05d}"
            img_abs = cat_dir / f"{rec_id}.png"
            try:
                img_rel = str(img_abs.relative_to(REPO_ROOT))
            except ValueError:
                img_rel = str(img_abs)

            records.append(
                {
                    "id": rec_id,
                    "category": cat,
                    "image_path": img_rel,
                    "prompt": spec.prompt,
                    "response": spec.response,
                    "ground_truth": spec.ground_truth,
                    "output_mode": "tutor",
                    "license": "Apache-2.0",
                }
            )
            render_tasks.append((spec.render_payload, cat, str(img_abs), seed * 10000 + global_idx))
            category_counts[cat] += 1

    # Render images cleanly in parallel (or single-process if workers <= 1)
    if workers > 1 and len(render_tasks) > 10:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(font_path,)) as pool:
            for _ in pool.imap_unordered(_render_task, render_tasks, chunksize=24):
                pass
    else:
        _init_worker(font_path)
        for t in render_tasks:
            _render_task(t)
        if _WORKER_FIG is not None:
            plt.close(_WORKER_FIG)

    jsonl_path = out_dir / jsonl_name
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "split": split_tag,
        "seed": seed,
        "total": len(records),
        "category_counts": category_counts,
        "jsonl_path": str(jsonl_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VME-1.1 Synthetic Vietnamese STEM Vision Dataset & Eval.")
    parser.add_argument("--train-dir", type=Path, default=REPO_ROOT / "data" / "vme11_vision_train")
    parser.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "eval" / "vn_stem_vision_eval")
    parser.add_argument("--train-count", type=int, default=3500)
    parser.add_argument("--eval-count", type=int, default=180)
    parser.add_argument("--train-seed", type=int, default=202601)
    parser.add_argument("--eval-seed", type=int, default=202699)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    t0 = time.perf_counter()
    font_path = resolve_vietnamese_font()
    print(f"Using Vietnamese-verified font: {font_path}")

    blocked_prompts: set[str] = set()
    blocked_sigs: set[str] = set()

    # Generate held-out eval first with its exact seed=202699, then block all eval hashes from train
    eval_stats = generate_split(
        out_dir=args.eval_dir,
        jsonl_name="eval.jsonl",
        split_tag="eval",
        seed=args.eval_seed,
        total_count=args.eval_count,
        font_path=font_path,
        blocked_prompt_hashes=blocked_prompts,
        blocked_signatures=blocked_sigs,
        workers=args.workers,
    )
    train_stats = generate_split(
        out_dir=args.train_dir,
        jsonl_name="train.jsonl",
        split_tag="train",
        seed=args.train_seed,
        total_count=args.train_count,
        font_path=font_path,
        blocked_prompt_hashes=blocked_prompts,
        blocked_signatures=blocked_sigs,
        workers=args.workers,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "font_used": font_path,
        "elapsed_seconds": round(elapsed, 2),
        "eval": eval_stats,
        "train": train_stats,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
