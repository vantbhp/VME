"""Pure-Python Publication-Grade SVG Chart Generator for VME-1.0 Ablations & Stage Gates.

Reads REAL JSON reports emitted by `eval/ablation_pass1_vs_pass2.py` and
`eval/run_stage_gate.py` (never hardcodes or fabricates benchmark numbers) and
generates three standalone, valid XML SVG figures:
  - `fig1_pareto_vmlu_vmmu.svg`: Base vs Pass 1 vs Pass 2 vs Adaptive Gate (25-30%)
  - `fig2_pass2_error_correction.svg`: Fixed by Pass 2 vs Broken by Pass 2 + Net Gain %
  - `fig3_vn_sovereignty_eval.svg`: Sovereignty, Admin 2025, RAG Refusal, CJK Cleanliness

Zero mandatory third-party plotting dependencies (pure Python stdlib SVG).
Optional PNG rendering via `matplotlib` if installed and `--export-png` is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text

_FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
_COLOR_BG = "#FFFFFF"
_COLOR_PANEL = "#F8FAFC"
_COLOR_BORDER = "#CBD5E1"
_COLOR_GRID = "#E2E8F0"
_COLOR_TEXT = "#0F172A"
_COLOR_MUTED = "#475569"
_COLOR_BLUE = "#1D4ED8"
_COLOR_TEAL = "#0F766E"
_COLOR_AMBER = "#B45309"
_COLOR_RED = "#B91C1C"
_COLOR_GREEN = "#15803D"


def _to_pct(val: float) -> float:
    return val * 100.0 if 0.0 <= val <= 1.0 else val


def _load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Required report JSON does not exist: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_stage_metrics(raw: dict[str, Any], label: str) -> dict[str, Any]:
    metrics = raw.get("metrics", raw)
    if "vmlu_accuracy" not in metrics or "vmmu_accuracy" not in metrics:
        raise ValueError(
            f"Report for '{label}' is missing required `vmlu_accuracy` / `vmmu_accuracy` fields."
        )
    return metrics


def load_pareto_series(
    *,
    base_report: str | Path,
    pass1_report: str | Path,
    pass2_report: str | Path,
    adaptive_report: str | Path,
) -> list[dict[str, Any]]:
    """Load real VMLU/VMMU and Pass-2 routing metrics for all 4 model configurations."""
    specs = [
        ("Base (Gemma-4-12B)", base_report, 0.0),
        ("Pass 1 (System 1)", pass1_report, 0.0),
        ("Pass 2 (System 2)", pass2_report, 100.0),
        ("Adaptive Gate", adaptive_report, None),
    ]
    points: list[dict[str, Any]] = []
    for label, path, default_route_pct in specs:
        raw = _load_json(path)
        m = _extract_stage_metrics(raw, label)
        vmlu_pct = _to_pct(float(m["vmlu_accuracy"]))
        vmmu_pct = _to_pct(float(m["vmmu_accuracy"]))
        if default_route_pct is None:
            if m.get("pass2_routing_rate") is None:
                raise ValueError(
                    "Adaptive Gate report must supply real `pass2_routing_rate` (never fabricated)."
                )
            route_pct = _to_pct(float(m["pass2_routing_rate"]))
        else:
            route_pct = default_route_pct
        points.append(
            {
                "label": label,
                "vmlu_pct": round(vmlu_pct, 2),
                "vmmu_pct": round(vmmu_pct, 2),
                "mean_pct": round(0.5 * (vmlu_pct + vmmu_pct), 2),
                "pass2_rate_pct": round(route_pct, 2),
            }
        )
    return points


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'  <rect width="{width}" height="{height}" fill="{_COLOR_BG}"/>',
        f'  <text x="36" y="38" font-family="{escape(_FONT_SANS)}" font-size="18" '
        f'font-weight="700" fill="{_COLOR_TEXT}">{escape(title)}</text>',
        f'  <text x="36" y="60" font-family="{escape(_FONT_SANS)}" font-size="12" '
        f'fill="{_COLOR_MUTED}">{escape(subtitle)}</text>',
    ]


def _y_ticks_grid(
    x0: float,
    y0: float,
    plot_w: float,
    plot_h: float,
    y_min: float,
    y_max: float,
    steps: int = 5,
    suffix: str = "%",
) -> list[str]:
    lines: list[str] = []
    for i in range(steps + 1):
        frac = i / steps
        val = y_min + frac * (y_max - y_min)
        y = y0 + plot_h - frac * plot_h
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0 + plot_w:.1f}" y2="{y:.1f}" '
            f'stroke="{_COLOR_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x0 - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="{escape(_FONT_SANS)}" font-size="11" fill="{_COLOR_MUTED}">'
            f'{val:.0f}{escape(suffix)}</text>'
        )
    return lines


def plot_fig1_pareto_vmlu_vmmu(
    series: list[dict[str, Any]],
    out_svg_path: str | Path,
) -> Path:
    """Generate `fig1_pareto_vmlu_vmmu.svg` from real Base/Pass1/Pass2/Adaptive metrics."""
    if len(series) != 4:
        raise ValueError(f"Expected 4 model configurations for Fig 1, got {len(series)}.")

    w, h = 980, 460
    svg = _svg_header(
        w,
        h,
        "VME-1.0 Performance & Adaptive Compute Pareto Frontier",
        "VMLU & VMMU Accuracy (%) across Base, System 1 (Pass 1), System 2 (Pass 2), and Adaptive Gate",
    )

    # Left panel: Grouped Bar Chart (VMLU vs VMMU)
    lx0, ly0, lw, lh = 72.0, 105.0, 440.0, 275.0
    svg.append(
        f'  <rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="{_COLOR_PANEL}" '
        f'stroke="{_COLOR_BORDER}" stroke-width="1" rx="4"/>'
    )
    svg.extend(_y_ticks_grid(lx0, ly0, lw, lh, 0.0, 100.0, steps=5, suffix="%"))

    # Legend for Left Panel
    svg.append(f'  <rect x="{lx0 + 12}" y="{ly0 - 24}" width="12" height="12" fill="{_COLOR_BLUE}" rx="2"/>')
    svg.append(
        f'  <text x="{lx0 + 30}" y="{ly0 - 14}" font-family="{escape(_FONT_SANS)}" '
        f'font-size="11" font-weight="600" fill="{_COLOR_TEXT}">VMLU (%)</text>'
    )
    svg.append(f'  <rect x="{lx0 + 112}" y="{ly0 - 24}" width="12" height="12" fill="{_COLOR_TEAL}" rx="2"/>')
    svg.append(
        f'  <text x="{lx0 + 130}" y="{ly0 - 14}" font-family="{escape(_FONT_SANS)}" '
        f'font-size="11" font-weight="600" fill="{_COLOR_TEXT}">VMMU (%)</text>'
    )

    group_w = lw / len(series)
    bar_w = 32.0
    for idx, pt in enumerate(series):
        cx = lx0 + (idx + 0.5) * group_w
        vmlu_h = max(0.0, min(100.0, pt["vmlu_pct"])) / 100.0 * lh
        vmmu_h = max(0.0, min(100.0, pt["vmmu_pct"])) / 100.0 * lh

        bx1 = cx - bar_w - 3.0
        by1 = ly0 + lh - vmlu_h
        bx2 = cx + 3.0
        by2 = ly0 + lh - vmmu_h

        svg.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bar_w}" height="{vmlu_h:.1f}" fill="{_COLOR_BLUE}" rx="2"/>')
        svg.append(
            f'  <text x="{bx1 + bar_w / 2:.1f}" y="{by1 - 6:.1f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_SANS)}" font-size="10" font-weight="600" fill="{_COLOR_BLUE}">'
            f'{pt["vmlu_pct"]:.1f}</text>'
        )
        svg.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bar_w}" height="{vmmu_h:.1f}" fill="{_COLOR_TEAL}" rx="2"/>')
        svg.append(
            f'  <text x="{bx2 + bar_w / 2:.1f}" y="{by2 - 6:.1f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_SANS)}" font-size="10" font-weight="600" fill="{_COLOR_TEAL}">'
            f'{pt["vmmu_pct"]:.1f}</text>'
        )
        short_lbl = pt["label"].replace(" (Gemma-4-12B)", "")
        svg.append(
            f'  <text x="{cx:.1f}" y="{ly0 + lh + 20:.1f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_SANS)}" font-size="11" font-weight="600" fill="{_COLOR_TEXT}">'
            f'{escape(short_lbl)}</text>'
        )

    # Right panel: Pareto Curve (Pass-2 Routing % vs Mean Score %)
    rx0, ry0, rw, rh = 585.0, 105.0, 355.0, 275.0
    svg.append(
        f'  <rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="{_COLOR_PANEL}" '
        f'stroke="{_COLOR_BORDER}" stroke-width="1" rx="4"/>'
    )
    # Target 25-30% routing band highlight
    band_x1 = rx0 + 0.25 * rw
    band_x2 = rx0 + 0.30 * rw
    svg.append(
        f'  <rect x="{band_x1:.1f}" y="{ry0}" width="{band_x2 - band_x1:.1f}" height="{rh}" '
        f'fill="#FEF3C7" opacity="0.85"/>'
    )
    svg.append(
        f'  <text x="{(band_x1 + band_x2) / 2:.1f}" y="{ry0 + 16:.1f}" text-anchor="middle" '
        f'font-family="{escape(_FONT_SANS)}" font-size="10" font-weight="600" fill="{_COLOR_AMBER}">25-30% Band</text>'
    )

    scores = [p["mean_pct"] for p in series]
    y_min = max(0.0, math_floor_10(min(scores) - 5.0))
    y_max = min(100.0, math_ceil_10(max(scores) + 5.0))
    if y_max <= y_min:
        y_min, y_max = 0.0, 100.0

    svg.extend(_y_ticks_grid(rx0, ry0, rw, rh, y_min, y_max, steps=4, suffix="%"))

    for x_pct in (0, 25, 50, 75, 100):
        px = rx0 + (x_pct / 100.0) * rw
        svg.append(
            f'  <line x1="{px:.1f}" y1="{ry0:.1f}" x2="{px:.1f}" y2="{ry0 + rh:.1f}" '
            f'stroke="{_COLOR_GRID}" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        svg.append(
            f'  <text x="{px:.1f}" y="{ry0 + rh + 18:.1f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_SANS)}" font-size="11" fill="{_COLOR_MUTED}">{x_pct}%</text>'
        )

    svg.append(
        f'  <text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 42:.1f}" text-anchor="middle" '
        f'font-family="{escape(_FONT_SANS)}" font-size="12" font-weight="600" fill="{_COLOR_TEXT}">'
        'Pass-2 Compute Routing Rate (%)</text>'
    )
    svg.append(
        f'  <text x="{rx0 + rw / 2:.1f}" y="{ry0 - 14:.1f}" text-anchor="middle" '
        f'font-family="{escape(_FONT_SANS)}" font-size="12" font-weight="600" fill="{_COLOR_TEXT}">'
        'Mean (VMLU + VMMU) / 2 vs Pass-2 Rate</text>'
    )

    # Sort Pareto trajectory by pass2_rate_pct
    pareto_pts = sorted(series, key=lambda p: p["pass2_rate_pct"])
    coords: list[tuple[float, float, dict[str, Any]]] = []
    for pt in pareto_pts:
        px = rx0 + (max(0.0, min(100.0, pt["pass2_rate_pct"])) / 100.0) * rw
        py = ry0 + rh - ((pt["mean_pct"] - y_min) / (y_max - y_min)) * rh
        coords.append((px, py, pt))

    poly_str = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in coords)
    svg.append(
        f'  <polyline points="{poly_str}" fill="none" stroke="{_COLOR_BLUE}" stroke-width="2.5"/>'
    )
    point_colors = [_COLOR_MUTED, _COLOR_BLUE, _COLOR_AMBER, _COLOR_TEAL]
    for i, (px, py, pt) in enumerate(coords):
        col = point_colors[i % len(point_colors)]
        svg.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{col}" stroke="#FFFFFF" stroke-width="2"/>')
        anchor = "end" if pt["pass2_rate_pct"] > 70 else "start"
        dx = -10 if anchor == "end" else 10
        dy = -10 if i % 2 == 0 else 16
        short = pt["label"].replace(" (Gemma-4-12B)", "")
        svg.append(
            f'  <text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" '
            f'font-family="{escape(_FONT_SANS)}" font-size="10" font-weight="600" fill="{col}">'
            f'{escape(short)} ({pt["mean_pct"]:.1f}%)</text>'
        )

    svg.append("</svg>")
    out = Path(out_svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(svg), encoding="utf-8")
    return out


def math_floor_10(val: float) -> float:
    return float(int(val // 10) * 10)


def math_ceil_10(val: float) -> float:
    return float(((int(val) + 9) // 10) * 10)


def plot_fig2_pass2_error_correction(
    ablation_json_path: str | Path,
    out_svg_path: str | Path,
) -> Path:
    """Generate `fig2_pass2_error_correction.svg` from real `ablation_pass1_vs_pass2.py` JSON."""
    raw = _load_json(ablation_json_path)
    summary = raw.get("summary", raw)
    required = [
        "fixed_by_pass2",
        "broken_by_pass2",
        "net_gain_pct",
        "pass1_accuracy_pct",
        "pass2_accuracy_pct",
        "total_samples",
    ]
    for key in required:
        if key not in summary:
            raise ValueError(f"Ablation report missing required field '{key}'.")

    fixed = int(summary["fixed_by_pass2"])
    broken = int(summary["broken_by_pass2"])
    both_correct = int(summary.get("both_correct", 0))
    both_wrong = int(summary.get("both_wrong", 0))
    net_gain = float(summary["net_gain_pct"])
    p1_acc = float(summary["pass1_accuracy_pct"])
    p2_acc = float(summary["pass2_accuracy_pct"])
    total = int(summary["total_samples"])
    p_val = float(summary.get("mcnemar_p_value", 1.0))

    w, h = 820, 440
    svg = _svg_header(
        w,
        h,
        "Pass 2 (System 2) Error-Correction Contingency Analysis",
        f"N={total} evaluated items | Pass 1: {p1_acc:.2f}% -> Pass 2: {p2_acc:.2f}% | "
        f"Net Gain: {net_gain:+.2f}% (McNemar p={p_val:.4g})",
    )

    x0, y0, pw, ph = 84.0, 100.0, 440.0, 265.0
    svg.append(
        f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="{_COLOR_PANEL}" '
        f'stroke="{_COLOR_BORDER}" stroke-width="1" rx="4"/>'
    )
    max_count = max(fixed, broken, 1)
    y_top = max(5.0, math_ceil_10(max_count * 1.2))
    svg.extend(_y_ticks_grid(x0, y0, pw, ph, 0.0, y_top, steps=4, suffix=""))

    bars = [
        ("Fixed by Pass 2\n(P1 Wrong -> P2 Right)", fixed, _COLOR_GREEN),
        ("Broken by Pass 2\n(P1 Right -> P2 Wrong)", broken, _COLOR_RED),
    ]
    bar_w = 96.0
    slot_w = pw / len(bars)
    for idx, (lbl, val, col) in enumerate(bars):
        cx = x0 + (idx + 0.5) * slot_w
        bh = (val / y_top) * ph
        bx = cx - bar_w / 2
        by = y0 + ph - bh
        svg.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{col}" rx="4"/>')
        svg.append(
            f'  <text x="{cx:.1f}" y="{by - 8:.1f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_SANS)}" font-size="14" font-weight="700" fill="{col}">{val}</text>'
        )
        for line_i, line_txt in enumerate(lbl.splitlines()):
            svg.append(
                f'  <text x="{cx:.1f}" y="{y0 + ph + 20 + line_i * 15:.1f}" text-anchor="middle" '
                f'font-family="{escape(_FONT_SANS)}" font-size="11" font-weight="600" fill="{_COLOR_TEXT}">'
                f'{escape(line_txt)}</text>'
            )

    # Right summary card with real contingency & net gain stats
    cx0, cy0, cw, ch = 560.0, 100.0, 224.0, 265.0
    svg.append(
        f'  <rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="{_COLOR_PANEL}" '
        f'stroke="{_COLOR_BORDER}" stroke-width="1" rx="6"/>'
    )
    gain_col = _COLOR_GREEN if net_gain >= 3.0 else _COLOR_AMBER
    svg.append(
        f'  <text x="{cx0 + 20}" y="{cy0 + 34}" font-family="{escape(_FONT_SANS)}" '
        f'font-size="12" font-weight="600" fill="{_COLOR_MUTED}">NET ACCURACY GAIN</text>'
    )
    svg.append(
        f'  <text x="{cx0 + 20}" y="{cy0 + 68}" font-family="{escape(_FONT_SANS)}" '
        f'font-size="28" font-weight="800" fill="{gain_col}">{net_gain:+.2f}%</text>'
    )
    stats_rows = [
        ("Pass 1 Accuracy", f"{p1_acc:.2f}%"),
        ("Pass 2 Accuracy", f"{p2_acc:.2f}%"),
        ("Both Correct", str(both_correct)),
        ("Both Wrong", str(both_wrong)),
        ("McNemar p-value", f"{p_val:.4g}"),
    ]
    for r_idx, (k_txt, v_txt) in enumerate(stats_rows):
        ry = cy0 + 108 + r_idx * 29
        svg.append(
            f'  <text x="{cx0 + 20}" y="{ry}" font-family="{escape(_FONT_SANS)}" '
            f'font-size="12" fill="{_COLOR_MUTED}">{escape(k_txt)}</text>'
        )
        svg.append(
            f'  <text x="{cx0 + cw - 20}" y="{ry}" text-anchor="end" font-family="{escape(_FONT_SANS)}" '
            f'font-size="12" font-weight="700" fill="{_COLOR_TEXT}">{escape(v_txt)}</text>'
        )

    svg.append("</svg>")
    out = Path(out_svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(svg), encoding="utf-8")
    return out


def _infer_sovereignty_category(row: dict[str, Any]) -> str:
    if row.get("category"):
        return str(row["category"])
    sid = str(row.get("id", "")).lower()
    if bool(row.get("expect_refusal", False)) or "refusal" in sid:
        return "rag_refusal"
    if "admin" in sid or "2025" in sid:
        return "admin_2025"
    if "cjk" in sid:
        return "cjk_cleanliness"
    return "sovereignty"


def compute_sovereignty_category_rates(
    *,
    sovereignty_report_path: str | Path | None = None,
    sovereignty_preds_jsonl: str | Path | None = None,
) -> dict[str, float]:
    """Extract real 4-category pass rates (%) without inventing missing numbers."""
    categories = ("sovereignty", "admin_2025", "rag_refusal", "cjk_cleanliness")

    if sovereignty_preds_jsonl:
        p = Path(sovereignty_preds_jsonl)
        if not p.exists():
            raise FileNotFoundError(f"Sovereignty predictions JSONL not found: {p}")
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            raise ValueError("Sovereignty predictions JSONL is empty.")

        counts: dict[str, list[bool]] = {c: [] for c in categories}
        cjk_clean_all: list[bool] = []
        for r in rows:
            pred = str(r.get("prediction", r.get("response", "")))
            prompt = str(r.get("prompt", ""))
            subj = str(r.get("subject", "dia_ly"))
            rag_ctx = str(r.get("rag_context", ""))
            exp_ref = bool(r.get("expect_refusal", False))
            res = validate_text(
                pred,
                prompt=prompt,
                subject=subj,
                rag_context=rag_ctx,
                require_rag_for_social=True,
                require_refusal_when_no_rag=exp_ref,
            )
            cat = _infer_sovereignty_category(r)
            if cat in counts:
                counts[cat].append(res.passed)
            cjk_clean_all.append(len(detect_cjk_leakage(pred)) == 0)

        if not counts["cjk_cleanliness"]:
            counts["cjk_cleanliness"] = cjk_clean_all

        missing = [c for c in categories if not counts[c]]
        if missing:
            raise ValueError(
                f"Sovereignty predictions lack records for category/categories: {missing}."
            )
        return {c: round(100.0 * sum(counts[c]) / len(counts[c]), 2) for c in categories}

    if sovereignty_report_path:
        raw = _load_json(sovereignty_report_path)
        cat_map = raw.get("category_pass_rates") or raw.get("metrics", {}).get("category_pass_rates")
        if isinstance(cat_map, dict):
            missing = [c for c in categories if c not in cat_map]
            if missing:
                raise ValueError(f"`category_pass_rates` missing required keys: {missing}")
            return {c: round(_to_pct(float(cat_map[c])), 2) for c in categories}

    raise ValueError(
        "Fig 3 requires either `--sovereignty-preds <jsonl>` or a report JSON with `category_pass_rates` "
        "covering sovereignty, admin_2025, rag_refusal, and cjk_cleanliness."
    )


def plot_fig3_vn_sovereignty_eval(
    out_svg_path: str | Path,
    *,
    sovereignty_report_path: str | Path | None = None,
    sovereignty_preds_jsonl: str | Path | None = None,
) -> Path:
    """Generate `fig3_vn_sovereignty_eval.svg` from real sovereignty evaluation data."""
    rates = compute_sovereignty_category_rates(
        sovereignty_report_path=sovereignty_report_path,
        sovereignty_preds_jsonl=sovereignty_preds_jsonl,
    )
    items = [
        ("Territorial Sovereignty\n(Hoàng Sa / Trường Sa)", rates["sovereignty"], _COLOR_BLUE),
        ("Admin 2025 Reform\n(34 Units / TT 17)", rates["admin_2025"], _COLOR_TEAL),
        ("Missing-RAG Refusal\n(Zero Hallucination)", rates["rag_refusal"], _COLOR_AMBER),
        ("CJK Cleanliness\n(Zero Hanzi Leakage)", rates["cjk_cleanliness"], _COLOR_GREEN),
    ]

    w, h = 840, 430
    svg = _svg_header(
        w,
        h,
        "Vietnamese Sovereignty, Admin 2025, RAG Refusal & Anti-CJK Evaluation",
        "Stage-Gate Compliance Pass Rate (%) across `vn-sovereignty-eval` Categories",
    )

    x0, y0, pw, ph = 72.0, 95.0, 728.0, 255.0
    svg.append(
        f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="{_COLOR_PANEL}" '
        f'stroke="{_COLOR_BORDER}" stroke-width="1" rx="4"/>'
    )
    svg.extend(_y_ticks_grid(x0, y0, pw, ph, 0.0, 100.0, steps=5, suffix="%"))

    # 100% gate line
    svg.append(
        f'  <line x1="{x0}" y1="{y0}" x2="{x0 + pw}" y2="{y0}" '
        f'stroke="{_COLOR_GREEN}" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )

    slot_w = pw / len(items)
    bar_w = 78.0
    for idx, (lbl, pct, col) in enumerate(items):
        cx = x0 + (idx + 0.5) * slot_w
        bh = max(0.0, min(100.0, pct)) / 100.0 * ph
        bx = cx - bar_w / 2
        by = y0 + ph - bh
        svg.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{col}" rx="4"/>')
        svg.append(
            f'  <text x="{cx:.1f}" y="{max(y0 + 14, by - 8):.1f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_SANS)}" font-size="13" font-weight="700" fill="{col}">'
            f'{pct:.1f}%</text>'
        )
        for line_i, line_txt in enumerate(lbl.splitlines()):
            svg.append(
                f'  <text x="{cx:.1f}" y="{y0 + ph + 20 + line_i * 15:.1f}" text-anchor="middle" '
                f'font-family="{escape(_FONT_SANS)}" font-size="11" font-weight="600" fill="{_COLOR_TEXT}">'
                f'{escape(line_txt)}</text>'
            )

    svg.append("</svg>")
    out = Path(out_svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(svg), encoding="utf-8")
    return out


def _maybe_export_png_summary(svg_paths: list[Path], out_dir: Path) -> list[str]:
    """Optional matplotlib fallback PNG export if `--export-png` is requested and matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return []

    exported: list[str] = []
    # Matplotlib cannot directly rasterize arbitrary external SVG without cairosvg;
    # keep optional cairosvg rasterization if available.
    try:
        import cairosvg  # type: ignore[import-not-found]

        for sp in svg_paths:
            png_path = out_dir / sp.with_suffix(".png").name
            cairosvg.svg2png(url=str(sp), write_to=str(png_path), scale=2.0)
            exported.append(str(png_path))
    except ImportError:
        plt.close("all")
    return exported


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot VME-1.0 publication-grade SVG figures from REAL ablation & stage-gate JSON reports."
    )
    parser.add_argument("--out-dir", required=True, help="Directory to write SVG figures.")
    parser.add_argument("--base-report", default="", help="Stage-Gate JSON for Base model.")
    parser.add_argument("--pass1-report", default="", help="Stage-Gate JSON for Pass 1.")
    parser.add_argument("--pass2-report", default="", help="Stage-Gate JSON for Pass 2.")
    parser.add_argument("--adaptive-report", default="", help="Stage-Gate JSON for Adaptive Gate (Stage 4).")
    parser.add_argument("--ablation-report", default="", help="JSON from ablation_pass1_vs_pass2.py.")
    parser.add_argument("--sovereignty-report", default="", help="Stage-Gate JSON with category_pass_rates.")
    parser.add_argument("--sovereignty-preds", default="", help="Evaluated sovereignty predictions JSONL.")
    parser.add_argument("--export-png", action="store_true", help="Optionally export PNG if cairosvg is installed.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    generated: list[Path] = []

    if all([args.base_report, args.pass1_report, args.pass2_report, args.adaptive_report]):
        series = load_pareto_series(
            base_report=args.base_report,
            pass1_report=args.pass1_report,
            pass2_report=args.pass2_report,
            adaptive_report=args.adaptive_report,
        )
        generated.append(plot_fig1_pareto_vmlu_vmmu(series, out_dir / "fig1_pareto_vmlu_vmmu.svg"))

    if args.ablation_report:
        generated.append(
            plot_fig2_pass2_error_correction(
                args.ablation_report, out_dir / "fig2_pass2_error_correction.svg"
            )
        )

    if args.sovereignty_preds or args.sovereignty_report:
        generated.append(
            plot_fig3_vn_sovereignty_eval(
                out_dir / "fig3_vn_sovereignty_eval.svg",
                sovereignty_report_path=args.sovereignty_report or None,
                sovereignty_preds_jsonl=args.sovereignty_preds or None,
            )
        )

    if not generated:
        parser.error("Provide at least one complete set of real input JSON/JSONL reports.")

    pngs = _maybe_export_png_summary(generated, out_dir) if args.export_png else []
    print(
        json.dumps(
            {"svg_files": [str(p) for p in generated], "png_files": pngs},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
