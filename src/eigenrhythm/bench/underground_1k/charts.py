"""Generate clean minimalist warm-paper editorial chart for Phase 7b (`docs/charts/bench_underground_1k.png`).

Matches the exact visual language of `docs/charts/bench_1k_p6g_leaderboard.png`:
  - Flat `#faf9f5` warm-paper background, `#161618` ink
  - `#cfcdc6` muted gray for commercial APIs, `#a8a49c` warm gray for EASE^R / Pure Audio
  - `#23252a` deep ink for `EigenRhythm (cap=2)`, `#d94e2a` vermilion for `EigenRhythm` (Peak)
  - Zero rounded dashboard cards, zero background bar tracks, zero clutter/legend boxes/footnotes.
"""

from __future__ import annotations

import json
import subprocess
from html import escape
from pathlib import Path

from eigenrhythm.bench.underground_1k import DEFAULT_BENCH_DIR, MACRO_GENRES

PAL = {
    "bg": "#faf9f5",
    "ink": "#161618",
    "sub": "#72716c",
    "rule": "#e6e4dc",
    "grid": "#efede6",
    "axis": "#8b8982",
    "api": "#cfcdc6",
    "cf": "#a8a49c",
    "audio": "#8f8b83",
    "cap2": "#23252a",
    "peak": "#d94e2a",
}

FONT = "Inter, 'DejaVu Sans', 'Liberation Sans', sans-serif"
MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"

GENRE_SHORT: dict[str, str] = {
    "indie_shoegaze_postpunk": "Indie / Shoegaze",
    "hiphop_rap": "Hip-Hop / Rap",
    "metal_punk_hardcore": "Metal / Punk",
    "electronic_idm_dnb": "Elec / IDM / DnB",
    "jazz_ambient_exp": "Jazz / Ambient",
    "folk_psych_world": "Folk / Psych",
}


def _m(d: dict, *keys: str) -> float:
    cur: object = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return 0.0
        cur = cur[k]
    if isinstance(cur, dict) and "mean" in cur:
        return float(cur["mean"])
    return float(cur) if cur is not None else 0.0


def _render_svg_to_png(svg_str: str, png_path: Path, *, width_px: int = 2400) -> Path:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = png_path.with_suffix(".tmp.svg")
    tmp_svg.write_text(svg_str, encoding="utf-8")
    try:
        subprocess.run(["rsvg-convert", "-w", str(width_px), "-o", str(png_path), str(tmp_svg)], check=True)
    finally:
        tmp_svg.unlink(missing_ok=True)
    return png_path


def _nice_axis(max_val: float, x_min: float = 0.0, n_ticks: int = 4) -> tuple[float, list[float]]:
    if x_min > 0.0:
        hi = max(x_min + 0.35, min(1.0, round(max_val + 0.04, 2)))
        step = (hi - x_min) / 3.0
        return hi, [x_min, x_min + step, x_min + 2 * step, hi]
    span = max(max_val * 1.15, 0.04)
    # Choose clean step among standard editorial increments
    for cand in (0.01, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
        top = cand * n_ticks
        if top >= span:
            return top, [cand * i for i in range(n_ticks + 1)]
    return span, [span * i / n_ticks for i in range(n_ticks + 1)]


def _draw_hbar_panel(
    svg: list[str],
    *,
    x: float,
    y: float,
    w: float,
    title: str,
    rows: list[tuple[str, float, str, str]],
    x_min: float = 0.0,
    fmt: str = ".3f",
) -> None:
    """Draw one clean minimalist horizontal bar panel (zero card borders, zero bar tracks)."""
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{PAL["ink"]}" font-family="{FONT}" '
        f'font-size="16" font-weight="700">{escape(title)}</text>'
    )
    svg.append(
        f'<line x1="{x:.1f}" y1="{y + 12:.1f}" x2="{x + w:.1f}" y2="{y + 12:.1f}" '
        f'stroke="{PAL["rule"]}" stroke-width="1"/>'
    )

    label_w = 152.0
    val_pad = 64.0
    bar_x0 = x + label_w
    bar_w = w - label_w - val_pad
    y0 = y + 36.0
    row_step = 42.0
    bar_h = 22.0

    max_v = max((v for _, v, _, _ in rows), default=0.1)
    x_max, ticks = _nice_axis(max_v, x_min=x_min, n_ticks=4)
    denom = max(x_max - x_min, 1e-6)

    grid_top = y0 - 8.0
    grid_bot = y0 + len(rows) * row_step - 10.0

    for tv in ticks:
        gx = bar_x0 + ((tv - x_min) / denom) * bar_w
        svg.append(
            f'<line x1="{gx:.1f}" y1="{grid_top:.1f}" x2="{gx:.1f}" y2="{grid_bot:.1f}" '
            f'stroke="{PAL["grid"]}" stroke-width="1"/>'
            f'<text x="{gx:.1f}" y="{grid_bot + 18:.1f}" text-anchor="middle" '
            f'fill="{PAL["axis"]}" font-family="{MONO}" font-size="11">{tv:.2f}</text>'
        )

    for idx, (lbl, val, col, kind) in enumerate(rows):
        ry = y0 + idx * row_step
        frac = max(0.0, min(1.0, (val - x_min) / denom))
        bw = max(2.0, frac * bar_w)
        is_bold = kind in ("cap2", "peak")
        lbl_col = PAL["ink"] if is_bold else PAL["sub"]
        val_col = PAL["peak"] if kind == "peak" else (PAL["ink"] if kind == "cap2" else PAL["sub"])
        weight = "700" if is_bold else "400"
        svg.append(
            f'<text x="{bar_x0 - 12:.1f}" y="{ry + 15.5:.1f}" text-anchor="end" fill="{lbl_col}" '
            f'font-family="{FONT}" font-size="13" font-weight="{weight}">{escape(lbl)}</text>'
            f'<rect x="{bar_x0:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="3" fill="{col}"/>'
            f'<text x="{bar_x0 + bw + 9:.1f}" y="{ry + 15.5:.1f}" fill="{val_col}" '
            f'font-family="{MONO}" font-size="12" font-weight="{weight}">{val:{fmt}}</text>'
        )


def _draw_genre_panel(
    svg: list[str],
    *,
    x: float,
    y: float,
    w: float,
    title: str,
    pg: dict,
) -> None:
    """Draw minimalist per-genre comparison (EASE^R muted gray vs EigenRhythm cap=2 ink vs Peak vermilion)."""
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{PAL["ink"]}" font-family="{FONT}" '
        f'font-size="16" font-weight="700">{escape(title)}</text>'
    )
    svg.append(
        f'<line x1="{x:.1f}" y1="{y + 12:.1f}" x2="{x + w:.1f}" y2="{y + 12:.1f}" '
        f'stroke="{PAL["rule"]}" stroke-width="1"/>'
    )

    label_w = 132.0
    val_pad = 58.0
    bar_x0 = x + label_w
    bar_w = w - label_w - val_pad
    y0 = y + 34.0
    row_step = 48.0

    g_triples = []
    for g in MACRO_GENRES:
        v_cf = _m(pg.get("ease_r_ext_lb", {}), g, "cold_ndcg@20")
        v_c1 = _m(pg.get("eigenrhythm_maxdiv_cap1", {}), g, "cold_ndcg@20")
        v_pk = _m(pg.get("eigenrhythm_peak_capNone", {}), g, "cold_ndcg@20")
        g_triples.append((GENRE_SHORT.get(g, g), v_cf, v_c1, v_pk))

    max_v = max((max(a, b, c) for _, a, b, c in g_triples), default=0.1)
    x_max, ticks = _nice_axis(max_v, x_min=0.0, n_ticks=4)
    grid_top = y0 - 6.0
    grid_bot = y0 + len(g_triples) * row_step - 8.0

    for tv in ticks:
        gx = bar_x0 + (tv / max(x_max, 1e-6)) * bar_w
        svg.append(
            f'<line x1="{gx:.1f}" y1="{grid_top:.1f}" x2="{gx:.1f}" y2="{grid_bot:.1f}" '
            f'stroke="{PAL["grid"]}" stroke-width="1"/>'
            f'<text x="{gx:.1f}" y="{grid_bot + 18:.1f}" text-anchor="middle" '
            f'fill="{PAL["axis"]}" font-family="{MONO}" font-size="11">{tv:.2f}</text>'
        )

    for idx, (lbl, v_cf, v_c2, v_pk) in enumerate(g_triples):
        ry = y0 + idx * row_step
        bw_cf = max(2.0, (v_cf / max(x_max, 1e-6)) * bar_w)
        bw_c2 = max(2.0, (v_c2 / max(x_max, 1e-6)) * bar_w)
        bw_pk = max(2.0, (v_pk / max(x_max, 1e-6)) * bar_w)
        svg.append(
            f'<text x="{bar_x0 - 12:.1f}" y="{ry + 21:.1f}" text-anchor="end" fill="{PAL["ink"]}" '
            f'font-family="{FONT}" font-size="12.5" font-weight="600">{escape(lbl)}</text>'
            f'<rect x="{bar_x0:.1f}" y="{ry:.1f}" width="{bw_cf:.1f}" height="8.5" rx="2" fill="{PAL["cf"]}"/>'
            f'<rect x="{bar_x0:.1f}" y="{ry + 11:.1f}" width="{bw_c2:.1f}" height="8.5" rx="2" fill="{PAL["cap2"]}"/>'
            f'<rect x="{bar_x0:.1f}" y="{ry + 22:.1f}" width="{bw_pk:.1f}" height="8.5" rx="2" fill="{PAL["peak"]}"/>'
            f'<text x="{bar_x0 + bw_pk + 8:.1f}" y="{ry + 29.5:.1f}" fill="{PAL["peak"]}" '
            f'font-family="{MONO}" font-size="11.5" font-weight="700">{v_pk:.3f}</text>'
        )


def build_underground_1k_chart_svg(res: dict) -> str:
    """Build flat warm-paper editorial 2x3 SVG matching `bench_1k_p6g_leaderboard.png`."""
    W, H = 1680, 960
    n_tracks = int(res.get("n_tracks", 0))
    n_arts = int(res.get("n_unique_artists", 0))
    n_users = int(res.get("n_users", 0))

    m1k = res.get("models_1000_users") or {}
    m250 = res.get("models_250_api_subset") or {}
    pg = res.get("per_genre_1000_users") or {}
    pt = res.get("per_popularity_tier_1000_users") or {}

    def _pick(key: str, *path: str) -> float:
        if key in m1k:
            return _m(m1k[key], *path)
        return _m(m250.get(key, {}), *path)

    model_spec = [
        ("deezer_radio_api", "Deezer", PAL["api"], "api"),
        ("ytm_radio_api", "YouTube Music", PAL["api"], "api"),
        ("tidal_v2_api", "Tidal", PAL["api"], "api"),
        ("ease_r_ext_lb", "EASE^R (CF)", PAL["cf"], "cf"),
        ("pure_audio_1track", "Pure Audio", PAL["audio"], "audio"),
        ("eigenrhythm_maxdiv_cap1", "EigenRhythm (cap=1)", PAL["cap2"], "cap2"),
        ("eigenrhythm_peak_capNone", "EigenRhythm", PAL["peak"], "peak"),
    ]

    def _rows(*path: str) -> list[tuple[str, float, str, str]]:
        return [(lbl, _pick(k, *path), col, kind) for k, lbl, col, kind in model_spec if (k in m1k or k in m250)]

    def _tier_rows(tier: str, metric: str) -> list[tuple[str, float, str, str]]:
        return [(lbl, _m(pt.get(k, {}), tier, metric), col, kind) for k, lbl, col, kind in model_spec if k in pt]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{PAL["bg"]}"/>',
        f'<text x="64" y="68" fill="{PAL["ink"]}" font-family="{FONT}" font-size="32" font-weight="800">EigenRhythm</text>',
        f'<text x="64" y="98" fill="{PAL["sub"]}" font-family="{FONT}" font-size="15.5">{n_users:,} held-out underground users · {n_tracks:,} tracks · {n_arts:,} artists · 6 genres · audio-only inference</text>',
    ]

    col_xs = [64.0, 594.0, 1124.0]
    pw = 492.0
    row1_y = 158.0
    row2_y = 560.0

    _draw_hbar_panel(svg, x=col_xs[0], y=row1_y, w=pw, title="Cold Discovery (NDCG@20)", rows=_rows("cold_unseen_artist", "ndcg@20"))
    _draw_hbar_panel(svg, x=col_xs[1], y=row1_y, w=pw, title="Ultra-Underground 5-40 (NDCG@20)", rows=_tier_rows("ultra_underground", "cold_ndcg@20"))
    _draw_hbar_panel(svg, x=col_xs[2], y=row1_y, w=pw, title="Cold PR-AUC", rows=_rows("cold_unseen_artist", "pr_auc"))

    _draw_hbar_panel(svg, x=col_xs[0], y=row2_y, w=pw, title="Cold ROC-AUC", rows=_rows("cold_unseen_artist", "roc_auc"), x_min=0.50)
    _draw_hbar_panel(svg, x=col_xs[1], y=row2_y, w=pw, title="IPS Debiased Cold (NDCG@20)", rows=_rows("cold_unseen_artist", "ips_cold_ndcg@20"))
    _draw_genre_panel(svg, x=col_xs[2], y=row2_y, w=pw, title="Per-Genre Cold (CF / cap=1 / Peak)", pg=pg)

    svg.append("</svg>")
    return "\n".join(svg)


def generate_underground_1k_chart(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    out_png: Path = Path("docs/charts/bench_underground_1k.png"),
) -> Path:
    res = json.loads((bench_dir / "results_underground_1k.json").read_text())
    svg = build_underground_1k_chart_svg(res)
    return _render_svg_to_png(svg, out_png, width_px=2400)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Generate Phase 7b minimalist warm-paper benchmark chart")
    ap.add_argument("--dir", default=str(DEFAULT_BENCH_DIR))
    ap.add_argument("--out", default="docs/charts/bench_underground_1k.png")
    args = ap.parse_args()
    p = generate_underground_1k_chart(Path(args.dir), Path(args.out))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
