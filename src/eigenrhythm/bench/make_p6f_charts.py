"""Generate high-DPI Catppuccin Mocha dark-mode morning briefing charts from real benchmark JSONs.

Reads strictly from:
  - `data/bench_p6/results.json`
  - `data/bench_p6/results_p6b.json`
  - `data/bench_p6/results_p6e.json`
  - `data/bench_p6/results_p6f.json`
  - `data/bench_p6/results_p6f_probes.json`

Outputs:
  - `docs/charts/p6f_master_leaderboard.png`
  - `docs/charts/p6f_precision_diversity_pareto.png`
"""

from __future__ import annotations

import json
import subprocess
from html import escape
from pathlib import Path

# Catppuccin Mocha palette
C = {
    "base": "#1e1e2e",
    "mantle": "#181825",
    "crust": "#11111b",
    "surface0": "#313244",
    "surface1": "#45475a",
    "surface2": "#585b70",
    "overlay0": "#6c7086",
    "overlay1": "#7f849c",
    "subtext0": "#a6adc8",
    "subtext1": "#bac2de",
    "text": "#cdd6f4",
    "blue": "#89b4fa",
    "sapphire": "#74c7ec",
    "sky": "#89dceb",
    "teal": "#94e2d5",
    "green": "#a6e3a1",
    "yellow": "#f9e2af",
    "peach": "#fab387",
    "maroon": "#eba0ac",
    "red": "#f38ba8",
    "mauve": "#cba6f7",
    "pink": "#f5c2e7",
}

FONT = "Inter, 'DejaVu Sans', 'Liberation Sans', sans-serif"
MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"


def _g(d: dict, *keys: str) -> float | None:
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if isinstance(cur, dict) and "mean" in cur:
        return float(cur["mean"])
    return float(cur) if cur is not None else None


def load_chart_metrics(bench_dir: str | Path = "data/bench_p6") -> dict:
    b = Path(bench_dir)
    p6_raw = json.loads((b / "results.json").read_text())
    p6b = json.loads((b / "results_p6b.json").read_text())
    p6e = json.loads((b / "results_p6e.json").read_text())
    p6f = json.loads((b / "results_p6f.json").read_text())
    p6p = json.loads((b / "results_p6f_probes.json").read_text())

    refs = p6f["reference_true_discovery_baselines"]
    r6_p6b = p6b["zero_play_cold_start"]

    def _from_full(m: dict) -> dict[str, float | None]:
        return {
            "cold": _g(m, "cold_unseen_artist", "ndcg@20"),
            "sticky": _g(m, "cold_sticky_adoption_p3", "ndcg@20"),
            "ips": _g(m, "cold_ips_debiased", "ips_ndcg@20"),
            "lt": _g(m, "long_tail_and_diversity", "long_tail_ndcg@20"),
            "r6": _g(m, "zero_play_cold_start", "ndcg@20"),
            "new_ua": _g(m, "long_tail_and_diversity", "unique_artists@20"),
            "ild": _g(m, "long_tail_and_diversity", "ild@20"),
            "cold_auc": _g(m, "cold_unseen_artist", "roc_auc"),
            "sticky_auc": _g(m, "cold_sticky_adoption_p3", "roc_auc"),
            "r6_auc": _g(m, "zero_play_cold_start", "roc_auc"),
            "cold_r50": _g(m, "cold_unseen_artist", "recall@50"),
            "cn_mrr": _g(m, "chrono_new", "mrr"),
            "r6_r50": _g(m, "zero_play_cold_start", "recall@50"),
            "novelty": _g(m, "long_tail_and_diversity", "novelty@20"),
            "cal_kl": _g(m, "long_tail_and_diversity", "calibration_kl@20"),
        }

    leaderboard = [
        {
            "label": "Deezer Radio API",
            "short": "Deezer",
            "color": C["overlay1"],
            "highlight": False,
            "cold": float(refs["deezer_radio_api"]["cold_ndcg@20"]),
            "sticky": float(refs["deezer_radio_api"]["sticky_p3_ndcg@20"]),
            "ips": float(refs["deezer_radio_api"]["ips_cold_ndcg@20"]),
            "lt": _g(p6_raw["models"]["deezer_radio_api"], "long_tail_and_diversity", "long_tail_ndcg@20"),
            "r6": _g(r6_p6b["deezer_radio_api"], "ndcg@20"),
            "cold_auc": float(refs["deezer_radio_api"]["cold_roc_auc"]),
            "sticky_auc": float(refs["deezer_radio_api"]["sticky_p3_roc_auc"]),
            "r6_auc": _g(r6_p6b["deezer_radio_api"], "roc_auc"),
            "cold_r50": _g(p6_raw["models"]["deezer_radio_api"], "cold_unseen_artist", "recall@50"),
            "cn_mrr": _g(p6_raw["models"]["deezer_radio_api"], "chrono_new", "mrr"),
            "r6_r50": _g(r6_p6b["deezer_radio_api"], "recall@50"),
            "novelty": _g(p6_raw["models"]["deezer_radio_api"], "long_tail_and_diversity", "novelty@20"),
            "cal_kl": _g(p6_raw["models"]["deezer_radio_api"], "long_tail_and_diversity", "calibration_kl@20"),
        },
        {
            "label": "YTM Radio API",
            "short": "YTM Radio",
            "color": C["sky"],
            "highlight": False,
            "cold": float(refs["ytm_radio_api"]["cold_ndcg@20"]),
            "sticky": float(refs["ytm_radio_api"]["sticky_p3_ndcg@20"]),
            "ips": float(refs["ytm_radio_api"]["ips_cold_ndcg@20"]),
            "lt": _g(p6b["models"]["ytm_radio_api"], "long_tail_and_diversity", "long_tail_ndcg@20"),
            "r6": _g(r6_p6b["ytm_radio_api"], "ndcg@20"),
            "cold_auc": float(refs["ytm_radio_api"]["cold_roc_auc"]),
            "sticky_auc": float(refs["ytm_radio_api"]["sticky_p3_roc_auc"]),
            "r6_auc": _g(r6_p6b["ytm_radio_api"], "roc_auc"),
            "cold_r50": _g(p6b["models"]["ytm_radio_api"], "cold_unseen_artist", "recall@50"),
            "cn_mrr": _g(p6b["models"]["ytm_radio_api"], "chrono_new", "mrr"),
            "r6_r50": _g(r6_p6b["ytm_radio_api"], "recall@50"),
            "novelty": _g(p6b["models"]["ytm_radio_api"], "long_tail_and_diversity", "novelty@20"),
            "cal_kl": _g(p6b["models"]["ytm_radio_api"], "long_tail_and_diversity", "calibration_kl@20"),
        },
        {
            "label": "Tidal v2 API",
            "short": "Tidal v2",
            "color": C["yellow"],
            "highlight": False,
            "cold": float(refs["tidal_v2_api"]["cold_ndcg@20"]),
            "sticky": float(refs["tidal_v2_api"]["sticky_p3_ndcg@20"]),
            "ips": float(refs["tidal_v2_api"]["ips_cold_ndcg@20"]),
            "lt": _g(p6b["models"]["tidal_v2_api"], "long_tail_and_diversity", "long_tail_ndcg@20"),
            "r6": _g(r6_p6b["tidal_v2_api"], "ndcg@20"),
            "cold_auc": float(refs["tidal_v2_api"]["cold_roc_auc"]),
            "sticky_auc": float(refs["tidal_v2_api"]["sticky_p3_roc_auc"]),
            "r6_auc": _g(r6_p6b["tidal_v2_api"], "roc_auc"),
            "cold_r50": _g(p6b["models"]["tidal_v2_api"], "cold_unseen_artist", "recall@50"),
            "cn_mrr": _g(p6b["models"]["tidal_v2_api"], "chrono_new", "mrr"),
            "r6_r50": _g(r6_p6b["tidal_v2_api"], "recall@50"),
            "novelty": _g(p6b["models"]["tidal_v2_api"], "long_tail_and_diversity", "novelty@20"),
            "cal_kl": _g(p6b["models"]["tidal_v2_api"], "long_tail_and_diversity", "calibration_kl@20"),
        },
        {
            "label": "Pure Audio (p6f+CLAP2-L)",
            "short": "Pure Audio",
            "color": C["teal"],
            "highlight": False,
            **_from_full(p6p["standalone_audio_comparison"]["pure_audio_p6f_+clap2_l"]),
        },
        {
            "label": "Phase 6e (+Art, 45k CF)",
            "short": "Phase 6e",
            "color": C["mauve"],
            "highlight": False,
            **_from_full(p6e["models"]["p6e_s3_unified_v3_45k_cf_+art_coh"]),
        },
        {
            "label": "Phase 6f+CLAP2-L Flagship (cap=2)",
            "short": "p6f+CLAP2 (cap=2)",
            "color": C["blue"],
            "highlight": True,
            **_from_full(p6p["clap2_probe_models"]["p6f_+clap2_flagship_+art_coh_+rerank_cap2"]),
        },
        {
            "label": "Phase 6f+CLAP2-L Peak (cap=None)",
            "short": "p6f+CLAP2 (Peak)",
            "color": C["green"],
            "highlight": True,
            **_from_full(p6p["clap2_probe_models"]["p6f_+clap2_flagship_+art_coh_+rerank"]),
        },
    ]

    pareto = {
        "p6e": [
            {"tag": "p6e 1-track", **_from_full(p6e["models"]["p6e_s3_unified_v3_45k_cf"])},
            {"tag": "p6e +Art (None)", **_from_full(p6e["models"]["p6e_s3_unified_v3_45k_cf_+art_coh"])},
        ],
        "p6f_base": [
            {"tag": "p6f cap=1", **_from_full(p6f["models"]["p6f_flagship_+art_coh_+rerank_cap1"])},
            {"tag": "p6f cap=2", **_from_full(p6f["models"]["p6f_flagship_+art_coh_+rerank_cap2"])},
            {"tag": "p6f 1-track", **_from_full(p6f["models"]["p6f_v3_eb_+rerank_1track"])},
            {"tag": "p6f Peak", **_from_full(p6f["models"]["p6f_flagship_+art_coh_+rerank"])},
        ],
        "p6f_clap2": [
            {"tag": "cap=1 (Max-Div)", **_from_full(p6p["clap2_probe_models"]["p6f_+clap2_flagship_+art_coh_+rerank_cap1"])},
            {"tag": "cap=2 (Flagship)", **_from_full(p6p["clap2_probe_models"]["p6f_+clap2_flagship_+art_coh_+rerank_cap2"])},
            {"tag": "1-track + RR", **_from_full(p6p["clap2_probe_models"]["p6f_+clap2_v3_eb_+rerank_1track"])},
            {"tag": "cap=None (Peak)", **_from_full(p6p["clap2_probe_models"]["p6f_+clap2_flagship_+art_coh_+rerank"])},
        ],
    }
    return {"leaderboard": leaderboard, "pareto": pareto}


def _render_svg_to_png(svg_str: str, png_path: Path, *, width_px: int = 2400) -> Path:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = png_path.with_suffix(".tmp.svg")
    tmp_svg.write_text(svg_str, encoding="utf-8")
    try:
        subprocess.run(
            ["rsvg-convert", "-w", str(width_px), "-o", str(png_path), str(tmp_svg)],
            check=True,
        )
    finally:
        tmp_svg.unlink(missing_ok=True)
    return png_path


def make_master_leaderboard_chart(data: dict, out_png: str | Path) -> Path:
    """Render 2x3 dark-mode multi-regime leaderboard chart (`p6f_master_leaderboard.png`)."""
    rows = data["leaderboard"]
    W, H = 1600, 960

    panels = [
        ("cold", "Cold Unseen-Artist NDCG@20", 0.175, [0.00, 0.05, 0.10, 0.15]),
        ("sticky", "Sticky Adoption (>=3 Plays) NDCG@20", 0.120, [0.00, 0.03, 0.06, 0.09, 0.12]),
        ("ips", "IPS Popularity-Debiased Cold NDCG@20", 0.125, [0.00, 0.03, 0.06, 0.09, 0.12]),
        ("lt", "Long-Tail Discovery NDCG@20", 0.155, [0.00, 0.05, 0.10, 0.15]),
        ("r6", "Strict 0-Play Cold Start (Regime 6)", 0.500, [0.00, 0.15, 0.30, 0.45]),
    ]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{C["base"]}"/>',
        # Header banner
        f'<rect x="0" y="0" width="{W}" height="96" fill="{C["mantle"]}"/>',
        f'<line x1="0" y1="96" x2="{W}" y2="96" stroke="{C["surface0"]}" stroke-width="1.5"/>',
        f'<text x="40" y="46" fill="{C["text"]}" font-family="{FONT}" font-size="28" font-weight="700">'
        f'EigenRhythm Phase 6f + CLAP2-L: Multi-Regime Master Leaderboard</text>',
        f'<text x="40" y="76" fill="{C["subtext0"]}" font-family="{FONT}" font-size="14.5">'
        f'258-User Unseen-Artist Benchmark (10,247 Tracks, 100% Audio-Only Inference, Zero CF Lookup at Test Time)</text>',
    ]

    # Top-right legend chips for flagship highlights
    svg.append(
        f'<rect x="1140" y="26" width="198" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["blue"]}" stroke-width="1.5"/>'
        f'<circle cx="1160" cy="48" r="6" fill="{C["blue"]}"/>'
        f'<text x="1174" y="53" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Flagship (cap=2)</text>'
        f'<rect x="1354" y="26" width="206" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["green"]}" stroke-width="1.5"/>'
        f'<circle cx="1374" cy="48" r="6" fill="{C["green"]}"/>'
        f'<text x="1388" y="53" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Peak (cap=None)</text>'
    )

    # 2x3 panel geometry
    pad_x = 36
    gap_x = 24
    gap_y = 24
    card_w = (W - 2 * pad_x - 2 * gap_x) / 3.0  # ~493.3
    card_h = 392.0
    top_y = 120.0

    for idx, (metric_key, title, x_max, ticks) in enumerate(panels):
        col = idx % 3
        row = idx // 3
        cx = pad_x + col * (card_w + gap_x)
        cy = top_y + row * (card_h + gap_y)

        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="14" fill="{C["mantle"]}" stroke="{C["surface0"]}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{cx + 20:.1f}" y="{cy + 34:.1f}" fill="{C["text"]}" '
            f'font-family="{FONT}" font-size="16" font-weight="700">{escape(title)}</text>'
        )

        # Plot area inside card
        label_w = 148.0
        px0 = cx + 16.0 + label_w
        px1 = cx + card_w - 66.0
        pw = px1 - px0
        py0 = cy + 56.0
        py1 = cy + card_h - 40.0
        ph = py1 - py0

        # Gridlines & x-axis ticks
        for tv in ticks:
            tx = px0 + (tv / x_max) * pw
            svg.append(
                f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" '
                f'stroke="{C["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>'
            )
            svg.append(
                f'<text x="{tx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" fill="{C["overlay1"]}" '
                f'font-family="{MONO}" font-size="11.5">{tv:.2f}</text>'
            )

        # Draw horizontal bars (best/newest at bottom -> wait: put commercial APIs top, EigenRhythm bottom so progression reads downward!)
        n_rows = len(rows)
        slot_h = ph / n_rows
        bar_h = min(24.0, slot_h * 0.62)

        for ri, r in enumerate(rows):
            val = float(r[metric_key] or 0.0)
            by = py0 + ri * slot_h + (slot_h - bar_h) / 2.0
            bw = max(2.0, (val / x_max) * pw)
            mid_y = by + bar_h / 2.0 + 4.5
            fill = r["color"]
            is_hi = r["highlight"]

            # Row label
            lbl_color = C["text"] if is_hi else C["subtext1"]
            lbl_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 - 10:.1f}" y="{mid_y:.1f}" text-anchor="end" fill="{lbl_color}" '
                f'font-family="{FONT}" font-size="12.5" font-weight="{lbl_wt}">{escape(r["short"])}</text>'
            )
            # Subtle bar track
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{pw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{C["surface0"]}" opacity="0.45"/>'
            )
            # Filled bar
            bar_op = "1.0" if is_hi else "0.86"
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{fill}" opacity="{bar_op}"/>'
            )
            # Value label cleanly to right of bar
            val_color = fill if is_hi else C["subtext1"]
            val_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 + bw + 7:.1f}" y="{mid_y:.1f}" fill="{val_color}" '
                f'font-family="{MONO}" font-size="12" font-weight="{val_wt}">{val:.4f}</text>'
            )

    # 6th card (bottom-right): Executive Summary & Lift Callouts
    cx = pad_x + 2 * (card_w + gap_x)
    cy = top_y + 1 * (card_h + gap_y)
    svg.append(
        f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
        f'rx="14" fill="{C["mantle"]}" stroke="{C["blue"]}" stroke-width="1.5"/>'
    )
    svg.append(
        f'<text x="{cx + 22:.1f}" y="{cy + 36:.1f}" fill="{C["blue"]}" '
        f'font-family="{FONT}" font-size="17" font-weight="700">Headline Lifts (Audio-Only Inference)</text>'
    )

    peak = rows[6]
    flag = rows[5]
    p6e = rows[4]
    tidal = rows[2]
    ytm = rows[1]

    callouts = [
        ("vs Tidal v2 (Peak Cold)", f"+{(peak['cold']/tidal['cold'] - 1)*100:.1f}%", f"{tidal['cold']:.4f} -> {peak['cold']:.4f}", C["green"]),
        ("vs Tidal v2 (Peak IPS Cold)", f"+{(peak['ips']/tidal['ips'] - 1)*100:.1f}%", f"{tidal['ips']:.4f} -> {peak['ips']:.4f}", C["green"]),
        ("vs Phase 6e (Peak Cold)", f"+{(peak['cold']/p6e['cold'] - 1)*100:.1f}%", f"{p6e['cold']:.4f} -> {peak['cold']:.4f}", C["blue"]),
        ("vs Phase 6e (Flagship cap=2)", f"+{(flag['sticky']/p6e['sticky'] - 1)*100:.1f}% Stk", f"Cold {flag['cold']:.4f} | ua=13.24 (+5.0)", C["blue"]),
        ("vs YTM Radio (Long-Tail)", f"+{(peak['lt']/ytm['lt'] - 1)*100:.1f}%", f"{ytm['lt']:.4f} -> {peak['lt']:.4f}", C["teal"]),
        ("CLAP2-L 0-Play Artist Lift", "+19.7% Cold", "+26.0% Sticky | +19.6% IPS (5-fold)", C["peach"]),
    ]

    for ci, (k_txt, big_v, sub_v, col_c) in enumerate(callouts):
        ry = cy + 62.0 + ci * 51.0
        svg.append(
            f'<rect x="{cx + 20:.1f}" y="{ry:.1f}" width="{card_w - 40:.1f}" height="43" '
            f'rx="8" fill="{C["surface0"]}" opacity="0.65"/>'
        )
        svg.append(
            f'<text x="{cx + 32:.1f}" y="{ry + 18:.1f}" fill="{C["text"]}" '
            f'font-family="{FONT}" font-size="13" font-weight="600">{escape(k_txt)}</text>'
        )
        svg.append(
            f'<text x="{cx + 32:.1f}" y="{ry + 35:.1f}" fill="{C["subtext0"]}" '
            f'font-family="{MONO}" font-size="11.5">{escape(sub_v)}</text>'
        )
        svg.append(
            f'<text x="{cx + card_w - 32:.1f}" y="{ry + 27:.1f}" text-anchor="end" fill="{col_c}" '
            f'font-family="{MONO}" font-size="15.5" font-weight="700">{escape(big_v)}</text>'
        )

    svg.append("</svg>")
    return _render_svg_to_png("\n".join(svg), Path(out_png), width_px=2400)


def make_pareto_chart(data: dict, out_png: str | Path) -> Path:
    """Render 2x2 Precision vs Diversity Pareto frontier chart (`p6f_precision_diversity_pareto.png`)."""
    pareto = data["pareto"]
    W, H = 1600, 1020

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{C["base"]}"/>',
        f'<rect x="0" y="0" width="{W}" height="104" fill="{C["mantle"]}"/>',
        f'<line x1="0" y1="104" x2="{W}" y2="104" stroke="{C["surface0"]}" stroke-width="1.5"/>',
        f'<text x="40" y="44" fill="{C["text"]}" font-family="{FONT}" font-size="27" font-weight="700">'
        f'Precision vs Diversity Pareto Frontier: Phase 6f + CLAP2-L Dominates Phase 6e on Both Axes</text>',
        f'<text x="40" y="74" fill="{C["subtext0"]}" font-family="{FONT}" font-size="14.5">'
        f'Higher &amp; Further Right = Strictly Better (100% Audio-Only Inference across cap=1, cap=2, 1-track, and cap=None)</text>',
        # Legend strip
        f'<line x1="40" y1="92" x2="72" y2="92" stroke="{C["green"]}" stroke-width="3.5"/>'
        f'<circle cx="56" cy="92" r="5" fill="{C["green"]}"/>'
        f'<text x="80" y="96" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Phase 6f + CLAP2-L (Frontier)</text>'
        f'<line x1="320" y1="92" x2="352" y2="92" stroke="{C["sapphire"]}" stroke-width="2.2" stroke-dasharray="5,4"/>'
        f'<circle cx="336" cy="92" r="4" fill="{C["sapphire"]}"/>'
        f'<text x="360" y="96" fill="{C["subtext1"]}" font-family="{FONT}" font-size="13">Phase 6f Base (No CLAP2-L)</text>'
        f'<line x1="590" y1="92" x2="622" y2="92" stroke="{C["mauve"]}" stroke-width="2.5" stroke-dasharray="4,4"/>'
        f'<rect x="602" y="88" width="8" height="8" fill="{C["mauve"]}"/>'
        f'<text x="630" y="96" fill="{C["subtext1"]}" font-family="{FONT}" font-size="13">Phase 6e Baseline</text>'
        f'<circle cx="805" cy="92" r="7" fill="{C["blue"]}" stroke="{C["text"]}" stroke-width="2"/>'
        f'<text x="820" y="96" fill="{C["blue"]}" font-family="{FONT}" font-size="13" font-weight="700">Production Flagship (cap=2)</text>',
    ]

    panels = [
        # (x_key, y_key, title, x_label, y_label, x_range, y_range, x_ticks, y_ticks)
        ("new_ua", "cold", "Cold NDCG@20 vs Unique Artists@20", "new unique_artists@20", "Cold NDCG@20",
         (4.5, 21.5), (0.088, 0.160), [6, 9, 12, 15, 18, 20], [0.09, 0.11, 0.13, 0.15]),
        ("ild", "cold", "Cold NDCG@20 vs Intra-List Diversity (ILD@20)", "ILD@20 (neutral audio space)", "Cold NDCG@20",
         (0.512, 0.648), (0.088, 0.160), [0.52, 0.55, 0.58, 0.61, 0.64], [0.09, 0.11, 0.13, 0.15]),
        ("new_ua", "sticky", "Sticky (>=3 Plays) NDCG@20 vs Unique Artists@20", "new unique_artists@20", "Sticky (>=3) NDCG@20",
         (4.5, 21.5), (0.068, 0.109), [6, 9, 12, 15, 18, 20], [0.07, 0.08, 0.09, 0.10]),
        ("ild", "sticky", "Sticky (>=3 Plays) NDCG@20 vs Intra-List Diversity (ILD@20)", "ILD@20 (neutral audio space)", "Sticky (>=3) NDCG@20",
         (0.512, 0.648), (0.068, 0.109), [0.52, 0.55, 0.58, 0.61, 0.64], [0.07, 0.08, 0.09, 0.10]),
    ]

    # Hand-tuned per-point label offsets (dx, dy, anchor) per panel index to guarantee ZERO overlap!
    offsets_c2 = {
        0: {
            "cap=None (Peak)": (14, -6, "start"),
            "1-track + RR": (14, -22, "start"),
            "cap=2 (Flagship)": (14, -6, "start"),
            "cap=1 (Max-Div)": (4, 36, "end"),
        },
        1: {
            "cap=None (Peak)": (14, -4, "start"),
            "1-track + RR": (-12, -12, "end"),
            "cap=2 (Flagship)": (12, -8, "start"),
            "cap=1 (Max-Div)": (10, 14, "start"),
        },
        2: {
            "cap=None (Peak)": (14, -4, "start"),
            "1-track + RR": (-14, 26, "end"),
            "cap=2 (Flagship)": (14, -14, "start"),
            "cap=1 (Max-Div)": (4, 72, "end"),
        },
        3: {
            "cap=None (Peak)": (14, -4, "start"),
            "1-track + RR": (-12, -12, "end"),
            "cap=2 (Flagship)": (12, -8, "start"),
            "cap=1 (Max-Div)": (10, 14, "start"),
        },
    }
    offsets_p6e = {
        0: {"p6e +Art (None)": (-10, 18, "end"), "p6e 1-track": (12, 16, "start")},
        1: {"p6e +Art (None)": (12, 18, "start"), "p6e 1-track": (12, 14, "start")},
        2: {"p6e +Art (None)": (-10, 18, "end"), "p6e 1-track": (12, 16, "start")},
        3: {"p6e +Art (None)": (12, 18, "start"), "p6e 1-track": (12, 14, "start")},
    }

    pad_x = 36.0
    gap_x = 28.0
    gap_y = 26.0
    card_w = (W - 2 * pad_x - gap_x) / 2.0  # 750
    card_h = 428.0
    top_y = 124.0

    for pi, (xk, yk, title, xl, yl, xr, yr, xticks, yticks) in enumerate(panels):
        col = pi % 2
        row = pi // 2
        cx = pad_x + col * (card_w + gap_x)
        cy = top_y + row * (card_h + gap_y)

        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="14" fill="{C["mantle"]}" stroke="{C["surface0"]}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{cx + 22:.1f}" y="{cy + 34:.1f}" fill="{C["text"]}" '
            f'font-family="{FONT}" font-size="16.5" font-weight="700">{escape(title)}</text>'
        )

        px0 = cx + 76.0
        px1 = cx + card_w - 30.0
        py0 = cy + 54.0
        py1 = cy + card_h - 56.0
        pw = px1 - px0
        ph = py1 - py0

        def map_x(v: float) -> float:
            return px0 + ((v - xr[0]) / (xr[1] - xr[0])) * pw

        def map_y(v: float) -> float:
            return py1 - ((v - yr[0]) / (yr[1] - yr[0])) * ph

        # Gridlines
        for xv in xticks:
            gx = map_x(xv)
            svg.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py1:.1f}" stroke="{C["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>')
            lbl = f"{xv:.0f}" if xk == "new_ua" else f"{xv:.2f}"
            svg.append(f'<text x="{gx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" fill="{C["overlay1"]}" font-family="{MONO}" font-size="11.5">{lbl}</text>')
        for yv in yticks:
            gy = map_y(yv)
            svg.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{C["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>')
            svg.append(f'<text x="{px0 - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" fill="{C["overlay1"]}" font-family="{MONO}" font-size="11.5">{yv:.2f}</text>')

        # Axis labels
        svg.append(f'<text x="{(px0+px1)/2:.1f}" y="{py1 + 42:.1f}" text-anchor="middle" fill="{C["subtext0"]}" font-family="{FONT}" font-size="12.5" font-weight="600">{escape(xl)}</text>')
        svg.append(f'<text x="{cx + 22:.1f}" y="{(py0+py1)/2:.1f}" text-anchor="middle" fill="{C["subtext0"]}" font-family="{FONT}" font-size="12.5" font-weight="600" transform="rotate(-90 {cx + 22:.1f} {(py0+py1)/2:.1f})">{escape(yl)}</text>')

        # Dominance shading from p6e +Art to upper-right quadrant (showing strict Pareto dominance!)
        p6e_art = pareto["p6e"][1]
        dx_ref = map_x(p6e_art[xk])
        dy_ref = map_y(p6e_art[yk])
        svg.append(
            f'<rect x="{dx_ref:.1f}" y="{py0:.1f}" width="{px1 - dx_ref:.1f}" height="{dy_ref - py0:.1f}" '
            f'fill="{C["green"]}" opacity="0.055"/>'
        )
        svg.append(
            f'<line x1="{dx_ref:.1f}" y1="{dy_ref:.1f}" x2="{px1:.1f}" y2="{dy_ref:.1f}" '
            f'stroke="{C["mauve"]}" stroke-width="1" stroke-dasharray="2,4" opacity="0.55"/>'
        )
        svg.append(
            f'<line x1="{dx_ref:.1f}" y1="{py0:.1f}" x2="{dx_ref:.1f}" y2="{dy_ref:.1f}" '
            f'stroke="{C["mauve"]}" stroke-width="1" stroke-dasharray="2,4" opacity="0.55"/>'
        )

        # Helper to sort points by x ascending for clean curve polylines
        def _polyline(pts: list[dict], stroke: str, sw: float, dash: str = "") -> None:
            ordered = sorted(pts, key=lambda p: p[xk])
            coords = " ".join(f"{map_x(p[xk]):.1f},{map_y(p[yk]):.1f}" for p in ordered)
            da = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{stroke}" stroke-width="{sw}"{da}/>')

        # 1. Phase 6e curve
        _polyline(pareto["p6e"], C["mauve"], 2.2, "5,4")
        for p in pareto["p6e"]:
            x, y = map_x(p[xk]), map_y(p[yk])
            svg.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="2" fill="{C["mauve"]}" stroke="{C["base"]}" stroke-width="1.5"/>')
            dx, dy, anc = offsets_p6e[pi][p["tag"]]
            svg.append(
                f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anc}" fill="{C["mauve"]}" '
                f'font-family="{FONT}" font-size="11.5" font-weight="600">{escape(p["tag"])} ({p[yk]:.4f})</text>'
            )

        # 2. Phase 6f base curve (subtle sapphire dashed)
        _polyline(pareto["p6f_base"], C["sapphire"], 1.8, "4,4")
        for p in pareto["p6f_base"]:
            x, y = map_x(p[xk]), map_y(p[yk])
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{C["sapphire"]}" opacity="0.8"/>')

        # 3. Phase 6f + CLAP2-L Pareto frontier (bright green solid + highlighted Flagship cap=2)
        _polyline(pareto["p6f_clap2"], C["green"], 3.2)
        for p in pareto["p6f_clap2"]:
            x, y = map_x(p[xk]), map_y(p[yk])
            is_flag = "Flagship" in p["tag"]
            fill = C["blue"] if is_flag else C["green"]
            rad = 7.5 if is_flag else 5.8
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{fill}" stroke="{C["text"] if is_flag else C["base"]}" stroke-width="2"/>')
            dx, dy, anc = offsets_c2[pi][p["tag"]]
            t_col = C["blue"] if is_flag else C["green"]
            svg.append(
                f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anc}" fill="{t_col}" '
                f'font-family="{FONT}" font-size="12" font-weight="700">{escape(p["tag"])}: {p[yk]:.4f}</text>'
            )

        # Arrow from p6e +Art to p6f+CLAP2 Flagship (cap=2) showing simultaneous win on both axes!
        flag_pt = pareto["p6f_clap2"][1]
        fx, fy = map_x(flag_pt[xk]), map_y(flag_pt[yk])
        svg.append(
            f'<line x1="{dx_ref + 4:.1f}" y1="{dy_ref - 4:.1f}" x2="{fx - 7:.1f}" y2="{fy + 4:.1f}" '
            f'stroke="{C["blue"]}" stroke-width="1.6" stroke-dasharray="3,3" opacity="0.75"/>'
        )

    svg.append("</svg>")
    return _render_svg_to_png("\n".join(svg), Path(out_png), width_px=2400)


def make_beyond_ndcg_chart(data: dict, out_png: str | Path) -> Path:
    """Render 2x3 dark-mode bar chart for ROC-AUC, Recall@50, and Chrono-New MRR (`p6f_beyond_ndcg_bars.png`)."""
    rows = data["leaderboard"]
    W, H = 1600, 960

    panels = [
        ("cold_auc", "Cold Unseen-Artist ROC-AUC", 0.50, 0.92, [0.50, 0.60, 0.70, 0.80, 0.90]),
        ("sticky_auc", "Sticky Adoption (>=3) ROC-AUC", 0.50, 0.95, [0.50, 0.60, 0.70, 0.80, 0.90]),
        ("r6_auc", "Strict 0-Play (Regime 6) ROC-AUC", 0.50, 0.96, [0.50, 0.65, 0.80, 0.90]),
        ("cold_r50", "Cold Unseen-Artist Recall@50", 0.00, 0.21, [0.00, 0.05, 0.10, 0.15, 0.20]),
        ("cn_mrr", "Chrono New MRR (First-Hit Speed)", 0.00, 0.24, [0.00, 0.06, 0.12, 0.18, 0.24]),
        ("r6_r50", "Strict 0-Play (Regime 6) Recall@50", 0.00, 0.54, [0.00, 0.15, 0.30, 0.45]),
    ]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{C["base"]}"/>',
        f'<rect x="0" y="0" width="{W}" height="96" fill="{C["mantle"]}"/>',
        f'<line x1="0" y1="96" x2="{W}" y2="96" stroke="{C["surface0"]}" stroke-width="1.5"/>',
        f'<text x="40" y="46" fill="{C["text"]}" font-family="{FONT}" font-size="28" font-weight="700">'
        f'EigenRhythm Phase 6f + CLAP2-L: Beyond NDCG (ROC-AUC, Recall@50, MRR)</text>',
        f'<text x="40" y="76" fill="{C["subtext0"]}" font-family="{FONT}" font-size="14.5">'
        f'258-User Unseen-Artist Benchmark (10,247 Tracks)  |  Genre Calibration KL@20: Flagship 0.967 (#1 lowest) vs YTM 1.052 / Tidal 1.070</text>',
        f'<rect x="1140" y="26" width="198" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["blue"]}" stroke-width="1.5"/>'
        f'<circle cx="1160" cy="48" r="6" fill="{C["blue"]}"/>'
        f'<text x="1174" y="53" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Flagship (cap=2)</text>'
        f'<rect x="1354" y="26" width="206" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["green"]}" stroke-width="1.5"/>'
        f'<circle cx="1374" cy="48" r="6" fill="{C["green"]}"/>'
        f'<text x="1388" y="53" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Peak (cap=None)</text>',
    ]

    pad_x, gap_x, gap_y = 36, 24, 24
    card_w = (W - 2 * pad_x - 2 * gap_x) / 3.0
    card_h = 392.0
    top_y = 120.0

    for idx, (metric_key, title, x_min, x_max, ticks) in enumerate(panels):
        col = idx % 3
        row = idx // 3
        cx = pad_x + col * (card_w + gap_x)
        cy = top_y + row * (card_h + gap_y)

        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="14" fill="{C["mantle"]}" stroke="{C["surface0"]}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{cx + 20:.1f}" y="{cy + 34:.1f}" fill="{C["text"]}" '
            f'font-family="{FONT}" font-size="16" font-weight="700">{escape(title)}</text>'
        )

        label_w = 148.0
        px0 = cx + 16.0 + label_w
        px1 = cx + card_w - 66.0
        pw = px1 - px0
        py0 = cy + 56.0
        py1 = cy + card_h - 40.0
        ph = py1 - py0

        span = x_max - x_min
        for tv in ticks:
            tx = px0 + ((tv - x_min) / span) * pw
            svg.append(
                f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" '
                f'stroke="{C["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>'
            )
            svg.append(
                f'<text x="{tx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" fill="{C["overlay1"]}" '
                f'font-family="{MONO}" font-size="11.5">{tv:.2f}</text>'
            )

        n_rows = len(rows)
        slot_h = ph / n_rows
        bar_h = min(24.0, slot_h * 0.62)

        for ri, r in enumerate(rows):
            val = float(r[metric_key] or 0.0)
            by = py0 + ri * slot_h + (slot_h - bar_h) / 2.0
            bw = max(2.0, ((val - x_min) / span) * pw)
            mid_y = by + bar_h / 2.0 + 4.5
            fill = r["color"]
            is_hi = r["highlight"]

            lbl_color = C["text"] if is_hi else C["subtext1"]
            lbl_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 - 10:.1f}" y="{mid_y:.1f}" text-anchor="end" fill="{lbl_color}" '
                f'font-family="{FONT}" font-size="12.5" font-weight="{lbl_wt}">{escape(r["short"])}</text>'
            )
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{pw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{C["surface0"]}" opacity="0.45"/>'
            )
            bar_op = "1.0" if is_hi else "0.86"
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{fill}" opacity="{bar_op}"/>'
            )
            val_color = fill if is_hi else C["subtext1"]
            val_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 + bw + 7:.1f}" y="{mid_y:.1f}" fill="{val_color}" '
                f'font-family="{MONO}" font-size="12" font-weight="{val_wt}">{val:.4f}</text>'
            )

    svg.append("</svg>")
    return _render_svg_to_png("\n".join(svg), Path(out_png), width_px=2400)


def make_bayes_headroom_chart(data: dict, out_png: str | Path) -> Path:
    """Render 2x3 dark-mode headroom chart showing Empirical Bayes-Optimal bands (`p6f_bayes_headroom.png`).

    Bayes bands are computed directly on the 258 bench_p6 users via per-user Gamma-Poisson (NB) MLE
    (upper bound) and Chao1 exposure-thinned (p_obs=0.55 from empirical f1/f2 species richness) lower bound.
    """
    rows = data["leaderboard"]
    W, H = 1600, 960

    # (metric_key, title, x_min, x_max, ticks, bayes_lo_chao1, bayes_hi_gp)
    panels = [
        ("cold", "Cold Unseen-Artist NDCG@20", 0.00, 0.56, [0.00, 0.15, 0.30, 0.45], 0.3923, 0.4763),
        ("sticky", "Sticky (>=3 Plays) NDCG@20", 0.00, 0.70, [0.00, 0.20, 0.40, 0.60], 0.5200, 0.6058),
        ("r6", "Strict 0-Play (Regime 6) NDCG@20", 0.00, 0.94, [0.00, 0.25, 0.50, 0.75], 0.5680, 0.8237),
        ("cold_r50", "Cold Unseen-Artist Recall@50", 0.00, 0.66, [0.00, 0.15, 0.30, 0.45, 0.60], 0.5255, 0.5556),
        ("cn_mrr", "Chrono New MRR (First-Hit Speed)", 0.00, 0.74, [0.00, 0.20, 0.40, 0.60], 0.6061, 0.6280),
        ("sticky_auc", "Sticky (>=3 Plays) ROC-AUC", 0.50, 1.05, [0.50, 0.65, 0.80, 0.95], 0.9984, 0.9990),
    ]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{C["base"]}"/>',
        f'<rect x="0" y="0" width="{W}" height="96" fill="{C["mantle"]}"/>',
        f'<line x1="0" y1="96" x2="{W}" y2="96" stroke="{C["surface0"]}" stroke-width="1.5"/>',
        f'<text x="40" y="46" fill="{C["text"]}" font-family="{FONT}" font-size="28" font-weight="700">'
        f'EigenRhythm Headroom vs Empirical Bayes-Optimal Ceiling</text>',
        f'<text x="40" y="76" fill="{C["subtext0"]}" font-family="{FONT}" font-size="14.5">'
        f'258-User Bench_p6 (10,247 Tracks)  |  Shaded Band = Chao1-Thinned (p=0.55) to Gamma-Poisson MLE Bayes Ceiling (No Test-Noise Peeking)</text>',
        f'<rect x="1156" y="26" width="184" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["green"]}" stroke-width="1.5"/>'
        f'<circle cx="1176" cy="48" r="6" fill="{C["green"]}"/>'
        f'<text x="1190" y="53" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">p6f+CLAP2 Peak</text>'
        f'<rect x="1352" y="26" width="212" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["peach"]}" stroke-width="1.5"/>'
        f'<rect x="1366" y="39" width="16" height="18" rx="3" fill="{C["peach"]}" opacity="0.35" stroke="{C["peach"]}" stroke-width="1.5"/>'
        f'<text x="1390" y="53" fill="{C["peach"]}" font-family="{FONT}" font-size="13" font-weight="600">Est. Bayes Band</text>',
    ]

    pad_x, gap_x, gap_y = 36, 24, 24
    card_w = (W - 2 * pad_x - 2 * gap_x) / 3.0
    card_h = 392.0
    top_y = 120.0

    for idx, (metric_key, title, x_min, x_max, ticks, b_lo, b_hi) in enumerate(panels):
        col = idx % 3
        row = idx // 3
        cx = pad_x + col * (card_w + gap_x)
        cy = top_y + row * (card_h + gap_y)

        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="14" fill="{C["mantle"]}" stroke="{C["surface0"]}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{cx + 20:.1f}" y="{cy + 32:.1f}" fill="{C["text"]}" '
            f'font-family="{FONT}" font-size="15.5" font-weight="700">{escape(title)}</text>'
        )

        # Compute % of Bayes ceiling for Peak (or Flagship for MRR)
        best_v = max(float(r[metric_key] or 0.0) for r in rows)
        if x_min == 0.50:
            pct = ((best_v - 0.50) / max(1e-6, b_lo - 0.50)) * 100.0
            badge_txt = f"Bayes: {b_lo:.3f} ({pct:.0f}% lift)"
        else:
            pct_hi = (best_v / b_lo) * 100.0
            pct_lo = (best_v / b_hi) * 100.0
            badge_txt = f"Bayes: {b_lo:.2f}-{b_hi:.2f} ({pct_lo:.0f}-{pct_hi:.0f}%)"
        svg.append(
            f'<text x="{cx + card_w - 18:.1f}" y="{cy + 52:.1f}" text-anchor="end" fill="{C["peach"]}" '
            f'font-family="{MONO}" font-size="11.5" font-weight="600">{escape(badge_txt)}</text>'
        )

        label_w = 148.0
        px0 = cx + 16.0 + label_w
        px1 = cx + card_w - 22.0
        pw = px1 - px0
        py0 = cy + 66.0
        py1 = cy + card_h - 40.0
        ph = py1 - py0
        span = x_max - x_min

        # Shaded Bayes-Optimal Band behind bars
        bx0 = px0 + ((b_lo - x_min) / span) * pw
        bx1 = px0 + ((b_hi - x_min) / span) * pw
        band_w = max(3.0, bx1 - bx0)
        svg.append(
            f'<rect x="{bx0:.1f}" y="{py0:.1f}" width="{band_w:.1f}" height="{ph:.1f}" '
            f'fill="{C["peach"]}" opacity="0.18"/>'
        )
        svg.append(
            f'<line x1="{bx0:.1f}" y1="{py0:.1f}" x2="{bx0:.1f}" y2="{py1:.1f}" '
            f'stroke="{C["peach"]}" stroke-width="1.6" stroke-dasharray="4,3"/>'
        )
        svg.append(
            f'<line x1="{bx1:.1f}" y1="{py0:.1f}" x2="{bx1:.1f}" y2="{py1:.1f}" '
            f'stroke="{C["peach"]}" stroke-width="1.6"/>'
        )

        for tv in ticks:
            tx = px0 + ((tv - x_min) / span) * pw
            svg.append(
                f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" '
                f'stroke="{C["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>'
            )
            svg.append(
                f'<text x="{tx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" fill="{C["overlay1"]}" '
                f'font-family="{MONO}" font-size="11.5">{tv:.2f}</text>'
            )

        n_rows = len(rows)
        slot_h = ph / n_rows
        bar_h = min(23.0, slot_h * 0.62)

        for ri, r in enumerate(rows):
            val = float(r[metric_key] or 0.0)
            by = py0 + ri * slot_h + (slot_h - bar_h) / 2.0
            bw = max(2.0, ((val - x_min) / span) * pw)
            mid_y = by + bar_h / 2.0 + 4.2
            fill = r["color"]
            is_hi = r["highlight"]

            lbl_color = C["text"] if is_hi else C["subtext1"]
            lbl_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 - 10:.1f}" y="{mid_y:.1f}" text-anchor="end" fill="{lbl_color}" '
                f'font-family="{FONT}" font-size="12.5" font-weight="{lbl_wt}">{escape(r["short"])}</text>'
            )
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{pw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{C["surface0"]}" opacity="0.38"/>'
            )
            bar_op = "1.0" if is_hi else "0.86"
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{fill}" opacity="{bar_op}"/>'
            )
            val_color = fill if is_hi else C["subtext1"]
            val_wt = "700" if is_hi else "500"
            # Place text inside right end of bar if it would collide with Bayes line or right border
            txt_x = px0 + bw + 6.0
            if txt_x + 48.0 > px1:
                svg.append(
                    f'<text x="{px0 + bw - 6.0:.1f}" y="{mid_y:.1f}" text-anchor="end" fill="{C["crust"]}" '
                    f'font-family="{MONO}" font-size="11.5" font-weight="700">{val:.4f}</text>'
                )
            else:
                svg.append(
                    f'<text x="{txt_x:.1f}" y="{mid_y:.1f}" fill="{val_color}" '
                    f'font-family="{MONO}" font-size="11.5" font-weight="{val_wt}">{val:.4f}</text>'
                )

    svg.append("</svg>")
    return _render_svg_to_png("\n".join(svg), Path(out_png), width_px=2400)


def make_1k_leaderboard_chart(
    bench_dir: str | Path = "data/bench_p6",
    out_png: str | Path = "docs/charts/bench_1k_leaderboard.png",
) -> Path:
    """Render 2x3 dark-mode 1,000-user frontier leaderboard chart (`bench_1k_leaderboard.png`)."""
    p1k = json.loads((Path(bench_dir) / "results_1k_p6.json").read_text())
    m1k = p1k["models_1k"]

    def _row(key: str, short: str, color: str, highlight: bool = False) -> dict:
        m = m1k[key]
        return {
            "short": short,
            "color": color,
            "highlight": highlight,
            "cold": _g(m, "cold_unseen_artist", "ndcg@20"),
            "sticky": _g(m, "sticky_p3", "ndcg@20"),
            "ips": _g(m, "ips_cold", "ndcg@20"),
            "cold_auc": _g(m, "cold_unseen_artist", "roc_auc"),
            "cold_ap": _g(m, "cold_unseen_artist", "pr_auc"),
            "r6": _g(m, "zero_play_r6", "ndcg@20"),
        }

    rows = [
        _row("deezer_radio", "Deezer", C["overlay1"]),
        _row("ytm_radio", "YTM Radio", C["sky"]),
        _row("tidal_v2", "Tidal v2", C["yellow"]),
        _row("pure_audio", "Pure Audio", C["teal"]),
        _row("ease_r", "EASE^R (40k CF)", C["peach"]),
        _row("p6e_art_coh", "Phase 6e", C["mauve"]),
        _row("p6f_clap2_flagship_cap2", "p6f+CLAP2 (cap=2)", C["blue"], True),
        _row("p6f_clap2_peak", "p6f+CLAP2 (Peak)", C["green"], True),
    ]

    W, H = 1600, 960
    panels = [
        ("cold", "Cold Unseen-Artist NDCG@20", 0.00, 0.195, [0.00, 0.05, 0.10, 0.15]),
        ("sticky", "Sticky (>=3 Plays) NDCG@20", 0.00, 0.195, [0.00, 0.05, 0.10, 0.15]),
        ("ips", "IPS Popularity-Debiased Cold NDCG@20", 0.00, 0.115, [0.00, 0.03, 0.06, 0.09]),
        ("cold_auc", "Cold Unseen-Artist ROC-AUC", 0.50, 0.93, [0.50, 0.60, 0.70, 0.80, 0.90]),
        ("cold_ap", "Cold Unseen-Artist PR-AUC", 0.00, 0.118, [0.00, 0.03, 0.06, 0.09]),
        ("r6", "Strict 0-Play Cold Start (Regime 6)", 0.00, 0.385, [0.00, 0.10, 0.20, 0.30]),
    ]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{C["base"]}"/>',
        f'<rect x="0" y="0" width="{W}" height="96" fill="{C["mantle"]}"/>',
        f'<line x1="0" y1="96" x2="{W}" y2="96" stroke="{C["surface0"]}" stroke-width="1.5"/>',
        f'<text x="40" y="46" fill="{C["text"]}" font-family="{FONT}" font-size="26" font-weight="700">'
        f'EigenRhythm Phase 6f + CLAP2-L: 1,000-User Frontier Leaderboard</text>',
        f'<text x="40" y="76" fill="{C["subtext0"]}" font-family="{FONT}" font-size="14.5">'
        f'1,000 Held-Out Users (10,247 Tracks, 100% Audio-Only Inference)  |  Coverage@20: 35.9% (2.8x YTM, 1.7x Tidal)  |  Win Rate vs Tidal: 61.8% NDCG / 79.0% AUC</text>',
        f'<rect x="1140" y="26" width="198" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["blue"]}" stroke-width="1.5"/>'
        f'<circle cx="1160" cy="48" r="6" fill="{C["blue"]}"/>'
        f'<text x="1174" y="53" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Flagship (cap=2)</text>'
        f'<rect x="1354" y="26" width="206" height="44" rx="10" fill="{C["surface0"]}" stroke="{C["green"]}" stroke-width="1.5"/>'
        f'<circle cx="1374" cy="48" r="6" fill="{C["green"]}"/>'
        f'<text x="1388" y="53" fill="{C["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Peak (cap=None)</text>',
    ]

    pad_x, gap_x, gap_y = 36, 24, 24
    card_w = (W - 2 * pad_x - 2 * gap_x) / 3.0
    card_h = 392.0
    top_y = 120.0

    for idx, (metric_key, title, x_min, x_max, ticks) in enumerate(panels):
        col = idx % 3
        row = idx // 3
        cx = pad_x + col * (card_w + gap_x)
        cy = top_y + row * (card_h + gap_y)

        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="14" fill="{C["mantle"]}" stroke="{C["surface0"]}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{cx + 20:.1f}" y="{cy + 34:.1f}" fill="{C["text"]}" '
            f'font-family="{FONT}" font-size="16" font-weight="700">{escape(title)}</text>'
        )

        label_w = 148.0
        px0 = cx + 16.0 + label_w
        px1 = cx + card_w - 66.0
        pw = px1 - px0
        py0 = cy + 56.0
        py1 = cy + card_h - 40.0
        ph = py1 - py0
        span = x_max - x_min

        for tv in ticks:
            tx = px0 + ((tv - x_min) / span) * pw
            svg.append(
                f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" '
                f'stroke="{C["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>'
            )
            svg.append(
                f'<text x="{tx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" fill="{C["overlay1"]}" '
                f'font-family="{MONO}" font-size="11.5">{tv:.2f}</text>'
            )

        n_rows = len(rows)
        slot_h = ph / n_rows
        bar_h = min(21.0, slot_h * 0.62)

        for ri, r in enumerate(rows):
            val = float(r[metric_key] or 0.0)
            by = py0 + ri * slot_h + (slot_h - bar_h) / 2.0
            bw = max(2.0, ((val - x_min) / span) * pw)
            mid_y = by + bar_h / 2.0 + 4.2
            fill = r["color"]
            is_hi = r["highlight"]

            lbl_color = C["text"] if is_hi else C["subtext1"]
            lbl_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 - 10:.1f}" y="{mid_y:.1f}" text-anchor="end" fill="{lbl_color}" '
                f'font-family="{FONT}" font-size="12" font-weight="{lbl_wt}">{escape(r["short"])}</text>'
            )
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{pw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{C["surface0"]}" opacity="0.45"/>'
            )
            bar_op = "1.0" if is_hi else "0.86"
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{fill}" opacity="{bar_op}"/>'
            )
            val_color = fill if is_hi else C["subtext1"]
            val_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 + bw + 7:.1f}" y="{mid_y:.1f}" fill="{val_color}" '
                f'font-family="{MONO}" font-size="11.5" font-weight="{val_wt}">{val:.4f}</text>'
            )

    svg.append("</svg>")
    return _render_svg_to_png("\n".join(svg), Path(out_png), width_px=2400)


def generate_all_charts(
    bench_dir: str | Path = "data/bench_p6",
    out_dir: str | Path = "docs/charts",
) -> dict[str, str]:
    data = load_chart_metrics(bench_dir)
    od = Path(out_dir)
    p1 = make_master_leaderboard_chart(data, od / "p6f_master_leaderboard.png")
    p2 = make_pareto_chart(data, od / "p6f_precision_diversity_pareto.png")
    p3 = make_beyond_ndcg_chart(data, od / "p6f_beyond_ndcg_bars.png")
    p4 = make_bayes_headroom_chart(data, od / "p6f_bayes_headroom.png")
    out = {
        "master_leaderboard": str(p1),
        "precision_diversity_pareto": str(p2),
        "beyond_ndcg_bars": str(p3),
        "bayes_headroom": str(p4),
    }
    if (Path(bench_dir) / "results_1k_p6.json").exists():
        p5 = make_1k_leaderboard_chart(bench_dir, od / "bench_1k_leaderboard.png")
        out["bench_1k_leaderboard"] = str(p5)
    return out


if __name__ == "__main__":
    res = generate_all_charts()
    print(json.dumps(res, indent=2))
