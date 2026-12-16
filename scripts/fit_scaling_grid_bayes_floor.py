#!/usr/bin/env python3
"""Fit Chinchilla `L_inf` Bayes-floor scaling laws on the completed 12-cell `#578` grid.

Reads all 12 `(N_params, D_samples)` cells under `data/scaling_grid/scale_*`,
the full-step convergence reference (`ref_scale_25m_d0125_full`), and the production
`encoder_v2_base` eval suite (`encoder_v2_base_eval_suite.json`), runs
`eval_harness.fit_chinchilla_bayes_floor` with bootstrap CIs on:
  1. Held-out Stage-1 distillation loss (`val_loss_total` + per-teacher heads)
  2. Held-out downstream `bench_p6` `bits_per_play` — Pure Audio (`0%-CF`)
  3. Held-out downstream `bench_p6` `bits_per_play` — `stage1_multihead_cold` (`S1+CF`)

Outputs full JSON to `data/scaling_grid/scaling_law_bayes_floor.json` and optionally
renders a warm-paper (`#faf9f5` / `#d94e2a`) summary figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from eigenrhythm.bench.eval_harness import fit_chinchilla_bayes_floor

EXPECTED_CELLS: tuple[str, ...] = (
    "scale_25m_d0125",
    "scale_25m_d0250",
    "scale_25m_d0500",
    "scale_25m_d1000",
    "scale_125m_d0125",
    "scale_125m_d0250",
    "scale_125m_d0500",
    "scale_125m_d1000",
    "scale_250m_d0125",
    "scale_250m_d0250",
    "scale_250m_d0500",
    "scale_250m_d1000",
)


def _pct_of_bayes_from_ci(
    loss_val: float,
    uniform_bits: float,
    l_inf: float,
    l_inf_ci: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute `(U - L) / (U - L_inf)` with exact monotonic CI bounds from `L_inf_ci`."""
    denom = float(uniform_bits) - float(l_inf)
    pct = float((float(uniform_bits) - float(loss_val)) / denom) if denom > 1e-12 else None
    ci_lo = None
    ci_hi = None
    if l_inf_ci is not None:
        lo_li = float(l_inf_ci["ci_lo"])
        hi_li = float(l_inf_ci["ci_hi"])
        bound_a = float((float(uniform_bits) - float(loss_val)) / (float(uniform_bits) - lo_li)) if float(uniform_bits) - lo_li > 1e-12 else None
        bound_b = float((float(uniform_bits) - float(loss_val)) / (float(uniform_bits) - hi_li)) if float(uniform_bits) - hi_li > 1e-12 else None
        if bound_a is not None and bound_b is not None:
            ci_lo, ci_hi = min(bound_a, bound_b), max(bound_a, bound_b)
        else:
            ci_lo, ci_hi = bound_a, bound_b
    return {
        "loss": float(loss_val),
        "uniform_bits": float(uniform_bits),
        "L_inf": float(l_inf),
        "bits_saved_vs_uniform": float(uniform_bits) - float(loss_val),
        "max_reducible_bits": denom,
        "headroom_to_L_inf_bits": float(loss_val) - float(l_inf),
        "pct_of_bayes_optimal": pct,
        "pct_of_bayes_optimal_ci_lo": ci_lo,
        "pct_of_bayes_optimal_ci_hi": ci_hi,
    }


def _bootstrap_param_cis(
    measurements: list[tuple[float, float, float]],
    *,
    n_restarts: int = 32,
    n_boot: int = 500,
    seed: int = 7,
) -> dict[str, dict[str, float | None]]:
    """Bootstrap 95% percentile CIs for `(L_inf, alpha, beta)` using `fit_chinchilla_bayes_floor`."""
    # `fit_chinchilla_bayes_floor` already returns exact bootstrap CI for `L_inf` and `pct_of_bayes_optimal`;
    # run paired resamples on the exact same solver to also report `(alpha, beta)` CIs cleanly.
    from eigenrhythm.bench.eval_harness import _fit_chinchilla_single  # noqa: PLC2701

    n_arr = np.asarray([m[0] for m in measurements], dtype=np.float64)
    d_arr = np.asarray([m[1] for m in measurements], dtype=np.float64)
    l_arr = np.asarray([m[2] for m in measurements], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    base = _fit_chinchilla_single(
        n_arr,
        d_arr,
        l_arr,
        huber_delta=0.05,
        rng=rng,
        n_restarts=int(n_restarts),
        alpha_bounds=(1e-3, 5.0),
        beta_bounds=(1e-3, 5.0),
    )
    warm = (base["L_inf"], base["A"], base["alpha"], base["B"], base["beta"])
    m_len = len(l_arr)
    draws: dict[str, list[float]] = {"L_inf": [], "alpha": [], "beta": []}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, m_len, size=m_len)
        for _attempt in range(12):
            if len(np.unique(idx)) >= 5 and float(np.ptp(np.log(n_arr[idx]))) > 1e-12 and float(np.ptp(np.log(d_arr[idx]))) > 1e-12:
                break
            idx = rng.integers(0, m_len, size=m_len)
        if float(np.ptp(np.log(n_arr[idx]))) <= 1e-12 or float(np.ptp(np.log(d_arr[idx]))) <= 1e-12:
            continue
        bf = _fit_chinchilla_single(
            n_arr[idx],
            d_arr[idx],
            l_arr[idx],
            huber_delta=0.05,
            rng=rng,
            n_restarts=2,
            alpha_bounds=(1e-3, 5.0),
            beta_bounds=(1e-3, 5.0),
            warm_params=(warm,),
            use_grid=False,
        )
        draws["L_inf"].append(float(bf["L_inf"]))
        draws["alpha"].append(float(bf["alpha"]))
        draws["beta"].append(float(bf["beta"]))

    out: dict[str, dict[str, float | None]] = {}
    for k, vals in draws.items():
        if not vals:
            out[k] = {
                "point": float(base[k]),
                "boot_mean": None,
                "boot_median": None,
                "ci_lo": None,
                "ci_hi": None,
                "std": None,
                "n_boot": 0,
            }
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "point": float(base[k]),
            "boot_mean": float(np.mean(arr)),
            "boot_median": float(np.median(arr)),
            "ci_lo": float(np.quantile(arr, 0.025)),
            "ci_hi": float(np.quantile(arr, 0.975)),
            "std": float(np.std(arr)),
            "n_boot": int(len(arr)),
        }
    return out


def load_grid_cells(grid_dir: Path) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for cid in EXPECTED_CELLS:
        cdir = grid_dir / cid
        tm = json.loads((cdir / "training_metrics.json").read_text(encoding="utf-8"))
        pf = json.loads((cdir / "preflight_report.json").read_text(encoding="utf-8"))
        p6 = json.loads((cdir / "p6_eval.json").read_text(encoding="utf-8"))
        s1v = tm["stage1_val"]
        s1h = tm.get("stage1_history", [])
        s2h = tm.get("stage2_history", [])
        n_params = tm["n_params"]
        checks = pf.get("checks", {})
        cells.append(
            {
                "cell_id": cid,
                "model_tier": cid.split("_")[1],
                "data_fraction": float(tm["data_fraction"]),
                "n_params_serving": int(n_params["serving"]),
                "n_params_total": int(n_params["total"]),
                "n_train_s1": int(tm["n_train_s1"]),
                "n_val_s1": int(tm["n_val_s1"]),
                "batch_size": int(pf["batch_size"]),
                "steps_stage1": int(s1h[-1]["step"]) if s1h else None,
                "steps_stage2": int(s2h[-1]["step"]) if s2h else None,
                "stage1_wall_s": float(tm["stage1_wall_s"]),
                "stage2_wall_s": float(tm["stage2_wall_s"]),
                "preflight_passed": bool(pf.get("passed", False)),
                "zero_leakage_overlaps": int(checks.get("zero_leakage", {}).get("n_overlaps", -1)),
                "dead_grad_frac": float(checks.get("neural_health", {}).get("dead_grad_frac", float("nan"))),
                "stage1_val": {k: float(v) for k, v in s1v.items() if isinstance(v, (int, float))},
                "stage2_final_loss": float(tm["stage2_last"]["loss_total"]),
                "stage2_invariance_max_diff": float(max(tm.get("stage2_invariance_diffs", {"_": 0.0}).values())),
                "p6_eval": p6,
            }
        )
    return cells


def render_svg_chart(result: dict[str, Any], out_svg: Path) -> None:
    """Render a zero-dependency warm-paper (`#faf9f5` / `#d94e2a`) 3-panel scaling SVG."""
    import html
    import math

    bg = "#faf9f5"
    accent = "#d94e2a"
    ink = "#1f1d1a"
    muted = "#6e685f"
    grid_c = "#e3ded5"
    tier_colors = {"25m": "#8c7a6b", "125m": "#2f5d62", "250m": accent}
    tier_labels = {"25m": "24.8M (25M)", "125m": "125.0M (125M)", "250m": "284.0M (250M+)"}

    cells = result["cells"]
    prod = result["production_reference"]["bench_p6"]
    w, h = 1260, 430
    panels = [
        (
            "Stage-1 Held-Out Distillation Loss",
            "val_loss_total (1,822 tracks)",
            lambda c: c["stage1_val"]["val_loss_total"],
            result["fits"]["stage1_val_loss_total"],
            None,
        ),
        (
            "bench_p6 Pure Audio (0%-CF)",
            "held-out bits / play",
            lambda c: c["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"],
            result["fits"]["bench_p6_pure_audio_0pct_cf"],
            ("prod 125M (20k/6k)", prod["pure_audio_0pct_cf"]["bits_per_play"]),
        ),
        (
            "bench_p6 Multi-Head Cold (S1+CF)",
            "held-out bits / play",
            lambda c: c["p6_eval"]["stage1_multihead_cold"]["bits_per_play"],
            result["fits"]["bench_p6_s1_plus_cf"],
            ("prod 125M (20k/6k)", prod["stage1_multihead_cold"]["bits_per_play"]),
        ),
    ]

    d_min, d_max = 11_000.0, 145_000.0
    lx0, lx1 = math.log(d_min), math.log(d_max)
    pw, ph = 345.0, 275.0
    top_y = 72.0
    left_xs = [68.0, 478.0, 888.0]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{bg}"/>',
        f'<text x="{w/2:.1f}" y="30" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" '
        f'font-size="16" font-weight="700" fill="{ink}">EigenRhythm v2 Chinchilla (N, D) Scaling Grid &amp; Bayes Floor (12 Cells)</text>',
    ]

    for idx, (title, ylabel, getter, fit_obj, prod_pt) in enumerate(panels):
        px = left_xs[idx]
        ys_all = [float(getter(c)) for c in cells]
        if prod_pt is not None:
            ys_all.append(float(prod_pt[1]))
        l_inf = float(fit_obj["L_inf"])
        y_hi = max(ys_all)
        y_lo = min(ys_all)
        if l_inf > 0.0 and (y_lo - l_inf) < 1.5 * (y_hi - y_lo):
            y_lo = min(y_lo, l_inf)
        pad = max(0.04, 0.12 * (y_hi - y_lo))
        y_min, y_max = y_lo - pad, y_hi + pad

        def sx(d_val: float, _px: float = px) -> float:
            return _px + ((math.log(d_val) - lx0) / (lx1 - lx0)) * pw

        def sy(y_val: float, _ymin: float = y_min, _ymax: float = y_max) -> float:
            return top_y + ph - ((y_val - _ymin) / (_ymax - _ymin)) * ph

        # Title & axes
        parts.append(
            f'<text x="{px + pw/2:.1f}" y="{top_y - 14:.1f}" text-anchor="middle" '
            f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="12.5" font-weight="700" fill="{ink}">{html.escape(title)}</text>'
        )
        # Gridlines
        for t in range(5):
            yv = y_min + (y_max - y_min) * t / 4.0
            yy = sy(yv)
            parts.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="{grid_c}" stroke-width="1"/>')
            parts.append(
                f'<text x="{px-7:.1f}" y="{yy+3.5:.1f}" text-anchor="end" font-family="ui-monospace, monospace" '
                f'font-size="9.5" fill="{muted}">{yv:.2f}</text>'
            )
        for dv, lbl in [(13283, "13.3k"), (26566, "26.6k"), (53133, "53.1k"), (106266, "106.3k")]:
            xx = sx(dv)
            parts.append(f'<line x1="{xx:.1f}" y1="{top_y:.1f}" x2="{xx:.1f}" y2="{top_y+ph:.1f}" stroke="{grid_c}" stroke-width="1"/>')
            parts.append(
                f'<text x="{xx:.1f}" y="{top_y+ph+16:.1f}" text-anchor="middle" font-family="ui-monospace, monospace" '
                f'font-size="9.5" fill="{muted}">{lbl}</text>'
            )
        parts.append(f'<line x1="{px:.1f}" y1="{top_y:.1f}" x2="{px:.1f}" y2="{top_y+ph:.1f}" stroke="{muted}" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{top_y+ph:.1f}" x2="{px+pw:.1f}" y2="{top_y+ph:.1f}" stroke="{muted}" stroke-width="1.2"/>')
        parts.append(
            f'<text x="{px - 44:.1f}" y="{top_y + ph/2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {px - 44:.1f} {top_y + ph/2:.1f})" '
            f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="10" fill="{ink}">{html.escape(ylabel)}</text>'
        )

        # Fitted curves & points
        a_v, al_v = float(fit_obj["A"]), float(fit_obj["alpha"])
        b_v, be_v = float(fit_obj["B"]), float(fit_obj["beta"])
        d_curve = np.geomspace(12_500.0, 130_000.0, 60)
        for tier in ("25m", "125m", "250m"):
            sub = [c for c in cells if c["model_tier"] == tier]
            n_val = float(sub[0]["n_params_serving"])
            pts_str = " ".join(
                f"{sx(float(dv)):.1f},{sy(l_inf + a_v * (n_val ** (-al_v)) + b_v * (float(dv) ** (-be_v))):.1f}"
                for dv in d_curve
            )
            parts.append(f'<polyline fill="none" stroke="{tier_colors[tier]}" stroke-width="2" opacity="0.85" points="{pts_str}"/>')
            for c in sub:
                cx, cy = sx(float(c["n_train_s1"])), sy(float(getter(c)))
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{tier_colors[tier]}" stroke="{bg}" stroke-width="1.2"/>')

        # L_inf dashed line if in view
        if y_min <= l_inf <= y_max:
            ly = sy(l_inf)
            parts.append(f'<line x1="{px:.1f}" y1="{ly:.1f}" x2="{px+pw:.1f}" y2="{ly:.1f}" stroke="{ink}" stroke-width="1.4" stroke-dasharray="5,4"/>')
            parts.append(
                f'<text x="{px+pw-4:.1f}" y="{ly-5:.1f}" text-anchor="end" font-family="ui-monospace, monospace" '
                f'font-size="9.5" font-weight="700" fill="{ink}">L_inf={l_inf:.3f} (R2={fit_obj["r2"]:.3f})</text>'
            )
        else:
            parts.append(
                f'<text x="{px+pw-4:.1f}" y="{top_y+14:.1f}" text-anchor="end" font-family="ui-monospace, monospace" '
                f'font-size="9.5" font-weight="700" fill="{ink}">L_inf={l_inf:.2f} (CI hi={fit_obj["L_inf_ci"]["ci_hi"]:.2f}, R2={fit_obj["r2"]:.3f})</text>'
            )

        # Prod marker
        if prod_pt is not None:
            px_p, py_p = sx(106_266.0), sy(float(prod_pt[1]))
            parts.append(
                f'<polygon points="{px_p:.1f},{py_p-7:.1f} {px_p+6:.1f},{py_p+5:.1f} {px_p-6:.1f},{py_p+5:.1f}" '
                f'fill="{ink}" stroke="{bg}" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{px_p-8:.1f}" y="{py_p+4:.1f}" text-anchor="end" font-family="ui-monospace, monospace" '
                f'font-size="9" fill="{ink}">prod: {prod_pt[1]:.3f}</text>'
            )

    # Shared bottom legend
    lx = 245.0
    ly_leg = h - 18.0
    for tier in ("25m", "125m", "250m"):
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly_leg-4:.1f}" r="4.5" fill="{tier_colors[tier]}"/>')
        parts.append(
            f'<text x="{lx+9:.1f}" y="{ly_leg:.1f}" font-family="ui-sans-serif, system-ui, sans-serif" '
            f'font-size="10.5" fill="{ink}">{tier_labels[tier]}</text>'
        )
        lx += 165.0
    parts.append(f'<polygon points="{lx:.1f},{ly_leg-10:.1f} {lx+5:.1f},{ly_leg:.1f} {lx-5:.1f},{ly_leg:.1f}" fill="{ink}"/>')
    parts.append(
        f'<text x="{lx+10:.1f}" y="{ly_leg:.1f}" font-family="ui-sans-serif, system-ui, sans-serif" '
        f'font-size="10.5" fill="{ink}">prod encoder_v2_base (125M, 20k/6k steps)</text>'
    )
    parts.append("</svg>\n")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-dir", default="data/scaling_grid")
    ap.add_argument(
        "--prod-eval-json",
        default="/home/q/Development/Projects/music-discovery/data/eval_v2_base/encoder_v2_base_eval_suite.json",
    )
    ap.add_argument(
        "--prod-summary-json",
        default="/home/q/Development/Projects/music-discovery/data/wave3_v2_checkpoints/training_summary.json",
    )
    ap.add_argument("--out-json", default="data/scaling_grid/scaling_law_bayes_floor.json")
    ap.add_argument("--chart-svg", default="docs/charts/scaling_law_bayes_floor.svg")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-restarts", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    grid_dir = Path(args.grid_dir)
    cells = load_grid_cells(grid_dir)

    prod_eval = json.loads(Path(args.prod_eval_json).read_text(encoding="utf-8"))
    prod_summary = json.loads(Path(args.prod_summary_json).read_text(encoding="utf-8"))
    prod_p6 = prod_eval["bench_p6"]
    uniform_bits = float(prod_p6["pure_audio_0pct_cf"]["bits"]["uniform_bits"])
    pop_bits = float(prod_p6["pure_audio_0pct_cf"]["bits"]["pop_bits"])

    ref_dir = grid_dir / "ref_scale_25m_d0125_full"
    ref_cell = None
    if (ref_dir / "p6_eval.json").is_file() and (ref_dir / "training_metrics.json").is_file():
        ref_cell = {
            "training_metrics": json.loads((ref_dir / "training_metrics.json").read_text(encoding="utf-8")),
            "p6_eval": json.loads((ref_dir / "p6_eval.json").read_text(encoding="utf-8")),
        }

    # Evaluation frontier points
    n_prod = 125_025_302.0
    d_prod = 106_266.0

    def _run_fit(
        meas: list[tuple[float, float, float]],
        *,
        u_bits: float | None,
        eval_pt: tuple[float, float] = (n_prod, d_prod),
    ) -> dict[str, Any]:
        fit = fit_chinchilla_bayes_floor(
            meas,
            uniform_bits=u_bits,
            eval_point=eval_pt,
            huber_delta=0.05,
            n_restarts=int(args.n_restarts),
            n_boot=int(args.n_boot),
            ci_level=0.95,
            seed=int(args.seed),
        )
        fit["param_bootstrap_ci"] = _bootstrap_param_cis(
            meas,
            n_restarts=int(args.n_restarts),
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )
        return fit

    meas_s1_total = [(float(c["n_params_serving"]), float(c["n_train_s1"]), float(c["stage1_val"]["val_loss_total"])) for c in cells]
    meas_s1_mulan = [(float(c["n_params_serving"]), float(c["n_train_s1"]), float(c["stage1_val"]["val_loss_mulan"])) for c in cells]
    meas_s1_clap2 = [(float(c["n_params_serving"]), float(c["n_train_s1"]), float(c["stage1_val"]["val_loss_clap2"])) for c in cells]
    meas_s1_mert = [(float(c["n_params_serving"]), float(c["n_train_s1"]), float(c["stage1_val"]["val_loss_mert"])) for c in cells]
    meas_pa_bpp = [
        (float(c["n_params_serving"]), float(c["n_train_s1"]), float(c["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"]))
        for c in cells
    ]
    meas_s1cf_bpp = [
        (float(c["n_params_serving"]), float(c["n_train_s1"]), float(c["p6_eval"]["stage1_multihead_cold"]["bits_per_play"]))
        for c in cells
    ]
    # Sensitivity: N_params = total (including teacher-only distillation heads)
    meas_pa_bpp_ntot = [
        (float(c["n_params_total"]), float(c["n_train_s1"]), float(c["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"]))
        for c in cells
    ]
    meas_s1cf_bpp_ntot = [
        (float(c["n_params_total"]), float(c["n_train_s1"]), float(c["p6_eval"]["stage1_multihead_cold"]["bits_per_play"]))
        for c in cells
    ]

    fit_s1_total = _run_fit(meas_s1_total, u_bits=None)
    fit_s1_mulan = _run_fit(meas_s1_mulan, u_bits=None)
    fit_s1_clap2 = _run_fit(meas_s1_clap2, u_bits=None)
    fit_s1_mert = _run_fit(meas_s1_mert, u_bits=None)
    fit_pa = _run_fit(meas_pa_bpp, u_bits=uniform_bits)
    fit_s1cf = _run_fit(meas_s1cf_bpp, u_bits=uniform_bits)
    fit_pa_ntot = _run_fit(meas_pa_bpp_ntot, u_bits=uniform_bits, eval_pt=(132_923_926.0, d_prod))
    fit_s1cf_ntot = _run_fit(meas_s1cf_bpp_ntot, u_bits=uniform_bits, eval_pt=(132_923_926.0, d_prod))
    # Constrained-beta diagnostic for S1+CF (shows L_inf when beta >= 0.15, matching physical Chinchilla decay)
    fit_s1cf_beta_ge_015 = fit_chinchilla_bayes_floor(
        meas_s1cf_bpp,
        uniform_bits=uniform_bits,
        eval_point=(n_prod, d_prod),
        huber_delta=0.05,
        n_restarts=int(args.n_restarts),
        n_boot=int(args.n_boot),
        ci_level=0.95,
        beta_bounds=(0.15, 5.0),
        seed=int(args.seed),
    )

    cell_by_id = {c["cell_id"]: c for c in cells}
    pa_prod_bpp = float(prod_p6["pure_audio_0pct_cf"]["bits"]["bits_per_play"])
    s1cf_prod_bpp = float(prod_p6["stage1_multihead_cold"]["bits"]["bits_per_play"])
    strm_prod_bpp = float(prod_p6["strm_stage2"]["bits"]["bits_per_play"])

    # Step-budget convergence delta measured at identical (N, D)
    pa_125_d1000 = float(cell_by_id["scale_125m_d1000"]["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"])
    s1cf_125_d1000 = float(cell_by_id["scale_125m_d1000"]["p6_eval"]["stage1_multihead_cold"]["bits_per_play"])
    pa_250_d1000 = float(cell_by_id["scale_250m_d1000"]["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"])
    s1cf_250_d1000 = float(cell_by_id["scale_250m_d1000"]["p6_eval"]["stage1_multihead_cold"]["bits_per_play"])

    delta_step_pa_125m = pa_125_d1000 - pa_prod_bpp
    delta_step_s1cf_125m = s1cf_125_d1000 - s1cf_prod_bpp

    # Step-convergence-shifted Bayes floor: clamp downward shift at >= 0.0 (negative delta means
    # prod overfit/degraded vs grid, which must NEVER artificially raise the lower bound L_inf!)
    delta_step_pa_adj = max(0.0, float(delta_step_pa_125m))
    delta_step_s1cf_adj = max(0.0, float(delta_step_s1cf_125m))
    l_inf_pa_conv = max(0.0, float(fit_pa["L_inf"]) - delta_step_pa_adj)
    l_inf_s1cf_conv = max(0.0, float(fit_s1cf["L_inf"]) - delta_step_s1cf_adj)
    l_inf_pa_conv_ci = {
        "ci_lo": max(0.0, float(fit_pa["L_inf_ci"]["ci_lo"]) - delta_step_pa_adj),
        "ci_hi": max(0.0, float(fit_pa["L_inf_ci"]["ci_hi"]) - delta_step_pa_adj),
    }
    l_inf_s1cf_conv_ci = {
        "ci_lo": max(0.0, float(fit_s1cf["L_inf_ci"]["ci_lo"]) - delta_step_s1cf_adj),
        "ci_hi": max(0.0, float(fit_s1cf["L_inf_ci"]["ci_hi"]) - delta_step_s1cf_adj),
    }

    # Explicit step/batch-size confound & L_inf identifiability diagnostics
    log_n_v = np.log(np.array([float(c["n_params_serving"]) for c in cells], dtype=np.float64))
    log_d_v = np.log(np.array([float(c["n_train_s1"]) for c in cells], dtype=np.float64))
    steps_v = np.array([float(c.get("steps_stage1", 0.0)) for c in cells], dtype=np.float64)
    bs_v = np.array([float(c.get("batch_size_eff", c.get("batch_size", 1.0))) for c in cells], dtype=np.float64)
    samples_seen_v = np.maximum(steps_v * bs_v, 1.0)
    corr_d_samples = (
        float(np.corrcoef(log_d_v, np.log(samples_seen_v))[0, 1])
        if np.std(log_d_v) > 0 and np.std(np.log(samples_seen_v)) > 0
        else 0.0
    )
    corr_n_steps = (
        float(np.corrcoef(log_n_v, np.log(np.maximum(steps_v, 1.0)))[0, 1])
        if np.std(log_n_v) > 0 and np.std(np.log(np.maximum(steps_v, 1.0))) > 0
        else 0.0
    )
    samples_by_d: dict[int, list[float]] = {}
    for c_item, s_seen in zip(cells, samples_seen_v):
        samples_by_d.setdefault(int(c_item["n_train_s1"]), []).append(float(s_seen))
    max_samples_ratio_at_fixed_d = max(
        (max(vs) / max(min(vs), 1.0) for vs in samples_by_d.values() if len(vs) >= 2),
        default=1.0,
    )
    pa_ci_width = float(fit_pa["L_inf_ci"]["ci_hi"]) - float(fit_pa["L_inf_ci"]["ci_lo"])
    identifiability_warnings: list[str] = []
    if abs(corr_d_samples) > 0.5:
        identifiability_warnings.append(f"confounded_D_vs_samples_seen (r={corr_d_samples:.3f})")
    if abs(corr_n_steps) > 0.5:
        identifiability_warnings.append(f"confounded_N_vs_steps (r={corr_n_steps:.3f})")
    if max_samples_ratio_at_fixed_d > 1.15:
        identifiability_warnings.append(
            f"unmatched_samples_seen_at_fixed_D (max_ratio={max_samples_ratio_at_fixed_d:.2f}x)"
        )
    if pa_ci_width > 2.0:
        identifiability_warnings.append(f"unidentifiable_L_inf_wide_ci (width={pa_ci_width:.2f} bits)")
    if delta_step_pa_125m < 0.0:
        identifiability_warnings.append(f"negative_delta_step_pa_125m ({delta_step_pa_125m:.5f} bits; clamped to 0)")
    confound_diagnostics = {
        "corr_log_d_log_samples_seen": round(corr_d_samples, 4),
        "corr_log_n_log_steps": round(corr_n_steps, 4),
        "max_samples_ratio_at_fixed_d": round(float(max_samples_ratio_at_fixed_d), 4),
        "pa_L_inf_ci_width_bits": round(pa_ci_width, 4),
        "linf_identifiable": len(identifiability_warnings) == 0,
        "warnings": identifiability_warnings,
    }

    bayes_efficiency = {
        "pure_audio_0pct_cf": {
            "grid_125m_d1000_vs_grid_L_inf": _pct_of_bayes_from_ci(pa_125_d1000, uniform_bits, fit_pa["L_inf"], fit_pa["L_inf_ci"]),
            "grid_250m_d1000_vs_grid_L_inf": _pct_of_bayes_from_ci(pa_250_d1000, uniform_bits, fit_pa["L_inf"], fit_pa["L_inf_ci"]),
            "prod_v2_base_vs_grid_L_inf": _pct_of_bayes_from_ci(pa_prod_bpp, uniform_bits, fit_pa["L_inf"], fit_pa["L_inf_ci"]),
            "prod_v2_base_vs_step_calibrated_L_inf": _pct_of_bayes_from_ci(pa_prod_bpp, uniform_bits, l_inf_pa_conv, l_inf_pa_conv_ci),
            "step_convergence_delta_125m_bits": delta_step_pa_125m,
        },
        "stage1_multihead_cold_s1_plus_cf": {
            "grid_125m_d1000_vs_grid_L_inf": _pct_of_bayes_from_ci(s1cf_125_d1000, uniform_bits, fit_s1cf["L_inf"], fit_s1cf["L_inf_ci"]),
            "grid_250m_d1000_vs_grid_L_inf": _pct_of_bayes_from_ci(s1cf_250_d1000, uniform_bits, fit_s1cf["L_inf"], fit_s1cf["L_inf_ci"]),
            "prod_v2_base_vs_grid_L_inf": _pct_of_bayes_from_ci(s1cf_prod_bpp, uniform_bits, fit_s1cf["L_inf"], fit_s1cf["L_inf_ci"]),
            "prod_v2_base_vs_step_calibrated_L_inf": _pct_of_bayes_from_ci(
                s1cf_prod_bpp, uniform_bits, l_inf_s1cf_conv, l_inf_s1cf_conv_ci
            ),
            "prod_v2_base_strm_s2_vs_step_calibrated_L_inf": _pct_of_bayes_from_ci(
                strm_prod_bpp, uniform_bits, l_inf_s1cf_conv, l_inf_s1cf_conv_ci
            ),
            "step_convergence_delta_125m_bits": delta_step_s1cf_125m,
        },
    }

    step_ref_comparison = None
    if ref_cell is not None:
        c25 = cell_by_id["scale_25m_d0125"]
        step_ref_comparison = {
            "grid_scale_25m_d0125": {
                "steps_stage1": c25["steps_stage1"],
                "steps_stage2": c25["steps_stage2"],
                "s1_val_loss_total": c25["stage1_val"]["val_loss_total"],
                "pa_bpp": c25["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"],
                "s1cf_bpp": c25["p6_eval"]["stage1_multihead_cold"]["bits_per_play"],
            },
            "ref_scale_25m_d0125_full": {
                "steps_stage1": ref_cell["training_metrics"]["stage1_step"],
                "steps_stage2": ref_cell["training_metrics"]["stage2_step"],
                "s1_val_loss_total": ref_cell["training_metrics"]["stage1_val"]["val_loss_total"],
                "pa_bpp": ref_cell["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"],
                "s1cf_bpp": ref_cell["p6_eval"]["stage1_multihead_cold"]["bits_per_play"],
            },
            "delta_s1_val_loss": float(c25["stage1_val"]["val_loss_total"])
            - float(ref_cell["training_metrics"]["stage1_val"]["val_loss_total"]),
            "delta_pa_bpp": float(c25["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"])
            - float(ref_cell["p6_eval"]["pure_audio_0pct_cf"]["bits_per_play"]),
            "delta_s1cf_bpp": float(c25["p6_eval"]["stage1_multihead_cold"]["bits_per_play"])
            - float(ref_cell["p6_eval"]["stage1_multihead_cold"]["bits_per_play"]),
        }

    result = {
        "schema_version": "eigenrhythm_chinchilla_bayes_floor_v1",
        "protocol": {
            "grid_shape": "3 model tiers (25M, 125M, 250M+) x 4 nested data fractions (12.5%, 25%, 50%, 100%)",
            "n_cells": len(cells),
            "n_val_s1_tracks": 1822,
            "bench_p6_test_users": 1000,
            "bench_p6_disjoint_val_users": 600,
            "bench_p6_uniform_bits": uniform_bits,
            "bench_p6_pop_bits": pop_bits,
            "n_boot": int(args.n_boot),
            "n_restarts": int(args.n_restarts),
            "seed": int(args.seed),
            "grid_steps_scale": 0.35,
            "grid_steps_stage2": 1000,
            "prod_steps_stage1": int(prod_summary["stage1"]["steps"]),
            "prod_steps_stage2": int(prod_summary["stage2"]["steps"]),
        },
        "production_reference": {
            "model_name": prod_eval["model_name"],
            "n_params_serving": int(prod_eval["stage1_meta"]["param_counts"]["serving"]),
            "n_train_s1": int(prod_summary["stage1"]["n_train_s1"]),
            "n_val_s1": int(prod_summary["stage1"]["n_val_s1"]),
            "bench_p6": {
                "pure_audio_0pct_cf": {
                    "bits_per_play": pa_prod_bpp,
                    "bits_saved_vs_uniform": float(prod_p6["pure_audio_0pct_cf"]["bits"]["bits_saved_vs_uniform"]),
                    "bits_saved_vs_pop": float(prod_p6["pure_audio_0pct_cf"]["bits"]["bits_saved_vs_pop"]),
                    "cold_ndcg20": float(prod_p6["pure_audio_0pct_cf"]["cap2"]["cold_ndcg@20"]["mean"]),
                    "roc_auc": float(prod_p6["pure_audio_0pct_cf"]["cap2"]["roc_auc"]),
                },
                "stage1_multihead_cold": {
                    "bits_per_play": s1cf_prod_bpp,
                    "bits_saved_vs_uniform": float(prod_p6["stage1_multihead_cold"]["bits"]["bits_saved_vs_uniform"]),
                    "bits_saved_vs_pop": float(prod_p6["stage1_multihead_cold"]["bits"]["bits_saved_vs_pop"]),
                    "cold_ndcg20": float(prod_p6["stage1_multihead_cold"]["cap2"]["cold_ndcg@20"]["mean"]),
                    "roc_auc": float(prod_p6["stage1_multihead_cold"]["cap2"]["roc_auc"]),
                },
                "strm_stage2": {
                    "bits_per_play": strm_prod_bpp,
                    "bits_saved_vs_uniform": float(prod_p6["strm_stage2"]["bits"]["bits_saved_vs_uniform"]),
                    "bits_saved_vs_pop": float(prod_p6["strm_stage2"]["bits"]["bits_saved_vs_pop"]),
                    "cold_ndcg20": float(prod_p6["strm_stage2"]["cap2"]["cold_ndcg@20"]["mean"]),
                    "roc_auc": float(prod_p6["strm_stage2"]["cap2"]["roc_auc"]),
                },
            },
        },
        "step_convergence_reference": step_ref_comparison,
        "confound_diagnostics": confound_diagnostics,
        "cells": cells,
        "fits": {
            "stage1_val_loss_total": fit_s1_total,
            "stage1_val_loss_mulan": fit_s1_mulan,
            "stage1_val_loss_clap2": fit_s1_clap2,
            "stage1_val_loss_mert": fit_s1_mert,
            "bench_p6_pure_audio_0pct_cf": fit_pa,
            "bench_p6_s1_plus_cf": fit_s1cf,
            "sensitivity_total_params": {
                "bench_p6_pure_audio_0pct_cf": fit_pa_ntot,
                "bench_p6_s1_plus_cf": fit_s1cf_ntot,
            },
            "sensitivity_s1cf_beta_ge_015": fit_s1cf_beta_ge_015,
        },
        "bayes_optimal_efficiency": bayes_efficiency,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")

    if args.chart_svg:
        render_svg_chart(result, Path(args.chart_svg))
        print(f"Rendered {args.chart_svg}")

    # Concise stdout summary
    for label, key in [
        ("Stage-1 val_loss_total", "stage1_val_loss_total"),
        ("bench_p6 Pure Audio (0%-CF)", "bench_p6_pure_audio_0pct_cf"),
        ("bench_p6 S1+CF", "bench_p6_s1_plus_cf"),
    ]:
        f = result["fits"][key]
        pci = f["param_bootstrap_ci"]
        bn = f["data_vs_param_bottleneck"]
        print(
            f"{label:30s} | L_inf={f['L_inf']:.4f} [{f['L_inf_ci']['ci_lo']:.4f}, {f['L_inf_ci']['ci_hi']:.4f}] | "
            f"alpha={f['alpha']:.3f} [{pci['alpha']['ci_lo']:.3f}, {pci['alpha']['ci_hi']:.3f}] | "
            f"beta={f['beta']:.3f} [{pci['beta']['ci_lo']:.3f}, {pci['beta']['ci_hi']:.3f}] | "
            f"R2={f['r2']:.4f} rmse={f['rmse_bits']:.5f} | bottleneck={bn['dominant']} "
            f"(param={bn['param_excess_frac']*100:.1f}%, data={bn['data_excess_frac']*100:.1f}%)"
        )
    print("\n=== % OF BAYES OPTIMAL ===")
    print(json.dumps(bayes_efficiency, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
