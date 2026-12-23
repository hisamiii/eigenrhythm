#!/usr/bin/env python3
"""R1 scaling-grid cell config generator (cat2, 2026-12-23).

Generates ready-to-fire Chinchilla `(N, D)` grid-cell configs that extend the
original 12-cell wave-3 grid (`data/scaling_grid/scaling_law_bayes_floor.json`)
to larger data fractions D, to pin the Bayes floor `L_inf` and the data
exponent `beta` before any 70% pct_of_bayes_optimal scale-up commit (see
`docs/BAYES_OOD_SCALING_ANALYSIS.md` recommendation R1 and
`scripts/scaling_grid_r1_configs/R1_PREPARATION.md`).

Design constraints honored here:
  1. **Regime consistency.** Stage-1 steps follow the ORIGINAL grid rule
     `steps = default_steps_full * sqrt(D / D0) * steps_scale` with
     `D0 = 106,266` and `steps_scale = 0.35`, so R1 cells are comparable with
     the original 12 measurements in a joint refit. (The stock planner derives
     steps from `sqrt(data_fraction)` relative to `total_teacher_samples`,
     which would silently change the regime at fixed D; we therefore emit
     explicit per-cell `steps_stage1` and drive the worker directly.)
  2. **Identifiability is validated on the COMBINED design** (original 12
     points + new cells) via `validate_scaling_grid_identifiability`, because
     a standalone 4-cell / 2-tier subset fails the stock planner gate
     (`n_unique_N >= 3`, `n_unique_D >= 3`, `n_unique_points >= 6`).
  3. **No checkpoint collisions.** R1 cells use `hf_ckpt_prefix =
     wave3_v2_scaling_grid_r1` and `r1_`-prefixed cell ids, never the original
     `wave3_v2_scaling_grid/scale_*` subdirs.
  4. **Fail-closed pool gates.** Every emitted cell carries `requires_pool_min`
     (the exact D it needs); `fire_r1.py` refuses to dispatch unless a local
     pool manifest proves the union pool is large enough, and the refit must
     use the ACTUAL n_train recorded in worker logs (the worker caps
     `--max-train-tracks` at the available pool size silently otherwise).

CPU-only, zero CU: this generator makes no Colab/HF calls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from run_scaling_grid_colab import (  # noqa: E402
    MODEL_SCALE_PRESETS,
    count_preset_parameters,
    validate_scaling_grid_identifiability,
)
from eigenrhythm.encoder_v2.model import estimate_encoder_v2_base_step_flops  # noqa: E402

D0_ORIGINAL = 106_266  # original grid 100% data fraction (teacher samples)
ORIGINAL_GRID_JSON = _REPO_ROOT / "data" / "scaling_grid" / "scaling_law_bayes_floor.json"
R1_CKPT_PREFIX = "wave3_v2_scaling_grid_r1"

# Per-tier stage-1 seconds/step, measured on the original H100 grid run
# (stage1_wall_s / steps_stage1 per tier, averaged over that tier's 4 cells).
# Used only for runtime ESTIMATES in the emitted plan; marked as estimates.
TIER_S_PER_STEP_FALLBACK = {"25m": 0.117, "125m": 0.172, "250m": 0.159}


@dataclass
class R1Cell:
    cell_id: str
    model_tier: str
    d_target: int
    d_multiple: float
    n_params_serving: int
    n_params_total: int
    batch_size: int
    steps_stage1: int
    steps_stage2: int
    est_stage1_pflops: float
    est_stage1_wall_s: float
    est_stage2_wall_s: float
    requires_pool_min: int
    hf_ckpt_subdir: str
    worker_extra_args: list[str]
    encoder_cfg: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _original_grid_nd() -> list[tuple[float, float]]:
    with open(ORIGINAL_GRID_JSON) as f:
        d = json.load(f)
    return [(float(c["n_params_serving"]), float(c["n_train_s1"])) for c in d["cells"]]


def _tier_s_per_step() -> dict[str, float]:
    """Measured stage-1 s/step per tier from the original grid JSON (fallback if absent)."""
    try:
        with open(ORIGINAL_GRID_JSON) as f:
            d = json.load(f)
        acc: dict[str, list[float]] = {}
        for c in d["cells"]:
            tier = c["model_tier"]
            acc.setdefault(tier, []).append(float(c["stage1_wall_s"]) / float(c["steps_stage1"]))
        return {t: sum(v) / len(v) for t, v in acc.items()}
    except Exception:
        return dict(TIER_S_PER_STEP_FALLBACK)


def _tier_stage2_wall() -> dict[str, float]:
    try:
        with open(ORIGINAL_GRID_JSON) as f:
            d = json.load(f)
        acc: dict[str, list[float]] = {}
        for c in d["cells"]:
            acc.setdefault(c["model_tier"], []).append(float(c["stage2_wall_s"]))
        return {t: sum(v) / len(v) for t, v in acc.items()}
    except Exception:
        return {"25m": 125.0, "125m": 175.0, "250m": 150.0}


def build_cells(
    *,
    tiers: list[str],
    d_targets: list[int],
    steps_scale: float,
    steps_stage2: int,
    d0: int,
    worker_extra_args: list[str],
    s_per_step: dict[str, float],
    stage2_wall: dict[str, float],
) -> list[R1Cell]:
    cells: list[R1Cell] = []
    for tier in tiers:
        tk = tier.strip().lower()
        if tk not in MODEL_SCALE_PRESETS:
            raise ValueError(f"unknown tier {tier!r}; available: {sorted(MODEL_SCALE_PRESETS)}")
        preset = MODEL_SCALE_PRESETS[tk]
        pc = count_preset_parameters(tk)
        ecfg = preset.to_encoder_config()
        step_flops = estimate_encoder_v2_base_step_flops(ecfg, preset.default_batch_size, stage="stage1")
        for D in d_targets:
            if D <= 0:
                raise ValueError(f"d_target must be > 0, got {D}")
            # ORIGINAL grid step rule (regime consistency with the 12 base cells).
            steps_s1 = max(200, int(round(preset.default_steps_full * math.sqrt(D / d0) * steps_scale)))
            est_pflops = float(step_flops * steps_s1 / 1e15)
            sps = float(s_per_step.get(tk, TIER_S_PER_STEP_FALLBACK.get(tk, 0.17)))
            # 15% data-loading overhead allowance for pools larger than the original grid's.
            est_wall1 = steps_s1 * sps * (1.15 if D > d0 else 1.0)
            est_wall2 = float(stage2_wall.get(tk, 170.0))
            cells.append(
                R1Cell(
                    cell_id=f"r1_{tk}_d{D}",
                    model_tier=tk,
                    d_target=int(D),
                    d_multiple=round(D / d0, 4),
                    n_params_serving=int(pc["serving"]),
                    n_params_total=int(pc["total"]),
                    batch_size=int(preset.default_batch_size),
                    steps_stage1=steps_s1,
                    steps_stage2=int(steps_stage2),
                    est_stage1_pflops=round(est_pflops, 3),
                    est_stage1_wall_s=round(est_wall1, 1),
                    est_stage2_wall_s=round(est_wall2, 1),
                    requires_pool_min=int(D),
                    hf_ckpt_subdir=f"{R1_CKPT_PREFIX}/r1_{tk}_d{D}",
                    worker_extra_args=list(worker_extra_args),
                    encoder_cfg=ecfg.to_dict(),
                )
            )
    return cells


def validate_combined(cells) -> dict:
    """Identifiability of the COMBINED design (original 12 + R1 cells). Fail closed.

    Accepts either R1Cell dataclasses (generator path) or plain dicts loaded
    from a cells JSON file (fire_r1.py path).
    """
    orig = _original_grid_nd()

    def _nd(c) -> tuple[float, float]:
        if isinstance(c, dict):
            return (float(c["n_params_serving"]), float(c["d_target"]))
        return (float(c.n_params_serving), float(c.d_target))

    new = [_nd(c) for c in cells]
    all_nd = orig + new
    ident = validate_scaling_grid_identifiability(
        [n for n, _ in all_nd], [d for _, d in all_nd]
    )
    ident["n_original_points"] = len(orig)
    ident["n_r1_points"] = len(new)
    ident["combined_points"] = len(all_nd)
    return ident


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiers", default="125m,250m", help="comma-separated model tiers")
    p.add_argument("--d-targets", required=True, help="comma-separated ABSOLUTE track-count targets (e.g. 212532,425064)")
    p.add_argument("--set-name", required=True, help="output set name (used for file names)")
    p.add_argument("--steps-scale", type=float, default=0.35, help="original grid used 0.35; keep for regime consistency")
    p.add_argument("--steps-stage2", type=int, default=1000, help="original grid used 1000")
    p.add_argument("--d0", type=int, default=D0_ORIGINAL, help="original grid 100%% D (step-rule reference)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    p.add_argument(
        "--worker-extra-arg",
        action="append",
        default=[],
        help="extra args appended to every worker command (repeatable), e.g. "
        "'--include-wave4' or '--extra-teachers-prefix wave3_v2_teachers_r1'",
    )
    args = p.parse_args(argv)

    tiers = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    d_targets = [int(x.strip()) for x in args.d_targets.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = build_cells(
        tiers=tiers,
        d_targets=d_targets,
        steps_scale=float(args.steps_scale),
        steps_stage2=int(args.steps_stage2),
        d0=int(args.d0),
        worker_extra_args=list(args.worker_extra_arg),
        s_per_step=_tier_s_per_step(),
        stage2_wall=_tier_stage2_wall(),
    )
    ident = validate_combined(cells)  # raises (fail closed) if the combined design is not identifiable

    cells_path = out_dir / f"{args.set_name}_cells.json"
    cells_path.write_text(json.dumps([c.to_dict() for c in cells], indent=2), encoding="utf-8")

    total_wall_seq = sum(c.est_stage1_wall_s + c.est_stage2_wall_s for c in cells)
    plan = {
        "set_name": args.set_name,
        "generated_by": "scripts/scaling_grid_r1_configs/generate_r1_configs.py",
        "regime": {
            "steps_rule": f"steps_stage1 = default_steps_full * sqrt(D/{args.d0}) * {args.steps_scale} (original grid rule)",
            "steps_scale": float(args.steps_scale),
            "steps_stage2": int(args.steps_stage2),
            "seed": int(args.seed),
            "d0_reference": int(args.d0),
            "note": "keep identical to the original 12-cell grid so the joint refit is regime-consistent",
        },
        "combined_identifiability": ident,
        "requires_pool_min_max": max(c.requires_pool_min for c in cells),
        "runtime_estimate": {
            "basis": "per-tier s/step measured on the original H100 grid + 15% large-pool loading allowance; ESTIMATE, unverified for R1 pool sizes",
            "sequential_wall_s": round(total_wall_seq, 1),
            "sequential_wall_min": round(total_wall_seq / 60.0, 1),
            "per_cell": [
                {
                    "cell_id": c.cell_id,
                    "est_stage1_wall_s": c.est_stage1_wall_s,
                    "est_stage2_wall_s": c.est_stage2_wall_s,
                    "est_stage1_pflops": c.est_stage1_pflops,
                }
                for c in cells
            ],
        },
        "cells_file": str(cells_path),
        "fire_command": (
            f"python3 scripts/scaling_grid_r1_configs/fire_r1.py --cells {cells_path} --dry-run "
            f"(then without --dry-run when H100 time is available and pool gates pass)"
        ),
        "go_no_go": {
            "pool_gate": f"union pool (wave-3 + wave-4 + R1 harvest pack, leakage-clean, with teachers) must be >= {max(c.requires_pool_min for c in cells):,} tracks BEFORE dispatch; fire_r1.py enforces via --pool-manifest",
            "actual_d_gate": "record actual n_train from worker logs and use it (not the planned D) in the refit",
            "identifiability_gate": f"combined design validated: dof={ident['dof']}, |corr(logN,logD)|={ident['abs_log_nd_corr']}",
        },
    }
    plan_path = out_dir / f"{args.set_name}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    print(json.dumps({"cells_file": str(cells_path), "plan_file": str(plan_path), "n_cells": len(cells),
                      "combined_identifiability": ident,
                      "requires_pool_min_max": plan["requires_pool_min_max"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
