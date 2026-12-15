#!/usr/bin/env python3
"""Chinchilla `L_inf` Parallel-GPU Scaling-Grid Planner, Launcher & Fitter (`#578`).

Plans and dispatches an identifiable `(N_params, D_samples)` scaling grid across parallel
Colab GPUs (`25M / 125M / 250M+` x `12.5% / 25% / 50% / 100%` of cached HF teacher shards)
and wires measured held-out `bits_per_play` directly into `eval_harness.fit_chinchilla_bayes_floor`.

HARD SAFETY INVARIANTS:
  1. `--dry-run` makes ZERO Colab calls (0 CU) and validates both snipe schedule & `(N, D)`
     identifiability (`|corr(log N, log D)| < 0.70`, `dof >= 1`).
  2. Multi-round snipe priority strictly matches `train_encoder_v2_colab.py`:
     `("G4", "A100:HM", "A100", "H100", "H100:HM")` in round 1+, `L4` forbidden in round 1, `T4` always forbidden.
  3. Foreground BUSY-kernel keepalive: runs each worker directly in the foreground of
     `colab exec -s <session> --timeout 0` (NEVER detached `start_new_session=True` / `nohup`),
     streaming logs and `<=60s` flushed heartbeats live.
  4. NEVER calls `colab stop --all`, NEVER touches `[?]` sessions, NEVER kills warm VMs on exception.
  5. Passes `HF_TOKEN` strictly via `0600` file, never printed or placed in CLI arguments.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.bench.eval_harness import fit_chinchilla_bayes_floor
from eigenrhythm.config import Config, load_config
from eigenrhythm.encoder_v2.model import (
    EncoderV2Base,
    EncoderV2BaseConfig,
    estimate_encoder_v2_base_step_flops,
)
from scripts.extract_w3_teachers_colab import (
    DEFAULT_SNIPE_GPUS,
    DEFAULT_SNIPE_ROUNDS,
    HEARTBEAT_INTERVAL_S,
    MAX_HEARTBEAT_INTERVAL_S,
    _REPO_ROOT,
    _build_foreground_exec_code as _build_generic_foreground_exec_code,
    _colab_exec_foreground_stream,
    build_w3_payload_tarball,
    resolve_hf_token_file,
    snipe_colab_gpu,
    validate_snipe_plan,
)

log = logging.getLogger("run_scaling_grid_colab")

DEFAULT_DATA_FRACTIONS: tuple[float, ...] = (0.125, 0.25, 0.50, 1.00)
DEFAULT_MODEL_TIERS: tuple[str, ...] = ("25m", "125m", "250m")
MAX_ABS_LOG_ND_CORR: float = 0.70


@dataclass(frozen=True)
class ModelScalePreset:
    """Explicit `EncoderV2BaseConfig` architecture preset for Chinchilla `(N, D)` scaling."""

    name: str
    target_label: str
    d_model: int
    n_early_layers: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_dim: int
    early_ffn_dim: int
    readout_heads: int
    stem_c2d: int
    stem_c_aux: int
    cf_adapter_rank: int
    default_batch_size: int
    default_steps_full: int

    def to_encoder_config(
        self,
        *,
        use_qk_norm: bool = True,
        drop_ratio: float = 0.60,
        use_block_attnres: bool = False,
        loop_upper_repeats: int = 1,
        with_teacher_heads: bool = True,
    ) -> EncoderV2BaseConfig:
        return EncoderV2BaseConfig(
            tier="base",
            backbone_type=f"scaling_{self.name}_hybrid_diffv2",
            d_model=self.d_model,
            n_early_layers=self.n_early_layers,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            ffn_dim=self.ffn_dim,
            early_ffn_dim=self.early_ffn_dim,
            readout_heads=self.readout_heads,
            stem_c2d=self.stem_c2d,
            stem_c_aux=self.stem_c_aux,
            cf_adapter_rank=self.cf_adapter_rank,
            use_qk_norm=bool(use_qk_norm),
            drop_ratio=float(drop_ratio),
            use_block_attnres=bool(use_block_attnres),
            loop_upper_repeats=int(loop_upper_repeats),
            with_teacher_heads=bool(with_teacher_heads),
        )


MODEL_SCALE_PRESETS: dict[str, ModelScalePreset] = {
    "25m": ModelScalePreset(
        name="25m",
        target_label="25M",
        d_model=384,
        n_early_layers=2,
        n_layers=8,
        n_heads=6,
        n_kv_heads=6,
        ffn_dim=1024,
        early_ffn_dim=1024,
        readout_heads=6,
        stem_c2d=24,
        stem_c_aux=64,
        cf_adapter_rank=32,
        default_batch_size=256,
        default_steps_full=6_000,
    ),
    "125m": ModelScalePreset(
        name="125m",
        target_label="125M",
        d_model=768,
        n_early_layers=2,
        n_layers=12,
        n_heads=12,
        n_kv_heads=12,
        ffn_dim=2048,
        early_ffn_dim=2048,
        readout_heads=6,
        stem_c2d=32,
        stem_c_aux=96,
        cf_adapter_rank=64,
        default_batch_size=256,
        default_steps_full=10_000,
    ),
    "250m": ModelScalePreset(
        name="250m",
        target_label="250M+",
        d_model=1024,
        n_early_layers=2,
        n_layers=16,
        n_heads=16,
        n_kv_heads=16,
        ffn_dim=2816,
        early_ffn_dim=2816,
        readout_heads=8,
        stem_c2d=48,
        stem_c_aux=128,
        cf_adapter_rank=64,
        default_batch_size=128,
        default_steps_full=12_000,
    ),
}


@dataclass
class ScalingGridCell:
    cell_id: str
    model_tier: str
    data_fraction: float
    n_params_serving: int
    n_params_total: int
    d_samples: int
    batch_size: int
    steps_stage1: int
    steps_stage2: int
    est_stage1_pflops: float
    hf_ckpt_subdir: str
    assigned_worker: str = ""
    encoder_cfg: dict[str, Any] | None = None


@dataclass
class ScalingGridConfig:
    session_prefix: str = "eigenrhythm-w3-scale"
    reuse_sessions: tuple[str, ...] = ()
    shared_cache_dir: str | None = None
    n_parallel_gpus: int = 3
    snipe_gpus: tuple[str, ...] = DEFAULT_SNIPE_GPUS
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS
    allow_l4_after_rounds: int = 0
    stop_on_done: bool = False  # NEVER kill warm VM unless completed cleanly & requested
    model_tiers: tuple[str, ...] = DEFAULT_MODEL_TIERS
    data_fractions: tuple[float, ...] = DEFAULT_DATA_FRACTIONS
    total_teacher_samples: int = 115_000
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_teachers_prefix: str = "wave3_v2_teachers"
    hf_ckpt_prefix: str = "wave3_v2_scaling_grid"
    hf_stage2_pack_prefix: str = "phase7_v12/local_pack"
    surgical_npz_hf_path: str = "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
    stage: str = "both"
    steps_scale: float = 1.0
    steps_stage2: int = 2_000
    ckpt_every_steps: int = 0
    preflight_seconds: float = 20.0
    min_mfu_pct: float = 5.0
    push_to_hf: bool = True
    skip_push_stage1_ckpt: bool = True
    cleanup_local_ckpts: bool = True
    keep_stage2_local_ckpt: bool = False
    cell_filter: tuple[str, ...] = ()
    drop_ratio: float = 0.60
    use_qk_norm: bool = True
    seed: int = 7
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S


def count_preset_parameters(tier: str, *, use_qk_norm: bool = True, drop_ratio: float = 0.60) -> dict[str, int]:
    """Instantiate `EncoderV2Base` on meta/CPU to return exact serving and total parameter counts."""
    preset = MODEL_SCALE_PRESETS[tier.strip().lower()]
    cfg = preset.to_encoder_config(use_qk_norm=use_qk_norm, drop_ratio=drop_ratio, with_teacher_heads=True)
    m = EncoderV2Base(cfg)
    return m.count_parameters()


def validate_scaling_grid_identifiability(
    n_values: Sequence[float],
    d_values: Sequence[float],
    *,
    max_abs_log_nd_corr: float = MAX_ABS_LOG_ND_CORR,
    min_unique_n: int = 3,
    min_unique_d: int = 3,
    min_unique_points: int = 6,
) -> dict[str, Any]:
    """Enforce Chinchilla `(N, D)` design identifiability before spending any GPU compute.

    Guarantees:
      - `n_unique_N >= min_unique_n` and `n_unique_D >= min_unique_d`
      - `n_unique_points >= min_unique_points` (`dof = n_unique_points - 5 >= 1`)
      - `|corr(log N, log D)| < max_abs_log_nd_corr` (default `0.70`)
    """
    n_arr = np.asarray(n_values, dtype=np.float64)
    d_arr = np.asarray(d_values, dtype=np.float64)
    if n_arr.shape != d_arr.shape or n_arr.ndim != 1 or len(n_arr) == 0:
        raise ValueError(f"Expected matching non-empty 1D N and D arrays, got {n_arr.shape} vs {d_arr.shape}")
    if np.any(n_arr <= 0.0) or np.any(d_arr <= 0.0) or not (np.all(np.isfinite(n_arr)) and np.all(np.isfinite(d_arr))):
        raise ValueError("All N_params and D_samples values must be finite and strictly positive")

    log_n = np.log(n_arr)
    log_d = np.log(d_arr)
    n_uniq_n = int(len(np.unique(np.round(log_n, 10))))
    n_uniq_d = int(len(np.unique(np.round(log_d, 10))))
    n_uniq_pts = int(len({(round(float(a), 10), round(float(b), 10)) for a, b in zip(log_n, log_d)}))
    dof = n_uniq_pts - 5

    if float(np.ptp(log_n)) <= 1e-12 or float(np.ptp(log_d)) <= 1e-12:
        corr = 1.0
    else:
        corr = float(np.corrcoef(log_n, log_d)[0, 1])

    errors: list[str] = []
    if n_uniq_n < int(min_unique_n):
        errors.append(f"n_unique_N={n_uniq_n} < {min_unique_n}")
    if n_uniq_d < int(min_unique_d):
        errors.append(f"n_unique_D={n_uniq_d} < {min_unique_d}")
    if n_uniq_pts < int(min_unique_points):
        errors.append(f"n_unique_points={n_uniq_pts} < {min_unique_points} (dof={dof})")
    if not math.isfinite(corr) or abs(corr) >= float(max_abs_log_nd_corr):
        errors.append(f"|corr(log N, log D)|={abs(corr):.4f} >= {float(max_abs_log_nd_corr):.4f}")

    if errors:
        raise ValueError(f"Scaling grid FAILED identifiability gate: {'; '.join(errors)}")

    return {
        "identifiable": True,
        "n_cells": int(len(n_arr)),
        "n_unique_N": n_uniq_n,
        "n_unique_D": n_uniq_d,
        "n_unique_points": n_uniq_pts,
        "dof": dof,
        "log_nd_corr": round(corr, 6),
        "abs_log_nd_corr": round(abs(corr), 6),
        "max_abs_log_nd_corr": float(max_abs_log_nd_corr),
    }


def build_scaling_grid_plan(gcfg: ScalingGridConfig) -> dict[str, Any]:
    """Construct, validate, and load-balance the full `(N, D)` scaling grid across parallel GPUs."""
    if not (0.0 < float(gcfg.heartbeat_interval_s) <= float(MAX_HEARTBEAT_INTERVAL_S)):
        raise ValueError(
            f"heartbeat_interval_s must be in (0, {MAX_HEARTBEAT_INTERVAL_S}], got {gcfg.heartbeat_interval_s}"
        )
    schedule = validate_snipe_plan(
        gcfg.snipe_gpus,
        snipe_rounds=gcfg.snipe_rounds,
        allow_l4_after_rounds=gcfg.allow_l4_after_rounds,
    )
    if int(gcfg.n_parallel_gpus) < 1:
        raise ValueError(f"n_parallel_gpus must be >= 1, got {gcfg.n_parallel_gpus}")

    tier_params: dict[str, dict[str, int]] = {}
    tier_cfgs: dict[str, EncoderV2BaseConfig] = {}
    for tier in gcfg.model_tiers:
        tk = tier.strip().lower()
        if tk not in MODEL_SCALE_PRESETS:
            raise ValueError(f"Unknown model tier {tier!r}; available: {sorted(MODEL_SCALE_PRESETS)}")
        preset = MODEL_SCALE_PRESETS[tk]
        ecfg = preset.to_encoder_config(
            use_qk_norm=gcfg.use_qk_norm, drop_ratio=gcfg.drop_ratio, with_teacher_heads=True
        )
        tier_cfgs[tk] = ecfg
        tier_params[tk] = EncoderV2Base(ecfg).count_parameters()

    cells: list[ScalingGridCell] = []
    for tier in gcfg.model_tiers:
        tk = tier.strip().lower()
        preset = MODEL_SCALE_PRESETS[tk]
        ecfg = tier_cfgs[tk]
        pc = tier_params[tk]
        step_flops = estimate_encoder_v2_base_step_flops(ecfg, preset.default_batch_size, stage="stage1")
        for frac in gcfg.data_fractions:
            f_val = float(frac)
            if not (0.0 < f_val <= 1.0):
                raise ValueError(f"data_fraction must be in (0, 1], got {frac}")
            d_samples = max(1, int(round(f_val * int(gcfg.total_teacher_samples))))
            # Scale training steps proportionally to sqrt/linear data fraction (bounded cleanly)
            steps_s1 = max(200, int(round(preset.default_steps_full * math.sqrt(f_val) * float(gcfg.steps_scale))))
            pflops = float(step_flops * steps_s1 / 1e15)
            frac_tag = f"d{int(round(f_val * 1000)):04d}"
            cell_id = f"scale_{tk}_{frac_tag}"
            cells.append(
                ScalingGridCell(
                    cell_id=cell_id,
                    model_tier=tk,
                    data_fraction=f_val,
                    n_params_serving=int(pc["serving"]),
                    n_params_total=int(pc["total"]),
                    d_samples=d_samples,
                    batch_size=int(preset.default_batch_size),
                    steps_stage1=steps_s1,
                    steps_stage2=int(gcfg.steps_stage2),
                    est_stage1_pflops=round(pflops, 3),
                    hf_ckpt_subdir=f"{gcfg.hf_ckpt_prefix}/{cell_id}",
                    encoder_cfg=ecfg.to_dict(),
                )
            )

    ident = validate_scaling_grid_identifiability(
        [c.n_params_serving for c in cells],
        [c.d_samples for c in cells],
        max_abs_log_nd_corr=MAX_ABS_LOG_ND_CORR,
    )

    # Greedy LPT load-balancing across `reuse_sessions` or `n_parallel_gpus` named Colab sessions
    if gcfg.reuse_sessions:
        worker_names = list(gcfg.reuse_sessions)
        n_workers = len(worker_names)
    else:
        n_workers = min(int(gcfg.n_parallel_gpus), len(cells))
        worker_names = [f"{gcfg.session_prefix}-w{i}" for i in range(n_workers)]
    worker_load: dict[str, float] = {w: 0.0 for w in worker_names}
    worker_cells: dict[str, list[str]] = {w: [] for w in worker_names}

    active_cells = cells
    if gcfg.cell_filter:
        allowed_cids = set(gcfg.cell_filter)
        active_cells = [c for c in cells if c.cell_id in allowed_cids]
        if not active_cells:
            raise ValueError(f"cell_filter {gcfg.cell_filter!r} matched 0 cells")

    for cell in sorted(active_cells, key=lambda c: -c.est_stage1_pflops):
        w_best = min(worker_names, key=lambda w: worker_load[w])
        cell.assigned_worker = w_best
        worker_load[w_best] += cell.est_stage1_pflops
        worker_cells[w_best].append(cell.cell_id)

    return {
        "identifiability": ident,
        "snipe_schedule": [[s.raw for s in rnd] for rnd in schedule],
        "round1_has_l4": any(s.gpu == "L4" for s in schedule[0]),
        "execution_mode": "foreground_timeout_0",
        "heartbeat_interval_s": float(gcfg.heartbeat_interval_s),
        "stop_on_done": bool(gcfg.stop_on_done),
        "stop_on_exception": False,  # HARD INVARIANT: never kill warm VM on Python exception
        "n_parallel_gpus": n_workers,
        "tier_param_counts": tier_params,
        "worker_assignments": {
            w: {
                "cells": worker_cells[w],
                "n_cells": len(worker_cells[w]),
                "est_total_pflops": round(worker_load[w], 3),
            }
            for w in worker_names
        },
        "cells": [asdict(c) for c in cells],
        "config": asdict(gcfg),
    }


def fit_scaling_grid_measurements(
    measurements: Sequence[dict[str, float] | tuple[float, float, float]],
    *,
    uniform_bits: float | None = None,
    eval_point: tuple[float, float] | None = None,
    max_abs_log_nd_corr: float = MAX_ABS_LOG_ND_CORR,
    n_boot: int = 200,
    seed: int = 7,
) -> dict[str, Any]:
    """Validate `(N, D)` identifiability and fit Chinchilla `L_inf` via `eval_harness.fit_chinchilla_bayes_floor`."""
    n_list, d_list = [], []
    for row in measurements:
        if isinstance(row, dict):
            n_list.append(float(row.get("N_params", row.get("N"))))
            d_list.append(float(row.get("D_samples", row.get("D"))))
        else:
            n_list.append(float(row[0]))
            d_list.append(float(row[1]))

    ident = validate_scaling_grid_identifiability(
        n_list, d_list, max_abs_log_nd_corr=float(max_abs_log_nd_corr)
    )
    fit = fit_chinchilla_bayes_floor(
        measurements,
        uniform_bits=uniform_bits,
        eval_point=eval_point,
        n_boot=int(n_boot),
        seed=int(seed),
    )
    return {"grid_identifiability": ident, "chinchilla_fit": fit}


def _build_worker_batch_script(worker_name: str, cells: Sequence[dict[str, Any]], gcfg: ScalingGridConfig) -> str:
    """Render a remote bash runner executing a worker's assigned scaling-grid cells sequentially."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'STATUS_FILE="{REMOTE}/scaling_{worker_name}_status"',
        'rm -f "$STATUS_FILE"',
        "write_fail_status() {",
        "  local rc=$?",
        '  if [[ ! -f "$STATUS_FILE" ]]; then echo "FAILED: rc=$rc" > "$STATUS_FILE"; fi',
        "}",
        "trap write_fail_status EXIT",
        f'if [[ -f "{REMOTE}/.hf_token" ]]; then',
        f'  chmod 600 "{REMOTE}/.hf_token"',
        f'  export HF_TOKEN="$(cat "{REMOTE}/.hf_token")"',
        '  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"',
        "fi",
        f'export PYTHONPATH="{REMOTE}/src:{REMOTE}:${{PYTHONPATH:-}}"',
        f'cd "{REMOTE}"',
        f'echo "=== Free disk check ({REMOTE}) before scaling cells ==="',
        f'df -h "{REMOTE}"',
        "pip install -q --no-input soundfile soxr huggingface_hub onnx onnxscript onnxruntime",
    ]
    for cell in cells:
        cid = cell["cell_id"]
        cell_work_dir = f"{REMOTE}/scaling_work/{cid}"
        cmd_lines = [
            f'echo "=== SCALING CELL {cid} (tier={cell["model_tier"]}, frac={cell["data_fraction"]}, N={cell["n_params_serving"]}, D={cell["d_samples"]}, steps_s1={cell["steps_stage1"]}, steps_s2={cell["steps_stage2"]}) ==="',
            f'python3 -u "{REMOTE}/scripts/w3_train_worker.py" \\',
            f'  --stage "{gcfg.stage}" \\',
            f'  --model-preset "{cell["model_tier"]}" \\',
            f'  --data-fraction {float(cell["data_fraction"])} \\',
            f'  --max-train-tracks {int(cell["d_samples"])} \\',
            f'  --hf-repo "{gcfg.hf_repo}" \\',
            f'  --hf-teachers-prefix "{gcfg.hf_teachers_prefix}" \\',
            f'  --hf-ckpt-prefix "{cell["hf_ckpt_subdir"]}" \\',
            f'  --stage2-pack-prefix "{gcfg.hf_stage2_pack_prefix}" \\',
            f'  --surgical-npz-hf-path "{gcfg.surgical_npz_hf_path}" \\',
            f'  --work-dir "{cell_work_dir}" \\',
            '  --shm-opus-dir "/dev/shm/eigenrhythm_w3_opus" \\',
        ]
        if gcfg.shared_cache_dir:
            cmd_lines.append(f'  --shared-cache-dir "{gcfg.shared_cache_dir}" \\')
            cmd_lines.append('  --audio-cache-mode frontend_mmap \\')
        if not gcfg.push_to_hf:
            cmd_lines.append("  --no-hf-push \\")
        elif gcfg.skip_push_stage1_ckpt and gcfg.stage == "both":
            cmd_lines.append("  --skip-push-stage1-ckpt \\")
        cmd_lines.extend([
            f'  --ckpt-every-steps {int(gcfg.ckpt_every_steps)} \\',
            f'  --preflight-seconds {float(gcfg.preflight_seconds)} \\',
            f'  --min-mfu-pct {float(gcfg.min_mfu_pct)} \\',
            f'  {"--use-qk-norm" if gcfg.use_qk_norm else "--no-qk-norm"} \\',
            f'  --drop-ratio {float(gcfg.drop_ratio)} \\',
            f'  --batch-size {int(cell["batch_size"])} \\',
            f'  --steps-stage1 {int(cell["steps_stage1"])} \\',
            f'  --steps-stage2 {int(cell["steps_stage2"])} \\',
            f'  --seed {int(gcfg.seed)}',
        ])
        if gcfg.cleanup_local_ckpts:
            if gcfg.keep_stage2_local_ckpt:
                cmd_lines.append(f'rm -f "{cell_work_dir}"/stage1_*.pt')
            else:
                cmd_lines.append(f'rm -f "{cell_work_dir}"/*.pt')
        lines.extend(cmd_lines)
    lines.append('echo "OK" > "$STATUS_FILE"')
    return "\n".join(lines) + "\n"


def _build_foreground_exec_code(worker_name: str, heartbeat_s: float = HEARTBEAT_INTERVAL_S) -> str:
    """Build foreground Jupyter-kernel runner code for a scaling worker (NEVER detached; <=60s heartbeats)."""
    return _build_generic_foreground_exec_code(
        heartbeat_s=heartbeat_s,
        launcher_script=f"{REMOTE}/launch_{worker_name}.sh",
        status_file=f"{REMOTE}/scaling_{worker_name}_status",
        pid_file=f"{REMOTE}/scaling_{worker_name}.pid",
        log_file=f"{REMOTE}/scaling_{worker_name}.log",
    )


def run_scaling_grid_colab(
    gcfg: ScalingGridConfig,
    *,
    cfg: Config | None = None,
    dry_run: bool = True,
    verify_chinchilla_smoke: bool = False,
    colab_fn: Callable[..., str] = _colab,
    exec_fn: Callable[..., str] = _exec_retry,
    foreground_exec_fn: Callable[..., str] | None = None,
    balance_fn: Callable[[Config], tuple[float | None, int | None]] = colab_balance,
    stop_fn: Callable[[Config, str], tuple[str, float | None, int | None]] = stop_named_colab_session,
    sleep_fn: Callable[[float], None] = time.sleep,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Validate & plan the parallel-GPU scaling grid (0 CU in `dry_run`), or launch parallel Colab workers."""
    plan = build_scaling_grid_plan(gcfg)
    plan["dry_run"] = bool(dry_run)

    if verify_chinchilla_smoke:
        # Synthetic Chinchilla recovery smoke on the exact planned (N, D) grid
        rng = np.random.default_rng(int(gcfg.seed))
        synth_rows = []
        for c in plan["cells"]:
            nv = float(c["n_params_serving"])
            dv = float(c["d_samples"])
            loss_bits = 8.20 + 2.4e4 * (nv ** (-0.52)) + 1.8e2 * (dv ** (-0.42)) + float(rng.normal(scale=0.005))
            synth_rows.append({"N_params": nv, "D_samples": dv, "bits_per_play": max(0.1, loss_bits)})
        plan["chinchilla_smoke_fit"] = fit_scaling_grid_measurements(
            synth_rows, uniform_bits=math.log2(10_247.0), n_boot=40, seed=gcfg.seed
        )

    if dry_run:
        return plan

    resolved_cfg = cfg if cfg is not None else load_config()
    pre_bal = balance_fn(resolved_cfg)
    log.info("Pre-launch Colab balance: %s", pre_bal)

    cells_by_worker: dict[str, list[dict[str, Any]]] = {}
    for c in plan["cells"]:
        if c.get("assigned_worker"):
            cells_by_worker.setdefault(c["assigned_worker"], []).append(c)

    reuse_set = set(gcfg.reuse_sessions)

    def _dispatch_worker(worker_name: str, w_cells: list[dict[str, Any]]) -> dict[str, Any]:
        if worker_name in reuse_set:
            gpu_label = "REUSED"
        else:
            spec = snipe_colab_gpu(
                resolved_cfg,
                session=worker_name,
                snipe_gpus=gcfg.snipe_gpus,
                snipe_rounds=gcfg.snipe_rounds,
                allow_l4_after_rounds=gcfg.allow_l4_after_rounds,
                colab_fn=colab_fn,
                sleep_fn=sleep_fn,
            )
            gpu_label = spec.raw
        completed_cleanly = False
        try:
            with tempfile.TemporaryDirectory(prefix=f"w3_scale_{worker_name}_") as td:
                td_p = Path(td)
                tar_local = build_w3_payload_tarball(
                    td_p / "w3_scale_payload.tar.gz",
                    script_names=("w3_train_worker.py", "w3_teacher_worker.py", "clean_wave3_data.py"),
                    repo_root=repo_root,
                )
                launcher = td_p / f"launch_{worker_name}.sh"
                launcher.write_text(_build_worker_batch_script(worker_name, w_cells, gcfg), encoding="utf-8")
                colab_fn(resolved_cfg, "upload", "-s", worker_name, str(tar_local), f"{REMOTE}/w3_scale_payload.tar.gz", timeout=300)
                colab_fn(resolved_cfg, "upload", "-s", worker_name, str(launcher), f"{REMOTE}/launch_{worker_name}.sh", timeout=120)
                tok_src = resolve_hf_token_file(resolved_cfg, td_p)
                if tok_src is not None:
                    colab_fn(resolved_cfg, "upload", "-s", worker_name, str(tok_src), f"{REMOTE}/.hf_token", timeout=120)

            unpack_code = (
                "import os, pathlib, sys, tarfile\n"
                f"pathlib.Path('{REMOTE}/scripts').mkdir(parents=True, exist_ok=True)\n"
                f"with tarfile.open('{REMOTE}/w3_scale_payload.tar.gz', 'r:gz') as tf:\n"
                f"    tf.extractall('{REMOTE}')\n"
                f"if os.path.isfile('{REMOTE}/.hf_token'):\n"
                f"    os.chmod('{REMOTE}/.hf_token', 0o600)\n"
                f"sys.path.insert(0, '{REMOTE}/src')\n"
                f"sys.path.insert(0, '{REMOTE}')\n"
                "import eigenrhythm.encoder_v2.model as _m\n"
                "import scripts.w3_train_worker as _w\n"
                "print('PAYLOAD_OK', bool(_m), bool(_w))\n"
            )
            exec_fn(resolved_cfg, worker_name, unpack_code, timeout=180)

            fg_code = _build_foreground_exec_code(worker_name, heartbeat_s=gcfg.heartbeat_interval_s)
            while True:
                if foreground_exec_fn is not None:
                    out = foreground_exec_fn(resolved_cfg, worker_name, fg_code)
                elif exec_fn is not _exec_retry:
                    out = exec_fn(resolved_cfg, worker_name, fg_code, timeout=0)
                else:
                    out = _colab_exec_foreground_stream(
                        resolved_cfg,
                        worker_name,
                        fg_code,
                        log_prefix=worker_name,
                    )
                if "STATUS::OK" in out:
                    completed_cleanly = True
                    break
                if "STATUS::FAILED" in out or "DEAD_NO_STATUS::" in out:
                    raise RuntimeError(
                        f"Remote scaling worker {worker_name} failed (VM kept warm for inspection): {out.strip()[-800:]}"
                    )
                if "ALIVE::" in out:
                    sleep_fn(1.0)
                    continue
                raise RuntimeError(
                    f"Foreground colab exec for {worker_name} ended without STATUS::OK (VM kept warm for inspection): {out.strip()[-800:]}"
                )

            return {
                "worker": worker_name,
                "gpu": gpu_label,
                "n_cells": len(w_cells),
                "completed_cleanly": True,
                "dispatched": True,
            }
        finally:
            # HARD INVARIANT: NEVER kill a warm VM on Python/worker exception; NEVER call `colab stop --all`
            if completed_cleanly and gcfg.stop_on_done:
                stop_fn(resolved_cfg, worker_name)

    dispatched: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(cells_by_worker)) as pool:
        futs = {pool.submit(_dispatch_worker, w, cs): w for w, cs in cells_by_worker.items()}
        for fut in as_completed(futs):
            w = futs[fut]
            dispatched[w] = fut.result()
    plan["dispatched_workers"] = dispatched
    return plan


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chinchilla L_inf parallel-GPU scaling-grid harness (#578)")
    p.add_argument("--dry-run", action="store_true", help="Validate plan + identifiability with ZERO Colab calls (0 CU)")
    p.add_argument("--verify-chinchilla-smoke", action="store_true", help="Also run synthetic Chinchilla recovery fit in --dry-run")
    p.add_argument("--fit-results-json", default=None, help="Fit completed JSON measurements directly via fit_chinchilla_bayes_floor")
    p.add_argument("--uniform-bits", type=float, default=math.log2(10_247.0))
    p.add_argument("--session-prefix", default="eigenrhythm-w3-scale")
    p.add_argument("--reuse-session", default=None, help="Comma-separated warm Colab session name(s) to reuse directly (skips snipe)")
    p.add_argument("--shared-cache-dir", default=None, help="Shared remote cache dir on Colab (e.g. /content/w3_train_work)")
    p.add_argument("--n-parallel-gpus", type=int, default=3)
    p.add_argument("--model-tiers", default="25m,125m,250m")
    p.add_argument("--data-fractions", default="0.125,0.25,0.50,1.00")
    p.add_argument("--total-teacher-samples", type=int, default=115_000)
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-teachers-prefix", default="wave3_v2_teachers")
    p.add_argument("--hf-ckpt-prefix", default="wave3_v2_scaling_grid")
    p.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    p.add_argument("--steps-scale", type=float, default=1.0)
    p.add_argument("--steps-stage2", type=int, default=2_000)
    p.add_argument("--ckpt-every-steps", type=int, default=0)
    p.add_argument("--preflight-seconds", type=float, default=20.0)
    p.add_argument("--min-mfu-pct", type=float, default=5.0)
    p.add_argument("--no-hf-push", action="store_true", default=False)
    p.add_argument("--push-stage1-ckpt", action="store_true", default=False)
    p.add_argument("--no-cleanup-local-ckpts", action="store_true", default=False)
    p.add_argument("--keep-stage2-local-ckpt", action="store_true", default=False)
    p.add_argument("--cell-ids", default=None, help="Optional comma-separated subset of cell_ids to dispatch")
    p.add_argument("--stop-on-done", action="store_true", default=False)
    p.add_argument("--out-json", default=None, help="Optional path to save plan or fit JSON")
    p.add_argument("--heartbeat-s", type=float, default=HEARTBEAT_INTERVAL_S)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    if args.fit_results_json:
        raw = json.loads(Path(args.fit_results_json).read_text(encoding="utf-8"))
        rows = raw["measurements"] if isinstance(raw, dict) and "measurements" in raw else raw
        out = fit_scaling_grid_measurements(rows, uniform_bits=args.uniform_bits, seed=args.seed)
    else:
        tiers = tuple(t.strip().lower() for t in args.model_tiers.split(",") if t.strip())
        fracs = tuple(float(x.strip()) for x in args.data_fractions.split(",") if x.strip())
        reuse = tuple(s.strip() for s in args.reuse_session.split(",") if s.strip()) if args.reuse_session else ()
        cfilter = tuple(s.strip() for s in args.cell_ids.split(",") if s.strip()) if args.cell_ids else ()
        gcfg = ScalingGridConfig(
            session_prefix=args.session_prefix,
            reuse_sessions=reuse,
            shared_cache_dir=args.shared_cache_dir,
            n_parallel_gpus=args.n_parallel_gpus,
            stop_on_done=bool(args.stop_on_done),
            model_tiers=tiers,
            data_fractions=fracs,
            total_teacher_samples=args.total_teacher_samples,
            hf_repo=args.hf_repo,
            hf_teachers_prefix=args.hf_teachers_prefix,
            hf_ckpt_prefix=args.hf_ckpt_prefix,
            stage=args.stage,
            steps_scale=args.steps_scale,
            steps_stage2=args.steps_stage2,
            ckpt_every_steps=args.ckpt_every_steps,
            preflight_seconds=args.preflight_seconds,
            min_mfu_pct=args.min_mfu_pct,
            push_to_hf=not bool(args.no_hf_push),
            skip_push_stage1_ckpt=not bool(args.push_stage1_ckpt),
            cleanup_local_ckpts=not bool(args.no_cleanup_local_ckpts),
            keep_stage2_local_ckpt=bool(args.keep_stage2_local_ckpt),
            cell_filter=cfilter,
            seed=args.seed,
            heartbeat_interval_s=args.heartbeat_s,
        )
        out = run_scaling_grid_colab(
            gcfg,
            dry_run=bool(args.dry_run),
            verify_chinchilla_smoke=bool(args.verify_chinchilla_smoke),
        )

    if args.out_json:
        op = Path(args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Compact printable view (omit verbose per-cell encoder_cfg in stdout)
    printable = dict(out)
    if "cells" in printable:
        printable["cells"] = [{k: v for k, v in c.items() if k != "encoder_cfg"} for c in printable["cells"]]
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
