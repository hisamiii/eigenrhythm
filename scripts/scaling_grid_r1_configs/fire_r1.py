#!/usr/bin/env python3
"""R1 scaling-grid fire driver (cat2, 2026-12-23).

Dispatches pre-generated R1 grid cells (from `generate_r1_configs.py`) to Colab
GPUs, reusing the exact dispatch machinery and HARD SAFETY INVARIANTS of
`scripts/run_scaling_grid_colab.py`:

  1. `--dry-run` (DEFAULT) makes ZERO Colab calls (0 CU) and prints the full
     plan, rendered worker commands, and gate status.
  2. Multi-round snipe priority strictly matches `train_encoder_v2_colab.py`
     (`("G4", "A100:HM", "A100", "H100", "H100:HM")` round 1+, L4 forbidden in
     round 1 by default, T4 always forbidden via `validate_snipe_plan`).
  3. Foreground BUSY-kernel keepalive: workers run via
     `_colab_exec_foreground_stream` (foreground `colab exec -s <session>
     --timeout 0` with <=60s heartbeats). NEVER detached nohup.
  4. NEVER calls `colab stop --all`, NEVER touches `[?]`/foreign sessions,
     NEVER kills a warm VM on exception (only stops an explicitly named
     session when it completed cleanly AND `--stop-on-done` was passed).
  5. HF_TOKEN strictly via a `0600` file, never printed or on CLI args.

Additional R1-specific fail-closed gates (see R1_PREPARATION.md):
  G1. Combined-design identifiability (original 12 grid points + R1 cells)
      is re-validated before any dispatch; a standalone R1 subset does NOT
      satisfy the stock planner gate, so validation here is on the union.
  G2. Pool-size gate: on launch, `--pool-manifest <jsonl>` (or
      `--pool-count <int>`) must prove the leakage-clean union pool with
      teachers is >= max(cell.requires_pool_min). The worker silently caps
      `--max-train-tracks` at the available pool size, so without this gate a
      cell could train on fewer tracks than planned and corrupt the refit.
  G3. Actual-D recording: after the run, record each cell's ACTUAL n_train
      from worker logs and use it (not the planned D) in the refit.

Regime note: cells carry explicit `steps_stage1` computed with the ORIGINAL
grid rule `default_steps_full * sqrt(D/106266) * 0.35`; the stock planner
cannot express this (it derives steps from sqrt(data_fraction) relative to
`total_teacher_samples`), which is why this driver renders worker commands
directly instead of going through `build_scaling_grid_plan`.

CPU-only safe: everything except an explicit `--launch` is local-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eigenrhythm.audio.colab_bulk import REMOTE, _colab, _exec_retry, colab_balance, stop_named_colab_session  # noqa: E402
from eigenrhythm.config import Config, load_config  # noqa: E402
from scripts.extract_w3_teachers_colab import (  # noqa: E402
    DEFAULT_SNIPE_GPUS,
    DEFAULT_SNIPE_ROUNDS,
    HEARTBEAT_INTERVAL_S,
    _build_foreground_exec_code,
    _colab_exec_foreground_stream,
    build_w3_payload_tarball,
    resolve_hf_token_file,
    snipe_colab_gpu,
    validate_snipe_plan,
)
from scripts.scaling_grid_r1_configs.generate_r1_configs import validate_combined  # noqa: E402


def load_cells(path: Path) -> list[dict]:
    cells = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cells, list) or not cells:
        raise ValueError(f"{path}: expected a non-empty JSON list of cell dicts")
    for c in cells:
        for k in ("cell_id", "model_tier", "d_target", "n_params_serving", "batch_size",
                  "steps_stage1", "steps_stage2", "hf_ckpt_subdir", "requires_pool_min"):
            if k not in c:
                raise ValueError(f"{path}: cell missing required key {k!r}: {c.get('cell_id')}")
    return cells


def count_pool_manifest(path: Path) -> int:
    """Distinct track_id count of a wave-3-style jsonl pool manifest."""
    ids: set[str] = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = row.get("track_id") or row.get("catalog_track_id")
            if tid:
                ids.add(str(tid))
    return len(ids)


def render_worker_command(cell: dict, args: argparse.Namespace) -> list[str]:
    """One w3_train_worker.py invocation for a cell (modeled on the stock planner's renderer)."""
    cmd = [
        f'python3 -u "{REMOTE}/scripts/w3_train_worker.py" \\',
        '  --stage "both" \\',
        f'  --model-preset "{cell["model_tier"]}" \\',
        '  --data-fraction 1.0 \\',
        f'  --max-train-tracks {int(cell["d_target"])} \\',
        f'  --hf-repo "{args.hf_repo}" \\',
        f'  --hf-teachers-prefix "{args.hf_teachers_prefix}" \\',
        f'  --hf-ckpt-prefix "{cell["hf_ckpt_subdir"]}" \\',
        f'  --stage2-pack-prefix "{args.stage2_pack_prefix}" \\',
        f'  --surgical-npz-hf-path "{args.surgical_npz_hf_path}" \\',
        f'  --work-dir "{REMOTE}/scaling_work/{cell["cell_id"]}" \\',
        '  --shm-opus-dir "/dev/shm/eigenrhythm_w3_opus" \\',
        '  --skip-push-stage1-ckpt \\',
        '  --ckpt-every-steps 0 \\',
        f'  --preflight-seconds {float(args.preflight_seconds)} \\',
        f'  --min-mfu-pct {float(args.min_mfu_pct)} \\',
        '  --use-qk-norm \\',
        '  --drop-ratio 0.60 \\',
        f'  --batch-size {int(cell["batch_size"])} \\',
        f'  --steps-stage1 {int(cell["steps_stage1"])} \\',
        f'  --steps-stage2 {int(cell["steps_stage2"])} \\',
        f'  --seed {int(args.seed)}',
    ]
    extra = [str(a) for a in (cell.get("worker_extra_args") or [])]
    if extra:
        cmd[-1] += " \\"
        cmd.extend(f"  {a}" + (" \\" if i < len(extra) - 1 else "") for i, a in enumerate(extra))
    return cmd


def render_launcher(worker_name: str, cells: list[dict], args: argparse.Namespace) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'STATUS_FILE="{REMOTE}/scaling_{worker_name}_status"',
        'rm -f "$STATUS_FILE"',
        "write_fail_status() {",
        '  local rc=$?',
        '  if [[ ! -f "$STATUS_FILE" ]]; then echo "FAILED: rc=$rc" > "$STATUS_FILE"; fi',
        "}",
        "trap write_fail_status EXIT",
        f'if [[ -f "{REMOTE}/.hf_token" ]]; then',
        f'  chmod 600 "{REMOTE}/.hf_token"',
        f'  export HF_TOKEN="$(cat {REMOTE}/.hf_token)"',
        '  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"',
        "fi",
        f'export HF_HOME="{REMOTE}/.hf_home"',
        'mkdir -p "$HF_HOME"',
        'export HF_HUB_CACHE="$HF_HOME/hub"',
        f'export PYTHONPATH="{REMOTE}/src:{REMOTE}:${{PYTHONPATH:-}}"',
        f'cd "{REMOTE}"',
        f'echo "=== Free disk check ({REMOTE}) before R1 scaling cells ==="',
        f'df -h "{REMOTE}"',
        "pip install -q --no-input soundfile soxr huggingface_hub onnx onnxscript onnxruntime",
    ]
    for cell in cells:
        lines.append(f'echo "=== R1 CELL {cell["cell_id"]} (tier={cell["model_tier"]}, D={cell["d_target"]}, '
                     f'N={cell["n_params_serving"]}, steps_s1={cell["steps_stage1"]}, steps_s2={cell["steps_stage2"]}) ==="')
        lines.extend(render_worker_command(cell, args))
        lines.append(f'rm -f "{REMOTE}/scaling_work/{cell["cell_id"]}"/*.pt')
    lines.append('echo "OK" > "$STATUS_FILE"')
    return "\n".join(lines) + "\n"


def assign_workers(cells: list[dict], worker_names: list[str]) -> dict[str, list[dict]]:
    """Greedy LPT load balancing by est_stage1_pflops (same policy as the stock planner)."""
    load = {w: 0.0 for w in worker_names}
    out: dict[str, list[dict]] = {w: [] for w in worker_names}
    for cell in sorted(cells, key=lambda c: -float(c.get("est_stage1_pflops", 0.0))):
        w = min(worker_names, key=lambda x: load[x])
        out[w].append(cell)
        load[w] += float(cell.get("est_stage1_pflops", 0.0))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cells", required=True, help="cells JSON from generate_r1_configs.py")
    p.add_argument("--launch", action="store_true", default=False,
                   help="actually dispatch to Colab (DEFAULT is dry-run: zero CU, zero Colab calls)")
    p.add_argument("--pool-manifest", default=None,
                   help="jsonl pool manifest (track_id per row) proving the union pool size; REQUIRED on --launch")
    p.add_argument("--pool-count", type=int, default=None, help="alternative to --pool-manifest: explicit verified pool size")
    p.add_argument("--reuse-session", default=None, help="comma-separated warm session names (skips snipe)")
    p.add_argument("--n-parallel-gpus", type=int, default=2)
    p.add_argument("--session-prefix", default="eigenrhythm-r1-scale")
    p.add_argument("--snipe-gpus", default=",".join(DEFAULT_SNIPE_GPUS))
    p.add_argument("--snipe-rounds", type=int, default=DEFAULT_SNIPE_ROUNDS)
    p.add_argument("--allow-l4-after-rounds", type=int, default=0)
    p.add_argument("--stop-on-done", action="store_true", default=False)
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-teachers-prefix", default="wave3_v2_teachers")
    p.add_argument("--stage2-pack-prefix", default="phase7_v12/local_pack")
    p.add_argument("--surgical-npz-hf-path", default="wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz")
    p.add_argument("--preflight-seconds", type=float, default=20.0)
    p.add_argument("--min-mfu-pct", type=float, default=5.0)
    p.add_argument("--heartbeat-s", type=float, default=HEARTBEAT_INTERVAL_S)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    cells = load_cells(Path(args.cells))
    pool_min = max(int(c["requires_pool_min"]) for c in cells)

    # G1: combined-design identifiability (original 12 + these cells). Fail closed.
    ident = validate_combined(cells)

    # G2: pool-size gate status.
    pool_count = args.pool_count
    if args.pool_manifest:
        pool_count = count_pool_manifest(Path(args.pool_manifest))
    pool_gate_ok = (pool_count is not None) and (pool_count >= pool_min)

    # LPT worker assignment.
    reuse = tuple(s.strip() for s in (args.reuse_session or "").split(",") if s.strip())
    if reuse:
        worker_names = list(reuse)
    else:
        worker_names = [f"{args.session_prefix}-w{i}" for i in range(max(1, min(args.n_parallel_gpus, len(cells))))]
    assignments = assign_workers(cells, worker_names)

    plan = {
        "mode": "LAUNCH" if args.launch else "DRY-RUN (0 CU, no Colab calls)",
        "cells_file": args.cells,
        "n_cells": len(cells),
        "combined_identifiability": ident,
        "pool_gate": {
            "requires_pool_min": pool_min,
            "verified_pool_count": pool_count,
            "gate_ok": pool_gate_ok,
            "note": "launch refuses to dispatch unless gate_ok (worker silently caps max-train-tracks at pool size otherwise)",
        },
        "worker_assignments": {
            w: {"cells": [c["cell_id"] for c in cs],
                "est_stage1_pflops": round(sum(float(c.get("est_stage1_pflops", 0)) for c in cs), 3),
                "est_wall_min": round(sum(float(c.get("est_stage1_wall_s", 0)) + float(c.get("est_stage2_wall_s", 0)) for c in cs) / 60.0, 1)}
            for w, cs in assignments.items()
        },
    }
    print(json.dumps(plan, indent=2))

    if not args.launch:
        print("\n[dry-run] rendered worker commands per worker (NOT executed):")
        for w, cs in assignments.items():
            print(f"\n--- launcher for {w} ---")
            print(render_launcher(w, cs, args))
        if not pool_gate_ok:
            print(f"\n[GATE G2] pool gate NOT satisfied (need >= {pool_min:,}, verified {pool_count}). "
                  "Assemble the pool first (see R1_PREPARATION.md); launch will refuse until then.")
        print("\n[dry-run] no Colab calls made. Re-run with --launch when H100 time is available and gates pass.")
        return 0

    # ---- launch path (only here do we touch Colab) ----
    if not pool_gate_ok:
        raise SystemExit(f"GATE G2 FAIL-CLOSED: pool {pool_count} < required {pool_min:,}; refusing to dispatch. "
                         "Build the union pool first (R1_PREPARATION.md section 'Data assembly plan').")
    validate_snipe_plan(tuple(s.strip() for s in args.snipe_gpus.split(",") if s.strip()),
                        snipe_rounds=args.snipe_rounds, allow_l4_after_rounds=args.allow_l4_after_rounds)

    cfg: Config = load_config()
    pre_bal = colab_balance(cfg)
    print(f"[launch] pre-launch Colab balance: {pre_bal}", flush=True)

    snipe_gpus = tuple(s.strip() for s in args.snipe_gpus.split(",") if s.strip())
    reuse_set = set(reuse)

    def _dispatch_worker(worker_name: str, w_cells: list[dict]) -> dict:
        if worker_name in reuse_set:
            gpu_label = "REUSED"
        else:
            spec = snipe_colab_gpu(cfg, session=worker_name, snipe_gpus=snipe_gpus,
                                   snipe_rounds=args.snipe_rounds,
                                   allow_l4_after_rounds=args.allow_l4_after_rounds)
            gpu_label = spec.raw
        completed_cleanly = False
        try:
            with tempfile.TemporaryDirectory(prefix=f"r1_scale_{worker_name}_") as td:
                td_p = Path(td)
                tar_local = build_w3_payload_tarball(
                    td_p / "r1_scale_payload.tar.gz",
                    script_names=("w3_train_worker.py", "w3_teacher_worker.py", "clean_wave3_data.py"),
                    repo_root=_REPO_ROOT,
                )
                launcher = td_p / f"launch_{worker_name}.sh"
                launcher.write_text(render_launcher(worker_name, w_cells, args), encoding="utf-8")
                _colab(cfg, "upload", "-s", worker_name, str(tar_local), f"{REMOTE}/r1_scale_payload.tar.gz", timeout=300)
                _colab(cfg, "upload", "-s", worker_name, str(launcher), f"{REMOTE}/launch_{worker_name}.sh", timeout=120)
                tok_src = resolve_hf_token_file(cfg, td_p)
                if tok_src is not None:
                    _colab(cfg, "upload", "-s", worker_name, str(tok_src), f"{REMOTE}/.hf_token", timeout=120)

            unpack_code = (
                "import os, pathlib, sys, tarfile\n"
                f"pathlib.Path('{REMOTE}/scripts').mkdir(parents=True, exist_ok=True)\n"
                f"with tarfile.open('{REMOTE}/r1_scale_payload.tar.gz', 'r:gz') as tf:\n"
                f"    tf.extractall('{REMOTE}')\n"
                f"if os.path.isfile('{REMOTE}/.hf_token'):\n"
                f"    os.chmod('{REMOTE}/.hf_token', 0o600)\n"
                f"sys.path.insert(0, '{REMOTE}/src')\n"
                f"sys.path.insert(0, '{REMOTE}')\n"
                "import eigenrhythm.encoder_v2.model as _m\n"
                "import scripts.w3_train_worker as _w\n"
                "print('PAYLOAD_OK', bool(_m), bool(_w))\n"
            )
            _exec_retry(cfg, worker_name, unpack_code, timeout=180)

            fg_code = _build_foreground_exec_code(
                heartbeat_s=args.heartbeat_s,
                launcher_script=f"{REMOTE}/launch_{worker_name}.sh",
                status_file=f"{REMOTE}/scaling_{worker_name}_status",
                pid_file=f"{REMOTE}/scaling_{worker_name}.pid",
                log_file=f"{REMOTE}/scaling_{worker_name}.log",
            )
            while True:
                out = _colab_exec_foreground_stream(cfg, worker_name, fg_code, log_prefix=worker_name)
                if "STATUS::OK" in out:
                    completed_cleanly = True
                    break
                if "STATUS::FAILED" in out or "DEAD_NO_STATUS::" in out:
                    raise RuntimeError(f"R1 worker {worker_name} failed (VM kept warm for inspection): {out.strip()[-800:]}")
                if "ALIVE::" in out:
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"foreground exec for {worker_name} ended without STATUS::OK (VM kept warm): {out.strip()[-800:]}")
            return {"worker": worker_name, "gpu": gpu_label, "n_cells": len(w_cells), "completed_cleanly": True}
        finally:
            # HARD INVARIANT: never kill a warm VM on exception; never `colab stop --all`.
            if completed_cleanly and args.stop_on_done:
                stop_named_colab_session(cfg, worker_name)

    results = {}
    with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        futs = {pool.submit(_dispatch_worker, w, cs): w for w, cs in assignments.items()}
        for fut in as_completed(futs):
            w = futs[fut]
            results[w] = fut.result()
    print(json.dumps({"dispatched": results}, indent=2))
    print("\n[post-run checklist] (G3) record each cell's ACTUAL n_train from worker logs and use it in the refit: "
          "python3 scripts/fit_scaling_grid_bayes_floor.py --grid-dir <dir-with-original-plus-r1-measurements> "
          "--out-json data/scaling_grid/scaling_law_bayes_floor_r1.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
