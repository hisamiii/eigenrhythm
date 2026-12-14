#!/usr/bin/env python3
"""Colab GPU Orchestrator for Wave 3 High-MFU `encoder_v2_base` Training (`#550`).

HARD SAFETY INVARIANTS (aligned with `scripts/run_wave2b_colab.py` & `AGENTS.md`):
  1. **Multi-round snipe priority**: `("G4", "A100:HM", "A100", "H100")` ONLY in round 1+.
     - `L4` is STRICTLY FORBIDDEN in round 1 (and disabled in all rounds by default unless
       explicitly opted in via `--allow-l4-after-rounds >= 2`).
     - `T4` is ALWAYS FORBIDDEN.
  2. **Shared Colab hygiene**: NEVER calls `colab stop --all`, NEVER touches `[?]` sessions.
  3. **Warm-VM preservation on exception**: `finally:` NEVER kills a warm VM on a Python,
     pre-flight gate, or network exception (`stop_on_done=False` default; only stops named
     `-s <session>` if `completed_cleanly and stop_on_done`).
  4. **Modular `#580` config hooks**: passes `--use-qk-norm` / `--no-qk-norm`, `--drop-ratio`,
     `--use-block-attnres`, `--loop-upper-repeats` cleanly into `w3_train_worker.py`.
  5. **0-CU pre-flight mode (`--dry-run`)**: prints full validated snipe + model + MFU plan with
     ZERO Colab CLI calls.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.config import Config
from scripts.extract_w3_teachers_colab import (
    DEFAULT_BACKOFF_SCHEDULE_S,
    DEFAULT_SNIPE_GPUS,
    DEFAULT_SNIPE_ROUNDS,
    HEARTBEAT_INTERVAL_S,
    AcceleratorSpec,
    validate_snipe_plan,
)

log = logging.getLogger("train_encoder_v2_colab")


@dataclass
class TrainColabConfig:
    session: str = "eigenrhythm-w3-train"
    reuse_session: bool = False
    snipe_gpus: tuple[str, ...] = DEFAULT_SNIPE_GPUS
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS
    allow_l4_after_rounds: int = 0
    stop_on_done: bool = False  # NEVER kill warm VM unless completed cleanly & requested
    stage: str = "both"
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_teachers_prefix: str = "wave3_v2_teachers"
    hf_ckpt_prefix: str = "wave3_v2_checkpoints"
    # Modular `#580` architecture hooks
    use_qk_norm: bool = True
    drop_ratio: float = 0.45
    use_block_attnres: bool = False
    loop_upper_repeats: int = 1
    # High-MFU training knobs
    batch_size: int = 256
    steps_stage1: int = 20_000
    steps_stage2: int = 6_000
    warmup_steps: int = 500
    unmasked_tail_frac: float = 0.15
    use_fp8: bool = False
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 40.0
    poll_interval_s: float = 30.0


def _snipe_colab_gpu(cfg: Config, dcfg: TrainColabConfig) -> AcceleratorSpec:
    schedule = validate_snipe_plan(
        dcfg.snipe_gpus,
        snipe_rounds=dcfg.snipe_rounds,
        allow_l4_after_rounds=dcfg.allow_l4_after_rounds,
    )
    for r_idx, round_specs in enumerate(schedule, start=1):
        for spec in round_specs:
            log.info("[snipe round %d/%d] trying %s on session %s ...", r_idx, len(schedule), spec.raw, dcfg.session)
            res = _colab(cfg, spec.colab_new_args(dcfg.session), timeout=300, check=False)
            if res.returncode == 0:
                log.info("Sniped %s cleanly on session %s!", spec.raw, dcfg.session)
                return spec
            log.warning("Snipe miss %s (rc=%d): %s", spec.raw, res.returncode, (res.stderr or "")[-200:])
        if r_idx < len(schedule):
            delay = DEFAULT_BACKOFF_SCHEDULE_S[min(r_idx - 1, len(DEFAULT_BACKOFF_SCHEDULE_S) - 1)]
            log.info("Round %d exhausted; sleeping %.1fs before next snipe round...", r_idx, delay)
            time.sleep(delay)
    raise RuntimeError(f"Failed to allocate GPU after {len(schedule)} rounds for session {dcfg.session!r}")


def _build_remote_train_script(dcfg: TrainColabConfig) -> str:
    qk_flag = "--use-qk-norm" if dcfg.use_qk_norm else "--no-qk-norm"
    attnres_flag = "--use-block-attnres" if dcfg.use_block_attnres else ""
    fp8_flag = "--use-fp8" if dcfg.use_fp8 else ""
    return f"""#!/usr/bin/env bash
set -euo pipefail
STATUS_FILE="{REMOTE}/w3_train_status"
rm -f "$STATUS_FILE"
write_fail_status() {{
  local rc=$?
  if [[ ! -f "$STATUS_FILE" ]]; then
    echo "FAILED: rc=$rc" > "$STATUS_FILE"
  fi
}}
trap write_fail_status EXIT
export PYTHONPATH="{REMOTE}/src:{REMOTE}:${{PYTHONPATH:-}}"
python3 "{REMOTE}/w3_train_worker.py" \\
  --stage "{dcfg.stage}" \\
  --hf-repo "{dcfg.hf_repo}" \\
  --hf-teachers-prefix "{dcfg.hf_teachers_prefix}" \\
  --hf-ckpt-prefix "{dcfg.hf_ckpt_prefix}" \\
  --work-dir "{REMOTE}/w3_train_work" \\
  --shm-cache-dir "/dev/shm/eigenrhythm_w3_feats" \\
  {qk_flag} \\
  --drop-ratio {float(dcfg.drop_ratio)} \\
  {attnres_flag} \\
  --loop-upper-repeats {int(dcfg.loop_upper_repeats)} \\
  --batch-size {int(dcfg.batch_size)} \\
  --steps-stage1 {int(dcfg.steps_stage1)} \\
  --steps-stage2 {int(dcfg.steps_stage2)} \\
  --warmup-steps {int(dcfg.warmup_steps)} \\
  --unmasked-tail-frac {float(dcfg.unmasked_tail_frac)} \\
  --preflight-seconds {float(dcfg.preflight_seconds)} \\
  --min-mfu-pct {float(dcfg.min_mfu_pct)} \\
  {fp8_flag}
echo "OK" > "$STATUS_FILE"
"""


def run_train_colab(dcfg: TrainColabConfig, *, dry_run: bool = False) -> dict:
    """Validate plan (0 CU in dry_run) or dispatch detached high-MFU training to Colab."""
    schedule = validate_snipe_plan(
        dcfg.snipe_gpus,
        snipe_rounds=dcfg.snipe_rounds,
        allow_l4_after_rounds=dcfg.allow_l4_after_rounds,
    )
    plan = {
        "dry_run": bool(dry_run),
        "session": dcfg.session,
        "reuse_session": bool(dcfg.reuse_session),
        "snipe_schedule": [[s.raw for s in rnd] for rnd in schedule],
        "round1_has_l4": any(s.gpu == "L4" for s in schedule[0]),
        "stop_on_done": bool(dcfg.stop_on_done),
        "stop_on_exception": False,  # HARD INVARIANT: never kill warm VM on Python exception
        "hooks_580": {
            "use_qk_norm": bool(dcfg.use_qk_norm),
            "drop_ratio": float(dcfg.drop_ratio),
            "use_block_attnres": bool(dcfg.use_block_attnres),
            "loop_upper_repeats": int(dcfg.loop_upper_repeats),
        },
        "config": asdict(dcfg),
    }
    if dry_run:
        return plan

    cfg = Config.load()
    pre_bal = colab_balance(cfg)
    log.info("Pre-launch Colab balance: %s", pre_bal)

    if not dcfg.reuse_session:
        _snipe_colab_gpu(cfg, dcfg)

    completed_cleanly = False
    try:
        repo_root = Path(__file__).resolve().parent.parent
        worker_local = repo_root / "scripts" / "w3_train_worker.py"
        _colab(cfg, ["upload", "-s", dcfg.session, str(worker_local), f"{REMOTE}/w3_train_worker.py"], timeout=120)

        launch_sh = _build_remote_train_script(dcfg)
        launch_code = (
            "from pathlib import Path; import subprocess\n"
            f"Path('{REMOTE}/launch_w3_train.sh').write_text({launch_sh!r})\n"
            f"p = subprocess.Popen(['bash', '{REMOTE}/launch_w3_train.sh'], "
            f"stdout=open('{REMOTE}/w3_train.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
            f"Path('{REMOTE}/w3_train.pid').write_text(str(p.pid))\n"
            "print('LAUNCHED_PID', p.pid)\n"
        )
        _exec_retry(cfg, dcfg.session, launch_code, timeout=120)

        last_hb = time.monotonic()
        while True:
            time.sleep(float(dcfg.poll_interval_s))
            now = time.monotonic()
            hb_stmt = "print('w3-train-heartbeat')" if (now - last_hb) >= HEARTBEAT_INTERVAL_S else ""
            if hb_stmt:
                last_hb = now
            poll_code = (
                "import os, pathlib\n"
                f"{hb_stmt}\n"
                f"sf = pathlib.Path('{REMOTE}/w3_train_status')\n"
                f"pf = pathlib.Path('{REMOTE}/w3_train.pid')\n"
                "if sf.exists():\n"
                "    print('STATUS::' + sf.read_text().strip())\n"
                "else:\n"
                "    pid = int(pf.read_text().strip()) if pf.exists() else -1\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "        print('ALIVE::' + str(pid))\n"
                "    except OSError:\n"
                "        print('DEAD_NO_STATUS::' + str(pid))\n"
            )
            out = _exec_retry(cfg, dcfg.session, poll_code, timeout=120)
            if "STATUS::OK" in out:
                completed_cleanly = True
                break
            if "STATUS::FAILED" in out or "DEAD_NO_STATUS::" in out:
                raise RuntimeError(f"Remote training worker failed (VM kept warm for inspection): {out.strip()}")

        plan["completed_cleanly"] = True
        return plan
    finally:
        # HARD INVARIANT: NEVER kill a warm VM on Python/worker exception; NEVER call `colab stop --all`
        if completed_cleanly and dcfg.stop_on_done:
            stop_named_colab_session(cfg, dcfg.session)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 3 Colab high-MFU encoder_v2_base training launcher (#550)")
    p.add_argument("--session", default="eigenrhythm-w3-train")
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--gpus", default=",".join(DEFAULT_SNIPE_GPUS))
    p.add_argument("--snipe-rounds", type=int, default=DEFAULT_SNIPE_ROUNDS)
    p.add_argument("--allow-l4-after-rounds", type=int, default=0)
    p.add_argument("--stop-on-done", action="store_true")
    p.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-teachers-prefix", default="wave3_v2_teachers")
    p.add_argument("--hf-ckpt-prefix", default="wave3_v2_checkpoints")
    # Modular `#580` config hooks
    p.add_argument("--use-qk-norm", dest="use_qk_norm", action="store_true", default=True)
    p.add_argument("--no-qk-norm", dest="use_qk_norm", action="store_false")
    p.add_argument("--drop-ratio", type=float, default=0.45)
    p.add_argument("--use-block-attnres", action="store_true", default=False)
    p.add_argument("--loop-upper-repeats", type=int, default=1)
    # High-MFU training knobs
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--steps-stage1", type=int, default=20_000)
    p.add_argument("--steps-stage2", type=int, default=6_000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--unmasked-tail-frac", type=float, default=0.15)
    p.add_argument("--use-fp8", action="store_true", default=False)
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=40.0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    dcfg = TrainColabConfig(
        session=args.session,
        reuse_session=args.reuse_session,
        snipe_gpus=gpus,
        snipe_rounds=args.snipe_rounds,
        allow_l4_after_rounds=args.allow_l4_after_rounds,
        stop_on_done=args.stop_on_done,
        stage=args.stage,
        hf_repo=args.hf_repo,
        hf_teachers_prefix=args.hf_teachers_prefix,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
        use_qk_norm=args.use_qk_norm,
        drop_ratio=args.drop_ratio,
        use_block_attnres=args.use_block_attnres,
        loop_upper_repeats=args.loop_upper_repeats,
        batch_size=args.batch_size,
        steps_stage1=args.steps_stage1,
        steps_stage2=args.steps_stage2,
        warmup_steps=args.warmup_steps,
        unmasked_tail_frac=args.unmasked_tail_frac,
        use_fp8=args.use_fp8,
        preflight_seconds=args.preflight_seconds,
        min_mfu_pct=args.min_mfu_pct,
    )
    res = run_train_colab(dcfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
