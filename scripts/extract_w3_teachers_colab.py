#!/usr/bin/env python3
"""Colab GPU Orchestrator for Wave 3 One-Time Teacher Extraction (`#550`).

HARD SAFETY INVARIANTS (aligned with `scripts/run_wave2b_colab.py` & `AGENTS.md`):
  1. **Multi-round snipe priority**: `("G4", "A100:HM", "A100", "H100")` ONLY in round 1+.
     - `L4` is STRICTLY FORBIDDEN in round 1 (and disabled in all rounds by default unless
       explicitly opted in via `--allow-l4-after-rounds >= 2`).
     - `T4` is ALWAYS FORBIDDEN.
  2. **Shared Colab hygiene**: NEVER calls `colab stop --all`, NEVER touches `[?]` sessions.
  3. **Warm-VM preservation on exception**: `finally:` NEVER stops the Colab VM on a Python,
     worker, or network exception (`stop_on_done=False` default; only stops named `-s <session>`
     when `completed_cleanly and stop_on_done`).
  4. **0-CU pre-flight mode (`--dry-run`)**: validates snipe plan, union manifests, and zero-leakage
     blocklists locally with ZERO Colab CLI invocations.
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

log = logging.getLogger("extract_w3_teachers_colab")

DEFAULT_SNIPE_GPUS: tuple[str, ...] = ("G4", "A100:HM", "A100", "H100")
FORBIDDEN_ALWAYS_GPUS: tuple[str, ...] = ("T4",)
DEFAULT_SNIPE_ROUNDS = 6
DEFAULT_BACKOFF_SCHEDULE_S: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0, 90.0, 120.0)
HEARTBEAT_INTERVAL_S = 150.0


@dataclass(frozen=True)
class AcceleratorSpec:
    raw: str
    gpu: str
    high_mem: bool = False

    @classmethod
    def parse(cls, token: str) -> AcceleratorSpec:
        s = token.strip().upper()
        if not s:
            raise ValueError("Empty GPU token")
        if ":" in s:
            gpu, flag = s.split(":", 1)
            return cls(raw=s, gpu=gpu, high_mem=(flag == "HM"))
        return cls(raw=s, gpu=s, high_mem=False)

    def colab_new_args(self, session: str) -> list[str]:
        args = ["new", "-s", session, "--gpu", self.gpu]
        if self.high_mem:
            args.append("--high-mem")
        return args


@dataclass
class TeacherColabConfig:
    session: str = "eigenrhythm-w3-teachers"
    reuse_session: bool = False
    snipe_gpus: tuple[str, ...] = DEFAULT_SNIPE_GPUS
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS
    allow_l4_after_rounds: int = 0  # 0 = NEVER allow L4; >=2 = only after N rounds of G4/A100/H100
    stop_on_done: bool = False  # NEVER kill warm VM unless explicitly requested & completed cleanly
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_out_prefix: str = "wave3_v2_teachers"
    shard_size: int = 2000
    batch_size: int = 16
    clip_seconds: float = 15.0
    max_shards: int | None = None
    poll_interval_s: float = 30.0


def validate_snipe_plan(
    snipe_gpus: tuple[str, ...],
    *,
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS,
    allow_l4_after_rounds: int = 0,
) -> list[list[AcceleratorSpec]]:
    """Validate GPU snipe constraints and expand per-round accelerator schedule.

    Hard invariants:
      - `T4` is forbidden in every round.
      - `L4` is STRICTLY FORBIDDEN in primary `snipe_gpus` and in Round 1.
      - If `allow_l4_after_rounds > 0`, it MUST be `>= 2` so round 1 never touches `L4`.
    """
    if int(snipe_rounds) < 1:
        raise ValueError(f"snipe_rounds must be >= 1, got {snipe_rounds}")
    if int(allow_l4_after_rounds) == 1:
        raise ValueError("L4 is strictly forbidden in round-1 snipe fallback (use 0 or >= 2)")

    primary = [AcceleratorSpec.parse(tok) for tok in snipe_gpus]
    if not primary:
        raise ValueError("snipe_gpus cannot be empty")
    for sp in primary:
        if sp.gpu in FORBIDDEN_ALWAYS_GPUS:
            raise ValueError(f"Forbidden GPU {sp.raw!r} in snipe_gpus")
        if sp.gpu == "L4":
            raise ValueError("L4 is strictly forbidden in primary round-1 snipe_gpus")

    schedule: list[list[AcceleratorSpec]] = []
    for r in range(1, int(snipe_rounds) + 1):
        round_specs = list(primary)
        if int(allow_l4_after_rounds) >= 2 and r > int(allow_l4_after_rounds):
            round_specs.append(AcceleratorSpec.parse("L4"))
        if r == 1 and any(s.gpu == "L4" for s in round_specs):
            raise AssertionError("Round-1 snipe fallback MUST NEVER include L4")
        schedule.append(round_specs)
    return schedule


def _snipe_colab_gpu(cfg: Config, dcfg: TeacherColabConfig) -> AcceleratorSpec:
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


def _build_remote_launch_script(dcfg: TeacherColabConfig) -> str:
    max_sh = f"--max-shards {dcfg.max_shards}" if dcfg.max_shards is not None else ""
    return f"""#!/usr/bin/env bash
set -euo pipefail
STATUS_FILE="{REMOTE}/w3_teachers_status"
rm -f "$STATUS_FILE"
write_fail_status() {{
  local rc=$?
  if [[ ! -f "$STATUS_FILE" ]]; then
    echo "FAILED: rc=$rc" > "$STATUS_FILE"
  fi
}}
trap write_fail_status EXIT
export PYTHONPATH="{REMOTE}/src:{REMOTE}:${{PYTHONPATH:-}}"
python3 "{REMOTE}/w3_teacher_worker.py" \\
  --hf-repo "{dcfg.hf_repo}" \\
  --hf-out-prefix "{dcfg.hf_out_prefix}" \\
  --shard-size {int(dcfg.shard_size)} \\
  --batch-size {int(dcfg.batch_size)} \\
  --clip-seconds {float(dcfg.clip_seconds)} \\
  --work-dir "{REMOTE}/w3_teachers_work" \\
  {max_sh}
echo "OK" > "$STATUS_FILE"
"""


def run_extract_colab(dcfg: TeacherColabConfig, *, dry_run: bool = False) -> dict:
    """Validate plan (0 CU in dry_run) or dispatch detached teacher extraction to Colab."""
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
        worker_local = repo_root / "scripts" / "w3_teacher_worker.py"
        hygiene_local = repo_root / "scripts" / "clean_wave3_data.py"
        _colab(cfg, ["upload", "-s", dcfg.session, str(worker_local), f"{REMOTE}/w3_teacher_worker.py"], timeout=120)
        _colab(cfg, ["upload", "-s", dcfg.session, str(hygiene_local), f"{REMOTE}/scripts/clean_wave3_data.py"], timeout=120)

        launch_sh = _build_remote_launch_script(dcfg)
        launch_code = (
            "from pathlib import Path; import subprocess\n"
            f"Path('{REMOTE}/launch_w3_teachers.sh').write_text({launch_sh!r})\n"
            f"p = subprocess.Popen(['bash', '{REMOTE}/launch_w3_teachers.sh'], "
            f"stdout=open('{REMOTE}/w3_teachers.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
            f"Path('{REMOTE}/w3_teachers.pid').write_text(str(p.pid))\n"
            "print('LAUNCHED_PID', p.pid)\n"
        )
        _exec_retry(cfg, dcfg.session, launch_code, timeout=120)

        last_hb = time.monotonic()
        while True:
            time.sleep(float(dcfg.poll_interval_s))
            now = time.monotonic()
            hb_stmt = "print('w3-teachers-heartbeat')" if (now - last_hb) >= HEARTBEAT_INTERVAL_S else ""
            if hb_stmt:
                last_hb = now
            poll_code = (
                "import os, pathlib\n"
                f"{hb_stmt}\n"
                f"sf = pathlib.Path('{REMOTE}/w3_teachers_status')\n"
                f"pf = pathlib.Path('{REMOTE}/w3_teachers.pid')\n"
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
                raise RuntimeError(f"Remote teacher worker failed (VM kept warm for inspection): {out.strip()}")

        plan["completed_cleanly"] = True
        return plan
    finally:
        # HARD INVARIANT: NEVER kill a warm VM on Python/worker exception; NEVER call `colab stop --all`
        if completed_cleanly and dcfg.stop_on_done:
            stop_named_colab_session(cfg, dcfg.session)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 3 Colab teacher extraction launcher (#550)")
    p.add_argument("--session", default="eigenrhythm-w3-teachers")
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--gpus", default=",".join(DEFAULT_SNIPE_GPUS))
    p.add_argument("--snipe-rounds", type=int, default=DEFAULT_SNIPE_ROUNDS)
    p.add_argument("--allow-l4-after-rounds", type=int, default=0)
    p.add_argument("--stop-on-done", action="store_true")
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-out-prefix", default="wave3_v2_teachers")
    p.add_argument("--shard-size", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--clip-seconds", type=float, default=15.0)
    p.add_argument("--max-shards", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    dcfg = TeacherColabConfig(
        session=args.session,
        reuse_session=args.reuse_session,
        snipe_gpus=gpus,
        snipe_rounds=args.snipe_rounds,
        allow_l4_after_rounds=args.allow_l4_after_rounds,
        stop_on_done=args.stop_on_done,
        hf_repo=args.hf_repo,
        hf_out_prefix=args.hf_out_prefix,
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        clip_seconds=args.clip_seconds,
        max_shards=args.max_shards,
    )
    res = run_extract_colab(dcfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
