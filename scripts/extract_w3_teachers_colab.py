#!/usr/bin/env python3
"""Colab GPU Orchestrator for Wave 3 One-Time Teacher Extraction (`#550`).

HARD SAFETY INVARIANTS (aligned with `scripts/run_wave2b_colab.py` & `AGENTS.md`):
  1. **Multi-round snipe priority**: `("G4", "A100:HM", "A100", "H100", "H100:HM")` ONLY in round 1+.
     - `L4` is STRICTLY FORBIDDEN in round 1 (and disabled in all rounds by default unless
       explicitly opted in via `--allow-l4-after-rounds >= 2`).
     - `T4` is ALWAYS FORBIDDEN.
  2. **Shared Colab hygiene**: NEVER calls `colab stop --all`, NEVER touches `[?]` sessions.
  3. **Foreground BUSY-kernel keepalive**: runs the worker directly in the foreground of
     `colab exec -s <session> --timeout 0` (NEVER detached `nohup` / `start_new_session=True` on
     an IDLE Jupyter kernel that Colab reaps after ~25-30m), streaming progress and <=60s
     flushed heartbeats live.
  4. **Warm-VM preservation on exception**: `finally:` NEVER stops the Colab VM on a Python,
     worker, or network exception (`stop_on_done=False` default; only stops named `-s <session>`
     when `completed_cleanly and stop_on_done`).
  5. **Payload & secret hygiene**: packs full `src/eigenrhythm` + `scripts/` tarball, extracts
     cleanly into `/content`, bootstraps pip deps, and transfers HF token strictly via a `0600`
     file (`export HF_TOKEN="$(cat /content/.hf_token)"`, never printed or passed on CLI args).
  6. **0-CU pre-flight mode (`--dry-run`)**: validates snipe plan with ZERO Colab CLI calls.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shlex
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eigenrhythm.audio.colab_bulk import (
    ENV,
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.config import Config, load_config
from scripts.w3_teacher_worker import (
    resolve_assigned_shards,
    resolve_manifest_filename,
    resolve_teacher_out_prefix,
)

log = logging.getLogger("extract_w3_teachers_colab")

DEFAULT_SNIPE_GPUS: tuple[str, ...] = ("G4", "A100:HM", "A100", "H100", "H100:HM")
SUPPORTED_TPUS: tuple[str, ...] = ("V6E1", "V5E1")
FORBIDDEN_ALWAYS_GPUS: tuple[str, ...] = ("T4",)
TPU_ASSIGN_REQUEST_TIMEOUT_S = 300
TPU_ASSIGN_SUBPROCESS_TIMEOUT_S = 360
DEFAULT_SNIPE_ROUNDS = 6
DEFAULT_BACKOFF_SCHEDULE_S: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0, 90.0, 120.0)
HEARTBEAT_INTERVAL_S = 30.0
MAX_HEARTBEAT_INTERVAL_S = 60.0
_REPO_ROOT = Path(__file__).resolve().parent.parent

TEACHER_PIP_DEPS: tuple[str, ...] = (
    "soundfile",
    "scipy",
    "huggingface_hub>=0.34,<1",
    "transformers>=4.45,<5",
    "open_clip_torch>=4.2.1",
    "einops",
    "julius",
    "dora-search",
    "openunmix",
    "muq",
    "omar-rq @ git+https://github.com/MTG/omar-rq",
)
TEACHER_NO_DEPS_PKGS: tuple[str, ...] = ("demucs",)


@dataclass(frozen=True)
class AcceleratorSpec:
    raw: str
    gpu: str
    high_mem: bool = False
    accelerator_type: str = "gpu"  # "gpu" | "tpu"

    @property
    def is_tpu(self) -> bool:
        return self.accelerator_type == "tpu"

    @classmethod
    def parse(cls, token: str) -> AcceleratorSpec:
        s = token.strip().upper()
        if not s:
            raise ValueError("Empty GPU token")
        if s.startswith("TPU:"):
            tpu = s.split(":", 1)[1].strip()
            if tpu not in SUPPORTED_TPUS:
                raise ValueError(f"Unsupported TPU {tpu!r}; expected one of {SUPPORTED_TPUS}")
            return cls(raw=tpu, gpu=tpu, high_mem=False, accelerator_type="tpu")
        if s in SUPPORTED_TPUS:
            return cls(raw=s, gpu=s, high_mem=False, accelerator_type="tpu")
        if ":" in s:
            gpu, flag = s.split(":", 1)
            return cls(raw=s, gpu=gpu, high_mem=(flag == "HM"), accelerator_type="gpu")
        return cls(raw=s, gpu=s, high_mem=False, accelerator_type="gpu")

    def colab_new_args(self, session: str) -> list[str]:
        if self.is_tpu:
            return ["new", "-s", session, "--tpu", self.gpu]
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
    allow_l4_after_rounds: int = 0
    stop_on_done: bool = False  # NEVER kill warm VM unless explicitly requested & completed cleanly
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_out_prefix: str | None = None
    shard_size: int = 2000
    batch_size: int = 0  # 0 = auto VRAM-scaled (48 on 80-96GB G4/A100-80/H100, 32 on 40GB A100)
    clip_seconds: float = 15.0
    max_shards: int | None = None
    shard_start: int | None = None
    shard_end: int | None = None
    worker_idx: int = 0
    num_workers: int = 1
    skip_bootstrap: bool = False
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S
    manifest_jsonl: str | None = None
    pack_name: str = "wave4_expansion"
    hf_audio_prefix: str = "wave4_expansion/audio_shards"
    blocklist_paths: tuple[str, ...] = ()
    mert_target_db: float = -18.0
    mulan_target_db: float = -16.0
    one_batch_gate: bool = False

    def __post_init__(self) -> None:
        self.hf_out_prefix = resolve_teacher_out_prefix(
            self.hf_out_prefix,
            single_manifest_jsonl=self.manifest_jsonl,
        )


def validate_snipe_plan(
    snipe_gpus: tuple[str, ...],
    *,
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS,
    allow_l4_after_rounds: int = 0,
) -> list[list[AcceleratorSpec]]:
    """Validate GPU snipe constraints and expand per-round accelerator schedule."""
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


def build_w3_payload_tarball(
    dst_tar_gz: str | Path,
    *,
    script_names: tuple[str, ...],
    repo_root: Path = _REPO_ROOT,
) -> Path:
    """Pack full `src/eigenrhythm` + required `scripts/*.py` cleanly into a `.tar.gz` archive."""
    dst = Path(dst_tar_gz)
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_pkg = repo_root / "src" / "eigenrhythm"
    if not src_pkg.is_dir():
        raise FileNotFoundError(f"Missing package directory: {src_pkg}")

    def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(ti.name).parts
        if "__pycache__" in parts or ti.name.endswith(".pyc") or ti.name.endswith(".pyo"):
            return None
        return ti

    tmp = dst.with_name(f".tmp_{os.getpid()}_{dst.name}")
    with tarfile.open(tmp, "w:gz") as tf:
        tf.add(src_pkg, arcname="src/eigenrhythm", filter=_tar_filter)
        for sname in script_names:
            sp = repo_root / "scripts" / sname
            if not sp.is_file():
                raise FileNotFoundError(f"Missing script for remote payload: {sp}")
            tf.add(sp, arcname=f"scripts/{sname}", filter=_tar_filter)
    os.replace(tmp, dst)
    return dst


def resolve_hf_token_file(cfg: Config, stage_dir: Path) -> Path | None:
    """Resolve HF token file path without ever printing or passing the secret on CLI args."""
    cfg_tok = cfg.get("hf.token_file") or cfg.get("huggingface.token_file")
    if cfg_tok:
        p = Path(str(cfg_tok)).expanduser()
        if p.is_file():
            return p
    if os.environ.get("HF_TOKEN"):
        tmp = stage_dir / ".hf_token_upload"
        tmp.write_text(os.environ["HF_TOKEN"].strip(), encoding="utf-8")
        os.chmod(tmp, 0o600)
        return tmp
    default_hf = Path.home() / ".cache" / "huggingface" / "token"
    if default_hf.is_file():
        return default_hf
    return None


def _colab_fn_accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    p = sig.parameters.get(kwarg)
    if p is not None and p.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())


def snipe_colab_gpu(
    cfg: Config,
    *,
    session: str,
    snipe_gpus: tuple[str, ...],
    snipe_rounds: int,
    allow_l4_after_rounds: int = 0,
    colab_fn: Callable[..., str] = _colab,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> AcceleratorSpec:
    """Multi-round GPU/TPU snipe using variadic `_colab(cfg, *args, check=True, timeout=...)`.

    For TPU specs (`V6E1`/`V5E1`), passes `COLAB_CLI_REQUEST_TIMEOUT=300` via `extra_env` and a
    `>=360s` subprocess timeout because `colab_cli`'s default `AuthorizedSession` read timeout (120s)
    is shorter than normal Cloud TPU VM cold provisioning.
    """
    schedule = validate_snipe_plan(
        snipe_gpus,
        snipe_rounds=snipe_rounds,
        allow_l4_after_rounds=allow_l4_after_rounds,
    )
    accepts_extra_env = _colab_fn_accepts_kwarg(colab_fn, "extra_env")
    for r_idx, round_specs in enumerate(schedule, start=1):
        for spec in round_specs:
            log.info("[snipe round %d/%d] trying %s on session %s ...", r_idx, len(schedule), spec.raw, session)
            call_kw: dict[str, Any] = {
                "check": True,
                "timeout": TPU_ASSIGN_SUBPROCESS_TIMEOUT_S if spec.is_tpu else 300,
            }
            if spec.is_tpu and accepts_extra_env:
                call_kw["extra_env"] = {"COLAB_CLI_REQUEST_TIMEOUT": str(TPU_ASSIGN_REQUEST_TIMEOUT_S)}
            try:
                colab_fn(cfg, *spec.colab_new_args(session), **call_kw)
                log.info("Sniped %s cleanly on session %s!", spec.raw, session)
                return spec
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                log.warning("Snipe miss %s: %s", spec.raw, str(exc)[-240:])
        if r_idx < len(schedule):
            delay = DEFAULT_BACKOFF_SCHEDULE_S[min(r_idx - 1, len(DEFAULT_BACKOFF_SCHEDULE_S) - 1)]
            log.info("Round %d exhausted; sleeping %.1fs before next snipe round...", r_idx, delay)
            sleep_fn(delay)
    raise RuntimeError(f"Failed to allocate GPU after {len(schedule)} rounds for session {session!r}")


def _build_remote_launch_script(dcfg: TeacherColabConfig) -> str:
    resolved_out_prefix = resolve_teacher_out_prefix(
        dcfg.hf_out_prefix,
        single_manifest_jsonl=dcfg.manifest_jsonl,
    )
    extra_flags: list[str] = []
    if dcfg.max_shards is not None:
        extra_flags.append(f"--max-shards {int(dcfg.max_shards)}")
    if dcfg.shard_start is not None:
        extra_flags.append(f"--shard-start {int(dcfg.shard_start)}")
    if dcfg.shard_end is not None:
        extra_flags.append(f"--shard-end {int(dcfg.shard_end)}")
    if int(dcfg.num_workers) > 1 or int(dcfg.worker_idx) != 0:
        extra_flags.append(f"--worker-idx {int(dcfg.worker_idx)}")
        extra_flags.append(f"--num-workers {int(dcfg.num_workers)}")
    if dcfg.manifest_jsonl:
        extra_flags.append(f"--manifest-jsonl {shlex.quote(str(dcfg.manifest_jsonl))}")
        extra_flags.append(f"--pack-name {shlex.quote(str(dcfg.pack_name))}")
        extra_flags.append(f"--hf-audio-prefix {shlex.quote(str(dcfg.hf_audio_prefix))}")
    for bp in dcfg.blocklist_paths:
        extra_flags.append(f"--blocklist {shlex.quote(str(bp))}")
    extra_flags.append(f"--mert-target-db {float(dcfg.mert_target_db)}")
    extra_flags.append(f"--mulan-target-db {float(dcfg.mulan_target_db)}")
    if dcfg.one_batch_gate:
        extra_flags.append("--one-batch-gate")
    extra_block = " ".join(extra_flags)
    deps = " ".join(shlex.quote(p) for p in TEACHER_PIP_DEPS)
    no_deps = " ".join(shlex.quote(p) for p in TEACHER_NO_DEPS_PKGS)
    boot_block = (
        ""
        if dcfg.skip_bootstrap
        else (
            f"pip install -q --no-input {deps}\n"
            f"pip install -q --no-input --no-deps {no_deps}\n"
        )
    )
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
if [[ -f "{REMOTE}/.hf_token" ]]; then
  chmod 600 "{REMOTE}/.hf_token"
  export HF_TOKEN="$(cat "{REMOTE}/.hf_token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
export USE_HUB_KERNELS=0
export PYTHONPATH="{REMOTE}/src:{REMOTE}:${{PYTHONPATH:-}}"
cd "{REMOTE}"
{boot_block}python3 "{REMOTE}/scripts/w3_teacher_worker.py" \\
  --hf-repo "{dcfg.hf_repo}" \\
  --hf-out-prefix "{resolved_out_prefix}" \\
  --shard-size {int(dcfg.shard_size)} \\
  --batch-size {int(dcfg.batch_size)} \\
  --clip-seconds {float(dcfg.clip_seconds)} \\
  --work-dir "{REMOTE}/w3_teachers_work" \\
  {extra_block}
echo "OK" > "$STATUS_FILE"
"""


def upload_teacher_payload(
    cfg: Config,
    dcfg: TeacherColabConfig,
    stage_dir: Path,
    *,
    colab_fn: Callable[..., str] = _colab,
    exec_fn: Callable[..., str] = _exec_retry,
    repo_root: Path = _REPO_ROOT,
) -> Path:
    """Pack and upload `src/eigenrhythm` + `scripts/`, launcher script, and `.hf_token` cleanly."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    tar_local = build_w3_payload_tarball(
        stage_dir / "w3_teachers_payload.tar.gz",
        script_names=("w3_teacher_worker.py", "clean_wave3_data.py"),
        repo_root=repo_root,
    )
    launcher_local = stage_dir / "launch_w3_teachers.sh"
    launcher_local.write_text(_build_remote_launch_script(dcfg), encoding="utf-8")

    colab_fn(cfg, "upload", "-s", dcfg.session, str(tar_local), f"{REMOTE}/w3_teachers_payload.tar.gz", timeout=300)
    colab_fn(cfg, "upload", "-s", dcfg.session, str(launcher_local), f"{REMOTE}/launch_w3_teachers.sh", timeout=120)

    tok_src = resolve_hf_token_file(cfg, stage_dir)
    if tok_src is not None:
        colab_fn(cfg, "upload", "-s", dcfg.session, str(tok_src), f"{REMOTE}/.hf_token", timeout=120)

    unpack_code = (
        "import os, pathlib, sys, tarfile\n"
        f"pathlib.Path('{REMOTE}/scripts').mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open('{REMOTE}/w3_teachers_payload.tar.gz', 'r:gz') as tf:\n"
        f"    tf.extractall('{REMOTE}')\n"
        f"if os.path.isfile('{REMOTE}/.hf_token'):\n"
        f"    os.chmod('{REMOTE}/.hf_token', 0o600)\n"
        f"sys.path.insert(0, '{REMOTE}/src')\n"
        f"sys.path.insert(0, '{REMOTE}')\n"
        "import eigenrhythm.encoder_v2.model as _m\n"
        "import scripts.w3_teacher_worker as _w\n"
        "print('PAYLOAD_OK', bool(_m), bool(_w))\n"
    )
    exec_fn(cfg, dcfg.session, unpack_code, timeout=180)
    return tar_local


def _build_foreground_exec_code(
    heartbeat_s: float = HEARTBEAT_INTERVAL_S,
    *,
    launcher_script: str = f"{REMOTE}/launch_w3_teachers.sh",
    status_file: str = f"{REMOTE}/w3_teachers_status",
    pid_file: str = f"{REMOTE}/w3_teachers.pid",
    log_file: str = f"{REMOTE}/w3_teachers.log",
) -> str:
    """Build foreground Jupyter-kernel runner code (NEVER detached nohup; streams logs + <=60s heartbeats)."""
    hb = max(5.0, min(float(heartbeat_s), float(MAX_HEARTBEAT_INTERVAL_S)))
    return (
        "import os, pathlib, queue, subprocess, threading, time\n"
        f"sf = pathlib.Path({status_file!r})\n"
        f"pf = pathlib.Path({pid_file!r})\n"
        f"lf = pathlib.Path({log_file!r})\n"
        "sf.unlink(missing_ok=True)\n"
        f"proc = subprocess.Popen(['bash', {launcher_script!r}], "
        "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "pf.write_text(str(proc.pid))\n"
        "print(f'FG_STARTED pid={proc.pid}', flush=True)\n"
        "q = queue.Queue()\n"
        "def _reader():\n"
        "    with lf.open('w', encoding='utf-8', buffering=1) as logf:\n"
        "        assert proc.stdout is not None\n"
        "        for ln in proc.stdout:\n"
        "            logf.write(ln)\n"
        "            q.put(ln.rstrip('\\r\\n'))\n"
        "    q.put(None)\n"
        "t = threading.Thread(target=_reader, daemon=True)\n"
        "t.start()\n"
        "t0 = time.monotonic()\n"
        "last_emit = t0\n"
        "eof = False\n"
        "while not eof:\n"
        f"    wait_s = max(0.5, {hb:.1f} - (time.monotonic() - last_emit))\n"
        "    try:\n"
        "        item = q.get(timeout=wait_s)\n"
        "        if item is None:\n"
        "            eof = True\n"
        "        elif item.strip():\n"
        "            print('LOG::' + item[:400], flush=True)\n"
        "            last_emit = time.monotonic()\n"
        "    except queue.Empty:\n"
        "        el = int(time.monotonic() - t0)\n"
        "        print(f'HEARTBEAT::alive pid={proc.pid} elapsed={el}s', flush=True)\n"
        "        last_emit = time.monotonic()\n"
        "rc = proc.wait()\n"
        "t.join(timeout=5.0)\n"
        "pf.unlink(missing_ok=True)\n"
        "if sf.exists():\n"
        "    print('STATUS::' + sf.read_text().strip(), flush=True)\n"
        "elif rc == 0:\n"
        "    print('STATUS::OK', flush=True)\n"
        "else:\n"
        "    print(f'STATUS::FAILED: rc={rc}', flush=True)\n"
    )


def _colab_exec_foreground_stream(
    cfg: Config,
    session: str,
    code: str,
    *,
    log_prefix: str | None = None,
) -> str:
    """Run foreground `colab exec -s <session> --timeout 0` and stream output live line-by-line."""
    cmd = [cfg.get("colab.bin", "colab"), "exec", "-s", session, "--timeout", "0"]
    log.info("$ %s", " ".join(shlex.quote(a) for a in cmd))
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=ENV,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(code)
    proc.stdin.close()
    lines: list[str] = []
    prefix = log_prefix or session
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        lines.append(line)
        if line.startswith("LOG::"):
            log.info("[%s] %s", prefix, line[5:])
        elif line.strip():
            log.info("[%s] %s", prefix, line)
    rc = proc.wait()
    out = "\n".join(lines)
    if rc != 0:
        raise RuntimeError(f"colab exec -s {session} --timeout 0 failed ({rc}): {out[-2000:]}")
    return out


def run_extract_colab(
    dcfg: TeacherColabConfig,
    *,
    cfg: Config | None = None,
    dry_run: bool = False,
    colab_fn: Callable[..., str] = _colab,
    exec_fn: Callable[..., str] = _exec_retry,
    foreground_exec_fn: Callable[..., str] | None = None,
    balance_fn: Callable[[Config], tuple[float | None, int | None]] = colab_balance,
    stop_fn: Callable[[Config, str], tuple[str, float | None, int | None]] = stop_named_colab_session,
    sleep_fn: Callable[[float], None] = time.sleep,
    repo_root: Path = _REPO_ROOT,
) -> dict:
    """Validate plan (0 CU in dry_run) or run foreground `--timeout 0` teacher extraction on Colab."""
    dcfg.hf_out_prefix = resolve_teacher_out_prefix(
        dcfg.hf_out_prefix,
        single_manifest_jsonl=dcfg.manifest_jsonl,
    )
    if not (0.0 < float(dcfg.heartbeat_interval_s) <= float(MAX_HEARTBEAT_INTERVAL_S)):
        raise ValueError(
            f"heartbeat_interval_s must be in (0, {MAX_HEARTBEAT_INTERVAL_S}], got {dcfg.heartbeat_interval_s}"
        )
    schedule = validate_snipe_plan(
        dcfg.snipe_gpus,
        snipe_rounds=dcfg.snipe_rounds,
        allow_l4_after_rounds=dcfg.allow_l4_after_rounds,
    )
    # Fail-closed validation of parallel shard partitioning even in 0-CU dry-run
    _ = resolve_assigned_shards(
        max(1, int(dcfg.num_workers)),
        shard_start=dcfg.shard_start,
        shard_end=dcfg.shard_end,
        worker_idx=dcfg.worker_idx,
        num_workers=dcfg.num_workers,
    )
    manifest_file = resolve_manifest_filename(
        shard_start=dcfg.shard_start,
        shard_end=dcfg.shard_end,
        worker_idx=dcfg.worker_idx,
        num_workers=dcfg.num_workers,
    )
    plan = {
        "dry_run": bool(dry_run),
        "session": dcfg.session,
        "reuse_session": bool(dcfg.reuse_session),
        "snipe_schedule": [[s.raw for s in rnd] for rnd in schedule],
        "round1_has_l4": any(s.gpu == "L4" for s in schedule[0]),
        "execution_mode": "foreground_timeout_0",
        "heartbeat_interval_s": float(dcfg.heartbeat_interval_s),
        "stop_on_done": bool(dcfg.stop_on_done),
        "stop_on_exception": False,  # HARD INVARIANT: never kill warm VM on Python exception
        "parallel_partition": {
            "worker_idx": int(dcfg.worker_idx),
            "num_workers": int(dcfg.num_workers),
            "shard_start": dcfg.shard_start,
            "shard_end": dcfg.shard_end,
            "manifest_file": manifest_file,
        },
        "config": asdict(dcfg),
    }
    if dry_run:
        return plan

    resolved_cfg = cfg if cfg is not None else load_config()
    pre_bal = balance_fn(resolved_cfg)
    log.info("Pre-launch Colab balance: %s", pre_bal)

    if not dcfg.reuse_session:
        spec = snipe_colab_gpu(
            resolved_cfg,
            session=dcfg.session,
            snipe_gpus=dcfg.snipe_gpus,
            snipe_rounds=dcfg.snipe_rounds,
            allow_l4_after_rounds=dcfg.allow_l4_after_rounds,
            colab_fn=colab_fn,
            sleep_fn=sleep_fn,
        )
        plan["sniped_gpu"] = spec.raw

    completed_cleanly = False
    try:
        with tempfile.TemporaryDirectory(prefix="w3_teacher_stage_") as td:
            upload_teacher_payload(
                resolved_cfg,
                dcfg,
                Path(td),
                colab_fn=colab_fn,
                exec_fn=exec_fn,
                repo_root=repo_root,
            )

        fg_code = _build_foreground_exec_code(heartbeat_s=dcfg.heartbeat_interval_s)
        while True:
            if foreground_exec_fn is not None:
                out = foreground_exec_fn(resolved_cfg, dcfg.session, fg_code)
            elif exec_fn is not _exec_retry:
                out = exec_fn(resolved_cfg, dcfg.session, fg_code, timeout=0)
            else:
                out = _colab_exec_foreground_stream(
                    resolved_cfg,
                    dcfg.session,
                    fg_code,
                    log_prefix=dcfg.session,
                )
            if "STATUS::OK" in out:
                completed_cleanly = True
                break
            if "STATUS::FAILED" in out or "DEAD_NO_STATUS::" in out:
                raise RuntimeError(f"Remote teacher worker failed (VM kept warm for inspection): {out.strip()[-800:]}")
            if "ALIVE::" in out:
                sleep_fn(1.0)
                continue
            raise RuntimeError(
                f"Foreground colab exec ended without STATUS::OK (VM kept warm for inspection): {out.strip()[-800:]}"
            )

        plan["completed_cleanly"] = True
        return plan
    finally:
        # HARD INVARIANT: NEVER kill a warm VM on Python/worker exception; NEVER call `colab stop --all`
        if completed_cleanly and dcfg.stop_on_done:
            stop_fn(resolved_cfg, dcfg.session)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 3 Colab teacher extraction launcher (#550)")
    p.add_argument("--session", default="eigenrhythm-w3-teachers")
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--gpus", default=",".join(DEFAULT_SNIPE_GPUS))
    p.add_argument("--snipe-rounds", type=int, default=DEFAULT_SNIPE_ROUNDS)
    p.add_argument("--allow-l4-after-rounds", type=int, default=0)
    p.add_argument("--stop-on-done", action="store_true")
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument(
        "--hf-out-prefix",
        default=None,
        help="HF output prefix (defaults to 'wave4_v2_teachers' with --manifest-jsonl, else 'wave3_v2_teachers')",
    )
    p.add_argument("--shard-size", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--clip-seconds", type=float, default=15.0)
    p.add_argument("--max-shards", type=int, default=None)
    p.add_argument("--shard-start", type=int, default=None)
    p.add_argument("--shard-end", type=int, default=None)
    p.add_argument("--worker-idx", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--heartbeat-s", type=float, default=HEARTBEAT_INTERVAL_S)
    p.add_argument("--manifest-jsonl", default=None)
    p.add_argument("--pack-name", default="wave4_expansion")
    p.add_argument("--hf-audio-prefix", default="wave4_expansion/audio_shards")
    p.add_argument("--blocklist", action="append", default=[])
    p.add_argument("--mert-target-db", type=float, default=-18.0)
    p.add_argument("--mulan-target-db", type=float, default=-16.0)
    p.add_argument("--one-batch-gate", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    args.hf_out_prefix = resolve_teacher_out_prefix(
        args.hf_out_prefix,
        single_manifest_jsonl=args.manifest_jsonl,
    )
    return args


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
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        worker_idx=args.worker_idx,
        num_workers=args.num_workers,
        skip_bootstrap=args.skip_bootstrap,
        heartbeat_interval_s=args.heartbeat_s,
        manifest_jsonl=args.manifest_jsonl,
        pack_name=args.pack_name,
        hf_audio_prefix=args.hf_audio_prefix,
        blocklist_paths=tuple(args.blocklist),
        mert_target_db=args.mert_target_db,
        mulan_target_db=args.mulan_target_db,
        one_batch_gate=bool(args.one_batch_gate),
    )
    res = run_extract_colab(dcfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
