#!/usr/bin/env python3
"""Phase 8 Wave 2B Colab GPU Probe Driver (#573).

Launches `scripts/wave2b_remote_worker.py` on a sniped Colab GPU VM with strict
anti-waste discipline learned from `#530`:
  1. Multi-round sniping across `G4 -> A100:HM -> A100 -> H100` (default 6 rounds
     with stepped backoff; `A100:HM` uses `--gpu A100 --high-mem`) and NEVER falling
     back to `L4` in round 1 (default `--allow-l4-after-rounds 0` = refuse `L4`
     entirely unless explicitly enabled; `T4` is permanently forbidden).
  2. Full `src/eigenrhythm` + `scripts/wave2b_remote_worker.py` tarball upload with
     immediate remote import check, pip dependency bootstrap, secure HF token sync,
     and HF cache pull from `hisamiii/eigenrhythm-cache` (`phase7_v12/*`).
  3. PID-monitored shell launcher writing `/content/worker.pid` and guaranteed
     `/content/status` (`OK` or `FAILED: ...`) via shell trap + Python top-level
     handler; polling checks `os.path.exists('/content/status')` and `kill -0 pid`
     so a dead worker aborts immediately instead of heartbeating a dead VM.
  4. 2.5-minute (`150s`) kernel heartbeat + transient-error resilience across
     downloads, JSON reads, HF pushes, execs, and heartbeats.
  5. NEVER stop a warm VM on Python script exception in `finally:`: teardown via
     `stop_named_colab_session(cfg, session)` ONLY runs on clean completion AND
     explicit `--stop-on-done` (and NEVER calls `--all` or touches `[?]` sessions).
  6. Incremental HF cache push to `hisamiii/eigenrhythm-cache/wave2b_probes/` after
     EVERY completed probe so zero work is lost on crash or preemption.
  7. `--dry-run`: validates snipe plan and runs synthetic 2-step CPU smoke of every
     Wave 2B architecture module + `eval_harness.py` hard gate locally in `<15s`
     with ZERO Colab calls and ZERO HF uploads.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "src").exists() and str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.audio.colab_bulk import (  # noqa: E402
    REMOTE,
    _colab,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.config import Config, load_config  # noqa: E402
from wave2b_remote_worker import (  # noqa: E402
    HF_CACHE_REPO,
    HF_WAVE2B_PREFIX,
    PROBE_ORDER,
    WorkerConfig,
    default_hf_push_file,
    run_wave2b_suite,
)

log = logging.getLogger(__name__)

DEFAULT_SNIPE_GPUS: tuple[str, ...] = ("G4", "A100:HM", "A100", "H100")
ALLOWED_PRIMARY_GPUS: tuple[str, ...] = ("G4", "A100:HM", "A100", "H100")
FORBIDDEN_ALWAYS_GPUS: tuple[str, ...] = ("T4",)
L4_GPU = "L4"

DEFAULT_SNIPE_ROUNDS = 6
DEFAULT_BACKOFF_SCHEDULE_S: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0, 90.0, 120.0)
HEARTBEAT_INTERVAL_S = 150.0  # 2.5 minutes exact kernel heartbeat
DEFAULT_SESSION = "eigenrhythm-wave2b"
DEFAULT_HM_FLAG = "--high-mem"
REMOTE_DATA_CACHE = f"{REMOTE}/data_cache"


@dataclass(frozen=True)
class AcceleratorSpec:
    label: str
    gpu_name: str
    high_mem: bool = False

    def colab_new_args(self, session: str, *, hm_flag: str = DEFAULT_HM_FLAG) -> tuple[str, ...]:
        args = ["new", "-s", session, "--gpu", self.gpu_name]
        if self.high_mem:
            args.append(hm_flag)
        return tuple(args)


def parse_accel_spec(raw: str) -> AcceleratorSpec:
    """Parse specs like `G4`, `A100:HM`, `A100`, `H100`, or `L4`."""
    token = str(raw).strip().upper()
    if not token:
        raise ValueError("Empty accelerator spec")
    high_mem = False
    if ":" in token:
        base, suffix = token.split(":", 1)
        if suffix not in ("HM", "HIGHMEM", "HIGH-MEM"):
            raise ValueError(f"Unknown accelerator suffix in {raw!r}; expected ':HM'")
        high_mem = True
    else:
        base = token
    if base in FORBIDDEN_ALWAYS_GPUS:
        raise ValueError(f"Accelerator {raw!r} is permanently forbidden (T4 not allowed)")
    label = f"{base}:HM" if high_mem else base
    return AcceleratorSpec(label=label, gpu_name=base, high_mem=high_mem)


@dataclass
class Wave2BDriverConfig:
    session: str = DEFAULT_SESSION
    gpus: tuple[str, ...] = DEFAULT_SNIPE_GPUS
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS
    allow_l4_after_rounds: int = 0  # 0 = strictly refuse L4 in all rounds!
    backoff_base_s: float = 15.0
    backoff_max_s: float = 120.0
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S
    poll_interval_s: float = 20.0
    max_hours: float = 6.0
    probes: tuple[str, ...] = PROBE_ORDER
    steps: int = 2000
    batch_size: int = 24
    seed: int = 7
    run_id: str = "wave2b_run"
    out_dir: Path = Path("data/wave2b_probes")
    remote_data_dir: str = REMOTE_DATA_CACHE
    hf_repo: str = HF_CACHE_REPO
    hf_prefix: str = HF_WAVE2B_PREFIX
    hf_phase7_prefix: str = "phase7_v12"
    hf_token_file: Path | None = None
    push_hf: bool = True
    stop_on_done: bool = False  # NEVER stop warm VM unless explicitly requested AND clean!
    reuse_session: bool = False
    strict_mamba_kernel: bool = False
    skip_bootstrap: bool = False
    hm_flag: str = DEFAULT_HM_FLAG

    def validate(self) -> None:
        sess = (self.session or "").strip()
        if not sess or sess.startswith("-") or sess == "--all":
            raise ValueError(f"Invalid Colab session name: {self.session!r}")
        if int(self.snipe_rounds) < 1:
            raise ValueError(f"snipe_rounds must be >= 1, got {self.snipe_rounds}")
        if int(self.allow_l4_after_rounds) < 0:
            raise ValueError(f"allow_l4_after_rounds must be >= 0, got {self.allow_l4_after_rounds}")
        if not self.gpus:
            raise ValueError("gpus must be non-empty")
        for g in self.gpus:
            spec = parse_accel_spec(g)
            if spec.gpu_name == L4_GPU:
                raise ValueError(
                    "L4 cannot be listed in primary --gpus; use --allow-l4-after-rounds >= 1 "
                    "(L4 is strictly forbidden in round 1 and refused by default)"
                )
            if spec.label not in ALLOWED_PRIMARY_GPUS:
                raise ValueError(
                    f"Unsupported primary GPU {g!r}; allowed={ALLOWED_PRIMARY_GPUS}"
                )
        if float(self.heartbeat_interval_s) <= 0.0:
            raise ValueError("heartbeat_interval_s must be > 0")
        for p in self.probes:
            if p not in PROBE_ORDER:
                raise ValueError(f"Unknown probe {p!r}; expected subset of {PROBE_ORDER}")


def build_snipe_plan(dcfg: Wave2BDriverConfig) -> dict[str, Any]:
    """Construct the multi-round GPU snipe schedule without touching Colab.

    Invariants:
      - Round 1 NEVER contains `L4` (or `T4`).
      - When `allow_l4_after_rounds == 0` (default), NO round ever contains `L4`.
      - When `allow_l4_after_rounds == N >= 1`, `L4` appears ONLY in rounds `> N`.
    """
    dcfg.validate()
    primary = [parse_accel_spec(g).label for g in dcfg.gpus]
    rounds_plan: list[dict[str, Any]] = []
    for r in range(1, int(dcfg.snipe_rounds) + 1):
        round_gpus = list(primary)
        if int(dcfg.allow_l4_after_rounds) > 0 and r > int(dcfg.allow_l4_after_rounds):
            round_gpus.append(L4_GPU)
        assert not (r == 1 and L4_GPU in round_gpus), "L4 must NEVER appear in round 1"
        if r <= len(DEFAULT_BACKOFF_SCHEDULE_S) and float(dcfg.backoff_base_s) == 15.0:
            wait_s = DEFAULT_BACKOFF_SCHEDULE_S[r - 1]
        else:
            wait_s = min(float(dcfg.backoff_max_s), float(dcfg.backoff_base_s) * float(r))
        rounds_plan.append({
            "round": r,
            "gpus": round_gpus,
            "backoff_after_round_s": wait_s if r < int(dcfg.snipe_rounds) else 0.0,
        })

    return {
        "session": dcfg.session,
        "primary_gpus": primary,
        "hm_flag": dcfg.hm_flag,
        "snipe_rounds": int(dcfg.snipe_rounds),
        "allow_l4_after_rounds": int(dcfg.allow_l4_after_rounds),
        "l4_allowed_in_any_round": any(L4_GPU in rp["gpus"] for rp in rounds_plan),
        "rounds": rounds_plan,
        "heartbeat_interval_s": float(dcfg.heartbeat_interval_s),
        "stop_on_done": bool(dcfg.stop_on_done),
        "stop_on_exception": False,
        "remote_data_dir": dcfg.remote_data_dir,
        "hf_cache_target": f"{dcfg.hf_repo}/{dcfg.hf_prefix}/{dcfg.run_id}/",
        "probes": list(dcfg.probes),
        "steps": int(dcfg.steps),
    }


def snipe_colab_gpu(
    cfg: Config,
    dcfg: Wave2BDriverConfig,
    *,
    colab_fn: Callable[..., str] = _colab,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute multi-round GPU sniping across `G4 -> A100:HM -> A100 -> H100` with backoff."""
    plan = build_snipe_plan(dcfg)
    attempts: list[dict[str, Any]] = []
    last_err: Exception | None = None

    for rp in plan["rounds"]:
        r_idx = int(rp["round"])
        for g_label in rp["gpus"]:
            spec = parse_accel_spec(g_label)
            args = spec.colab_new_args(dcfg.session, hm_flag=dcfg.hm_flag)
            try:
                log.info(
                    "[wave2b-snipe] round %d/%d trying %s (session=%s)",
                    r_idx,
                    dcfg.snipe_rounds,
                    spec.label,
                    dcfg.session,
                )
                colab_fn(cfg, *args, timeout=300)
                attempts.append({"round": r_idx, "gpu": spec.label, "ok": True})
                return {"gpu": spec.label, "round": r_idx, "attempts": attempts}
            except Exception as exc:
                last_err = exc
                attempts.append({"round": r_idx, "gpu": spec.label, "ok": False, "error": str(exc)[-200:]})
                log.warning(
                    "[wave2b-snipe] round %d %s unavailable: %s",
                    r_idx,
                    spec.label,
                    str(exc)[-180:],
                )
        wait_s = float(rp["backoff_after_round_s"])
        if wait_s > 0.0:
            log.info("[wave2b-snipe] round %d exhausted; backing off %.1fs", r_idx, wait_s)
            sleep_fn(wait_s)

    raise RuntimeError(
        f"Failed to snipe GPU after {dcfg.snipe_rounds} rounds "
        f"(primary={plan['primary_gpus']}, allow_l4_after_rounds={dcfg.allow_l4_after_rounds}): {last_err}"
    )


def build_remote_payload_tarball(dst_tar_gz: Path, *, repo_root: Path = _REPO_ROOT) -> Path:
    """Pack full `src/eigenrhythm` tree + `scripts/wave2b_remote_worker.py` into a tarball.

    Ensures `eigenrhythm.bench.eval_harness` and all transitive `eigenrhythm.*` imports
    work identically on a fresh Colab VM with zero `ModuleNotFoundError`.
    """
    dst = Path(dst_tar_gz)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{dst.name}")

    src_pkg = repo_root / "src" / "eigenrhythm"
    worker_py = repo_root / "scripts" / "wave2b_remote_worker.py"
    if not src_pkg.is_dir():
        raise FileNotFoundError(f"Missing package directory: {src_pkg}")
    if not worker_py.is_file():
        raise FileNotFoundError(f"Missing remote worker script: {worker_py}")

    def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(ti.name).parts
        if "__pycache__" in parts or ti.name.endswith(".pyc") or ti.name.endswith(".pyo"):
            return None
        return ti

    with tarfile.open(tmp, "w:gz") as tf:
        tf.add(src_pkg, arcname="src/eigenrhythm", filter=_tar_filter)
        tf.add(worker_py, arcname="scripts/wave2b_remote_worker.py")
    os.replace(tmp, dst)
    return dst


def build_remote_launcher_script(dcfg: Wave2BDriverConfig) -> str:
    """Generate shell launcher with dep bootstrap, HF cache pull, PID file, and crash-safe status trap."""
    worker_args = [
        "python3",
        f"{REMOTE}/scripts/wave2b_remote_worker.py",
        "--out-dir",
        f"{REMOTE}/out",
        "--data-dir",
        dcfg.remote_data_dir,
        "--probes",
        ",".join(dcfg.probes),
        "--steps",
        str(int(dcfg.steps)),
        "--batch-size",
        str(int(dcfg.batch_size)),
        "--seed",
        str(int(dcfg.seed)),
        "--run-id",
        dcfg.run_id,
        "--status-file",
        f"{REMOTE}/status",
    ]
    if dcfg.strict_mamba_kernel:
        worker_args.append("--strict-mamba-kernel")
    worker_cmd = " ".join(shlex.quote(a) for a in worker_args)

    bootstrap_block = ""
    if not dcfg.skip_bootstrap:
        bootstrap_block = f"""
echo "[wave2b-boot] checking python deps..."
python3 - <<'PY'
import importlib.util, subprocess, sys
core = [
    ("rapidfuzz", "rapidfuzz"),
    ("soundfile", "soundfile"),
    ("huggingface_hub", "huggingface_hub"),
    ("transformers", "transformers"),
    ("open_clip", "open_clip_torch>=4.2.1"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
]
missing = [pkg for mod, pkg in core if importlib.util.find_spec(mod) is None]
if missing:
    print("[wave2b-boot] pip install core:", missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
optional = [
    ("demucs", ["demucs"]),
    ("onnxruntime", ["onnxruntime-gpu"]),
    ("audio_separator", ["audio-separator"]),
    ("qwen_asr", ["--no-deps", "qwen-asr", "qwen-omni-utils"]),
]
for mod, pkg_args in optional:
    if importlib.util.find_spec(mod) is None:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkg_args], check=False)
        if r.returncode != 0 and pkg_args == ["onnxruntime-gpu"]:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=False)
        print(f"[wave2b-boot] optional {{pkg_args}} rc={{r.returncode}}", flush=True)
PY

echo "[wave2b-boot] configuring HF auth (no token printed)..."
if [ -f {REMOTE}/.hf_token ]; then
  chmod 600 {REMOTE}/.hf_token
  mkdir -p "$HOME/.cache/huggingface"
  cp {REMOTE}/.hf_token "$HOME/.cache/huggingface/token"
  chmod 600 "$HOME/.cache/huggingface/token"
  export HF_TOKEN="$(cat {REMOTE}/.hf_token)"
fi

echo "[wave2b-boot] syncing HF cache ({dcfg.hf_repo}: {dcfg.hf_phase7_prefix}/local_pack/*, whiteners_v12.npz, wave2b_inputs/* ONLY; skipping 32.5 GB wave3_pack & checkpoints/*.pt)..."
python3 - <<'PY'
import os, tarfile
from pathlib import Path
from huggingface_hub import snapshot_download

data_root = Path({dcfg.remote_data_dir!r})
data_root.mkdir(parents=True, exist_ok=True)
repo_id = {dcfg.hf_repo!r}
token = os.environ.get("HF_TOKEN") or None
pref = {dcfg.hf_phase7_prefix!r}
patterns = [
    f"{{pref}}/local_pack/*",
    f"{{pref}}/checkpoints/whiteners_v12.npz",
    "wave2b_inputs/*",
    "wave2b_inputs/*/*",
]
try:
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(data_root),
        allow_patterns=patterns,
        token=token,
    )
    print(f"[wave2b-boot] synced {{repo_id}} patterns={{patterns}}", flush=True)
except Exception as exc:
    print(f"[wave2b-boot] WARN snapshot_download failed: {{exc}}", flush=True)

def _unpack_tars(tar_paths, dst_dir):
    dst_dir = Path(dst_dir)
    marker = dst_dir / ".unpacked"
    if marker.is_file():
        return
    tar_paths = [Path(p) for p in tar_paths if Path(p).is_file()]
    if not tar_paths:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    n_files = 0
    for tp in sorted(tar_paths):
        with tarfile.open(tp, "r:*") as tf:
            for m in tf:
                if m.isfile():
                    tf.extract(m, path=dst_dir)
                    n_files += 1
    marker.write_text(f"ok:{{n_files}}\\n", encoding="utf-8")
    print(f"[wave2b-boot] unpacked {{len(tar_paths)}} tars ({{n_files}} files) -> {{dst_dir}}", flush=True)

_unpack_tars((data_root / pref / "local_pack").glob("bench_audio_*.tar"), data_root / pref / "local_pack" / "audio")
w2 = data_root / "wave2b_inputs"
_unpack_tars([w2 / "a07_p6_audio.tar"], w2 / "a07_p6_audio")
_unpack_tars([w2 / "a07_ug1k_audio.tar"], w2 / "a07_ug1k_audio")
_unpack_tars([w2 / "a07_mtt_audio.tar"], w2 / "a07_mtt_audio")
_unpack_tars([w2 / "a31_a46_audio.tar"], w2 / "a31_a46_audio")
_unpack_tars((w2 / "a43_stereo44k").glob("a43_audio_*.tar"), w2 / "a43_stereo44k" / "audio")
PY
"""

    return f"""#!/usr/bin/env bash
set -uo pipefail
echo $$ > {REMOTE}/worker.pid
rm -f {REMOTE}/status

write_fail_status() {{
  local rc=$?
  if [ ! -f {REMOTE}/status ]; then
    if [ "$rc" -eq 0 ]; then
      printf 'OK\\n' > {REMOTE}/.status.tmp && mv {REMOTE}/.status.tmp {REMOTE}/status
    else
      printf 'FAILED: launcher_exit=%s\\n' "$rc" > {REMOTE}/.status.tmp && mv {REMOTE}/.status.tmp {REMOTE}/status
    fi
  fi
}}
trap write_fail_status EXIT

export PYTHONPATH="{REMOTE}/src:{REMOTE}/scripts:${{PYTHONPATH:-}}"
mkdir -p {REMOTE}/out {shlex.quote(dcfg.remote_data_dir)}
{bootstrap_block}
echo "[wave2b-boot] verifying package imports..."
python3 -c "import eigenrhythm.bench.eval_harness, wave2b_remote_worker; print('WAVE2B_IMPORT_OK')"

echo "[wave2b-boot] starting worker..."
{worker_cmd}
rc=$?
if [ ! -f {REMOTE}/status ]; then
  if [ "$rc" -eq 0 ]; then
    printf 'OK\\n' > {REMOTE}/.status.tmp && mv {REMOTE}/.status.tmp {REMOTE}/status
  else
    printf 'FAILED: worker_exit=%s\\n' "$rc" > {REMOTE}/.status.tmp && mv {REMOTE}/.status.tmp {REMOTE}/status
  fi
fi
exit "$rc"
"""


def _exec_with_retry(
    cfg: Config,
    sess: str,
    code: str,
    *,
    colab_fn: Callable[..., str] = _colab,
    sleep_fn: Callable[[float], None] = time.sleep,
    timeout: int = 120,
    tries: int = 4,
) -> str:
    """Retry transient Colab kernel exec errors/timeouts before failing."""
    last_err: Exception | None = None
    for attempt in range(max(1, int(tries))):
        try:
            return colab_fn(cfg, "exec", "-s", sess, input=code, timeout=timeout)
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            last_err = exc
            log.warning("[wave2b] exec attempt %d/%d failed: %s", attempt + 1, tries, str(exc)[-200:])
            if attempt + 1 < tries:
                sleep_fn(min(10.0 * (attempt + 1), 30.0))
    raise RuntimeError(f"Colab kernel exec failed after {tries} attempts: {last_err}")


def _upload_wave2b_payload(
    cfg: Config,
    dcfg: Wave2BDriverConfig,
    stage_dir: Path,
    *,
    colab_fn: Callable[..., str] = _colab,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Pack and upload full `src/eigenrhythm` + worker tarball + shell launcher; verify imports."""
    sess = dcfg.session
    stage_dir.mkdir(parents=True, exist_ok=True)
    tar_local = build_remote_payload_tarball(stage_dir / "wave2b_payload.tar.gz")
    launcher_local = stage_dir / "launch_wave2b.sh"
    launcher_local.write_text(build_remote_launcher_script(dcfg), encoding="utf-8")

    _exec_with_retry(
        cfg,
        sess,
        (
            f"import os; os.makedirs('{REMOTE}/out', exist_ok=True); "
            f"os.makedirs({dcfg.remote_data_dir!r}, exist_ok=True); print('WAVE2B_DIRS_OK')\n"
        ),
        colab_fn=colab_fn,
        sleep_fn=sleep_fn,
    )
    colab_fn(cfg, "upload", "-s", sess, str(tar_local), f"{REMOTE}/wave2b_payload.tar.gz", timeout=300)
    colab_fn(cfg, "upload", "-s", sess, str(launcher_local), f"{REMOTE}/launch_wave2b.sh", timeout=120)

    # Securely sync HF token file if available locally (never printed or logged!)
    tok_src: Path | None = None
    if dcfg.hf_token_file is not None and Path(dcfg.hf_token_file).is_file():
        tok_src = Path(dcfg.hf_token_file)
    elif os.environ.get("HF_TOKEN"):
        tmp_tok = stage_dir / ".hf_token"
        tmp_tok.write_text(os.environ["HF_TOKEN"].strip(), encoding="utf-8")
        os.chmod(tmp_tok, 0o600)
        tok_src = tmp_tok
    else:
        default_tok = Path.home() / ".cache" / "huggingface" / "token"
        if default_tok.is_file():
            tok_src = default_tok
    if tok_src is not None:
        colab_fn(cfg, "upload", "-s", sess, str(tok_src), f"{REMOTE}/.hf_token", timeout=120)
        if tok_src.parent == stage_dir:
            tok_src.unlink(missing_ok=True)

    unpack_and_verify = (
        "import os, subprocess, sys, tarfile\n"
        f"with tarfile.open('{REMOTE}/wave2b_payload.tar.gz', 'r:gz') as tf:\n"
        f"    tf.extractall('{REMOTE}')\n"
        f"os.chmod('{REMOTE}/launch_wave2b.sh', 0o755)\n"
        f"env = dict(os.environ, PYTHONPATH='{REMOTE}/src:{REMOTE}/scripts')\n"
        "subprocess.check_call([sys.executable, '-c', "
        "'import eigenrhythm.bench.eval_harness, wave2b_remote_worker; print(\"WAVE2B_TAR_IMPORT_OK\")'], env=env)\n"
    )
    _exec_with_retry(cfg, sess, unpack_and_verify, colab_fn=colab_fn, sleep_fn=sleep_fn, timeout=180)
    return tar_local


def _check_remote_status_and_liveness(
    cfg: Config,
    sess: str,
    *,
    colab_fn: Callable[..., str] = _colab,
) -> str:
    """Check `/content/status` (`test -f`) and `/content/worker.pid` (`kill -0`) cleanly.

    Returns one of: `"STATUS_READY"`, `"ALIVE"`, `"DEAD_NO_STATUS"`, or `"TRANSIENT_ERROR"`.
    """
    probe_code = (
        "import os\n"
        f"if os.path.isfile('{REMOTE}/status'):\n"
        "    print('WAVE2B_STATE:STATUS_READY')\n"
        "else:\n"
        f"    pid_p = '{REMOTE}/worker.pid'\n"
        "    if not os.path.isfile(pid_p):\n"
        "        print('WAVE2B_STATE:ALIVE')\n"
        "    else:\n"
        "        try:\n"
        "            pid = int(open(pid_p).read().strip())\n"
        "            os.kill(pid, 0)\n"
        "            print('WAVE2B_STATE:ALIVE')\n"
        "        except ProcessLookupError:\n"
        "            print('WAVE2B_STATE:DEAD_NO_STATUS')\n"
        "        except Exception:\n"
        "            print('WAVE2B_STATE:ALIVE')\n"
    )
    try:
        out = colab_fn(cfg, "exec", "-s", sess, input=probe_code, check=False, timeout=60)
    except Exception as exc:
        log.warning("[wave2b] transient liveness check error: %s", str(exc)[-200:])
        return "TRANSIENT_ERROR"
    if "WAVE2B_STATE:STATUS_READY" in out:
        return "STATUS_READY"
    if "WAVE2B_STATE:DEAD_NO_STATUS" in out:
        return "DEAD_NO_STATUS"
    if "WAVE2B_STATE:ALIVE" in out:
        return "ALIVE"
    return "TRANSIENT_ERROR"


def _extract_probe_filenames(ls_output: str) -> list[str]:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", ls_output or "")
    return sorted(set(re.findall(r"(?<![.\w-])probe_[A-Za-z0-9_]+\.json\b", clean)))


def run_wave2b_colab(
    cfg: Config | None,
    dcfg: Wave2BDriverConfig,
    *,
    dry_run: bool = False,
    colab_fn: Callable[..., str] = _colab,
    stop_session_fn: Callable[[Config, str], tuple[str, float | None, int | None]] = stop_named_colab_session,
    balance_fn: Callable[[Config], tuple[float | None, int | None]] = colab_balance,
    hf_push_fn: Callable[..., dict[str, Any]] = default_hf_push_file,
    sleep_fn: Callable[[float], None] = time.sleep,
    time_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Orchestrate Wave 2B probes on Colab (or local CPU `--dry-run` with zero Colab/HF calls).

    CRITICAL INVARIANTS:
      - NEVER stops a warm VM in `finally:` on ANY Python/worker/network exception.
      - ONLY stops our explicitly named session when `completed_cleanly and dcfg.stop_on_done`.
      - Pushes each completed `probe_<id>.json` to `hisamiii/eigenrhythm-cache/wave2b_probes/`
        immediately as soon as it finishes (retried cleanly on transient blips).
      - Checks worker PID liveness (`kill -0`) + `isfile('/content/status')` every poll.
      - Sends a 2.5-minute (`150s`) kernel heartbeat while polling.
    """
    plan = build_snipe_plan(dcfg)
    out_dir = Path(dcfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        wcfg = WorkerConfig(
            out_dir=out_dir,
            probes=dcfg.probes,
            steps=2,
            seed=dcfg.seed,
            dry_run=True,
            run_id=dcfg.run_id,
            push_hf=False,
            strict_mamba_kernel=dcfg.strict_mamba_kernel,
        )
        smoke = run_wave2b_suite(wcfg)
        return {
            "dry_run": True,
            "plan": plan,
            "smoke_summary": smoke,
            "colab_calls": 0,
            "hf_uploads": 0,
        }

    if cfg is None:
        cfg = load_config()

    sess = dcfg.session
    try:
        bal0, _ = balance_fn(cfg)
    except Exception as exc:
        log.warning("[wave2b] initial balance check failed (continuing): %s", str(exc)[-180:])
        bal0 = None

    t0 = time_fn()
    gpu_used = "reused"
    snipe_info: dict[str, Any] | None = None

    if not dcfg.reuse_session:
        snipe_info = snipe_colab_gpu(cfg, dcfg, colab_fn=colab_fn, sleep_fn=sleep_fn)
        gpu_used = str(snipe_info["gpu"])

    completed_cleanly = False
    pushed_probes: dict[str, str] = {}
    downloaded_probes: set[str] = set()
    heartbeats_sent = 0
    vm_stopped = False

    def _sync_and_push_probes() -> None:
        try:
            ls_out = colab_fn(cfg, "ls", "-s", sess, f"{REMOTE}/out", check=False, timeout=120)
        except Exception as exc:
            log.warning("[wave2b] transient ls /out error: %s", str(exc)[-200:])
            return
        for fname in _extract_probe_filenames(ls_out):
            dst = out_dir / fname
            if fname not in downloaded_probes:
                try:
                    colab_fn(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=300)
                except Exception as exc:
                    log.warning("[wave2b] transient download error for %s: %s", fname, str(exc)[-200:])
                    continue
                if not dst.exists() or dst.stat().st_size == 0:
                    continue
                try:
                    payload = json.loads(dst.read_text(encoding="utf-8"))
                except Exception as exc:
                    log.warning("[wave2b] partial/invalid JSON in %s (will retry next poll): %s", fname, exc)
                    continue
                downloaded_probes.add(fname)
            else:
                try:
                    payload = json.loads(dst.read_text(encoding="utf-8"))
                except Exception:
                    continue

            pid = str(payload.get("probe_id") or fname.removeprefix("probe_").removesuffix(".json"))
            if dcfg.push_hf and pid not in pushed_probes:
                try:
                    push_info = hf_push_fn(
                        dst,
                        probe_id=pid,
                        run_id=dcfg.run_id,
                        repo_id=dcfg.hf_repo,
                        prefix=dcfg.hf_prefix,
                    )
                    pushed_probes[pid] = str(
                        push_info.get("remote_path", f"{dcfg.hf_prefix}/{dcfg.run_id}/{pid}/{fname}")
                    )
                    log.info("[wave2b] incrementally pushed %s -> %s", pid, pushed_probes[pid])
                except Exception as exc:
                    log.warning("[wave2b] transient HF push failure for %s (will retry): %s", pid, str(exc)[-200:])

    try:
        stage_dir = out_dir / ".stage_upload"
        _upload_wave2b_payload(cfg, dcfg, stage_dir, colab_fn=colab_fn, sleep_fn=sleep_fn)

        launch_code = (
            "import subprocess\n"
            f"subprocess.Popen(['bash', '{REMOTE}/launch_wave2b.sh'], "
            f"stdout=open('{REMOTE}/log.txt', 'w'), stderr=subprocess.STDOUT, "
            "start_new_session=True)\n"
            "print('WAVE2B_LAUNCHED')\n"
        )
        _exec_with_retry(cfg, sess, launch_code, colab_fn=colab_fn, sleep_fn=sleep_fn, timeout=120)

        last_heartbeat = time_fn()
        stage_status = out_dir / ".remote_status"
        log_local = out_dir / "remote_log.txt"

        while True:
            sleep_fn(float(dcfg.poll_interval_s))
            _sync_and_push_probes()

            # 2.5-minute (150s) kernel heartbeat wrapped against transient timeouts
            now = time_fn()
            if now - last_heartbeat >= float(dcfg.heartbeat_interval_s):
                try:
                    colab_fn(cfg, "exec", "-s", sess, input="print('wave2b-heartbeat')\n", check=False, timeout=45)
                    heartbeats_sent += 1
                except Exception as exc:
                    log.warning("[wave2b] transient heartbeat error (continuing): %s", str(exc)[-180:])
                last_heartbeat = now

            try:
                colab_fn(cfg, "download", "-s", sess, f"{REMOTE}/log.txt", str(log_local), check=False, timeout=120)
            except Exception as exc:
                log.warning("[wave2b] transient log.txt download error: %s", str(exc)[-180:])

            state_flag = _check_remote_status_and_liveness(cfg, sess, colab_fn=colab_fn)
            if state_flag == "STATUS_READY":
                colab_fn(cfg, "download", "-s", sess, f"{REMOTE}/status", str(stage_status), timeout=120)
                _sync_and_push_probes()
                st_txt = stage_status.read_text(encoding="utf-8").strip()
                if st_txt != "OK":
                    raise RuntimeError(f"Wave 2B remote worker failed with status={st_txt!r} (warm VM kept alive!)")
                sum_dst = out_dir / "wave2b_summary.json"
                try:
                    colab_fn(
                        cfg, "download", "-s", sess, f"{REMOTE}/out/wave2b_summary.json", str(sum_dst), check=False, timeout=120
                    )
                    if sum_dst.exists() and sum_dst.stat().st_size > 0 and dcfg.push_hf:
                        hf_push_fn(
                            sum_dst,
                            probe_id="summary",
                            run_id=dcfg.run_id,
                            repo_id=dcfg.hf_repo,
                            prefix=dcfg.hf_prefix,
                        )
                except Exception as exc:
                    log.warning("[wave2b] summary download/push warning: %s", str(exc)[-200:])
                completed_cleanly = True
                break

            if state_flag == "DEAD_NO_STATUS":
                _sync_and_push_probes()
                raise RuntimeError(
                    "Wave 2B remote worker PID exited unexpectedly without writing /content/status "
                    "(aborted polling immediately; warm VM kept alive!)"
                )

            if time_fn() - t0 > float(dcfg.max_hours) * 3600.0:
                raise TimeoutError(f"Wave 2B Colab run exceeded {dcfg.max_hours:.1f}h (warm VM kept alive!)")
    finally:
        # HARD INVARIANT: NEVER stop a warm VM on Python/worker exception!
        # Only stop our explicitly named session on clean completion AND explicit --stop-on-done.
        bal1: float | None = None
        active_after: int | None = None
        if completed_cleanly and dcfg.stop_on_done:
            _, bal1, active_after = stop_session_fn(cfg, sess)
            vm_stopped = True
            log.info("[wave2b] cleanly stopped named session %s (--stop-on-done)", shlex.quote(sess))
        else:
            log.warning(
                "[wave2b] keeping warm VM %s ALIVE (completed_cleanly=%s, stop_on_done=%s, pushed=%d probes)",
                shlex.quote(sess),
                completed_cleanly,
                dcfg.stop_on_done,
                len(pushed_probes),
            )

    result = {
        "dry_run": False,
        "session": sess,
        "gpu": gpu_used,
        "snipe": snipe_info,
        "completed_cleanly": completed_cleanly,
        "vm_stopped": vm_stopped,
        "heartbeats_sent": heartbeats_sent,
        "downloaded_probes": sorted(downloaded_probes),
        "pushed_probes": pushed_probes,
        "wall_seconds": round(time_fn() - t0, 2),
        "cu_before": bal0,
        "cu_after": bal1,
        "active_assignments_after": active_after,
        "plan": plan,
    }
    manifest_tmp = out_dir / ".tmp_driver_run.json"
    manifest_dst = out_dir / "wave2b_driver_run.json"
    manifest_tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(manifest_tmp, manifest_dst)
    return result


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Phase 8 Wave 2B Colab GPU Probe Driver (#573)")
    ap.add_argument("--session", default=DEFAULT_SESSION, help="Explicitly named Colab session (never --all)")
    ap.add_argument("--gpus", default=",".join(DEFAULT_SNIPE_GPUS), help="Snipe priority order (default: G4,A100:HM,A100,H100)")
    ap.add_argument("--rounds", type=int, default=DEFAULT_SNIPE_ROUNDS, help="Number of snipe rounds with backoff")
    ap.add_argument(
        "--allow-l4-after-rounds",
        type=int,
        default=0,
        help="Optional round count after which L4 fallback is permitted (0 = strictly refuse L4; never round 1)",
    )
    ap.add_argument("--hm-flag", default=DEFAULT_HM_FLAG, help="Colab high-memory flag for :HM specs (default: --high-mem)")
    ap.add_argument("--heartbeat-s", type=float, default=HEARTBEAT_INTERVAL_S, help="Kernel heartbeat seconds (default: 150s = 2.5m)")
    ap.add_argument("--poll-s", type=float, default=20.0)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--probes", default=",".join(PROBE_ORDER), help="Comma-separated Wave 2B probe IDs")
    ap.add_argument("--steps", type=int, default=2000, help="Steps per nano micro-ablation (2 in --dry-run)")
    ap.add_argument("--batch-size", type=int, default=24, help="Live CUDA batch size for nano ablations (2 in --dry-run)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run-id", default="wave2b_run")
    ap.add_argument("--out-dir", type=Path, default=Path("data/wave2b_probes"))
    ap.add_argument("--remote-data-dir", default=REMOTE_DATA_CACHE)
    ap.add_argument("--hf-repo", default=HF_CACHE_REPO)
    ap.add_argument("--hf-prefix", default=HF_WAVE2B_PREFIX)
    ap.add_argument("--no-hf-push", action="store_true", help="Disable incremental HF cache push per completed probe")
    ap.add_argument("--stop-on-done", action="store_true", help="Stop named session ONLY on clean completion (never on error)")
    ap.add_argument("--reuse-session", action="store_true", help="Attach to an existing warm named session instead of sniping")
    ap.add_argument("--strict-mamba-kernel", action="store_true", help="Skip Mamba-3 if CUDA mamba_ssm kernel is missing")
    ap.add_argument("--skip-bootstrap", action="store_true", help="Skip remote pip install / HF snapshot sync")
    ap.add_argument("--dry-run", action="store_true", help="Validate snipe plan & run synthetic 2-step CPU smoke (<15s, zero Colab/HF)")
    args = ap.parse_args(argv)

    gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    probes = tuple(p.strip() for p in args.probes.split(",") if p.strip())
    dcfg = Wave2BDriverConfig(
        session=args.session,
        gpus=gpus,
        snipe_rounds=args.rounds,
        allow_l4_after_rounds=args.allow_l4_after_rounds,
        hm_flag=args.hm_flag,
        heartbeat_interval_s=args.heartbeat_s,
        poll_interval_s=args.poll_s,
        max_hours=args.max_hours,
        probes=probes,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        run_id=args.run_id,
        out_dir=args.out_dir,
        remote_data_dir=args.remote_data_dir,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        push_hf=not args.no_hf_push,
        stop_on_done=bool(args.stop_on_done),
        reuse_session=bool(args.reuse_session),
        strict_mamba_kernel=bool(args.strict_mamba_kernel),
        skip_bootstrap=bool(args.skip_bootstrap),
    )

    res = run_wave2b_colab(None, dcfg, dry_run=bool(args.dry_run))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "l4_allowed_in_any_round": res["plan"]["l4_allowed_in_any_round"],
                    "primary_gpus": res["plan"]["primary_gpus"],
                    "hm_flag": res["plan"]["hm_flag"],
                    "snipe_rounds": res["plan"]["snipe_rounds"],
                    "heartbeat_interval_s": res["plan"]["heartbeat_interval_s"],
                    "stop_on_exception": res["plan"]["stop_on_exception"],
                    "wall_seconds": res["smoke_summary"]["wall_seconds"],
                    "verdicts": res["smoke_summary"]["verdicts"],
                },
                indent=2,
            )
        )
    else:
        print(json.dumps({k: v for k, v in res.items() if k != "plan"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
