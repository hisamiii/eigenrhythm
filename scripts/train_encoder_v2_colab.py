#!/usr/bin/env python3
"""Colab GPU Orchestrator for Wave 3 High-MFU `encoder_v2_base` Training (`#550`).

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
  4. **Warm-VM preservation on exception**: `finally:` NEVER kills a warm VM on a Python,
     pre-flight gate, or network exception (`stop_on_done=False` default; only stops named
     `-s <session>` if `completed_cleanly and stop_on_done`).
  5. **Payload, reuse-session & secret hygiene**: uploads full `src/eigenrhythm` + `scripts/`
     tarball, creates `{REMOTE}/scripts`, bootstraps pip deps, passes `HF_TOKEN` via `0600` file
     (never printed), clears stale tar/temp files only inside `{REMOTE}/w3_train_work`, checks
     free disk (`df -h /content`) before building `DiskFrontendMmapCache`, and wires Stage-2
     aligned pack + `--surgical-npz` args cleanly for `--stage stage2|both`.
  6. **Modular `#580` config hooks**: passes `--use-qk-norm` / `--no-qk-norm`, `--drop-ratio`,
     `--use-block-attnres`, `--loop-upper-repeats` cleanly into `w3_train_worker.py`.
  7. **0-CU pre-flight mode (`--dry-run`)**: prints full validated snipe + model + MFU plan with
     ZERO Colab CLI calls.
"""

from __future__ import annotations

import argparse
import json
import logging
import posixpath
import shlex
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.config import Config, load_config
from scripts.extract_w3_teachers_colab import (
    DEFAULT_SNIPE_GPUS,
    DEFAULT_SNIPE_ROUNDS,
    HEARTBEAT_INTERVAL_S,
    MAX_HEARTBEAT_INTERVAL_S,
    SUPPORTED_TPUS,
    AcceleratorSpec,
    _REPO_ROOT,
    _colab_exec_foreground_stream as _base_colab_exec_foreground_stream,
    build_w3_payload_tarball,
    resolve_hf_token_file,
    snipe_colab_gpu,
    validate_snipe_plan,
)

log = logging.getLogger("train_encoder_v2_colab")

TRAIN_PIP_DEPS: tuple[str, ...] = (
    "soundfile",
    "soxr",
    "huggingface_hub",
    "onnx",
    "onnxscript",
    "onnxruntime",
)


@dataclass
class TrainColabConfig:
    version: str = "v2.1"  # "v2.1" | "v2.2"
    session: str = "eigenrhythm-w3-train"
    reuse_session: bool = False
    snipe_gpus: tuple[str, ...] = DEFAULT_SNIPE_GPUS
    tpu: str | None = None  # e.g. "V6E1" | "V5E1" (routes `colab new --tpu <tpu>`)
    device: str = "auto"  # "auto" | "cuda" | "xla" | "cpu"
    grad_accum: int | None = None
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS
    allow_l4_after_rounds: int = 0
    stop_on_done: bool = False  # NEVER kill warm VM unless completed cleanly & requested
    stage: str = "both"
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_teachers_prefix: str = "wave3_v2_teachers"
    hf_ckpt_prefix: str | None = None
    hf_stage2_pack_prefix: str = "phase7_v12/local_pack"
    surgical_npz_hf_path: str = "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
    # Modular `#580` architecture hooks (promoted winner: `hybrid_diffv2_drop60_qknorm`)
    use_qk_norm: bool = True
    drop_ratio: float = 0.60
    use_block_attnres: bool = False
    loop_upper_repeats: int = 1
    # High-MFU training knobs (`None` -> auto-select unmasked-safe batch size for detected GPU)
    batch_size: int | None = 256
    steps_stage1: int = 20_000
    steps_stage2: int = 6_000
    warmup_steps: int = 500
    unmasked_tail_frac: float = 0.15
    use_fp8: bool = False
    stage2_frozen_cache: bool | None = None
    stage2_val_frac: float | None = None
    stage2_lr_schedule: str | None = None
    stage2_ema_init: bool = True
    stage2_artist_pair_prob: float | None = None
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 40.0
    ckpt_every_steps: int = 1000
    resume_from: str | None = None
    ram_slab_mode: str = "auto"
    ram_slab_k: int = 6
    ram_slab_active: int = 3
    ram_slab_swap_steps: int = 1000
    grad_checkpoint: bool = False
    skip_bootstrap: bool = False
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S
    max_stream_reconnects: int = 8

    def __post_init__(self) -> None:
        self.version = _normalize_version(self.version)
        if self.hf_ckpt_prefix is None:
            self.hf_ckpt_prefix = (
                "wave3_v22_checkpoints" if self.version == "v2.2" else "wave3_v2_checkpoints"
            )
        self.hf_ckpt_prefix = _validate_hf_ckpt_prefix(self.version, self.hf_ckpt_prefix)
        if self.batch_size is not None and int(self.batch_size) <= 0:
            self.batch_size = None
        if self.grad_accum is not None and int(self.grad_accum) <= 0:
            self.grad_accum = None
        self.device = (self.device or "auto").strip().lower()
        if self.device not in ("auto", "cuda", "tpu", "xla", "cpu"):
            raise ValueError(f"Unsupported device {self.device!r}; expected 'auto', 'cuda', 'tpu', 'xla', or 'cpu'")
        if self.tpu is not None:
            tpu_norm = str(self.tpu).strip().upper()
            if tpu_norm.startswith("TPU:"):
                tpu_norm = tpu_norm.split(":", 1)[1].strip()
            if tpu_norm not in SUPPORTED_TPUS:
                raise ValueError(f"Unsupported TPU {self.tpu!r}; expected one of {SUPPORTED_TPUS}")
            self.tpu = tpu_norm
            self.snipe_gpus = (tpu_norm,)
            if self.device == "auto":
                self.device = "tpu"
            if self.use_fp8:
                log.warning("Disabling --use-fp8 on TPU %s (native BF16 MXUs)", tpu_norm)
                self.use_fp8 = False

    @classmethod
    def v22_defaults(cls, **overrides) -> TrainColabConfig:
        """Isolated `encoder_v2.2` (`#596`) Colab preset writing strictly to `wave3_v22_checkpoints/`."""
        kw = {
            "version": "v2.2",
            "session": "eigenrhythm-w3-v22-train",
            "hf_ckpt_prefix": "wave3_v22_checkpoints",
            "batch_size": None,
            "steps_stage2": 16_000,
            "unmasked_tail_frac": 0.08,
            "stage2_frozen_cache": True,
            "stage2_val_frac": 0.08,
            "stage2_lr_schedule": "cosine",
            "stage2_ema_init": True,
        }
        kw.update(overrides)
        return cls(**kw)


def _normalize_version(version: str | None) -> str:
    raw = (version or "v2.1").strip().lower()
    if raw in ("v2.1", "v21", "2.1", "21"):
        return "v2.1"
    if raw in ("v2.2", "v22", "2.2", "22"):
        return "v2.2"
    raise ValueError(f"Unsupported encoder version {version!r}; expected 'v2.1' or 'v2.2'")


def _validate_hf_ckpt_prefix(version: str | None, hf_ckpt_prefix: str | None) -> str:
    ver = _normalize_version(version)
    raw = str(hf_ckpt_prefix or "").strip()
    if not raw or "\\" in raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"Invalid hf_ckpt_prefix {hf_ckpt_prefix!r}: must be a clean POSIX path prefix")
    parts = [p for p in raw.strip("/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid hf_ckpt_prefix {hf_ckpt_prefix!r}: path traversal segments are forbidden")
    norm = posixpath.normpath("/".join(parts)).strip("/")
    if not norm or norm.startswith(".."):
        raise ValueError(f"Invalid hf_ckpt_prefix {hf_ckpt_prefix!r}")
    if ver == "v2.2" and (norm == "wave3_v2_checkpoints" or norm.startswith("wave3_v2_checkpoints/")):
        raise ValueError(
            "Namespace isolation violation: encoder v2.2 MUST NOT write to legacy 'wave3_v2_checkpoints' "
            f"(or subpath {norm!r}); use 'wave3_v22_checkpoints' (or TrainColabConfig.v22_defaults())."
        )
    if ver == "v2.1" and (norm == "wave3_v22_checkpoints" or norm.startswith("wave3_v22_checkpoints/")):
        raise ValueError(
            "Namespace isolation violation: encoder v2.1 MUST NOT write to v2.2 'wave3_v22_checkpoints' "
            f"(or subpath {norm!r}); use 'wave3_v2_checkpoints'."
        )
    return norm


def _build_remote_train_script(dcfg: TrainColabConfig, *, run_id: str | None = None) -> str:
    ver = _normalize_version(dcfg.version)
    ckpt_prefix = _validate_hf_ckpt_prefix(ver, dcfg.hf_ckpt_prefix)
    qk_flag = "--use-qk-norm" if dcfg.use_qk_norm else "--no-qk-norm"
    deps = " ".join(shlex.quote(p) for p in TRAIN_PIP_DEPS)
    boot_block = (
        ""
        if dcfg.skip_bootstrap
        else (
            f"pip install -q --no-input {deps}\n"
            'python3 -c "import ctypes.util; assert ctypes.util.find_library(\'opus\') is not None" '
            "|| (command -v apt-get >/dev/null 2>&1 && apt-get update -qq && apt-get install -y -qq libopus0 || true)\n"
        )
    )
    worker_args: list[str] = [
        f'  --version "{ver}"',
        f'  --stage "{dcfg.stage}"',
        f'  --hf-repo "{dcfg.hf_repo}"',
        f'  --hf-teachers-prefix "{dcfg.hf_teachers_prefix}"',
        f'  --hf-ckpt-prefix "{ckpt_prefix}"',
        f'  --stage2-pack-prefix "{dcfg.hf_stage2_pack_prefix}"',
        f'  --surgical-npz-hf-path "{dcfg.surgical_npz_hf_path}"',
        f'  --work-dir "{REMOTE}/w3_train_work"',
        '  --shm-opus-dir "/dev/shm/eigenrhythm_w3_opus"',
        f"  {qk_flag}",
        f"  --drop-ratio {float(dcfg.drop_ratio)}",
    ]
    if dcfg.use_block_attnres:
        worker_args.append("  --use-block-attnres")
    worker_args.append(f"  --loop-upper-repeats {int(dcfg.loop_upper_repeats)}")
    if dcfg.batch_size is not None:
        worker_args.append(f"  --batch-size {int(dcfg.batch_size)}")
    if dcfg.grad_accum is not None:
        worker_args.append(f"  --grad-accum {int(dcfg.grad_accum)}")
    if dcfg.device and dcfg.device != "auto":
        worker_args.append(f'  --device "{dcfg.device}"')
    if dcfg.tpu:
        worker_args.append(f'  --tpu "{dcfg.tpu}"')
    worker_args.extend([
        f"  --steps-stage1 {int(dcfg.steps_stage1)}",
        f"  --steps-stage2 {int(dcfg.steps_stage2)}",
        f"  --warmup-steps {int(dcfg.warmup_steps)}",
        f"  --unmasked-tail-frac {float(dcfg.unmasked_tail_frac)}",
        f"  --preflight-seconds {float(dcfg.preflight_seconds)}",
        f"  --min-mfu-pct {float(dcfg.min_mfu_pct)}",
    ])
    if dcfg.stage2_frozen_cache is True:
        worker_args.append("  --stage2-frozen-cache")
    elif dcfg.stage2_frozen_cache is False:
        worker_args.append("  --no-stage2-frozen-cache")
    if dcfg.stage2_val_frac is not None:
        worker_args.append(f"  --stage2-val-frac {float(dcfg.stage2_val_frac)}")
    if dcfg.stage2_lr_schedule is not None:
        worker_args.append(f'  --stage2-lr-schedule "{dcfg.stage2_lr_schedule}"')
    if not dcfg.stage2_ema_init:
        worker_args.append("  --no-stage2-ema-init")
    if dcfg.stage2_artist_pair_prob is not None:
        worker_args.append(f"  --stage2-artist-pair-prob {float(dcfg.stage2_artist_pair_prob)}")
    if dcfg.resume_from:
        worker_args.append(f'  --resume-from "{dcfg.resume_from}"')
    if int(dcfg.ckpt_every_steps) != 1000:
        worker_args.append(f"  --ckpt-every-steps {int(dcfg.ckpt_every_steps)}")
    if dcfg.ram_slab_mode and dcfg.ram_slab_mode != "auto":
        worker_args.append(f'  --ram-slab-mode "{dcfg.ram_slab_mode}"')
    if int(dcfg.ram_slab_k) != 6:
        worker_args.append(f"  --ram-slab-k {int(dcfg.ram_slab_k)}")
    if int(dcfg.ram_slab_active) != 3:
        worker_args.append(f"  --ram-slab-active {int(dcfg.ram_slab_active)}")
    if int(dcfg.ram_slab_swap_steps) != 1000:
        worker_args.append(f"  --ram-slab-swap-steps {int(dcfg.ram_slab_swap_steps)}")
    if dcfg.use_fp8:
        worker_args.append("  --use-fp8")
    if dcfg.grad_checkpoint:
        worker_args.append("  --grad-checkpoint")
    worker_cmd = f'python3 -u "{REMOTE}/scripts/w3_train_worker.py" \\\n' + " \\\n".join(worker_args)

    rid = str(run_id or "").strip()
    status_prefix = f"{rid}:" if rid else ""
    return f"""#!/usr/bin/env bash
set -euo pipefail
STATUS_FILE="{REMOTE}/w3_train_status"
RUN_ID={shlex.quote(rid)}
write_status_atomic() {{
  local msg="$1"
  if [[ -n "$RUN_ID" ]]; then
    printf '%s:%s\\n' "$RUN_ID" "$msg" > "$STATUS_FILE.tmp" && mv -f "$STATUS_FILE.tmp" "$STATUS_FILE"
  else
    printf '%s\\n' "$msg" > "$STATUS_FILE.tmp" && mv -f "$STATUS_FILE.tmp" "$STATUS_FILE"
  fi
}}
rm -f "$STATUS_FILE" "$STATUS_FILE.tmp"
write_fail_status() {{
  local rc=$?
  if [[ ! -f "$STATUS_FILE" ]] || {{ [[ -n "$RUN_ID" ]] && ! grep -q "^${{RUN_ID}}:" "$STATUS_FILE" 2>/dev/null; }}; then
    write_status_atomic "FAILED: rc=$rc"
  fi
}}
trap write_fail_status EXIT
if [[ -f "{REMOTE}/.hf_token" ]]; then
  chmod 600 "{REMOTE}/.hf_token"
  export HF_TOKEN="$(cat "{REMOTE}/.hf_token")"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
export PYTHONPATH="{REMOTE}/src:{REMOTE}:${{PYTHONPATH:-}}"
cd "{REMOTE}"
TRAIN_WORK_DIR="{REMOTE}/w3_train_work"
if [[ -d "$TRAIN_WORK_DIR" ]]; then
  rm -rf "$TRAIN_WORK_DIR/s1_frontend_mmap/_tar_stream_tmp" "$TRAIN_WORK_DIR/s2_frontend_mmap/_tar_stream_tmp" "$TRAIN_WORK_DIR/s1_audio_tars"
  find "$TRAIN_WORK_DIR" -maxdepth 3 \\( -name "*.tar" -o -name "*.tar.gz" -o -name ".tmp_*" -o -name "*.tmp" \\) -type f -delete
fi
echo "=== Free disk check ({REMOTE}) before DiskFrontendMmapCache ==="
df -h "{REMOTE}"
AVAIL_GB=$(df -Pk "{REMOTE}" | awk 'NR==2 {{printf "%.1f", $4/1048576}}')
echo "PREFLIGHT_DISK::free_gb=${{AVAIL_GB}} path={REMOTE} run_id={status_prefix or 'none'}"
{boot_block}{worker_cmd}
write_status_atomic "OK"
"""


def _build_foreground_exec_code(
    heartbeat_s: float = HEARTBEAT_INTERVAL_S,
    *,
    max_cell_s: float = 1800.0,
    run_id: str | None = None,
) -> str:
    """Build foreground Jupyter-kernel runner code for training (NEVER detached; <=60s heartbeats).

    Bounds each Jupyter cell slice to `max_cell_s` (default 30m, well under Colab's ~99m websocket
    drop) so the kernel emits `ALIVE::pid=...` and hands off cleanly to `_build_reattach_exec_code`
    without queueing a reattach cell behind a permanently blocked `while not eof:` loop.
    """
    hb = max(5.0, min(float(heartbeat_s), float(MAX_HEARTBEAT_INTERVAL_S)))
    mc = max(60.0, float(max_cell_s))
    rid = str(run_id or "").strip()
    launcher_script = f"{REMOTE}/launch_w3_train.sh"
    status_file = f"{REMOTE}/w3_train_status"
    pid_file = f"{REMOTE}/w3_train.pid"
    log_file = f"{REMOTE}/w3_train.log"
    return (
        "import os, pathlib, subprocess, time\n"
        f"sf = pathlib.Path({status_file!r})\n"
        f"pf = pathlib.Path({pid_file!r})\n"
        f"lf = pathlib.Path({log_file!r})\n"
        f"run_id = {rid!r}\n"
        "def _read_status():\n"
        "    if not sf.exists():\n"
        "        return None\n"
        "    try:\n"
        "        raw = sf.read_text(encoding='utf-8').strip()\n"
        "    except OSError:\n"
        "        return None\n"
        "    if not raw:\n"
        "        return None\n"
        "    if run_id:\n"
        "        pref = run_id + ':'\n"
        "        if not raw.startswith(pref):\n"
        "            return None\n"
        "        return raw[len(pref):].strip()\n"
        "    return raw\n"
        "sf.unlink(missing_ok=True)\n"
        "pf.unlink(missing_ok=True)\n"
        "log_fh = lf.open('w', encoding='utf-8', buffering=1)\n"
        f"proc = subprocess.Popen(['bash', {launcher_script!r}], "
        "stdout=log_fh, stderr=subprocess.STDOUT)\n"
        "log_fh.close()\n"
        "pf_tmp = pf.with_name(pf.name + '.tmp')\n"
        "pf_tmp.write_text((f'{run_id}:{proc.pid}' if run_id else str(proc.pid)), encoding='utf-8')\n"
        "os.replace(pf_tmp, pf)\n"
        "print(f'FG_STARTED pid={proc.pid}' + (f' run_id={run_id}' if run_id else ''), flush=True)\n"
        "t0 = time.monotonic()\n"
        "last_emit = t0\n"
        "pos = 0\n"
        "def _drain(cur_pos):\n"
        "    if not lf.exists():\n"
        "        return cur_pos, False\n"
        "    emitted = False\n"
        "    try:\n"
        "        with lf.open('r', encoding='utf-8', errors='replace') as fh:\n"
        "            fh.seek(cur_pos)\n"
        "            for ln in fh:\n"
        "                s = ln.rstrip('\\r\\n')\n"
        "                if s.strip():\n"
        "                    print('LOG::' + s[:400], flush=True)\n"
        "                    emitted = True\n"
        "            cur_pos = fh.tell()\n"
        "    except OSError:\n"
        "        pass\n"
        "    return cur_pos, emitted\n"
        "handed_off = False\n"
        "while True:\n"
        "    pos, emitted = _drain(pos)\n"
        "    now = time.monotonic()\n"
        "    if emitted:\n"
        "        last_emit = now\n"
        "    rc = proc.poll()\n"
        "    st = _read_status()\n"
        "    if rc is not None or st is not None:\n"
        "        pos, _ = _drain(pos)\n"
        "        break\n"
        f"    if now - t0 >= {mc:.1f}:\n"
        "        el = int(now - t0)\n"
        "        print(f'ALIVE::pid={proc.pid} elapsed={el}s', flush=True)\n"
        "        handed_off = True\n"
        "        break\n"
        f"    if now - last_emit >= {hb:.1f}:\n"
        "        el = int(now - t0)\n"
        "        print(f'HEARTBEAT::alive pid={proc.pid} elapsed={el}s', flush=True)\n"
        "        last_emit = now\n"
        "    time.sleep(1.0)\n"
        "if not handed_off:\n"
        "    rc = proc.wait()\n"
        "    pos, _ = _drain(pos)\n"
        "    st = _read_status()\n"
        "    if st is not None:\n"
        "        print('STATUS::' + st, flush=True)\n"
        "    elif rc == 0:\n"
        "        print('STATUS::OK', flush=True)\n"
        "    else:\n"
        "        print(f'STATUS::FAILED rc={rc}', flush=True)\n"
    )


def _build_reattach_exec_code(
    heartbeat_s: float = HEARTBEAT_INTERVAL_S,
    *,
    status_file: str = f"{REMOTE}/w3_train_status",
    pid_file: str = f"{REMOTE}/w3_train.pid",
    log_file: str = f"{REMOTE}/w3_train.log",
    tail_bytes: int = 4096,
    max_cell_s: float = 1800.0,
    run_id: str | None = None,
) -> str:
    """Build foreground BUSY-kernel reattach code after a websocket drop/EOF or cell-slice handoff.

    Keeps the Jupyter kernel continuously BUSY while tailing `w3_train.log` and emitting <=60s
    flushed `HEARTBEAT::alive` markers for the live remote training PID so Colab never reaps the VM.
    Always drains remaining `w3_train.log` lines BEFORE checking status and returning.
    """
    hb = max(5.0, min(float(heartbeat_s), float(MAX_HEARTBEAT_INTERVAL_S)))
    tb = max(0, int(tail_bytes))
    mc = max(60.0, float(max_cell_s))
    rid = str(run_id or "").strip()
    return (
        "import os, pathlib, time\n"
        f"sf = pathlib.Path({status_file!r})\n"
        f"pf = pathlib.Path({pid_file!r})\n"
        f"lf = pathlib.Path({log_file!r})\n"
        f"run_id = {rid!r}\n"
        "def _read_status():\n"
        "    if not sf.exists():\n"
        "        return None\n"
        "    try:\n"
        "        raw = sf.read_text(encoding='utf-8').strip()\n"
        "    except OSError:\n"
        "        return None\n"
        "    if not raw:\n"
        "        return None\n"
        "    if run_id:\n"
        "        pref = run_id + ':'\n"
        "        if not raw.startswith(pref):\n"
        "            return None\n"
        "        return raw[len(pref):].strip()\n"
        "    return raw\n"
        "def _read_pid():\n"
        "    if not pf.exists():\n"
        "        return None\n"
        "    try:\n"
        "        raw = pf.read_text(encoding='utf-8').strip()\n"
        "        if run_id:\n"
        "            pref = run_id + ':'\n"
        "            if not raw.startswith(pref):\n"
        "                return None\n"
        "            raw = raw[len(pref):].strip()\n"
        "        elif ':' in raw:\n"
        "            raw = raw.rsplit(':', 1)[-1].strip()\n"
        "        return int(raw)\n"
        "    except Exception:\n"
        "        return None\n"
        "def _pid_alive(p):\n"
        "    if p is None or p <= 0:\n"
        "        return False\n"
        "    try:\n"
        "        os.kill(p, 0)\n"
        "    except OSError:\n"
        "        return False\n"
        "    try:\n"
        "        st = pathlib.Path(f'/proc/{p}/stat').read_text(encoding='utf-8')\n"
        "        rp = st.rfind(')')\n"
        "        if rp >= 0 and st[rp + 2 : rp + 3] == 'Z':\n"
        "            return False\n"
        "    except OSError:\n"
        "        pass\n"
        "    return True\n"
        "def _init_log_pos():\n"
        "    if not lf.exists():\n"
        "        return 0\n"
        "    try:\n"
        "        sz = lf.stat().st_size\n"
        f"        return max(0, sz - {tb})\n"
        "    except OSError:\n"
        "        return 0\n"
        "def _drain(cur_pos):\n"
        "    if not lf.exists():\n"
        "        return cur_pos, False\n"
        "    emitted = False\n"
        "    try:\n"
        "        with lf.open('r', encoding='utf-8', errors='replace') as fh:\n"
        "            fh.seek(cur_pos)\n"
        "            for ln in fh:\n"
        "                s = ln.rstrip('\\r\\n')\n"
        "                if s.strip():\n"
        "                    print('LOG::' + s[:400], flush=True)\n"
        "                    emitted = True\n"
        "            cur_pos = fh.tell()\n"
        "    except OSError:\n"
        "        pass\n"
        "    return cur_pos, emitted\n"
        "pos = _init_log_pos()\n"
        "st0 = _read_status()\n"
        "if st0 is not None:\n"
        "    pos, _ = _drain(pos)\n"
        "    print('STATUS::' + st0, flush=True)\n"
        "else:\n"
        "    pid = _read_pid()\n"
        "    if not _pid_alive(pid):\n"
        "        pos, _ = _drain(pos)\n"
        "        st1 = _read_status()\n"
        "        if st1 is not None:\n"
        "            print('STATUS::' + st1, flush=True)\n"
        "        else:\n"
        "            print(f'DEAD_NO_STATUS::pid={pid}', flush=True)\n"
        "    else:\n"
        "        print(f'REATTACHED::pid={pid}', flush=True)\n"
        "        t0 = time.monotonic()\n"
        "        last_emit = t0\n"
        "        handed_off = False\n"
        "        while True:\n"
        "            pos, emitted = _drain(pos)\n"
        "            now = time.monotonic()\n"
        "            if emitted:\n"
        "                last_emit = now\n"
        "            st_now = _read_status()\n"
        "            if st_now is not None or not _pid_alive(pid):\n"
        "                pos, _ = _drain(pos)\n"
        "                break\n"
        f"            if now - t0 >= {mc:.1f}:\n"
        "                el = int(now - t0)\n"
        "                print(f'ALIVE::pid={pid} elapsed={el}s reattached=1', flush=True)\n"
        "                handed_off = True\n"
        "                break\n"
        f"            if now - last_emit >= {hb:.1f}:\n"
        "                el = int(now - t0)\n"
        "                print(f'HEARTBEAT::alive pid={pid} elapsed={el}s reattached=1', flush=True)\n"
        "                last_emit = now\n"
        "            time.sleep(1.0)\n"
        "        if not handed_off:\n"
        "            pos, _ = _drain(pos)\n"
        "            st_end = _read_status()\n"
        "            if st_end is not None:\n"
        "                print('STATUS::' + st_end, flush=True)\n"
        "            else:\n"
        "                print(f'DEAD_NO_STATUS::pid={pid}', flush=True)\n"
    )


_STREAM_TERMINAL_MARKERS: tuple[str, ...] = ("STATUS::OK", "STATUS::FAILED", "DEAD_NO_STATUS::")
_STREAM_ACTIVITY_MARKERS: tuple[str, ...] = ("FG_STARTED", "REATTACHED::", "HEARTBEAT::", "LOG::", "ALIVE::")


def _stream_has_terminal(text: str) -> bool:
    return any(m in text for m in _STREAM_TERMINAL_MARKERS)


def _stream_has_activity(text: str) -> bool:
    return any(m in text for m in _STREAM_ACTIVITY_MARKERS)


def _colab_exec_foreground_stream(
    cfg: Config,
    session: str,
    code: str,
    *,
    log_prefix: str | None = None,
    reattach_code: str | None = None,
    max_reconnects: int = 0,
    reconnect_backoff_s: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    stream_fn: Callable[..., str] | None = None,
) -> str:
    """Run foreground `colab exec -s <session> --timeout 0`, auto-reconnecting on websocket EOF/drop.

    When `max_reconnects > 0` and the websocket drops (nonzero `colab exec` exit or premature EOF
    without `STATUS::OK`/`STATUS::FAILED`/`DEAD_NO_STATUS::`), automatically reconnects using
    `reattach_code` (defaulting to `_build_reattach_exec_code()`) so the remote Jupyter kernel
    stays continuously BUSY and never hits Colab's idle reaper after ~99m websocket drops.
    Consecutive zero-progress failures are capped at `max_reconnects`; any drop after live
    activity (`FG_STARTED`/`REATTACHED::`/`HEARTBEAT::`/`LOG::` or >=30s connected) resets the
    consecutive failure counter so long multi-hour runs survive unlimited websocket refreshes.
    """
    runner = stream_fn if stream_fn is not None else _base_colab_exec_foreground_stream
    cur_code = code
    fallback_reattach = reattach_code if reattach_code is not None else _build_reattach_exec_code()
    consecutive_failures = 0
    reconnect_count = 0
    launched = False
    collected: list[str] = []

    while True:
        try:
            out = runner(cfg, session, cur_code, log_prefix=log_prefix)
        except RuntimeError as exc:
            if max_reconnects <= 0:
                raise
            # Require explicit kernel launch/activity markers (NEVER `elapsed >= 30.0` with zero
            # kernel output, which can happen on a stuck handshake before launch_w3_train.sh ran!).
            had_activity = _stream_has_activity(str(exc))
            if had_activity:
                launched = True
                consecutive_failures = 0
            else:
                consecutive_failures += 1
            if consecutive_failures > int(max_reconnects):
                raise
            reconnect_count += 1
            delay = min(30.0, float(reconnect_backoff_s) * max(1, consecutive_failures))
            log.warning(
                "[%s] foreground stream dropped (%s); reconnecting #%d (had_activity=%s, launched=%s, consecutive_err=%d/%d) in %.1fs",
                log_prefix or session,
                str(exc)[:240],
                reconnect_count,
                had_activity,
                launched,
                consecutive_failures,
                int(max_reconnects),
                delay,
            )
            sleep_fn(delay)
            # Only switch to `fallback_reattach` once the remote worker was explicitly confirmed launched;
            # prevents reading stale state on `--reuse-session` if attempt 1 hung or failed pre-launch.
            if launched:
                cur_code = fallback_reattach
            continue

        if out:
            collected.append(out)
        if _stream_has_terminal(out) or "ALIVE::" in out or max_reconnects <= 0:
            return "\n".join(collected)

        had_activity = _stream_has_activity(out)
        if had_activity:
            launched = True
            consecutive_failures = 0
        else:
            consecutive_failures += 1
        if consecutive_failures > int(max_reconnects):
            return "\n".join(collected)
        reconnect_count += 1
        delay = min(30.0, float(reconnect_backoff_s) * max(1, consecutive_failures))
        log.warning(
            "[%s] foreground stream hit EOF without terminal STATUS; reattaching #%d in %.1fs",
            log_prefix or session,
            reconnect_count,
            delay,
        )
        sleep_fn(delay)
        if launched:
            cur_code = fallback_reattach


def upload_train_payload(
    cfg: Config,
    dcfg: TrainColabConfig,
    stage_dir: Path,
    *,
    run_id: str | None = None,
    colab_fn: Callable[..., str] = _colab,
    exec_fn: Callable[..., str] = _exec_retry,
    repo_root: Path = _REPO_ROOT,
) -> Path:
    """Pack and upload `src/eigenrhythm` + `scripts/`, train launcher, and `.hf_token` cleanly."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    tar_local = build_w3_payload_tarball(
        stage_dir / "w3_train_payload.tar.gz",
        script_names=("w3_train_worker.py", "w3_teacher_worker.py", "clean_wave3_data.py"),
        repo_root=repo_root,
    )
    launcher_local = stage_dir / "launch_w3_train.sh"
    launcher_local.write_text(_build_remote_train_script(dcfg, run_id=run_id), encoding="utf-8")

    colab_fn(cfg, "upload", "-s", dcfg.session, str(tar_local), f"{REMOTE}/w3_train_payload.tar.gz", timeout=300)
    colab_fn(cfg, "upload", "-s", dcfg.session, str(launcher_local), f"{REMOTE}/launch_w3_train.sh", timeout=120)

    tok_src = resolve_hf_token_file(cfg, stage_dir)
    if tok_src is not None:
        colab_fn(cfg, "upload", "-s", dcfg.session, str(tok_src), f"{REMOTE}/.hf_token", timeout=120)

    unpack_code = (
        "import os, pathlib, sys, tarfile\n"
        f"pathlib.Path('{REMOTE}/scripts').mkdir(parents=True, exist_ok=True)\n"
        f"pathlib.Path('{REMOTE}/w3_train_status').unlink(missing_ok=True)\n"
        f"pathlib.Path('{REMOTE}/w3_train.pid').unlink(missing_ok=True)\n"
        f"with tarfile.open('{REMOTE}/w3_train_payload.tar.gz', 'r:gz') as tf:\n"
        f"    tf.extractall('{REMOTE}')\n"
        f"if os.path.isfile('{REMOTE}/.hf_token'):\n"
        f"    os.chmod('{REMOTE}/.hf_token', 0o600)\n"
        f"sys.path.insert(0, '{REMOTE}/src')\n"
        f"sys.path.insert(0, '{REMOTE}')\n"
        "import eigenrhythm.encoder_v2.model as _m\n"
        "import scripts.w3_train_worker as _w\n"
        "print('PAYLOAD_OK', bool(_m), bool(_w))\n"
    )
    exec_fn(cfg, dcfg.session, unpack_code, timeout=180)
    return tar_local


def run_train_colab(
    dcfg: TrainColabConfig,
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
    """Validate plan (0 CU in dry_run) or run foreground `--timeout 0` high-MFU training on Colab."""
    if not (0.0 < float(dcfg.heartbeat_interval_s) <= float(MAX_HEARTBEAT_INTERVAL_S)):
        raise ValueError(
            f"heartbeat_interval_s must be in (0, {MAX_HEARTBEAT_INTERVAL_S}], got {dcfg.heartbeat_interval_s}"
        )
    ver = _normalize_version(dcfg.version)
    dcfg.hf_ckpt_prefix = _validate_hf_ckpt_prefix(ver, dcfg.hf_ckpt_prefix)
    schedule = validate_snipe_plan(
        dcfg.snipe_gpus,
        snipe_rounds=dcfg.snipe_rounds,
        allow_l4_after_rounds=dcfg.allow_l4_after_rounds,
    )
    plan = {
        "dry_run": bool(dry_run),
        "version": ver,
        "session": dcfg.session,
        "reuse_session": bool(dcfg.reuse_session),
        "tpu": dcfg.tpu,
        "device": dcfg.device,
        "accelerator_kind": "tpu" if all(s.is_tpu for s in schedule[0]) else "gpu",
        "colab_new_preview": [s.colab_new_args(dcfg.session) for s in schedule[0]],
        "snipe_schedule": [[s.raw for s in rnd] for rnd in schedule],
        "round1_has_l4": any(s.gpu == "L4" for s in schedule[0]),
        "execution_mode": "foreground_timeout_0",
        "heartbeat_interval_s": float(dcfg.heartbeat_interval_s),
        "stop_on_done": bool(dcfg.stop_on_done),
        "stop_on_exception": False,  # HARD INVARIANT: never kill warm VM on Python exception
        "hooks_580": {
            "use_qk_norm": bool(dcfg.use_qk_norm),
            "drop_ratio": float(dcfg.drop_ratio),
            "use_block_attnres": bool(dcfg.use_block_attnres),
            "loop_upper_repeats": int(dcfg.loop_upper_repeats),
        },
        "stage2_pack": {
            "hf_stage2_pack_prefix": dcfg.hf_stage2_pack_prefix,
            "surgical_npz_hf_path": dcfg.surgical_npz_hf_path,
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

    run_id = uuid.uuid4().hex[:12]
    plan["run_id"] = run_id
    completed_cleanly = False
    try:
        with tempfile.TemporaryDirectory(prefix="w3_train_stage_") as td:
            upload_train_payload(
                resolved_cfg,
                dcfg,
                Path(td),
                run_id=run_id,
                colab_fn=colab_fn,
                exec_fn=exec_fn,
                repo_root=repo_root,
            )

        fg_code = _build_foreground_exec_code(heartbeat_s=dcfg.heartbeat_interval_s, run_id=run_id)
        reattach_code = _build_reattach_exec_code(heartbeat_s=dcfg.heartbeat_interval_s, run_id=run_id)
        cur_exec_code = fg_code
        while True:
            if foreground_exec_fn is not None:
                out = foreground_exec_fn(resolved_cfg, dcfg.session, cur_exec_code)
            elif exec_fn is not _exec_retry:
                out = exec_fn(resolved_cfg, dcfg.session, cur_exec_code, timeout=0)
            else:
                out = _colab_exec_foreground_stream(
                    resolved_cfg,
                    dcfg.session,
                    cur_exec_code,
                    log_prefix=dcfg.session,
                    reattach_code=reattach_code,
                    max_reconnects=max(0, int(dcfg.max_stream_reconnects)),
                    sleep_fn=sleep_fn,
                )
            if "STATUS::OK" in out:
                completed_cleanly = True
                break
            if "STATUS::FAILED" in out or "DEAD_NO_STATUS::" in out:
                raise RuntimeError(f"Remote training worker failed (VM kept warm for inspection): {out.strip()[-800:]}")
            if "ALIVE::" in out:
                cur_exec_code = reattach_code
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
    p = argparse.ArgumentParser(description="Wave 3 Colab high-MFU encoder_v2_base training launcher (#550 / #596)")
    p.add_argument("--version", choices=("v2.1", "v2.2", "v21", "v22"), default="v2.1")
    p.add_argument("--session", default=None)
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--gpus", default=",".join(DEFAULT_SNIPE_GPUS))
    p.add_argument("--tpu", choices=("V6E1", "V5E1", "v6e1", "v5e1"), default=None)
    p.add_argument(
        "--accelerator",
        default=None,
        help="Shorthand accelerator override (e.g. V6E1, V5E1, G4, A100:HM, H100); TPU tokens set --tpu",
    )
    p.add_argument("--device", choices=("auto", "cuda", "tpu", "xla", "cpu"), default="auto")
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--snipe-rounds", type=int, default=DEFAULT_SNIPE_ROUNDS)
    p.add_argument("--allow-l4-after-rounds", type=int, default=0)
    p.add_argument("--stop-on-done", action="store_true")
    p.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-teachers-prefix", default="wave3_v2_teachers")
    p.add_argument("--hf-ckpt-prefix", default=None)
    p.add_argument("--stage2-pack-prefix", default="phase7_v12/local_pack")
    p.add_argument("--surgical-npz-hf-path", default="wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz")
    # Modular `#580` config hooks
    p.add_argument("--use-qk-norm", dest="use_qk_norm", action="store_true", default=True)
    p.add_argument("--no-qk-norm", dest="use_qk_norm", action="store_false")
    p.add_argument("--drop-ratio", type=float, default=0.60)
    p.add_argument("--use-block-attnres", action="store_true", default=False)
    p.add_argument("--loop-upper-repeats", type=int, default=1)
    # High-MFU training knobs
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--steps-stage1", type=int, default=20_000)
    p.add_argument("--steps-stage2", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--unmasked-tail-frac", type=float, default=None)
    p.add_argument("--use-fp8", action="store_true", default=False)
    p.add_argument("--stage2-frozen-cache", dest="stage2_frozen_cache", action="store_true", default=None)
    p.add_argument("--no-stage2-frozen-cache", dest="stage2_frozen_cache", action="store_false")
    p.add_argument("--stage2-val-frac", type=float, default=None)
    p.add_argument("--stage2-lr-schedule", choices=("wsd", "cosine"), default=None)
    p.add_argument("--no-stage2-ema-init", dest="stage2_ema_init", action="store_false", default=True)
    p.add_argument("--stage2-artist-pair-prob", type=float, default=None)
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=40.0)
    p.add_argument("--ckpt-every-steps", type=int, default=1000)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--ram-slab-mode", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--ram-slab-k", type=int, default=6)
    p.add_argument("--ram-slab-active", type=int, default=3)
    p.add_argument("--ram-slab-swap-steps", type=int, default=1000)
    p.add_argument("--grad-checkpoint", action="store_true", default=False)
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--heartbeat-s", type=float, default=HEARTBEAT_INTERVAL_S)
    p.add_argument("--max-stream-reconnects", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    ver = _normalize_version(args.version)
    base = TrainColabConfig.v22_defaults() if ver == "v2.2" else TrainColabConfig()
    gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    tpu_val = args.tpu.upper() if args.tpu else None
    if args.accelerator:
        acc_spec = AcceleratorSpec.parse(args.accelerator)
        if acc_spec.is_tpu:
            tpu_val = acc_spec.gpu
        else:
            gpus = (acc_spec.raw,)
    dcfg = TrainColabConfig(
        version=ver,
        session=args.session if args.session is not None else base.session,
        reuse_session=args.reuse_session,
        snipe_gpus=gpus,
        tpu=tpu_val,
        device=args.device,
        grad_accum=args.grad_accum,
        snipe_rounds=args.snipe_rounds,
        allow_l4_after_rounds=args.allow_l4_after_rounds,
        stop_on_done=args.stop_on_done,
        stage=args.stage,
        hf_repo=args.hf_repo,
        hf_teachers_prefix=args.hf_teachers_prefix,
        hf_ckpt_prefix=args.hf_ckpt_prefix if args.hf_ckpt_prefix is not None else base.hf_ckpt_prefix,
        hf_stage2_pack_prefix=args.stage2_pack_prefix,
        surgical_npz_hf_path=args.surgical_npz_hf_path,
        use_qk_norm=args.use_qk_norm,
        drop_ratio=args.drop_ratio,
        use_block_attnres=args.use_block_attnres,
        loop_upper_repeats=args.loop_upper_repeats,
        batch_size=args.batch_size if args.batch_size is not None else base.batch_size,
        steps_stage1=args.steps_stage1,
        steps_stage2=args.steps_stage2 if args.steps_stage2 is not None else base.steps_stage2,
        warmup_steps=args.warmup_steps,
        unmasked_tail_frac=(
            args.unmasked_tail_frac if args.unmasked_tail_frac is not None else base.unmasked_tail_frac
        ),
        use_fp8=args.use_fp8,
        stage2_frozen_cache=args.stage2_frozen_cache if args.stage2_frozen_cache is not None else base.stage2_frozen_cache,
        stage2_val_frac=args.stage2_val_frac if args.stage2_val_frac is not None else base.stage2_val_frac,
        stage2_lr_schedule=args.stage2_lr_schedule if args.stage2_lr_schedule is not None else base.stage2_lr_schedule,
        stage2_ema_init=bool(args.stage2_ema_init),
        stage2_artist_pair_prob=(
            args.stage2_artist_pair_prob if args.stage2_artist_pair_prob is not None else base.stage2_artist_pair_prob
        ),
        preflight_seconds=args.preflight_seconds,
        min_mfu_pct=args.min_mfu_pct,
        ckpt_every_steps=args.ckpt_every_steps,
        resume_from=args.resume_from,
        ram_slab_mode=args.ram_slab_mode,
        ram_slab_k=args.ram_slab_k,
        ram_slab_active=args.ram_slab_active,
        ram_slab_swap_steps=args.ram_slab_swap_steps,
        grad_checkpoint=bool(args.grad_checkpoint),
        skip_bootstrap=args.skip_bootstrap,
        heartbeat_interval_s=args.heartbeat_s,
        max_stream_reconnects=args.max_stream_reconnects,
    )
    res = run_train_colab(dcfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
