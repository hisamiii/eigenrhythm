#!/usr/bin/env python3
"""Colab GPU Orchestrator for Phase 9 (`#581`) Raw-Embedding Cross-Attention User-Taste Transformer.

HARD SAFETY INVARIANTS (aligned with `scripts/train_encoder_v2_colab.py` & `AGENTS.md`):
  1. **Multi-round snipe priority**: `("G4", "A100:HM", "A100", "H100")` ONLY in round 1+.
     - `L4` is STRICTLY FORBIDDEN in round 1 (disabled in all rounds by default unless
       explicitly opted in via `--allow-l4-after-rounds >= 2`).
     - `T4` is ALWAYS FORBIDDEN.
  2. **Shared Colab hygiene**: NEVER calls `colab stop --all`, NEVER touches `[?]` sessions.
  3. **Warm-VM preservation on exception**: `finally:` NEVER kills a warm VM on a Python,
     pre-flight gate, or network exception (`stop_on_exception=False` invariant; `stop_on_done=False`
     default, only stops named `-s <session>` if `completed_cleanly and stop_on_done`).
  4. **30s fail-closed MFU / NaN / resume / zero-leakage preflight gate**: passes
     `--preflight-seconds` and `--min-mfu-pct` to `python3 -m eigenrhythm.taste_xfmr.train`.
  5. **Secret hygiene**: uploads `HF_TOKEN` via `0600` file (read via `cat`, never printed or
     passed in command arguments).
  6. **0-CU `--dry-run`**: returns full validated snipe + model + preflight + launch script plan
     with ZERO Colab CLI calls.
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import tempfile
import time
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
from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, UserTasteTransformer
from eigenrhythm.taste_xfmr.train import (
    DEFAULT_P9_HF_CKPT_PREFIX,
    validate_p9_hf_ckpt_prefix,
)
from scripts.extract_w3_teachers_colab import (
    DEFAULT_SNIPE_GPUS,
    DEFAULT_SNIPE_ROUNDS,
    HEARTBEAT_INTERVAL_S,
    MAX_HEARTBEAT_INTERVAL_S,
    _REPO_ROOT,
    _build_foreground_exec_code,
    _colab_exec_foreground_stream,
    build_w3_payload_tarball,
    resolve_hf_token_file,
    snipe_colab_gpu,
    validate_snipe_plan,
)

log = logging.getLogger("train_taste_xfmr_colab")

TASTE_PIP_DEPS: tuple[str, ...] = (
    "huggingface_hub",
    "scipy",
)


@dataclass
class TasteColabConfig:
    session: str = "eigenrhythm-p9-taste-xfmr"
    reuse_session: bool = False
    snipe_gpus: tuple[str, ...] = DEFAULT_SNIPE_GPUS
    snipe_rounds: int = DEFAULT_SNIPE_ROUNDS
    allow_l4_after_rounds: int = 0
    stop_on_done: bool = False  # HARD INVARIANT: never kill warm VM on error
    preset: str = "base"  # "tiny", "small" (~10.9M), "base" (~10.9M), "medium" (~25.4M), "large" (~47.5M)
    v22_all_heads: bool = True
    cf_mode: str = "s1_cf"  # "s1_cf" or "0pct_cf"
    cf_dropout_prob: float = 0.25
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_shards_prefix: str = "phase9_taste_shards"
    hf_ckpt_prefix: str = DEFAULT_P9_HF_CKPT_PREFIX
    shard_dir: str = f"{REMOTE}/p9_taste_shards"
    catalog_audio_path: str = f"{REMOTE}/p9_taste_shards/catalog_audio.npz"
    work_dir: str = f"{REMOTE}/p9_taste_work"
    # High-MFU zero-sync compiled training knobs
    batch_size: int = 256
    hist_len: int = 64
    n_candidates: int = 128
    steps: int = 20_000
    warmup_steps: int = 500
    lr: float = 6e-4
    ema_decay: float = 0.999
    use_compile: bool = True
    compile_mode: str = "default"
    eval_every: int = 500
    ckpt_every: int = 1_000
    push_hf: bool = True
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 35.0
    resume_from: str | None = None
    skip_bootstrap: bool = False
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S
    # Flag-gated Phase 3b offline discovery-RL / DPO (OFF by default in SFT)
    enable_dpo: bool = False
    dpo_steps: int = 2_000
    dpo_lr: float = 1e-4
    dpo_beta: float = 0.10
    dpo_kl_weight: float = 0.10
    dpo_novelty_alpha: float = 0.50

    def __post_init__(self) -> None:
        self.hf_ckpt_prefix = validate_p9_hf_ckpt_prefix(self.hf_ckpt_prefix)
        if self.cf_mode not in ("s1_cf", "0pct_cf"):
            raise ValueError(f"cf_mode must be 's1_cf' or '0pct_cf', got {self.cf_mode!r}")


def build_remote_taste_launch_script(dcfg: TasteColabConfig) -> str:
    """Build POSIX/bash remote launch script targeting `scripts/p9_tastexfmr_worker.py` with HF sync & 0600 token."""
    clean_prefix = validate_p9_hf_ckpt_prefix(dcfg.hf_ckpt_prefix)
    deps = " ".join(TASTE_PIP_DEPS)
    boot_block = "" if dcfg.skip_bootstrap else f"pip install -q --no-input {deps}\n"
    resume_arg = f"  --resume-from {shlex.quote(dcfg.resume_from)} \\\n" if dcfg.resume_from else ""
    shard_arg = f"  --shard-dir {shlex.quote(dcfg.shard_dir)} \\\n" if dcfg.shard_dir else ""
    cat_arg = f"  --catalog-audio-path {shlex.quote(dcfg.catalog_audio_path)} \\\n" if dcfg.catalog_audio_path else ""
    push_flag = "  --push-hf \\\n" if dcfg.push_hf else ""
    heads_flag = "  --v22-all-heads \\\n" if dcfg.v22_all_heads else "  --no-v22-all-heads \\\n"
    compile_flag = (
        f"  --use-compile \\\n  --compile-mode {shlex.quote(dcfg.compile_mode)} \\\n"
        if dcfg.use_compile
        else "  --no-compile \\\n"
    )
    dpo_block = ""
    if dcfg.enable_dpo:
        dpo_block = (
            "  --enable-dpo \\\n"
            f"  --dpo-steps {int(dcfg.dpo_steps)} \\\n"
            f"  --dpo-lr {float(dcfg.dpo_lr)} \\\n"
            f"  --dpo-beta {float(dcfg.dpo_beta)} \\\n"
            f"  --dpo-kl-weight {float(dcfg.dpo_kl_weight)} \\\n"
            f"  --dpo-novelty-alpha {float(dcfg.dpo_novelty_alpha)} \\\n"
        )
    shard_sync_block = ""
    if dcfg.hf_shards_prefix and dcfg.shard_dir:
        prefix_clean = dcfg.hf_shards_prefix.strip("/")
        shard_sync_block = f"""SHARD_DIR={shlex.quote(dcfg.shard_dir)}
if [[ ! -f "$SHARD_DIR/manifest.json" ]]; then
  mkdir -p "$SHARD_DIR"
  HF_SHARD_STAGE="{REMOTE}/_hf_shard_stage"
  mkdir -p "$HF_SHARD_STAGE"
  python3 - <<'PY_HF_SYNC'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id = {dcfg.hf_repo!r}
prefix = {prefix_clean!r}
stage = Path("{REMOTE}/_hf_shard_stage")
target = Path({dcfg.shard_dir!r})
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    allow_patterns=[f"{{prefix}}/*", f"{{prefix}}/**"],
    local_dir=str(stage),
    token=token,
)
src_dir = stage / prefix
if not src_dir.is_dir():
    raise FileNotFoundError(f"Downloaded HF prefix missing: {{src_dir}}")
for item in src_dir.iterdir():
    dst = target / item.name
    if dst.exists():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    shutil.move(str(item), str(dst))
PY_HF_SYNC
fi
test -f "$SHARD_DIR/manifest.json" || {{ echo "ERROR: missing $SHARD_DIR/manifest.json after HF sync" >&2; exit 2; }}
"""
    return f"""#!/usr/bin/env bash
set -euo pipefail
STATUS_FILE="{REMOTE}/p9_taste_status"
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
export PYTHONPATH="{REMOTE}/src:{REMOTE}:${{PYTHONPATH:-}}"
cd "{REMOTE}"
{boot_block}{shard_sync_block}python3 -u "{REMOTE}/scripts/p9_tastexfmr_worker.py" \\
  --preset {shlex.quote(dcfg.preset)} \\
{heads_flag}  --cf-mode {shlex.quote(dcfg.cf_mode)} \\
  --cf-dropout-prob {float(dcfg.cf_dropout_prob)} \\
{shard_arg}{cat_arg}  --work-dir {shlex.quote(dcfg.work_dir)} \\
  --batch-size {int(dcfg.batch_size)} \\
  --hist-len {int(dcfg.hist_len)} \\
  --n-candidates {int(dcfg.n_candidates)} \\
  --steps {int(dcfg.steps)} \\
  --warmup-steps {int(dcfg.warmup_steps)} \\
  --lr {float(dcfg.lr)} \\
  --ema-decay {float(dcfg.ema_decay)} \\
{compile_flag}  --eval-every {int(dcfg.eval_every)} \\
  --ckpt-every {int(dcfg.ckpt_every)} \\
  --preflight-seconds {float(dcfg.preflight_seconds)} \\
  --min-mfu-pct {float(dcfg.min_mfu_pct)} \\
  --hf-repo {shlex.quote(dcfg.hf_repo)} \\
  --hf-ckpt-prefix {shlex.quote(clean_prefix)} \\
{push_flag}{dpo_block}{resume_arg}  --device cuda
echo "OK" > "$STATUS_FILE"
"""


def upload_taste_payload(
    cfg: Config,
    dcfg: TasteColabConfig,
    stage_dir: Path,
    *,
    colab_fn: Callable[..., str] = _colab,
    exec_fn: Callable[..., str] = _exec_retry,
    repo_root: Path = _REPO_ROOT,
) -> Path:
    """Pack and upload `src/eigenrhythm`, `scripts/p9_tastexfmr_worker.py`, launch script, and `0600` `.hf_token`."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    tar_local = build_w3_payload_tarball(
        stage_dir / "p9_taste_payload.tar.gz",
        script_names=("p9_tastexfmr_worker.py", "pack_taste_sequences.py"),
        repo_root=repo_root,
    )
    launcher_local = stage_dir / "launch_p9_taste.sh"
    launcher_local.write_text(build_remote_taste_launch_script(dcfg), encoding="utf-8")

    colab_fn(cfg, "upload", "-s", dcfg.session, str(tar_local), f"{REMOTE}/p9_taste_payload.tar.gz", timeout=300)
    colab_fn(cfg, "upload", "-s", dcfg.session, str(launcher_local), f"{REMOTE}/launch_p9_taste.sh", timeout=120)

    tok_src = resolve_hf_token_file(cfg, stage_dir)
    if tok_src is not None:
        colab_fn(cfg, "upload", "-s", dcfg.session, str(tok_src), f"{REMOTE}/.hf_token", timeout=120)

    unpack_code = (
        "import os, pathlib, sys, tarfile\n"
        f"pathlib.Path('{REMOTE}/scripts').mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open('{REMOTE}/p9_taste_payload.tar.gz', 'r:gz') as tf:\n"
        f"    tf.extractall('{REMOTE}')\n"
        f"if os.path.isfile('{REMOTE}/.hf_token'):\n"
        f"    os.chmod('{REMOTE}/.hf_token', 0o600)\n"
        f"sys.path.insert(0, '{REMOTE}/src')\n"
        f"sys.path.insert(0, '{REMOTE}')\n"
        "import eigenrhythm.taste_xfmr.model as _m\n"
        "import eigenrhythm.taste_xfmr.train as _t\n"
        "import eigenrhythm.taste_xfmr.dpo as _d\n"
        "import scripts.p9_tastexfmr_worker as _w\n"
        "print('TASTE_PAYLOAD_OK', bool(_m), bool(_t), bool(_d), bool(_w))\n"
    )
    exec_fn(cfg, dcfg.session, unpack_code, timeout=180)
    return tar_local


def run_taste_train_colab(
    dcfg: TasteColabConfig,
    *,
    cfg: Config | None = None,
    dry_run: bool = False,
    colab_fn: Callable[..., str] = _colab,
    exec_fn: Callable[..., str] = _exec_retry,
    foreground_exec_fn: Callable[[Config, str, str], str] | None = None,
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
    dcfg.hf_ckpt_prefix = validate_p9_hf_ckpt_prefix(dcfg.hf_ckpt_prefix)
    schedule = validate_snipe_plan(
        dcfg.snipe_gpus,
        snipe_rounds=dcfg.snipe_rounds,
        allow_l4_after_rounds=dcfg.allow_l4_after_rounds,
    )
    include_cf = dcfg.cf_mode == "s1_cf"
    if dcfg.v22_all_heads:
        mcfg = TasteXfmrConfig.with_v22_heads(
            dcfg.preset,
            include_cf=include_cf,
            cf_dropout_prob=float(dcfg.cf_dropout_prob) if include_cf else 0.0,
        )
    else:
        mcfg = TasteXfmrConfig.from_preset(
            dcfg.preset,
            cf_dim=256 if include_cf else 0,
            cf_dropout_prob=float(dcfg.cf_dropout_prob) if include_cf else 0.0,
        )
    model_probe = UserTasteTransformer(mcfg)
    model_probe.assert_no_item_id_tables()
    n_params = model_probe.param_count()
    launch_script = build_remote_taste_launch_script(dcfg)

    plan = {
        "dry_run": bool(dry_run),
        "session": dcfg.session,
        "reuse_session": bool(dcfg.reuse_session),
        "preset": dcfg.preset,
        "v22_all_heads": bool(dcfg.v22_all_heads),
        "cf_mode": dcfg.cf_mode,
        "n_params": int(n_params),
        "zero_item_id_tables": True,
        "snipe_schedule": [[s.raw for s in rnd] for rnd in schedule],
        "round1_has_l4": any(s.gpu == "L4" for s in schedule[0]),
        "execution_mode": "foreground_timeout_0",
        "heartbeat_interval_s": float(dcfg.heartbeat_interval_s),
        "stop_on_done": bool(dcfg.stop_on_done),
        "stop_on_exception": False,  # HARD INVARIANT: never kill warm VM on error
        "hf_ckpt_prefix": dcfg.hf_ckpt_prefix,
        "enable_dpo": bool(dcfg.enable_dpo),
        "preflight": {
            "preflight_seconds": float(dcfg.preflight_seconds),
            "min_mfu_pct": float(dcfg.min_mfu_pct),
            "verify_zero_leakage": True,
            "verify_checkpoint_resume": True,
        },
        "config": asdict(dcfg),
        "launch_script": launch_script,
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
        with tempfile.TemporaryDirectory(prefix="p9_taste_stage_") as td:
            upload_taste_payload(
                resolved_cfg,
                dcfg,
                Path(td),
                colab_fn=colab_fn,
                exec_fn=exec_fn,
                repo_root=repo_root,
            )

        # HARD INVARIANT: foreground `colab exec -s <session> --timeout 0` with <=60s heartbeats
        fg_code = _build_foreground_exec_code(
            heartbeat_s=float(dcfg.heartbeat_interval_s),
            launcher_script=f"{REMOTE}/launch_p9_taste.sh",
            status_file=f"{REMOTE}/p9_taste_status",
            pid_file=f"{REMOTE}/p9_taste.pid",
            log_file=f"{REMOTE}/p9_taste.log",
        )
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
                raise RuntimeError(
                    f"Remote TasteXfmr worker failed (VM kept warm for inspection): {out.strip()[-800:]}"
                )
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
    p = argparse.ArgumentParser(description="Phase 9 Colab high-MFU User-Taste Transformer launcher (#581)")
    p.add_argument("--session", default="eigenrhythm-p9-taste-xfmr")
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--gpus", default=",".join(DEFAULT_SNIPE_GPUS))
    p.add_argument("--snipe-rounds", type=int, default=DEFAULT_SNIPE_ROUNDS)
    p.add_argument("--allow-l4-after-rounds", type=int, default=0)
    p.add_argument("--stop-on-done", action="store_true")
    p.add_argument("--preset", choices=("tiny", "small", "base", "medium", "large"), default="base")
    p.add_argument("--v22-all-heads", dest="v22_all_heads", action="store_true", default=True)
    p.add_argument("--no-v22-all-heads", dest="v22_all_heads", action="store_false")
    p.add_argument("--cf-mode", choices=("s1_cf", "0pct_cf"), default="s1_cf")
    p.add_argument("--cf-dropout-prob", type=float, default=0.25)
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-shards-prefix", default="phase9_taste_shards")
    p.add_argument("--hf-ckpt-prefix", default=DEFAULT_P9_HF_CKPT_PREFIX)
    p.add_argument("--shard-dir", default=f"{REMOTE}/p9_taste_shards")
    p.add_argument("--catalog-audio-path", default=f"{REMOTE}/p9_taste_shards/catalog_audio.npz")
    p.add_argument("--work-dir", default=f"{REMOTE}/p9_taste_work")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hist-len", type=int, default=64)
    p.add_argument("--n-candidates", type=int, default=128)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--use-compile", dest="use_compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--ckpt-every", type=int, default=1_000)
    p.add_argument("--no-push-hf", dest="push_hf", action="store_false", default=True)
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=35.0)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--heartbeat-interval-s", type=float, default=HEARTBEAT_INTERVAL_S)
    # Flag-gated Phase 3b offline discovery-RL / DPO
    p.add_argument("--enable-dpo", action="store_true", default=False)
    p.add_argument("--dpo-steps", type=int, default=2_000)
    p.add_argument("--dpo-lr", type=float, default=1e-4)
    p.add_argument("--dpo-beta", type=float, default=0.10)
    p.add_argument("--dpo-kl-weight", type=float, default=0.10)
    p.add_argument("--dpo-novelty-alpha", type=float, default=0.50)
    p.add_argument("--dry-run", action="store_true", help="Print validated plan (0 CU, 0 Colab CLI calls).")
    p.add_argument("--dump-launch-script", type=str, default=None, help="Optionally write remote bash script to path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    dcfg = TasteColabConfig(
        session=args.session,
        reuse_session=bool(args.reuse_session),
        snipe_gpus=tuple(g.strip() for g in args.gpus.split(",") if g.strip()),
        snipe_rounds=int(args.snipe_rounds),
        allow_l4_after_rounds=int(args.allow_l4_after_rounds),
        stop_on_done=bool(args.stop_on_done),
        preset=args.preset,
        v22_all_heads=bool(args.v22_all_heads),
        cf_mode=args.cf_mode,
        cf_dropout_prob=float(args.cf_dropout_prob),
        hf_repo=args.hf_repo,
        hf_shards_prefix=args.hf_shards_prefix,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
        shard_dir=args.shard_dir,
        catalog_audio_path=args.catalog_audio_path,
        work_dir=args.work_dir,
        batch_size=int(args.batch_size),
        hist_len=int(args.hist_len),
        n_candidates=int(args.n_candidates),
        steps=int(args.steps),
        warmup_steps=int(args.warmup_steps),
        lr=float(args.lr),
        ema_decay=float(args.ema_decay),
        use_compile=bool(args.use_compile),
        compile_mode=args.compile_mode,
        eval_every=int(args.eval_every),
        ckpt_every=int(args.ckpt_every),
        push_hf=bool(args.push_hf),
        preflight_seconds=float(args.preflight_seconds),
        min_mfu_pct=float(args.min_mfu_pct),
        resume_from=args.resume_from,
        skip_bootstrap=bool(args.skip_bootstrap),
        heartbeat_interval_s=float(args.heartbeat_interval_s),
        enable_dpo=bool(args.enable_dpo),
        dpo_steps=int(args.dpo_steps),
        dpo_lr=float(args.dpo_lr),
        dpo_beta=float(args.dpo_beta),
        dpo_kl_weight=float(args.dpo_kl_weight),
        dpo_novelty_alpha=float(args.dpo_novelty_alpha),
    )
    if args.dump_launch_script:
        Path(args.dump_launch_script).write_text(build_remote_taste_launch_script(dcfg), encoding="utf-8")
    plan = run_taste_train_colab(dcfg, dry_run=bool(args.dry_run))
    out = {k: v for k, v in plan.items() if k != "launch_script"}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
