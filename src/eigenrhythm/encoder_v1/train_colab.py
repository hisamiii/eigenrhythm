"""Resumable Colab A100/H100 Training Driver for EigenRhythmEncoderV1 (Stage 1 & Stage 2).

Hard safety invariants (matching `colab_v2.py` & `colab_bulk.py`):
  - ONLY requests accelerators from `ALLOWED_GPUS = ("A100", "H100", "G4")` (NEVER T4).
  - ONLY stops our own explicitly named session (e.g. `eigenrhythm-p7`) via
    `stop_named_colab_session(cfg, sess)` inside `finally:` — NEVER `colab stop --all`,
    NEVER touches unnamed `[?]` or foreign sessions on a shared account!
  - Atomic periodic checkpointing downloaded locally and verified finite so VM preemption never
    loses training progress.
  - Zero Colab subprocesses are invoked at import time or during `build_colab_train_plan(...)` /
    `generate_remote_train_script(...)` dry-runs.
"""

from __future__ import annotations

import json
import logging
import shlex
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.config import Config

log = logging.getLogger(__name__)

ALLOWED_GPUS = ("A100", "H100", "G4")


@dataclass
class ColabTrainConfig:
    stage: str = "stage1"                 # "stage1" (AM-RADIO distill) or "stage2" (SigLIP CF)
    tier: str = "base"                    # "base" (~115M) or "nano" (~18M)
    session: str = "eigenrhythm-p7"
    gpus: tuple[str, ...] = ALLOWED_GPUS
    batch_size: int = 32
    grad_accum: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.05
    max_steps: int = 20_000
    warmup_steps: int = 1_000
    ckpt_every: int = 500
    amp: str = "bf16"
    max_hours: float = 6.0
    seed: int = 7
    resume_ckpt: str | None = None
    anchor_ckpt: str | None = None        # Stage 1 checkpoint used as frozen acoustic anchor in Stage 2
    anchor_weight: float = 1.0
    svd_weight: float = 0.25
    shard_glob: str = "shard_*.tar"

    def validate(self) -> None:
        if self.stage not in ("stage1", "stage2"):
            raise ValueError(f"Unsupported stage {self.stage!r}; expected 'stage1' or 'stage2'")
        if self.tier not in ("base", "nano"):
            raise ValueError(f"Unsupported tier {self.tier!r}; expected 'base' or 'nano'")
        sess = (self.session or "").strip()
        if not sess or sess.startswith("-") or sess == "--all":
            raise ValueError(f"Invalid Colab session name: {self.session!r}")
        for g in self.gpus:
            if g not in ALLOWED_GPUS:
                raise ValueError(f"Disallowed GPU {g!r}; allowed={ALLOWED_GPUS}")
        if self.stage == "stage2" and not self.anchor_ckpt:
            log.warning("Stage 2 configured without anchor_ckpt; acoustic anchor will self-copy initial weights")


def verify_checkpoint_finite(ckpt_path: str | Path) -> dict:
    """Validate downloaded PyTorch checkpoint is loadable and all floating tensors are finite."""
    p = Path(ckpt_path)
    if not p.exists() or p.stat().st_size == 0:
        raise RuntimeError(f"checkpoint missing or empty: {p}")
    state = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "model" not in state:
        raise RuntimeError(f"checkpoint missing 'model' state_dict: {p}")
    n_tensors = 0
    for name, tensor in state["model"].items():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"non-finite tensor {name!r} in checkpoint {p}")
            n_tensors += 1
    return {
        "ok": True,
        "step": int(state.get("step", 0)),
        "stage": state.get("stage"),
        "tier": state.get("tier"),
        "n_tensors": n_tensors,
        "size_mb": round(p.stat().st_size / (1024.0 ** 2), 2),
    }


def generate_remote_train_script(tcfg: ColabTrainConfig) -> str:
    """Generate self-contained remote Python training entrypoint for Colab A100/H100 execution."""
    tcfg.validate()
    cfg_json = json.dumps(asdict(tcfg), indent=2)
    return f'''#!/usr/bin/env python3
"""Auto-generated remote Colab training worker for EigenRhythmEncoderV1 ({tcfg.stage}/{tcfg.tier})."""
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "{REMOTE}/src")
from eigenrhythm.encoder_v1.augs import DomainInvarianceAugmentor
from eigenrhythm.encoder_v1.datasets import ShardedTarDistillDataset
from eigenrhythm.encoder_v1.distill import AMRadioMultiTeacherLoss, Stage2SigLIPTasteLoss
from eigenrhythm.encoder_v1.model import build_encoder_v1

CFG = json.loads("""{cfg_json}""")
WORK = Path("{REMOTE}")
CKPT_DIR = WORK / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def save_ckpt_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(".tmp_" + path.name)
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main() -> None:
    torch.manual_seed(int(CFG["seed"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if CFG["amp"] == "bf16" else torch.float16
    use_amp = device == "cuda" and CFG["amp"] in ("bf16", "fp16")
    print(f"[p7] device={{device}} stage={{CFG['stage']}} tier={{CFG['tier']}} amp={{CFG['amp']}}", flush=True)

    model = build_encoder_v1(CFG["tier"], with_teacher_heads=True).to(device)
    start_step = 0

    resume_p = WORK / "resume.pt"
    if resume_p.exists():
        st = torch.load(resume_p, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"], strict=False)
        start_step = int(st.get("step", 0))
        print(f"[p7] resumed from step={{start_step}}", flush=True)

    anchor_model = None
    if CFG["stage"] == "stage1":
        criterion = AMRadioMultiTeacherLoss(use_uncertainty_weighting=True).to(device)
    else:
        criterion = Stage2SigLIPTasteLoss(
            anchor_weight=float(CFG["anchor_weight"]),
            svd_weight=float(CFG["svd_weight"]),
        ).to(device)
        anchor_model = build_encoder_v1(CFG["tier"], with_teacher_heads=False).to(device)
        anchor_p = WORK / "anchor.pt"
        if anchor_p.exists():
            ast = torch.load(anchor_p, map_location="cpu", weights_only=True)
            anchor_model.load_state_dict(ast["model"], strict=False)
        else:
            anchor_model.load_state_dict(model.state_dict(), strict=False)
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)

    params = list(model.parameters()) + list(criterion.parameters())
    opt = torch.optim.AdamW(params, lr=float(CFG["lr"]), weight_decay=float(CFG["weight_decay"]))

    def lr_lambda(step: int) -> float:
        warm = max(1, int(CFG["warmup_steps"]))
        total = max(warm + 1, int(CFG["max_steps"]))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, float(step - warm) / float(total - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    shards = sorted(glob.glob(str(WORK / "shards" / CFG["shard_glob"])))
    if not shards:
        raise RuntimeError(f"No shards found under {{WORK / 'shards'}} matching {{CFG['shard_glob']}}")

    aug = DomainInvarianceAugmentor(seed=int(CFG["seed"]))
    ds = ShardedTarDistillDataset(shards, augmentor=aug, random_crop=True)
    loader = DataLoader(ds, batch_size=int(CFG["batch_size"]), num_workers=2)

    step = start_step
    accum = max(1, int(CFG["grad_accum"]))
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    while step < int(CFG["max_steps"]):
        for batch in loader:
            audio = batch["audio"].to(device, non_blocking=True)
            teachers = {{k: v.to(device, non_blocking=True) for k, v in batch.get("teachers", {{}}).items()}}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(audio, return_teacher=True)
                if CFG["stage"] == "stage1":
                    loss, metrics = criterion(out, teachers)
                else:
                    # Pair adjacent batch halves in streaming Stage 2 mode when explicit pairs aren't unpacked
                    half = audio.shape[0] // 2
                    if half < 1:
                        continue
                    oa = {{k: v[:half] for k, v in out.items()}}
                    ob = {{k: v[half : 2 * half] for k, v in out.items()}}
                    anchor_a = anchor_b = None
                    if anchor_model is not None:
                        with torch.no_grad():
                            a_out = anchor_model(audio[: 2 * half], return_teacher=False)
                            anchor_a = {{k: v[:half] for k, v in a_out.items()}}
                            anchor_b = {{k: v[half : 2 * half] for k, v in a_out.items()}}
                    loss, metrics = criterion(oa, ob, anchor_a=anchor_a, anchor_b=anchor_b)
            (loss / accum).backward()
            if (step + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == int(CFG["max_steps"]):
                dt = time.time() - t0
                print(f"[p7] step={{step}}/{{CFG['max_steps']}} loss={{metrics['loss_total']:.4f}} dt={{dt:.1f}}s", flush=True)
            if step % int(CFG["ckpt_every"]) == 0 or step == int(CFG["max_steps"]):
                ck_p = CKPT_DIR / f"ckpt_{{CFG['stage']}}_{{CFG['tier']}}_step_{{step:06d}}.pt"
                save_ckpt_atomic(ck_p, {{
                    "step": step,
                    "stage": CFG["stage"],
                    "tier": CFG["tier"],
                    "cfg": model.cfg.to_dict(),
                    "model": {{k: v.cpu() for k, v in model.state_dict().items()}},
                    "metrics": metrics,
                }})
                print(f"[p7] saved {{ck_p.name}}", flush=True)
            if step >= int(CFG["max_steps"]):
                break

    (WORK / "status").write_text("OK\\n")
    print("[p7] DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def build_colab_train_plan(
    tcfg: ColabTrainConfig,
    shard_dir: str | Path,
    local_ckpt_dir: str | Path,
) -> dict:
    """Inspect shards & local checkpoints to construct a resumable Colab plan (ZERO Colab calls)."""
    tcfg.validate()
    sdir = Path(shard_dir)
    cdir = Path(local_ckpt_dir)
    shards = sorted(sdir.glob(tcfg.shard_glob)) if sdir.exists() else []
    ckpts = sorted(cdir.glob(f"ckpt_{tcfg.stage}_{tcfg.tier}_step_*.pt")) if cdir.exists() else []
    latest_ckpt = str(ckpts[-1]) if ckpts else tcfg.resume_ckpt
    return {
        "stage": tcfg.stage,
        "tier": tcfg.tier,
        "session": tcfg.session,
        "allowed_gpus": list(tcfg.gpus),
        "n_shards": len(shards),
        "total_shard_mb": round(sum(p.stat().st_size for p in shards) / (1024.0 ** 2), 2),
        "resume_ckpt": latest_ckpt,
        "cleanup_policy": f"stop_named_colab_session(cfg, {tcfg.session!r}) only (never --all)",
    }


def run_colab_encoder_train(
    cfg: Config,
    tcfg: ColabTrainConfig,
    shard_dir: str | Path,
    local_ckpt_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict:
    """Launch resumable Stage 1 or Stage 2 training on Colab A100/H100 with strict named-session cleanup.

    IMPORTANT: Never runs `--all` on stop; always cleans up ONLY `tcfg.session` in `finally:`.
    Set `dry_run=True` to inspect the validated plan and remote script without touching Colab.
    """
    plan = build_colab_train_plan(tcfg, shard_dir, local_ckpt_dir)
    script_src = generate_remote_train_script(tcfg)
    if dry_run:
        return {"dry_run": True, "plan": plan, "script_bytes": len(script_src.encode("utf-8"))}

    if plan["n_shards"] == 0:
        raise RuntimeError(f"No training shards found in {shard_dir} matching {tcfg.shard_glob!r}")

    sess = tcfg.session
    cdir = Path(local_ckpt_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    stage_dir = cdir / ".stage_upload"
    stage_dir.mkdir(parents=True, exist_ok=True)
    worker_py = stage_dir / "train_worker.py"
    worker_py.write_text(script_src)

    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {"plan": plan, "downloaded_ckpts": []}

    # Allocate named session on allowed GPUs only (A100 / H100 / G4)
    gpu_used = None
    last_err = None
    for gpu in tcfg.gpus:
        try:
            _colab(cfg, "new", "-s", sess, "--gpu", gpu, timeout=300)
            gpu_used = gpu
            break
        except RuntimeError as e:
            last_err = e
            log.warning("GPU %s unavailable for session %s: %s", gpu, sess, str(e)[-180:])
    if gpu_used is None:
        raise RuntimeError(f"Could not allocate any allowed GPU {tcfg.gpus}: {last_err}")
    result["gpu"] = gpu_used

    try:
        _exec_retry(
            cfg,
            sess,
            f"import os; os.makedirs('{REMOTE}/shards', exist_ok=True); "
            f"os.makedirs('{REMOTE}/src/eigenrhythm/encoder_v1', exist_ok=True); print('READY')",
        )
        # Upload encoder_v1 package & worker script
        pkg_dir = Path(__file__).resolve().parent
        for pyf in sorted(pkg_dir.glob("*.py")):
            _colab(cfg, "upload", "-s", sess, str(pyf), f"{REMOTE}/src/eigenrhythm/encoder_v1/{pyf.name}")
        _colab(cfg, "upload", "-s", sess, str(worker_py), f"{REMOTE}/train_worker.py")

        if plan["resume_ckpt"] and Path(plan["resume_ckpt"]).exists():
            _colab(cfg, "upload", "-s", sess, plan["resume_ckpt"], f"{REMOTE}/resume.pt")
        if tcfg.anchor_ckpt and Path(tcfg.anchor_ckpt).exists():
            _colab(cfg, "upload", "-s", sess, tcfg.anchor_ckpt, f"{REMOTE}/anchor.pt")

        for sp in sorted(Path(shard_dir).glob(tcfg.shard_glob)):
            _colab(cfg, "upload", "-s", sess, str(sp), f"{REMOTE}/shards/{sp.name}")

        # Launch training in background on remote VM so log/checkpoint sync runs continuously
        launch_cmd = (
            f"import subprocess; "
            f"subprocess.Popen(['python3', '{REMOTE}/train_worker.py'], "
            f"stdout=open('{REMOTE}/log.txt', 'w'), stderr=subprocess.STDOUT)"
        )
        _exec_retry(cfg, sess, launch_cmd)

        downloaded: set[str] = set()
        logf = stage_dir / "remote_log.txt"

        def _sync_ckpts() -> None:
            listing = _colab(cfg, "ls", "-s", sess, f"{REMOTE}/ckpts", check=False, timeout=120)
            for fname in listing.split():
                if not fname.endswith(".pt") or fname.startswith(".tmp_") or fname in downloaded:
                    continue
                dst = cdir / fname
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/ckpts/{fname}", str(dst), timeout=600)
                info = verify_checkpoint_finite(dst)
                downloaded.add(fname)
                result["downloaded_ckpts"].append({"file": fname, **info})
                log.info("downloaded & verified %s (step=%d, %.1f MB)", fname, info["step"], info["size_mb"])

        while True:
            time.sleep(25)
            _sync_ckpts()
            _colab(cfg, "download", "-s", sess, f"{REMOTE}/log.txt", str(logf), check=False, timeout=120)
            listing = _colab(cfg, "ls", "-s", sess, REMOTE, check=False, timeout=120)
            if "status" in listing.split():
                st_p = stage_dir / "status"
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/status", str(st_p), timeout=120)
                _sync_ckpts()
                st_txt = st_p.read_text().strip()
                if st_txt != "OK":
                    raise RuntimeError(f"remote training exited with status={st_txt!r}")
                break
            if time.time() - t0 > tcfg.max_hours * 3600:
                raise TimeoutError(f"colab training exceeded {tcfg.max_hours:.1f} h")
    finally:
        # Strictly stop ONLY our explicitly named session (NEVER `--all`!)
        sessions_out, bal1, active = stop_named_colab_session(cfg, sess)
        result.update({
            "wall_seconds": round(time.time() - t0),
            "sessions_after": sessions_out.strip()[-200:],
            "active_assignments_after": active,
            "cu_before": bal0,
            "cu_after": bal1,
            "cu_spent": round(bal0 - bal1, 2) if bal0 is not None and bal1 is not None else None,
        })
        (cdir / f"colab_train_{tcfg.stage}_{tcfg.tier}.json").write_text(json.dumps(result, indent=2))
        log.info("stopped named session %s cleanly (cmd=%s)", sess, shlex.quote(sess))
    return result
