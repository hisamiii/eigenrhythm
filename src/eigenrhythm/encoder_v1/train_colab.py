"""Resumable Colab Training Driver for EigenRhythmEncoderV1 v1.1 (Stage 1 & Stage 2).

Hard safety invariants:
  - ONLY requests accelerators from `ALLOWED_GPUS = ("H100", "G4", "A100", "V6E1")` in exact
    snipe priority order (STRICTLY NO `L4` and NO `T4` fallback!).
  - ONLY stops our own explicitly named session (e.g. `eigenrhythm-p7`) via
    `stop_named_colab_session(cfg, sess)` inside `finally:` — NEVER `colab stop --all`,
    NEVER touches unnamed `[?]` or foreign sessions on a shared account!
  - Uses `AdamW + WSD (Warmup-Stable-Decay) + ModelEMA` for anytime-interruptible checkpoints.
  - Supports fixed-shape batching (`drop_last=True`, static `chunk_samples`) for `V6E1` TPU
    XLA compilation readiness alongside CUDA BF16.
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
from eigenrhythm.encoder_v1.distill import build_adamw_param_groups  # noqa: F401

log = logging.getLogger(__name__)

# Exact priority sniping order: H100 -> G4 -> A100 -> V6E1 (ZERO L4/T4 fallback!)
ALLOWED_GPUS: tuple[str, ...] = ("H100", "G4", "A100", "V6E1")
FORBIDDEN_GPUS: tuple[str, ...] = ("L4", "T4")


@dataclass
class ColabTrainConfig:
    stage: str = "stage1"                 # "stage1" (AM-RADIO distill) or "stage2" (SigLIP + MRL CF)
    tier: str = "base"                    # "base" (~115M) or "nano" (~18M)
    session: str = "eigenrhythm-p7"
    gpus: tuple[str, ...] = ALLOWED_GPUS
    batch_size: int = 32
    grad_accum: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.05
    max_steps: int = 20_000
    warmup_steps: int = 1_000
    decay_frac: float = 0.15              # WSD final cosine decay fraction (anytime stable plateau before it)
    min_lr_ratio: float = 0.05
    ema_decay: float = 0.999              # Exponential Moving Average decay
    ckpt_every: int = 500
    amp: str = "bf16"
    fixed_batch_shape: bool = True        # drop_last=True + static chunk shape for V6E1 TPU XLA readiness
    max_hours: float = 6.0
    seed: int = 7
    resume_ckpt: str | None = None
    anchor_ckpt: str | None = None        # Stage 1 checkpoint used as frozen acoustic anchor in Stage 2
    anchor_weight: float = 1.0
    svd_weight: float = 0.25
    shard_glob: str = "shard_*.tar"
    stage2_pairs_path: str | None = None  # optional local stage2_pairs.json uploaded for Stage 2
    stage2_targets_npz: str | None = None  # optional local stage2_cf_targets.npz (FM-1 neg_pairs + SVD)

    def validate(self) -> None:
        if self.stage not in ("stage1", "stage2"):
            raise ValueError(f"Unsupported stage {self.stage!r}; expected 'stage1' or 'stage2'")
        if self.tier not in ("base", "nano"):
            raise ValueError(f"Unsupported tier {self.tier!r}; expected 'base' or 'nano'")
        sess = (self.session or "").strip()
        if not sess or sess.startswith("-") or sess == "--all":
            raise ValueError(f"Invalid Colab session name: {self.session!r}")
        if not self.gpus:
            raise ValueError("At least one accelerator must be specified in gpus")
        for g in self.gpus:
            gu = str(g).upper()
            if gu in FORBIDDEN_GPUS or g not in ALLOWED_GPUS:
                raise ValueError(
                    f"Disallowed accelerator {g!r}; allowed={ALLOWED_GPUS} (L4/T4 strictly forbidden)"
                )
        if not (0.0 < float(self.decay_frac) <= 0.5):
            raise ValueError(f"decay_frac must be in (0, 0.5], got {self.decay_frac}")
        if not (0.0 <= float(self.ema_decay) < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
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
        "has_ema": bool("ema" in state),
        "n_tensors": n_tensors,
        "size_mb": round(p.stat().st_size / (1024.0 ** 2), 2),
    }


def generate_remote_train_script(tcfg: ColabTrainConfig) -> str:
    """Generate self-contained remote Python training entrypoint for Colab H100/G4/A100/V6E1 execution."""
    tcfg.validate()
    cfg_json = json.dumps(asdict(tcfg), indent=2)
    return f'''#!/usr/bin/env python3
"""Auto-generated remote Colab training worker for EigenRhythmEncoderV1 v1.2 ({tcfg.stage}/{tcfg.tier})."""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "{REMOTE}/src")
from eigenrhythm.encoder_v1.augs import DomainAugConfig, DomainInvarianceAugmentor
from eigenrhythm.encoder_v1.datasets import (
    CFPairRecord,
    ShardedTarDistillDataset,
    Stage2CFPairAudioDataset,
)
from eigenrhythm.encoder_v1.distill import (
    AMRadioMultiTeacherLoss,
    ModelEMA,
    Stage2SigLIPTasteLoss,
    apply_cautious_weight_decay,
    build_adamw_param_groups,
    build_wsd_scheduler,
)
from eigenrhythm.encoder_v1.model import build_encoder_v1

CFG = json.loads("""{cfg_json}""")
WORK = Path("{REMOTE}")
CKPT_DIR = WORK / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def save_ckpt_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(".tmp_" + path.name)
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _resolve_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda", None
    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
        return xm.xla_device(), "xla", xm
    except Exception:
        return torch.device("cpu"), "cpu", None


def main() -> None:
    torch.manual_seed(int(CFG["seed"]))
    device, dev_kind, xm = _resolve_device()
    amp_dtype = torch.bfloat16 if CFG["amp"] == "bf16" else torch.float16
    use_cuda_amp = dev_kind == "cuda" and CFG["amp"] in ("bf16", "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=(dev_kind == "cuda" and CFG["amp"] == "fp16"))
    print(f"[p7] device={{dev_kind}} stage={{CFG['stage']}} tier={{CFG['tier']}} amp={{CFG['amp']}} fixed_batch={{CFG['fixed_batch_shape']}}", flush=True)

    model = build_encoder_v1(CFG["tier"], with_teacher_heads=True).to(device)
    ema = ModelEMA(model, decay=float(CFG["ema_decay"])) if float(CFG["ema_decay"]) > 0.0 else None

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

    param_groups = build_adamw_param_groups(
        model, criterion, lr=float(CFG["lr"]), weight_decay=float(CFG["weight_decay"]), cautious=True
    )
    all_params = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(dev_kind == "cuda"))
    total_opt_steps = max(1, int(CFG["max_steps"]))
    sched = build_wsd_scheduler(
        opt,
        warmup_steps=int(CFG["warmup_steps"]),
        total_steps=total_opt_steps,
        decay_frac=float(CFG["decay_frac"]),
        min_lr_ratio=float(CFG["min_lr_ratio"]),
    )

    opt_step = 0
    resume_p = WORK / "resume.pt"
    if resume_p.exists():
        st = torch.load(resume_p, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=False)
        if "criterion" in st:
            criterion.load_state_dict(st["criterion"], strict=False)
        if "optimizer" in st:
            opt.load_state_dict(st["optimizer"])
        if "scheduler" in st:
            sched.load_state_dict(st["scheduler"])
        if ema is not None and "ema" in st:
            ema.load_state_dict(st["ema"])
        opt_step = int(st.get("step", 0))
        print(f"[p7] resumed full state from opt_step={{opt_step}}", flush=True)

    if CFG["stage"] == "stage1":
        shards = sorted(glob.glob(str(WORK / "shards" / CFG["shard_glob"])))
        if not shards:
            raise RuntimeError(f"No shards found under {{WORK / 'shards'}} matching {{CFG['shard_glob']}}")
        # Stage-1 safe augs: zero circular time-shift & loudness jitter so K=6 & dynamics_16 stay aligned!
        aug = DomainInvarianceAugmentor(DomainAugConfig.stage1_safe(), seed=int(CFG["seed"]))
        ds = ShardedTarDistillDataset(
            shards, augmentor=aug, random_crop=False, shuffle_shards=True, shuffle_buffer=256, seed=int(CFG["seed"])
        )
        loader = DataLoader(
            ds,
            batch_size=int(CFG["batch_size"]),
            num_workers=2,
            drop_last=bool(CFG["fixed_batch_shape"]),
        )
    else:
        pairs_p = WORK / "stage2_pairs.json"
        if not pairs_p.exists():
            raise RuntimeError(f"Stage 2 requires real CF pairs manifest at {{pairs_p}} (never random track halves)")
        p_meta = json.loads(pairs_p.read_text())
        pair_recs = [CFPairRecord(**r) for r in p_meta["pairs"]]
        svd_by_key = {{k: np.asarray(v, dtype=np.float32) for k, v in p_meta.get("svd_by_key", {{}}).items()}}
        aug = DomainInvarianceAugmentor(seed=int(CFG["seed"]))
        ds = Stage2CFPairAudioDataset(pair_recs, p_meta["audio_path_by_key"], svd_by_key=svd_by_key or None, augmentor=aug)
        # P7-16 fix: compact sparse dict lookup (<5 MB even at 100k tracks; zero dense N x N OOM!)
        neg_edges: dict[tuple[int, int], float] = {{}}
        for np_row in p_meta.get("neg_pairs", []):
            ka, kb, nw = np_row["key_a"], np_row["key_b"], float(np_row.get("weight", 1.0))
            if ka in ds.key_to_idx and kb in ds.key_to_idx:
                ia_n, ib_n = ds.key_to_idx[ka], ds.key_to_idx[kb]
                lo, hi = (ia_n, ib_n) if ia_n < ib_n else (ib_n, ia_n)
                if nw > neg_edges.get((lo, hi), 0.0):
                    neg_edges[(lo, hi)] = nw
        loader = DataLoader(
            ds,
            batch_size=int(CFG["batch_size"]),
            shuffle=True,
            num_workers=2,
            drop_last=bool(CFG["fixed_batch_shape"]),
        )

    accum = max(1, int(CFG["grad_accum"]))
    micro = 0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    while opt_step < total_opt_steps:
        for batch in loader:
            micro += 1
            if CFG["stage"] == "stage1":
                audio = batch["audio"].to(device, non_blocking=(dev_kind == "cuda"))
                teachers = {{k: v.to(device, non_blocking=(dev_kind == "cuda")) for k, v in batch.get("teachers", {{}}).items()}}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
                    out = model(audio, return_teacher=True)
                # P7-15 fix: compute loss strictly outside autocast so all `@` matmuls stay exact fp32!
                loss, metrics = criterion(out, teachers)
            else:
                aa = batch["audio_a"].to(device, non_blocking=(dev_kind == "cuda"))
                ab = batch["audio_b"].to(device, non_blocking=(dev_kind == "cuda"))
                pw = batch["weight"].to(device, non_blocking=(dev_kind == "cuda"))
                art_a = batch["artist_a"].to(device, non_blocking=(dev_kind == "cuda"))
                art_b = batch["artist_b"].to(device, non_blocking=(dev_kind == "cuda"))
                ia_cpu = batch["idx_a"].long()
                ib_cpu = batch["idx_b"].long()
                idx_a = ia_cpu.to(device, non_blocking=(dev_kind == "cuda"))
                idx_b = ib_cpu.to(device, non_blocking=(dev_kind == "cuda"))
                neg_w_mat = None
                if neg_edges:
                    bsz = len(ia_cpu)
                    nm = torch.zeros((bsz, bsz), dtype=torch.float32)
                    ia_l = ia_cpu.tolist()
                    ib_l = ib_cpu.tolist()
                    for ri, u_i in enumerate(ia_l):
                        for ci, v_j in enumerate(ib_l):
                            lo, hi = (u_i, v_j) if u_i < v_j else (v_j, u_i)
                            w_neg = neg_edges.get((lo, hi))
                            if w_neg is not None:
                                nm[ri, ci] = w_neg
                    neg_w_mat = nm.to(device, non_blocking=(dev_kind == "cuda"))
                svd_a = batch["svd_a"].to(device, non_blocking=(dev_kind == "cuda")) if "svd_a" in batch else None
                svd_b = batch["svd_b"].to(device, non_blocking=(dev_kind == "cuda")) if "svd_b" in batch else None
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
                    oa = model(aa, return_teacher=True)
                    ob = model(ab, return_teacher=True)
                    anchor_a = anchor_b = None
                    if anchor_model is not None:
                        with torch.no_grad():
                            anchor_a = anchor_model(aa, return_teacher=False)
                            anchor_b = anchor_model(ab, return_teacher=False)
                # P7-14 & P7-15 fix: wire idx_a/idx_b/neg_weight_matrix/svd_target outside autocast (exact fp32)!
                loss, metrics = criterion(
                    oa, ob, pair_weights=pw, artist_a=art_a, artist_b=art_b,
                    idx_a=idx_a, idx_b=idx_b, neg_weight_matrix=neg_w_mat,
                    anchor_a=anchor_a, anchor_b=anchor_b,
                    svd_target_a=svd_a, svd_target_b=svd_b,
                )
            scaled = loss / accum
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            if micro % accum == 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                apply_cautious_weight_decay(opt)
                if xm is not None:
                    xm.optimizer_step(opt)
                elif scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 25 == 0 or opt_step == total_opt_steps:
                    dt = time.time() - t0
                    lr_now = opt.param_groups[0]["lr"]
                    print(f"[p7] step={{opt_step}}/{{total_opt_steps}} lr={{lr_now:.2e}} loss={{metrics['loss_total']:.4f}} dt={{dt:.1f}}s", flush=True)
                if opt_step % int(CFG["ckpt_every"]) == 0 or opt_step == total_opt_steps:
                    ck_p = CKPT_DIR / f"ckpt_{{CFG['stage']}}_{{CFG['tier']}}_step_{{opt_step:06d}}.pt"
                    payload = {{
                        "step": opt_step,
                        "stage": CFG["stage"],
                        "tier": CFG["tier"],
                        "cfg": model.cfg.to_dict(),
                        "model": {{k: v.cpu() for k, v in model.state_dict().items()}},
                        "criterion": {{k: v.cpu() for k, v in criterion.state_dict().items()}},
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "metrics": metrics,
                    }}
                    if ema is not None:
                        payload["ema"] = ema.state_dict()
                    save_ckpt_atomic(ck_p, payload)
                    print(f"[p7] saved {{ck_p.name}}", flush=True)
                if opt_step >= total_opt_steps:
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
        "optimizer": f"AdamW + WSD (decay_frac={tcfg.decay_frac}) + EMA (decay={tcfg.ema_decay})",
        "fixed_batch_shape": bool(tcfg.fixed_batch_shape),
        "n_shards": len(shards),
        "total_shard_mb": round(sum(p.stat().st_size for p in shards) / (1024.0 ** 2), 2),
        "resume_ckpt": latest_ckpt,
        "cleanup_policy": f"stop_named_colab_session(cfg, {tcfg.session!r}) only (never --all)",
    }


def _allocate_colab_accelerator(cfg: Config, sess: str, accel: str) -> None:
    """Request one accelerator (`H100`/`G4`/`A100` GPU or `V6E1` TPU) on a named Colab session."""
    if accel.upper().startswith("V6E"):
        _colab(cfg, "new", "-s", sess, "--tpu", accel, timeout=300)
    else:
        _colab(cfg, "new", "-s", sess, "--gpu", accel, timeout=300)


def run_colab_encoder_train(
    cfg: Config,
    tcfg: ColabTrainConfig,
    shard_dir: str | Path,
    local_ckpt_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict:
    """Launch resumable Stage 1 or Stage 2 training on Colab (`H100 -> G4 -> A100 -> V6E1`) with strict cleanup.

    IMPORTANT: Never runs `--all` on stop; always cleans up ONLY `tcfg.session` in `finally:`.
    Set `dry_run=True` to inspect the validated plan and remote script without touching Colab.
    """
    plan = build_colab_train_plan(tcfg, shard_dir, local_ckpt_dir)
    script_src = generate_remote_train_script(tcfg)
    if dry_run:
        return {"dry_run": True, "plan": plan, "script_bytes": len(script_src.encode("utf-8"))}

    if tcfg.stage == "stage1" and plan["n_shards"] == 0:
        raise RuntimeError(f"No training shards found in {shard_dir} matching {tcfg.shard_glob!r}")
    if tcfg.stage == "stage2" and not tcfg.stage2_pairs_path and not (Path(shard_dir) / "stage2_pairs.json").exists():
        raise RuntimeError(f"Stage 2 requires stage2_pairs.json in {shard_dir} or tcfg.stage2_pairs_path")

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

    # Allocate named session on allowed accelerators only (`H100 -> G4 -> A100 -> V6E1`, NO L4/T4!)
    gpu_used = None
    last_err = None
    for accel in tcfg.gpus:
        try:
            _allocate_colab_accelerator(cfg, sess, accel)
            gpu_used = accel
            break
        except RuntimeError as e:
            last_err = e
            log.warning("Accelerator %s unavailable for session %s: %s", accel, sess, str(e)[-180:])
    if gpu_used is None:
        raise RuntimeError(f"Could not allocate any allowed accelerator {tcfg.gpus}: {last_err}")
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
        s2_pairs_src = Path(tcfg.stage2_pairs_path) if tcfg.stage2_pairs_path else (Path(shard_dir) / "stage2_pairs.json")
        if tcfg.stage == "stage2" and s2_pairs_src.exists():
            _colab(cfg, "upload", "-s", sess, str(s2_pairs_src), f"{REMOTE}/stage2_pairs.json")
        if tcfg.stage2_targets_npz and Path(tcfg.stage2_targets_npz).exists():
            _colab(cfg, "upload", "-s", sess, tcfg.stage2_targets_npz, f"{REMOTE}/stage2_cf_targets.npz")

        for sp in sorted(Path(shard_dir).glob(tcfg.shard_glob)):
            _colab(cfg, "upload", "-s", sess, str(sp), f"{REMOTE}/shards/{sp.name}")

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
