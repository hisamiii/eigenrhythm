#!/usr/bin/env python3
"""End-to-End `GradCache` `TasteXfmr -> AudioEncoder` Co-Training CLI (`#622`).

Trains unfrozen top blocks + readout heads of `EncoderV2Base` (`v2.3-w4-wide`) jointly
with `UserTasteTransformer` using mathematically exact 3-pass `GradCache` within `32 GiB`
`V6E1` TPU HBM (or ROCm eager / CPU).

Inputs:
  - `--frontend-cache-dir`: one or more staged `DiskFrontendMmapCache` (`s1_frontend_mmap`)
    directories containing `frontend_feats_u8.bin` + `frontend_scales_f32.bin` + `frontend_aux_fp16.bin`
    (or legacy `frontend_feats_fp16.bin`).
  - `--shard-dir`: zero-leakage packed `taste_shards` directory (`manifest.json` + `shards/`).
  - `--encoder-ckpt`: `EncoderV2Base` checkpoint (e.g. `stage2_best.pt`).
  - `--tastexfmr-ckpt`: `UserTasteTransformer` checkpoint (e.g. `sft_best.pt`).
  - `--catalog-audio-path` (optional): frozen Stage-1/Stage-2 catalog embeddings (`npy_dir` or `.npz`)
    used both for overflow fallback (`U > U_static`) and Stage-1 EMA anchor reference without
    duplicating the 230M audio encoder in HBM.

Fail-closed invariants:
  - Out-of-bounds track indices raise `ValueError` immediately.
  - Non-finite loss, embeddings, or gradients raise `GradCacheNaNError` BEFORE `opt.step()`.
  - Atomic checkpoints (`encoder_cotrain_best.pt` in `v2.3` format + `tastexfmr_cotrain_best.pt`
    with zero leaked catalog buffers).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.device import is_tpu_device, is_xla_device, resolve_torch_device
from eigenrhythm.taste_xfmr.gradcache_cotrain import (
    AlignedFrontendStore,
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    assert_no_catalog_buffer_leakage,
    load_models_for_cotrain,
    load_ordered_track_ids_from_manifest,
    save_cotrain_checkpoints,
)
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    TasteLossConfig,
    build_taste_dataloaders,
)

log = logging.getLogger("train_gradcache_cotrain")


@dataclass
class _IndexOnlyCatalogShim:
    """Minimal shim supplying `n_items` to `PackedTasteSequenceDataset(index_only=True)`."""

    n_items: int


def _seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _resolve_ordered_track_ids(
    *,
    catalog_manifest: str | None,
    catalog_audio_path: str | None,
) -> list[str] | None:
    if catalog_manifest is not None:
        return load_ordered_track_ids_from_manifest(catalog_manifest)
    if catalog_audio_path is not None:
        p = Path(catalog_audio_path)
        if p.is_dir() and (p / "manifest.json").is_file():
            return load_ordered_track_ids_from_manifest(p / "manifest.json")
        if p.is_file() and p.suffix.lower() == ".npz":
            try:
                return load_ordered_track_ids_from_manifest(p)
            except ValueError:
                return None
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Mathematically exact 3-pass GradCache TasteXfmr -> AudioEncoder co-training (#622)."
    )
    # Required inputs
    p.add_argument(
        "--frontend-cache-dir",
        action="append",
        required=True,
        help="Repeatable path to staged DiskFrontendMmapCache directory (s1_frontend_mmap).",
    )
    p.add_argument(
        "--shard-dir",
        type=str,
        required=True,
        help="Path to zero-leakage packed taste_shards directory containing manifest.json.",
    )
    p.add_argument(
        "--encoder-ckpt",
        type=str,
        required=True,
        help="Path to EncoderV2Base checkpoint (e.g. stage2_best.pt).",
    )
    p.add_argument(
        "--tastexfmr-ckpt",
        type=str,
        required=True,
        help="Path to UserTasteTransformer checkpoint (e.g. sft_best.pt).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for encoder_cotrain_best.pt, tastexfmr_cotrain_best.pt, and summary JSON.",
    )

    # Optional catalog alignment & frozen reference
    p.add_argument(
        "--catalog-manifest",
        type=str,
        default=None,
        help="Optional JSON/NPZ/txt file with ordered catalog track_ids matching taste_shards indices.",
    )
    p.add_argument(
        "--catalog-audio-path",
        type=str,
        default=None,
        help="Optional frozen catalog embedding directory (.npy dir) or .npz for Stage-1 anchor and overflow fallback.",
    )
    p.add_argument("--catalog-name", type=str, default=None, help="Catalog name for multi-catalog shards.")
    p.add_argument("--max-catalog-size", type=int, default=None, help="Optional cap on catalog track count.")

    # Device & compilation
    p.add_argument("--device", type=str, default="auto", help="Device: auto, tpu, cuda, cpu.")
    p.add_argument("--compile", dest="use_compile", action="store_true", default=False)
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--compile-backend", type=str, default=None)
    p.add_argument("--bf16", dest="use_bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false")

    # GradCache static packing & batching
    p.add_argument("--u-static", type=int, default=512, help="Fixed unique-track buffer size (multiple of --micro-bs).")
    p.add_argument("--micro-bs", type=int, default=32, help="AudioEncoder micro-batch size for Pass 1 & Pass 3.")
    p.add_argument("--batch-size", type=int, default=32, help="TasteXfmr user batch size.")
    p.add_argument("--hist-len", type=int, default=64, help="User history sequence length.")
    p.add_argument("--n-candidates", type=int, default=64, help="Candidate pool size per user.")
    p.add_argument("--steps", type=int, default=2000, help="Total optimizer steps.")
    p.add_argument("--warmup-steps", type=int, default=100, help="Linear warmup steps.")
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)

    # Unfreezing, LRs & anchor controls
    p.add_argument("--encoder-unfreeze-blocks", type=int, default=2, help="Top N EncoderV2Base transformer blocks to unfreeze.")
    p.add_argument("--unfreeze-readout-heads", dest="unfreeze_readout_heads", action="store_true", default=True)
    p.add_argument("--no-unfreeze-readout-heads", dest="unfreeze_readout_heads", action="store_false")
    p.add_argument("--unfreeze-cf-branch", dest="unfreeze_cf_branch", action="store_true", default=True)
    p.add_argument("--no-unfreeze-cf-branch", dest="unfreeze_cf_branch", action="store_false")
    p.add_argument("--encoder-lr", type=float, default=1e-5, help="Base LR for unfrozen encoder readout heads.")
    p.add_argument("--encoder-lr-decay", type=float, default=0.85, help="Layer-wise LR decay per block depth.")
    p.add_argument("--encoder-weight-decay", type=float, default=0.05)
    p.add_argument("--encoder-grad-clip", type=float, default=1.0)
    p.add_argument("--tastexfmr-lr", type=float, default=1e-4, help="LR for UserTasteTransformer.")
    p.add_argument("--tastexfmr-weight-decay", type=float, default=0.05)
    p.add_argument("--tastexfmr-grad-clip", type=float, default=1.0)
    p.add_argument("--freeze-tastexfmr", action="store_true", default=False, help="Freeze TasteXfmr weights (train encoder only).")
    p.add_argument("--anchor-weight", type=float, default=0.05, help="Stage-1 acoustic EMA anchor loss weight.")
    p.add_argument("--anchor-include-cf", action="store_true", default=False)
    p.add_argument("--encoder-ema-decay", type=float, default=0.999)
    p.add_argument("--tastexfmr-ema-decay", type=float, default=0.999)
    p.add_argument("--use-encoder-ema", dest="use_encoder_ema", action="store_true", default=True)
    p.add_argument("--no-use-encoder-ema", dest="use_encoder_ema", action="store_false")
    p.add_argument("--use-tastexfmr-ema", dest="use_tastexfmr_ema", action="store_true", default=True)
    p.add_argument("--no-use-tastexfmr-ema", dest="use_tastexfmr_ema", action="store_false")
    p.add_argument(
        "--strip-untrained-trajectory",
        dest="strip_untrained_trajectory",
        action="store_true",
        default=True,
    )
    p.add_argument(
        "--no-strip-untrained-trajectory",
        dest="strip_untrained_trajectory",
        action="store_false",
    )
    p.add_argument("--encoder-eval-mode", dest="encoder_eval_mode", action="store_true", default=True)
    p.add_argument("--no-encoder-eval-mode", dest="encoder_eval_mode", action="store_false")
    p.add_argument(
        "--overflow-policy",
        choices=("fallback_frozen", "error"),
        default="fallback_frozen",
    )

    # Logging, checkpointing & preflight
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=250)
    p.add_argument(
        "--preflight-only",
        action="store_true",
        default=False,
        help="Validate model loading, bounds, unfreezing, 1 exact GradCache step (no opt.step), and exit.",
    )
    return p.parse_args(argv)


def run_cotrain(args: argparse.Namespace) -> dict[str, Any]:
    """Execute fail-closed `GradCache` co-training (or `--preflight-only`) and return JSON summary."""
    _seed_everything(int(args.seed))
    dev = resolve_torch_device(args.device)
    eff_bf16 = bool(args.use_bf16) and dev.type in ("cuda", "tpu", "xla")
    if bool(args.use_bf16) and dev.type == "cpu":
        # Keep fp32 default on CPU unless explicitly needed for speed; avoids slow CPU bf16 emulation
        eff_bf16 = False

    ordered_track_ids = _resolve_ordered_track_ids(
        catalog_manifest=args.catalog_manifest,
        catalog_audio_path=args.catalog_audio_path,
    )
    frontend_store = AlignedFrontendStore(
        args.frontend_cache_dir,
        ordered_track_ids=ordered_track_ids,
        max_catalog_size=args.max_catalog_size,
    )

    try:
        audio_encoder, taste_model, ckpt_meta = load_models_for_cotrain(
            encoder_ckpt=args.encoder_ckpt,
            tastexfmr_ckpt=args.tastexfmr_ckpt,
            use_encoder_ema=bool(args.use_encoder_ema),
            use_tastexfmr_ema=bool(args.use_tastexfmr_ema),
            map_location="cpu",
        )
        assert_no_catalog_buffer_leakage(taste_model)

        frozen_catalog: CatalogAudioStore | None = None
        if args.catalog_audio_path is not None:
            frozen_catalog = CatalogAudioStore.from_path(
                args.catalog_audio_path,
                temporal_k=int(taste_model.cfg.temporal_k),
                include_global_heads=int(taste_model.cfg.global_acoustic_dim) > 0,
                include_acoustic_mrl=int(taste_model.cfg.acoustic_mrl_dim) > 0,
                include_cf=int(taste_model.cfg.cf_dim) > 0,
                max_catalog_size=args.max_catalog_size,
            )
            if frozen_catalog.n_items != frontend_store.n_items:
                raise ValueError(
                    f"Catalog size mismatch: frozen_catalog.n_items={frozen_catalog.n_items} != "
                    f"frontend_store.n_items={frontend_store.n_items}"
                )

        ref_encoder = None
        if float(args.anchor_weight) > 0.0 and frozen_catalog is None:
            # No pre-extracted catalog provided: freeze an initial CPU->device snapshot for Stage-1 anchor
            ref_encoder = copy.deepcopy(audio_encoder).eval()
            if hasattr(ref_encoder, "exit_stage2_frozen_trunk"):
                ref_encoder.exit_stage2_frozen_trunk()
            if hasattr(ref_encoder, "set_drop_ratio"):
                ref_encoder.set_drop_ratio(0.0)
            if bool(args.strip_untrained_trajectory) and ref_encoder.is_trajectory_delta_untrained():
                ref_encoder.set_trajectory_delta_enabled(False)
            for p in ref_encoder.parameters():
                p.requires_grad = False

        cat_for_loader: Any = (
            frozen_catalog if frozen_catalog is not None else _IndexOnlyCatalogShim(n_items=frontend_store.n_items)
        )
        train_loader, _val_loader, _pop_prior, shard_manifest = build_taste_dataloaders(
            args.shard_dir,
            cat_for_loader,
            batch_size=int(args.batch_size),
            hist_len=int(args.hist_len),
            n_candidates=int(args.n_candidates),
            skip_threshold=float(taste_model.cfg.skip_threshold),
            catalog_name=args.catalog_name,
            num_workers=int(args.num_workers),
            seed=int(args.seed),
            drop_last_train=bool(is_tpu_device(dev) or is_xla_device(dev)),
            index_only=True,
        )

        cotrain_cfg = GradCacheCoTrainConfig(
            u_static=int(args.u_static),
            micro_bs=int(args.micro_bs),
            encoder_unfreeze_blocks=int(args.encoder_unfreeze_blocks),
            unfreeze_readout_heads=bool(args.unfreeze_readout_heads),
            unfreeze_cf_branch=bool(args.unfreeze_cf_branch),
            encoder_lr=float(args.encoder_lr),
            encoder_lr_decay=float(args.encoder_lr_decay),
            encoder_weight_decay=float(args.encoder_weight_decay),
            encoder_grad_clip=float(args.encoder_grad_clip),
            tastexfmr_lr=float(args.tastexfmr_lr),
            tastexfmr_weight_decay=float(args.tastexfmr_weight_decay),
            tastexfmr_grad_clip=float(args.tastexfmr_grad_clip),
            freeze_tastexfmr=bool(args.freeze_tastexfmr),
            anchor_weight=float(args.anchor_weight),
            anchor_include_cf=bool(args.anchor_include_cf),
            encoder_ema_decay=float(args.encoder_ema_decay),
            tastexfmr_ema_decay=float(args.tastexfmr_ema_decay),
            use_bf16=eff_bf16,
            use_compile=bool(args.use_compile),
            compile_mode=str(args.compile_mode),
            compile_backend=args.compile_backend,
            strip_untrained_trajectory=bool(args.strip_untrained_trajectory),
            encoder_eval_mode=bool(args.encoder_eval_mode),
            overflow_policy=str(args.overflow_policy),
            nan_guard_before_step=True,
            warmup_steps=int(args.warmup_steps),
            total_steps=max(1, int(args.steps)),
            min_lr_ratio=float(args.min_lr_ratio),
        )

        trainer = GradCacheCoTrainer(
            audio_encoder,
            taste_model,
            frontend_store,
            cotrain_cfg,
            loss_cfg=TasteLossConfig(),
            device=dev,
            frozen_catalog_store=frozen_catalog,
            ref_audio_encoder=ref_encoder,
            ref_catalog_store=frozen_catalog,
            configure_unfreezing=True,
            use_ema=True,
        )

        train_iter = iter(train_loader)
        epoch = 0

        def _next_batch() -> dict[str, Any]:
            nonlocal train_iter, epoch
            try:
                return next(train_iter)
            except StopIteration:
                epoch += 1
                if hasattr(train_loader.dataset, "set_epoch"):
                    train_loader.dataset.set_epoch(epoch)
                train_iter = iter(train_loader)
                return next(train_iter)

        if bool(args.preflight_only):
            t0 = time.perf_counter()
            batch0 = _next_batch()
            metrics0 = trainer.step(batch0, step_optimizers=False)
            wall_s = time.perf_counter() - t0
            assert_no_catalog_buffer_leakage(trainer.taste_model)
            summary: dict[str, Any] = {
                "mode": "preflight_only",
                "status": "PASS",
                "device": str(dev),
                "use_bf16": eff_bf16,
                "use_compile": bool(args.use_compile),
                "active_fields": list(trainer.active_fields),
                "frontend_n_items": int(frontend_store.n_items),
                "frontend_use_u8": bool(frontend_store.use_u8),
                "unfreeze_report": trainer.unfreeze_report,
                "ckpt_meta": ckpt_meta,
                "shard_users_train": len(train_loader.dataset),
                "leakage_audit_verified": bool(
                    (shard_manifest.get("leakage_audit") or {}).get("zero_overlap_verified", False)
                ),
                "preflight_step": metrics0,
                "preflight_wall_s": round(wall_s, 3),
            }
            return summary

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        total_steps = int(args.steps)
        if total_steps <= 0:
            raise ValueError(f"--steps must be > 0 when not running --preflight-only, got {total_steps}")

        best_loss = math.inf
        history: list[dict[str, Any]] = []
        t_start = time.perf_counter()
        best_paths: tuple[Path, Path] | None = None
        log_every = max(0, int(args.log_every))
        ckpt_every = max(0, int(args.ckpt_every))
        nan_check_every = max(1, min(50, log_every if log_every > 0 else 50))
        finite_ok_accum: torch.Tensor | None = None
        finite_accum_steps = 0

        for step_idx in range(1, total_steps + 1):
            batch = _next_batch()
            is_log = (
                step_idx == 1
                or (log_every > 0 and step_idx % log_every == 0)
                or step_idx == total_steps
            )
            is_ckpt = ckpt_every > 0 and step_idx % ckpt_every == 0
            need_host_check = is_log or is_ckpt or (finite_accum_steps + 1 >= nan_check_every)
            m = trainer.step(
                batch,
                step_optimizers=True,
                return_metrics=(is_log or is_ckpt),
                check_finite=need_host_check,
            )
            if not (is_log or is_ckpt):
                ok_t = m.get("_finite_ok_tensor")
                if isinstance(ok_t, torch.Tensor):
                    finite_ok_accum = ok_t if finite_ok_accum is None else (finite_ok_accum & ok_t)
                    finite_accum_steps += 1
                if need_host_check and finite_ok_accum is not None:
                    if not bool(finite_ok_accum.item()):
                        raise RuntimeError(
                            f"Fail-closed NaN/Inf guard triggered in deferred GradCache window ending at step={step_idx}"
                        )
                    finite_ok_accum = None
                    finite_accum_steps = 0
                continue

            if finite_ok_accum is not None:
                if not bool(finite_ok_accum.item()):
                    raise RuntimeError(
                        f"Fail-closed NaN/Inf guard triggered in deferred GradCache window before step={step_idx}"
                    )
                finite_ok_accum = None
                finite_accum_steps = 0
            history.append(m)

            if m["loss_total"] < best_loss:
                best_loss = float(m["loss_total"])
                best_paths = save_cotrain_checkpoints(
                    out_dir,
                    audio_encoder=trainer.audio_encoder,
                    taste_model=trainer.taste_model,
                    enc_optimizer=trainer.enc_optimizer,
                    taste_optimizer=trainer.taste_optimizer,
                    enc_scheduler=trainer.enc_scheduler,
                    taste_scheduler=trainer.taste_scheduler,
                    enc_ema=trainer.enc_ema,
                    taste_ema=trainer.taste_ema,
                    step=step_idx,
                    tag="best",
                    extra={"cotrain_cfg": cotrain_cfg.to_dict(), "last_metrics": m},
                )

            if is_ckpt:
                save_cotrain_checkpoints(
                    out_dir,
                    audio_encoder=trainer.audio_encoder,
                    taste_model=trainer.taste_model,
                    enc_optimizer=trainer.enc_optimizer,
                    taste_optimizer=trainer.taste_optimizer,
                    enc_scheduler=trainer.enc_scheduler,
                    taste_scheduler=trainer.taste_scheduler,
                    enc_ema=trainer.enc_ema,
                    taste_ema=trainer.taste_ema,
                    step=step_idx,
                    tag="latest",
                    extra={"cotrain_cfg": cotrain_cfg.to_dict(), "last_metrics": m},
                )

            if is_log:
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                log.info(
                    "step=%d/%d | loss_total=%.4f (taste=%.4f, anc=%.4f) | "
                    "gnorm=(enc=%.3f, taste=%.3f) | U=%d/%d (ovf=%d) | %.2f steps/s",
                    step_idx,
                    total_steps,
                    m["loss_total"],
                    m["loss_taste"],
                    m["loss_anchor"],
                    m["enc_grad_norm"],
                    m["taste_grad_norm"],
                    m["n_unique_cached"],
                    cotrain_cfg.u_static,
                    m["n_overflow_tracks"],
                    step_idx / elapsed,
                )

        assert best_paths is not None
        wall_s = max(time.perf_counter() - t_start, 1e-6)
        summary = {
            "mode": "train",
            "status": "PASS",
            "device": str(dev),
            "use_bf16": eff_bf16,
            "use_compile": bool(args.use_compile),
            "steps_completed": total_steps,
            "wall_s": round(wall_s, 3),
            "steps_per_sec": round(total_steps / wall_s, 3),
            "best_loss_total": round(best_loss, 6),
            "last_metrics": history[-1],
            "n_overflow_steps": int(trainer.n_overflow_steps),
            "n_overflow_tracks_total": int(trainer.n_overflow_tracks_total),
            "active_fields": list(trainer.active_fields),
            "unfreeze_report": trainer.unfreeze_report,
            "encoder_best_ckpt": str(best_paths[0]),
            "tastexfmr_best_ckpt": str(best_paths[1]),
            "ckpt_meta": ckpt_meta,
        }
        summary_path = out_dir / "cotrain_summary.json"
        tmp_s = out_dir / "cotrain_summary.json.tmp"
        tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_s.replace(summary_path)
        return summary
    finally:
        frontend_store.close()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    summary = run_cotrain(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
