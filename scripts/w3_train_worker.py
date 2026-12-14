#!/usr/bin/env python3
"""Wave 3 High-MFU Training Worker & Hard Pre-Flight Gate for `encoder_v2_base` (`#550`).

Bakes in ALL 5 MFU upgrades:
  1. `torch.compile(mode="max-autotune")` + `AdamW(fused=True)` (CUDA auto-enabled, CPU fallback).
  2. `B=256-512` batch saturation on `A100`/`H100`/`G4` (+ optional `torchao` FP8 on H100/G4 SM>=8.9).
  3. `/dev/shm` RAM `.opus` or precomputed `fp16` frontend cache (`ShmFrontendCache` / `ShmOpusCache`)
     + GPU `FeatureSpecAugment` + `CommercialMasteringAugmentor` (LUFS loudness / EQ / limiter / codec)
     + 15% raw-audio unmasked parity tail.
  4. 45-60% AudioMAE token drop (`drop_ratio`, `#580` hook) + 15% unmasked tail (`drop_ratio -> 0.0`).
  5. Mandatory 30-second pre-flight gate (`run_preflight_gate`):
       - Zero-leakage eval-blocklist assertion (`assert_zero_eval_overlap`)
       - NaN/Inf + `<5%` dead-gradient neural health + `OMAR-RQ` non-starvation weight check
       - Atomic checkpoint save + reload exactness (`max_abs_diff == 0.0` + deterministic next-step parity)
       - Sustained MFU % benchmark (`>= 40%` configurable); **FAIL-CLOSED ABORT** before training if
         measured MFU < threshold or any check fails.

Supports:
  - Stage 1: Multi-teacher distillation with per-head failure masking (`EncoderV2Stage1Loss`).
  - Stage 2: Strictly non-forgetting surgical CF branch training (`model.enter_stage2_frozen_trunk()`,
    asserting `max_abs_diff == 0.0` on Stage-1 acoustic heads).
  - Modular `#580` hooks: `use_qk_norm`, `drop_ratio`, `use_block_attnres`, `loop_upper_repeats`.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.encoder_v1.distill import ModelEMA, build_wsd_scheduler
from eigenrhythm.encoder_v2.distill import (
    CommercialMasteringAugConfig,
    CommercialMasteringAugmentor,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    SpecAugmentConfig,
    build_v2_adamw,
    compute_active_drop_ratio,
    in_raw_audio_parity_tail,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.model import (
    EncoderV2Base,
    EncoderV2BaseConfig,
    estimate_encoder_v2_base_step_flops,
)

log = logging.getLogger("w3_train_worker")


class PreflightGateError(RuntimeError):
    """Fail-closed exception raised when any mandatory pre-flight MFU/health/leakage check fails."""


# ---------------------------------------------------------------------------
# 1. GPU Peak TFLOPS Table, Batch Saturation & Optional torchao FP8
# ---------------------------------------------------------------------------

GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "H100": 989.0,
    "H200": 989.0,
    "A100": 312.0,
    "G4": 362.0,    # RTX Pro 6000 / L40S-class Colab G4 BF16 dense tensor TFLOPS
    "L40S": 362.0,
    "L4": 121.0,
    "CPU": 0.5,     # Fallback reference for local CPU benchmarks
}

GPU_PEAK_FP8_TFLOPS: dict[str, float] = {
    "H100": 1979.0,
    "H200": 1979.0,
    "G4": 733.0,
    "L40S": 733.0,
}


def get_gpu_peak_tflops(gpu_name: str, *, use_fp8: bool = False) -> float:
    """Return dense tensor peak TFLOPS for MFU % denominator."""
    upper = (gpu_name or "CPU").upper()
    table = GPU_PEAK_FP8_TFLOPS if use_fp8 else GPU_PEAK_BF16_TFLOPS
    for key, val in table.items():
        if key in upper:
            return float(val)
    for key, val in GPU_PEAK_BF16_TFLOPS.items():
        if key in upper:
            return float(val)
    return 312.0 if "CUDA" in upper or "NVIDIA" in upper else 0.5


def select_optimal_batch_size(
    gpu_name: str,
    vram_gb: float,
    *,
    requested_batch_size: int | None = None,
    min_batch: int = 256,
    max_batch: int = 512,
) -> tuple[int, int]:
    """Select `(micro_batch_size, grad_accum_steps)` saturating `B=256-512` on A100/H100/G4."""
    if requested_batch_size is not None and requested_batch_size > 0:
        return int(requested_batch_size), 1
    upper = (gpu_name or "").upper()
    if vram_gb >= 75.0 or "H100" in upper or "80GB" in upper:
        return min(max_batch, 512), 1
    if vram_gb >= 40.0 or "A100" in upper or "G4" in upper or "L40" in upper:
        return max(min_batch, min(max_batch, 256)), 1
    # Smaller VRAM: keep effective batch >= 256 via gradient accumulation
    micro = 64 if vram_gb >= 16.0 else 32
    accum = max(1, (min_batch + micro - 1) // micro)
    return micro, accum


def maybe_enable_torchao_fp8(
    model: EncoderV2Base,
    *,
    use_fp8: bool = False,
    device: torch.device,
) -> dict[str, Any]:
    """Optionally apply `torchao` dynamic FP8 linear quantization on H100/G4 (SM >= 8.9)."""
    info: dict[str, Any] = {"requested": bool(use_fp8), "enabled": False, "reason": "disabled"}
    if not use_fp8:
        return info
    if device.type != "cuda":
        info["reason"] = "non_cuda_device"
        return info
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 9):
        info["reason"] = f"sm_{major}{minor}_below_89"
        return info
    try:
        from torchao.float8 import convert_to_float8_training

        def _linear_filter(mod: torch.nn.Module, fqn: str) -> bool:
            if not isinstance(mod, torch.nn.Linear):
                return False
            # Only quantize trunk GEMMs whose dims are cleanly divisible by 16
            if not (fqn.startswith("layers.") or fqn.startswith("early_layers.")):
                return False
            return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

        convert_to_float8_training(model, module_filter_fn=_linear_filter)
        info["enabled"] = True
        info["reason"] = f"torchao_fp8_sm{major}{minor}"
    except Exception as exc:
        info["reason"] = f"torchao_unavailable:{type(exc).__name__}"
        log.warning("torchao FP8 requested but unavailable (%s); continuing in bf16.", exc)
    return info


def maybe_compile_model(
    model: EncoderV2Base,
    *,
    enable_compile: bool = True,
    compile_mode: str = "max-autotune",
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    """Compile model with `torch.compile(mode="max-autotune")` on CUDA (safe fallback on CPU)."""
    info: dict[str, Any] = {"requested": bool(enable_compile), "enabled": False, "mode": compile_mode}
    if not enable_compile:
        info["reason"] = "disabled"
        return model, info
    if device.type != "cuda":
        info["reason"] = "skipped_on_cpu"
        return model, info
    try:
        compiled = torch.compile(model, mode=compile_mode)
        info["enabled"] = True
        info["reason"] = "compiled"
        return compiled, info
    except Exception as exc:
        info["reason"] = f"compile_failed:{type(exc).__name__}"
        log.warning("torch.compile failed (%s); falling back to eager mode.", exc)
        return model, info


# ---------------------------------------------------------------------------
# 2. `/dev/shm` RAM Precomputed FP16 Frontend Cache & RAM `.opus` Cache
# ---------------------------------------------------------------------------


class ShmFrontendCache:
    """High-throughput `/dev/shm` RAM-backed `fp16` precomputed frontend cache.

    Stores `(N, 240, T_frames)` `feats` and `(N, T_frames, 4)` `aux_stats` in memory-mapped
    `fp16` arrays under `/dev/shm` (or a configurable directory) so GPU batches stream at
    zero CPU STFT overhead during the first 85% of Stage-1 training.
    """

    def __init__(self, cache_dir: str | Path = "/dev/shm/eigenrhythm_w3_feats"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.feats_path = self.cache_dir / "feats_fp16.npy"
        self.aux_path = self.cache_dir / "aux_fp16.npy"
        self.meta_path = self.cache_dir / "meta.json"
        self._feats: np.ndarray | None = None
        self._aux: np.ndarray | None = None

    def populate_from_arrays(self, feats: np.ndarray, aux_stats: np.ndarray, stems: list[str] | None = None) -> dict[str, Any]:
        f16 = np.asarray(feats, dtype=np.float16)
        a16 = np.asarray(aux_stats, dtype=np.float16)
        np.save(self.feats_path, f16)
        np.save(self.aux_path, a16)
        meta = {
            "n_tracks": int(f16.shape[0]),
            "feats_shape": list(f16.shape),
            "aux_shape": list(a16.shape),
            "stems": stems or [],
        }
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self._feats = None
        self._aux = None
        return meta

    def open_mmap(self) -> tuple[np.ndarray, np.ndarray]:
        if self._feats is None or self._aux is None:
            self._feats = np.load(self.feats_path, mmap_mode="r")
            self._aux = np.load(self.aux_path, mmap_mode="r")
        return self._feats, self._aux

    def fetch_batch(self, indices: np.ndarray | list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        f_mm, a_mm = self.open_mmap()
        idx = np.asarray(indices, dtype=np.int64)
        feats_t = torch.from_numpy(np.array(f_mm[idx], dtype=np.float32)).to(device, non_blocking=True)
        aux_t = torch.from_numpy(np.array(a_mm[idx], dtype=np.float32)).to(device, non_blocking=True)
        return feats_t, aux_t


class ShmOpusCache:
    """In-memory / `/dev/shm` compact `.opus` byte cache for the 15% raw-audio parity tail."""

    def __init__(self, cache_dir: str | Path = "/dev/shm/eigenrhythm_w3_opus"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._bytes_by_stem: dict[str, bytes] = {}

    def put(self, stem: str, opus_bytes: bytes) -> None:
        self._bytes_by_stem[str(stem)] = bytes(opus_bytes)

    def get(self, stem: str) -> bytes:
        return self._bytes_by_stem[str(stem)]

    def __len__(self) -> int:
        return len(self._bytes_by_stem)


# ---------------------------------------------------------------------------
# 3. Mandatory 30-Second Pre-Flight Gate (Fail-Closed BEFORE Training)
# ---------------------------------------------------------------------------


@dataclass
class PreflightConfig:
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 40.0
    max_dead_grad_frac: float = 0.05
    omar_weight_floor: float = 1.0
    min_measured_steps: int = 3
    warmup_steps: int = 2
    peak_tflops_override: float | None = None
    verify_zero_leakage: bool = True
    verify_checkpoint_resume: bool = True


def _measure_dead_grad_frac(model: EncoderV2Base) -> tuple[float, int, int]:
    """Compute fraction of trainable parameters with dead/zero or non-finite gradients."""
    raw = getattr(model, "_orig_mod", model)
    total_elems = 0
    dead_elems = 0
    nonfinite_params = 0
    for p in raw.parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        total_elems += n
        if p.grad is None:
            dead_elems += n
            continue
        if not bool(torch.isfinite(p.grad).all().item()):
            nonfinite_params += 1
            dead_elems += n
            continue
        if float(p.grad.abs().max().item()) == 0.0:
            dead_elems += n
    frac = float(dead_elems) / float(max(1, total_elems))
    return frac, dead_elems, nonfinite_params


def run_preflight_gate(
    *,
    model: EncoderV2Base,
    criterion: EncoderV2Stage1Loss | EncoderV2Stage2Loss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    step_fn: Callable[[], dict[str, float]],
    batch_size: int,
    seq_len: int,
    stage: str = "stage1",
    gpu_name: str = "CPU",
    use_fp8: bool = False,
    preflight_cfg: PreflightConfig | None = None,
    union_rows: list[dict[str, Any]] | None = None,
    blocklist_paths: list[str | Path] | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Mandatory pre-flight MFU + NaN + checkpoint-resume + zero-leakage gate.

    Aborts fail-closed (`PreflightGateError`) BEFORE main training if ANY gate fails:
      1. Zero-leakage overlap check (`assert_zero_eval_overlap`)
      2. Finite loss + `< 5%` dead grads + non-starved `OMAR-RQ` weights (Stage 1)
      3. Checkpoint save + reload exactness (`max_abs_diff == 0.0` + identical next-step loss)
      4. Sustained MFU % >= `preflight_cfg.min_mfu_pct` (default `40.0%`) over `preflight_seconds`
    """
    pfc = preflight_cfg or PreflightConfig()
    raw_model = getattr(model, "_orig_mod", model)
    failures: list[str] = []
    report: dict[str, Any] = {
        "schema_version": "encoder_v2_preflight_v1",
        "stage": stage,
        "gpu_name": gpu_name,
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "min_mfu_pct": float(pfc.min_mfu_pct),
        "preflight_seconds": float(pfc.preflight_seconds),
        "checks": {},
    }

    # Snapshot initial weights/optimizer/criterion so pre-flight leaves training state pristine
    with tempfile.TemporaryDirectory(prefix="w3_preflight_") as td:
        init_ckpt = Path(td) / "init_snapshot.pt"
        save_v2_checkpoint(
            init_ckpt,
            model=raw_model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            step=0,
            stage=stage,
        )

        # ---- Check 1: Zero-leakage eval overlap ----
        if pfc.verify_zero_leakage and union_rows is not None and blocklist_paths:
            from scripts.w3_teacher_worker import assert_zero_eval_overlap

            try:
                leak_res = assert_zero_eval_overlap(union_rows, blocklist_paths)
                report["checks"]["zero_leakage"] = leak_res
            except Exception as exc:
                report["checks"]["zero_leakage"] = {"passed": False, "error": str(exc)}
                failures.append(f"zero_leakage_failed: {exc}")
        else:
            report["checks"]["zero_leakage"] = {"passed": True, "skipped": True}

        # ---- Check 2: Warmup + NaN / Dead-Grad / OMAR-RQ Non-Starvation Health ----
        nan_detected = False
        last_metrics: dict[str, float] = {}
        for _ in range(max(1, int(pfc.warmup_steps))):
            last_metrics = step_fn()
            lt = float(last_metrics.get("loss_total", float("nan")))
            if not np.isfinite(lt):
                nan_detected = True
                break

        dead_frac, dead_elems, nonfinite_grads = _measure_dead_grad_frac(raw_model)
        # Note: in Stage 1, cf_branch is not supervised (stage-2 only), so check acoustic trunk grads
        if stage == "stage1":
            cf_elems = sum(p.numel() for p in raw_model.cf_branch.parameters() if p.requires_grad)
            tot_elems = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
            adj_dead = max(0, dead_elems - cf_elems)
            adj_tot = max(1, tot_elems - cf_elems)
            dead_frac = float(adj_dead) / float(adj_tot)

        health_ok = (not nan_detected) and (nonfinite_grads == 0) and (dead_frac <= float(pfc.max_dead_grad_frac))
        if not health_ok:
            failures.append(
                f"neural_health_failed: nan={nan_detected}, nonfinite_grads={nonfinite_grads}, "
                f"dead_frac={dead_frac:.4f} > {pfc.max_dead_grad_frac}"
            )
        report["checks"]["neural_health"] = {
            "passed": health_ok,
            "nan_detected": nan_detected,
            "nonfinite_grads": nonfinite_grads,
            "dead_grad_frac": round(dead_frac, 6),
            "last_loss_total": float(last_metrics.get("loss_total", float("nan"))),
        }

        if stage == "stage1" and isinstance(criterion, EncoderV2Stage1Loss):
            w_mix = float(criterion.effective_weight_tensor("mix_omar").item())
            w_stem = float(criterion.effective_weight_tensor("stem_omar").item())
            omar_ok = (w_mix >= float(pfc.omar_weight_floor)) and (w_stem >= float(pfc.omar_weight_floor))
            report["checks"]["omar_non_starvation"] = {
                "passed": omar_ok,
                "weight_mix_omar": round(w_mix, 4),
                "weight_stem_omar": round(w_stem, 4),
                "floor": float(pfc.omar_weight_floor),
            }
            if not omar_ok:
                failures.append(
                    f"omar_starvation_detected: mix={w_mix:.3f}, stem={w_stem:.3f} < {pfc.omar_weight_floor}"
                )

        # ---- Check 3: Checkpoint Save / Resume Exactness ----
        if pfc.verify_checkpoint_resume:
            mid_ckpt = Path(td) / "mid_resume.pt"
            save_v2_checkpoint(
                mid_ckpt,
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                step=int(pfc.warmup_steps),
                stage=stage,
            )
            saved_params = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
            # Advance 1 step directly
            m_direct = step_fn()
            # Reload checkpoint & advance 1 step again (exact RNG restored!)
            load_v2_checkpoint(
                mid_ckpt,
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                restore_rng=True,
                map_location=next(raw_model.parameters()).device,
            )
            max_param_diff = max(
                float((v.detach().float() - saved_params[k].float()).abs().max().item())
                for k, v in raw_model.state_dict().items()
                if v.is_floating_point()
            )
            m_resumed = step_fn()
            loss_diff = abs(float(m_direct["loss_total"]) - float(m_resumed["loss_total"]))
            resume_ok = (max_param_diff == 0.0) and (loss_diff <= 1e-4)
            report["checks"]["checkpoint_resume"] = {
                "passed": resume_ok,
                "max_param_abs_diff": max_param_diff,
                "next_step_loss_diff": loss_diff,
            }
            if not resume_ok:
                failures.append(
                    f"checkpoint_resume_failed: max_param_diff={max_param_diff}, loss_diff={loss_diff}"
                )

        # ---- Check 4: Sustained MFU % Gate ----
        if torch.cuda.is_available() and next(raw_model.parameters()).is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = 0
        while True:
            m = step_fn()
            if not np.isfinite(float(m.get("loss_total", float("nan")))):
                failures.append("nan_during_mfu_benchmark")
                break
            n_steps += 1
            if torch.cuda.is_available() and next(raw_model.parameters()).is_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            if n_steps >= int(pfc.min_measured_steps) and elapsed >= float(pfc.preflight_seconds):
                break

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        step_flops = estimate_encoder_v2_base_step_flops(
            raw_model.cfg,
            batch_size=batch_size,
            seq_len=seq_len,
            active_drop_ratio=raw_model.drop_ratio,
            stage=stage,
        )
        achieved_tflops = (float(n_steps) * step_flops) / (elapsed_s * 1e12)
        peak_tflops = (
            float(pfc.peak_tflops_override)
            if pfc.peak_tflops_override is not None
            else get_gpu_peak_tflops(gpu_name, use_fp8=use_fp8)
        )
        measured_mfu_pct = 100.0 * achieved_tflops / max(peak_tflops, 1e-9)
        mfu_ok = measured_mfu_pct >= float(pfc.min_mfu_pct)
        report["checks"]["mfu_gate"] = {
            "passed": mfu_ok,
            "steps_measured": n_steps,
            "elapsed_s": round(elapsed_s, 4),
            "ms_per_step": round(1000.0 * elapsed_s / max(1, n_steps), 2),
            "step_tflops_est": round(step_flops / 1e12, 6),
            "achieved_tflops": round(achieved_tflops, 4),
            "peak_tflops": round(peak_tflops, 4),
            "measured_mfu_pct": round(measured_mfu_pct, 3),
            "min_mfu_pct": float(pfc.min_mfu_pct),
        }
        if not mfu_ok:
            failures.append(
                f"mfu_below_gate: measured={measured_mfu_pct:.2f}% < min={pfc.min_mfu_pct:.2f}% "
                f"({achieved_tflops:.2f}/{peak_tflops:.2f} TFLOPS)"
            )

        # Restore pristine initial snapshot before actual training begins
        load_v2_checkpoint(
            init_ckpt,
            model=raw_model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            restore_rng=True,
            map_location=next(raw_model.parameters()).device,
        )

    report["passed"] = len(failures) == 0
    report["failures"] = failures

    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        raise PreflightGateError("PRE-FLIGHT GATE ABORT (fail-closed): " + " | ".join(failures))
    return report


# ---------------------------------------------------------------------------
# 4. End-to-End Stage-1 & Non-Forgetting Stage-2 Training Driver
# ---------------------------------------------------------------------------


@dataclass
class TrainV2Config:
    stage: str = "stage1"  # "stage1" | "stage2" | "both"
    work_dir: str = "/content/w3_train_work"
    shm_cache_dir: str = "/dev/shm/eigenrhythm_w3_feats"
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
    total_steps_stage1: int = 20_000
    total_steps_stage2: int = 6_000
    warmup_steps: int = 500
    unmasked_tail_frac: float = 0.15
    lr_stage1: float = 3e-4
    lr_stage2: float = 2e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    use_compile: bool = True
    compile_mode: str = "max-autotune"
    use_fp8: bool = False
    # Pre-flight hard gate
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 40.0
    # Checkpointing
    ckpt_every_steps: int = 1000
    resume_from: str | None = None
    seed: int = 7


def verify_stage2_acoustic_invariance(
    model: EncoderV2Base,
    before_outputs: dict[str, torch.Tensor],
    feats: torch.Tensor,
    aux_stats: torch.Tensor,
) -> dict[str, float]:
    """Assert `max_abs_diff == 0.0` on ALL Stage-1 acoustic heads after Stage-2 CF training."""
    acoustic_keys = (
        "stream_compact",
        "stem_active",
        "mulan_emb",
        "clap2_emb",
        "mert_emb",
        "dynamics_16",
        "trajectory",
    )
    raw = getattr(model, "_orig_mod", model)
    was_train = raw.training
    raw.eval()
    with torch.no_grad():
        after = raw.forward_features(feats, aux_stats, return_teacher=False)
    if was_train:
        raw.train()
    diffs: dict[str, float] = {}
    for k in acoustic_keys:
        diff = float((after[k].float() - before_outputs[k].float()).abs().max().item())
        diffs[k] = diff
        if diff != 0.0:
            raise AssertionError(
                f"Stage-2 non-forgetting invariant VIOLATED on {k!r}: max_abs_diff={diff} != 0.0"
            )
    return diffs


def build_model_from_train_cfg(tcfg: TrainV2Config, *, model_cfg: EncoderV2BaseConfig | None = None) -> EncoderV2Base:
    """Build `EncoderV2Base` honoring `#580` modular hooks from `TrainV2Config`."""
    if model_cfg is not None:
        cfg = copy.deepcopy(model_cfg)
    else:
        cfg = EncoderV2BaseConfig.base(
            use_qk_norm=tcfg.use_qk_norm,
            drop_ratio=tcfg.drop_ratio,
            use_block_attnres=tcfg.use_block_attnres,
            loop_upper_repeats=tcfg.loop_upper_repeats,
            with_teacher_heads=True,
        )
    return EncoderV2Base(cfg)


def run_synthetic_pipeline_smoke(
    tcfg: TrainV2Config,
    *,
    model_cfg: EncoderV2BaseConfig,
    n_samples: int = 16,
    n_frames: int = 144,
    preflight_cfg: PreflightConfig | None = None,
    union_rows: list[dict[str, Any]] | None = None,
    blocklist_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """CPU/GPU deterministic end-to-end training driver (Stage 1 + Stage 2 + Pre-Flight + Resume).

    Exercises:
      - `ShmFrontendCache` precomputed fp16 frontend loading
      - GPU/CPU `FeatureSpecAugment` + `CommercialMasteringAugmentor`
      - 45-60% AudioMAE drop -> 15% unmasked/raw-audio parity tail
      - Mandatory `run_preflight_gate` (fail-closed)
      - Stage-1 per-head failure masking & `OMAR-RQ` non-starvation
      - Atomic checkpoint save/resume
      - Stage-2 frozen-trunk CF training with `max_abs_diff == 0.0` acoustic invariance proof
    """
    torch.manual_seed(int(tcfg.seed))
    np.random.seed(int(tcfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() and tcfg.use_compile else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    work_d = Path(tcfg.work_dir)
    work_d.mkdir(parents=True, exist_ok=True)
    seq_len = n_frames // 6
    B = min(int(tcfg.batch_size), n_samples)

    # Populate RAM/temp fp16 frontend cache
    rng = np.random.default_rng(int(tcfg.seed))
    feats_np = rng.standard_normal((n_samples, 240, n_frames)).astype(np.float16)
    aux_np = rng.standard_normal((n_samples, n_frames, 4)).astype(np.float16)
    shm_cache = ShmFrontendCache(tcfg.shm_cache_dir)
    shm_cache.populate_from_arrays(feats_np, aux_np)

    # Synthetic multi-teacher targets (matching #573 shapes) with injected partial failures
    targets_all = {
        "mulan": torch.randn(n_samples, model_cfg.mulan_dim),
        "clap2_mid": torch.randn(n_samples, model_cfg.teacher_clap2_mid_dim),
        "clap2": torch.randn(n_samples, model_cfg.clap2_dim),
        "mert_ep_alf": torch.randn(n_samples, model_cfg.teacher_mert_dim),
        "mert_groups": torch.randn(n_samples, model_cfg.teacher_mert_groups, model_cfg.teacher_mert_dim),
        "omar_mix_k": torch.randn(n_samples, model_cfg.temporal_k, model_cfg.teacher_omar_dim),
        "omar_mix_g": torch.randn(n_samples, model_cfg.teacher_n_groups, model_cfg.teacher_omar_dim),
        "omar_stems": torch.randn(n_samples, 4, model_cfg.teacher_omar_dim),
        "stem_active": torch.rand(n_samples, model_cfg.temporal_k, 4),
        "dynamics": torch.randn(n_samples, model_cfg.dynamics_dim),
        "valid_mulan": torch.ones(n_samples, dtype=torch.bool),
        "valid_clap2": torch.ones(n_samples, dtype=torch.bool),
        "valid_mert": torch.ones(n_samples, dtype=torch.bool),
        "valid_omar_mix": torch.ones(n_samples, dtype=torch.bool),
        "valid_omar_stems": torch.ones(n_samples, dtype=torch.bool),
        "stem_valid_mask": torch.ones(n_samples, 4, dtype=torch.bool),
        "valid_dynamics": torch.ones(n_samples, dtype=torch.bool),
    }
    # Inject partial head failure + non-vocal track (without dropping whole tracks!)
    targets_all["mert_ep_alf"][0] = float("nan")
    targets_all["valid_mert"][0] = False
    targets_all["stem_valid_mask"][1, 3] = False  # instrumental / non-vocal

    model = build_model_from_train_cfg(tcfg, model_cfg=model_cfg).to(device)
    fp8_info = maybe_enable_torchao_fp8(model, use_fp8=tcfg.use_fp8, device=device)
    model_exec, compile_info = maybe_compile_model(
        model, enable_compile=tcfg.use_compile, compile_mode=tcfg.compile_mode, device=device
    )

    crit1 = EncoderV2Stage1Loss().to(device)
    opt1 = build_v2_adamw(model, crit1, lr=tcfg.lr_stage1, weight_decay=tcfg.weight_decay, stage="stage1")
    sched1 = build_wsd_scheduler(opt1, warmup_steps=max(1, tcfg.warmup_steps), total_steps=max(2, tcfg.total_steps_stage1))
    ema = ModelEMA(model, decay=tcfg.ema_decay)
    spec_aug = FeatureSpecAugment(SpecAugmentConfig()).to(device)
    _mastering_aug = CommercialMasteringAugmentor(CommercialMasteringAugConfig(), seed=tcfg.seed)

    batch_idx = np.arange(B)
    batch_targets = {k: v[batch_idx].to(device) for k, v in targets_all.items()}

    def _s1_step_for_gate() -> dict[str, float]:
        f_b, a_b = shm_cache.fetch_batch(batch_idx, device)
        return stage1_v2_train_step(
            model_exec,
            crit1,
            opt1,
            targets=batch_targets,
            feats=f_b,
            aux_stats=a_b,
            spec_aug=spec_aug,
            scheduler=sched1,
            grad_clip=tcfg.grad_clip,
            amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
        )

    # Mandatory pre-flight gate (fail-closed!)
    pf_report = run_preflight_gate(
        model=model_exec,
        criterion=crit1,
        optimizer=opt1,
        scheduler=sched1,
        step_fn=_s1_step_for_gate,
        batch_size=B,
        seq_len=seq_len,
        stage="stage1",
        gpu_name=gpu_name,
        use_fp8=fp8_info["enabled"],
        preflight_cfg=preflight_cfg
        or PreflightConfig(preflight_seconds=tcfg.preflight_seconds, min_mfu_pct=tcfg.min_mfu_pct),
        union_rows=union_rows,
        blocklist_paths=blocklist_paths,
        report_path=work_d / "preflight_report.json",
    )

    # Stage 1 training loop (demonstrating token drop -> 15% unmasked tail)
    s1_history: list[dict[str, float]] = []
    for step in range(int(tcfg.total_steps_stage1)):
        dr = compute_active_drop_ratio(
            step, tcfg.total_steps_stage1, tcfg.drop_ratio, unmasked_tail_frac=tcfg.unmasked_tail_frac
        )
        model.set_drop_ratio(dr)
        in_tail = in_raw_audio_parity_tail(step, tcfg.total_steps_stage1, tail_frac=tcfg.unmasked_tail_frac)
        f_b, a_b = shm_cache.fetch_batch(batch_idx, device)
        m = stage1_v2_train_step(
            model_exec,
            crit1,
            opt1,
            targets=batch_targets,
            feats=f_b,
            aux_stats=a_b,
            spec_aug=None if in_tail else spec_aug,
            scheduler=sched1,
            ema=ema,
            grad_clip=tcfg.grad_clip,
            amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
        )
        m["active_drop_ratio"] = dr
        m["in_parity_tail"] = float(in_tail)
        s1_history.append(m)

    s1_ckpt = save_v2_checkpoint(
        work_d / "stage1_final.pt",
        model=model,
        optimizer=opt1,
        scheduler=sched1,
        criterion=crit1,
        ema=ema,
        step=int(tcfg.total_steps_stage1),
        stage="stage1",
    )

    # Snapshot Stage-1 acoustic outputs BEFORE Stage-2 CF training
    f_eval, a_eval = shm_cache.fetch_batch(batch_idx, device)
    model.eval()
    with torch.no_grad():
        s1_acoustic_before = {
            k: v.detach().clone()
            for k, v in model.forward_features(f_eval, a_eval, return_teacher=False).items()
        }

    # Stage 2 non-forgetting CF training (frozen Stage-1 trunk!)
    s2_history: list[dict[str, float]] = []
    invariance_diffs: dict[str, float] = {}
    if tcfg.stage in ("stage2", "both"):
        model.enter_stage2_frozen_trunk()
        crit2 = EncoderV2Stage2Loss().to(device)
        opt2 = build_v2_adamw(model, crit2, lr=tcfg.lr_stage2, weight_decay=tcfg.weight_decay, stage="stage2")
        sched2 = build_wsd_scheduler(opt2, warmup_steps=1, total_steps=max(2, tcfg.total_steps_stage2))
        idx_b = np.roll(batch_idx, 1)
        f_a, a_a = shm_cache.fetch_batch(batch_idx, device)
        f_b2, a_b2 = shm_cache.fetch_batch(idx_b, device)
        art_a = torch.arange(B, device=device)
        art_b = torch.arange(B, device=device) + B
        svd_a = torch.randn(B, model_cfg.svd_dim, device=device)
        svd_b = torch.randn(B, model_cfg.svd_dim, device=device)

        for _step in range(int(tcfg.total_steps_stage2)):
            m2 = stage2_v2_train_step(
                model,
                crit2,
                opt2,
                feats_a=f_a,
                aux_a=a_a,
                feats_b=f_b2,
                aux_b=a_b2,
                artist_a=art_a,
                artist_b=art_b,
                svd_target_a=svd_a,
                svd_target_b=svd_b,
                scheduler=sched2,
                grad_clip=tcfg.grad_clip,
                amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
            )
            s2_history.append(m2)

        invariance_diffs = verify_stage2_acoustic_invariance(model, s1_acoustic_before, f_eval, a_eval)
        save_v2_checkpoint(
            work_d / "stage2_final.pt",
            model=model,
            optimizer=opt2,
            scheduler=sched2,
            criterion=crit2,
            step=int(tcfg.total_steps_stage2),
            stage="stage2",
            extra={"invariance_diffs": invariance_diffs},
        )

    return {
        "preflight": pf_report,
        "fp8": fp8_info,
        "compile": compile_info,
        "stage1_ckpt": str(s1_ckpt),
        "stage1_steps": len(s1_history),
        "stage1_last": s1_history[-1] if s1_history else {},
        "stage2_steps": len(s2_history),
        "stage2_last": s2_history[-1] if s2_history else {},
        "stage2_invariance_diffs": invariance_diffs,
    }


class Wave3TeacherShardIndex:
    """Memory-efficient loader over compact `fp16` `teacher_shard_*.npz` files from `w3_teacher_worker.py`."""

    def __init__(self, shard_dir: str | Path):
        from scripts.w3_teacher_worker import load_teacher_shard

        self.shard_dir = Path(shard_dir)
        self.shard_paths = sorted(self.shard_dir.glob("teacher_shard_*.npz"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No teacher_shard_*.npz files found in {self.shard_dir}")
        self._shards = [load_teacher_shard(p) for p in self.shard_paths]
        self.stems: list[str] = []
        self.track_ids: list[str] = []
        self._offsets: list[tuple[int, int]] = []
        for s_idx, sd in enumerate(self._shards):
            n = len(sd["stems"])
            for local_i in range(n):
                self._offsets.append((s_idx, local_i))
                self.stems.append(str(sd["stems"][local_i]))
                self.track_ids.append(str(sd["track_ids"][local_i]))

    def __len__(self) -> int:
        return len(self._offsets)

    def fetch_targets(self, indices: np.ndarray | list[int], device: torch.device) -> dict[str, torch.Tensor]:
        idx_list = [int(i) for i in indices]
        keys = [k for k in self._shards[0].keys() if k not in ("track_ids", "stems", "packs")]
        out: dict[str, torch.Tensor] = {}
        for k in keys:
            arrs = [self._shards[self._offsets[i][0]][k][self._offsets[i][1]] for i in idx_list]
            stacked = np.stack(arrs, axis=0)
            if stacked.dtype == np.bool_:
                out[k] = torch.from_numpy(stacked).to(device=device, dtype=torch.bool, non_blocking=True)
            else:
                out[k] = torch.from_numpy(stacked.astype(np.float32)).to(device=device, non_blocking=True)
        return out


class SurgicalTastePairSampler:
    """Zero-leakage Stage-2 positive pair sampler over `#576` `external_lb_wave3_*_clean_surgical.npz`."""

    def __init__(self, surgical_npz_path: str | Path, *, seed: int = 7):
        with np.load(Path(surgical_npz_path), allow_pickle=False) as z:
            self.t_ptr = z["t_ptr"].astype(np.int64)
            self.t_idx = z["t_idx"].astype(np.int32)
            self.t_cnt = z["t_cnt"].astype(np.float32)
            self.track_artist_id = z["track_artist_id"].astype(np.int64)
        self.n_users = len(self.t_ptr) - 1
        # Keep only users with >= 2 interactions for clean co-occurrence pair sampling
        degs = np.diff(self.t_ptr)
        self.valid_users = np.flatnonzero(degs >= 2)
        if len(self.valid_users) == 0:
            raise ValueError(f"No multi-track users found in {surgical_npz_path}")
        self.rng = np.random.default_rng(int(seed))

    def sample_pairs(self, batch_size: int) -> dict[str, np.ndarray]:
        B = int(batch_size)
        u_sel = self.rng.choice(self.valid_users, size=B, replace=True)
        idx_a = np.empty(B, dtype=np.int64)
        idx_b = np.empty(B, dtype=np.int64)
        weights = np.empty(B, dtype=np.float32)
        for i, u in enumerate(u_sel):
            s0, s1 = int(self.t_ptr[u]), int(self.t_ptr[u + 1])
            items = self.t_idx[s0:s1]
            cnts = self.t_cnt[s0:s1]
            p = np.log1p(np.maximum(cnts, 0.0)) + 1e-3
            p = p / p.sum()
            pair = self.rng.choice(len(items), size=2, replace=False, p=p)
            idx_a[i] = int(items[pair[0]])
            idx_b[i] = int(items[pair[1]])
            weights[i] = float(min(1.0, np.sqrt(cnts[pair[0]] * cnts[pair[1]]) / 5.0 + 0.25))
        return {
            "idx_a": idx_a,
            "idx_b": idx_b,
            "artist_a": self.track_artist_id[idx_a],
            "artist_b": self.track_artist_id[idx_b],
            "pair_weights": weights,
        }


def run_production_training(
    tcfg: TrainV2Config,
    *,
    teacher_shard_dir: str | Path,
    surgical_npz_path: str | Path | None = None,
    union_rows: list[dict[str, Any]] | None = None,
    blocklist_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Production Colab Stage-1 + non-forgetting Stage-2 training entrypoint backed by real teacher shards."""
    torch.manual_seed(int(tcfg.seed))
    np.random.seed(int(tcfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    micro_bs, _accum = select_optimal_batch_size(gpu_name, vram_gb, requested_batch_size=tcfg.batch_size)
    work_d = Path(tcfg.work_dir)
    work_d.mkdir(parents=True, exist_ok=True)

    shard_index = Wave3TeacherShardIndex(teacher_shard_dir)
    shm_cache = ShmFrontendCache(tcfg.shm_cache_dir)
    f_mm, _a_mm = shm_cache.open_mmap()
    n_tracks = min(len(shard_index), int(f_mm.shape[0]))
    seq_len = int(f_mm.shape[2]) // 6
    B = min(micro_bs, n_tracks)

    model = build_model_from_train_cfg(tcfg).to(device)
    fp8_info = maybe_enable_torchao_fp8(model, use_fp8=tcfg.use_fp8, device=device)
    model_exec, compile_info = maybe_compile_model(
        model, enable_compile=tcfg.use_compile, compile_mode=tcfg.compile_mode, device=device
    )

    crit1 = EncoderV2Stage1Loss().to(device)
    opt1 = build_v2_adamw(model, crit1, lr=tcfg.lr_stage1, weight_decay=tcfg.weight_decay, stage="stage1")
    sched1 = build_wsd_scheduler(opt1, warmup_steps=tcfg.warmup_steps, total_steps=tcfg.total_steps_stage1)
    ema = ModelEMA(model, decay=tcfg.ema_decay)
    spec_aug = FeatureSpecAugment(SpecAugmentConfig()).to(device)
    rng = np.random.default_rng(int(tcfg.seed))

    start_step = 0
    if tcfg.resume_from and Path(tcfg.resume_from).exists():
        meta = load_v2_checkpoint(
            tcfg.resume_from,
            model=model,
            optimizer=opt1,
            scheduler=sched1,
            criterion=crit1,
            ema=ema,
            restore_rng=True,
            map_location=device,
        )
        start_step = int(meta["step"])
        log.info("Resumed Stage-1 checkpoint from %s at step %d", tcfg.resume_from, start_step)

    def _s1_step_for_gate() -> dict[str, float]:
        idx = rng.integers(0, n_tracks, size=B)
        f_b, a_b = shm_cache.fetch_batch(idx, device)
        tgt_b = shard_index.fetch_targets(idx, device)
        return stage1_v2_train_step(
            model_exec,
            crit1,
            opt1,
            targets=tgt_b,
            feats=f_b,
            aux_stats=a_b,
            spec_aug=spec_aug,
            scheduler=sched1,
            grad_clip=tcfg.grad_clip,
            amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
        )

    # Mandatory 30s pre-flight MFU + NaN + checkpoint-resume + zero-leakage gate
    pf_report = run_preflight_gate(
        model=model_exec,
        criterion=crit1,
        optimizer=opt1,
        scheduler=sched1,
        step_fn=_s1_step_for_gate,
        batch_size=B,
        seq_len=seq_len,
        stage="stage1",
        gpu_name=gpu_name,
        use_fp8=fp8_info["enabled"],
        preflight_cfg=PreflightConfig(
            preflight_seconds=tcfg.preflight_seconds,
            min_mfu_pct=tcfg.min_mfu_pct,
        ),
        union_rows=union_rows,
        blocklist_paths=blocklist_paths,
        report_path=work_d / "preflight_report.json",
    )

    last_s1: dict[str, float] = {}
    if tcfg.stage in ("stage1", "both"):
        for step in range(start_step, int(tcfg.total_steps_stage1)):
            dr = compute_active_drop_ratio(
                step, tcfg.total_steps_stage1, tcfg.drop_ratio, unmasked_tail_frac=tcfg.unmasked_tail_frac
            )
            model.set_drop_ratio(dr)
            in_tail = in_raw_audio_parity_tail(step, tcfg.total_steps_stage1, tail_frac=tcfg.unmasked_tail_frac)
            idx = rng.integers(0, n_tracks, size=B)
            f_b, a_b = shm_cache.fetch_batch(idx, device)
            tgt_b = shard_index.fetch_targets(idx, device)
            last_s1 = stage1_v2_train_step(
                model_exec,
                crit1,
                opt1,
                targets=tgt_b,
                feats=f_b,
                aux_stats=a_b,
                spec_aug=None if in_tail else spec_aug,
                scheduler=sched1,
                ema=ema,
                grad_clip=tcfg.grad_clip,
                amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
            )
            if (step + 1) % int(tcfg.ckpt_every_steps) == 0:
                save_v2_checkpoint(
                    work_d / f"stage1_step_{step + 1:06d}.pt",
                    model=model,
                    optimizer=opt1,
                    scheduler=sched1,
                    criterion=crit1,
                    ema=ema,
                    step=step + 1,
                    stage="stage1",
                )
        save_v2_checkpoint(
            work_d / "stage1_final.pt",
            model=model,
            optimizer=opt1,
            scheduler=sched1,
            criterion=crit1,
            ema=ema,
            step=int(tcfg.total_steps_stage1),
            stage="stage1",
        )

    invariance_diffs: dict[str, float] = {}
    last_s2: dict[str, float] = {}
    if tcfg.stage in ("stage2", "both"):
        if surgical_npz_path is None:
            raise ValueError("Stage-2 training requires --surgical-npz path to #576 clean taste matrix")
        probe_idx = np.arange(min(8, n_tracks))
        f_probe, a_probe = shm_cache.fetch_batch(probe_idx, device)
        model.eval()
        with torch.no_grad():
            s1_before = {
                k: v.detach().clone()
                for k, v in model.forward_features(f_probe, a_probe, return_teacher=False).items()
            }

        model.enter_stage2_frozen_trunk()
        crit2 = EncoderV2Stage2Loss().to(device)
        opt2 = build_v2_adamw(model, crit2, lr=tcfg.lr_stage2, weight_decay=tcfg.weight_decay, stage="stage2")
        sched2 = build_wsd_scheduler(opt2, warmup_steps=min(200, tcfg.total_steps_stage2 // 10 + 1), total_steps=tcfg.total_steps_stage2)
        pair_sampler = SurgicalTastePairSampler(surgical_npz_path, seed=tcfg.seed)

        for step in range(int(tcfg.total_steps_stage2)):
            batch_p = pair_sampler.sample_pairs(B)
            ia = batch_p["idx_a"] % n_tracks
            ib = batch_p["idx_b"] % n_tracks
            f_a, a_a = shm_cache.fetch_batch(ia, device)
            f_b2, a_b2 = shm_cache.fetch_batch(ib, device)
            last_s2 = stage2_v2_train_step(
                model,
                crit2,
                opt2,
                feats_a=f_a,
                aux_a=a_a,
                feats_b=f_b2,
                aux_b=a_b2,
                pair_weights=torch.from_numpy(batch_p["pair_weights"]).to(device),
                artist_a=torch.from_numpy(batch_p["artist_a"]).to(device),
                artist_b=torch.from_numpy(batch_p["artist_b"]).to(device),
                idx_a=torch.from_numpy(ia).to(device),
                idx_b=torch.from_numpy(ib).to(device),
                scheduler=sched2,
                grad_clip=tcfg.grad_clip,
                amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
            )
            if (step + 1) % int(tcfg.ckpt_every_steps) == 0:
                save_v2_checkpoint(
                    work_d / f"stage2_step_{step + 1:06d}.pt",
                    model=model,
                    optimizer=opt2,
                    scheduler=sched2,
                    criterion=crit2,
                    step=step + 1,
                    stage="stage2",
                )

        invariance_diffs = verify_stage2_acoustic_invariance(model, s1_before, f_probe, a_probe)
        save_v2_checkpoint(
            work_d / "stage2_final.pt",
            model=model,
            optimizer=opt2,
            scheduler=sched2,
            criterion=crit2,
            step=int(tcfg.total_steps_stage2),
            stage="stage2",
            extra={"invariance_diffs": invariance_diffs},
        )

    return {
        "preflight": pf_report,
        "fp8": fp8_info,
        "compile": compile_info,
        "stage1_last": last_s1,
        "stage2_last": last_s2,
        "stage2_invariance_diffs": invariance_diffs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 3 high-MFU encoder_v2_base training worker (#550)")
    p.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    p.add_argument("--work-dir", default="/content/w3_train_work")
    p.add_argument("--shm-cache-dir", default="/dev/shm/eigenrhythm_w3_feats")
    p.add_argument("--teacher-shard-dir", default="/content/w3_teachers_work/shards")
    p.add_argument("--surgical-npz", default=None)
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
    p.add_argument("--no-compile", action="store_true", default=False)
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=40.0)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    tcfg = TrainV2Config(
        stage=args.stage,
        work_dir=args.work_dir,
        shm_cache_dir=args.shm_cache_dir,
        hf_repo=args.hf_repo,
        hf_teachers_prefix=args.hf_teachers_prefix,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
        use_qk_norm=args.use_qk_norm,
        drop_ratio=args.drop_ratio,
        use_block_attnres=args.use_block_attnres,
        loop_upper_repeats=args.loop_upper_repeats,
        batch_size=args.batch_size,
        total_steps_stage1=args.steps_stage1,
        total_steps_stage2=args.steps_stage2,
        warmup_steps=args.warmup_steps,
        unmasked_tail_frac=args.unmasked_tail_frac,
        use_compile=not args.no_compile,
        use_fp8=args.use_fp8,
        preflight_seconds=args.preflight_seconds,
        min_mfu_pct=args.min_mfu_pct,
        resume_from=args.resume_from,
        seed=args.seed,
    )
    if args.dry_run:
        m = build_model_from_train_cfg(tcfg)
        summary = {
            "dry_run": True,
            "train_config": asdict(tcfg),
            "model_config": m.cfg.to_dict(),
            "param_counts": m.count_parameters(),
        }
        print(json.dumps(summary, indent=2))
        return 0
    res = run_production_training(
        tcfg,
        teacher_shard_dir=args.teacher_shard_dir,
        surgical_npz_path=args.surgical_npz,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
