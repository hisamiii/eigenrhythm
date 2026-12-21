#!/usr/bin/env python3
"""Wave 3 High-MFU Training Worker & Hard Pre-Flight Gate for `encoder_v2_base` (`#550`).

Bakes in ALL 5 MFU upgrades + Adversarial Gate (`01f411d1`) fixes:
  1. `torch.compile(mode="max-autotune")` + `AdamW(fused=True)` + `UnwrappedModelEMA` (always
     updates from unwrapped `_orig_mod` so shadow keys never duplicate or go stale).
  2. `B=256-512` saturation on `A100`/`H100`/`G4` (+ optional `torchao` FP8 on H100/G4 SM>=8.9)
     with exact dense TFLOPS denominators (`RTX PRO 6000` / `BLACKWELL` = `500.0` BF16 / `1000.0` FP8).
  3. Zero-RAM-blowup NVMe audio storage (`TarAudioOffsetIndex` < 15 MB for 108k tracks + optional
     on-disk `DiskPcmMmapCache` int16 mmap when NVMe space allows) fed via persistent multi-process
     `torch.utils.data.DataLoader` (`persistent_workers=True`, `prefetch_factor=4`, `pin_memory=True`)
     + `AsyncCUDAPrefetcher` (`non_blocking=True`).
     - Direct 24 kHz `libopus` center-15s Ogg/Opus decode (bit-exact to `soundfile`, skips decoding
       unused audio, zero slow `scipy.signal.resample_poly`).
     - Strict `random_crop=False` in Stage-1 (`p7-07` alignment with `w3_teacher_worker.py` `[7.5s, 22.5s]`).
     - Batch-vectorized GPU `CommercialMasteringAugmentor` with exact `valid_dynamics=False` masking
       on loudness/limiter-augmented samples + 15% unmasked raw-audio parity tail.
  4. Zero-leakage train-split-only `TeacherWhitener` active on `omar_mix_k`, `omar_mix_g`,
     `omar_stems`, and `mert_groups` in Stage-1 train/val + persisted in checkpoint metadata.
  5. Mandatory 30-second pre-flight gate (`run_preflight_gate`):
       - Zero-leakage eval-blocklist assertion on REAL `union_rows` (`assert_zero_eval_overlap`)
       - NaN/Inf + `<5%` dead-gradient neural health + `OMAR-RQ` non-starvation weight check
       - Deterministic checkpoint save/reload exactness (restoring global `random`/`numpy`/`torch` RNG)
       - Sustained MFU % benchmark (`>= 40%` configurable); **FAIL-CLOSED ABORT** before training.

Stage-2 Non-Forgetting CF Alignment & Standalone `--stage stage2`:
  - Standalone `--stage stage2` skips ALL Stage-1 teacher shards, Wave 3 audio tars (31.88 GB),
    and Stage-1 preflight; loads ONLY the Stage-1 checkpoint, Stage-2 audio pack, and surgical NPZ.
  - Uses `AlignedStage2CFDataset` with an **exact verified `orig_idx <-> local_idx` bijection**
    against `phase7_v12/local_pack/bench_train_manifest.json` + `bench_audio_00..09.tar` +
    `stage2_cf_targets.npz` + `external_lb_wave3_p6_clean_surgical.npz` (NEVER `% n_tracks`!),
    asserting ZERO held-out R6 / `p6_holdout` / `eval_orig_ids` tracks!
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import logging
import math
import os
import queue
import random
import re
import shutil
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eigenrhythm.audio.center_decode import (
    _LibOpusCenterDecoder,
    decode_center_window_fast,
)
from eigenrhythm.device import (
    amp_device_type,
    resolve_torch_device,
    tpu_hardware_info,
    tpu_sync,
    xla_hardware_info,
    xla_sync,
)
from eigenrhythm.encoder_v2.distill import (
    ALL4_WHITENED_TEACHER_KEYS,
    CFOnlyModelEMA,
    CommercialMasteringAugConfig,
    CommercialMasteringAugmentor,
    CompiledPostBackwardStep,
    CompiledSingleGraphStage1Step,
    CompiledTeacherWhitener,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    SpecAugmentConfig,
    Stage1AcousticAnchorRef,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    Stage2CachedForwardLossModule,
    Stage2UnfrozenForwardLossModule,
    TeacherZCAWhitener,
    UnwrappedModelEMA,
    build_cosine_scheduler,
    build_stage1_anchor_reference,
    build_stage1_warmstart_cosine_scheduler,
    build_v2_adamw,
    build_wsd_scheduler,
    compute_active_drop_ratio,
    in_raw_audio_parity_tail,
    init_stage1_from_checkpoint,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_cached_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.hard_neg_miner import (
    HardNegativeTable,
    WidePairTable,
    load_wide_stage2_pairs,
    mine_teacher_hard_negatives,
    verify_hard_negative_table,
)
from eigenrhythm.encoder_v2.model import (
    EncoderV2Base,
    EncoderV2BaseConfig,
    estimate_encoder_v2_base_step_flops,
)
from scripts.w3_teacher_worker import (
    TeacherWhitener,
    ZeroLeakageViolationError,
    assert_zero_eval_overlap,
    build_wave3_union_manifest,
    ensure_local_metadata_file,
    load_teacher_shard,
)

log = logging.getLogger("w3_train_worker")

WHITENED_TEACHER_KEYS: tuple[str, ...] = (
    "omar_mix_k",
    "omar_mix_g",
    "omar_stems",
    "mert_groups",
)
WHITENED_TEACHER_KEYS_V22: tuple[str, ...] = ALL4_WHITENED_TEACHER_KEYS


def normalize_encoder_version(version: str | None) -> str:
    """Normalize encoder version string (`'v2.1'`, `'v2.2'`, `'v2.3'`, `'v2.3.1'`)."""
    raw = (version or "v2.1").strip().lower()
    if raw in ("v2.1", "v21", "2.1", "21"):
        return "v2.1"
    if raw in ("v2.2", "v22", "2.2", "22"):
        return "v2.2"
    if raw in ("v2.3", "v23", "2.3", "23"):
        return "v2.3"
    if raw in ("v2.3.1", "v231", "2.3.1", "231"):
        return "v2.3.1"
    raise ValueError(
        f"Unsupported encoder version {version!r}; expected 'v2.1', 'v2.2', 'v2.3', or 'v2.3.1'"
    )


class PreflightGateError(RuntimeError):
    """Fail-closed exception raised when any mandatory pre-flight MFU/health/leakage check fails."""


class Stage2AlignmentError(RuntimeError):
    """Raised if Stage-2 CF indices fail exact bijection or overlap held-out eval tracks."""


# ---------------------------------------------------------------------------
# 1. Exact GPU Peak Dense TFLOPS Table, Batch Saturation & Optional torchao FP8
# ---------------------------------------------------------------------------

# Official NVIDIA dense (non-sparse) tensor core TFLOPS for accurate MFU %
GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "RTX PRO 6000 BLACKWELL": 500.0,
    "RTX PRO 6000": 500.0,
    "BLACKWELL": 500.0,
    "G4": 500.0,
    "H200": 989.0,
    "H100": 989.0,
    "L40S": 362.0,
    "A100": 312.0,
    "L4": 121.0,
    "RADEON 8060S": 59.392,
    "8060S": 59.392,
    "TPU V6E": 918.0,
    "V6E1": 918.0,
    "TRILLIUM": 918.0,
    "TPU V5P": 459.0,
    "TPU V5E": 197.0,
    "V5E1": 197.0,
    "TPU": 197.0,
    "CPU": 0.5,
}

GPU_PEAK_FP8_TFLOPS: dict[str, float] = {
    "RTX PRO 6000 BLACKWELL": 1000.0,
    "RTX PRO 6000": 1000.0,
    "BLACKWELL": 1000.0,
    "G4": 1000.0,
    "H200": 1979.0,
    "H100": 1979.0,
    "L40S": 733.0,
}


def get_gpu_peak_tflops(gpu_name: str, *, use_fp8: bool = False) -> float:
    """Return exact dense tensor peak TFLOPS for MFU % denominator (longest-key-first match)."""
    upper = (gpu_name or "CPU").upper()
    table = GPU_PEAK_FP8_TFLOPS if use_fp8 else GPU_PEAK_BF16_TFLOPS
    for key in sorted(table.keys(), key=len, reverse=True):
        if key in upper:
            return float(table[key])
    for key in sorted(GPU_PEAK_BF16_TFLOPS.keys(), key=len, reverse=True):
        if key in upper:
            return float(GPU_PEAK_BF16_TFLOPS[key])
    return 312.0 if ("CUDA" in upper or "NVIDIA" in upper) else 0.5


def estimate_stage1_peak_vram_gb(
    batch_size: int,
    *,
    drop_ratio: float = 0.0,
) -> float:
    """Empirical peak VRAM estimate (GB) for compiled `encoder_v2.2 base` (`bf16`, `mode='default'`).

    Calibrated directly on Radeon 8060S (`B=32/64/128` masked `dr=0.60` -> `2.38 + 0.0724*B GB`;
    `B=32/64` unmasked `dr=0.00` -> `2.33 + 0.1529*B GB`). Used to prevent step-17k unmasked-tail
    OOM on 80GB H100 (`B=512` unmasked -> `~80.6 GB` OOM vs `B=384` -> `~61.0 GB` safe).
    """
    b = max(1, int(batch_size))
    dr = min(0.9, max(0.0, float(drop_ratio)))
    # Interpolate linearly in kept-token fraction (1 - dr) between dr=0.60 (0.40 kept) and dr=0.00 (1.00 kept)
    t_frac = max(0.0, min(1.0, ((1.0 - dr) - 0.40) / 0.60))
    gb_per_sample = 0.0724 + t_frac * (0.1529 - 0.0724)
    return 2.36 + gb_per_sample * float(b)


def select_optimal_batch_size(
    gpu_name: str,
    vram_gb: float,
    *,
    requested_batch_size: int | None = None,
    min_batch: int = 256,
    max_batch: int = 512,
    unmasked_safe: bool = False,
) -> tuple[int, int]:
    """Select `(micro_batch_size, grad_accum_steps)` saturating `B=256-512` on A100/H100/G4.

    When `unmasked_safe=True` (`v2.2` default), ensures the chosen micro-batch fits BOTH masked
    (`drop_ratio=0.60`) AND the final 15% unmasked tail (`drop_ratio=0.00`, `~153 MB/sample`)
    without OOMing at step 17k (`80GB` H100 -> `384`, `>=92GB` PRO 6000/H200 -> `512`,
    `48GB` G4/L40S -> `256`, `40GB` A100 -> `192`).
    """
    if requested_batch_size is not None and requested_batch_size > 0:
        req = int(requested_batch_size)
        if unmasked_safe and float(vram_gb) > 0.0:
            est_unmasked = estimate_stage1_peak_vram_gb(req, drop_ratio=0.0)
            if est_unmasked > 0.90 * float(vram_gb):
                log.warning(
                    "Requested batch_size=%d on %s (%.1f GB VRAM) projects %.1f GB peak VRAM during the "
                    "unmasked Stage-1 tail (dr=0.00), exceeding 90%% VRAM budget; pass --batch-size 0 / None "
                    "for automatic unmasked-safe sizing.",
                    req,
                    gpu_name,
                    float(vram_gb),
                    est_unmasked,
                )
        return req, 1
    upper = (gpu_name or "").upper()
    if unmasked_safe:
        if vram_gb >= 92.0 or "PRO 6000" in upper or "H200" in upper:
            return min(max_batch, 512), 1
        if vram_gb >= 75.0 or "H100" in upper or "80GB" in upper:
            return min(max_batch, 384), 1
        if vram_gb >= 45.0 or "G4" in upper or "L40" in upper:
            return max(min_batch, min(max_batch, 256)), 1
        if vram_gb >= 38.0 or "A100" in upper:
            return min(max_batch, 192), 1
        if vram_gb >= 28.0 or "V6E" in upper or "TRILLIUM" in upper:
            micro = min(max_batch, 128)
            accum = max(1, (min_batch + micro - 1) // micro)
            return micro, accum
        if "V5E" in upper or ("TPU" in upper and vram_gb < 28.0):
            # Empirically verified on live V5E1 (15.75 GiB HBM) with single-graph `gc=0`:
            # B=32 hits 48.3% compute / 40.7% E2E model MFU at 3.61 GiB scratch HBM (vs 7.23 GiB at B=64),
            # and adaptive tail subsplit (`B_tail=16`) runs T=240 at 41.4% MFU with 11.2 GiB free HBM.
            micro = min(max_batch, 32)
            accum = max(1, (min_batch + micro - 1) // micro)
            return micro, accum
        micro = 64 if vram_gb >= 14.0 else 32
        accum = max(1, (min_batch + micro - 1) // micro)
        return micro, accum
    if vram_gb >= 75.0 or "H100" in upper or "80GB" in upper or "PRO 6000" in upper:
        return min(max_batch, 512), 1
    if vram_gb >= 40.0 or "A100" in upper or "G4" in upper or "L40" in upper:
        return max(min_batch, min(max_batch, 256)), 1
    if vram_gb >= 28.0 or "V6E" in upper or "TRILLIUM" in upper:
        micro = min(max_batch, 192)
        accum = max(1, (min_batch + micro - 1) // micro)
        return micro, accum
    micro = 64 if vram_gb >= 16.0 else 32
    accum = max(1, (min_batch + micro - 1) // micro)
    return micro, accum


def select_tpu_tail_subsplit(gpu_name: str, vram_gb: float, micro_batch_size: int) -> int:
    """Return microbatch sub-split factor `k in {1, 2, 4}` for the unmasked `T=240` TPU tail.

    Preserves exact effective batch size (`grad_accum * k` microbatches of `B // k`) and exact
    sampler/prefetcher cadence while keeping single-graph `gc=0` transient HBM safely inside
    device HBM (`V5E1` 16 GiB: target `B_tail <= 24`, e.g. `B=32 -> 16x2`; `V6E1` 32 GiB:
    target `B_tail <= 64`, e.g. `B=128 -> 64x2`).
    """
    b = max(1, int(micro_batch_size))
    upper = (gpu_name or "").upper()
    is_v6e = float(vram_gb) >= 28.0 or "V6E" in upper or "TRILLIUM" in upper
    max_tail_b = 64 if is_v6e else 24
    if b <= max_tail_b:
        return 1
    for k in (2, 4):
        if (b % k == 0) and ((b // k) <= max_tail_b):
            return k
    return 2 if (b % 2 == 0) else 1


def resolve_stage2_batch_size(
    micro_bs: int,
    grad_accum: int,
    n_tracks: int,
    *,
    use_frozen_cache: bool,
    requested_stage2_batch_size: int | None = None,
    requested_batch_size: int | None = None,
    default_cached_batch_size: int = 256,
) -> int:
    """Select Stage-2 batch size without capping cached SigLIP2 runs to Stage-1 `micro_bs`.

    In cached Stage-2 (`use_frozen_cache=True`), the trunk is frozen and pre-extracted so only
    the lightweight `cf_branch` runs; capping to Stage-1 `micro_bs` (e.g. `32` on V5E1 or `128`
    on V6E1) silently shrinks the SigLIP2 in-batch negative pool. Use `requested_stage2_batch_size`
    if set, else `max(eff_bs, 256)` on auto-sized cached runs (or `max(requested_batch_size, eff_bs)`
    when an explicit `--batch-size` was passed), capped to `n_tracks`.
    """
    n_t = max(1, int(n_tracks))
    if requested_stage2_batch_size is not None and int(requested_stage2_batch_size) > 0:
        return min(int(requested_stage2_batch_size), n_t)
    if use_frozen_cache:
        eff_bs = max(1, int(micro_bs)) * max(1, int(grad_accum))
        if requested_batch_size is not None and int(requested_batch_size) > 0:
            target = max(int(requested_batch_size), eff_bs)
        else:
            target = max(eff_bs, int(default_cached_batch_size))
        return min(target, n_t)
    return min(max(1, int(micro_bs)), n_t)


def _is_stage1_preflight_in_tail(
    model: EncoderV2Base,
    *,
    start_step: int,
    total_steps: int,
    tail_frac: float,
) -> bool:
    """Return True when Stage-1 preflight runs unmasked (`drop_ratio <= 0` or resuming in tail)."""
    raw_m = getattr(model, "_orig_mod", model)
    if float(getattr(raw_m, "drop_ratio", 0.0)) <= 0.0:
        return True
    if int(start_step) > 0 and int(total_steps) > 0:
        return bool(
            in_raw_audio_parity_tail(int(start_step) + 1, int(total_steps), tail_frac=float(tail_frac))
        )
    return False


def _val_s2_selection_key(vm: dict[str, Any]) -> tuple[float, float] | None:
    """Compute fail-closed Stage-2 validation selection key `(primary, -val_loss_siglip)`.

    - Non-finite `val_mrr` (when present) fails closed (`None`) instead of falling back.
    - Non-finite `val_loss_siglip` maps to `-inf` (never `0.0`, which would beat positive finite losses).
    """
    if not vm:
        return None
    has_mrr = "val_mrr" in vm and vm["val_mrr"] is not None
    has_r10 = "val_r@10" in vm and vm["val_r@10"] is not None
    mrr = float(vm["val_mrr"]) if has_mrr else float("nan")
    r10 = float(vm["val_r@10"]) if has_r10 else float("nan")
    loss_raw = vm.get("val_loss_siglip")
    loss_s = float(loss_raw) if loss_raw is not None else float("nan")
    loss_tie = -loss_s if math.isfinite(loss_s) else float("-inf")
    if has_mrr:
        if not math.isfinite(mrr):
            return None
        return (mrr, loss_tie)
    if has_r10:
        if not math.isfinite(r10):
            return None
        return (r10, loss_tie)
    if math.isfinite(loss_s):
        return (-loss_s, float("-inf"))
    return None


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
    compile_mode: str = "default",
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    """Compile model with `torch.compile` on CUDA (`mode=compile_mode`) or native `torch_tpu` (`backend='tpu'`)."""
    info: dict[str, Any] = {"requested": bool(enable_compile), "enabled": False, "mode": compile_mode}
    if not enable_compile:
        info["reason"] = "disabled"
        return model, info
    if device.type == "tpu":
        try:
            compiled = torch.compile(model, backend="tpu", dynamic=False)
            info["enabled"] = True
            info["mode"] = "tpu"
            info["reason"] = "compiled_tpu"
            return compiled, info
        except Exception as exc:
            info["reason"] = f"compile_failed:{type(exc).__name__}"
            log.warning("torch.compile(backend='tpu') failed (%s); falling back to eager mode.", exc)
            return model, info
    if device.type != "cuda":
        info["reason"] = "skipped_on_xla" if device.type == "xla" else "skipped_on_cpu"
        return model, info
    try:
        compiled = torch.compile(model, mode=compile_mode, dynamic=False)
        info["enabled"] = True
        info["reason"] = "compiled"
        return compiled, info
    except Exception as exc:
        info["reason"] = f"compile_failed:{type(exc).__name__}"
        log.warning("torch.compile failed (%s); falling back to eager mode.", exc)
        return model, info


# ---------------------------------------------------------------------------
# 2. Fast Direct-24kHz Center-15s Decoder + Low-RAM Tar Offset Index & Optional NVMe Mmap
# ---------------------------------------------------------------------------
# Single source of truth lives in `eigenrhythm.audio.center_decode` (imported above).


class TarAudioOffsetIndex:
    """Tiny `< 25 MB` byte-offset index over `.tar` shards stored on NVMe disk (ZERO audio bytes in RAM!).

    Maps `track_key -> (tar_id: uint16, data_offset: int64, size: uint32)` (~11.7 MB for 108,088 tracks).
    Workers perform lock-free `os.pread(fd, size, offset)` reads directly from NVMe with per-worker
    cached file descriptors and zero tarfile re-opening.
    """

    def __init__(self) -> None:
        self.tar_paths: list[str] = []
        self.key_to_idx: dict[str, int] = {}
        self.keys: list[str] = []
        self.tar_ids: np.ndarray = np.empty((0,), dtype=np.uint16)
        self.offsets: np.ndarray = np.empty((0,), dtype=np.int64)
        self.sizes: np.ndarray = np.empty((0,), dtype=np.uint32)
        self._total_tar_payload_bytes: int = 0

    def index_tars(
        self,
        tar_paths: list[str | Path],
        *,
        allowed_keys: set[str] | None = None,
    ) -> int:
        """Scan tar headers ONCE and record `(tar_id, offset_data, size)` without loading audio bytes."""
        new_tar_ids: list[int] = []
        new_offsets: list[int] = []
        new_sizes: list[int] = []
        added = 0
        for tp in tar_paths:
            p = str(Path(tp).resolve())
            if p in self.tar_paths:
                tid = self.tar_paths.index(p)
            else:
                tid = len(self.tar_paths)
                self.tar_paths.append(p)
            with tarfile.open(p, "r") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    arc = member.name
                    stem = Path(arc).stem
                    if allowed_keys is not None and (arc not in allowed_keys and stem not in allowed_keys):
                        continue
                    key = arc if (allowed_keys is not None and arc in allowed_keys) else stem
                    if key in self.key_to_idx:
                        continue
                    idx = len(self.keys)
                    self.key_to_idx[key] = idx
                    self.keys.append(key)
                    new_tar_ids.append(tid)
                    new_offsets.append(int(member.offset_data))
                    new_sizes.append(int(member.size))
                    self._total_tar_payload_bytes += int(member.size)
                    added += 1

        if added > 0:
            self.tar_ids = np.concatenate([self.tar_ids, np.asarray(new_tar_ids, dtype=np.uint16)])
            self.offsets = np.concatenate([self.offsets, np.asarray(new_offsets, dtype=np.int64)])
            self.sizes = np.concatenate([self.sizes, np.asarray(new_sizes, dtype=np.uint32)])
        return added

    def has(self, key: str) -> bool:
        return str(key) in self.key_to_idx

    def __len__(self) -> int:
        return len(self.keys)

    def total_tar_payload_bytes(self) -> int:
        """Total compressed `.opus` bytes on disk across indexed entries (NOT resident in Python RAM!)."""
        return int(self._total_tar_payload_bytes)

    def index_memory_bytes(self) -> int:
        """Approximate Python+NumPy RAM footprint of this offset index (`<< 25 MB` for 108k tracks)."""
        arr_bytes = int(self.tar_ids.nbytes + self.offsets.nbytes + self.sizes.nbytes)
        dict_bytes = sys.getsizeof(self.key_to_idx) + sys.getsizeof(self.keys)
        str_bytes = sum(sys.getsizeof(k) for k in self.keys)
        return arr_bytes + dict_bytes + str_bytes

    def locate(self, key: str) -> tuple[str, int, int]:
        idx = self.key_to_idx[str(key)]
        return self.tar_paths[int(self.tar_ids[idx])], int(self.offsets[idx]), int(self.sizes[idx])

    def read_raw_bytes(self, key: str, *, fd_cache: dict[int, int] | None = None) -> bytes:
        idx = self.key_to_idx[str(key)]
        tid = int(self.tar_ids[idx])
        off = int(self.offsets[idx])
        sz = int(self.sizes[idx])
        if fd_cache is not None:
            fd = fd_cache.get(tid)
            if fd is None:
                fd = os.open(self.tar_paths[tid], os.O_RDONLY)
                fd_cache[tid] = fd
            return os.pread(fd, sz, off)
        fd = os.open(self.tar_paths[tid], os.O_RDONLY)
        try:
            return os.pread(fd, sz, off)
        finally:
            os.close(fd)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            tar_paths=np.asarray(self.tar_paths, dtype="U512"),
            keys=np.asarray(self.keys, dtype="U128"),
            tar_ids=self.tar_ids,
            offsets=self.offsets,
            sizes=self.sizes,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> TarAudioOffsetIndex:
        inst = cls()
        with np.load(Path(path), allow_pickle=False) as z:
            inst.tar_paths = [str(x) for x in z["tar_paths"].tolist()]
            inst.keys = [str(x) for x in z["keys"].tolist()]
            inst.tar_ids = z["tar_ids"].astype(np.uint16)
            inst.offsets = z["offsets"].astype(np.int64)
            inst.sizes = z["sizes"].astype(np.uint32)
            inst.key_to_idx = {k: i for i, k in enumerate(inst.keys)}
            inst._total_tar_payload_bytes = int(inst.sizes.sum(dtype=np.int64))
        return inst


def _decode_tar_chunk_to_mmap_worker(args: tuple[str, list[tuple[int, int, int]], str, int, int, int]) -> int:
    """Worker-process helper that decodes one tar's entries into an on-disk `int16` PCM memmap."""
    tar_path, items, mmap_path, total_n, n_samples, target_sr = args
    dec = _LibOpusCenterDecoder(target_sr=target_sr, max_samples=n_samples)
    fd = os.open(tar_path, os.O_RDONLY)
    mm = np.memmap(mmap_path, dtype=np.int16, mode="r+", shape=(total_n, 2, n_samples))
    wrote = 0
    try:
        for slot, off, sz in items:
            raw = os.pread(fd, sz, off)
            mm[slot] = decode_center_window_fast(
                raw,
                target_sr=target_sr,
                target_samples=n_samples,
                as_int16=True,
                opus_dec=dec,
            )
            wrote += 1
        mm.flush()
    finally:
        del mm
        os.close(fd)
        dec.close()
    return wrote


class DiskPcmMmapCache:
    """Optional NVMe on-disk `int16` center-15s PCM memmap (`0 MB` Python heap, `~20-45 ms` per `B=256`).

    Decoded ONCE in parallel via `libopus` 24 kHz center-15s decode (skipping unused audio), then
    read by persistent DataLoader workers via read-only `np.memmap`. Preserves raw stereo waveforms
    for GPU `CommercialMasteringAugmentor` + GPU `StereoMultiResFrontend` + 15% parity tail.
    """

    def __init__(self, cache_dir: str | Path, *, n_samples: int = 360_000, target_sr: int = 24_000):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.n_samples = int(n_samples)
        self.target_sr = int(target_sr)
        self.mmap_path = self.cache_dir / "center_pcm_int16.mmap"
        self.meta_path = self.cache_dir / "center_pcm_meta.json"
        self.keys: list[str] = []
        self.key_to_slot: dict[str, int] = {}
        self._mm: np.ndarray | None = None

    @staticmethod
    def estimate_disk_bytes(n_tracks: int, n_samples: int = 360_000) -> int:
        return int(n_tracks) * 2 * int(n_samples) * 2  # stereo int16 = 4 bytes/sample

    def build_from_tar_index(
        self,
        tar_index: TarAudioOffsetIndex,
        *,
        keys: list[str] | None = None,
        num_workers: int = 8,
        evict_source_tars: bool = False,
    ) -> dict[str, Any]:
        """Parallel one-time decode of indexed tar entries into NVMe `int16` memmap."""
        sel_keys = [k for k in (keys if keys is not None else tar_index.keys) if tar_index.has(k)]
        if not sel_keys:
            raise ValueError("DiskPcmMmapCache.build_from_tar_index received 0 matching keys")
        total_n = len(sel_keys)
        self.keys = list(sel_keys)
        self.key_to_slot = {k: i for i, k in enumerate(self.keys)}

        # Pre-size file on disk without dirtying main-process RAM pages!
        total_bytes = self.estimate_disk_bytes(total_n, self.n_samples)
        with open(self.mmap_path, "wb") as f:
            f.truncate(total_bytes)

        # Group jobs by tar_path in chunks of <= 128 items so even a single large tar parallelizes cleanly
        by_tar: dict[str, list[tuple[int, int, int]]] = {}
        for slot, k in enumerate(self.keys):
            tp, off, sz = tar_index.locate(k)
            by_tar.setdefault(tp, []).append((slot, off, sz))

        t0 = time.perf_counter()
        jobs: list[tuple[str, list[tuple[int, int, int]], str, int, int, int]] = []
        chunk_sz = 128
        for tp, items in by_tar.items():
            for c0 in range(0, len(items), chunk_sz):
                jobs.append((tp, items[c0 : c0 + chunk_sz], str(self.mmap_path), total_n, self.n_samples, self.target_sr))
        nw = max(1, min(int(num_workers), len(jobs)))
        wrote = 0
        if nw <= 1 or len(jobs) == 1:
            for j in jobs:
                wrote += _decode_tar_chunk_to_mmap_worker(j)
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                for w in ex.map(_decode_tar_chunk_to_mmap_worker, jobs):
                    wrote += int(w)

        if evict_source_tars:
            for tp in by_tar.keys():
                Path(tp).unlink(missing_ok=True)

        meta = {
            "n_tracks": total_n,
            "n_samples": self.n_samples,
            "target_sr": self.target_sr,
            "dtype": "int16",
            "keys": self.keys,
            "mmap_bytes": total_bytes,
            "build_s": round(time.perf_counter() - t0, 3),
        }
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self._mm = None
        return meta

    def load_meta(self) -> None:
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.n_samples = int(meta["n_samples"])
        self.target_sr = int(meta.get("target_sr", 24_000))
        self.keys = [str(k) for k in meta["keys"]]
        self.key_to_slot = {k: i for i, k in enumerate(self.keys)}
        self._mm = None

    def open_mmap(self) -> np.ndarray:
        if self._mm is None:
            self._mm = np.memmap(
                self.mmap_path, dtype=np.int16, mode="r", shape=(len(self.keys), 2, self.n_samples)
            )
        return self._mm

    def has(self, key: str) -> bool:
        return str(key) in self.key_to_slot

    def __len__(self) -> int:
        return len(self.keys)

    def read_int16(self, key: str) -> np.ndarray:
        mm = self.open_mmap()
        slot = self.key_to_slot[str(key)]
        return np.array(mm[slot], dtype=np.int16, copy=True)

    def index_memory_bytes(self) -> int:
        return sys.getsizeof(self.key_to_slot) + sys.getsizeof(self.keys) + sum(sys.getsizeof(k) for k in self.keys)


def _decode_tar_entries_batch_worker(args: tuple[str, list[tuple[int, int, int]], int, int]) -> list[tuple[int, np.ndarray]]:
    """Worker-process helper decoding a batch of `(slot, offset, size)` entries from one tar -> float32."""
    tar_path, items, n_samples, target_sr = args
    dec = _LibOpusCenterDecoder(target_sr=target_sr, max_samples=n_samples)
    fd = os.open(tar_path, os.O_RDONLY)
    out: list[tuple[int, np.ndarray]] = []
    try:
        for slot, off, sz in items:
            raw = os.pread(fd, sz, off)
            wav_i16 = decode_center_window_fast(
                raw,
                target_sr=target_sr,
                target_samples=n_samples,
                as_int16=True,
                opus_dec=dec,
            )
            out.append((slot, wav_i16))
    finally:
        os.close(fd)
        dec.close()
    return out


class DiskFrontendMmapCache:
    """Streaming NVMe flat-file `fp16` `StereoMultiResFrontend` cache (`74.7 GB` for 108k tracks, `<25 ms/step`).

    `StereoMultiResFrontend` is 100% stateless (0 learnable params) and produces `(240, T_frames)` +
    `(T_frames, 4)` `fp16` (`~702.7 KB/track` for 15s = 1,440 frames -> `~75.9 GB` total for 108,088
    Stage-1 tracks and `~5.46 GB` for 7,769 Stage-2 tracks).

    Streams ONE `.tar` shard at a time (decoding center-15s waveforms -> GPU/CPU `StereoMultiResFrontend`
    -> `os.pwrite` into flat NVMe files -> immediately unlinking temporary `.tar` shards), keeping peak
    Colab NVMe disk at `~76 GB` (leaving `>110 GB` free) and host RAM `< 2 GB`!
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        n_samples: int = 360_000,
        target_sr: int = 24_000,
        n_channels: int = 240,
        aux_dim: int = 4,
        hop_length: int = 250,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.n_samples = int(n_samples)
        self.target_sr = int(target_sr)
        self.n_channels = int(n_channels)
        self.aux_dim = int(aux_dim)
        self.hop_length = int(hop_length)
        self.n_frames = int(self.n_samples // self.hop_length)
        self.feats_path = self.cache_dir / "frontend_feats_fp16.bin"
        self.feats_u8_path = self.cache_dir / "frontend_feats_u8.bin"
        self.scales_f32_path = self.cache_dir / "frontend_scales_f32.bin"
        self.scales_f16_path = self.cache_dir / "frontend_scales_f16.bin"
        self.scales_path = self.scales_f32_path
        self.scales_dtype: str = "float32"
        self.aux_path = self.cache_dir / "frontend_aux_fp16.bin"
        self.meta_path = self.cache_dir / "frontend_meta.json"
        self.use_u8: bool = False
        self.keys: list[str] = []
        self.key_to_slot: dict[str, int] = {}

    @property
    def feats_row_bytes(self) -> int:
        return self.n_channels * self.n_frames * 2  # fp16

    @property
    def feats_u8_row_bytes(self) -> int:
        return self.n_channels * self.n_frames  # uint8

    @property
    def scales_elem_bytes(self) -> int:
        return 4 if self.scales_dtype == "float32" else 2

    @property
    def scales_row_bytes(self) -> int:
        return self.n_channels * 2 * self.scales_elem_bytes  # (n_channels, 2) [lo, scale]

    @property
    def aux_row_bytes(self) -> int:
        return self.n_frames * self.aux_dim * 2  # fp16

    @staticmethod
    def estimate_disk_bytes(
        n_tracks: int,
        n_samples: int = 360_000,
        *,
        hop_length: int = 250,
        quantize_u8: bool = False,
    ) -> int:
        n_frames = int(n_samples) // int(hop_length)
        if quantize_u8:
            return int(n_tracks) * (240 * n_frames + 240 * 8 + n_frames * 4 * 2)
        return int(n_tracks) * (240 * n_frames * 2 + n_frames * 4 * 2)

    def _resolve_u8_scales_meta(self, meta: dict[str, Any]) -> tuple[Path, str, int]:
        """Resolve `(scales_path, scales_dtype, scales_row_bytes)` supporting f32 and legacy f16 caches."""
        sd = str(meta.get("scales_dtype", "")).strip().lower()
        if sd == "float32" or (not sd and self.scales_f32_path.is_file()):
            return self.scales_f32_path, "float32", self.n_channels * 2 * 4
        if sd == "float16" or self.scales_f16_path.is_file():
            return self.scales_f16_path, "float16", self.n_channels * 2 * 2
        return self.scales_f32_path, "float32", self.n_channels * 2 * 4

    def _is_complete_on_disk(
        self, expected_keys: list[str], *, expected_contiguous_bands: bool = False
    ) -> bool:
        if not (self.meta_path.is_file() and self.aux_path.is_file()):
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        meta_keys = meta.get("keys")
        if meta_keys != expected_keys:
            return False
        n_exp = len(expected_keys)
        if int(meta.get("n_written", n_exp)) != n_exp:
            return False
        present_keys = meta.get("present_keys")
        if present_keys is not None and list(present_keys) != expected_keys:
            return False
        if int(meta.get("n_frames", -1)) != self.n_frames:
            return False
        if bool(meta.get("contiguous_energy_bands", False)) != bool(expected_contiguous_bands):
            return False
        exp_a = n_exp * self.aux_row_bytes
        if self.aux_path.stat().st_size != exp_a:
            return False
        if meta.get("dtype") == "uint8_per_channel":
            sc_path, _sc_dtype, sc_row_b = self._resolve_u8_scales_meta(meta)
            if not (self.feats_u8_path.is_file() and sc_path.is_file()):
                return False
            exp_u8 = n_exp * self.feats_u8_row_bytes
            exp_sc = n_exp * sc_row_b
            return (
                self.feats_u8_path.stat().st_size == exp_u8
                and sc_path.stat().st_size == exp_sc
            )
        if not self.feats_path.is_file():
            return False
        exp_f = n_exp * self.feats_row_bytes
        return self.feats_path.stat().st_size == exp_f

    def build_streaming(
        self,
        *,
        tar_sources: list[str | Path],
        keys: list[str],
        frontend: torch.nn.Module,
        device: torch.device = torch.device("cpu"),
        tar_fetcher: Callable[[str | Path, Path], Path] | None = None,
        unlink_after_tar: bool = False,
        batch_size: int = 64,
        num_workers: int = 8,
        quantize_u8: bool = False,
    ) -> dict[str, Any]:
        """Stream ONE `.tar` at a time -> center-15s decode -> `StereoMultiResFrontend` -> `os.pwrite`.

        When `quantize_u8=True`, writes `uint8_per_channel` (`frontend_feats_u8.bin` +
        `frontend_scales_f16.bin`) directly in a single pass (~36.3 GiB / 108k tracks) without
        writing or double-reading the 74.7 GiB `float16` file.
        """
        dedup_keys = list(dict.fromkeys(str(k) for k in keys))
        if not dedup_keys:
            raise ValueError("DiskFrontendMmapCache.build_streaming received 0 keys")

        fe_contiguous = bool(getattr(frontend, "contiguous_energy_bands", False))
        if self._is_complete_on_disk(dedup_keys, expected_contiguous_bands=fe_contiguous):
            self.load_meta()
            disk_b = (
                int(self.feats_u8_path.stat().st_size + self.scales_path.stat().st_size + self.aux_path.stat().st_size)
                if self.use_u8
                else int(self.feats_path.stat().st_size + self.aux_path.stat().st_size)
            )
            return {
                "reused_existing": True,
                "n_tracks": len(self.keys),
                "n_frames": self.n_frames,
                "dtype": "uint8_per_channel" if self.use_u8 else "float16",
                "disk_bytes": disk_b,
                "tars_unlinked": 0,
            }

        self.keys = dedup_keys
        self.key_to_slot = {k: i for i, k in enumerate(self.keys)}
        self.use_u8 = bool(quantize_u8)
        if self.use_u8:
            self.scales_dtype = "float32"
            self.scales_path = self.scales_f32_path
        total_n = len(self.keys)

        # Pre-size flat binary files on disk without dirtying main-process RAM
        total_a_bytes = total_n * self.aux_row_bytes
        if self.use_u8:
            total_f_bytes = total_n * self.feats_u8_row_bytes
            total_sc_bytes = total_n * self.scales_row_bytes
            with open(self.feats_u8_path, "wb") as f:
                f.truncate(total_f_bytes)
            with open(self.scales_path, "wb") as f:
                f.truncate(total_sc_bytes)
        else:
            total_f_bytes = total_n * self.feats_row_bytes
            total_sc_bytes = 0
            with open(self.feats_path, "wb") as f:
                f.truncate(total_f_bytes)
        with open(self.aux_path, "wb") as f:
            f.truncate(total_a_bytes)

        fe = frontend.to(device).eval()
        feats_fd = os.open(self.feats_u8_path if self.use_u8 else self.feats_path, os.O_RDWR)
        scales_fd = os.open(self.scales_path, os.O_RDWR) if self.use_u8 else None
        aux_fd = os.open(self.aux_path, os.O_RDWR)
        tmp_dl_dir = self.cache_dir / "_tar_stream_tmp"
        if tar_fetcher is not None:
            tmp_dl_dir.mkdir(parents=True, exist_ok=True)

        written_slots: set[int] = set()
        tars_unlinked = 0
        t0 = time.perf_counter()
        nw = max(1, int(num_workers))
        bs = max(1, int(batch_size))

        try:
            for src in tar_sources:
                if tar_fetcher is not None:
                    local_tar = Path(tar_fetcher(src, tmp_dl_dir))
                else:
                    local_tar = Path(src)
                if not local_tar.is_file():
                    continue

                # Scan this single tar's headers for wanted slots
                tar_items: list[tuple[int, int, int]] = []
                with tarfile.open(local_tar, "r") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        arc = member.name
                        stem = Path(arc).stem
                        slot = self.key_to_slot.get(arc)
                        if slot is None:
                            slot = self.key_to_slot.get(stem)
                        if slot is None or slot in written_slots:
                            continue
                        tar_items.append((slot, int(member.offset_data), int(member.size)))

                if tar_items:
                    # Decode center-15s waveforms in parallel chunks -> GPU/CPU frontend -> os.pwrite
                    chunks = [tar_items[i : i + bs] for i in range(0, len(tar_items), bs)]
                    jobs = [(str(local_tar), ch, self.n_samples, self.target_sr) for ch in chunks]

                    def _flush_decoded(decoded_pairs: list[tuple[int, np.ndarray]]) -> None:
                        if not decoded_pairs:
                            return
                        slots_b = [p[0] for p in decoded_pairs]
                        wav_i16 = np.stack([p[1] for p in decoded_pairs], axis=0)  # (B, 2, n_samples)
                        wav_t = torch.from_numpy(wav_i16).to(device=device).float() * (1.0 / 32768.0)
                        with torch.no_grad():
                            f_t, a_t = fe(wav_t)
                        a_np = np.ascontiguousarray(a_t.to(dtype=torch.float16).cpu().numpy())
                        if self.use_u8:
                            assert scales_fd is not None
                            f_f32 = f_t.float()
                            lo = f_f32.amin(dim=-1, keepdim=True)
                            hi = f_f32.amax(dim=-1, keepdim=True)
                            span = hi - lo
                            scale = span.clamp_min(1e-6) / 255.0
                            # Exact 0.0 scale on constant/mono channels avoids subnormal noise; float32 preserves
                            # near-mono side_mel scales (e.g. 5e-4/255 = 1.96e-6) without float16 underflow!
                            scale_out = torch.where(span > 0.0, scale, torch.zeros_like(scale))
                            q_u8 = torch.where(
                                span > 0.0,
                                torch.round((f_f32 - lo) / scale).clamp(0.0, 255.0),
                                torch.zeros_like(f_f32),
                            ).to(torch.uint8)
                            ls_f32 = torch.cat([lo, scale_out], dim=-1).to(dtype=torch.float32)
                            q_np = np.ascontiguousarray(q_u8.cpu().numpy())
                            ls_np = np.ascontiguousarray(ls_f32.cpu().numpy())
                            for bi, sl in enumerate(slots_b):
                                os.pwrite(feats_fd, q_np[bi].tobytes(), sl * self.feats_u8_row_bytes)
                                os.pwrite(scales_fd, ls_np[bi].tobytes(), sl * self.scales_row_bytes)
                                os.pwrite(aux_fd, a_np[bi].tobytes(), sl * self.aux_row_bytes)
                                written_slots.add(sl)
                        else:
                            f_np = np.ascontiguousarray(f_t.to(dtype=torch.float16).cpu().numpy())
                            for bi, sl in enumerate(slots_b):
                                os.pwrite(feats_fd, f_np[bi].tobytes(), sl * self.feats_row_bytes)
                                os.pwrite(aux_fd, a_np[bi].tobytes(), sl * self.aux_row_bytes)
                                written_slots.add(sl)

                    if nw <= 1 or len(jobs) == 1:
                        for j in jobs:
                            _flush_decoded(_decode_tar_entries_batch_worker(j))
                    else:
                        with ProcessPoolExecutor(max_workers=min(nw, len(jobs))) as ex:
                            for dec_pairs in ex.map(_decode_tar_entries_batch_worker, jobs):
                                _flush_decoded(dec_pairs)

                    if self.use_u8:
                        _evict_page_cache(feats_fd, 0, total_f_bytes)

                if unlink_after_tar:
                    local_tar.unlink(missing_ok=True)
                    tars_unlinked += 1

            # Compact in-place so unwritten slots are NEVER indexed or left zero-filled on disk.
            # Swap-compaction copies only tail written rows into leading holes (O(missing) I/O!).
            n_written = len(written_slots)
            if n_written == 0:
                raise RuntimeError(
                    f"DiskFrontendMmapCache.build_streaming decoded 0/{total_n} requested keys from {len(tar_sources)} tar(s)"
                )
            if n_written < total_n:
                compact_keys = list(self.keys)
                holes = [i for i in range(n_written) if i not in written_slots]
                tail_written = [i for i in range(n_written, total_n) if i in written_slots]
                assert len(holes) == len(tail_written)
                f_row_b = self.feats_u8_row_bytes if self.use_u8 else self.feats_row_bytes
                for dst, src in zip(holes, tail_written):
                    os.pwrite(feats_fd, os.pread(feats_fd, f_row_b, src * f_row_b), dst * f_row_b)
                    if self.use_u8:
                        assert scales_fd is not None
                        os.pwrite(
                            scales_fd,
                            os.pread(scales_fd, self.scales_row_bytes, src * self.scales_row_bytes),
                            dst * self.scales_row_bytes,
                        )
                    os.pwrite(
                        aux_fd,
                        os.pread(aux_fd, self.aux_row_bytes, src * self.aux_row_bytes),
                        dst * self.aux_row_bytes,
                    )
                    compact_keys[dst] = self.keys[src]
                self.keys = compact_keys[:n_written]
                self.key_to_slot = {k: i for i, k in enumerate(self.keys)}
                total_f_bytes = n_written * f_row_b
                total_sc_bytes = (n_written * self.scales_row_bytes) if self.use_u8 else 0
                total_a_bytes = n_written * self.aux_row_bytes
                os.ftruncate(feats_fd, total_f_bytes)
                if self.use_u8 and scales_fd is not None:
                    os.ftruncate(scales_fd, total_sc_bytes)
                os.ftruncate(aux_fd, total_a_bytes)
                log.warning(
                    "DiskFrontendMmapCache compacted incomplete tar build: kept %d/%d written tracks (%d missing excluded)",
                    n_written,
                    total_n,
                    total_n - n_written,
                )
        except Exception:
            for p_bad in (self.feats_u8_path, self.feats_path, self.scales_path, self.aux_path, self.meta_path):
                p_bad.unlink(missing_ok=True)
            raise
        finally:
            os.close(feats_fd)
            if scales_fd is not None:
                os.close(scales_fd)
            os.close(aux_fd)
            if tar_fetcher is not None and tmp_dl_dir.exists():
                shutil.rmtree(tmp_dl_dir, ignore_errors=True)

        meta = {
            "n_tracks": len(self.keys),
            "n_requested": total_n,
            "n_written": len(self.keys),
            "n_missing": total_n - len(self.keys),
            "n_channels": self.n_channels,
            "n_frames": self.n_frames,
            "aux_dim": self.aux_dim,
            "n_samples": self.n_samples,
            "target_sr": self.target_sr,
            "contiguous_energy_bands": fe_contiguous,
            "dtype": "uint8_per_channel" if self.use_u8 else "float16",
            "scales_dtype": self.scales_dtype if self.use_u8 else None,
            "keys": self.keys,
            "present_keys": self.keys,
            "disk_bytes": total_f_bytes + total_sc_bytes + total_a_bytes,
            "tars_unlinked": tars_unlinked,
            "build_s": round(time.perf_counter() - t0, 3),
        }
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return meta

    def load_meta(self) -> None:
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.n_channels = int(meta["n_channels"])
        self.n_frames = int(meta["n_frames"])
        self.aux_dim = int(meta["aux_dim"])
        self.n_samples = int(meta.get("n_samples", self.n_frames * self.hop_length))
        self.target_sr = int(meta.get("target_sr", 24_000))
        sc_path, sc_dtype, _sc_row_b = self._resolve_u8_scales_meta(meta)
        self.scales_path = sc_path
        self.scales_dtype = sc_dtype
        self.use_u8 = (
            str(meta.get("dtype", "float16")) == "uint8_per_channel"
            and self.feats_u8_path.is_file()
            and self.scales_path.is_file()
        )
        raw_keys = [str(k) for k in meta["keys"]]
        present_raw = meta.get("present_keys")
        if present_raw is not None and len(present_raw) < len(raw_keys):
            # Legacy uncompacted cache on disk: strictly exclude unwritten slots from `keys` & `key_to_slot`
            present_set = {str(k) for k in present_raw}
            self.keys = [k for k in raw_keys if k in present_set]
            self.key_to_slot = {k: i for i, k in enumerate(raw_keys) if k in present_set}
        else:
            self.keys = raw_keys
            self.key_to_slot = {k: i for i, k in enumerate(self.keys)}

    def has(self, key: str) -> bool:
        return str(key) in self.key_to_slot

    def __len__(self) -> int:
        return len(self.keys)

    def read_pair_fp16(
        self,
        key: str,
        *,
        feats_fd: int | None = None,
        aux_fd: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read `(feats_fp16 (240, T_frames), aux_fp16 (T_frames, 4))` via lock-free `os.pread`."""
        slot = self.key_to_slot[str(key)]
        if self.use_u8:
            ufd = os.open(self.feats_u8_path, os.O_RDONLY)
            sfd = os.open(self.scales_path, os.O_RDONLY)
            own_a = aux_fd is None
            afd = os.open(self.aux_path, os.O_RDONLY) if own_a else aux_fd
            try:
                assert afd is not None
                qb = os.pread(ufd, self.feats_u8_row_bytes, slot * self.feats_u8_row_bytes)
                sb = os.pread(sfd, self.scales_row_bytes, slot * self.scales_row_bytes)
                ab = os.pread(afd, self.aux_row_bytes, slot * self.aux_row_bytes)
            finally:
                os.close(ufd)
                os.close(sfd)
                if own_a and afd is not None:
                    os.close(afd)
            q_t = torch.frombuffer(bytearray(qb), dtype=torch.uint8).view(self.n_channels, self.n_frames)
            sc_td = torch.float32 if self.scales_dtype == "float32" else torch.float16
            ls_t = torch.frombuffer(bytearray(sb), dtype=sc_td).view(self.n_channels, 2)
            f_t = (q_t.float() * ls_t[:, 1:2].float() + ls_t[:, 0:1].float()).to(torch.float16)
            a_t = torch.frombuffer(bytearray(ab), dtype=torch.float16).view(self.n_frames, self.aux_dim)
            return f_t, a_t
        own_f = feats_fd is None
        own_a = aux_fd is None
        ffd = os.open(self.feats_path, os.O_RDONLY) if own_f else feats_fd
        afd = os.open(self.aux_path, os.O_RDONLY) if own_a else aux_fd
        try:
            assert ffd is not None and afd is not None
            fb = os.pread(ffd, self.feats_row_bytes, slot * self.feats_row_bytes)
            ab = os.pread(afd, self.aux_row_bytes, slot * self.aux_row_bytes)
        finally:
            if own_f and ffd is not None:
                os.close(ffd)
            if own_a and afd is not None:
                os.close(afd)
        f_t = torch.frombuffer(bytearray(fb), dtype=torch.float16).view(self.n_channels, self.n_frames)
        a_t = torch.frombuffer(bytearray(ab), dtype=torch.float16).view(self.n_frames, self.aux_dim)
        return f_t, a_t

    def index_memory_bytes(self) -> int:
        return sys.getsizeof(self.key_to_slot) + sys.getsizeof(self.keys) + sum(sys.getsizeof(k) for k in self.keys)


def _evict_page_cache(fd: int, offset: int, length: int) -> None:
    """Best-effort hint to drop just-read bytes from Linux page cache so host RAM stays bounded."""
    if length <= 0:
        return
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        fadvise(fd, int(offset), int(length), int(dontneed))
    except OSError:
        pass


def _system_total_ram_bytes() -> int:
    """Return total system RAM in bytes (`os.sysconf`), or 0 if unavailable."""
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        if pages > 0 and page_sz > 0:
            return pages * page_sz
    except (ValueError, OSError, AttributeError):
        pass
    return 0


@dataclass
class _RamSlabBuffer:
    """Preallocated contiguous host-RAM buffer for one rolling frontend slab."""

    feats_u8: torch.Tensor | None
    feats_fp16: torch.Tensor | None
    scales_f16: torch.Tensor | None
    aux_fp16: torch.Tensor
    slab_id: int = -1
    n_valid: int = 0
    pos_array: np.ndarray | None = None


class RollingRamSlabPool:
    """Deterministic, zero-leakage overlapped rolling RAM-slab loader over `DiskFrontendMmapCache`.

    Eliminates page-cache thrash on low-RAM / slow-disk TPU VMs (e.g. Colab `V5E1` 47 GiB RAM +
    `~21 MB/s` persistent disk vs 35 GiB `frontend_feats_u8.bin`):
      1. Partitions ONLY the Stage-1 train positions (`train_stems`, strictly disjoint from val/eval!)
         into `K` balanced slabs of shuffled contiguous disk micro-blocks (`block_size=256` -> ~20 MB/s
         forward sequential reads while uniformly covering all packs/tars in every slab).
      2. Preallocates `min(K, A + 1)` reusable host-RAM buffers (`A` active + 1 background preload
         staging buffer; e.g. `K=6, A=3` -> `4 * ~5.9 GiB = ~23.6 GiB` peak, leaving ~13 GiB free on
         47 GiB VMs) and drops read blocks from OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`.
      3. Serves Stage-1 batches strictly from the `A` active RAM buffers (0 disk reads during steps).
      4. Every `swap_every_steps` optimizer steps (`R=1000`, ~10 min TPU compute), atomically swaps
         the oldest active slab with the asynchronously preloaded staging slab (~4.8 min disk load ->
         100% overlapped, 0 TPU stalls) and starts preloading the next slab in the background.
    """

    def __init__(
        self,
        fe_cache: DiskFrontendMmapCache,
        train_stems: list[str],
        *,
        n_slabs: int = 6,
        active_slabs: int = 3,
        swap_every_steps: int = 1000,
        tail_start_step: int | None = None,
        total_steps: int | None = None,
        block_size: int = 256,
        seed: int = 7,
        start_rotation: int = 0,
        evict_page_cache: bool = True,
        read_chunk_rows: int = 32,
        max_gap_rows: int = 4,
        progress_interval_s: float = 15.0,
    ):
        self.fe_cache = fe_cache
        self.use_u8 = bool(fe_cache.use_u8)
        self.scales_dtype = str(getattr(fe_cache, "scales_dtype", "float32"))
        self.n_channels = int(fe_cache.n_channels)
        self.n_frames = int(fe_cache.n_frames)
        self.aux_dim = int(fe_cache.aux_dim)
        self.feats_row_bytes = int(fe_cache.feats_row_bytes)
        self.feats_u8_row_bytes = int(fe_cache.feats_u8_row_bytes)
        self.scales_row_bytes = int(fe_cache.scales_row_bytes)
        self.aux_row_bytes = int(fe_cache.aux_row_bytes)
        self.feats_path = str(fe_cache.feats_path)
        self.feats_u8_path = str(fe_cache.feats_u8_path)
        self.scales_path = str(fe_cache.scales_path)
        self.aux_path = str(fe_cache.aux_path)

        pairs: list[tuple[int, int]] = []
        for pos, st in enumerate(train_stems):
            sl = fe_cache.key_to_slot.get(str(st))
            if sl is not None:
                pairs.append((int(pos), int(sl)))
        if not pairs:
            raise ValueError("RollingRamSlabPool received 0 train stems present in DiskFrontendMmapCache")

        self.n_tracks = len(pairs)
        self.n_slabs = max(1, min(int(n_slabs), self.n_tracks))
        self.active_slabs = max(1, min(int(active_slabs), self.n_slabs))
        self.rolling = self.active_slabs < self.n_slabs
        self.swap_every_steps = max(0, int(swap_every_steps))
        self.tail_start_step = None if tail_start_step is None else max(0, int(tail_start_step))
        self.total_steps = None if total_steps is None else max(0, int(total_steps))
        self.tail_swap_steps: int = self._compute_tail_swap_steps(
            self.n_slabs, self.swap_every_steps, self.tail_start_step, self.total_steps
        )
        self.evict_page_cache = bool(evict_page_cache)
        self.read_chunk_rows = max(1, int(read_chunk_rows))
        self.max_gap_rows = max(0, int(max_gap_rows))
        self.progress_interval_s = max(1.0, float(progress_interval_s))
        self.seed = int(seed)

        # Group train pairs into contiguous on-disk slot micro-blocks, shuffle blocks deterministically,
        # and balance across K slabs so each slab covers the full corpus uniformly AND reads sequentially!
        eff_block = max(1, min(int(block_size), max(1, self.n_tracks // max(1, self.n_slabs * 2))))
        self.eff_block_size = eff_block
        blocks_by_id: dict[int, list[tuple[int, int]]] = {}
        for pos, sl in pairs:
            blocks_by_id.setdefault(sl // eff_block, []).append((pos, sl))
        block_ids = sorted(blocks_by_id.keys())
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(block_ids))
        slabs: list[list[tuple[int, int]]] = [[] for _ in range(self.n_slabs)]
        for pi in perm:
            bid = block_ids[int(pi)]
            target_slab = min(range(self.n_slabs), key=lambda k: len(slabs[k]))
            slabs[target_slab].extend(blocks_by_id[bid])
        # Sort each slab strictly by ascending on-disk slot for single-pass forward sequential pread
        self._slab_items: list[list[tuple[int, int]]] = [
            sorted(s, key=lambda x: x[1]) for s in slabs
        ]
        self._max_slab_n = max(len(s) for s in self._slab_items)

        # Preallocate reusable slab buffers (A active + 1 background preload staging when rolling)
        n_bufs = (self.active_slabs + 1) if self.rolling else self.active_slabs
        self._buffers: list[_RamSlabBuffer] = []
        sc_torch_dtype = torch.float32 if self.scales_dtype == "float32" else torch.float16
        for _ in range(n_bufs):
            if self.use_u8:
                f_u8 = torch.empty((self._max_slab_n, self.n_channels, self.n_frames), dtype=torch.uint8)
                f_16 = None
                sc_buf = torch.empty((self._max_slab_n, self.n_channels, 2), dtype=sc_torch_dtype)
            else:
                f_u8 = None
                f_16 = torch.empty((self._max_slab_n, self.n_channels, self.n_frames), dtype=torch.float16)
                sc_buf = None
            a_16 = torch.empty((self._max_slab_n, self.n_frames, self.aux_dim), dtype=torch.float16)
            self._buffers.append(_RamSlabBuffer(feats_u8=f_u8, feats_fp16=f_16, scales_f16=sc_buf, aux_fp16=a_16))

        start_rot = max(0, int(start_rotation))
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._active_buf_indices: list[int] = list(range(self.active_slabs))
        self._staging_buf_idx: int | None = self.active_slabs if self.rolling else None
        self._pos_to_loc: dict[int, tuple[int, int]] = {}
        self._active_positions: np.ndarray = np.empty(0, dtype=np.int64)
        # `_rebuild_index_locked()` increments `_active_version` by +1 during init -> `start_rot + 1`,
        # matching the post-`start_rot` active version so resumed sampler decks stay valid across
        # single AND double resumes!
        self._active_version: int = start_rot
        self._preload_thread: threading.Thread | None = None
        self._preload_done = threading.Event()
        self._preload_done.set()
        self._preload_error: BaseException | None = None
        self._last_preload_s: float = 0.0
        self.rotations_completed: int = start_rot
        self.total_wait_s: float = 0.0
        self.closed: bool = False

        rot0 = start_rot % self.n_slabs
        init_slabs = [(rot0 + i) % self.n_slabs for i in range(self.active_slabs)]
        self._next_slab_cursor: int = (rot0 + self.active_slabs) % self.n_slabs

        t_init0 = time.perf_counter()
        log.info(
            "RollingRamSlabPool initializing: tracks=%d K=%d A=%d rolling=%s block=%d buf_ram=%.2f GiB init_slabs=%s",
            self.n_tracks,
            self.n_slabs,
            self.active_slabs,
            self.rolling,
            self.eff_block_size,
            self.buffer_memory_bytes() / (1024.0 ** 3),
            init_slabs,
        )
        for bi, sid in enumerate(init_slabs):
            self._load_slab_into_buffer(
                sid,
                self._buffers[bi],
                log_prefix=f"RAM-slab init {bi + 1}/{self.active_slabs} (slab {sid})",
            )
        with self._lock:
            self._rebuild_index_locked()
        log.info(
            "RollingRamSlabPool ready in %.1fs: active_slabs=%s active_tracks=%d/%d (%.1f%%)",
            time.perf_counter() - t_init0,
            self.active_slab_ids,
            len(self._active_positions),
            self.n_tracks,
            100.0 * len(self._active_positions) / max(1, self.n_tracks),
        )
        if self.rolling:
            self._start_bg_preload()

    def buffer_memory_bytes(self) -> int:
        tot = 0
        for b in self._buffers:
            if b.feats_u8 is not None:
                tot += b.feats_u8.numel() * b.feats_u8.element_size()
            if b.feats_fp16 is not None:
                tot += b.feats_fp16.numel() * b.feats_fp16.element_size()
            if b.scales_f16 is not None:
                tot += b.scales_f16.numel() * b.scales_f16.element_size()
            if b.aux_fp16 is not None:
                tot += b.aux_fp16.numel() * b.aux_fp16.element_size()
        return int(tot)

    @property
    def active_slab_ids(self) -> list[int]:
        with self._lock:
            return [self._buffers[bi].slab_id for bi in self._active_buf_indices]

    @property
    def slab_track_counts(self) -> list[int]:
        return [len(s) for s in self._slab_items]

    def _rebuild_index_locked(self) -> None:
        pos_map: dict[int, tuple[int, int]] = {}
        pos_parts: list[np.ndarray] = []
        for bi in self._active_buf_indices:
            buf = self._buffers[bi]
            assert buf.pos_array is not None
            arr = buf.pos_array[: buf.n_valid]
            pos_parts.append(arr)
            for row_i, p in enumerate(arr.tolist()):
                pos_map[int(p)] = (bi, row_i)
        self._pos_to_loc = pos_map
        self._active_positions = np.concatenate(pos_parts) if pos_parts else np.empty(0, dtype=np.int64)
        self._active_version += 1

    @staticmethod
    def _compute_tail_swap_steps(
        n_slabs: int,
        swap_every_steps: int,
        tail_start_step: int | None,
        total_steps: int | None,
    ) -> int:
        if swap_every_steps <= 0 or tail_start_step is None or total_steps is None:
            return max(0, int(swap_every_steps))
        tail_steps = max(0, int(total_steps) - int(tail_start_step))
        if tail_steps < max(1, int(n_slabs)):
            return max(1, int(swap_every_steps))
        return max(1, min(int(swap_every_steps), tail_steps // max(1, int(n_slabs))))

    @classmethod
    def should_rotate_at_step(
        cls,
        optimizer_step: int,
        *,
        swap_every_steps: int,
        n_slabs: int,
        tail_start_step: int | None = None,
        total_steps: int | None = None,
    ) -> bool:
        s = int(optimizer_step)
        if s <= 0 or int(swap_every_steps) <= 0:
            return False
        if total_steps is not None and s >= int(total_steps):
            return False
        if tail_start_step is not None and total_steps is not None and s > int(tail_start_step):
            tail_swap = cls._compute_tail_swap_steps(n_slabs, swap_every_steps, tail_start_step, total_steps)
            rel = s - int(tail_start_step)
            if rel > 0 and (rel % tail_swap == 0) and (rel // tail_swap) < int(n_slabs):
                return True
            return False
        return (s % int(swap_every_steps)) == 0

    @classmethod
    def expected_rotations_at_step(
        cls,
        start_step: int,
        *,
        swap_every_steps: int,
        n_slabs: int,
        tail_start_step: int | None = None,
        total_steps: int | None = None,
    ) -> int:
        if int(start_step) <= 0 or int(swap_every_steps) <= 0:
            return 0
        return sum(
            1
            for s in range(1, int(start_step) + 1)
            if cls.should_rotate_at_step(
                s,
                swap_every_steps=swap_every_steps,
                n_slabs=n_slabs,
                tail_start_step=tail_start_step,
                total_steps=total_steps,
            )
        )

    def active_positions_snapshot(self) -> tuple[int, np.ndarray]:
        with self._lock:
            return int(self._active_version), self._active_positions.copy()

    def _build_read_spans(self, items: list[tuple[int, int]]) -> list[tuple[int, int, list[int], list[int]]]:
        """Group sorted `(pos, slot)` pairs into bounded contiguous spans for fast sequential `os.pread`."""
        spans: list[tuple[int, int, list[int], list[int]]] = []
        n = len(items)
        i = 0
        while i < n:
            start_slot = items[i][1]
            end_slot = start_slot
            dst_rows = [i]
            rel_offs = [0]
            j = i + 1
            while j < n:
                sl = items[j][1]
                gap = sl - end_slot - 1
                new_span = sl - start_slot + 1
                if gap <= self.max_gap_rows and new_span <= self.read_chunk_rows:
                    end_slot = sl
                    dst_rows.append(j)
                    rel_offs.append(sl - start_slot)
                    j += 1
                else:
                    break
            spans.append((start_slot, end_slot - start_slot + 1, dst_rows, rel_offs))
            i = j
        return spans

    def _load_slab_into_buffer(
        self,
        slab_id: int,
        buf: _RamSlabBuffer,
        *,
        log_prefix: str | None = None,
    ) -> float:
        items = self._slab_items[int(slab_id)]
        spans = self._build_read_spans(items)
        n_items = len(items)
        t0 = time.perf_counter()
        last_log_t = t0
        rows_done = 0
        bytes_read = 0

        aux_fd = os.open(self.aux_path, os.O_RDONLY)
        f_fd: int | None = None
        sc_fd: int | None = None
        try:
            if self.use_u8:
                f_fd = os.open(self.feats_u8_path, os.O_RDONLY)
                sc_fd = os.open(self.scales_path, os.O_RDONLY)
                assert buf.feats_u8 is not None and buf.scales_f16 is not None
                f_np = buf.feats_u8.numpy()
                sc_np = buf.scales_f16.numpy()
            else:
                f_fd = os.open(self.feats_path, os.O_RDONLY)
                assert buf.feats_fp16 is not None
                f_np = buf.feats_fp16.numpy()
                sc_np = None
            a_np = buf.aux_fp16.numpy()

            for start_slot, span_rows, dst_rows, rel_offs in spans:
                if self._stop_event.is_set():
                    return time.perf_counter() - t0
                if self.use_u8:
                    assert f_fd is not None and sc_fd is not None and sc_np is not None
                    f_off = start_slot * self.feats_u8_row_bytes
                    f_len = span_rows * self.feats_u8_row_bytes
                    fb = os.pread(f_fd, f_len, f_off)
                    f_arr = np.frombuffer(fb, dtype=np.uint8).reshape(span_rows, self.n_channels, self.n_frames)
                    f_np[dst_rows] = f_arr[rel_offs]
                    bytes_read += len(fb)

                    s_off = start_slot * self.scales_row_bytes
                    s_len = span_rows * self.scales_row_bytes
                    sb = os.pread(sc_fd, s_len, s_off)
                    sc_np_dt = np.float32 if self.scales_dtype == "float32" else np.float16
                    s_arr = np.frombuffer(sb, dtype=sc_np_dt).reshape(span_rows, self.n_channels, 2)
                    sc_np[dst_rows] = s_arr[rel_offs]
                    bytes_read += len(sb)

                    if self.evict_page_cache:
                        _evict_page_cache(f_fd, f_off, f_len)
                        _evict_page_cache(sc_fd, s_off, s_len)
                else:
                    assert f_fd is not None
                    f_off = start_slot * self.feats_row_bytes
                    f_len = span_rows * self.feats_row_bytes
                    fb = os.pread(f_fd, f_len, f_off)
                    f_arr = np.frombuffer(fb, dtype=np.float16).reshape(span_rows, self.n_channels, self.n_frames)
                    f_np[dst_rows] = f_arr[rel_offs]
                    bytes_read += len(fb)
                    if self.evict_page_cache:
                        _evict_page_cache(f_fd, f_off, f_len)

                a_off = start_slot * self.aux_row_bytes
                a_len = span_rows * self.aux_row_bytes
                ab = os.pread(aux_fd, a_len, a_off)
                a_arr = np.frombuffer(ab, dtype=np.float16).reshape(span_rows, self.n_frames, self.aux_dim)
                a_np[dst_rows] = a_arr[rel_offs]
                bytes_read += len(ab)
                if self.evict_page_cache:
                    _evict_page_cache(aux_fd, a_off, a_len)

                rows_done += len(dst_rows)
                if log_prefix is not None:
                    now = time.perf_counter()
                    if (now - last_log_t) >= self.progress_interval_s:
                        mb_s = (bytes_read / 1e6) / max(1e-6, now - t0)
                        log.info(
                            "%s: %d/%d tracks (%.1f%%, %.1f MB/s)",
                            log_prefix,
                            rows_done,
                            n_items,
                            100.0 * rows_done / max(1, n_items),
                            mb_s,
                        )
                        last_log_t = now
        finally:
            os.close(aux_fd)
            if f_fd is not None:
                os.close(f_fd)
            if sc_fd is not None:
                os.close(sc_fd)

        buf.slab_id = int(slab_id)
        buf.n_valid = n_items
        buf.pos_array = np.array([p for p, _ in items], dtype=np.int64)
        dt = time.perf_counter() - t0
        if log_prefix is not None:
            mb_s = (bytes_read / 1e6) / max(1e-6, dt)
            log.info("%s done: %d tracks in %.1fs (%.1f MB/s)", log_prefix, n_items, dt, mb_s)
        return dt

    def _start_bg_preload(self) -> None:
        if not self.rolling or self._staging_buf_idx is None or self._stop_event.is_set():
            return
        slab_id = self._next_slab_cursor
        self._next_slab_cursor = (self._next_slab_cursor + 1) % self.n_slabs
        buf = self._buffers[self._staging_buf_idx]
        self._preload_error = None
        self._preload_done.clear()

        def _worker() -> None:
            try:
                dt = self._load_slab_into_buffer(slab_id, buf, log_prefix=None)
                self._last_preload_s = dt
            except BaseException as exc:  # noqa: BLE001
                self._preload_error = exc
            finally:
                self._preload_done.set()

        self._preload_thread = threading.Thread(target=_worker, name=f"ram-slab-preload-{slab_id}", daemon=True)
        self._preload_thread.start()

    def is_resident(self, pos: int) -> bool:
        with self._lock:
            return int(pos) in self._pos_to_loc

    def read_resident(self, pos: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return freshly materialized `(feats, aux_stats)` if `pos` is in an active RAM slab, else `None`."""
        with self._lock:
            loc = self._pos_to_loc.get(int(pos))
            if loc is None:
                return None
            buf_idx, row_i = loc
            buf = self._buffers[buf_idx]
            if self.use_u8:
                assert buf.feats_u8 is not None and buf.scales_f16 is not None
                q_t = buf.feats_u8[row_i]
                ls_t = buf.scales_f16[row_i]
                a_t = buf.aux_fp16[row_i]
                # Bit-exact match with Stage1Wave3Dataset disk uint8 dequantization (returns independent bf16 tensors)
                f_bf16 = (q_t.float() * ls_t[:, 1:2].float() + ls_t[:, 0:1].float()).to(torch.bfloat16)
                a_bf16 = a_t.to(torch.bfloat16)
                return f_bf16, a_bf16
            assert buf.feats_fp16 is not None
            return buf.feats_fp16[row_i].clone(), buf.aux_fp16[row_i].clone()

    def read_resident_u8(self, pos: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return raw `(feats_u8, scales, aux_bf16)` without CPU float dequant when `use_u8=True` (2x smaller H2D)."""
        if not self.use_u8:
            return None
        with self._lock:
            loc = self._pos_to_loc.get(int(pos))
            if loc is None:
                return None
            buf_idx, row_i = loc
            buf = self._buffers[buf_idx]
            assert buf.feats_u8 is not None and buf.scales_f16 is not None
            return (
                buf.feats_u8[row_i].clone(),
                buf.scales_f16[row_i].clone(),
                buf.aux_fp16[row_i].to(torch.bfloat16),
            )

    def sample_active_batch(self, batch_size: int, rng: np.random.Generator) -> list[int]:
        with self._lock:
            n_act = len(self._active_positions)
            if n_act <= 0:
                raise RuntimeError("RollingRamSlabPool has 0 active tracks (closed or uninitialized)")
            bs = int(batch_size)
            if bs <= n_act:
                idx = rng.choice(n_act, size=bs, replace=False)
                return self._active_positions[idx].tolist()
            # Tiny synthetic datasets where B > n_act: tile without-replacement permutations
            parts: list[np.ndarray] = []
            rem = bs
            while rem > 0:
                take = min(rem, n_act)
                parts.append(self._active_positions[rng.choice(n_act, size=take, replace=False)])
                rem -= take
            return np.concatenate(parts).tolist()

    def rotate_slab(self) -> dict[str, Any]:
        """Atomically promote the preloaded staging slab, evict the oldest active slab, and start next preload."""
        if not self.rolling or self._staging_buf_idx is None:
            return {"rotated": False, "reason": "all_slabs_resident"}
        t_w0 = time.perf_counter()
        self._preload_done.wait()
        wait_s = time.perf_counter() - t_w0
        if self._preload_error is not None:
            raise RuntimeError("RollingRamSlabPool background preload failed") from self._preload_error
        with self._lock:
            if self.closed:
                return {"rotated": False, "reason": "closed"}
            evicted_buf_idx = self._active_buf_indices.pop(0)
            evicted_slab_id = self._buffers[evicted_buf_idx].slab_id
            promoted_buf_idx = self._staging_buf_idx
            promoted_slab_id = self._buffers[promoted_buf_idx].slab_id
            self._active_buf_indices.append(promoted_buf_idx)
            self._staging_buf_idx = evicted_buf_idx
            self._rebuild_index_locked()
            self.rotations_completed += 1
            self.total_wait_s += wait_s
            active_ids = [self._buffers[bi].slab_id for bi in self._active_buf_indices]
            n_active = len(self._active_positions)
        next_preload_id = self._next_slab_cursor
        self._start_bg_preload()
        log.info(
            "RAM-slab rotate #%d: evicted=%d activated=%d active=%s (%d tracks) wait=%.3fs prev_load=%.1fs next_preload=%d",
            self.rotations_completed,
            evicted_slab_id,
            promoted_slab_id,
            active_ids,
            n_active,
            wait_s,
            self._last_preload_s,
            next_preload_id,
        )
        return {
            "rotated": True,
            "rotation_num": self.rotations_completed,
            "evicted_slab_id": evicted_slab_id,
            "activated_slab_id": promoted_slab_id,
            "active_slab_ids": active_ids,
            "wait_s": round(wait_s, 4),
            "preload_s": round(self._last_preload_s, 2),
        }

    def maybe_rotate(self, optimizer_step: int) -> dict[str, Any] | None:
        if not self.rolling or self.swap_every_steps <= 0:
            return None
        if self.should_rotate_at_step(
            int(optimizer_step),
            swap_every_steps=self.swap_every_steps,
            n_slabs=self.n_slabs,
            tail_start_step=self.tail_start_step,
            total_steps=self.total_steps,
        ):
            return self.rotate_slab()
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "n_tracks": self.n_tracks,
            "n_slabs": self.n_slabs,
            "active_slabs": self.active_slabs,
            "rolling": self.rolling,
            "swap_every_steps": self.swap_every_steps,
            "eff_block_size": self.eff_block_size,
            "buffer_ram_gb": round(self.buffer_memory_bytes() / (1024.0 ** 3), 3),
            "rotations_completed": self.rotations_completed,
            "total_wait_s": round(self.total_wait_s, 3),
            "slab_track_counts": self.slab_track_counts,
        }

    def close(self) -> None:
        self._stop_event.set()
        thr = self._preload_thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=10.0)
        with self._lock:
            self.closed = True
            self._pos_to_loc.clear()
            self._active_positions = np.empty(0, dtype=np.int64)
            self._active_buf_indices.clear()
            self._buffers.clear()
        gc.collect()


def build_wave4_upsampled_deck(
    positions: np.ndarray,
    is_wave4: np.ndarray | None,
    factor: float,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a deterministic circular-stratified shuffled deck upsampling Wave-4 rows by `factor >= 1.0`.

    Copies of each upsampled Wave-4 track are spaced evenly around `[0, 1)` (`(u_i + c / k) mod 1.0`),
    so every mini-batch gets the exact target Wave-4 mix while keeping copies of the same track
    maximally separated (~`N / k` positions apart -> zero intra-batch duplicates when `B <= N / k`).
    """
    pos = np.asarray(positions, dtype=np.int64)
    n = int(pos.size)
    if n <= 0:
        return pos.copy()
    f = float(factor)
    if not math.isfinite(f) or f < 1.0:
        raise ValueError(f"wave4_upsample_factor must be finite and >= 1.0, got {factor}")
    if f <= 1.0 + 1e-9 or is_wave4 is None:
        return pos[rng.permutation(n)]
    w4_b = np.asarray(is_wave4, dtype=bool)
    if w4_b.shape != (n,):
        raise ValueError(f"is_wave4 shape {w4_b.shape} must match positions shape ({n},)")
    n_w4 = int(w4_b.sum())
    if n_w4 == 0 or n_w4 == n:
        return pos[rng.permutation(n)]

    whole_extra = int(math.floor(f)) - 1
    frac_extra = f - float(math.floor(f))
    copies = np.ones(n, dtype=np.int64)
    copies[w4_b] = 1 + whole_extra
    if frac_extra > 1e-9:
        w4_idx = np.nonzero(w4_b)[0]
        n_frac = int(round(frac_extra * float(n_w4)))
        n_frac = max(0, min(n_w4, n_frac))
        if n_frac > 0:
            chosen = rng.choice(w4_idx, size=n_frac, replace=False)
            copies[chosen] += 1

    base_u = rng.random(n)
    total_len = int(copies.sum())
    out_pos = np.empty(total_len, dtype=np.int64)
    out_keys = np.empty(total_len, dtype=np.float64)
    cur = 0
    max_k = int(copies.max())
    for k in range(1, max_k + 1):
        idx_k = np.nonzero(copies == k)[0]
        m = int(idx_k.size)
        if m == 0:
            continue
        p_k = pos[idx_k]
        u_k = base_u[idx_k]
        for c in range(k):
            out_pos[cur : cur + m] = p_k
            out_keys[cur : cur + m] = np.mod(u_k + (float(c) / float(k)), 1.0)
            cur += m
    order = np.argsort(out_keys, kind="mergesort")
    return out_pos[order]


class DeterministicWave4UpsampledBatchSampler:
    """Deterministic resumable batch sampler supporting Wave-4 upsampling for non-slab Stage-1 DataLoaders."""

    def __init__(
        self,
        n_items: int,
        batch_size: int,
        *,
        wave4_mask: np.ndarray | None = None,
        wave4_upsample_factor: float = 1.0,
        seed: int = 7,
        drop_last: bool = True,
    ):
        self.n_items = max(1, int(n_items))
        self.batch_size = max(1, int(batch_size))
        self.drop_last = bool(drop_last)
        self.wave4_upsample_factor = float(wave4_upsample_factor)
        if wave4_mask is not None:
            wm = np.asarray(wave4_mask, dtype=bool)
            if wm.shape != (self.n_items,):
                raise ValueError(f"wave4_mask shape {wm.shape} must match n_items={self.n_items}")
            self._wave4_mask: np.ndarray | None = wm.copy()
        else:
            self._wave4_mask = None
        self._positions = np.arange(self.n_items, dtype=np.int64)
        self._state_lock = threading.RLock()
        self._rng = np.random.default_rng(int(seed))
        self._deck: np.ndarray = np.empty(0, dtype=np.int64)
        self._cursor: int = 0
        self._deck_len_est = int(
            self.n_items
            + (
                round((self.wave4_upsample_factor - 1.0) * float(self._wave4_mask.sum()))
                if (self._wave4_mask is not None and self.wave4_upsample_factor > 1.0)
                else 0
            )
        )

    def _refill_deck(self) -> None:
        self._deck = build_wave4_upsampled_deck(
            self._positions,
            self._wave4_mask,
            self.wave4_upsample_factor,
            rng=self._rng,
        )
        self._cursor = 0

    def _next_batch(self) -> list[int]:
        with self._state_lock:
            if len(self._deck) == 0 or self._cursor >= len(self._deck):
                self._refill_deck()
            bs = self.batch_size
            if bs > len(self._deck):
                out: list[int] = []
                while len(out) < bs:
                    if self._cursor >= len(self._deck):
                        self._refill_deck()
                    take = min(bs - len(out), len(self._deck) - self._cursor)
                    out.extend(self._deck[self._cursor : self._cursor + take].tolist())
                    self._cursor += take
                return out
            if self._cursor + bs <= len(self._deck):
                batch = self._deck[self._cursor : self._cursor + bs].tolist()
                self._cursor += bs
                return batch
            rem = self._deck[self._cursor :]
            rem_set = set(rem.tolist())
            self._refill_deck()
            need = bs - len(rem)
            if need <= 0:
                return rem[:bs].tolist()
            if rem_set and bs <= self.n_items:
                keep_mask = np.fromiter((int(x) not in rem_set for x in self._deck), dtype=bool, count=len(self._deck))
                self._deck = np.concatenate([self._deck[keep_mask], self._deck[~keep_mask]])
            head = self._deck[:need]
            self._cursor = need
            return np.concatenate([rem, head]).tolist()

    def snapshot_lightweight(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "rng_state": RollingSlabBatchSampler._clone_rng_state(self._rng.bit_generator.state),
                "deck_ref": self._deck,
                "cursor": int(self._cursor),
            }

    def restore_lightweight(self, snap: dict[str, Any] | None) -> None:
        if not snap:
            return
        with self._state_lock:
            if "rng_state" in snap:
                self._rng.bit_generator.state = RollingSlabBatchSampler._clone_rng_state(snap["rng_state"])
            deck_ref = snap.get("deck_ref")
            if deck_ref is not None:
                self._deck = np.asarray(deck_ref, dtype=np.int64)
            self._cursor = int(snap.get("cursor", 0))

    @classmethod
    def materialize_state_dict(cls, snap: dict[str, Any]) -> dict[str, Any]:
        deck_ref = snap.get("deck_ref")
        return {
            "rng_state": RollingSlabBatchSampler._clone_rng_state(snap["rng_state"]),
            "deck": deck_ref.tolist() if isinstance(deck_ref, np.ndarray) else list(snap.get("deck", [])),
            "cursor": int(snap["cursor"]),
        }

    def state_dict(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "rng_state": RollingSlabBatchSampler._clone_rng_state(self._rng.bit_generator.state),
                "deck": self._deck.tolist(),
                "cursor": int(self._cursor),
            }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        with self._state_lock:
            if "rng_state" in state:
                self._rng.bit_generator.state = RollingSlabBatchSampler._clone_rng_state(state["rng_state"])
            deck_l = state.get("deck")
            if deck_l is not None:
                self._deck = np.asarray(deck_l, dtype=np.int64)
            self._cursor = int(state.get("cursor", 0))

    def __len__(self) -> int:
        if self.drop_last:
            return max(1, self._deck_len_est // self.batch_size)
        return max(1, math.ceil(self._deck_len_est / self.batch_size))

    def __iter__(self) -> Iterator[list[int]]:
        n_batches = len(self)
        for _ in range(n_batches):
            yield self._next_batch()


class RollingSlabBatchSampler:
    """Lazy without-replacement per-batch sampler over `RollingRamSlabPool` with resumable RNG state."""

    def __init__(
        self,
        pool: RollingRamSlabPool,
        batch_size: int,
        *,
        batches_per_epoch: int = 1024,
        wave4_mask: np.ndarray | None = None,
        wave4_upsample_factor: float = 1.0,
        seed: int = 7,
    ):
        self.pool = pool
        self.batch_size = max(1, int(batch_size))
        self.batches_per_epoch = max(1, int(batches_per_epoch))
        self.wave4_upsample_factor = float(wave4_upsample_factor)
        self._wave4_mask: np.ndarray | None = (
            np.asarray(wave4_mask, dtype=bool).copy() if wave4_mask is not None else None
        )
        self._state_lock = threading.RLock()
        self._rng = np.random.default_rng(int(seed))
        self._deck_version: int = -1
        self._deck: np.ndarray = np.empty(0, dtype=np.int64)
        self._cursor: int = 0

    @staticmethod
    def _clone_rng_state(st: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in st.items():
            if isinstance(v, dict):
                out[k] = RollingSlabBatchSampler._clone_rng_state(v)
            elif isinstance(v, np.ndarray):
                out[k] = v.copy()
            else:
                out[k] = v
        return out

    def _refill_deck(self, active_ver: int, active_pos: np.ndarray) -> None:
        if len(active_pos) <= 0:
            raise RuntimeError("RollingRamSlabPool has 0 active tracks (closed or uninitialized)")
        if self._wave4_mask is not None and self.wave4_upsample_factor > 1.0 + 1e-9:
            self._deck = build_wave4_upsampled_deck(
                active_pos,
                self._wave4_mask[active_pos],
                self.wave4_upsample_factor,
                rng=self._rng,
            )
        else:
            perm = self._rng.permutation(len(active_pos))
            self._deck = active_pos[perm]
        self._cursor = 0
        self._deck_version = int(active_ver)

    def _next_batch(self) -> list[int]:
        with self._state_lock:
            active_ver, active_pos = self.pool.active_positions_snapshot()
            n_act = len(active_pos)
            if n_act <= 0:
                raise RuntimeError("RollingRamSlabPool has 0 active tracks (closed or uninitialized)")
            if self._deck_version != active_ver or len(self._deck) == 0:
                self._refill_deck(active_ver, active_pos)
            bs = self.batch_size
            if bs > n_act:
                out: list[int] = []
                while len(out) < bs:
                    if self._cursor >= len(self._deck):
                        self._refill_deck(active_ver, active_pos)
                    take = min(bs - len(out), len(self._deck) - self._cursor)
                    out.extend(self._deck[self._cursor : self._cursor + take].tolist())
                    self._cursor += take
                return out
            if self._cursor + bs <= len(self._deck):
                batch = self._deck[self._cursor : self._cursor + bs].tolist()
                self._cursor += bs
                return batch
            # Remainder + non-overlapping prefix from freshly shuffled deck -> 0 intra-batch duplicates!
            rem = self._deck[self._cursor :]
            rem_set = set(rem.tolist())
            self._refill_deck(active_ver, active_pos)
            need = bs - len(rem)
            if need <= 0:
                return rem[:bs].tolist()
            # Move any elements overlapping `rem` behind the first `need` slots while preserving shuffle order
            if rem_set:
                keep_mask = np.fromiter((int(x) not in rem_set for x in self._deck), dtype=bool, count=len(self._deck))
                self._deck = np.concatenate([self._deck[keep_mask], self._deck[~keep_mask]])
            head = self._deck[:need]
            self._cursor = need
            return np.concatenate([rem, head]).tolist()

    def snapshot_lightweight(self) -> dict[str, Any]:
        """O(1) zero-copy per-batch snapshot (shares immutable `_deck` ndarray reference)."""
        with self._state_lock:
            return {
                "rng_state": self._clone_rng_state(self._rng.bit_generator.state),
                "deck_version": int(self._deck_version),
                "deck_ref": self._deck,
                "cursor": int(self._cursor),
            }

    def restore_lightweight(self, snap: dict[str, Any] | None) -> None:
        if not snap:
            return
        with self._state_lock:
            if "rng_state" in snap:
                self._rng.bit_generator.state = self._clone_rng_state(snap["rng_state"])
            self._deck_version = int(snap.get("deck_version", -1))
            deck_ref = snap.get("deck_ref")
            if deck_ref is not None:
                self._deck = np.asarray(deck_ref, dtype=np.int64)
            self._cursor = int(snap.get("cursor", 0))

    @classmethod
    def materialize_state_dict(cls, snap: dict[str, Any]) -> dict[str, Any]:
        deck_ref = snap.get("deck_ref")
        return {
            "rng_state": cls._clone_rng_state(snap["rng_state"]),
            "deck_version": int(snap["deck_version"]),
            "deck": deck_ref.tolist() if isinstance(deck_ref, np.ndarray) else list(snap.get("deck", [])),
            "cursor": int(snap["cursor"]),
        }

    def state_dict(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "rng_state": self._clone_rng_state(self._rng.bit_generator.state),
                "deck_version": int(self._deck_version),
                "deck": self._deck.tolist(),
                "cursor": int(self._cursor),
            }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        with self._state_lock:
            if "rng_state" in state:
                self._rng.bit_generator.state = self._clone_rng_state(state["rng_state"])
            self._deck_version = int(state.get("deck_version", -1))
            deck_l = state.get("deck")
            if deck_l is not None:
                self._deck = np.asarray(deck_l, dtype=np.int64)
            self._cursor = int(state.get("cursor", 0))

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.batches_per_epoch):
            yield self._next_batch()


_CHUNK_SUFFIX_RE = re.compile(r"(?:__|_)(?:c|chunk)(\d+)$", re.IGNORECASE)


def parse_track_key_and_chunk_idx(
    track_id: str,
    stem: str,
    *,
    explicit_chunk_idx: int | None = None,
    default_chunk_idx: int = 1,
) -> tuple[str, int]:
    """Extract canonical `(track_key, chunk_idx)` for multi-chunk pairing and fail-closed sidecar joins."""
    st = str(stem or "").strip()
    tid = str(track_id or "").strip()
    m_st = _CHUNK_SUFFIX_RE.search(st)
    m_tid = _CHUNK_SUFFIX_RE.search(tid)
    if explicit_chunk_idx is not None:
        c_idx = int(explicit_chunk_idx)
    elif m_st is not None:
        c_idx = int(m_st.group(1))
    elif m_tid is not None:
        c_idx = int(m_tid.group(1))
    else:
        c_idx = int(default_chunk_idx)
    if tid:
        base_tid = _CHUNK_SUFFIX_RE.sub("", tid) if m_tid is not None else tid
        tkey = base_tid or tid
    else:
        tkey = _CHUNK_SUFFIX_RE.sub("", st) if m_st is not None else st
    return tkey, c_idx


class PairedChunkStage1BatchSampler:
    """Static-shape 2-chunk-per-track Stage-1 batch sampler (`#626`, `F4`).

    For even batch size `B = 2 * P`, each batch packs `P` tracks x 2 chunks `[t0_a, t0_b, t1_a, t1_b, ...]`:
      - Tracks with >= 2 chunks emit 2 distinct chunk positions `(pos_a, pos_b)`.
      - Tracks with only 1 chunk emit `(pos_a, pos_a)` so shapes stay 100% static; downstream
        `collate_stage1_paired_chunks` marks `pair_valid[k] = False` and masks `same_track_mask`.
    Supports both full-dataset non-slab sampling and `RollingRamSlabPool` active-slab sampling.
    """

    def __init__(
        self,
        track_keys: Sequence[str],
        batch_size: int,
        *,
        wave4_mask: np.ndarray | None = None,
        wave4_upsample_factor: float = 1.0,
        pool: RollingRamSlabPool | None = None,
        batches_per_epoch: int | None = None,
        seed: int = 7,
    ):
        bs = int(batch_size)
        if bs < 2 or (bs % 2) != 0:
            raise ValueError(f"PairedChunkStage1BatchSampler requires even batch_size >= 2, got {batch_size}")
        self.batch_size = bs
        self.n_pairs = bs // 2
        self.n_items = len(track_keys)
        if self.n_items <= 0:
            raise ValueError("PairedChunkStage1BatchSampler requires non-empty track_keys")
        self.pool = pool
        self.wave4_upsample_factor = float(wave4_upsample_factor)
        self._wave4_mask: np.ndarray | None = (
            np.asarray(wave4_mask, dtype=bool).copy() if wave4_mask is not None else None
        )
        if self._wave4_mask is not None and self._wave4_mask.shape != (self.n_items,):
            raise ValueError(f"wave4_mask shape {self._wave4_mask.shape} must match n_items={self.n_items}")

        # Group dataset positions by canonical track_key (preserving deterministic insertion order)
        groups: dict[str, list[int]] = {}
        for pos, tk in enumerate(track_keys):
            groups.setdefault(str(tk), []).append(pos)
        self._group_keys: list[str] = list(groups.keys())
        self._group_positions: list[list[int]] = [groups[k] for k in self._group_keys]
        self._n_groups = len(self._group_positions)
        self._group_wave4_mask: np.ndarray | None = (
            np.asarray(
                [any(bool(self._wave4_mask[p]) for p in pos_list) for pos_list in self._group_positions],
                dtype=bool,
            )
            if self._wave4_mask is not None
            else None
        )
        self._pos_to_group: np.ndarray = np.empty(self.n_items, dtype=np.int64)
        for gid, pos_list in enumerate(self._group_positions):
            for p in pos_list:
                self._pos_to_group[p] = gid

        self._state_lock = threading.RLock()
        self._rng = np.random.default_rng(int(seed))
        self._deck_version: int = -1
        self._deck: np.ndarray = np.empty(0, dtype=np.int64)
        self._cursor: int = 0
        self._active_group_positions: dict[int, list[int]] | None = None

        deck_est = int(
            self._n_groups
            + (
                round((self.wave4_upsample_factor - 1.0) * float(self._group_wave4_mask.sum()))
                if (self._group_wave4_mask is not None and self.wave4_upsample_factor > 1.0)
                else 0
            )
        )
        self.batches_per_epoch = (
            max(1, int(batches_per_epoch))
            if batches_per_epoch is not None
            else max(1, deck_est // self.n_pairs)
        )

    @property
    def n_multi_chunk_tracks(self) -> int:
        return sum(1 for ps in self._group_positions if len(ps) >= 2)

    @property
    def n_single_chunk_tracks(self) -> int:
        return sum(1 for ps in self._group_positions if len(ps) == 1)

    def _refill_deck(self, active_ver: int, active_gids: np.ndarray) -> None:
        if len(active_gids) <= 0:
            raise RuntimeError("PairedChunkStage1BatchSampler has 0 active tracks")
        if self._group_wave4_mask is not None and self.wave4_upsample_factor > 1.0 + 1e-9:
            self._deck = build_wave4_upsampled_deck(
                active_gids,
                self._group_wave4_mask[active_gids],
                self.wave4_upsample_factor,
                rng=self._rng,
            )
        else:
            perm = self._rng.permutation(len(active_gids))
            self._deck = active_gids[perm]
        self._cursor = 0
        self._deck_version = int(active_ver)

    def _resolve_active(self) -> tuple[int, np.ndarray, dict[int, list[int]] | None]:
        if self.pool is None:
            return 0, np.arange(self._n_groups, dtype=np.int64), None
        active_ver, active_pos = self.pool.active_positions_snapshot()
        if active_ver == self._deck_version and self._active_group_positions is not None:
            return active_ver, np.fromiter(self._active_group_positions.keys(), dtype=np.int64), self._active_group_positions
        grp_map: dict[int, list[int]] = {}
        for p in active_pos.tolist():
            gid = int(self._pos_to_group[p])
            grp_map.setdefault(gid, []).append(int(p))
        self._active_group_positions = grp_map
        return active_ver, np.fromiter(grp_map.keys(), dtype=np.int64), grp_map

    def _draw_group_ids(self, active_ver: int, active_gids: np.ndarray) -> list[int]:
        p_need = self.n_pairs
        if self._deck_version != active_ver or len(self._deck) == 0:
            self._refill_deck(active_ver, active_gids)
        if p_need > len(self._deck):
            out: list[int] = []
            while len(out) < p_need:
                if self._cursor >= len(self._deck):
                    self._refill_deck(active_ver, active_gids)
                take = min(p_need - len(out), len(self._deck) - self._cursor)
                out.extend(self._deck[self._cursor : self._cursor + take].tolist())
                self._cursor += take
            return out
        if self._cursor + p_need <= len(self._deck):
            gids = self._deck[self._cursor : self._cursor + p_need].tolist()
            self._cursor += p_need
            return gids
        rem = self._deck[self._cursor :]
        rem_set = set(rem.tolist())
        self._refill_deck(active_ver, active_gids)
        need = p_need - len(rem)
        if need <= 0:
            return rem[:p_need].tolist()
        if rem_set and p_need <= len(active_gids):
            keep_mask = np.fromiter((int(x) not in rem_set for x in self._deck), dtype=bool, count=len(self._deck))
            self._deck = np.concatenate([self._deck[keep_mask], self._deck[~keep_mask]])
        head = self._deck[:need]
        self._cursor = need
        return np.concatenate([rem, head]).tolist()

    def _next_batch(self) -> list[int]:
        with self._state_lock:
            active_ver, active_gids, active_map = self._resolve_active()
            gids = self._draw_group_ids(active_ver, active_gids)
            # Audit3 P0-4: Never silently emit duplicate (p0, p0) pairs on 1-chunk shards
            # (which sets pair_valid=ALL FALSE and wastes 50% of batch compute!).
            multi_gids = [
                g for g in active_gids
                if len(active_map[g] if active_map is not None else self._group_positions[g]) >= 2
            ]
            if not multi_gids:
                raise RuntimeError(
                    "Fail-closed Audit3 P0-4: PairedChunkStage1BatchSampler found 0 multi-chunk tracks "
                    "(all shards have only 1 chunk/track, which would emit 100% duplicate (p0, p0) pairs "
                    "and waste 50% of batch compute with pair_valid=ALL FALSE)."
                )
            batch: list[int] = []
            for gid in gids:
                pos_list = active_map[gid] if active_map is not None else self._group_positions[gid]
                if len(pos_list) < 2:
                    # Skip 1-chunk singleton instead of duplicating (p0, p0); draw a true multi-chunk track
                    gid_alt = multi_gids[int(self._rng.integers(0, len(multi_gids)))]
                    pos_list = active_map[gid_alt] if active_map is not None else self._group_positions[gid_alt]
                i_a = int(self._rng.integers(0, len(pos_list)))
                i_b = int(self._rng.integers(0, len(pos_list) - 1))
                if i_b >= i_a:
                    i_b += 1
                batch.append(int(pos_list[i_a]))
                batch.append(int(pos_list[i_b]))
            return batch

    def snapshot_lightweight(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "rng_state": RollingSlabBatchSampler._clone_rng_state(self._rng.bit_generator.state),
                "deck_version": int(self._deck_version),
                "deck_ref": self._deck,
                "cursor": int(self._cursor),
            }

    def restore_lightweight(self, snap: dict[str, Any] | None) -> None:
        if not snap:
            return
        with self._state_lock:
            if "rng_state" in snap:
                self._rng.bit_generator.state = RollingSlabBatchSampler._clone_rng_state(snap["rng_state"])
            self._deck_version = int(snap.get("deck_version", -1))
            deck_ref = snap.get("deck_ref")
            if deck_ref is not None:
                self._deck = np.asarray(deck_ref, dtype=np.int64)
            self._cursor = int(snap.get("cursor", 0))

    @classmethod
    def materialize_state_dict(cls, snap: dict[str, Any]) -> dict[str, Any]:
        deck_ref = snap.get("deck_ref")
        return {
            "rng_state": RollingSlabBatchSampler._clone_rng_state(snap["rng_state"]),
            "deck_version": int(snap.get("deck_version", -1)),
            "deck": deck_ref.tolist() if isinstance(deck_ref, np.ndarray) else list(snap.get("deck", [])),
            "cursor": int(snap["cursor"]),
        }

    def state_dict(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "rng_state": RollingSlabBatchSampler._clone_rng_state(self._rng.bit_generator.state),
                "deck_version": int(self._deck_version),
                "deck": self._deck.tolist(),
                "cursor": int(self._cursor),
            }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        with self._state_lock:
            if "rng_state" in state:
                self._rng.bit_generator.state = RollingSlabBatchSampler._clone_rng_state(state["rng_state"])
            self._deck_version = int(state.get("deck_version", -1))
            deck_l = state.get("deck")
            if deck_l is not None:
                self._deck = np.asarray(deck_l, dtype=np.int64)
            self._cursor = int(state.get("cursor", 0))

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.batches_per_epoch):
            yield self._next_batch()


def collate_stage1_paired_chunks(batch: list[tuple[Any, dict[str, torch.Tensor]]]) -> tuple[Any, dict[str, torch.Tensor]]:
    """Static-shape collate wrapper adding `pair_valid (B//2,)` and `same_track_mask (B, B)` to targets."""
    from torch.utils.data._utils.collate import default_collate

    x_batch, tgt_batch = default_collate(batch)
    gids = tgt_batch.pop("_pair_track_group_id").to(dtype=torch.int64)
    pids = tgt_batch.pop("_pair_chunk_pos_id").to(dtype=torch.int64)
    B = int(gids.shape[0])
    if B < 2 or (B % 2) != 0:
        raise ValueError(f"collate_stage1_paired_chunks requires even batch size >= 2, got B={B}")
    tgt_batch["same_track_mask"] = gids.unsqueeze(1) == gids.unsqueeze(0)
    tgt_batch["pair_valid"] = (gids[0::2] == gids[1::2]) & (pids[0::2] != pids[1::2])
    return x_batch, tgt_batch


def slice_stage1_targets_subbatch(
    targets: dict[str, torch.Tensor],
    s0: int,
    s1: int,
    *,
    chunks_per_track: int = 1,
) -> dict[str, torch.Tensor]:
    """Slice a Stage-1 target dict to `[s0:s1]`, preserving 2D `same_track_mask` and paired `pair_valid`.

    When `chunks_per_track == 2` (or `"pair_valid"` is present), enforces even `s0`, `s1`, and
    `sub_b = s1 - s0 >= 2` fail-closed so paired `[a, b]` chunk boundaries are never split.
    """
    s0_i = int(s0)
    s1_i = int(s1)
    sub_b = s1_i - s0_i
    if s0_i < 0 or sub_b <= 0:
        raise ValueError(f"Invalid Stage-1 sub-batch slice [{s0_i}:{s1_i}]")
    paired = int(chunks_per_track) == 2 or ("pair_valid" in targets)
    if paired:
        if (s0_i % 2) != 0 or (s1_i % 2) != 0 or (sub_b % 2) != 0 or sub_b < 2:
            raise ValueError(
                f"stage1_chunks_per_track=2 requires even sub-batch boundaries/size >= 2, "
                f"got s0={s0_i}, s1={s1_i}, sub_b={sub_b}"
            )
    out: dict[str, torch.Tensor] = {}
    for k, v in targets.items():
        if k == "same_track_mask":
            if v.ndim != 2 or v.shape[0] != v.shape[1] or s1_i > int(v.shape[0]):
                raise ValueError(
                    f"same_track_mask must be square (B, B) with B >= {s1_i}, got shape={tuple(v.shape)}"
                )
            out[k] = v[s0_i:s1_i, s0_i:s1_i].contiguous()
        elif k == "pair_valid":
            if v.ndim != 1 or (s0_i % 2) != 0 or (s1_i % 2) != 0 or (s1_i // 2) > int(v.shape[0]):
                raise ValueError(
                    f"pair_valid must be 1D (B//2,) with even slice [{s0_i}:{s1_i}], got shape={tuple(v.shape)}"
                )
            out[k] = v[s0_i // 2 : s1_i // 2].contiguous()
        else:
            if s1_i > int(v.shape[0]):
                raise ValueError(f"Target {k!r} dim-0 {int(v.shape[0])} < slice end {s1_i}")
            out[k] = v[s0_i:s1_i].contiguous()
    return out


def assemble_stage1_resume_batch(
    items: list[tuple[Any, dict[str, torch.Tensor]]],
    *,
    device: torch.device,
    defer_u8_dequant: bool,
    use_paired_chunks: bool,
) -> tuple[Any, dict[str, torch.Tensor]]:
    """Assemble Stage-1 resume items into `(x_b, tgt_b)` with identical keys/shapes to the main loop."""
    if use_paired_chunks:
        x_raw, tgt_raw = collate_stage1_paired_chunks(items)
    else:
        if isinstance(items[0][0], dict) and "feats_u8" in items[0][0]:
            x_raw = {
                "feats_u8": torch.stack([it[0]["feats_u8"] for it in items], dim=0),
                "feats_lo_sc": torch.stack([it[0]["feats_lo_sc"] for it in items], dim=0),
                "aux_stats": torch.stack([it[0]["aux_stats"] for it in items], dim=0),
            }
        elif isinstance(items[0][0], dict):
            x_raw = {
                "feats": torch.stack([it[0]["feats"] for it in items], dim=0),
                "aux_stats": torch.stack([it[0]["aux_stats"] for it in items], dim=0),
            }
        else:
            x_raw = torch.stack([it[0] for it in items], dim=0)
        tgt_raw = {
            k: torch.stack([it[1][k] for it in items], dim=0)
            for k in items[0][1].keys()
        }

    if isinstance(x_raw, dict) and "feats_u8" in x_raw:
        x_b: Any = _move_batch_to_device(x_raw, device, defer_u8_dequant=bool(defer_u8_dequant))
    elif isinstance(x_raw, dict):
        x_b = {
            "feats": x_raw["feats"].to(device).float(),
            "aux_stats": x_raw["aux_stats"].to(device).float(),
        }
    else:
        x_b = x_raw.to(device).float() * (1.0 / 32768.0)
    tgt_b = {k: v.to(device) for k, v in tgt_raw.items()}
    return x_b, tgt_b


class ShmOpusCache:
    """Low-RAM indexed audio store over NVMe `.tar` shards + optional `DiskFrontendMmapCache` / `DiskPcmMmapCache`.

    Replaces the legacy in-RAM `self._bytes_by_key` dictionary with a `< 25 MB` `TarAudioOffsetIndex`
    (and optional on-disk `fp16` frontend or `int16` PCM flat-file cache) plus persistent per-process
    `libopus` 24 kHz center-15s decoding. Zero raw `.opus` bytes are ever held in Python heap!
    """

    def __init__(
        self,
        cache_dir: str | Path = "/dev/shm/eigenrhythm_w3_opus",
        *,
        decode_workers: int = 8,
        n_samples: int = 360_000,
        target_sr: int = 24_000,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.decode_workers = max(1, int(decode_workers))
        self.n_samples = int(n_samples)
        self.target_sr = int(target_sr)
        self.tar_index = TarAudioOffsetIndex()
        self.pcm_mmap: DiskPcmMmapCache | None = None
        self.frontend_mmap: DiskFrontendMmapCache | None = None
        self._fd_cache: dict[int, int] = {}
        self._opus_dec: _LibOpusCenterDecoder | None = None

    def load_from_tars(self, tar_paths: list[str | Path], *, allowed_keys: set[str] | None = None) -> int:
        """Index `.tar` byte offsets on disk without loading `.opus` payloads into Python RAM."""
        return self.tar_index.index_tars(tar_paths, allowed_keys=allowed_keys)

    def enable_frontend_mmap(
        self,
        frontend: torch.nn.Module,
        mmap_dir: str | Path | None = None,
        *,
        keys: list[str] | None = None,
        tar_sources: list[str | Path] | None = None,
        tar_fetcher: Callable[[str | Path, Path], Path] | None = None,
        device: torch.device = torch.device("cpu"),
        batch_size: int = 64,
        num_workers: int | None = None,
        unlink_after_tar: bool = False,
        quantize_u8: bool = False,
    ) -> dict[str, Any]:
        """Build a streaming NVMe `fp16` (`~74.7 GB`) or 1-pass `uint8` (`~36.3 GB`) frontend cache."""
        dst = Path(mmap_dir) if mmap_dir is not None else (self.cache_dir / "frontend_mmap")
        cache = DiskFrontendMmapCache(dst, n_samples=self.n_samples, target_sr=self.target_sr)
        sel_keys = list(keys) if keys is not None else list(self.tar_index.keys)
        srcs = list(tar_sources) if tar_sources is not None else list(self.tar_index.tar_paths)
        meta = cache.build_streaming(
            tar_sources=srcs,
            keys=sel_keys,
            frontend=frontend,
            device=device,
            tar_fetcher=tar_fetcher,
            unlink_after_tar=unlink_after_tar,
            batch_size=batch_size,
            num_workers=self.decode_workers if num_workers is None else int(num_workers),
            quantize_u8=quantize_u8,
        )
        self.frontend_mmap = cache
        return meta

    def enable_pcm_mmap(
        self,
        mmap_dir: str | Path | None = None,
        *,
        keys: list[str] | None = None,
        num_workers: int | None = None,
        evict_source_tars: bool = False,
    ) -> dict[str, Any]:
        """Build an optional NVMe on-disk `int16` PCM mmap cache from the indexed tars."""
        dst = Path(mmap_dir) if mmap_dir is not None else (self.cache_dir / "pcm_mmap")
        cache = DiskPcmMmapCache(dst, n_samples=self.n_samples, target_sr=self.target_sr)
        meta = cache.build_from_tar_index(
            self.tar_index,
            keys=keys,
            num_workers=self.decode_workers if num_workers is None else int(num_workers),
            evict_source_tars=evict_source_tars,
        )
        self.pcm_mmap = cache
        return meta

    def has(self, key: str) -> bool:
        if self.frontend_mmap is not None and self.frontend_mmap.has(key):
            return True
        if self.pcm_mmap is not None and self.pcm_mmap.has(key):
            return True
        return self.tar_index.has(key)

    def index_memory_bytes(self) -> int:
        mem = self.tar_index.index_memory_bytes()
        if self.pcm_mmap is not None:
            mem += self.pcm_mmap.index_memory_bytes()
        if self.frontend_mmap is not None:
            mem += self.frontend_mmap.index_memory_bytes()
        return mem

    def total_bytes(self) -> int:
        """Return RAM index memory footprint (zero raw `.opus` payload bytes in Python RAM!)."""
        return self.index_memory_bytes()

    def __len__(self) -> int:
        if self.frontend_mmap is not None:
            return len(self.frontend_mmap)
        if self.pcm_mmap is not None:
            return len(self.pcm_mmap)
        return len(self.tar_index)

    def _ensure_decoder(self) -> _LibOpusCenterDecoder:
        if self._opus_dec is None:
            self._opus_dec = _LibOpusCenterDecoder(target_sr=self.target_sr, max_samples=self.n_samples)
        return self._opus_dec

    def decode_one_int16(self, key: str, *, n_samples: int | None = None) -> np.ndarray:
        """Decode/read exact center window for `key` as `(2, n_samples)` `int16` (strict center crop!)."""
        ns = self.n_samples if n_samples is None else int(n_samples)
        if self.pcm_mmap is not None and self.pcm_mmap.has(key) and ns == self.pcm_mmap.n_samples:
            return self.pcm_mmap.read_int16(key)
        raw = self.tar_index.read_raw_bytes(key, fd_cache=self._fd_cache)
        return decode_center_window_fast(
            raw,
            target_sr=self.target_sr,
            target_samples=ns,
            as_int16=True,
            opus_dec=self._ensure_decoder(),
        )

    def decode_batch(
        self,
        keys: list[str],
        *,
        n_samples: int = 360_000,
        random_crop: bool = False,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """Decode a small probe/batch of clips into `(B, 2, n_samples)` float32 (strict center crop)."""
        if random_crop:
            raise ValueError(
                "random_crop=True is forbidden in Wave 3 center-aligned audio loading (`p7-07` invariant)!"
            )
        arrs = [self.decode_one_int16(k, n_samples=n_samples) for k in keys]
        t_i16 = torch.from_numpy(np.stack(arrs, axis=0)).to(device, non_blocking=True)
        return t_i16.float() * (1.0 / 32768.0)

    def close(self) -> None:
        for fd in self._fd_cache.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fd_cache.clear()
        if self._opus_dec is not None:
            self._opus_dec.close()
            self._opus_dec = None


class ShmFrontendCache:
    """Guarded `/dev/shm` `fp16` precomputed frontend cache (for small/windowed sets; capped at 8 GB)."""

    MAX_BYTES_DEFAULT = 8 * (1024 ** 3)  # Guard against accidental 77.2 GB full-corpus allocation!

    def __init__(self, cache_dir: str | Path = "/dev/shm/eigenrhythm_w3_feats", *, max_bytes: int = MAX_BYTES_DEFAULT):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.feats_path = self.cache_dir / "feats_fp16.npy"
        self.aux_path = self.cache_dir / "aux_fp16.npy"
        self.meta_path = self.cache_dir / "meta.json"
        self._feats: np.ndarray | None = None
        self._aux: np.ndarray | None = None

    def populate_from_arrays(
        self, feats: np.ndarray, aux_stats: np.ndarray, stems: list[str] | None = None
    ) -> dict[str, Any]:
        est_bytes = int(feats.size + aux_stats.size) * 2
        if est_bytes > self.max_bytes:
            raise MemoryError(
                f"ShmFrontendCache refused allocation of {est_bytes / (1024**3):.2f} GB > cap "
                f"{self.max_bytes / (1024**3):.2f} GB; use ShmOpusCache / TarAudioOffsetIndex instead!"
            )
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


# ---------------------------------------------------------------------------
# 3. Exact Verified Stage-2 CF Bijection (NO `idx % n_tracks` EVER!)
# ---------------------------------------------------------------------------


# Default source-balanced sampling weights for Stage-2 CF training
# (source 0 = ListenBrainz 2026 clean, 1 = Spotify MPD 100k, 2 = MLHD+ complete,
#  3 = LastFM-360k Zenodo, 4 = LFM-1b Zenodo)
DEFAULT_STAGE2_SOURCE_WEIGHTS: dict[int, float] = {
    0: 0.60,
    1: 0.25,
    2: 0.15,
}
DEFAULT_STAGE2_ARTIST_SOURCE_WEIGHTS: dict[int, float] = {
    0: 0.45,
    1: 0.20,
    2: 0.15,
    3: 0.10,
    4: 0.10,
}


def _parse_source_weights_spec(spec: str | dict[int, float] | None) -> dict[int, float] | None:
    """Parse `'0:0.6,1:0.25,2:0.15'` or dict into `{int: float}` source weights."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        return {int(k): float(v) for k, v in spec.items() if float(v) > 0.0}
    raw = str(spec).strip()
    if not raw:
        return None
    out: dict[int, float] = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k_s, v_s = tok.split(":", 1)
        val = float(v_s.strip())
        if val > 0.0:
            out[int(k_s.strip())] = val
    return out or None


class AlignedStage2CFDataset:
    """Strictly aligned Stage-2 CF pair sampler over `bench_train_manifest.json` + `#576` surgical NPZ.

    Enforces:
      1. Exact verified `orig_idx <-> local_idx` bijection against `bench_train_manifest.json`
         (and `stage2_cf_targets.npz["orig_train_indices"]` when provided).
      2. Zero held-out R6 / `p6_holdout` / `eval_orig_ids` overlap (`Stage2AlignmentError` if violated).
      3. Drops any surgical CSR interaction referencing an unaligned or held-out `orig_idx`
         (NEVER wraps via `% n_tracks`!).
      4. Multi-source balancing via `t_source_id` / `a_source_id` (preventing 2005-2017 MPD/MLHD
         from drowning modern LB 2026), inverse-frequency power-law track debiasing, 0.0%
         same-artist positive pairs, hard-negative (`neg_pairs`) + `dup_or_collab_pairs` wiring,
         and optional strictly zero-leakage surgical artist-user positive pairs.
    """

    def __init__(
        self,
        bench_manifest_path: str | Path,
        *,
        surgical_npz_path: str | Path | None = None,
        stage2_cf_targets_path: str | Path | None = None,
        svd_dim: int | None = None,
        wide_pairs_path: str | Path | None = None,
        wide_pair_pop_temp: float = 0.75,
        blocked_orig_ids: set[int] | None = None,
        source_weights: dict[int, float] | None = None,
        track_debias_alpha: float = 0.5,
        exclude_same_artist_pos: bool = True,
        artist_pair_prob: float = 0.0,
        artist_source_weights: dict[int, float] | None = None,
        artist_pair_weight_scale: float = 0.65,
        seed: int = 7,
    ):
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        manifest = json.loads(Path(bench_manifest_path).read_text(encoding="utf-8"))
        if not isinstance(manifest, list) or not manifest:
            raise Stage2AlignmentError(f"Empty or invalid bench_train_manifest: {bench_manifest_path}")

        self.manifest: list[dict[str, Any]] = manifest
        self.n_tracks = len(manifest)
        self.local_to_orig = np.array([int(r["orig_idx"]) for r in manifest], dtype=np.int64)
        self.local_artist_id = np.array([int(r["artist_id"]) for r in manifest], dtype=np.int64)
        self.local_chunks: list[list[str]] = [list(r["chunks"]) for r in manifest]
        self.orig_to_local: dict[int, int] = {}
        for local_i, row in enumerate(manifest):
            if int(row.get("local_idx", local_i)) != local_i:
                raise Stage2AlignmentError(f"Non-contiguous local_idx at row {local_i}: {row}")
            oi = int(row["orig_idx"])
            if oi in self.orig_to_local:
                raise Stage2AlignmentError(f"Duplicate orig_idx={oi} in bench_train_manifest")
            self.orig_to_local[oi] = local_i

        self.blocked_orig_ids: set[int] = set(int(x) for x in (blocked_orig_ids or ()))
        n_unique_artists = len(set(self.local_artist_id.tolist()))
        self.exclude_same_artist_pos: bool = bool(exclude_same_artist_pos) and (n_unique_artists >= 2)
        self.track_debias_alpha: float = max(0.0, float(track_debias_alpha))
        self.source_weights: dict[int, float] = dict(
            DEFAULT_STAGE2_SOURCE_WEIGHTS if source_weights is None else source_weights
        )
        self.artist_pair_prob: float = min(1.0, max(0.0, float(artist_pair_prob)))
        self.artist_source_weights: dict[int, float] = dict(
            DEFAULT_STAGE2_ARTIST_SOURCE_WEIGHTS if artist_source_weights is None else artist_source_weights
        )
        self.artist_pair_weight_scale: float = float(artist_pair_weight_scale)

        # Load optional targets (SVD 64-d or 384-d, base pairs, FM-1 hard neg_pairs, dup_or_collab_pairs)
        self.svd_targets: np.ndarray | None = None
        self.svd_64: np.ndarray | None = None
        self.svd_mask: np.ndarray | None = None
        self.base_pairs: np.ndarray | None = None
        self.base_weights: np.ndarray | None = None
        self.neg_adj: dict[int, dict[int, float]] = {}
        self.dup_adj: dict[int, set[int]] = {}
        self.n_neg_pairs: int = 0
        self.n_dup_or_collab_pairs: int = 0

        if stage2_cf_targets_path is not None:
            with np.load(Path(stage2_cf_targets_path), allow_pickle=False) as s2:
                s2_orig = s2["orig_train_indices"].astype(np.int64)
                if not np.array_equal(self.local_to_orig, s2_orig):
                    raise Stage2AlignmentError(
                        "stage2_cf_targets.npz orig_train_indices does NOT match bench_train_manifest orig_idx!"
                    )
                svd_key_order: list[str] = []
                if svd_dim is not None:
                    svd_key_order.append(f"svd_{int(svd_dim)}")
                svd_key_order.extend(["svd_target", "svd_384", "svd_64", "svd"])
                for sk in svd_key_order:
                    if sk in s2.files:
                        self.svd_targets = s2[sk].astype(np.float32)
                        break
                self.svd_64 = self.svd_targets
                if "svd_mask" in s2.files:
                    self.svd_mask = s2["svd_mask"].astype(bool)
                if "pairs" in s2.files and "weights" in s2.files:
                    bp = s2["pairs"].astype(np.int64)
                    bw = s2["weights"].astype(np.float32)
                    if self.exclude_same_artist_pos and len(bp) > 0:
                        diff_art = self.local_artist_id[bp[:, 0]] != self.local_artist_id[bp[:, 1]]
                        if bool(diff_art.any()):
                            bp = bp[diff_art]
                            bw = bw[diff_art]
                    self.base_pairs = bp
                    self.base_weights = bw
                if "neg_pairs" in s2.files:
                    np_arr = s2["neg_pairs"].astype(np.int64)
                    nw_arr = (
                        s2["neg_weights"].astype(np.float32)
                        if "neg_weights" in s2.files
                        else np.ones(len(np_arr), dtype=np.float32)
                    )
                    n_tr = self.n_tracks
                    neg_adj: dict[int, dict[int, float]] = {}
                    n_added = 0
                    for (u_i, v_j), w_v in zip(np_arr.tolist(), nw_arr.tolist()):
                        if u_i == v_j or not (0 <= u_i < n_tr and 0 <= v_j < n_tr):
                            continue
                        wf = float(w_v)
                        if wf <= 0.0:
                            continue
                        du = neg_adj.setdefault(u_i, {})
                        if wf > du.get(v_j, 0.0):
                            du[v_j] = wf
                        dv = neg_adj.setdefault(v_j, {})
                        if wf > dv.get(u_i, 0.0):
                            dv[u_i] = wf
                        n_added += 1
                    self.neg_adj = neg_adj
                    self.n_neg_pairs = n_added
                if "dup_or_collab_pairs" in s2.files:
                    dp_arr = s2["dup_or_collab_pairs"].astype(np.int64)
                    n_tr = self.n_tracks
                    dup_adj: dict[int, set[int]] = {}
                    n_dup = 0
                    for u_i, v_j in dp_arr.tolist():
                        if u_i == v_j or not (0 <= u_i < n_tr and 0 <= v_j < n_tr):
                            continue
                        dup_adj.setdefault(u_i, set()).add(v_j)
                        dup_adj.setdefault(v_j, set()).add(u_i)
                        n_dup += 1
                    self.dup_adj = dup_adj
                    self.n_dup_or_collab_pairs = n_dup

        # Hard zero-leakage check against explicitly blocked held-out track orig_ids
        overlap = set(self.orig_to_local.keys()) & self.blocked_orig_ids
        if overlap:
            raise Stage2AlignmentError(
                f"ZERO-LEAKAGE ABORT: {len(overlap)} blocked held-out orig_ids found in Stage-2 manifest!"
            )

        # Build aligned user-item lists strictly from surgical NPZ rows that map to train-only orig_idx!
        self.aligned_user_items: list[tuple[np.ndarray, np.ndarray]] = []
        self.aligned_user_sources: list[int] = []
        self.n_dropped_unaligned_interactions = 0
        self.n_kept_aligned_interactions = 0
        self.n_dropped_same_artist_only_users = 0

        # Optional strictly zero-leakage artist-user CSR (only parsed when artist_pair_prob > 0)
        self._artist_csr: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.n_aligned_artist_users: int = 0
        self.n_kept_artist_interactions: int = 0

        if surgical_npz_path is not None:
            with np.load(Path(surgical_npz_path), allow_pickle=False) as z:
                t_ptr = z["t_ptr"].astype(np.int64)
                t_idx = z["t_idx"].astype(np.int64)
                t_cnt = z["t_cnt"].astype(np.float32)
                n_t_users = max(0, len(t_ptr) - 1)
                t_src = (
                    z["t_source_id"].astype(np.int64)
                    if "t_source_id" in z.files and len(z["t_source_id"]) == n_t_users
                    else np.zeros(n_t_users, dtype=np.int64)
                )

                for u in range(n_t_users):
                    s0, s1 = int(t_ptr[u]), int(t_ptr[u + 1])
                    if s1 - s0 < 2:
                        continue
                    orig_items = t_idx[s0:s1]
                    cnts = t_cnt[s0:s1]
                    loc_list: list[int] = []
                    cnt_list: list[float] = []
                    for oi, c in zip(orig_items.tolist(), cnts.tolist()):
                        if oi in self.blocked_orig_ids:
                            self.n_dropped_unaligned_interactions += 1
                            continue
                        li = self.orig_to_local.get(int(oi))
                        if li is None:
                            self.n_dropped_unaligned_interactions += 1
                            continue
                        loc_list.append(li)
                        cnt_list.append(float(c))
                    if len(loc_list) >= 2:
                        loc_arr = np.asarray(loc_list, dtype=np.int64)
                        if self.exclude_same_artist_pos:
                            arts_u = self.local_artist_id[loc_arr]
                            if int(np.unique(arts_u).size) < 2:
                                self.n_dropped_same_artist_only_users += 1
                                continue
                        self.aligned_user_items.append((loc_arr, np.asarray(cnt_list, dtype=np.float32)))
                        self.aligned_user_sources.append(int(t_src[u]))
                        self.n_kept_aligned_interactions += len(loc_list)

                if self.artist_pair_prob > 0.0 and {"a_ptr", "a_idx", "a_cnt"}.issubset(set(z.files)):
                    a_ptr = z["a_ptr"].astype(np.int64)
                    a_idx = z["a_idx"].astype(np.int32)
                    a_cnt = z["a_cnt"].astype(np.float32)
                    n_a_users = max(0, len(a_ptr) - 1)
                    a_src = (
                        z["a_source_id"].astype(np.int64)
                        if "a_source_id" in z.files and len(z["a_source_id"]) == n_a_users
                        else np.zeros(n_a_users, dtype=np.int64)
                    )
                    allowed_arts = {int(a) for a in self.local_artist_id.tolist()}
                    self._artist_csr = self._filter_artist_csr_to_allowed_artists(
                        a_ptr, a_idx, a_cnt, a_src, allowed_arts
                    )

        self.wide_pairs: WidePairTable | None = None
        if wide_pairs_path is not None:
            self.wide_pairs = load_wide_stage2_pairs(
                wide_pairs_path,
                orig_to_local=self.orig_to_local,
                n_tracks=self.n_tracks,
                local_artist_id=self.local_artist_id,
                blocked_orig_ids=self.blocked_orig_ids,
                exclude_same_artist_pos=self.exclude_same_artist_pos,
                pop_temp=float(wide_pair_pop_temp),
            )

        if not self.aligned_user_items and self.base_pairs is None and self.wide_pairs is None:
            raise Stage2AlignmentError(
                "AlignedStage2CFDataset has neither aligned surgical users, wide_pairs, nor base_pairs"
            )

        self.active_local_indices: set[int] = set(range(self.n_tracks))
        self.active_artist_ids: set[int] = {int(a) for a in self.local_artist_id.tolist()}
        self._rebuild_sampling_tables()

    def collect_co_listen_graph(
        self,
    ) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray] | None]:
        """Collect all positive co-listen edges `(E, 2)` and user-item CSR for hard-negative exclusion."""
        edge_parts: list[np.ndarray] = []
        if self.wide_pairs is not None and self.wide_pairs.n_pairs > 0:
            edge_parts.append(self.wide_pairs.edges_array())
        if self.base_pairs is not None and len(self.base_pairs) > 0:
            edge_parts.append(self.base_pairs.astype(np.int64, copy=False))
        edges = np.concatenate(edge_parts, axis=0) if edge_parts else None

        user_csr: tuple[np.ndarray, np.ndarray] | None = None
        if self.aligned_user_items:
            lens = [len(items) for items, _ in self.aligned_user_items]
            ptr = np.empty(len(lens) + 1, dtype=np.int64)
            ptr[0] = 0
            np.cumsum(np.asarray(lens, dtype=np.int64), out=ptr[1:])
            idx = np.concatenate([items.astype(np.int64, copy=False) for items, _ in self.aligned_user_items])
            user_csr = (ptr, idx)
        return edges, user_csr

    @staticmethod
    def _filter_artist_csr_to_allowed_artists(
        a_ptr: np.ndarray,
        a_idx: np.ndarray,
        a_cnt: np.ndarray,
        a_src: np.ndarray,
        allowed_artists: set[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Vectorized zero-leakage filtering of surgical artist CSR to strictly allowed train artists."""
        n_u = max(0, len(a_ptr) - 1)
        if n_u == 0 or len(a_idx) == 0 or len(allowed_artists) < 2:
            return None
        max_aid = max(int(a_idx.max()), max(allowed_artists))
        mask_lut = np.zeros(max_aid + 1, dtype=bool)
        for aid in allowed_artists:
            if 0 <= aid <= max_aid:
                mask_lut[aid] = True
        in_range = (a_idx >= 0) & (a_idx <= max_aid)
        keep_e = in_range & mask_lut[np.where(in_range, a_idx, 0)]
        if not bool(keep_e.any()):
            return None
        row_lens = np.diff(a_ptr)
        # Per-row kept counts using prefix sum of keep_e
        csum = np.empty(len(keep_e) + 1, dtype=np.int64)
        csum[0] = 0
        np.cumsum(keep_e, out=csum[1:])
        kept_per_row = csum[a_ptr[1:]] - csum[a_ptr[:-1]]
        keep_u = kept_per_row >= 2
        if not bool(keep_u.any()):
            return None
        row_ids = np.repeat(np.arange(n_u, dtype=np.int64), row_lens)
        edge_keep = keep_e & keep_u[row_ids]
        f_idx = a_idx[edge_keep].astype(np.int32, copy=False)
        f_cnt = a_cnt[edge_keep].astype(np.float32, copy=False)
        f_lens = kept_per_row[keep_u]
        f_ptr = np.empty(len(f_lens) + 1, dtype=np.int64)
        f_ptr[0] = 0
        np.cumsum(f_lens, out=f_ptr[1:])
        f_src = a_src[keep_u].astype(np.int64, copy=False)
        return f_ptr, f_idx, f_cnt, f_src

    def _rebuild_sampling_tables(self) -> None:
        """Precompute source-balanced CDFs, inverse-frequency track/artist debiasing tables, and artist maps."""
        alpha = float(self.track_debias_alpha)

        # 1. Track frequency & inverse-frequency weights across kept aligned interactions
        track_freq = np.zeros(self.n_tracks, dtype=np.int64)
        for items, _cnts in self.aligned_user_items:
            np.add.at(track_freq, items, 1)
        self.track_freq = track_freq
        if alpha > 0.0:
            inv_track_w = np.power(np.maximum(track_freq.astype(np.float64), 1.0), -alpha)
        else:
            inv_track_w = np.ones(self.n_tracks, dtype=np.float64)
        self._inv_track_w = inv_track_w

        # 2. Per-user normalized item sampling probabilities & cross-artist vectors
        user_item_probs: list[np.ndarray] = []
        user_item_artists: list[np.ndarray] = []
        user_rarity = np.ones(len(self.aligned_user_items), dtype=np.float64)
        for u_i, (items, cnts) in enumerate(self.aligned_user_items):
            p = (np.log1p(np.maximum(cnts.astype(np.float64), 0.0)) + 1e-3) * inv_track_w[items]
            p_sum = float(p.sum())
            if p_sum <= 0.0 or not np.isfinite(p_sum):
                p = np.full(len(items), 1.0 / max(1, len(items)), dtype=np.float64)
            else:
                p = p / p_sum
            user_item_probs.append(p)
            user_item_artists.append(self.local_artist_id[items])
            if alpha > 0.0:
                user_rarity[u_i] = float(np.mean(inv_track_w[items]))
        self._user_item_probs = user_item_probs
        self._user_item_artists = user_item_artists

        # 3. Hierarchical source-balanced track-user sampling tables
        src_to_rows: dict[int, list[int]] = {}
        for u_i, sid in enumerate(self.aligned_user_sources):
            src_to_rows.setdefault(int(sid), []).append(u_i)
        self._source_ids = sorted(src_to_rows.keys())
        self._source_user_indices: list[np.ndarray] = []
        self._source_user_cdf: list[np.ndarray] = []
        src_w_list: list[float] = []
        for sid in self._source_ids:
            u_arr = np.asarray(src_to_rows[sid], dtype=np.int64)
            self._source_user_indices.append(u_arr)
            rw = user_rarity[u_arr]
            if alpha > 0.0 and len(rw) > 1:
                med = max(float(np.median(rw)), 1e-9)
                rw = np.clip(rw, 0.1 * med, 10.0 * med)
            else:
                rw = np.ones(len(u_arr), dtype=np.float64)
            cdf = np.cumsum(rw)
            cdf /= max(float(cdf[-1]), 1e-12)
            cdf[-1] = 1.0
            self._source_user_cdf.append(cdf)
            src_w_list.append(float(self.source_weights.get(sid, 0.10)))
        if src_w_list:
            sw = np.asarray(src_w_list, dtype=np.float64)
            sw_sum = float(sw.sum())
            self._source_probs = (sw / sw_sum) if sw_sum > 0.0 else np.full(len(sw), 1.0 / len(sw))
        else:
            self._source_probs = np.zeros(0, dtype=np.float64)
        self.source_user_counts: dict[int, int] = {sid: len(src_to_rows[sid]) for sid in self._source_ids}

        # 4. Artist -> allowed local train tracks map + artist-user sampling tables (strictly zero-leakage)
        art_to_loc: dict[int, list[int]] = {}
        for li in sorted(self.active_local_indices):
            art_to_loc.setdefault(int(self.local_artist_id[li]), []).append(li)
        self._artist_to_locals: dict[int, np.ndarray] = {
            aid: np.asarray(locs, dtype=np.int64) for aid, locs in art_to_loc.items()
        }
        self._artist_local_probs: dict[int, np.ndarray] = {}
        for aid, locs in self._artist_to_locals.items():
            lw = inv_track_w[locs]
            s = float(lw.sum())
            self._artist_local_probs[aid] = (lw / s) if s > 0.0 else np.full(len(locs), 1.0 / len(locs))

        self._art_source_ids: list[int] = []
        self._art_source_probs = np.zeros(0, dtype=np.float64)
        self._art_source_rows: list[np.ndarray] = []
        self._art_inv_freq = np.zeros(0, dtype=np.float64)
        self.n_aligned_artist_users = 0
        self.n_kept_artist_interactions = 0
        if self._artist_csr is not None:
            a_ptr, a_idx, _a_cnt, a_src = self._artist_csr
            n_au = max(0, len(a_ptr) - 1)
            self.n_aligned_artist_users = n_au
            self.n_kept_artist_interactions = int(len(a_idx))
            if n_au > 0 and len(a_idx) > 0:
                max_a = int(a_idx.max())
                afreq = np.bincount(a_idx, minlength=max_a + 1).astype(np.float64)
                if alpha > 0.0:
                    self._art_inv_freq = np.power(np.maximum(afreq, 1.0), -alpha)
                else:
                    self._art_inv_freq = np.ones(max_a + 1, dtype=np.float64)
                asrc_ids = sorted(set(a_src.tolist()))
                aw_list: list[float] = []
                for sid in asrc_ids:
                    rows = np.flatnonzero(a_src == sid).astype(np.int64)
                    if len(rows) > 0:
                        self._art_source_ids.append(int(sid))
                        self._art_source_rows.append(rows)
                        aw_list.append(float(self.artist_source_weights.get(int(sid), 0.05)))
                if aw_list:
                    aw = np.asarray(aw_list, dtype=np.float64)
                    self._art_source_probs = aw / float(aw.sum())

    def build_batch_pair_matrices(
        self,
        local_a: np.ndarray,
        local_b: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Build `(B, B)` hard-negative `neg_weight_matrix` and `dup_or_collab` `extra_ignore_mask`."""
        ia_l = np.asarray(local_a, dtype=np.int64).tolist()
        ib_l = np.asarray(local_b, dtype=np.int64).tolist()
        B = len(ia_l)
        if B == 0 or (not self.neg_adj and not self.dup_adj):
            return None, None
        b_pos: dict[int, list[int]] = {}
        for ci, v in enumerate(ib_l):
            b_pos.setdefault(v, []).append(ci)

        neg_mat: np.ndarray | None = None
        if self.neg_adj:
            neg_mat = np.zeros((B, B), dtype=np.float32)
            for ri, u in enumerate(ia_l):
                adj = self.neg_adj.get(u)
                if not adj:
                    continue
                if len(adj) <= len(b_pos):
                    for v, w in adj.items():
                        cols = b_pos.get(v)
                        if cols is not None:
                            for ci in cols:
                                if ci != ri:
                                    neg_mat[ri, ci] = w
                else:
                    for v, cols in b_pos.items():
                        w = adj.get(v)
                        if w is not None:
                            for ci in cols:
                                if ci != ri:
                                    neg_mat[ri, ci] = w

        dup_mat: np.ndarray | None = None
        if self.dup_adj:
            dup_mat = np.zeros((B, B), dtype=bool)
            for ri, u in enumerate(ia_l):
                dadj = self.dup_adj.get(u)
                if not dadj:
                    continue
                for v in dadj:
                    cols = b_pos.get(v)
                    if cols is not None:
                        for ci in cols:
                            if ci != ri:
                                dup_mat[ri, ci] = True
        return neg_mat, dup_mat

    def _draw_track_user_pair(self, g: np.random.Generator) -> tuple[int, int, float, int]:
        """Sample one source-balanced, inverse-frequency debiased cross-artist track pair."""
        s_idx = int(g.choice(len(self._source_ids), p=self._source_probs))
        cdf = self._source_user_cdf[s_idx]
        u_pos = int(np.searchsorted(cdf, float(g.random()), side="right"))
        if u_pos >= len(cdf):
            u_pos = len(cdf) - 1
        u = int(self._source_user_indices[s_idx][u_pos])
        items, cnts = self.aligned_user_items[u]
        p = self._user_item_probs[u]

        # Draw first item
        c1 = np.cumsum(p)
        c1[-1] = 1.0
        i1 = int(np.searchsorted(c1, float(g.random()), side="right"))
        if i1 >= len(items):
            i1 = len(items) - 1

        if self.exclude_same_artist_pos:
            arts = self._user_item_artists[u]
            mask2 = arts != arts[i1]
            p2 = np.where(mask2, p, 0.0)
            s2 = float(p2.sum())
            if s2 > 0.0:
                c2 = np.cumsum(p2 / s2)
                c2[-1] = 1.0
                i2 = int(np.searchsorted(c2, float(g.random()), side="right"))
                if i2 >= len(items):
                    i2 = len(items) - 1
            else:
                # Defensive fallback if user only had 1 artist
                other = np.flatnonzero(np.arange(len(items)) != i1)
                i2 = int(other[int(g.integers(0, len(other)))])
        else:
            p2 = p.copy()
            p2[i1] = 0.0
            s2 = float(p2.sum())
            if s2 > 0.0:
                c2 = np.cumsum(p2 / s2)
                c2[-1] = 1.0
                i2 = int(np.searchsorted(c2, float(g.random()), side="right"))
                if i2 >= len(items):
                    i2 = len(items) - 1
            else:
                other = np.flatnonzero(np.arange(len(items)) != i1)
                i2 = int(other[int(g.integers(0, len(other)))])

        la = int(items[i1])
        lb = int(items[i2])
        w = float(min(1.0, np.sqrt(float(cnts[i1]) * float(cnts[i2])) / 5.0 + 0.25))
        return la, lb, w, int(self._source_ids[s_idx])

    def _draw_artist_user_pair(self, g: np.random.Generator) -> tuple[int, int, float, int]:
        """Sample one zero-leakage cross-artist pair from surgical artist-user CSR."""
        assert self._artist_csr is not None
        a_ptr, a_idx, a_cnt, _a_src = self._artist_csr
        s_idx = int(g.choice(len(self._art_source_ids), p=self._art_source_probs))
        rows = self._art_source_rows[s_idx]
        u = int(rows[int(g.integers(0, len(rows)))])
        p0, p1 = int(a_ptr[u]), int(a_ptr[u + 1])
        arts = a_idx[p0:p1]
        cnts = a_cnt[p0:p1]
        pa = (np.log1p(np.maximum(cnts.astype(np.float64), 0.0)) + 1e-3) * self._art_inv_freq[arts]
        pa /= max(float(pa.sum()), 1e-12)
        c1 = np.cumsum(pa)
        c1[-1] = 1.0
        i1 = int(np.searchsorted(c1, float(g.random()), side="right"))
        if i1 >= len(arts):
            i1 = len(arts) - 1
        a1 = int(arts[i1])
        pa2 = np.where(arts != a1, pa, 0.0)
        s2 = float(pa2.sum())
        if s2 > 0.0:
            c2 = np.cumsum(pa2 / s2)
            c2[-1] = 1.0
            i2 = int(np.searchsorted(c2, float(g.random()), side="right"))
            if i2 >= len(arts):
                i2 = len(arts) - 1
        else:
            other = np.flatnonzero(arts != a1)
            i2 = int(other[int(g.integers(0, len(other)))])
        a2 = int(arts[i2])

        locs1 = self._artist_to_locals[a1]
        locs2 = self._artist_to_locals[a2]
        la = int(locs1[int(g.choice(len(locs1), p=self._artist_local_probs[a1]))]) if len(locs1) > 1 else int(locs1[0])
        lb = int(locs2[int(g.choice(len(locs2), p=self._artist_local_probs[a2]))]) if len(locs2) > 1 else int(locs2[0])
        base_w = float(min(1.0, np.sqrt(float(cnts[i1]) * float(cnts[i2])) / 5.0 + 0.25))
        w = max(0.15, min(1.0, base_w * self.artist_pair_weight_scale))
        return la, lb, w, int(self._art_source_ids[s_idx])

    def _draw_one_pair_core(self, g: np.random.Generator) -> tuple[int, int, float, int, bool]:
        if self.wide_pairs is not None and self.wide_pairs.n_pairs > 0:
            la, lb, w = self.wide_pairs.sample_one(g)
            return la, lb, w, 0, False
        use_artist = (
            self.artist_pair_prob > 0.0
            and len(self._art_source_ids) > 0
            and (not self.aligned_user_items or float(g.random()) < self.artist_pair_prob)
        )
        if use_artist:
            la, lb, w, sid = self._draw_artist_user_pair(g)
            return la, lb, w, sid, True
        if self.aligned_user_items:
            la, lb, w, sid = self._draw_track_user_pair(g)
            return la, lb, w, sid, False
        assert self.base_pairs is not None and self.base_weights is not None
        sel = int(g.integers(0, len(self.base_pairs)))
        pa = int(self.base_pairs[sel, 0])
        pb = int(self.base_pairs[sel, 1])
        if float(g.random()) < 0.5:
            pa, pb = pb, pa
        return pa, pb, float(self.base_weights[sel]), 0, False

    def sample_one_aligned_pair(self, rng: np.random.Generator | None = None) -> dict[str, Any]:
        """Sample ONE verified aligned `(local_a, local_b)` pair using an explicit per-worker `Generator`."""
        g = rng if rng is not None else self._rng
        la, lb, w, sid, is_artist_pair = self._draw_one_pair_core(g)

        oa = int(self.local_to_orig[la])
        ob = int(self.local_to_orig[lb])
        if self.orig_to_local.get(oa) != la or self.orig_to_local.get(ob) != lb:
            raise Stage2AlignmentError(f"Bijection violation: ({la}->{oa}), ({lb}->{ob})")
        if oa in self.blocked_orig_ids or ob in self.blocked_orig_ids:
            raise Stage2AlignmentError(f"Blocked eval orig_idx leaked into Stage-2 pair: {oa}, {ob}")

        ca_list = self.local_chunks[la]
        cb_list = self.local_chunks[lb]
        chunk_a = ca_list[int(g.integers(0, len(ca_list)))]
        chunk_b = cb_list[int(g.integers(0, len(cb_list)))]
        out: dict[str, Any] = {
            "local_a": la,
            "local_b": lb,
            "orig_a": oa,
            "orig_b": ob,
            "chunk_a": chunk_a,
            "chunk_b": chunk_b,
            "artist_a": int(self.local_artist_id[la]),
            "artist_b": int(self.local_artist_id[lb]),
            "pair_weight": w,
            "source_id": sid,
            "is_artist_pair": is_artist_pair,
        }
        if self.svd_targets is not None and self.svd_mask is not None:
            sa = self.svd_targets[la].copy() if bool(self.svd_mask[la]) else np.zeros_like(self.svd_targets[la])
            sb = self.svd_targets[lb].copy() if bool(self.svd_mask[lb]) else np.zeros_like(self.svd_targets[lb])
            out["svd_target_a"] = sa
            out["svd_target_b"] = sb
        return out

    def sample_aligned_pairs(
        self, batch_size: int, *, rng: np.random.Generator | None = None
    ) -> dict[str, Any]:
        """Sample aligned `(local_a, local_b)` pairs with verified `orig_idx`, source balancing & pair masks."""
        g = rng if rng is not None else self._rng
        B = int(batch_size)
        local_a = np.empty(B, dtype=np.int64)
        local_b = np.empty(B, dtype=np.int64)
        weights = np.empty(B, dtype=np.float32)
        source_ids = np.empty(B, dtype=np.int64)
        is_artist_pair = np.empty(B, dtype=bool)

        for i in range(B):
            la, lb, w, sid, is_ap = self._draw_one_pair_core(g)
            local_a[i] = la
            local_b[i] = lb
            weights[i] = w
            source_ids[i] = sid
            is_artist_pair[i] = is_ap

        orig_a = self.local_to_orig[local_a]
        orig_b = self.local_to_orig[local_b]
        for la, oa, lb, ob in zip(local_a.tolist(), orig_a.tolist(), local_b.tolist(), orig_b.tolist()):
            if self.orig_to_local.get(oa) != la or self.orig_to_local.get(ob) != lb:
                raise Stage2AlignmentError(f"Bijection violation: ({la}->{oa}), ({lb}->{ob})")
            if oa in self.blocked_orig_ids or ob in self.blocked_orig_ids:
                raise Stage2AlignmentError(f"Blocked eval orig_idx leaked into Stage-2 pair: {oa}, {ob}")

        chunks_a = [
            self.local_chunks[li][int(g.integers(0, len(self.local_chunks[li])))]
            for li in local_a.tolist()
        ]
        chunks_b = [
            self.local_chunks[li][int(g.integers(0, len(self.local_chunks[li])))]
            for li in local_b.tolist()
        ]
        out: dict[str, Any] = {
            "local_a": local_a,
            "local_b": local_b,
            "orig_a": orig_a,
            "orig_b": orig_b,
            "chunks_a": chunks_a,
            "chunks_b": chunks_b,
            "artist_a": self.local_artist_id[local_a],
            "artist_b": self.local_artist_id[local_b],
            "pair_weights": weights,
            "source_ids": source_ids,
            "is_artist_pair": is_artist_pair,
        }
        neg_mat, dup_mat = self.build_batch_pair_matrices(local_a, local_b)
        if neg_mat is not None:
            out["neg_weight_matrix"] = neg_mat
        if dup_mat is not None:
            out["extra_ignore_mask"] = dup_mat
        if self.svd_targets is not None and self.svd_mask is not None:
            sa = self.svd_targets[local_a].copy()
            sb = self.svd_targets[local_b].copy()
            sa[~self.svd_mask[local_a]] = 0.0
            sb[~self.svd_mask[local_b]] = 0.0
            out["svd_target_a"] = sa
            out["svd_target_b"] = sb
        return out


def _make_filtered_stage2_view(
    base_ds: AlignedStage2CFDataset,
    allowed_locals: set[int],
    *,
    seed: int,
) -> AlignedStage2CFDataset:
    """Create a zero-copy split view of `AlignedStage2CFDataset` restricted strictly to `allowed_locals`."""
    view = object.__new__(AlignedStage2CFDataset)
    view._seed = int(seed)
    view._rng = np.random.default_rng(int(seed))
    view.manifest = base_ds.manifest
    view.n_tracks = base_ds.n_tracks
    view.local_to_orig = base_ds.local_to_orig
    view.local_artist_id = base_ds.local_artist_id
    view.local_chunks = base_ds.local_chunks
    view.orig_to_local = base_ds.orig_to_local
    view.blocked_orig_ids = set(base_ds.blocked_orig_ids)
    view.svd_targets = getattr(base_ds, "svd_targets", base_ds.svd_64)
    view.svd_64 = view.svd_targets
    view.svd_mask = base_ds.svd_mask
    view.active_local_indices = set(allowed_locals)
    view.active_artist_ids = {int(base_ds.local_artist_id[i]) for i in allowed_locals}
    view.exclude_same_artist_pos = bool(base_ds.exclude_same_artist_pos) and (len(view.active_artist_ids) >= 2)
    view.track_debias_alpha = float(base_ds.track_debias_alpha)
    view.source_weights = dict(base_ds.source_weights)
    view.artist_pair_prob = float(base_ds.artist_pair_prob)
    view.artist_source_weights = dict(base_ds.artist_source_weights)
    view.artist_pair_weight_scale = float(base_ds.artist_pair_weight_scale)

    kept_users: list[tuple[np.ndarray, np.ndarray]] = []
    kept_sources: list[int] = []
    kept_inter = 0
    dropped_inter = 0
    dropped_same_art = 0
    for (items, cnts), sid in zip(base_ds.aligned_user_items, base_ds.aligned_user_sources):
        mask = np.fromiter((int(li) in allowed_locals for li in items.tolist()), dtype=bool, count=len(items))
        n_ok = int(mask.sum())
        dropped_inter += int(len(items) - n_ok)
        if n_ok >= 2:
            sub_items = items[mask].copy()
            if view.exclude_same_artist_pos and int(np.unique(view.local_artist_id[sub_items]).size) < 2:
                dropped_same_art += 1
                continue
            kept_users.append((sub_items, cnts[mask].copy()))
            kept_sources.append(int(sid))
            kept_inter += n_ok
    view.aligned_user_items = kept_users
    view.aligned_user_sources = kept_sources
    view.n_kept_aligned_interactions = kept_inter
    view.n_dropped_unaligned_interactions = dropped_inter
    view.n_dropped_same_artist_only_users = dropped_same_art

    # Restrict hard-negative and dup/collab edges strictly to `allowed_locals` (zero train/val leak!)
    filt_neg: dict[int, dict[int, float]] = {}
    n_neg = 0
    for u, adj in base_ds.neg_adj.items():
        if u not in allowed_locals:
            continue
        sub = {v: w for v, w in adj.items() if v in allowed_locals}
        if sub:
            filt_neg[u] = sub
            n_neg += len(sub)
    view.neg_adj = filt_neg
    view.n_neg_pairs = n_neg // 2

    filt_dup: dict[int, set[int]] = {}
    n_dup = 0
    for u, dadj in base_ds.dup_adj.items():
        if u not in allowed_locals:
            continue
        sub_d = {v for v in dadj if v in allowed_locals}
        if sub_d:
            filt_dup[u] = sub_d
            n_dup += len(sub_d)
    view.dup_adj = filt_dup
    view.n_dup_or_collab_pairs = n_dup // 2

    if base_ds._artist_csr is not None:
        a_ptr, a_idx, a_cnt, a_src = base_ds._artist_csr
        view._artist_csr = AlignedStage2CFDataset._filter_artist_csr_to_allowed_artists(
            a_ptr, a_idx, a_cnt, a_src, view.active_artist_ids
        )
    else:
        view._artist_csr = None

    if base_ds.base_pairs is not None and base_ds.base_weights is not None:
        pa = base_ds.base_pairs[:, 0].tolist()
        pb = base_ds.base_pairs[:, 1].tolist()
        pmask = np.fromiter(
            ((int(a) in allowed_locals) and (int(b) in allowed_locals) for a, b in zip(pa, pb)),
            dtype=bool,
            count=len(pa),
        )
        if bool(pmask.any()):
            view.base_pairs = base_ds.base_pairs[pmask].copy()
            view.base_weights = base_ds.base_weights[pmask].copy()
        else:
            view.base_pairs = None
            view.base_weights = None
    else:
        view.base_pairs = None
        view.base_weights = None

    if base_ds.wide_pairs is not None:
        view.wide_pairs = base_ds.wide_pairs.filter_to_allowed_locals(
            allowed_locals, n_tracks=base_ds.n_tracks
        )
    else:
        view.wide_pairs = None

    view._rebuild_sampling_tables()
    return view


def split_stage2_cf_train_val(
    dataset: AlignedStage2CFDataset,
    *,
    val_frac: float = 0.08,
    seed: int = 7,
) -> tuple[AlignedStage2CFDataset, AlignedStage2CFDataset | None, dict[str, Any]]:
    """Split `AlignedStage2CFDataset` into strictly disjoint train and held-out CF val subsets.

    Splits deterministically by `artist_id` (artist-disjoint AND track-disjoint; falls back to
    track-disjoint only on single-artist synthetic datasets) so ZERO tracks or artists ever cross
    between Stage-2 CF train and held-out CF validation. Both splits remain strictly inside
    `bench_train_manifest.json` (zero overlap with eval corpora).
    """
    vf = float(val_frac)
    if vf <= 0.0 or dataset.n_tracks < 4:
        return dataset, None, {"enabled": False, "reason": "disabled_or_too_small"}

    unique_artists = sorted({int(a) for a in dataset.local_artist_id.tolist()})
    thresh = int(round(min(0.45, max(0.01, vf)) * 10_000))
    train_locals: set[int] = set()
    val_locals: set[int] = set()
    artist_disjoint = len(unique_artists) >= 2

    if artist_disjoint:
        val_artists: set[int] = set()
        for aid in unique_artists:
            h = int(hashlib.blake2b(f"{seed}:s2_artist:{aid}".encode("utf-8"), digest_size=4).hexdigest(), 16) % 10_000
            if h < thresh:
                val_artists.add(aid)
        if not val_artists:
            n_va = max(1, int(round(len(unique_artists) * vf)))
            val_artists = set(unique_artists[-n_va:])
        if len(val_artists) >= len(unique_artists):
            val_artists.remove(unique_artists[0])
        for li in range(dataset.n_tracks):
            if int(dataset.local_artist_id[li]) in val_artists:
                val_locals.add(li)
            else:
                train_locals.add(li)
    else:
        for li in range(dataset.n_tracks):
            h = int(hashlib.blake2b(f"{seed}:s2_track:{li}".encode("utf-8"), digest_size=4).hexdigest(), 16) % 10_000
            if h < thresh:
                val_locals.add(li)
            else:
                train_locals.add(li)
        if not val_locals:
            n_vt = max(2, int(round(dataset.n_tracks * vf)))
            val_locals = set(range(max(2, dataset.n_tracks - n_vt), dataset.n_tracks))
            train_locals = set(range(dataset.n_tracks)) - val_locals

    if not train_locals.isdisjoint(val_locals):
        raise Stage2AlignmentError("Stage-2 train/val track split overlap detected!")
    if artist_disjoint:
        tr_arts = {int(dataset.local_artist_id[i]) for i in train_locals}
        va_arts = {int(dataset.local_artist_id[i]) for i in val_locals}
        if not tr_arts.isdisjoint(va_arts):
            raise Stage2AlignmentError("Stage-2 train/val artist split overlap detected!")

    train_view = _make_filtered_stage2_view(dataset, train_locals, seed=seed)
    val_view = _make_filtered_stage2_view(dataset, val_locals, seed=seed + 777)

    train_has_data = (
        bool(train_view.aligned_user_items)
        or (train_view.base_pairs is not None and len(train_view.base_pairs) > 0)
        or (train_view.wide_pairs is not None and train_view.wide_pairs.n_pairs > 0)
    )
    val_has_data = (
        bool(val_view.aligned_user_items)
        or (val_view.base_pairs is not None and len(val_view.base_pairs) > 0)
        or (val_view.wide_pairs is not None and val_view.wide_pairs.n_pairs > 0)
    )
    if not train_has_data or not val_has_data:
        return dataset, None, {
            "enabled": False,
            "reason": "insufficient_split_pairs",
            "n_train_tracks": len(train_locals),
            "n_val_tracks": len(val_locals),
        }

    info = {
        "enabled": True,
        "artist_disjoint": bool(artist_disjoint),
        "val_frac": vf,
        "n_train_tracks": len(train_locals),
        "n_val_tracks": len(val_locals),
        "n_train_artists": len(train_view.active_artist_ids),
        "n_val_artists": len(val_view.active_artist_ids),
        "n_train_users": len(train_view.aligned_user_items),
        "n_val_users": len(val_view.aligned_user_items),
        "n_train_base_pairs": int(len(train_view.base_pairs)) if train_view.base_pairs is not None else 0,
        "n_val_base_pairs": int(len(val_view.base_pairs)) if val_view.base_pairs is not None else 0,
        "zero_track_overlap_verified": True,
        "zero_artist_overlap_verified": bool(artist_disjoint),
    }
    return train_view, val_view, info


def _get_available_ram_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def estimate_stage2_frozen_cache_bytes(
    n_chunks: int,
    cfg: EncoderV2BaseConfig,
    *,
    seq_len: int = 240,
    dtype: torch.dtype = torch.float16,
) -> int:
    """Estimate exact byte footprint of `Stage2FrozenTrunkCache` before allocating."""
    elem_bytes = 2 if dtype in (torch.float16, torch.bfloat16) else 4
    sem_elems = (
        int(cfg.n_streams) * int(cfg.compact_dim)
        + int(cfg.mulan_dim)
        + int(cfg.clap2_dim)
        + int(cfg.mert_dim)
        + 4
    )
    if cfg.cf_side_adapter:
        n_tap = max(1, min(int(cfg.cf_side_adapter_layers), cfg.total_backbone_layers))
        t_side = max(1, int(seq_len) // max(1, int(cfg.cf_side_temporal_stride)))
        trunk_elems = n_tap * t_side * int(cfg.d_model)
    else:
        trunk_elems = (cfg.total_backbone_layers + 1) * int(seq_len) * int(cfg.d_model)
    return int(n_chunks) * (trunk_elems + sem_elems) * elem_bytes


def select_stage2_cache_storage(
    est_bytes: int,
    *,
    device: torch.device,
    max_vram_gb: float = 16.0,
    max_ram_gb: float = 24.0,
    prefer_storage: str = "auto",
) -> str:
    """Choose `'cuda'`, `'cpu'`, or `'mmap'` storage for Stage-2 frozen features under strict budgets."""
    pref = str(prefer_storage).strip().lower()
    if pref in ("cuda", "cpu", "mmap"):
        if pref == "cuda" and device.type != "cuda":
            return "cpu"
        return pref
    if device.type == "cuda":
        try:
            free_vram, _tot_vram = torch.cuda.mem_get_info(device)
            vram_cap = min(int(float(max_vram_gb) * (1024 ** 3)), int(0.55 * free_vram))
            if est_bytes <= vram_cap:
                return "cuda"
        except Exception:
            pass
    avail_ram = _get_available_ram_bytes()
    ram_cap = int(float(max_ram_gb) * (1024 ** 3))
    if avail_ram > 0:
        ram_cap = min(ram_cap, int(0.50 * avail_ram))
    if est_bytes <= ram_cap:
        return "cpu"
    return "mmap"


class Stage2FrozenTrunkCache:
    """Pre-extracted frozen Stage-1 trunk + acoustic summary cache for 30x-100x faster Stage-2 CF."""

    def __init__(
        self,
        *,
        chunk_keys: list[str],
        tensors: dict[str, torch.Tensor | np.memmap],
        storage: str,
        storage_dtype: torch.dtype,
        est_bytes: int,
        extract_s: float,
    ):
        self.chunk_keys = list(chunk_keys)
        self.key_to_row: dict[str, int] = {k: i for i, k in enumerate(self.chunk_keys)}
        self.tensors = tensors
        self.storage = str(storage)
        self.storage_dtype = storage_dtype
        self.est_bytes = int(est_bytes)
        self.extract_s = float(extract_s)

    def __len__(self) -> int:
        return len(self.chunk_keys)

    def fetch_rows(
        self,
        row_indices: np.ndarray | torch.Tensor | list[int],
        device: torch.device,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        if isinstance(row_indices, torch.Tensor):
            idx_t = row_indices.long()
            idx_np = row_indices.detach().cpu().numpy().astype(np.int64, copy=False)
        else:
            idx_np = np.asarray(row_indices, dtype=np.int64)
            idx_t = torch.from_numpy(idx_np)

        out: dict[str, torch.Tensor] = {}
        for k, buf in self.tensors.items():
            if isinstance(buf, torch.Tensor):
                sel = buf.index_select(0, idx_t.to(device=buf.device))
                if sel.device != device:
                    sel = sel.to(device=device, non_blocking=True)
            else:
                arr = np.array(buf[idx_np], copy=True)
                sel = torch.from_numpy(arr).to(device=device, non_blocking=True)
            if out_dtype is not None and sel.dtype != out_dtype:
                sel = sel.to(dtype=out_dtype)
            out[k] = sel
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "n_chunks": len(self.chunk_keys),
            "storage": self.storage,
            "dtype": str(self.storage_dtype).replace("torch.", ""),
            "bytes": self.est_bytes,
            "gb": round(self.est_bytes / (1024.0 ** 3), 3),
            "extract_s": round(self.extract_s, 2),
            "tensor_shapes": {k: list(v.shape) for k, v in self.tensors.items()},
        }


def _read_stage2_chunk_frontend_batch(
    chunk_keys: list[str],
    s2_opus: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache,
    model: EncoderV2Base,
    *,
    device: torch.device,
    n_samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read `(feats, aux_stats)` for a list of Stage-2 chunk keys from any supported audio/mmap cache."""
    if isinstance(s2_opus, DiskFrontendMmapCache):
        pairs = [s2_opus.read_pair_fp16(c) for c in chunk_keys]
        return (
            torch.stack([p[0] for p in pairs], dim=0).to(device=device, dtype=torch.float32, non_blocking=True),
            torch.stack([p[1] for p in pairs], dim=0).to(device=device, dtype=torch.float32, non_blocking=True),
        )
    if isinstance(s2_opus, ShmOpusCache) and s2_opus.frontend_mmap is not None:
        pairs = [s2_opus.frontend_mmap.read_pair_fp16(c) for c in chunk_keys]
        return (
            torch.stack([p[0] for p in pairs], dim=0).to(device=device, dtype=torch.float32, non_blocking=True),
            torch.stack([p[1] for p in pairs], dim=0).to(device=device, dtype=torch.float32, non_blocking=True),
        )
    if isinstance(s2_opus, ShmOpusCache):
        wav = s2_opus.decode_batch(chunk_keys, n_samples=n_samples, random_crop=False, device=device)
        with torch.no_grad():
            return model.frontend(wav)
    if isinstance(s2_opus, DiskPcmMmapCache):
        wav = (
            torch.from_numpy(np.stack([s2_opus.read_int16(c) for c in chunk_keys], axis=0))
            .to(device=device, dtype=torch.float32)
            * (1.0 / 32768.0)
        )
        with torch.no_grad():
            return model.frontend(wav)
    dec = _LibOpusCenterDecoder(target_sr=24_000, max_samples=n_samples)
    try:
        wav = (
            torch.from_numpy(
                np.stack(
                    [
                        decode_center_window_fast(
                            s2_opus.read_raw_bytes(c), target_samples=n_samples, as_int16=True, opus_dec=dec
                        )
                        for c in chunk_keys
                    ],
                    axis=0,
                )
            )
            .to(device=device, dtype=torch.float32)
            * (1.0 / 32768.0)
        )
    finally:
        dec.close()
    with torch.no_grad():
        return model.frontend(wav)


@torch.no_grad()
def extract_stage2_frozen_trunk_cache(
    model: EncoderV2Base,
    s2_ds: AlignedStage2CFDataset,
    s2_opus: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache,
    *,
    device: torch.device,
    batch_size: int = 256,
    n_samples: int = 360_000,
    storage_dtype: torch.dtype | None = None,
    max_vram_gb: float = 16.0,
    max_ram_gb: float = 24.0,
    cache_dir: str | Path | None = None,
    prefer_storage: str = "auto",
) -> Stage2FrozenTrunkCache:
    """Run the frozen Stage-1 trunk ONCE over all Stage-2 chunks in deterministic eval mode.

    Allocates tensors according to strict VRAM/RAM budgets (`'cuda'` -> `'cpu'` -> `'mmap'`),
    verifies zero non-finite values, and guarantees exact parity with live trunk forwards.
    """
    t0 = time.perf_counter()
    raw = getattr(model, "_orig_mod", model)
    chunk_keys = sorted({c for chunks in s2_ds.local_chunks for c in chunks if s2_opus.has(c)})
    if not chunk_keys:
        raise Stage2AlignmentError("extract_stage2_frozen_trunk_cache found zero matching Stage-2 chunks!")

    if storage_dtype is None:
        sdtype = torch.bfloat16 if device.type in ("cuda", "tpu", "xla") else torch.float32
    else:
        sdtype = storage_dtype

    seq_len = (int(n_samples) // int(raw.cfg.hop_length)) // 6
    est_bytes = estimate_stage2_frozen_cache_bytes(len(chunk_keys), raw.cfg, seq_len=seq_len, dtype=sdtype)
    storage = select_stage2_cache_storage(
        est_bytes,
        device=device,
        max_vram_gb=max_vram_gb,
        max_ram_gb=max_ram_gb,
        prefer_storage=prefer_storage,
    )
    if storage == "mmap" and sdtype == torch.bfloat16:
        # NumPy memmap does not natively support bfloat16; use IEEE float16 on disk
        sdtype = torch.float16
    np_dtype = np.float16 if sdtype == torch.float16 else np.float32

    bs = max(1, int(batch_size))
    n_total = len(chunk_keys)
    buffers: dict[str, torch.Tensor | np.memmap] = {}
    mmap_dir: Path | None = None
    if storage == "mmap":
        mmap_dir = Path(cache_dir) if cache_dir is not None else Path(tempfile.mkdtemp(prefix="s2_frozen_"))
        mmap_dir.mkdir(parents=True, exist_ok=True)

    was_train = raw.training
    prev_drop = raw.drop_ratio
    raw.eval()
    raw.set_drop_ratio(0.0)
    use_amp = device.type in ("cuda", "tpu", "xla")
    amp_dev = amp_device_type(device)
    try:
        for b0 in range(0, n_total, bs):
            b1 = min(n_total, b0 + bs)
            b_keys = chunk_keys[b0:b1]
            f_b, a_b = _read_stage2_chunk_frontend_batch(b_keys, s2_opus, raw, device=device, n_samples=n_samples)
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_amp):
                frozen_b = raw.extract_frozen_cf_inputs(f_b, a_b)

            for k, val in frozen_b.items():
                if not torch.isfinite(val).all().item():
                    raise RuntimeError(f"Non-finite frozen trunk output in {k!r} at Stage-2 cache batch [{b0}:{b1}]")
                v_cast = val.to(dtype=sdtype)
                if not torch.isfinite(v_cast).all().item():
                    raise RuntimeError(
                        f"Non-finite overflow after casting {k!r} to {sdtype} at Stage-2 cache batch [{b0}:{b1}]"
                    )
                if k not in buffers:
                    full_shape = (n_total,) + tuple(int(s) for s in v_cast.shape[1:])
                    if storage == "cuda":
                        buffers[k] = torch.empty(full_shape, dtype=sdtype, device=device)
                    elif storage == "cpu":
                        buffers[k] = torch.empty(full_shape, dtype=sdtype, device="cpu")
                    else:
                        assert mmap_dir is not None
                        buffers[k] = np.memmap(mmap_dir / f"{k}.dat", dtype=np_dtype, mode="w+", shape=full_shape)
                if storage == "cuda":
                    assert isinstance(buffers[k], torch.Tensor)
                    buffers[k][b0:b1].copy_(v_cast)
                elif storage == "cpu":
                    assert isinstance(buffers[k], torch.Tensor)
                    buffers[k][b0:b1].copy_(v_cast.cpu())
                else:
                    buffers[k][b0:b1] = v_cast.cpu().numpy().astype(np_dtype, copy=False)
        if storage == "mmap":
            for buf in buffers.values():
                if isinstance(buf, np.memmap):
                    buf.flush()
    finally:
        raw.set_drop_ratio(prev_drop)
        if was_train:
            raw.train()
        if isinstance(s2_opus, ShmOpusCache):
            s2_opus.close()

    extract_s = time.perf_counter() - t0
    log.info(
        "STAGE2 FROZEN CACHE READY: chunks=%d storage=%s dtype=%s size=%.3f GB extract=%.2fs",
        n_total,
        storage,
        str(sdtype).replace("torch.", ""),
        est_bytes / (1024.0 ** 3),
        extract_s,
    )
    return Stage2FrozenTrunkCache(
        chunk_keys=chunk_keys,
        tensors=buffers,
        storage=storage,
        storage_dtype=sdtype,
        est_bytes=est_bytes,
        extract_s=extract_s,
    )


class CachedStage2PairDataset:
    """Fast Stage-2 pair sampler backed by `Stage2FrozenTrunkCache` (ZERO audio decode / trunk forward)."""

    def __init__(
        self,
        cf_dataset: AlignedStage2CFDataset,
        cache: Stage2FrozenTrunkCache,
        *,
        seed: int = 7,
    ):
        self.cf_dataset = cf_dataset
        self.cache = cache
        self._rng = np.random.default_rng(int(seed))

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        *,
        rng: np.random.Generator | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        g = rng if rng is not None else self._rng
        pairs = self.cf_dataset.sample_aligned_pairs(int(batch_size), rng=g)
        rows_a = np.asarray([self.cache.key_to_row[c] for c in pairs["chunks_a"]], dtype=np.int64)
        rows_b = np.asarray([self.cache.key_to_row[c] for c in pairs["chunks_b"]], dtype=np.int64)
        frozen_a = self.cache.fetch_rows(rows_a, device, out_dtype=out_dtype)
        frozen_b = self.cache.fetch_rows(rows_b, device, out_dtype=out_dtype)
        out: dict[str, Any] = {
            "frozen_a": frozen_a,
            "frozen_b": frozen_b,
            "pair_weights": torch.from_numpy(pairs["pair_weights"]).to(device=device, non_blocking=True),
            "artist_a": torch.from_numpy(pairs["artist_a"]).to(device=device, non_blocking=True),
            "artist_b": torch.from_numpy(pairs["artist_b"]).to(device=device, non_blocking=True),
            "local_a": torch.from_numpy(pairs["local_a"]).to(device=device, non_blocking=True),
            "local_b": torch.from_numpy(pairs["local_b"]).to(device=device, non_blocking=True),
        }
        if "neg_weight_matrix" in pairs:
            out["neg_weight_matrix"] = torch.from_numpy(pairs["neg_weight_matrix"]).to(device=device, non_blocking=True)
        if "extra_ignore_mask" in pairs:
            out["extra_ignore_mask"] = torch.from_numpy(pairs["extra_ignore_mask"]).to(device=device, non_blocking=True)
        if "svd_target_a" in pairs and "svd_target_b" in pairs:
            out["svd_target_a"] = torch.from_numpy(pairs["svd_target_a"]).to(device=device, non_blocking=True)
            out["svd_target_b"] = torch.from_numpy(pairs["svd_target_b"]).to(device=device, non_blocking=True)
        return out


@torch.no_grad()
def evaluate_stage2_cf_val(
    model: EncoderV2Base,
    criterion: EncoderV2Stage2Loss,
    val_batches: list[dict[str, Any]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    ema: CFOnlyModelEMA | None = None,
    use_ema: bool = False,
) -> dict[str, float]:
    """Evaluate held-out Stage-2 CF validation loss + retrieval (`val_r@10`, `val_mrr`) cleanly.

    When `ema` is provided and `use_ema=True`, temporarily swaps EMA shadow weights onto the
    model during evaluation and restores live training weights in `finally`.
    """
    if not val_batches:
        return {}
    raw = getattr(model, "_orig_mod", model)
    was_train = raw.training
    raw.eval()
    saved_live: dict[str, torch.Tensor] | None = None
    if use_ema and ema is not None and getattr(ema, "shadow", None):
        params = dict(raw.named_parameters())
        saved_live = {k: params[k].detach().clone() for k in ema.shadow if k in params}
        ema.copy_to(raw)
    use_amp = amp_dtype is not None and device.type in ("cuda", "tpu", "xla")
    amp_dev = amp_device_type(device)

    loss_accum: dict[str, list[float]] = {}
    embs_a: list[torch.Tensor] = []
    embs_b: list[torch.Tensor] = []
    idx_a_all: list[torch.Tensor] = []
    idx_b_all: list[torch.Tensor] = []

    try:
        for vb in val_batches:
            need_svd = vb.get("svd_target_a") is not None and vb.get("svd_target_b") is not None
            with torch.amp.autocast(device_type=amp_dev, dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
                if "frozen_a" in vb and "frozen_b" in vb:
                    out_a = raw.forward_cf_from_frozen_features(vb["frozen_a"], return_svd=need_svd)
                    out_b = raw.forward_cf_from_frozen_features(vb["frozen_b"], return_svd=need_svd)
                else:
                    out_a = raw.forward_features(vb["feats_a"], vb["aux_a"], return_teacher=need_svd, include_cf=True)
                    out_b = raw.forward_features(vb["feats_b"], vb["aux_b"], return_teacher=need_svd, include_cf=True)
                _lv, mv = criterion(
                    out_a,
                    out_b,
                    pair_weights=vb.get("pair_weights"),
                    artist_a=vb.get("artist_a"),
                    artist_b=vb.get("artist_b"),
                    idx_a=vb.get("local_a"),
                    idx_b=vb.get("local_b"),
                    neg_weight_matrix=vb.get("neg_weight_matrix"),
                    extra_ignore_mask=vb.get("extra_ignore_mask"),
                    svd_target_a=vb.get("svd_target_a"),
                    svd_target_b=vb.get("svd_target_b"),
                    return_metrics=True,
                )
            for mk, mval in mv.items():
                loss_accum.setdefault(mk, []).append(float(mval))
            embs_a.append(out_a["cf_emb"].detach().float().cpu())
            embs_b.append(out_b["cf_emb"].detach().float().cpu())
            idx_a_all.append(vb["local_a"].detach().long().cpu())
            idx_b_all.append(vb["local_b"].detach().long().cpu())
    finally:
        if saved_live is not None:
            params = dict(raw.named_parameters())
            for k, orig in saved_live.items():
                if k in params:
                    params[k].copy_(orig)
        if was_train:
            raw.train()

    res: dict[str, float] = {}
    for mk, vals in sorted(loss_accum.items()):
        if mk.startswith("loss_"):
            res[f"val_{mk}"] = round(float(np.mean(vals)), 6)

    za = torch.cat(embs_a, dim=0)
    zb = torch.cat(embs_b, dim=0)
    ia = torch.cat(idx_a_all, dim=0)
    ib = torch.cat(idx_b_all, dim=0)
    if not (bool(torch.isfinite(za).all().item()) and bool(torch.isfinite(zb).all().item())):
        raise RuntimeError("Non-finite embeddings detected in evaluate_stage2_cf_val")
    N = int(za.shape[0])
    if N >= 2:
        eye = torch.eye(N, dtype=torch.bool)
        dup_mask = (~eye) & ((ib.unsqueeze(0) == ib.unsqueeze(1)) | (ia.unsqueeze(1) == ib.unsqueeze(0)))
        valid_cand = (~dup_mask) & (~eye)
        for suffix, dim_cap in (("", int(za.shape[-1])), ("_d64", min(64, int(za.shape[-1])))):
            qa = F.normalize(za[:, :dim_cap], dim=-1)
            qb = F.normalize(zb[:, :dim_cap], dim=-1)
            sim = qa @ qb.T
            if not bool(torch.isfinite(sim).all().item()):
                raise RuntimeError(f"Non-finite similarity matrix in evaluate_stage2_cf_val{suffix}")
            pos_sim = sim.diagonal().unsqueeze(1)
            # Midpoint tie-breaking (1-indexed): 1 + strictly higher + 0.5 * non-self ties.
            # Collapsed constant embeddings get expected random-chance rank (N+1)/2 (NOT 1.0!).
            greater = ((sim > pos_sim) & valid_cand).sum(dim=1).float()
            equal_other = ((sim == pos_sim) & valid_cand).sum(dim=1).float()
            ranks = 1.0 + greater + 0.5 * equal_other
            res[f"val_r@10{suffix}"] = round(float((ranks <= 10.0).float().mean().item()), 6)
            res[f"val_mrr{suffix}"] = round(float((1.0 / ranks).mean().item()), 6)
    res["n_val_pairs"] = float(N)
    return res


# ---------------------------------------------------------------------------
# 3b. Persistent Multi-Process DataLoaders, Per-Worker RNG & Async CUDA Prefetcher
# ---------------------------------------------------------------------------


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Create a deterministic `worker_init_fn` giving each worker an isolated `np.random.Generator`."""
    seed_i = int(base_seed)

    def _init_worker(worker_id: int) -> None:
        w_seed = (seed_i + int(worker_id) * 100_003 + 17) & 0x7FFFFFFF
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)
        info = torch.utils.data.get_worker_info()
        if info is not None and hasattr(info.dataset, "set_worker_rng"):
            info.dataset.set_worker_rng(np.random.default_rng(w_seed))

    return _init_worker


class Stage1Wave3Dataset(Dataset):
    """Multi-process Stage-1 dataset over `DiskFrontendMmapCache`, `DiskPcmMmapCache`, or `TarAudioOffsetIndex`.

    Invariants:
      - **Strict `random_crop=False`** (`p7-07` alignment: audio is ALWAYS the exact `[7.5s, 22.5s]`
        center window matching `w3_teacher_worker.py` so `omar_mix_k (K=6)` and `stem_active (K=6, 4)`
        stay 100% temporally aligned!).
      - When backed by `DiskFrontendMmapCache`, reads precomputed `fp16` `(240, T_frames)` + `(T_frames, 4)`
        via lock-free `os.pread` (`~702 KB/track`, `< 25 ms/step` sustained at `B=256`).
      - When backed by `DiskPcmMmapCache` or `TarAudioOffsetIndex`, returns `int16` stereo waveform
        `(2, n_samples)` to halve `/dev/shm` IPC and PCIe H2D bandwidth.
      - Opens per-worker file descriptors and `_LibOpusCenterDecoder` lazily inside each worker process.
    """

    def __init__(
        self,
        audio_store: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache,
        shard_index: Wave3TeacherShardIndex,
        indices: list[int],
        *,
        n_samples: int = 360_000,
        target_sr: int = 24_000,
        random_crop: bool = False,
        seed: int = 7,
        ram_slab_pool: RollingRamSlabPool | None = None,
        defer_u8_dequant: bool = False,
        emit_pair_metadata: bool = False,
    ):
        if random_crop:
            raise ValueError(
                "Stage1Wave3Dataset forbids random_crop=True: Stage-1 audio MUST match w3_teacher_worker's "
                "exact [7.5s, 22.5s] center crop (`p7-07` alignment invariant)!"
            )
        self.random_crop = False
        self.n_samples = int(n_samples)
        self.target_sr = int(target_sr)
        self.shard_index = shard_index
        self.indices = [int(i) for i in indices]
        self.stems = [shard_index.stems[i] for i in self.indices]
        self.track_keys = [
            parse_track_key_and_chunk_idx(shard_index.track_ids[i], shard_index.stems[i])[0]
            for i in self.indices
        ]
        self._emit_pair_metadata: bool = bool(emit_pair_metadata)
        _tk_to_gid: dict[str, int] = {}
        self._track_group_ids: list[int] = []
        for tk in self.track_keys:
            if tk not in _tk_to_gid:
                _tk_to_gid[tk] = len(_tk_to_gid)
            self._track_group_ids.append(_tk_to_gid[tk])
        self._ram_slab_pool: RollingRamSlabPool | None = ram_slab_pool
        self._defer_u8_dequant: bool = bool(defer_u8_dequant)
        self._ram_slab_fallback_reads: int = 0

        # Extract lightweight picklable references (NEVER hold open fds or decoders in parent!)
        self._fe_feats_path: str | None = None
        self._fe_u8_path: str | None = None
        self._fe_scales_path: str | None = None
        self._fe_scales_dtype: str = "float32"
        self._fe_use_u8: bool = False
        self._fe_aux_path: str | None = None
        self._fe_slot_map: dict[str, int] | None = None
        self._fe_n_channels: int = 240
        self._fe_n_frames: int = self.n_samples // 250
        self._fe_aux_dim: int = 4
        self._fe_row_bytes: int = 0
        self._fe_u8_row_bytes: int = 0
        self._fe_scales_row_bytes: int = 0
        self._aux_row_bytes: int = 0

        self._mmap_path: str | None = None
        self._mmap_n: int = 0
        self._mmap_slot_map: dict[str, int] | None = None
        self._tar_index: TarAudioOffsetIndex | None = None

        if isinstance(audio_store, DiskFrontendMmapCache):
            self._attach_frontend_cache(audio_store)
        elif isinstance(audio_store, DiskPcmMmapCache):
            self._mmap_path = str(audio_store.mmap_path)
            self._mmap_n = len(audio_store.keys)
            self._mmap_slot_map = audio_store.key_to_slot
        elif isinstance(audio_store, ShmOpusCache):
            if audio_store.frontend_mmap is not None and audio_store.frontend_mmap.n_samples == self.n_samples:
                self._attach_frontend_cache(audio_store.frontend_mmap)
            if audio_store.pcm_mmap is not None and audio_store.pcm_mmap.n_samples == self.n_samples:
                self._mmap_path = str(audio_store.pcm_mmap.mmap_path)
                self._mmap_n = len(audio_store.pcm_mmap.keys)
                self._mmap_slot_map = audio_store.pcm_mmap.key_to_slot
            self._tar_index = audio_store.tar_index
        elif isinstance(audio_store, TarAudioOffsetIndex):
            self._tar_index = audio_store
        else:
            raise TypeError(f"Unsupported audio_store type: {type(audio_store)}")

        self._worker_rng = np.random.default_rng(int(seed))
        self._worker_fd_cache: dict[int, int] | None = None
        self._worker_opus_dec: _LibOpusCenterDecoder | None = None
        self._worker_mm_fd: int | None = None
        self._worker_fe_fd: int | None = None
        self._worker_fe_u8_fd: int | None = None
        self._worker_fe_sc_fd: int | None = None
        self._worker_aux_fd: int | None = None
        self._row_bytes: int = 2 * self.n_samples * 2

    def _attach_frontend_cache(self, fe_cache: DiskFrontendMmapCache) -> None:
        self._fe_feats_path = str(fe_cache.feats_path)
        self._fe_u8_path = str(fe_cache.feats_u8_path)
        self._fe_scales_path = str(fe_cache.scales_path)
        self._fe_scales_dtype = str(getattr(fe_cache, "scales_dtype", "float32"))
        self._fe_use_u8 = bool(fe_cache.use_u8)
        self._fe_aux_path = str(fe_cache.aux_path)
        self._fe_slot_map = fe_cache.key_to_slot
        self._fe_n_channels = int(fe_cache.n_channels)
        self._fe_n_frames = int(fe_cache.n_frames)
        self._fe_aux_dim = int(fe_cache.aux_dim)
        self._fe_row_bytes = int(fe_cache.feats_row_bytes)
        self._fe_u8_row_bytes = int(fe_cache.feats_u8_row_bytes)
        self._fe_scales_row_bytes = int(fe_cache.scales_row_bytes)
        self._aux_row_bytes = int(fe_cache.aux_row_bytes)

    @property
    def is_frontend_cached(self) -> bool:
        fe_p = self._fe_u8_path if self._fe_use_u8 else self._fe_feats_path
        return fe_p is not None and self._fe_slot_map is not None

    def set_worker_rng(self, rng: np.random.Generator) -> None:
        self._worker_rng = rng

    def close_worker_handles(self) -> None:
        """Close any lazily opened file descriptors / libopus decoders (prevents main-process fd leaks)."""
        for attr in ("_worker_mm_fd", "_worker_fe_fd", "_worker_fe_u8_fd", "_worker_fe_sc_fd", "_worker_aux_fd"):
            fd = getattr(self, attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)
        if self._worker_fd_cache:
            for fd in self._worker_fd_cache.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._worker_fd_cache.clear()
        if self._worker_opus_dec is not None:
            self._worker_opus_dec.close()
            self._worker_opus_dec = None

    def _read_frontend_u8(self, stem: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._fe_u8_path is not None and self._fe_scales_path is not None and self._fe_aux_path is not None and self._fe_slot_map is not None
        if self._worker_fe_u8_fd is None:
            self._worker_fe_u8_fd = os.open(self._fe_u8_path, os.O_RDONLY)
        if self._worker_fe_sc_fd is None:
            self._worker_fe_sc_fd = os.open(self._fe_scales_path, os.O_RDONLY)
        if self._worker_aux_fd is None:
            self._worker_aux_fd = os.open(self._fe_aux_path, os.O_RDONLY)
        slot = self._fe_slot_map[stem]
        qb = os.pread(self._worker_fe_u8_fd, self._fe_u8_row_bytes, slot * self._fe_u8_row_bytes)
        sb = os.pread(self._worker_fe_sc_fd, self._fe_scales_row_bytes, slot * self._fe_scales_row_bytes)
        ab = os.pread(self._worker_aux_fd, self._aux_row_bytes, slot * self._aux_row_bytes)
        q_t = torch.frombuffer(bytearray(qb), dtype=torch.uint8).view(self._fe_n_channels, self._fe_n_frames)
        sc_td = torch.float32 if self._fe_scales_dtype == "float32" else torch.float16
        ls_t = torch.frombuffer(bytearray(sb), dtype=sc_td).view(self._fe_n_channels, 2)
        a_t = torch.frombuffer(bytearray(ab), dtype=torch.float16).view(self._fe_n_frames, self._fe_aux_dim)
        return q_t, ls_t, a_t

    def _read_frontend_fp16(self, stem: str) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._fe_feats_path is not None and self._fe_aux_path is not None and self._fe_slot_map is not None
        if self._worker_fe_fd is None:
            self._worker_fe_fd = os.open(self._fe_feats_path, os.O_RDONLY)
        if self._worker_aux_fd is None:
            self._worker_aux_fd = os.open(self._fe_aux_path, os.O_RDONLY)
        slot = self._fe_slot_map[stem]
        fb = os.pread(self._worker_fe_fd, self._fe_row_bytes, slot * self._fe_row_bytes)
        ab = os.pread(self._worker_aux_fd, self._aux_row_bytes, slot * self._aux_row_bytes)
        f_t = torch.frombuffer(bytearray(fb), dtype=torch.float16).view(self._fe_n_channels, self._fe_n_frames)
        a_t = torch.frombuffer(bytearray(ab), dtype=torch.float16).view(self._fe_n_frames, self._fe_aux_dim)
        return f_t, a_t

    def _read_wav_int16(self, stem: str) -> torch.Tensor:
        if self._mmap_path is not None and self._mmap_slot_map is not None and stem in self._mmap_slot_map:
            if self._worker_mm_fd is None:
                self._worker_mm_fd = os.open(self._mmap_path, os.O_RDONLY)
            slot = self._mmap_slot_map[stem]
            raw_pcm = os.pread(self._worker_mm_fd, self._row_bytes, slot * self._row_bytes)
            return torch.frombuffer(bytearray(raw_pcm), dtype=torch.int16).view(2, self.n_samples)

        assert self._tar_index is not None
        if self._worker_fd_cache is None:
            self._worker_fd_cache = {}
        if self._worker_opus_dec is None:
            self._worker_opus_dec = _LibOpusCenterDecoder(target_sr=self.target_sr, max_samples=self.n_samples)
        raw = self._tar_index.read_raw_bytes(stem, fd_cache=self._worker_fd_cache)
        return torch.from_numpy(
            decode_center_window_fast(
                raw,
                target_sr=self.target_sr,
                target_samples=self.n_samples,
                as_int16=True,
                opus_dec=self._worker_opus_dec,
            )
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> tuple[Any, dict[str, torch.Tensor]]:
        pos_i = int(pos)
        shard_i = self.indices[pos_i]
        stem = self.stems[pos_i]
        targets = self.shard_index.fetch_item_tensors(shard_i)
        if self._emit_pair_metadata:
            targets["_pair_track_group_id"] = torch.tensor(self._track_group_ids[pos_i], dtype=torch.int64)
            targets["_pair_chunk_pos_id"] = torch.tensor(pos_i, dtype=torch.int64)
        if self._ram_slab_pool is not None:
            if self._defer_u8_dequant and self._ram_slab_pool.use_u8:
                res_u8 = self._ram_slab_pool.read_resident_u8(pos_i)
                if res_u8 is not None:
                    return {"feats_u8": res_u8[0], "feats_lo_sc": res_u8[1], "aux_stats": res_u8[2]}, targets
            else:
                res = self._ram_slab_pool.read_resident(pos_i)
                if res is not None:
                    return {"feats": res[0], "aux_stats": res[1]}, targets
            self._ram_slab_fallback_reads += 1
        if self.is_frontend_cached and self._fe_slot_map is not None and stem in self._fe_slot_map:
            if self._fe_use_u8:
                q_t, ls_t, a_t = self._read_frontend_u8(stem)
                if self._defer_u8_dequant:
                    return {"feats_u8": q_t, "feats_lo_sc": ls_t, "aux_stats": a_t.to(torch.bfloat16)}, targets
                f_bf16 = (q_t.float() * ls_t[:, 1:2].float() + ls_t[:, 0:1].float()).to(torch.bfloat16)
                a_bf16 = a_t.to(torch.bfloat16)
                return {"feats": f_bf16, "aux_stats": a_bf16}, targets
            f_t, a_t = self._read_frontend_fp16(stem)
            return {"feats": f_t, "aux_stats": a_t}, targets
        wav_i16 = self._read_wav_int16(stem)
        return wav_i16, targets


class Stage2AlignedAudioDataset(Dataset):
    """Multi-process Stage-2 CF dataset with per-worker seeded `np.random.Generator` and indexed audio/frontend."""

    def __init__(
        self,
        cf_dataset: AlignedStage2CFDataset,
        audio_store: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache,
        *,
        virtual_length: int = 65_536,
        n_samples: int = 360_000,
        target_sr: int = 24_000,
        seed: int = 7,
        hard_neg_table: HardNegativeTable | None = None,
        hard_neg_k: int = 0,
    ):
        self.cf_dataset = cf_dataset
        self.virtual_length = max(1, int(virtual_length))
        self.n_samples = int(n_samples)
        self.target_sr = int(target_sr)
        self.hard_neg_table = hard_neg_table
        self.hard_neg_k = max(0, int(hard_neg_k))

        self._fe_feats_path: str | None = None
        self._fe_u8_path: str | None = None
        self._fe_scales_path: str | None = None
        self._fe_scales_dtype: str = "float32"
        self._fe_use_u8: bool = False
        self._fe_aux_path: str | None = None
        self._fe_slot_map: dict[str, int] | None = None
        self._fe_n_channels: int = 240
        self._fe_n_frames: int = self.n_samples // 250
        self._fe_aux_dim: int = 4
        self._fe_row_bytes: int = 0
        self._fe_u8_row_bytes: int = 0
        self._fe_scales_row_bytes: int = 0
        self._aux_row_bytes: int = 0

        self._mmap_path: str | None = None
        self._mmap_n: int = 0
        self._mmap_slot_map: dict[str, int] | None = None
        self._tar_index: TarAudioOffsetIndex | None = None

        if isinstance(audio_store, DiskFrontendMmapCache):
            self._attach_frontend_cache(audio_store)
        elif isinstance(audio_store, DiskPcmMmapCache):
            self._mmap_path = str(audio_store.mmap_path)
            self._mmap_n = len(audio_store.keys)
            self._mmap_slot_map = audio_store.key_to_slot
        elif isinstance(audio_store, ShmOpusCache):
            if audio_store.frontend_mmap is not None and audio_store.frontend_mmap.n_samples == self.n_samples:
                self._attach_frontend_cache(audio_store.frontend_mmap)
            if audio_store.pcm_mmap is not None and audio_store.pcm_mmap.n_samples == self.n_samples:
                self._mmap_path = str(audio_store.pcm_mmap.mmap_path)
                self._mmap_n = len(audio_store.pcm_mmap.keys)
                self._mmap_slot_map = audio_store.pcm_mmap.key_to_slot
            self._tar_index = audio_store.tar_index
        elif isinstance(audio_store, TarAudioOffsetIndex):
            self._tar_index = audio_store
        else:
            raise TypeError(f"Unsupported audio_store type: {type(audio_store)}")

        self._worker_rng = np.random.default_rng(int(seed))
        self._worker_fd_cache: dict[int, int] | None = None
        self._worker_opus_dec: _LibOpusCenterDecoder | None = None
        self._worker_mm_fd: int | None = None
        self._worker_fe_fd: int | None = None
        self._worker_fe_u8_fd: int | None = None
        self._worker_fe_sc_fd: int | None = None
        self._worker_aux_fd: int | None = None
        self._row_bytes: int = 2 * self.n_samples * 2

    def _attach_frontend_cache(self, fe_cache: DiskFrontendMmapCache) -> None:
        self._fe_feats_path = str(fe_cache.feats_path)
        self._fe_u8_path = str(fe_cache.feats_u8_path)
        self._fe_scales_path = str(fe_cache.scales_path)
        self._fe_scales_dtype = str(getattr(fe_cache, "scales_dtype", "float32"))
        self._fe_use_u8 = bool(fe_cache.use_u8)
        self._fe_aux_path = str(fe_cache.aux_path)
        self._fe_slot_map = fe_cache.key_to_slot
        self._fe_n_channels = int(fe_cache.n_channels)
        self._fe_n_frames = int(fe_cache.n_frames)
        self._fe_aux_dim = int(fe_cache.aux_dim)
        self._fe_row_bytes = int(fe_cache.feats_row_bytes)
        self._fe_u8_row_bytes = int(fe_cache.feats_u8_row_bytes)
        self._fe_scales_row_bytes = int(fe_cache.scales_row_bytes)
        self._aux_row_bytes = int(fe_cache.aux_row_bytes)

    @property
    def is_frontend_cached(self) -> bool:
        fe_p = self._fe_u8_path if self._fe_use_u8 else self._fe_feats_path
        return fe_p is not None and self._fe_slot_map is not None

    def set_worker_rng(self, rng: np.random.Generator) -> None:
        self._worker_rng = rng

    def close_worker_handles(self) -> None:
        for attr in ("_worker_mm_fd", "_worker_fe_fd", "_worker_fe_u8_fd", "_worker_fe_sc_fd", "_worker_aux_fd"):
            fd = getattr(self, attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)
        if self._worker_fd_cache:
            for fd in self._worker_fd_cache.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._worker_fd_cache.clear()
        if self._worker_opus_dec is not None:
            self._worker_opus_dec.close()
            self._worker_opus_dec = None

    def _read_frontend_fp16(self, chunk_key: str) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._fe_aux_path is not None and self._fe_slot_map is not None
        slot = self._fe_slot_map[chunk_key]
        if self._fe_use_u8:
            assert self._fe_u8_path is not None and self._fe_scales_path is not None
            if self._worker_fe_u8_fd is None:
                self._worker_fe_u8_fd = os.open(self._fe_u8_path, os.O_RDONLY)
            if self._worker_fe_sc_fd is None:
                self._worker_fe_sc_fd = os.open(self._fe_scales_path, os.O_RDONLY)
            if self._worker_aux_fd is None:
                self._worker_aux_fd = os.open(self._fe_aux_path, os.O_RDONLY)
            qb = os.pread(self._worker_fe_u8_fd, self._fe_u8_row_bytes, slot * self._fe_u8_row_bytes)
            sb = os.pread(self._worker_fe_sc_fd, self._fe_scales_row_bytes, slot * self._fe_scales_row_bytes)
            ab = os.pread(self._worker_aux_fd, self._aux_row_bytes, slot * self._aux_row_bytes)
            q_t = torch.frombuffer(bytearray(qb), dtype=torch.uint8).view(self._fe_n_channels, self._fe_n_frames)
            sc_td = torch.float32 if self._fe_scales_dtype == "float32" else torch.float16
            ls_t = torch.frombuffer(bytearray(sb), dtype=sc_td).view(self._fe_n_channels, 2)
            f_t = (q_t.float() * ls_t[:, 1:2].float() + ls_t[:, 0:1].float()).to(torch.float16)
            a_t = torch.frombuffer(bytearray(ab), dtype=torch.float16).view(self._fe_n_frames, self._fe_aux_dim)
            return f_t, a_t
        assert self._fe_feats_path is not None
        if self._worker_fe_fd is None:
            self._worker_fe_fd = os.open(self._fe_feats_path, os.O_RDONLY)
        if self._worker_aux_fd is None:
            self._worker_aux_fd = os.open(self._fe_aux_path, os.O_RDONLY)
        fb = os.pread(self._worker_fe_fd, self._fe_row_bytes, slot * self._fe_row_bytes)
        ab = os.pread(self._worker_aux_fd, self._aux_row_bytes, slot * self._aux_row_bytes)
        f_t = torch.frombuffer(bytearray(fb), dtype=torch.float16).view(self._fe_n_channels, self._fe_n_frames)
        a_t = torch.frombuffer(bytearray(ab), dtype=torch.float16).view(self._fe_n_frames, self._fe_aux_dim)
        return f_t, a_t

    def _read_wav_int16(self, chunk_key: str) -> torch.Tensor:
        if self._mmap_path is not None and self._mmap_slot_map is not None and chunk_key in self._mmap_slot_map:
            if self._worker_mm_fd is None:
                self._worker_mm_fd = os.open(self._mmap_path, os.O_RDONLY)
            slot = self._mmap_slot_map[chunk_key]
            raw_pcm = os.pread(self._worker_mm_fd, self._row_bytes, slot * self._row_bytes)
            return torch.frombuffer(bytearray(raw_pcm), dtype=torch.int16).view(2, self.n_samples)

        assert self._tar_index is not None
        if self._worker_fd_cache is None:
            self._worker_fd_cache = {}
        if self._worker_opus_dec is None:
            self._worker_opus_dec = _LibOpusCenterDecoder(target_sr=self.target_sr, max_samples=self.n_samples)
        raw = self._tar_index.read_raw_bytes(chunk_key, fd_cache=self._worker_fd_cache)
        return torch.from_numpy(
            decode_center_window_fast(
                raw,
                target_sr=self.target_sr,
                target_samples=self.n_samples,
                as_int16=True,
                opus_dec=self._worker_opus_dec,
            )
        )

    def __len__(self) -> int:
        return self.virtual_length

    def __getitem__(self, _idx: int) -> dict[str, torch.Tensor]:
        pair = self.cf_dataset.sample_one_aligned_pair(rng=self._worker_rng)
        out: dict[str, torch.Tensor] = {
            "pair_weights": torch.tensor(pair["pair_weight"], dtype=torch.float32),
            "artist_a": torch.tensor(pair["artist_a"], dtype=torch.long),
            "artist_b": torch.tensor(pair["artist_b"], dtype=torch.long),
            "local_a": torch.tensor(pair["local_a"], dtype=torch.long),
            "local_b": torch.tensor(pair["local_b"], dtype=torch.long),
        }
        if (
            self.is_frontend_cached
            and self._fe_slot_map is not None
            and pair["chunk_a"] in self._fe_slot_map
            and pair["chunk_b"] in self._fe_slot_map
        ):
            fa, aa = self._read_frontend_fp16(pair["chunk_a"])
            fb, ab = self._read_frontend_fp16(pair["chunk_b"])
            out["feats_a"] = fa
            out["aux_a"] = aa
            out["feats_b"] = fb
            out["aux_b"] = ab
        else:
            out["wav_a"] = self._read_wav_int16(pair["chunk_a"])
            out["wav_b"] = self._read_wav_int16(pair["chunk_b"])
        if "svd_target_a" in pair:
            out["svd_target_a"] = torch.from_numpy(pair["svd_target_a"])
            out["svd_target_b"] = torch.from_numpy(pair["svd_target_b"])
        if self.hard_neg_table is not None and self.hard_neg_k > 0:
            hn_idx, hn_valid = self.hard_neg_table.sample_for_anchor(
                pair["local_a"], self.hard_neg_k, rng=self._worker_rng
            )
            hn_chunks = [
                self.cf_dataset.local_chunks[ji][
                    int(self._worker_rng.integers(0, len(self.cf_dataset.local_chunks[ji])))
                ]
                for ji in hn_idx.tolist()
            ]
            out["hard_neg_indices"] = torch.from_numpy(hn_idx)
            out["hard_neg_valid"] = torch.from_numpy(hn_valid)
            if (
                "feats_a" in out
                and self._fe_slot_map is not None
                and all(ch in self._fe_slot_map for ch in hn_chunks)
            ):
                fe_list = [self._read_frontend_fp16(ch) for ch in hn_chunks]
                out["feats_hard_neg"] = torch.stack([p[0] for p in fe_list], dim=0)
                out["aux_hard_neg"] = torch.stack([p[1] for p in fe_list], dim=0)
            else:
                out["wav_hard_neg"] = torch.stack(
                    [self._read_wav_int16(ch) for ch in hn_chunks], dim=0
                )
        return out


def build_async_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int = 8,
    prefetch_factor: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
    seed: int = 7,
    device: torch.device = torch.device("cpu"),
    batch_sampler: Any | None = None,
    collate_fn: Any | None = None,
) -> DataLoader:
    """Build a persistent multi-process `DataLoader` with pinned memory & per-worker seeded RNG."""
    nw = max(0, int(num_workers))
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    kwargs: dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": (device.type == "cuda"),
        "worker_init_fn": make_worker_init_fn(seed) if nw > 0 else None,
        "generator": gen,
    }
    if collate_fn is not None:
        kwargs["collate_fn"] = collate_fn
    if batch_sampler is not None:
        kwargs["batch_sampler"] = batch_sampler
    else:
        kwargs["batch_size"] = int(batch_size)
        kwargs["shuffle"] = bool(shuffle)
        kwargs["drop_last"] = bool(drop_last)
    if nw > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = max(2, int(prefetch_factor))
    return DataLoader(dataset, **kwargs)


def _move_batch_to_device(
    batch: Any,
    device: torch.device,
    *,
    convert_int16_wav: bool = True,
    defer_u8_dequant: bool = False,
) -> Any:
    """Recursively move tensors to `device` (`non_blocking=True`) and scale `int16`/`fp16`/`uint8_per_channel` inputs."""
    if isinstance(batch, torch.Tensor):
        if device.type == "tpu":
            # Cast tiny `int16`/`fp16` tensors on CPU before H2D so `torch_tpu` dispatches ZERO eager casts
            # (`bfloat16` spectrogram inputs transfer directly to TPU at 2 bytes/elem with zero cast).
            if convert_int16_wav and batch.dtype == torch.int16:
                return (batch.float() * (1.0 / 32768.0)).to(device)
            if batch.dtype == torch.float16:
                return batch.float().to(device)
            return batch.to(device)
        t = batch.to(device, non_blocking=True)
        if convert_int16_wav and t.dtype == torch.int16:
            return t.float() * (1.0 / 32768.0)
        if t.dtype == torch.float16:
            return t.float()
        return t
    if isinstance(batch, tuple):
        return tuple(
            _move_batch_to_device(
                x, device, convert_int16_wav=convert_int16_wav, defer_u8_dequant=defer_u8_dequant
            )
            for x in batch
        )
    if isinstance(batch, list):
        return [
            _move_batch_to_device(
                x, device, convert_int16_wav=convert_int16_wav, defer_u8_dequant=defer_u8_dequant
            )
            for x in batch
        ]
    if isinstance(batch, dict):
        if "feats_u8" in batch and "feats_lo_sc" in batch:
            if defer_u8_dequant:
                # Pure H2D DMA (zero eager TPU compute in background prefetch thread; dequant runs in compiled graph)
                out_d: dict[str, Any] = {
                    "feats_u8": _move_batch_to_device(
                        batch["feats_u8"], device, convert_int16_wav=convert_int16_wav, defer_u8_dequant=False
                    ),
                    "feats_lo_sc": _move_batch_to_device(
                        batch["feats_lo_sc"], device, convert_int16_wav=convert_int16_wav, defer_u8_dequant=False
                    ),
                }
            else:
                f_u8 = batch["feats_u8"].to(device, non_blocking=True)
                lo_sc = batch["feats_lo_sc"].to(device, non_blocking=True).float()
                feats = f_u8.float() * lo_sc[..., 1:2] + lo_sc[..., 0:1]
                out_d = {"feats": feats}
            for k, v in batch.items():
                if k not in ("feats_u8", "feats_lo_sc"):
                    out_d[k] = _move_batch_to_device(
                        v, device, convert_int16_wav=convert_int16_wav, defer_u8_dequant=defer_u8_dequant
                    )
            return out_d
        return {
            k: _move_batch_to_device(
                v, device, convert_int16_wav=convert_int16_wav, defer_u8_dequant=defer_u8_dequant
            )
            for k, v in batch.items()
        }
    return batch


def _record_stream_recursive(obj: Any, stream: Any) -> None:
    """Call `t.record_stream(stream)` on every CUDA/stream-tracked tensor in nested containers."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
        return
    if hasattr(obj, "record_stream") and callable(obj.record_stream):
        obj.record_stream(stream)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _record_stream_recursive(v, stream)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _record_stream_recursive(v, stream)


class AsyncCUDAPrefetcher:
    """Infinite-epoch async prefetcher over a persistent `DataLoader`.

    - On CUDA: overlaps pinned-memory H2D transfer (`non_blocking=True`) + `int16`/`fp16` -> `float32`
      scaling on a dedicated `torch.cuda.Stream` with `t.record_stream(current_stream)`.
    - On native `torch_tpu` (`tpu`): runs a lightweight daemon thread with a bounded `Queue(maxsize=2)`
      to overlap `uint8`/`fp16` H2D transfer and dequantization with TPU compute.
    """

    def __init__(
        self,
        loader: DataLoader,
        device: torch.device,
        *,
        sampler: Any | None = None,
        slab_pool: RollingRamSlabPool | None = None,
        force_bg_thread: bool = False,
        defer_u8_dequant: bool = False,
        cpu_transform_fn: Callable[[Any], Any] | None = None,
    ):
        self.loader = loader
        self.device = device
        self._sampler = sampler
        self._slab_pool = slab_pool
        self._defer_u8_dequant = bool(defer_u8_dequant)
        self._cpu_transform_fn = cpu_transform_fn
        self._iter: Iterator[Any] = iter(loader)
        self._use_cuda_stream = device.type == "cuda"
        self._use_bg_thread = (device.type == "tpu") or bool(force_bg_thread)
        self._stream = torch.cuda.Stream(device=device) if self._use_cuda_stream else None
        self._next_batch: tuple[Any, dict[str, Any] | None] | None = None
        self._bg_q: queue.Queue[tuple[bool, Any]] | None = None
        self._bg_stop: threading.Event | None = None
        self._bg_thread: threading.Thread | None = None
        self.last_yielded_sampler_snapshot: dict[str, Any] | None = (
            self._sampler.snapshot_lightweight()
            if (self._sampler is not None and hasattr(self._sampler, "snapshot_lightweight"))
            else None
        )
        if self._use_cuda_stream:
            self._preload()
        elif self._use_bg_thread:
            self._start_bg_thread()

    def _start_bg_thread(self) -> None:
        self._bg_q = queue.Queue(maxsize=2)
        self._bg_stop = threading.Event()
        self._bg_thread = threading.Thread(target=self._bg_loop, daemon=True)
        self._bg_thread.start()

    def _next_cpu_batch_with_snap(self) -> tuple[Any, dict[str, Any] | None]:
        def _fetch() -> tuple[Any, dict[str, Any] | None]:
            try:
                raw = next(self._iter)
            except StopIteration:
                self._iter = iter(self.loader)
                raw = next(self._iter)
            snap = (
                self._sampler.snapshot_lightweight()
                if (self._sampler is not None and hasattr(self._sampler, "snapshot_lightweight"))
                else None
            )
            if self._cpu_transform_fn is not None:
                raw = self._cpu_transform_fn(raw)
            return raw, snap

        if self._slab_pool is not None:
            # Batch-atomic lock: prevents `RollingRamSlabPool.rotate_slab()` from evicting an active
            # slab mid-batch between sampler draw and dataset reads (zero silent disk fallback race!).
            with self._slab_pool._lock:
                return _fetch()
        return _fetch()

    def _move_batch(self, raw: Any) -> Any:
        if self._defer_u8_dequant:
            return _move_batch_to_device(raw, self.device, convert_int16_wav=True, defer_u8_dequant=True)
        return _move_batch_to_device(raw, self.device, convert_int16_wav=True)

    def _bg_loop(self) -> None:
        assert self._bg_q is not None and self._bg_stop is not None
        while not self._bg_stop.is_set():
            try:
                raw, snap = self._next_cpu_batch_with_snap()
                moved = self._move_batch(raw)
                while not self._bg_stop.is_set():
                    try:
                        self._bg_q.put((True, (moved, snap)), timeout=0.1)
                        break
                    except queue.Full:
                        continue
            except Exception as exc:  # noqa: BLE001
                if not self._bg_stop.is_set():
                    self._bg_q.put((False, exc))
                return

    def close(self) -> None:
        if self._bg_stop is not None:
            self._bg_stop.set()
        if self._bg_q is not None:
            while True:
                try:
                    self._bg_q.get_nowait()
                except queue.Empty:
                    break
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=5.0)
        self._bg_thread = None
        self._next_batch = None

    def _preload(self) -> None:
        assert self._stream is not None
        raw, snap = self._next_cpu_batch_with_snap()
        with torch.cuda.stream(self._stream):
            moved = self._move_batch(raw)
        self._next_batch = (moved, snap)

    def next_batch(self) -> Any:
        if self._use_bg_thread:
            assert self._bg_q is not None
            ok, payload = self._bg_q.get()
            if not ok:
                raise payload
            moved, snap = payload
            if snap is not None:
                self.last_yielded_sampler_snapshot = snap
            return moved
        if not self._use_cuda_stream:
            raw, snap = self._next_cpu_batch_with_snap()
            if snap is not None:
                self.last_yielded_sampler_snapshot = snap
            return self._move_batch(raw)
        assert self._stream is not None
        assert self._next_batch is not None
        cur_stream = torch.cuda.current_stream(self.device)
        cur_stream.wait_stream(self._stream)
        batch, snap = self._next_batch
        if snap is not None:
            self.last_yielded_sampler_snapshot = snap
        _record_stream_recursive(batch, cur_stream)
        self._preload()
        return batch

    def last_yielded_sampler_state_dict(self) -> dict[str, Any] | None:
        """Return exact sampler state_dict as of the last yielded batch (never 1-3 batches ahead)."""
        if self._sampler is None:
            return None
        if self.last_yielded_sampler_snapshot is not None and hasattr(self._sampler, "materialize_state_dict"):
            return self._sampler.materialize_state_dict(self.last_yielded_sampler_snapshot)
        if hasattr(self._sampler, "state_dict"):
            return self._sampler.state_dict()
        return None

    def rotate_slab_synced(
        self,
        pool: RollingRamSlabPool,
        optimizer_step: int,
    ) -> dict[str, Any] | None:
        """Rotate `pool` if due at `optimizer_step`, synchronizing with prefetch queues for bit-exact resume."""
        if not pool.rolling or pool.swap_every_steps <= 0:
            return None
        if not pool.should_rotate_at_step(
            int(optimizer_step),
            swap_every_steps=pool.swap_every_steps,
            n_slabs=pool.n_slabs,
            tail_start_step=pool.tail_start_step,
            total_steps=pool.total_steps,
        ):
            return None
        need_reset = self._use_bg_thread or self._use_cuda_stream
        if need_reset:
            self.close()
            if self._sampler is not None and self.last_yielded_sampler_snapshot is not None and hasattr(self._sampler, "restore_lightweight"):
                self._sampler.restore_lightweight(self.last_yielded_sampler_snapshot)
            self._iter = iter(self.loader)
        rot = pool.rotate_slab()
        if self._use_cuda_stream:
            self._preload()
        elif self._use_bg_thread:
            self._start_bg_thread()
        return rot


# ---------------------------------------------------------------------------
# 3c. Stage-1 Waveform & Spectral Mastering Augs (valid_dynamics Masking) + TeacherWhitener
# ---------------------------------------------------------------------------


@dataclass
class SpectralMasteringAugConfig:
    """GPU-vectorized spectral-domain mastering augmentations on `(B, 240, T_frames)` + `aux_stats`."""

    p_loudness_limiter: float = 0.65
    loudness_db_range: tuple[float, float] = (-6.0, 6.0)
    p_eq_tilt: float = 0.55
    eq_tilt_db_range: tuple[float, float] = (-4.5, 4.5)
    p_stereo_jitter: float = 0.45
    p_mono_fold: float = 0.50
    p_noise: float = 0.40
    noise_std: float = 0.03


def _apply_spectral_mastering_aug_with_masks(
    feats: torch.Tensor,
    aux_stats: torch.Tensor,
    *,
    cfg: SpectralMasteringAugConfig | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply fast GPU-vectorized spectral mastering augs to `(B, 240, T)` + `(B, T, 4)`.

    Channel contract from `StereoMultiResFrontend`:
      - `feats[:, 0:96]`: mid log-Mel (96 bins)
      - `feats[:, 96:144]`: side log-Mel (48 bins, zero-gated on mono)
      - `feats[:, 144:228]`: CQT log-frequency (84 semitones)
      - `feats[:, 228:240]`: multi-scale energy/crest/stereo descriptors (12 ch)
      - `aux_stats[..., 0..3]`: `[raw_log_rms, crest_norm, flux, stereo_width]`

    Returns `(feats_aug, aux_aug, loudness_modified_mask, spectral_modified_mask)`.
    """
    c = cfg or SpectralMasteringAugConfig()
    B, C_ch, _T = feats.shape
    device = feats.device
    dtype = feats.dtype
    f_out = feats.float().clone()
    a_out = aux_stats.float().clone()

    def _rand_b() -> torch.Tensor:
        return torch.rand((B,), generator=generator, device="cpu", dtype=torch.float32)

    # 1. Smooth spectral frequency tilt across mid_mel (0:96), side_mel (96:144), cqt (144:228)
    eq_mask = _rand_b() < float(c.p_eq_tilt)
    if bool(eq_mask.any().item()):
        lo, hi = c.eq_tilt_db_range
        tilt_db = (float(lo) + (float(hi) - float(lo)) * _rand_b()) * eq_mask.float()
        # Scale dB tilt cleanly to standardized log-mel space (~0.06 per dB)
        tilt_dev = (tilt_db * 0.06).to(device=device).view(B, 1, 1)
        ramp_mid = torch.linspace(-1.0, 1.0, 96, device=device).view(1, 96, 1)
        ramp_side = torch.linspace(-1.0, 1.0, 48, device=device).view(1, 48, 1)
        ramp_cqt = torch.linspace(-1.0, 1.0, 84, device=device).view(1, 84, 1)
        f_out[:, 0:96, :] = f_out[:, 0:96, :] + tilt_dev * ramp_mid
        f_out[:, 96:144, :] = f_out[:, 96:144, :] + tilt_dev * ramp_side
        f_out[:, 144:228, :] = f_out[:, 144:228, :] + tilt_dev * ramp_cqt

    # 2. Stereo width jitter / mono fold-down on side_mel (96:144), stereo_width (238), lr_balance (239) & aux_stats[..., 3]
    mono_mask = _rand_b() < float(c.p_mono_fold)
    jit_mask = (~mono_mask) & (_rand_b() < float(c.p_stereo_jitter))
    if bool((mono_mask | jit_mask).any().item()):
        w = torch.ones((B,), dtype=torch.float32)
        if bool(jit_mask.any().item()):
            w_jit = 0.45 + 0.90 * _rand_b()
            w = torch.where(jit_mask, w_jit, w)
        w = torch.where(mono_mask, torch.zeros_like(w), w).to(device=device)
        f_out[:, 96:144, :] = f_out[:, 96:144, :] * w.view(B, 1, 1)
        if C_ch >= 239:
            f_out[:, 238, :] = f_out[:, 238, :] * w.view(B, 1)
        if C_ch >= 240:
            f_out[:, 239, :] = f_out[:, 239, :] * w.view(B, 1)
        a_out[:, :, 3] = torch.clamp(a_out[:, :, 3] * w.view(B, 1), 0.0, 1.0)

    # 3. Global loudness log-gain shift + mild limiter crest compression (exact physical shift on aux_stats only;
    #    post-LayerNorm mid_mel/CQT are gain-invariant so no artificial DC shift is added!)
    loud_mask_cpu = _rand_b() < float(c.p_loudness_limiter)
    loud_mask_dev = loud_mask_cpu.to(device=device)
    if bool(loud_mask_cpu.any().item()):
        lo_g, hi_g = c.loudness_db_range
        gain_db = (float(lo_g) + (float(hi_g) - float(lo_g)) * _rand_b()) * loud_mask_cpu.float()
        gain_dev = gain_db.to(device=device)
        # log(10^(gain_db/20)) / 10 = gain_db * ln(10) / 200
        a_out[:, :, 0] = a_out[:, :, 0] + (gain_dev * (2.302585093 / 200.0)).view(B, 1)
        # Positive drive mildly compresses crest_norm (aux_stats[..., 1])
        crest_scale = torch.where(
            loud_mask_dev & (gain_dev > 0.0),
            torch.clamp(1.0 - 0.03 * gain_dev, 0.70, 1.0),
            torch.ones_like(gain_dev),
        )
        a_out[:, :, 1] = a_out[:, :, 1] * crest_scale.view(B, 1)

    # 4. Mild spectral Gaussian quantization noise on spectral channels (0:228)
    noise_mask = _rand_b() < float(c.p_noise)
    if bool(noise_mask.any().item()) and float(c.noise_std) > 0.0:
        n_scale = (noise_mask.float() * float(c.noise_std)).to(device=device).view(B, 1, 1)
        noise = torch.randn(f_out[:, 0:228, :].shape, device=device, dtype=torch.float32) * n_scale
        f_out[:, 0:228, :] = f_out[:, 0:228, :] + noise

    spec_mask_dev = (eq_mask | (noise_mask & (float(c.noise_std) > 0.0))).to(device=device)
    return f_out.to(dtype=dtype), a_out.to(dtype=aux_stats.dtype), loud_mask_dev, spec_mask_dev


def apply_spectral_mastering_aug_with_mask(
    feats: torch.Tensor,
    aux_stats: torch.Tensor,
    *,
    cfg: SpectralMasteringAugConfig | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply fast GPU-vectorized spectral mastering augs and return `(feats_aug, aux_aug, loud_mod_mask)`."""
    f_out, a_out, loud_mask_dev, _spec_mask_dev = _apply_spectral_mastering_aug_with_masks(
        feats, aux_stats, cfg=cfg, generator=generator
    )
    return f_out, a_out, loud_mask_dev


def apply_stage1_frontend_augs(
    feats_b: torch.Tensor,
    aux_b: torch.Tensor,
    tgt_b: dict[str, torch.Tensor],
    *,
    cfg: SpectralMasteringAugConfig | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Apply spectral mastering augs, masking `valid_dynamics` on loudness and `valid_dynamics_spectral` on EQ/noise."""
    f_aug, a_aug, loud_mod_mask, spec_mod_mask = _apply_spectral_mastering_aug_with_masks(
        feats_b, aux_b, cfg=cfg, generator=generator
    )
    tgt_out = dict(tgt_b)
    if "valid_dynamics" in tgt_out and bool(loud_mod_mask.any().item()):
        vd = tgt_out["valid_dynamics"].clone()
        tgt_out["valid_dynamics"] = vd & (~loud_mod_mask.to(device=vd.device, dtype=torch.bool))
    spec_ok_new = ~spec_mod_mask
    if "valid_dynamics_spectral" in tgt_out:
        prev_sp = tgt_out["valid_dynamics_spectral"].clone()
        tgt_out["valid_dynamics_spectral"] = prev_sp & spec_ok_new.to(device=prev_sp.device, dtype=torch.bool)
    else:
        tgt_out["valid_dynamics_spectral"] = spec_ok_new
    return f_aug, a_aug, tgt_out, loud_mod_mask


def apply_stage1_waveform_augs(
    wav_b: torch.Tensor,
    tgt_b: dict[str, torch.Tensor],
    mastering_aug: CommercialMasteringAugmentor | None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Apply `CommercialMasteringAugmentor`, masking `valid_dynamics` on loudness and `valid_dynamics_spectral` on EQ/codec."""
    B = int(wav_b.shape[0])
    if mastering_aug is None:
        return wav_b, tgt_b, torch.zeros((B,), dtype=torch.bool, device=wav_b.device)

    wav_aug, loud_mod_mask, spec_mod_mask = mastering_aug.apply_with_masks(wav_b)
    tgt_out = dict(tgt_b)
    if "valid_dynamics" in tgt_out and bool(loud_mod_mask.any().item()):
        vd = tgt_out["valid_dynamics"].clone()
        tgt_out["valid_dynamics"] = vd & (~loud_mod_mask.to(device=vd.device, dtype=torch.bool))
    spec_ok_new = ~spec_mod_mask
    if "valid_dynamics_spectral" in tgt_out:
        prev_sp = tgt_out["valid_dynamics_spectral"].clone()
        tgt_out["valid_dynamics_spectral"] = prev_sp & spec_ok_new.to(device=prev_sp.device, dtype=torch.bool)
    else:
        tgt_out["valid_dynamics_spectral"] = spec_ok_new
    return wav_aug, tgt_out, loud_mod_mask


def split_stage1_train_val_indices(
    valid_indices: list[int],
    stems: list[str],
    *,
    union_rows: list[dict[str, Any]] | None = None,
    val_frac: float = 0.02,
    seed: int = 7,
) -> tuple[list[int], list[int]]:
    """Deterministic artist-disjoint (or stem-disjoint) Stage-1 train/val split for zero-leakage whitening."""
    if len(valid_indices) < 4 or float(val_frac) <= 0.0:
        return list(valid_indices), []

    stem_to_artist: dict[str, str] = {}
    if union_rows is not None:
        for r in union_rows:
            st = str(r.get("stem", ""))
            art = str(r.get("norm_artist", "")).strip()
            if st and art:
                stem_to_artist[st] = art

    thresh = int(round(min(0.5, max(0.0, float(val_frac))) * 10_000))
    train_idx: list[int] = []
    val_idx: list[int] = []
    for si in valid_indices:
        st = stems[si]
        group_key = stem_to_artist.get(st, st)
        h = int(hashlib.blake2b(f"{seed}:{group_key}".encode("utf-8"), digest_size=4).hexdigest(), 16) % 10_000
        if h < thresh:
            val_idx.append(int(si))
        else:
            train_idx.append(int(si))

    if not train_idx:
        train_idx, val_idx = list(valid_indices), []
    elif not val_idx and len(valid_indices) >= 10:
        # Ensure non-empty val split on small synthetic datasets when val_frac > 0
        n_val = max(1, int(round(len(valid_indices) * float(val_frac))))
        val_idx = train_idx[-n_val:]
        train_idx = train_idx[:-n_val]
    return train_idx, val_idx


def subsample_stage1_train_indices(
    train_indices: list[int],
    *,
    data_fraction: float = 1.0,
    max_train_tracks: int | None = None,
    seed: int = 7,
) -> list[int]:
    """Deterministically subsample Stage-1 train indices for Chinchilla `(N, D)` scaling sweeps.

    Uses a single seeded permutation over sorted train indices so nested fractions
    (`0.125 < 0.25 < 0.50 < 1.00`) form strict nested subsets while leaving validation indices untouched.
    """
    frac = float(data_fraction)
    if not (0.0 < frac <= 1.0) or not bool(np.isfinite(frac)):
        raise ValueError(f"data_fraction must be in (0, 1], got {data_fraction!r}")
    if max_train_tracks is not None and int(max_train_tracks) <= 0:
        raise ValueError(f"max_train_tracks must be > 0, got {max_train_tracks!r}")
    if not train_indices:
        return []

    target_n = len(train_indices)
    if frac < 1.0:
        target_n = max(1, int(round(len(train_indices) * frac)))
    if max_train_tracks is not None:
        target_n = min(target_n, int(max_train_tracks))
    if target_n >= len(train_indices):
        return list(train_indices)

    base = np.asarray(sorted(int(i) for i in train_indices), dtype=np.int64)
    rng = np.random.default_rng(int(seed) + 10_007)
    perm = rng.permutation(base)
    return sorted(int(i) for i in perm[:target_n].tolist())


def fit_stage1_teacher_whitener(
    shard_index: Wave3TeacherShardIndex,
    train_indices: list[int],
    *,
    val_indices: list[int] | None = None,
    keys: tuple[str, ...] = WHITENED_TEACHER_KEYS,
    drop_pc1: bool = True,
    whitener_mode: str = "pc1",
    remove_loudness_pc: bool = False,
    zca_eps_ratio: float = 0.05,
    zca_eps_ratio_by_key: dict[str, float] | None = None,
    zca_power: float = 0.5,
    max_loud_w_norm: float | None = None,
    per_slot: bool = False,
    max_fit_samples: int = 32_768,
    use_loudness_norm_mask: bool = True,
    loudness_norm_mask: np.ndarray | None = None,
    loudness_subtract_non_norm_only: bool | None = None,
    seed: int = 7,
) -> TeacherWhitener | TeacherZCAWhitener:
    """Fit train-split-only teacher whitener STRICTLY on `train_indices` ONLY (zero val leakage!).

    - `whitener_mode="pc1"` (legacy `v2.1`): `TeacherWhitener` (mean centering + optional PC1 drop).
    - `whitener_mode="zca"` (`v2.2`): `TeacherZCAWhitener` covering all-4 semantic teachers
      (`mulan`, `clap2`, `mert`, `omar`) with train-split oblique `mix_db` loudness-PC removal
      (`dynamics[:, 8]`) + regularized ZCA whitening.
    """
    if not train_indices:
        raise ValueError("fit_stage1_teacher_whitener requires non-empty train_indices")
    if val_indices is not None:
        overlap = set(train_indices) & set(val_indices)
        if overlap:
            raise ZeroLeakageViolationError(
                f"ZERO-LEAKAGE ABORT: {len(overlap)} val indices leaked into TeacherWhitener fit!"
            )

    rng = np.random.default_rng(int(seed))
    if len(train_indices) > int(max_fit_samples):
        sel = rng.choice(len(train_indices), size=int(max_fit_samples), replace=False)
        fit_ids = [train_indices[int(i)] for i in sorted(sel.tolist())]
    else:
        fit_ids = list(train_indices)

    mask_key_for = {
        "mulan": "valid_mulan",
        "clap2_mid": "valid_clap2",
        "clap2": "valid_clap2",
        "clap2_l": "valid_clap2_l",
        "mert_ep_alf": "valid_mert",
        "mert_groups": "valid_mert",
        "omar_mix_k": "valid_omar_mix",
        "omar_mix_g": "valid_omar_mix",
        "omar_stems": "stem_valid_mask",
    }

    available_keys = set(shard_index.array_keys)
    train_mix_db: np.ndarray | None = None
    if remove_loudness_pc and "dynamics" in available_keys:
        dyn = shard_index.gather_numpy("dynamics", fit_ids).astype(np.float64)
        if dyn.ndim >= 2 and dyn.shape[-1] > 8:
            mix_db = dyn[:, 8].copy()
            if "valid_dynamics" in available_keys:
                vd = shard_index.gather_numpy("valid_dynamics", fit_ids).astype(bool)
                mix_db[~vd] = np.nan
            train_mix_db = mix_db

    use_zca_cls = (str(whitener_mode).lower() == "zca") or bool(remove_loudness_pc) or bool(per_slot)
    if use_zca_cls:
        whitener: TeacherWhitener | TeacherZCAWhitener = TeacherZCAWhitener(
            mode=str(whitener_mode).lower(),
            remove_loudness_pc=bool(remove_loudness_pc),
            drop_pc1=bool(drop_pc1),
            zca_eps_ratio=float(zca_eps_ratio),
            zca_eps_ratio_by_key=zca_eps_ratio_by_key,
            zca_power=float(zca_power),
            max_loud_w_norm=max_loud_w_norm,
            per_slot=bool(per_slot),
            max_fit_samples=int(max_fit_samples),
        )
    else:
        whitener = TeacherWhitener(drop_pc1=drop_pc1)

    if not use_loudness_norm_mask:
        loudness_norm_mask = None
    elif loudness_norm_mask is None and hasattr(shard_index, "get_loudness_norm_mask"):
        auto_nm = np.asarray(shard_index.get_loudness_norm_mask(train_indices), dtype=bool)
        if auto_nm.ndim == 1 and auto_nm.shape[0] == len(train_indices) and bool(np.any(auto_nm)):
            loudness_norm_mask = auto_nm

    for k in keys:
        if k not in available_keys:
            continue
        arr = shard_index.gather_numpy(k, fit_ids).astype(np.float32)
        mk = mask_key_for.get(k)
        vm: np.ndarray | None = None
        if mk is not None and mk in available_keys:
            vm_raw = shard_index.gather_numpy(mk, fit_ids).astype(bool)
            if k == "omar_stems" and "valid_omar_stems" in available_keys:
                vm_item = shard_index.gather_numpy("valid_omar_stems", fit_ids).astype(bool)
                vm = vm_raw & vm_item[:, None]
            elif arr.ndim == 3 and vm_raw.ndim == 1:
                vm = vm_raw[:, None]
            else:
                vm = vm_raw
        if isinstance(whitener, TeacherZCAWhitener):
            fit_norm_mask: np.ndarray | None = None
            if loudness_norm_mask is not None:
                nm = np.asarray(loudness_norm_mask, dtype=bool)
                if nm.ndim == 1 and nm.shape[0] == len(train_indices):
                    id_to_pos = {tid: idx for idx, tid in enumerate(train_indices)}
                    fit_norm_mask = np.asarray([nm[id_to_pos[tid]] for tid in fit_ids], dtype=bool)
                elif nm.ndim == 1 and nm.shape[0] == len(fit_ids):
                    fit_norm_mask = nm
                else:
                    raise ValueError(
                        f"loudness_norm_mask length {nm.shape} must match train_indices ({len(train_indices)}) "
                        f"or fit_ids ({len(fit_ids)})"
                    )
            whitener.fit_key(
                k,
                arr,
                valid_mask=vm,
                loudness=train_mix_db,
                loudness_norm_mask=fit_norm_mask,
                loudness_subtract_non_norm_only=loudness_subtract_non_norm_only,
            )
        else:
            whitener.fit_key(k, arr, valid_mask=vm)
    return whitener


def apply_teacher_whitener_torch(
    targets: dict[str, torch.Tensor],
    whitener: TeacherWhitener | TeacherZCAWhitener | None,
    *,
    device_cache: dict[tuple[str, str], Any] | None = None,
    loudness_norm_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Apply train-fitted `TeacherWhitener` or `TeacherZCAWhitener` to target tensors on GPU/CPU."""
    if whitener is None or not whitener.stats:
        return targets
    if isinstance(whitener, TeacherZCAWhitener):
        return whitener.apply_to_targets_torch(
            targets, device_cache=device_cache, loudness_norm_mask=loudness_norm_mask
        )
    out = dict(targets)
    for k, st in whitener.stats.items():
        if k not in out or out[k] is None:
            continue
        x = out[k].float()
        dev = x.device
        ck = (k, str(dev))
        if device_cache is not None and ck in device_cache:
            mu_t, pc1_t = device_cache[ck]
        else:
            mu_t = torch.from_numpy(st["mean"].astype(np.float32)).to(device=dev)
            pc1_t = torch.from_numpy(st["pc1"].astype(np.float32)).to(device=dev)
            if device_cache is not None:
                device_cache[ck] = (mu_t, pc1_t)

        fin = torch.isfinite(x).all(dim=-1, keepdim=True)
        safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        orig_nz = torch.linalg.vector_norm(safe, dim=-1, keepdim=True) > 1e-6
        y = safe - mu_t
        if whitener.drop_pc1 and float(torch.linalg.vector_norm(pc1_t).item()) > 1e-6:
            proj = torch.sum(y * pc1_t, dim=-1, keepdim=True) * pc1_t
            y = y - proj
        norms = torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp(min=1e-6)
        y = y / norms
        out[k] = torch.where(fin & orig_nz, y, torch.zeros_like(y)).to(dtype=out[k].dtype)
    return out


# ---------------------------------------------------------------------------
# 4. HF Sync Helpers (Teacher Shards, Stage-2 Pack & Incremental Checkpoints)
# ---------------------------------------------------------------------------


def _is_wave4_pack(
    pack: str,
    *,
    shard_path: Path | None = None,
) -> bool:
    """Identify Wave-4 commercial/Bandcamp expansion rows for Stage-1 source upsampling."""
    p_low = str(pack or "").strip().lower()
    if p_low.startswith(("wave4", "w4_", "w4-")) or "wave4" in p_low:
        return True
    if p_low.startswith(("wave3", "w3_", "w3-")):
        return False
    if shard_path is not None and "wave4" in str(shard_path.parent).lower():
        return True
    return False


def _is_loudness_normalized_pack(
    pack: str,
    *,
    shard_meta: dict[str, Any] | None = None,
    shard_path: Path | None = None,
) -> bool:
    """Identify loudness-normalized teacher rows (e.g. Wave-4 `normalize_teacher_loudness=True`)."""
    if isinstance(shard_meta, dict) and "normalize_teacher_loudness" in shard_meta:
        return bool(shard_meta["normalize_teacher_loudness"])
    p_low = str(pack or "").strip().lower()
    if p_low.startswith(("wave4", "w4_", "w4-")) or "wave4" in p_low:
        return True
    if p_low.startswith(("wave3", "w3_", "w3-")):
        return False
    if shard_path is not None and "wave4" in str(shard_path.parent).lower():
        return True
    return False


class Wave3TeacherShardIndex:
    """Memory-efficient loader over compact `fp16` `teacher_shard_*.npz` files (single or multi-pack dirs)."""

    def __init__(
        self,
        shard_dir: str | Path | Sequence[str | Path],
        *,
        clap2_l_sidecar_dirs: str | Path | Sequence[str | Path] | None = None,
        require_full_clap2_l_coverage: bool = False,
    ):
        if isinstance(shard_dir, (str, Path)):
            dirs = [Path(shard_dir)]
        else:
            dirs = [Path(d) for d in shard_dir]
        self.shard_dir = dirs[0]
        self.shard_dirs = dirs
        self.shard_paths: list[Path] = []
        for d in dirs:
            found = sorted(d.glob("teacher_shard_*.npz"))
            if not found:
                raise FileNotFoundError(f"No teacher_shard_*.npz files found in {d}")
            self.shard_paths.extend(found)
        self._shards = [load_teacher_shard(p) for p in self.shard_paths]
        self._shard_metas: list[dict[str, Any] | None] = []
        for p in self.shard_paths:
            mp = p.with_suffix(".json")
            meta_obj: dict[str, Any] | None = None
            if mp.is_file():
                try:
                    loaded_m = json.loads(mp.read_text(encoding="utf-8"))
                    if isinstance(loaded_m, dict):
                        meta_obj = loaded_m
                except Exception:
                    meta_obj = None
            self._shard_metas.append(meta_obj)
        self.array_keys: list[str] = [
            k
            for k in self._shards[0].keys()
            if k not in ("track_ids", "stems", "packs", "loudness_norm_mask", "chunk_idx")
        ]
        self.stems: list[str] = []
        self.track_ids: list[str] = []
        self.track_keys: list[str] = []
        self.chunk_indices: list[int] = []
        self.packs: list[str] = []
        norm_flags: list[bool] = []
        wave4_flags: list[bool] = []
        self._offsets: list[tuple[int, int]] = []
        seen_stems: set[str] = set()
        self.n_duplicate_stems_skipped = 0
        for s_idx, sd in enumerate(self._shards):
            n = len(sd["stems"])
            s_packs = sd.get("packs")
            s_norm = sd.get("loudness_norm_mask")
            s_cidx = sd.get("chunk_idx")
            s_meta = self._shard_metas[s_idx]
            s_path = self.shard_paths[s_idx]
            for local_i in range(n):
                st = str(sd["stems"][local_i])
                if st in seen_stems:
                    self.n_duplicate_stems_skipped += 1
                    continue
                seen_stems.add(st)
                self._offsets.append((s_idx, local_i))
                self.stems.append(st)
                tid = str(sd["track_ids"][local_i])
                self.track_ids.append(tid)
                explicit_ci = int(s_cidx[local_i]) if s_cidx is not None else None
                tkey, ci = parse_track_key_and_chunk_idx(tid, st, explicit_chunk_idx=explicit_ci)
                self.track_keys.append(tkey)
                self.chunk_indices.append(ci)
                pack_str = str(s_packs[local_i]) if s_packs is not None else ""
                self.packs.append(pack_str)
                if s_norm is not None:
                    is_norm = bool(s_norm[local_i])
                else:
                    is_norm = _is_loudness_normalized_pack(pack_str, shard_meta=s_meta, shard_path=s_path)
                norm_flags.append(is_norm)
                wave4_flags.append(_is_wave4_pack(pack_str, shard_path=s_path))
        self.loudness_norm_mask: np.ndarray = np.asarray(norm_flags, dtype=np.bool_)
        self.wave4_mask: np.ndarray = np.asarray(wave4_flags, dtype=np.bool_)
        self._sidecar_clap2_l: np.ndarray | None = None
        self._sidecar_valid_clap2_l: np.ndarray | None = None
        self.clap2_l_sidecar_stats: dict[str, Any] = {}
        if clap2_l_sidecar_dirs is not None:
            self.attach_clap2_l_sidecars(
                clap2_l_sidecar_dirs,
                require_full_coverage=bool(require_full_clap2_l_coverage),
            )

    def attach_clap2_l_sidecars(
        self,
        sidecar_dirs: str | Path | Sequence[str | Path],
        *,
        expected_dim: int = 960,
        require_full_coverage: bool = False,
    ) -> dict[str, Any]:
        """Attach optional sidecar `clap2_l` `.npz` shards with fail-closed `(track_key, chunk_idx)` alignment."""
        if isinstance(sidecar_dirs, (str, Path)):
            sdirs = [Path(sidecar_dirs)]
        else:
            sdirs = [Path(d) for d in sidecar_dirs if str(d).strip()]
        if not sdirs:
            return {"attached": False, "n_matched": 0, "n_total": len(self)}
        files: list[Path] = []
        for d in sdirs:
            if d.is_file() and d.suffix == ".npz":
                files.append(d)
            elif d.is_dir():
                found = sorted(d.glob("clap2_l_shard_*.npz")) or sorted(d.glob("*.npz"))
                if not found:
                    raise FileNotFoundError(f"No clap2_l sidecar .npz files found in {d}")
                files.extend(found)
            else:
                raise FileNotFoundError(f"clap2_l sidecar path does not exist: {d}")

        # Build fail-closed lookup table keyed by exact `(track_key, chunk_idx)`
        by_key: dict[tuple[str, int], tuple[np.ndarray, bool]] = {}
        stem_to_main_key = {
            st: (tk, ci) for st, tk, ci in zip(self.stems, self.track_keys, self.chunk_indices)
        }
        dim_seen: int | None = None
        n_sidecar_rows = 0
        for fp in files:
            with np.load(fp, allow_pickle=False) as d:
                if "clap2_l" not in d.files:
                    raise ValueError(f"clap2_l sidecar {fp} missing required 'clap2_l' array (keys={d.files})")
                emb = np.asarray(d["clap2_l"])
                if emb.ndim != 2 or emb.shape[1] != int(expected_dim):
                    raise ValueError(
                        f"clap2_l sidecar {fp} expected shape (N, {expected_dim}), got {tuple(emb.shape)}"
                    )
                if dim_seen is None:
                    dim_seen = int(emb.shape[1])
                elif int(emb.shape[1]) != dim_seen:
                    raise ValueError(f"clap2_l sidecar {fp} dim {emb.shape[1]} != prior {dim_seen}")
                n_rows = int(emb.shape[0])
                n_sidecar_rows += n_rows

                if "track_key" in d.files:
                    raw_tks = [str(x) for x in d["track_key"]]
                elif "track_ids" in d.files:
                    raw_tks = [str(x) for x in d["track_ids"]]
                elif "stems" in d.files:
                    raw_tks = [parse_track_key_and_chunk_idx("", str(x))[0] for x in d["stems"]]
                else:
                    raise ValueError(
                        f"clap2_l sidecar {fp} missing alignment key array ('track_key', 'track_ids', or 'stems')"
                    )
                if len(raw_tks) != n_rows:
                    raise ValueError(f"clap2_l sidecar {fp} key length {len(raw_tks)} != clap2_l rows {n_rows}")

                raw_stems = [str(x) for x in d["stems"]] if "stems" in d.files else None
                if raw_stems is not None and len(raw_stems) != n_rows:
                    raise ValueError(f"clap2_l sidecar {fp} stems length {len(raw_stems)} != clap2_l rows {n_rows}")

                if "chunk_idx" in d.files:
                    raw_cidx = np.asarray(d["chunk_idx"], dtype=np.int64)
                    if raw_cidx.shape != (n_rows,):
                        raise ValueError(f"clap2_l sidecar {fp} chunk_idx shape {raw_cidx.shape} != ({n_rows},)")
                    cidx_list = [int(c) for c in raw_cidx]
                elif raw_stems is not None:
                    cidx_list = [parse_track_key_and_chunk_idx(tk, st)[1] for tk, st in zip(raw_tks, raw_stems)]
                else:
                    raise ValueError(
                        f"clap2_l sidecar {fp} missing 'chunk_idx' (and no 'stems' fallback): refusing unaligned join"
                    )

                if "valid_clap2_l" in d.files:
                    raw_valid = np.asarray(d["valid_clap2_l"], dtype=np.bool_)
                    if raw_valid.shape != (n_rows,):
                        raise ValueError(f"clap2_l sidecar {fp} valid_clap2_l shape {raw_valid.shape} != ({n_rows},)")
                else:
                    e32 = emb.astype(np.float32, copy=False)
                    fin = np.isfinite(e32).all(axis=1)
                    safe = np.where(np.isfinite(e32), e32, 0.0)
                    raw_valid = fin & (np.linalg.norm(safe, axis=1) > 1e-6)

                for i in range(n_rows):
                    tk_i, ci_i = parse_track_key_and_chunk_idx(
                        raw_tks[i],
                        raw_stems[i] if raw_stems is not None else "",
                        explicit_chunk_idx=cidx_list[i],
                    )
                    if raw_stems is not None and raw_stems[i] in stem_to_main_key:
                        exp_tk, exp_ci = stem_to_main_key[raw_stems[i]]
                        if (tk_i, ci_i) != (exp_tk, exp_ci):
                            raise ValueError(
                                f"clap2_l sidecar {fp} row {i} stem={raw_stems[i]!r} mismatch: "
                                f"sidecar ({tk_i!r}, {ci_i}) != main shard ({exp_tk!r}, {exp_ci})"
                            )
                    k_pair = (tk_i, ci_i)
                    if k_pair in by_key:
                        raise ValueError(
                            f"clap2_l sidecar {fp} contains duplicate (track_key, chunk_idx)={k_pair!r}"
                        )
                    by_key[k_pair] = (np.asarray(emb[i], dtype=np.float16).copy(), bool(raw_valid[i]))

        assert dim_seen is not None
        n_total = len(self)
        aligned_emb = np.zeros((n_total, dim_seen), dtype=np.float16)
        aligned_valid = np.zeros((n_total,), dtype=np.bool_)
        n_matched = 0
        missing_examples: list[tuple[str, int]] = []
        for idx_i in range(n_total):
            k_pair = (self.track_keys[idx_i], self.chunk_indices[idx_i])
            hit = by_key.get(k_pair)
            if hit is not None:
                aligned_emb[idx_i] = hit[0]
                aligned_valid[idx_i] = hit[1]
                n_matched += 1
            elif len(missing_examples) < 5:
                missing_examples.append(k_pair)

        if n_matched == 0:
            raise ValueError(
                f"clap2_l sidecar alignment failed closed: 0/{n_total} rows matched by (track_key, chunk_idx) "
                f"(sidecar_rows={n_sidecar_rows}, sample_missing={missing_examples[:3]})"
            )
        if require_full_coverage and n_matched < n_total:
            raise ValueError(
                f"clap2_l sidecar incomplete coverage: matched {n_matched}/{n_total} rows "
                f"(sample_missing={missing_examples[:5]})"
            )

        self._sidecar_clap2_l = aligned_emb
        self._sidecar_valid_clap2_l = aligned_valid
        for k_add in ("clap2_l", "valid_clap2_l"):
            if k_add not in self.array_keys:
                self.array_keys.append(k_add)
        stats = {
            "attached": True,
            "n_files": len(files),
            "n_sidecar_rows": int(n_sidecar_rows),
            "n_matched": int(n_matched),
            "n_valid": int(aligned_valid.sum()),
            "n_total": int(n_total),
            "dim": int(dim_seen),
        }
        self.clap2_l_sidecar_stats = stats
        return stats

    def __len__(self) -> int:
        return len(self._offsets)

    def get_loudness_norm_mask(self, indices: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        """Return boolean mask (`True` = loudness-normalized e.g. Wave-4; `False` = raw Wave-3)."""
        if indices is None:
            return self.loudness_norm_mask.copy()
        idx_arr = np.asarray(indices, dtype=np.int64)
        return self.loudness_norm_mask[idx_arr].copy()

    def get_wave4_mask(self, indices: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        """Return boolean mask (`True` = Wave-4 commercial/Bandcamp shard row)."""
        if indices is None:
            return self.wave4_mask.copy()
        idx_arr = np.asarray(indices, dtype=np.int64)
        return self.wave4_mask[idx_arr].copy()

    def gather_numpy(self, key: str, indices: np.ndarray | list[int]) -> np.ndarray:
        """Gather a single teacher array across shards as a contiguous numpy array."""
        if key == "loudness_norm_mask":
            return self.get_loudness_norm_mask(indices)
        if key == "packs":
            return np.asarray([self.packs[int(i)] for i in indices], dtype="U32")
        if key == "clap2_l" and self._sidecar_clap2_l is not None:
            idx_arr = np.asarray(indices, dtype=np.int64)
            return self._sidecar_clap2_l[idx_arr].copy()
        if key == "valid_clap2_l" and self._sidecar_valid_clap2_l is not None:
            idx_arr = np.asarray(indices, dtype=np.int64)
            return self._sidecar_valid_clap2_l[idx_arr].copy()
        arrs = [self._shards[self._offsets[int(i)][0]][key][self._offsets[int(i)][1]] for i in indices]
        return np.stack(arrs, axis=0)

    def fetch_item_tensors(self, index: int) -> dict[str, torch.Tensor]:
        """Fetch one track's teacher targets as CPU tensors for multi-process `DataLoader`."""
        idx_i = int(index)
        s_idx, local_i = self._offsets[idx_i]
        sd = self._shards[s_idx]
        out: dict[str, torch.Tensor] = {}
        for k in self.array_keys:
            if k == "clap2_l" and self._sidecar_clap2_l is not None:
                out[k] = torch.from_numpy(np.array(self._sidecar_clap2_l[idx_i], dtype=np.float32, copy=True))
                continue
            if k == "valid_clap2_l" and self._sidecar_valid_clap2_l is not None:
                out[k] = torch.tensor(bool(self._sidecar_valid_clap2_l[idx_i]), dtype=torch.bool)
                continue
            v = sd[k][local_i]
            if v.dtype == np.bool_:
                out[k] = torch.from_numpy(np.array(v, dtype=np.bool_, copy=True))
            else:
                out[k] = torch.from_numpy(np.array(v, dtype=np.float32, copy=True))
        out["loudness_norm_mask"] = torch.tensor(bool(self.loudness_norm_mask[idx_i]), dtype=torch.bool)
        return out

    def fetch_targets(self, indices: np.ndarray | list[int], device: torch.device) -> dict[str, torch.Tensor]:
        idx_list = [int(i) for i in indices]
        out: dict[str, torch.Tensor] = {}
        for k in self.array_keys:
            if k == "clap2_l" and self._sidecar_clap2_l is not None:
                arr = self._sidecar_clap2_l[idx_list].astype(np.float32, copy=True)
                out[k] = torch.from_numpy(arr).to(device=device, non_blocking=True)
                continue
            if k == "valid_clap2_l" and self._sidecar_valid_clap2_l is not None:
                arr_v = self._sidecar_valid_clap2_l[idx_list].copy()
                out[k] = torch.from_numpy(arr_v).to(device=device, dtype=torch.bool, non_blocking=True)
                continue
            arrs = [self._shards[self._offsets[i][0]][k][self._offsets[i][1]] for i in idx_list]
            stacked = np.stack(arrs, axis=0)
            if stacked.dtype == np.bool_:
                out[k] = torch.from_numpy(stacked).to(device=device, dtype=torch.bool, non_blocking=True)
            else:
                out[k] = torch.from_numpy(stacked.astype(np.float32)).to(device=device, non_blocking=True)
        out["loudness_norm_mask"] = torch.from_numpy(self.loudness_norm_mask[idx_list].copy()).to(
            device=device, dtype=torch.bool, non_blocking=True
        )
        return out


def sync_teacher_shards_from_hf(
    hf_repo: str,
    hf_teachers_prefix: str,
    local_dir: str | Path,
) -> Path:
    """Download all `teacher_shard_*.npz` + `.json` from `hisamiii/eigenrhythm-cache/wave3_v2_teachers/`."""
    from huggingface_hub import HfApi, hf_hub_download

    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
    pat = re.compile(rf"^{re.escape(hf_teachers_prefix)}/teacher_shard_\d+\.(npz|json)$")
    matched = sorted(f for f in files if pat.match(f))
    if not matched:
        raise FileNotFoundError(f"No teacher shards found at {hf_repo}/{hf_teachers_prefix}")
    for fn in matched:
        hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=fn, local_dir=str(dst))
    return dst / hf_teachers_prefix


def sync_teacher_shards_multi_from_hf(
    hf_repo: str,
    hf_teachers_prefixes: Sequence[str],
    local_dir: str | Path,
) -> list[Path]:
    """Download `teacher_shard_*.npz` + `.json` from one or more HF teacher prefixes."""
    dirs: list[Path] = []
    seen: set[str] = set()
    for pref in hf_teachers_prefixes:
        p_norm = str(pref).strip("/")
        if not p_norm or p_norm in seen:
            continue
        seen.add(p_norm)
        dirs.append(sync_teacher_shards_from_hf(hf_repo, p_norm, local_dir))
    if not dirs:
        raise ValueError("hf_teachers_prefixes must contain at least one non-empty prefix")
    return dirs


def sync_stage2_pack_from_hf(
    hf_repo: str,
    stage2_pack_prefix: str,
    surgical_npz_hf_path: str,
    local_dir: str | Path,
) -> dict[str, Any]:
    """Download aligned Stage-2 audio tars, `bench_train_manifest.json`, `stage2_cf_targets.npz`, and surgical NPZ."""
    from huggingface_hub import HfApi, hf_hub_download

    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
    want = [
        f"{stage2_pack_prefix}/bench_train_manifest.json",
        f"{stage2_pack_prefix}/stage2_cf_targets.npz",
        surgical_npz_hf_path,
    ]
    tar_files = sorted(
        f for f in files if f.startswith(f"{stage2_pack_prefix}/bench_audio_") and f.endswith(".tar")
    )
    want.extend(tar_files)
    paths: dict[str, Path] = {}
    for fn in want:
        paths[fn] = Path(hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=fn, local_dir=str(dst)))
    return {
        "bench_manifest": paths[f"{stage2_pack_prefix}/bench_train_manifest.json"],
        "stage2_cf_targets": paths[f"{stage2_pack_prefix}/stage2_cf_targets.npz"],
        "surgical_npz": paths[surgical_npz_hf_path],
        "audio_tars": [paths[tf] for tf in tar_files],
    }


def validate_hf_ckpt_prefix(version: str | None, hf_ckpt_prefix: str | None) -> str:
    """Normalize and enforce symmetric HF checkpoint namespace isolation across `v2.1`, `v2.2`, and `v2.3`."""
    import posixpath

    ver = normalize_encoder_version(version)
    raw = str(hf_ckpt_prefix or "").strip()
    if not raw or "\\" in raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"Invalid hf_ckpt_prefix {hf_ckpt_prefix!r}: must be a clean POSIX path prefix")
    parts = [p for p in raw.strip("/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid hf_ckpt_prefix {hf_ckpt_prefix!r}: path traversal segments are forbidden")
    norm = posixpath.normpath("/".join(parts)).strip("/")
    if not norm or norm.startswith(".."):
        raise ValueError("hf_ckpt_prefix must be a non-empty path prefix")
    if ver == "v2.2" and (norm == "wave3_v2_checkpoints" or norm.startswith("wave3_v2_checkpoints/")):
        raise ValueError(
            "Namespace isolation violation: encoder v2.2 MUST NOT write to legacy 'wave3_v2_checkpoints' "
            f"(or subpath {norm!r}); use 'wave3_v22_checkpoints'."
        )
    if ver == "v2.3" and (
        norm == "wave3_v2_checkpoints"
        or norm.startswith("wave3_v2_checkpoints/")
        or norm == "wave3_v22_checkpoints"
        or norm.startswith("wave3_v22_checkpoints/")
        or norm == "wave3_v22_clean_checkpoints"
        or norm.startswith("wave3_v22_clean_checkpoints/")
        or norm == "wave4_v231_checkpoints"
        or norm.startswith("wave4_v231_checkpoints/")
    ):
        raise ValueError(
            "Namespace isolation violation: encoder v2.3 MUST NOT write to legacy 'wave3_v2_checkpoints', "
            f"'wave3_v22_checkpoints', 'wave3_v22_clean_checkpoints', or 'wave4_v231_checkpoints' (got {norm!r}); "
            "use 'wave4_v23_checkpoints'."
        )
    if ver == "v2.3.1" and (
        norm == "wave3_v2_checkpoints"
        or norm.startswith("wave3_v2_checkpoints/")
        or norm == "wave3_v22_checkpoints"
        or norm.startswith("wave3_v22_checkpoints/")
        or norm == "wave3_v22_clean_checkpoints"
        or norm.startswith("wave3_v22_clean_checkpoints/")
        or norm == "wave4_v23_checkpoints"
        or norm.startswith("wave4_v23_checkpoints/")
    ):
        raise ValueError(
            "Namespace isolation violation: encoder v2.3.1 MUST NOT write to legacy 'wave3_v2*', "
            f"or 'wave4_v23_checkpoints' (got {norm!r}); use 'wave4_v231_checkpoints'."
        )
    if ver == "v2.1" and (
        norm == "wave3_v22_checkpoints"
        or norm.startswith("wave3_v22_checkpoints/")
        or norm == "wave4_v23_checkpoints"
        or norm.startswith("wave4_v23_checkpoints/")
        or norm == "wave4_v231_checkpoints"
        or norm.startswith("wave4_v231_checkpoints/")
    ):
        raise ValueError(
            "Namespace isolation violation: encoder v2.1 MUST NOT write to v2.2/v2.3/v2.3.1 checkpoint namespaces "
            f"(got {norm!r}); use 'wave3_v2_checkpoints'."
        )
    return norm


def push_checkpoint_to_hf(
    ckpt_path: str | Path,
    hf_repo: str,
    hf_ckpt_prefix: str,
    *,
    version: str | None = None,
    remote_name: str | None = None,
) -> str:
    """Incrementally push a saved checkpoint to `<hf_repo>/<hf_ckpt_prefix>/<name>` with namespace guard."""
    from huggingface_hub import HfApi

    norm_prefix = (
        validate_hf_ckpt_prefix(version, hf_ckpt_prefix)
        if version is not None
        else str(hf_ckpt_prefix or "").strip().strip("/")
    )
    if not norm_prefix:
        raise ValueError("hf_ckpt_prefix must be non-empty")
    p = Path(ckpt_path)
    target_name = str(remote_name).strip() if remote_name else p.name
    remote = f"{norm_prefix}/{target_name}"
    api = HfApi()
    api.upload_file(path_or_fileobj=str(p), path_in_repo=remote, repo_id=hf_repo, repo_type="dataset")
    return remote


_STEP_CKPT_RE = re.compile(r"^(stage[12]_step_)(\d+)\.pt$")


def select_prunable_hf_step_ckpts(
    remote_paths: list[str],
    *,
    hf_ckpt_prefix: str,
    version: str | None = None,
    stage_prefix: str,
    keep_count: int,
    just_uploaded_remote: str | None = None,
) -> list[str]:
    """Pure fail-closed selector returning strictly older periodic step checkpoints to prune on HF.

    Safety invariants:
    - Re-validates `hf_ckpt_prefix` via `validate_hf_ckpt_prefix` when `version` is given.
    - Matches ONLY direct children `<norm_prefix>/<stage_prefix><digits>.pt` where
      `stage_prefix in ("stage1_step_", "stage2_step_")` (zero subdirectories, zero cross-prefix,
      zero cross-stage, NEVER `*_final.pt`, `*_best.pt`, `*.npz`, `*.json`).
    - Sorts strictly by integer step number ascending and keeps the newest `keep_count` checkpoints.
    - Defense-in-depth: NEVER returns `just_uploaded_remote`.
    """
    keep_n = int(keep_count)
    if keep_n <= 0:
        return []
    if stage_prefix not in ("stage1_step_", "stage2_step_"):
        return []
    norm_prefix = (
        validate_hf_ckpt_prefix(version, hf_ckpt_prefix)
        if version is not None
        else str(hf_ckpt_prefix or "").strip().strip("/")
    )
    if not norm_prefix:
        raise ValueError("hf_ckpt_prefix must be non-empty")

    prefix_slash = f"{norm_prefix}/"
    candidates: dict[str, int] = {}
    all_paths = list(remote_paths)
    if just_uploaded_remote:
        all_paths.append(str(just_uploaded_remote).lstrip("/"))

    for raw_p in all_paths:
        p = str(raw_p).lstrip("/")
        if not p.startswith(prefix_slash):
            continue
        rel = p[len(prefix_slash):]
        # Must be an immediate child file (never subdirectories)
        if not rel or "/" in rel:
            continue
        m = _STEP_CKPT_RE.match(rel)
        if not m or m.group(1) != stage_prefix:
            continue
        candidates[p] = int(m.group(2))

    if len(candidates) <= keep_n:
        return []
    ordered = sorted(candidates.items(), key=lambda kv: (kv[1], kv[0]))
    to_prune = [path for path, _step in ordered[:-keep_n]]
    if just_uploaded_remote:
        norm_just = str(just_uploaded_remote).lstrip("/")
        to_prune = [p for p in to_prune if p != norm_just]
    return to_prune


def prune_remote_hf_step_ckpts(
    *,
    hf_repo: str,
    hf_ckpt_prefix: str,
    just_uploaded_remote: str,
    keep_hf_step_ckpts: int,
    version: str | None = None,
    known_remote_paths: list[str] | None = None,
    purge_hf_lfs_history: bool = False,
    hf_api: Any | None = None,
    list_fn: Callable[[str, str], list[str]] | None = None,
    delete_fn: Callable[[str, str], Any] | None = None,
    purge_lfs_fn: Callable[[str, list[str]], int] | None = None,
) -> list[str]:
    """Prune strictly older periodic step checkpoints on HF after a newer step checkpoint upload succeeds.

    Uses `HfApi.delete_file(...)` by default to keep the active HF repo tree clean without rewriting
    git history. Because HF dataset repos are git-LFS repos, deleted files remain in git commit
    history and still count toward the 100 GB dataset quota unless `purge_hf_lfs_history=True` is
    explicitly enabled (which surgically purges ONLY the pruned step-ckpt LFS blobs via
    `list_lfs_files` + `permanently_delete_lfs_files(..., rewrite_history=True)`).

    Any remote list/delete/purge error is logged as a warning and never crashes training.
    """
    keep_n = int(keep_hf_step_ckpts)
    if keep_n <= 0:
        return []
    norm_prefix = (
        validate_hf_ckpt_prefix(version, hf_ckpt_prefix)
        if version is not None
        else str(hf_ckpt_prefix or "").strip().strip("/")
    )
    if not norm_prefix:
        raise ValueError("hf_ckpt_prefix must be non-empty")

    norm_just = str(just_uploaded_remote).lstrip("/")
    prefix_slash = f"{norm_prefix}/"
    if not norm_just.startswith(prefix_slash):
        return []
    rel_just = norm_just[len(prefix_slash):]
    if "/" in rel_just:
        return []
    m = _STEP_CKPT_RE.match(rel_just)
    if not m:
        return []
    stage_prefix = m.group(1)

    api = hf_api
    if api is None and (list_fn is None or delete_fn is None or (purge_hf_lfs_history and purge_lfs_fn is None)):
        from huggingface_hub import HfApi

        api = HfApi()

    remote_paths: list[str] = list(known_remote_paths or [])
    try:
        if list_fn is not None:
            listed = list_fn(hf_repo, norm_prefix)
            remote_paths.extend(str(x) for x in listed)
        elif api is not None:
            for entry in api.list_repo_tree(
                repo_id=hf_repo,
                path_in_repo=norm_prefix,
                recursive=False,
                repo_type="dataset",
            ):
                ep = getattr(entry, "path", None)
                if ep:
                    remote_paths.append(str(ep))
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "HF_REMOTE_PRUNE: failed to list %s/%s (falling back to session history): %s",
            hf_repo,
            norm_prefix,
            exc,
        )

    to_delete = select_prunable_hf_step_ckpts(
        remote_paths,
        hf_ckpt_prefix=norm_prefix,
        version=version,
        stage_prefix=stage_prefix,
        keep_count=keep_n,
        just_uploaded_remote=norm_just,
    )
    if not to_delete:
        return []

    deleted: list[str] = []
    for rp in to_delete:
        try:
            if delete_fn is not None:
                delete_fn(hf_repo, rp)
            else:
                api.delete_file(
                    path_in_repo=rp,
                    repo_id=hf_repo,
                    repo_type="dataset",
                    commit_message=f"prune old step ckpt {Path(rp).name} (keep last {keep_n})",
                )
            deleted.append(rp)
            log.info("HF_REMOTE_PRUNE deleted: %s", rp)
        except Exception as exc:  # noqa: BLE001
            log.warning("HF_REMOTE_PRUNE: failed to delete %s (continuing): %s", rp, exc)

    if deleted and purge_hf_lfs_history:
        # Defense-in-depth: re-verify every path passed to permanent LFS purge matches exact prefix + step regex
        safe_purge_set = {
            p
            for p in deleted
            if p.startswith(prefix_slash)
            and "/" not in p[len(prefix_slash):]
            and _STEP_CKPT_RE.match(p[len(prefix_slash):]) is not None
            and p != norm_just
        }
        if safe_purge_set:
            try:
                if purge_lfs_fn is not None:
                    n_purged = int(purge_lfs_fn(hf_repo, sorted(safe_purge_set)))
                else:
                    lfs_targets = [
                        lf
                        for lf in api.list_lfs_files(hf_repo, repo_type="dataset")
                        if str(getattr(lf, "filename", "")).lstrip("/") in safe_purge_set
                    ]
                    n_purged = len(lfs_targets)
                    if lfs_targets:
                        api.permanently_delete_lfs_files(
                            hf_repo,
                            lfs_targets,
                            rewrite_history=True,
                            repo_type="dataset",
                        )
                if n_purged > 0:
                    log.info("HF_REMOTE_PRUNE permanently purged %d LFS blob(s) to reclaim repo quota", n_purged)
            except Exception as exc:  # noqa: BLE001
                log.warning("HF_REMOTE_PRUNE: failed to purge LFS history blobs (continuing): %s", exc)

    return deleted


def prune_local_step_ckpts(
    src: str | Path,
    *,
    keep_local_step_ckpts: int,
    history: dict[str, list[Path]] | None = None,
) -> list[Path]:
    """Keep at most the newest `keep_local_step_ckpts` local step checkpoints for `src`'s stage prefix."""
    keep_n = int(keep_local_step_ckpts)
    if keep_n <= 0:
        return []
    p = Path(src)
    m = _STEP_CKPT_RE.match(p.name)
    if not m:
        return []
    stage_prefix = m.group(1)
    group_key = f"{p.parent}::{stage_prefix}"
    deleted: list[Path] = []
    if history is not None:
        hist = history.setdefault(group_key, [])
        if p not in hist:
            hist.append(p)
        while len(hist) > keep_n:
            old = hist.pop(0)
            try:
                if old.exists():
                    old.unlink()
                    deleted.append(old)
            except OSError as exc:
                log.warning("prune_local_step_ckpts: failed to prune old local ckpt %s: %s", old, exc)
        return deleted

    matches: list[tuple[int, Path]] = []
    if p.parent.is_dir():
        for cand in p.parent.iterdir():
            cm = _STEP_CKPT_RE.match(cand.name)
            if cm and cm.group(1) == stage_prefix and cand.is_file():
                matches.append((int(cm.group(2)), cand))
    matches.sort(key=lambda t: (t[0], t[1].name))
    for _step_num, old in matches[:-keep_n]:
        try:
            if old.exists():
                old.unlink()
                deleted.append(old)
        except OSError as exc:
            log.warning("prune_local_step_ckpts: failed to prune old local ckpt %s: %s", old, exc)
    return deleted


def _reload_and_validate_resume_whitener(
    resume_p: Path,
    extra_m: dict[str, Any],
    tcfg: TrainV2Config,
    work_d: Path,
    *,
    resolve_hf_fn: Callable[[str, str, Path], Path] | None = None,
) -> tuple[TeacherWhitener | TeacherZCAWhitener, Path]:
    """Fail-closed reload + config parity validation for the Stage-1 teacher whitener on resume.

    Search order:
      1. `resume_p.parent / wp_name` (resumed checkpoint's own directory first)
      2. Recorded `extra_m["teacher_whitener_path"]` (if set and distinct)
      3. `work_d / wp_name` (if distinct)
      4. Remote HF repo `<hf_ckpt_prefix>/<wp_name>` (never swallows download errors)
    """
    wp_raw = extra_m.get("teacher_whitener_path")
    wp_name = Path(str(wp_raw)).name if wp_raw else "stage1_teacher_whitener.npz"
    local_candidates: list[Path] = [resume_p.parent / wp_name]
    if wp_raw:
        rec_p = Path(str(wp_raw))
        if rec_p not in local_candidates:
            local_candidates.append(rec_p)
    work_p = work_d / wp_name
    if work_p not in local_candidates:
        local_candidates.append(work_p)

    resolved_p: Path | None = None
    for cand in local_candidates:
        if cand.is_file():
            resolved_p = cand
            break

    if resolved_p is None:
        fetch_fn = resolve_hf_fn or _resolve_resume_ckpt_path
        remote_spec = f"{tcfg.hf_ckpt_prefix}/{wp_name}"
        try:
            fetched = Path(fetch_fn(remote_spec, tcfg.hf_repo, work_d / "s1_resume_hf"))
        except Exception as exc:
            raise RuntimeError(
                f"Fail-closed Stage-1 resume abort: could not locate or download teacher whitener {wp_name!r} "
                f"(checked local={[str(c) for c in local_candidates]} and HF={remote_spec!r}). "
                f"Refusing to silently refit a mismatched whitener mid-run: {exc}"
            ) from exc
        if not fetched.is_file():
            raise FileNotFoundError(
                f"Fail-closed Stage-1 resume abort: resolved whitener path {fetched} does not exist "
                f"(checked local={[str(c) for c in local_candidates]} and HF={remote_spec!r})."
            )
        resolved_p = fetched

    with np.load(resolved_p, allow_pickle=False) as _zw:
        is_zca_file = "__meta_mode" in _zw.files
    if is_zca_file:
        loaded: TeacherWhitener | TeacherZCAWhitener = TeacherZCAWhitener.load(resolved_p)
    else:
        loaded = TeacherWhitener.load(
            resolved_p,
            drop_pc1=bool(extra_m.get("teacher_whitener_drop_pc1", tcfg.whitener_drop_pc1)),
        )

    if not loaded.stats:
        raise ValueError(f"Reloaded teacher whitener at {resolved_p} has empty stats")
    for k, st in loaded.stats.items():
        for sk, arr in st.items():
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Reloaded teacher whitener at {resolved_p} has non-finite values in {k}.{sk}")

    cfg_mode = str(tcfg.whitener_mode).lower()
    if isinstance(loaded, TeacherZCAWhitener):
        mismatches: list[str] = []
        if str(loaded.mode).lower() != cfg_mode:
            mismatches.append(f"mode={loaded.mode!r} != cfg {cfg_mode!r}")
        if bool(loaded.remove_loudness_pc) != bool(tcfg.whitener_remove_loudness_pc):
            mismatches.append(
                f"remove_loudness_pc={loaded.remove_loudness_pc} != cfg {bool(tcfg.whitener_remove_loudness_pc)}"
            )
        if bool(loaded.per_slot) != bool(tcfg.whitener_per_slot):
            mismatches.append(f"per_slot={loaded.per_slot} != cfg {bool(tcfg.whitener_per_slot)}")
        if bool(loaded.drop_pc1) != bool(tcfg.whitener_drop_pc1):
            mismatches.append(f"drop_pc1={loaded.drop_pc1} != cfg {bool(tcfg.whitener_drop_pc1)}")
        if str(loaded.mode).lower() == "zca":
            if not math.isclose(
                float(loaded.zca_eps_ratio), float(tcfg.whitener_zca_eps_ratio), rel_tol=1e-4, abs_tol=1e-7
            ):
                mismatches.append(
                    f"zca_eps_ratio={loaded.zca_eps_ratio} != cfg {float(tcfg.whitener_zca_eps_ratio)}"
                )
            if not math.isclose(
                float(loaded.zca_power), float(tcfg.whitener_zca_power), rel_tol=1e-4, abs_tol=1e-7
            ):
                mismatches.append(
                    f"zca_power={loaded.zca_power} != cfg {float(tcfg.whitener_zca_power)}"
                )
            expected_eps_map = (
                {"omar_*": float(tcfg.whitener_omar_zca_eps_ratio)}
                if tcfg.whitener_omar_zca_eps_ratio is not None
                else {}
            )
            if dict(getattr(loaded, "zca_eps_ratio_by_key", {}) or {}) != expected_eps_map:
                mismatches.append(
                    f"zca_eps_ratio_by_key={getattr(loaded, 'zca_eps_ratio_by_key', {})!r} != cfg {expected_eps_map!r}"
                )
        loaded_max_lw = getattr(loaded, "max_loud_w_norm", None)
        cfg_max_lw = getattr(tcfg, "whitener_max_loud_w_norm", None)
        if (loaded_max_lw is None) != (cfg_max_lw is None) or (
            loaded_max_lw is not None
            and cfg_max_lw is not None
            and not math.isclose(float(loaded_max_lw), float(cfg_max_lw), rel_tol=1e-4, abs_tol=1e-7)
        ):
            mismatches.append(f"max_loud_w_norm={loaded_max_lw!r} != cfg {cfg_max_lw!r}")
        if mismatches:
            raise ValueError(
                f"Stage-1 resume teacher whitener config mismatch ({resolved_p}): " + "; ".join(mismatches)
            )
    else:
        mismatches = []
        if cfg_mode != "pc1":
            mismatches.append(f"legacy TeacherWhitener (mode='pc1') != cfg mode={cfg_mode!r}")
        if bool(tcfg.whitener_remove_loudness_pc):
            mismatches.append("legacy TeacherWhitener has remove_loudness_pc=False != cfg True")
        if bool(tcfg.whitener_per_slot):
            mismatches.append("legacy TeacherWhitener has per_slot=False != cfg True")
        if bool(loaded.drop_pc1) != bool(tcfg.whitener_drop_pc1):
            mismatches.append(f"drop_pc1={loaded.drop_pc1} != cfg {bool(tcfg.whitener_drop_pc1)}")
        if mismatches:
            raise ValueError(
                f"Stage-1 resume teacher whitener config mismatch ({resolved_p}): " + "; ".join(mismatches)
            )

    return loaded, resolved_p


class AsyncHFCheckpointUploader:
    """Bounded background HF checkpoint uploader with atomic local staging & explicit error surfacing.

    Eliminates 10-12 min blocking HF upload stalls every `ckpt_every_steps` during TPU/GPU training:
    - Enforces `validate_hf_ckpt_prefix` synchronously on init & submit (fail-closed namespace guard).
    - Bounded backpressure (`max_in_flight=1` by default): at most `max_in_flight` uploads run
      concurrently; if a prior upload is still running when the next checkpoint arrives, `submit()`
      waits cleanly rather than piling up unbounded uploads or disk usage.
    - Atomic local staging snapshot (zero-copy `os.link` with `shutil.copy2` fallback) into a private
      staging directory so mutable targets (`stage2_best.pt`, `training_metrics.json`) can be safely
      overwritten by training while an older snapshot is uploading.
    - Explicit error surfacing: any background upload failure is captured and re-raised on the next
      `submit()`, `check_error()`, `wait()`, or `close(raise_on_error=True)`.
    - Bounded local & remote step-checkpoint cleanup: keeps at most `keep_local_step_ckpts` local
      and `keep_hf_step_ckpts` remote periodic step checkpoints (`stage{1|2}_step_*.pt`) per stage
      after each newer upload succeeds. Optional `purge_hf_lfs_history=True` also reclaims HF's
      100 GB dataset repo quota by permanently purging ONLY the pruned step-ckpt LFS blobs.
    """

    def __init__(
        self,
        *,
        hf_repo: str,
        hf_ckpt_prefix: str,
        version: str | None = None,
        staging_dir: str | Path | None = None,
        max_in_flight: int = 1,
        keep_local_step_ckpts: int = 2,
        keep_hf_step_ckpts: int = 2,
        purge_hf_lfs_history: bool = False,
        upload_fn: Callable[..., str] | None = None,
        hf_api: Any | None = None,
        list_fn: Callable[[str, str], list[str]] | None = None,
        delete_fn: Callable[[str, str], Any] | None = None,
        purge_lfs_fn: Callable[[str, list[str]], int] | None = None,
    ):
        self.hf_repo = str(hf_repo)
        self.version = version
        self.hf_ckpt_prefix = (
            validate_hf_ckpt_prefix(version, hf_ckpt_prefix)
            if version is not None
            else str(hf_ckpt_prefix or "").strip().strip("/")
        )
        if not self.hf_ckpt_prefix:
            raise ValueError("hf_ckpt_prefix must be non-empty")
        self.max_in_flight = max(1, int(max_in_flight))
        self.keep_local_step_ckpts = max(0, int(keep_local_step_ckpts))
        self.keep_hf_step_ckpts = max(0, int(keep_hf_step_ckpts))
        self.purge_hf_lfs_history = bool(purge_hf_lfs_history)
        self._staging_dir = Path(staging_dir) if staging_dir is not None else None
        self._custom_upload_fn = upload_fn is not None
        self._upload_fn = upload_fn or push_checkpoint_to_hf
        self._hf_api = hf_api
        self._list_fn = list_fn
        self._delete_fn = delete_fn
        self._purge_lfs_fn = purge_lfs_fn

        self._sem = threading.Semaphore(self.max_in_flight)
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._error: BaseException | None = None
        self._error_remote: str | None = None
        self._closed = False
        self._seq = 0
        self._completed: list[str] = []
        self._pruned_remote: list[str] = []
        self._step_ckpts_by_prefix: dict[str, list[Path]] = {}
        self._remote_step_ckpts_by_stage: dict[str, list[str]] = {}
        self._logged_lfs_quota_hint = False
        self._worker = threading.Thread(
            target=self._run_loop,
            name="async-hf-ckpt-uploader",
            daemon=True,
        )
        self._worker.start()

    def _stage_file(self, src: Path, seq: int) -> Path:
        st_dir = self._staging_dir if self._staging_dir is not None else (src.parent / ".hf_upload_staging")
        st_dir.mkdir(parents=True, exist_ok=True)
        staged = st_dir / f"{seq:06d}_{os.getpid()}_{src.name}"
        try:
            os.link(src, staged)
        except OSError:
            shutil.copy2(src, staged)
        return staged

    def _prune_local_step_ckpts(self, src: Path) -> None:
        if self.keep_local_step_ckpts <= 0:
            return
        with self._lock:
            prune_local_step_ckpts(
                src,
                keep_local_step_ckpts=self.keep_local_step_ckpts,
                history=self._step_ckpts_by_prefix,
            )

    def _prune_remote_step_ckpts(self, uploaded_remote: str) -> None:
        if self.keep_hf_step_ckpts <= 0:
            return
        # Safety: if a test injected a custom upload_fn without remote mocks, never hit real HfApi()
        if (
            self._custom_upload_fn
            and self._hf_api is None
            and self._delete_fn is None
            and self._list_fn is None
        ):
            return
        norm_remote = str(uploaded_remote).lstrip("/")
        prefix_slash = f"{self.hf_ckpt_prefix}/"
        if not norm_remote.startswith(prefix_slash):
            return
        rel = norm_remote[len(prefix_slash):]
        if "/" in rel:
            return
        m = _STEP_CKPT_RE.match(rel)
        if not m:
            return
        stage_prefix = m.group(1)
        with self._lock:
            hist = self._remote_step_ckpts_by_stage.setdefault(stage_prefix, [])
            if norm_remote not in hist:
                hist.append(norm_remote)
            known = list(hist)

        deleted = prune_remote_hf_step_ckpts(
            hf_repo=self.hf_repo,
            hf_ckpt_prefix=self.hf_ckpt_prefix,
            just_uploaded_remote=norm_remote,
            keep_hf_step_ckpts=self.keep_hf_step_ckpts,
            version=self.version,
            known_remote_paths=known,
            purge_hf_lfs_history=self.purge_hf_lfs_history,
            hf_api=self._hf_api,
            list_fn=self._list_fn,
            delete_fn=self._delete_fn,
            purge_lfs_fn=self._purge_lfs_fn,
        )
        if deleted:
            with self._lock:
                self._pruned_remote.extend(deleted)
                del_set = set(deleted)
                self._remote_step_ckpts_by_stage[stage_prefix] = [
                    p for p in self._remote_step_ckpts_by_stage.get(stage_prefix, []) if p not in del_set
                ]
                should_hint = (not self.purge_hf_lfs_history) and (not self._logged_lfs_quota_hint)
                if should_hint:
                    self._logged_lfs_quota_hint = True
            if should_hint:
                log.info(
                    "HF_REMOTE_PRUNE note: deleted old step ckpts from active tree; pass "
                    "--purge-hf-lfs-history to also purge their LFS history blobs toward HF's 100 GB quota."
                )

    def _run_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            staged_path: Path = item["staged_path"]
            src_path: Path = item["src_path"]
            remote_name: str = item["remote_name"]
            is_step_ckpt: bool = bool(item["is_step_ckpt"])
            try:
                t0 = time.perf_counter()
                remote = self._upload_fn(
                    staged_path,
                    self.hf_repo,
                    self.hf_ckpt_prefix,
                    version=self.version,
                    remote_name=remote_name,
                )
                dt = time.perf_counter() - t0
                with self._lock:
                    self._completed.append(str(remote))
                log.info("HF_ASYNC_PUSH done: %s (%.1fs)", remote, dt)
                if is_step_ckpt:
                    self._prune_local_step_ckpts(src_path)
                    self._prune_remote_step_ckpts(str(remote))
            except BaseException as exc:  # noqa: BLE001
                log.error("HF_ASYNC_PUSH FAILED for %s: %s", remote_name, exc)
                with self._lock:
                    if self._error is None:
                        self._error = exc
                        self._error_remote = remote_name
            finally:
                try:
                    if staged_path.exists():
                        staged_path.unlink()
                except OSError:
                    pass
                self._sem.release()
                self._queue.task_done()

    def check_error(self) -> None:
        """Raise immediately if any prior background upload failed."""
        with self._lock:
            err = self._error
            rem = self._error_remote
        if err is not None:
            raise RuntimeError(f"Async HF checkpoint upload failed for {rem!r}: {err}") from err

    def submit(
        self,
        ckpt_path: str | Path,
        *,
        remote_name: str | None = None,
        is_step_ckpt: bool = False,
    ) -> str:
        """Stage `ckpt_path` atomically and enqueue for background upload (with bounded backpressure)."""
        if self._closed:
            raise RuntimeError("Cannot submit to a closed AsyncHFCheckpointUploader")
        self.check_error()
        src = Path(ckpt_path)
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist for async HF push: {src}")
        target_name = str(remote_name).strip() if remote_name else src.name
        # Acquire backpressure slot BEFORE staging so disk staging stays bounded to max_in_flight
        self._sem.acquire()
        try:
            self.check_error()
            with self._lock:
                self._seq += 1
                seq = self._seq
            staged = self._stage_file(src, seq)
        except BaseException:
            self._sem.release()
            raise
        self._queue.put(
            {
                "src_path": src,
                "staged_path": staged,
                "remote_name": target_name,
                "is_step_ckpt": bool(is_step_ckpt),
            }
        )
        return f"{self.hf_ckpt_prefix}/{target_name}"

    def wait(self, *, raise_on_error: bool = True) -> list[str]:
        """Block until all currently queued uploads finish, optionally surfacing any error."""
        self._queue.join()
        if raise_on_error:
            self.check_error()
        with self._lock:
            return list(self._completed)

    def _cleanup_staging_dir(self, *, force_files: bool = False) -> None:
        if self._staging_dir is None or not self._staging_dir.is_dir():
            return
        if force_files:
            for p in list(self._staging_dir.iterdir()):
                try:
                    if p.is_file() or p.is_symlink():
                        p.unlink()
                except OSError:
                    pass
        try:
            self._staging_dir.rmdir()
        except OSError:
            pass

    def close(self, *, raise_on_error: bool = True, drain: bool = True) -> list[str]:
        """Drain or cancel queued uploads, join the worker thread, clean up staging dir, and check errors."""
        if not self._closed:
            self._closed = True
            if not drain:
                while True:
                    try:
                        pending = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if pending is not None:
                        staged_p = pending.get("staged_path")
                        if staged_p is not None:
                            try:
                                Path(staged_p).unlink(missing_ok=True)
                            except OSError:
                                pass
                        self._sem.release()
                    self._queue.task_done()
            self._queue.put(None)
            if drain:
                try:
                    self._queue.join()
                finally:
                    self._worker.join(timeout=30.0)
            else:
                self._worker.join(timeout=5.0)
            self._cleanup_staging_dir(force_files=not self._worker.is_alive())
        if raise_on_error:
            self.check_error()
        with self._lock:
            return list(self._completed)

    def __enter__(self) -> AsyncHFCheckpointUploader:
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        # Don't mask an active training exception, but always clean up staging dir and drain cleanly
        if exc_type is not None:
            try:
                self.close(raise_on_error=False, drain=(not issubclass(exc_type, KeyboardInterrupt)))
            except BaseException as close_exc:  # noqa: BLE001
                log.warning("AsyncHFCheckpointUploader.close() failed during exception cleanup: %s", close_exc)
        else:
            self.close(raise_on_error=True, drain=True)


# ---------------------------------------------------------------------------
# 5. Mandatory 30-Second Pre-Flight Gate (Fail-Closed BEFORE Training)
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
    strict_collapsed: bool = True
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
    resume_step_fn: Callable[[], dict[str, float]] | None = None,
    batch_size: int,
    seq_len: int,
    stage: str = "stage1",
    gpu_name: str = "CPU",
    use_fp8: bool = False,
    preflight_cfg: PreflightConfig | None = None,
    union_rows: list[dict[str, Any]] | None = None,
    blocklist_paths: list[str | Path] | None = None,
    report_path: str | Path | None = None,
    post_bwd_step: CompiledPostBackwardStep | None = None,
    single_graph_step: CompiledSingleGraphStage1Step | None = None,
) -> dict[str, Any]:
    """Mandatory pre-flight MFU + NaN + checkpoint-resume + zero-leakage gate (fail-closed)."""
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

        # ---- Check 1: Zero-leakage eval overlap (fail-closed when verify_zero_leakage=True!) ----
        if pfc.verify_zero_leakage:
            if union_rows is None or not blocklist_paths:
                msg = "verify_zero_leakage=True requires non-empty union_rows and blocklist_paths"
                report["checks"]["zero_leakage"] = {"passed": False, "error": msg}
                failures.append(f"zero_leakage_failed: {msg}")
            else:
                try:
                    leak_res = assert_zero_eval_overlap(
                        union_rows, list(blocklist_paths), strict_collapsed=pfc.strict_collapsed
                    )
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
        if post_bwd_step is not None:
            post_bwd_step.clear_param_grads()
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

        # ---- Check 3: Deterministic Checkpoint Save / Resume Exactness ----
        if pfc.verify_checkpoint_resume:
            check3_fn = resume_step_fn if resume_step_fn is not None else step_fn
            mid_ckpt = Path(td) / "mid_resume.pt"
            if post_bwd_step is not None:
                post_bwd_step.sync_optimizer_state_steps()
            save_v2_checkpoint(
                mid_ckpt,
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                step=int(pfc.warmup_steps),
                stage=stage,
            )
            # Clone on CPU to avoid a +0.9 GiB TPU HBM spike during Check 3!
            saved_params = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
            m_direct = check3_fn()
            load_v2_checkpoint(
                mid_ckpt,
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                restore_rng=True,
                map_location=next(raw_model.parameters()).device,
            )
            optimizer.zero_grad(set_to_none=True)
            if post_bwd_step is not None:
                post_bwd_step.reset()
            if single_graph_step is not None:
                single_graph_step.rebind()
            max_param_diff = max(
                float((v.detach().cpu().float() - saved_params[k].float()).abs().max().item())
                for k, v in raw_model.state_dict().items()
                if v.is_floating_point()
            )
            del saved_params
            m_resumed = check3_fn()
            optimizer.zero_grad(set_to_none=True)
            if post_bwd_step is not None:
                post_bwd_step.clear_param_grads()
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

        # ---- Check 4: Sustained MFU % Gate (supports zero-sync `_loss_tensor` steps on CUDA, TPU & XLA!) ----
        param_dev = next(raw_model.parameters()).device
        is_cuda_model = torch.cuda.is_available() and param_dev.type == "cuda"
        is_tpu_model = param_dev.type == "tpu"
        is_xla_model = param_dev.type == "xla"
        if is_cuda_model or is_tpu_model or is_xla_model:
            # Warm up the post-health fused zero-sync compiled graph before starting the MFU timer
            _ = step_fn()
            _ = step_fn()
        if is_cuda_model:
            torch.cuda.synchronize()
        elif is_tpu_model:
            tpu_sync(wait=True)
        elif is_xla_model:
            xla_sync(wait=True)
        t0 = time.perf_counter()
        n_steps = 0
        loss_accum_t: torch.Tensor | None = None
        while True:
            m = step_fn()
            if "loss_total" in m:
                if not np.isfinite(float(m["loss_total"])):
                    failures.append("nan_during_mfu_benchmark")
                    break
            elif "_loss_tensor" in m and isinstance(m["_loss_tensor"], torch.Tensor):
                lt_t = m["_loss_tensor"]
                loss_accum_t = lt_t if loss_accum_t is None else (loss_accum_t + lt_t)
            else:
                failures.append("nan_during_mfu_benchmark")
                break
            n_steps += 1
            # Only synchronize once we have hit min_measured_steps (or periodically every 4 steps)
            if n_steps >= int(pfc.min_measured_steps):
                if is_cuda_model:
                    torch.cuda.synchronize()
                elif is_tpu_model:
                    tpu_sync(wait=True)
                elif is_xla_model:
                    xla_sync(wait=True)
                if (time.perf_counter() - t0) >= float(pfc.preflight_seconds):
                    break

        if is_cuda_model:
            torch.cuda.synchronize()
        elif is_tpu_model:
            tpu_sync(wait=True)
        elif is_xla_model:
            xla_sync(wait=True)
        if loss_accum_t is not None and not bool(torch.isfinite(loss_accum_t).item()):
            failures.append("nan_during_mfu_benchmark")

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        step_flops = estimate_encoder_v2_base_step_flops(
            raw_model.cfg,
            batch_size=batch_size,
            seq_len=seq_len,
            active_drop_ratio=raw_model.drop_ratio,
            stage=stage,
            include_grad_checkpoint_recompute=False,
        )
        step_hw_flops = estimate_encoder_v2_base_step_flops(
            raw_model.cfg,
            batch_size=batch_size,
            seq_len=seq_len,
            active_drop_ratio=raw_model.drop_ratio,
            stage=stage,
            include_grad_checkpoint_recompute=True,
        )
        step_recompute_flops = max(0.0, step_hw_flops - step_flops)
        achieved_tflops = (float(n_steps) * step_flops) / (elapsed_s * 1e12)
        achieved_hw_tflops = (float(n_steps) * step_hw_flops) / (elapsed_s * 1e12)
        peak_tflops = (
            float(pfc.peak_tflops_override)
            if pfc.peak_tflops_override is not None
            else get_gpu_peak_tflops(gpu_name, use_fp8=use_fp8)
        )
        measured_mfu_pct = 100.0 * achieved_tflops / max(peak_tflops, 1e-9)
        measured_hw_mfu_pct = 100.0 * achieved_hw_tflops / max(peak_tflops, 1e-9)
        mfu_ok = measured_mfu_pct >= float(pfc.min_mfu_pct)
        report["checks"]["mfu_gate"] = {
            "passed": mfu_ok,
            "steps_measured": n_steps,
            "elapsed_s": round(elapsed_s, 4),
            "ms_per_step": round(1000.0 * elapsed_s / max(1, n_steps), 2),
            "samples_per_s": round(float(batch_size) * float(n_steps) / elapsed_s, 2),
            "step_tflops_est": round(step_flops / 1e12, 6),
            "step_recompute_tflops_est": round(step_recompute_flops / 1e12, 6),
            "step_hw_tflops_est": round(step_hw_flops / 1e12, 6),
            "achieved_tflops": round(achieved_tflops, 4),
            "achieved_hw_tflops": round(achieved_hw_tflops, 4),
            "peak_tflops": round(peak_tflops, 4),
            "measured_mfu_pct": round(measured_mfu_pct, 3),
            "measured_hw_mfu_pct": round(measured_hw_mfu_pct, 3),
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
        optimizer.zero_grad(set_to_none=True)
        if post_bwd_step is not None:
            post_bwd_step.reset()
        if single_graph_step is not None:
            single_graph_step.rebind()
        if is_tpu_model:
            gc.collect()
            accel_ec = getattr(getattr(torch, "accelerator", None), "empty_cache", None)
            if callable(accel_ec):
                accel_ec()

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
# 6. End-to-End Stage-1 & Non-Forgetting Stage-2 Production Driver
# ---------------------------------------------------------------------------


@dataclass
class TrainV2Config:
    version: str = "v2.1"  # "v2.1" | "v2.2" | "v2.3"
    stage: str = "both"  # "stage1" | "stage2" | "both"
    work_dir: str = "/content/w3_train_work"
    shared_cache_dir: str | None = None  # optional shared cache root for s1/s2_frontend_mmap, teachers_hf, stage2_hf, meta_cache
    shm_opus_dir: str = "/dev/shm/eigenrhythm_w3_opus"
    audio_cache_mode: str = "auto"  # "auto" | "tar_index" | "pcm_mmap"
    ram_slab_mode: str = "auto"  # "auto" | "on" | "off" (rolling RAM slabs over DiskFrontendMmapCache)
    ram_slab_k: int = 6
    ram_slab_active: int = 3
    ram_slab_swap_steps: int = 1000
    ram_slab_block_size: int = 256
    grad_checkpoint: bool = False
    grad_checkpoint_every: int = 1
    mxu_align_tokens: int = 0
    mxu_align_tokens_explicit: bool = False
    num_workers: int = 8
    prefetch_factor: int = 4
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_teachers_prefix: str = "wave3_v2_teachers"
    hf_ckpt_prefix: str | None = None
    stage2_pack_prefix: str = "phase7_v12/local_pack"
    surgical_npz_hf_path: str = "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
    wave3_pack_manifest: str = "wave3_pack/wave3_audio_manifest.jsonl"
    audio_clean_mask_json: str = "wave3_hygiene/wave3_audio_clean_mask.json"
    vocal_boost_manifest: str = "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl"
    blocklist_paths: tuple[str, ...] = (
        "wave3_pack/wave3_blocklist.json",
        "wave3_vocal_boost/wave3_vocal_boost_blocklist.json",
    )
    # Optional Wave-4 / extra pack combination (Stage-1 union + teachers + hardened blocklists)
    extra_pack_manifests: tuple[str, ...] = ()
    extra_pack_names: tuple[str, ...] = ()
    extra_audio_prefixes: tuple[str, ...] = ()
    extra_teachers_prefixes: tuple[str, ...] = ()
    extra_blocklist_paths: tuple[str, ...] = ()
    # Modular `#580` architecture hooks (promoted winner: `hybrid_diffv2_drop60_qknorm`)
    model_preset: str | None = None  # None/"base" | "25m" | "125m" | "250m"
    arch_preset: str | None = None  # None | "v2.1-base" | "v2.2-base" | "v2.3-w4-wide"
    use_qk_norm: bool = True
    drop_ratio: float = 0.60
    use_block_attnres: bool = False
    loop_upper_repeats: int = 1
    # High-MFU training knobs
    device: str = "auto"  # "auto" | "cuda" | "xla" | "cpu"
    tpu: str | None = None  # optional accelerator hint (e.g. "V6E1" | "V5E1")
    batch_size: int | None = 256
    grad_accum: int | None = None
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
    compile_mode: str = "default"
    attn_impl: str = "auto"  # "auto" (TPU diff_fused_math when T<=192, SDPA elsewhere) | "sdpa" | "diff_fused_math"
    attn_impl_explicit: bool = False
    fused_layer_weighting: bool = True
    compiled_post_bwd: bool = True
    exclude_cf_in_stage1: bool = True
    use_fp8: bool = False
    use_mastering_aug: bool = True
    # Zero-leakage Stage-1 train/val split, scaling subsampling & TeacherWhitener
    val_frac: float = 0.02
    data_fraction: float = 1.0
    max_train_tracks: int | None = None
    use_teacher_whitener: bool = True
    whitener_drop_pc1: bool = True
    # ---- `v2.2` (`#596`) knobs (all default to v2.1 legacy values!) ----
    whitener_mode: str = "pc1"  # "pc1" (v2.1) | "zca" (v2.2 all-4 teachers)
    whitener_remove_loudness_pc: bool = False
    whitener_use_loudness_norm_mask: bool = True
    whitener_zca_eps_ratio: float = 0.05
    whitener_omar_zca_eps_ratio: float | None = None
    whitener_zca_power: float = 0.5
    whitener_max_loud_w_norm: float | None = None
    whitener_per_slot: bool = False  # False for v2.1/v2.2 compat; True fits per-slot stats for Wave 4
    # ---- `v2.3.1` Stage-1 distillation upgrades (all default to legacy v2.3 values!) ----
    stage1_w_mulan: float | None = None
    stage1_w_clap2: float | None = None
    stage1_min_eff_weight_mulan: float | None = None
    stage1_min_eff_weight_clap2: float | None = None
    stage1_log_var_hi_mulan: float | None = None
    stage1_log_var_hi_clap2: float | None = None
    stage1_rel_cos_weight: float = 0.0
    stage1_rel_cos_loss_type: str = "mse"
    wave4_upsample_factor: float = 1.0
    # ---- `#626` Stage-1 geometry polish + 960-d clap2_l head + 2-chunk paired sampling (default off/0.0!) ----
    use_clap2_l_head: bool | None = None
    clap2_l_dim: int = 960
    clap2_l_sidecar_dirs: tuple[str, ...] = ()
    require_full_clap2_l_coverage: bool = False
    stage1_w_clap2_l: float = 0.0
    stage1_min_eff_weight_clap2_l: float | None = None
    stage1_log_var_hi_clap2_l: float | None = None
    stage1_koleo_weight: float = 0.0
    stage1_koleo_heads: tuple[str, ...] = ("mulan", "clap2", "clap2_l", "mert")
    stage1_rel_kl_weight: float = 0.0
    stage1_rel_kl_temp: float = 0.1
    stage1_cross_head_cov_weight: float = 0.0
    stage1_vicreg_var_weight: float = 0.0
    stage1_vicreg_var_gamma: float = 1.0
    stage1_chunks_per_track: int = 1
    stage1_chunk_consistency_weight: float = 0.0
    stage1_chunk_consistency_heads: tuple[str, ...] = ("mulan", "clap2", "clap2_l")
    init_from_stage1: str | None = None
    init_from_stage1_use_ema: bool = True
    new_head_lr_mult: float = 1.0
    warmstart_freeze_trunk_steps: int = 0
    # ---- `v2.3.1` Stage-2 scaled CF & hybrid loss upgrades (all default to legacy v2.3 values!) ----
    cf_dim: int | None = None
    mrl_dims: tuple[int, ...] | None = None
    svd_dim: int | None = None
    use_acoustic_cf_residual: bool | None = None
    stage2_siglip_weight: float = 1.0
    stage2_sym_infonce_weight: float = 0.0
    stage2_min_logit_scale: float = 1.0
    stage2_max_logit_scale: float = 40.0
    stage2_init_logit_scale: float = 10.0
    stage2_geo_anchor_weight: float = 0.0
    stage2_svd_weight: float = 0.25
    dispersive_weight: float = 0.03
    mulan_dispersive_weight: float = 0.0
    clap2_dispersive_weight: float = 0.0
    acoustic_mrl_weight: float = 1.5
    acoustic_mrl_dispersive_weight: float = 0.0
    loudness_jitter_db: float = 6.0
    eq_tilt_db: float = 2.5
    tail_mono_fold_prob: float = 0.0
    tail_spec_aug: bool = False
    tail_drop_ratio: float = 0.0
    stage2_init_from_ema: bool = True
    stage2_batch_size: int | None = None
    stage2_use_frozen_cache: bool = False
    stage2_cache_storage: str = "auto"  # "auto" | "cuda" | "cpu" | "mmap"
    stage2_cache_max_vram_gb: float = 16.0
    stage2_cache_max_ram_gb: float = 24.0
    stage2_lr_schedule: str = "wsd"  # "wsd" (v2.1) | "cosine" (v2.2)
    stage2_ema_decay: float = 0.0  # 0.0 (disabled in v2.1) | 0.999 (CF-only EMA in v2.2)
    stage2_val_use_ema: bool = True
    stage2_val_frac: float = 0.0  # 0.0 (v2.1) | 0.08 (disjoint held-out CF val in v2.2)
    stage2_val_every_steps: int = 1000
    stage2_source_weights: dict[int, float] | None = None
    stage2_track_debias_alpha: float = 0.5
    stage2_exclude_same_artist_pos: bool = True
    stage2_artist_pair_prob: float = 0.0
    stage2_artist_source_weights: dict[int, float] | None = None
    stage2_hard_neg_weight: float = 2.5
    stage2_falcon_thresh: float = 0.55
    stage2_falcon_z_thresh: float | None = 2.5
    # ---- `#621` Stage-2 unfrozen top-trunk + Stage-1 EMA anchor + teacher-hard negs + wide pairs ----
    stage2_unfreeze_blocks: int = 0
    stage2_lr_decay: float = 0.85
    stage2_trunk_lr: float | None = None
    stage2_anchor_weight: float = 0.0
    stage2_hard_neg_k: int = 0
    stage2_hard_neg_temp: float = 0.07
    hard_neg_exclude_same_artist: bool = True
    stage2_hard_neg_path: str | None = None
    stage2_pairs_path: str | None = None
    stage2_pair_pop_temp: float = 0.75
    # Pre-flight hard gate
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 40.0
    # Checkpointing & HF sync
    ckpt_every_steps: int = 1000
    push_checkpoints_to_hf: bool = True
    push_stage1_ckpt_to_hf: bool = True
    async_hf_push: bool = True
    keep_local_step_ckpts: int = 2
    keep_hf_step_ckpts: int = 2
    purge_hf_lfs_history: bool = False
    resume_from: str | None = None
    warm_start_from: str | None = None
    warm_start_reset_heads: bool = True
    preflight_only: bool = False
    seed: int = 7

    def __post_init__(self) -> None:
        self.version = normalize_encoder_version(self.version)
        if self.arch_preset is not None:
            ap = str(self.arch_preset).strip().lower() or None
            self.arch_preset = ap
            if ap in ("v2.3-w4-wide", "v2.3.1-w4-wide", "v2.3.1-polish") and self.version == "v2.1":
                raise ValueError(
                    f"Incompatible config: --version v2.1 cannot be combined with --arch-preset {ap} "
                    "(v2.1 disables ZCA whitening, loudness PC removal, and v2.2+ input aug). "
                    "Omit --version or pass --version v2.3 / v2.3.1 (or v2.2)."
                )
            if ap == "v2.2-base" and self.version != "v2.2":
                raise ValueError(
                    f"Incompatible config: --version {self.version} cannot be combined with --arch-preset v2.2-base. "
                    "Omit --version or pass --version v2.2."
                )
            if ap == "v2.1-base" and self.version != "v2.1":
                raise ValueError(
                    f"Incompatible config: --version {self.version} cannot be combined with --arch-preset v2.1-base. "
                    "Omit --version or pass --version v2.1."
                )
        if self.hf_ckpt_prefix is None:
            if self.arch_preset == "v2.3.1-polish":
                self.hf_ckpt_prefix = "wave4_v231_polish_checkpoints"
            elif self.version == "v2.3.1" or self.arch_preset == "v2.3.1-w4-wide":
                self.hf_ckpt_prefix = "wave4_v231_checkpoints"
            elif self.version == "v2.3" or self.arch_preset == "v2.3-w4-wide":
                self.hf_ckpt_prefix = "wave4_v23_checkpoints"
            elif self.version == "v2.2":
                self.hf_ckpt_prefix = "wave3_v22_checkpoints"
            else:
                self.hf_ckpt_prefix = "wave3_v2_checkpoints"
        self.hf_ckpt_prefix = validate_hf_ckpt_prefix(self.version, self.hf_ckpt_prefix)
        if self.batch_size is not None and int(self.batch_size) <= 0:
            self.batch_size = None
        if self.stage2_batch_size is not None and int(self.stage2_batch_size) <= 0:
            self.stage2_batch_size = None
        if self.grad_accum is not None and int(self.grad_accum) <= 0:
            self.grad_accum = None
        self.device = (self.device or "auto").strip().lower()
        if self.device not in ("auto", "cuda", "xla", "tpu", "cpu"):
            raise ValueError(f"Unsupported device {self.device!r}; expected 'auto', 'cuda', 'tpu', 'xla', or 'cpu'")
        if self.tpu is not None:
            self.tpu = str(self.tpu).strip().upper() or None
            if self.tpu is not None and self.device == "auto":
                self.device = "tpu"
        if int(self.stage2_unfreeze_blocks) < -1:
            raise ValueError(f"stage2_unfreeze_blocks must be >= -1, got {self.stage2_unfreeze_blocks}")
        if not (0.0 < float(self.stage2_lr_decay) <= 1.0):
            raise ValueError(f"stage2_lr_decay must be in (0.0, 1.0], got {self.stage2_lr_decay}")
        if self.stage2_trunk_lr is not None and float(self.stage2_trunk_lr) <= 0.0:
            raise ValueError(f"stage2_trunk_lr must be > 0, got {self.stage2_trunk_lr}")
        if float(self.stage2_anchor_weight) < 0.0:
            raise ValueError(f"stage2_anchor_weight must be >= 0.0, got {self.stage2_anchor_weight}")
        if int(self.stage2_hard_neg_k) < 0:
            raise ValueError(f"stage2_hard_neg_k must be >= 0, got {self.stage2_hard_neg_k}")
        if float(self.stage2_hard_neg_temp) <= 0.0:
            raise ValueError(f"stage2_hard_neg_temp must be > 0.0, got {self.stage2_hard_neg_temp}")
        if not (0.0 <= float(self.stage2_pair_pop_temp) <= 1.0):
            raise ValueError(f"stage2_pair_pop_temp must be in [0.0, 1.0], got {self.stage2_pair_pop_temp}")
        if float(self.wave4_upsample_factor) < 1.0 or not math.isfinite(float(self.wave4_upsample_factor)):
            raise ValueError(f"wave4_upsample_factor must be finite and >= 1.0, got {self.wave4_upsample_factor}")
        if float(self.stage1_rel_cos_weight) < 0.0 or not math.isfinite(float(self.stage1_rel_cos_weight)):
            raise ValueError(f"stage1_rel_cos_weight must be finite and >= 0.0, got {self.stage1_rel_cos_weight}")
        if int(self.stage1_chunks_per_track) not in (1, 2):
            raise ValueError(f"stage1_chunks_per_track must be 1 or 2, got {self.stage1_chunks_per_track}")
        if self.resume_from and self.init_from_stage1:
            raise ValueError("Cannot combine --resume-from and --init-from-stage1 simultaneously")
        if not math.isfinite(float(self.new_head_lr_mult)) or float(self.new_head_lr_mult) <= 0.0:
            raise ValueError(f"new_head_lr_mult must be finite and > 0.0, got {self.new_head_lr_mult}")
        if int(self.warmstart_freeze_trunk_steps) < 0:
            raise ValueError(f"warmstart_freeze_trunk_steps must be >= 0, got {self.warmstart_freeze_trunk_steps}")
        for _w_attr in (
            "stage1_w_clap2_l",
            "stage1_koleo_weight",
            "stage1_rel_kl_weight",
            "stage1_cross_head_cov_weight",
            "stage1_vicreg_var_weight",
            "stage1_chunk_consistency_weight",
        ):
            _wv = float(getattr(self, _w_attr))
            if not math.isfinite(_wv) or _wv < 0.0:
                raise ValueError(f"{_w_attr} must be finite and >= 0.0, got {_wv}")
        if not math.isfinite(float(self.stage1_rel_kl_temp)) or float(self.stage1_rel_kl_temp) <= 0.0:
            raise ValueError(f"stage1_rel_kl_temp must be finite and > 0.0, got {self.stage1_rel_kl_temp}")
        if not math.isfinite(float(self.stage1_vicreg_var_gamma)) or float(self.stage1_vicreg_var_gamma) <= 0.0:
            raise ValueError(f"stage1_vicreg_var_gamma must be finite and > 0.0, got {self.stage1_vicreg_var_gamma}")
        if float(self.stage2_siglip_weight) < 0.0 or float(self.stage2_sym_infonce_weight) < 0.0:
            raise ValueError("stage2_siglip_weight and stage2_sym_infonce_weight must be >= 0.0")
        if float(self.stage2_min_logit_scale) <= 0.0 or float(self.stage2_max_logit_scale) < float(self.stage2_min_logit_scale):
            raise ValueError(
                f"Invalid Stage-2 logit_scale bounds: [{self.stage2_min_logit_scale}, {self.stage2_max_logit_scale}]"
            )
        if float(self.stage2_geo_anchor_weight) < 0.0 or float(self.stage2_svd_weight) < 0.0:
            raise ValueError("stage2_geo_anchor_weight and stage2_svd_weight must be >= 0.0")
        if self.whitener_omar_zca_eps_ratio is not None and float(self.whitener_omar_zca_eps_ratio) <= 0.0:
            raise ValueError(f"whitener_omar_zca_eps_ratio must be > 0.0, got {self.whitener_omar_zca_eps_ratio}")
        if self.whitener_max_loud_w_norm is not None and float(self.whitener_max_loud_w_norm) <= 0.0:
            raise ValueError(f"whitener_max_loud_w_norm must be > 0.0, got {self.whitener_max_loud_w_norm}")
        if self.mrl_dims is not None:
            self.mrl_dims = tuple(int(d) for d in self.mrl_dims)

    @classmethod
    def v22_defaults(cls, **overrides: Any) -> TrainV2Config:
        """Canonical `encoder_v2.2` (`#596`) training configuration with isolated HF namespace."""
        base_kw: dict[str, Any] = {
            "version": "v2.2",
            "hf_ckpt_prefix": "wave3_v22_checkpoints",
            "batch_size": None,
            "total_steps_stage2": 16_000,
            "unmasked_tail_frac": 0.08,
            "whitener_mode": "zca",
            "whitener_remove_loudness_pc": True,
            "whitener_drop_pc1": False,
            "dispersive_weight": 0.005,
            "mulan_dispersive_weight": 0.0,
            "clap2_dispersive_weight": 0.0,
            "acoustic_mrl_weight": 1.5,
            "acoustic_mrl_dispersive_weight": 0.0,
            "loudness_jitter_db": 6.0,
            "eq_tilt_db": 2.5,
            "tail_mono_fold_prob": 0.50,
            "tail_spec_aug": True,
            "tail_drop_ratio": 0.0,
            "stage2_init_from_ema": True,
            "stage2_use_frozen_cache": True,
            "stage2_lr_schedule": "cosine",
            "stage2_ema_decay": 0.999,
            "stage2_val_frac": 0.08,
            "stage2_val_every_steps": 1000,
        }
        base_kw.update(overrides)
        return cls(**base_kw)

    @classmethod
    def v23_defaults(cls, **overrides: Any) -> TrainV2Config:
        """Canonical `encoder_v2.3-w4-wide` (`#605`) training configuration with isolated Wave-4 HF namespace."""
        kw: dict[str, Any] = {
            "version": "v2.3",
            "arch_preset": "v2.3-w4-wide",
            "hf_ckpt_prefix": "wave4_v23_checkpoints",
            "drop_ratio": 0.4667,
            "mxu_align_tokens": 128,
            "attn_impl": "diff_fused_math",
        }
        if "mxu_align_tokens" in overrides and "mxu_align_tokens_explicit" not in overrides:
            kw["mxu_align_tokens_explicit"] = True
        if "attn_impl" in overrides and "attn_impl_explicit" not in overrides:
            kw["attn_impl_explicit"] = True
        kw.update(overrides)
        return cls.v22_defaults(**kw)

    @classmethod
    def v231_defaults(cls, **overrides: Any) -> TrainV2Config:
        """Canonical `encoder_v2.3.1` Stage-1 + scaled 512-d Stage-2 configuration (`#619` P0 upgrades)."""
        kw: dict[str, Any] = {
            "version": "v2.3.1",
            "arch_preset": "v2.3.1-w4-wide",
            "hf_ckpt_prefix": "wave4_v231_checkpoints",
            "drop_ratio": 0.4667,
            "mxu_align_tokens": 128,
            "attn_impl": "diff_fused_math",
            # Part A: Stage-1 upgrades
            "whitener_use_loudness_norm_mask": True,
            "whitener_omar_zca_eps_ratio": 0.10,
            "whitener_max_loud_w_norm": 10.0,
            "stage1_w_mulan": 3.0,
            "stage1_w_clap2": 3.0,
            "stage1_min_eff_weight_mulan": 3.3,
            "stage1_min_eff_weight_clap2": 3.3,
            "stage1_log_var_hi_mulan": -0.10,
            "stage1_log_var_hi_clap2": -0.10,
            "stage1_rel_cos_weight": 0.25,
            "stage1_rel_cos_loss_type": "mse",
            "wave4_upsample_factor": 2.0,
            # Part B: Scaled 512-d Stage-2 + hybrid SymInfoNCE/SigLIP2 + 384-d SVD + geo anchor
            "cf_dim": 512,
            "mrl_dims": (64, 128, 256, 512),
            "svd_dim": 384,
            "use_acoustic_cf_residual": True,
            "stage2_siglip_weight": 0.30,
            "stage2_sym_infonce_weight": 0.70,
            "stage2_min_logit_scale": 10.0,
            "stage2_max_logit_scale": 40.0,
            "stage2_init_logit_scale": 14.0,
            "stage2_geo_anchor_weight": 0.10,
            "stage2_svd_weight": 0.25,
        }
        if "mxu_align_tokens" in overrides and "mxu_align_tokens_explicit" not in overrides:
            kw["mxu_align_tokens_explicit"] = True
        if "attn_impl" in overrides and "attn_impl_explicit" not in overrides:
            kw["attn_impl_explicit"] = True
        kw.update(overrides)
        return cls.v22_defaults(**kw)

    @classmethod
    def v231_polish_defaults(cls, **overrides: Any) -> TrainV2Config:
        """Canonical `#626` `v2.3.1-polish` preset wiring all 4 Stage-1 geometry fixes + `clap2_l` + H9 loudness-norm."""
        kw: dict[str, Any] = {
            "version": "v2.3.1",
            "arch_preset": "v2.3.1-polish",
            "hf_ckpt_prefix": "wave4_v231_polish_checkpoints",
            # H9 loudness-norm mask + ZCA whitener
            "whitener_use_loudness_norm_mask": True,
            "whitener_remove_loudness_pc": True,
            "whitener_mode": "zca",
            # F1: 960-d text-aligned clap2_l head + batch relational-KL
            "use_clap2_l_head": True,
            "clap2_l_dim": 960,
            "stage1_w_clap2_l": 3.0,
            "stage1_min_eff_weight_clap2_l": 3.0,
            "stage1_log_var_hi_clap2_l": -0.10,
            "stage1_rel_kl_weight": 0.50,
            "stage1_rel_kl_temp": 0.1,
            # F5: KoLeo anti-hubness uniformity
            "stage1_koleo_weight": 0.05,
            "stage1_koleo_heads": ("mulan", "clap2", "clap2_l", "mert"),
            # F2: Cross-head VICReg covariance + variance floor
            "stage1_cross_head_cov_weight": 0.04,
            "stage1_vicreg_var_weight": 0.10,
            "stage1_vicreg_var_gamma": 1.0,
            # F4: 2-chunk-per-track paired sampling + intra-track consistency
            "stage1_chunks_per_track": 2,
            "stage1_chunk_consistency_weight": 0.50,
            "stage1_chunk_consistency_heads": ("mulan", "clap2", "clap2_l"),
            # Warm-start polish defaults
            "init_from_stage1_use_ema": True,
            "new_head_lr_mult": 5.0,
            "warmstart_freeze_trunk_steps": 500,
        }
        kw.update(overrides)
        return cls.v231_defaults(**kw)


def verify_stage2_acoustic_invariance(
    model: EncoderV2Base,
    before_outputs: dict[str, torch.Tensor],
    feats: torch.Tensor,
    aux_stats: torch.Tensor,
) -> dict[str, float]:
    """Assert `max_abs_diff == 0.0` on ALL Stage-1 acoustic heads after Stage-2 CF training."""
    acoustic_keys = [
        "stream_compact",
        "stem_active",
        "mulan_emb",
        "clap2_emb",
        "mert_emb",
        "dynamics_16",
        "trajectory",
    ]
    if "acoustic_mrl_emb" in before_outputs:
        acoustic_keys.append("acoustic_mrl_emb")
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


def measure_stage2_acoustic_drift(
    model: EncoderV2Base,
    before_outputs: dict[str, torch.Tensor],
    feats: torch.Tensor,
    aux_stats: torch.Tensor,
) -> dict[str, float]:
    """Measure finite acoustic head drift after unfrozen-trunk Stage-2 training (fail-closed on NaN/Inf)."""
    acoustic_keys = [
        "stream_compact",
        "stem_active",
        "mulan_emb",
        "clap2_emb",
        "mert_emb",
        "dynamics_16",
        "trajectory",
    ]
    if "acoustic_mrl_emb" in before_outputs:
        acoustic_keys.append("acoustic_mrl_emb")
    raw = getattr(model, "_orig_mod", model)
    was_train = raw.training
    raw.eval()
    with torch.no_grad():
        after = raw.forward_features(feats, aux_stats, return_teacher=False)
    if was_train:
        raw.train()
    diffs: dict[str, float] = {}
    for k in acoustic_keys:
        a_f = after[k].float()
        if not bool(torch.isfinite(a_f).all().item()):
            raise RuntimeError(f"Non-finite output detected on acoustic head {k!r} after Stage-2!")
        diffs[k] = float((a_f - before_outputs[k].float()).abs().max().item())
    return diffs


@torch.no_grad()
def extract_stage1_catalog_embeddings_for_mining(
    model: EncoderV2Base,
    s2_ds: AlignedStage2CFDataset,
    s2_opus: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache,
    *,
    device: torch.device,
    batch_size: int = 64,
    n_samples: int = 360_000,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, np.ndarray]:
    """Extract Stage-1 acoustic embeddings across `s2_ds` tracks for teacher-hard negative mining."""
    raw = getattr(model, "_orig_mod", model)
    was_train = raw.training
    raw.eval()
    dev_type = amp_device_type(device)
    use_amp = amp_dtype is not None and dev_type in ("cuda", "tpu", "xla")
    chunks = [s2_ds.local_chunks[i][0] for i in range(s2_ds.n_tracks)]
    bs = max(1, int(batch_size))
    out_lists: dict[str, list[np.ndarray]] = {}
    try:
        for start in range(0, len(chunks), bs):
            end = min(len(chunks), start + bs)
            f_b, a_b = _read_stage2_chunk_frontend_batch(
                chunks[start:end], s2_opus, raw, device=device, n_samples=n_samples
            )
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
                pred = raw.forward_features(f_b, a_b, return_teacher=False, include_cf=False)
            for key in ("mulan_emb", "clap2_emb", "mert_emb", "acoustic_mrl_emb"):
                if key in pred:
                    out_lists.setdefault(key, []).append(pred[key].detach().float().cpu().numpy())
    finally:
        if was_train:
            raw.train()
    return {k: np.concatenate(vs, axis=0) for k, vs in out_lists.items()}


SCALING_MODEL_PRESETS: dict[str, dict[str, int | str]] = {
    "25m": {
        "backbone_type": "scaling_25m_hybrid_diffv2",
        "d_model": 384,
        "n_early_layers": 2,
        "n_layers": 8,
        "n_heads": 6,
        "n_kv_heads": 6,
        "ffn_dim": 1024,
        "early_ffn_dim": 1024,
        "readout_heads": 6,
        "stem_c2d": 24,
        "stem_c_aux": 64,
        "cf_adapter_rank": 32,
    },
    "125m": {
        "backbone_type": "scaling_125m_hybrid_diffv2",
        "d_model": 768,
        "n_early_layers": 2,
        "n_layers": 12,
        "n_heads": 12,
        "n_kv_heads": 12,
        "ffn_dim": 2048,
        "early_ffn_dim": 2048,
        "readout_heads": 6,
        "stem_c2d": 32,
        "stem_c_aux": 96,
        "cf_adapter_rank": 64,
    },
    "250m": {
        "backbone_type": "scaling_250m_hybrid_diffv2",
        "d_model": 1024,
        "n_early_layers": 2,
        "n_layers": 16,
        "n_heads": 16,
        "n_kv_heads": 16,
        "ffn_dim": 2816,
        "early_ffn_dim": 2816,
        "readout_heads": 8,
        "stem_c2d": 48,
        "stem_c_aux": 128,
        "cf_adapter_rank": 64,
    },
}


def build_model_from_train_cfg(tcfg: TrainV2Config, *, model_cfg: EncoderV2BaseConfig | None = None) -> EncoderV2Base:
    """Build `EncoderV2Base` honoring `v2.1`/`v2.2`/`v2.3` version, `--arch-preset`, `#580` hooks, and `#578` scaling presets."""
    if model_cfg is not None:
        cfg = copy.deepcopy(model_cfg)
    else:
        ver = normalize_encoder_version(tcfg.version)
        is_v22_plus = ver in ("v2.2", "v2.3", "v2.3.1")
        arch_key = None if tcfg.arch_preset is None else str(tcfg.arch_preset).strip().lower()
        preset_key = None if tcfg.model_preset is None else str(tcfg.model_preset).strip().lower()
        if arch_key:
            cfg = EncoderV2BaseConfig.from_preset(
                arch_key,
                use_qk_norm=tcfg.use_qk_norm,
                drop_ratio=tcfg.drop_ratio,
                use_block_attnres=tcfg.use_block_attnres,
                loop_upper_repeats=tcfg.loop_upper_repeats,
                with_teacher_heads=True,
            )
        elif preset_key in (None, "", "base"):
            if ver == "v2.3.1":
                cfg = EncoderV2BaseConfig.v231_w4_wide(
                    use_qk_norm=tcfg.use_qk_norm,
                    drop_ratio=tcfg.drop_ratio,
                    use_block_attnres=tcfg.use_block_attnres,
                    loop_upper_repeats=tcfg.loop_upper_repeats,
                    with_teacher_heads=True,
                )
            elif ver == "v2.3":
                cfg = EncoderV2BaseConfig.v23_w4_wide(
                    use_qk_norm=tcfg.use_qk_norm,
                    drop_ratio=tcfg.drop_ratio,
                    use_block_attnres=tcfg.use_block_attnres,
                    loop_upper_repeats=tcfg.loop_upper_repeats,
                    with_teacher_heads=True,
                )
            elif ver == "v2.2":
                cfg = EncoderV2BaseConfig.v22_base(
                    use_qk_norm=tcfg.use_qk_norm,
                    drop_ratio=tcfg.drop_ratio,
                    use_block_attnres=tcfg.use_block_attnres,
                    loop_upper_repeats=tcfg.loop_upper_repeats,
                    with_teacher_heads=True,
                )
            else:
                cfg = EncoderV2BaseConfig.base(
                    use_qk_norm=tcfg.use_qk_norm,
                    drop_ratio=tcfg.drop_ratio,
                    use_block_attnres=tcfg.use_block_attnres,
                    loop_upper_repeats=tcfg.loop_upper_repeats,
                    with_teacher_heads=True,
                )
        elif preset_key in SCALING_MODEL_PRESETS:
            spec = SCALING_MODEL_PRESETS[preset_key]
            cfg = EncoderV2BaseConfig(
                tier="base",
                backbone_type=str(spec["backbone_type"]),
                arch_version="v2.2-w3-base" if is_v22_plus else "v2.1-w3-base",
                d_model=int(spec["d_model"]),
                n_early_layers=int(spec["n_early_layers"]),
                n_layers=int(spec["n_layers"]),
                n_heads=int(spec["n_heads"]),
                n_kv_heads=int(spec["n_kv_heads"]),
                ffn_dim=int(spec["ffn_dim"]),
                early_ffn_dim=int(spec["early_ffn_dim"]),
                readout_heads=int(spec["readout_heads"]),
                stem_c2d=int(spec["stem_c2d"]),
                stem_c_aux=int(spec["stem_c_aux"]),
                cf_adapter_rank=int(spec["cf_adapter_rank"]),
                use_qk_norm=bool(tcfg.use_qk_norm),
                drop_ratio=float(tcfg.drop_ratio),
                use_block_attnres=bool(tcfg.use_block_attnres),
                loop_upper_repeats=int(tcfg.loop_upper_repeats),
                with_acoustic_mrl_head=is_v22_plus,
                cf_side_adapter=is_v22_plus,
                isolate_dynamics_trunk=is_v22_plus,
                use_subln=is_v22_plus,
                contiguous_energy_bands=is_v22_plus,
                use_trajectory_delta=(not is_v22_plus),
                cf_per_group_norm=True if is_v22_plus else None,
                with_teacher_heads=True,
            )
        else:
            raise ValueError(
                f"Unknown model_preset {tcfg.model_preset!r}; expected one of ('base', '25m', '125m', '250m')"
            )
    cfg.grad_checkpoint = bool(tcfg.grad_checkpoint)
    cfg.grad_checkpoint_every = max(1, int(tcfg.grad_checkpoint_every))
    if bool(getattr(tcfg, "mxu_align_tokens_explicit", False)) or int(tcfg.mxu_align_tokens) > 0:
        cfg.mxu_align_tokens = max(0, int(tcfg.mxu_align_tokens))
    if bool(getattr(tcfg, "attn_impl_explicit", False)) or not (
        cfg.arch_version in ("v2.3-w4-wide", "v2.3.1-w4-wide", "v2.3.1-polish") and str(tcfg.attn_impl) == "auto"
    ):
        cfg.attn_impl = str(tcfg.attn_impl)
    cfg.fused_layer_weighting = bool(tcfg.fused_layer_weighting)
    if tcfg.use_clap2_l_head is not None:
        cfg.use_clap2_l_head = bool(tcfg.use_clap2_l_head)
    if int(tcfg.clap2_l_dim) != int(cfg.clap2_l_dim):
        cfg.clap2_l_dim = int(tcfg.clap2_l_dim)
    if tcfg.cf_dim is not None:
        cfg.cf_dim = int(tcfg.cf_dim)
        if tcfg.mrl_dims is None:
            if cfg.cf_dim >= 512:
                cfg.mrl_dims = (64, 128, 256, 512)
            elif cfg.cf_dim == 256:
                cfg.mrl_dims = (64, 128, 256)
    if tcfg.mrl_dims is not None:
        cfg.mrl_dims = tuple(int(d) for d in tcfg.mrl_dims)
    if tcfg.svd_dim is not None:
        cfg.svd_dim = int(tcfg.svd_dim)
    if tcfg.use_acoustic_cf_residual is not None:
        cfg.use_acoustic_cf_residual = bool(tcfg.use_acoustic_cf_residual)
    return EncoderV2Base(cfg)


def _resolve_model_cfg_from_resume_or_stage2(
    tcfg: TrainV2Config,
    work_d: Path,
    *,
    model_cfg: EncoderV2BaseConfig | None = None,
) -> tuple[EncoderV2BaseConfig | None, Path | None]:
    """Auto-reconstruct `EncoderV2BaseConfig` from checkpoint `cfg` on resume (all stages) or standalone Stage-2.

    Fails closed with `ValueError` if the user explicitly supplied a conflicting `--arch-preset`.
    Returns `(effective_model_cfg, resolved_s1_ckpt_for_s2)`.
    """
    if model_cfg is not None:
        return model_cfg, None
    ckpt_path: Path | None = None
    resolved_s1_ckpt_for_s2: Path | None = None
    if tcfg.stage == "stage2":
        resolved_s1_ckpt_for_s2 = _resolve_stage1_ckpt_path(tcfg, work_d)
        ckpt_path = resolved_s1_ckpt_for_s2
    elif tcfg.resume_from:
        ckpt_path = _resolve_resume_ckpt_path(tcfg.resume_from, tcfg.hf_repo, work_d / "s1_resume_hf")
    if ckpt_path is None:
        return None, None

    _peek_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    try:
        saved_cfg = _peek_ckpt.get("cfg")
        if not (isinstance(saved_cfg, dict) and saved_cfg):
            return None, resolved_s1_ckpt_for_s2
        ckpt_cfg = EncoderV2BaseConfig.from_dict(saved_cfg)
    finally:
        del _peek_ckpt

    arch_key = None if tcfg.arch_preset is None else str(tcfg.arch_preset).strip().lower()
    if arch_key:
        expected_cfg = EncoderV2BaseConfig.from_preset(arch_key)
        # Allow v2.3 <-> v2.3.1 wide trunk compatibility during standalone Stage-2 CF upgrade
        wide_pair = {ckpt_cfg.arch_version, expected_cfg.arch_version} <= {"v2.3-w4-wide", "v2.3.1-w4-wide"}
        if (ckpt_cfg.arch_version != expected_cfg.arch_version and not (tcfg.stage == "stage2" and wide_pair)) or (
            ckpt_cfg.stem_type != expected_cfg.stem_type
        ):
            raise ValueError(
                f"Conflicting --arch-preset {tcfg.arch_preset!r} "
                f"(expects arch_version={expected_cfg.arch_version!r}, stem_type={expected_cfg.stem_type!r}) "
                f"for checkpoint {ckpt_path} "
                f"(saved arch_version={ckpt_cfg.arch_version!r}, stem_type={ckpt_cfg.stem_type!r}). "
                "Omit --arch-preset to auto-reconstruct from the checkpoint, or pass the matching preset."
            )
    log.info(
        "Auto-reconstructed model config from %s for stage=%s (arch_version=%s, stem_type=%s, d_model=%d)",
        ckpt_path,
        tcfg.stage,
        ckpt_cfg.arch_version,
        ckpt_cfg.stem_type,
        ckpt_cfg.d_model,
    )
    return ckpt_cfg, resolved_s1_ckpt_for_s2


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
    """Deterministic CPU/GPU end-to-end synthetic smoke exercising Stage 1 + Stage 2 + Pre-Flight."""
    torch.manual_seed(int(tcfg.seed))
    np.random.seed(int(tcfg.seed))
    if tcfg.device != "auto":
        device = resolve_torch_device(tcfg.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() and tcfg.use_compile else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
    elif device.type == "tpu":
        gpu_name, _ = tpu_hardware_info(device)
    elif device.type == "xla":
        gpu_name, _ = xla_hardware_info(device)
    else:
        gpu_name = "CPU"
    smoke_amp_dtype = torch.bfloat16 if device.type in ("cuda", "tpu", "xla") else None

    work_d = Path(tcfg.work_dir)
    work_d.mkdir(parents=True, exist_ok=True)
    seq_len = n_frames // 6
    B = min(int(tcfg.batch_size), n_samples)

    feats_np = np.random.randn(n_samples, 240, n_frames).astype(np.float16)
    aux_np = np.random.randn(n_samples, n_frames, 4).astype(np.float16)
    shm_cache = ShmFrontendCache(work_d / "shm_smoke_feats")
    shm_cache.populate_from_arrays(feats_np, aux_np)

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
    targets_all["mert_ep_alf"][0] = float("nan")
    targets_all["valid_mert"][0] = False
    targets_all["stem_valid_mask"][1, 3] = False

    # For standalone Stage-2 or resume on any stage without explicit model_cfg, auto-reconstruct
    # architecture from checkpoint `cfg` so `v2.3-w4-wide` checkpoints load without repeating CLI flags.
    effective_model_cfg, resolved_s1_ckpt_for_s2 = _resolve_model_cfg_from_resume_or_stage2(
        tcfg, work_d, model_cfg=model_cfg
    )

    model = build_model_from_train_cfg(tcfg, model_cfg=effective_model_cfg).to(device)
    fp8_info = maybe_enable_torchao_fp8(model, use_fp8=tcfg.use_fp8, device=device)
    # On native TorchTPU Stage-1, `Stage1ForwardLossModule` / `CompiledSingleGraphStage1Step`
    # compiles the fused graph directly; skip compiling a redundant standalone `model_exec`
    # wrapper that wastes XLA HBM cache during Stage-1.
    skip_standalone_model_compile = (
        device.type == "tpu"
        and tcfg.stage == "stage1"
        and bool(tcfg.use_compile)
        and bool(tcfg.compiled_post_bwd)
    )
    if skip_standalone_model_compile:
        model_exec = model
        compile_info = {"requested": True, "enabled": True, "mode": "tpu_fused_stage1", "reason": "deferred_to_stage1_graph"}
    else:
        model_exec, compile_info = maybe_compile_model(
            model, enable_compile=tcfg.use_compile, compile_mode=tcfg.compile_mode, device=device
        )

    crit1 = EncoderV2Stage1Loss().to(device)
    opt1 = build_v2_adamw(model, crit1, lr=tcfg.lr_stage1, weight_decay=tcfg.weight_decay, stage="stage1")
    sched1 = build_wsd_scheduler(opt1, warmup_steps=max(1, tcfg.warmup_steps), total_steps=max(2, tcfg.total_steps_stage1))
    ema = UnwrappedModelEMA(model_exec, decay=tcfg.ema_decay)
    spec_aug = FeatureSpecAugment(SpecAugmentConfig()).to(device)

    batch_idx = np.arange(B)
    batch_targets = {k: v[batch_idx].to(device) for k, v in targets_all.items()}

    def _s1_step_for_gate() -> dict[str, float]:
        # Uses global np.random / torch RNG (saved & restored cleanly by save_v2_checkpoint!)
        idx = np.random.randint(0, n_samples, size=B)
        f_b, a_b = shm_cache.fetch_batch(idx, device)
        tgt_b = {k: v[idx].to(device) for k, v in targets_all.items()}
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
            amp_dtype=smoke_amp_dtype,
        )

    pfc = preflight_cfg or PreflightConfig(
        preflight_seconds=tcfg.preflight_seconds,
        min_mfu_pct=tcfg.min_mfu_pct,
        verify_zero_leakage=bool(union_rows is not None and blocklist_paths),
    )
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
        preflight_cfg=pfc,
        union_rows=union_rows,
        blocklist_paths=blocklist_paths,
        report_path=work_d / "preflight_report.json",
    )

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
            amp_dtype=smoke_amp_dtype,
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

    stage2_init_info: dict[str, Any] = {"source": "model_state", "loaded_from_ema": False, "max_diff_vs_model_state": 0.0}
    if tcfg.stage in ("stage2", "both") and tcfg.stage2_init_from_ema and ema is not None:
        raw_before = {k: v.detach().clone() for k, v in model.named_parameters()}
        ema.copy_to(model)
        max_ema_diff = max(
            (float((p.detach().float() - raw_before[k].float()).abs().max().item()) for k, p in model.named_parameters()),
            default=0.0,
        )
        stage2_init_info = {
            "source": "ema_state",
            "loaded_from_ema": True,
            "max_diff_vs_model_state": max_ema_diff,
            "ema_decay": float(ema.decay),
            "ema_num_updates": int(ema.num_updates),
        }
        log.info(
            "Smoke Stage-2 freezing Stage-1 weights from in-memory ema_state (decay=%.4f, updates=%d, max_diff=%.6f)",
            float(ema.decay),
            int(ema.num_updates),
            max_ema_diff,
        )

    f_eval, a_eval = shm_cache.fetch_batch(batch_idx, device)
    model.eval()
    with torch.no_grad():
        s1_acoustic_before = {
            k: v.detach().clone()
            for k, v in model.forward_features(f_eval, a_eval, return_teacher=False).items()
        }

    s2_history: list[dict[str, float]] = []
    invariance_diffs: dict[str, float] = {}
    if tcfg.stage in ("stage2", "both"):
        model.enter_stage2_frozen_trunk()
        # Compile Stage-2 forward with frozen trunk so Inductor fuses inference-only trunk + CF branch
        model_s2_exec, _s2_compile_info = maybe_compile_model(
            model, enable_compile=tcfg.use_compile, compile_mode=tcfg.compile_mode, device=device
        )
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
                amp_dtype=smoke_amp_dtype,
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
        "stage2_init": stage2_init_info,
        "stage2_invariance_diffs": invariance_diffs,
    }


def _resolve_resume_ckpt_path(resume_from: str, hf_repo: str, cache_dir: Path) -> Path:
    """Resolve a local or HF-relative checkpoint path for Stage-1/Stage-2 resume."""
    local_p = Path(resume_from)
    if local_p.is_file():
        return local_p
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    dl = hf_hub_download(
        repo_id=hf_repo,
        repo_type="dataset",
        filename=str(resume_from).lstrip("/"),
        local_dir=str(cache_dir),
    )
    return Path(dl)


WARM_START_TEACHER_HEAD_NAMES: tuple[str, ...] = (
    "teacher_proj",
    "mert_ep_alf_proj",
    "mert_teacher_groups_proj",
    "clap2_mid_proj",
    "mulan_head",
    "clap2_head",
    "mert_head",
    "dynamics_head",
    "trajectory_delta",
)


def warm_start_stage1_weights(
    model: EncoderV2Base,
    ckpt_path: str | Path,
    *,
    reset_heads: bool = True,
) -> dict[str, Any]:
    """Load Stage-1 warm-start weights via CPU staging, preferring `ema_state['shadow']` over `model_state`.

    - Always loads checkpoint onto CPU (`map_location='cpu'`) so TPU/XLA staging never fails.
    - Strips `_orig_mod.` prefixes from both `model_state` and `ema_state['shadow']`, overlaying
      EMA shadow weights on top of `model_state` (preserving non-EMA buffers and `cf_branch` keys).
    - Fails closed (`RuntimeError`) if zero keys load, if any backbone key is missing, or if any
      loaded floating-point tensor is non-finite.
    - Optionally resets teacher-head projections for fresh ZCA whitener refit, and always re-zeros
      `trajectory_delta` via `disable_trajectory_delta()` when `not model.cfg.use_trajectory_delta`.
    """
    raw_model = getattr(model, "_orig_mod", model)
    ws_blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ws_blob, dict):
        raise RuntimeError(f"Warm-start checkpoint {ckpt_path} is not a dict payload")

    def _clean_tensor_dict(obj: Any) -> dict[str, torch.Tensor]:
        if not isinstance(obj, dict):
            return {}
        return {
            (k.removeprefix("_orig_mod.") if k.startswith("_orig_mod.") else k): v
            for k, v in obj.items()
            if isinstance(v, torch.Tensor)
        }

    model_state = _clean_tensor_dict(ws_blob.get("model_state"))
    raw_ema = ws_blob.get("ema_state")
    ema_shadow: dict[str, torch.Tensor] = {}
    if isinstance(raw_ema, dict):
        if "shadow" in raw_ema:
            ema_shadow = _clean_tensor_dict(raw_ema.get("shadow"))
        else:
            ema_shadow = _clean_tensor_dict(raw_ema)

    merged_state: dict[str, torch.Tensor] = {}
    merged_state.update(model_state)
    merged_state.update(ema_shadow)
    if not merged_state:
        raise RuntimeError(
            f"Warm-start checkpoint {ckpt_path} missing tensor weights in model_state / ema_state['shadow']"
        )

    incompatible = raw_model.load_state_dict(merged_state, strict=False)
    expected_keys = list(raw_model.state_dict().keys())
    n_loaded = len(expected_keys) - len(incompatible.missing_keys)
    optional_prefixes = tuple(f"{h}." for h in WARM_START_TEACHER_HEAD_NAMES) + ("cf_branch.",)
    missing_backbone = [k for k in incompatible.missing_keys if not k.startswith(optional_prefixes)]
    if n_loaded == 0 or missing_backbone:
        raise RuntimeError(
            f"Warm-start from {ckpt_path} failed to load backbone weights "
            f"(loaded={n_loaded}/{len(expected_keys)}, missing_backbone={len(missing_backbone)}: "
            f"{missing_backbone[:8]})"
        )

    for k, v in raw_model.state_dict().items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise RuntimeError(f"Warm-start from {ckpt_path} loaded non-finite values into {k!r}")

    if incompatible.unexpected_keys:
        log.warning(
            "Warm-start ignored %d unexpected keys: %s",
            len(incompatible.unexpected_keys),
            incompatible.unexpected_keys[:5],
        )

    n_reset_mods = 0
    if reset_heads:
        for h_name in WARM_START_TEACHER_HEAD_NAMES:
            sub = getattr(raw_model, h_name, None)
            if sub is None:
                continue
            for mod in sub.modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
                    n_reset_mods += 1
        log.info(
            "Warm-start reset %d teacher-head parameter modules for fresh Wave-4 ZCA whitener",
            n_reset_mods,
        )

    if not raw_model.cfg.use_trajectory_delta:
        raw_model.disable_trajectory_delta()

    return {
        "n_loaded": int(n_loaded),
        "n_expected": int(len(expected_keys)),
        "n_ema_shadow_keys": int(len(ema_shadow)),
        "n_model_state_keys": int(len(model_state)),
        "n_missing": int(len(incompatible.missing_keys)),
        "n_unexpected": int(len(incompatible.unexpected_keys)),
        "n_reset_mods": int(n_reset_mods),
        "used_ema_shadow": bool(ema_shadow),
        "trajectory_delta_disabled": not bool(raw_model.cfg.use_trajectory_delta),
    }


def _resolve_stage1_ckpt_path(tcfg: TrainV2Config, work_d: Path) -> Path:
    """Resolve Stage-1 checkpoint for standalone `--stage stage2` (local file or HF download)."""
    if tcfg.resume_from:
        return _resolve_resume_ckpt_path(tcfg.resume_from, tcfg.hf_repo, work_d / "stage1_ckpt_hf")
    default_local = work_d / "stage1_final.pt"
    if default_local.is_file():
        return default_local
    return _resolve_resume_ckpt_path(
        f"{tcfg.hf_ckpt_prefix}/stage1_final.pt", tcfg.hf_repo, work_d / "stage1_ckpt_hf"
    )


def _select_audio_cache_mode(
    requested_mode: str,
    *,
    n_tracks: int,
    n_samples: int,
    cache_dir: Path,
    min_auto_frontend_gb: float = 90.0,
    quantize_u8: bool = False,
) -> str:
    """Choose between `frontend_mmap` (`74.7 GB` fp16 / `36.3 GB` u8), `pcm_mmap`, and `tar_index`."""
    mode = str(requested_mode).lower().strip()
    if mode in ("frontend_mmap", "pcm_mmap", "tar_index"):
        return mode
    # If a complete frontend_mmap (fp16 or uint8_per_channel) already exists on disk, reuse it immediately.
    has_fp16 = (cache_dir / "frontend_feats_fp16.bin").is_file()
    has_u8 = (cache_dir / "frontend_feats_u8.bin").is_file() and (
        (cache_dir / "frontend_scales_f32.bin").is_file() or (cache_dir / "frontend_scales_f16.bin").is_file()
    )
    if (cache_dir / "frontend_meta.json").is_file() and (cache_dir / "frontend_aux_fp16.bin").is_file() and (has_fp16 or has_u8):
        return "frontend_mmap"
    cache_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(cache_dir).free
    est_fe = DiskFrontendMmapCache.estimate_disk_bytes(n_tracks, n_samples, quantize_u8=quantize_u8)
    min_fe_bytes = int(min_auto_frontend_gb * (1024.0 ** 3))
    # Use `frontend_mmap` by default whenever free disk meets the threshold (or for small test sets < 2 GB)
    needed_fe = int(est_fe * 1.15) if est_fe < 2 * (1024 ** 3) else max(min_fe_bytes, int(est_fe * 1.15))
    if free_bytes >= needed_fe:
        return "frontend_mmap"
    est_pcm = DiskPcmMmapCache.estimate_disk_bytes(n_tracks, n_samples)
    if free_bytes >= int(est_pcm * 1.15):
        return "pcm_mmap"
    return "tar_index"


def _maybe_build_pcm_mmap(
    audio_store: ShmOpusCache,
    *,
    cache_mode: str,
    mmap_dir: Path,
    keys: list[str],
    num_workers: int,
    evict_source_tars: bool = False,
) -> dict[str, Any]:
    """Optionally materialize an NVMe `DiskPcmMmapCache` when disk allows (`0 MB` Python heap)."""
    mode = str(cache_mode).lower().strip()
    if mode == "tar_index":
        return {"mode": "tar_index", "mmap_enabled": False}
    if audio_store.pcm_mmap is not None:
        return {"mode": "pcm_mmap", "mmap_enabled": True, "n_tracks": len(audio_store.pcm_mmap)}

    est_bytes = DiskPcmMmapCache.estimate_disk_bytes(len(keys), audio_store.n_samples)
    mmap_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(mmap_dir).free
    if mode == "auto" and free_bytes < int(est_bytes * 1.15):
        log.info(
            "audio_cache_mode=auto: free disk %.2f GB < needed %.2f GB; keeping low-RAM TarAudioOffsetIndex",
            free_bytes / (1024.0 ** 3),
            (est_bytes * 1.15) / (1024.0 ** 3),
        )
        return {"mode": "tar_index", "mmap_enabled": False, "free_gb": round(free_bytes / (1024.0 ** 3), 2)}

    meta = audio_store.enable_pcm_mmap(
        mmap_dir,
        keys=keys,
        num_workers=max(1, int(num_workers)),
        evict_source_tars=evict_source_tars,
    )
    return {"mode": "pcm_mmap", "mmap_enabled": True, **meta}


def run_production_training(
    tcfg: TrainV2Config,
    *,
    teacher_shard_dir: str | Path | None = None,
    stage1_opus_cache: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache | None = None,
    stage2_dataset: AlignedStage2CFDataset | None = None,
    stage2_opus_cache: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache | None = None,
    model_cfg: EncoderV2BaseConfig | None = None,
    preflight_cfg: PreflightConfig | None = None,
    union_rows: list[dict[str, Any]] | None = None,
    blocklist_paths: list[str | Path] | None = None,
    stage1_whitener: TeacherWhitener | TeacherZCAWhitener | None = None,
) -> dict[str, Any]:
    """Production Colab Stage-1 + non-forgetting Stage-2 training entrypoint.

    - Streaming `DiskFrontendMmapCache` (`74.7 GB` peak for 108k Stage-1 tracks / `5.37 GB` for
      7,769 Stage-2 tracks, `<25 ms/step` sustained at `B=256`, `< 2 GB` host RAM): streams ONE
      `.tar` at a time, runs stateless `StereoMultiResFrontend`, writes `fp16` via `os.pwrite`,
      and unlinks temp `.tar` immediately.
    - Strict `random_crop=False` in Stage-1 (`p7-07` alignment) + `valid_dynamics=False` masking
      under spectral or waveform mastering augmentation.
    - Fits/loads zero-leakage train-only `TeacherWhitener` and applies it to `omar_mix_k`,
      `omar_mix_g`, `omar_stems`, and `mert_groups` in Stage-1 train & val (saved in checkpoints).
    - Standalone `--stage stage2` skips ALL Stage-1 downloads (teacher shards + 116 audio tars)
      and Stage-1 preflight; loads ONLY the Stage-1 checkpoint, Stage-2 audio pack, and surgical NPZ.
    """
    torch.manual_seed(int(tcfg.seed))
    np.random.seed(int(tcfg.seed))
    device = resolve_torch_device(tcfg.device)
    if device.type == "cuda":
        if getattr(torch.version, "hip", None) is not None:
            torch.backends.cudnn.enabled = False
        else:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    elif device.type == "tpu":
        gpu_name, vram_gb = tpu_hardware_info(device)
        if tcfg.tpu and "V6E" in tcfg.tpu.upper() and "V6E" not in gpu_name.upper():
            gpu_name = "TPU v6e-1"
            if vram_gb <= 0.0:
                vram_gb = 32.0
        elif tcfg.tpu and "V5E" in tcfg.tpu.upper() and "V5E" not in gpu_name.upper():
            gpu_name = "TPU v5e-1"
            if vram_gb <= 0.0:
                vram_gb = 16.0
    elif device.type == "xla":
        gpu_name, vram_gb = xla_hardware_info(device)
        if tcfg.tpu and "V6E" in tcfg.tpu.upper() and "V6E" not in gpu_name.upper():
            gpu_name = "TPU v6e-1"
            if vram_gb <= 0.0:
                vram_gb = 32.0
        elif tcfg.tpu and "V5E" in tcfg.tpu.upper() and "V5E" not in gpu_name.upper():
            gpu_name = "TPU v5e-1"
            if vram_gb <= 0.0:
                vram_gb = 16.0
    else:
        gpu_name = "CPU"
        vram_gb = 0.0
    stage_amp_dtype = torch.bfloat16 if device.type in ("cuda", "tpu", "xla") else None
    frontend_build_device = torch.device("cpu") if device.type in ("tpu", "xla") else device
    ver = normalize_encoder_version(tcfg.version)
    ckpt_prefix = validate_hf_ckpt_prefix(ver, tcfg.hf_ckpt_prefix)
    tcfg.hf_ckpt_prefix = ckpt_prefix
    micro_bs, auto_accum = select_optimal_batch_size(
        gpu_name,
        vram_gb,
        requested_batch_size=tcfg.batch_size,
        unmasked_safe=(ver in ("v2.2", "v2.3", "v2.3.1")),
    )
    grad_accum = (
        int(tcfg.grad_accum)
        if (tcfg.grad_accum is not None and int(tcfg.grad_accum) > 0)
        else (int(auto_accum) if device.type in ("tpu", "xla") else 1)
    )
    work_d = Path(tcfg.work_dir)
    cache_root = Path(tcfg.shared_cache_dir) if tcfg.shared_cache_dir else work_d
    meta_d = cache_root / "meta_cache"
    work_d.mkdir(parents=True, exist_ok=True)

    # For standalone Stage-2 or resume on any stage without explicit model_cfg, auto-reconstruct
    # architecture from checkpoint `cfg` so `v2.3-w4-wide` checkpoints load without repeating CLI flags.
    effective_model_cfg, resolved_s1_ckpt_for_s2 = _resolve_model_cfg_from_resume_or_stage2(
        tcfg, work_d, model_cfg=model_cfg
    )
    n_samples = int(effective_model_cfg.chunk_samples if effective_model_cfg is not None else 360_000)
    seq_len = (n_samples // 250) // 6

    model = build_model_from_train_cfg(tcfg, model_cfg=effective_model_cfg).to(device)
    if device.type == "tpu" and int(model.mxu_align_tokens) == 0 and not bool(tcfg.mxu_align_tokens_explicit):
        # Avoid unaligned T=96 Pallas/SDPA cliff on TPU systolic arrays unless explicitly overridden
        model.mxu_align_tokens = 128
        model.cfg.mxu_align_tokens = 128
        log.info("TPU detected with mxu_align_tokens=0 -> auto-enabling mxu_align_tokens=128")
    if device.type == "cuda" and getattr(torch.version, "hip", None) is None:
        for _m in model.stem.modules():
            if isinstance(_m, torch.nn.Conv2d):
                _m.to(memory_format=torch.channels_last)
    fp8_info = maybe_enable_torchao_fp8(model, use_fp8=tcfg.use_fp8, device=device)
    # On native TorchTPU Stage-1, `Stage1ForwardLossModule` / `CompiledSingleGraphStage1Step`
    # compiles the fused graph directly; skip compiling a redundant standalone `model_exec`
    # wrapper that wastes XLA HBM cache during Stage-1.
    skip_standalone_model_compile = (
        device.type == "tpu"
        and tcfg.stage == "stage1"
        and bool(tcfg.use_compile)
        and bool(tcfg.compiled_post_bwd)
    )
    if skip_standalone_model_compile:
        model_exec = model
        compile_info = {"requested": True, "enabled": True, "mode": "tpu_fused_stage1", "reason": "deferred_to_stage1_graph"}
    else:
        model_exec, compile_info = maybe_compile_model(
            model, enable_compile=tcfg.use_compile, compile_mode=tcfg.compile_mode, device=device
        )

    pf_report: dict[str, Any] = {"skipped": True, "reason": "stage2_only"}
    last_s1: dict[str, float] = {}
    val_s1: dict[str, float] = {}
    stage1_wall_s: float | None = None
    stage2_wall_s: float | None = None
    stage1_history: list[dict[str, Any]] = []
    stage2_history: list[dict[str, Any]] = []
    stage2_val_history: list[dict[str, Any]] = []
    stage2_best_step: int | None = None
    stage2_best_val: dict[str, Any] = {}
    val_s2: dict[str, float] = {}
    stage2_split_info: dict[str, Any] = {"enabled": False}
    stage2_frozen_cache_info: dict[str, Any] = {"enabled": False}
    stage2_init_info: dict[str, Any] = {"source": "model_state", "loaded_from_ema": False, "max_diff_vs_model_state": 0.0}
    whitener_info: dict[str, Any] = {"enabled": False}
    audio_cache_info: dict[str, Any] = {}
    ram_slab_info: dict[str, Any] = {"enabled": False}
    stage2_cache_info: dict[str, Any] = {}
    n_train_s1_actual: int | None = None
    n_val_s1_actual: int | None = None
    B = int(micro_bs)
    ema: UnwrappedModelEMA | None = None
    hf_uploader: AsyncHFCheckpointUploader | None = (
        AsyncHFCheckpointUploader(
            hf_repo=tcfg.hf_repo,
            hf_ckpt_prefix=ckpt_prefix,
            version=ver,
            staging_dir=work_d / ".hf_upload_staging",
            max_in_flight=1,
            keep_local_step_ckpts=int(tcfg.keep_local_step_ckpts),
            keep_hf_step_ckpts=int(tcfg.keep_hf_step_ckpts),
            purge_hf_lfs_history=bool(tcfg.purge_hf_lfs_history),
        )
        if (tcfg.push_checkpoints_to_hf and tcfg.async_hf_push)
        else None
    )

    local_step_ckpt_history: dict[str, list[Path]] = {}

    def _enqueue_hf_push(path: str | Path, *, is_step_ckpt: bool = False) -> None:
        if not tcfg.push_checkpoints_to_hf:
            if is_step_ckpt and int(tcfg.keep_local_step_ckpts) > 0:
                prune_local_step_ckpts(
                    path,
                    keep_local_step_ckpts=int(tcfg.keep_local_step_ckpts),
                    history=local_step_ckpt_history,
                )
            return
        if hf_uploader is not None:
            hf_uploader.submit(path, is_step_ckpt=is_step_ckpt)
        else:
            remote = push_checkpoint_to_hf(path, tcfg.hf_repo, ckpt_prefix, version=ver)
            if is_step_ckpt:
                if int(tcfg.keep_local_step_ckpts) > 0:
                    prune_local_step_ckpts(
                        path,
                        keep_local_step_ckpts=int(tcfg.keep_local_step_ckpts),
                        history=local_step_ckpt_history,
                    )
                if int(tcfg.keep_hf_step_ckpts) > 0:
                    prune_remote_hf_step_ckpts(
                        hf_repo=tcfg.hf_repo,
                        hf_ckpt_prefix=ckpt_prefix,
                        just_uploaded_remote=remote,
                        keep_hf_step_ckpts=int(tcfg.keep_hf_step_ckpts),
                        version=ver,
                        purge_hf_lfs_history=bool(tcfg.purge_hf_lfs_history),
                    )

    def _handle_step_ckpt(path: str | Path, *, push_to_hf: bool) -> None:
        if push_to_hf and tcfg.push_checkpoints_to_hf:
            _enqueue_hf_push(path, is_step_ckpt=True)
        elif int(tcfg.keep_local_step_ckpts) > 0:
            prune_local_step_ckpts(
                path,
                keep_local_step_ckpts=int(tcfg.keep_local_step_ckpts),
                history=local_step_ckpt_history,
            )

    _run_exc: BaseException | None = None
    try:
        # =========================================================================
        # STAGE 1 (STRICTLY SKIPPED WHEN `--stage stage2` IS SELECTED!)
        # =========================================================================
        if tcfg.stage in ("stage1", "both"):
            # 1. Resolve real union_rows & blocklist_paths for fail-closed zero-leakage gate
            if union_rows is None or blocklist_paths is None:
                pack_p = ensure_local_metadata_file(tcfg.wave3_pack_manifest, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
                mask_p = ensure_local_metadata_file(tcfg.audio_clean_mask_json, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
                vb_p = ensure_local_metadata_file(tcfg.vocal_boost_manifest, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
                all_bl_specs = list(dict.fromkeys([*tcfg.blocklist_paths, *tcfg.extra_blocklist_paths]))
                resolved_bls = [
                    ensure_local_metadata_file(bp, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
                    for bp in all_bl_specs
                ]
                extra_pack_tuples: list[tuple[str, str | Path, str]] = []
                for idx_ep, ep_man in enumerate(tcfg.extra_pack_manifests):
                    ep_p = ensure_local_metadata_file(ep_man, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
                    ep_name = (
                        tcfg.extra_pack_names[idx_ep]
                        if idx_ep < len(tcfg.extra_pack_names)
                        else f"extra_pack_{idx_ep}"
                    )
                    ep_audio = (
                        tcfg.extra_audio_prefixes[idx_ep]
                        if idx_ep < len(tcfg.extra_audio_prefixes)
                        else f"{ep_name}/audio_shards"
                    )
                    extra_pack_tuples.append((ep_name, ep_p, ep_audio))
                resolved_union, union_summary = build_wave3_union_manifest(
                    pack_p,
                    mask_p,
                    vb_p,
                    filter_blocklist_paths=resolved_bls,
                    strict_collapsed=True,
                    extra_pack_manifests=extra_pack_tuples or None,
                )
                log.info("Stage-1 union built: %s", json.dumps(union_summary))
            else:
                resolved_union = union_rows
                resolved_bls = [Path(p) for p in blocklist_paths]

            # 2. Sync teacher shards from HF when not already present locally
            sidecar_dirs = tuple(str(p) for p in tcfg.clap2_l_sidecar_dirs if str(p).strip()) or None
            if teacher_shard_dir is None or not Path(teacher_shard_dir).exists():
                all_t_prefixes = [tcfg.hf_teachers_prefix, *tcfg.extra_teachers_prefixes]
                resolved_shard_dirs = sync_teacher_shards_multi_from_hf(
                    tcfg.hf_repo, all_t_prefixes, cache_root / "teachers_hf"
                )
                shard_index = Wave3TeacherShardIndex(
                    resolved_shard_dirs,
                    clap2_l_sidecar_dirs=sidecar_dirs,
                    require_full_clap2_l_coverage=bool(tcfg.require_full_clap2_l_coverage),
                )
            else:
                shard_index = Wave3TeacherShardIndex(
                    Path(teacher_shard_dir),
                    clap2_l_sidecar_dirs=sidecar_dirs,
                    require_full_clap2_l_coverage=bool(tcfg.require_full_clap2_l_coverage),
                )
            if "trajectory" not in shard_index.array_keys and model.cfg.use_trajectory_delta:
                model.disable_trajectory_delta()
                log.info(
                    "Stage-1 teacher shards have no 'trajectory' target; disabled trajectory_delta and zeroed output projection"
                )
            union_allowed_stems = {str(r["stem"]) for r in resolved_union if r.get("stem")}
            enforce_union_stem_filter = bool(union_allowed_stems) and any(
                st in union_allowed_stems for st in shard_index.stems
            )
            if enforce_union_stem_filter:
                n_excluded_by_union = sum(1 for st in shard_index.stems if st not in union_allowed_stems)
                if n_excluded_by_union > 0:
                    log.info(
                        "Stage-1 union filter excluded %d teacher stems (hardened blocklist / cross-pack dedup)",
                        n_excluded_by_union,
                    )

            # 3. Resolve Stage-1 audio store: streaming `frontend_mmap` (`~76 GB` peak) > `pcm_mmap` > `tar_index`
            if stage1_opus_cache is None:
                opus_s1: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache = ShmOpusCache(
                    tcfg.shm_opus_dir, decode_workers=max(1, int(tcfg.num_workers)), n_samples=n_samples
                )
            else:
                opus_s1 = stage1_opus_cache

            s1_mmap_dir = cache_root / "s1_frontend_mmap"
            want_u8_frontend = (device.type == "tpu") or (str(tcfg.ram_slab_mode or "auto").strip().lower() == "on")
            s1_cache_mode = _select_audio_cache_mode(
                tcfg.audio_cache_mode,
                n_tracks=len(shard_index),
                n_samples=n_samples,
                cache_dir=s1_mmap_dir,
                min_auto_frontend_gb=45.0 if want_u8_frontend else 90.0,
                quantize_u8=want_u8_frontend,
            )

            if isinstance(opus_s1, ShmOpusCache) and len(opus_s1) == 0:
                from huggingface_hub import hf_hub_download

                wanted_stems = list(
                    dict.fromkeys(
                        st for st in shard_index.stems if (not enforce_union_stem_filter or st in union_allowed_stems)
                    )
                )
                wanted_set = set(wanted_stems)
                tar_refs = sorted({str(r["hf_shard_path"]) for r in resolved_union if str(r["stem"]) in wanted_set})

                if s1_cache_mode == "frontend_mmap":
                    # Stream ONE `.tar` at a time -> frontend -> os.pwrite -> unlink temp `.tar` (~76 GB peak!)
                    def _hf_tar_fetch(hf_tar: str | Path, dl_dir: Path) -> Path:
                        return Path(
                            hf_hub_download(
                                repo_id=tcfg.hf_repo, repo_type="dataset", filename=str(hf_tar), local_dir=str(dl_dir)
                            )
                        )

                    fe_meta = opus_s1.enable_frontend_mmap(
                        model.frontend,
                        s1_mmap_dir,
                        keys=wanted_stems,
                        tar_sources=tar_refs,
                        tar_fetcher=_hf_tar_fetch,
                        device=frontend_build_device,
                        num_workers=max(1, int(tcfg.num_workers)),
                        unlink_after_tar=True,
                        quantize_u8=want_u8_frontend,
                    )
                    if frontend_build_device != device:
                        model.frontend.to(device)
                    audio_cache_info = {"mode": "frontend_mmap", **fe_meta}
                else:
                    tar_disk_dir = cache_root / "s1_audio_tars"
                    tar_disk_dir.mkdir(parents=True, exist_ok=True)
                    local_tars: list[Path] = []
                    for hf_tar in tar_refs:
                        lp = Path(
                            hf_hub_download(
                                repo_id=tcfg.hf_repo, repo_type="dataset", filename=hf_tar, local_dir=str(tar_disk_dir)
                            )
                        )
                        local_tars.append(lp)
                    opus_s1.load_from_tars(local_tars, allowed_keys=wanted_set)

            valid_s1_indices = [
                i
                for i, st in enumerate(shard_index.stems)
                if opus_s1.has(st) and (not enforce_union_stem_filter or st in union_allowed_stems)
            ]
            if not valid_s1_indices:
                raise RuntimeError("No Stage-1 teacher stems matched indexed audio store!")

            if isinstance(opus_s1, ShmOpusCache):
                if opus_s1.frontend_mmap is None and s1_cache_mode == "frontend_mmap" and len(opus_s1.tar_index) > 0:
                    fe_meta = opus_s1.enable_frontend_mmap(
                        model.frontend,
                        s1_mmap_dir,
                        keys=[shard_index.stems[i] for i in valid_s1_indices],
                        device=frontend_build_device,
                        num_workers=max(1, int(tcfg.num_workers)),
                        unlink_after_tar=False,
                        quantize_u8=want_u8_frontend,
                    )
                    if frontend_build_device != device:
                        model.frontend.to(device)
                    audio_cache_info = {"mode": "frontend_mmap", **fe_meta}
                elif opus_s1.frontend_mmap is None and s1_cache_mode == "pcm_mmap":
                    audio_cache_info = _maybe_build_pcm_mmap(
                        opus_s1,
                        cache_mode="pcm_mmap",
                        mmap_dir=cache_root / "s1_pcm_mmap",
                        keys=[shard_index.stems[i] for i in valid_s1_indices],
                        num_workers=max(1, int(tcfg.num_workers)),
                        evict_source_tars=False,
                    )
                elif not audio_cache_info:
                    audio_cache_info = {"mode": "frontend_mmap" if opus_s1.frontend_mmap is not None else "tar_index"}
                audio_cache_info["index_memory_bytes"] = opus_s1.index_memory_bytes()
                if opus_s1.pcm_mmap is not None:
                    opus_s1.pcm_mmap._mm = None
                opus_s1.close()

            # 4. Deterministic zero-leakage Stage-1 train/val split + optional scaling subsampling + train-only TeacherWhitener
            train_s1_indices, val_s1_indices = split_stage1_train_val_indices(
                valid_s1_indices,
                shard_index.stems,
                union_rows=resolved_union,
                val_frac=tcfg.val_frac,
                seed=tcfg.seed,
            )
            n_train_full = len(train_s1_indices)
            train_s1_indices = subsample_stage1_train_indices(
                train_s1_indices,
                data_fraction=tcfg.data_fraction,
                max_train_tracks=tcfg.max_train_tracks,
                seed=tcfg.seed,
            )
            n_train = len(train_s1_indices)
            n_train_s1_actual = n_train
            n_val_s1_actual = len(val_s1_indices)
            if n_train < n_train_full:
                log.info(
                    "Stage-1 scaling subsample: %d / %d train tracks (data_fraction=%.4f, max_train_tracks=%s, val=%d untouched)",
                    n_train,
                    n_train_full,
                    float(tcfg.data_fraction),
                    tcfg.max_train_tracks,
                    len(val_s1_indices),
                )
            B = min(micro_bs, n_train)
            if int(tcfg.stage1_chunks_per_track) == 2:
                if (B % 2) != 0:
                    B -= 1
                if B < 2:
                    raise ValueError(f"stage1_chunks_per_track=2 requires even batch size >= 2, got micro_bs={micro_bs}, n_train={n_train}")

            s1_teacher_weights: dict[str, float] = {}
            if tcfg.stage1_w_mulan is not None:
                s1_teacher_weights["mulan"] = float(tcfg.stage1_w_mulan)
            if tcfg.stage1_w_clap2 is not None:
                s1_teacher_weights["clap2"] = float(tcfg.stage1_w_clap2)
            if float(tcfg.stage1_w_clap2_l) > 0.0:
                s1_teacher_weights["clap2_l"] = float(tcfg.stage1_w_clap2_l)
            s1_weight_floors: dict[str, float] = {}
            if tcfg.stage1_min_eff_weight_mulan is not None:
                s1_weight_floors["mulan"] = float(tcfg.stage1_min_eff_weight_mulan)
            if tcfg.stage1_min_eff_weight_clap2 is not None:
                s1_weight_floors["clap2"] = float(tcfg.stage1_min_eff_weight_clap2)
            if tcfg.stage1_min_eff_weight_clap2_l is not None:
                s1_weight_floors["clap2_l"] = float(tcfg.stage1_min_eff_weight_clap2_l)
            s1_lv_hi: dict[str, float] = {}
            if tcfg.stage1_log_var_hi_mulan is not None:
                s1_lv_hi["mulan"] = float(tcfg.stage1_log_var_hi_mulan)
            if tcfg.stage1_log_var_hi_clap2 is not None:
                s1_lv_hi["clap2"] = float(tcfg.stage1_log_var_hi_clap2)
            if tcfg.stage1_log_var_hi_clap2_l is not None:
                s1_lv_hi["clap2_l"] = float(tcfg.stage1_log_var_hi_clap2_l)
            crit1 = EncoderV2Stage1Loss(
                teacher_weights=s1_teacher_weights or None,
                weight_floors=s1_weight_floors or None,
                log_var_upper_bounds=s1_lv_hi or None,
                w_clap2_l=float(tcfg.stage1_w_clap2_l),
                dispersive_weight=tcfg.dispersive_weight,
                mulan_dispersive_weight=tcfg.mulan_dispersive_weight,
                clap2_dispersive_weight=tcfg.clap2_dispersive_weight,
                rel_cos_weight=float(tcfg.stage1_rel_cos_weight),
                rel_cos_loss_type=str(tcfg.stage1_rel_cos_loss_type),
                koleo_weight=float(tcfg.stage1_koleo_weight),
                koleo_heads=tuple(tcfg.stage1_koleo_heads),
                rel_kl_weight=float(tcfg.stage1_rel_kl_weight),
                rel_kl_temp=float(tcfg.stage1_rel_kl_temp),
                cross_head_cov_weight=float(tcfg.stage1_cross_head_cov_weight),
                vicreg_var_weight=float(tcfg.stage1_vicreg_var_weight),
                vicreg_var_gamma=float(tcfg.stage1_vicreg_var_gamma),
                chunk_consistency_weight=float(tcfg.stage1_chunk_consistency_weight),
                chunk_consistency_heads=tuple(tcfg.stage1_chunk_consistency_heads),
                acoustic_mrl_weight=tcfg.acoustic_mrl_weight,
                acoustic_mrl_dispersive_weight=tcfg.acoustic_mrl_dispersive_weight,
            ).to(device)
            use_polish_groups = (
                bool(tcfg.init_from_stage1)
                or int(tcfg.warmstart_freeze_trunk_steps) > 0
                or abs(float(tcfg.new_head_lr_mult) - 1.0) > 1e-12
            )
            opt1 = build_v2_adamw(
                model,
                crit1,
                lr=tcfg.lr_stage1,
                weight_decay=tcfg.weight_decay,
                stage="stage1",
                exclude_cf_in_stage1=bool(tcfg.exclude_cf_in_stage1),
                new_head_lr_mult=float(tcfg.new_head_lr_mult),
                separate_new_head_groups=use_polish_groups,
            )
            if tcfg.init_from_stage1 or int(tcfg.warmstart_freeze_trunk_steps) > 0:
                sched1 = build_stage1_warmstart_cosine_scheduler(
                    opt1,
                    warmup_steps=tcfg.warmup_steps,
                    total_steps=tcfg.total_steps_stage1,
                    freeze_trunk_steps=int(tcfg.warmstart_freeze_trunk_steps),
                )
            else:
                sched1 = build_wsd_scheduler(opt1, warmup_steps=tcfg.warmup_steps, total_steps=tcfg.total_steps_stage1)
            ema = UnwrappedModelEMA(
                model_exec,
                decay=tcfg.ema_decay,
                skip_prefixes=("cf_branch.",) if bool(tcfg.exclude_cf_in_stage1) else (),
            )
            spec_aug = FeatureSpecAugment(SpecAugmentConfig()).to(device)
            tail_spec_aug_mod: FeatureSpecAugment | None = (
                FeatureSpecAugment(
                    SpecAugmentConfig(
                        p_apply=0.50,
                        n_freq_masks=1,
                        max_freq_width=8,
                        n_time_masks=1,
                        max_time_width=48,
                    )
                ).to(device)
                if tcfg.tail_spec_aug
                else None
            )
            mastering_aug = CommercialMasteringAugmentor(CommercialMasteringAugConfig(), seed=tcfg.seed)
            spectral_aug_cfg = SpectralMasteringAugConfig()
            spectral_aug_gen = torch.Generator(device="cpu")
            spectral_aug_gen.manual_seed(int(tcfg.seed))
            v22_input_aug: Stage1LoudnessEQAugment | None = (
                Stage1LoudnessEQAugment(
                    Stage1LoudnessEQAugConfig(
                        loudness_jitter_db=(-abs(float(tcfg.loudness_jitter_db)), abs(float(tcfg.loudness_jitter_db))),
                        eq_tilt_db=(-abs(float(tcfg.eq_tilt_db)), abs(float(tcfg.eq_tilt_db))),
                    )
                ).to(device).train()
                if ver in ("v2.2", "v2.3", "v2.3.1")
                else None
            )
            v22_tail_input_aug: Stage1LoudnessEQAugment | None = (
                Stage1LoudnessEQAugment(
                    Stage1LoudnessEQAugConfig.mono_only(p_mono_fold=float(tcfg.tail_mono_fold_prob))
                ).to(device).train()
                if float(tcfg.tail_mono_fold_prob) > 0.0
                else None
            )

            start_step = 0
            resume_extra_s1: dict[str, Any] = {}
            ckpt_whitener: TeacherWhitener | TeacherZCAWhitener | None = stage1_whitener
            if tcfg.resume_from:
                resume_p = _resolve_resume_ckpt_path(tcfg.resume_from, tcfg.hf_repo, work_d / "s1_resume_hf")
                meta = load_v2_checkpoint(
                    resume_p,
                    model=model,
                    optimizer=opt1,
                    scheduler=sched1,
                    criterion=crit1,
                    ema=ema,
                    restore_rng=True,
                    map_location=device,
                )
                start_step = int(meta["step"])
                extra_m = meta.get("extra") or {}
                resume_extra_s1 = dict(extra_m)
                if tcfg.use_teacher_whitener and ckpt_whitener is None:
                    ckpt_whitener, wp_loaded = _reload_and_validate_resume_whitener(
                        resume_p, extra_m, tcfg, work_d
                    )
                    log.info("Reloaded & validated Stage-1 resume teacher whitener from %s", wp_loaded)
                log.info("Resumed Stage-1 checkpoint from %s at step %d", resume_p, start_step)
            elif tcfg.init_from_stage1:
                init_p = _resolve_resume_ckpt_path(tcfg.init_from_stage1, tcfg.hf_repo, work_d / "s1_init_hf")
                init_info = init_stage1_from_checkpoint(
                    model,
                    init_p,
                    use_ema=bool(tcfg.init_from_stage1_use_ema),
                    allow_cf_branch_mismatch=bool(tcfg.exclude_cf_in_stage1),
                )
                ema = UnwrappedModelEMA(
                    model_exec,
                    decay=tcfg.ema_decay,
                    skip_prefixes=("cf_branch.",) if bool(tcfg.exclude_cf_in_stage1) else (),
                )
                ckpt_whitener = None
                start_step = 0
                log.info(
                    "Initialized Stage-1 polish from %s (loaded=%d/%d, used_ema=%s, new_keys=%d, cf_reinit=%d, new_head_lr_mult=%.2f, freeze_trunk_steps=%d, step=0, fresh cosine/optimizer)",
                    init_p,
                    init_info["n_loaded"],
                    init_info["n_expected"],
                    init_info["used_ema"],
                    len(init_info["new_module_keys"]),
                    len(init_info["reinitialized_cf_keys"]),
                    float(tcfg.new_head_lr_mult),
                    int(tcfg.warmstart_freeze_trunk_steps),
                )
            elif tcfg.warm_start_from:
                ws_p = _resolve_resume_ckpt_path(tcfg.warm_start_from, tcfg.hf_repo, work_d / "s1_warmstart_hf")
                ws_info = warm_start_stage1_weights(
                    model,
                    ws_p,
                    reset_heads=bool(tcfg.warm_start_reset_heads),
                )
                ema = UnwrappedModelEMA(
                    model_exec,
                    decay=tcfg.ema_decay,
                    skip_prefixes=("cf_branch.",) if bool(tcfg.exclude_cf_in_stage1) else (),
                )
                ckpt_whitener = None
                start_step = 0
                log.info(
                    "Warm-started Stage-1 weights from %s (loaded=%d/%d, ema_shadow=%d, reset_mods=%d, start_step=0, fresh optimizer/WSD/ZCA whitener)",
                    ws_p,
                    ws_info["n_loaded"],
                    ws_info["n_expected"],
                    ws_info["n_ema_shadow_keys"],
                    ws_info["n_reset_mods"],
                )

            whitener: TeacherWhitener | TeacherZCAWhitener | None = None
            whitener_path: Path | None = None
            whitener_extra: dict[str, Any] = {}
            if tcfg.use_teacher_whitener:
                s1_train_loud_norm_mask = (
                    shard_index.get_loudness_norm_mask(train_s1_indices)
                    if (bool(tcfg.whitener_use_loudness_norm_mask) and hasattr(shard_index, "get_loudness_norm_mask"))
                    else None
                )
                n_train_loud_norm = int(np.sum(s1_train_loud_norm_mask)) if s1_train_loud_norm_mask is not None else 0
                if ckpt_whitener is not None:
                    whitener = ckpt_whitener
                else:
                    w_keys = (
                        WHITENED_TEACHER_KEYS_V22
                        if (ver in ("v2.2", "v2.3", "v2.3.1") or tcfg.whitener_mode == "zca")
                        else WHITENED_TEACHER_KEYS
                    )
                    w_eps_by_key = (
                        {"omar_*": float(tcfg.whitener_omar_zca_eps_ratio)}
                        if tcfg.whitener_omar_zca_eps_ratio is not None
                        else None
                    )
                    whitener = fit_stage1_teacher_whitener(
                        shard_index,
                        train_s1_indices,
                        val_indices=val_s1_indices,
                        keys=w_keys,
                        drop_pc1=tcfg.whitener_drop_pc1,
                        whitener_mode=tcfg.whitener_mode,
                        remove_loudness_pc=tcfg.whitener_remove_loudness_pc,
                        zca_eps_ratio=tcfg.whitener_zca_eps_ratio,
                        zca_eps_ratio_by_key=w_eps_by_key,
                        zca_power=tcfg.whitener_zca_power,
                        max_loud_w_norm=tcfg.whitener_max_loud_w_norm,
                        per_slot=tcfg.whitener_per_slot,
                        use_loudness_norm_mask=bool(tcfg.whitener_use_loudness_norm_mask),
                        loudness_norm_mask=(s1_train_loud_norm_mask if n_train_loud_norm > 0 else None),
                        seed=tcfg.seed,
                    )
                whitener_path = whitener.save(work_d / "stage1_teacher_whitener.npz")
                w_mode = getattr(whitener, "mode", "pc1")
                w_rm_loud = bool(getattr(whitener, "remove_loudness_pc", False))
                w_per_slot = bool(getattr(whitener, "per_slot", False))
                whitener_extra = {
                    "teacher_whitener_path": str(whitener_path),
                    "teacher_whitener_keys": sorted(whitener.stats.keys()),
                    "teacher_whitener_mode": w_mode,
                    "teacher_whitener_remove_loudness_pc": w_rm_loud,
                    "teacher_whitener_per_slot": w_per_slot,
                    "teacher_whitener_drop_pc1": bool(whitener.drop_pc1),
                    "n_train_s1": len(train_s1_indices),
                    "n_val_s1": len(val_s1_indices),
                    "n_train_loudness_normalized": n_train_loud_norm,
                }
                whitener_info = {
                    "enabled": True,
                    "mode": w_mode,
                    "remove_loudness_pc": w_rm_loud,
                    "per_slot": w_per_slot,
                    "keys": sorted(whitener.stats.keys()),
                    "drop_pc1": bool(whitener.drop_pc1),
                    "path": str(whitener_path),
                    "n_train_fit": len(train_s1_indices),
                    "n_val_held_out": len(val_s1_indices),
                    "n_train_loudness_normalized": n_train_loud_norm,
                }
                if tcfg.push_checkpoints_to_hf:
                    _enqueue_hf_push(whitener_path)

            whitener_dev_cache: dict[tuple[str, str], Any] = {}

            # 5. Persistent DataLoader (strict random_crop=False!) + optional RollingRamSlabPool + AsyncCUDAPrefetcher
            fe_cache_s1: DiskFrontendMmapCache | None = None
            if isinstance(opus_s1, DiskFrontendMmapCache):
                fe_cache_s1 = opus_s1
            elif isinstance(opus_s1, ShmOpusCache) and opus_s1.frontend_mmap is not None:
                fe_cache_s1 = opus_s1.frontend_mmap

            ram_slab_pool: RollingRamSlabPool | None = None
            slab_mode = str(tcfg.ram_slab_mode or "auto").strip().lower()
            want_ram_slab = False
            if fe_cache_s1 is not None and fe_cache_s1.n_samples == n_samples:
                if slab_mode == "on":
                    want_ram_slab = True
                elif slab_mode == "auto" and fe_cache_s1.use_u8:
                    tot_ram = _system_total_ram_bytes()
                    cache_b = len(train_s1_indices) * (
                        fe_cache_s1.feats_u8_row_bytes + fe_cache_s1.scales_row_bytes + fe_cache_s1.aux_row_bytes
                    )
                    want_ram_slab = (device.type == "tpu") or (tot_ram > 0 and cache_b > int(0.55 * tot_ram))
            if want_ram_slab and fe_cache_s1 is not None:
                train_stems_s1 = [shard_index.stems[i] for i in train_s1_indices]
                s1_total = int(tcfg.total_steps_stage1)
                tail_frac = max(0.0, min(1.0, float(tcfg.unmasked_tail_frac)))
                tail_start = int(s1_total * (1.0 - tail_frac)) if tail_frac > 0.0 else None
                if "ram_slab_rotations" in resume_extra_s1:
                    init_rot = int(resume_extra_s1["ram_slab_rotations"])
                else:
                    init_rot = RollingRamSlabPool.expected_rotations_at_step(
                        int(start_step),
                        swap_every_steps=int(tcfg.ram_slab_swap_steps),
                        n_slabs=int(tcfg.ram_slab_k),
                        tail_start_step=tail_start,
                        total_steps=s1_total,
                    )
                ram_slab_pool = RollingRamSlabPool(
                    fe_cache_s1,
                    train_stems_s1,
                    n_slabs=int(tcfg.ram_slab_k),
                    active_slabs=int(tcfg.ram_slab_active),
                    swap_every_steps=int(tcfg.ram_slab_swap_steps),
                    tail_start_step=tail_start,
                    total_steps=s1_total,
                    block_size=int(tcfg.ram_slab_block_size),
                    seed=tcfg.seed,
                    start_rotation=init_rot,
                )
                ram_slab_info = ram_slab_pool.summary()

            s1_post_bwd_step: CompiledPostBackwardStep | None = (
                CompiledPostBackwardStep(
                    opt1,
                    model,
                    ema=ema,
                    grad_clip=tcfg.grad_clip,
                    skip_ema_prefixes=("cf_branch.",) if bool(tcfg.exclude_cf_in_stage1) else (),
                    compile_backend=("tpu" if device.type == "tpu" else ("inductor" if device.type == "cuda" else None)),
                    compile_mode=tcfg.compile_mode,
                )
                if (bool(tcfg.compiled_post_bwd) and bool(tcfg.use_compile) and device.type in ("tpu", "cuda"))
                else None
            )
            s1_compiled_whitener = (
                CompiledTeacherWhitener(whitener).to(device)
                if (whitener is not None and getattr(whitener, "stats", None))
                else None
            )
            s1_fwd_loss_mod = Stage1ForwardLossModule(
                model,
                crit1,
                input_aug=v22_input_aug,
                spec_aug=spec_aug,
                tail_input_aug=v22_tail_input_aug,
                tail_spec_aug=tail_spec_aug_mod,
                teacher_whitener=s1_compiled_whitener,
                input_dtype=stage_amp_dtype,
            )
            use_single_graph_s1 = (
                device.type == "tpu"
                and bool(tcfg.use_compile)
                and bool(tcfg.compiled_post_bwd)
                and s1_post_bwd_step is not None
                and (v22_input_aug is not None or not tcfg.use_mastering_aug)
                and not bool(model.grad_checkpoint)
            )
            s1_single_graph: CompiledSingleGraphStage1Step | None = (
                CompiledSingleGraphStage1Step(
                    s1_fwd_loss_mod,
                    s1_post_bwd_step,
                    amp_dtype=stage_amp_dtype,
                    compile_backend="tpu",
                    compile_mode=tcfg.compile_mode,
                )
                if use_single_graph_s1
                else None
            )
            if s1_single_graph is not None:
                s1_step_exec = s1_fwd_loss_mod
                s1_step_compile_info = {
                    "requested": True,
                    "enabled": True,
                    "mode": "tpu_single_graph",
                    "reason": "compiled_tpu_single_graph",
                }
            else:
                s1_step_exec, s1_step_compile_info = maybe_compile_model(
                    s1_fwd_loss_mod,
                    enable_compile=tcfg.use_compile,
                    compile_mode=tcfg.compile_mode,
                    device=device,
                )
            use_fused_s1_step = (bool(s1_step_compile_info.get("enabled")) or device.type == "xla") and (
                v22_input_aug is not None or not tcfg.use_mastering_aug
            )
            s1_defer_u8 = bool(device.type == "tpu" and use_fused_s1_step)
            use_paired_chunks = int(tcfg.stage1_chunks_per_track) == 2
            s1_train_ds = Stage1Wave3Dataset(
                opus_s1,
                shard_index,
                train_s1_indices,
                n_samples=n_samples,
                random_crop=False,
                seed=tcfg.seed,
                ram_slab_pool=ram_slab_pool,
                defer_u8_dequant=s1_defer_u8,
                emit_pair_metadata=use_paired_chunks,
            )
            # In-process (`num_workers=0`) when backed by `RollingRamSlabPool` or native `torch_tpu` `uint8`
            # cache so forked workers never duplicate host RAM or evict active slabs (`AsyncCUDAPrefetcher`'s
            # background thread overlaps uint8 H2D with TPU compute in-process!).
            s1_dl_workers = (
                0
                if (ram_slab_pool is not None or (device.type == "tpu" and getattr(s1_train_ds, "_fe_use_u8", False)))
                else int(tcfg.num_workers)
            )
            s1_train_wave4_mask = (
                shard_index.get_wave4_mask(train_s1_indices)
                if (float(tcfg.wave4_upsample_factor) > 1.0 + 1e-9 and hasattr(shard_index, "get_wave4_mask"))
                else None
            )
            s1_batch_sampler: (
                RollingSlabBatchSampler
                | DeterministicWave4UpsampledBatchSampler
                | PairedChunkStage1BatchSampler
                | None
            )
            if use_paired_chunks:
                s1_batch_sampler = PairedChunkStage1BatchSampler(
                    s1_train_ds.track_keys,
                    batch_size=B,
                    wave4_mask=s1_train_wave4_mask,
                    wave4_upsample_factor=float(tcfg.wave4_upsample_factor),
                    pool=ram_slab_pool,
                    batches_per_epoch=(
                        max(1024, int(tcfg.ram_slab_swap_steps) * max(1, grad_accum))
                        if ram_slab_pool is not None
                        else None
                    ),
                    seed=tcfg.seed,
                )
            elif ram_slab_pool is not None:
                s1_batch_sampler = RollingSlabBatchSampler(
                    ram_slab_pool,
                    batch_size=B,
                    batches_per_epoch=max(1024, int(tcfg.ram_slab_swap_steps) * max(1, grad_accum)),
                    wave4_mask=s1_train_wave4_mask,
                    wave4_upsample_factor=float(tcfg.wave4_upsample_factor),
                    seed=tcfg.seed,
                )
            elif (
                float(tcfg.wave4_upsample_factor) > 1.0 + 1e-9
                and s1_train_wave4_mask is not None
                and bool(np.any(s1_train_wave4_mask))
                and not bool(np.all(s1_train_wave4_mask))
            ):
                s1_batch_sampler = DeterministicWave4UpsampledBatchSampler(
                    len(train_s1_indices),
                    batch_size=B,
                    wave4_mask=s1_train_wave4_mask,
                    wave4_upsample_factor=float(tcfg.wave4_upsample_factor),
                    seed=tcfg.seed,
                    drop_last=True,
                )
            else:
                s1_batch_sampler = None
            if s1_batch_sampler is not None and resume_extra_s1.get("s1_batch_sampler_state"):
                s1_batch_sampler.load_state_dict(resume_extra_s1["s1_batch_sampler_state"])
            # Capture pristine pre-prefetcher sampler state BEFORE `AsyncCUDAPrefetcher` starts
            # preloading (CUDA `_preload`) or spawning `_bg_thread` (TPU) during `maybe_compile_model`!
            init_s1_sampler_state = s1_batch_sampler.state_dict() if s1_batch_sampler is not None else None
            s1_loader = build_async_dataloader(
                s1_train_ds,
                batch_size=B,
                num_workers=s1_dl_workers,
                prefetch_factor=int(tcfg.prefetch_factor),
                shuffle=True,
                drop_last=True,
                seed=tcfg.seed,
                device=device,
                batch_sampler=s1_batch_sampler,
                collate_fn=collate_stage1_paired_chunks if use_paired_chunks else None,
            )
            if s1_batch_sampler is None and getattr(s1_loader, "generator", None) is not None:
                _gen_st = resume_extra_s1.get("s1_loader_gen_state")
                if _gen_st is not None:
                    s1_loader.generator.set_state(_gen_st.cpu().to(dtype=torch.uint8))
            init_s1_loader_gen_state = (
                s1_loader.generator.get_state().clone()
                if (s1_batch_sampler is None and getattr(s1_loader, "generator", None) is not None)
                else None
            )
            s1_trainable_params = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not (bool(tcfg.exclude_cf_in_stage1) and n.startswith("cf_branch."))
            ] + [
                p for p in crit1.parameters() if p.requires_grad
            ]
            s1_prefetch = AsyncCUDAPrefetcher(
                s1_loader,
                device,
                sampler=s1_batch_sampler,
                slab_pool=ram_slab_pool,
                defer_u8_dequant=s1_defer_u8,
            )

            def _s1_prepare_batch(
                x_in: Any,
                tgt_b: dict[str, torch.Tensor],
                *,
                apply_augs: bool,
                in_tail: bool = False,
                defer_v22_input_aug: bool = False,
                defer_whitener: bool = False,
            ) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
                tgt_w = (
                    tgt_b
                    if (defer_whitener and s1_compiled_whitener is not None)
                    else apply_teacher_whitener_torch(tgt_b, whitener, device_cache=whitener_dev_cache)
                )
                if isinstance(x_in, dict) and "feats_u8" in x_in and "feats_lo_sc" in x_in and "aux_stats" in x_in:
                    if defer_v22_input_aug:
                        return None, x_in["aux_stats"], tgt_w, x_in["feats_u8"], x_in["feats_lo_sc"]
                    lo_sc = x_in["feats_lo_sc"].float()
                    f_deq = x_in["feats_u8"].float() * lo_sc[..., 1:2] + lo_sc[..., 0:1]
                    x_in = {"feats": f_deq, "aux_stats": x_in["aux_stats"]}
                if isinstance(x_in, dict) and "feats" in x_in and "aux_stats" in x_in:
                    f_b = x_in["feats"]
                    a_b = x_in["aux_stats"]
                    if in_tail:
                        if tcfg.use_mastering_aug and v22_tail_input_aug is not None and not defer_v22_input_aug:
                            f_b, a_b, tgt_aug, _loud_mask = v22_tail_input_aug(f_b, a_b, tgt_w)
                            assert tgt_aug is not None
                            tgt_w = tgt_aug
                    elif apply_augs and tcfg.use_mastering_aug:
                        if v22_input_aug is not None:
                            if not defer_v22_input_aug:
                                f_b, a_b, tgt_aug, _loud_mask = v22_input_aug(f_b, a_b, tgt_w)
                                assert tgt_aug is not None
                                tgt_w = tgt_aug
                        else:
                            f_b, a_b, tgt_w, _loud_mask = apply_stage1_frontend_augs(
                                f_b, a_b, tgt_w, cfg=spectral_aug_cfg, generator=spectral_aug_gen
                            )
                    return f_b, a_b, tgt_w, None, None
                wav_b = x_in
                if (not in_tail) and apply_augs and tcfg.use_mastering_aug and v22_input_aug is None:
                    wav_b, tgt_w, _loud_mask = apply_stage1_waveform_augs(wav_b, tgt_w, mastering_aug)
                with torch.no_grad():
                    f_b, a_b = model.frontend(wav_b)
                if in_tail:
                    if tcfg.use_mastering_aug and v22_tail_input_aug is not None and not defer_v22_input_aug:
                        f_b, a_b, tgt_aug, _loud_mask = v22_tail_input_aug(f_b, a_b, tgt_w)
                        assert tgt_aug is not None
                        tgt_w = tgt_aug
                elif apply_augs and tcfg.use_mastering_aug and v22_input_aug is not None and not defer_v22_input_aug:
                    f_b, a_b, tgt_aug, _loud_mask = v22_input_aug(f_b, a_b, tgt_w)
                    assert tgt_aug is not None
                    tgt_w = tgt_aug
                return f_b, a_b, tgt_w, None, None

            def _run_s1_accum_step(
                *,
                apply_augs: bool,
                use_fused_now: bool,
                in_tail: bool,
                want_metrics: bool,
                error_if_nonfinite: bool,
                step_ema: UnwrappedModelEMA | None,
            ) -> dict[str, Any]:
                active_eager_spec_aug = tail_spec_aug_mod if in_tail else spec_aug
                fused_input_aug = bool(
                    tcfg.use_mastering_aug
                    and (
                        (v22_tail_input_aug is not None)
                        if in_tail
                        else (apply_augs and v22_input_aug is not None)
                    )
                )
                fused_spec_aug = bool((tail_spec_aug_mod is not None) if in_tail else True)
                if s1_single_graph is not None and use_fused_now and (step_ema is ema):
                    raw_drop_now = float(getattr(getattr(model, "_orig_mod", model), "drop_ratio", 0.0))
                    need_tail_subsplit = bool(in_tail or raw_drop_now <= 0.0)
                    tail_subsplit = (
                        select_tpu_tail_subsplit(gpu_name, vram_gb, B)
                        if (need_tail_subsplit and device.type == "tpu")
                        else 1
                    )
                    n_sub_total = max(1, grad_accum) * tail_subsplit
                    loss_scale = 1.0 / float(n_sub_total)
                    for mb in range(max(1, grad_accum)):
                        x_b, tgt_b = s1_prefetch.next_batch()
                        f_b, a_b, tgt_w, f_u8, f_sc = _s1_prepare_batch(
                            x_b,
                            tgt_b,
                            apply_augs=apply_augs,
                            in_tail=in_tail,
                            defer_v22_input_aug=True,
                            defer_whitener=True,
                        )
                        if tail_subsplit <= 1:
                            s1_single_graph.run_microbatch(
                                feats=f_b,
                                feats_u8=f_u8,
                                feats_lo_sc=f_sc,
                                aux_stats=a_b,
                                targets=tgt_w,
                                is_first=(mb == 0),
                                loss_scale=loss_scale,
                                apply_input_aug=fused_input_aug,
                                apply_spec_aug=fused_spec_aug,
                                in_tail=in_tail,
                            )
                        else:
                            if (B % tail_subsplit) != 0:
                                raise ValueError(
                                    f"tail_subsplit={tail_subsplit} must evenly divide micro-batch B={B}"
                                )
                            sub_b = B // tail_subsplit
                            for sub in range(tail_subsplit):
                                s0 = sub * sub_b
                                s1 = s0 + sub_b
                                s1_single_graph.run_microbatch(
                                    feats=None if f_b is None else f_b[s0:s1].contiguous(),
                                    feats_u8=None if f_u8 is None else f_u8[s0:s1].contiguous(),
                                    feats_lo_sc=None if f_sc is None else f_sc[s0:s1].contiguous(),
                                    aux_stats=a_b[s0:s1].contiguous(),
                                    targets=slice_stage1_targets_subbatch(
                                        tgt_w,
                                        s0,
                                        s1,
                                        chunks_per_track=int(tcfg.stage1_chunks_per_track),
                                    ),
                                    is_first=(mb == 0 and sub == 0),
                                    loss_scale=loss_scale,
                                    apply_input_aug=fused_input_aug,
                                    apply_spec_aug=fused_spec_aug,
                                    in_tail=in_tail,
                                )
                    return s1_single_graph.step_optimizer(
                        loss_scale=loss_scale,
                        scheduler=sched1,
                        ema=step_ema,
                        return_metrics=want_metrics,
                        error_if_nonfinite=error_if_nonfinite,
                        pre_step_tpu_sync=True,
                    )
                if grad_accum <= 1:
                    x_b, tgt_b = s1_prefetch.next_batch()
                    f_b, a_b, tgt_w, f_u8, f_sc = _s1_prepare_batch(
                        x_b,
                        tgt_b,
                        apply_augs=apply_augs,
                        in_tail=in_tail,
                        defer_v22_input_aug=use_fused_now,
                        defer_whitener=use_fused_now,
                    )
                    return stage1_v2_train_step(
                        model_exec,
                        crit1,
                        opt1,
                        targets=tgt_w,
                        feats=f_b,
                        feats_u8=f_u8,
                        feats_lo_sc=f_sc,
                        aux_stats=a_b,
                        spec_aug=None if use_fused_now else active_eager_spec_aug,
                        compiled_step_module=s1_step_exec if use_fused_now else None,
                        apply_input_aug=bool(use_fused_now and fused_input_aug),
                        apply_spec_aug=bool(use_fused_now and fused_spec_aug),
                        in_tail=in_tail,
                        trainable_params=s1_trainable_params,
                        scheduler=sched1,
                        ema=step_ema,
                        grad_clip=tcfg.grad_clip,
                        amp_dtype=stage_amp_dtype,
                        return_metrics=want_metrics,
                        error_if_nonfinite=error_if_nonfinite,
                        post_bwd_step=s1_post_bwd_step if (step_ema is ema) else None,
                    )
                loss_scale = 1.0 / float(grad_accum)
                active_post_bwd = s1_post_bwd_step if (step_ema is ema) else None
                compiled_accum_active = bool(use_fused_now and active_post_bwd is not None)
                mb_loss_sum: torch.Tensor | None = None
                mb_metric_sums: dict[str, float] = {}
                mb_metric_counts: dict[str, int] = {}
                last_res: dict[str, Any] = {}
                for mb in range(grad_accum):
                    is_first = mb == 0
                    is_last = mb == (grad_accum - 1)
                    # Keep `use_fused_now` active across ALL microbatches (including log steps) so TPU/CUDA
                    # executes compiled graphs without compiling a duplicate unfused graph;
                    # `eff_loss_t` averages `loss_total` across all microbatches on `is_last`.
                    # On unfused eager steps (`not use_fused_now`), collect & average per-head metrics across all microbatches.
                    mb_fused = use_fused_now
                    mb_metrics = (want_metrics and is_last) if mb_fused else want_metrics
                    x_b, tgt_b = s1_prefetch.next_batch()
                    f_b, a_b, tgt_w, f_u8, f_sc = _s1_prepare_batch(
                        x_b,
                        tgt_b,
                        apply_augs=apply_augs,
                        in_tail=in_tail,
                        defer_v22_input_aug=mb_fused,
                        defer_whitener=mb_fused,
                    )
                    last_res = stage1_v2_train_step(
                        model_exec,
                        crit1,
                        opt1,
                        targets=tgt_w,
                        feats=f_b,
                        feats_u8=f_u8,
                        feats_lo_sc=f_sc,
                        aux_stats=a_b,
                        spec_aug=None if mb_fused else active_eager_spec_aug,
                        compiled_step_module=s1_step_exec if mb_fused else None,
                        apply_input_aug=bool(mb_fused and fused_input_aug),
                        apply_spec_aug=bool(mb_fused and fused_spec_aug),
                        in_tail=in_tail,
                        trainable_params=s1_trainable_params,
                        scheduler=sched1 if is_last else None,
                        ema=step_ema if is_last else None,
                        grad_clip=tcfg.grad_clip,
                        amp_dtype=stage_amp_dtype,
                        return_metrics=mb_metrics,
                        error_if_nonfinite=error_if_nonfinite and is_last,
                        zero_grad=is_first,
                        step_optimizer=is_last,
                        loss_scale=loss_scale,
                        prior_loss_tensor=(None if compiled_accum_active else (mb_loss_sum if is_last else None)),
                        post_bwd_step=active_post_bwd if (compiled_accum_active or is_last) else None,
                    )
                    if not is_last and not compiled_accum_active:
                        lt_mb = last_res.get("_loss_tensor")
                        if isinstance(lt_mb, torch.Tensor):
                            mb_loss_sum = lt_mb if mb_loss_sum is None else (mb_loss_sum + lt_mb)
                    if want_metrics and not mb_fused:
                        for mk, mv in last_res.items():
                            if mk in ("grad_norm", "ema_decay", "skipped_nonfinite_step") or mk.startswith("_"):
                                continue
                            if isinstance(mv, (int, float)) and not isinstance(mv, bool) and math.isfinite(float(mv)):
                                mb_metric_sums[mk] = mb_metric_sums.get(mk, 0.0) + float(mv)
                                mb_metric_counts[mk] = mb_metric_counts.get(mk, 0) + 1
                if want_metrics and not use_fused_now and mb_metric_sums:
                    for mk, s_val in mb_metric_sums.items():
                        cnt = mb_metric_counts.get(mk, 1)
                        if mk != "loss_total" or "loss_total" not in last_res:
                            last_res[mk] = s_val / float(max(1, cnt))
                return last_res

            s1_gate_calls = [0]

            def _s1_step_for_gate() -> dict[str, Any]:
                # Preflight warmup + MFU execute the EXACT real Stage-1 compiled graph INCLUDING EMA + post-bwd step!
                s1_gate_calls[0] += 1
                want_metrics = s1_gate_calls[0] <= max(1, int((preflight_cfg.warmup_steps if preflight_cfg else 3)))
                pf_in_tail = _is_stage1_preflight_in_tail(
                    model,
                    start_step=start_step,
                    total_steps=tcfg.total_steps_stage1,
                    tail_frac=tcfg.unmasked_tail_frac,
                )
                return _run_s1_accum_step(
                    apply_augs=not pf_in_tail,
                    use_fused_now=use_fused_s1_step,
                    in_tail=pf_in_tail,
                    want_metrics=want_metrics,
                    error_if_nonfinite=False,
                    step_ema=ema,
                )

            def _s1_deterministic_resume_step() -> dict[str, float]:
                # Indexed via torch.randint (atomically saved/restored by save_v2_checkpoint -> exact Check 3!).
                # Use a private dataset handle so we NEVER race with `AsyncCUDAPrefetcher._bg_thread` fds!
                sel_pos = torch.randint(0, n_train, (B,)).tolist()
                resume_ds = Stage1Wave3Dataset(
                    opus_s1,
                    shard_index,
                    train_s1_indices,
                    n_samples=n_samples,
                    random_crop=False,
                    seed=tcfg.seed,
                    ram_slab_pool=ram_slab_pool,
                    defer_u8_dequant=bool(s1_single_graph is not None and s1_defer_u8),
                    emit_pair_metadata=use_paired_chunks,
                )
                try:
                    items = [resume_ds[p] for p in sel_pos]
                finally:
                    resume_ds.close_worker_handles()
                x_b, tgt_b = assemble_stage1_resume_batch(
                    items,
                    device=device,
                    defer_u8_dequant=bool(s1_single_graph is not None and s1_defer_u8),
                    use_paired_chunks=use_paired_chunks,
                )
                if s1_single_graph is not None:
                    pf_in_tail = _is_stage1_preflight_in_tail(
                        model,
                        start_step=start_step,
                        total_steps=tcfg.total_steps_stage1,
                        tail_frac=tcfg.unmasked_tail_frac,
                    )
                    f_b, a_b, tgt_w, f_u8, f_sc = _s1_prepare_batch(
                        x_b,
                        tgt_b,
                        apply_augs=not pf_in_tail,
                        in_tail=pf_in_tail,
                        defer_v22_input_aug=True,
                        defer_whitener=True,
                    )
                    fused_in_aug = bool(
                        tcfg.use_mastering_aug
                        and ((v22_tail_input_aug is not None) if pf_in_tail else (v22_input_aug is not None))
                    )
                    fused_sp_aug = bool((tail_spec_aug_mod is not None) if pf_in_tail else True)
                    det_subsplit = (
                        select_tpu_tail_subsplit(gpu_name, vram_gb, B)
                        if (pf_in_tail and device.type == "tpu")
                        else 1
                    )
                    if det_subsplit <= 1:
                        s1_single_graph.run_microbatch(
                            feats=f_b,
                            feats_u8=f_u8,
                            feats_lo_sc=f_sc,
                            aux_stats=a_b,
                            targets=tgt_w,
                            is_first=True,
                            loss_scale=1.0,
                            apply_input_aug=fused_in_aug,
                            apply_spec_aug=fused_sp_aug,
                            in_tail=pf_in_tail,
                        )
                    else:
                        if (B % det_subsplit) != 0:
                            raise ValueError(
                                f"det_subsplit={det_subsplit} must evenly divide micro-batch B={B}"
                            )
                        sub_b = B // det_subsplit
                        sub_scale = 1.0 / float(det_subsplit)
                        for sb_i in range(det_subsplit):
                            s0 = sb_i * sub_b
                            s1 = s0 + sub_b
                            sl = slice(s0, s1)
                            s1_single_graph.run_microbatch(
                                feats=f_b[sl].contiguous() if f_b is not None else None,
                                feats_u8=f_u8[sl].contiguous() if f_u8 is not None else None,
                                feats_lo_sc=f_sc[sl].contiguous() if f_sc is not None else None,
                                aux_stats=a_b[sl].contiguous(),
                                targets=slice_stage1_targets_subbatch(
                                    tgt_w,
                                    s0,
                                    s1,
                                    chunks_per_track=int(tcfg.stage1_chunks_per_track),
                                ),
                                is_first=(sb_i == 0),
                                loss_scale=sub_scale,
                                apply_input_aug=fused_in_aug,
                                apply_spec_aug=fused_sp_aug,
                                in_tail=pf_in_tail,
                            )
                    return s1_single_graph.step_optimizer(
                        loss_scale=1.0 / float(max(1, det_subsplit)),
                        scheduler=sched1,
                        ema=ema,
                        return_metrics=True,
                        error_if_nonfinite=False,
                        pre_step_tpu_sync=True,
                    )
                f_b, a_b, tgt_w, _f_u8, _f_sc = _s1_prepare_batch(x_b, tgt_b, apply_augs=False)
                return stage1_v2_train_step(
                    model_exec,
                    crit1,
                    opt1,
                    targets=tgt_w,
                    feats=f_b,
                    aux_stats=a_b,
                    spec_aug=spec_aug,
                    scheduler=sched1,
                    grad_clip=tcfg.grad_clip,
                    amp_dtype=stage_amp_dtype,
                )

            try:
                # Snapshot exact unshifted sampler & host RNG state BEFORE preflight (never read
                # `s1_batch_sampler.state_dict()` directly while `s1_prefetch` has already preloaded 1-3 batches!).
                pre_pf_sampler_state = (
                    s1_prefetch.last_yielded_sampler_state_dict()
                    if s1_batch_sampler is not None
                    else None
                )
                if pre_pf_sampler_state is None:
                    pre_pf_sampler_state = init_s1_sampler_state
                pre_pf_py_rng = random.getstate()
                pre_pf_np_rng = np.random.get_state()
                def _clone_state_obj(obj: Any) -> Any:
                    if isinstance(obj, torch.Tensor):
                        return obj.detach().cpu().clone()
                    if isinstance(obj, dict):
                        return {k: _clone_state_obj(v) for k, v in obj.items()}
                    if isinstance(obj, list):
                        return [_clone_state_obj(v) for v in obj]
                    return copy.deepcopy(obj)

                pre_pf_ema_state = _clone_state_obj(ema.state_dict())

                # Mandatory fail-closed pre-flight gate on REAL union_rows & blocklists!
                pf_report = run_preflight_gate(
                    model=model_exec,
                    criterion=crit1,
                    optimizer=opt1,
                    scheduler=sched1,
                    step_fn=_s1_step_for_gate,
                    resume_step_fn=_s1_deterministic_resume_step,
                    batch_size=B * grad_accum,
                    seq_len=seq_len,
                    stage="stage1",
                    gpu_name=gpu_name,
                    use_fp8=fp8_info["enabled"],
                    preflight_cfg=preflight_cfg
                    or PreflightConfig(
                        preflight_seconds=tcfg.preflight_seconds,
                        min_mfu_pct=tcfg.min_mfu_pct,
                        verify_zero_leakage=True,
                        strict_collapsed=True,
                    ),
                    union_rows=resolved_union,
                    blocklist_paths=resolved_bls,
                    report_path=work_d / "preflight_report.json",
                    post_bwd_step=s1_post_bwd_step,
                    single_graph_step=s1_single_graph,
                )
                ema.load_state_dict(pre_pf_ema_state)
                ema.to(device)
                del pre_pf_ema_state
                if s1_post_bwd_step is not None:
                    s1_post_bwd_step.reset()
                if s1_single_graph is not None:
                    s1_single_graph.rebind()
                # Restore exact pre-preflight sampler & reset prefetcher so Stage-1 loop starts at exact step cursor
                s1_prefetch.close()
                if s1_batch_sampler is not None and pre_pf_sampler_state is not None:
                    s1_batch_sampler.load_state_dict(pre_pf_sampler_state)
                elif (
                    s1_batch_sampler is None
                    and init_s1_loader_gen_state is not None
                    and getattr(s1_loader, "generator", None) is not None
                ):
                    s1_loader.generator.set_state(init_s1_loader_gen_state.clone())
                random.setstate(pre_pf_py_rng)
                np.random.set_state(pre_pf_np_rng)
                s1_prefetch = AsyncCUDAPrefetcher(
                    s1_loader,
                    device,
                    sampler=s1_batch_sampler,
                    slab_pool=ram_slab_pool,
                    defer_u8_dequant=s1_defer_u8,
                )
                mfu_chk = pf_report.get("checks", {}).get("mfu_gate", {})
                log.info(
                    "PREFLIGHT PASSED: dev=%s B=%d (accum=%d eff=%d) model_mfu=%.2f%% hw_mfu=%.2f%% (%.2f/%.2f TFLOPS, %.2f ms/step, %.1f samp/s, compile=%s)",
                    gpu_name,
                    B,
                    grad_accum,
                    B * grad_accum,
                    float(mfu_chk.get("measured_mfu_pct", 0.0)),
                    float(mfu_chk.get("measured_hw_mfu_pct", 0.0)),
                    float(mfu_chk.get("achieved_tflops", 0.0)),
                    float(mfu_chk.get("peak_tflops", 0.0)),
                    float(mfu_chk.get("ms_per_step", 0.0)),
                    float(mfu_chk.get("samples_per_s", 0.0)),
                    "xla"
                    if device.type == "xla"
                    else (
                        s1_step_compile_info.get("mode")
                        if s1_single_graph is not None
                        else (compile_info.get("mode") if compile_info.get("enabled") else "eager")
                    ),
                )
                if tcfg.push_checkpoints_to_hf and (work_d / "preflight_report.json").is_file():
                    _enqueue_hf_push(work_d / "preflight_report.json")
                if tcfg.preflight_only:
                    return {
                        "version": ver,
                        "preflight_only": True,
                        "device": device.type,
                        "accelerator": gpu_name,
                        "micro_batch_size": B,
                        "grad_accum": grad_accum,
                        "effective_batch_size": B * grad_accum,
                        "n_train_s1": n_train_s1_actual,
                        "n_val_s1": n_val_s1_actual,
                        "whitener": whitener_info,
                        "audio_cache": audio_cache_info,
                        "preflight": pf_report,
                    }

                # Stage-1 training loop (zero-sync on non-log steps + fused compiled aug+model+loss!)
                s1_t0 = time.perf_counter()
                s1_log_t0 = s1_t0
                s1_log_steps = 0
                s1_loss_accum: torch.Tensor | None = None
                for step in range(start_step, int(tcfg.total_steps_stage1)):
                    step_num = step + 1
                    is_log_step = (step_num == 1) or (step_num % 500 == 0) or (step_num == int(tcfg.total_steps_stage1))
                    dr = compute_active_drop_ratio(
                        step,
                        tcfg.total_steps_stage1,
                        tcfg.drop_ratio,
                        unmasked_tail_frac=tcfg.unmasked_tail_frac,
                        tail_drop_ratio=tcfg.tail_drop_ratio,
                    )
                    model.set_drop_ratio(dr)
                    in_tail = in_raw_audio_parity_tail(step, tcfg.total_steps_stage1, tail_frac=tcfg.unmasked_tail_frac)
                    step_res = _run_s1_accum_step(
                        apply_augs=not in_tail,
                        use_fused_now=use_fused_s1_step,
                        in_tail=in_tail,
                        want_metrics=is_log_step,
                        error_if_nonfinite=is_log_step,
                        step_ema=ema,
                    )
                    if is_log_step:
                        # Check prior accumulated window BEFORE resetting, plus current step loss & grad_norm!
                        if s1_loss_accum is not None and not bool(torch.isfinite(s1_loss_accum).item()):
                            raise RuntimeError(f"Non-finite Stage-1 accumulated loss detected before log step {step_num}")
                        s1_loss_accum = None
                        last_s1 = step_res
                        lt_now = float(last_s1.get("loss_total", float("nan")))
                        gn_now = float(last_s1.get("grad_norm", 0.0))
                        if not (math.isfinite(lt_now) and math.isfinite(gn_now)) or last_s1.get("skipped_nonfinite_step"):
                            raise RuntimeError(f"Non-finite Stage-1 step at step {step_num}: loss={lt_now}, grad_norm={gn_now}")
                    elif "_loss_tensor" in step_res:
                        lt_t = step_res["_loss_tensor"]
                        s1_loss_accum = lt_t if s1_loss_accum is None else (s1_loss_accum + lt_t)
                        if step_num % 50 == 0:
                            if not bool(torch.isfinite(s1_loss_accum).item()):
                                raise RuntimeError(f"Non-finite Stage-1 loss detected near step {step_num}")
                            s1_loss_accum = None
                    s1_log_steps += 1
                    if is_log_step:
                        now_t = time.perf_counter()
                        dt_win = max(1e-6, now_t - s1_log_t0)
                        ms_step = 1000.0 * dt_win / max(1, s1_log_steps)
                        el_s = now_t - s1_t0
                        rem_steps = int(tcfg.total_steps_stage1) - step_num
                        eta_min = (rem_steps * ms_step / 1000.0) / 60.0
                        log.info(
                            "STAGE1 step=%d/%d loss=%.4f dr=%.2f tail=%s ms/step=%.1f elapsed=%.1fm eta=%.1fm",
                            step_num,
                            int(tcfg.total_steps_stage1),
                            float(last_s1.get("loss_total", float("nan"))),
                            float(dr),
                            bool(in_tail),
                            ms_step,
                            el_s / 60.0,
                            eta_min,
                        )
                        stage1_history.append({
                            "step": step_num,
                            "loss_total": round(float(last_s1.get("loss_total", float("nan"))), 6),
                            "drop_ratio": float(dr),
                            "in_tail": bool(in_tail),
                            "ms_per_step": round(ms_step, 2),
                            "elapsed_s": round(el_s, 1),
                        })
                        s1_log_t0 = now_t
                        s1_log_steps = 0
                    if ram_slab_pool is not None and step_num < int(tcfg.total_steps_stage1):
                        s1_prefetch.rotate_slab_synced(ram_slab_pool, step_num)
                    if int(tcfg.ckpt_every_steps) > 0 and step_num % int(tcfg.ckpt_every_steps) == 0:
                        if s1_loss_accum is not None:
                            if not bool(torch.isfinite(s1_loss_accum).item()):
                                raise RuntimeError(f"Non-finite Stage-1 loss detected before checkpoint at step {step_num}")
                            s1_loss_accum = None
                        ckpt_extra = dict(whitener_extra)
                        if s1_batch_sampler is not None:
                            ckpt_extra["s1_batch_sampler_state"] = (
                                s1_prefetch.last_yielded_sampler_state_dict() or s1_batch_sampler.state_dict()
                            )
                        elif getattr(s1_loader, "generator", None) is not None:
                            ckpt_extra["s1_loader_gen_state"] = s1_loader.generator.get_state().clone()
                        if ram_slab_pool is not None:
                            ckpt_extra["ram_slab_rotations"] = int(ram_slab_pool.rotations_completed)
                        if s1_post_bwd_step is not None:
                            s1_post_bwd_step.sync_optimizer_state_steps()
                        cp = save_v2_checkpoint(
                            work_d / f"stage1_step_{step_num:06d}.pt",
                            model=model,
                            optimizer=opt1,
                            scheduler=sched1,
                            criterion=crit1,
                            ema=ema,
                            step=step_num,
                            stage="stage1",
                            extra=ckpt_extra,
                        )
                        _handle_step_ckpt(cp, push_to_hf=bool(tcfg.push_stage1_ckpt_to_hf))
                if s1_loss_accum is not None and not bool(torch.isfinite(s1_loss_accum).item()):
                    raise RuntimeError("Non-finite Stage-1 loss detected at end of Stage-1 loop")
            finally:
                if s1_post_bwd_step is not None:
                    s1_post_bwd_step.sync_optimizer_state_steps()
                if ram_slab_pool is not None:
                    ram_slab_info = ram_slab_pool.summary()
                s1_prefetch.close()
                if ram_slab_pool is not None:
                    ram_slab_pool.close()
                s1_train_ds.close_worker_handles()
            del s1_prefetch, s1_loader, ram_slab_pool, s1_train_ds

            stage1_wall_s = round(time.perf_counter() - s1_t0, 2)
            log.info("STAGE1 DONE in %.1fm (%.1fs), last_loss=%.4f", stage1_wall_s / 60.0, stage1_wall_s, float(last_s1.get("loss_total", float("nan"))))

            # Stage-1 validation evaluation using the SAME train-fitted TeacherWhitener (zero val refit!)
            if val_s1_indices:
                s1_val_ds = Stage1Wave3Dataset(
                    opus_s1,
                    shard_index,
                    val_s1_indices,
                    n_samples=n_samples,
                    random_crop=False,
                    seed=tcfg.seed + 1,
                )
                val_bs = min(B, len(val_s1_indices))
                s1_val_loader = build_async_dataloader(
                    s1_val_ds,
                    batch_size=val_bs,
                    num_workers=0,
                    shuffle=False,
                    drop_last=False,
                    seed=tcfg.seed + 1,
                    device=device,
                )
                was_train = model.training
                prev_dr = model.drop_ratio
                model.eval()
                model.set_drop_ratio(0.0)
                val_losses: list[float] = []
                val_head_accum: dict[str, list[float]] = {}
                try:
                    with torch.no_grad():
                        for vb_x, vb_tgt in s1_val_loader:
                            x_v = _move_batch_to_device(vb_x, device, convert_int16_wav=True)
                            tgt_v = {k: v.to(device) for k, v in vb_tgt.items()}
                            f_v, a_v, tgt_vw, _f_u8_v, _f_sc_v = _s1_prepare_batch(x_v, tgt_v, apply_augs=False)
                            with torch.amp.autocast(
                                amp_device_type(device),
                                dtype=torch.bfloat16,
                                enabled=(device.type in ("cuda", "tpu", "xla")),
                            ):
                                out_v = model.forward_features(f_v, a_v, return_teacher=True)
                                lv, mv = crit1(out_v, tgt_vw, return_metrics=True)
                            val_losses.append(float(lv.item()))
                            for mk, mval in mv.items():
                                if mk.startswith("loss_") and mk != "loss_total":
                                    val_head_accum.setdefault(mk, []).append(float(mval))
                finally:
                    s1_val_ds.close_worker_handles()
                model.set_drop_ratio(prev_dr)
                if was_train:
                    model.train()
                if val_losses:
                    val_s1 = {"val_loss_total": round(float(np.mean(val_losses)), 6), "n_val_batches": len(val_losses)}
                    for mk, vals in sorted(val_head_accum.items()):
                        val_s1[f"val_{mk}"] = round(float(np.mean(vals)), 6)

            if s1_post_bwd_step is not None:
                s1_post_bwd_step.sync_optimizer_state_steps()
            s1_final = save_v2_checkpoint(
                work_d / "stage1_final.pt",
                model=model,
                optimizer=opt1,
                scheduler=sched1,
                criterion=crit1,
                ema=ema,
                step=int(tcfg.total_steps_stage1),
                stage="stage1",
                extra={
                    **whitener_extra,
                    "val_s1": val_s1,
                    "arch_preset": tcfg.arch_preset,
                    "arch_version": str(model.cfg.arch_version),
                    "stem_type": str(model.cfg.stem_type),
                },
            )
            if tcfg.push_checkpoints_to_hf and tcfg.push_stage1_ckpt_to_hf:
                _enqueue_hf_push(s1_final)
                if hf_uploader is not None:
                    hf_uploader.wait(raise_on_error=True)

            # Free Stage-1 teacher shards (~3.9 GiB) before Stage-2 starts so low-RAM TPU VMs have max headroom
            del shard_index
            gc.collect()

            # In `--stage both`, initialize Stage-2 from Stage-1 EMA weights when requested
            if tcfg.stage == "both":
                if tcfg.stage2_init_from_ema and ema is not None:
                    raw_before = {k: v.detach().clone() for k, v in model.named_parameters()}
                    ema.copy_to(model)
                    max_ema_diff = max(
                        (
                            float((p.detach().float() - raw_before[k].float()).abs().max().item())
                            for k, p in model.named_parameters()
                        ),
                        default=0.0,
                    )
                    stage2_init_info = {
                        "source": "ema_state",
                        "loaded_from_ema": True,
                        "max_diff_vs_model_state": max_ema_diff,
                        "ema_decay": float(ema.decay),
                        "ema_num_updates": int(ema.num_updates),
                    }
                    log.info(
                        "Stage-2 freezing Stage-1 trunk weights from in-memory ema_state "
                        "(decay=%.4f, updates=%d, max_diff_vs_model_state=%.6f)",
                        float(ema.decay),
                        int(ema.num_updates),
                        max_ema_diff,
                    )
                else:
                    log.info(
                        "Stage-2 freezing Stage-1 trunk weights from raw model_state "
                        "(stage2_init_from_ema=%s, ema_present=%s)",
                        bool(tcfg.stage2_init_from_ema),
                        ema is not None,
                    )

        elif tcfg.stage == "stage2":
            # Standalone `--stage stage2`: ZERO Stage-1 teacher shard / 116-tar / preflight overhead!
            s1_ckpt_path = resolved_s1_ckpt_for_s2 or _resolve_stage1_ckpt_path(tcfg, work_d)
            load_meta = load_v2_checkpoint(
                s1_ckpt_path,
                model=model,
                use_ema=bool(tcfg.stage2_init_from_ema),
                restore_rng=False,
                map_location=device,
                allow_cf_branch_reinit=(
                    tcfg.cf_dim is not None
                    or tcfg.svd_dim is not None
                    or tcfg.use_acoustic_cf_residual is not None
                ),
            )
            if not model.cfg.use_trajectory_delta:
                model.disable_trajectory_delta()
            ema_li = load_meta.get("ema_load_info") or {}
            loaded_ema = bool(load_meta.get("loaded_from_ema", False))
            stage2_init_info = {
                "source": "ema_state" if loaded_ema else "model_state",
                "loaded_from_ema": loaded_ema,
                "max_diff_vs_model_state": float(ema_li.get("max_diff_vs_model_state", 0.0)),
                "n_params_loaded": int(ema_li.get("n_params_loaded", 0)),
            }
            if tcfg.stage2_init_from_ema and not loaded_ema:
                log.warning(
                    "Standalone Stage-2 requested ema_state init from %s, but ema_state was absent; "
                    "falling back to freezing raw model_state",
                    s1_ckpt_path,
                )
            log.info(
                "Standalone Stage-2 loaded & freezing Stage-1 trunk weights from %s "
                "(source=%s, loaded_from_ema=%s, n_params_loaded=%d, max_diff_vs_model_state=%.6f)",
                s1_ckpt_path,
                stage2_init_info["source"],
                loaded_ema,
                stage2_init_info["n_params_loaded"],
                stage2_init_info["max_diff_vs_model_state"],
            )

        # =========================================================================
        # STAGE 2 (NON-FORGETTING FROZEN-TRUNK CF BRANCH)
        # =========================================================================
        invariance_diffs: dict[str, float] = {}
        last_s2: dict[str, float] = {}
        if tcfg.stage in ("stage2", "both"):
            # Sync ONLY aligned Stage-2 local_pack + surgical NPZ when not supplied directly
            if stage2_dataset is None or stage2_opus_cache is None:
                s2_files = sync_stage2_pack_from_hf(
                    tcfg.hf_repo, tcfg.stage2_pack_prefix, tcfg.surgical_npz_hf_path, cache_root / "stage2_hf"
                )
                s2_ds = AlignedStage2CFDataset(
                    s2_files["bench_manifest"],
                    surgical_npz_path=s2_files["surgical_npz"],
                    stage2_cf_targets_path=s2_files["stage2_cf_targets"],
                    svd_dim=int(model.cfg.svd_dim),
                    wide_pairs_path=tcfg.stage2_pairs_path,
                    wide_pair_pop_temp=float(tcfg.stage2_pair_pop_temp),
                    source_weights=tcfg.stage2_source_weights,
                    track_debias_alpha=tcfg.stage2_track_debias_alpha,
                    exclude_same_artist_pos=tcfg.stage2_exclude_same_artist_pos,
                    artist_pair_prob=tcfg.stage2_artist_pair_prob,
                    artist_source_weights=tcfg.stage2_artist_source_weights,
                    seed=tcfg.seed,
                )
                log.info(
                    "STAGE2 CF DATASET: track_users_by_source=%s, debias_alpha=%.2f, exclude_same_artist=%s, "
                    "hard_neg_pairs=%d, dup_or_collab_pairs=%d, artist_users=%d (artist_pair_prob=%.2f)",
                    s2_ds.source_user_counts,
                    s2_ds.track_debias_alpha,
                    s2_ds.exclude_same_artist_pos,
                    s2_ds.n_neg_pairs,
                    s2_ds.n_dup_or_collab_pairs,
                    s2_ds.n_aligned_artist_users,
                    s2_ds.artist_pair_prob,
                )
                s2_opus: ShmOpusCache | TarAudioOffsetIndex | DiskPcmMmapCache | DiskFrontendMmapCache = ShmOpusCache(
                    Path(tcfg.shm_opus_dir) / "stage2_bench",
                    decode_workers=max(1, int(tcfg.num_workers)),
                    n_samples=n_samples,
                )
                wanted_chunks = sorted({c for chunks in s2_ds.local_chunks for c in chunks})
                s2_mmap_dir = cache_root / "s2_frontend_mmap"
                s2_mode = _select_audio_cache_mode(
                    tcfg.audio_cache_mode,
                    n_tracks=len(wanted_chunks),
                    n_samples=n_samples,
                    cache_dir=s2_mmap_dir,
                    min_auto_frontend_gb=10.0,
                )
                if s2_mode == "frontend_mmap":
                    fe2_meta = s2_opus.enable_frontend_mmap(
                        model.frontend,
                        s2_mmap_dir,
                        keys=wanted_chunks,
                        tar_sources=s2_files["audio_tars"],
                        device=frontend_build_device,
                        num_workers=max(1, int(tcfg.num_workers)),
                        unlink_after_tar=False,
                    )
                    if frontend_build_device != device:
                        model.frontend.to(device)
                    stage2_cache_info = {"mode": "frontend_mmap", **fe2_meta}
                else:
                    s2_opus.load_from_tars(s2_files["audio_tars"], allowed_keys=set(wanted_chunks))
                    stage2_cache_info = {"mode": s2_mode, "n_chunks": len(s2_opus)}
            else:
                s2_ds = stage2_dataset
                s2_opus = stage2_opus_cache
                if isinstance(s2_opus, ShmOpusCache) and s2_opus.frontend_mmap is None:
                    wanted_chunks = sorted({c for chunks in s2_ds.local_chunks for c in chunks if s2_opus.has(c)})
                    s2_mmap_dir = cache_root / "s2_frontend_mmap"
                    s2_mode = _select_audio_cache_mode(
                        tcfg.audio_cache_mode,
                        n_tracks=len(wanted_chunks),
                        n_samples=n_samples,
                        cache_dir=s2_mmap_dir,
                        min_auto_frontend_gb=10.0,
                    )
                    if s2_mode == "frontend_mmap" and wanted_chunks and len(s2_opus.tar_index) > 0:
                        fe2_meta = s2_opus.enable_frontend_mmap(
                            model.frontend,
                            s2_mmap_dir,
                            keys=wanted_chunks,
                            device=frontend_build_device,
                            num_workers=max(1, int(tcfg.num_workers)),
                            unlink_after_tar=False,
                        )
                        if frontend_build_device != device:
                            model.frontend.to(device)
                        stage2_cache_info = {"mode": "frontend_mmap", **fe2_meta}

            if isinstance(s2_opus, ShmOpusCache):
                if s2_opus.pcm_mmap is not None:
                    s2_opus.pcm_mmap._mm = None
                s2_opus.close()

            # Snapshot Stage-1 acoustic outputs on real Stage-2 probe clips BEFORE Stage-2 training
            probe_chunks = [s2_ds.local_chunks[i][0] for i in range(min(8, s2_ds.n_tracks))]
            if isinstance(s2_opus, DiskFrontendMmapCache):
                pairs = [s2_opus.read_pair_fp16(c) for c in probe_chunks]
                f_probe = torch.stack([p[0] for p in pairs], dim=0).to(device).float()
                a_probe = torch.stack([p[1] for p in pairs], dim=0).to(device).float()
            elif isinstance(s2_opus, ShmOpusCache) and s2_opus.frontend_mmap is not None:
                pairs = [s2_opus.frontend_mmap.read_pair_fp16(c) for c in probe_chunks]
                f_probe = torch.stack([p[0] for p in pairs], dim=0).to(device).float()
                a_probe = torch.stack([p[1] for p in pairs], dim=0).to(device).float()
            elif isinstance(s2_opus, ShmOpusCache):
                wav_probe = s2_opus.decode_batch(probe_chunks, n_samples=n_samples, random_crop=False, device=device)
                s2_opus.close()
                with torch.no_grad():
                    f_probe, a_probe = model.frontend(wav_probe)
            elif isinstance(s2_opus, DiskPcmMmapCache):
                wav_probe = (
                    torch.from_numpy(np.stack([s2_opus.read_int16(c) for c in probe_chunks], axis=0))
                    .to(device)
                    .float()
                    * (1.0 / 32768.0)
                )
                s2_opus._mm = None
                with torch.no_grad():
                    f_probe, a_probe = model.frontend(wav_probe)
            else:
                dec_tmp = _LibOpusCenterDecoder(target_sr=24_000, max_samples=n_samples)
                try:
                    wav_probe = (
                        torch.from_numpy(
                            np.stack(
                                [
                                    decode_center_window_fast(
                                        s2_opus.read_raw_bytes(c), target_samples=n_samples, as_int16=True, opus_dec=dec_tmp
                                    )
                                    for c in probe_chunks
                                ],
                                axis=0,
                            )
                        )
                        .to(device)
                        .float()
                        * (1.0 / 32768.0)
                    )
                finally:
                    dec_tmp.close()
                with torch.no_grad():
                    f_probe, a_probe = model.frontend(wav_probe)

            model.eval()
            with torch.no_grad():
                s1_before = {
                    k: v.detach().clone()
                    for k, v in model.forward_features(f_probe, a_probe, return_teacher=False).items()
                }

            amp_dt = torch.bfloat16 if device.type in ("cuda", "tpu", "xla") else None
            unfreeze_n = int(tcfg.stage2_unfreeze_blocks)
            hard_neg_k = int(tcfg.stage2_hard_neg_k)
            use_frozen_cache_eff = (
                bool(tcfg.stage2_use_frozen_cache) and (unfreeze_n == 0) and (hard_neg_k == 0)
            )
            if bool(tcfg.stage2_use_frozen_cache) and not use_frozen_cache_eff:
                log.info(
                    "STAGE2: disabling frozen trunk cache because stage2_unfreeze_blocks=%d / stage2_hard_neg_k=%d",
                    unfreeze_n,
                    hard_neg_k,
                )

            # Optional strictly disjoint held-out Stage-2 CF validation split (artist-disjoint & track-disjoint)
            s2_train_ds = s2_ds
            s2_val_ds: AlignedStage2CFDataset | None = None
            if float(tcfg.stage2_val_frac) > 0.0:
                s2_train_ds, s2_val_ds, stage2_split_info = split_stage2_cf_train_val(
                    s2_ds, val_frac=float(tcfg.stage2_val_frac), seed=int(tcfg.seed)
                )
                log.info("STAGE2 CF SPLIT: %s", stage2_split_info)

            # Build frozen Stage-1 EMA anchor reference BEFORE unfreezing trunk
            anchor_ref: Stage1AcousticAnchorRef | None = None
            if float(tcfg.stage2_anchor_weight) > 0.0 and unfreeze_n != 0:
                anchor_ref = build_stage1_anchor_reference(model, dtype=amp_dt)
                log.info(
                    "STAGE2 ANCHOR: built frozen Stage-1 EMA reference (weight=%.3f, dtype=%s)",
                    float(tcfg.stage2_anchor_weight),
                    str(amp_dt or torch.float32),
                )

            # Load or mine teacher-hard negatives BEFORE unfreezing (zero leakage: block held-out val tracks!)
            hard_neg_table: HardNegativeTable | None = None
            if hard_neg_k > 0:
                val_blocked_mask = np.zeros(s2_ds.n_tracks, dtype=bool)
                if s2_val_ds is not None:
                    for vi in s2_val_ds.active_local_indices:
                        val_blocked_mask[int(vi)] = True
                if tcfg.stage2_hard_neg_path:
                    hard_neg_table = HardNegativeTable.load_npz(
                        tcfg.stage2_hard_neg_path,
                        expected_orig_ids=s2_ds.local_to_orig,
                        blocked_orig_ids=s2_ds.blocked_orig_ids,
                    )
                    if bool(val_blocked_mask.any()):
                        # Mask any pre-mined references pointing into held-out val tracks
                        val_targets = val_blocked_mask[np.clip(hard_neg_table.indices, 0, s2_ds.n_tracks - 1)]
                        hard_neg_table.valid &= ~val_targets
                        hard_neg_table.valid[val_blocked_mask, :] = False
                        hard_neg_table.indices[~hard_neg_table.valid] = -1
                else:
                    s1_embs = extract_stage1_catalog_embeddings_for_mining(
                        model,
                        s2_ds,
                        s2_opus,
                        device=device,
                        batch_size=min(max(B, 64), max(1, s2_ds.n_tracks)),
                        n_samples=n_samples,
                        amp_dtype=amp_dt,
                    )
                    co_edges, co_csr = s2_ds.collect_co_listen_graph()
                    mine_k = max(hard_neg_k, min(16, max(hard_neg_k, hard_neg_k * 2)))
                    hard_neg_table = mine_teacher_hard_negatives(
                        s1_embs,
                        top_k=mine_k,
                        co_listen_edges=co_edges,
                        user_item_csr=co_csr,
                        extra_exclude_adj=s2_ds.dup_adj,
                        artist_ids=s2_ds.local_artist_id,
                        exclude_same_artist=bool(tcfg.hard_neg_exclude_same_artist),
                        blocked_mask=val_blocked_mask,
                        blocked_orig_ids=s2_ds.blocked_orig_ids,
                        orig_ids=s2_ds.local_to_orig,
                    )
                    verify_hard_negative_table(
                        hard_neg_table,
                        co_listen_edges=co_edges,
                        user_item_csr=co_csr,
                        extra_exclude_adj=s2_ds.dup_adj,
                        artist_ids=s2_ds.local_artist_id,
                        exclude_same_artist=bool(tcfg.hard_neg_exclude_same_artist),
                        blocked_mask=val_blocked_mask,
                        blocked_orig_ids=s2_ds.blocked_orig_ids,
                        orig_ids=s2_ds.local_to_orig,
                    )
                log.info(
                    "STAGE2 HARD NEGATIVES: k=%d pool_k=%d exclude_same_artist=%s meta=%s",
                    hard_neg_k,
                    hard_neg_table.top_k,
                    bool(tcfg.hard_neg_exclude_same_artist),
                    hard_neg_table.metadata,
                )

            if unfreeze_n == 0:
                model.enter_stage2_frozen_trunk()
                unfrozen_indices: tuple[int, ...] = ()
            else:
                unfrozen_indices = model.enter_stage2_unfrozen_trunk(unfreeze_n)
                log.info(
                    "STAGE2 UNFREEZE: unfrozen top %d/%d transformer blocks %s (trunk_lr=%s, lr_decay=%.3f)",
                    len(unfrozen_indices),
                    len(model.layers),
                    unfrozen_indices,
                    str(tcfg.stage2_trunk_lr if tcfg.stage2_trunk_lr is not None else 0.1 * tcfg.lr_stage2),
                    float(tcfg.stage2_lr_decay),
                )

            if (
                float(tcfg.stage2_svd_weight) > 0.0
                and getattr(s2_ds, "svd_targets", None) is not None
                and int(s2_ds.svd_targets.shape[-1]) != int(model.cfg.svd_dim)
            ):
                raise Stage2AlignmentError(
                    f"Stage-2 SVD target dim mismatch: dataset has svd_dim={int(s2_ds.svd_targets.shape[-1])}, "
                    f"but model.cfg.svd_dim={int(model.cfg.svd_dim)}. Pass --svd-dim {int(s2_ds.svd_targets.shape[-1])} "
                    "or provide matching SVD targets."
                )

            crit2 = EncoderV2Stage2Loss(
                init_scale=float(tcfg.stage2_init_logit_scale),
                min_logit_scale=float(tcfg.stage2_min_logit_scale),
                max_logit_scale=float(tcfg.stage2_max_logit_scale),
                siglip_weight=float(tcfg.stage2_siglip_weight),
                sym_infonce_weight=float(tcfg.stage2_sym_infonce_weight),
                geo_anchor_weight=float(tcfg.stage2_geo_anchor_weight),
                hard_neg_weight=float(tcfg.stage2_hard_neg_weight),
                hard_neg_temp=float(tcfg.stage2_hard_neg_temp),
                anchor_weight=float(tcfg.stage2_anchor_weight),
                falcon_thresh=float(tcfg.stage2_falcon_thresh),
                falcon_z_thresh=tcfg.stage2_falcon_z_thresh,
                svd_weight=float(tcfg.stage2_svd_weight),
                mrl_dims=tuple(int(d) for d in model.cfg.mrl_dims),
            ).to(device)
            opt2 = build_v2_adamw(
                model,
                crit2,
                lr=tcfg.lr_stage2,
                trunk_lr=tcfg.stage2_trunk_lr,
                lr_decay=float(tcfg.stage2_lr_decay),
                weight_decay=tcfg.weight_decay,
                stage="stage2",
            )
            s2_warmup = min(500 if tcfg.stage2_lr_schedule == "cosine" else 200, max(1, tcfg.total_steps_stage2 // 10))
            if tcfg.stage2_lr_schedule == "cosine":
                sched2 = build_cosine_scheduler(
                    opt2,
                    warmup_steps=s2_warmup,
                    total_steps=max(2, tcfg.total_steps_stage2),
                )
            else:
                sched2 = build_wsd_scheduler(
                    opt2,
                    warmup_steps=s2_warmup,
                    total_steps=max(2, tcfg.total_steps_stage2),
                )
            ema_s2: CFOnlyModelEMA | None = (
                CFOnlyModelEMA(model, decay=tcfg.stage2_ema_decay) if float(tcfg.stage2_ema_decay) > 0.0 else None
            )

            B_s2 = resolve_stage2_batch_size(
                B,
                grad_accum,
                s2_train_ds.n_tracks,
                use_frozen_cache=use_frozen_cache_eff,
                requested_stage2_batch_size=tcfg.stage2_batch_size,
                requested_batch_size=tcfg.batch_size,
            )
            log.info(
                "Stage-2 batch size resolved: B_s2=%d (stage1_micro_bs=%d, grad_accum=%d, frozen_cache=%s, unfreeze_blocks=%d, hard_neg_k=%d, n_train_tracks=%d)",
                B_s2,
                B,
                grad_accum,
                use_frozen_cache_eff,
                unfreeze_n,
                hard_neg_k,
                s2_train_ds.n_tracks,
            )
            s2_val_batches: list[dict[str, Any]] = []
            best_val_s2_key: tuple[float, float] | None = None
            stage2_best_step: int | None = None
            stage2_best_val: dict[str, Any] = {}

            def _maybe_save_stage2_best(
                vm: dict[str, Any],
                step_n: int,
                *,
                use_ema_weights: bool,
                ema_applied_override: bool | None = None,
            ) -> None:
                nonlocal best_val_s2_key, stage2_best_step, stage2_best_val
                sel = _val_s2_selection_key(vm)
                if sel is None or (best_val_s2_key is not None and sel <= best_val_s2_key):
                    return
                best_val_s2_key = sel
                stage2_best_step = int(step_n)
                stage2_best_val = dict(vm)
                raw_m = getattr(model, "_orig_mod", model)
                saved_live: dict[str, torch.Tensor] | None = None
                if use_ema_weights and ema_s2 is not None and getattr(ema_s2, "shadow", None):
                    p_map = dict(raw_m.named_parameters())
                    saved_live = {k: p_map[k].detach().clone() for k in ema_s2.shadow if k in p_map}
                    ema_s2.copy_to(raw_m)
                ema_flag = (
                    bool(ema_applied_override)
                    if ema_applied_override is not None
                    else bool(use_ema_weights and ema_s2 is not None)
                )
                try:
                    cp_best = save_v2_checkpoint(
                        work_d / "stage2_best.pt",
                        model=model,
                        optimizer=opt2,
                        scheduler=sched2,
                        criterion=crit2,
                        ema=ema_s2,
                        step=int(step_n),
                        stage="stage2",
                        extra={
                            "stage2_init": stage2_init_info,
                            "stage2_val": vm,
                            "stage2_best_step": int(step_n),
                            "ema_applied": ema_flag,
                        },
                    )
                finally:
                    if saved_live is not None:
                        with torch.no_grad():
                            p_map = dict(raw_m.named_parameters())
                            for k, orig in saved_live.items():
                                p_map[k].copy_(orig)
                log.info(
                    "STAGE2_BEST saved at step=%d (val_mrr=%.4f val_r@10=%.4f val_loss_siglip=%.4f ema=%s)",
                    int(step_n),
                    float(vm.get("val_mrr", float("nan"))),
                    float(vm.get("val_r@10", float("nan"))),
                    float(vm.get("val_loss_siglip", float("nan"))),
                    ema_flag,
                )
                if tcfg.push_checkpoints_to_hf:
                    _enqueue_hf_push(cp_best)

            s2_t0 = time.perf_counter()
            s2_log_t0 = s2_t0
            s2_log_steps = 0

            if use_frozen_cache_eff:
                # Fast frozen-trunk Stage-2 path: extract trunk ONCE, train purely through cf_branch!
                # Keep trunk extraction at HBM-safe Stage-1 micro_bs (not B_s2=256) so V5E1/V6E1 never OOM.
                frozen_cache = extract_stage2_frozen_trunk_cache(
                    model,
                    s2_ds,
                    s2_opus,
                    device=device,
                    batch_size=min(max(B, 64), max(1, s2_ds.n_tracks)),
                    n_samples=n_samples,
                    max_vram_gb=tcfg.stage2_cache_max_vram_gb,
                    max_ram_gb=tcfg.stage2_cache_max_ram_gb,
                    cache_dir=work_d / "s2_frozen_cache",
                    prefer_storage=tcfg.stage2_cache_storage,
                )
                stage2_frozen_cache_info = {**frozen_cache.metadata(), "stage2_batch_size": int(B_s2)}
                cached_train_ds = CachedStage2PairDataset(s2_train_ds, frozen_cache, seed=tcfg.seed + 101)
                val_out_dtype = torch.float32 if device.type == "cpu" else None
                if s2_val_ds is not None:
                    cached_val_ds = CachedStage2PairDataset(s2_val_ds, frozen_cache, seed=tcfg.seed + 777)
                    val_rng = np.random.default_rng(int(tcfg.seed) + 777)
                    val_bs = min(B_s2, 128)
                    n_val_batches = max(1, min(8, max(1, len(s2_val_ds.active_local_indices) // max(1, val_bs)) if hasattr(s2_val_ds, "active_local_indices") else 4))
                    s2_val_batches = [
                        cached_val_ds.sample_batch(val_bs, device, rng=val_rng, out_dtype=val_out_dtype)
                        for _ in range(n_val_batches)
                    ]

                s2_trainable_params = model.stage2_trainable_parameters() + [
                    p for p in crit2.parameters() if p.requires_grad
                ]
                s2_fwd_loss_mod = Stage2CachedForwardLossModule(model, crit2)
                s2_step_exec, s2_compile_info = maybe_compile_model(
                    s2_fwd_loss_mod,
                    enable_compile=tcfg.use_compile,
                    compile_mode=tcfg.compile_mode,
                    device=device,
                )
                use_compiled_s2 = bool(s2_compile_info.get("enabled")) or (device.type == "xla")
                s2_loss_accum: torch.Tensor | None = None

                s2_t0 = time.perf_counter()
                s2_log_t0 = s2_t0
                for step in range(int(tcfg.total_steps_stage2)):
                    s2_step_num = step + 1
                    is_s2_log = (
                        s2_step_num == 1
                        or s2_step_num % 500 == 0
                        or s2_step_num == int(tcfg.total_steps_stage2)
                    )
                    batch_c = cached_train_ds.sample_batch(B_s2, device, out_dtype=val_out_dtype)
                    step_s2 = stage2_v2_cached_train_step(
                        model,
                        crit2,
                        opt2,
                        frozen_a=batch_c["frozen_a"],
                        frozen_b=batch_c["frozen_b"],
                        pair_weights=batch_c["pair_weights"],
                        artist_a=batch_c["artist_a"],
                        artist_b=batch_c["artist_b"],
                        idx_a=batch_c["local_a"],
                        idx_b=batch_c["local_b"],
                        neg_weight_matrix=batch_c.get("neg_weight_matrix"),
                        extra_ignore_mask=batch_c.get("extra_ignore_mask"),
                        svd_target_a=batch_c.get("svd_target_a"),
                        svd_target_b=batch_c.get("svd_target_b"),
                        compiled_step_module=s2_step_exec if (use_compiled_s2 and not is_s2_log) else None,
                        trainable_params=s2_trainable_params,
                        scheduler=sched2,
                        ema=ema_s2,
                        grad_clip=tcfg.grad_clip,
                        amp_dtype=amp_dt,
                        return_metrics=is_s2_log,
                        error_if_nonfinite=is_s2_log,
                    )
                    if is_s2_log:
                        if s2_loss_accum is not None and not bool(torch.isfinite(s2_loss_accum).item()):
                            raise RuntimeError(f"Non-finite Stage-2 accumulated loss detected before log step {s2_step_num}")
                        s2_loss_accum = None
                        last_s2 = step_s2
                        lt2_now = float(last_s2.get("loss_total", float("nan")))
                        gn2_now = float(last_s2.get("grad_norm", 0.0))
                        if not (math.isfinite(lt2_now) and math.isfinite(gn2_now)) or last_s2.get("skipped_nonfinite_step"):
                            raise RuntimeError(
                                f"Non-finite Stage-2 step at step {s2_step_num}: loss={lt2_now}, grad_norm={gn2_now}"
                            )
                    elif "_loss_tensor" in step_s2:
                        lt2 = step_s2["_loss_tensor"]
                        s2_loss_accum = lt2 if s2_loss_accum is None else (s2_loss_accum + lt2)
                        if s2_step_num % 100 == 0:
                            if not bool(torch.isfinite(s2_loss_accum).item()):
                                raise RuntimeError(f"Non-finite Stage-2 loss detected near step {s2_step_num}")
                            s2_loss_accum = None
                    s2_log_steps += 1
                    if is_s2_log:
                        now_t = time.perf_counter()
                        dt_win = max(1e-6, now_t - s2_log_t0)
                        ms_step = 1000.0 * dt_win / max(1, s2_log_steps)
                        el_s = now_t - s2_t0
                        eta_min = ((int(tcfg.total_steps_stage2) - s2_step_num) * ms_step / 1000.0) / 60.0
                        log.info(
                            "STAGE2[cached] step=%d/%d loss=%.4f ms/step=%.2f elapsed=%.1fm eta=%.1fm",
                            s2_step_num,
                            int(tcfg.total_steps_stage2),
                            float(last_s2.get("loss_total", float("nan"))),
                            ms_step,
                            el_s / 60.0,
                            eta_min,
                        )
                        stage2_history.append({
                            "step": s2_step_num,
                            "loss_total": round(float(last_s2.get("loss_total", float("nan"))), 6),
                            "ms_per_step": round(ms_step, 3),
                            "elapsed_s": round(el_s, 1),
                        })
                        s2_log_t0 = now_t
                        s2_log_steps = 0
                    if (
                        s2_val_batches
                        and int(tcfg.stage2_val_every_steps) > 0
                        and (s2_step_num % int(tcfg.stage2_val_every_steps) == 0 or s2_step_num == int(tcfg.total_steps_stage2))
                    ):
                        use_ema_val = bool(tcfg.stage2_val_use_ema and ema_s2 is not None)
                        val_s2 = evaluate_stage2_cf_val(
                            model, crit2, s2_val_batches, device=device, amp_dtype=amp_dt,
                            ema=ema_s2, use_ema=use_ema_val,
                        )
                        log.info(
                            "STAGE2_VAL step=%d/%d val_loss_siglip=%.4f val_r@10=%.4f val_mrr=%.4f ema=%s",
                            s2_step_num,
                            int(tcfg.total_steps_stage2),
                            float(val_s2.get("val_loss_siglip", float("nan"))),
                            float(val_s2.get("val_r@10", float("nan"))),
                            float(val_s2.get("val_mrr", float("nan"))),
                            use_ema_val,
                        )
                        stage2_val_history.append({"step": s2_step_num, "ema_eval": use_ema_val, **val_s2})
                        _maybe_save_stage2_best(val_s2, s2_step_num, use_ema_weights=use_ema_val)
                    if int(tcfg.ckpt_every_steps) > 0 and s2_step_num % int(tcfg.ckpt_every_steps) == 0:
                        if s2_loss_accum is not None:
                            if not bool(torch.isfinite(s2_loss_accum).item()):
                                raise RuntimeError(f"Non-finite Stage-2 loss detected before checkpoint at step {s2_step_num}")
                            s2_loss_accum = None
                        cp2 = save_v2_checkpoint(
                            work_d / f"stage2_step_{s2_step_num:06d}.pt",
                            model=model,
                            optimizer=opt2,
                            scheduler=sched2,
                            criterion=crit2,
                            ema=ema_s2,
                            step=s2_step_num,
                            stage="stage2",
                            extra={"stage2_init": stage2_init_info, "stage2_val": val_s2},
                        )
                        _handle_step_ckpt(cp2, push_to_hf=True)
                if s2_loss_accum is not None and not bool(torch.isfinite(s2_loss_accum).item()):
                    raise RuntimeError("Non-finite Stage-2 loss detected at end of Stage-2 cached loop")
                stage2_wall_s = round(time.perf_counter() - s2_t0, 2)
            else:
                # Live trunk streaming path (frozen fallback OR unfrozen top-N + anchor + hard negatives)
                s2_step_mod_raw: Stage2UnfrozenForwardLossModule | None = None
                s2_step_mod_exec: Any = None
                if unfreeze_n != 0 or hard_neg_k > 0 or anchor_ref is not None:
                    s2_step_mod_raw = Stage2UnfrozenForwardLossModule(
                        model, crit2, anchor_ref=anchor_ref
                    )
                    s2_step_mod_exec, _s2_compile_info = maybe_compile_model(
                        s2_step_mod_raw,
                        enable_compile=tcfg.use_compile,
                        compile_mode=tcfg.compile_mode,
                        device=device,
                    )
                    model_s2_exec = model
                else:
                    model_s2_exec, _s2_compile_info = maybe_compile_model(
                        model, enable_compile=tcfg.use_compile, compile_mode=tcfg.compile_mode, device=device
                    )
                s2_audio_ds = Stage2AlignedAudioDataset(
                    s2_train_ds,
                    s2_opus,
                    virtual_length=max(B_s2 * 4, int(tcfg.total_steps_stage2) * B_s2),
                    n_samples=n_samples,
                    seed=tcfg.seed + 101,
                    hard_neg_table=hard_neg_table,
                    hard_neg_k=hard_neg_k,
                )
                s2_loader = build_async_dataloader(
                    s2_audio_ds,
                    batch_size=B_s2,
                    num_workers=int(tcfg.num_workers),
                    prefetch_factor=int(tcfg.prefetch_factor),
                    shuffle=False,
                    drop_last=True,
                    seed=tcfg.seed + 101,
                    device=device,
                )
                def _attach_s2_pair_matrices(raw_b: dict[str, Any]) -> dict[str, Any]:
                    la_raw = raw_b.get("local_a")
                    lb_raw = raw_b.get("local_b")
                    if la_raw is not None and lb_raw is not None:
                        la_np = la_raw.numpy() if isinstance(la_raw, torch.Tensor) else np.asarray(la_raw)
                        lb_np = lb_raw.numpy() if isinstance(lb_raw, torch.Tensor) else np.asarray(lb_raw)
                        neg_m_np, dup_m_np = s2_train_ds.build_batch_pair_matrices(la_np, lb_np)
                        if neg_m_np is not None:
                            raw_b["neg_weight_matrix"] = torch.from_numpy(neg_m_np)
                        if dup_m_np is not None:
                            raw_b["extra_ignore_mask"] = torch.from_numpy(dup_m_np)
                    return raw_b

                s2_prefetch = AsyncCUDAPrefetcher(s2_loader, device, cpu_transform_fn=_attach_s2_pair_matrices)
                try:
                    if s2_val_ds is not None:
                        val_rng = np.random.default_rng(int(tcfg.seed) + 777)
                        val_bs = min(B_s2, 64)
                        for _ in range(2):
                            vp = s2_val_ds.sample_aligned_pairs(val_bs, rng=val_rng)
                            fa_v, aa_v = _read_stage2_chunk_frontend_batch(vp["chunks_a"], s2_opus, model, device=device, n_samples=n_samples)
                            fb_v, ab_v = _read_stage2_chunk_frontend_batch(vp["chunks_b"], s2_opus, model, device=device, n_samples=n_samples)
                            vb_dict: dict[str, Any] = {
                                "feats_a": fa_v,
                                "aux_a": aa_v,
                                "feats_b": fb_v,
                                "aux_b": ab_v,
                                "pair_weights": torch.from_numpy(vp["pair_weights"]).to(device),
                                "artist_a": torch.from_numpy(vp["artist_a"]).to(device),
                                "artist_b": torch.from_numpy(vp["artist_b"]).to(device),
                                "local_a": torch.from_numpy(vp["local_a"]).to(device),
                                "local_b": torch.from_numpy(vp["local_b"]).to(device),
                            }
                            if "neg_weight_matrix" in vp:
                                vb_dict["neg_weight_matrix"] = torch.from_numpy(vp["neg_weight_matrix"]).to(device)
                            if "extra_ignore_mask" in vp:
                                vb_dict["extra_ignore_mask"] = torch.from_numpy(vp["extra_ignore_mask"]).to(device)
                            if "svd_target_a" in vp and "svd_target_b" in vp:
                                vb_dict["svd_target_a"] = torch.from_numpy(vp["svd_target_a"]).to(device)
                                vb_dict["svd_target_b"] = torch.from_numpy(vp["svd_target_b"]).to(device)
                            s2_val_batches.append(vb_dict)

                    for step in range(int(tcfg.total_steps_stage2)):
                        batch_p = s2_prefetch.next_batch()
                        if "feats_a" in batch_p and "aux_a" in batch_p:
                            f_a, a_a = batch_p["feats_a"], batch_p["aux_a"]
                            f_b2, a_b2 = batch_p["feats_b"], batch_p["aux_b"]
                        else:
                            with torch.no_grad():
                                f_a, a_a = model.frontend(batch_p["wav_a"])
                                f_b2, a_b2 = model.frontend(batch_p["wav_b"])
                        f_hn: torch.Tensor | None = None
                        a_hn: torch.Tensor | None = None
                        hn_valid: torch.Tensor | None = batch_p.get("hard_neg_valid")
                        if "feats_hard_neg" in batch_p and "aux_hard_neg" in batch_p:
                            f_hn = batch_p["feats_hard_neg"]
                            a_hn = batch_p["aux_hard_neg"]
                        elif "wav_hard_neg" in batch_p:
                            w_hn = batch_p["wav_hard_neg"]
                            bh, kh = w_hn.shape[0], w_hn.shape[1]
                            with torch.no_grad():
                                f_hn_flat, a_hn_flat = model.frontend(w_hn.reshape(bh * kh, *w_hn.shape[2:]))
                            f_hn = f_hn_flat.reshape(bh, kh, *f_hn_flat.shape[1:])
                            a_hn = a_hn_flat.reshape(bh, kh, *a_hn_flat.shape[1:])
                        neg_m_t = batch_p.get("neg_weight_matrix")
                        dup_m_t = batch_p.get("extra_ignore_mask")
                        s2_step_num = step + 1
                        s2_is_log_step = (
                            s2_step_num == 1
                            or s2_step_num % 500 == 0
                            or s2_step_num == int(tcfg.total_steps_stage2)
                        )
                        last_s2 = stage2_v2_train_step(
                            model_s2_exec,
                            crit2,
                            opt2,
                            feats_a=f_a,
                            aux_a=a_a,
                            feats_b=f_b2,
                            aux_b=a_b2,
                            feats_hard_neg=f_hn,
                            aux_hard_neg=a_hn,
                            hard_neg_valid=hn_valid,
                            anchor_ref=anchor_ref,
                            compiled_step_module=s2_step_mod_exec,
                            pair_weights=batch_p["pair_weights"],
                            artist_a=batch_p["artist_a"],
                            artist_b=batch_p["artist_b"],
                            idx_a=batch_p["local_a"],
                            idx_b=batch_p["local_b"],
                            neg_weight_matrix=neg_m_t,
                            extra_ignore_mask=dup_m_t,
                            svd_target_a=batch_p.get("svd_target_a"),
                            svd_target_b=batch_p.get("svd_target_b"),
                            scheduler=sched2,
                            ema=ema_s2,
                            grad_clip=tcfg.grad_clip,
                            amp_dtype=amp_dt,
                            return_metrics=(s2_is_log_step or s2_step_mod_exec is None),
                        )
                        s2_log_steps += 1
                        if s2_is_log_step:
                            now_t = time.perf_counter()
                            dt_win = max(1e-6, now_t - s2_log_t0)
                            ms_step = 1000.0 * dt_win / max(1, s2_log_steps)
                            el_s = now_t - s2_t0
                            eta_min = ((int(tcfg.total_steps_stage2) - s2_step_num) * ms_step / 1000.0) / 60.0
                            log.info(
                                "STAGE2 step=%d/%d loss=%.4f ms/step=%.1f elapsed=%.1fm eta=%.1fm",
                                s2_step_num,
                                int(tcfg.total_steps_stage2),
                                float(last_s2.get("loss_total", float("nan"))),
                                ms_step,
                                el_s / 60.0,
                                eta_min,
                            )
                            stage2_history.append({
                                "step": s2_step_num,
                                "loss_total": round(float(last_s2.get("loss_total", float("nan"))), 6),
                                "ms_per_step": round(ms_step, 2),
                                "elapsed_s": round(el_s, 1),
                            })
                            s2_log_t0 = now_t
                            s2_log_steps = 0
                        if (
                            s2_val_batches
                            and int(tcfg.stage2_val_every_steps) > 0
                            and (s2_step_num % int(tcfg.stage2_val_every_steps) == 0 or s2_step_num == int(tcfg.total_steps_stage2))
                        ):
                            use_ema_val = bool(tcfg.stage2_val_use_ema and ema_s2 is not None)
                            val_s2 = evaluate_stage2_cf_val(
                                model, crit2, s2_val_batches, device=device, amp_dtype=amp_dt,
                                ema=ema_s2, use_ema=use_ema_val,
                            )
                            log.info(
                                "STAGE2_VAL step=%d/%d val_loss_siglip=%.4f val_r@10=%.4f val_mrr=%.4f ema=%s",
                                s2_step_num,
                                int(tcfg.total_steps_stage2),
                                float(val_s2.get("val_loss_siglip", float("nan"))),
                                float(val_s2.get("val_r@10", float("nan"))),
                                float(val_s2.get("val_mrr", float("nan"))),
                                use_ema_val,
                            )
                            stage2_val_history.append({"step": s2_step_num, "ema_eval": use_ema_val, **val_s2})
                            _maybe_save_stage2_best(val_s2, s2_step_num, use_ema_weights=use_ema_val)
                        if int(tcfg.ckpt_every_steps) > 0 and s2_step_num % int(tcfg.ckpt_every_steps) == 0:
                            cp2 = save_v2_checkpoint(
                                work_d / f"stage2_step_{s2_step_num:06d}.pt",
                                model=model,
                                optimizer=opt2,
                                scheduler=sched2,
                                criterion=crit2,
                                ema=ema_s2,
                                step=s2_step_num,
                                stage="stage2",
                                extra={"stage2_init": stage2_init_info, "stage2_val": val_s2},
                            )
                            _handle_step_ckpt(cp2, push_to_hf=True)

                    stage2_wall_s = round(time.perf_counter() - s2_t0, 2)
                finally:
                    s2_prefetch.close()
                    del s2_prefetch, s2_loader
                    s2_audio_ds.close_worker_handles()

            if ema_s2 is not None:
                ema_s2.copy_to(model)
                if s2_val_batches:
                    val_s2 = evaluate_stage2_cf_val(model, crit2, s2_val_batches, device=device, amp_dtype=amp_dt)
                    stage2_val_history.append({"step": int(tcfg.total_steps_stage2), "ema_applied": True, **val_s2})
                    _maybe_save_stage2_best(
                        val_s2,
                        int(tcfg.total_steps_stage2),
                        use_ema_weights=False,
                        ema_applied_override=True,
                    )

            if unfreeze_n == 0:
                invariance_diffs = verify_stage2_acoustic_invariance(model, s1_before, f_probe, a_probe)
            else:
                invariance_diffs = measure_stage2_acoustic_drift(model, s1_before, f_probe, a_probe)
            log.info("STAGE2 DONE in %.1fm (%.1fs), last_loss=%.4f, invariance=%s", stage2_wall_s / 60.0, stage2_wall_s, float(last_s2.get("loss_total", float("nan"))), invariance_diffs)
            s2_final = save_v2_checkpoint(
                work_d / "stage2_final.pt",
                model=model,
                optimizer=opt2,
                scheduler=sched2,
                criterion=crit2,
                ema=ema_s2,
                step=int(tcfg.total_steps_stage2),
                stage="stage2",
                extra={
                    "invariance_diffs": invariance_diffs,
                    "stage2_init": stage2_init_info,
                    "stage2_split": stage2_split_info,
                    "stage2_frozen_cache": stage2_frozen_cache_info,
                    "stage2_val": val_s2,
                    "stage2_unfrozen_blocks": int(getattr(model, "stage2_unfrozen_blocks", 0)),
                    "stage2_anchor_weight": float(tcfg.stage2_anchor_weight),
                    "stage2_hard_neg_k": hard_neg_k,
                    "stage2_hard_neg_temp": float(tcfg.stage2_hard_neg_temp),
                    "stage2_lr_decay": float(tcfg.stage2_lr_decay),
                    "stage2_trunk_lr": tcfg.stage2_trunk_lr,
                    "stage2_pairs_path": tcfg.stage2_pairs_path,
                    "arch_preset": tcfg.arch_preset,
                    "arch_version": str(model.cfg.arch_version),
                    "stem_type": str(model.cfg.stem_type),
                },
            )
            if tcfg.push_checkpoints_to_hf:
                _enqueue_hf_push(s2_final)

        result_payload = {
            "version": ver,
            "arch_preset": tcfg.arch_preset,
            "arch_version": str(model.cfg.arch_version),
            "stem_type": str(model.cfg.stem_type),
            "device": device.type,
            "accelerator": gpu_name,
            "vram_gb": round(float(vram_gb), 2),
            "micro_batch_size": int(B),
            "grad_accum": int(grad_accum),
            "effective_batch_size": int(B * grad_accum),
            "model_preset": tcfg.model_preset,
            "data_fraction": float(tcfg.data_fraction),
            "n_train_s1": n_train_s1_actual,
            "n_val_s1": n_val_s1_actual,
            "n_params": model.count_parameters(),
            "preflight": pf_report,
            "fp8": fp8_info,
            "compile": compile_info,
            "audio_cache": audio_cache_info,
            "ram_slab": ram_slab_info,
            "stage2_cache": stage2_cache_info,
            "stage2_frozen_cache": stage2_frozen_cache_info,
            "stage2_init": stage2_init_info,
            "stage2_split": stage2_split_info,
            "teacher_whitener": whitener_info,
            "stage1_wall_s": stage1_wall_s,
            "stage1_last": last_s1,
            "stage1_val": val_s1,
            "stage1_history": stage1_history,
            "stage2_wall_s": stage2_wall_s,
            "stage2_last": last_s2,
            "stage2_val": val_s2,
            "stage2_best_step": stage2_best_step if tcfg.stage in ("stage2", "both") else None,
            "stage2_best_val": stage2_best_val if tcfg.stage in ("stage2", "both") else {},
            "stage2_val_history": stage2_val_history,
            "stage2_history": stage2_history,
            "stage2_invariance_diffs": invariance_diffs,
        }
        metrics_path = work_d / "training_metrics.json"
        metrics_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        if tcfg.push_checkpoints_to_hf:
            _enqueue_hf_push(metrics_path)
        return result_payload
    except BaseException as _exc:
        _run_exc = _exc
        raise
    finally:
        if hf_uploader is not None:
            if _run_exc is not None:
                try:
                    hf_uploader.close(
                        raise_on_error=False,
                        drain=(not isinstance(_run_exc, KeyboardInterrupt)),
                    )
                except BaseException as _close_exc:  # noqa: BLE001
                    log.warning(
                        "AsyncHFCheckpointUploader.close() failed during exception cleanup: %s",
                        _close_exc,
                    )
            else:
                hf_uploader.close(raise_on_error=True, drain=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 3 high-MFU encoder_v2_base training worker (#550 / #596)")
    p.add_argument(
        "--version",
        choices=("v2.1", "v2.2", "v2.3", "v2.3.1", "v21", "v22", "v23", "v231"),
        default=None,
    )
    p.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    p.add_argument("--work-dir", default="/content/w3_train_work")
    p.add_argument("--shared-cache-dir", default=None, help="Shared cache root for s1/s2_frontend_mmap, teachers_hf, stage2_hf, meta_cache")
    p.add_argument("--shm-opus-dir", default="/dev/shm/eigenrhythm_w3_opus")
    p.add_argument("--audio-cache-mode", choices=("auto", "frontend_mmap", "pcm_mmap", "tar_index"), default="auto")
    p.add_argument("--ram-slab-mode", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--ram-slab-k", type=int, default=6)
    p.add_argument("--ram-slab-active", type=int, default=3)
    p.add_argument("--ram-slab-swap-steps", type=int, default=1000)
    p.add_argument("--ram-slab-block-size", type=int, default=256)
    p.add_argument("--grad-checkpoint", action="store_true", default=False)
    p.add_argument(
        "--grad-checkpoint-every",
        type=int,
        default=1,
        help="Selective layer-wise grad-checkpoint stride on upper blocks (1=all, 2=every 2nd block)",
    )
    p.add_argument(
        "--mxu-align-tokens",
        type=int,
        default=None,
        help="Optional token-drop alignment multiple (e.g. 128 for TPU v5e/v6e MXU-128; 0 disables)",
    )
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=4)
    p.add_argument("--teacher-shard-dir", default=None)
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-teachers-prefix", default="wave3_v2_teachers")
    p.add_argument("--include-wave4", action="store_true", default=False, help="Combine clean Wave-3 union with verified Wave-4 expansion (manifest, audio_shards, wave4_v2_teachers, wave4_blocklist)")
    p.add_argument("--extra-pack-manifest", action="append", default=[])
    p.add_argument("--extra-pack-name", action="append", default=[])
    p.add_argument("--extra-audio-prefix", action="append", default=[])
    p.add_argument("--extra-teachers-prefix", action="append", default=[])
    p.add_argument("--extra-blocklist", action="append", default=[])
    p.add_argument("--hf-ckpt-prefix", default=None)
    p.add_argument("--stage2-pack-prefix", default="phase7_v12/local_pack")
    p.add_argument("--surgical-npz-hf-path", default="wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz")
    # Modular `#580` config hooks (promoted winner: `hybrid_diffv2_drop60_qknorm`) + `#578` scaling presets
    p.add_argument(
        "--model-preset",
        "--scaling-preset",
        dest="model_preset",
        choices=("base", "25m", "125m", "250m"),
        default=None,
        help="Architecture size preset ('base', '25m', '125m', '250m' for Chinchilla scaling sweeps)",
    )
    p.add_argument(
        "--arch-preset",
        dest="arch_preset",
        choices=("v2.1-base", "v2.2-base", "v2.3-w4-wide", "v2.3.1-w4-wide", "v2.3.1-polish"),
        default=None,
        help="Opt-in architecture preset ('v2.1-base', 'v2.2-base', 'v2.3-w4-wide', 'v2.3.1-w4-wide', 'v2.3.1-polish')",
    )
    p.add_argument("--use-qk-norm", dest="use_qk_norm", action="store_true", default=True)
    p.add_argument("--no-qk-norm", dest="use_qk_norm", action="store_false")
    p.add_argument("--drop-ratio", type=float, default=None)
    p.add_argument("--use-block-attnres", action="store_true", default=False)
    p.add_argument("--loop-upper-repeats", type=int, default=1)
    # High-MFU training knobs
    p.add_argument("--device", choices=("auto", "cuda", "xla", "tpu", "cpu"), default="auto")
    p.add_argument("--tpu", "--accelerator", dest="tpu", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--stage2-batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--steps-stage1", type=int, default=20_000)
    p.add_argument("--steps-stage2", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--unmasked-tail-frac", type=float, default=None)
    p.add_argument("--val-frac", type=float, default=0.02)
    p.add_argument("--data-fraction", type=float, default=1.0, help="Deterministic Stage-1 train fraction in (0, 1]")
    p.add_argument("--max-train-tracks", type=int, default=None, help="Optional cap on Stage-1 train tracks")
    p.add_argument("--no-teacher-whitener", action="store_true", default=False)
    p.add_argument("--whitener-mode", choices=("pc1", "zca"), default=None)
    p.add_argument("--remove-loudness-pc", dest="remove_loudness_pc", action="store_true", default=None)
    p.add_argument("--no-remove-loudness-pc", dest="remove_loudness_pc", action="store_false")
    p.add_argument("--whitener-per-slot", dest="whitener_per_slot", action="store_true", default=None)
    p.add_argument("--no-whitener-per-slot", dest="whitener_per_slot", action="store_false")
    p.add_argument("--loudness-norm-mask", dest="loudness_norm_mask", action="store_true", default=None)
    p.add_argument("--no-loudness-norm-mask", dest="loudness_norm_mask", action="store_false")
    p.add_argument("--whitener-zca-eps-ratio", type=float, default=None)
    p.add_argument("--whitener-omar-zca-eps-ratio", type=float, default=None)
    p.add_argument("--whitener-max-loud-w-norm", type=float, default=None)
    p.add_argument("--w-mulan", type=float, default=None)
    p.add_argument("--w-clap2", type=float, default=None)
    p.add_argument("--min-eff-weight-mulan", type=float, default=None)
    p.add_argument("--min-eff-weight-clap2", type=float, default=None)
    p.add_argument("--log-var-hi-mulan", type=float, default=None)
    p.add_argument("--log-var-hi-clap2", type=float, default=None)
    p.add_argument("--rel-cos-weight", type=float, default=None)
    p.add_argument("--rel-cos-loss-type", choices=("mse", "huber"), default=None)
    p.add_argument("--wave4-upsample-factor", type=float, default=None)
    p.add_argument("--cf-dim", type=int, default=None)
    p.add_argument("--mrl-dims", default=None, help="Comma-separated MRL CF dims, e.g. '64,128,256,512'")
    p.add_argument("--svd-dim", type=int, default=None)
    p.add_argument("--use-acoustic-cf-residual", dest="use_acoustic_cf_residual", action="store_true", default=None)
    p.add_argument("--no-use-acoustic-cf-residual", dest="use_acoustic_cf_residual", action="store_false")
    p.add_argument("--stage2-siglip-weight", type=float, default=None)
    p.add_argument("--stage2-sym-infonce-weight", type=float, default=None)
    p.add_argument("--stage2-min-logit-scale", type=float, default=None)
    p.add_argument("--stage2-max-logit-scale", type=float, default=None)
    p.add_argument("--stage2-init-logit-scale", type=float, default=None)
    p.add_argument("--stage2-geo-anchor-weight", type=float, default=None)
    p.add_argument("--stage2-svd-weight", type=float, default=None)
    p.add_argument("--stage2-ema-init", dest="stage2_ema_init", action="store_true", default=True)
    p.add_argument("--no-stage2-ema-init", dest="stage2_ema_init", action="store_false")
    p.add_argument("--stage2-frozen-cache", dest="stage2_frozen_cache", action="store_true", default=None)
    p.add_argument("--no-stage2-frozen-cache", dest="stage2_frozen_cache", action="store_false")
    p.add_argument("--stage2-cache-storage", choices=("auto", "cuda", "cpu", "mmap"), default="auto")
    p.add_argument("--stage2-cache-max-vram-gb", type=float, default=16.0)
    p.add_argument("--stage2-cache-max-ram-gb", type=float, default=24.0)
    p.add_argument("--stage2-lr-schedule", choices=("wsd", "cosine"), default=None)
    p.add_argument("--stage2-ema-decay", type=float, default=None)
    p.add_argument("--stage2-val-use-ema", dest="stage2_val_use_ema", action="store_true", default=True)
    p.add_argument("--no-stage2-val-use-ema", dest="stage2_val_use_ema", action="store_false")
    p.add_argument("--stage2-val-frac", type=float, default=None)
    p.add_argument("--stage2-val-every-steps", type=int, default=1000)
    p.add_argument("--stage2-source-weights", default=None, help="Comma-separated source_id:weight pairs, e.g. '0:0.6,1:0.25,2:0.15'")
    p.add_argument("--stage2-track-debias-alpha", type=float, default=0.5)
    p.add_argument("--stage2-exclude-same-artist-pos", dest="stage2_exclude_same_artist_pos", action="store_true", default=True)
    p.add_argument("--no-stage2-exclude-same-artist-pos", dest="stage2_exclude_same_artist_pos", action="store_false")
    p.add_argument("--stage2-artist-pair-prob", type=float, default=0.0)
    p.add_argument("--stage2-artist-source-weights", default=None, help="Comma-separated artist source_id:weight pairs")
    p.add_argument("--stage2-hard-neg-weight", type=float, default=2.5)
    p.add_argument("--stage2-hard-neg-k", type=int, default=0, help="Number of mined teacher-hard negatives K per anchor (0 disables)")
    p.add_argument("--stage2-hard-neg-temp", type=float, default=0.07, help="InfoNCE temperature for mined teacher-hard negatives")
    p.add_argument("--hard-neg-exclude-same-artist", dest="hard_neg_exclude_same_artist", action="store_true", default=True)
    p.add_argument("--no-hard-neg-exclude-same-artist", dest="hard_neg_exclude_same_artist", action="store_false")
    p.add_argument("--stage2-hard-neg-path", default=None, help="Optional pre-mined .npz teacher-hard negative table path")
    p.add_argument("--stage2-unfreeze-blocks", type=int, default=0, help="Top N transformer blocks to unfreeze in Stage-2 (0=frozen default, -1=all transformer blocks)")
    p.add_argument("--stage2-lr-decay", type=float, default=0.85, help="Exponential layer-wise LR decay factor across unfrozen Stage-2 trunk blocks")
    p.add_argument("--stage2-trunk-lr", type=float, default=None, help="Top unfrozen trunk block LR in Stage-2 (defaults to 0.1 * lr_stage2)")
    p.add_argument("--stage2-anchor-weight", type=float, default=0.0, help="Stage-1 EMA acoustic anchor drift weight when Stage-2 trunk is unfrozen")
    p.add_argument("--stage2-pairs-path", default=None, help="Optional expanded ListenBrainz co-listen pairs (.npz/.parquet) path")
    p.add_argument("--stage2-pair-pop-temp", type=float, default=0.75, help="Popularity-temperature subsampling exponent in [0.0, 1.0] for wide pairs")
    p.add_argument("--stage2-falcon-thresh", type=float, default=0.55)
    p.add_argument("--stage2-falcon-z-thresh", type=float, default=2.5, help="Adaptive z-score FALCON threshold for ZCA-whitened embeddings (<=0 disables adaptive z-score)")
    p.add_argument("--loudness-jitter-db", type=float, default=6.0)
    p.add_argument("--eq-tilt-db", type=float, default=2.5)
    p.add_argument("--use-fp8", action="store_true", default=False)
    p.add_argument("--no-compile", action="store_true", default=False)
    p.add_argument("--attn-impl", choices=("auto", "sdpa", "diff_fused_math"), default=None)
    p.add_argument("--fused-layer-weighting", dest="fused_layer_weighting", action="store_true", default=True)
    p.add_argument("--no-fused-layer-weighting", dest="fused_layer_weighting", action="store_false")
    p.add_argument("--compiled-post-bwd", dest="compiled_post_bwd", action="store_true", default=True)
    p.add_argument("--no-compiled-post-bwd", dest="compiled_post_bwd", action="store_false")
    p.add_argument("--exclude-cf-in-stage1", dest="exclude_cf_in_stage1", action="store_true", default=True)
    p.add_argument("--no-exclude-cf-in-stage1", dest="exclude_cf_in_stage1", action="store_false")
    p.add_argument("--no-hf-push", action="store_true", default=False)
    p.add_argument("--async-hf-push", dest="async_hf_push", action="store_true", default=True)
    p.add_argument("--no-async-hf-push", dest="async_hf_push", action="store_false")
    p.add_argument("--keep-local-step-ckpts", type=int, default=2, help="Local intermediate step ckpts to retain after async HF push (0=keep all)")
    p.add_argument("--keep-hf-step-ckpts", type=int, default=2, help="Remote HF periodic step ckpts to retain per stage inside hf_ckpt_prefix (0=keep all / disabled)")
    p.add_argument("--purge-hf-lfs-history", action="store_true", default=False, help="Opt-in: after deleting old remote step ckpts, permanently purge ONLY those pruned LFS blobs to reclaim HF 100 GB dataset quota")
    p.add_argument("--skip-push-stage1-ckpt", action="store_true", default=False, help="Skip uploading bulky Stage-1 optimizer checkpoint to HF (still pushes stage2_final.pt & JSONs)")
    p.add_argument("--ckpt-every-steps", type=int, default=1000, help="Intermediate checkpoint cadence (0 disables intermediate checkpoints)")
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=40.0)
    p.add_argument("--preflight-only", action="store_true", default=False, help="Run real-loop preflight MFU gate and exit without launching full training")
    p.add_argument("--resume-from", default=None)
    p.add_argument("--warm-start-from", default=None, help="Load Stage-1 weights from checkpoint with start_step=0, fresh optimizer/WSD, and fresh ZCA whitener")
    p.add_argument("--no-warm-start-reset-heads", dest="warm_start_reset_heads", action="store_false", default=True)
    # `#626` Stage-1 warm-start polish, 960-d clap2_l head, geometry losses, and 2-chunk paired sampling
    p.add_argument("--init-from-stage1", default=None, help="Warm-start Stage-1 polish from existing v2.3/v2.3.1 Stage-1 checkpoint (strict whitelist, fresh cosine/optimizer, step=0)")
    p.add_argument("--init-from-stage1-use-ema", dest="init_from_stage1_use_ema", action="store_true", default=None, help="Prefer EMA shadow weights when loading --init-from-stage1 (default True)")
    p.add_argument("--no-init-from-stage1-use-ema", dest="init_from_stage1_use_ema", action="store_false")
    p.add_argument("--new-head-lr-mult", type=float, default=None, help="LR multiplier for newly initialized clap2_l head params during Stage-1 polish (e.g. 5.0)")
    p.add_argument("--warmstart-freeze-trunk-steps", type=int, default=None, help="Warmup steps with trunk LR scaled to 0.0 (static graph, zero requires_grad mutation)")
    p.add_argument("--use-clap2-l-head", dest="use_clap2_l_head", action="store_true", default=None, help="Enable optional 960-d text-aligned clap2_l head")
    p.add_argument("--no-use-clap2-l-head", dest="use_clap2_l_head", action="store_false")
    p.add_argument("--clap2-l-dim", type=int, default=None)
    p.add_argument("--clap2-l-sidecar-dir", action="append", default=[], help="Optional sidecar clap2_l .npz shard dir(s) aligned fail-closed by (track_key, chunk_idx)")
    p.add_argument("--require-full-clap2-l-coverage", action="store_true", default=False)
    p.add_argument("--stage1-w-clap2-l", type=float, default=None)
    p.add_argument("--stage1-min-eff-weight-clap2-l", type=float, default=None)
    p.add_argument("--stage1-log-var-hi-clap2-l", type=float, default=None)
    p.add_argument("--stage1-koleo-weight", type=float, default=None)
    p.add_argument("--stage1-rel-kl-weight", type=float, default=None)
    p.add_argument("--stage1-rel-kl-temp", type=float, default=None)
    p.add_argument("--stage1-cross-head-cov-weight", type=float, default=None)
    p.add_argument("--stage1-vicreg-var-weight", type=float, default=None)
    p.add_argument("--stage1-vicreg-var-gamma", type=float, default=None)
    p.add_argument("--stage1-chunks-per-track", type=int, default=None, choices=[1, 2], help="Stage-1 chunks per track per batch (1 default, 2 for static-shape paired sampling)")
    p.add_argument("--stage1-chunk-consistency-weight", type=float, default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def _train_cfg_from_args(args: argparse.Namespace) -> TrainV2Config:
    arch_preset_raw = getattr(args, "arch_preset", None)
    arch_preset = None if arch_preset_raw is None else (str(arch_preset_raw).strip().lower() or None)
    if args.version is None:
        if arch_preset in ("v2.3.1-w4-wide", "v2.3.1-polish"):
            ver = "v2.3.1"
        elif arch_preset == "v2.3-w4-wide":
            ver = "v2.3"
        elif arch_preset == "v2.2-base":
            ver = "v2.2"
        else:
            ver = "v2.1"
    else:
        ver = normalize_encoder_version(args.version)
        if arch_preset in ("v2.3-w4-wide", "v2.3.1-w4-wide", "v2.3.1-polish") and ver == "v2.1":
            raise ValueError(
                f"Incompatible CLI flags: --version v2.1 cannot be combined with --arch-preset {arch_preset} "
                "(v2.1 disables ZCA whitening, loudness PC removal, and v2.2+ input aug). "
                "Omit --version or pass --version v2.3 / v2.3.1 (or v2.2)."
            )
        if arch_preset == "v2.2-base" and ver != "v2.2":
            raise ValueError(
                f"Incompatible CLI flags: --version {ver} cannot be combined with --arch-preset v2.2-base. "
                "Omit --version or pass --version v2.2."
            )
        if arch_preset == "v2.1-base" and ver != "v2.1":
            raise ValueError(
                f"Incompatible CLI flags: --version {ver} cannot be combined with --arch-preset v2.1-base. "
                "Omit --version or pass --version v2.1."
            )

    if ver == "v2.3.1" and arch_preset is None and not getattr(args, "resume_from", None):
        arch_preset = "v2.3.1-w4-wide"
    elif ver == "v2.3" and arch_preset is None and not getattr(args, "resume_from", None):
        arch_preset = "v2.3-w4-wide"
    is_v231_polish = arch_preset == "v2.3.1-polish"
    is_v231_wide = is_v231_polish or (ver == "v2.3.1") or (arch_preset == "v2.3.1-w4-wide")
    is_v23_wide = is_v231_wide or (ver == "v2.3") or (arch_preset == "v2.3-w4-wide")
    if is_v231_polish:
        base = TrainV2Config.v231_polish_defaults(version=ver, arch_preset=arch_preset)
    elif is_v231_wide:
        base = TrainV2Config.v231_defaults(version=ver, arch_preset=arch_preset)
    elif is_v23_wide:
        base = TrainV2Config.v23_defaults(version=ver, arch_preset=arch_preset)
    elif ver == "v2.2":
        base = TrainV2Config.v22_defaults()
    else:
        base = TrainV2Config()

    eff_drop_ratio = (
        float(args.drop_ratio)
        if args.drop_ratio is not None
        else (0.4667 if is_v23_wide else 0.60)
    )
    eff_mxu_align = (
        max(0, int(args.mxu_align_tokens))
        if args.mxu_align_tokens is not None
        else (128 if is_v23_wide else 0)
    )
    eff_attn_impl = (
        str(args.attn_impl)
        if args.attn_impl is not None
        else ("diff_fused_math" if is_v23_wide else "auto")
    )
    extra_manifests = list(getattr(args, "extra_pack_manifest", []) or [])
    extra_names = list(getattr(args, "extra_pack_name", []) or [])
    extra_audio = list(getattr(args, "extra_audio_prefix", []) or [])
    extra_teachers = list(getattr(args, "extra_teachers_prefix", []) or [])
    extra_bls = list(getattr(args, "extra_blocklist", []) or [])
    if bool(getattr(args, "include_wave4", False)):
        if "wave4_expansion/wave4_manifest.jsonl" not in extra_manifests:
            extra_manifests.append("wave4_expansion/wave4_manifest.jsonl")
            extra_names.append("wave4_expansion")
            extra_audio.append("wave4_expansion/audio_shards")
        if "wave4_v2_teachers" not in extra_teachers:
            extra_teachers.append("wave4_v2_teachers")
        if "wave4_expansion/wave4_blocklist.json" not in extra_bls:
            extra_bls.append("wave4_expansion/wave4_blocklist.json")
    return TrainV2Config(
        version=ver,
        stage=args.stage,
        work_dir=args.work_dir,
        shared_cache_dir=args.shared_cache_dir,
        shm_opus_dir=args.shm_opus_dir,
        audio_cache_mode=args.audio_cache_mode,
        ram_slab_mode=args.ram_slab_mode,
        ram_slab_k=args.ram_slab_k,
        ram_slab_active=args.ram_slab_active,
        ram_slab_swap_steps=args.ram_slab_swap_steps,
        ram_slab_block_size=args.ram_slab_block_size,
        grad_checkpoint=bool(args.grad_checkpoint),
        grad_checkpoint_every=max(1, int(args.grad_checkpoint_every)),
        mxu_align_tokens=eff_mxu_align,
        mxu_align_tokens_explicit=(args.mxu_align_tokens is not None),
        attn_impl=eff_attn_impl,
        attn_impl_explicit=(args.attn_impl is not None),
        fused_layer_weighting=bool(args.fused_layer_weighting),
        compiled_post_bwd=bool(args.compiled_post_bwd),
        exclude_cf_in_stage1=bool(args.exclude_cf_in_stage1),
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        hf_repo=args.hf_repo,
        hf_teachers_prefix=args.hf_teachers_prefix,
        hf_ckpt_prefix=args.hf_ckpt_prefix if args.hf_ckpt_prefix is not None else base.hf_ckpt_prefix,
        stage2_pack_prefix=args.stage2_pack_prefix,
        surgical_npz_hf_path=args.surgical_npz_hf_path,
        extra_pack_manifests=tuple(extra_manifests),
        extra_pack_names=tuple(extra_names),
        extra_audio_prefixes=tuple(extra_audio),
        extra_teachers_prefixes=tuple(extra_teachers),
        extra_blocklist_paths=tuple(extra_bls),
        model_preset=args.model_preset,
        arch_preset=arch_preset,
        use_qk_norm=args.use_qk_norm,
        drop_ratio=eff_drop_ratio,
        use_block_attnres=args.use_block_attnres,
        loop_upper_repeats=args.loop_upper_repeats,
        device=args.device,
        tpu=args.tpu,
        batch_size=args.batch_size if args.batch_size is not None else base.batch_size,
        grad_accum=args.grad_accum if args.grad_accum is not None else base.grad_accum,
        total_steps_stage1=args.steps_stage1,
        total_steps_stage2=args.steps_stage2 if args.steps_stage2 is not None else base.total_steps_stage2,
        warmup_steps=args.warmup_steps,
        unmasked_tail_frac=(
            args.unmasked_tail_frac if args.unmasked_tail_frac is not None else base.unmasked_tail_frac
        ),
        val_frac=args.val_frac,
        data_fraction=args.data_fraction,
        max_train_tracks=args.max_train_tracks,
        use_teacher_whitener=not args.no_teacher_whitener,
        whitener_drop_pc1=base.whitener_drop_pc1,
        whitener_mode=args.whitener_mode if args.whitener_mode is not None else base.whitener_mode,
        whitener_remove_loudness_pc=(
            bool(args.remove_loudness_pc) if args.remove_loudness_pc is not None else base.whitener_remove_loudness_pc
        ),
        whitener_per_slot=(
            bool(args.whitener_per_slot) if args.whitener_per_slot is not None else base.whitener_per_slot
        ),
        whitener_use_loudness_norm_mask=(
            bool(args.loudness_norm_mask)
            if args.loudness_norm_mask is not None
            else base.whitener_use_loudness_norm_mask
        ),
        whitener_zca_eps_ratio=(
            float(args.whitener_zca_eps_ratio)
            if args.whitener_zca_eps_ratio is not None
            else base.whitener_zca_eps_ratio
        ),
        whitener_omar_zca_eps_ratio=(
            float(args.whitener_omar_zca_eps_ratio)
            if args.whitener_omar_zca_eps_ratio is not None
            else base.whitener_omar_zca_eps_ratio
        ),
        whitener_max_loud_w_norm=(
            float(args.whitener_max_loud_w_norm)
            if args.whitener_max_loud_w_norm is not None
            else base.whitener_max_loud_w_norm
        ),
        stage1_w_mulan=float(args.w_mulan) if args.w_mulan is not None else base.stage1_w_mulan,
        stage1_w_clap2=float(args.w_clap2) if args.w_clap2 is not None else base.stage1_w_clap2,
        stage1_min_eff_weight_mulan=(
            float(args.min_eff_weight_mulan)
            if args.min_eff_weight_mulan is not None
            else base.stage1_min_eff_weight_mulan
        ),
        stage1_min_eff_weight_clap2=(
            float(args.min_eff_weight_clap2)
            if args.min_eff_weight_clap2 is not None
            else base.stage1_min_eff_weight_clap2
        ),
        stage1_log_var_hi_mulan=(
            float(args.log_var_hi_mulan) if args.log_var_hi_mulan is not None else base.stage1_log_var_hi_mulan
        ),
        stage1_log_var_hi_clap2=(
            float(args.log_var_hi_clap2) if args.log_var_hi_clap2 is not None else base.stage1_log_var_hi_clap2
        ),
        stage1_rel_cos_weight=(
            float(args.rel_cos_weight) if args.rel_cos_weight is not None else base.stage1_rel_cos_weight
        ),
        stage1_rel_cos_loss_type=(
            str(args.rel_cos_loss_type) if args.rel_cos_loss_type is not None else base.stage1_rel_cos_loss_type
        ),
        wave4_upsample_factor=(
            float(args.wave4_upsample_factor)
            if args.wave4_upsample_factor is not None
            else base.wave4_upsample_factor
        ),
        cf_dim=int(args.cf_dim) if args.cf_dim is not None else base.cf_dim,
        mrl_dims=(
            tuple(int(tok.strip()) for tok in str(args.mrl_dims).split(",") if tok.strip())
            if args.mrl_dims is not None
            else base.mrl_dims
        ),
        svd_dim=int(args.svd_dim) if args.svd_dim is not None else base.svd_dim,
        use_acoustic_cf_residual=(
            bool(args.use_acoustic_cf_residual)
            if args.use_acoustic_cf_residual is not None
            else base.use_acoustic_cf_residual
        ),
        stage2_siglip_weight=(
            float(args.stage2_siglip_weight)
            if args.stage2_siglip_weight is not None
            else base.stage2_siglip_weight
        ),
        stage2_sym_infonce_weight=(
            float(args.stage2_sym_infonce_weight)
            if args.stage2_sym_infonce_weight is not None
            else base.stage2_sym_infonce_weight
        ),
        stage2_min_logit_scale=(
            float(args.stage2_min_logit_scale)
            if args.stage2_min_logit_scale is not None
            else base.stage2_min_logit_scale
        ),
        stage2_max_logit_scale=(
            float(args.stage2_max_logit_scale)
            if args.stage2_max_logit_scale is not None
            else base.stage2_max_logit_scale
        ),
        stage2_init_logit_scale=(
            float(args.stage2_init_logit_scale)
            if args.stage2_init_logit_scale is not None
            else base.stage2_init_logit_scale
        ),
        stage2_geo_anchor_weight=(
            float(args.stage2_geo_anchor_weight)
            if args.stage2_geo_anchor_weight is not None
            else base.stage2_geo_anchor_weight
        ),
        stage2_svd_weight=(
            float(args.stage2_svd_weight) if args.stage2_svd_weight is not None else base.stage2_svd_weight
        ),
        dispersive_weight=base.dispersive_weight,
        mulan_dispersive_weight=base.mulan_dispersive_weight,
        clap2_dispersive_weight=base.clap2_dispersive_weight,
        acoustic_mrl_weight=base.acoustic_mrl_weight,
        acoustic_mrl_dispersive_weight=base.acoustic_mrl_dispersive_weight,
        loudness_jitter_db=args.loudness_jitter_db,
        eq_tilt_db=args.eq_tilt_db,
        tail_mono_fold_prob=base.tail_mono_fold_prob,
        tail_spec_aug=base.tail_spec_aug,
        tail_drop_ratio=base.tail_drop_ratio,
        stage2_init_from_ema=bool(args.stage2_ema_init),
        stage2_batch_size=(
            args.stage2_batch_size
            if getattr(args, "stage2_batch_size", None) is not None
            else base.stage2_batch_size
        ),
        stage2_use_frozen_cache=(
            bool(args.stage2_frozen_cache) if args.stage2_frozen_cache is not None else base.stage2_use_frozen_cache
        ),
        stage2_cache_storage=args.stage2_cache_storage,
        stage2_cache_max_vram_gb=args.stage2_cache_max_vram_gb,
        stage2_cache_max_ram_gb=args.stage2_cache_max_ram_gb,
        stage2_lr_schedule=args.stage2_lr_schedule if args.stage2_lr_schedule is not None else base.stage2_lr_schedule,
        stage2_ema_decay=args.stage2_ema_decay if args.stage2_ema_decay is not None else base.stage2_ema_decay,
        stage2_val_use_ema=bool(args.stage2_val_use_ema),
        stage2_val_frac=args.stage2_val_frac if args.stage2_val_frac is not None else base.stage2_val_frac,
        stage2_val_every_steps=args.stage2_val_every_steps,
        stage2_source_weights=_parse_source_weights_spec(args.stage2_source_weights),
        stage2_track_debias_alpha=float(args.stage2_track_debias_alpha),
        stage2_exclude_same_artist_pos=bool(args.stage2_exclude_same_artist_pos),
        stage2_artist_pair_prob=float(args.stage2_artist_pair_prob),
        stage2_artist_source_weights=_parse_source_weights_spec(args.stage2_artist_source_weights),
        stage2_hard_neg_weight=float(args.stage2_hard_neg_weight),
        stage2_hard_neg_k=int(args.stage2_hard_neg_k),
        stage2_hard_neg_temp=float(args.stage2_hard_neg_temp),
        hard_neg_exclude_same_artist=bool(args.hard_neg_exclude_same_artist),
        stage2_hard_neg_path=args.stage2_hard_neg_path,
        stage2_unfreeze_blocks=int(args.stage2_unfreeze_blocks),
        stage2_lr_decay=float(args.stage2_lr_decay),
        stage2_trunk_lr=(
            float(args.stage2_trunk_lr) if args.stage2_trunk_lr is not None else None
        ),
        stage2_anchor_weight=float(args.stage2_anchor_weight),
        stage2_pairs_path=args.stage2_pairs_path,
        stage2_pair_pop_temp=float(args.stage2_pair_pop_temp),
        stage2_falcon_thresh=float(args.stage2_falcon_thresh),
        stage2_falcon_z_thresh=(
            float(args.stage2_falcon_z_thresh)
            if args.stage2_falcon_z_thresh is not None and float(args.stage2_falcon_z_thresh) > 0.0
            else None
        ),
        use_compile=not args.no_compile,
        use_fp8=args.use_fp8,
        ckpt_every_steps=args.ckpt_every_steps,
        push_checkpoints_to_hf=not args.no_hf_push,
        push_stage1_ckpt_to_hf=not args.skip_push_stage1_ckpt,
        async_hf_push=bool(args.async_hf_push),
        keep_local_step_ckpts=max(0, int(args.keep_local_step_ckpts)),
        keep_hf_step_ckpts=max(0, int(args.keep_hf_step_ckpts)),
        purge_hf_lfs_history=bool(args.purge_hf_lfs_history),
        preflight_seconds=args.preflight_seconds,
        min_mfu_pct=args.min_mfu_pct,
        preflight_only=bool(getattr(args, "preflight_only", False)),
        resume_from=args.resume_from,
        warm_start_from=getattr(args, "warm_start_from", None),
        warm_start_reset_heads=bool(getattr(args, "warm_start_reset_heads", True)),
        init_from_stage1=getattr(args, "init_from_stage1", None),
        init_from_stage1_use_ema=(
            bool(args.init_from_stage1_use_ema)
            if getattr(args, "init_from_stage1_use_ema", None) is not None
            else base.init_from_stage1_use_ema
        ),
        new_head_lr_mult=(
            float(args.new_head_lr_mult)
            if getattr(args, "new_head_lr_mult", None) is not None
            else base.new_head_lr_mult
        ),
        warmstart_freeze_trunk_steps=(
            int(args.warmstart_freeze_trunk_steps)
            if getattr(args, "warmstart_freeze_trunk_steps", None) is not None
            else base.warmstart_freeze_trunk_steps
        ),
        use_clap2_l_head=(
            bool(args.use_clap2_l_head)
            if getattr(args, "use_clap2_l_head", None) is not None
            else base.use_clap2_l_head
        ),
        clap2_l_dim=(
            int(args.clap2_l_dim) if getattr(args, "clap2_l_dim", None) is not None else base.clap2_l_dim
        ),
        clap2_l_sidecar_dirs=tuple(getattr(args, "clap2_l_sidecar_dir", []) or base.clap2_l_sidecar_dirs),
        require_full_clap2_l_coverage=bool(
            getattr(args, "require_full_clap2_l_coverage", False) or base.require_full_clap2_l_coverage
        ),
        stage1_w_clap2_l=(
            float(args.stage1_w_clap2_l)
            if getattr(args, "stage1_w_clap2_l", None) is not None
            else base.stage1_w_clap2_l
        ),
        stage1_min_eff_weight_clap2_l=(
            float(args.stage1_min_eff_weight_clap2_l)
            if getattr(args, "stage1_min_eff_weight_clap2_l", None) is not None
            else base.stage1_min_eff_weight_clap2_l
        ),
        stage1_log_var_hi_clap2_l=(
            float(args.stage1_log_var_hi_clap2_l)
            if getattr(args, "stage1_log_var_hi_clap2_l", None) is not None
            else base.stage1_log_var_hi_clap2_l
        ),
        stage1_koleo_weight=(
            float(args.stage1_koleo_weight)
            if getattr(args, "stage1_koleo_weight", None) is not None
            else base.stage1_koleo_weight
        ),
        stage1_koleo_heads=base.stage1_koleo_heads,
        stage1_rel_kl_weight=(
            float(args.stage1_rel_kl_weight)
            if getattr(args, "stage1_rel_kl_weight", None) is not None
            else base.stage1_rel_kl_weight
        ),
        stage1_rel_kl_temp=(
            float(args.stage1_rel_kl_temp)
            if getattr(args, "stage1_rel_kl_temp", None) is not None
            else base.stage1_rel_kl_temp
        ),
        stage1_cross_head_cov_weight=(
            float(args.stage1_cross_head_cov_weight)
            if getattr(args, "stage1_cross_head_cov_weight", None) is not None
            else base.stage1_cross_head_cov_weight
        ),
        stage1_vicreg_var_weight=(
            float(args.stage1_vicreg_var_weight)
            if getattr(args, "stage1_vicreg_var_weight", None) is not None
            else base.stage1_vicreg_var_weight
        ),
        stage1_vicreg_var_gamma=(
            float(args.stage1_vicreg_var_gamma)
            if getattr(args, "stage1_vicreg_var_gamma", None) is not None
            else base.stage1_vicreg_var_gamma
        ),
        stage1_chunks_per_track=(
            int(args.stage1_chunks_per_track)
            if getattr(args, "stage1_chunks_per_track", None) is not None
            else base.stage1_chunks_per_track
        ),
        stage1_chunk_consistency_weight=(
            float(args.stage1_chunk_consistency_weight)
            if getattr(args, "stage1_chunk_consistency_weight", None) is not None
            else base.stage1_chunk_consistency_weight
        ),
        stage1_chunk_consistency_heads=base.stage1_chunk_consistency_heads,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    args = parse_args(argv)
    tcfg = _train_cfg_from_args(args)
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
    res = run_production_training(tcfg, teacher_shard_dir=args.teacher_shard_dir)
    print(json.dumps(res, indent=2))
    return 0


__all__ = [
    "GPU_PEAK_BF16_TFLOPS",
    "GPU_PEAK_FP8_TFLOPS",
    "SCALING_MODEL_PRESETS",
    "WHITENED_TEACHER_KEYS",
    "WHITENED_TEACHER_KEYS_V22",
    "AlignedStage2CFDataset",
    "AsyncCUDAPrefetcher",
    "AsyncHFCheckpointUploader",
    "CachedStage2PairDataset",
    "DiskFrontendMmapCache",
    "DiskPcmMmapCache",
    "PairedChunkStage1BatchSampler",
    "PreflightConfig",
    "PreflightGateError",
    "ShmFrontendCache",
    "ShmOpusCache",
    "SpectralMasteringAugConfig",
    "Stage1Wave3Dataset",
    "Stage2AlignedAudioDataset",
    "Stage2AlignmentError",
    "Stage2FrozenTrunkCache",
    "TarAudioOffsetIndex",
    "TrainV2Config",
    "Wave3TeacherShardIndex",
    "ZeroLeakageViolationError",
    "apply_spectral_mastering_aug_with_mask",
    "apply_stage1_frontend_augs",
    "apply_stage1_waveform_augs",
    "apply_teacher_whitener_torch",
    "build_async_dataloader",
    "build_model_from_train_cfg",
    "collate_stage1_paired_chunks",
    "decode_center_window_fast",
    "estimate_stage1_peak_vram_gb",
    "estimate_stage2_frozen_cache_bytes",
    "evaluate_stage2_cf_val",
    "extract_stage2_frozen_trunk_cache",
    "fit_stage1_teacher_whitener",
    "get_gpu_peak_tflops",
    "make_worker_init_fn",
    "maybe_compile_model",
    "maybe_enable_torchao_fp8",
    "normalize_encoder_version",
    "parse_track_key_and_chunk_idx",
    "prune_local_step_ckpts",
    "push_checkpoint_to_hf",
    "prune_remote_hf_step_ckpts",
    "resolve_stage2_batch_size",
    "select_prunable_hf_step_ckpts",
    "run_preflight_gate",
    "run_production_training",
    "run_synthetic_pipeline_smoke",
    "select_optimal_batch_size",
    "validate_hf_ckpt_prefix",
    "select_stage2_cache_storage",
    "split_stage1_train_val_indices",
    "split_stage2_cf_train_val",
    "subsample_stage1_train_indices",
    "sync_stage2_pack_from_hf",
    "sync_teacher_shards_from_hf",
    "verify_stage2_acoustic_invariance",
]

if __name__ == "__main__":
    raise SystemExit(main())
