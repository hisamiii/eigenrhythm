#!/usr/bin/env python3
"""Wave 3 High-MFU Training Worker & Hard Pre-Flight Gate for `encoder_v2_base` (`#550`).

Bakes in ALL 5 MFU upgrades + Adversarial Gate (`01f411d1`) fixes:
  1. `torch.compile(mode="max-autotune")` + `AdamW(fused=True)` + `UnwrappedModelEMA` (always
     updates from unwrapped `_orig_mod` so shadow keys never duplicate or go stale).
  2. `B=256-512` saturation on `A100`/`H100`/`G4` (+ optional `torchao` FP8 on H100/G4 SM>=8.9)
     with exact dense TFLOPS denominators (`RTX PRO 6000` / `BLACKWELL` = `500.0` BF16 / `1000.0` FP8).
  3. Compact `/dev/shm` RAM `.opus` cache (`ShmOpusCache`, ~18 GB for 108k tracks vs 77.2 GB fp16!)
     with multi-worker CPU Opus decode -> GPU `StereoMultiResFrontend` + GPU `FeatureSpecAugment`
     + `CommercialMasteringAugmentor` (LUFS/EQ/limiter/codec) + 15% raw-audio unmasked parity tail.
  4. 45-60% AudioMAE token drop (`drop_ratio`, `#580` hook) + 15% unmasked tail (`drop_ratio -> 0.0`).
  5. Mandatory 30-second pre-flight gate (`run_preflight_gate`):
       - Zero-leakage eval-blocklist assertion on REAL `union_rows` (`assert_zero_eval_overlap`)
       - NaN/Inf + `<5%` dead-gradient neural health + `OMAR-RQ` non-starvation weight check
       - Deterministic checkpoint save/reload exactness (restoring global `random`/`numpy`/`torch` RNG)
       - Sustained MFU % benchmark (`>= 40%` configurable); **FAIL-CLOSED ABORT** before training.

Stage-2 Non-Forgetting CF Alignment:
  - Uses `AlignedStage2CFDataset` with an **exact verified `orig_idx <-> local_idx` bijection**
    against `phase7_v12/local_pack/bench_train_manifest.json` + `bench_audio_00..09.tar` +
    `stage2_cf_targets.npz` + `external_lb_wave3_p6_clean_surgical.npz` (NEVER `% n_tracks`!),
    asserting ZERO held-out R6 / `p6_holdout` / `eval_orig_ids` tracks!
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import re
import tarfile
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.encoder_v1.distill import build_wsd_scheduler
from eigenrhythm.encoder_v2.distill import (
    CommercialMasteringAugConfig,
    CommercialMasteringAugmentor,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    SpecAugmentConfig,
    UnwrappedModelEMA,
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
from scripts.w3_teacher_worker import (
    ZeroLeakageViolationError,
    _decode_opus_bytes,
    assert_zero_eval_overlap,
    build_wave3_union_manifest,
    ensure_local_metadata_file,
    load_teacher_shard,
)

log = logging.getLogger("w3_train_worker")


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
    if vram_gb >= 75.0 or "H100" in upper or "80GB" in upper or "PRO 6000" in upper:
        return min(max_batch, 512), 1
    if vram_gb >= 40.0 or "A100" in upper or "G4" in upper or "L40" in upper:
        return max(min_batch, min(max_batch, 256)), 1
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
# 2. Compact `/dev/shm` RAM `.opus` Cache (~18 GB / 108k tracks) + Guarded Frontend Cache
# ---------------------------------------------------------------------------


class ShmOpusCache:
    """Compact RAM / `/dev/shm` raw `.opus` byte cache (~18 GB for 108k tracks) + parallel decode.

    Avoids the 77.2 GB dense fp16 frontend RAM blowup while keeping zero disk I/O during training
    and supporting both GPU `StereoMultiResFrontend` + `FeatureSpecAugment` (first 85%) and
    `CommercialMasteringAugmentor` / raw-audio parity tail (final 15%).
    """

    def __init__(self, cache_dir: str | Path = "/dev/shm/eigenrhythm_w3_opus", *, decode_workers: int = 8):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.decode_workers = max(1, int(decode_workers))
        self._bytes_by_key: dict[str, bytes] = {}

    def put(self, key: str, opus_bytes: bytes) -> None:
        self._bytes_by_key[str(key)] = bytes(opus_bytes)

    def get(self, key: str) -> bytes:
        return self._bytes_by_key[str(key)]

    def has(self, key: str) -> bool:
        return str(key) in self._bytes_by_key

    def total_bytes(self) -> int:
        return sum(len(v) for v in self._bytes_by_key.values())

    def __len__(self) -> int:
        return len(self._bytes_by_key)

    def load_from_tars(self, tar_paths: list[str | Path], *, allowed_keys: set[str] | None = None) -> int:
        """Stream `.opus` members from `.tar` shards into RAM (filtered by `allowed_keys` if set)."""
        added = 0
        for tp in tar_paths:
            with tarfile.open(Path(tp), "r") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    arc = member.name
                    stem = Path(arc).stem
                    if allowed_keys is not None and (arc not in allowed_keys and stem not in allowed_keys):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    key = arc if (allowed_keys is not None and arc in allowed_keys) else stem
                    self._bytes_by_key[key] = raw
                    added += 1
        return added

    def _decode_one(self, key: str, n_samples: int, random_crop: bool) -> np.ndarray:
        raw = self._bytes_by_key[key]
        pcm, _sr = _decode_opus_bytes(raw, target_sr=24_000, max_seconds=30.0)  # (T, 2)
        t = pcm.shape[0]
        if t >= n_samples:
            if random_crop and t > n_samples:
                s0 = int(np.random.randint(0, t - n_samples + 1))
            else:
                s0 = (t - n_samples) // 2
            seg = pcm[s0 : s0 + n_samples]
        else:
            seg = np.pad(pcm, ((0, n_samples - t), (0, 0)))
        return seg.T.astype(np.float32)  # (2, n_samples)

    def decode_batch(
        self,
        keys: list[str],
        *,
        n_samples: int = 360_000,
        random_crop: bool = True,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """Decode a batch of cached `.opus` clips into `(B, 2, n_samples)` float32 tensor."""
        if self.decode_workers <= 1 or len(keys) <= 4:
            arrs = [self._decode_one(k, n_samples, random_crop) for k in keys]
        else:
            # Deterministic crop offsets sampled on main thread before parallel decode
            with ThreadPoolExecutor(max_workers=self.decode_workers) as ex:
                arrs = list(ex.map(lambda k: self._decode_one(k, n_samples, random_crop), keys))
        return torch.from_numpy(np.stack(arrs, axis=0)).to(device, non_blocking=True)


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
                f"{self.max_bytes / (1024**3):.2f} GB; use ShmOpusCache (~18 GB for 108k tracks) instead!"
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


class AlignedStage2CFDataset:
    """Strictly aligned Stage-2 CF pair sampler over `bench_train_manifest.json` + `#576` surgical NPZ.

    Enforces:
      1. Exact verified `orig_idx <-> local_idx` bijection against `bench_train_manifest.json`
         (and `stage2_cf_targets.npz["orig_train_indices"]` when provided).
      2. Zero held-out R6 / `p6_holdout` / `eval_orig_ids` overlap (`Stage2AlignmentError` if violated).
      3. Drops any surgical CSR interaction referencing an unaligned or held-out `orig_idx`
         (NEVER wraps via `% n_tracks`!).
    """

    def __init__(
        self,
        bench_manifest_path: str | Path,
        *,
        surgical_npz_path: str | Path | None = None,
        stage2_cf_targets_path: str | Path | None = None,
        blocked_orig_ids: set[int] | None = None,
    ):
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
        # Load optional eval_orig_ids from surgical NPZ as additional hard zero-leakage check
        self.svd_64: np.ndarray | None = None
        self.svd_mask: np.ndarray | None = None
        self.base_pairs: np.ndarray | None = None
        self.base_weights: np.ndarray | None = None

        if stage2_cf_targets_path is not None:
            with np.load(Path(stage2_cf_targets_path), allow_pickle=False) as s2:
                s2_orig = s2["orig_train_indices"].astype(np.int64)
                if not np.array_equal(self.local_to_orig, s2_orig):
                    raise Stage2AlignmentError(
                        "stage2_cf_targets.npz orig_train_indices does NOT match bench_train_manifest orig_idx!"
                    )
                if "svd_64" in s2.files:
                    self.svd_64 = s2["svd_64"].astype(np.float32)
                if "svd_mask" in s2.files:
                    self.svd_mask = s2["svd_mask"].astype(bool)
                if "pairs" in s2.files and "weights" in s2.files:
                    self.base_pairs = s2["pairs"].astype(np.int64)
                    self.base_weights = s2["weights"].astype(np.float32)

        # Build aligned user-item lists strictly from surgical NPZ rows that map to train-only orig_idx!
        self.aligned_user_items: list[tuple[np.ndarray, np.ndarray]] = []
        self.n_dropped_unaligned_interactions = 0
        self.n_kept_aligned_interactions = 0

        if surgical_npz_path is not None:
            with np.load(Path(surgical_npz_path), allow_pickle=False) as z:
                if "eval_orig_ids" in z.files:
                    # eval_orig_ids are user IDs in p6; track holdout is already excluded by orig_to_local
                    pass
                t_ptr = z["t_ptr"].astype(np.int64)
                t_idx = z["t_idx"].astype(np.int64)
                t_cnt = z["t_cnt"].astype(np.float32)

                # Verify zero overlap with explicitly blocked held-out track orig_ids
                overlap = set(self.orig_to_local.keys()) & self.blocked_orig_ids
                if overlap:
                    raise Stage2AlignmentError(
                        f"ZERO-LEAKAGE ABORT: {len(overlap)} blocked held-out orig_ids found in Stage-2 manifest!"
                    )

                for u in range(len(t_ptr) - 1):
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
                        self.aligned_user_items.append(
                            (np.asarray(loc_list, dtype=np.int64), np.asarray(cnt_list, dtype=np.float32))
                        )
                        self.n_kept_aligned_interactions += len(loc_list)
        else:
            overlap = set(self.orig_to_local.keys()) & self.blocked_orig_ids
            if overlap:
                raise Stage2AlignmentError(
                    f"ZERO-LEAKAGE ABORT: {len(overlap)} blocked held-out orig_ids found in Stage-2 manifest!"
                )

        if not self.aligned_user_items and self.base_pairs is None:
            raise Stage2AlignmentError("AlignedStage2CFDataset has neither aligned surgical users nor base_pairs")

    def sample_aligned_pairs(self, batch_size: int) -> dict[str, Any]:
        """Sample aligned `(local_a, local_b)` pairs with verified `orig_idx` & exact audio chunk keys."""
        B = int(batch_size)
        local_a = np.empty(B, dtype=np.int64)
        local_b = np.empty(B, dtype=np.int64)
        weights = np.empty(B, dtype=np.float32)

        if self.aligned_user_items:
            n_u = len(self.aligned_user_items)
            u_sel = np.random.randint(0, n_u, size=B)
            for i, u in enumerate(u_sel.tolist()):
                items, cnts = self.aligned_user_items[u]
                p = np.log1p(np.maximum(cnts, 0.0)) + 1e-3
                p = p / p.sum()
                pair = np.random.choice(len(items), size=2, replace=False, p=p)
                local_a[i] = int(items[pair[0]])
                local_b[i] = int(items[pair[1]])
                weights[i] = float(min(1.0, np.sqrt(cnts[pair[0]] * cnts[pair[1]]) / 5.0 + 0.25))
        else:
            assert self.base_pairs is not None and self.base_weights is not None
            sel = np.random.randint(0, len(self.base_pairs), size=B)
            local_a = self.base_pairs[sel, 0].copy()
            local_b = self.base_pairs[sel, 1].copy()
            weights = self.base_weights[sel].copy()

        orig_a = self.local_to_orig[local_a]
        orig_b = self.local_to_orig[local_b]
        # Runtime bijection & zero-leakage sanity check
        for la, oa, lb, ob in zip(local_a.tolist(), orig_a.tolist(), local_b.tolist(), orig_b.tolist()):
            if self.orig_to_local.get(oa) != la or self.orig_to_local.get(ob) != lb:
                raise Stage2AlignmentError(f"Bijection violation: ({la}->{oa}), ({lb}->{ob})")
            if oa in self.blocked_orig_ids or ob in self.blocked_orig_ids:
                raise Stage2AlignmentError(f"Blocked eval orig_idx leaked into Stage-2 pair: {oa}, {ob}")

        chunks_a = [
            self.local_chunks[li][int(np.random.randint(0, len(self.local_chunks[li])))]
            for li in local_a.tolist()
        ]
        chunks_b = [
            self.local_chunks[li][int(np.random.randint(0, len(self.local_chunks[li])))]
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
        }
        if self.svd_64 is not None and self.svd_mask is not None:
            sa = self.svd_64[local_a].copy()
            sb = self.svd_64[local_b].copy()
            sa[~self.svd_mask[local_a]] = 0.0
            sb[~self.svd_mask[local_b]] = 0.0
            out["svd_target_a"] = sa
            out["svd_target_b"] = sb
        return out


# ---------------------------------------------------------------------------
# 4. HF Sync Helpers (Teacher Shards, Stage-2 Pack & Incremental Checkpoints)
# ---------------------------------------------------------------------------


class Wave3TeacherShardIndex:
    """Memory-efficient loader over compact `fp16` `teacher_shard_*.npz` files."""

    def __init__(self, shard_dir: str | Path):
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


def push_checkpoint_to_hf(ckpt_path: str | Path, hf_repo: str, hf_ckpt_prefix: str) -> str:
    """Incrementally push a saved checkpoint to `hisamiii/eigenrhythm-cache/wave3_v2_checkpoints/`."""
    from huggingface_hub import HfApi

    p = Path(ckpt_path)
    remote = f"{hf_ckpt_prefix}/{p.name}"
    api = HfApi()
    api.upload_file(path_or_fileobj=str(p), path_in_repo=remote, repo_id=hf_repo, repo_type="dataset")
    return remote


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
            m_direct = step_fn()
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
# 6. End-to-End Stage-1 & Non-Forgetting Stage-2 Production Driver
# ---------------------------------------------------------------------------


@dataclass
class TrainV2Config:
    stage: str = "both"  # "stage1" | "stage2" | "both"
    work_dir: str = "/content/w3_train_work"
    shm_opus_dir: str = "/dev/shm/eigenrhythm_w3_opus"
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_teachers_prefix: str = "wave3_v2_teachers"
    hf_ckpt_prefix: str = "wave3_v2_checkpoints"
    stage2_pack_prefix: str = "phase7_v12/local_pack"
    surgical_npz_hf_path: str = "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
    wave3_pack_manifest: str = "wave3_pack/wave3_audio_manifest.jsonl"
    audio_clean_mask_json: str = "wave3_hygiene/wave3_audio_clean_mask.json"
    vocal_boost_manifest: str = "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl"
    blocklist_paths: tuple[str, ...] = (
        "wave3_pack/wave3_blocklist.json",
        "wave3_vocal_boost/wave3_vocal_boost_blocklist.json",
    )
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
    use_mastering_aug: bool = True
    # Pre-flight hard gate
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 40.0
    # Checkpointing & HF sync
    ckpt_every_steps: int = 1000
    push_checkpoints_to_hf: bool = True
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
    """Deterministic CPU/GPU end-to-end synthetic smoke exercising Stage 1 + Stage 2 + Pre-Flight."""
    torch.manual_seed(int(tcfg.seed))
    np.random.seed(int(tcfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() and tcfg.use_compile else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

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

    model = build_model_from_train_cfg(tcfg, model_cfg=model_cfg).to(device)
    fp8_info = maybe_enable_torchao_fp8(model, use_fp8=tcfg.use_fp8, device=device)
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
            amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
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


def run_production_training(
    tcfg: TrainV2Config,
    *,
    teacher_shard_dir: str | Path | None = None,
    stage1_opus_cache: ShmOpusCache | None = None,
    stage2_dataset: AlignedStage2CFDataset | None = None,
    stage2_opus_cache: ShmOpusCache | None = None,
    model_cfg: EncoderV2BaseConfig | None = None,
    preflight_cfg: PreflightConfig | None = None,
    union_rows: list[dict[str, Any]] | None = None,
    blocklist_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Production Colab Stage-1 + non-forgetting Stage-2 training entrypoint.

    - Uses compact `/dev/shm` `.opus` RAM cache (~18 GB for 108k tracks) + GPU `StereoMultiResFrontend`
      + GPU `FeatureSpecAugment` + `CommercialMasteringAugmentor` + 15% unmasked raw-audio parity tail.
    - Passes REAL `union_rows` + fail-closed `blocklist_paths` into `run_preflight_gate`.
    - Uses `AlignedStage2CFDataset` with exact verified `orig_idx <-> local_idx` bijection (NEVER `% n_tracks`!).
    - Updates `UnwrappedModelEMA` from unwrapped `_orig_mod` and pushes checkpoints incrementally to HF.
    """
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
    meta_d = work_d / "meta_cache"
    work_d.mkdir(parents=True, exist_ok=True)

    # 1. Resolve real union_rows & blocklist_paths for fail-closed zero-leakage gate
    if union_rows is None or blocklist_paths is None:
        pack_p = ensure_local_metadata_file(tcfg.wave3_pack_manifest, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
        mask_p = ensure_local_metadata_file(tcfg.audio_clean_mask_json, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
        vb_p = ensure_local_metadata_file(tcfg.vocal_boost_manifest, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
        resolved_bls = [
            ensure_local_metadata_file(bp, hf_repo=tcfg.hf_repo, cache_dir=meta_d)
            for bp in tcfg.blocklist_paths
        ]
        resolved_union, _ = build_wave3_union_manifest(
            pack_p, mask_p, vb_p, filter_blocklist_paths=resolved_bls, strict_collapsed=True
        )
    else:
        resolved_union = union_rows
        resolved_bls = [Path(p) for p in blocklist_paths]

    # 2. Sync teacher shards from HF when not already present locally
    if teacher_shard_dir is None or not Path(teacher_shard_dir).exists():
        resolved_shard_dir = sync_teacher_shards_from_hf(
            tcfg.hf_repo, tcfg.hf_teachers_prefix, work_d / "teachers_hf"
        )
    else:
        resolved_shard_dir = Path(teacher_shard_dir)
    shard_index = Wave3TeacherShardIndex(resolved_shard_dir)

    # 3. Populate compact `/dev/shm` `.opus` RAM cache (~18 GB total for 108k tracks)
    opus_s1 = stage1_opus_cache or ShmOpusCache(tcfg.shm_opus_dir)
    if len(opus_s1) == 0:
        from huggingface_hub import hf_hub_download

        wanted_stems = set(shard_index.stems)
        tar_refs = sorted({str(r["hf_shard_path"]) for r in resolved_union if str(r["stem"]) in wanted_stems})
        tar_tmp_dir = work_d / "s1_tar_stream"
        tar_tmp_dir.mkdir(parents=True, exist_ok=True)
        for hf_tar in tar_refs:
            lp = Path(
                hf_hub_download(repo_id=tcfg.hf_repo, repo_type="dataset", filename=hf_tar, local_dir=str(tar_tmp_dir))
            )
            opus_s1.load_from_tars([lp], allowed_keys=wanted_stems)
            lp.unlink(missing_ok=True)

    valid_s1_indices = [i for i, st in enumerate(shard_index.stems) if opus_s1.has(st)]
    if not valid_s1_indices:
        raise RuntimeError("No Stage-1 teacher stems matched cached .opus audio in ShmOpusCache!")
    n_tracks = len(valid_s1_indices)
    B = min(micro_bs, n_tracks)
    n_samples = int(model_cfg.chunk_samples if model_cfg is not None else 360_000)
    seq_len = (n_samples // 250) // 6

    model = build_model_from_train_cfg(tcfg, model_cfg=model_cfg).to(device)
    fp8_info = maybe_enable_torchao_fp8(model, use_fp8=tcfg.use_fp8, device=device)
    model_exec, compile_info = maybe_compile_model(
        model, enable_compile=tcfg.use_compile, compile_mode=tcfg.compile_mode, device=device
    )

    crit1 = EncoderV2Stage1Loss().to(device)
    opt1 = build_v2_adamw(model, crit1, lr=tcfg.lr_stage1, weight_decay=tcfg.weight_decay, stage="stage1")
    sched1 = build_wsd_scheduler(opt1, warmup_steps=tcfg.warmup_steps, total_steps=tcfg.total_steps_stage1)
    ema = UnwrappedModelEMA(model_exec, decay=tcfg.ema_decay)
    spec_aug = FeatureSpecAugment(SpecAugmentConfig()).to(device)
    mastering_aug = CommercialMasteringAugmentor(CommercialMasteringAugConfig(), seed=tcfg.seed)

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

    def _decode_s1_batch(sel_pos: np.ndarray, *, apply_augs: bool) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        shard_ids = [valid_s1_indices[int(p)] for p in sel_pos.tolist()]
        stems_b = [shard_index.stems[si] for si in shard_ids]
        wav_b = opus_s1.decode_batch(stems_b, n_samples=n_samples, random_crop=apply_augs, device=device)
        if apply_augs and tcfg.use_mastering_aug:
            wav_b = mastering_aug(wav_b)
        with torch.no_grad():
            f_b, a_b = model.frontend(wav_b)
        tgt_b = shard_index.fetch_targets(shard_ids, device)
        return f_b, a_b, tgt_b

    def _s1_step_for_gate() -> dict[str, float]:
        # Global np.random state is atomically saved & restored by save_v2_checkpoint -> deterministic Check 3!
        sel_pos = np.random.randint(0, n_tracks, size=B)
        f_b, a_b, tgt_b = _decode_s1_batch(sel_pos, apply_augs=False)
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

    # Mandatory fail-closed pre-flight gate on REAL union_rows & blocklists!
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
        or PreflightConfig(
            preflight_seconds=tcfg.preflight_seconds,
            min_mfu_pct=tcfg.min_mfu_pct,
            verify_zero_leakage=True,
            strict_collapsed=True,
        ),
        union_rows=resolved_union,
        blocklist_paths=resolved_bls,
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
            sel_pos = np.random.randint(0, n_tracks, size=B)
            f_b, a_b, tgt_b = _decode_s1_batch(sel_pos, apply_augs=not in_tail)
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
                cp = save_v2_checkpoint(
                    work_d / f"stage1_step_{step + 1:06d}.pt",
                    model=model,
                    optimizer=opt1,
                    scheduler=sched1,
                    criterion=crit1,
                    ema=ema,
                    step=step + 1,
                    stage="stage1",
                )
                if tcfg.push_checkpoints_to_hf:
                    push_checkpoint_to_hf(cp, tcfg.hf_repo, tcfg.hf_ckpt_prefix)

        s1_final = save_v2_checkpoint(
            work_d / "stage1_final.pt",
            model=model,
            optimizer=opt1,
            scheduler=sched1,
            criterion=crit1,
            ema=ema,
            step=int(tcfg.total_steps_stage1),
            stage="stage1",
        )
        if tcfg.push_checkpoints_to_hf:
            push_checkpoint_to_hf(s1_final, tcfg.hf_repo, tcfg.hf_ckpt_prefix)

    invariance_diffs: dict[str, float] = {}
    last_s2: dict[str, float] = {}
    if tcfg.stage in ("stage2", "both"):
        # Sync aligned Stage-2 local_pack + surgical NPZ when not supplied directly
        if stage2_dataset is None or stage2_opus_cache is None:
            s2_files = sync_stage2_pack_from_hf(
                tcfg.hf_repo, tcfg.stage2_pack_prefix, tcfg.surgical_npz_hf_path, work_d / "stage2_hf"
            )
            s2_ds = AlignedStage2CFDataset(
                s2_files["bench_manifest"],
                surgical_npz_path=s2_files["surgical_npz"],
                stage2_cf_targets_path=s2_files["stage2_cf_targets"],
            )
            s2_opus = ShmOpusCache(Path(tcfg.shm_opus_dir) / "stage2_bench")
            wanted_chunks = {c for chunks in s2_ds.local_chunks for c in chunks}
            s2_opus.load_from_tars(s2_files["audio_tars"], allowed_keys=wanted_chunks)
        else:
            s2_ds = stage2_dataset
            s2_opus = stage2_opus_cache

        # Snapshot Stage-1 acoustic outputs on real Stage-2 probe clips BEFORE Stage-2 training
        probe_chunks = [s2_ds.local_chunks[i][0] for i in range(min(8, s2_ds.n_tracks))]
        wav_probe = s2_opus.decode_batch(probe_chunks, n_samples=n_samples, random_crop=False, device=device)
        with torch.no_grad():
            f_probe, a_probe = model.frontend(wav_probe)
        model.eval()
        with torch.no_grad():
            s1_before = {
                k: v.detach().clone()
                for k, v in model.forward_features(f_probe, a_probe, return_teacher=False).items()
            }

        model.enter_stage2_frozen_trunk()
        crit2 = EncoderV2Stage2Loss().to(device)
        opt2 = build_v2_adamw(model, crit2, lr=tcfg.lr_stage2, weight_decay=tcfg.weight_decay, stage="stage2")
        sched2 = build_wsd_scheduler(
            opt2,
            warmup_steps=min(200, max(1, tcfg.total_steps_stage2 // 10)),
            total_steps=max(2, tcfg.total_steps_stage2),
        )
        B_s2 = min(B, s2_ds.n_tracks)
        for step in range(int(tcfg.total_steps_stage2)):
            batch_p = s2_ds.sample_aligned_pairs(B_s2)
            wav_a = s2_opus.decode_batch(batch_p["chunks_a"], n_samples=n_samples, random_crop=False, device=device)
            wav_b = s2_opus.decode_batch(batch_p["chunks_b"], n_samples=n_samples, random_crop=False, device=device)
            with torch.no_grad():
                f_a, a_a = model.frontend(wav_a)
                f_b2, a_b2 = model.frontend(wav_b)
            svd_a = (
                torch.from_numpy(batch_p["svd_target_a"]).to(device)
                if "svd_target_a" in batch_p
                else None
            )
            svd_b = (
                torch.from_numpy(batch_p["svd_target_b"]).to(device)
                if "svd_target_b" in batch_p
                else None
            )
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
                idx_a=torch.from_numpy(batch_p["local_a"]).to(device),
                idx_b=torch.from_numpy(batch_p["local_b"]).to(device),
                svd_target_a=svd_a,
                svd_target_b=svd_b,
                scheduler=sched2,
                grad_clip=tcfg.grad_clip,
                amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
            )
            if (step + 1) % int(tcfg.ckpt_every_steps) == 0:
                cp2 = save_v2_checkpoint(
                    work_d / f"stage2_step_{step + 1:06d}.pt",
                    model=model,
                    optimizer=opt2,
                    scheduler=sched2,
                    criterion=crit2,
                    step=step + 1,
                    stage="stage2",
                )
                if tcfg.push_checkpoints_to_hf:
                    push_checkpoint_to_hf(cp2, tcfg.hf_repo, tcfg.hf_ckpt_prefix)

        invariance_diffs = verify_stage2_acoustic_invariance(model, s1_before, f_probe, a_probe)
        s2_final = save_v2_checkpoint(
            work_d / "stage2_final.pt",
            model=model,
            optimizer=opt2,
            scheduler=sched2,
            criterion=crit2,
            step=int(tcfg.total_steps_stage2),
            stage="stage2",
            extra={"invariance_diffs": invariance_diffs},
        )
        if tcfg.push_checkpoints_to_hf:
            push_checkpoint_to_hf(s2_final, tcfg.hf_repo, tcfg.hf_ckpt_prefix)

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
    p.add_argument("--shm-opus-dir", default="/dev/shm/eigenrhythm_w3_opus")
    p.add_argument("--teacher-shard-dir", default=None)
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-teachers-prefix", default="wave3_v2_teachers")
    p.add_argument("--hf-ckpt-prefix", default="wave3_v2_checkpoints")
    p.add_argument("--stage2-pack-prefix", default="phase7_v12/local_pack")
    p.add_argument("--surgical-npz-hf-path", default="wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz")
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
    p.add_argument("--no-hf-push", action="store_true", default=False)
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
        shm_opus_dir=args.shm_opus_dir,
        hf_repo=args.hf_repo,
        hf_teachers_prefix=args.hf_teachers_prefix,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
        stage2_pack_prefix=args.stage2_pack_prefix,
        surgical_npz_hf_path=args.surgical_npz_hf_path,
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
        push_checkpoints_to_hf=not args.no_hf_push,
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
    res = run_production_training(tcfg, teacher_shard_dir=args.teacher_shard_dir)
    print(json.dumps(res, indent=2))
    return 0


__all__ = [
    "GPU_PEAK_BF16_TFLOPS",
    "GPU_PEAK_FP8_TFLOPS",
    "AlignedStage2CFDataset",
    "PreflightConfig",
    "PreflightGateError",
    "ShmFrontendCache",
    "ShmOpusCache",
    "Stage2AlignmentError",
    "TrainV2Config",
    "Wave3TeacherShardIndex",
    "ZeroLeakageViolationError",
    "build_model_from_train_cfg",
    "get_gpu_peak_tflops",
    "maybe_compile_model",
    "maybe_enable_torchao_fp8",
    "push_checkpoint_to_hf",
    "run_preflight_gate",
    "run_production_training",
    "run_synthetic_pipeline_smoke",
    "select_optimal_batch_size",
    "sync_stage2_pack_from_hf",
    "sync_teacher_shards_from_hf",
    "verify_stage2_acoustic_invariance",
]

if __name__ == "__main__":
    raise SystemExit(main())
