#!/usr/bin/env python3
"""Stream HF audio tars on V6E1 TPU (or GPU/CPU) to build #731 V3 stores:
  1. `v3_init_from_622b.pt`: deterministic `EncoderV3ChunkAggNet` initialized from `#622b`.
  2. `v3_windows/`: compact `(N_mega, 2, 240, 1440)` fp16 `RawAudioWindowStore` + `item_to_slot.npy`.
  3. `v3_aspects/`: `(N_catalog, 8, 256)` fp16 `PreExtractedV3EmbeddingStore` aligned 1:1 with `v3_init_from_622b.pt`.

Deletes each HF audio tar immediately after decoding to keep disk usage bounded.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.device import (
    amp_device_type,
    is_tpu_device,
    is_xla_device,
    physical_cpu_count,
    resolve_torch_device,
    tpu_sync,
    xla_sync,
)
from eigenrhythm.encoder_v1.frontend import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    StereoMultiResFrontend,
    extract_stft_features_numpy,
)
from eigenrhythm.encoder_v3 import EncoderV3ChunkAggNet, EncoderV3Config

HF_REPO = "hisamiii/eigenrhythm-cache"
TAR_PREFIXES = (
    "raw_audio_731",
    "raw_audio_788_netlabels",
    "wave3_pack/audio_shards",
    "wave3_vocal_boost/audio_shards",
    "wave4_expansion/audio_shards",
    "wave0_previews",
)
DEFAULT_MAX_WINDOWS = 8
WINDOW_STORAGE_MODES: tuple[str, ...] = ("on_the_fly", "sharded_u8", "memmap_fp16")
DEFAULT_WINDOW_STORAGE_MODE = "on_the_fly"
DEFAULT_MAX_WINDOW_STORE_GB = 120.0
DEFAULT_SHARD_TRACKS = 2048
WINDOW_FEATS_H = 240
WINDOW_FEATS_T = 1440
WINDOW_AUX_C = 4


def estimate_store_footprint_bytes(
    n_tracks: int,
    *,
    max_windows: int = DEFAULT_MAX_WINDOWS,
    d_aspect: int = 256,
    window_storage_mode: str = DEFAULT_WINDOW_STORAGE_MODE,
) -> dict[str, Any]:
    """Compute exact bytes/track and total/700k projected disk footprint for a window storage mode."""
    n = max(0, int(n_tracks))
    w = max(1, int(max_windows))
    d = max(1, int(d_aspect))
    # v3_aspects/: aspects (8, D) fp16 + arc_tokens (4, D) fp16 + dynamics_16 (16,) fp16
    aspects_bpt = (8 * d + 4 * d + 16) * 2
    if window_storage_mode == "on_the_fly":
        # window_mask (W,) bool + compact tar-pointer index (~160 B JSON) + int64 offset/size (16 B) + item_to_slot (4 B)
        windows_bpt = w + 160 + 16 + 4
    elif window_storage_mode == "sharded_u8":
        # per-shard uint8 window_feats (W, 240, 1440) + fp16 min/scale (2*W*2) + fp16 aux (W, 1440, 4)*2 + mask (W)
        windows_bpt = w * (WINDOW_FEATS_H * WINDOW_FEATS_T + 4 + WINDOW_FEATS_T * WINDOW_AUX_C * 2 + 1)
    elif window_storage_mode == "memmap_fp16":
        # flat fp16 window_feats (W, 240, 1440)*2 + fp16 aux (W, 1440, 4)*2 + mask (W)
        windows_bpt = w * (WINDOW_FEATS_H * WINDOW_FEATS_T * 2 + WINDOW_FEATS_T * WINDOW_AUX_C * 2 + 1)
    else:
        raise ValueError(f"Unknown window_storage_mode={window_storage_mode!r}; expected one of {WINDOW_STORAGE_MODES}")

    total_bpt = aspects_bpt + windows_bpt
    return {
        "window_storage_mode": window_storage_mode,
        "n_tracks": n,
        "max_windows": w,
        "d_aspect": d,
        "aspects_bytes_per_track": aspects_bpt,
        "windows_bytes_per_track": windows_bpt,
        "total_bytes_per_track": total_bpt,
        "aspects_total_gb": round((aspects_bpt * n) / 1e9, 4),
        "windows_total_gb": round((windows_bpt * n) / 1e9, 4),
        "total_gb": round((total_bpt * n) / 1e9, 4),
        "projected_700k_windows_gb": round((windows_bpt * 700_000) / 1e9, 4),
        "projected_700k_total_gb": round((total_bpt * 700_000) / 1e9, 4),
    }


def quantize_windows_u8(wf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Affine per-window uint8 quantization `(N, W, H, T) -> (u8, lo_fp16, scale_fp16)`."""
    src = np.asarray(wf, dtype=np.float32)
    if not np.isfinite(src).all():
        raise RuntimeError("FAIL-CLOSED: non-finite window_feats before uint8 quantization")
    lo = src.min(axis=(-2, -1))
    hi = src.max(axis=(-2, -1))
    scale = np.maximum((hi - lo) / 255.0, 1e-6).astype(np.float32)
    q = np.clip(np.round((src - lo[..., None, None]) / scale[..., None, None]), 0.0, 255.0).astype(np.uint8)
    return q, safe_cast_fp16(lo, label="window_feats_lo"), safe_cast_fp16(scale, label="window_feats_scale")


def dequantize_windows_u8(q: np.ndarray, lo: np.ndarray, scale: np.ndarray, *, out_dtype: Any = np.float16) -> np.ndarray:
    """Invert `quantize_windows_u8` cleanly."""
    val = q.astype(np.float32) * scale.astype(np.float32)[..., None, None] + lo.astype(np.float32)[..., None, None]
    if out_dtype == np.float16:
        return safe_cast_fp16(val, label="dequant_window_feats")
    return val.astype(out_dtype, copy=False)


def validate_item_to_slot(item_to_slot: np.ndarray | None, *, n_slots: int) -> np.ndarray | None:
    """Killer #10 fail-closed validation for catalog item_id -> store slot mapping."""
    if item_to_slot is None:
        return None
    if not np.issubdtype(item_to_slot.dtype, np.integer) or item_to_slot.ndim != 1:
        raise ValueError(
            f"FAIL-CLOSED (Killer #10): item_to_slot must be 1D integer array, "
            f"got shape={item_to_slot.shape} dtype={item_to_slot.dtype}"
        )
    slots_arr = np.asarray(item_to_slot, dtype=np.int64)
    valid_slots = slots_arr[slots_arr >= 0]
    if valid_slots.size > 0:
        if int(valid_slots.max()) >= int(n_slots):
            raise ValueError(
                f"FAIL-CLOSED (Killer #10): item_to_slot max={int(valid_slots.max())} >= n_items={int(n_slots)}"
            )
        if np.unique(valid_slots).size != valid_slots.size:
            raise ValueError(
                "FAIL-CLOSED (Killer #10): item_to_slot contains duplicate non-negative slot indices!"
            )
    return item_to_slot


def resolve_slots_for_fetch(
    item_ids: np.ndarray,
    valid_mask: np.ndarray,
    *,
    n_slots: int,
    max_item_id: int,
    item_to_slot: np.ndarray | None,
    by_slot: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve input IDs to store slot indices (`by_slot=True` for Stage-2 full lake, `False` for Stage-3 catalog)."""
    ids = np.asarray(item_ids, dtype=np.int64)
    vm = np.asarray(valid_mask, dtype=bool)
    if ids.ndim != 1 or vm.ndim != 1 or ids.shape != vm.shape:
        raise ValueError(f"item_ids and valid_mask must be matching 1D arrays, got {ids.shape} vs {vm.shape}")
    if by_slot:
        if np.any(vm):
            v_ids = ids[vm]
            if int(v_ids.min()) < 0 or int(v_ids.max()) >= int(n_slots):
                raise IndexError(
                    f"slot_idx out of bounds [0, {int(n_slots)}): min={int(v_ids.min())} max={int(v_ids.max())}"
                )
        return np.where(vm, ids, 0), vm

    if np.any(vm):
        v_ids = ids[vm]
        if int(v_ids.min()) < 0 or int(v_ids.max()) >= int(max_item_id):
            raise IndexError(
                f"item_idx out of bounds [0, {int(max_item_id)}): min={int(v_ids.min())} max={int(v_ids.max())}"
            )
    safe_ids = np.where(vm, ids, 0)
    if item_to_slot is not None:
        slots = np.asarray(item_to_slot[safe_ids], dtype=np.int64)
        if np.any(vm & (slots < 0)):
            missing = ids[vm & (slots < 0)][:8].tolist()
            raise IndexError(f"item_idx missing from compact item_to_slot map: {missing}")
        safe_ids = np.where(vm, slots, 0)
    return safe_ids, vm


def load_vocal_teacher_arrays(
    shard_dir: Path,
    *,
    n_slots: int,
    expected_dim: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
    """Open optional slot-aligned `vocal_teacher_{emb,mask,weight}.npy` memmaps with fail-closed shape checks."""
    v_emb_p = shard_dir / "vocal_teacher_emb.npy"
    v_msk_p = shard_dir / "vocal_teacher_mask.npy"
    v_wgt_p = shard_dir / "vocal_teacher_weight.npy"
    v_emb = np.load(v_emb_p, mmap_mode="r") if v_emb_p.is_file() else None
    v_msk = np.load(v_msk_p, mmap_mode="r") if v_msk_p.is_file() else None
    v_wgt = np.load(v_wgt_p, mmap_mode="r") if v_wgt_p.is_file() else None
    if v_emb is not None and (v_emb.ndim != 2 or int(v_emb.shape[0]) < int(n_slots)):
        raise ValueError(f"FAIL-CLOSED: vocal_teacher_emb shape={v_emb.shape} incompatible with n_slots={n_slots}")
    if v_emb is not None and expected_dim is not None and int(v_emb.shape[1]) != int(expected_dim):
        raise ValueError(
            f"FAIL-CLOSED: vocal_teacher_emb dim={int(v_emb.shape[1])} != expected vocal_dim={int(expected_dim)} "
            f"in {shard_dir} (align EncoderV3Config.teacher_vocal_lyric_dim with AuT --teacher-dim!)"
        )
    if v_msk is not None and (v_msk.ndim != 1 or int(v_msk.shape[0]) < int(n_slots)):
        raise ValueError(f"FAIL-CLOSED: vocal_teacher_mask shape={v_msk.shape} incompatible with n_slots={n_slots}")
    if v_wgt is not None and (v_wgt.ndim != 1 or int(v_wgt.shape[0]) < int(n_slots)):
        raise ValueError(f"FAIL-CLOSED: vocal_teacher_weight shape={v_wgt.shape} incompatible with n_slots={n_slots}")
    has_vocal = bool(v_emb is not None and (v_msk is not None or v_wgt is not None))
    return v_emb, v_msk, v_wgt, has_vocal


def fetch_vocal_teacher_tensors(
    safe_slots: np.ndarray,
    vm: np.ndarray,
    *,
    has_vocal_teachers: bool,
    vocal_teacher_emb: np.ndarray | None,
    vocal_teacher_mask: np.ndarray | None,
    vocal_teacher_weight: np.ndarray | None,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fetch vocal teacher tensors with identical absent->None and continuous p_vocal NaN-safe contract."""
    if not has_vocal_teachers or vocal_teacher_emb is None:
        return None, None, None
    ve = np.array(vocal_teacher_emb[safe_slots], dtype=np.float32, copy=True)
    if vocal_teacher_weight is not None:
        vw_raw = np.array(vocal_teacher_weight[safe_slots], dtype=np.float32, copy=True)
        vw_fin = np.isfinite(vw_raw)
        vw: np.ndarray | None = np.clip(np.where(vw_fin, vw_raw, 0.0), 0.0, 1.0).astype(np.float32)
    else:
        vw = None
    if vocal_teacher_mask is not None:
        v_ok = np.array(vocal_teacher_mask[safe_slots], dtype=bool, copy=True) & vm
    else:
        assert vw is not None
        v_ok = (vw > 0.0) & vm
    v_ok = v_ok & np.isfinite(ve).all(axis=-1)
    t_vw: torch.Tensor | None = None
    if vw is not None:
        vw = np.where(v_ok, vw, 0.0).astype(np.float32)
        v_ok = v_ok & (vw > 0.0)
        t_vw = torch.from_numpy(vw).to(device=device)
    ve[~v_ok] = 0.0
    t_ve = torch.from_numpy(ve).to(device=device)
    t_vm = torch.from_numpy(v_ok).to(device=device)
    return t_ve, t_vm, t_vw


def compute_window_store_content_hash(
    shard_dir: Path,
    *,
    storage_mode: str,
    n_slots: int,
    max_windows: int,
    item_to_slot: np.ndarray | None = None,
    window_feats_shape: tuple[int, ...] | None = None,
    window_feats_dtype: Any = None,
    window_aux_shape: tuple[int, ...] | None = None,
    window_aux_dtype: Any = None,
    shard_tracks: int = 0,
    n_shards: int = 0,
) -> str:
    """Deterministic content hash shared by extractor (`window_store_meta.json`) and all window-store readers."""
    h = hashlib.sha256()
    if storage_mode == "memmap_fp16":
        h.update(f"{window_feats_shape}:{window_feats_dtype}:{window_aux_shape}:{window_aux_dtype}".encode("utf-8"))
    elif storage_mode == "sharded_u8":
        h.update(f"sharded_u8:{int(n_slots)}:{int(max_windows)}:{int(shard_tracks)}:{int(n_shards)}".encode("utf-8"))
        wm_p = shard_dir / "window_mask.npy"
        if wm_p.is_file():
            h.update(np.ascontiguousarray(np.load(wm_p, mmap_mode="r"), dtype=bool).tobytes())
    elif storage_mode == "on_the_fly":
        h.update(f"on_the_fly:{int(n_slots)}:{int(max_windows)}".encode("utf-8"))
        idx_p = shard_dir / "window_index.json"
        if idx_p.is_file():
            h.update(idx_p.read_bytes())
        off_p = shard_dir / "member_offsets.npy"
        if off_p.is_file():
            h.update(np.ascontiguousarray(np.load(off_p, mmap_mode="r"), dtype=np.int64).tobytes())
        sz_p = shard_dir / "member_sizes.npy"
        if sz_p.is_file():
            h.update(np.ascontiguousarray(np.load(sz_p, mmap_mode="r"), dtype=np.int64).tobytes())
    else:
        raise ValueError(f"Unknown storage_mode={storage_mode!r}")
    if item_to_slot is not None:
        h.update(np.ascontiguousarray(item_to_slot, dtype=np.int64).tobytes())
    return h.hexdigest()


class ShardedCompactWindowStore:
    """Read-only `RawAudioWindowStore`-compatible reader for `sharded_u8` window stores."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        vocal_dim: int = 2048,
        vocal_teacher_dir: str | Path | None = None,
    ):
        self.shard_dir = Path(shard_dir)
        meta_p = self.shard_dir / "window_store_meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"Missing window_store_meta.json in {self.shard_dir}")
        self.meta = json.loads(meta_p.read_text(encoding="utf-8"))
        mode = str(self.meta.get("storage_mode") or self.meta.get("window_storage_mode") or "")
        if mode != "sharded_u8":
            raise ValueError(f"Expected sharded_u8 store, got {mode!r}")
        self.storage_mode = "sharded_u8"
        self.n_slots = int(self.meta["n_slots"])
        self.n_items = self.n_slots
        self.max_windows = int(self.meta["max_windows"])
        self.shard_tracks = int(self.meta["shard_tracks"])
        self.n_shards = int(self.meta.get("n_shards", 0))
        self.t_frames = WINDOW_FEATS_T
        self.vocal_dim = int(vocal_dim)
        slot_p = self.shard_dir / "item_to_slot.npy"
        raw_slot = np.load(slot_p, mmap_mode="r") if slot_p.is_file() else None
        self.item_to_slot = validate_item_to_slot(raw_slot, n_slots=self.n_slots)
        self.max_item_id = int(self.item_to_slot.shape[0]) if self.item_to_slot is not None else self.n_slots
        self.vocal_teacher_dir = Path(vocal_teacher_dir) if vocal_teacher_dir else self.shard_dir
        (
            self.vocal_teacher_emb,
            self.vocal_teacher_mask,
            self.vocal_teacher_weight,
            self.has_vocal_teachers,
        ) = load_vocal_teacher_arrays(
            self.vocal_teacher_dir, n_slots=self.n_slots, expected_dim=self.vocal_dim
        )
        self.content_hash = compute_window_store_content_hash(
            self.shard_dir,
            storage_mode="sharded_u8",
            n_slots=self.n_slots,
            max_windows=self.max_windows,
            item_to_slot=self.item_to_slot,
            shard_tracks=self.shard_tracks,
            n_shards=self.n_shards,
        )
        expected_hash = str(self.meta.get("content_hash") or "").strip()
        if expected_hash and self.content_hash != expected_hash:
            raise ValueError(
                f"FAIL-CLOSED: sharded_u8 window_store_meta.json content_hash mismatch: "
                f"meta={expected_hash[:12]} != computed={self.content_hash[:12]}"
            )
        self._shard_cache: dict[int, dict[str, np.ndarray]] = {}

    def close(self) -> None:
        self._shard_cache.clear()

    def _open_shard(self, shard_id: int) -> dict[str, np.ndarray]:
        if shard_id not in self._shard_cache:
            sdir = self.shard_dir / "shards" / f"shard_{shard_id:05d}"
            self._shard_cache[shard_id] = {
                "wf_u8": np.load(sdir / "window_feats_u8.npy", mmap_mode="r"),
                "wf_lo": np.load(sdir / "window_feats_lo.npy", mmap_mode="r"),
                "wf_sc": np.load(sdir / "window_feats_scale.npy", mmap_mode="r"),
                "wa": np.load(sdir / "window_aux.npy", mmap_mode="r"),
                "wm": np.load(sdir / "window_mask.npy", mmap_mode="r"),
            }
        return self._shard_cache[shard_id]

    def fetch_windows(
        self,
        item_ids: np.ndarray,
        valid_mask: np.ndarray,
        *,
        device: torch.device,
        keep_windows_on_host: bool = False,
        window_dtype: torch.dtype | None = None,
        by_slot: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        safe_slots, vm = resolve_slots_for_fetch(
            item_ids,
            valid_mask,
            n_slots=self.n_slots,
            max_item_id=self.max_item_id,
            item_to_slot=self.item_to_slot,
            by_slot=by_slot,
        )

        out_dt = np.float16 if window_dtype in (None, torch.float16, torch.bfloat16) else np.float32
        B = len(safe_slots)
        wf = np.zeros((B, self.max_windows, WINDOW_FEATS_H, self.t_frames), dtype=out_dt)
        wa = np.zeros((B, self.max_windows, self.t_frames, WINDOW_AUX_C), dtype=out_dt)
        wm = np.zeros((B, self.max_windows), dtype=bool)
        for i in range(B):
            if not vm[i]:
                continue
            sl = int(safe_slots[i])
            sid = sl // self.shard_tracks
            off = sl % self.shard_tracks
            sh = self._open_shard(sid)
            wf[i] = dequantize_windows_u8(sh["wf_u8"][off], sh["wf_lo"][off], sh["wf_sc"][off], out_dtype=out_dt)
            wa[i] = np.asarray(sh["wa"][off], dtype=out_dt)
            wm[i] = np.asarray(sh["wm"][off], dtype=bool)

        win_dev = torch.device("cpu") if keep_windows_on_host else device
        t_wf = torch.from_numpy(wf)
        t_wa = torch.from_numpy(wa)
        if window_dtype is not None:
            t_wf = t_wf.to(dtype=window_dtype)
            t_wa = t_wa.to(dtype=window_dtype)
        t_ve, t_vm, t_vw = fetch_vocal_teacher_tensors(
            safe_slots,
            vm,
            has_vocal_teachers=self.has_vocal_teachers,
            vocal_teacher_emb=self.vocal_teacher_emb,
            vocal_teacher_mask=self.vocal_teacher_mask,
            vocal_teacher_weight=self.vocal_teacher_weight,
            device=win_dev,
        )
        return {
            "window_feats": t_wf.to(device=win_dev),
            "window_aux": t_wa.to(device=win_dev),
            "window_mask": torch.from_numpy(wm).to(device=win_dev),
            "vocal_teacher_emb": t_ve,
            "vocal_teacher_mask": t_vm,
            "vocal_teacher_weight": t_vw,
        }


class OnTheFlyTarWindowStore:
    """Read-only `RawAudioWindowStore`-compatible store extracting windows via O(1) indexed tar seek/read."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        vocal_dim: int = 2048,
        vocal_teacher_dir: str | Path | None = None,
        local_tar_root: str | Path | None = None,
        max_decode_s: float | None = None,
        max_open_tars: int = 64,
        num_workers: int | None = None,
    ):
        self.shard_dir = Path(shard_dir)
        meta_p = self.shard_dir / "window_store_meta.json"
        idx_p = self.shard_dir / "window_index.json"
        if not meta_p.is_file() or not idx_p.is_file():
            raise FileNotFoundError(f"Missing on_the_fly window index in {self.shard_dir}")
        self.meta = json.loads(meta_p.read_text(encoding="utf-8"))
        mode = str(self.meta.get("storage_mode") or self.meta.get("window_storage_mode") or "")
        if mode != "on_the_fly":
            raise ValueError(f"Expected on_the_fly store, got {mode!r}")
        self.storage_mode = "on_the_fly"
        self.index = json.loads(idx_p.read_text(encoding="utf-8"))
        self.entries: list[dict[str, Any]] = list(self.index["entries"])
        self.n_slots = len(self.entries)
        if int(self.meta.get("n_slots", self.n_slots)) != self.n_slots:
            raise ValueError(
                f"FAIL-CLOSED: window_store_meta.json n_slots={self.meta.get('n_slots')} != window_index entries={self.n_slots}"
            )
        self.n_items = self.n_slots
        self.max_windows = int(self.meta["max_windows"])
        self.t_frames = WINDOW_FEATS_T
        self.vocal_dim = int(vocal_dim)
        if local_tar_root is not None and str(local_tar_root).strip():
            self.local_tar_root: Path | None = Path(local_tar_root)
        elif str(self.meta.get("local_tar_root") or "").strip():
            self.local_tar_root = Path(str(self.meta["local_tar_root"]))
        else:
            self.local_tar_root = None
        self.max_decode_s = max_decode_s

        off_p = self.shard_dir / "member_offsets.npy"
        sz_p = self.shard_dir / "member_sizes.npy"
        if off_p.is_file() and sz_p.is_file():
            self.member_offsets = np.load(off_p, mmap_mode="r")
            self.member_sizes = np.load(sz_p, mmap_mode="r")
        else:
            self.member_offsets = np.asarray([int(e.get("member_offset", -1)) for e in self.entries], dtype=np.int64)
            self.member_sizes = np.asarray([int(e.get("member_size", -1)) for e in self.entries], dtype=np.int64)
        if self.member_offsets.shape != (self.n_slots,) or self.member_sizes.shape != (self.n_slots,):
            raise ValueError(
                f"FAIL-CLOSED: member_offsets/sizes shape mismatch: {self.member_offsets.shape} / {self.member_sizes.shape} vs n_slots={self.n_slots}"
            )

        slot_p = self.shard_dir / "item_to_slot.npy"
        raw_slot = np.load(slot_p, mmap_mode="r") if slot_p.is_file() else None
        self.item_to_slot = validate_item_to_slot(raw_slot, n_slots=self.n_slots)
        self.max_item_id = int(self.item_to_slot.shape[0]) if self.item_to_slot is not None else self.n_slots
        self.vocal_teacher_dir = Path(vocal_teacher_dir) if vocal_teacher_dir else self.shard_dir
        (
            self.vocal_teacher_emb,
            self.vocal_teacher_mask,
            self.vocal_teacher_weight,
            self.has_vocal_teachers,
        ) = load_vocal_teacher_arrays(
            self.vocal_teacher_dir, n_slots=self.n_slots, expected_dim=self.vocal_dim
        )
        self.content_hash = compute_window_store_content_hash(
            self.shard_dir,
            storage_mode="on_the_fly",
            n_slots=self.n_slots,
            max_windows=self.max_windows,
            item_to_slot=self.item_to_slot,
        )
        expected_hash = str(self.meta.get("content_hash") or "").strip()
        if expected_hash and self.content_hash != expected_hash:
            raise ValueError(
                f"FAIL-CLOSED: on_the_fly window_store_meta.json content_hash mismatch: "
                f"meta={expected_hash[:12]} != computed={self.content_hash[:12]}"
            )
        self._handle_lock = threading.Lock()
        self._max_open_tars = max(1, int(max_open_tars))
        self._tar_handles: OrderedDict[Path, Any] = OrderedDict()
        self.frontend = StereoMultiResFrontend().eval()
        self._num_workers = (
            max(1, int(num_workers))
            if num_workers is not None
            else max(1, min(8, physical_cpu_count()))
        )
        self._executor: ThreadPoolExecutor | None = None

    def close(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=True, cancel_futures=False)
            except Exception:
                pass
            self._executor = None
        with self._handle_lock:
            for fh in self._tar_handles.values():
                try:
                    fh.close()
                except Exception:
                    pass
            self._tar_handles.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _resolve_tar(self, tar_ref: str) -> Path:
        p = Path(tar_ref)
        if p.is_file():
            return p
        if self.local_tar_root is not None:
            cand = self.local_tar_root / tar_ref
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"FAIL-CLOSED: tar {tar_ref!r} not found (local_tar_root={self.local_tar_root})")

    def _read_member_bytes(self, tar_path: Path, offset: int, size: int) -> bytes:
        with self._handle_lock:
            fh = self._tar_handles.get(tar_path)
            if fh is not None:
                self._tar_handles.move_to_end(tar_path)
            else:
                if len(self._tar_handles) >= self._max_open_tars:
                    _old_p, old_fh = self._tar_handles.popitem(last=False)
                    try:
                        old_fh.close()
                    except Exception:
                        pass
                fh = tar_path.open("rb")
                self._tar_handles[tar_path] = fh
            fh.seek(offset)
            raw = fh.read(size)
        if len(raw) != size:
            raise RuntimeError(
                f"FAIL-CLOSED: truncated O(1) tar read from {tar_path} at offset={offset}: "
                f"got {len(raw)} bytes != expected {size}"
            )
        return raw

    def _fetch_one_slot(
        self,
        sl: int,
        *,
        target_dtype: torch.dtype,
    ) -> tuple[int, torch.Tensor, torch.Tensor, np.ndarray]:
        offset = int(self.member_offsets[sl])
        size = int(self.member_sizes[sl])
        if offset < 0 or size <= 0:
            raise RuntimeError(
                f"FAIL-CLOSED: slot {sl} missing valid O(1) tar byte offset/size "
                f"(member_offset={offset}, member_size={size})"
            )
        ent = self.entries[sl]
        tp = self._resolve_tar(str(ent["tar_path"]))
        raw = self._read_member_bytes(tp, offset, size)
        wav = decode_stereo_24k(raw, max_s=self.max_decode_s)
        w_arr, m_arr = slice_multi_windows(wav, max_windows=self.max_windows)
        valid_idx = np.flatnonzero(m_arr)
        f_slot = torch.zeros((self.max_windows, WINDOW_FEATS_H, self.t_frames), dtype=target_dtype)
        a_slot = torch.zeros((self.max_windows, self.t_frames, WINDOW_AUX_C), dtype=target_dtype)
        if valid_idx.size > 0:
            # Skip STFT on zero-padded windows (~2.6x less STFT on 77% W=2 lake!) and use GIL-releasing
            # PocketFFT numpy frontend (fft_workers=1) for linear multi-thread scaling without OpenMP contention.
            f_np, a_np = extract_stft_features_numpy(
                w_arr[valid_idx],
                contiguous_energy_bands=bool(self.frontend.contiguous_energy_bands),
                fft_workers=1,
            )
            f_v = torch.from_numpy(f_np)
            a_v = torch.from_numpy(a_np)
            if f_v.dtype != target_dtype:
                f_v = f_v.to(dtype=target_dtype)
                a_v = a_v.to(dtype=target_dtype)
            idx_t = torch.from_numpy(valid_idx)
            f_slot[idx_t] = f_v
            a_slot[idx_t] = a_v
        return sl, f_slot, a_slot, m_arr

    def fetch_windows(
        self,
        item_ids: np.ndarray,
        valid_mask: np.ndarray,
        *,
        device: torch.device,
        keep_windows_on_host: bool = False,
        window_dtype: torch.dtype | None = None,
        by_slot: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        safe_slots, vm = resolve_slots_for_fetch(
            item_ids,
            valid_mask,
            n_slots=self.n_slots,
            max_item_id=self.max_item_id,
            item_to_slot=self.item_to_slot,
            by_slot=by_slot,
        )

        B = len(safe_slots)
        # Allocate output directly in target torch dtype (bf16/fp16/fp32), eliminating the 8.6-11.5 GB
        # transient fp32 numpy allocation when window_dtype == torch.bfloat16!
        target_dt = window_dtype if window_dtype is not None else torch.float32
        t_wf = torch.zeros((B, self.max_windows, WINDOW_FEATS_H, self.t_frames), dtype=target_dt)
        t_wa = torch.zeros((B, self.max_windows, self.t_frames, WINDOW_AUX_C), dtype=target_dt)
        wm = np.zeros((B, self.max_windows), dtype=bool)

        slot_to_positions: dict[int, list[int]] = {}
        for i in range(B):
            if not vm[i]:
                continue
            slot_to_positions.setdefault(int(safe_slots[i]), []).append(i)

        unique_slots = list(slot_to_positions.keys())
        if len(unique_slots) >= 4 and self._num_workers > 1:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._num_workers,
                    thread_name_prefix="otf-tar-fetch",
                )
            results = list(
                self._executor.map(
                    lambda sl: self._fetch_one_slot(sl, target_dtype=target_dt),
                    unique_slots,
                )
            )
        else:
            results = [self._fetch_one_slot(sl, target_dtype=target_dt) for sl in unique_slots]

        for sl, f_slot, a_slot, m_arr in results:
            for bi in slot_to_positions[sl]:
                t_wf[bi] = f_slot
                t_wa[bi] = a_slot
                wm[bi] = m_arr

        win_dev = torch.device("cpu") if keep_windows_on_host else device
        t_ve, t_vm, t_vw = fetch_vocal_teacher_tensors(
            safe_slots,
            vm,
            has_vocal_teachers=self.has_vocal_teachers,
            vocal_teacher_emb=self.vocal_teacher_emb,
            vocal_teacher_mask=self.vocal_teacher_mask,
            vocal_teacher_weight=self.vocal_teacher_weight,
            device=win_dev,
        )
        return {
            "window_feats": t_wf.to(device=win_dev),
            "window_aux": t_wa.to(device=win_dev),
            "window_mask": torch.from_numpy(wm).to(device=win_dev),
            "vocal_teacher_emb": t_ve,
            "vocal_teacher_mask": t_vm,
            "vocal_teacher_weight": t_vw,
        }


def safe_cast_fp16(arr: np.ndarray, *, label: str) -> np.ndarray:
    """Cast to float16 and assert finiteness AFTER the fp16 cast (fail-closed on Inf/NaN overflow)."""
    src = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(src).all():
        raise RuntimeError(f"Non-finite fp32 values in {label} before fp16 cast")
    with np.errstate(over="ignore"):
        out = src.astype(np.float16)
    if not np.isfinite(out).all():
        bad = int((~np.isfinite(out)).sum())
        raise RuntimeError(f"fp16 overflow produced {bad} non-finite values in {label}")
    return out


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def decode_stereo_24k(raw_bytes: bytes, *, max_s: float | None = None) -> np.ndarray:
    """Decode audio bytes to `(2, T)` float32 stereo at 24 kHz (full-length by default; no silent 30s cap)."""
    max_samples = int(round(max_s * SAMPLE_RATE)) if (max_s is not None and max_s > 0.0) else None
    try:
        import soundfile as sf

        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        if wav.shape[1] == 1:
            wav = np.repeat(wav, 2, axis=1)
        elif wav.shape[1] > 2:
            wav = wav[:, :2]
        if sr != SAMPLE_RATE:
            raise ValueError(f"resample needed: {sr} != {SAMPLE_RATE}")
        if max_samples is not None:
            wav = wav[:max_samples]
        wav = wav.T  # (2, T)
        if not np.isfinite(wav).all():
            raise ValueError("non-finite samples in decoded audio")
        return np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            str(SAMPLE_RATE),
        ]
        if max_s is not None and max_s > 0.0:
            cmd.extend(["-t", f"{max_s:.2f}"])
        cmd.append("pipe:1")
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="replace").strip()[:200] if proc.stderr else "empty stdout"
            raise RuntimeError(f"Audio decode failed (ffmpeg rc={proc.returncode}): {err}")
        arr = np.frombuffer(proc.stdout, dtype=np.float32)
        n = (arr.size // 2) * 2
        if n == 0:
            raise RuntimeError("Audio decode produced 0 stereo samples")
        wav = arr[:n].reshape(-1, 2)
        if max_samples is not None:
            wav = wav[:max_samples]
        wav = wav.T
        if not np.isfinite(wav).all():
            raise RuntimeError("non-finite samples in decoded audio")
        return np.ascontiguousarray(wav, dtype=np.float32)


def slice_multi_windows(wav: np.ndarray, *, max_windows: int = DEFAULT_MAX_WINDOWS) -> tuple[np.ndarray, np.ndarray]:
    """Slice `(2, T)` 24 kHz waveform into `(W, 2, CHUNK_SAMPLES)` + `(W,)` bool mask spanning full track."""
    W = max(1, int(max_windows))
    T = int(wav.shape[1])
    out = np.zeros((W, 2, CHUNK_SAMPLES), dtype=np.float32)
    mask = np.zeros((W,), dtype=bool)
    if T <= 0:
        return out, mask
    if T <= CHUNK_SAMPLES:
        out[0, :, :T] = wav[:, :T]
        mask[0] = True
        return out, mask
    if W == 1:
        out[0, :, :CHUNK_SAMPLES] = wav[:, :CHUNK_SAMPLES]
        mask[0] = True
        return out, mask

    # Preserve exact 2-window layout for short/preview tracks (<= 2 chunks) and evenly cover full tracks.
    max_start = T - CHUNK_SAMPLES
    n_fit = max(2, min(W, int(np.ceil(T / float(CHUNK_SAMPLES)))))
    if T < int(18.0 * SAMPLE_RATE):
        n_fit = 1
    if n_fit == 1:
        out[0, :, :CHUNK_SAMPLES] = wav[:, :CHUNK_SAMPLES]
        mask[0] = True
        return out, mask
    starts = np.linspace(0, max_start, num=n_fit, dtype=np.int64)
    for j, s0 in enumerate(starts.tolist()):
        out[j, :, :CHUNK_SAMPLES] = wav[:, s0 : s0 + CHUNK_SAMPLES]
        mask[j] = True
    return out, mask


def slice_two_windows(wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible 2-window helper (prefer `slice_multi_windows` for full-length tracks)."""
    return slice_multi_windows(wav, max_windows=2)


def load_train_only_622b_heads_for_svd(
    emb_622b_dir: Path,
    mega_shard_dir: Path,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Load read-only `#622b` catalog heads + strictly train-only (`user_split==0`, non-val) SVD fit mask.

    Verifies `mega_shard_dir/manifest.json` reports `zero_overlap_verified=True` and `final_test_touched!=True`,
    and excludes ALL tracks appearing in `user_split==1` validation users so `fit_seed_projections_svd` has
    zero leakage against val, bench_p6, ug1k, and sealed final_test.
    """
    emb_dir = Path(emb_622b_dir)
    sh_dir = Path(mega_shard_dir)
    mega_manifest_p = sh_dir / "manifest.json"
    if not mega_manifest_p.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED: mega shard manifest not found: {mega_manifest_p}")
    mega_manifest = json.loads(mega_manifest_p.read_text(encoding="utf-8"))
    checks = mega_manifest.get("checks") or {}
    if mega_manifest.get("zero_overlap_verified") is not True or checks.get("final_test_touched") is True:
        raise RuntimeError(
            f"FAIL-CLOSED: mega shard manifest failed zero-leakage check "
            f"(zero_overlap_verified={mega_manifest.get('zero_overlap_verified')!r}, "
            f"final_test_touched={checks.get('final_test_touched')!r})"
        )

    ga = np.load(emb_dir / "global_acoustic.npy", mmap_mode="r")
    c2l = np.load(emb_dir / "clap2_l_emb.npy", mmap_mode="r")
    acm = np.load(emb_dir / "acoustic_mrl_emb.npy", mmap_mode="r")
    n_cat = int(ga.shape[0])
    if ga.ndim != 2 or int(ga.shape[1]) < 1536 or int(c2l.shape[0]) != n_cat or int(acm.shape[0]) != n_cat:
        raise ValueError(
            f"FAIL-CLOSED: unexpected #622b head shapes ga={ga.shape}, clap2_l={c2l.shape}, acoustic_mrl={acm.shape}"
        )

    us = np.load(sh_dir / "user_split.npy", mmap_mode="r")
    up = np.load(sh_dir / "user_ptr.npy", mmap_mode="r")
    it = np.load(sh_dir / "item_idx.npy", mmap_mode="r")

    tr_mask = np.zeros(n_cat, dtype=bool)
    va_mask = np.zeros(n_cat, dtype=bool)
    for split_val, target_mask in ((0, tr_mask), (1, va_mask)):
        is_sp = np.asarray(us) == split_val
        padded = np.empty(int(is_sp.shape[0]) + 2, dtype=np.bool_)
        padded[0] = False
        padded[1:-1] = is_sp
        padded[-1] = False
        diff = padded[1:].astype(np.int8) - padded[:-1].astype(np.int8)
        for u0, u1 in zip(np.nonzero(diff == 1)[0].tolist(), np.nonzero(diff == -1)[0].tolist(), strict=True):
            ev0 = int(up[u0])
            ev1 = int(up[u1])
            for pos in range(ev0, ev1, 4_000_000):
                sl = it[pos : min(pos + 4_000_000, ev1)]
                if sl.size > 0:
                    valid_sl = sl[(sl >= 0) & (sl < n_cat)]
                    if valid_sl.size > 0:
                        target_mask[valid_sl] = True

    fit_mask = tr_mask & (~va_mask)
    fit_idx = np.flatnonzero(fit_mask)
    if fit_idx.size < 2048:
        raise RuntimeError(f"FAIL-CLOSED: insufficient train-only SVD fit rows ({fit_idx.size} < 2048)")

    # Slice strictly to train-only rows BEFORE converting fp16 -> fp32 (bounded ~250 MB RAM, zero val/test reads!)
    ga_tr = np.asarray(ga[fit_idx], dtype=np.float32)
    heads_tr: dict[str, np.ndarray] = {
        "mulan_emb": np.ascontiguousarray(ga_tr[:, 0:512]),
        "clap2_emb": np.ascontiguousarray(ga_tr[:, 512:1024]),
        "mert_emb": np.ascontiguousarray(ga_tr[:, 1024:1536]),
        "clap2_l_emb": np.asarray(c2l[fit_idx], dtype=np.float32),
        "acoustic_mrl_emb": np.asarray(acm[fit_idx], dtype=np.float32),
    }
    meta = {
        "n_catalog": n_cat,
        "n_train_items_raw": int(tr_mask.sum()),
        "n_val_items_excluded": int(va_mask.sum()),
        "n_fit_train_only": int(fit_idx.size),
        "val_overlap_in_fit": int((fit_mask & va_mask).sum()),
        "mega_manifest_zero_overlap_verified": True,
    }
    return heads_tr, np.ones((fit_idx.size,), dtype=bool), meta


def build_v3_init_ckpt(
    ckpt_622b: Path,
    out_path: Path,
    *,
    preset: str = "base",
    pool_cf_temperature: float = 3.0,
    seed: int = 42,
    svd_seed_fit_npz: Path | None = None,
    svd_seed_fit_heads: dict[str, np.ndarray] | None = None,
    svd_seed_fit_mask: np.ndarray | None = None,
    svd_whiten_eps: float | None = None,
) -> tuple[EncoderV3ChunkAggNet, dict[str, Any]]:
    torch.manual_seed(int(seed))
    if preset == "base":
        enc_cfg = EncoderV3Config.from_622b_warmstart(
            pool_cf_temperature=float(pool_cf_temperature),
            grad_checkpoint=False,
        )
    else:
        enc_cfg = EncoderV3Config.tiny(pool_cf_temperature=float(pool_cf_temperature))
    encoder = EncoderV3ChunkAggNet(enc_cfg).eval()
    ws_info: dict[str, Any] | None = None
    if preset == "base":
        ws_info = encoder.load_from_encoder_v2_622b(str(ckpt_622b))
        if int(ws_info["loaded_tensors"]) < 450:
            raise RuntimeError(f"Expected ~460 loaded tensors from #622b, got {ws_info}")
    svd_info: dict[str, Any] | None = None
    if svd_seed_fit_heads is not None:
        svd_info = encoder.fit_aspect_seed_projections_svd(
            svd_seed_fit_heads,
            fit_mask=svd_seed_fit_mask,
            whiten_eps=svd_whiten_eps,
        )
    elif svd_seed_fit_npz is not None:
        with np.load(svd_seed_fit_npz, allow_pickle=False) as z:
            heads_map = {k: z[k] for k in ("mulan_emb", "clap2_l_emb", "clap2_emb", "mert_emb", "acoustic_mrl_emb") if k in z.files}
            fit_mask = z["allow_mask"] if "allow_mask" in z.files else None
            svd_info = encoder.fit_aspect_seed_projections_svd(
                heads_map,
                fit_mask=fit_mask,
                whiten_eps=svd_whiten_eps,
            )
    payload = {
        "encoder_state": encoder.state_dict(),
        "encoder_cfg": enc_cfg.to_dict(),
        "warmstart_info": ws_info,
        "svd_seed_info": svd_info,
        "source_622b": str(ckpt_622b),
        "seed": int(seed),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return encoder, ws_info or {}


def load_v3_init_ckpt(
    ckpt_path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[EncoderV3ChunkAggNet, str, dict[str, Any]]:
    """Strictly load a prebuilt `v3_init_from_622b.pt` (or `stage2_encoder_best.pt`) checkpoint.

    Fails closed if the file is missing, SHA-256 mismatches `expected_sha256`, or
    `encoder_cfg` / `encoder_state` is missing or incompatible.
    """
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED: --init-encoder-ckpt not found: {p}")
    actual_sha = sha256_file(p).strip().lower()
    if expected_sha256 is not None and str(expected_sha256).strip():
        exp = str(expected_sha256).strip().lower()
        if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
            raise ValueError(f"FAIL-CLOSED: invalid expected_v3_init_sha256={expected_sha256!r}")
        if actual_sha != exp:
            raise ValueError(
                f"FAIL-CLOSED: --init-encoder-ckpt sha256 mismatch ({actual_sha} != {exp}) for {p}"
            )
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "encoder_cfg" not in payload or "encoder_state" not in payload:
        raise ValueError(
            f"FAIL-CLOSED: --init-encoder-ckpt {p} must contain 'encoder_cfg' and 'encoder_state'"
        )
    enc_cfg = EncoderV3Config.from_dict(dict(payload["encoder_cfg"]))
    enc_cfg.grad_checkpoint = False
    encoder = EncoderV3ChunkAggNet(enc_cfg).eval()
    encoder.load_state_dict(payload["encoder_state"], strict=True)
    return encoder, actual_sha, payload


def open_aspect_store_memmaps(
    asp_dir: Path,
    *,
    n_rows: int,
    n_aspects: int,
    d_aspect: int,
    n_arc: int,
    dynamics_dim: int,
    append: bool,
) -> tuple[np.memmap, np.memmap, np.memmap]:
    """#1020 4.4.1: open (or create) the compact v3_aspects memmaps.

    `append=True` opens existing files `r+` WITHOUT zeroing (streaming resume); otherwise files are
    created `w+` and zeroed. Shape mismatches against existing files fail closed via open_memmap.
    """
    mode = "r+" if append else "w+"
    asp_mm = np.lib.format.open_memmap(asp_dir / "aspects.npy", mode=mode, dtype=np.float16, shape=(n_rows, n_aspects, d_aspect))
    arc_mm = np.lib.format.open_memmap(asp_dir / "arc_tokens.npy", mode=mode, dtype=np.float16, shape=(n_rows, n_arc, d_aspect))
    dyn_mm = np.lib.format.open_memmap(asp_dir / "dynamics_16.npy", mode=mode, dtype=np.float16, shape=(n_rows, dynamics_dim))
    if not append:
        asp_mm[:] = 0
        arc_mm[:] = 0
        dyn_mm[:] = 0
    return asp_mm, arc_mm, dyn_mm


def load_resume_seen_slots(resume_state_path: Path | None, n_slots: int) -> np.ndarray | None:
    """#1020 4.4.1: load `seen_slots` from a resume-state .npz; None when no state file exists.
    Fail-closed on geometry mismatch (a state file from a different store must never be applied).
    """
    if resume_state_path is None or not Path(resume_state_path).is_file():
        return None
    st = np.load(Path(resume_state_path))
    seen = np.asarray(st["seen_slots"], dtype=bool)
    if seen.shape[0] != int(n_slots) or int(st["n_slots"]) != int(n_slots):
        raise RuntimeError(
            f"FAIL-CLOSED: resume state geometry mismatch: seen_slots={seen.shape[0]} "
            f"n_slots={int(st['n_slots'])} vs store n_slots={int(n_slots)}"
        )
    return seen


def save_resume_state(
    resume_state_path: Path,
    seen_slots: np.ndarray,
    *,
    n_slots: int,
    slot_offset: int,
) -> None:
    """#1020 4.4.1: atomically persist streaming resume state (seen_slots + store geometry)."""
    p = Path(resume_state_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / (p.name + ".tmp.npz")
    np.savez(
        tmp,
        seen_slots=np.asarray(seen_slots, dtype=bool),
        n_slots=np.int64(n_slots),
        slot_offset=np.int64(slot_offset),
    )
    tmp.replace(p)


def run_extraction(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    out_root = Path(args.out_dir)
    win_dir = out_root / "v3_windows"
    asp_dir = out_root / "v3_aspects"
    win_dir.mkdir(parents=True, exist_ok=True)
    asp_dir.mkdir(parents=True, exist_ok=True)

    init_encoder_ckpt_raw = str(getattr(args, "init_encoder_ckpt", "") or "").strip()
    expected_v3_sha_raw = str(getattr(args, "expected_v3_init_sha256", "") or "").strip() or None
    svd_seed_info: dict[str, Any] | None = None
    if init_encoder_ckpt_raw:
        v3_init_path = Path(init_encoder_ckpt_raw).resolve()
        encoder, v3_init_sha256, ckpt_payload = load_v3_init_ckpt(
            v3_init_path,
            expected_sha256=expected_v3_sha_raw,
        )
        ws_info = dict(ckpt_payload.get("warmstart_info") or {})
        svd_seed_info = ckpt_payload.get("svd_seed_info") if isinstance(ckpt_payload.get("svd_seed_info"), dict) else None
        print(
            f"[extract_731] loaded --init-encoder-ckpt {v3_init_path} sha256={v3_init_sha256} "
            f"has_svd_seed={bool(svd_seed_info and svd_seed_info.get('fitted_aspects'))}",
            flush=True,
        )
    else:
        v3_init_path = out_root / "v3_init_from_622b.pt"
        encoder, ws_info = build_v3_init_ckpt(
            Path(args.ckpt_622b),
            v3_init_path,
            preset=args.preset,
            pool_cf_temperature=args.pool_cf_temperature,
            seed=args.seed,
        )
        v3_init_sha256 = sha256_file(v3_init_path).strip().lower()
        if expected_v3_sha_raw is not None and v3_init_sha256 != expected_v3_sha_raw.lower():
            raise ValueError(
                f"FAIL-CLOSED: built v3_init sha256 mismatch ({v3_init_sha256} != {expected_v3_sha_raw.lower()})"
            )
        print(f"[extract_731] saved {v3_init_path} sha256={v3_init_sha256} ws_info={ws_info}", flush=True)

    # Step-0 unit-norm fidelity gate: verify v_taste_direct preserves #622b cf_emb[:256] (cos >= 0.995)
    step0_td_cos = 1.0
    if args.preset == "base" and not args.synthetic_smoke:
        with torch.no_grad():
            g_probe = torch.Generator().manual_seed(int(args.seed) + 731)
            p_wf = torch.randn((4, 2, 240, 1440), generator=g_probe, dtype=torch.float32) * 0.1
            p_wa = torch.randn((4, 2, 1440, 4), generator=g_probe, dtype=torch.float32) * 0.1
            p_wm = torch.ones((4, 2), dtype=torch.bool)
            p_out = encoder.forward_windows(p_wf, p_wa, p_wm, include_cf=True)
            v_td = torch.nn.functional.normalize(p_out["aspects"][:, 7, :].float(), dim=-1)
            cf_ref = torch.nn.functional.normalize(p_out["cf_emb"].float()[:, : encoder.cfg.d_aspect], dim=-1)
            step0_td_cos = float((v_td * cf_ref).sum(dim=-1).mean().item())
        print(f"[extract_731] step0_taste_direct_cos(#622b, v3_init)={step0_td_cos:.6f}", flush=True)
        if not np.isfinite(step0_td_cos) or step0_td_cos < 0.995:
            raise RuntimeError(
                f"FAIL-CLOSED: step-0 v_taste_direct cosine {step0_td_cos:.6f} < 0.995 (EncoderV3 unit-norm regression!)"
            )

    dev = resolve_torch_device(args.device)
    is_xla = is_xla_device(dev)
    is_tpu = is_tpu_device(dev)
    amp_dev = amp_device_type(dev)
    use_bf16 = dev.type != "cpu"
    print(f"[extract_731] device={dev} is_xla={is_xla} use_bf16={use_bf16}", flush=True)

    encoder = encoder.to(dev).eval()
    frontend = StereoMultiResFrontend().eval()  # CPU fp32 (fast STFT/mel/CQT, avoids XLA complex STFT issues)

    if args.synthetic_smoke:
        n_catalog = 64
        unique_ids = np.arange(0, 32, dtype=np.int64)
        n_mega = int(unique_ids.size)
        item_to_slot = np.full((n_catalog,), -1, dtype=np.int32)
        item_to_slot[unique_ids] = np.arange(n_mega, dtype=np.int32)
        np.save(win_dir / "item_to_slot.npy", item_to_slot)

        wf_mm = np.lib.format.open_memmap(win_dir / "window_feats.npy", mode="w+", dtype=np.float16, shape=(n_mega, 2, 240, 1440))
        wa_mm = np.lib.format.open_memmap(win_dir / "window_aux.npy", mode="w+", dtype=np.float16, shape=(n_mega, 2, 1440, 4))
        wm_mm = np.lib.format.open_memmap(win_dir / "window_mask.npy", mode="w+", dtype=bool, shape=(n_mega, 2))
        asp_mm = np.lib.format.open_memmap(asp_dir / "aspects.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 8, encoder.cfg.d_aspect))
        arc_mm = np.lib.format.open_memmap(asp_dir / "arc_tokens.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 4, encoder.cfg.d_aspect))
        dyn_mm = np.lib.format.open_memmap(asp_dir / "dynamics_16.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 16))
        asp_mm[:] = 0
        arc_mm[:] = 0
        dyn_mm[:] = 0

        rng = np.random.default_rng(args.seed)
        bsz = max(1, int(args.batch_size))
        for s0 in range(0, n_mega, bsz):
            s1 = min(s0 + bsz, n_mega)
            n = s1 - s0
            wavs = torch.from_numpy((rng.standard_normal((n * 2, 2, CHUNK_SAMPLES)) * 0.1).astype(np.float32))
            with torch.no_grad():
                f_out, a_out = frontend(wavs)
            f_np = f_out.reshape(n, 2, 240, 1440).numpy()
            a_np = a_out.reshape(n, 2, 1440, 4).numpy()
            m_np = np.ones((n, 2), dtype=bool)
            wf_mm[s0:s1] = f_np.astype(np.float16)
            wa_mm[s0:s1] = a_np.astype(np.float16)
            wm_mm[s0:s1] = m_np

            wf_t = torch.from_numpy(f_np).to(dev)
            wa_t = torch.from_numpy(a_np).to(dev)
            wm_t = torch.from_numpy(m_np).to(dev)
            with torch.no_grad():
                out = encoder.forward_windows(wf_t, wa_t, wm_t, include_cf=True)
            ids = unique_ids[s0:s1]
            asp_mm[ids] = out["aspects"].float().cpu().numpy().astype(np.float16)
            arc_mm[ids] = out["arc_tokens"].float().cpu().numpy().astype(np.float16)
            dyn_mm[ids] = out["dynamics_16"].float().cpu().numpy().astype(np.float16)
        for mm in (wf_mm, wa_mm, wm_mm, asp_mm, arc_mm, dyn_mm):
            mm.flush()
        assert np.isfinite(asp_mm[unique_ids]).all()
        assert np.isfinite(wf_mm[:]).all()
        aspect_store_meta = {
            "schema_version": "eigenrhythm_v3_aspect_store_v1",
            "index_mode": "synthetic_smoke",
            "v3_init_ckpt": str(v3_init_path),
            "v3_init_sha256": v3_init_sha256,
            "n_aspects_rows": int(n_catalog),
            "n_catalog": int(n_catalog),
            "n_slots": int(n_mega),
            "n_aspects": int(encoder.cfg.n_aspects),
            "d_aspect": int(encoder.cfg.d_aspect),
            "n_arc_tokens": int(encoder.cfg.n_arc_tokens),
            "dynamics_dim": int(encoder.cfg.dynamics_dim),
            "aspect_seed_layout": str(encoder.cfg.aspect_seed_layout),
            "teacher_vocal_lyric_dim": int(encoder.cfg.teacher_vocal_lyric_dim),
            "has_svd_seed": bool(isinstance(svd_seed_info, dict) and bool(svd_seed_info.get("fitted_aspects"))),
        }
        (asp_dir / "store_meta.json").write_text(json.dumps(aspect_store_meta, indent=2), encoding="utf-8")
        return {
            "status": "synthetic_smoke_ok",
            "n_mega": n_mega,
            "v3_init_ckpt": str(v3_init_path),
            "v3_init_sha256": v3_init_sha256,
            "win_dir": str(win_dir),
            "asp_dir": str(asp_dir),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    # Real mode: load 141k track_ids + mega unique item_idx
    # Real mode: index full --lake-manifest (700k decoupled from 141k mega subset) OR legacy catalog+mega
    max_windows = max(1, int(getattr(args, "max_windows", DEFAULT_MAX_WINDOWS)))
    max_decode_s_raw = float(getattr(args, "max_decode_s", 0.0))
    max_decode_s: float | None = max_decode_s_raw if max_decode_s_raw > 0.0 else None
    stream_batch = max(1, int(getattr(args, "stream_batch_size", 32)))
    window_storage_mode = str(getattr(args, "window_storage_mode", DEFAULT_WINDOW_STORAGE_MODE))
    max_window_store_gb = float(getattr(args, "max_window_store_gb", DEFAULT_MAX_WINDOW_STORE_GB))
    shard_tracks = max(1, int(getattr(args, "shard_tracks", DEFAULT_SHARD_TRACKS)))
    tar_source = str(getattr(args, "tar_source", "auto"))
    local_tar_root_raw = str(getattr(args, "local_tar_root", "") or "").strip()
    local_tar_root = Path(local_tar_root_raw).resolve() if local_tar_root_raw else None

    lake_manifest = str(getattr(args, "lake_manifest", "") or "").strip()
    lake_tracks: list[dict[str, Any]] = []
    index_mode = "legacy_catalog_mega"
    # #1020 section 4.4.1: streaming append/resume glue (per-tar slices into one global store)
    slot_offset = max(0, int(getattr(args, "slot_offset", 0) or 0))
    total_slots_arg = max(0, int(getattr(args, "total_slots", 0) or 0))
    resume_state_raw = str(getattr(args, "resume_state", "") or "").strip()
    resume_state_path = Path(resume_state_raw) if resume_state_raw else None
    require_zoov = bool(getattr(args, "require_zero_overlap_verified", False))

    if lake_manifest:
        lm_doc = json.loads(Path(lake_manifest).read_text(encoding="utf-8"))
        lm_rep = lm_doc.get("report") or {}
        zoov = lm_rep.get("zero_overlap_verified")
        if zoov is False or (require_zoov and zoov is not True):
            # G1/G4 fail-closed: explicit False always rejects; with --require-zero-overlap-verified
            # a MISSING key also rejects (the legacy check only rejected explicit False).
            raise RuntimeError(f"FAIL-CLOSED: lake manifest {lake_manifest} has zero_overlap_verified={zoov!r}")
        lake_tracks = list(lm_doc.get("tracks") or [])
        if not lake_tracks:
            raise RuntimeError(f"FAIL-CLOSED: lake manifest {lake_manifest} has 0 tracks")
        index_mode = "lake_manifest_full"
        n_slots = total_slots_arg if total_slots_arg > 0 else (slot_offset + len(lake_tracks))
        if n_slots < slot_offset + len(lake_tracks):
            raise RuntimeError(
                f"FAIL-CLOSED: total_slots={n_slots} < slot_offset({slot_offset}) + slice tracks({len(lake_tracks)})"
            )
        n_aspects_rows = n_slots
        stem_to_slot: dict[str, int] = {}
        member_to_slot: dict[str, int] = {}
        for local_slot, trk in enumerate(lake_tracks):
            gslot = local_slot + slot_offset
            st = str(trk["stem"])
            stem_to_slot[st] = gslot
            am = str(trk.get("archive_member") or "")
            if am:
                member_to_slot[am] = gslot

        # Also emit catalog->lake `item_to_slot.npy` when catalog manifest is present (for Stage-3 compatibility)
        cat_man_p = Path(args.catalog_manifest) if getattr(args, "catalog_manifest", "") else None
        if cat_man_p is not None and cat_man_p.is_file():
            cat_doc = json.loads(cat_man_p.read_text(encoding="utf-8"))
            cat_tids = [str(x) for x in cat_doc.get("track_ids", [])]
            n_catalog = len(cat_tids)
            its_path = win_dir / "item_to_slot.npy"
            if resume_state_path is not None and its_path.is_file():
                # streaming append mode: merge this slice's join into the existing global map
                item_to_slot = np.load(its_path).astype(np.int32)
                if item_to_slot.shape[0] != n_catalog:
                    raise RuntimeError(
                        f"FAIL-CLOSED: existing item_to_slot.npy has {item_to_slot.shape[0]} rows != catalog {n_catalog}"
                    )
            else:
                item_to_slot = np.full((n_catalog,), -1, dtype=np.int32)
            for cid, tid in enumerate(cat_tids):
                sl = stem_to_slot.get(tid)
                if sl is not None:
                    item_to_slot[cid] = sl
            np.save(its_path, item_to_slot)
        else:
            n_catalog = n_slots

        tar_files = list(dict.fromkeys(str(trk["tar_path"]) for trk in lake_tracks if trk.get("tar_path")))
        if not tar_files:
            tar_files = [str(t["tar_path"]) for t in lm_doc.get("tars", [])]
        slot_to_aspect_row = np.arange(n_slots, dtype=np.int64)
        print(
            f"[extract_731] index_mode=lake_manifest_full lake_tracks={n_slots:,} tars={len(tar_files):,} "
            f"window_storage_mode={window_storage_mode}",
            flush=True,
        )
    else:
        if slot_offset > 0 or total_slots_arg > 0 or resume_state_path is not None:
            raise RuntimeError(
                "FAIL-CLOSED: --slot-offset/--total-slots/--resume-state require --lake-manifest "
                "(streaming append mode is only defined for lake-manifest slices)"
            )
        manifest = json.loads(Path(args.catalog_manifest).read_text(encoding="utf-8"))
        track_ids: list[str] = [str(x) for x in manifest["track_ids"]]
        n_catalog = len(track_ids)

        item_idx_arr = np.load(Path(args.mega_shard_dir) / "item_idx.npy", mmap_mode="r")
        unique_ids = np.unique(item_idx_arr).astype(np.int64)
        n_slots = int(unique_ids.size)
        n_aspects_rows = n_catalog
        print(
            f"[extract_731] index_mode=legacy_catalog_mega catalog={n_catalog} mega_unique_items={n_slots} "
            f"window_storage_mode={window_storage_mode}",
            flush=True,
        )
        stem_to_slot = {}
        member_to_slot = {}
        item_to_slot = np.full((n_catalog,), -1, dtype=np.int32)
        for slot, iid in enumerate(unique_ids.tolist()):
            item_to_slot[iid] = slot
            stem_to_slot[track_ids[iid]] = slot
        np.save(win_dir / "item_to_slot.npy", item_to_slot)
        slot_to_aspect_row = unique_ids

        if tar_source == "local":
            if local_tar_root is None:
                raise RuntimeError("FAIL-CLOSED: --tar-source=local requires --local-tar-root or --lake-manifest")
            tar_files = sorted(str(p.relative_to(local_tar_root)) for p in local_tar_root.rglob("*.tar"))
        else:
            from huggingface_hub import HfApi

            api = HfApi()
            all_files = api.list_repo_files(args.hf_repo, repo_type="dataset")
            tar_files = sorted(
                f for f in all_files if f.endswith(".tar") and any(f.startswith(p + "/") for p in TAR_PREFIXES)
            )

    # Hard fail-closed disk-budget gate BEFORE allocating any window arrays (kills 784 GB / 3.87 TB blowup!)
    footprint = estimate_store_footprint_bytes(
        n_slots,
        max_windows=max_windows,
        d_aspect=encoder.cfg.d_aspect,
        window_storage_mode=window_storage_mode,
    )
    print(f"[extract_731] projected_footprint={json.dumps(footprint)}", flush=True)
    if footprint["windows_total_gb"] > max_window_store_gb:
        raise RuntimeError(
            f"FAIL-CLOSED: projected window store footprint {footprint['windows_total_gb']:.2f} GB "
            f"({footprint['windows_bytes_per_track']:,} B/track x {n_slots:,} tracks; "
            f"700k={footprint['projected_700k_windows_gb']:.1f} GB) exceeds --max-window-store-gb={max_window_store_gb:.1f} GB! "
            f"Use --window-storage-mode on_the_fly (4.43 GB at 700k) or sharded_u8 on a bounded subset."
        )

    # #1020 4.4.1: streaming append/resume mode. When --resume-state is given and both the state
    # file and the aspects store already exist, reopen memmaps r+ (no zeroing) and restore
    # seen_slots so completed slots are skipped; otherwise create fresh w+ stores.
    append_mode = False
    seen_slots = np.zeros((n_slots,), dtype=bool)
    if resume_state_path is not None:
        if window_storage_mode != "on_the_fly":
            raise RuntimeError(
                f"FAIL-CLOSED: --resume-state append mode supports only on_the_fly window storage "
                f"(got {window_storage_mode}); use per-slice out-dirs + offline concat for other modes"
            )
        resumed = load_resume_seen_slots(resume_state_path, n_slots)
        if resumed is not None and (asp_dir / "aspects.npy").is_file():
            append_mode = True
            seen_slots = resumed

    # Allocate compact v3_aspects/ memmaps (6,176 B/track = 4.32 GB at 700k)
    asp_mm, arc_mm, dyn_mm = open_aspect_store_memmaps(
        asp_dir,
        n_rows=n_aspects_rows,
        n_aspects=int(encoder.cfg.n_aspects),
        d_aspect=int(encoder.cfg.d_aspect),
        n_arc=int(encoder.cfg.n_arc_tokens),
        dynamics_dim=int(encoder.cfg.dynamics_dim),
        append=append_mode,
    )

    # Allocate window store according to `window_storage_mode`
    wf_mm = wa_mm = None
    wm_mode = "r+" if append_mode else "w+"
    wm_mm = np.lib.format.open_memmap(win_dir / "window_mask.npy", mode=wm_mode, dtype=bool, shape=(n_slots, max_windows))
    if not append_mode:
        wm_mm[:] = False
    sharded_mms: dict[int, dict[str, Any]] = {}
    otf_entries: list[dict[str, Any]] = [
        {
            "slot": s,
            "stem": "",
            "tar_path": "",
            "archive_member": "",
            "source_prefix": "",
            "member_offset": -1,
            "member_size": -1,
        }
        for s in range(n_slots)
    ]
    for local_slot, trk in enumerate(lake_tracks):
        g = local_slot + slot_offset
        otf_entries[g] = {
            "slot": g,
            "stem": str(trk["stem"]),
            "tar_path": str(trk.get("tar_path", "")),
            "archive_member": str(trk.get("archive_member", "")),
            "source_prefix": str(trk.get("source_prefix", "")),
            "member_offset": -1,
            "member_size": -1,
        }
    otf_offsets = np.full((n_slots,), -1, dtype=np.int64)
    otf_sizes = np.full((n_slots,), -1, dtype=np.int64)
    if append_mode:
        # resume: reload previously written on_the_fly index state so earlier slices stay intact
        prev_off = win_dir / "member_offsets.npy"
        prev_siz = win_dir / "member_sizes.npy"
        if prev_off.is_file() and prev_siz.is_file():
            po = np.load(prev_off)
            ps = np.load(prev_siz)
            if po.shape[0] == n_slots and ps.shape[0] == n_slots:
                otf_offsets = po.astype(np.int64)
                otf_sizes = ps.astype(np.int64)
        prev_idx = win_dir / "window_index.json"
        if prev_idx.is_file():
            try:
                prev_entries = json.loads(prev_idx.read_text(encoding="utf-8")).get("entries") or []
                for e in prev_entries:
                    if isinstance(e, dict):
                        s = int(e.get("slot", -1))
                        if 0 <= s < n_slots:
                            otf_entries[s] = e
            except (json.JSONDecodeError, OSError, ValueError):
                pass

    if window_storage_mode == "memmap_fp16":
        wf_mm = np.lib.format.open_memmap(win_dir / "window_feats.npy", mode="w+", dtype=np.float16, shape=(n_slots, max_windows, WINDOW_FEATS_H, WINDOW_FEATS_T))
        wa_mm = np.lib.format.open_memmap(win_dir / "window_aux.npy", mode="w+", dtype=np.float16, shape=(n_slots, max_windows, WINDOW_FEATS_T, WINDOW_AUX_C))
    elif window_storage_mode == "sharded_u8":
        (win_dir / "shards").mkdir(parents=True, exist_ok=True)

    def _get_u8_shard(shard_id: int) -> dict[str, Any]:
        if shard_id not in sharded_mms:
            s_start = shard_id * shard_tracks
            s_len = min(shard_tracks, n_slots - s_start)
            sdir = win_dir / "shards" / f"shard_{shard_id:05d}"
            sdir.mkdir(parents=True, exist_ok=True)
            sharded_mms[shard_id] = {
                "wf_u8": np.lib.format.open_memmap(sdir / "window_feats_u8.npy", mode="w+", dtype=np.uint8, shape=(s_len, max_windows, WINDOW_FEATS_H, WINDOW_FEATS_T)),
                "wf_lo": np.lib.format.open_memmap(sdir / "window_feats_lo.npy", mode="w+", dtype=np.float16, shape=(s_len, max_windows)),
                "wf_sc": np.lib.format.open_memmap(sdir / "window_feats_scale.npy", mode="w+", dtype=np.float16, shape=(s_len, max_windows)),
                "wa": np.lib.format.open_memmap(sdir / "window_aux.npy", mode="w+", dtype=np.float16, shape=(s_len, max_windows, WINDOW_FEATS_T, WINDOW_AUX_C)),
                "wm": np.lib.format.open_memmap(sdir / "window_mask.npy", mode="w+", dtype=bool, shape=(s_len, max_windows)),
            }
            sharded_mms[shard_id]["wm"][:] = False
        return sharded_mms[shard_id]

    if args.max_tars > 0:
        tar_files = tar_files[: int(args.max_tars)]
    print(
        f"[extract_731] streaming {len(tar_files)} audio tars (tar_source={tar_source}, "
        f"max_windows={max_windows}, max_decode_s={max_decode_s})",
        flush=True,
    )

    bsz = max(1, int(args.batch_size))
    wf_buf = np.zeros((bsz, max_windows, WINDOW_FEATS_H, WINDOW_FEATS_T), dtype=np.float32)
    wa_buf = np.zeros((bsz, max_windows, WINDOW_FEATS_T, WINDOW_AUX_C), dtype=np.float32)
    wm_buf = np.zeros((bsz, max_windows), dtype=bool)
    pending_slots: list[int] = []
    nonfinite_count = 0
    decode_errors = 0
    t_last_log = time.monotonic()

    def flush_batch() -> None:
        nonlocal nonfinite_count
        n = len(pending_slots)
        if n == 0:
            return
        if n < bsz:
            wf_buf[n:] = wf_buf[n - 1]
            wa_buf[n:] = wa_buf[n - 1]
            wm_buf[n:] = wm_buf[n - 1]

        wf_t = torch.from_numpy(wf_buf).to(dev)
        wa_t = torch.from_numpy(wa_buf).to(dev)
        wm_t = torch.from_numpy(wm_buf).to(dev)
        if use_bf16:
            wf_t = wf_t.to(dtype=torch.bfloat16)
            wa_t = wa_t.to(dtype=torch.bfloat16)
        ctx = torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16) if use_bf16 else torch.no_grad()
        with torch.no_grad(), ctx:
            out = encoder.forward_windows(wf_t, wa_t, wm_t, include_cf=True)
        if is_xla:
            xla_sync(wait=True)
        elif is_tpu:
            tpu_sync(wait=True)
        asp_np = out["aspects"][:n].float().cpu().numpy()
        arc_np = out["arc_tokens"][:n].float().cpu().numpy()
        dyn_np = out["dynamics_16"][:n].float().cpu().numpy()
        try:
            asp_f16 = safe_cast_fp16(asp_np, label=f"aspects@{pending_slots[0]}")
            arc_f16 = safe_cast_fp16(arc_np, label=f"arc_tokens@{pending_slots[0]}")
            dyn_f16 = safe_cast_fp16(dyn_np, label=f"dynamics_16@{pending_slots[0]}")
            if window_storage_mode == "memmap_fp16":
                wf_f16 = safe_cast_fp16(wf_buf[:n], label=f"window_feats@{pending_slots[0]}")
                wa_f16 = safe_cast_fp16(wa_buf[:n], label=f"window_aux@{pending_slots[0]}")
            elif window_storage_mode == "sharded_u8":
                wf_u8, wf_lo, wf_sc = quantize_windows_u8(wf_buf[:n])
                wa_f16 = safe_cast_fp16(wa_buf[:n], label=f"window_aux@{pending_slots[0]}")
        except RuntimeError:
            nonfinite_count += 1
            raise

        for idx, slot in enumerate(pending_slots):
            arow = int(slot_to_aspect_row[slot])
            wm_mm[slot] = wm_buf[idx]
            if window_storage_mode == "memmap_fp16":
                assert wf_mm is not None and wa_mm is not None
                wf_mm[slot] = wf_f16[idx]
                wa_mm[slot] = wa_f16[idx]
            elif window_storage_mode == "sharded_u8":
                sid = slot // shard_tracks
                off = slot % shard_tracks
                sh = _get_u8_shard(sid)
                sh["wf_u8"][off] = wf_u8[idx]
                sh["wf_lo"][off] = wf_lo[idx]
                sh["wf_sc"][off] = wf_sc[idx]
                sh["wa"][off] = wa_f16[idx]
                sh["wm"][off] = wm_buf[idx]
            asp_mm[arow] = asp_f16[idx]
            arc_mm[arow] = arc_f16[idx]
            dyn_mm[arow] = dyn_f16[idx]
            seen_slots[slot] = True
        pending_slots.clear()

    tmp_tar_dir = out_root / "_tmp_tars"
    tmp_tar_dir.mkdir(parents=True, exist_ok=True)
    decode_pool = ThreadPoolExecutor(max_workers=max(2, int(args.decode_workers)))
    dl_pool = ThreadPoolExecutor(max_workers=2)

    def _resolve_or_download_tar(rel: str) -> tuple[Path, bool]:
        """Return `(local_tar_path, is_temporary_download)` supporting local/Drive tars without HF."""
        p_direct = Path(rel)
        if p_direct.is_file():
            return p_direct, False
        if local_tar_root is not None:
            p_local = local_tar_root / rel
            if p_local.is_file():
                return p_local, False
        if tar_source == "local":
            raise FileNotFoundError(
                f"FAIL-CLOSED: local tar not found: {rel!r} (local_tar_root={local_tar_root})"
            )
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            args.hf_repo,
            rel,
            repo_type="dataset",
            local_dir=str(tmp_tar_dir),
            local_dir_use_symlinks=False,
        )
        return Path(local), True

    next_fut = dl_pool.submit(_resolve_or_download_tar, tar_files[0]) if tar_files else None
    try:
        for ti, rel in enumerate(tar_files):
            assert next_fut is not None
            tar_path, is_temp_tar = next_fut.result()
            next_fut = dl_pool.submit(_resolve_or_download_tar, tar_files[ti + 1]) if (ti + 1) < len(tar_files) else None

            def _decode_one(kv: tuple[int, bytes]) -> tuple[int, tuple[np.ndarray, np.ndarray] | None]:
                try:
                    return (kv[0], slice_multi_windows(decode_stereo_24k(kv[1], max_s=max_decode_s), max_windows=max_windows))
                except Exception:
                    return (kv[0], None)

            def _process_stream_batch(batch_items: list[tuple[int, bytes]]) -> None:
                nonlocal decode_errors
                if not batch_items:
                    return
                decoded_all = list(decode_pool.map(_decode_one, batch_items))
                decoded = []
                for slot_d, sl_d in decoded_all:
                    if sl_d is None or not bool(sl_d[1].any()):
                        decode_errors += 1
                        continue
                    decoded.append((slot_d, sl_d))
                if not decoded:
                    return
                wav_t = torch.from_numpy(np.concatenate([c[1][0] for c in decoded], axis=0))
                with torch.no_grad():
                    f_t, a_t = frontend(wav_t)
                f_np = f_t.reshape(len(decoded), max_windows, WINDOW_FEATS_H, WINDOW_FEATS_T).numpy()
                a_np = a_t.reshape(len(decoded), max_windows, WINDOW_FEATS_T, WINDOW_AUX_C).numpy()
                for j, (slot, (_w, wm)) in enumerate(decoded):
                    pos = len(pending_slots)
                    wf_buf[pos] = f_np[j]
                    wa_buf[pos] = a_np[j]
                    wm_buf[pos] = wm
                    pending_slots.append(slot)
                    if len(pending_slots) == bsz:
                        flush_batch()

            raw_batch: list[tuple[int, bytes]] = []
            with tarfile.open(tar_path, "r") as tf:
                for mem in tf:
                    if not mem.isfile():
                        continue
                    slot = member_to_slot.get(mem.name)
                    if slot is None:
                        slot = stem_to_slot.get(Path(mem.name).stem)
                    if slot is None or seen_slots[slot]:
                        continue
                    fh = tf.extractfile(mem)
                    if fh is None:
                        continue
                    if not otf_entries[slot]["tar_path"]:
                        if local_tar_root is not None:
                            try:
                                otf_entries[slot]["tar_path"] = str(tar_path.resolve().relative_to(local_tar_root))
                            except ValueError:
                                otf_entries[slot]["tar_path"] = str(tar_path)
                        else:
                            otf_entries[slot]["tar_path"] = str(tar_path)
                    if not otf_entries[slot]["archive_member"]:
                        otf_entries[slot]["archive_member"] = mem.name
                    otf_offsets[slot] = int(mem.offset_data)
                    otf_sizes[slot] = int(mem.size)
                    otf_entries[slot]["member_offset"] = int(mem.offset_data)
                    otf_entries[slot]["member_size"] = int(mem.size)
                    raw_batch.append((slot, fh.read()))
                    if len(raw_batch) >= stream_batch:
                        _process_stream_batch(raw_batch)
                        raw_batch.clear()
            if raw_batch:
                _process_stream_batch(raw_batch)
                raw_batch.clear()

            # ONLY delete temporary HF-downloaded tars; never delete user local/Drive source tars!
            if is_temp_tar:
                try:
                    tar_path.unlink(missing_ok=True)
                except OSError:
                    pass

            now = time.monotonic()
            done_n = int(seen_slots.sum())
            if (now - t_last_log) >= 30.0 or (ti + 1) == len(tar_files):
                elapsed = max(1e-3, now - t0)
                print(
                    f"[extract_731] tar {ti + 1}/{len(tar_files)} done={done_n}/{n_slots} "
                    f"({100.0 * done_n / max(1, n_slots):.1f}%) rate={done_n / elapsed:.1f} trk/s elapsed={elapsed:.1f}s",
                    flush=True,
                )
                t_last_log = now

        flush_batch()
    finally:
        decode_pool.shutdown(wait=False)
        dl_pool.shutdown(wait=False)

    for mm in (wm_mm, asp_mm, arc_mm, dyn_mm):
        mm.flush()
    if wf_mm is not None:
        wf_mm.flush()
    if wa_mm is not None:
        wa_mm.flush()
    for sh in sharded_mms.values():
        for arr in sh.values():
            arr.flush()

    if window_storage_mode == "on_the_fly":
        np.save(win_dir / "member_offsets.npy", otf_offsets)
        np.save(win_dir / "member_sizes.npy", otf_sizes)
        (win_dir / "window_index.json").write_text(
            json.dumps({"n_entries": len(otf_entries), "entries": otf_entries}, indent=2),
            encoding="utf-8",
        )

    slot_p_written = win_dir / "item_to_slot.npy"
    written_item_to_slot = np.load(slot_p_written, mmap_mode="r") if slot_p_written.is_file() else None
    content_hash = compute_window_store_content_hash(
        win_dir,
        storage_mode=window_storage_mode,
        n_slots=n_slots,
        max_windows=max_windows,
        item_to_slot=written_item_to_slot,
        window_feats_shape=wf_mm.shape if wf_mm is not None else None,
        window_feats_dtype=wf_mm.dtype if wf_mm is not None else None,
        window_aux_shape=wa_mm.shape if wa_mm is not None else None,
        window_aux_dtype=wa_mm.dtype if wa_mm is not None else None,
        shard_tracks=shard_tracks,
        n_shards=len(sharded_mms),
    )
    window_store_meta = {
        "schema_version": "eigenrhythm_v3_window_store_v2",
        "storage_mode": window_storage_mode,
        "window_storage_mode": window_storage_mode,
        "index_mode": index_mode,
        "n_slots": n_slots,
        "n_catalog": n_catalog,
        "n_catalog_mapped": int(np.sum(np.asarray(written_item_to_slot, dtype=np.int64) >= 0))
        if written_item_to_slot is not None
        else n_slots,
        "catalog_item_to_slot_file": "item_to_slot.npy" if written_item_to_slot is not None else None,
        "max_windows": max_windows,
        "shard_tracks": shard_tracks,
        "n_shards": len(sharded_mms),
        "local_tar_root": str(local_tar_root) if local_tar_root is not None else "",
        "content_hash": content_hash,
        "footprint": footprint,
    }
    (win_dir / "window_store_meta.json").write_text(json.dumps(window_store_meta, indent=2), encoding="utf-8")
    aspect_store_meta = {
        "schema_version": "eigenrhythm_v3_aspect_store_v1",
        "index_mode": index_mode,
        "v3_init_ckpt": str(v3_init_path),
        "v3_init_sha256": v3_init_sha256,
        "n_aspects_rows": int(n_aspects_rows),
        "n_catalog": int(n_catalog),
        "n_slots": int(n_slots),
        "n_aspects": int(encoder.cfg.n_aspects),
        "d_aspect": int(encoder.cfg.d_aspect),
        "n_arc_tokens": int(encoder.cfg.n_arc_tokens),
        "dynamics_dim": int(encoder.cfg.dynamics_dim),
        "aspect_seed_layout": str(encoder.cfg.aspect_seed_layout),
        "teacher_vocal_lyric_dim": int(encoder.cfg.teacher_vocal_lyric_dim),
        "has_svd_seed": bool(isinstance(svd_seed_info, dict) and bool(svd_seed_info.get("fitted_aspects"))),
    }
    (asp_dir / "store_meta.json").write_text(json.dumps(aspect_store_meta, indent=2), encoding="utf-8")
    if lake_tracks:
        stems_payload = {"n_tracks": len(lake_tracks), "stems": [str(t["stem"]) for t in lake_tracks]}
        if append_mode and (out_root / "lake_stems.json").is_file():
            try:
                prev = json.loads((out_root / "lake_stems.json").read_text(encoding="utf-8"))
                merged = list(dict.fromkeys((prev.get("stems") or []) + stems_payload["stems"]))
                stems_payload = {"n_tracks": len(merged), "stems": merged}
            except (json.JSONDecodeError, OSError):
                pass
        (out_root / "lake_stems.json").write_text(json.dumps(stems_payload, indent=2), encoding="utf-8")

    # #1020 4.4.1: persist resume state so the next streaming slice skips completed slots.
    if resume_state_path is not None:
        save_resume_state(resume_state_path, seen_slots, n_slots, slot_offset)

    covered = int(seen_slots.sum())
    cov_arows = slot_to_aspect_row[seen_slots]
    asp_norms = np.linalg.norm(asp_mm[cov_arows].astype(np.float32), axis=-1) if cov_arows.size else np.zeros((0, 8))
    summary = {
        "status": "completed",
        "index_mode": index_mode,
        "window_storage_mode": window_storage_mode,
        "v3_init_ckpt": str(v3_init_path),
        "v3_init_sha256": v3_init_sha256,
        "win_dir": str(win_dir),
        "asp_dir": str(asp_dir),
        "n_catalog": n_catalog,
        "n_mega": n_slots,
        "n_slots": n_slots,
        "covered": covered,
        "coverage_pct": round(100.0 * covered / max(1, n_slots), 4),
        "nonfinite_batches": nonfinite_count,
        "decode_errors": decode_errors,
        "max_windows": max_windows,
        "max_decode_s": max_decode_s,
        "stream_batch_size": stream_batch,
        "append_mode": bool(append_mode),
        "slot_offset": int(slot_offset),
        "total_slots_arg": int(total_slots_arg),
        "resume_state": str(resume_state_path) if resume_state_path is not None else "",
        "footprint": footprint,
        "step0_taste_direct_cos": round(step0_td_cos, 6),
        "aspect_norm_min": float(asp_norms.min()) if asp_norms.size else 0.0,
        "aspect_norm_mean": float(asp_norms.mean()) if asp_norms.size else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_root / "extract_731_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    # Coverage gate: only a single-shot full run (no slice offset, no total-slots override, no
    # resume state) must reach 100%; streaming slices legitimately cover only their own range.
    full_single_shot = slot_offset == 0 and total_slots_arg == 0 and resume_state_path is None
    if args.max_tars <= 0 and full_single_shot and covered < n_slots:
        raise RuntimeError(f"Incomplete coverage: {covered}/{n_slots}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract #731 V3 aspects + compact windows on V6E1 TPU")
    ap.add_argument("--ckpt-622b", type=str, default="encoder_622b_best.pt")
    ap.add_argument(
        "--init-encoder-ckpt",
        type=str,
        default="",
        help="Prebuilt v3_init_from_622b.pt (with SVD seed projections) or stage2_encoder_best.pt to load strictly instead of rebuilding from --ckpt-622b",
    )
    ap.add_argument(
        "--expected-v3-init-sha256",
        type=str,
        default="",
        help="Optional fail-closed SHA-256 check on --init-encoder-ckpt (or built v3_init)",
    )
    ap.add_argument("--catalog-manifest", type=str, default="embeddings_622b/manifest.json")
    ap.add_argument("--mega-shard-dir", type=str, default="wave0_mega_shards")
    ap.add_argument("--out-dir", type=str, default="v3_stores")
    ap.add_argument("--hf-repo", type=str, default=HF_REPO)
    ap.add_argument("--lake-manifest", type=str, default="", help="JSON manifest from build_700k_lake_manifest.py (decouples from 141k mega cap)")
    ap.add_argument("--local-tar-root", type=str, default="", help="Optional local/Drive root dir for streaming tars without HF")
    ap.add_argument("--tar-source", choices=("auto", "local", "hf"), default="auto")
    ap.add_argument(
        "--window-storage-mode",
        choices=WINDOW_STORAGE_MODES,
        default=DEFAULT_WINDOW_STORAGE_MODE,
        help="on_the_fly (4.43 GB @ 700k), sharded_u8 (compact uint8 shards), or memmap_fp16 (guarded by --max-window-store-gb)",
    )
    ap.add_argument("--max-window-store-gb", type=float, default=DEFAULT_MAX_WINDOW_STORE_GB, help="Fail-closed disk ceiling for window cache")
    ap.add_argument("--shard-tracks", type=int, default=DEFAULT_SHARD_TRACKS, help="Tracks per shard in sharded_u8 mode")
    ap.add_argument("--max-windows", type=int, default=DEFAULT_MAX_WINDOWS, help="Number of 15s windows per full-length track")
    ap.add_argument("--max-decode-s", type=float, default=0.0, help="Optional max decode seconds (0 = full-length, no cap)")
    ap.add_argument("--stream-batch-size", type=int, default=32, help="Bounded tar-member streaming batch size")
    ap.add_argument("--preset", choices=("base", "tiny"), default="base")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--decode-workers", type=int, default=8)
    ap.add_argument("--pool-cf-temperature", type=float, default=3.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--max-tars", type=int, default=0)
    ap.add_argument("--slot-offset", type=int, default=0, help="#1020 4.4.1: global slot offset of this lake-manifest slice (streaming append)")
    ap.add_argument("--total-slots", type=int, default=0, help="#1020 4.4.1: global store size across all slices (0 = slice-local)")
    ap.add_argument("--resume-state", type=str, default="", help="#1020 4.4.1: path to resume-state npz; enables append/resume mode")
    ap.add_argument(
        "--require-zero-overlap-verified",
        action="store_true",
        help="G1 fail-closed: reject lake manifests whose zero_overlap_verified key is missing (not just explicit False)",
    )
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    run_extraction(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
