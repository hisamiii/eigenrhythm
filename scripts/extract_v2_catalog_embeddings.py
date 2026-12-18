#!/usr/bin/env python3
"""Canonical `141k` `v2.3-w4-wide` Catalog Embedding Table Extractor for `#610` / `#581`.

Reads precomputed acoustic frontend features directly from one or more staged
`DiskFrontendMmapCache` directories (`frontend_feats_u8.bin` + `frontend_scales_f32.bin` +
`frontend_aux_fp16.bin`, or legacy `frontend_feats_fp16.bin`) with ZERO redundant audio
decoding, runs frozen `EncoderV2Base` (`v2.3-w4-wide` `d_model=1024`, `--use-ema`,
`--strip-untrained-trajectory`) in padded fixed-shape batches on TorchTPU (`device="tpu"`,
BF16 autocast, single XLA compile, clean `tpu_sync(wait=True)`), CUDA, or CPU, and writes
a finite-verified (`0` NaN/Inf fail-closed) `float16` embedding table + JSON manifest in
the exact schema expected by `CatalogAudioStore` & `UserTasteTransformer`.

Exact output head schema (`CatalogAudioStore` native layout):
  - `stream_compact`:   `(N, 5, K, 256)` float16  ([mix, drums, bass, other, vocals], K=6)
  - `stem_active`:      `(N, K, 4)`      float16
  - `dynamics_16`:      `(N, 16)`        float16  (`dynamics_16[:, 8] == mix_db`)
  - `trajectory`:       `(N, 6)`         float16
  - `global_acoustic`:  `(N, 1536)`      float16  (exact concat: `[mulan(512), clap2(512), mert(512)]`)
  - `acoustic_mrl_emb`: `(N, 256)`       float16  (when `model.cfg.with_acoustic_mrl_head`)
  - `cf_emb`:           `(N, cf_dim)`    float16  (256 legacy / 512 v2.3.1, when `--include-cf`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from eigenrhythm.device import (
    amp_device_type,
    is_tpu_device,
    is_xla_device,
    resolve_torch_device,
    tpu_hardware_info,
    tpu_sync,
    xla_sync,
)
from eigenrhythm.encoder_v2.distill import load_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base

log = logging.getLogger("extract_v2_catalog_embeddings")

GLOBAL_ACOUSTIC_HEAD_ORDER: tuple[str, ...] = ("mulan_emb", "clap2_emb", "mert_emb")


def sha256_file(path: str | Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file without loading it into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class FrontendMmapReader:
    """Read-only lock-free `os.pread` reader for a staged `DiskFrontendMmapCache` directory."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "frontend_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"DiskFrontendMmapCache frontend_meta.json not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.meta = meta
        self.n_channels = int(meta["n_channels"])
        self.n_frames = int(meta["n_frames"])
        self.aux_dim = int(meta.get("aux_dim", 4))
        self.dtype_mode = str(meta.get("dtype", "float16"))
        self.scales_dtype = str(meta.get("scales_dtype") or "float32")
        self.contiguous_energy_bands = bool(meta.get("contiguous_energy_bands", True))
        self.use_u8 = self.dtype_mode == "uint8_per_channel"

        all_keys = [str(k) for k in meta.get("keys", [])]
        present_raw = meta.get("present_keys")
        present_set = {str(k) for k in present_raw} if isinstance(present_raw, list) and present_raw else None
        self.keys: list[str] = []
        self.key_to_slot: dict[str, int] = {}
        for slot, k in enumerate(all_keys):
            if present_set is not None and k not in present_set:
                continue
            if k not in self.key_to_slot:
                self.keys.append(k)
                self.key_to_slot[k] = slot

        self.aux_path = self.cache_dir / "frontend_aux_fp16.bin"
        if not self.aux_path.is_file():
            raise FileNotFoundError(f"Missing frontend_aux_fp16.bin in {self.cache_dir}")
        self.aux_row_bytes = self.n_frames * self.aux_dim * 2
        self._aux_fd = os.open(str(self.aux_path), os.O_RDONLY)

        self._feats_fd: int | None = None
        self._scales_fd: int | None = None
        if self.use_u8:
            self.feats_path = self.cache_dir / "frontend_feats_u8.bin"
            if not self.feats_path.is_file():
                raise FileNotFoundError(f"Missing frontend_feats_u8.bin in {self.cache_dir}")
            scales_f32 = self.cache_dir / "frontend_scales_f32.bin"
            scales_f16 = self.cache_dir / "frontend_scales_f16.bin"
            if self.scales_dtype == "float32" and scales_f32.is_file():
                self.scales_path = scales_f32
                self.scales_np_dtype = np.float32
                self.scales_row_bytes = self.n_channels * 2 * 4
            elif scales_f16.is_file():
                self.scales_path = scales_f16
                self.scales_np_dtype = np.float16
                self.scales_row_bytes = self.n_channels * 2 * 2
            elif scales_f32.is_file():
                self.scales_path = scales_f32
                self.scales_np_dtype = np.float32
                self.scales_row_bytes = self.n_channels * 2 * 4
            else:
                raise FileNotFoundError(f"Missing frontend_scales_f32/f16.bin in {self.cache_dir}")
            self.feats_row_bytes = self.n_channels * self.n_frames
            self._feats_fd = os.open(str(self.feats_path), os.O_RDONLY)
            self._scales_fd = os.open(str(self.scales_path), os.O_RDONLY)
        else:
            self.feats_path = self.cache_dir / "frontend_feats_fp16.bin"
            if not self.feats_path.is_file():
                raise FileNotFoundError(f"Missing frontend_feats_fp16.bin in {self.cache_dir}")
            self.feats_row_bytes = self.n_channels * self.n_frames * 2
            self.scales_path = None
            self.scales_np_dtype = np.float32
            self.scales_row_bytes = 0
            self._feats_fd = os.open(str(self.feats_path), os.O_RDONLY)

    def close(self) -> None:
        for attr in ("_feats_fd", "_scales_fd", "_aux_fd"):
            fd = getattr(self, attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)

    def __enter__(self) -> FrontendMmapReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def read_slot_raw(self, slot: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Return `(feats_u8_or_fp16, lo_sc_f32_or_None, aux_fp16)` for one slot via `os.pread`."""
        assert self._feats_fd is not None and self._aux_fd is not None
        f_raw = os.pread(self._feats_fd, self.feats_row_bytes, int(slot) * self.feats_row_bytes)
        if len(f_raw) != self.feats_row_bytes:
            raise EOFError(f"Short read on {self.feats_path} slot={slot}: got {len(f_raw)}/{self.feats_row_bytes}")
        a_raw = os.pread(self._aux_fd, self.aux_row_bytes, int(slot) * self.aux_row_bytes)
        if len(a_raw) != self.aux_row_bytes:
            raise EOFError(f"Short read on {self.aux_path} slot={slot}: got {len(a_raw)}/{self.aux_row_bytes}")
        aux = np.frombuffer(a_raw, dtype=np.float16).reshape(self.n_frames, self.aux_dim).copy()

        if self.use_u8:
            assert self._scales_fd is not None
            s_raw = os.pread(self._scales_fd, self.scales_row_bytes, int(slot) * self.scales_row_bytes)
            if len(s_raw) != self.scales_row_bytes:
                raise EOFError(f"Short read on {self.scales_path} slot={slot}: got {len(s_raw)}/{self.scales_row_bytes}")
            feats_u8 = np.frombuffer(f_raw, dtype=np.uint8).reshape(self.n_channels, self.n_frames).copy()
            lo_sc = (
                np.frombuffer(s_raw, dtype=self.scales_np_dtype)
                .reshape(self.n_channels, 2)
                .astype(np.float32, copy=True)
            )
            return feats_u8, lo_sc, aux
        feats_f16 = np.frombuffer(f_raw, dtype=np.float16).reshape(self.n_channels, self.n_frames).copy()
        return feats_f16, None, aux


class _ExtractStepModule(nn.Module):
    """Fixed-shape forward module dequantizing `feats_u8` on-device and returning exact `TasteXfmr` heads."""

    def __init__(
        self,
        model: EncoderV2Base,
        *,
        use_u8: bool,
        include_cf: bool,
        use_bf16: bool,
        amp_dev: str,
    ):
        super().__init__()
        self.model = model
        self.use_u8 = bool(use_u8)
        self.include_cf = bool(include_cf)
        self.use_bf16 = bool(use_bf16)
        self.amp_dev = str(amp_dev)
        self.has_mrl = bool(getattr(model.cfg, "with_acoustic_mrl_head", False))
        self.has_clap2_l = bool(getattr(model.cfg, "use_clap2_l_head", False))

    def forward(
        self,
        feats: torch.Tensor,
        lo_sc: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if self.use_u8:
            ls = lo_sc.float()
            f_in = feats.float() * ls[..., 1:2] + ls[..., 0:1]
        else:
            f_in = feats.float()
        a_in = aux_stats.float()

        ctx = (
            torch.amp.autocast(device_type=self.amp_dev, dtype=torch.bfloat16)
            if self.use_bf16
            else nullcontext()
        )
        with ctx:
            out = self.model.forward_features(
                f_in,
                a_in,
                return_teacher=False,
                include_cf=self.include_cf,
            )

        global_acoustic = torch.cat(
            [out[k].float() for k in GLOBAL_ACOUSTIC_HEAD_ORDER],
            dim=-1,
        )
        tensors: list[torch.Tensor] = [
            out["stream_compact"].float(),
            out["stem_active"].float(),
            out["dynamics_16"].float(),
            out["trajectory"].float(),
            global_acoustic,
        ]
        if self.has_mrl:
            tensors.append(out["acoustic_mrl_emb"].float())
        if self.has_clap2_l and "clap2_l_emb" in out:
            tensors.append(out["clap2_l_emb"].float())
        if self.include_cf and "cf_emb" in out:
            tensors.append(out["cf_emb"].float())
        return tuple(tensors)


class _RunningHeadStats:
    """Exact fp64 streaming norm/value health stats per extracted embedding head."""

    def __init__(self, name: str):
        self.name = name
        self.n_rows = 0
        self.n_elems = 0
        self.nonfinite_count = 0
        self.zero_elems = 0
        self.sum_val = 0.0
        self.sum_sq_val = 0.0
        self.norm_sum = 0.0
        self.norm_sq_sum = 0.0
        self.norm_min = float("inf")
        self.norm_max = float("-inf")
        # Special mix_db tracker for dynamics_16[:, 8]
        self.mix_db_sum = 0.0
        self.mix_db_sq_sum = 0.0
        self.mix_db_min = float("inf")
        self.mix_db_max = float("-inf")

    def update(self, arr_f16: np.ndarray) -> None:
        arr = np.asarray(arr_f16, dtype=np.float64)
        nf = int((~np.isfinite(arr)).sum())
        self.nonfinite_count += nf
        if nf > 0:
            raise RuntimeError(
                f"Fail-closed NaN/Inf guard triggered during catalog embedding extraction: "
                f"head={self.name!r} has {nf} non-finite values"
            )
        b = int(arr.shape[0])
        self.n_rows += b
        self.n_elems += int(arr.size)
        self.zero_elems += int((arr == 0.0).sum())
        self.sum_val += float(arr.sum())
        self.sum_sq_val += float((arr * arr).sum())

        flat = arr.reshape(b, -1)
        norms = np.linalg.norm(flat, axis=-1)
        self.norm_sum += float(norms.sum())
        self.norm_sq_sum += float((norms * norms).sum())
        self.norm_min = min(self.norm_min, float(norms.min()))
        self.norm_max = max(self.norm_max, float(norms.max()))

        if self.name == "dynamics_16" and arr.ndim == 2 and arr.shape[1] > 8:
            mdb = arr[:, 8]
            self.mix_db_sum += float(mdb.sum())
            self.mix_db_sq_sum += float((mdb * mdb).sum())
            self.mix_db_min = min(self.mix_db_min, float(mdb.min()))
            self.mix_db_max = max(self.mix_db_max, float(mdb.max()))

    def summary(self) -> dict[str, Any]:
        n = max(self.n_rows, 1)
        ne = max(self.n_elems, 1)
        norm_mean = self.norm_sum / n
        norm_var = max(0.0, self.norm_sq_sum / n - norm_mean * norm_mean)
        val_mean = self.sum_val / ne
        val_var = max(0.0, self.sum_sq_val / ne - val_mean * val_mean)
        out: dict[str, Any] = {
            "n_rows": int(self.n_rows),
            "nonfinite_count": int(self.nonfinite_count),
            "norm_mean": round(norm_mean, 6),
            "norm_std": round(float(np.sqrt(norm_var)), 6),
            "norm_min": round(self.norm_min, 6) if self.n_rows > 0 else 0.0,
            "norm_max": round(self.norm_max, 6) if self.n_rows > 0 else 0.0,
            "value_mean": round(val_mean, 6),
            "value_std": round(float(np.sqrt(val_var)), 6),
            "zero_frac": round(self.zero_elems / ne, 6),
        }
        if self.name == "dynamics_16" and self.n_rows > 0:
            mdb_mean = self.mix_db_sum / n
            mdb_var = max(0.0, self.mix_db_sq_sum / n - mdb_mean * mdb_mean)
            out["mix_db_col8"] = {
                "mean": round(mdb_mean, 4),
                "std": round(float(np.sqrt(mdb_var)), 4),
                "min": round(self.mix_db_min, 4),
                "max": round(self.mix_db_max, 4),
            }
        return out


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif is_tpu_device(device):
        tpu_sync(wait=True)
    elif is_xla_device(device):
        xla_sync(wait=True)


def _load_track_filter(path: str | Path) -> list[str]:
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".jsonl":
        out: list[str] = []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                k = str(row.get("stem") or row.get("track_id") or "").strip()
                if k:
                    out.append(k)
        return out
    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [str(x) for x in raw]
        if isinstance(raw, dict):
            for field in ("keys", "track_ids", "keep_stems", "present_keys"):
                vals = raw.get(field)
                if isinstance(vals, list):
                    return [str(x) for x in vals]
        raise ValueError(f"Unsupported track filter JSON format: {p}")
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_model_for_extraction(
    ckpt_path: str | Path,
    *,
    device: torch.device,
    use_ema: bool = True,
    strip_untrained_trajectory: bool = True,
) -> tuple[EncoderV2Base, dict[str, Any]]:
    """Load `EncoderV2Base` checkpoint (CPU first for TPU safety), apply EMA, and strip untrained trajectory."""
    ckpt = load_v2_checkpoint(
        ckpt_path,
        model=None,
        use_ema=bool(use_ema),
        restore_rng=False,
        map_location="cpu",
        with_teacher_heads=False,
    )
    model = ckpt["model"]
    assert isinstance(model, EncoderV2Base)
    model.eval()

    traj_untrained = bool(model.is_trajectory_delta_untrained())
    traj_stripped = False
    if strip_untrained_trajectory and traj_untrained:
        model.set_trajectory_delta_enabled(False)
        traj_stripped = True

    model = model.to(device)
    _sync_device(device)
    ema_info = ckpt.get("ema_load_info") or {}
    meta = {
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": sha256_file(ckpt_path),
        "arch_preset": str(getattr(model.cfg, "arch_version", "unknown")),
        "d_model": int(model.cfg.d_model),
        "n_layers": int(model.cfg.n_layers),
        "temporal_k": int(model.cfg.temporal_k),
        "with_acoustic_mrl_head": bool(model.cfg.with_acoustic_mrl_head),
        "cf_side_adapter": bool(getattr(model.cfg, "cf_side_adapter", False)),
        "use_ema": bool(use_ema),
        "ema_applied": bool(ema_info.get("loaded", False)),
        "strip_untrained_trajectory": bool(strip_untrained_trajectory),
        "trajectory_delta_was_untrained": traj_untrained,
        "trajectory_delta_stripped": traj_stripped,
        "ckpt_step": int(ckpt.get("step", 0)),
        "ckpt_stage": str(ckpt.get("stage", "")),
    }
    return model, meta


def extract_catalog_embeddings(
    frontend_cache_dirs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    ckpt_path: str | Path | None = None,
    model: EncoderV2Base | None = None,
    model_meta: dict[str, Any] | None = None,
    device: str | torch.device = "auto",
    batch_size: int = 128,
    use_ema: bool = True,
    strip_untrained_trajectory: bool = True,
    include_cf: bool = True,
    use_bf16: bool = True,
    use_compile: bool | None = None,
    compile_mode: str = "default",
    storage_format: str = "npy_dir",
    compress_npz: bool = False,
    track_ids_file: str | Path | None = None,
    max_tracks: int | None = None,
    log_every_batches: int = 50,
) -> dict[str, Any]:
    """Extract canonical `CatalogAudioStore`-compatible `float16` embeddings from staged `DiskFrontendMmapCache`(s)."""
    if storage_format not in ("npy_dir", "npz"):
        raise ValueError(f"storage_format must be 'npy_dir' or 'npz', got {storage_format!r}")
    if model is None and ckpt_path is None:
        raise ValueError("Must supply either ckpt_path or model")

    dev = resolve_torch_device(device) if isinstance(device, str) else torch.device(device)
    eff_bf16 = bool(use_bf16) and dev.type in ("cuda", "tpu", "xla", "cpu")
    if use_compile is None:
        eff_compile = dev.type in ("tpu", "cuda")
    else:
        eff_compile = bool(use_compile) and dev.type in ("tpu", "cuda")

    if model is None:
        assert ckpt_path is not None
        model, loaded_meta = _load_model_for_extraction(
            ckpt_path,
            device=dev,
            use_ema=use_ema,
            strip_untrained_trajectory=strip_untrained_trajectory,
        )
    else:
        model.eval()
        traj_untrained = bool(model.is_trajectory_delta_untrained())
        traj_stripped = False
        if strip_untrained_trajectory and traj_untrained:
            model.set_trajectory_delta_enabled(False)
            traj_stripped = True
        model = model.to(dev)
        _sync_device(dev)
        loaded_meta = {
            "ckpt_path": str(ckpt_path) if ckpt_path is not None else None,
            "ckpt_sha256": sha256_file(ckpt_path) if ckpt_path is not None and Path(ckpt_path).is_file() else None,
            "arch_preset": str(getattr(model.cfg, "arch_version", "unknown")),
            "d_model": int(model.cfg.d_model),
            "n_layers": int(model.cfg.n_layers),
            "temporal_k": int(model.cfg.temporal_k),
            "with_acoustic_mrl_head": bool(model.cfg.with_acoustic_mrl_head),
            "cf_side_adapter": bool(getattr(model.cfg, "cf_side_adapter", False)),
            "use_ema": bool(use_ema),
            "ema_applied": False,
            "strip_untrained_trajectory": bool(strip_untrained_trajectory),
            "trajectory_delta_was_untrained": traj_untrained,
            "trajectory_delta_stripped": traj_stripped,
            **(model_meta or {}),
        }

    readers: list[FrontendMmapReader] = [FrontendMmapReader(d) for d in frontend_cache_dirs]
    if not readers:
        raise ValueError("Must provide at least one --frontend-cache-dir")

    try:
        # Validate uniform frontend dimensions and quantization mode across staged caches
        n_channels = readers[0].n_channels
        n_frames = readers[0].n_frames
        aux_dim = readers[0].aux_dim
        use_u8 = readers[0].use_u8
        for r in readers[1:]:
            if (r.n_channels, r.n_frames, r.aux_dim, r.use_u8) != (n_channels, n_frames, aux_dim, use_u8):
                raise ValueError(
                    f"Incompatible DiskFrontendMmapCache {r.cache_dir}: "
                    f"({r.n_channels}, {r.n_frames}, {r.aux_dim}, u8={r.use_u8}) != "
                    f"({n_channels}, {n_frames}, {aux_dim}, u8={use_u8})"
                )

        # Build deduplicated track index across caches
        key_to_source: dict[str, tuple[int, int]] = {}
        ordered_keys: list[str] = []
        for r_idx, r in enumerate(readers):
            for k in r.keys:
                if k not in key_to_source:
                    key_to_source[k] = (r_idx, r.key_to_slot[k])
                    ordered_keys.append(k)

        if track_ids_file is not None:
            requested = _load_track_filter(track_ids_file)
            ordered_keys = [k for k in requested if k in key_to_source]
        if max_tracks is not None and int(max_tracks) > 0:
            ordered_keys = ordered_keys[: int(max_tracks)]

        n_total = len(ordered_keys)
        if n_total == 0:
            raise ValueError("Zero tracks selected for extraction")

        bsz = max(1, int(batch_size))
        temporal_k = int(model.cfg.temporal_k)
        has_mrl = bool(model.cfg.with_acoustic_mrl_head)
        has_clap2_l = bool(getattr(model.cfg, "use_clap2_l_head", False))
        amp_dev = amp_device_type(dev)

        head_specs: list[tuple[str, tuple[int, ...]]] = [
            ("stream_compact", (n_total, int(model.cfg.n_streams), temporal_k, int(model.cfg.compact_dim))),
            ("stem_active", (n_total, temporal_k, 4)),
            ("dynamics_16", (n_total, int(model.cfg.dynamics_dim))),
            ("trajectory", (n_total, int(model.cfg.trajectory_dim))),
            (
                "global_acoustic",
                (
                    n_total,
                    int(model.cfg.mulan_dim) + int(model.cfg.clap2_dim) + int(model.cfg.mert_dim),
                ),
            ),
        ]
        if has_mrl:
            head_specs.append(("acoustic_mrl_emb", (n_total, int(model.cfg.acoustic_mrl_dim))))
        if has_clap2_l:
            head_specs.append(("clap2_l_emb", (n_total, int(getattr(model.cfg, "clap2_l_dim", 960)))))
        if include_cf:
            head_specs.append(("cf_emb", (n_total, int(model.cfg.cf_dim))))

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Preallocate O(1)-RAM memmaps in output_dir (or temporary staging for npz)
        staging_dir = out_dir if storage_format == "npy_dir" else (out_dir / ".extract_staging_tmp")
        staging_dir.mkdir(parents=True, exist_ok=True)
        memmaps: dict[str, np.memmap] = {}
        tmp_files: list[Path] = []
        for hname, shape in head_specs:
            fp = staging_dir / f"{hname}.npy"
            tmp_files.append(fp)
            memmaps[hname] = np.lib.format.open_memmap(str(fp), mode="w+", dtype=np.float16, shape=shape)

        stats: dict[str, _RunningHeadStats] = {hname: _RunningHeadStats(hname) for hname, _ in head_specs}

        step_mod = _ExtractStepModule(
            model,
            use_u8=use_u8,
            include_cf=bool(include_cf),
            use_bf16=eff_bf16,
            amp_dev=amp_dev,
        ).eval()

        step_fn: nn.Module = step_mod
        compile_backend_used: str | None = None
        if eff_compile:
            if is_tpu_device(dev):
                compile_backend_used = "tpu"
                step_fn = torch.compile(step_mod, backend="tpu", dynamic=False)
            elif dev.type == "cuda":
                compile_backend_used = f"inductor:{compile_mode}"
                step_fn = torch.compile(step_mod, mode=str(compile_mode), dynamic=False)

        # Reusable host batch buffers for zero-recompilation fixed-shape batches
        if use_u8:
            feats_buf = np.empty((bsz, n_channels, n_frames), dtype=np.uint8)
            scales_buf = np.empty((bsz, n_channels, 2), dtype=np.float32)
        else:
            feats_buf = np.empty((bsz, n_channels, n_frames), dtype=np.float16)
            scales_buf = np.zeros((bsz, 1, 1), dtype=np.float32)
        aux_buf = np.empty((bsz, n_frames, aux_dim), dtype=np.float16)

        t_start = time.perf_counter()
        n_batches = (n_total + bsz - 1) // bsz
        try:
            with torch.inference_mode():
                for b_idx in range(n_batches):
                    start = b_idx * bsz
                    end = min(start + bsz, n_total)
                    valid_n = end - start

                    for i in range(valid_n):
                        r_idx, slot = key_to_source[ordered_keys[start + i]]
                        f_arr, s_arr, a_arr = readers[r_idx].read_slot_raw(slot)
                        feats_buf[i] = f_arr
                        aux_buf[i] = a_arr
                        if use_u8 and s_arr is not None:
                            scales_buf[i] = s_arr

                    # Pad tail batch with last valid row so XLA/TorchTPU compiles strictly ONCE
                    if valid_n < bsz:
                        feats_buf[valid_n:] = feats_buf[valid_n - 1]
                        aux_buf[valid_n:] = aux_buf[valid_n - 1]
                        if use_u8:
                            scales_buf[valid_n:] = scales_buf[valid_n - 1]

                    f_t = torch.from_numpy(feats_buf).to(device=dev, non_blocking=(dev.type == "cuda"))
                    s_t = torch.from_numpy(scales_buf).to(device=dev, non_blocking=(dev.type == "cuda"))
                    a_t = torch.from_numpy(aux_buf).to(device=dev, non_blocking=(dev.type == "cuda"))

                    outs = step_fn(f_t, s_t, a_t)
                    _sync_device(dev)

                    if len(outs) != len(head_specs):
                        raise RuntimeError(
                            f"Unexpected extractor head count: got {len(outs)}, expected {len(head_specs)}"
                        )

                    for (hname, _shape), tensor_out in zip(head_specs, outs):
                        arr_np = tensor_out[:valid_n].detach().to(device="cpu", dtype=torch.float16).numpy()
                        stats[hname].update(arr_np)
                        memmaps[hname][start:end] = arr_np

                    if log_every_batches > 0 and ((b_idx + 1) % log_every_batches == 0 or b_idx + 1 == n_batches):
                        elapsed = max(time.perf_counter() - t_start, 1e-6)
                        log.info(
                            "Extracted %d/%d tracks (%.1f%%) | %.1f tracks/s",
                            end,
                            n_total,
                            100.0 * end / n_total,
                            end / elapsed,
                        )

            for mm in memmaps.values():
                mm.flush()

            output_files: list[str] = []
            total_bytes = 0
            if storage_format == "npz":
                npz_path = out_dir / "catalog_embeddings.npz"
                tmp_npz = out_dir / "catalog_embeddings.tmp.npz"
                payload: dict[str, Any] = {hname: np.asarray(memmaps[hname]) for hname, _ in head_specs}
                payload["track_ids"] = np.asarray(ordered_keys)
                if compress_npz:
                    np.savez_compressed(tmp_npz, **payload)
                else:
                    np.savez(tmp_npz, **payload)
                tmp_npz.replace(npz_path)
                total_bytes = int(npz_path.stat().st_size)
                output_files = [npz_path.name]
                # Remove temporary staging memmaps
                for fp in tmp_files:
                    fp.unlink(missing_ok=True)
                try:
                    staging_dir.rmdir()
                except OSError:
                    pass
            else:
                for hname, _ in head_specs:
                    fp = out_dir / f"{hname}.npy"
                    total_bytes += int(fp.stat().st_size)
                    output_files.append(fp.name)
        except Exception:
            # Fail-closed cleanup: never leave corrupt partial files behind
            for fp in tmp_files:
                fp.unlink(missing_ok=True)
            raise

        wall_s = max(time.perf_counter() - t_start, 1e-6)
        hw_name = (
            torch.cuda.get_device_name(0)
            if dev.type == "cuda"
            else (tpu_hardware_info(dev)[0] if is_tpu_device(dev) or is_xla_device(dev) else "CPU")
        )
        manifest: dict[str, Any] = {
            "schema_version": "v2_catalog_embeddings_v1",
            "n_tracks": int(n_total),
            "storage_format": str(storage_format),
            "dtype": "float16",
            "output_files": output_files,
            "total_bytes": int(total_bytes),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "device": str(dev),
            "hardware": hw_name,
            "batch_size": int(bsz),
            "use_bf16": bool(eff_bf16),
            "compile_backend": compile_backend_used,
            "extract_wall_s": round(wall_s, 3),
            "tracks_per_sec": round(n_total / wall_s, 2),
            "zero_nonfinite_verified": True,
            "source_caches": [str(r.cache_dir) for r in readers],
            "head_order": [hname for hname, _ in head_specs],
            "global_acoustic_order": list(GLOBAL_ACOUSTIC_HEAD_ORDER),
            "head_shapes": {hname: list(shape) for hname, shape in head_specs},
            "norms_health_stats": {hname: stats[hname].summary() for hname, _ in head_specs},
            **loaded_meta,
            "track_ids": ordered_keys,
        }
        manifest_path = out_dir / "manifest.json"
        tmp_manifest = out_dir / "manifest.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp_manifest.replace(manifest_path)
        return manifest
    finally:
        for r in readers:
            r.close()


def push_embeddings_to_hf(
    output_dir: str | Path,
    *,
    hf_repo: str = "hisamiii/eigenrhythm-cache",
    hf_prefix: str = "wave4_v23_embeddings",
) -> str:
    """Upload extracted embedding table directory to HuggingFace dataset repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    prefix = str(hf_prefix).strip("/")
    api.upload_folder(
        folder_path=str(output_dir),
        path_in_repo=prefix,
        repo_id=str(hf_repo),
        repo_type="dataset",
    )
    return f"{hf_repo}/{prefix}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract canonical 141k v2.3-w4-wide catalog embeddings directly from DiskFrontendMmapCache."
    )
    p.add_argument("--ckpt", type=str, required=True, help="Path to EncoderV2Base checkpoint (.pt).")
    p.add_argument(
        "--frontend-cache-dir",
        action="append",
        required=True,
        help="Repeatable path to staged DiskFrontendMmapCache directory (containing frontend_meta.json).",
    )
    p.add_argument("--output-dir", type=str, required=True, help="Output directory for float16 embedding table + manifest.json.")
    p.add_argument("--device", type=str, default="auto", help="Device: auto, tpu, cuda, cpu.")
    p.add_argument("--batch-size", type=int, default=128, help="Fixed padded batch size (MXU-aligned 128 on V6E1).")
    p.add_argument("--use-ema", dest="use_ema", action="store_true", default=True)
    p.add_argument("--no-use-ema", dest="use_ema", action="store_false")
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
    p.add_argument("--include-cf", dest="include_cf", action="store_true", default=True)
    p.add_argument("--no-include-cf", dest="include_cf", action="store_false")
    p.add_argument("--bf16", dest="use_bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false")
    p.add_argument("--compile", dest="use_compile", action="store_true", default=None)
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--format", dest="storage_format", choices=("npy_dir", "npz"), default="npy_dir")
    p.add_argument("--compress-npz", action="store_true", default=False)
    p.add_argument("--track-ids-file", type=str, default=None, help="Optional JSON/JSONL/txt list selecting/ordering tracks.")
    p.add_argument("--max-tracks", type=int, default=None, help="Optional cap on extracted tracks (smoke runs).")
    p.add_argument("--log-every-batches", type=int, default=50)
    p.add_argument("--push-hf", action="store_true", default=False)
    p.add_argument("--hf-repo", type=str, default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-prefix", type=str, default="wave4_v23_embeddings")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    manifest = extract_catalog_embeddings(
        args.frontend_cache_dir,
        args.output_dir,
        ckpt_path=args.ckpt,
        device=args.device,
        batch_size=int(args.batch_size),
        use_ema=bool(args.use_ema),
        strip_untrained_trajectory=bool(args.strip_untrained_trajectory),
        include_cf=bool(args.include_cf),
        use_bf16=bool(args.use_bf16),
        use_compile=args.use_compile,
        compile_mode=str(args.compile_mode),
        storage_format=str(args.storage_format),
        compress_npz=bool(args.compress_npz),
        track_ids_file=args.track_ids_file,
        max_tracks=args.max_tracks,
        log_every_batches=int(args.log_every_batches),
    )
    if args.push_hf:
        hf_url = push_embeddings_to_hf(args.output_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix)
        manifest["hf_uploaded_to"] = hf_url
        (Path(args.output_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Print compact summary without dumping 141k track_ids to stdout
    summary = {k: v for k, v in manifest.items() if k != "track_ids"}
    summary["n_track_ids"] = len(manifest.get("track_ids", []))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
