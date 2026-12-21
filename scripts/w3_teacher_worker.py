#!/usr/bin/env python3
"""Wave 3 One-Time Multi-Teacher Extraction Worker (`#550`).

Extracts all 4 `#573` promoted teachers ONCE over the exact zero-leakage union of:
  - `#576` clean `wave3_pack` (`102,271` kept tracks via `wave3_audio_clean_mask.json`)
  - `#577` `wave3_vocal_boost` (`9,462` tracks via `wave3_vocal_boost_manifest.jsonl`)
with hardened NFKD + ligature + space-collapsed (`strict_collapsed=True`) eval blocklist filtering
and a fail-closed startup zero-leakage gate (`0` overlaps allowed across exact, NFKD, collapsed,
MBID, Deezer ID, and iTunes ID).

Promoted `#573` teacher ensemble:
  1. `m-a-p/MERT-v2-30s` (24 kHz mono, raw unstandardized float32) -> 24 layers -> `EP/ALF` (`1024-d`)
     + 3 depth-group means (`3 x 1024-d`).
  2. `laion/clap2-large-audioxl-s1B` (32 kHz mono, `-16 dBFS` C1 soft-clip) -> mid-layers `[7,8,9,10]`
     hooks -> `EP/ALF` (`1024-d`).
  3. `OpenMuQ/MuQ-MuLan-large` (24 kHz mono, 2x overlapping 10s windows) -> `512-d`.
  4. `htdemucs_ft` (44.1 kHz stereo -> 4 stems `drums, bass, other, vocals` -> 24 kHz mono) +
     `compute_chunk_dynamics` on `torch.Tensor` BEFORE RMS-norm (`dynamics[:, 8] == mix_db`!) +
     `stem_active (K=6, 4)` + `mtg-upf/omar-rq-multifeature-25hz-fsq` (`(24, B, T, 1024)` layer-first
     layout!) -> factorized compact `omar_mix_k (K=6, 1024)`, `omar_mix_g (G=3, 1024)`, and
     `omar_stems (4, 1024)`.

Streams each downloaded audio `.tar` shard ONCE in sequential order and immediately evicts
temporary `.tar` files once all their tracks are extracted. Auto-downloads missing manifests,
clean masks, and blocklists from `hisamiii/eigenrhythm-cache` when absent locally, and saves
resume-safe compact `fp16` shards + per-head failure masks to `wave3_v2_teachers/`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os
import re
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.harvest.leakage_gate import (  # noqa: E402
    ZeroLeakageViolationError as ZeroLeakageViolationError,
    _extract_platform_artist_id as _extract_platform_artist_id,
    _extract_platform_track_id as _extract_platform_track_id,
    _extract_row_artist_candidates as _extract_row_artist_candidates,
    _row_blocklist_reason as _row_blocklist_reason,
    assert_zero_eval_overlap as assert_zero_eval_overlap,
    collapse_artist_text as collapse_artist_text,
    load_blocklist_sets as load_blocklist_sets,
    normalize_text_nfkd as normalize_text_nfkd,
)

log = logging.getLogger("w3_teacher_worker")

HF_CACHE_REPO_DEFAULT = "hisamiii/eigenrhythm-cache"
HF_TEACHER_PREFIX_DEFAULT = "wave3_v2_teachers"
HF_WAVE4_TEACHER_PREFIX_DEFAULT = "wave4_v2_teachers"
TEACHER_SCHEMA_VERSION = "w3_v2_teachers_fp16_v1"


def resolve_teacher_out_prefix(
    hf_out_prefix: str | None,
    *,
    single_manifest_jsonl: str | None = None,
) -> str:
    """Resolve default `hf_out_prefix` and fail closed if single-pack mode targets `wave3_v2_teachers`."""
    raw = (hf_out_prefix or "").strip().strip("/")
    if single_manifest_jsonl:
        if not raw:
            return HF_WAVE4_TEACHER_PREFIX_DEFAULT
        norm = raw.lower()
        w3 = HF_TEACHER_PREFIX_DEFAULT.lower()
        if norm == w3 or norm.startswith(f"{w3}/"):
            raise ValueError(
                f"Namespace isolation violation: single-pack extraction ({single_manifest_jsonl!r}) "
                f"cannot write to {hf_out_prefix!r} (reserved for Wave-3 multi-pack); "
                f"use {HF_WAVE4_TEACHER_PREFIX_DEFAULT!r} or another dedicated prefix."
            )
        return raw
    return raw or HF_TEACHER_PREFIX_DEFAULT

MERT_V2_MODEL_ID = "m-a-p/MERT-v2-30s"
CLAP2_MODEL_ID = "laion/clap2-large-audioxl-s1B"
CLAP2_MID_LAYERS: tuple[int, ...] = (7, 8, 9, 10)
MULAN_MODEL_ID = "OpenMuQ/MuQ-MuLan-large"
OMAR_MODEL_ID = "mtg-upf/omar-rq-multifeature-25hz-fsq"
DEMUCS_MODEL_ID = "htdemucs_ft"
STEM_NAMES: tuple[str, ...] = ("drums", "bass", "other", "vocals")
TEMPORAL_K = 6
OMAR_GROUPS: tuple[tuple[int, int], ...] = ((0, 7), (8, 15), (16, 23))
MERT_GROUPS: tuple[tuple[int, int], ...] = ((0, 7), (8, 15), (16, 23))


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_single_pack_manifest(
    manifest_jsonl: str | Path,
    *,
    pack_name: str = "wave4_expansion",
    hf_audio_prefix: str = "wave4_expansion/audio_shards",
    filter_blocklist_paths: list[str | Path] | None = None,
    strict_collapsed: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact deterministic manifest for a standalone audio pack (e.g., Wave-4 expansion)."""
    man_p = Path(manifest_jsonl)
    raw_rows = _iter_jsonl(man_p)
    bl = load_blocklist_sets(list(filter_blocklist_paths)) if filter_blocklist_paths else None
    audio_pref = str(hf_audio_prefix).strip("/")

    union: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    seen_tids: set[str] = set()
    n_dup_skipped = 0
    n_blocklist_filtered = 0

    for row in raw_rows:
        stem = str(row["stem"])
        tid = str(row["track_id"])
        if stem in seen_stems or tid in seen_tids:
            n_dup_skipped += 1
            continue
        if bl is not None and _row_blocklist_reason(row, bl, strict_collapsed=strict_collapsed) is not None:
            n_blocklist_filtered += 1
            continue
        seen_stems.add(stem)
        seen_tids.add(tid)
        item = dict(row)
        item["pack"] = str(pack_name)
        item["hf_shard_path"] = f"{audio_pref}/{row['shard']}"
        union.append(item)

    union.sort(key=lambda r: (r["pack"], str(r["shard"]), str(r["stem"])))
    summary = {
        "pack_name": str(pack_name),
        "n_raw": len(raw_rows),
        "n_kept": len(union),
        "n_dups_skipped": n_dup_skipped,
        "n_blocklist_filtered": n_blocklist_filtered,
        "strict_collapsed": bool(strict_collapsed),
        "n_union_total": len(union),
    }
    return union, summary


def build_wave3_union_manifest(
    wave3_pack_manifest: str | Path,
    audio_clean_mask_json: str | Path,
    vocal_boost_manifest: str | Path,
    *,
    filter_blocklist_paths: list[str | Path] | None = None,
    strict_collapsed: bool = True,
    extra_pack_manifests: list[tuple[str, str | Path, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact deterministic union of `#576` clean `wave3_pack` + `#577` `wave3_vocal_boost`
    (+ optional Wave-4 expansion packs via `extra_pack_manifests`).

    Defaults to `strict_collapsed=True` when `filter_blocklist_paths` is supplied so all
    space-collapsed eval artist overlaps (`50footwave`, `terminal 11`, `cromagnon`, `_ghost`, etc.)
    are strictly excluded from the training union.
    """
    pack_p = Path(wave3_pack_manifest)
    mask_p = Path(audio_clean_mask_json)
    vb_p = Path(vocal_boost_manifest)

    mask_doc = json.loads(mask_p.read_text(encoding="utf-8"))
    keep_stems = set(mask_doc.get("keep_stems", []))
    keep_tids = set(mask_doc.get("keep_track_ids", []))
    if not keep_stems and not keep_tids:
        raise ValueError(f"audio_clean_mask {mask_p} contains neither keep_stems nor keep_track_ids")

    raw_pack = _iter_jsonl(pack_p)
    raw_vb = _iter_jsonl(vb_p)
    bl = load_blocklist_sets(list(filter_blocklist_paths)) if filter_blocklist_paths else None

    union: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    seen_tids: set[str] = set()
    seen_artist_titles: set[tuple[str, str]] = set()
    n_pack_kept = 0
    n_pack_masked = 0
    n_vb_kept = 0
    n_dup_skipped = 0
    n_artist_title_dup_skipped = 0
    n_blocklist_filtered = 0
    n_extra_raw = 0
    n_extra_kept = 0

    def _norm_at_pair(row: dict[str, Any]) -> tuple[str, str] | None:
        na = str(row.get("norm_artist") or "").strip().lower()
        nt = str(row.get("norm_title") or "").strip().lower()
        if na and nt:
            return (na, nt)
        return None

    for row in raw_pack:
        stem = str(row["stem"])
        tid = str(row["track_id"])
        in_mask = (stem in keep_stems) if keep_stems else (tid in keep_tids)
        if not in_mask:
            n_pack_masked += 1
            continue
        if stem in seen_stems or tid in seen_tids:
            n_dup_skipped += 1
            continue
        if bl is not None and _row_blocklist_reason(row, bl, strict_collapsed=strict_collapsed) is not None:
            n_blocklist_filtered += 1
            continue
        seen_stems.add(stem)
        seen_tids.add(tid)
        at = _norm_at_pair(row)
        if at is not None:
            seen_artist_titles.add(at)
        item = dict(row)
        item["pack"] = "wave3_pack"
        item["hf_shard_path"] = f"wave3_pack/audio_shards/{row['shard']}"
        union.append(item)
        n_pack_kept += 1

    for row in raw_vb:
        stem = str(row["stem"])
        tid = str(row["track_id"])
        if stem in seen_stems or tid in seen_tids:
            n_dup_skipped += 1
            continue
        if bl is not None and _row_blocklist_reason(row, bl, strict_collapsed=strict_collapsed) is not None:
            n_blocklist_filtered += 1
            continue
        seen_stems.add(stem)
        seen_tids.add(tid)
        at = _norm_at_pair(row)
        if at is not None:
            seen_artist_titles.add(at)
        item = dict(row)
        item["pack"] = "wave3_vocal_boost"
        item["hf_shard_path"] = f"wave3_vocal_boost/audio_shards/{row['shard']}"
        union.append(item)
        n_vb_kept += 1

    for extra_pack_name, extra_manifest_p, extra_audio_prefix in (extra_pack_manifests or []):
        raw_extra = _iter_jsonl(Path(extra_manifest_p))
        n_extra_raw += len(raw_extra)
        audio_pref = str(extra_audio_prefix).strip("/")
        for row in raw_extra:
            stem = str(row["stem"])
            tid = str(row["track_id"])
            if stem in seen_stems or tid in seen_tids:
                n_dup_skipped += 1
                continue
            at = _norm_at_pair(row)
            if at is not None and at in seen_artist_titles:
                n_artist_title_dup_skipped += 1
                continue
            if bl is not None and _row_blocklist_reason(row, bl, strict_collapsed=strict_collapsed) is not None:
                n_blocklist_filtered += 1
                continue
            seen_stems.add(stem)
            seen_tids.add(tid)
            if at is not None:
                seen_artist_titles.add(at)
            item = dict(row)
            item["pack"] = str(extra_pack_name)
            item["hf_shard_path"] = f"{audio_pref}/{row['shard']}"
            union.append(item)
            n_extra_kept += 1

    # Deterministic shard-grouped ordering for single-pass sequential tar streaming
    union.sort(key=lambda r: (r["pack"], str(r["shard"]), str(r["stem"])))

    summary = {
        "n_wave3_pack_raw": len(raw_pack),
        "n_wave3_pack_kept": n_pack_kept,
        "n_wave3_pack_masked_out": n_pack_masked,
        "n_vocal_boost_raw": len(raw_vb),
        "n_vocal_boost_kept": n_vb_kept,
        "n_extra_packs_raw": n_extra_raw,
        "n_extra_packs_kept": n_extra_kept,
        "n_cross_pack_dups_skipped": n_dup_skipped,
        "n_artist_title_dups_skipped": n_artist_title_dup_skipped,
        "n_blocklist_filtered": n_blocklist_filtered,
        "strict_collapsed": bool(strict_collapsed),
        "n_union_total": len(union),
    }
    return union, summary


def ensure_local_metadata_file(
    local_or_hf_path: str | Path,
    *,
    hf_repo: str = HF_CACHE_REPO_DEFAULT,
    hf_filename: str | None = None,
    cache_dir: str | Path = "/content/w3_meta_cache",
    download_fn: Any | None = None,
) -> Path:
    """Return local path if present; otherwise auto-download from HF cache repo (fail-closed)."""
    p = Path(local_or_hf_path)
    if p.is_file():
        return p
    remote_name = hf_filename or str(local_or_hf_path).lstrip("/")
    if download_fn is not None:
        dl = download_fn(repo_id=hf_repo, repo_type="dataset", filename=remote_name, local_dir=str(cache_dir))
        out = Path(dl)
    else:
        from huggingface_hub import hf_hub_download

        dl = hf_hub_download(
            repo_id=hf_repo,
            repo_type="dataset",
            filename=remote_name,
            local_dir=str(cache_dir),
        )
        out = Path(dl)
    if not out.is_file():
        raise FileNotFoundError(f"Failed to resolve metadata file {remote_name!r} from {hf_repo!r}")
    return out


# ---------------------------------------------------------------------------
# 2. Deterministic EP/ALF Pooling, Per-Head Quality Masks & Train-Only Whitening
# ---------------------------------------------------------------------------


def apply_ep_alf_frozen_np(hs: np.ndarray, n_segments: int = TEMPORAL_K) -> np.ndarray:
    """Exact `#573` Wave 2B A07 deterministic `EP/ALF` pooling on `(N, L, T, D)` -> `(N, D)` fp32."""
    x = np.asarray(hs, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"Expected 4D (N, L, T, D) hidden states, got shape {x.shape}")
    _N, L, T, _D = x.shape

    tok_norm = np.linalg.norm(x, axis=-1, keepdims=True)
    x_n = x / np.maximum(tok_norm, 1e-6)

    layer_mean = x_n.mean(axis=2, keepdims=True)
    dev = np.linalg.norm(x_n - layer_mean, axis=-1)
    if L > 1:
        dev_m = dev.mean(axis=1, keepdims=True)
        dev_s = np.maximum(dev.std(axis=1, keepdims=True), 1e-6)
        z_l = np.clip((dev - dev_m) / dev_s, -4.0, 4.0)
        z_l = z_l - z_l.max(axis=1, keepdims=True)
        w_l = np.exp(z_l)
        w_l = w_l / np.maximum(w_l.sum(axis=1, keepdims=True), 1e-8)
        fused = (x_n * w_l[..., None]).sum(axis=1)
    else:
        fused = x_n[:, 0]

    k = max(1, min(int(n_segments), T))
    segs = np.array_split(fused, k, axis=1)
    seg_vecs: list[np.ndarray] = []
    for seg in segs:
        ts = seg.shape[1]
        if ts == 1:
            seg_vecs.append(seg[:, 0, :])
            continue
        sm = seg.mean(axis=1, keepdims=True)
        sd = np.linalg.norm(seg - sm, axis=-1)
        sd_m = sd.mean(axis=1, keepdims=True)
        sd_s = np.maximum(sd.std(axis=1, keepdims=True), 1e-6)
        z_t = np.clip((sd - sd_m) / sd_s, -4.0, 4.0)
        z_t = z_t - z_t.max(axis=1, keepdims=True)
        w_t = np.exp(z_t)
        w_t = w_t / np.maximum(w_t.sum(axis=1, keepdims=True), 1e-8)
        seg_vecs.append((seg * w_t[..., None]).sum(axis=1))

    pooled = np.mean(np.stack(seg_vecs, axis=1), axis=1)
    p_norm = np.linalg.norm(pooled, axis=-1, keepdims=True)
    return (pooled / np.maximum(p_norm, 1e-6)).astype(np.float32)


def apply_ep_alf_frozen_torch(hs: Any, n_segments: int = TEMPORAL_K) -> Any:
    """Exact GPU/Torch `#573` Wave 2B A07 deterministic `EP/ALF` pooling (zero huge CPU transfer).

    Accepts either a 4D `(N, L, T, D)` tensor or a sequence of `L` 3D `(N, T, D)` tensors.
    Computes layer weights in a low-VRAM two-pass loop without allocating a giant `(N, 24, T, D)` fp32 copy.
    """
    import torch

    if isinstance(hs, torch.Tensor):
        if hs.ndim != 4:
            raise ValueError(f"Expected 4D (N, L, T, D) hidden states, got shape {tuple(hs.shape)}")
        layers = [hs[:, i] for i in range(hs.shape[1])]
    else:
        layers = list(hs)
        if not layers or layers[0].ndim != 3:
            raise ValueError("Expected non-empty sequence of 3D (N, T, D) hidden state tensors")

    L = len(layers)
    N, T, D = layers[0].shape
    device = layers[0].device

    if L > 1:
        devs = []
        for h in layers:
            xf = h.float()
            xn = xf / torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp_min(1e-6)
            lm = xn.mean(dim=1, keepdim=True)
            devs.append(torch.linalg.vector_norm(xn - lm, dim=-1))
        dev = torch.stack(devs, dim=1)  # (N, L, T)
        dev_m = dev.mean(dim=1, keepdim=True)
        dev_s = dev.std(dim=1, correction=0, keepdim=True).clamp_min(1e-6)
        z_l = ((dev - dev_m) / dev_s).clamp(-4.0, 4.0)
        w_l = torch.softmax(z_l, dim=1)

        fused = torch.zeros((N, T, D), device=device, dtype=torch.float32)
        for i, h in enumerate(layers):
            xf = h.float()
            xn = xf / torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp_min(1e-6)
            fused.addcmul_(xn, w_l[:, i, :].unsqueeze(-1))
    else:
        xf = layers[0].float()
        fused = xf / torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp_min(1e-6)

    k = max(1, min(int(n_segments), T))
    segs = torch.tensor_split(fused, k, dim=1)
    seg_vecs = []
    for seg in segs:
        ts = seg.shape[1]
        if ts == 1:
            seg_vecs.append(seg[:, 0, :])
            continue
        sm = seg.mean(dim=1, keepdim=True)
        sd = torch.linalg.vector_norm(seg - sm, dim=-1)
        sd_m = sd.mean(dim=1, keepdim=True)
        sd_s = sd.std(dim=1, correction=0, keepdim=True).clamp_min(1e-6)
        z_t = ((sd - sd_m) / sd_s).clamp(-4.0, 4.0)
        w_t = torch.softmax(z_t, dim=1)
        seg_vecs.append((seg * w_t.unsqueeze(-1)).sum(dim=1))

    pooled = torch.stack(seg_vecs, dim=1).mean(dim=1)
    return pooled / torch.linalg.vector_norm(pooled, dim=-1, keepdim=True).clamp_min(1e-6)


def _detect_clap_prefix_and_grid(clap_model: Any) -> tuple[int, int | None]:
    """Detect CLAP2-L / NaFlexViT prefix register/class token count and frequency patch grid dim.

    Inspects the audio vision-transformer (`audio.encoder.vit`, `audio.trunk`, `audio`, and any
    attached config dicts) so register tokens (`reg_tokens=1`) are stripped before EP/ALF softmax
    and 2D `(freq x time)` patch grids can be pooled over frequency before temporal segmentation.
    """
    n_prefix: int | None = None
    n_freq_patches: int | None = None

    candidates: list[Any] = []
    for attr_path in ("audio.encoder.vit", "audio.encoder", "audio.trunk", "audio", ""):
        cur: Any = clap_model
        ok = True
        if attr_path:
            for part in attr_path.split("."):
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    ok = False
                    break
        if ok and cur is not None:
            candidates.append(cur)

    for obj in candidates:
        if n_prefix is None:
            npt = getattr(obj, "num_prefix_tokens", None)
            if isinstance(npt, int) and npt >= 0:
                n_prefix = int(npt)
            else:
                n_reg = getattr(obj, "num_reg_tokens", None)
                if n_reg is None:
                    n_reg = getattr(obj, "reg_tokens", None)
                has_cls = bool(getattr(obj, "has_class_token", False) or getattr(obj, "cls_token", None) is not None)
                if isinstance(n_reg, int) and n_reg >= 0:
                    n_prefix = (1 if has_cls else 0) + int(n_reg)
                elif getattr(obj, "reg_token", None) is not None:
                    rt = getattr(obj, "reg_token")
                    rt_n = int(rt.shape[1]) if hasattr(rt, "shape") and len(rt.shape) >= 2 else 1
                    n_prefix = (1 if has_cls else 0) + rt_n
        # Inspect config dicts / objects for mel_bins, patch_freq, and naflexvit_cfg.reg_tokens
        for cfg_attr in ("config", "cfg", "audio_cfg", "naflexvit_cfg"):
            cfg_obj = getattr(obj, cfg_attr, None)
            if cfg_obj is None:
                continue
            cfg_d = cfg_obj if isinstance(cfg_obj, dict) else getattr(cfg_obj, "__dict__", {})
            if not isinstance(cfg_d, dict):
                continue
            nv_cfg = cfg_d.get("naflexvit_cfg")
            if isinstance(nv_cfg, dict) and n_prefix is None:
                rt_v = nv_cfg.get("reg_tokens")
                if isinstance(rt_v, int) and rt_v >= 0:
                    n_prefix = int(rt_v) + (1 if nv_cfg.get("class_token", False) else 0)
            if n_prefix is None and isinstance(cfg_d.get("reg_tokens"), int):
                n_prefix = int(cfg_d["reg_tokens"]) + (1 if cfg_d.get("class_token", False) else 0)
            if n_freq_patches is None:
                mb = cfg_d.get("mel_bins")
                pf = cfg_d.get("patch_freq")
                if isinstance(mb, int) and isinstance(pf, int) and mb > 0 and pf > 0 and mb % pf == 0:
                    n_freq_patches = mb // pf
        if n_freq_patches is None:
            mb = getattr(obj, "mel_bins", None)
            pf = getattr(obj, "patch_freq", None)
            if isinstance(mb, int) and isinstance(pf, int) and mb > 0 and pf > 0 and mb % pf == 0:
                n_freq_patches = mb // pf

    return (int(n_prefix) if n_prefix is not None else 0), n_freq_patches


def _prepare_clap_tokens_for_ep_alf(
    c_states: list[Any],
    *,
    n_prefix_tokens: int = 0,
    n_freq_patches: int | None = None,
    patch_coords: Any | None = None,
    patch_valid: Any | None = None,
    grid_layout: str = "freq_major",
) -> list[Any]:
    """Strip register/prefix tokens and pool 2D `(freq x time)` patches into clean 1D temporal tokens.

    Prevents NaFlexViT `reg_tokens=1` outlier activations from hijacking EP/ALF deviation softmax,
    and ensures temporal segmentation splits along time (after frequency pooling) rather than across
    flattened 2D frequency stripes.
    """
    import torch

    out_states: list[Any] = []
    for t in c_states:
        if t.ndim != 3:
            out_states.append(t)
            continue
        N, T_raw, D = t.shape

        # 1. Strip prefix/register tokens (explicit count, or align to patch_valid length if longer)
        strip_n = max(0, int(n_prefix_tokens))
        if patch_valid is not None and patch_valid.ndim == 2 and T_raw > int(patch_valid.shape[1]):
            strip_n = max(strip_n, T_raw - int(patch_valid.shape[1]))
        if strip_n > 0 and T_raw > strip_n:
            t = t[:, strip_n:, :]
        T_p = int(t.shape[1])

        # 2. Pool frequency axis before temporal EP/ALF segmentation when 2D grid info is available
        if (
            patch_coords is not None
            and patch_coords.ndim == 3
            and patch_coords.shape[0] == N
            and patch_coords.shape[1] == T_p
            and patch_coords.shape[2] >= 2
        ):
            # NaFlexViT patch_coord: (N, T_p, 2) with (freq_idx, time_idx)
            coords = patch_coords.to(device=t.device, dtype=torch.long)
            t_idx = coords[:, :, 1].clamp_min(0)
            valid_m = (
                patch_valid.to(device=t.device, dtype=torch.bool)
                if (patch_valid is not None and patch_valid.shape[:2] == (N, T_p))
                else torch.ones((N, T_p), device=t.device, dtype=torch.bool)
            )
            max_t = int(t_idx[valid_m].max().item()) + 1 if bool(valid_m.any().item()) else 1
            acc = torch.zeros((N, max_t, D), device=t.device, dtype=torch.float32)
            cnt = torch.zeros((N, max_t, 1), device=t.device, dtype=torch.float32)
            wf = valid_m.float().unsqueeze(-1)
            acc.scatter_add_(1, t_idx.unsqueeze(-1).expand(-1, -1, D), t.float() * wf)
            cnt.scatter_add_(1, t_idx.unsqueeze(-1), wf)
            t = (acc / cnt.clamp_min(1.0)).to(dtype=t.dtype)
        elif (
            n_freq_patches is not None
            and int(n_freq_patches) > 1
            and T_p >= int(n_freq_patches)
            and T_p % int(n_freq_patches) == 0
        ):
            nf = int(n_freq_patches)
            nt = T_p // nf
            if grid_layout == "time_major":
                t = t.reshape(N, nt, nf, D).mean(dim=2)
            else:
                # Default row-major 2D ViT patchify: (H=freq, W=time)
                t = t.reshape(N, nf, nt, D).mean(dim=1)
        elif patch_valid is not None and patch_valid.shape[:2] == (N, T_p):
            t = t * patch_valid.to(device=t.device, dtype=t.dtype).unsqueeze(-1)

        out_states.append(t)
    return out_states


class TeacherWhitener:
    """Zero-leakage training-split-only centering + PC1 drop whitener for `OMAR-RQ` & `MERT` targets.

    Removes anisotropic cone bias (global mean + dominant PC1 loudness/hubness axis) strictly fit
    on training-split valid vectors only, then L2-renormalizes. Supports `per_slot=True` (Wave 4)
    for independent per-group / per-stem whitening while preserving `v2.1` checkpoint compatibility.
    """

    def __init__(self, drop_pc1: bool = True, *, per_slot: bool = False):
        self.drop_pc1 = bool(drop_pc1)
        self.per_slot = bool(per_slot)
        self.stats: dict[str, dict[str, np.ndarray]] = {}

    def _fit_1d_vectors(
        self,
        flat: np.ndarray,
        fin: np.ndarray,
        prefix_shape: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        D = int(flat.shape[-1])
        valid_idx = np.nonzero(fin)[0]
        if valid_idx.size < 4:
            return np.zeros((D,), dtype=np.float32), np.zeros((D,), dtype=np.float32)
        valid_x = flat[valid_idx]
        mu = valid_x.mean(axis=0, dtype=np.float64).astype(np.float32)
        xc = (valid_x - mu).astype(np.float32)
        pc1 = np.zeros((D,), dtype=np.float32)
        if self.drop_pc1:
            # Top right singular vector via thin SVD on deterministic stratified <= 16k subsample (zero stride aliasing)
            max_sub = 16_384
            if xc.shape[0] <= max_sub:
                sub = xc
            else:
                rng = np.random.default_rng(0)
                n_slots = int(np.prod(prefix_shape[1:])) if len(prefix_shape) > 1 else 1
                if n_slots <= 1 or n_slots > max_sub:
                    pos = rng.choice(xc.shape[0], size=max_sub, replace=False)
                else:
                    slots = valid_idx % n_slots
                    buckets = [np.nonzero(slots == s)[0] for s in range(n_slots)]
                    non_empty = [b for b in buckets if b.size > 0]
                    if len(non_empty) <= 1:
                        pos = rng.choice(xc.shape[0], size=max_sub, replace=False)
                    else:
                        sizes = np.array([b.size for b in non_empty], dtype=np.int64)
                        raw_q = sizes * (float(max_sub) / float(xc.shape[0]))
                        quotas = np.minimum(np.floor(raw_q).astype(np.int64), sizes)
                        rem = int(max_sub - int(quotas.sum()))
                        if rem > 0:
                            order = np.argsort(-(raw_q - quotas), kind="mergesort")
                            for bi in order:
                                if rem <= 0:
                                    break
                                if quotas[bi] < sizes[bi]:
                                    quotas[bi] += 1
                                    rem -= 1
                        parts = [
                            b if int(q) >= b.size else rng.choice(b, size=int(q), replace=False)
                            for b, q in zip(non_empty, quotas)
                            if int(q) > 0
                        ]
                        pos = np.concatenate(parts, axis=0)
                pos.sort()
                sub = xc[pos]
            _u, _s, vt = np.linalg.svd(sub, full_matrices=False)
            pc1 = vt[0].astype(np.float32)
            pc1_n = float(np.linalg.norm(pc1))
            if pc1_n > 1e-8:
                pc1 = pc1 / pc1_n
        return mu, pc1

    def fit_key(self, key: str, train_vecs: np.ndarray, valid_mask: np.ndarray | None = None) -> None:
        x = np.asarray(train_vecs, dtype=np.float32)
        D = int(x.shape[-1])
        prefix_shape = x.shape[:-1]
        if self.per_slot and x.ndim >= 3:
            slot_shape = x.shape[1:-1]
            N = int(x.shape[0])
            S = int(np.prod(slot_shape))
            xs = x.reshape(N, S, D)
            vm_s = (
                np.broadcast_to(np.asarray(valid_mask, dtype=bool), prefix_shape).reshape(N, S)
                if valid_mask is not None
                else None
            )
            mus = np.zeros((S, D), dtype=np.float32)
            pc1s = np.zeros((S, D), dtype=np.float32)
            for s_i in range(S):
                flat_s = xs[:, s_i, :]
                fin_s = np.all(np.isfinite(flat_s), axis=1) & (
                    np.linalg.norm(np.where(np.isfinite(flat_s), flat_s, 0.0), axis=1) > 1e-6
                )
                if vm_s is not None:
                    fin_s = fin_s & vm_s[:, s_i]
                mus[s_i], pc1s[s_i] = self._fit_1d_vectors(flat_s, fin_s, (N,))
            self.stats[key] = {
                "mean": mus.reshape(*slot_shape, D),
                "pc1": pc1s.reshape(*slot_shape, D),
            }
            return

        flat = x.reshape(-1, D)
        fin = np.all(np.isfinite(flat), axis=1) & (np.linalg.norm(np.where(np.isfinite(flat), flat, 0.0), axis=1) > 1e-6)
        if valid_mask is not None:
            vm = np.broadcast_to(np.asarray(valid_mask, dtype=bool), prefix_shape).reshape(-1)
            fin = fin & vm
        mu, pc1 = self._fit_1d_vectors(flat, fin, prefix_shape)
        self.stats[key] = {"mean": mu, "pc1": pc1}

    def transform_key(self, key: str, vecs: np.ndarray) -> np.ndarray:
        if key not in self.stats:
            raise KeyError(f"TeacherWhitener has not been fit on key {key!r}")
        x = np.asarray(vecs, dtype=np.float32)
        mu = self.stats[key]["mean"]
        pc1 = self.stats[key]["pc1"]
        fin = np.all(np.isfinite(x), axis=-1, keepdims=True)
        safe = np.where(np.isfinite(x), x, 0.0)
        orig_nz = np.linalg.norm(safe, axis=-1, keepdims=True) > 1e-6
        y = safe - mu
        if self.drop_pc1:
            pc1_norms = np.linalg.norm(pc1, axis=-1, keepdims=True)
            if float(np.max(pc1_norms)) > 1e-6:
                proj = np.sum(y * pc1, axis=-1, keepdims=True) * pc1
                y = y - proj
        norms = np.linalg.norm(y, axis=-1, keepdims=True)
        y = y / np.maximum(norms, 1e-6)
        return np.where(fin & orig_nz, y, 0.0).astype(np.float32)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        if self.per_slot:
            payload["__meta_per_slot"] = np.asarray(1, dtype=np.int64)
        for k, d in self.stats.items():
            payload[f"{k}__mean"] = d["mean"]
            payload[f"{k}__pc1"] = d["pc1"]
        np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path, *, drop_pc1: bool = True) -> TeacherWhitener:
        with np.load(Path(path), allow_pickle=False) as z:
            per_slot = bool(int(z["__meta_per_slot"].item())) if "__meta_per_slot" in z.files else False
            w = cls(drop_pc1=drop_pc1, per_slot=per_slot)
            keys = sorted({f.rsplit("__", 1)[0] for f in z.files if "__" in f and not f.startswith("__meta_")})
            for k in keys:
                w.stats[k] = {"mean": z[f"{k}__mean"].astype(np.float32), "pc1": z[f"{k}__pc1"].astype(np.float32)}
        return w


def _embedding_validity_mask(
    arr: np.ndarray,
    *,
    min_norm: float = 1e-4,
    max_norm: float = 500.0,
    hubness_cos_thresh: float = 0.985,
    base_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(valid_mask, hubness_outlier_mask)` for `(N, ..., D)` embedding array.

    When `base_mask` (e.g. `dsp_ok`) is provided, invalid rows are excluded BEFORE computing the
    hubness centroid, median, and MAD so failed/corrupt tracks never pollute MAD statistics.
    """
    x = np.asarray(arr, dtype=np.float32)
    N = x.shape[0]
    flat = x.reshape(N, -1)
    finite = np.all(np.isfinite(flat), axis=1)

    vec = x if x.ndim == 2 else x.reshape(N, -1, x.shape[-1]).mean(axis=1)
    vec_safe = np.where(np.isfinite(vec), vec, 0.0)
    norms = np.linalg.norm(vec_safe, axis=-1)
    norm_ok = (norms > float(min_norm)) & (norms <= float(max_norm))
    ok = finite & norm_ok
    if base_mask is not None:
        ok = ok & np.asarray(base_mask, dtype=bool).reshape(N)

    hub_outlier = np.zeros(N, dtype=bool)
    valid_idx = np.flatnonzero(ok)
    if len(valid_idx) >= 16:
        vn = vec_safe[valid_idx] / np.maximum(norms[valid_idx, None], 1e-8)
        centroid = vn.mean(axis=0, keepdims=True)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-6:
            c_unit = centroid / c_norm
            cos_c = (vn @ c_unit.T).reshape(-1)
            med = float(np.median(cos_c))
            mad = float(np.median(np.abs(cos_c - med))) + 1e-6
            flagged = (cos_c >= float(hubness_cos_thresh)) & ((cos_c - med) / (1.4826 * mad) > 5.0)
            hub_outlier[valid_idx[flagged]] = True
            ok = ok & (~hub_outlier)

    return ok, hub_outlier


def compute_teacher_quality_masks(
    shard_arrays: dict[str, np.ndarray],
    *,
    dsp_ok: np.ndarray | None = None,
    stem_active_thresh: float = 0.10,
    hubness_cos_thresh: float = 0.985,
) -> dict[str, np.ndarray]:
    """Compute per-head validity, outlier, and non-vocal stem failure masks for a shard."""
    ref_key = next(k for k in ("mulan", "clap2_mid", "mert_ep_alf", "omar_mix_k") if k in shard_arrays)
    N = int(shard_arrays[ref_key].shape[0])
    base_ok = np.ones(N, dtype=bool) if dsp_ok is None else np.asarray(dsp_ok, dtype=bool).reshape(N)

    masks: dict[str, np.ndarray] = {"valid_dsp": base_ok.copy()}

    for head_key, arr_key in (
        ("mulan", "mulan"),
        ("clap2", "clap2_mid"),
        ("mert", "mert_ep_alf"),
        ("omar_mix", "omar_mix_k"),
    ):
        if arr_key in shard_arrays:
            ok, hub = _embedding_validity_mask(
                shard_arrays[arr_key],
                hubness_cos_thresh=hubness_cos_thresh,
                base_mask=base_ok,
            )
            if head_key == "mert" and "mert_groups" in shard_arrays:
                ok_g, _ = _embedding_validity_mask(
                    shard_arrays["mert_groups"],
                    hubness_cos_thresh=1.01,
                    base_mask=base_ok,
                )
                ok = ok & ok_g
            if head_key == "omar_mix" and "omar_mix_g" in shard_arrays:
                ok_g, _ = _embedding_validity_mask(
                    shard_arrays["omar_mix_g"],
                    hubness_cos_thresh=1.01,
                    base_mask=base_ok,
                )
                ok = ok & ok_g
            masks[f"valid_{head_key}"] = base_ok & ok
            masks[f"hubness_outlier_{head_key}"] = hub
        else:
            masks[f"valid_{head_key}"] = np.zeros(N, dtype=bool)
            masks[f"hubness_outlier_{head_key}"] = np.zeros(N, dtype=bool)

    if "stem_active" in shard_arrays and "omar_stems" in shard_arrays:
        sa = np.asarray(shard_arrays["stem_active"], dtype=np.float32)
        sa_fin = np.all(np.isfinite(sa.reshape(N, -1)), axis=1)
        sa_safe = np.where(np.isfinite(sa), sa, 0.0)
        sa_chunk = sa_safe.mean(axis=1) if sa_safe.ndim == 3 else sa_safe

        st = np.asarray(shard_arrays["omar_stems"], dtype=np.float32)
        stem_valid = np.zeros((N, 4), dtype=bool)
        for s in range(4):
            st_s = st[:, s]
            ok_s, _ = _embedding_validity_mask(st_s, hubness_cos_thresh=1.01, base_mask=base_ok)
            active_s = sa_chunk[:, s] >= float(stem_active_thresh)
            stem_valid[:, s] = base_ok & sa_fin & ok_s & active_s

        masks["stem_valid_mask"] = stem_valid
        # Audit #6 P0-5: mask out all-zero stem_active rows (or rows with 0 active stems) so
        # stem_gate_head is never trained to predict [0, 0, 0, 0] on audible tracks.
        sa_has_signal = np.any(stem_valid, axis=1) & (np.max(sa_safe.reshape(N, -1), axis=1) > 0.0)
        masks["valid_stem_active"] = base_ok & sa_fin & sa_has_signal
        masks["valid_omar_stems"] = np.any(stem_valid, axis=1)
        masks["non_vocal_mask"] = ~stem_valid[:, 3]
    else:
        masks["stem_valid_mask"] = np.zeros((N, 4), dtype=bool)
        masks["valid_stem_active"] = np.zeros(N, dtype=bool)
        masks["valid_omar_stems"] = np.zeros(N, dtype=bool)
        masks["non_vocal_mask"] = np.ones(N, dtype=bool)

    if "dynamics" in shard_arrays:
        dyn = np.asarray(shard_arrays["dynamics"], dtype=np.float32)
        dyn_fin = np.all(np.isfinite(dyn), axis=1) & (
            np.max(np.abs(np.where(np.isfinite(dyn), dyn, 0.0)), axis=1) < 1e4
        )
        mix_db = np.where(np.isfinite(dyn[:, 8]), dyn[:, 8], -999.0)
        # Accepts scaled [-1.0, 0.0] from compute_chunk_dynamics as well as raw dB [-100, 20]
        mix_db_ok = (mix_db >= -100.0) & (mix_db <= 20.0)
        masks["valid_dynamics"] = base_ok & dyn_fin & mix_db_ok
    else:
        masks["valid_dynamics"] = np.zeros(N, dtype=bool)

    return masks


# ---------------------------------------------------------------------------
# 3. Compact FP16 Shard Persistence & Resume-Safe Integrity
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_teacher_shard(
    out_dir: str | Path,
    shard_idx: int,
    *,
    track_ids: list[str],
    stems: list[str],
    packs: list[str],
    embeddings: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    compress: bool = True,
) -> tuple[Path, Path]:
    """Atomically write compact `fp16` teacher shard `.npz` + JSON metadata/checksum sidecar."""
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    npz_path = out_d / f"teacher_shard_{int(shard_idx):04d}.npz"
    meta_path = out_d / f"teacher_shard_{int(shard_idx):04d}.json"

    payload: dict[str, np.ndarray] = {
        "track_ids": np.asarray(track_ids, dtype="U64"),
        "stems": np.asarray(stems, dtype="U64"),
        "packs": np.asarray(packs, dtype="U32"),
    }
    fp16_keys = {
        "mulan",
        "clap2_mid",
        "mert_ep_alf",
        "mert_groups",
        "omar_mix_k",
        "omar_mix_g",
        "omar_stems",
        "stem_active",
    }
    for k, v in embeddings.items():
        arr = np.asarray(v)
        if k in fp16_keys:
            arr32 = arr.astype(np.float32)
            fin = np.isfinite(arr32)
            arr_clamped = np.where(fin, np.clip(arr32, -65504.0, 65504.0), 0.0)
            payload[k] = arr_clamped.astype(np.float16)
        else:
            payload[k] = arr.astype(np.float32)

    for k, m in masks.items():
        payload[k] = np.asarray(m, dtype=np.uint8)

    tmp_npz = out_d / f".tmp_{os.getpid()}_{npz_path.name}"
    if compress:
        np.savez_compressed(tmp_npz, **payload)
    else:
        np.savez(tmp_npz, **payload)
    os.replace(tmp_npz, npz_path)

    valid_rates = {
        k: round(float(np.mean(np.asarray(v, dtype=np.float32))), 5)
        for k, v in masks.items()
    }
    meta = {
        "schema_version": TEACHER_SCHEMA_VERSION,
        "shard_idx": int(shard_idx),
        "n_tracks": len(track_ids),
        "npz_file": npz_path.name,
        "npz_bytes": int(npz_path.stat().st_size),
        "npz_sha256": _sha256_file(npz_path),
        "valid_rates": valid_rates,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp_meta = out_d / f".tmp_{os.getpid()}_{meta_path.name}"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return npz_path, meta_path


def load_teacher_shard(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load a compact `fp16` teacher shard `.npz` with bool masks restored."""
    with np.load(Path(npz_path), allow_pickle=False) as z:
        out: dict[str, np.ndarray] = {}
        for k in z.files:
            arr = z[k]
            if k.startswith("valid_") or k.startswith("hubness_outlier_") or k in ("stem_valid_mask", "non_vocal_mask"):
                out[k] = arr.astype(bool)
            else:
                out[k] = arr
        return out


# ---------------------------------------------------------------------------
# 4. GPU 4-Teacher Runtime Helpers (Exact Tensor / OMAR-RQ Layout)
# ---------------------------------------------------------------------------


def _rms_norm_c1_softclip(wav: np.ndarray, target_db: float = -16.0, knee: float = 0.85) -> np.ndarray:
    """Normalize mono float32 waveform to `target_db` RMS with C1 tanh soft-clipping above `knee`."""
    x = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms < 1e-4:
        return np.zeros_like(x)
    target_rms = 10.0 ** (float(target_db) / 20.0)
    y = x * (target_rms / rms)
    abs_y = np.abs(y)
    over = abs_y > knee
    if np.any(over):
        span = 1.0 - knee
        y = np.where(over, np.sign(y) * (knee + span * np.tanh((abs_y - knee) / max(span, 1e-6))), y)
    return y.astype(np.float32)


def _rms_norm_c1_softclip_torch(wav: Any, target_db: float = -16.0, knee: float = 0.85) -> Any:
    """Vectorized GPU/Torch equivalent of `_rms_norm_c1_softclip` along the last axis."""
    import torch

    x = wav.float()
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    target_rms = 10.0 ** (float(target_db) / 20.0)
    y = torch.where(rms < 1e-4, torch.zeros_like(x), x * (target_rms / rms.clamp_min(1e-12)))
    abs_y = y.abs()
    span = max(1.0 - float(knee), 1e-6)
    soft = torch.sign(y) * (float(knee) + span * torch.tanh((abs_y - float(knee)) / span))
    return torch.where(abs_y > float(knee), soft, y)


def select_teacher_batch_size(device: str = "cuda", requested: int = 0) -> tuple[int, int]:
    """Select VRAM-saturated `(batch_size, omar_max_chunk)` for the active GPU."""
    if not device.startswith("cuda"):
        bsz = max(1, int(requested)) if int(requested) > 0 else 8
        return bsz, max(16, bsz * 2)
    try:
        import torch

        if not torch.cuda.is_available():
            bsz = max(1, int(requested)) if int(requested) > 0 else 8
            return bsz, max(16, bsz * 2)
        vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / 1e9
        is_hip = getattr(torch.version, "hip", None) is not None
    except Exception:
        vram_gb = 40.0
        is_hip = False

    if int(requested) > 0:
        bsz = int(requested)
        if vram_gb >= 70.0 and not is_hip:
            omar_chunk = 128
        elif vram_gb >= 36.0 and not is_hip:
            omar_chunk = 96
        elif vram_gb >= 20.0:
            omar_chunk = 48
        else:
            omar_chunk = 24
        return bsz, max(bsz, omar_chunk)

    if vram_gb >= 75.0 and not is_hip:
        return 48, 128
    if vram_gb >= 36.0 and not is_hip:
        return 32, 96
    if vram_gb >= 20.0:
        return 16, 48
    return 8, 24


def _decode_opus_bytes(raw: bytes, target_sr: int = 24_000, max_seconds: float = 30.0) -> tuple[np.ndarray, int]:
    """Decode stereo OGG/OPUS bytes via soundfile into `(T, 2)` float32 at `target_sr`."""
    import soundfile as sf
    from scipy.signal import resample_poly

    pcm, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    if pcm.shape[1] == 1:
        pcm = np.repeat(pcm, 2, axis=1)
    elif pcm.shape[1] > 2:
        pcm = pcm[:, :2]
    if sr != target_sr:
        g = int(np.gcd(sr, target_sr))
        pcm = resample_poly(pcm, target_sr // g, sr // g, axis=0).astype(np.float32)
        sr = target_sr
    max_n = int(round(max_seconds * sr))
    if pcm.shape[0] > max_n:
        pcm = pcm[:max_n]
    return pcm, sr


def extract_dynamics_and_gates(
    mono24_raw: Any,
    stems_24: Any,
    *,
    temporal_k: int = TEMPORAL_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `dynamics_16` (`dynamics[:, 8] == mix_db`), chunk `stem_active`, and `(N, K, 4)` gates.

    Accepts either numpy arrays or on-device `torch.Tensor`s (keeping STFT + RMS gates on GPU when
    tensors live on CUDA) and returns clean float32/bool numpy arrays.
    """
    import torch

    from eigenrhythm.audio.encoders_v2 import compute_chunk_dynamics

    mix_t = (
        mono24_raw.float()
        if isinstance(mono24_raw, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(mono24_raw, dtype=np.float32))
    )
    stems_t = (
        stems_24.float()
        if isinstance(stems_24, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(stems_24, dtype=np.float32))
    )
    with torch.no_grad():
        dyn_t, stem_active_t = compute_chunk_dynamics(mix_t, stems_t)
        N, n24 = int(mix_t.shape[0]), int(mix_t.shape[1])
        # Audit3 P0-5: Normalize mix + stems to shared chunk RMS (target 0.1, keeping true silence floor 1e-4)
        # before computing continuous stem_active = clamp(rel / 0.35, 0, 1) -> zero r(mix_db) loudness leak!
        chunk_rms = torch.sqrt(mix_t.pow(2).mean(dim=-1, keepdim=True) + 1e-12)  # (N, 1)
        is_non_silent = (chunk_rms >= 1e-4).float()  # (N, 1)
        rms_scale = (0.1 / chunk_rms.clamp_min(1e-4)) * is_non_silent  # (N, 1)
        mix_norm = mix_t * rms_scale
        stems_norm = stems_t * rms_scale.unsqueeze(-1)

        seg_len = max(1, n24 // int(temporal_k))
        stem_active_k_t = torch.zeros((N, int(temporal_k), 4), device=mix_t.device, dtype=torch.float32)
        for k_i in range(int(temporal_k)):
            s0 = k_i * seg_len
            s1 = n24 if k_i == int(temporal_k) - 1 else (k_i + 1) * seg_len
            mix_rms_k = torch.sqrt(mix_norm[:, s0:s1].pow(2).mean(dim=-1, keepdim=True) + 1e-12)
            st_rms_k = torch.sqrt(stems_norm[:, :, s0:s1].pow(2).mean(dim=-1) + 1e-12)
            seg_non_silent = (mix_rms_k >= 1e-4).float()
            rel = st_rms_k / mix_rms_k.clamp_min(1e-4)
            stem_active_k_t[:, k_i, :] = (rel / 0.35).clamp(0.0, 1.0) * seg_non_silent
        stem_active_k_t = stem_active_k_t * stem_active_t.unsqueeze(1).float()

    dyn_16 = dyn_t.detach().float().cpu().numpy().astype(np.float32)
    stem_active_chunk = stem_active_t.detach().bool().cpu().numpy().astype(np.bool_)
    stem_active_k = stem_active_k_t.detach().float().cpu().numpy().astype(np.float32)
    return dyn_16, stem_active_chunk, stem_active_k


def extract_omar_mix_and_stems(
    omar_model: Any,
    mono24_raw: Any,
    stems_24: Any,
    stem_active_chunk: np.ndarray,
    *,
    device: str = "cpu",
    temporal_k: int = TEMPORAL_K,
    use_bf16: bool | None = None,
    max_chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `omar_mix_k (N, K, 1024)`, `omar_mix_g (N, 3, 1024)`, `omar_stems (N, 4, 1024)`.

    Concatenates mix + all active stems into a single batched GPU forward (chunked by `max_chunk`
    under `bf16` autocast on CUDA) instead of 5 serial FP32 passes, while strictly honoring OMAR-RQ's
    **`(L=24, B, T_25, D=1024)`** layer-first output layout.
    """
    import torch
    import torch.nn.functional as F

    mix_t = (
        mono24_raw.to(device=device, dtype=torch.float32)
        if isinstance(mono24_raw, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(mono24_raw, dtype=np.float32)).to(device)
    )
    stems_t = (
        stems_24.to(device=device, dtype=torch.float32)
        if isinstance(stems_24, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(stems_24, dtype=np.float32)).to(device)
    )
    N = int(mix_t.shape[0])
    amp_enabled = device.startswith("cuda") if use_bf16 is None else (bool(use_bf16) and device.startswith("cuda"))
    chunk_sz = max(1, int(max_chunk))

    mix_norm = _rms_norm_c1_softclip_torch(mix_t)
    stem_wavs: list[torch.Tensor] = []
    stem_coords: list[tuple[int, int]] = []
    for s in range(4):
        act_idx = np.flatnonzero(stem_active_chunk[:, s] > 0)
        if len(act_idx) == 0:
            continue
        idx_t = torch.from_numpy(act_idx).to(device=mix_t.device, dtype=torch.long)
        stem_wavs.append(_rms_norm_c1_softclip_torch(stems_t[idx_t, s]))
        for ii in act_idx.tolist():
            stem_coords.append((ii, s))

    all_wavs = torch.cat([mix_norm, *stem_wavs], dim=0) if stem_wavs else mix_norm
    M_tot = int(all_wavs.shape[0])

    omar_mix_k_t: torch.Tensor | None = None
    omar_mix_g_t: torch.Tensor | None = None
    omar_stems_t: torch.Tensor | None = None
    D: int | None = None

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        for c0 in range(0, M_tot, chunk_sz):
            c1 = min(c0 + chunk_sz, M_tot)
            B_c = c1 - c0
            hs = omar_model.extract_embeddings(all_wavs[c0:c1], layers=set(range(24))).float()
            if hs.ndim != 4 or hs.shape[0] != 24 or hs.shape[1] != B_c:
                raise ValueError(
                    f"Expected OMAR-RQ embeddings shape (24, {B_c}, T, D), got {tuple(hs.shape)}"
                )
            if D is None:
                D = int(hs.shape[-1])
                omar_mix_k_t = torch.zeros((N, int(temporal_k), D), device=mix_t.device, dtype=torch.float32)
                omar_mix_g_t = torch.zeros((N, 3, D), device=mix_t.device, dtype=torch.float32)
                omar_stems_t = torch.zeros((N, 4, D), device=mix_t.device, dtype=torch.float32)

            # Mix slice overlap with [0, N)
            m_lo = max(c0, 0)
            m_hi = min(c1, N)
            if m_hi > m_lo:
                hm = hs[:, m_lo - c0 : m_hi - c0]  # (24, Bm, T_25, D)
                g_mix = torch.stack([hm[lo : hi + 1].mean(dim=0) for lo, hi in OMAR_GROUPS], dim=1)
                omar_mix_g_t[m_lo:m_hi] = F.normalize(g_mix.mean(dim=2), dim=-1)
                mix_seq = g_mix.mean(dim=1)
                splits = torch.tensor_split(mix_seq, int(temporal_k), dim=1)
                omar_mix_k_t[m_lo:m_hi] = F.normalize(
                    torch.stack([sp.mean(dim=1) for sp in splits], dim=1), dim=-1
                )

            # Active stems slice overlap with [N, M_tot)
            s_lo = max(c0, N)
            s_hi = min(c1, M_tot)
            if s_hi > s_lo:
                hst = hs[:, s_lo - c0 : s_hi - c0]  # (24, Bs, T_25, D)
                st_pool = F.normalize(hst.mean(dim=(0, 2)), dim=-1)
                coords = stem_coords[s_lo - N : s_hi - N]
                tr_idx = torch.tensor([c[0] for c in coords], device=mix_t.device, dtype=torch.long)
                st_idx = torch.tensor([c[1] for c in coords], device=mix_t.device, dtype=torch.long)
                omar_stems_t[tr_idx, st_idx] = st_pool
            del hs

    assert omar_mix_k_t is not None and omar_mix_g_t is not None and omar_stems_t is not None
    return (
        omar_mix_k_t.cpu().numpy().astype(np.float32),
        omar_mix_g_t.cpu().numpy().astype(np.float32),
        omar_stems_t.cpu().numpy().astype(np.float32),
    )


def apply_demucs_fast_batched(
    demucs_model: Any,
    st44_t: Any,
    *,
    device: str = "cuda",
    use_bf16: bool = True,
    min_overlap: float = 0.05,
    max_chunk: int = 32,
) -> Any:
    """Fast minimal-chunk batched `htdemucs_ft` returning mono stems `(N, 4, T)` fp32.

    For 15.0s clips (`661,500` samples) and `HTDemucs` `segment = 7.8s` (`343,980` samples),
    `demucs.apply.apply_model(..., split=True, overlap=0.25)` runs 3 chunks per sub-model (with a
    padded short tail). This covers `[0, T)` with exact minimal unpadded chunks (`[0:343980]` and
    `[317520:661500]`, 0.60s smooth triangular crossfade), batches chunks together up to
    `max_chunk`, skips zero-weight stems per sub-model in `BagOfModels`, and reduces stereo->mono
    immediately before overlap-add (mathematically identical by linearity, 2x less buffer VRAM).
    """
    import torch
    import torch.nn.functional as F

    def _center_trim(tensor: torch.Tensor, ref_len: int) -> torch.Tensor:
        delta = int(tensor.shape[-1]) - int(ref_len)
        if delta <= 0:
            return tensor
        return tensor[..., delta // 2 : tensor.shape[-1] - (delta - delta // 2)]

    N, _C, length = st44_t.shape
    amp_enabled = bool(use_bf16) and device.startswith("cuda")
    chunk_cap = max(1, int(max_chunk))

    if hasattr(demucs_model, "models") and hasattr(demucs_model, "weights"):
        sub_pairs = list(zip(demucs_model.models, demucs_model.weights))
        n_sources = len(demucs_model.sources)
    else:
        n_sources = len(demucs_model.sources)
        sub_pairs = [(demucs_model, [1.0] * n_sources)]

    estimates = torch.zeros((N, n_sources, length), device=st44_t.device, dtype=torch.float32)
    totals = [0.0] * n_sources

    with torch.no_grad():
        for sub_model, model_weights in sub_pairs:
            active_k = [k for k, w in enumerate(model_weights) if float(w) != 0.0]
            if not active_k:
                continue
            seg_len = int(sub_model.samplerate * sub_model.segment)
            if length <= seg_len:
                valid_len = int(sub_model.valid_length(length)) if hasattr(sub_model, "valid_length") else seg_len
                pad_tot = max(0, valid_len - length)
                pad_l = pad_tot // 2
                pad_r = pad_tot - pad_l
                x_in = F.pad(st44_t, (pad_l, pad_r)) if pad_tot > 0 else st44_t
                sub_mono = torch.zeros((N, len(active_k), length), device=st44_t.device, dtype=torch.float32)
                for c0 in range(0, N, chunk_cap):
                    c1 = min(c0 + chunk_cap, N)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        y = sub_model(x_in[c0:c1])
                    y_trim = _center_trim(y, length)
                    sub_mono[c0:c1] = y_trim[:, active_k].float().mean(dim=2)
                del x_in
                for j, k in enumerate(active_k):
                    w_k = float(model_weights[k])
                    estimates[:, k].add_(sub_mono[:, j], alpha=w_k)
                    totals[k] += w_k
                del sub_mono
                continue

            max_stride = int(round((1.0 - float(min_overlap)) * seg_len))
            n_chunks = max(2, int(math.ceil((length - seg_len) / max(1, max_stride))) + 1)
            offsets = [round(i * (length - seg_len) / (n_chunks - 1)) for i in range(n_chunks)]

            half = seg_len // 2
            weight = torch.cat([
                torch.arange(1, half + 1, device=st44_t.device, dtype=torch.float32),
                torch.arange(seg_len - half, 0, -1, device=st44_t.device, dtype=torch.float32),
            ])
            weight = weight / weight.max()

            chunk_list = [st44_t[..., off : off + seg_len] for off in offsets]
            batched_in = torch.cat(chunk_list, dim=0)  # (n_chunks * N, 2, seg_len)
            del chunk_list
            M_tot = int(batched_in.shape[0])

            out_chunks_mono = torch.empty((M_tot, len(active_k), seg_len), device=st44_t.device, dtype=torch.float32)
            for c0 in range(0, M_tot, chunk_cap):
                c1 = min(c0 + chunk_cap, M_tot)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    y = sub_model(batched_in[c0:c1])
                out_chunks_mono[c0:c1] = y[:, active_k].float().mean(dim=2)
            del batched_in

            sub_acc = torch.zeros((N, len(active_k), length), device=st44_t.device, dtype=torch.float32)
            sum_w = torch.zeros(length, device=st44_t.device, dtype=torch.float32)
            for ci, off in enumerate(offsets):
                sl = out_chunks_mono[ci * N : (ci + 1) * N]
                sub_acc[..., off : off + seg_len].add_(sl * weight)
                sum_w[off : off + seg_len].add_(weight)
            del out_chunks_mono
            sub_acc.div_(sum_w.clamp_min(1e-8))
            for j, k in enumerate(active_k):
                w_k = float(model_weights[k])
                estimates[:, k].add_(sub_acc[:, j], alpha=w_k)
                totals[k] += w_k
            del sub_acc, sum_w

    for k in range(n_sources):
        if totals[k] > 0.0 and totals[k] != 1.0:
            estimates[:, k].div_(totals[k])
    return estimates


class Wave3TeacherExtractor:
    """One-time GPU extractor for `MERT-v2-30s`, `CLAP2-L [7..10]`, `MuQ-MuLan`, `OMAR-RQ + htdemucs_ft`."""

    def __init__(
        self,
        device: str = "cuda",
        *,
        batch_size: int = 0,
        clip_seconds: float = 15.0,
        demucs_bf16: bool = True,
        omar_bf16: bool = True,
        omar_max_chunk: int | None = None,
        demucs_max_chunk: int | None = None,
        demucs_min_overlap: float = 0.05,
        demucs_fast_batched: bool = True,
        normalize_teacher_loudness: bool = True,
        mulan_target_db: float = -16.0,
        mert_target_db: float = -18.0,
    ):
        self.device = device
        sel_bsz, sel_chunk = select_teacher_batch_size(device, requested=batch_size)
        self.batch_size = int(sel_bsz)
        self.omar_max_chunk = int(omar_max_chunk) if omar_max_chunk is not None else int(sel_chunk)
        self.demucs_max_chunk = (
            int(demucs_max_chunk)
            if demucs_max_chunk is not None
            else (64 if sel_chunk >= 128 else (32 if sel_chunk >= 96 else (16 if sel_chunk >= 48 else 8)))
        )
        self.clip_seconds = float(clip_seconds)
        self.demucs_bf16 = bool(demucs_bf16)
        self.omar_bf16 = bool(omar_bf16)
        self.demucs_min_overlap = float(demucs_min_overlap)
        self.demucs_fast_batched = bool(demucs_fast_batched)
        # Wave 4 default: RMS-normalize MuQ-MuLan (-16 dBFS) and loudness-align MERT-v2-30s (-18 dBFS)
        # with peak-safe C1 soft-clipper before extraction; set False to reproduce legacy Wave-3 raw path.
        self.normalize_teacher_loudness = bool(normalize_teacher_loudness)
        self.mulan_target_db = float(mulan_target_db)
        self.mert_target_db = float(mert_target_db)
        self._mert = None
        self._clap = None
        self._clap_preproc = None
        self._clap_blocks = None
        self._clap_prefix_tokens: int = 0
        self._clap_n_freq_patches: int | None = None
        self._mulan = None
        self._omar = None
        self._demucs = None
        self._resamp_24_to_32 = None
        self._resamp_24_to_44 = None
        self._resamp_44_to_24 = None
        self._clap_pool: ThreadPoolExecutor | None = None

    def _ensure_models(self) -> None:
        import torch

        os.environ.setdefault("USE_HUB_KERNELS", "0")
        if self.device.startswith("cuda"):
            if getattr(torch.version, "hip", None) is not None:
                os.environ.setdefault("ROCFFT_RTC_PROCESS", "0")
                torch.backends.cudnn.enabled = False
            else:
                torch.set_float32_matmul_precision("high")
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cudnn.benchmark = True
            if self._resamp_24_to_32 is None:
                try:
                    import torchaudio

                    self._resamp_24_to_32 = torchaudio.transforms.Resample(24_000, 32_000).to(self.device).eval()
                    self._resamp_24_to_44 = torchaudio.transforms.Resample(24_000, 44_100).to(self.device).eval()
                    self._resamp_44_to_24 = torchaudio.transforms.Resample(44_100, 24_000).to(self.device).eval()
                except Exception as exc:
                    log.warning("torchaudio GPU resampler unavailable (%s); falling back to scipy resample_poly", exc)

        if self._clap_pool is None:
            self._clap_pool = ThreadPoolExecutor(max_workers=min(8, max(1, os.cpu_count() or 4)))

        import open_clip
        from demucs.pretrained import get_model as get_demucs_model
        from muq import MuQMuLan
        from omar_rq import get_model as get_omar_model
        from transformers import AutoModel

        if self._mert is None:
            log.info("loading %s ...", MERT_V2_MODEL_ID)
            self._mert = (
                AutoModel.from_pretrained(MERT_V2_MODEL_ID, trust_remote_code=True)
                .to(self.device)
                .eval()
                .requires_grad_(False)
            )

        if self._clap is None:
            log.info("loading %s (mid-layers %s) ...", CLAP2_MODEL_ID, CLAP2_MID_LAYERS)
            mdl, pre_raw = open_clip.create_model_from_pretrained(f"hf-hub:{CLAP2_MODEL_ID}")
            try:
                pre = pre_raw()
            except TypeError:
                pre = pre_raw
            self._clap = mdl.to(self.device).eval().requires_grad_(False)
            self._clap_preproc = pre
            for attr_path in (
                "audio.encoder.vit.blocks",
                "audio.trunk.blocks",
                "audio.blocks",
                "audio.transformer.resblocks",
            ):
                cur: Any = self._clap
                ok = True
                for part in attr_path.split("."):
                    if hasattr(cur, part):
                        cur = getattr(cur, part)
                    else:
                        ok = False
                        break
                if ok and hasattr(cur, "__len__"):
                    self._clap_blocks = cur
                    break
            if self._clap_blocks is None:
                raise RuntimeError("Could not locate CLAP2-L transformer blocks for mid-layer [7..10] hooks")
            self._clap_prefix_tokens, self._clap_n_freq_patches = _detect_clap_prefix_and_grid(self._clap)
            log.info(
                "CLAP2-L token geometry: prefix_tokens=%d, n_freq_patches=%s",
                self._clap_prefix_tokens,
                self._clap_n_freq_patches,
            )

        if self._mulan is None:
            log.info("loading %s ...", MULAN_MODEL_ID)
            self._mulan = MuQMuLan.from_pretrained(MULAN_MODEL_ID).to(self.device).eval().requires_grad_(False)

        if self._omar is None:
            log.info("loading %s ...", OMAR_MODEL_ID)
            self._omar = get_omar_model(model_id=OMAR_MODEL_ID, device=self.device).eval().requires_grad_(False)

        if self._demucs is None:
            log.info("loading %s ...", DEMUCS_MODEL_ID)
            self._demucs = get_demucs_model(DEMUCS_MODEL_ID).to(self.device).eval().requires_grad_(False)

    def extract_batch(
        self,
        stereo_24k_list: list[np.ndarray],
        *,
        profile_timings: dict[str, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Extract all 4 promoted `#573` teachers + `dynamics_16` + `stem_active` for a batch of clips."""
        import torch
        import torch.nn.functional as F
        from demucs.apply import apply_model
        from scipy.signal import resample_poly
        from torch.nn.utils.rnn import pad_sequence

        self._ensure_models()
        N = len(stereo_24k_list)
        n24 = int(round(self.clip_seconds * 24_000))
        n32 = int(round(self.clip_seconds * 32_000))
        n44 = int(round(self.clip_seconds * 44_100))
        is_cuda = self.device.startswith("cuda")

        def _sync() -> None:
            if profile_timings is not None and is_cuda:
                torch.cuda.synchronize()

        def _rec(stage: str, dt: float) -> None:
            if profile_timings is not None:
                profile_timings[stage] = profile_timings.get(stage, 0.0) + dt

        st24 = np.zeros((N, 2, n24), dtype=np.float32)
        for i, pcm in enumerate(stereo_24k_list):
            t = pcm.shape[0]
            if t >= n24:
                s0 = (t - n24) // 2
                seg = pcm[s0 : s0 + n24]
            else:
                seg = np.pad(pcm, ((0, n24 - t), (0, 0)))
            st24[i] = seg.T

        st24_t = torch.from_numpy(st24).to(self.device, non_blocking=True)
        mono24_t = st24_t.mean(dim=1)  # (N, n24) on GPU

        # Launch async CPU CLAP2 NaFlex preprocessing immediately so it overlaps behind MERT + MuLan!
        _sync()
        t_cprep0 = time.perf_counter()
        clap_futs = None
        if self._resamp_24_to_32 is not None:
            with torch.no_grad():
                w32_t = self._resamp_24_to_32(mono24_t).float()
                if w32_t.shape[-1] > n32:
                    w32_t = w32_t[..., :n32]
                elif w32_t.shape[-1] < n32:
                    w32_t = F.pad(w32_t, (0, n32 - w32_t.shape[-1]))
                w32_t = _rms_norm_c1_softclip_torch(w32_t, target_db=-16.0, knee=0.85)
                w32_cpu = w32_t.cpu()
                del w32_t
            if self._clap_pool is not None and N > 1:
                clap_futs = [
                    self._clap_pool.submit(self._clap_preproc, (w32_cpu[i].unsqueeze(0), 32_000))
                    for i in range(N)
                ]
        _rec("clap_preproc_launch", time.perf_counter() - t_cprep0)

        # 1. MERT-v2-30s (loudness-aligned -18 dBFS by default for Wave 4; raw if normalize_teacher_loudness=False)
        #    Note: `mono24_t` / `st24_t` remain RAW for `compute_chunk_dynamics` (`dynamics[:, 8] == mix_db`)!
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            mert_in_t = (
                _rms_norm_c1_softclip_torch(mono24_t, target_db=self.mert_target_db, knee=0.85)
                if self.normalize_teacher_loudness
                else mono24_t
            )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            m_out = self._mert(input_values=mert_in_t, output_hidden_states=True)
            hs_list = list(m_out.hidden_states[-24:])
        del mert_in_t
        _sync()
        _rec("mert_fwd", time.perf_counter() - t0)

        t0 = time.perf_counter()
        with torch.no_grad():
            mert_ep_alf = apply_ep_alf_frozen_torch(hs_list, n_segments=TEMPORAL_K).cpu().numpy()
            g_list = []
            for lo, hi in MERT_GROUPS:
                g_sum = torch.zeros((N, hs_list[0].shape[-1]), device=mono24_t.device, dtype=torch.float32)
                for li in range(lo, hi + 1):
                    g_sum.add_(hs_list[li].float().mean(dim=1))
                g_sum.div_(hi - lo + 1)
                g_list.append(F.normalize(g_sum, dim=-1, eps=1e-6))
            mert_groups = torch.stack(g_list, dim=1).cpu().numpy()
        del m_out, hs_list, g_list
        _sync()
        _rec("mert_ep_alf_gpu", time.perf_counter() - t0)

        # 2. MuQ-MuLan (2x 10s overlapping windows, -16 dBFS peak-safe RMS-normalized by default for Wave 4)
        #    Runs before CLAP2 so CPU clap_preproc has full MERT + MuLan window to finish!
        t0 = time.perf_counter()
        n10 = min(n24, 240_000)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            xm_2 = torch.cat([mono24_t[:, :n10], mono24_t[:, -n10:]], dim=0)
            if self.normalize_teacher_loudness:
                xm_2 = _rms_norm_c1_softclip_torch(xm_2, target_db=self.mulan_target_db, knee=0.85)
            lats = self._mulan.mulan_module.get_audio_latents(xm_2).float()
            mulan = F.normalize(lats[:N] + lats[N:], dim=-1, eps=1e-8).cpu().numpy()
        del xm_2, lats
        _sync()
        _rec("mulan_fwd", time.perf_counter() - t0)

        # 3. CLAP2-L mid-layers [7,8,9,10] + GPU EP/ALF (collect overlapped CPU preproc)
        t0 = time.perf_counter()
        if clap_futs is not None:
            clap_items = [fut.result() for fut in clap_futs]
            del clap_futs, w32_cpu
        elif self._resamp_24_to_32 is not None:
            clap_items = [self._clap_preproc((w32_cpu[i].unsqueeze(0), 32_000)) for i in range(N)]
            del w32_cpu
        else:
            mono24_raw = st24.mean(axis=1)
            clap_items = []
            for i in range(N):
                w32 = resample_poly(mono24_raw[i], 4, 3).astype(np.float32)
                if len(w32) > n32:
                    w32 = w32[:n32]
                elif len(w32) < n32:
                    w32 = np.pad(w32, (0, n32 - len(w32)))
                w32 = _rms_norm_c1_softclip(w32, target_db=-16.0, knee=0.85)
                clap_items.append(self._clap_preproc((torch.from_numpy(w32).unsqueeze(0), 32_000)))

        clap_batch: dict[str, torch.Tensor] = {}
        for k in clap_items[0]:
            vals = [it[k].squeeze(0) if it[k].ndim >= 2 and it[k].shape[0] == 1 else it[k] for it in clap_items]
            clap_batch[k] = pad_sequence(vals, batch_first=True).to(self.device, non_blocking=True)
        del clap_items
        _sync()
        _rec("clap_preproc_wait", time.perf_counter() - t0)

        t0 = time.perf_counter()
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        n_blk = len(self._clap_blocks)
        layer_ids = CLAP2_MID_LAYERS if n_blk <= 16 else (16, 18, 20, 22)

        class _CLAPEarlyStop(Exception):
            pass

        for li in layer_ids:
            def _make_hook(idx: int):
                def _fn(_mod, _inp, out):
                    t_out = out[0] if isinstance(out, tuple) else out
                    captured[idx] = t_out.detach()
                    if len(captured) == len(layer_ids):
                        raise _CLAPEarlyStop()
                return _fn
            hooks.append(self._clap_blocks[li].register_forward_hook(_make_hook(li)))
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                _ = self._clap.encode_audio(clap_batch, normalize=True)
        except _CLAPEarlyStop:
            pass
        finally:
            for hk in hooks:
                hk.remove()
        with torch.no_grad():
            c_states = []
            for li in layer_ids:
                t = captured[li]
                if t.ndim == 3 and t.shape[0] != N and t.shape[1] == N:
                    t = t.transpose(0, 1)
                c_states.append(t)
            c_states = _prepare_clap_tokens_for_ep_alf(
                c_states,
                n_prefix_tokens=self._clap_prefix_tokens,
                n_freq_patches=self._clap_n_freq_patches,
                patch_coords=clap_batch.get("patch_coord"),
                patch_valid=clap_batch.get("patch_valid"),
            )
            clap2_mid = apply_ep_alf_frozen_torch(c_states, n_segments=TEMPORAL_K).cpu().numpy()
        captured.clear()
        del clap_batch, c_states
        _sync()
        _rec("clap_fwd", time.perf_counter() - t0)

        # 4. htdemucs_ft stems (fast 2-chunk batched bf16; STFT stays fp32) + on-GPU dynamics BEFORE RMS-norm!
        t0 = time.perf_counter()
        if self._resamp_24_to_44 is not None and self._resamp_44_to_24 is not None:
            with torch.no_grad():
                st44_t = self._resamp_24_to_44(st24_t).float()
                del st24_t
                if st44_t.shape[-1] > n44:
                    st44_t = st44_t[..., :n44]
                elif st44_t.shape[-1] < n44:
                    st44_t = F.pad(st44_t, (0, n44 - st44_t.shape[-1]))
                if self.demucs_fast_batched:
                    stems_mono44_t = apply_demucs_fast_batched(
                        self._demucs,
                        st44_t,
                        device=self.device,
                        use_bf16=self.demucs_bf16,
                        min_overlap=self.demucs_min_overlap,
                        max_chunk=self.demucs_max_chunk,
                    )
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(is_cuda and self.demucs_bf16)):
                        sep = apply_model(
                            self._demucs,
                            st44_t,
                            shifts=0,
                            split=True,
                            overlap=0.25,
                            progress=False,
                            device=self.device,
                        )
                    stems_mono44_t = sep.mean(dim=2).float()
                    del sep
                del st44_t
                stems_24_t = self._resamp_44_to_24(stems_mono44_t).float()
                del stems_mono44_t
                if stems_24_t.shape[-1] > n24:
                    stems_24_t = stems_24_t[..., :n24]
                elif stems_24_t.shape[-1] < n24:
                    stems_24_t = F.pad(stems_24_t, (0, n24 - stems_24_t.shape[-1]))
        else:
            del st24_t
            st44 = np.zeros((N, 2, n44), dtype=np.float32)
            for i in range(N):
                for ch in range(2):
                    r44 = resample_poly(st24[i, ch], 147, 80).astype(np.float32)
                    st44[i, ch, : min(n44, len(r44))] = r44[:n44]
            st44_t = torch.from_numpy(st44).to(self.device)
            if self.demucs_fast_batched:
                stems_mono44 = apply_demucs_fast_batched(
                    self._demucs,
                    st44_t,
                    device=self.device,
                    use_bf16=self.demucs_bf16,
                    min_overlap=self.demucs_min_overlap,
                    max_chunk=self.demucs_max_chunk,
                ).cpu().numpy()
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(is_cuda and self.demucs_bf16)):
                    sep = apply_model(
                        self._demucs,
                        st44_t,
                        shifts=0,
                        split=True,
                        overlap=0.25,
                        progress=False,
                        device=self.device,
                    )
                stems_mono44 = sep.mean(dim=2).float().cpu().numpy()
                del sep
            del st44_t
            stems_24_np = np.zeros((N, 4, n24), dtype=np.float32)
            for i in range(N):
                for s in range(4):
                    r24 = resample_poly(stems_mono44[i, s], 80, 147).astype(np.float32)
                    stems_24_np[i, s, : min(n24, len(r24))] = r24[:n24]
            stems_24_t = torch.from_numpy(stems_24_np).to(self.device)
        _sync()
        _rec("demucs_fwd", time.perf_counter() - t0)

        t0 = time.perf_counter()
        dyn_16, stem_active_chunk, stem_active_k = extract_dynamics_and_gates(mono24_t, stems_24_t)
        _sync()
        _rec("dynamics_gpu", time.perf_counter() - t0)

        # 5. OMAR-RQ mix + active stems batched into 1 bf16 GPU pass with exact (24, B, T, 1024) layout
        t0 = time.perf_counter()
        omar_mix_k, omar_mix_g, omar_stems = extract_omar_mix_and_stems(
            self._omar,
            mono24_t,
            stems_24_t,
            stem_active_chunk,
            device=self.device,
            temporal_k=TEMPORAL_K,
            use_bf16=self.omar_bf16,
            max_chunk=self.omar_max_chunk,
        )
        _sync()
        _rec("omar_batched", time.perf_counter() - t0)

        return {
            "mulan": mulan.astype(np.float32),
            "clap2_mid": clap2_mid.astype(np.float32),
            "mert_ep_alf": mert_ep_alf.astype(np.float32),
            "mert_groups": mert_groups.astype(np.float32),
            "omar_mix_k": omar_mix_k.astype(np.float32),
            "omar_mix_g": omar_mix_g.astype(np.float32),
            "omar_stems": omar_stems.astype(np.float32),
            "stem_active": stem_active_k.astype(np.float32),
            "dynamics": dyn_16.astype(np.float32),
        }


# ---------------------------------------------------------------------------
# 5. Resume-Safe Streaming Tar Shard Loop + Incremental HF Upload & Eviction
# ---------------------------------------------------------------------------


@dataclass
class ExtractionConfig:
    wave3_pack_manifest: str = "wave3_pack/wave3_audio_manifest.jsonl"
    audio_clean_mask_json: str = "wave3_hygiene/wave3_audio_clean_mask.json"
    vocal_boost_manifest: str = "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl"
    blocklist_paths: tuple[str, ...] = (
        "wave3_pack/wave3_blocklist.json",
        "wave3_vocal_boost/wave3_vocal_boost_blocklist.json",
    )
    hf_repo: str = HF_CACHE_REPO_DEFAULT
    hf_out_prefix: str | None = None
    work_dir: str = "/content/w3_teachers_work"
    shard_size: int = 2000
    batch_size: int = 0
    clip_seconds: float = 15.0
    device: str = "cuda"
    normalize_teacher_loudness: bool = True
    mulan_target_db: float = -16.0
    mert_target_db: float = -18.0
    strict_collapsed: bool = True
    auto_download_metadata: bool = True
    evict_downloaded_tars: bool = True
    upload_to_hf: bool = True
    max_shards: int | None = None
    shard_start: int | None = None
    shard_end: int | None = None
    worker_idx: int = 0
    num_workers: int = 1
    single_manifest_jsonl: str | None = None
    pack_name: str = "wave4_expansion"
    hf_audio_prefix: str = "wave4_expansion/audio_shards"
    local_audio_shards_dir: str | None = None
    one_batch_gate: bool = False
    prefetch_next_shard: bool = True

    def __post_init__(self) -> None:
        self.hf_out_prefix = resolve_teacher_out_prefix(
            self.hf_out_prefix,
            single_manifest_jsonl=self.single_manifest_jsonl,
        )


def resolve_assigned_shards(
    n_shards: int,
    *,
    shard_start: int | None = None,
    shard_end: int | None = None,
    worker_idx: int = 0,
    num_workers: int = 1,
) -> list[int]:
    """Compute strictly disjoint contiguous shard indices for single- or multi-GPU parallel extraction.

    Uses contiguous block partitioning (not strided modulo) so each concurrent Colab worker downloads
    and evicts its own disjoint slice of source `.tar` files without duplicate tar fetches.
    """
    n_tot = int(n_shards)
    if n_tot < 0:
        raise ValueError(f"n_shards must be >= 0, got {n_shards}")
    nw = int(num_workers)
    wi = int(worker_idx)
    if nw < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    if wi < 0 or wi >= nw:
        raise ValueError(f"worker_idx must satisfy 0 <= worker_idx < num_workers ({nw}), got {worker_idx}")

    has_range = (shard_start is not None) or (shard_end is not None)
    if has_range and nw > 1:
        raise ValueError(
            "Cannot combine explicit --shard-start/--shard-end with --num-workers > 1; choose one partition mode"
        )

    if has_range:
        lo = 0 if shard_start is None else int(shard_start)
        hi = n_tot if shard_end is None else int(shard_end)
        if lo < 0:
            raise ValueError(f"shard_start must be >= 0, got {shard_start}")
        if hi < lo:
            raise ValueError(f"shard_end ({shard_end}) must be >= shard_start ({lo})")
        return list(range(min(lo, n_tot), min(hi, n_tot)))

    if nw == 1:
        return list(range(n_tot))

    base, rem = divmod(n_tot, nw)
    lo = wi * base + min(wi, rem)
    hi = lo + base + (1 if wi < rem else 0)
    return list(range(lo, hi))


def resolve_manifest_filename(
    *,
    shard_start: int | None = None,
    shard_end: int | None = None,
    worker_idx: int = 0,
    num_workers: int = 1,
) -> str:
    """Return disjoint per-worker or per-range manifest filename to prevent HF manifest clobbering."""
    nw = int(num_workers)
    wi = int(worker_idx)
    has_range = (shard_start is not None) or (shard_end is not None)
    if has_range and nw > 1:
        raise ValueError(
            "Cannot combine explicit --shard-start/--shard-end with --num-workers > 1; choose one partition mode"
        )
    if nw > 1:
        return f"extraction_manifest_w{wi}of{nw}.json"
    if has_range:
        lo_s = f"{0 if shard_start is None else int(shard_start):04d}"
        hi_s = "end" if shard_end is None else f"{int(shard_end):04d}"
        return f"extraction_manifest_s{lo_s}_{hi_s}.json"
    return "extraction_manifest.json"


def _list_remote_completed_shards(hf_repo: str, hf_prefix: str) -> set[int]:
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        files = api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
        json_done: set[int] = set()
        npz_done: set[int] = set()
        pat = re.compile(rf"^{re.escape(hf_prefix)}/teacher_shard_(\d+)\.(json|npz)$")
        for fn in files:
            m = pat.match(fn)
            if m:
                idx = int(m.group(1))
                if m.group(2) == "json":
                    json_done.add(idx)
                else:
                    npz_done.add(idx)
        return json_done & npz_done
    except Exception as exc:
        log.warning("Could not list remote HF shards (%s); resuming from local state only.", exc)
        return set()


def _upload_file_to_hf(local_path: Path, hf_repo: str, remote_path: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=hf_repo,
        repo_type="dataset",
    )


def _decode_chunk_rows_streaming(
    chunk_rows: list[dict[str, Any]],
    *,
    hf_repo: str,
    tar_dir: Path,
    tar_last_shard_idx: dict[str, int],
    cur_shard_idx: int,
    evict_downloaded_tars: bool,
    clip_seconds: float,
    audio_resolver: Any | None = None,
    tar_downloader: Any | None = None,
    local_audio_shards_dir: str | Path | None = None,
) -> tuple[list[np.ndarray], np.ndarray, list[Path]]:
    """Decode all tracks in `chunk_rows`, opening each `.tar` ONCE per tar file and evicting when finished."""
    from scripts.clean_wave3_data import AudioHygieneConfig, analyze_pcm_dsp

    M = len(chunk_rows)
    pcms: list[np.ndarray | None] = [None] * M
    dsp_ok = np.zeros(M, dtype=bool)
    evicted_tars: list[Path] = []
    fallback_zeros = np.zeros((int(round(clip_seconds * 24_000)), 2), dtype=np.float32)
    dsp_cfg = AudioHygieneConfig(min_duration_s=min(15.0, max(0.5, float(clip_seconds) - 0.05)))

    def _center_crop(arr: np.ndarray, sr_hz: int) -> np.ndarray:
        n_clip = int(round(clip_seconds * sr_hz))
        t = arr.shape[0]
        if t > n_clip:
            s0 = (t - n_clip) // 2
            return np.ascontiguousarray(arr[s0 : s0 + n_clip])
        return arr

    if audio_resolver is not None:
        for i, row in enumerate(chunk_rows):
            try:
                pcm, sr = audio_resolver(row)
                pcm_crop = _center_crop(pcm, int(sr))
                dsp_res = analyze_pcm_dsp(pcm_crop, int(sr), dsp_cfg, post_opus=True)
                dsp_ok[i] = bool(dsp_res["ok"])
                pcms[i] = pcm_crop
            except Exception as exc:
                log.warning("Decode error on %s: %s", row.get("stem"), exc)
                dsp_ok[i] = False
                pcms[i] = fallback_zeros
        return [p if p is not None else fallback_zeros for p in pcms], dsp_ok, evicted_tars

    # Group row indices by source tar so every .tar is opened ONCE sequentially
    by_tar: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(chunk_rows):
        by_tar[str(row["hf_shard_path"])].append(i)

    tar_dir.mkdir(parents=True, exist_ok=True)
    local_shards_root = Path(local_audio_shards_dir) if local_audio_shards_dir is not None else None
    for hf_tar_path, row_indices in by_tar.items():
        used_local_source_tar = False
        if local_shards_root is not None:
            local_tar = local_shards_root / Path(hf_tar_path).name
            if not local_tar.is_file():
                raise FileNotFoundError(f"Local audio tar missing: {local_tar} (from {hf_tar_path})")
            used_local_source_tar = True
        elif tar_downloader is not None:
            local_tar = Path(tar_downloader(hf_tar_path, tar_dir))
        else:
            from huggingface_hub import hf_hub_download

            local_tar = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    repo_type="dataset",
                    filename=hf_tar_path,
                    local_dir=str(tar_dir),
                )
            )
        wanted: dict[str, list[int]] = defaultdict(list)
        for ri in row_indices:
            wanted[str(chunk_rows[ri]["arcname"])].append(ri)

        raw_items: list[tuple[list[int], bytes]] = []
        with tarfile.open(local_tar, "r") as tf:
            for member in tf:
                if member.name not in wanted:
                    continue
                fobj = tf.extractfile(member)
                raw_bytes = fobj.read() if fobj is not None else b""
                raw_items.append((wanted[member.name], raw_bytes))

        def _decode_one(item: tuple[list[int], bytes]) -> tuple[list[int], np.ndarray, bool]:
            ris, raw_b = item
            try:
                pcm, sr = _decode_opus_bytes(raw_b, target_sr=24_000, max_seconds=30.0)
                # Center-crop to actual teacher clip window BEFORE DSP check so silent/corrupt center-15s is caught!
                pcm = _center_crop(pcm, int(sr))
                dsp_res = analyze_pcm_dsp(pcm, int(sr), dsp_cfg, post_opus=True)
                ok = bool(dsp_res["ok"])
                return ris, pcm, ok
            except Exception as exc:
                log.warning("Decode error on %s in %s: %s", chunk_rows[ris[0]].get("stem"), hf_tar_path, exc)
                return ris, fallback_zeros, False

        n_dec_workers = min(8, max(1, os.cpu_count() or 4))
        if n_dec_workers > 1 and len(raw_items) > 1:
            with ThreadPoolExecutor(max_workers=n_dec_workers) as pool:
                for ris, pcm, ok in pool.map(_decode_one, raw_items):
                    for ri in ris:
                        dsp_ok[ri] = ok
                        pcms[ri] = pcm
        else:
            for item in raw_items:
                ris, pcm, ok = _decode_one(item)
                for ri in ris:
                    dsp_ok[ri] = ok
                    pcms[ri] = pcm

        # Fill any missing arcnames cleanly
        for ri in row_indices:
            if pcms[ri] is None:
                log.warning("Missing arcname %s in %s", chunk_rows[ri].get("arcname"), hf_tar_path)
                dsp_ok[ri] = False
                pcms[ri] = fallback_zeros

        # Evict temporary downloaded tar once its last referencing output shard has completed
        if (
            not used_local_source_tar
            and evict_downloaded_tars
            and cur_shard_idx >= tar_last_shard_idx.get(hf_tar_path, cur_shard_idx)
        ):
            try:
                if local_tar.is_file():
                    local_tar.unlink()
                    evicted_tars.append(local_tar)
            except OSError as exc:
                log.warning("Failed to evict temp tar %s: %s", local_tar, exc)

    return [p if p is not None else fallback_zeros for p in pcms], dsp_ok, evicted_tars


def run_teacher_extraction(
    cfg: ExtractionConfig,
    *,
    extractor: Any | None = None,
    audio_resolver: Any | None = None,
    tar_downloader: Any | None = None,
    metadata_downloader: Any | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run resume-safe one-time teacher extraction across the exact Wave 3 zero-leakage union."""
    cfg.hf_out_prefix = resolve_teacher_out_prefix(
        cfg.hf_out_prefix,
        single_manifest_jsonl=cfg.single_manifest_jsonl,
    )
    work_d = Path(cfg.work_dir)
    out_d = work_d / "shards"
    meta_d = work_d / "meta_cache"
    out_d.mkdir(parents=True, exist_ok=True)

    # 0. Auto-download missing manifests/clean-mask/blocklists from HF cache when enabled
    if cfg.single_manifest_jsonl:
        if cfg.auto_download_metadata:
            single_p = ensure_local_metadata_file(
                cfg.single_manifest_jsonl, hf_repo=cfg.hf_repo, cache_dir=meta_d, download_fn=metadata_downloader
            )
            bl_paths = [
                ensure_local_metadata_file(
                    bp, hf_repo=cfg.hf_repo, cache_dir=meta_d, download_fn=metadata_downloader
                )
                for bp in cfg.blocklist_paths
            ]
        else:
            single_p = Path(cfg.single_manifest_jsonl)
            bl_paths = [Path(bp) for bp in cfg.blocklist_paths]
        union_rows, union_summary = build_single_pack_manifest(
            single_p,
            pack_name=cfg.pack_name,
            hf_audio_prefix=cfg.hf_audio_prefix,
            filter_blocklist_paths=bl_paths,
            strict_collapsed=cfg.strict_collapsed,
        )
    else:
        if cfg.auto_download_metadata:
            pack_p = ensure_local_metadata_file(
                cfg.wave3_pack_manifest, hf_repo=cfg.hf_repo, cache_dir=meta_d, download_fn=metadata_downloader
            )
            mask_p = ensure_local_metadata_file(
                cfg.audio_clean_mask_json, hf_repo=cfg.hf_repo, cache_dir=meta_d, download_fn=metadata_downloader
            )
            vb_p = ensure_local_metadata_file(
                cfg.vocal_boost_manifest, hf_repo=cfg.hf_repo, cache_dir=meta_d, download_fn=metadata_downloader
            )
            bl_paths = [
                ensure_local_metadata_file(
                    bp, hf_repo=cfg.hf_repo, cache_dir=meta_d, download_fn=metadata_downloader
                )
                for bp in cfg.blocklist_paths
            ]
        else:
            pack_p = Path(cfg.wave3_pack_manifest)
            mask_p = Path(cfg.audio_clean_mask_json)
            vb_p = Path(cfg.vocal_boost_manifest)
            bl_paths = [Path(bp) for bp in cfg.blocklist_paths]

        # 1. Build exact union (#576 + #577) with hardened NFKD + collapsed blocklist scrub
        union_rows, union_summary = build_wave3_union_manifest(
            pack_p,
            mask_p,
            vb_p,
            filter_blocklist_paths=bl_paths,
            strict_collapsed=cfg.strict_collapsed,
        )
    # 2. Mandatory fail-closed zero-leakage startup assertion BEFORE any audio decode / GPU compute
    leak_report = assert_zero_eval_overlap(
        union_rows, bl_paths, strict_collapsed=cfg.strict_collapsed
    )
    log.info(
        "Manifest verified ZERO-LEAKAGE (strict_collapsed=%s): %d total tracks (filtered=%d).",
        cfg.strict_collapsed,
        union_summary["n_union_total"],
        union_summary["n_blocklist_filtered"],
    )

    n_tot = len(union_rows)
    shard_sz = max(1, int(cfg.shard_size))
    n_shards = (n_tot + shard_sz - 1) // shard_sz
    assigned_shards = resolve_assigned_shards(
        n_shards,
        shard_start=cfg.shard_start,
        shard_end=cfg.shard_end,
        worker_idx=cfg.worker_idx,
        num_workers=cfg.num_workers,
    )
    manifest_filename = resolve_manifest_filename(
        shard_start=cfg.shard_start,
        shard_end=cfg.shard_end,
        worker_idx=cfg.worker_idx,
        num_workers=cfg.num_workers,
    )

    if dry_run:
        return {
            "dry_run": True,
            "union_summary": union_summary,
            "leak_report": leak_report,
            "n_shards": n_shards,
            "assigned_shards": assigned_shards,
            "manifest_file": manifest_filename,
            "shard_size": shard_sz,
            "config": asdict(cfg),
        }

    # Precompute last output shard referencing each source .tar across THIS worker's assigned shards
    tar_last_shard_idx: dict[str, int] = {}
    for s_idx in assigned_shards:
        for row in union_rows[s_idx * shard_sz : (s_idx + 1) * shard_sz]:
            tar_last_shard_idx[str(row["hf_shard_path"])] = s_idx

    # Check local + remote completed shards for exact resume
    done_shards: set[int] = set()
    for s_idx in assigned_shards:
        mp = out_d / f"teacher_shard_{s_idx:04d}.json"
        np_p = out_d / f"teacher_shard_{s_idx:04d}.npz"
        if mp.exists() and np_p.exists():
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if meta.get("npz_sha256") == _sha256_file(np_p):
                done_shards.add(s_idx)
    if cfg.upload_to_hf:
        done_shards |= _list_remote_completed_shards(cfg.hf_repo, cfg.hf_out_prefix)

    ext = extractor or Wave3TeacherExtractor(
        device=cfg.device,
        batch_size=cfg.batch_size,
        clip_seconds=cfg.clip_seconds,
        normalize_teacher_loudness=cfg.normalize_teacher_loudness,
        mulan_target_db=cfg.mulan_target_db,
        mert_target_db=cfg.mert_target_db,
    )
    bsz = max(1, int(getattr(ext, "batch_size", cfg.batch_size) or cfg.batch_size or 16))
    log.info("Using batch_size=%d (requested=%d, device=%s)", bsz, int(cfg.batch_size), cfg.device)

    todo_shards: list[int] = []
    skipped_ids: list[int] = []
    for s_idx in assigned_shards:
        if s_idx in done_shards:
            skipped_ids.append(s_idx)
            continue
        if cfg.max_shards is not None and len(todo_shards) >= int(cfg.max_shards):
            break
        todo_shards.append(s_idx)
    skipped_resume = len(skipped_ids)
    log.info(
        "Shard plan: assigned=%d, skipped_resume=%d (%s), todo=%d/%d (worker %d/%d)",
        len(assigned_shards),
        skipped_resume,
        ",".join(f"{i:04d}" for i in skipped_ids[:10]) + ("..." if len(skipped_ids) > 10 else ""),
        len(todo_shards),
        n_shards,
        cfg.worker_idx,
        cfg.num_workers,
    )

    processed_now = 0
    total_evicted_tars = 0

    def _decode_shard_idx(idx: int):
        rows = union_rows[idx * shard_sz : (idx + 1) * shard_sz]
        t0 = time.monotonic()
        pcms_, dsp_ok_, evicted_ = _decode_chunk_rows_streaming(
            rows,
            hf_repo=cfg.hf_repo,
            tar_dir=work_d / "tars",
            tar_last_shard_idx=tar_last_shard_idx,
            cur_shard_idx=idx,
            evict_downloaded_tars=cfg.evict_downloaded_tars,
            clip_seconds=cfg.clip_seconds,
            audio_resolver=audio_resolver,
            tar_downloader=tar_downloader,
            local_audio_shards_dir=cfg.local_audio_shards_dir,
        )
        return rows, pcms_, dsp_ok_, evicted_, time.monotonic() - t0

    def _upload_shard_pair(idx: int, npz_path: Path, meta_path: Path) -> tuple[int, float]:
        t0 = time.monotonic()
        if cfg.upload_to_hf:
            _upload_file_to_hf(npz_path, cfg.hf_repo, f"{cfg.hf_out_prefix}/{npz_path.name}")
            _upload_file_to_hf(meta_path, cfg.hf_repo, f"{cfg.hf_out_prefix}/{meta_path.name}")
        return idx, time.monotonic() - t0

    with ThreadPoolExecutor(max_workers=1) as prefetch_pool, ThreadPoolExecutor(max_workers=1) as upload_pool:
        prefetch_fut = prefetch_pool.submit(_decode_shard_idx, todo_shards[0]) if todo_shards else None
        pending_upload = None

        for pos, s_idx in enumerate(todo_shards):
            t_shard0 = time.monotonic()
            assert prefetch_fut is not None
            chunk_rows, pcms, dsp_ok, evicted, t_dec = prefetch_fut.result()
            total_evicted_tars += len(evicted)
            M = len(chunk_rows)
            tids = [str(r["track_id"]) for r in chunk_rows]
            stems = [str(r["stem"]) for r in chunk_rows]
            packs = [str(r["pack"]) for r in chunk_rows]

            # Immediately prefetch next shard in background while GPU processes current shard!
            if cfg.prefetch_next_shard and pos + 1 < len(todo_shards):
                prefetch_fut = prefetch_pool.submit(_decode_shard_idx, todo_shards[pos + 1])
            else:
                prefetch_fut = None

            log.info(
                "Shard %04d decoded %d tracks in %.1fs (dsp_ok=%d/%d, evicted_tars=%d)",
                s_idx,
                M,
                t_dec,
                int(dsp_ok.sum()),
                M,
                len(evicted),
            )

            # Skip GPU teacher forward on `dsp_ok=False` tracks (zero wasted compute; scatter zeros for failed tracks)
            ok_indices = np.flatnonzero(dsp_ok)
            n_ok = int(ok_indices.size)
            batch_outs: list[dict[str, np.ndarray]] = []
            t_gpu0 = time.monotonic()
            if n_ok > 0:
                ok_pcms = [pcms[int(i)] for i in ok_indices]
                for b_idx, b0 in enumerate(range(0, n_ok, bsz), start=1):
                    t_b0 = time.monotonic()
                    b_res = ext.extract_batch(ok_pcms[b0 : b0 + bsz])
                    if pos == 0 and b_idx == 1 and cfg.one_batch_gate:
                        t_b = max(time.monotonic() - t_b0, 1e-6)
                        nan_keys = [k for k, v in b_res.items() if not np.isfinite(v).all()]
                        if nan_keys:
                            raise RuntimeError(f"ONE_BATCH_GATE FAILED: non-finite teacher outputs in {nan_keys}")
                        vram_gb = 0.0
                        try:
                            import torch

                            if torch.cuda.is_available() and str(cfg.device).startswith("cuda"):
                                vram_gb = float(torch.cuda.max_memory_allocated()) / (1024.0**3)
                        except Exception:
                            pass
                        log.info(
                            "ONE_BATCH_GATE PASS: bsz=%d elapsed=%.2fs throughput=%.2f trk/s max_vram=%.2f GiB nan_keys=0",
                            len(ok_pcms[b0 : b0 + bsz]),
                            t_b,
                            len(ok_pcms[b0 : b0 + bsz]) / t_b,
                            vram_gb,
                        )
                    batch_outs.append(b_res)
                    done_n = min(b0 + bsz, n_ok)
                    if b_idx % 10 == 0 or done_n == n_ok:
                        el = max(time.monotonic() - t_gpu0, 1e-6)
                        log.info(
                            "Shard %04d GPU progress: %d/%d valid tracks (%.2f tracks/s, bsz=%d, skipped_dsp=%d)",
                            s_idx,
                            done_n,
                            n_ok,
                            done_n / el,
                            bsz,
                            M - n_ok,
                        )
            t_gpu = time.monotonic() - t_gpu0
            del pcms
            if (not cfg.prefetch_next_shard) and pos + 1 < len(todo_shards):
                prefetch_fut = prefetch_pool.submit(_decode_shard_idx, todo_shards[pos + 1])

            if batch_outs:
                merged_ok: dict[str, np.ndarray] = {
                    k: np.concatenate([bo[k] for bo in batch_outs], axis=0)
                    for k in batch_outs[0]
                }
                if n_ok == M:
                    merged = merged_ok
                else:
                    merged = {}
                    for k, arr in merged_ok.items():
                        full_arr = np.zeros((M,) + arr.shape[1:], dtype=arr.dtype)
                        full_arr[ok_indices] = arr
                        merged[k] = full_arr
            else:
                merged = {
                    "mulan": np.zeros((M, 512), dtype=np.float32),
                    "clap2_mid": np.zeros((M, 1024), dtype=np.float32),
                    "mert_ep_alf": np.zeros((M, 1024), dtype=np.float32),
                    "mert_groups": np.zeros((M, len(MERT_GROUPS), 1024), dtype=np.float32),
                    "omar_mix_k": np.zeros((M, TEMPORAL_K, 1024), dtype=np.float32),
                    "omar_mix_g": np.zeros((M, len(OMAR_GROUPS), 1024), dtype=np.float32),
                    "omar_stems": np.zeros((M, len(STEM_NAMES), 1024), dtype=np.float32),
                    "dynamics": np.zeros((M, 16), dtype=np.float32),
                    "stem_active": np.zeros((M, TEMPORAL_K, len(STEM_NAMES)), dtype=np.float32),
                }
            masks = compute_teacher_quality_masks(merged, dsp_ok=dsp_ok)

            # Join any prior background upload before queueing the next one
            if pending_upload is not None:
                prev_idx, prev_up_s = pending_upload.result()
                done_shards.add(prev_idx)
                log.info("Shard %04d async HF upload confirmed in %.1fs", prev_idx, prev_up_s)
                pending_upload = None

            t_save0 = time.monotonic()
            npz_p, meta_p = save_teacher_shard(
                out_d,
                s_idx,
                track_ids=tids,
                stems=stems,
                packs=packs,
                embeddings=merged,
                masks=masks,
            )
            t_save = time.monotonic() - t_save0
            if cfg.upload_to_hf:
                pending_upload = upload_pool.submit(_upload_shard_pair, s_idx, npz_p, meta_p)
            else:
                done_shards.add(s_idx)

            t_tot = time.monotonic() - t_shard0
            log.info(
                "Shard %04d ready (tracks=%d, decode=%.1fs, gpu=%.1fs, save=%.1fs, wall=%.1fs, gpu=%.2f trk/s)",
                s_idx,
                M,
                t_dec,
                t_gpu,
                t_save,
                t_tot,
                M / max(t_gpu, 1e-6),
            )
            processed_now += 1

        if pending_upload is not None:
            prev_idx, prev_up_s = pending_upload.result()
            done_shards.add(prev_idx)
            log.info("Shard %04d async HF upload confirmed in %.1fs", prev_idx, prev_up_s)

    assigned_set = set(assigned_shards)
    completed_assigned = sorted(done_shards & assigned_set)
    manifest = {
        "schema_version": TEACHER_SCHEMA_VERSION,
        "manifest_file": manifest_filename,
        "worker_idx": int(cfg.worker_idx),
        "num_workers": int(cfg.num_workers),
        "shard_start": cfg.shard_start,
        "shard_end": cfg.shard_end,
        "assigned_shards": assigned_shards,
        "union_summary": union_summary,
        "leak_report": leak_report,
        "n_shards_total": n_shards,
        "n_shards_assigned": len(assigned_shards),
        "n_shards_completed": len(completed_assigned),
        "n_shards_processed_this_run": processed_now,
        "n_shards_skipped_resume": skipped_resume,
        "n_tars_evicted": total_evicted_tars,
        "completed_shards": completed_assigned,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_p = work_d / manifest_filename
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if cfg.upload_to_hf:
        _upload_file_to_hf(manifest_p, cfg.hf_repo, f"{cfg.hf_out_prefix}/{manifest_filename}")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 3 one-time 4-teacher extraction worker (#550)")
    p.add_argument("--wave3-pack-manifest", default="wave3_pack/wave3_audio_manifest.jsonl")
    p.add_argument("--audio-clean-mask", default="wave3_hygiene/wave3_audio_clean_mask.json")
    p.add_argument("--vocal-boost-manifest", default="wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl")
    p.add_argument("--blocklist", action="append", default=[])
    p.add_argument("--hf-repo", default=HF_CACHE_REPO_DEFAULT)
    p.add_argument(
        "--hf-out-prefix",
        default=None,
        help="HF output prefix (defaults to 'wave4_v2_teachers' with --manifest-jsonl, else 'wave3_v2_teachers')",
    )
    p.add_argument("--work-dir", default="/content/w3_teachers_work")
    p.add_argument("--shard-size", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--clip-seconds", type=float, default=15.0)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--no-normalize-teacher-loudness",
        action="store_true",
        help="Disable Wave-4 -16/-18 dBFS loudness alignment before MuQ-MuLan & MERT-v2-30s (legacy Wave-3 raw path)",
    )
    p.add_argument("--mulan-target-db", type=float, default=-16.0)
    p.add_argument("--mert-target-db", type=float, default=-18.0)
    p.add_argument("--no-auto-download-metadata", action="store_true")
    p.add_argument("--no-evict-tars", action="store_true")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--max-shards", type=int, default=None)
    p.add_argument("--shard-start", type=int, default=None)
    p.add_argument("--shard-end", type=int, default=None)
    p.add_argument("--worker-idx", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--manifest-jsonl", default=None, help="Single-pack JSONL manifest (bypasses Wave-3 3-file union)")
    p.add_argument("--pack-name", default="wave4_expansion")
    p.add_argument("--hf-audio-prefix", default="wave4_expansion/audio_shards")
    p.add_argument("--local-audio-shards-dir", default=None, help="Local directory containing source .tar shards (never evicted)")
    p.add_argument("--one-batch-gate", action="store_true", help="Log & fail-closed verify 1st batch throughput and 0 NaN/Inf")
    p.add_argument("--no-prefetch", action="store_true", help="Disable next-shard RAM prefetch (recommended on unified-memory ROCm)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    args.hf_out_prefix = resolve_teacher_out_prefix(
        args.hf_out_prefix,
        single_manifest_jsonl=args.manifest_jsonl,
    )
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.blocklist:
        blocklists = tuple(args.blocklist)
    elif args.manifest_jsonl:
        blocklists = ("wave4_expansion/wave4_blocklist.json",)
    else:
        blocklists = (
            "wave3_pack/wave3_blocklist.json",
            "wave3_vocal_boost/wave3_vocal_boost_blocklist.json",
        )
    cfg = ExtractionConfig(
        wave3_pack_manifest=args.wave3_pack_manifest,
        audio_clean_mask_json=args.audio_clean_mask,
        vocal_boost_manifest=args.vocal_boost_manifest,
        blocklist_paths=blocklists,
        hf_repo=args.hf_repo,
        hf_out_prefix=args.hf_out_prefix,
        work_dir=args.work_dir,
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        clip_seconds=args.clip_seconds,
        device=args.device,
        normalize_teacher_loudness=not args.no_normalize_teacher_loudness,
        mulan_target_db=args.mulan_target_db,
        mert_target_db=args.mert_target_db,
        strict_collapsed=True,
        auto_download_metadata=not args.no_auto_download_metadata,
        evict_downloaded_tars=not args.no_evict_tars,
        upload_to_hf=not args.no_upload,
        max_shards=args.max_shards,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        worker_idx=args.worker_idx,
        num_workers=args.num_workers,
        single_manifest_jsonl=args.manifest_jsonl,
        pack_name=args.pack_name,
        hf_audio_prefix=args.hf_audio_prefix,
        local_audio_shards_dir=args.local_audio_shards_dir,
        one_batch_gate=bool(args.one_batch_gate),
        prefetch_next_shard=not bool(args.no_prefetch),
    )
    res = run_teacher_extraction(cfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
