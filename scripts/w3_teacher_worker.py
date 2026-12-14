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
import os
import re
import tarfile
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("w3_teacher_worker")

HF_CACHE_REPO_DEFAULT = "hisamiii/eigenrhythm-cache"
HF_TEACHER_PREFIX_DEFAULT = "wave3_v2_teachers"
TEACHER_SCHEMA_VERSION = "w3_v2_teachers_fp16_v1"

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


class ZeroLeakageViolationError(RuntimeError):
    """Raised on startup if ANY union track overlaps held-out eval blocklists."""


# ---------------------------------------------------------------------------
# 1. Text Normalization, Fail-Closed Blocklists & Zero-Leakage Union Loader
# ---------------------------------------------------------------------------

_LIGATURE_TABLE = str.maketrans({
    "œ": "oe",
    "Œ": "oe",
    "æ": "ae",
    "Æ": "ae",
    "ß": "ss",
    "ø": "o",
    "Ø": "o",
    "ł": "l",
    "Ł": "l",
    "đ": "d",
    "Đ": "d",
})
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text_nfkd(text: str | None) -> str:
    """NFKD + ligature folding consistent with `#577` blocklist hygiene (preserving kana dakuten)."""
    if not text:
        return ""
    s = str(text).strip().translate(_LIGATURE_TABLE)
    out_chars: list[str] = []
    for ch in s:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF:
            out_chars.append(ch)
            continue
        decomp = unicodedata.normalize("NFKD", ch)
        out_chars.append("".join(c for c in decomp if unicodedata.category(c) != "Mn"))
    s = "".join(out_chars).lower()
    s = _NON_WORD_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def collapse_artist_text(norm_artist: str) -> str:
    """Space/punctuation-collapsed artist key matching `#577` (`>= 4` ASCII or non-ASCII)."""
    c = norm_artist.replace(" ", "").replace("_", "")
    if not c:
        return ""
    if c.isascii() and len(c) < 4:
        return ""
    return c


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_blocklist_sets(
    blocklist_paths: list[str | Path],
) -> dict[str, set[str]]:
    """Fail-closed loader for eval exclusion sets (`wave3_blocklist.json` & `wave3_vocal_boost_blocklist.json`).

    Raises `FileNotFoundError` immediately if ANY requested blocklist file is missing.
    """
    if not blocklist_paths:
        raise FileNotFoundError("Zero-leakage blocklist_paths cannot be empty")
    resolved: list[Path] = []
    missing: list[str] = []
    for bp in blocklist_paths:
        p = Path(bp)
        if not p.is_file():
            missing.append(str(p))
        else:
            resolved.append(p)
    if missing:
        raise FileNotFoundError(
            f"FAIL-CLOSED: required eval blocklist file(s) missing: {missing}"
        )

    artists: set[str] = set()
    artists_collapsed: set[str] = set()
    artist_titles: set[str] = set()
    art_mbids: set[str] = set()
    rec_mbids: set[str] = set()
    deezer_ids: set[str] = set()
    itunes_ids: set[str] = set()

    for p in resolved:
        doc = json.loads(p.read_text(encoding="utf-8"))
        for key in (
            "audio_blocked_artists",
            "blocked_artists",
            "p6_held_r6_artists",
            "ug1k_catalog_artists",
        ):
            for a in doc.get(key, []):
                na = normalize_text_nfkd(a)
                if na:
                    artists.add(na)
                    ca = collapse_artist_text(na)
                    if ca:
                        artists_collapsed.add(ca)
        for ca in doc.get("blocked_artists_collapsed", []):
            if ca:
                cs = collapse_artist_text(normalize_text_nfkd(str(ca)))
                if cs:
                    artists_collapsed.add(cs)
                artists_collapsed.add(str(ca).strip().lower())
        for key in (
            "audio_blocked_artist_titles",
            "blocked_artist_titles",
            "p6_held_r6_artist_titles",
            "ug1k_catalog_artist_titles",
        ):
            for at in doc.get(key, []):
                s = str(at)
                if "|||" in s:
                    a, t = s.split("|||", 1)
                    artist_titles.add(f"{normalize_text_nfkd(a)}|||{normalize_text_nfkd(t)}")
                else:
                    artist_titles.add(normalize_text_nfkd(s))
        for key in ("audio_blocked_art_mbids", "blocked_artist_mbids"):
            for m in doc.get(key, []):
                if m:
                    art_mbids.add(str(m).strip().lower())
        for key in ("audio_blocked_rec_mbids", "blocked_recording_mbids"):
            for m in doc.get(key, []):
                if m:
                    rec_mbids.add(str(m).strip().lower())
        for did in doc.get("blocked_deezer_artist_ids", []):
            if did is not None:
                deezer_ids.add(str(did).strip())
        for iid in doc.get("blocked_itunes_artist_ids", []):
            if iid is not None:
                itunes_ids.add(str(iid).strip())

    return {
        "artists": artists,
        "artists_collapsed": artists_collapsed,
        "artist_titles": artist_titles,
        "art_mbids": art_mbids,
        "rec_mbids": rec_mbids,
        "deezer_ids": deezer_ids,
        "itunes_ids": itunes_ids,
    }


def _row_blocklist_reason(
    row: dict[str, Any],
    bl: dict[str, set[str]],
    *,
    strict_collapsed: bool = True,
) -> str | None:
    na = normalize_text_nfkd(row.get("norm_artist", ""))
    nt = normalize_text_nfkd(row.get("norm_title", ""))
    if na and na in bl["artists"]:
        return f"blocked_artist:{na}"
    if strict_collapsed and na:
        ca = collapse_artist_text(na)
        if ca and ca in bl["artists_collapsed"]:
            return f"blocked_artist_collapsed:{ca}"
    if na and nt and f"{na}|||{nt}" in bl["artist_titles"]:
        return f"blocked_artist_title:{na}|||{nt}"
    for amb in [row.get("artist_mbid")] + list(row.get("artist_mbids") or []):
        if amb and str(amb).strip().lower() in bl["art_mbids"]:
            return f"blocked_artist_mbid:{amb}"
    rmb = row.get("recording_mbid")
    if rmb and str(rmb).strip().lower() in bl["rec_mbids"]:
        return f"blocked_recording_mbid:{rmb}"
    did = row.get("deezer_artist_id")
    if did is not None and str(did).strip() in bl["deezer_ids"]:
        return f"blocked_deezer_artist_id:{did}"
    iid = row.get("itunes_artist_id")
    if iid is not None and str(iid).strip() in bl["itunes_ids"]:
        return f"blocked_itunes_artist_id:{iid}"
    return None


def build_wave3_union_manifest(
    wave3_pack_manifest: str | Path,
    audio_clean_mask_json: str | Path,
    vocal_boost_manifest: str | Path,
    *,
    filter_blocklist_paths: list[str | Path] | None = None,
    strict_collapsed: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact deterministic union of `#576` clean `wave3_pack` + `#577` `wave3_vocal_boost`.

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
    n_pack_kept = 0
    n_pack_masked = 0
    n_vb_kept = 0
    n_dup_skipped = 0
    n_blocklist_filtered = 0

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
        item = dict(row)
        item["pack"] = "wave3_vocal_boost"
        item["hf_shard_path"] = f"wave3_vocal_boost/audio_shards/{row['shard']}"
        union.append(item)
        n_vb_kept += 1

    # Deterministic shard-grouped ordering for single-pass sequential tar streaming
    union.sort(key=lambda r: (r["pack"], str(r["shard"]), str(r["stem"])))

    summary = {
        "n_wave3_pack_raw": len(raw_pack),
        "n_wave3_pack_kept": n_pack_kept,
        "n_wave3_pack_masked_out": n_pack_masked,
        "n_vocal_boost_raw": len(raw_vb),
        "n_vocal_boost_kept": n_vb_kept,
        "n_cross_pack_dups_skipped": n_dup_skipped,
        "n_blocklist_filtered": n_blocklist_filtered,
        "strict_collapsed": bool(strict_collapsed),
        "n_union_total": len(union),
    }
    return union, summary


def assert_zero_eval_overlap(
    union_rows: list[dict[str, Any]],
    blocklist_paths: list[str | Path],
    *,
    strict_collapsed: bool = True,
) -> dict[str, Any]:
    """Startup fail-closed gate: assert 0 overlap across exact, NFKD, collapsed, MBID, & artist IDs.

    Raises `FileNotFoundError` if ANY requested blocklist is missing, and
    `ZeroLeakageViolationError` immediately if ANY overlap is detected.
    """
    bl = load_blocklist_sets(list(blocklist_paths))
    hits: list[dict[str, str]] = []

    for row in union_rows:
        reason = _row_blocklist_reason(row, bl, strict_collapsed=strict_collapsed)
        if reason is not None:
            hits.append({
                "stem": str(row.get("stem", "")),
                "track_id": str(row.get("track_id", "")),
                "pack": str(row.get("pack", "")),
                "reason": reason,
            })
            if len(hits) >= 20:
                break

    if hits:
        sample = "; ".join(f"{h['stem']}({h['reason']})" for h in hits[:5])
        raise ZeroLeakageViolationError(
            f"ZERO-LEAKAGE ABORT: detected >= {len(hits)} eval-blocklist overlaps in Wave 3 union! Examples: {sample}"
        )

    return {
        "passed": True,
        "n_checked": len(union_rows),
        "n_overlaps": 0,
        "strict_collapsed": bool(strict_collapsed),
        "blocklist_files": [str(Path(p)) for p in blocklist_paths],
        "n_blocked_artists": len(bl["artists"]),
        "n_blocked_artists_collapsed": len(bl["artists_collapsed"]),
        "n_blocked_artist_titles": len(bl["artist_titles"]),
    }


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


class TeacherWhitener:
    """Zero-leakage training-split-only centering + PC1 drop whitener for `OMAR-RQ` & `MERT` targets.

    Removes anisotropic cone bias (global mean + dominant PC1 loudness/hubness axis) strictly fit
    on training-split valid vectors only, then L2-renormalizes.
    """

    def __init__(self, drop_pc1: bool = True):
        self.drop_pc1 = bool(drop_pc1)
        self.stats: dict[str, dict[str, np.ndarray]] = {}

    def fit_key(self, key: str, train_vecs: np.ndarray, valid_mask: np.ndarray | None = None) -> None:
        x = np.asarray(train_vecs, dtype=np.float32)
        D = x.shape[-1]
        flat = x.reshape(-1, D)
        fin = np.all(np.isfinite(flat), axis=1) & (np.linalg.norm(np.where(np.isfinite(flat), flat, 0.0), axis=1) > 1e-6)
        if valid_mask is not None:
            vm = np.broadcast_to(np.asarray(valid_mask, dtype=bool), x.shape[:-1]).reshape(-1)
            fin = fin & vm
        valid_x = flat[fin]
        if valid_x.shape[0] < 4:
            self.stats[key] = {
                "mean": np.zeros((D,), dtype=np.float32),
                "pc1": np.zeros((D,), dtype=np.float32),
            }
            return
        mu = valid_x.mean(axis=0, dtype=np.float64).astype(np.float32)
        xc = (valid_x - mu).astype(np.float32)
        pc1 = np.zeros((D,), dtype=np.float32)
        if self.drop_pc1:
            # Top right singular vector via fast randomized / thin SVD on <= 16k subsample
            sub = xc if xc.shape[0] <= 16_384 else xc[:: max(1, xc.shape[0] // 16_384)]
            _u, _s, vt = np.linalg.svd(sub, full_matrices=False)
            pc1 = vt[0].astype(np.float32)
            pc1_n = float(np.linalg.norm(pc1))
            if pc1_n > 1e-8:
                pc1 = pc1 / pc1_n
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
        if self.drop_pc1 and float(np.linalg.norm(pc1)) > 1e-6:
            proj = np.sum(y * pc1, axis=-1, keepdims=True) * pc1
            y = y - proj
        norms = np.linalg.norm(y, axis=-1, keepdims=True)
        y = y / np.maximum(norms, 1e-6)
        return np.where(fin & orig_nz, y, 0.0).astype(np.float32)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        for k, d in self.stats.items():
            payload[f"{k}__mean"] = d["mean"]
            payload[f"{k}__pc1"] = d["pc1"]
        np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path, *, drop_pc1: bool = True) -> TeacherWhitener:
        w = cls(drop_pc1=drop_pc1)
        with np.load(Path(path), allow_pickle=False) as z:
            keys = sorted({f.rsplit("__", 1)[0] for f in z.files if "__" in f})
            for k in keys:
                w.stats[k] = {"mean": z[f"{k}__mean"].astype(np.float32), "pc1": z[f"{k}__pc1"].astype(np.float32)}
        return w


def _embedding_validity_mask(
    arr: np.ndarray,
    *,
    min_norm: float = 1e-4,
    max_norm: float = 500.0,
    hubness_cos_thresh: float = 0.985,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(valid_mask, hubness_outlier_mask)` for `(N, ..., D)` embedding array."""
    x = np.asarray(arr, dtype=np.float32)
    N = x.shape[0]
    flat = x.reshape(N, -1)
    finite = np.all(np.isfinite(flat), axis=1)

    vec = x if x.ndim == 2 else x.reshape(N, -1, x.shape[-1]).mean(axis=1)
    vec_safe = np.where(np.isfinite(vec), vec, 0.0)
    norms = np.linalg.norm(vec_safe, axis=-1)
    norm_ok = (norms > float(min_norm)) & (norms <= float(max_norm))
    ok = finite & norm_ok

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
            ok, hub = _embedding_validity_mask(shard_arrays[arr_key], hubness_cos_thresh=hubness_cos_thresh)
            if head_key == "mert" and "mert_groups" in shard_arrays:
                ok_g, _ = _embedding_validity_mask(shard_arrays["mert_groups"], hubness_cos_thresh=1.01)
                ok = ok & ok_g
            if head_key == "omar_mix" and "omar_mix_g" in shard_arrays:
                ok_g, _ = _embedding_validity_mask(shard_arrays["omar_mix_g"], hubness_cos_thresh=1.01)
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
            ok_s, _ = _embedding_validity_mask(st_s, hubness_cos_thresh=1.01)
            active_s = sa_chunk[:, s] >= float(stem_active_thresh)
            stem_valid[:, s] = base_ok & sa_fin & ok_s & active_s

        masks["stem_valid_mask"] = stem_valid
        masks["valid_stem_active"] = base_ok & sa_fin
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
    mono24_raw: np.ndarray,
    stems_24: np.ndarray,
    *,
    temporal_k: int = TEMPORAL_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `dynamics_16` (`dynamics[:, 8] == mix_db`), chunk `stem_active`, and `(N, K, 4)` gates.

    Converts numpy arrays to `torch.Tensor` BEFORE calling `compute_chunk_dynamics`
    (`encoders_v2.py:90-118`) and returns clean float32/bool numpy arrays.
    """
    import torch

    from eigenrhythm.audio.encoders_v2 import compute_chunk_dynamics

    mix_t = torch.from_numpy(np.ascontiguousarray(mono24_raw, dtype=np.float32))
    stems_t = torch.from_numpy(np.ascontiguousarray(stems_24, dtype=np.float32))
    dyn_t, stem_active_t = compute_chunk_dynamics(mix_t, stems_t)
    dyn_16 = dyn_t.detach().cpu().numpy().astype(np.float32)
    stem_active_chunk = stem_active_t.detach().cpu().numpy().astype(np.bool_)

    N, n24 = mono24_raw.shape
    seg_len = max(1, n24 // int(temporal_k))
    stem_active_k = np.zeros((N, int(temporal_k), 4), dtype=np.float32)
    for k_i in range(int(temporal_k)):
        s0 = k_i * seg_len
        s1 = n24 if k_i == int(temporal_k) - 1 else (k_i + 1) * seg_len
        mix_rms_k = np.sqrt(np.mean(mono24_raw[:, s0:s1] ** 2, axis=-1, keepdims=True) + 1e-12)
        st_rms_k = np.sqrt(np.mean(stems_24[:, :, s0:s1] ** 2, axis=-1) + 1e-12)
        rel = st_rms_k / np.maximum(mix_rms_k, 1e-4)
        act = ((st_rms_k >= 0.012) & (rel >= 0.055)).astype(np.float32)
        stem_active_k[:, k_i, :] = np.clip(0.5 * act + 0.5 * np.clip(rel / 0.25, 0.0, 1.0), 0.0, 1.0)
    stem_active_k *= stem_active_chunk[:, None, :].astype(np.float32)
    return dyn_16, stem_active_chunk, stem_active_k


def extract_omar_mix_and_stems(
    omar_model: Any,
    mono24_raw: np.ndarray,
    stems_24: np.ndarray,
    stem_active_chunk: np.ndarray,
    *,
    device: str = "cpu",
    temporal_k: int = TEMPORAL_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `omar_mix_k (N, K, 1024)`, `omar_mix_g (N, 3, 1024)`, `omar_stems (N, 4, 1024)`.

    Strictly honors `omar_rq.extract_embeddings(wav, layers=set(range(24)))` output layout:
    **`(L=24, B, T_25, D=1024)`** (layer axis = 0, batch axis = 1, time axis = 2, dim = 3).
    """
    import torch
    import torch.nn.functional as F

    N = int(mono24_raw.shape[0])
    mono24_norm = np.stack([_rms_norm_c1_softclip(mono24_raw[i]) for i in range(N)], axis=0)

    with torch.no_grad():
        h_mix = omar_model.extract_embeddings(
            torch.from_numpy(mono24_norm).to(device), layers=set(range(24))
        ).float()
        if h_mix.ndim != 4 or h_mix.shape[0] != 24 or h_mix.shape[1] != N:
            raise ValueError(
                f"Expected OMAR-RQ embeddings shape (24, {N}, T, D), got {tuple(h_mix.shape)}"
            )
        D = int(h_mix.shape[-1])
        # Slice along layer axis 0 (NOT batch axis 1!) -> (N, G=3, T_25, D)
        g_mix = torch.stack(
            [h_mix[lo : hi + 1].mean(dim=0) for lo, hi in OMAR_GROUPS],
            dim=1,
        )
        omar_mix_g = F.normalize(g_mix.mean(dim=2), dim=-1).cpu().numpy()  # (N, 3, D)
        mix_seq = g_mix.mean(dim=1)  # (N, T_25, D)
        splits = torch.tensor_split(mix_seq, int(temporal_k), dim=1)
        omar_mix_k = F.normalize(
            torch.stack([sp.mean(dim=1) for sp in splits], dim=1), dim=-1
        ).cpu().numpy()  # (N, K, D)

        omar_stems = np.zeros((N, 4, D), dtype=np.float32)
        for s in range(4):
            act_idx = np.flatnonzero(stem_active_chunk[:, s] > 0)
            if len(act_idx) == 0:
                continue
            s_wav = np.stack([_rms_norm_c1_softclip(stems_24[i, s]) for i in act_idx], axis=0)
            hs_s = omar_model.extract_embeddings(
                torch.from_numpy(s_wav).to(device), layers=set(range(24))
            ).float()
            if hs_s.ndim != 4 or hs_s.shape[0] != 24 or hs_s.shape[1] != len(act_idx):
                raise ValueError(
                    f"Expected OMAR-RQ stem embeddings shape (24, {len(act_idx)}, T, {D}), got {tuple(hs_s.shape)}"
                )
            # Mean over layers (dim=0) and time (dim=2) -> (B_active, D)
            st_pool = F.normalize(hs_s.mean(dim=(0, 2)), dim=-1).cpu().numpy()
            omar_stems[act_idx, s] = st_pool

    return omar_mix_k.astype(np.float32), omar_mix_g.astype(np.float32), omar_stems.astype(np.float32)


class Wave3TeacherExtractor:
    """One-time GPU extractor for `MERT-v2-30s`, `CLAP2-L [7..10]`, `MuQ-MuLan`, `OMAR-RQ + htdemucs_ft`."""

    def __init__(self, device: str = "cuda", *, batch_size: int = 16, clip_seconds: float = 15.0):
        self.device = device
        self.batch_size = int(batch_size)
        self.clip_seconds = float(clip_seconds)
        self._mert = None
        self._clap = None
        self._clap_preproc = None
        self._clap_blocks = None
        self._mulan = None
        self._omar = None
        self._demucs = None
        self._resamp_24_to_32 = None
        self._resamp_24_to_44 = None
        self._resamp_44_to_24 = None

    def _ensure_models(self) -> None:
        import torch

        os.environ.setdefault("USE_HUB_KERNELS", "0")
        if self.device.startswith("cuda"):
            if getattr(torch.version, "hip", None) is not None:
                torch.backends.cudnn.enabled = False
            else:
                torch.set_float32_matmul_precision("high")
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            if self._resamp_24_to_32 is None:
                try:
                    import torchaudio

                    self._resamp_24_to_32 = torchaudio.transforms.Resample(24_000, 32_000).to(self.device).eval()
                    self._resamp_24_to_44 = torchaudio.transforms.Resample(24_000, 44_100).to(self.device).eval()
                    self._resamp_44_to_24 = torchaudio.transforms.Resample(44_100, 24_000).to(self.device).eval()
                except Exception as exc:
                    log.warning("torchaudio GPU resampler unavailable (%s); falling back to scipy resample_poly", exc)

        import open_clip
        from demucs.pretrained import get_model as get_demucs_model
        from muq import MuQMuLan
        from omar_rq import get_model as get_omar_model
        from transformers import AutoModel

        if self._mert is None:
            log.info("loading %s ...", MERT_V2_MODEL_ID)
            self._mert = AutoModel.from_pretrained(MERT_V2_MODEL_ID, trust_remote_code=True).to(self.device).eval()

        if self._clap is None:
            log.info("loading %s (mid-layers %s) ...", CLAP2_MODEL_ID, CLAP2_MID_LAYERS)
            mdl, pre_raw = open_clip.create_model_from_pretrained(f"hf-hub:{CLAP2_MODEL_ID}")
            try:
                pre = pre_raw()
            except TypeError:
                pre = pre_raw
            self._clap = mdl.to(self.device).eval()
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

        if self._mulan is None:
            log.info("loading %s ...", MULAN_MODEL_ID)
            self._mulan = MuQMuLan.from_pretrained(MULAN_MODEL_ID).to(self.device).eval()

        if self._omar is None:
            log.info("loading %s ...", OMAR_MODEL_ID)
            self._omar = get_omar_model(model_id=OMAR_MODEL_ID, device=self.device).eval()

        if self._demucs is None:
            log.info("loading %s ...", DEMUCS_MODEL_ID)
            self._demucs = get_demucs_model(DEMUCS_MODEL_ID).to(self.device).eval()

    def extract_batch(self, stereo_24k_list: list[np.ndarray]) -> dict[str, np.ndarray]:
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

        st24 = np.zeros((N, 2, n24), dtype=np.float32)
        for i, pcm in enumerate(stereo_24k_list):
            t = pcm.shape[0]
            if t >= n24:
                s0 = (t - n24) // 2
                seg = pcm[s0 : s0 + n24]
            else:
                seg = np.pad(pcm, ((0, n24 - t), (0, 0)))
            st24[i] = seg.T

        mono24_raw = st24.mean(axis=1)

        # 1. MERT-v2-30s (raw unstandardized 24 kHz mono float32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            x_mert = torch.from_numpy(mono24_raw).to(self.device)
            m_out = self._mert(input_values=x_mert, output_hidden_states=True)
            hs_list = list(m_out.hidden_states[-24:])
            hs_np = torch.stack([h.float().cpu() for h in hs_list], dim=1).numpy()
        mert_ep_alf = apply_ep_alf_frozen_np(hs_np, n_segments=TEMPORAL_K)
        mert_groups = np.stack(
            [hs_np[:, lo : hi + 1].mean(axis=(1, 2)) for lo, hi in MERT_GROUPS],
            axis=1,
        ).astype(np.float32)
        mert_groups = mert_groups / np.maximum(np.linalg.norm(mert_groups, axis=-1, keepdims=True), 1e-6)

        # 2. CLAP2-L mid-layers [7,8,9,10] + EP/ALF
        clap_items: list[dict[str, torch.Tensor]] = []
        if self._resamp_24_to_32 is not None:
            with torch.no_grad():
                w32_batch = self._resamp_24_to_32(torch.from_numpy(mono24_raw).to(self.device)).float().cpu().numpy()
        else:
            w32_batch = None
        for i in range(N):
            if w32_batch is not None:
                w32 = w32_batch[i]
            else:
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
            clap_batch[k] = pad_sequence(vals, batch_first=True).to(self.device)

        captured: dict[int, torch.Tensor] = {}
        hooks = []
        n_blk = len(self._clap_blocks)
        layer_ids = CLAP2_MID_LAYERS if n_blk <= 16 else (16, 18, 20, 22)
        for li in layer_ids:
            def _make_hook(idx: int):
                def _fn(_mod, _inp, out):
                    t_out = out[0] if isinstance(out, tuple) else out
                    captured[idx] = t_out.detach().float().cpu()
                return _fn
            hooks.append(self._clap_blocks[li].register_forward_hook(_make_hook(li)))
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                _ = self._clap.encode_audio(clap_batch, normalize=True)
        finally:
            for hk in hooks:
                hk.remove()
        c_states = []
        for li in layer_ids:
            t = captured[li]
            if t.ndim == 3 and t.shape[0] != N and t.shape[1] == N:
                t = t.transpose(0, 1)
            c_states.append(t)
        clap_hs = torch.stack(c_states, dim=1).numpy()
        clap2_mid = apply_ep_alf_frozen_np(clap_hs, n_segments=TEMPORAL_K)

        # 3. MuQ-MuLan (2x 10s overlapping windows -> 512-d)
        n10 = min(n24, 240_000)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            xm = torch.from_numpy(mono24_raw).to(self.device)
            lat1 = self._mulan.mulan_module.get_audio_latents(xm[:, :n10]).float()
            lat2 = self._mulan.mulan_module.get_audio_latents(xm[:, -n10:]).float()
            mulan = F.normalize(lat1 + lat2, dim=-1, eps=1e-8).cpu().numpy()

        # 4. htdemucs_ft stems + compute_chunk_dynamics BEFORE RMS-norm!
        if self._resamp_24_to_44 is not None and self._resamp_44_to_24 is not None:
            with torch.no_grad():
                st44_t = self._resamp_24_to_44(torch.from_numpy(st24).to(self.device)).float()
                if st44_t.shape[-1] > n44:
                    st44_t = st44_t[..., :n44]
                elif st44_t.shape[-1] < n44:
                    st44_t = F.pad(st44_t, (0, n44 - st44_t.shape[-1]))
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
                stems_24_t = self._resamp_44_to_24(stems_mono44_t).float()
                if stems_24_t.shape[-1] > n24:
                    stems_24_t = stems_24_t[..., :n24]
                elif stems_24_t.shape[-1] < n24:
                    stems_24_t = F.pad(stems_24_t, (0, n24 - stems_24_t.shape[-1]))
                stems_24 = stems_24_t.cpu().numpy().astype(np.float32)
        else:
            st44 = np.zeros((N, 2, n44), dtype=np.float32)
            for i in range(N):
                for ch in range(2):
                    r44 = resample_poly(st24[i, ch], 147, 80).astype(np.float32)
                    st44[i, ch, : min(n44, len(r44))] = r44[:n44]
            with torch.no_grad():
                sep = apply_model(
                    self._demucs,
                    torch.from_numpy(st44).to(self.device),
                    shifts=0,
                    split=True,
                    overlap=0.25,
                    progress=False,
                    device=self.device,
                )
            stems_mono44 = sep.mean(dim=2).float().cpu().numpy()
            stems_24 = np.zeros((N, 4, n24), dtype=np.float32)
            for i in range(N):
                for s in range(4):
                    r24 = resample_poly(stems_mono44[i, s], 80, 147).astype(np.float32)
                    stems_24[i, s, : min(n24, len(r24))] = r24[:n24]

        dyn_16, stem_active_chunk, stem_active_k = extract_dynamics_and_gates(mono24_raw, stems_24)

        # 5. OMAR-RQ mix + 4 stems with exact (24, B, T, 1024) layout
        omar_mix_k, omar_mix_g, omar_stems = extract_omar_mix_and_stems(
            self._omar,
            mono24_raw,
            stems_24,
            stem_active_chunk,
            device=self.device,
            temporal_k=TEMPORAL_K,
        )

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
    hf_out_prefix: str = HF_TEACHER_PREFIX_DEFAULT
    work_dir: str = "/content/w3_teachers_work"
    shard_size: int = 2000
    batch_size: int = 16
    clip_seconds: float = 15.0
    device: str = "cuda"
    strict_collapsed: bool = True
    auto_download_metadata: bool = True
    evict_downloaded_tars: bool = True
    upload_to_hf: bool = True
    max_shards: int | None = None
    shard_start: int | None = None
    shard_end: int | None = None
    worker_idx: int = 0
    num_workers: int = 1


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
        done: set[int] = set()
        pat = re.compile(rf"^{re.escape(hf_prefix)}/teacher_shard_(\d+)\.json$")
        for fn in files:
            m = pat.match(fn)
            if m:
                done.add(int(m.group(1)))
        return done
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
) -> tuple[list[np.ndarray], np.ndarray, list[Path]]:
    """Decode all tracks in `chunk_rows`, opening each `.tar` ONCE per tar file and evicting when finished."""
    from scripts.clean_wave3_data import analyze_pcm_dsp

    M = len(chunk_rows)
    pcms: list[np.ndarray | None] = [None] * M
    dsp_ok = np.zeros(M, dtype=bool)
    evicted_tars: list[Path] = []
    fallback_zeros = np.zeros((int(round(clip_seconds * 24_000)), 2), dtype=np.float32)

    if audio_resolver is not None:
        for i, row in enumerate(chunk_rows):
            try:
                pcm, sr = audio_resolver(row)
                dsp_res = analyze_pcm_dsp(pcm, sr)
                dsp_ok[i] = bool(dsp_res["ok"])
                pcms[i] = pcm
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
    for hf_tar_path, row_indices in by_tar.items():
        if tar_downloader is not None:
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

        n24_clip = int(round(clip_seconds * 24_000))

        def _decode_one(item: tuple[list[int], bytes]) -> tuple[list[int], np.ndarray, bool]:
            ris, raw_b = item
            try:
                pcm, sr = _decode_opus_bytes(raw_b, target_sr=24_000, max_seconds=30.0)
                dsp_res = analyze_pcm_dsp(pcm, sr)
                ok = bool(dsp_res["ok"])
                # Trim to middle clip_seconds AFTER full-clip DSP check (bit-identical to extract_batch slice, 2x less RAM)
                t = pcm.shape[0]
                if t > n24_clip:
                    s0 = (t - n24_clip) // 2
                    pcm = np.ascontiguousarray(pcm[s0 : s0 + n24_clip])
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
        if evict_downloaded_tars and cur_shard_idx >= tar_last_shard_idx.get(hf_tar_path, cur_shard_idx):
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
    work_d = Path(cfg.work_dir)
    out_d = work_d / "shards"
    meta_d = work_d / "meta_cache"
    out_d.mkdir(parents=True, exist_ok=True)

    # 0. Auto-download missing manifests/clean-mask/blocklists from HF cache when enabled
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
        "Union verified ZERO-LEAKAGE (strict_collapsed=%s): %d total tracks (wave3_pack=%d, vocal_boost=%d, filtered=%d).",
        cfg.strict_collapsed,
        union_summary["n_union_total"],
        union_summary["n_wave3_pack_kept"],
        union_summary["n_vocal_boost_kept"],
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
        device=cfg.device, batch_size=cfg.batch_size, clip_seconds=cfg.clip_seconds
    )

    processed_now = 0
    skipped_resume = 0
    total_evicted_tars = 0

    for s_idx in assigned_shards:
        if cfg.max_shards is not None and processed_now >= int(cfg.max_shards):
            break
        if s_idx in done_shards:
            skipped_resume += 1
            continue

        chunk_rows = union_rows[s_idx * shard_sz : (s_idx + 1) * shard_sz]
        M = len(chunk_rows)
        tids = [str(r["track_id"]) for r in chunk_rows]
        stems = [str(r["stem"]) for r in chunk_rows]
        packs = [str(r["pack"]) for r in chunk_rows]

        t_shard0 = time.monotonic()
        pcms, dsp_ok, evicted = _decode_chunk_rows_streaming(
            chunk_rows,
            hf_repo=cfg.hf_repo,
            tar_dir=work_d / "tars",
            tar_last_shard_idx=tar_last_shard_idx,
            cur_shard_idx=s_idx,
            evict_downloaded_tars=cfg.evict_downloaded_tars,
            clip_seconds=cfg.clip_seconds,
            audio_resolver=audio_resolver,
            tar_downloader=tar_downloader,
        )
        t_dec = time.monotonic() - t_shard0
        total_evicted_tars += len(evicted)
        log.info(
            "Shard %04d decoded %d tracks in %.1fs (dsp_ok=%d/%d, evicted_tars=%d)",
            s_idx,
            M,
            t_dec,
            int(dsp_ok.sum()),
            M,
            len(evicted),
        )

        bsz = max(1, int(cfg.batch_size))
        batch_outs: list[dict[str, np.ndarray]] = []
        t_gpu0 = time.monotonic()
        for b_idx, b0 in enumerate(range(0, M, bsz), start=1):
            batch_outs.append(ext.extract_batch(pcms[b0 : b0 + bsz]))
            done_n = min(b0 + bsz, M)
            if b_idx % 25 == 0 or done_n == M:
                el = max(time.monotonic() - t_gpu0, 1e-6)
                log.info(
                    "Shard %04d GPU progress: %d/%d tracks (%.2f tracks/s)",
                    s_idx,
                    done_n,
                    M,
                    done_n / el,
                )
        t_gpu = time.monotonic() - t_gpu0

        merged: dict[str, np.ndarray] = {
            k: np.concatenate([bo[k] for bo in batch_outs], axis=0)
            for k in batch_outs[0]
        }
        masks = compute_teacher_quality_masks(merged, dsp_ok=dsp_ok)
        t_up0 = time.monotonic()
        npz_p, meta_p = save_teacher_shard(
            out_d,
            s_idx,
            track_ids=tids,
            stems=stems,
            packs=packs,
            embeddings=merged,
            masks=masks,
        )
        if cfg.upload_to_hf:
            _upload_file_to_hf(npz_p, cfg.hf_repo, f"{cfg.hf_out_prefix}/{npz_p.name}")
            _upload_file_to_hf(meta_p, cfg.hf_repo, f"{cfg.hf_out_prefix}/{meta_p.name}")
        t_up = time.monotonic() - t_up0
        t_tot = time.monotonic() - t_shard0
        log.info(
            "Shard %04d complete (tracks=%d, decode=%.1fs, gpu=%.1fs, save+upload=%.1fs, total=%.1fs, end2end=%.2f trk/s, gpu=%.2f trk/s)",
            s_idx,
            M,
            t_dec,
            t_gpu,
            t_up,
            t_tot,
            M / max(t_tot, 1e-6),
            M / max(t_gpu, 1e-6),
        )
        processed_now += 1
        done_shards.add(s_idx)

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
    p.add_argument("--hf-out-prefix", default=HF_TEACHER_PREFIX_DEFAULT)
    p.add_argument("--work-dir", default="/content/w3_teachers_work")
    p.add_argument("--shard-size", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--clip-seconds", type=float, default=15.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-auto-download-metadata", action="store_true")
    p.add_argument("--no-evict-tars", action="store_true")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--max-shards", type=int, default=None)
    p.add_argument("--shard-start", type=int, default=None)
    p.add_argument("--shard-end", type=int, default=None)
    p.add_argument("--worker-idx", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    blocklists = tuple(args.blocklist) if args.blocklist else (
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
        strict_collapsed=True,
        auto_download_metadata=not args.no_auto_download_metadata,
        evict_downloaded_tars=not args.no_evict_tars,
        upload_to_hf=not args.no_upload,
        max_shards=args.max_shards,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        worker_idx=args.worker_idx,
        num_workers=args.num_workers,
    )
    res = run_teacher_extraction(cfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
