#!/usr/bin/env python3
"""Wave 3 One-Time Multi-Teacher Extraction Worker (`#550`).

Extracts all 4 `#573` promoted teachers ONCE over the exact zero-leakage union of:
  - `#576` clean `wave3_pack` (`102,271` kept tracks via `wave3_audio_clean_mask.json`)
  - `#577` `wave3_vocal_boost` (`9,462` tracks via `wave3_vocal_boost_manifest.jsonl`)
  = `~111,733` zero-leakage tracks (asserting `0` eval overlap on startup before decoding a single clip).

Promoted `#573` teacher ensemble:
  1. `m-a-p/MERT-v2-30s` (24 kHz mono, raw unstandardized float32) -> 24 layers -> `EP/ALF` (`1024-d`)
     + 3 depth-group means (`3 x 1024-d`).
  2. `laion/clap2-large-audioxl-s1B` (32 kHz mono, `-16 dBFS` C1 soft-clip) -> mid-layers `[7,8,9,10]`
     hooks -> `EP/ALF` (`1024-d`).
  3. `OpenMuQ/MuQ-MuLan-large` (24 kHz mono, 2x overlapping 10s windows) -> `512-d`.
  4. `htdemucs_ft` (44.1 kHz stereo -> 4 stems `drums, bass, other, vocals` -> 24 kHz mono) +
     `compute_chunk_dynamics` BEFORE RMS-norm (`dynamics[:, 8] == mix_db`!) + `stem_active (K=6, 4)` +
     `mtg-upf/omar-rq-multifeature-25hz-fsq` (24 kHz `-16 dBFS` RMS-norm) -> factorized compact
     `omar_mix_k (K=6, 1024)`, `omar_mix_g (G=3, 1024)`, and `omar_stems (4, 1024)`.

Saves resume-safe compact `fp16` shards (~2-3 GB total across all ~111.7k tracks) + per-head
validity / outlier / non-vocal failure masks incrementally to:
    `hisamiii/eigenrhythm-cache/wave3_v2_teachers/`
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
# 1. Text Normalization & Zero-Leakage Union Loader (#576 + #577)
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
        # Preserve Japanese katakana/hiragana dakuten/handakuten blocks cleanly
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


def build_wave3_union_manifest(
    wave3_pack_manifest: str | Path,
    audio_clean_mask_json: str | Path,
    vocal_boost_manifest: str | Path,
    *,
    filter_blocklist_paths: list[str | Path] | None = None,
    strict_collapsed: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact deterministic union of `#576` clean `wave3_pack` + `#577` `wave3_vocal_boost`.

    When `filter_blocklist_paths` is supplied, deterministically drops any track matching the
    hardened NFKD/ligature/MBID/ID eval blocklists (e.g. legacy diacritic leaks in `wave3_pack`)
    and records `n_blocklist_filtered` in `summary_stats`. `assert_zero_eval_overlap` should
    still be called unconditionally afterwards as a fail-closed startup gate.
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

    # Deterministic shard-grouped ordering for sequential tar streaming
    union.sort(key=lambda r: (r["pack"], str(r["shard"]), str(r["stem"])))

    summary = {
        "n_wave3_pack_raw": len(raw_pack),
        "n_wave3_pack_kept": n_pack_kept,
        "n_wave3_pack_masked_out": n_pack_masked,
        "n_vocal_boost_raw": len(raw_vb),
        "n_vocal_boost_kept": n_vb_kept,
        "n_cross_pack_dups_skipped": n_dup_skipped,
        "n_blocklist_filtered": n_blocklist_filtered,
        "n_union_total": len(union),
    }
    return union, summary


def load_blocklist_sets(
    blocklist_paths: list[str | Path],
) -> dict[str, set[str]]:
    """Load unified eval exclusion sets from `wave3_blocklist.json` and/or `wave3_vocal_boost_blocklist.json`."""
    artists: set[str] = set()
    artists_collapsed: set[str] = set()
    artist_titles: set[str] = set()
    art_mbids: set[str] = set()
    rec_mbids: set[str] = set()
    deezer_ids: set[str] = set()
    itunes_ids: set[str] = set()

    for bp in blocklist_paths:
        p = Path(bp)
        if not p.exists():
            continue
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
    strict_collapsed: bool = False,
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


def assert_zero_eval_overlap(
    union_rows: list[dict[str, Any]],
    blocklist_paths: list[str | Path],
    *,
    strict_collapsed: bool = False,
) -> dict[str, Any]:
    """Startup hard gate: assert 0 overlap between training union tracks and eval blocklists.

    Raises `ZeroLeakageViolationError` immediately if ANY overlap is detected.
    Note: `strict_collapsed=True` also enforces space-collapsed artist matching across all tracks.
    """
    existing = [Path(p) for p in blocklist_paths if Path(p).exists()]
    if not existing:
        raise FileNotFoundError(
            f"Zero-leakage startup assertion requires at least one existing blocklist JSON; got {blocklist_paths}"
        )
    bl = load_blocklist_sets(existing)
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
        "blocklist_files": [str(p) for p in existing],
        "n_blocked_artists": len(bl["artists"]),
        "n_blocked_artist_titles": len(bl["artist_titles"]),
    }


# ---------------------------------------------------------------------------
# 2. Deterministic EP/ALF Pooling (#573) & Per-Head Quality / Failure Masks
# ---------------------------------------------------------------------------


def apply_ep_alf_frozen_np(hs: np.ndarray, n_segments: int = TEMPORAL_K) -> np.ndarray:
    """Exact `#573` Wave 2B A07 deterministic `EP/ALF` pooling on `(N, L, T, D)` -> `(N, D)` fp32.

    1. L2-normalize every token along `axis=-1` (critical: `MERT-v2` raw `||h|| ~ 40`).
    2. ALF: temporal RMS deviation from layer time-mean -> z-score across layers -> clip `[-4, 4]`
       -> softmax across layers -> fused `(N, T, D)`.
    3. EP: split into `n_segments` windows -> within each segment compute L2 deviation from
       segment mean -> z-score across segment tokens -> clip `[-4, 4]` -> softmax -> weighted sum
       -> mean across segments -> L2-normalize `(N, D)`.
    """
    x = np.asarray(hs, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"Expected 4D (N, L, T, D) hidden states, got shape {x.shape}")
    N, L, T, D = x.shape

    # 1. Token L2-normalization
    tok_norm = np.linalg.norm(x, axis=-1, keepdims=True)
    x_n = x / np.maximum(tok_norm, 1e-6)

    # 2. ALF across layers
    layer_mean = x_n.mean(axis=2, keepdims=True)  # (N, L, 1, D)
    dev = np.linalg.norm(x_n - layer_mean, axis=-1)  # (N, L, T)
    if L > 1:
        dev_m = dev.mean(axis=1, keepdims=True)
        dev_s = np.maximum(dev.std(axis=1, keepdims=True), 1e-6)
        z_l = np.clip((dev - dev_m) / dev_s, -4.0, 4.0)
        z_l = z_l - z_l.max(axis=1, keepdims=True)
        w_l = np.exp(z_l)
        w_l = w_l / np.maximum(w_l.sum(axis=1, keepdims=True), 1e-8)
        fused = (x_n * w_l[..., None]).sum(axis=1)  # (N, T, D)
    else:
        fused = x_n[:, 0]

    # 3. EP across temporal segments
    k = max(1, min(int(n_segments), T))
    segs = np.array_split(fused, k, axis=1)
    seg_vecs: list[np.ndarray] = []
    for seg in segs:
        ts = seg.shape[1]
        if ts == 1:
            seg_vecs.append(seg[:, 0, :])
            continue
        sm = seg.mean(axis=1, keepdims=True)
        sd = np.linalg.norm(seg - sm, axis=-1)  # (N, ts)
        sd_m = sd.mean(axis=1, keepdims=True)
        sd_s = np.maximum(sd.std(axis=1, keepdims=True), 1e-6)
        z_t = np.clip((sd - sd_m) / sd_s, -4.0, 4.0)
        z_t = z_t - z_t.max(axis=1, keepdims=True)
        w_t = np.exp(z_t)
        w_t = w_t / np.maximum(w_t.sum(axis=1, keepdims=True), 1e-8)
        seg_vecs.append((seg * w_t[..., None]).sum(axis=1))  # (N, D)

    pooled = np.mean(np.stack(seg_vecs, axis=1), axis=1)  # (N, D)
    p_norm = np.linalg.norm(pooled, axis=-1, keepdims=True)
    return (pooled / np.maximum(p_norm, 1e-6)).astype(np.float32)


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

    # Collapse middle dims for vector-level norm & hubness check
    vec = x if x.ndim == 2 else x.reshape(N, -1, x.shape[-1]).mean(axis=1)
    vec_safe = np.where(np.isfinite(vec), vec, 0.0)
    norms = np.linalg.norm(vec_safe, axis=-1)
    norm_ok = (norms > float(min_norm)) & (norms <= float(max_norm))
    ok = finite & norm_ok

    hub_outlier = np.zeros(N, dtype=bool)
    valid_idx = np.flatnonzero(ok)
    if len(valid_idx) >= 16:
        vn = vec_safe[valid_idx] / np.maximum(norms[valid_idx, None], 1e-8)
        # Check centered hubness collapse: tracks collapsing onto identical degenerate vector
        centroid = vn.mean(axis=0, keepdims=True)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-6:
            c_unit = centroid / c_norm
            cos_c = (vn @ c_unit.T).reshape(-1)
            # Only flag extreme collapse hubs above hubness_cos_thresh AND > 5 MAD above median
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

    # Stem activity & per-stem validity (explicitly masks non-vocal / silent / failed stems!)
    if "stem_active" in shard_arrays and "omar_stems" in shard_arrays:
        sa = np.asarray(shard_arrays["stem_active"], dtype=np.float32)
        sa_fin = np.all(np.isfinite(sa.reshape(N, -1)), axis=1)
        sa_safe = np.where(np.isfinite(sa), sa, 0.0)
        sa_chunk = sa_safe.mean(axis=1) if sa_safe.ndim == 3 else sa_safe  # (N, 4)

        st = np.asarray(shard_arrays["omar_stems"], dtype=np.float32)  # (N, 4, D) or (N, 4, G, D)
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

    # Dynamics 16-d (preserving feature contract: dynamics[:, 8] == mix_db)
    if "dynamics" in shard_arrays:
        dyn = np.asarray(shard_arrays["dynamics"], dtype=np.float32)
        dyn_fin = np.all(np.isfinite(dyn), axis=1) & (np.max(np.abs(np.where(np.isfinite(dyn), dyn, 0.0)), axis=1) < 1e4)
        mix_db = np.where(np.isfinite(dyn[:, 8]), dyn[:, 8], -999.0)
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
    fp16_keys = {"mulan", "clap2_mid", "mert_ep_alf", "mert_groups", "omar_mix_k", "omar_mix_g", "omar_stems", "stem_active"}
    for k, v in embeddings.items():
        arr = np.asarray(v)
        if k in fp16_keys:
            # Clamp extreme values before fp16 cast while preserving NaNs for explicit mask audit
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
    # numpy appends .npz only if suffix doesn't already end with .npz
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
# 4. GPU 4-Teacher Runtime Extractor (Lazy-Loaded on Colab GPU)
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

    def _ensure_models(self) -> None:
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
            # Locate 12-layer NaFlexViT blocks
            for attr_path in ("audio.encoder.vit.blocks", "audio.trunk.blocks", "audio.blocks", "audio.transformer.resblocks"):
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

        from eigenrhythm.audio.encoders_v2 import compute_chunk_dynamics

        self._ensure_models()
        N = len(stereo_24k_list)
        n24 = int(round(self.clip_seconds * 24_000))
        n32 = int(round(self.clip_seconds * 32_000))
        n44 = int(round(self.clip_seconds * 44_100))

        # Align all clips to exact clip_seconds (center crop if longer, zero-pad if shorter)
        st24 = np.zeros((N, 2, n24), dtype=np.float32)
        for i, pcm in enumerate(stereo_24k_list):
            t = pcm.shape[0]
            if t >= n24:
                s0 = (t - n24) // 2
                seg = pcm[s0 : s0 + n24]
            else:
                seg = np.pad(pcm, ((0, n24 - t), (0, 0)))
            st24[i] = seg.T  # (2, n24)

        mono24_raw = st24.mean(axis=1)  # (N, n24)

        # 1. MERT-v2-30s (raw unstandardized 24 kHz mono float32) -> EP/ALF (1024) + 3 groups (3, 1024)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            x_mert = torch.from_numpy(mono24_raw).to(self.device)
            m_out = self._mert(input_values=x_mert, output_hidden_states=True)
            hs_list = list(m_out.hidden_states[-24:])
            hs_np = torch.stack([h.float().cpu() for h in hs_list], dim=1).numpy()  # (N, 24, T, 1024)
        mert_ep_alf = apply_ep_alf_frozen_np(hs_np, n_segments=TEMPORAL_K)
        mert_groups = np.stack(
            [hs_np[:, lo : hi + 1].mean(axis=(1, 2)) for lo, hi in MERT_GROUPS],
            axis=1,
        ).astype(np.float32)
        mert_groups = mert_groups / np.maximum(np.linalg.norm(mert_groups, axis=-1, keepdims=True), 1e-6)

        # 2. CLAP2-L mid-layers [7,8,9,10] + EP/ALF (32 kHz mono, -16 dBFS C1 soft-clip)
        clap_items: list[dict[str, torch.Tensor]] = []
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
        clap_hs = torch.stack(c_states, dim=1).numpy()  # (N, 4, T_tok, D)
        clap2_mid = apply_ep_alf_frozen_np(clap_hs, n_segments=TEMPORAL_K)

        # 3. MuQ-MuLan (24 kHz mono, 2x 10s overlapping windows -> 512-d)
        n10 = min(n24, 240_000)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            xm = torch.from_numpy(mono24_raw).to(self.device)
            lat1 = self._mulan.mulan_module.get_audio_latents(xm[:, :n10]).float()
            lat2 = self._mulan.mulan_module.get_audio_latents(xm[:, -n10:]).float()
            mulan = F.normalize(lat1 + lat2, dim=-1, eps=1e-8).cpu().numpy()

        # 4. htdemucs_ft stems (44.1 kHz stereo -> 4 stems -> 24 kHz mono) + dynamics BEFORE RMS-norm!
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
            )  # (N, 4, 2, n44)
        stems_mono44 = sep.mean(dim=2).float().cpu().numpy()  # (N, 4, n44)
        stems_24 = np.zeros((N, 4, n24), dtype=np.float32)
        for i in range(N):
            for s in range(4):
                r24 = resample_poly(stems_mono44[i, s], 80, 147).astype(np.float32)
                stems_24[i, s, : min(n24, len(r24))] = r24[:n24]

        # CRITICAL INVARIANT: compute_chunk_dynamics BEFORE RMS-norm so dynamics[:, 8] == mix_db!
        dyn_16, stem_active_chunk = compute_chunk_dynamics(mono24_raw, stems_24)
        # Segment-level (N, K=6, 4) RMS activity gates
        seg_len = n24 // TEMPORAL_K
        stem_active_k = np.zeros((N, TEMPORAL_K, 4), dtype=np.float32)
        for k_i in range(TEMPORAL_K):
            s0 = k_i * seg_len
            s1 = (k_i + 1) * seg_len
            mix_rms_k = np.sqrt(np.mean(mono24_raw[:, s0:s1] ** 2, axis=-1, keepdims=True) + 1e-12)
            st_rms_k = np.sqrt(np.mean(stems_24[:, :, s0:s1] ** 2, axis=-1) + 1e-12)  # (N, 4)
            rel = st_rms_k / np.maximum(mix_rms_k, 1e-4)
            act = ((st_rms_k >= 0.012) & (rel >= 0.055)).astype(np.float32)
            # Soft blend with clipped relative energy ratio for smooth BCE+MSE targets
            stem_active_k[:, k_i, :] = np.clip(0.5 * act + 0.5 * np.clip(rel / 0.25, 0.0, 1.0), 0.0, 1.0)
        # Keep chunk-level mask consistent when a stem is completely absent
        stem_active_k *= (stem_active_chunk[:, None, :] > 0.0).astype(np.float32)

        # 5. OMAR-RQ mix (K=6, 1024) + (G=3, 1024) and 4-stem (4, 1024) on -16 dBFS RMS-norm audio
        mono24_norm = np.stack([_rms_norm_c1_softclip(mono24_raw[i]) for i in range(N)], axis=0)
        with torch.no_grad():
            h_mix = self._omar.extract_embeddings(torch.from_numpy(mono24_norm).to(self.device), layers=set(range(24))).float()
            # h_mix: (N, 24, T_25, 1024)
            g_mix = torch.stack([h_mix[:, lo : hi + 1].mean(dim=1) for lo, hi in OMAR_GROUPS], dim=1)  # (N, 3, T_25, 1024)
            omar_mix_g = F.normalize(g_mix.mean(dim=2), dim=-1).cpu().numpy()  # (N, 3, 1024)
            splits = torch.tensor_split(g_mix.mean(dim=1), TEMPORAL_K, dim=1)
            omar_mix_k = F.normalize(torch.stack([sp.mean(dim=1) for sp in splits], dim=1), dim=-1).cpu().numpy()

            omar_stems = np.zeros((N, 4, 1024), dtype=np.float32)
            for s in range(4):
                act_idx = np.flatnonzero(stem_active_chunk[:, s] > 0.0)
                if len(act_idx) == 0:
                    continue
                s_wav = np.stack([_rms_norm_c1_softclip(stems_24[i, s]) for i in act_idx], axis=0)
                hs_s = self._omar.extract_embeddings(torch.from_numpy(s_wav).to(self.device), layers=set(range(24))).float()
                st_pool = F.normalize(hs_s.mean(dim=(1, 2)), dim=-1).cpu().numpy()
                omar_stems[act_idx, s] = st_pool

        return {
            "mulan": mulan.astype(np.float32),
            "clap2_mid": clap2_mid.astype(np.float32),
            "mert_ep_alf": mert_ep_alf.astype(np.float32),
            "mert_groups": mert_groups.astype(np.float32),
            "omar_mix_k": omar_mix_k.astype(np.float32),
            "omar_mix_g": omar_mix_g.astype(np.float32),
            "omar_stems": omar_stems.astype(np.float32),
            "stem_active": stem_active_k.astype(np.float32),
            "dynamics": np.asarray(dyn_16, dtype=np.float32),
        }


# ---------------------------------------------------------------------------
# 5. Resume-Safe Shard Loop + Incremental HF Upload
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
    upload_to_hf: bool = True
    max_shards: int | None = None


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


def run_teacher_extraction(
    cfg: ExtractionConfig,
    *,
    extractor: Any | None = None,
    audio_resolver: Any | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run resume-safe one-time teacher extraction across the exact Wave 3 union."""
    work_d = Path(cfg.work_dir)
    out_d = work_d / "shards"
    out_d.mkdir(parents=True, exist_ok=True)

    # 1. Build exact union (#576 clean wave3_pack + #577 wave3_vocal_boost) with hardened blocklist scrub
    union_rows, union_summary = build_wave3_union_manifest(
        cfg.wave3_pack_manifest,
        cfg.audio_clean_mask_json,
        cfg.vocal_boost_manifest,
        filter_blocklist_paths=list(cfg.blocklist_paths),
    )
    # 2. Mandatory zero-leakage startup assertion BEFORE any audio decode / GPU compute
    leak_report = assert_zero_eval_overlap(union_rows, list(cfg.blocklist_paths))
    log.info(
        "Union verified ZERO-LEAKAGE: %d total tracks (wave3_pack=%d, vocal_boost=%d).",
        union_summary["n_union_total"],
        union_summary["n_wave3_pack_kept"],
        union_summary["n_vocal_boost_kept"],
    )

    # Partition into deterministic shards
    n_tot = len(union_rows)
    shard_sz = max(1, int(cfg.shard_size))
    n_shards = (n_tot + shard_sz - 1) // shard_sz

    if dry_run:
        return {
            "dry_run": True,
            "union_summary": union_summary,
            "leak_report": leak_report,
            "n_shards": n_shards,
            "shard_size": shard_sz,
            "config": asdict(cfg),
        }

    # Check local + remote completed shards for exact resume
    done_shards: set[int] = set()
    for s_idx in range(n_shards):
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

    from scripts.clean_wave3_data import analyze_pcm_dsp

    processed_now = 0
    skipped_resume = 0
    tar_cache: dict[str, Path] = {}

    def _default_resolve_audio(row: dict[str, Any]) -> tuple[np.ndarray, int]:
        from huggingface_hub import hf_hub_download

        hf_path = row["hf_shard_path"]
        if hf_path not in tar_cache:
            tar_cache[hf_path] = Path(
                hf_hub_download(repo_id=cfg.hf_repo, repo_type="dataset", filename=hf_path, local_dir=str(work_d / "tars"))
            )
        with tarfile.open(tar_cache[hf_path], "r") as tf:
            member = tf.extractfile(row["arcname"])
            if member is None:
                raise KeyError(f"Missing {row['arcname']} in {hf_path}")
            return _decode_opus_bytes(member.read(), target_sr=24_000, max_seconds=30.0)

    resolver = audio_resolver or _default_resolve_audio

    for s_idx in range(n_shards):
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

        pcms: list[np.ndarray] = []
        dsp_ok = np.zeros(M, dtype=bool)
        for i, row in enumerate(chunk_rows):
            try:
                pcm, sr = resolver(row)
                dsp_res = analyze_pcm_dsp(pcm, sr)
                dsp_ok[i] = bool(dsp_res["ok"])
                pcms.append(pcm)
            except Exception as exc:
                log.warning("Decode error on %s: %s", row.get("stem"), exc)
                dsp_ok[i] = False
                pcms.append(np.zeros((int(round(cfg.clip_seconds * 24_000)), 2), dtype=np.float32))

        # Batched teacher extraction
        bsz = max(1, int(cfg.batch_size))
        batch_outs: list[dict[str, np.ndarray]] = []
        for b0 in range(0, M, bsz):
            batch_outs.append(ext.extract_batch(pcms[b0 : b0 + bsz]))

        merged: dict[str, np.ndarray] = {
            k: np.concatenate([bo[k] for bo in batch_outs], axis=0)
            for k in batch_outs[0]
        }
        masks = compute_teacher_quality_masks(merged, dsp_ok=dsp_ok)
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
        processed_now += 1
        done_shards.add(s_idx)

    manifest = {
        "schema_version": TEACHER_SCHEMA_VERSION,
        "union_summary": union_summary,
        "leak_report": leak_report,
        "n_shards_total": n_shards,
        "n_shards_completed": len(done_shards),
        "n_shards_processed_this_run": processed_now,
        "n_shards_skipped_resume": skipped_resume,
        "completed_shards": sorted(done_shards),
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_p = work_d / "extraction_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if cfg.upload_to_hf:
        _upload_file_to_hf(manifest_p, cfg.hf_repo, f"{cfg.hf_out_prefix}/extraction_manifest.json")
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
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--max-shards", type=int, default=None)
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
        upload_to_hf=not args.no_upload,
        max_shards=args.max_shards,
    )
    res = run_teacher_extraction(cfg, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
