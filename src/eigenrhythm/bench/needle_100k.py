"""Phase 7c (#545): 10k-100k-Track / 1k-User Needle-in-a-Haystack Benchmark.

Evaluates `encoder_v2_base` (`stage2_final.pt`) vs `encoder_v1_base` (`v1.2`)
apples-to-apples as haystack size scales `10k -> 25k -> 50k -> 75k -> 100k`
tracks across 1,000 test users (`bench_p6` and/or `ug1k`), measuring:

- 0%-CF Pure Acoustic Cold-Start (`mulan_emb`, `clap2_emb`, `stream_mix`,
  `mert_emb`, and fused 0%-CF multi-head)
- Encoder CF (`cf_emb` MRL `d64` and full `d256`)
- Fused Stage-1 Acoustic + Encoder CF (`S1+CF`)
- Two-Stage `MRL-64` coarse -> `d256` / full-head rerank vs brute-force
  retrieval latency (`ms/user`) and quality retention
- Disjoint-validation calibrated `bits_per_play` via `eval_harness.py`
- Hard Gates: Gate 1 (zero artist/track/MBID leakage between distractors and
  test positives), Gate 2 (zero non-finite embeddings), Gate 3 (beats null +
  flat depth variance), and strict `mode=ro` SQLite access.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from eigenrhythm.bench.bench_1k_p6 import sample_stratified_1k_users
from eigenrhythm.bench.eval_harness import (
    HardGateViolation,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
    run_hard_gates,
)
from eigenrhythm.bench.fast_eval import load_fast_pack
from eigenrhythm.bench.phase7_eval import (
    _l2_norm,
    normalize_artist_nfkd,
)
from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, extract_stft_features_numpy
from eigenrhythm.model.whitening import PCAWhitener
from eigenrhythm.textnorm import norm_artist, norm_title, primary_artist_key


# ---------------------------------------------------------------------------
# Data structures & canonical normalization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackRecord:
    """Minimal catalog / distractor metadata used for zero-leakage auditing."""

    source: str
    key: str
    artist: str
    title: str
    norm_artist_hint: str = ""
    norm_title_hint: str = ""
    artist_mbid: str = ""
    recording_mbid: str = ""


def canonical_artist_keys(
    artist: str | None,
    norm_artist_hint: str | None = None,
) -> set[str]:
    """Return all canonicalized artist lookup keys (norm, NFKD, primary)."""
    keys: set[str] = set()
    for raw in (artist, norm_artist_hint):
        if not raw:
            continue
        for k in (
            norm_artist(raw),
            normalize_artist_nfkd(raw),
            primary_artist_key(raw),
        ):
            if k:
                keys.add(k)
    return keys


def canonical_track_key(
    artist: str | None,
    title: str | None,
    norm_artist_hint: str | None = None,
    norm_title_hint: str | None = None,
) -> tuple[str, str]:
    """Return normalized `(artist, title)` tuple for track deduplication."""
    a = norm_artist(artist or norm_artist_hint or "")
    t = norm_title(title or norm_title_hint or "")
    return (a, t)


def load_blocklist_sets(
    blocklist_paths: Sequence[Path | str],
    *,
    target_benchmark: str = "all",
) -> dict[str, set[Any]]:
    """Load Wave 3 blocklist JSONs into canonical artist/track/MBID sets.

    `target_benchmark`:
      - `"bench_p6"`: uses `p6_held_r6_*` (plus base `bench_p6` catalog artists
        added by `filter_clean_distractors`) so non-overlapping `ug1k` tracks can
        serve as clean distractors.
      - `"ug1k"`: uses `ug1k_catalog_*` + MBIDs (plus base `ug1k` catalog artists)
        so non-overlapping `bench_p6` tracks can serve as clean distractors.
      - `"all"`: unions all blocked artists/tracks/MBIDs across benchmarks.
    """
    artists: set[str] = set()
    artist_titles: set[tuple[str, str]] = set()
    artist_mbids: set[str] = set()
    recording_mbids: set[str] = set()

    if target_benchmark == "bench_p6":
        artist_fields: tuple[str, ...] = ("p6_held_r6_artists",)
        at_fields: tuple[str, ...] = ("p6_held_r6_artist_titles",)
        ambid_fields: tuple[str, ...] = ()
        rmbid_fields: tuple[str, ...] = ()
    elif target_benchmark == "ug1k":
        artist_fields = ("ug1k_catalog_artists",)
        at_fields = ("ug1k_catalog_artist_titles",)
        ambid_fields = ("audio_blocked_art_mbids",)
        rmbid_fields = ("audio_blocked_rec_mbids",)
    elif target_benchmark == "all":
        artist_fields = (
            "audio_blocked_artists",
            "p6_held_r6_artists",
            "ug1k_catalog_artists",
            "union_blocked_artists",
            "union_blocked_artists_collapsed",
        )
        at_fields = (
            "audio_blocked_artist_titles",
            "p6_held_r6_artist_titles",
            "ug1k_catalog_artist_titles",
            "union_blocked_artist_titles",
        )
        ambid_fields = ("audio_blocked_art_mbids", "union_blocked_artist_mbids")
        rmbid_fields = ("audio_blocked_rec_mbids", "union_blocked_recording_mbids")
    else:
        raise ValueError(f"Unknown target_benchmark={target_benchmark!r}; expected 'bench_p6', 'ug1k', or 'all'")

    for bp in blocklist_paths:
        p = Path(bp)
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for field in artist_fields:
            for item in data.get(field, []) or []:
                if isinstance(item, str) and item.strip():
                    artists.update(canonical_artist_keys(item))
        for field in at_fields:
            for item in data.get(field, []) or []:
                if isinstance(item, str) and "|||" in item:
                    a, t = item.split("|||", 1)
                    at = canonical_track_key(a, t)
                    if at[0] and at[1]:
                        artist_titles.add(at)
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    at = canonical_track_key(str(item[0]), str(item[1]))
                    if at[0] and at[1]:
                        artist_titles.add(at)
        for field in ambid_fields:
            for item in data.get(field, []) or []:
                if isinstance(item, str) and item.strip():
                    artist_mbids.add(item.strip().lower())
        for field in rmbid_fields:
            for item in data.get(field, []) or []:
                if isinstance(item, str) and item.strip():
                    recording_mbids.add(item.strip().lower())

    return {
        "artists": artists,
        "artist_titles": artist_titles,
        "artist_mbids": artist_mbids,
        "recording_mbids": recording_mbids,
    }


def filter_clean_distractors(
    base_records: Sequence[TrackRecord],
    distractor_records: Sequence[TrackRecord],
    *,
    blocklist: Mapping[str, set[Any]] | None = None,
    apply_blocklist_artists: bool = True,
) -> tuple[list[int], dict[str, Any]]:
    """Filter distractors to enforce zero artist/track/MBID overlap with base + blocklist.

    Returns `(kept_indices, audit_stats)`.
    """
    blocked_artists: set[str] = set()
    blocked_at: set[tuple[str, str]] = set()
    blocked_ambids: set[str] = set()
    blocked_rmbids: set[str] = set()

    for rec in base_records:
        blocked_artists.update(canonical_artist_keys(rec.artist, rec.norm_artist_hint))
        at = canonical_track_key(rec.artist, rec.title, rec.norm_artist_hint, rec.norm_title_hint)
        if at[0] and at[1]:
            blocked_at.add(at)
        if rec.artist_mbid:
            blocked_ambids.add(rec.artist_mbid.strip().lower())
        if rec.recording_mbid:
            blocked_rmbids.add(rec.recording_mbid.strip().lower())

    if blocklist is not None:
        if apply_blocklist_artists:
            blocked_artists.update(blocklist.get("artists", set()))
        blocked_at.update(blocklist.get("artist_titles", set()))
        blocked_ambids.update(blocklist.get("artist_mbids", set()))
        blocked_rmbids.update(blocklist.get("recording_mbids", set()))

    seen_at: set[tuple[str, str]] = set(blocked_at)
    seen_keys: set[tuple[str, str]] = {(r.source, r.key) for r in base_records}

    kept: list[int] = []
    dropped_artist = 0
    dropped_empty_artist = 0
    dropped_mbid = 0
    dropped_dup_track = 0
    dropped_dup_key = 0
    per_source_kept: dict[str, int] = {}
    per_source_dropped: dict[str, int] = {}

    for idx, rec in enumerate(distractor_records):
        sk = (rec.source, rec.key)
        if sk in seen_keys:
            dropped_dup_key += 1
            per_source_dropped[rec.source] = per_source_dropped.get(rec.source, 0) + 1
            continue

        ak = canonical_artist_keys(rec.artist, rec.norm_artist_hint)
        if not ak:
            # Fail closed: unverified/empty artist metadata cannot be proved disjoint from base/eval artists
            dropped_empty_artist += 1
            per_source_dropped[rec.source] = per_source_dropped.get(rec.source, 0) + 1
            continue
        if ak & blocked_artists:
            dropped_artist += 1
            per_source_dropped[rec.source] = per_source_dropped.get(rec.source, 0) + 1
            continue

        am = rec.artist_mbid.strip().lower() if rec.artist_mbid else ""
        rm = rec.recording_mbid.strip().lower() if rec.recording_mbid else ""
        if (am and am in blocked_ambids) or (rm and rm in blocked_rmbids):
            dropped_mbid += 1
            per_source_dropped[rec.source] = per_source_dropped.get(rec.source, 0) + 1
            continue

        at = canonical_track_key(rec.artist, rec.title, rec.norm_artist_hint, rec.norm_title_hint)
        if at[0] and at[1]:
            if at in seen_at:
                dropped_dup_track += 1
                per_source_dropped[rec.source] = per_source_dropped.get(rec.source, 0) + 1
                continue
            seen_at.add(at)

        seen_keys.add(sk)
        kept.append(idx)
        per_source_kept[rec.source] = per_source_kept.get(rec.source, 0) + 1

    audit = {
        "n_base": len(base_records),
        "n_candidate_distractors": len(distractor_records),
        "n_kept_distractors": len(kept),
        "dropped_artist_leak": dropped_artist,
        "dropped_empty_artist": dropped_empty_artist,
        "dropped_mbid_leak": dropped_mbid,
        "dropped_duplicate_track": dropped_dup_track,
        "dropped_duplicate_key": dropped_dup_key,
        "per_source_kept": per_source_kept,
        "per_source_dropped": per_source_dropped,
    }
    return kept, audit


# ---------------------------------------------------------------------------
# Hard Gates: Gate 1 (Zero Leakage) & Gate 2 (Finite Embeddings)
# ---------------------------------------------------------------------------


def assert_needle_zero_leakage(
    base_records: Sequence[TrackRecord],
    accepted_distractors: Sequence[TrackRecord],
    *,
    blocklist: Mapping[str, set[Any]] | None = None,
    check_blocklist_artists: bool = True,
) -> dict[str, Any]:
    """Hard Gate 1: prove zero artist, track, and MBID overlap between base and distractors."""
    base_artists: set[str] = set()
    base_at: set[tuple[str, str]] = set()
    base_ambids: set[str] = set()
    base_rmbids: set[str] = set()
    for rec in base_records:
        base_artists.update(canonical_artist_keys(rec.artist, rec.norm_artist_hint))
        at = canonical_track_key(rec.artist, rec.title, rec.norm_artist_hint, rec.norm_title_hint)
        if at[0] and at[1]:
            base_at.add(at)
        if rec.artist_mbid:
            base_ambids.add(rec.artist_mbid.strip().lower())
        if rec.recording_mbid:
            base_rmbids.add(rec.recording_mbid.strip().lower())

    bl_artists = set(blocklist.get("artists", set())) if (blocklist and check_blocklist_artists) else set()
    bl_ambids = set(blocklist.get("artist_mbids", set())) if blocklist else set()
    bl_rmbids = set(blocklist.get("recording_mbids", set())) if blocklist else set()

    artist_leaks = 0
    blocklist_artist_leaks = 0
    empty_artist_distractors = 0
    track_leaks = 0
    mbid_leaks = 0
    dup_distractor_tracks = 0
    seen_dist_at: set[tuple[str, str]] = set()
    sample_leaks: list[str] = []

    for rec in accepted_distractors:
        ak = canonical_artist_keys(rec.artist, rec.norm_artist_hint)
        if not ak:
            empty_artist_distractors += 1
            if len(sample_leaks) < 5:
                sample_leaks.append(f"empty_artist:{rec.source}:{rec.key}")
        if ak & base_artists:
            artist_leaks += 1
            if len(sample_leaks) < 5:
                sample_leaks.append(f"base_artist:{rec.source}:{rec.key}:{rec.artist}")
        if bl_artists and (ak & bl_artists):
            blocklist_artist_leaks += 1
            if len(sample_leaks) < 5:
                sample_leaks.append(f"blocklist_artist:{rec.source}:{rec.key}:{rec.artist}")

        at = canonical_track_key(rec.artist, rec.title, rec.norm_artist_hint, rec.norm_title_hint)
        if at[0] and at[1]:
            if at in base_at:
                track_leaks += 1
            elif at in seen_dist_at:
                dup_distractor_tracks += 1
            seen_dist_at.add(at)

        am = rec.artist_mbid.strip().lower() if rec.artist_mbid else ""
        rm = rec.recording_mbid.strip().lower() if rec.recording_mbid else ""
        if (am and (am in base_ambids or am in bl_ambids)) or (rm and (rm in base_rmbids or rm in bl_rmbids)):
            mbid_leaks += 1

    total_leaks = (
        artist_leaks
        + blocklist_artist_leaks
        + empty_artist_distractors
        + track_leaks
        + mbid_leaks
    )
    report = {
        "gate": "needle_zero_leakage",
        "passed": total_leaks == 0 and dup_distractor_tracks == 0,
        "n_base": len(base_records),
        "n_distractors": len(accepted_distractors),
        "base_artist_leaks": artist_leaks,
        "blocklist_artist_leaks": blocklist_artist_leaks,
        "empty_artist_distractors": empty_artist_distractors,
        "base_track_leaks": track_leaks,
        "mbid_leaks": mbid_leaks,
        "duplicate_distractor_tracks": dup_distractor_tracks,
        "sample_leaks": sample_leaks,
    }
    if not report["passed"]:
        raise HardGateViolation(f"Gate 1 failed (needle_zero_leakage): {report}")
    return report


def assert_finite_embeddings(
    arrays: Mapping[str, np.ndarray | None],
    *,
    label: str = "",
) -> dict[str, Any]:
    """Hard Gate 2: verify every floating-point embedding/score array has zero NaNs/Infs."""
    checked: dict[str, dict[str, Any]] = {}
    bad: dict[str, int] = {}
    for name, arr in arrays.items():
        if arr is None:
            continue
        a = np.asarray(arr)
        if not np.issubdtype(a.dtype, np.floating):
            continue
        nf = int((~np.isfinite(a)).sum())
        checked[name] = {"shape": list(a.shape), "dtype": str(a.dtype), "non_finite": nf}
        if nf > 0:
            bad[name] = nf
    report = {
        "gate": "finite_embeddings",
        "label": label,
        "passed": len(bad) == 0,
        "checked": checked,
        "bad": bad,
    }
    if not report["passed"]:
        raise HardGateViolation(f"Gate 2 failed (finite_embeddings, {label}): non-finite counts={bad}")
    return report


# ---------------------------------------------------------------------------
# Read-only metadata & embedding source loaders
# ---------------------------------------------------------------------------


def _ro_sqlite(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def load_sqlite_catalog_records(sqlite_path: Path, source: str) -> list[TrackRecord]:
    """Load `WHERE chunk_status = 'ok' ORDER BY track_id` strictly read-only."""
    con = _ro_sqlite(sqlite_path)
    try:
        rows = con.execute(
            "SELECT track_id, artist, title, norm_artist, norm_title, recording_mbid, artist_mbid "
            "FROM catalog_tracks WHERE chunk_status = 'ok' ORDER BY track_id"
        ).fetchall()
    finally:
        con.close()
    return [
        TrackRecord(
            source=source,
            key=f"track:{int(r[0])}",
            artist=str(r[1] or ""),
            title=str(r[2] or ""),
            norm_artist_hint=str(r[3] or ""),
            norm_title_hint=str(r[4] or ""),
            recording_mbid=str(r[5] or ""),
            artist_mbid=str(r[6] or ""),
        )
        for r in rows
    ]


def load_personal_records(library_db: Path, emb_keys: Sequence[str]) -> list[TrackRecord]:
    """Map personal embedding cache keys (`track:<id>`, `candidate:<id>`) via `library.db?mode=ro`."""
    con = _ro_sqlite(library_db)
    try:
        lib_tracks = {
            f"track:{int(r[0])}": (str(r[1] or ""), str(r[2] or ""))
            for r in con.execute("SELECT id, artist, title FROM tracks").fetchall()
        }
        lib_cands = {
            f"candidate:{int(r[0])}": (str(r[1] or ""), str(r[2] or ""))
            for r in con.execute("SELECT id, artist, title FROM candidates").fetchall()
        }
    finally:
        con.close()
    meta = {**lib_tracks, **lib_cands}
    out: list[TrackRecord] = []
    for k in emb_keys:
        ks = str(k)
        art, tit = meta.get(ks, ("", ""))
        out.append(TrackRecord(source="personal", key=ks, artist=art, title=tit))
    return out


def load_mtt_records(clip_info_csv: Path, clip_ids: Sequence[str]) -> list[TrackRecord]:
    """Load MagnaTagATune artist/title metadata aligned to `clip_ids`."""
    meta: dict[str, tuple[str, str]] = {}
    with open(clip_info_csv, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            meta[str(row["clip_id"])] = (str(row.get("artist", "") or ""), str(row.get("title", "") or ""))
    return [
        TrackRecord(
            source="mtt",
            key=str(cid),
            artist=meta.get(str(cid), ("", ""))[0],
            title=meta.get(str(cid), ("", ""))[1],
        )
        for cid in clip_ids
    ]


def load_jsonl_manifest_records(
    manifest_jsonl: Path,
    source: str,
    keys_order: Sequence[str] | None = None,
) -> list[TrackRecord]:
    """Load wave3 / vocal_boost JSONL manifest metadata, optionally aligned to `keys_order`."""
    by_key: dict[str, TrackRecord] = {}
    ordered: list[TrackRecord] = []
    with open(manifest_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            k = str(d.get("track_id") or d.get("stem") or "")
            rec = TrackRecord(
                source=source,
                key=k,
                artist=str(d.get("artist") or d.get("norm_artist") or ""),
                title=str(d.get("title") or d.get("norm_title") or ""),
                norm_artist_hint=str(d.get("norm_artist") or ""),
                norm_title_hint=str(d.get("norm_title") or ""),
                artist_mbid=str(d.get("artist_mbid") or ""),
                recording_mbid=str(d.get("recording_mbid") or ""),
            )
            ordered.append(rec)
            by_key[k] = rec
            if d.get("stem"):
                by_key[str(d["stem"])] = rec
    if keys_order is None:
        return ordered
    out: list[TrackRecord] = []
    for k in keys_order:
        ks = str(k)
        if ks not in by_key:
            raise KeyError(f"Key {ks!r} missing from manifest {manifest_jsonl}")
        out.append(by_key[ks])
    return out


def _pool_chunks_l2(arr: np.ndarray, *, mrl_dim: int | None = None) -> np.ndarray:
    """Convert `(N, C, D)` or `(N, D)` embedding array into L2-normalized `(N, D)` float32."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 3:
        if mrl_dim is not None:
            x = x[:, :, : int(mrl_dim)]
            x = _l2_norm(x, axis=-1)
        return _l2_norm(x.mean(axis=1), axis=-1).astype(np.float32, copy=False)
    if x.ndim == 2:
        if mrl_dim is not None:
            x = x[:, : int(mrl_dim)]
        return _l2_norm(x, axis=-1).astype(np.float32, copy=False)
    raise ValueError(f"Expected 2D or 3D embedding array, got shape {x.shape}")


def _pool_stems_flat(arr: np.ndarray) -> np.ndarray:
    """Convert `(N, C, 4, 256)` or `(N, 1024)` stems array to `(N, 1024)` float32."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 4:
        return x.mean(axis=1).reshape(x.shape[0], -1).astype(np.float32, copy=False)
    if x.ndim == 3:
        return x.reshape(x.shape[0], -1).astype(np.float32, copy=False)
    if x.ndim == 2:
        return x.astype(np.float32, copy=False)
    raise ValueError(f"Unexpected stream_stems shape {x.shape}")


def load_source_embeddings(npz_path: Path, *, label: str = "") -> dict[str, Any]:
    """Load an encoder `.npz` cache into uniform track-level float32 arrays and run Gate 2."""
    with np.load(Path(npz_path), allow_pickle=False) as d:
        keys_arr = d["keys"] if "keys" in d.files else d["clip_ids"]
        keys = [str(k) for k in keys_arr]
        mulan = _pool_chunks_l2(d["mulan_emb"])
        clap2 = _pool_chunks_l2(d["clap2_emb"])
        stream_mix = _pool_chunks_l2(d["stream_mix"])
        stream_stems = _pool_stems_flat(d["stream_stems"])
        cf_d64 = _pool_chunks_l2(d["cf_emb"], mrl_dim=64)
        cf_d256 = _pool_chunks_l2(d["cf_emb"], mrl_dim=256)
        mert = _pool_chunks_l2(d["mert_emb"]) if "mert_emb" in d.files else None

    arrays: dict[str, np.ndarray | None] = {
        "mulan_emb": mulan,
        "clap2_emb": clap2,
        "stream_mix": stream_mix,
        "stream_stems": stream_stems,
        "cf_d64": cf_d64,
        "cf_d256": cf_d256,
        "mert_emb": mert,
    }
    assert_finite_embeddings(arrays, label=label or str(npz_path))
    return {"keys": keys, **arrays}


def assemble_embedding_pool(
    base_emb: Mapping[str, Any],
    distractor_sources: Sequence[tuple[Mapping[str, Any], Sequence[int]]],
    *,
    max_total_tracks: int | None = None,
) -> dict[str, np.ndarray | None]:
    """Concatenate base catalog embeddings with selected clean distractor indices."""
    has_mert = base_emb.get("mert_emb") is not None
    fields = ["mulan_emb", "clap2_emb", "stream_mix", "stream_stems", "cf_d64", "cf_d256"]
    if has_mert:
        fields.append("mert_emb")

    chunks: dict[str, list[np.ndarray]] = {f: [np.asarray(base_emb[f], dtype=np.float32)] for f in fields}
    n_cur = int(chunks["cf_d64"][0].shape[0])

    for src_emb, idx_list in distractor_sources:
        if not idx_list:
            continue
        if max_total_tracks is not None and n_cur >= max_total_tracks:
            break
        take = list(idx_list)
        if max_total_tracks is not None:
            rem = max_total_tracks - n_cur
            if rem <= 0:
                break
            take = take[:rem]
        idx_arr = np.asarray(take, dtype=np.int64)
        for f in fields:
            if src_emb.get(f) is None:
                raise ValueError(f"Distractor source missing required embedding field {f!r}")
            chunks[f].append(np.asarray(src_emb[f][idx_arr], dtype=np.float32))
        n_cur += len(take)

    out: dict[str, np.ndarray | None] = {
        f: np.concatenate(chunks[f], axis=0).astype(np.float32, copy=False)
        for f in fields
    }
    if not has_mert:
        out["mert_emb"] = None
    assert_finite_embeddings(out, label="assembled_pool")
    return out


# ---------------------------------------------------------------------------
# Tar-shard audio extraction (with v2_suite 3-layer finite & ROCm guards)
# ---------------------------------------------------------------------------


def _decode_opus_bytes_to_chunks(raw_bytes: bytes, n_chunks: int = 3) -> np.ndarray:
    """Decode in-memory OGG/OPUS bytes into `(n_chunks, 2, CHUNK_SAMPLES)` float32."""
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    if wav.shape[1] == 1:
        wav = np.repeat(wav, 2, axis=1)
    elif wav.shape[1] > 2:
        wav = wav[:, :2]
    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), int(SAMPLE_RATE))
        wav = resample_poly(wav, int(SAMPLE_RATE) // g, int(sr) // g, axis=0).astype(np.float32)

    total = int(wav.shape[0])
    chunks = np.zeros((n_chunks, 2, CHUNK_SAMPLES), dtype=np.float32)
    if n_chunks == 1:
        if total >= CHUNK_SAMPLES:
            off = (total - CHUNK_SAMPLES) // 2
            seg = wav[off : off + CHUNK_SAMPLES]
        else:
            seg = np.pad(wav, ((0, CHUNK_SAMPLES - total), (0, 0)))
        chunks[0] = seg.T
        return chunks

    if total <= CHUNK_SAMPLES:
        seg = np.pad(wav, ((0, CHUNK_SAMPLES - total), (0, 0)))
        for c in range(n_chunks):
            chunks[c] = seg.T
        return chunks

    max_start = total - CHUNK_SAMPLES
    starts = [int(round(i * max_start / max(n_chunks - 1, 1))) for i in range(n_chunks)]
    for c, off in enumerate(starts):
        chunks[c] = wav[off : off + CHUNK_SAMPLES].T
    return chunks


@torch.no_grad()
def extract_tar_shards_embeddings_torch(
    model: torch.nn.Module,
    tar_paths: Sequence[Path],
    manifest_jsonl: Path,
    *,
    out_npz: Path,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    n_chunks: int = 3,
    num_workers: int = 8,
    use_amp: bool = True,
    max_tracks: int | None = None,
) -> dict[str, Any]:
    """Stream `.opus` clips from tar shards through encoder v1/v2 with strict finite guards.

    Writes a float16 `.npz` with exact `v2_suite.py` schema (`keys`, `cf_emb`,
    `clap2_emb`, `mulan_emb`, `stream_mix`, `stream_stems`, `stem_active`,
    `dynamics`, `trajectory`, optional `mert_emb`, `meta_json`).
    """
    dev = torch.device(device)
    if dev.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    model = model.to(dev).eval()
    family = "encoder_v2" if hasattr(model, "mert_head") else "encoder_v1"
    is_cuda = dev.type == "cuda"

    # Map (shard_name, arcname) -> track_id from manifest for deterministic order
    shard_to_items: dict[str, list[tuple[str, str]]] = {}
    with open(manifest_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            sh = str(d.get("shard") or "")
            arc = str(d.get("arcname") or f"{d['stem']}.opus")
            tid = str(d.get("track_id") or d.get("stem"))
            shard_to_items.setdefault(sh, []).append((arc, tid))

    keys_all: list[str] = []
    # Collect raw opus bytes per track in deterministic shard order (stream shard by shard)
    chunks_out: dict[str, list[np.ndarray]] = {
        "cf_emb": [],
        "clap2_emb": [],
        "mulan_emb": [],
        "stream_mix": [],
        "stream_stems": [],
        "stem_active": [],
        "dynamics": [],
        "trajectory": [],
    }
    if family == "encoder_v2":
        chunks_out["mert_emb"] = []

    t0 = time.perf_counter()
    fp32_fallbacks = 0

    def _run_chunk_batch(batch_wavs: np.ndarray, batch_keys: list[str]) -> dict[str, np.ndarray]:
        nonlocal fp32_fallbacks
        if is_cuda:
            wav_t = torch.from_numpy(batch_wavs).to(dev, dtype=torch.float32, non_blocking=True)
            feats_t, aux_t = model.frontend(wav_t)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    out = model.forward_features(feats_t, aux_t, return_teacher=False)
                if any(isinstance(v, torch.Tensor) and not bool(torch.isfinite(v).all().item()) for v in out.values()):
                    fp32_fallbacks += 1
                    out = model.forward_features(feats_t, aux_t, return_teacher=False)
            else:
                out = model.forward_features(feats_t, aux_t, return_teacher=False)
        else:
            use_contig = bool(
                getattr(
                    getattr(model, "cfg", None),
                    "contiguous_energy_bands",
                    getattr(getattr(model, "frontend", None), "contiguous_energy_bands", False),
                )
            )
            wav_3d = np.asarray(batch_wavs, dtype=np.float32)
            if wav_3d.ndim == 2:
                wav_3d = wav_3d[None, :, :]
            f_np, a_np = extract_stft_features_numpy(
                wav_3d,
                contiguous_energy_bands=use_contig,
            )
            feats_t = torch.from_numpy(f_np).to(dev)
            aux_t = torch.from_numpy(a_np).to(dev)
            out = model.forward_features(feats_t, aux_t, return_teacher=False)

        for k_name, tensor in out.items():
            if not isinstance(tensor, torch.Tensor):
                continue
            if not bool(torch.isfinite(tensor).all().item()):
                bad_rows = (~torch.isfinite(tensor.reshape(tensor.shape[0], -1)).all(dim=1)).nonzero(as_tuple=True)[0]
                bad_ids = [batch_keys[int(i)] for i in bad_rows[:8].tolist()]
                raise RuntimeError(f"Non-finite output in head {k_name!r} for keys={bad_ids}")

        sc = out["stream_compact"].float().cpu().numpy()
        res: dict[str, np.ndarray] = {
            "cf_emb": out["cf_emb"].float().cpu().numpy().astype(np.float16),
            "clap2_emb": out["clap2_emb"].float().cpu().numpy().astype(np.float16),
            "mulan_emb": out["mulan_emb"].float().cpu().numpy().astype(np.float16),
            "stream_mix": sc[:, 0].mean(axis=1).astype(np.float16),
            "stream_stems": sc[:, 1:].mean(axis=2).astype(np.float16),
            "stem_active": out["stem_active"].float().mean(dim=1).cpu().numpy().astype(np.float16),
            "dynamics": out["dynamics_16"].float().cpu().numpy().astype(np.float16),
            "trajectory": out["trajectory"].float().cpu().numpy().astype(np.float16),
        }
        if "mert_emb" in out:
            res["mert_emb"] = out["mert_emb"].float().cpu().numpy().astype(np.float16)

        for k_name, arr in res.items():
            if not bool(np.isfinite(arr).all()):
                raise RuntimeError(f"Non-finite float16 cast in head {k_name!r} (batch keys={batch_keys[:5]})")
        return res

    tracks_per_batch = max(1, int(batch_size) // max(int(n_chunks), 1))

    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
        for tar_path in tar_paths:
            if max_tracks is not None and len(keys_all) >= max_tracks:
                break
            sh_name = tar_path.name
            manifest_items = shard_to_items.get(sh_name, [])
            with tarfile.open(tar_path, "r:*") as tf:
                members_by_name = {m.name: m for m in tf.getmembers() if m.isfile()}
                if manifest_items:
                    ordered_pairs = [(arc, tid) for arc, tid in manifest_items if arc in members_by_name]
                else:
                    ordered_pairs = [(m_name, Path(m_name).stem) for m_name in sorted(members_by_name)]

                if max_tracks is not None:
                    rem = max_tracks - len(keys_all)
                    ordered_pairs = ordered_pairs[:rem]

                # Read raw compressed opus bytes sequentially from this shard (~160-300 MB)
                shard_bytes: list[tuple[str, bytes]] = []
                for arc, tid in ordered_pairs:
                    ef = tf.extractfile(members_by_name[arc])
                    if ef is None:
                        continue
                    shard_bytes.append((tid, ef.read()))

            # Decode and forward in double-buffered track batches (overlaps CPU opus decode with GPU compute)
            batches = [
                shard_bytes[b0 : b0 + tracks_per_batch]
                for b0 in range(0, len(shard_bytes), tracks_per_batch)
            ]
            if not batches:
                continue

            def _decode_batch(items: list[tuple[str, bytes]]) -> np.ndarray:
                futs = [pool.submit(_decode_opus_bytes_to_chunks, raw_b, n_chunks) for _, raw_b in items]
                return np.concatenate([f.result() for f in futs], axis=0)

            cur_wav_flat = _decode_batch(batches[0])
            for bi, batch_items in enumerate(batches):
                next_futs = None
                if bi + 1 < len(batches):
                    next_futs = [pool.submit(_decode_opus_bytes_to_chunks, raw_b, n_chunks) for _, raw_b in batches[bi + 1]]
                chunk_keys = [tid for tid, _ in batch_items for _ in range(n_chunks)]
                res = _run_chunk_batch(cur_wav_flat, chunk_keys)
                bsz = len(batch_items)
                keys_all.extend(tid for tid, _ in batch_items)
                for k_name, arr in res.items():
                    chunks_out[k_name].append(arr.reshape(bsz, n_chunks, *arr.shape[1:]))
                if next_futs is not None:
                    cur_wav_flat = np.concatenate([f.result() for f in next_futs], axis=0)

            elapsed = time.perf_counter() - t0
            cps = (len(keys_all) * n_chunks) / max(elapsed, 1e-6)
            print(
                f"[extract:{family}] {sh_name}: total_tracks={len(keys_all)} "
                f"({cps:.1f} chunks/s, fp32_fallbacks={fp32_fallbacks}, {elapsed:.1f}s)",
                flush=True,
            )

    n_total = len(keys_all)
    if n_total == 0:
        raise RuntimeError(f"No tracks extracted from {len(tar_paths)} tar shards")

    payload: dict[str, np.ndarray] = {
        "keys": np.asarray(keys_all),
        **{k: np.concatenate(v, axis=0) for k, v in chunks_out.items()},
        "meta_json": np.frombuffer(
            json.dumps(
                {
                    "family": family,
                    "n_tracks": n_total,
                    "n_chunks": int(n_chunks),
                    "fp32_fallbacks": fp32_fallbacks,
                    "wall_s": round(time.perf_counter() - t0, 2),
                }
            ).encode("utf-8"),
            dtype=np.uint8,
        ),
    }
    assert_finite_embeddings(payload, label=f"extracted:{out_npz.name}")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    wall = time.perf_counter() - t0
    return {
        "out_npz": str(out_npz),
        "family": family,
        "n_tracks": n_total,
        "n_chunks": int(n_chunks),
        "chunks_per_sec": round((n_total * n_chunks) / max(wall, 1e-6), 2),
        "fp32_fallbacks": fp32_fallbacks,
        "wall_s": round(wall, 2),
    }


# ---------------------------------------------------------------------------
# Fast scalable views, CSLS hubness, Ridge+CSLS queries & two-stage MRL-64
# ---------------------------------------------------------------------------


def _pca_whiten_inductive(
    x: np.ndarray,
    *,
    fit_n: int | None = None,
    k: int,
    eps_ratio: float = 0.01,
    power: float = 0.50,
    drop_pc1: bool = False,
    seed: int = 7,
) -> np.ndarray:
    """Fit PCA whitener strictly on `x[:fit_n]` and inductively transform all rows of `x`.

    Guarantees base-catalog representations `[:fit_n]` are invariant to appended distractors.
    """
    arr = np.asarray(x, dtype=np.float64)
    arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    n_fit = arr.shape[0] if fit_n is None else max(3, min(int(fit_n), arr.shape[0]))
    arr_fit = arr[:n_fit]
    xc = arr_fit - arr_fit.mean(axis=0, keepdims=True)
    mean_eig = float(np.sum(xc * xc) / max((arr_fit.shape[0] - 1) * arr_fit.shape[1], 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    k_eff = max(1, min(int(k), arr_fit.shape[1] - (1 if drop_pc1 else 0), arr_fit.shape[0] - 2))
    wh = PCAWhitener.fit(arr_fit, k=k_eff, lam=lam, power=power, drop_pc1=drop_pc1, seed=seed)
    return wh.transform(arr, l2_norm=True)


@torch.no_grad()
def compute_csls_hubness_fast(
    emb: np.ndarray,
    k: int = 20,
    *,
    chunk_size: int = 2048,
    device: str | torch.device = "cpu",
    ref_emb: np.ndarray | None = None,
) -> np.ndarray:
    """Exact catalog CSLS hubness `r_k(i)` = mean cosine to top-k reference neighbors.

    When `ref_emb` is provided (e.g. frozen base catalog `emb[:n_base]`), hubness is computed
    strictly inductively against `ref_emb` (excluding self for `i < len(ref_emb)`), so adding
    distractors never alters base-item hubness.
    """
    n = int(emb.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    ref = emb if ref_emb is None else ref_emb
    n_ref = int(ref.shape[0])
    if n_ref <= 1:
        return np.zeros(n, dtype=np.float32)
    kk = min(int(k), n_ref - 1)
    dev = torch.device(device)
    e = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32)).to(dev)
    r_t = e.T if ref_emb is None else torch.from_numpy(np.ascontiguousarray(ref, dtype=np.float32)).to(dev).T
    r = np.zeros(n, dtype=np.float32)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        sim = e[i0:i1] @ r_t
        # Mask self-similarity for rows belonging to the reference prefix [0, n_ref)
        if i0 < n_ref:
            self_end = min(i1, n_ref)
            rows = torch.arange(self_end - i0, device=dev)
            sim[rows, rows + i0] = -1e9
        topv = torch.topk(sim, kk, dim=1, sorted=False).values
        r[i0:i1] = topv.mean(dim=1).cpu().numpy()
    return r


def build_haystack_views(
    raw_pool: Mapping[str, np.ndarray | None],
    *,
    n_items: int,
    fit_n: int | None = None,
    device: str = "cpu",
    seed: int = 7,
) -> dict[str, np.ndarray]:
    """Build whitened multi-view embeddings + CSLS hubness for a haystack prefix `[:n_items]`.

    When `fit_n` is specified (e.g. `n_base`), all PCA whiteners and CSLS neighbor reference pools
    are fit STRICTLY on the prefix `[:fit_n]` and applied inductively to `[:n_items]`, eliminating
    transductive distractor leakage.
    """
    n = int(n_items)
    n_fit = n if fit_n is None else max(3, min(int(fit_n), n))
    mu_raw = np.asarray(raw_pool["mulan_emb"][:n], dtype=np.float32)
    c2_raw = np.asarray(raw_pool["clap2_emb"][:n], dtype=np.float32)
    mx_raw = np.asarray(raw_pool["stream_mix"][:n], dtype=np.float32)
    st_raw = np.asarray(raw_pool["stream_stems"][:n], dtype=np.float32)
    cf64 = _l2_norm(np.asarray(raw_pool["cf_d64"][:n], dtype=np.float32), axis=-1).astype(np.float32, copy=False)
    cf256 = _l2_norm(np.asarray(raw_pool["cf_d256"][:n], dtype=np.float32), axis=-1).astype(np.float32, copy=False)
    me_raw = np.asarray(raw_pool["mert_emb"][:n], dtype=np.float32) if raw_pool.get("mert_emb") is not None else None

    mu_s = _pca_whiten_inductive(mu_raw, fit_n=n_fit, k=min(384, mu_raw.shape[1]), eps_ratio=0.005, power=0.50, drop_pc1=False, seed=seed).astype(np.float32)
    clap2_s = _pca_whiten_inductive(c2_raw, fit_n=n_fit, k=min(384, c2_raw.shape[1]), eps_ratio=0.005, power=0.50, drop_pc1=False, seed=seed + 2).astype(np.float32)
    omar_w = _pca_whiten_inductive(mx_raw, fit_n=n_fit, k=min(256, mx_raw.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 3).astype(np.float32)
    stems_w = _pca_whiten_inductive(st_raw, fit_n=n_fit, k=min(256, st_raw.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 4).astype(np.float32)

    if me_raw is not None:
        mert_s = _pca_whiten_inductive(me_raw, fit_n=n_fit, k=min(384, me_raw.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 5).astype(np.float32)
    else:
        mert_cat = _l2_norm(np.concatenate([0.65 * omar_w, 0.55 * stems_w], axis=1), axis=-1)
        mert_s = _pca_whiten_inductive(mert_cat, fit_n=n_fit, k=min(256, mert_cat.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 5).astype(np.float32)

    use_ref = n_fit < n
    views: dict[str, np.ndarray] = {
        "mu_s": mu_s,
        "r_mu_s": compute_csls_hubness_fast(mu_s, 20, device=device, ref_emb=mu_s[:n_fit] if use_ref else None),
        "clap2_s": clap2_s,
        "r_clap2_s": compute_csls_hubness_fast(clap2_s, 20, device=device, ref_emb=clap2_s[:n_fit] if use_ref else None),
        "omar_w": omar_w,
        "r_omar_w": compute_csls_hubness_fast(omar_w, 20, device=device, ref_emb=omar_w[:n_fit] if use_ref else None),
        "stems_w": stems_w,
        "r_stems_w": compute_csls_hubness_fast(stems_w, 20, device=device, ref_emb=stems_w[:n_fit] if use_ref else None),
        "mert_s": mert_s,
        "r_mert_s": compute_csls_hubness_fast(mert_s, 20, device=device, ref_emb=mert_s[:n_fit] if use_ref else None),
        "has_mert_head": np.asarray(me_raw is not None, dtype=bool),
        "cf_d64": cf64,
        "r_cf_d64": compute_csls_hubness_fast(cf64, 20, device=device, ref_emb=cf64[:n_fit] if use_ref else None),
        "cf_d256": cf256,
        "r_cf_d256": compute_csls_hubness_fast(cf256, 20, device=device, ref_emb=cf256[:n_fit] if use_ref else None),
    }
    assert_finite_embeddings(views, label=f"views_n{n}")
    return views


def solve_user_queries(
    emb: np.ndarray,
    user_items: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    bg_n: int | None = None,
    lam_light: float = 18.0,
    lam_heavy: float = 9.0,
    lam_ref_len: float = 60.0,
    bg_scale: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve per-user Ridge (`W_ridge`) and CSLS prototype (`Q_csls`) vectors `(U, D)`.

    When `bg_n` is set (e.g. `n_base`), computes `c_bg` strictly over `emb[:bg_n]` so adding
    distractors never alters user query weights.
    """
    n_items, d = emb.shape
    n_users = len(user_items)
    e64 = np.asarray(emb, dtype=np.float64)
    n_bg = n_items if bg_n is None else max(1, min(int(bg_n), n_items))
    e_bg = e64[:n_bg]
    c_bg = (e_bg.T @ e_bg) / max(n_bg, 1)
    eye = np.eye(d, dtype=np.float64)

    w_ridge = np.zeros((n_users, d), dtype=np.float32)
    q_csls = np.zeros((n_users, d), dtype=np.float32)

    for u, (idx, w) in enumerate(user_items):
        idx_a = np.asarray(idx, dtype=np.int64)
        w_a = np.asarray(w, dtype=np.float64)
        if idx_a.size == 0:
            continue
        w_sum = float(w_a.sum())
        if w_sum <= 0.0:
            w_a = np.ones_like(w_a)
            w_sum = float(w_a.sum())
        a = w_a / w_sum
        xu = e64[idx_a]
        n_u = float(idx_a.size)
        frac = min(n_u / max(lam_ref_len, 1.0), 1.0)
        lam = lam_light + frac * (lam_heavy - lam_light)
        lhs = (xu.T * (a * n_u)) @ xu + bg_scale * c_bg + lam * eye
        rhs = (xu.T @ (a * n_u))
        sol = np.linalg.solve(lhs, rhs)
        sol_norm = float(np.linalg.norm(sol))
        if sol_norm > 1e-12:
            w_ridge[u] = (sol / sol_norm).astype(np.float32)
        q = xu.T @ a
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q_csls[u] = (q / q_norm).astype(np.float32)

    return w_ridge, q_csls


def _zscore_rows_inplace(s: np.ndarray, *, fit_n: int | None = None) -> np.ndarray:
    """Row-wise z-score in-place; when `fit_n` is set, fit stats on `[:, :fit_n]` for distractor invariance."""
    ref = s[:, : int(fit_n)] if (fit_n is not None and 0 < int(fit_n) < s.shape[1]) else s
    mu = ref.mean(axis=1, keepdims=True)
    sd = ref.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    s -= mu
    s /= sd
    return s


def score_single_view_matrix(
    emb: np.ndarray,
    r_hub: np.ndarray,
    w_ridge: np.ndarray,
    q_csls: np.ndarray,
    *,
    w_ridge_mix: float = 0.88,
    w_csls_mix: float = 0.12,
    device: str = "cpu",
) -> np.ndarray:
    """Compute `(U, N)` z-scored Ridge + CSLS score matrix for one view."""
    dev = torch.device(device)
    with torch.no_grad():
        e_t = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32)).to(dev)
        wr_t = torch.from_numpy(np.ascontiguousarray(w_ridge, dtype=np.float32)).to(dev)
        sr = (wr_t @ e_t.T).cpu().numpy()
        _zscore_rows_inplace(sr)
        if w_csls_mix > 0.0:
            qc_t = torch.from_numpy(np.ascontiguousarray(q_csls, dtype=np.float32)).to(dev)
            sc = (qc_t @ e_t.T).cpu().numpy()
            sc -= 0.5 * r_hub[None, :]
            _zscore_rows_inplace(sc)
            sr *= float(w_ridge_mix)
            sr += float(w_csls_mix) * sc
            sr /= float(w_ridge_mix + w_csls_mix)
    return sr


def score_multi_view_matrix(
    views: Mapping[str, np.ndarray],
    queries: Mapping[str, tuple[np.ndarray, np.ndarray]],
    view_weights: Mapping[str, float],
    *,
    w_ridge_mix: float = 0.88,
    w_csls_mix: float = 0.12,
    device: str = "cpu",
) -> np.ndarray:
    """Compute weighted multi-view `(U, N)` score matrix across views."""
    first_key = next(iter(view_weights))
    u = int(queries[first_key][0].shape[0])
    n = int(views[first_key].shape[0])
    total = np.zeros((u, n), dtype=np.float32)
    w_sum = 0.0
    for vname, weight in view_weights.items():
        if weight <= 0.0:
            continue
        wr, qc = queries[vname]
        sv = score_single_view_matrix(
            views[vname],
            views[f"r_{vname}"],
            wr,
            qc,
            w_ridge_mix=w_ridge_mix,
            w_csls_mix=w_csls_mix,
            device=device,
        )
        total += float(weight) * sv
        w_sum += float(weight)
    if w_sum > 0.0:
        total /= w_sum
    return total


def score_two_stage_mrl64_rerank(
    coarse_scores: np.ndarray,
    fine_scores: np.ndarray,
    seen_base_list: Sequence[np.ndarray],
    *,
    coarse_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate exact two-stage `MRL-64` coarse top-K -> fine rerank over `(U, N)`.

    Returns `(combined_scores (U, N), topk_indices (U, K_eff))`.
    Candidates inside each user's top-K coarse shortlist keep their exact fine
    scores (shifted above the coarse tail so top-K order is 100% fine-driven
    while preserving a finite tail for full-catalog ranking & `bits_per_play`).
    """
    u_cnt, n_items = coarse_scores.shape
    k_eff = min(int(coarse_k), n_items)
    out = coarse_scores.astype(np.float32, copy=True)
    topk_all = np.zeros((u_cnt, k_eff), dtype=np.int64)

    for u in range(u_cnt):
        row_c = coarse_scores[u].copy()
        seen = seen_base_list[u]
        if seen.size > 0:
            row_c[seen] = -np.inf
        valid_cnt = int(np.isfinite(row_c).sum())
        ku = min(k_eff, valid_cnt)
        if ku <= 0:
            continue
        if ku < n_items:
            part = np.argpartition(row_c, -ku)[-ku:]
            part = part[np.isfinite(row_c[part])]
        else:
            part = np.where(np.isfinite(row_c))[0]
        topk_all[u, : part.size] = part
        # Audit #5 P0-6: Empirical quantile matching maps the sorted fine shortlist scores onto
        # the exact sorted coarse shortlist values, preserving exact fine ordering within top-K
        # and keeping every shortlisted item >= tail_max without fabricating a +2..+6 sigma step
        # cliff that artificially distorts softmax bits_per_play.
        fine_sub = fine_scores[u, part]
        if part.size > 0:
            coarse_sorted = np.sort(row_c[part])
            fine_order = np.argsort(fine_sub, kind="mergesort")
            matched = np.empty_like(coarse_sorted)
            matched[fine_order] = coarse_sorted
            out[u, part] = matched
    return out, topk_all


# ---------------------------------------------------------------------------
# Needle-in-a-Haystack metrics & disjoint-val bits_per_play
# ---------------------------------------------------------------------------


def compute_needle_metrics(
    scores: np.ndarray,
    seen_base_list: Sequence[np.ndarray],
    targets_list: Sequence[set[int] | Sequence[int]],
    *,
    topk_shortlist: np.ndarray | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Compute exact full-catalog retrieval metrics over 1,000 test users.

    Metrics: `ndcg_20`, `hit_20`, `recall_20`, `recall_100`, `mrr`,
    `median_best_needle_rank`, `median_all_needle_rank`, `mean_best_needle_rank`,
    and optional `coarse_recall_at_k` when `topk_shortlist` is provided.
    Ties are broken with deterministic seeded random tie-breaking (zero index-order bias).
    """
    u_cnt, n_items = scores.shape
    ndcg20_list: list[float] = []
    hit20_list: list[float] = []
    rec20_list: list[float] = []
    rec50_list: list[float] = []
    rec100_list: list[float] = []
    mrr_list: list[float] = []
    best_ranks: list[int] = []
    all_ranks: list[int] = []
    pool_sizes: list[int] = []
    coarse_recalls: list[float] = []

    discounts = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))  # ranks 1..20

    for u in range(u_cnt):
        tgts = sorted({int(t) for t in targets_list[u]})
        if not tgts:
            continue
        row = scores[u].astype(np.float64, copy=True)
        seen = seen_base_list[u]
        unseen_mask = np.ones(n_items, dtype=bool)
        if seen.size > 0:
            row[seen] = -np.inf
            unseen_mask[seen] = False
        # Audit #5 P0-5: Fail closed on any NaN/Inf score among unseen candidates (never NDCG > 1.0!)
        if not np.all(np.isfinite(row[unseen_mask])):
            raise ValueError(f"Non-finite score detected in compute_needle_metrics for user {u}")
        valid_mask = np.isfinite(row)
        pool_sizes.append(int(valid_mask.sum()))

        # Deterministic seeded random tie-breaking so base-catalog indices [0, n_base) never
        # enjoy index-order rank inflation when scores tie (e.g., constant / quantized scorers).
        rng_u = np.random.default_rng(int(seed) * 1_000_003 + int(u))
        tie_key: np.ndarray | None = None
        tgt_arr = np.asarray(tgts, dtype=np.int64)
        tgt_scores = row[tgt_arr]
        if not np.all(np.isfinite(tgt_scores)):
            raise ValueError(f"Non-finite target score in compute_needle_metrics for user {u}")
        ranks = np.empty(tgt_arr.size, dtype=np.int64)
        for ti in range(tgt_arr.size):
            ts = tgt_scores[ti]
            t_idx = int(tgt_arr[ti])
            greater = int(np.sum(row > ts))
            eq_mask = row == ts
            eq_mask[t_idx] = False
            if np.any(eq_mask):
                if tie_key is None:
                    tie_key = rng_u.random(n_items)
                eq_before = int(np.sum(tie_key[eq_mask] > tie_key[t_idx]))
            else:
                eq_before = 0
            ranks[ti] = 1 + greater + eq_before

        min_r = int(ranks.min())
        best_ranks.append(min_r)
        all_ranks.extend(ranks.tolist())
        mrr_list.append(1.0 / float(min_r))
        hit20_list.append(1.0 if min_r <= 20 else 0.0)
        in20 = ranks[ranks <= 20]
        rec20_list.append(float(in20.size) / float(tgt_arr.size))
        rec50_list.append(float(np.sum(ranks <= 50)) / float(tgt_arr.size))
        rec100_list.append(float(np.sum(ranks <= 100)) / float(tgt_arr.size))

        dcg = float(np.sum(discounts[in20 - 1])) if in20.size > 0 else 0.0
        idcg = float(np.sum(discounts[: min(tgt_arr.size, 20)]))
        ndcg20_list.append(dcg / idcg if idcg > 0.0 else 0.0)

        if topk_shortlist is not None:
            sl = set(int(x) for x in topk_shortlist[u].tolist())
            coarse_recalls.append(sum(1 for t in tgts if t in sl) / float(len(tgts)))

    n_eval = len(best_ranks)
    out: dict[str, Any] = {
        "n_users": n_eval,
        "n_items": int(n_items),
        "mean_pool_size": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
        "ndcg_20": float(np.mean(ndcg20_list)) if n_eval else 0.0,
        "hit_20": float(np.mean(hit20_list)) if n_eval else 0.0,
        "recall_20": float(np.mean(rec20_list)) if n_eval else 0.0,
        "recall_50": float(np.mean(rec50_list)) if n_eval else 0.0,
        "recall_100": float(np.mean(rec100_list)) if n_eval else 0.0,
        "mrr": float(np.mean(mrr_list)) if n_eval else 0.0,
        "median_best_needle_rank": float(np.median(best_ranks)) if best_ranks else 0.0,
        "mean_best_needle_rank": float(np.mean(best_ranks)) if best_ranks else 0.0,
        "median_all_needle_rank": float(np.median(all_ranks)) if all_ranks else 0.0,
        "p25_all_needle_rank": float(np.percentile(all_ranks, 25)) if all_ranks else 0.0,
        "p75_all_needle_rank": float(np.percentile(all_ranks, 75)) if all_ranks else 0.0,
    }
    if coarse_recalls:
        out["coarse_recall_at_k"] = float(np.mean(coarse_recalls))
    return out


def _build_cand_and_pos_masks(
    n_items: int,
    seen_base_list: Sequence[np.ndarray],
    targets_list: Sequence[set[int] | Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(pos_mask, cand_mask)` boolean arrays `(U, N)` cleanly."""
    u_cnt = len(seen_base_list)
    cand_mask = np.ones((u_cnt, n_items), dtype=bool)
    pos_mask = np.zeros((u_cnt, n_items), dtype=bool)
    for u in range(u_cnt):
        seen = seen_base_list[u]
        if seen.size > 0:
            cand_mask[u, seen] = False
        tgts = np.asarray(sorted({int(t) for t in targets_list[u]}), dtype=np.int64)
        if tgts.size > 0:
            pos_mask[u, tgts] = True
    pos_mask &= cand_mask
    return pos_mask, cand_mask


def compute_haystack_bits_per_play(
    val_scores: np.ndarray,
    val_seen_base: Sequence[np.ndarray],
    val_targets: Sequence[set[int] | Sequence[int]],
    test_scores: np.ndarray,
    test_seen_base: Sequence[np.ndarray],
    test_targets: Sequence[set[int] | Sequence[int]],
    *,
    objective: str = "user_mean",
) -> dict[str, Any]:
    """Calibrate `tau` strictly on disjoint validation users, then evaluate held-out `bits_per_play`."""
    n_items = int(test_scores.shape[1])
    val_pm, val_cm = _build_cand_and_pos_masks(n_items, val_seen_base, val_targets)
    cal = calibrate_softmax_temperature(val_scores, val_pm, val_cm, objective=objective)
    test_pm, test_cm = _build_cand_and_pos_masks(n_items, test_seen_base, test_targets)
    metrics = compute_bits_per_play_metrics(test_scores, test_pm, test_cm, tau=float(cal["tau"]))
    metrics["tau_source"] = "disjoint_val"
    metrics["val_bits_per_play"] = float(cal["val_bits_per_play"])
    return metrics


# ---------------------------------------------------------------------------
# Retrieval latency benchmarking (single-query CPU ms/user & speedup)
# ---------------------------------------------------------------------------


def benchmark_retrieval_latency(
    views: Mapping[str, np.ndarray],
    queries: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    fused_weights: Mapping[str, float],
    pure_acoustic_weights: Mapping[str, float],
    coarse_k_list: Sequence[int] = (500, 1000, 2000),
    n_warmup: int = 10,
    n_bench_users: int = 100,
) -> dict[str, Any]:
    """Measure CPU single-user retrieval latency (`ms/user`: mean, p50, p95) at haystack size N."""
    cf64 = np.ascontiguousarray(views["cf_d64"], dtype=np.float32)
    r_cf64 = np.ascontiguousarray(views["r_cf_d64"], dtype=np.float32)
    cf256 = np.ascontiguousarray(views["cf_d256"], dtype=np.float32)
    r_cf256 = np.ascontiguousarray(views["r_cf_d256"], dtype=np.float32)
    n_items = int(cf64.shape[0])

    # Pre-stack transposed contiguous matrices for realistic production BLAS matvec
    fused_keys = [k for k, w in fused_weights.items() if w > 0.0]
    pa_keys = [k for k, w in pure_acoustic_weights.items() if w > 0.0]
    view_embs = {k: np.ascontiguousarray(views[k], dtype=np.float32) for k in set(fused_keys) | set(pa_keys)}
    view_rhub = {k: np.ascontiguousarray(views[f"r_{k}"], dtype=np.float32) for k in view_embs}

    u_avail = int(queries["cf_d64"][0].shape[0])
    n_u = min(int(n_bench_users), u_avail)
    n_w = min(int(n_warmup), u_avail)

    def _score_one_user_single(e: np.ndarray, rh: np.ndarray, wr: np.ndarray, qc: np.ndarray) -> np.ndarray:
        sr = e @ wr
        sr = (sr - sr.mean()) / max(float(sr.std()), 1e-8)
        sc = (e @ qc) - 0.5 * rh
        sc = (sc - sc.mean()) / max(float(sc.std()), 1e-8)
        return 0.88 * sr + 0.12 * sc

    def _score_one_user_multi(keys: Sequence[str], weights: Mapping[str, float], u: int) -> np.ndarray:
        tot = np.zeros(n_items, dtype=np.float32)
        wsum = 0.0
        for k in keys:
            w = float(weights[k])
            wr, qc = queries[k]
            tot += w * _score_one_user_single(view_embs[k], view_rhub[k], wr[u], qc[u])
            wsum += w
        return tot / max(wsum, 1e-8)

    def _score_one_user_two_stage_d256(u: int, k_coarse: int) -> np.ndarray:
        wr64, qc64 = queries["cf_d64"]
        coarse = (cf64 @ wr64[u]) * 0.88 + ((cf64 @ qc64[u]) - 0.5 * r_cf64) * 0.12
        kk = min(int(k_coarse), n_items)
        cand = np.argpartition(coarse, -kk)[-kk:]
        wr256, qc256 = queries["cf_d256"]
        sub = cf256[cand]
        sub_r = r_cf256[cand]
        sr = sub @ wr256[u]
        sc = (sub @ qc256[u]) - 0.5 * sub_r
        return 0.88 * sr + 0.12 * sc

    def _score_one_user_two_stage_fused(u: int, k_coarse: int) -> np.ndarray:
        wr64, qc64 = queries["cf_d64"]
        coarse = (cf64 @ wr64[u]) * 0.88 + ((cf64 @ qc64[u]) - 0.5 * r_cf64) * 0.12
        kk = min(int(k_coarse), n_items)
        cand = np.argpartition(coarse, -kk)[-kk:]
        tot = np.zeros(kk, dtype=np.float32)
        wsum = 0.0
        for k in fused_keys:
            w = float(fused_weights[k])
            wr, qc = queries[k]
            sub = view_embs[k][cand]
            sub_r = view_rhub[k][cand]
            sr = sub @ wr[u]
            sr = (sr - sr.mean()) / max(float(sr.std()), 1e-8)
            sc = (sub @ qc[u]) - 0.5 * sub_r
            sc = (sc - sc.mean()) / max(float(sc.std()), 1e-8)
            tot += w * (0.88 * sr + 0.12 * sc)
            wsum += w
        return tot / max(wsum, 1e-8)

    def _time_fn(fn) -> dict[str, float]:
        for u in range(n_w):
            _ = fn(u)
        times_ms: list[float] = []
        for u in range(n_u):
            t0 = time.perf_counter()
            _ = fn(u)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return {
            "mean_ms": float(np.mean(times_ms)),
            "p50_ms": float(np.median(times_ms)),
            "p95_ms": float(np.percentile(times_ms, 95)),
        }

    results: dict[str, Any] = {
        "n_items": n_items,
        "n_bench_users": n_u,
        "bruteforce_cf_d64": _time_fn(lambda u: _score_one_user_single(cf64, r_cf64, queries["cf_d64"][0][u], queries["cf_d64"][1][u])),
        "bruteforce_cf_d256": _time_fn(lambda u: _score_one_user_single(cf256, r_cf256, queries["cf_d256"][0][u], queries["cf_d256"][1][u])),
        "bruteforce_pure_acoustic": _time_fn(lambda u: _score_one_user_multi(pa_keys, pure_acoustic_weights, u)),
        "bruteforce_fused_s1_cf": _time_fn(lambda u: _score_one_user_multi(fused_keys, fused_weights, u)),
    }
    bf_d256 = results["bruteforce_cf_d256"]["mean_ms"]
    bf_fused = results["bruteforce_fused_s1_cf"]["mean_ms"]
    for kc in coarse_k_list:
        r_d256 = _time_fn(lambda u, kk=int(kc): _score_one_user_two_stage_d256(u, kk))
        r_d256["speedup_vs_bruteforce_d256"] = float(bf_d256 / max(r_d256["mean_ms"], 1e-9))
        results[f"mrl64_to_d256_k{int(kc)}"] = r_d256

        r_fused = _time_fn(lambda u, kk=int(kc): _score_one_user_two_stage_fused(u, kk))
        r_fused["speedup_vs_bruteforce_fused"] = float(bf_fused / max(r_fused["mean_ms"], 1e-9))
        results[f"mrl64_to_fused_k{int(kc)}"] = r_fused

    return results


# ---------------------------------------------------------------------------
# Core single-model haystack scaling runner
# ---------------------------------------------------------------------------


PURE_ACOUSTIC_WEIGHTS: dict[str, float] = {
    "mu_s": 0.35,
    "clap2_s": 0.35,
    "mert_s": 0.20,
    "stems_w": 0.10,
}

FUSED_S1_CF_WEIGHTS: dict[str, float] = {
    "cf_d256": 0.45,
    "mu_s": 0.22,
    "clap2_s": 0.23,
    "mert_s": 0.10,
}


def evaluate_model_needle_scaling(
    *,
    model_label: str,
    raw_pool: Mapping[str, np.ndarray | None],
    base_arts: np.ndarray,
    test_train_items: Sequence[tuple[np.ndarray, np.ndarray]],
    test_seen_base: Sequence[np.ndarray],
    test_targets: Sequence[set[int] | Sequence[int]],
    val_train_items: Sequence[tuple[np.ndarray, np.ndarray]],
    val_seen_base: Sequence[np.ndarray],
    val_targets: Sequence[set[int] | Sequence[int]],
    scales: Sequence[int],
    coarse_k_list: Sequence[int] = (500, 1000, 2000),
    device: str = "cpu",
    seed: int = 7,
    n_latency_users: int = 100,
) -> dict[str, Any]:
    """Run full needle-in-a-haystack scaling curve for one model across `scales`."""
    n_base = int(base_arts.shape[0])
    max_avail = int(raw_pool["cf_d64"].shape[0])
    eff_scales: list[int] = []
    for s in scales:
        si = int(s)
        if si < n_base:
            continue
        if si > max_avail:
            si = max_avail
        if si not in eff_scales:
            eff_scales.append(si)
    if n_base not in eff_scales:
        eff_scales = [n_base] + eff_scales
    eff_scales = sorted(set(eff_scales))

    scale_results: dict[str, Any] = {}
    hard_gate_reports: dict[str, Any] = {}

    for n_items in eff_scales:
        t_scale = time.perf_counter()
        views = build_haystack_views(
            raw_pool,
            n_items=n_items,
            fit_n=n_base,
            device=device,
            seed=seed,
        )

        # Solve user Ridge & CSLS queries strictly on base catalog covariance (bg_n=n_base)
        view_names = ["mu_s", "clap2_s", "omar_w", "stems_w", "mert_s", "cf_d64", "cf_d256"]
        test_queries = {vn: solve_user_queries(views[vn], test_train_items, bg_n=n_base) for vn in view_names}
        val_queries = {vn: solve_user_queries(views[vn], val_train_items, bg_n=n_base) for vn in view_names}

        regimes_out: dict[str, Any] = {}

        def _eval_regime(
            name: str,
            cf_regime: str,
            s_test: np.ndarray,
            s_val: np.ndarray,
            *,
            topk_sl: np.ndarray | None = None,
            check_depth_gate: bool = False,
        ) -> None:
            assert_finite_embeddings({"test_scores": s_test, "val_scores": s_val}, label=f"{model_label}:{name}:n{n_items}")
            m = compute_needle_metrics(
                s_test, test_seen_base, test_targets, topk_shortlist=topk_sl, seed=seed + n_items
            )
            bpp = compute_haystack_bits_per_play(
                s_val, val_seen_base, val_targets, s_test, test_seen_base, test_targets
            )
            entry = {
                "cf_regime": cf_regime,
                **m,
                "bits_per_play": float(bpp["bits_per_play"]),
                "bits_per_play_micro": float(bpp["bits_per_play_micro"]),
                "uniform_bits": float(bpp["uniform_bits"]),
                "bits_saved_vs_uniform": float(bpp["bits_saved_vs_uniform"]),
                "val_tau": float(bpp["tau"]),
                "val_bits_per_play": float(bpp["val_bits_per_play"]),
                "tau_source": bpp["tau_source"],
            }
            if check_depth_gate and n_items == n_base:
                unseen_masks = np.ones((len(test_seen_base), n_base), dtype=bool)
                for ui, sb in enumerate(test_seen_base):
                    if sb.size > 0:
                        unseen_masks[ui, sb] = False
                gate = run_hard_gates(
                    depth_variance={
                        "scores": s_test[:, :n_base],
                        "track_artist_id": base_arts,
                        "unseen_masks": unseen_masks,
                        "max_ratio": 1.05,
                        "fallback_to_max_depth": True,
                    }
                )
                hard_gate_reports[f"depth_variance_{name}"] = gate["gates"]["depth_variance"]
            regimes_out[name] = entry

        # 1. 0%-CF Pure Acoustic individual heads + fused pure acoustic
        has_mert_head = bool(np.asarray(views.get("has_mert_head", True)).item())
        for reg_name, vname in (
            ("pure_acoustic_mulan", "mu_s"),
            ("pure_acoustic_clap2", "clap2_s"),
            ("pure_acoustic_stream_mix", "omar_w"),
            ("pure_acoustic_mert", "mert_s"),
        ):
            if vname == "mert_s" and not has_mert_head:
                regimes_out[reg_name] = None
                continue
            st = score_single_view_matrix(views[vname], views[f"r_{vname}"], *test_queries[vname], device=device)
            sv = score_single_view_matrix(views[vname], views[f"r_{vname}"], *val_queries[vname], device=device)
            _eval_regime(reg_name, "0%-CF", st, sv)

        st_pa = score_multi_view_matrix(views, test_queries, PURE_ACOUSTIC_WEIGHTS, device=device)
        sv_pa = score_multi_view_matrix(views, val_queries, PURE_ACOUSTIC_WEIGHTS, device=device)
        _eval_regime("pure_acoustic_fused", "0%-CF", st_pa, sv_pa, check_depth_gate=True)

        # 2. Encoder CF (MRL d64 & full d256)
        st_cf64 = score_single_view_matrix(views["cf_d64"], views["r_cf_d64"], *test_queries["cf_d64"], device=device)
        sv_cf64 = score_single_view_matrix(views["cf_d64"], views["r_cf_d64"], *val_queries["cf_d64"], device=device)
        _eval_regime("encoder_cf_d64", "Encoder CF (d64)", st_cf64, sv_cf64)

        st_cf256 = score_single_view_matrix(views["cf_d256"], views["r_cf_d256"], *test_queries["cf_d256"], device=device)
        sv_cf256 = score_single_view_matrix(views["cf_d256"], views["r_cf_d256"], *val_queries["cf_d256"], device=device)
        _eval_regime("encoder_cf_d256", "Encoder CF (d256)", st_cf256, sv_cf256, check_depth_gate=True)

        # 3. Fused S1+CF
        st_fused = score_multi_view_matrix(views, test_queries, FUSED_S1_CF_WEIGHTS, device=device)
        sv_fused = score_multi_view_matrix(views, val_queries, FUSED_S1_CF_WEIGHTS, device=device)
        _eval_regime("fused_s1_cf_d256", "Fused S1+CF", st_fused, sv_fused, check_depth_gate=True)

        # 4. Two-stage MRL-64 coarse -> d256 / full-head rerank
        for kc in coarse_k_list:
            k_eff = min(int(kc), n_items)
            s_t_2s_d256, sl_d256 = score_two_stage_mrl64_rerank(st_cf64, st_cf256, test_seen_base, coarse_k=k_eff)
            s_v_2s_d256, _ = score_two_stage_mrl64_rerank(sv_cf64, sv_cf256, val_seen_base, coarse_k=k_eff)
            _eval_regime(f"mrl64_to_d256_k{int(kc)}", f"MRL-64->d256 (K={int(kc)})", s_t_2s_d256, s_v_2s_d256, topk_sl=sl_d256)

            s_t_2s_fused, sl_fused = score_two_stage_mrl64_rerank(st_cf64, st_fused, test_seen_base, coarse_k=k_eff)
            s_v_2s_fused, _ = score_two_stage_mrl64_rerank(sv_cf64, sv_fused, val_seen_base, coarse_k=k_eff)
            _eval_regime(f"mrl64_to_fused_k{int(kc)}", f"MRL-64->S1+CF (K={int(kc)})", s_t_2s_fused, s_v_2s_fused, topk_sl=sl_fused)

        # 5. Deterministic random null control (Gate 3 beats-null check)
        rng = np.random.default_rng(seed + n_items)
        st_null = rng.standard_normal((len(test_seen_base), n_items)).astype(np.float32)
        null_metrics = compute_needle_metrics(st_null, test_seen_base, test_targets, seed=seed + n_items + 1)
        regimes_out["random_null"] = {"cf_regime": "Null", **null_metrics}

        gate_null = run_hard_gates(
            placebo_and_null={
                "candidate_score": float(regimes_out["fused_s1_cf_d256"]["ndcg_20"]),
                "baseline_score": float(null_metrics["ndcg_20"]),
                "null_scores": [float(null_metrics["ndcg_20"])],
                "min_delta": 1e-4,
            }
        )
        hard_gate_reports[f"beats_null_n{n_items}"] = gate_null["gates"]["placebo_and_null"]

        # 6. CPU single-user retrieval latency benchmark
        latency = benchmark_retrieval_latency(
            views,
            test_queries,
            fused_weights=FUSED_S1_CF_WEIGHTS,
            pure_acoustic_weights=PURE_ACOUSTIC_WEIGHTS,
            coarse_k_list=coarse_k_list,
            n_bench_users=n_latency_users,
        )

        scale_results[str(n_items)] = {
            "n_items": n_items,
            "n_distractors": n_items - n_base,
            "regimes": regimes_out,
            "latency_cpu": latency,
            "scale_wall_s": round(time.perf_counter() - t_scale, 2),
        }

    return {
        "model": model_label,
        "has_mert_head": raw_pool.get("mert_emb") is not None,
        "n_base": n_base,
        "scales": eff_scales,
        "results_by_scale": scale_results,
        "hard_gates": hard_gate_reports,
    }


# ---------------------------------------------------------------------------
# Benchmark user split loaders (`bench_p6` 1k & `ug1k` 1k, strictly read-only)
# ---------------------------------------------------------------------------


def load_bench_p6_splits(data_root: Path) -> dict[str, Any]:
    """Load `bench_p6` 1,000 stratified test users + 600 strictly disjoint val users."""
    import sqlite3

    from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids

    bdir = data_root / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    corpus_db = bdir / "corpus.sqlite"
    if corpus_db.exists():
        con = sqlite3.connect(f"file:{corpus_db}?mode=ro", uri=True)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(catalog_tracks)").fetchall()}
            has_dz_art = "deezer_artist_id" in cols
            has_dz_trk = "deezer_track_id" in cols
            dz_trk_sel = "deezer_track_id" if has_dz_trk else "NULL"
            dz_art_sel = "deezer_artist_id" if has_dz_art else "NULL"
            where_sql = "WHERE chunk_status = 'ok'" if "chunk_status" in cols else ""
            rows = con.execute(
                f"SELECT track_id, artist_mbid, {dz_trk_sel}, {dz_art_sel} "
                f"FROM catalog_tracks {where_sql} ORDER BY track_id"
            ).fetchall()
        finally:
            con.close()
        if len(rows) != len(arts):
            raise RuntimeError(
                f"bench_p6 corpus.sqlite ok-row count ({len(rows)}) != fast_pack_p6f.npz track count ({len(arts)})"
            )
        arts = canonicalize_entity_artist_ids(
            arts,
            artist_mbids=[r[1] or "" for r in rows],
            deezer_track_ids=[r[2] for r in rows] if has_dz_trk else None,
            deezer_artist_ids=[r[3] for r in rows] if has_dz_art else None,
        )
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts
    )
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    if not train_meta.get("zero_overlap_verified", False):
        raise HardGateViolation("bench_p6 train_npz missing zero_overlap_verified=True")
    if not set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist())):
        raise HardGateViolation("bench_p6 train/eval user overlap detected")

    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz,
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=arts,
    )
    val_orig_ids = train_orig_ids[val_local_ids]
    if not set(val_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist())):
        raise HardGateViolation("bench_p6 disjoint val/eval user overlap detected")

    test_seen_base = [
        np.where(np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]
    val_seen_base = [
        np.where(np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    return {
        "name": "bench_p6",
        "arts": arts,
        "test_train_items": [u["c_train_items"] for u in eval_users],
        "test_seen_base": test_seen_base,
        "test_targets": [u["c_test_tracks"] for u in eval_users],
        "val_train_items": [u["c_train_items"] for u in val_users],
        "val_seen_base": val_seen_base,
        "val_targets": [u["c_test_tracks"] for u in val_users],
        "n_test_users": len(eval_users),
        "n_val_users": len(val_users),
    }


def load_ug1k_splits(data_root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Load `ug1k` 1,000 underground test users + disjoint external-LB validation users."""
    ug_dir = data_root / "bench_underground_1k"
    ug = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(ug["track_artist_id"], dtype=np.int64)
    c_splits = ug["c_splits"]

    ext_npz = ug_dir / "external_lb_underground.npz"
    with np.load(ext_npz, allow_pickle=False) as ed:
        ext_meta = json.loads(bytes(ed["meta_json"]).decode("utf-8"))
        t_ptr = np.asarray(ed["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(ed["t_idx"], dtype=np.int64)
        t_cnt = np.asarray(ed["t_cnt"], dtype=np.int64)
        ext_uids = (
            set(str(x) for x in np.asarray(ed["user_ids"]).tolist())
            if "user_ids" in ed.files
            else None
        )
    if int(ext_meta.get("overlap_with_bench_users", -1)) != 0:
        raise HardGateViolation(f"ug1k external LB overlap_with_bench_users={ext_meta.get('overlap_with_bench_users')}")
    if ext_uids is not None and "users" in ug:
        bench_uids = {str(u.get("user_id", "")) for u in ug["users"] if u.get("user_id") is not None}
        if not ext_uids.isdisjoint(bench_uids):
            raise HardGateViolation("ug1k external LB user_ids overlap bench users")

    rng_u = np.random.default_rng(seed + 700)
    all_ext: list[dict[str, Any]] = []
    for u_i in rng_u.permutation(len(t_ptr) - 1):
        p0, p1 = int(t_ptr[u_i]), int(t_ptr[u_i + 1])
        if (p1 - p0) < 15 or (p1 - p0) > 1200:
            continue
        idxs = t_idx[p0:p1].astype(np.int64)
        cnts = t_cnt[p0:p1].astype(np.float32)
        u_arts = arts[idxs]
        uniq_a = np.unique(u_arts)
        if len(uniq_a) < 8:
            continue
        n_hold = min(max(2, round(0.20 * len(uniq_a))), len(uniq_a) - 3)
        hold_a = {int(a) for a in rng_u.choice(uniq_a, size=n_hold, replace=False)}
        is_hold = np.array([int(a) in hold_a for a in u_arts], dtype=bool)
        if int(is_hold.sum()) < 2 or int((~is_hold).sum()) < 8:
            continue
        tr_idx, te_idx = idxs[~is_hold], idxs[is_hold]
        all_ext.append(
            {
                "c_train_items": (tr_idx, np.log1p(cnts[~is_hold]).astype(np.float32)),
                "c_seen_artists": {int(a) for a in arts[tr_idx]},
                "c_test_tracks": {int(x) for x in te_idx},
            }
        )
        if len(all_ext) >= 3400:
            break
    n_u_tr_loc = int(0.82 * len(all_ext))
    val_users = all_ext[n_u_tr_loc:]

    test_seen_base = [
        np.where(np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in c_splits
    ]
    val_seen_base = [
        np.where(np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    return {
        "name": "ug1k",
        "arts": arts,
        "test_train_items": ug["c_train_items"],
        "test_seen_base": test_seen_base,
        "test_targets": [sp.test_tracks for sp in c_splits],
        "val_train_items": [u["c_train_items"] for u in val_users],
        "val_seen_base": val_seen_base,
        "val_targets": [u["c_test_tracks"] for u in val_users],
        "n_test_users": len(c_splits),
        "n_val_users": len(val_users),
    }


__all__ = [
    "FUSED_S1_CF_WEIGHTS",
    "PURE_ACOUSTIC_WEIGHTS",
    "TrackRecord",
    "assemble_embedding_pool",
    "assert_finite_embeddings",
    "assert_needle_zero_leakage",
    "benchmark_retrieval_latency",
    "build_haystack_views",
    "canonical_artist_keys",
    "canonical_track_key",
    "compute_csls_hubness_fast",
    "compute_haystack_bits_per_play",
    "compute_needle_metrics",
    "evaluate_model_needle_scaling",
    "extract_tar_shards_embeddings_torch",
    "filter_clean_distractors",
    "load_bench_p6_splits",
    "load_blocklist_sets",
    "load_jsonl_manifest_records",
    "load_mtt_records",
    "load_personal_records",
    "load_source_embeddings",
    "load_sqlite_catalog_records",
    "load_ug1k_splits",
    "score_multi_view_matrix",
    "score_single_view_matrix",
    "score_two_stage_mrl64_rerank",
    "solve_user_queries",
]
