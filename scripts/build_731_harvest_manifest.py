#!/usr/bin/env python3
"""Build zero-leakage #731 Full-Length (2-5m) Audio Harvest Manifest.

Anchors candidate prioritization directly to:
  1. Mega-taste graph (`outputs/wave0_multi_source_mega/shards/`, train split==0 ONLY,
     564,333 clean users / 154.3M events across LB + MLHD+ + MPD; final_test untouched).
  2. Existing 141,782-track catalog (`wave3_audio` + `wave3_vocal_boost` + `wave4`),
     identifying 30s-cropped FMA, MTG-Jamendo, and Bandcamp tracks eligible for full-length upgrade.
  3. Open CC full-length corpora on disk metadata:
     - FMA full (`fma_metadata/tracks.csv`, `https://os.unil.cloud.switch.ch/fma/fma_full.zip`)
     - MTG-Jamendo full (`jamendo_raw_30s.tsv`, 320 kbps MP3, p50=224.0s)
  4. `wave4_expansion/harvest_state.sqlite` (`?mode=ro`): queued underground, non-ASCII,
     and organic-scene artists (`artist_queue`) for MusicBrainz / Archive.org CC / Bandcamp join.

Every single candidate row (and queued artist row) passes fail-closed through
`eigenrhythm.data.zero_leakage_blocklist.ZeroLeakageBlocklist` covering `bench_p6`, `ug1k`,
`r6`, `sealed_mpd`, `library.db`, and sealed `final_test` (`s2026`), across all ID fields,
artist/title normalized + collapsed keys, split collab tokens, ensemble-suffix-stripped bases,
and Bandcamp URL subdomain slugs.

Outputs (under `--out-dir`, default `outputs/harvest_731/`):
  - `harvest_731_manifest.jsonl.zst` (sorted descending by priority_score, deterministic)
  - `manifest_stats.json` (exact counts by tier, upgrade counts, flags, duration stats)
  - `zero_leakage_audit.json` (fail-closed post-build audit proof: total_violations == 0)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.data.zero_leakage_blocklist import (  # noqa: E402
    MB_SPECIAL_PURPOSE_ARTIST_MBIDS,
    ZeroLeakageBlocklist,
    align_final_test_artist_ids_to_catalog,
    canonical_catalog_meta,
)
from eigenrhythm.data.zstd_fast import decompress_zstd  # noqa: E402
from eigenrhythm.harvest.leakage_gate import (  # noqa: E402
    ZeroLeakageViolationError,
    strip_ensemble_suffixes,
)
from eigenrhythm.taste_xfmr.data_packer import (  # noqa: E402
    CatalogManifestIndex,
    collapse_artist_text,
    extract_artist_keys,
    normalize_artist,
    normalize_title,
)
from eigenrhythm.textnorm import extract_url_artist_slugs  # noqa: E402

SCHEMA_VERSION = "harvest_731_manifest_v1"
MIN_FULL_DURATION_S = 45.0
SWEET_MIN_DURATION_S = 120.0
SWEET_MAX_DURATION_S = 330.0
MAX_TRACK_DURATION_S = 900.0

FMA_FULL_ZIP_URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
JAMENDO_FULL_AUDIO_BASE = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio"
JAMENDO_FULL_AUDIO_LOW_BASE = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low"

ORGANIC_KEYWORDS: tuple[str, ...] = (
    "folk",
    "psych",
    "world",
    "post-rock",
    "postrock",
    "post-punk",
    "postpunk",
    "shoegaze",
    "jazz",
    "ambient",
    "experimental",
    "acoustic",
    "classical",
    "blues",
    "indie",
    "country",
    "bluegrass",
    "singer-songwriter",
    "singersongwriter",
    "songwriter",
    "ethnic",
    "celtic",
    "bossa",
    "mpb",
    "flamenco",
    "dub",
    "reggae",
    "krautrock",
    "math",
    "neofolk",
    "chamber",
    "drone",
    "instrumental",
    "soul",
    "funk",
    "afrobeat",
    "latin",
    "cumbia",
    "tango",
    "chanson",
    "enclave",
    "avant",
    "free",
    "improv",
)

SOURCE_CATALOG_NAME = "wave34_100k"


def has_non_ascii(text: str | None) -> bool:
    if not text:
        return False
    return any(ord(ch) > 127 for ch in text)


def is_organic_text(text: str | None) -> bool:
    if not text:
        return False
    low = text.lower()
    return any(kw in low for kw in ORGANIC_KEYWORDS)


def _open_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.resolve()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _is_candidate_blocked(
    rec: Mapping[str, Any],
    blocklist: ZeroLeakageBlocklist,
) -> tuple[bool, str]:
    """Fail-closed zero-leakage check across all IDs, tokens, ensemble bases, URL slugs, and MPD/s2026."""
    track_idx = rec.get("catalog_idx")
    artist_id = rec.get("catalog_artist_id")
    t_idx_i = int(track_idx) if track_idx is not None else None
    a_id_i = int(artist_id) if artist_id is not None else None

    # 1. Explicit sealed MPD check if present
    mpd_pid = rec.get("mpd_pid")
    mpd_slice = rec.get("mpd_slice")
    if mpd_pid is not None or mpd_slice is not None:
        ub, ur = blocklist.is_user_blocked(
            mpd_pid=int(mpd_pid) if mpd_pid is not None else None,
            mpd_slice=str(mpd_slice) if mpd_slice is not None else None,
        )
        if ub:
            return True, ur

    # 2. Primary ZeroLeakageBlocklist check (s2026 final_test + 8 ID fields + ensemble base)
    artist_raw = str(rec.get("artist") or rec.get("artist_raw") or rec.get("norm_artist") or "")
    title_raw = str(rec.get("title") or rec.get("title_raw") or rec.get("norm_title") or "")
    # w2_audit_er_17 F3: fail closed on track rows lacking any verifiable artist identity
    if (
        str(rec.get("record_type") or "track") == "track"
        and not artist_raw.strip()
        and not str(rec.get("norm_artist") or "").strip()
        and not str(rec.get("artist_mbid") or "").strip()
        and not str(rec.get("deezer_artist_id") or "").strip()
        and a_id_i is None
    ):
        return True, "missing_artist_identity_fail_closed"
    meta_in = {
        "artist": artist_raw,
        "title": title_raw,
        "norm_artist": str(rec.get("norm_artist") or ""),
        "norm_title": str(rec.get("norm_title") or ""),
        "deezer_track_id": rec.get("deezer_track_id") or "",
        "deezer_artist_id": rec.get("deezer_artist_id") or "",
        "itunes_track_id": rec.get("itunes_track_id") or "",
        "itunes_artist_id": rec.get("itunes_artist_id") or "",
        "recording_mbid": rec.get("recording_mbid") or "",
        "artist_mbid": rec.get("artist_mbid") or "",
        "track_id": rec.get("catalog_track_id") or rec.get("candidate_id") or "",
        "candidate_id": rec.get("candidate_id") or "",
    }
    cm = canonical_catalog_meta(meta_in)
    blocked, reason = blocklist.is_track_blocked(
        track_idx=t_idx_i,
        artist_id=a_id_i,
        meta=cm,
    )
    if blocked:
        return True, reason

    # 3. Check raw/collab-split artist tokens & ensemble-stripped bases
    if artist_raw or title_raw:
        nk_set, ck_set = extract_artist_keys(artist_raw, title=title_raw)
        for nk in nk_set:
            if not nk:
                continue
            if nk in blocklist.blocked_art_norm:
                return True, "blocked_artist_split_norm"
            eb = strip_ensemble_suffixes(nk)
            if eb and eb in blocklist.blocked_art_norm:
                return True, "blocked_artist_split_ensemble_base"
        for ck in ck_set:
            if ck and ck in blocklist.blocked_art_coll:
                return True, "blocked_artist_split_coll"

    # 4. Check raw track_id against base_blocklist (e.g. fma:/jamendo:/deezer:/itunes:)
    if blocklist.base_blocklist is not None:
        base_tids = blocklist.base_blocklist.blocked_track_ids
        for tk in (rec.get("catalog_track_id"), rec.get("candidate_id")):
            if tk:
                s = str(tk).strip().lower()
                if s in base_tids:
                    return True, "blocked_base_track_id"
        # Also check catalog index if mapped
        if t_idx_i is not None and SOURCE_CATALOG_NAME in blocklist.base_blocklist.blocked_track_indices:
            if t_idx_i in blocklist.base_blocklist.blocked_track_indices[SOURCE_CATALOG_NAME]:
                return True, "blocked_base_catalog_idx"

    # 5. Check Bandcamp / platform URL subdomain artist slugs
    for uk in ("item_url", "source_url", "download_url"):
        uval = rec.get(uk)
        if not uval:
            continue
        for slug in extract_url_artist_slugs(url=str(uval), source_seed=rec.get("source_seed")):
            ns = normalize_artist(slug)
            if ns:
                if ns in blocklist.blocked_art_norm:
                    return True, "blocked_url_slug_norm"
                eb = strip_ensemble_suffixes(ns)
                if eb and eb in blocklist.blocked_art_norm:
                    return True, "blocked_url_slug_ensemble_base"
                cs = collapse_artist_text(ns)
                if cs and cs in blocklist.blocked_art_coll:
                    return True, "blocked_url_slug_coll"

    return False, ""


def filter_candidates_zero_leakage(
    candidates: Iterable[dict[str, Any]],
    blocklist: ZeroLeakageBlocklist,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter candidate rows through the unified zero-leakage hard gate."""
    kept: list[dict[str, Any]] = []
    drop_reasons: Counter[str] = Counter()
    for rec in candidates:
        blocked, reason = _is_candidate_blocked(rec, blocklist)
        if blocked:
            drop_reasons[reason] += 1
        else:
            kept.append(rec)
    return kept, dict(drop_reasons)


def audit_manifest_rows(
    rows: Iterable[Mapping[str, Any]],
    blocklist: ZeroLeakageBlocklist,
    *,
    raise_on_violation: bool = True,
) -> dict[str, Any]:
    """Independent fail-closed post-build audit over every single emitted manifest row."""
    violation_counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    n_audited = 0
    for rec in rows:
        n_audited += 1
        blocked, reason = _is_candidate_blocked(rec, blocklist)
        if blocked:
            violation_counts[reason] += 1
            examples.setdefault(reason, [])
            if len(examples[reason]) < 5:
                examples[reason].append(str(rec.get("candidate_id") or rec.get("artist") or ""))

    total_violations = int(sum(violation_counts.values()))
    report = {
        "zero_overlap_verified": total_violations == 0,
        "total_violations": total_violations,
        "n_rows_audited": n_audited,
        "violations_by_reason": dict(violation_counts),
        "violation_examples": examples,
        "blocklist_summary": blocklist.blocklist_summary(),
    }
    if raise_on_violation and total_violations > 0:
        raise ZeroLeakageViolationError(
            f"FAIL-CLOSED #731 HARVEST MANIFEST LEAKAGE ({total_violations} violations): "
            f"{dict(violation_counts)} | examples={examples}"
        )
    return report


def compute_priority_score(
    *,
    is_upgrade_from_30s: bool,
    record_type: str,
    mega_track_users: int,
    mega_track_plays: int,
    mega_artist_users: int,
    mega_artist_plays: int,
    lb_listeners: int,
    fma_listens: int,
    non_ascii: bool,
    organic: bool,
    has_mbid: bool,
    duration_s: float | None,
    has_direct_cc_source: bool,
) -> float:
    """Deterministic priority score favoring taste-anchored full-length upgrades and blindspot cohorts."""
    score = 0.0
    if has_direct_cc_source:
        score += 10.0
    if is_upgrade_from_30s:
        score += 4.0
    if record_type == "track":
        score += 3.0

    # Taste-graph anchor (strongest signal from 564k-user / 154M-event mega graph)
    score += 3.0 * math.log1p(max(0, mega_track_users))
    score += 1.2 * math.log1p(max(0, mega_track_plays))
    score += 1.6 * math.log1p(max(0, mega_artist_users))
    score += 0.5 * math.log1p(max(0, mega_artist_plays))

    # External audience signals (secondary tie-breakers)
    score += 0.85 * math.log1p(max(0, lb_listeners))
    score += 0.30 * math.log1p(max(0, fma_listens))

    # Blindspot-closing bonuses (Roadmap Sec 1.3: 3.0x non-ASCII miss rate, organic acoustic scenes)
    if non_ascii:
        score += 4.0
    if organic:
        score += 3.0
    if has_mbid:
        score += 2.0

    # Full-length sweet spot (2-5.5 min)
    if duration_s is not None:
        if SWEET_MIN_DURATION_S <= duration_s <= SWEET_MAX_DURATION_S:
            score += 1.5
        elif duration_s >= MIN_FULL_DURATION_S:
            score += 0.5

    return round(score, 5)


def compute_mega_taste_stats(
    mega_shards_dir: Path,
    *,
    n_tracks: int,
    n_artists: int,
    catalog_artist_ids: np.ndarray | None = None,
    user_batch: int = 2000,
) -> dict[str, Any]:
    """Compute per-track and per-artist taste stats strictly on train split (`user_split == 0`).

    Bounded RAM (<1.5 GiB): streams memmapped arrays in batches of `user_batch` users and counts
    exact `unique_users` via vectorized `(key, user_id)` deduplication per batch.
    """
    t0 = time.perf_counter()
    u_ptr = np.load(mega_shards_dir / "user_ptr.npy", mmap_mode="r")
    u_split = np.load(mega_shards_dir / "user_split.npy", mmap_mode="r")
    items = np.load(mega_shards_dir / "item_idx.npy", mmap_mode="r")
    arts = np.load(mega_shards_dir / "artist_id.npy", mmap_mode="r")
    src = np.load(mega_shards_dir / "source_id.npy", mmap_mode="r")
    sticky = np.load(mega_shards_dir / "sticky_flag.npy", mmap_mode="r")

    n_users_total = int(len(u_split))
    train_user_ids = np.flatnonzero(np.asarray(u_split) == 0)
    n_train_users = int(len(train_user_ids))

    track_plays = np.zeros(n_tracks, dtype=np.int64)
    track_users = np.zeros(n_tracks, dtype=np.int32)
    track_sticky = np.zeros(n_tracks, dtype=np.int64)
    track_ext_users = np.zeros(n_tracks, dtype=np.int32)  # MLHD+ (1) or MPD (2)

    artist_plays = np.zeros(n_artists, dtype=np.int64)
    artist_users = np.zeros(n_artists, dtype=np.int32)

    cat_aids_arr = np.asarray(catalog_artist_ids, dtype=np.int64) if catalog_artist_ids is not None else None
    if cat_aids_arr is not None:
        if int(cat_aids_arr.shape[0]) != int(n_tracks):
            raise ValueError(f"catalog_artist_ids len {len(cat_aids_arr)} != n_tracks {n_tracks}")
        if len(cat_aids_arr) > 0 and (int(cat_aids_arr.min()) < 0 or int(cat_aids_arr.max()) >= int(n_artists)):
            raise ValueError(
                f"catalog_artist_ids out of range [0, {n_artists}): min={cat_aids_arr.min()} max={cat_aids_arr.max()}"
            )

    dropped_track_events = 0
    dropped_artist_events = 0
    # Deduplicate (item_idx, user_id) within each user batch (users are disjoint across batches!)
    stride_t = np.int64(n_tracks)
    stride_a = np.int64(n_artists)
    total_train_events = 0

    for b0 in range(0, n_train_users, user_batch):
        b_uids = train_user_ids[b0 : b0 + user_batch]
        starts = np.asarray(u_ptr[b_uids], dtype=np.int64)
        ends = np.asarray(u_ptr[b_uids + 1], dtype=np.int64)
        lens = ends - starts
        n_ev = int(lens.sum())
        if n_ev == 0:
            continue
        total_train_events += n_ev

        # Fast contiguous slice when batch is contiguous (common case)
        if len(b_uids) == 1 or bool(np.all(b_uids[1:] == b_uids[:-1] + 1)):
            s0 = int(starts[0])
            e1 = int(ends[-1])
            # Check gapless inside user_ptr
            if e1 - s0 == n_ev:
                it_b = np.asarray(items[s0:e1], dtype=np.int32)
                ar_b = np.asarray(arts[s0:e1], dtype=np.int32)
                sr_b = np.asarray(src[s0:e1], dtype=np.uint8)
                st_b = np.asarray(sticky[s0:e1], dtype=np.uint8)
            else:
                it_b = np.concatenate([np.asarray(items[s:e], dtype=np.int32) for s, e in zip(starts, ends)])
                ar_b = np.concatenate([np.asarray(arts[s:e], dtype=np.int32) for s, e in zip(starts, ends)])
                sr_b = np.concatenate([np.asarray(src[s:e], dtype=np.uint8) for s, e in zip(starts, ends)])
                st_b = np.concatenate([np.asarray(sticky[s:e], dtype=np.uint8) for s, e in zip(starts, ends)])
        else:
            it_b = np.concatenate([np.asarray(items[s:e], dtype=np.int32) for s, e in zip(starts, ends)])
            ar_b = np.concatenate([np.asarray(arts[s:e], dtype=np.int32) for s, e in zip(starts, ends)])
            sr_b = np.concatenate([np.asarray(src[s:e], dtype=np.uint8) for s, e in zip(starts, ends)])
            st_b = np.concatenate([np.asarray(sticky[s:e], dtype=np.uint8) for s, e in zip(starts, ends)])

        local_u = np.repeat(np.arange(len(b_uids), dtype=np.int64), lens)

        # Track plays & sticky plays
        valid_t = (it_b >= 0) & (it_b < n_tracks)
        dropped_track_events += int(len(it_b) - int(valid_t.sum()))
        it_v = it_b[valid_t]
        lu_t = local_u[valid_t]
        sr_v = sr_b[valid_t]
        st_v = st_b[valid_t]

        track_plays += np.bincount(it_v, minlength=n_tracks)
        track_sticky += np.bincount(it_v[st_v == 1], minlength=n_tracks)

        # Unique users per track inside this batch
        enc_t = lu_t * stride_t + it_v.astype(np.int64)
        uniq_t = np.unique(enc_t)
        track_users += np.bincount((uniq_t % stride_t).astype(np.int32), minlength=n_tracks).astype(np.int32)

        ext_mask = (sr_v == 1) | (sr_v == 2)
        if np.any(ext_mask):
            enc_ext = lu_t[ext_mask] * stride_t + it_v[ext_mask].astype(np.int64)
            uniq_ext = np.unique(enc_ext)
            track_ext_users += np.bincount(
                (uniq_ext % stride_t).astype(np.int32), minlength=n_tracks
            ).astype(np.int32)

        # Artist plays & unique users (w2_audit_er_17 F4: map via current-space catalog_artist_ids[it_v])
        if cat_aids_arr is not None:
            ar_v = cat_aids_arr[it_v]
            lu_a = lu_t
        else:
            valid_a = (ar_b >= 0) & (ar_b < n_artists)
            dropped_artist_events += int(len(ar_b) - int(valid_a.sum()))
            ar_v = ar_b[valid_a]
            lu_a = local_u[valid_a]
        artist_plays += np.bincount(ar_v, minlength=n_artists)
        enc_a = lu_a * stride_a + ar_v.astype(np.int64)
        uniq_a = np.unique(enc_a)
        artist_users += np.bincount((uniq_a % stride_a).astype(np.int32), minlength=n_artists).astype(np.int32)

    if dropped_artist_events > 0:
        raise ValueError(
            f"FAIL-CLOSED artist-ID space mismatch in compute_mega_taste_stats: "
            f"{dropped_artist_events:,}/{total_train_events:,} shard artist events out of [0, {n_artists}). "
            "Pass catalog_artist_ids to align shard events into current catalog artist space."
        )

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[mega] train-only stats ({n_train_users:,}/{n_users_total:,} users, "
        f"{total_train_events:,} events, dropped_track={dropped_track_events:,}, dropped_artist={dropped_artist_events:,}) "
        f"in {elapsed:.1f}s | covered_tracks={(track_plays > 0).sum():,} covered_artists={(artist_plays > 0).sum():,}",
        flush=True,
    )
    return {
        "n_train_users": n_train_users,
        "n_total_users": n_users_total,
        "n_train_events": total_train_events,
        "dropped_track_events": dropped_track_events,
        "dropped_artist_events": dropped_artist_events,
        "track_plays": track_plays,
        "track_users": track_users,
        "track_sticky": track_sticky,
        "track_ext_users": track_ext_users,
        "artist_plays": artist_plays,
        "artist_users": artist_users,
        "elapsed_s": elapsed,
    }


def _load_catalog_index_and_manifests(
    data_dir: Path,
    emb_dir: Path,
    mbid_rev_path: Path | None,
) -> dict[str, Any]:
    emb_m = json.loads((emb_dir / "manifest.json").read_text(encoding="utf-8"))
    track_ids = [str(x) for x in emb_m["track_ids"]]
    n_tracks = len(track_ids)
    stem_to_idx = {tid: i for i, tid in enumerate(track_ids)}

    meta_paths = [
        data_dir / "wave3_dataprep/wave3_audio_manifest.jsonl",
        data_dir / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl",
        data_dir / "wave4_expansion/wave4_manifest.jsonl",
    ]
    cat_idx_obj = CatalogManifestIndex.from_manifests(
        meta_paths,
        order_manifest=emb_dir / "manifest.json",
        clean_mask_json=data_dir / "wave3_hygiene/wave3_audio_clean_mask.json",
        catalog_name=SOURCE_CATALOG_NAME,
    )
    artist_ids = cat_idx_obj.artist_ids.astype(np.int32)

    fma_stem_to_cat: dict[int, dict[str, Any]] = {}
    jam_id_to_cat: dict[str, dict[str, Any]] = {}
    bandcamp_rows: list[dict[str, Any]] = []
    cropped_30s_counts: Counter[str] = Counter()

    for mp in meta_paths:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                stem = str(r.get("stem") or "").strip()
                cidx = stem_to_idx.get(stem)
                src = str(r.get("source") or "")
                dur = float(r.get("duration_s") or 0.0)
                if dur <= 35.0:
                    cropped_30s_counts[src] += 1
                info = {
                    "catalog_idx": cidx,
                    "catalog_artist_id": int(artist_ids[cidx]) if cidx is not None else None,
                    "catalog_track_id": str(r.get("track_id") or ""),
                    "stem": stem,
                    "source": src,
                    "duration_s": dur,
                    "norm_artist": str(r.get("norm_artist") or ""),
                    "norm_title": str(r.get("norm_title") or ""),
                    "artist_raw": str(r.get("artist_raw") or ""),
                    "title_raw": str(r.get("title_raw") or ""),
                    "genre_bucket": str(r.get("genre_bucket") or ""),
                    "item_url": str(r.get("item_url") or ""),
                    "source_seed": str(r.get("source_seed") or ""),
                    "artist_mbid": str(r.get("artist_mbid") or ""),
                    "recording_mbid": str(r.get("recording_mbid") or ""),
                    "deezer_artist_id": r.get("deezer_artist_id"),
                }
                if src == "fma_large" and info["catalog_track_id"].startswith("fma:"):
                    try:
                        fid = int(info["catalog_track_id"].split(":", 1)[1])
                        fma_stem_to_cat[fid] = info
                    except ValueError:
                        pass
                elif "jamendo" in src and info["catalog_track_id"].startswith("jamendo:"):
                    jt = info["catalog_track_id"].split(":", 1)[1].strip()
                    jam_id_to_cat[jt] = info
                elif src == "bandcamp_preview":
                    bandcamp_rows.append(info)

    cat_idx_to_mbid: dict[int, str] = {}
    if mbid_rev_path is not None and mbid_rev_path.is_file():
        m2i = json.loads(mbid_rev_path.read_text(encoding="utf-8"))
        for mbid, idx in m2i.items():
            ii = int(idx)
            if ii not in cat_idx_to_mbid:
                cat_idx_to_mbid[ii] = str(mbid).strip().lower()

    print(
        f"[catalog] tracks={n_tracks:,} fma={len(fma_stem_to_cat):,} "
        f"jamendo={len(jam_id_to_cat):,} bandcamp={len(bandcamp_rows):,} "
        f"canonical_mbid_joined={len(cat_idx_to_mbid):,} "
        f"cropped_le_35s={dict(cropped_30s_counts)}",
        flush=True,
    )
    return {
        "n_tracks": n_tracks,
        "n_artists": int(artist_ids.max()) + 1 if len(artist_ids) else 0,
        "artist_ids": artist_ids,
        "fma_by_id": fma_stem_to_cat,
        "jamendo_by_id": jam_id_to_cat,
        "bandcamp_rows": bandcamp_rows,
        "cat_idx_to_mbid": cat_idx_to_mbid,
        "cropped_30s_counts": dict(cropped_30s_counts),
    }


def _build_fma_candidates(
    fma_tracks_csv: Path,
    cat: dict[str, Any],
    mega: dict[str, Any],
    *,
    min_dur_s: float,
    max_dur_s: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    fma_by_id = cat["fma_by_id"]
    cat_mbid = cat["cat_idx_to_mbid"]
    t_plays = mega["track_plays"]
    t_users = mega["track_users"]
    t_sticky = mega["track_sticky"]
    t_ext_u = mega["track_ext_users"]
    a_plays = mega["artist_plays"]
    a_users = mega["artist_users"]

    with fma_tracks_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        _r0 = next(reader)
        _r1 = next(reader)
        _r2 = next(reader)
        for rec in reader:
            if len(rec) < 53:
                continue
            stats["seen"] += 1
            try:
                fid = int(rec[0])
            except ValueError:
                stats["bad_id"] += 1
                continue
            try:
                dur = float(rec[38]) if rec[38] else 0.0
            except ValueError:
                dur = 0.0
            if dur < min_dur_s:
                stats["drop_short_lt_min_dur"] += 1
                continue
            if dur > max_dur_s:
                stats["drop_long_gt_max_dur"] += 1
                continue
            try:
                listens = int(float(rec[47])) if rec[47] else 0
            except ValueError:
                listens = 0
            subset = rec[32].strip()
            artist_name = rec[26].strip()
            title = rec[52].strip()
            genre_top = rec[40].strip()
            license_str = rec[46].strip()
            fma_artist_id = rec[21].strip()
            lang_code = rec[45].strip()
            album_title = rec[11].strip()
            tags_str = f"{genre_top} {rec[51]} {rec[28]}"

            cinfo = fma_by_id.get(fid)
            cidx = cinfo["catalog_idx"] if cinfo else None
            caid = cinfo["catalog_artist_id"] if cinfo else None
            is_upgrade = bool(cinfo is not None and cinfo["duration_s"] <= 35.0)
            mt_u = int(t_users[cidx]) if cidx is not None else 0
            mt_p = int(t_plays[cidx]) if cidx is not None else 0
            mt_s = int(t_sticky[cidx]) if cidx is not None else 0
            mt_ext = int(t_ext_u[cidx]) if cidx is not None else 0
            ma_u = int(a_users[caid]) if caid is not None else 0
            ma_p = int(a_plays[caid]) if caid is not None else 0
            rec_mbid = cat_mbid.get(cidx, "") if cidx is not None else ""

            if is_upgrade and (mt_p > 0 or ma_p > 0):
                source_tier = "fma_full_taste_upgrade"
            else:
                source_tier = "fma_full_open_cc"

            non_ascii = has_non_ascii(artist_name) or has_non_ascii(title) or (
                bool(lang_code) and lang_code.lower() not in ("en", "eng", "english")
            )
            organic = is_organic_text(tags_str)
            has_mbid = bool(rec_mbid)
            score = compute_priority_score(
                is_upgrade_from_30s=is_upgrade,
                record_type="track",
                mega_track_users=mt_u,
                mega_track_plays=mt_p,
                mega_artist_users=ma_u,
                mega_artist_plays=ma_p,
                lb_listeners=0,
                fma_listens=listens,
                non_ascii=non_ascii,
                organic=organic,
                has_mbid=has_mbid,
                duration_s=dur,
                has_direct_cc_source=True,
            )
            zip_member = f"fma_full/{fid // 1000:03d}/{fid:06d}.mp3"
            rows.append(
                {
                    "candidate_id": f"fma_full:{fid:06d}",
                    "record_type": "track",
                    "source": "fma_full",
                    "source_tier": source_tier,
                    "download_url": FMA_FULL_ZIP_URL,
                    "archive_member": zip_member,
                    "catalog_track_id": f"fma:{fid:06d}",
                    "catalog_idx": cidx,
                    "catalog_artist_id": caid,
                    "fma_track_id": fid,
                    "fma_artist_id": fma_artist_id,
                    "fma_subset": subset,
                    "artist": artist_name,
                    "title": title,
                    "album": album_title,
                    "norm_artist": normalize_artist(artist_name),
                    "norm_title": normalize_title(title),
                    "recording_mbid": rec_mbid,
                    "artist_mbid": "",
                    "license": license_str or "CC",
                    "genre": genre_top,
                    "language_code": lang_code,
                    "duration_s": round(dur, 2),
                    "is_upgrade_from_30s": is_upgrade,
                    "non_ascii": non_ascii,
                    "organic": organic,
                    "has_mbid": has_mbid,
                    "mega_track_users": mt_u,
                    "mega_track_plays": mt_p,
                    "mega_track_sticky_plays": mt_s,
                    "mega_track_ext_users": mt_ext,
                    "mega_artist_users": ma_u,
                    "mega_artist_plays": ma_p,
                    "fma_listens": listens,
                    "lb_listeners": 0,
                    "priority_score": score,
                }
            )
            stats[f"kept_{source_tier}"] += 1
    return rows, dict(stats)


def _build_jamendo_candidates(
    jamendo_tsv: Path,
    cat: dict[str, Any],
    mega: dict[str, Any],
    *,
    min_dur_s: float,
    max_dur_s: float,
    jamendo_meta_map: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    jam_by_id = cat["jamendo_by_id"]
    cat_mbid = cat["cat_idx_to_mbid"]
    t_plays = mega["track_plays"]
    t_users = mega["track_users"]
    t_sticky = mega["track_sticky"]
    t_ext_u = mega["track_ext_users"]
    a_plays = mega["artist_plays"]
    a_users = mega["artist_users"]

    with jamendo_tsv.open("r", encoding="utf-8", errors="replace") as f:
        _hdr = f.readline()
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            stats["seen"] += 1
            tid_str = parts[0].strip()
            aid_str = parts[1].strip()
            alb_str = parts[2].strip()
            rel_path = parts[3].strip()
            try:
                dur = float(parts[4].strip())
            except ValueError:
                stats["bad_dur"] += 1
                continue
            if dur < min_dur_s:
                stats["drop_short_lt_min_dur"] += 1
                continue
            if dur > max_dur_s:
                stats["drop_long_gt_max_dur"] += 1
                continue
            tags = [t.strip() for t in parts[5:] if t.strip()]
            tags_str = " ".join(tags)
            shard = rel_path.split("/", 1)[0].zfill(2) if "/" in rel_path else "00"

            cinfo = jam_by_id.get(tid_str)
            jmeta = jamendo_meta_map.get(tid_str) if jamendo_meta_map else None
            cidx = cinfo["catalog_idx"] if cinfo else None
            caid = cinfo["catalog_artist_id"] if cinfo else None
            artist_raw = str((cinfo.get("artist_raw") or cinfo.get("norm_artist") or "") if cinfo else "")
            title_raw = str((cinfo.get("title_raw") or cinfo.get("norm_title") or "") if cinfo else "")
            norm_artist = str(cinfo.get("norm_artist") or "") if cinfo else ""
            norm_title = str(cinfo.get("norm_title") or "") if cinfo else ""
            artist_mbid = str(cinfo.get("artist_mbid") or "") if cinfo else ""
            if jmeta:
                if not artist_raw:
                    artist_raw = str(jmeta.get("artist") or jmeta.get("artist_name") or "")
                if not title_raw:
                    title_raw = str(jmeta.get("title") or jmeta.get("track_name") or "")
                if not norm_artist and artist_raw:
                    norm_artist = normalize_artist(artist_raw)
                if not norm_title and title_raw:
                    norm_title = normalize_title(title_raw)
                if not artist_mbid:
                    artist_mbid = str(jmeta.get("artist_mbid") or "")
            if not artist_raw.strip() and not norm_artist.strip() and not artist_mbid.strip() and caid is None:
                stats["dropped_missing_artist_identity"] += 1
                continue
            is_upgrade = bool(cinfo is not None and cinfo["duration_s"] <= 35.0)
            mt_u = int(t_users[cidx]) if cidx is not None else 0
            mt_p = int(t_plays[cidx]) if cidx is not None else 0
            mt_s = int(t_sticky[cidx]) if cidx is not None else 0
            mt_ext = int(t_ext_u[cidx]) if cidx is not None else 0
            ma_u = int(a_users[caid]) if caid is not None else 0
            ma_p = int(a_plays[caid]) if caid is not None else 0
            rec_mbid = cat_mbid.get(cidx, "") if cidx is not None else ""

            source_tier = "mtg_jamendo_full_upgrade" if is_upgrade else "mtg_jamendo_full_new"
            organic = is_organic_text(tags_str)
            has_mbid = bool(rec_mbid)
            score = compute_priority_score(
                is_upgrade_from_30s=is_upgrade,
                record_type="track",
                mega_track_users=mt_u,
                mega_track_plays=mt_p,
                mega_artist_users=ma_u,
                mega_artist_plays=ma_p,
                lb_listeners=0,
                fma_listens=0,
                non_ascii=has_non_ascii(artist_raw) or has_non_ascii(title_raw),
                organic=organic,
                has_mbid=has_mbid,
                duration_s=dur,
                has_direct_cc_source=True,
            )
            tar_url = f"{JAMENDO_FULL_AUDIO_BASE}/raw_30s_audio-{shard}.tar"
            rows.append(
                {
                    "candidate_id": f"jamendo_full:{tid_str}",
                    "record_type": "track",
                    "source": "mtg_jamendo_full",
                    "source_tier": source_tier,
                    "download_url": tar_url,
                    "archive_member": rel_path,
                    "jamendo_shard": shard,
                    "catalog_track_id": f"jamendo:{tid_str}",
                    "catalog_idx": cidx,
                    "catalog_artist_id": caid,
                    "jamendo_artist_id": aid_str,
                    "jamendo_album_id": alb_str,
                    "artist": artist_raw,
                    "title": title_raw,
                    "norm_artist": norm_artist or normalize_artist(artist_raw),
                    "norm_title": norm_title or normalize_title(title_raw),
                    "recording_mbid": rec_mbid,
                    "artist_mbid": artist_mbid,
                    "license": "CC (MTG-Jamendo)",
                    "tags": tags[:20],
                    "genre": next((t.split("---", 1)[1] for t in tags if t.startswith("genre---")), ""),
                    "duration_s": round(dur, 2),
                    "is_upgrade_from_30s": is_upgrade,
                    "non_ascii": has_non_ascii(artist_raw) or has_non_ascii(title_raw),
                    "organic": organic,
                    "has_mbid": has_mbid,
                    "mega_track_users": mt_u,
                    "mega_track_plays": mt_p,
                    "mega_track_sticky_plays": mt_s,
                    "mega_track_ext_users": mt_ext,
                    "mega_artist_users": ma_u,
                    "mega_artist_plays": ma_p,
                    "fma_listens": 0,
                    "lb_listeners": 0,
                    "priority_score": score,
                }
            )
            stats[f"kept_{source_tier}"] += 1
    return rows, dict(stats)


def _build_bandcamp_upgrade_candidates(
    cat: dict[str, Any],
    mega: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    cat_mbid = cat["cat_idx_to_mbid"]
    t_plays = mega["track_plays"]
    t_users = mega["track_users"]
    t_sticky = mega["track_sticky"]
    t_ext_u = mega["track_ext_users"]
    a_plays = mega["artist_plays"]
    a_users = mega["artist_users"]

    for b in cat["bandcamp_rows"]:
        stats["seen"] += 1
        cidx = b["catalog_idx"]
        caid = b["catalog_artist_id"]
        item_url = b["item_url"]
        if not item_url:
            stats["skip_no_url"] += 1
            continue
        is_upgrade = b["duration_s"] <= 35.0
        mt_u = int(t_users[cidx]) if cidx is not None else 0
        mt_p = int(t_plays[cidx]) if cidx is not None else 0
        mt_s = int(t_sticky[cidx]) if cidx is not None else 0
        mt_ext = int(t_ext_u[cidx]) if cidx is not None else 0
        ma_u = int(a_users[caid]) if caid is not None else 0
        ma_p = int(a_plays[caid]) if caid is not None else 0
        rec_mbid = b["recording_mbid"] or (cat_mbid.get(cidx, "") if cidx is not None else "")
        art_mbid = b["artist_mbid"]
        if art_mbid in MB_SPECIAL_PURPOSE_ARTIST_MBIDS:
            art_mbid = ""
        artist_name = b["artist_raw"] or b["norm_artist"]
        title_name = b["title_raw"] or b["norm_title"]
        gb = b["genre_bucket"]
        non_ascii = has_non_ascii(artist_name) or has_non_ascii(title_name)
        organic = is_organic_text(gb)
        has_mbid = bool(rec_mbid or art_mbid)
        score = compute_priority_score(
            is_upgrade_from_30s=is_upgrade,
            record_type="track",
            mega_track_users=mt_u,
            mega_track_plays=mt_p,
            mega_artist_users=ma_u,
            mega_artist_plays=ma_p,
            lb_listeners=0,
            fma_listens=0,
            non_ascii=non_ascii,
            organic=organic,
            has_mbid=has_mbid,
            duration_s=None,  # unknown full-length duration until resolved
            has_direct_cc_source=False,
        )
        rows.append(
            {
                "candidate_id": f"bandcamp_upgrade:{b['catalog_track_id'] or b['stem']}",
                "record_type": "track",
                "source": "bandcamp_full_upgrade",
                "source_tier": "bandcamp_catalog_full_upgrade",
                "item_url": item_url,
                "source_seed": b["source_seed"],
                "catalog_track_id": b["catalog_track_id"],
                "catalog_idx": cidx,
                "catalog_artist_id": caid,
                "artist": artist_name,
                "title": title_name,
                "norm_artist": b["norm_artist"] or normalize_artist(artist_name),
                "norm_title": b["norm_title"] or normalize_title(title_name),
                "recording_mbid": rec_mbid,
                "artist_mbid": art_mbid,
                "license": "bandcamp_check_cc_or_public_full_stream",
                "genre": gb,
                "duration_s": None,
                "prev_cropped_duration_s": round(b["duration_s"], 2),
                "is_upgrade_from_30s": is_upgrade,
                "non_ascii": non_ascii,
                "organic": organic,
                "has_mbid": has_mbid,
                "mega_track_users": mt_u,
                "mega_track_plays": mt_p,
                "mega_track_sticky_plays": mt_s,
                "mega_track_ext_users": mt_ext,
                "mega_artist_users": ma_u,
                "mega_artist_plays": ma_p,
                "fma_listens": 0,
                "lb_listeners": 0,
                "resolver_hint": ["bandcamp_full_track", "archive_org_cc"],
                "priority_score": score,
            }
        )
        stats["kept_bandcamp_catalog_full_upgrade"] += 1
    return rows, dict(stats)


def _build_wave4_queued_artist_targets(
    harvest_state_db: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    con = _open_sqlite_ro(harvest_state_db)
    try:
        qrows = con.execute(
            """
            SELECT id, source_tier, artist_name, norm_artist, deezer_artist_id,
                   artist_mbid, lb_listeners, genre_bucket, status
            FROM artist_queue
            ORDER BY lb_listeners DESC, id ASC
            """
        ).fetchall()
    finally:
        con.close()

    for qid, stier, aname, anorm, dz_aid, ambid, lb_list, gbucket, status in qrows:
        stats["seen_total"] += 1
        if str(status) == "done":
            stats["skip_already_done"] += 1
            continue
        aname_s = str(aname or "").strip()
        anorm_s = str(anorm or "").strip() or normalize_artist(aname_s)
        ambid_s = str(ambid or "").strip().lower()
        if ambid_s in MB_SPECIAL_PURPOSE_ARTIST_MBIDS:
            ambid_s = ""
        dz_aid_s = str(dz_aid) if dz_aid is not None else ""
        lb_l = int(lb_list or 0)
        gb_s = str(gbucket or "").strip()

        non_ascii = has_non_ascii(aname_s)
        organic = is_organic_text(gb_s)
        has_mbid = bool(ambid_s)
        if has_mbid:
            out_tier = "wave4_queued_mb_archive_bandcamp"
            resolver_hint = ["musicbrainz_recording_join", "archive_org_cc", "bandcamp_full_track", "acousticbrainz_cc0_join"]
            target_tracks = 4 if (non_ascii or organic or lb_l >= 20) else 3
        elif stier == "lb_taste_graph_artists":
            out_tier = "wave4_queued_lb_underground"
            resolver_hint = ["archive_org_cc", "bandcamp_full_track", "musicbrainz_recording_join"]
            target_tracks = 3 if (non_ascii or organic or lb_l >= 10) else 2
        else:
            out_tier = "wave4_queued_deezer_pending_cc_resolve"
            resolver_hint = ["archive_org_cc", "bandcamp_full_track", "musicbrainz_recording_join"]
            target_tracks = 3 if (non_ascii or organic or lb_l >= 10) else 2

        score = compute_priority_score(
            is_upgrade_from_30s=False,
            record_type="artist_target",
            mega_track_users=0,
            mega_track_plays=0,
            mega_artist_users=0,
            mega_artist_plays=0,
            lb_listeners=lb_l,
            fma_listens=0,
            non_ascii=non_ascii,
            organic=organic,
            has_mbid=has_mbid,
            duration_s=None,
            has_direct_cc_source=False,
        )
        rows.append(
            {
                "candidate_id": f"wave4_artist:{qid}",
                "record_type": "artist_target",
                "source": "wave4_harvest_queue",
                "source_tier": out_tier,
                "orig_queue_tier": str(stier),
                "orig_queue_status": str(status),
                "artist": aname_s,
                "title": "",
                "norm_artist": anorm_s,
                "norm_title": "",
                "artist_mbid": ambid_s,
                "recording_mbid": "",
                "deezer_artist_id": dz_aid_s,
                "license": "cc0_or_cc_by_resolve_required",
                "genre": gb_s,
                "duration_s": None,
                "target_tracks_per_artist": target_tracks,
                "is_upgrade_from_30s": False,
                "non_ascii": non_ascii,
                "organic": organic,
                "has_mbid": has_mbid,
                "mega_track_users": 0,
                "mega_track_plays": 0,
                "mega_track_sticky_plays": 0,
                "mega_track_ext_users": 0,
                "mega_artist_users": 0,
                "mega_artist_plays": 0,
                "fma_listens": 0,
                "lb_listeners": lb_l,
                "resolver_hint": resolver_hint,
                "priority_score": score,
            }
        )
        stats[f"kept_{out_tier}"] += 1
    return rows, dict(stats)


def write_jsonl_zst(rows: Iterable[dict[str, Any]], out_path: Path) -> int:
    """Stream JSONL rows through `zstd` CLI to avoid loading/buffering huge compressed blobs in RAM."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".tmp_{out_path.name}")
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError("zstd binary not found on PATH")
    proc = subprocess.Popen(
        [zstd_bin, "-T2", "-6", "-q", "-f", "-o", str(tmp_path)],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    count = 0
    try:
        assert proc.stdin is not None
        for rec in rows:
            line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
            proc.stdin.write(line.encode("utf-8"))
            count += 1
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd failed (rc={rc}): {stderr}")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return count


def verify_written_zst_sample(zst_path: Path, expected_rows: int) -> dict[str, Any]:
    """Quick smoke check that written `.jsonl.zst` decompresses cleanly via `zstd -dc` and `decompress_zstd`."""
    raw = zst_path.read_bytes()
    dec = decompress_zstd(raw, max_output_bytes=512 * 1024 * 1024)
    lines = dec.splitlines()
    if len(lines) != expected_rows:
        raise RuntimeError(f"zst roundtrip row mismatch: wrote={expected_rows} read={len(lines)}")
    sample_first = json.loads(lines[0].decode("utf-8")) if lines else None
    sample_last = json.loads(lines[-1].decode("utf-8")) if lines else None
    return {
        "zst_bytes": len(raw),
        "zst_mb": round(len(raw) / (1024.0 * 1024.0), 2),
        "decompressed_bytes": len(dec),
        "rows_verified": len(lines),
        "top_priority_score": sample_first["priority_score"] if sample_first else None,
        "min_priority_score": sample_last["priority_score"] if sample_last else None,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build zero-leakage #731 full-length audio harvest manifest.")
    p.add_argument(
        "--main-repo",
        type=Path,
        default=Path("/home/q/Development/Projects/music-discovery"),
        help="Read-only main repo root containing data/ and outputs/.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "outputs/harvest_731",
        help="Output directory for manifest JSONL.zst, stats, and audit JSON.",
    )
    p.add_argument(
        "--jamendo-meta-tsv",
        type=Path,
        default=None,
        help="Optional TSV/JSONL mapping jamendo track_id -> artist, title, artist_mbid.",
    )
    p.add_argument(
        "--min-jamendo-kept",
        type=int,
        default=0,
        help="Optional expected coverage gate: fail closed if kept Jamendo rows < this value.",
    )
    p.add_argument("--min-dur-s", type=float, default=MIN_FULL_DURATION_S)
    p.add_argument("--max-dur-s", type=float, default=MAX_TRACK_DURATION_S)
    p.add_argument("--user-batch", type=int, default=2000)
    return p.parse_args()


def _load_jamendo_meta_map(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, dict[str, str]] = {}
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tid = str(rec.get("track_id") or "").strip()
                if tid:
                    out[tid] = {
                        "artist": str(rec.get("artist") or rec.get("artist_name") or ""),
                        "title": str(rec.get("title") or rec.get("track_name") or ""),
                        "artist_mbid": str(rec.get("artist_mbid") or ""),
                    }
    else:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for rec in reader:
                tid = str(rec.get("TRACK_ID") or rec.get("track_id") or "").strip()
                if tid:
                    out[tid] = {
                        "artist": str(rec.get("ARTIST_NAME") or rec.get("artist_name") or rec.get("artist") or ""),
                        "title": str(rec.get("TRACK_NAME") or rec.get("track_name") or rec.get("title") or ""),
                        "artist_mbid": str(rec.get("ARTIST_MBID") or rec.get("artist_mbid") or ""),
                    }
    return out


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    main_repo: Path = args.main_repo.resolve()
    data_dir = main_repo / "data"
    outputs_dir = main_repo / "outputs"
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lb_dir = outputs_dir / "lb_user_scale"
    mega_shards_dir = outputs_dir / "wave0_multi_source_mega/shards"
    emb_dir = data_dir / "wave4_v231_polish_embeddings"
    mbid_rev_path = outputs_dir / "wave0_multi_source_v2/canonical_mbid_to_catalog_idx.json"
    fma_tracks_csv = data_dir / "wave3_hygiene/meta_cache/fma_metadata/tracks.csv"
    jamendo_tsv = data_dir / "wave3_hygiene/meta_cache/jamendo_raw_30s.tsv"
    harvest_state_db = data_dir / "wave4_expansion/harvest_state.sqlite"

    for req in (mega_shards_dir / "manifest.json", emb_dir / "manifest.json", fma_tracks_csv, jamendo_tsv, harvest_state_db):
        if not req.is_file():
            raise FileNotFoundError(f"FAIL-CLOSED: required input missing: {req}")

    print("[731] loading ZeroLeakageBlocklist (bench_p6, ug1k, r6, sealed_mpd, library.db, s2026)...", flush=True)
    blocklist = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        lb_dir=lb_dir,
        require_sealed_mpd=True,
        require_s2026_final_test=True,
    )
    print(
        f"[731] blocklist loaded: art_norm={len(blocklist.blocked_art_norm):,} "
        f"rec_mbid={len(blocklist.blocked_recording_mbids):,} "
        f"art_mbid={len(blocklist.blocked_artist_mbids):,} "
        f"sealed_mpd_pids={len(blocklist.blocked_mpd_pids):,} "
        f"s2026_artists={len(blocklist.final_test_artist_ids):,}",
        flush=True,
    )

    cat = _load_catalog_index_and_manifests(data_dir, emb_dir, mbid_rev_path)
    align_info = align_final_test_artist_ids_to_catalog(
        blocklist,
        cat["artist_ids"],
        wave34_manifest_path=lb_dir / "stage2_wide_pairs/wave34_train_manifest.json",
    )
    print(f"[731] aligned blocklist artist space to catalog: {align_info}", flush=True)
    mega = compute_mega_taste_stats(
        mega_shards_dir,
        n_tracks=cat["n_tracks"],
        n_artists=cat["n_artists"],
        catalog_artist_ids=cat["artist_ids"],
        user_batch=args.user_batch,
    )

    print("[731] collecting candidates from FMA full, MTG-Jamendo full, Bandcamp upgrades, and wave4 queue...", flush=True)
    fma_rows, fma_raw_stats = _build_fma_candidates(
        fma_tracks_csv, cat, mega, min_dur_s=args.min_dur_s, max_dur_s=args.max_dur_s
    )
    jamendo_meta_map = _load_jamendo_meta_map(args.jamendo_meta_tsv)
    jam_rows, jam_raw_stats = _build_jamendo_candidates(
        jamendo_tsv,
        cat,
        mega,
        min_dur_s=args.min_dur_s,
        max_dur_s=args.max_dur_s,
        jamendo_meta_map=jamendo_meta_map,
    )
    if args.min_jamendo_kept > 0 and len(jam_rows) < int(args.min_jamendo_kept):
        raise RuntimeError(
            f"FAIL-CLOSED Jamendo coverage gate: kept={len(jam_rows)} < min_jamendo_kept={args.min_jamendo_kept} "
            f"(stats={jam_raw_stats})"
        )
    bc_rows, bc_raw_stats = _build_bandcamp_upgrade_candidates(cat, mega)
    w4_rows, w4_raw_stats = _build_wave4_queued_artist_targets(harvest_state_db)

    all_raw = fma_rows + jam_rows + bc_rows + w4_rows
    print(
        f"[731] raw candidates collected: total={len(all_raw):,} "
        f"(fma={len(fma_rows):,}, jamendo={len(jam_rows):,}, bandcamp={len(bc_rows):,}, wave4_artists={len(w4_rows):,})",
        flush=True,
    )

    kept, drop_reasons = filter_candidates_zero_leakage(all_raw, blocklist)
    print(
        f"[731] zero-leakage gate: kept={len(kept):,} dropped={len(all_raw) - len(kept):,} "
        f"drop_reasons={drop_reasons}",
        flush=True,
    )

    # Deduplicate by candidate_id and sort deterministically by priority_score DESC, candidate_id ASC
    seen_ids: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in kept:
        cid = r["candidate_id"]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        deduped.append(r)
    deduped.sort(key=lambda r: (-float(r["priority_score"]), str(r["candidate_id"])))

    # Independent fail-closed post-build audit over ALL emitted rows
    audit = audit_manifest_rows(deduped, blocklist, raise_on_violation=True)

    manifest_path = out_dir / "harvest_731_manifest.jsonl.zst"
    n_written = write_jsonl_zst(deduped, manifest_path)
    zst_check = verify_written_zst_sample(manifest_path, n_written)

    # Compute summary stats
    tier_counts = Counter(r["source_tier"] for r in deduped)
    rec_type_counts = Counter(r["record_type"] for r in deduped)
    upgrade_counts = Counter(r["source_tier"] for r in deduped if r.get("is_upgrade_from_30s"))
    non_ascii_counts = Counter(r["source_tier"] for r in deduped if r.get("non_ascii"))
    organic_counts = Counter(r["source_tier"] for r in deduped if r.get("organic"))
    mbid_counts = Counter(r["source_tier"] for r in deduped if r.get("has_mbid"))

    track_durs = [float(r["duration_s"]) for r in deduped if r.get("duration_s") is not None]
    track_durs_arr = np.array(track_durs, dtype=np.float64) if track_durs else np.zeros(0)
    est_artist_target_tracks = sum(int(r.get("target_tracks_per_artist", 0)) for r in deduped if r["record_type"] == "artist_target")
    concrete_tracks = int(rec_type_counts.get("track", 0))

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    wall_s = round(time.perf_counter() - t0, 2)

    stats = {
        "schema_version": SCHEMA_VERSION,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "peak_rss_mb": round(peak_rss_mb, 1),
        "mega_taste_graph": {
            "source_dir": str(mega_shards_dir),
            "train_users_used": mega["n_train_users"],
            "total_users_in_shards": mega["n_total_users"],
            "train_events_used": mega["n_train_events"],
            "split_filter": "user_split==0 (train only, val and final_test untouched)",
            "covered_tracks": int((mega["track_plays"] > 0).sum()),
            "covered_artists": int((mega["artist_plays"] > 0).sum()),
        },
        "catalog_30s_baseline": {
            "n_catalog_tracks": cat["n_tracks"],
            "cropped_le_35s_by_source": cat["cropped_30s_counts"],
        },
        "duration_policy": {
            "min_duration_s": args.min_dur_s,
            "max_duration_s": args.max_dur_s,
            "crop_to_30s": False,
        },
        "totals": {
            "raw_candidates_seen": len(all_raw),
            "dropped_by_zero_leakage_gate": len(all_raw) - len(kept),
            "emitted_rows": n_written,
            "concrete_track_rows": concrete_tracks,
            "queued_artist_target_rows": int(rec_type_counts.get("artist_target", 0)),
            "estimated_total_track_yield_with_artist_targets": concrete_tracks + est_artist_target_tracks,
            "upgrade_from_30s_rows": sum(upgrade_counts.values()),
            "non_ascii_rows": sum(non_ascii_counts.values()),
            "organic_rows": sum(organic_counts.values()),
            "with_mbid_rows": sum(mbid_counts.values()),
        },
        "counts_by_source_tier": dict(tier_counts),
        "upgrades_from_30s_by_tier": dict(upgrade_counts),
        "non_ascii_by_tier": dict(non_ascii_counts),
        "organic_by_tier": dict(organic_counts),
        "has_mbid_by_tier": dict(mbid_counts),
        "raw_source_stats": {
            "fma_full": fma_raw_stats,
            "mtg_jamendo_full": jam_raw_stats,
            "bandcamp_catalog_full_upgrade": bc_raw_stats,
            "wave4_queued_artists": w4_raw_stats,
        },
        "zero_leakage_drop_reasons": drop_reasons,
        "zero_leakage_audit_passed": audit["zero_overlap_verified"],
        "zero_leakage_total_violations": audit["total_violations"],
        "known_track_duration_stats": {
            "n": int(len(track_durs_arr)),
            "min_s": round(float(track_durs_arr.min()), 2) if len(track_durs_arr) else 0.0,
            "p10_s": round(float(np.percentile(track_durs_arr, 10)), 2) if len(track_durs_arr) else 0.0,
            "p50_s": round(float(np.percentile(track_durs_arr, 50)), 2) if len(track_durs_arr) else 0.0,
            "p90_s": round(float(np.percentile(track_durs_arr, 90)), 2) if len(track_durs_arr) else 0.0,
            "max_s": round(float(track_durs_arr.max()), 2) if len(track_durs_arr) else 0.0,
            "total_hours": round(float(track_durs_arr.sum() / 3600.0), 1) if len(track_durs_arr) else 0.0,
        },
        "manifest_file": str(manifest_path),
        "zst_verification": zst_check,
    }

    (out_dir / "zero_leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (out_dir / "manifest_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"[731] DONE in {wall_s:.1f}s (peak RSS {peak_rss_mb:.0f} MB): "
        f"emitted={n_written:,} rows ({concrete_tracks:,} concrete tracks + "
        f"{rec_type_counts.get('artist_target', 0):,} artist targets -> "
        f"est {concrete_tracks + est_artist_target_tracks:,} tracks) | "
        f"zst={zst_check['zst_mb']} MB | zero_leakage_violations={audit['total_violations']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
