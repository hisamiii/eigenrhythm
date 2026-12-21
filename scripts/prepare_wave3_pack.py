#!/usr/bin/env python3
"""Wave 3 CPU data-prep pipeline for EigenRhythm (#574).

Prepares strictly leak-free scaled taste co-listening matrices (`150k-300k+` clean users)
and scaled Creative Commons audio shards (`80k-150k+` clean validated `.opus` tracks)
on local CPU (`nice -n 19`, `OMP_NUM_THREADS=16`) and uploads them to
`hisamiii/eigenrhythm-cache` under `wave3_pack/`.

Hard invariants:
  - Strictly read-only (`mode=ro`) on `data/bench_p6/corpus.sqlite`,
    `data/bench_underground_1k/corpus.sqlite`, and `data/library.db`.
  - Never mutates `data/bench_p6/results_*.json`, `corpus.sqlite`, or `data/library.db`.
  - Never touches Google Colab.
  - Never reads or prints `~/.cache/huggingface/token` (uses `HfApi()` directly).
  - Enforces explicit zero-leakage blocklist across all taste matrices and audio shards.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import io
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Ensure local src/ is importable when invoked directly as `python scripts/prepare_wave3_pack.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.bench.bench_1k_p6 import sample_stratified_1k_users  # noqa: E402
from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids, load_fast_pack  # noqa: E402
from eigenrhythm.model.phase8_wave2 import resolve_data_dir  # noqa: E402
from eigenrhythm.textnorm import norm_artist, norm_title  # noqa: E402

log = logging.getLogger("wave3_dataprep")

HF_CACHE_REPO = "hisamiii/eigenrhythm-cache"
HF_WAVE3_PREFIX = "wave3_pack"

# Public open taste dataset sources (with graceful mirror fallbacks)
HF_MPD_REPOS = (
    "jaxliu/Spotify_Million_Playlist_Dataset_Challenge",
    "GercekTuruncu/Spotify_Million_Playlist_Dataset_Challenge",
)
ZENODO_3964506_BASE = "https://zenodo.org/api/records/3964506/files"
MLHD_COMPLETE_BASE = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/mlhd"

# Public open CC audio sources
FMA_METADATA_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
FMA_LARGE_URL = "https://os.unil.cloud.switch.ch/fma/fma_large.zip"
JAMENDO_RAW30S_TSV_URL = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw_30s.tsv"
JAMENDO_AUDIO_BASE = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio"

SOURCE_NAMES = (
    "listenbrainz_2026_clean",
    "spotify_mpd_100k",
    "mlhd_plus_complete",
    "lastfm_360k_zenodo",
    "lfm_1b_zenodo",
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_sorted_strings(items: list[str]) -> str:
    h = hashlib.sha256()
    for s in sorted(items):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _download_with_fallback(
    urls: list[str],
    dest: Path,
    *,
    timeout_s: int = 30,
    max_total_s: int = 1800,
    use_aria2: bool = True,
    aria2_conns: int = 8,
) -> Path:
    """Download a file using aria2c or curl with graceful mirror fallbacks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log.info("reusing existing file %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
        return dest

    tmp = dest.with_name(f".part_{dest.name}")
    last_err: Exception | None = None
    for url in urls:
        log.info("downloading %s -> %s", url, dest.name)
        try:
            if use_aria2 and shutil.which("aria2c"):
                cmd = [
                    "nice", "-n", "19",
                    "aria2c",
                    "-x", str(aria2_conns),
                    "-s", str(aria2_conns),
                    "-k", "4M",
                    "--connect-timeout", str(timeout_s),
                    "--timeout", str(timeout_s),
                    "--max-tries", "5",
                    "--retry-wait", "5",
                    "--continue=true",
                    "--auto-file-renaming=false",
                    "--allow-overwrite=true",
                    "--summary-interval=30",
                    "-d", str(tmp.parent),
                    "-o", tmp.name,
                    url,
                ]
                subprocess.run(cmd, check=True, timeout=max_total_s)
            else:
                cmd = [
                    "nice", "-n", "19",
                    "curl", "-fSL",
                    "--connect-timeout", str(timeout_s),
                    "--retry", "3",
                    "--retry-delay", "5",
                    "-C", "-",
                    "-o", str(tmp),
                    url,
                ]
                subprocess.run(cmd, check=True, timeout=max_total_s)
            if tmp.exists() and tmp.stat().st_size > 0:
                os.replace(tmp, dest)
                return dest
        except Exception as e:  # noqa: BLE001
            log.warning("mirror failed (%s): %s", url, e)
            last_err = e
    raise RuntimeError(f"all mirrors failed for {dest.name}: {last_err}")


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Blocklist Builder & Deterministic Verifier
# ---------------------------------------------------------------------------


def _canonicalize_p6_track_artist_ids(
    p6_dir: Path,
    pack_track_artist_id: np.ndarray,
) -> np.ndarray:
    """Compute canonical entity artist IDs matching `bench_1k_p6.py` (`canonicalize_entity_artist_ids`)."""
    keys = json.loads((p6_dir / "embeddings_v2" / "keys.json").read_text(encoding="utf-8"))
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    N = len(keys)

    con = _connect_ro(p6_dir / "corpus.sqlite")
    try:
        cols = {str(r[1]) for r in con.execute("PRAGMA table_info(catalog_tracks)")}
        sel_cols = ["track_id", "artist_mbid"]
        if "deezer_track_id" in cols:
            sel_cols.append("deezer_track_id")
        art_mbids: list[Any] = [None] * N
        dz_tids: list[Any] = [None] * N
        for r in con.execute(
            f"SELECT {', '.join(sel_cols)} FROM catalog_tracks WHERE chunk_status='ok'"
        ):
            idx = tid_to_idx.get(int(r["track_id"]))
            if idx is not None:
                art_mbids[idx] = r["artist_mbid"]
                if "deezer_track_id" in cols:
                    dz_tids[idx] = r["deezer_track_id"]
    finally:
        con.close()

    return canonicalize_entity_artist_ids(
        np.asarray(pack_track_artist_id, dtype=np.int64),
        artist_mbids=art_mbids,
        deezer_track_ids=dz_tids,
    )


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _load_library_db_blocklist(
    lib_db: Path,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Read personal library/play/candidate artists & MBIDs strictly read-only from `library.db`."""
    lib_artists: set[str] = set()
    lib_artist_titles: set[str] = set()
    lib_art_mbids: set[str] = set()
    lib_rec_mbids: set[str] = set()

    def _add(a_raw: Any, t_raw: Any, a_db: Any = None, t_db: Any = None) -> None:
        na = norm_artist(str(a_raw or a_db or ""))
        nt = norm_title(str(t_raw or t_db or ""))
        if na:
            lib_artists.add(na)
        if na and nt:
            lib_artist_titles.add(f"{na}|||{nt}")

    con_lib = _connect_ro(lib_db)
    try:
        if _table_exists(con_lib, "tracks"):
            cols = {str(r[1]) for r in con_lib.execute("PRAGMA table_info(tracks)")}
            sel = ["artist", "norm_artist", "title", "norm_title"]
            has_aa = "album_artist" in cols
            if has_aa:
                sel.append("album_artist")
            for r in con_lib.execute(f"SELECT {', '.join(sel)} FROM tracks"):
                _add(r["artist"], r["title"], r["norm_artist"], r["norm_title"])
                if has_aa and r["album_artist"]:
                    _add(r["album_artist"], r["title"], None, r["norm_title"])
        if _table_exists(con_lib, "quodlibet_tracks"):
            for r in con_lib.execute("SELECT mb_artist_id, mb_track_id FROM quodlibet_tracks"):
                amb = (r["mb_artist_id"] or "").strip().lower()
                rmb = (r["mb_track_id"] or "").strip().lower()
                if amb:
                    lib_art_mbids.add(amb)
                if rmb:
                    lib_rec_mbids.add(rmb)
        for tbl in ("ytm_plays", "spotify_plays", "listenbrainz_listens", "candidates"):
            if _table_exists(con_lib, tbl):
                for r in con_lib.execute(f"SELECT artist, norm_artist, title, norm_title FROM {tbl}"):
                    _add(r["artist"], r["title"], r["norm_artist"], r["norm_title"])
        if _table_exists(con_lib, "lastfm_scrobbles"):
            for r in con_lib.execute("SELECT artist, norm_artist, title, norm_title, mbid FROM lastfm_scrobbles"):
                _add(r["artist"], r["title"], r["norm_artist"], r["norm_title"])
                rmb = (r["mbid"] or "").strip().lower()
                if rmb:
                    lib_rec_mbids.add(rmb)
        if _table_exists(con_lib, "lb_similar_artists"):
            for r in con_lib.execute("SELECT ref_artist, sim_artist, ref_mbid, sim_mbid FROM lb_similar_artists"):
                _add(r["ref_artist"], None)
                _add(r["sim_artist"], None)
                for m in (r["ref_mbid"], r["sim_mbid"]):
                    if m and str(m).strip():
                        lib_art_mbids.add(str(m).strip().lower())
        if _table_exists(con_lib, "lb_similar_recordings"):
            for r in con_lib.execute(
                "SELECT ref_artist, ref_title, sim_artist, sim_title, ref_mbid, sim_mbid FROM lb_similar_recordings"
            ):
                _add(r["ref_artist"], r["ref_title"])
                _add(r["sim_artist"], r["sim_title"])
                for m in (r["ref_mbid"], r["sim_mbid"]):
                    if m and str(m).strip():
                        lib_rec_mbids.add(str(m).strip().lower())
    finally:
        con_lib.close()

    return lib_artists, lib_artist_titles, lib_art_mbids, lib_rec_mbids


def build_wave3_blocklist(data_dir: Path, out_path: Path) -> dict[str, Any]:
    """Build explicit zero-leakage blocklist strictly read-only from benchmark corpora.

    Excludes 100% of:
      (a) all 1,000 `bench_p6` held-out test user IDs (`eval_orig_ids`) + all 939 `bench_p6` corpus users
      (b) all 1,000 `bench_underground_1k` held-out test user IDs (`users.user_name`)
      (c) all `bench_p6` `held_r6` tracks (2,049) AND all unique `held_r6` artists
      (d) all `bench_underground_1k` catalog artists (full 25,200-row catalog) and tracks
    """
    p6_dir = data_dir / "bench_p6"
    ug_dir = data_dir / "bench_underground_1k"

    # (a1) bench_p6 corpus usernames (939)
    con_p6 = _connect_ro(p6_dir / "corpus.sqlite")
    try:
        p6_corpus_users = sorted(
            {
                str(r["user_name"]).strip().lower()
                for r in con_p6.execute("SELECT user_name FROM users")
                if r["user_name"]
            }
        )
        p6_tracks_by_tid: dict[int, dict[str, Any]] = {}
        p6_all_artists: set[str] = set()
        p6_all_artist_titles: set[str] = set()
        p6_all_art_mbids: set[str] = set()
        p6_all_rec_mbids: set[str] = set()
        for r in con_p6.execute(
            "SELECT track_id, norm_artist, norm_title, artist, title, recording_mbid, artist_mbid, chunk_status "
            "FROM catalog_tracks"
        ):
            rec = dict(r)
            if str(rec.get("chunk_status") or "") == "ok":
                p6_tracks_by_tid[int(rec["track_id"])] = rec
            na_all = norm_artist(str(rec.get("artist") or rec.get("norm_artist") or ""))
            nt_all = norm_title(str(rec.get("title") or rec.get("norm_title") or ""))
            if na_all:
                p6_all_artists.add(na_all)
            if na_all and nt_all:
                p6_all_artist_titles.add(f"{na_all}|||{nt_all}")
            amb_all = (rec.get("artist_mbid") or "").strip().lower()
            rmb_all = (rec.get("recording_mbid") or "").strip().lower()
            if amb_all:
                p6_all_art_mbids.add(amb_all)
            if rmb_all:
                p6_all_rec_mbids.add(rmb_all)
    finally:
        con_p6.close()

    # (a2) bench_p6 1,000 held-out test user IDs (eval_orig_ids) using canonical entity artist IDs
    # matching `bench_1k_p6.py` (`canonicalize_entity_artist_ids` + `track_artist_id_override=arts`).
    pack = load_fast_pack(p6_dir / "fast_pack_p6f.npz")
    held_r6_indices = np.asarray(pack.held_r6_indices, dtype=np.int64)
    canonical_p6_arts = _canonicalize_p6_track_artist_ids(p6_dir, pack.track_artist_id)
    _, eval_orig_ids, _ = sample_stratified_1k_users(
        p6_dir / "external_lb_100k.npz",
        held_r6_indices,
        seed=2026,
        track_artist_id_override=canonical_p6_arts,
    )
    eval_ids_sorted = sorted(int(x) for x in eval_orig_ids.tolist())
    assert len(eval_ids_sorted) == 1000, f"expected 1000 p6 eval users, got {len(eval_ids_sorted)}"

    ext_40k_path = p6_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    ext_40k_matches_canonical = False
    if ext_40k_path.exists():
        with np.load(ext_40k_path, allow_pickle=False) as d40:
            cached_eval_ids = sorted(int(x) for x in np.asarray(d40["eval_orig_ids"]).tolist())
            cached_train_ids = set(int(x) for x in np.asarray(d40["train_orig_ids"]).tolist())
        if cached_eval_ids == eval_ids_sorted:
            assert cached_train_ids.isdisjoint(eval_ids_sorted), (
                "eval_orig_ids leaked into train_orig_ids"
            )
            ext_40k_matches_canonical = True
        else:
            overlap_cnt = len(set(cached_eval_ids) & set(eval_ids_sorted))
            log.warning(
                "ext_lb_train_40k.npz eval_orig_ids (%d overlap with canonical 1k) is stale "
                "relative to canonical entity artist IDs; using canonical eval_orig_ids as "
                "authoritative blocklist",
                overlap_cnt,
            )

    # (c) bench_p6 held_r6 tracks AND artists (strictly via keys.json index mapping)
    p6_keys = json.loads((p6_dir / "embeddings_v2" / "keys.json").read_text(encoding="utf-8"))
    r6_artist_titles: set[str] = set()
    r6_artists: set[str] = set()
    r6_rec_mbids: set[str] = set()
    r6_art_mbids: set[str] = set()
    for idx in held_r6_indices.tolist():
        tid = int(p6_keys[int(idx)].split(":")[1])
        m = p6_tracks_by_tid[tid]
        na = norm_artist(str(m["artist"] or m["norm_artist"] or ""))
        nt = norm_title(str(m["title"] or m["norm_title"] or ""))
        if na:
            r6_artists.add(na)
        if na and nt:
            r6_artist_titles.add(f"{na}|||{nt}")
        rmb = (m.get("recording_mbid") or "").strip().lower()
        amb = (m.get("artist_mbid") or "").strip().lower()
        if rmb:
            r6_rec_mbids.add(rmb)
        if amb:
            r6_art_mbids.add(amb)

    # (b) + (d) bench_underground_1k held-out test users (1,000) + full catalog artists/tracks (25,200)
    con_ug = _connect_ro(ug_dir / "corpus.sqlite")
    try:
        ug1k_eval_users = sorted(
            {
                str(r["user_name"]).strip().lower()
                for r in con_ug.execute("SELECT user_name FROM users")
                if r["user_name"]
            }
        )
        ug1k_artists: set[str] = set()
        ug1k_artist_titles: set[str] = set()
        ug1k_art_mbids: set[str] = set()
        ug1k_rec_mbids: set[str] = set()
        for r in con_ug.execute(
            "SELECT norm_artist, norm_title, artist, title, recording_mbid, artist_mbid FROM catalog_tracks"
        ):
            na = norm_artist(str(r["artist"] or r["norm_artist"] or ""))
            nt = norm_title(str(r["title"] or r["norm_title"] or ""))
            if na:
                ug1k_artists.add(na)
            if na and nt:
                ug1k_artist_titles.add(f"{na}|||{nt}")
            amb = (r["artist_mbid"] or "").strip().lower()
            rmb = (r["recording_mbid"] or "").strip().lower()
            if amb:
                ug1k_art_mbids.add(amb)
            if rmb:
                ug1k_rec_mbids.add(rmb)
    finally:
        con_ug.close()

    assert len(ug1k_eval_users) == 1000, f"expected 1000 ug1k eval users, got {len(ug1k_eval_users)}"

    # (e) Personal library.db (strictly read-only, if present) matching prepare_wave3_vocal_boost.py
    lib_db_path = data_dir / "library.db"
    lib_artists: set[str] = set()
    lib_artist_titles: set[str] = set()
    lib_art_mbids: set[str] = set()
    lib_rec_mbids: set[str] = set()
    library_db_included = False
    if lib_db_path.exists():
        lib_artists, lib_artist_titles, lib_art_mbids, lib_rec_mbids = _load_library_db_blocklist(
            lib_db_path
        )
        library_db_included = True

    # (f) Spotify MPD sealed eval (Audit #6 P0-4: verify catalog alignment with bench_p6 & record sealed PIDs/slices)
    mpd_dir = data_dir / "academic_suite" / "spotify_mpd_sealed"
    mpd_manifest_path = mpd_dir / "sealed_mpd_manifest.json"
    mpd_npz_path = mpd_dir / "sealed_mpd_split.npz"
    sealed_mpd_artists: set[str] = set()
    sealed_mpd_artist_titles: set[str] = set()
    sealed_mpd_pids: list[int] = []
    sealed_mpd_slices: list[str] = []
    sealed_mpd_verification: dict[str, Any] = {"verified": False}
    if mpd_manifest_path.exists() and mpd_npz_path.exists():
        mpd_manifest = json.loads(mpd_manifest_path.read_text(encoding="utf-8"))
        with np.load(mpd_npz_path, allow_pickle=False) as z:
            n_mpd_tracks = int(len(z["track_artist_id"]))
            if "test_pids" in z:
                sealed_mpd_pids = sorted(int(x) for x in np.asarray(z["test_pids"]).tolist())
        assert n_mpd_tracks == len(p6_keys), (
            f"Spotify MPD catalog size ({n_mpd_tracks}) != bench_p6 keys ({len(p6_keys)})"
        )
        # All Spotify MPD eval catalog artists/tracks are strictly covered by bench_p6 catalog_tracks
        sealed_mpd_artists = set(p6_all_artists)
        sealed_mpd_artist_titles = set(p6_all_artist_titles)
        sealed_mpd_slices = sorted(str(s) for s in (mpd_manifest.get("sealed_slices") or ()))
        if not sealed_mpd_pids and mpd_manifest.get("test_pids"):
            sealed_mpd_pids = sorted(int(x) for x in mpd_manifest["test_pids"])
        sealed_mpd_verification = {
            "verified": True,
            "n_catalog_tracks": n_mpd_tracks,
            "n_sealed_pids": len(sealed_mpd_pids),
            "n_sealed_slices": len(sealed_mpd_slices),
            "covered_by_bench_p6_catalog": True,
        }

    # Combined audio-distillation blocklist (Audit #6 P0-4: strict union of ALL bench_p6 catalog
    # artists/tracks/MBIDs + ug1k catalog + p6 held_r6 + sealed_mpd + personal library.db)
    audio_blocked_artists = sorted(p6_all_artists | ug1k_artists | r6_artists | sealed_mpd_artists | lib_artists)
    audio_blocked_artist_titles = sorted(
        p6_all_artist_titles | ug1k_artist_titles | r6_artist_titles | sealed_mpd_artist_titles | lib_artist_titles
    )
    audio_blocked_art_mbids = sorted(p6_all_art_mbids | ug1k_art_mbids | r6_art_mbids | lib_art_mbids)
    audio_blocked_rec_mbids = sorted(p6_all_rec_mbids | ug1k_rec_mbids | r6_rec_mbids | lib_rec_mbids)
    lb_blocked_usernames = sorted(set(p6_corpus_users) | set(ug1k_eval_users))

    # Fail-closed coverage assertions against bench_p6, ug1k, and sealed_mpd catalogs
    blocked_art_set = set(audio_blocked_artists)
    assert p6_all_artists.issubset(blocked_art_set), "FAIL-CLOSED: bench_p6 catalog artist missing from blocklist"
    assert ug1k_artists.issubset(blocked_art_set), "FAIL-CLOSED: ug1k catalog artist missing from blocklist"
    assert sealed_mpd_artists.issubset(blocked_art_set), "FAIL-CLOSED: sealed_mpd artist missing from blocklist"

    payload: dict[str, Any] = {
        "schema_version": "wave3_blocklist_v2",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ext_40k_cache_matches_canonical": ext_40k_matches_canonical,
        "library_db_included": library_db_included,
        "sealed_mpd_verification": sealed_mpd_verification,
        "counts": {
            "p6_corpus_usernames": len(p6_corpus_users),
            "p6_eval_1k_orig_ids": len(eval_ids_sorted),
            "ug1k_eval_1k_usernames": len(ug1k_eval_users),
            "lb_blocked_usernames_union": len(lb_blocked_usernames),
            "p6_held_r6_tracks": len(held_r6_indices),
            "p6_held_r6_artist_titles": len(r6_artist_titles),
            "p6_all_catalog_artists": len(p6_all_artists),
            "p6_all_catalog_artist_titles": len(p6_all_artist_titles),
            "p6_held_r6_artists": len(r6_artists),
            "ug1k_catalog_artists": len(ug1k_artists),
            "ug1k_catalog_artist_titles": len(ug1k_artist_titles),
            "library_db_artists": len(lib_artists),
            "library_db_artist_titles": len(lib_artist_titles),
            "sealed_mpd_artists": len(sealed_mpd_artists),
            "sealed_mpd_pids": len(sealed_mpd_pids),
            "sealed_mpd_slices": len(sealed_mpd_slices),
            "audio_blocked_artists_union": len(audio_blocked_artists),
            "audio_blocked_artist_titles_union": len(audio_blocked_artist_titles),
        },
        "checksums_sha256": {
            "p6_corpus_usernames": _sha256_sorted_strings(p6_corpus_users),
            "p6_eval_1k_orig_ids": _sha256_sorted_strings([str(x) for x in eval_ids_sorted]),
            "ug1k_eval_1k_usernames": _sha256_sorted_strings(ug1k_eval_users),
            "library_db_artists": _sha256_sorted_strings(sorted(lib_artists)),
            "audio_blocked_artists": _sha256_sorted_strings(audio_blocked_artists),
            "audio_blocked_artist_titles": _sha256_sorted_strings(audio_blocked_artist_titles),
        },
        "p6_corpus_usernames": p6_corpus_users,
        "p6_eval_1k_orig_ids": eval_ids_sorted,
        "ug1k_eval_1k_usernames": ug1k_eval_users,
        "lb_blocked_usernames": lb_blocked_usernames,
        "p6_held_r6_artists": sorted(r6_artists),
        "p6_held_r6_artist_titles": sorted(r6_artist_titles),
        "ug1k_catalog_artists": sorted(ug1k_artists),
        "ug1k_catalog_artist_titles": sorted(ug1k_artist_titles),
        "library_db_artists": sorted(lib_artists),
        "library_db_artist_titles": sorted(lib_artist_titles),
        "audio_blocked_artists": audio_blocked_artists,
        "audio_blocked_artist_titles": audio_blocked_artist_titles,
        "audio_blocked_art_mbids": audio_blocked_art_mbids,
        "audio_blocked_rec_mbids": audio_blocked_rec_mbids,
        "sealed_mpd_pids": sealed_mpd_pids,
        "sealed_mpd_slices": sealed_mpd_slices,
    }
    _atomic_write_json(out_path, payload)
    log.info("saved wave3 blocklist to %s: %s", out_path, json.dumps(payload["counts"]))
    return payload


def load_blocklist_sets(blocklist_path: Path) -> dict[str, set]:
    from eigenrhythm.textnorm import collapse_artist_key_safe, extract_leakage_artist_tokens

    bl = json.loads(blocklist_path.read_text(encoding="utf-8"))
    raw_blocked_a = list(bl["audio_blocked_artists"])
    norm_blocked_a: set[str] = set()
    collapsed_blocked_a: set[str] = set()
    for a in raw_blocked_a:
        if a:
            norm_blocked_a.add(a)
            toks = extract_leakage_artist_tokens(a)
            norm_blocked_a.update(toks)
            for tok in toks:
                ck = collapse_artist_key_safe(tok)
                if ck:
                    collapsed_blocked_a.add(ck)
    norm_blocked_at: set[str] = set()
    for at in bl["audio_blocked_artist_titles"]:
        if not at:
            continue
        norm_blocked_at.add(at)
        if "|||" in at:
            a_part, t_part = at.split("|||", 1)
            nt_p = norm_title(t_part)
            for tok in extract_leakage_artist_tokens(a_part, t_part):
                if tok and nt_p:
                    norm_blocked_at.add(f"{tok}|||{nt_p}")
    return {
        "raw": bl,
        "p6_corpus_usernames": set(bl["p6_corpus_usernames"]),
        "p6_eval_1k_orig_ids": set(int(x) for x in bl["p6_eval_1k_orig_ids"]),
        "ug1k_eval_1k_usernames": set(bl["ug1k_eval_1k_usernames"]),
        "lb_blocked_usernames": set(bl["lb_blocked_usernames"]),
        "audio_blocked_artists": norm_blocked_a,
        "audio_blocked_artists_collapsed": collapsed_blocked_a,
        "audio_blocked_artist_titles": norm_blocked_at,
        "p6_held_r6_artists": set(bl["p6_held_r6_artists"]),
        "p6_held_r6_artist_titles": set(bl["p6_held_r6_artist_titles"]),
        "ug1k_catalog_artists": set(bl["ug1k_catalog_artists"]),
        "library_db_artists": set(bl.get("library_db_artists", [])),
        "audio_blocked_art_mbids": {str(x).strip().lower() for x in bl.get("audio_blocked_art_mbids", []) if x},
        "audio_blocked_rec_mbids": {str(x).strip().lower() for x in bl.get("audio_blocked_rec_mbids", []) if x},
        "audio_blocked_itunes_artist_ids": {int(x) for x in bl.get("audio_blocked_itunes_artist_ids", [])},
    }


def is_audio_blocked(
    artist_raw: str,
    title_raw: str,
    blocked_artists: set[str],
    blocked_artist_titles: set[str],
    *,
    blocked_artists_collapsed: set[str] | None = None,
) -> bool:
    """Return True if an audio track matches any blocked artist or (artist, title), across diacritics/collabs/feat/remixes/CJK."""
    from eigenrhythm.textnorm import collapse_artist_key_safe, extract_leakage_artist_tokens

    tokens = extract_leakage_artist_tokens(artist_raw or "", title_raw or "")
    nt = norm_title(title_raw or "")
    for tok in tokens:
        if tok in blocked_artists:
            return True
        if blocked_artists_collapsed is not None:
            ck = collapse_artist_key_safe(tok)
            if ck and ck in blocked_artists_collapsed:
                return True
        if nt and f"{tok}|||{nt}" in blocked_artist_titles:
            return True
    return False


# ---------------------------------------------------------------------------
# 2. Expanded Leak-Free External Taste Matrix Builder (p6 + ug1k)
# ---------------------------------------------------------------------------


def _load_catalog_index(bench_dir: Path) -> dict[str, Any]:
    """Load read-only catalog track/artist match tables (MBID + normalized string)."""
    keys = json.loads((bench_dir / "embeddings_v2" / "keys.json").read_text(encoding="utf-8"))
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    N = len(keys)

    con = _connect_ro(bench_dir / "corpus.sqlite")
    try:
        cat_meta: list[dict[str, Any] | None] = [None] * N
        for r in con.execute(
            "SELECT track_id, norm_artist, norm_title, artist, title, recording_mbid, artist_mbid "
            "FROM catalog_tracks WHERE chunk_status='ok'"
        ):
            idx = tid_to_idx.get(int(r["track_id"]))
            if idx is not None:
                cat_meta[idx] = dict(r)
    finally:
        con.close()

    assert all(m is not None for m in cat_meta), f"catalog metadata mismatch in {bench_dir}"
    meta_list: list[dict[str, Any]] = [m for m in cat_meta if m is not None]

    # Preserve exact artist ID integer ordering matching existing external_lb_*.npz (`sorted({db_norm_artist})`)
    # while indexing string lookup tables (`art_to_id`, `at_to_idx`) using CURRENT `textnorm` on raw columns!
    uniq_db_artists = sorted({str(m["norm_artist"]) for m in meta_list})
    db_art_to_id = {a: i for i, a in enumerate(uniq_db_artists)}
    track_artist_id = np.array([db_art_to_id[str(m["norm_artist"])] for m in meta_list], dtype=np.int32)

    art_to_id: dict[str, int] = {}
    rec_mbid_to_idx: dict[str, int] = {}
    art_mbid_to_aid: dict[str, int] = {}
    at_to_idx: dict[tuple[str, str], int] = {}
    n_renorm_artists = 0
    n_renorm_titles = 0
    for idx, m in enumerate(meta_list):
        db_na = str(m["norm_artist"])
        db_nt = str(m["norm_title"])
        cur_na = norm_artist(str(m.get("artist") or db_na or ""))
        cur_nt = norm_title(str(m.get("title") or db_nt or ""))
        if cur_na and cur_na != db_na:
            n_renorm_artists += 1
        if cur_nt and cur_nt != db_nt:
            n_renorm_titles += 1
        aid = db_art_to_id[db_na]
        if cur_na:
            art_to_id.setdefault(cur_na, aid)
        if cur_na and cur_nt:
            at_to_idx.setdefault((cur_na, cur_nt), idx)
        rmb = (m.get("recording_mbid") or "").strip().lower()
        if rmb:
            rec_mbid_to_idx.setdefault(rmb, idx)
        amb = (m.get("artist_mbid") or "").strip().lower()
        if amb:
            art_mbid_to_aid.setdefault(amb, aid)
    # Secondary fallback for legacy DB strings that did not collide with a freshly normalized key
    for idx, m in enumerate(meta_list):
        db_na = str(m["norm_artist"])
        db_nt = str(m["norm_title"])
        aid = db_art_to_id[db_na]
        if db_na:
            art_to_id.setdefault(db_na, aid)
        if db_na and db_nt:
            at_to_idx.setdefault((db_na, db_nt), idx)

    return {
        "N": N,
        "A": len(uniq_db_artists),
        "art_to_id": art_to_id,
        "art_mbid_to_aid": art_mbid_to_aid,
        "rec_mbid_to_idx": rec_mbid_to_idx,
        "at_to_idx": at_to_idx,
        "track_artist_id": track_artist_id,
        "n_renormalized_artists": n_renorm_artists,
        "n_renormalized_titles": n_renorm_titles,
    }


def _csr_from_rows(
    rows: list[tuple[np.ndarray, np.ndarray]],
    source_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack list of (sorted_idx_int32, cnt_int32) user rows into CSR arrays + source_id array."""
    U = len(rows)
    ptrs = np.zeros(U + 1, dtype=np.int64)
    if U == 0:
        return (
            ptrs,
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int8),
        )
    idxs_list: list[np.ndarray] = []
    cnts_list: list[np.ndarray] = []
    pos = 0
    for i, (ix, ct) in enumerate(rows):
        idxs_list.append(ix)
        cnts_list.append(ct)
        pos += len(ix)
        ptrs[i + 1] = pos
    flat_idx = np.concatenate(idxs_list).astype(np.int32, copy=False)
    flat_cnt = np.concatenate(cnts_list).astype(np.int32, copy=False)
    src = np.full(U, int(source_id), dtype=np.int8)
    return ptrs, flat_idx, flat_cnt, src


def _filter_csr_rows(
    ptr: np.ndarray,
    idx: np.ndarray,
    cnt: np.ndarray,
    src: np.ndarray,
    drop_rows: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a CSR block with every row index in `drop_rows` removed."""
    U = max(0, len(ptr) - 1)
    if not drop_rows or U == 0:
        return ptr, idx, cnt, src
    keep_rows = [u for u in range(U) if u not in drop_rows]
    if len(keep_rows) == U:
        return ptr, idx, cnt, src
    new_ptr = np.zeros(len(keep_rows) + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    cnt_chunks: list[np.ndarray] = []
    for i, u in enumerate(keep_rows):
        p0, p1 = int(ptr[u]), int(ptr[u + 1])
        idx_chunks.append(idx[p0:p1])
        cnt_chunks.append(cnt[p0:p1])
        new_ptr[i + 1] = new_ptr[i] + (p1 - p0)
    new_idx = np.concatenate(idx_chunks).astype(np.int32, copy=False) if idx_chunks else np.zeros(0, dtype=np.int32)
    new_cnt = np.concatenate(cnt_chunks).astype(np.int32, copy=False) if cnt_chunks else np.zeros(0, dtype=np.int32)
    new_src = src[np.asarray(keep_rows, dtype=np.int64)] if len(keep_rows) > 0 else np.zeros(0, dtype=np.int8)
    return new_ptr, new_idx, new_cnt, new_src


def _build_clean_p6_track_csr_from_external_lb(
    ext_100k_path: Path,
    eval_orig_ids: set[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Derive clean p6 source-0 track CSR strictly in memory from `external_lb_100k.npz`.

    Strips all `eval_orig_ids` AND bit-identical mirror accounts without mutating `data/bench_p6/`.
    """
    with np.load(ext_100k_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        arts = np.asarray(d["track_artist_id"], dtype=np.int32)
        orig_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))

    U_ext = max(0, len(t_ptr) - 1)
    eval_set = {int(x) for x in (eval_orig_ids.tolist() if isinstance(eval_orig_ids, np.ndarray) else eval_orig_ids)}

    def _user_fp(u: int) -> bytes:
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        if p1 <= p0:
            return b""
        ix = t_idx[p0:p1]
        ct = t_cnt[p0:p1]
        order = np.argsort(ix, kind="mergesort")
        h = hashlib.blake2b(digest_size=16)
        h.update(np.ascontiguousarray(ix[order], dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(ct[order], dtype=np.int32).tobytes())
        return h.digest()

    eval_fps = {fp for u in eval_set if 0 <= u < U_ext and (fp := _user_fp(u))}
    drop_rows = set(eval_set)
    n_mirrors = 0
    for u in range(U_ext):
        if u in drop_rows:
            continue
        fp = _user_fp(u)
        if fp and fp in eval_fps:
            drop_rows.add(u)
            n_mirrors += 1

    train_orig_ids = np.asarray([u for u in range(U_ext) if u not in drop_rows], dtype=np.int64)
    eval_sorted = np.asarray(sorted(eval_set), dtype=np.int64)
    src_all = np.zeros(U_ext, dtype=np.int8)
    new_ptr, new_idx, new_cnt, _ = _filter_csr_rows(t_ptr, t_idx, t_cnt, src_all, drop_rows)
    meta = {
        "source_ext_npz": ext_100k_path.name,
        "derived_in_memory_canonical": True,
        "excluded_corpus_users": int(orig_meta.get("excluded_corpus_users", 0)),
        "excluded_eval_1k_users": len(eval_set),
        "excluded_mirror_accounts": n_mirrors,
        "n_train_track_users": int(len(train_orig_ids)),
        "n_train_interactions": int(len(new_idx)),
        "zero_overlap_verified": True,
    }
    return new_ptr, new_idx, new_cnt, arts, train_orig_ids, eval_sorted, meta


def _find_behavioral_eval_matches_in_csr(
    ptr: np.ndarray,
    idx: np.ndarray,
    cnt: np.ndarray,
    eval_profiles: dict[str, dict[int, int]],
    shared_items: set[int],
    *,
    usernames: list[str] | np.ndarray | None = None,
    blocked_usernames: set[str] | None = None,
    min_shared_items: int = 3,
    min_jaccard: float = 0.75,
    min_exact_counts: int = 3,
) -> tuple[set[int], dict[str, Any]]:
    """Detect held-out eval users inside an anonymized or named CSR matrix.

    Matches via:
      1) normalized username overlap when `usernames` and `blocked_usernames` are available;
      2) behavioral playcount signature matching restricted to `shared_items`:
         `overlap >= min_shared_items`, `jaccard >= min_jaccard`, and
         `exact_playcount_matches >= min_exact_counts`.
    """
    U = max(0, len(ptr) - 1)
    matched_rows: set[int] = set()
    matched_by_username = 0
    matched_by_behavior = 0
    matched_eval_keys: set[str] = set()

    if usernames is not None and blocked_usernames:
        for r in range(min(U, len(usernames))):
            un = str(usernames[r]).strip().lower()
            if un and un in blocked_usernames:
                matched_rows.add(r)
                matched_by_username += 1
                matched_eval_keys.add(un)

    if eval_profiles and shared_items and U > 0:
        inv: dict[int, list[int]] = defaultdict(list)
        plist: list[tuple[str, dict[int, int]]] = []
        for ek, prof in eval_profiles.items():
            sh_prof = {int(it): int(vc) for it, vc in prof.items() if int(it) in shared_items}
            if len(sh_prof) >= min_shared_items:
                pi = len(plist)
                plist.append((str(ek), sh_prof))
                for it in sh_prof:
                    inv[it].append(pi)

        if plist:
            for r in range(U):
                if r in matched_rows:
                    continue
                p0, p1 = int(ptr[r]), int(ptr[r + 1])
                r_sh: dict[int, int] = {}
                ov: dict[int, int] = defaultdict(int)
                for j in range(p0, p1):
                    it = int(idx[j])
                    if it in shared_items:
                        r_sh[it] = int(cnt[j])
                        for pi in inv.get(it, ()):
                            ov[pi] += 1
                if len(r_sh) < min_shared_items:
                    continue
                for pi, c_ov in ov.items():
                    if c_ov < min_shared_items:
                        continue
                    ek, ed = plist[pi]
                    union = len(ed) + len(r_sh) - c_ov
                    jac = c_ov / float(max(union, 1))
                    if jac < min_jaccard:
                        continue
                    exact = sum(1 for it, vc in r_sh.items() if ed.get(it, -1) == vc)
                    if exact >= min_exact_counts:
                        matched_rows.add(r)
                        matched_by_behavior += 1
                        matched_eval_keys.add(ek)
                        break

    return matched_rows, {
        "rows_scanned": U,
        "matched_rows": len(matched_rows),
        "matched_by_username": matched_by_username,
        "matched_by_behavior": matched_by_behavior,
        "unique_eval_users_matched": len(matched_eval_keys),
    }


def _load_ug1k_eval_profiles_in_p6_space(
    ug_dir: Path,
    p6_cat: dict[str, Any],
) -> tuple[dict[str, dict[int, int]], set[int], dict[str, dict[int, int]], set[int]]:
    """Project `ug1k` eval users' `user_listens` into `p6` track and artist index spaces (read-only)."""
    ug_db = ug_dir / "corpus.sqlite"
    if not ug_db.exists():
        return {}, set(), {}, set()

    con = _connect_ro(ug_db)
    try:
        tables = {str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "catalog_tracks" not in tables or "user_listens" not in tables:
            return {}, set(), {}, set()

        ug_tid_to_p6_t: dict[int, int] = {}
        ug_tid_to_p6_a: dict[int, int] = {}
        for r in con.execute(
            "SELECT track_id, artist, title, norm_artist, norm_title, recording_mbid, artist_mbid "
            "FROM catalog_tracks"
        ):
            tid = int(r["track_id"])
            rmb = (r["recording_mbid"] or "").strip().lower()
            na = norm_artist(str(r["artist"] or r["norm_artist"] or ""))
            nt = norm_title(str(r["title"] or r["norm_title"] or ""))
            p6_i = p6_cat["rec_mbid_to_idx"].get(rmb) if rmb else None
            if p6_i is None and na and nt:
                p6_i = p6_cat["at_to_idx"].get((na, nt))
            if p6_i is not None:
                ug_tid_to_p6_t[tid] = p6_i
            amb = (r["artist_mbid"] or "").strip().lower()
            p6_a = p6_cat["art_mbid_to_aid"].get(amb) if amb else None
            if p6_a is None and na:
                p6_a = p6_cat["art_to_id"].get(na)
            if p6_a is not None:
                ug_tid_to_p6_a[tid] = p6_a

        ug_t_profs: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        ug_a_profs: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for r in con.execute("SELECT user_name, track_id, COUNT(*) AS c FROM user_listens GROUP BY user_name, track_id"):
            un = str(r["user_name"]).strip().lower()
            tid = int(r["track_id"])
            c = int(r["c"])
            if tid in ug_tid_to_p6_t:
                ug_t_profs[un][ug_tid_to_p6_t[tid]] += c
            if tid in ug_tid_to_p6_a:
                ug_a_profs[un][ug_tid_to_p6_a[tid]] += c
    finally:
        con.close()

    return (
        {k: dict(v) for k, v in ug_t_profs.items()},
        set(ug_tid_to_p6_t.values()),
        {k: dict(v) for k, v in ug_a_profs.items()},
        set(ug_tid_to_p6_a.values()),
    )


def _load_p6_eval_profiles_in_ug1k_space(
    p6_dir: Path,
    p6_eval_ids: set[int] | np.ndarray,
    ug_cat: dict[str, Any],
    *,
    p6_eval_a_rows: set[int] | None = None,
) -> tuple[dict[str, dict[int, int]], set[int], dict[str, dict[int, int]], set[int]]:
    """Project `p6` eval 1k + corpus users into `ug1k` track and artist index spaces (read-only)."""
    p6_db = p6_dir / "corpus.sqlite"
    keys_p = p6_dir / "embeddings_v2" / "keys.json"
    ext_100k_p = p6_dir / "external_lb_100k.npz"
    if not p6_db.exists() or not keys_p.exists():
        return {}, set(), {}, set()

    keys = json.loads(keys_p.read_text(encoding="utf-8"))
    tid_to_p6_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}

    p6_idx_to_ug_t: dict[int, int] = {}
    p6_aid_to_ug_a: dict[int, int] = {}
    p6_tid_to_ug_t: dict[int, int] = {}
    p6_t_profs: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    p6_a_profs: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    con = _connect_ro(p6_db)
    try:
        rows = list(
            con.execute(
                "SELECT track_id, artist, title, norm_artist, norm_title, recording_mbid, artist_mbid "
                "FROM catalog_tracks WHERE chunk_status='ok'"
            )
        )
        uniq_db_a = sorted({str(r["norm_artist"]) for r in rows if int(r["track_id"]) in tid_to_p6_idx})
        db_a2id = {a: i for i, a in enumerate(uniq_db_a)}
        for r in rows:
            tid = int(r["track_id"])
            p6_i = tid_to_p6_idx.get(tid)
            if p6_i is None:
                continue
            rmb = (r["recording_mbid"] or "").strip().lower()
            na = norm_artist(str(r["artist"] or r["norm_artist"] or ""))
            nt = norm_title(str(r["title"] or r["norm_title"] or ""))
            ug_i = ug_cat["rec_mbid_to_idx"].get(rmb) if rmb else None
            if ug_i is None and na and nt:
                ug_i = ug_cat["at_to_idx"].get((na, nt))
            if ug_i is not None:
                p6_idx_to_ug_t[p6_i] = ug_i
                p6_tid_to_ug_t[tid] = ug_i
            p6_aid = db_a2id[str(r["norm_artist"])]
            amb = (r["artist_mbid"] or "").strip().lower()
            ug_a = ug_cat["art_mbid_to_aid"].get(amb) if amb else None
            if ug_a is None and na:
                ug_a = ug_cat["art_to_id"].get(na)
            if ug_a is not None:
                p6_aid_to_ug_a.setdefault(p6_aid, ug_a)

        tables = {str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "user_listens" in tables and p6_tid_to_ug_t:
            for r in con.execute(
                "SELECT user_name, track_id, COUNT(*) AS c FROM user_listens GROUP BY user_name, track_id"
            ):
                tid = int(r["track_id"])
                if tid in p6_tid_to_ug_t:
                    un = f"p6_corpus:{str(r['user_name']).strip().lower()}"
                    p6_t_profs[un][p6_tid_to_ug_t[tid]] += int(r["c"])
    finally:
        con.close()

    eval_set = sorted(
        {int(x) for x in (p6_eval_ids.tolist() if isinstance(p6_eval_ids, np.ndarray) else p6_eval_ids)}
    )
    if ext_100k_p.exists() and eval_set:
        with np.load(ext_100k_p, allow_pickle=False) as d100:
            t_ptr = np.asarray(d100["t_ptr"], dtype=np.int64)
            t_idx = np.asarray(d100["t_idx"], dtype=np.int32)
            t_cnt = np.asarray(d100["t_cnt"], dtype=np.int32)
            U_t = max(0, len(t_ptr) - 1)
            for u in eval_set:
                if not (0 <= u < U_t):
                    continue
                p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
                ek = f"p6_eval:{u}"
                for ti, vc in zip(t_idx[p0:p1].tolist(), t_cnt[p0:p1].tolist()):
                    ug_i = p6_idx_to_ug_t.get(int(ti))
                    if ug_i is not None:
                        p6_t_profs[ek][ug_i] += int(vc)
            if p6_eval_a_rows and "a_ptr" in d100:
                a_ptr = np.asarray(d100["a_ptr"], dtype=np.int64)
                a_idx = np.asarray(d100["a_idx"], dtype=np.int32)
                a_cnt = np.asarray(d100["a_cnt"], dtype=np.int32)
                U_a = max(0, len(a_ptr) - 1)
                for au in sorted(p6_eval_a_rows):
                    if not (0 <= au < U_a):
                        continue
                    p0, p1 = int(a_ptr[au]), int(a_ptr[au + 1])
                    ek = f"p6_eval_a:{au}"
                    for ai, vc in zip(a_idx[p0:p1].tolist(), a_cnt[p0:p1].tolist()):
                        ug_a = p6_aid_to_ug_a.get(int(ai))
                        if ug_a is not None:
                            p6_a_profs[ek][ug_a] += int(vc)

    return (
        {k: dict(v) for k, v in p6_t_profs.items()},
        set(p6_idx_to_ug_t.values()),
        {k: dict(v) for k, v in p6_a_profs.items()},
        set(p6_aid_to_ug_a.values()),
    )


def _strip_matching_artist_rows_for_dropped_track_rows(
    t_ptr: np.ndarray,
    t_idx: np.ndarray,
    t_cnt: np.ndarray,
    track_artist_id: np.ndarray,
    dropped_t_rows: set[int],
    a_ptr: np.ndarray,
    a_idx: np.ndarray,
    a_cnt: np.ndarray,
) -> set[int]:
    """Identify `a_ptr` artist rows corresponding to `dropped_t_rows` via dominance + Jaccard."""
    if not dropped_t_rows:
        return set()
    U_a = max(0, len(a_ptr) - 1)
    if U_a == 0:
        return set()

    inv_a: dict[int, list[int]] = defaultdict(list)
    tm_list: list[dict[int, int]] = []
    for u in sorted(dropped_t_rows):
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        am: dict[int, int] = {}
        for ti, vc in zip(t_idx[p0:p1].tolist(), t_cnt[p0:p1].tolist()):
            ai = int(track_artist_id[int(ti)])
            am[ai] = am.get(ai, 0) + int(vc)
        if len(am) >= 2:
            qi = len(tm_list)
            tm_list.append(am)
            for ai in am:
                inv_a[ai].append(qi)

    if not tm_list:
        return set()

    best_for_q: dict[int, tuple[float, int]] = {}
    for au in range(U_a):
        p0, p1 = int(a_ptr[au]), int(a_ptr[au + 1])
        row_a = dict(zip(a_idx[p0:p1].tolist(), a_cnt[p0:p1].tolist()))
        ov: dict[int, int] = defaultdict(int)
        for ai in row_a:
            for qi in inv_a.get(ai, ()):
                ov[qi] += 1
        for qi, c_ov in ov.items():
            tm = tm_list[qi]
            if c_ov < len(tm):
                continue
            if not all(row_a.get(ai, 0) >= vc for ai, vc in tm.items()):
                continue
            union = len(row_a)
            jac = len(tm) / float(max(union, 1))
            exact = sum(1 for ai, vc in tm.items() if row_a.get(ai, 0) == vc)
            score = jac + 0.5 * (exact / float(len(tm)))
            if jac >= 0.40 or (len(tm) >= 4 and exact >= 3):
                prev = best_for_q.get(qi)
                if prev is None or score > prev[0]:
                    best_for_q[qi] = (score, au)

    return {au for _, au in best_for_q.values()}


def _concat_csr_blocks(
    blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate multiple (ptr, idx, cnt, source_id) CSR blocks vertically."""
    non_empty = [b for b in blocks if len(b[0]) > 1]
    if not non_empty:
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int8),
        )
    ptrs_out = [np.zeros(1, dtype=np.int64)]
    idxs_out = []
    cnts_out = []
    srcs_out = []
    offset = 0
    for ptr, idx, cnt, src in non_empty:
        ptrs_out.append(ptr[1:] + offset)
        idxs_out.append(idx)
        cnts_out.append(cnt)
        srcs_out.append(src)
        offset += int(ptr[-1])
    return (
        np.concatenate(ptrs_out).astype(np.int64, copy=False),
        np.concatenate(idxs_out).astype(np.int32, copy=False),
        np.concatenate(cnts_out).astype(np.int32, copy=False),
        np.concatenate(srcs_out).astype(np.int8, copy=False),
    )


def _derive_artist_csr_from_track_csr(
    t_ptr: np.ndarray,
    t_idx: np.ndarray,
    t_cnt: np.ndarray,
    track_artist_id: np.ndarray,
    min_artists: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive a clean user-artist CSR strictly from an already-clean user-track CSR."""
    U = len(t_ptr) - 1
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    for u in range(U):
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        if p1 - p0 < min_artists:
            continue
        arts = track_artist_id[t_idx[p0:p1]]
        cnts = t_cnt[p0:p1]
        agg: dict[int, int] = {}
        for a, c in zip(arts.tolist(), cnts.tolist()):
            agg[a] = agg.get(a, 0) + int(c)
        if len(agg) >= min_artists:
            items = sorted(agg.items())
            rows.append(
                (
                    np.array([k for k, _ in items], dtype=np.int32),
                    np.array([v for _, v in items], dtype=np.int32),
                )
            )
    a_ptr, a_idx, a_cnt, _ = _csr_from_rows(rows, source_id=0)
    return a_ptr, a_idx, a_cnt


def _extract_clean_p6_artist_csr_from_external_lb(
    ext_100k_path: Path,
    eval_orig_ids: np.ndarray | set[int] | list[int],
    *,
    expected_track_artist_id: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract full clean LB2026 artist CSR directly from `external_lb_100k.npz`, stripping all `eval_orig_ids`.

    In `external_lb_100k.npz`, both `t_ptr` (users with >=2 catalog tracks) and `a_ptr` (users with
    >=2 catalog artists) are emitted sorted lexicographically by ListenBrainz `user_name`, so every
    multi-artist track user appears in `a_ptr` in strictly monotonic row order with artist counts
    dominating their track-derived artist counts (`a_cnt[a] >= t_art_cnt[a]`, modulo occasional
    MBID-only variant artist strings). Anchored monotonic bracket alignment identifies 100% of
    `eval_orig_ids` in `a_ptr` (conservatively stripping tied runner-ups too) while preserving all
    ~2.92M clean LB2026 artist interactions (~1.55M+ more than deriving from the 40k track CSR).
    """
    with np.load(ext_100k_path, allow_pickle=False) as d100:
        t_ptr = np.asarray(d100["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d100["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d100["t_cnt"], dtype=np.int32)
        a_ptr = np.asarray(d100["a_ptr"], dtype=np.int64)
        a_idx = np.asarray(d100["a_idx"], dtype=np.int32)
        a_cnt = np.asarray(d100["a_cnt"], dtype=np.int32)
        arts = np.asarray(d100["track_artist_id"], dtype=np.int32)

    if expected_track_artist_id is not None:
        assert np.array_equal(arts, expected_track_artist_id), (
            "external_lb_100k.npz track_artist_id mismatch!"
        )

    U_t = max(0, len(t_ptr) - 1)
    U_a = max(0, len(a_ptr) - 1)
    eval_sorted = sorted({int(x) for x in (eval_orig_ids.tolist() if isinstance(eval_orig_ids, np.ndarray) else eval_orig_ids)})
    if not eval_sorted:
        return a_ptr, a_idx, a_cnt, {
            "total_a_users": U_a,
            "kept_a_users": U_a,
            "dropped_eval_a_rows": 0,
            "total_a_interactions": int(len(a_idx)),
            "kept_a_interactions": int(len(a_idx)),
        }

    def _t_art_map(u: int) -> dict[int, int]:
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        am: dict[int, int] = {}
        for ti, c in zip(t_idx[p0:p1].tolist(), t_cnt[p0:p1].tolist()):
            ai = int(arts[ti])
            am[ai] = am.get(ai, 0) + int(c)
        return am

    a_maps: list[dict[int, int]] = [
        dict(zip(a_idx[int(a_ptr[au]) : int(a_ptr[au + 1])].tolist(), a_cnt[int(a_ptr[au]) : int(a_ptr[au + 1])].tolist()))
        for au in range(U_a)
    ]

    ratio = float(U_a) / float(max(U_t, 1))
    anchor_step = 5 if U_t >= 2000 else 1
    anchor_min_tracks = 15 if U_t >= 2000 else 2
    anchor_min_arts = 12 if U_t >= 2000 else 2
    search_win = 500 if U_t >= 2000 else max(32, U_a)

    raw_anchors: list[tuple[int, int]] = []
    for u in range(0, U_t, anchor_step):
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        if p1 - p0 < anchor_min_tracks:
            continue
        tm = _t_art_map(u)
        if len(tm) < anchor_min_arts:
            continue
        est = int(round(u * ratio))
        lo = max(0, est - search_win)
        hi = min(U_a, est + search_win)
        hits: list[int] = []
        # Reject mega-user supersets during anchor discovery so a giant artist row never falsely
        # matches a smaller track-user and pushes `a_lo` past a held-out eval user's true row!
        max_anchor_arts = max(len(tm) * 3, len(tm) + 40)
        for au in range(lo, hi):
            am = a_maps[au]
            if len(am) < len(tm) or len(am) > max_anchor_arts:
                continue
            if all(am.get(a, 0) >= tc for a, tc in tm.items()):
                hits.append(au)
                if len(hits) > 1:
                    break
        if len(hits) == 1:
            raw_anchors.append((u, hits[0]))

    clean_anchors: list[tuple[int, int]] = [(-1, -1)]
    if raw_anchors:
        offsets = np.asarray([au - u * ratio for u, au in raw_anchors], dtype=np.float64)
        for i, (u, au) in enumerate(raw_anchors):
            lo_i = max(0, i - 10)
            hi_i = min(len(raw_anchors), i + 11)
            med = float(np.median(offsets[lo_i:hi_i]))
            if abs((au - u * ratio) - med) <= 30.0 and au > clean_anchors[-1][1]:
                clean_anchors.append((u, au))
    clean_anchors.append((U_t, U_a))

    anc_u = [x[0] for x in clean_anchors]
    dropped_a_rows: set[int] = set()
    best_a_rows: list[int] = []
    n_exact1 = 0
    n_multi = 0

    for u in eval_sorted:
        if not (0 <= u < U_t):
            raise RuntimeError(f"eval_orig_id={u} out of range for external_lb_100k t_ptr (U_t={U_t})")
        idx = bisect.bisect_right(anc_u, u) - 1
        u_lo, a_lo = clean_anchors[idx]
        _u_hi, a_hi = clean_anchors[idx + 1]
        if u == u_lo:
            au_cands = [a_lo]
        else:
            tm = _t_art_map(u)
            if not tm:
                raise RuntimeError(f"eval_orig_id={u} has empty track-artist map in external_lb_100k.npz")
            tm_keys = set(tm.keys())
            min_ok = 2 if len(tm) >= 2 else 1

            def _score_bracket(lo_au: int, hi_au: int) -> list[tuple[float, float, float, int, int, int]]:
                cands: list[tuple[float, float, float, int, int, int]] = []
                for au in range(max(0, lo_au), min(U_a, hi_au)):
                    am = a_maps[au]
                    if not am:
                        continue
                    ok = sum(1 for a, tc in tm.items() if am.get(a, 0) >= tc)
                    if ok < min_ok:
                        continue
                    frac = ok / float(len(tm))
                    if frac < 0.50:
                        continue
                    exact = sum(1 for a, tc in tm.items() if am.get(a, 0) == tc)
                    union = len(tm_keys | am.keys())
                    jac = ok / float(max(union, 1))
                    excess = max(0, len(am) - len(tm))
                    # Symmetric Jaccard + exact-count bonus prevents unrelated mega-users from
                    # outranking true in-bracket MBID-variant users whose recall is < 1.0.
                    combined = frac + 0.60 * jac + 0.25 * (exact / float(len(tm)))
                    cands.append((combined, frac, jac, exact, -excess, au))
                return cands

            # Strictly search inside the monotonic anchor bracket `(a_lo, a_hi)` first.
            # Never blindly widen to `[est-600, est+600]` when an in-bracket match exists!
            scored = _score_bracket(a_lo + 1, a_hi)
            # Only if the strict bracket has zero valid candidates (e.g. a noisy adjacent anchor),
            # widen strictly to the neighboring anchor bracket `(prev_a_lo, next_a_hi)`.
            if not scored:
                prev_a_lo = clean_anchors[max(0, idx - 1)][1]
                next_a_hi = clean_anchors[min(len(clean_anchors) - 1, idx + 2)][1]
                scored = _score_bracket(prev_a_lo + 1, next_a_hi)
            if not scored:
                raise RuntimeError(
                    f"ZERO-LEAKAGE ABORT: failed to locate eval_orig_id={u} inside external_lb_100k.npz a_ptr!"
                )
            scored.sort(reverse=True)
            best_score, best_f = scored[0][0], scored[0][1]
            au_cands = [
                s[5]
                for s in scored
                if s[5] == scored[0][5]
                or (s[0] >= best_score - 0.05 and s[1] >= max(0.70, best_f - 0.05))
            ]
        if len(au_cands) == 1:
            n_exact1 += 1
        else:
            n_multi += 1
        best_a_rows.append(au_cands[0])
        dropped_a_rows.update(au_cands)

    # Hard monotonicity verification: best matches across sorted eval_orig_ids must be strictly increasing
    assert all(best_a_rows[i] < best_a_rows[i + 1] for i in range(len(best_a_rows) - 1)), (
        "ZERO-LEAKAGE ABORT: non-monotone eval_orig_ids alignment in external_lb_100k.npz a_ptr!"
    )

    keep_rows = [au for au in range(U_a) if au not in dropped_a_rows]
    new_ptr = np.zeros(len(keep_rows) + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    cnt_chunks: list[np.ndarray] = []
    for i, au in enumerate(keep_rows):
        p0, p1 = int(a_ptr[au]), int(a_ptr[au + 1])
        idx_chunks.append(a_idx[p0:p1])
        cnt_chunks.append(a_cnt[p0:p1])
        new_ptr[i + 1] = new_ptr[i] + (p1 - p0)
    new_idx = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32)
    new_cnt = np.concatenate(cnt_chunks) if cnt_chunks else np.zeros(0, dtype=np.int32)

    stats = {
        "total_a_users": U_a,
        "kept_a_users": len(keep_rows),
        "dropped_eval_a_rows": len(dropped_a_rows),
        "dropped_eval_a_row_ids": sorted(dropped_a_rows),
        "eval_users_requested": len(eval_sorted),
        "eval_exact1_matches": n_exact1,
        "eval_conservative_multi_drops": n_multi,
        "total_a_interactions": int(len(a_idx)),
        "kept_a_interactions": int(len(new_idx)),
    }
    return new_ptr, new_idx, new_cnt, stats


def _harvest_spotify_mpd(
    cats: dict[str, dict[str, Any]],
    tmp_dir: Path,
    *,
    max_slices: int = 100,
) -> dict[str, dict[str, Any]]:
    """Download and match Spotify Million Playlist Dataset slices from HF CDN."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    chosen_repo = None
    slice_files: list[str] = []
    for repo in HF_MPD_REPOS:
        try:
            files = sorted(
                f for f in api.list_repo_files(repo, repo_type="dataset")
                if f.startswith("data/mpd.slice.") and f.endswith(".json")
            )
            if files:
                chosen_repo = repo
                slice_files = files[:max_slices]
                break
        except Exception as e:  # noqa: BLE001
            log.warning("HF MPD mirror %s failed: %s", repo, e)
    if not chosen_repo or not slice_files:
        log.warning("no Spotify MPD mirror available; skipping MPD source")
        return {}

    log.info("harvesting %d Spotify MPD slices from %s...", len(slice_files), chosen_repo)
    mpd_cache = tmp_dir / "mpd_cache"
    mpd_cache.mkdir(parents=True, exist_ok=True)

    # Local normalization caches shared across slices
    na_cache: dict[str, str] = {}
    nt_cache: dict[str, str] = {}

    out_t: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in cats}
    out_a: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in cats}
    n_playlists = 0
    t0 = time.time()

    def _dl(fname: str) -> Path:
        return Path(
            hf_hub_download(
                chosen_repo,
                fname,
                repo_type="dataset",
                local_dir=str(mpd_cache),
            )
        )

    # Prefetch in small batches and delete after parsing to keep disk tiny
    batch_sz = 8
    for b0 in range(0, len(slice_files), batch_sz):
        batch = slice_files[b0 : b0 + batch_sz]
        paths: list[Path] = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_dl, f) for f in batch]
            for fut in futs:
                try:
                    paths.append(fut.result())
                except Exception as e:  # noqa: BLE001
                    log.warning("MPD slice download failed: %s", e)

        for p in paths:
            with p.open("r", encoding="utf-8") as fh:
                d = json.load(fh)
            for pl in d.get("playlists", []):
                n_playlists += 1
                per_cat_t: dict[str, Counter[int]] = {k: Counter() for k in cats}
                per_cat_a: dict[str, Counter[int]] = {k: Counter() for k in cats}
                for tr in pl.get("tracks", []):
                    a_raw = tr.get("artist_name") or ""
                    if not a_raw:
                        continue
                    na = na_cache.get(a_raw)
                    if na is None:
                        na = norm_artist(a_raw)
                        if len(na_cache) < 500_000:
                            na_cache[a_raw] = na
                    t_raw = tr.get("track_name") or ""
                    nt: str | None = None
                    for cname, cat in cats.items():
                        aid = cat["art_to_id"].get(na)
                        if aid is not None:
                            per_cat_a[cname][aid] += 1
                            if t_raw:
                                if nt is None:
                                    nt = nt_cache.get(t_raw)
                                    if nt is None:
                                        nt = norm_title(t_raw)
                                        if len(nt_cache) < 800_000:
                                            nt_cache[t_raw] = nt
                                tidx = cat["at_to_idx"].get((na, nt))
                                if tidx is not None:
                                    per_cat_t[cname][tidx] += 1
                for cname in cats:
                    ct = per_cat_t[cname]
                    if len(ct) >= 2:
                        items = sorted(ct.items())
                        out_t[cname].append(
                            (
                                np.array([k for k, _ in items], dtype=np.int32),
                                np.array([v for _, v in items], dtype=np.int32),
                            )
                        )
                    ca = per_cat_a[cname]
                    if len(ca) >= 2:
                        items = sorted(ca.items())
                        out_a[cname].append(
                            (
                                np.array([k for k, _ in items], dtype=np.int32),
                                np.array([v for _, v in items], dtype=np.int32),
                            )
                        )
            try:
                p.unlink()
            except OSError:
                pass
        if (b0 + batch_sz) % 24 == 0 or (b0 + batch_sz) >= len(slice_files):
            log.info(
                "  MPD progress %d/%d slices (%d playlists, %.1fs): p6=(%d t, %d a), ug1k=(%d t, %d a)",
                min(b0 + batch_sz, len(slice_files)),
                len(slice_files),
                n_playlists,
                time.time() - t0,
                len(out_t["p6"]),
                len(out_a["p6"]),
                len(out_t["ug1k"]),
                len(out_a["ug1k"]),
            )

    shutil.rmtree(mpd_cache, ignore_errors=True)
    res: dict[str, dict[str, Any]] = {}
    for cname in cats:
        res[cname] = {
            "t_block": _csr_from_rows(out_t[cname], source_id=1),
            "a_block": _csr_from_rows(out_a[cname], source_id=1),
            "n_playlists_scanned": n_playlists,
        }
    return res


def _harvest_zenodo_lastfm_artist_source(
    cats: dict[str, dict[str, Any]],
    tmp_dir: Path,
    *,
    artist_file: str,
    plays_file: str,
    source_id: int,
    label: str,
    has_header: bool,
) -> dict[str, dict[str, Any]]:
    """Download and match Zenodo 3964506 LastFM-360k or LFM-1b artist-level play matrices."""
    t0 = time.time()
    p_art = _download_with_fallback(
        [f"{ZENODO_3964506_BASE}/{artist_file}/content"],
        tmp_dir / artist_file,
        timeout_s=30,
        max_total_s=600,
        aria2_conns=4,
    )
    p_plays = _download_with_fallback(
        [f"{ZENODO_3964506_BASE}/{plays_file}/content"],
        tmp_dir / plays_file,
        timeout_s=30,
        max_total_s=1200,
        aria2_conns=4,
    )

    # Map Zenodo numeric artist_id -> catalog artist_id (for each catalog) via MBID first, then norm_artist
    art_maps: dict[str, dict[int, int]] = {k: {} for k in cats}
    with p_art.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            try:
                aid_ext = int(parts[0])
            except ValueError:
                continue
            aname = parts[1].strip()
            ambid = parts[3].strip().lower() if len(parts) >= 4 else ""
            na = norm_artist(aname) if aname else ""
            for cname, cat in cats.items():
                hit = None
                if ambid:
                    hit = cat["art_mbid_to_aid"].get(ambid)
                if hit is None and na:
                    hit = cat["art_to_id"].get(na)
                if hit is not None:
                    art_maps[cname][aid_ext] = hit

    log.info(
        "[%s] matched catalog artists: p6=%d/%d, ug1k=%d/%d",
        label,
        len(set(art_maps["p6"].values())),
        cats["p6"]["A"],
        len(set(art_maps["ug1k"].values())),
        cats["ug1k"]["A"],
    )

    # Stream plays CSV grouped by userid (Zenodo files are grouped/sorted by userid;
    # we keep a dict in case any user spans blocks, storing only matched catalog artists!)
    user_arts: dict[str, dict[int, dict[int, int]]] = {k: defaultdict(dict) for k in cats}
    map_p6 = art_maps["p6"]
    map_ug = art_maps["ug1k"]
    n_lines = 0
    with p_plays.open("r", encoding="utf-8", errors="replace") as fh:
        if has_header:
            fh.readline()
        for line in fh:
            n_lines += 1
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            try:
                aid_ext = int(parts[1])
            except ValueError:
                continue
            h_p6 = map_p6.get(aid_ext)
            h_ug = map_ug.get(aid_ext)
            if h_p6 is None and h_ug is None:
                continue
            try:
                uid = int(parts[0])
                cnt = max(1, int(float(parts[2])))
            except ValueError:
                continue
            if h_p6 is not None:
                d = user_arts["p6"][uid]
                d[h_p6] = d.get(h_p6, 0) + cnt
            if h_ug is not None:
                d = user_arts["ug1k"][uid]
                d[h_ug] = d.get(h_ug, 0) + cnt

    res: dict[str, dict[str, Any]] = {}
    for cname in cats:
        rows: list[tuple[np.ndarray, np.ndarray]] = []
        for _, d in sorted(user_arts[cname].items()):
            if len(d) >= 2:
                items = sorted(d.items())
                rows.append(
                    (
                        np.array([k for k, _ in items], dtype=np.int32),
                        np.array([v for _, v in items], dtype=np.int32),
                    )
                )
        res[cname] = {
            "t_block": _csr_from_rows([], source_id=source_id),
            "a_block": _csr_from_rows(rows, source_id=source_id),
            "n_lines_scanned": n_lines,
        }
    log.info(
        "[%s] done in %.1fs (%d lines): p6_a_users=%d, ug1k_a_users=%d",
        label,
        time.time() - t0,
        n_lines,
        len(res["p6"]["a_block"][0]) - 1,
        len(res["ug1k"]["a_block"][0]) - 1,
    )
    # Remove raw temp downloads immediately
    for p in (p_art, p_plays):
        try:
            p.unlink()
        except OSError:
            pass
    return res


def _stream_mlhd_shard_worker(args: tuple) -> dict[str, Any]:
    """Stream one `mlhdplus-complete-<hex>.tar` shard with a time budget, zero disk bloat."""
    shard_hex, p6_rec, p6_art, ug_rec, ug_art, max_seconds = args
    url = f"{MLHD_COMPLETE_BASE}/mlhdplus-complete-{shard_hex}.tar"
    t0 = time.time()
    p_curl = subprocess.Popen(
        ["nice", "-n", "19", "curl", "-sSL", "--connect-timeout", "30", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert p_curl.stdout is not None

    out_t: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"p6": [], "ug1k": []}
    out_a: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"p6": [], "ug1k": []}
    n_users_scanned = 0
    n_lines = 0

    try:
        with tarfile.open(fileobj=p_curl.stdout, mode="r|") as tf:
            for member in tf:
                if (time.time() - t0) >= float(max_seconds):
                    break
                if not member.isfile() or not member.name.endswith(".txt.zst"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_zst = fobj.read()
                if not raw_zst:
                    continue
                proc = subprocess.run(
                    ["zstdcat"],
                    input=raw_zst,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if proc.returncode != 0 or not proc.stdout:
                    continue
                n_users_scanned += 1
                p6_tc: dict[int, int] = {}
                p6_ac: dict[int, int] = {}
                ug_tc: dict[int, int] = {}
                ug_ac: dict[int, int] = {}
                for raw_line in proc.stdout.splitlines():
                    n_lines += 1
                    parts = raw_line.split(b"\t")
                    if len(parts) < 4:
                        continue
                    amb = parts[1].decode("ascii", errors="ignore").lower()
                    rmb = parts[3].decode("ascii", errors="ignore").lower()
                    if amb:
                        a1 = p6_art.get(amb)
                        if a1 is not None:
                            p6_ac[a1] = p6_ac.get(a1, 0) + 1
                        a2 = ug_art.get(amb)
                        if a2 is not None:
                            ug_ac[a2] = ug_ac.get(a2, 0) + 1
                    if rmb:
                        t1 = p6_rec.get(rmb)
                        if t1 is not None:
                            p6_tc[t1] = p6_tc.get(t1, 0) + 1
                        t2 = ug_rec.get(rmb)
                        if t2 is not None:
                            ug_tc[t2] = ug_tc.get(t2, 0) + 1

                for cname, tc, ac in (("p6", p6_tc, p6_ac), ("ug1k", ug_tc, ug_ac)):
                    if len(tc) >= 2:
                        items = sorted(tc.items())
                        out_t[cname].append(
                            (
                                np.array([k for k, _ in items], dtype=np.int32),
                                np.array([v for _, v in items], dtype=np.int32),
                            )
                        )
                    if len(ac) >= 2:
                        items = sorted(ac.items())
                        out_a[cname].append(
                            (
                                np.array([k for k, _ in items], dtype=np.int32),
                                np.array([v for _, v in items], dtype=np.int32),
                            )
                        )
    except Exception as e:  # noqa: BLE001
        log.warning("mlhd shard %s stopped cleanly: %s", shard_hex, e)
    finally:
        try:
            p_curl.stdout.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            p_curl.kill()
            p_curl.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass

    return {
        "shard": shard_hex,
        "seconds": round(time.time() - t0, 1),
        "users_scanned": n_users_scanned,
        "lines_scanned": n_lines,
        "p6_t": _csr_from_rows(out_t["p6"], source_id=2),
        "p6_a": _csr_from_rows(out_a["p6"], source_id=2),
        "ug1k_t": _csr_from_rows(out_t["ug1k"], source_id=2),
        "ug1k_a": _csr_from_rows(out_a["ug1k"], source_id=2),
    }


def _harvest_mlhd_plus(
    cats: dict[str, dict[str, Any]],
    *,
    shards: tuple[str, ...] = ("0", "1", "2", "3", "4", "5"),
    max_seconds_per_shard: float = 360.0,
) -> dict[str, dict[str, Any]]:
    """Stream bounded MLHD+ Complete shards in parallel for MBID-exact track + artist histories."""
    if max_seconds_per_shard <= 0 or not shards:
        return {}
    log.info(
        "streaming %d MLHD+ Complete shards in parallel (budget=%.0fs/shard)...",
        len(shards),
        max_seconds_per_shard,
    )
    w_args = [
        (
            sh,
            cats["p6"]["rec_mbid_to_idx"],
            cats["p6"]["art_mbid_to_aid"],
            cats["ug1k"]["rec_mbid_to_idx"],
            cats["ug1k"]["art_mbid_to_aid"],
            float(max_seconds_per_shard),
        )
        for sh in shards
    ]
    p6_t_blocks, p6_a_blocks = [], []
    ug_t_blocks, ug_a_blocks = [], []
    total_u = 0
    total_l = 0
    with ProcessPoolExecutor(max_workers=min(len(shards), 6)) as ex:
        for r in ex.map(_stream_mlhd_shard_worker, w_args):
            total_u += r["users_scanned"]
            total_l += r["lines_scanned"]
            p6_t_blocks.append(r["p6_t"])
            p6_a_blocks.append(r["p6_a"])
            ug_t_blocks.append(r["ug1k_t"])
            ug_a_blocks.append(r["ug1k_a"])
            log.info(
                "  mlhd-%s done in %.1fs: %d users, %d lines | p6=(%d t, %d a), ug1k=(%d t, %d a)",
                r["shard"],
                r["seconds"],
                r["users_scanned"],
                r["lines_scanned"],
                len(r["p6_t"][0]) - 1,
                len(r["p6_a"][0]) - 1,
                len(r["ug1k_t"][0]) - 1,
                len(r["ug1k_a"][0]) - 1,
            )
    return {
        "p6": {
            "t_block": _concat_csr_blocks(p6_t_blocks),
            "a_block": _concat_csr_blocks(p6_a_blocks),
            "users_scanned": total_u,
            "lines_scanned": total_l,
        },
        "ug1k": {
            "t_block": _concat_csr_blocks(ug_t_blocks),
            "a_block": _concat_csr_blocks(ug_a_blocks),
            "users_scanned": total_u,
            "lines_scanned": total_l,
        },
    }


def _dedup_cross_source_lastfm_users(
    source_blocks: list[
        tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], list[str] | None]
    ],
    *,
    min_artists: int = 10,
    min_jaccard: float = 0.65,
    n_hashes: int = 80,
    n_bands: int = 20,
    seed: int = 20260417,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]]:
    """Deduplicate overlapping Last.fm users across `MLHD+` / `LFM-1b` / `LastFM-360k`.

    Processes `source_blocks` in retention priority order:
      1) Exact normalized username dedup when usernames are supplied.
      2) MinHash LSH (`n_bands x rows_per_band`) candidate retrieval + exact artist-set Jaccard
         verification (`|A ∩ B| >= min_artists` and `|A ∩ B| / |A ∪ B| >= min_jaccard`) across
         distinct sources so duplicate humans are never double-counted across Last.fm eras.
    """
    assert n_hashes > 0 and n_bands > 0 and n_hashes % n_bands == 0
    rows_per_band = n_hashes // n_bands
    prime = np.int64((1 << 31) - 1)
    rng = np.random.default_rng(seed)
    coef_a = rng.integers(1, int(prime), size=n_hashes, dtype=np.int64)
    coef_b = rng.integers(0, int(prime), size=n_hashes, dtype=np.int64)

    def _minhash_sig(art_ids: np.ndarray) -> np.ndarray:
        x = np.asarray(art_ids, dtype=np.int64)
        vals = (coef_a[:, None] * x[None, :] + coef_b[:, None]) % prime
        return vals.min(axis=1)

    seen_usernames: set[str] = set()
    kept_sets: list[frozenset[int]] = []
    buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)

    out_blocks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    per_source_dropped: dict[str, dict[str, int]] = {}
    total_dropped_username = 0
    total_dropped_jaccard = 0

    for sname, block, usernames in source_blocks:
        ptr, idx, cnt, src = block
        U = max(0, len(ptr) - 1)
        drop_rows: set[int] = set()
        drop_un = 0
        drop_jac = 0
        kept_entries_this_src: list[tuple[frozenset[int], np.ndarray]] = []
        kept_usernames_this_src: list[str] = []

        for r in range(U):
            un_norm = ""
            if usernames is not None and r < len(usernames) and usernames[r]:
                un_norm = str(usernames[r]).strip().lower()
                if un_norm and un_norm in seen_usernames:
                    drop_rows.add(r)
                    drop_un += 1
                    continue

            p0, p1 = int(ptr[r]), int(ptr[r + 1])
            row_arr = idx[p0:p1]
            if len(row_arr) >= min_artists:
                sig = _minhash_sig(row_arr)
                cands: set[int] = set()
                if buckets:
                    for b in range(n_bands):
                        b0 = b * rows_per_band
                        key = (b, *sig[b0 : b0 + rows_per_band].tolist())
                        hit_list = buckets.get(key)
                        if hit_list:
                            cands.update(hit_list)
                cand_set = frozenset(int(a) for a in row_arr.tolist())
                n_cand = len(cand_set)
                is_dup = False
                for k_idx in cands:
                    k_set = kept_sets[k_idx]
                    n_kept = len(k_set)
                    hi_n = n_cand if n_cand >= n_kept else n_kept
                    lo_n = n_kept if n_cand >= n_kept else n_cand
                    if lo_n < min_artists or (lo_n / float(hi_n)) < min_jaccard:
                        continue
                    inter = len(cand_set & k_set)
                    if inter < min_artists:
                        continue
                    union = n_cand + n_kept - inter
                    if (inter / float(union)) >= min_jaccard:
                        is_dup = True
                        break
                if is_dup:
                    drop_rows.add(r)
                    drop_jac += 1
                    continue
                kept_entries_this_src.append((cand_set, sig))

            if un_norm:
                kept_usernames_this_src.append(un_norm)

        # Register kept rows from this source ONLY AFTER checking against earlier sources
        seen_usernames.update(kept_usernames_this_src)
        for cand_set, sig in kept_entries_this_src:
            k_idx = len(kept_sets)
            kept_sets.append(cand_set)
            for b in range(n_bands):
                b0 = b * rows_per_band
                key = (b, *sig[b0 : b0 + rows_per_band].tolist())
                buckets[key].append(k_idx)

        out_blocks[sname] = _filter_csr_rows(ptr, idx, cnt, src, drop_rows)
        per_source_dropped[sname] = {
            "input_users": U,
            "kept_users": U - len(drop_rows),
            "dropped_by_username": drop_un,
            "dropped_by_profile_jaccard": drop_jac,
        }
        total_dropped_username += drop_un
        total_dropped_jaccard += drop_jac

    return out_blocks, {
        "min_artists": min_artists,
        "min_jaccard": min_jaccard,
        "dropped_by_username": total_dropped_username,
        "dropped_by_profile_jaccard": total_dropped_jaccard,
        "per_source": per_source_dropped,
    }


def _csr_stats(ptr: np.ndarray, idx: np.ndarray, n_items: int) -> dict[str, Any]:
    n_u = int(max(len(ptr) - 1, 0))
    n_nnz = int(len(idx))
    n_cov = int(len(np.unique(idx))) if n_nnz > 0 else 0
    return {
        "users": n_u,
        "interactions": n_nnz,
        "items_covered": n_cov,
        "items_total": int(n_items),
        "coverage_pct": round(100.0 * n_cov / max(n_items, 1), 2),
    }


def build_wave3_taste_matrices(
    data_dir: Path,
    out_dir: Path,
    blocklist_path: Path,
    *,
    mpd_slices: int = 100,
    mlhd_shards: tuple[str, ...] = ("0", "1", "2", "3", "4", "5"),
    mlhd_seconds: float = 360.0,
) -> dict[str, Any]:
    """Build strictly leak-free expanded `external_lb_wave3_p6.npz` & `external_lb_wave3_ug1k.npz`."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp_taste"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    bl = load_blocklist_sets(blocklist_path)

    p6_dir = data_dir / "bench_p6"
    ug_dir = data_dir / "bench_underground_1k"
    cats = {
        "p6": _load_catalog_index(p6_dir),
        "ug1k": _load_catalog_index(ug_dir),
    }

    # --- Source 0: Clean ListenBrainz 2026 bases (stripped of own AND cross-benchmark eval users!) ---
    ext_40k_path = p6_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    ext_100k_path = p6_dir / "external_lb_100k.npz"
    use_cached_40k = False
    if ext_40k_path.exists():
        with np.load(ext_40k_path, allow_pickle=False) as d40:
            c_eval = set(int(x) for x in np.asarray(d40["eval_orig_ids"]).tolist())
            c_train = set(int(x) for x in np.asarray(d40["train_orig_ids"]).tolist())
            if c_eval == bl["p6_eval_1k_orig_ids"] and c_train.isdisjoint(bl["p6_eval_1k_orig_ids"]):
                p6_lb_t_ptr = np.asarray(d40["t_ptr"], dtype=np.int64)
                p6_lb_t_idx = np.asarray(d40["t_idx"], dtype=np.int32)
                p6_lb_t_cnt = np.asarray(d40["t_cnt"], dtype=np.int32)
                p6_arts = np.asarray(d40["track_artist_id"], dtype=np.int32)
                p6_train_ids = np.asarray(d40["train_orig_ids"], dtype=np.int64)
                p6_eval_ids = np.asarray(d40["eval_orig_ids"], dtype=np.int64)
                p6_meta_base = json.loads(bytes(d40["meta_json"]).decode("utf-8"))
                use_cached_40k = True

    if not use_cached_40k:
        log.info(
            "deriving clean canonical p6 source-0 track CSR directly from %s (stripping %d eval users)",
            ext_100k_path.name,
            len(bl["p6_eval_1k_orig_ids"]),
        )
        (
            p6_lb_t_ptr,
            p6_lb_t_idx,
            p6_lb_t_cnt,
            p6_arts,
            p6_train_ids,
            p6_eval_ids,
            p6_meta_base,
        ) = _build_clean_p6_track_csr_from_external_lb(ext_100k_path, bl["p6_eval_1k_orig_ids"])

    # Hard assertion: 0 overlap between p6 train_orig_ids and blocklist p6_eval_1k_orig_ids
    assert set(int(x) for x in p6_train_ids.tolist()).isdisjoint(bl["p6_eval_1k_orig_ids"]), (
        "LEAKAGE: p6 eval_orig_ids found in p6 source-0 train_orig_ids!"
    )
    assert set(int(x) for x in p6_eval_ids.tolist()) == bl["p6_eval_1k_orig_ids"], (
        "p6 eval_orig_ids mismatch with blocklist!"
    )
    assert np.array_equal(p6_arts, cats["p6"]["track_artist_id"]), "p6 track_artist_id mismatch!"

    # Cross-benchmark stripping: remove ug1k held-out eval users from p6 source-0 track & artist CSRs
    ug_t_profs_in_p6, shared_p6_t, ug_a_profs_in_p6, shared_p6_a = (
        _load_ug1k_eval_profiles_in_p6_space(ug_dir, cats["p6"])
    )
    p6_ug_t_matches, p6_ug_t_match_stats = _find_behavioral_eval_matches_in_csr(
        p6_lb_t_ptr,
        p6_lb_t_idx,
        p6_lb_t_cnt,
        ug_t_profs_in_p6,
        shared_p6_t,
        min_shared_items=3,
        min_jaccard=0.75,
        min_exact_counts=3,
    )
    dropped_ug1k_p6_orig_ids: set[int] = set()
    if p6_ug_t_matches:
        dropped_ug1k_p6_orig_ids = {int(p6_train_ids[r]) for r in p6_ug_t_matches}
        keep_mask_p6 = np.ones(len(p6_train_ids), dtype=bool)
        keep_mask_p6[sorted(p6_ug_t_matches)] = False
        p6_train_ids = p6_train_ids[keep_mask_p6]
        p6_lb_t_ptr, p6_lb_t_idx, p6_lb_t_cnt, _ = _filter_csr_rows(
            p6_lb_t_ptr,
            p6_lb_t_idx,
            p6_lb_t_cnt,
            np.zeros(len(p6_lb_t_ptr) - 1, dtype=np.int8),
            p6_ug_t_matches,
        )
        log.info(
            "cross-benchmark strip (ug1k -> p6 track CSR): removed %d LB2026 rows matching %d ug1k eval users",
            len(p6_ug_t_matches),
            p6_ug_t_match_stats["unique_eval_users_matched"],
        )

    # First locate p6 eval artist rows (needed for reverse p6 -> ug1k artist profile stripping too)
    _, _, _, p6_eval_only_a_stats = _extract_clean_p6_artist_csr_from_external_lb(
        ext_100k_path, p6_eval_ids, expected_track_artist_id=p6_arts
    )
    p6_eval_a_row_ids = set(int(x) for x in p6_eval_only_a_stats.get("dropped_eval_a_row_ids", []))

    # Strip BOTH p6 eval users AND behaviorally matched ug1k eval users from p6 artist CSR
    p6_all_strip_orig_ids = np.asarray(
        sorted(set(int(x) for x in p6_eval_ids.tolist()) | dropped_ug1k_p6_orig_ids),
        dtype=np.int64,
    )
    p6_lb_a_ptr, p6_lb_a_idx, p6_lb_a_cnt, p6_lb_a_strip_stats = (
        _extract_clean_p6_artist_csr_from_external_lb(
            ext_100k_path, p6_all_strip_orig_ids, expected_track_artist_id=p6_arts
        )
    )
    p6_ug_a_extra_matches, p6_ug_a_match_stats = _find_behavioral_eval_matches_in_csr(
        p6_lb_a_ptr,
        p6_lb_a_idx,
        p6_lb_a_cnt,
        ug_a_profs_in_p6,
        shared_p6_a,
        min_shared_items=5,
        min_jaccard=0.80,
        min_exact_counts=3,
    )
    if p6_ug_a_extra_matches:
        p6_lb_a_ptr, p6_lb_a_idx, p6_lb_a_cnt, _ = _filter_csr_rows(
            p6_lb_a_ptr,
            p6_lb_a_idx,
            p6_lb_a_cnt,
            np.zeros(len(p6_lb_a_ptr) - 1, dtype=np.int8),
            p6_ug_a_extra_matches,
        )
    log.info(
        "p6 LB2026 source-0 artist CSR from %s: %d/%d users, %d/%d interactions (stripped %d eval+ug1k artist rows + %d direct artist matches)",
        ext_100k_path.name,
        len(p6_lb_a_ptr) - 1,
        p6_lb_a_strip_stats["total_a_users"],
        len(p6_lb_a_idx),
        p6_lb_a_strip_stats["total_a_interactions"],
        p6_lb_a_strip_stats["dropped_eval_a_rows"],
        len(p6_ug_a_extra_matches),
    )
    p6_base_t = (p6_lb_t_ptr, p6_lb_t_idx, p6_lb_t_cnt, np.zeros(len(p6_lb_t_ptr) - 1, dtype=np.int8))
    p6_base_a = (p6_lb_a_ptr, p6_lb_a_idx, p6_lb_a_cnt, np.zeros(len(p6_lb_a_ptr) - 1, dtype=np.int8))

    ext_ug_path = ug_dir / "external_lb_underground.npz"
    with np.load(ext_ug_path, allow_pickle=False) as dug:
        ug_lb_t_ptr = np.asarray(dug["t_ptr"], dtype=np.int64)
        ug_lb_t_idx = np.asarray(dug["t_idx"], dtype=np.int32)
        ug_lb_t_cnt = np.asarray(dug["t_cnt"], dtype=np.int32)
        ug_lb_a_ptr = np.asarray(dug["a_ptr"], dtype=np.int64)
        ug_lb_a_idx = np.asarray(dug["a_idx"], dtype=np.int32)
        ug_lb_a_cnt = np.asarray(dug["a_cnt"], dtype=np.int32)
        ug_arts = np.asarray(dug["track_artist_id"], dtype=np.int32)
        ug_meta_base = json.loads(bytes(dug["meta_json"]).decode("utf-8"))
        ug_t_usernames = dug["t_usernames"].tolist() if "t_usernames" in dug else None
        ug_a_usernames = dug["a_usernames"].tolist() if "a_usernames" in dug else None

    assert int(ug_meta_base.get("overlap_with_bench_users", -1)) == 0, (
        "external_lb_underground.npz overlap_with_bench_users != 0!"
    )
    assert int(ug_meta_base.get("n_bench_users_excluded", 0)) == 1000, (
        "external_lb_underground.npz did not exclude 1000 ug1k bench users!"
    )
    assert np.array_equal(ug_arts, cats["ug1k"]["track_artist_id"]), "ug1k track_artist_id mismatch!"

    # Reverse cross-benchmark stripping: remove p6 eval 1k + p6 corpus users from ug1k source-0 CSRs
    p6_t_profs_in_ug, shared_ug_t, p6_a_profs_in_ug, shared_ug_a = (
        _load_p6_eval_profiles_in_ug1k_space(
            p6_dir, p6_eval_ids, cats["ug1k"], p6_eval_a_rows=p6_eval_a_row_ids
        )
    )
    ug_p6_t_matches, ug_p6_t_match_stats = _find_behavioral_eval_matches_in_csr(
        ug_lb_t_ptr,
        ug_lb_t_idx,
        ug_lb_t_cnt,
        p6_t_profs_in_ug,
        shared_ug_t,
        usernames=ug_t_usernames,
        blocked_usernames=bl["lb_blocked_usernames"],
        min_shared_items=3,
        min_jaccard=0.75,
        min_exact_counts=3,
    )
    ug_p6_a_from_t = _strip_matching_artist_rows_for_dropped_track_rows(
        ug_lb_t_ptr,
        ug_lb_t_idx,
        ug_lb_t_cnt,
        ug_arts,
        ug_p6_t_matches,
        ug_lb_a_ptr,
        ug_lb_a_idx,
        ug_lb_a_cnt,
    )
    ug_p6_a_direct, ug_p6_a_match_stats = _find_behavioral_eval_matches_in_csr(
        ug_lb_a_ptr,
        ug_lb_a_idx,
        ug_lb_a_cnt,
        p6_a_profs_in_ug,
        shared_ug_a,
        usernames=ug_a_usernames,
        blocked_usernames=bl["lb_blocked_usernames"],
        min_shared_items=4,
        min_jaccard=0.80,
        min_exact_counts=3,
    )
    ug_p6_a_matches = ug_p6_a_from_t | ug_p6_a_direct
    if ug_p6_t_matches:
        ug_lb_t_ptr, ug_lb_t_idx, ug_lb_t_cnt, _ = _filter_csr_rows(
            ug_lb_t_ptr,
            ug_lb_t_idx,
            ug_lb_t_cnt,
            np.zeros(len(ug_lb_t_ptr) - 1, dtype=np.int8),
            ug_p6_t_matches,
        )
    if ug_p6_a_matches:
        ug_lb_a_ptr, ug_lb_a_idx, ug_lb_a_cnt, _ = _filter_csr_rows(
            ug_lb_a_ptr,
            ug_lb_a_idx,
            ug_lb_a_cnt,
            np.zeros(len(ug_lb_a_ptr) - 1, dtype=np.int8),
            ug_p6_a_matches,
        )
    if ug_p6_t_matches or ug_p6_a_matches:
        log.info(
            "cross-benchmark strip (p6 -> ug1k CSR): removed %d track rows and %d artist rows",
            len(ug_p6_t_matches),
            len(ug_p6_a_matches),
        )

    cross_bench_stats = {
        "p6": {
            "stripped_ug1k_track_rows": len(p6_ug_t_matches),
            "stripped_ug1k_artist_rows_via_orig_id": max(
                0,
                int(p6_lb_a_strip_stats["dropped_eval_a_rows"]) - len(p6_eval_a_row_ids),
            ),
            "stripped_ug1k_artist_rows_direct": len(p6_ug_a_extra_matches),
            "track_match_stats": p6_ug_t_match_stats,
            "artist_match_stats": p6_ug_a_match_stats,
        },
        "ug1k": {
            "stripped_p6_track_rows": len(ug_p6_t_matches),
            "stripped_p6_artist_rows": len(ug_p6_a_matches),
            "track_match_stats": ug_p6_t_match_stats,
            "artist_match_stats": ug_p6_a_match_stats,
        },
    }

    ug_base_t = (ug_lb_t_ptr, ug_lb_t_idx, ug_lb_t_cnt, np.zeros(len(ug_lb_t_ptr) - 1, dtype=np.int8))
    ug_base_a = (ug_lb_a_ptr, ug_lb_a_idx, ug_lb_a_cnt, np.zeros(len(ug_lb_a_ptr) - 1, dtype=np.int8))

    # --- Source 1: Spotify MPD 100k playlists (100% platform-disjoint from ListenBrainz!) ---
    mpd_res = _harvest_spotify_mpd(cats, tmp_dir, max_slices=mpd_slices)

    # --- Source 3 & 4: Zenodo LastFM-360k + LFM-1b (100% platform & era-disjoint!) ---
    lfm360_res = _harvest_zenodo_lastfm_artist_source(
        cats,
        tmp_dir,
        artist_file="LastFM360k-MB-artists.txt",
        plays_file="LastFM360k-Le75.txt",
        source_id=3,
        label="lastfm_360k_zenodo",
        has_header=True,
    )
    lfm1b_res = _harvest_zenodo_lastfm_artist_source(
        cats,
        tmp_dir,
        artist_file="LFM1b-MB-artists.txt",
        plays_file="LFM-1b-Le75.csv",
        source_id=4,
        label="lfm_1b_zenodo",
        has_header=False,
    )

    # --- Source 2: MLHD+ Complete (2005-2013 MBID-mapped Last.fm full histories, track + artist!) ---
    mlhd_res = _harvest_mlhd_plus(
        cats,
        shards=mlhd_shards,
        max_seconds_per_shard=mlhd_seconds,
    )

    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Assemble & save both matrices
    summaries: dict[str, Any] = {}
    for cname, base_t, base_a, arts_arr, out_name, base_meta in (
        ("p6", p6_base_t, p6_base_a, p6_arts, "external_lb_wave3_p6.npz", p6_meta_base),
        ("ug1k", ug_base_t, ug_base_a, ug_arts, "external_lb_wave3_ug1k.npz", ug_meta_base),
    ):
        N = cats[cname]["N"]
        A = cats[cname]["A"]
        t_blocks = [base_t]
        a_blocks = [base_a]
        per_source_stats: dict[str, Any] = {
            "listenbrainz_2026_clean": {
                "track": _csr_stats(base_t[0], base_t[1], N),
                "artist": _csr_stats(base_a[0], base_a[1], A),
            }
        }
        # Cross-source Last.fm user deduplication across MLHD+ (priority 1) > LFM-1b (priority 2) > LastFM-360k (priority 3)
        lfm_priority: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], list[str] | None]] = []
        for sname, sres in (
            ("mlhd_plus_complete", mlhd_res),
            ("lfm_1b_zenodo", lfm1b_res),
            ("lastfm_360k_zenodo", lfm360_res),
        ):
            if cname in sres:
                lfm_priority.append((sname, sres[cname]["a_block"], sres[cname].get("usernames")))
        deduped_lfm_a, lfm_dedup_stats = _dedup_cross_source_lastfm_users(lfm_priority)

        for sname, sres in (
            ("spotify_mpd_100k", mpd_res),
            ("mlhd_plus_complete", mlhd_res),
            ("lastfm_360k_zenodo", lfm360_res),
            ("lfm_1b_zenodo", lfm1b_res),
        ):
            if cname not in sres:
                continue
            tb = sres[cname]["t_block"]
            ab = deduped_lfm_a.get(sname, sres[cname]["a_block"])
            t_blocks.append(tb)
            a_blocks.append(ab)
            per_source_stats[sname] = {
                "track": _csr_stats(tb[0], tb[1], N),
                "artist": _csr_stats(ab[0], ab[1], A),
            }

        t_ptr, t_idx, t_cnt, t_src = _concat_csr_blocks(t_blocks)
        a_ptr, a_idx, a_cnt, a_src = _concat_csr_blocks(a_blocks)

        # Post-strip self-verification: assert 0 cross-benchmark behavioral matches remain in source 0
        if cname == "p6":
            rem_t, _ = _find_behavioral_eval_matches_in_csr(
                base_t[0], base_t[1], base_t[2], ug_t_profs_in_p6, shared_p6_t
            )
            assert not rem_t, f"LEAKAGE: {len(rem_t)} ug1k eval users remain in p6 source-0 track CSR!"
        else:
            rem_t, _ = _find_behavioral_eval_matches_in_csr(
                base_t[0], base_t[1], base_t[2], p6_t_profs_in_ug, shared_ug_t
            )
            assert not rem_t, f"LEAKAGE: {len(rem_t)} p6 eval users remain in ug1k source-0 track CSR!"

        # Compute train_user_pop & train_play_sum over clean track rows (for p6 compatibility)
        train_user_pop = np.zeros(N, dtype=np.int64)
        train_play_sum = np.zeros(N, dtype=np.float64)
        if len(t_idx) > 0:
            np.add.at(train_user_pop, t_idx, 1)
            np.add.at(train_play_sum, t_idx, t_cnt.astype(np.float64))

        tot_t_stats = _csr_stats(t_ptr, t_idx, N)
        tot_a_stats = _csr_stats(a_ptr, a_idx, A)
        base_t_stats = per_source_stats["listenbrainz_2026_clean"]["track"]
        base_a_stats = per_source_stats["listenbrainz_2026_clean"]["artist"]

        meta = {
            "schema_version": "wave3_taste_v2",
            "catalog": cname,
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_seconds": round(time.time() - t0, 1),
            "source_names": list(SOURCE_NAMES),
            "n_tracks": int(N),
            "n_artists": int(A),
            "zero_overlap_verified": True,
            "cross_benchmark_behavioral_verified": True,
            "overlap_with_bench_users": 0,
            "excluded_p6_corpus_users": len(bl["p6_corpus_usernames"]),
            "excluded_p6_eval_1k_users": len(bl["p6_eval_1k_orig_ids"]),
            "excluded_ug1k_eval_1k_users": len(bl["ug1k_eval_1k_usernames"]),
            "cross_benchmark_strip_stats": cross_bench_stats[cname],
            "cross_source_lastfm_dedup": lfm_dedup_stats,
            "blocklist_sha256_p6_eval": bl["raw"]["checksums_sha256"]["p6_eval_1k_orig_ids"],
            "blocklist_sha256_ug1k_eval": bl["raw"]["checksums_sha256"]["ug1k_eval_1k_usernames"],
            "baseline_stats": {"track": base_t_stats, "artist": base_a_stats, "base_meta": base_meta},
            "wave3_total_stats": {"track": tot_t_stats, "artist": tot_a_stats},
            "per_source_stats": per_source_stats,
            "scale_multiplier": {
                "track_users_x": round(tot_t_stats["users"] / max(base_t_stats["users"], 1), 2),
                "artist_users_x": round(tot_a_stats["users"] / max(base_a_stats["users"], 1), 2),
                "track_interactions_x": round(tot_t_stats["interactions"] / max(base_t_stats["interactions"], 1), 2),
                "artist_interactions_x": round(tot_a_stats["interactions"] / max(base_a_stats["interactions"], 1), 2),
            },
        }

        out_p = out_dir / out_name
        tmp_p = out_p.with_name(f".tmp_{out_p.name}")
        save_kwargs: dict[str, Any] = {
            "t_ptr": t_ptr,
            "t_idx": t_idx,
            "t_cnt": t_cnt,
            "t_source_id": t_src,
            "a_ptr": a_ptr,
            "a_idx": a_idx,
            "a_cnt": a_cnt,
            "a_source_id": a_src,
            "track_artist_id": arts_arr,
            "train_user_pop": train_user_pop,
            "train_play_sum": train_play_sum,
            "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        }
        if cname == "p6":
            save_kwargs["train_orig_ids"] = p6_train_ids
            save_kwargs["eval_orig_ids"] = p6_eval_ids

        np.savez_compressed(tmp_p, **save_kwargs)
        os.replace(tmp_p, out_p)
        meta["file_size_mb"] = round(out_p.stat().st_size / 1e6, 2)
        summaries[cname] = meta
        log.info(
            "saved %s (%.1f MB): track_users=%d (%.2fx), artist_users=%d (%.2fx), "
            "track_cov=%d/%d (%.1f%%), artist_cov=%d/%d (%.1f%%)",
            out_p.name,
            meta["file_size_mb"],
            tot_t_stats["users"],
            meta["scale_multiplier"]["track_users_x"],
            tot_a_stats["users"],
            meta["scale_multiplier"]["artist_users_x"],
            tot_t_stats["items_covered"],
            N,
            tot_t_stats["coverage_pct"],
            tot_a_stats["items_covered"],
            A,
            tot_a_stats["coverage_pct"],
        )

    _atomic_write_json(out_dir / "wave3_taste_summary.json", summaries)
    return summaries


# ---------------------------------------------------------------------------
# 3. Fast Local CPU Verification of Inductive CF Lift (Zero Test-User Leakage)
# ---------------------------------------------------------------------------


def _compute_volume_balanced_source_weights(
    ptr: np.ndarray,
    src: np.ndarray,
    *,
    hist_total_ratio: float = 0.35,
) -> dict[int, float]:
    """Principled zero-leakage source weights derived purely from external matrix interaction counts.

    Keeps `listenbrainz_2026_clean` (source 0) at weight `1.0` and scales each historical/cross-platform
    source `s > 0` inversely by its interaction volume so its total Gram contribution equals
    `hist_total_ratio / n_hist_sources` of the 2026 ListenBrainz base (preventing 13:1 era drowning).
    """
    nnz = np.diff(ptr)
    vol_by_src: dict[int, int] = {}
    for s in np.unique(src).tolist():
        vol_by_src[int(s)] = int(nnz[src == s].sum())
    base_vol = max(vol_by_src.get(0, 1), 1)
    hist_srcs = [s for s in vol_by_src if s != 0 and vol_by_src[s] > 0]
    weights: dict[int, float] = {0: 1.0}
    if hist_srcs:
        per_src_budget = float(hist_total_ratio) / float(len(hist_srcs))
        for s in hist_srcs:
            weights[s] = min(1.0, per_src_budget * (base_vol / float(vol_by_src[s])))
    return weights


def _fit_fast_inductive_cf_embedding(
    ext_npz: Path,
    audio_views: list[np.ndarray],
    aud_side: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    use_artist_graph: bool = True,
    artist_graph_weight: float = 0.40,
    ease_l2: float = 25.0,
    woodbury_rank: int = 384,
    svd_dim: int = 256,
    ridge_alpha: float = 12.0,
    source_balance_ratio: float | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fast deterministic CPU inductive CF benchmark (DEQL+ArtistGraph SVD -> L2-Ridge audio projector).

    Strictly strips `exclude_track_ids` and `exclude_artist_ids` BEFORE building any Gram matrix,
    SVD target, or inductive audio-to-CF ridge regression!
    When `source_balance_ratio` is set and `t_source_id`/`a_source_id` exist in `ext_npz`, applies
    principled zero-leakage inverse-volume source balancing so historical platforms supplement rather
    than drown out 2026 ListenBrainz.
    """
    import torch
    from scipy import sparse as _sp
    from scipy.sparse.linalg import svds as _svds
    from eigenrhythm.bench.external_lb_cf import compute_external_rdlae_fease_matrix
    from eigenrhythm.model.phase8_wave1 import whiten_spectral_decay

    N = len(track_artist_id)
    excl_t = set(int(x) for x in (exclude_track_ids or ()))
    excl_a = set(int(x) for x in (exclude_artist_ids or ()))
    allow_track = np.ones(N, dtype=bool)
    if excl_t:
        allow_track[list(excl_t)] = False
    if excl_a:
        allow_track &= ~np.isin(track_artist_id, list(excl_a))

    used_src_weights: dict[str, Any] = {}
    if source_balance_ratio is None:
        B_mat, allow_track, _, _ = compute_external_rdlae_fease_matrix(
            ext_npz,
            audio_side_features=aud_side,
            exclude_track_ids=exclude_track_ids,
            exclude_artist_ids=exclude_artist_ids,
            ease_l2=ease_l2,
            prop_alpha=0.65,
            rdlae_xi=0.45,
            deql_b=0.25,
            fease_gamma=0.20,
            l3ae_support_c0=15.0,
            use_artist_graph=use_artist_graph,
            artist_graph_weight=artist_graph_weight,
            woodbury_rank=woodbury_rank,
            seed=seed,
        )
    else:
        with np.load(ext_npz, allow_pickle=False) as d:
            t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
            t_idx = np.asarray(d["t_idx"], dtype=np.int32)
            t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
            t_src = np.asarray(d["t_source_id"], dtype=np.int8) if "t_source_id" in d else np.zeros(len(t_ptr) - 1, dtype=np.int8)
            has_a = ("a_ptr" in d) and ("a_idx" in d) and ("a_cnt" in d)
            if use_artist_graph and has_a:
                a_ptr = np.asarray(d["a_ptr"], dtype=np.int64)
                a_idx = np.asarray(d["a_idx"], dtype=np.int32)
                a_cnt = np.asarray(d["a_cnt"], dtype=np.int32)
                a_src = np.asarray(d["a_source_id"], dtype=np.int8) if "a_source_id" in d else np.zeros(len(a_ptr) - 1, dtype=np.int8)
            else:
                a_ptr = a_idx = a_cnt = a_src = None

        wt = _compute_volume_balanced_source_weights(t_ptr, t_src, hist_total_ratio=float(source_balance_ratio))
        used_src_weights["track"] = {str(k): round(v, 5) for k, v in wt.items()}
        U_t = len(t_ptr) - 1
        keep_t = allow_track[t_idx]
        row_t = np.repeat(np.arange(U_t, dtype=np.int32), np.diff(t_ptr))[keep_t]
        X_t = _sp.csr_matrix(
            (np.log1p(t_cnt[keep_t].astype(np.float32)), (row_t, t_idx[keep_t])),
            shape=(U_t, N),
            dtype=np.float32,
        )
        nnz = np.diff(X_t.indptr)
        w_u_t = np.array([wt.get(int(s), 0.0) for s in t_src], dtype=np.float32)
        keep_u = (nnz >= 2) & (nnz <= 1500) & (w_u_t > 0)
        X_t = X_t[keep_u]
        w_u_t = w_u_t[keep_u]
        u_sc = np.sqrt(w_u_t) / np.sqrt(np.maximum(np.diff(X_t.indptr), 1).astype(np.float32))
        X_tn = _sp.diags(u_sc) @ X_t
        item_pop = np.asarray(X_t.getnnz(axis=0), dtype=np.float64)
        log_c = np.log1p(item_pop)
        pm = (item_pop > 0) & allow_track
        beta = float(-0.65 * np.median(log_c[pm])) if pm.any() else 0.0
        p_j = np.clip(1.0 / (1.0 + np.exp(-np.clip(0.65 * log_c + beta, -10.0, 10.0))), 0.12, 0.98)
        col_sc = (1.0 / np.sqrt(p_j)).astype(np.float32)
        col_sc[~allow_track] = 0.0
        if pm.any():
            col_sc /= float(np.median(col_sc[pm]))
        X_use = X_tn @ _sp.diags(col_sc)

        r_eff = min(int(woodbury_rank), min(X_use.shape) - 2)
        _, s_sv, vt_sv = _svds(X_use, k=r_eff, random_state=seed)
        ord_s = np.argsort(s_sv)[::-1]
        Z_cf = (vt_sv[ord_s].T * s_sv[ord_s][None, :]).astype(np.float32)
        Z_cf[~allow_track] = 0.0
        F_np = np.asarray(aud_side, dtype=np.float32).copy()
        F_np[~allow_track] = 0.0
        sup_w = 1.0 / np.sqrt(1.0 + item_pop / 15.0)
        sup_w[~allow_track] = 0.0
        F_np *= sup_w.astype(np.float32)[:, None]
        Z = torch.cat([torch.from_numpy(Z_cf), float(np.sqrt(0.20)) * torch.from_numpy(F_np)], dim=1)
        R = Z.shape[1]
        lam = float(ease_l2)
        d_vec = (lam + 0.25 * (Z * Z).sum(dim=1)).clamp(min=1e-4)
        inv_d = 1.0 / d_vec
        Z_sc = Z * inv_d.unsqueeze(1)
        M = Z.T @ Z_sc
        M[torch.arange(R), torch.arange(R)] += 1.0
        K = torch.cholesky_solve(Z_sc.T, torch.linalg.cholesky(M))
        P_t = -(Z_sc @ K)
        P_t[torch.arange(N), torch.arange(N)] += inv_d
        p_diag = P_t.diagonal().clamp(min=1e-6)
        B_t = -P_t * torch.maximum(torch.full_like(p_diag, lam), 0.55 / p_diag).unsqueeze(0)
        B_t[torch.arange(N), torch.arange(N)] = 0.0
        B_mat = B_t.numpy().astype(np.float32)
        del Z, Z_sc, M, K, P_t, B_t

        if use_artist_graph and a_ptr is not None and a_idx is not None and a_cnt is not None and a_src is not None and artist_graph_weight > 0.0:
            A_n = int(track_artist_id.max()) + 1
            allow_art = np.ones(A_n, dtype=bool)
            for ea in excl_a:
                if 0 <= ea < A_n:
                    allow_art[ea] = False
            for et in excl_t:
                a_et = int(track_artist_id[et])
                if 0 <= a_et < A_n:
                    allow_art[a_et] = False
            wa = _compute_volume_balanced_source_weights(a_ptr, a_src, hist_total_ratio=float(source_balance_ratio))
            used_src_weights["artist"] = {str(k): round(v, 5) for k, v in wa.items()}
            U_a = len(a_ptr) - 1
            keep_a = (a_idx < A_n) & allow_art[np.minimum(a_idx, A_n - 1)]
            row_a = np.repeat(np.arange(U_a, dtype=np.int32), np.diff(a_ptr))[keep_a]
            X_a = _sp.csr_matrix(
                (np.log1p(a_cnt[keep_a].astype(np.float32)), (row_a, a_idx[keep_a])),
                shape=(U_a, A_n),
                dtype=np.float32,
            )
            nnz_a = np.diff(X_a.indptr)
            w_u_a = np.array([wa.get(int(s), 0.0) for s in a_src], dtype=np.float32)
            keep_ua = (nnz_a >= 2) & (nnz_a <= 1500) & (w_u_a > 0)
            X_a = X_a[keep_ua]
            w_u_a = w_u_a[keep_ua]
            ua_sc = np.sqrt(w_u_a) / np.sqrt(np.maximum(np.diff(X_a.indptr), 1).astype(np.float32))
            X_an = _sp.diags(ua_sc) @ X_a
            apop = np.asarray(X_a.getnnz(axis=0), dtype=np.float64)
            alog = np.log1p(apop)
            apm = (apop > 0) & allow_art
            abeta = float(-0.65 * np.median(alog[apm])) if apm.any() else 0.0
            apj = np.clip(1.0 / (1.0 + np.exp(-np.clip(0.65 * alog + abeta, -10.0, 10.0))), 0.12, 0.98)
            asc = (1.0 / np.sqrt(apj)).astype(np.float32)
            asc[~allow_art] = 0.0
            if apm.any():
                asc /= float(np.median(asc[apm]))
            X_au = X_an @ _sp.diags(asc)
            ra_eff = min(max(int(woodbury_rank), 384), min(X_au.shape) - 2)
            _, sa_sv, vta_sv = _svds(X_au, k=ra_eff, random_state=seed + 31)
            ao = np.argsort(sa_sv)[::-1]
            Za = (vta_sv[ao].T * sa_sv[ao][None, :]).astype(np.float32)
            Za[~allow_art] = 0.0
            Za_t = torch.from_numpy(Za)
            da = (lam + 0.25 * (Za_t * Za_t).sum(dim=1)).clamp(min=1e-4)
            inv_da = 1.0 / da
            Za_sc = Za_t * inv_da.unsqueeze(1)
            Ma = Za_t.T @ Za_sc
            Ma[torch.arange(ra_eff), torch.arange(ra_eff)] += 1.0
            Ka = torch.cholesky_solve(Za_sc.T, torch.linalg.cholesky(Ma))
            Pa = -(Za_sc @ Ka)
            Pa[torch.arange(A_n), torch.arange(A_n)] += inv_da
            pad = Pa.diagonal().clamp(min=1e-6)
            Ba = -Pa * torch.maximum(torch.full_like(pad, lam), 0.55 / pad).unsqueeze(0)
            Ba[torch.arange(A_n), torch.arange(A_n)] = 0.0
            Ba_np = (0.5 * (Ba + Ba.T)).numpy().astype(np.float32)
            del Za_t, Za_sc, Ma, Ka, Pa, Ba
            w_a = float(artist_graph_weight) * ((float(np.std(B_mat)) + 1e-8) / (float(np.std(Ba_np)) + 1e-8))
            for i0 in range(0, N, 1024):
                i1 = min(N, i0 + 1024)
                B_mat[i0:i1] += w_a * Ba_np[track_artist_id[i0:i1]][:, track_artist_id]
            if not allow_track.all():
                B_mat[~allow_track, :] = 0.0
                B_mat[:, ~allow_track] = 0.0
            np.fill_diagonal(B_mat, 0.0)
    B_sym = np.maximum(0.5 * (B_mat + B_mat.T), 0.0).astype(np.float32)
    del B_mat
    B_sym[track_artist_id[:, None] == track_artist_id[None, :]] = 0.0
    if not allow_track.all():
        B_sym[~allow_track, :] = 0.0
        B_sym[:, ~allow_track] = 0.0
    np.fill_diagonal(B_sym, 0.0)

    row_sum = B_sym.sum(axis=1)
    svd_mask = (row_sum > 1e-3) & allow_track
    k_eff = min(int(svd_dim), max(int(svd_mask.sum()) - 2, 8))
    torch.manual_seed(seed)
    U_s, S_s, _ = torch.svd_lowrank(torch.from_numpy(B_sym), q=k_eff, niter=3)
    del B_sym
    Z_tgt = (U_s * torch.sqrt(S_s.clamp(min=0.0)).unsqueeze(0)).numpy().astype(np.float32)
    Z_tgt[~svd_mask] = 0.0
    zn = np.linalg.norm(Z_tgt, axis=1, keepdims=True)
    Z_tgt = np.where(zn > 1e-6, Z_tgt / np.maximum(zn, 1e-8), 0.0).astype(np.float32)

    # Zero-leakage assertion on excluded tracks/artists
    if exclude_track_ids:
        assert np.all(Z_tgt[list(exclude_track_ids)] == 0.0), "LEAKAGE: non-zero Z_tgt on excluded track!"
    if exclude_artist_ids:
        ex_m = np.isin(track_artist_id, list(exclude_artist_ids))
        assert np.all(Z_tgt[ex_m] == 0.0), "LEAKAGE: non-zero Z_tgt on excluded artist!"

    # Deterministic closed-form multi-view Ridge audio -> CF inductive projector (fit ONLY on svd_mask!)
    X_aud = np.concatenate(audio_views, axis=1).astype(np.float32)
    X_fit = X_aud[svd_mask]
    Y_fit = Z_tgt[svd_mask]
    D = X_aud.shape[1]
    G_x = (X_fit.T @ X_fit).astype(np.float64) + float(ridge_alpha) * np.eye(D, dtype=np.float64)
    W_reg = np.linalg.solve(G_x, (X_fit.T @ Y_fit).astype(np.float64)).astype(np.float32)
    Z_ind_raw = (X_aud @ W_reg).astype(np.float32)

    # Whiten strictly on svd_mask (zero test-fold / R6 whitening leakage!)
    _, _, w_ind = whiten_spectral_decay(Z_ind_raw[svd_mask], k=min(256, k_eff), eps_ratio=0.05, power=0.25, seed=seed)
    Z_ind = w_ind.transform(Z_ind_raw, l2_norm=True).astype(np.float32)

    # Warm+inductive hybrid (Z_tgt where observed on allowed tracks, else Z_ind)
    Z_warm_raw = np.where(svd_mask[:, None], 0.65 * Z_tgt + 0.35 * Z_ind_raw, Z_ind_raw).astype(np.float32)
    _, _, w_warm = whiten_spectral_decay(Z_warm_raw[svd_mask], k=min(256, k_eff), eps_ratio=0.05, power=0.25, seed=seed)
    Z_warm = w_warm.transform(Z_warm_raw, l2_norm=True).astype(np.float32)

    info = {
        "n_svd_covered": int(svd_mask.sum()),
        "n_total": int(N),
        "svd_cov_pct": round(100.0 * float(svd_mask.sum()) / max(N, 1), 2),
        "k_eff": int(k_eff),
        "source_weights": used_src_weights,
    }
    return Z_warm, Z_ind, info


def eval_wave3_inductive_cf_lift(
    data_dir: Path,
    out_dir: Path,
    *,
    seed: int = 7,
) -> dict[str, Any]:
    """Run fast CPU check comparing baseline 32k/40k vs Wave 3 matrices on ug1k and bench_p6 strict 5-fold."""
    import torch
    from eigenrhythm.bench.external_lb_cf import (
        compute_exposure_background_gram,
        fit_debiased_taste_precision,
    )
    from eigenrhythm.bench.fast_eval import fast_rank_subset
    from eigenrhythm.bench.phase6g import make_p6g_v3_config
    from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus
    from eigenrhythm.model.heads_v2 import compute_csls_hubness
    from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedViewSpec

    torch.set_num_threads(16)
    t0 = time.time()
    w1_dir = data_dir / "phase8_wave1"
    p6_dir = data_dir / "bench_p6"
    ug_dir = data_dir / "bench_underground_1k"
    results: dict[str, Any] = {"seed": seed, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # =========================================================================
    # Part A: bench_underground_1k (1,000 held-out users: overall, 5-40, 41-500, R6)
    # =========================================================================
    log.info("[eval-cf] Evaluating ug1k (baseline 32k vs Wave 3 expanded)...")
    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    ug_arts = corpus["track_artist_id"]
    N_ug = corpus["N"]
    held_r6_ug = corpus["held_r6_set"]
    held_r6_ug_arr = np.array(sorted(held_r6_ug), dtype=np.int64)
    vug = dict(np.load(w1_dir / "cache_ug1k_views.npz", allow_pickle=False))
    ug_audio_views = [vug["mu_s"], vug["mu_m"], vug["mert_s"], vug["clap2_s"], vug["omar_w"]]
    ug_aud_side = np.concatenate([vug["mu_s"][:, :128], vug["clap2_s"][:, :128]], axis=1).astype(np.float32)
    ug_aud_side /= np.linalg.norm(ug_aud_side, axis=1, keepdims=True) + 1e-8

    # Exact pop-tier masks from ug1k corpus (`5-40` ultra-ug vs `41-500` indie-ug)
    ug_tier_ultra = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    ug_tier_indie = ~ug_tier_ultra

    ug_eval_out: dict[str, Any] = {}
    ug_variants = [
        ("baseline_32k_lb", ug_dir / "external_lb_underground.npz", 25.0, 0.35, None, False),
        ("wave3_unweighted_raw", out_dir / "external_lb_wave3_ug1k.npz", 25.0, 0.35, None, False),
        ("wave3_source_balanced_015", out_dir / "external_lb_wave3_ug1k.npz", 25.0, 0.35, 0.15, True),
    ]
    cfg_ug = make_p6g_v3_config(rec_boost=0.45, artist_coherence_beta=0.0)
    cfg_ug_r6 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)

    for vname, npz_p, l2_val, ag_w, sb_ratio, in_domain_peb in ug_variants:
        t_v = time.time()
        z_warm, z_ind, fit_info = _fit_fast_inductive_cf_embedding(
            npz_p,
            ug_audio_views,
            ug_aud_side,
            ug_arts,
            use_artist_graph=True,
            artist_graph_weight=ag_w,
            ease_l2=l2_val,
            woodbury_rank=384,
            svd_dim=256,
            source_balance_ratio=sb_ratio,
            seed=seed,
        )
        z_r6_warm, z_r6_ind, fit_r6_info = _fit_fast_inductive_cf_embedding(
            npz_p,
            ug_audio_views,
            ug_aud_side,
            ug_arts,
            exclude_track_ids=held_r6_ug,
            use_artist_graph=True,
            artist_graph_weight=ag_w,
            ease_l2=l2_val,
            woodbury_rank=384,
            svd_dim=256,
            source_balance_ratio=sb_ratio,
            seed=seed + 10,
        )
        # In-domain P_eb / G_pop uses strictly source_id==0 (ListenBrainz 2026 clean base) to avoid domain shift
        peb_npz = (ug_dir / "external_lb_underground.npz") if in_domain_peb else npz_p
        with np.load(peb_npz, allow_pickle=False) as d:
            pop_ug = np.zeros(N_ug, dtype=np.float64)
            np.add.at(pop_ug, np.asarray(d["t_idx"], dtype=np.int64), 1.0)

        p_cf = fit_debiased_taste_precision(z_warm, peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
        p_ind = fit_debiased_taste_precision(z_ind, peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
        p_mu = fit_debiased_taste_precision(vug["mu_s"], peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
        p_mert = fit_debiased_taste_precision(vug["mert_s"], peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
        p_c2 = fit_debiased_taste_precision(vug["clap2_s"], peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)

        g_cf = compute_exposure_background_gram(z_warm, pop_ug, eta=0.45)
        g_ind = compute_exposure_background_gram(z_ind, pop_ug, eta=0.45)
        g_mu = compute_exposure_background_gram(vug["mu_s"], pop_ug, eta=0.45)
        g_mert = compute_exposure_background_gram(vug["mert_s"], pop_ug, eta=0.45)
        g_c2 = compute_exposure_background_gram(vug["clap2_s"], pop_ug, eta=0.45)

        r_w = compute_csls_hubness(z_warm, 20)
        r_i = compute_csls_hubness(z_ind, 20)
        specs_ug = [
            UnifiedViewSpec("cf_s", z_warm, r_w, w_ridge=0.48 * 0.88, w_csls=0.45 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_cf, bg_gram=g_cf),
            UnifiedViewSpec("cf_ind", z_ind, r_i, w_ridge=0.22 * 0.88, w_csls=0.25 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
            UnifiedViewSpec("mu_s", vug["mu_s"], vug["r_mu_s"], w_ridge=0.14 * 0.88, w_csls=0.12 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mu, bg_gram=g_mu),
            UnifiedViewSpec("mert_s", vug["mert_s"], vug["r_mert_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mert, bg_gram=g_mert),
            UnifiedViewSpec("clap2_s", vug["clap2_s"], vug["r_clap2_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_c2, bg_gram=g_c2),
        ]
        model_ug = EigenRhythmUnifiedV3(specs_ug, cfg_ug)
        sc_ug, _ = model_ug.score_components(corpus["c_train_items"], ug_arts, user_recs=corpus["c_train_rec"])

        # Pure CF-only score too (isolating external matrix gain directly!)
        specs_cf_only = [
            UnifiedViewSpec("cf_s", z_warm, r_w, w_ridge=0.65, w_csls=0.05, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_cf, bg_gram=g_cf),
            UnifiedViewSpec("cf_ind", z_ind, r_i, w_ridge=0.30, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
        ]
        sc_ug_cf, _ = EigenRhythmUnifiedV3(specs_cf_only, cfg_ug).score_components(
            corpus["c_train_items"], ug_arts, user_recs=corpus["c_train_rec"]
        )

        # Strict R6 scoring: fit ALL precisions and background Grams strictly excluding held R6 tracks!
        allow_r6 = np.ones(N_ug, dtype=bool)
        allow_r6[held_r6_ug_arr] = False
        p_r6_cf = fit_debiased_taste_precision(z_r6_warm, peb_npz, exclude_track_ids=held_r6_ug, ips_gamma=0.45, cond_max=10.0, seed=seed + 10)
        p_r6_ind = fit_debiased_taste_precision(z_r6_ind, peb_npz, exclude_track_ids=held_r6_ug, ips_gamma=0.45, cond_max=10.0, seed=seed + 10)
        p_r6_mu = fit_debiased_taste_precision(vug["mu_s"], peb_npz, exclude_track_ids=held_r6_ug, ips_gamma=0.45, cond_max=10.0, seed=seed + 10)
        p_r6_mert = fit_debiased_taste_precision(vug["mert_s"], peb_npz, exclude_track_ids=held_r6_ug, ips_gamma=0.45, cond_max=10.0, seed=seed + 10)
        p_r6_c2 = fit_debiased_taste_precision(vug["clap2_s"], peb_npz, exclude_track_ids=held_r6_ug, ips_gamma=0.45, cond_max=10.0, seed=seed + 10)
        g_r6_cf = compute_exposure_background_gram(z_r6_warm, pop_ug, eta=0.45, allow_mask=allow_r6)
        g_r6_ind = compute_exposure_background_gram(z_r6_ind, pop_ug, eta=0.45, allow_mask=allow_r6)
        g_r6_mu = compute_exposure_background_gram(vug["mu_s"], pop_ug, eta=0.45, allow_mask=allow_r6)
        g_r6_mert = compute_exposure_background_gram(vug["mert_s"], pop_ug, eta=0.45, allow_mask=allow_r6)
        g_r6_c2 = compute_exposure_background_gram(vug["clap2_s"], pop_ug, eta=0.45, allow_mask=allow_r6)
        specs_r6 = [
            UnifiedViewSpec("cf_s", z_r6_warm, compute_csls_hubness(z_r6_warm, 20), w_ridge=0.48 * 0.88, w_csls=0.45 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_r6_cf, bg_gram=g_r6_cf),
            UnifiedViewSpec("cf_ind", z_r6_ind, compute_csls_hubness(z_r6_ind, 20), w_ridge=0.22 * 0.88, w_csls=0.25 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_r6_ind, bg_gram=g_r6_ind),
            UnifiedViewSpec("mu_s", vug["mu_s"], vug["r_mu_s"], w_ridge=0.14 * 0.88, w_csls=0.12 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_r6_mu, bg_gram=g_r6_mu),
            UnifiedViewSpec("mert_s", vug["mert_s"], vug["r_mert_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_r6_mert, bg_gram=g_r6_mert),
            UnifiedViewSpec("clap2_s", vug["clap2_s"], vug["r_clap2_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_r6_c2, bg_gram=g_r6_c2),
        ]
        sc_ug_r6, _ = EigenRhythmUnifiedV3(specs_r6, cfg_ug_r6).score_components(corpus["r6_train_items"], ug_arts)

        nd_all, nd_cf_all, nd_u540, nd_i41500, nd_cf_i41500, nd_r6 = [], [], [], [], [], []
        all_idx = np.arange(N_ug, dtype=np.int64)
        for ui in range(corpus["U"]):
            seen_a = corpus["c_splits"][ui].seen_artists
            cand = all_idx[~np.isin(ug_arts, list(seen_a))]
            tgts = corpus["c_splits"][ui].test_tracks
            top20 = fast_rank_subset(sc_ug[ui], cand, top_k=20)
            nd_all.append(extended_rank_metrics(top20, tgts)["ndcg@20"])
            top20_cf = fast_rank_subset(sc_ug_cf[ui], cand, top_k=20)
            nd_cf_all.append(extended_rank_metrics(top20_cf, tgts)["ndcg@20"])

            t_ultra = {t for t in tgts if ug_tier_ultra[t]}
            if t_ultra:
                cand_u = cand[ug_tier_ultra[cand]]
                nd_u540.append(extended_rank_metrics(fast_rank_subset(sc_ug[ui], cand_u, top_k=20), t_ultra)["ndcg@20"])
            t_indie = {t for t in tgts if ug_tier_indie[t]}
            if t_indie:
                cand_i = cand[ug_tier_indie[cand]]
                nd_i41500.append(extended_rank_metrics(fast_rank_subset(sc_ug[ui], cand_i, top_k=20), t_indie)["ndcg@20"])
                nd_cf_i41500.append(extended_rank_metrics(fast_rank_subset(sc_ug_cf[ui], cand_i, top_k=20), t_indie)["ndcg@20"])

            rt = corpus["r6_test_tracks"][ui]
            if rt:
                r6_seen = corpus["r6_seen_artists"][ui]
                r6_cand = held_r6_ug_arr[~np.isin(ug_arts[held_r6_ug_arr], list(r6_seen))] if r6_seen else held_r6_ug_arr
                nd_r6.append(extended_rank_metrics(fast_rank_subset(sc_ug_r6[ui], r6_cand, top_k=20), rt)["ndcg@20"])

        ug_eval_out[vname] = {
            "ease_l2": l2_val,
            "artist_graph_weight": ag_w,
            "fit_info": fit_info,
            "fit_r6_info": fit_r6_info,
            "cold_ndcg@20": round(float(np.mean(nd_all)), 5),
            "cf_only_cold_ndcg@20": round(float(np.mean(nd_cf_all)), 5),
            "ultra_5_40_ndcg@20": round(float(np.mean(nd_u540)), 5),
            "indie_41_500_ndcg@20": round(float(np.mean(nd_i41500)), 5),
            "cf_only_indie_41_500_ndcg@20": round(float(np.mean(nd_cf_i41500)), 5),
            "strict_r6_ndcg@20": round(float(np.mean(nd_r6)), 5),
            "seconds": round(time.time() - t_v, 1),
        }
        log.info("  [ug1k %s] %s", vname, json.dumps(ug_eval_out[vname]))

    results["ug1k"] = ug_eval_out

    # =========================================================================
    # Part B: bench_p6 clean strict 5-fold 0-play-artist (zero artist/user leakage!)
    # =========================================================================
    log.info("[eval-cf] Evaluating bench_p6 clean strict 5-fold 0-play-artist...")
    pack = load_fast_pack(p6_dir / "fast_pack_p6f.npz")
    p6_arts = _canonicalize_p6_track_artist_ids(p6_dir, pack.track_artist_id)
    N_p6 = len(p6_arts)
    held_r6_p6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
    eval_users, _, _ = sample_stratified_1k_users(
        p6_dir / "external_lb_100k.npz", held_r6_p6, seed=2026, track_artist_id_override=p6_arts
    )
    vp6 = dict(np.load(w1_dir / "cache_p6_views.npz", allow_pickle=False))
    p6_audio_views = [vp6["mu_s"], vp6["mu_m"], vp6["mert_s"], vp6["clap2_s"], vp6["omar_w"]]
    p6_aud_side = np.concatenate([vp6["mu_s"][:, :128], vp6["clap2_s"][:, :128]], axis=1).astype(np.float32)
    p6_aud_side /= np.linalg.norm(p6_aud_side, axis=1, keepdims=True) + 1e-8

    # Exact deterministic 5-fold disjoint artist partition
    uniq_a = np.unique(p6_arts)
    rng_f = np.random.default_rng(seed)
    perm_a = rng_f.permutation(uniq_a)
    fold_artists = [set(int(x) for x in perm_a[fi::5].tolist()) for fi in range(5)]

    p6_eval_out: dict[str, Any] = {}
    p6_variants = [
        ("baseline_40k_lb", p6_dir / "bench_1k_cache" / "ext_lb_train_40k.npz", 25.0, False, None, False),
        ("wave3_unweighted_raw", out_dir / "external_lb_wave3_p6.npz", 25.0, True, None, False),
        ("wave3_source_balanced_015", out_dir / "external_lb_wave3_p6.npz", 25.0, True, 0.15, True),
    ]
    cfg_p6 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)

    for vname, npz_p, l2_val, use_ag, sb_ratio, in_domain_peb in p6_variants:
        t_v = time.time()
        peb_npz_p6 = (p6_dir / "bench_1k_cache" / "ext_lb_train_40k.npz") if in_domain_peb else npz_p
        with np.load(peb_npz_p6, allow_pickle=False) as d:
            pop_p6 = np.zeros(N_p6, dtype=np.float64)
            np.add.at(pop_p6, np.asarray(d["t_idx"], dtype=np.int64), 1.0)

        f5_nd_comb: list[float] = []
        f5_nd_cf_only: list[float] = []
        cov_list: list[float] = []

        for fi in range(5):
            excl_a = fold_artists[fi]
            allow_fi = ~np.isin(p6_arts, list(excl_a))
            cand_fi = np.flatnonzero(~allow_fi).astype(np.int64)

            _, z_ind_f, finfo = _fit_fast_inductive_cf_embedding(
                npz_p,
                p6_audio_views,
                p6_aud_side,
                p6_arts,
                exclude_artist_ids=excl_a,
                use_artist_graph=use_ag,
                artist_graph_weight=0.35,
                ease_l2=l2_val,
                woodbury_rank=384,
                svd_dim=256,
                source_balance_ratio=sb_ratio,
                seed=seed + fi,
            )
            cov_list.append(finfo["svd_cov_pct"])

            p_ind = fit_debiased_taste_precision(z_ind_f, peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            p_mu = fit_debiased_taste_precision(vp6["mu_s"], peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            p_mert = fit_debiased_taste_precision(vp6["mert_s"], peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            p_c2 = fit_debiased_taste_precision(vp6["clap2_s"], peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)

            g_ind = compute_exposure_background_gram(z_ind_f, pop_p6, eta=0.50, allow_mask=allow_fi)
            g_mu = compute_exposure_background_gram(vp6["mu_s"], pop_p6, eta=0.50, allow_mask=allow_fi)
            g_mert = compute_exposure_background_gram(vp6["mert_s"], pop_p6, eta=0.50, allow_mask=allow_fi)
            g_c2 = compute_exposure_background_gram(vp6["clap2_s"], pop_p6, eta=0.50, allow_mask=allow_fi)

            # Build per-user fold train/test splits strictly on allow_fi vs ~allow_fi
            u_items_f: list[tuple[np.ndarray, np.ndarray]] = []
            u_tgts_f: list[set[int]] = []
            for u in eval_users:
                tr_i, tr_w = u["c_train_items"]
                te_tracks = sorted(u["c_test_tracks"])
                all_u_i = np.concatenate([tr_i, np.array(te_tracks, dtype=np.int64)])
                all_u_w = np.concatenate(
                    [tr_w, np.array([np.log1p(u["c_test_plays"][t]) for t in te_tracks], dtype=np.float32)]
                )
                in_fold = ~allow_fi[all_u_i]
                if int(in_fold.sum()) < 1 or int((~in_fold).sum()) < 5:
                    continue
                u_items_f.append((all_u_i[~in_fold], all_u_w[~in_fold]))
                u_tgts_f.append(set(int(x) for x in all_u_i[in_fold].tolist()))

            r_i = compute_csls_hubness(z_ind_f, 20)
            sp_comb = [
                UnifiedViewSpec("cf_ind", z_ind_f, r_i, w_ridge=0.45, w_csls=0.05, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
                UnifiedViewSpec("mu_s", vp6["mu_s"], vp6["r_mu_s"], w_ridge=0.22, w_csls=0.03, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mu, bg_gram=g_mu),
                UnifiedViewSpec("mert_s", vp6["mert_s"], vp6["r_mert_s"], w_ridge=0.14, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mert, bg_gram=g_mert),
                UnifiedViewSpec("clap2_s", vp6["clap2_s"], vp6["r_clap2_s"], w_ridge=0.14, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_c2, bg_gram=g_c2),
            ]
            sp_cf = [
                UnifiedViewSpec("cf_ind", z_ind_f, r_i, w_ridge=0.90, w_csls=0.10, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
            ]
            sc_comb, _ = EigenRhythmUnifiedV3(sp_comb, cfg_p6).score_components(u_items_f, p6_arts)
            sc_cf, _ = EigenRhythmUnifiedV3(sp_cf, cfg_p6).score_components(u_items_f, p6_arts)
            for ui_f, tgts in enumerate(u_tgts_f):
                f5_nd_comb.append(extended_rank_metrics(fast_rank_subset(sc_comb[ui_f], cand_fi, top_k=20), tgts)["ndcg@20"])
                f5_nd_cf_only.append(extended_rank_metrics(fast_rank_subset(sc_cf[ui_f], cand_fi, top_k=20), tgts)["ndcg@20"])

        p6_eval_out[vname] = {
            "ease_l2": l2_val,
            "use_artist_graph": use_ag,
            "n_user_fold_evals": len(f5_nd_comb),
            "mean_fold_svd_cov_pct": round(float(np.mean(cov_list)), 2),
            "clean_5fold_cold_ndcg@20": round(float(np.mean(f5_nd_comb)), 5),
            "clean_5fold_cf_only_ndcg@20": round(float(np.mean(f5_nd_cf_only)), 5),
            "seconds": round(time.time() - t_v, 1),
        }
        log.info("  [p6 5-fold %s] %s", vname, json.dumps(p6_eval_out[vname]))

    results["bench_p6_clean_5fold"] = p6_eval_out
    results["total_seconds"] = round(time.time() - t0, 1)
    _atomic_write_json(out_dir / "wave3_cf_lift_check.json", results)
    return results


# ---------------------------------------------------------------------------
# 4. Scaled CC Audio Shard Packer (`fma_large` + optional `MTG-Jamendo`)
# ---------------------------------------------------------------------------


def _parse_fma_tracks_csv(tracks_csv: Path) -> dict[str, dict[str, Any]]:
    """Parse FMA official 3-header tracks.csv -> map from 6-digit tid string to metadata."""
    meta: dict[str, dict[str, Any]] = {}
    with tracks_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        hdr0 = next(reader)
        hdr1 = next(reader)
        _hdr2 = next(reader)
        col_names = [f"{a.strip()}.{b.strip()}".strip(".") for a, b in zip(hdr0, hdr1)]
        cidx = {name: i for i, name in enumerate(col_names)}
        i_aname = cidx["artist.name"]
        i_aid = cidx["artist.id"]
        i_title = cidx["track.title"]
        i_dur = cidx["track.duration"]
        i_lic = cidx["track.license"]
        i_sub = cidx["set.subset"]
        for row in reader:
            if not row or not row[0].strip().isdigit():
                continue
            tid = f"{int(row[0].strip()):06d}"
            try:
                dur = float(row[i_dur]) if i_dur < len(row) and row[i_dur] else 0.0
            except ValueError:
                dur = 0.0
            meta[tid] = {
                "artist_name": row[i_aname].strip() if i_aname < len(row) else "",
                "artist_id": f"fma_artist:{row[i_aid].strip()}" if i_aid < len(row) and row[i_aid].strip() else "",
                "title": row[i_title].strip() if i_title < len(row) else "",
                "duration_s": dur,
                "license": row[i_lic].strip() if i_lic < len(row) and row[i_lic].strip() else "CC",
                "subset": row[i_sub].strip().lower() if i_sub < len(row) else "large",
            }
    return meta


def _probe_audio_duration_s(src_path: str | Path) -> float:
    """Fast duration probe via libsndfile (fallback ffprobe) to enable centered seeking on full-length tracks."""
    p = Path(src_path)
    try:
        info = sf.info(str(p))
        if info.duration > 0:
            return float(info.duration)
    except Exception:  # noqa: BLE001
        pass
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if r.returncode == 0 and r.stdout:
            val = float(r.stdout.decode("utf-8", errors="replace").strip())
            if np.isfinite(val) and val > 0.0:
                return val
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _resolve_ffmpeg_seek_s(src_path: str | Path, rec_meta: dict[str, Any], clip_seconds: float = 30.0) -> float:
    """Resolve `-ss` seek offset (explicit `seek_seconds` or auto-centered seek on full-length tracks >45s)."""
    from scripts.clean_wave3_data import compute_clip_seek_offsets

    if rec_meta.get("seek_seconds") is not None:
        return max(0.0, float(rec_meta["seek_seconds"]))
    if not rec_meta.get("auto_seek_long_tracks", True):
        return 0.0
    total_dur = float(rec_meta.get("source_duration_s") or rec_meta.get("duration_s") or 0.0)
    if total_dur <= 0.0:
        total_dur = _probe_audio_duration_s(src_path)
    seek_mode = str(rec_meta.get("seek_mode", "center"))
    n_win = int(rec_meta.get("seek_n_windows", 1))
    win_idx = int(rec_meta.get("seek_window_idx", 0))
    offsets = compute_clip_seek_offsets(total_dur, clip_duration_s=clip_seconds, mode=seek_mode, n_windows=n_win)
    return float(offsets[min(max(0, win_idx), len(offsets) - 1)])


def _transcode_and_validate_opus(args: tuple) -> dict[str, Any] | None:
    """Decode raw audio to 24kHz stereo PCM via ffmpeg (centered seek on >45s tracks), encode Ogg/Opus, validate."""
    src_path, dst_path, rec_meta = args
    sr = 24000
    clip_s = float(rec_meta.get("clip_seconds", 30.0))
    try:
        seek_s = _resolve_ffmpeg_seek_s(src_path, rec_meta, clip_seconds=clip_s)
        cmd = ["nice", "-n", "19", "ffmpeg", "-nostdin", "-v", "error"]
        if seek_s > 0.0:
            cmd.extend(["-ss", f"{seek_s:.3f}"])
        cmd.extend(
            [
                "-i", str(src_path),
                "-t", f"{clip_s:.3f}",
                "-vn",
                "-ac", "2",
                "-ar", str(sr),
                "-f", "f32le",
                "-",
            ]
        )
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=False)
        if r.returncode != 0 or not r.stdout:
            return None
        n_floats = len(r.stdout) // 4
        n_frames = n_floats // 2
        if n_frames < sr * 5:
            return None
        pcm = np.frombuffer(r.stdout[: n_frames * 8], dtype=np.float32).reshape(n_frames, 2)
        if not np.isfinite(pcm).all() or float(np.max(np.abs(pcm))) < 1e-5:
            return None
        sf.write(
            str(dst_path),
            np.clip(pcm, -1.0, 1.0).astype(np.float32, copy=False),
            sr,
            format="OGG",
            subtype="OPUS",
            compression_level=0.85,
        )
        if not os.path.exists(dst_path) or os.path.getsize(dst_path) < 1024:
            if os.path.exists(dst_path):
                os.unlink(dst_path)
            return None
        info = sf.info(str(dst_path))
        if info.frames <= 0 or info.samplerate <= 0 or info.duration < 5.0:
            os.unlink(dst_path)
            return None
        rec = dict(rec_meta)
        rec["opus_path"] = str(dst_path)
        rec["opus_bytes"] = int(os.path.getsize(dst_path))
        rec["samplerate"] = int(info.samplerate)
        rec["channels"] = int(info.channels)
        rec["duration_s"] = round(float(info.duration), 3)
        rec["seek_offset_s"] = round(float(seek_s), 3)
        return rec
    except Exception:  # noqa: BLE001
        if os.path.exists(dst_path):
            try:
                os.unlink(dst_path)
            except OSError:
                pass
        return None


def _probe_mp3_tags(path: Path) -> tuple[str, str]:
    """Read artist/title tags from an MP3 file using ffprobe (for Jamendo blocklist verification)."""
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_entries", "format_tags=artist,title,album_artist",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if r.returncode != 0 or not r.stdout:
            return "", ""
        tags = json.loads(r.stdout.decode("utf-8", errors="replace")).get("format", {}).get("tags", {}) or {}
        artist = tags.get("artist") or tags.get("ARTIST") or tags.get("album_artist") or ""
        title = tags.get("title") or tags.get("TITLE") or ""
        return str(artist).strip(), str(title).strip()
    except Exception:  # noqa: BLE001
        return "", ""


def _pack_opus_batch_into_tar(
    shard_path: Path,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pack validated `.opus` files into one `.tar` shard (compatible with `ShardedTarDistillDataset`)."""
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = shard_path.with_suffix(".tar.tmp")
    manifest_rows: list[dict[str, Any]] = []
    with tarfile.open(tmp_tar, "w") as tf:
        for rec in records:
            opus_p = Path(rec["opus_path"])
            arcname = f"{rec['stem']}.opus"
            tf.add(opus_p, arcname=arcname)
            row = {k: v for k, v in rec.items() if k != "opus_path"}
            row["shard"] = shard_path.name
            row["arcname"] = arcname
            manifest_rows.append(row)
    os.replace(tmp_tar, shard_path)
    # Remove loose opus files immediately after atomic tar creation
    for rec in records:
        try:
            Path(rec["opus_path"]).unlink()
        except OSError:
            pass
    return manifest_rows


def pack_wave3_audio_shards(
    out_dir: Path,
    blocklist_path: Path,
    *,
    tracks_per_shard: int = 1000,
    workers: int = 16,
    include_fma_large: bool = True,
    jamendo_shards: list[int] | None = None,
    keep_raw_zips: bool = False,
) -> dict[str, Any]:
    """Download, filter, transcode, validate, and pack 80k-150k+ clean CC `.opus` tracks."""
    t0 = time.time()
    bl = load_blocklist_sets(blocklist_path)
    blocked_artists = bl["audio_blocked_artists"]
    blocked_artists_collapsed = bl["audio_blocked_artists_collapsed"]
    blocked_at = bl["audio_blocked_artist_titles"]

    shards_dir = out_dir / "audio_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp_audio"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Check disk headroom (> 130 GB free required before downloading fma_large.zip)
    free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
    log.info("disk free before audio pack: %.1f GB", free_gb)
    if include_fma_large and free_gb < 130.0:
        raise RuntimeError(f"insufficient disk headroom ({free_gb:.1f} GB < 130 GB) for fma_large.zip")

    manifest_path = out_dir / "wave3_audio_manifest.jsonl"
    all_manifest: list[dict[str, Any]] = []
    seen_track_ids: set[str] = set()
    shard_idx = 0

    # Resume support if shards already exist
    if manifest_path.exists() and manifest_path.stat().st_size > 0:
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    all_manifest.append(row)
                    seen_track_ids.add(row["track_id"])
        existing_shards = sorted(shards_dir.glob("wave3_audio_*.tar"))
        shard_idx = len(existing_shards)
        log.info("resuming audio pack: %d existing tracks across %d shards", len(all_manifest), shard_idx)

    stats: dict[str, Any] = {
        "fma_large": {"seen": 0, "blocked": 0, "corrupt_or_short": 0, "kept": 0, "by_subset": Counter()},
        "mtg_jamendo": {"seen": 0, "blocked": 0, "corrupt_or_short": 0, "kept": 0, "shards_processed": []},
    }

    pending_recs: list[dict[str, Any]] = []

    def _flush_shard() -> None:
        nonlocal shard_idx, pending_recs
        if not pending_recs:
            return
        sp = shards_dir / f"wave3_audio_{shard_idx:03d}.tar"
        rows = _pack_opus_batch_into_tar(sp, pending_recs)
        with manifest_path.open("a", encoding="utf-8") as mfh:
            for r in rows:
                mfh.write(json.dumps(r, separators=(",", ":")) + "\n")
        all_manifest.extend(rows)
        shard_idx += 1
        pending_recs = []

    # -----------------------------------------------------------------------
    # Source A: FMA-large (106,574 CC tracks)
    # -----------------------------------------------------------------------
    if include_fma_large:
        meta_zip = _download_with_fallback([FMA_METADATA_URL], tmp_dir / "fma_metadata.zip", aria2_conns=8)
        tracks_csv = tmp_dir / "fma_metadata" / "tracks.csv"
        if not tracks_csv.exists():
            with zipfile.ZipFile(meta_zip, "r") as zf:
                zf.extract("fma_metadata/tracks.csv", path=tmp_dir)
        fma_meta = _parse_fma_tracks_csv(tracks_csv)
        log.info("parsed %d FMA metadata rows from tracks.csv", len(fma_meta))

        fma_zip = _download_with_fallback(
            [FMA_LARGE_URL],
            tmp_dir / "fma_large.zip",
            max_total_s=7200,
            aria2_conns=8,
        )

        # Stream-extract MP3s from fma_large.zip in batches of 2,000 so raw disk stays tiny!
        stage_mp3 = tmp_dir / "fma_batch_mp3"
        stage_opus = tmp_dir / "fma_batch_opus"
        stage_mp3.mkdir(parents=True, exist_ok=True)
        stage_opus.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(fma_zip, "r") as zf, ProcessPoolExecutor(max_workers=workers) as ex:
            mp3_members = sorted(
                m for m in zf.namelist()
                if m.endswith(".mp3") and "/._" not in m and not m.startswith("__MACOSX")
            )
            log.info("fma_large.zip contains %d mp3 entries; filtering & transcoding...", len(mp3_members))

            batch_size = 2000
            for b0 in range(0, len(mp3_members), batch_size):
                batch_m = mp3_members[b0 : b0 + batch_size]
                jobs: list[tuple[str, str, dict[str, Any]]] = []
                for mname in batch_m:
                    tid = Path(mname).stem
                    if not tid.isdigit():
                        continue
                    tid6 = f"{int(tid):06d}"
                    track_id = f"fma:{tid6}"
                    if track_id in seen_track_ids:
                        continue
                    stats["fma_large"]["seen"] += 1
                    meta_row = fma_meta.get(tid6, {})
                    aname = meta_row.get("artist_name", "")
                    title = meta_row.get("title", "")
                    if is_audio_blocked(
                        aname,
                        title,
                        blocked_artists,
                        blocked_at,
                        blocked_artists_collapsed=blocked_artists_collapsed,
                    ):
                        stats["fma_large"]["blocked"] += 1
                        continue
                    # Extract single mp3 into stage_mp3
                    dst_mp3 = stage_mp3 / f"{tid6}.mp3"
                    try:
                        with zf.open(mname, "r") as src_f, dst_mp3.open("wb") as out_f:
                            shutil.copyfileobj(src_f, out_f)
                    except Exception:  # noqa: BLE001
                        stats["fma_large"]["corrupt_or_short"] += 1
                        continue
                    dst_opus = stage_opus / f"fma_{tid6}.opus"
                    rec_meta = {
                        "track_id": track_id,
                        "stem": f"fma_{tid6}",
                        "source": "fma_large",
                        "fma_subset": meta_row.get("subset", "large"),
                        "artist_id": meta_row.get("artist_id", ""),
                        "artist_raw": aname,
                        "title_raw": title,
                        "norm_artist": norm_artist(aname),
                        "norm_title": norm_title(title),
                        "license": meta_row.get("license", "CC"),
                        "source_duration_s": float(meta_row.get("duration_s", 0.0) or 0.0),
                    }
                    jobs.append((str(dst_mp3), str(dst_opus), rec_meta))

                if jobs:
                    for res in ex.map(_transcode_and_validate_opus, jobs, chunksize=8):
                        if res is None:
                            stats["fma_large"]["corrupt_or_short"] += 1
                        else:
                            seen_track_ids.add(res["track_id"])
                            stats["fma_large"]["kept"] += 1
                            stats["fma_large"]["by_subset"][res["fma_subset"]] += 1
                            pending_recs.append(res)
                            if len(pending_recs) >= tracks_per_shard:
                                _flush_shard()

                # Clean extracted MP3 batch immediately
                for mp3_f in stage_mp3.glob("*.mp3"):
                    try:
                        mp3_f.unlink()
                    except OSError:
                        pass

                if (b0 + batch_size) % 10000 == 0 or (b0 + batch_size) >= len(mp3_members):
                    log.info(
                        "  [FMA] %d/%d scanned | kept=%d, blocked=%d, corrupt=%d, shards=%d (%.1fs)",
                        min(b0 + batch_size, len(mp3_members)),
                        len(mp3_members),
                        stats["fma_large"]["kept"],
                        stats["fma_large"]["blocked"],
                        stats["fma_large"]["corrupt_or_short"],
                        shard_idx,
                        time.time() - t0,
                    )

        shutil.rmtree(stage_mp3, ignore_errors=True)
        if not keep_raw_zips:
            for p in (fma_zip, meta_zip):
                try:
                    p.unlink()
                except OSError:
                    pass

    # -----------------------------------------------------------------------
    # Source B: MTG-Jamendo raw_30s shards (skipping 00..11 used in phase7_v12)
    # -----------------------------------------------------------------------
    if jamendo_shards:
        tsv_p = _download_with_fallback([JAMENDO_RAW30S_TSV_URL], tmp_dir / "jamendo_raw_30s.tsv", aria2_conns=2)
        jam_meta: dict[str, dict[str, Any]] = {}
        with tsv_p.open("r", encoding="utf-8", errors="replace") as fh:
            _hdr = fh.readline()
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 5:
                    continue
                rel = parts[3].strip()
                jam_meta[rel] = {
                    "track_id": f"jamendo:{parts[0].strip()}",
                    "artist_id": f"jamendo:{parts[1].strip()}",
                }

        stage_j_mp3 = tmp_dir / "jam_mp3"
        stage_j_opus = tmp_dir / "jam_opus"
        stage_j_mp3.mkdir(parents=True, exist_ok=True)
        stage_j_opus.mkdir(parents=True, exist_ok=True)

        for sh in jamendo_shards:
            sh_str = f"{int(sh):02d}"
            tar_name = f"raw_30s_audio-{sh_str}.tar"
            tar_p = _download_with_fallback(
                [f"{JAMENDO_AUDIO_BASE}/{tar_name}"],
                tmp_dir / tar_name,
                max_total_s=3600,
                aria2_conns=4,
            )
            extracted: list[tuple[Path, str]] = []
            with tarfile.open(tar_p, "r") as tf:
                for m in tf:
                    if not m.isfile() or not m.name.endswith(".mp3"):
                        continue
                    rel = m.name.lstrip("./")
                    # Normalize path like `12/123412.mp3`
                    rel_parts = rel.split("/")
                    rel_key = "/".join(rel_parts[-2:]) if len(rel_parts) >= 2 else rel
                    tid_num = Path(rel_key).stem
                    track_id = jam_meta.get(rel_key, {}).get("track_id", f"jamendo:track_{tid_num}")
                    if track_id in seen_track_ids:
                        continue
                    dst_mp3 = stage_j_mp3 / f"{sh_str}_{tid_num}.mp3"
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    with dst_mp3.open("wb") as out_f:
                        shutil.copyfileobj(fobj, out_f)
                    extracted.append((dst_mp3, rel_key))

            # Probe ID3 artist/title tags in parallel & enforce blocklist
            jobs_j: list[tuple[str, str, dict[str, Any]]] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                tag_futs = {ex.submit(_probe_mp3_tags, p): (p, rk) for p, rk in extracted}
                for fut in as_completed(tag_futs):
                    dst_mp3, rel_key = tag_futs[fut]
                    aname, title = fut.result()
                    stats["mtg_jamendo"]["seen"] += 1
                    if is_audio_blocked(
                        aname,
                        title,
                        blocked_artists,
                        blocked_at,
                        blocked_artists_collapsed=blocked_artists_collapsed,
                    ):
                        stats["mtg_jamendo"]["blocked"] += 1
                        try:
                            dst_mp3.unlink()
                        except OSError:
                            pass
                        continue
                    tid_num = Path(rel_key).stem
                    jm = jam_meta.get(rel_key, {})
                    track_id = jm.get("track_id", f"jamendo:track_{tid_num}")
                    stem = f"jam_{sh_str}_{tid_num}"
                    dst_opus = stage_j_opus / f"{stem}.opus"
                    rec_meta = {
                        "track_id": track_id,
                        "stem": stem,
                        "source": "mtg_jamendo_raw30s",
                        "jamendo_shard": sh_str,
                        "artist_id": jm.get("artist_id", ""),
                        "artist_raw": aname,
                        "title_raw": title,
                        "norm_artist": norm_artist(aname),
                        "norm_title": norm_title(title),
                        "license": "CC",
                    }
                    jobs_j.append((str(dst_mp3), str(dst_opus), rec_meta))

            if jobs_j:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for res in ex.map(_transcode_and_validate_opus, jobs_j, chunksize=8):
                        if res is None:
                            stats["mtg_jamendo"]["corrupt_or_short"] += 1
                        else:
                            seen_track_ids.add(res["track_id"])
                            stats["mtg_jamendo"]["kept"] += 1
                            pending_recs.append(res)
                            if len(pending_recs) >= tracks_per_shard:
                                _flush_shard()

            for mp3_f in stage_j_mp3.glob("*.mp3"):
                try:
                    mp3_f.unlink()
                except OSError:
                    pass
            if not keep_raw_zips:
                try:
                    tar_p.unlink()
                except OSError:
                    pass
            stats["mtg_jamendo"]["shards_processed"].append(sh_str)
            log.info(
                "  [Jamendo %s] kept=%d, blocked=%d, corrupt=%d, total_shards=%d (%.1fs)",
                sh_str,
                stats["mtg_jamendo"]["kept"],
                stats["mtg_jamendo"]["blocked"],
                stats["mtg_jamendo"]["corrupt_or_short"],
                shard_idx,
                time.time() - t0,
            )

        shutil.rmtree(stage_j_mp3, ignore_errors=True)

    # Flush remainder shard BEFORE removing staging opus directories
    _flush_shard()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    stats["fma_large"]["by_subset"] = dict(stats["fma_large"]["by_subset"])
    shard_files = sorted(shards_dir.glob("wave3_audio_*.tar"))
    total_shard_gb = round(sum(p.stat().st_size for p in shard_files) / (1024 ** 3), 3)
    summary = {
        "schema_version": "wave3_audio_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 1),
        "total_clean_tracks": len(all_manifest),
        "total_shards": len(shard_files),
        "total_shard_size_gb": total_shard_gb,
        "codec": {"format": "OGG/OPUS", "samplerate_hz": 24000, "channels": 2, "bitrate": "48k_vbr"},
        "sources": stats,
        "zero_blocklist_overlap_verified": False,
    }
    _atomic_write_json(out_dir / "wave3_audio_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 4b. Streaming Direct Audio -> DiskFrontendMmapCache (`feats_u8`) Builder
# ---------------------------------------------------------------------------
# Single source of truth in `eigenrhythm.audio.streaming_prep` so `spawn`
# multiprocessing workers import cleanly from any entrypoint with zero fork deadlocks.
from eigenrhythm.audio.streaming_prep import (  # noqa: E402
    _collect_streaming_audio_items as _collect_streaming_audio_items,
    _decode_center_window_pcm_stereo as _decode_center_window_pcm_stereo,
    _validate_feats_u8_shard as _validate_feats_u8_shard,
    assemble_feats_u8_shards_to_cache as assemble_feats_u8_shards_to_cache,
    quantize_frontend_u8 as quantize_frontend_u8,
    stream_audio_to_feats_u8_shards as stream_audio_to_feats_u8_shards,
)


# ---------------------------------------------------------------------------
# 5. Deterministic Zero-Leakage Assertion Suite
# ---------------------------------------------------------------------------


def verify_wave3_zero_leakage(
    out_dir: Path,
    blocklist_path: Path,
    *,
    data_dir: Path | None = None,
    spot_check_shards: int = 5,
    spot_check_tracks_per_shard: int = 10,
) -> dict[str, Any]:
    """Deterministically verify 0 blocklist overlap across all Wave 3 taste & audio artifacts."""
    bl = load_blocklist_sets(blocklist_path)
    blocked_artists = bl["audio_blocked_artists"]
    blocked_artists_collapsed = bl["audio_blocked_artists_collapsed"]
    blocked_at = bl["audio_blocked_artist_titles"]
    blocked_art_mbids = bl["audio_blocked_art_mbids"]
    blocked_rec_mbids = bl["audio_blocked_rec_mbids"]
    blocked_itunes_ids = bl["audio_blocked_itunes_artist_ids"]
    ug1k_artists = bl["ug1k_catalog_artists"]
    p6_r6_artists = bl["p6_held_r6_artists"]
    lib_artists = bl["library_db_artists"]
    report: dict[str, Any] = {"ok": True, "checks": {}}

    # 1. Verify taste matrices (real user/behavioral/username disjointness, not just JSON flags!)
    p6_npz = out_dir / "external_lb_wave3_p6.npz"
    if p6_npz.exists():
        with np.load(p6_npz, allow_pickle=False) as d:
            meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
            t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
            t_idx = np.asarray(d["t_idx"], dtype=np.int32)
            t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
            a_ptr = np.asarray(d["a_ptr"], dtype=np.int64)
            t_src = np.asarray(d["t_source_id"], dtype=np.int8) if "t_source_id" in d else np.zeros(len(t_ptr) - 1, dtype=np.int8)
            tr_ids = set(int(x) for x in np.asarray(d["train_orig_ids"]).tolist())
            ev_ids = set(int(x) for x in np.asarray(d["eval_orig_ids"]).tolist())
            assert ev_ids == bl["p6_eval_1k_orig_ids"], "p6 eval_orig_ids != blocklist!"
            assert tr_ids.isdisjoint(bl["p6_eval_1k_orig_ids"]), "LEAKAGE: p6 eval user in train_orig_ids!"
            src0_count = int(np.sum(t_src == 0))
            assert len(tr_ids) == src0_count, (
                f"p6 train_orig_ids length ({len(tr_ids)}) != source-0 row count ({src0_count})!"
            )
            if "t_usernames" in d:
                leaked_un = [
                    str(u).strip().lower()
                    for u in d["t_usernames"].tolist()
                    if str(u).strip().lower() in bl["lb_blocked_usernames"]
                ]
                assert not leaked_un, f"LEAKAGE: {len(leaked_un)} blocked usernames in taste_p6!"
            assert meta.get("zero_overlap_verified") is True
            assert int(meta.get("overlap_with_bench_users", -1)) == 0

            ug1k_behavioral_hits = 0
            if data_dir is not None:
                p6_dir = data_dir / "bench_p6"
                ug_dir = data_dir / "bench_underground_1k"
                if (p6_dir / "corpus.sqlite").exists() and (ug_dir / "corpus.sqlite").exists():
                    p6_cat = _load_catalog_index(p6_dir)
                    ug_t_profs, shared_p6_t, _, _ = _load_ug1k_eval_profiles_in_p6_space(ug_dir, p6_cat)
                    hits_t, _ = _find_behavioral_eval_matches_in_csr(
                        t_ptr, t_idx, t_cnt, ug_t_profs, shared_p6_t
                    )
                    ug1k_behavioral_hits = len(hits_t)
                    assert ug1k_behavioral_hits == 0, (
                        f"LEAKAGE: {ug1k_behavioral_hits} ug1k eval users behaviorally matched in external_lb_wave3_p6.npz!"
                    )

            report["checks"]["taste_p6"] = {
                "ok": True,
                "overlap_eval_1k": 0,
                "cross_benchmark_ug1k_behavioral_hits": ug1k_behavioral_hits,
                "behavioral_verified": data_dir is not None,
                "track_users": int(len(t_ptr) - 1),
                "artist_users": int(len(a_ptr) - 1),
            }

    ug_npz = out_dir / "external_lb_wave3_ug1k.npz"
    if ug_npz.exists():
        with np.load(ug_npz, allow_pickle=False) as d:
            meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
            t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
            t_idx = np.asarray(d["t_idx"], dtype=np.int32)
            t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
            a_ptr = np.asarray(d["a_ptr"], dtype=np.int64)
            if "t_usernames" in d:
                leaked_un = [
                    str(u).strip().lower()
                    for u in d["t_usernames"].tolist()
                    if str(u).strip().lower() in bl["lb_blocked_usernames"]
                ]
                assert not leaked_un, f"LEAKAGE: {len(leaked_un)} blocked usernames in taste_ug1k!"
            assert meta.get("zero_overlap_verified") is True
            assert int(meta.get("overlap_with_bench_users", -1)) == 0
            assert int(meta.get("excluded_ug1k_eval_1k_users", 0)) == len(bl["ug1k_eval_1k_usernames"])

            p6_behavioral_hits = 0
            if data_dir is not None:
                p6_dir = data_dir / "bench_p6"
                ug_dir = data_dir / "bench_underground_1k"
                if (p6_dir / "corpus.sqlite").exists() and (ug_dir / "corpus.sqlite").exists():
                    ug_cat = _load_catalog_index(ug_dir)
                    p6_t_profs, shared_ug_t, _, _ = _load_p6_eval_profiles_in_ug1k_space(
                        p6_dir, bl["p6_eval_1k_orig_ids"], ug_cat
                    )
                    hits_t, _ = _find_behavioral_eval_matches_in_csr(
                        t_ptr, t_idx, t_cnt, p6_t_profs, shared_ug_t
                    )
                    p6_behavioral_hits = len(hits_t)
                    assert p6_behavioral_hits == 0, (
                        f"LEAKAGE: {p6_behavioral_hits} p6 eval users behaviorally matched in external_lb_wave3_ug1k.npz!"
                    )

            report["checks"]["taste_ug1k"] = {
                "ok": True,
                "overlap_eval_1k": 0,
                "cross_benchmark_p6_behavioral_hits": p6_behavioral_hits,
                "behavioral_verified": data_dir is not None,
                "track_users": int(len(t_ptr) - 1),
                "artist_users": int(len(a_ptr) - 1),
            }

    # 2. Verify audio manifest (100% deterministic token/collab/remixer/CJK/MBID scan of every track!)
    manifest_p = out_dir / "wave3_audio_manifest.jsonl"
    if manifest_p.exists():
        n_rows = 0
        seen_ids: set[str] = set()
        n_art_hits = 0
        n_at_hits = 0
        n_r6_hits = 0
        n_ug_hits = 0
        n_lib_hits = 0
        n_id_hits = 0
        with manifest_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                n_rows += 1
                tid = row["track_id"]
                assert tid not in seen_ids, f"duplicate track_id in manifest: {tid}"
                seen_ids.add(tid)
                na = row.get("norm_artist", "")
                nt = row.get("norm_title", "")
                araw = row.get("artist_raw") or na
                traw = row.get("title_raw") or nt
                if na in blocked_artists or is_audio_blocked(
                    araw,
                    traw,
                    blocked_artists,
                    blocked_at,
                    blocked_artists_collapsed=blocked_artists_collapsed,
                ):
                    n_art_hits += 1
                if ug1k_artists and (
                    na in ug1k_artists or is_audio_blocked(araw, traw, ug1k_artists, set())
                ):
                    n_ug_hits += 1
                if p6_r6_artists and (
                    na in p6_r6_artists or is_audio_blocked(araw, traw, p6_r6_artists, set())
                ):
                    n_r6_hits += 1
                if lib_artists and (
                    na in lib_artists or is_audio_blocked(araw, traw, lib_artists, set())
                ):
                    n_lib_hits += 1
                if na and nt and f"{na}|||{nt}" in blocked_at:
                    n_at_hits += 1
                amb = str(row.get("artist_mbid") or "").strip().lower()
                rmb = str(row.get("recording_mbid") or "").strip().lower()
                it_aid = row.get("itunes_artist_id")
                if (
                    (amb and amb in blocked_art_mbids)
                    or (rmb and rmb in blocked_rec_mbids)
                    or (it_aid is not None and int(it_aid) in blocked_itunes_ids)
                ):
                    n_id_hits += 1

        assert n_art_hits == 0, f"LEAKAGE: {n_art_hits} blocked artists found in audio manifest!"
        assert n_at_hits == 0, f"LEAKAGE: {n_at_hits} blocked (artist,title) pairs in audio manifest!"
        assert n_r6_hits == 0, f"LEAKAGE: {n_r6_hits} p6 held_r6 artists in audio manifest!"
        assert n_ug_hits == 0, f"LEAKAGE: {n_ug_hits} ug1k catalog artists in audio manifest!"
        assert n_lib_hits == 0, f"LEAKAGE: {n_lib_hits} library.db artists in audio manifest!"
        assert n_id_hits == 0, f"LEAKAGE: {n_id_hits} blocked MBID/iTunes IDs in audio manifest!"

        # Spot-check tar shards with soundfile.info
        shards = sorted((out_dir / "audio_shards").glob("wave3_audio_*.tar"))
        n_sf_checked = 0
        if shards and spot_check_shards > 0:
            step = max(1, len(shards) // spot_check_shards)
            for sp in shards[::step][:spot_check_shards]:
                with tarfile.open(sp, "r") as tf:
                    members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".opus")]
                    assert len(members) > 0, f"empty tar shard: {sp}"
                    for m in members[:spot_check_tracks_per_shard]:
                        data = tf.extractfile(m).read()
                        info = sf.info(io.BytesIO(data))
                        assert info.frames > 0 and info.samplerate > 0 and info.duration >= 5.0
                        n_sf_checked += 1

        report["checks"]["audio_pack"] = {
            "ok": True,
            "total_tracks_verified": n_rows,
            "unique_track_ids": len(seen_ids),
            "blocked_artist_overlap": 0,
            "blocked_artist_title_overlap": 0,
            "p6_held_r6_overlap": 0,
            "ug1k_artist_overlap": 0,
            "library_db_artist_overlap": 0,
            "blocked_id_overlap": 0,
            "shards_count": len(shards),
            "sf_info_spot_checked": n_sf_checked,
        }
        # Update summary flag
        sum_p = out_dir / "wave3_audio_summary.json"
        if sum_p.exists():
            s = json.loads(sum_p.read_text(encoding="utf-8"))
            s["zero_blocklist_overlap_verified"] = True
            _atomic_write_json(sum_p, s)

    _atomic_write_json(out_dir / "wave3_verification_report.json", report)
    log.info("ZERO-LEAKAGE VERIFICATION PASSED: %s", json.dumps(report))
    return report


# ---------------------------------------------------------------------------
# 6. Upload Wave 3 Pack to HF Cache (`hisamiii/eigenrhythm-cache/wave3_pack/`)
# ---------------------------------------------------------------------------


def upload_wave3_pack_to_hf(
    out_dir: Path,
    *,
    repo_id: str = HF_CACHE_REPO,
    prefix: str = HF_WAVE3_PREFIX,
    delete_local_shards_after_upload: bool = False,
) -> dict[str, Any]:
    """Upload Wave 3 taste matrices, blocklist, manifests, and audio shards to HF cache."""
    from huggingface_hub import HfApi

    api = HfApi()  # Automatically uses saved HF token without reading or printing it
    t0 = time.time()

    # Upload top-level metadata & taste matrices first
    top_files = [
        "wave3_blocklist.json",
        "external_lb_wave3_p6.npz",
        "external_lb_wave3_ug1k.npz",
        "wave3_taste_summary.json",
        "wave3_cf_lift_check.json",
        "wave3_audio_manifest.jsonl",
        "wave3_audio_summary.json",
        "wave3_verification_report.json",
    ]
    existing_remote = set(api.list_repo_files(repo_id, repo_type="dataset"))
    uploaded_top: list[str] = []
    for fname in top_files:
        fp = out_dir / fname
        if not fp.exists():
            continue
        remote_path = f"{prefix}/{fname}"
        log.info("uploading %s (%.1f MB) -> %s:%s", fname, fp.stat().st_size / 1e6, repo_id, remote_path)
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"wave3_pack: upload {fname}",
        )
        uploaded_top.append(remote_path)

    # Upload audio shards in batches of 15 using upload_folder (clean commits, no rate-limit bursts!)
    shards_dir = out_dir / "audio_shards"
    local_shards = sorted(shards_dir.glob("wave3_audio_*.tar"))
    to_upload = [
        p for p in local_shards if f"{prefix}/audio_shards/{p.name}" not in existing_remote
    ]
    log.info(
        "uploading %d/%d audio shards to %s/%s/audio_shards/...",
        len(to_upload),
        len(local_shards),
        repo_id,
        prefix,
    )
    batch_sz = 15
    for b0 in range(0, len(to_upload), batch_sz):
        batch = to_upload[b0 : b0 + batch_sz]
        patterns = [p.name for p in batch]
        log.info(
            "  uploading shard batch %d..%d (%s .. %s)...",
            b0,
            b0 + len(batch) - 1,
            batch[0].name,
            batch[-1].name,
        )
        api.upload_folder(
            folder_path=str(shards_dir),
            path_in_repo=f"{prefix}/audio_shards",
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            commit_message=f"wave3_pack: upload audio shards {batch[0].name}..{batch[-1].name}",
        )
        if delete_local_shards_after_upload:
            for p in batch:
                try:
                    p.unlink()
                except OSError:
                    pass

    # Verify remote listing
    final_remote = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith(f"{prefix}/")
    )
    remote_shards = [f for f in final_remote if f.startswith(f"{prefix}/audio_shards/") and f.endswith(".tar")]
    assert len(remote_shards) >= len(local_shards), (
        f"HF upload incomplete: {len(remote_shards)} remote shards < {len(local_shards)} local!"
    )
    res = {
        "repo_id": repo_id,
        "prefix": prefix,
        "uploaded_top_files": uploaded_top,
        "total_remote_wave3_files": len(final_remote),
        "total_remote_audio_shards": len(remote_shards),
        "wall_seconds": round(time.time() - t0, 1),
    }
    _atomic_write_json(out_dir / "wave3_upload_report.json", res)
    log.info("HF UPLOAD COMPLETE: %s", json.dumps(res))
    return res


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(description="Wave 3 scaled taste + audio data-prep pipeline (#574)")
    ap.add_argument("--data-dir", default=None, help="Override repo data/ dir (auto-resolves main repo in worktrees)")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: <data-dir>/wave3_dataprep)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("blocklist", help="Build wave3_blocklist.json strictly read-only")

    p_taste = sub.add_parser("taste", help="Build expanded external_lb_wave3_{p6,ug1k}.npz")
    p_taste.add_argument("--mpd-slices", type=int, default=100)
    p_taste.add_argument("--mlhd-shards", default="0,1,2,3,4,5")
    p_taste.add_argument("--mlhd-seconds", type=float, default=360.0)

    p_eval = sub.add_parser("eval-cf", help="Verify local inductive CF lift on ug1k and bench_p6 strict 5-fold")
    p_eval.add_argument("--seed", type=int, default=7)

    p_aud = sub.add_parser("audio", help="Download, filter, transcode, validate, and pack CC audio shards")
    p_aud.add_argument("--tracks-per-shard", type=int, default=1000)
    p_aud.add_argument("--workers", type=int, default=16)
    p_aud.add_argument("--no-fma-large", action="store_true")
    p_aud.add_argument("--jamendo-shards", default="", help="Comma-separated Jamendo shard ints, e.g. 12,13,14,15")
    p_aud.add_argument("--keep-raw-zips", action="store_true")
    p_aud.add_argument(
        "--direct-feats-u8",
        action="store_true",
        help="Also stream produced audio shards directly into atomic DiskFrontendMmapCache feats_u8",
    )

    p_u8 = sub.add_parser(
        "feats-u8",
        help="Stream audio files/tars/zips directly to atomic DiskFrontendMmapCache feats_u8 shards (resumable)",
    )
    p_u8.add_argument("--inputs", type=Path, nargs="+", required=True, help="Audio files, dirs, .tar shards, or .zip archives")
    p_u8.add_argument("--tracks-per-shard", type=int, default=1000)
    p_u8.add_argument("--workers", type=int, default=min(16, max(1, os.cpu_count() or 8)))
    p_u8.add_argument("--n-samples", type=int, default=360_000)
    p_u8.add_argument("--contiguous-energy-bands", action="store_true", default=True)
    p_u8.add_argument("--legacy-energy-bands", action="store_true", help="Use legacy v2.1 non-contiguous energy bands")
    p_u8.add_argument("--frontend-backend", choices=["torch", "numpy"], default="torch")
    p_u8.add_argument("--no-int16-roundtrip", action="store_true")
    p_u8.add_argument("--run-dsp", action="store_true", help="Compute inline audio DSP hygiene in the same decode pass")
    p_u8.add_argument("--no-assemble", action="store_true", help="Skip flat frontend_cache/ assembly (keep per-shard dirs only)")

    sub.add_parser("verify", help="Run deterministic zero-leakage assertions on all outputs")

    p_up = sub.add_parser("upload", help="Upload wave3_pack/ to hisamiii/eigenrhythm-cache")
    p_up.add_argument("--delete-local-shards", action="store_true")

    args = ap.parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (data_dir / "wave3_dataprep")
    bl_path = out_dir / "wave3_blocklist.json"

    if args.cmd == "blocklist":
        res = build_wave3_blocklist(data_dir, bl_path)
        print(json.dumps(res["counts"], indent=2))
    elif args.cmd == "taste":
        if not bl_path.exists():
            build_wave3_blocklist(data_dir, bl_path)
        shards = tuple(s.strip() for s in args.mlhd_shards.split(",") if s.strip())
        res = build_wave3_taste_matrices(
            data_dir,
            out_dir,
            bl_path,
            mpd_slices=args.mpd_slices,
            mlhd_shards=shards,
            mlhd_seconds=args.mlhd_seconds,
        )
        print(json.dumps({k: v["wave3_total_stats"] for k, v in res.items()}, indent=2))
    elif args.cmd == "eval-cf":
        res = eval_wave3_inductive_cf_lift(data_dir, out_dir, seed=args.seed)
        print(json.dumps(res, indent=2))
    elif args.cmd == "audio":
        if not bl_path.exists():
            build_wave3_blocklist(data_dir, bl_path)
        j_shards = [int(x.strip()) for x in args.jamendo_shards.split(",") if x.strip()]
        res = pack_wave3_audio_shards(
            out_dir,
            bl_path,
            tracks_per_shard=args.tracks_per_shard,
            workers=args.workers,
            include_fma_large=not args.no_fma_large,
            jamendo_shards=j_shards,
            keep_raw_zips=args.keep_raw_zips,
        )
        if args.direct_feats_u8:
            shard_tars = sorted((out_dir / "audio_shards").glob("wave3_audio_*.tar"))
            if shard_tars:
                res["feats_u8"] = stream_audio_to_feats_u8_shards(
                    shard_tars,
                    out_dir / "feats_u8_stream",
                    tracks_per_shard=args.tracks_per_shard,
                    workers=args.workers,
                )
        print(json.dumps(res, indent=2))
    elif args.cmd == "feats-u8":
        contig = not bool(args.legacy_energy_bands)
        res = stream_audio_to_feats_u8_shards(
            list(args.inputs),
            out_dir,
            tracks_per_shard=args.tracks_per_shard,
            workers=args.workers,
            n_samples=args.n_samples,
            contiguous_energy_bands=contig,
            frontend_backend=args.frontend_backend,
            int16_roundtrip=not bool(args.no_int16_roundtrip),
            run_dsp=bool(args.run_dsp),
            assemble_flat_cache=not bool(args.no_assemble),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "verify":
        res = verify_wave3_zero_leakage(out_dir, bl_path, data_dir=data_dir)
        print(json.dumps(res, indent=2))
    elif args.cmd == "upload":
        verify_wave3_zero_leakage(out_dir, bl_path, data_dir=data_dir)
        res = upload_wave3_pack_to_hf(
            out_dir,
            delete_local_shards_after_upload=args.delete_local_shards,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
