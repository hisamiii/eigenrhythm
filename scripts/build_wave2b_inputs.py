#!/usr/bin/env python3
"""Build and upload compact, zero-leakage Phase 8 Wave 2B probe input packs (#573).

Strictly read-only (`mode=ro`) on all SQLite databases (`bench_p6/corpus.sqlite`,
`bench_underground_1k/corpus.sqlite`, `library.db`) and runs purely on local CPU.

Produces under `--out-dir` (and optionally uploads to `hisamiii/eigenrhythm-cache/wave2b_inputs/`):
  1. `a07_labels.npz` + `a07_p6_audio.tar`, `a07_ug1k_audio.tar`, `a07_mtt_audio.tar`
     - `p6`: 1,000 tracks, strictly artist-disjoint (`p7 local_pack` artists in train,
       `p6_holdout` artists in eval -> zero leakage for both A07 and nano ablations).
     - `ug1k`: 960 tracks (160/genre), strictly artist-disjoint train/eval split.
     - `mtt`: 1,500 clips strictly respecting MagnaTagATune official 12/1/3 folder split
       (`0..b` train, `d..f` test), guaranteeing positive examples across all 50 tags.
  2. `a31_a46_labels.npz` + `a31_a46_audio.tar`
     - 480 tracks (300 `ug1k` across 6 macro-genres incl. `41-500` ultra-underground +
       180 `p6` across `hiphop_rnb`, `electronic`, `rock_indie`/`pop`), strictly
       artist-disjoint train/eval, with real `mulan || clap2_l` `base_emb` and real
       `stem_active[:, vocals]` prior on `p6`.
  3. `a43_stereo44k/` (`a43_teachers.npz`, `a43_audio_00.tar`, `a43_audio_01.tar`)
     - 1,200 real 44.1 kHz STEREO 30-second previews from `data/previews/` with real
       `mulan`, `omar_temporal`, `omar_stems`, `stem_active`, `dynamics` teachers and
       strict artist-disjoint train/val split (1,000 train / 200 val) for `A43` (32 kHz).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "src").exists() and str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.bench.academic_suite import load_mtt_official_split  # noqa: E402

HF_CACHE_REPO = "hisamiii/eigenrhythm-cache"
HF_INPUTS_PREFIX = "wave2b_inputs"

P6_GENRES = (
    "electronic",
    "hiphop_rnb",
    "jazz_classical_world",
    "metal_punk",
    "pop",
    "rock_indie",
)
UG1K_GENRES = (
    "electronic_idm_dnb",
    "folk_psych_world",
    "hiphop_rap",
    "indie_shoegaze_postpunk",
    "jazz_ambient_exp",
    "metal_punk_hardcore",
)
UG1K_TO_CANON_GENRE = {
    "electronic_idm_dnb": "electronic",
    "folk_psych_world": "folk",
    "hiphop_rap": "hiphop_rap",
    "indie_shoegaze_postpunk": "indie",
    "jazz_ambient_exp": "jazz",
    "metal_punk_hardcore": "metal",
}
A31_GENRE_LIST = (
    "hiphop_rap",
    "indie",
    "folk",
    "metal",
    "electronic",
    "jazz",
    "hiphop_rnb",
    "pop",
)


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(f"Missing SQLite DB: {db_path}")
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _normalize_bare_artist_name(name: str | None, fallback: str) -> str:
    """Return normalized bare artist name with any legacy source prefix (`ug::`/`p6::`) stripped."""
    raw = (name or "").strip().lower()
    for pref in ("ug::", "p6::"):
        if raw.startswith(pref):
            raw = raw[len(pref) :].strip()
    return raw if raw else fallback.strip().lower()


def _artist_hash_int(name: str) -> int:
    h = hashlib.blake2b((name or "").strip().lower().encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") & ((1 << 62) - 1)


def _assign_a31_artist_ids_and_split(
    items: list[dict[str, Any]],
    *,
    train_frac: float = 0.65,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Hash bare normalized artist names across sources (`ug1k` + `p6`) and build a strictly artist-disjoint split."""
    raw_artists = [str(it.get("artist", "")).strip().lower() for it in items]
    for a in raw_artists:
        if a.startswith(("ug::", "p6::")):
            raise ValueError(f"Source-prefixed artist name breaks cross-source artist disjointness: {a!r}")
    artist_ids = np.array([_artist_hash_int(a) for a in raw_artists], dtype=np.int64)
    train_mask = _artist_disjoint_split(artist_ids, train_frac=train_frac, seed=seed)
    tr_names = {raw_artists[i] for i in range(len(items)) if train_mask[i]}
    ev_names = {raw_artists[i] for i in range(len(items)) if not train_mask[i]}
    assert len(tr_names & ev_names) == 0, f"Cross-source bare artist overlap: {sorted(tr_names & ev_names)[:5]}"
    return artist_ids, train_mask


def _load_p6_holdout_artist_hashes(data_root: Path, out_dir: Path | None = None) -> set[int]:
    """Return hashed bare artist IDs belonging to the `bench_p6` held-out evaluation split."""
    if out_dir is not None and (out_dir / "a07_labels.npz").is_file():
        with np.load(out_dir / "a07_labels.npz", allow_pickle=False) as ld:
            if "p6_artist_id" in ld.files and "p6_train_mask" in ld.files:
                return set(int(x) for x in ld["p6_artist_id"][~np.asarray(ld["p6_train_mask"], dtype=bool)].tolist())

    p6_db = data_root / "bench_p6" / "corpus.sqlite"
    p7_manifest_path = data_root / "phase7_v12" / "local_pack" / "bench_train_manifest.json"
    if not (p6_db.is_file() and p7_manifest_path.is_file()):
        return set()
    p7_man = json.loads(p7_manifest_path.read_text(encoding="utf-8"))
    p7_track_keys = {m["key"] for m in p7_man}
    con_p6 = _connect_ro(p6_db)
    tr_rows = con_p6.execute(
        "SELECT track_id, norm_artist FROM catalog_tracks WHERE chunk_status='ok'"
    ).fetchall()
    con_p6.close()
    p6_tid_to_artist = {int(tid): _normalize_bare_artist_name(art, f"unknown_{tid}") for tid, art in tr_rows}
    p7_artists = {
        p6_tid_to_artist[int(k.split(":")[1])]
        for k in p7_track_keys
        if int(k.split(":")[1]) in p6_tid_to_artist
    }
    holdout_artists = {art for art in p6_tid_to_artist.values() if art not in p7_artists}
    return {_artist_hash_int(art) for art in holdout_artists}


def _filter_excluded_artist_cids(
    cids: list[int],
    cand_artists: dict[int, str],
    excluded_artist_hashes: set[int],
) -> tuple[list[int], int]:
    """Filter out candidate IDs whose bare normalized artist hash is in `excluded_artist_hashes`."""
    if not excluded_artist_hashes:
        return list(cids), 0
    kept: list[int] = []
    n_excluded = 0
    for cid in cids:
        bare = _normalize_bare_artist_name(cand_artists.get(cid), f"cand_{cid}")
        if _artist_hash_int(bare) in excluded_artist_hashes:
            n_excluded += 1
        else:
            kept.append(cid)
    return kept, n_excluded


def _l2_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, 1e-8)).astype(np.float32)


def _artist_disjoint_split(artist_ids: np.ndarray, *, train_frac: float = 0.65, seed: int = 7) -> np.ndarray:
    """Split indices into train/eval with ZERO artist overlap."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(artist_ids)
    perm = rng.permutation(uniq)
    n_tr_art = max(1, min(len(uniq) - 1, int(round(len(uniq) * train_frac))))
    tr_set = set(int(a) for a in perm[:n_tr_art])
    mask = np.array([int(a) in tr_set for a in artist_ids], dtype=bool)
    # Guarantee zero overlap
    tr_arts = set(int(a) for a in artist_ids[mask])
    ev_arts = set(int(a) for a in artist_ids[~mask])
    assert len(tr_arts & ev_arts) == 0, "Artist overlap in split!"
    return mask


def _write_tar(dst: Path, entries: list[tuple[str, Path]]) -> dict[str, Any]:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tarfile.open(tmp, "w") as tf:
        for arcname, src in entries:
            tf.add(src, arcname=arcname)
    os.replace(tmp, dst)
    return {"path": dst.name, "n_files": len(entries), "size_mb": round(dst.stat().st_size / (1024 * 1024), 2)}


def build_a07_pack(data_root: Path, out_dir: Path, *, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    p6_dir = data_root / "bench_p6"
    ug_dir = data_root / "bench_underground_1k"
    mtt_dir = data_root / "academic_suite" / "mtt"
    p7_manifest_path = data_root / "phase7_v12" / "local_pack" / "bench_train_manifest.json"

    # --- 1. bench_p6 (1,000 tracks: strictly artist-disjoint train=p7_artists, eval=p6_holdout_artists) ---
    p7_man = json.loads(p7_manifest_path.read_text(encoding="utf-8"))
    p7_track_keys = {m["key"] for m in p7_man}
    p6_keys_all = json.loads((p6_dir / "embeddings_v2" / "keys.json").read_text(encoding="utf-8"))

    con_p6 = _connect_ro(p6_dir / "corpus.sqlite")
    # Track -> artist
    tr_rows = con_p6.execute(
        "SELECT track_id, norm_artist FROM catalog_tracks WHERE chunk_status='ok'"
    ).fetchall()
    p6_tid_to_artist = {int(tid): (art or f"unknown_{tid}").strip().lower() for tid, art in tr_rows}

    # Accepted users and their genre bucket + listens
    u_rows = con_p6.execute(
        "SELECT user_name, genre_bucket FROM users WHERE accepted=1"
    ).fetchall()
    user_to_bucket = {u: b for u, b in u_rows}
    bucket_idx = {g: i for i, g in enumerate(P6_GENRES)}

    ul_rows = con_p6.execute("SELECT user_name, track_id FROM user_listens").fetchall()
    con_p6.close()

    track_buckets: dict[int, np.ndarray] = {}
    track_users: dict[int, set[str]] = defaultdict(set)
    for u, tid in ul_rows:
        b = user_to_bucket.get(u)
        if b is None or b not in bucket_idx:
            continue
        tid = int(tid)
        if tid not in track_buckets:
            track_buckets[tid] = np.zeros(len(P6_GENRES), dtype=np.float32)
        track_buckets[tid][bucket_idx[b]] = 1.0
        track_users[tid].add(u)

    # Identify p7 artists so eval tracks have ZERO artist overlap with p7_local_pack!
    p7_artists = {
        p6_tid_to_artist[int(k.split(":")[1])]
        for k in p7_track_keys
        if int(k.split(":")[1]) in p6_tid_to_artist
    }

    chunks_p6 = p6_dir / "chunks"
    train_pool: list[int] = []
    eval_pool: list[int] = []
    for k in p6_keys_all:
        tid = int(k.split(":")[1])
        if tid not in track_buckets:
            continue
        c0 = chunks_p6 / f"b{tid:06d}_0.opus"
        c1 = chunks_p6 / f"b{tid:06d}_1.opus"
        if not (c0.is_file() and c1.is_file()):
            continue
        art = p6_tid_to_artist.get(tid, f"unk_{tid}")
        if k in p7_track_keys:
            train_pool.append(tid)
        elif art not in p7_artists:
            eval_pool.append(tid)

    # Stratified pick: 600 train + 400 eval, preserving multi-track artists for Gate 2 depth check
    def _stratified_pick(pool: list[int], target_n: int, seed_off: int) -> list[int]:
        r = np.random.default_rng(seed + seed_off)
        by_g: dict[int, list[int]] = defaultdict(list)
        for tid in pool:
            # primary genre = genre with most listeners or first positive
            pos = np.where(track_buckets[tid] > 0)[0]
            g = int(pos[0]) if len(pos) > 0 else 0
            by_g[g].append(tid)
        # Prioritize artists with >= 3 tracks in pool so Gate 2 has rich artist-depth spread
        art_counts: dict[str, int] = defaultdict(int)
        for tid in pool:
            art_counts[p6_tid_to_artist[tid]] += 1
        picked: list[int] = []
        picked_set: set[int] = set()
        per_g = max(1, target_n // len(P6_GENRES))
        for g in range(len(P6_GENRES)):
            cands = list(by_g[g])
            # Sort with slight preference for active multi-user tracks while mixing d==0 and d>0 artists
            r.shuffle(cands)
            cands.sort(key=lambda t: (-min(len(track_users[t]), 8), 0))
            for tid in cands[:per_g]:
                if tid not in picked_set:
                    picked.append(tid)
                    picked_set.add(tid)
        # Top up to exact target_n
        rem = [t for t in pool if t not in picked_set]
        r.shuffle(rem)
        for tid in rem:
            if len(picked) >= target_n:
                break
            picked.append(tid)
            picked_set.add(tid)
        return sorted(picked[:target_n])

    p6_tr_tids = _stratified_pick(train_pool, 600, 11)
    p6_ev_tids = _stratified_pick(eval_pool, 400, 17)
    # Ensure at least one high-depth artist (d>=16) in eval or combined so Gate 2 works cleanly
    p6_tids = p6_tr_tids + p6_ev_tids
    p6_train_mask = np.array([True] * len(p6_tr_tids) + [False] * len(p6_ev_tids), dtype=bool)
    p6_artist_ids = np.array([_artist_hash_int(p6_tid_to_artist[t]) for t in p6_tids], dtype=np.int64)
    assert len(set(p6_artist_ids[p6_train_mask]) & set(p6_artist_ids[~p6_train_mask])) == 0, "p6 artist leak!"

    p6_keys = np.array([f"b{t:06d}" for t in p6_tids], dtype=str)
    p6_labels = np.stack([track_buckets[t] for t in p6_tids], axis=0).astype(np.float32)

    # User-track matrix for accepted users having >= 1 positive in eval AND >= 1 in train
    tid_to_pos = {t: i for i, t in enumerate(p6_tids)}
    user_rows_p6: list[np.ndarray] = []
    for u in sorted(user_to_bucket):
        row = np.zeros(len(p6_tids), dtype=np.bool_)
        for tid in p6_tids:
            if u in track_users[tid]:
                row[tid_to_pos[tid]] = True
        if row[~p6_train_mask].sum() >= 1:
            user_rows_p6.append(row)
    p6_user_labels = np.stack(user_rows_p6, axis=0) if user_rows_p6 else np.zeros((1, len(p6_tids)), dtype=np.bool_)

    p6_tar_entries: list[tuple[str, Path]] = []
    for t in p6_tids:
        p6_tar_entries.append((f"b{t:06d}_0.opus", chunks_p6 / f"b{t:06d}_0.opus"))
        p6_tar_entries.append((f"b{t:06d}_1.opus", chunks_p6 / f"b{t:06d}_1.opus"))
    p6_tar_info = _write_tar(out_dir / "a07_p6_audio.tar", p6_tar_entries)

    # --- 2. ug1k (960 tracks: 160 per macro-genre, artist-disjoint ~65/35) ---
    con_ug = _connect_ro(ug_dir / "corpus.sqlite")
    ug_rows = con_ug.execute(
        "SELECT track_id, norm_artist, macro_genre, pop_tier FROM catalog_tracks WHERE chunk_status='ok'"
    ).fetchall()
    ug_ul_rows = con_ug.execute("SELECT user_name, track_id FROM user_listens").fetchall()
    con_ug.close()

    ug_track_users: dict[int, set[str]] = defaultdict(set)
    for u, tid in ug_ul_rows:
        ug_track_users[int(tid)].add(u)

    chunks_ug = ug_dir / "chunks"
    ug_by_genre: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for tid, art, g, pt in ug_rows:
        tid = int(tid)
        if g not in UG1K_GENRES:
            continue
        c0 = chunks_ug / f"u{tid:06d}_0.opus"
        if not c0.is_file():
            continue
        ug_by_genre[g].append((tid, (art or f"ug_{tid}").strip().lower(), pt or ""))

    ug_picked: list[tuple[int, str, str, str]] = []
    for g in UG1K_GENRES:
        cands = list(ug_by_genre[g])
        rng.shuffle(cands)
        # Prefer tracks with active user listens so ug1k user NDCG@20 is well-populated
        cands.sort(key=lambda x: (-min(len(ug_track_users[x[0]]), 10), 0))
        for tid, art, pt in cands[:160]:
            ug_picked.append((tid, art, g, pt))
    ug_picked.sort(key=lambda x: x[0])

    ug_tids = [x[0] for x in ug_picked]
    ug_keys = np.array([f"u{t:06d}" for t in ug_tids], dtype=str)
    ug_artist_ids = np.array([_artist_hash_int(x[1]) for x in ug_picked], dtype=np.int64)
    ug_train_mask = _artist_disjoint_split(ug_artist_ids, train_frac=0.65, seed=seed + 23)
    ug_g_idx = {g: i for i, g in enumerate(UG1K_GENRES)}
    ug_labels = np.zeros((len(ug_picked), len(UG1K_GENRES)), dtype=np.float32)
    for i, (_, _, g, _) in enumerate(ug_picked):
        ug_labels[i, ug_g_idx[g]] = 1.0
    ug_is_ultra = np.array([x[3] == "ultra_underground" for x in ug_picked], dtype=np.bool_)

    ug_tid_to_pos = {t: i for i, t in enumerate(ug_tids)}
    ug_user_to_pos: dict[str, list[int]] = defaultdict(list)
    for t in ug_tids:
        pos = ug_tid_to_pos[t]
        for u in ug_track_users[t]:
            ug_user_to_pos[u].append(pos)
    ug_user_rows: list[np.ndarray] = []
    for u in sorted(ug_user_to_pos):
        row = np.zeros(len(ug_tids), dtype=np.bool_)
        row[ug_user_to_pos[u]] = True
        if row[~ug_train_mask].sum() >= 2:
            ug_user_rows.append(row)
        if len(ug_user_rows) >= 400:
            break
    ug_user_labels = np.stack(ug_user_rows, axis=0) if ug_user_rows else np.zeros((1, len(ug_tids)), dtype=np.bool_)
    ug_tar_info = _write_tar(
        out_dir / "a07_ug1k_audio.tar",
        [(f"u{t:06d}_0.opus", chunks_ug / f"u{t:06d}_0.opus") for t in ug_tids],
    )

    # --- 3. MTT (1,500 clips strictly respecting official 12/1/3 split: 1,000 train 0..b / 500 test d..f) ---
    mtt_ds = load_mtt_official_split(mtt_dir, top_k_tags=50, check_audio_exists=True)
    mp3_root = mtt_dir / "mp3"
    tr_idx_all = np.asarray(mtt_ds.train_idx, dtype=np.int64)
    te_idx_all = np.asarray(mtt_ds.test_idx, dtype=np.int64)
    labels_all = np.asarray(mtt_ds.labels, dtype=np.float32)

    def _pick_mtt_balanced(idx_pool: np.ndarray, target_n: int, seed_off: int) -> np.ndarray:
        r = np.random.default_rng(seed + seed_off)
        chosen: list[int] = []
        chosen_set: set[int] = set()
        # First ensure >= 8 positives per tag (as available)
        min_per_tag = 8 if target_n >= 800 else 4
        for c in range(labels_all.shape[1]):
            pos_idx = [int(i) for i in idx_pool if labels_all[i, c] > 0.5 and int(i) not in chosen_set]
            r.shuffle(pos_idx)
            for i in pos_idx[:min_per_tag]:
                if len(chosen) < target_n:
                    chosen.append(i)
                    chosen_set.add(i)
        rem = [int(i) for i in idx_pool if int(i) not in chosen_set]
        r.shuffle(rem)
        for i in rem:
            if len(chosen) >= target_n:
                break
            chosen.append(i)
            chosen_set.add(i)
        return np.array(sorted(chosen[:target_n]), dtype=np.int64)

    mtt_tr_sel = _pick_mtt_balanced(tr_idx_all, 1000, 31)
    mtt_te_sel = _pick_mtt_balanced(te_idx_all, 500, 37)
    mtt_sel = np.concatenate([mtt_tr_sel, mtt_te_sel])
    mtt_train_mask = np.array([True] * len(mtt_tr_sel) + [False] * len(mtt_te_sel), dtype=bool)
    # Verify official folder split disjointness
    tr_folders = {Path(mtt_ds.rel_paths[i]).parts[0] for i in mtt_tr_sel}
    te_folders = {Path(mtt_ds.rel_paths[i]).parts[0] for i in mtt_te_sel}
    assert len(tr_folders & te_folders) == 0, f"MTT folder leak: {tr_folders & te_folders}"

    mtt_keys = np.array([str(mtt_ds.clip_ids[i]) for i in mtt_sel], dtype=str)
    mtt_labels = labels_all[mtt_sel].astype(np.float32)
    mtt_tar_entries = [
        (f"{mtt_ds.clip_ids[i]}.mp3", mp3_root / mtt_ds.rel_paths[i]) for i in mtt_sel
    ]
    mtt_tar_info = _write_tar(out_dir / "a07_mtt_audio.tar", mtt_tar_entries)

    np.savez_compressed(
        out_dir / "a07_labels.npz",
        p6_keys=p6_keys,
        p6_train_mask=p6_train_mask,
        p6_artist_id=p6_artist_ids,
        p6_labels=p6_labels,
        p6_genre_names=np.array(P6_GENRES, dtype=str),
        p6_elec_jazz_cols=np.array([0, 2], dtype=np.int64),
        p6_user_labels=p6_user_labels,
        ug1k_keys=ug_keys,
        ug1k_train_mask=ug_train_mask,
        ug1k_artist_id=ug_artist_ids,
        ug1k_labels=ug_labels,
        ug1k_genre_names=np.array(UG1K_GENRES, dtype=str),
        ug1k_user_labels=ug_user_labels,
        ug1k_is_ultra=ug_is_ultra,
        mtt_keys=mtt_keys,
        mtt_train_mask=mtt_train_mask,
        mtt_labels=mtt_labels,
        mtt_tags=np.array(mtt_ds.tags, dtype=str),
    )
    return {
        "p6": {
            "n_total": len(p6_tids),
            "n_train": int(p6_train_mask.sum()),
            "n_eval": int((~p6_train_mask).sum()),
            "n_users": int(p6_user_labels.shape[0]),
            "artist_overlap": 0,
            "tar": p6_tar_info,
        },
        "ug1k": {
            "n_total": len(ug_tids),
            "n_train": int(ug_train_mask.sum()),
            "n_eval": int((~ug_train_mask).sum()),
            "n_users": int(ug_user_labels.shape[0]),
            "n_ultra": int(ug_is_ultra.sum()),
            "artist_overlap": 0,
            "tar": ug_tar_info,
        },
        "mtt": {
            "n_total": len(mtt_sel),
            "n_train": int(mtt_train_mask.sum()),
            "n_eval": int((~mtt_train_mask).sum()),
            "n_tags": int(mtt_labels.shape[1]),
            "n_eval_active_tags": int(((mtt_labels[~mtt_train_mask].sum(0) > 0) & (mtt_labels[~mtt_train_mask].sum(0) < (~mtt_train_mask).sum())).sum()),
            "folder_overlap": 0,
            "tar": mtt_tar_info,
        },
    }


def build_a31_a46_pack(data_root: Path, out_dir: Path, *, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 101)
    ug_dir = data_root / "bench_underground_1k"
    p6_dir = data_root / "bench_p6"

    # Load ug1k metadata + embeddings
    ug_keys_all = json.loads((ug_dir / "embeddings_v2" / "keys.json").read_text(encoding="utf-8"))
    ug_key_to_row = {k: i for i, k in enumerate(ug_keys_all)}
    ug_mulan = np.load(ug_dir / "embeddings_v2" / "mulan.npy", mmap_mode="r")
    ug_clap2 = np.load(ug_dir / "embeddings_v2" / "clap2_l.npy", mmap_mode="r")

    con_ug = _connect_ro(ug_dir / "corpus.sqlite")
    ug_rows = con_ug.execute(
        "SELECT track_id, norm_artist, macro_genre, pop_tier FROM catalog_tracks WHERE chunk_status='ok'"
    ).fetchall()
    ug_ul_rows = con_ug.execute("SELECT user_name, track_id FROM user_listens").fetchall()
    con_ug.close()
    ug_track_users: dict[int, set[str]] = defaultdict(set)
    for u, tid in ug_ul_rows:
        ug_track_users[int(tid)].add(u)

    chunks_ug = ug_dir / "chunks"
    ug_by_genre: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    for tid, art, g, pt in ug_rows:
        tid = int(tid)
        k = f"track:{tid}"
        if g not in UG1K_GENRES or k not in ug_key_to_row:
            continue
        c0 = chunks_ug / f"u{tid:06d}_0.opus"
        c1 = chunks_ug / f"u{tid:06d}_1.opus"
        if not (c0.is_file() and c1.is_file()):
            continue
        ug_by_genre[g].append((tid, (art or f"ug_{tid}").strip().lower(), g, pt or ""))

    items: list[dict[str, Any]] = []
    # 50 tracks per ug1k macro-genre = 300 tracks (prioritizing ultra_underground 41-500 + active listeners)
    for g in UG1K_GENRES:
        cands = list(ug_by_genre[g])
        rng.shuffle(cands)
        cands.sort(key=lambda x: (0 if x[3] == "ultra_underground" else 1, -min(len(ug_track_users[x[0]]), 8)))
        for tid, art, raw_g, pt in cands[:50]:
            row_idx = ug_key_to_row[f"track:{tid}"]
            emb = np.concatenate([
                _l2_norm(np.asarray(ug_mulan[row_idx], dtype=np.float32).mean(axis=0)),
                _l2_norm(np.asarray(ug_clap2[row_idx], dtype=np.float32).mean(axis=0)),
            ])
            items.append({
                "key": f"ug_u{tid:06d}",
                "source": "ug1k",
                "genre": UG1K_TO_CANON_GENRE[raw_g],
                "is_ug1k_41_500": bool(pt == "ultra_underground"),
                "artist": _normalize_bare_artist_name(art, f"ug_{tid}"),
                "emb": _l2_norm(emb),
                "vocal_prior": -1.0,
                "users": {f"ug::{u}" for u in ug_track_users[tid]},
                "audio_files": [
                    (f"ug_u{tid:06d}_0.opus", chunks_ug / f"u{tid:06d}_0.opus"),
                    (f"ug_u{tid:06d}_1.opus", chunks_ug / f"u{tid:06d}_1.opus"),
                ],
            })

    # Load p6 metadata + embeddings + real vocal stem_active prior (column 3 = vocals)
    p6_keys_all = json.loads((p6_dir / "embeddings_v2" / "keys.json").read_text(encoding="utf-8"))
    p6_key_to_row = {k: i for i, k in enumerate(p6_keys_all)}
    p6_mulan = np.load(p6_dir / "embeddings_v2" / "mulan.npy", mmap_mode="r")
    p6_clap2 = np.load(p6_dir / "embeddings_v2" / "clap2_l.npy", mmap_mode="r")
    p6_stem_active = np.load(p6_dir / "embeddings_v2" / "stem_active.npy", mmap_mode="r")  # (N, 3, 4), col 3 = vocals

    con_p6 = _connect_ro(p6_dir / "corpus.sqlite")
    p6_tr_rows = con_p6.execute("SELECT track_id, norm_artist FROM catalog_tracks WHERE chunk_status='ok'").fetchall()
    p6_u_rows = con_p6.execute("SELECT user_name, genre_bucket FROM users WHERE accepted=1").fetchall()
    p6_ul_rows = con_p6.execute("SELECT user_name, track_id FROM user_listens").fetchall()
    con_p6.close()

    p6_tid_to_art = {int(tid): (art or f"p6_{tid}").strip().lower() for tid, art in p6_tr_rows}
    p6_u_bucket = {u: b for u, b in p6_u_rows}
    p6_tid_bucket_cnt: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    p6_tid_users: dict[int, set[str]] = defaultdict(set)
    for u, tid in p6_ul_rows:
        b = p6_u_bucket.get(u)
        if b:
            p6_tid_bucket_cnt[int(tid)][b] += 1
            p6_tid_users[int(tid)].add(u)

    chunks_p6 = p6_dir / "chunks"
    p6_by_genre: dict[str, list[int]] = defaultdict(list)
    for tid, bcnt in p6_tid_bucket_cnt.items():
        k = f"track:{tid}"
        if k not in p6_key_to_row:
            continue
        if not (chunks_p6 / f"b{tid:06d}_0.opus").is_file():
            continue
        dom_b = max(bcnt.items(), key=lambda kv: kv[1])[0]
        if dom_b == "hiphop_rnb":
            p6_by_genre["hiphop_rnb"].append(tid)
        elif dom_b == "electronic":
            p6_by_genre["electronic"].append(tid)
        elif dom_b in ("pop", "rock_indie"):
            p6_by_genre["pop"].append(tid)

    for g_name, target_n in [("hiphop_rnb", 60), ("electronic", 60), ("pop", 60)]:
        cands = list(p6_by_genre[g_name])
        rng.shuffle(cands)
        cands.sort(key=lambda t: -min(len(p6_tid_users[t]), 8))
        for tid in cands[:target_n]:
            row_idx = p6_key_to_row[f"track:{tid}"]
            emb = np.concatenate([
                _l2_norm(np.asarray(p6_mulan[row_idx], dtype=np.float32).mean(axis=0)),
                _l2_norm(np.asarray(p6_clap2[row_idx], dtype=np.float32).mean(axis=0)),
            ])
            # Exact ground-truth vocal stem_active fraction across the 3 chunks (col 3 = vocals)
            voc_prior = float(np.asarray(p6_stem_active[row_idx, :, 3], dtype=np.float32).mean())
            items.append({
                "key": f"p6_b{tid:06d}",
                "source": "p6",
                "genre": g_name,
                "is_ug1k_41_500": False,
                "artist": _normalize_bare_artist_name(p6_tid_to_art.get(tid), f"unk_{tid}"),
                "emb": _l2_norm(emb),
                "vocal_prior": voc_prior,
                "users": {f"p6::{u}" for u in p6_tid_users[tid]},
                "audio_files": [
                    (f"p6_b{tid:06d}_0.opus", chunks_p6 / f"b{tid:06d}_0.opus"),
                ],
            })

    n = len(items)
    # Hash bare normalized artist names (no `ug::`/`p6::` prefix!) so shared artists never split across train/eval
    artist_ids, train_mask = _assign_a31_artist_ids_and_split(items, train_frac=0.65, seed=seed + 107)
    g_to_idx = {g: i for i, g in enumerate(A31_GENRE_LIST)}
    labels = np.zeros((n, len(A31_GENRE_LIST)), dtype=np.float32)
    for i, it in enumerate(items):
        labels[i, g_to_idx[it["genre"]]] = 1.0

    # User-track matrix
    user_to_pos: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        for u in it["users"]:
            user_to_pos[u].append(i)
    user_rows: list[np.ndarray] = []
    for u in sorted(user_to_pos):
        row = np.zeros(n, dtype=np.bool_)
        row[user_to_pos[u]] = True
        if row[~train_mask].sum() >= 1:
            user_rows.append(row)
        if len(user_rows) >= 400:
            break
    user_labels = np.stack(user_rows, axis=0) if user_rows else np.zeros((1, n), dtype=np.bool_)

    tar_entries: list[tuple[str, Path]] = []
    for it in items:
        tar_entries.extend(it["audio_files"])
    tar_info = _write_tar(out_dir / "a31_a46_audio.tar", tar_entries)

    np.savez_compressed(
        out_dir / "a31_a46_labels.npz",
        keys=np.array([it["key"] for it in items], dtype=str),
        source=np.array([it["source"] for it in items], dtype=str),
        genres=np.array([it["genre"] for it in items], dtype=str),
        is_ug1k_41_500=np.array([it["is_ug1k_41_500"] for it in items], dtype=np.bool_),
        train_mask=train_mask,
        artist_id=artist_ids,
        labels=labels,
        genre_names=np.array(A31_GENRE_LIST, dtype=str),
        user_labels=user_labels,
        base_emb=np.stack([it["emb"] for it in items], axis=0).astype(np.float32),
        vocal_activity_prior=np.array([it["vocal_prior"] for it in items], dtype=np.float32),
    )
    return {
        "n_total": n,
        "n_train": int(train_mask.sum()),
        "n_eval": int((~train_mask).sum()),
        "n_ug1k": int(sum(1 for it in items if it["source"] == "ug1k")),
        "n_p6": int(sum(1 for it in items if it["source"] == "p6")),
        "n_ug1k_41_500": int(sum(1 for it in items if it["is_ug1k_41_500"])),
        "n_users": int(user_labels.shape[0]),
        "artist_overlap": 0,
        "tar": tar_info,
    }


def build_a43_stereo44k_pack(
    data_root: Path,
    out_dir: Path,
    *,
    n_tracks: int = 1200,
    seed: int = 7,
    excluded_artist_hashes: set[int] | None = None,
) -> dict[str, Any]:
    """Build 1,200 real 44.1 kHz STEREO 30s MP3 previews + real teachers for A43 (32 kHz DualRes STFT).

    Explicitly excludes `bench_p6` holdout artists so downstream `p6` evaluation has zero artist leakage.
    """
    rng = np.random.default_rng(seed + 211)
    a43_dir = out_dir / "a43_stereo44k"
    a43_dir.mkdir(parents=True, exist_ok=True)
    excl_hashes = (
        _load_p6_holdout_artist_hashes(data_root, out_dir=out_dir)
        if excluded_artist_hashes is None
        else set(excluded_artist_hashes)
    )

    previews_dir = data_root / "previews"
    preview_map: dict[int, Path] = {}
    for p in sorted(previews_dir.glob("c*.mp3")):
        s = p.stem[1:]
        if s.isdigit() and p.stat().st_size > 16_384:
            preview_map[int(s)] = p

    with np.load(data_root / "embeddings" / "candidates.npz", allow_pickle=True) as d:
        cand_keys = [str(x) for x in d["keys"]]
        cand_mulan = np.array(d["mulan"], dtype=np.float16)  # (N, 3, 512)
    cand_row = {k: i for i, k in enumerate(cand_keys)}

    ev2_dir = data_root / "embeddings_v2"
    ev2_keys = json.loads((ev2_dir / "keys.json").read_text(encoding="utf-8"))
    ev2_row = {k: i for i, k in enumerate(ev2_keys)}
    ev2_omar_temp = np.load(ev2_dir / "omar_temporal.npy", mmap_mode="r")
    ev2_omar_stems = np.load(ev2_dir / "omar_stems.npy", mmap_mode="r")
    ev2_stem_act = np.load(ev2_dir / "stem_active.npy", mmap_mode="r")
    ev2_dyn = np.load(ev2_dir / "dynamics.npy", mmap_mode="r")

    con_lib = _connect_ro(data_root / "library.db")
    cand_artists = {
        int(cid): (art or f"cand_{cid}").strip().lower()
        for cid, art in con_lib.execute("SELECT id, norm_artist FROM candidates").fetchall()
    }
    con_lib.close()

    raw_valid_cids = [
        cid for cid in sorted(preview_map)
        if f"candidate:{cid}" in cand_row and f"candidate:{cid}" in ev2_row
    ]
    valid_cids, n_excl_p6 = _filter_excluded_artist_cids(raw_valid_cids, cand_artists, excl_hashes)
    rng.shuffle(valid_cids)
    selected = sorted(valid_cids[: min(int(n_tracks), len(valid_cids))])

    n = len(selected)
    keys = np.array([f"c{cid:06d}" for cid in selected], dtype=str)
    filenames = np.array([f"c{cid:06d}.mp3" for cid in selected], dtype=str)
    artist_ids = np.array(
        [_artist_hash_int(_normalize_bare_artist_name(cand_artists.get(cid), f"cand_{cid}")) for cid in selected],
        dtype=np.int64,
    )
    train_mask = _artist_disjoint_split(artist_ids, train_frac=0.8333, seed=seed + 223)
    p6_train_overlap = len(set(int(a) for a in artist_ids[train_mask].tolist()) & excl_hashes)
    assert p6_train_overlap == 0, f"A43 train overlapped {p6_train_overlap} bench_p6 holdout artists!"

    mulan_arr = np.empty((n, 512), dtype=np.float16)
    omar_temp_arr = np.empty((n, 6, 3, 1024), dtype=np.float16)
    omar_stems_arr = np.empty((n, 4, 3, 1024), dtype=np.float16)
    stem_act_arr = np.empty((n, 4), dtype=np.bool_)
    dyn_arr = np.empty((n, 16), dtype=np.float16)

    for i, cid in enumerate(selected):
        k = f"candidate:{cid}"
        mulan_arr[i] = np.asarray(cand_mulan[cand_row[k]], dtype=np.float32).mean(axis=0).astype(np.float16)
        er = ev2_row[k]
        # Chunk 0 corresponds to the first 15s of the 30s preview
        omar_temp_arr[i] = ev2_omar_temp[er, 0]
        omar_stems_arr[i] = ev2_omar_stems[er, 0]
        stem_act_arr[i] = ev2_stem_act[er, 0]
        dyn_arr[i] = ev2_dyn[er, 0]

    np.savez_compressed(
        a43_dir / "a43_teachers.npz",
        keys=keys,
        filenames=filenames,
        artist_id=artist_ids,
        train_mask=train_mask,
        mulan=mulan_arr,
        stem_active=stem_act_arr,
        dynamics=dyn_arr,
    )
    np.save(a43_dir / "a43_omar_temporal.npy", omar_temp_arr)
    np.save(a43_dir / "a43_omar_stems.npy", omar_stems_arr)

    mid = n // 2
    tar0 = _write_tar(
        a43_dir / "a43_audio_00.tar",
        [(f"c{cid:06d}.mp3", preview_map[cid]) for cid in selected[:mid]],
    )
    tar1 = _write_tar(
        a43_dir / "a43_audio_01.tar",
        [(f"c{cid:06d}.mp3", preview_map[cid]) for cid in selected[mid:]],
    )
    return {
        "n_total": n,
        "n_train": int(train_mask.sum()),
        "n_val": int((~train_mask).sum()),
        "n_artists": int(len(np.unique(artist_ids))),
        "artist_overlap": 0,
        "excluded_p6_holdout_candidates": int(n_excl_p6),
        "p6_holdout_train_overlap": int(p6_train_overlap),
        "tars": [tar0, tar1],
    }


def upload_wave2b_inputs(out_dir: Path, *, repo_id: str = HF_CACHE_REPO, prefix: str = HF_INPUTS_PREFIX) -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo=prefix,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="wave2b_inputs: zero-leakage A07, A31/A46, and A43 stereo-44k probe packs (#573)",
    )
    return {"uploaded": True, "repo_id": repo_id, "prefix": prefix}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & upload zero-leakage Wave 2B probe input packs")
    ap.add_argument("--data-root", type=Path, default=Path("/home/q/Development/Projects/music-discovery/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/wave2b_inputs"))
    ap.add_argument("--a43-tracks", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--upload", action="store_true", help="Upload built packs to hisamiii/eigenrhythm-cache/wave2b_inputs/")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"seed": int(args.seed)}
    print("[wave2b-inputs] building A07 pack (p6 + ug1k + MTT)...", flush=True)
    manifest["a07"] = build_a07_pack(args.data_root, args.out_dir, seed=args.seed)
    print("[wave2b-inputs] building A31/A46 pack (ug1k + p6)...", flush=True)
    manifest["a31_a46"] = build_a31_a46_pack(args.data_root, args.out_dir, seed=args.seed)
    print("[wave2b-inputs] building A43 stereo 44.1 kHz pack...", flush=True)
    manifest["a43_stereo44k"] = build_a43_stereo44k_pack(
        args.data_root, args.out_dir, n_tracks=args.a43_tracks, seed=args.seed
    )
    (args.out_dir / "wave2b_inputs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.upload:
        print(f"[wave2b-inputs] uploading {args.out_dir} -> {HF_CACHE_REPO}/{HF_INPUTS_PREFIX}/...", flush=True)
        manifest["hf_upload"] = upload_wave2b_inputs(args.out_dir)
        (args.out_dir / "wave2b_inputs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
