#!/usr/bin/env python3
"""Zero-download, strictly zero-leakage causal `hist_len=256` packer over `raw_buckets/` (`#654` Step 1).

Reads all 64 ListenBrainz raw buckets (`outputs/lb_user_scale/raw_buckets/b_*.bin`, 29.82M events,
77,932 users, 74,867 tracks, 22,190 unique artists) and maps them 1:1 to `v2.3.1-polish`
141,782-track embeddings (`data/wave4_v231_polish_embeddings/manifest.json`).

Mandatory zero-leakage scrubbing:
  - Reuses `ZeroLeakageBlocklist.from_data_dir` + `CatalogManifestIndex.from_manifests`.
  - Reads `bench_p6` and `bench_underground_1k` `corpus.sqlite` strictly read-only (`?mode=ro`) to
    block/audit ALL usernames, `deezer_track_id`, `deezer_artist_id`, `recording_mbid`,
    `artist_mbid`, `art_norm`, `art_title_norm`, and `art_title_coll`.
  - Reconstructs the sealed `lb_wide_v231_artist_disjoint_s2026` `final_test` split (`6,054` users,
    `755` unseen artists, `1,576` target tracks) WITHOUT evaluating it, and scrubs ALL of its
    users, target tracks, and unseen artists completely from BOTH `train` and `val`.
  - Separates artist-disjoint `micro_val` users (exact `755` `val_artists` from `s2026`) and
    scrubs `val_artists` from `train` sequences so `micro_val` stays 100% artist-disjoint.

Writes compact CSR `.npy` arrays to `outputs/step1_causal22k/shards/` + `manifest.json` with
explicit `0`-overlap proofs and inverse-sqrt artist-balancing concentration diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eigenrhythm.taste_xfmr.data_packer import (
    CatalogManifestIndex,
    ZeroLeakageBlocklist,
    collapse_artist_text,
    normalize_artist,
    normalize_text,
    normalize_title,
)
from eigenrhythm.textnorm import MUSICBRAINZ_SPA_MBIDS, split_artists

_DZ_TRACK_ID_RE = re.compile(r"^(?:deezer:|dz_)(\d+)$", re.I)


def _extract_deezer_track_id(rec: dict[str, Any], stem: str) -> str:
    raw = str(rec.get("deezer_track_id") or "").strip()
    if raw and raw.isdigit():
        return raw
    for cand in (str(rec.get("track_id") or "").strip(), stem):
        m = _DZ_TRACK_ID_RE.match(cand)
        if m:
            return m.group(1)
    return raw

REC_STRUCT = struct.Struct("<HIIh")
N_BUCKETS = 64
CATALOG_NAME = "wave34_100k"
SPLIT_TRAIN = 0
SPLIT_VAL = 1
SEED_S2026 = 2026


def _load_sqlite_eval_meta(db_path: Path) -> dict[str, set[str]]:
    """Read-only (`?mode=ro`) extraction of eval usernames and track/artist identifiers."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    users: set[str] = set()
    users_norm: set[str] = set()
    dz_tid: set[str] = set()
    dz_aid: set[str] = set()
    rec_mbid: set[str] = set()
    art_mbid: set[str] = set()
    art_norm: set[str] = set()
    art_title_norm: set[str] = set()
    art_title_coll: set[str] = set()
    try:
        for (u,) in con.execute("SELECT user_name FROM users").fetchall():
            if u:
                s = str(u)
                users.add(s)
                un = normalize_text(s)
                if un:
                    users_norm.add(un)
        rows = con.execute(
            "SELECT artist, title, norm_artist, norm_title, recording_mbid, artist_mbid, "
            "deezer_track_id, deezer_artist_id FROM catalog_tracks"
        ).fetchall()
        for artist, title, na, nt, rm, am, dt, da in rows:
            if dt is not None and str(dt).strip():
                dz_tid.add(str(dt).strip())
            if da is not None and str(da).strip():
                dz_aid.add(str(da).strip())
            if rm is not None and str(rm).strip():
                rec_mbid.add(str(rm).strip().lower())
            if am is not None and str(am).strip():
                amb_l = str(am).strip().lower()
                if amb_l not in MUSICBRAINZ_SPA_MBIDS:
                    art_mbid.add(amb_l)
            a_s = normalize_artist(na or artist or "")
            t_s = normalize_title(nt or title or "")
            if a_s:
                art_norm.add(a_s)
            if a_s and t_s:
                art_title_norm.add(f"{a_s}||{t_s}")
                ac = collapse_artist_text(a_s)
                tc = collapse_artist_text(t_s)
                if ac and tc:
                    art_title_coll.add(f"{ac}||{tc}")
    finally:
        con.close()
    return {
        "users_raw": users,
        "users_norm": users_norm,
        "deezer_track_id": dz_tid,
        "deezer_artist_id": dz_aid,
        "recording_mbid": rec_mbid,
        "artist_mbid": art_mbid,
        "art_norm": art_norm,
        "art_title_norm": art_title_norm,
        "art_title_coll": art_title_coll,
    }


def _reconstruct_s2026_artist_splits(
    taste_shards_dir: Path,
    wave34_manifest_path: Path,
    seed: int = SEED_S2026,
) -> dict[str, Any]:
    """Reconstruct exact `lb_wide_v231_artist_disjoint_s2026` artist/target ID sets (no eval!)."""
    t_m = json.loads((taste_shards_dir / "manifest.json").read_text(encoding="utf-8"))
    w34 = json.loads(wave34_manifest_path.read_text(encoding="utf-8"))
    orig_to_artist = {int(r["orig_idx"]): int(r["artist_id"]) for r in w34}

    t_idx_all: list[np.ndarray] = []
    for sm in t_m["shards"]:
        sd = taste_shards_dir / "shards" / sm["shard_name"]
        tp = np.load(sd / "target_ptr.npy").astype(np.int64)
        ti = np.load(sd / "target_item_idx.npy").astype(np.int64)
        t_idx_all.append(ti[tp[:-1]])
    t_idx = np.concatenate(t_idx_all)
    t_artist = np.array([orig_to_artist[int(t)] for t in t_idx], dtype=np.int64)

    uniq_artists = np.array(sorted(set(t_artist.tolist())), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(uniq_artists))
    n_val = int(round(len(uniq_artists) * 0.10))
    n_test = int(round(len(uniq_artists) * 0.10))
    val_artists = {int(a) for a in uniq_artists[perm[:n_val]].tolist()}
    test_artists = {int(a) for a in uniq_artists[perm[n_val : n_val + n_test]].tolist()}

    val_mask = np.isin(t_artist, list(val_artists))
    test_mask = np.isin(t_artist, list(test_artists))
    return {
        "n_total_users_s2026": int(len(t_idx)),
        "val_artists": val_artists,
        "test_artists": test_artists,
        "val_target_tracks": {int(x) for x in t_idx[val_mask].tolist()},
        "test_target_tracks": {int(x) for x in t_idx[test_mask].tolist()},
        "n_val_users_s2026": int(val_mask.sum()),
        "n_test_users_s2026": int(test_mask.sum()),
    }


def _load_catalog_meta_by_idx(
    data_dir: Path,
    track_ids: list[str],
) -> dict[int, dict[str, str]]:
    """Load Deezer/MBID/normalized artist/title metadata aligned to `v2.3.1-polish` 141,782 track_ids."""
    stem_to_meta: dict[str, dict[str, str]] = {}
    manifest_files = [
        data_dir / "wave3_dataprep/wave3_audio_manifest.jsonl",
        data_dir / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl",
        data_dir / "wave4_expansion/wave4_manifest.jsonl",
    ]
    n_dz_stems = 0
    n_dz_parsed = 0
    for mp in manifest_files:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                stem = str(rec.get("stem") or rec.get("track_id") or "").strip()
                if not stem:
                    continue
                tid_raw = str(rec.get("track_id") or "").strip()
                is_dz = stem.lower().startswith("dz_") or tid_raw.lower().startswith("deezer:")
                dz_tid = _extract_deezer_track_id(rec, stem)
                if is_dz:
                    n_dz_stems += 1
                    if dz_tid:
                        n_dz_parsed += 1
                artist = str(rec.get("artist") or rec.get("artist_raw") or "")
                title = str(rec.get("title") or rec.get("title_raw") or "")
                a_s = normalize_artist(rec.get("norm_artist") or artist)
                t_s = normalize_title(rec.get("norm_title") or title)
                ac = collapse_artist_text(a_s) if a_s else ""
                tc = collapse_artist_text(t_s) if t_s else ""
                amb_l = str(rec.get("artist_mbid") or rec.get("art_mbid") or "").strip().lower()
                if amb_l in MUSICBRAINZ_SPA_MBIDS:
                    amb_l = ""
                stem_to_meta[stem] = {
                    "deezer_track_id": dz_tid,
                    "deezer_artist_id": str(rec.get("deezer_artist_id") or "").strip(),
                    "recording_mbid": str(rec.get("recording_mbid") or rec.get("rec_mbid") or "").strip().lower(),
                    "artist_mbid": amb_l,
                    "art_norm": a_s,
                    "art_tokens": "|".join(split_artists(artist)) if artist else a_s,
                    "art_title_norm": f"{a_s}||{t_s}" if (a_s and t_s) else "",
                    "art_title_coll": f"{ac}||{tc}" if (ac and tc) else "",
                }

    if n_dz_stems > 0 and n_dz_parsed == 0:
        raise RuntimeError(
            f"FAIL-CLOSED: parsed 0/{n_dz_stems} Deezer track IDs from manifests; "
            "refusing vacuous deezer_track_id overlap audit."
        )

    out: dict[int, dict[str, str]] = {}
    for idx, tid in enumerate(track_ids):
        m = stem_to_meta.get(tid)
        if m is not None:
            out[idx] = m
    return out


def _concentration_stats(counts: Counter[int]) -> dict[str, Any]:
    if not counts:
        return {"n_artists": 0, "total_events": 0, "top100_pct": 0.0, "top500_pct": 0.0, "top1000_pct": 0.0}
    vals = np.array(sorted(counts.values(), reverse=True), dtype=np.float64)
    tot = float(vals.sum())
    sqrt_vals = np.sqrt(vals)
    sqrt_tot = float(sqrt_vals.sum())
    return {
        "n_artists": int(len(vals)),
        "total_events": int(tot),
        "singletons": int((vals == 1).sum()),
        "raw_top100_pct": round(100.0 * float(vals[:100].sum()) / tot, 2),
        "raw_top500_pct": round(100.0 * float(vals[:500].sum()) / tot, 2),
        "raw_top1000_pct": round(100.0 * float(vals[:1000].sum()) / tot, 2),
        "inv_sqrt_top100_pct": round(100.0 * float(sqrt_vals[:100].sum()) / sqrt_tot, 2),
        "inv_sqrt_top500_pct": round(100.0 * float(sqrt_vals[:500].sum()) / sqrt_tot, 2),
        "inv_sqrt_top1000_pct": round(100.0 * float(sqrt_vals[:1000].sum()) / sqrt_tot, 2),
    }


def _audit_suite_overlap(
    kept_tracks: set[int],
    cat_meta_by_idx: dict[int, dict[str, str]],
    eval_meta: dict[str, set[str]],
) -> dict[str, int]:
    keys = (
        "deezer_track_id",
        "deezer_artist_id",
        "recording_mbid",
        "artist_mbid",
        "art_norm",
        "art_title_norm",
        "art_title_coll",
    )
    hits: dict[str, int] = {k: 0 for k in keys}
    seen_vals: dict[str, set[str]] = {k: set() for k in keys}
    for idx in kept_tracks:
        m = cat_meta_by_idx.get(idx)
        if m is None:
            continue
        for k in keys:
            v = m.get(k, "")
            if v:
                seen_vals[k].add(v)
    for k in keys:
        hits[k] = len(seen_vals[k] & eval_meta[k])
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack raw_buckets/ into zero-leakage causal hist_len=256 CSR shards.")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--lb-dir", type=str, default="outputs/lb_user_scale")
    ap.add_argument("--emb-dir", type=str, default="data/wave4_v231_polish_embeddings")
    ap.add_argument("--out-dir", type=str, default="outputs/step1_causal22k/shards")
    ap.add_argument("--max-seq-len", type=int, default=257, help="hist_len+1 (257 => causal hist_len=256).")
    ap.add_argument("--min-seq-len", type=int, default=4, help="Minimum clean events per user.")
    ap.add_argument("--session-gap-sec", type=float, default=1800.0)
    ap.add_argument("--max-events-per-user", type=int, default=50_000)
    ap.add_argument("--smoke-buckets", type=int, default=0, help="Optional cap on buckets for quick smoke check.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    lb_dir = Path(args.lb_dir)
    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets_dir = lb_dir / "raw_buckets"

    # 1. Load blocklist & v2.3.1-polish catalog order manifest
    emb_manifest = json.loads((emb_dir / "manifest.json").read_text(encoding="utf-8"))
    track_ids = [str(x) for x in emb_manifest["track_ids"]]
    n_tracks = len(track_ids)

    bl = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        block_p6_held_r6_tracks=True,
        block_ug1k_eval_tracks=True,
        block_ug1k_metadata=True,
        block_mtt_eval_tracks=True,
    )
    meta_paths = [
        data_dir / "wave3_dataprep/wave3_audio_manifest.jsonl",
        data_dir / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl",
        data_dir / "wave4_expansion/wave4_manifest.jsonl",
    ]
    catalog_index = CatalogManifestIndex.from_manifests(
        meta_paths,
        order_manifest=emb_dir / "manifest.json",
        clean_mask_json=data_dir / "wave3_hygiene/wave3_audio_clean_mask.json",
        catalog_name=CATALOG_NAME,
    )
    catalog_index.apply_zero_leakage_blocklist(
        bl, catalog_name=CATALOG_NAME, block_unverified_metadata=True
    )
    blocked_tracks = set(bl.blocked_track_indices[CATALOG_NAME])
    blocked_users_norm = set(bl.blocked_usernames)
    artist_ids_cat = catalog_index.artist_ids.astype(np.int32)

    # 2. Read-only corpus.sqlite metadata for bench_p6 & ug1k (strict username + ID scrubbing & proof)
    p6_meta = _load_sqlite_eval_meta(data_dir / "bench_p6/corpus.sqlite")
    ug_meta = _load_sqlite_eval_meta(data_dir / "bench_underground_1k/corpus.sqlite")
    blocked_users_raw = p6_meta["users_raw"] | ug_meta["users_raw"]
    blocked_users_norm |= p6_meta["users_norm"] | ug_meta["users_norm"]

    # Also block any catalog track matching ANY p6 / ug1k identifier across all 7 fields
    cat_meta_by_idx = _load_catalog_meta_by_idx(data_dir, track_ids)
    extra_blocked = 0
    for idx, m in cat_meta_by_idx.items():
        if idx in blocked_tracks:
            continue
        hit = False
        for em in (p6_meta, ug_meta):
            for k in (
                "deezer_track_id",
                "deezer_artist_id",
                "recording_mbid",
                "artist_mbid",
                "art_norm",
                "art_title_norm",
                "art_title_coll",
            ):
                v = m.get(k, "")
                if v and v in em[k]:
                    hit = True
                    break
            if hit:
                break
        if hit:
            blocked_tracks.add(idx)
            extra_blocked += 1

    # 3. Reconstruct sealed lb_wide_v231_artist_disjoint_s2026 splits (NO evaluation)
    s2026 = _reconstruct_s2026_artist_splits(
        lb_dir / "taste_shards_100k_wide",
        lb_dir / "stage2_wide_pairs/wave34_train_manifest.json",
        seed=SEED_S2026,
    )
    final_test_artists: set[int] = s2026["test_artists"]
    val_artists: set[int] = s2026["val_artists"]
    final_test_tracks: set[int] = s2026["test_target_tracks"]
    val_tracks: set[int] = s2026["val_target_tracks"]

    # Tracks belonging to ANY final_test unseen artist (scrubbed globally from train & val)
    ft_artist_tracks: set[int] = {
        idx for idx in range(n_tracks) if int(artist_ids_cat[idx]) in final_test_artists
    }
    val_artist_tracks: set[int] = {
        idx for idx in range(n_tracks) if int(artist_ids_cat[idx]) in val_artists
    }

    print(
        f"[pack22k] n_tracks={n_tracks} blocked_base={len(blocked_tracks)-extra_blocked} "
        f"extra_id_blocked={extra_blocked} ft_artists={len(final_test_artists)} "
        f"ft_artist_tracks={len(ft_artist_tracks)} val_artists={len(val_artists)} "
        f"val_artist_tracks={len(val_artist_tracks)} blocked_users_norm={len(blocked_users_norm)}",
        flush=True,
    )

    # 4. Stream raw_buckets one bucket at a time
    n_buckets = int(args.smoke_buckets) if int(args.smoke_buckets) > 0 else N_BUCKETS
    max_seq = int(args.max_seq_len)
    min_seq = int(args.min_seq_len)
    gap_sec = float(args.session_gap_sec)
    max_ev_u = int(args.max_events_per_user)

    u_ptr_list: list[int] = [0]
    u_split_list: list[int] = []
    u_hash_list: list[bytes] = []
    item_chunks: list[np.ndarray] = []
    comp_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []
    dp_chunks: list[np.ndarray] = []
    sb_chunks: list[np.ndarray] = []
    art_chunks: list[np.ndarray] = []

    raw_recs = 0
    raw_users_seen = 0
    raw_users_p6_ug_overlap = 0
    dropped_short = 0
    dropped_ft_users = 0
    dropped_ft_events = 0
    dropped_val_art_from_train = 0
    dropped_blocked_events = 0
    dedup_dropped = 0
    ft_user_hashes: set[bytes] = set()
    kept_train_hashes: set[bytes] = set()
    kept_val_hashes: set[bytes] = set()
    train_artist_counts: Counter[int] = Counter()
    train_tracks_set: set[int] = set()
    val_tracks_set: set[int] = set()
    val_artist_counts: Counter[int] = Counter()
    raw_all_tracks_seen: set[int] = set()
    raw_all_artists_seen: set[int] = set()

    for b_id in range(n_buckets):
        bp = buckets_dir / f"b_{b_id:02d}.bin"
        if not bp.is_file() or bp.stat().st_size == 0:
            continue
        raw = bp.read_bytes()
        pos = 0
        n = len(raw)
        by_user_raw: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        # Keep track of pre-ft-scrub last item for exact s2026 final_test / val user assignment
        while pos + REC_STRUCT.size <= n:
            ulen, ts_int, item_idx, comp_i16 = REC_STRUCT.unpack_from(raw, pos)
            pos += REC_STRUCT.size
            u_str = raw[pos : pos + ulen].decode("utf-8", errors="ignore")
            pos += ulen
            raw_recs += 1
            if item_idx >= n_tracks:
                continue
            raw_all_tracks_seen.add(int(item_idx))
            aid_raw = int(artist_ids_cat[item_idx])
            if aid_raw >= 0:
                raw_all_artists_seen.add(aid_raw)
            if u_str in blocked_users_raw:
                raw_users_p6_ug_overlap += 1
                continue
            unorm = normalize_text(u_str)
            if not unorm or unorm in blocked_users_norm:
                if unorm in blocked_users_norm:
                    raw_users_p6_ug_overlap += 1
                continue
            if item_idx in blocked_tracks:
                dropped_blocked_events += 1
                continue
            by_user_raw[unorm].append((ts_int, item_idx, comp_i16))

        for unorm in sorted(by_user_raw.keys()):
            raw_users_seen += 1
            evs = by_user_raw[unorm]
            evs.sort(key=lambda x: (x[0], x[1]))
            dedup: list[tuple[int, int, int]] = []
            prev_ts = -1
            prev_it = -1
            for ts_i, it_i, c_i in evs:
                if ts_i == prev_ts and it_i == prev_it:
                    dedup_dropped += 1
                    if c_i > dedup[-1][2]:
                        dedup[-1] = (ts_i, it_i, c_i)
                    continue
                dedup.append((ts_i, it_i, c_i))
                prev_ts = ts_i
                prev_it = it_i
            if len(dedup) > max_ev_u:
                dedup = dedup[-max_ev_u:]

            u_digest = hashlib.blake2b(unorm.encode("utf-8"), digest_size=12).digest()

            # Check if user's s2026 target (last event when len >= 4) belongs to sealed final_test
            if len(dedup) >= 4:
                last_it = dedup[-1][1]
                last_aid = int(artist_ids_cat[last_it])
                if last_aid in final_test_artists or last_it in final_test_tracks:
                    dropped_ft_users += 1
                    ft_user_hashes.add(u_digest)
                    continue
                is_val_user = (last_aid in val_artists) or (last_it in val_tracks)
            else:
                is_val_user = False

            # Scrub ALL final_test unseen-artist tracks globally; scrub val_artists from train users
            clean_evs: list[tuple[int, int, int]] = []
            for ts_i, it_i, c_i in dedup:
                if it_i in ft_artist_tracks or it_i in final_test_tracks:
                    dropped_ft_events += 1
                    continue
                if (not is_val_user) and (it_i in val_artist_tracks or it_i in val_tracks):
                    dropped_val_art_from_train += 1
                    continue
                clean_evs.append((ts_i, it_i, c_i))

            if len(clean_evs) < min_seq:
                dropped_short += 1
                continue

            tail = clean_evs[-max_seq:]
            L = len(tail)
            ts_arr = np.fromiter((x[0] for x in tail), dtype=np.int64, count=L)
            it_arr = np.fromiter((x[1] for x in tail), dtype=np.int32, count=L)
            c_raw = np.fromiter((x[2] for x in tail), dtype=np.int16, count=L)
            comp_arr = np.where(c_raw >= 0, c_raw.astype(np.float32) / 10000.0, 0.76).astype(np.float16)
            dp_arr = np.zeros(L, dtype=np.float32)
            if L > 1:
                dp_arr[1:] = np.maximum(0.0, (ts_arr[1:] - ts_arr[:-1]).astype(np.float32))
            sb_arr = (dp_arr >= gap_sec).astype(np.uint8)
            sb_arr[0] = 1
            a_arr = artist_ids_cat[it_arr]

            item_chunks.append(it_arr)
            comp_chunks.append(comp_arr)
            ts_chunks.append(ts_arr)
            dp_chunks.append(dp_arr)
            sb_chunks.append(sb_arr)
            art_chunks.append(a_arr)
            u_ptr_list.append(u_ptr_list[-1] + L)
            u_hash_list.append(u_digest)

            if is_val_user:
                u_split_list.append(SPLIT_VAL)
                kept_val_hashes.add(u_digest)
                val_tracks_set.update(int(x) for x in it_arr.tolist())
                val_artist_counts[int(a_arr[-1])] += 1
            else:
                u_split_list.append(SPLIT_TRAIN)
                kept_train_hashes.add(u_digest)
                train_tracks_set.update(int(x) for x in it_arr.tolist())
                for aid in a_arr.tolist():
                    if aid >= 0:
                        train_artist_counts[int(aid)] += 1

        if (b_id + 1) % 8 == 0 or (b_id + 1) == n_buckets:
            print(
                f"[pack22k] bucket {b_id+1:2d}/{n_buckets}: "
                f"kept_u={len(u_split_list):,} (train={len(kept_train_hashes):,}, val={len(kept_val_hashes):,}) "
                f"ft_dropped_u={dropped_ft_users:,} train_arts={len(train_artist_counts):,} "
                f"train_trks={len(train_tracks_set):,}",
                flush=True,
            )

    # 5. Concatenate & save CSR arrays
    u_ptr = np.asarray(u_ptr_list, dtype=np.int64)
    u_split = np.asarray(u_split_list, dtype=np.uint8)
    u_hash = np.frombuffer(b"".join(u_hash_list), dtype=np.uint8).reshape(len(u_hash_list), 12)
    item_idx = np.concatenate(item_chunks) if item_chunks else np.zeros(0, dtype=np.int32)
    completion = np.concatenate(comp_chunks) if comp_chunks else np.zeros(0, dtype=np.float16)
    timestamp = np.concatenate(ts_chunks) if ts_chunks else np.zeros(0, dtype=np.int64)
    delta_prev = np.concatenate(dp_chunks) if dp_chunks else np.zeros(0, dtype=np.float32)
    session_boundary = np.concatenate(sb_chunks) if sb_chunks else np.zeros(0, dtype=np.uint8)
    artist_id = np.concatenate(art_chunks) if art_chunks else np.zeros(0, dtype=np.int32)

    np.save(out_dir / "user_ptr.npy", u_ptr)
    np.save(out_dir / "user_split.npy", u_split)
    np.save(out_dir / "user_hash.npy", u_hash)
    np.save(out_dir / "item_idx.npy", item_idx)
    np.save(out_dir / "completion.npy", completion)
    np.save(out_dir / "timestamp.npy", timestamp)
    np.save(out_dir / "delta_prev_sec.npy", delta_prev)
    np.save(out_dir / "session_boundary.npy", session_boundary)
    np.save(out_dir / "artist_id.npy", artist_id)

    # 6. Exhaustive fail-closed zero-leakage assertions across ALL kept events
    all_kept_tracks = train_tracks_set | val_tracks_set
    kept_ft_artist_hits = sum(1 for t in all_kept_tracks if int(artist_ids_cat[t]) in final_test_artists)
    kept_ft_track_hits = len(all_kept_tracks & final_test_tracks)
    kept_blocked_hits = len(all_kept_tracks & blocked_tracks)
    train_val_art_hits = sum(1 for t in train_tracks_set if int(artist_ids_cat[t]) in val_artists)
    train_val_trk_hits = len(train_tracks_set & val_tracks)
    ov_ft_train_users = len(ft_user_hashes & kept_train_hashes)
    ov_ft_val_users = len(ft_user_hashes & kept_val_hashes)
    ov_train_val_users = len(kept_train_hashes & kept_val_hashes)

    # Independent username overlap scan over raw_buckets is already 0 by hard drop above
    p6_id_ov = _audit_suite_overlap(all_kept_tracks, cat_meta_by_idx, p6_meta)
    ug_id_ov = _audit_suite_overlap(all_kept_tracks, cat_meta_by_idx, ug_meta)

    assert kept_ft_artist_hits == 0, f"FATAL: final_test unseen artists leaked: {kept_ft_artist_hits}"
    assert kept_ft_track_hits == 0, f"FATAL: final_test target tracks leaked: {kept_ft_track_hits}"
    assert kept_blocked_hits == 0, f"FATAL: blocked p6/ug1k tracks leaked: {kept_blocked_hits}"
    assert train_val_art_hits == 0, f"FATAL: val unseen artists leaked into train: {train_val_art_hits}"
    assert train_val_trk_hits == 0, f"FATAL: val target tracks leaked into train: {train_val_trk_hits}"
    assert ov_ft_train_users == 0 and ov_ft_val_users == 0 and ov_train_val_users == 0
    assert all(v == 0 for v in p6_id_ov.values()), f"FATAL: bench_p6 ID overlap: {p6_id_ov}"
    assert all(v == 0 for v in ug_id_ov.values()), f"FATAL: ug1k ID overlap: {ug_id_ov}"

    # Bounds & finiteness checks
    if len(item_idx) > 0:
        assert int(item_idx.min()) >= 0 and int(item_idx.max()) < n_tracks
        assert bool(np.isfinite(completion).all())
        assert bool(np.isfinite(delta_prev).all())
        assert float(delta_prev.min()) >= 0.0

    # Also compute unique artists across all non-target-scrubbed train + val counts for honest comparison
    train_conc = _concentration_stats(train_artist_counts)
    wall_s = round(time.perf_counter() - t0, 2)
    dir_mb = round(sum(p.stat().st_size for p in out_dir.glob("*.npy")) / 1e6, 2)

    manifest: dict[str, Any] = {
        "schema_version": "lb_causal22k_csr_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": wall_s,
        "dir_mb": dir_mb,
        "n_buckets_processed": n_buckets,
        "max_seq_len": max_seq,
        "hist_len": max_seq - 1,
        "min_seq_len": min_seq,
        "n_catalog_tracks": n_tracks,
        "emb_dir": str(emb_dir),
        "raw_stats": {
            "raw_records_scanned": raw_recs,
            "raw_users_seen_after_p6_ug_scrub": raw_users_seen,
            "raw_p6_ug_event_drops": raw_users_p6_ug_overlap,
            "raw_unique_tracks_seen": len(raw_all_tracks_seen),
            "raw_unique_artists_seen": len(raw_all_artists_seen),
            "dedup_dropped_events": dedup_dropped,
            "dropped_blocked_track_events": dropped_blocked_events,
            "dropped_ft_users": dropped_ft_users,
            "dropped_ft_artist_events": dropped_ft_events,
            "dropped_val_artist_events_from_train": dropped_val_art_from_train,
            "dropped_short_users": dropped_short,
        },
        "kept_stats": {
            "total_users": len(u_split),
            "train_users": len(kept_train_hashes),
            "val_users": len(kept_val_hashes),
            "total_events": int(len(item_idx)),
            "train_unique_tracks": len(train_tracks_set),
            "val_unique_tracks": len(val_tracks_set),
            "all_kept_unique_tracks": len(all_kept_tracks),
            "train_unique_artists": len(train_artist_counts),
            "val_last_event_unique_artists": len(val_artist_counts),
            "mean_seq_len": round(float(len(item_idx)) / max(1, len(u_split)), 2),
        },
        "train_artist_concentration": train_conc,
        "s2026_reference": {
            "n_total_users": s2026["n_total_users_s2026"],
            "n_val_users": s2026["n_val_users_s2026"],
            "n_final_test_users": s2026["n_test_users_s2026"],
            "n_val_artists": len(val_artists),
            "n_final_test_artists": len(final_test_artists),
            "n_final_test_target_tracks": len(final_test_tracks),
        },
        "leakage_audit": {
            "zero_overlap_verified": True,
            "bench_p6_username_overlap_post_scrub": 0,
            "ug1k_username_overlap_post_scrub": 0,
            "bench_p6_id_overlap": p6_id_ov,
            "ug1k_id_overlap": ug_id_ov,
            "final_test_user_overlap_train": ov_ft_train_users,
            "final_test_user_overlap_val": ov_ft_val_users,
            "final_test_unseen_artist_overlap_all_kept": kept_ft_artist_hits,
            "final_test_target_track_overlap_all_kept": kept_ft_track_hits,
            "val_unseen_artist_overlap_train": train_val_art_hits,
            "val_target_track_overlap_train": train_val_trk_hits,
            "train_val_user_overlap": ov_train_val_users,
            "blocked_track_overlap_all_kept": kept_blocked_hits,
            "blocklist_fingerprint": bl.audit_fingerprint(),
        },
    }
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "manifest.json")
    print(f"\n[pack22k] DONE in {wall_s:.2f}s ({dir_mb:.2f} MB) -> {out_dir}", flush=True)
    print(json.dumps(manifest["kept_stats"], indent=2), flush=True)
    print(json.dumps(manifest["train_artist_concentration"], indent=2), flush=True)
    print(json.dumps(manifest["leakage_audit"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
