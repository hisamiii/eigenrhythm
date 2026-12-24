#!/usr/bin/env python3
"""Emergency wave0_multi_source_mega re-pack: memory-efficient vectorized filter.

Fixes plane-1 P0-CORRUPT defects from docs/V6E1_TRAINING_DISASSEMBLY.md:
  - Drops users with < `min_seq_len` (default 4, matching trainer) clean events.
  - Recomputes ALL derived causal signals per kept user (`delta_prev_sec`,
    `session_boundary`, `plays_so_far_*`, `sessions_so_far_track`, `same_session_30m`,
    `log_dt_prev`, `rel_age_days`, `prev_is_skip_proxy`, `is_skip_proxy`,
    `causal_completion_v2`, `causal_engagement_tier`, `completion_v2`,
    `engagement_tier`, `is_one_and_done_90d_target`, `play_count_prior`,
    `sticky_flag`, `one_and_done_flag`, `rapid_advance_skip_flag`,
    `target_rapid_advance_skip_flag`) using `compute_graded_engagement_v2`
    (single source of truth in `pack_multi_source_taste_v2.py`).
  - Sets `zero_overlap_verified=True` ONLY after filtering, recomputing derived
    signals, and verifying 0 remaining contamination in explicit ID spaces.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist  # noqa: E402
from pack_multi_source_taste_v2 import (  # noqa: E402
    SESSION_GAP_SEC,
    build_catalog_lookup,
    compute_graded_engagement_v2,
)

SRC = _REPO_ROOT / "outputs/wave0_multi_source_mega/shards"
DST = _REPO_ROOT / "outputs/wave0_multi_source_mega/shards_clean"
BAK = _REPO_ROOT / "outputs/wave0_multi_source_mega/shards_contaminated_backup"

SPLIT_TRAIN = 0
SPLIT_VAL = 1
DEFAULT_MIN_SEQ_LEN = 4
CHUNK = 10_000_000

DERIVED_SIGNAL_SPECS: tuple[tuple[str, Any], ...] = (
    ("delta_prev_sec", np.float32),
    ("session_boundary", np.uint8),
    ("same_session_30m", np.uint8),
    ("log_dt_prev", np.float32),
    ("rel_age_days", np.float32),
    ("prev_is_skip_proxy", np.uint8),
    ("plays_so_far_track", np.int32),
    ("plays_so_far_artist", np.int32),
    ("sessions_so_far_track", np.int32),
    ("causal_completion_v2", np.float16),
    ("causal_engagement_tier", np.int8),
    ("dt_next_sec", np.float32),
    ("is_skip_proxy", np.uint8),
    ("completion_v2", np.float16),
    ("engagement_tier", np.int8),
    ("is_one_and_done_90d_target", np.uint8),
    ("play_count_prior", np.int32),
    ("sticky_flag", np.uint8),
    ("one_and_done_flag", np.uint8),
    ("rapid_advance_skip_flag", np.uint8),
    ("target_rapid_advance_skip_flag", np.uint8),
)


def recompute_derived_signals_for_shards(
    dst_dir: Path,
    *,
    session_gap_sec: float = SESSION_GAP_SEC,
) -> dict[str, int]:
    """Recompute every derived causal signal array in-place inside `dst_dir` from filtered base arrays.

    Required base arrays: `user_ptr.npy`, `user_split.npy`, `item_idx.npy`, `artist_id.npy`,
    `timestamp.npy`, `source_id.npy` (optional `completion.npy`, `explicit_feedback.npy`).
    """
    user_ptr = np.load(dst_dir / "user_ptr.npy")
    user_split = np.load(dst_dir / "user_split.npy")
    n_users = int(len(user_split))
    n_events = int(user_ptr[-1]) if n_users > 0 else 0

    item_idx = np.load(dst_dir / "item_idx.npy", mmap_mode="r")
    artist_id = np.load(dst_dir / "artist_id.npy", mmap_mode="r")
    timestamp = np.load(dst_dir / "timestamp.npy", mmap_mode="r")
    source_id = (
        np.load(dst_dir / "source_id.npy", mmap_mode="r")
        if (dst_dir / "source_id.npy").is_file()
        else None
    )
    completion_v1 = (
        np.load(dst_dir / "completion.npy", mmap_mode="r")
        if (dst_dir / "completion.npy").is_file()
        else None
    )
    explicit_fb = (
        np.load(dst_dir / "explicit_feedback.npy", mmap_mode="r")
        if (dst_dir / "explicit_feedback.npy").is_file()
        else None
    )

    # Write to temporary memmaps then atomically replace each derived `.npy`.
    out_mms: dict[str, tuple[Path, np.ndarray]] = {}
    for name, dt in DERIVED_SIGNAL_SPECS:
        tmp_p = dst_dir / f".tmp_{name}.npy"
        out_mms[name] = (tmp_p, np.lib.format.open_memmap(tmp_p, mode="w+", dtype=dt, shape=(n_events,)))

    stats = {
        "n_users_recomputed": n_users,
        "n_events_recomputed": n_events,
        "n_skip_proxy": 0,
        "n_sticky": 0,
        "n_oad_90d": 0,
    }

    for u in range(n_users):
        s, e = int(user_ptr[u]), int(user_ptr[u + 1])
        L = e - s
        if L <= 0:
            continue
        it_u = np.asarray(item_idx[s:e], dtype=np.int32)
        ar_u = np.asarray(artist_id[s:e], dtype=np.int32)
        ts_u = np.asarray(timestamp[s:e], dtype=np.int64)
        sr_u = (
            np.asarray(source_id[s:e], dtype=np.uint8)
            if source_id is not None
            else np.zeros(L, dtype=np.uint8)
        )
        cp_u = np.asarray(completion_v1[s:e], dtype=np.float16) if completion_v1 is not None else None
        fb_u = np.asarray(explicit_fb[s:e], dtype=np.int8) if explicit_fb is not None else None
        is_train = int(user_split[u]) == SPLIT_TRAIN

        dp_u = np.zeros(L, dtype=np.float32)
        sb_u = np.zeros(L, dtype=np.uint8)
        sb_u[0] = 1
        if L >= 2:
            diffs = np.maximum(ts_u[1:] - ts_u[:-1], 0).astype(np.float32)
            dp_u[1:] = diffs
            sb_u[1:] = (diffs >= float(session_gap_sec)).astype(np.uint8)

        sig = compute_graded_engagement_v2(
            item_idx=it_u,
            artist_id=ar_u,
            timestamp=ts_u,
            source_id=sr_u,
            explicit_feedback=fb_u,
            delta_prev_sec=dp_u,
            completion_v1=cp_u,
            is_train=is_train,
            session_gap_sec=float(session_gap_sec),
        )
        out_mms["delta_prev_sec"][1][s:e] = dp_u
        out_mms["session_boundary"][1][s:e] = sb_u
        for name, _dt in DERIVED_SIGNAL_SPECS:
            if name in ("delta_prev_sec", "session_boundary"):
                continue
            out_mms[name][1][s:e] = sig[name]

        stats["n_skip_proxy"] += int(sig["is_skip_proxy"].sum())
        stats["n_sticky"] += int(sig["sticky_flag"].sum())
        stats["n_oad_90d"] += int(sig["is_one_and_done_90d_target"].sum())

    for name, (tmp_p, mm) in out_mms.items():
        mm.flush()
        del mm
        tmp_p.replace(dst_dir / f"{name}.npy")

    return stats


def filter_and_repack_arrays(
    src_dir: Path,
    dst_dir: Path,
    *,
    artist_ids_cat: np.ndarray,
    all_blocked_tracks: set[int],
    train_only_blocked: set[int],
    aligned_ft_artists: set[int],
    aligned_val_artists: set[int],
    ft_track_indices: set[int],
    min_seq_len: int = DEFAULT_MIN_SEQ_LEN,
    session_gap_sec: float = SESSION_GAP_SEC,
    chunk_size: int = CHUNK,
) -> dict[str, Any]:
    """Filter shard events & users (`< min_seq_len` dropped) and recompute all derived causal signals."""
    if min_seq_len < 1:
        raise ValueError(f"min_seq_len must be >= 1, got {min_seq_len}")
    all_blocked_arr = np.array(sorted(all_blocked_tracks), dtype=np.int32)
    train_only_arr = np.array(sorted(train_only_blocked), dtype=np.int32)
    ft_artist_arr = np.array(sorted(aligned_ft_artists), dtype=np.int32)
    val_artist_arr = np.array(sorted(aligned_val_artists), dtype=np.int32)
    ft_tracks_arr = np.array(sorted(ft_track_indices), dtype=np.int32)

    user_ptr = np.load(src_dir / "user_ptr.npy")
    user_hash = np.load(src_dir / "user_hash.npy", mmap_mode="r")
    user_split = np.load(src_dir / "user_split.npy", mmap_mode="r")
    n_users = len(user_hash)
    n_events = int(user_ptr[-1])

    item_idx_mmap = np.load(src_dir / "item_idx.npy", mmap_mode="r")
    event_user = np.empty(n_events, dtype=np.int32)
    event_blocked_all = np.empty(n_events, dtype=bool)
    event_blocked_train = np.empty(n_events, dtype=bool)
    last_non_blocked = np.full(n_users, -1, dtype=np.int32)

    all_event_indices = np.arange(n_events, dtype=np.int32)
    for cs in range(0, n_events, chunk_size):
        ce = min(cs + chunk_size, n_events)
        chunk_items = np.asarray(item_idx_mmap[cs:ce], dtype=np.int32)
        chunk_user = np.searchsorted(user_ptr, all_event_indices[cs:ce], side="right") - 1
        np.clip(chunk_user, 0, max(0, n_users - 1), out=chunk_user)
        event_user[cs:ce] = chunk_user.astype(np.int32)
        event_blocked_all[cs:ce] = np.isin(chunk_items, all_blocked_arr)
        event_blocked_train[cs:ce] = np.isin(chunk_items, train_only_arr)
        non_blocked_idx = np.where(~event_blocked_all[cs:ce], all_event_indices[cs:ce], -1)
        np.maximum.at(last_non_blocked, chunk_user, non_blocked_idx)
    del all_event_indices

    has_events = last_non_blocked >= 0
    last_item = np.full(n_users, -1, dtype=np.int32)
    last_item[has_events] = np.asarray(item_idx_mmap[last_non_blocked[has_events]], dtype=np.int32)
    last_aid = np.full(n_users, -1, dtype=np.int32)
    last_aid[has_events] = artist_ids_cat[last_item[has_events]]

    is_ft_artist = np.isin(last_aid, ft_artist_arr)
    is_ft_track = np.isin(last_item, ft_tracks_arr)
    is_val_artist = np.isin(last_aid, val_artist_arr)

    drop_user = ~has_events | is_ft_artist | is_ft_track
    new_split = np.where(is_val_artist & ~drop_user, SPLIT_VAL, SPLIT_TRAIN).astype(np.uint8)

    user_dropped = drop_user[event_user]
    user_is_train = new_split[event_user] == SPLIT_TRAIN
    prelim_events = ~user_dropped & ~event_blocked_all & ~(user_is_train & event_blocked_train)

    user_clean_count = np.zeros(n_users, dtype=np.int32)
    np.add.at(user_clean_count, event_user[prelim_events], 1)

    # Drop short users (< min_seq_len, e.g. 1..3 events the trainer cannot sample)
    short_user_mask = (~drop_user) & (user_clean_count < int(min_seq_len))
    n_dropped_short = int(short_user_mask.sum())
    clean_users = (~drop_user) & (user_clean_count >= int(min_seq_len))
    clean_events = prelim_events & clean_users[event_user]
    n_clean_events = int(clean_events.sum())
    n_clean_users = int(clean_users.sum())

    n_dropped_ft = int(drop_user.sum())
    old_train_new_val = int(((user_split == SPLIT_TRAIN) & (new_split == SPLIT_VAL) & clean_users).sum())
    old_val_new_train = int(((user_split == SPLIT_VAL) & (new_split == SPLIT_TRAIN) & clean_users).sum())

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)

    clean_user_indices = np.where(clean_users)[0]
    new_user_ptr = np.zeros(len(clean_user_indices) + 1, dtype=np.int64)
    new_user_ptr[1:] = np.cumsum(user_clean_count[clean_user_indices].astype(np.int64))

    derived_names = {f"{n}.npy" for n, _ in DERIVED_SIGNAL_SPECS}
    for f in sorted(src_dir.glob("*.npy")):
        name = f.name
        if name in derived_names:
            continue  # recomputed causally from filtered base arrays below
        if name == "user_ptr.npy":
            np.save(dst_dir / name, new_user_ptr)
        elif name == "user_hash.npy":
            np.save(dst_dir / name, user_hash[clean_users])
        elif name == "user_split.npy":
            np.save(dst_dir / name, new_split[clean_users])
        else:
            arr = np.load(f, mmap_mode="r")
            if len(arr) == n_events:
                out = np.lib.format.open_memmap(dst_dir / name, mode="w+", dtype=arr.dtype, shape=(n_clean_events,))
                out_idx = 0
                for cs in range(0, n_events, chunk_size):
                    ce = min(cs + chunk_size, n_events)
                    chunk_mask = clean_events[cs:ce]
                    chunk_data = np.asarray(arr[cs:ce])[chunk_mask]
                    out[out_idx : out_idx + len(chunk_data)] = chunk_data
                    out_idx += len(chunk_data)
                out.flush()
                del out
            elif len(arr) == n_users:
                np.save(dst_dir / name, arr[clean_users])
            else:
                shutil.copy(f, dst_dir / name)

    recomp_stats = recompute_derived_signals_for_shards(dst_dir, session_gap_sec=session_gap_sec)

    return {
        "n_users": n_clean_users,
        "n_events": n_clean_events,
        "n_train_users": int((new_split[clean_users] == SPLIT_TRAIN).sum()),
        "n_val_users": int((new_split[clean_users] == SPLIT_VAL).sum()),
        "n_dropped_ft_last_artist": n_dropped_ft,
        "n_dropped_short_users": n_dropped_short,
        "min_seq_len": int(min_seq_len),
        "n_reclassified_train_to_val": old_train_new_val,
        "n_reclassified_val_to_train": old_val_new_train,
        "original_n_users": int(n_users),
        "original_n_events": int(n_events),
        "derived_signals_recomputed": True,
        "recompute_stats": recomp_stats,
    }


def main() -> int:
    t0 = time.time()
    print("=== wave0 repack: pre-allocated vectorized filter + causal signal recompute ===", flush=True)

    data_dir = _REPO_ROOT / "data"
    lb_dir = _REPO_ROOT / "outputs/lb_user_scale"
    emb_dir = _REPO_ROOT / "data/wave4_v231_polish_embeddings"
    w34_path = lb_dir / "stage2_wide_pairs/wave34_train_manifest.json"

    print("[1/5] building catalog...", flush=True)
    blocklist = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        lb_dir=lb_dir,
        require_sealed_mpd=True,
        require_s2026_final_test=True,
    )
    cat = build_catalog_lookup(data_dir, emb_dir, blocklist, wave34_manifest_path=w34_path)

    artist_ids_cat = cat["artist_ids_cat"]
    blocked_tracks = set(cat["blocked_tracks"])
    ft_artist_tracks = set(cat.get("ft_artist_tracks", set()))
    val_artist_tracks = set(cat.get("val_artist_tracks", set()))
    ft_track_indices = {int(x) for x in blocklist.final_test_track_indices}
    aligned_ft_artists = {int(x) for x in blocklist.final_test_artist_ids}
    aligned_val_artists = {int(x) for x in blocklist.val_artist_ids}

    all_blocked_tracks = blocked_tracks | ft_artist_tracks | ft_track_indices
    train_only_blocked = val_artist_tracks | {int(x) for x in blocklist.val_track_indices}

    print("[2/5] filtering events, dropping <4-event users, and recomputing derived causal signals...", flush=True)
    repack_info = filter_and_repack_arrays(
        SRC,
        DST,
        artist_ids_cat=artist_ids_cat,
        all_blocked_tracks=all_blocked_tracks,
        train_only_blocked=train_only_blocked,
        aligned_ft_artists=aligned_ft_artists,
        aligned_val_artists=aligned_val_artists,
        ft_track_indices=ft_track_indices,
        min_seq_len=DEFAULT_MIN_SEQ_LEN,
    )

    with open(SRC / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest["n_users"] = repack_info["n_users"]
    manifest["n_events"] = repack_info["n_events"]
    manifest["n_train_users"] = repack_info["n_train_users"]
    manifest["n_val_users"] = repack_info["n_val_users"]
    manifest["repack"] = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reason": "P0-1 artist-id alignment + plane-1 causal signal recompute + <4-event user drop",
        **repack_info,
    }
    manifest["zero_overlap_verified"] = False
    with open(DST / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[3/5] verifying catalog-space item_idx/artist_id integrity...", flush=True)
    all_blocked_arr = np.array(sorted(all_blocked_tracks), dtype=np.int32)
    train_only_arr = np.array(sorted(train_only_blocked), dtype=np.int32)
    clean_item_idx = np.load(DST / "item_idx.npy", mmap_mode="r")
    clean_user_split = np.load(DST / "user_split.npy", mmap_mode="r")
    clean_user_ptr = np.load(DST / "user_ptr.npy")
    n_clean_total = len(clean_item_idx)

    # Assert every kept user has >= DEFAULT_MIN_SEQ_LEN events
    if len(clean_user_ptr) > 1:
        user_lens = np.diff(clean_user_ptr)
        if int(user_lens.min()) < DEFAULT_MIN_SEQ_LEN:
            print(f"  FAIL: user length {int(user_lens.min())} < {DEFAULT_MIN_SEQ_LEN}", flush=True)
            return 1

    verify_all_count = 0
    verify_train_val_count = 0
    for cs in range(0, n_clean_total, CHUNK):
        ce = min(cs + CHUNK, n_clean_total)
        chunk_items = np.asarray(clean_item_idx[cs:ce], dtype=np.int32)
        verify_all_count += int(np.isin(chunk_items, all_blocked_arr).sum())
        chunk_user = np.searchsorted(clean_user_ptr, np.arange(cs, ce, dtype=np.int32), side="right") - 1
        np.clip(chunk_user, 0, len(clean_user_split) - 1, out=chunk_user)
        train_mask = clean_user_split[chunk_user] == SPLIT_TRAIN
        verify_train_val_count += int((np.isin(chunk_items, train_only_arr) & train_mask).sum())

    print(f"  catalog-space blocked remaining: {verify_all_count}", flush=True)
    print(f"  catalog-space train-val leakage: {verify_train_val_count}", flush=True)
    if verify_all_count > 0 or verify_train_val_count > 0:
        print("  FAIL: contamination remains!", flush=True)
        return 1

    manifest["verification_id_space"] = "catalog_space_item_idx_only"
    manifest["zero_overlap_verified"] = True
    with open(DST / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[4/5] atomic replace with timestamped backup...", flush=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    bak_versioned = BAK.parent / f"shards_backup_{timestamp}"
    if bak_versioned.exists():
        print(f"  ERROR: backup dir {bak_versioned} already exists -- refusing to overwrite", flush=True)
        return 1
    shutil.move(str(SRC), str(bak_versioned))
    shutil.move(str(DST), str(SRC))
    print(f"[5/5] complete in {time.time() - t0:.1f}s | backup={bak_versioned}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
