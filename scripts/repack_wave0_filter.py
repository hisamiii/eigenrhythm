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

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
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
REPACK_SCHEMA_VERSION = 2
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


def _recompute_user_range_worker(
    dst_dir_str: str,
    u_start: int,
    u_end: int,
    session_gap_sec: float,
) -> dict[str, int]:
    """Recompute derived causal signals for disjoint user range `[u_start, u_end)` into `.tmp_*.npy`."""
    dst_dir = Path(dst_dir_str)
    user_ptr = np.load(dst_dir / "user_ptr.npy", mmap_mode="r")
    user_split = np.load(dst_dir / "user_split.npy", mmap_mode="r")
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

    out_mms: dict[str, np.ndarray] = {
        name: np.load(dst_dir / f".tmp_{name}.npy", mmap_mode="r+")
        for name, _dt in DERIVED_SIGNAL_SPECS
    }

    n_skip = 0
    n_sticky = 0
    n_oad = 0
    n_ev = 0

    for u in range(u_start, u_end):
        s, e = int(user_ptr[u]), int(user_ptr[u + 1])
        L = e - s
        if L <= 0:
            continue
        n_ev += L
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
        out_mms["delta_prev_sec"][s:e] = dp_u
        out_mms["session_boundary"][s:e] = sb_u
        for name, _dt in DERIVED_SIGNAL_SPECS:
            if name in ("delta_prev_sec", "session_boundary"):
                continue
            out_mms[name][s:e] = sig[name]

        n_skip += int(sig["is_skip_proxy"].sum())
        n_sticky += int(sig["sticky_flag"].sum())
        n_oad += int(sig["is_one_and_done_90d_target"].sum())

    for mm in out_mms.values():
        mm.flush()
    return {
        "n_users": u_end - u_start,
        "n_events": n_ev,
        "n_skip_proxy": n_skip,
        "n_sticky": n_sticky,
        "n_oad_90d": n_oad,
    }


def recompute_derived_signals_for_shards(
    dst_dir: Path,
    *,
    session_gap_sec: float = SESSION_GAP_SEC,
    workers: int = 1,
) -> dict[str, int]:
    """Recompute every derived causal signal array in-place inside `dst_dir` from filtered base arrays.

    Required base arrays: `user_ptr.npy`, `user_split.npy`, `item_idx.npy`, `artist_id.npy`,
    `timestamp.npy`, `source_id.npy` (optional `completion.npy`, `explicit_feedback.npy`).
    """
    user_ptr = np.load(dst_dir / "user_ptr.npy")
    user_split = np.load(dst_dir / "user_split.npy")
    n_users = int(len(user_split))
    n_events = int(user_ptr[-1]) if n_users > 0 else 0

    # Pre-create temporary memmaps so workers can write strictly disjoint `[user_ptr[u0]:user_ptr[u1])` slices.
    tmp_paths: dict[str, Path] = {}
    for name, dt in DERIVED_SIGNAL_SPECS:
        tmp_p = dst_dir / f".tmp_{name}.npy"
        mm = np.lib.format.open_memmap(tmp_p, mode="w+", dtype=dt, shape=(n_events,))
        mm.flush()
        del mm
        tmp_paths[name] = tmp_p

    stats = {
        "n_users_recomputed": n_users,
        "n_events_recomputed": n_events,
        "n_skip_proxy": 0,
        "n_sticky": 0,
        "n_oad_90d": 0,
    }

    eff_workers = max(1, int(workers))
    if n_users > 0:
        if eff_workers == 1 or n_users < 4096:
            part = _recompute_user_range_worker(str(dst_dir), 0, n_users, float(session_gap_sec))
            stats["n_skip_proxy"] += part["n_skip_proxy"]
            stats["n_sticky"] += part["n_sticky"]
            stats["n_oad_90d"] += part["n_oad_90d"]
        else:
            n_chunks = min(n_users, eff_workers * 4)
            edges = np.linspace(0, n_users, num=n_chunks + 1, dtype=np.int64).tolist()
            ranges = [(int(edges[i]), int(edges[i + 1])) for i in range(n_chunks) if edges[i] < edges[i + 1]]
            with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                futs = [
                    pool.submit(_recompute_user_range_worker, str(dst_dir), u0, u1, float(session_gap_sec))
                    for u0, u1 in ranges
                ]
                for fut in futs:
                    part = fut.result()
                    stats["n_skip_proxy"] += part["n_skip_proxy"]
                    stats["n_sticky"] += part["n_sticky"]
                    stats["n_oad_90d"] += part["n_oad_90d"]

    for name, tmp_p in tmp_paths.items():
        tmp_p.replace(dst_dir / f"{name}.npy")

    return stats


def verify_repacked_shards(
    shards_dir: Path,
    *,
    min_seq_len: int = DEFAULT_MIN_SEQ_LEN,
    session_gap_sec: float = SESSION_GAP_SEC,
    require_manifest_v2: bool = False,
    chunk_users: int = 16384,
) -> dict[str, Any]:
    """Fail-closed post-repack invariant verifier across 100% of users and events (never sampled)."""
    shards_dir = Path(shards_dir)
    if require_manifest_v2:
        man_p = shards_dir / "manifest.json"
        if not man_p.is_file():
            raise RuntimeError(f"FAIL-CLOSED: missing manifest.json in {shards_dir}")
        man = json.loads(man_p.read_text(encoding="utf-8"))
        if int(man.get("repack_version", 0)) < REPACK_SCHEMA_VERSION:
            raise RuntimeError(
                f"FAIL-CLOSED: stale shards repack_version={man.get('repack_version')!r} < {REPACK_SCHEMA_VERSION}"
            )
        if man.get("causal_signals_verified") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED: manifest causal_signals_verified={man.get('causal_signals_verified')!r} != True"
            )
        if man.get("zero_overlap_verified") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED: manifest zero_overlap_verified={man.get('zero_overlap_verified')!r} != True"
            )

    user_ptr = np.load(shards_dir / "user_ptr.npy")
    user_split = np.load(shards_dir / "user_split.npy")
    n_users = int(len(user_split))
    if len(user_ptr) != n_users + 1 or int(user_ptr[0]) != 0:
        raise RuntimeError(
            f"FAIL-CLOSED: invalid user_ptr shape={user_ptr.shape} vs n_users={n_users}, ptr[0]={user_ptr[0]}"
        )
    n_events = int(user_ptr[-1])
    user_lens = np.diff(user_ptr) if n_users > 0 else np.zeros(0, dtype=np.int64)
    if n_users > 0 and int(user_lens.min()) < 0:
        raise RuntimeError("FAIL-CLOSED: user_ptr is not monotonically non-decreasing")
    users_lt_min = int((user_lens < int(min_seq_len)).sum()) if n_users > 0 else 0
    min_len_obs = int(user_lens.min()) if n_users > 0 else 0

    ts = np.load(shards_dir / "timestamp.npy", mmap_mode="r")
    dp = np.load(shards_dir / "delta_prev_sec.npy", mmap_mode="r")
    sb = np.load(shards_dir / "session_boundary.npy", mmap_mode="r")
    p_track = np.load(shards_dir / "plays_so_far_track.npy", mmap_mode="r")
    p_prior = np.load(shards_dir / "play_count_prior.npy", mmap_mode="r")
    prev_skip = np.load(shards_dir / "prev_is_skip_proxy.npy", mmap_mode="r")
    is_skip = np.load(shards_dir / "is_skip_proxy.npy", mmap_mode="r")
    rapid_skip = np.load(shards_dir / "rapid_advance_skip_flag.npy", mmap_mode="r")
    target_rapid_skip = np.load(shards_dir / "target_rapid_advance_skip_flag.npy", mmap_mode="r")
    oad_flag = np.load(shards_dir / "one_and_done_flag.npy", mmap_mode="r")
    oad_target = np.load(shards_dir / "is_one_and_done_90d_target.npy", mmap_mode="r")
    log_dt = np.load(shards_dir / "log_dt_prev.npy", mmap_mode="r")
    rel_age = np.load(shards_dir / "rel_age_days.npy", mmap_mode="r")
    c_comp = np.load(shards_dir / "causal_completion_v2.npy", mmap_mode="r")
    comp = np.load(shards_dir / "completion_v2.npy", mmap_mode="r")

    for label, arr in (
        ("timestamp", ts),
        ("delta_prev_sec", dp),
        ("session_boundary", sb),
        ("plays_so_far_track", p_track),
        ("play_count_prior", p_prior),
        ("prev_is_skip_proxy", prev_skip),
        ("is_skip_proxy", is_skip),
        ("rapid_advance_skip_flag", rapid_skip),
        ("target_rapid_advance_skip_flag", target_rapid_skip),
        ("one_and_done_flag", oad_flag),
        ("is_one_and_done_90d_target", oad_target),
    ):
        if len(arr) != n_events:
            raise RuntimeError(f"FAIL-CLOSED: length mismatch for {label}: {len(arr)} != n_events={n_events}")

    dp_mismatch_events = 0
    dp_mismatch_users = 0
    sb_mismatch_events = 0
    prior_mismatch_events = 0
    rapid_mismatch_events = 0
    target_rapid_mismatch_events = 0
    oad_alias_mismatch_events = 0
    val_oad_nonzero = 0
    nonfinite_events = 0

    for u0 in range(0, n_users, max(1, int(chunk_users))):
        u1 = min(u0 + max(1, int(chunk_users)), n_users)
        s0, e1 = int(user_ptr[u0]), int(user_ptr[u1])
        if e1 <= s0:
            continue
        rel_starts = (user_ptr[u0:u1] - s0).astype(np.int64)
        ts_c = np.asarray(ts[s0:e1], dtype=np.int64)
        dp_c = np.asarray(dp[s0:e1], dtype=np.float32)
        sb_c = np.asarray(sb[s0:e1], dtype=np.uint8)

        exp_dp = np.empty(e1 - s0, dtype=np.float32)
        exp_dp[0] = 0.0
        if (e1 - s0) >= 2:
            exp_dp[1:] = np.maximum(ts_c[1:] - ts_c[:-1], 0).astype(np.float32)
        exp_dp[rel_starts] = 0.0
        exp_sb = (exp_dp >= float(session_gap_sec)).astype(np.uint8)
        exp_sb[rel_starts] = 1

        dp_bad = (dp_c != exp_dp) | (~np.isfinite(dp_c))
        if np.any(dp_bad):
            dp_mismatch_events += int(dp_bad.sum())
            bad_pos = np.flatnonzero(dp_bad)
            bad_u = np.searchsorted(rel_starts, bad_pos, side="right") - 1
            dp_mismatch_users += int(np.unique(bad_u).size)

        sb_mismatch_events += int(np.sum(sb_c != exp_sb))
        pt_c = np.asarray(p_track[s0:e1], dtype=np.int32)
        pp_c = np.asarray(p_prior[s0:e1], dtype=np.int32)
        prior_mismatch_events += int(np.sum(pp_c != np.maximum(pt_c - 1, 0)))

        ps_c = np.asarray(prev_skip[s0:e1], dtype=np.uint8)
        is_c = np.asarray(is_skip[s0:e1], dtype=np.uint8)
        rapid_mismatch_events += int(np.sum(np.asarray(rapid_skip[s0:e1], dtype=np.uint8) != ps_c))
        target_rapid_mismatch_events += int(np.sum(np.asarray(target_rapid_skip[s0:e1], dtype=np.uint8) != is_c))

        oad_c = np.asarray(oad_flag[s0:e1], dtype=np.uint8)
        oadt_c = np.asarray(oad_target[s0:e1], dtype=np.uint8)
        oad_alias_mismatch_events += int(np.sum(oad_c != oadt_c))

        val_u_mask = np.asarray(user_split[u0:u1], dtype=np.uint8) == SPLIT_VAL
        if np.any(val_u_mask):
            val_lens = user_lens[u0:u1]
            ev_is_val = np.repeat(val_u_mask, val_lens)
            val_oad_nonzero += int(np.sum(oadt_c[ev_is_val] != 0))

        for farr in (dp_c, log_dt[s0:e1], rel_age[s0:e1], c_comp[s0:e1], comp[s0:e1]):
            nonfinite_events += int(np.sum(~np.isfinite(farr)))

    report = {
        "n_users_verified": n_users,
        "n_events_verified": n_events,
        "min_seq_len_required": int(min_seq_len),
        "min_seq_len_observed": min_len_obs,
        "users_lt_min_seq": users_lt_min,
        "delta_prev_mismatched_events": dp_mismatch_events,
        "delta_prev_mismatched_users": dp_mismatch_users,
        "session_boundary_mismatched_events": sb_mismatch_events,
        "play_count_prior_mismatched_events": prior_mismatch_events,
        "rapid_skip_mismatched_events": rapid_mismatch_events,
        "target_rapid_skip_mismatched_events": target_rapid_mismatch_events,
        "oad_alias_mismatched_events": oad_alias_mismatch_events,
        "val_oad_nonzero_events": val_oad_nonzero,
        "nonfinite_events": nonfinite_events,
        "repack_version": REPACK_SCHEMA_VERSION,
        "causal_signals_verified": (
            users_lt_min == 0
            and dp_mismatch_events == 0
            and sb_mismatch_events == 0
            and prior_mismatch_events == 0
            and rapid_mismatch_events == 0
            and target_rapid_mismatch_events == 0
            and oad_alias_mismatch_events == 0
            and val_oad_nonzero == 0
            and nonfinite_events == 0
        ),
    }
    if not report["causal_signals_verified"]:
        raise RuntimeError(f"FAIL-CLOSED: post-repack causal signal invariant check failed: {report}")
    return report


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
    workers: int = 1,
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

    recomp_stats = recompute_derived_signals_for_shards(
        dst_dir, session_gap_sec=session_gap_sec, workers=workers
    )
    causal_report = verify_repacked_shards(
        dst_dir, min_seq_len=min_seq_len, session_gap_sec=session_gap_sec, require_manifest_v2=False
    )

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
        "repack_version": REPACK_SCHEMA_VERSION,
        "causal_signals_verified": True,
        "recompute_stats": recomp_stats,
        "causal_verification": causal_report,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Repack wave0_multi_source_mega shards with causal signal recompute + verifier.")
    p.add_argument("--main-repo", type=Path, default=_REPO_ROOT, help="Repo root owning data/ and outputs/.")
    p.add_argument("--shards-dir", type=Path, default=None, help="Override shards dir (default: <main-repo>/outputs/wave0_multi_source_mega/shards).")
    p.add_argument("--min-seq-len", type=int, default=DEFAULT_MIN_SEQ_LEN)
    p.add_argument("--workers", type=int, default=min(16, max(1, os.cpu_count() or 1)))
    p.add_argument("--verify-only", action="store_true", help="Read-only full-shard causal + schema v2 verification.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    main_repo = args.main_repo.resolve()
    src_dir = args.shards_dir.resolve() if args.shards_dir is not None else (main_repo / "outputs/wave0_multi_source_mega/shards")

    if args.verify_only:
        rep = verify_repacked_shards(src_dir, min_seq_len=args.min_seq_len, require_manifest_v2=True)
        print(json.dumps(rep, indent=2), flush=True)
        return 0

    dst_dir = src_dir.parent / "shards_clean"
    bak_parent = src_dir.parent

    print("=== wave0 repack: pre-allocated vectorized filter + causal signal recompute (v2) ===", flush=True)

    data_dir = main_repo / "data"
    lb_dir = main_repo / "outputs/lb_user_scale"
    emb_dir = data_dir / "wave4_v231_polish_embeddings"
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

    print(
        f"[2/5] filtering events, dropping <{args.min_seq_len}-event users, and recomputing derived causal signals "
        f"(workers={args.workers})...",
        flush=True,
    )
    repack_info = filter_and_repack_arrays(
        src_dir,
        dst_dir,
        artist_ids_cat=artist_ids_cat,
        all_blocked_tracks=all_blocked_tracks,
        train_only_blocked=train_only_blocked,
        aligned_ft_artists=aligned_ft_artists,
        aligned_val_artists=aligned_val_artists,
        ft_track_indices=ft_track_indices,
        min_seq_len=args.min_seq_len,
        workers=args.workers,
    )

    with open(src_dir / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest["n_users"] = repack_info["n_users"]
    manifest["n_events"] = repack_info["n_events"]
    manifest["n_train_users"] = repack_info["n_train_users"]
    manifest["n_val_users"] = repack_info["n_val_users"]
    manifest["repack_version"] = REPACK_SCHEMA_VERSION
    manifest["causal_signals_verified"] = False
    manifest["repack"] = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reason": "P0-1 artist-id alignment + plane-1 causal signal recompute + <4-event user drop (v2)",
        **repack_info,
    }
    manifest["zero_overlap_verified"] = False
    with open(dst_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[3/5] verifying catalog-space item_idx/artist_id integrity + 100% causal signal parity...", flush=True)
    all_blocked_arr = np.array(sorted(all_blocked_tracks), dtype=np.int32)
    train_only_arr = np.array(sorted(train_only_blocked), dtype=np.int32)
    clean_item_idx = np.load(dst_dir / "item_idx.npy", mmap_mode="r")
    clean_user_split = np.load(dst_dir / "user_split.npy", mmap_mode="r")
    clean_user_ptr = np.load(dst_dir / "user_ptr.npy")
    n_clean_total = len(clean_item_idx)

    causal_report = verify_repacked_shards(dst_dir, min_seq_len=args.min_seq_len, require_manifest_v2=False)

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
    print(f"  causal verification (100% users): {causal_report}", flush=True)
    if verify_all_count > 0 or verify_train_val_count > 0:
        print("  FAIL: contamination remains!", flush=True)
        return 1

    manifest["verification_id_space"] = "catalog_space_item_idx_only"
    manifest["repack_version"] = REPACK_SCHEMA_VERSION
    manifest["causal_signals_verified"] = True
    manifest["causal_verification"] = causal_report
    manifest["zero_overlap_verified"] = True
    checks = dict(manifest.get("checks") or {})
    checks["all_finite_verified"] = True
    checks["val_one_and_done_90d_zero"] = True
    checks["min_seq_len_verified"] = int(args.min_seq_len)
    manifest["checks"] = checks
    tmp_man = dst_dir / "manifest.json.tmp"
    tmp_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_man.replace(dst_dir / "manifest.json")

    print("[4/5] atomic replace with timestamped backup...", flush=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    bak_versioned = bak_parent / f"shards_backup_{timestamp}"
    if bak_versioned.exists():
        print(f"  ERROR: backup dir {bak_versioned} already exists -- refusing to overwrite", flush=True)
        return 1
    shutil.move(str(src_dir), str(bak_versioned))
    shutil.move(str(dst_dir), str(src_dir))

    # Final post-swap read-only invariant check on live swapped directory
    verify_repacked_shards(src_dir, min_seq_len=args.min_seq_len, require_manifest_v2=True)
    print(f"[5/5] complete in {time.time() - t0:.1f}s | backup={bak_versioned}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
