#!/usr/bin/env python3
"""Build `shards_4096_v2` with causal implicit engagement, skip-proxy, session, and drift signals.

Reads an existing `lb_causal22k_csr_v1` directory strictly read-only (`mmap_mode='r'`) and writes
new v2 signal arrays + `manifest.json` into a separate `--out-dir` (never mutating v1 shards and
never touching `final_test`).

Strict causality & zero-leakage separation:
  - Causal history features (safe to feed at history step `t` when predicting `t+1`):
      * `same_session_30m`       (uint8)  : 1 iff `t > 0` and `0 <= dt_prev[t] < 1800`
      * `log_dt_prev`            (float32): `0.0` at `t==0`, else `log1p(max(dt_prev[t], 0.0))`
      * `rel_age_days`           (float32): `(ts[t] - ts[0]) / 86400.0` (since user's first listen)
      * `prev_is_skip_proxy`     (uint8)  : 1 iff previous event `t-1` was rapidly skipped
                                            (`same_session_30m[t]==1` and `5 <= dt_prev[t] < 60`,
                                            with optional duration guard on `item_idx[t-1]`)
      * `plays_so_far_track`     (int32)  : cumulative count of `item_idx[t]` in `0..t` inclusive
      * `plays_so_far_artist`    (int32)  : cumulative count of `artist_id[t]` in `0..t` inclusive
      * `sessions_so_far_track`  (int32)  : distinct 30m sessions with `item_idx[t]` in `0..t`
      * `causal_completion_v2`   (float16): 0-lookahead graded engagement (`0.55 / 0.80 / 1.00`,
                                            preserving real v1 `completion < 0.30` if present)
      * `causal_engagement_tier` (int8)   : `0` (1st), `1` (2x), `2` (`>=3` sticky so far)
    Perturbing any event at index `> t` produces EXACTLY `0.0` diff on all arrays above at `<= t`.

  - Target / retrospective supervision arrays (NEVER feed unshifted into causal history at `t`):
      * `dt_next_sec`                (float32): `ts[t+1] - ts[t]` (`-1.0` sentinel at user end)
      * `is_skip_proxy`              (uint8)  : 1 iff `t < L-1`, same 30m session, and
                                                `5 <= dt_next[t] < 60` (with optional dur guard)
      * `completion_v2`              (float16): `[0.0, 0.15]` on `is_skip_proxy==1`, else
                                                `causal_completion_v2[t]` (`0.55 / 0.80 / 1.00`)
      * `engagement_tier`            (int8)   : `-2` (skip), `0` (1st), `1` (2x), `2` (`>=3`)
      * `is_one_and_done_90d_target` (uint8)  : retrospective soft-negative target, computed ONLY
                                                for `split==0` train users (always `0` on `val`).
    When supplying `completion_v2` to `SkipVetoHead` over a history prefix `0..T-1` predicting `T`,
    use `build_causal_history_completion(...)` so index `T-1` falls back to `causal_completion_v2`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SESSION_GAP_SEC = 1800.0
SKIP_MIN_SEC = 5.0
SKIP_MAX_SEC = 60.0
SKIP_MAX_DUR_FRAC = 0.5
SKIP_COMP_MAX = 0.15
REAL_SKIP_THRESHOLD = 0.30
COMP_ONE_PLAY = 0.55
COMP_TWO_PLAYS = 0.80
COMP_STICKY_PLAYS = 1.00
ONE_AND_DONE_MIN_AFTER_EVENTS = 50
ONE_AND_DONE_MIN_AFTER_SEC = 90.0 * 86400.0

V1_ARRAY_FILES: tuple[str, ...] = (
    "item_idx.npy",
    "artist_id.npy",
    "timestamp.npy",
    "delta_prev_sec.npy",
    "session_boundary.npy",
    "completion.npy",
    "user_ptr.npy",
    "user_split.npy",
    "user_hash.npy",
)

CAUSAL_HISTORY_KEYS: tuple[str, ...] = (
    "same_session_30m",
    "log_dt_prev",
    "rel_age_days",
    "prev_is_skip_proxy",
    "plays_so_far_track",
    "plays_so_far_artist",
    "sessions_so_far_track",
    "causal_completion_v2",
    "causal_engagement_tier",
)

TARGET_SUPERVISION_KEYS: tuple[str, ...] = (
    "dt_next_sec",
    "is_skip_proxy",
    "completion_v2",
    "engagement_tier",
    "is_one_and_done_90d_target",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_rapid_advance(
    dt_sec: float,
    *,
    session_gap_sec: float = SESSION_GAP_SEC,
    skip_min_sec: float = SKIP_MIN_SEC,
    skip_max_sec: float = SKIP_MAX_SEC,
    track_dur_sec: float | None = None,
    skip_max_dur_frac: float = SKIP_MAX_DUR_FRAC,
) -> bool:
    if not (0.0 <= dt_sec < session_gap_sec):
        return False
    if not (skip_min_sec <= dt_sec < skip_max_sec):
        return False
    if track_dur_sec is not None and np.isfinite(track_dur_sec) and track_dur_sec > 0.0:
        if dt_sec >= skip_max_dur_frac * track_dur_sec:
            return False
    return True


def _skip_completion_value(
    dt_sec: float,
    *,
    skip_min_sec: float = SKIP_MIN_SEC,
    skip_max_sec: float = SKIP_MAX_SEC,
) -> float:
    denom = max(skip_max_sec - skip_min_sec, 1e-6)
    frac = min(max((dt_sec - skip_min_sec) / denom, 0.0), 1.0)
    return float(SKIP_COMP_MAX * frac)


def compute_user_signals_v2(
    item_idx: np.ndarray,
    artist_id: np.ndarray,
    timestamp: np.ndarray,
    delta_prev_sec: np.ndarray | None = None,
    completion_v1: np.ndarray | None = None,
    *,
    is_train: bool = True,
    track_durations: np.ndarray | None = None,
    session_gap_sec: float = SESSION_GAP_SEC,
    skip_min_sec: float = SKIP_MIN_SEC,
    skip_max_sec: float = SKIP_MAX_SEC,
) -> dict[str, np.ndarray]:
    """Compute strictly causal history signals + separate target supervision signals for one user.

    Guarantees:
      - Every array in `CAUSAL_HISTORY_KEYS` at index `t` depends ONLY on indices `0..t`.
      - `is_one_and_done_90d_target` is strictly zeroed when `is_train=False` (val split).
    """
    L = int(item_idx.shape[0])
    out: dict[str, np.ndarray] = {
        "same_session_30m": np.zeros(L, dtype=np.uint8),
        "log_dt_prev": np.zeros(L, dtype=np.float32),
        "rel_age_days": np.zeros(L, dtype=np.float32),
        "prev_is_skip_proxy": np.zeros(L, dtype=np.uint8),
        "plays_so_far_track": np.zeros(L, dtype=np.int32),
        "plays_so_far_artist": np.zeros(L, dtype=np.int32),
        "sessions_so_far_track": np.zeros(L, dtype=np.int32),
        "causal_completion_v2": np.zeros(L, dtype=np.float16),
        "causal_engagement_tier": np.zeros(L, dtype=np.int8),
        "dt_next_sec": np.full(L, -1.0, dtype=np.float32),
        "is_skip_proxy": np.zeros(L, dtype=np.uint8),
        "completion_v2": np.zeros(L, dtype=np.float16),
        "engagement_tier": np.zeros(L, dtype=np.int8),
        "is_one_and_done_90d_target": np.zeros(L, dtype=np.uint8),
    }
    if L == 0:
        return out

    items_l = np.asarray(item_idx, dtype=np.int64)
    arts_l = np.asarray(artist_id, dtype=np.int64)
    ts_l = np.asarray(timestamp, dtype=np.int64)
    if L >= 2 and np.any(ts_l[1:] < ts_l[:-1]):
        raise ValueError("User timestamps must be non-decreasingly sorted")

    # Vectorized strictly-causal temporal/session features (always int64/float64 timestamp diff first!)
    if L >= 2:
        dt_from_ts = np.maximum((ts_l[1:] - ts_l[:-1]).astype(np.float64), 0.0)
        if delta_prev_sec is None:
            dt_prev = np.zeros(L, dtype=np.float64)
            dt_prev[1:] = dt_from_ts
        else:
            # Prefer exact int64 timestamp difference when timestamps are strictly non-zero/monotone
            # to avoid float32 delta_prev_sec precision drift (up to 31s on large timestamps).
            dt_prev = np.zeros(L, dtype=np.float64)
            if int(ts_l[-1]) > int(ts_l[0]):
                dt_prev[1:] = dt_from_ts
            else:
                dt_prev[1:] = np.maximum(np.asarray(delta_prev_sec[1:], dtype=np.float64), 0.0)
        same30 = (dt_prev[1:] >= 0.0) & (dt_prev[1:] < session_gap_sec)
        out["same_session_30m"][1:] = same30.astype(np.uint8)
        out["log_dt_prev"][1:] = np.log1p(dt_prev[1:]).astype(np.float32)

        dt_next = dt_from_ts
        out["dt_next_sec"][:-1] = dt_next.astype(np.float32)
    else:
        dt_next = np.zeros(0, dtype=np.float64)

    t0 = int(ts_l[0])
    out["rel_age_days"] = (np.maximum(ts_l - t0, 0).astype(np.float64) / 86400.0).astype(np.float32)

    # Vectorized rapid-advance skip detection (with optional track duration guard: durs > 0!)
    if L >= 2:
        same30_next = (dt_next >= 0.0) & (dt_next < session_gap_sec)
        rapid = same30_next & (dt_next >= skip_min_sec) & (dt_next < skip_max_sec)
        if track_durations is not None:
            durs = np.asarray(track_durations[items_l[:-1]], dtype=np.float64)
            dur_valid = np.isfinite(durs) & (durs > 0.0)
            rapid = rapid & (~dur_valid | (dt_next < SKIP_MAX_DUR_FRAC * durs))
        skip_u8 = rapid.astype(np.uint8)
        out["is_skip_proxy"][:-1] = skip_u8
        # Causal shift: at step t, whether step t-1 was rapidly skipped is strictly known!
        out["prev_is_skip_proxy"][1:] = skip_u8

    # Strictly causal cumulative play & distinct-session counts
    # P1-7: Gate plays_so_far_track / artist / sessions on non-skipped prior plays (causal:
    # at step i, whether step i-1 was a skip is known via prev_is_skip_proxy[i]; we only commit
    # step i's increment if step i is NOT a skip when retrospective skip_proxy is known, and
    # strictly causally we roll back step i-1 if prev_is_skip_proxy[i] == 1 so skipped plays
    # are NEVER promoted to repeat2/sticky3+!).
    same_arr = out["same_session_30m"]
    prev_skip_arr = out["prev_is_skip_proxy"]
    track_counts: dict[int, int] = {}
    artist_counts: dict[int, int] = {}
    track_sess_counts: dict[int, int] = {}
    track_last_sess: dict[int, int] = {}
    track_prev_sess_before: dict[int, int] = {}

    plays_t = out["plays_so_far_track"]
    plays_a = out["plays_so_far_artist"]
    sess_t = out["sessions_so_far_track"]

    items_py = items_l.tolist()
    arts_py = arts_l.tolist()
    same_py = same_arr.tolist()
    prev_skip_py = prev_skip_arr.tolist()
    sess_id = 0
    for i in range(L):
        # Strictly causal rollback of step i-1 if step i reveals step i-1 was a rapid skip!
        if i > 0 and prev_skip_py[i] == 1:
            prev_it = items_py[i - 1]
            prev_ar = arts_py[i - 1]
            track_counts[prev_it] = max(0, track_counts.get(prev_it, 0) - 1)
            artist_counts[prev_ar] = max(0, artist_counts.get(prev_ar, 0) - 1)
            if prev_it in track_prev_sess_before:
                prev_s_val = track_prev_sess_before.pop(prev_it)
                if prev_s_val != -2:
                    track_last_sess[prev_it] = prev_s_val
                    track_sess_counts[prev_it] = max(0, track_sess_counts.get(prev_it, 0) - 1)

        if i > 0 and same_py[i] == 0:
            sess_id += 1
        it = items_py[i]
        ar = arts_py[i]
        ct = track_counts.get(it, 0) + 1
        track_counts[it] = ct
        plays_t[i] = ct

        ca = artist_counts.get(ar, 0) + 1
        artist_counts[ar] = ca
        plays_a[i] = ca

        last_s = track_last_sess.get(it, -1)
        if last_s != sess_id:
            track_prev_sess_before[it] = last_s
            track_last_sess[it] = sess_id
            sc = track_sess_counts.get(it, 0) + 1
            track_sess_counts[it] = sc
        else:
            track_prev_sess_before[it] = -2
            sc = track_sess_counts[it]
        sess_t[i] = sc

    # Causal engagement tier & completion_v2 (0-lookahead)
    causal_tier = np.zeros(L, dtype=np.int8)
    causal_tier[plays_t == 2] = 1
    causal_tier[plays_t >= 3] = 2
    out["causal_engagement_tier"] = causal_tier

    causal_comp = np.full(L, COMP_ONE_PLAY, dtype=np.float32)
    causal_comp[plays_t == 2] = COMP_TWO_PLAYS
    causal_comp[plays_t >= 3] = COMP_STICKY_PLAYS
    if completion_v1 is not None:
        c1 = np.asarray(completion_v1, dtype=np.float32)
        real_skip = np.isfinite(c1) & (c1 >= 0.0) & (c1 < REAL_SKIP_THRESHOLD)
        causal_comp[real_skip] = c1[real_skip]
    out["causal_completion_v2"] = causal_comp.astype(np.float16)

    # Target / retrospective engagement (1-step dt_next skip signal + causal repeat tier)
    eng_tier = causal_tier.copy()
    comp_v2 = causal_comp.copy()
    skip_mask = out["is_skip_proxy"].astype(bool)
    if np.any(skip_mask):
        skip_idx = np.flatnonzero(skip_mask)
        denom = max(skip_max_sec - skip_min_sec, 1e-6)
        frac = np.clip((out["dt_next_sec"][skip_idx].astype(np.float32) - skip_min_sec) / denom, 0.0, 1.0)
        comp_v2[skip_idx] = (SKIP_COMP_MAX * frac).astype(np.float32)
        eng_tier[skip_idx] = -2
    out["completion_v2"] = comp_v2.astype(np.float16)
    out["engagement_tier"] = eng_tier

    # Retrospective soft negative (one-and-done >= 90d), train split ONLY
    if is_train and L > ONE_AND_DONE_MIN_AFTER_EVENTS:
        t_last = int(ts_l[-1])
        if (t_last - t0) >= ONE_AND_DONE_MIN_AFTER_SEC:
            oad = np.zeros(L, dtype=np.uint8)
            min_ts_cutoff = t_last - ONE_AND_DONE_MIN_AFTER_SEC
            max_idx = L - ONE_AND_DONE_MIN_AFTER_EVENTS
            for i in range(max_idx):
                if skip_mask[i]:
                    continue
                if ts_l[i] > min_ts_cutoff:
                    break
                if track_counts[items_py[i]] == 1:
                    oad[i] = 1
            out["is_one_and_done_90d_target"] = oad

    return out


def build_causal_history_completion(
    completion_v2_prefix: np.ndarray,
    causal_completion_v2_prefix: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a strictly causal completion vector for history prefix `0..L_b-1` predicting step `L_b`.

    For interior valid indices `i < L_b - 1`, event `i+1` has already occurred so `completion_v2[i]`
    (including observed rapid-advance skip `dt_next[i] = ts[i+1] - ts[i]`) is causally known.
    For each row's final valid history index `L_b - 1`, `ts[L_b]` has NOT occurred yet, so it MUST
    use `causal_completion_v2[L_b - 1]` (0-lookahead).

    For batched inputs (`ndim >= 2`), `valid_mask` is REQUIRED so right-padded batches mask the
    true per-row last valid index `L_b - 1` rather than only `out[..., -1]`.
    """
    if completion_v2_prefix.shape != causal_completion_v2_prefix.shape:
        raise ValueError(
            f"shape mismatch: {completion_v2_prefix.shape} vs {causal_completion_v2_prefix.shape}"
        )
    out = np.array(completion_v2_prefix, copy=True)
    if out.ndim >= 2:
        if valid_mask is None:
            raise ValueError(
                f"valid_mask is required for batched inputs (ndim={out.ndim}) to prevent right-padding lookahead"
            )
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != out.shape:
            raise ValueError(f"valid_mask shape mismatch: {vm.shape} vs {out.shape}")
        T = out.shape[-1]
        if T > 0:
            out_2d = out.reshape(-1, T)
            causal_2d = np.asarray(causal_completion_v2_prefix).reshape(-1, T)
            vm_2d = vm.reshape(-1, T)
            for r in range(out_2d.shape[0]):
                idx = np.flatnonzero(vm_2d[r])
                if idx.size > 0:
                    last_i = int(idx[-1])
                    out_2d[r, last_i] = causal_2d[r, last_i]
        return out

    if out.ndim == 1 and out.shape[0] > 0:
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool)
            if vm.shape != out.shape:
                raise ValueError(f"valid_mask shape mismatch: {vm.shape} vs {out.shape}")
            idx = np.flatnonzero(vm)
            if idx.size > 0:
                last_i = int(idx[-1])
                out[last_i] = causal_completion_v2_prefix[last_i]
        else:
            out[-1] = causal_completion_v2_prefix[-1]
    return out


def _init_stats() -> dict[str, int]:
    return {
        "n_users": 0,
        "n_events": 0,
        "n_transitions": 0,
        "n_same_session_30m": 0,
        "n_skip_proxy": 0,
        "n_skip_proxy_same30": 0,
        "n_prev_is_skip_proxy": 0,
        "n_tier_m2": 0,
        "n_tier_0": 0,
        "n_tier_1": 0,
        "n_tier_2": 0,
        "n_causal_tier_0": 0,
        "n_causal_tier_1": 0,
        "n_causal_tier_2": 0,
        "n_one_and_done_90d": 0,
        "n_comp_v2_lt_030": 0,
        "n_causal_comp_v2_lt_030": 0,
        "n_users_with_skip": 0,
        "n_real_v1_skip": 0,
    }


def _update_stats(stats: dict[str, int], sig: dict[str, np.ndarray], comp_v1: np.ndarray) -> None:
    L = int(sig["is_skip_proxy"].shape[0])
    stats["n_users"] += 1
    stats["n_events"] += L
    if L >= 2:
        stats["n_transitions"] += L - 1
    same = sig["same_session_30m"].astype(bool)
    skip = sig["is_skip_proxy"].astype(bool)
    n_skip = int(skip.sum())
    stats["n_same_session_30m"] += int(same.sum())
    stats["n_skip_proxy"] += n_skip
    if n_skip > 0:
        stats["n_users_with_skip"] += 1
    if L >= 2:
        same_next = same[1:]
        stats["n_skip_proxy_same30"] += int((skip[:-1] & same_next).sum())
    stats["n_prev_is_skip_proxy"] += int(sig["prev_is_skip_proxy"].sum())
    et = sig["engagement_tier"]
    stats["n_tier_m2"] += int((et == -2).sum())
    stats["n_tier_0"] += int((et == 0).sum())
    stats["n_tier_1"] += int((et == 1).sum())
    stats["n_tier_2"] += int((et == 2).sum())
    cet = sig["causal_engagement_tier"]
    stats["n_causal_tier_0"] += int((cet == 0).sum())
    stats["n_causal_tier_1"] += int((cet == 1).sum())
    stats["n_causal_tier_2"] += int((cet == 2).sum())
    stats["n_one_and_done_90d"] += int(sig["is_one_and_done_90d_target"].sum())
    stats["n_comp_v2_lt_030"] += int((sig["completion_v2"] < REAL_SKIP_THRESHOLD).sum())
    stats["n_causal_comp_v2_lt_030"] += int((sig["causal_completion_v2"] < REAL_SKIP_THRESHOLD).sum())
    stats["n_real_v1_skip"] += int((np.isfinite(comp_v1) & (comp_v1 < REAL_SKIP_THRESHOLD)).sum())


def _finalize_stats(stats: dict[str, int], spans_days: list[float]) -> dict[str, Any]:
    n_ev = max(stats["n_events"], 1)
    n_tr = max(stats["n_transitions"], 1)
    n_same = max(stats["n_same_session_30m"], 1)
    n_u = max(stats["n_users"], 1)
    span_arr = np.asarray(spans_days, dtype=np.float64) if spans_days else np.zeros(1, dtype=np.float64)
    return {
        **stats,
        "same_session_30m_pct_of_transitions": round(100.0 * stats["n_same_session_30m"] / n_tr, 4),
        "skip_proxy_pct_of_same_session": round(100.0 * stats["n_skip_proxy_same30"] / n_same, 4),
        "skip_proxy_pct_of_all_transitions": round(100.0 * stats["n_skip_proxy"] / n_tr, 4),
        "skip_proxy_pct_of_events": round(100.0 * stats["n_skip_proxy"] / n_ev, 4),
        "users_with_skip_pct": round(100.0 * stats["n_users_with_skip"] / n_u, 4),
        "one_and_done_90d_pct_of_events": round(100.0 * stats["n_one_and_done_90d"] / n_ev, 4),
        "tier_pct_of_events": {
            "skip_m2": round(100.0 * stats["n_tier_m2"] / n_ev, 4),
            "first_0": round(100.0 * stats["n_tier_0"] / n_ev, 4),
            "repeat2_1": round(100.0 * stats["n_tier_1"] / n_ev, 4),
            "sticky3p_2": round(100.0 * stats["n_tier_2"] / n_ev, 4),
        },
        "causal_tier_pct_of_events": {
            "first_0": round(100.0 * stats["n_causal_tier_0"] / n_ev, 4),
            "repeat2_1": round(100.0 * stats["n_causal_tier_1"] / n_ev, 4),
            "sticky3p_2": round(100.0 * stats["n_causal_tier_2"] / n_ev, 4),
        },
        "user_span_days": {
            "median": round(float(np.median(span_arr)), 2),
            "p75": round(float(np.quantile(span_arr, 0.75)), 2),
            "p90": round(float(np.quantile(span_arr, 0.90)), 2),
        },
    }


def _link_or_copy_v1(v1_dir: Path, out_dir: Path, *, copy_v1: bool, is_subset: bool) -> list[str]:
    if is_subset:
        return []
    linked: list[str] = []
    for name in V1_ARRAY_FILES:
        src = (v1_dir / name).resolve()
        dst = out_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing expected v1 shard file: {src}")
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy_v1:
            dst.write_bytes(src.read_bytes())
        else:
            os.symlink(src, dst)
        linked.append(name)
    return linked


def build_shards_4096_v2(
    v1_dir: str | Path,
    out_dir: str | Path,
    *,
    max_users: int = 0,
    track_duration_npy: str | Path | None = None,
    copy_v1: bool = False,
    verify_causality_sample: int = 8,
    progress_every: int = 10000,
) -> dict[str, Any]:
    """Build `shards_4096_v2` strictly read-only from `shards_4096`."""
    t0 = time.monotonic()
    v1_path = Path(v1_dir).resolve()
    out_path = Path(out_dir).resolve()
    if out_path == v1_path:
        raise ValueError(f"Refusing to write v2 shards into immutable v1 directory: {v1_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    v1_manifest_path = v1_path / "manifest.json"
    v1_manifest = json.loads(v1_manifest_path.read_text(encoding="utf-8")) if v1_manifest_path.is_file() else {}
    if v1_manifest.get("schema_version") not in (None, "lb_causal22k_csr_v1"):
        raise ValueError(f"Unexpected v1 schema_version: {v1_manifest.get('schema_version')!r}")

    item_idx = np.load(v1_path / "item_idx.npy", mmap_mode="r")
    artist_id = np.load(v1_path / "artist_id.npy", mmap_mode="r")
    timestamp = np.load(v1_path / "timestamp.npy", mmap_mode="r")
    delta_prev = np.load(v1_path / "delta_prev_sec.npy", mmap_mode="r")
    comp_v1 = np.load(v1_path / "completion.npy", mmap_mode="r")
    user_ptr = np.load(v1_path / "user_ptr.npy", mmap_mode="r")
    user_split = np.load(v1_path / "user_split.npy", mmap_mode="r")
    session_boundary = np.load(v1_path / "session_boundary.npy", mmap_mode="r")
    user_hash = np.load(v1_path / "user_hash.npy", mmap_mode="r")

    unique_splits = sorted(int(x) for x in np.unique(user_split))
    if not set(unique_splits).issubset({0, 1}):
        raise ValueError(
            f"Refusing unexpected user_split values {unique_splits}; only {{0 (train), 1 (val)}} allowed"
        )

    track_durations: np.ndarray | None = None
    if track_duration_npy is not None:
        dur_p = Path(track_duration_npy).resolve()
        track_durations = np.load(dur_p, mmap_mode="r")

    total_users = int(len(user_split))
    is_subset = max_users > 0 and max_users < total_users
    n_users = int(max_users) if is_subset else total_users
    n_events = int(user_ptr[n_users])

    # Pre-allocate output arrays (or memmaps for low peak RAM)
    specs: dict[str, np.dtype[Any]] = {
        "same_session_30m": np.dtype(np.uint8),
        "log_dt_prev": np.dtype(np.float32),
        "rel_age_days": np.dtype(np.float32),
        "prev_is_skip_proxy": np.dtype(np.uint8),
        "plays_so_far_track": np.dtype(np.int32),
        "plays_so_far_artist": np.dtype(np.int32),
        "sessions_so_far_track": np.dtype(np.int32),
        "causal_completion_v2": np.dtype(np.float16),
        "causal_engagement_tier": np.dtype(np.int8),
        "dt_next_sec": np.dtype(np.float32),
        "is_skip_proxy": np.dtype(np.uint8),
        "completion_v2": np.dtype(np.float16),
        "engagement_tier": np.dtype(np.int8),
        "is_one_and_done_90d_target": np.dtype(np.uint8),
    }
    out_arrays: dict[str, np.ndarray] = {
        k: np.lib.format.open_memmap(out_path / f"{k}.npy", mode="w+", dtype=dt, shape=(n_events,))
        for k, dt in specs.items()
    }

    split_stats = {0: _init_stats(), 1: _init_stats()}
    spans_days: dict[int, list[float]] = {0: [], 1: []}

    for u in range(n_users):
        s = int(user_ptr[u])
        e = int(user_ptr[u + 1])
        sp = int(user_split[u])
        it_u = np.asarray(item_idx[s:e])
        ar_u = np.asarray(artist_id[s:e])
        ts_u = np.asarray(timestamp[s:e])
        dt_u = np.asarray(delta_prev[s:e])
        c1_u = np.asarray(comp_v1[s:e])
        sig = compute_user_signals_v2(
            it_u,
            ar_u,
            ts_u,
            delta_prev_sec=dt_u,
            completion_v1=c1_u,
            is_train=(sp == 0),
            track_durations=track_durations,
        )
        for k, arr in sig.items():
            out_arrays[k][s:e] = arr
        _update_stats(split_stats[sp], sig, c1_u)
        if e - s >= 2:
            spans_days[sp].append(float((int(ts_u[-1]) - int(ts_u[0])) / 86400.0))
        if progress_every > 0 and (u + 1) % progress_every == 0:
            print(f"[build_shards_4096_v2] {u + 1}/{n_users} users ({time.monotonic() - t0:.1f}s)", flush=True)

    # Flush memmaps and run finiteness + causality spot-check
    for arr in out_arrays.values():
        arr.flush()

    for k in ("log_dt_prev", "rel_age_days", "causal_completion_v2", "dt_next_sec", "completion_v2"):
        if not bool(np.isfinite(out_arrays[k]).all()):
            raise RuntimeError(f"Non-finite value detected in output array {k}")

    # Strict causality spot check on real users: mutating suffix > cut must give 0.0 diff at <= cut
    causality_checked = 0
    for u in range(min(n_users, verify_causality_sample)):
        s, e = int(user_ptr[u]), int(user_ptr[u + 1])
        L = e - s
        if L < 6:
            continue
        cut = L // 2
        it_u = np.array(item_idx[s:e], copy=True)
        ar_u = np.array(artist_id[s:e], copy=True)
        ts_u = np.array(timestamp[s:e], copy=True)
        c1_u = np.array(comp_v1[s:e], copy=True)
        ref = compute_user_signals_v2(
            it_u, ar_u, ts_u, completion_v1=c1_u, is_train=True, track_durations=track_durations
        )
        # Adversarial future perturbation (items, artists, timestamps pushed forward, completion flipped)
        it_m = it_u.copy()
        ar_m = ar_u.copy()
        ts_m = ts_u.copy()
        c1_m = c1_u.copy()
        it_m[cut + 1 :] = it_u[0]
        ar_m[cut + 1 :] = ar_u[0]
        ts_m[cut + 1 :] = ts_u[cut] + np.arange(1, L - cut, dtype=np.int64) * 15
        c1_m[cut + 1 :] = 0.05
        mut = compute_user_signals_v2(
            it_m, ar_m, ts_m, completion_v1=c1_m, is_train=True, track_durations=track_durations
        )
        for k in CAUSAL_HISTORY_KEYS:
            if not np.array_equal(ref[k][: cut + 1], mut[k][: cut + 1]):
                raise AssertionError(f"Causality violation in {k} for user {u} at cut={cut}")
        causality_checked += 1

    # Assert val split has zero one_and_done_90d targets
    if split_stats[1]["n_one_and_done_90d"] != 0:
        raise AssertionError("Leakage violation: non-zero one_and_done_90d targets on val split")

    # Save subset index files if pilot mode, otherwise link/copy immutable v1 arrays
    linked_v1: list[str] = []
    if is_subset:
        # er6_a177: unlink any pre-existing symlinks before np.save so we NEVER mutate read-only v1 source!
        for name in V1_ARRAY_FILES:
            dst = out_path / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
        np.save(out_path / "user_ptr.npy", np.array(user_ptr[: n_users + 1], copy=True))
        np.save(out_path / "user_split.npy", np.array(user_split[:n_users], copy=True))
        np.save(out_path / "item_idx.npy", np.array(item_idx[:n_events], copy=True))
        np.save(out_path / "artist_id.npy", np.array(artist_id[:n_events], copy=True))
        np.save(out_path / "timestamp.npy", np.array(timestamp[:n_events], copy=True))
        np.save(out_path / "delta_prev_sec.npy", np.array(delta_prev[:n_events], copy=True))
        np.save(out_path / "completion.npy", np.array(comp_v1[:n_events], copy=True))
        np.save(out_path / "session_boundary.npy", np.array(session_boundary[:n_events], copy=True))
        np.save(out_path / "user_hash.npy", np.array(user_hash[:n_users], copy=True))
        linked_v1 = [n for n in V1_ARRAY_FILES if (out_path / n).is_file()]
    else:
        linked_v1 = _link_or_copy_v1(v1_path, out_path, copy_v1=copy_v1, is_subset=False)

    new_bytes = sum((out_path / f"{k}.npy").stat().st_size for k in specs)
    total_bytes = sum(p.stat().st_size for p in out_path.iterdir() if p.is_file() and not p.is_symlink())
    wall_s = round(time.monotonic() - t0, 2)

    manifest: dict[str, Any] = {
        "schema_version": "lb_causal22k_csr_v2",
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "v1_source_dir": str(v1_path),
        "v1_schema_version": v1_manifest.get("schema_version"),
        "v1_manifest_sha256": _sha256_file(v1_manifest_path) if v1_manifest_path.is_file() else None,
        "v1_linked_mode": "subset_copy" if is_subset else ("copy" if copy_v1 else "symlink"),
        "v1_linked_files": linked_v1,
        "is_subset_pilot": bool(is_subset),
        "n_users": n_users,
        "n_users_total_v1": total_users,
        "n_events": n_events,
        "new_arrays_mb": round(new_bytes / (1024 * 1024), 2),
        "owned_dir_mb": round(total_bytes / (1024 * 1024), 2),
        "projected_full_new_arrays_mb": round(
            (new_bytes / max(n_events, 1)) * int(user_ptr[total_users]) / (1024 * 1024), 2
        ),
        "projected_full_wall_s": round(wall_s * (total_users / max(n_users, 1)), 1),
        "params": {
            "session_gap_sec": SESSION_GAP_SEC,
            "skip_min_sec": SKIP_MIN_SEC,
            "skip_max_sec": SKIP_MAX_SEC,
            "skip_max_dur_frac": SKIP_MAX_DUR_FRAC,
            "duration_guard_used": bool(track_durations is not None),
            "skip_comp_max": SKIP_COMP_MAX,
            "comp_one_play": COMP_ONE_PLAY,
            "comp_two_plays": COMP_TWO_PLAYS,
            "comp_sticky_plays": COMP_STICKY_PLAYS,
            "one_and_done_min_after_events": ONE_AND_DONE_MIN_AFTER_EVENTS,
            "one_and_done_min_after_sec": ONE_AND_DONE_MIN_AFTER_SEC,
        },
        "array_roles": {
            "causal_history_features": list(CAUSAL_HISTORY_KEYS),
            "target_supervision_only": list(TARGET_SUPERVISION_KEYS),
        },
        "checks": {
            "unique_user_splits": unique_splits,
            "final_test_touched": False,
            "v1_dir_mutated": False,
            "all_finite_verified": True,
            "causality_spot_check_users": causality_checked,
            "causality_spot_check_passed": True,
            "val_one_and_done_90d_zero": True,
        },
        "stats_by_split": {
            "train_split0": _finalize_stats(split_stats[0], spans_days[0]),
            "val_split1": _finalize_stats(split_stats[1], spans_days[1]),
        },
    }
    if "leakage_audit" in v1_manifest:
        manifest["v1_leakage_audit_ref"] = {
            "zero_overlap_verified": v1_manifest["leakage_audit"].get("zero_overlap_verified"),
            "final_test_user_overlap_train": v1_manifest["leakage_audit"].get("final_test_user_overlap_train"),
            "final_test_user_overlap_val": v1_manifest["leakage_audit"].get("final_test_user_overlap_val"),
        }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build shards_4096_v2 with causal engagement/skip/session signals.")
    p.add_argument(
        "--v1-dir",
        type=Path,
        default=Path("/home/q/Development/Projects/music-discovery/outputs/step1_causal22k/shards_4096"),
        help="Read-only v1 shards_4096 directory.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/q/Development/Projects/music-discovery/data/shards_4096_v2"),
        help="Destination directory for v2 shards (must differ from --v1-dir).",
    )
    p.add_argument(
        "--max-users",
        type=int,
        default=0,
        help="Optional user cap for fast pilot runs (0 = full build).",
    )
    p.add_argument(
        "--track-duration-npy",
        type=Path,
        default=None,
        help="Optional float array of real track durations (seconds) indexed by item_idx.",
    )
    p.add_argument(
        "--copy-v1",
        action="store_true",
        help="Copy immutable v1 .npy files into --out-dir instead of symlinking them.",
    )
    p.add_argument("--progress-every", type=int, default=10000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_shards_4096_v2(
        args.v1_dir,
        args.out_dir,
        max_users=args.max_users,
        track_duration_npy=args.track_duration_npy,
        copy_v1=args.copy_v1,
        progress_every=args.progress_every,
    )
    print(json.dumps({
        "out_dir": str(Path(args.out_dir).resolve()),
        "wall_s": manifest["wall_s"],
        "n_users": manifest["n_users"],
        "n_events": manifest["n_events"],
        "new_arrays_mb": manifest["new_arrays_mb"],
        "train": manifest["stats_by_split"]["train_split0"],
        "val": manifest["stats_by_split"]["val_split1"],
    }, indent=2))


if __name__ == "__main__":
    main()
