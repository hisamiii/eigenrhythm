#!/usr/bin/env python3
"""Wave 0.3 Multi-Source Graded-Engagement Taste Packer (`outputs/wave0_multi_source_v2/shards/`).

Streams multiple open taste sources into a unified, strictly zero-leakage CSR shard format that
maintains 100% drop-in parity with `shards_4096_v2` (`lb_causal22k_csr_v2`) while adding
multi-source provenance and graded-engagement signals:
  - Local `outputs/lb_user_scale/raw_buckets/` (`source_id=0`, `LB`)
  - Official ListenBrainz CC0 `feedback` dump (`score=-1` hate / `score=+1` love)
  - Streamed Spotify MPD playlists (`source_id=2`, `MPD`, scrubbing all 3,000 sealed eval PIDs + slices)
  - Streamed MetaBrainz `MLHD+` CC0 (`source_id=1`, `MLHD+`, via streamed canonical MBID mapping)
  - Extensible hooks for `LFM` (`source_id=3`) and `LB_PLAYLIST` (`source_id=4`)

Hard invariants:
  - Strictly CPU-only, peak RSS <= 8 GiB, leaves >= 50 GiB free disk space.
  - Zero leakage across ALL 7 ID fields + usernames + 3,000 sealed MPD PIDs + sealed `final_test`.
  - Strict causality: future events `> t` NEVER influence causal history features at `<= t`.
  - Never mutates `data/library.db`, `corpus.sqlite`, `data/eval_emb_cache/`, or `shards_4096*`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from build_shards_4096_v2 import (  # noqa: E402
    SESSION_GAP_SEC,
    SKIP_MAX_SEC,
    SKIP_MIN_SEC,
    compute_user_signals_v2,
)
from eigenrhythm.data.zero_leakage_blocklist import (  # noqa: E402
    ZeroLeakageBlocklist,
    align_final_test_artist_ids_to_catalog,
    canonical_catalog_meta,
)
from eigenrhythm.data.zstd_fast import decompress_zstd  # noqa: E402
from eigenrhythm.taste_xfmr.data_packer import (  # noqa: E402
    CatalogManifestIndex,
    collapse_artist_text,
    normalize_artist,
    normalize_text,
    normalize_title,
)

# Source IDs
SOURCE_LB = 0
SOURCE_MLHD = 1
SOURCE_MPD = 2
SOURCE_LFM = 3
SOURCE_LB_PLAYLIST = 4

SOURCE_ID_TO_NAME: dict[int, str] = {
    SOURCE_LB: "LB",
    SOURCE_MLHD: "MLHD+",
    SOURCE_MPD: "MPD",
    SOURCE_LFM: "LFM",
    SOURCE_LB_PLAYLIST: "LB_PLAYLIST",
}
SEQUENTIAL_SOURCES: frozenset[int] = frozenset({SOURCE_LB, SOURCE_MLHD, SOURCE_LFM})
PLAYLIST_SOURCES: frozenset[int] = frozenset({SOURCE_MPD, SOURCE_LB_PLAYLIST})

REC_STRUCT = struct.Struct("<HIIh")
N_BUCKETS = 64
CATALOG_NAME = "wave34_100k"
SPLIT_TRAIN = 0
SPLIT_VAL = 1
STICKY_MIN_PLAYS = 3
STICKY_MIN_SESSIONS = 2
STICKY_MIN_SPAN_SEC = 86400  # 24 hours
DOUBLE_SCROBBLE_GAP_SEC = 10  # collapse consecutive same-track plays with dt < 10s
BOT_MAX_PLAYS_PER_DAY = 200.0
BOT_MAX_DT0_FRAC = 0.25
BOT_MAX_UNBROKEN_SESSION_EVENTS = 500
BOT_MAX_ADJ_DUP_FRAC = 0.50
BOT_ADJ_DUP_MIN_EVENTS = 20
MIN_FREE_DISK_BYTES = 50 * (1024**3)  # 50 GiB safety floor

DEFAULT_LB_FEEDBACK_URL = (
    "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/spark/"
    "listenbrainz-feedback-20261221-021503-full/"
    "listenbrainz-feedback-dump-20261221-021503.tar.zst"
)
DEFAULT_CANONICAL_MB_URL = (
    "https://data.metabrainz.org/pub/musicbrainz/canonical_data/"
    "musicbrainz-canonical-dump-20261217-080003/"
    "musicbrainz-canonical-dump-20261217-080003.tar.zst"
)
DEFAULT_MLHD_BASE_URL = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/mlhd"
DEFAULT_MPD_HF_REPO = "shilpa-r/million-playlist-fixed"
DEFAULT_MSID_MBID_URL = (
    "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/labs/mappings/"
    "msid-mbid-mapping/msid-mbid-mapping-20200630-525068.tar.bz2"
)


def _check_disk_free(path: Path, min_free_bytes: int = MIN_FREE_DISK_BYTES) -> float:
    path.mkdir(parents=True, exist_ok=True)
    free_b = shutil.disk_usage(path).free
    free_gib = free_b / (1024**3)
    if free_b < min_free_bytes:
        raise RuntimeError(
            f"FAIL-CLOSED: insufficient free disk space at {path}: "
            f"{free_gib:.2f} GiB < {min_free_bytes / (1024**3):.1f} GiB safety floor"
        )
    return free_gib


def _user_hash12(prefix: str, raw_key: str) -> bytes:
    return hashlib.blake2b(f"{prefix}:{raw_key}".encode("utf-8"), digest_size=12).digest()


def _parse_iso_ts(val: Any) -> int:
    """Parse timestamp to positive unix seconds; return -1 fail-closed when missing or unparseable."""
    if val is None:
        return -1
    if isinstance(val, bool):
        return -1
    if isinstance(val, (int, float)):
        if not np.isfinite(float(val)):
            return -1
        iv = int(val)
        return iv if iv > 0 else -1
    s = str(val).strip()
    if not s:
        return -1
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        ts = int(datetime.fromisoformat(s).timestamp())
        return ts if ts > 0 else -1
    except Exception:
        return -1


def collapse_double_scrobbles_arrays(
    item_idx: np.ndarray,
    artist_id: np.ndarray,
    timestamp: np.ndarray,
    completion: np.ndarray,
    source_id: np.ndarray,
    explicit_feedback: np.ndarray,
    *,
    min_gap_sec: int = DOUBLE_SCROBBLE_GAP_SEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Collapse consecutive same-track double-scrobbles (`item[t] == item[t-1]` and `dt < min_gap_sec`).

    Only applies to sequential sources; preserves non-zero explicit feedback if present on a collapsed duplicate.
    """
    L = int(item_idx.shape[0])
    if L <= 1:
        return item_idx, artist_id, timestamp, completion, source_id, explicit_feedback, 0
    if bool(np.all(np.isin(source_id, list(PLAYLIST_SOURCES)))):
        return item_idx, artist_id, timestamp, completion, source_id, explicit_feedback, 0

    keep = np.ones(L, dtype=bool)
    fb_out = explicit_feedback.copy()
    comp_out = completion.copy()
    last_kept = 0
    collapsed = 0
    items_py = item_idx.tolist()
    ts_py = timestamp.tolist()
    src_py = source_id.tolist()
    fb_py = explicit_feedback.tolist()
    for i in range(1, L):
        if (
            src_py[i] not in PLAYLIST_SOURCES
            and items_py[i] == items_py[last_kept]
            and 0 <= (ts_py[i] - ts_py[last_kept]) < min_gap_sec
        ):
            keep[i] = False
            collapsed += 1
            if fb_py[i] != 0 and int(fb_out[last_kept]) == 0:
                fb_out[last_kept] = np.int8(fb_py[i])
                comp_out[last_kept] = completion[i]
        else:
            last_kept = i

    if collapsed == 0:
        return item_idx, artist_id, timestamp, completion, source_id, explicit_feedback, 0
    return (
        item_idx[keep],
        artist_id[keep],
        timestamp[keep],
        comp_out[keep],
        source_id[keep],
        fb_out[keep],
        collapsed,
    )


def is_bot_or_spam_user(
    item_idx: np.ndarray,
    timestamp: np.ndarray,
    source_id: np.ndarray,
    *,
    session_gap_sec: float = SESSION_GAP_SEC,
) -> tuple[bool, str]:
    """Quarantine bot/scrobble-spam users on sequential sources (Audit #2 P0-3).

    Triggers if ANY of:
      1. `plays_per_day > 200` over `>= 1` active day (`span_days >= 1.0`).
      2. `dt == 0` fraction `> 0.25`.
      3. Any single unbroken session (`dt < session_gap_sec`) has `>= 500` events.
      4. Adjacent-duplicate fraction `> 0.50` on `>= 20` events.
    """
    L = int(item_idx.shape[0])
    if L < 2:
        return False, ""
    if bool(np.all(np.isin(source_id, list(PLAYLIST_SOURCES)))):
        return False, ""

    ts = np.asarray(timestamp, dtype=np.int64)
    span_days = float(max(int(ts[-1]) - int(ts[0]), 0)) / 86400.0
    if span_days >= 1.0 and (float(L) / span_days) > BOT_MAX_PLAYS_PER_DAY:
        return True, "bot_plays_per_day_gt_200"

    dt = np.maximum(ts[1:] - ts[:-1], 0)
    if float((dt == 0).mean()) > BOT_MAX_DT0_FRAC:
        return True, "bot_dt0_frac_gt_025"

    # Longest unbroken session length (in events)
    cur_run = 1
    max_run = 1
    for d in dt.tolist():
        if d < session_gap_sec:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    if max_run >= BOT_MAX_UNBROKEN_SESSION_EVENTS:
        return True, "bot_session_len_ge_500"

    if L >= BOT_ADJ_DUP_MIN_EVENTS:
        adj_dup_frac = float((item_idx[1:] == item_idx[:-1]).mean())
        if adj_dup_frac > BOT_MAX_ADJ_DUP_FRAC:
            return True, "bot_adj_dup_frac_gt_050"

    return False, ""


def compute_graded_engagement_v2(
    item_idx: np.ndarray,
    artist_id: np.ndarray,
    timestamp: np.ndarray,
    source_id: np.ndarray,
    explicit_feedback: np.ndarray | None = None,
    delta_prev_sec: np.ndarray | None = None,
    completion_v1: np.ndarray | None = None,
    *,
    is_train: bool = True,
    session_gap_sec: float = SESSION_GAP_SEC,
    skip_min_sec: float = SKIP_MIN_SEC,
    skip_max_sec: float = SKIP_MAX_SEC,
) -> dict[str, np.ndarray]:
    """Compute strictly causal graded-engagement arrays + Wave 0.3 multi-source signals for one user.

    Guarantees:
      1. 100% parity with `build_shards_4096_v2.compute_user_signals_v2` arrays.
      2. Strictly causal history features (`play_count_prior`, `sticky_flag`, `plays_so_far_track`,
         `causal_completion_v2`, `causal_engagement_tier`, `prev_is_skip_proxy`, `same_session_30m`,
         `log_dt_prev`, `rel_age_days`): perturbing any future event `> t` produces EXACTLY `0` diff
         at `<= t`.
      3. `one_and_done_flag` (`is_one_and_done_90d_target`) is strictly `0` when `is_train=False`
         or for non-sequential playlist sources (`MPD`, `LB_PLAYLIST`).
      4. Explicit feedback (`-1` hate / `+1` love) overrides `completion_v2` & `engagement_tier`
         so explicit hates route directly into `SkipVetoHead` (`tier=-2, comp=0.0`).
    """
    L = int(item_idx.shape[0])
    src_arr = np.asarray(source_id, dtype=np.uint8)
    fb_arr = (
        np.zeros(L, dtype=np.int8)
        if explicit_feedback is None
        else np.asarray(explicit_feedback, dtype=np.int8)
    )
    is_playlist_only = L > 0 and bool(np.all(np.isin(src_arr, list(PLAYLIST_SOURCES))))

    sig = compute_user_signals_v2(
        item_idx=item_idx,
        artist_id=artist_id,
        timestamp=timestamp,
        delta_prev_sec=delta_prev_sec,
        completion_v1=completion_v1,
        is_train=(is_train and not is_playlist_only),
        session_gap_sec=session_gap_sec,
        skip_min_sec=skip_min_sec,
        skip_max_sec=skip_max_sec,
    )

    # Strictly causal prior play count: 0 on first play, 1 on second play, etc.
    play_count_prior = np.maximum(sig["plays_so_far_track"] - 1, 0).astype(np.int32)

    # Strictly causal sticky_flag: >=3 plays across >=2 sessions separated by >=24h up to step t
    sticky_flag = np.zeros(L, dtype=np.uint8)
    if L > 0 and not is_playlist_only:
        items_py = np.asarray(item_idx, dtype=np.int64).tolist()
        ts_py = np.asarray(timestamp, dtype=np.int64).tolist()
        plays_py = sig["plays_so_far_track"].tolist()
        sess_py = sig["sessions_so_far_track"].tolist()
        src_py = src_arr.tolist()
        first_ts: dict[int, int] = {}
        for i in range(L):
            if src_py[i] in PLAYLIST_SOURCES:
                continue
            it = items_py[i]
            t_cur = ts_py[i]
            if it not in first_ts:
                first_ts[it] = t_cur
            if (
                plays_py[i] >= STICKY_MIN_PLAYS
                and sess_py[i] >= STICKY_MIN_SESSIONS
                and (t_cur - first_ts[it]) >= STICKY_MIN_SPAN_SEC
            ):
                sticky_flag[i] = 1

    # Audit #2 P0-3 skip-proxy fix: same-track / same-artist rapid transitions are NEVER skips!
    if L >= 2 and not is_playlist_only:
        same_item_next = item_idx[:-1] == item_idx[1:]
        same_art_next = (
            (artist_id[:-1] == artist_id[1:])
            & (artist_id[:-1] >= 0)
            & (artist_id[1:] >= 0)
        )
        false_skip = (sig["is_skip_proxy"][:-1] == 1) & (same_item_next | same_art_next)
        if np.any(false_skip):
            fidx = np.flatnonzero(false_skip)
            sig["is_skip_proxy"][fidx] = 0
            sig["completion_v2"][fidx] = sig["causal_completion_v2"][fidx]
            sig["engagement_tier"][fidx] = sig["causal_engagement_tier"][fidx]
            sig["prev_is_skip_proxy"][0] = 0
            sig["prev_is_skip_proxy"][1:] = sig["is_skip_proxy"][:-1]

    # For playlist sources, zero out sequential skip/one-and-done proxies
    if is_playlist_only and L > 0:
        sig["is_skip_proxy"][:] = 0
        sig["prev_is_skip_proxy"][:] = 0
        sig["is_one_and_done_90d_target"][:] = 0

    # Apply explicit feedback (-1 hate, +1 love) cleanly & causally
    if L > 0 and np.any(fb_arr != 0):
        hate_mask = fb_arr < 0
        love_mask = fb_arr > 0
        if np.any(hate_mask):
            sig["completion_v2"][hate_mask] = np.float16(0.0)
            sig["causal_completion_v2"][hate_mask] = np.float16(0.0)
            sig["engagement_tier"][hate_mask] = np.int8(-2)
            sig["causal_engagement_tier"][hate_mask] = np.int8(-2)
            sig["is_one_and_done_90d_target"][hate_mask] = 0
            sticky_flag[hate_mask] = 0
        if np.any(love_mask):
            sig["completion_v2"][love_mask] = np.float16(1.0)
            sig["causal_completion_v2"][love_mask] = np.float16(1.0)
            sig["engagement_tier"][love_mask] = np.int8(2)
            sig["causal_engagement_tier"][love_mask] = np.int8(2)
            sig["is_one_and_done_90d_target"][love_mask] = 0

    sig["play_count_prior"] = play_count_prior
    sig["sticky_flag"] = sticky_flag
    sig["one_and_done_flag"] = sig["is_one_and_done_90d_target"].copy()
    # Strictly causal at step t: prev_is_skip_proxy uses only ts[t] - ts[t-1] (0-lookahead).
    sig["rapid_advance_skip_flag"] = sig["prev_is_skip_proxy"].copy()
    # Explicit target-only label (uses ts[t+1] - ts[t]); NEVER feed unshifted into causal history.
    sig["target_rapid_advance_skip_flag"] = sig["is_skip_proxy"].copy()
    return sig


def resolve_causal_feedback_for_event(ts_event: int, fb_entry: tuple[int, int] | None) -> int:
    """Apply explicit feedback causally: fail closed on missing/unparseable `fb_ts <= 0` or future clicks `fb_ts > ts_event`."""
    if fb_entry is None:
        return 0
    fb_score, fb_ts = fb_entry
    if int(fb_ts) <= 0:
        return 0
    if int(ts_event) < int(fb_ts):
        return 0
    return int(fb_score)


def build_catalog_lookup(
    data_dir: Path,
    emb_dir: Path,
    blocklist: ZeroLeakageBlocklist,
    *,
    wave34_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Load 141,782-track catalog metadata, artist IDs, block masks, and text/MBID lookup maps.

    When `wave34_manifest_path` is provided, aligns wave34-space `final_test_artist_ids` /
    `val_artist_ids` to current catalog space via the shared
    `align_final_test_artist_ids_to_catalog` helper BEFORE computing ft/val artist track sets.
    """
    emb_manifest = json.loads((emb_dir / "manifest.json").read_text(encoding="utf-8"))
    track_ids = [str(x) for x in emb_manifest["track_ids"]]
    n_tracks = len(track_ids)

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
    if blocklist.base_blocklist is not None:
        catalog_index.apply_zero_leakage_blocklist(
            blocklist.base_blocklist,
            catalog_name=CATALOG_NAME,
            block_unverified_metadata=True,
        )
        blocked_tracks = set(blocklist.base_blocklist.blocked_track_indices[CATALOG_NAME])
    else:
        blocked_tracks = set()

    artist_ids_cat = catalog_index.artist_ids.astype(np.int32)

    # Load full 7-field canonical metadata per catalog idx
    stem_to_meta: dict[str, dict[str, str]] = {}
    for mp in meta_paths:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                stem = str(rec.get("stem") or rec.get("track_id") or "").strip()
                if stem:
                    stem_to_meta[stem] = canonical_catalog_meta(rec)

    cat_meta_by_idx: dict[int, dict[str, str]] = {}
    for idx, tid in enumerate(track_ids):
        m = stem_to_meta.get(tid)
        if m is not None:
            cat_meta_by_idx[idx] = m

    # Wave-7 p0-1: align wave34-space final_test/val artist IDs to current catalog space
    # BEFORE any comparison, so artist-level blocking and overlap checks cannot pass vacuously.
    # ALWAYS call the align helper -- it fails closed when old-space IDs are present but the
    # wave34 manifest is missing (wave34_manifest_path=None or nonexistent file).
    align_info = align_final_test_artist_ids_to_catalog(
        blocklist,
        artist_ids_cat,
        wave34_manifest_path=wave34_manifest_path,
    )

    # Enforce strict 7-field + final_test blocking
    ft_artist_tracks = {
        idx for idx in range(n_tracks) if int(artist_ids_cat[idx]) in blocklist.final_test_artist_ids
    }
    val_artist_tracks = {
        idx for idx in range(n_tracks) if int(artist_ids_cat[idx]) in blocklist.val_artist_ids
    }
    blocked_tracks.update(blocklist.final_test_track_indices)
    blocked_tracks.update(ft_artist_tracks)

    extra_blocked = 0
    for idx, m in cat_meta_by_idx.items():
        if idx in blocked_tracks:
            continue
        is_bl, _ = blocklist.is_track_blocked(
            track_idx=idx,
            artist_id=int(artist_ids_cat[idx]),
            meta=m,
        )
        if is_bl:
            blocked_tracks.add(idx)
            extra_blocked += 1

    # Build fast lookup maps ONLY for non-blocked, non-val_artist tracks (safe for external train sources)
    art_title_norm_to_idx: dict[str, int] = {}
    art_title_coll_to_idx: dict[str, int] = {}
    rec_mbid_to_idx: dict[str, int] = {}
    train_eligible_tracks = 0
    for idx in range(n_tracks):
        if idx in blocked_tracks or idx in val_artist_tracks:
            continue
        m = cat_meta_by_idx.get(idx)
        if m is None:
            continue
        train_eligible_tracks += 1
        atn = m.get("art_title_norm", "")
        atc = m.get("art_title_coll", "")
        rm = m.get("recording_mbid", "")
        if atn and atn not in art_title_norm_to_idx:
            art_title_norm_to_idx[atn] = idx
        if atc and atc not in art_title_coll_to_idx:
            art_title_coll_to_idx[atc] = idx
        if rm and rm not in rec_mbid_to_idx and rm not in blocklist.blocked_recording_mbids:
            rec_mbid_to_idx[rm] = idx

    return {
        "n_tracks": n_tracks,
        "track_ids": track_ids,
        "artist_ids_cat": artist_ids_cat,
        "cat_meta_by_idx": cat_meta_by_idx,
        "blocked_tracks": blocked_tracks,
        "extra_blocked": extra_blocked,
        "ft_artist_tracks": ft_artist_tracks,
        "val_artist_tracks": val_artist_tracks,
        "art_title_norm_to_idx": art_title_norm_to_idx,
        "art_title_coll_to_idx": art_title_coll_to_idx,
        "rec_mbid_to_idx": rec_mbid_to_idx,
        "train_eligible_tracks": train_eligible_tracks,
        "artist_id_align_info": align_info,
    }


def build_or_load_canonical_mbid_map(
    cache_path: Path,
    art_title_norm_to_idx: dict[str, int],
    art_title_coll_to_idx: dict[str, int],
    *,
    blocked_recording_mbids: set[str] | frozenset[str] = frozenset(),
    canonical_url: str = DEFAULT_CANONICAL_MB_URL,
    skip_download: bool = False,
) -> dict[str, int]:
    """Stream MetaBrainz canonical_musicbrainz_data.csv (no disk unpack) to map recording_mbid -> item_idx."""
    blocked_low = {str(m).strip().lower() for m in blocked_recording_mbids if m}
    if cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        filtered: dict[str, int] = {}
        n_scrubbed = 0
        for k, v in data.items():
            kl = str(k).strip().lower()
            if not kl or kl in blocked_low:
                n_scrubbed += 1
                continue
            filtered[kl] = int(v)
        if n_scrubbed > 0:
            tmp = cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(filtered), encoding="utf-8")
            os.replace(tmp, cache_path)
            print(
                f"[mbid_map] scrubbed {n_scrubbed} blocked recording_mbids from cached {cache_path.name}",
                flush=True,
            )
        return filtered
    if skip_download:
        return {}

    _check_disk_free(cache_path.parent)
    print(f"[mbid_map] streaming {canonical_url} (on-the-fly zstd filter, 0 unpacked disk)...", flush=True)
    t0 = time.perf_counter()
    curl_proc = subprocess.Popen(
        ["curl", "-fsSL", "--connect-timeout", "30", "--retry", "3", canonical_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    zstd_proc = subprocess.Popen(
        ["zstd", "-dc"],
        stdin=curl_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert curl_proc.stdout is not None
    curl_proc.stdout.close()

    mbid_to_idx: dict[str, int] = {}
    rows_scanned = 0
    try:
        assert zstd_proc.stdout is not None
        with tarfile.open(fileobj=zstd_proc.stdout, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if not member.name.endswith("canonical_musicbrainz_data.csv"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                line_iter = (raw_l.decode("utf-8", errors="ignore") for raw_l in fobj)
                reader = csv.DictReader(line_iter)
                for row in reader:
                    rows_scanned += 1
                    rmbid = (row.get("recording_mbid") or "").strip().lower()
                    if not rmbid or rmbid in blocked_low:
                        continue
                    art = row.get("artist_credit_name") or ""
                    title = row.get("recording_name") or ""
                    if not art or not title:
                        continue
                    a_s = normalize_artist(art)
                    t_s = normalize_title(title)
                    if not a_s or not t_s:
                        continue
                    idx = art_title_norm_to_idx.get(f"{a_s}||{t_s}")
                    if idx is None:
                        ac = collapse_artist_text(a_s)
                        tc = collapse_artist_text(t_s)
                        if ac and tc:
                            idx = art_title_coll_to_idx.get(f"{ac}||{tc}")
                    if idx is not None and rmbid not in mbid_to_idx:
                        mbid_to_idx[rmbid] = int(idx)
                    if rows_scanned % 2_000_000 == 0:
                        print(
                            f"[mbid_map] scanned {rows_scanned:,} rows -> matched {len(mbid_to_idx):,} mbids "
                            f"({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
                break
    finally:
        for p in (zstd_proc, curl_proc):
            try:
                p.terminate()
            except Exception:
                pass
            try:
                p.wait(timeout=5)
            except Exception:
                pass

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(mbid_to_idx), encoding="utf-8")
    os.replace(tmp, cache_path)
    print(
        f"[mbid_map] DONE: scanned {rows_scanned:,} rows -> {len(mbid_to_idx):,} recording_mbids "
        f"({len(set(mbid_to_idx.values())):,} unique catalog tracks) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return mbid_to_idx


def build_or_load_msid_mbid_map(
    cache_path: Path,
    clean_mbid_to_idx: dict[str, int],
    *,
    blocked_recording_mbids: set[str] | frozenset[str] = frozenset(),
    msid_url: str = DEFAULT_MSID_MBID_URL,
    skip_download: bool = False,
) -> dict[str, str]:
    """Stream ListenBrainz msid-mbid-mapping (0 disk unpack) keeping ONLY clean catalog MBIDs.

    Strictly scrubs `blocked_recording_mbids` on BOTH build and cached JSON reload.
    """
    blocked_low = {str(m).strip().lower() for m in blocked_recording_mbids if m}
    valid_mbids = {
        str(m).strip().lower()
        for m in clean_mbid_to_idx.keys()
        if m and str(m).strip().lower() not in blocked_low
    }
    if cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        filtered: dict[str, str] = {}
        n_scrubbed = 0
        for msid, mbid in data.items():
            ms = str(msid).strip().lower()
            mb = str(mbid).strip().lower()
            if not ms or not mb or mb in blocked_low or (valid_mbids and mb not in valid_mbids):
                n_scrubbed += 1
                continue
            filtered[ms] = mb
        if n_scrubbed > 0:
            tmp = cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(filtered), encoding="utf-8")
            os.replace(tmp, cache_path)
            print(
                f"[msid_map] scrubbed {n_scrubbed} blocked/stale entries from cached {cache_path.name}",
                flush=True,
            )
        return filtered
    if skip_download or not valid_mbids:
        return {}

    _check_disk_free(cache_path.parent)
    print(f"[msid_map] streaming {msid_url} (on-the-fly bzip2 filter, 0 unpacked disk)...", flush=True)
    t0 = time.perf_counter()
    bz_bin = "lbzip2" if shutil.which("lbzip2") else "bzip2"
    curl_proc = subprocess.Popen(
        ["curl", "-fsSL", "--connect-timeout", "30", "--retry", "3", msid_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    bz_proc = subprocess.Popen(
        [bz_bin, "-dc"],
        stdin=curl_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert curl_proc.stdout is not None
    curl_proc.stdout.close()

    msid_to_mbid: dict[str, str] = {}
    rows_scanned = 0
    try:
        assert bz_proc.stdout is not None
        with tarfile.open(fileobj=bz_proc.stdout, mode="r|") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                for raw_line in fobj:
                    rows_scanned += 1
                    try:
                        rec = json.loads(raw_line)
                    except Exception:
                        continue
                    mb = str(rec.get("mb_recording_mbid") or "").strip().lower()
                    if not mb or mb in blocked_low or mb not in valid_mbids:
                        continue
                    ms = str(rec.get("msb_recording_msid") or "").strip().lower()
                    if ms and ms not in msid_to_mbid:
                        msid_to_mbid[ms] = mb
                    if rows_scanned % 5_000_000 == 0:
                        print(
                            f"[msid_map] scanned {rows_scanned:,} rows -> matched {len(msid_to_mbid):,} msids "
                            f"({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
    finally:
        for p in (bz_proc, curl_proc):
            try:
                p.terminate()
            except Exception:
                pass
            try:
                p.wait(timeout=5)
            except Exception:
                pass

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(msid_to_mbid), encoding="utf-8")
    os.replace(tmp, cache_path)
    print(
        f"[msid_map] DONE: scanned {rows_scanned:,} rows -> {len(msid_to_mbid):,} msids "
        f"({len(set(msid_to_mbid.values())):,} unique MBIDs) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return msid_to_mbid


def _parse_feedback_score(val: Any) -> int:
    """Parse ListenBrainz feedback score: returns -1 (hate/dislike), +1 (love/like), or 0."""
    if val is None:
        return 0
    if isinstance(val, (int, float)):
        iv = int(val)
        return 1 if iv > 0 else (-1 if iv < 0 else 0)
    s = str(val).strip().lower()
    if s in ("-1", "hate", "dislike", "bad_recommendation"):
        return -1
    if s in ("1", "+1", "love", "like"):
        return 1
    return 0


def stream_lb_feedback_dump(
    download_dir: Path,
    mbid_to_idx: dict[str, int],
    blocklist: ZeroLeakageBlocklist,
    blocked_tracks: set[int],
    val_artist_tracks: set[int],
    *,
    msid_to_mbid: dict[str, str] | None = None,
    feedback_url: str = DEFAULT_LB_FEEDBACK_URL,
    skip_download: bool = False,
) -> tuple[dict[str, dict[int, tuple[int, int]]], dict[str, int]]:
    """Download/stream the 94 MB ListenBrainz CC0 feedback dump (-1 hate / +1 love).

    Resolves both `recording_mbid` (recommendations/) and `recording_msid -> recording_mbid`
    (listens/), strictly scrubbing every resolved MBID, track, and user through `blocklist`.
    """
    stats = {
        "raw_lines": 0,
        "matched_events": 0,
        "matched_via_mbid": 0,
        "matched_via_msid": 0,
        "hate_events": 0,
        "love_events": 0,
        "blocked_users_dropped": 0,
        "blocked_tracks_dropped": 0,
        "bad_ts_dropped": 0,
        "unique_users": 0,
    }
    if not mbid_to_idx:
        return {}, stats

    archive_path = download_dir / Path(feedback_url).name
    if not archive_path.is_file():
        if skip_download:
            return {}, stats
        _check_disk_free(download_dir)
        print(f"[lb_feedback] downloading {feedback_url} (~94 MB)...", flush=True)
        tmp = archive_path.with_name(f".part_{archive_path.name}")
        subprocess.run(
            ["curl", "-fsSL", "--connect-timeout", "30", "--retry", "3", "-o", str(tmp), feedback_url],
            check=True,
        )
        os.replace(tmp, archive_path)

    user_fb: dict[str, dict[int, tuple[int, int]]] = defaultdict(dict)
    zstd_proc = subprocess.Popen(
        ["zstd", "-dc", str(archive_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert zstd_proc.stdout is not None
        with tarfile.open(fileobj=zstd_proc.stdout, mode="r|") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                for raw_line in fobj:
                    stats["raw_lines"] += 1
                    try:
                        rec = json.loads(raw_line)
                    except Exception:
                        continue
                    score_raw = rec.get("feedback")
                    if score_raw is None:
                        score_raw = rec.get("score")
                    if score_raw is None:
                        score_raw = rec.get("rating")
                    score = _parse_feedback_score(score_raw)
                    if score == 0:
                        continue
                    rmbid = str(rec.get("recording_mbid") or "").strip().lower()
                    via_msid = False
                    if not rmbid or rmbid == "none":
                        if msid_to_mbid:
                            rmsid = str(rec.get("recording_msid") or "").strip().lower()
                            if rmsid and rmsid != "none":
                                rmbid = msid_to_mbid.get(rmsid, "")
                                via_msid = bool(rmbid)
                    if not rmbid or rmbid == "none":
                        continue
                    if rmbid in blocklist.blocked_recording_mbids:
                        stats["blocked_tracks_dropped"] += 1
                        continue
                    idx = mbid_to_idx.get(rmbid)
                    if idx is None:
                        continue
                    if idx in blocked_tracks or idx in val_artist_tracks:
                        stats["blocked_tracks_dropped"] += 1
                        continue
                    uname = str(rec.get("user_name") or "").strip()
                    if not uname:
                        continue
                    is_ub, _ = blocklist.is_user_blocked(username=uname)
                    if is_ub:
                        stats["blocked_users_dropped"] += 1
                        continue
                    unorm = normalize_text(uname)
                    if not unorm:
                        continue
                    ts = _parse_iso_ts(rec.get("created"))
                    if ts <= 0:
                        stats["bad_ts_dropped"] += 1
                        continue
                    prev = user_fb[unorm].get(idx)
                    if prev is None or ts >= prev[1]:
                        user_fb[unorm][idx] = (score, ts)
                    stats["matched_events"] += 1
                    if via_msid:
                        stats["matched_via_msid"] += 1
                    else:
                        stats["matched_via_mbid"] += 1
                    if score < 0:
                        stats["hate_events"] += 1
                    else:
                        stats["love_events"] += 1
    finally:
        try:
            zstd_proc.terminate()
        except Exception:
            pass
        try:
            zstd_proc.wait(timeout=5)
        except Exception:
            pass

    stats["unique_users"] = len(user_fb)
    print(f"[lb_feedback] DONE: {stats}", flush=True)
    return dict(user_fb), stats


def iter_mpd_clean_playlists(
    art_title_norm_to_idx: dict[str, int],
    art_title_coll_to_idx: dict[str, int],
    blocklist: ZeroLeakageBlocklist,
    blocked_tracks: set[int],
    val_artist_tracks: set[int],
    *,
    artist_ids_cat: np.ndarray,
    mpd_repo: str = DEFAULT_MPD_HF_REPO,
    max_slices: int = 100,
    min_tracks: int = 4,
    min_artists: int = 2,
    max_seq_len: int = 257,
) -> tuple[Iterator[tuple[int, str, list[tuple[int, int]]]], dict[str, int]]:
    """Stream clean Spotify MPD slices from HuggingFace without writing slices to disk."""
    stats = {
        "slices_requested": int(max_slices),
        "slices_streamed": 0,
        "slices_skipped_sealed": 0,
        "playlists_scanned": 0,
        "playlists_dropped_sealed_pid": 0,
        "playlists_kept": 0,
        "events_kept": 0,
    }
    if max_slices <= 0:
        return iter(()), stats

    from huggingface_hub import HfApi
    import requests

    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files(mpd_repo, repo_type="dataset")
        if f.startswith("data/mpd.slice.") and f.endswith(".json")
    )
    clean_slices: list[str] = []
    for f in all_files:
        is_b, _ = blocklist.is_user_blocked(mpd_slice=f)
        if is_b:
            stats["slices_skipped_sealed"] += 1
            continue
        clean_slices.append(f)
        if len(clean_slices) >= max_slices:
            break

    def _gen() -> Iterator[tuple[int, str, list[tuple[int, int]]]]:
        session = requests.Session()
        for sl_idx, rel_path in enumerate(clean_slices):
            url = f"https://huggingface.co/datasets/{mpd_repo}/resolve/main/{rel_path}"
            try:
                resp = session.get(url, timeout=60)
                resp.raise_for_status()
                doc = resp.json()
            except Exception as e:
                print(f"[mpd] warning: slice {rel_path} failed ({e}), skipping", flush=True)
                continue
            stats["slices_streamed"] += 1
            for pl in doc.get("playlists", []):
                stats["playlists_scanned"] += 1
                pid = int(pl.get("pid", -1))
                if pid < 0:
                    continue
                is_b, _ = blocklist.is_user_blocked(mpd_pid=pid, mpd_slice=rel_path)
                if is_b:
                    stats["playlists_dropped_sealed_pid"] += 1
                    continue
                mod_ts = max(0, int(pl.get("modified_at") or 0))
                matched: list[tuple[int, int]] = []
                seen_items: set[int] = set()
                seen_arts: set[int] = set()
                for tr in pl.get("tracks", []):
                    a_s = normalize_artist(tr.get("artist_name") or "")
                    t_s = normalize_title(tr.get("track_name") or "")
                    if not a_s or not t_s:
                        continue
                    idx = art_title_norm_to_idx.get(f"{a_s}||{t_s}")
                    if idx is None:
                        ac = collapse_artist_text(a_s)
                        tc = collapse_artist_text(t_s)
                        if ac and tc:
                            idx = art_title_coll_to_idx.get(f"{ac}||{tc}")
                    if idx is None or idx in blocked_tracks or idx in val_artist_tracks:
                        continue
                    if idx in seen_items:
                        continue
                    seen_items.add(idx)
                    aid = int(artist_ids_cat[idx])
                    if aid >= 0:
                        seen_arts.add(aid)
                    matched.append((mod_ts, idx))
                    if len(matched) >= max_seq_len:
                        break
                if len(matched) >= min_tracks and len(seen_arts) >= min_artists:
                    stats["playlists_kept"] += 1
                    stats["events_kept"] += len(matched)
                    yield pid, rel_path, matched
            if (sl_idx + 1) % 20 == 0:
                print(
                    f"[mpd] streamed {sl_idx + 1}/{len(clean_slices)} slices -> "
                    f"kept {stats['playlists_kept']:,} playlists, {stats['events_kept']:,} events",
                    flush=True,
                )

    return _gen(), stats


def iter_mlhd_clean_users(
    mbid_to_idx: dict[str, int],
    blocklist: ZeroLeakageBlocklist,
    blocked_tracks: set[int],
    val_artist_tracks: set[int],
    *,
    shards: list[str],
    mlhd_base_url: str = DEFAULT_MLHD_BASE_URL,
    min_seq_len: int = 4,
    max_seq_len: int = 4096,
    max_users_per_shard: int = 0,
    max_wall_sec: float = 0.0,
) -> tuple[Iterator[tuple[str, list[tuple[int, int]]]], dict[str, int]]:
    """Stream MLHD+ CC0 tar shards directly over HTTP (0 disk staging) via recording_mbid -> item_idx."""
    stats = {
        "shards_requested": len(shards),
        "shards_completed": 0,
        "users_scanned": 0,
        "users_kept": 0,
        "events_kept": 0,
        "stopped_by_time_budget": 0,
    }
    if not shards or not mbid_to_idx:
        return iter(()), stats

    def _gen() -> Iterator[tuple[str, list[tuple[int, int]]]]:
        t_start = time.perf_counter()
        for shard_id in shards:
            url = f"{mlhd_base_url}/mlhdplus-complete-{shard_id}.tar"
            print(f"[mlhd+] streaming {url} (0 disk staging)...", flush=True)
            curl_proc = subprocess.Popen(
                ["curl", "-fsSL", "--connect-timeout", "30", "--retry", "2", url],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            shard_users_kept = 0
            try:
                assert curl_proc.stdout is not None
                with tarfile.open(fileobj=curl_proc.stdout, mode="r|") as tf:
                    for member in tf:
                        if max_wall_sec > 0 and (time.perf_counter() - t_start) >= max_wall_sec:
                            stats["stopped_by_time_budget"] = 1
                            print(
                                f"[mlhd+] reached time budget ({max_wall_sec:.0f}s) on shard {shard_id}",
                                flush=True,
                            )
                            return
                        if not member.isfile() or not member.name.endswith(".txt.zst"):
                            continue
                        stats["users_scanned"] += 1
                        uid = Path(member.name).name.replace(".txt.zst", "")
                        is_b, _ = blocklist.is_user_blocked(username=uid)
                        if is_b:
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw_zst = fobj.read()
                        if not raw_zst:
                            continue
                        dec_bytes = decompress_zstd(raw_zst)
                        if not dec_bytes:
                            continue
                        ev_list: list[tuple[int, int]] = []
                        for line in dec_bytes.splitlines():
                            parts = line.split(b"\t")
                            if len(parts) < 4:
                                continue
                            rmbid = parts[3].decode("ascii", errors="ignore").strip().lower()
                            if not rmbid or rmbid in blocklist.blocked_recording_mbids:
                                continue
                            idx = mbid_to_idx.get(rmbid)
                            if idx is None or idx in blocked_tracks or idx in val_artist_tracks:
                                continue
                            try:
                                ts = int(parts[0])
                            except ValueError:
                                continue
                            ev_list.append((ts, idx))
                        if len(ev_list) < min_seq_len:
                            continue
                        ev_list.sort(key=lambda x: x[0])
                        # Deduplicate exact (ts, item_idx)
                        dedup: list[tuple[int, int]] = []
                        prev_pair: tuple[int, int] | None = None
                        for pair in ev_list:
                            if pair != prev_pair:
                                dedup.append(pair)
                                prev_pair = pair
                        if len(dedup) < min_seq_len:
                            continue
                        if len(dedup) > max_seq_len:
                            dedup = dedup[-max_seq_len:]
                        stats["users_kept"] += 1
                        stats["events_kept"] += len(dedup)
                        shard_users_kept += 1
                        yield uid, dedup
                        if stats["users_scanned"] % 1000 == 0:
                            print(
                                f"[mlhd+:{shard_id}] scanned={stats['users_scanned']:,} "
                                f"kept={stats['users_kept']:,} events={stats['events_kept']:,} "
                                f"({time.perf_counter() - t_start:.1f}s)",
                                flush=True,
                            )
                        if max_users_per_shard > 0 and shard_users_kept >= max_users_per_shard:
                            break
                stats["shards_completed"] += 1
            finally:
                try:
                    curl_proc.terminate()
                except Exception:
                    pass
                try:
                    curl_proc.wait(timeout=5)
                except Exception:
                    pass

    return _gen(), stats


def _write_csr_and_v2_signals(
    out_dir: Path,
    *,
    u_ptr: np.ndarray,
    u_split: np.ndarray,
    u_hash: np.ndarray,
    item_idx: np.ndarray,
    artist_id: np.ndarray,
    timestamp: np.ndarray,
    delta_prev_sec: np.ndarray,
    session_boundary: np.ndarray,
    completion: np.ndarray,
    source_id: np.ndarray,
    explicit_feedback: np.ndarray,
    session_gap_sec: float = SESSION_GAP_SEC,
) -> dict[str, Any]:
    """Write v1-compatible + v2 graded-engagement + Wave 0.3 multi-source `.npy` memmaps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_events = int(len(item_idx))
    n_users = int(len(u_split))

    np.save(out_dir / "user_ptr.npy", u_ptr.astype(np.int64))
    np.save(out_dir / "user_split.npy", u_split.astype(np.uint8))
    np.save(out_dir / "user_hash.npy", u_hash.astype(np.uint8))
    np.save(out_dir / "item_idx.npy", item_idx.astype(np.int32))
    np.save(out_dir / "artist_id.npy", artist_id.astype(np.int32))
    np.save(out_dir / "timestamp.npy", timestamp.astype(np.int64))
    np.save(out_dir / "delta_prev_sec.npy", delta_prev_sec.astype(np.float32))
    np.save(out_dir / "session_boundary.npy", session_boundary.astype(np.uint8))
    np.save(out_dir / "completion.npy", completion.astype(np.float16))
    np.save(out_dir / "source_id.npy", source_id.astype(np.uint8))
    np.save(out_dir / "explicit_feedback.npy", explicit_feedback.astype(np.int8))

    # Allocate v2 & Wave 0.3 memmaps directly on disk to keep peak RSS low
    specs: list[tuple[str, Any]] = [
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
    ]
    mmaps = {
        name: np.lib.format.open_memmap(
            out_dir / f"{name}.npy", mode="w+", dtype=dt, shape=(n_events,)
        )
        for name, dt in specs
    }

    agg = {
        "sticky_events": 0,
        "one_and_done_events": 0,
        "rapid_advance_skips": 0,
        "explicit_hate_events": int((explicit_feedback < 0).sum()),
        "explicit_love_events": int((explicit_feedback > 0).sum()),
        "val_one_and_done_zero_verified": True,
    }

    for u in range(n_users):
        s = int(u_ptr[u])
        e = int(u_ptr[u + 1])
        if e <= s:
            continue
        is_train = int(u_split[u]) == SPLIT_TRAIN
        sig = compute_graded_engagement_v2(
            item_idx=item_idx[s:e],
            artist_id=artist_id[s:e],
            timestamp=timestamp[s:e],
            source_id=source_id[s:e],
            explicit_feedback=explicit_feedback[s:e],
            delta_prev_sec=delta_prev_sec[s:e],
            completion_v1=completion[s:e],
            is_train=is_train,
            session_gap_sec=session_gap_sec,
        )
        for name, _ in specs:
            mmaps[name][s:e] = sig[name]
        if is_train:
            agg["sticky_events"] += int(sig["sticky_flag"].sum())
            agg["one_and_done_events"] += int(sig["one_and_done_flag"].sum())
            agg["rapid_advance_skips"] += int(sig["rapid_advance_skip_flag"].sum())
        else:
            if int(sig["one_and_done_flag"].sum()) != 0:
                agg["val_one_and_done_zero_verified"] = False

    for mm in mmaps.values():
        mm.flush()

    assert agg["val_one_and_done_zero_verified"], "FAIL-CLOSED: val one_and_done_flag must be 0"
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 0.3 Multi-Source Graded-Engagement Taste Packer.")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--lb-dir", type=str, default="outputs/lb_user_scale")
    ap.add_argument("--emb-dir", type=str, default="data/wave4_v231_polish_embeddings")
    ap.add_argument("--out-dir", type=str, default="outputs/wave0_multi_source_v2")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--min-seq-len", type=int, default=4)
    ap.add_argument("--session-gap-sec", type=float, default=SESSION_GAP_SEC)
    ap.add_argument("--smoke-buckets", type=int, default=0)
    ap.add_argument("--mpd-max-slices", type=int, default=150)
    ap.add_argument("--mlhd-shards", type=str, default="0", help="Comma-separated MLHD+ shard IDs (e.g. '0,1' or '').")
    ap.add_argument("--mlhd-max-users-per-shard", type=int, default=0)
    ap.add_argument("--mlhd-max-wall-sec", type=float, default=600.0)
    ap.add_argument("--skip-lb-feedback", action="store_true")
    ap.add_argument("--skip-canonical-mbid", action="store_true")
    ap.add_argument("--baseline-shards-dir", type=str, default="data/shards_4096_v2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    lb_dir = Path(args.lb_dir)
    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    dl_dir = out_dir / "downloads"
    free_gib_start = _check_disk_free(out_dir)

    print(f"[wave0.3] start | free_disk={free_gib_start:.2f} GiB | out={out_dir}", flush=True)

    # 1. Unified ZeroLeakageBlocklist (p6, ug1k, library.db, 3000 sealed MPD PIDs, s2026 final_test)
    blocklist = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        lb_dir=lb_dir,
        require_sealed_mpd=True,
        require_s2026_final_test=True,
    )
    cat = build_catalog_lookup(
        data_dir,
        emb_dir,
        blocklist,
        wave34_manifest_path=lb_dir / "stage2_wide_pairs/wave34_train_manifest.json",
    )
    n_tracks = cat["n_tracks"]
    artist_ids_cat = cat["artist_ids_cat"]
    blocked_tracks = cat["blocked_tracks"]
    ft_artist_tracks = cat["ft_artist_tracks"]
    val_artist_tracks = cat["val_artist_tracks"]
    cat_meta_by_idx = cat["cat_meta_by_idx"]

    print(
        f"[wave0.3] catalog={n_tracks:,} train_eligible={cat['train_eligible_tracks']:,} "
        f"blocked_tracks={len(blocked_tracks):,} (extra_7field={cat['extra_blocked']}) "
        f"blocked_mpd_pids={len(blocklist.blocked_mpd_pids):,} "
        f"blocked_users_norm={len(blocklist.blocked_usernames_norm):,}",
        flush=True,
    )

    # 2. Canonical recording_mbid -> catalog_idx (streamed 0-disk-unpack, cached <5 MB)
    mbid_cache = out_dir / "canonical_mbid_to_catalog_idx.json"
    mbid_to_idx = dict(cat["rec_mbid_to_idx"])
    if not args.skip_canonical_mbid:
        cm = build_or_load_canonical_mbid_map(
            mbid_cache,
            cat["art_title_norm_to_idx"],
            cat["art_title_coll_to_idx"],
            blocked_recording_mbids=blocklist.blocked_recording_mbids,
            skip_download=False,
        )
        mbid_to_idx.update(cm)

    # 3. ListenBrainz CC0 feedback dump (-1 hate / +1 love, ~94 MB)
    user_fb_map: dict[str, dict[int, tuple[int, int]]] = {}
    fb_stats: dict[str, int] = {}
    if not args.skip_lb_feedback and mbid_to_idx:
        user_fb_map, fb_stats = stream_lb_feedback_dump(
            dl_dir,
            mbid_to_idx,
            blocklist,
            blocked_tracks,
            val_artist_tracks,
        )

    # Accumulators for unified CSR
    u_ptr_list: list[int] = [0]
    u_split_list: list[int] = []
    u_hash_list: list[bytes] = []
    item_chunks: list[np.ndarray] = []
    art_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []
    dp_chunks: list[np.ndarray] = []
    sb_chunks: list[np.ndarray] = []
    comp_chunks: list[np.ndarray] = []
    src_chunks: list[np.ndarray] = []
    fb_chunks: list[np.ndarray] = []

    kept_train_tracks: set[int] = set()
    kept_train_artists: set[int] = set()
    kept_val_tracks: set[int] = set()
    kept_val_artists: set[int] = set()
    kept_usernames: set[str] = set()
    kept_mpd_pids: set[int] = set()
    kept_mpd_slices: set[str] = set()
    per_source_users: Counter[str] = Counter()
    per_source_events: Counter[str] = Counter()
    per_source_tracks: dict[str, set[int]] = defaultdict(set)
    per_source_artists: dict[str, set[int]] = defaultdict(set)

    def _append_user(
        *,
        split: int,
        u_hash: bytes,
        items: np.ndarray,
        ts: np.ndarray,
        comp: np.ndarray,
        src: np.ndarray,
        fb: np.ndarray,
        source_label: str,
    ) -> None:
        L = len(items)
        if L < int(args.min_seq_len):
            return
        arts = artist_ids_cat[items].astype(np.int32)
        dp = np.zeros(L, dtype=np.float32)
        sb = np.zeros(L, dtype=np.uint8)
        sb[0] = 1
        if L >= 2:
            diffs = np.maximum(ts[1:] - ts[:-1], 0).astype(np.float32)
            dp[1:] = diffs
            sb[1:] = (diffs >= float(args.session_gap_sec)).astype(np.uint8)

        u_ptr_list.append(u_ptr_list[-1] + L)
        u_split_list.append(int(split))
        u_hash_list.append(u_hash)
        item_chunks.append(items.astype(np.int32))
        art_chunks.append(arts)
        ts_chunks.append(ts.astype(np.int64))
        dp_chunks.append(dp)
        sb_chunks.append(sb)
        comp_chunks.append(comp.astype(np.float16))
        src_chunks.append(src.astype(np.uint8))
        fb_chunks.append(fb.astype(np.int8))

        it_set = set(items.tolist())
        ar_set = {int(a) for a in arts.tolist() if int(a) >= 0}
        if split == SPLIT_TRAIN:
            kept_train_tracks.update(it_set)
            kept_train_artists.update(ar_set)
            per_source_users[source_label] += 1
            per_source_events[source_label] += L
            per_source_tracks[source_label].update(it_set)
            per_source_artists[source_label].update(ar_set)
        else:
            kept_val_tracks.update(it_set)
            kept_val_artists.update(ar_set)

    # 4. Stream local ListenBrainz raw_buckets (SOURCE_LB = 0) + join LB explicit feedback
    buckets_dir = lb_dir / "raw_buckets"
    n_buckets = int(args.smoke_buckets) if int(args.smoke_buckets) > 0 else N_BUCKETS
    lb_seen_unorms: set[str] = set()
    lb_fb_matched_users = 0
    lb_fb_injected_events = 0
    ft_users_dropped = 0
    for b_id in range(n_buckets):
        bp = buckets_dir / f"b_{b_id:02d}.bin"
        if not bp.is_file() or bp.stat().st_size == 0:
            continue
        raw = bp.read_bytes()
        pos = 0
        n = len(raw)
        by_user_raw: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        while pos + REC_STRUCT.size <= n:
            ulen, ts_int, item_idx_i, comp_i16 = REC_STRUCT.unpack_from(raw, pos)
            pos += REC_STRUCT.size
            u_str = raw[pos : pos + ulen].decode("utf-8", errors="ignore")
            pos += ulen
            if item_idx_i >= n_tracks:
                continue
            is_ub, _ = blocklist.is_user_blocked(username=u_str)
            if is_ub:
                continue
            by_user_raw[u_str].append((ts_int, item_idx_i, comp_i16))

        for u_str, recs in by_user_raw.items():
            recs.sort(key=lambda x: x[0])
            # Exact s2026 split assignment on pre-ft-scrub last valid event
            last_non_blocked_item: int | None = None
            for _, it, _ in reversed(recs):
                if it not in blocked_tracks or it in ft_artist_tracks:
                    last_non_blocked_item = it
                    break
            if last_non_blocked_item is None:
                continue
            last_aid = int(artist_ids_cat[last_non_blocked_item])
            if last_aid in blocklist.final_test_artist_ids or last_non_blocked_item in blocklist.final_test_track_indices:
                ft_users_dropped += 1
                blocklist.add_blocked_user(
                    username=u_str,
                    user_hash=hashlib.blake2b(u_str.encode("utf-8"), digest_size=12).digest(),
                )
                continue
            split = SPLIT_VAL if last_aid in blocklist.val_artist_ids else SPLIT_TRAIN

            unorm = normalize_text(u_str)
            lb_seen_unorms.add(unorm)
            fb_for_u = user_fb_map.get(unorm) if split == SPLIT_TRAIN else None
            if fb_for_u:
                lb_fb_matched_users += 1

            # Filter & deduplicate (strictly causal feedback gating: ts_i >= fb_ts)
            ev_rows: list[tuple[int, int, float, int]] = []
            fb_applied_items: set[int] = set()
            prev_pair: tuple[int, int] | None = None
            for ts_i, it, c16 in recs:
                if it in blocked_tracks:
                    continue
                if split == SPLIT_TRAIN and it in val_artist_tracks:
                    continue
                pair = (ts_i, it)
                if pair == prev_pair:
                    continue
                prev_pair = pair
                c_val = float(c16) / 10000.0 if c16 >= 0 else 0.7598
                fb_val = resolve_causal_feedback_for_event(
                    ts_i, fb_for_u.get(it) if fb_for_u else None
                )
                if fb_val != 0:
                    fb_applied_items.add(it)
                ev_rows.append((ts_i, it, c_val, fb_val))

            # Inject explicit feedback strictly at its valid timestamp fb_ts (skip unparseable fb_ts <= 0)
            if fb_for_u and ev_rows:
                for fb_it, (fb_sc, fb_ts) in fb_for_u.items():
                    if fb_it in fb_applied_items or fb_it in blocked_tracks or fb_it in val_artist_tracks:
                        continue
                    if int(fb_ts) <= 0:
                        continue
                    ev_rows.append((int(fb_ts), fb_it, 0.0 if fb_sc < 0 else 1.0, int(fb_sc)))
                    lb_fb_injected_events += 1
                ev_rows.sort(key=lambda x: x[0])

            if len(ev_rows) < int(args.min_seq_len):
                continue
            if len(ev_rows) > int(args.max_seq_len):
                ev_rows = ev_rows[-int(args.max_seq_len) :]

            kept_usernames.add(u_str)
            ts_a = np.array([r[0] for r in ev_rows], dtype=np.int64)
            it_a = np.array([r[1] for r in ev_rows], dtype=np.int32)
            cp_a = np.array([r[2] for r in ev_rows], dtype=np.float16)
            fb_a = np.array([r[3] for r in ev_rows], dtype=np.int8)
            sr_a = np.full(len(ev_rows), SOURCE_LB, dtype=np.uint8)
            _append_user(
                split=split,
                u_hash=hashlib.blake2b(u_str.encode("utf-8"), digest_size=12).digest(),
                items=it_a,
                ts=ts_a,
                comp=cp_a,
                src=sr_a,
                fb=fb_a,
                source_label="LB",
            )

    # Also add new LB feedback-only train users with >= min_seq_len feedback items
    lb_fb_new_users = 0
    for unorm, fb_dict in user_fb_map.items():
        if unorm in lb_seen_unorms or len(fb_dict) < int(args.min_seq_len):
            continue
        is_ub, _ = blocklist.is_user_blocked(username=unorm)
        if is_ub:
            continue
        rows = sorted(
            (
                (int(ts), it, sc)
                for it, (sc, ts) in fb_dict.items()
                if int(ts) > 0 and it not in blocked_tracks and it not in val_artist_tracks
            ),
            key=lambda x: x[0],
        )
        if len(rows) < int(args.min_seq_len):
            continue
        if len(rows) > int(args.max_seq_len):
            rows = rows[-int(args.max_seq_len) :]
        kept_usernames.add(unorm)
        lb_fb_new_users += 1
        _append_user(
            split=SPLIT_TRAIN,
            u_hash=_user_hash12("lb_fb", unorm),
            items=np.array([r[1] for r in rows], dtype=np.int32),
            ts=np.array([r[0] for r in rows], dtype=np.int64),
            comp=np.array([0.0 if r[2] < 0 else 1.0 for r in rows], dtype=np.float16),
            src=np.full(len(rows), SOURCE_LB, dtype=np.uint8),
            fb=np.array([r[2] for r in rows], dtype=np.int8),
            source_label="LB_FEEDBACK_NEW",
        )

    print(
        f"[wave0.3] LB done: train_users={per_source_users['LB'] + per_source_users['LB_FEEDBACK_NEW']:,} "
        f"tracks={len(kept_train_tracks):,} artists={len(kept_train_artists):,} "
        f"fb_matched_u={lb_fb_matched_users:,} fb_injected={lb_fb_injected_events:,} "
        f"fb_new_u={lb_fb_new_users:,} ft_dropped={ft_users_dropped:,}",
        flush=True,
    )

    # 5. Stream clean Spotify MPD playlists (SOURCE_MPD = 2)
    mpd_iter, mpd_stats = iter_mpd_clean_playlists(
        cat["art_title_norm_to_idx"],
        cat["art_title_coll_to_idx"],
        blocklist,
        blocked_tracks,
        val_artist_tracks,
        artist_ids_cat=artist_ids_cat,
        max_slices=int(args.mpd_max_slices),
        min_tracks=int(args.min_seq_len),
        max_seq_len=min(257, int(args.max_seq_len)),
    )
    for pid, rel_path, matched in mpd_iter:
        kept_mpd_pids.add(pid)
        kept_mpd_slices.add(rel_path)
        L = len(matched)
        _append_user(
            split=SPLIT_TRAIN,
            u_hash=_user_hash12("mpd", str(pid)),
            items=np.array([m[1] for m in matched], dtype=np.int32),
            ts=np.array([m[0] for m in matched], dtype=np.int64),
            comp=np.full(L, 0.80, dtype=np.float16),
            src=np.full(L, SOURCE_MPD, dtype=np.uint8),
            fb=np.zeros(L, dtype=np.int8),
            source_label="MPD",
        )
    print(
        f"[wave0.3] MPD done: playlists={mpd_stats['playlists_kept']:,} "
        f"events={mpd_stats['events_kept']:,} | cumulative train_tracks={len(kept_train_tracks):,} "
        f"train_artists={len(kept_train_artists):,}",
        flush=True,
    )

    # 6. Stream MLHD+ CC0 shards (SOURCE_MLHD = 1)
    mlhd_shard_list = [s.strip() for s in args.mlhd_shards.split(",") if s.strip()]
    mlhd_iter, mlhd_stats = iter_mlhd_clean_users(
        mbid_to_idx,
        blocklist,
        blocked_tracks,
        val_artist_tracks,
        shards=mlhd_shard_list,
        min_seq_len=int(args.min_seq_len),
        max_seq_len=int(args.max_seq_len),
        max_users_per_shard=int(args.mlhd_max_users_per_shard),
        max_wall_sec=float(args.mlhd_max_wall_sec),
    )
    for uid, ev_list in mlhd_iter:
        kept_usernames.add(uid)
        L = len(ev_list)
        _append_user(
            split=SPLIT_TRAIN,
            u_hash=_user_hash12("mlhd", uid),
            items=np.array([e[1] for e in ev_list], dtype=np.int32),
            ts=np.array([e[0] for e in ev_list], dtype=np.int64),
            comp=np.full(L, 0.7598, dtype=np.float16),
            src=np.full(L, SOURCE_MLHD, dtype=np.uint8),
            fb=np.zeros(L, dtype=np.int8),
            source_label="MLHD+",
        )
    print(
        f"[wave0.3] MLHD+ done: users={mlhd_stats['users_kept']:,} "
        f"events={mlhd_stats['events_kept']:,} | cumulative train_tracks={len(kept_train_tracks):,} "
        f"train_artists={len(kept_train_artists):,}",
        flush=True,
    )

    # 7. Concatenate & FAIL-CLOSED Zero-Leakage Audit BEFORE writing final outputs
    u_ptr = np.array(u_ptr_list, dtype=np.int64)
    u_split = np.array(u_split_list, dtype=np.uint8)
    u_hash = (
        np.frombuffer(b"".join(u_hash_list), dtype=np.uint8).reshape(len(u_hash_list), 12)
        if u_hash_list
        else np.zeros((0, 12), dtype=np.uint8)
    )
    item_idx = np.concatenate(item_chunks) if item_chunks else np.zeros(0, dtype=np.int32)
    artist_id = np.concatenate(art_chunks) if art_chunks else np.zeros(0, dtype=np.int32)
    timestamp = np.concatenate(ts_chunks) if ts_chunks else np.zeros(0, dtype=np.int64)
    delta_prev_sec = np.concatenate(dp_chunks) if dp_chunks else np.zeros(0, dtype=np.float32)
    session_boundary = np.concatenate(sb_chunks) if sb_chunks else np.zeros(0, dtype=np.uint8)
    completion = np.concatenate(comp_chunks) if comp_chunks else np.zeros(0, dtype=np.float16)
    source_id = np.concatenate(src_chunks) if src_chunks else np.zeros(0, dtype=np.uint8)
    explicit_feedback = np.concatenate(fb_chunks) if fb_chunks else np.zeros(0, dtype=np.int8)

    all_kept_tracks = kept_train_tracks | kept_val_tracks
    all_kept_artists = kept_train_artists | kept_val_artists
    audit_report = blocklist.audit_packed_shards(
        kept_track_indices=all_kept_tracks,
        cat_meta_by_idx=cat_meta_by_idx,
        kept_artist_ids=all_kept_artists,
        kept_usernames=kept_usernames,
        kept_user_hashes=u_hash_list,
        kept_mpd_pids=kept_mpd_pids,
        kept_mpd_slices=kept_mpd_slices,
        raise_on_violation=True,
    )
    # Also assert train/val artist disjointness
    train_val_art_overlap = len(kept_train_artists & blocklist.val_artist_ids)
    assert train_val_art_overlap == 0, f"FAIL-CLOSED: train overlaps val_artists ({train_val_art_overlap})"
    audit_report["train_val_artist_overlap"] = 0

    # 8. Write shards + v2 graded engagement arrays
    _check_disk_free(shards_dir)
    eng_agg = _write_csr_and_v2_signals(
        shards_dir,
        u_ptr=u_ptr,
        u_split=u_split,
        u_hash=u_hash,
        item_idx=item_idx,
        artist_id=artist_id,
        timestamp=timestamp,
        delta_prev_sec=delta_prev_sec,
        session_boundary=session_boundary,
        completion=completion,
        source_id=source_id,
        explicit_feedback=explicit_feedback,
        session_gap_sec=float(args.session_gap_sec),
    )

    n_train_users = int((u_split == SPLIT_TRAIN).sum())
    n_val_users = int((u_split == SPLIT_VAL).sum())
    coverage_pct = round(100.0 * len(kept_train_tracks) / max(cat["train_eligible_tracks"], 1), 2)
    catalog_total_pct = round(100.0 * len(kept_train_tracks) / max(n_tracks, 1), 2)

    before_after = {
        "before_shards_4096_v2": {
            "train_users": 50978,
            "covered_tracks": 62294,
            "covered_tracks_pct_of_eligible": 47.5,
            "covered_artists": 19063,
            "explicit_hate_events": 0,
            "explicit_love_events": 0,
            "playlist_sets": 0,
        },
        "after_wave0_multi_source_v2": {
            "train_users": n_train_users,
            "val_users": n_val_users,
            "total_events": int(len(item_idx)),
            "covered_tracks": len(kept_train_tracks),
            "covered_tracks_pct_of_eligible": coverage_pct,
            "covered_tracks_pct_of_141k": catalog_total_pct,
            "covered_artists": len(kept_train_artists),
            "sticky_events": eng_agg["sticky_events"],
            "one_and_done_events": eng_agg["one_and_done_events"],
            "rapid_advance_skips": eng_agg["rapid_advance_skips"],
            "explicit_hate_events": eng_agg["explicit_hate_events"],
            "explicit_love_events": eng_agg["explicit_love_events"],
            "playlist_sets": int(mpd_stats.get("playlists_kept", 0)),
        },
        "per_source_train_breakdown": {
            src: {
                "users": int(per_source_users[src]),
                "events": int(per_source_events[src]),
                "unique_tracks": len(per_source_tracks[src]),
                "unique_artists": len(per_source_artists[src]),
            }
            for src in sorted(per_source_users.keys())
        },
        "source_stream_stats": {
            "lb_feedback": fb_stats,
            "mpd": mpd_stats,
            "mlhd_plus": mlhd_stats,
        },
    }

    audit_report["before_after_stats"] = before_after
    audit_report["built_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    audit_report["wall_s"] = round(time.perf_counter() - t0, 2)
    audit_report["peak_rss_gib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3
    )
    audit_report["free_disk_gib_after"] = round(shutil.disk_usage(out_dir).free / (1024**3), 2)

    audit_path = out_dir / "zero_leakage_audit.json"
    audit_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    uniq_splits = sorted(int(x) for x in np.unique(u_split).tolist()) if len(u_split) else []
    leakage_audit_compat = {
        "zero_overlap_verified": True,
        "final_test_user_overlap_train": 0,
        "final_test_user_overlap_val": 0,
        "final_test_unseen_artist_overlap_all_kept": int(audit_report["final_test_artist_overlaps"]),
        "blocked_track_overlap_all_kept": int(audit_report["total_violations"]),
        "train_val_artist_overlap": 0,
    }
    manifest = {
        "schema_version": "lb_causal22k_csr_v2",
        "wave0_schema_version": "wave0_multi_source_csr_v2",
        "built_utc": audit_report["built_utc"],
        "wall_s": audit_report["wall_s"],
        "n_users": int(len(u_split)),
        "n_train_users": n_train_users,
        "n_val_users": n_val_users,
        "n_events": int(len(item_idx)),
        "source_id_map": SOURCE_ID_TO_NAME,
        "zero_overlap_verified": True,
        "leakage_audit": leakage_audit_compat,
        "v1_leakage_audit_ref": leakage_audit_compat,
        "checks": {
            "unique_user_splits": uniq_splits,
            "final_test_touched": False,
            "all_finite_verified": True,
            "val_one_and_done_90d_zero": bool(eng_agg["val_one_and_done_zero_verified"]),
        },
        "audit_file": str(audit_path),
        "before_after_stats": before_after,
    }
    (shards_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[wave0.3] COMPLETE in {audit_report['wall_s']:.1f}s | "
        f"train_users={n_train_users:,} | covered_tracks={len(kept_train_tracks):,} ({coverage_pct}%) | "
        f"covered_artists={len(kept_train_artists):,} | zero_overlap=True | "
        f"free_disk={audit_report['free_disk_gib_after']:.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
