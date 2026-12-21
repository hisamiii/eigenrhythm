"""Tier-2 sealed external academic and cold-start benchmark suite (#546).

Provides two complementary external evaluation axes designed to prevent overfitting
to ListenBrainz benchmarks (`bench_p6`, `bench_underground_1k`) and expose a clean
plug-in evaluation interface (`--encoder-onnx` / `--embeddings-npz`) for `encoder_v1`
(`#530`) and `encoder_v2` (`#550`):

  1. Audio representation linear probes (frozen embeddings, zero finetuning):
     - `MagnaTagATune` (official 12/1/3 folder split, top-50 tags, ROC-AUC / PR-AUC)
     - `MTG-Jamendo` Top-50 auto-tagging (official split-0, strict clean-shard filter
       excluding `phase7_v12` shards `00..11` and `wave3` shards `12..19`)
     - Plug-in hooks: `--embeddings-npz` and `--encoder-onnx` (ONNX Runtime CPU/GPU)
  2. External cold-start user discovery ruler (zero overlap with `bench_p6`/`ug1k`):
     - Sealed held-out `Spotify MPD` cold-start user-continuation split sourced
       strictly from the 100 disjoint MPD slices excluded from Wave 3 training
       (`data/wave3_dataprep/external_lb_wave3_*.npz` and `wave3_blocklist.json`)
     - Wired directly through `eigenrhythm.bench.eval_harness` hard gates
       (`assert_zero_leakage`, `assert_depth_variance_flat`,
       `assert_beats_placebo_and_null`, `assert_neural_health`).

All reads of `data/bench_p6/corpus.sqlite`, `data/library.db`, and existing result
JSONs are strictly read-only (`mode=ro`). Zero external service coupling.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    HardGateViolation,
    RankerPlugin,
    Stage2RankerPlugin,
    assert_depth_variance_flat,
    assert_neural_health,
    run_hard_gates,
)
from eigenrhythm.bench.eval_suite import bootstrap_ci, fast_roc_auc
from eigenrhythm.bench.fast_eval import (
    compute_top_k_diversity,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
)
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, fast_pr_auc
from eigenrhythm.model.phase8_wave1 import GloPMLP500
from eigenrhythm.model.phase8_wave2 import (
    DealRank16x32Ranker,
    MiniWHALERanker,
    STRMStage2Ranker,
    fast_cap_feasible_lambdarank_loss,
    pick_torch_device,
    resolve_data_dir,
)
from eigenrhythm.model.reranker_v1 import splice_top_k_scores
from eigenrhythm.model.unified_v3 import (
    combine_track_and_artist_coherence,
    make_loo_artist_embeddings,
)
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Canonical Split Constants, Hashes & Zero-Leakage Verifiers
# ---------------------------------------------------------------------------

# Exact 100 Spotify MPD slices consumed by `scripts/prepare_wave3_pack.py`
# (`sorted(files)[:100]` of `jaxliu/Spotify_Million_Playlist_Dataset_Challenge`,
# covering PIDs 0..1999, 10000..18999, and 100000..188999).
_ALL_200_MPD_SLICES: tuple[str, ...] = tuple(
    sorted(f"data/mpd.slice.{k}-{k + 999}.json" for k in range(0, 200_000, 1000))
)
WAVE3_MPD_SLICES_100: frozenset[str] = frozenset(_ALL_200_MPD_SLICES[:100])
DISJOINT_MPD_SLICES_100: tuple[str, ...] = tuple(
    sorted(set(_ALL_200_MPD_SLICES) - WAVE3_MPD_SLICES_100)
)
_SLICE_RE = re.compile(r"mpd\.slice\.(\d+)-(\d+)\.json$")


def parse_mpd_slice_range(slice_name: str) -> tuple[int, int]:
    """Parse `(pid_start, pid_end)` inclusive range from an MPD slice filename."""
    m = _SLICE_RE.search(str(slice_name))
    if not m:
        raise ValueError(f"Unrecognized MPD slice filename: {slice_name}")
    return int(m.group(1)), int(m.group(2))


WAVE3_MPD_PID_RANGES: tuple[tuple[int, int], ...] = tuple(
    sorted(parse_mpd_slice_range(s) for s in WAVE3_MPD_SLICES_100)
)

# MTG-Jamendo shards used in `phase7_v12` (00..11) and `wave3` (12..19).
JAMENDO_TRAIN_USED_SHARDS: frozenset[str] = frozenset(f"{i:02d}" for i in range(20))

# Official MagnaTagATune 12/1/3 folder split prefixes.
MTT_TRAIN_PREFIXES: frozenset[str] = frozenset("0123456789ab")
MTT_VAL_PREFIXES: frozenset[str] = frozenset("c")
MTT_TEST_PREFIXES: frozenset[str] = frozenset("def")

# Default HF repo containing all 200 MPD slices (100 disjoint from Wave 3).
DEFAULT_MPD_DISJOINT_REPO = "shilpa-r/million-playlist-fixed"


def sha256_strings(items: Sequence[str]) -> str:
    """Deterministic SHA-256 hex digest over sorted UTF-8 strings."""
    h = hashlib.sha256()
    for s in sorted(str(x) for x in items):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def sha256_ints(items: Sequence[int]) -> str:
    """Deterministic SHA-256 hex digest over sorted integer IDs."""
    return sha256_strings([str(int(x)) for x in items])


def is_wave3_mpd_slice(slice_name: str) -> bool:
    """Return True if `slice_name` overlaps Wave 3's 100 Spotify MPD training slices."""
    norm = str(slice_name).strip()
    if norm in WAVE3_MPD_SLICES_100 or f"data/{Path(norm).name}" in WAVE3_MPD_SLICES_100:
        return True
    lo, hi = parse_mpd_slice_range(norm)
    return any(not (hi < w_lo or lo > w_hi) for w_lo, w_hi in WAVE3_MPD_PID_RANGES)


def is_wave3_mpd_pid(pid: int) -> bool:
    """Return True if Spotify MPD playlist ID `pid` falls inside Wave 3's training slices."""
    p = int(pid)
    return any(w_lo <= p <= w_hi for w_lo, w_hi in WAVE3_MPD_PID_RANGES)


def verify_mpd_disjointness(
    slice_names: Sequence[str],
    pids: Sequence[int] = (),
) -> dict[str, Any]:
    """Assert 0 overlap with Wave 3 Spotify MPD training slices and PID ranges."""
    bad_slices = [s for s in slice_names if is_wave3_mpd_slice(s)]
    if bad_slices:
        raise HardGateViolation(
            f"Spotify MPD leakage: {len(bad_slices)} slice(s) overlap Wave 3 training slices "
            f"(e.g. {bad_slices[:3]})"
        )
    bad_pids = [int(p) for p in pids if is_wave3_mpd_pid(int(p))]
    if bad_pids:
        raise HardGateViolation(
            f"Spotify MPD leakage: {len(bad_pids)} playlist PID(s) fall in Wave 3 training ranges "
            f"(e.g. {bad_pids[:5]})"
        )
    return {
        "passed": True,
        "n_slices": len(slice_names),
        "n_pids": len(pids),
        "wave3_slice_overlap": 0,
        "wave3_pid_overlap": 0,
        "slices_sha256": sha256_strings(slice_names),
        "pids_sha256": sha256_ints(pids) if len(pids) > 0 else None,
    }


def verify_zero_split_overlap(
    train_ids: Sequence[Any],
    val_ids: Sequence[Any],
    test_ids: Sequence[Any],
    *,
    label: str = "ids",
) -> dict[str, Any]:
    """Assert strict pairwise disjointness across train, val, and test partitions."""
    s_tr, s_va, s_te = set(train_ids), set(val_ids), set(test_ids)
    ov_tv = s_tr & s_va
    ov_tt = s_tr & s_te
    ov_vt = s_va & s_te
    if ov_tv or ov_tt or ov_vt:
        raise HardGateViolation(
            f"Split overlap violation on {label}: "
            f"train&val={len(ov_tv)}, train&test={len(ov_tt)}, val&test={len(ov_vt)}"
        )
    return {
        "passed": True,
        "label": label,
        "n_train": len(s_tr),
        "n_val": len(s_va),
        "n_test": len(s_te),
        "overlap_train_val": 0,
        "overlap_train_test": 0,
        "overlap_val_test": 0,
    }


def verify_zero_within_user_artist_overlap(
    users: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Assert every user's seed artists and target artists are strictly disjoint."""
    bad = 0
    for u in users:
        sa = set(int(a) for a in u["seed_artists"])
        ta = set(int(a) for a in u["target_artists"])
        if sa & ta:
            bad += 1
    if bad > 0:
        raise HardGateViolation(
            f"Within-user artist leakage: {bad}/{len(users)} users share seed and target artists"
        )
    return {"passed": True, "n_users": len(users), "users_with_artist_overlap": 0}


def load_wave3_blocklist_ro(data_dir: Path | None = None) -> dict[str, Any] | None:
    """Load `data/wave3_dataprep/wave3_blocklist.json` strictly read-only if present."""
    dd = resolve_data_dir(data_dir)
    p = dd / "wave3_dataprep" / "wave3_blocklist.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {
        "path": str(p),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "counts": raw.get("counts", {}),
        "checksums_sha256": raw.get("checksums_sha256", {}),
        "audio_blocked_artists": set(raw.get("audio_blocked_artists", [])),
        "lb_blocked_usernames": set(raw.get("lb_blocked_usernames", [])),
        "p6_eval_1k_orig_ids": set(int(x) for x in raw.get("p6_eval_1k_orig_ids", [])),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _connect_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


# ---------------------------------------------------------------------------
# 2. Axis 1: Audio Representation Linear Probes (MTT & MTG-Jamendo)
# ---------------------------------------------------------------------------


@dataclass
class AudioProbeDataset:
    """Immutable, hash-verified multi-label audio tagging dataset."""

    name: str
    clip_ids: list[str]
    rel_paths: list[str]
    artist_ids: list[str]
    tags: list[str]
    labels: np.ndarray  # (N, C) uint8 {0, 1}
    train_idx: np.ndarray  # (N_tr,) int64
    val_idx: np.ndarray  # (N_va,) int64
    test_idx: np.ndarray  # (N_te,) int64
    split_hashes: dict[str, str]
    audit: dict[str, Any]


def load_mtt_official_split(
    mtt_dir: str | Path,
    *,
    top_k_tags: int = 50,
    min_tags: int = 1,
    check_audio_exists: bool = True,
    min_audio_bytes: int = 1024,
    blocklist: dict[str, Any] | None = None,
) -> AudioProbeDataset:
    """Load MagnaTagATune under the canonical 12/1/3 folder split (0..b / c / d..f).

    Applies deterministic top-50 tag selection by global positive count (ties broken
    alphabetically), drops corrupt zero-byte MP3 clips when `check_audio_exists=True`,
    and enforces zero overlap across train, val, and test clip IDs and folder prefixes.
    """
    root = Path(mtt_dir)
    ann_path = root / "annotations_final.csv"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing MagnaTagATune annotations: {ann_path}")

    with ann_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        if len(header) < 3 or header[0] != "clip_id" or header[-1] != "mp3_path":
            raise ValueError(f"Unexpected MagnaTagATune header format: {header[:5]} ... {header[-2:]}")
        all_tags = header[1:-1]
        raw_rows: list[tuple[str, str, np.ndarray]] = []
        tag_counts = np.zeros(len(all_tags), dtype=np.int64)
        for row in reader:
            if len(row) != len(header):
                continue
            cid = row[0].strip()
            rel = row[-1].strip()
            vals = np.fromiter((1 if x == "1" else 0 for x in row[1:-1]), dtype=np.uint8, count=len(all_tags))
            tag_counts += vals
            raw_rows.append((cid, rel, vals))

    # Deterministic top-K tags by descending positive count, then ascending tag name
    order = sorted(range(len(all_tags)), key=lambda i: (-int(tag_counts[i]), all_tags[i]))
    top_idx = order[: int(top_k_tags)]
    tags = [all_tags[i] for i in top_idx]

    # Optional clip_info_final.csv for artist metadata and blocklist cross-check
    clip_artist: dict[str, str] = {}
    info_path = root / "clip_info_final.csv"
    if info_path.exists():
        with info_path.open("r", encoding="utf-8", errors="replace") as fh:
            ireader = csv.DictReader(fh, delimiter="\t")
            for r in ireader:
                cid = (r.get("clip_id") or "").strip()
                art = (r.get("artist") or "").strip()
                if cid:
                    clip_artist[cid] = art

    mp3_root = root / "mp3"
    clip_ids: list[str] = []
    rel_paths: list[str] = []
    artist_ids: list[str] = []
    label_rows: list[np.ndarray] = []
    train_idx_l: list[int] = []
    val_idx_l: list[int] = []
    test_idx_l: list[int] = []
    dropped_untagged = 0
    dropped_corrupt = 0

    for cid, rel, vals in raw_rows:
        y = vals[top_idx]
        if int(y.sum()) < int(min_tags):
            dropped_untagged += 1
            continue
        if check_audio_exists:
            ap = mp3_root / rel
            if not ap.exists() or ap.stat().st_size < int(min_audio_bytes):
                dropped_corrupt += 1
                continue
        prefix = rel.split("/", 1)[0].lower()
        idx = len(clip_ids)
        if prefix in MTT_TRAIN_PREFIXES:
            train_idx_l.append(idx)
        elif prefix in MTT_VAL_PREFIXES:
            val_idx_l.append(idx)
        elif prefix in MTT_TEST_PREFIXES:
            test_idx_l.append(idx)
        else:
            continue
        clip_ids.append(cid)
        rel_paths.append(rel)
        artist_ids.append(norm_artist(clip_artist.get(cid, "")) or f"mtt_folder:{prefix}")
        label_rows.append(y)

    labels = np.vstack(label_rows).astype(np.uint8) if label_rows else np.zeros((0, len(tags)), dtype=np.uint8)
    tr = np.asarray(train_idx_l, dtype=np.int64)
    va = np.asarray(val_idx_l, dtype=np.int64)
    te = np.asarray(test_idx_l, dtype=np.int64)

    overlap_rep = verify_zero_split_overlap(
        [clip_ids[i] for i in tr],
        [clip_ids[i] for i in va],
        [clip_ids[i] for i in te],
        label="mtt_clip_ids",
    )
    folder_rep = verify_zero_split_overlap(
        [rel_paths[i].split("/", 1)[0].lower() for i in tr],
        [rel_paths[i].split("/", 1)[0].lower() for i in va],
        [rel_paths[i].split("/", 1)[0].lower() for i in te],
        label="mtt_folders",
    )

    bl_overlap = 0
    if blocklist is not None and clip_artist:
        bl_arts = blocklist.get("audio_blocked_artists", set())
        mtt_norm_arts = {norm_artist(a) for a in clip_artist.values() if a}
        bl_overlap = len(mtt_norm_arts & bl_arts)

    tr_arts = {artist_ids[i] for i in tr}
    va_arts = {artist_ids[i] for i in va}
    te_arts = {artist_ids[i] for i in te}
    unseen_te_idx = [int(i) for i in te if artist_ids[i] not in tr_arts]
    artist_overlap_audit = {
        "n_train_artists": len(tr_arts),
        "n_val_artists": len(va_arts),
        "n_test_artists": len(te_arts),
        "overlap_train_val": len(tr_arts & va_arts),
        "overlap_train_test": len(tr_arts & te_arts),
        "overlap_val_test": len(va_arts & te_arts),
        "n_test_artists_unseen_in_train": len(te_arts - tr_arts),
        "n_test_clips_unseen_in_train": len(unseen_te_idx),
        "n_test_clips_total": int(len(te)),
    }

    split_hashes = {
        "train_clips_sha256": sha256_strings([clip_ids[i] for i in tr]),
        "val_clips_sha256": sha256_strings([clip_ids[i] for i in va]),
        "test_clips_sha256": sha256_strings([clip_ids[i] for i in te]),
        "unseen_artist_test_clips_sha256": sha256_strings([clip_ids[i] for i in unseen_te_idx]),
        "tags_sha256": sha256_strings(tags),
    }
    audit = {
        "protocol": "magnatagatune_official_12_1_3_top50",
        "n_raw_rows": len(raw_rows),
        "n_total_kept": len(clip_ids),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "n_tags": int(len(tags)),
        "dropped_untagged": int(dropped_untagged),
        "dropped_missing_or_corrupt": int(dropped_corrupt),
        "clip_overlap_check": overlap_rep,
        "folder_overlap_check": folder_rep,
        "artist_overlap_audit": artist_overlap_audit,
        "wave3_blocklist_artist_overlap": int(bl_overlap),
    }
    return AudioProbeDataset(
        name="magnatagatune_top50",
        clip_ids=clip_ids,
        rel_paths=rel_paths,
        artist_ids=artist_ids,
        tags=tags,
        labels=labels,
        train_idx=tr,
        val_idx=va,
        test_idx=te,
        split_hashes=split_hashes,
        audit=audit,
    )


def _normalize_jamendo_id(raw: str) -> str:
    """Normalize Jamendo track/artist IDs across manifest and TSV conventions."""
    s = str(raw or "").strip().lower()
    for pfx in ("jamendo:", "jam_a:", "jam:", "artist_", "track_"):
        if s.startswith(pfx):
            s = s[len(pfx) :]
    if s.isdigit():
        return str(int(s))
    return s


def load_jamendo_excluded_ids(
    data_dir: str | Path | None = None,
    *,
    extra_manifests: Sequence[str | Path] = (),
) -> tuple[set[str], set[str]]:
    """Collect Jamendo track_ids and artist_ids used in Wave-3/Phase-7 training manifests.

    Strictly read-only. Prevents cross-shard artist leakage (since Jamendo shards by
    `track_id % 100`, training artists from shards `00..19` also appear in shards `20..99`).
    """
    dd = resolve_data_dir(data_dir)
    cand_paths: list[Path] = [
        dd / "wave3_dataprep" / "wave3_audio_manifest.jsonl",
        dd / "phase7_v12" / "fma_teachers" / "cc_manifest.json",
    ] + [Path(p) for p in extra_manifests]

    excl_tracks: set[str] = set()
    excl_artists: set[str] = set()
    for p in cand_paths:
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if "jamendo" not in line and "jam_" not in line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    tid = _normalize_jamendo_id(rec.get("track_id", ""))
                    aid = _normalize_jamendo_id(rec.get("artist_id", ""))
                    if tid:
                        excl_tracks.add(tid)
                    if aid:
                        excl_artists.add(aid)
        elif p.suffix == ".json":
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            recs = raw if isinstance(raw, list) else raw.get("items", raw.get("records", []))
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                src = str(rec.get("source", "")).lower()
                if "jamendo" not in src:
                    continue
                tid = _normalize_jamendo_id(rec.get("track_id", ""))
                aid = _normalize_jamendo_id(rec.get("artist_id", ""))
                if tid:
                    excl_tracks.add(tid)
                if aid:
                    excl_artists.add(aid)
    return excl_tracks, excl_artists


def verify_jamendo_clean_against_excluded(
    ds: AudioProbeDataset,
    *,
    exclude_track_ids: Sequence[str] | set[str] | frozenset[str] = (),
    exclude_artist_ids: Sequence[str] | set[str] | frozenset[str] = (),
) -> dict[str, Any]:
    """Assert 0 kept Jamendo tracks or artists overlap training-manifest exclusions."""
    et = {_normalize_jamendo_id(x) for x in exclude_track_ids if _normalize_jamendo_id(x)}
    ea = {_normalize_jamendo_id(x) for x in exclude_artist_ids if _normalize_jamendo_id(x)}
    bad_t = [cid for cid in ds.clip_ids if _normalize_jamendo_id(cid) in et]
    bad_a = [aid for aid in ds.artist_ids if _normalize_jamendo_id(aid) in ea]
    if bad_t or bad_a:
        raise HardGateViolation(
            f"MTG-Jamendo training leakage: {len(bad_t)} excluded track(s) and "
            f"{len(bad_a)} excluded cross-shard artist clip(s) remained in dataset"
        )
    return {
        "passed": True,
        "excluded_track_overlap": 0,
        "excluded_artist_overlap": 0,
    }


def load_jamendo_split0(
    jamendo_dir: str | Path,
    *,
    exclude_shards: frozenset[str] | set[str] = JAMENDO_TRAIN_USED_SHARDS,
    exclude_track_ids: set[str] | frozenset[str] | None = None,
    exclude_artist_ids: set[str] | frozenset[str] | None = None,
    check_audio_exists: bool = False,
    min_audio_bytes: int = 1024,
) -> AudioProbeDataset:
    """Load MTG-Jamendo Top-50 official split-0 TSVs with clean-shard and artist-leak guard.

    By default excludes shards `00..19` (`phase7_v12` and `wave3` audio training shards)
    AND supports `exclude_artist_ids` (since Jamendo shards by `track_id % 100`, training
    artists from shards `00..19` also appear in shards `20..99`). Also enforces zero
    track-ID and zero artist-ID overlap across train, val, and test splits.
    """
    root = Path(jamendo_dir)
    excl_sh = {f"{int(s):02d}" if str(s).isdigit() else str(s) for s in exclude_shards}
    excl_tids = {_normalize_jamendo_id(x) for x in (exclude_track_ids or ()) if _normalize_jamendo_id(x)}
    excl_aids = {_normalize_jamendo_id(x) for x in (exclude_artist_ids or ()) if _normalize_jamendo_id(x)}
    audio_root = root / "audio" if (root / "audio").exists() else root

    parsed: dict[str, list[tuple[str, str, str, list[str]]]] = {}
    all_tags_set: set[str] = set()
    dropped_shard = 0
    dropped_track_excl = 0
    dropped_artist_excl = 0
    dropped_missing_audio = 0

    for split in ("train", "validation", "test"):
        tsv = root / f"autotagging_top50tags-{split}.tsv"
        if not tsv.exists():
            raise FileNotFoundError(f"Missing MTG-Jamendo split-0 TSV: {tsv}")
        rows: list[tuple[str, str, str, list[str]]] = []
        with tsv.open("r", encoding="utf-8", errors="replace") as fh:
            _hdr = fh.readline()
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 6:
                    continue
                tid = parts[0].strip()
                aid = parts[1].strip()
                rel = parts[3].strip()
                shard = rel.split("/", 1)[0].zfill(2)
                if shard in excl_sh:
                    dropped_shard += 1
                    continue
                if _normalize_jamendo_id(tid) in excl_tids:
                    dropped_track_excl += 1
                    continue
                if _normalize_jamendo_id(aid) in excl_aids:
                    dropped_artist_excl += 1
                    continue
                if check_audio_exists:
                    ap = audio_root / rel
                    if not ap.exists() or ap.stat().st_size < int(min_audio_bytes):
                        dropped_missing_audio += 1
                        continue
                tlist = [t.strip() for t in parts[5:] if t.strip()]
                if not tlist:
                    continue
                all_tags_set.update(tlist)
                rows.append((tid, aid, rel, tlist))
        parsed[split] = rows

    tags = sorted(all_tags_set)
    tag_to_col = {t: i for i, t in enumerate(tags)}
    clip_ids: list[str] = []
    rel_paths: list[str] = []
    artist_ids: list[str] = []
    label_rows: list[np.ndarray] = []
    split_indices: dict[str, list[int]] = {"train": [], "validation": [], "test": []}

    for split in ("train", "validation", "test"):
        for tid, aid, rel, tlist in parsed[split]:
            idx = len(clip_ids)
            split_indices[split].append(idx)
            clip_ids.append(tid)
            rel_paths.append(rel)
            artist_ids.append(aid)
            y = np.zeros(len(tags), dtype=np.uint8)
            for t in tlist:
                y[tag_to_col[t]] = 1
            label_rows.append(y)

    tr = np.asarray(split_indices["train"], dtype=np.int64)
    va = np.asarray(split_indices["validation"], dtype=np.int64)
    te = np.asarray(split_indices["test"], dtype=np.int64)
    labels = np.vstack(label_rows).astype(np.uint8) if label_rows else np.zeros((0, len(tags)), dtype=np.uint8)

    track_ov = verify_zero_split_overlap(
        [clip_ids[i] for i in tr],
        [clip_ids[i] for i in va],
        [clip_ids[i] for i in te],
        label="jamendo_track_ids",
    )
    artist_ov = verify_zero_split_overlap(
        [artist_ids[i] for i in tr],
        [artist_ids[i] for i in va],
        [artist_ids[i] for i in te],
        label="jamendo_artist_ids",
    )
    split_hashes = {
        "train_tracks_sha256": sha256_strings([clip_ids[i] for i in tr]),
        "val_tracks_sha256": sha256_strings([clip_ids[i] for i in va]),
        "test_tracks_sha256": sha256_strings([clip_ids[i] for i in te]),
        "tags_sha256": sha256_strings(tags),
    }
    audit = {
        "protocol": "mtg_jamendo_top50_split0",
        "excluded_shards": sorted(excl_sh),
        "n_excluded_track_ids": len(excl_tids),
        "n_excluded_artist_ids": len(excl_aids),
        "dropped_shard": int(dropped_shard),
        "dropped_excluded_track": int(dropped_track_excl),
        "dropped_excluded_artist": int(dropped_artist_excl),
        "dropped_missing_audio": int(dropped_missing_audio),
        "n_total_kept": len(clip_ids),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "n_tags": int(len(tags)),
        "track_overlap_check": track_ov,
        "artist_overlap_check": artist_ov,
    }
    ds = AudioProbeDataset(
        name="mtg_jamendo_top50_split0",
        clip_ids=clip_ids,
        rel_paths=rel_paths,
        artist_ids=artist_ids,
        tags=tags,
        labels=labels,
        train_idx=tr,
        val_idx=va,
        test_idx=te,
        split_hashes=split_hashes,
        audit=audit,
    )
    verify_jamendo_clean_against_excluded(ds, exclude_track_ids=excl_tids, exclude_artist_ids=excl_aids)
    return ds


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(xf, axis=-1, keepdims=True)
    return (xf / np.maximum(norms, eps)).astype(np.float32)


def _pool_embedding_tensor(arr: np.ndarray) -> np.ndarray:
    """Deterministically pool `(N, ..., D)` embeddings down to L2-normalized `(N, D)` float32."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 2:
        return _l2_normalize_rows(x)
    if x.ndim >= 3:
        axes = tuple(range(1, x.ndim - 1))
        pooled = x.mean(axis=axes)
        return _l2_normalize_rows(pooled)
    raise ValueError(f"Expected >=2D embedding array, got shape {x.shape}")


def load_embeddings_npz(
    npz_path: str | Path,
    expected_ids: Sequence[str],
    *,
    emb_key: str | None = None,
    allow_subset: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load and align frozen embeddings from `.npz` (`--embeddings-npz` plugin hook).

    Supports both generic `(keys/clip_ids/track_ids, embeddings)` archives and direct
    `encoder_v1`/`encoder_v2` serving outputs (`mulan_emb`, `cf_emb`, `stream_compact`,
    or `concat` of available heads).
    """
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing embeddings NPZ: {p}")
    with np.load(p, allow_pickle=False) as d:
        id_key = next((k for k in ("clip_ids", "track_ids", "keys", "ids") if k in d.files), None)
        if id_key is None:
            raise KeyError(f"NPZ {p} must contain one of clip_ids/track_ids/keys/ids; found {d.files}")
        raw_ids = [str(x) for x in d[id_key].tolist()]
        if emb_key == "concat":
            parts = []
            for k in ("mulan_emb", "clap2_emb", "cf_emb", "stream_compact", "embeddings"):
                if k in d.files:
                    parts.append(_pool_embedding_tensor(d[k]))
            if not parts:
                raise KeyError(f"NPZ {p} has no recognized heads for concat; found {d.files}")
            mat = _l2_normalize_rows(np.concatenate(parts, axis=1))
            chosen_key = "concat"
        else:
            chosen_key = emb_key or next(
                (
                    k
                    for k in (
                        "embeddings",
                        "emb",
                        "mulan_emb",
                        "clap2_emb",
                        "cf_emb",
                        "stream_compact",
                        "clap2_l",
                        "mulan",
                        "mert_330m",
                    )
                    if k in d.files
                ),
                None,
            )
            if chosen_key is None or chosen_key not in d.files:
                raise KeyError(f"Embedding key '{emb_key}' not found in {p}; available: {d.files}")
            mat = _pool_embedding_tensor(d[chosen_key])

    if not np.all(np.isfinite(mat)):
        raise ValueError(f"Non-finite values detected in {p}[{chosen_key}]")

    id_to_row = {cid: i for i, cid in enumerate(raw_ids)}
    keep_mask = np.zeros(len(expected_ids), dtype=bool)
    rows: list[int] = []
    for i, cid in enumerate(expected_ids):
        r = id_to_row.get(str(cid))
        if r is not None:
            keep_mask[i] = True
            rows.append(r)

    if not allow_subset and not np.all(keep_mask):
        missing = int((~keep_mask).sum())
        raise ValueError(
            f"Embeddings NPZ {p} is missing {missing}/{len(expected_ids)} expected IDs "
            f"(pass allow_subset=True to evaluate on the aligned subset)"
        )
    aligned = mat[np.asarray(rows, dtype=np.int64)]
    meta = {
        "npz_path": str(p),
        "emb_key": chosen_key,
        "n_expected": len(expected_ids),
        "n_aligned": int(keep_mask.sum()),
        "dim": int(aligned.shape[1]) if aligned.ndim == 2 else 0,
    }
    return aligned, keep_mask, meta


def _decode_audio_stereo_24k(
    audio_path: Path,
    *,
    sample_rate: int = 24_000,
    chunk_samples: int = 360_000,
    n_chunks: int = 1,
) -> np.ndarray:
    """Decode raw stereo `(n_chunks, 2, chunk_samples)` float32 matching `load_stereo_audio`.

    Passes raw decoded audio with zero pre-normalization or hard clipping so
    `StereoMultiResFrontend` normalizes internally to -20 dBFS and preserves raw
    `log_rms` in `aux_stats[..., 0]`.
    """
    from eigenrhythm.encoder_v1.datasets import _linear_resample_2d, load_stereo_audio

    k = max(int(n_chunks), 1)
    if k == 1:
        try:
            t_wav = load_stereo_audio(
                audio_path,
                target_sr=int(sample_rate),
                chunk_samples=int(chunk_samples),
                random_crop=False,
            )
            return t_wav.numpy()[None, :, :].astype(np.float32)
        except Exception:  # noqa: BLE001
            pass

    st: np.ndarray | None = None
    try:
        import soundfile as sf

        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        if y.shape[0] > 0:
            y2 = np.repeat(y, 2, axis=1) if y.shape[1] == 1 else y[:, :2]
            wav = np.ascontiguousarray(y2.T, dtype=np.float32)
            if int(sr) != int(sample_rate):
                wav = _linear_resample_2d(wav, int(sr), int(sample_rate))
            st = np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:  # noqa: BLE001
        st = None

    if st is None:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "2",
            "-ar",
            str(int(sample_rate)),
            "-f",
            "f32le",
            "pipe:1",
        ]
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        wav_raw = np.frombuffer(raw, dtype=np.float32)
        if wav_raw.size < 2:
            return np.zeros((k, 2, chunk_samples), dtype=np.float32)
        n_frames = wav_raw.size // 2
        st = wav_raw[: n_frames * 2].reshape(n_frames, 2).T.copy()

    n_frames = int(st.shape[1])
    if n_frames <= chunk_samples:
        padded = np.zeros((2, chunk_samples), dtype=np.float32)
        padded[:, :n_frames] = st
        return np.repeat(padded[None, :, :], k, axis=0)

    if k == 1:
        start = (n_frames - chunk_samples) // 2
        return st[None, :, start : start + chunk_samples].astype(np.float32)

    starts = np.linspace(0, n_frames - chunk_samples, k, dtype=np.int64)
    return np.stack([st[:, int(s) : int(s) + chunk_samples] for s in starts], axis=0).astype(np.float32)


def _extract_feat_norm_from_file(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract `(feat_norm.weight, feat_norm.bias)` from a `.pt` checkpoint or `.npz` sidecar."""
    if not path.exists():
        return None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as d:
            for wk, bk in (
                ("frontend.feat_norm.weight", "frontend.feat_norm.bias"),
                ("feat_norm.weight", "feat_norm.bias"),
                ("feat_norm_weight", "feat_norm_bias"),
            ):
                if wk in d.files and bk in d.files:
                    return np.asarray(d[wk], dtype=np.float32), np.asarray(d[bk], dtype=np.float32)
        return None
    if path.suffix in (".pt", ".pth", ".ckpt"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else {}
        if not isinstance(sd, dict):
            return None
        for wk, bk in (
            ("frontend.feat_norm.weight", "frontend.feat_norm.bias"),
            ("feat_norm.weight", "feat_norm.bias"),
        ):
            if wk in sd and bk in sd:
                w = sd[wk].detach().cpu().numpy().astype(np.float32)
                b = sd[bk].detach().cpu().numpy().astype(np.float32)
                return w, b
    return None


def _extract_contiguous_energy_bands_from_file(path: Path) -> bool | None:
    if not path.exists():
        return None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as d:
            if "contiguous_energy_bands" in d.files:
                return bool(np.asarray(d["contiguous_energy_bands"]).item())
        return None
    if path.suffix in (".pt", ".pth", ".ckpt"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            cfg = ck.get("cfg")
            if isinstance(cfg, dict) and "contiguous_energy_bands" in cfg:
                return bool(cfg["contiguous_energy_bands"])
    return None


def _load_frontend_for_onnx(
    onnx_path: Path,
    *,
    frontend_ckpt: str | Path | None = None,
    allow_untrained_frontend: bool = False,
    contiguous_energy_bands: bool | None = None,
    onnx_sess: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build `StereoMultiResFrontend` for `(feats, aux_stats)` ONNX graphs with trained `feat_norm`."""
    from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend
    from eigenrhythm.encoder_v2.export_onnx import infer_onnx_contiguous_energy_bands

    candidates: list[Path] = []
    if frontend_ckpt is not None:
        cp = Path(frontend_ckpt)
        if not cp.exists():
            raise FileNotFoundError(f"Frontend checkpoint/sidecar not found: {cp}")
        candidates.append(cp)
    else:
        stem = onnx_path.stem
        parent = onnx_path.parent
        candidates.extend(
            [
                parent / f"{stem}_frontend.npz",
                parent / f"{stem}_frontend.pt",
                parent / f"{stem}.pt",
                parent / "frontend.npz",
                parent / "frontend.pt",
            ]
        )

    resolved_contig: bool | None = (
        bool(contiguous_energy_bands) if contiguous_energy_bands is not None else None
    )
    if resolved_contig is None:
        for cand in candidates:
            c_flag = _extract_contiguous_energy_bands_from_file(cand)
            if c_flag is not None:
                resolved_contig = bool(c_flag)
                break
    if resolved_contig is None and onnx_sess is not None:
        resolved_contig = infer_onnx_contiguous_energy_bands(onnx_sess)
    use_contiguous = bool(resolved_contig) if resolved_contig is not None else False

    frontend = StereoMultiResFrontend(contiguous_energy_bands=use_contiguous).eval()

    for cand in candidates:
        pair = _extract_feat_norm_from_file(cand)
        if pair is not None:
            w, b = pair
            exp_dim = int(getattr(frontend, "out_channels", 240))
            if hasattr(frontend, "feat_norm"):
                if w.shape != tuple(frontend.feat_norm.weight.shape) or b.shape != tuple(frontend.feat_norm.bias.shape):
                    raise ValueError(
                        f"Frontend feat_norm shape mismatch in {cand}: got {w.shape}/{b.shape}, "
                        f"expected {tuple(frontend.feat_norm.weight.shape)}"
                    )
                with torch.no_grad():
                    frontend.feat_norm.weight.copy_(torch.from_numpy(w))
                    frontend.feat_norm.bias.copy_(torch.from_numpy(b))
                fe_out: Any = frontend
            else:
                if w.shape != (exp_dim,) or b.shape != (exp_dim,):
                    raise ValueError(
                        f"Frontend feat_norm shape mismatch in {cand}: got {w.shape}/{b.shape}, expected ({exp_dim},)"
                    )
                w_t = torch.from_numpy(w).view(1, exp_dim, 1)
                b_t = torch.from_numpy(b).view(1, exp_dim, 1)

                class _AffineFrontend(nn.Module):
                    def __init__(self, inner: nn.Module, wt: torch.Tensor, bt: torch.Tensor) -> None:
                        super().__init__()
                        self.inner = inner
                        self.register_buffer("w_t", wt)
                        self.register_buffer("b_t", bt)

                    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        feats, aux = self.inner(audio)
                        return feats * self.w_t.to(feats.device, feats.dtype) + self.b_t.to(feats.device, feats.dtype), aux

                fe_out = _AffineFrontend(frontend, w_t, b_t).eval()
            return fe_out, {
                "frontend_weights_loaded": True,
                "frontend_source": str(cand),
                "allow_untrained_frontend": False,
                "contiguous_energy_bands": use_contiguous,
            }

    if allow_untrained_frontend:
        log.warning(
            "Running (feats, aux_stats) ONNX %s with UNTRAINED StereoMultiResFrontend feat_norm "
            "(allowed explicitly for smoke tests only)",
            onnx_path.name,
        )
        return frontend, {
            "frontend_weights_loaded": False,
            "frontend_source": None,
            "allow_untrained_frontend": True,
            "contiguous_energy_bands": use_contiguous,
        }

    raise ValueError(
        f"ONNX model {onnx_path} expects external (feats, aux_stats) inputs, but no trained "
        f"frontend.feat_norm weights were found (checked {[str(c) for c in candidates]}). "
        f"Pass --frontend-ckpt pointing to a matching .pt/.npz with frontend.feat_norm weights, "
        f"or pass --allow-untrained-frontend for smoke tests only."
    )


def extract_embeddings_from_onnx(
    onnx_path: str | Path,
    audio_dir: str | Path,
    rel_paths: Sequence[str],
    clip_ids: Sequence[str],
    out_npz: str | Path | None = None,
    *,
    output_name: str = "mulan_emb",
    sample_rate: int = 24_000,
    chunk_seconds: int = 15,
    n_chunks: int = 1,
    batch_size: int = 16,
    max_ort_batch: int = 32,
    frontend_ckpt: str | Path | None = None,
    allow_untrained_frontend: bool = False,
    contiguous_energy_bands: bool | None = None,
    intra_threads: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract frozen track embeddings from an `encoder_v1`/`encoder_v2` ONNX model.

    Plugin hook (`--encoder-onnx`) supporting `mulan_emb`, `clap2_emb`, `cf_emb`,
    `stream_compact`, or `concat`. Sub-batches ORT calls so effective batch size never
    exceeds `max_ort_batch` (`32`, matching `export_onnx.py` `Dim("batch", max=32)`).
    """
    import onnxruntime as ort

    p = Path(onnx_path)
    if not p.exists():
        raise FileNotFoundError(f"ONNX encoder not found: {p}")

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_mem_pattern = True
    if intra_threads is None:
        n_cpu = os.cpu_count() or 4
        intra_threads = max(1, min(8, n_cpu // 2 if n_cpu >= 8 else n_cpu))
    so.intra_op_num_threads = int(intra_threads)
    so.inter_op_num_threads = 1

    sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    avail_outs = [o.name for o in sess.get_outputs()]

    use_frontend_inputs = set(in_names) >= {"feats", "aux_stats"}
    frontend: Any = None
    frontend_meta: dict[str, Any] = {"external_frontend": False}
    if use_frontend_inputs:
        frontend, fm = _load_frontend_for_onnx(
            p,
            frontend_ckpt=frontend_ckpt,
            allow_untrained_frontend=allow_untrained_frontend,
            contiguous_energy_bands=contiguous_energy_bands,
            onnx_sess=sess,
        )
        frontend_meta = {"external_frontend": True, **fm}

    if output_name == "concat":
        req_outs = [o for o in ("mulan_emb", "clap2_emb", "cf_emb", "stream_compact") if o in avail_outs]
        if not req_outs:
            req_outs = [avail_outs[0]]
    elif output_name in avail_outs:
        req_outs = [output_name]
    else:
        raise ValueError(f"ONNX output '{output_name}' not in {avail_outs}")

    chunk_samples = int(sample_rate) * int(chunk_seconds)
    audio_root = Path(audio_dir)
    n_items = len(rel_paths)
    k_chunks = max(int(n_chunks), 1)
    ort_cap = max(1, int(max_ort_batch))
    # Ensure clips_per_batch * k_chunks <= max_ort_batch (32) whenever k_chunks <= max_ort_batch
    eff_clip_bs = max(1, min(max(int(batch_size), 1), ort_cap // k_chunks if k_chunks <= ort_cap else 1))
    embs_list: list[np.ndarray] = []
    t0 = time.perf_counter()
    ort_ms_total = 0.0

    for b0 in range(0, n_items, eff_clip_bs):
        b_paths = rel_paths[b0 : b0 + eff_clip_bs]
        chunks = [
            _decode_audio_stereo_24k(
                audio_root / rp,
                sample_rate=sample_rate,
                chunk_samples=chunk_samples,
                n_chunks=k_chunks,
            )
            for rp in b_paths
        ]
        # (B, n_chunks, 2, T) -> (B * n_chunks, 2, T); sub-batch to <= max_ort_batch
        nb = len(chunks)
        x_in = np.concatenate(chunks, axis=0).astype(np.float32)
        sub_outs_accum: list[list[np.ndarray]] = [[] for _ in req_outs]
        for s0 in range(0, len(x_in), ort_cap):
            x_sub = x_in[s0 : s0 + ort_cap]
            t_ort = time.perf_counter()
            if use_frontend_inputs:
                with torch.no_grad():
                    feats_t, aux_t = frontend(torch.from_numpy(x_sub))
                feed = {
                    "feats": feats_t.numpy().astype(np.float32),
                    "aux_stats": aux_t.numpy().astype(np.float32),
                }
            else:
                feed = {in_names[0]: x_sub}
            outs_sub = sess.run(req_outs, feed)
            ort_ms_total += (time.perf_counter() - t_ort) * 1000.0
            for oi, arr in enumerate(outs_sub):
                sub_outs_accum[oi].append(arr)

        parts = []
        for acc in sub_outs_accum:
            arr = np.concatenate(acc, axis=0) if len(acc) > 1 else acc[0]
            pooled = _pool_embedding_tensor(arr)  # (B * n_chunks, D)
            pooled = pooled.reshape(nb, k_chunks, -1).mean(axis=1)
            parts.append(_l2_normalize_rows(pooled))
        embs_list.append(_l2_normalize_rows(np.concatenate(parts, axis=1)))

    embs = np.vstack(embs_list).astype(np.float32) if embs_list else np.zeros((0, 1), dtype=np.float32)
    wall_s = time.perf_counter() - t0
    meta = {
        "onnx_path": str(p),
        "output_name": output_name,
        "outputs_used": req_outs,
        "n_clips": n_items,
        "dim": int(embs.shape[1]) if embs.ndim == 2 else 0,
        "chunk_seconds": int(chunk_seconds),
        "n_chunks": int(k_chunks),
        "max_ort_batch": int(ort_cap),
        **frontend_meta,
        "wall_seconds": round(wall_s, 3),
        "ort_ms_per_clip": round(ort_ms_total / max(n_items, 1), 3),
        "total_ms_per_clip": round((wall_s * 1000.0) / max(n_items, 1), 3),
    }
    if out_npz is not None:
        op = Path(out_npz)
        op.parent.mkdir(parents=True, exist_ok=True)
        tmp = op.with_name(f".tmp_{op.name}")
        np.savez(
            tmp,
            clip_ids=np.asarray(list(clip_ids)),
            embeddings=embs.astype(np.float16),
            meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        )
        os.replace(tmp, op)
    return embs, meta


def _fit_ridge_probe_train_only(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    reg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form L2 linear probe fitted strictly on training partition."""
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float64)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6).astype(np.float64)
    Xz = (X_tr.astype(np.float64) - mu) / sd
    n, d = Xz.shape
    Xb = np.concatenate([Xz, np.ones((n, 1), dtype=np.float64)], axis=1)
    gram = Xb.T @ Xb
    pen = np.eye(d + 1, dtype=np.float64) * (float(reg) * float(n))
    pen[-1, -1] = 1e-6  # unpenalized intercept
    rhs = Xb.T @ Y_tr.astype(np.float64)
    W_full = np.linalg.solve(gram + pen, rhs)
    return mu.astype(np.float32), sd.astype(np.float32), W_full[:-1].astype(np.float32), W_full[-1].astype(np.float32)


def _fit_logistic_probe_train_only(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    reg: float,
    *,
    max_iter: int = 80,
    device: str = "cpu",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic L2-regularized linear BCE probe fitted strictly on training split."""
    torch.manual_seed(int(seed))
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    Xz = ((X_tr.astype(np.float32) - mu) / sd).astype(np.float32)
    dev = torch.device(device)
    xt = torch.from_numpy(Xz).to(dev)
    yt = torch.from_numpy(Y_tr.astype(np.float32)).to(dev)

    # Initialize from closed-form ridge for rapid, rock-solid L-BFGS convergence
    _, _, w0, _ = _fit_ridge_probe_train_only(X_tr, Y_tr, max(reg, 1e-2))
    pos_rate = np.clip(Y_tr.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b0 = np.log(pos_rate / (1.0 - pos_rate)).astype(np.float32)

    W = nn.Parameter(torch.from_numpy(w0.copy()).to(dev))
    b = nn.Parameter(torch.from_numpy(b0.copy()).to(dev))
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS(
        [W, b],
        lr=1.0,
        max_iter=int(max_iter),
        history_size=20,
        line_search_fn="strong_wolfe",
    )
    lam = float(reg)
    # BCEWithLogitsLoss averages over N*C; divide L2 by C so each class gets exact per-class L2 `lam`
    lam_eff = lam / float(max(1, W.shape[1]))

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = xt @ W + b
        loss = loss_fn(logits, yt) + 0.5 * lam_eff * (W * W).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    return mu, sd, W.detach().cpu().numpy().astype(np.float32), b.detach().cpu().numpy().astype(np.float32)


def _multilabel_auc_pr(
    scores: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """Compute macro/micro ROC-AUC and PR-AUC across multi-label binary targets.

    Audit #5 P1-9: Fail closed on any non-finite scores or non-finite/non-binary labels
    (never silently cast `NaN` labels to `True`).
    """
    sc = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite score detected in _multilabel_auc_pr")
    y_raw = np.asarray(labels)
    if np.issubdtype(y_raw.dtype, np.floating):
        if not np.all(np.isfinite(y_raw)):
            raise ValueError("Non-finite label detected in _multilabel_auc_pr (NaN/Inf cannot be cast to bool)")
        if not np.all((y_raw == 0.0) | (y_raw == 1.0)):
            raise ValueError("Floating labels in _multilabel_auc_pr must be strictly binary {0.0, 1.0}")
    elif not np.issubdtype(y_raw.dtype, np.bool_):
        if not np.all((y_raw == 0) | (y_raw == 1)):
            raise ValueError("Integer labels in _multilabel_auc_pr must be strictly binary {0, 1}")
    yb = y_raw.astype(bool)
    n_tags = yb.shape[1]
    per_roc: list[float] = []
    per_pr: list[float] = []
    valid_tag_indices: list[int] = []
    for j in range(n_tags):
        yj = yb[:, j]
        if yj.any() and (~yj).any():
            per_roc.append(float(fast_roc_auc(sc[:, j], yj)))
            per_pr.append(float(fast_pr_auc(sc[:, j], yj)))
            valid_tag_indices.append(j)
    flat_y = yb.ravel()
    flat_s = sc.ravel()
    micro_roc = float(fast_roc_auc(flat_s, flat_y)) if flat_y.any() and (~flat_y).any() else 0.5
    micro_pr = float(fast_pr_auc(flat_s, flat_y)) if flat_y.any() and (~flat_y).any() else 0.0
    return {
        "macro_roc_auc": float(np.mean(per_roc)) if per_roc else 0.5,
        "macro_pr_auc": float(np.mean(per_pr)) if per_pr else 0.0,
        "micro_roc_auc": micro_roc,
        "micro_pr_auc": micro_pr,
        "per_tag_roc_auc": per_roc,
        "per_tag_pr_auc": per_pr,
        "valid_tag_indices": valid_tag_indices,
        "n_valid_tags": len(per_roc),
    }


def _bootstrap_multilabel_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Bootstrap 95% CI over test clips for macro ROC-AUC and macro PR-AUC.

    Audit #5 P1-9: Holds the valid tag set fixed across all bootstrap resamples (imputing
    degenerate all-0/all-1 tag resamples with the tag's full-sample point estimate) so
    rare low-AP tags are never preferentially dropped to upward-bias `macro_pr_auc` CIs.
    """
    sc = np.asarray(scores, dtype=np.float64)
    base = _multilabel_auc_pr(sc, labels)
    yb = np.asarray(labels, dtype=bool)
    valid_tags: list[int] = base["valid_tag_indices"]
    base_rocs = np.asarray(base["per_tag_roc_auc"], dtype=np.float64)
    base_prs = np.asarray(base["per_tag_pr_auc"], dtype=np.float64)
    if n_boot <= 0 or len(sc) < 4 or not valid_tags:
        return {
            "macro_roc_auc": {"mean": round(base["macro_roc_auc"], 5), "ci_low": round(base["macro_roc_auc"], 5), "ci_high": round(base["macro_roc_auc"], 5)},
            "macro_pr_auc": {"mean": round(base["macro_pr_auc"], 5), "ci_low": round(base["macro_pr_auc"], 5), "ci_high": round(base["macro_pr_auc"], 5)},
        }
    rng = np.random.default_rng(int(seed))
    n = len(sc)
    rocs = np.empty(int(n_boot), dtype=np.float64)
    prs = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        sc_b = sc[idx]
        yb_b = yb[idx]
        tag_r = np.empty(len(valid_tags), dtype=np.float64)
        tag_p = np.empty(len(valid_tags), dtype=np.float64)
        for ti, j in enumerate(valid_tags):
            yj = yb_b[:, j]
            if yj.any() and (~yj).any():
                tag_r[ti] = float(fast_roc_auc(sc_b[:, j], yj))
                tag_p[ti] = float(fast_pr_auc(sc_b[:, j], yj))
            else:
                tag_r[ti] = base_rocs[ti]
                tag_p[ti] = base_prs[ti]
        rocs[b] = float(np.mean(tag_r))
        prs[b] = float(np.mean(tag_p))
    return {
        "macro_roc_auc": {
            "mean": round(base["macro_roc_auc"], 5),
            "ci_low": round(float(np.percentile(rocs, 2.5)), 5),
            "ci_high": round(float(np.percentile(rocs, 97.5)), 5),
        },
        "macro_pr_auc": {
            "mean": round(base["macro_pr_auc"], 5),
            "ci_low": round(float(np.percentile(prs, 2.5)), 5),
            "ci_high": round(float(np.percentile(prs, 97.5)), 5),
        },
    }


def evaluate_audio_linear_probe(
    X: np.ndarray,
    Y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    model_name: str,
    artist_ids: Sequence[str] | None = None,
    probe_type: str = "logistic",
    reg_grid: Sequence[float] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1),
    n_boot: int = 200,
    n_null: int = 3,
    seed: int = 42,
    device: str = "cpu",
    enforce_gates: bool = True,
) -> dict[str, Any]:
    """Fit frozen-embedding linear probe strictly on train, tune on val, test once.

    Wires Gate 1 (`assert_zero_leakage`) directly onto the real probe fit path and
    Gate 3 (`assert_beats_placebo_and_null`) from `eigenrhythm.bench.eval_harness`.
    When `artist_ids` is provided, also evaluates the strictly unseen-in-train test artist slice.
    """
    t0 = time.perf_counter()
    Xf = _l2_normalize_rows(np.asarray(X, dtype=np.float32))
    Yf = np.asarray(Y, dtype=np.float32)
    tr = np.asarray(train_idx, dtype=np.int64)
    va = np.asarray(val_idx, dtype=np.int64)
    te = np.asarray(test_idx, dtype=np.int64)

    verify_zero_split_overlap(tr.tolist(), va.tolist(), te.tolist(), label=f"{model_name}_probe_idx")

    def _fit_one(x_tr: np.ndarray, y_tr: np.ndarray, reg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if probe_type == "ridge":
            return _fit_ridge_probe_train_only(x_tr, y_tr, reg)
        if probe_type == "logistic":
            return _fit_logistic_probe_train_only(x_tr, y_tr, reg, device=device, seed=seed)
        raise ValueError(f"Unknown probe_type '{probe_type}'; expected 'logistic' or 'ridge'")

    def _predict(x_in: np.ndarray, mu: np.ndarray, sd: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        return ((x_in.astype(np.float32) - mu) / sd) @ W + b

    # Tune regularization strictly on validation split
    best_reg = float(reg_grid[0])
    best_val_roc = -1.0
    best_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    val_curve: list[dict[str, float]] = []
    for reg in reg_grid:
        mu, sd, W, b = _fit_one(Xf[tr], Yf[tr], float(reg))
        sc_va = _predict(Xf[va], mu, sd, W, b)
        m_va = _multilabel_auc_pr(sc_va, Yf[va])
        val_curve.append({"reg": float(reg), "val_macro_roc_auc": round(m_va["macro_roc_auc"], 5), "val_macro_pr_auc": round(m_va["macro_pr_auc"], 5)})
        if m_va["macro_roc_auc"] > best_val_roc:
            best_val_roc = m_va["macro_roc_auc"]
            best_reg = float(reg)
            best_params = (mu, sd, W, b)

    assert best_params is not None
    mu, sd, W, b = best_params
    sc_te = _predict(Xf[te], mu, sd, W, b)
    m_te = _multilabel_auc_pr(sc_te, Yf[te])
    ci_te = _bootstrap_multilabel_ci(sc_te, Yf[te], n_boot=n_boot, seed=seed)

    unseen_artist_test: dict[str, Any] | None = None
    if artist_ids is not None and len(artist_ids) == len(Xf):
        tr_arts = {str(artist_ids[i]) for i in tr}
        unseen_mask = np.asarray([str(artist_ids[i]) not in tr_arts for i in te], dtype=bool)
        if int(unseen_mask.sum()) >= 4:
            sc_u = sc_te[unseen_mask]
            y_u = Yf[te][unseen_mask]
            m_u = _multilabel_auc_pr(sc_u, y_u)
            ci_u = _bootstrap_multilabel_ci(sc_u, y_u, n_boot=n_boot, seed=seed + 17)
            unseen_arts = {str(artist_ids[int(te[j])]) for j in np.flatnonzero(unseen_mask)}
            unseen_artist_test = {
                "n_clips": int(unseen_mask.sum()),
                "n_artists": len(unseen_arts),
                "n_valid_tags": int(m_u["n_valid_tags"]),
                "macro_roc_auc": ci_u["macro_roc_auc"],
                "macro_pr_auc": ci_u["macro_pr_auc"],
                "micro_roc_auc": round(m_u["micro_roc_auc"], 5),
                "micro_pr_auc": round(m_u["micro_pr_auc"], 5),
            }

    # Controls: param=0 prior placebo (W=0 -> constant per-tag train prevalence) & label-shuffle null
    prior = Yf[tr].mean(axis=0, keepdims=True)
    sc_placebo = np.broadcast_to(prior, (len(te), Yf.shape[1])).astype(np.float32)
    placebo_roc = float(_multilabel_auc_pr(sc_placebo, Yf[te])["macro_roc_auc"])

    null_rocs: list[float] = []
    for ni in range(max(int(n_null), 1)):
        rng_n = np.random.default_rng(int(seed) + 1000 + ni)
        perm = rng_n.permutation(len(tr))
        mu_n, sd_n, W_n, b_n = _fit_one(Xf[tr], Yf[tr][perm], best_reg)
        sc_n = _predict(Xf[te], mu_n, sd_n, W_n, b_n)
        null_rocs.append(float(_multilabel_auc_pr(sc_n, Yf[te])["macro_roc_auc"]))

    # Gate 1 (zero leakage): wire directly to the REAL `_fit_one` probe fit path
    held_mask = np.ones(len(Xf), dtype=bool)
    held_mask[tr] = False

    def _fit_artifact_fn(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        t_idx = np.flatnonzero(~held_mask)
        mu_a, sd_a, W_a, b_a = _fit_one(data["X"][t_idx], data["Y"][t_idx], best_reg)
        return {"mu": mu_a, "sd": sd_a, "W": W_a, "b": b_a}

    gates_rep: dict[str, Any] | None = None
    if enforce_gates:
        gates_rep = run_hard_gates(
            zero_leakage={
                "fit_fn": _fit_artifact_fn,
                "clean_data": {"X": Xf, "Y": Yf},
                "held_mask": held_mask,
                "atol": 1e-6,
                "seed": int(seed),
            },
            placebo_and_null={
                "candidate_score": m_te["macro_roc_auc"],
                "baseline_score": placebo_roc,
                "placebo_score": placebo_roc,
                "null_scores": null_rocs,
                "null_chance": 0.5,
                "null_tol": 0.08,
                "min_delta": 1e-4,
            },
        )

    return {
        "model": str(model_name),
        "probe_type": str(probe_type),
        "dim": int(Xf.shape[1]),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "best_reg": float(best_reg),
        "val_macro_roc_auc": round(best_val_roc, 5),
        "test_macro_roc_auc": ci_te["macro_roc_auc"],
        "test_macro_pr_auc": ci_te["macro_pr_auc"],
        "test_micro_roc_auc": round(m_te["micro_roc_auc"], 5),
        "test_micro_pr_auc": round(m_te["micro_pr_auc"], 5),
        "unseen_artist_test": unseen_artist_test,
        "placebo_prior_roc_auc": round(placebo_roc, 5),
        "null_shuffle_roc_auc_mean": round(float(np.mean(null_rocs)), 5),
        "val_curve": val_curve,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "hard_gates": gates_rep,
    }


# ---------------------------------------------------------------------------
# 3. Axis 2: External Cold-Start User Discovery Ruler (Sealed Spotify MPD)
# ---------------------------------------------------------------------------


def load_p6_catalog_ro(
    data_dir: Path | None = None,
    *,
    track_artist_id_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Load `bench_p6` catalog metadata strictly read-only (`sqlite3` URI `mode=ro`)."""
    dd = resolve_data_dir(data_dir)
    bdir = dd / "bench_p6"
    db_path = bdir / "corpus.sqlite"
    pack_path = bdir / "fast_pack_p6f.npz"
    if not db_path.exists() or not pack_path.exists():
        raise FileNotFoundError(f"Missing bench_p6 corpus.sqlite or fast_pack_p6f.npz under {bdir}")

    with np.load(pack_path, allow_pickle=False) as pk:
        raw_track_artist_id = np.asarray(pk["track_artist_id"], dtype=np.int64)
        held_r6 = np.asarray(pk["held_r6_indices"], dtype=np.int64)
        track_keys = [str(k) for k in pk["keys"].tolist()] if "keys" in pk.files else None

    # Load ordered keys from embeddings_v2/keys.json (matches fast_pack row order)
    keys_json = bdir / "embeddings_v2" / "keys.json"
    if keys_json.exists():
        ordered_keys = [str(k) for k in json.loads(keys_json.read_text(encoding="utf-8"))]
    elif track_keys is not None:
        ordered_keys = track_keys
    else:
        raise FileNotFoundError(f"Missing {keys_json} to align bench_p6 catalog rows")

    tid_to_idx: dict[int, int] = {}
    for i, k in enumerate(ordered_keys):
        parts = k.split(":")
        if len(parts) >= 2 and parts[-1].isdigit():
            tid_to_idx[int(parts[-1])] = i
    at_to_idx: dict[tuple[str, str], int] = {}
    art_to_id: dict[str, int] = {}
    n_tracks = len(ordered_keys)
    artist_mbids: list[str | None] = [None] * n_tracks
    deezer_track_ids: list[int | None] = [None] * n_tracks
    rows_meta: list[tuple[int, str, str]] = []

    con = _connect_sqlite_ro(db_path)
    try:
        tables = {r["name"] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "catalog_tracks" in tables:
            cols = {r["name"] for r in con.execute("PRAGMA table_info(catalog_tracks)")}
            sel_cols = ["track_id", "norm_artist", "norm_title", "artist", "title"]
            has_mbid = "artist_mbid" in cols
            has_dtid = "deezer_track_id" in cols
            if has_mbid:
                sel_cols.append("artist_mbid")
            if has_dtid:
                sel_cols.append("deezer_track_id")
            q = f"SELECT {', '.join(sel_cols)} FROM catalog_tracks WHERE chunk_status='ok'"
            for row in con.execute(q):
                idx = tid_to_idx.get(int(row["track_id"]))
                if idx is None:
                    continue
                if has_mbid:
                    artist_mbids[idx] = row["artist_mbid"]
                if has_dtid:
                    deezer_track_ids[idx] = row["deezer_track_id"]
                na = str(row["norm_artist"] or "") or norm_artist(row["artist"] or "")
                nt = str(row["norm_title"] or "") or norm_title(row["title"] or "")
                rows_meta.append((idx, na, nt))
        else:
            raise sqlite3.OperationalError(f"Expected catalog_tracks table in {db_path}; found {sorted(tables)}")
    finally:
        con.close()

    if track_artist_id_override is not None:
        track_artist_id = np.asarray(track_artist_id_override, dtype=np.int64)
    elif len(raw_track_artist_id) == n_tracks and (any(artist_mbids) or any(deezer_track_ids)):
        from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids

        track_artist_id = canonicalize_entity_artist_ids(
            raw_track_artist_id,
            artist_mbids=artist_mbids,
            deezer_track_ids=deezer_track_ids,
        )
    else:
        track_artist_id = raw_track_artist_id

    for idx, na, nt in rows_meta:
        aid = int(track_artist_id[idx])
        if na:
            art_to_id.setdefault(na, aid)
            if nt:
                at_to_idx.setdefault((na, nt), idx)

    return {
        "n_tracks": len(ordered_keys),
        "n_artists": int(track_artist_id.max()) + 1,
        "track_artist_id": track_artist_id,
        "held_r6_indices": held_r6,
        "ordered_keys": ordered_keys,
        "at_to_idx": at_to_idx,
        "art_to_id": art_to_id,
    }


def _det_hash_float(key: str) -> float:
    dig = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(dig[:8], "big") / float(1 << 64)


def partition_user_artists_deterministic(
    pid: int,
    matched_tracks: Sequence[int],
    track_artist_id: np.ndarray,
    *,
    seed_frac: float = 0.60,
    min_seed_artists: int = 5,
    min_target_artists: int = 3,
) -> dict[str, Any] | None:
    """Deterministically split a playlist's matched artists into disjoint seed vs target sets."""
    by_art: dict[int, list[int]] = {}
    for tid in sorted(set(int(t) for t in matched_tracks)):
        aid = int(track_artist_id[tid])
        by_art.setdefault(aid, []).append(tid)

    uniq_arts = sorted(by_art.keys())
    if len(uniq_arts) < int(min_seed_artists) + int(min_target_artists):
        return None

    ranked_arts = sorted(uniq_arts, key=lambda a: (_det_hash_float(f"mpd_art:{pid}:{a}"), a))
    n_seed = max(int(min_seed_artists), int(round(len(ranked_arts) * float(seed_frac))))
    n_seed = min(n_seed, len(ranked_arts) - int(min_target_artists))
    seed_arts = sorted(ranked_arts[:n_seed])
    target_arts = sorted(ranked_arts[n_seed:])

    seed_tracks = sorted(t for a in seed_arts for t in by_art[a])
    target_tracks = sorted(t for a in target_arts for t in by_art[a])
    if not seed_tracks or not target_tracks:
        return None

    return {
        "pid": int(pid),
        "seed_artists": np.asarray(seed_arts, dtype=np.int64),
        "target_artists": np.asarray(target_arts, dtype=np.int64),
        "seed_tracks": np.asarray(seed_tracks, dtype=np.int64),
        "target_tracks": np.asarray(target_tracks, dtype=np.int64),
    }


def build_sealed_spotify_mpd_split(
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    *,
    n_slices: int = 40,
    min_artists: int = 8,
    min_tracks: int = 10,
    n_train: int = 1500,
    n_val: int = 500,
    n_test: int = 1000,
    hf_repo: str = DEFAULT_MPD_DISJOINT_REPO,
) -> dict[str, Any]:
    """Build a compact, zero-leakage Spotify MPD cold-start split from disjoint slices.

    Fetches ONLY slices in `DISJOINT_MPD_SLICES_100` (100% disjoint from Wave 3's
    `external_lb_wave3_*.npz` slices and ListenBrainz `wave3_blocklist.json`), deletes
    each raw JSON slice immediately after parsing, deduplicates playlists by canonical
    track-set hash, enforces within-user unseen-artist separation, and saves a compact
    sealed `.npz` + `.json` manifest.
    """
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    dd = resolve_data_dir(data_dir)
    dest = Path(out_dir) if out_dir is not None else (dd / "academic_suite" / "spotify_mpd_sealed")
    dest.mkdir(parents=True, exist_ok=True)

    cat = load_p6_catalog_ro(dd)
    arts = cat["track_artist_id"]
    at_to_idx = cat["at_to_idx"]
    bl = load_wave3_blocklist_ro(dd)

    chosen_slices = list(DISJOINT_MPD_SLICES_100[: max(1, min(int(n_slices), len(DISJOINT_MPD_SLICES_100)))])
    verify_mpd_disjointness(chosen_slices)

    tmp_cache = dest / "_tmp_mpd_slices"
    tmp_cache.mkdir(parents=True, exist_ok=True)

    na_cache: dict[str, str] = {}
    nt_cache: dict[str, str] = {}
    seen_trackset_hashes: set[str] = set()
    qualifying: list[dict[str, Any]] = []
    n_scanned = 0
    n_dedup_dropped = 0
    used_slices: list[str] = []

    try:
        for s_idx, fname in enumerate(chosen_slices):
            local_p: Path | None = None
            for attempt in range(3):
                try:
                    local_p = Path(
                        hf_hub_download(
                            hf_repo,
                            fname,
                            repo_type="dataset",
                            local_dir=str(tmp_cache),
                            force_download=(attempt > 0),
                        )
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    log.warning("MPD slice %s download attempt %d failed: %s", fname, attempt + 1, exc)
            if local_p is None:
                continue
            used_slices.append(fname)
            with local_p.open("r", encoding="utf-8") as fh:
                blob = json.load(fh)
            for pl in blob.get("playlists", []):
                n_scanned += 1
                pid = int(pl["pid"])
                if is_wave3_mpd_pid(pid):
                    raise HardGateViolation(f"Unexpected Wave 3 PID {pid} in {fname}")
                matched: set[int] = set()
                for tr in pl.get("tracks", []):
                    a_raw = tr.get("artist_name") or ""
                    t_raw = tr.get("track_name") or ""
                    if not a_raw or not t_raw:
                        continue
                    na = na_cache.get(a_raw)
                    if na is None:
                        na = norm_artist(a_raw)
                        if len(na_cache) < 400_000:
                            na_cache[a_raw] = na
                    nt = nt_cache.get(t_raw)
                    if nt is None:
                        nt = norm_title(t_raw)
                        if len(nt_cache) < 600_000:
                            nt_cache[t_raw] = nt
                    tidx = at_to_idx.get((na, nt))
                    if tidx is not None:
                        matched.add(int(tidx))
                if len(matched) < int(min_tracks):
                    continue
                msorted = sorted(matched)
                t_hash = hashlib.sha256(",".join(str(x) for x in msorted).encode("utf-8")).hexdigest()
                if t_hash in seen_trackset_hashes:
                    n_dedup_dropped += 1
                    continue
                user_rec = partition_user_artists_deterministic(
                    pid,
                    msorted,
                    arts,
                    min_seed_artists=max(5, int(min_artists) - 3),
                    min_target_artists=3,
                )
                if user_rec is None:
                    continue
                if len(user_rec["seed_artists"]) + len(user_rec["target_artists"]) < int(min_artists):
                    continue
                seen_trackset_hashes.add(t_hash)
                user_rec["trackset_hash"] = t_hash
                qualifying.append(user_rec)
            # Delete raw slice immediately to keep disk footprint minimal
            try:
                local_p.unlink()
            except OSError:
                pass
            if len(qualifying) >= int(n_train + n_val + n_test) * 2 and (s_idx + 1) >= 12:
                break
    finally:
        import shutil

        shutil.rmtree(tmp_cache, ignore_errors=True)

    need_total = int(n_train + n_val + n_test)
    if len(qualifying) < need_total:
        raise RuntimeError(
            f"Only {len(qualifying)} qualifying disjoint MPD playlists found across "
            f"{len(used_slices)} slices; need {need_total}. Increase n_slices."
        )

    # Deterministic user ordering by SHA-256 of PID
    qualifying.sort(key=lambda u: (_det_hash_float(f"mpd_split:{u['pid']}"), u["pid"]))
    selected = qualifying[:need_total]
    train_u = selected[: int(n_train)]
    val_u = selected[int(n_train) : int(n_train + n_val)]
    test_u = selected[int(n_train + n_val) : need_total]

    # Mandatory zero-leakage assertions before sealing
    mpd_audit = verify_mpd_disjointness(used_slices, [u["pid"] for u in selected])
    pid_ov = verify_zero_split_overlap(
        [u["pid"] for u in train_u],
        [u["pid"] for u in val_u],
        [u["pid"] for u in test_u],
        label="mpd_pids",
    )
    tset_ov = verify_zero_split_overlap(
        [u["trackset_hash"] for u in train_u],
        [u["trackset_hash"] for u in val_u],
        [u["trackset_hash"] for u in test_u],
        label="mpd_tracksets",
    )
    art_ov = verify_zero_within_user_artist_overlap(selected)

    def _pack_users(users: list[dict[str, Any]], prefix: str) -> dict[str, np.ndarray]:
        pids = np.asarray([u["pid"] for u in users], dtype=np.int64)
        s_ptr = [0]
        s_idx: list[int] = []
        t_ptr = [0]
        t_idx: list[int] = []
        sa_ptr = [0]
        sa_idx: list[int] = []
        ta_ptr = [0]
        ta_idx: list[int] = []
        for u in users:
            s_idx.extend(int(x) for x in u["seed_tracks"])
            s_ptr.append(len(s_idx))
            t_idx.extend(int(x) for x in u["target_tracks"])
            t_ptr.append(len(t_idx))
            sa_idx.extend(int(x) for x in u["seed_artists"])
            sa_ptr.append(len(sa_idx))
            ta_idx.extend(int(x) for x in u["target_artists"])
            ta_ptr.append(len(ta_idx))
        return {
            f"{prefix}_pids": pids,
            f"{prefix}_seed_ptr": np.asarray(s_ptr, dtype=np.int64),
            f"{prefix}_seed_idx": np.asarray(s_idx, dtype=np.int32),
            f"{prefix}_tgt_ptr": np.asarray(t_ptr, dtype=np.int64),
            f"{prefix}_tgt_idx": np.asarray(t_idx, dtype=np.int32),
            f"{prefix}_seed_art_ptr": np.asarray(sa_ptr, dtype=np.int64),
            f"{prefix}_seed_art_idx": np.asarray(sa_idx, dtype=np.int32),
            f"{prefix}_tgt_art_ptr": np.asarray(ta_ptr, dtype=np.int64),
            f"{prefix}_tgt_art_idx": np.asarray(ta_idx, dtype=np.int32),
        }

    # Zero-train-artist mask (artists appearing 0 times in train_u seed or target tracks)
    train_seen_arts = np.zeros(cat["n_artists"], dtype=bool)
    for u in train_u:
        train_seen_arts[u["seed_artists"]] = True
        train_seen_arts[u["target_artists"]] = True
    zero_train_artist_mask = ~train_seen_arts

    payload_npz: dict[str, np.ndarray] = {
        "track_artist_id": arts.astype(np.int32),
        "held_r6_indices": cat["held_r6_indices"].astype(np.int32),
        "zero_train_artist_mask": zero_train_artist_mask,
    }
    payload_npz.update(_pack_users(train_u, "tr"))
    payload_npz.update(_pack_users(val_u, "va"))
    payload_npz.update(_pack_users(test_u, "te"))

    npz_path = dest / "sealed_mpd_split.npz"
    tmp_npz = npz_path.with_name(f".tmp_{npz_path.name}")
    np.savez_compressed(tmp_npz, **payload_npz)
    os.replace(tmp_npz, npz_path)

    manifest = {
        "schema_version": "academic_spotify_mpd_sealed_v1",
        "source_repo": hf_repo,
        "n_slices_used": len(used_slices),
        "slices_used": used_slices,
        "n_playlists_scanned": int(n_scanned),
        "n_dedup_dropped": int(n_dedup_dropped),
        "n_qualifying_found": len(qualifying),
        "n_train_users": len(train_u),
        "n_val_users": len(val_u),
        "n_test_users": len(test_u),
        "n_catalog_tracks": int(cat["n_tracks"]),
        "n_catalog_artists": int(cat["n_artists"]),
        "n_zero_train_artists": int(zero_train_artist_mask.sum()),
        "min_artists": int(min_artists),
        "min_tracks": int(min_tracks),
        "split_hashes": {
            "disjoint_slices_sha256": sha256_strings(used_slices),
            "train_pids_sha256": sha256_ints([u["pid"] for u in train_u]),
            "val_pids_sha256": sha256_ints([u["pid"] for u in val_u]),
            "test_pids_sha256": sha256_ints([u["pid"] for u in test_u]),
            "wave3_blocklist_sha256": bl["sha256"] if bl is not None else None,
        },
        "zero_leakage_audit": {
            "mpd_disjoint_from_wave3": mpd_audit,
            "pid_split_overlap": pid_ov,
            "trackset_split_overlap": tset_ov,
            "within_user_artist_overlap": art_ov,
            "platform_disjoint_from_listenbrainz": True,
        },
        "npz_file": npz_path.name,
        "npz_size_mb": round(npz_path.stat().st_size / (1024.0 ** 2), 3),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(dest / "sealed_mpd_manifest.json", manifest)
    return manifest


def _unpack_users(d: Any, prefix: str) -> list[dict[str, Any]]:
    pids = d[f"{prefix}_pids"]
    sp, si = d[f"{prefix}_seed_ptr"], d[f"{prefix}_seed_idx"]
    tp, ti = d[f"{prefix}_tgt_ptr"], d[f"{prefix}_tgt_idx"]
    sap, sai = d[f"{prefix}_seed_art_ptr"], d[f"{prefix}_seed_art_idx"]
    tap, tai = d[f"{prefix}_tgt_art_ptr"], d[f"{prefix}_tgt_art_idx"]
    out: list[dict[str, Any]] = []
    for i in range(len(pids)):
        out.append(
            {
                "pid": int(pids[i]),
                "seed_tracks": si[sp[i] : sp[i + 1]].astype(np.int64),
                "target_tracks": set(int(x) for x in ti[tp[i] : tp[i + 1]]),
                "seed_artists": sai[sap[i] : sap[i + 1]].astype(np.int64),
                "target_artists": set(int(x) for x in tai[tap[i] : tap[i + 1]]),
            }
        )
    return out


def _unseen_artist_pools(users: Sequence[dict[str, Any]], arts: np.ndarray) -> list[np.ndarray]:
    n_art = int(arts.max()) + 1
    pools: list[np.ndarray] = []
    for u in users:
        sm = np.zeros(n_art, dtype=bool)
        if len(u["seed_artists"]) > 0:
            sm[u["seed_artists"]] = True
        pools.append(np.flatnonzero(~sm[arts]))
    return pools


def _score_view_eb_ridge(
    emb: np.ndarray,
    users: Sequence[dict[str, Any]],
    *,
    score_emb: np.ndarray | None = None,
    bg_gram: np.ndarray | None = None,
    lam: float = 12.0,
) -> np.ndarray:
    """Compute zero-leakage per-user EB-Ridge or cosine scores `(U, N)`."""
    E = _l2_normalize_rows(emb)
    E_sc = E if score_emb is None else _l2_normalize_rows(score_emb)
    U, D = len(users), E.shape[1]
    Q = np.zeros((U, D), dtype=np.float32)
    for ui, u in enumerate(users):
        st = u["seed_tracks"]
        if len(st) > 0:
            Q[ui] = E[st].mean(axis=0)
    if bg_gram is not None:
        G = np.asarray(bg_gram, dtype=np.float64)
        inv = np.linalg.inv(G + float(lam) * np.eye(D, dtype=np.float64)).astype(np.float32)
        W = Q @ inv
    else:
        W = Q
    W = _l2_normalize_rows(W)
    return (W @ E_sc.T).astype(np.float32)


def _zscore_rows_on_unseen(
    scores: np.ndarray,
    unseen_pools: Sequence[np.ndarray],
) -> np.ndarray:
    """Standardize each user's score row using mean/std strictly over that user's unseen pool."""
    out = np.empty_like(scores, dtype=np.float32)
    for ui, pool in enumerate(unseen_pools):
        v = scores[ui, pool]
        mu = float(v.mean())
        sd = max(float(v.std()), 1e-6)
        out[ui] = ((scores[ui] - mu) / sd).astype(np.float32)
    return out


def _build_stage2_candidates_and_features(
    users: Sequence[dict[str, Any]],
    unseen_pools: Sequence[np.ndarray],
    base_scores: np.ndarray,
    view_track_scores: dict[str, np.ndarray],
    view_ar_scores: dict[str, np.ndarray],
    view_embs: dict[str, np.ndarray],
    arts: np.ndarray,
    train_track_pop_log: np.ndarray,
    *,
    top_k: int = 256,
    include_train_pop: bool = True,
    loo_user_counts: np.ndarray | None = None,
    loo_total_pop: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build Stage-2 top-K candidate features strictly free of ListenBrainz CF & `art_log_depth`."""
    U = len(users)
    K = int(top_k)
    vnames = list(view_track_scores.keys())
    # Features per candidate:
    # - base_s1_z (1), base_gap_top1 (1), rank_inv (1)
    # - per-view track z-score (V), per-view variance-preserved LOO ar z-score (V)
    # - per-view seed max_sim, top3_mean_sim, std_sim (3*V)
    # - multi-view mean, std, min, max (4)
    # - optional external-train-only log popularity (1)
    F = 3 + 5 * len(vnames) + 4 + (1 if include_train_pop else 0)

    C = np.zeros((U, K), dtype=np.int64)
    A = np.zeros((U, K), dtype=np.int64)
    X = np.zeros((U, K, F), dtype=np.float32)
    Y = np.zeros((U, K), dtype=np.float32)
    pure_aud = np.zeros((U, K), dtype=np.float32)

    for ui, u in enumerate(users):
        pool = unseen_pools[ui]
        top_c = fast_rank_subset(base_scores[ui], pool, top_k=K)
        n_real = len(top_c)
        if n_real < K:
            pad_val = top_c[-1] if n_real > 0 else 0
            pad = np.repeat(pad_val, K - n_real)
            top_c = np.concatenate([top_c, pad])
        C[ui] = top_c
        A[ui] = arts[top_c]
        tgts = u["target_tracks"]
        for k_i in range(n_real):
            if int(top_c[k_i]) in tgts:
                Y[ui, k_i] = 1.0

        bs = base_scores[ui, top_c].astype(np.float32)
        bs_z = (bs - bs.mean()) / max(float(bs.std()), 1e-6)
        pure_aud[ui] = bs_z

        feats: list[np.ndarray] = [
            bs_z,
            (bs - bs.max()) / max(float(bs.std()), 1e-6),
            1.0 / np.log2(np.arange(K, dtype=np.float32) + 2.0),
        ]
        vt_stack = []
        st = u["seed_tracks"]
        for vn in vnames:
            vt = view_track_scores[vn][ui, top_c].astype(np.float32)
            vt_z = (vt - vt.mean()) / max(float(vt.std()), 1e-6)
            va = view_ar_scores[vn][ui, top_c].astype(np.float32)
            va_z = (va - va.mean()) / max(float(va.std()), 1e-6)
            vt_stack.append(vt_z)
            feats.append(vt_z)
            feats.append(va_z)

            E = view_embs[vn]
            sims = E[top_c] @ E[st].T  # (K, S)
            max_s = sims.max(axis=1)
            k3 = min(3, sims.shape[1])
            top3_s = np.partition(sims, -k3, axis=1)[:, -k3:].mean(axis=1)
            std_s = sims.std(axis=1)
            feats.extend([max_s.astype(np.float32), top3_s.astype(np.float32), std_s.astype(np.float32)])

        vmat = np.stack(vt_stack, axis=1)  # (K, V)
        feats.extend(
            [
                vmat.mean(axis=1),
                vmat.std(axis=1),
                vmat.min(axis=1),
                vmat.max(axis=1),
            ]
        )
        if include_train_pop:
            if loo_user_counts is not None and loo_total_pop is not None:
                # Strict LOO popularity for training users: subtract user's own seed+target counts
                # so `pop==0` positives are never leaked via within-train target inclusion!
                loo_pop = np.maximum(loo_total_pop[top_c] - loo_user_counts[ui, top_c], 0.0)
                tp = np.log1p(loo_pop).astype(np.float32)
            else:
                tp = train_track_pop_log[top_c].astype(np.float32)
            feats.append((tp - tp.mean()) / max(float(tp.std()), 1e-6))

        X[ui] = np.stack(feats, axis=1)

    return {"C": C, "A": A, "X": X, "Y": Y, "pure_aud": pure_aud}


def fit_coldstart_bg_grams(
    view_embs: dict[str, np.ndarray],
    held_track_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit per-view background Gram matrices strictly on non-held tracks (`~held_track_mask`)."""
    keep = ~np.asarray(held_track_mask, dtype=bool)
    n_keep = max(int(keep.sum()), 1)
    return {
        vn: (E[keep].astype(np.float64).T @ E[keep].astype(np.float64)) / float(n_keep)
        for vn, E in view_embs.items()
    }


def fit_coldstart_train_pop_log(
    user_track_counts: np.ndarray,
    held_user_mask: np.ndarray,
) -> np.ndarray:
    """Fit external-train-only log popularity strictly from non-held users (`~held_user_mask`)."""
    keep = ~np.asarray(held_user_mask, dtype=bool)
    tr_pop = np.asarray(user_track_counts[keep], dtype=np.float64).sum(axis=0)
    return np.log1p(np.maximum(tr_pop, 0.0)).astype(np.float32)


def fit_coldstart_s2_scaler(
    raw_X_all: np.ndarray,
    held_user_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Stage-2 feature StandardScaler strictly on raw unscaled non-held user features."""
    keep = ~np.asarray(held_user_mask, dtype=bool)
    tr_x = np.asarray(raw_X_all[keep], dtype=np.float32)
    mu = tr_x.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    sd = np.maximum(tr_x.std(axis=(0, 1), keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def _build_user_track_count_matrix(
    users: Sequence[dict[str, Any]],
    n_tracks: int,
) -> np.ndarray:
    """Build `(U, N)` float32 user-track interaction matrix for real Gate-1 popularity checks."""
    mat = np.zeros((len(users), int(n_tracks)), dtype=np.float32)
    for ui, u in enumerate(users):
        for t in u["seed_tracks"]:
            mat[ui, int(t)] += 1.0
        for t in u["target_tracks"]:
            mat[ui, int(t)] += 1.0
    return mat


def verify_coldstart_hard_gates(
    *,
    view_embs: dict[str, np.ndarray],
    arts: np.ndarray,
    zero_train_artist_mask: np.ndarray,
    user_track_counts: np.ndarray,
    raw_X_all: np.ndarray,
    n_train_users: int,
    scores: np.ndarray,
    pools_te: Sequence[np.ndarray],
    candidate_ndcg: float,
    baseline_ndcg: float,
    placebo_ndcg: float,
    null_ndcgs: Sequence[float],
    null_chance: float | None = None,
    null_tol: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Production `eval_harness` hard-gate verifier for Axis-2 cold-start models.

    Wires Gate 1 (`assert_zero_leakage`) directly onto the real `fit_coldstart_train_pop_log`,
    `fit_coldstart_s2_scaler` (on raw unscaled `raw_X_all`), and `fit_coldstart_bg_grams`
    (on held-out `zero_train_artist_mask`) fit paths, plus Gate 2 (`assert_depth_variance_flat`)
    and Gate 3 (`assert_beats_placebo_and_null`).
    """
    held_user_mask = np.zeros(len(raw_X_all), dtype=bool)
    held_user_mask[int(n_train_users) :] = True
    held_track_mask = np.asarray(zero_train_artist_mask, dtype=bool)[arts]

    def _fit_real_user_artifacts(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        pop_log = fit_coldstart_train_pop_log(data["user_track_counts"], held_user_mask)
        mu, sd = fit_coldstart_s2_scaler(data["raw_X_all"], held_user_mask)
        return {"train_track_pop_log": pop_log, "s2_scaler_mean": mu, "s2_scaler_std": sd}

    user_gate_rep = run_hard_gates(
        zero_leakage={
            "fit_fn": _fit_real_user_artifacts,
            "clean_data": {"user_track_counts": user_track_counts, "raw_X_all": raw_X_all},
            "held_mask": held_user_mask,
            "atol": 1e-6,
            "seed": int(seed),
        },
        depth_variance={
            "scores": scores,
            "track_artist_id": arts,
            "unseen_masks": pools_te,
            "max_ratio": 1.05,
            "fallback_to_max_depth": True,
        },
        placebo_and_null={
            "candidate_score": float(candidate_ndcg),
            "baseline_score": float(baseline_ndcg),
            "placebo_score": float(placebo_ndcg),
            "null_scores": list(null_ndcgs),
            "null_chance": null_chance,
            "null_tol": float(null_tol),
            "min_delta": 1e-4,
        },
    )

    # Also enforce Gate 1 directly on the background Gram fit over held zero-train artists
    if np.any(held_track_mask) and np.any(~held_track_mask):
        bg_gate_rep = run_hard_gates(
            zero_leakage={
                "fit_fn": lambda embs_d: fit_coldstart_bg_grams(embs_d, held_track_mask),
                "clean_data": view_embs,
                "held_mask": held_track_mask,
                "atol": 1e-6,
                "seed": int(seed) + 1,
            }
        )
        user_gate_rep["gates"]["zero_leakage_bg_grams"] = bg_gate_rep["gates"]["zero_leakage"]

    return user_gate_rep


def load_sealed_spotify_mpd_context(
    split_dir: str | Path,
    data_dir: str | Path | None = None,
    *,
    extra_embeddings_npz: str | Path | None = None,
    extra_emb_key: str | None = None,
    extra_name: str = "plugin_emb",
    top_k: int = 256,
    include_train_pop: bool = True,
) -> dict[str, Any]:
    """Load sealed Spotify MPD split + read-only frozen audio embeddings and build Stage-1/2 packs."""
    dd = resolve_data_dir(data_dir)
    sdir = Path(split_dir)
    npz_path = sdir / "sealed_mpd_split.npz"
    manifest_path = sdir / "sealed_mpd_manifest.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing sealed Spotify MPD split: {npz_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    with np.load(npz_path, allow_pickle=False) as d:
        arts = np.asarray(d["track_artist_id"], dtype=np.int64)
        held_r6 = np.asarray(d["held_r6_indices"], dtype=np.int64)
        zero_train_artist_mask = np.asarray(d["zero_train_artist_mask"], dtype=bool)
        tr_users = _unpack_users(d, "tr")
        va_users = _unpack_users(d, "va")
        te_users = _unpack_users(d, "te")

    # Re-verify zero leakage on load
    verify_mpd_disjointness(
        manifest.get("slices_used", []),
        [u["pid"] for u in tr_users + va_users + te_users],
    )
    verify_zero_split_overlap(
        [u["pid"] for u in tr_users],
        [u["pid"] for u in va_users],
        [u["pid"] for u in te_users],
        label="loaded_mpd_pids",
    )
    verify_zero_within_user_artist_overlap(tr_users + va_users + te_users)

    # Read-only frozen audio embeddings from bench_p6/embeddings_v2
    v2_dir = dd / "bench_p6" / "embeddings_v2"
    ordered_keys = [str(k) for k in json.loads((v2_dir / "keys.json").read_text(encoding="utf-8"))]
    view_embs: dict[str, np.ndarray] = {}
    for vn, fname in (
        ("clap2", "clap2_l.npy"),
        ("mulan", "mulan.npy"),
        ("mert", "mert_330m.npy"),
    ):
        fp = v2_dir / fname
        if fp.exists():
            raw = np.load(fp, mmap_mode="r")
            view_embs[vn] = _pool_embedding_tensor(raw)

    if extra_embeddings_npz is not None:
        ext_e, _, _ = load_embeddings_npz(
            extra_embeddings_npz, ordered_keys, emb_key=extra_emb_key, allow_subset=False
        )
        view_embs[str(extra_name)] = ext_e

    if "clap2" not in view_embs:
        raise FileNotFoundError(f"Expected cached CLAP2 embeddings at {v2_dir / 'clap2_l.npy'}")

    # Neutral diversity embedding (concat of available frozen audio views)
    neutral_emb = _l2_normalize_rows(np.concatenate([view_embs[k][:, :256] for k in sorted(view_embs)], axis=1))

    # Zero-leakage background Gram fitted strictly on tracks of non-zero-train artists
    held_track_mask = zero_train_artist_mask[arts]
    if int((~held_track_mask).sum()) < 64:
        held_track_mask = np.zeros(len(arts), dtype=bool)
    bg_grams = fit_coldstart_bg_grams(view_embs, held_track_mask)

    # Zero-leakage external-train-only popularity (strictly from train_users!)
    all_users = tr_users + va_users + te_users
    user_track_counts = _build_user_track_count_matrix(all_users, len(arts))
    held_user_mask = np.zeros(len(all_users), dtype=bool)
    held_user_mask[len(tr_users) :] = True
    train_track_pop_log = fit_coldstart_train_pop_log(user_track_counts, held_user_mask)

    pools_tr = _unseen_artist_pools(tr_users, arts)
    pools_va = _unseen_artist_pools(va_users, arts)
    pools_te = _unseen_artist_pools(te_users, arts)

    # Precompute strictly unit-norm LOO artist centroids per view (zero play counts, zero CF)
    view_loo_embs = {vn: make_loo_artist_embeddings(E, arts)[0] for vn, E in view_embs.items()}

    # Compute per-view EB-Ridge + variance-preserving LOO artist coherence (passes Gate 2!)
    def _compute_split_views(users: list[dict[str, Any]], pools: list[np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        vt_map: dict[str, np.ndarray] = {}
        va_map: dict[str, np.ndarray] = {}
        u_mask = np.zeros((len(users), len(arts)), dtype=bool)
        for ui, pool in enumerate(pools):
            u_mask[ui, pool] = True
        for vn, E in view_embs.items():
            raw_tr = _score_view_eb_ridge(E, users, score_emb=E, bg_gram=bg_grams[vn], lam=0.05)
            raw_ar = _score_view_eb_ridge(E, users, score_emb=view_loo_embs[vn], bg_gram=bg_grams[vn], lam=0.05)
            z_tr = _zscore_rows_on_unseen(raw_tr, pools)
            comb = combine_track_and_artist_coherence(
                raw_tr, raw_ar, arts, beta=0.20, tau=0.0, variance_preserve=True, unseen_mask=u_mask
            )
            vt_map[vn] = z_tr
            va_map[vn] = _zscore_rows_on_unseen(comb, pools)
        return vt_map, va_map

    vt_tr, va_tr = _compute_split_views(tr_users, pools_tr)
    vt_va, va_va = _compute_split_views(va_users, pools_va)
    vt_te, va_te = _compute_split_views(te_users, pools_te)

    # Tune multi-audio Stage-1 weights strictly on val_users (fair comparison: include ALL views,
    # including any `--embeddings-npz` `extra_name`, so Stage-1 and Stage-2 see the exact same views!)
    core_views = [k for k in ("clap2", "mulan", "mert") if k in va_va]
    extra_views = [k for k in sorted(va_va.keys()) if k not in core_views]
    base_views = core_views + extra_views
    if not base_views:
        base_views = list(va_va.keys())
    best_w = {v: 1.0 / len(base_views) for v in base_views}
    if len(base_views) >= 2:
        grid = [
            {v: (1.0 if v == v0 else 0.0) for v in base_views} for v0 in base_views
        ] + [
            {v: 1.0 / len(base_views) for v in base_views},
        ]
        if set(base_views) == {"clap2", "mulan", "mert"}:
            grid.extend(
                [
                    {"clap2": 0.50, "mulan": 0.30, "mert": 0.20},
                    {"clap2": 0.40, "mulan": 0.40, "mert": 0.20},
                    {"clap2": 0.45, "mulan": 0.35, "mert": 0.20},
                    {"clap2": 0.35, "mulan": 0.45, "mert": 0.20},
                    {"clap2": 0.60, "mulan": 0.25, "mert": 0.15},
                ]
            )
        elif extra_views and core_views:
            # Include convex combinations blending extra plugin view(s) with core audio views
            n_ex = len(extra_views)
            n_co = len(core_views)
            for w_ex_tot in (0.25, 0.40, 0.55, 0.70, 0.85):
                w_co_tot = 1.0 - w_ex_tot
                cand = {v: w_co_tot / float(n_co) for v in core_views}
                for ev in extra_views:
                    cand[ev] = w_ex_tot / float(n_ex)
                grid.append(cand)
        best_val_nd = -1.0
        for cand_w in grid:
            s_va = sum(float(cand_w[v]) * va_va[v] for v in base_views)
            nds = [
                extended_rank_metrics(
                    fast_rank_subset_artist_capped(s_va[i], pools_va[i], arts, top_k=20, max_per_artist=2),
                    va_users[i]["target_tracks"],
                )["ndcg@20"]
                for i in range(len(va_users))
            ]
            m_nd = float(np.mean(nds))
            if m_nd > best_val_nd:
                best_val_nd = m_nd
                best_w = dict(cand_w)

    base_s1_tr = _zscore_rows_on_unseen(sum(float(best_w[v]) * va_tr[v] for v in base_views), pools_tr)
    base_s1_va = _zscore_rows_on_unseen(sum(float(best_w[v]) * va_va[v] for v in base_views), pools_va)
    base_s1_te = _zscore_rows_on_unseen(sum(float(best_w[v]) * va_te[v] for v in base_views), pools_te)

    # Build Stage-2 candidate packs (zero ListenBrainz CF, zero art_log_depth, strict LOO train pop!)
    tr_counts_only = user_track_counts[: len(tr_users)]
    tr_total_pop = tr_counts_only.astype(np.float64).sum(axis=0)
    s2_tr = _build_stage2_candidates_and_features(
        tr_users,
        pools_tr,
        base_s1_tr,
        vt_tr,
        va_tr,
        view_embs,
        arts,
        train_track_pop_log,
        top_k=top_k,
        include_train_pop=include_train_pop,
        loo_user_counts=tr_counts_only,
        loo_total_pop=tr_total_pop,
    )
    s2_va = _build_stage2_candidates_and_features(
        va_users, pools_va, base_s1_va, vt_va, va_va, view_embs, arts, train_track_pop_log, top_k=top_k, include_train_pop=include_train_pop
    )
    s2_te = _build_stage2_candidates_and_features(
        te_users, pools_te, base_s1_te, vt_te, va_te, view_embs, arts, train_track_pop_log, top_k=top_k, include_train_pop=include_train_pop
    )

    # Preserve raw unscaled Stage-2 features for genuine Gate 1 scaler leakage checks
    raw_X_all = np.concatenate([s2_tr["X"], s2_va["X"], s2_te["X"]], axis=0).copy()

    # Fit feature StandardScaler strictly on raw train_users X_tr!
    x_mu, x_sd = fit_coldstart_s2_scaler(raw_X_all, held_user_mask)
    for pack in (s2_tr, s2_va, s2_te):
        pack["X"] = np.clip((pack["X"] - x_mu) / x_sd, -8.0, 8.0).astype(np.float32)

    return {
        "manifest": manifest,
        "arts": arts,
        "held_r6": held_r6,
        "zero_train_artist_mask": zero_train_artist_mask,
        "neutral_emb": neutral_emb,
        "view_embs": view_embs,
        "bg_grams": bg_grams,
        "user_track_counts": user_track_counts,
        "raw_X_all": raw_X_all,
        "train_track_pop_log": train_track_pop_log,
        "stage1_weights": best_w,
        "train_users": tr_users,
        "val_users": va_users,
        "test_users": te_users,
        "pools_tr": pools_tr,
        "pools_va": pools_va,
        "pools_te": pools_te,
        "vt_te": vt_te,
        "va_te": va_te,
        "va_va": va_va,
        "base_s1_tr": base_s1_tr,
        "base_s1_va": base_s1_va,
        "base_s1_te": base_s1_te,
        "train_ctx": {
            "X_tr": s2_tr["X"],
            "y_tr": s2_tr["Y"],
            "cand_arts_tr": s2_tr["A"],
            "pure_aud_tr": s2_tr["pure_aud"],
            "X_val": s2_va["X"],
            "y_val": s2_va["Y"],
            "cand_arts_val": s2_va["A"],
        },
        "val_eval_ctx": {
            "base_scores": base_s1_va,
            "cand_indices": s2_va["C"],
            "X": s2_va["X"],
            "cand_arts": s2_va["A"],
        },
        "test_eval_ctx": {
            "base_scores": base_s1_te,
            "cand_indices": s2_te["C"],
            "X": s2_te["X"],
            "cand_arts": s2_te["A"],
        },
        "s2_scaler": {"mean": x_mu, "std": x_sd},
    }


def _resolve_scores_full(raw: np.ndarray, eval_ctx: dict[str, Any], *, alpha: float = 0.85) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if "base_scores" in eval_ctx and "cand_indices" in eval_ctx and arr.shape != eval_ctx["base_scores"].shape:
        cands = eval_ctx["cand_indices"]
        return splice_top_k_scores(eval_ctx["base_scores"], [cands[i] for i in range(len(cands))], arr, alpha=alpha)
    return arr


def _rank_top(
    scores_1d: np.ndarray,
    pool: np.ndarray,
    arts: np.ndarray,
    top_k: int,
    cap: int | None,
    *,
    tiebreak_zeros: bool = True,
    seed: int = 0,
) -> np.ndarray:
    return fast_rank_subset_artist_capped(
        scores_1d,
        pool,
        arts,
        top_k=top_k,
        max_per_artist=cap,
        tiebreak_zeros=tiebreak_zeros,
        seed=seed,
    )


def eval_external_coldstart_plugin(
    plugin: RankerPlugin,
    ctx: dict[str, Any],
    *,
    split: str = "test",
    cap: int | None = 2,
    alpha: float = 0.85,
    n_boot: int = 200,
    enforce_depth_gate: bool = True,
) -> dict[str, Any]:
    """Evaluate any `RankerPlugin` on the sealed Spotify MPD cold-start split."""
    if split == "val":
        users, pools, ev_ctx = ctx["val_users"], ctx["pools_va"], ctx["val_eval_ctx"]
    else:
        users, pools, ev_ctx = ctx["test_users"], ctx["pools_te"], ctx["test_eval_ctx"]

    arts = ctx["arts"]
    neutral_emb = ctx["neutral_emb"]
    zero_art_mask = ctx["zero_train_artist_mask"]
    zero_track_mask = zero_art_mask[arts]

    sc = _resolve_scores_full(plugin.score(ev_ctx), ev_ctx, alpha=alpha)
    depth_gate = (
        assert_depth_variance_flat(sc, arts, unseen_masks=pools, fallback_to_max_depth=True)
        if enforce_depth_gate
        else None
    )

    nd_l, hit_l, rec_l, auc_l, pr_l, ua_l, ild_l, zero_nd_l = [], [], [], [], [], [], [], []
    exposure = np.zeros(sc.shape[1], dtype=np.int64)

    for ui, u in enumerate(users):
        pool = pools[ui]
        tgts = u["target_tracks"]
        top20 = _rank_top(sc[ui], pool, arts, 20, cap, seed=ui)
        np.add.at(exposure, top20[:20], 1)
        rm = extended_rank_metrics(top20, tgts)
        pm = np.isin(pool, np.fromiter(tgts, dtype=np.int64, count=len(tgts)))
        ua, ild = compute_top_k_diversity(top20, arts, neutral_emb, k=20)

        nd_l.append(rm["ndcg@20"])
        hit_l.append(rm["hit@20"])
        rec_l.append(rm["recall@20"])
        auc_l.append(fast_roc_auc(sc[ui, pool], pm))
        pr_l.append(fast_pr_auc(sc[ui, pool], pm))
        ua_l.append(ua)
        ild_l.append(ild)

        zt = {t for t in tgts if zero_track_mask[t]}
        if zt:
            zpool = pool[zero_track_mask[pool]]
            if len(zpool) >= 20:
                ztop = _rank_top(sc[ui], zpool, arts, 20, cap, seed=ui * 37 + 1)
                zero_nd_l.append(extended_rank_metrics(ztop, zt)["ndcg@20"])

    return {
        "model": plugin.name,
        "benchmark": "spotify_mpd_sealed_coldstart",
        "split": split,
        "cap": cap,
        "n_users": len(users),
        "cold_ndcg@20": bootstrap_ci(nd_l, n_boot=n_boot),
        "hit@20": round(float(np.mean(hit_l)), 5),
        "recall@20": round(float(np.mean(rec_l)), 5),
        "roc_auc": round(float(np.mean(auc_l)), 5),
        "pr_auc": round(float(np.mean(pr_l)), 5),
        "zero_train_artist_ndcg@20": round(float(np.mean(zero_nd_l)), 5) if zero_nd_l else None,
        "n_zero_train_artist_users": len(zero_nd_l),
        "unique_artists@20": round(float(np.mean(ua_l)), 3),
        "ild@20": round(float(np.mean(ild_l)), 5),
        "coverage@20": round(float(np.mean(exposure > 0)), 5),
        "latency_ms": plugin.latency_ms(ev_ctx),
        "depth_gate": depth_gate,
    }


def _check_ranker_neural_health(model: nn.Module, train_ctx: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Run one clean forward/backward pass and verify Gate 4 (`assert_neural_health`)."""
    m = model.to(device).train()
    m.zero_grad(set_to_none=True)
    b = min(32, len(train_ctx["X_tr"]))
    xb = torch.from_numpy(train_ctx["X_tr"][:b]).to(device)
    yb = torch.from_numpy(train_ctx["y_tr"][:b]).to(device)
    ab = torch.from_numpy(train_ctx["cand_arts_tr"][:b]).to(device)
    out = m(xb, cand_arts=ab) if getattr(m, "accepts_extra_kwargs", False) else m(xb)
    loss = fast_cap_feasible_lambdarank_loss(out, yb, ab, cap=2)
    loss.backward()
    rep = assert_neural_health(m, max_dead_grad_frac=0.05)
    m.zero_grad(set_to_none=True)
    m.cpu().eval()
    return rep


def run_external_coldstart_suite(
    split_dir: str | Path,
    data_dir: str | Path | None = None,
    *,
    device: str | None = None,
    extra_embeddings_npz: str | Path | None = None,
    extra_emb_key: str | None = None,
    extra_name: str = "plugin_emb",
    include_train_pop: bool = True,
    epochs: int = 24,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full Axis-2 external cold-start suite with all 4 `eval_harness` hard gates."""
    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else pick_torch_device(prefer_gpu=True)
    ctx = load_sealed_spotify_mpd_context(
        split_dir,
        data_dir,
        extra_embeddings_npz=extra_embeddings_npz,
        extra_emb_key=extra_emb_key,
        extra_name=extra_name,
        include_train_pop=include_train_pop,
    )
    arts = ctx["arts"]
    te_users = ctx["test_users"]
    pools_te = ctx["pools_te"]
    U_te, N_tr = len(te_users), len(arts)

    results: list[dict[str, Any]] = []

    # 1. Controls: Random, Label-Shuffle Null, External-Train Popularity
    rng_rand = np.random.default_rng(int(seed))
    rand_scores = rng_rand.standard_normal((U_te, N_tr)).astype(np.float32)
    rand_plugin = CallableRankerPlugin("control_random", lambda _c: rand_scores)
    rand_res = eval_external_coldstart_plugin(rand_plugin, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=False)
    results.append(rand_res)

    # Label-shuffle null: permute Stage-1 score rows across test users (destroys user-target alignment)
    null_ndcgs: list[float] = []
    for ns in range(3):
        perm = np.random.default_rng(int(seed) + 500 + ns).permutation(U_te)
        sc_null = ctx["base_s1_te"][perm]
        nd_ns = [
            extended_rank_metrics(_rank_top(sc_null[i], pools_te[i], arts, 20, 2), te_users[i]["target_tracks"])["ndcg@20"]
            for i in range(U_te)
        ]
        null_ndcgs.append(float(np.mean(nd_ns)))
    null_mean = float(np.mean(null_ndcgs))

    # External-train popularity baseline (strictly fitted on train_users!)
    pop_row = ctx["train_track_pop_log"]
    pop_mat = np.broadcast_to(pop_row[None, :], (U_te, N_tr)).astype(np.float32)
    pop_plugin = CallableRankerPlugin("baseline_ext_train_popularity", lambda _c: pop_mat)
    pop_res = eval_external_coldstart_plugin(pop_plugin, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=False)
    results.append(pop_res)

    # 2. Frozen Audio Baselines (CLAP2 raw cosine, CLAP2/MuLan/MERT EB-Ridge + varLOO, Multi-Audio S1)
    clap2_cos_raw = _score_view_eb_ridge(ctx["view_embs"]["clap2"], te_users, bg_gram=None)
    clap2_cos_z = _zscore_rows_on_unseen(clap2_cos_raw, pools_te)
    clap2_cos_plugin = CallableRankerPlugin("audio_clap2_cosine", lambda _c: clap2_cos_z)
    results.append(eval_external_coldstart_plugin(clap2_cos_plugin, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=True))

    for vn in sorted(ctx["va_te"].keys()):
        sc_v = ctx["va_te"][vn]
        pl = CallableRankerPlugin(f"audio_{vn}_eb_ridge_varloo", lambda _c, s=sc_v: s)
        results.append(eval_external_coldstart_plugin(pl, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=True))

    s1_plugin = CallableRankerPlugin("stage1_multi_audio_varloo", lambda c: c["base_scores"])
    s1_res = eval_external_coldstart_plugin(s1_plugin, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=True)
    results.append(s1_res)

    # Param=0 placebo for Stage-2: zero delta over Stage-1 (delta=0 -> identical to Stage-1)
    placebo_s2_plugin = CallableRankerPlugin("placebo_stage2_zero_delta", lambda c: np.zeros(c["X"].shape[:2], dtype=np.float32))
    placebo_s2_res = eval_external_coldstart_plugin(placebo_s2_plugin, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=True)

    # 3. Wave 2A Stage-2 Rankers fitted strictly on external train_users, tuned on val_users
    F = int(ctx["train_ctx"]["X_tr"].shape[-1])
    common_kw = {
        "epochs": int(epochs),
        "batch_size": 64,
        "lr": 2.5e-3,
        "weight_decay": 1e-3,
        "cap": 2,
        "cf_dropout_prob": 0.0,  # Pure audio + external-train features (zero LB CF channels)
        "audio_corr_penalty": 0.05,
        "seed": int(seed),
    }
    stage2_specs: list[tuple[str, nn.Module]] = [
        ("w1_glop_mlp", GloPMLP500(F, hidden_dim=48, dropout=0.15)),
        ("w2a_strm_set_t2", STRMStage2Ranker(F, d_model=32, n_steps=2, use_set_context=True, dropout=0.15)),
        ("w2a_mini_whale", MiniWHALERanker(F, d_emb=32, n_fm=16, dropout=0.15)),
        ("w2a_dealrank_16x32", DealRank16x32Ranker(F, d_model=24, n_heads=4, n_buckets=8, bucket_size=32, dropout=0.15)),
    ]

    trained_plugins: dict[str, Stage2RankerPlugin] = {}
    val_preds: dict[str, np.ndarray] = {}
    te_preds: dict[str, np.ndarray] = {}
    neural_gates: dict[str, Any] = {}

    for name, mod in stage2_specs:
        torch.manual_seed(int(seed))
        pl = Stage2RankerPlugin(name, mod, train_kwargs=common_kw, device=str(dev))
        pl.fit(ctx["train_ctx"])
        neural_gates[name] = _check_ranker_neural_health(pl.model, ctx["train_ctx"], dev)
        trained_plugins[name] = pl
        val_preds[name] = pl.score(ctx["val_eval_ctx"])
        te_preds[name] = pl.score(ctx["test_eval_ctx"])
        r_te = eval_external_coldstart_plugin(pl, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=True)
        r_te["neural_health_gate"] = neural_gates[name]
        results.append(r_te)

    # Tune Wave-2A ensemble weights strictly on val_users
    w2a_names = ["w2a_strm_set_t2", "w2a_mini_whale", "w2a_dealrank_16x32"]
    cand_weights = [
        (1 / 3, 1 / 3, 1 / 3),
        (0.40, 0.30, 0.30),
        (0.35, 0.35, 0.30),
        (0.30, 0.40, 0.30),
        (0.50, 0.25, 0.25),
        (0.25, 0.50, 0.25),
        (0.25, 0.25, 0.50),
    ]
    best_ens_w = cand_weights[0]
    best_ens_val = -1.0
    for w in cand_weights:
        blend_va = sum(float(wi) * val_preds[n] for wi, n in zip(w, w2a_names))
        full_va = _resolve_scores_full(blend_va, ctx["val_eval_ctx"], alpha=0.85)
        nds = [
            extended_rank_metrics(_rank_top(full_va[i], ctx["pools_va"][i], arts, 20, 2), ctx["val_users"][i]["target_tracks"])["ndcg@20"]
            for i in range(len(ctx["val_users"]))
        ]
        m_nd = float(np.mean(nds))
        if m_nd > best_ens_val:
            best_ens_val = m_nd
            best_ens_w = w

    def _ens_score(ev_c: dict[str, Any]) -> np.ndarray:
        return sum(float(wi) * trained_plugins[n].score(ev_c) for wi, n in zip(best_ens_w, w2a_names))

    ens_plugin = CallableRankerPlugin("w2a_unified_ensemble", _ens_score)
    ens_res_cap2 = eval_external_coldstart_plugin(ens_plugin, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=True)
    ens_res_cap2["val_ndcg@20"] = round(best_ens_val, 5)
    ens_res_cap2["ensemble_weights"] = {n: round(float(wi), 4) for n, wi in zip(w2a_names, best_ens_w)}
    results.append(ens_res_cap2)

    ens_res_peak = eval_external_coldstart_plugin(ens_plugin, ctx, cap=None, n_boot=n_boot, enforce_depth_gate=True)
    ens_res_peak["model"] = "w2a_unified_ensemble_peak"
    results.append(ens_res_peak)

    # 4. Compute genuine Stage-2 shuffled-y_tr null (train Stage-2 ranker on permuted y_tr)
    stage2_null_ndcgs: list[float] = []
    y_tr_orig = ctx["train_ctx"]["y_tr"]
    for ns in range(2):
        rng_ns = np.random.default_rng(int(seed) + 900 + ns)
        y_shuf = np.empty_like(y_tr_orig)
        for ui in range(len(y_tr_orig)):
            y_shuf[ui] = y_tr_orig[ui, rng_ns.permutation(y_tr_orig.shape[1])]
        null_train_ctx = {
            "X_tr": ctx["train_ctx"]["X_tr"],
            "y_tr": y_shuf,
            "cand_arts_tr": ctx["train_ctx"]["cand_arts_tr"],
            "pure_aud_tr": ctx["train_ctx"]["pure_aud_tr"],
        }
        null_kw = {
            **common_kw,
            "epochs": min(int(epochs), 12),
            "audio_corr_penalty": 0.0,
            "seed": int(seed) + 900 + ns,
        }
        torch.manual_seed(int(seed) + 900 + ns)
        null_pl = Stage2RankerPlugin(
            f"null_stage2_shuf_{ns}",
            MiniWHALERanker(F, d_emb=32, n_fm=16, dropout=0.15),
            train_kwargs=null_kw,
            device=str(dev),
        )
        null_pl.fit(null_train_ctx)
        sc_null_s2 = _resolve_scores_full(null_pl.score(ctx["test_eval_ctx"]), ctx["test_eval_ctx"], alpha=0.85)
        nd_s2 = [
            extended_rank_metrics(_rank_top(sc_null_s2[i], pools_te[i], arts, 20, 2), te_users[i]["target_tracks"])["ndcg@20"]
            for i in range(U_te)
        ]
        stage2_null_ndcgs.append(float(np.mean(nd_s2)))
    stage2_null_mean = float(np.mean(stage2_null_ndcgs))

    # 5. Run consolidated `eval_harness.run_hard_gates` via production verifier
    ens_full_te = _resolve_scores_full(_ens_score(ctx["test_eval_ctx"]), ctx["test_eval_ctx"], alpha=0.85)
    ens_nd = float(ens_res_cap2["cold_ndcg@20"]["mean"])
    s1_nd = float(s1_res["cold_ndcg@20"]["mean"])
    pl_nd = float(placebo_s2_res["cold_ndcg@20"]["mean"])
    rand_nd = float(rand_res["cold_ndcg@20"]["mean"])

    gate_s1 = verify_coldstart_hard_gates(
        view_embs=ctx["view_embs"],
        arts=arts,
        zero_train_artist_mask=ctx["zero_train_artist_mask"],
        user_track_counts=ctx["user_track_counts"],
        raw_X_all=ctx["raw_X_all"],
        n_train_users=len(ctx["train_users"]),
        scores=ctx["base_s1_te"],
        pools_te=pools_te,
        candidate_ndcg=s1_nd,
        baseline_ndcg=rand_nd,
        placebo_ndcg=rand_nd,
        null_ndcgs=null_ndcgs,
        null_chance=rand_nd,
        null_tol=0.05,
        seed=int(seed),
    )
    gate_w2a = verify_coldstart_hard_gates(
        view_embs=ctx["view_embs"],
        arts=arts,
        zero_train_artist_mask=ctx["zero_train_artist_mask"],
        user_track_counts=ctx["user_track_counts"],
        raw_X_all=ctx["raw_X_all"],
        n_train_users=len(ctx["train_users"]),
        scores=ens_full_te,
        pools_te=pools_te,
        candidate_ndcg=ens_nd,
        baseline_ndcg=s1_nd,
        placebo_ndcg=pl_nd,
        null_ndcgs=stage2_null_ndcgs,
        null_chance=None,
        seed=int(seed),
    )

    return {
        "benchmark": "spotify_mpd_sealed_coldstart",
        "device": str(dev),
        "manifest": ctx["manifest"],
        "stage1_weights": ctx["stage1_weights"],
        "placebo_stage2_zero_delta_ndcg@20": round(pl_nd, 5),
        "label_shuffle_null_stage1_ndcg@20_mean": round(null_mean, 5),
        "label_shuffle_null_stage2_ndcg@20_mean": round(stage2_null_mean, 5),
        "results": results,
        "hard_gates": {
            "stage1_multi_audio": gate_s1,
            "w2a_unified_ensemble": gate_w2a,
            "neural_health": neural_gates,
        },
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
