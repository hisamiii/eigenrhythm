#!/usr/bin/env python3
"""Build the zero-leakage-verified, frequency-ranked Wave-0 preview-expansion target list (#731).

Targets are `wave0` taste-graph artists/tracks (MLHD+ / MPD / ListenBrainz) that are **not**
already covered by the 141,782-track 30s catalog (`wave3_audio` + `wave3_vocal_boost` + `wave4`)
or the 148,675-track Phase-1 full-length harvest (`harvest_731_manifest.jsonl.zst`), and that
**pass** the unified `ZeroLeakageBlocklist` fail-closed gate (sealed `final_test`, sealed MPD
PIDs/slices, bench_p6/ug1k, personal library, wave3/wave4 blocklists).

Frequency signals (ranked so the top targets maximize covered wave0 user events):
  - `mega_artist`   : train-split (`user_split==0`) per-artist plays/users from
                      `outputs/wave0_multi_source_mega/shards` (154M events, 564k users).
  - `lb_stage1`     : ListenBrainz 15-day global underground artist listener counts
                      (`data/bench_underground_1k/stage1_underground_artists.json`, 370,964 artists).
  - `lb_similar`    : ListenBrainz CF similar-artist / similar-recording scores
                      (`data/bench_p6/api_cache/lb_similar_*.json`).
  - `wave4_queue`   : wave4 expansion artist queue (`data/wave4_expansion/harvest_state.sqlite`, ro).
  - `mpd`           : exact Spotify MPD-1M playlist occurrence counts (live audit scan cache).
  - `mlhd_sample`   : MLHD+ complete shard recording-MBID listen counts joined to canonical
                      MusicBrainz names (live audit scan cache, sample-based).

Live scan caches are produced by streaming the raw sources (gdrive `raw_taste` / HF MPD fixed
repo) with the same fail-closed blocklist; see `docs/WAVE0_PREVIEW_EXPANSION_PLAN.md`.

Output: JSONL (zstd-compressed via the `zstd` CLI) sorted by `(-priority_score, target_key)`,
plus a stats JSON and a fail-closed post-build audit report (raises on any violation).

Strictly read-only wrt all input data; never opens sealed `final_test` contents.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from eigenrhythm.data.zero_leakage_blocklist import (  # noqa: E402
    ZeroLeakageBlocklist,
    align_final_test_artist_ids_to_catalog,
    canonical_catalog_meta,
)
from eigenrhythm.harvest.leakage_gate import (  # noqa: E402
    ZeroLeakageViolationError,
    strip_ensemble_suffixes,
)
from eigenrhythm.taste_xfmr.data_packer import (  # noqa: E402
    CatalogManifestIndex,
    collapse_artist_text,
    extract_artist_keys,
    normalize_artist,
)
from eigenrhythm.textnorm import extract_url_artist_slugs  # noqa: E402

SCHEMA_VERSION = "wave0_preview_targets_v1"
SOURCE_CATALOG_NAME = "wave34_100k"

# Deterministic per-source weights for the combined priority score (documented in the plan doc).
SOURCE_WEIGHTS: dict[str, float] = {
    "mega_artist": 1.0,
    "mlhd_sample": 1.0,
    "mpd": 0.9,
    "lb_stage1": 0.8,
    "lb_similar": 0.7,
    "wave4_queue": 0.6,
}

CATALOG_META_PATHS = (
    "wave3_dataprep/wave3_audio_manifest.jsonl",
    "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl",
    "wave4_expansion/wave4_manifest.jsonl",
)


def iter_zstd_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream rows from a `.jsonl.zst` via the `zstd` CLI (no huge RAM buffers)."""
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError("zstd binary not found on PATH")
    proc = subprocess.Popen(
        [zstd_bin, "-dc", "-q", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="ignore").strip()
            if line:
                yield json.loads(line)
    finally:
        proc.stdout.close()
        proc.wait()


def write_jsonl_zst(rows: Iterable[Mapping[str, Any]], out_path: Path, *, level: int = 6) -> int:
    """Write rows as JSONL compressed with the `zstd` CLI; returns row count."""
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError("zstd binary not found on PATH")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = out_path.with_suffix(".jsonl.tmp")
    n = 0
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    rc = subprocess.run(
        [zstd_bin, "-T2", f"-{level}", "-q", "-f", str(tmp_jsonl), "-o", str(out_path)],
        capture_output=True,
    )
    if rc.returncode != 0:
        raise RuntimeError(f"zstd failed (rc={rc.returncode}): {rc.stderr.decode()[:400]}")
    tmp_jsonl.unlink(missing_ok=True)
    return n


def norm_key(norm_artist: str, norm_title: str) -> str:
    return f"{norm_artist}||{norm_title}"


# ---------------------------------------------------------------------------
# Coverage: what is already covered (141,782 catalog + 148,675 phase-1 harvest)
# ---------------------------------------------------------------------------


def load_catalog_coverage(data_dir: Path, emb_dir: Path) -> dict[str, Any]:
    """Load the 141,782-track catalog exactly as `build_731_harvest_manifest.py` does."""
    emb_m = json.loads((emb_dir / "manifest.json").read_text(encoding="utf-8"))
    track_ids = [str(x) for x in emb_m["track_ids"]]
    n_tracks = len(track_ids)
    if n_tracks == 0:
        raise ValueError("FAIL-CLOSED: embeddings manifest has zero track_ids")

    meta_paths = [data_dir / rel for rel in CATALOG_META_PATHS]
    missing = [str(p) for p in meta_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"FAIL-CLOSED: catalog metadata manifest(s) missing: {missing}")

    cat_idx_obj = CatalogManifestIndex.from_manifests(
        meta_paths,
        order_manifest=emb_dir / "manifest.json",
        clean_mask_json=data_dir / "wave3_hygiene/wave3_audio_clean_mask.json",
        catalog_name=SOURCE_CATALOG_NAME,
    )
    artist_ids = cat_idx_obj.artist_ids.astype(np.int32)

    covered_keys: set[str] = set()
    covered_artists: set[str] = set()
    row_by_key: dict[str, dict[str, Any]] = {}
    for mp in meta_paths:
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                na = str(r.get("norm_artist") or "").strip()
                nt = str(r.get("norm_title") or "").strip()
                if na and nt:
                    covered_keys.add(norm_key(na, nt))
                if na:
                    covered_artists.add(na)
                for k in (str(r.get("track_id") or "").strip(), str(r.get("stem") or "").strip()):
                    if k:
                        row_by_key.setdefault(k, r)
    # map canonical catalog artist ids -> norm artist (track_ids are stems, e.g. fma_000002)
    artist_id_to_norm: dict[int, str] = {}
    for i, tid in enumerate(track_ids):
        r = row_by_key.get(tid)
        if r is None:
            continue
        aid = int(artist_ids[i]) if i < len(artist_ids) else -1
        na = str(r.get("norm_artist") or "").strip()
        if aid >= 0 and na:
            artist_id_to_norm.setdefault(aid, na)

    return {
        "n_tracks": n_tracks,
        "n_artists": int(artist_ids.max()) + 1 if len(artist_ids) else 0,
        "artist_ids": artist_ids,
        "covered_keys": covered_keys,
        "covered_artists": covered_artists,
        "artist_id_to_norm": artist_id_to_norm,
        "track_ids": track_ids,
    }


def load_phase1_coverage(outputs_dir: Path) -> dict[str, Any]:
    """Load Phase-1 full-length harvest coverage from `harvest_731_manifest.jsonl.zst`."""
    man = outputs_dir / "harvest_731/harvest_731_manifest.jsonl.zst"
    if not man.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED: phase-1 manifest missing: {man}")
    covered_keys: set[str] = set()
    covered_artists: set[str] = set()
    n_track_rows = 0
    n_artist_target_rows = 0
    for r in iter_zstd_jsonl(man):
        rt = str(r.get("record_type") or "track")
        na = str(r.get("norm_artist") or "").strip()
        nt = str(r.get("norm_title") or "").strip()
        if rt == "track":
            n_track_rows += 1
            if na and nt:
                covered_keys.add(norm_key(na, nt))
            if na:
                covered_artists.add(na)
        elif rt == "artist_target":
            n_artist_target_rows += 1
            if na:
                covered_artists.add(na)
    return {
        "covered_keys": covered_keys,
        "covered_artists": covered_artists,
        "n_track_rows": n_track_rows,
        "n_artist_target_rows": n_artist_target_rows,
    }


# ---------------------------------------------------------------------------
# Zero-leakage gate (mirrors build_731_harvest_manifest._is_candidate_blocked)
# ---------------------------------------------------------------------------


def load_blocklist(data_dir: Path, lb_dir: Path, catalog_artist_ids: np.ndarray) -> ZeroLeakageBlocklist:
    """Fail-closed unified blocklist, artist-ID space aligned to the current catalog."""
    bl = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        lb_dir=lb_dir,
        require_sealed_mpd=True,
        require_s2026_final_test=True,
    )
    align_final_test_artist_ids_to_catalog(
        bl,
        catalog_artist_ids,
        wave34_manifest_path=lb_dir / "stage2_wide_pairs/wave34_train_manifest.json",
    )
    return bl


def is_candidate_blocked(rec: Mapping[str, Any], blocklist: ZeroLeakageBlocklist) -> tuple[bool, str]:
    """Fail-closed zero-leakage check across all IDs, tokens, ensemble bases, and URL slugs."""
    mpd_pid = rec.get("mpd_pid")
    mpd_slice = rec.get("mpd_slice")
    if mpd_pid is not None or mpd_slice is not None:
        ub, ur = blocklist.is_user_blocked(
            mpd_pid=int(mpd_pid) if mpd_pid is not None else None,
            mpd_slice=str(mpd_slice) if mpd_slice is not None else None,
        )
        if ub:
            return True, ur

    artist_raw = str(rec.get("artist") or rec.get("artist_raw") or rec.get("norm_artist") or "")
    title_raw = str(rec.get("title") or rec.get("title_raw") or rec.get("norm_title") or "")
    if (
        str(rec.get("record_type") or "track") == "track"
        and not artist_raw.strip()
        and not str(rec.get("norm_artist") or "").strip()
        and not str(rec.get("artist_mbid") or "").strip()
        and not str(rec.get("deezer_artist_id") or "").strip()
        and not str(rec.get("itunes_artist_id") or "").strip()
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
    blocked, reason = blocklist.is_track_blocked(meta=cm)
    if blocked:
        return True, reason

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

    if blocklist.base_blocklist is not None:
        base_tids = blocklist.base_blocklist.blocked_track_ids
        for tk in (rec.get("catalog_track_id"), rec.get("candidate_id")):
            if tk:
                s = str(tk).strip().lower()
                if s in base_tids:
                    return True, "blocked_base_track_id"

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


def audit_target_rows(rows: Iterable[Mapping[str, Any]], blocklist: ZeroLeakageBlocklist) -> dict[str, Any]:
    """Independent fail-closed post-build audit over every emitted target row."""
    violation_counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    n_audited = 0
    for rec in rows:
        n_audited += 1
        blocked, reason = is_candidate_blocked(rec, blocklist)
        if blocked:
            violation_counts[reason] += 1
            examples.setdefault(reason, [])
            if len(examples[reason]) < 5:
                examples[reason].append(str(rec.get("target_key") or rec.get("norm_artist") or ""))
    total = int(sum(violation_counts.values()))
    report = {
        "zero_overlap_verified": total == 0,
        "total_violations": total,
        "n_rows_audited": n_audited,
        "violations_by_reason": dict(violation_counts),
        "violation_examples": examples,
        "blocklist_summary": blocklist.blocklist_summary(),
    }
    if total > 0:
        raise ZeroLeakageViolationError(
            f"FAIL-CLOSED WAVE0 PREVIEW TARGET LEAKAGE ({total} violations): "
            f"{dict(violation_counts)} | examples={examples}"
        )
    return report


# ---------------------------------------------------------------------------
# Frequency signals
# ---------------------------------------------------------------------------


def load_mega_artist_stats(
    mega_shards_dir: Path,
    *,
    n_artists: int,
    artist_id_to_norm: Mapping[int, str],
    user_batch: int = 4096,
) -> dict[str, Any]:
    """Train-split (`user_split==0`) per-artist plays/users from the mega taste graph."""
    u_ptr = np.load(mega_shards_dir / "user_ptr.npy", mmap_mode="r")
    u_split = np.load(mega_shards_dir / "user_split.npy", mmap_mode="r")
    arts = np.load(mega_shards_dir / "artist_id.npy", mmap_mode="r")

    train_user_ids = np.flatnonzero(np.asarray(u_split) == 0)
    artist_plays = np.zeros(n_artists, dtype=np.int64)
    artist_users = np.zeros(n_artists, dtype=np.int32)
    n_events = 0
    for b0 in range(0, len(train_user_ids), user_batch):
        b_uids = train_user_ids[b0 : b0 + user_batch]
        starts = np.asarray(u_ptr[b_uids], dtype=np.int64)
        ends = np.asarray(u_ptr[b_uids + 1], dtype=np.int64)
        lens = ends - starts
        n_ev = int(lens.sum())
        if n_ev == 0:
            continue
        n_events += n_ev
        if len(b_uids) == 1 or bool(np.all(b_uids[1:] == b_uids[:-1] + 1)):
            s0, e1 = int(starts[0]), int(ends[-1])
            ar_b = np.asarray(arts[s0:e1], dtype=np.int32) if e1 - s0 == n_ev else np.concatenate(
                [np.asarray(arts[s:e], dtype=np.int32) for s, e in zip(starts, ends)]
            )
        else:
            ar_b = np.concatenate([np.asarray(arts[s:e], dtype=np.int32) for s, e in zip(starts, ends)])
        valid = (ar_b >= 0) & (ar_b < n_artists)
        ar_v = ar_b[valid]
        local_u = np.repeat(np.arange(len(b_uids), dtype=np.int64), lens)[valid]
        artist_plays += np.bincount(ar_v, minlength=n_artists)
        enc = local_u * np.int64(n_artists) + ar_v.astype(np.int64)
        uniq = np.unique(enc)
        artist_users += np.bincount((uniq % n_artists).astype(np.int32), minlength=n_artists).astype(np.int32)

    per_artist: dict[str, dict[str, int]] = {}
    for aid, na in artist_id_to_norm.items():
        if aid < 0 or aid >= n_artists:
            continue
        p = int(artist_plays[aid])
        u = int(artist_users[aid])
        if p > 0 or u > 0:
            per_artist[na] = {"plays": p, "users": u}
    return {
        "n_train_users": int(len(train_user_ids)),
        "n_train_events": n_events,
        "per_artist": per_artist,
    }


def load_artist_signals(data_dir: Path, outputs_dir: Path) -> dict[str, dict[str, Any]]:
    """Artist-level frequency signals keyed by `norm_artist`."""
    signals: dict[str, dict[str, Any]] = {}

    def _slot(na: str) -> dict[str, Any]:
        return signals.setdefault(na, {"norm_artist": na, "freqs": {}, "raw_names": set(), "deezer_artist_id": "", "artist_mbid": ""})

    # 1. ListenBrainz 15-day global underground artists (listener counts)
    s1 = data_dir / "bench_underground_1k/stage1_underground_artists.json"
    if s1.is_file():
        doc = json.loads(s1.read_text(encoding="utf-8"))
        for name, cnt in (doc.get("artists") or {}).items():
            na = normalize_artist(str(name))
            if not na:
                continue
            slot = _slot(na)
            slot["freqs"]["lb_stage1"] = max(slot["freqs"].get("lb_stage1", 0), int(cnt))
            slot["raw_names"].add(str(name))

    # 2. ListenBrainz CF similar artists (bench_p6 cache)
    sim = data_dir / "bench_p6/api_cache/lb_similar_artists.json"
    if sim.is_file():
        doc = json.loads(sim.read_text(encoding="utf-8"))
        scores: Counter[str] = Counter()
        mbids: dict[str, str] = {}
        for lst in doc.values():
            for rec in lst or []:
                na = str(rec.get("norm_artist") or "").strip()
                if not na:
                    continue
                scores[na] += int(float(rec.get("score") or 1.0))
                mbids.setdefault(na, str(rec.get("mbid") or ""))
        for na, sc in scores.items():
            slot = _slot(na)
            slot["freqs"]["lb_similar"] = max(slot["freqs"].get("lb_similar", 0), int(sc))
            if mbids.get(na):
                slot["artist_mbid"] = slot["artist_mbid"] or mbids[na]

    # 3. wave4 expansion artist queue (read-only sqlite)
    db = data_dir / "wave4_expansion/harvest_state.sqlite"
    if db.is_file():
        uri = f"file:{db.resolve()}?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        try:
            rows = con.execute(
                "SELECT source_tier, artist_name, norm_artist, deezer_artist_id, artist_mbid,"
                " lb_listeners, status FROM artist_queue"
            ).fetchall()
        finally:
            con.close()
        for tier, name, na, dz_id, amb, listeners, status in rows:
            na = str(na or "").strip() or normalize_artist(str(name or ""))
            if not na:
                continue
            slot = _slot(na)
            slot["freqs"]["wave4_queue"] = max(slot["freqs"].get("wave4_queue", 0), int(listeners or 0))
            slot["raw_names"].add(str(name or ""))
            if dz_id:
                slot["deezer_artist_id"] = str(dz_id)
            if amb:
                slot["artist_mbid"] = slot["artist_mbid"] or str(amb)
            slot["wave4_status"] = str(status or "")
            slot["wave4_tier"] = str(tier or "")
    return signals


def load_track_signals(audit_cache_dir: Path | None, data_dir: Path) -> dict[str, dict[str, Any]]:
    """Track-level frequency signals keyed by `norm_artist||norm_title`."""
    tracks: dict[str, dict[str, Any]] = {}

    def _slot(na: str, nt: str) -> dict[str, Any]:
        key = norm_key(na, nt)
        return tracks.setdefault(
            key,
            {"norm_artist": na, "norm_title": nt, "freqs": {}, "raw": {}, "mbids": {}},
        )

    # 1. MPD-1M exact playlist occurrence counts (live scan cache)
    if audit_cache_dir is not None:
        mpd_counts = audit_cache_dir / "mpd_track_counts.jsonl.zst"
        if mpd_counts.is_file():
            for r in iter_zstd_jsonl(mpd_counts):
                na = str(r.get("norm_artist") or "")
                nt = str(r.get("norm_title") or "")
                if not na or not nt:
                    continue
                slot = _slot(na, nt)
                slot["freqs"]["mpd"] = slot["freqs"].get("mpd", 0) + int(r.get("count") or 0)
        # 2. MLHD+ sample joined to canonical names (live scan cache)
        for jf in sorted(audit_cache_dir.glob("mlhd_joined_*.jsonl.zst")):
            for r in iter_zstd_jsonl(jf):
                na = str(r.get("norm_artist") or "")
                nt = str(r.get("norm_title") or "")
                if not na or not nt:
                    continue
                slot = _slot(na, nt)
                slot["freqs"]["mlhd_sample"] = slot["freqs"].get("mlhd_sample", 0) + int(r.get("count") or 0)
                if r.get("artist"):
                    slot["raw"].setdefault("artist", str(r["artist"]))
                if r.get("title"):
                    slot["raw"].setdefault("title", str(r["title"]))
                if r.get("recording_mbid"):
                    slot["mbids"]["recording_mbid"] = str(r["recording_mbid"])
                if r.get("artist_mbid"):
                    slot["mbids"]["artist_mbid"] = str(r["artist_mbid"])

    # 3. ListenBrainz CF similar recordings (bench_p6 cache)
    sim = data_dir / "bench_p6/api_cache/lb_similar_recordings.json"
    if sim.is_file():
        doc = json.loads(sim.read_text(encoding="utf-8"))
        scores: Counter[tuple[str, str]] = Counter()
        mbid_map: dict[tuple[str, str], str] = {}
        for lst in doc.values():
            for rec in lst or []:
                na = str(rec.get("norm_artist") or "").strip()
                nt = str(rec.get("norm_title") or "").strip()
                if not na or not nt:
                    continue
                scores[(na, nt)] += int(float(rec.get("score") or 1.0))
                mbid_map.setdefault((na, nt), str(rec.get("mbid") or ""))
        for (na, nt), sc in scores.items():
            slot = _slot(na, nt)
            slot["freqs"]["lb_similar"] = max(slot["freqs"].get("lb_similar", 0), int(sc))
            if mbid_map.get((na, nt)):
                slot["mbids"]["recording_mbid"] = slot["mbids"].get("recording_mbid") or mbid_map[(na, nt)]
    return tracks


# ---------------------------------------------------------------------------
# Target building
# ---------------------------------------------------------------------------


def priority_score(freqs: Mapping[str, int]) -> float:
    """Deterministic combined score: sum of per-source weighted log1p(freq)."""
    score = 0.0
    for src, w in SOURCE_WEIGHTS.items():
        f = int(freqs.get(src, 0) or 0)
        if f > 0:
            score += w * math.log1p(f)
    return round(score, 5)


def build_targets(
    *,
    catalog: Mapping[str, Any],
    phase1: Mapping[str, Any],
    artist_signals: Mapping[str, Mapping[str, Any]],
    track_signals: Mapping[str, Mapping[str, Any]],
    mega: Mapping[str, Any] | None,
    blocklist: ZeroLeakageBlocklist,
    max_targets: int = 1_000_000,
    min_freq: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build ranked targets with bounded memory.

    When `max_targets > 0` (default 1,000,000) only the top-`max_targets` rows by
    `(-priority_score, target_key)` are kept, via a bounded min-heap keyed by
    `(priority_score, target_key)` (`target_key` is unique, so row dicts are never
    compared). This keeps RAM flat even when the signal universe has millions of keys.
    """
    covered_keys: set[str] = set(catalog["covered_keys"]) | set(phase1["covered_keys"])
    covered_artists: set[str] = set(catalog["covered_artists"]) | set(phase1["covered_artists"])
    artist_signals = {k: dict(v) for k, v in artist_signals.items()}  # mutable copy

    stats: dict[str, Any] = {
        "covered_track_keys": len(covered_keys),
        "covered_artists": len(covered_artists),
        "signal_track_keys": len(track_signals),
        "signal_artists": len(artist_signals),
    }
    drop_reasons: Counter[str] = Counter()

    # merge mega artist stats into artist signals
    if mega is not None:
        for na, pu in (mega.get("per_artist") or {}).items():
            slot = artist_signals.get(na)
            if slot is None:
                slot = {"norm_artist": na, "freqs": {}, "raw_names": set(), "deezer_artist_id": "", "artist_mbid": ""}
                artist_signals[na] = slot
            freqs = dict(slot.get("freqs") or {})
            freqs["mega_artist"] = max(int(freqs.get("mega_artist", 0)), int(pu.get("plays", 0)))
            freqs["mega_artist_users"] = int(pu.get("users", 0))
            slot["freqs"] = freqs

    rows: list[dict[str, Any]] = []
    heap: list[tuple[float, str, dict[str, Any]]] = []

    def _emit(row: dict[str, Any]) -> None:
        if max_targets and max_targets > 0:
            item = (float(row["priority_score"]), str(row["target_key"]), row)
            if len(heap) < max_targets:
                heapq.heappush(heap, item)
            elif item[:2] > heap[0][:2]:
                heapq.heapreplace(heap, item)
        else:
            rows.append(row)

    # --- track targets ---
    n_track_seen = n_track_covered = n_track_blocked = n_track_lowfreq = 0
    for key, sig in track_signals.items():
        n_track_seen += 1
        na = sig["norm_artist"]
        nt = sig["norm_title"]
        freqs = {k: int(v) for k, v in sig["freqs"].items() if k in SOURCE_WEIGHTS and int(v) >= min_freq}
        if not freqs:
            n_track_lowfreq += 1
            continue
        if key in covered_keys:
            n_track_covered += 1
            continue
        rec = {
            "record_type": "track",
            "target_type": "track",
            "target_key": key,
            "norm_artist": na,
            "norm_title": nt,
            "artist": sig["raw"].get("artist") or na,
            "title": sig["raw"].get("title") or nt,
            "recording_mbid": sig["mbids"].get("recording_mbid") or "",
            "artist_mbid": sig["mbids"].get("artist_mbid") or "",
            "freqs": freqs,
        }
        blocked, reason = is_candidate_blocked(rec, blocklist)
        if blocked:
            n_track_blocked += 1
            drop_reasons[f"track:{reason}"] += 1
            continue
        total_freq = sum(freqs.values())
        _emit(
            {
                "schema_version": SCHEMA_VERSION,
                "record_type": "track",
                "target_type": "track",
                "target_key": key,
                "norm_artist": na,
                "norm_title": nt,
                "artist": rec["artist"],
                "title": rec["title"],
                "recording_mbid": rec["recording_mbid"],
                "artist_mbid": rec["artist_mbid"],
                "freqs": freqs,
                "total_freq": total_freq,
                "priority_score": priority_score(freqs),
                "covered": False,
            }
        )

    # --- artist targets ---
    n_art_seen = n_art_blocked = n_art_lowfreq = 0
    for na, sig in artist_signals.items():
        n_art_seen += 1
        freqs = {k: int(v) for k, v in sig["freqs"].items() if k in SOURCE_WEIGHTS and int(v) >= min_freq}
        if not freqs:
            n_art_lowfreq += 1
            continue
        raw_names = sorted(sig.get("raw_names") or ())
        raw_name = raw_names[0] if raw_names else na
        rec = {
            "record_type": "artist_target",
            "target_type": "artist",
            "target_key": na,
            "norm_artist": na,
            "artist": raw_name,
            "deezer_artist_id": sig.get("deezer_artist_id") or "",
            "artist_mbid": sig.get("artist_mbid") or "",
            "freqs": freqs,
        }
        blocked, reason = is_candidate_blocked(rec, blocklist)
        if blocked:
            n_art_blocked += 1
            drop_reasons[f"artist:{reason}"] += 1
            continue
        total_freq = sum(freqs.values())
        _emit(
            {
                "schema_version": SCHEMA_VERSION,
                "record_type": "artist_target",
                "target_type": "artist",
                "target_key": na,
                "norm_artist": na,
                "artist": raw_name,
                "deezer_artist_id": rec["deezer_artist_id"],
                "artist_mbid": rec["artist_mbid"],
                "artist_covered_in_catalog": na in covered_artists,
                "freqs": freqs,
                "total_freq": total_freq,
                "priority_score": priority_score(freqs),
                "wave4_status": sig.get("wave4_status") or "",
                "wave4_tier": sig.get("wave4_tier") or "",
            }
        )

    # aggregate track-signal counts to artist level as an extra artist signal source
    stats.update(
        {
            "track_targets_seen": n_track_seen,
            "track_targets_covered_skipped": n_track_covered,
            "track_targets_blocked": n_track_blocked,
            "track_targets_lowfreq_skipped": n_track_lowfreq,
            "artist_targets_seen": n_art_seen,
            "artist_targets_blocked": n_art_blocked,
            "artist_targets_lowfreq_skipped": n_art_lowfreq,
            "drop_reasons": dict(drop_reasons),
        }
    )

    if heap:
        rows = [item[2] for item in heap]
    rows.sort(key=lambda r: (-float(r["priority_score"]), str(r["target_key"])))
    stats["emitted_rows"] = len(rows)
    stats["emitted_track_targets"] = sum(1 for r in rows if r["record_type"] == "track")
    stats["emitted_artist_targets"] = sum(1 for r in rows if r["record_type"] == "artist_target")
    return rows, stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("/home/q/Development/Projects/music-discovery/data"))
    p.add_argument("--outputs-dir", type=Path, default=Path("/home/q/Development/Projects/music-discovery/outputs"))
    p.add_argument("--emb-dir", type=Path, default=None, help="default: <data-dir>/wave4_v231_polish_embeddings")
    p.add_argument("--lb-dir", type=Path, default=None, help="default: <outputs-dir>/lb_user_scale")
    p.add_argument("--mega-shards-dir", type=Path, default=None, help="default: <outputs-dir>/wave0_multi_source_mega/shards")
    p.add_argument("--audit-cache-dir", type=Path, default=None, help="dir with live-scan caches (mpd_track_counts.jsonl.zst, mlhd_joined_*.jsonl.zst)")
    p.add_argument("--out", type=Path, required=True, help="output .jsonl.zst target list")
    p.add_argument("--stats-out", type=Path, default=None)
    p.add_argument("--audit-out", type=Path, default=None)
    p.add_argument("--max-targets", type=int, default=1_000_000, help="cap emitted rows (bounded top-N heap); 0 = unlimited")
    p.add_argument("--min-freq", type=int, default=1)
    p.add_argument("--skip-mega", action="store_true", help="skip mega graph artist stats (faster)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    data_dir = args.data_dir
    outputs_dir = args.outputs_dir
    emb_dir = args.emb_dir or (data_dir / "wave4_v231_polish_embeddings")
    lb_dir = args.lb_dir or (outputs_dir / "lb_user_scale")
    mega_dir = args.mega_shards_dir or (outputs_dir / "wave0_multi_source_mega/shards")

    print("[targets] loading catalog coverage (141,782-track catalog)...", flush=True)
    catalog = load_catalog_coverage(data_dir, emb_dir)
    print(f"[targets] catalog tracks={catalog['n_tracks']:,} covered_keys={len(catalog['covered_keys']):,}", flush=True)

    print("[targets] loading phase-1 full-length harvest coverage...", flush=True)
    phase1 = load_phase1_coverage(outputs_dir)
    print(f"[targets] phase1 track_rows={phase1['n_track_rows']:,} artist_target_rows={phase1['n_artist_target_rows']:,}", flush=True)

    print("[targets] loading fail-closed zero-leakage blocklist...", flush=True)
    blocklist = load_blocklist(data_dir, lb_dir, catalog["artist_ids"])
    print(
        f"[targets] blocklist: art_norm={len(blocklist.blocked_art_norm):,} "
        f"rec_mbid={len(blocklist.blocked_recording_mbids):,} sealed_mpd_pids={len(blocklist.blocked_mpd_pids):,} "
        f"s2026_artists={len(blocklist.final_test_artist_ids):,}",
        flush=True,
    )

    mega = None
    if not args.skip_mega and (mega_dir / "artist_id.npy").is_file():
        print("[targets] computing mega graph train-split artist stats...", flush=True)
        mega = load_mega_artist_stats(
            mega_dir,
            n_artists=catalog["n_artists"],
            artist_id_to_norm=catalog["artist_id_to_norm"],
        )
        print(f"[targets] mega train users={mega['n_train_users']:,} events={mega['n_train_events']:,} artists={len(mega['per_artist']):,}", flush=True)

    print("[targets] loading artist signals...", flush=True)
    artist_signals = load_artist_signals(data_dir, outputs_dir)
    print(f"[targets] artist signals: {len(artist_signals):,}", flush=True)

    print("[targets] loading track signals...", flush=True)
    track_signals = load_track_signals(args.audit_cache_dir, data_dir)
    print(f"[targets] track signals: {len(track_signals):,}", flush=True)

    print("[targets] building targets...", flush=True)
    rows, stats = build_targets(
        catalog=catalog,
        phase1=phase1,
        artist_signals=artist_signals,
        track_signals=track_signals,
        mega=mega,
        blocklist=blocklist,
        max_targets=args.max_targets,
        min_freq=args.min_freq,
    )

    print("[targets] fail-closed post-build audit over every emitted row...", flush=True)
    audit = audit_target_rows(rows, blocklist)

    n = write_jsonl_zst(rows, args.out)
    stats.update(
        {
            "schema_version": SCHEMA_VERSION,
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t0, 1),
            "out_file": str(args.out),
            "rows_written": n,
            "zero_leakage_audit_passed": audit["zero_overlap_verified"],
            "zero_leakage_total_violations": audit["total_violations"],
            "source_weights": SOURCE_WEIGHTS,
        }
    )
    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if args.audit_out:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, indent=2), flush=True)
    print(f"[targets] wrote {n:,} rows -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
