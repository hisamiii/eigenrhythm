"""Wave 4 leak-free audio harvest, AI-slop filtering, DSP verification, and `feats_u8` packing.

Single-source-of-truth invariants:
  - Text/entity normalization & leakage token extraction imported from `eigenrhythm.textnorm`.
  - Acoustic frontend imported from `eigenrhythm.encoder_v1.frontend` (`extract_stft_features_numpy`,
    `contiguous_energy_bands=True` matching `EncoderV2BaseConfig.v22_base()`).
  - Entity artist canonicalization imported from `eigenrhythm.bench.fast_eval`.
  - DSP hygiene & 64-bit shift-invariant audio fingerprinting imported from `eigenrhythm.audio.hygiene`.
  - Zero-leakage error type & overlap gate imported from `eigenrhythm.harvest.leakage_gate`.
  - All external SQLite datasets (`bench_p6`, `bench_underground_1k`, `library.db`) opened strictly
    read-only (`?mode=ro`); never mutates existing `data/wave3*`, `library.db`, or `corpus.sqlite`.
  - Raw loudness is preserved inside stored `.opus` shards (`dynamics[:, 8] == mix_db` contract),
    while every clip is also verified against exact `-18 dBFS` RMS normalization for downstream
    4-teacher extraction (MERT / CLAP2 / MuLan / OMAR).
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import soundfile as sf

from eigenrhythm.audio.hygiene import (
    GENERIC_PLACEHOLDER_TITLES,
    AudioHygieneConfig,
    _fp_pigeonhole_keys,
    analyze_pcm_dsp,
    compute_clip_seek_offsets,
    compute_compact_fingerprint,
)
from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids
from eigenrhythm.encoder_v1.frontend import (
    CHUNK_SAMPLES,
    HOP_LENGTH,
    SAMPLE_RATE,
    extract_stft_features_numpy,
)
from eigenrhythm.harvest.leakage_gate import (
    ZeroLeakageViolationError,
    _extract_platform_track_id,
    _row_blocklist_reason,
    assert_zero_eval_overlap,
    load_blocklist_sets,
    strip_ensemble_suffixes,
)
from eigenrhythm.textnorm import (
    collapse_artist_key_safe,
    expand_cjk_romaji_aliases,
    extract_leakage_artist_tokens,
    extract_url_artist_slugs,
    fold,
    is_spam_or_digest_title,
    norm_artist_nfkd,
    norm_title_nfkd,
    primary_artist_key,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

WAVE4_SCHEMA_VERSION = "wave4_expansion_v1"
TARGET_SR = SAMPLE_RATE  # 24_000 Hz
TARGET_CHANNELS = 2
FEATS_CHANNELS = 240
FEATS_FRAMES = CHUNK_SAMPLES // HOP_LENGTH  # 1440
AUX_DIM = 4
FEATS_U8_ROW_BYTES = FEATS_CHANNELS * FEATS_FRAMES  # 345,600 B
SCALES_F32_ROW_BYTES = FEATS_CHANNELS * 2 * 4  # 1,920 B
AUX_FP16_ROW_BYTES = FEATS_FRAMES * AUX_DIM * 2  # 11,520 B
MIN_FREE_DISK_BYTES = 40 * 1024**3  # Keep >= 40 GiB disk free at all times

# AI-music generator & slop-farm markers (checked across artist, title, album, label, tags)
_AI_SLOP_RE = re.compile(
    r"(?:"
    r"\bsuno(?:\s*ai|\s*v\d+)?\b|"
    r"\budio(?:\s*ai)?\b|"
    r"\bboomy\b|"
    r"\baiva\b|"
    r"\bmubert\b|"
    r"\bsoundraw\b|"
    r"\bloudly\s+ai\b|"
    r"\bbeatoven(?:\.ai)?\b|"
    r"\briffusion\b|"
    r"\bmusicgen\b|"
    r"\bstable\s+audio\b|"
    r"\bchatgpt\b|\bgpt[- ]?[345]o?\b|\bmidjourney\b|"
    r"\bai[- ]+(?:generated|music|song|track|cover|vocals?|voice|singer|band|artist|beats?|remix|slop)\b|"
    r"\b(?:made|created|generated|composed|produced)\s+(?:with|by|using)\s+(?:ai|suno|udio)\b|"
    r"\bgenerative[- ]+ai\b|"
    r"\b(?:100%\s*)?royalty[- ]+free\b|\bstock\s+music\b|\bproduction\s+music\s+library\b"
    r")",
    re.I,
)

# Exact Bandcamp / metadata tags that indicate AI-generated content or non-music slop
_AI_SLOP_TAGS: frozenset[str] = frozenset(
    {
        "ai",
        "ai-generated",
        "ai-music",
        "ai-art",
        "ai-vocals",
        "ai-cover",
        "suno",
        "suno-ai",
        "sunoai",
        "udio",
        "udio-ai",
        "generative-ai",
        "artificial-intelligence",
        "llm",
        "asmr",
        "podcast",
        "audiobook",
        "spoken-word",
        "white-noise",
        "sleep-sounds",
        "nature-sounds",
        "rain-sounds",
        "binaural-beats",
        "meditation-music",
        "guided-meditation",
        "sound-effects",
        "sfx",
        "karaoke",
    }
)

# Non-music / noise / sleep / meditation / sped-up / karaoke / ringtone spam titles & artists
_NON_MUSIC_SPAM_RE = re.compile(
    r"(?:"
    r"\b(?:white|brown|pink|green|black)\s+noise\b|"
    r"\b(?:rain|ocean|thunder|waterfall|forest|fireplace|fan|vacuum|womb|cricket)\s+sounds?\b|"
    r"\b(?:sleep|sleeping|insomnia|lullaby|hypnosis|relaxing|study)\s+(?:music|sounds?|beats?|waves?|frequency)\b|"
    r"\bbinaural\s+beats?\b|\bsolfeggio\b|\b(?:174|285|396|417|432|528|639|741|852|963)\s*hz\b|"
    r"\bguided\s+meditation\b|\basmr\b|\baudiobook\b|\bpodcast\b|\bspoken\s+word\b|"
    r"\bkaraoke(?:\s+version)?\b|\bbacking\s+track\b|\btribute\s+to\b|"
    r"\bsped\s*up\b|\bslowed\s*(?:\+|&|and)?\s*reverb\b|\b8d\s+audio\b|\bnightcore\b|"
    r"\bringtone\b|\bsound\s+effects?\b|\bsfx\b|"
    r"\b(?:baby|dog|cat|pet)\s+(?:sleep|calming|relaxing)\s+music\b"
    r")",
    re.I,
)

# Curated diverse Bandcamp underground/indie discovery tags (24 tags across all genres)
BANDCAMP_DISCOVERY_TAGS: tuple[str, ...] = (
    "electronic",
    "ambient",
    "metal",
    "hip-hop-rap",
    "experimental",
    "indie",
    "jazz",
    "folk",
    "punk",
    "techno",
    "drum-and-bass",
    "house",
    "shoegaze",
    "post-rock",
    "synthwave",
    "noise",
    "vaporwave",
    "classical",
    "world",
    "r-b-soul",
    "reggae",
    "acoustic",
    "blues",
    "funk",
)

# Curated storefronts for iTunes Search API diversity
ITUNES_STOREFRONTS: tuple[str, ...] = (
    "us",
    "gb",
    "jp",
    "fr",
    "de",
    "br",
    "mx",
    "kr",
    "tw",
    "es",
    "ca",
    "au",
)


# ---------------------------------------------------------------------------
# Read-only SQLite Helper
# ---------------------------------------------------------------------------


def connect_sqlite_ro(path: str | Path) -> sqlite3.Connection:
    """Open a SQLite database strictly read-only (`?mode=ro`)."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"SQLite DB not found: {p}")
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=30.0)
    con.row_factory = sqlite3.Row
    return con


def _safe_table_names(con: sqlite3.Connection) -> set[str]:
    return {
        str(r[0])
        for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }


def _safe_table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in con.execute(f"PRAGMA table_info({table})").fetchall()}


# ---------------------------------------------------------------------------
# AI-Slop & Non-Music Filter
# ---------------------------------------------------------------------------


def ai_slop_or_spam_reason(
    artist: str | None,
    title: str | None,
    *,
    album: str | None = None,
    label: str | None = None,
    tags: Sequence[str] | None = None,
    source: str | None = None,
    duration_s: float | None = None,
) -> str | None:
    """Return a rejection reason if candidate looks like AI-slop, spam, or non-music; else `None`."""
    title_s = str(title or "").strip()
    artist_s = str(artist or "").strip()
    if not title_s or not artist_s:
        return "empty_artist_or_title"

    if is_spam_or_digest_title(title_s):
        return "spam_or_digest_title"

    # Check tags (Bandcamp / genre metadata)
    if tags:
        for tg in tags:
            tn = fold(str(tg)).replace(" ", "-").strip("-")
            if tn in _AI_SLOP_TAGS:
                return f"ai_or_spam_tag:{tn}"

    # Check AI-slop patterns across artist, title, album, label
    for field_name, val in (
        ("artist", artist_s),
        ("title", title_s),
        ("album", album or ""),
        ("label", label or ""),
    ):
        if not val:
            continue
        fval = fold(val)
        if _AI_SLOP_RE.search(fval):
            return f"ai_slop_{field_name}"
        if _NON_MUSIC_SPAM_RE.search(fval):
            return f"non_music_spam_{field_name}"

    # Reject Bandcamp DJ mixes / podcasts / super-short snippets
    if duration_s is not None and math.isfinite(float(duration_s)):
        d = float(duration_s)
        if d > 0.0 and d < 10.0:
            return "metadata_duration_too_short"
        if source == "bandcamp_preview":
            if d > 0.0 and d < 18.0:
                return "bandcamp_duration_too_short"
            if d > 1800.0:
                return "bandcamp_duration_mix_or_podcast"

    return None


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Blocklist (`bench_p6` + `ug1k` + `personal_library_v2` + MTT)
# ---------------------------------------------------------------------------


def _sha256_sorted_set(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for s in sorted(set(items)):
        h.update(s.encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class Wave4Blocklist:
    """Strict union leakage exclusion index built directly from primary read-only DBs + Wave-3 caches."""

    blocked_artists: set[str] = field(default_factory=set)
    blocked_artists_collapsed: set[str] = field(default_factory=set)
    blocked_ensemble_bases: set[str] = field(default_factory=set)
    blocked_artist_titles: set[str] = field(default_factory=set)  # "norm_artist|||norm_title"
    blocked_artist_mbids: set[str] = field(default_factory=set)
    blocked_recording_mbids: set[str] = field(default_factory=set)
    blocked_deezer_artist_ids: set[int] = field(default_factory=set)
    blocked_itunes_artist_ids: set[int] = field(default_factory=set)
    blocked_deezer_track_ids: set[int] = field(default_factory=set)
    blocked_itunes_track_ids: set[int] = field(default_factory=set)

    # Granular source sets for exact zero-overlap reporting
    p6_artists: set[str] = field(default_factory=set)
    p6_artist_titles: set[str] = field(default_factory=set)
    p6_deezer_track_ids: set[int] = field(default_factory=set)
    ug1k_artists: set[str] = field(default_factory=set)
    ug1k_artist_titles: set[str] = field(default_factory=set)
    ug1k_deezer_track_ids: set[int] = field(default_factory=set)
    ug1k_itunes_track_ids: set[int] = field(default_factory=set)
    personal_artists: set[str] = field(default_factory=set)
    personal_artist_titles: set[str] = field(default_factory=set)
    mtt_artists: set[str] = field(default_factory=set)
    mtt_artist_titles: set[str] = field(default_factory=set)

    # Extra alias clusters loaded from mb_cjk_aliases_cache.json & canonical entity clusters
    cjk_aliases_loaded: int = 0
    eval_canonical_clusters: int = 0
    built_utc: str = ""
    _tok_cache: dict[str, frozenset[str]] = field(default_factory=dict, repr=False, compare=False)

    def _add_artist_raw(
        self,
        artist_raw: str | None,
        title_raw: str | None = None,
        *,
        bucket_artists: set[str] | None = None,
        bucket_pairs: set[str] | None = None,
    ) -> None:
        a_key = str(artist_raw or "")
        toks = self._tok_cache.get(a_key)
        if toks is None:
            toks = frozenset(extract_leakage_artist_tokens(a_key, None, include_cjk_aliases=True))
            self._tok_cache[a_key] = toks
        if title_raw:
            t_toks = extract_leakage_artist_tokens(None, title_raw, include_cjk_aliases=True)
            all_toks = toks | t_toks if t_toks else toks
        else:
            all_toks = toks
        for tok in all_toks:
            if tok not in self.blocked_artists:
                self.blocked_artists.add(tok)
                ck = collapse_artist_key_safe(tok)
                if ck:
                    self.blocked_artists_collapsed.add(ck)
                eb = strip_ensemble_suffixes(tok)
                if eb:
                    self.blocked_ensemble_bases.add(eb)
            if bucket_artists is not None:
                bucket_artists.add(tok)
        if title_raw:
            nt = norm_title_nfkd(title_raw)
            if nt:
                for tok in all_toks:
                    pair = f"{tok}|||{nt}"
                    self.blocked_artist_titles.add(pair)
                    if bucket_pairs is not None:
                        bucket_pairs.add(pair)

    def _add_mbid(self, val: str | None, *, is_recording: bool = False) -> None:
        if not val:
            return
        s = str(val).strip().lower()
        if len(s) >= 32:
            if is_recording:
                self.blocked_recording_mbids.add(s)
            else:
                self.blocked_artist_mbids.add(s)

    def _add_int_id(self, val: Any, target: set[int]) -> int | None:
        if val is None or val == "":
            return None
        try:
            iv = int(val)
            if iv > 0:
                target.add(iv)
                return iv
        except (TypeError, ValueError):
            pass
        return None

    @classmethod
    def build_from_data_dir(
        cls,
        data_dir: str | Path,
        *,
        include_wave3_blocklist_json: bool = True,
        require_mtt: bool = True,
    ) -> Wave4Blocklist:
        """Build strict zero-leakage blocklist directly from read-only primary DBs (+ optional Wave-3 union).

        Fails CLOSED (`FileNotFoundError` / `RuntimeError`) if any required eval DB or blocklist file
        is missing, unreadable, malformed, or yields zero blocked artists.
        """
        ddir = Path(data_dir)
        p6_db = ddir / "bench_p6" / "corpus.sqlite"
        ug1k_db = ddir / "bench_underground_1k" / "corpus.sqlite"
        lib_db = ddir / "library.db"
        mtt_csv = ddir / "academic_suite" / "mtt" / "clip_info_final.csv"

        missing_req: list[str] = []
        for req_p in (p6_db, ug1k_db, lib_db):
            if not req_p.is_file():
                missing_req.append(str(req_p))
        if require_mtt and not mtt_csv.is_file():
            missing_req.append(str(mtt_csv))
        if missing_req:
            raise FileNotFoundError(
                f"FAIL-CLOSED: required eval leakage DB/file(s) missing: {missing_req}"
            )

        bl = cls(built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

        # Track eval entity rows for canonical artist cluster union-find
        canon_art_keys: list[str] = []
        canon_mbids: list[str | None] = []
        canon_dtids: list[int | None] = []
        canon_rows_meta: list[tuple[str, str | None, int | None, int | None, set[str]]] = []

        # 1. bench_p6/corpus.sqlite (STRICT ?mode=ro, closed via contextlib.closing)
        with contextlib.closing(connect_sqlite_ro(p6_db)) as con:
            tables = _safe_table_names(con)
            if "catalog_tracks" in tables:
                cols = _safe_table_columns(con, "catalog_tracks")
                q_cols = [
                    c
                    for c in (
                        "artist",
                        "norm_artist",
                        "title",
                        "norm_title",
                        "artist_mbid",
                        "recording_mbid",
                        "deezer_artist_id",
                        "deezer_track_id",
                        "itunes_track_id",
                    )
                    if c in cols
                ]
                for r in con.execute(f"SELECT {', '.join(q_cols)} FROM catalog_tracks"):
                    d = dict(r)
                    a_raw = d.get("artist") or d.get("norm_artist")
                    t_raw = d.get("title") or d.get("norm_title")
                    bl._add_artist_raw(
                        a_raw,
                        t_raw,
                        bucket_artists=bl.p6_artists,
                        bucket_pairs=bl.p6_artist_titles,
                    )
                    if d.get("norm_artist") and d.get("norm_artist") != a_raw:
                        bl._add_artist_raw(
                            d.get("norm_artist"),
                            d.get("norm_title") or t_raw,
                            bucket_artists=bl.p6_artists,
                            bucket_pairs=bl.p6_artist_titles,
                        )
                    bl._add_mbid(d.get("artist_mbid"), is_recording=False)
                    bl._add_mbid(d.get("recording_mbid"), is_recording=True)
                    daid = bl._add_int_id(d.get("deezer_artist_id"), bl.blocked_deezer_artist_ids)
                    dtid = bl._add_int_id(d.get("deezer_track_id"), bl.blocked_deezer_track_ids)
                    if dtid is not None:
                        bl.p6_deezer_track_ids.add(dtid)
                    bl._add_int_id(d.get("itunes_track_id"), bl.blocked_itunes_track_ids)
                    ak = norm_artist_nfkd(a_raw)
                    mb = str(d.get("artist_mbid") or "").strip().lower() or None
                    if ak or mb or dtid is not None:
                        canon_art_keys.append(ak or f"__p6_row_{len(canon_art_keys)}")
                        canon_mbids.append(mb)
                        canon_dtids.append(dtid)
                        canon_rows_meta.append((str(a_raw or ""), mb, dtid, daid, bl.p6_artists))
            if "raw_listens" in tables:
                cols = _safe_table_columns(con, "raw_listens")
                q_cols = [
                    c
                    for c in (
                        "artist",
                        "norm_artist",
                        "title",
                        "norm_title",
                        "artist_mbid",
                        "recording_mbid",
                    )
                    if c in cols
                ]
                if q_cols:
                    for r in con.execute(f"SELECT DISTINCT {', '.join(q_cols)} FROM raw_listens"):
                        d = dict(r)
                        bl._add_artist_raw(
                            d.get("artist") or d.get("norm_artist"),
                            d.get("title") or d.get("norm_title"),
                            bucket_artists=bl.p6_artists,
                            bucket_pairs=bl.p6_artist_titles,
                        )
                        bl._add_mbid(d.get("artist_mbid"), is_recording=False)
                        bl._add_mbid(d.get("recording_mbid"), is_recording=True)
            if "artist_deezer_cache" in tables:
                cols = _safe_table_columns(con, "artist_deezer_cache")
                q_cols = [
                    c for c in ("norm_artist", "deezer_name", "deezer_artist_id") if c in cols
                ]
                if q_cols:
                    for r in con.execute(f"SELECT {', '.join(q_cols)} FROM artist_deezer_cache"):
                        d = dict(r)
                        bl._add_artist_raw(d.get("norm_artist"), bucket_artists=bl.p6_artists)
                        bl._add_artist_raw(d.get("deezer_name"), bucket_artists=bl.p6_artists)
                        bl._add_int_id(d.get("deezer_artist_id"), bl.blocked_deezer_artist_ids)

        # 2. bench_underground_1k/corpus.sqlite (STRICT ?mode=ro, closed via contextlib.closing)
        with contextlib.closing(connect_sqlite_ro(ug1k_db)) as con:
            tables = _safe_table_names(con)
            if "catalog_tracks" in tables:
                cols = _safe_table_columns(con, "catalog_tracks")
                q_cols = [
                    c
                    for c in (
                        "artist",
                        "norm_artist",
                        "title",
                        "norm_title",
                        "artist_mbid",
                        "recording_mbid",
                        "deezer_artist_id",
                        "deezer_track_id",
                        "itunes_track_id",
                    )
                    if c in cols
                ]
                for r in con.execute(f"SELECT {', '.join(q_cols)} FROM catalog_tracks"):
                    d = dict(r)
                    a_raw = d.get("artist") or d.get("norm_artist")
                    t_raw = d.get("title") or d.get("norm_title")
                    bl._add_artist_raw(
                        a_raw,
                        t_raw,
                        bucket_artists=bl.ug1k_artists,
                        bucket_pairs=bl.ug1k_artist_titles,
                    )
                    if d.get("norm_artist") and d.get("norm_artist") != a_raw:
                        bl._add_artist_raw(
                            d.get("norm_artist"),
                            d.get("norm_title") or t_raw,
                            bucket_artists=bl.ug1k_artists,
                            bucket_pairs=bl.ug1k_artist_titles,
                        )
                    bl._add_mbid(d.get("artist_mbid"), is_recording=False)
                    bl._add_mbid(d.get("recording_mbid"), is_recording=True)
                    daid = bl._add_int_id(d.get("deezer_artist_id"), bl.blocked_deezer_artist_ids)
                    dtid = bl._add_int_id(d.get("deezer_track_id"), bl.blocked_deezer_track_ids)
                    if dtid is not None:
                        bl.ug1k_deezer_track_ids.add(dtid)
                    itid = bl._add_int_id(d.get("itunes_track_id"), bl.blocked_itunes_track_ids)
                    if itid is not None:
                        bl.ug1k_itunes_track_ids.add(itid)
                    ak = norm_artist_nfkd(a_raw)
                    mb = str(d.get("artist_mbid") or "").strip().lower() or None
                    if ak or mb or dtid is not None:
                        canon_art_keys.append(ak or f"__ug1k_row_{len(canon_art_keys)}")
                        canon_mbids.append(mb)
                        canon_dtids.append(dtid)
                        canon_rows_meta.append((str(a_raw or ""), mb, dtid, daid, bl.ug1k_artists))
            if "artist_deezer_meta" in tables:
                cols = _safe_table_columns(con, "artist_deezer_meta")
                q_cols = [
                    c for c in ("norm_artist", "deezer_name", "deezer_artist_id") if c in cols
                ]
                if q_cols:
                    for r in con.execute(f"SELECT {', '.join(q_cols)} FROM artist_deezer_meta"):
                        d = dict(r)
                        bl._add_artist_raw(d.get("norm_artist"), bucket_artists=bl.ug1k_artists)
                        bl._add_artist_raw(d.get("deezer_name"), bucket_artists=bl.ug1k_artists)
                        bl._add_int_id(d.get("deezer_artist_id"), bl.blocked_deezer_artist_ids)

        # Canonicalize eval artist entities sharing `artist_mbid` or `deezer_track_id`
        if canon_art_keys:
            key_to_int: dict[str, int] = {}
            art_arr = np.empty(len(canon_art_keys), dtype=np.int64)
            for idx, ak in enumerate(canon_art_keys):
                aid = key_to_int.get(ak)
                if aid is None:
                    aid = len(key_to_int)
                    key_to_int[ak] = aid
                art_arr[idx] = aid
            canon_ids = canonicalize_entity_artist_ids(
                art_arr,
                artist_mbids=canon_mbids,
                deezer_track_ids=canon_dtids,
            )
            bl.eval_canonical_clusters = int(len(np.unique(canon_ids)))
            # Propagate suite membership across merged canonical artist clusters
            cluster_suites: dict[int, list[set[str]]] = {}
            cluster_names: dict[int, set[str]] = {}
            for idx, cid_np in enumerate(canon_ids):
                cid = int(cid_np)
                a_raw, _mb, _dtid, _daid, suite_set = canon_rows_meta[idx]
                cluster_suites.setdefault(cid, []).append(suite_set)
                if a_raw:
                    cluster_names.setdefault(cid, set()).add(a_raw)
            for cid, names in cluster_names.items():
                if len(names) > 1:
                    uniq_suites: list[set[str]] = []
                    for ss in cluster_suites[cid]:
                        if all(ss is not u for u in uniq_suites):
                            uniq_suites.append(ss)
                    for nm in names:
                        for ss in uniq_suites:
                            bl._add_artist_raw(nm, bucket_artists=ss)

        # 3. personal_library_v2 / data/library.db (ALL tables, STRICT ?mode=ro)
        with contextlib.closing(connect_sqlite_ro(lib_db)) as con:
            tables = _safe_table_names(con)
            for tbl in (
                "tracks",
                "quodlibet_tracks",
                "ytm_plays",
                "spotify_plays",
                "listenbrainz_listens",
                "candidates",
                "lastfm_scrobbles",
            ):
                if tbl not in tables:
                    continue
                cols = _safe_table_columns(con, tbl)
                q_cols = [
                    c
                    for c in (
                        "artist",
                        "album_artist",
                        "norm_artist",
                        "title",
                        "norm_title",
                        "mb_artist_id",
                        "mb_track_id",
                        "recording_mbid",
                        "mbid",
                        "link",
                        "query",
                    )
                    if c in cols
                ]
                if not q_cols:
                    continue
                for r in con.execute(f"SELECT {', '.join(q_cols)} FROM {tbl}"):
                    d = dict(r)
                    t_raw = d.get("title") or d.get("norm_title")
                    for a_col in ("artist", "album_artist", "norm_artist"):
                        if d.get(a_col):
                            bl._add_artist_raw(
                                d.get(a_col),
                                t_raw,
                                bucket_artists=bl.personal_artists,
                                bucket_pairs=bl.personal_artist_titles,
                            )
                    for url_slug in extract_url_artist_slugs(d.get("link"), d.get("query")):
                        bl._add_artist_raw(url_slug, bucket_artists=bl.personal_artists)
                    bl._add_mbid(d.get("mb_artist_id"), is_recording=False)
                    bl._add_mbid(d.get("mb_track_id"), is_recording=True)
                    bl._add_mbid(d.get("recording_mbid"), is_recording=True)
                    bl._add_mbid(d.get("mbid"), is_recording=True)

            if "lb_similar_artists" in tables:
                cols = _safe_table_columns(con, "lb_similar_artists")
                q_cols = [
                    c
                    for c in ("ref_artist", "sim_artist", "ref_mbid", "sim_mbid")
                    if c in cols
                ]
                if q_cols:
                    for r in con.execute(f"SELECT {', '.join(q_cols)} FROM lb_similar_artists"):
                        d = dict(r)
                        bl._add_artist_raw(d.get("ref_artist"), bucket_artists=bl.personal_artists)
                        bl._add_artist_raw(d.get("sim_artist"), bucket_artists=bl.personal_artists)
                        bl._add_mbid(d.get("ref_mbid"), is_recording=False)
                        bl._add_mbid(d.get("sim_mbid"), is_recording=False)

            if "lb_similar_recordings" in tables:
                cols = _safe_table_columns(con, "lb_similar_recordings")
                q_cols = [
                    c
                    for c in (
                        "ref_artist",
                        "ref_title",
                        "sim_artist",
                        "sim_title",
                        "ref_mbid",
                        "sim_mbid",
                    )
                    if c in cols
                ]
                if q_cols:
                    for r in con.execute(f"SELECT {', '.join(q_cols)} FROM lb_similar_recordings"):
                        d = dict(r)
                        bl._add_artist_raw(
                            d.get("ref_artist"),
                            d.get("ref_title"),
                            bucket_artists=bl.personal_artists,
                            bucket_pairs=bl.personal_artist_titles,
                        )
                        bl._add_artist_raw(
                            d.get("sim_artist"),
                            d.get("sim_title"),
                            bucket_artists=bl.personal_artists,
                            bucket_pairs=bl.personal_artist_titles,
                        )
                        bl._add_mbid(d.get("ref_mbid"), is_recording=True)
                        bl._add_mbid(d.get("sim_mbid"), is_recording=True)

        # 4. MagnaTagATune eval split
        if mtt_csv.is_file():
            with mtt_csv.open("r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    bl._add_artist_raw(
                        row.get("artist"),
                        row.get("title"),
                        bucket_artists=bl.mtt_artists,
                        bucket_pairs=bl.mtt_artist_titles,
                    )

        # 5. Union with pre-built Wave-3 blocklists & CJK MBID alias cache (FAIL CLOSED when enabled)
        if include_wave3_blocklist_json:
            cjk_cache = ddir / "wave3_vocal_boost" / "mb_cjk_aliases_cache.json"
            if not cjk_cache.is_file():
                raise FileNotFoundError(
                    f"FAIL-CLOSED: required CJK alias cache missing: {cjk_cache}"
                )
            try:
                cjk_doc = json.loads(cjk_cache.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"FAIL-CLOSED: failed to parse CJK alias cache {cjk_cache}: {exc}") from exc
            if not isinstance(cjk_doc, dict):
                raise RuntimeError(f"FAIL-CLOSED: malformed CJK alias cache (expected dict): {cjk_cache}")
            for mbid, entry in cjk_doc.items():
                bl._add_mbid(mbid, is_recording=False)
                if isinstance(entry, dict):
                    for alias in entry.get("aliases") or []:
                        bl._add_artist_raw(alias)
                        bl.cjk_aliases_loaded += 1
                    for nm in (entry.get("name"), entry.get("sort_name")):
                        if nm:
                            bl._add_artist_raw(nm)
                    for did in entry.get("deezer_artist_ids") or []:
                        bl._add_int_id(did, bl.blocked_deezer_artist_ids)
                    for iid in entry.get("itunes_artist_ids") or []:
                        bl._add_int_id(iid, bl.blocked_itunes_artist_ids)

            for bl_rel in (
                "wave3_vocal_boost/wave3_vocal_boost_blocklist.json",
                "wave3_dataprep/wave3_blocklist.json",
            ):
                bl_path = ddir / bl_rel
                if not bl_path.is_file():
                    raise FileNotFoundError(
                        f"FAIL-CLOSED: required Wave-3 blocklist missing: {bl_path}"
                    )
                try:
                    doc = json.loads(bl_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise RuntimeError(f"FAIL-CLOSED: failed to parse Wave-3 blocklist {bl_path}: {exc}") from exc
                if not isinstance(doc, dict):
                    raise RuntimeError(f"FAIL-CLOSED: malformed Wave-3 blocklist (expected dict): {bl_path}")
                for k in ("blocked_artists", "audio_blocked_artists", "p6_held_r6_artists", "ug1k_catalog_artists"):
                    for a in doc.get(k) or []:
                        na = norm_artist_nfkd(a)
                        if na:
                            bl.blocked_artists.add(na)
                            ck = collapse_artist_key_safe(na)
                            if ck:
                                bl.blocked_artists_collapsed.add(ck)
                            eb = strip_ensemble_suffixes(na)
                            if eb:
                                bl.blocked_ensemble_bases.add(eb)
                            for cjk_al in expand_cjk_romaji_aliases(na):
                                bl.blocked_artists.add(cjk_al)
                                ck2 = collapse_artist_key_safe(cjk_al)
                                if ck2:
                                    bl.blocked_artists_collapsed.add(ck2)
                for ck in doc.get("blocked_artists_collapsed") or []:
                    if ck:
                        bl.blocked_artists_collapsed.add(str(ck))
                for eb in doc.get("blocked_ensemble_bases") or []:
                    neb = norm_artist_nfkd(eb)
                    if neb:
                        bl.blocked_ensemble_bases.add(neb)
                for k in (
                    "blocked_artist_titles",
                    "audio_blocked_artist_titles",
                    "p6_held_r6_artist_titles",
                    "ug1k_catalog_artist_titles",
                ):
                    for pair in doc.get(k) or []:
                        if isinstance(pair, str) and "|||" in pair:
                            # Audit #6 P0-9: NFKD-fold ingested artist|||title pairs to match block_reason()
                            raw_a, raw_t = pair.split("|||", 1)
                            na_p = norm_artist_nfkd(raw_a)
                            nt_p = norm_title_nfkd(raw_t)
                            if na_p and nt_p:
                                bl.blocked_artist_titles.add(f"{na_p}|||{nt_p}")
                            bl.blocked_artist_titles.add(pair)
                for k in ("blocked_artist_mbids", "audio_blocked_art_mbids"):
                    for mb in doc.get(k) or []:
                        bl._add_mbid(mb, is_recording=False)
                for k in ("blocked_recording_mbids", "audio_blocked_rec_mbids"):
                    for mb in doc.get(k) or []:
                        bl._add_mbid(mb, is_recording=True)
                for did in doc.get("blocked_deezer_artist_ids") or []:
                    bl._add_int_id(did, bl.blocked_deezer_artist_ids)
                for iid in doc.get("blocked_itunes_artist_ids") or []:
                    bl._add_int_id(iid, bl.blocked_itunes_artist_ids)
                for dtid in doc.get("blocked_deezer_track_ids") or []:
                    bl._add_int_id(dtid, bl.blocked_deezer_track_ids)
                for itid in doc.get("blocked_itunes_track_ids") or []:
                    bl._add_int_id(itid, bl.blocked_itunes_track_ids)

        # Close blocked_artists under extract_leakage_artist_tokens (1 extra pass) and ensemble bases
        # so Wave4Blocklist matches `leakage_gate.load_blocklist_sets` exactly.
        extra_bl_artists: set[str] = set()
        for a in list(bl.blocked_artists):
            eb = strip_ensemble_suffixes(a)
            if eb:
                bl.blocked_ensemble_bases.add(eb)
            for tok in extract_leakage_artist_tokens(a, None, include_cjk_aliases=True):
                if tok and tok not in bl.blocked_artists:
                    extra_bl_artists.add(tok)
        for tok in extra_bl_artists:
            bl.blocked_artists.add(tok)
            ck = collapse_artist_key_safe(tok)
            if ck:
                bl.blocked_artists_collapsed.add(ck)
            eb = strip_ensemble_suffixes(tok)
            if eb:
                bl.blocked_ensemble_bases.add(eb)

        # er6_a080: close collapsed-key gaps so glued/trailing-stopword name variants
        # (e.g. "TheWeeknd" / "Weeknd The" vs blocked "The Weeknd" -> token "weeknd")
        # and ensemble bases cannot bypass Wave4Blocklist.
        for tok in list(bl.blocked_artists):
            ck = collapse_artist_key_safe(tok)
            if ck:
                bl.blocked_artists_collapsed.add("the" + ck)
                bl.blocked_artists_collapsed.add(ck + "the")
        for eb in list(bl.blocked_ensemble_bases):
            ck = collapse_artist_key_safe(eb)
            if ck:
                bl.blocked_artists_collapsed.add(ck)

        if not bl.blocked_artists:
            raise RuntimeError(
                f"FAIL-CLOSED: Wave4Blocklist built from {ddir} contains 0 blocked artists"
            )

        bl._tok_cache.clear()
        return bl

    def block_reason(
        self,
        artist: str | None,
        title: str | None = None,
        *,
        track_id: str | None = None,
        deezer_track_id: int | str | None = None,
        itunes_track_id: int | str | None = None,
        artist_mbid: str | None = None,
        recording_mbid: str | None = None,
        deezer_artist_id: int | str | None = None,
        itunes_artist_id: int | str | None = None,
        item_url: str | None = None,
        source_seed: str | None = None,
        extra_artists: Sequence[str] | None = None,
    ) -> str | None:
        """Return non-None block reason if candidate overlaps ANY excluded artist/track/ID."""
        dtid_val = deezer_track_id
        if dtid_val is None and track_id:
            dtid_val = _extract_platform_track_id({"track_id": track_id}, "deezer_track_id", "deezer:", "dz_")
        if dtid_val is not None and dtid_val != "":
            try:
                if int(dtid_val) in self.blocked_deezer_track_ids:
                    return f"blocked_deezer_track_id:{dtid_val}"
            except (TypeError, ValueError):
                pass

        itid_val = itunes_track_id
        if itid_val is None and track_id:
            itid_val = _extract_platform_track_id({"track_id": track_id}, "itunes_track_id", "itunes:", "it_")
        if itid_val is not None and itid_val != "":
            try:
                if int(itid_val) in self.blocked_itunes_track_ids:
                    return f"blocked_itunes_track_id:{itid_val}"
            except (TypeError, ValueError):
                pass

        if deezer_artist_id is not None and deezer_artist_id != "":
            try:
                if int(deezer_artist_id) in self.blocked_deezer_artist_ids:
                    return f"blocked_deezer_artist_id:{deezer_artist_id}"
            except (TypeError, ValueError):
                pass
        if itunes_artist_id is not None and itunes_artist_id != "":
            try:
                if int(itunes_artist_id) in self.blocked_itunes_artist_ids:
                    return f"blocked_itunes_artist_id:{itunes_artist_id}"
            except (TypeError, ValueError):
                pass
        if artist_mbid and str(artist_mbid).strip().lower() in self.blocked_artist_mbids:
            return f"blocked_artist_mbid:{artist_mbid}"
        if recording_mbid and str(recording_mbid).strip().lower() in self.blocked_recording_mbids:
            return f"blocked_recording_mbid:{recording_mbid}"

        tokens = extract_leakage_artist_tokens(artist, title, include_cjk_aliases=True)
        # Match `leakage_gate._extract_row_artist_candidates` & `verify_manifest_zero_overlap`:
        # also expand normalized artist/title, 2nd-hop CJK romaji aliases, and ensemble-stripped stems
        # so harvest and verify enforce the exact same fail-closed boundary.
        na_src = norm_artist_nfkd(artist)
        nt_src = norm_title_nfkd(title) if title else None
        if na_src:
            tokens.add(na_src)
            tokens.update(extract_leakage_artist_tokens(na_src, nt_src, include_cjk_aliases=True))
        if nt_src:
            tokens.update(extract_leakage_artist_tokens(None, nt_src, include_cjk_aliases=True))
        for ea in extra_artists or ():
            if ea:
                tokens.update(extract_leakage_artist_tokens(ea, None, include_cjk_aliases=True))
        for slug in extract_url_artist_slugs(item_url, source_seed):
            tokens.update(extract_leakage_artist_tokens(slug, None, include_cjk_aliases=True))
        for tok in list(tokens):
            for cjk_al in expand_cjk_romaji_aliases(tok):
                if cjk_al:
                    tokens.add(cjk_al)
            for sub_tok in extract_leakage_artist_tokens(tok, None, include_cjk_aliases=True):
                if sub_tok:
                    tokens.add(sub_tok)

        for tok in tokens:
            if tok in self.blocked_artists:
                return f"blocked_artist:{tok}"
            if tok in self.blocked_ensemble_bases:
                return f"blocked_ensemble_artist:{tok}"
            eb = strip_ensemble_suffixes(tok)
            if eb and (eb in self.blocked_artists or eb in self.blocked_ensemble_bases):
                return f"blocked_ensemble_artist:{eb}"
            ck = collapse_artist_key_safe(tok)
            if ck and ck in self.blocked_artists_collapsed:
                return f"blocked_artist_collapsed:{ck}"

        if title:
            nt = norm_title_nfkd(title)
            if nt:
                for tok in tokens:
                    pair = f"{tok}|||{nt}"
                    if pair in self.blocked_artist_titles:
                        return f"blocked_artist_title:{pair}"

        return None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "wave4_blocklist_summary_v1",
            "built_utc": self.built_utc,
            "counts": {
                "union_blocked_artists": len(self.blocked_artists),
                "union_blocked_artists_collapsed": len(self.blocked_artists_collapsed),
                "union_blocked_ensemble_bases": len(self.blocked_ensemble_bases),
                "union_blocked_artist_titles": len(self.blocked_artist_titles),
                "union_blocked_artist_mbids": len(self.blocked_artist_mbids),
                "union_blocked_recording_mbids": len(self.blocked_recording_mbids),
                "union_blocked_deezer_artist_ids": len(self.blocked_deezer_artist_ids),
                "union_blocked_itunes_artist_ids": len(self.blocked_itunes_artist_ids),
                "union_blocked_deezer_track_ids": len(self.blocked_deezer_track_ids),
                "union_blocked_itunes_track_ids": len(self.blocked_itunes_track_ids),
                "eval_canonical_clusters": self.eval_canonical_clusters,
                "bench_p6_artists": len(self.p6_artists),
                "bench_p6_artist_titles": len(self.p6_artist_titles),
                "bench_p6_deezer_track_ids": len(self.p6_deezer_track_ids),
                "ug1k_artists": len(self.ug1k_artists),
                "ug1k_artist_titles": len(self.ug1k_artist_titles),
                "ug1k_deezer_track_ids": len(self.ug1k_deezer_track_ids),
                "ug1k_itunes_track_ids": len(self.ug1k_itunes_track_ids),
                "personal_library_v2_artists": len(self.personal_artists),
                "personal_library_v2_artist_titles": len(self.personal_artist_titles),
                "mtt_artists": len(self.mtt_artists),
                "cjk_aliases_loaded": self.cjk_aliases_loaded,
            },
            "checksums_sha256": {
                "union_blocked_artists": _sha256_sorted_set(self.blocked_artists),
                "union_blocked_artists_collapsed": _sha256_sorted_set(self.blocked_artists_collapsed),
                "union_blocked_artist_titles": _sha256_sorted_set(self.blocked_artist_titles),
            },
        }

    def save_json(self, path: str | Path) -> Path:
        """Persist in `leakage_gate.assert_zero_eval_overlap`-compatible JSON schema."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema_version": "wave4_blocklist_v1",
            "built_utc": self.built_utc,
            "blocked_artists": sorted(self.blocked_artists),
            "audio_blocked_artists": sorted(self.blocked_artists),
            "blocked_artists_collapsed": sorted(self.blocked_artists_collapsed),
            "blocked_ensemble_bases": sorted(self.blocked_ensemble_bases),
            "blocked_artist_titles": sorted(self.blocked_artist_titles),
            "audio_blocked_artist_titles": sorted(self.blocked_artist_titles),
            "blocked_artist_mbids": sorted(self.blocked_artist_mbids),
            "blocked_recording_mbids": sorted(self.blocked_recording_mbids),
            "blocked_deezer_artist_ids": sorted(self.blocked_deezer_artist_ids),
            "blocked_itunes_artist_ids": sorted(self.blocked_itunes_artist_ids),
            "blocked_deezer_track_ids": sorted(self.blocked_deezer_track_ids),
            "blocked_itunes_track_ids": sorted(self.blocked_itunes_track_ids),
        }
        tmp = dst.with_name(f".tmp_{os.getpid()}_{dst.name}")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.replace(tmp, dst)
        return dst


def _canonical_cluster_block_reasons(
    rows: Sequence[dict[str, Any]],
    direct_reasons: Sequence[str | None],
) -> dict[int, str]:
    """Propagate direct eval hits across canonical artist clusters via `canonicalize_entity_artist_ids`.

    If ANY track of an artist cluster collides with an eval `deezer_track_id`, `artist_mbid`,
    `deezer_artist_id`, or artist name, every track in the same canonical entity cluster is
    marked blocked so sibling tracks by the same entity cannot survive pruning.
    """
    n = len(rows)
    if n == 0 or not any(r is not None for r in direct_reasons):
        return {}
    key_to_int: dict[str, int] = {}
    arts = np.empty(n, dtype=np.int64)
    mbids: list[str | None] = []
    dtids: list[int | None] = []
    for i, row in enumerate(rows):
        daid = row.get("deezer_artist_id")
        pa = str(row.get("primary_artist") or norm_artist_nfkd(row.get("artist_raw") or row.get("norm_artist")) or "")
        key = f"dz_a:{daid}" if daid else (f"pa:{pa}" if pa else f"row:{i}")
        aid = key_to_int.get(key)
        if aid is None:
            aid = len(key_to_int)
            key_to_int[key] = aid
        arts[i] = aid
        mb = str(row.get("artist_mbid") or "").strip().lower() or None
        mbids.append(mb)
        dt_str = _extract_platform_track_id(row, "deezer_track_id", "deezer:", "dz_")
        dtids.append(int(dt_str) if dt_str and dt_str.isdigit() else None)

    cids = canonicalize_entity_artist_ids(arts, artist_mbids=mbids, deezer_track_ids=dtids)
    tainted_clusters: dict[int, str] = {}
    for i, rsn in enumerate(direct_reasons):
        if rsn is not None:
            tainted_clusters.setdefault(int(cids[i]), rsn)

    propagated: dict[int, str] = {}
    for i, rsn in enumerate(direct_reasons):
        if rsn is None:
            tr = tainted_clusters.get(int(cids[i]))
            if tr is not None:
                propagated[i] = f"blocked_canonical_artist_cluster:{tr}"
    return propagated


def verify_manifest_zero_overlap(
    rows: Sequence[dict[str, Any]],
    *,
    data_dir: str | Path | None = None,
    blocklist: Wave4Blocklist | None = None,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Programmatically verify `zero_track_overlap == 0` AND `zero_artist_overlap == 0`.

    Always rebuilds from primary read-only DBs if `blocklist is None` (never trusts cached booleans).
    Propagates hits across canonical artist clusters via `canonicalize_entity_artist_ids`.
    Raises `ZeroLeakageViolationError` on any overlap when `fail_closed=True`.
    """
    if blocklist is None:
        if data_dir is None:
            raise ValueError("Must supply either data_dir or blocklist for zero-overlap verification")
        blocklist = Wave4Blocklist.build_from_data_dir(data_dir, include_wave3_blocklist_json=True)

    artist_overlaps: list[dict[str, Any]] = []
    track_overlaps: list[dict[str, Any]] = []
    per_suite = {
        "bench_p6_artist_overlap": 0,
        "bench_p6_track_overlap": 0,
        "ug1k_artist_overlap": 0,
        "ug1k_track_overlap": 0,
        "personal_library_v2_artist_overlap": 0,
        "personal_library_v2_track_overlap": 0,
    }

    direct_reasons: list[str | None] = []
    row_toks_list: list[tuple[set[str], str]] = []

    for row in rows:
        a_raw = row.get("artist_raw") or row.get("norm_artist") or ""
        t_raw = row.get("title_raw") or row.get("norm_title") or ""
        extra_arts = row.get("artist_tokens") if isinstance(row.get("artist_tokens"), list) else None
        dt_str = _extract_platform_track_id(row, "deezer_track_id", "deezer:", "dz_")
        it_str = _extract_platform_track_id(row, "itunes_track_id", "itunes:", "it_")
        reason = blocklist.block_reason(
            a_raw,
            t_raw,
            track_id=row.get("track_id"),
            deezer_track_id=dt_str,
            itunes_track_id=it_str,
            artist_mbid=row.get("artist_mbid"),
            recording_mbid=row.get("recording_mbid"),
            deezer_artist_id=row.get("deezer_artist_id"),
            itunes_artist_id=row.get("itunes_artist_id"),
            item_url=row.get("item_url") or row.get("band_url"),
            source_seed=row.get("source_seed"),
            extra_artists=extra_arts,
        )
        direct_reasons.append(reason)

        toks = extract_leakage_artist_tokens(a_raw, t_raw, include_cjk_aliases=True)
        for ea in extra_arts or ():
            toks.update(extract_leakage_artist_tokens(ea, None, include_cjk_aliases=True))
        for slug in extract_url_artist_slugs(row.get("item_url") or row.get("band_url"), row.get("source_seed")):
            toks.update(extract_leakage_artist_tokens(slug, None, include_cjk_aliases=True))
        for tk in list(toks):
            eb = strip_ensemble_suffixes(tk)
            if eb:
                toks.add(eb)
        nt = norm_title_nfkd(t_raw)
        row_toks_list.append((toks, nt))

        # Granular suite checks
        if toks & blocklist.p6_artists:
            per_suite["bench_p6_artist_overlap"] += 1
        if (dt_str and int(dt_str) in blocklist.p6_deezer_track_ids) or (
            nt and any(f"{tk}|||{nt}" in blocklist.p6_artist_titles for tk in toks)
        ):
            per_suite["bench_p6_track_overlap"] += 1
        if toks & blocklist.ug1k_artists:
            per_suite["ug1k_artist_overlap"] += 1
        if (
            (dt_str and int(dt_str) in blocklist.ug1k_deezer_track_ids)
            or (it_str and int(it_str) in blocklist.ug1k_itunes_track_ids)
            or (nt and any(f"{tk}|||{nt}" in blocklist.ug1k_artist_titles for tk in toks))
        ):
            per_suite["ug1k_track_overlap"] += 1
        if toks & blocklist.personal_artists:
            per_suite["personal_library_v2_artist_overlap"] += 1
        if nt and any(f"{tk}|||{nt}" in blocklist.personal_artist_titles for tk in toks):
            per_suite["personal_library_v2_track_overlap"] += 1

    canon_prop = _canonical_cluster_block_reasons(rows, direct_reasons)

    for idx, row in enumerate(rows):
        reason = direct_reasons[idx] or canon_prop.get(idx)
        if reason is not None:
            a_raw = row.get("artist_raw") or row.get("norm_artist") or ""
            t_raw = row.get("title_raw") or row.get("norm_title") or ""
            toks, nt = row_toks_list[idx]
            entry = {
                "track_id": row.get("track_id"),
                "artist": a_raw,
                "title": t_raw,
                "reason": reason,
            }
            if reason.startswith(
                (
                    "blocked_artist_title:",
                    "blocked_recording_mbid:",
                    "blocked_deezer_track_id:",
                    "blocked_itunes_track_id:",
                )
            ):
                track_overlaps.append(entry)
            else:
                artist_overlaps.append(entry)
                if nt and any(f"{tk}|||{nt}" in blocklist.blocked_artist_titles for tk in toks):
                    track_overlaps.append(entry)

    report = {
        "ok": len(artist_overlaps) == 0 and len(track_overlaps) == 0,
        "rows_checked": len(rows),
        "zero_artist_overlap": len(artist_overlaps),
        "zero_track_overlap": len(track_overlaps),
        **per_suite,
        "sample_artist_overlaps": artist_overlaps[:10],
        "sample_track_overlaps": track_overlaps[:10],
    }
    if fail_closed and not report["ok"]:
        raise ZeroLeakageViolationError(
            f"Wave-4 zero-leakage gate FAILED: artist_overlap={len(artist_overlaps)}, "
            f"track_overlap={len(track_overlaps)}, samples={artist_overlaps[:3] + track_overlaps[:3]}"
        )
    return report


# ---------------------------------------------------------------------------
# Wave-3 + Wave-4 Deduplication Index (ID + Metadata + 64-bit Fingerprint)
# ---------------------------------------------------------------------------


class Wave3DedupIndex:
    """Thread-safe dedup index against existing Wave-3 manifests and already-packed Wave-4 rows."""

    def __init__(self, *, fp_max_hamming: int = 4) -> None:
        self.fp_max_hamming = int(fp_max_hamming)
        self.track_ids: set[str] = set()
        self.stems: set[str] = set()
        self.artist_titles: set[tuple[str, str]] = set()
        self.collapsed_artist_titles: set[tuple[str, str]] = set()
        self.fp_buckets: dict[tuple[int, int], list[int]] = {}
        self._lock = threading.Lock()

    def load_manifest_jsonl(self, path: str | Path) -> int:
        p = Path(path)
        if not p.is_file():
            return 0
        n = 0
        n_no_fp = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                fp_hex = row.get("fingerprint")
                if not fp_hex or len(str(fp_hex)) != 16:
                    n_no_fp += 1
                self.add(
                    track_id=row.get("track_id"),
                    stem=row.get("stem"),
                    artist=row.get("artist_raw") or row.get("norm_artist"),
                    title=row.get("title_raw") or row.get("norm_title"),
                    fingerprint_hex=fp_hex,
                )
                n += 1
        if n_no_fp:
            raise RuntimeError(
                f"FAIL-CLOSED: {n_no_fp}/{n} rows in {p} lack a 16-hex 'fingerprint'; "
                "audio-fingerprint dedup (Wave3DedupIndex.fp_buckets) would be silently "
                "disabled for these tracks; backfill 'fingerprint' in the manifest."
            )
        return n

    def add(
        self,
        *,
        track_id: str | None = None,
        stem: str | None = None,
        artist: str | None = None,
        title: str | None = None,
        fingerprint_hex: str | None = None,
    ) -> None:
        na = norm_artist_nfkd(artist)
        nt = norm_title_nfkd(title)
        ck = collapse_artist_key_safe(na)
        fp_int: int | None = None
        if fingerprint_hex and len(str(fingerprint_hex)) == 16:
            try:
                fp_int = int(str(fingerprint_hex), 16)
            except ValueError:
                fp_int = None

        with self._lock:
            if track_id:
                self.track_ids.add(str(track_id))
            if stem:
                self.stems.add(str(stem))
            if na and nt and len(nt) > 2 and nt not in GENERIC_PLACEHOLDER_TITLES:
                self.artist_titles.add((na, nt))
                if ck:
                    self.collapsed_artist_titles.add((ck, nt))
            if fp_int is not None:
                for bkey in _fp_pigeonhole_keys(fp_int):
                    self.fp_buckets.setdefault(bkey, []).append(fp_int)

    def metadata_dup_reason(
        self,
        *,
        track_id: str | None = None,
        stem: str | None = None,
        artist: str | None = None,
        title: str | None = None,
    ) -> str | None:
        na = norm_artist_nfkd(artist)
        nt = norm_title_nfkd(title)
        ck = collapse_artist_key_safe(na)
        with self._lock:
            if track_id and str(track_id) in self.track_ids:
                return "dup_track_id"
            if stem and str(stem) in self.stems:
                return "dup_stem"
            if na and nt and len(nt) > 2 and nt not in GENERIC_PLACEHOLDER_TITLES:
                if (na, nt) in self.artist_titles:
                    return "dup_artist_title"
                if ck and (ck, nt) in self.collapsed_artist_titles:
                    return "dup_collapsed_artist_title"
        return None

    def fingerprint_dup_reason(self, fingerprint_hex: str | None) -> str | None:
        if not fingerprint_hex or len(str(fingerprint_hex)) != 16:
            return None
        try:
            fp_int = int(str(fingerprint_hex), 16)
        except ValueError:
            return None
        with self._lock:
            seen_candidates: set[int] = set()
            for bkey in _fp_pigeonhole_keys(fp_int):
                for other in self.fp_buckets.get(bkey, ()):
                    if other in seen_candidates:
                        continue
                    seen_candidates.add(other)
                    if (fp_int ^ other).bit_count() <= self.fp_max_hamming:
                        return "dup_audio_fingerprint"
        return None


# ---------------------------------------------------------------------------
# Audio Decode, DSP Hygiene, -18 dBFS RMS Verification & Exact `feats_u8` Quantizer
# ---------------------------------------------------------------------------


def rms_normalize_m18_dbfs(
    pcm: np.ndarray,
    *,
    target_dbfs: float = -18.0,
    soft_clip_knee: float = 0.85,
) -> tuple[np.ndarray, float, float, float]:
    """Verify exact `-18 dBFS` RMS normalization with C1 tanh soft-clip (matches `w3_teacher_worker.py`).

    Returns `(norm_pcm, raw_rms_dbfs, post_rms_dbfs, gain_db)`.
    Raises `ValueError` on non-finite, empty, or silent (`<= -50 dBFS`) waveforms.
    """
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite or empty PCM waveform")
    mono = arr.mean(axis=-1) if arr.ndim == 2 else arr
    raw_rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64)) + 1e-12))
    raw_dbfs = 20.0 * math.log10(max(raw_rms, 1e-12))
    if raw_dbfs <= -50.0:
        raise ValueError(f"Silent clip rejected before -18 dBFS norm: rms={raw_dbfs:.2f} dBFS")

    target_rms = 10.0 ** (float(target_dbfs) / 20.0)
    gain = target_rms / max(raw_rms, 1e-8)
    gain_db = 20.0 * math.log10(max(gain, 1e-8))
    scaled = arr * np.float32(gain)

    # C1 smooth tanh soft-clip above `knee` keeping peak strictly <= 1.0
    knee = float(soft_clip_knee)
    abs_s = np.abs(scaled)
    over = abs_s > knee
    if np.any(over):
        headroom = 1.0 - knee
        soft = knee + headroom * np.tanh((abs_s[over] - knee) / max(headroom, 1e-6))
        scaled = scaled.copy()
        scaled[over] = np.sign(scaled[over]) * soft

    if not np.all(np.isfinite(scaled)):
        raise ValueError("Non-finite samples after -18 dBFS normalization")
    peak = float(np.max(np.abs(scaled)))
    if peak > 1.0001:
        raise ValueError(f"Peak exceeded 1.0 after soft-clip: {peak:.4f}")

    post_mono = scaled.mean(axis=-1) if scaled.ndim == 2 else scaled
    post_rms = float(np.sqrt(np.mean(np.square(post_mono, dtype=np.float64)) + 1e-12))
    post_dbfs = 20.0 * math.log10(max(post_rms, 1e-12))
    return scaled, float(raw_dbfs), float(post_dbfs), float(gain_db)


def quantize_feats_u8(
    feats_f32: np.ndarray,
    aux_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `(240, 1440)` frontend features identically to `w3_train_worker.DiskFrontendMmapCache`.

    Returns:
      - `feats_u8`: `uint8` shape `(240, 1440)`
      - `scales_f32`: `float32` shape `(240, 2)` = `[lo, scale]` (`scale == 0.0` for constant channels)
      - `aux_fp16`: `float16` shape `(1440, 4)`
    """
    f = np.asarray(feats_f32, dtype=np.float32)
    a = np.asarray(aux_f32, dtype=np.float32)
    if f.ndim == 3 and f.shape[0] == 1:
        f = f[0]
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if f.shape != (FEATS_CHANNELS, FEATS_FRAMES):
        raise ValueError(f"Expected feats shape {(FEATS_CHANNELS, FEATS_FRAMES)}, got {f.shape}")
    if a.shape != (FEATS_FRAMES, AUX_DIM):
        raise ValueError(f"Expected aux shape {(FEATS_FRAMES, AUX_DIM)}, got {a.shape}")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(a))):
        raise ValueError("Non-finite frontend feats or aux_stats before u8 quantization")

    lo = np.min(f, axis=-1, keepdims=True)  # (240, 1)
    hi = np.max(f, axis=-1, keepdims=True)  # (240, 1)
    span = hi - lo
    scale = np.maximum(span, np.float32(1e-6)) / np.float32(255.0)
    pos_span = span > np.float32(0.0)
    scale_out = np.where(pos_span, scale, np.float32(0.0)).astype(np.float32)
    q_raw = np.where(
        pos_span,
        np.clip(np.rint((f - lo) / scale), 0.0, 255.0),
        np.float32(0.0),
    )
    feats_u8 = np.ascontiguousarray(q_raw.astype(np.uint8))
    scales_f32 = np.ascontiguousarray(np.concatenate([lo.astype(np.float32), scale_out], axis=-1))
    aux_fp16 = np.ascontiguousarray(np.clip(a, -65504.0, 65504.0).astype(np.float16))
    return feats_u8, scales_f32, aux_fp16


def extract_center_15s_stereo(pcm_stereo: np.ndarray, *, target_samples: int = CHUNK_SAMPLES) -> np.ndarray:
    """Extract exact center `15.0s` (`360_000` samples) stereo `(2, 360_000)` float32 matching `w3_train_worker.py`."""
    arr = np.asarray(pcm_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.ndim == 2 and arr.shape[1] > 2:
        arr = arr[:, :2]
    n = int(arr.shape[0])
    if n >= target_samples:
        s0 = (n - target_samples) // 2
        crop = arr[s0 : s0 + target_samples, :]
    else:
        crop = np.zeros((target_samples, 2), dtype=np.float32)
        crop[:n, :] = arr
    return np.ascontiguousarray(crop.T, dtype=np.float32)  # (2, 360_000)


def decode_audio_bytes_to_pcm24(
    raw_bytes: bytes,
    *,
    ext: str = ".mp3",
    seek_s: float = 0.0,
    max_duration_s: float = 30.0,
    timeout_s: float = 20.0,
    use_nice: bool = True,
) -> np.ndarray:
    """Decode compressed audio bytes (`.mp3`/`.m4a`/`.ogg`) to 24 kHz stereo float32 PCM via `nice -n 10 ffmpeg`.

    Uses a temporary file (immediately unlinked in `finally:`) so `.m4a` MP4 containers with
    trailing `moov` atoms decode 100% reliably with zero leftover raw audio files on disk.
    """
    if not raw_bytes or len(raw_bytes) < 2048:
        raise ValueError(f"Audio payload too small ({len(raw_bytes)} B)")
    suffix = ext if ext.startswith(".") else f".{ext}"
    fd, tmp_path = tempfile.mkstemp(prefix="w4dec_", suffix=suffix)
    try:
        os.write(fd, raw_bytes)
        os.close(fd)
        fd = -1
        cmd: list[str] = ["nice", "-n", "10"] if use_nice else []
        cmd.extend(["ffmpeg", "-hide_banner", "-v", "error", "-nostdin"])
        if seek_s > 0.0:
            cmd.extend(["-ss", f"{float(seek_s):.3f}"])
        cmd.extend(
            [
                "-i",
                tmp_path,
                "-t",
                f"{float(max_duration_s):.3f}",
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                str(TARGET_CHANNELS),
                "-ar",
                str(TARGET_SR),
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, timeout=float(timeout_s), check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = (proc.stderr or b"").decode("utf-8", errors="ignore")[:200]
            raise ValueError(f"ffmpeg decode failed (rc={proc.returncode}): {err}")
        n_floats = len(proc.stdout) // 4
        n_frames = n_floats // TARGET_CHANNELS
        if n_frames <= 0:
            raise ValueError("Decoded 0 audio frames")
        pcm = np.frombuffer(proc.stdout[: n_frames * TARGET_CHANNELS * 4], dtype=np.float32).copy()
        return pcm.reshape(n_frames, TARGET_CHANNELS)
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@dataclass
class VerifiedClip:
    opus_bytes: bytes
    duration_s: float
    raw_rms_dbfs: float
    norm_m18_rms_dbfs: float
    norm_m18_gain_db: float
    fingerprint: str
    feats_u8: np.ndarray  # (240, 1440) uint8
    scales_f32: np.ndarray  # (240, 2) float32
    aux_fp16: np.ndarray  # (1440, 4) float16


def process_and_verify_pcm(
    pcm_stereo: np.ndarray,
    *,
    sr: int = TARGET_SR,
    min_duration_s: float = 10.0,
    min_rms_dbfs: float = -45.0,
    opus_compression_level: float = 0.93,
    contiguous_energy_bands: bool = True,
) -> tuple[VerifiedClip | None, str | None]:
    """Verify PCM DSP hygiene + `-18 dBFS` RMS norm, encode raw-loudness Opus, round-trip verify, and pack `feats_u8`.

    Returns `(VerifiedClip, None)` on PASS or `(None, reject_reason)` on FAIL (fail-closed).
    """
    arr = np.asarray(pcm_stereo, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        return None, "invalid_pcm_shape"
    if not np.all(np.isfinite(arr)):
        return None, "non_finite_pcm"

    dur_s = float(arr.shape[0]) / float(sr)
    if dur_s < float(min_duration_s):
        return None, f"duration_short:{dur_s:.2f}s"

    # Cap to 30.0s exact
    max_samples = int(round(30.0 * sr))
    if arr.shape[0] > max_samples:
        arr = arr[:max_samples]
        dur_s = float(arr.shape[0]) / float(sr)

    dsp_cfg = AudioHygieneConfig(
        min_duration_s=float(min_duration_s),
        min_rms_dbfs=float(min_rms_dbfs),
        silent_window_dbfs=-50.0,
    )
    pre_dsp = analyze_pcm_dsp(arr, int(sr), dsp_cfg, post_opus=False)
    if not pre_dsp.get("ok", False):
        return None, f"pre_dsp:{','.join(pre_dsp.get('reasons') or ['unknown'])}"

    # Verify exact -18 dBFS RMS normalization cleanly (for downstream MERT/CLAP2/MuLan/OMAR)
    try:
        _norm_pcm, raw_rms_dbfs, post_m18_dbfs, gain_db = rms_normalize_m18_dbfs(arr, target_dbfs=-18.0)
    except ValueError as exc:
        return None, f"m18_norm_fail:{exc}"
    if raw_rms_dbfs <= -50.0 or not (-20.0 <= post_m18_dbfs <= -16.5):
        return None, f"m18_rms_out_of_range:raw={raw_rms_dbfs:.2f},post={post_m18_dbfs:.2f}"

    # Encode raw-loudness stereo 24 kHz OGG/OPUS (preserves `dynamics[:, 8] == mix_db`)
    buf = io.BytesIO()
    sf.write(
        buf,
        np.clip(arr, -1.0, 1.0),
        int(sr),
        format="OGG",
        subtype="OPUS",
        compression_level=float(opus_compression_level),
    )
    opus_bytes = buf.getvalue()
    min_bytes = max(14_000, int(25_000 * min(dur_s, 30.0) / 30.0))
    if len(opus_bytes) < min_bytes:
        return None, f"opus_too_small:{len(opus_bytes)}B"

    # Round-trip decode Opus and verify post-Opus DSP + compute fingerprint & exact `feats_u8`
    try:
        pcm_rt, rt_sr = sf.read(io.BytesIO(opus_bytes), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001
        return None, f"opus_roundtrip_decode_fail:{exc}"
    if rt_sr != int(sr) or pcm_rt.shape[1] != 2 or not np.all(np.isfinite(pcm_rt)):
        return None, "opus_roundtrip_invalid"

    post_dsp = analyze_pcm_dsp(pcm_rt, int(rt_sr), dsp_cfg, post_opus=True)
    if not post_dsp.get("ok", False):
        return None, f"post_dsp:{','.join(post_dsp.get('reasons') or ['unknown'])}"

    mono_rt = 0.5 * (pcm_rt[:, 0] + pcm_rt[:, 1])
    fp_hex = compute_compact_fingerprint(mono_rt, int(rt_sr))

    # Extract exact center 15s (360_000 samples) & v2.2 StereoMultiResFrontend `feats_u8`
    center_st = extract_center_15s_stereo(pcm_rt, target_samples=CHUNK_SAMPLES)
    feats_f32, aux_f32 = extract_stft_features_numpy(
        center_st[None, :, :],
        sample_rate=TARGET_SR,
        hop_length=HOP_LENGTH,
        contiguous_energy_bands=bool(contiguous_energy_bands),
        fft_workers=1,
    )
    try:
        feats_u8, scales_f32, aux_fp16 = quantize_feats_u8(feats_f32, aux_f32)
    except ValueError as exc:
        return None, f"feats_quant_fail:{exc}"

    return (
        VerifiedClip(
            opus_bytes=opus_bytes,
            duration_s=round(float(pcm_rt.shape[0]) / float(rt_sr), 3),
            raw_rms_dbfs=round(float(raw_rms_dbfs), 2),
            norm_m18_rms_dbfs=round(float(post_m18_dbfs), 2),
            norm_m18_gain_db=round(float(gain_db), 2),
            fingerprint=fp_hex,
            feats_u8=feats_u8,
            scales_f32=scales_f32,
            aux_fp16=aux_fp16,
        ),
        None,
    )


def process_and_verify_audio_bytes(
    raw_bytes: bytes,
    *,
    ext: str = ".mp3",
    metadata_duration_s: float | None = None,
    seek_s: float | None = None,
    min_duration_s: float = 10.0,
    min_rms_dbfs: float = -45.0,
    contiguous_energy_bands: bool = True,
) -> tuple[VerifiedClip | None, str | None, float]:
    """Decode raw audio bytes, verify DSP + `-18 dBFS`, pack Opus + `feats_u8`. Returns `(clip, err, seek_s)`."""
    chosen_seek = 0.0
    if seek_s is not None:
        chosen_seek = max(0.0, float(seek_s))
    elif metadata_duration_s is not None and float(metadata_duration_s) > 45.0:
        offsets = compute_clip_seek_offsets(float(metadata_duration_s), clip_duration_s=30.0)
        chosen_seek = float(offsets[0]) if offsets else 0.0

    try:
        pcm = decode_audio_bytes_to_pcm24(raw_bytes, ext=ext, seek_s=chosen_seek, max_duration_s=30.0)
    except Exception:
        # Fallback to seek=0.0 if prefix-truncated stream was shorter than `chosen_seek`
        if chosen_seek > 0.0:
            chosen_seek = 0.0
            try:
                pcm = decode_audio_bytes_to_pcm24(raw_bytes, ext=ext, seek_s=0.0, max_duration_s=30.0)
            except Exception as exc2:  # noqa: BLE001
                return None, f"decode_fail:{exc2}", 0.0
        else:
            return None, "decode_fail", 0.0

    clip, err = process_and_verify_pcm(
        pcm,
        sr=TARGET_SR,
        min_duration_s=min_duration_s,
        min_rms_dbfs=min_rms_dbfs,
        contiguous_energy_bands=contiguous_energy_bands,
    )
    return clip, err, chosen_seek


# ---------------------------------------------------------------------------
# Resume-Safe SQLite State + Streaming Tar / `feats_u8` Writer
# ---------------------------------------------------------------------------


class HarvestStateDB:
    """Crash-safe SQLite WAL state store for Wave-4 candidate queues & packed tracks."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.con = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self.con.executescript(
            """
            CREATE TABLE IF NOT EXISTS artist_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_tier TEXT NOT NULL,
                artist_name TEXT NOT NULL,
                norm_artist TEXT NOT NULL,
                deezer_artist_id INTEGER,
                artist_mbid TEXT,
                lb_listeners INTEGER DEFAULT 0,
                genre_bucket TEXT DEFAULT '',
                status TEXT DEFAULT 'pending',
                tracks_found INTEGER DEFAULT 0,
                updated_at REAL DEFAULT 0
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_aq_tier_dz
                ON artist_queue(source_tier, deezer_artist_id)
                WHERE deezer_artist_id IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS idx_aq_tier_norm
                ON artist_queue(source_tier, norm_artist)
                WHERE deezer_artist_id IS NULL;
            CREATE INDEX IF NOT EXISTS idx_aq_status
                ON artist_queue(source_tier, status, id);

            CREATE TABLE IF NOT EXISTS bandcamp_cursors (
                tag TEXT NOT NULL,
                slice TEXT NOT NULL,
                cursor TEXT NOT NULL,
                pages_fetched INTEGER DEFAULT 0,
                done INTEGER DEFAULT 0,
                updated_at REAL DEFAULT 0,
                PRIMARY KEY (tag, slice)
            );

            CREATE TABLE IF NOT EXISTS packed_tracks (
                slot_idx INTEGER PRIMARY KEY,
                track_id TEXT UNIQUE NOT NULL,
                stem TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                source_tier TEXT NOT NULL,
                genre_bucket TEXT DEFAULT '',
                artist_raw TEXT NOT NULL,
                title_raw TEXT NOT NULL,
                norm_artist TEXT NOT NULL,
                primary_artist TEXT NOT NULL,
                norm_title TEXT NOT NULL,
                norm_album TEXT DEFAULT '',
                artist_tokens_json TEXT DEFAULT '[]',
                artist_mbid TEXT DEFAULT '',
                recording_mbid TEXT DEFAULT '',
                deezer_artist_id INTEGER,
                itunes_artist_id INTEGER,
                item_url TEXT DEFAULT '',
                source_seed TEXT DEFAULT '',
                shard TEXT NOT NULL,
                arcname TEXT NOT NULL,
                opus_bytes INTEGER NOT NULL,
                samplerate INTEGER NOT NULL,
                channels INTEGER NOT NULL,
                duration_s REAL NOT NULL,
                seek_offset_s REAL DEFAULT 0.0,
                fingerprint TEXT NOT NULL,
                rms_dbfs REAL NOT NULL,
                norm_m18_rms_dbfs REAL NOT NULL,
                norm_m18_gain_db REAL NOT NULL,
                packed_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_pt_primary_artist ON packed_tracks(primary_artist);
            CREATE INDEX IF NOT EXISTS idx_pt_source ON packed_tracks(source);
            """
        )
        self.con.commit()

    def close(self) -> None:
        self.con.close()

    def packed_count(self) -> int:
        return int(self.con.execute("SELECT COUNT(*) FROM packed_tracks").fetchone()[0])

    def packed_counts_by_source(self) -> dict[str, int]:
        return {
            str(r[0]): int(r[1])
            for r in self.con.execute("SELECT source, COUNT(*) FROM packed_tracks GROUP BY source")
        }

    def artist_counts(self) -> Counter[str]:
        return Counter(
            {
                str(r[0]): int(r[1])
                for r in self.con.execute(
                    "SELECT primary_artist, COUNT(*) FROM packed_tracks GROUP BY primary_artist"
                )
            }
        )

    def next_slot_idx(self) -> int:
        row = self.con.execute("SELECT MAX(slot_idx) FROM packed_tracks").fetchone()
        return 0 if row[0] is None else int(row[0]) + 1

    def next_shard_idx(self) -> int:
        rows = self.con.execute("SELECT DISTINCT shard FROM packed_tracks").fetchall()
        max_idx = -1
        for r in rows:
            m = re.search(r"(\d+)\.tar$", str(r[0]))
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1

    def existing_track_ids_and_stems(
        self,
        track_ids: Sequence[str],
        stems: Sequence[str],
    ) -> tuple[set[str], set[str]]:
        """Return subsets of `track_ids` and `stems` already committed in `packed_tracks`."""
        ex_tids: set[str] = set()
        ex_stems: set[str] = set()
        t_list = list(dict.fromkeys(str(t) for t in track_ids if t))
        s_list = list(dict.fromkeys(str(s) for s in stems if s))
        for i in range(0, len(t_list), 400):
            chunk = t_list[i : i + 400]
            ph = ",".join("?" * len(chunk))
            for (v,) in self.con.execute(f"SELECT track_id FROM packed_tracks WHERE track_id IN ({ph})", chunk):
                ex_tids.add(str(v))
        for i in range(0, len(s_list), 400):
            chunk = s_list[i : i + 400]
            ph = ",".join("?" * len(chunk))
            for (v,) in self.con.execute(f"SELECT stem FROM packed_tracks WHERE stem IN ({ph})", chunk):
                ex_stems.add(str(v))
        return ex_tids, ex_stems

    def insert_packed_batch(self, rows: Sequence[dict[str, Any]]) -> int:
        if not rows:
            return 0
        cur = self.con.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            cur.executemany(
                """
                INSERT INTO packed_tracks (
                    slot_idx, track_id, stem, source, source_tier, genre_bucket,
                    artist_raw, title_raw, norm_artist, primary_artist, norm_title, norm_album,
                    artist_tokens_json, artist_mbid, recording_mbid, deezer_artist_id, itunes_artist_id,
                    item_url, source_seed, shard, arcname, opus_bytes, samplerate, channels,
                    duration_s, seek_offset_s, fingerprint, rms_dbfs, norm_m18_rms_dbfs,
                    norm_m18_gain_db, packed_at
                ) VALUES (
                    :slot_idx, :track_id, :stem, :source, :source_tier, :genre_bucket,
                    :artist_raw, :title_raw, :norm_artist, :primary_artist, :norm_title, :norm_album,
                    :artist_tokens_json, :artist_mbid, :recording_mbid, :deezer_artist_id, :itunes_artist_id,
                    :item_url, :source_seed, :shard, :arcname, :opus_bytes, :samplerate, :channels,
                    :duration_s, :seek_offset_s, :fingerprint, :rms_dbfs, :norm_m18_rms_dbfs,
                    :norm_m18_gain_db, :packed_at
                )
                """,
                rows,
            )
            inserted = int(cur.rowcount)
            if inserted != len(rows):
                raise RuntimeError(f"Expected to insert {len(rows)} packed_tracks rows, inserted {inserted}")
            self.con.commit()
            return inserted
        except Exception:
            self.con.rollback()
            raise

    def load_all_packed_manifest_rows(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in self.con.execute("SELECT * FROM packed_tracks ORDER BY slot_idx ASC"):
            d = dict(r)
            try:
                toks = json.loads(d.pop("artist_tokens_json") or "[]")
            except json.JSONDecodeError:
                toks = []
            d["artist_tokens"] = toks
            out.append(d)
        return out


class Wave4PackWriter:
    """Crash-safe incremental writer for uncompressed `.tar` Opus shards + `DiskFrontendMmapCache` `feats_u8`."""

    def __init__(
        self,
        out_dir: str | Path,
        state_db: HarvestStateDB,
        *,
        tracks_per_shard: int = 1000,
        contiguous_energy_bands: bool = True,
        min_free_disk_bytes: int = MIN_FREE_DISK_BYTES,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.audio_shards_dir = self.out_dir / "audio_shards"
        self.feats_dir = self.out_dir / "feats_u8"
        self.audio_shards_dir.mkdir(parents=True, exist_ok=True)
        self.feats_dir.mkdir(parents=True, exist_ok=True)

        self.state_db = state_db
        self.tracks_per_shard = int(tracks_per_shard)
        self.contiguous_energy_bands = bool(contiguous_energy_bands)
        self.min_free_disk_bytes = int(min_free_disk_bytes)

        self.feats_u8_path = self.feats_dir / "frontend_feats_u8.bin"
        self.scales_f32_path = self.feats_dir / "frontend_scales_f32.bin"
        self.aux_fp16_path = self.feats_dir / "frontend_aux_fp16.bin"
        self.meta_path = self.feats_dir / "frontend_meta.json"

        self._next_slot = self.state_db.next_slot_idx()
        self._next_shard_idx = self.state_db.next_shard_idx()
        self._pending: list[tuple[dict[str, Any], VerifiedClip]] = []
        self._t0 = time.perf_counter()

        # Open binary files in r+b / create mode so `os.pwrite` resumes cleanly at any slot
        self._feats_fd = os.open(str(self.feats_u8_path), os.O_CREAT | os.O_RDWR, 0o644)
        self._scales_fd = os.open(str(self.scales_f32_path), os.O_CREAT | os.O_RDWR, 0o644)
        self._aux_fd = os.open(str(self.aux_fp16_path), os.O_CREAT | os.O_RDWR, 0o644)
        self._truncate_to_committed_slots()

    def _truncate_to_committed_slots(self) -> None:
        os.ftruncate(self._feats_fd, self._next_slot * FEATS_U8_ROW_BYTES)
        os.ftruncate(self._scales_fd, self._next_slot * SCALES_F32_ROW_BYTES)
        os.ftruncate(self._aux_fd, self._next_slot * AUX_FP16_ROW_BYTES)

    def check_disk_headroom(self) -> int:
        free = shutil.disk_usage(self.out_dir).free
        if free < self.min_free_disk_bytes:
            raise RuntimeError(
                f"Low disk headroom ({free / 1024**3:.1f} GiB free < "
                f"{self.min_free_disk_bytes / 1024**3:.1f} GiB minimum); stopping cleanly."
            )
        return free

    def add_verified(self, meta_row: dict[str, Any], clip: VerifiedClip) -> bool:
        """Buffer a verified track and flush an uncompressed `.tar` shard every `tracks_per_shard` items."""
        self._pending.append((meta_row, clip))
        if len(self._pending) >= self.tracks_per_shard:
            self.flush_shard()
            return True
        return False

    def flush_shard(self) -> str | None:
        """Atomically write pending buffered tracks into the next `.tar` shard, `feats_u8` bins, and SQLite."""
        if not self._pending:
            return None
        self.check_disk_headroom()

        # Pre-deduplicate against both this pending batch and already-committed SQLite rows
        # BEFORE writing any `.tar` member or `feats_u8` slot so `slot_idx` can never desync.
        pending_tids = [str(m["track_id"]) for m, _ in self._pending]
        pending_stems = [str(m["stem"]) for m, _ in self._pending]
        ex_tids, ex_stems = self.state_db.existing_track_ids_and_stems(pending_tids, pending_stems)

        seen_tids: set[str] = set(ex_tids)
        seen_stems: set[str] = set(ex_stems)
        unique_pending: list[tuple[dict[str, Any], VerifiedClip]] = []
        skipped_dups = 0
        for meta, clip in self._pending:
            tid = str(meta["track_id"])
            stem = str(meta["stem"])
            if tid in seen_tids or stem in seen_stems:
                skipped_dups += 1
                continue
            seen_tids.add(tid)
            seen_stems.add(stem)
            unique_pending.append((meta, clip))

        if skipped_dups:
            log.warning("Skipped %d duplicate track_id/stem entries before shard flush", skipped_dups)
        if not unique_pending:
            self._pending.clear()
            return None

        shard_name = f"wave4_audio_{self._next_shard_idx:04d}.tar"
        shard_path = self.audio_shards_dir / shard_name
        tmp_tar = self.audio_shards_dir / f".tmp_{os.getpid()}_{shard_name}"

        now = time.time()
        db_rows: list[dict[str, Any]] = []
        base_slot = self._next_slot

        with tarfile.open(tmp_tar, "w") as tf:
            for offset, (meta, clip) in enumerate(unique_pending):
                slot = base_slot + offset
                stem = str(meta["stem"])
                arcname = f"{stem}.opus"
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(clip.opus_bytes)
                ti.mtime = int(now)
                tf.addfile(ti, io.BytesIO(clip.opus_bytes))

                os.pwrite(self._feats_fd, clip.feats_u8.tobytes(), slot * FEATS_U8_ROW_BYTES)
                os.pwrite(self._scales_fd, clip.scales_f32.tobytes(), slot * SCALES_F32_ROW_BYTES)
                os.pwrite(self._aux_fd, clip.aux_fp16.tobytes(), slot * AUX_FP16_ROW_BYTES)

                a_raw = str(meta["artist_raw"])
                t_raw = str(meta["title_raw"])
                na = norm_artist_nfkd(a_raw)
                nt = norm_title_nfkd(t_raw)
                pa = primary_artist_key(a_raw) or na
                toks = sorted(extract_leakage_artist_tokens(a_raw, t_raw, include_cjk_aliases=True))

                db_rows.append(
                    {
                        "slot_idx": slot,
                        "track_id": str(meta["track_id"]),
                        "stem": stem,
                        "source": str(meta["source"]),
                        "source_tier": str(meta.get("source_tier") or meta["source"]),
                        "genre_bucket": str(meta.get("genre_bucket") or ""),
                        "artist_raw": a_raw,
                        "title_raw": t_raw,
                        "norm_artist": na,
                        "primary_artist": pa,
                        "norm_title": nt,
                        "norm_album": norm_title_nfkd(meta.get("album") or ""),
                        "artist_tokens_json": json.dumps(toks, ensure_ascii=False),
                        "artist_mbid": str(meta.get("artist_mbid") or ""),
                        "recording_mbid": str(meta.get("recording_mbid") or ""),
                        "deezer_artist_id": meta.get("deezer_artist_id"),
                        "itunes_artist_id": meta.get("itunes_artist_id"),
                        "item_url": str(meta.get("item_url") or ""),
                        "source_seed": str(meta.get("source_seed") or ""),
                        "shard": shard_name,
                        "arcname": arcname,
                        "opus_bytes": len(clip.opus_bytes),
                        "samplerate": TARGET_SR,
                        "channels": TARGET_CHANNELS,
                        "duration_s": clip.duration_s,
                        "seek_offset_s": float(meta.get("seek_offset_s") or 0.0),
                        "fingerprint": clip.fingerprint,
                        "rms_dbfs": clip.raw_rms_dbfs,
                        "norm_m18_rms_dbfs": clip.norm_m18_rms_dbfs,
                        "norm_m18_gain_db": clip.norm_m18_gain_db,
                        "packed_at": now,
                    }
                )

        os.fsync(self._feats_fd)
        os.fsync(self._scales_fd)
        os.fsync(self._aux_fd)
        try:
            inserted = self.state_db.insert_packed_batch(db_rows)
            if inserted != len(db_rows):
                raise RuntimeError(f"Inserted {inserted} != {len(db_rows)} rows")
        except Exception:
            tmp_tar.unlink(missing_ok=True)
            self._truncate_to_committed_slots()
            raise

        os.replace(tmp_tar, shard_path)
        self._next_slot += inserted
        db_next = self.state_db.next_slot_idx()
        if self._next_slot != db_next:
            raise RuntimeError(f"slot_idx desync after flush: writer={self._next_slot} db={db_next}")
        self._next_shard_idx += 1
        self._pending.clear()
        self.write_frontend_meta()
        return shard_name

    def write_frontend_meta(self) -> dict[str, Any]:
        """Write `frontend_meta.json` byte-compatible with `w3_train_worker.DiskFrontendMmapCache`."""
        keys = [
            str(r[0])
            for r in self.state_db.con.execute(
                "SELECT stem FROM packed_tracks ORDER BY slot_idx ASC"
            ).fetchall()
        ]
        n = len(keys)
        disk_bytes = n * (FEATS_U8_ROW_BYTES + SCALES_F32_ROW_BYTES + AUX_FP16_ROW_BYTES)
        meta = {
            "n_tracks": n,
            "n_requested": n,
            "n_written": n,
            "n_missing": 0,
            "n_channels": FEATS_CHANNELS,
            "n_frames": FEATS_FRAMES,
            "aux_dim": AUX_DIM,
            "n_samples": CHUNK_SAMPLES,
            "target_sr": TARGET_SR,
            "contiguous_energy_bands": bool(self.contiguous_energy_bands),
            "dtype": "uint8_per_channel",
            "scales_dtype": "float32",
            "keys": keys,
            "present_keys": keys,
            "disk_bytes": disk_bytes,
            "tars_unlinked": False,
            "build_s": round(time.perf_counter() - self._t0, 3),
        }
        tmp = self.meta_path.with_name(f".tmp_{os.getpid()}_{self.meta_path.name}")
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp, self.meta_path)
        return meta

    def close(self) -> None:
        try:
            self.flush_shard()
            self.write_frontend_meta()
        finally:
            for fd in (self._feats_fd, self._scales_fd, self._aux_fd):
                try:
                    os.close(fd)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Atomic Pruning Helper (Removes Any Blocked Tracks From Tar + `feats_u8` + DB)
# ---------------------------------------------------------------------------


def _stage_compacted_binary_file(
    path: Path,
    *,
    n_total: int,
    bad_slots: set[int],
    row_bytes: int,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> Path:
    """Stream-copy kept rows `[0..n_total) \\ bad_slots` into a fsynced temp file (without replacing yet)."""
    expected_in = n_total * row_bytes
    actual_in = path.stat().st_size
    if actual_in != expected_in:
        raise ValueError(f"{path.name} size mismatch before compact: {actual_in} != {expected_in}")

    kept_ranges: list[tuple[int, int]] = []
    start: int | None = None
    for idx in range(n_total):
        if idx not in bad_slots:
            if start is None:
                start = idx
        elif start is not None:
            kept_ranges.append((start, idx))
            start = None
    if start is not None:
        kept_ranges.append((start, n_total))

    tmp_path = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    kept_rows = n_total - len(bad_slots)
    try:
        with path.open("rb") as src, tmp_path.open("wb") as dst:
            for lo, hi in kept_ranges:
                src.seek(lo * row_bytes)
                rem = (hi - lo) * row_bytes
                while rem > 0:
                    buf = src.read(min(chunk_bytes, rem))
                    if not buf:
                        raise EOFError(f"Unexpected EOF compacting {path.name}")
                    dst.write(buf)
                    rem -= len(buf)
            dst.flush()
            os.fsync(dst.fileno())
        if tmp_path.stat().st_size != kept_rows * row_bytes:
            raise RuntimeError(f"Compacted {path.name} size mismatch")
        return tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_manifest_jsonl_atomic(manifest_path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Atomically write `wave4_manifest.jsonl` via fsynced temp file + `os.replace`."""
    tmp_m = manifest_path.with_name(f".tmp_{os.getpid()}_{manifest_path.name}")
    try:
        with tmp_m.open("w", encoding="utf-8") as mf:
            for row in rows:
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            mf.flush()
            os.fsync(mf.fileno())
        os.replace(tmp_m, manifest_path)
        return manifest_path
    except Exception:
        tmp_m.unlink(missing_ok=True)
        raise


def prune_blocked_tracks(
    out_dir: str | Path,
    state_db: HarvestStateDB,
    *,
    data_dir: str | Path | None = None,
    blocklist: Wave4Blocklist | None = None,
    contiguous_energy_bands: bool = True,
) -> dict[str, Any]:
    """Atomically remove any packed rows violating `verify_manifest_zero_overlap`, canonical clusters,
    or `leakage_gate.assert_zero_eval_overlap`, refreshing `.tar`, `feats_u8`, SQLite, `frontend_meta.json`,
    and `wave4_manifest.jsonl`.
    """
    odir = Path(out_dir)
    if blocklist is None:
        if data_dir is None:
            raise ValueError("Must supply either data_dir or blocklist")
        blocklist = Wave4Blocklist.build_from_data_dir(data_dir, include_wave3_blocklist_json=True)

    bl_json = odir / "wave4_blocklist.json"
    blocklist.save_json(bl_json)
    tw_bl = load_blocklist_sets([bl_json])

    rows = state_db.load_all_packed_manifest_rows()
    n_total = len(rows)
    manifest_path = odir / "wave4_manifest.jsonl"
    if n_total == 0:
        if manifest_path.is_file():
            _write_manifest_jsonl_atomic(manifest_path, [])
        return {"n_before": 0, "n_pruned": 0, "n_after": 0, "pruned_samples": []}
    if [int(r["slot_idx"]) for r in rows] != list(range(n_total)):
        raise ValueError("packed_tracks slot_idx must be contiguous 0..N-1 before pruning")

    direct_reasons: list[str | None] = []
    for row in rows:
        a_raw = row.get("artist_raw") or row.get("norm_artist") or ""
        t_raw = row.get("title_raw") or row.get("norm_title") or ""
        extra_arts = row.get("artist_tokens") if isinstance(row.get("artist_tokens"), list) else None
        dt_str = _extract_platform_track_id(row, "deezer_track_id", "deezer:", "dz_")
        it_str = _extract_platform_track_id(row, "itunes_track_id", "itunes:", "it_")
        reason = blocklist.block_reason(
            a_raw,
            t_raw,
            track_id=row.get("track_id"),
            deezer_track_id=dt_str,
            itunes_track_id=it_str,
            artist_mbid=row.get("artist_mbid"),
            recording_mbid=row.get("recording_mbid"),
            deezer_artist_id=row.get("deezer_artist_id"),
            itunes_artist_id=row.get("itunes_artist_id"),
            item_url=row.get("item_url") or row.get("band_url"),
            source_seed=row.get("source_seed"),
            extra_artists=extra_arts,
        )
        if reason is None:
            reason = _row_blocklist_reason(row, tw_bl, strict_collapsed=True)
        direct_reasons.append(reason)

    canon_prop = _canonical_cluster_block_reasons(rows, direct_reasons)
    bad_rows: list[tuple[dict[str, Any], str]] = []
    for idx, row in enumerate(rows):
        rsn = direct_reasons[idx] or canon_prop.get(idx)
        if rsn is not None:
            bad_rows.append((row, rsn))

    if not bad_rows:
        # Still keep wave4_manifest.jsonl synchronized if present
        if manifest_path.is_file():
            _write_manifest_jsonl_atomic(manifest_path, rows)
        return {"n_before": n_total, "n_pruned": 0, "n_after": n_total, "pruned_samples": []}

    bad_slots = {int(r["slot_idx"]) for r, _ in bad_rows}
    bad_by_shard: dict[str, set[str]] = {}
    for r, _ in bad_rows:
        bad_by_shard.setdefault(str(r["shard"]), set()).add(str(r["arcname"]))

    kept_old_slots = [idx for idx in range(n_total) if idx not in bad_slots]
    kept_rows_reindexed: list[dict[str, Any]] = []
    for new_idx, old_idx in enumerate(kept_old_slots):
        r_copy = dict(rows[old_idx])
        r_copy["slot_idx"] = new_idx
        kept_rows_reindexed.append(r_copy)

    # Phase 1: Stage & fsync ALL temp files BEFORE mutating any committed state (crash-safe)
    staged_replacements: list[tuple[Path, Path]] = []
    shards_to_unlink: list[Path] = []
    try:
        # 1a. Stage rewritten .tar shards
        shards_dir = odir / "audio_shards"
        for shard_name, bad_arcs in sorted(bad_by_shard.items()):
            shard_path = shards_dir / shard_name
            tmp_tar = shards_dir / f".tmp_{os.getpid()}_{shard_name}"
            kept_members = 0
            with tarfile.open(shard_path, "r") as src_tf, tarfile.open(tmp_tar, "w") as dst_tf:
                for member in src_tf.getmembers():
                    if member.name in bad_arcs:
                        continue
                    fobj = src_tf.extractfile(member)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    ti = tarfile.TarInfo(name=member.name)
                    ti.size = len(data)
                    ti.mtime = member.mtime
                    dst_tf.addfile(ti, io.BytesIO(data))
                    kept_members += 1
            if kept_members == 0:
                tmp_tar.unlink(missing_ok=True)
                shards_to_unlink.append(shard_path)
            else:
                with tmp_tar.open("rb") as f_chk:
                    os.fsync(f_chk.fileno())
                staged_replacements.append((tmp_tar, shard_path))

        # 1b. Stage compacted `feats_u8` binary arrays
        feats_dir = odir / "feats_u8"
        for fname, rbytes in (
            ("frontend_feats_u8.bin", FEATS_U8_ROW_BYTES),
            ("frontend_scales_f32.bin", SCALES_F32_ROW_BYTES),
            ("frontend_aux_fp16.bin", AUX_FP16_ROW_BYTES),
        ):
            target_bin = feats_dir / fname
            tmp_bin = _stage_compacted_binary_file(
                target_bin, n_total=n_total, bad_slots=bad_slots, row_bytes=rbytes
            )
            staged_replacements.append((tmp_bin, target_bin))

        # 1c. Stage fresh `frontend_meta.json`
        kept_keys = [str(r["stem"]) for r in kept_rows_reindexed]
        n_kept = len(kept_keys)
        meta_path = feats_dir / "frontend_meta.json"
        tmp_meta = meta_path.with_name(f".tmp_{os.getpid()}_{meta_path.name}")
        meta_doc = {
            "n_tracks": n_kept,
            "n_requested": n_kept,
            "n_written": n_kept,
            "n_missing": 0,
            "n_channels": FEATS_CHANNELS,
            "n_frames": FEATS_FRAMES,
            "aux_dim": AUX_DIM,
            "n_samples": CHUNK_SAMPLES,
            "target_sr": TARGET_SR,
            "contiguous_energy_bands": bool(contiguous_energy_bands),
            "dtype": "uint8_per_channel",
            "scales_dtype": "float32",
            "keys": kept_keys,
            "present_keys": kept_keys,
            "disk_bytes": n_kept * (FEATS_U8_ROW_BYTES + SCALES_F32_ROW_BYTES + AUX_FP16_ROW_BYTES),
            "tars_unlinked": False,
            "build_s": 0.0,
        }
        with tmp_meta.open("w", encoding="utf-8") as mf_out:
            mf_out.write(json.dumps(meta_doc))
            mf_out.flush()
            os.fsync(mf_out.fileno())
        staged_replacements.append((tmp_meta, meta_path))

        # 1d. Stage fresh `wave4_manifest.jsonl`
        tmp_manifest = manifest_path.with_name(f".tmp_{os.getpid()}_{manifest_path.name}")
        with tmp_manifest.open("w", encoding="utf-8") as m_out:
            for row in kept_rows_reindexed:
                m_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            m_out.flush()
            os.fsync(m_out.fileno())
        staged_replacements.append((tmp_manifest, manifest_path))

        # Phase 2: Commit SQLite delete + renumber in one atomic transaction
        with state_db.lock:
            cur = state_db.con.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.executemany("DELETE FROM packed_tracks WHERE slot_idx = ?", [(s,) for s in sorted(bad_slots)])
                cur.execute("UPDATE packed_tracks SET slot_idx = -(slot_idx + 1)")
                cur.executemany(
                    "UPDATE packed_tracks SET slot_idx = ? WHERE slot_idx = ?",
                    [(new_idx, -(old_idx + 1)) for new_idx, old_idx in enumerate(kept_old_slots)],
                )
                state_db.con.commit()
            except Exception:
                state_db.con.rollback()
                raise

        # Phase 3: Atomically swap all staged temp files into place
        for tmp_p, dst_p in staged_replacements:
            os.replace(tmp_p, dst_p)
        for empty_sh in shards_to_unlink:
            empty_sh.unlink(missing_ok=True)
    except Exception:
        for tmp_p, _dst_p in staged_replacements:
            tmp_p.unlink(missing_ok=True)
        raise

    return {
        "n_before": n_total,
        "n_pruned": len(bad_rows),
        "n_after": len(kept_old_slots),
        "shards_rewritten": len(bad_by_shard),
        "manifest_refreshed": True,
        "pruned_samples": [
            {"slot_idx": int(r["slot_idx"]), "track_id": r["track_id"], "artist": r["artist_raw"], "reason": rsn}
            for r, rsn in bad_rows[:25]
        ],
    }


# ---------------------------------------------------------------------------
# Verification Helper: Manifest Export + Opus & `feats_u8` Parity Spot-Check
# ---------------------------------------------------------------------------


def verify_and_export_wave4_pack(
    out_dir: str | Path,
    state_db: HarvestStateDB,
    *,
    data_dir: str | Path | None = None,
    blocklist: Wave4Blocklist | None = None,
    spot_check_n: int = 24,
    contiguous_energy_bands: bool = True,
) -> dict[str, Any]:
    """Verify zero leakage, spot-check `.tar` Opus & `feats_u8` parity, and write final manifests."""
    odir = Path(out_dir)
    rows = state_db.load_all_packed_manifest_rows()

    # 1. Programmatic zero-leakage gate (FAILS CLOSED before writing final manifest!)
    leak_report = verify_manifest_zero_overlap(
        rows,
        data_dir=data_dir,
        blocklist=blocklist,
        fail_closed=True,
    )
    bl_json = odir / "wave4_blocklist.json"
    if not bl_json.is_file():
        raise FileNotFoundError(
            f"FAIL-CLOSED: required blocklist JSON missing for teacher overlap gate: {bl_json}"
        )
    teacher_gate_report = assert_zero_eval_overlap(rows, [bl_json], strict_collapsed=True)

    # 2. Verify binary sizes match exact row count
    n = len(rows)
    feats_dir = odir / "feats_u8"
    feats_u8_path = feats_dir / "frontend_feats_u8.bin"
    scales_f32_path = feats_dir / "frontend_scales_f32.bin"
    aux_fp16_path = feats_dir / "frontend_aux_fp16.bin"
    meta_path = feats_dir / "frontend_meta.json"

    if n > 0:
        assert feats_u8_path.stat().st_size == n * FEATS_U8_ROW_BYTES, "feats_u8 size mismatch"
        assert scales_f32_path.stat().st_size == n * SCALES_F32_ROW_BYTES, "scales_f32 size mismatch"
        assert aux_fp16_path.stat().st_size == n * AUX_FP16_ROW_BYTES, "aux_fp16 size mismatch"
        assert meta_path.is_file(), "Missing frontend_meta.json"

    # 3. Spot-check Opus `.tar` readability + `feats_u8` dequantization cosine parity
    spot_checked = 0
    min_cos = 1.0
    max_abs_err = 0.0
    if n > 0 and spot_check_n > 0:
        step = max(1, n // min(n, spot_check_n))
        sample_indices = list(range(0, n, step))[:spot_check_n]
        feats_mm = np.memmap(feats_u8_path, dtype=np.uint8, mode="r", shape=(n, FEATS_CHANNELS, FEATS_FRAMES))
        scales_mm = np.memmap(scales_f32_path, dtype=np.float32, mode="r", shape=(n, FEATS_CHANNELS, 2))
        aux_mm = np.memmap(aux_fp16_path, dtype=np.float16, mode="r", shape=(n, FEATS_FRAMES, AUX_DIM))

        by_shard: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for idx in sample_indices:
            by_shard.setdefault(rows[idx]["shard"], []).append((idx, rows[idx]))

        for shard_name, items in by_shard.items():
            shard_path = odir / "audio_shards" / shard_name
            with tarfile.open(shard_path, "r") as tf:
                for idx, row in items:
                    fobj = tf.extractfile(row["arcname"])
                    assert fobj is not None, f"Missing arcname {row['arcname']} in {shard_name}"
                    pcm_rt, rt_sr = sf.read(io.BytesIO(fobj.read()), dtype="float32", always_2d=True)
                    assert rt_sr == TARGET_SR and pcm_rt.shape[1] == 2
                    center_st = extract_center_15s_stereo(pcm_rt, target_samples=CHUNK_SAMPLES)
                    ref_f, _ref_a = extract_stft_features_numpy(
                        center_st[None, :, :],
                        sample_rate=TARGET_SR,
                        hop_length=HOP_LENGTH,
                        contiguous_energy_bands=bool(contiguous_energy_bands),
                        fft_workers=1,
                    )
                    ref_f = ref_f[0]
                    q = feats_mm[idx].astype(np.float32)
                    sc = scales_mm[idx].astype(np.float32)
                    deq = q * sc[:, 1:2] + sc[:, 0:1]
                    assert np.all(np.isfinite(deq)) and np.all(np.isfinite(aux_mm[idx]))
                    num = float(np.sum(ref_f * deq))
                    den = float(np.linalg.norm(ref_f) * np.linalg.norm(deq)) + 1e-12
                    cos = num / den
                    min_cos = min(min_cos, cos)
                    max_abs_err = max(max_abs_err, float(np.max(np.abs(ref_f - deq))))
                    spot_checked += 1
        if spot_checked > 0 and min_cos < 0.999:
            raise AssertionError(f"feats_u8 spot-check cosine too low: {min_cos:.6f}")

    # 4. Write final wave4_manifest.jsonl (ONLY after zero-leakage gate passes!)
    _write_manifest_jsonl_atomic(odir / "wave4_manifest.jsonl", rows)

    # 5. Summary & Verification report
    by_source = Counter(r["source"] for r in rows)
    by_tier = Counter(r["source_tier"] for r in rows)
    by_genre = Counter(r["genre_bucket"] for r in rows if r.get("genre_bucket"))
    unique_primary_artists = len({r["primary_artist"] for r in rows})
    unique_norm_artists = len({r["norm_artist"] for r in rows})
    shards = sorted((odir / "audio_shards").glob("wave4_audio_*.tar"))
    audio_gb = sum(p.stat().st_size for p in shards) / (1024**3)
    feats_gb = (
        sum(
            p.stat().st_size
            for p in (feats_u8_path, scales_f32_path, aux_fp16_path, meta_path)
            if p.is_file()
        )
        / (1024**3)
    )
    free_gb = shutil.disk_usage(odir).free / (1024**3)

    ver_report = {
        "schema_version": "wave4_verification_v1",
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": True,
        "total_tracks": n,
        "unique_track_ids": len({r["track_id"] for r in rows}),
        "unique_primary_artists": unique_primary_artists,
        "unique_norm_artists": unique_norm_artists,
        "leakage_check": leak_report,
        "teacher_worker_overlap_gate": teacher_gate_report,
        "audio_shards_count": len(shards),
        "audio_shards_gib": round(audio_gb, 3),
        "feats_u8_gib": round(feats_gb, 3),
        "disk_free_gib": round(free_gb, 2),
        "feats_u8_spot_checked": spot_checked,
        "feats_u8_min_cosine": round(float(min_cos), 6) if spot_checked else None,
        "feats_u8_max_abs_err": round(float(max_abs_err), 5) if spot_checked else None,
        "contiguous_energy_bands": bool(contiguous_energy_bands),
        "counts_by_source": dict(by_source),
        "counts_by_tier": dict(by_tier),
        "top_genre_buckets": dict(by_genre.most_common(30)),
    }
    ver_path = odir / "wave4_verification_report.json"
    ver_path.write_text(json.dumps(ver_report, indent=2), encoding="utf-8")
    summary_path = odir / "wave4_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": WAVE4_SCHEMA_VERSION,
                "built_utc": ver_report["verified_utc"],
                "total_clean_tracks": n,
                "unique_primary_artists": unique_primary_artists,
                "unique_norm_artists": unique_norm_artists,
                "counts_by_source": dict(by_source),
                "counts_by_tier": dict(by_tier),
                "top_genre_buckets": dict(by_genre.most_common(30)),
                "audio_shards_count": len(shards),
                "audio_shards_gib": round(audio_gb, 3),
                "feats_u8_gib": round(feats_gb, 3),
                "disk_free_gib": round(free_gb, 2),
                "codec": {
                    "format": "OGG/OPUS",
                    "samplerate_hz": TARGET_SR,
                    "channels": TARGET_CHANNELS,
                    "compression_level": 0.93,
                    "raw_loudness_preserved": True,
                    "m18_rms_norm_verified": True,
                },
                "frontend": {
                    "format": "DiskFrontendMmapCache/uint8_per_channel",
                    "scales_dtype": "float32",
                    "contiguous_energy_bands": bool(contiguous_energy_bands),
                    "n_channels": FEATS_CHANNELS,
                    "n_frames": FEATS_FRAMES,
                },
                "zero_track_overlap": leak_report["zero_track_overlap"],
                "zero_artist_overlap": leak_report["zero_artist_overlap"],
                "zero_leakage_verified": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ver_report
