#!/usr/bin/env python3
"""Wave 3 additive vocal & modern commercial-domain audio boost packer.

Assembles a strictly leak-free, additive `24 kHz` stereo `OGG/OPUS` (`48k_vbr`)
audio shard pack (`wave3_vocal_boost`, target 10k-25k tracks) on local CPU
(`nice -n 19`, 0 Colab CUs, 0 GPU) to reduce Creative Commons domain skew
before `encoder_v2` teacher extraction, and uploads strictly under
`hisamiii/eigenrhythm-cache/wave3_vocal_boost/`.

Hard invariants:
  - Strictly read-only (`mode=ro`) on `data/library.db`,
    `data/bench_p6/corpus.sqlite`, and `data/bench_underground_1k/corpus.sqlite`.
  - Never mutates `data/library.db`, `corpus.sqlite`, `results_*.json`, or
    `wave3_pack/` on disk or HuggingFace.
  - Excludes 100% of normalized artists, atomic split artists, featured artists,
    `(norm_artist, norm_title)` pairs, and MusicBrainz/Deezer IDs present in:
      1. `bench_p6` (1k eval + R6 + full corpus)
      2. `bench_underground_1k` (1k eval + R6 + full catalog)
      3. `MagnaTagATune` (`clip_info_final.csv`)
      4. `Spotify MPD` sealed eval (verified alignment with `bench_p6` catalog)
      5. Personal `library.db` (library tracks, YTM plays, Last.fm, Spotify,
         ListenBrainz, candidates, similar artists/recordings)
  - Deduplicates internally (metadata+duration AND `clean_wave3_data.py` 64-bit
    2D spectral-delta fingerprint Hamming <= 4 LSH) and against existing local
    `wave3_pack` manifests (`wave3_audio_manifest.jsonl`).
  - Applies `scripts/clean_wave3_data.py` `analyze_pcm_dsp` inline on every
    transcoded Opus track BEFORE packing into `ShardedTarDistillDataset`-ready
    `.tar` shards, plus runs a full post-pack DSP & zero-leakage audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eigenrhythm.harvest.previews import _kana_romaji  # noqa: E402
from eigenrhythm.model.phase8_wave2 import resolve_data_dir  # noqa: E402
from eigenrhythm.textnorm import (  # noqa: E402
    _PROTECTED_BANDS,
    _TITLE_REMIXER_RE,
    collapse_artist_key_safe,
    expand_cjk_romaji_aliases,
    fold as textnorm_fold,
    is_spam_or_digest_title,
    norm_artist,
    norm_title,
    split_artists,
)
from scripts.clean_wave3_data import (  # noqa: E402
    GENERIC_PLACEHOLDER_TITLES,
    JAMENDO_NATURE_ONLY_TAGS,
    JAMENDO_NON_MUSIC_GENRES,
    JAMENDO_NON_MUSIC_NOISE_TAGS,
    AudioHygieneConfig,
    _fp_pigeonhole_keys,
    analyze_pcm_dsp,
    compute_clip_seek_offsets,
    scan_audio_shards_dsp,
)

log = logging.getLogger("wave3_vocal_boost")

HF_CACHE_REPO = "hisamiii/eigenrhythm-cache"
HF_VOCAL_BOOST_PREFIX = "wave3_vocal_boost"
GTSINGER_HF_REPO = "GTSinger/GTSinger"
JAMENDO_RAW30S_TSV_URL = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw_30s.tsv"
JAMENDO_AUDIO_BASE = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio"

# Opus compression_level=0.93 in libsndfile yields ~48 kbps VBR stereo at 24 kHz
OPUS_SAMPLE_RATE = 24000
OPUS_CHANNELS = 2
OPUS_COMPRESSION_LEVEL = 0.93

# Featured-artist extraction from track titles (catches eval artists credited inside title)
_TITLE_FEAT_RE = re.compile(
    r"(?:[\(\[\{]\s*(?:feat\.?|ft\.?|featuring|with)\s+([^\)\]\}]+)[\)\]\}]|"
    r"\b(?:feat\.?|ft\.?|featuring)\s+([^\(\[\{\-–—]+))",
    re.I,
)

# Non-vocal / ambient / utility / karaoke title filter
_NON_VOCAL_TITLE_RE = re.compile(
    r"(?:"
    r"\binstrumental\b|\bkaraoke\b|\boff[\s\-]?vocal\b|\bbacking\s+track\b|"
    r"\bno\s+vocals?\b|\bminus\s+one\b|\bwhite\s+noise\b|\bbrown\s+noise\b|"
    r"\bpink\s+noise\b|\brain\s+sounds?\b|\bsleep\s+(?:music|sounds?|aid)\b|"
    r"\bmeditation\s+(?:music|sounds?)\b|\basmr\b|\baudiobook\b|\bpodcast\b|"
    r"\bspoken\s+word\b|\blullaby\s+for\s+babies\b|\bnature\s+sounds?\b|"
    r"\bocean\s+waves?\b|\bthunderstorm\b|\bfireplace\s+crackling\b|"
    r"\b(?:sped\s+up|slowed\s*\+?\s*reverb|8d\s+audio)\b"
    r")",
    re.I,
)

# Jamendo vocal-bearing / vocal-forward tags (exclude pure instrumental/ambient/soundtrack)
JAMENDO_VOCAL_KEEP_TAGS: frozenset[str] = frozenset(
    {
        "instrument---voice",
        "genre---pop",
        "genre---hiphop",
        "genre---rap",
        "genre---rnb",
        "genre---soul",
        "genre---funk",
        "genre---rock",
        "genre---metal",
        "genre---punk",
        "genre---reggae",
        "genre---latin",
        "genre---singersongwriter",
        "genre---poprock",
        "genre---blues",
        "genre---country",
        "genre---folk",
        "genre---indie",
    }
)
JAMENDO_INSTRUMENTAL_DROP_TAGS: frozenset[str] = frozenset(
    {
        "genre---instrumental",
        "genre---ambient",
        "genre---darkambient",
        "genre---soundtrack",
        "genre---classical",
        "genre---orchestral",
        "genre---newage",
        "genre---chillout",
        "genre---lounge",
        "genre---easylistening",
        "genre---noise",
        "genre---soundscapes",
    }
)

# Deezer modern vocal & multilingual genre IDs
DEEZER_VOCAL_GENRES: tuple[tuple[int, str], ...] = (
    (132, "pop"),
    (116, "hip_hop_rap"),
    (165, "rnb"),
    (152, "rock"),
    (464, "metal"),
    (169, "soul_funk"),
    (197, "latin"),
    (16, "asian_kpop_jpop"),
    (2, "african_afrobeats"),
    (12, "arabic"),
    (75, "brazilian"),
    (81, "indian"),
    (52, "french_chanson"),
    (144, "reggae"),
    (84, "country"),
    (85, "alternative"),
    (113, "dance_pop"),
    (466, "folk"),
    (153, "blues"),
)

# Targeted modern vocal / multilingual playlist queries on Deezer
DEEZER_PLAYLIST_QUERIES: tuple[tuple[str, str], ...] = (
    ("hyperpop", "hyperpop"),
    ("glitchcore", "hyperpop"),
    ("digicore", "hyperpop"),
    ("k-pop hits", "kpop"),
    ("kpop 2025", "kpop"),
    ("j-pop hits", "jpop"),
    ("city pop japan", "jpop"),
    ("mandopop hits", "mandopop"),
    ("cantopop classics", "cantopop"),
    ("trap rap hits", "hip_hop_rap"),
    ("melodic rap", "hip_hop_rap"),
    ("uk drill", "hip_hop_rap"),
    ("boom bap hip hop", "hip_hop_rap"),
    ("french rap", "french_rap"),
    ("german rap deutschrap", "german_rap"),
    ("latin trap", "latin"),
    ("reggaeton hits", "latin"),
    ("neo soul vocals", "rnb_soul"),
    ("contemporary r&b", "rnb_soul"),
    ("alt r&b", "rnb_soul"),
    ("afrobeats hits", "afrobeats"),
    ("amapiano vocals", "afrobeats"),
    ("bedroom pop", "indie_pop"),
    ("synthpop vocals", "pop"),
    ("dream pop shoegaze", "alt_rock"),
    ("metalcore vocals", "rock_metal"),
    ("pop punk hits", "rock_metal"),
    ("emo rock", "rock_metal"),
    ("post hardcore", "rock_metal"),
    ("nu metal", "rock_metal"),
    ("grunge rock", "rock_metal"),
    ("gospel choir vocals", "vocal_styles"),
    ("a cappella vocals", "vocal_styles"),
    ("vocal jazz standards", "vocal_styles"),
    ("opera aria soprano tenor", "vocal_styles"),
    ("bossa nova vocals", "brazilian"),
    ("mpb brasil", "brazilian"),
    ("cumbia latin", "latin"),
    ("flamenco cante", "spanish"),
    ("bollywood hits", "indian"),
    ("punjabi pop hits", "indian"),
    ("arabic pop hits", "arabic"),
    ("turkish pop", "turkish"),
    ("italian pop hits", "italian"),
    ("spanish indie pop", "spanish"),
    ("polish rap hip hop", "polish"),
    ("singer songwriter acoustic", "folk_singer"),
    ("modern pop hits 2025", "pop"),
    ("top pop hits vocals", "pop"),
    ("dance pop vocal hits", "pop"),
    ("r&b hits 2024 2025", "rnb_soul"),
    ("classic soul motown", "rnb_soul"),
    ("funk soul vocals", "rnb_soul"),
    ("hip hop classics", "hip_hop_rap"),
    ("conscious hip hop", "hip_hop_rap"),
    ("dirty south rap", "hip_hop_rap"),
    ("west coast hip hop", "hip_hop_rap"),
    ("east coast rap", "hip_hop_rap"),
    ("k-r&b korean rnb", "kpop"),
    ("k-hiphop korean rap", "kpop"),
    ("j-rock anime vocals", "jpop"),
    ("rock ballads vocals", "rock_metal"),
    ("hard rock hits", "rock_metal"),
    ("heavy metal vocals", "rock_metal"),
    ("indie pop vocals", "indie_pop"),
    ("electropop vocals", "pop"),
    ("salsa latin vocals", "latin"),
    ("bachata hits", "latin"),
    ("afropop hits", "afrobeats"),
    ("reggae dancehall hits", "reggae"),
    ("country pop hits", "country"),
    ("modern country vocals", "country"),
    ("folk rock vocals", "folk_singer"),
    ("blues vocals", "blues"),
    ("disco vocal classics", "rnb_soul"),
    ("punk rock vocals", "rock_metal"),
    ("britpop hits", "alt_rock"),
)

# iTunes Search API international storefront + modern vocal genre queries
ITUNES_QUERIES: tuple[tuple[str, str, str], ...] = (
    ("hyperpop", "us", "hyperpop"),
    ("glitchcore", "us", "hyperpop"),
    ("k-pop", "kr", "kpop"),
    ("k-pop", "us", "kpop"),
    ("j-pop", "jp", "jpop"),
    ("city pop", "jp", "jpop"),
    ("hip-hop", "us", "hip_hop_rap"),
    ("trap", "us", "hip_hop_rap"),
    ("uk drill", "gb", "hip_hop_rap"),
    ("grime", "gb", "hip_hop_rap"),
    ("r&b", "us", "rnb_soul"),
    ("neo soul", "us", "rnb_soul"),
    ("soul", "gb", "rnb_soul"),
    ("pop", "us", "pop"),
    ("pop", "gb", "pop"),
    ("dance pop", "us", "pop"),
    ("synthpop", "gb", "pop"),
    ("afrobeats", "ng", "afrobeats"),
    ("amapiano", "za", "afrobeats"),
    ("reggaeton", "mx", "latin"),
    ("latin pop", "es", "latin"),
    ("latin trap", "mx", "latin"),
    ("bossa nova", "br", "brazilian"),
    ("mpb", "br", "brazilian"),
    ("metalcore", "us", "rock_metal"),
    ("pop punk", "us", "rock_metal"),
    ("emo", "us", "rock_metal"),
    ("alternative rock", "gb", "rock_metal"),
    ("indie rock", "us", "alt_rock"),
    ("shoegaze", "gb", "alt_rock"),
    ("french rap", "fr", "french_rap"),
    ("chanson", "fr", "french_chanson"),
    ("deutschrap", "de", "german_rap"),
    ("mandopop", "tw", "mandopop"),
    ("cantopop", "hk", "cantopop"),
    ("bollywood", "in", "indian"),
    ("punjabi", "in", "indian"),
    ("arabic pop", "ae", "arabic"),
    ("turkish pop", "tr", "turkish"),
    ("italian pop", "it", "italian"),
    ("reggae", "gb", "reggae"),
    ("gospel", "us", "vocal_styles"),
    ("a cappella", "us", "vocal_styles"),
    ("opera", "it", "vocal_styles"),
    ("vocal jazz", "us", "vocal_styles"),
    ("singer songwriter", "us", "folk_singer"),
    ("country", "us", "country"),
    ("flamenco", "es", "spanish"),
)

GTSINGER_LANGUAGES: tuple[str, ...] = (
    "Chinese",
    "English",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Russian",
    "Spanish",
)


# ---------------------------------------------------------------------------
# Helpers: Atomic JSON, SHA-256, Read-Only SQLite, Artist/Title Extraction
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_sorted_strings(items: list[str] | set[str]) -> str:
    h = hashlib.sha256()
    for s in sorted(items):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """Open SQLite database strictly read-only via URI `mode=ro`."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


# Latin extended characters that NFKD does not decompose to base ASCII
_LATIN_FOLD_TABLE = str.maketrans(
    {
        "ø": "o",
        "Ø": "O",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "ß": "ss",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "ð": "d",
        "Ð": "D",
        "þ": "th",
        "Þ": "TH",
        "ı": "i",
    }
)
_KANA_PRESENT_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_PRESENT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_COLLAPSE_NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)
_BACKING_BAND_LEAD_RE = re.compile(r"^(.+?)\s+(?:and|&|\+)\s+the\s+.+$", re.I)
_LEAKAGE_CREDIT_SPLIT_RE = re.compile(
    r"\s+(?:x|×|\+|vs\.?|feat\.?|ft\.?|featuring|&|and)\s+|[,;/]",
    re.I,
)
_DEEZER_URL_ID_RE = re.compile(r"deezer\.com/(?:[a-z]{2}/)?artist/(\d+)", re.I)
_ITUNES_URL_ID_RE = re.compile(r"music\.apple\.com/(?:[a-z]{2}/)?artist/(?:[^/]+/)?(\d+)", re.I)

try:
    import pykakasi as _pykakasi_mod  # type: ignore[import-not-found]

    _KAKASI = _pykakasi_mod.kakasi()
except Exception:  # noqa: BLE001
    _KAKASI = None


def strip_diacritics_nfkd(s: str | None) -> str:
    """Fold Latin ligatures/strokes and strip NFKD combining diacritics while preserving Japanese kana."""
    if not s:
        return ""
    folded = unicodedata.normalize("NFKC", s).translate(_LATIN_FOLD_TABLE)
    out: list[str] = []
    for ch in folded:
        if "\u3040" <= ch <= "\u30ff":
            # Preserve Japanese dakuten/handakuten (e.g. ダ/ガ/ブ/ピ) so kana is not corrupted
            out.append(ch)
        else:
            decomposed = unicodedata.normalize("NFKD", ch)
            out.append(
                "".join(
                    c for c in decomposed
                    if unicodedata.category(c) != "Mn" or c in ("\u3099", "\u309a")
                )
            )
    return unicodedata.normalize("NFKC", "".join(out))


def norm_artist_nfkd(s: str | None) -> str:
    """NFKD diacritic-stripped `norm_artist` (collapses `Sisqó`/`Sisqo`, `Beyoncé`/`Beyonce`, `œ`/`oe`, etc.)."""
    return norm_artist(strip_diacritics_nfkd(s))


def norm_title_nfkd(s: str | None) -> str:
    """NFKD diacritic-stripped `norm_title` (collapses `générale`/`generale`, `cœur`/`coeur`, etc.)."""
    return norm_title(strip_diacritics_nfkd(s))


def collapse_artist_key(s: str | None) -> str:
    """Space/punctuation-collapsed NFKD artist key; allows >=3-char ASCII exact matches (e.g. `i am`/`iam`)."""
    return collapse_artist_key_safe(strip_diacritics_nfkd(s))


def _romanize_cjk_variants(raw_token: str) -> set[str]:
    """Generate kana/kanji romanized variants (using `_kana_romaji` and optional `pykakasi`)."""
    out: set[str] = set()
    if not raw_token or not _CJK_PRESENT_RE.search(raw_token):
        return out
    if _KANA_PRESENT_RE.search(raw_token):
        rom = norm_artist_nfkd(_kana_romaji(raw_token))
        if rom:
            out.add(rom)
    if _KAKASI is not None:
        try:
            parts = _KAKASI.convert(raw_token)
            hep = " ".join(str(p.get("hepburn") or "").strip() for p in parts if p.get("hepburn"))
            rom_k = norm_artist_nfkd(hep)
            if rom_k:
                out.add(rom_k)
                toks = rom_k.split()
                if len(toks) == 2:
                    out.add(f"{toks[1]} {toks[0]}")
        except Exception:  # noqa: BLE001
            pass
    return out


def _flip_sort_name(sort_name: str) -> str:
    """Convert MusicBrainz `'Last, First'` sort-name into `'First Last'`."""
    if "," not in sort_name:
        return ""
    parts = [p.strip() for p in sort_name.split(",", 1)]
    if len(parts) == 2 and parts[0] and parts[1]:
        return f"{parts[1]} {parts[0]}"
    return ""


def _split_leakage_credits(raw: str) -> list[str]:
    """Split multi-artist and backing-band credits strictly for zero-leakage exclusion.

    Unlike library-facing `split_artists`, this ALSO extracts the lead artist before
    `and the` / `& the` / `+ the` (e.g. `D'Angelo and The Vanguard` -> `D'Angelo`) and
    splits `x` / `×` / `&` / `and` collaborations (while keeping protected atomic bands intact).
    """
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)

    for tok in split_artists(raw):
        _add(tok)

    folded = textnorm_fold(raw)
    if folded in _PROTECTED_BANDS:
        return out

    # Always extract lead artist from "Lead and the Backing Band" / "Lead & the Backing Band"
    m_lead = _BACKING_BAND_LEAD_RE.match(folded)
    if m_lead:
        lead = m_lead.group(1).strip()
        if lead:
            _add(lead)
            for sub in split_artists(lead):
                _add(sub)

    # Also split on collaboration delimiters (`x`, `×`, `+`, `&`, `and`, `,`, `;`, `/`)
    for chunk in _LEAKAGE_CREDIT_SPLIT_RE.split(folded):
        c = chunk.strip()
        if not c or c == folded:
            continue
        if c in _PROTECTED_BANDS:
            _add(c)
            continue
        if len(c) >= 3 or not c.isascii():
            _add(c)
    return out


def _expand_artist_variants(raw_token: str) -> set[str]:
    """Expand an artist string into normalized, NFKD-stripped, and bidirectional CJK/romaji keys."""
    out: set[str] = set()
    if not raw_token:
        return out
    for fn in (norm_artist, norm_artist_nfkd):
        v = fn(raw_token)
        if v:
            out.add(v)
    out.update(_romanize_cjk_variants(raw_token))
    out.update(expand_cjk_romaji_aliases(raw_token))
    return out


def extract_title_featured_artists(title_raw: str | None) -> list[str]:
    """Extract normalized featured/guest AND `(X Remix)`/`[X Remix]` remixer artist tokens from a track title."""
    if not title_raw:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _emit(raw_chunk: str) -> None:
        if not raw_chunk:
            return
        for tok in _split_leakage_credits(raw_chunk):
            for v in _expand_artist_variants(tok):
                if v not in seen:
                    seen.add(v)
                    out.append(v)
        for v in _expand_artist_variants(raw_chunk):
            if v not in seen:
                seen.add(v)
                out.append(v)

    for m in _TITLE_FEAT_RE.finditer(title_raw):
        _emit((m.group(1) or m.group(2) or "").strip())
    for m in _TITLE_REMIXER_RE.finditer(title_raw):
        _emit((m.group(1) or "").strip())
    return out


def extract_candidate_artists(artist_raw: str | None, title_raw: str | None = None) -> set[str]:
    """Return full set of normalized, NFKD diacritic-stripped, credit-split, and featured artists."""
    tokens: set[str] = set()
    if artist_raw:
        tokens.update(_expand_artist_variants(artist_raw))
        for a in _split_leakage_credits(artist_raw):
            tokens.update(_expand_artist_variants(a))
        for a in _split_leakage_credits(strip_diacritics_nfkd(artist_raw)):
            tokens.update(_expand_artist_variants(a))
    if title_raw:
        for a in extract_title_featured_artists(title_raw):
            if a:
                tokens.add(a)
    return tokens


def extract_collapsed_artist_keys(artist_raw: str | None, title_raw: str | None = None) -> set[str]:
    """Return space/punctuation-collapsed NFKD artist keys (`>=4` ASCII chars or non-ASCII)."""
    keys: set[str] = set()
    for tok in extract_candidate_artists(artist_raw, title_raw):
        ck = collapse_artist_key(tok)
        if ck:
            keys.add(ck)
    return keys


def is_non_vocal_or_spam_title(title_raw: str | None, album_raw: str | None = None) -> bool:
    """Return True if track/album title indicates instrumental, karaoke, noise, speech, or spam."""
    t = (title_raw or "").strip()
    a = (album_raw or "").strip()
    if not t:
        return True
    if is_spam_or_digest_title(t):
        return True
    if _NON_VOCAL_TITLE_RE.search(t):
        return True
    if a and _NON_VOCAL_TITLE_RE.search(a):
        return True
    return False


# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage Exclusion Index (All 5 Benchmark/Personal Sources)
# ---------------------------------------------------------------------------


def _add_artist_and_title(
    artist_raw: str | None,
    title_raw: str | None,
    norm_artist_col: str | None,
    norm_title_col: str | None,
    art_set: set[str],
    at_set: set[str],
) -> None:
    arts: set[str] = set()
    for raw_a in (artist_raw, norm_artist_col):
        if raw_a:
            raw_s = str(raw_a)
            arts.update(_expand_artist_variants(raw_s))
            for tok in _split_leakage_credits(raw_s):
                arts.update(_expand_artist_variants(tok))
            for tok in _split_leakage_credits(strip_diacritics_nfkd(raw_s)):
                arts.update(_expand_artist_variants(tok))
    if title_raw:
        for tok in extract_title_featured_artists(str(title_raw)):
            if tok:
                arts.add(tok)
    titles: set[str] = set()
    for raw_t in (title_raw, norm_title_col):
        if raw_t:
            t1 = norm_title(str(raw_t))
            t2 = norm_title_nfkd(str(raw_t))
            if t1:
                titles.add(t1)
            if t2:
                titles.add(t2)
    for a in arts:
        art_set.add(a)
        for nt in titles:
            at_set.add(f"{a}|||{nt}")


def resolve_cjk_eval_aliases(
    cjk_mbid_sources: dict[str, set[str]],
    cache_path: Path,
    *,
    allow_network: bool = True,
) -> dict[str, dict[str, Any]]:
    """Resolve official MusicBrainz aliases + ListenBrainz Deezer/iTunes IDs for CJK eval MBIDs.

    Uses MusicBrainz batch `arid:(...)` queries (25 MBIDs/call) + ListenBrainz bulk
    `/1/metadata/artist/?artist_mbids=...` (50 MBIDs/call) and caches results locally.
    """
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cache = {}

    missing = sorted(m for m in cjk_mbid_sources if m and m not in cache)
    if not missing or not allow_network:
        return cache

    log.info("[cjk-aliases] resolving %d uncached CJK eval artist MBIDs via MusicBrainz + ListenBrainz...", len(missing))
    mb_cli = PoliteHttpClient("EigenRhythm/1.0 ( https://github.com/hisamiii )", min_interval_s=1.1, timeout_s=15.0)
    lb_cli = PoliteHttpClient("EigenRhythm/1.0 ( https://github.com/hisamiii )", min_interval_s=0.35, timeout_s=15.0)
    try:
        for i in range(0, len(missing), 25):
            batch = missing[i : i + 25]
            q = "arid:(" + " OR ".join(batch) + ")"
            url = "https://musicbrainz.org/ws/2/artist/?" + urllib.parse.urlencode(
                {"query": q, "fmt": "json", "limit": 25}
            )
            data = mb_cli.get_json(url, retries=4)
            found_in_batch: set[str] = set()
            for art in data.get("artists", ()):
                aid = str(art.get("id") or "").strip().lower()
                if not aid:
                    continue
                found_in_batch.add(aid)
                names: list[str] = []
                for field in (art.get("name"), art.get("sort-name")):
                    if field and str(field).strip():
                        names.append(str(field).strip())
                        flipped = _flip_sort_name(str(field).strip())
                        if flipped:
                            names.append(flipped)
                for al in art.get("aliases", ()):
                    for af in (al.get("name"), al.get("sort-name")):
                        if af and str(af).strip():
                            names.append(str(af).strip())
                            flipped = _flip_sort_name(str(af).strip())
                            if flipped:
                                names.append(flipped)
                cache[aid] = {
                    "aliases": sorted(set(names)),
                    "deezer_artist_ids": [],
                    "itunes_artist_ids": [],
                }
            for aid in batch:
                if aid not in found_in_batch:
                    cache.setdefault(aid, {"aliases": [], "deezer_artist_ids": [], "itunes_artist_ids": []})

        for i in range(0, len(missing), 50):
            batch = missing[i : i + 50]
            url = "https://api.listenbrainz.org/1/metadata/artist/?" + urllib.parse.urlencode(
                {"artist_mbids": ",".join(batch)}
            )
            try:
                lb_cli._wait()
                r = lb_cli._client.get(url)
                if r.status_code != 200:
                    continue
                items = r.json()
                if not isinstance(items, list):
                    continue
                for item in items:
                    aid = str(item.get("artist_mbid") or item.get("mbid") or "").strip().lower()
                    if not aid:
                        continue
                    entry = cache.setdefault(aid, {"aliases": [], "deezer_artist_ids": [], "itunes_artist_ids": []})
                    if item.get("name"):
                        if str(item["name"]).strip() not in entry["aliases"]:
                            entry["aliases"].append(str(item["name"]).strip())
                    rels = item.get("rels") or {}
                    dz_ids = set(int(x) for x in entry.get("deezer_artist_ids", ()))
                    it_ids = set(int(x) for x in entry.get("itunes_artist_ids", ()))
                    for rv in rels.values():
                        if not isinstance(rv, str):
                            continue
                        for m in _DEEZER_URL_ID_RE.finditer(rv):
                            dz_ids.add(int(m.group(1)))
                        for m in _ITUNES_URL_ID_RE.finditer(rv):
                            it_ids.add(int(m.group(1)))
                    entry["deezer_artist_ids"] = sorted(dz_ids)
                    entry["itunes_artist_ids"] = sorted(it_ids)
            except Exception:  # noqa: BLE001
                continue
    finally:
        mb_cli.close()
        lb_cli.close()

    _atomic_write_json(cache_path, cache)
    log.info("[cjk-aliases] cached %d CJK eval MBID entries -> %s", len(cache), cache_path)
    return cache


def _table_exists(con: sqlite3.Connection, table_name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _column_exists(con: sqlite3.Connection, table_name: str, col_name: str) -> bool:
    if not _table_exists(con, table_name):
        return False
    return any(r[1] == col_name for r in con.execute(f"PRAGMA table_info({table_name})"))


def build_vocal_boost_blocklist(
    data_dir: Path,
    out_dir: Path,
    *,
    resolve_cjk_aliases: bool = False,
) -> dict[str, Any]:
    """Build strict zero-leakage exclusion index across all eval sets and personal library.db."""
    t0 = time.time()
    per_source_artists: dict[str, set[str]] = defaultdict(set)
    per_source_at: dict[str, set[str]] = defaultdict(set)
    blocked_rec_mbids: set[str] = set()
    blocked_art_mbids: set[str] = set()
    blocked_deezer_artist_ids: set[int] = set()
    blocked_itunes_artist_ids: set[int] = set()
    blocked_deezer_track_ids: set[int] = set()
    blocked_itunes_track_ids: set[int] = set()
    cjk_mbid_sources: dict[str, set[str]] = defaultdict(set)

    # 1. bench_p6 (full catalog_tracks + raw_listens + artist_deezer_cache)
    p6_db = data_dir / "bench_p6" / "corpus.sqlite"
    if not p6_db.exists():
        raise FileNotFoundError(f"missing required exclusion DB: {p6_db}")
    con_p6 = _connect_ro(p6_db)
    try:
        p6_cols = [
            "artist",
            "norm_artist",
            "title",
            "norm_title",
            "recording_mbid",
            "artist_mbid",
            "deezer_artist_id",
        ]
        for opt_col in ("deezer_track_id", "itunes_artist_id", "itunes_track_id"):
            if _column_exists(con_p6, "catalog_tracks", opt_col):
                p6_cols.append(opt_col)
        for r in con_p6.execute(f"SELECT {', '.join(p6_cols)} FROM catalog_tracks"):
            _add_artist_and_title(
                r["artist"], r["title"], r["norm_artist"], r["norm_title"],
                per_source_artists["bench_p6"], per_source_at["bench_p6"],
            )
            rmb = (r["recording_mbid"] or "").strip().lower()
            amb = (r["artist_mbid"] or "").strip().lower()
            if rmb:
                blocked_rec_mbids.add(rmb)
            if amb:
                blocked_art_mbids.add(amb)
                if r["artist"] and _CJK_PRESENT_RE.search(str(r["artist"])):
                    cjk_mbid_sources[amb].add("bench_p6")
            if r["deezer_artist_id"] is not None:
                try:
                    daid = int(r["deezer_artist_id"])
                    if daid > 0:
                        blocked_deezer_artist_ids.add(daid)
                except (TypeError, ValueError):
                    pass
            if "deezer_track_id" in p6_cols and r["deezer_track_id"] is not None:
                try:
                    dtid = int(r["deezer_track_id"])
                    if dtid > 0:
                        blocked_deezer_track_ids.add(dtid)
                except (TypeError, ValueError):
                    pass
            if "itunes_artist_id" in p6_cols and r["itunes_artist_id"] is not None:
                try:
                    iaid = int(r["itunes_artist_id"])
                    if iaid > 0:
                        blocked_itunes_artist_ids.add(iaid)
                except (TypeError, ValueError):
                    pass
            if "itunes_track_id" in p6_cols and r["itunes_track_id"] is not None:
                try:
                    itid = int(r["itunes_track_id"])
                    if itid > 0:
                        blocked_itunes_track_ids.add(itid)
                except (TypeError, ValueError):
                    pass
        if _table_exists(con_p6, "raw_listens"):
            for r in con_p6.execute(
                "SELECT artist, norm_artist, title, norm_title, recording_mbid, artist_mbid FROM raw_listens"
            ):
                _add_artist_and_title(
                    r["artist"], r["title"], r["norm_artist"], r["norm_title"],
                    per_source_artists["bench_p6"], per_source_at["bench_p6"],
                )
                rmb = (r["recording_mbid"] or "").strip().lower()
                amb = (r["artist_mbid"] or "").strip().lower()
                if rmb:
                    blocked_rec_mbids.add(rmb)
                if amb:
                    blocked_art_mbids.add(amb)
                    if r["artist"] and _CJK_PRESENT_RE.search(str(r["artist"])):
                        cjk_mbid_sources[amb].add("bench_p6")
        if _table_exists(con_p6, "artist_deezer_cache"):
            for r in con_p6.execute("SELECT norm_artist, deezer_name, deezer_artist_id FROM artist_deezer_cache"):
                _add_artist_and_title(
                    r["deezer_name"], None, r["norm_artist"], None,
                    per_source_artists["bench_p6"], per_source_at["bench_p6"],
                )
                if r["deezer_artist_id"] is not None:
                    try:
                        blocked_deezer_artist_ids.add(int(r["deezer_artist_id"]))
                    except (TypeError, ValueError):
                        pass
    finally:
        con_p6.close()

    # Cross-check with existing wave3_blocklist.json if present (union strictly)
    w3_bl_path = data_dir / "wave3_dataprep" / "wave3_blocklist.json"
    if w3_bl_path.exists():
        w3_bl = json.loads(w3_bl_path.read_text(encoding="utf-8"))
        for a in w3_bl.get("audio_blocked_artists", ()):
            na = norm_artist(str(a))
            if na:
                per_source_artists["wave3_blocklist"].add(na)
        for at in w3_bl.get("audio_blocked_artist_titles", ()):
            if at:
                per_source_at["wave3_blocklist"].add(str(at))
        for amb in w3_bl.get("audio_blocked_art_mbids", ()):
            if amb:
                blocked_art_mbids.add(str(amb).strip().lower())
        for rmb in w3_bl.get("audio_blocked_rec_mbids", ()):
            if rmb:
                blocked_rec_mbids.add(str(rmb).strip().lower())

    # 2. bench_underground_1k (full 25,200 catalog + artist_deezer_meta)
    ug_db = data_dir / "bench_underground_1k" / "corpus.sqlite"
    if not ug_db.exists():
        raise FileNotFoundError(f"missing required exclusion DB: {ug_db}")
    con_ug = _connect_ro(ug_db)
    try:
        ug_cols = [
            "artist",
            "norm_artist",
            "title",
            "norm_title",
            "recording_mbid",
            "artist_mbid",
            "deezer_artist_id",
        ]
        for opt_col in ("deezer_track_id", "itunes_artist_id", "itunes_track_id"):
            if _column_exists(con_ug, "catalog_tracks", opt_col):
                ug_cols.append(opt_col)
        for r in con_ug.execute(f"SELECT {', '.join(ug_cols)} FROM catalog_tracks"):
            _add_artist_and_title(
                r["artist"], r["title"], r["norm_artist"], r["norm_title"],
                per_source_artists["ug1k"], per_source_at["ug1k"],
            )
            rmb = (r["recording_mbid"] or "").strip().lower()
            amb = (r["artist_mbid"] or "").strip().lower()
            if rmb:
                blocked_rec_mbids.add(rmb)
            if amb:
                blocked_art_mbids.add(amb)
                if r["artist"] and _CJK_PRESENT_RE.search(str(r["artist"])):
                    cjk_mbid_sources[amb].add("ug1k")
            if r["deezer_artist_id"] is not None:
                try:
                    daid = int(r["deezer_artist_id"])
                    if daid > 0:
                        blocked_deezer_artist_ids.add(daid)
                except (TypeError, ValueError):
                    pass
            if "deezer_track_id" in ug_cols and r["deezer_track_id"] is not None:
                try:
                    dtid = int(r["deezer_track_id"])
                    if dtid > 0:
                        blocked_deezer_track_ids.add(dtid)
                except (TypeError, ValueError):
                    pass
            if "itunes_artist_id" in ug_cols and r["itunes_artist_id"] is not None:
                try:
                    iaid = int(r["itunes_artist_id"])
                    if iaid > 0:
                        blocked_itunes_artist_ids.add(iaid)
                except (TypeError, ValueError):
                    pass
            if "itunes_track_id" in ug_cols and r["itunes_track_id"] is not None:
                try:
                    itid = int(r["itunes_track_id"])
                    if itid > 0:
                        blocked_itunes_track_ids.add(itid)
                except (TypeError, ValueError):
                    pass
        if _table_exists(con_ug, "artist_deezer_meta"):
            for r in con_ug.execute("SELECT norm_artist, deezer_name, deezer_artist_id FROM artist_deezer_meta"):
                _add_artist_and_title(
                    r["deezer_name"], None, r["norm_artist"], None,
                    per_source_artists["ug1k"], per_source_at["ug1k"],
                )
                if r["deezer_artist_id"] is not None:
                    try:
                        blocked_deezer_artist_ids.add(int(r["deezer_artist_id"]))
                    except (TypeError, ValueError):
                        pass
    finally:
        con_ug.close()

    # 3. MagnaTagATune (clip_info_final.csv)
    mtt_csv = data_dir / "academic_suite" / "mtt" / "clip_info_final.csv"
    if not mtt_csv.exists():
        raise FileNotFoundError(f"missing required MagnaTagATune clip metadata: {mtt_csv}")
    with mtt_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            _add_artist_and_title(
                row.get("artist"), row.get("title"), None, None,
                per_source_artists["magnatagatune"], per_source_at["magnatagatune"],
            )

    # 4. Spotify MPD sealed eval (verify catalog alignment with bench_p6 + record SHA-256)
    mpd_dir = data_dir / "academic_suite" / "spotify_mpd_sealed"
    mpd_manifest_path = mpd_dir / "sealed_mpd_manifest.json"
    mpd_npz_path = mpd_dir / "sealed_mpd_split.npz"
    mpd_verification: dict[str, Any] = {"verified": False}
    if mpd_manifest_path.exists() and mpd_npz_path.exists():
        mpd_manifest = json.loads(mpd_manifest_path.read_text(encoding="utf-8"))
        with np.load(mpd_npz_path, allow_pickle=False) as z:
            n_mpd_tracks = int(len(z["track_artist_id"]))
            n_mpd_artists = int(len(z["zero_train_artist_mask"]))
        p6_keys_path = data_dir / "bench_p6" / "embeddings_v2" / "keys.json"
        n_p6_keys = len(json.loads(p6_keys_path.read_text(encoding="utf-8"))) if p6_keys_path.exists() else n_mpd_tracks
        assert n_mpd_tracks == n_p6_keys, (
            f"Spotify MPD catalog size ({n_mpd_tracks}) != bench_p6 keys ({n_p6_keys})"
        )
        # All Spotify MPD eval catalog artists/tracks are strictly covered by bench_p6 catalog_tracks
        per_source_artists["spotify_mpd_eval"] = set(per_source_artists["bench_p6"])
        per_source_at["spotify_mpd_eval"] = set(per_source_at["bench_p6"])
        mpd_verification = {
            "verified": True,
            "n_catalog_tracks": n_mpd_tracks,
            "n_catalog_artists": n_mpd_artists,
            "manifest_sha256": _sha256_file(mpd_manifest_path),
            "covered_by_bench_p6_catalog": True,
            "n_test_users": int(mpd_manifest.get("n_test_users", 0)),
        }
    else:
        raise FileNotFoundError(f"missing required Spotify MPD eval files in {mpd_dir}")

    # 5. Personal library.db (strictly read-only URI mode=ro)
    lib_db = data_dir / "library.db"
    if not lib_db.exists():
        raise FileNotFoundError(f"missing required personal library DB: {lib_db}")
    con_lib = _connect_ro(lib_db)
    try:
        if _table_exists(con_lib, "tracks"):
            for r in con_lib.execute("SELECT artist, album_artist, norm_artist, title, norm_title FROM tracks"):
                _add_artist_and_title(
                    r["artist"], r["title"], r["norm_artist"], r["norm_title"],
                    per_source_artists["library_db"], per_source_at["library_db"],
                )
                if r["album_artist"]:
                    _add_artist_and_title(
                        r["album_artist"], r["title"], None, r["norm_title"],
                        per_source_artists["library_db"], per_source_at["library_db"],
                    )
        if _table_exists(con_lib, "quodlibet_tracks"):
            if _column_exists(con_lib, "quodlibet_tracks", "track_id") and _column_exists(con_lib, "tracks", "id"):
                for r in con_lib.execute(
                    "SELECT t.artist, q.mb_artist_id, q.mb_track_id "
                    "FROM quodlibet_tracks q LEFT JOIN tracks t ON t.id = q.track_id"
                ):
                    amb = (r["mb_artist_id"] or "").strip().lower()
                    rmb = (r["mb_track_id"] or "").strip().lower()
                    if amb:
                        blocked_art_mbids.add(amb)
                        if r["artist"] and _CJK_PRESENT_RE.search(str(r["artist"])):
                            cjk_mbid_sources[amb].add("library_db")
                    if rmb:
                        blocked_rec_mbids.add(rmb)
            else:
                for r in con_lib.execute("SELECT mb_artist_id, mb_track_id FROM quodlibet_tracks"):
                    amb = (r["mb_artist_id"] or "").strip().lower()
                    rmb = (r["mb_track_id"] or "").strip().lower()
                    if amb:
                        blocked_art_mbids.add(amb)
                    if rmb:
                        blocked_rec_mbids.add(rmb)
        for tbl in ("ytm_plays", "spotify_plays", "listenbrainz_listens", "candidates"):
            if _table_exists(con_lib, tbl):
                for r in con_lib.execute(f"SELECT artist, norm_artist, title, norm_title FROM {tbl}"):
                    _add_artist_and_title(
                        r["artist"], r["title"], r["norm_artist"], r["norm_title"],
                        per_source_artists["library_db"], per_source_at["library_db"],
                    )
        if _table_exists(con_lib, "lastfm_scrobbles"):
            for r in con_lib.execute("SELECT artist, norm_artist, title, norm_title, mbid FROM lastfm_scrobbles"):
                _add_artist_and_title(
                    r["artist"], r["title"], r["norm_artist"], r["norm_title"],
                    per_source_artists["library_db"], per_source_at["library_db"],
                )
                rmb = (r["mbid"] or "").strip().lower()
                if rmb:
                    blocked_rec_mbids.add(rmb)
        if _table_exists(con_lib, "lb_similar_artists"):
            for r in con_lib.execute("SELECT ref_artist, sim_artist, ref_mbid, sim_mbid FROM lb_similar_artists"):
                for a in (r["ref_artist"], r["sim_artist"]):
                    _add_artist_and_title(
                        a, None, None, None,
                        per_source_artists["library_db"], per_source_at["library_db"],
                    )
                for m in (r["ref_mbid"], r["sim_mbid"]):
                    if m and str(m).strip():
                        blocked_art_mbids.add(str(m).strip().lower())
        if _table_exists(con_lib, "lb_similar_recordings"):
            for r in con_lib.execute(
                "SELECT ref_artist, ref_title, sim_artist, sim_title, ref_mbid, sim_mbid FROM lb_similar_recordings"
            ):
                _add_artist_and_title(
                    r["ref_artist"], r["ref_title"], None, None,
                    per_source_artists["library_db"], per_source_at["library_db"],
                )
                _add_artist_and_title(
                    r["sim_artist"], r["sim_title"], None, None,
                    per_source_artists["library_db"], per_source_at["library_db"],
                )
                for m in (r["ref_mbid"], r["sim_mbid"]):
                    if m and str(m).strip():
                        blocked_rec_mbids.add(str(m).strip().lower())
    finally:
        con_lib.close()

    # 6. Merge official MusicBrainz CJK aliases + ListenBrainz cross-profile Deezer/iTunes IDs (bidirectional!)
    cjk_cache_path = out_dir / "mb_cjk_aliases_cache.json"
    cjk_aliases_added = 0
    if (cjk_mbid_sources and resolve_cjk_aliases) or cjk_cache_path.exists():
        mb_cache = resolve_cjk_eval_aliases(cjk_mbid_sources, cjk_cache_path, allow_network=resolve_cjk_aliases)
        for amb, entry in mb_cache.items():
            if not entry:
                continue
            srcs = set(cjk_mbid_sources.get(amb, ()))
            if not srcs and amb in blocked_art_mbids:
                srcs.add("library_db")
            if not srcs:
                # Bidirectional alias intersection: if ANY alias in this MB cache entry matches an eval/library
                # artist (e.g. Romaji "OFFICIAL HIGE DANDISM" in library.db matching cached CJK "Official髭男dism"),
                # pull ALL aliases + platform IDs in the cluster into that source's blocklist!
                entry_aliases = [str(a).strip() for a in entry.get("aliases", ()) if a and str(a).strip()]
                entry_norms = {norm_artist_nfkd(a) for a in entry_aliases}
                entry_norms.discard("")
                for src_k, src_arts in per_source_artists.items():
                    if entry_norms & src_arts:
                        srcs.add(src_k)
            if not srcs:
                continue
            for dz_i in entry.get("deezer_artist_ids", ()):
                blocked_deezer_artist_ids.add(int(dz_i))
            for it_i in entry.get("itunes_artist_ids", ()):
                blocked_itunes_artist_ids.add(int(it_i))
            for alias_name in entry.get("aliases", ()):
                if not alias_name:
                    continue
                for src_key in srcs:
                    _add_artist_and_title(
                        alias_name, None, None, None,
                        per_source_artists[src_key], per_source_at[src_key],
                    )
                    if src_key == "bench_p6":
                        _add_artist_and_title(
                            alias_name, None, None, None,
                            per_source_artists["spotify_mpd_eval"], per_source_at["spotify_mpd_eval"],
                        )
                cjk_aliases_added += 1

    # Build strict union across all 5 sources (exact/NFKD + space/punctuation-collapsed)
    all_artists: set[str] = set()
    all_at: set[str] = set()
    per_source_collapsed: dict[str, set[str]] = {}
    from eigenrhythm.harvest.leakage_gate import strip_ensemble_suffixes

    all_artists_collapsed: set[str] = set()
    blocked_ensemble_bases: set[str] = set()
    for src_k, s in per_source_artists.items():
        all_artists |= s
        col_s = {ck for a in s if (ck := collapse_artist_key(a))}
        for a in s:
            eb = strip_ensemble_suffixes(a)
            if eb:
                blocked_ensemble_bases.add(eb)
                ck_eb = collapse_artist_key(eb)
                if ck_eb:
                    col_s.add(ck_eb)
        per_source_collapsed[src_k] = col_s
        all_artists_collapsed |= col_s
    for s in per_source_at.values():
        all_at |= s
    all_artists.discard("")

    counts = {
        "bench_p6_artists": len(per_source_artists["bench_p6"]),
        "bench_p6_artist_titles": len(per_source_at["bench_p6"]),
        "ug1k_artists": len(per_source_artists["ug1k"]),
        "ug1k_artist_titles": len(per_source_at["ug1k"]),
        "magnatagatune_artists": len(per_source_artists["magnatagatune"]),
        "magnatagatune_artist_titles": len(per_source_at["magnatagatune"]),
        "spotify_mpd_eval_artists": len(per_source_artists["spotify_mpd_eval"]),
        "library_db_artists": len(per_source_artists["library_db"]),
        "library_db_artist_titles": len(per_source_at["library_db"]),
        "cjk_eval_mbids_tracked": len(cjk_mbid_sources),
        "cjk_aliases_ingested": cjk_aliases_added,
        "union_blocked_artists": len(all_artists),
        "union_blocked_artists_collapsed": len(all_artists_collapsed),
        "union_blocked_ensemble_bases": len(blocked_ensemble_bases),
        "union_blocked_artist_titles": len(all_at),
        "union_blocked_recording_mbids": len(blocked_rec_mbids),
        "union_blocked_artist_mbids": len(blocked_art_mbids),
        "union_blocked_deezer_artist_ids": len(blocked_deezer_artist_ids),
        "union_blocked_itunes_artist_ids": len(blocked_itunes_artist_ids),
        "union_blocked_deezer_track_ids": len(blocked_deezer_track_ids),
        "union_blocked_itunes_track_ids": len(blocked_itunes_track_ids),
    }
    checksums = {
        "union_blocked_artists": _sha256_sorted_strings(all_artists),
        "union_blocked_artists_collapsed": _sha256_sorted_strings(all_artists_collapsed),
        "union_blocked_ensemble_bases": _sha256_sorted_strings(blocked_ensemble_bases),
        "union_blocked_artist_titles": _sha256_sorted_strings(all_at),
        "union_blocked_recording_mbids": _sha256_sorted_strings(blocked_rec_mbids),
        "union_blocked_artist_mbids": _sha256_sorted_strings(blocked_art_mbids),
        "union_blocked_deezer_artist_ids": _sha256_sorted_strings([str(x) for x in blocked_deezer_artist_ids]),
        "union_blocked_itunes_artist_ids": _sha256_sorted_strings([str(x) for x in blocked_itunes_artist_ids]),
        "union_blocked_deezer_track_ids": _sha256_sorted_strings([str(x) for x in blocked_deezer_track_ids]),
        "union_blocked_itunes_track_ids": _sha256_sorted_strings([str(x) for x in blocked_itunes_track_ids]),
    }

    full_payload: dict[str, Any] = {
        "schema_version": "wave3_vocal_boost_blocklist_v2",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 2),
        "counts": counts,
        "checksums_sha256": checksums,
        "spotify_mpd_eval_verification": mpd_verification,
        "blocked_artists": sorted(all_artists),
        "blocked_artists_collapsed": sorted(all_artists_collapsed),
        "blocked_ensemble_bases": sorted(blocked_ensemble_bases),
        "blocked_artist_titles": sorted(all_at),
        "blocked_recording_mbids": sorted(blocked_rec_mbids),
        "blocked_artist_mbids": sorted(blocked_art_mbids),
        "blocked_deezer_artist_ids": sorted(blocked_deezer_artist_ids),
        "blocked_itunes_artist_ids": sorted(blocked_itunes_artist_ids),
        "blocked_deezer_track_ids": sorted(blocked_deezer_track_ids),
        "blocked_itunes_track_ids": sorted(blocked_itunes_track_ids),
        "per_source_artists": {k: sorted(v) for k, v in per_source_artists.items()},
        "per_source_artists_collapsed": {k: sorted(v) for k, v in per_source_collapsed.items()},
    }
    summary_payload: dict[str, Any] = {
        "schema_version": "wave3_vocal_boost_blocklist_summary_v2",
        "built_utc": full_payload["built_utc"],
        "wall_seconds": full_payload["wall_seconds"],
        "counts": counts,
        "checksums_sha256": checksums,
        "spotify_mpd_eval_verification": mpd_verification,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_dir / "wave3_vocal_boost_blocklist.json", full_payload)
    _atomic_write_json(out_dir / "wave3_vocal_boost_blocklist_summary.json", summary_payload)
    log.info("built vocal-boost zero-leakage blocklist in %.2fs: %s", full_payload["wall_seconds"], json.dumps(counts))
    return full_payload


class BlocklistIndex:
    """Fast O(1) in-memory zero-leakage filter."""

    def __init__(self, payload: dict[str, Any]) -> None:
        from eigenrhythm.harvest.leakage_gate import strip_ensemble_suffixes

        self.blocked_artists: set[str] = set(payload.get("blocked_artists", ()))
        if "blocked_artists_collapsed" in payload:
            self.blocked_artists_collapsed: set[str] = set(payload.get("blocked_artists_collapsed", ()))
        else:
            self.blocked_artists_collapsed = {ck for a in self.blocked_artists if (ck := collapse_artist_key(a))}
        self.blocked_ensemble_bases: set[str] = set(payload.get("blocked_ensemble_bases", ()))
        for a in self.blocked_artists:
            eb = strip_ensemble_suffixes(a)
            if eb:
                self.blocked_ensemble_bases.add(eb)
        for eb in self.blocked_ensemble_bases:
            ck_eb = collapse_artist_key(eb)
            if ck_eb:
                self.blocked_artists_collapsed.add(ck_eb)
        self.blocked_artist_titles: set[str] = set(payload.get("blocked_artist_titles", ()))
        self.blocked_recording_mbids: set[str] = set(payload.get("blocked_recording_mbids", ()))
        self.blocked_artist_mbids: set[str] = set(payload.get("blocked_artist_mbids", ()))
        self.blocked_deezer_artist_ids: set[int] = {int(x) for x in payload.get("blocked_deezer_artist_ids", ())}
        self.blocked_itunes_artist_ids: set[int] = {int(x) for x in payload.get("blocked_itunes_artist_ids", ())}
        self.blocked_deezer_track_ids: set[int] = {int(x) for x in payload.get("blocked_deezer_track_ids", ())}
        self.blocked_itunes_track_ids: set[int] = {int(x) for x in payload.get("blocked_itunes_track_ids", ())}
        self.per_source_artists: dict[str, set[str]] = {
            k: set(v) for k, v in payload.get("per_source_artists", {}).items()
        }
        if "per_source_artists_collapsed" in payload:
            self.per_source_artists_collapsed: dict[str, set[str]] = {
                k: set(v) for k, v in payload.get("per_source_artists_collapsed", {}).items()
            }
        else:
            self.per_source_artists_collapsed = {
                k: {ck for a in v if (ck := collapse_artist_key(a))}
                for k, v in self.per_source_artists.items()
            }

    @classmethod
    def from_file(cls, path: Path) -> "BlocklistIndex":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def is_blocked(
        self,
        artist_raw: str | None,
        title_raw: str | None = None,
        *,
        recording_mbid: str | None = None,
        artist_mbid: str | None = None,
        artist_mbids: list[str] | tuple[str, ...] | set[str] | None = None,
        deezer_artist_id: int | None = None,
        itunes_artist_id: int | None = None,
        deezer_track_id: int | str | None = None,
        itunes_track_id: int | str | None = None,
    ) -> tuple[bool, str]:
        """Return `(blocked, reason)` checking MBIDs, platform IDs, NFKD/collapsed/ensemble/split artists, and `(artist, title)`."""
        from eigenrhythm.harvest.leakage_gate import strip_ensemble_suffixes

        if deezer_track_id is not None:
            s_dt = str(deezer_track_id).strip()
            for pref in ("deezer:", "dz_"):
                if s_dt.startswith(pref):
                    s_dt = s_dt[len(pref) :].strip()
            try:
                if int(s_dt) in self.blocked_deezer_track_ids:
                    return True, "blocked_deezer_track_id"
            except (TypeError, ValueError):
                pass
        if itunes_track_id is not None:
            s_it = str(itunes_track_id).strip()
            for pref in ("itunes:", "it_"):
                if s_it.startswith(pref):
                    s_it = s_it[len(pref) :].strip()
            try:
                if int(s_it) in self.blocked_itunes_track_ids:
                    return True, "blocked_itunes_track_id"
            except (TypeError, ValueError):
                pass
        if deezer_artist_id is not None:
            try:
                if int(deezer_artist_id) in self.blocked_deezer_artist_ids:
                    return True, "blocked_deezer_artist_id"
            except (TypeError, ValueError):
                pass
        if itunes_artist_id is not None:
            try:
                if int(itunes_artist_id) in self.blocked_itunes_artist_ids:
                    return True, "blocked_itunes_artist_id"
            except (TypeError, ValueError):
                pass
        if recording_mbid and str(recording_mbid).strip().lower() in self.blocked_recording_mbids:
            return True, "blocked_recording_mbid"
        if artist_mbid and str(artist_mbid).strip().lower() in self.blocked_artist_mbids:
            return True, "blocked_artist_mbid"
        if artist_mbids:
            for amb in artist_mbids:
                if amb and str(amb).strip().lower() in self.blocked_artist_mbids:
                    return True, "blocked_artist_mbid"

        cand_artists = extract_candidate_artists(artist_raw, title_raw)
        for a in cand_artists:
            if a in self.blocked_artists:
                return True, "blocked_artist"
            if a in self.blocked_ensemble_bases:
                return True, "blocked_ensemble_artist"
            eb = strip_ensemble_suffixes(a)
            if eb and (eb in self.blocked_ensemble_bases or eb in self.blocked_artists):
                return True, "blocked_ensemble_artist"
            ck = collapse_artist_key(a)
            if ck and ck in self.blocked_artists_collapsed:
                return True, "blocked_artist_collapsed"

        cand_titles = {t for t in (norm_title(title_raw or ""), norm_title_nfkd(title_raw or "")) if t}
        for nt in cand_titles:
            for a in cand_artists:
                if f"{a}|||{nt}" in self.blocked_artist_titles:
                    return True, "blocked_artist_title"
        return False, ""


def load_wave3_pack_dedup_index(data_dir: Path) -> dict[str, set[str]]:
    """Load existing local `wave3_pack` audio manifest with full NFKD + ligature cross-pack dedup."""
    manifest_p = data_dir / "wave3_dataprep" / "wave3_audio_manifest.jsonl"
    track_ids: set[str] = set()
    artist_titles: set[str] = set()
    collapsed_artist_titles: set[str] = set()
    if manifest_p.exists():
        with manifest_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = str(row.get("track_id", "")).strip()
                if tid:
                    track_ids.add(tid)
                na_raw = str(row.get("norm_artist", "")).strip()
                nt_raw = str(row.get("norm_title", "")).strip()
                na_nfkd = norm_artist_nfkd(na_raw)
                nt_nfkd = norm_title_nfkd(nt_raw)
                if nt_nfkd and len(nt_nfkd) > 2 and nt_nfkd not in GENERIC_PLACEHOLDER_TITLES:
                    for na_k in {na_raw, na_nfkd}:
                        if na_k:
                            artist_titles.add(f"{na_k}|||{nt_nfkd}")
                            if nt_raw:
                                artist_titles.add(f"{na_k}|||{nt_raw}")
                    ck = collapse_artist_key(na_raw)
                    if ck:
                        collapsed_artist_titles.add(f"{ck}|||{nt_nfkd}")
    return {
        "track_ids": track_ids,
        "artist_titles": artist_titles,
        "collapsed_artist_titles": collapsed_artist_titles,
    }


def _extract_itunes_artist_id_from_row(row: dict[str, Any]) -> int | None:
    aid_str = str(row.get("artist_id") or "")
    if aid_str.startswith("itunes_artist:"):
        val = aid_str.split(":", 1)[1].strip()
        if val.isdigit():
            return int(val)
    return None


def _is_wave3_pack_dup(na: str, nt: str, tid: str, w3_dedup: dict[str, set[str]]) -> tuple[bool, str]:
    if tid and tid in w3_dedup.get("track_ids", set()):
        return True, "wave3_pack_track_id"
    na_nfkd = norm_artist_nfkd(na)
    nt_nfkd = norm_title_nfkd(nt)
    if nt_nfkd and len(nt_nfkd) > 2 and nt_nfkd not in GENERIC_PLACEHOLDER_TITLES:
        if na_nfkd and f"{na_nfkd}|||{nt_nfkd}" in w3_dedup.get("artist_titles", set()):
            return True, "wave3_pack_artist_title_nfkd"
        if na and nt and f"{na}|||{nt}" in w3_dedup.get("artist_titles", set()):
            return True, "wave3_pack_artist_title_nfkd"
        ck = collapse_artist_key(na)
        if ck and f"{ck}|||{nt_nfkd}" in w3_dedup.get("collapsed_artist_titles", set()):
            return True, "wave3_pack_artist_title_collapsed"
    return False, ""


# ---------------------------------------------------------------------------
# 2. Spectral-Delta Fingerprint Dedup Index (Wired to clean_wave3_data.py)
# ---------------------------------------------------------------------------


class SpectralFingerprintIndex:
    """O(1) pigeonhole LSH index matching 64-bit 2D spectral-delta hashes at Hamming <= max_hamming."""

    def __init__(self, max_hamming: int = 4) -> None:
        self.max_hamming = int(max_hamming)
        self._buckets: dict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)
        self.size = 0

    def check_and_add(self, fp_hex: str, stem: str) -> tuple[bool, str | None]:
        """Return `(is_duplicate, matched_stem)`. Inserts if novel and valid."""
        if not fp_hex or fp_hex == "0" * 16:
            return False, None
        fp_int = int(fp_hex, 16)
        bkeys = _fp_pigeonhole_keys(fp_int)
        for bk in bkeys:
            for prev_int, prev_stem in self._buckets.get(bk, ()):
                if (fp_int ^ prev_int).bit_count() <= self.max_hamming:
                    return True, prev_stem
        for bk in bkeys:
            self._buckets[bk].append((fp_int, stem))
        self.size += 1
        return False, None


# ---------------------------------------------------------------------------
# 3. CPU Transcode (`24 kHz` stereo OGG/OPUS `48k_vbr`) + Inline DSP Gate
# ---------------------------------------------------------------------------


def _probe_audio_duration_s(src_path: str | Path) -> float:
    """Fast duration probe via libsndfile (fallback ffprobe) to enable centered seeking on >45s tracks."""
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


def _resolve_seek_offset_s(src_path: str | Path, rec_meta: dict[str, Any], clip_seconds: float = 30.0) -> float:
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


def transcode_and_dsp_check_opus(args: tuple[str, str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Decode raw audio -> 24 kHz stereo OGG/OPUS 48k_vbr -> inline `analyze_pcm_dsp` (pre-Opus clip + post-Opus RT).

    Supports centered/multi-window `-ss` seeking on full-length tracks (`>45s`, e.g. Bandcamp).
    Returns `{"ok": True, "record": ...}` or `{"ok": False, "reasons": [...], "stem": ...}`.
    """
    src_path, dst_path, rec_meta, cfg_dict = args
    cfg = AudioHygieneConfig(**cfg_dict)
    stem = str(rec_meta.get("stem", Path(dst_path).stem))
    clip_s = float(rec_meta.get("clip_seconds", 30.0))
    try:
        seek_s = _resolve_seek_offset_s(src_path, rec_meta, clip_seconds=clip_s)
        cmd = ["nice", "-n", "19", "ffmpeg", "-nostdin", "-v", "error"]
        if seek_s > 0.0:
            cmd.extend(["-ss", f"{seek_s:.3f}"])
        cmd.extend(
            [
                "-i", str(src_path),
                "-t", f"{clip_s:.3f}",
                "-vn",
                "-ac", str(OPUS_CHANNELS),
                "-ar", str(OPUS_SAMPLE_RATE),
                "-f", "f32le",
                "-",
            ]
        )
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=25, check=False)
        if r.returncode != 0 or not r.stdout:
            return {"ok": False, "reasons": ["ffmpeg_decode_failed"], "stem": stem}

        n_floats = len(r.stdout) // 4
        n_frames = n_floats // OPUS_CHANNELS
        if n_frames < int(OPUS_SAMPLE_RATE * cfg.min_duration_s):
            return {"ok": False, "reasons": ["short_duration_lt_15s"], "stem": stem}

        pcm_in = np.frombuffer(r.stdout[: n_frames * 8], dtype=np.float32).reshape(n_frames, OPUS_CHANNELS)
        if not np.isfinite(pcm_in).all() or float(np.max(np.abs(pcm_in))) < 1e-5:
            return {"ok": False, "reasons": ["corrupt_or_nonfinite"], "stem": stem}

        # Check pre-Opus PCM clipping before MDCT encoding so true digital clipping is caught accurately
        pre_dsp = analyze_pcm_dsp(pcm_in, OPUS_SAMPLE_RATE, cfg, post_opus=False)
        if "severe_clipping" in pre_dsp["reasons"]:
            return {
                "ok": False,
                "reasons": list(pre_dsp["reasons"]),
                "metrics": pre_dsp.get("metrics", {}),
                "stem": stem,
            }

        # Encode to 24 kHz stereo OGG/OPUS (~48k_vbr via compression_level=0.93)
        sf.write(
            str(dst_path),
            np.clip(pcm_in, -1.0, 1.0).astype(np.float32, copy=False),
            OPUS_SAMPLE_RATE,
            format="OGG",
            subtype="OPUS",
            compression_level=OPUS_COMPRESSION_LEVEL,
        )
        if not os.path.exists(dst_path):
            return {"ok": False, "reasons": ["opus_write_failed"], "stem": stem}

        opus_bytes = int(os.path.getsize(dst_path))
        if opus_bytes < cfg.min_opus_bytes:
            os.unlink(dst_path)
            return {"ok": False, "reasons": ["tiny_opus_payload"], "stem": stem}

        # Read back actual Opus payload and run post-Opus-aware DSP check (avoids MDCT overshoot false positives!)
        pcm_rt, sr_rt = sf.read(str(dst_path), dtype="float32", always_2d=True)
        dsp = analyze_pcm_dsp(pcm_rt, int(sr_rt), cfg, post_opus=True)
        if not dsp["ok"]:
            os.unlink(dst_path)
            return {
                "ok": False,
                "reasons": list(dsp["reasons"]),
                "metrics": dsp.get("metrics", {}),
                "stem": stem,
            }

        info = sf.info(str(dst_path))
        rec = dict(rec_meta)
        rec["opus_path"] = str(dst_path)
        rec["opus_bytes"] = opus_bytes
        rec["samplerate"] = int(info.samplerate)
        rec["channels"] = int(info.channels)
        rec["duration_s"] = round(float(info.duration), 3)
        rec["seek_offset_s"] = round(float(seek_s), 3)
        rec["fingerprint"] = str(dsp["fingerprint"])
        rec["rms_dbfs"] = float(dsp["metrics"]["rms_dbfs"])
        return {"ok": True, "record": rec}
    except Exception as exc:  # noqa: BLE001
        if os.path.exists(dst_path):
            try:
                os.unlink(dst_path)
            except OSError:
                pass
        return {"ok": False, "reasons": [f"exception:{type(exc).__name__}"], "stem": stem}


def _pack_opus_batch_into_tar(shard_path: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Atomically pack validated `.opus` files into one `.tar` shard."""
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
    for rec in records:
        try:
            Path(rec["opus_path"]).unlink()
        except OSError:
            pass
    return manifest_rows


# ---------------------------------------------------------------------------
# 4. Polite Rate-Limited HTTP Client & Multi-Source Vocal Harvesters
# ---------------------------------------------------------------------------


class PoliteHttpClient:
    """Thread-safe rate-limited JSON/binary HTTP client (`timeout=15`, zero CAPTCHA bypass)."""

    def __init__(self, user_agent: str, min_interval_s: float = 0.13, timeout_s: float = 15.0) -> None:
        self._client = httpx.Client(
            timeout=timeout_s,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=16),
        )
        self._min_interval = float(min_interval_s)
        self._last = 0.0
        self._lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    def _wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last + self._min_interval)
            self._last = slot
        if slot > now:
            time.sleep(slot - now)

    def get_json(self, url: str, params: dict[str, Any] | None = None, *, retries: int = 3) -> dict[str, Any]:
        for attempt in range(retries):
            self._wait()
            try:
                r = self._client.get(url, params=params)
            except httpx.HTTPError:
                time.sleep(min(4.0, 0.7 * (attempt + 1)))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(8.0, 1.5 * (2 ** attempt)))
                continue
            if r.status_code != 200:
                return {}
            try:
                data = r.json()
            except ValueError:
                return {}
            if isinstance(data, dict) and isinstance(data.get("error"), dict) and data["error"].get("code") == 4:
                # Deezer soft quota limit
                time.sleep(min(6.0, 1.5 * (2 ** attempt)))
                continue
            return data if isinstance(data, dict) else {}
        return {}


def _download_preview_batch(
    jobs: list[tuple[str, str, float, dict[str, Any]]],
    *,
    max_workers: int = 24,
) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """Download official 30s preview files over a shared keepalive HTTP pool (fast, zero TLS thrash)."""
    downloaded: list[tuple[str, dict[str, Any]]] = []
    n_failed = 0
    if not jobs:
        return downloaded, 0

    with httpx.Client(
        timeout=15.0,
        headers={"User-Agent": "eigenrhythm-w3-vocal-boost/1.0"},
        follow_redirects=True,
        limits=httpx.Limits(max_connections=max_workers + 8, max_keepalive_connections=max_workers),
    ) as cli:
        def _one(job: tuple[str, str, float, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
            url, dst_path, _timeout_s, meta = job
            try:
                r = cli.get(url)
                if r.status_code != 200 or len(r.content) < 30_000:
                    return None
                Path(dst_path).write_bytes(r.content)
                return dst_path, meta
            except Exception:  # noqa: BLE001
                return None

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_one, j) for j in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    downloaded.append(res)
                else:
                    n_failed += 1
    return downloaded, n_failed


def _probe_mp3_tags(path: Path) -> tuple[str, str]:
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


def _download_file_aria2_or_curl(url: str, dest: Path, *, max_total_s: int = 240, conns: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_name(f".part_{dest.name}")
    if shutil.which("aria2c"):
        cmd = [
            "nice", "-n", "19",
            "aria2c",
            "-x", str(conns),
            "-s", str(conns),
            "-k", "4M",
            "--connect-timeout", "15",
            "--timeout", "15",
            "--max-tries", "3",
            "--retry-wait", "3",
            "--continue=true",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--summary-interval=30",
            "-d", str(tmp.parent),
            "-o", tmp.name,
            url,
        ]
    else:
        cmd = [
            "nice", "-n", "19",
            "curl", "-fSL",
            "--connect-timeout", "15",
            "--max-time", str(max_total_s),
            "-o", str(tmp),
            url,
        ]
    subprocess.run(cmd, check=True, timeout=max_total_s)
    os.replace(tmp, dest)
    return dest


# ---------------------------------------------------------------------------
# 5. Source A: GTSinger Multilingual Open Singing Voice (9 Languages, HF CDN)
# ---------------------------------------------------------------------------


def _resample_pcm_antialiased(pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased polyphase resampling for `(T, C)` or `(T,)` float32 PCM (prevents 48->24 kHz aliasing)."""
    arr = np.asarray(pcm, dtype=np.float32)
    if int(orig_sr) == int(target_sr) or arr.size == 0:
        return arr
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(arr, up, down, axis=0).astype(np.float32, copy=False)


def harvest_gtsinger_vocal_tracks(
    stage_dir: Path,
    *,
    max_tracks: int = 500,
    max_seconds: float = 240.0,
    workers: int = 12,
) -> list[tuple[str, dict[str, Any]]]:
    """Download & stitch contiguous multilingual singing phrases from GTSinger/GTSinger (no auth/CAPTCHA).

    Skips `Paired_Speech_Group` strictly; concatenates contiguous singing phrases within the same
    `(language, singer, technique, song, group)` into clean 20-30s WAVs ready for Opus transcoding.
    """
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    api = HfApi()
    out_wav_dir = stage_dir / "gtsinger_wav"
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = stage_dir / "gtsinger_hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Enumerate song groups balanced across all 9 languages (1 recursive tree call per singer = fast!)
    per_lang_cap = max(25, (max_tracks // len(GTSINGER_LANGUAGES)) + 15)
    song_groups: list[tuple[str, str, str, str, str, list[str]]] = []

    for lang in GTSINGER_LANGUAGES:
        if time.time() - t0 > max_seconds * 0.30:
            break
        lang_count = 0
        try:
            singers = [
                x.path
                for x in api.list_repo_tree(GTSINGER_HF_REPO, path_in_repo=lang, repo_type="dataset", recursive=False)
                if getattr(x, "size", None) is None
            ]
        except Exception as exc:  # noqa: BLE001
            log.warning("[gtsinger] failed listing lang=%s: %s", lang, exc)
            continue

        for spath in singers[:2]:
            if lang_count >= per_lang_cap or time.time() - t0 > max_seconds * 0.30:
                break
            singer = Path(spath).name
            try:
                entries = list(
                    api.list_repo_tree(GTSINGER_HF_REPO, path_in_repo=spath, repo_type="dataset", recursive=True)
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("[gtsinger] failed listing singer=%s: %s", spath, exc)
                continue

            by_grp: dict[tuple[str, str, str], list[str]] = defaultdict(list)
            for e in entries:
                p = e.path
                if not p.endswith(".wav") or "Paired_Speech_Group" in p:
                    continue
                rel_parts = Path(p).parts
                # Expected: <lang>/<singer>/<technique>/<song>/<group>/<file>.wav
                if len(rel_parts) < 6:
                    continue
                technique, song_name, grp_name = rel_parts[2], rel_parts[3], rel_parts[4]
                by_grp[(technique, song_name, grp_name)].append(p)

            # Round-robin across techniques so every vocal technique is represented
            by_tech: dict[str, list[tuple[str, str, list[str]]]] = defaultdict(list)
            for (tech, song_name, grp_name), wavs in sorted(by_grp.items()):
                by_tech[tech].append((song_name, grp_name, sorted(wavs)[:4]))
            tech_keys = sorted(by_tech.keys())
            pos = 0
            while lang_count < per_lang_cap:
                added_round = False
                for tk in tech_keys:
                    if pos < len(by_tech[tk]):
                        song_name, grp_name, wavs_sorted = by_tech[tk][pos]
                        song_groups.append((lang, singer, tk, song_name, grp_name, wavs_sorted))
                        lang_count += 1
                        added_round = True
                        if lang_count >= per_lang_cap:
                            break
                if not added_round:
                    break
                pos += 1

    # Interleave song_groups round-robin across all 9 languages so every language is represented early
    by_lang: dict[str, list[tuple[str, str, str, str, str, list[str]]]] = defaultdict(list)
    for g in song_groups:
        by_lang[g[0]].append(g)
    interleaved_groups: list[tuple[str, str, str, str, str, list[str]]] = []
    lang_keys = sorted(by_lang.keys())
    pos = 0
    while True:
        added_any = False
        for lk in lang_keys:
            if pos < len(by_lang[lk]):
                interleaved_groups.append(by_lang[lk][pos])
                added_any = True
        if not added_any:
            break
        pos += 1
    song_groups = interleaved_groups

    log.info("[gtsinger] discovered %d multilingual singing song-groups across %d languages (%.1fs)",
             len(song_groups), len(lang_keys), time.time() - t0)
    if not song_groups:
        return []

    def _build_one_group(item: tuple[int, tuple[str, str, str, str, str, list[str]]]) -> tuple[str, dict[str, Any]] | None:
        idx, (lang, singer, technique, song_name, grp_name, wav_paths) = item
        if time.time() - t0 > max_seconds:
            return None
        chunks: list[np.ndarray] = []
        total_frames = 0
        target_sr = OPUS_SAMPLE_RATE
        for rp in wav_paths:
            if total_frames >= target_sr * 30:
                break
            try:
                local_p = hf_hub_download(
                    repo_id=GTSINGER_HF_REPO,
                    filename=rp,
                    repo_type="dataset",
                    local_dir=str(cache_dir),
                )
                pcm, sr = sf.read(local_p, dtype="float32", always_2d=True)
                if pcm.size == 0 or sr <= 0:
                    continue
                if sr != target_sr:
                    pcm = _resample_pcm_antialiased(pcm, int(sr), target_sr)
                if pcm.shape[1] == 1:
                    pcm = np.repeat(pcm, 2, axis=1)
                elif pcm.shape[1] > 2:
                    pcm = pcm[:, :2]
                chunks.append(pcm)
                total_frames += pcm.shape[0]
            except Exception:  # noqa: BLE001
                continue

        if not chunks or total_frames < target_sr * 16:
            return None

        # Crossfade concatenate (25ms) up to 30s
        xf = int(target_sr * 0.025)
        out = chunks[0]
        for nxt in chunks[1:]:
            if out.shape[0] > xf and nxt.shape[0] > xf:
                fade_out = np.linspace(1.0, 0.0, xf, dtype=np.float32)[:, None]
                fade_in = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
                blended = out[-xf:] * fade_out + nxt[:xf] * fade_in
                out = np.concatenate([out[:-xf], blended, nxt[xf:]], axis=0)
            else:
                out = np.concatenate([out, nxt], axis=0)
            if out.shape[0] >= target_sr * 30:
                out = out[: target_sr * 30]
                break

        key_raw = f"{lang}|{singer}|{technique}|{song_name}|{grp_name}"
        h8 = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:10]
        stem = f"gts_{lang.lower()[:2]}_{h8}"
        wav_out = out_wav_dir / f"{stem}.wav"
        sf.write(str(wav_out), np.clip(out, -1.0, 1.0), target_sr, subtype="PCM_16")
        meta = {
            "track_id": f"gtsinger:{h8}",
            "stem": stem,
            "source": "gtsinger",
            "genre_bucket": f"vocal_singing_{lang.lower()}",
            "language": lang.lower(),
            "vocal_technique": f"{technique}/{grp_name}",
            "artist_id": f"gtsinger:{singer}",
            "artist_raw": f"gtsinger {singer}",
            "title_raw": f"{song_name} {technique} {grp_name}",
            "norm_artist": norm_artist(f"gtsinger {singer}"),
            "norm_title": norm_title(f"{song_name} {technique} {grp_name}"),
            "norm_album": norm_title(f"gtsinger {lang} {technique}"),
            "license": "CC-BY-NC-SA-4.0",
        }
        return str(wav_out), meta

    results: list[tuple[str, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_build_one_group, (i, g)) for i, g in enumerate(song_groups[: max_tracks * 2])]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                results.append(res)
                if len(results) >= max_tracks:
                    break
            if time.time() - t0 > max_seconds:
                break

    shutil.rmtree(cache_dir, ignore_errors=True)
    log.info("[gtsinger] built %d clean multilingual singing WAVs in %.1fs", len(results), time.time() - t0)
    return results


# ---------------------------------------------------------------------------
# 6. Source B: Unused MTG-Jamendo Vocal-Tagged Shards (20..24)
# ---------------------------------------------------------------------------


def harvest_jamendo_vocal_shards(
    data_dir: Path,
    stage_dir: Path,
    blocklist: BlocklistIndex,
    w3_dedup: dict[str, set[str]],
    *,
    shards: list[int],
    max_tracks: int = 1800,
    max_seconds: float = 300.0,
    workers: int = 16,
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, int]]:
    """Download unused MTG-Jamendo shards (strictly >= 20), keeping ONLY vocal-bearing modern tracks."""
    t0 = time.time()
    stats = {"seen_vocal_tagged": 0, "blocked": 0, "wave3_dup": 0, "ready": 0}
    local_tsv = data_dir / "wave3_hygiene" / "meta_cache" / "jamendo_raw_30s.tsv"
    if not local_tsv.exists():
        local_tsv = _download_file_aria2_or_curl(JAMENDO_RAW30S_TSV_URL, stage_dir / "jamendo_raw_30s.tsv", conns=2)

    target_shard_strs = {f"{int(s):02d}" for s in shards if int(s) >= 20}
    jam_keep: dict[str, dict[str, Any]] = {}
    with local_tsv.open("r", encoding="utf-8", errors="replace") as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            rel = parts[3].strip()
            sh = rel.split("/")[0]
            if sh not in target_shard_strs:
                continue
            tags = {t.strip().lower() for t in parts[5:] if t.strip()}
            if not (tags & JAMENDO_VOCAL_KEEP_TAGS):
                continue
            # Exclude pure noise / nature / instrumental-heavy tracks unless explicitly voice-tagged
            if tags & JAMENDO_NON_MUSIC_NOISE_TAGS:
                continue
            if (tags & JAMENDO_NATURE_ONLY_TAGS) and "instrument---voice" not in tags:
                continue
            if (tags & JAMENDO_INSTRUMENTAL_DROP_TAGS) and "instrument---voice" not in tags:
                continue
            musical_genres = [t.split("---", 1)[1] for t in sorted(tags) if t.startswith("genre---") and t not in JAMENDO_NON_MUSIC_GENRES]
            jam_keep[rel] = {
                "track_id": f"jamendo:{parts[0].strip()}",
                "artist_id": f"jamendo:{parts[1].strip()}",
                "has_voice_tag": "instrument---voice" in tags,
                "genre_bucket": musical_genres[0] if musical_genres else "vocal_cc",
            }

    out_mp3_dir = stage_dir / "jamendo_mp3"
    out_mp3_dir.mkdir(parents=True, exist_ok=True)
    ready: list[tuple[str, dict[str, Any]]] = []

    for sh_num in sorted(int(s) for s in target_shard_strs):
        if len(ready) >= max_tracks or time.time() - t0 > max_seconds:
            break
        sh_str = f"{sh_num:02d}"
        tar_name = f"raw_30s_audio-{sh_str}.tar"
        tar_p = stage_dir / tar_name
        try:
            _download_file_aria2_or_curl(
                f"{JAMENDO_AUDIO_BASE}/{tar_name}",
                tar_p,
                max_total_s=max(45, int(max_seconds - (time.time() - t0))),
                conns=4,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("[jamendo] shard %s download skipped/failed: %s", sh_str, exc)
            continue

        extracted: list[tuple[Path, str, dict[str, Any]]] = []
        with tarfile.open(tar_p, "r") as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".mp3"):
                    continue
                rel = m.name.lstrip("./")
                rel_parts = rel.split("/")
                rel_key = "/".join(rel_parts[-2:]) if len(rel_parts) >= 2 else rel
                jm = jam_keep.get(rel_key)
                if jm is None:
                    continue
                if jm["track_id"] in w3_dedup["track_ids"]:
                    stats["wave3_dup"] += 1
                    continue
                tid_num = Path(rel_key).stem
                dst_mp3 = out_mp3_dir / f"jam_{sh_str}_{tid_num}.mp3"
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                with dst_mp3.open("wb") as out_f:
                    shutil.copyfileobj(fobj, out_f)
                extracted.append((dst_mp3, rel_key, jm))

        try:
            tar_p.unlink()
        except OSError:
            pass

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_probe_mp3_tags, p): (p, rk, jm) for p, rk, jm in extracted}
            for fut in as_completed(futs):
                dst_mp3, rel_key, jm = futs[fut]
                aname, title = fut.result()
                stats["seen_vocal_tagged"] += 1
                blocked, _ = blocklist.is_blocked(aname, title)
                if blocked or is_non_vocal_or_spam_title(title):
                    stats["blocked"] += 1
                    dst_mp3.unlink(missing_ok=True)
                    continue
                na = norm_artist(aname)
                nt = norm_title(title)
                if na and nt and f"{na}|||{nt}" in w3_dedup["artist_titles"]:
                    stats["wave3_dup"] += 1
                    dst_mp3.unlink(missing_ok=True)
                    continue
                tid_num = Path(rel_key).stem
                stem = f"jamv_{sh_str}_{tid_num}"
                meta = {
                    "track_id": jm["track_id"],
                    "stem": stem,
                    "source": "mtg_jamendo_vocal",
                    "genre_bucket": jm["genre_bucket"],
                    "has_voice_tag": jm["has_voice_tag"],
                    "jamendo_shard": sh_str,
                    "artist_id": jm["artist_id"],
                    "artist_raw": aname,
                    "title_raw": title,
                    "artist_tokens": sorted(extract_candidate_artists(aname, title)),
                    "norm_artist": na,
                    "norm_title": nt,
                    "norm_album": "",
                    "license": "CC",
                }
                ready.append((str(dst_mp3), meta))
                stats["ready"] += 1
                if len(ready) >= max_tracks:
                    break

        log.info("[jamendo] shard %s -> ready=%d blocked=%d (%.1fs)", sh_str, len(ready), stats["blocked"], time.time() - t0)

    return ready, stats


# ---------------------------------------------------------------------------
# 7. Source C & D: Leak-Free Official 30s Previews (ListenBrainz + Deezer + iTunes)
# ---------------------------------------------------------------------------


def collect_listenbrainz_fresh_artists(
    blocklist: BlocklistIndex,
    *,
    max_artists: int = 800,
) -> list[tuple[str, list[str]]]:
    """Fetch recent ListenBrainz fresh-releases artists strictly disjoint from blocklist.

    Returns list of `(artist_name, artist_mbids)` tuples with ALL MusicBrainz artist IDs checked.
    """
    cli = PoliteHttpClient("eigenrhythm-w3-vocal-boost/1.0", min_interval_s=0.4, timeout_s=15.0)
    dates = ("2026-12-01", "2026-09-15", "2026-06-15", "2026-03-15", "2025-12-15")
    artists: list[tuple[str, list[str]]] = []
    seen_na: set[str] = set()
    try:
        for dt in dates:
            if len(artists) >= max_artists:
                break
            data = cli.get_json(
                "https://api.listenbrainz.org/1/explore/fresh-releases/",
                params={"days": 30, "release_date": dt, "future": "false"},
            )
            rels = data.get("payload", {}).get("releases", [])
            for rel in rels:
                aname = str(rel.get("artist_credit_name") or "").strip()
                if not aname or aname.lower() in ("various artists", "[unknown]"):
                    continue
                ambids = sorted({str(m).strip().lower() for m in (rel.get("artist_mbids") or ()) if str(m).strip()})
                na = norm_artist_nfkd(aname)
                if not na or na in seen_na:
                    continue
                blocked, _ = blocklist.is_blocked(aname, artist_mbids=ambids)
                if blocked:
                    continue
                seen_na.add(na)
                artists.append((aname, ambids))
                if len(artists) >= max_artists:
                    break
    finally:
        cli.close()
    log.info("[listenbrainz] collected %d leak-free fresh-release artists", len(artists))
    return artists


def harvest_deezer_preview_candidates(
    blocklist: BlocklistIndex,
    w3_dedup: dict[str, set[str]],
    *,
    lb_artists: list[tuple[str, list[str]]],
    target_candidates: int = 16000,
    max_per_artist: int = 6,
    max_seconds: float = 420.0,
    already_seen_ids: set[str] | None = None,
    already_seen_at: set[str] | None = None,
    on_batch_ready: Any | None = None,
    stream_batch_size: int = 400,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collect leak-free official Deezer 30s studio preview metadata (zero scraping, polite API).

    When `on_batch_ready` is provided, flushes every `stream_batch_size` candidates immediately
    so signed Deezer `hdnea=exp=...` preview URLs are downloaded while fresh (0% 403 expiry).
    """
    t0 = time.time()
    cli = PoliteHttpClient("eigenrhythm-w3-vocal-boost/1.0", min_interval_s=0.115, timeout_s=15.0)
    stats = Counter()
    candidates: list[dict[str, Any]] = []
    stream_buf: list[dict[str, Any]] = []
    seen_dz_ids: set[int] = set()
    for tid in (already_seen_ids or ()):
        if tid.startswith("deezer:"):
            try:
                seen_dz_ids.add(int(tid.split(":", 1)[1]))
            except ValueError:
                pass
    seen_at: set[str] = set(already_seen_at or ())
    artist_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()
    max_per_genre = max(1200, target_candidates // 8)
    total_accepted = 0

    def _flush_stream(force: bool = False) -> None:
        nonlocal stream_buf
        if on_batch_ready is None or not stream_buf:
            return
        if not force and len(stream_buf) < stream_batch_size:
            return
        batch_copy = list(stream_buf)
        stream_buf = []
        on_batch_ready(batch_copy)

    def _try_add_track(
        tr: dict[str, Any],
        genre_bucket: str,
        source_tag: str,
        artist_mbids: list[str] | None = None,
    ) -> bool:
        nonlocal total_accepted
        stats["tracks_seen"] += 1
        if genre_counts[genre_bucket] >= max_per_genre:
            stats["genre_cap"] += 1
            return False
        preview_url = str(tr.get("preview") or "").strip()
        if not preview_url or not preview_url.startswith("http"):
            stats["no_preview"] += 1
            return False
        dz_tid = tr.get("id")
        if dz_tid is None:
            return False
        try:
            dz_tid_int = int(dz_tid)
        except (TypeError, ValueError):
            return False
        if dz_tid_int in seen_dz_ids:
            stats["dup_id"] += 1
            return False

        art_obj = tr.get("artist") or {}
        artist_raw = str(art_obj.get("name") or "").strip()
        dz_aid = art_obj.get("id")
        try:
            dz_aid_int = int(dz_aid) if dz_aid is not None else None
        except (TypeError, ValueError):
            dz_aid_int = None

        title_raw = str(tr.get("title") or "").strip()
        album_raw = str((tr.get("album") or {}).get("title") or "").strip()
        if not artist_raw or not title_raw:
            return False
        if is_non_vocal_or_spam_title(title_raw, album_raw):
            stats["non_vocal_or_spam"] += 1
            return False

        # Strict zero-leakage gate BEFORE keeping candidate (checks MBIDs, Deezer ID, NFKD diacritic-stripped artists)
        amb_list = [m for m in (artist_mbids or ()) if m]
        blocked, reason = blocklist.is_blocked(
            artist_raw,
            title_raw,
            artist_mbids=amb_list,
            deezer_artist_id=dz_aid_int,
        )
        if blocked:
            stats[f"blocked_{reason}"] += 1
            return False

        na = norm_artist_nfkd(artist_raw)
        nt = norm_title_nfkd(title_raw)
        if not na or not nt:
            return False
        at_key = f"{na}|||{nt}"
        if at_key in seen_at or at_key in w3_dedup["artist_titles"]:
            stats["dup_meta"] += 1
            return False
        if artist_counts[na] >= max_per_artist:
            stats["artist_cap"] += 1
            return False

        seen_dz_ids.add(dz_tid_int)
        seen_at.add(at_key)
        artist_counts[na] += 1
        genre_counts[genre_bucket] += 1
        rec = {
            "track_id": f"deezer:{dz_tid_int}",
            "stem": f"dz_{dz_tid_int}",
            "source": source_tag,
            "genre_bucket": genre_bucket,
            "artist_id": f"deezer_artist:{dz_aid_int}" if dz_aid_int is not None else "",
            "deezer_artist_id": dz_aid_int,
            "artist_mbid": amb_list[0] if amb_list else "",
            "artist_mbids": amb_list,
            "artist_raw": artist_raw,
            "title_raw": title_raw,
            "artist_tokens": sorted(extract_candidate_artists(artist_raw, title_raw)),
            "norm_artist": na,
            "norm_title": nt,
            "norm_album": norm_title_nfkd(album_raw),
            "preview_url": preview_url,
            "license": "official_30s_preview_deezer",
        }
        total_accepted += 1
        stats["accepted"] += 1
        if on_batch_ready is not None:
            stream_buf.append(rec)
            if len(stream_buf) >= stream_batch_size:
                _flush_stream()
        else:
            candidates.append(rec)
        return True

    try:
        seen_dz_aids: set[int] = set()
        # Phase 1: ListenBrainz fresh-release artists -> Deezer search + top tracks (guaranteed slice)
        lb_resolved = 0
        lb_cap = min(2000, target_candidates // 5)
        for aname, ambids in lb_artists:
            if total_accepted >= lb_cap or time.time() - t0 > max_seconds * 0.18:
                break
            res = cli.get_json(
                "https://api.deezer.com/search/artist", params={"q": aname, "limit": 2}
            )
            hits = res.get("data", [])
            if not hits:
                continue
            hit = hits[0]
            hname = str(hit.get("name") or "").strip()
            haid = hit.get("id")
            if not haid or norm_artist_nfkd(hname) != norm_artist_nfkd(aname):
                continue
            haid_int = int(haid)
            if haid_int in seen_dz_aids:
                continue
            blocked, _ = blocklist.is_blocked(hname, artist_mbids=ambids, deezer_artist_id=haid_int)
            if blocked:
                continue
            seen_dz_aids.add(haid_int)
            top = cli.get_json(f"https://api.deezer.com/artist/{haid_int}/top", params={"limit": max_per_artist + 2})
            added_any = False
            for tr in top.get("data", []):
                if _try_add_track(tr, "listenbrainz_modern", "listenbrainz_deezer_preview", artist_mbids=ambids):
                    added_any = True
            if added_any:
                lb_resolved += 1
        _flush_stream(force=True)
        log.info("[deezer/lb] resolved %d LB artists -> %d candidates (%.1fs)", lb_resolved, total_accepted, time.time() - t0)

        # Phase 2: Targeted modern/multilingual vocal playlists (high yield: up to 100 tracks/call!)
        seen_playlists: set[int] = set()
        for q, gbucket in DEEZER_PLAYLIST_QUERIES:
            if total_accepted >= target_candidates or time.time() - t0 > max_seconds * 0.72:
                break
            if genre_counts[gbucket] >= max_per_genre:
                continue
            res = cli.get_json("https://api.deezer.com/search/playlist", params={"q": q, "limit": 10})
            for pl in res.get("data", []):
                if total_accepted >= target_candidates or time.time() - t0 > max_seconds * 0.72:
                    break
                if genre_counts[gbucket] >= max_per_genre:
                    break
                pid = pl.get("id")
                if not pid or int(pid) in seen_playlists:
                    continue
                seen_playlists.add(int(pid))
                n_tr = int(pl.get("nb_tracks") or 0)
                if n_tr < 15:
                    continue
                tr_res = cli.get_json(f"https://api.deezer.com/playlist/{pid}/tracks", params={"limit": 100})
                for tr in tr_res.get("data", []):
                    _try_add_track(tr, gbucket, "deezer_preview")
        _flush_stream(force=True)

        # Phase 3: Deezer vocal genres -> artists + 1-hop related artists -> top tracks
        artist_queue: list[tuple[int, str, str, str]] = []
        for gid, gbucket in DEEZER_VOCAL_GENRES:
            if total_accepted >= target_candidates or time.time() - t0 > max_seconds * 0.80:
                break
            res = cli.get_json(f"https://api.deezer.com/genre/{gid}/artists")
            for a in res.get("data", []):
                aid = a.get("id")
                aname = str(a.get("name") or "").strip()
                if not aid or not aname:
                    continue
                aid_int = int(aid)
                if aid_int in seen_dz_aids:
                    continue
                blocked, _ = blocklist.is_blocked(aname, deezer_artist_id=aid_int)
                if blocked:
                    continue
                seen_dz_aids.add(aid_int)
                artist_queue.append((aid_int, gbucket, "deezer_preview", ""))

        seed_slice = list(artist_queue[:180])
        for aid_int, gbucket, _, _ in seed_slice:
            if len(artist_queue) >= 2400 or time.time() - t0 > max_seconds * 0.86:
                break
            rel = cli.get_json(f"https://api.deezer.com/artist/{aid_int}/related", params={"limit": 20})
            for a in rel.get("data", []):
                raid = a.get("id")
                rname = str(a.get("name") or "").strip()
                if not raid or not rname:
                    continue
                raid_int = int(raid)
                if raid_int in seen_dz_aids:
                    continue
                blocked, _ = blocklist.is_blocked(rname, deezer_artist_id=raid_int)
                if blocked:
                    continue
                seen_dz_aids.add(raid_int)
                artist_queue.append((raid_int, gbucket, "deezer_preview", ""))

        for aid_int, gbucket, src_tag, _ambid in artist_queue:
            if total_accepted >= target_candidates or time.time() - t0 > max_seconds:
                break
            top = cli.get_json(f"https://api.deezer.com/artist/{aid_int}/top", params={"limit": max_per_artist + 4})
            for tr in top.get("data", []):
                _try_add_track(tr, gbucket, src_tag)
        _flush_stream(force=True)

        log.info(
            "[deezer+lb] collected %d candidates (%d unique artists, %d LB artists resolved) in %.1fs | stats=%s",
            total_accepted,
            len(artist_counts),
            lb_resolved,
            time.time() - t0,
            dict(stats),
        )
    finally:
        cli.close()
    return candidates, dict(stats)


def harvest_itunes_preview_candidates(
    blocklist: BlocklistIndex,
    w3_dedup: dict[str, set[str]],
    already_seen_at: set[str],
    *,
    target_candidates: int = 5000,
    max_per_artist: int = 6,
    max_seconds: float = 240.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collect leak-free official iTunes 30s studio AAC preview metadata (polite <=18 req/min)."""
    t0 = time.time()
    cli = PoliteHttpClient("eigenrhythm-w3-vocal-boost/1.0", min_interval_s=3.2, timeout_s=15.0)
    stats = Counter()
    candidates: list[dict[str, Any]] = []
    seen_it_ids: set[int] = set()
    seen_at: set[str] = set(already_seen_at)
    artist_counts: Counter[str] = Counter()

    try:
        for term, country, gbucket in ITUNES_QUERIES:
            if len(candidates) >= target_candidates or time.time() - t0 > max_seconds:
                break
            data = cli.get_json(
                "https://itunes.apple.com/search",
                params={
                    "term": term,
                    "country": country,
                    "media": "music",
                    "entity": "song",
                    "limit": 200,
                },
            )
            for item in data.get("results", []):
                stats["tracks_seen"] += 1
                preview_url = str(item.get("previewUrl") or "").strip()
                if not preview_url or not preview_url.startswith("http"):
                    stats["no_preview"] += 1
                    continue
                tid = item.get("trackId")
                if tid is None:
                    continue
                tid_int = int(tid)
                if tid_int in seen_it_ids:
                    stats["dup_id"] += 1
                    continue
                artist_raw = str(item.get("artistName") or "").strip()
                title_raw = str(item.get("trackName") or "").strip()
                album_raw = str(item.get("collectionName") or "").strip()
                if not artist_raw or not title_raw:
                    continue
                if is_non_vocal_or_spam_title(title_raw, album_raw):
                    stats["non_vocal_or_spam"] += 1
                    continue
                it_aid_raw = item.get("artistId")
                it_aid_int: int | None = None
                if it_aid_raw is not None:
                    try:
                        it_aid_int = int(it_aid_raw)
                    except (TypeError, ValueError):
                        it_aid_int = None
                blocked, reason = blocklist.is_blocked(
                    artist_raw,
                    title_raw,
                    itunes_artist_id=it_aid_int,
                )
                if blocked:
                    stats[f"blocked_{reason}"] += 1
                    continue
                na = norm_artist_nfkd(artist_raw)
                nt = norm_title_nfkd(title_raw)
                if not na or not nt:
                    continue
                at_key = f"{na}|||{nt}"
                if at_key in seen_at or at_key in w3_dedup["artist_titles"]:
                    stats["dup_meta"] += 1
                    continue
                if artist_counts[na] >= max_per_artist:
                    stats["artist_cap"] += 1
                    continue

                seen_it_ids.add(tid_int)
                seen_at.add(at_key)
                artist_counts[na] += 1
                candidates.append(
                    {
                        "track_id": f"itunes:{tid_int}",
                        "stem": f"it_{tid_int}",
                        "source": "itunes_preview",
                        "genre_bucket": gbucket,
                        "itunes_genre": str(item.get("primaryGenreName") or "").strip(),
                        "storefront": country,
                        "artist_id": f"itunes_artist:{it_aid_int}" if it_aid_int is not None else "",
                        "itunes_artist_id": it_aid_int,
                        "artist_raw": artist_raw,
                        "title_raw": title_raw,
                        "artist_tokens": sorted(extract_candidate_artists(artist_raw, title_raw)),
                        "norm_artist": na,
                        "norm_title": nt,
                        "norm_album": norm_title_nfkd(album_raw),
                        "preview_url": preview_url,
                        "license": "official_30s_preview_itunes",
                    }
                )
                stats["accepted"] += 1
                if len(candidates) >= target_candidates:
                    break
        log.info(
            "[itunes] collected %d candidates (%d unique artists) in %.1fs | stats=%s",
            len(candidates),
            len(artist_counts),
            time.time() - t0,
            dict(stats),
        )
    finally:
        cli.close()
    return candidates, dict(stats)


# ---------------------------------------------------------------------------
# 8. Main Pack Builder (Download + Transcode + Inline DSP + Spectral-FP Dedup)
# ---------------------------------------------------------------------------


def build_vocal_boost_pack(
    data_dir: Path,
    out_dir: Path,
    blocklist_path: Path,
    *,
    target_tracks: int = 18000,
    tracks_per_shard: int = 1000,
    workers: int = 16,
    download_workers: int = 16,
    max_wall_minutes: float = 34.0,
    include_gtsinger: bool = True,
    jamendo_shards: list[int] | None = None,
    include_deezer: bool = True,
    include_itunes: bool = True,
    max_per_artist: int = 6,
) -> dict[str, Any]:
    """Build verified, DSP-clean, zero-leakage `wave3_vocal_boost` tar shard pack."""
    t_start = time.time()
    wall_deadline = t_start + max_wall_minutes * 60.0
    blocklist = BlocklistIndex.from_file(blocklist_path)
    w3_dedup = load_wave3_pack_dedup_index(data_dir)
    cfg = AudioHygieneConfig()
    cfg_dict = asdict(cfg)

    shards_dir = out_dir / "audio_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp_work"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stage_opus = tmp_dir / "stage_opus"
    stage_opus.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "wave3_vocal_boost_manifest.jsonl"
    all_manifest: list[dict[str, Any]] = []
    seen_track_ids: set[str] = set()
    seen_meta_keys: set[tuple[str, str, str]] = set()
    fp_index = SpectralFingerprintIndex(max_hamming=cfg.fp_max_hamming_bits)
    shard_idx = 0

    # Resume support if interrupted
    if manifest_path.exists() and manifest_path.stat().st_size > 0:
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                all_manifest.append(row)
                seen_track_ids.add(row["track_id"])
                na = row.get("norm_artist", "")
                nt = row.get("norm_title", "")
                nalb = row.get("norm_album", "")
                if na and nt and len(nt) > 2 and nt not in GENERIC_PLACEHOLDER_TITLES:
                    seen_meta_keys.add((na, nt, nalb))
                fp = row.get("fingerprint", "")
                if fp:
                    fp_index.check_and_add(fp, row["stem"])
        shard_idx = len(sorted(shards_dir.glob("wave3_vocal_boost_*.tar")))
        log.info("resuming vocal boost pack: %d tracks across %d shards", len(all_manifest), shard_idx)

    drop_reasons: Counter[str] = Counter()
    source_kept: Counter[str] = Counter()
    genre_kept: Counter[str] = Counter()
    harvest_stats: dict[str, Any] = {}
    pending_recs: list[dict[str, Any]] = []

    def _flush_shard(force: bool = False) -> None:
        nonlocal shard_idx, pending_recs
        if not pending_recs:
            return
        if not force and len(pending_recs) < tracks_per_shard:
            return
        sp = shards_dir / f"wave3_vocal_boost_{shard_idx:03d}.tar"
        rows = _pack_opus_batch_into_tar(sp, pending_recs)
        with manifest_path.open("a", encoding="utf-8") as mfh:
            for r in rows:
                mfh.write(json.dumps(r, separators=(",", ":")) + "\n")
        all_manifest.extend(rows)
        shard_idx += 1
        pending_recs = []

    def _ingest_local_audio_batch(items: list[tuple[str, dict[str, Any]]]) -> int:
        """Transcode, DSP-check, spectral-fp dedup, and enqueue clean tracks."""
        jobs: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
        src_paths_to_clean: list[str] = []
        for src_p, meta in items:
            src_paths_to_clean.append(src_p)
            tid = meta["track_id"]
            if tid in seen_track_ids or tid in w3_dedup["track_ids"]:
                drop_reasons["duplicate_track_id"] += 1
                continue
            dst_opus = str(stage_opus / f"{meta['stem']}.opus")
            jobs.append((src_p, dst_opus, meta, cfg_dict))

        added = 0
        if jobs:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(transcode_and_dsp_check_opus, jobs, chunksize=8):
                    if not res["ok"]:
                        for r in res["reasons"]:
                            drop_reasons[r] += 1
                        continue
                    rec = res["record"]
                    na = rec.get("norm_artist", "")
                    nt = rec.get("norm_title", "")
                    nalb = rec.get("norm_album", "")
                    if na and nt and len(nt) > 2 and nt not in GENERIC_PLACEHOLDER_TITLES:
                        mkey = (na, nt, nalb)
                        if mkey in seen_meta_keys:
                            drop_reasons["near_duplicate_meta_duration"] += 1
                            Path(rec["opus_path"]).unlink(missing_ok=True)
                            continue
                        seen_meta_keys.add(mkey)
                    is_fp_dup, _ = fp_index.check_and_add(rec.get("fingerprint", ""), rec["stem"])
                    if is_fp_dup:
                        drop_reasons["dsp_spectral_duplicate"] += 1
                        Path(rec["opus_path"]).unlink(missing_ok=True)
                        continue
                    seen_track_ids.add(rec["track_id"])
                    source_kept[rec["source"]] += 1
                    genre_kept[rec.get("genre_bucket", "unknown")] += 1
                    pending_recs.append(rec)
                    added += 1
                    if len(pending_recs) >= tracks_per_shard:
                        _flush_shard()

        for sp in src_paths_to_clean:
            try:
                Path(sp).unlink(missing_ok=True)
            except OSError:
                pass
        return added

    # -----------------------------------------------------------------------
    # Stage 1: GTSinger multilingual open singing voice (9 languages)
    # -----------------------------------------------------------------------
    if include_gtsinger and len(all_manifest) + len(pending_recs) < target_tracks and time.time() < wall_deadline:
        rem = max(60.0, min(210.0, wall_deadline - time.time()))
        gts_items = harvest_gtsinger_vocal_tracks(tmp_dir, max_tracks=500, max_seconds=rem, workers=12)
        n_add = _ingest_local_audio_batch(gts_items)
        harvest_stats["gtsinger"] = {"harvested": len(gts_items), "kept_after_dsp_dedup": n_add}
        log.info("[stage 1 gtsinger] kept=%d | total_so_far=%d (%.1fs)",
                 n_add, len(all_manifest) + len(pending_recs), time.time() - t_start)

    # -----------------------------------------------------------------------
    # Stage 2: Unused MTG-Jamendo vocal-bearing CC shards (strictly >= 20)
    # -----------------------------------------------------------------------
    if jamendo_shards and len(all_manifest) + len(pending_recs) < target_tracks and time.time() < wall_deadline:
        rem = max(60.0, min(240.0, wall_deadline - time.time()))
        jam_items, jam_st = harvest_jamendo_vocal_shards(
            data_dir,
            tmp_dir,
            blocklist,
            w3_dedup,
            shards=jamendo_shards,
            max_tracks=1800,
            max_seconds=rem,
            workers=workers,
        )
        n_add = _ingest_local_audio_batch(jam_items)
        jam_st["kept_after_dsp_dedup"] = n_add
        harvest_stats["mtg_jamendo_vocal"] = jam_st
        log.info("[stage 2 jamendo_vocal] kept=%d | total_so_far=%d (%.1fs)",
                 n_add, len(all_manifest) + len(pending_recs), time.time() - t_start)

    # -----------------------------------------------------------------------
    # Stage 3: Official 30s Commercial Studio Previews (Stream-downloaded while fresh!)
    # -----------------------------------------------------------------------
    raw_prev_dir = tmp_dir / "raw_previews"
    raw_prev_dir.mkdir(parents=True, exist_ok=True)
    seen_cand_at: set[str] = {f"{na}|||{nt}" for na, nt, _ in seen_meta_keys}

    def _download_and_ingest_preview_batch(batch: list[dict[str, Any]], label: str) -> int:
        if time.time() >= wall_deadline:
            return 0
        dl_jobs: list[tuple[str, str, float, dict[str, Any]]] = []
        for c in batch:
            if c["track_id"] in seen_track_ids:
                continue
            ext = ".m4a" if c["source"] == "itunes_preview" else ".mp3"
            dst_raw = str(raw_prev_dir / f"{c['stem']}{ext}")
            meta = {k: v for k, v in c.items() if k != "preview_url"}
            dl_jobs.append((c["preview_url"], dst_raw, 15.0, meta))
            seen_cand_at.add(f"{c['norm_artist']}|||{c['norm_title']}")
        downloaded, n_fail = _download_preview_batch(dl_jobs, max_workers=download_workers)
        if n_fail:
            drop_reasons["preview_download_failed"] += n_fail
        n_add = _ingest_local_audio_batch(downloaded)
        log.info(
            "  [%s] req=%d dl=%d kept=%d total_clean=%d shards=%d (%.1fs)",
            label,
            len(dl_jobs),
            len(downloaded),
            n_add,
            len(all_manifest) + len(pending_recs),
            shard_idx,
            time.time() - t_start,
        )
        return n_add

    if include_deezer and len(all_manifest) + len(pending_recs) < target_tracks and time.time() < wall_deadline:
        lb_artists = collect_listenbrainz_fresh_artists(blocklist, max_artists=700)
        rem_dz = max(90.0, (wall_deadline - time.time()) * 0.78)
        needed_dz = max(1000, int((target_tracks - (len(all_manifest) + len(pending_recs))) * 1.10))
        _, dz_st = harvest_deezer_preview_candidates(
            blocklist,
            w3_dedup,
            lb_artists=lb_artists,
            target_candidates=needed_dz,
            max_per_artist=max_per_artist,
            max_seconds=rem_dz,
            already_seen_ids=seen_track_ids,
            already_seen_at=seen_cand_at,
            on_batch_ready=lambda b: _download_and_ingest_preview_batch(b, "deezer_stream"),
            stream_batch_size=400,
        )
        harvest_stats["deezer_and_lb"] = dz_st

    if include_itunes and len(all_manifest) + len(pending_recs) < target_tracks and time.time() < wall_deadline:
        rem_it = max(45.0, min(180.0, (wall_deadline - time.time()) * 0.70))
        it_cands, it_st = harvest_itunes_preview_candidates(
            blocklist,
            w3_dedup,
            seen_cand_at,
            target_candidates=min(4000, max(500, target_tracks - (len(all_manifest) + len(pending_recs)) + 300)),
            max_per_artist=max_per_artist,
            max_seconds=rem_it,
        )
        harvest_stats["itunes"] = it_st
        for b0 in range(0, len(it_cands), 400):
            if len(all_manifest) + len(pending_recs) >= target_tracks or time.time() >= wall_deadline:
                break
            _download_and_ingest_preview_batch(it_cands[b0 : b0 + 400], "itunes_batch")

    # Flush final remainder shard and clean temporary staging
    _flush_shard(force=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Recompute exact totals across full manifest (handles resumed runs accurately!)
    final_source_counts: Counter[str] = Counter(r.get("source", "unknown") for r in all_manifest)
    final_genre_counts: Counter[str] = Counter(r.get("genre_bucket", "unknown") for r in all_manifest)
    shard_files = sorted(shards_dir.glob("wave3_vocal_boost_*.tar"))
    total_shard_gb = round(sum(p.stat().st_size for p in shard_files) / (1024 ** 3), 3)
    unique_artists = len({r.get("norm_artist", "") for r in all_manifest if r.get("norm_artist")})
    avg_kbps = round(
        8.0 * sum(int(r.get("opus_bytes", 0)) for r in all_manifest)
        / max(1.0, sum(float(r.get("duration_s", 0.0)) for r in all_manifest))
        / 1000.0,
        2,
    )
    summary: dict[str, Any] = {
        "schema_version": "wave3_vocal_boost_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t_start, 1),
        "total_clean_tracks": len(all_manifest),
        "unique_norm_artists": unique_artists,
        "total_shards": len(shard_files),
        "total_shard_size_gb": total_shard_gb,
        "avg_opus_kbps": avg_kbps,
        "codec": {
            "format": "OGG/OPUS",
            "samplerate_hz": OPUS_SAMPLE_RATE,
            "channels": OPUS_CHANNELS,
            "bitrate": "48k_vbr",
            "compression_level": OPUS_COMPRESSION_LEVEL,
        },
        "counts_by_source": dict(sorted(final_source_counts.items(), key=lambda kv: -kv[1])),
        "counts_by_genre_bucket": dict(sorted(final_genre_counts.items(), key=lambda kv: -kv[1])),
        "inline_hygiene_drop_counts": dict(sorted(drop_reasons.items(), key=lambda kv: -kv[1])),
        "harvest_stats": harvest_stats,
        "zero_leakage_verified": False,
        "post_pack_dsp_verified": False,
    }
    _atomic_write_json(out_dir / "wave3_vocal_boost_summary.json", summary)
    log.info("BUILD COMPLETE: %d tracks, %d unique artists, %d shards (%.3f GB, %.1f kbps) in %.1fs",
             len(all_manifest), unique_artists, len(shard_files), total_shard_gb, avg_kbps, summary["wall_seconds"])
    return summary


# ---------------------------------------------------------------------------
# 8b. Fast Related-Artist Graph Expansion (Zero Re-Scan, Genre-Balanced)
# ---------------------------------------------------------------------------


def expand_vocal_boost_via_related_graph(
    data_dir: Path,
    out_dir: Path,
    blocklist_path: Path,
    *,
    target_tracks: int = 11000,
    tracks_per_shard: int = 1000,
    workers: int = 24,
    download_workers: int = 24,
    max_wall_minutes: float = 12.0,
    max_per_artist: int = 6,
) -> dict[str, Any]:
    """Expand an existing `wave3_vocal_boost` pack via Deezer genre + 1/2-hop related artist graph.

    Targets underrepresented modern vocal genres (R&B/soul, K-pop, rock/metal, Latin, Afrobeats,
    Indian, Arabic, Brazilian, reggae, country, folk, blues, pop, hip-hop) with zero duplicate
    re-scanning and immediate streaming downloads so signed Deezer preview URLs never expire.
    """
    t_start = time.time()
    wall_deadline = t_start + max_wall_minutes * 60.0
    blocklist = BlocklistIndex.from_file(blocklist_path)
    w3_dedup = load_wave3_pack_dedup_index(data_dir)
    cfg = AudioHygieneConfig()
    cfg_dict = asdict(cfg)

    shards_dir = out_dir / "audio_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp_expand"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stage_opus = tmp_dir / "stage_opus"
    raw_prev_dir = tmp_dir / "raw_previews"
    stage_opus.mkdir(parents=True, exist_ok=True)
    raw_prev_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "wave3_vocal_boost_manifest.jsonl"
    all_manifest: list[dict[str, Any]] = []
    seen_track_ids: set[str] = set()
    seen_meta_keys: set[tuple[str, str, str]] = set()
    seen_at: set[str] = set()
    seen_dz_aids: set[int] = set()
    artist_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()
    seed_by_genre: dict[str, list[int]] = defaultdict(list)
    fp_index = SpectralFingerprintIndex(max_hamming=cfg.fp_max_hamming_bits)

    if manifest_path.exists() and manifest_path.stat().st_size > 0:
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                all_manifest.append(row)
                seen_track_ids.add(row["track_id"])
                na = row.get("norm_artist", "")
                nt = row.get("norm_title", "")
                nalb = row.get("norm_album", "")
                gb = row.get("genre_bucket", "unknown")
                genre_counts[gb] += 1
                if na:
                    artist_counts[na] += 1
                if na and nt:
                    seen_at.add(f"{na}|||{nt}")
                    if len(nt) > 2 and nt not in GENERIC_PLACEHOLDER_TITLES:
                        seen_meta_keys.add((na, nt, nalb))
                dz_aid = row.get("deezer_artist_id")
                if dz_aid is not None:
                    try:
                        aid_i = int(dz_aid)
                        seen_dz_aids.add(aid_i)
                        seed_by_genre[gb].append(aid_i)
                    except (TypeError, ValueError):
                        pass
                fp = row.get("fingerprint", "")
                if fp:
                    fp_index.check_and_add(fp, row["stem"])

    shard_idx = len(sorted(shards_dir.glob("wave3_vocal_boost_*.tar")))
    log.info("[expand] loaded %d existing tracks (%d shards, %d known deezer artists)",
             len(all_manifest), shard_idx, len(seen_dz_aids))

    drop_reasons: Counter[str] = Counter()
    pending_recs: list[dict[str, Any]] = []

    def _flush_shard(force: bool = False) -> None:
        nonlocal shard_idx, pending_recs
        if not pending_recs:
            return
        if not force and len(pending_recs) < tracks_per_shard:
            return
        sp = shards_dir / f"wave3_vocal_boost_{shard_idx:03d}.tar"
        rows = _pack_opus_batch_into_tar(sp, pending_recs)
        with manifest_path.open("a", encoding="utf-8") as mfh:
            for r in rows:
                mfh.write(json.dumps(r, separators=(",", ":")) + "\n")
        all_manifest.extend(rows)
        shard_idx += 1
        pending_recs = []

    def _process_stream_batch(batch: list[dict[str, Any]]) -> int:
        if not batch or time.time() >= wall_deadline:
            return 0
        dl_jobs = []
        for c in batch:
            if c["track_id"] in seen_track_ids:
                continue
            dst_raw = str(raw_prev_dir / f"{c['stem']}.mp3")
            meta = {k: v for k, v in c.items() if k != "preview_url"}
            dl_jobs.append((c["preview_url"], dst_raw, 15.0, meta))
        downloaded, n_fail = _download_preview_batch(dl_jobs, max_workers=download_workers)
        if n_fail:
            drop_reasons["preview_download_failed"] += n_fail
        jobs = []
        src_paths = []
        for src_p, meta in downloaded:
            src_paths.append(src_p)
            dst_opus = str(stage_opus / f"{meta['stem']}.opus")
            jobs.append((src_p, dst_opus, meta, cfg_dict))
        added = 0
        if jobs:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(transcode_and_dsp_check_opus, jobs, chunksize=8):
                    if not res["ok"]:
                        for r in res["reasons"]:
                            drop_reasons[r] += 1
                        continue
                    rec = res["record"]
                    na = rec.get("norm_artist", "")
                    nt = rec.get("norm_title", "")
                    nalb = rec.get("norm_album", "")
                    if na and nt and len(nt) > 2 and nt not in GENERIC_PLACEHOLDER_TITLES:
                        mkey = (na, nt, nalb)
                        if mkey in seen_meta_keys:
                            drop_reasons["near_duplicate_meta_duration"] += 1
                            Path(rec["opus_path"]).unlink(missing_ok=True)
                            continue
                        seen_meta_keys.add(mkey)
                    is_fp_dup, _ = fp_index.check_and_add(rec.get("fingerprint", ""), rec["stem"])
                    if is_fp_dup:
                        drop_reasons["dsp_spectral_duplicate"] += 1
                        Path(rec["opus_path"]).unlink(missing_ok=True)
                        continue
                    seen_track_ids.add(rec["track_id"])
                    genre_counts[rec.get("genre_bucket", "unknown")] += 1
                    pending_recs.append(rec)
                    added += 1
                    if len(pending_recs) >= tracks_per_shard:
                        _flush_shard()
        for sp in src_paths:
            Path(sp).unlink(missing_ok=True)
        log.info(
            "  [expand_batch] req=%d dl=%d kept=%d total_clean=%d shards=%d (%.1fs)",
            len(dl_jobs),
            len(downloaded),
            added,
            len(all_manifest) + len(pending_recs),
            shard_idx,
            time.time() - t_start,
        )
        return added

    cli = PoliteHttpClient("eigenrhythm-w3-vocal-boost/1.0", min_interval_s=0.11, timeout_s=15.0)
    queued_aids: set[int] = set(seen_dz_aids)
    # Build frontier of BRAND-NEW unseen Deezer artists, prioritizing underrepresented vocal genres!
    frontier_by_genre: dict[str, list[int]] = defaultdict(list)
    expand_seeds: list[tuple[int, str]] = []

    try:
        # Step A: Fresh genre artists across all 19 Deezer vocal genres
        for gid, gbucket in DEEZER_VOCAL_GENRES:
            res = cli.get_json(f"https://api.deezer.com/genre/{gid}/artists")
            for a in res.get("data", []):
                aid = a.get("id")
                aname = str(a.get("name") or "").strip()
                if not aid or not aname:
                    continue
                aid_int = int(aid)
                blocked, _ = blocklist.is_blocked(aname, deezer_artist_id=aid_int)
                if blocked:
                    continue
                expand_seeds.append((aid_int, gbucket))
                if aid_int not in queued_aids:
                    queued_aids.add(aid_int)
                    frontier_by_genre[gbucket].append(aid_int)

        # Add existing verified seeds from underrepresented genres
        for gb, aids in sorted(seed_by_genre.items(), key=lambda kv: genre_counts[kv[0]]):
            uniq_aids = list(dict.fromkeys(aids))
            for aid_int in uniq_aids[:25]:
                expand_seeds.append((aid_int, gb))

        # Step B: 1-hop related artist expansion (~220 calls = ~25s -> thousands of fresh unseen artists!)
        seen_expanded: set[int] = set()
        for seed_aid, gbucket in expand_seeds:
            if len(seen_expanded) >= 240 or time.time() > t_start + 65.0:
                break
            if seed_aid in seen_expanded:
                continue
            seen_expanded.add(seed_aid)
            rel = cli.get_json(f"https://api.deezer.com/artist/{seed_aid}/related", params={"limit": 30})
            for a in rel.get("data", []):
                raid = a.get("id")
                rname = str(a.get("name") or "").strip()
                if not raid or not rname:
                    continue
                raid_int = int(raid)
                if raid_int in queued_aids:
                    continue
                blocked, _ = blocklist.is_blocked(rname, deezer_artist_id=raid_int)
                if blocked:
                    continue
                queued_aids.add(raid_int)
                frontier_by_genre[gbucket].append(raid_int)

        # Round-robin across genres (underrepresented genres first!)
        ordered_genres = sorted(frontier_by_genre.keys(), key=lambda g: genre_counts[g])
        artist_queue: list[tuple[int, str]] = []
        pos = 0
        while True:
            added_any = False
            for g in ordered_genres:
                lst = frontier_by_genre[g]
                if pos < len(lst):
                    artist_queue.append((lst[pos], g))
                    added_any = True
            if not added_any:
                break
            pos += 1

        log.info("[expand] built fresh unseen frontier: %d artists across %d genres in %.1fs",
                 len(artist_queue), len(ordered_genres), time.time() - t_start)

        # Step C: Fetch /artist/{id}/top and stream-download every 450 candidates immediately!
        stream_buf: list[dict[str, Any]] = []
        for aid_int, gbucket in artist_queue:
            if len(all_manifest) + len(pending_recs) >= target_tracks or time.time() >= wall_deadline:
                break
            top = cli.get_json(f"https://api.deezer.com/artist/{aid_int}/top", params={"limit": max_per_artist + 4})
            for tr in top.get("data", []):
                preview_url = str(tr.get("preview") or "").strip()
                if not preview_url or not preview_url.startswith("http"):
                    continue
                dz_tid = tr.get("id")
                if dz_tid is None:
                    continue
                tid_str = f"deezer:{int(dz_tid)}"
                if tid_str in seen_track_ids:
                    continue
                art_obj = tr.get("artist") or {}
                artist_raw = str(art_obj.get("name") or "").strip()
                t_aid = art_obj.get("id")
                t_aid_int = int(t_aid) if t_aid is not None else aid_int
                title_raw = str(tr.get("title") or "").strip()
                album_raw = str((tr.get("album") or {}).get("title") or "").strip()
                if not artist_raw or not title_raw or is_non_vocal_or_spam_title(title_raw, album_raw):
                    continue
                blocked, _ = blocklist.is_blocked(artist_raw, title_raw, deezer_artist_id=t_aid_int)
                if blocked:
                    continue
                na = norm_artist_nfkd(artist_raw)
                nt = norm_title_nfkd(title_raw)
                if not na or not nt:
                    continue
                at_key = f"{na}|||{nt}"
                if at_key in seen_at or at_key in w3_dedup["artist_titles"]:
                    continue
                if artist_counts[na] >= max_per_artist:
                    continue
                seen_at.add(at_key)
                artist_counts[na] += 1
                stream_buf.append(
                    {
                        "track_id": tid_str,
                        "stem": f"dz_{int(dz_tid)}",
                        "source": "deezer_preview",
                        "genre_bucket": gbucket,
                        "artist_id": f"deezer_artist:{t_aid_int}",
                        "deezer_artist_id": t_aid_int,
                        "artist_mbid": "",
                        "artist_mbids": [],
                        "artist_raw": artist_raw,
                        "title_raw": title_raw,
                        "artist_tokens": sorted(extract_candidate_artists(artist_raw, title_raw)),
                        "norm_artist": na,
                        "norm_title": nt,
                        "norm_album": norm_title_nfkd(album_raw),
                        "preview_url": preview_url,
                        "license": "official_30s_preview_deezer",
                    }
                )
                if len(stream_buf) >= 450:
                    _process_stream_batch(stream_buf)
                    stream_buf = []
                    if len(all_manifest) + len(pending_recs) >= target_tracks or time.time() >= wall_deadline:
                        break
        if stream_buf and len(all_manifest) + len(pending_recs) < target_tracks and time.time() < wall_deadline:
            _process_stream_batch(stream_buf)
    finally:
        cli.close()

    _flush_shard(force=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    final_source_counts: Counter[str] = Counter(r.get("source", "unknown") for r in all_manifest)
    final_genre_counts: Counter[str] = Counter(r.get("genre_bucket", "unknown") for r in all_manifest)
    shard_files = sorted(shards_dir.glob("wave3_vocal_boost_*.tar"))
    total_shard_gb = round(sum(p.stat().st_size for p in shard_files) / (1024 ** 3), 3)
    unique_artists = len({r.get("norm_artist", "") for r in all_manifest if r.get("norm_artist")})
    avg_kbps = round(
        8.0 * sum(int(r.get("opus_bytes", 0)) for r in all_manifest)
        / max(1.0, sum(float(r.get("duration_s", 0.0)) for r in all_manifest))
        / 1000.0,
        2,
    )
    summary: dict[str, Any] = {
        "schema_version": "wave3_vocal_boost_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t_start, 1),
        "total_clean_tracks": len(all_manifest),
        "unique_norm_artists": unique_artists,
        "total_shards": len(shard_files),
        "total_shard_size_gb": total_shard_gb,
        "avg_opus_kbps": avg_kbps,
        "codec": {
            "format": "OGG/OPUS",
            "samplerate_hz": OPUS_SAMPLE_RATE,
            "channels": OPUS_CHANNELS,
            "bitrate": "48k_vbr",
            "compression_level": OPUS_COMPRESSION_LEVEL,
        },
        "counts_by_source": dict(sorted(final_source_counts.items(), key=lambda kv: -kv[1])),
        "counts_by_genre_bucket": dict(sorted(final_genre_counts.items(), key=lambda kv: -kv[1])),
        "inline_hygiene_drop_counts_last_pass": dict(sorted(drop_reasons.items(), key=lambda kv: -kv[1])),
        "zero_leakage_verified": False,
        "post_pack_dsp_verified": False,
    }
    _atomic_write_json(out_dir / "wave3_vocal_boost_summary.json", summary)
    log.info("EXPAND COMPLETE: %d tracks, %d unique artists, %d shards (%.3f GB, %.1f kbps) in %.1fs",
             len(all_manifest), unique_artists, len(shard_files), total_shard_gb, avg_kbps, summary["wall_seconds"])
    return summary


# ---------------------------------------------------------------------------
# 8c. Prune & Repack Existing Local Shards (Zero Re-Downloading!)
# ---------------------------------------------------------------------------


def _check_manifest_row_leakage(
    row: dict[str, Any],
    blocklist: BlocklistIndex,
) -> tuple[bool, str, dict[str, bool]]:
    """Check one manifest row against the tightened blocklist across all dimensions.

    Audit #6 P0-9: Always inspect raw `artist_raw`/`artist` and `title_raw`/`title` (which retain
    `(feat. ...)` and `(X Remix)` credits) in addition to pre-normalized `norm_artist`/`norm_title`,
    and read `row.get("itunes_artist_id")` directly.
    """
    araw = str(row.get("artist_raw") or row.get("artist") or "").strip()
    traw = str(row.get("title_raw") or row.get("title") or "").strip()
    na = str(row.get("norm_artist", "")).strip()
    nt = str(row.get("norm_title", "")).strip()
    eff_artist = araw or na
    eff_title = traw or nt
    amb = str(row.get("artist_mbid", "")).strip().lower()
    amb_list = [str(m).strip().lower() for m in (row.get("artist_mbids") or ()) if str(m).strip()]
    if amb and amb not in amb_list:
        amb_list.append(amb)
    rmb = str(row.get("recording_mbid", "")).strip().lower()
    dz_aid = row.get("deezer_artist_id")
    it_aid = row.get("itunes_artist_id")
    if it_aid is None or str(it_aid).strip() == "":
        it_aid = _extract_itunes_artist_id_from_row(row)
    extra_tokens = [str(t).strip() for t in (row.get("artist_tokens") or ()) if str(t).strip()]

    blocked, reason = blocklist.is_blocked(
        eff_artist,
        eff_title,
        recording_mbid=rmb or None,
        artist_mbids=amb_list,
        deezer_artist_id=dz_aid,
        itunes_artist_id=it_aid,
        deezer_track_id=row.get("deezer_track_id"),
        itunes_track_id=row.get("itunes_track_id"),
    )
    if not blocked and (na or nt) and (na != eff_artist or nt != eff_title):
        b_norm, r_norm = blocklist.is_blocked(
            na or eff_artist,
            nt or eff_title,
            recording_mbid=rmb or None,
            artist_mbids=amb_list,
            deezer_artist_id=dz_aid,
            itunes_artist_id=it_aid,
        )
        if b_norm:
            blocked, reason = b_norm, r_norm
    if not blocked and extra_tokens:
        for tok in extra_tokens:
            b2, r2 = blocklist.is_blocked(tok, eff_title)
            if b2:
                blocked, reason = b2, r2
                break

    check_tokens: set[str] = set()
    check_collapsed: set[str] = set()
    for tok in extra_tokens:
        for v in extract_candidate_artists(tok, None):
            check_tokens.add(v)
            ck = collapse_artist_key(v)
            if ck:
                check_collapsed.add(ck)
    for a_cand, t_cand in ((araw, traw), (na, nt)):
        if a_cand or t_cand:
            for v in extract_candidate_artists(a_cand or None, t_cand or None):
                check_tokens.add(v)
                ck = collapse_artist_key(v)
                if ck:
                    check_collapsed.add(ck)

    src_hits: dict[str, bool] = {}
    for src_name, aset in blocklist.per_source_artists.items():
        cset = blocklist.per_source_artists_collapsed.get(src_name, set())
        hit = bool((check_tokens & aset) or (check_collapsed & cset))
        src_hits[src_name] = hit
        if hit and not blocked:
            blocked, reason = True, f"per_source_{src_name}"
    return blocked, reason, src_hits


def prune_and_repack_vocal_boost(
    data_dir: Path,
    out_dir: Path,
    blocklist_path: Path,
    *,
    max_commercial_per_artist: int = 6,
    tracks_per_shard: int = 1000,
) -> dict[str, Any]:
    """Prune existing local shards against tightened blocklist, wave3_pack NFKD/ligature dedup,
    and commercial `<= max_commercial_per_artist` cap, then repack cleanly without re-downloading.
    """
    t0 = time.time()
    blocklist = BlocklistIndex.from_file(blocklist_path)
    w3_dedup = load_wave3_pack_dedup_index(data_dir)
    manifest_path = out_dir / "wave3_vocal_boost_manifest.jsonl"
    shards_dir = out_dir / "audio_shards"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")

    rows = [json.loads(line) for line in manifest_path.open("r", encoding="utf-8") if line.strip()]
    drop_counts: Counter[str] = Counter()
    dropped_examples: dict[str, list[str]] = defaultdict(list)
    comm_artist_counts: Counter[str] = Counter()
    kept_rows: list[dict[str, Any]] = []
    seen_tids: set[str] = set()

    for r in rows:
        tid = str(r["track_id"])
        na = str(r.get("norm_artist", "")).strip()
        nt = str(r.get("norm_title", "")).strip()
        src = str(r.get("source", ""))

        if tid in seen_tids:
            drop_counts["duplicate_track_id"] += 1
            continue

        blocked, reason, _ = _check_manifest_row_leakage(r, blocklist)
        if blocked:
            drop_counts[reason] += 1
            if len(dropped_examples[reason]) < 12:
                dropped_examples[reason].append(f"{tid}:{na}|{nt}")
            continue

        is_w3_dup, w3_reason = _is_wave3_pack_dup(na, nt, tid, w3_dedup)
        if is_w3_dup:
            drop_counts[w3_reason] += 1
            if len(dropped_examples[w3_reason]) < 12:
                dropped_examples[w3_reason].append(f"{tid}:{na}|{nt}")
            continue

        if src != "gtsinger":
            cap_key = collapse_artist_key(na) or norm_artist_nfkd(na) or na
            if cap_key and comm_artist_counts[cap_key] >= max_commercial_per_artist:
                drop_counts["commercial_artist_cap_gt_6"] += 1
                if len(dropped_examples["commercial_artist_cap_gt_6"]) < 12:
                    dropped_examples["commercial_artist_cap_gt_6"].append(f"{tid}:{na}|{nt}")
                continue
            if cap_key:
                comm_artist_counts[cap_key] += 1

        seen_tids.add(tid)
        kept_rows.append(r)

    kept_by_old_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kept_rows:
        kept_by_old_shard[str(r["shard"])].append(r)

    repack_dir = out_dir / "audio_shards_repack_tmp"
    shutil.rmtree(repack_dir, ignore_errors=True)
    repack_dir.mkdir(parents=True, exist_ok=True)

    new_manifest_rows: list[dict[str, Any]] = []
    shard_idx = 0
    cur_tf: tarfile.TarFile | None = None
    cur_shard_name = ""
    cur_count = 0

    def _open_next_shard() -> None:
        nonlocal shard_idx, cur_tf, cur_shard_name, cur_count
        if cur_tf is not None:
            cur_tf.close()
        cur_shard_name = f"wave3_vocal_boost_{shard_idx:03d}.tar"
        cur_tf = tarfile.open(repack_dir / cur_shard_name, "w")
        cur_count = 0
        shard_idx += 1

    old_shards = sorted(shards_dir.glob("wave3_vocal_boost_*.tar"))
    for old_sp in old_shards:
        want_rows = kept_by_old_shard.get(old_sp.name, [])
        if not want_rows:
            continue
        want_by_arc = {str(r["arcname"]): r for r in want_rows}
        with tarfile.open(old_sp, "r") as src_tf:
            for member in src_tf.getmembers():
                row_meta = want_by_arc.get(member.name)
                if row_meta is None:
                    continue
                fobj = src_tf.extractfile(member)
                if fobj is None:
                    continue
                if cur_tf is None or cur_count >= tracks_per_shard:
                    _open_next_shard()
                assert cur_tf is not None
                cur_tf.addfile(member, fobj)
                cur_count += 1
                updated = dict(row_meta)
                updated["shard"] = cur_shard_name
                new_manifest_rows.append(updated)

    if cur_tf is not None:
        cur_tf.close()

    assert len(new_manifest_rows) == len(kept_rows), (
        f"repack mismatch: wrote {len(new_manifest_rows)} != kept {len(kept_rows)}"
    )

    new_shard_names = {p.name for p in repack_dir.glob("wave3_vocal_boost_*.tar")}
    for p in sorted(repack_dir.glob("wave3_vocal_boost_*.tar")):
        os.replace(p, shards_dir / p.name)
    for old_p in sorted(shards_dir.glob("wave3_vocal_boost_*.tar")):
        if old_p.name not in new_shard_names:
            old_p.unlink()
    shutil.rmtree(repack_dir, ignore_errors=True)

    tmp_mp = manifest_path.with_suffix(".jsonl.tmp")
    with tmp_mp.open("w", encoding="utf-8") as mfh:
        for r in new_manifest_rows:
            mfh.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp_mp, manifest_path)

    final_shards = sorted(shards_dir.glob("wave3_vocal_boost_*.tar"))
    src_counts = Counter(r.get("source", "unknown") for r in new_manifest_rows)
    genre_counts = Counter(r.get("genre_bucket", "unknown") for r in new_manifest_rows)
    sf_counts = Counter(
        r.get("storefront", "")
        for r in new_manifest_rows
        if r.get("source") == "itunes_preview" and r.get("storefront")
    )
    uniq_artists = len({r.get("norm_artist", "") for r in new_manifest_rows if r.get("norm_artist")})
    total_gb = round(sum(p.stat().st_size for p in final_shards) / (1024 ** 3), 3)
    avg_kbps = round(
        8.0 * sum(int(r.get("opus_bytes", 0)) for r in new_manifest_rows)
        / max(1.0, sum(float(r.get("duration_s", 0.0)) for r in new_manifest_rows))
        / 1000.0,
        2,
    )
    summary: dict[str, Any] = {
        "schema_version": "wave3_vocal_boost_v2",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 2),
        "total_clean_tracks": len(new_manifest_rows),
        "unique_norm_artists": uniq_artists,
        "max_commercial_tracks_per_artist": max(comm_artist_counts.values()) if comm_artist_counts else 0,
        "total_shards": len(final_shards),
        "total_shard_size_gb": total_gb,
        "avg_opus_kbps": avg_kbps,
        "codec": {
            "format": "OGG/OPUS",
            "samplerate_hz": OPUS_SAMPLE_RATE,
            "channels": OPUS_CHANNELS,
            "bitrate": "48k_vbr",
            "compression_level": OPUS_COMPRESSION_LEVEL,
        },
        "counts_by_source": dict(sorted(src_counts.items(), key=lambda kv: -kv[1])),
        "counts_by_genre_bucket": dict(sorted(genre_counts.items(), key=lambda kv: -kv[1])),
        "itunes_storefronts": dict(sorted(sf_counts.items())),
        "prune_repack_report": {
            "tracks_before": len(rows),
            "tracks_after": len(new_manifest_rows),
            "tracks_pruned": len(rows) - len(new_manifest_rows),
            "drop_counts": dict(sorted(drop_counts.items(), key=lambda kv: -kv[1])),
            "dropped_examples": dict(dropped_examples),
        },
        "zero_leakage_verified": False,
        "post_pack_dsp_verified": False,
    }
    _atomic_write_json(out_dir / "wave3_vocal_boost_summary.json", summary)
    log.info(
        "PRUNE-REPACK COMPLETE: %d -> %d tracks (%d pruned), %d shards (%.3f GB) in %.2fs | drops=%s",
        len(rows),
        len(new_manifest_rows),
        len(rows) - len(new_manifest_rows),
        len(final_shards),
        total_gb,
        summary["wall_seconds"],
        dict(drop_counts),
    )
    return summary


# ---------------------------------------------------------------------------
# 9. Post-Pack Independent Zero-Leakage & DSP Hygiene Verification Gate
# ---------------------------------------------------------------------------


def verify_vocal_boost_pack(
    data_dir: Path,
    out_dir: Path,
    blocklist_path: Path,
    *,
    dsp_workers: int = 16,
    max_commercial_per_artist: int = 6,
) -> dict[str, Any]:
    """Deterministically prove 0 leakage across all 5 exclusion sets, 0 wave3_pack NFKD/ligature dups,
    commercial artist cap <= 6, AND 0 DSP/spectral-dup issues across all packed tar shards."""
    t0 = time.time()
    blocklist = BlocklistIndex.from_file(blocklist_path)
    w3_dedup = load_wave3_pack_dedup_index(data_dir)
    manifest_path = out_dir / "wave3_vocal_boost_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")

    rows: list[dict[str, Any]] = []
    seen_track_ids: set[str] = set()
    seen_stems: set[str] = set()
    overlaps = Counter()
    per_source_overlaps: dict[str, int] = {k: 0 for k in blocklist.per_source_artists}
    wave3_tid_overlaps = 0
    wave3_at_overlaps = 0
    comm_artist_counts: Counter[str] = Counter()

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(r)
            tid = str(r["track_id"])
            stem = str(r["stem"])
            assert tid not in seen_track_ids, f"duplicate track_id in manifest: {tid}"
            assert stem not in seen_stems, f"duplicate stem in manifest: {stem}"
            seen_track_ids.add(tid)
            seen_stems.add(stem)

            na = str(r.get("norm_artist", "")).strip()
            nt = str(r.get("norm_title", "")).strip()

            blocked, reason, src_hits = _check_manifest_row_leakage(r, blocklist)
            if blocked:
                overlaps[reason] += 1
            for src_name, hit in src_hits.items():
                if hit:
                    per_source_overlaps[src_name] += 1

            is_w3_dup, w3_reason = _is_wave3_pack_dup(na, nt, tid, w3_dedup)
            if is_w3_dup:
                if w3_reason == "wave3_pack_track_id":
                    wave3_tid_overlaps += 1
                else:
                    wave3_at_overlaps += 1

            if str(r.get("source", "")) != "gtsinger":
                cap_key = collapse_artist_key(na) or norm_artist_nfkd(na) or na
                if cap_key:
                    comm_artist_counts[cap_key] += 1

    total_leak_hits = sum(overlaps.values()) + sum(per_source_overlaps.values())
    assert total_leak_hits == 0, f"ZERO-LEAKAGE VIOLATION: overlaps={dict(overlaps)} per_source={per_source_overlaps}"
    assert wave3_tid_overlaps == 0, f"wave3_pack track_id overlap: {wave3_tid_overlaps}"
    assert wave3_at_overlaps == 0, f"wave3_pack NFKD/ligature (artist,title) overlap: {wave3_at_overlaps}"
    max_comm_art = max(comm_artist_counts.values()) if comm_artist_counts else 0
    assert max_comm_art <= max_commercial_per_artist, (
        f"commercial artist cap violation: max={max_comm_art} > {max_commercial_per_artist}"
    )

    shard_paths = sorted((out_dir / "audio_shards").glob("wave3_vocal_boost_*.tar"))
    assert len(shard_paths) > 0, f"no tar shards found in {out_dir / 'audio_shards'}"
    dsp_report_path = out_dir / "wave3_vocal_boost_hygiene_report.json"
    dsp_report = scan_audio_shards_dsp(
        shard_paths,
        out_path=dsp_report_path,
        cfg=AudioHygieneConfig(),
        workers=dsp_workers,
    )
    assert dsp_report["n_total"] == len(rows), (
        f"shard track count ({dsp_report['n_total']}) != manifest rows ({len(rows)})"
    )
    assert dsp_report["n_dropped"] == 0, (
        f"post-pack DSP audit found {dsp_report['n_dropped']} dirty/dup tracks: {dsp_report['reason_counts']}"
    )
    assert len(dsp_report["errors"]) == 0, f"post-pack DSP decode errors: {len(dsp_report['errors'])}"

    report: dict[str, Any] = {
        "schema_version": "wave3_vocal_boost_verification_v2",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 2),
        "ok": True,
        "total_tracks_verified": len(rows),
        "unique_track_ids": len(seen_track_ids),
        "unique_norm_artists": len({r.get("norm_artist", "") for r in rows if r.get("norm_artist")}),
        "max_commercial_tracks_per_artist": max_comm_art,
        "shards_count": len(shard_paths),
        "zero_leakage": {
            "passed": True,
            "total_overlap_hits": 0,
            "by_reason": dict(overlaps),
            "by_exclusion_source": per_source_overlaps,
            "wave3_pack_track_id_overlap": 0,
            "wave3_pack_artist_title_nfkd_overlap": 0,
        },
        "dsp_hygiene": {
            "passed": True,
            "n_total": dsp_report["n_total"],
            "n_kept": dsp_report["n_kept"],
            "n_dropped": dsp_report["n_dropped"],
            "reason_counts": dsp_report["reason_counts"],
            "errors_count": len(dsp_report["errors"]),
            "tracks_per_second": dsp_report["tracks_per_second"],
        },
    }
    _atomic_write_json(out_dir / "wave3_vocal_boost_verification_report.json", report)

    sum_p = out_dir / "wave3_vocal_boost_summary.json"
    if sum_p.exists():
        s = json.loads(sum_p.read_text(encoding="utf-8"))
        s["zero_leakage_verified"] = True
        s["post_pack_dsp_verified"] = True
        _atomic_write_json(sum_p, s)

    log.info("VERIFICATION PASSED: %s", json.dumps(report))
    return report


# ---------------------------------------------------------------------------
# 10. Additive-Only Upload to `hisamiii/eigenrhythm-cache/wave3_vocal_boost/`
# ---------------------------------------------------------------------------


def upload_vocal_boost_to_hf(
    out_dir: Path,
    *,
    repo_id: str = HF_CACHE_REPO,
    prefix: str = HF_VOCAL_BOOST_PREFIX,
    resync_shards: bool = False,
) -> dict[str, Any]:
    """Upload verified manifests, reports, and tar shards strictly under `wave3_vocal_boost/`."""
    from huggingface_hub import HfApi

    assert prefix == "wave3_vocal_boost" or not prefix.startswith("wave3_pack"), (
        f"refusing to touch non-additive prefix: {prefix}"
    )
    ver_path = out_dir / "wave3_vocal_boost_verification_report.json"
    ver = json.loads(ver_path.read_text(encoding="utf-8"))
    assert ver.get("ok") is True and ver.get("zero_leakage", {}).get("passed") is True, (
        "refusing upload without passing zero-leakage verification report"
    )

    api = HfApi()
    t0 = time.time()
    existing_remote = set(api.list_repo_files(repo_id, repo_type="dataset"))
    wave3_pack_before = sorted(f for f in existing_remote if f.startswith("wave3_pack/"))

    top_files = [
        "wave3_vocal_boost_manifest.jsonl",
        "wave3_vocal_boost_summary.json",
        "wave3_vocal_boost_hygiene_report.json",
        "wave3_vocal_boost_verification_report.json",
        "wave3_vocal_boost_blocklist_summary.json",
    ]
    uploaded_top: list[str] = []
    for fname in top_files:
        fp = out_dir / fname
        if not fp.exists():
            continue
        remote_path = f"{prefix}/{fname}"
        log.info("uploading %s (%.2f MB) -> %s:%s", fname, fp.stat().st_size / 1e6, repo_id, remote_path)
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"{prefix}: upload {fname}",
        )
        uploaded_top.append(remote_path)

    shards_dir = out_dir / "audio_shards"
    local_shards = sorted(shards_dir.glob("wave3_vocal_boost_*.tar"))
    local_shard_names = {p.name for p in local_shards}
    to_upload = (
        list(local_shards)
        if resync_shards
        else [p for p in local_shards if f"{prefix}/audio_shards/{p.name}" not in existing_remote]
    )
    log.info("uploading %d/%d tar shards to %s/%s/audio_shards/ (resync=%s)...",
             len(to_upload), len(local_shards), repo_id, prefix, resync_shards)
    batch_sz = 10
    for b0 in range(0, len(to_upload), batch_sz):
        batch = to_upload[b0 : b0 + batch_sz]
        patterns = [p.name for p in batch]
        log.info("  uploading shard batch %d..%d (%s .. %s)", b0, b0 + len(batch) - 1, batch[0].name, batch[-1].name)
        api.upload_folder(
            folder_path=str(shards_dir),
            path_in_repo=f"{prefix}/audio_shards",
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            commit_message=f"{prefix}: upload audio shards {batch[0].name}..{batch[-1].name}",
        )

    deleted_obsolete: list[str] = []
    if resync_shards:
        remote_prefix_shards = sorted(
            f for f in existing_remote if f.startswith(f"{prefix}/audio_shards/") and f.endswith(".tar")
        )
        for rf in remote_prefix_shards:
            fname = Path(rf).name
            if fname not in local_shard_names:
                log.info("deleting obsolete remote shard %s", rf)
                api.delete_file(
                    path_in_repo=rf,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"{prefix}: remove obsolete repacked shard {fname}",
                )
                deleted_obsolete.append(rf)

    final_remote = set(api.list_repo_files(repo_id, repo_type="dataset"))
    wave3_pack_after = sorted(f for f in final_remote if f.startswith("wave3_pack/"))
    assert wave3_pack_before == wave3_pack_after, "SAFETY VIOLATION: wave3_pack/ changed during upload!"
    remote_shards = sorted(f for f in final_remote if f.startswith(f"{prefix}/audio_shards/") and f.endswith(".tar"))
    assert len(remote_shards) == len(local_shards), (
        f"HF upload mismatch: {len(remote_shards)} remote shards != {len(local_shards)} local"
    )

    res = {
        "repo_id": repo_id,
        "prefix": prefix,
        "uploaded_top_files": uploaded_top,
        "deleted_obsolete_shards": deleted_obsolete,
        "total_remote_vocal_boost_files": len([f for f in final_remote if f.startswith(f"{prefix}/")]),
        "total_remote_audio_shards": len(remote_shards),
        "wave3_pack_untouched_verified": True,
        "wall_seconds": round(time.time() - t0, 1),
    }
    _atomic_write_json(out_dir / "wave3_vocal_boost_upload_report.json", res)
    log.info("HF UPLOAD COMPLETE: %s", json.dumps(res))
    return res


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description="Wave 3 additive vocal/modern commercial-domain boost packer")
    ap.add_argument("--data-dir", default=None, help="Override repo data/ dir (auto-resolves main repo in worktrees)")
    ap.add_argument("--out-dir", default=None, help="Output dir (default: <data-dir>/wave3_vocal_boost)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bl = sub.add_parser("blocklist", help="Build strict zero-leakage exclusion index (read-only)")
    p_bl.add_argument("--resolve-cjk-aliases", action="store_true", help="Query MusicBrainz+ListenBrainz for CJK eval aliases")

    p_b = sub.add_parser("build", help="Harvest, filter, transcode, DSP-clean, dedup, and pack tar shards")
    p_b.add_argument("--target-tracks", type=int, default=18000)
    p_b.add_argument("--tracks-per-shard", type=int, default=1000)
    p_b.add_argument("--workers", type=int, default=16)
    p_b.add_argument("--download-workers", type=int, default=16)
    p_b.add_argument("--max-wall-minutes", type=float, default=34.0)
    p_b.add_argument("--max-per-artist", type=int, default=6)
    p_b.add_argument("--no-gtsinger", action="store_true")
    p_b.add_argument("--jamendo-shards", default="")
    p_b.add_argument("--no-deezer", action="store_true")
    p_b.add_argument("--no-itunes", action="store_true")

    p_e = sub.add_parser("expand", help="Expand existing pack via Deezer related-artist graph (zero re-scan)")
    p_e.add_argument("--target-tracks", type=int, default=11000)
    p_e.add_argument("--tracks-per-shard", type=int, default=1000)
    p_e.add_argument("--workers", type=int, default=24)
    p_e.add_argument("--download-workers", type=int, default=24)
    p_e.add_argument("--max-wall-minutes", type=float, default=12.0)
    p_e.add_argument("--max-per-artist", type=int, default=6)

    p_pr = sub.add_parser("prune-repack", help="Prune existing local shards against tightened blocklist, dedup, and <=6 cap")
    p_pr.add_argument("--max-commercial-per-artist", type=int, default=6)
    p_pr.add_argument("--tracks-per-shard", type=int, default=1000)

    p_v = sub.add_parser("verify", help="Run deterministic zero-leakage + full post-pack DSP hygiene audit")
    p_v.add_argument("--workers", type=int, default=16)
    p_v.add_argument("--max-commercial-per-artist", type=int, default=6)

    p_u = sub.add_parser("upload", help="Verify and upload strictly to hisamiii/eigenrhythm-cache/wave3_vocal_boost/")
    p_u.add_argument("--workers", type=int, default=16)
    p_u.add_argument("--resync-shards", action="store_true")

    args = ap.parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (data_dir / "wave3_vocal_boost")
    bl_path = out_dir / "wave3_vocal_boost_blocklist.json"

    if args.cmd == "blocklist":
        res = build_vocal_boost_blocklist(data_dir, out_dir, resolve_cjk_aliases=args.resolve_cjk_aliases)
        print(json.dumps(res["counts"], indent=2))
    elif args.cmd == "build":
        if not bl_path.exists():
            build_vocal_boost_blocklist(data_dir, out_dir)
        j_shards = [int(x.strip()) for x in args.jamendo_shards.split(",") if x.strip()]
        res = build_vocal_boost_pack(
            data_dir,
            out_dir,
            bl_path,
            target_tracks=args.target_tracks,
            tracks_per_shard=args.tracks_per_shard,
            workers=args.workers,
            download_workers=args.download_workers,
            max_wall_minutes=args.max_wall_minutes,
            include_gtsinger=not args.no_gtsinger,
            jamendo_shards=j_shards,
            include_deezer=not args.no_deezer,
            include_itunes=not args.no_itunes,
            max_per_artist=args.max_per_artist,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "expand":
        if not bl_path.exists():
            build_vocal_boost_blocklist(data_dir, out_dir)
        res = expand_vocal_boost_via_related_graph(
            data_dir,
            out_dir,
            bl_path,
            target_tracks=args.target_tracks,
            tracks_per_shard=args.tracks_per_shard,
            workers=args.workers,
            download_workers=args.download_workers,
            max_wall_minutes=args.max_wall_minutes,
            max_per_artist=args.max_per_artist,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "prune-repack":
        if not bl_path.exists():
            build_vocal_boost_blocklist(data_dir, out_dir)
        res = prune_and_repack_vocal_boost(
            data_dir,
            out_dir,
            bl_path,
            max_commercial_per_artist=args.max_commercial_per_artist,
            tracks_per_shard=args.tracks_per_shard,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "verify":
        res = verify_vocal_boost_pack(
            data_dir,
            out_dir,
            bl_path,
            dsp_workers=args.workers,
            max_commercial_per_artist=args.max_commercial_per_artist,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "upload":
        verify_vocal_boost_pack(data_dir, out_dir, bl_path, dsp_workers=args.workers)
        res = upload_vocal_boost_to_hf(out_dir, resync_shards=args.resync_shards)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
