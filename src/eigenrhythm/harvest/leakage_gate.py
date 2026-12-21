"""Fail-closed eval zero-leakage blocklist gate shared across harvest and teacher/training scripts.

Single source of truth imported by `eigenrhythm.harvest.wave4` and `scripts/w3_teacher_worker.py`.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from eigenrhythm.textnorm import (
    collapse_artist_key_safe,
    expand_cjk_romaji_aliases,
    extract_leakage_artist_tokens,
    extract_url_artist_slugs,
    norm_title_nfkd,
)


class ZeroLeakageViolationError(RuntimeError):
    """Raised on startup if ANY union track overlaps held-out eval blocklists."""


_LIGATURE_TABLE = str.maketrans(
    {
        "œ": "oe",
        "Œ": "oe",
        "æ": "ae",
        "Æ": "ae",
        "ß": "ss",
        "ø": "o",
        "Ø": "o",
        "ł": "l",
        "Ł": "l",
        "đ": "d",
        "Đ": "d",
    }
)
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

# Trailing ensemble/group suffixes stripped for artist-identity leakage matching
ENSEMBLE_SUFFIXES: tuple[str, ...] = (
    "trio",
    "quartet",
    "quintet",
    "sextet",
    "septet",
    "octet",
    "band",
    "orchestra",
    "ensemble",
    "group",
    "project",
    "experience",
    "collective",
    "chorus",
    "choir",
    "singers",
    "players",
    "combo",
    "syndicate",
)
_ENSEMBLE_SUFFIX_RE = re.compile(r"(?:\s+(?:" + "|".join(ENSEMBLE_SUFFIXES) + r"))+$")
_ENSEMBLE_BASE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "new",
        "all",
        "big",
        "red",
        "blue",
        "jazz",
        "rock",
        "soul",
        "funk",
        "folk",
        "punk",
        "pop",
        "dub",
        "club",
        "live",
        "free",
        "dark",
        "wild",
        "gold",
        "star",
        "city",
        "east",
        "west",
        "high",
        "deep",
        "last",
        "next",
        "real",
        "true",
        "good",
        "bad",
        "old",
        "one",
        "two",
    }
)


def normalize_text_nfkd(text: str | None) -> str:
    """NFKD + ligature folding consistent with `#577` blocklist hygiene (preserving kana dakuten)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text).strip()).translate(_LIGATURE_TABLE)
    out_chars: list[str] = []
    for ch in s:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF:
            out_chars.append(ch)
            continue
        decomp = unicodedata.normalize("NFKD", ch)
        out_chars.append(
            "".join(
                c
                for c in decomp
                if unicodedata.category(c) != "Mn" or c in ("\u3099", "\u309a")
            )
        )
    s = unicodedata.normalize("NFKC", "".join(out_chars)).lower()
    s = _NON_WORD_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def collapse_artist_text(norm_artist: str) -> str:
    """Space/punctuation-collapsed artist key allowing >=3-char ASCII exact matches (e.g. `i am`/`iam`, `t n t`/`tnt`)."""
    return collapse_artist_key_safe(norm_artist)


def strip_ensemble_suffixes(norm_artist: str | None) -> str:
    """Strip trailing ensemble suffixes (e.g. `bill laurance trio` -> `bill laurance`).

    Returns empty string when no suffix was stripped or when the stripped stem is too short/generic.
    """
    if not norm_artist:
        return ""
    s = normalize_text_nfkd(norm_artist)
    if not s:
        return ""
    stripped = _ENSEMBLE_SUFFIX_RE.sub("", s).strip()
    if not stripped or stripped == s:
        return ""
    if len(stripped) < 4 or stripped in _ENSEMBLE_BASE_STOPWORDS:
        return ""
    return stripped


def _extract_row_artist_candidates(row: dict[str, Any]) -> set[str]:
    """Extract all zero-leakage artist tokens from raw/norm artist, raw/norm title, URLs, and `artist_tokens`."""
    candidates: set[str] = set()
    araw = row.get("artist_raw")
    a_plain = row.get("artist")
    anorm = row.get("norm_artist")
    traw = row.get("title_raw")
    t_plain = row.get("title")
    tnorm = row.get("norm_title")
    title_any = str(traw or t_plain or tnorm or "")

    for a_src in (araw, a_plain, anorm):
        if a_src:
            na = normalize_text_nfkd(str(a_src))
            if na:
                candidates.add(na)
            for tok in extract_leakage_artist_tokens(str(a_src), title_any):
                ntok = normalize_text_nfkd(tok)
                if ntok:
                    candidates.add(ntok)
    for t_src in (traw, t_plain, tnorm):
        if t_src:
            for tok in extract_leakage_artist_tokens(None, str(t_src)):
                ntok = normalize_text_nfkd(tok)
                if ntok:
                    candidates.add(ntok)
    # Audit #6 P0-9: also extract Bandcamp / platform subdomain artist slugs from URL fields
    for url_key in ("item_url", "url", "track_url", "artist_url", "source_url"):
        uval = row.get(url_key)
        if uval:
            for slug in extract_url_artist_slugs(url=str(uval), source_seed=row.get("source_seed")):
                nslug = normalize_text_nfkd(slug)
                if nslug:
                    candidates.add(nslug)
    if row.get("source_seed") and not any(row.get(k) for k in ("item_url", "url", "track_url", "artist_url", "source_url")):
        for slug in extract_url_artist_slugs(url=None, source_seed=str(row["source_seed"])):
            nslug = normalize_text_nfkd(slug)
            if nslug:
                candidates.add(nslug)
    for tok in row.get("artist_tokens") or ():
        if tok:
            ntok = normalize_text_nfkd(str(tok))
            if ntok:
                candidates.add(ntok)
            for al in expand_cjk_romaji_aliases(str(tok)):
                nal = normalize_text_nfkd(al)
                if nal:
                    candidates.add(nal)
    for tok in list(candidates):
        eb = strip_ensemble_suffixes(tok)
        if eb:
            candidates.add(eb)
    candidates.discard("")
    return candidates


def load_blocklist_sets(
    blocklist_paths: list[str | Path],
) -> dict[str, set[str]]:
    """Fail-closed loader for eval exclusion sets (`wave3_blocklist.json`, `wave4_blocklist.json`, etc.).

    Raises `FileNotFoundError` immediately if ANY requested blocklist file is missing.
    """
    if not blocklist_paths:
        raise FileNotFoundError("Zero-leakage blocklist_paths cannot be empty")
    resolved: list[Path] = []
    missing: list[str] = []
    for bp in blocklist_paths:
        p = Path(bp)
        if not p.is_file():
            missing.append(str(p))
        else:
            resolved.append(p)
    if missing:
        raise FileNotFoundError(
            f"FAIL-CLOSED: required eval blocklist file(s) missing: {missing}"
        )

    artists: set[str] = set()
    artists_collapsed: set[str] = set()
    ensemble_bases: set[str] = set()
    artist_titles: set[str] = set()
    art_mbids: set[str] = set()
    rec_mbids: set[str] = set()
    deezer_ids: set[str] = set()
    itunes_ids: set[str] = set()
    deezer_track_ids: set[str] = set()
    itunes_track_ids: set[str] = set()

    for p in resolved:
        doc = json.loads(p.read_text(encoding="utf-8"))
        for key in (
            "audio_blocked_artists",
            "blocked_artists",
            "p6_held_r6_artists",
            "ug1k_catalog_artists",
        ):
            for a in doc.get(key, []):
                if not a:
                    continue
                raw_a = str(a)
                na = normalize_text_nfkd(raw_a)
                toks = {na} if na else set()
                for t in extract_leakage_artist_tokens(raw_a):
                    nt = normalize_text_nfkd(t)
                    if nt:
                        toks.add(nt)
                for t in toks:
                    artists.add(t)
                    ca = collapse_artist_text(t)
                    if ca:
                        artists_collapsed.add(ca)
                    eb = strip_ensemble_suffixes(t)
                    if eb:
                        ensemble_bases.add(eb)
                        ceb = collapse_artist_text(eb)
                        if ceb:
                            artists_collapsed.add(ceb)
        for eb in doc.get("blocked_ensemble_bases", []):
            neb = normalize_text_nfkd(str(eb)) if eb else ""
            if neb:
                ensemble_bases.add(neb)
                ceb = collapse_artist_text(neb)
                if ceb:
                    artists_collapsed.add(ceb)
        for ca in doc.get("blocked_artists_collapsed", []):
            if ca:
                cs = collapse_artist_text(normalize_text_nfkd(str(ca)))
                if cs:
                    artists_collapsed.add(cs)
                artists_collapsed.add(str(ca).strip().lower())
        for key in (
            "audio_blocked_artist_titles",
            "blocked_artist_titles",
            "p6_held_r6_artist_titles",
            "ug1k_catalog_artist_titles",
        ):
            for at in doc.get(key, []):
                s = str(at)
                if "|||" in s:
                    a, t = s.split("|||", 1)
                    artist_titles.add(f"{normalize_text_nfkd(a)}|||{normalize_text_nfkd(t)}")
                else:
                    artist_titles.add(normalize_text_nfkd(s))
        for key in ("audio_blocked_art_mbids", "blocked_artist_mbids"):
            for m in doc.get(key, []):
                if m:
                    art_mbids.add(str(m).strip().lower())
        for key in ("audio_blocked_rec_mbids", "blocked_recording_mbids"):
            for m in doc.get(key, []):
                if m:
                    rec_mbids.add(str(m).strip().lower())
        for did in doc.get("blocked_deezer_artist_ids", []):
            if did is not None:
                deezer_ids.add(str(did).strip())
        for iid in doc.get("blocked_itunes_artist_ids", []):
            if iid is not None:
                itunes_ids.add(str(iid).strip())
        for dtid in doc.get("blocked_deezer_track_ids", []):
            if dtid is not None:
                deezer_track_ids.add(str(dtid).strip())
        for itid in doc.get("blocked_itunes_track_ids", []):
            if itid is not None:
                itunes_track_ids.add(str(itid).strip())

    return {
        "artists": artists,
        "artists_collapsed": artists_collapsed,
        "ensemble_bases": ensemble_bases,
        "artist_titles": artist_titles,
        "art_mbids": art_mbids,
        "rec_mbids": rec_mbids,
        "deezer_ids": deezer_ids,
        "itunes_ids": itunes_ids,
        "deezer_track_ids": deezer_track_ids,
        "itunes_track_ids": itunes_track_ids,
    }


def _extract_platform_artist_id(row: dict[str, Any], field: str, prefix: str) -> str | None:
    val = row.get(field)
    if val is not None and str(val).strip():
        s = str(val).strip()
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
        elif ":" in s:
            head, rest = s.split(":", 1)
            if head.lower() in ("deezer", "deezer_artist", "itunes", "itunes_artist") and rest.strip():
                s = rest.strip()
        if s:
            return s
    aid = str(row.get("artist_id") or "").strip()
    if aid.startswith(prefix):
        rest = aid[len(prefix) :].strip()
        if rest:
            return rest
    return None


def _extract_platform_track_id(
    row: dict[str, Any],
    field: str,
    tid_prefix: str,
    stem_prefix: str,
) -> str | None:
    val = row.get(field)
    if val is not None and str(val).strip():
        s = str(val).strip()
        if s.startswith(tid_prefix):
            s = s[len(tid_prefix) :].strip()
        elif s.startswith(stem_prefix):
            s = s[len(stem_prefix) :].strip()
        if s:
            return s
    tid = str(row.get("track_id") or "").strip()
    if tid.startswith(tid_prefix):
        rest = tid[len(tid_prefix) :].strip()
        if rest.isdigit():
            return rest
    stem = str(row.get("stem") or "").strip()
    if stem.startswith(stem_prefix):
        rest = stem[len(stem_prefix) :].strip()
        if rest.isdigit():
            return rest
    return None


def _row_blocklist_reason(
    row: dict[str, Any],
    bl: dict[str, set[str]],
    *,
    strict_collapsed: bool = True,
) -> str | None:
    dtid = _extract_platform_track_id(row, "deezer_track_id", "deezer:", "dz_")
    if dtid is not None and dtid in bl.get("deezer_track_ids", ()):
        return f"blocked_deezer_track_id:{dtid}"
    itid = _extract_platform_track_id(row, "itunes_track_id", "itunes:", "it_")
    if itid is not None and itid in bl.get("itunes_track_ids", ()):
        return f"blocked_itunes_track_id:{itid}"

    cand_artists = _extract_row_artist_candidates(row)
    cand_titles = {
        t
        for t in (
            normalize_text_nfkd(row.get("norm_title", "")),
            normalize_text_nfkd(norm_title_nfkd(row.get("title_raw", ""))),
            normalize_text_nfkd(norm_title_nfkd(row.get("title", ""))),
        )
        if t
    }
    ens_bases = bl.get("ensemble_bases", ())
    for ca_tok in cand_artists:
        if ca_tok in bl["artists"]:
            return f"blocked_artist:{ca_tok}"
        if ca_tok in ens_bases:
            return f"blocked_ensemble_artist:{ca_tok}"
        if strict_collapsed:
            ca = collapse_artist_text(ca_tok)
            if ca and ca in bl["artists_collapsed"]:
                return f"blocked_artist_collapsed:{ca}"
        for nt in cand_titles:
            if f"{ca_tok}|||{nt}" in bl["artist_titles"]:
                return f"blocked_artist_title:{ca_tok}|||{nt}"
    for amb in [row.get("artist_mbid")] + list(row.get("artist_mbids") or []):
        if amb and str(amb).strip().lower() in bl["art_mbids"]:
            return f"blocked_artist_mbid:{amb}"
    rmb = row.get("recording_mbid")
    if rmb and str(rmb).strip().lower() in bl["rec_mbids"]:
        return f"blocked_recording_mbid:{rmb}"
    did = _extract_platform_artist_id(row, "deezer_artist_id", "deezer_artist:")
    if did is not None and did in bl["deezer_ids"]:
        return f"blocked_deezer_artist_id:{did}"
    iid = _extract_platform_artist_id(row, "itunes_artist_id", "itunes_artist:")
    if iid is not None and iid in bl["itunes_ids"]:
        return f"blocked_itunes_artist_id:{iid}"
    return None


def assert_zero_eval_overlap(
    union_rows: list[dict[str, Any]],
    blocklist_paths: list[str | Path],
    *,
    strict_collapsed: bool = True,
) -> dict[str, Any]:
    """Startup fail-closed gate: assert 0 overlap across exact, NFKD, collapsed, ensemble, MBID, track & artist IDs.

    Raises `FileNotFoundError` if ANY requested blocklist is missing, and
    `ZeroLeakageViolationError` immediately if ANY overlap is detected.
    """
    bl = load_blocklist_sets(list(blocklist_paths))
    hits: list[dict[str, str]] = []

    for row in union_rows:
        reason = _row_blocklist_reason(row, bl, strict_collapsed=strict_collapsed)
        if reason is not None:
            hits.append(
                {
                    "stem": str(row.get("stem", "")),
                    "track_id": str(row.get("track_id", "")),
                    "pack": str(row.get("pack", "")),
                    "reason": reason,
                }
            )
            if len(hits) >= 20:
                break

    if hits:
        sample = "; ".join(f"{h['stem']}({h['reason']})" for h in hits[:5])
        raise ZeroLeakageViolationError(
            f"ZERO-LEAKAGE ABORT: detected >= {len(hits)} eval-blocklist overlaps in Wave 3 union! Examples: {sample}"
        )

    return {
        "passed": True,
        "n_checked": len(union_rows),
        "n_overlaps": 0,
        "strict_collapsed": bool(strict_collapsed),
        "blocklist_files": [str(Path(p)) for p in blocklist_paths],
        "n_blocked_artists": len(bl["artists"]),
        "n_blocked_artists_collapsed": len(bl["artists_collapsed"]),
        "n_blocked_artist_titles": len(bl["artist_titles"]),
        "n_blocked_deezer_track_ids": len(bl["deezer_track_ids"]),
        "n_blocked_itunes_track_ids": len(bl["itunes_track_ids"]),
    }
