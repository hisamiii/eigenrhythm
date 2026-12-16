"""text normalization, atomic artist splitting, and remaster/audio deduplication."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence
from urllib.parse import urlparse

import numpy as np

_BRACKETS = re.compile(r"[\(\[\{【（［].*?[\)\]\}】）］]")
# TEXT-01: never match bare `with` (truncates real titles like "With You Friends" and
# band names like "In Love With a Ghost"); parenthetical `(with ...)` is handled separately.
_FEAT = re.compile(r"\b(?:feat\.?|ft\.?|featuring)\b.*$", re.I)
_PAREN_WITH = re.compile(r"\(\s*with\s+[^)]+\)|\[\s*with\s+[^\]]+\]", re.I)
# DATA-01 / FM-4: match both "Remastered 2012" AND "2004 Remaster" / "2011 Remastered Version" / "2024 Digital Master"
_NOISE = re.compile(
    r"\b(?:"
    r"official(?:\s+music)?\s+(?:video|audio)|music\s+video|lyric\s+video|lyrics?|"
    r"full\s+ver(?:sion)?|hq|hd|mv|pv|"
    r"original\s+mix|extended\s+mix|radio\s+edit|"
    r"(?:\d{4}\s+)?(?:digital\s+)?remaster(?:ed)?(?:\s+\d{4})?(?:\s+version)?|"
    r"(?:\d{4}\s+)?digital\s+master|"
    r"explicit"
    r")\b",
    re.I,
)
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
_TOPIC = re.compile(r"\s*-\s*topic$", re.I)
_DISCOGRAPHY_PREFIX = re.compile(r"^\s*discography\s+of\s+", re.I)

# Known atomic multi-token band/duo/group names that contain `&`, `and`, `,`, or `/`
# and MUST NOT be shattered by `split_artists` (TEXT-01 / FM-4).
_PROTECTED_BANDS: frozenset[str] = frozenset({
    "above & beyond",
    "above and beyond",
    "ac/dc",
    "axwell & ingrosso",
    "axwell and ingrosso",
    "belle & sebastian",
    "belle and sebastian",
    "blood, sweat & tears",
    "blood, sweat and tears",
    "bob marley & the wailers",
    "bob marley and the wailers",
    "brooks & dunn",
    "calyx & teebee",
    "calyx and teebee",
    "camo & krooked",
    "camo and krooked",
    "chase & status",
    "chase and status",
    "coheed & cambria",
    "coheed and cambria",
    "crosby, stills & nash",
    "crosby, stills, nash & young",
    "daryl hall & john oates",
    "earth, wind & fire",
    "earth, wind and fire",
    "echo & the bunnymen",
    "echo and the bunnymen",
    "emerson, lake & palmer",
    "florence & the machine",
    "florence and the machine",
    "florence + the machine",
    "fred v & grafix",
    "fred v and grafix",
    "hall & oates",
    "huey lewis & the news",
    "huey lewis and the news",
    "ike & tina turner",
    "kc & the sunshine band",
    "kc and the sunshine band",
    "kool & the gang",
    "kool and the gang",
    "love & rockets",
    "love and rockets",
    "martha & the vandellas",
    "martha and the vandellas",
    "mumford & sons",
    "mumford and sons",
    "nick cave & the bad seeds",
    "nick cave and the bad seeds",
    "of mice & men",
    "of mice and men",
    "peter, bjorn & john",
    "peter, bjorn and john",
    "peter bjorn and john",
    "simon & garfunkel",
    "simon and garfunkel",
    "siouxsie & the banshees",
    "siouxsie and the banshees",
    "sly & the family stone",
    "sly and the family stone",
    "tegan & sara",
    "tegan and sara",
    "the mamas & the papas",
    "the mamas and the papas",
    "tom petty & the heartbreakers",
    "tom petty and the heartbreakers",
    "tyler, the creator",
})

# Unambiguous collaboration delimiters (never splits unspaced slashes like AC/DC)
_STRONG_ARTIST_SPLIT = re.compile(
    r"\s*(?:;|×|\bx\b(?=\s)|\bvs\.?\b|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b|\s+/\s+)\s*",
    re.I,
)
# Secondary split on `&`, `and`, or `,` when NOT a band epithet/backing-band pattern
_WEAK_ARTIST_SPLIT = re.compile(
    r"\s*(?:&|\band\b(?!\s+the\b)|,(?!\s+the\b))\s*",
    re.I,
)
_BACKING_BAND_RE = re.compile(r"^.+?\s+(?:&|and)\s+the\s+.+$", re.I)
_EPITHET_THE_RE = re.compile(r"^[^,]+,\s+the\s+[^,]+$", re.I)

# FM-4: explicit crossfade digests, album samples, and fake/spam scrobble titles
_SPAM_OR_DIGEST_RE = re.compile(
    r"(?:"
    r"\bxfd\b|\bcrossfade\b|\balbum\s+sample\b|\bdigest\b|\bmegamix\b|"
    r"\bfrom\s+gtavi\b|\bgtavi\b|"
    r"^\s*obejrzano\s*:"
    r")",
    re.I,
)


def _strip_diacritics(s: str) -> str:
    """Fold diacritics via NFKD decomposition so accented variants match ASCII equivalents."""
    decomp = unicodedata.normalize("NFKD", s)
    stripped = "".join(ch for ch in decomp if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFKC", stripped)


def fold(s: str | None) -> str:
    if not s:
        return ""
    s = _strip_diacritics(s)
    return s.casefold().strip()


def norm_artist(s: str | None) -> str:
    s = fold(s)
    s = _DISCOGRAPHY_PREFIX.sub("", s)
    s = _TOPIC.sub("", s)
    s = _PAREN_WITH.sub("", s)
    s = _FEAT.sub("", s)
    s = re.sub(r"^the\s+", "", s)
    s = s.replace("_", " ")
    s = _NON_WORD.sub(" ", s)
    return " ".join(s.split())


def norm_title(s: str | None) -> str:
    """strip bracketed versions/feat/noise; keep remix names? no: remix tags live in brackets and are
    dropped, so 'x (y remix)' and 'x' collide. the matcher re-checks remix tokens separately."""
    s = fold(s)
    s = _BRACKETS.sub(" ", s)
    s = _FEAT.sub("", s)
    s = _NOISE.sub(" ", s)
    s = s.replace("_", " ")
    s = _NON_WORD.sub(" ", s)
    return " ".join(s.split())


_REMIX = re.compile(r"\b(remix|rmx|bootleg|vip|flip|edit|cover|live|instrumental|inst|off vocal)\b", re.I)


def version_tokens(s: str | None) -> frozenset[str]:
    """tokens that mark a different recording (remix, vip, live...)."""
    return frozenset(m.group(1).lower() for m in _REMIX.finditer(fold(s)))


def _normalize_whitespace(s: str) -> str:
    return " ".join(s.split())


def split_artists(s: str | None) -> list[str]:
    """Split multi-artist credits into normalized atomic artist tokens while protecting single-entity bands."""
    raw = fold(s)
    if not raw:
        return []
    raw = _DISCOGRAPHY_PREFIX.sub("", raw)
    raw = _TOPIC.sub("", raw)
    # Extract any parenthetical `(with Guest)` credits into explicit tokens before stripping
    extra_with: list[str] = []
    for m in _PAREN_WITH.finditer(raw):
        inner = re.sub(r"^[\(\[]\s*with\s+|[\)\]]$", "", m.group(0), flags=re.I).strip()
        if inner:
            extra_with.append(inner)
    raw = _PAREN_WITH.sub("", raw).strip()

    coarse_parts = [p.strip() for p in _STRONG_ARTIST_SPLIT.split(raw) if p and p.strip()]
    coarse_parts.extend(extra_with)

    out: list[str] = []
    seen: set[str] = set()
    for chunk in coarse_parts:
        c_ws = _normalize_whitespace(chunk)
        if not c_ws:
            continue
        # Protect known atomic band names, "X & the Y" backing bands, and "X, the Y" monikers
        if c_ws in _PROTECTED_BANDS or _BACKING_BAND_RE.match(c_ws) or _EPITHET_THE_RE.match(c_ws):
            na = norm_artist(c_ws)
            if na and na not in seen:
                seen.add(na)
                out.append(na)
            continue
        # Handle "& the ..." inside a compound string cleanly by not splitting `&` before `the`
        sub_parts = re.split(r"\s*(?:&(?!\s+the\b)|\band\b(?!\s+the\b)|,(?!\s+the\b))\s*", c_ws, flags=re.I)
        for sp in sub_parts:
            na = norm_artist(sp)
            if na and na not in seen:
                seen.add(na)
                out.append(na)
    return out


def primary_artist_key(s: str | None) -> str:
    """Canonical primary artist key for caps, grouping, and entity dedup."""
    parts = split_artists(s)
    return parts[0] if parts else norm_artist(s)


_TITLE_FEAT_RE = re.compile(r"[\(\[]?\s*(?:feat\.?|ft\.?|featuring|with)\s+([^\)\]]+)", re.I)
_TITLE_REMIXER_RE = re.compile(r"[\(\[]\s*([^\)\]]+?)\s+(?:remix|rmx|bootleg|flip|edit|rework)\s*[\)\]]", re.I)


def extract_all_artist_tokens(artist_raw: str | None, title_raw: str | None = None) -> set[str]:
    """Extract every normalized artist token across primary, collab, `feat.`/`(with ...)`, and remix credits."""
    tokens: set[str] = set()
    if artist_raw:
        na = norm_artist(artist_raw)
        if na:
            tokens.add(na)
        # Preserve `feat.` / `ft.` / `featuring` guests before `norm_artist` strips them
        folded_a = fold(artist_raw)
        for m in _TITLE_FEAT_RE.finditer(folded_a):
            for tok in split_artists(m.group(1)):
                if tok:
                    tokens.add(tok)
        for tok in split_artists(artist_raw):
            if tok:
                tokens.add(tok)
    if title_raw:
        folded_t = fold(title_raw)
        for m in _TITLE_FEAT_RE.finditer(folded_t):
            for tok in split_artists(m.group(1)):
                if tok:
                    tokens.add(tok)
        for m in _TITLE_REMIXER_RE.finditer(folded_t):
            for tok in split_artists(m.group(1)):
                if tok:
                    tokens.add(tok)
    return tokens


def is_spam_or_digest_title(title: str | None) -> bool:
    """Return True for album crossfades (XFD), digests, samples, and fake/spam titles (FM-4)."""
    if not title:
        return False
    return bool(_SPAM_OR_DIGEST_RE.search(fold(title)))


def extract_url_artist_slugs(url: str | None = None, source_seed: str | None = None) -> set[str]:
    """Extract normalized artist tokens from Bandcamp subdomains, SoundCloud channel slugs, and source_seed."""
    tokens: set[str] = set()
    if source_seed:
        sd = fold(source_seed)
        if ":" in sd:
            prefix, rest = sd.split(":", 1)
            if any(k in prefix for k in ("bandcamp", "soundcloud", "artist", "mb-", "lb-")):
                for tok in split_artists(rest) or [norm_artist(rest)]:
                    if tok:
                        tokens.add(tok)
    if url:
        try:
            pu = urlparse(url.strip())
            host = (pu.netloc or "").casefold()
            path_parts = [p for p in (pu.path or "").split("/") if p]
            if host.endswith(".bandcamp.com"):
                sub = host[: -len(".bandcamp.com")].strip(".")
                if sub and sub not in ("www", "daily", "music"):
                    na = norm_artist(sub.replace("-", " "))
                    if na:
                        tokens.add(na)
                    compact = norm_artist(sub)
                    if compact:
                        tokens.add(compact)
            elif "soundcloud.com" in host and path_parts:
                slug = re.sub(r"-\d+$", "", path_parts[0])
                na = norm_artist(slug.replace("-", " ").replace("_", " "))
                if na and na not in ("discover", "stream", "sets", "tracks"):
                    tokens.add(na)
        except Exception:  # noqa: BLE001
            pass
    return tokens


def dedup_remaster_indices(
    ranked_indices: Sequence[int] | np.ndarray,
    artists: Sequence[str | None],
    titles: Sequence[str | None],
    *,
    embeddings: np.ndarray | None = None,
    library_embeddings: np.ndarray | None = None,
    slate_cos_thresh: float = 0.92,
    library_cos_thresh: float = 0.96,
    filter_spam: bool = True,
    top_k: int | None = None,
) -> np.ndarray:
    """Filter ranked candidate indices by removing remasters, title/audio near-duplicates, and library duplicates (FM-4).

    Args:
        ranked_indices: Candidate indices sorted best-first.
        artists: Full catalog artist strings aligned to indices.
        titles: Full catalog title strings aligned to indices.
        embeddings: Optional `(N, D)` audio embeddings for within-slate (`slate_cos_thresh`) &
            library (`library_cos_thresh`) acoustic duplicate gating.
        library_embeddings: Optional `(M, D)` user library audio embeddings; candidates with max
            cosine `> library_cos_thresh` against any library track are dropped.
        slate_cos_thresh: Drop candidate if cosine to an already-selected slate item exceeds this.
        library_cos_thresh: Drop candidate if cosine to any library track exceeds this.
        filter_spam: Drop XFD/crossfade/album-sample/GTAVI/Obejrzano spam titles.
        top_k: Optional maximum number of deduplicated indices to return.
    """
    emb_u = None
    if embeddings is not None and len(embeddings) > 0:
        arr = np.asarray(embeddings, dtype=np.float32)
        emb_u = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)

    lib_u = None
    if library_embeddings is not None and len(library_embeddings) > 0 and emb_u is not None:
        larr = np.asarray(library_embeddings, dtype=np.float32)
        lib_u = larr / np.maximum(np.linalg.norm(larr, axis=1, keepdims=True), 1e-8)

    kept: list[int] = []
    kept_keys: set[tuple[str, str]] = set()
    kept_vecs: list[np.ndarray] = []

    for raw_i in ranked_indices:
        idx = int(raw_i)
        title = titles[idx] if idx < len(titles) else ""
        artist = artists[idx] if idx < len(artists) else ""
        if filter_spam and is_spam_or_digest_title(title):
            continue

        pa = primary_artist_key(artist)
        nt = norm_title(title)
        t_key = (pa, nt)
        if nt and t_key in kept_keys:
            continue

        if emb_u is not None and idx < len(emb_u):
            v = emb_u[idx]
            if lib_u is not None and float(np.max(lib_u @ v)) > float(library_cos_thresh):
                continue
            if kept_vecs:
                sims = np.asarray(kept_vecs, dtype=np.float32) @ v
                if float(np.max(sims)) > float(slate_cos_thresh):
                    continue
            kept_vecs.append(v)

        if nt:
            kept_keys.add(t_key)
        kept.append(idx)
        if top_k is not None and len(kept) >= int(top_k):
            break

    return np.asarray(kept, dtype=np.int64)
