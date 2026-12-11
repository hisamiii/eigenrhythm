"""text normalization shared by the matcher, the harvester and dedup."""

from __future__ import annotations

import re
import unicodedata

_BRACKETS = re.compile(r"[\(\[\{【（［].*?[\)\]\}】）］]")
_FEAT = re.compile(r"\b(feat\.?|ft\.?|featuring|with)\b.*$", re.I)
_NOISE = re.compile(
    r"\b(official( music)? (video|audio)|music video|lyric video|lyrics?|full ver(sion)?|hq|hd|mv|pv|"
    r"original mix|extended mix|radio edit|remaster(ed)?( \d{4})?|explicit)\b",
    re.I,
)
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
_TOPIC = re.compile(r"\s*-\s*topic$", re.I)


def fold(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    return s.casefold().strip()


def norm_artist(s: str | None) -> str:
    s = fold(s)
    s = _TOPIC.sub("", s)
    s = _FEAT.sub("", s)
    s = re.sub(r"^the\s+", "", s)
    s = _NON_WORD.sub(" ", s)
    return " ".join(s.split())


def norm_title(s: str | None) -> str:
    """strip bracketed versions/feat/noise; keep remix names? no: remix tags live in brackets and are
    dropped, so 'x (y remix)' and 'x' collide. the matcher re-checks remix tokens separately."""
    s = fold(s)
    s = _BRACKETS.sub(" ", s)
    s = _FEAT.sub("", s)
    s = _NOISE.sub(" ", s)
    s = _NON_WORD.sub(" ", s)
    return " ".join(s.split())


_REMIX = re.compile(r"\b(remix|rmx|bootleg|vip|flip|edit|cover|live|instrumental|inst|off vocal)\b", re.I)


def version_tokens(s: str | None) -> frozenset[str]:
    """tokens that mark a different recording (remix, vip, live...)."""
    return frozenset(m.group(1).lower() for m in _REMIX.finditer(fold(s)))


def split_artists(s: str | None) -> list[str]:
    s = fold(s)
    parts = re.split(r"\s*(?:,|&|×| x |/|;|\bvs\.?\b|\band\b|feat\.?|ft\.?)\s*", s)
    return [norm_artist(p) for p in parts if norm_artist(p)]
