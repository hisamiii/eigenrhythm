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

# MusicBrainz Special Purpose Artist (SPA) MBIDs that MUST NEVER be used for
# artist union-find or blocklist artist_mbid matching (Audit #4 P0-5).
MUSICBRAINZ_SPA_MBIDS: frozenset[str] = frozenset({
    "125ec42a-7229-4250-afc5-e057484327fe",  # [unknown]
    "89ad4ac3-39f7-470e-963a-56509c546377",  # Various Artists
    "f731ccc4-e22a-43af-a747-64213329e088",  # [anonymous]
    "eec63d3c-3b81-4ad4-b1e4-7c147d4d2b61",  # [no artist]
})

# Known standalone acts starting with "the " that are NOT backing bands when
# appearing after `&` / `and` (e.g. "Drake & The Weeknd").
_KNOWN_STANDALONE_THE_ACTS: frozenset[str] = frozenset({
    "the weeknd",
    "the alchemist",
    "the chainsmokers",
    "the kid laroi",
    "the notorious big",
    "the notorious b.i.g.",
    "the prodigy",
    "the roots",
    "the game",
    "the cure",
    "the killers",
    "the strokes",
    "the smiths",
    "the 1975",
    "the xx",
    "the neighbourhood",
    "the chemical brothers",
    "the avalanches",
    "the pharcyde",
    "the dream",
    "the-dream",
})

# Unambiguous collaboration delimiters (never splits unspaced slashes like AC/DC
# or leading "X " in band names like "X Japan").
_STRONG_ARTIST_SPLIT = re.compile(
    r"(?:\s*(?:;|×|\bvs\.?\b|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b|\s+/\s+)\s*|(?<=\S)\s+\bx\b(?=\s)\s*)",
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


_KANA_COMBINING: frozenset[str] = frozenset({"\u3099", "\u309a"})

# Latin extended characters that NFKD does not decompose to base ASCII
_LATIN_EXTRA_FOLD = str.maketrans(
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


def _strip_diacritics(s: str) -> str:
    """Fold Latin diacritics via NFKD while preserving Japanese kana dakuten/handakuten."""
    # First normalize halfwidth/decomposed kana (e.g. 'ﾌﾞ' or 'フ\\u3099' -> 'ブ') via NFKC.
    normed = unicodedata.normalize("NFKC", s)
    out: list[str] = []
    for ch in normed:
        if "\u3040" <= ch <= "\u30ff":
            # Never strip dakuten/handakuten from Japanese hiragana/katakana.
            out.append(ch)
        else:
            decomp = unicodedata.normalize("NFKD", ch)
            out.append(
                "".join(
                    c
                    for c in decomp
                    if unicodedata.category(c) != "Mn" or c in _KANA_COMBINING
                )
            )
    return unicodedata.normalize("NFKC", "".join(out))


def fold(s: str | None) -> str:
    if not s:
        return ""
    s = _strip_diacritics(s)
    return s.casefold().strip()


def norm_artist(s: str | None) -> str:
    s = fold(s)
    s = s.translate(_LATIN_EXTRA_FOLD)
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
        # Protect known atomic band names, "X & the Y" backing bands (unless RHS is a
        # known standalone "the ..." act like "Drake & The Weeknd"), and "X, the Y" monikers.
        is_backing_band = bool(_BACKING_BAND_RE.match(c_ws))
        if is_backing_band:
            rhs_m = re.search(r"\s+(?:&|and)\s+(the\s+.+)$", c_ws, flags=re.I)
            if rhs_m and _normalize_whitespace(rhs_m.group(1)).lower() in _KNOWN_STANDALONE_THE_ACTS:
                is_backing_band = False
        if c_ws in _PROTECTED_BANDS or is_backing_band or _EPITHET_THE_RE.match(c_ws):
            na = norm_artist(c_ws)
            if na and na not in seen:
                seen.add(na)
                out.append(na)
            continue
        # Handle "& the ..." inside a compound string cleanly by not splitting `&` before `the`
        # unless the RHS is a known standalone "the ..." act.
        rhs_m2 = re.search(r"\s+(?:&|and)\s+(the\s+.+)$", c_ws, flags=re.I)
        if rhs_m2 and _normalize_whitespace(rhs_m2.group(1)).lower() in _KNOWN_STANDALONE_THE_ACTS:
            sub_parts = re.split(r"\s*(?:&|\band\b|,(?!\s+the\b))\s*", c_ws, flags=re.I)
        else:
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


# TEXT-01: only match `with` inside brackets `(with ...)` / `[with ...]` / `{with ...}`;
# NEVER match bare `with` in song titles (e.g. "Dance With Me", "With You Friends").
_TITLE_FEAT_RE = re.compile(
    r"(?:[\(\[\{]\s*(?:feat\.?|ft\.?|featuring|with)\s+([^\)\]\}]+)[\)\]\}]|"
    r"\b(?:feat\.?|ft\.?|featuring)\s+([^\(\[\{\)\]\}\-–—]+))",
    re.I,
)
_TITLE_REMIXER_RE = re.compile(
    r"[\(\[\{]\s*([^\)\]\}]+?)\s+(?:remix|rmx|bootleg|flip|edit|rework)\s*[\)\]\}]",
    re.I,
)
_BACKING_BAND_LEAD_RE = re.compile(r"^(.+?)\s+(?:and|&|\+)\s+the\s+.+$", re.I)
_LEAKAGE_COLLAB_SPLIT_RE = re.compile(
    r"\s+(?:x|×|\+|vs\.?|feat\.?|ft\.?|featuring|&|and)\s+|[,;/]",
    re.I,
)
_COLLAPSE_NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)
_SHORT_COLLAPSE_STOPWORDS: frozenset[str] = frozenset(
    {"the", "and", "for", "van", "der", "von", "les", "los", "las", "des", "del"}
)
_KANA_PRESENT_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_PRESENT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

# Hiragana -> Hepburn romaji (longest-match digraphs first)
_HIRA_TO_ROMAJI: dict[str, str] = {
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo",
    "てぃ": "ti", "でぃ": "di", "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo",
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "を": "wo", "ん": "n",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ゔ": "vu",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
}

# Reverse Hepburn + Kunrei romaji -> hiragana table for bidirectional matching
_ROMAJI_TO_HIRA: dict[str, str] = {
    **{v: k for k, v in _HIRA_TO_ROMAJI.items() if k not in ("ぢ", "づ", "ぁ", "ぃ", "ぅ", "ぇ", "ぉ")},
    "si": "し", "ti": "ち", "tu": "つ", "hu": "ふ", "zi": "じ",
    "sya": "しゃ", "syu": "しゅ", "syo": "しょ",
    "tya": "ちゃ", "tyu": "ちゅ", "tyo": "ちょ",
    "jya": "じゃ", "jyu": "じゅ", "jyo": "じょ",
    "zya": "じゃ", "zyu": "じゅ", "zyo": "じょ",
    "cya": "ちゃ", "cyu": "ちゅ", "cyo": "ちょ",
    "n'": "ん",
}
_ROMAJI_KEYS_BY_LEN: tuple[str, ...] = tuple(sorted(_ROMAJI_TO_HIRA.keys(), key=len, reverse=True))

# Canonical bidirectional CJK/kanji <-> romaji artist equivalence clusters (offline fallback when pykakasi/network absent)
_CANONICAL_CJK_ROMAJI_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("official髭男dism", "official hige dandism", "official higedandism", "higedan", "髭男"),
    ("米津玄師", "kenshi yonezu", "yonezu kenshi", "ハチ"),
    ("宇多田ヒカル", "hikaru utada", "utada hikaru"),
    ("椎名林檎", "sheena ringo", "shiina ringo", "ringo sheena", "ringo shiina"),
    ("東京事変", "tokyo jihen", "tokyo incidents"),
    ("坂本龍一", "ryuichi sakamoto", "sakamoto ryuichi"),
    ("久石譲", "joe hisaishi", "hisaishi joe"),
    ("山下達郎", "tatsuro yamashita", "yamashita tatsuro"),
    ("竹内まりや", "mariya takeuchi", "takeuchi mariya"),
    ("大貫妙子", "taeko ohnuki", "taeko onuki", "ohnuki taeko", "onuki taeko"),
    ("藤井風", "fujii kaze", "kaze fujii"),
    ("星野源", "gen hoshino", "hoshino gen"),
    ("青葉市子", "ichiko aoba", "aoba ichiko"),
    ("中森明菜", "akina nakamori", "nakamori akina"),
    ("松原みき", "miki matsubara", "matsubara miki"),
    ("国分友里恵", "yurie kokubu", "kokubu yurie"),
    ("角松敏生", "toshiki kadomatsu", "kadomatsu toshiki"),
    ("杏里", "anri"),
    ("変態紳士クラブ", "hentai shinshi club"),
    ("ずっと真夜中でいいのに", "zutomayo", "zutto mayonaka de ii noni"),
    ("夜遊び", "yoasobi"),
    ("ヨルシカ", "yorushika"),
    ("スピッツ", "spitz", "supittsu"),
    ("ブレッド&バター", "bread and butter", "bread butter"),
)


def _katakana_to_hiragana(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "\u30a1" <= c <= "\u30f6" else c for c in s)


def _hiragana_to_katakana(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "\u3041" <= c <= "\u3096" else c for c in s)


def kana_to_romaji(text: str) -> str:
    """Deterministic hiragana/katakana -> Hepburn romaji conversion (preserves dakuten/sokuon/chouon)."""
    hira = _katakana_to_hiragana(unicodedata.normalize("NFKC", text))
    out: list[str] = []
    i = 0
    n = len(hira)
    while i < n:
        ch = hira[i]
        if ch == "っ":
            # Sokuon doubles the next consonant
            nxt = hira[i + 1 : i + 3]
            rom = _HIRA_TO_ROMAJI.get(nxt) or _HIRA_TO_ROMAJI.get(hira[i + 1 : i + 2], "")
            if rom and rom[0].isalpha():
                out.append("t" if rom.startswith("ch") else rom[0])
            i += 1
            continue
        if ch == "ー":
            if out and out[-1] and out[-1][-1] in "aeiou":
                out.append(out[-1][-1])
            i += 1
            continue
        dig = hira[i : i + 2]
        if dig in _HIRA_TO_ROMAJI:
            out.append(_HIRA_TO_ROMAJI[dig])
            i += 2
            continue
        if ch in _HIRA_TO_ROMAJI:
            out.append(_HIRA_TO_ROMAJI[ch])
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def romaji_word_to_hiragana(word: str) -> str | None:
    """Parse a pure ASCII Japanese romaji word into hiragana iff the entire word is valid morae."""
    w = word.lower().strip()
    if not w or not w.isascii() or not w.isalpha() or len(w) < 3:
        return None
    out: list[str] = []
    i = 0
    n = len(w)
    vowels = "aeiou"
    while i < n:
        # Handle sokuon (doubled consonant like 'tt', 'pp', 'kk', 'ss', 'tch')
        if i + 2 <= n and w[i] == w[i + 1] and w[i] not in (vowels + "n"):
            out.append("っ")
            i += 1
            continue
        if i + 3 <= n and w[i : i + 3] == "tch":
            out.append("っ")
            i += 1
            continue
        matched = False
        for k in _ROMAJI_KEYS_BY_LEN:
            if w.startswith(k, i):
                # Avoid consuming 'n' before a vowel/y (should parse 'na'/'nya' instead)
                if k == "n" and i + 1 < n and (w[i + 1] in vowels or w[i + 1] == "y"):
                    continue
                out.append(_ROMAJI_TO_HIRA[k])
                i += len(k)
                matched = True
                break
        if not matched:
            return None
    # Require >= 3 kana morae to prevent short European names (e.g. 'roshi', 'sira') colliding on 2-char kana
    if len(out) < 3:
        return None
    return "".join(out)


def fold_latin_extra(s: str | None) -> str:
    """Fold Latin strokes/ligatures (`ø`, `ł`, `đ`, `ß`, `æ`, `œ`, etc.) while keeping kana intact."""
    if not s:
        return ""
    return str(s).translate(_LATIN_EXTRA_FOLD)


def norm_artist_nfkd(s: str | None) -> str:
    """Latin-ligature + diacritic folded `norm_artist` preserving Japanese kana dakuten."""
    return norm_artist(fold_latin_extra(s))


def norm_title_nfkd(s: str | None) -> str:
    """Latin-ligature + diacritic folded `norm_title` preserving Japanese kana dakuten."""
    return norm_title(fold_latin_extra(s))


def collapse_artist_key_safe(s: str | None) -> str:
    """Space/punctuation-collapsed artist key allowing >=3-char ASCII exact matches (e.g. `i am`/`iam`, `t n t`/`tnt`).

    Guards `<3`-char ASCII initials (`Jo`, `DJ`) and structural 3-char stopwords (`the`, `and`) to avoid false collisions.
    """
    na = norm_artist_nfkd(s)
    if not na:
        return ""
    collapsed = _COLLAPSE_NON_ALNUM_RE.sub("", na)
    if not collapsed:
        return ""
    if collapsed.isascii():
        if len(collapsed) < 3 or collapsed in _SHORT_COLLAPSE_STOPWORDS:
            return ""
    return collapsed


def _build_canonical_cjk_lookup() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    by_norm: dict[str, set[str]] = {}
    by_col: dict[str, set[str]] = {}
    for cluster in _CANONICAL_CJK_ROMAJI_CLUSTERS:
        norms = {norm_artist_nfkd(name) for name in cluster if name}
        norms.discard("")
        cols = {ck for nm in norms if (ck := collapse_artist_key_safe(nm))}
        for nm in norms:
            by_norm.setdefault(nm, set()).update(norms)
        for ck in cols:
            by_col.setdefault(ck, set()).update(norms)
    return by_norm, by_col


_CANONICAL_CJK_BY_NORM, _CANONICAL_CJK_BY_COL = _build_canonical_cjk_lookup()


def expand_cjk_romaji_aliases(
    raw_token: str | None,
    *,
    extra_alias_clusters: Sequence[Sequence[str]] | None = None,
) -> set[str]:
    """Generate bidirectional CJK/kana <-> romaji artist aliases offline.

    Supports:
      - Kana -> Hepburn romaji (plus long-vowel collapsed variants).
      - Pure-mora ASCII romaji -> hiragana & katakana.
      - Bidirectional lookup across canonical CJK/kanji <-> romaji clusters (e.g.
        `official髭男dism` <-> `official hige dandism`) and optional caller clusters.
    """
    out: set[str] = set()
    if not raw_token:
        return out
    raw_s = str(raw_token).strip()
    if not raw_s:
        return out
    na = norm_artist_nfkd(raw_s)
    if not na:
        return out
    col = collapse_artist_key_safe(na)

    # 1. Canonical bidirectional clusters (exact normalized + space-collapsed)
    if na in _CANONICAL_CJK_BY_NORM:
        out.update(_CANONICAL_CJK_BY_NORM[na])
    if col and col in _CANONICAL_CJK_BY_COL:
        out.update(_CANONICAL_CJK_BY_COL[col])

    # 2. Optional caller-supplied alias clusters (bidirectional)
    if extra_alias_clusters:
        for cluster in extra_alias_clusters:
            c_norms = {norm_artist_nfkd(x) for x in cluster if x}
            c_norms.discard("")
            c_cols = {ck for nm in c_norms if (ck := collapse_artist_key_safe(nm))}
            if na in c_norms or (col and col in c_cols):
                out.update(c_norms)

    # 3. Kana -> Romaji
    if _KANA_PRESENT_RE.search(raw_s):
        rom = norm_artist_nfkd(kana_to_romaji(raw_s))
        if rom:
            out.add(rom)
            # Long-vowel normalized romaji (e.g. ou->o, oo->o)
            rom_lv = re.sub(r"ou|oo", "o", rom)
            if rom_lv and rom_lv != rom:
                out.add(rom_lv)

    # 4. Romaji -> Hiragana / Katakana (only when every word parses cleanly into Japanese morae)
    if na.isascii():
        words = na.split()
        if 1 <= len(words) <= 4:
            hira_parts: list[str] = []
            all_ok = True
            for w in words:
                hp = romaji_word_to_hiragana(w)
                if hp is None:
                    all_ok = False
                    break
                hira_parts.append(hp)
            if all_ok and hira_parts:
                h_spaced = " ".join(hira_parts)
                h_joined = "".join(hira_parts)
                out.add(h_spaced)
                out.add(h_joined)
                out.add(_hiragana_to_katakana(h_spaced))
                out.add(_hiragana_to_katakana(h_joined))

    out.discard("")
    return out


def extract_all_artist_tokens(artist_raw: str | None, title_raw: str | None = None) -> set[str]:
    """Extract every normalized artist token across primary, collab, `feat.`/`(with ...)`, and remix credits."""
    tokens: set[str] = set()
    if artist_raw:
        na = norm_artist(artist_raw)
        if na:
            tokens.add(na)
        # Preserve `feat.` / `ft.` / `featuring` / `(with ...)` guests before `norm_artist` strips them
        folded_a = fold(artist_raw)
        for m in _TITLE_FEAT_RE.finditer(folded_a):
            chunk = (m.group(1) or m.group(2) or "").strip()
            if chunk:
                for tok in split_artists(chunk):
                    if tok:
                        tokens.add(tok)
        for tok in split_artists(artist_raw):
            if tok:
                tokens.add(tok)
    if title_raw:
        folded_t = fold(title_raw)
        for m in _TITLE_FEAT_RE.finditer(folded_t):
            chunk = (m.group(1) or m.group(2) or "").strip()
            if chunk:
                for tok in split_artists(chunk):
                    if tok:
                        tokens.add(tok)
        for m in _TITLE_REMIXER_RE.finditer(folded_t):
            chunk = (m.group(1) or "").strip()
            if chunk:
                for tok in split_artists(chunk):
                    if tok:
                        tokens.add(tok)
    return tokens


def extract_leakage_artist_tokens(
    artist_raw: str | None,
    title_raw: str | None = None,
    *,
    include_cjk_aliases: bool = True,
) -> set[str]:
    """Strict zero-leakage artist token extractor (collabs, backing-band leads, `feat.`, remixers, CJK/romaji)."""
    raw_chunks: list[str] = []

    def _collect_credit(text: str | None) -> None:
        if not text:
            return
        s = fold_latin_extra(text)
        raw_chunks.append(s)
        for tok in split_artists(s):
            if tok:
                raw_chunks.append(tok)
        folded = fold(s)
        if folded:
            m_lead = _BACKING_BAND_LEAD_RE.match(folded)
            if m_lead:
                lead = m_lead.group(1).strip()
                if lead:
                    raw_chunks.append(lead)
                    for sub in split_artists(lead):
                        if sub:
                            raw_chunks.append(sub)
        if folded and folded not in _PROTECTED_BANDS:
            for part in _LEAKAGE_COLLAB_SPLIT_RE.split(folded):
                p = part.strip()
                if not p or p == folded:
                    continue
                if p in _PROTECTED_BANDS or len(p) >= 3 or not p.isascii():
                    raw_chunks.append(p)
            # Wave-7 triage #16 (real leakage-gate weakness): separator-prefixed
            # variants of blocked artists (e.g. "X-Coast" vs blocked "coast") must not
            # evade the zero-leakage gate. fold() preserves dashes/underscores/slashes
            # (norm_artist maps them to spaces, which is why the plain token path
            # missed them), so split the folded form on those separators and emit each
            # part as a candidate token. Guard is >=4 chars (not the collab-split >=3):
            # 3-char separator parts cause mass over-blocking on legitimate hyphenated
            # artist names whose short segments collide with common blocked words
            # (e.g. "KRS-One" -> "one", "Hi-Tek" -> "tek", "F-MAN" -> "man" -- 67
            # wave4 tracks false-positive blocked at >=3). The #16 intent (catch
            # "X-Coast" when "coast" is blocked) is preserved: "coast" is 5 chars.
            # Whitespace splitting is deliberately NOT done: it would emit every word
            # of every multi-word artist name as a match candidate (much larger
            # over-blocking surface) -- follow-up decision.
            for part in re.split(r"[-_/]+", folded):
                p = part.strip()
                if not p or p == folded:
                    continue
                if p in _PROTECTED_BANDS or len(p) >= 4 or not p.isascii():
                    raw_chunks.append(p)

    if artist_raw:
        _collect_credit(artist_raw)
        folded_a = fold(fold_latin_extra(artist_raw))
        for m in _TITLE_FEAT_RE.finditer(folded_a):
            chunk = (m.group(1) or m.group(2) or "").strip()
            if chunk:
                _collect_credit(chunk)

    if title_raw:
        folded_t = fold(fold_latin_extra(title_raw))
        for m in _TITLE_FEAT_RE.finditer(folded_t):
            chunk = (m.group(1) or m.group(2) or "").strip()
            if chunk:
                _collect_credit(chunk)
        for m in _TITLE_REMIXER_RE.finditer(folded_t):
            chunk = (m.group(1) or "").strip()
            if chunk:
                _collect_credit(chunk)

    tokens: set[str] = set()
    for ch in raw_chunks:
        for fn in (norm_artist, norm_artist_nfkd):
            v = fn(ch)
            if v:
                tokens.add(v)
        if include_cjk_aliases:
            tokens.update(expand_cjk_romaji_aliases(ch))
    tokens.discard("")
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
