"""Wide-genre taxonomy mapper & MusicBrainz artist tag/genre dump streamer.

Maps community MusicBrainz artist genres/tags (and Deezer/iTunes genre fallbacks) into 6
balanced macro-genres spanning genuinely wide musical territory (NOT electronic-skewed):
  1. indie_shoegaze_postpunk
  2. hiphop_rap
  3. metal_punk_hardcore
  4. electronic_idm_dnb
  5. jazz_ambient_exp
  6. folk_psych_world
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

from eigenrhythm.bench.underground_1k import MACRO_GENRES
from eigenrhythm.textnorm import norm_artist

log = logging.getLogger(__name__)

MB_JSON_DUMP_BASE = "https://data.metabrainz.org/pub/musicbrainz/data/json-dumps/"

# Explicit mainstream/mega-pop denylist (normalized) as a belt-and-suspenders safeguard
# on top of strict 15-day LB listener ceiling (<= 250) and Deezer fan ceiling (< 100,000).
MAINSTREAM_DENYLIST: frozenset[str] = frozenset(
    {
        "taylor swift",
        "radiohead",
        "kanye west",
        "ye",
        "daft punk",
        "metallica",
        "kendrick lamar",
        "the beatles",
        "pink floyd",
        "nirvana",
        "arctic monkeys",
        "drake",
        "the weeknd",
        "billie eilish",
        "lana del rey",
        "frank ocean",
        "tyler the creator",
        "aphex twin",
        "queen",
        "david bowie",
        "michael jackson",
        "beyonce",
        "rihanna",
        "eminem",
        "coldplay",
        "fleetwood mac",
        "miles davis",
        "john coltrane",
        "bjork",
        "charli xcx",
        "dua lipa",
        "bad bunny",
        "ed sheeran",
        "ariana grande",
        "lady gaga",
        "travis scott",
        "playboi carti",
        "sza",
        "deftones",
        "tool",
        "system of a down",
        "black sabbath",
        "iron maiden",
        "slayer",
        "megadeth",
        "led zeppelin",
        "rolling stones",
        "the rolling stones",
        "bob dylan",
        "gorillaz",
        "tame impala",
        "the smiths",
        "the cure",
        "joy division",
        "talking heads",
        "my bloody valentine",
        "pixies",
        "sonic youth",
        "nine inch nails",
        "boards of canada",
        "burial",
        "mf doom",
        "outkast",
        "nas",
        "jay z",
        "j dilla",
        "nujabes",
        "porter robinson",
        "skrillex",
        "deadmau5",
        "calvin harris",
        "linkin park",
        "green day",
        "blink 182",
        "my chemical romance",
        "paramore",
        "fall out boy",
        "slipknot",
        "korn",
        "rammstein",
        "sabaton",
    }
)

# Priority-ordered keyword rules per macro-genre.
# Each entry is (compiled_regex, weight). Higher total vote-weighted score wins.
_GENRE_PATTERNS: dict[str, list[tuple[re.Pattern[str], float]]] = {
    "indie_shoegaze_postpunk": [
        (re.compile(r"\b(shoegaze|nu-?gaze|dream\s*pop|slowcore|sadcore|noise\s*pop|twee\s*pop)\b"), 3.0),
        (re.compile(r"\b(post-?punk|coldwave|darkwave|gothic\s*rock|goth\s*rock|new\s*wave|no\s*wave)\b"), 3.0),
        (re.compile(r"\b(indie\s*rock|indie\s*pop|math\s*rock|midwest\s*emo|emo\b|post-?rock|slacker\s*rock)\b"), 2.6),
        (re.compile(r"\b(garage\s*rock|lo-?fi\s*indie|britpop|jangle\s*pop|chamber\s*pop|art\s*rock|noise\s*rock)\b"), 2.3),
        (re.compile(r"\b(alternative\s*rock|alt-?rock|indie|grunge|college\s*rock|krautpop|baggy)\b"), 1.6),
    ],
    "hiphop_rap": [
        (re.compile(r"\b(hip[\s-]*hop|rap\b|boom[\s-]*bap|underground\s*hip[\s-]*hop|abstract\s*hip[\s-]*hop)\b"), 3.0),
        (re.compile(r"\b(cloud\s*rap|trap\b|drill\b|grime\b|phonk|memphis\s*rap|horrorcore|gangsta\s*rap)\b"), 2.8),
        (re.compile(r"\b(jazz\s*rap|experimental\s*hip[\s-]*hop|conscious\s*hip[\s-]*hop|plugg|rage\s*rap)\b"), 2.8),
        (re.compile(r"\b(instrumental\s*hip[\s-]*hop|turntablism|beat\s*scene|lo-?fi\s*hip[\s-]*hop)\b"), 2.5),
        (re.compile(r"\b(neo-?soul|contemporary\s*r&b|alternative\s*r&b|r&b|rhythm\s*and\s*blues)\b"), 1.7),
    ],
    "metal_punk_hardcore": [
        (re.compile(r"\b(black\s*metal|death\s*metal|doom\s*metal|sludge\s*metal|thrash\s*metal|stoner\s*metal)\b"), 3.2),
        (re.compile(r"\b(grindcore|powerviolence|crust\s*punk|d-?beat|hardcore\s*punk|post-?hardcore|screamo|skramz)\b"), 3.2),
        (re.compile(r"\b(metalcore|deathcore|mathcore|post-?metal|progressive\s*metal|prog\s*metal|heavy\s*metal)\b"), 2.9),
        (re.compile(r"\b(power\s*metal|folk\s*metal|melodic\s*death|funeral\s*doom|blackgaze|dsbm|war\s*metal)\b"), 2.9),
        (re.compile(r"\b(punk\s*rock|punk\b|anarcho-?punk|skate\s*punk|pop\s*punk|street\s*punk|oi!|crossover\s*thrash)\b"), 2.4),
        (re.compile(r"\b(metal\b|hardcore\b)\b"), 1.8),
    ],
    "electronic_idm_dnb": [
        (re.compile(r"\b(breakcore|idm\b|drum\s*and\s*bass|drum\s*&\s*bass|dnb\b|jungle\b|j-?core|gabber)\b"), 3.2),
        (re.compile(r"\b(happy\s*hardcore|uk\s*hardcore|speedcore|footwork|juke\b|dubstep|uk\s*garage|2-?step)\b"), 3.0),
        (re.compile(r"\b(techno|acid\s*house|deep\s*house|microhouse|tech\s*house|electro\b|electroclash|ebm\b)\b"), 2.7),
        (re.compile(r"\b(synthwave|darksynth|vaporwave|hyperpop|glitch\b|chiptune|bitpop|wonky|bass\s*music)\b"), 2.6),
        (re.compile(r"\b(trance|psytrance|goa\s*trance|downtempo|trip-?hop|big\s*beat|house\b|edm\b|electronic|electronica)\b"), 2.0),
    ],
    "jazz_ambient_exp": [
        (re.compile(r"\b(free\s*jazz|avant-?garde\s*jazz|spiritual\s*jazz|hard\s*bop|bebop|jazz\s*fusion|nu\s*jazz|modal\s*jazz)\b"), 3.2),
        (re.compile(r"\b(ambient|dark\s*ambient|drone\b|lowercase|field\s*recordings|sound\s*collage|musique\s*concrete)\b"), 3.0),
        (re.compile(r"\b(electroacoustic|harsh\s*noise|power\s*electronics|noise\b|industrial\b|avant-?garde)\b"), 2.7),
        (re.compile(r"\b(modern\s*classical|contemporary\s*classical|neoclassical|minimalism|chamber\s*music)\b"), 2.5),
        (re.compile(r"\b(jazz\b|experimental|improvisation|free\s*improv|new\s*age)\b"), 2.0),
    ],
    "folk_psych_world": [
        (re.compile(r"\b(psychedelic\s*folk|freak\s*folk|neofolk|dark\s*folk|indie\s*folk|chamber\s*folk|acid\s*folk)\b"), 3.2),
        (re.compile(r"\b(psychedelic\s*rock|psych\s*rock|krautrock|space\s*rock|stoner\s*rock|acid\s*rock)\b"), 2.9),
        (re.compile(r"\b(afrobeat|highlife|ethio-?jazz|desert\s*blues|tuareg|anatolian\s*rock|zamrock|bossa\s*nova|mpb\b)\b"), 3.1),
        (re.compile(r"\b(cumbia|flamenco|fado|reggae|roots\s*reggae|dub\b|ska\b|rocksteady|dancehall|salsa|tango|gamelan)\b"), 2.8),
        (re.compile(r"\b(bluegrass|alt-?country|americana|outlaw\s*country|traditional\s*folk|celtic|nordic\s*folk|folk\s*rock)\b"), 2.6),
        (re.compile(r"\b(folk\b|world\b|psychedelic|country\b|singer-?songwriter|shibuya-?kei|city\s*pop|bossanova)\b"), 1.9),
    ],
}

# Fallback mapping from Deezer / iTunes genre strings to our 6 macro-genres
_API_GENRE_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(hip[\s-]*hop|rap|r&b|soul|grime)\b", re.IGNORECASE), "hiphop_rap"),
    (re.compile(r"\b(metal|punk|hardcore|heavy)\b", re.IGNORECASE), "metal_punk_hardcore"),
    (re.compile(r"\b(electro|electronic|dance|techno|house|trance|dubstep|drum\s*&\s*bass|idm)\b", re.IGNORECASE), "electronic_idm_dnb"),
    (re.compile(r"\b(jazz|ambient|classical|experimental|new\s*age|avant|instrumental)\b", re.IGNORECASE), "jazz_ambient_exp"),
    (re.compile(r"\b(folk|country|world|reggae|latin|african|brazilian|blues|singer/songwriter|psychedelic|americana)\b", re.IGNORECASE), "folk_psych_world"),
    (re.compile(r"\b(indie|alternative|rock|shoegaze|post-?punk|emo|grunge)\b", re.IGNORECASE), "indie_shoegaze_postpunk"),
]


def classify_tags_to_macro_genre(weighted_tags: list[tuple[str, float]]) -> str | None:
    """Map weighted `(tag_name, count)` pairs to one of the 6 canonical macro-genres."""
    if not weighted_tags:
        return None
    scores: dict[str, float] = {g: 0.0 for g in MACRO_GENRES}
    for raw_tag, cnt in weighted_tags:
        t = str(raw_tag or "").strip().lower()
        if not t or cnt <= 0:
            continue
        w_cnt = min(float(cnt), 25.0)
        for genre, rules in _GENRE_PATTERNS.items():
            best_w = 0.0
            for rx, wt in rules:
                if rx.search(t):
                    best_w = max(best_w, wt)
            if best_w > 0.0:
                scores[genre] += best_w * w_cnt
    best_g, best_s = max(scores.items(), key=lambda kv: kv[1])
    return best_g if best_s > 0.0 else None


def classify_api_genre_string(genre_name: str | None) -> str | None:
    """Fallback mapper for Deezer / iTunes genre strings."""
    if not genre_name:
        return None
    s = str(genre_name).strip()
    if not s:
        return None
    for rx, mg in _API_GENRE_MAP:
        if rx.search(s):
            return mg
    return None


def discover_latest_mb_artist_dump_url() -> str:
    """Return URL of the latest MusicBrainz `artist.tar.xz` JSON dump."""
    html = urllib.request.urlopen(MB_JSON_DUMP_BASE, timeout=30).read().decode("utf-8", errors="replace")
    dirs = sorted(set(re.findall(r'href="(\d{8}-\d{6}/)"', html)))
    if not dirs:
        raise RuntimeError(f"No MusicBrainz JSON dump directories found at {MB_JSON_DUMP_BASE}")
    for d in reversed(dirs[-5:]):
        sub = urllib.request.urlopen(MB_JSON_DUMP_BASE + d, timeout=20).read().decode("utf-8", errors="replace")
        if "artist.tar.xz" in sub:
            return MB_JSON_DUMP_BASE + d + "artist.tar.xz"
    raise RuntimeError("No artist.tar.xz found in recent MusicBrainz JSON dumps")


def build_mb_artist_genre_index(
    out_path: Path,
    *,
    target_norm_artists: set[str] | None = None,
) -> dict[str, dict]:
    """Stream MusicBrainz `artist.tar.xz` once and extract macro-genre + top tags for artists.

    If `target_norm_artists` is provided, stores only artists matching that set (keeps the JSON
    compact at a few MB). Resumes cleanly if `out_path` already exists.
    """
    if out_path.exists() and out_path.stat().st_size > 1000:
        log.info("reusing existing MusicBrainz artist genre index: %s", out_path)
        return json.loads(out_path.read_text())

    url = discover_latest_mb_artist_dump_url()
    log.info("streaming MusicBrainz artist dump for genre tags: %s", url)
    t0 = time.time()

    p_curl = subprocess.Popen(
        ["curl", "-sSL", "--retry", "3", "--connect-timeout", "30", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    p_tar = subprocess.Popen(
        ["tar", "-xJO", "mbdump/artist"],
        stdin=p_curl.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=1024 * 1024,
    )
    assert p_curl.stdout is not None and p_tar.stdout is not None
    p_curl.stdout.close()

    # Keep highest-vote entry per norm_artist when homonymous artists exist
    best_by_artist: dict[str, tuple[float, dict]] = {}
    n_seen = 0
    n_tagged = 0
    n_matched = 0
    genre_counts: Counter[str] = Counter()
    loads = json.loads

    try:
        for line in p_tar.stdout:
            if not line or line[0] != 123:
                continue
            n_seen += 1
            if n_seen % 500_000 == 0:
                log.info(
                    "  MB artist dump: %d scanned, %d tagged, %d matched (%.1fs)",
                    n_seen, n_tagged, n_matched, time.time() - t0,
                )
            # Fast pre-check before JSON parse if neither tags nor genres are non-empty
            if b'"genres":[]' in line and b'"tags":[]' in line:
                continue
            try:
                obj = loads(line)
            except ValueError:
                continue
            raw_name = obj.get("name")
            if not raw_name:
                continue
            na = norm_artist(raw_name)
            if not na:
                continue
            if target_norm_artists is not None and na not in target_norm_artists:
                continue

            genres_list = obj.get("genres") or []
            tags_list = obj.get("tags") or []
            weighted: list[tuple[str, float]] = []
            for g in genres_list:
                cnt = float(g.get("count") or 0)
                if cnt > 0 and g.get("name"):
                    weighted.append((str(g["name"]), cnt * 1.35))
            for t in tags_list:
                cnt = float(t.get("count") or 0)
                if cnt > 0 and t.get("name"):
                    weighted.append((str(t["name"]), cnt))
            if not weighted:
                continue
            n_tagged += 1
            mg = classify_tags_to_macro_genre(weighted)
            if not mg:
                continue
            tot_votes = sum(c for _, c in weighted)
            top_tags = [k for k, _ in sorted(weighted, key=lambda kv: -kv[1])[:5]]
            prev = best_by_artist.get(na)
            if prev is None or tot_votes > prev[0]:
                if prev is None:
                    n_matched += 1
                best_by_artist[na] = (
                    tot_votes,
                    {
                        "macro_genre": mg,
                        "mbid": (obj.get("id") or "").lower(),
                        "top_tags": top_tags,
                        "votes": round(tot_votes, 1),
                    },
                )
    finally:
        p_tar.stdout.close()
        for p in (p_tar, p_curl):
            try:
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                p.kill()

    out = {na: info for na, (_, info) in best_by_artist.items()}
    for info in out.values():
        genre_counts[info["macro_genre"]] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(out_path)
    log.info(
        "MB artist genre index built in %.1fs: %d scanned -> %d classified artists | genres=%s",
        time.time() - t0, n_seen, len(out), dict(genre_counts),
    )
    return out
