"""optional slskd peer-neighbor discovery source.

finds soulseek peers sharing multiple obscure tracks from the user's top-played list, browses those
peers' shared folders via slskd's REST API, and samples unheard candidate tracks (strictly deduped
against local library + YTM + Last.fm history). works out of the box for any user with slskd enabled."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import PurePath

import httpx

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.previews import HeardIndex, Http, _deezer_track, _itunes_track
from eigenrhythm.harvest.slskd_client import SlskdClient
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)

AUDIO_EXT = {"flac", "wav", "aiff", "ape", "wv", "alac", "mp3", "opus", "ogg", "m4a"}
# Explicit track-number prefixes with delimiter ("01. ", "01_ ", "01 - ") vs bare leading number ("01 Track")
_TRACK_NUM_DELIM_RE = re.compile(r"^\s*\d{1,3}(?:\s*[._-]\s+|\s*[._]\s*)")
_TRACK_NUM_BARE_RE = re.compile(r"^\s*\d{1,2}\s+")


def parse_shared_path(directory: str, filename: str) -> tuple[str, str, str] | None:
    """best-effort (artist, title, album) parser for Soulseek shared directory paths."""
    full = f"{directory}/{filename}".replace("\\", "/")
    p = PurePath(full)
    ext = p.suffix.lstrip(".").lower()
    if ext not in AUDIO_EXT:
        return None
    raw_stem = p.stem.strip()
    if not raw_stem:
        return None
    # Strip explicit delimited track numbers ("01. Foo", "01 - Artist - Title"),
    # but NEVER strip leading numeric band names like "100 Gecs - money machine".
    if " - " in raw_stem:
        segs = raw_stem.split(" - ")
        if len(segs) >= 3 and re.fullmatch(r"\d{1,3}", segs[0].strip()):
            stem = " - ".join(segs[1:]).strip()
        else:
            stem = _TRACK_NUM_DELIM_RE.sub("", raw_stem).strip()
    else:
        stem = _TRACK_NUM_DELIM_RE.sub("", raw_stem).strip()
        if stem == raw_stem:
            stem = _TRACK_NUM_BARE_RE.sub("", raw_stem).strip()
    if not stem:
        return None
    parts = [x.strip() for x in p.parts[:-1] if x.strip() and x not in ("/", "@@", "music", "Music", "Downloads")]
    album = parts[-1] if parts else ""
    artist = ""
    title = stem
    # "Artist - Title" in filename is the most reliable
    if " - " in stem:
        a, t = stem.split(" - ", 1)
        if a.strip() and t.strip():
            artist, title = a.strip(), t.strip()
    elif len(parts) >= 2:
        # .../Artist/Album/01 Track.flac
        artist = parts[-2]
    elif len(parts) == 1 and " - " in parts[0]:
        artist, album = [x.strip() for x in parts[0].split(" - ", 1)]
    if not artist or not title or len(artist) < 2 or len(title) < 2:
        return None
    return artist, title, album


def seed_obscure_tracks(con, limit: int = 15) -> list[tuple[str, str]]:
    """pick top-played tracks from library.db, preferring distinct artists for broad peer matching."""
    rows = con.execute(
        "SELECT t.artist, t.title, COALESCE(ts.play_count, 0) + COALESCE(q.play_count, 0) AS plays "
        "FROM tracks t LEFT JOIN track_stats ts ON ts.track_id=t.id "
        "LEFT JOIN quodlibet_tracks q ON q.track_id=t.id "
        "WHERE t.norm_artist != '' AND t.norm_title != '' AND plays > 0 "
        "ORDER BY plays DESC, t.id ASC"
    ).fetchall()
    out: list[tuple[str, str]] = []
    seen_art: set[str] = set()
    for r in rows:
        na = norm_artist(r["artist"])
        if na in seen_art:
            continue
        seen_art.add(na)
        out.append((r["artist"], r["title"]))
        if len(out) >= limit:
            break
    return out


def discover_peer_neighbors(client: SlskdClient, seeds: list[tuple[str, str]], min_shared: int = 2,
                            max_peers: int = 8, wait_s: float = 12.0, poll_s: float = 0.5) -> list[tuple[str, int]]:
    """search slskd for each seed track and return peers sharing >= min_shared seeds."""
    peer_hits: Counter[str] = Counter()
    for artist, title in seeds:
        try:
            cands = client.search(f"{artist} {title}", wait_s=wait_s, poll_s=poll_s)
        except Exception as e:  # noqa: BLE001
            log.warning("slskd search failed for %s - %s: %s", artist, title, e)
            continue
        for user in {c.username for c in cands if c.username}:
            peer_hits[user] += 1
    return [(u, c) for u, c in peer_hits.most_common(max_peers) if c >= min_shared]


def sample_peer_tracks(client: SlskdClient, username: str, heard: HeardIndex,
                       per_peer: int = 25, max_per_artist: int = 2) -> list[dict]:
    """browse one peer's shared directories and extract unheard (artist, title, album) tuples."""
    try:
        tree = client.browse_user(username)
    except Exception as e:  # noqa: BLE001
        log.warning("slskd browse failed for %s: %s", username, e)
        return []
    dirs = tree.get("directories", []) if isinstance(tree, dict) else []
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    per_art: Counter[str] = Counter()
    for d in dirs:
        dname = d.get("name", "")
        for f in d.get("files", []):
            parsed = parse_shared_path(dname, f.get("filename", ""))
            if not parsed:
                continue
            artist, title, album = parsed
            na, nt = norm_artist(artist), norm_title(title)
            if not na or not nt or (na, nt) in seen:
                continue
            if heard.heard(artist, title):
                continue
            if per_art[na] >= max_per_artist:
                continue
            seen.add((na, nt))
            per_art[na] += 1
            bucket = "deep_cut" if na in heard.heard_artists else "outside"
            out.append({
                "artist": artist,
                "title": title,
                "album": album,
                "bucket": bucket,
                "query": f"slskd-peer:{username}",
                "peer": username,
            })
            if len(out) >= per_peer:
                return out
    return out


def resolve_preview(http: Http, cfg: Config, artist: str, title: str, bucket: str, query: str) -> dict | None:
    """resolve an (artist, title) pair to a playable preview via Deezer or iTunes."""
    from rapidfuzz import fuzz
    base = cfg.get("harvest.deezer_base")
    na, nt = norm_artist(artist), norm_title(title)
    res = http.json(f"{base}/search/track", q=f'artist:"{artist}" track:"{title}"', limit=5).get("data", [])
    for t in res:
        if fuzz.ratio(norm_artist((t.get("artist") or {}).get("name")), na) >= 85 and fuzz.ratio(norm_title(t.get("title")), nt) >= 85:
            c = _deezer_track(t, bucket, query)
            if c:
                return c
    it = http.json(f"{cfg.get('harvest.itunes_base')}/search", term=f"{artist} {title}", entity="song", limit=5)
    for t in it.get("results", []):
        if fuzz.ratio(norm_artist(t.get("artistName")), na) >= 85 and fuzz.ratio(norm_title(t.get("trackName")), nt) >= 85:
            c = _itunes_track(t, bucket, query)
            if c:
                return c
    return None


def harvest_slskd_neighbors(cfg: Config, client: SlskdClient | None = None,
                            http: Http | None = None, resolve_previews: bool = True,
                            transport: httpx.BaseTransport | None = None) -> list[dict]:
    """discover unheard candidates from Soulseek taste-neighbor peers."""
    client = client or SlskdClient.from_config(cfg, transport=transport)
    if not client.available():
        log.info("slskd not reachable at %s; skipping peer-neighbor harvest", cfg.get("slskd.url"))
        return []
    con = connect(cfg.path("paths.db"))
    heard = HeardIndex(con)
    seeds = seed_obscure_tracks(con, limit=int(cfg.get("harvest.slskd_seed_tracks", 12)))
    con.close()
    if not seeds:
        return []
    peers = discover_peer_neighbors(
        client, seeds,
        min_shared=int(cfg.get("harvest.slskd_min_shared", 2)),
        max_peers=int(cfg.get("harvest.slskd_max_peers", 6)),
        wait_s=float(cfg.get("harvest.slskd_wait_seconds", 12.0)),
    )
    if not peers:
        return []
    http = http or Http(cfg.get("harvest.user_agent", "music-discovery/0.2 (+https://github.com/)"))
    out: list[dict] = []
    for username, hits in peers:
        log.info("slskd neighbor %s (shared %d seeds)", username, hits)
        raw_tracks = sample_peer_tracks(client, username, heard,
                                        per_peer=int(cfg.get("harvest.slskd_per_peer", 20)))
        for item in raw_tracks:
            if resolve_previews:
                c = resolve_preview(http, cfg, item["artist"], item["title"], item["bucket"], item["query"])
                if c:
                    out.append(c)
            else:
                out.append({
                    "source": "slskd_peer",
                    "source_id": f"{username}:{norm_artist(item['artist'])}:{norm_title(item['title'])}",
                    "bucket": item["bucket"],
                    "query": item["query"],
                    "artist": item["artist"],
                    "title": item["title"],
                    "album": item["album"],
                    "duration": None,
                    "link": None,
                    "preview_url": None,
                    "rank": 0,
                })
    return out
