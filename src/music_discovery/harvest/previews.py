"""stage-1 candidate harvester: real, unheard 30 s previews from public preview APIs.

two buckets:
  deep_cut  unheard tracks by artists already in the local library (not on disk, never played on YTM)
  outside   tracks from outside-j-core electronic scenes (neurofunk, melodic frenchcore, acid trance,
            complextro, uk hardcore, breakcore, idm) by artists that are NOT in the library

sources: deezer public api (/search/artist, /artist/{id}/top, /search/playlist, /playlist/{id}/tracks)
with itunes search as a fallback for artists deezer does not carry. bandcamp has no public preview api;
its embeds are not scraped here (see docs/ARCHITECTURE.md)."""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from rapidfuzz import fuzz

from music_discovery.config import Config
from music_discovery.db import connect
from music_discovery.textnorm import norm_artist, norm_title, split_artists

log = logging.getLogger(__name__)


class Http:
    """rate-limited json client, safe to share between threads (deezer allows 50 requests / 5 s)."""

    def __init__(self, user_agent: str, min_interval: float = 0.12, transport: httpx.BaseTransport | None = None):
        import threading
        self.c = httpx.Client(timeout=30, headers={"User-Agent": user_agent}, follow_redirects=True,
                              transport=transport)
        self.min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()

    def _wait(self):
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last + self.min_interval)
            self._last = slot
        if slot > now:
            time.sleep(slot - now)

    def json(self, url: str, **params) -> dict:
        for attempt in range(5):
            self._wait()
            try:
                r = self.c.get(url, params=params)
            except httpx.HTTPError as e:
                log.warning("http error %s: %s", url, e)
                time.sleep(1 + attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            data = r.json() if r.content else {}
            if isinstance(data, dict) and isinstance(data.get("error"), dict) and data["error"].get("code") == 4:
                time.sleep(2 ** attempt)  # deezer quota
                continue
            return data
        return {}


class HeardIndex:
    """everything the user already has or has played: local files + full youtube history."""

    def __init__(self, con):
        self.pairs: set[tuple[str, str]] = set()
        self.by_artist: dict[str, list[str]] = {}
        rows = con.execute("SELECT artist, album_artist, title FROM tracks").fetchall()
        for r in rows:
            for a in {norm_artist(r["artist"]), norm_artist(r["album_artist"]), *split_artists(r["artist"])}:
                self._add(a, norm_title(r["title"]))
        for r in con.execute("SELECT norm_artist, norm_title, title FROM ytm_plays WHERE is_music > 0"):
            self._add(r["norm_artist"], r["norm_title"])
            self._add("", norm_title(r["title"]))
        self.library_artists = {norm_artist(r["artist"]) for r in rows} | {
            a for r in rows for a in split_artists(r["artist"])}
        self.library_artists.discard("")

    def _add(self, a: str, t: str) -> None:
        if not t:
            return
        self.pairs.add((a, t))
        self.by_artist.setdefault(a, []).append(t)

    def heard(self, artist: str, title: str) -> bool:
        t = norm_title(title)
        arts = split_artists(artist) or [norm_artist(artist)]
        for a in arts:
            if (a, t) in self.pairs:
                return True
            for known in self.by_artist.get(a, []):
                if fuzz.ratio(known, t) >= 90:
                    return True
        return ("", t) in self.pairs and len(t) > 12  # long exact title seen in yt history


def _deezer_track(t: dict, bucket: str, query: str) -> dict | None:
    if not t.get("preview") or not t.get("readable", True):
        return None
    return {"source": "deezer", "source_id": str(t["id"]), "bucket": bucket, "query": query,
            "artist": t["artist"]["name"], "title": t.get("title"), "album": (t.get("album") or {}).get("title"),
            "duration": t.get("duration"), "link": t.get("link"), "preview_url": t["preview"],
            "rank": t.get("rank", 0)}


def _itunes_track(t: dict, bucket: str, query: str) -> dict | None:
    if not t.get("previewUrl"):
        return None
    return {"source": "itunes", "source_id": str(t["trackId"]), "bucket": bucket, "query": query,
            "artist": t.get("artistName"), "title": t.get("trackName"), "album": t.get("collectionName"),
            "duration": (t.get("trackTimeMillis") or 0) / 1000, "link": t.get("trackViewUrl"),
            "preview_url": t["previewUrl"], "rank": 0}


def library_artists_ranked(con, n: int) -> list[str]:
    """artists ranked by matched listening (plays), then by library presence. returns display names."""
    rows = con.execute(
        "SELECT t.artist AS a, t.norm_artist AS na, COUNT(DISTINCT t.id) AS n_tracks, "
        "COALESCE(SUM(s.play_count), 0) AS plays FROM tracks t LEFT JOIN track_stats s ON s.track_id=t.id "
        "WHERE t.norm_artist != '' GROUP BY t.norm_artist ORDER BY plays DESC, n_tracks DESC").fetchall()
    out, seen = [], set()
    for r in rows:
        name = r["a"]
        # collaborations: use the first credited artist
        primary = split_artists(name)[0] if split_artists(name) else r["na"]
        if primary in seen or len(primary) < 2:
            continue
        seen.add(primary)
        out.append(re.split(r"\s*(?:,|&|\bfeat\.?|\bft\.?|\bx\b|\bvs\.?)\s*", name, maxsplit=1, flags=re.I)[0].strip())
        if len(out) >= n:
            break
    return out


def harvest_deep_cuts(http: Http, cfg: Config, heard: HeardIndex, artists: list[str]) -> list[dict]:
    base = cfg.get("harvest.deezer_base")
    per = int(cfg.get("harvest.deep_cuts_per_artist", 4))
    out: list[dict] = []
    for name in artists:
        picked: list[dict] = []
        res = http.json(f"{base}/search/artist", q=name, limit=5).get("data", [])
        best = max(res, key=lambda a: fuzz.ratio(norm_artist(a["name"]), norm_artist(name)), default=None)
        if best and fuzz.ratio(norm_artist(best["name"]), norm_artist(name)) >= 90:
            top = http.json(f"{base}/artist/{best['id']}/top", limit=60).get("data", [])
            pool = [c for t in top if (c := _deezer_track(t, "deep_cut", name))]
            # also walk albums for real deep cuts beyond the popular top list
            if len(pool) < 25:
                for alb in http.json(f"{base}/artist/{best['id']}/albums", limit=12).get("data", [])[:6]:
                    for t in http.json(f"{base}/album/{alb['id']}/tracks", limit=50).get("data", []):
                        t.setdefault("album", {"title": alb.get("title")})
                        if t.get("artist", {}).get("id") == best["id"] and (c := _deezer_track(t, "deep_cut", name)):
                            pool.append(c)
        else:
            res = http.json(f"{cfg.get('harvest.itunes_base')}/search", term=name, entity="song", limit=50)
            pool = [c for t in res.get("results", [])
                    if fuzz.ratio(norm_artist(t.get("artistName")), norm_artist(name)) >= 90
                    and (c := _itunes_track(t, "deep_cut", name))]
        seen_titles = set()
        # least popular first: deep cuts, not the hits
        for c in sorted(pool, key=lambda c: c["rank"]):
            nt = norm_title(c["title"])
            if nt in seen_titles or heard.heard(c["artist"], c["title"]):
                continue
            seen_titles.add(nt)
            picked.append(c)
            if len(picked) >= per:
                break
        log.info("deep cuts %-30s pool=%3d picked=%d", name[:30], len(pool), len(picked))
        out += picked
    return out


def harvest_outside(http: Http, cfg: Config, heard: HeardIndex) -> list[dict]:
    base = cfg.get("harvest.deezer_base")
    per = int(cfg.get("harvest.outside_per_genre", 22))
    out: list[dict] = []
    for genre in cfg.get("harvest.outside_genres", []):
        pls = http.json(f"{base}/search/playlist", q=genre, limit=8).get("data", [])
        pool: list[dict] = []
        for pl in pls[:4]:
            for t in http.json(f"{base}/playlist/{pl['id']}/tracks", limit=100).get("data", []):
                if c := _deezer_track(t, "outside", genre):
                    pool.append(c)
        picked, artists_used = [], {}
        # round-robin-ish: at most 2 tracks per artist per genre for variety
        for c in pool:
            arts = split_artists(c["artist"]) or [norm_artist(c["artist"])]
            if any(a in heard.library_artists for a in arts) or heard.heard(c["artist"], c["title"]):
                continue
            a0 = arts[0]
            if artists_used.get(a0, 0) >= 2:
                continue
            artists_used[a0] = artists_used.get(a0, 0) + 1
            picked.append(c)
            if len(picked) >= per:
                break
        log.info("outside %-20s playlists=%d pool=%d picked=%d", genre, len(pls), len(pool), len(picked))
        out += picked
    return out


def download_preview(client: httpx.Client, url: str, dest: Path) -> bool:
    """download a preview; backs off on 429 (deezer's cdn rate-limits bursts). 403 = signed url expired."""
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    for attempt in range(4):
        try:
            r = client.get(url)
        except httpx.HTTPError:
            time.sleep(1 + attempt)
            continue
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        if r.status_code != 200 or len(r.content) < 10_000:
            return False
        dest.write_bytes(r.content)
        return True
    return False


def harvest(cfg: Config, download: bool = True, transport: httpx.BaseTransport | None = None) -> dict:
    con = connect(cfg.path("paths.db"))
    http = Http(cfg.get("harvest.user_agent"), transport=transport)
    heard = HeardIndex(con)
    artists = library_artists_ranked(con, int(cfg.get("harvest.deep_cut_artists", 60)))
    cands = harvest_deep_cuts(http, cfg, heard, artists) + harvest_outside(http, cfg, heard)
    # global dedup across buckets
    seen, uniq = set(), []
    for c in cands:
        key = (norm_artist(c["artist"]), norm_title(c["title"]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    now = time.time()
    for c in uniq:
        con.execute(
            "INSERT INTO candidates (source, source_id, bucket, query, artist, title, album, duration, link, "
            "preview_url, norm_artist, norm_title, harvested_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(source, source_id) DO UPDATE SET preview_url=excluded.preview_url",
            (c["source"], c["source_id"], c["bucket"], c["query"], c["artist"], c["title"], c["album"],
             c["duration"], c["link"], c["preview_url"], norm_artist(c["artist"]), norm_title(c["title"]), now))
    con.commit()
    n_dl = 0
    if download:
        pdir = cfg.path("paths.previews_dir")
        pdir.mkdir(parents=True, exist_ok=True)
        rows = con.execute("SELECT id, source, preview_url FROM candidates WHERE preview_path IS NULL").fetchall()

        def dl(r):
            ext = ".m4a" if r["source"] == "itunes" else ".mp3"
            dest = pdir / f"c{r['id']:06d}{ext}"
            return r["id"], (str(dest) if download_preview(http.c, r["preview_url"], dest) else None)

        with ThreadPoolExecutor(8) as ex:
            for cid, path in ex.map(dl, rows):
                if path:
                    con.execute("UPDATE candidates SET preview_path=? WHERE id=?", (path, cid))
                    n_dl += 1
        con.commit()
    by_bucket = dict(con.execute(
        "SELECT bucket, COUNT(*) FROM candidates WHERE preview_path IS NOT NULL GROUP BY 1").fetchall())
    con.close()
    return {"artists_queried": len(artists), "harvested": len(uniq), "downloaded": n_dl, "with_preview": by_bucket}
