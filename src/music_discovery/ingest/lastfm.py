"""last.fm scrobble import: REST client for ws.audioscrobbler.com/2.0/ (user.getRecentTracks) and a CSV
importer for common export formats (benjaminbenben lastfm-to-csv, ghan.nl, mainstream csv dumps).

scrobble streams have multi-month dropouts (scrobbler off, phone without last.fm). nothing here
interpolates across them: sessions are split at any gap > listening.session_gap_minutes, so a dropout
just becomes a session boundary, and ACT-R decay handles the long silence naturally."""

from __future__ import annotations

import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import httpx

from music_discovery.config import Config
from music_discovery.db import connect
from music_discovery.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)


class LastFMError(RuntimeError):
    pass


class LastFMClient:
    def __init__(self, api_key: str, base_url: str = "https://ws.audioscrobbler.com/2.0/",
                 user_agent: str = "music-discovery/0.1", transport: httpx.BaseTransport | None = None,
                 min_interval: float = 0.25):
        self._key = api_key
        self.base_url = base_url
        self.min_interval = min_interval
        self._last = 0.0
        self.http = httpx.Client(timeout=30, headers={"User-Agent": user_agent}, transport=transport)

    def call(self, method: str, **params) -> dict:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        q = {"method": method, "api_key": self._key, "format": "json", **params}
        for attempt in range(5):
            self._last = time.monotonic()
            r = self.http.get(self.base_url, params=q)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            data = r.json()
            if "error" in data:
                if data["error"] in (8, 16, 29):  # operation failed / temporary / rate limit
                    time.sleep(2 ** attempt)
                    continue
                raise LastFMError(f"{data['error']}: {data.get('message')}")
            return data
        raise LastFMError(f"giving up on {method}")

    def recent_tracks(self, user: str, since: int | None = None, pages: int = 0) -> Iterator[dict]:
        page, total = 1, None
        while total is None or page <= total:
            params = {"user": user, "limit": 200, "page": page, "extended": 0}
            if since:
                params["from"] = since + 1
            data = self.call("user.getrecenttracks", **params)["recenttracks"]
            total = int(data["@attr"]["totalPages"])
            for t in data.get("track", []):
                if t.get("@attr", {}).get("nowplaying"):
                    continue
                yield {
                    "ts": int(t["date"]["uts"]),
                    "artist": t["artist"].get("#text") or t["artist"].get("name"),
                    "album": (t.get("album") or {}).get("#text"),
                    "title": t["name"],
                    "mbid": t.get("mbid") or None,
                }
            if pages and page >= pages:
                break
            page += 1


def _store(con, rows) -> int:
    before = con.total_changes
    con.executemany(
        "INSERT OR IGNORE INTO lastfm_scrobbles (ts, artist, album, title, mbid, album_mbid, norm_artist, norm_title) "
        "VALUES (?,?,?,?,?,?,?,?)",
        [(r["ts"], r["artist"], r.get("album"), r["title"], r.get("mbid"), r.get("album_mbid"),
          norm_artist(r["artist"]), norm_title(r["title"])) for r in rows if r.get("artist") and r.get("title")],
    )
    con.commit()
    return con.total_changes - before


def sync_api(cfg: Config, pages: int = 0, transport: httpx.BaseTransport | None = None) -> dict:
    user = cfg.get("lastfm.user")
    key = cfg.read_secret("lastfm.api_key_file")
    if not user or not key:
        return {"skipped": "set lastfm.user and lastfm.api_key_file in config.toml"}
    con = connect(cfg.path("paths.db"))
    since = con.execute("SELECT MAX(ts) FROM lastfm_scrobbles").fetchone()[0]
    client = LastFMClient(key, cfg.get("lastfm.base_url"), cfg.get("harvest.user_agent"), transport=transport)
    batch, added = [], 0
    for row in client.recent_tracks(user, since=since, pages=pages):
        batch.append(row)
        if len(batch) >= 1000:
            added += _store(con, batch)
            batch = []
    added += _store(con, batch)
    total = con.execute("SELECT COUNT(*) FROM lastfm_scrobbles").fetchone()[0]
    con.close()
    return {"user": user, "added": added, "total": total}


_DATE_FORMATS = ("%d %b %Y %H:%M", "%d %b %Y, %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M")


def _parse_ts(v: str) -> int | None:
    v = (v or "").strip()
    if not v:
        return None
    if v.isdigit():
        n = int(v)
        return n // 1000 if n > 10**11 else n
    for f in _DATE_FORMATS:
        try:
            return int(datetime.strptime(v, f).replace(tzinfo=timezone.utc).timestamp())
        except ValueError:
            pass
    try:
        return int(datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def _detect_delimiter(first_line: str) -> str:
    if first_line.count(";") > first_line.count(","):
        return ";"
    if first_line.count("\t") > first_line.count(","):
        return "\t"
    return ","


def read_csv(path: str | Path) -> Iterator[dict]:
    """accepts headered csv (comma or semicolon delimited, incl. lastfmstats.com `Date#<user>` ms
    timestamps and `AlbumId` MBIDs) or headerless lastfm-to-csv layout: artist, album, title, date."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        lines = sample.splitlines()
        if not lines:
            return
        first = lines[0]
        delim = _detect_delimiter(first)
        has_header = any(h in first.lower() for h in ("artist", "track", "title"))
        if has_header:
            for r in csv.DictReader(f, delimiter=delim):
                r = {k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k}
                ts_raw = r.get("uts") or r.get("timestamp") or r.get("date") or r.get("utc_time") or ""
                if not ts_raw:
                    for k, v in r.items():
                        if k.startswith("date") or k.startswith("uts"):
                            ts_raw = v or ""
                            break
                ts = _parse_ts(ts_raw)
                artist = r.get("artist") or r.get("artist_name")
                title = r.get("track") or r.get("title") or r.get("track_name")
                if ts and artist and title:
                    yield {
                        "ts": ts,
                        "artist": artist,
                        "album": r.get("album") or r.get("album_name") or None,
                        "title": title,
                        "mbid": r.get("track_mbid") or r.get("mbid") or None,
                        "album_mbid": r.get("albumid") or r.get("album_mbid") or r.get("album_id") or None,
                    }
        else:
            for row in csv.reader(f, delimiter=delim):
                if len(row) >= 4:
                    ts = _parse_ts(row[3])
                    if ts:
                        yield {"ts": ts, "artist": row[0], "album": row[1], "title": row[2],
                               "mbid": None, "album_mbid": None}


def import_csv(cfg: Config, path: str | Path) -> dict:
    con = connect(cfg.path("paths.db"))
    rows = list(read_csv(path))
    added = _store(con, rows)
    total = con.execute("SELECT COUNT(*) FROM lastfm_scrobbles").fetchone()[0]
    con.close()
    return {"read": len(rows), "added": added, "total": total}
