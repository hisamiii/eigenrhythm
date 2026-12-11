"""google takeout youtube / youtube music watch-history.html parser.

only listening events are used. playlists/ in the takeout are deliberately ignored: they are stale
and do not reflect taste, so they never become labels.

is_music: 1 = played in YouTube Music, 2 = regular YouTube play of an auto-generated "- Topic" music
upload, 0 = other video."""

from __future__ import annotations

import html
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from music_discovery.config import Config
from music_discovery.db import connect, set_meta
from music_discovery.textnorm import norm_artist, norm_title

_CELL = re.compile(r'<div class="outer-cell[^"]*">(.*?)(?=<div class="outer-cell|\Z)', re.S)
_HEADER = re.compile(r'mdl-typography--title">(.*?)<br>', re.S)
_BODY = re.compile(r'mdl-typography--body-1">(.*?)</div>', re.S)
_LINK = re.compile(r'<a href="([^"]*)">(.*?)</a>', re.S)
_VID = re.compile(r"[?&]v=([\w-]{6,})")

_TZ = {"UTC": 0, "GMT": 0, "CET": 1, "CEST": 2, "WET": 0, "WEST": 1, "EET": 2, "EEST": 3, "BST": 1,
       "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7, "JST": 9}
_DATE = re.compile(r"([A-Z][a-z]{2} \d{1,2}, \d{4}, \d{1,2}:\d{2}:\d{2}\s?[AP]M)\s+([A-Z]{2,5})")


def parse_date(s: str) -> int | None:
    s = s.replace("\u202f", " ").replace("\xa0", " ")
    m = _DATE.search(s)
    if not m:
        return None
    dt = datetime.strptime(m.group(1).replace("  ", " "), "%b %d, %Y, %I:%M:%S %p")
    off = _TZ.get(m.group(2), 0)
    return int(dt.replace(tzinfo=timezone(timedelta(hours=off))).timestamp())


_GENRE_PREFIX = re.compile(r"^\s*[\[【][^\]】]{1,40}[\]】]\s*(?:-\s*)?")


def split_title(title: str, channel: str) -> tuple[str, str]:
    """(artist, title). topic channels carry the artist; official / label channels often use
    'artist - title', sometimes behind a '[Genre]' tag (monstercat style)."""
    if channel.lower().endswith(" - topic"):
        return channel[: -len(" - topic")], title
    title = _GENRE_PREFIX.sub("", title)
    for sep in (" - ", " – ", " — ", " / "):
        if sep in title:
            a, t = title.split(sep, 1)
            return a.strip(), t.strip()
    return channel, title


def parse_watch_history(path: str | Path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for m in _CELL.finditer(text):
        cell = m.group(1)
        h = _HEADER.search(cell)
        b = _BODY.search(cell)
        if not h or not b:
            continue
        product = html.unescape(h.group(1)).strip()
        body = b.group(1)
        links = _LINK.findall(body)
        ts = parse_date(html.unescape(re.sub(r"<[^>]+>", " ", body)))
        if ts is None or not body.lstrip().startswith("Watched") or not links:
            continue
        url, title = links[0]
        vid = _VID.search(html.unescape(url))
        if not vid:
            continue
        channel, channel_url = ("", "")
        if len(links) > 1:
            channel_url, channel = links[1]
        title, channel = html.unescape(title).strip(), html.unescape(channel).strip()
        is_topic = channel.lower().endswith(" - topic")
        is_music = 1 if product == "YouTube Music" else (2 if is_topic else 0)
        artist, clean_title = split_title(title, channel) if is_music else (channel, title)
        yield {"ts": ts, "video_id": vid.group(1), "title": title, "channel": channel,
               "channel_url": html.unescape(channel_url), "artist": artist, "is_music": is_music,
               "norm_artist": norm_artist(artist), "norm_title": norm_title(clean_title)}


def import_takeout(cfg: Config, path: str | None = None) -> dict:
    path = Path(path) if path else cfg.path("paths.takeout_watch_history")
    con = connect(cfg.path("paths.db"))
    n = 0
    rows = list(parse_watch_history(path))
    cols = ["ts", "video_id", "title", "channel", "channel_url", "artist", "is_music", "norm_artist", "norm_title"]
    con.executemany(
        f"INSERT INTO ytm_plays ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
        f"ON CONFLICT(ts, video_id) DO UPDATE SET {','.join(f'{c}=excluded.{c}' for c in cols[2:])}",
        [[r[c] for c in cols] for r in rows],
    )
    con.commit()
    n = len(rows)
    q = lambda sql: con.execute(sql).fetchone()  # noqa: E731
    stats = {
        "parsed": n,
        "stored": q("SELECT COUNT(*) FROM ytm_plays")[0],
        "youtube_music": q("SELECT COUNT(*) FROM ytm_plays WHERE is_music=1")[0],
        "youtube_topic": q("SELECT COUNT(*) FROM ytm_plays WHERE is_music=2")[0],
        "ytm_range": [datetime.fromtimestamp(x, timezone.utc).date().isoformat() if x else None
                      for x in q("SELECT MIN(ts), MAX(ts) FROM ytm_plays WHERE is_music=1")],
    }
    set_meta(con, "takeout_imported", str(path))
    con.close()
    return stats
