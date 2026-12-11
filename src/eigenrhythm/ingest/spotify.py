"""Spotify Extended Streaming History importer (`Streaming_History_Audio_*.json`).

Parses `ms_played`, `skipped`, `master_metadata_track_name`, `master_metadata_album_artist_name`,
and `master_metadata_album_album_name`, giving both completion intensity (positive plays) and
real skip negatives.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)


def _parse_ts(val: str | int | float | None) -> int | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return int(dt.datetime.fromisoformat(s).timestamp())
    except ValueError:
        return None


def parse_spotify_records(records: list[dict], min_play_ms: int = 30_000) -> list[dict]:
    """Parse raw Spotify Extended Streaming History dicts into normalized play/skip rows."""
    out: list[dict] = []
    for rec in records:
        title = (rec.get("master_metadata_track_name") or rec.get("trackName") or "").strip()
        artist = (rec.get("master_metadata_album_artist_name") or rec.get("artistName") or "").strip()
        if not title or not artist:
            continue  # skip podcasts, audiobooks, or empty entries
        ts = _parse_ts(rec.get("ts") or rec.get("endTime"))
        if ts is None:
            continue
        ms = int(rec.get("ms_played") if rec.get("ms_played") is not None else rec.get("msPlayed") or 0)
        reason_end = str(rec.get("reason_end") or "").strip()
        reason_start = str(rec.get("reason_start") or "").strip()
        raw_skip = rec.get("skipped")
        if raw_skip is True:
            skipped = 1
        elif raw_skip is False:
            skipped = 0
        else:
            # infer early skip when fwdbtn / short play
            skipped = 1 if (ms < min_play_ms and reason_end in ("fwdbtn", "endplay", "backbtn")) else 0
        album = (rec.get("master_metadata_album_album_name") or "").strip() or None
        uri = (rec.get("spotify_track_uri") or "").strip() or None
        out.append({
            "ts": ts,
            "ms_played": ms,
            "skipped": skipped,
            "artist": artist,
            "album": album,
            "title": title,
            "spotify_uri": uri,
            "reason_start": reason_start or None,
            "reason_end": reason_end or None,
            "norm_artist": norm_artist(artist),
            "norm_title": norm_title(title),
        })
    return out


def import_spotify(cfg: Config, path: str | Path) -> dict:
    """Import one Spotify JSON file or a directory of `Streaming_History_Audio_*.json` files."""
    p = Path(path).expanduser()
    if p.is_dir():
        files = sorted(p.glob("Streaming_History_Audio_*.json"))
        if not files:
            files = sorted(p.glob("*.json"))
    else:
        files = [p]

    min_play_ms = int(float(cfg.get("listening.min_play_seconds", 30)) * 1000)
    con = connect(cfg.path("paths.db"))
    parsed = 0
    inserted = 0
    skips = 0
    completed = 0

    for fp in files:
        if not fp.exists():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        rows = parse_spotify_records(data, min_play_ms=min_play_ms)
        parsed += len(rows)
        for r in rows:
            if r["skipped"]:
                skips += 1
            elif r["ms_played"] >= min_play_ms:
                completed += 1
            cur = con.execute(
                "INSERT OR IGNORE INTO spotify_plays "
                "(ts, ms_played, skipped, artist, album, title, spotify_uri, reason_start, reason_end, norm_artist, norm_title) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (r["ts"], r["ms_played"], r["skipped"], r["artist"], r["album"], r["title"],
                 r["spotify_uri"], r["reason_start"], r["reason_end"], r["norm_artist"], r["norm_title"]),
            )
            inserted += cur.rowcount
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM spotify_plays").fetchone()[0]
    con.close()
    return {
        "files": len(files),
        "parsed": parsed,
        "inserted": inserted,
        "completed": completed,
        "skips": skips,
        "total_spotify_plays": total,
    }
