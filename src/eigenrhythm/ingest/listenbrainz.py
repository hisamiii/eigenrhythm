"""ListenBrainz importer (public REST API by username OR JSONL export).

No paid API key is required for public ListenBrainz profiles. An optional token in
`listenbrainz.token_file` increases rate limits if configured.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)


def _extract_listen(rec: dict) -> tuple | None:
    ts = rec.get("listened_at")
    tm = rec.get("track_metadata") or {}
    artist = (tm.get("artist_name") or "").strip()
    title = (tm.get("track_name") or "").strip()
    if ts is None or not artist or not title:
        return None
    album = (tm.get("release_name") or "").strip() or None
    info = tm.get("additional_info") or {}
    # ING-02: store ONLY genuine MusicBrainz recording_mbid (never MessyBrainz recording_msid!)
    mbid_map = tm.get("mbid_mapping") or {}
    rec_mbid = (info.get("recording_mbid") or mbid_map.get("recording_mbid") or "").strip() or None
    rel_mbid = (info.get("release_mbid") or mbid_map.get("release_mbid") or "").strip() or None
    return (int(ts), artist, album, title, rec_mbid, rel_mbid, norm_artist(artist), norm_title(title))


def import_jsonl(cfg: Config, path: str | Path) -> dict:
    """Import ListenBrainz listens from a `.jsonl` (or `.json` array) export file."""
    p = Path(path).expanduser()
    con = connect(cfg.path("paths.db"))
    parsed = 0
    inserted = 0
    text = p.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    for rec in records:
        row = _extract_listen(rec)
        if row is None:
            continue
        parsed += 1
        cur = con.execute(
            "INSERT OR IGNORE INTO listenbrainz_listens "
            "(ts, artist, album, title, recording_mbid, release_mbid, norm_artist, norm_title) "
            "VALUES (?,?,?,?,?,?,?,?)",
            row,
        )
        inserted += cur.rowcount
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM listenbrainz_listens").fetchone()[0]
    con.close()
    return {"source": str(p), "parsed": parsed, "inserted": inserted, "total_listenbrainz": total}


def sync_api(
    cfg: Config,
    user: str | None = None,
    pages: int = 0,
    count: int = 100,
    backfill: bool = False,
    max_ts: int | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """Fetch listens from the public ListenBrainz API (`GET /1/user/{user}/listens`).

    Set `backfill=True` (or pass explicit `max_ts`) to fetch historical listens older than the
    oldest row already in SQLite without stopping on `newest_existing` (ING-02).
    """
    username = (user or cfg.get("listenbrainz.user") or "").strip()
    if not username:
        return {"skipped": "listenbrainz.user not configured"}
    base = cfg.get("listenbrainz.base_url", "https://api.listenbrainz.org/1").rstrip("/")
    token = cfg.read_secret("listenbrainz.token_file")
    headers = {"User-Agent": cfg.get("harvest.user_agent", "eigenrhythm/0.4 (+https://github.com/)")}
    if token:
        headers["Authorization"] = f"Token {token}"

    con = connect(cfg.path("paths.db"))
    newest_existing, oldest_existing = con.execute("SELECT MAX(ts), MIN(ts) FROM listenbrainz_listens").fetchone()
    inserted = 0
    fetched = 0
    cursor_max_ts: int | None = max_ts
    if backfill and cursor_max_ts is None and oldest_existing is not None:
        cursor_max_ts = int(oldest_existing)
    page = 0

    with httpx.Client(timeout=30, headers=headers, transport=transport) as client:
        while True:
            page += 1
            if pages and page > pages:
                break
            params: dict = {"count": min(100, max(1, count))}
            if cursor_max_ts is not None:
                params["max_ts"] = cursor_max_ts
            r = client.get(f"{base}/user/{username}/listens", params=params)
            r.raise_for_status()
            payload = (r.json() or {}).get("payload") or {}
            listens = payload.get("listens") or []
            if not listens:
                break
            oldest_page_ts: int | None = None
            hit_existing = False
            page_inserted = 0
            for rec in listens:
                row = _extract_listen(rec)
                if row is None:
                    continue
                fetched += 1
                ts = row[0]
                if oldest_page_ts is None or ts < oldest_page_ts:
                    oldest_page_ts = ts
                if not backfill and max_ts is None and newest_existing is not None and ts <= newest_existing:
                    hit_existing = True
                cur = con.execute(
                    "INSERT OR IGNORE INTO listenbrainz_listens "
                    "(ts, artist, album, title, recording_mbid, release_mbid, norm_artist, norm_title) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    row,
                )
                page_inserted += cur.rowcount
                inserted += cur.rowcount
            con.commit()
            if hit_existing or oldest_page_ts is None or len(listens) < params["count"]:
                break
            if (backfill or max_ts is not None) and cursor_max_ts is not None and oldest_page_ts >= cursor_max_ts:
                break
            cursor_max_ts = oldest_page_ts

    total = con.execute("SELECT COUNT(*) FROM listenbrainz_listens").fetchone()[0]
    con.close()
    return {"user": username, "pages": page, "fetched": fetched, "inserted": inserted, "total_listenbrainz": total}
