"""RYM / Discogs / generic CSV list importer.

Feeds any RateYourMusic chart export, Discogs collection/wantlist CSV, or custom CSV list
straight into the multi-source audio resolver cascade (`deezer -> itunes -> ytdlp -> slskd`)
and stores resolved candidates + chunks in `library.db`.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.previews import HeardIndex, Http, download_preview
from eigenrhythm.harvest.resolvers import resolve_track
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)


def _pick_col(row: dict[str, str], names: tuple[str, ...]) -> str:
    low = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
    for n in names:
        if low.get(n):
            return low[n]
    return ""


def parse_csv_list(path: str | Path) -> list[dict]:
    """Parse RYM, Discogs, or generic CSV files into `[{artist, title, album, url, bucket}]`."""
    p = Path(path).expanduser()
    items: list[dict] = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            artist = _pick_col(row, ("artist", "artist name", "artists", "artist_name"))
            if not artist:
                # RYM export splits artist into First Name / Last Name
                fn = _pick_col(row, ("first name",))
                ln = _pick_col(row, ("last name",))
                artist = f"{fn} {ln}".strip()
            title = _pick_col(row, ("title", "track", "track title", "track_name", "release name", "song"))
            album = _pick_col(row, ("album", "release", "release title", "release name")) or None
            url = _pick_col(row, ("url", "link", "bandcamp", "soundcloud", "youtube")) or None
            bucket = _pick_col(row, ("bucket",)) or ""
            if not artist or not title:
                continue
            items.append({
                "artist": artist,
                "title": title,
                "album": album,
                "url": url,
                "bucket": bucket,
            })
    return items


def harvest_list(
    cfg: Config,
    csv_path: str | Path,
    bucket: str = "outside",
    download: bool = True,
    include_heard: bool = False,
    resolvers: list[str] | None = None,
    transport: httpx.BaseTransport | None = None,
    slskd_client=None,
) -> dict:
    """Import a CSV list, resolve audio via the configured cascade, and save candidates + chunks."""
    entries = parse_csv_list(csv_path)
    con = connect(cfg.path("paths.db"))
    heard = HeardIndex(con)
    http = Http(cfg.get("harvest.user_agent", "eigenrhythm/0.4 (+https://github.com/)"), transport=transport)
    chunks_dir = cfg.path("paths.chunks_dir")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    pdir = cfg.path("paths.previews_dir")
    pdir.mkdir(parents=True, exist_ok=True)

    resolved_count = 0
    skipped_heard = 0
    unresolved = 0
    chunked_directly = 0
    now = time.time()
    query_tag = f"list:{Path(csv_path).stem}"

    for idx, entry in enumerate(entries):
        if not include_heard and heard.heard(entry["artist"], entry["title"], link=entry.get("url")):
            skipped_heard += 1
            continue
        # ING-01: deterministic unique chunk prefix so subsequent CSV imports NEVER overwrite earlier chunks!
        uid_src = f"{query_tag}|{entry['artist']}|{entry['title']}|{entry.get('url') or ''}"
        uid_hex = hashlib.sha1(uid_src.encode("utf-8")).hexdigest()[:12]
        res = resolve_track(
            entry["artist"],
            entry["title"],
            cfg,
            resolvers=resolvers,
            http=http,
            out_prefix=chunks_dir / f"list_{uid_hex}",
            url=entry.get("url"),
            slskd_client=slskd_client,
        )
        if res is None:
            unresolved += 1
            continue
        resolved_count += 1
        bkt = entry["bucket"] or bucket
        con.execute(
            "INSERT INTO candidates (source, source_id, bucket, query, artist, title, album, duration, link, "
            "preview_url, preview_path, norm_artist, norm_title, harvested_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(source, source_id) DO UPDATE SET preview_url=COALESCE(excluded.preview_url, candidates.preview_url), "
            "preview_path=COALESCE(excluded.preview_path, candidates.preview_path), "
            "bucket=CASE WHEN candidates.bucket='history' THEN 'history' ELSE excluded.bucket END, "
            "query=CASE WHEN candidates.bucket='history' THEN candidates.query ELSE excluded.query END",
            (res.source, res.source_id, bkt, query_tag, res.artist, res.title, res.album or entry["album"],
             res.duration, res.link or entry["url"], res.preview_url, res.preview_path,
             norm_artist(res.artist), norm_title(res.title), now),
        )
        cid = con.execute("SELECT id FROM candidates WHERE source=? AND source_id=?",
                          (res.source, res.source_id)).fetchone()[0]
        if res.chunks:
            for ch in res.chunks:
                con.execute(
                    "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?)",
                    ("candidate", cid, ch["k"], ch["start"], ch["kind"], ch["path"], ch["energy"]),
                )
            chunked_directly += 1
    con.commit()

    n_dl = 0
    if download:
        rows = con.execute(
            "SELECT id, source, preview_url FROM candidates WHERE preview_path IS NULL AND preview_url IS NOT NULL"
        ).fetchall()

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

    con.close()
    return {
        "list": str(csv_path),
        "entries": len(entries),
        "skipped_heard": skipped_heard,
        "resolved": resolved_count,
        "unresolved": unresolved,
        "chunked_directly": chunked_directly,
        "downloaded_previews": n_dl,
    }
