"""audio for the listening history that is not on disk.

most youtube music plays are of songs that were never downloaded. to learn taste from *all* real
listening (not just the downloaded subset), each distinct unmatched (artist, title) gets a 30 s
deezer preview (bucket='history'); its plays are linked in history_plays. these items are training
data only and are never recommended."""

from __future__ import annotations

import logging
import random
import time
from collections import defaultdict

from rapidfuzz import fuzz

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.previews import Http, _deezer_track, download_preview
from eigenrhythm.ingest.takeout import split_title
from eigenrhythm.textnorm import norm_artist, norm_title, split_artists, version_tokens

log = logging.getLogger(__name__)


def unmatched_history(con) -> dict[tuple[str, str], dict]:
    groups: dict[tuple[str, str], dict] = {}
    for r in con.execute(
        "SELECT y.id, y.ts, y.title, y.channel FROM ytm_plays y LEFT JOIN play_matches pm "
        "ON pm.source='ytm' AND pm.play_id=y.id WHERE y.is_music > 0 AND pm.track_id IS NULL"
    ):
        artist, title = split_title(r["title"], r["channel"] or "")
        key = (norm_artist(artist), norm_title(title))
        if not key[1]:
            continue
        g = groups.setdefault(key, {"artist": artist, "title": title, "plays": []})
        g["plays"].append((r["id"], r["ts"]))
    return groups


def _search(http: Http, base: str, artist: str, title: str) -> dict | None:
    qs = [f'artist:"{artist}" track:"{title}"', f"{artist} {title}"]
    na, nt = norm_artist(artist), norm_title(title)
    vt = version_tokens(title)
    arts = split_artists(artist) or [na]
    for q in qs:
        for t in http.json(f"{base}/search", q=q, limit=10).get("data", []):
            if not t.get("preview") or not t.get("readable", True):
                continue
            if version_tokens(t.get("title")) != vt:
                continue
            ta = norm_artist(t["artist"]["name"])
            if not ta:
                continue
            a_ok = max(fuzz.ratio(a, ta) for a in arts) >= 85 or (
                len(na) >= 4 and len(ta) >= 4 and fuzz.token_sort_ratio(na, ta) >= 90
            )
            t_ok = fuzz.ratio(nt, norm_title(t.get("title"))) >= 85 or fuzz.ratio(nt, norm_title(t.get("title_short"))) >= 85
            if a_ok and t_ok:
                return t
    return None


def harvest_history(cfg: Config, max_singles: int | None = None, download: bool = True) -> dict:
    con = connect(cfg.path("paths.db"))
    base = cfg.get("harvest.deezer_base")
    http = Http(cfg.get("harvest.user_agent"))
    groups = unmatched_history(con)
    multi = [k for k, g in groups.items() if len(g["plays"]) >= 2]
    singles = sorted(k for k, g in groups.items() if len(g["plays"]) == 1)
    random.Random(int(cfg.get("model.seed", 7))).shuffle(singles)
    if max_singles is None:
        max_singles = int(cfg.get("harvest.history_max_singles", 1000))
    todo = multi + singles[:max_singles]
    done = {(r[0], r[1]) for r in con.execute(
        "SELECT norm_artist, norm_title FROM candidates WHERE bucket='history'")}
    found = 0
    now = time.time()
    pending = [k for k in todo if k not in done]
    from concurrent.futures import ThreadPoolExecutor as _TPE

    def look(key):
        g = groups[key]
        return key, _search(http, base, g["artist"], g["title"])

    with _TPE(6) as ex:
        for n, (key, t) in enumerate(ex.map(look, pending), 1):
            g = groups[key]
            if not t:
                continue
            c = _deezer_track(t, "history", f"{g['artist']} - {g['title']}")
            if not c:
                continue
            con.execute(
                "INSERT INTO candidates (source, source_id, bucket, query, artist, title, album, duration, link, "
                "preview_url, norm_artist, norm_title, harvested_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(source, source_id) DO UPDATE SET bucket='history', preview_url=excluded.preview_url, "
                "norm_artist=excluded.norm_artist, norm_title=excluded.norm_title",
                (c["source"], c["source_id"], "history", c["query"], c["artist"], c["title"], c["album"],
                 c["duration"], c["link"], c["preview_url"], key[0], key[1], now))
            found += 1
            if n % 100 == 0:
                con.commit()
                log.info("history previews: %d/%d searched, %d found", n, len(pending), found)
    con.commit()
    # link plays -> history candidates
    cand = {(r["norm_artist"], r["norm_title"]): r["id"] for r in con.execute(
        "SELECT id, norm_artist, norm_title FROM candidates WHERE bucket='history'")}
    con.execute("DELETE FROM history_plays")
    rows = [(pid, cand[k], ts) for k, g in groups.items() if k in cand for pid, ts in g["plays"]]
    con.executemany("INSERT OR REPLACE INTO history_plays VALUES (?,?,?)", rows)
    con.commit()
    n_dl = 0
    if download:
        pdir = cfg.path("paths.previews_dir")
        pdir.mkdir(parents=True, exist_ok=True)
        from concurrent.futures import ThreadPoolExecutor
        pend = con.execute("SELECT id, preview_url FROM candidates WHERE bucket='history' AND preview_path IS NULL").fetchall()

        def dl(r):
            dest = pdir / f"c{r['id']:06d}.mp3"
            return r["id"], (str(dest) if download_preview(http.c, r["preview_url"], dest) else None)

        with ThreadPoolExecutor(8) as ex:
            for cid, path in ex.map(dl, pend):
                if path:
                    con.execute("UPDATE candidates SET preview_path=? WHERE id=?", (path, cid))
                    n_dl += 1
        con.commit()
    stats = {
        "distinct_unmatched": len(groups), "searched": len(todo), "found_new": found,
        "history_items": len(cand), "history_plays_linked": len(rows), "downloaded": n_dl,
    }
    con.close()
    return stats


def history_play_counts(con) -> dict[int, int]:
    out: dict[int, int] = defaultdict(int)
    for cid, n in con.execute("SELECT candidate_id, COUNT(*) FROM history_plays GROUP BY 1"):
        out[cid] = n
    return out
