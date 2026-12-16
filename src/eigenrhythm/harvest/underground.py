"""Non-Deezer underground candidate harvester (MusicBrainz url-rels -> Bandcamp / SoundCloud / YouTube via yt-dlp)
plus disk-lean streaming preview-to-chunk packer.

Hard invariants:
  - 100% standalone & genre-agnostic: zero hardcoded genres, artists, labels, or URLs.
  - Every seed URL is derived strictly from library.db + MusicBrainz url-rels + ListenBrainz CF.
  - NO CAPTCHA / anti-bot bypass: strictly uses public endpoints & standard `yt-dlp`; any 403/429/CAPTCHA
    endpoint is skipped cleanly and logged.
  - Uses `nice -n 10` for CPU-bound chunking/downloading and immediately discards temporary full audio.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from eigenrhythm.audio.chunks import pack_item
from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.graph import (
    MusicBrainzClient,
    save_graph_edges,
    seed_labels_from_db,
)
from eigenrhythm.harvest.previews import HeardIndex
from eigenrhythm.harvest.resolvers import resolve_ytdlp
from eigenrhythm.textnorm import norm_artist, norm_title, split_artists

log = logging.getLogger(__name__)

_BOT_GATE_MARKERS = ("captcha", "cloudflare", "403", "forbidden", "verify you are human", "sign in to confirm")


def _is_gated_error(stderr: str) -> bool:
    low = (stderr or "").casefold()
    return any(m in low for m in _BOT_GATE_MARKERS)


_PAGE_ARTIST_PREFIX_RE = re.compile(
    r"^(?:discography\s+of|music\s*\|\s*|stream\s+)(.+)$", re.IGNORECASE
)
_PAGE_ARTIST_SUFFIX_RE = re.compile(
    r"^(.+?)(?:\s*(?:\||-|–|—)\s*bandcamp|\s+music(?:\s*\|\s*listen.*)?)$", re.IGNORECASE
)


def _clean_page_artist(raw: str) -> str:
    """Strip Bandcamp/SoundCloud page-title wrappers such as 'Discography of usao' -> 'usao'."""
    s = (raw or "").strip()
    if not s:
        return ""
    for _ in range(3):
        prev = s
        m = _PAGE_ARTIST_PREFIX_RE.match(s)
        if m:
            s = m.group(1).strip()
        m2 = _PAGE_ARTIST_SUFFIX_RE.match(s)
        if m2:
            s = m2.group(1).strip()
        if s == prev:
            break
    return s


def insert_candidates_dedup(
    con,
    items: list[dict],
    *,
    global_max_per_artist: int = 4,
    heard: HeardIndex | None = None,
) -> dict:
    """Insert new candidate dicts into `candidates` enforcing HeardIndex, DB-wide dedup, and per-artist cap."""
    heard = heard or HeardIndex(con)
    existing_pairs: set[tuple[str, str]] = {
        (r[0], r[1]) for r in con.execute("SELECT norm_artist, norm_title FROM candidates WHERE norm_artist != ''")
    }
    art_cnt: Counter[str] = Counter(
        r[0] for r in con.execute("SELECT norm_artist FROM candidates WHERE bucket != 'history' AND norm_artist != ''")
    )
    now = time.time()
    inserted = skipped_heard = skipped_dup = skipped_cap = 0
    for c in items:
        artist = (c.get("artist") or "").strip()
        title = (c.get("title") or "").strip()
        na, nt = norm_artist(artist), norm_title(title)
        if not na or not nt:
            continue
        if heard.heard(artist, title):
            skipped_heard += 1
            continue
        if (na, nt) in existing_pairs:
            skipped_dup += 1
            continue
        if c.get("bucket") != "history" and art_cnt[na] >= global_max_per_artist:
            skipped_cap += 1
            continue
        cur = con.execute(
            "INSERT OR IGNORE INTO candidates "
            "(source, source_id, bucket, query, artist, title, album, duration, link, "
            "preview_url, preview_path, norm_artist, norm_title, harvested_at, audio_kind) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                c["source"],
                c["source_id"],
                c["bucket"],
                c.get("query"),
                artist,
                title,
                c.get("album"),
                c.get("duration"),
                c.get("link"),
                c.get("preview_url"),
                c.get("preview_path"),
                na,
                nt,
                now,
                c.get("audio_kind"),
            ),
        )
        if cur.rowcount > 0:
            inserted += 1
            existing_pairs.add((na, nt))
            if c.get("bucket") != "history":
                art_cnt[na] += 1
        else:
            skipped_dup += 1
    con.commit()
    return {
        "inserted": inserted,
        "skipped_heard": skipped_heard,
        "skipped_dup": skipped_dup,
        "skipped_cap": skipped_cap,
    }


def discover_mb_underground_urls(
    con,
    mb: MusicBrainzClient,
    *,
    extra_artist_mbids: list[tuple[str, str, str]] | None = None,
    max_artists: int = 200,
    max_labels: int = 35,
) -> tuple[list[dict], dict]:
    """Query MusicBrainz url-rels for stratified DB/LB artists & indie labels to find Bandcamp & SoundCloud pages.

    Returns (page_entries, stats) where each entry is:
      {"url": ..., "platform": "bandcamp"|"soundcloud", "seed_name": ..., "bucket": "deep_cut"|"outside", "query": ...}
    """
    heard = HeardIndex(con)
    pages: list[dict] = []
    seen_urls: set[str] = set()
    queried_artists = queried_labels = 0
    edges: list[tuple[str, str, str, float, str]] = []

    # 1. Indie labels from quodlibet_tracks -> label Bandcamp/SoundCloud pages (outside/deep_cut discovery!)
    for lname, _ in seed_labels_from_db(con, limit=max_labels):
        lb = mb.search_label(lname)
        if not lb or not lb.get("id"):
            continue
        queried_labels += 1
        info = mb.label_url_rels(lb["id"])
        urls = mb.extract_streaming_urls(info.get("relations", []))
        for plat in ("bandcamp", "soundcloud"):
            for u in urls[plat]:
                if u in seen_urls:
                    continue
                seen_urls.add(u)
                pages.append({
                    "url": u,
                    "platform": plat,
                    "seed_name": lname,
                    "bucket": "outside",
                    "query": f"mb-label-{plat}:{lname}",
                })

    # 2. Stratified artist MBIDs: mix of unheard ListenBrainz CF peers (outside) + library artists (deep_cut)
    artist_queue: list[tuple[str, str, str, str]] = []  # (mbid, name, bucket, query_prefix)
    seen_mbid: set[str] = set()

    # Priority A: explicit unresolved LB CF artists passed in
    for mbid, aname, ref_a in (extra_artist_mbids or []):
        if mbid and mbid not in seen_mbid:
            seen_mbid.add(mbid)
            artist_queue.append((mbid, aname, "outside", f"lb-cf:{ref_a or mbid[:8]}"))

    # Priority B: stratified unheard sim_mbids from lb_similar_artists (round-robin across ref_mbid)
    by_ref: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in con.execute(
        "SELECT ref_mbid, ref_artist, sim_mbid, sim_artist FROM lb_similar_artists ORDER BY score DESC"
    ):
        sm = r["sim_mbid"]
        sna = r["sim_artist"] or ""
        if sm and sna and sna not in heard.heard_artists and sm not in seen_mbid:
            by_ref[r["ref_mbid"]].append((sm, sna, r["ref_artist"] or ""))
    refs = sorted(by_ref.keys())
    ptrs = {rf: 0 for rf in refs}
    while len(artist_queue) < int(max_artists * 0.75):
        progressed = False
        for rf in refs:
            arr = by_ref[rf]
            while ptrs[rf] < len(arr) and arr[ptrs[rf]][0] in seen_mbid:
                ptrs[rf] += 1
            if ptrs[rf] < len(arr):
                sm, sna, rna = arr[ptrs[rf]]
                ptrs[rf] += 1
                seen_mbid.add(sm)
                artist_queue.append((sm, sna, "outside", f"lb-cf:{rna or sm[:8]}"))
                progressed = True
                if len(artist_queue) >= int(max_artists * 0.75):
                    break
        if not progressed:
            break

    # Priority C: library artist MBIDs from quodlibet_tracks (deep_cut Bandcamp/SoundCloud exclusives)
    for r in con.execute(
        "SELECT DISTINCT q.mb_artist_id, t.artist FROM quodlibet_tracks q "
        "JOIN tracks t ON t.id=q.track_id WHERE q.mb_artist_id IS NOT NULL AND q.mb_artist_id != ''"
    ):
        if len(artist_queue) >= max_artists:
            break
        mbid = str(r["mb_artist_id"]).strip().splitlines()[0].strip().lower()
        if mbid and mbid not in seen_mbid:
            seen_mbid.add(mbid)
            artist_queue.append((mbid, r["artist"] or "", "deep_cut", f"mb-artist:{r['artist'] or mbid[:8]}"))

    for mbid, aname, bucket, qpref in artist_queue[:max_artists]:
        queried_artists += 1
        info = mb.artist_url_rels(mbid)
        if not info:
            continue
        disp = (info.get("name") or aname or "").strip()
        urls = mb.extract_streaming_urls(info.get("relations", []))
        for plat in ("bandcamp", "soundcloud"):
            for u in urls[plat]:
                if u in seen_urls:
                    continue
                seen_urls.add(u)
                pages.append({
                    "url": u,
                    "platform": plat,
                    "seed_name": disp,
                    "bucket": bucket,
                    "query": f"{qpref}:{plat}",
                })
                if disp:
                    edges.append((norm_artist(disp), f"url_{plat}", u.casefold(), 1.0, "mb_url_rel"))
        if queried_artists % 40 == 0:
            log.info(
                "mb url-rels %d/%d artists -> %d pages (bc=%d sc=%d)",
                queried_artists,
                min(len(artist_queue), max_artists),
                len(pages),
                sum(1 for p in pages if p["platform"] == "bandcamp"),
                sum(1 for p in pages if p["platform"] == "soundcloud"),
            )

    if edges:
        save_graph_edges(con, edges)

    stats = {
        "queried_labels": queried_labels,
        "queried_artists": queried_artists,
        "pages_found": len(pages),
        "bandcamp_pages": sum(1 for p in pages if p["platform"] == "bandcamp"),
        "soundcloud_pages": sum(1 for p in pages if p["platform"] == "soundcloud"),
    }
    return pages, stats


def enumerate_ytdlp_page(
    url: str,
    *,
    max_tracks: int = 8,
    timeout_s: int = 35,
    ytdlp_bin: str = "yt-dlp",
    nice: int = 10,
    runner=subprocess.run,
) -> tuple[list[dict], str | None]:
    """Politely enumerate tracks from a public Bandcamp/SoundCloud page via `yt-dlp --flat-playlist`.

    Returns (entries, skip_reason). On 403/429/CAPTCHA/timeout, skips cleanly without retry/bypass.
    """
    target = url.rstrip("/")
    # For SoundCloud artist pages, append /tracks if bare profile URL so flat-playlist lists tracks directly
    if "soundcloud.com/" in target.casefold() and target.count("/") == 3:
        target = f"{target}/tracks"
    cmd = [
        "nice", "-n", str(nice),
        ytdlp_bin,
        "--flat-playlist",
        "--dump-single-json",
        "--no-warnings",
        "--quiet",
        "--playlist-end", str(max_tracks),
        target,
    ]
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return [], "timeout"
    except OSError as e:
        return [], f"os_error:{e}"

    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        if _is_gated_error(err):
            log.info("skipping gated/blocked endpoint %s (%s)", target, err[:120])
            return [], "gated"
        return [], f"rc={proc.returncode}"

    raw = (proc.stdout or "").strip()
    if not raw:
        return [], "empty"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [], "bad_json"

    raw_entries = data.get("entries") if isinstance(data, dict) else None
    if raw_entries is None and isinstance(data, dict) and data.get("webpage_url"):
        raw_entries = [data]
    if not raw_entries:
        return [], "no_entries"

    page_artist = _clean_page_artist(data.get("uploader") or data.get("channel") or data.get("title") or "")
    out: list[dict] = []
    album_urls: list[str] = []
    for e in raw_entries[:max_tracks]:
        if not isinstance(e, dict):
            continue
        t_url = e.get("webpage_url") or e.get("url")
        if not t_url or not str(t_url).startswith("http"):
            continue
        t_url_s = str(t_url)
        # Bandcamp artist/label pages list /album/... entries alongside /track/...; unwrap albums cleanly
        if "bandcamp.com/album/" in t_url_s.casefold():
            album_urls.append(t_url_s)
            continue
        dur = e.get("duration")
        if dur is not None and (float(dur) < 30 or float(dur) > 900):
            continue
        title = (e.get("track") or e.get("title") or "").strip()
        artist = _clean_page_artist(e.get("artist") or e.get("uploader") or e.get("creator") or page_artist or "")
        # Bandcamp flat-playlist /track/<slug> entries often omit title; derive placeholder from URL slug
        if not title and "bandcamp.com/track/" in t_url_s.casefold():
            slug = t_url_s.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").strip()
            title = slug
        if not artist and "bandcamp.com/" in t_url_s.casefold():
            host = t_url_s.split("://", 1)[-1].split("/", 1)[0]
            artist = host.split(".")[0]
        # Bandcamp/SoundCloud titles often look like "Artist - Track Title",
        # but guard against structural prefixes like "Part 1 - Dawn", "Act II - Finale", "01 - Intro".
        if " - " in title and (not artist or norm_artist(artist) == norm_artist(page_artist)):
            a_part, t_part = title.split(" - ", 1)
            a_s, t_s = a_part.strip(), t_part.strip()
            is_section_prefix = bool(
                re.match(
                    r"^(?:(?:part|pt\.?|act|movement|mov\.?|chapter|ch\.?|vol\.?|volume|side|disc|disk|cd|track|no\.?|#)\s*[\w.-]*|\d+|[ivxlcdm]+)$",
                    a_s,
                    re.IGNORECASE,
                )
            )
            if len(a_s) >= 2 and len(t_s) >= 2 and not is_section_prefix:
                artist, title = a_s, t_s
        if not artist or not title:
            continue
        out.append({
            "url": t_url_s,
            "artist": artist,
            "title": title,
            "album": (e.get("album") or data.get("title") or None),
            "duration": float(dur) if dur else None,
        })
    # Unwrap up to 2 Bandcamp albums if needed to fill max_tracks
    for alb_u in album_urls[:2]:
        if len(out) >= max_tracks:
            break
        sub_entries, _ = enumerate_ytdlp_page(
            alb_u, max_tracks=max(1, max_tracks - len(out)), timeout_s=timeout_s,
            ytdlp_bin=ytdlp_bin, nice=nice, runner=runner,
        )
        out.extend(sub_entries)
    return out[:max_tracks], None


def harvest_ytdlp_underground(
    cfg: Config,
    pages: list[dict],
    *,
    target_tracks: int = 2000,
    max_tracks_per_page: int = 6,
    per_artist: int = 4,
    workers: int = 6,
    timeout_s: int = 50,
) -> dict:
    """Enumerate Bandcamp/SoundCloud pages and resolve tracks directly via yt-dlp into 3x15s opus chunks."""
    ytdlp_bin = shutil.which(cfg.get("harvest.ytdlp_bin", "yt-dlp"))
    if not ytdlp_bin:
        return {"ok": 0, "failed": 0, "error": "yt-dlp not found"}

    con = connect(cfg.path("paths.db"))
    heard = HeardIndex(con)
    existing_pairs: set[tuple[str, str]] = {
        (r[0], r[1]) for r in con.execute("SELECT norm_artist, norm_title FROM candidates WHERE norm_artist != ''")
    }
    art_cnt: Counter[str] = Counter(
        r[0] for r in con.execute("SELECT norm_artist FROM candidates WHERE bucket != 'history' AND norm_artist != ''")
    )

    # Phase 1: enumerate pages politely in parallel
    track_jobs: list[dict] = []
    skipped_reasons: Counter[str] = Counter()
    seen_urls: set[str] = set()
    nice = int(cfg.get("audio.nice", 10))

    def _enum(p: dict):
        entries, reason = enumerate_ytdlp_page(
            p["url"], max_tracks=max_tracks_per_page, timeout_s=35, ytdlp_bin=ytdlp_bin, nice=nice
        )
        return p, entries, reason

    with ThreadPoolExecutor(max_workers=min(4, max(1, workers))) as ex:
        futs = [ex.submit(_enum, p) for p in pages]
        for idx, fut in enumerate(as_completed(futs), 1):
            p, entries, reason = fut.result()
            if reason:
                skipped_reasons[reason] += 1
                continue
            for e in entries:
                if e["url"] in seen_urls:
                    continue
                na, nt = norm_artist(e["artist"]), norm_title(e["title"])
                if not na or not nt or heard.heard(e["artist"], e["title"]) or (na, nt) in existing_pairs:
                    continue
                if p["bucket"] == "outside":
                    cand_arts = split_artists(e["artist"]) or [na]
                    if any(a in heard.heard_artists for a in cand_arts):
                        continue
                if art_cnt[na] >= per_artist:
                    continue
                seen_urls.add(e["url"])
                existing_pairs.add((na, nt))
                art_cnt[na] += 1
                track_jobs.append({
                    **e,
                    "bucket": p["bucket"],
                    "query": p["query"],
                    "platform": p["platform"],
                })
                if len(track_jobs) >= target_tracks:
                    break
            if idx % 25 == 0 or idx == len(pages):
                log.info("enumerated %d/%d underground pages -> %d track jobs", idx, len(pages), len(track_jobs))
            if len(track_jobs) >= target_tracks:
                break

    # Phase 2: download + chunk directly via resolve_ytdlp(..., url=job["url"])
    chunks_dir = cfg.path("paths.chunks_dir")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    by_source: Counter[str] = Counter()
    t0 = time.time()
    now = time.time()

    def _dl(job: dict):
        slug = hashlib.sha1(job["url"].encode()).hexdigest()[:14]
        prefix = chunks_dir / f"ug_{slug}"
        res = resolve_ytdlp(
            job["artist"],
            job["title"],
            cfg,
            out_prefix=prefix,
            url=job["url"],
            timeout_s=timeout_s,
            min_duration=30,
            max_duration=720,
            verify_match=False,
        )
        return job, res

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_dl, j) for j in track_jobs[:target_tracks]]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                job, res = fut.result()
            except Exception as e:  # noqa: BLE001
                fail += 1
                log.debug("underground yt-dlp worker error: %s", e)
                continue
            if res is None or not res.chunks or len(res.chunks) != 3:
                fail += 1
                continue
            na, nt = norm_artist(res.artist), norm_title(res.title)
            cur = con.execute(
                "INSERT OR IGNORE INTO candidates "
                "(source, source_id, bucket, query, artist, title, album, duration, link, "
                "preview_url, preview_path, norm_artist, norm_title, harvested_at, audio_kind) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    res.source,
                    res.source_id,
                    job["bucket"],
                    job["query"],
                    res.artist,
                    res.title,
                    res.album or job.get("album"),
                    res.duration or job.get("duration"),
                    res.link or job["url"],
                    None,
                    res.preview_path,
                    na,
                    nt,
                    now,
                    "full_3x15s",
                ),
            )
            if cur.rowcount > 0:
                cid = int(cur.lastrowid)
                # Rename chunks to canonical c{cid:06d}_{k}.opus so manifest/cleanup is uniform
                canon_paths = []
                for ch in res.chunks:
                    src_p = Path(ch["path"])
                    dst_p = chunks_dir / f"c{cid:06d}_{ch['k']}.opus"
                    if src_p.exists():
                        os.replace(src_p, dst_p)
                    canon_paths.append(str(dst_p))
                    con.execute(
                        "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?)",
                        ("candidate", cid, ch["k"], ch["start"], ch["kind"], str(dst_p), ch["energy"]),
                    )
                peak_p = canon_paths[1] if len(canon_paths) > 1 else canon_paths[0]
                con.execute("UPDATE candidates SET preview_path=? WHERE id=?", (peak_p, cid))
                ok += 1
                by_source[res.source] += 1
            else:
                # clean up duplicate temp chunks
                for ch in res.chunks:
                    Path(ch["path"]).unlink(missing_ok=True)
            if idx % 25 == 0 or idx == len(futs):
                con.commit()
                rate = idx / max(time.time() - t0, 1e-6)
                log.info(
                    "underground yt-dlp %d/%d (ok=%d fail=%d, %.1f/min, sources=%s)",
                    idx, len(futs), ok, fail, rate * 60.0, dict(by_source),
                )

    con.commit()
    con.close()
    return {
        "pages_attempted": len(pages),
        "jobs_enumerated": len(track_jobs),
        "skipped_pages": dict(skipped_reasons),
        "ok": ok,
        "failed": fail,
        "by_source": dict(by_source),
        "seconds": round(time.time() - t0, 1),
    }


def resolve_unresolved_ytdlp(
    cfg: Config,
    *,
    limit: int = 2500,
    workers: int = 6,
    timeout_s: int = 50,
    prefer_soundcloud: bool = False,
) -> dict:
    """Resolve candidates that have NO chunks yet (e.g. musicbrainz, listenbrainz_cf) via yt-dlp -> 3x15s opus."""
    if not shutil.which(cfg.get("harvest.ytdlp_bin", "yt-dlp")):
        return {"ok": 0, "failed": 0, "error": "yt-dlp not found"}

    chunks_dir = cfg.path("paths.chunks_dir")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.path("paths.db"))
    rows = con.execute(
        "SELECT c.id, c.source, c.artist, c.title, c.link, c.preview_path "
        "FROM candidates c "
        "WHERE c.bucket != 'history' "
        "AND (c.preview_url IS NULL OR c.preview_url = '') "
        "AND NOT EXISTS (SELECT 1 FROM chunks ch WHERE ch.item_type='candidate' AND ch.item_id=c.id) "
        "ORDER BY c.id ASC LIMIT ?",
        (limit,),
    ).fetchall()
    tasks = [dict(r) for r in rows if r["artist"] and r["title"]]

    ok = fail = 0
    by_source: Counter[str] = Counter()
    t0 = time.time()

    def _work(row: dict):
        cid = int(row["id"])
        prefix = chunks_dir / f"c{cid:06d}"
        res = resolve_ytdlp(
            row["artist"],
            row["title"],
            cfg,
            out_prefix=prefix,
            url=None,
            timeout_s=timeout_s,
            min_duration=30,
            max_duration=720,
            verify_match=True,
        )
        return cid, row, res

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_work, r) for r in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                cid, row, res = fut.result()
            except Exception as e:  # noqa: BLE001
                fail += 1
                log.debug("unresolved yt-dlp worker error: %s", e)
                continue
            if res is None or not res.chunks or len(res.chunks) != 3:
                fail += 1
                continue
            for ch in res.chunks:
                con.execute(
                    "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?)",
                    ("candidate", cid, ch["k"], ch["start"], ch["kind"], ch["path"], ch["energy"]),
                )
            # Preserve canonical (source, source_id) UNIQUE identity; do NOT mutate `source` in place.
            con.execute(
                "UPDATE candidates SET audio_kind='full_3x15s', "
                "duration=COALESCE(?, duration), preview_path=?, link=COALESCE(?, link) WHERE id=?",
                (res.duration, res.preview_path, res.link, cid),
            )
            ok += 1
            by_source[res.source] += 1
            if idx % 25 == 0 or idx == len(tasks):
                con.commit()
                rate = idx / max(time.time() - t0, 1e-6)
                log.info(
                    "unresolved yt-dlp %d/%d (ok=%d fail=%d, %.1f/min, sources=%s)",
                    idx, len(tasks), ok, fail, rate * 60.0, dict(by_source),
                )

    con.commit()
    con.close()
    return {
        "attempted": len(tasks),
        "ok": ok,
        "failed": fail,
        "by_source": dict(by_source),
        "seconds": round(time.time() - t0, 1),
    }


def download_and_chunk_previews(
    cfg: Config,
    *,
    limit: int | None = None,
    workers: int = 12,
    timeout_s: float = 25.0,
) -> dict:
    """Download 30s Deezer/iTunes previews for unchunked candidates into temp files, immediately slice into
    3x15s `.opus` chunks in `data/chunks/`, and delete the temporary mp3 so disk stays lean."""
    chunks_dir = cfg.path("paths.chunks_dir")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    sr = int(cfg.get("audio.sample_rate", 24000))
    chunk_s = float(cfg.get("audio.chunk_seconds", 15))
    bitrate = str(cfg.get("audio.opus_bitrate", "32k"))
    nice = int(cfg.get("audio.nice", 10))
    ua = cfg.get("harvest.user_agent", "eigenrhythm/0.5 (+https://github.com/)")

    con = connect(cfg.path("paths.db"))
    q = (
        "SELECT c.id, c.preview_url, c.source, c.source_id "
        "FROM candidates c "
        "WHERE c.preview_url IS NOT NULL AND c.preview_url != '' "
        "AND NOT EXISTS (SELECT 1 FROM chunks ch WHERE ch.item_type='candidate' AND ch.item_id=c.id) "
        "ORDER BY c.id DESC"
    )
    if limit is not None:
        q += f" LIMIT {int(limit)}"
    tasks = [dict(r) for r in con.execute(q).fetchall()]
    if not tasks:
        con.close()
        return {"attempted": 0, "ok": 0, "failed": 0, "seconds": 0.0}

    ok = fail = 0
    t0 = time.time()
    dz_base = cfg.get("harvest.deezer_base", "https://api.deezer.com")
    from eigenrhythm.harvest.previews import Http
    dz_http = Http(ua, min_interval=0.11)

    def _work(row: dict):
        cid = int(row["id"])
        url = row["preview_url"]
        prefix = chunks_dir / f"c{cid:06d}"
        with tempfile.TemporaryDirectory(prefix="eigenrhythm_prev_") as tmpdir:
            tmp_audio = Path(tmpdir) / "preview.bin"
            try:
                with httpx.Client(timeout=timeout_s, headers={"User-Agent": ua}, follow_redirects=True) as client:
                    r = client.get(url)
                    # Deezer preview URLs carry short-lived HMAC tokens; refresh via rate-limited /track/{id} on 403
                    if r.status_code == 403 and row.get("source") == "deezer" and row.get("source_id"):
                        tr = dz_http.json(f"{dz_base}/track/{row['source_id']}")
                        fresh = (tr or {}).get("preview")
                        if fresh:
                            r = client.get(fresh)
                    if r.status_code != 200 or len(r.content) < 4096:
                        return cid, None
                    tmp_audio.write_bytes(r.content)
                chunks = pack_item(
                    str(tmp_audio), str(prefix), sr=sr, chunk_s=chunk_s, bitrate=bitrate, nice=nice, preview=True
                )
                return cid, chunks
            except Exception:  # noqa: BLE001
                return cid, None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_work, r) for r in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            cid, chunks = fut.result()
            if not chunks or len(chunks) != 3:
                fail += 1
            else:
                for ch in chunks:
                    con.execute(
                        "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?)",
                        ("candidate", cid, ch["k"], ch["start"], ch["kind"], ch["path"], ch["energy"]),
                    )
                peak_p = chunks[1]["path"]
                con.execute(
                    "UPDATE candidates SET preview_path=?, audio_kind=COALESCE(audio_kind, 'preview_30s') WHERE id=?",
                    (peak_p, cid),
                )
                ok += 1
            if idx % 200 == 0 or idx == len(tasks):
                con.commit()
                rate = idx / max(time.time() - t0, 1e-6)
                log.info(
                    "preview->chunk %d/%d (ok=%d fail=%d, %.0f/min)",
                    idx, len(tasks), ok, fail, rate * 60.0,
                )

    con.commit()
    con.close()
    return {
        "attempted": len(tasks),
        "ok": ok,
        "failed": fail,
        "seconds": round(time.time() - t0, 1),
    }
