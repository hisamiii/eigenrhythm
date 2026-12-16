"""Stage 1: Wide-Genre Multi-Genre Underground Corpus & 1,000-User Harvester (`bench_underground_1k`).

Builds a strictly low-popularity, wide-genre underground discovery benchmark under
`data/bench_underground_1k/` (100% isolated from `data/bench_p6/` and `data/library.db`):
  - Popularity ceiling: `5 <= lb_listeners_15d <= 250` in the 15-day ListenBrainz dump AND
    Deezer `nb_fan < 100,000` when present on Deezer (+ mainstream denylist safeguard).
  - Genre balance: 6 broad macro-genres classified via MusicBrainz `artist.tar.xz` community
    tags (+ Deezer/iTunes fallback), strictly capped so NO single macro-genre exceeds 25%.
  - Target catalog: `15,000-20,000` verified underground tracks (`>= 8,000` unique artists) with
    `3x10s` mono 48 kHz `.opus` chunks from multi-source previews (Deezer, iTunes, SoundCloud).
  - Users: `1,000` held-out benchmark ListenBrainz users (each with `>= 20` matched tracks and
    `>= 10` unique artists in the catalog), strictly disjoint (`0/1,000` overlap asserted) from
    all remaining external LB users saved to `external_lb_underground.npz`.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import httpx
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    httpx = None  # type: ignore[assignment]
import numpy as np
try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    fuzz = None  # type: ignore[assignment]

from eigenrhythm.audio.chunks import choose_sections, decode_mono, encode_opus
from eigenrhythm.bench.corpus import DZ_BASE, PoliteClient, valid_mbid
from eigenrhythm.bench.external_lb_cf import (
    _dict_counters_to_csr,
    discover_latest_fullexport_listens_url,
    discover_recent_daily_dumps,
)
from eigenrhythm.bench.underground_1k import DEFAULT_BENCH_DIR, MACRO_GENRES
from eigenrhythm.bench.underground_1k.genres import (
    MAINSTREAM_DENYLIST,
    build_mb_artist_genre_index,
)
from eigenrhythm.textnorm import norm_artist, norm_title, version_tokens

log = logging.getLogger(__name__)

ITUNES_SEARCH_URL = "https://itunes.apple.com/search"
CHUNK_SR = 48000
CHUNK_S = 10.0
CHUNK_BITRATE = "32k"

MIN_LB_LISTENERS_15D = 5
MAX_LB_LISTENERS_15D = 250
ULTRA_UG_MAX_LISTENERS = 40
MAX_DEEZER_FANS = 100_000


# ---------------------------------------------------------------------------
# SQLite Schema
# ---------------------------------------------------------------------------


def init_ug1k_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=60.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS catalog_tracks (
            track_id INTEGER PRIMARY KEY AUTOINCREMENT,
            norm_artist TEXT NOT NULL,
            norm_title TEXT NOT NULL,
            artist TEXT NOT NULL,
            title TEXT NOT NULL,
            recording_mbid TEXT,
            artist_mbid TEXT,
            macro_genre TEXT NOT NULL,
            pop_tier TEXT NOT NULL,
            lb_artist_listeners INTEGER DEFAULT 0,
            lb_track_listeners INTEGER DEFAULT 0,
            lb_track_plays INTEGER DEFAULT 0,
            audio_source TEXT DEFAULT '',
            deezer_track_id INTEGER DEFAULT 0,
            deezer_artist_id INTEGER DEFAULT 0,
            deezer_nb_fan INTEGER DEFAULT -1,
            deezer_rank INTEGER DEFAULT 0,
            itunes_track_id INTEGER DEFAULT 0,
            soundcloud_url TEXT DEFAULT '',
            preview_url TEXT DEFAULT '',
            resolve_status TEXT DEFAULT 'pending',
            chunk_status TEXT DEFAULT 'pending',
            UNIQUE(norm_artist, norm_title)
        );
        CREATE INDEX IF NOT EXISTS idx_ug_cat_artist ON catalog_tracks(norm_artist);
        CREATE INDEX IF NOT EXISTS idx_ug_cat_resolve ON catalog_tracks(resolve_status);
        CREATE INDEX IF NOT EXISTS idx_ug_cat_chunk ON catalog_tracks(chunk_status);
        CREATE INDEX IF NOT EXISTS idx_ug_cat_genre ON catalog_tracks(macro_genre);

        CREATE TABLE IF NOT EXISTS artist_deezer_meta (
            norm_artist TEXT PRIMARY KEY,
            deezer_artist_id INTEGER DEFAULT 0,
            deezer_name TEXT DEFAULT '',
            nb_fan INTEGER DEFAULT -1,
            status TEXT DEFAULT 'pending'
        );

        CREATE TABLE IF NOT EXISTS users (
            user_name TEXT PRIMARY KEY,
            genre_bucket TEXT NOT NULL,
            matched_listens INTEGER DEFAULT 0,
            matched_tracks INTEGER DEFAULT 0,
            matched_artists INTEGER DEFAULT 0,
            span_days REAL DEFAULT 0.0,
            max_artist_share REAL DEFAULT 0.0,
            is_api_subset INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS user_listens (
            user_name TEXT NOT NULL,
            ts INTEGER NOT NULL,
            track_id INTEGER NOT NULL,
            PRIMARY KEY (user_name, ts, track_id)
        );
        CREATE INDEX IF NOT EXISTS idx_ug_ul_user ON user_listens(user_name, ts);
        CREATE INDEX IF NOT EXISTS idx_ug_ul_track ON user_listens(track_id);
        """
    )
    con.commit()
    return con


# ---------------------------------------------------------------------------
# Step 1: Download & Scan 15-Day ListenBrainz Incremental Dumps
# ---------------------------------------------------------------------------


def download_lb_daily_dumps(bench_dir: Path, *, n_days: int = 15, max_workers: int = 4) -> list[Path]:
    """Download the latest `n_days` ListenBrainz daily incremental dumps to `tmp_lb_dumps/`."""
    dump_dir = bench_dir / "tmp_lb_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = dump_dir / "urls.json"
    if manifest_p.exists():
        urls = json.loads(manifest_p.read_text())
    else:
        urls = discover_recent_daily_dumps(n_days=n_days, min_mb=100)
        manifest_p.write_text(json.dumps(urls, indent=2))

    log.info("preparing %d ListenBrainz daily dumps in %s", len(urls), dump_dir)

    def _dl_one(url: str) -> Path:
        fname = url.rsplit("/", 1)[-1]
        dst = dump_dir / fname
        if dst.exists() and dst.stat().st_size > 50_000_000:
            return dst
        tmp = dump_dir / f".part_{fname}"
        for attempt in range(4):
            try:
                subprocess.run(
                    [
                        "curl", "-sSL", "--fail", "--retry", "3",
                        "--connect-timeout", "30", "--max-time", "600",
                        "-o", str(tmp), url,
                    ],
                    check=True,
                )
                if tmp.exists() and tmp.stat().st_size > 50_000_000:
                    os.replace(tmp, dst)
                    log.info("  downloaded %s (%.1f MB)", fname, dst.stat().st_size / 1e6)
                    return dst
            except Exception as e:  # noqa: BLE001
                log.warning("download %s attempt %d failed: %s", fname, attempt + 1, e)
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"failed to download {url}")

    paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_dl_one, u) for u in urls]
        for fut in as_completed(futs):
            paths.append(fut.result())
    paths.sort()
    return paths


def _scan_artist_users_one_dump(dump_path_str: str) -> dict[str, set[str]]:
    """Worker: extract `{norm_artist: set(user_name_lower)}` from one local `.tar.zst` dump."""
    p_zstd = subprocess.Popen(["zstdcat", dump_path_str], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p_tar = subprocess.Popen(
        ["tar", "-xO", "--wildcards", "*/listens/*"],
        stdin=p_zstd.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=1024 * 1024,
    )
    assert p_zstd.stdout is not None and p_tar.stdout is not None
    p_zstd.stdout.close()

    na_cache: dict[str, str] = {}
    art_users: dict[str, set[str]] = defaultdict(set)
    loads = json.loads
    try:
        for line in p_tar.stdout:
            if not line or line[0] != 123:
                continue
            try:
                ev = loads(line)
            except ValueError:
                continue
            u_raw = ev.get("user_name")
            tm = ev.get("track_metadata")
            if not u_raw or not isinstance(tm, dict):
                continue
            a_raw = tm.get("artist_name")
            if not isinstance(a_raw, str) or not a_raw:
                continue
            na = na_cache.get(a_raw)
            if na is None:
                na = norm_artist(a_raw)
                if len(na_cache) < 400_000:
                    na_cache[a_raw] = na
            if na:
                art_users[na].add(u_raw.strip().lower())
    finally:
        p_tar.stdout.close()
        for p in (p_tar, p_zstd):
            try:
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                p.kill()
    return dict(art_users)


def scan_lb_artist_popularity(
    bench_dir: Path,
    dump_paths: list[Path],
    *,
    min_listeners: int = MIN_LB_LISTENERS_15D,
    max_listeners: int = MAX_LB_LISTENERS_15D,
    max_workers: int = 5,
) -> dict[str, int]:
    """Compute exact 15-day global listener counts and return underground artists in `[min, max]`."""
    cache_p = bench_dir / "stage1_underground_artists.json"
    if cache_p.exists() and cache_p.stat().st_size > 1000:
        data = json.loads(cache_p.read_text())
        log.info("reusing cached 15-day underground artists: %d artists", len(data["artists"]))
        return data["artists"]

    t0 = time.time()
    merged: dict[str, set[str]] = defaultdict(set)
    all_users: set[str] = set()
    with ProcessPoolExecutor(max_workers=min(max_workers, len(dump_paths))) as ex:
        for i, res in enumerate(ex.map(_scan_artist_users_one_dump, [str(p) for p in dump_paths]), 1):
            for na, uset in res.items():
                merged[na].update(uset)
                all_users.update(uset)
            log.info(
                "  pass 1a dump %d/%d merged (%.1fs): %d total artists, %d unique LB users",
                i, len(dump_paths), time.time() - t0, len(merged), len(all_users),
            )

    n_total = len(merged)
    n_over = 0
    n_under = 0
    n_deny = 0
    ug_artists: dict[str, int] = {}
    for na, uset in merged.items():
        cnt = len(uset)
        if na in MAINSTREAM_DENYLIST:
            n_deny += 1
            continue
        if cnt < min_listeners:
            n_under += 1
        elif cnt > max_listeners:
            n_over += 1
        else:
            ug_artists[na] = cnt

    summary = {
        "total_artists_15d": n_total,
        "total_unique_users_15d": len(all_users),
        "excluded_mainstream_over_max": n_over,
        "excluded_denylist": n_deny,
        "excluded_under_min": n_under,
        "underground_pool_count": len(ug_artists),
        "min_listeners": min_listeners,
        "max_listeners": max_listeners,
        "artists": ug_artists,
    }
    tmp = cache_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary))
    os.replace(tmp, cache_p)
    log.info(
        "pass 1a done in %.1fs: %d underground artists [%d..%d] (excluded %d mainstream >%d, %d denylist, %d <%d)",
        time.time() - t0, len(ug_artists), min_listeners, max_listeners, n_over, max_listeners, n_deny, n_under, min_listeners,
    )
    return ug_artists


def _scan_ug_tracks_one_dump(args: tuple[str, set[str]]) -> dict:
    """Worker: scan one local `.tar.zst` dump strictly for `allowed_artists`, returning track stats."""
    dump_path_str, allowed_artists = args
    p_zstd = subprocess.Popen(["zstdcat", dump_path_str], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p_tar = subprocess.Popen(
        ["tar", "-xO", "--wildcards", "*/listens/*"],
        stdin=p_zstd.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=1024 * 1024,
    )
    assert p_zstd.stdout is not None and p_tar.stdout is not None
    p_zstd.stdout.close()

    na_cache: dict[str, str] = {}
    nt_cache: dict[str, str] = {}
    # (na, nt) -> [set_of_users, n_plays, raw_a, raw_t, rec_mbid, art_mbid]
    tracks: dict[tuple[str, str], list] = {}
    loads = json.loads

    try:
        for line in p_tar.stdout:
            if not line or line[0] != 123:
                continue
            try:
                ev = loads(line)
            except ValueError:
                continue
            u_raw = ev.get("user_name")
            tm = ev.get("track_metadata")
            if not u_raw or not isinstance(tm, dict):
                continue
            a_raw = tm.get("artist_name")
            if not isinstance(a_raw, str) or not a_raw:
                continue
            na = na_cache.get(a_raw)
            if na is None:
                na = norm_artist(a_raw)
                if len(na_cache) < 400_000:
                    na_cache[a_raw] = na
            if na not in allowed_artists:
                continue
            t_raw = tm.get("track_name")
            if not isinstance(t_raw, str) or not t_raw:
                continue
            nt = nt_cache.get(t_raw)
            if nt is None:
                nt = norm_title(t_raw)
                if len(nt_cache) < 400_000:
                    nt_cache[t_raw] = nt
            if not nt or len(nt) < 2:
                continue

            u = u_raw.strip().lower()
            key = (na, nt)
            rec = tracks.get(key)
            if rec is None:
                add = tm.get("additional_info") if isinstance(tm.get("additional_info"), dict) else {}
                rmb = valid_mbid(add.get("recording_mbid")) or ""
                amb_list = add.get("artist_mbids") or []
                amb = valid_mbid(amb_list[0]) if isinstance(amb_list, list) and amb_list else ""
                tracks[key] = [{u}, 1, a_raw, t_raw, rmb, amb]
            else:
                rec[0].add(u)
                rec[1] += 1
                if not rec[4]:
                    add = tm.get("additional_info") if isinstance(tm.get("additional_info"), dict) else {}
                    rmb = valid_mbid(add.get("recording_mbid"))
                    if rmb:
                        rec[4] = rmb
    finally:
        p_tar.stdout.close()
        for p in (p_tar, p_zstd):
            try:
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                p.kill()
    return tracks


def select_balanced_underground_candidates(
    bench_dir: Path,
    dump_paths: list[Path],
    ug_artists: dict[str, int],
    mb_genres: dict[str, dict],
    *,
    target_candidates_per_genre: int = 3800,
    ultra_ug_share: float = 0.42,
    max_tracks_per_artist_ultra: int = 2,
    max_tracks_per_artist_indie: int = 2,
    max_workers: int = 5,
) -> int:
    """Scan underground tracks across 15 LB dumps and seed `catalog_tracks` balanced across 6 genres."""
    db_path = bench_dir / "corpus.sqlite"
    con = init_ug1k_db(db_path)
    existing = int(con.execute("SELECT COUNT(*) FROM catalog_tracks").fetchone()[0])
    if existing >= 15000:
        log.info("catalog_tracks already populated with %d candidates; skipping selection", existing)
        con.close()
        return existing

    # Restrict strictly to underground artists classified into one of the 6 macro-genres
    classified = {na: info for na, info in mb_genres.items() if na in ug_artists}
    g_art_counts = Counter(info["macro_genre"] for info in classified.values())
    log.info("classified underground artists (5..250 listeners): %d total | %s", len(classified), dict(g_art_counts))

    t0 = time.time()
    allowed_set = set(classified.keys())
    merged_tracks: dict[tuple[str, str], list] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(dump_paths))) as ex:
        worker_args = [(str(p), allowed_set) for p in dump_paths]
        for i, res in enumerate(ex.map(_scan_ug_tracks_one_dump, worker_args), 1):
            for key, rec in res.items():
                cur = merged_tracks.get(key)
                if cur is None:
                    merged_tracks[key] = rec
                else:
                    cur[0].update(rec[0])
                    cur[1] += rec[1]
                    if not cur[4] and rec[4]:
                        cur[4] = rec[4]
                    if not cur[5] and rec[5]:
                        cur[5] = rec[5]
            log.info(
                "  pass 1b dump %d/%d merged (%.1fs): %d underground tracks",
                i, len(dump_paths), time.time() - t0, len(merged_tracks),
            )

    # Bucket candidate tracks by (macro_genre, pop_tier)
    buckets: dict[tuple[str, str], list[tuple[int, int, str, str, list]]] = defaultdict(list)
    for (na, nt), rec in merged_tracks.items():
        n_tr_u = len(rec[0])
        if n_tr_u < 2:
            continue  # require >=2 distinct listeners so track is a real shared discovery item
        info = classified[na]
        mg = info["macro_genre"]
        a_list = ug_artists[na]
        tier = "ultra_underground" if a_list <= ULTRA_UG_MAX_LISTENERS else "indie_underground"
        buckets[(mg, tier)].append((n_tr_u, rec[1], na, nt, rec))

    # Select balanced candidates per genre and tier with strict max tracks/artist
    selected: list[dict] = []
    art_track_counts: Counter[str] = Counter()
    genre_selected: Counter[str] = Counter()
    tier_selected: Counter[str] = Counter()
    user_proj_tracks: dict[str, set[int]] = defaultdict(set)
    user_proj_artists: dict[str, set[str]] = defaultdict(set)

    for mg in MACRO_GENRES:
        ultra_quota = round(target_candidates_per_genre * ultra_ug_share)
        indie_quota = target_candidates_per_genre - ultra_quota

        for tier, quota, cap_per_art in (
            ("indie_underground", indie_quota, max_tracks_per_artist_indie),
            ("ultra_underground", ultra_quota, max_tracks_per_artist_ultra),
        ):
            items = buckets.get((mg, tier), [])
            items.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
            picked = 0
            for n_tr_u, n_plays, na, nt, rec in items:
                if picked >= quota:
                    break
                if art_track_counts[na] >= cap_per_art:
                    continue
                art_track_counts[na] += 1
                idx_tmp = len(selected)
                info = classified[na]
                selected.append(
                    {
                        "norm_artist": na,
                        "norm_title": nt,
                        "artist": rec[2],
                        "title": rec[3],
                        "recording_mbid": rec[4],
                        "artist_mbid": rec[5] or info.get("mbid", ""),
                        "macro_genre": mg,
                        "pop_tier": tier,
                        "lb_artist_listeners": int(ug_artists[na]),
                        "lb_track_listeners": int(n_tr_u),
                        "lb_track_plays": int(n_plays),
                    }
                )
                for u in rec[0]:
                    user_proj_tracks[u].add(idx_tmp)
                    user_proj_artists[u].add(na)
                picked += 1
                genre_selected[mg] += 1
                tier_selected[tier] += 1

        # If either tier came up slightly short, top up from the other tier (still strictly <=250 listeners)
        if genre_selected[mg] < target_candidates_per_genre:
            for tier, cap_per_art in (("indie_underground", 3), ("ultra_underground", 3)):
                items = buckets.get((mg, tier), [])
                items.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
                seen_pairs = {(s["norm_artist"], s["norm_title"]) for s in selected}
                for n_tr_u, n_plays, na, nt, rec in items:
                    if genre_selected[mg] >= target_candidates_per_genre:
                        break
                    if (na, nt) in seen_pairs or art_track_counts[na] >= cap_per_art:
                        continue
                    art_track_counts[na] += 1
                    seen_pairs.add((na, nt))
                    idx_tmp = len(selected)
                    info = classified[na]
                    selected.append(
                        {
                            "norm_artist": na,
                            "norm_title": nt,
                            "artist": rec[2],
                            "title": rec[3],
                            "recording_mbid": rec[4],
                            "artist_mbid": rec[5] or info.get("mbid", ""),
                            "macro_genre": mg,
                            "pop_tier": tier,
                            "lb_artist_listeners": int(ug_artists[na]),
                            "lb_track_listeners": int(n_tr_u),
                            "lb_track_plays": int(n_plays),
                        }
                    )
                    for u in rec[0]:
                        user_proj_tracks[u].add(idx_tmp)
                        user_proj_artists[u].add(na)
                    genre_selected[mg] += 1
                    tier_selected[tier] += 1

    proj_qual_20 = sum(
        1 for u, ts in user_proj_tracks.items() if len(ts) >= 20 and len(user_proj_artists[u]) >= 10
    )
    proj_qual_25 = sum(
        1 for u, ts in user_proj_tracks.items() if len(ts) >= 25 and len(user_proj_artists[u]) >= 12
    )
    log.info(
        "selected %d candidate underground tracks (%d unique artists) | genres=%s | tiers=%s | projected 15d users (>=20tr/10art=%d, >=25tr/12art=%d)",
        len(selected), len(art_track_counts), dict(genre_selected), dict(tier_selected), proj_qual_20, proj_qual_25,
    )

    with con:
        con.executemany(
            """
            INSERT OR IGNORE INTO catalog_tracks
            (norm_artist, norm_title, artist, title, recording_mbid, artist_mbid,
             macro_genre, pop_tier, lb_artist_listeners, lb_track_listeners, lb_track_plays)
            VALUES (:norm_artist, :norm_title, :artist, :title, :recording_mbid, :artist_mbid,
                    :macro_genre, :pop_tier, :lb_artist_listeners, :lb_track_listeners, :lb_track_plays)
            """,
            selected,
        )
    total = int(con.execute("SELECT COUNT(*) FROM catalog_tracks").fetchone()[0])
    con.close()
    return total


# ---------------------------------------------------------------------------
# Step 2: Multi-Source Parallel Audio Preview Resolution & 3x10s Opus Packing
# ---------------------------------------------------------------------------


def _match_track_from_list(
    want_title: str,
    want_vtoks: frozenset[str],
    dz_tracks: list[dict],
) -> dict | None:
    best = None
    best_sc = 0.0
    for tr in dz_tracks:
        if not tr.get("preview"):
            continue
        t_raw = tr.get("title") or ""
        nt = norm_title(t_raw)
        if not nt:
            continue
        if want_vtoks != version_tokens(t_raw):
            continue
        sc = float(fuzz.token_sort_ratio(want_title, nt))
        if sc > best_sc:
            best_sc = sc
            best = tr
    return best if (best is not None and best_sc >= 78.0) else None


def resolve_deezer_stage(
    bench_dir: Path,
    *,
    max_workers: int = 8,
    min_interval: float = 0.105,
    max_fans: int = MAX_DEEZER_FANS,
    target_resolved_per_genre: int = 2850,
) -> dict:
    """Resolve underground catalog via Deezer artist lookup (strict `nb_fan < 100k`) + top-50 tracks."""
    db_path = bench_dir / "corpus.sqlite"
    con = init_ug1k_db(db_path)

    already_by_g = Counter(
        r[0] for r in con.execute("SELECT macro_genre FROM catalog_tracks WHERE resolve_status='resolved'")
    )
    rows = con.execute(
        """
        SELECT track_id, norm_artist, norm_title, artist, title, lb_track_listeners, macro_genre
        FROM catalog_tracks
        WHERE resolve_status = 'pending'
        ORDER BY lb_track_listeners DESC, track_id ASC
        """
    ).fetchall()
    if not rows:
        con.close()
        return {"pending": 0}

    by_artist: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_artist[r["norm_artist"]].append(dict(r))

    cached_art = {
        r["norm_artist"]: dict(r)
        for r in con.execute("SELECT * FROM artist_deezer_meta")
    }
    # Round-robin artists across the 6 macro-genres (highest listener tracks first in each genre)
    by_g_art: dict[str, list[str]] = defaultdict(list)
    for na, tlist in by_artist.items():
        by_g_art[tlist[0]["macro_genre"]].append(na)
    for alist in by_g_art.values():
        alist.sort(key=lambda a: -max(x["lb_track_listeners"] for x in by_artist[a]))
    artists_todo: list[str] = []
    max_len = max((len(v) for v in by_g_art.values()), default=0)
    for i in range(max_len):
        for g in MACRO_GENRES:
            if i < len(by_g_art[g]):
                artists_todo.append(by_g_art[g][i])
    log.info(
        "Deezer resolution: %d unique artists covering %d pending tracks (target %d resolved/genre)",
        len(artists_todo), len(rows), target_resolved_per_genre,
    )

    dz = PoliteClient(min_interval=min_interval, timeout=18.0)
    t0 = time.time()
    g_lock = threading.Lock()
    g_res: Counter[str] = Counter(already_by_g)

    def _resolve_one_artist(na: str) -> tuple[str, dict | None, list[tuple]]:
        tracks = by_artist[na]
        mg = tracks[0]["macro_genre"]
        with g_lock:
            if g_res[mg] >= target_resolved_per_genre:
                return na, None, []
        raw_artist = tracks[0]["artist"]
        meta = cached_art.get(na)
        if meta is None:
            d = dz.get_json(f"{DZ_BASE}/search/artist", params={"q": raw_artist, "limit": 5})
            cands = (d or {}).get("data") or []
            picked = None
            best_s = 0.0
            for c in cands:
                cn = norm_artist(c.get("name") or "")
                sc = float(fuzz.token_sort_ratio(na, cn)) if cn else 0.0
                if sc > best_s:
                    best_s = sc
                    picked = c
            if picked is None or best_s < 85.0:
                meta = {"norm_artist": na, "deezer_artist_id": 0, "deezer_name": "", "nb_fan": -1, "status": "not_found"}
            else:
                nb_fan = int(picked.get("nb_fan") or 0)
                st = "rejected_mainstream" if nb_fan >= max_fans else "ok"
                meta = {
                    "norm_artist": na,
                    "deezer_artist_id": int(picked["id"]),
                    "deezer_name": picked.get("name") or "",
                    "nb_fan": nb_fan,
                    "status": st,
                }

        updates: list[tuple] = []
        if meta["status"] == "rejected_mainstream":
            for tr in tracks:
                updates.append(("rejected_mainstream", "", 0, meta["deezer_artist_id"], meta["nb_fan"], 0, "", tr["track_id"]))
            return na, meta, updates

        if meta["status"] != "ok" or not meta["deezer_artist_id"]:
            for tr in tracks:
                updates.append(("miss_deezer", "", 0, 0, -1, 0, "", tr["track_id"]))
            return na, meta, updates

        top_d = dz.get_json(f"{DZ_BASE}/artist/{meta['deezer_artist_id']}/top", params={"limit": 50})
        top_list = (top_d or {}).get("data") or []
        n_hit = 0
        for tr in tracks:
            hit = _match_track_from_list(tr["norm_title"], version_tokens(tr["title"]), top_list)
            if hit is not None:
                n_hit += 1
                updates.append(
                    (
                        "resolved",
                        "deezer",
                        int(hit.get("id") or 0),
                        meta["deezer_artist_id"],
                        meta["nb_fan"],
                        int(hit.get("rank") or 0),
                        str(hit.get("preview") or ""),
                        tr["track_id"],
                    )
                )
            else:
                updates.append(("miss_deezer", "", 0, meta["deezer_artist_id"], meta["nb_fan"], 0, "", tr["track_id"]))
        if n_hit:
            with g_lock:
                g_res[mg] += n_hit
        return na, meta, updates

    done_a = 0
    n_res = 0
    n_rej = 0
    n_miss = 0
    batch_art: list[dict] = []
    batch_upd: list[tuple] = []

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_resolve_one_artist, na) for na in artists_todo]
            for fut in as_completed(futs):
                try:
                    _na, meta, upds = fut.result()
                except Exception as e:  # noqa: BLE001
                    log.debug("deezer artist resolve err: %s", e)
                    continue
                done_a += 1
                if meta is None:
                    continue
                batch_art.append(meta)
                batch_upd.extend(upds)
                for u in upds:
                    if u[0] == "resolved":
                        n_res += 1
                    elif u[0] == "rejected_mainstream":
                        n_rej += 1
                    else:
                        n_miss += 1
                if len(batch_art) >= 250 or done_a == len(artists_todo):
                    with con:
                        con.executemany(
                            """
                            INSERT OR REPLACE INTO artist_deezer_meta
                            (norm_artist, deezer_artist_id, deezer_name, nb_fan, status)
                            VALUES (:norm_artist, :deezer_artist_id, :deezer_name, :nb_fan, :status)
                            """,
                            batch_art,
                        )
                        con.executemany(
                            """
                            UPDATE catalog_tracks
                            SET resolve_status=?, audio_source=?, deezer_track_id=?,
                                deezer_artist_id=?, deezer_nb_fan=?, deezer_rank=?, preview_url=?
                            WHERE track_id=?
                            """,
                            batch_upd,
                        )
                    batch_art.clear()
                    batch_upd.clear()
                    el = time.time() - t0
                    log.info(
                        "  Deezer artists %d/%d (%.1fm): resolved=%d, rejected_mainstream=%d, miss=%d | by_g=%s",
                        done_a, len(artists_todo), el / 60.0, n_res, n_rej, n_miss, dict(g_res),
                    )
        if batch_art or batch_upd:
            with con:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO artist_deezer_meta
                    (norm_artist, deezer_artist_id, deezer_name, nb_fan, status)
                    VALUES (:norm_artist, :deezer_artist_id, :deezer_name, :nb_fan, :status)
                    """,
                    batch_art,
                )
                con.executemany(
                    """
                    UPDATE catalog_tracks
                    SET resolve_status=?, audio_source=?, deezer_track_id=?,
                        deezer_artist_id=?, deezer_nb_fan=?, deezer_rank=?, preview_url=?
                    WHERE track_id=?
                    """,
                    batch_upd,
                )
    finally:
        dz.close()
        con.close()

    return {"resolved_deezer": n_res, "rejected_mainstream": n_rej, "miss_deezer": n_miss}


def resolve_itunes_fallback(
    bench_dir: Path,
    *,
    max_queries: int = 2200,
    min_interval: float = 0.28,
) -> dict:
    """Resolve Deezer misses via iTunes Search API (polite pacing, graceful stop on rate limit)."""
    db_path = bench_dir / "corpus.sqlite"
    con = init_ug1k_db(db_path)

    # Prioritize genres that currently have fewest resolved tracks
    genre_counts = Counter(
        r[0] for r in con.execute("SELECT macro_genre FROM catalog_tracks WHERE resolve_status='resolved'")
    )
    rows = con.execute(
        """
        SELECT track_id, norm_artist, norm_title, artist, title, macro_genre, lb_track_listeners
        FROM catalog_tracks
        WHERE resolve_status = 'miss_deezer'
        ORDER BY lb_track_listeners DESC, track_id ASC
        """
    ).fetchall()
    # Sort so underrepresented genres go first, preserving highest listener priority within each genre
    ordered = sorted(
        rows,
        key=lambda r: (genre_counts[r["macro_genre"]], -int(r["lb_track_listeners"] or 0), int(r["track_id"])),
    )[:max_queries]
    if not ordered:
        con.close()
        return {"resolved_itunes": 0}

    log.info("iTunes fallback: querying up to %d Deezer-missed underground tracks", len(ordered))
    client = httpx.Client(timeout=15.0, headers={"User-Agent": "eigenrhythm-ug1k/0.7"})
    n_ok = 0
    n_miss = 0
    n_429 = 0
    batch_upd: list[tuple] = []
    t0 = time.time()

    try:
        for i, r in enumerate(ordered, 1):
            time.sleep(min_interval)
            q = f"{r['artist']} {r['title']}"
            try:
                resp = client.get(
                    ITUNES_SEARCH_URL,
                    params={"term": q, "media": "music", "entity": "song", "limit": 5},
                )
            except httpx.HTTPError:
                n_miss += 1
                continue
            if resp.status_code in (403, 429):
                n_429 += 1
                if n_429 >= 6:
                    log.warning("iTunes rate limit hit (%d times); stopping iTunes fallback gracefully", n_429)
                    break
                time.sleep(4.0 * n_429)
                continue
            if resp.status_code != 200:
                n_miss += 1
                continue
            n_429 = max(0, n_429 - 1)
            try:
                data = resp.json()
            except ValueError:
                n_miss += 1
                continue

            want_a = r["norm_artist"]
            want_t = r["norm_title"]
            want_vt = version_tokens(r["title"])
            best = None
            best_sc = 0.0
            for cand in data.get("results") or []:
                prev = cand.get("previewUrl") or ""
                if not prev:
                    continue
                ca = norm_artist(cand.get("artistName") or "")
                ct_raw = cand.get("trackName") or ""
                ct = norm_title(ct_raw)
                if not ca or not ct:
                    continue
                if want_vt != version_tokens(ct_raw):
                    continue
                a_s = float(fuzz.token_sort_ratio(want_a, ca))
                t_s = float(fuzz.token_sort_ratio(want_t, ct))
                if a_s < 80.0 or t_s < 78.0:
                    continue
                sc = 0.45 * a_s + 0.55 * t_s
                if sc > best_sc:
                    best_sc = sc
                    best = cand

            if best is not None and best_sc >= 80.0:
                batch_upd.append(
                    ("resolved", "itunes", int(best.get("trackId") or 0), str(best["previewUrl"]), r["track_id"])
                )
                n_ok += 1
            else:
                batch_upd.append(("miss_itunes", "", 0, "", r["track_id"]))
                n_miss += 1

            if i % 150 == 0 or i == len(ordered):
                with con:
                    con.executemany(
                        """
                        UPDATE catalog_tracks
                        SET resolve_status=?, audio_source=?, itunes_track_id=?, preview_url=?
                        WHERE track_id=?
                        """,
                        batch_upd,
                    )
                batch_upd.clear()
                log.info(
                    "  iTunes fallback %d/%d (%.1fm): resolved=%d, miss=%d",
                    i, len(ordered), (time.time() - t0) / 60.0, n_ok, n_miss,
                )
    finally:
        if batch_upd:
            with con:
                con.executemany(
                    """
                    UPDATE catalog_tracks
                    SET resolve_status=?, audio_source=?, itunes_track_id=?, preview_url=?
                    WHERE track_id=?
                    """,
                    batch_upd,
                )
        client.close()
        con.close()

    return {"resolved_itunes": n_ok, "miss_itunes": n_miss}


def _pack_audio_file_to_chunks(src_path: Path, chunks_dir: Path, track_id: int, is_preview: bool) -> bool:
    """Decode audio file to 48 kHz mono and write 3x10s `.opus` chunks (`u{tid:06d}_{0,1,2}.opus`)."""
    try:
        y = decode_mono(src_path, CHUNK_SR, nice=5, max_seconds=45 if is_preview else 300)
    except Exception:  # noqa: BLE001
        return False
    if len(y) < int(CHUNK_SR * 8.0):
        return False
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms < 1e-4:
        return False

    dur = len(y) / CHUNK_SR
    n = round(CHUNK_S * CHUNK_SR)
    if is_preview or dur <= CHUNK_S * 3.2:
        span = max(dur - CHUNK_S, 0.0)
        starts = [span * 0.0, span * 0.5, span * 1.0]
    else:
        secs = choose_sections(y, CHUNK_SR, CHUNK_S)
        starts = [s[0] for s in secs]

    written: list[Path] = []
    try:
        for k, st in enumerate(starts):
            a = max(0, round(st * CHUNK_SR))
            seg = y[a : a + n]
            if len(seg) < n:
                seg = np.pad(seg, (0, n - len(seg)))
            out_p = chunks_dir / f"u{track_id:06d}_{k}.opus"
            encode_opus(seg, CHUNK_SR, out_p, CHUNK_BITRATE, nice=5)
            written.append(out_p)
        return len(written) == 3 and all(p.exists() and p.stat().st_size > 1000 for p in written)
    except Exception:  # noqa: BLE001
        for p in written:
            p.unlink(missing_ok=True)
        return False


def fetch_soundcloud_fallback(
    bench_dir: Path,
    *,
    target_sc_tracks: int = 1200,
    max_attempts: int = 2400,
    max_workers: int = 6,
) -> dict:
    """Fetch ultra-underground tracks absent from Deezer/iTunes via SoundCloud `yt-dlp scsearch1:`."""
    db_path = bench_dir / "corpus.sqlite"
    chunks_dir = bench_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    con = init_ug1k_db(db_path)

    already_sc = int(
        con.execute("SELECT COUNT(*) FROM catalog_tracks WHERE audio_source='soundcloud' AND chunk_status='ok'").fetchone()[0]
    )
    if already_sc >= target_sc_tracks:
        con.close()
        return {"packed_soundcloud": already_sc}

    genre_counts = Counter(
        r[0] for r in con.execute("SELECT macro_genre FROM catalog_tracks WHERE resolve_status='resolved'")
    )
    rows = con.execute(
        """
        SELECT track_id, norm_artist, norm_title, artist, title, macro_genre, pop_tier
        FROM catalog_tracks
        WHERE resolve_status IN ('miss_deezer', 'miss_itunes')
          AND chunk_status = 'pending'
        ORDER BY (CASE WHEN pop_tier='ultra_underground' THEN 0 ELSE 1 END),
                 lb_track_listeners DESC, track_id ASC
        """
    ).fetchall()
    # Balance across macro-genres, favoring underrepresented ones
    ordered = sorted(rows, key=lambda r: (genre_counts[r["macro_genre"]], r["pop_tier"] != "ultra_underground"))[:max_attempts]
    if not ordered:
        con.close()
        return {"packed_soundcloud": already_sc}

    log.info("SoundCloud yt-dlp fallback: target=%d from up to %d ultra-underground misses", target_sc_tracks, len(ordered))
    stop_flag = threading.Event()
    ok_lock = threading.Lock()
    ok_cnt = [already_sc]

    def _fetch_one_sc(r_dict: dict) -> tuple[int, str, str]:
        if stop_flag.is_set():
            return r_dict["track_id"], "skipped", ""
        tid = int(r_dict["track_id"])
        want_a = r_dict["norm_artist"]
        want_t = r_dict["norm_title"]
        query = f"scsearch2:{r_dict['artist']} {r_dict['title']}"

        try:
            probe = subprocess.run(
                ["yt-dlp", "--dump-single-json", "--no-warnings", "--flat-playlist", query],
                check=False, capture_output=True, text=True, timeout=18,
            )
            if probe.returncode != 0 or not probe.stdout:
                return tid, "miss_sc", ""
            d = json.loads(probe.stdout)
            entries = d.get("entries") or [d]
        except Exception:  # noqa: BLE001
            return tid, "miss_sc", ""

        picked_url = ""
        best_sc = 0.0
        for e in entries:
            if not isinstance(e, dict):
                continue
            dur = float(e.get("duration") or 0)
            if dur < 25.0 or dur > 900.0:
                continue
            et_raw = str(e.get("title") or "")
            eu_raw = str(e.get("uploader") or "")
            combo = f"{norm_artist(eu_raw)} {norm_title(et_raw)}"
            want_combo = f"{want_a} {want_t}"
            t_sim = float(fuzz.partial_ratio(want_t, norm_title(et_raw)))
            c_sim = float(fuzz.token_set_ratio(want_combo, combo))
            if t_sim >= 76.0 and c_sim >= 74.0:
                sc = 0.5 * t_sim + 0.5 * c_sim
                url = str(e.get("webpage_url") or e.get("url") or "")
                if url and sc > best_sc:
                    best_sc = sc
                    picked_url = url

        if not picked_url:
            return tid, "miss_sc", ""

        with tempfile.TemporaryDirectory() as td:
            out_tpl = os.path.join(td, "sc.%(ext)s")
            try:
                dl = subprocess.run(
                    [
                        "yt-dlp", "--no-playlist", "--no-warnings", "-q",
                        "-f", "bestaudio[ext=m4a]/bestaudio[ext=mp3]/bestaudio/best",
                        "-o", out_tpl, picked_url,
                    ],
                    check=False, capture_output=True, text=True, timeout=30,
                )
                if dl.returncode != 0:
                    return tid, "miss_sc", ""
                files = [Path(td) / f for f in os.listdir(td) if not f.endswith(".part")]
                if not files:
                    return tid, "miss_sc", ""
                # Use identical 30s preview chunking protocol as Deezer/iTunes to avoid full-track domain confound
                ok = _pack_audio_file_to_chunks(files[0], chunks_dir, tid, is_preview=True)
                if not ok:
                    return tid, "miss_sc", ""
            except Exception:  # noqa: BLE001
                return tid, "miss_sc", ""

        with ok_lock:
            ok_cnt[0] += 1
            if ok_cnt[0] >= target_sc_tracks:
                stop_flag.set()
        return tid, "ok", picked_url

    t0 = time.time()
    batch_upd: list[tuple] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_one_sc, dict(r)) for r in ordered]
        for fut in as_completed(futs):
            tid, st, url = fut.result()
            done += 1
            if st == "ok":
                batch_upd.append(("resolved", "soundcloud", url, "ok", tid))
            elif st == "miss_sc":
                batch_upd.append(("miss_sc", "", "", "failed", tid))
            if done % 100 == 0 or done == len(ordered):
                if batch_upd:
                    with con:
                        con.executemany(
                            """
                            UPDATE catalog_tracks
                            SET resolve_status=?, audio_source=?, soundcloud_url=?, chunk_status=?
                            WHERE track_id=?
                            """,
                            batch_upd,
                        )
                    batch_upd.clear()
                log.info(
                    "  SoundCloud fallback %d/%d (%.1fm): packed=%d/%d",
                    done, len(ordered), (time.time() - t0) / 60.0, ok_cnt[0], target_sc_tracks,
                )
    if batch_upd:
        with con:
            con.executemany(
                """
                UPDATE catalog_tracks
                SET resolve_status=?, audio_source=?, soundcloud_url=?, chunk_status=?
                WHERE track_id=?
                """,
                batch_upd,
            )
    con.close()
    return {"packed_soundcloud": ok_cnt[0]}


def _download_and_pack_one_preview(args: tuple[int, str, str]) -> tuple[int, bool]:
    """Worker: download 30s preview URL to temp file and pack into 3x10s `.opus` chunks."""
    tid, url, chunks_dir_str = args
    chunks_dir = Path(chunks_dir_str)
    if all((chunks_dir / f"u{tid:06d}_{k}.opus").exists() for k in range(3)):
        return tid, True
    if not url:
        return tid, False
    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            for attempt in range(3):
                try:
                    r = client.get(url)
                    if r.status_code == 200 and len(r.content) > 10_000:
                        tmp_path.write_bytes(r.content)
                        ok = _pack_audio_file_to_chunks(tmp_path, chunks_dir, tid, is_preview=True)
                        return tid, ok
                    if r.status_code in (403, 404, 410):
                        return tid, False
                except Exception:  # noqa: BLE001
                    time.sleep(0.5 * (attempt + 1))
        return tid, False
    finally:
        tmp_path.unlink(missing_ok=True)


def pack_resolved_previews(bench_dir: Path, *, max_workers: int = 8, refresh_deezer_failed: bool = True) -> dict:
    """Download all resolved Deezer/iTunes previews (refreshing expired Deezer URLs just-in-time) and encode 3x10s `.opus` chunks."""
    db_path = bench_dir / "corpus.sqlite"
    chunks_dir = bench_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    con = init_ug1k_db(db_path)

    # Restore any previously pruned_balance rows whose 3 opus chunks exist on disk
    pruned_rows = con.execute("SELECT track_id FROM catalog_tracks WHERE chunk_status='pruned_balance'").fetchall()
    restored = [
        ("ok", int(r["track_id"]))
        for r in pruned_rows
        if all((chunks_dir / f"u{int(r['track_id']):06d}_{k}.opus").exists() for k in range(3))
    ]
    if restored:
        with con:
            con.executemany("UPDATE catalog_tracks SET chunk_status=? WHERE track_id=?", restored)
        log.info("restored %d already-chunked tracks from pruned_balance -> ok", len(restored))

    # 1. Non-Deezer (iTunes) pending previews (URLs don't expire)
    it_rows = con.execute(
        """
        SELECT track_id, preview_url
        FROM catalog_tracks
        WHERE resolve_status = 'resolved'
          AND audio_source != 'deezer'
          AND chunk_status = 'pending'
          AND preview_url != ''
        ORDER BY track_id
        """
    ).fetchall()
    n_ok = 0
    n_fail = 0
    if it_rows:
        args = [(int(r["track_id"]), str(r["preview_url"]), str(chunks_dir)) for r in it_rows]
        upd: list[tuple[str, int]] = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for tid, ok in ex.map(_download_and_pack_one_preview, args, chunksize=4):
                upd.append(("ok" if ok else "failed", tid))
                if ok:
                    n_ok += 1
                else:
                    n_fail += 1
        with con:
            con.executemany("UPDATE catalog_tracks SET chunk_status=? WHERE track_id=?", upd)

    # 2. Deezer pending (and optionally expired/failed) tracks: fetch fresh preview URLs per artist and pack IMMEDIATELY!
    status_clause = "chunk_status IN ('pending', 'failed')" if refresh_deezer_failed else "chunk_status = 'pending'"
    dz_rows = con.execute(
        f"""
        SELECT track_id, deezer_track_id, deezer_artist_id, preview_url
        FROM catalog_tracks
        WHERE resolve_status = 'resolved'
          AND audio_source = 'deezer'
          AND {status_clause}
        ORDER BY deezer_artist_id, track_id
        """
    ).fetchall()
    if not dz_rows:
        con.close()
        return {"packed_previews": n_ok, "failed_previews": n_fail, "restored": len(restored)}

    by_dz_art: dict[int, list[dict]] = defaultdict(list)
    for r in dz_rows:
        tid = int(r["track_id"])
        if all((chunks_dir / f"u{tid:06d}_{k}.opus").exists() for k in range(3)):
            with con:
                con.execute("UPDATE catalog_tracks SET chunk_status='ok' WHERE track_id=?", (tid,))
            n_ok += 1
            continue
        by_dz_art[int(r["deezer_artist_id"])].append(dict(r))

    aids = sorted(by_dz_art.keys())
    tot_tracks = sum(len(v) for v in by_dz_art.values())
    log.info(
        "refreshing & immediately packing %d Deezer previews across %d unique artists (zero URL expiration)...",
        tot_tracks, len(aids),
    )
    t0 = time.time()
    dz = PoliteClient(min_interval=0.105, timeout=18.0)

    def _fetch_fresh_urls_for_artist(aid: int) -> list[tuple[int, str, str]]:
        tlist = by_dz_art[aid]
        want_ids = {int(x["deezer_track_id"]) for x in tlist}
        fresh: dict[int, str] = {}
        if aid > 0:
            top_d = dz.get_json(f"{DZ_BASE}/artist/{aid}/top", params={"limit": 50})
            for item in (top_d or {}).get("data") or []:
                dtid = int(item.get("id") or 0)
                if dtid in want_ids and item.get("preview"):
                    fresh[dtid] = str(item["preview"])
        out_jobs: list[tuple[int, str, str]] = []
        for x in tlist:
            dtid = int(x["deezer_track_id"])
            url = fresh.get(dtid, "")
            if not url and dtid > 0:
                td = dz.get_json(f"{DZ_BASE}/track/{dtid}")
                if td and td.get("preview"):
                    url = str(td["preview"])
            out_jobs.append((int(x["track_id"]), url, str(chunks_dir)))
        return out_jobs

    batch_upd: list[tuple[str, int]] = []
    done_tr = 0
    try:
        with (
            ThreadPoolExecutor(max_workers=8) as api_ex,
            ProcessPoolExecutor(max_workers=max_workers) as pack_ex,
        ):
            # Stream in chunks of 120 artists so downloaded URLs are always <15s old when packed!
            for i0 in range(0, len(aids), 120):
                chunk_aids = aids[i0 : i0 + 120]
                jobs: list[tuple[int, str, str]] = []
                futs = [api_ex.submit(_fetch_fresh_urls_for_artist, aid) for aid in chunk_aids]
                for fut in as_completed(futs):
                    try:
                        jobs.extend(fut.result())
                    except Exception as e:  # noqa: BLE001
                        log.debug("deezer refresh err: %s", e)
                for tid, ok in pack_ex.map(_download_and_pack_one_preview, jobs, chunksize=4):
                    done_tr += 1
                    if ok:
                        n_ok += 1
                        batch_upd.append(("ok", tid))
                    else:
                        n_fail += 1
                        batch_upd.append(("failed", tid))
                if batch_upd:
                    with con:
                        con.executemany("UPDATE catalog_tracks SET chunk_status=? WHERE track_id=?", batch_upd)
                    batch_upd.clear()
                el = time.time() - t0
                rate = done_tr / max(el, 1e-3)
                eta_m = (tot_tracks - done_tr) / max(rate, 1e-3) / 60.0
                log.info(
                    "  fresh-packed Deezer %d/%d tracks (%d/%d artists, %.1fm, eta=%.1fm): ok=%d, failed=%d",
                    done_tr, tot_tracks, min(i0 + 120, len(aids)), len(aids), el / 60.0, eta_m, n_ok, n_fail,
                )
    finally:
        dz.close()
        con.close()
    return {"packed_previews": n_ok, "failed_previews": n_fail, "restored": len(restored)}


def enforce_genre_balance_and_size(
    bench_dir: Path,
    *,
    max_total_tracks: int = 20_000,
    max_genre_share: float = 0.24,
) -> dict:
    """Enforce strict genre balance (`max_genre_share <= 0.25`) and target catalog size (`<= 20k`)."""
    db_path = bench_dir / "corpus.sqlite"
    con = init_ug1k_db(db_path)
    rows = con.execute(
        """
        SELECT track_id, macro_genre, norm_artist, lb_track_listeners, lb_track_plays
        FROM catalog_tracks
        WHERE chunk_status = 'ok'
        ORDER BY lb_track_listeners DESC, lb_track_plays DESC, track_id ASC
        """
    ).fetchall()
    by_g: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_g[r["macro_genre"]].append(dict(r))

    len(rows)
    # Iteratively compute per-genre cap so no genre exceeds max_genre_share and total <= max_total_tracks
    cap_per_g = {g: len(by_g[g]) for g in MACRO_GENRES}
    for _ in range(10):
        tot = sum(cap_per_g.values())
        if tot == 0:
            break
        limit_share = int(tot * max_genre_share)
        changed = False
        for g in MACRO_GENRES:
            if cap_per_g[g] > limit_share:
                cap_per_g[g] = limit_share
                changed = True
        if sum(cap_per_g.values()) > max_total_tracks:
            scale = max_total_tracks / float(sum(cap_per_g.values()))
            for g in MACRO_GENRES:
                cap_per_g[g] = int(cap_per_g[g] * scale)
            changed = True
        if not changed:
            break

    prune_ids: list[tuple[int]] = []
    for g in MACRO_GENRES:
        keep_n = cap_per_g[g]
        for r in by_g[g][keep_n:]:
            prune_ids.append((int(r["track_id"]),))

    if prune_ids:
        with con:
            con.executemany("UPDATE catalog_tracks SET chunk_status='pruned_balance' WHERE track_id=?", prune_ids)
        log.info("pruned %d excess tracks for strict genre balance (<= %.0f%%)", len(prune_ids), 100 * max_genre_share)

    final_rows = con.execute(
        "SELECT macro_genre, pop_tier, audio_source, norm_artist, lb_artist_listeners, deezer_nb_fan "
        "FROM catalog_tracks WHERE chunk_status='ok'"
    ).fetchall()
    con.close()

    n_final = len(final_rows)
    g_cnt = Counter(r["macro_genre"] for r in final_rows)
    t_cnt = Counter(r["pop_tier"] for r in final_rows)
    s_cnt = Counter(r["audio_source"] for r in final_rows)
    n_arts = len({r["norm_artist"] for r in final_rows})
    max_share = max((c / max(n_final, 1)) for c in g_cnt.values()) if g_cnt else 0.0
    max_lb = max((int(r["lb_artist_listeners"]) for r in final_rows), default=0)
    max_fan = max((int(r["deezer_nb_fan"]) for r in final_rows if int(r["deezer_nb_fan"]) >= 0), default=0)

    assert max_share <= 0.25, f"genre share exceeded 25%: {dict(g_cnt)}"
    assert max_lb <= MAX_LB_LISTENERS_15D, f"artist listener ceiling violated: {max_lb}"
    assert max_fan < MAX_DEEZER_FANS, f"Deezer fan ceiling violated: {max_fan}"

    out = {
        "n_tracks": n_final,
        "n_unique_artists": n_arts,
        "max_genre_share": round(max_share, 4),
        "genres": dict(g_cnt),
        "pop_tiers": dict(t_cnt),
        "audio_sources": dict(s_cnt),
        "max_lb_artist_listeners_15d": max_lb,
        "max_deezer_nb_fan": max_fan,
    }
    log.info("FINAL verified catalog stats: %s", json.dumps(out))
    return out


# ---------------------------------------------------------------------------
# Step 3: Pass 2 User Harvest (1,000 Benchmark Users + Disjoint External LB CSR)
# ---------------------------------------------------------------------------


def _match_verified_one_dump(args: tuple) -> dict:
    """Worker: match listens in one dump strictly to the final verified catalog."""
    dump_path_str, is_url, max_seconds, art_to_id, mbid_to_idx, at_to_idx = args
    t0 = time.time()
    if is_url:
        p_curl = subprocess.Popen(
            ["curl", "-sSL", "--retry", "3", "--connect-timeout", "30", dump_path_str],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        p_zstd = subprocess.Popen(["zstdcat"], stdin=p_curl.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p_curl.stdout.close()  # type: ignore[union-attr]
    else:
        p_curl = None
        p_zstd = subprocess.Popen(["zstdcat", dump_path_str], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    p_tar = subprocess.Popen(
        ["tar", "-xO", "--wildcards", "*/listens/*"],
        stdin=p_zstd.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1024 * 1024,
    )
    assert p_zstd.stdout is not None and p_tar.stdout is not None
    p_zstd.stdout.close()

    na_cache: dict[str, tuple[int, str]] = {}
    at_raw_cache: dict[tuple[str, str], int] = {}
    # user -> list of (ts, track_idx) for exact catalog matches
    user_events: dict[str, list[tuple[int, int]]] = defaultdict(list)
    user_artists: dict[str, Counter[int]] = defaultdict(Counter)
    n_lines = 0
    loads = json.loads

    try:
        for line in p_tar.stdout:
            if not line or line[0] != 123:
                continue
            n_lines += 1
            if max_seconds is not None and (n_lines & 65535) == 0 and (time.time() - t0) >= float(max_seconds):
                break
            try:
                ev = loads(line)
            except ValueError:
                continue
            u_raw = ev.get("user_name")
            tm = ev.get("track_metadata")
            if not u_raw or not isinstance(tm, dict):
                continue
            uname = u_raw.strip().lower()
            ts = int(ev.get("timestamp") or 0)

            t_idx: int | None = None
            add = tm.get("additional_info")
            if isinstance(add, dict):
                rmb = add.get("recording_mbid")
                if isinstance(rmb, str):
                    t_idx = mbid_to_idx.get(rmb.lower())

            a_raw = tm.get("artist_name")
            if isinstance(a_raw, str) and a_raw:
                ca = na_cache.get(a_raw)
                if ca is None:
                    na = norm_artist(a_raw)
                    aid = art_to_id.get(na, -1)
                    ca = (aid, na)
                    if len(na_cache) < 350_000:
                        na_cache[a_raw] = ca
                else:
                    aid, na = ca
                if aid >= 0:
                    user_artists[uname][aid] += 1
                    if t_idx is None:
                        t_raw = tm.get("track_name")
                        if isinstance(t_raw, str) and t_raw:
                            key_rt = (a_raw, t_raw)
                            hi = at_raw_cache.get(key_rt, -2)
                            if hi == -2:
                                nt = norm_title(t_raw)
                                hi = at_to_idx.get((na, nt), -1)
                                if len(at_raw_cache) < 400_000:
                                    at_raw_cache[key_rt] = hi
                            if hi >= 0:
                                t_idx = hi

            if t_idx is not None:
                user_events[uname].append((ts, t_idx))
    finally:
        p_tar.stdout.close()
        for p in [p_tar, p_zstd] + ([p_curl] if p_curl else []):
            try:
                if max_seconds is not None:
                    p.kill()
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                p.kill()

    return {
        "n_lines": n_lines,
        "user_events": dict(user_events),
        "user_artists": {u: dict(c) for u, c in user_artists.items()},
    }


def harvest_1000_users_and_external_lb(
    bench_dir: Path,
    dump_paths: list[Path],
    *,
    target_bench_users: int = 1000,
    min_tracks: int = 20,
    min_artists: int = 10,
    max_artist_share: float = 0.45,
    max_workers: int = 5,
    fullexport_supplement_s: float = 420.0,
) -> dict:
    """Match all listens to final verified catalog, select 1,000 benchmark users, and export disjoint external LB CSR."""
    db_path = bench_dir / "corpus.sqlite"
    con = init_ug1k_db(db_path)

    cat_rows = con.execute(
        """
        SELECT track_id, norm_artist, norm_title, recording_mbid, macro_genre
        FROM catalog_tracks
        WHERE chunk_status = 'ok'
        ORDER BY track_id ASC
        """
    ).fetchall()
    N = len(cat_rows)
    track_ids = [int(r["track_id"]) for r in cat_rows]
    track_genres = [str(r["macro_genre"]) for r in cat_rows]
    uniq_artists = sorted({str(r["norm_artist"]) for r in cat_rows})
    art_to_id = {a: i for i, a in enumerate(uniq_artists)}
    track_artist_id = np.array([art_to_id[str(r["norm_artist"])] for r in cat_rows], dtype=np.int32)

    mbid_to_idx: dict[str, int] = {}
    at_to_idx: dict[tuple[str, str], int] = {}
    for idx, r in enumerate(cat_rows):
        at_to_idx[(str(r["norm_artist"]), str(r["norm_title"]))] = idx
        mb = (r["recording_mbid"] or "").strip().lower()
        if mb:
            mbid_to_idx.setdefault(mb, idx)

    t0 = time.time()
    all_user_events: dict[str, list[tuple[int, int]]] = defaultdict(list)
    all_user_artists: dict[str, Counter[int]] = defaultdict(Counter)
    total_lines = 0

    worker_args = [(str(p), False, None, art_to_id, mbid_to_idx, at_to_idx) for p in dump_paths]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(dump_paths))) as ex:
        for i, res in enumerate(ex.map(_match_verified_one_dump, worker_args), 1):
            total_lines += res["n_lines"]
            for u, evs in res["user_events"].items():
                all_user_events[u].extend(evs)
            for u, c in res["user_artists"].items():
                all_user_artists[u].update(c)
            log.info(
                "  pass 2 dump %d/%d (%.1fs): %d users w/ track hits, %d users w/ artist hits",
                i, len(dump_paths), time.time() - t0, len(all_user_events), len(all_user_artists),
            )

    def _count_qualifying() -> list[dict]:
        qual: list[dict] = []
        for u, evs in all_user_events.items():
            if len(evs) < min_tracks or len(evs) > 20_000:
                continue
            # Deduplicate exact (ts, idx)
            uniq_evs = sorted(set(evs))
            tr_set = {idx for _, idx in uniq_evs}
            if len(tr_set) < min_tracks:
                continue
            art_cnt = Counter(int(track_artist_id[idx]) for _, idx in uniq_evs)
            if len(art_cnt) < min_artists:
                continue
            max_share = max(art_cnt.values()) / max(len(uniq_evs), 1)
            if max_share > max_artist_share:
                continue
            uniq_ts = {ts for ts, _ in uniq_evs}
            if len(uniq_ts) < 5:
                continue
            g_cnt = Counter(track_genres[idx] for _, idx in uniq_evs)
            dom_g = g_cnt.most_common(1)[0][0]
            span_d = (uniq_evs[-1][0] - uniq_evs[0][0]) / 86400.0
            qual.append(
                {
                    "user_name": u,
                    "genre_bucket": dom_g,
                    "matched_listens": len(uniq_evs),
                    "matched_tracks": len(tr_set),
                    "matched_artists": len(art_cnt),
                    "span_days": round(span_d, 2),
                    "max_artist_share": round(max_share, 4),
                    "events": uniq_evs,
                }
            )
        return qual

    qualifying = _count_qualifying()
    log.info("after 15 daily dumps: %d qualifying users (>= %d tracks, >= %d artists)", len(qualifying), min_tracks, min_artists)

    # If 15 daily dumps alone yielded < target_bench_users + 100, stream bounded fullexport supplement!
    if len(qualifying) < target_bench_users + 100:
        full_url = discover_latest_fullexport_listens_url()
        if full_url:
            log.info(
                "supplementing from ListenBrainz fullexport (up to %.0fs) to reach >= %d qualifying users...",
                fullexport_supplement_s, target_bench_users,
            )
            f_res = _match_verified_one_dump((full_url, True, fullexport_supplement_s, art_to_id, mbid_to_idx, at_to_idx))
            total_lines += f_res["n_lines"]
            for u, evs in f_res["user_events"].items():
                all_user_events[u].extend(evs)
            for u, c in f_res["user_artists"].items():
                all_user_artists[u].update(c)
            qualifying = _count_qualifying()
            log.info("after fullexport supplement: %d qualifying users", len(qualifying))

    if len(qualifying) < target_bench_users:
        raise RuntimeError(
            f"Only {len(qualifying)} qualifying users found (< {target_bench_users}); "
            "need more dumps or larger fullexport supplement."
        )

    # Stratified balanced selection of exactly `target_bench_users` across the 6 macro-genres!
    by_g: dict[str, list[dict]] = defaultdict(list)
    for q in qualifying:
        by_g[q["genre_bucket"]].append(q)
    for items_g in by_g.values():
        # Sort by balanced richness (unique artists + unique tracks, avoiding ultra-extreme bots)
        items_g.sort(key=lambda x: (-min(x["matched_artists"], 150), -min(x["matched_tracks"], 300), x["user_name"]))

    selected_users: list[dict] = []
    sel_names: set[str] = set()
    base_quota = target_bench_users // len(MACRO_GENRES)
    for g in MACRO_GENRES:
        take = by_g[g][:base_quota]
        for u in take:
            selected_users.append(u)
            sel_names.add(u["user_name"])

    # Fill remaining slots round-robin across genres that still have qualifying users
    rem_pools = {g: [u for u in by_g[g] if u["user_name"] not in sel_names] for g in MACRO_GENRES}
    idx_rr = 0
    while len(selected_users) < target_bench_users:
        added_any = False
        for g in MACRO_GENRES:
            if len(selected_users) >= target_bench_users:
                break
            if idx_rr < len(rem_pools[g]):
                u = rem_pools[g][idx_rr]
                selected_users.append(u)
                sel_names.add(u["user_name"])
                added_any = True
        idx_rr += 1
        if not added_any:
            break

    assert len(selected_users) == target_bench_users, f"expected {target_bench_users}, got {len(selected_users)}"
    bench_user_set = {u["user_name"] for u in selected_users}

    # Pick stratified 250-user commercial API evaluation subset (deterministic, genre-balanced)
    api_subset_names: set[str] = set()
    sel_by_g: dict[str, list[dict]] = defaultdict(list)
    for u in selected_users:
        sel_by_g[u["genre_bucket"]].append(u)
    api_target = 250
    per_g_api = api_target // len(MACRO_GENRES)
    for g in MACRO_GENRES:
        for u in sel_by_g[g][:per_g_api]:
            api_subset_names.add(u["user_name"])
    # Fill remainder to exact 250
    for u in selected_users:
        if len(api_subset_names) >= api_target:
            break
        api_subset_names.add(u["user_name"])

    # Write 1,000 benchmark users and their listens to SQLite
    with con:
        con.execute("DELETE FROM user_listens")
        con.execute("DELETE FROM users")
        con.executemany(
            """
            INSERT INTO users
            (user_name, genre_bucket, matched_listens, matched_tracks, matched_artists,
             span_days, max_artist_share, is_api_subset)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    u["user_name"], u["genre_bucket"], u["matched_listens"], u["matched_tracks"],
                    u["matched_artists"], u["span_days"], u["max_artist_share"],
                    1 if u["user_name"] in api_subset_names else 0,
                )
                for u in selected_users
            ],
        )
        listen_rows = [
            (u["user_name"], int(ts), int(track_ids[idx]))
            for u in selected_users
            for ts, idx in u["events"]
        ]
        con.executemany(
            "INSERT OR IGNORE INTO user_listens (user_name, ts, track_id) VALUES (?, ?, ?)",
            listen_rows,
        )
    con.close()

    # Build STRICTLY DISJOINT external LB CSR matrices (0/1,000 benchmark user overlap!)
    ext_tracks: dict[str, Counter[int]] = {}
    ext_artists: dict[str, Counter[int]] = {}
    for u, evs in all_user_events.items():
        if u in bench_user_set:
            continue
        # Deduplicate exact (ts, idx) events matching user_listens INSERT OR IGNORE
        c = Counter(idx for _, idx in set(evs))
        if len(c) >= 2:
            ext_tracks[u] = c
    for u, c in all_user_artists.items():
        if u in bench_user_set:
            continue
        if len(c) >= 2:
            ext_artists[u] = c

    ext_user_set = set(ext_tracks.keys()) | set(ext_artists.keys())
    overlap = bench_user_set & ext_user_set
    assert len(overlap) == 0, f"CRITICAL LEAKAGE: {len(overlap)} benchmark users in external LB!"

    t_users, t_ptr, t_idx, t_cnt = _dict_counters_to_csr(ext_tracks, min_items=2)
    a_users, a_ptr, a_idx, a_cnt = _dict_counters_to_csr(ext_artists, min_items=2)

    ext_path = bench_dir / "external_lb_underground.npz"
    ext_meta = {
        "n_tracks": N,
        "n_artists": len(uniq_artists),
        "n_bench_users_excluded": len(bench_user_set),
        "n_ext_track_users": len(t_users),
        "n_ext_artist_users": len(a_users),
        "n_ext_unique_users": len(ext_user_set),
        "n_track_interactions": len(t_idx),
        "n_artist_interactions": len(a_idx),
        "overlap_with_bench_users": 0,
        "total_lines_scanned": total_lines,
        "built_time": time.time(),
    }
    tmp_npz = ext_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        t_ptr=t_ptr, t_idx=t_idx, t_cnt=t_cnt,
        a_ptr=a_ptr, a_idx=a_idx, a_cnt=a_cnt,
        track_artist_id=track_artist_id,
        meta_json=np.frombuffer(json.dumps(ext_meta).encode("utf-8"), dtype=np.uint8),
    )
    os.replace(tmp_npz, ext_path)

    u_genre_dist = Counter(u["genre_bucket"] for u in selected_users)
    out = {
        "n_bench_users": len(selected_users),
        "n_api_subset_users": len(api_subset_names),
        "bench_user_genres": dict(u_genre_dist),
        "min_matched_tracks": min(u["matched_tracks"] for u in selected_users),
        "median_matched_tracks": int(np.median([u["matched_tracks"] for u in selected_users])),
        "min_matched_artists": min(u["matched_artists"] for u in selected_users),
        "median_matched_artists": int(np.median([u["matched_artists"] for u in selected_users])),
        "external_lb": ext_meta,
    }
    log.info("user & external LB harvest complete: %s", json.dumps(out))
    return out


# ---------------------------------------------------------------------------
# Full Stage 1 Orchestrator
# ---------------------------------------------------------------------------


def build_underground_1k_corpus(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    *,
    n_days: int = 15,
    target_candidates_per_genre: int = 3800,
    target_sc_tracks: int = 1200,
    cleanup_tmp_dumps: bool = True,
) -> dict:
    """Run complete Stage 1 harvest cleanly end-to-end (resumable at every step)."""
    t0 = time.time()
    bench_dir.mkdir(parents=True, exist_ok=True)

    dump_paths = download_lb_daily_dumps(bench_dir, n_days=n_days)
    ug_artists = scan_lb_artist_popularity(bench_dir, dump_paths)
    mb_genres = build_mb_artist_genre_index(
        bench_dir / "mb_artist_genres.json",
        target_norm_artists=set(ug_artists.keys()),
    )
    n_cand = select_balanced_underground_candidates(
        bench_dir, dump_paths, ug_artists, mb_genres,
        target_candidates_per_genre=target_candidates_per_genre,
    )
    dz_stats = resolve_deezer_stage(bench_dir)
    con_chk = init_ug1k_db(bench_dir / "corpus.sqlite")
    n_res_now = int(con_chk.execute("SELECT COUNT(*) FROM catalog_tracks WHERE resolve_status='resolved'").fetchone()[0])
    con_chk.close()
    it_stats = resolve_itunes_fallback(bench_dir) if n_res_now < 17_000 else {"skipped_already_resolved": n_res_now}
    pk_stats = pack_resolved_previews(bench_dir)
    con_chk = init_ug1k_db(bench_dir / "corpus.sqlite")
    n_ok_now = int(con_chk.execute("SELECT COUNT(*) FROM catalog_tracks WHERE chunk_status='ok'").fetchone()[0])
    con_chk.close()
    sc_stats = fetch_soundcloud_fallback(bench_dir, target_sc_tracks=target_sc_tracks) if n_ok_now < 16_500 else {"skipped_already_ok": n_ok_now}
    cat_stats = enforce_genre_balance_and_size(bench_dir)
    usr_stats = harvest_1000_users_and_external_lb(bench_dir, dump_paths)

    if cleanup_tmp_dumps:
        shutil.rmtree(bench_dir / "tmp_lb_dumps", ignore_errors=True)

    summary = {
        "wall_seconds": round(time.time() - t0, 1),
        "n_candidates_seeded": n_cand,
        "deezer": dz_stats,
        "itunes": it_stats,
        "previews_packed": pk_stats,
        "soundcloud": sc_stats,
        "catalog": cat_stats,
        "users": usr_stats,
    }
    (bench_dir / "corpus_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Stage 1 complete in %.1fm! Summary saved to %s", (time.time() - t0) / 60.0, bench_dir / "corpus_summary.json")
    return summary


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description="Build Phase 7b underground 1,000-user benchmark corpus")
    ap.add_argument("--dir", default=str(DEFAULT_BENCH_DIR))
    ap.add_argument("--n-days", type=int, default=15)
    ap.add_argument("--candidates-per-genre", type=int, default=3800)
    ap.add_argument("--target-sc-tracks", type=int, default=1200)
    ap.add_argument("--keep-tmp-dumps", action="store_true")
    args = ap.parse_args()
    res = build_underground_1k_corpus(
        Path(args.dir),
        n_days=args.n_days,
        target_candidates_per_genre=args.candidates_per_genre,
        target_sc_tracks=args.target_sc_tracks,
        cleanup_tmp_dumps=not args.keep_tmp_dumps,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
