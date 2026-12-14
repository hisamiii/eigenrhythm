"""Multi-genre 200+ user ListenBrainz benchmark corpus builder & Deezer 30s preview packer.

All data lives cleanly under `data/bench_p6/` so personal `data/library.db` and `data/embeddings_v2/`
are never touched. Every catalog track uses a homogeneous Deezer 30s preview (3x15s overlapping
opus chunks at 0 / 7.5 / 15s), eliminating preview-vs-full audio domain shift.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import httpx
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    httpx = None  # type: ignore[assignment]
try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    fuzz = None  # type: ignore[assignment]

from eigenrhythm.audio.chunks import pack_item
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)

UA = "eigenrhythm-bench/0.6 (+https://github.com/)"
LB_BASE = "https://api.listenbrainz.org/1"
MB_BASE = "https://musicbrainz.org/ws/2"
DZ_BASE = "https://api.deezer.com"
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)

# Balanced 6-macro-genre anchor artists (genre-agnostic sampling, NOT electronic-skewed)
GENRE_ANCHORS: dict[str, list[str]] = {
    "rock_indie": [
        "Radiohead",
        "Arctic Monkeys",
        "Pink Floyd",
        "Fleetwood Mac",
        "Nirvana",
        "Tame Impala",
        "Mitski",
        "Phoebe Bridgers",
        "The Strokes",
        "Beach House",
    ],
    "hiphop_rnb": [
        "Kendrick Lamar",
        "Tyler, the Creator",
        "Frank Ocean",
        "MF DOOM",
        "OutKast",
        "SZA",
        "J Dilla",
        "Erykah Badu",
        "Nas",
        "Run The Jewels",
    ],
    "pop": [
        "Taylor Swift",
        "Charli XCX",
        "Dua Lipa",
        "Björk",
        "Lana Del Rey",
        "Billie Eilish",
        "Carly Rae Jepsen",
        "The Weeknd",
        "Lorde",
        "Kate Bush",
    ],
    "electronic": [
        "Aphex Twin",
        "Daft Punk",
        "Boards of Canada",
        "Four Tet",
        "Burial",
        "Disclosure",
        "Bicep",
        "Porter Robinson",
        "Kraftwerk",
        "Floating Points",
    ],
    "metal_punk": [
        "Metallica",
        "Gojira",
        "Deftones",
        "Tool",
        "System of a Down",
        "Mastodon",
        "Opeth",
        "IDLES",
        "Turnstile",
        "Black Sabbath",
    ],
    "jazz_classical_world": [
        "Miles Davis",
        "John Coltrane",
        "Herbie Hancock",
        "Stevie Wonder",
        "Nina Simone",
        "Ryuichi Sakamoto",
        "Bad Bunny",
        "Rosalía",
        "Khruangbin",
        "Nujabes",
    ],
}


def valid_mbid(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().lower()
    return s if _UUID_RE.match(s) else None


class PoliteClient:
    """Thread-safe rate-limited HTTP client respecting Retry-After and X-RateLimit headers."""

    def __init__(self, min_interval: float = 0.35, timeout: float = 30.0, user_agent: str = UA):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_ts = 0.0
        self.client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    def _wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_ts)
            self._next_ts = slot + self.min_interval
        if slot > now:
            time.sleep(slot - now)

    def _backoff_until(self, seconds: float) -> None:
        with self._lock:
            self._next_ts = max(self._next_ts, time.monotonic() + seconds)

    def get_json(self, url: str, params: dict | None = None, tries: int = 5) -> dict | list | None:
        for attempt in range(tries):
            self._wait()
            try:
                r = self.client.get(url, params=params)
            except httpx.HTTPError as e:
                log.debug("http error %s: %s", url, e)
                time.sleep(1.0 + attempt)
                continue

            # Honor ListenBrainz rate-limit headers proactively
            rem = r.headers.get("x-ratelimit-remaining")
            rst = r.headers.get("x-ratelimit-reset-in")
            if rem is not None and rst is not None:
                try:
                    if int(rem) <= 2:
                        self._backoff_until(max(0.5, float(rst) + 0.3))
                except ValueError:
                    pass

            if r.status_code == 429 or r.status_code >= 500:
                wait = float(rst) + 0.5 if (rst and r.status_code == 429) else (1.5 * (2 ** attempt))
                self._backoff_until(min(wait, 20.0))
                time.sleep(min(wait, 20.0))
                continue
            if r.status_code == 204 or r.status_code == 404:
                return None
            if r.status_code != 200:
                log.debug("status %d for %s", r.status_code, url)
                return None
            try:
                data = r.json()
            except ValueError:
                return None
            # Deezer returns HTTP 200 with {"error": {"code": 4}} on quota exceeded
            if isinstance(data, dict) and isinstance(data.get("error"), dict):
                code = data["error"].get("code")
                if code == 4:
                    self._backoff_until(2.5)
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return None
            return data
        return None

    def close(self) -> None:
        self.client.close()


def init_bench_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=60.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            user_name TEXT PRIMARY KEY,
            genre_bucket TEXT NOT NULL,
            seed_source TEXT,
            raw_listens INTEGER DEFAULT 0,
            raw_artists INTEGER DEFAULT 0,
            span_days REAL DEFAULT 0.0,
            max_artist_share REAL DEFAULT 0.0,
            fetched INTEGER DEFAULT 0,
            accepted INTEGER DEFAULT 0,
            matched_listens INTEGER DEFAULT 0,
            matched_tracks INTEGER DEFAULT 0,
            matched_artists INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS raw_listens (
            user_name TEXT NOT NULL,
            ts INTEGER NOT NULL,
            artist TEXT NOT NULL,
            title TEXT NOT NULL,
            norm_artist TEXT NOT NULL,
            norm_title TEXT NOT NULL,
            recording_mbid TEXT,
            artist_mbid TEXT,
            PRIMARY KEY (user_name, ts, norm_artist, norm_title)
        );
        CREATE INDEX IF NOT EXISTS idx_raw_listens_user ON raw_listens(user_name, ts);
        CREATE INDEX IF NOT EXISTS idx_raw_listens_pair ON raw_listens(norm_artist, norm_title);

        CREATE TABLE IF NOT EXISTS catalog_tracks (
            track_id INTEGER PRIMARY KEY AUTOINCREMENT,
            norm_artist TEXT NOT NULL,
            norm_title TEXT NOT NULL,
            artist TEXT NOT NULL,
            title TEXT NOT NULL,
            recording_mbid TEXT,
            artist_mbid TEXT,
            n_users_raw INTEGER DEFAULT 0,
            n_plays_raw INTEGER DEFAULT 0,
            selection_tier TEXT,
            deezer_track_id INTEGER,
            deezer_artist_id INTEGER,
            deezer_rank INTEGER,
            duration_s INTEGER,
            preview_url TEXT,
            resolve_status TEXT DEFAULT 'pending',
            chunk_status TEXT DEFAULT 'pending',
            UNIQUE(norm_artist, norm_title)
        );
        CREATE INDEX IF NOT EXISTS idx_cat_resolve ON catalog_tracks(resolve_status);
        CREATE INDEX IF NOT EXISTS idx_cat_artist ON catalog_tracks(norm_artist);
        CREATE INDEX IF NOT EXISTS idx_cat_dz_artist ON catalog_tracks(deezer_artist_id);

        CREATE TABLE IF NOT EXISTS artist_deezer_cache (
            norm_artist TEXT PRIMARY KEY,
            deezer_artist_id INTEGER,
            deezer_name TEXT,
            top_fetched INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS user_listens (
            user_name TEXT NOT NULL,
            ts INTEGER NOT NULL,
            track_id INTEGER NOT NULL,
            PRIMARY KEY (user_name, ts, track_id)
        );
        CREATE INDEX IF NOT EXISTS idx_ul_user_ts ON user_listens(user_name, ts);
        CREATE INDEX IF NOT EXISTS idx_ul_track ON user_listens(track_id);
        """
    )
    con.commit()
    return con


def resolve_anchor_mbids(bench_dir: Path) -> dict[str, list[dict]]:
    """Resolve genre anchor artists to MusicBrainz artist MBIDs (cached)."""
    cache_p = bench_dir / "anchors.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text())
    mb = PoliteClient(min_interval=1.1, user_agent="eigenrhythm-bench/0.6 (contact: research)")
    out: dict[str, list[dict]] = {}
    try:
        for genre, names in GENRE_ANCHORS.items():
            out[genre] = []
            for name in names:
                data = mb.get_json(
                    f"{MB_BASE}/artist/",
                    params={"query": f'artist:"{name}"', "fmt": "json", "limit": 5},
                )
                artists = (data or {}).get("artists") or []
                picked = None
                na = norm_artist(name)
                for a in artists:
                    if norm_artist(a.get("name", "")) == na:
                        picked = a
                        break
                if picked is None and artists:
                    picked = artists[0]
                if picked and valid_mbid(picked.get("id")):
                    out[genre].append({"name": name, "mbid": picked["id"], "mb_name": picked.get("name")})
                    log.info("anchor [%s] %s -> %s", genre, name, picked["id"])
    finally:
        mb.close()
    bench_dir.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(out, indent=2))
    return out


def discover_and_fetch_users(
    bench_dir: Path,
    *,
    target_per_genre: int = 48,
    listens_per_user: int = 1000,
    min_listens: int = 200,
    min_artists: int = 25,
    max_artist_share: float = 0.38,
    min_span_days: float = 5.0,
    max_listens_per_day: float = 220.0,
) -> dict:
    """Discover ~280 diverse active ListenBrainz users across 6 macro-genres and fetch their listens."""
    db_path = bench_dir / "corpus.sqlite"
    con = init_bench_db(db_path)
    anchors = resolve_anchor_mbids(bench_dir)
    lb = PoliteClient(min_interval=0.38)

    try:
        # 1. Seed candidate usernames per genre bucket (skip top-1 obsessive fan per artist)
        existing_users = {r[0] for r in con.execute("SELECT user_name FROM users")}
        accepted_counts = Counter(
            r[0] for r in con.execute("SELECT genre_bucket FROM users WHERE accepted=1")
        )
        log.info("existing users=%d, accepted by genre=%s", len(existing_users), dict(accepted_counts))

        candidates_by_genre: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for genre, alist in anchors.items():
            if accepted_counts[genre] >= target_per_genre:
                continue
            seen_g: set[str] = set()
            for a in alist:
                mbid = a["mbid"]
                for rng in ("this_year", "year", "all_time"):
                    data = lb.get_json(f"{LB_BASE}/stats/artist/{mbid}/listeners", params={"range": rng})
                    ls = ((data or {}).get("payload") or {}).get("listeners") or []
                    # Skip rank #0 (often single-artist bot/stan) and take ranks 1..8
                    for item in ls[1:]:
                        uname = (item.get("user_name") or "").strip()
                        if uname and uname not in existing_users and uname not in seen_g:
                            seen_g.add(uname)
                            candidates_by_genre[genre].append((uname, f"anchor:{a['name']}:{rng}"))

        # Insert initial candidates
        for genre, cands in candidates_by_genre.items():
            for uname, src in cands:
                con.execute(
                    "INSERT OR IGNORE INTO users (user_name, genre_bucket, seed_source) VALUES (?,?,?)",
                    (uname, genre, src),
                )
        con.commit()

        def _fetch_one_user(uname: str) -> tuple[bool, dict]:
            data = lb.get_json(f"{LB_BASE}/user/{uname}/listens", params={"count": listens_per_user})
            listens = ((data or {}).get("payload") or {}).get("listens") or []
            rows = []
            artists = Counter()
            ts_list = []
            for rec in listens:
                ts = rec.get("listened_at")
                tm = rec.get("track_metadata") or {}
                artist = (tm.get("artist_name") or "").strip()
                title = (tm.get("track_name") or "").strip()
                if ts is None or not artist or not title:
                    continue
                na = norm_artist(artist)
                nt = norm_title(title)
                if not na or not nt or len(na) < 2:
                    continue
                mbmap = tm.get("mbid_mapping") or {}
                add_info = tm.get("additional_info") or {}
                rec_mbid = valid_mbid(mbmap.get("recording_mbid") or add_info.get("recording_mbid"))
                art_mbids = mbmap.get("artist_mbids") or add_info.get("artist_mbids") or []
                art_mbid = valid_mbid(art_mbids[0]) if isinstance(art_mbids, list) and art_mbids else None
                rows.append((uname, int(ts), artist, title, na, nt, rec_mbid, art_mbid))
                artists[na] += 1
                ts_list.append(int(ts))

            n_ls = len(rows)
            n_art = len(artists)
            span_days = (max(ts_list) - min(ts_list)) / 86400.0 if len(ts_list) >= 2 else 0.0
            max_share = (artists.most_common(1)[0][1] / n_ls) if n_ls > 0 else 1.0
            lpd = n_ls / max(span_days, 0.1)
            ok = (
                n_ls >= min_listens
                and n_art >= min_artists
                and max_share <= max_artist_share
                and span_days >= min_span_days
                and lpd <= max_listens_per_day
            )
            con.execute(
                "UPDATE users SET raw_listens=?, raw_artists=?, span_days=?, max_artist_share=?, "
                "fetched=1, accepted=? WHERE user_name=?",
                (n_ls, n_art, round(span_days, 2), round(max_share, 4), 1 if ok else 0, uname),
            )
            if ok:
                con.executemany(
                    "INSERT OR IGNORE INTO raw_listens "
                    "(user_name, ts, artist, title, norm_artist, norm_title, recording_mbid, artist_mbid) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    rows,
                )
            con.commit()
            return ok, {"n_ls": n_ls, "n_art": n_art, "span": span_days, "share": max_share}

        # 2. Fetch unfetched users round-robin across genres, expanding via similar-users as needed
        genres = list(GENRE_ANCHORS.keys())
        expanded_from: set[str] = set()
        for round_idx in range(4):
            accepted_counts = Counter(
                r[0] for r in con.execute("SELECT genre_bucket FROM users WHERE accepted=1")
            )
            need_genres = [g for g in genres if accepted_counts[g] < target_per_genre]
            if not need_genres:
                break
            log.info("round %d: accepted=%s, need=%s", round_idx + 1, dict(accepted_counts), need_genres)

            # Fetch pending users for genres that still need more
            for g in need_genres:
                pending = [
                    r[0]
                    for r in con.execute(
                        "SELECT user_name FROM users WHERE genre_bucket=? AND fetched=0", (g,)
                    )
                ]
                for uname in pending:
                    if accepted_counts[g] >= target_per_genre:
                        break
                    ok, info = _fetch_one_user(uname)
                    if ok:
                        accepted_counts[g] += 1
                        if accepted_counts[g] % 10 == 0:
                            log.info("[%s] accepted %d/%d (latest=%s ls=%d art=%d)", g, accepted_counts[g], target_per_genre, uname, info["n_ls"], info["n_art"])

                # If still short, expand 1-hop via /user/{u}/similar-users from accepted users in this genre!
                if accepted_counts[g] < target_per_genre:
                    acc_users = [
                        r[0]
                        for r in con.execute(
                            "SELECT user_name FROM users WHERE genre_bucket=? AND accepted=1", (g,)
                        )
                    ]
                    known = {r[0] for r in con.execute("SELECT user_name FROM users")}
                    added = 0
                    for seed_u in acc_users:
                        if seed_u in expanded_from or added >= 40:
                            continue
                        expanded_from.add(seed_u)
                        sim_data = lb.get_json(f"{LB_BASE}/user/{seed_u}/similar-users")
                        peers = (sim_data or {}).get("payload") or []
                        for p in peers:
                            sim_v = float(p.get("similarity") or 0.0)
                            pu = (p.get("user_name") or "").strip()
                            if pu and pu not in known and 0.08 <= sim_v <= 0.75:
                                known.add(pu)
                                con.execute(
                                    "INSERT OR IGNORE INTO users (user_name, genre_bucket, seed_source) VALUES (?,?,?)",
                                    (pu, g, f"sim:{seed_u}"),
                                )
                                added += 1
                    con.commit()
                    log.info("[%s] expanded %d peer candidates via similar-users", g, added)

        summary = {
            "accepted_by_genre": dict(
                Counter(r[0] for r in con.execute("SELECT genre_bucket FROM users WHERE accepted=1"))
            ),
            "total_accepted_users": con.execute("SELECT COUNT(*) FROM users WHERE accepted=1").fetchone()[0],
            "total_raw_listens": con.execute("SELECT COUNT(*) FROM raw_listens").fetchone()[0],
        }
        log.info("user fetch complete: %s", summary)
        return summary
    finally:
        lb.close()
        con.close()


def select_catalog_candidates(
    bench_dir: Path,
    *,
    max_shared_tracks: int = 6800,
    target_total_candidates: int = 12200,
    per_user_tail_quota: int = 24,
) -> dict:
    """Build stratified shared + long-tail candidate catalog (~12k tracks -> ~9-10k Deezer resolved).

    Guarantees both:
      - High multi-user overlap (>=2-user shared tracks) so EASE^R / SASRec / SigLIP have strong signal
      - Genuine long-tail single-user tracks stratified across all users and distinct artists
    """
    con = init_bench_db(bench_dir / "corpus.sqlite")
    try:
        # Aggregate all raw listens from accepted users by canonical (norm_artist, norm_title)
        rows = con.execute(
            """
            SELECT rl.norm_artist, rl.norm_title, rl.user_name, rl.artist, rl.title,
                   rl.recording_mbid, rl.artist_mbid
            FROM raw_listens rl
            JOIN users u ON u.user_name = rl.user_name AND u.accepted = 1
            """
        ).fetchall()

        track_users: dict[tuple[str, str], set[str]] = defaultdict(set)
        track_plays: Counter[tuple[str, str]] = Counter()
        track_meta: dict[tuple[str, str], tuple[str, str]] = {}
        track_rec_mbids: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        track_art_mbids: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        user_tracks: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)

        for r in rows:
            key = (r["norm_artist"], r["norm_title"])
            u = r["user_name"]
            track_users[key].add(u)
            track_plays[key] += 1
            user_tracks[u][key] += 1
            if key not in track_meta:
                track_meta[key] = (r["artist"], r["title"])
            if r["recording_mbid"]:
                track_rec_mbids[key][r["recording_mbid"]] += 1
            if r["artist_mbid"]:
                track_art_mbids[key][r["artist_mbid"]] += 1

        # 1. Shared tracks (>= 2 users), sorted by (n_users desc, n_plays desc)
        shared = [k for k, us in track_users.items() if len(us) >= 2]
        shared.sort(key=lambda k: (len(track_users[k]), track_plays[k]), reverse=True)
        chosen: dict[tuple[str, str], str] = {}
        for k in shared[:max_shared_tracks]:
            chosen[k] = "shared"

        # 2. Stratified long-tail (1-user) tracks: give every user diverse artist coverage!
        # Round-robin across users, preferring tracks whose artist is not yet saturated for that user
        users_sorted = sorted(user_tracks.keys())
        user_tail_lists: dict[str, list[tuple[str, str]]] = {}
        for u in users_sorted:
            # Prefer tracks with recording_mbid and distinct artists, sorted by user playcount desc
            seen_u_art: Counter[str] = Counter()
            for k in user_tracks[u]:
                if k in chosen:
                    seen_u_art[k[0]] += 1
            unpicked = [k for k in user_tracks[u] if k not in chosen]
            # Sort so tracks from underrepresented artists come first, then higher playcount, then has MBID
            unpicked.sort(
                key=lambda k: (
                    seen_u_art[k[0]] > 0,
                    -(1 if track_rec_mbids[k] else 0),
                    -user_tracks[u][k],
                )
            )
            # Re-order greedily to spread across distinct artists first
            picked_order: list[tuple[str, str]] = []
            by_art: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for k in unpicked:
                by_art[k[0]].append(k)
            art_order = sorted(by_art.keys(), key=lambda a: (seen_u_art[a], -sum(user_tracks[u][k] for k in by_art[a])))
            idx = 0
            while len(picked_order) < per_user_tail_quota * 2:
                progressed = False
                for a in art_order:
                    if idx < len(by_art[a]):
                        picked_order.append(by_art[a][idx])
                        progressed = True
                if not progressed:
                    break
                idx += 1
            user_tail_lists[u] = picked_order

        user_added = Counter()
        for slot in range(per_user_tail_quota * 2):
            if len(chosen) >= target_total_candidates:
                break
            for u in users_sorted:
                if len(chosen) >= target_total_candidates:
                    break
                if user_added[u] >= per_user_tail_quota:
                    continue
                lst = user_tail_lists[u]
                if slot < len(lst):
                    k = lst[slot]
                    if k not in chosen:
                        chosen[k] = "long_tail"
                        user_added[u] += 1

        # Insert into catalog_tracks (resumable: INSERT OR IGNORE)
        ins = []
        for k, tier in chosen.items():
            na, nt = k
            artist, title = track_meta[k]
            rmb = track_rec_mbids[k].most_common(1)[0][0] if track_rec_mbids[k] else None
            amb = track_art_mbids[k].most_common(1)[0][0] if track_art_mbids[k] else None
            ins.append((na, nt, artist, title, rmb, amb, len(track_users[k]), track_plays[k], tier))
        con.executemany(
            """
            INSERT OR IGNORE INTO catalog_tracks
            (norm_artist, norm_title, artist, title, recording_mbid, artist_mbid, n_users_raw, n_plays_raw, selection_tier)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            ins,
        )
        con.commit()

        n_shared = sum(1 for t in chosen.values() if t == "shared")
        n_tail = sum(1 for t in chosen.values() if t == "long_tail")
        out = {
            "total_unique_raw_tracks": len(track_users),
            "selected_total": len(chosen),
            "selected_shared": n_shared,
            "selected_long_tail": n_tail,
            "db_catalog_rows": con.execute("SELECT COUNT(*) FROM catalog_tracks").fetchone()[0],
        }
        log.info("catalog candidates selected: %s", out)
        return out
    finally:
        con.close()


def _best_deezer_match(items: list[dict], want_artist: str, want_title: str) -> dict | None:
    na = norm_artist(want_artist)
    nt = norm_title(want_title)
    best = None
    best_sc = -1.0
    for it in items:
        prev = (it.get("preview") or "").strip()
        if not prev:
            continue
        ia = norm_artist((it.get("artist") or {}).get("name", ""))
        ititle = norm_title(it.get("title", ""))
        if not ia or not ititle:
            continue
        sa = fuzz.ratio(na, ia)
        st = fuzz.ratio(nt, ititle)
        if sa < 68 or st < 72:
            # Allow partial title match when artist is near-exact (e.g., remaster suffix)
            if not (sa >= 88 and fuzz.partial_ratio(nt, ititle) >= 88 and min(len(nt), len(ititle)) >= 4):
                continue
        sc = 0.45 * sa + 0.55 * st
        if sc > best_sc:
            best_sc = sc
            best = it
    return best


def resolve_catalog_deezer(bench_dir: Path, *, max_workers: int = 6) -> dict:
    """Resolve catalog_tracks cleanly to Deezer 30s previews (artist-top fast pass + track search)."""
    con = init_bench_db(bench_dir / "corpus.sqlite")
    dz = PoliteClient(min_interval=0.115, timeout=20.0)  # ~8.7 req/s, safely under Deezer 50/5s

    try:
        # Pass 1: Artist top-tracks fast batch for artists with >= 3 pending tracks
        pending_by_art: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for r in con.execute(
            "SELECT track_id, norm_artist, norm_title, artist, title FROM catalog_tracks WHERE resolve_status='pending'"
        ):
            pending_by_art[r["norm_artist"]].append(r)

        multi_arts = [
            (na, rows[0]["artist"], rows)
            for na, rows in pending_by_art.items()
            if len(rows) >= 3
        ]
        cached_art = {
            r["norm_artist"]: r["top_fetched"]
            for r in con.execute("SELECT norm_artist, top_fetched FROM artist_deezer_cache")
        }
        todo_arts = [(na, raw_a, rows) for na, raw_a, rows in multi_arts if not cached_art.get(na)]
        log.info("deezer pass 1 (artist top-tracks): %d multi-track artists", len(todo_arts))

        def _fetch_artist_top(item):
            na, raw_a, rows = item
            d = dz.get_json(f"{DZ_BASE}/search/artist", params={"q": raw_a, "limit": 5})
            adata = (d or {}).get("data") or []
            picked = None
            for a in adata:
                if fuzz.ratio(na, norm_artist(a.get("name", ""))) >= 85:
                    picked = a
                    break
            if not picked:
                return na, None, None, []
            aid = int(picked["id"])
            top = dz.get_json(f"{DZ_BASE}/artist/{aid}/top", params={"limit": 100})
            tdata = (top or {}).get("data") or []
            return na, aid, picked.get("name", ""), tdata

        matched_p1 = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_fetch_artist_top, it): it for it in todo_arts}
            for idx, fut in enumerate(as_completed(futs), 1):
                na, raw_a, rows = futs[fut]
                try:
                    _, aid, dname, tdata = fut.result()
                except Exception as e:  # noqa: BLE001
                    log.debug("artist top failed %s: %s", raw_a, e)
                    continue
                con.execute(
                    "INSERT OR REPLACE INTO artist_deezer_cache (norm_artist, deezer_artist_id, deezer_name, top_fetched) "
                    "VALUES (?,?,?,1)",
                    (na, aid, dname),
                )
                if tdata:
                    for r in rows:
                        m = _best_deezer_match(tdata, r["artist"], r["title"])
                        if m:
                            con.execute(
                                """
                                UPDATE catalog_tracks
                                SET deezer_track_id=?, deezer_artist_id=?, deezer_rank=?,
                                    duration_s=?, preview_url=?, resolve_status='ok'
                                WHERE track_id=?
                                """,
                                (
                                    int(m["id"]),
                                    int((m.get("artist") or {}).get("id") or aid or 0),
                                    int(m.get("rank") or 0),
                                    int(m.get("duration") or 0),
                                    m["preview"],
                                    r["track_id"],
                                ),
                            )
                            matched_p1 += 1
                if idx % 100 == 0:
                    con.commit()
                    log.info("deezer pass 1: %d/%d artists, matched %d tracks", idx, len(todo_arts), matched_p1)
        con.commit()
        log.info("deezer pass 1 done: matched %d tracks", matched_p1)

        # Pass 2: Direct /search/track for remaining pending tracks
        rem = con.execute(
            "SELECT track_id, artist, title FROM catalog_tracks WHERE resolve_status='pending' ORDER BY n_users_raw DESC, n_plays_raw DESC"
        ).fetchall()
        log.info("deezer pass 2 (track search): %d remaining tracks", len(rem))

        def _search_one(r):
            tid, artist, title = r["track_id"], r["artist"], r["title"]
            # Clean query avoiding unbalanced quotes
            ca = artist.replace('"', " ").strip()
            ct = title.replace('"', " ").strip()
            d = dz.get_json(f"{DZ_BASE}/search/track", params={"q": f'artist:"{ca}" track:"{ct}"', "limit": 5})
            items = (d or {}).get("data") or []
            m = _best_deezer_match(items, artist, title)
            if m is None and not items:
                d2 = dz.get_json(f"{DZ_BASE}/search/track", params={"q": f"{ca} {ct}", "limit": 5})
                m = _best_deezer_match((d2 or {}).get("data") or [], artist, title)
            return tid, m

        ok2 = miss2 = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_search_one, r) for r in rem]
            for idx, fut in enumerate(as_completed(futs), 1):
                try:
                    tid, m = fut.result()
                except Exception:  # noqa: BLE001
                    continue
                if m:
                    con.execute(
                        """
                        UPDATE catalog_tracks
                        SET deezer_track_id=?, deezer_artist_id=?, deezer_rank=?,
                            duration_s=?, preview_url=?, resolve_status='ok'
                        WHERE track_id=?
                        """,
                        (
                            int(m["id"]),
                            int((m.get("artist") or {}).get("id") or 0),
                            int(m.get("rank") or 0),
                            int(m.get("duration") or 0),
                            m["preview"],
                            tid,
                        ),
                    )
                    ok2 += 1
                else:
                    con.execute("UPDATE catalog_tracks SET resolve_status='miss' WHERE track_id=?", (tid,))
                    miss2 += 1
                if idx % 500 == 0:
                    con.commit()
                    log.info("deezer pass 2: %d/%d (ok=%d miss=%d)", idx, len(rem), ok2, miss2)
        con.commit()

        counts = dict(con.execute("SELECT resolve_status, COUNT(*) FROM catalog_tracks GROUP BY resolve_status").fetchall())
        log.info("deezer resolution complete: %s", counts)
        return counts
    finally:
        dz.close()
        con.close()


def _download_one_preview(args: tuple[int, str, Path]) -> tuple[int, bool]:
    tid, url, dst = args
    if dst.exists() and dst.stat().st_size > 8000:
        return tid, True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".mp3.tmp")
    for attempt in range(3):
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True, headers={"User-Agent": UA}) as c:
                r = c.get(url)
                if r.status_code == 200 and len(r.content) > 8000:
                    tmp.write_bytes(r.content)
                    os.replace(tmp, dst)
                    return tid, True
                # Deezer preview URLs expire after ~hours; handle 403 by returning False (refresh pass)
                if r.status_code in (403, 404, 410):
                    return tid, False
        except Exception:  # noqa: BLE001
            time.sleep(0.5 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    return tid, False


def _pack_one_preview(args: tuple[int, Path, Path]) -> tuple[int, bool]:
    tid, mp3_path, chunks_dir = args
    prefix = str(chunks_dir / f"b{tid:06d}")
    if all(Path(f"{prefix}_{k}.opus").exists() and Path(f"{prefix}_{k}.opus").stat().st_size > 1000 for k in range(3)):
        return tid, True
    try:
        pack_item(str(mp3_path), prefix, sr=24000, chunk_s=15.0, bitrate="32k", nice=10, preview=True)
        return tid, True
    except Exception:  # noqa: BLE001
        return tid, False


def download_and_chunk_previews(
    bench_dir: Path,
    *,
    dl_workers: int = 16,
    pack_workers: int = 12,
    cleanup_mp3: bool = True,
) -> dict:
    """Download Deezer 30s MP3 previews and pack each into 3x15s mono 24kHz opus chunks."""
    con = init_bench_db(bench_dir / "corpus.sqlite")
    prev_dir = bench_dir / "previews_tmp"
    chunks_dir = bench_dir / "chunks"
    prev_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    try:
        rows = con.execute(
            "SELECT track_id, deezer_track_id, preview_url FROM catalog_tracks "
            "WHERE resolve_status='ok' AND chunk_status!='ok' ORDER BY track_id"
        ).fetchall()
        log.info("downloading %d Deezer 30s previews...", len(rows))

        # 1. Refresh expired preview URLs if any fail download
        tasks = [(r["track_id"], r["preview_url"], prev_dir / f"b{r['track_id']:06d}.mp3") for r in rows]
        dl_ok: list[tuple[int, Path]] = []
        dl_fail: list[int] = []
        with ThreadPoolExecutor(max_workers=dl_workers) as ex:
            for idx, (tid, ok) in enumerate(ex.map(_download_one_preview, tasks), 1):
                if ok:
                    dl_ok.append((tid, prev_dir / f"b{tid:06d}.mp3"))
                else:
                    dl_fail.append(tid)
                if idx % 1000 == 0:
                    log.info("downloaded %d/%d (ok=%d fail=%d)", idx, len(tasks), len(dl_ok), len(dl_fail))

        # Retry failed downloads by refreshing preview URL from /track/{deezer_track_id}
        if dl_fail:
            log.info("refreshing %d failed preview URLs via Deezer /track/{id}...", len(dl_fail))
            dz = PoliteClient(min_interval=0.115, timeout=20.0)
            id_map = {r["track_id"]: r["deezer_track_id"] for r in rows}
            refreshed = []
            try:
                for tid in dl_fail:
                    dz_id = id_map.get(tid)
                    if not dz_id:
                        continue
                    d = dz.get_json(f"{DZ_BASE}/track/{dz_id}")
                    url = (d or {}).get("preview")
                    if url:
                        con.execute("UPDATE catalog_tracks SET preview_url=? WHERE track_id=?", (url, tid))
                        refreshed.append((tid, url, prev_dir / f"b{tid:06d}.mp3"))
            finally:
                dz.close()
                con.commit()
            with ThreadPoolExecutor(max_workers=dl_workers) as ex:
                for tid, ok in ex.map(_download_one_preview, refreshed):
                    if ok:
                        dl_ok.append((tid, prev_dir / f"b{tid:06d}.mp3"))
                        dl_fail.remove(tid)

        log.info("packing %d downloaded previews into 3x15s opus chunks (nice -n 10)...", len(dl_ok))
        pack_tasks = [(tid, mp3_p, chunks_dir) for tid, mp3_p in dl_ok]
        packed_ok = 0
        packed_fail = 0
        with ProcessPoolExecutor(max_workers=pack_workers) as ex:
            futs = [ex.submit(_pack_one_preview, t) for t in pack_tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                tid, ok = fut.result()
                if ok:
                    con.execute("UPDATE catalog_tracks SET chunk_status='ok' WHERE track_id=?", (tid,))
                    packed_ok += 1
                    if cleanup_mp3:
                        (prev_dir / f"b{tid:06d}.mp3").unlink(missing_ok=True)
                else:
                    con.execute("UPDATE catalog_tracks SET chunk_status='fail' WHERE track_id=?", (tid,))
                    packed_fail += 1
                if idx % 1000 == 0:
                    con.commit()
                    log.info("packed %d/%d (ok=%d fail=%d)", idx, len(pack_tasks), packed_ok, packed_fail)
        for tid in dl_fail:
            con.execute("UPDATE catalog_tracks SET chunk_status='dl_fail' WHERE track_id=?", (tid,))
        con.commit()

        counts = dict(con.execute("SELECT chunk_status, COUNT(*) FROM catalog_tracks WHERE resolve_status='ok' GROUP BY chunk_status").fetchall())
        log.info("preview chunking complete: %s", counts)
        return counts
    finally:
        con.close()


def finalize_interactions(
    bench_dir: Path,
    *,
    min_matched_listens: int = 80,
    min_matched_tracks: int = 35,
    min_matched_artists: int = 15,
) -> dict:
    """Materialize clean `user_listens` table strictly over chunked catalog tracks and compute user stats."""
    con = init_bench_db(bench_dir / "corpus.sqlite")
    try:
        con.execute("DELETE FROM user_listens")
        con.execute(
            """
            INSERT OR IGNORE INTO user_listens (user_name, ts, track_id)
            SELECT rl.user_name, rl.ts, ct.track_id
            FROM raw_listens rl
            JOIN users u ON u.user_name = rl.user_name AND u.accepted = 1
            JOIN catalog_tracks ct
              ON ct.norm_artist = rl.norm_artist AND ct.norm_title = rl.norm_title
             AND ct.chunk_status = 'ok'
            """
        )
        con.commit()

        # Recompute per-user matched stats
        con.execute("UPDATE users SET matched_listens=0, matched_tracks=0, matched_artists=0")
        stats = con.execute(
            """
            SELECT ul.user_name,
                   COUNT(*) AS n_ls,
                   COUNT(DISTINCT ul.track_id) AS n_tr,
                   COUNT(DISTINCT ct.norm_artist) AS n_ar
            FROM user_listens ul
            JOIN catalog_tracks ct ON ct.track_id = ul.track_id
            GROUP BY ul.user_name
            """
        ).fetchall()
        for r in stats:
            con.execute(
                "UPDATE users SET matched_listens=?, matched_tracks=?, matched_artists=? WHERE user_name=?",
                (r["n_ls"], r["n_tr"], r["n_ar"], r["user_name"]),
            )
        con.commit()

        qual = con.execute(
            """
            SELECT genre_bucket, COUNT(*) AS n_users,
                   SUM(matched_listens) AS sum_listens,
                   AVG(matched_tracks) AS avg_tracks,
                   AVG(matched_artists) AS avg_artists
            FROM users
            WHERE accepted=1
              AND matched_listens >= ?
              AND matched_tracks >= ?
              AND matched_artists >= ?
            GROUP BY genre_bucket
            ORDER BY genre_bucket
            """,
            (min_matched_listens, min_matched_tracks, min_matched_artists),
        ).fetchall()

        n_tracks = con.execute("SELECT COUNT(*) FROM catalog_tracks WHERE chunk_status='ok'").fetchone()[0]
        n_artists = con.execute("SELECT COUNT(DISTINCT norm_artist) FROM catalog_tracks WHERE chunk_status='ok'").fetchone()[0]
        n_mb_rec = con.execute("SELECT COUNT(*) FROM catalog_tracks WHERE chunk_status='ok' AND recording_mbid IS NOT NULL").fetchone()[0]
        n_mb_art = con.execute("SELECT COUNT(DISTINCT artist_mbid) FROM catalog_tracks WHERE chunk_status='ok' AND artist_mbid IS NOT NULL").fetchone()[0]
        n_dz_art = con.execute("SELECT COUNT(DISTINCT deezer_artist_id) FROM catalog_tracks WHERE chunk_status='ok' AND deezer_artist_id > 0").fetchone()[0]

        summary = {
            "qualified_users": sum(r["n_users"] for r in qual),
            "qualified_listens": sum(r["sum_listens"] for r in qual),
            "catalog_tracks": n_tracks,
            "catalog_artists": n_artists,
            "catalog_with_rec_mbid": n_mb_rec,
            "catalog_unique_art_mbid": n_mb_art,
            "catalog_unique_dz_artist_id": n_dz_art,
            "by_genre": {
                r["genre_bucket"]: {
                    "users": r["n_users"],
                    "listens": r["sum_listens"],
                    "avg_tracks": round(r["avg_tracks"], 1),
                    "avg_artists": round(r["avg_artists"], 1),
                }
                for r in qual
            },
            "thresholds": {
                "min_matched_listens": min_matched_listens,
                "min_matched_tracks": min_matched_tracks,
                "min_matched_artists": min_matched_artists,
            },
        }
        (bench_dir / "corpus_summary.json").write_text(json.dumps(summary, indent=2))
        log.info("finalized benchmark corpus: %s", json.dumps(summary, indent=2))
        return summary
    finally:
        con.close()


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Build Phase 6 multi-genre ListenBrainz benchmark corpus")
    ap.add_argument("--dir", default="data/bench_p6", help="Benchmark data directory")
    ap.add_argument("--step", choices=["all", "users", "select", "deezer", "chunk", "finalize"], default="all")
    ap.add_argument("--target-per-genre", type=int, default=48)
    ap.add_argument("--max-shared", type=int, default=6800)
    ap.add_argument("--target-candidates", type=int, default=12200)
    args = ap.parse_args()

    bdir = Path(args.dir)
    if args.step in ("all", "users"):
        discover_and_fetch_users(bdir, target_per_genre=args.target_per_genre)
    if args.step in ("all", "select"):
        select_catalog_candidates(bdir, max_shared_tracks=args.max_shared, target_total_candidates=args.target_candidates)
    if args.step in ("all", "deezer"):
        resolve_catalog_deezer(bdir)
    if args.step in ("all", "chunk"):
        download_and_chunk_previews(bdir)
    if args.step in ("all", "finalize"):
        finalize_interactions(bdir)


if __name__ == "__main__":
    main()
