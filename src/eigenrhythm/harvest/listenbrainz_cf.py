"""Live, free, no-auth ListenBrainz Labs collaborative filtering graph harvester.

Queries:
  - https://labs.api.listenbrainz.org/similar-artists/json
  - https://labs.api.listenbrainz.org/similar-recordings/json

Pulls global multi-user session co-listening edges across our catalog's artist & recording MBIDs,
persists them into `lb_similar_artists`, `lb_similar_recordings`, and `graph_edges` (as catalog-level
`neighbor` edges), and optionally harvests high-scoring unheard underground neighbors into `candidates`.
100% genre-agnostic, zero hardcoded artists/labels, zero auth required.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections import Counter

try:
    import httpx
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    httpx = None  # type: ignore[assignment]

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.graph import save_graph_edges
from eigenrhythm.harvest.previews import HeardIndex
from eigenrhythm.textnorm import norm_artist, norm_title, split_artists

log = logging.getLogger(__name__)

LB_LABS_BASE = "https://labs.api.listenbrainz.org"
DEFAULT_ARTIST_ALGO = (
    "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"
)
DEFAULT_RECORDING_ALGO = (
    "session_based_days_7500_session_300_contribution_5_threshold_15_limit_50_skip_30"
)
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _valid_mbid(raw: str | None) -> str | None:
    if not raw:
        return None
    cand = str(raw).strip().splitlines()[0].strip().lower()
    return cand if _UUID_RE.match(cand) else None


class ListenBrainzCFClient:
    """Polite batched HTTP client for ListenBrainz Labs CF endpoints (no API key needed)."""

    def __init__(
        self,
        base_url: str = LB_LABS_BASE,
        user_agent: str = "eigenrhythm/0.5 (+https://github.com/)",
        min_interval: float = 0.25,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.min_interval = min_interval
        self._last = 0.0
        self.client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
            transport=transport,
        )

    def _wait(self) -> None:
        now = time.monotonic()
        if self._last > 0 and (now - self._last) < self.min_interval:
            time.sleep(self.min_interval - (now - self._last))
        self._last = time.monotonic()

    def _post_batch(self, endpoint: str, payload: list[dict]) -> list[dict]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        for attempt in range(4):
            self._wait()
            try:
                r = self.client.post(url, json=payload)
            except httpx.HTTPError as e:
                log.warning("listenbrainz labs http error %s: %s", url, e)
                time.sleep(1.0 + attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (2 ** attempt))
                continue
            if r.status_code != 200:
                log.warning("listenbrainz labs %s returned %d: %s", endpoint, r.status_code, r.text[:200])
                return []
            data = r.json()
            return data if isinstance(data, list) else []
        return []

    def similar_artists(
        self,
        artist_mbids: list[str],
        algorithm: str = DEFAULT_ARTIST_ALGO,
        batch_size: int = 25,
    ) -> list[dict]:
        out: list[dict] = []
        clean = [m for m in artist_mbids if _valid_mbid(m)]
        for i in range(0, len(clean), batch_size):
            chunk = clean[i : i + batch_size]
            payload = [{"artist_mbids": [m], "algorithm": algorithm} for m in chunk]
            out.extend(self._post_batch("similar-artists/json", payload))
        return out

    def similar_recordings(
        self,
        recording_mbids: list[str],
        algorithm: str = DEFAULT_RECORDING_ALGO,
        batch_size: int = 40,
    ) -> list[dict]:
        out: list[dict] = []
        clean = [m for m in recording_mbids if _valid_mbid(m)]
        for i in range(0, len(clean), batch_size):
            chunk = clean[i : i + batch_size]
            payload = [{"recording_mbids": [m], "algorithm": algorithm} for m in chunk]
            out.extend(self._post_batch("similar-recordings/json", payload))
        return out

    def close(self) -> None:
        self.client.close()


def _collect_catalog_mbids(con) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Return (artist_mbid -> norm_artist, recording_mbid -> (norm_artist, norm_title)) from library.db."""
    art_map: dict[str, str] = {}
    rec_map: dict[str, tuple[str, str]] = {}
    for r in con.execute(
        "SELECT t.artist, t.title, q.mb_artist_id, q.mb_track_id "
        "FROM tracks t JOIN quodlibet_tracks q ON q.track_id=t.id"
    ):
        na = norm_artist(r["artist"])
        nt = norm_title(r["title"])
        if r["mb_artist_id"]:
            mbids = [mb for line in str(r["mb_artist_id"]).splitlines() if (mb := _valid_mbid(line))]
            arts_split = split_artists(r["artist"])
            if len(mbids) == 1:
                primary_a = arts_split[0] if arts_split else na
                if primary_a:
                    art_map.setdefault(mbids[0], primary_a)
            elif len(mbids) > 1 and len(arts_split) == len(mbids):
                for mb, sa in zip(mbids, arts_split):
                    if sa:
                        art_map.setdefault(mb, sa)
            elif mbids:
                primary_a = arts_split[0] if arts_split else na
                if primary_a:
                    art_map.setdefault(mbids[0], primary_a)
        if r["mb_track_id"]:
            mb = _valid_mbid(r["mb_track_id"])
            if mb and na and nt:
                rec_map.setdefault(mb, (na, nt))
    for r in con.execute(
        "SELECT artist, title, mbid FROM lastfm_scrobbles WHERE mbid IS NOT NULL AND mbid != ''"
    ):
        mb = _valid_mbid(r["mbid"])
        na, nt = norm_artist(r["artist"]), norm_title(r["title"])
        if mb and na and nt:
            rec_map.setdefault(mb, (na, nt))
    for r in con.execute(
        "SELECT artist, title, recording_mbid FROM listenbrainz_listens "
        "WHERE recording_mbid IS NOT NULL AND recording_mbid != ''"
    ):
        mb = _valid_mbid(r["recording_mbid"])
        na, nt = norm_artist(r["artist"]), norm_title(r["title"])
        if mb and na and nt:
            rec_map.setdefault(mb, (na, nt))
    return art_map, rec_map


def harvest_listenbrainz_cf(
    cfg: Config,
    *,
    client: ListenBrainzCFClient | None = None,
    transport: httpx.BaseTransport | None = None,
    artist_algo: str = DEFAULT_ARTIST_ALGO,
    recording_algo: str = DEFAULT_RECORDING_ALGO,
    add_candidates: bool = True,
    max_new_candidates: int = 800,
    max_per_artist: int = 3,
    force_refresh: bool = False,
    include_two_hop: bool = False,
    two_hop_seeds: int = 250,
    two_hop_max_per_ref: int = 8,
) -> dict:
    """Pull global multi-user session co-listening edges from ListenBrainz Labs CF API.

    1. Queries `similar-artists/json` for all catalog artist MBIDs not yet cached.
    2. Queries `similar-recordings/json` for all catalog recording MBIDs not yet cached.
    3. Saves edges into `lb_similar_artists`, `lb_similar_recordings`, and `graph_edges`.
    4. Optionally inserts high-scoring unheard recordings from `lb_similar_recordings` into `candidates`
       (`source='listenbrainz_cf'`, ready for full-track `yt-dlp` resolution).
    """
    con = connect(cfg.path("paths.db"))
    ua = cfg.get("harvest.user_agent", "eigenrhythm/0.5 (+https://github.com/)")
    own_client = client is None
    client = client or ListenBrainzCFClient(user_agent=ua, transport=transport)
    now = time.time()

    art_map, rec_map = _collect_catalog_mbids(con)
    done_art = set() if force_refresh else {
        r[0] for r in con.execute("SELECT DISTINCT ref_mbid FROM lb_similar_artists")
    }
    done_rec = set() if force_refresh else {
        r[0] for r in con.execute("SELECT DISTINCT ref_mbid FROM lb_similar_recordings")
    }
    todo_art = [m for m in art_map if m not in done_art]
    todo_rec = [m for m in rec_map if m not in done_rec]

    log.info(
        "listenbrainz CF: %d/%d artist MBIDs to fetch, %d/%d recording MBIDs to fetch",
        len(todo_art), len(art_map), len(todo_rec), len(rec_map),
    )

    art_rows = client.similar_artists(todo_art, algorithm=artist_algo) if todo_art else []
    rec_rows = client.similar_recordings(todo_rec, algorithm=recording_algo) if todo_rec else []

    graph_edges: list[tuple[str, str, str, float, str]] = []
    n_art_ins = 0
    for row in art_rows:
        ref_m = _valid_mbid(row.get("reference_mbid"))
        sim_m = _valid_mbid(row.get("artist_mbid"))
        sim_name = (row.get("name") or "").strip()
        sc = float(row.get("score") or 0.0)
        if not ref_m or not sim_m or not sim_name or sc <= 0:
            continue
        ref_na = art_map.get(ref_m, "")
        sim_na = norm_artist(sim_name)
        if not sim_na:
            continue
        con.execute(
            "INSERT INTO lb_similar_artists (ref_mbid, ref_artist, sim_mbid, sim_artist, score, algorithm, fetched_at) "
            "VALUES (?,?,?,?,?,?,?) ON CONFLICT(ref_mbid, sim_mbid) DO UPDATE SET "
            "score=MAX(lb_similar_artists.score, excluded.score), fetched_at=excluded.fetched_at",
            (ref_m, ref_na, sim_m, sim_na, sc, artist_algo, now),
        )
        n_art_ins += 1
        if ref_na and ref_na != sim_na:
            w = min(2.0, math.log1p(sc) / 5.0)
            graph_edges.append((ref_na, "neighbor", sim_na, w, "lb_cf"))
            graph_edges.append((sim_na, "neighbor", ref_na, w, "lb_cf"))

    n_rec_ins = 0
    cand_pool: list[tuple[float, dict]] = []
    for row in rec_rows:
        ref_m = _valid_mbid(row.get("reference_mbid"))
        sim_m = _valid_mbid(row.get("recording_mbid"))
        sim_title_raw = (row.get("recording_name") or "").strip()
        sim_art_raw = (row.get("artist_credit_name") or "").strip()
        rel_name = (row.get("release_name") or "").strip() or None
        sc = float(row.get("score") or 0.0)
        if not ref_m or not sim_m or not sim_title_raw or not sim_art_raw or sc <= 0:
            continue
        ref_na, ref_nt = rec_map.get(ref_m, ("", ""))
        sim_na = norm_artist(sim_art_raw)
        sim_nt = norm_title(sim_title_raw)
        if not sim_na or not sim_nt:
            continue
        con.execute(
            "INSERT INTO lb_similar_recordings "
            "(ref_mbid, ref_artist, ref_title, sim_mbid, sim_artist, sim_title, release_name, score, algorithm, fetched_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(ref_mbid, sim_mbid) DO UPDATE SET "
            "score=MAX(lb_similar_recordings.score, excluded.score), fetched_at=excluded.fetched_at",
            (ref_m, ref_na, ref_nt, sim_m, sim_na, sim_nt, rel_name, sc, recording_algo, now),
        )
        n_rec_ins += 1
        if ref_na and ref_na != sim_na:
            w = min(2.0, math.log1p(sc) / 3.5)
            graph_edges.append((ref_na, "neighbor", sim_na, w, "lb_cf_rec"))
            graph_edges.append((sim_na, "neighbor", ref_na, w, "lb_cf_rec"))
        cand_pool.append((sc, {
            "sim_mbid": sim_m,
            "artist": sim_art_raw,
            "title": sim_title_raw,
            "album": rel_name,
            "ref_artist": ref_na,
            "score": sc,
        }))

    con.commit()
    n_edges = save_graph_edges(con, graph_edges)

    # Optional 2-hop ListenBrainz CF expansion across stratified 1-hop similar artists
    n_2hop_queried = 0
    n_2hop_ins = 0
    if include_two_hop and two_hop_seeds > 0:
        from collections import defaultdict
        done_art_all = {r[0] for r in con.execute("SELECT DISTINCT ref_mbid FROM lb_similar_artists")}
        by_ref: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for r in con.execute(
            "SELECT ref_mbid, sim_mbid, sim_artist, score FROM lb_similar_artists ORDER BY score DESC"
        ):
            sm = r["sim_mbid"]
            if sm and sm not in done_art_all:
                by_ref[r["ref_mbid"]].append((sm, r["sim_artist"], float(r["score"])))
        # round-robin across ref_mbids so no single user artist monopolizes 2-hop CF seeds
        refs = sorted(by_ref.keys())
        ptrs = {rf: 0 for rf in refs}
        per_ref_cnt: Counter[str] = Counter()
        hop2_map: dict[str, str] = {}
        while len(hop2_map) < two_hop_seeds:
            progressed = False
            for rf in refs:
                if per_ref_cnt[rf] >= two_hop_max_per_ref:
                    continue
                arr = by_ref[rf]
                while ptrs[rf] < len(arr) and arr[ptrs[rf]][0] in hop2_map:
                    ptrs[rf] += 1
                if ptrs[rf] < len(arr):
                    sm, sna, _ = arr[ptrs[rf]]
                    ptrs[rf] += 1
                    hop2_map[sm] = sna
                    per_ref_cnt[rf] += 1
                    progressed = True
                    if len(hop2_map) >= two_hop_seeds:
                        break
            if not progressed:
                break
        if hop2_map:
            n_2hop_queried = len(hop2_map)
            log.info("listenbrainz CF 2-hop: querying %d stratified artist MBIDs", n_2hop_queried)
            hop2_rows = client.similar_artists(list(hop2_map.keys()), algorithm=artist_algo)
            hop2_edges: list[tuple[str, str, str, float, str]] = []
            for row in hop2_rows:
                ref_m = _valid_mbid(row.get("reference_mbid"))
                sim_m = _valid_mbid(row.get("artist_mbid"))
                sim_name = (row.get("name") or "").strip()
                sc = float(row.get("score") or 0.0)
                if not ref_m or not sim_m or not sim_name or sc <= 0:
                    continue
                ref_na = hop2_map.get(ref_m, "")
                sim_na = norm_artist(sim_name)
                if not sim_na:
                    continue
                con.execute(
                    "INSERT INTO lb_similar_artists (ref_mbid, ref_artist, sim_mbid, sim_artist, score, algorithm, fetched_at) "
                    "VALUES (?,?,?,?,?,?,?) ON CONFLICT(ref_mbid, sim_mbid) DO UPDATE SET "
                    "score=MAX(lb_similar_artists.score, excluded.score), fetched_at=excluded.fetched_at",
                    (ref_m, ref_na, sim_m, sim_na, sc, artist_algo, now),
                )
                n_2hop_ins += 1
                if ref_na and ref_na != sim_na:
                    w = min(1.5, math.log1p(sc) / 6.0)
                    hop2_edges.append((ref_na, "neighbor", sim_na, w, "lb_cf_2hop"))
                    hop2_edges.append((sim_na, "neighbor", ref_na, w, "lb_cf_2hop"))
            con.commit()
            n_edges += save_graph_edges(con, hop2_edges)

    # Optionally insert top-scoring unheard ListenBrainz CF neighbor recordings into candidates
    n_new_cands = 0
    if add_candidates and cand_pool:
        heard = HeardIndex(con)
        # Aggregate global CF support across multiple seed recordings
        agg: dict[tuple[str, str], dict] = {}
        for sc, item in cand_pool:
            na, nt = norm_artist(item["artist"]), norm_title(item["title"])
            if not na or not nt or heard.heard(item["artist"], item["title"]):
                continue
            key = (na, nt)
            cur = agg.get(key)
            if cur is None:
                agg[key] = {**item, "total_score": math.log1p(sc), "n_seeds": 1}
            else:
                cur["total_score"] += math.log1p(sc)
                cur["n_seeds"] += 1
        ranked = sorted(agg.values(), key=lambda d: (d["n_seeds"], d["total_score"]), reverse=True)
        per_art: Counter[str] = Counter()
        for item in ranked:
            na = norm_artist(item["artist"])
            if per_art[na] >= max_per_artist:
                continue
            bucket = "deep_cut" if na in heard.heard_artists else "outside"
            sid = item["sim_mbid"] or hashlib.sha1(f"{na}:{norm_title(item['title'])}".encode()).hexdigest()[:16]
            cur = con.execute(
                "INSERT OR IGNORE INTO candidates "
                "(source, source_id, bucket, query, artist, title, album, duration, link, "
                "preview_url, norm_artist, norm_title, harvested_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "listenbrainz_cf",
                    f"lb:{sid}",
                    bucket,
                    f"lb-cf:{item['ref_artist']}",
                    item["artist"],
                    item["title"],
                    item["album"],
                    None,
                    f"https://musicbrainz.org/recording/{item['sim_mbid']}",
                    None,
                    na,
                    norm_title(item["title"]),
                    now,
                ),
            )
            if cur.rowcount > 0:
                n_new_cands += 1
                per_art[na] += 1
                if n_new_cands >= max_new_candidates:
                    break
        con.commit()

    tot_art = con.execute("SELECT COUNT(*) FROM lb_similar_artists").fetchone()[0]
    tot_rec = con.execute("SELECT COUNT(*) FROM lb_similar_recordings").fetchone()[0]
    con.close()
    if own_client:
        client.close()
    return {
        "queried_artist_mbids": len(todo_art),
        "queried_recording_mbids": len(todo_rec),
        "queried_2hop_mbids": n_2hop_queried,
        "artist_edges_added": n_art_ins,
        "two_hop_edges_added": n_2hop_ins,
        "recording_edges_added": n_rec_ins,
        "artist_edges_total": tot_art,
        "recording_edges_total": tot_rec,
        "graph_edges_saved": n_edges,
        "new_candidates_added": n_new_cands,
    }


def resolve_lb_cf_artists(
    cfg: Config,
    *,
    http=None,
    max_artists: int = 800,
    per_artist: int = 4,
    max_per_ref: int = 12,
    global_max_per_artist: int = 4,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[dict], list[tuple[str, str, str]], dict]:
    """Resolve stratified unheard ListenBrainz CF similar artists to Deezer/iTunes tracks.

    Returns (resolved_candidates, unresolved_artist_mbids, stats) where
    `unresolved_artist_mbids` is [(sim_mbid, sim_artist_name, ref_artist)] for
    downstream MusicBrainz url-rels -> Bandcamp/SoundCloud yt-dlp harvesting.
    """
    from collections import defaultdict
    from eigenrhythm.harvest.graph import resolve_artist_tracks
    from eigenrhythm.harvest.previews import Http

    con = connect(cfg.path("paths.db"))
    ua = cfg.get("harvest.user_agent", "eigenrhythm/0.5 (+https://github.com/)")
    http = http or Http(ua, transport=transport)
    heard = HeardIndex(con)
    existing_cnt: Counter[str] = Counter(
        r[0] for r in con.execute("SELECT norm_artist FROM candidates WHERE bucket != 'history'") if r[0]
    )

    by_ref: dict[str, list[tuple[str, str, str, float]]] = defaultdict(list)
    for r in con.execute(
        "SELECT ref_mbid, ref_artist, sim_mbid, sim_artist, score FROM lb_similar_artists ORDER BY score DESC"
    ):
        sna = r["sim_artist"] or ""
        if not sna or sna in heard.heard_artists or existing_cnt[sna] >= global_max_per_artist:
            continue
        by_ref[r["ref_mbid"]].append((r["sim_mbid"], sna, r["ref_artist"] or "", float(r["score"])))
    con.close()

    # Round-robin across ref_mbids with per-ref cap so all user taste facets get CF tracks
    refs = sorted(by_ref.keys())
    ptrs = {rf: 0 for rf in refs}
    ref_cnt: Counter[str] = Counter()
    selected: list[tuple[str, str, str]] = []
    seen_na: set[str] = set()
    while len(selected) < max_artists:
        progressed = False
        for rf in refs:
            if ref_cnt[rf] >= max_per_ref:
                continue
            arr = by_ref[rf]
            while ptrs[rf] < len(arr) and arr[ptrs[rf]][1] in seen_na:
                ptrs[rf] += 1
            if ptrs[rf] < len(arr):
                sm, sna, rna, _ = arr[ptrs[rf]]
                ptrs[rf] += 1
                seen_na.add(sna)
                selected.append((sm, sna, rna))
                ref_cnt[rf] += 1
                progressed = True
                if len(selected) >= max_artists:
                    break
        if not progressed:
            break

    resolved: list[dict] = []
    unresolved: list[tuple[str, str, str]] = []
    for idx, (sm, sna, rna) in enumerate(selected, 1):
        rem = max(0, global_max_per_artist - existing_cnt[sna])
        want = min(per_artist, rem)
        if want <= 0:
            continue
        picks = resolve_artist_tracks(
            http, cfg, heard, sna, bucket="outside", query=f"lb-cf:{rna or sm[:8]}",
            per_artist=want, prefer_deep=True, exclude_heard_artists=True,
        )
        if picks:
            resolved.extend(picks)
            existing_cnt[sna] += len(picks)
        else:
            unresolved.append((sm, sna, rna))
        if idx % 100 == 0:
            log.info("lb-cf artist resolve %d/%d -> %d tracks, %d unresolved", idx, len(selected), len(resolved), len(unresolved))

    return resolved, unresolved, {
        "selected_artists": len(selected),
        "resolved_tracks": len(resolved),
        "unresolved_artists": len(unresolved),
    }
