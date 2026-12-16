"""Stage 3b: Live Commercial Streaming API Showdown (`YTM Radio`, `Tidal v2`, `Deezer Radio`)
on a stratified 250-user underground subset (`users.is_api_subset = 1`).

Logs BOTH full ranking/diversity metrics AND exact underground catalog coverage / miss rates:
  - % of underground seed artists & seed tracks missed or returning empty recommendations
  - % of held-out underground test tracks completely unreached (`score == 0`)
  - % of users with 0 hits in top-20 cold unseen-artist recommendations
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    fuzz = None  # type: ignore[assignment]

from eigenrhythm.bench.api_cache import map_deezer_scores
from eigenrhythm.bench.corpus import DZ_BASE, PoliteClient
from eigenrhythm.bench.eval_suite import make_cold_artist_split, make_temporal_split
from eigenrhythm.bench.frontier_apis import (
    DEFAULT_TIDAL_ENV,
    CatalogMatcher,
    TidalV2Client,
    _atomic_write_json,
    _extract_ytm_radio_entry,
    load_tidal_credentials,
    make_zero_play_holdout,
    map_tidal_scores,
    map_ytm_plus_related_scores,
)
from eigenrhythm.textnorm import norm_artist, norm_title, version_tokens

log = logging.getLogger(__name__)


def collect_api_subset_seeds(
    catalog_meta: list[dict],
    api_users: list,
    track_artist_id: np.ndarray,
    *,
    orig_user_indices: list[int] | None = None,
    top_k_per_user: int = 6,
    r6_seed: int = 7,
) -> tuple[list[int], list[int]]:
    """Collect deduplicated top-K training seed track indices and Deezer artist IDs using exact `42 + orig_uid`."""
    N = len(catalog_meta)
    held_r6 = make_zero_play_holdout(N, holdout_frac=0.20, seed=r6_seed)
    seed_indices: set[int] = set()
    uids = orig_user_indices if orig_user_indices is not None else list(range(len(api_users)))

    for orig_ui, u in zip(uids, api_users):
        tsp = make_temporal_split(u.listens, train_frac=0.80)
        csp = make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + int(orig_ui))
        for evs in (tsp.train_events, csp.train_events):
            cnt: dict[int, int] = {}
            for _, idx in evs:
                cnt[idx] = cnt.get(idx, 0) + 1
            top_k = sorted(cnt.keys(), key=lambda x: (-cnt[x], x))[:top_k_per_user]
            seed_indices.update(top_k)

        r6_te_arts = {int(track_artist_id[idx]) for _, idx in u.listens if idx in held_r6}
        r6_cnt: dict[int, int] = {}
        for _, idx in u.listens:
            if idx not in held_r6 and int(track_artist_id[idx]) not in r6_te_arts:
                r6_cnt[idx] = r6_cnt.get(idx, 0) + 1
        top_r6 = sorted(r6_cnt.keys(), key=lambda x: (-r6_cnt[x], x))[:top_k_per_user]
        seed_indices.update(top_r6)

    dz_aids = sorted(
        {
            int(catalog_meta[i].get("deezer_artist_id") or 0)
            for i in seed_indices
            if int(catalog_meta[i].get("deezer_artist_id") or 0) > 0
        }
    )
    return sorted(seed_indices), dz_aids


def collect_seeds_from_train_items(
    catalog_meta: list[dict],
    t_items: list[tuple[np.ndarray, np.ndarray]],
    c_items: list[tuple[np.ndarray, np.ndarray]],
    r6_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    top_k_per_user: int = 6,
) -> tuple[list[int], list[int]]:
    """Collect deduplicated top-K training seeds directly from exact evaluated train splits (zero split mismatch)."""
    seed_indices: set[int] = set()
    for split_list in (t_items, c_items, r6_items):
        for idxs, w in split_list:
            if len(idxs) == 0:
                continue
            pairs = sorted(zip(idxs.tolist(), w.tolist()), key=lambda kv: (-kv[1], kv[0]))[:top_k_per_user]
            for tid, _ in pairs:
                seed_indices.add(int(tid))
    dz_aids = sorted(
        {
            int(catalog_meta[i].get("deezer_artist_id") or 0)
            for i in seed_indices
            if int(catalog_meta[i].get("deezer_artist_id") or 0) > 0
        }
    )
    return sorted(seed_indices), dz_aids


def _score_ug1k_ytm_candidate(
    cand: dict,
    want_artist: str,
    want_title: str,
    want_vtoks: frozenset[str],
) -> float:
    """Score a `ytmusicapi` song search result with hard artist & title similarity floors."""
    c_title_raw = cand.get("title") or ""
    c_title = norm_title(c_title_raw)
    c_artists_raw = [a.get("name") or "" for a in (cand.get("artists") or []) if isinstance(a, dict)]
    c_artists = [norm_artist(a) for a in c_artists_raw if norm_artist(a)]
    if not want_artist or not want_title or not c_title or not c_artists:
        return 0.0
    if want_vtoks != version_tokens(c_title_raw):
        return 0.0

    art_scores = [float(fuzz.token_sort_ratio(want_artist, a)) for a in c_artists]
    joined = norm_artist(" ".join(c_artists_raw))
    if joined:
        art_scores.append(float(fuzz.token_sort_ratio(want_artist, joined)))
    a_sim = max(art_scores) if art_scores else 0.0
    t_sim = float(fuzz.token_sort_ratio(want_title, c_title))
    if a_sim < 65.0 or t_sim < 65.0:
        return 0.0
    return float(0.45 * a_sim + 0.55 * t_sim)


def cache_ug1k_deezer(
    bench_dir: Path,
    dz_aids: list[int],
    *,
    max_workers: int = 6,
    min_interval: float = 0.115,
) -> dict[str, dict]:
    """Cache Deezer `/artist/{id}/related` and `/artist/{id}/radio` for all 250-user seed artists."""
    cache_p = bench_dir / "api_cache" / "deezer_artist_recs.json"
    cache: dict[str, dict] = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    todo = [aid for aid in dz_aids if str(aid) not in cache]
    log.info("Deezer API cache (250-user subset): %d todo / %d unique Deezer seed artists", len(todo), len(dz_aids))
    if not todo:
        return cache

    dz = PoliteClient(min_interval=min_interval, timeout=18.0)
    try:
        def _one(aid: int) -> tuple[str, dict | None]:
            rel_d = dz.get_json(f"{DZ_BASE}/artist/{aid}/related", params={"limit": 30})
            rad_d = dz.get_json(f"{DZ_BASE}/artist/{aid}/radio", params={"limit": 40})
            if rel_d is None and rad_d is None:
                # Transient network failure: do NOT permanently cache empty recs
                return str(aid), None
            related = [
                {
                    "dz_artist_id": int(a.get("id") or 0),
                    "norm_artist": norm_artist(a.get("name") or ""),
                    "rank_idx": idx,
                }
                for idx, a in enumerate((rel_d or {}).get("data") or [])
            ]
            radio = []
            for idx, t in enumerate((rad_d or {}).get("data") or []):
                a = t.get("artist") or {}
                radio.append(
                    {
                        "dz_track_id": int(t.get("id") or 0),
                        "dz_artist_id": int(a.get("id") or 0),
                        "title": t.get("title") or "",
                        "norm_artist": norm_artist(a.get("name") or ""),
                        "norm_title": norm_title(t.get("title") or ""),
                        "rank_idx": idx,
                    }
                )
            return str(aid), {"related": related, "radio": radio}

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_one, aid) for aid in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    k, val = fut.result()
                    if val is not None:
                        cache[k] = val
                except Exception as e:  # noqa: BLE001
                    log.debug("deezer rec err: %s", e)
                if i % 150 == 0 or i == len(todo):
                    _atomic_write_json(cache_p, cache)
                    log.info("  Deezer artist recs cached: %d/%d", i, len(todo))
    finally:
        dz.close()
    _atomic_write_json(cache_p, cache)
    return cache


def cache_ug1k_ytm(
    bench_dir: Path,
    catalog_meta: list[dict],
    seed_indices: list[int],
    *,
    radio_limit: int = 30,
    max_workers: int = 6,
    min_interval: float = 0.14,
    checkpoint_every: int = 80,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Cache YTM Radio + 'Fans might also like' related artists for deduplicated 250-user seeds."""
    import requests
    from ytmusicapi import YTMusic

    cache_p = bench_dir / "api_cache" / "ytm_radio_cache.json"
    cache: dict[str, Any] = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    cache.setdefault("related_artists", {})

    seed_metas = [catalog_meta[i] for i in seed_indices]
    todo_tr = [m for m in seed_metas if str(m["track_id"]) not in cache]
    log.info("YTM Radio cache (250-user subset): %d todo / %d unique seed tracks", len(todo_tr), len(seed_metas))

    rate_lock = threading.Lock()
    last_ts = [0.0]
    tls = threading.local()

    def _pace() -> None:
        with rate_lock:
            now = time.monotonic()
            wait = min_interval - (now - last_ts[0])
            if wait > 0:
                time.sleep(wait)
            last_ts[0] = time.monotonic()

    def _get_ytm() -> YTMusic:
        ytm = getattr(tls, "ytm", None)
        if ytm is None:
            sess = requests.Session()
            orig_req = sess.request

            def _req(method, url, **kwargs):
                kwargs.setdefault("timeout", timeout)
                return orig_req(method, url, **kwargs)

            sess.request = _req  # type: ignore[method-assign]
            ytm = YTMusic(requests_session=sess)
            tls.ytm = ytm
        return ytm

    def _fetch_track(meta: dict) -> tuple[str, dict | None]:
        tid_s = str(meta["track_id"])
        want_a = meta["norm_artist"]
        want_t = meta["norm_title"]
        want_vt = version_tokens(meta["title"])
        ytm = _get_ytm()
        query = f"{meta['artist']} {meta['title']}"
        best_cand = None
        best_sc = -1.0
        search_ok = False
        for attempt in range(3):
            try:
                _pace()
                results = ytm.search(query, filter="songs", limit=6) or []
                search_ok = True
                for c in results:
                    if not c.get("videoId"):
                        continue
                    sc = _score_ug1k_ytm_candidate(c, want_a, want_t, want_vt)
                    if sc > best_sc:
                        best_sc = sc
                        best_cand = c
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.8 * (attempt + 1))

        if not search_ok:
            return tid_s, None
        if best_cand is None or best_sc < 68.0:
            return tid_s, {"seed_video_id": None, "match_score": round(max(best_sc, 0.0), 2), "status": "not_found", "radio": []}

        vid = best_cand["videoId"]
        radio_out: list[dict] = []
        radio_ok = False
        for attempt in range(3):
            try:
                _pace()
                wp = ytm.get_watch_playlist(videoId=vid, radio=True, limit=radio_limit) or {}
                radio_ok = True
                rank = 0
                for tr in wp.get("tracks") or []:
                    if (tr.get("videoId") or "") == vid:
                        continue
                    ent = _extract_ytm_radio_entry(tr, rank)
                    if ent["norm_artist"] and ent["norm_title"]:
                        radio_out.append(ent)
                        rank += 1
                break
            except Exception:  # noqa: BLE001
                time.sleep(1.0 * (attempt + 1))

        if not radio_ok:
            return tid_s, None
        return tid_s, {
            "seed_video_id": vid,
            "match_score": round(best_sc, 2),
            "status": "ok" if radio_out else "empty_radio",
            "radio": radio_out,
        }

    if todo_tr:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_fetch_track, m) for m in todo_tr]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    k, val = fut.result()
                    if val is not None:
                        cache[k] = val
                except Exception as e:  # noqa: BLE001
                    log.debug("ytm track err: %s", e)
                if i % checkpoint_every == 0 or i == len(todo_tr):
                    _atomic_write_json(cache_p, cache)
                    log.info("  YTM radio tracks cached: %d/%d", i, len(todo_tr))

    # Related artists for unique seed artists
    rel_map: dict[str, dict] = cache["related_artists"]
    uniq_art: dict[str, str] = {}
    for m in seed_metas:
        uniq_art.setdefault(m["norm_artist"], m["artist"])
    todo_art = [(na, raw) for na, raw in sorted(uniq_art.items()) if na not in rel_map]
    log.info("YTM related artists (250-user subset): %d todo / %d unique seed artists", len(todo_art), len(uniq_art))

    def _fetch_artist(want_na: str, raw_name: str) -> tuple[str, dict | None]:
        ytm = _get_ytm()
        best_c = None
        best_sc = -1.0
        search_ok = False
        for attempt in range(3):
            try:
                _pace()
                res = ytm.search(raw_name, filter="artists", limit=5) or []
                search_ok = True
                for c in res:
                    bid = c.get("browseId") or ""
                    aname = c.get("artist") or ""
                    if not bid or not aname:
                        continue
                    sc = float(fuzz.token_sort_ratio(want_na, norm_artist(aname)))
                    if sc > best_sc:
                        best_sc = sc
                        best_c = c
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.8 * (attempt + 1))

        if not search_ok:
            return want_na, None
        if best_c is None or best_sc < 75.0:
            return want_na, {"browse_id": None, "status": "not_found", "related": []}

        bid = best_c["browseId"]
        rel_out: list[dict] = []
        rel_ok = False
        for attempt in range(3):
            try:
                _pace()
                info = ytm.get_artist(bid) or {}
                rel_ok = True
                r_sec = info.get("related") or {}
                r_items = r_sec.get("results") if isinstance(r_sec, dict) else []
                for rank_idx, item in enumerate(r_items or []):
                    nm = item.get("title") or item.get("artist") or ""
                    na = norm_artist(nm)
                    if na:
                        rel_out.append({"name": nm, "norm_artist": na, "rank_idx": rank_idx})
                break
            except Exception:  # noqa: BLE001
                time.sleep(1.0 * (attempt + 1))

        if not rel_ok:
            return want_na, None
        return want_na, {"browse_id": bid, "status": "ok" if rel_out else "empty_related", "related": rel_out}

    if todo_art:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_fetch_artist, na, raw) for na, raw in todo_art]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    k, val = fut.result()
                    if val is not None:
                        rel_map[k] = val
                except Exception as e:  # noqa: BLE001
                    log.debug("ytm artist err: %s", e)
                if i % checkpoint_every == 0 or i == len(todo_art):
                    _atomic_write_json(cache_p, cache)
                    log.info("  YTM related artists cached: %d/%d", i, len(todo_art))

    _atomic_write_json(cache_p, cache)
    return cache


def cache_ug1k_tidal(
    bench_dir: Path,
    catalog_meta: list[dict],
    seed_indices: list[int],
    *,
    extra_isrc_indices: list[int] | None = None,
    env_path: Path = DEFAULT_TIDAL_ENV,
    dz_workers: int = 6,
    tidal_workers: int = 4,
    tidal_min_interval: float = 0.16,
    checkpoint_every: int = 80,
) -> dict[str, dict]:
    """Cache Tidal OpenAPI v2 (`similarTracks` + `similarArtists`) for seed tracks + catalog/test ISRCs."""
    cache_p = bench_dir / "api_cache" / "tidal_v2_cache.json"
    cache: dict[str, dict] = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    cache.setdefault("isrc_by_track_id", {})
    cache.setdefault("track_by_track_id", {})
    cache.setdefault("similar_tracks", {})
    cache.setdefault("similar_artists", {})

    seed_metas = [catalog_meta[i] for i in seed_indices]
    isrc_idx_all = sorted(set(seed_indices) | set(extra_isrc_indices or []))
    isrc_metas = [catalog_meta[i] for i in isrc_idx_all if 0 <= i < len(catalog_meta)]
    todo_isrc = [m for m in isrc_metas if str(m["track_id"]) not in cache["isrc_by_track_id"]]
    log.info("Tidal v2 Step 1 (ISRC lookup): %d todo / %d seed+target tracks", len(todo_isrc), len(isrc_metas))
    if todo_isrc:
        dz = PoliteClient(min_interval=0.115, timeout=18.0)
        try:
            def _isrc(m: dict) -> tuple[str, str | None]:
                tid = str(m["track_id"])
                direct_isrc = str(m.get("isrc") or "").strip().upper()
                if direct_isrc:
                    return tid, direct_isrc
                dz_tid = int(m.get("deezer_track_id") or 0)
                if dz_tid > 0:
                    d = dz.get_json(f"{DZ_BASE}/track/{dz_tid}")
                    if d is None:
                        return tid, None
                    return tid, ((d or {}).get("isrc") or "").strip().upper()
                # Non-Deezer track fallback: search Deezer by artist + title to recover ISRC if available
                want_a, want_t = m.get("norm_artist") or "", m.get("norm_title") or ""
                if want_a and want_t:
                    q = f"{m.get('artist', '')} {m.get('title', '')}".strip()
                    sr = dz.get_json(f"{DZ_BASE}/search/track", params={"q": q, "limit": 3})
                    if sr is None:
                        return tid, None
                    for cand in sr.get("data") or []:
                        ca = norm_artist((cand.get("artist") or {}).get("name") or "")
                        ct = norm_title(cand.get("title") or "")
                        if fuzz.ratio(want_a, ca) >= 85 and fuzz.ratio(want_t, ct) >= 85:
                            cid_hit = int(cand.get("id") or 0)
                            if cid_hit > 0:
                                d2 = dz.get_json(f"{DZ_BASE}/track/{cid_hit}")
                                if d2 is not None and d2.get("isrc"):
                                    return tid, str(d2["isrc"]).strip().upper()
                return tid, ""

            with ThreadPoolExecutor(max_workers=dz_workers) as ex:
                futs = [ex.submit(_isrc, m) for m in todo_isrc]
                for i, fut in enumerate(as_completed(futs), 1):
                    try:
                        k, v = fut.result()
                        if v is not None:
                            cache["isrc_by_track_id"][k] = v
                    except Exception as e:  # noqa: BLE001
                        log.debug("deezer isrc fetch err: %s", e)
                    if i % 200 == 0 or i == len(todo_isrc):
                        _atomic_write_json(cache_p, cache)
                        log.info("  ISRCs cached: %d/%d", i, len(todo_isrc))
        finally:
            dz.close()

    cid, csec = load_tidal_credentials(env_path)
    tidal = TidalV2Client(cid, csec, min_interval=tidal_min_interval)
    try:
        todo_lookup: list[tuple[str, str]] = []
        for m in seed_metas:
            tid_s = str(m["track_id"])
            if tid_s in cache["track_by_track_id"]:
                continue
            isrc = cache["isrc_by_track_id"].get(tid_s, "")
            if isrc:
                todo_lookup.append((tid_s, isrc))
            else:
                cache["track_by_track_id"][tid_s] = {"tidal_track_id": None, "tidal_artist_ids": [], "isrc": ""}

        log.info("Tidal v2 Step 2 (batch ISRC lookup): %d todo tracks", len(todo_lookup))
        for b0 in range(0, len(todo_lookup), 20):
            batch = todo_lookup[b0 : b0 + 20]
            found = tidal.lookup_tracks_by_isrcs(sorted({isrc for _, isrc in batch}))
            for tid_s, isrc in batch:
                hit = found.get(isrc)
                if hit:
                    cache["track_by_track_id"][tid_s] = {
                        "tidal_track_id": hit["tidal_track_id"],
                        "tidal_artist_ids": hit["tidal_artist_ids"],
                        "isrc": isrc,
                    }
                else:
                    cache["track_by_track_id"][tid_s] = {"tidal_track_id": None, "tidal_artist_ids": [], "isrc": isrc}
            if ((b0 // 20) + 1) % 15 == 0 or b0 + 20 >= len(todo_lookup):
                _atomic_write_json(cache_p, cache)

        matched_tids = sorted({v["tidal_track_id"] for v in cache["track_by_track_id"].values() if v.get("tidal_track_id")})
        todo_st = [t for t in matched_tids if t not in cache["similar_tracks"]]
        log.info("Tidal v2 Step 3 (similarTracks): %d todo / %d matched tracks", len(todo_st), len(matched_tids))
        if todo_st:
            with ThreadPoolExecutor(max_workers=tidal_workers) as ex:
                futs = {ex.submit(tidal.get_similar_tracks, t): t for t in todo_st}
                for i, fut in enumerate(as_completed(futs), 1):
                    t = futs[fut]
                    try:
                        cache["similar_tracks"][t] = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.debug("tidal similar_tracks transient err for %s: %s", t, e)
                    if i % checkpoint_every == 0 or i == len(todo_st):
                        _atomic_write_json(cache_p, cache)
                        log.info("  Tidal similarTracks cached: %d/%d", i, len(todo_st))

        matched_aids = sorted({v["tidal_artist_ids"][0] for v in cache["track_by_track_id"].values() if v.get("tidal_artist_ids")})
        todo_sa = [a for a in matched_aids if a not in cache["similar_artists"]]
        log.info("Tidal v2 Step 4 (similarArtists): %d todo / %d matched artists", len(todo_sa), len(matched_aids))
        if todo_sa:
            with ThreadPoolExecutor(max_workers=tidal_workers) as ex:
                futs = {ex.submit(tidal.get_similar_artists, a): a for a in todo_sa}
                for i, fut in enumerate(as_completed(futs), 1):
                    a = futs[fut]
                    try:
                        cache["similar_artists"][a] = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.debug("tidal similar_artists transient err for %s: %s", a, e)
                    if i % checkpoint_every == 0 or i == len(todo_sa):
                        _atomic_write_json(cache_p, cache)
                        log.info("  Tidal similarArtists cached: %d/%d", i, len(todo_sa))
    finally:
        tidal.close()

    _atomic_write_json(cache_p, cache)
    return cache


def score_and_audit_commercial_apis(
    bench_dir: Path,
    catalog_meta: list[dict],
    api_users: list,
    api_t_items: list[tuple[np.ndarray, np.ndarray]],
    api_c_items: list[tuple[np.ndarray, np.ndarray]],
    api_r6_items: list[tuple[np.ndarray, np.ndarray]],
    api_c_seen_artists: list[set[int]],
    api_c_test_tracks: list[set[int]],
    track_artist_id: np.ndarray,
    *,
    top_k_per_user: int = 6,
    r6_seed: int = 7,
) -> dict[str, dict]:
    """Fetch caches (resumable), score all 3 commercial APIs on the 250-user subset, and audit miss rates."""
    N = len(catalog_meta)
    U_api = len(api_users)

    seed_indices, dz_aids = collect_seeds_from_train_items(
        catalog_meta, api_t_items, api_c_items, api_r6_items, top_k_per_user=top_k_per_user
    )
    test_isrc_indices = sorted({int(i) for s in api_c_test_tracks for i in s if 0 <= int(i) < N})

    dz_cache = cache_ug1k_deezer(bench_dir, dz_aids)
    ytm_cache = cache_ug1k_ytm(bench_dir, catalog_meta, seed_indices)
    tidal_cache = cache_ug1k_tidal(
        bench_dir, catalog_meta, seed_indices, extra_isrc_indices=test_isrc_indices
    )

    matcher_ytm = CatalogMatcher(catalog_meta)
    matcher_tidal = CatalogMatcher(catalog_meta, isrc_by_track_id=tidal_cache.get("isrc_by_track_id"))

    def _top_k_items_to_dict(idxs: np.ndarray, w: np.ndarray) -> dict[int, float]:
        # Restrict each user strictly to their OWN top-K seeds (eliminates cross-user cache coupling!)
        pairs = sorted(zip(idxs.tolist(), w.tolist()), key=lambda kv: (-kv[1], kv[0]))[:top_k_per_user]
        return {int(i): float(wt) for i, wt in pairs}

    def _build_scores(api_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        st = np.zeros((U_api, N), dtype=np.float32)
        sc = np.zeros((U_api, N), dtype=np.float32)
        sr = np.zeros((U_api, N), dtype=np.float32)
        for ui in range(U_api):
            for mat, (idxs, w) in ((st, api_t_items[ui]), (sc, api_c_items[ui]), (sr, api_r6_items[ui])):
                tw = _top_k_items_to_dict(idxs, w)
                if api_name == "deezer_radio_api":
                    d = map_deezer_scores(tw, catalog_meta, dz_cache)
                elif api_name == "ytm_radio_api":
                    d = map_ytm_plus_related_scores(tw, catalog_meta, ytm_cache, matcher=matcher_ytm)
                else:
                    d = map_tidal_scores(tw, catalog_meta, tidal_cache, matcher=matcher_tidal)
                for k, v in d.items():
                    mat[ui, k] = float(v)
        return st, sc, sr

    # Coverage / Miss-Rate Diagnostics on underground seeds & held-out cold test tracks!
    seed_metas = [catalog_meta[i] for i in seed_indices]
    uniq_seed_artists = sorted({m["norm_artist"] for m in seed_metas})
    art_to_dz: dict[str, int] = {}
    for m in catalog_meta:
        daid = int(m.get("deezer_artist_id") or 0)
        if daid > 0:
            art_to_dz.setdefault(m["norm_artist"], daid)

    # Deezer seed coverage
    dz_art_found = sum(1 for na in uniq_seed_artists if art_to_dz.get(na, 0) > 0)
    dz_art_recs = sum(
        1 for na in uniq_seed_artists
        if art_to_dz.get(na, 0) > 0
        and (
            bool((dz_cache.get(str(art_to_dz[na])) or {}).get("related"))
            or bool((dz_cache.get(str(art_to_dz[na])) or {}).get("radio"))
        )
    )
    dz_tr_found = sum(1 for m in seed_metas if int(m.get("deezer_track_id") or 0) > 0)

    # YTM seed coverage
    ytm_tr_found = sum(1 for m in seed_metas if (ytm_cache.get(str(m["track_id"])) or {}).get("seed_video_id"))
    ytm_tr_radio = sum(1 for m in seed_metas if (ytm_cache.get(str(m["track_id"])) or {}).get("radio"))
    ytm_rel_map = ytm_cache.get("related_artists") or {}
    ytm_art_found = sum(1 for na in uniq_seed_artists if (ytm_rel_map.get(na) or {}).get("browse_id"))
    ytm_art_recs = sum(1 for na in uniq_seed_artists if (ytm_rel_map.get(na) or {}).get("related"))

    # Tidal v2 seed coverage
    t_tr_map = tidal_cache.get("track_by_track_id") or {}
    t_st_map = tidal_cache.get("similar_tracks") or {}
    t_sa_map = tidal_cache.get("similar_artists") or {}
    tid_isrc = sum(1 for m in seed_metas if (tidal_cache.get("isrc_by_track_id") or {}).get(str(m["track_id"])))
    tid_tr_found = sum(1 for m in seed_metas if (t_tr_map.get(str(m["track_id"])) or {}).get("tidal_track_id"))
    tid_tr_recs = sum(
        1 for m in seed_metas
        if (t_tr_map.get(str(m["track_id"])) or {}).get("tidal_track_id")
        and bool(t_st_map.get(str(t_tr_map[str(m["track_id"])]["tidal_track_id"])))
    )
    # Artist-level Tidal match across seed artists
    art_to_tidal_aids: dict[str, set[str]] = {}
    for m in seed_metas:
        tinfo = t_tr_map.get(str(m["track_id"])) or {}
        for aid in tinfo.get("tidal_artist_ids") or []:
            art_to_tidal_aids.setdefault(m["norm_artist"], set()).add(str(aid))
    tid_art_found = sum(1 for na in uniq_seed_artists if art_to_tidal_aids.get(na))
    tid_art_recs = sum(
        1 for na in uniq_seed_artists
        if any(bool(t_sa_map.get(aid)) for aid in art_to_tidal_aids.get(na, ()))
    )

    out: dict[str, dict] = {}
    seed_cov_map = {
        "deezer_radio_api": {
            "seed_tracks_total": len(seed_metas),
            "seed_tracks_found": dz_tr_found,
            "seed_tracks_miss_pct": round(100.0 * (1.0 - dz_tr_found / max(len(seed_metas), 1)), 2),
            "seed_artists_total": len(uniq_seed_artists),
            "seed_artists_found": dz_art_found,
            "seed_artists_miss_pct": round(100.0 * (1.0 - dz_art_found / max(len(uniq_seed_artists), 1)), 2),
            "seed_artists_with_recs_pct": round(100.0 * dz_art_recs / max(len(uniq_seed_artists), 1), 2),
        },
        "ytm_radio_api": {
            "seed_tracks_total": len(seed_metas),
            "seed_tracks_found": ytm_tr_found,
            "seed_tracks_miss_pct": round(100.0 * (1.0 - ytm_tr_found / max(len(seed_metas), 1)), 2),
            "seed_tracks_with_radio_pct": round(100.0 * ytm_tr_radio / max(len(seed_metas), 1), 2),
            "seed_artists_total": len(uniq_seed_artists),
            "seed_artists_found": ytm_art_found,
            "seed_artists_miss_pct": round(100.0 * (1.0 - ytm_art_found / max(len(uniq_seed_artists), 1)), 2),
            "seed_artists_with_recs_pct": round(100.0 * ytm_art_recs / max(len(uniq_seed_artists), 1), 2),
        },
        "tidal_v2_api": {
            "seed_tracks_total": len(seed_metas),
            "seed_tracks_with_isrc": tid_isrc,
            "seed_tracks_found": tid_tr_found,
            "seed_tracks_miss_pct": round(100.0 * (1.0 - tid_tr_found / max(len(seed_metas), 1)), 2),
            "seed_tracks_with_similar_pct": round(100.0 * tid_tr_recs / max(len(seed_metas), 1), 2),
            "seed_artists_total": len(uniq_seed_artists),
            "seed_artists_found": tid_art_found,
            "seed_artists_miss_pct": round(100.0 * (1.0 - tid_art_found / max(len(uniq_seed_artists), 1)), 2),
            "seed_artists_with_recs_pct": round(100.0 * tid_art_recs / max(len(uniq_seed_artists), 1), 2),
        },
    }

    for api_name in ("deezer_radio_api", "ytm_radio_api", "tidal_v2_api"):
        st, sc, sr = _build_scores(api_name)
        tot_test = 0
        reached_test = 0
        zero_hit_users = 0
        nonzero_cands: list[int] = []
        for ui in range(U_api):
            tgts = api_c_test_tracks[ui]
            if not tgts:
                continue
            seen_arr = np.fromiter(api_c_seen_artists[ui], dtype=np.int64, count=len(api_c_seen_artists[ui]))
            cand_c = np.where(~np.isin(track_artist_id, seen_arr))[0]
            scores_u = sc[ui, cand_c]
            nonzero_cands.append(int((scores_u > 0).sum()))
            for ti in tgts:
                tot_test += 1
                if sc[ui, ti] > 0:
                    reached_test += 1
            # Check if top-20 (breaking ties cleanly among nonzero only) has any hit
            nz_pos = cand_c[scores_u > 0]
            if len(nz_pos) == 0:
                zero_hit_users += 1
            else:
                order = np.argsort(-sc[ui, nz_pos], kind="mergesort")[:20]
                top20 = set(nz_pos[order].tolist())
                if not (top20 & tgts):
                    zero_hit_users += 1

        cov = {
            **seed_cov_map[api_name],
            "cold_test_tracks_total": tot_test,
            "cold_test_tracks_reached": reached_test,
            "cold_test_tracks_reached_pct": round(100.0 * reached_test / max(tot_test, 1), 2),
            "cold_test_tracks_missed_pct": round(100.0 * (1.0 - reached_test / max(tot_test, 1)), 2),
            "users_zero_hits_top20_pct": round(100.0 * zero_hit_users / max(U_api, 1), 2),
            "mean_scored_candidates_per_user": round(float(np.mean(nonzero_cands)) if nonzero_cands else 0.0, 1),
        }
        out[api_name] = {"temporal": st, "cold": sc, "r6": sr, "coverage_audit": cov}
        log.info("API coverage [%s]: %s", api_name, json.dumps(cov))

    return out
