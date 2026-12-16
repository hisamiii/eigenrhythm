"""Phase 6b external frontier recommender APIs: YouTube Music Radio & Tidal OpenAPI v2.

Provides:
  - Resumable, rate-limited, atomic-checkpointed caches for:
      * YouTube Music Radio (`api_cache/ytm_radio_cache.json`) via `ytmusicapi`
      * Tidal OpenAPI v2 (`api_cache/tidal_v2_cache.json`) via OAuth2 client_credentials
        (`/v2/tracks?filter[isrc]=...`, `/similarTracks`, `/similarArtists`)
  - Deterministic top-K seed selection deduplicated across all 258 users' training splits
  - Exact ISRC + normalized (artist, title) + `rapidfuzz` catalog matching & play-weighted scoring
    matching the exact `map_deezer_scores` protocol (zero temporal/artist/cold-track leakage).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    httpx = None  # type: ignore[assignment]
import numpy as np
try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    fuzz = None  # type: ignore[assignment]

from eigenrhythm.bench.corpus import DZ_BASE, PoliteClient
from eigenrhythm.textnorm import norm_artist, norm_title, split_artists, version_tokens

log = logging.getLogger(__name__)

TIDAL_AUTH_URL = "https://auth.tidal.com/v1/oauth2/token"
TIDAL_API_BASE = "https://openapi.tidal.com/v2"
DEFAULT_TIDAL_ENV = Path("~/.config/eigenrhythm/tidal.env")


# ---------------------------------------------------------------------------
# Helpers: atomic JSON checkpointing, env loading, deterministic seed union
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON atomically via temp file + rename so partial checkpoints are never corrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def load_tidal_credentials(env_path: Path = DEFAULT_TIDAL_ENV) -> tuple[str, str]:
    """Load TIDAL_CLIENT_ID and TIDAL_CLIENT_SECRET from env file or process env without logging."""
    cid = os.environ.get("TIDAL_CLIENT_ID", "").strip()
    csec = os.environ.get("TIDAL_CLIENT_SECRET", "").strip()
    p = env_path.expanduser()
    if (not cid or not csec) and p.exists():
        for raw_line in p.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == "TIDAL_CLIENT_ID" and not cid:
                cid = v
            elif k == "TIDAL_CLIENT_SECRET" and not csec:
                csec = v
    if not cid or not csec:
        raise RuntimeError(f"missing Tidal OAuth2 credentials (checked env and {p})")
    return cid, csec


def make_zero_play_holdout(
    n_tracks: int,
    *,
    holdout_frac: float = 0.20,
    seed: int = 7,
    track_artist_id: np.ndarray | list[int] | None = None,
) -> set[int]:
    """Deterministic global catalog holdout for Regime 6 (zero-play cold-start).

    When `track_artist_id` is supplied, holds out ENTIRE artists (matching `ug1k` strict zero-play
    cold-start) so zero seen-artist siblings remain in training or LOO artist embeddings.
    """
    rng = np.random.default_rng(seed)
    n_hold = max(1, int(round(n_tracks * holdout_frac)))
    n_hold = min(n_hold, max(1, n_tracks - 1))
    if track_artist_id is not None:
        arts = np.asarray(track_artist_id, dtype=np.int64)
        if len(arts) != int(n_tracks):
            raise ValueError(f"track_artist_id length {len(arts)} != n_tracks {n_tracks}")
        by_art: dict[int, list[int]] = {}
        for ti, a in enumerate(arts.tolist()):
            by_art.setdefault(int(a), []).append(ti)
        uniq_arts = np.asarray(sorted(by_art.keys()), dtype=np.int64)
        if len(uniq_arts) >= 2:
            perm = rng.permutation(uniq_arts)
            held: set[int] = set()
            for a_id in perm:
                t_list = by_art[int(a_id)]
                # Leave at least 1 unheld artist in catalog
                if len(held) + len(t_list) >= int(n_tracks) and held:
                    break
                held.update(t_list)
                if len(held) >= n_hold:
                    break
            if held:
                return held
    return {int(x) for x in rng.choice(n_tracks, size=n_hold, replace=False)}


def collect_frontier_seed_tracks(
    bench_dir: Path,
    *,
    top_k_per_user: int = 8,
    r6_seed: int = 7,
) -> tuple[list[dict], list[int]]:
    """Return `(catalog_meta, sorted_seed_cat_indices)` covering all 258 users' top-K training seeds.

    Covers temporal train, cold_unseen_artist train, and zero_play_cold_start train splits so
    every unique track is queried at most once across all 258 users and all evaluation regimes.
    """
    from eigenrhythm.bench.eval_suite import (
        load_corpus_metadata_only,
        make_cold_artist_split,
        make_temporal_split,
    )

    data = load_corpus_metadata_only(bench_dir)
    users = data["users"]
    art = data["track_artist_id"]
    cat_meta: list[dict] = data["catalog"]
    N = data["N"]

    held_r6 = make_zero_play_holdout(N, holdout_frac=0.20, seed=r6_seed)
    seed_indices: set[int] = set()

    for ui, u in enumerate(users):
        tsp = make_temporal_split(u.listens, train_frac=0.80)
        csp = make_cold_artist_split(u.listens, art, holdout_frac=0.20, seed=42 + ui)

        for events in (tsp.train_events, csp.train_events):
            counts: dict[int, int] = {}
            for _, idx in events:
                counts[idx] = counts.get(idx, 0) + 1
            top_k = sorted(counts.keys(), key=lambda x: (-counts[x], x))[:top_k_per_user]
            seed_indices.update(top_k)

        r6_counts: dict[int, int] = {}
        for _, idx in u.listens:
            if idx not in held_r6:
                r6_counts[idx] = r6_counts.get(idx, 0) + 1
        top_r6 = sorted(r6_counts.keys(), key=lambda x: (-r6_counts[x], x))[:top_k_per_user]
        seed_indices.update(top_r6)

    return cat_meta, sorted(seed_indices)


# ---------------------------------------------------------------------------
# 1. YouTube Music Radio Cache (`ytm_radio_cache.json`)
# ---------------------------------------------------------------------------


def _score_ytm_candidate(
    cand: dict,
    want_artist: str,
    want_title: str,
    want_vtoks: frozenset[str],
) -> float:
    """Score a `ytmusicapi` song search result against target normalized `(artist, title)`."""
    c_title_raw = cand.get("title") or ""
    c_title = norm_title(c_title_raw)
    c_artists_raw = [a.get("name") or "" for a in (cand.get("artists") or []) if isinstance(a, dict)]
    c_artists = [norm_artist(a) for a in c_artists_raw if norm_artist(a)]
    if not c_title or not c_artists:
        return 0.0

    # Best artist similarity across listed artists or joined string
    art_scores = [fuzz.token_sort_ratio(want_artist, a) for a in c_artists]
    joined = norm_artist(" ".join(c_artists_raw))
    if joined:
        art_scores.append(fuzz.token_sort_ratio(want_artist, joined))
    a_sim = max(art_scores) if art_scores else 0.0
    t_sim = fuzz.token_sort_ratio(want_title, c_title)

    # Penalize remix/live/cover mismatch
    c_vtoks = version_tokens(c_title_raw)
    v_pen = 0.0 if (want_vtoks == c_vtoks) else 15.0
    return float(0.45 * a_sim + 0.55 * t_sim - v_pen)


def _extract_ytm_radio_entry(track: dict, rank_idx: int) -> dict:
    title_raw = track.get("title") or ""
    arts = [a.get("name") or "" for a in (track.get("artists") or []) if isinstance(a, dict) and a.get("name")]
    art_raw = arts[0] if arts else ""
    all_norm_arts = [norm_artist(a) for a in arts if norm_artist(a)]
    return {
        "video_id": track.get("videoId") or "",
        "artist": art_raw,
        "title": title_raw,
        "norm_artist": norm_artist(art_raw),
        "norm_artists": all_norm_arts,
        "norm_title": norm_title(title_raw),
        "rank_idx": rank_idx,
    }


def cache_ytm_radio(
    bench_dir: Path,
    *,
    top_k_per_user: int = 8,
    radio_limit: int = 30,
    max_workers: int = 6,
    min_interval: float = 0.14,
    checkpoint_every: int = 50,
    timeout: float = 20.0,
) -> dict:
    """Fetch & checkpoint YouTube Music Radio playlists for deduplicated top-K user seed tracks."""
    import requests
    from ytmusicapi import YTMusic

    cache_p = bench_dir / "api_cache" / "ytm_radio_cache.json"
    cache: dict[str, dict] = json.loads(cache_p.read_text()) if cache_p.exists() else {}

    cat_meta, seed_indices = collect_frontier_seed_tracks(bench_dir, top_k_per_user=top_k_per_user)
    todo = [cat_meta[i] for i in seed_indices if str(cat_meta[i]["track_id"]) not in cache]
    log.info(
        "YTM Radio cache: %d todo / %d unique top-%d seed tracks (already cached: %d)",
        len(todo), len(seed_indices), top_k_per_user, len(cache),
    )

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
            # Ensure every underlying HTTP call has a hard timeout
            orig_req = sess.request

            def _req_with_timeout(method, url, **kwargs):
                kwargs.setdefault("timeout", timeout)
                return orig_req(method, url, **kwargs)

            sess.request = _req_with_timeout  # type: ignore[method-assign]
            ytm = YTMusic(requests_session=sess)
            tls.ytm = ytm
        return ytm

    def _fetch_one(meta: dict) -> tuple[str, dict]:
        tid_str = str(meta["track_id"])
        artist = meta["artist"]
        title = meta["title"]
        want_a = meta["norm_artist"]
        want_t = meta["norm_title"]
        want_vt = version_tokens(title)

        ytm = _get_ytm()
        query = f"{artist} {title}"
        best_cand = None
        best_score = -1.0

        for attempt in range(3):
            try:
                _pace()
                results = ytm.search(query, filter="songs", limit=8) or []
                for cand in results:
                    if not cand.get("videoId"):
                        continue
                    sc = _score_ytm_candidate(cand, want_a, want_t, want_vt)
                    if sc > best_score:
                        best_score = sc
                        best_cand = cand
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    log.debug("ytm search failed for %s (%s - %s): %s", tid_str, artist, title, e)
                else:
                    time.sleep(1.0 * (attempt + 1))

        if best_cand is None or best_score < 62.0:
            return tid_str, {
                "seed_video_id": None,
                "match_score": round(max(best_score, 0.0), 2),
                "status": "not_found",
                "radio": [],
            }

        vid = best_cand["videoId"]
        radio_out: list[dict] = []
        for attempt in range(3):
            try:
                _pace()
                wp = ytm.get_watch_playlist(videoId=vid, radio=True, limit=radio_limit) or {}
                raw_tracks = wp.get("tracks") or []
                rank = 0
                for tr in raw_tracks:
                    r_vid = tr.get("videoId") or ""
                    # Skip the seed song itself (usually position 0)
                    if r_vid == vid:
                        continue
                    entry = _extract_ytm_radio_entry(tr, rank)
                    if entry["norm_artist"] and entry["norm_title"]:
                        radio_out.append(entry)
                        rank += 1
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    log.debug("ytm radio failed for %s (%s): %s", tid_str, vid, e)
                else:
                    time.sleep(1.2 * (attempt + 1))

        seed_arts = [a.get("name") or "" for a in (best_cand.get("artists") or []) if isinstance(a, dict)]
        return tid_str, {
            "seed_video_id": vid,
            "seed_artist": seed_arts[0] if seed_arts else "",
            "seed_title": best_cand.get("title") or "",
            "match_score": round(best_score, 2),
            "status": "ok" if radio_out else "empty_radio",
            "radio": radio_out,
        }

    done = 0
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_fetch_one, m) for m in todo]
            for fut in as_completed(futs):
                try:
                    k, val = fut.result()
                    cache[k] = val
                except Exception as e:  # noqa: BLE001
                    log.debug("ytm worker error: %s", e)
                done += 1
                if done % checkpoint_every == 0 or done == len(todo):
                    _atomic_write_json(cache_p, cache)
                    ok_so_far = sum(1 for v in cache.values() if v.get("radio"))
                    log.info(
                        "YTM Radio cached: %d/%d new (%d total cached, %d nonempty)",
                        done, len(todo), len(cache), ok_so_far,
                    )

    nonempty = sum(1 for k, v in cache.items() if k != "related_artists" and isinstance(v, dict) and v.get("radio"))
    cached_seeds = sum(1 for k in cache if k != "related_artists")
    summary = {
        "seed_tracks_target": len(seed_indices),
        "cached_total": cached_seeds,
        "nonempty_radio": nonempty,
        "coverage_pct": round(100.0 * nonempty / max(len(seed_indices), 1), 2),
    }
    log.info("YTM Radio cache done: %s", summary)
    return summary


def cache_ytm_related_artists(
    bench_dir: Path,
    *,
    top_k_per_user: int = 8,
    max_workers: int = 6,
    min_interval: float = 0.14,
    checkpoint_every: int = 50,
    timeout: float = 20.0,
) -> dict:
    """Fetch YTM 'Fans might also like' related artists for all unique seed artists.

    Checkpoints directly into `api_cache/ytm_radio_cache.json` under top-level key
    `"related_artists"` while keeping all existing track-radio entries untouched.
    """
    import requests
    from ytmusicapi import YTMusic

    cache_p = bench_dir / "api_cache" / "ytm_radio_cache.json"
    cache: dict[str, Any] = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    rel_map: dict[str, dict] = cache.setdefault("related_artists", {})

    cat_meta, seed_indices = collect_frontier_seed_tracks(bench_dir, top_k_per_user=top_k_per_user)
    uniq_artists: dict[str, str] = {}
    for i in seed_indices:
        m = cat_meta[i]
        uniq_artists.setdefault(m["norm_artist"], m["artist"])

    todo = [(na, raw) for na, raw in sorted(uniq_artists.items()) if na not in rel_map]
    log.info(
        "YTM related_artists cache: %d todo / %d unique seed artists (already cached: %d)",
        len(todo), len(uniq_artists), len(rel_map),
    )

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

            def _req_with_timeout(method, url, **kwargs):
                kwargs.setdefault("timeout", timeout)
                return orig_req(method, url, **kwargs)

            sess.request = _req_with_timeout  # type: ignore[method-assign]
            ytm = YTMusic(requests_session=sess)
            tls.ytm = ytm
        return ytm

    def _fetch_one_artist(want_na: str, raw_name: str) -> tuple[str, dict]:
        ytm = _get_ytm()
        best_cand = None
        best_score = -1.0

        for attempt in range(3):
            try:
                _pace()
                results = ytm.search(raw_name, filter="artists", limit=5) or []
                for cand in results:
                    bid = cand.get("browseId")
                    cname = cand.get("artist") or ""
                    cna = norm_artist(cname)
                    if not bid or not cna:
                        continue
                    sc = float(fuzz.token_sort_ratio(want_na, cna))
                    if sc > best_score:
                        best_score = sc
                        best_cand = cand
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    log.debug("ytm artist search failed for %s: %s", raw_name, e)
                else:
                    time.sleep(1.0 * (attempt + 1))

        if best_cand is None or best_score < 72.0:
            return want_na, {
                "browse_id": None,
                "artist": "",
                "match_score": round(max(best_score, 0.0), 2),
                "status": "not_found",
                "related": [],
            }

        bid = str(best_cand["browseId"])
        rel_out: list[dict] = []
        for attempt in range(3):
            try:
                _pace()
                art_d = ytm.get_artist(bid) or {}
                raw_rel = (art_d.get("related") or {}).get("results") or []
                rank = 0
                for item in raw_rel:
                    nm = item.get("title") or ""
                    na = norm_artist(nm)
                    if not na:
                        continue
                    rel_out.append({
                        "browse_id": item.get("browseId") or "",
                        "name": nm,
                        "norm_artist": na,
                        "rank_idx": rank,
                    })
                    rank += 1
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    log.debug("ytm get_artist failed for %s (%s): %s", raw_name, bid, e)
                else:
                    time.sleep(1.2 * (attempt + 1))

        return want_na, {
            "browse_id": bid,
            "artist": best_cand.get("artist") or "",
            "match_score": round(best_score, 2),
            "status": "ok" if rel_out else "empty_related",
            "related": rel_out,
        }

    done = 0
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_fetch_one_artist, na, raw) for na, raw in todo]
            for fut in as_completed(futs):
                try:
                    k, val = fut.result()
                    rel_map[k] = val
                except Exception as e:  # noqa: BLE001
                    log.debug("ytm artist worker err: %s", e)
                done += 1
                if done % checkpoint_every == 0 or done == len(todo):
                    _atomic_write_json(cache_p, cache)
                    ok_n = sum(1 for v in rel_map.values() if v.get("related"))
                    log.info(
                        "YTM related_artists cached: %d/%d new (%d total, %d nonempty)",
                        done, len(todo), len(rel_map), ok_n,
                    )

    _atomic_write_json(cache_p, cache)
    nonempty = sum(1 for v in rel_map.values() if v.get("related"))
    summary = {
        "seed_artists_target": len(uniq_artists),
        "cached_total": len(rel_map),
        "nonempty_related": nonempty,
        "coverage_pct": round(100.0 * nonempty / max(len(uniq_artists), 1), 2),
    }
    log.info("YTM related_artists cache done: %s", summary)
    return summary


# ---------------------------------------------------------------------------
# 2. Tidal OpenAPI v2 Client & Cache (`tidal_v2_cache.json`)
# ---------------------------------------------------------------------------


class TidalV2Client:
    """Thread-safe Tidal OpenAPI v2 client with auto-refresh OAuth2 token & polite 429 handling."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        *,
        min_interval: float = 0.16,
        timeout: float = 20.0,
        country_code: str = "US",
    ):
        self._client_id = client_id
        self._client_secret = client_secret
        self.min_interval = min_interval
        self.country_code = country_code
        self._http = httpx.Client(timeout=timeout)
        self._tok_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._access_token: str = ""
        self._expires_at: float = 0.0
        self._last_req: float = 0.0

    def close(self) -> None:
        self._http.close()

    def _ensure_token(self, force_refresh: bool = False) -> str:
        with self._tok_lock:
            now = time.time()
            if not force_refresh and self._access_token and now < self._expires_at - 120.0:
                return self._access_token
            r = self._http.post(
                TIDAL_AUTH_URL,
                data={"grant_type": "client_credentials"},
                auth=(self._client_id, self._client_secret),
            )
            r.raise_for_status()
            payload = r.json()
            self._access_token = str(payload["access_token"])
            expires_in = float(payload.get("expires_in", 3600))
            self._expires_at = time.time() + expires_in
            log.info("Tidal OAuth2 token refreshed (expires_in=%.0fs)", expires_in)
            return self._access_token

    def _pace(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_req)
            if wait > 0:
                time.sleep(wait)
            self._last_req = time.monotonic()

    def get_json(self, path: str, params: list[tuple[str, str]] | dict[str, str] | None = None) -> dict | None:
        url = f"{TIDAL_API_BASE}{path}"
        for attempt in range(5):
            tok = self._ensure_token(force_refresh=(attempt > 0 and self._expires_at == 0.0))
            headers = {
                "Authorization": f"Bearer {tok}",
                "Accept": "application/vnd.api+json",
            }
            self._pace()
            try:
                r = self._http.get(url, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                log.debug("Tidal transport err on %s (attempt %d): %s", path, attempt + 1, e)
                time.sleep(min(10.0, 1.0 * (2**attempt)))
                continue

            if r.status_code == 200:
                return r.json()
            if r.status_code == 401:
                self._ensure_token(force_refresh=True)
                continue
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                try:
                    sleep_s = float(ra) if ra else (1.5 * (2**attempt))
                except ValueError:
                    sleep_s = 1.5 * (2**attempt)
                sleep_s = min(30.0, max(0.5, sleep_s))
                log.debug("Tidal 429 on %s, backing off %.1fs", path, sleep_s)
                time.sleep(sleep_s)
                continue
            if r.status_code >= 500:
                time.sleep(min(15.0, 1.0 * (2**attempt)))
                continue
            log.debug("Tidal HTTP %d on %s", r.status_code, path)
            return None
        return None

    def lookup_tracks_by_isrcs(self, isrcs: list[str]) -> dict[str, dict]:
        """Batch lookup up to 20 ISRCs -> `{isrc_upper: {tidal_track_id, tidal_artist_ids, title, artist}}`."""
        if not isrcs:
            return {}
        params: list[tuple[str, str]] = [
            ("countryCode", self.country_code),
            ("include", "artists"),
        ]
        for code in isrcs:
            params.append(("filter[isrc]", code))
        d = self.get_json("/tracks", params=params)
        if not d:
            return {}

        artists_by_id: dict[str, str] = {
            str(inc["id"]): (inc.get("attributes") or {}).get("name") or ""
            for inc in (d.get("included") or [])
            if inc.get("type") == "artists"
        }
        out: dict[str, dict] = {}
        for item in d.get("data") or []:
            attrs = item.get("attributes") or {}
            isrc = (attrs.get("isrc") or "").upper()
            if not isrc or isrc in out:
                continue
            art_rels = ((item.get("relationships") or {}).get("artists") or {}).get("data") or []
            aids = [str(a["id"]) for a in art_rels if a.get("id")]
            anames = [artists_by_id.get(a, "") for a in aids if artists_by_id.get(a, "")]
            out[isrc] = {
                "tidal_track_id": str(item["id"]),
                "tidal_artist_ids": aids,
                "title": attrs.get("title") or "",
                "artist": anames[0] if anames else "",
            }
        return out

    def get_similar_tracks(self, tidal_track_id: str) -> list[dict]:
        """Fetch ordered similar tracks with ISRC + title + artist names in a single API call."""
        d = self.get_json(
            f"/tracks/{tidal_track_id}/relationships/similarTracks",
            params={"countryCode": self.country_code, "include": "similarTracks,similarTracks.artists"},
        )
        if not d:
            return []
        ordered_ids = [str(x["id"]) for x in (d.get("data") or []) if x.get("id")]
        artists_by_id: dict[str, str] = {
            str(inc["id"]): (inc.get("attributes") or {}).get("name") or ""
            for inc in (d.get("included") or [])
            if inc.get("type") == "artists"
        }
        tracks_by_id: dict[str, dict] = {
            str(inc["id"]): inc
            for inc in (d.get("included") or [])
            if inc.get("type") == "tracks"
        }
        out: list[dict] = []
        for rank_idx, tid in enumerate(ordered_ids):
            t = tracks_by_id.get(tid)
            if not t:
                continue
            attrs = t.get("attributes") or {}
            title_raw = attrs.get("title") or ""
            isrc = (attrs.get("isrc") or "").upper()
            art_rels = ((t.get("relationships") or {}).get("artists") or {}).get("data") or []
            aids = [str(a["id"]) for a in art_rels if a.get("id")]
            anames = [artists_by_id.get(a, "") for a in aids if artists_by_id.get(a, "")]
            art_raw = anames[0] if anames else ""
            out.append({
                "tidal_track_id": tid,
                "isrc": isrc,
                "artist": art_raw,
                "title": title_raw,
                "norm_artist": norm_artist(art_raw),
                "norm_artists": [norm_artist(a) for a in anames if norm_artist(a)],
                "norm_title": norm_title(title_raw),
                "tidal_artist_ids": aids,
                "rank_idx": rank_idx,
            })
        return out

    def get_similar_artists(self, tidal_artist_id: str) -> list[dict]:
        """Fetch ordered similar artists with names."""
        d = self.get_json(
            f"/artists/{tidal_artist_id}/relationships/similarArtists",
            params={"countryCode": self.country_code, "include": "similarArtists"},
        )
        if not d:
            return []
        ordered_ids = [str(x["id"]) for x in (d.get("data") or []) if x.get("id")]
        artists_by_id: dict[str, dict] = {
            str(inc["id"]): inc
            for inc in (d.get("included") or [])
            if inc.get("type") == "artists"
        }
        out: list[dict] = []
        for rank_idx, aid in enumerate(ordered_ids):
            a = artists_by_id.get(aid)
            if not a:
                continue
            name = (a.get("attributes") or {}).get("name") or ""
            na = norm_artist(name)
            if na:
                out.append({
                    "tidal_artist_id": aid,
                    "name": name,
                    "norm_artist": na,
                    "rank_idx": rank_idx,
                })
        return out


def cache_tidal_v2(
    bench_dir: Path,
    *,
    env_path: Path = DEFAULT_TIDAL_ENV,
    top_k_per_user: int = 8,
    dz_workers: int = 6,
    tidal_workers: int = 4,
    tidal_min_interval: float = 0.16,
    checkpoint_every: int = 50,
) -> dict:
    """Resolve seed tracks via Deezer ISRC -> Tidal OpenAPI v2 batch ISRC -> similarTracks + similarArtists."""
    cache_p = bench_dir / "api_cache" / "tidal_v2_cache.json"
    if cache_p.exists():
        cache: dict[str, dict] = json.loads(cache_p.read_text())
    else:
        cache = {}
    cache.setdefault("isrc_by_track_id", {})
    cache.setdefault("track_by_track_id", {})
    cache.setdefault("similar_tracks", {})
    cache.setdefault("similar_artists", {})

    cat_meta, seed_indices = collect_frontier_seed_tracks(bench_dir, top_k_per_user=top_k_per_user)
    seed_metas = [cat_meta[i] for i in seed_indices]

    # Step 1: Fetch ISRCs from Deezer track endpoint for seed tracks missing ISRC
    todo_isrc = [m for m in seed_metas if str(m["track_id"]) not in cache["isrc_by_track_id"]]
    log.info(
        "Tidal Step 1 (Deezer ISRC): %d todo / %d seed tracks",
        len(todo_isrc), len(seed_metas),
    )
    if todo_isrc:
        dz = PoliteClient(min_interval=0.115, timeout=20.0)
        try:
            def _fetch_isrc(m: dict) -> tuple[str, str]:
                tid = str(m["track_id"])
                dz_tid = int(m.get("deezer_track_id") or 0)
                if dz_tid <= 0:
                    return tid, ""
                d = dz.get_json(f"{DZ_BASE}/track/{dz_tid}")
                isrc = ((d or {}).get("isrc") or "").strip().upper()
                return tid, isrc

            with ThreadPoolExecutor(max_workers=dz_workers) as ex:
                futs = [ex.submit(_fetch_isrc, m) for m in todo_isrc]
                for i, fut in enumerate(as_completed(futs), 1):
                    try:
                        k, val = fut.result()
                        cache["isrc_by_track_id"][k] = val
                    except Exception as e:  # noqa: BLE001
                        log.debug("deezer isrc err: %s", e)
                    if i % 200 == 0 or i == len(todo_isrc):
                        _atomic_write_json(cache_p, cache)
                        log.info("Deezer ISRCs cached: %d/%d", i, len(todo_isrc))
        finally:
            dz.close()

    # Step 2: Batch ISRC lookup on Tidal OpenAPI v2 (20 ISRCs per request)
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

        log.info("Tidal Step 2 (batch ISRC lookup): %d todo tracks", len(todo_lookup))
        for b0 in range(0, len(todo_lookup), 20):
            batch = todo_lookup[b0 : b0 + 20]
            uniq_isrcs = sorted({isrc for _, isrc in batch})
            found = tidal.lookup_tracks_by_isrcs(uniq_isrcs)
            for tid_s, isrc in batch:
                hit = found.get(isrc)
                if hit:
                    cache["track_by_track_id"][tid_s] = {
                        "tidal_track_id": hit["tidal_track_id"],
                        "tidal_artist_ids": hit["tidal_artist_ids"],
                        "isrc": isrc,
                    }
                else:
                    cache["track_by_track_id"][tid_s] = {
                        "tidal_track_id": None,
                        "tidal_artist_ids": [],
                        "isrc": isrc,
                    }
            if ((b0 // 20) + 1) % 15 == 0 or b0 + 20 >= len(todo_lookup):
                _atomic_write_json(cache_p, cache)
                log.info("Tidal ISRC batch lookup: %d/%d", min(b0 + 20, len(todo_lookup)), len(todo_lookup))

        # Step 3: Fetch similarTracks for every matched Tidal track ID
        matched_tids = sorted({
            v["tidal_track_id"]
            for v in cache["track_by_track_id"].values()
            if v.get("tidal_track_id")
        })
        todo_sim_tr = [t for t in matched_tids if t not in cache["similar_tracks"]]
        log.info(
            "Tidal Step 3 (similarTracks): %d todo / %d unique Tidal tracks",
            len(todo_sim_tr), len(matched_tids),
        )
        if todo_sim_tr:
            with ThreadPoolExecutor(max_workers=tidal_workers) as ex:
                futs = {ex.submit(tidal.get_similar_tracks, t): t for t in todo_sim_tr}
                for i, fut in enumerate(as_completed(futs), 1):
                    t = futs[fut]
                    try:
                        cache["similar_tracks"][t] = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.debug("tidal similarTracks err %s: %s", t, e)
                        cache["similar_tracks"][t] = []
                    if i % checkpoint_every == 0 or i == len(todo_sim_tr):
                        _atomic_write_json(cache_p, cache)
                        log.info("Tidal similarTracks cached: %d/%d", i, len(todo_sim_tr))

        # Step 4: Fetch similarArtists for every unique primary Tidal artist ID across seeds
        matched_aids = sorted({
            v["tidal_artist_ids"][0]
            for v in cache["track_by_track_id"].values()
            if v.get("tidal_artist_ids")
        })
        todo_sim_art = [a for a in matched_aids if a not in cache["similar_artists"]]
        log.info(
            "Tidal Step 4 (similarArtists): %d todo / %d unique Tidal artists",
            len(todo_sim_art), len(matched_aids),
        )
        if todo_sim_art:
            with ThreadPoolExecutor(max_workers=tidal_workers) as ex:
                futs = {ex.submit(tidal.get_similar_artists, a): a for a in todo_sim_art}
                for i, fut in enumerate(as_completed(futs), 1):
                    a = futs[fut]
                    try:
                        cache["similar_artists"][a] = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.debug("tidal similarArtists err %s: %s", a, e)
                        cache["similar_artists"][a] = []
                    if i % checkpoint_every == 0 or i == len(todo_sim_art):
                        _atomic_write_json(cache_p, cache)
                        log.info("Tidal similarArtists cached: %d/%d", i, len(todo_sim_art))
    finally:
        tidal.close()

    _atomic_write_json(cache_p, cache)
    matched_seeds = sum(
        1 for m in seed_metas
        if (cache["track_by_track_id"].get(str(m["track_id"])) or {}).get("tidal_track_id")
    )
    nonempty_sim_tr = sum(1 for v in cache["similar_tracks"].values() if v)
    nonempty_sim_art = sum(1 for v in cache["similar_artists"].values() if v)
    summary = {
        "seed_tracks_target": len(seed_metas),
        "isrcs_resolved": sum(1 for v in cache["isrc_by_track_id"].values() if v),
        "tidal_tracks_matched": matched_seeds,
        "similar_tracks_nonempty": nonempty_sim_tr,
        "similar_artists_nonempty": nonempty_sim_art,
    }
    log.info("Tidal OpenAPI v2 cache done: %s", summary)
    return summary


# ---------------------------------------------------------------------------
# 3. Fast Memoized Catalog Matcher (Exact ISRC -> Exact Norm -> RapidFuzz)
# ---------------------------------------------------------------------------


class CatalogMatcher:
    """Matches external API track/artist recommendations onto catalog indices `0..N-1`."""

    def __init__(
        self,
        catalog_meta: list[dict],
        *,
        isrc_by_track_id: dict[str, str] | None = None,
        fuzzy_title_threshold: float = 88.0,
        fuzzy_artist_threshold: float = 93.0,
    ):
        self.fuzzy_title_threshold = fuzzy_title_threshold
        self.fuzzy_artist_threshold = fuzzy_artist_threshold

        self.by_isrc: dict[str, list[int]] = {}
        self.by_pair: dict[tuple[str, str], list[int]] = {}
        self.by_artist: dict[str, list[int]] = {}
        self.artist_tracks: dict[str, list[tuple[int, str, frozenset[str]]]] = {}
        self.all_artists: list[str] = []

        isrc_map = isrc_by_track_id or {}
        for idx, m in enumerate(catalog_meta):
            na = m["norm_artist"]
            nt = m["norm_title"]
            vt = version_tokens(m.get("title") or "")
            self.by_pair.setdefault((na, nt), []).append(idx)
            self.by_artist.setdefault(na, []).append(idx)
            self.artist_tracks.setdefault(na, []).append((idx, nt, vt))

            tid_s = str(m.get("track_id", ""))
            isrc = (m.get("isrc") or isrc_map.get(tid_s) or "").strip().upper()
            if isrc:
                self.by_isrc.setdefault(isrc, []).append(idx)

        self.all_artists = sorted(self.by_artist.keys())
        self._artist_cache: dict[str, list[int]] = {}
        self._track_cache: dict[tuple[str, str, str, frozenset[str]], list[int]] = {}

    def match_artist(self, na: str, extra_artists: list[str] | None = None) -> list[int]:
        """Match normalized artist name onto catalog indices (exact first, split/fuzzy fallback)."""
        candidates = []
        if na:
            candidates.append(na)
        if extra_artists:
            for a in extra_artists:
                if a and a not in candidates:
                    candidates.append(a)
        for cand in candidates:
            exact = self.by_artist.get(cand)
            if exact:
                return exact
        # Check split artist tokens (e.g. "artist a & artist b")
        for cand in candidates:
            for part in split_artists(cand):
                exact = self.by_artist.get(part)
                if exact:
                    return exact

        if not na:
            return []
        if na in self._artist_cache:
            return self._artist_cache[na]

        # RapidFuzz exact-ish fallback only on reasonable length strings
        best_art = None
        best_sc = self.fuzzy_artist_threshold
        if len(na) >= 4:
            for cat_a in self.all_artists:
                if abs(len(cat_a) - len(na)) > max(4, int(0.25 * len(na))):
                    continue
                sc = fuzz.ratio(na, cat_a)
                if sc >= best_sc:
                    best_sc = sc
                    best_art = cat_a
        res = self.by_artist[best_art] if best_art is not None else []
        self._artist_cache[na] = res
        return res

    def match_track(
        self,
        *,
        isrc: str = "",
        na: str = "",
        nt: str = "",
        raw_title: str = "",
        extra_artists: list[str] | None = None,
    ) -> list[int]:
        """Match a track strictly in priority order: exact ISRC -> exact (artist,title) -> rapidfuzz."""
        code = isrc.strip().upper()
        if code:
            hit = self.by_isrc.get(code)
            if hit:
                return hit

        arts_to_try = [na] if na else []
        if extra_artists:
            for a in extra_artists:
                if a and a not in arts_to_try:
                    arts_to_try.append(a)

        for a in arts_to_try:
            exact = self.by_pair.get((a, nt))
            if exact:
                return exact

        vtoks = version_tokens(raw_title) if raw_title else frozenset()
        ck = (code, na, nt, vtoks, tuple(arts_to_try))
        if ck in self._track_cache:
            return self._track_cache[ck]

        # Fuzzy title matching within matched catalog artist(s)
        out: list[int] = []
        if nt:
            art_hits = self.match_artist(na, extra_artists=extra_artists)
            if art_hits:
                # Look up canonical artist bucket of first hit
                seen_best_sc = self.fuzzy_title_threshold
                best_idxs: list[int] = []
                # Collect candidate track tuples for the matched artist(s)
                checked_artists: set[str] = set()
                for a in arts_to_try:
                    if a in self.artist_tracks:
                        checked_artists.add(a)
                if not checked_artists:
                    # Infer artist string from matched indices via reverse scan of small list
                    for cand_a, rows in self.artist_tracks.items():
                        if rows[0][0] == art_hits[0]:
                            checked_artists.add(cand_a)
                            break
                for ca in checked_artists:
                    for idx, cat_nt, cat_vt in self.artist_tracks.get(ca, ()):
                        if vtoks != cat_vt:
                            continue
                        sc = fuzz.token_sort_ratio(nt, cat_nt)
                        if sc > seen_best_sc:
                            seen_best_sc = sc
                            best_idxs = [idx]
                        elif sc == seen_best_sc and sc >= self.fuzzy_title_threshold:
                            best_idxs.append(idx)
                out = best_idxs

        self._track_cache[ck] = out
        return out


# ---------------------------------------------------------------------------
# 4. Play-Weighted Scoring Mappers (Exact `map_deezer_scores` Protocol)
# ---------------------------------------------------------------------------


def map_ytm_scores(
    train_track_weights: dict[int, float],
    catalog_meta: list[dict],
    ytm_cache: dict[str, dict],
    *,
    matcher: CatalogMatcher | None = None,
    radio_track_weight: float = 0.55,
    radio_artist_weight: float = 0.25,
    allowed_indices: set[int] | None = None,
) -> dict[int, float]:
    """Map YouTube Music Radio recommendations strictly from `train_track_weights` into catalog indices."""
    m = matcher or CatalogMatcher(catalog_meta)
    scores: dict[int, float] = {}

    for idx, sw in train_track_weights.items():
        if sw <= 0:
            continue
        tid_s = str(catalog_meta[idx]["track_id"])
        entry = ytm_cache.get(tid_s)
        if not entry:
            continue
        for nb in entry.get("radio") or []:
            r_decay = 1.0 / (1.0 + 0.10 * int(nb.get("rank_idx", 0)))
            na = nb.get("norm_artist", "")
            nt = nb.get("norm_title", "")
            extra_a = nb.get("norm_artists") or []

            t_targets = m.match_track(na=na, nt=nt, raw_title=nb.get("title", ""), extra_artists=extra_a)
            if allowed_indices is not None:
                t_targets = [ti for ti in t_targets if ti in allowed_indices]
            if t_targets:
                add_t = sw * radio_track_weight * r_decay
                for ti in t_targets:
                    scores[ti] = scores.get(ti, 0.0) + add_t

            a_targets = m.match_artist(na, extra_artists=extra_a)
            if allowed_indices is not None:
                a_targets = [ti for ti in a_targets if ti in allowed_indices]
            if a_targets:
                add_a = sw * radio_artist_weight * r_decay / (1.0 + 0.30 * len(a_targets))
                for ti in a_targets:
                    scores[ti] = scores.get(ti, 0.0) + add_a

    return scores


def map_ytm_plus_related_scores(
    train_track_weights: dict[int, float],
    catalog_meta: list[dict],
    ytm_cache: dict[str, Any],
    *,
    matcher: CatalogMatcher | None = None,
    radio_track_weight: float = 0.55,
    radio_artist_weight: float = 0.25,
    related_artist_weight: float = 0.45,
    allowed_indices: set[int] | None = None,
) -> dict[int, float]:
    """Map YTM Radio tracks + 'Fans might also like' related artists using the exact Tidal/Deezer protocol."""
    m = matcher or CatalogMatcher(catalog_meta)
    scores = map_ytm_scores(
        train_track_weights,
        catalog_meta,
        ytm_cache,
        matcher=m,
        radio_track_weight=radio_track_weight,
        radio_artist_weight=radio_artist_weight,
        allowed_indices=allowed_indices,
    )

    rel_map: dict[str, dict] = ytm_cache.get("related_artists") or {}
    if not rel_map:
        return scores

    # Aggregate seed weights per normalized artist strictly over cached seed tracks
    # (100% parity with map_tidal_scores, where both similarTracks and similarArtists use matched seeds)
    seed_art_w: dict[str, float] = {}
    for idx, sw in train_track_weights.items():
        if sw <= 0:
            continue
        tid_s = str(catalog_meta[idx]["track_id"])
        if tid_s not in ytm_cache:
            continue
        na = catalog_meta[idx]["norm_artist"]
        if na in rel_map:
            seed_art_w[na] = seed_art_w.get(na, 0.0) + sw

    # Exact same artist-level rank-decayed protocol as map_tidal_scores & map_deezer_scores
    for seed_na, sw in seed_art_w.items():
        entry = rel_map.get(seed_na)
        if not entry:
            continue
        for nb in entry.get("related") or []:
            r_decay = 1.0 / (1.0 + 0.15 * int(nb.get("rank_idx", 0)))
            a_targets = m.match_artist(nb.get("norm_artist", ""))
            if allowed_indices is not None:
                a_targets = [ti for ti in a_targets if ti in allowed_indices]
            if not a_targets:
                continue
            add = sw * related_artist_weight * r_decay / (1.0 + 0.25 * len(a_targets))
            for ti in a_targets:
                scores[ti] = scores.get(ti, 0.0) + add

    return scores


def map_tidal_scores(
    train_track_weights: dict[int, float],
    catalog_meta: list[dict],
    tidal_cache: dict[str, dict],
    *,
    matcher: CatalogMatcher | None = None,
    sim_track_weight: float = 0.55,
    sim_track_artist_weight: float = 0.25,
    sim_artist_weight: float = 0.45,
    allowed_indices: set[int] | None = None,
) -> dict[int, float]:
    """Map Tidal OpenAPI v2 similarTracks + similarArtists strictly from `train_track_weights`."""
    isrc_map = tidal_cache.get("isrc_by_track_id") or {}
    track_lookup = tidal_cache.get("track_by_track_id") or {}
    sim_tracks_map = tidal_cache.get("similar_tracks") or {}
    sim_artists_map = tidal_cache.get("similar_artists") or {}

    m = matcher or CatalogMatcher(catalog_meta, isrc_by_track_id=isrc_map)
    scores: dict[int, float] = {}
    seed_aid_w: dict[str, float] = {}

    # 1. Track-level similarTracks
    for idx, sw in train_track_weights.items():
        if sw <= 0:
            continue
        tid_s = str(catalog_meta[idx]["track_id"])
        tinfo = track_lookup.get(tid_s)
        if not tinfo:
            continue
        tidal_tid = tinfo.get("tidal_track_id")
        aids = tinfo.get("tidal_artist_ids") or []
        if aids:
            seed_aid_w[aids[0]] = seed_aid_w.get(aids[0], 0.0) + sw

        if not tidal_tid:
            continue
        for nb in sim_tracks_map.get(str(tidal_tid)) or []:
            r_decay = 1.0 / (1.0 + 0.10 * int(nb.get("rank_idx", 0)))
            na = nb.get("norm_artist", "")
            nt = nb.get("norm_title", "")
            extra_a = nb.get("norm_artists") or []

            t_targets = m.match_track(
                isrc=nb.get("isrc", ""),
                na=na,
                nt=nt,
                raw_title=nb.get("title", ""),
                extra_artists=extra_a,
            )
            if allowed_indices is not None:
                t_targets = [ti for ti in t_targets if ti in allowed_indices]
            if t_targets:
                add_t = sw * sim_track_weight * r_decay
                for ti in t_targets:
                    scores[ti] = scores.get(ti, 0.0) + add_t

            a_targets = m.match_artist(na, extra_artists=extra_a)
            if allowed_indices is not None:
                a_targets = [ti for ti in a_targets if ti in allowed_indices]
            if a_targets:
                add_a = sw * sim_track_artist_weight * r_decay / (1.0 + 0.30 * len(a_targets))
                for ti in a_targets:
                    scores[ti] = scores.get(ti, 0.0) + add_a

    # 2. Artist-level similarArtists (same rank-decayed protocol as Deezer /related)
    for tidal_aid, sw in seed_aid_w.items():
        for nb in sim_artists_map.get(str(tidal_aid)) or []:
            r_decay = 1.0 / (1.0 + 0.15 * int(nb.get("rank_idx", 0)))
            a_targets = m.match_artist(nb.get("norm_artist", ""))
            if allowed_indices is not None:
                a_targets = [ti for ti in a_targets if ti in allowed_indices]
            if not a_targets:
                continue
            add = sw * sim_artist_weight * r_decay / (1.0 + 0.25 * len(a_targets))
            for ti in a_targets:
                scores[ti] = scores.get(ti, 0.0) + add

    return scores


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Cache Phase 6b frontier recommender APIs (YTM Radio & Tidal v2)")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--which", choices=["all", "ytm", "ytm_related", "tidal"], default="all")
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()
    bdir = Path(args.dir)
    if args.which in ("all", "ytm"):
        cache_ytm_radio(bdir, top_k_per_user=args.top_k)
    if args.which in ("all", "ytm_related"):
        cache_ytm_related_artists(bdir, top_k_per_user=args.top_k)
    if args.which in ("all", "tidal"):
        cache_tidal_v2(bdir, top_k_per_user=args.top_k)


if __name__ == "__main__":
    main()
