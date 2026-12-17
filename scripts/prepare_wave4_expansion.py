#!/usr/bin/env python3
"""Wave 4 Data Expansion (`#598`): Leak-free Commercial (Deezer/iTunes) + Underground (Bandcamp)
audio harvest matched to ListenBrainz / Wave-3 taste graphs + `feats_u8` packing.

CPU & Network ONLY (zero GPU usage; never touches Radeon 8060S or Colab).

Usage:
  PYTHONPATH=src .venv/bin/python scripts/prepare_wave4_expansion.py \
      --target-total 35000 --target-deezer 22000 --target-bandcamp 10000 --target-itunes 3000
"""

from __future__ import annotations

import os

# Hard CPU-only + single-thread BLAS guard (never touch Radeon 8060S GPU while #602 runs)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import logging
import queue
import random
import resource
import shutil
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eigenrhythm.harvest.wave4 import (  # noqa: E402
    BANDCAMP_DISCOVERY_TAGS,
    ITUNES_STOREFRONTS,
    HarvestStateDB,
    Wave3DedupIndex,
    Wave4Blocklist,
    Wave4PackWriter,
    ai_slop_or_spam_reason,
    process_and_verify_audio_bytes,
    verify_and_export_wave4_pack,
)
from eigenrhythm.model.phase8_wave2 import resolve_data_dir  # noqa: E402
from eigenrhythm.textnorm import norm_artist_nfkd, primary_artist_key  # noqa: E402

log = logging.getLogger("prepare_wave4_expansion")

_USER_AGENT = "eigenrhythm-wave4-harvest/1.0 (local research; polite rate-limited)"
_BOT_GATE_MARKERS = ("captcha", "cloudflare", "verify you are human", "access denied")


# ---------------------------------------------------------------------------
# Polite Per-Host Rate-Limited HTTP Client
# ---------------------------------------------------------------------------


class PoliteHostClient:
    """Thread-safe polite HTTP client with per-host interval, exponential backoff, and strict 15s timeout."""

    def __init__(
        self,
        *,
        min_interval_s: float = 0.12,
        timeout_s: float = 15.0,
        max_retries: int = 4,
    ) -> None:
        self.min_interval_s = float(min_interval_s)
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self._lock = threading.Lock()
        self._last_t = 0.0
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            headers={"User-Agent": _USER_AGENT},
            follow_redirects=True,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    def close(self) -> None:
        self.client.close()

    def _wait_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last_t + self.min_interval_s)
            self._last_t = slot
        if slot > now:
            time.sleep(slot - now)

    def request_json(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[dict[str, Any] | None, int]:
        """Return `(parsed_json, status_code)`; returns `(None, 403)` immediately on CAPTCHA/bot gate."""
        for attempt in range(self.max_retries):
            if stop_event is not None and stop_event.is_set():
                return None, 0
            self._wait_slot()
            try:
                if method.upper() == "POST":
                    resp = self.client.post(url, params=params, json=json_body)
                else:
                    resp = self.client.get(url, params=params)
            except httpx.HTTPError:
                time.sleep(min(10.0, 0.8 * (2**attempt)))
                continue

            status = int(resp.status_code)
            if status == 403:
                low = (resp.text or "")[:500].lower()
                if any(m in low for m in _BOT_GATE_MARKERS):
                    return None, 403
                time.sleep(min(15.0, 2.0 * (2**attempt)))
                continue
            if status == 429 or status >= 500:
                retry_after = resp.headers.get("Retry-After")
                delay = min(20.0, 1.5 * (2**attempt))
                if retry_after and retry_after.isdigit():
                    delay = min(30.0, max(delay, float(retry_after)))
                time.sleep(delay)
                continue
            if status != 200:
                return None, status
            try:
                data = resp.json()
            except ValueError:
                return None, status
            # Deezer soft quota error code 4
            if isinstance(data, dict) and isinstance(data.get("error"), dict):
                code = data["error"].get("code")
                if code == 4:
                    time.sleep(min(12.0, 1.5 * (2**attempt)))
                    continue
                return None, status
            return data, status
        return None, 0


def stream_download_bytes(
    client: httpx.Client,
    url: str,
    *,
    max_bytes: int = 1_500_000,
    timeout_s: float = 15.0,
) -> bytes | None:
    """Download up to `max_bytes` cleanly with `timeout_s`; returns `None` on HTTP/network error."""
    for attempt in range(2):
        try:
            buf = bytearray()
            with client.stream("GET", url, timeout=httpx.Timeout(timeout_s, connect=10.0)) as resp:
                if resp.status_code not in (200, 206):
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                        time.sleep(1.0)
                        continue
                    return None
                for chunk in resp.iter_bytes(65536):
                    buf.extend(chunk)
                    if len(buf) >= max_bytes:
                        break
            return bytes(buf) if len(buf) >= 2048 else None
        except httpx.HTTPError:
            if attempt == 0:
                time.sleep(0.5)
                continue
            return None
    return None


# ---------------------------------------------------------------------------
# Phase 1: Leak-Free Candidate Queue Builder (Taste Graphs + Bandcamp Tags)
# ---------------------------------------------------------------------------


def build_candidate_queues(
    data_dir: Path,
    state_db: HarvestStateDB,
    blocklist: Wave4Blocklist,
    *,
    max_lb_artists: int = 50_000,
    fetch_lb_fresh: bool = True,
) -> dict[str, int]:
    """Populate `artist_queue` & `bandcamp_cursors` strictly excluding all blocklisted artists."""
    stats: Counter[str] = Counter()
    now = time.time()

    # 1. Direct Deezer artist IDs from bench_p6 + ug1k Deezer taste graphs (highest value & zero search overhead)
    dz_degree: Counter[int] = Counter()
    dz_names: dict[int, str] = {}
    for rel in (
        "bench_p6/api_cache/deezer_artist_recs.json",
        "bench_underground_1k/api_cache/deezer_artist_recs.json",
    ):
        fp = data_dir / rel
        if not fp.is_file():
            continue
        doc = json.loads(fp.read_text(encoding="utf-8"))
        for _seed_id, entry in doc.items():
            for rec in (entry.get("related") or []) if isinstance(entry, dict) else ():
                did = rec.get("dz_artist_id")
                na = rec.get("norm_artist") or ""
                if not did or not na:
                    continue
                try:
                    did_i = int(did)
                except (TypeError, ValueError):
                    continue
                dz_degree[did_i] += 1
                dz_names.setdefault(did_i, str(na))

    dz_rows: list[tuple[Any, ...]] = []
    for did_i, deg in dz_degree.most_common():
        name = dz_names[did_i]
        if blocklist.block_reason(name, deezer_artist_id=did_i) is not None:
            stats["dz_blocked"] += 1
            continue
        if ai_slop_or_spam_reason(name, "track") is not None:
            stats["dz_slop_filtered"] += 1
            continue
        na = norm_artist_nfkd(name)
        if not na:
            continue
        dz_rows.append(
            ("deezer_taste_graph_direct", name, na, did_i, "", int(deg), "taste_graph_deezer", "pending", now)
        )

    state_db.con.executemany(
        """
        INSERT OR IGNORE INTO artist_queue
            (source_tier, artist_name, norm_artist, deezer_artist_id, artist_mbid,
             lb_listeners, genre_bucket, status, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        dz_rows,
    )
    stats["queued_deezer_direct"] = len(dz_rows)

    # 2. ListenBrainz / MusicBrainz taste-graph artists (for Deezer search + iTunes search)
    lb_candidates: list[tuple[str, str, str, int, str]] = []  # (name, norm, mbid, weight, genre)
    seen_lb_norm: set[str] = set()

    def _maybe_add_lb(name: str, mbid: str, weight: int, genre: str) -> None:
        if not name:
            return
        if blocklist.block_reason(name, artist_mbid=mbid or None) is not None:
            stats["lb_blocked"] += 1
            return
        if ai_slop_or_spam_reason(name, "track") is not None:
            stats["lb_slop_filtered"] += 1
            return
        na = norm_artist_nfkd(name)
        if not na or na in seen_lb_norm:
            return
        seen_lb_norm.add(na)
        lb_candidates.append((name, na, mbid, int(weight), genre))

    # 2a. bench_p6 ListenBrainz similar artists (direct CF neighbors!)
    lb_sim_p = data_dir / "bench_p6/api_cache/lb_similar_artists.json"
    if lb_sim_p.is_file():
        doc = json.loads(lb_sim_p.read_text(encoding="utf-8"))
        sim_scores: Counter[tuple[str, str]] = Counter()
        for lst in doc.values():
            for rec in lst or ():
                nm = str(rec.get("norm_artist") or "").strip()
                mb = str(rec.get("mbid") or "").strip()
                if nm:
                    sim_scores[(nm, mb)] += int(float(rec.get("score") or 1.0))
        for (nm, mb), sc in sim_scores.most_common():
            _maybe_add_lb(nm, mb, max(500, sc), "lb_cf_similar")

    # 2b. MusicBrainz genre-tagged artists (stratified round-robin across macro-genres!)
    mb_genres_p = data_dir / "bench_underground_1k/mb_artist_genres.json"
    if mb_genres_p.is_file():
        mb_doc = json.loads(mb_genres_p.read_text(encoding="utf-8"))
        by_macro: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for aname, info in mb_doc.items():
            if not isinstance(info, dict):
                continue
            mg = str(info.get("macro_genre") or "other")
            by_macro[mg].append((str(aname), str(info.get("mbid") or ""), float(info.get("votes") or 1.0)))
        for mg in by_macro:
            by_macro[mg].sort(key=lambda x: -x[2])
        macro_keys = sorted(by_macro.keys())
        max_len = max((len(v) for v in by_macro.values()), default=0)
        for idx in range(max_len):
            for mg in macro_keys:
                lst = by_macro[mg]
                if idx < len(lst):
                    aname, mbid, votes = lst[idx]
                    _maybe_add_lb(aname, mbid, int(100 + votes), f"mb_{mg}")
                    if len(lb_candidates) >= max_lb_artists // 2:
                        break
            if len(lb_candidates) >= max_lb_artists // 2:
                break

    # 2c. ListenBrainz fresh releases (recent 30 days)
    if fetch_lb_fresh:
        hc = PoliteHostClient(min_interval_s=0.5, timeout_s=15.0, max_retries=2)
        try:
            js, sc = hc.request_json(
                "GET",
                "https://api.listenbrainz.org/1/explore/fresh-releases/",
                params={"days": 30, "sort": "release_date"},
            )
            if sc == 200 and isinstance(js, dict):
                rels = (js.get("payload") or {}).get("releases") or []
                for rel in rels:
                    aname = str(rel.get("artist_credit_name") or "").strip()
                    mbids = rel.get("artist_mbids") or []
                    mb = str(mbids[0]) if mbids else ""
                    cnt = int(rel.get("listen_count") or 0)
                    _maybe_add_lb(aname, mb, max(20, cnt), "lb_fresh_2026")
                stats["lb_fresh_releases_seen"] = len(rels)
        except Exception as exc:  # noqa: BLE001
            log.warning("ListenBrainz fresh-releases fetch skipped: %s", exc)
        finally:
            hc.close()

    # 2d. ListenBrainz 15-day global underground taste graph (325k+ artists, stratified by listeners)
    s1_p = data_dir / "bench_underground_1k/stage1_underground_artists.json"
    if s1_p.is_file() and len(lb_candidates) < max_lb_artists:
        s1_doc = json.loads(s1_p.read_text(encoding="utf-8"))
        arts = s1_doc.get("artists") or {}
        sorted_arts = sorted(arts.items(), key=lambda kv: -int(kv[1]))
        # Interleave high-listener (60-250), mid-listener (20-60), and deep long-tail (5-20)
        hi = [(a, int(c)) for a, c in sorted_arts if int(c) >= 60]
        mid = [(a, int(c)) for a, c in sorted_arts if 20 <= int(c) < 60]
        lo = [(a, int(c)) for a, c in sorted_arts if 5 <= int(c) < 20]
        rng = random.Random(202604)
        rng.shuffle(hi)
        rng.shuffle(mid)
        rng.shuffle(lo)
        n_max = max(len(hi), len(mid), len(lo))
        for i in range(n_max):
            for bucket_name, blist in (("lb_tg_hi", hi), ("lb_tg_mid", mid), ("lb_tg_tail", lo)):
                if i < len(blist):
                    aname, cnt = blist[i]
                    _maybe_add_lb(aname, "", cnt, bucket_name)
                    if len(lb_candidates) >= max_lb_artists:
                        break
            if len(lb_candidates) >= max_lb_artists:
                break

    lb_rows = [
        ("lb_taste_graph_artists", name, na, None, mbid, weight, genre, "pending", now)
        for (name, na, mbid, weight, genre) in lb_candidates[:max_lb_artists]
    ]
    state_db.con.executemany(
        """
        INSERT OR IGNORE INTO artist_queue
            (source_tier, artist_name, norm_artist, deezer_artist_id, artist_mbid,
             lb_listeners, genre_bucket, status, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        lb_rows,
    )
    stats["queued_lb_artists"] = len(lb_rows)

    # 3. Bandcamp underground discovery cursors (24 tags x 3 slices = 72 independent cursor streams)
    bc_rows = [
        (tag, sl, "*", 0, 0, now)
        for sl in ("top", "new", "rec")
        for tag in BANDCAMP_DISCOVERY_TAGS
    ]
    state_db.con.executemany(
        """
        INSERT OR IGNORE INTO bandcamp_cursors (tag, slice, cursor, pages_fetched, done, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        bc_rows,
    )
    stats["queued_bandcamp_streams"] = len(bc_rows)
    state_db.con.commit()
    return dict(stats)


# ---------------------------------------------------------------------------
# Phase 2: Concurrent Polite Harvest + Decode + Pack Engine
# ---------------------------------------------------------------------------


class Wave4Harvester:
    """Runs polite Deezer, Bandcamp, and iTunes producers + CPU decode/pack worker pool."""

    def __init__(
        self,
        *,
        out_dir: Path,
        data_dir: Path,
        state_db: HarvestStateDB,
        blocklist: Wave4Blocklist,
        dedup: Wave3DedupIndex,
        writer: Wave4PackWriter,
        target_total: int = 35_000,
        target_deezer: int = 22_000,
        target_bandcamp: int = 10_000,
        target_itunes: int = 3_000,
        max_commercial_per_artist: int = 4,
        max_bandcamp_per_artist: int = 3,
        cpu_workers: int = 8,
        max_minutes: float | None = None,
        contiguous_energy_bands: bool = True,
    ) -> None:
        self.out_dir = out_dir
        self.data_dir = data_dir
        self.state_db = state_db
        self.blocklist = blocklist
        self.dedup = dedup
        self.writer = writer

        self.target_total = int(target_total)
        self.target_deezer = int(target_deezer)
        self.target_bandcamp = int(target_bandcamp)
        self.target_itunes = int(target_itunes)
        self.max_commercial_per_artist = int(max_commercial_per_artist)
        self.max_bandcamp_per_artist = int(max_bandcamp_per_artist)
        self.cpu_workers = int(cpu_workers)
        self.max_minutes = float(max_minutes) if max_minutes is not None else None
        self.contiguous_energy_bands = bool(contiguous_energy_bands)

        self.stop_event = threading.Event()
        self.db_lock = state_db.lock
        self.writer_lock = threading.Lock()
        self.work_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=320)

        self.artist_counts: Counter[str] = self.state_db.artist_counts()
        self.in_flight_artist_counts: Counter[str] = Counter()
        self.source_counts: Counter[str] = Counter(self.state_db.packed_counts_by_source())
        self.total_packed = sum(self.source_counts.values())
        self.rejects: Counter[str] = Counter()
        self.in_flight_ids: set[str] = set()
        self.start_t = time.monotonic()

    def _source_cap_reached(self, source: str) -> bool:
        if self.total_packed >= self.target_total:
            return True
        if source == "deezer_preview":
            return self.source_counts[source] >= self.target_deezer
        if source == "bandcamp_preview":
            return self.source_counts[source] >= self.target_bandcamp
        if source == "itunes_preview":
            return self.source_counts[source] >= self.target_itunes
        return False

    def _per_artist_cap(self, source: str) -> int:
        return self.max_bandcamp_per_artist if source == "bandcamp_preview" else self.max_commercial_per_artist

    def _enqueue_candidate(self, cand: dict[str, Any]) -> bool:
        """Apply fast pre-download filters (blocklist, AI-slop, dedup, artist cap) and enqueue."""
        src = cand["source"]
        if self.stop_event.is_set() or self._source_cap_reached(src):
            return False

        tid = str(cand["track_id"])
        stem = str(cand["stem"])
        artist_raw = str(cand["artist_raw"])
        title_raw = str(cand["title_raw"])

        # 1. Strict zero-leakage gate
        bl_reason = self.blocklist.block_reason(
            artist_raw,
            title_raw,
            track_id=tid,
            artist_mbid=cand.get("artist_mbid"),
            recording_mbid=cand.get("recording_mbid"),
            deezer_artist_id=cand.get("deezer_artist_id"),
            itunes_artist_id=cand.get("itunes_artist_id"),
            item_url=cand.get("item_url"),
            source_seed=cand.get("source_seed"),
        )
        if bl_reason is not None:
            self.rejects["blocked_eval_leak"] += 1
            return False

        # 2. AI-slop & spam gate
        slop = ai_slop_or_spam_reason(
            artist_raw,
            title_raw,
            album=cand.get("album"),
            label=cand.get("label"),
            tags=cand.get("tags"),
            source=src,
            duration_s=cand.get("metadata_duration_s"),
        )
        if slop is not None:
            self.rejects[f"slop:{slop.split(':', 1)[0]}"] += 1
            return False

        # 3. Dedup + per-artist cap + in-flight dedup
        pa = primary_artist_key(artist_raw) or norm_artist_nfkd(artist_raw)
        if not pa:
            self.rejects["empty_primary_artist"] += 1
            return False

        with self.writer_lock:
            if tid in self.in_flight_ids:
                return False
            if self.artist_counts[pa] + self.in_flight_artist_counts[pa] >= self._per_artist_cap(src):
                self.rejects["artist_cap"] += 1
                return False
            dup_r = self.dedup.metadata_dup_reason(
                track_id=tid,
                stem=stem,
                artist=artist_raw,
                title=title_raw,
            )
            if dup_r is not None:
                self.rejects[dup_r] += 1
                return False
            self.in_flight_ids.add(tid)
            self.in_flight_artist_counts[pa] += 1
            cand["_pa"] = pa

        # Put with short timeout so producers react promptly to stop_event
        while not self.stop_event.is_set() and not self._source_cap_reached(src):
            try:
                self.work_q.put(cand, timeout=0.5)
                return True
            except queue.Full:
                continue
        with self.writer_lock:
            self.in_flight_ids.discard(tid)
            if self.in_flight_artist_counts[pa] > 0:
                self.in_flight_artist_counts[pa] -= 1
        return False

    # --- Producer A: Deezer Taste-Graph Preview Harvester ---

    def _run_deezer_producer(self) -> None:
        hc = PoliteHostClient(min_interval_s=0.115, timeout_s=15.0, max_retries=4)
        try:
            # Stage A1: Direct Deezer artist IDs from p6 + ug1k taste graphs
            while not self.stop_event.is_set() and not self._source_cap_reached("deezer_preview"):
                with self.db_lock:
                    rows = self.state_db.con.execute(
                        """
                        SELECT id, artist_name, deezer_artist_id, genre_bucket
                        FROM artist_queue
                        WHERE source_tier='deezer_taste_graph_direct' AND status='pending'
                        ORDER BY lb_listeners DESC, id ASC
                        LIMIT 25
                        """
                    ).fetchall()
                if not rows:
                    break

                for r in rows:
                    if self.stop_event.is_set() or self._source_cap_reached("deezer_preview"):
                        break
                    qid = int(r["id"])
                    dz_id = int(r["deezer_artist_id"])
                    g_bucket = str(r["genre_bucket"] or "taste_graph_deezer")
                    js, _sc = hc.request_json(
                        "GET",
                        f"https://api.deezer.com/artist/{dz_id}/top",
                        params={"limit": 10},
                        stop_event=self.stop_event,
                    )
                    found = 0
                    if isinstance(js, dict) and isinstance(js.get("data"), list):
                        for tr in js["data"]:
                            if self.stop_event.is_set() or self._source_cap_reached("deezer_preview"):
                                break
                            purl = str(tr.get("preview") or "").strip()
                            tr_id = tr.get("id")
                            if not purl or not tr_id:
                                continue
                            art_obj = tr.get("artist") or {}
                            art_name = str(art_obj.get("name") or r["artist_name"] or "").strip()
                            art_id = art_obj.get("id") or dz_id
                            title = str(tr.get("title") or "").strip()
                            alb_obj = tr.get("album") or {}
                            album = str(alb_obj.get("title") or "").strip()
                            cand = {
                                "track_id": f"deezer:{tr_id}",
                                "stem": f"dz_{tr_id}",
                                "source": "deezer_preview",
                                "source_tier": "deezer_taste_graph_direct",
                                "genre_bucket": g_bucket,
                                "artist_raw": art_name,
                                "title_raw": title,
                                "album": album,
                                "deezer_artist_id": int(art_id) if art_id else None,
                                "item_url": str(tr.get("link") or ""),
                                "source_seed": f"deezer_tg:{dz_id}",
                                "preview_url": purl,
                                "ext": ".mp3",
                                "max_download_bytes": 1_500_000,
                                "metadata_duration_s": 30.0,
                            }
                            if self._enqueue_candidate(cand):
                                found += 1
                    with self.db_lock:
                        self.state_db.con.execute(
                            "UPDATE artist_queue SET status='done', tracks_found=?, updated_at=? WHERE id=?",
                            (found, time.time(), qid),
                        )
                        self.state_db.con.commit()

            # Stage A2: ListenBrainz taste-graph artists -> Deezer search -> /top
            while not self.stop_event.is_set() and not self._source_cap_reached("deezer_preview"):
                with self.db_lock:
                    rows = self.state_db.con.execute(
                        """
                        SELECT id, artist_name, norm_artist, artist_mbid, genre_bucket
                        FROM artist_queue
                        WHERE source_tier='lb_taste_graph_artists' AND status='pending'
                        ORDER BY lb_listeners DESC, id ASC
                        LIMIT 25
                        """
                    ).fetchall()
                    if rows:
                        ids = [(int(r["id"]),) for r in rows]
                        self.state_db.con.executemany(
                            "UPDATE artist_queue SET status='in_progress_dz' WHERE id=?", ids
                        )
                        self.state_db.con.commit()
                if not rows:
                    break

                for r in rows:
                    if self.stop_event.is_set() or self._source_cap_reached("deezer_preview"):
                        break
                    qid = int(r["id"])
                    aname = str(r["artist_name"])
                    target_na = str(r["norm_artist"])
                    mbid = str(r["artist_mbid"] or "")
                    g_bucket = str(r["genre_bucket"] or "lb_taste_graph")
                    js, _sc = hc.request_json(
                        "GET",
                        "https://api.deezer.com/search/artist",
                        params={"q": aname, "limit": 3},
                        stop_event=self.stop_event,
                    )
                    matched_dz_id: int | None = None
                    if isinstance(js, dict) and isinstance(js.get("data"), list):
                        for item in js["data"]:
                            if norm_artist_nfkd(item.get("name")) == target_na and item.get("id"):
                                matched_dz_id = int(item["id"])
                                break
                    found = 0
                    if matched_dz_id and self.blocklist.block_reason(aname, deezer_artist_id=matched_dz_id) is None:
                        js2, _sc2 = hc.request_json(
                            "GET",
                            f"https://api.deezer.com/artist/{matched_dz_id}/top",
                            params={"limit": 8},
                            stop_event=self.stop_event,
                        )
                        if isinstance(js2, dict) and isinstance(js2.get("data"), list):
                            for tr in js2["data"]:
                                if self.stop_event.is_set() or self._source_cap_reached("deezer_preview"):
                                    break
                                purl = str(tr.get("preview") or "").strip()
                                tr_id = tr.get("id")
                                if not purl or not tr_id:
                                    continue
                                art_obj = tr.get("artist") or {}
                                art_name = str(art_obj.get("name") or aname).strip()
                                art_id = art_obj.get("id") or matched_dz_id
                                title = str(tr.get("title") or "").strip()
                                album = str((tr.get("album") or {}).get("title") or "").strip()
                                cand = {
                                    "track_id": f"deezer:{tr_id}",
                                    "stem": f"dz_{tr_id}",
                                    "source": "deezer_preview",
                                    "source_tier": "lb_taste_graph_deezer",
                                    "genre_bucket": g_bucket,
                                    "artist_raw": art_name,
                                    "title_raw": title,
                                    "album": album,
                                    "artist_mbid": mbid,
                                    "deezer_artist_id": int(art_id) if art_id else None,
                                    "item_url": str(tr.get("link") or ""),
                                    "source_seed": f"lb_dz:{target_na}",
                                    "preview_url": purl,
                                    "ext": ".mp3",
                                    "max_download_bytes": 1_500_000,
                                    "metadata_duration_s": 30.0,
                                }
                                if self._enqueue_candidate(cand):
                                    found += 1
                    with self.db_lock:
                        self.state_db.con.execute(
                            "UPDATE artist_queue SET status='done', tracks_found=?, updated_at=? WHERE id=?",
                            (found, time.time(), qid),
                        )
                        self.state_db.con.commit()
        finally:
            hc.close()
            log.info("Deezer producer finished (packed=%d)", self.source_counts["deezer_preview"])

    # --- Producer B: Bandcamp Underground Discover Web Harvester ---

    def _run_bandcamp_producer(self) -> None:
        hc = PoliteHostClient(min_interval_s=0.40, timeout_s=15.0, max_retries=4)
        consecutive_403 = 0
        try:
            while not self.stop_event.is_set() and not self._source_cap_reached("bandcamp_preview"):
                with self.db_lock:
                    streams = self.state_db.con.execute(
                        """
                        SELECT tag, slice, cursor, pages_fetched
                        FROM bandcamp_cursors
                        WHERE done = 0
                        ORDER BY pages_fetched ASC, slice ASC, tag ASC
                        LIMIT 24
                        """
                    ).fetchall()
                if not streams:
                    break

                for st in streams:
                    if self.stop_event.is_set() or self._source_cap_reached("bandcamp_preview"):
                        break
                    tag = str(st["tag"])
                    sl = str(st["slice"])
                    cursor = str(st["cursor"])
                    pages = int(st["pages_fetched"])

                    payload = {
                        "category_id": 0,
                        "tag_norm_names": [tag],
                        "geoname_id": 0,
                        "slice": sl,
                        "time_facet_id": None,
                        "cursor": cursor,
                        "size": 60,
                        "include_result_types": ["a", "s"],
                    }
                    js, status = hc.request_json(
                        "POST",
                        "https://bandcamp.com/api/discover/1/discover_web",
                        json_body=payload,
                        stop_event=self.stop_event,
                    )
                    if status == 403:
                        consecutive_403 += 1
                        if consecutive_403 >= 3:
                            log.warning("Bandcamp returned repeated 403/gate; stopping Bandcamp cleanly.")
                            return
                        continue
                    if not isinstance(js, dict):
                        continue
                    consecutive_403 = 0

                    results = js.get("results") or []
                    next_cursor = js.get("cursor")
                    is_done = 1 if (not results or not next_cursor or pages >= 40) else 0

                    for item in results:
                        if self.stop_event.is_set() or self._source_cap_reached("bandcamp_preview"):
                            break
                        pd = item.get("playerData") or {}
                        if pd.get("isStreamingDisabled"):
                            continue
                        stream_url = str(pd.get("streamUrl") or "").strip()
                        bc_track_id = pd.get("id") or item.get("itemId")
                        if not stream_url or not bc_track_id:
                            continue
                        artist_raw = str(
                            pd.get("artistName")
                            or item.get("albumArtist")
                            or item.get("bandName")
                            or ""
                        ).strip()
                        band_name = str(item.get("bandName") or "").strip()
                        title_raw = str(pd.get("title") or item.get("title") or "").strip()
                        album_raw = str((pd.get("album") or {}).get("title") or item.get("title") or "").strip()
                        dur = pd.get("duration") or item.get("duration")
                        try:
                            dur_f = float(dur) if dur is not None else 60.0
                        except (TypeError, ValueError):
                            dur_f = 60.0

                        # Also check bandName against blocklist if different from artist_raw
                        if band_name and band_name != artist_raw:
                            if self.blocklist.block_reason(band_name, title_raw) is not None:
                                self.rejects["blocked_eval_leak"] += 1
                                continue

                        # Download first ~1.1 MB (~68s of 128kbps MP3) and seek 12s in for >50s tracks
                        seek_s = 12.0 if dur_f >= 50.0 else 0.0
                        cand = {
                            "track_id": f"bandcamp:{bc_track_id}",
                            "stem": f"bc_{bc_track_id}",
                            "source": "bandcamp_preview",
                            "source_tier": "bandcamp_underground",
                            "genre_bucket": f"bc_{tag}",
                            "artist_raw": artist_raw,
                            "title_raw": title_raw,
                            "album": album_raw,
                            "label": band_name,
                            "tags": [tag],
                            "item_url": str(pd.get("url") or item.get("itemUrl") or item.get("bandUrl") or ""),
                            "source_seed": f"bandcamp:{tag}:{sl}",
                            "preview_url": stream_url,
                            "ext": ".mp3",
                            "max_download_bytes": 1_150_000,
                            "metadata_duration_s": dur_f,
                            "seek_s": seek_s,
                        }
                        self._enqueue_candidate(cand)

                    with self.db_lock:
                        self.state_db.con.execute(
                            """
                            UPDATE bandcamp_cursors
                            SET cursor=?, pages_fetched=?, done=?, updated_at=?
                            WHERE tag=? AND slice=?
                            """,
                            (str(next_cursor or cursor), pages + 1, is_done, time.time(), tag, sl),
                        )
                        self.state_db.con.commit()
        finally:
            hc.close()
            log.info("Bandcamp producer finished (packed=%d)", self.source_counts["bandcamp_preview"])

    # --- Producer C: iTunes Taste-Graph & Storefront Harvester ---

    def _run_itunes_producer(self) -> None:
        hc = PoliteHostClient(min_interval_s=3.15, timeout_s=15.0, max_retries=3)
        sf_idx = 0
        try:
            while not self.stop_event.is_set() and not self._source_cap_reached("itunes_preview"):
                with self.db_lock:
                    rows = self.state_db.con.execute(
                        """
                        SELECT id, artist_name, norm_artist, artist_mbid, genre_bucket
                        FROM artist_queue
                        WHERE source_tier='lb_taste_graph_artists' AND status='pending'
                        ORDER BY id ASC
                        LIMIT 10
                        """
                    ).fetchall()
                    if rows:
                        ids = [(int(r["id"]),) for r in rows]
                        self.state_db.con.executemany(
                            "UPDATE artist_queue SET status='in_progress_it' WHERE id=?", ids
                        )
                        self.state_db.con.commit()
                if not rows:
                    break

                for r in rows:
                    if self.stop_event.is_set() or self._source_cap_reached("itunes_preview"):
                        break
                    qid = int(r["id"])
                    aname = str(r["artist_name"])
                    target_na = str(r["norm_artist"])
                    mbid = str(r["artist_mbid"] or "")
                    g_bucket = str(r["genre_bucket"] or "lb_taste_graph")
                    country = ITUNES_STOREFRONTS[sf_idx % len(ITUNES_STOREFRONTS)]
                    sf_idx += 1

                    js, status = hc.request_json(
                        "GET",
                        "https://itunes.apple.com/search",
                        params={
                            "term": aname,
                            "media": "music",
                            "entity": "song",
                            "limit": 35,
                            "country": country,
                        },
                        stop_event=self.stop_event,
                    )
                    if status == 403:
                        time.sleep(10.0)
                        continue

                    found = 0
                    if isinstance(js, dict) and isinstance(js.get("results"), list):
                        for tr in js["results"]:
                            if self.stop_event.is_set() or self._source_cap_reached("itunes_preview"):
                                break
                            purl = str(tr.get("previewUrl") or "").strip()
                            tr_id = tr.get("trackId")
                            if not purl or not tr_id:
                                continue
                            art_name = str(tr.get("artistName") or "").strip()
                            title = str(tr.get("trackName") or "").strip()
                            album = str(tr.get("collectionName") or "").strip()
                            it_art_id = tr.get("artistId")
                            genre_name = str(tr.get("primaryGenreName") or "").strip().lower().replace(" ", "_")
                            dur_ms = tr.get("trackTimeMillis")
                            dur_s = float(dur_ms) / 1000.0 if dur_ms else 30.0
                            cand = {
                                "track_id": f"itunes:{tr_id}",
                                "stem": f"it_{tr_id}",
                                "source": "itunes_preview",
                                "source_tier": f"lb_itunes_{country}",
                                "genre_bucket": genre_name or g_bucket,
                                "artist_raw": art_name,
                                "title_raw": title,
                                "album": album,
                                "artist_mbid": mbid if norm_artist_nfkd(art_name) == target_na else "",
                                "itunes_artist_id": int(it_art_id) if it_art_id else None,
                                "item_url": str(tr.get("trackViewUrl") or ""),
                                "source_seed": f"itunes:{country}:{target_na}",
                                "preview_url": purl,
                                "ext": ".m4a",
                                "max_download_bytes": 1_600_000,
                                "metadata_duration_s": min(dur_s, 30.0),
                            }
                            if self._enqueue_candidate(cand):
                                found += 1

                    with self.db_lock:
                        self.state_db.con.execute(
                            "UPDATE artist_queue SET status='done', tracks_found=?, updated_at=? WHERE id=?",
                            (found, time.time(), qid),
                        )
                        self.state_db.con.commit()
        finally:
            hc.close()
            log.info("iTunes producer finished (packed=%d)", self.source_counts["itunes_preview"])

    # --- CPU Worker: Stream Download -> nice ffmpeg Decode -> DSP & -18 dBFS -> Opus + feats_u8 ---

    def _run_cpu_worker(self, worker_id: int) -> None:
        dl_client = httpx.Client(
            timeout=httpx.Timeout(15.0, connect=10.0),
            headers={"User-Agent": _USER_AGENT},
            follow_redirects=True,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
        try:
            while True:
                try:
                    cand = self.work_q.get(timeout=0.5)
                except queue.Empty:
                    if self.stop_event.is_set():
                        break
                    continue
                if cand is None:
                    self.work_q.task_done()
                    break

                tid = str(cand["track_id"])
                src = str(cand["source"])
                try:
                    if self.stop_event.is_set() or self._source_cap_reached(src):
                        continue

                    raw_bytes = stream_download_bytes(
                        dl_client,
                        str(cand["preview_url"]),
                        max_bytes=int(cand.get("max_download_bytes") or 1_500_000),
                        timeout_s=15.0,
                    )
                    if raw_bytes is None:
                        self.rejects["download_fail"] += 1
                        continue

                    clip, err, used_seek = process_and_verify_audio_bytes(
                        raw_bytes,
                        ext=str(cand.get("ext") or ".mp3"),
                        metadata_duration_s=cand.get("metadata_duration_s"),
                        seek_s=cand.get("seek_s"),
                        min_duration_s=10.0,
                        min_rms_dbfs=-45.0,
                        contiguous_energy_bands=self.contiguous_energy_bands,
                    )
                    if clip is None:
                        tag = (err or "dsp_reject").split(":", 1)[0]
                        self.rejects[tag] += 1
                        continue

                    pa = primary_artist_key(cand["artist_raw"]) or norm_artist_nfkd(cand["artist_raw"])
                    with self.writer_lock:
                        if self._source_cap_reached(src):
                            continue
                        if self.artist_counts[pa] >= self._per_artist_cap(src):
                            self.rejects["artist_cap_post"] += 1
                            continue
                        dup_m = self.dedup.metadata_dup_reason(
                            track_id=tid,
                            stem=str(cand["stem"]),
                            artist=str(cand["artist_raw"]),
                            title=str(cand["title_raw"]),
                        )
                        if dup_m is not None:
                            self.rejects[dup_m] += 1
                            continue
                        dup_fp = self.dedup.fingerprint_dup_reason(clip.fingerprint)
                        if dup_fp is not None:
                            self.rejects[dup_fp] += 1
                            continue

                        self.dedup.add(
                            track_id=tid,
                            stem=str(cand["stem"]),
                            artist=str(cand["artist_raw"]),
                            title=str(cand["title_raw"]),
                            fingerprint_hex=clip.fingerprint,
                        )
                        self.artist_counts[pa] += 1
                        self.source_counts[src] += 1
                        self.total_packed += 1
                        cand["seek_offset_s"] = used_seek
                        try:
                            with self.db_lock:
                                flushed = self.writer.add_verified(cand, clip)
                            if flushed:
                                log.info(
                                    "Flushed shard | total=%d (dz=%d bc=%d it=%d) unique_artists=%d",
                                    self.total_packed,
                                    self.source_counts["deezer_preview"],
                                    self.source_counts["bandcamp_preview"],
                                    self.source_counts["itunes_preview"],
                                    len(self.artist_counts),
                                )
                        except RuntimeError as disk_exc:
                            log.error("Disk headroom guard triggered: %s", disk_exc)
                            self.stop_event.set()
                finally:
                    pa_key = str(cand.get("_pa") or "")
                    with self.writer_lock:
                        self.in_flight_ids.discard(tid)
                        if pa_key and self.in_flight_artist_counts[pa_key] > 0:
                            self.in_flight_artist_counts[pa_key] -= 1
                    self.work_q.task_done()
        finally:
            dl_client.close()

    def run(self) -> dict[str, Any]:
        """Run producers + CPU workers until targets reached or time/signal stop."""
        # Recover any artists orphaned mid-batch from a previous interrupted run
        with self.db_lock:
            self.state_db.con.execute(
                "UPDATE artist_queue SET status='pending' WHERE status LIKE 'in_progress%'"
            )
            self.state_db.con.commit()

        workers = [
            threading.Thread(target=self._run_cpu_worker, args=(i,), name=f"w4-cpu-{i}", daemon=True)
            for i in range(self.cpu_workers)
        ]
        for w in workers:
            w.start()

        producers: list[threading.Thread] = []
        if not self._source_cap_reached("deezer_preview"):
            producers.append(threading.Thread(target=self._run_deezer_producer, name="w4-deezer", daemon=True))
        if not self._source_cap_reached("bandcamp_preview"):
            producers.append(threading.Thread(target=self._run_bandcamp_producer, name="w4-bandcamp", daemon=True))
        if not self._source_cap_reached("itunes_preview"):
            producers.append(threading.Thread(target=self._run_itunes_producer, name="w4-itunes", daemon=True))
        for p in producers:
            p.start()

        last_log_t = time.monotonic()
        try:
            while any(p.is_alive() for p in producers):
                if self.stop_event.is_set() or self.total_packed >= self.target_total:
                    self.stop_event.set()
                    break
                elapsed_min = (time.monotonic() - self.start_t) / 60.0
                if self.max_minutes is not None and elapsed_min >= self.max_minutes:
                    log.info("Reached max_minutes=%.1f; initiating clean shutdown.", self.max_minutes)
                    self.stop_event.set()
                    break
                now = time.monotonic()
                if now - last_log_t >= 30.0:
                    last_log_t = now
                    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                    free_gb = shutil.disk_usage(self.out_dir).free / (1024**3)
                    rate = self.total_packed / max(elapsed_min, 1e-3)
                    log.info(
                        "[progress %.1fm] packed=%d/%d (dz=%d bc=%d it=%d) artists=%d rate=%.0f/min q=%d rss=%.0fMB free=%.1fGiB top_rej=%s",
                        elapsed_min,
                        self.total_packed,
                        self.target_total,
                        self.source_counts["deezer_preview"],
                        self.source_counts["bandcamp_preview"],
                        self.source_counts["itunes_preview"],
                        len(self.artist_counts),
                        rate,
                        self.work_q.qsize(),
                        rss_mb,
                        free_gb,
                        dict(self.rejects.most_common(5)),
                    )
                time.sleep(1.0)
            # If producers exhausted naturally without early stop, drain remaining queued items
            if not self.stop_event.is_set():
                self.work_q.join()
        finally:
            self.stop_event.set()
            for p in producers:
                p.join(timeout=15.0)
            # Drain any leftover queued candidates so workers exit promptly on sentinels
            while True:
                try:
                    item = self.work_q.get_nowait()
                    if item is not None:
                        pa_key = str(item.get("_pa") or "")
                        with self.writer_lock:
                            self.in_flight_ids.discard(str(item["track_id"]))
                            if pa_key and self.in_flight_artist_counts[pa_key] > 0:
                                self.in_flight_artist_counts[pa_key] -= 1
                    self.work_q.task_done()
                except queue.Empty:
                    break
            for _ in workers:
                try:
                    self.work_q.put(None, timeout=2.0)
                except queue.Full:
                    pass
            for w in workers:
                w.join(timeout=30.0)
            with self.writer_lock:
                with self.db_lock:
                    self.writer.flush_shard()
                    self.writer.write_frontend_meta()

        return {
            "total_packed": self.total_packed,
            "by_source": dict(self.source_counts),
            "unique_primary_artists": len(self.artist_counts),
            "rejects": dict(self.rejects),
            "wall_s": round(time.monotonic() - self.start_t, 2),
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave 4 Leak-Free Audio Harvest & feats_u8 Packing (#598)")
    ap.add_argument("--phase", choices=("all", "queue", "harvest", "verify"), default="all")
    ap.add_argument("--data-dir", type=str, default=None, help="Override data/ root (default auto-resolved)")
    ap.add_argument("--out-dir", type=str, default=None, help="Output dir (default data/wave4_expansion)")
    ap.add_argument("--target-total", type=int, default=35_000)
    ap.add_argument("--target-deezer", type=int, default=22_000)
    ap.add_argument("--target-bandcamp", type=int, default=10_000)
    ap.add_argument("--target-itunes", type=int, default=3_000)
    ap.add_argument("--max-commercial-per-artist", type=int, default=4)
    ap.add_argument("--max-bandcamp-per-artist", type=int, default=3)
    ap.add_argument("--tracks-per-shard", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--max-lb-artists", type=int, default=50_000)
    ap.add_argument("--skip-lb-fresh", action="store_true")
    ap.add_argument("--spot-check-n", type=int, default=32)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    args = parse_args(argv)
    data_dir = Path(args.data_dir) if args.data_dir else resolve_data_dir()
    out_dir = Path(args.out_dir) if args.out_dir else (data_dir / "wave4_expansion")
    out_dir.mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(out_dir).free / (1024**3)
    log.info("Wave-4 Data Expansion | data_dir=%s | out_dir=%s | disk_free=%.1f GiB", data_dir, out_dir, free_gb)
    if free_gb < 40.0:
        raise RuntimeError(f"Insufficient disk space ({free_gb:.1f} GiB < 40.0 GiB minimum)")

    # 1. Build strict zero-leakage blocklist fresh from read-only primary DBs + Wave-3 caches
    t0 = time.perf_counter()
    blocklist = Wave4Blocklist.build_from_data_dir(data_dir, include_wave3_blocklist_json=True)
    bl_summary = blocklist.summary_dict()
    (out_dir / "wave4_blocklist_summary.json").write_text(json.dumps(bl_summary, indent=2), encoding="utf-8")
    blocklist.save_json(out_dir / "wave4_blocklist.json")
    log.info(
        "Built strict zero-leakage blocklist in %.1fs: artists=%d collapsed=%d pairs=%d dz_ids=%d mbids=%d",
        time.perf_counter() - t0,
        bl_summary["counts"]["union_blocked_artists"],
        bl_summary["counts"]["union_blocked_artists_collapsed"],
        bl_summary["counts"]["union_blocked_artist_titles"],
        bl_summary["counts"]["union_blocked_deezer_artist_ids"],
        bl_summary["counts"]["union_blocked_artist_mbids"],
    )

    state_db = HarvestStateDB(out_dir / "harvest_state.sqlite")
    try:
        # 2. Candidate Queue
        if args.phase in ("all", "queue"):
            q_stats = build_candidate_queues(
                data_dir,
                state_db,
                blocklist,
                max_lb_artists=args.max_lb_artists,
                fetch_lb_fresh=not args.skip_lb_fresh,
            )
            (out_dir / "wave4_queue_stats.json").write_text(json.dumps(q_stats, indent=2), encoding="utf-8")
            log.info("Candidate queues ready: %s", q_stats)

        # 3. Harvest + Decode + Pack
        if args.phase in ("all", "harvest"):
            dedup = Wave3DedupIndex(fp_max_hamming=4)
            n_w3 = dedup.load_manifest_jsonl(data_dir / "wave3_dataprep/wave3_audio_manifest.jsonl")
            n_vb = dedup.load_manifest_jsonl(data_dir / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl")
            # Resume: load already-packed Wave-4 tracks into dedup index
            existing_rows = state_db.load_all_packed_manifest_rows()
            for r in existing_rows:
                dedup.add(
                    track_id=r["track_id"],
                    stem=r["stem"],
                    artist=r["artist_raw"],
                    title=r["title_raw"],
                    fingerprint_hex=r["fingerprint"],
                )
            log.info(
                "Loaded dedup index: wave3_audio=%d, wave3_vocal_boost=%d, wave4_resumed=%d",
                n_w3,
                n_vb,
                len(existing_rows),
            )

            writer = Wave4PackWriter(
                out_dir,
                state_db,
                tracks_per_shard=args.tracks_per_shard,
                contiguous_energy_bands=True,
            )
            harvester = Wave4Harvester(
                out_dir=out_dir,
                data_dir=data_dir,
                state_db=state_db,
                blocklist=blocklist,
                dedup=dedup,
                writer=writer,
                target_total=args.target_total,
                target_deezer=args.target_deezer,
                target_bandcamp=args.target_bandcamp,
                target_itunes=args.target_itunes,
                max_commercial_per_artist=args.max_commercial_per_artist,
                max_bandcamp_per_artist=args.max_bandcamp_per_artist,
                cpu_workers=args.workers,
                max_minutes=args.max_minutes,
                contiguous_energy_bands=True,
            )

            def _handle_sig(signum, _frame):
                log.warning("Received signal %s; flushing and shutting down cleanly...", signum)
                harvester.stop_event.set()

            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)
            try:
                h_stats = harvester.run()
                log.info("Harvest finished: %s", h_stats)
            finally:
                writer.close()

        # 4. Strict Zero-Overlap Verification + Export
        if args.phase in ("all", "verify"):
            ver = verify_and_export_wave4_pack(
                out_dir,
                state_db,
                data_dir=data_dir,
                blocklist=blocklist,
                spot_check_n=args.spot_check_n,
                contiguous_energy_bands=True,
            )
            log.info(
                "VERIFICATION PASS: tracks=%d artists=%d zero_track_overlap=%d zero_artist_overlap=%d "
                "shards=%d audio=%.2fGiB feats_u8=%.2fGiB min_cos=%s",
                ver["total_tracks"],
                ver["unique_primary_artists"],
                ver["leakage_check"]["zero_track_overlap"],
                ver["leakage_check"]["zero_artist_overlap"],
                ver["audio_shards_count"],
                ver["audio_shards_gib"],
                ver["feats_u8_gib"],
                ver["feats_u8_min_cosine"],
            )
    finally:
        state_db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
