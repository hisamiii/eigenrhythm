"""External Public ListenBrainz 10k+ User CF Harvester & Leak-Free Pair/SVD Builder (Phase 6e).

Streams recent daily incremental public ListenBrainz dumps (`~400 MB` `.tar.zst` each) directly
through `curl | zstdcat | tar -xO` with ZERO uncompressed disk bloat, matching listens to the
10,247 benchmark catalog tracks and ~3,000 catalog artists while **strictly excluding ALL 939
usernames** in `data/bench_p6/corpus.sqlite` (`users.user_name`, case-insensitive — a strict
superset of all 258 benchmark evaluation users!).

Produces a compact `data/bench_p6/external_lb_10k.npz` (~10-20 MB) storing:
  - Sparse external user-track CSR matrix (for exact track-level CF pairs & spectral PPMI-SVD)
  - Sparse external user-artist CSR matrix (for dense cross-artist co-listening pairs)
  - Strict zero-leakage filter helpers supporting:
      * `exclude_track_ids` (Regime 6: strips all 2,049 held-out 0-play tracks completely!)
      * `exclude_artist_ids` (Strict unseen-artist audit: strips held-out artists completely!)
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

from eigenrhythm.model.whitening import apply_precision_power
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)

LB_INCREMENTAL_BASE = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/incremental/"
LB_FULLEXPORT_BASE = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/fullexport/"


def _positive_symmetric_spectral_embedding(
    mat: np.ndarray | sparse.spmatrix,
    *,
    svd_dim: int,
    mask: np.ndarray,
    seed: int = 7,
    device: str | None = None,
    oversample_factor: float = 1.6,
) -> np.ndarray:
    """Compute strictly positive-eigenvalue spectral embeddings for a symmetric (possibly indefinite) matrix.

    Audit #6 P0-1: Zero-diagonal / cross-artist-zeroed RDLAE, EASE, and PPMI matrices are strongly
    indefinite (`tr == 0`). Unsigned SVD (`U * sqrt(S)`) flips negative eigenvalues `-|lam| -> +|lam|`,
    turning repelled pairs into attraction targets. This helper retains ONLY strictly positive
    eigenpairs (`eigval > 1e-8` and `(U * V).sum(0) > 0.99` on SVD paths).
    """
    N = int(mat.shape[0])
    svd_dim = int(svd_dim)
    svd_target = np.zeros((N, svd_dim), dtype=np.float32)
    mask_b = np.asarray(mask, dtype=bool)
    n_active = int(mask_b.sum())
    if n_active <= 2 or svd_dim <= 0:
        return svd_target

    k_eff = min(svd_dim, n_active - 1)
    emb_s = np.zeros((N, 0), dtype=np.float32)

    if sparse.issparse(mat):
        from scipy.sparse.linalg import eigsh, svds

        mat_csr = mat.tocsr().astype(np.float64, copy=False)
        # Symmetrize defensively
        mat_sym = 0.5 * (mat_csr + mat_csr.T)
        if N <= 512:
            evals, evecs = np.linalg.eigh(mat_sym.toarray())
            order = np.argsort(evals)[::-1]
            evals = evals[order]
            evecs = evecs[:, order]
            pos = evals > 1e-8
            evals_p = evals[pos][:k_eff]
            evecs_p = evecs[:, pos][:, :k_eff]
            if len(evals_p) > 0:
                emb_s = (evecs_p * np.sqrt(evals_p)[None, :]).astype(np.float32)
        else:
            k_eig = min(k_eff, N - 2)
            v0 = np.random.default_rng(seed).standard_normal(N)
            try:
                evals, evecs = eigsh(mat_sym, k=k_eig, which="LA", v0=v0)
                order = np.argsort(evals)[::-1]
                evals = evals[order]
                evecs = evecs[:, order]
                pos = evals > 1e-8
                evals_p = evals[pos][:k_eff]
                evecs_p = evecs[:, pos][:, :k_eff]
                if len(evals_p) > 0:
                    emb_s = (evecs_p * np.sqrt(evals_p)[None, :]).astype(np.float32)
            except Exception:  # noqa: BLE001
                q_over = min(N - 2, max(k_eff + 8, int(round(float(oversample_factor) * k_eff))))
                u_s, s_s, vt_s = svds(mat_sym, k=q_over, random_state=seed)
                align = np.sum(u_s * vt_s.T, axis=0)
                rq = s_s * align
                pos = (align > 0.99) & (rq > 1e-8)
                pos_idx = np.flatnonzero(pos)
                if len(pos_idx) > 0:
                    order = pos_idx[np.argsort(rq[pos_idx])[::-1][:k_eff]]
                    assert float(np.min(align[order])) > 0.99, "non-positive eigenpair retained"
                    emb_s = (u_s[:, order] * np.sqrt(rq[order])[None, :]).astype(np.float32)
    else:
        import torch

        B_arr = np.asarray(mat, dtype=np.float32)
        if N <= 512:
            B_sym = 0.5 * (B_arr + B_arr.T)
            evals, evecs = np.linalg.eigh(B_sym.astype(np.float64))
            order = np.argsort(evals)[::-1]
            evals = evals[order]
            evecs = evecs[:, order]
            pos = evals > 1e-8
            evals_p = evals[pos][:k_eff]
            evecs_p = evecs[:, pos][:, :k_eff]
            if len(evals_p) > 0:
                emb_s = (evecs_p * np.sqrt(evals_p)[None, :]).astype(np.float32)
        else:
            dev_s = torch.device(device) if device is not None else torch.device("cpu")
            use_gpu_svd = (
                dev_s.type == "cuda"
                and torch.cuda.is_available()
                and N >= 1024
                and (N * N * 4 <= 2 * 1024**3)
            )
            q_over = min(N - 1, max(k_eff + 16, int(round(float(oversample_factor) * k_eff))))
            torch.manual_seed(seed)
            if use_gpu_svd:
                torch.cuda.manual_seed_all(seed)
                B_t = torch.from_numpy(B_arr).to(dev_s)
            else:
                B_t = torch.from_numpy(B_arr)
            # Audit #6 P0-1 Rayleigh-Ritz symmetric projection: cleanly separates degenerate
            # |+lam| == |-lam| subspaces (e.g. exact balanced bipartite graphs) and guarantees
            # strictly positive-semidefinite eigenpairs.
            U_s, _, _ = torch.svd_lowrank(B_t, q=q_over, niter=4)
            Q, _ = torch.linalg.qr(U_s, mode="reduced")
            BQ = B_t @ Q
            B_small = Q.T @ BQ
            B_small = 0.5 * (B_small + B_small.T)
            evals, evecs = torch.linalg.eigh(B_small.double())
            pos_idx = torch.nonzero(evals > 1e-8, as_tuple=False).reshape(-1)
            if pos_idx.numel() > 0:
                order = torch.argsort(evals[pos_idx], descending=True)[:k_eff]
                keep = pos_idx[order]
                U_pos = Q.double() @ evecs[:, keep]
                emb_t = U_pos * torch.sqrt(evals[keep]).unsqueeze(0)
                emb_s = emb_t.cpu().numpy().astype(np.float32)
            if use_gpu_svd:
                del B_t, U_s, Q, BQ, B_small, evals, evecs

    k_got = int(emb_s.shape[1])
    if k_got > 0:
        emb_s[~mask_b] = 0.0
        norms = np.linalg.norm(emb_s, axis=1, keepdims=True)
        emb_s = np.where(norms > 1e-6, emb_s / np.maximum(norms, 1e-8), 0.0)
        svd_target[:, :k_got] = emb_s.astype(np.float32)
    return svd_target


def discover_latest_fullexport_listens_url() -> str | None:
    """Discover the latest full ListenBrainz listens `.tar.zst` dump URL."""
    html = urllib.request.urlopen(LB_FULLEXPORT_BASE, timeout=30).read().decode("utf-8", errors="replace")
    dirs = sorted(set(re.findall(r'href="(listenbrainz-dump-\d+-\d{8}-\d{6}-full/)"', html)))
    for d in reversed(dirs):
        try:
            sub = urllib.request.urlopen(LB_FULLEXPORT_BASE + d, timeout=20).read().decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            log.warning("skipping fullexport %s: %s", d, e)
            continue
        m = re.search(r'href="(listenbrainz-listens-dump-[^"]+\.tar\.zst)"', sub)
        if m:
            return LB_FULLEXPORT_BASE + d + m.group(1)
    return None


def discover_recent_daily_dumps(n_days: int = 10, min_mb: int = 100) -> list[str]:
    """Discover the latest `n_days` full-size (`>= min_mb`) ListenBrainz daily incremental dumps."""
    html = urllib.request.urlopen(LB_INCREMENTAL_BASE, timeout=30).read().decode("utf-8", errors="replace")
    dirs = sorted(set(re.findall(r'href="(listenbrainz-dump-\d+-\d{8}-\d{6}-incremental/)"', html)))
    urls: list[str] = []
    # Scan backwards from most recent until we have `n_days` valid daily dumps
    for d in reversed(dirs[-max(n_days * 3, 30) :]):
        try:
            sub = urllib.request.urlopen(LB_INCREMENTAL_BASE + d, timeout=20).read().decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            log.warning("skipping %s: %s", d, e)
            continue
        m = re.search(r'href="(listenbrainz-listens-dump-[^"]+\.tar\.zst)".*?(\d+[KMG]?)\s*\r?\n', sub)
        if not m:
            continue
        fname, sz = m.group(1), m.group(2)
        mb = 0
        if sz.endswith("G"):
            mb = int(sz[:-1]) * 1024
        elif sz.endswith("M"):
            mb = int(sz[:-1])
        if mb >= min_mb:
            urls.append(LB_INCREMENTAL_BASE + d + fname)
            if len(urls) >= n_days:
                break
    return list(reversed(urls))


def load_catalog_matcher_and_exclusions(bench_dir: Path) -> dict:
    """Load strictly read-only catalog indices and the full 939-user exclusion set from `corpus.sqlite`."""
    v2_dir = bench_dir / "embeddings_v2"
    keys = json.loads((v2_dir / "keys.json").read_text())
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    N = len(keys)

    db_uri = f"file:{(bench_dir / 'corpus.sqlite').resolve()}?mode=ro"
    con = sqlite3.connect(db_uri, uri=True)
    con.row_factory = sqlite3.Row

    # Exclude ALL users ever touched in corpus.sqlite (939 users >> 258 benchmark eval users!)
    excluded_users = {
        str(r["user_name"]).strip().lower()
        for r in con.execute("SELECT user_name FROM users")
        if r["user_name"]
    }

    cat_meta: list[dict] = [None] * N  # type: ignore[list-item]
    for r in con.execute(
        "SELECT track_id, norm_artist, norm_title, recording_mbid, artist_mbid "
        "FROM catalog_tracks WHERE chunk_status='ok'"
    ):
        idx = tid_to_idx.get(int(r["track_id"]))
        if idx is not None:
            cat_meta[idx] = dict(r)
    con.close()
    assert all(m is not None for m in cat_meta), "catalog metadata mismatch with keys.json"

    uniq_artists = sorted({m["norm_artist"] for m in cat_meta})
    art_to_id = {a: i for i, a in enumerate(uniq_artists)}
    track_artist_id = np.array([art_to_id[m["norm_artist"]] for m in cat_meta], dtype=np.int32)

    mbid_to_idx: dict[str, int] = {}
    at_to_idx: dict[tuple[str, str], int] = {}
    for idx, m in enumerate(cat_meta):
        na = str(m["norm_artist"])
        nt = str(m["norm_title"])
        at_to_idx.setdefault((na, nt), idx)
        mb = (m.get("recording_mbid") or "").strip().lower()
        if mb:
            mbid_to_idx.setdefault(mb, idx)

    return {
        "N": N,
        "A": len(uniq_artists),
        "excluded_users": excluded_users,
        "art_to_id": art_to_id,
        "mbid_to_idx": mbid_to_idx,
        "at_to_idx": at_to_idx,
        "track_artist_id": track_artist_id,
    }


def _stream_one_dump_worker(args: tuple) -> dict:
    """Stream one `.tar.zst` ListenBrainz dump in memory and return matched per-user counts."""
    if len(args) == 5:
        url, excluded_users, art_to_id, mbid_to_idx, at_to_idx = args
        max_seconds = None
        target_users = None
    else:
        url, excluded_users, art_to_id, mbid_to_idx, at_to_idx, max_seconds, target_users = args
    t0 = time.time()
    # Pipeline: curl -sL --retry 3 <url> | zstdcat | tar -xO --wildcards '*/listens/*'
    p_curl = subprocess.Popen(
        ["curl", "-sSL", "--retry", "3", "--connect-timeout", "30", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    p_zstd = subprocess.Popen(
        ["zstdcat"],
        stdin=p_curl.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    p_tar = subprocess.Popen(
        ["tar", "-xO", "--wildcards", "*/listens/*"],
        stdin=p_zstd.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=1024 * 1024,
    )
    assert p_curl.stdout is not None and p_zstd.stdout is not None and p_tar.stdout is not None
    p_curl.stdout.close()
    p_zstd.stdout.close()

    # Fast local caches so repeated artist / track strings normalize only once!
    na_cache: dict[str, tuple[int, str]] = {}  # raw artist_name -> (artist_id or -1, norm_artist)
    at_raw_cache: dict[tuple[str, str], int] = {}  # (raw artist, raw title) -> track_idx or -1
    user_tracks: dict[str, Counter[int]] = defaultdict(Counter)
    user_artists: dict[str, Counter[int]] = defaultdict(Counter)
    n_lines = 0
    n_excl = 0
    n_t_hit = 0
    n_a_hit = 0
    loads = json.loads

    try:
        for raw_line in p_tar.stdout:
            if not raw_line or raw_line[0] != 123:  # '{'
                continue
            n_lines += 1
            if (max_seconds is not None or target_users is not None) and (n_lines & 65535) == 0:
                if max_seconds is not None and (time.time() - t0) >= float(max_seconds):
                    break
                if target_users is not None and len(user_artists) >= int(target_users):
                    break
            try:
                ev = loads(raw_line)
            except Exception:  # noqa: BLE001
                continue
            uname_raw = ev.get("user_name")
            if not uname_raw:
                continue
            uname = uname_raw.strip().lower()
            if uname in excluded_users:
                n_excl += 1
                continue

            tm = ev.get("track_metadata")
            if not isinstance(tm, dict):
                continue

            # 1. Fast recording MBID lookup if present
            t_idx: int | None = None
            add = tm.get("additional_info")
            if isinstance(add, dict):
                rmb = add.get("recording_mbid")
                if isinstance(rmb, str):
                    t_idx = mbid_to_idx.get(rmb.lower())

            # 2. Cached artist lookup -> gates title normalization (95%+ lines skipped in O(1)!)
            a_raw = tm.get("artist_name")
            if isinstance(a_raw, str) and a_raw:
                cached_a = na_cache.get(a_raw)
                if cached_a is None:
                    na = norm_artist(a_raw)
                    aid = art_to_id.get(na, -1)
                    cached_a = (aid, na)
                    if len(na_cache) < 300000:
                        na_cache[a_raw] = cached_a
                else:
                    aid, na = cached_a
                if aid >= 0:
                    user_artists[uname][aid] += 1
                    n_a_hit += 1
                    if t_idx is None:
                        t_raw = tm.get("track_name")
                        if isinstance(t_raw, str) and t_raw:
                            key_rt = (a_raw, t_raw)
                            hit_i = at_raw_cache.get(key_rt, -2)
                            if hit_i == -2:
                                nt = norm_title(t_raw)
                                hit_i = at_to_idx.get((na, nt), -1)
                                if len(at_raw_cache) < 400000:
                                    at_raw_cache[key_rt] = hit_i
                            if hit_i >= 0:
                                t_idx = hit_i

            if t_idx is not None:
                user_tracks[uname][t_idx] += 1
                n_t_hit += 1
    finally:
        p_tar.stdout.close()
        for p in (p_tar, p_zstd, p_curl):
            try:
                if max_seconds is not None or target_users is not None:
                    p.kill()
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                p.kill()

    return {
        "url": url.rsplit("/", 1)[-1],
        "seconds": round(time.time() - t0, 1),
        "n_lines": n_lines,
        "n_excl_skipped": n_excl,
        "n_track_hits": n_t_hit,
        "n_artist_hits": n_a_hit,
        "user_tracks": {u: dict(c) for u, c in user_tracks.items()},
        "user_artists": {u: dict(c) for u, c in user_artists.items()},
    }


def _dict_counters_to_csr(users_map: dict[str, Counter[int]], min_items: int = 2) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    kept = sorted(u for u, c in users_map.items() if len(c) >= min_items)
    ptrs = np.zeros(len(kept) + 1, dtype=np.int64)
    idxs_all: list[np.ndarray] = []
    cnts_all: list[np.ndarray] = []
    for i, u in enumerate(kept):
        c = users_map[u]
        items = sorted(c.items())
        idxs_all.append(np.array([k for k, _ in items], dtype=np.int32))
        cnts_all.append(np.array([v for _, v in items], dtype=np.int32))
        ptrs[i + 1] = ptrs[i] + len(items)
    if idxs_all:
        flat_idx = np.concatenate(idxs_all)
        flat_cnt = np.concatenate(cnts_all)
    else:
        flat_idx = np.zeros(0, dtype=np.int32)
        flat_cnt = np.zeros(0, dtype=np.int32)
    return kept, ptrs, flat_idx, flat_cnt


def harvest_external_listenbrainz(
    bench_dir: Path,
    out_path: Path | None = None,
    *,
    n_days: int = 10,
    max_workers: int = 4,
    min_track_items: int = 2,
    min_artist_items: int = 2,
    target_unique_users: int = 0,
    fullexport_max_seconds: float = 360.0,
) -> dict:
    """Stream `n_days` recent public ListenBrainz dumps (+ bounded fullexport fallback if `target_unique_users` unmet)."""
    t0 = time.time()
    out_p = out_path or (bench_dir / "external_lb_10k.npz")
    cat = load_catalog_matcher_and_exclusions(bench_dir)
    excluded_users: set[str] = cat["excluded_users"]
    urls = discover_recent_daily_dumps(n_days=n_days)
    log.info(
        "harvesting %d ListenBrainz daily dumps (excluding %d corpus/benchmark users, matching %d tracks / %d artists, target_users=%d)...",
        len(urls), len(excluded_users), cat["N"], cat["A"], target_unique_users,
    )

    merged_tracks: dict[str, Counter[int]] = defaultdict(Counter)
    merged_artists: dict[str, Counter[int]] = defaultdict(Counter)
    dump_logs: list[dict] = []
    total_lines = 0
    total_excl_skipped = 0

    worker_args = [
        (u, excluded_users, cat["art_to_id"], cat["mbid_to_idx"], cat["at_to_idx"])
        for u in urls
    ]
    with ProcessPoolExecutor(max_workers=min(max_workers, max(len(urls), 1))) as ex:
        for res in ex.map(_stream_one_dump_worker, worker_args):
            total_lines += res["n_lines"]
            total_excl_skipped += res["n_excl_skipped"]
            for u, c in res["user_tracks"].items():
                merged_tracks[u].update(c)
            for u, c in res["user_artists"].items():
                merged_artists[u].update(c)
            dump_logs.append({
                "file": res["url"],
                "seconds": res["seconds"],
                "lines": res["n_lines"],
                "track_hits": res["n_track_hits"],
                "artist_hits": res["n_artist_hits"],
            })
            cur_u = len(set(merged_tracks.keys()) | set(merged_artists.keys()))
            log.info(
                "  done %s in %.1fs: %d lines, %d track hits, %d artist hits (cum users: %d total / %d track / %d artist)",
                res["url"], res["seconds"], res["n_lines"], res["n_track_hits"], res["n_artist_hits"],
                cur_u, len(merged_tracks), len(merged_artists),
            )

    # If incremental dumps alone did not reach `target_unique_users`, supplement cleanly from fullexport!
    cur_unique = len(set(merged_tracks.keys()) | set(merged_artists.keys()))
    if target_unique_users > 0 and cur_unique < target_unique_users:
        full_url = discover_latest_fullexport_listens_url()
        if full_url:
            need = int(target_unique_users - cur_unique) + 15000
            log.info(
                "incremental dumps yielded %d unique users (< target %d); streaming bounded fullexport (%s, max %.0fs)...",
                cur_unique, target_unique_users, full_url.rsplit("/", 1)[-1], fullexport_max_seconds,
            )
            res = _stream_one_dump_worker((
                full_url, excluded_users, cat["art_to_id"], cat["mbid_to_idx"], cat["at_to_idx"],
                float(fullexport_max_seconds), int(need),
            ))
            total_lines += res["n_lines"]
            total_excl_skipped += res["n_excl_skipped"]
            for u, c in res["user_tracks"].items():
                merged_tracks[u].update(c)
            for u, c in res["user_artists"].items():
                merged_artists[u].update(c)
            dump_logs.append({
                "file": res["url"],
                "seconds": res["seconds"],
                "lines": res["n_lines"],
                "track_hits": res["n_track_hits"],
                "artist_hits": res["n_artist_hits"],
                "bounded_fullexport": True,
            })
            log.info(
                "  done bounded fullexport in %.1fs: %d lines, %d track hits, %d artist hits (cum unique users: %d)",
                res["seconds"], res["n_lines"], res["n_track_hits"], res["n_artist_hits"],
                len(set(merged_tracks.keys()) | set(merged_artists.keys())),
            )

    # HARD ZERO-LEAKAGE ASSERTION: ZERO benchmark/corpus usernames anywhere!
    assert excluded_users.isdisjoint(merged_tracks.keys()), "LEAKAGE: benchmark user in external track users!"
    assert excluded_users.isdisjoint(merged_artists.keys()), "LEAKAGE: benchmark user in external artist users!"

    t_users, t_ptr, t_idx, t_cnt = _dict_counters_to_csr(merged_tracks, min_items=min_track_items)
    a_users, a_ptr, a_idx, a_cnt = _dict_counters_to_csr(merged_artists, min_items=min_artist_items)

    meta = {
        "n_days": len(urls),
        "total_lines_scanned": total_lines,
        "excluded_corpus_users": len(excluded_users),
        "excluded_listens_skipped": total_excl_skipped,
        "n_external_users_any_match": len(set(merged_tracks.keys()) | set(merged_artists.keys())),
        "n_external_track_users_ge2": len(t_users),
        "n_external_artist_users_ge2": len(a_users),
        "n_track_interactions": int(len(t_idx)),
        "n_artist_interactions": int(len(a_idx)),
        "n_catalog_tracks_covered": int(len(np.unique(t_idx))) if len(t_idx) else 0,
        "n_catalog_artists_covered": int(len(np.unique(a_idx))) if len(a_idx) else 0,
        "wall_seconds": round(time.time() - t0, 1),
        "dumps": dump_logs,
    }

    tmp_p = out_p.with_name(f".tmp_{out_p.name}")
    np.savez_compressed(
        tmp_p,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        a_ptr=a_ptr,
        a_idx=a_idx,
        a_cnt=a_cnt,
        track_artist_id=cat["track_artist_id"],
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    os.replace(tmp_p, out_p)
    log.info(
        "saved %s (%.1f MB): %d external track users, %d external artist users, %d/%d tracks covered, %d/%d artists covered in %.1fs",
        out_p, out_p.stat().st_size / 1e6,
        meta["n_external_track_users_ge2"], meta["n_external_artist_users_ge2"],
        meta["n_catalog_tracks_covered"], cat["N"],
        meta["n_catalog_artists_covered"], cat["A"],
        meta["wall_seconds"],
    )
    return meta


# ---------------------------------------------------------------------------
# Leak-Free PPMI Co-Listening Pairs & Spectral SVD Target Builder
# ---------------------------------------------------------------------------


def build_external_cf_pairs_and_svd(
    ext_npz_path: str | Path,
    *,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    use_artist_pairs: bool = True,
    max_track_pairs: int = 350_000,
    max_artist_track_pairs: int = 250_000,
    min_track_cooccur: int = 2,
    min_artist_cooccur: int = 3,
    svd_dim: int = 256,
    seed: int = 7,
) -> dict:
    """Build strictly leak-free cross-artist co-listening pairs + spectral PPMI-SVD targets.

    Zero-leakage guarantees:
      - If `exclude_track_ids` is set (Regime 6), EVERY track in `exclude_track_ids` is zeroed out
        BEFORE building user matrices, pairs, AND spectral SVD targets, AND verified with `assert`.
      - If `exclude_artist_ids` is set (strict unseen-artist audit), EVERY track of any artist in
        `exclude_artist_ids` is zeroed out BEFORE building pairs and SVD targets, AND verified with `assert`.
    """
    rng = np.random.default_rng(seed)
    with np.load(ext_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        a_ptr = np.asarray(d["a_ptr"], dtype=np.int64)
        a_idx = np.asarray(d["a_idx"], dtype=np.int32)
        a_cnt = np.asarray(d["a_cnt"], dtype=np.int32)
        track_artist_id = np.asarray(d["track_artist_id"], dtype=np.int64)
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))

    N = len(track_artist_id)
    A = int(track_artist_id.max() + 1)
    excl_t = set(int(x) for x in (exclude_track_ids or ()))
    excl_a = set(int(x) for x in (exclude_artist_ids or ()))

    allow_track = np.ones(N, dtype=bool)
    if excl_t:
        allow_track[list(excl_t)] = False
    if excl_a:
        allow_track &= ~np.isin(track_artist_id, list(excl_a))

    # 1. Build sparse user-track matrix X_t (U_ext, N) with IDF + log1p weighting & user L2-norm
    U_t = len(t_ptr) - 1
    w_t = np.log1p(t_cnt.astype(np.float32))
    # Mask out excluded tracks strictly BEFORE any matrix product!
    keep_t = allow_track[t_idx]
    row_t = np.repeat(np.arange(U_t, dtype=np.int32), np.diff(t_ptr))[keep_t]
    col_t = t_idx[keep_t]
    val_t = w_t[keep_t]
    X_t = sparse.csr_matrix((val_t, (row_t, col_t)), shape=(U_t, N), dtype=np.float32)

    # Filter extreme bot/power users (> 1500 matched tracks) and normalize each user row so heavy users don't dominate
    u_nnz = np.diff(X_t.indptr)
    valid_u = (u_nnz >= 2) & (u_nnz <= 1500)
    X_t = X_t[valid_u]
    # Sublinear user-row scaling: 1 / sqrt(nnz_u)
    u_scale = 1.0 / np.sqrt(np.maximum(np.diff(X_t.indptr), 1).astype(np.float32))
    X_t_norm = sparse.diags(u_scale) @ X_t

    # Exact track-track co-occurrence matrix C_t = X_t_norm^T @ X_t_norm (strictly over allowed tracks!)
    C_t = (X_t_norm.T @ X_t_norm).tocoo()
    # Keep upper triangle, strictly cross-artist, above co-occurrence threshold
    t_deg = np.asarray(X_t.getnnz(axis=0), dtype=np.float64)
    tot_u = float(max(X_t.shape[0], 1))

    mask_c = (C_t.row < C_t.col) & (track_artist_id[C_t.row] != track_artist_id[C_t.col])
    r_t = C_t.row[mask_c]
    c_t = C_t.col[mask_c]
    v_t = C_t.data[mask_c]

    # Also require raw unweighted co-occurrence >= min_track_cooccur
    X_t_bin = X_t.copy()
    X_t_bin.data[:] = 1.0
    C_bin = (X_t_bin.T @ X_t_bin).tocsr()
    if len(r_t) > 0:
        raw_co = np.asarray(C_bin[r_t, c_t]).ravel()
    else:
        raw_co = np.empty(0, dtype=np.float64)
    ok_co = raw_co >= float(min_track_cooccur)
    r_t, c_t, v_t, raw_co = r_t[ok_co], c_t[ok_co], v_t[ok_co], raw_co[ok_co]

    # Shifted PPMI weight: log( (co * U) / (deg_i^0.75 * deg_j^0.75) )
    denom_t = np.power(np.maximum(t_deg[r_t], 1.0), 0.75) * np.power(np.maximum(t_deg[c_t], 1.0), 0.75)
    ppmi_t = np.maximum(0.0, np.log((raw_co * tot_u) / np.maximum(denom_t, 1e-6) + 1e-6))
    w_pair_t = (v_t * (0.5 + ppmi_t)).astype(np.float32)
    keep_pos = w_pair_t > 1e-5
    r_t, c_t, w_pair_t = r_t[keep_pos], c_t[keep_pos], w_pair_t[keep_pos]

    if len(r_t) > max_track_pairs:
        top = np.argpartition(-w_pair_t, max_track_pairs)[:max_track_pairs]
        r_t, c_t, w_pair_t = r_t[top], c_t[top], w_pair_t[top]

    pairs_list = [np.stack([r_t, c_t], axis=1).astype(np.int64)]
    weights_list = [w_pair_t.astype(np.float32)]

    # 2. Spectral PPMI-SVD Target Embeddings over allowed tracks (exact dense low-rank CF target!)
    # Combine track-level PPMI graph + (optional) artist-level PPMI graph cleanly!
    row_sym = np.concatenate([r_t, c_t])
    col_sym = np.concatenate([c_t, r_t])
    val_sym = np.concatenate([w_pair_t, w_pair_t])
    M_ppmi = sparse.csr_matrix((val_sym, (row_sym, col_sym)), shape=(N, N), dtype=np.float32)

    # Optional cross-artist pairs from the even denser 30k+ user-artist matrix (NEVER touching excluded tracks/artists!)
    n_art_pairs_added = 0
    if use_artist_pairs:
        U_a = len(a_ptr) - 1
        allow_art = np.ones(A, dtype=bool)
        if excl_a:
            allow_art[list(excl_a)] = False
        # Build allowed tracks per artist
        art_to_allowed_tracks: dict[int, np.ndarray] = {}
        for ti in np.where(allow_track)[0]:
            aid = int(track_artist_id[ti])
            art_to_allowed_tracks.setdefault(aid, []).append(int(ti))
        art_to_allowed_tracks = {k: np.array(v, dtype=np.int64) for k, v in art_to_allowed_tracks.items()}
        for aid in range(A):
            if aid not in art_to_allowed_tracks:
                allow_art[aid] = False

        # Audit #6 P0-10: When `exclude_track_ids` is set, rebuild artist-level plays strictly from
        # non-excluded tracks (`X_t`) so excluded R6 tracks belonging to multi-track artists NEVER
        # leak through pre-aggregated `a_idx`/`a_cnt` into `X_a` or `M_ppmi`.
        if excl_t:
            # Map non-excluded track CSR `X_t` -> user-artist CSR `X_a`
            t_art_valid = (track_artist_id >= 0) & (track_artist_id < A) & allow_track
            t_rows = np.flatnonzero(t_art_valid)
            t_to_a = sparse.csr_matrix(
                (np.ones(len(t_rows), dtype=np.float32), (t_rows, track_artist_id[t_rows])),
                shape=(N, A),
                dtype=np.float32,
            )
            X_a_raw = (X_t @ t_to_a).tocsr()
            if excl_a:
                X_a_raw = X_a_raw @ sparse.diags(allow_art.astype(np.float32))
            X_a = X_a_raw.tocsr()
            X_a.eliminate_zeros()
        else:
            valid_a_idx = (a_idx >= 0) & (a_idx < A)
            keep_a = np.zeros(len(a_idx), dtype=bool)
            keep_a[valid_a_idx] = allow_art[a_idx[valid_a_idx]]
            row_a = np.repeat(np.arange(U_a, dtype=np.int32), np.diff(a_ptr))[keep_a]
            col_a = a_idx[keep_a]
            val_a = np.log1p(a_cnt[keep_a].astype(np.float32))
            X_a = sparse.csr_matrix((val_a, (row_a, col_a)), shape=(U_a, A), dtype=np.float32)
        ua_nnz = np.diff(X_a.indptr)
        X_a = X_a[(ua_nnz >= 2) & (ua_nnz <= 800)]
        ua_scale = 1.0 / np.sqrt(np.maximum(np.diff(X_a.indptr), 1).astype(np.float32))
        X_a_norm = sparse.diags(ua_scale) @ X_a

        C_a = (X_a_norm.T @ X_a_norm).tocoo()
        X_a_bin = X_a.copy()
        X_a_bin.data[:] = 1.0
        C_a_bin = (X_a_bin.T @ X_a_bin).tocsr()
        a_deg = np.asarray(X_a.getnnz(axis=0), dtype=np.float64)
        tot_ua = float(max(X_a.shape[0], 1))

        m_a = C_a.row < C_a.col
        ra, ca, va = C_a.row[m_a], C_a.col[m_a], C_a.data[m_a]
        if len(ra) > 0:
            raw_coa = np.asarray(C_a_bin[ra, ca]).ravel()
        else:
            raw_coa = np.empty(0, dtype=np.float64)
        ok_a = raw_coa >= float(min_artist_cooccur)
        ra, ca, va, raw_coa = ra[ok_a], ca[ok_a], va[ok_a], raw_coa[ok_a]

        denom_a = np.power(np.maximum(a_deg[ra], 1.0), 0.75) * np.power(np.maximum(a_deg[ca], 1.0), 0.75)
        ppmi_a = np.maximum(0.0, np.log((raw_coa * tot_ua) / np.maximum(denom_a, 1e-6) + 1e-6))
        wa = (va * (0.5 + ppmi_a)).astype(np.float32)
        keep_pa = wa > 1e-5
        ra, ca, wa = ra[keep_pa], ca[keep_pa], wa[keep_pa]

        # Keep top artist pairs and sample up to 2 allowed track pairs per artist pair (strictly from allowed tracks!)
        top_a_lim = min(len(ra), max_artist_track_pairs)
        if len(ra) > top_a_lim:
            top_a = np.argpartition(-wa, top_a_lim)[:top_a_lim]
            ra, ca, wa = ra[top_a], ca[top_a], wa[top_a]

        art_pair_rows = np.empty((len(ra), 2), dtype=np.int64)
        art_pair_w = np.empty(len(ra), dtype=np.float32)
        # Scale artist-level pair weights to ~0.45x of track-level pair median so exact track pairs dominate!
        med_t = float(np.median(w_pair_t)) if len(w_pair_t) > 0 else 1.0
        med_a = float(np.median(wa)) if len(wa) > 0 else 1.0
        a_mult = 0.45 * (med_t / max(med_a, 1e-6))
        for k_i in range(len(ra)):
            ta_arr = art_to_allowed_tracks[int(ra[k_i])]
            tb_arr = art_to_allowed_tracks[int(ca[k_i])]
            art_pair_rows[k_i, 0] = ta_arr[int(rng.integers(0, len(ta_arr)))]
            art_pair_rows[k_i, 1] = tb_arr[int(rng.integers(0, len(tb_arr)))]
            art_pair_w[k_i] = float(wa[k_i] * a_mult)
        pairs_list.append(art_pair_rows)
        weights_list.append(art_pair_w)
        n_art_pairs_added = len(art_pair_rows)

        # Also add artist-level PPMI into the spectral SVD graph (weighted 0.35) so sparse tracks get clean SVD targets
        if len(art_pair_rows) > 0:
            ar_s = np.concatenate([art_pair_rows[:, 0], art_pair_rows[:, 1]])
            ac_s = np.concatenate([art_pair_rows[:, 1], art_pair_rows[:, 0]])
            av_s = np.concatenate([0.35 * art_pair_w, 0.35 * art_pair_w])
            M_ppmi = M_ppmi + sparse.csr_matrix((av_s, (ar_s, ac_s)), shape=(N, N), dtype=np.float32)

    pairs = np.concatenate(pairs_list, axis=0)
    weights = np.concatenate(weights_list, axis=0)

    # HARD ZERO-LEAKAGE ASSERTIONS!
    if len(pairs) > 0:
        flat_p = pairs.ravel()
        if excl_t:
            assert set(int(x) for x in flat_p).isdisjoint(excl_t), "LEAKAGE: excluded track in CF pairs!"
        if excl_a:
            assert set(int(track_artist_id[x]) for x in flat_p).isdisjoint(excl_a), "LEAKAGE: excluded artist in CF pairs!"
        assert np.all(track_artist_id[pairs[:, 0]] != track_artist_id[pairs[:, 1]]), "same-artist pair found!"

    # Compute normalized positive-eigenvalue spectral targets (N, svd_dim) strictly over active allowed tracks!
    row_deg = np.asarray(M_ppmi.sum(axis=1)).ravel()
    svd_mask = (row_deg > 1e-6) & allow_track
    svd_target = np.zeros((N, svd_dim), dtype=np.float32)
    if svd_mask.sum() > 8:
        inv_sqrt = np.where(row_deg > 1e-6, 1.0 / np.sqrt(np.maximum(row_deg, 1e-6)), 0.0).astype(np.float32)
        D_inv = sparse.diags(inv_sqrt)
        M_norm = (D_inv @ M_ppmi @ D_inv).tocsr()
        svd_target = _positive_symmetric_spectral_embedding(
            M_norm,
            svd_dim=int(svd_dim),
            mask=svd_mask,
            seed=int(seed),
            device=None,
        )
        if excl_t:
            assert np.all(svd_target[list(excl_t)] == 0.0), "LEAKAGE: excluded track has non-zero SVD target!"

    return {
        "pairs": pairs,
        "weights": weights,
        "svd_target": svd_target,
        "svd_mask": svd_mask,
        "n_track_pairs": int(len(r_t)),
        "n_artist_sampled_pairs": int(n_art_pairs_added),
        "n_svd_covered_tracks": int(svd_mask.sum()),
        "meta": meta,
    }


def build_external_ease_cf_pairs_and_svd(
    ext_npz_path: str | Path,
    *,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    exclude_user_ids: set[int] | None = None,
    track_artist_id_override: np.ndarray | None = None,
    ease_l2: float = 25.0,
    top_k_per_track: int = 35,
    svd_dim: int = 384,
    preserve_negative_edges: bool = False,
    neg_top_k_per_track: int = 10,
    neg_threshold: float = 1e-4,
    use_bandpass_2hop: bool = False,
    bandpass_2hop_alpha: float = 0.25,
    randomize_order: bool = False,
    device: str | None = None,
    seed: int = 7,
) -> dict:
    """Build de-confounded cross-artist `EASE^R`-precision pairs + spectral SVD targets from external LB users.

    Cancels popularity hubs via closed-form Cholesky inverse `P = (X^T X + l2 * I)^{-1}` strictly on
    external ListenBrainz users (ZERO benchmark/corpus users!). Strictly zeros out `exclude_track_ids`
    (Regime 6) and `exclude_artist_ids` (strict unseen-artist audit) BEFORE forming `X^T X`!
    """
    import torch

    with np.load(ext_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        track_artist_id = (
            np.asarray(track_artist_id_override, dtype=np.int64)
            if track_artist_id_override is not None
            else np.asarray(d["track_artist_id"], dtype=np.int64)
        )
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))

    N = len(track_artist_id)
    excl_t = set(int(x) for x in (exclude_track_ids or ()))
    excl_a = set(int(x) for x in (exclude_artist_ids or ()))

    allow_track = np.ones(N, dtype=bool)
    if excl_t:
        allow_track[list(excl_t)] = False
    if excl_a:
        allow_track &= ~np.isin(track_artist_id, list(excl_a))

    U_t = len(t_ptr) - 1
    keep_t = allow_track[t_idx]
    row_t = np.repeat(np.arange(U_t, dtype=np.int32), np.diff(t_ptr))[keep_t]
    col_t = t_idx[keep_t]
    val_t = np.log1p(t_cnt[keep_t].astype(np.float32))
    X_t = sparse.csr_matrix((val_t, (row_t, col_t)), shape=(U_t, N), dtype=np.float32)

    nnz = np.diff(X_t.indptr)
    allow_user = np.ones(U_t, dtype=bool)
    if exclude_user_ids:
        excl_u = np.fromiter((int(u) for u in exclude_user_ids if 0 <= int(u) < U_t), dtype=np.int64)
        if excl_u.size > 0:
            allow_user[excl_u] = False
    X_t = X_t[allow_user & (nnz >= 2) & (nnz <= 1500)]
    u_sc = 1.0 / np.sqrt(np.maximum(np.diff(X_t.indptr), 1).astype(np.float32))
    X_tn = sparse.diags(u_sc) @ X_t

    G = (X_tn.T @ X_tn).toarray().astype(np.float32)
    # Double-check zero rows/cols for excluded tracks strictly before Cholesky
    if not allow_track.all():
        G[~allow_track, :] = 0.0
        G[:, ~allow_track] = 0.0

    G_t = torch.from_numpy(G)
    diag_idx = torch.arange(N)
    G_t[diag_idx, diag_idx] += float(ease_l2)
    L_chol = torch.linalg.cholesky(G_t)
    P_t = torch.cholesky_inverse(L_chol)
    B_t = -P_t / P_t.diagonal().clamp(min=1e-6).unsqueeze(0)
    B_t[diag_idx, diag_idx] = 0.0
    B_signed = (0.5 * (B_t + B_t.T)).numpy().astype(np.float32)
    del G, G_t, L_chol, P_t, B_t

    # Strictly zero out same-artist blocks AND any disallowed track!
    B_signed[track_artist_id[:, None] == track_artist_id[None, :]] = 0.0
    if not allow_track.all():
        B_signed[~allow_track, :] = 0.0
        B_signed[:, ~allow_track] = 0.0

    B_sym = np.maximum(B_signed, 0.0)
    if use_bandpass_2hop and float(bandpass_2hop_alpha) > 0.0:
        B_sym = apply_bandpass_2hop_augmentation(
            B_sym,
            alpha=float(bandpass_2hop_alpha),
            allow_track=allow_track,
            track_artist_id=track_artist_id,
        )

    # Symmetric union canonicalization (RET-01): never drop directed neighbors by index order!
    pairs, weights = _extract_symmetric_topk_pairs(B_sym, allow_track, top_k_per_track, threshold=1e-4)
    if len(pairs) > 0 and randomize_order:
        # Optional deterministic pair-orientation symmetrization when caller wants unordered pairs
        orient_rng = np.random.default_rng(int(seed) + 1729)
        flip = orient_rng.random(len(pairs)) < 0.5
        pairs[flip] = pairs[flip, ::-1]

    neg_pairs = np.zeros((0, 2), dtype=np.int64)
    neg_weights = np.zeros(0, dtype=np.float32)
    if preserve_negative_edges:
        B_neg = np.maximum(-B_signed, 0.0)
        neg_pairs, neg_weights = _extract_symmetric_topk_pairs(
            B_neg, allow_track, int(neg_top_k_per_track), threshold=float(neg_threshold)
        )
        del B_neg
        if len(neg_pairs) > 0:
            flat_n = neg_pairs.ravel()
            if excl_t:
                assert set(int(x) for x in flat_n).isdisjoint(excl_t), "LEAKAGE: excluded track in EASE^R neg pairs!"
            if excl_a:
                assert set(int(track_artist_id[x]) for x in flat_n).isdisjoint(excl_a), "LEAKAGE: excluded artist in EASE^R neg pairs!"
            assert np.all(track_artist_id[neg_pairs[:, 0]] != track_artist_id[neg_pairs[:, 1]]), "same-artist neg pair!"
    del B_signed

    # Hard zero-leakage assertions!
    if len(pairs) > 0:
        flat_p = pairs.ravel()
        if excl_t:
            assert set(int(x) for x in flat_p).isdisjoint(excl_t), "LEAKAGE: excluded track in EASE^R pairs!"
        if excl_a:
            assert set(int(track_artist_id[x]) for x in flat_p).isdisjoint(excl_a), "LEAKAGE: excluded artist in EASE^R pairs!"
        assert np.all(track_artist_id[pairs[:, 0]] != track_artist_id[pairs[:, 1]]), "same-artist pair found!"

    row_sum = B_sym.sum(axis=1)
    svd_mask = (row_sum > 1e-3) & allow_track
    svd_target = np.zeros((N, svd_dim), dtype=np.float32)
    if svd_mask.sum() > 8:
        svd_target = _positive_symmetric_spectral_embedding(
            B_sym,
            svd_dim=int(svd_dim),
            mask=svd_mask,
            seed=int(seed),
            device=device,
        )
        if excl_t:
            assert np.all(svd_target[list(excl_t)] == 0.0), "LEAKAGE: excluded track has non-zero SVD target!"

    out_ease = {
        "pairs": pairs,
        "weights": weights,
        "svd_target": svd_target,
        "svd_mask": svd_mask,
        "n_pairs": int(len(pairs)),
        "n_svd_covered_tracks": int(svd_mask.sum()),
        "meta": meta,
    }
    if preserve_negative_edges:
        out_ease["pos_pairs"] = pairs
        out_ease["pos_weights"] = weights
        out_ease["neg_pairs"] = neg_pairs
        out_ease["neg_weights"] = neg_weights
        out_ease["n_neg_pairs"] = int(len(neg_pairs))
    return out_ease


def compute_external_rdlae_fease_matrix(
    ext_npz_path: str | Path,
    *,
    audio_side_features: np.ndarray | None = None,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    exclude_user_ids: set[int] | None = None,
    track_artist_id_override: np.ndarray | None = None,
    ease_l2: float = 25.0,
    prop_alpha: float = 0.65,
    prop_beta: float | None = None,
    rdlae_xi: float = 0.45,
    deql_b: float = 0.0,
    fease_gamma: float = 0.0,
    l3ae_support_c0: float = 0.0,
    use_artist_graph: bool = False,
    artist_graph_weight: float = 0.35,
    woodbury_rank: int = 0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compute item-item precision matrix B via Propensity-Weighted RDLAE / DEQL + optional L^3AE / FEASE.

    Combines:
      - Sigmoid-log propensity column scaling (arXiv:2512.20896): `p_j = sigmoid(alpha * log(c_j + 1) + beta)`
      - Relaxed diagonal RDLAE (arXiv:2305.12922) + DEQL b > 0 diagonal dropout boost (arXiv:2603.07402)
      - Optional joint audio side-feature Gram FEASE / support-adaptive L^3AE (arXiv:2508.13500) where
        sparse/underground tracks (`c_j` small) receive stronger audio regularization without washing out
        dense warm cross-genre CF bridges
      - Optional strictly leak-free artist-level co-listening graph blend when `a_ptr`/`a_idx`/`a_cnt` exist.

    Zero-leakage guarantee: `exclude_track_ids` and `exclude_artist_ids` are zeroed out strictly BEFORE
    forming any Gram matrix, SVD, or Cholesky/Woodbury inversion.
    """
    import torch

    with np.load(ext_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        track_artist_id = (
            np.asarray(track_artist_id_override, dtype=np.int64)
            if track_artist_id_override is not None
            else np.asarray(d["track_artist_id"], dtype=np.int64)
        )
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
        has_artist_csr = ("a_ptr" in d) and ("a_idx" in d) and ("a_cnt" in d)
        if use_artist_graph and has_artist_csr:
            a_ptr = np.asarray(d["a_ptr"], dtype=np.int64)
            a_idx = np.asarray(d["a_idx"], dtype=np.int32)
            a_cnt = np.asarray(d["a_cnt"], dtype=np.int32)
        else:
            a_ptr = a_idx = a_cnt = None

    N = len(track_artist_id)
    excl_t = set(int(x) for x in (exclude_track_ids or ()))
    excl_a = set(int(x) for x in (exclude_artist_ids or ()))

    allow_track = np.ones(N, dtype=bool)
    if excl_t:
        allow_track[list(excl_t)] = False
    if excl_a:
        allow_track &= ~np.isin(track_artist_id, list(excl_a))

    U_t = len(t_ptr) - 1
    keep_t = allow_track[t_idx]
    row_t = np.repeat(np.arange(U_t, dtype=np.int32), np.diff(t_ptr))[keep_t]
    col_t = t_idx[keep_t]
    val_t = np.log1p(t_cnt[keep_t].astype(np.float32))
    X_t = sparse.csr_matrix((val_t, (row_t, col_t)), shape=(U_t, N), dtype=np.float32)

    nnz = np.diff(X_t.indptr)
    allow_user = np.ones(U_t, dtype=bool)
    if exclude_user_ids:
        excl_u = np.fromiter((int(u) for u in exclude_user_ids if 0 <= int(u) < U_t), dtype=np.int64)
        if excl_u.size > 0:
            allow_user[excl_u] = False
    X_t = X_t[allow_user & (nnz >= 2) & (nnz <= 1500)]
    u_sc = 1.0 / np.sqrt(np.maximum(np.diff(X_t.indptr), 1).astype(np.float32))
    X_tn = sparse.diags(u_sc) @ X_t
    item_pop = np.asarray(X_t.getnnz(axis=0), dtype=np.float64)

    if prop_alpha > 0.0:
        log_c = np.log1p(item_pop)
        pos_mask = (item_pop > 0) & allow_track
        beta = (
            float(-prop_alpha * np.median(log_c[pos_mask]))
            if (prop_beta is None and pos_mask.any())
            else float(prop_beta or 0.0)
        )
        z = np.clip(prop_alpha * log_c + beta, -10.0, 10.0)
        p_j = np.clip(1.0 / (1.0 + np.exp(-z)), 0.12, 0.98)
        col_scale = (1.0 / np.sqrt(p_j)).astype(np.float32)
        col_scale[~allow_track] = 0.0
        if pos_mask.any():
            col_scale /= float(np.median(col_scale[pos_mask]))
        X_use = X_tn @ sparse.diags(col_scale)
    else:
        X_use = X_tn

    lam = float(ease_l2)
    diag_idx = torch.arange(N)

    # Support-adaptive L^3AE audio scaling: sparse/underground items receive stronger audio regularization
    aud_t: torch.Tensor | None = None
    if fease_gamma > 0.0 and audio_side_features is not None:
        F_np = np.asarray(audio_side_features, dtype=np.float32).copy()
        F_np[~allow_track] = 0.0
        if l3ae_support_c0 > 0.0:
            sup_w = 1.0 / np.sqrt(1.0 + item_pop / float(l3ae_support_c0))
            sup_w[~allow_track] = 0.0
            F_np = F_np * sup_w.astype(np.float32)[:, None]
        aud_t = torch.from_numpy(F_np)

    if woodbury_rank > 0:
        from scipy.sparse.linalg import svds

        r_eff = min(int(woodbury_rank), min(X_use.shape) - 2)
        _, s_sv, vt_sv = svds(X_use, k=r_eff, random_state=seed)
        order = np.argsort(s_sv)[::-1]
        Z_cf = (vt_sv[order].T * s_sv[order][None, :]).astype(np.float32)
        if not allow_track.all():
            Z_cf[~allow_track] = 0.0
        z_parts = [torch.from_numpy(Z_cf)]
        if aud_t is not None:
            z_parts.append(float(np.sqrt(fease_gamma)) * aud_t)
        Z = torch.cat(z_parts, dim=1)
        R = Z.shape[1]
        # DEQL diagonal boost: d_vec = lam + deql_b * diag(Z Z^T)
        if deql_b > 0.0:
            g_diag = (Z * Z).sum(dim=1)
            d_vec = (lam + float(deql_b) * g_diag).clamp(min=1e-4)
        else:
            d_vec = torch.full((N,), lam, dtype=torch.float32)
        inv_d = 1.0 / d_vec
        Z_scaled = Z * inv_d.unsqueeze(1)
        M = Z.T @ Z_scaled
        M[torch.arange(R), torch.arange(R)] += 1.0
        L_m = torch.linalg.cholesky(M)
        K = torch.cholesky_solve(Z_scaled.T, L_m)
        P_t = -(Z_scaled @ K)
        P_t[diag_idx, diag_idx] += inv_d
        del Z, Z_scaled, M, L_m, K
    else:
        G = (X_use.T @ X_use).toarray().astype(np.float32)
        if not allow_track.all():
            G[~allow_track, :] = 0.0
            G[:, ~allow_track] = 0.0
        G_t = torch.from_numpy(G)
        if aud_t is not None:
            G_t = G_t + float(fease_gamma) * (aud_t @ aud_t.T)
        if deql_b > 0.0:
            g_diag = G_t.diagonal().clone()
            d_vec = (lam + float(deql_b) * g_diag).clamp(min=1e-4)
            G_t[diag_idx, diag_idx] += d_vec
        else:
            d_vec = torch.full((N,), lam, dtype=torch.float32)
            G_t[diag_idx, diag_idx] += lam
        L_chol = torch.linalg.cholesky(G_t)
        P_t = torch.cholesky_inverse(L_chol)
        del G, G_t, L_chol

    p_diag = P_t.diagonal().clamp(min=1e-6)
    if rdlae_xi > 0.0:
        # Dual-feasible RDLAE+DEQL relaxation: clamp at per-item `d_vec = lam + deql_b * g_diag`
        # (scalar `lam` produces negative Lagrange multipliers whenever `(1 - xi) / P_jj < d_j`).
        s_diag = torch.maximum(d_vec, (1.0 - float(rdlae_xi)) / p_diag)
        B_t = -P_t * s_diag.unsqueeze(0)
    else:
        B_t = -P_t / p_diag.unsqueeze(0)
    B_t[diag_idx, diag_idx] = 0.0
    B_mat = B_t.numpy().astype(np.float32)
    del P_t, B_t

    # Optional strictly leak-free artist-level DEQL/RDLAE graph augmentation (e.g., for sparse ug1k)
    if use_artist_graph and a_ptr is not None and a_idx is not None and a_cnt is not None and artist_graph_weight > 0.0:
        A_n = int(track_artist_id.max()) + 1
        allow_art = np.ones(A_n, dtype=bool)
        if excl_a:
            for ea in excl_a:
                if 0 <= ea < A_n:
                    allow_art[ea] = False
        if excl_t:
            # Strict zero-leakage: exclude every artist that owns any excluded track!
            for et in excl_t:
                a_et = int(track_artist_id[et])
                if 0 <= a_et < A_n:
                    allow_art[a_et] = False
        U_a = len(a_ptr) - 1
        keep_a = (a_idx < A_n) & allow_art[np.minimum(a_idx, A_n - 1)]
        row_a = np.repeat(np.arange(U_a, dtype=np.int32), np.diff(a_ptr))[keep_a]
        col_a = a_idx[keep_a]
        val_a = np.log1p(a_cnt[keep_a].astype(np.float32))
        X_a = sparse.csr_matrix((val_a, (row_a, col_a)), shape=(U_a, A_n), dtype=np.float32)
        nnz_a = np.diff(X_a.indptr)
        X_a = X_a[(nnz_a >= 2) & (nnz_a <= 1500)]
        ua_sc = 1.0 / np.sqrt(np.maximum(np.diff(X_a.indptr), 1).astype(np.float32))
        X_an = sparse.diags(ua_sc) @ X_a
        if prop_alpha > 0.0:
            apop = np.asarray(X_a.getnnz(axis=0), dtype=np.float64)
            alog = np.log1p(apop)
            apm = (apop > 0) & allow_art
            abeta = float(-prop_alpha * np.median(alog[apm])) if apm.any() else 0.0
            az = np.clip(prop_alpha * alog + abeta, -10.0, 10.0)
            apj = np.clip(1.0 / (1.0 + np.exp(-az)), 0.12, 0.98)
            asc = (1.0 / np.sqrt(apj)).astype(np.float32)
            asc[~allow_art] = 0.0
            if apm.any():
                asc /= float(np.median(asc[apm]))
            X_au = X_an @ sparse.diags(asc)
        else:
            X_au = X_an

        from scipy.sparse.linalg import svds as _svds_a

        ra_eff = min(max(int(woodbury_rank), 384), min(X_au.shape) - 2)
        _, sa_sv, vta_sv = _svds_a(X_au, k=ra_eff, random_state=seed + 31)
        a_ord = np.argsort(sa_sv)[::-1]
        Za = (vta_sv[a_ord].T * sa_sv[a_ord][None, :]).astype(np.float32)
        Za[~allow_art] = 0.0
        Za_t = torch.from_numpy(Za)
        lam_a = float(ease_l2)
        da_vec = (lam_a + float(deql_b) * (Za_t * Za_t).sum(dim=1)).clamp(min=1e-4) if deql_b > 0.0 else torch.full((A_n,), lam_a, dtype=torch.float32)
        inv_da = 1.0 / da_vec
        Za_sc = Za_t * inv_da.unsqueeze(1)
        Ma = Za_t.T @ Za_sc
        Ma[torch.arange(ra_eff), torch.arange(ra_eff)] += 1.0
        La_m = torch.linalg.cholesky(Ma)
        Ka = torch.cholesky_solve(Za_sc.T, La_m)
        Pa_t = -(Za_sc @ Ka)
        Pa_t[torch.arange(A_n), torch.arange(A_n)] += inv_da
        pa_diag = Pa_t.diagonal().clamp(min=1e-6)
        if rdlae_xi > 0.0:
            sa_diag = torch.maximum(da_vec, (1.0 - float(rdlae_xi)) / pa_diag)
            Ba_t = -Pa_t * sa_diag.unsqueeze(0)
        else:
            Ba_t = -Pa_t / pa_diag.unsqueeze(0)
        Ba_t[torch.arange(A_n), torch.arange(A_n)] = 0.0
        Ba_np = (0.5 * (Ba_t + Ba_t.T)).numpy().astype(np.float32)
        del Za_t, Za_sc, Ma, La_m, Ka, Pa_t, Ba_t
        # Normalize artist-level matrix scale to match track-level scale before blending
        t_std = float(np.std(B_mat)) + 1e-8
        a_std = float(np.std(Ba_np)) + 1e-8
        w_a = float(artist_graph_weight) * (t_std / a_std)
        # Map artist-artist affinities cleanly onto allowed tracks (strictly zeroing disallowed tracks!)
        art_ids_i = track_artist_id
        for i0 in range(0, N, 1024):
            i1 = min(N, i0 + 1024)
            B_mat[i0:i1] += w_a * Ba_np[art_ids_i[i0:i1]][:, art_ids_i]
        if not allow_track.all():
            B_mat[~allow_track, :] = 0.0
            B_mat[:, ~allow_track] = 0.0
        np.fill_diagonal(B_mat, 0.0)

    return B_mat, allow_track, track_artist_id, meta


def apply_bandpass_2hop_augmentation(
    B_pos: np.ndarray,
    *,
    alpha: float = 0.25,
    allow_track: np.ndarray | None = None,
    track_artist_id: np.ndarray | None = None,
    degree_floor: float = 1e-8,
    chunk_rows: int = 1024,
) -> np.ndarray:
    """Apply hub-normalized 2-hop bandpass augmentation `B^(2) = B + alpha * D^{-1/2} B^2 D^{-1/2}`.

    Strict zero-leakage & cross-artist guarantees:
      - Zeroes diagonal, same-artist blocks, and disallowed tracks BEFORE computing degrees or 2-hop
        paths (so no held-out track/artist can EVER serve as an intermediate bridge).
      - Re-zeroes diagonal, same-artist blocks (preventing `a -> b -> a'` artist self-returns), and
        disallowed tracks AFTER adding the 2-hop term.
      - Uses row-chunked `M @ M.T` (`M = D^{-1/2} B_sym`) so extra memory stays bounded (`O(chunk * N)`).
    """
    import torch

    a = float(alpha)
    if not np.isfinite(a) or a < 0.0:
        raise ValueError(f"bandpass_2hop_alpha must be finite and >= 0.0, got {alpha!r}")
    B_arr = np.asarray(B_pos, dtype=np.float32)
    if B_arr.ndim != 2 or B_arr.shape[0] != B_arr.shape[1]:
        raise ValueError(f"B_pos must be a square 2D matrix, got shape {B_arr.shape}")
    if not np.all(np.isfinite(B_arr)):
        raise ValueError("B_pos contains non-finite values")
    n_tracks = int(B_arr.shape[0])
    if n_tracks <= 1 or a == 0.0:
        return B_arr.copy()

    allow_b = np.asarray(allow_track, dtype=bool) if allow_track is not None else None
    arts_i64 = np.asarray(track_artist_id, dtype=np.int64) if track_artist_id is not None else None
    if allow_b is not None and allow_b.shape != (n_tracks,):
        raise ValueError(f"allow_track shape {allow_b.shape} != ({n_tracks},)")
    if arts_i64 is not None and arts_i64.shape != (n_tracks,):
        raise ValueError(f"track_artist_id shape {arts_i64.shape} != ({n_tracks},)")

    # Sanitize symmetric non-negative input strictly BEFORE computing degrees / 2-hop transitions.
    B_tilde = np.maximum(0.5 * (B_arr + B_arr.T), 0.0).astype(np.float32, copy=False)
    np.fill_diagonal(B_tilde, 0.0)
    if arts_i64 is not None:
        B_tilde[arts_i64[:, None] == arts_i64[None, :]] = 0.0
    if allow_b is not None and not allow_b.all():
        B_tilde[~allow_b, :] = 0.0
        B_tilde[:, ~allow_b] = 0.0

    deg = B_tilde.sum(axis=1, dtype=np.float64)
    df = float(degree_floor)
    inv_sqrt_d = np.where(deg > df, 1.0 / np.sqrt(np.maximum(deg, df)), 0.0).astype(np.float32)
    if allow_b is not None:
        inv_sqrt_d[~allow_b] = 0.0

    # Since B_tilde is symmetric: (D^{-1/2} B_tilde) (D^{-1/2} B_tilde)^T == D^{-1/2} B_tilde^2 D^{-1/2}.
    M = B_tilde * inv_sqrt_d[:, None]
    M_t = torch.from_numpy(M)
    M_T = M_t.T
    B_out = B_tilde.copy()
    step = max(64, int(chunk_rows))
    alpha_f32 = np.float32(a)
    for i0 in range(0, n_tracks, step):
        i1 = min(n_tracks, i0 + step)
        hop2_blk = torch.mm(M_t[i0:i1], M_T).numpy()
        B_out[i0:i1] += alpha_f32 * hop2_blk
    del M, M_t, M_T

    B_out = (0.5 * (B_out + B_out.T)).astype(np.float32, copy=False)
    np.fill_diagonal(B_out, 0.0)
    if arts_i64 is not None:
        B_out[arts_i64[:, None] == arts_i64[None, :]] = 0.0
    if allow_b is not None and not allow_b.all():
        B_out[~allow_b, :] = 0.0
        B_out[:, ~allow_b] = 0.0
    if not np.all(np.isfinite(B_out)):
        raise ValueError("apply_bandpass_2hop_augmentation produced non-finite values")
    return B_out


def _extract_symmetric_topk_pairs(
    B_sym: np.ndarray,
    allow_mask: np.ndarray,
    top_k_per_track: int,
    *,
    threshold: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized symmetric union top-k positive edge extraction from symmetric `(N, N)` matrix.

    Produces the exact same undirected canonicalized `(i < j)` edges with `max(B_ij, B_ji)` weights
    as the per-row dict loop, ~10-20x faster with zero Python per-edge dict overhead.
    """
    n_tracks = int(B_sym.shape[0])
    k = min(int(top_k_per_track), max(n_tracks - 1, 0))
    if n_tracks <= 1 or k <= 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float32)

    allow_rows = np.flatnonzero(allow_mask)
    if len(allow_rows) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float32)

    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    val_list: list[np.ndarray] = []
    thr = np.float32(threshold)
    chunk = 1024
    for i0 in range(0, len(allow_rows), chunk):
        rows = allow_rows[i0 : i0 + chunk]
        sub = B_sym[rows]  # (C, N)
        # argpartition over columns finds top-k candidates per row in C-speed NumPy
        if k < n_tracks:
            top_idx = np.argpartition(-sub, k - 1, axis=1)[:, :k]
        else:
            top_idx = np.broadcast_to(np.arange(n_tracks, dtype=np.int64)[None, :], sub.shape).copy()
        top_val = np.take_along_axis(sub, top_idx, axis=1)
        row_b = np.broadcast_to(rows[:, None], top_idx.shape)
        keep = (top_val > thr) & (top_idx != row_b)
        if np.any(keep):
            src_list.append(row_b[keep].astype(np.int64))
            dst_list.append(top_idx[keep].astype(np.int64))
            val_list.append(top_val[keep].astype(np.float32))

    if not src_list:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float32)

    src = np.concatenate(src_list)
    dst = np.concatenate(dst_list)
    vals = np.concatenate(val_list)
    a = np.minimum(src, dst)
    b = np.maximum(src, dst)
    # Encode (a, b) into sorted int64 key for O(E log E) vectorized dedup with max weight
    keys = a * np.int64(n_tracks) + b
    ord_k = np.argsort(keys, kind="mergesort")
    keys_s = keys[ord_k]
    vals_s = vals[ord_k]
    is_new = np.empty(len(keys_s), dtype=bool)
    is_new[0] = True
    if len(keys_s) > 1:
        is_new[1:] = keys_s[1:] != keys_s[:-1]
    grp_starts = np.flatnonzero(is_new)
    uniq_keys = keys_s[grp_starts]
    max_vals = np.maximum.reduceat(vals_s, grp_starts).astype(np.float32)
    pairs = np.column_stack([uniq_keys // np.int64(n_tracks), uniq_keys % np.int64(n_tracks)]).astype(np.int64)
    return pairs, max_vals


def build_external_rdlae_fease_cf_pairs_and_svd(
    ext_npz_path: str | Path,
    *,
    audio_side_features: np.ndarray | None = None,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    exclude_user_ids: set[int] | None = None,
    track_artist_id_override: np.ndarray | None = None,
    ease_l2: float = 25.0,
    prop_alpha: float = 0.65,
    rdlae_xi: float = 0.45,
    deql_b: float = 0.0,
    fease_gamma: float = 0.0,
    l3ae_support_c0: float = 0.0,
    use_artist_graph: bool = False,
    artist_graph_weight: float = 0.35,
    woodbury_rank: int = 0,
    top_k_per_track: int = 35,
    svd_dim: int = 384,
    preserve_negative_edges: bool = False,
    neg_top_k_per_track: int = 10,
    neg_threshold: float = 1e-4,
    neg_audio_priority_emb: np.ndarray | None = None,
    use_bandpass_2hop: bool = False,
    bandpass_2hop_alpha: float = 0.25,
    randomize_order: bool = False,
    device: str | None = None,
    seed: int = 7,
) -> dict:
    """Build strictly leak-free cross-artist pairs + spectral SVD targets via Propensity-RDLAE / DEQL / L^3AE."""
    excl_t = set(int(x) for x in (exclude_track_ids or ()))
    excl_a = set(int(x) for x in (exclude_artist_ids or ()))
    excl_u = set(int(x) for x in (exclude_user_ids or ()))
    B_mat, allow_track, track_artist_id, meta = compute_external_rdlae_fease_matrix(
        ext_npz_path,
        audio_side_features=audio_side_features,
        exclude_track_ids=excl_t,
        exclude_artist_ids=excl_a,
        exclude_user_ids=excl_u,
        track_artist_id_override=track_artist_id_override,
        ease_l2=ease_l2,
        prop_alpha=prop_alpha,
        rdlae_xi=rdlae_xi,
        deql_b=deql_b,
        fease_gamma=fease_gamma,
        l3ae_support_c0=l3ae_support_c0,
        use_artist_graph=use_artist_graph,
        artist_graph_weight=artist_graph_weight,
        woodbury_rank=woodbury_rank,
        seed=seed,
    )
    N = len(track_artist_id)
    B_signed = (0.5 * (B_mat + B_mat.T)).astype(np.float32)
    del B_mat
    B_signed[track_artist_id[:, None] == track_artist_id[None, :]] = 0.0
    if not allow_track.all():
        B_signed[~allow_track, :] = 0.0
        B_signed[:, ~allow_track] = 0.0

    B_sym = np.maximum(B_signed, 0.0)
    if use_bandpass_2hop and float(bandpass_2hop_alpha) > 0.0:
        B_sym = apply_bandpass_2hop_augmentation(
            B_sym,
            alpha=float(bandpass_2hop_alpha),
            allow_track=allow_track,
            track_artist_id=track_artist_id,
        )

    # Symmetric union canonicalization (RET-01): never drop directed neighbors by index order!
    pairs, weights = _extract_symmetric_topk_pairs(B_sym, allow_track, top_k_per_track, threshold=1e-4)
    if len(pairs) > 0 and randomize_order:
        # Optional deterministic pair-orientation symmetrization when caller wants unordered pairs
        orient_rng = np.random.default_rng(int(seed) + 1729)
        flip = orient_rng.random(len(pairs)) < 0.5
        pairs[flip] = pairs[flip, ::-1]

    neg_pairs = np.zeros((0, 2), dtype=np.int64)
    neg_weights = np.zeros(0, dtype=np.float32)
    if preserve_negative_edges:
        B_neg = np.maximum(-B_signed, 0.0)
        if neg_audio_priority_emb is not None and len(neg_audio_priority_emb) == N:
            neg_edge_w: dict[tuple[int, int], float] = {}
            ae = np.asarray(neg_audio_priority_emb, dtype=np.float32)
            aud_u = ae / np.maximum(np.linalg.norm(ae, axis=1, keepdims=True), 1e-8)
            for i in range(N):
                if not allow_track[i]:
                    continue
                row_n = B_neg[i]
                nz_n = np.where(row_n > float(neg_threshold))[0]
                if len(nz_n) == 0:
                    continue
                kn = min(int(neg_top_k_per_track), len(nz_n))
                if len(nz_n) > kn:
                    # Prioritize hard negatives: strong negative precision AND acoustically confusable (A02)
                    cos_n = np.clip(aud_u[nz_n] @ aud_u[i], 0.0, 1.0)
                    score_n = row_n[nz_n] * (0.25 + cos_n)
                    top_n = nz_n[np.argpartition(-score_n, kn - 1)[:kn]]
                else:
                    top_n = nz_n
                for j in top_n:
                    jj = int(j)
                    if i == jj:
                        continue
                    a, b = (i, jj) if i < jj else (jj, i)
                    w_ij = float(row_n[jj])
                    if w_ij > neg_edge_w.get((a, b), 0.0):
                        neg_edge_w[(a, b)] = w_ij
            if neg_edge_w:
                sorted_neg = sorted(neg_edge_w.items())
                neg_pairs = np.array([e[0] for e in sorted_neg], dtype=np.int64)
                neg_weights = np.array([e[1] for e in sorted_neg], dtype=np.float32)
        else:
            neg_pairs, neg_weights = _extract_symmetric_topk_pairs(
                B_neg, allow_track, int(neg_top_k_per_track), threshold=float(neg_threshold)
            )
        del B_neg
        if len(neg_pairs) > 0:
            flat_n = neg_pairs.ravel()
            if excl_t:
                assert set(int(x) for x in flat_n).isdisjoint(excl_t), "LEAKAGE: excluded track in RDLAE neg pairs!"
            if excl_a:
                assert set(int(track_artist_id[x]) for x in flat_n).isdisjoint(excl_a), "LEAKAGE: excluded artist in RDLAE neg pairs!"
            assert np.all(track_artist_id[neg_pairs[:, 0]] != track_artist_id[neg_pairs[:, 1]]), "same-artist neg pair!"
    del B_signed

    if len(pairs) > 0:
        flat_p = pairs.ravel()
        if excl_t:
            assert set(int(x) for x in flat_p).isdisjoint(excl_t), "LEAKAGE: excluded track in RDLAE pairs!"
        if excl_a:
            assert set(int(track_artist_id[x]) for x in flat_p).isdisjoint(excl_a), "LEAKAGE: excluded artist in RDLAE pairs!"
        assert np.all(track_artist_id[pairs[:, 0]] != track_artist_id[pairs[:, 1]]), "same-artist pair found!"

    row_sum = B_sym.sum(axis=1)
    svd_mask = (row_sum > 1e-3) & allow_track
    svd_target = np.zeros((N, svd_dim), dtype=np.float32)
    if svd_mask.sum() > 8:
        svd_target = _positive_symmetric_spectral_embedding(
            B_sym,
            svd_dim=int(svd_dim),
            mask=svd_mask,
            seed=int(seed),
            device=device,
        )
        if excl_t:
            assert np.all(svd_target[list(excl_t)] == 0.0), "LEAKAGE: excluded track has non-zero SVD target!"

    out_rdlae = {
        "pairs": pairs,
        "weights": weights,
        "svd_target": svd_target,
        "svd_mask": svd_mask,
        "n_pairs": int(len(pairs)),
        "n_svd_covered_tracks": int(svd_mask.sum()),
        "meta": meta,
    }
    if preserve_negative_edges:
        out_rdlae["pos_pairs"] = pairs
        out_rdlae["pos_weights"] = weights
        out_rdlae["neg_pairs"] = neg_pairs
        out_rdlae["neg_weights"] = neg_weights
        out_rdlae["n_neg_pairs"] = int(len(neg_pairs))
    return out_rdlae


@lru_cache(maxsize=8)
def _load_filtered_taste_csr(
    resolved_path: str,
    mtime_ns: int,
    file_size: int,
    n_items: int,
    excl_tracks: frozenset[int],
    excl_artists: frozenset[int],
    max_users: int,
    min_items: int,
    seed: int,
    excl_users: frozenset[int] = frozenset(),
) -> sparse.csr_matrix:
    """Cached filtered external user-item CSR matrix for multi-view precision estimation."""
    del mtime_ns, file_size  # part of cache key only
    with np.load(resolved_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        track_artist_id = np.asarray(d["track_artist_id"], dtype=np.int64)

    allow = np.ones(n_items, dtype=bool)
    if excl_tracks:
        allow[list(excl_tracks)] = False
    if excl_artists:
        allow &= ~np.isin(track_artist_id, list(excl_artists))

    U_t = len(t_ptr) - 1
    keep = allow[t_idx]
    row = np.repeat(np.arange(U_t, dtype=np.int32), np.diff(t_ptr))[keep]
    col = t_idx[keep]
    val = np.log1p(t_cnt[keep].astype(np.float32))
    X = sparse.csr_matrix((val, (row, col)), shape=(U_t, n_items), dtype=np.float32)
    nnz = np.diff(X.indptr)
    allow_user = np.ones(U_t, dtype=bool)
    if excl_users:
        eu_arr = np.fromiter((int(u) for u in excl_users if 0 <= int(u) < U_t), dtype=np.int64)
        if eu_arr.size > 0:
            allow_user[eu_arr] = False
    valid = np.where(allow_user & (nnz >= min_items) & (nnz <= 1500))[0]
    rng = np.random.default_rng(seed)
    if len(valid) > max_users:
        valid = rng.choice(valid, size=max_users, replace=False)
    return X[valid].tocsr()


def fit_external_taste_precision(
    emb: np.ndarray,
    ext_npz_path: str | Path,
    *,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    exclude_user_ids: set[int] | None = None,
    max_users: int = 25000,
    min_items: int = 4,
    eig_floor: float = 0.05,
    eb_prec_power: float = 1.0,
    seed: int = 7,
) -> np.ndarray:
    """Estimate Ledoit-Wolf shrunk cross-user taste precision `Sigma_taste^{-1}` for EB-Ridge.

    Strictly strips `exclude_track_ids` (Regime 6), `exclude_artist_ids` (strict 5-fold audit),
    and `exclude_user_ids` (disjoint validation users, P0-8) BEFORE computing user taste vectors.
    """
    from sklearn.covariance import LedoitWolf

    N, D = emb.shape
    p = Path(ext_npz_path).resolve()
    st = p.stat()
    excl_t = frozenset(int(x) for x in exclude_track_ids) if exclude_track_ids else frozenset()
    excl_a = frozenset(int(x) for x in exclude_artist_ids) if exclude_artist_ids else frozenset()
    excl_u = frozenset(int(x) for x in exclude_user_ids) if exclude_user_ids else frozenset()
    X_valid = _load_filtered_taste_csr(
        str(p),
        st.st_mtime_ns,
        st.st_size,
        N,
        excl_t,
        excl_a,
        int(max_users),
        int(min_items),
        int(seed),
        excl_u,
    )
    if X_valid.shape[0] < max(32, D // 4):
        return np.eye(D, dtype=np.float32)

    T = X_valid @ np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(T, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-6
    if int(ok.sum()) < max(32, D // 4):
        return np.eye(D, dtype=np.float32)
    T = T[ok] / norms[ok]
    lw = LedoitWolf(assume_centered=False).fit(T.astype(np.float64))
    cov = lw.covariance_
    tr_scale = float(np.trace(cov)) / float(D)
    cov_norm = cov / max(tr_scale, 1e-8)
    evals, evecs = np.linalg.eigh(cov_norm)
    evals = np.maximum(evals, float(eig_floor))
    prec = (evecs * (1.0 / evals)[None, :]) @ evecs.T
    prec = prec * (float(D) / float(np.trace(prec)))
    if float(eb_prec_power) != 1.0:
        return apply_precision_power(prec, eb_prec_power=float(eb_prec_power))
    return prec.astype(np.float32)


def fit_debiased_taste_precision(
    emb: np.ndarray,
    ext_npz_path: str | Path,
    *,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    exclude_user_ids: set[int] | None = None,
    max_users: int = 25000,
    min_items: int = 4,
    ips_gamma: float = 0.45,
    n_clusters: int = 16,
    cluster_balance_power: float = 0.50,
    eig_damp: float = 0.50,
    cond_max: float = 10.0,
    eb_prec_power: float = 1.0,
    seed: int = 7,
) -> np.ndarray:
    """Estimate IPS + cluster-balanced, eigenvalue-damped taste precision `P_eb` (A03, cond <= cond_max).

    Fixes FM-2 (`Spearman(x^T P_eb x, log1p(pop)) = -0.7269`, `cond = 98.5`) by:
      1. Propensity-weighting item columns by `pop_j^{-ips_gamma}` before forming user centroids.
      2. Reweighting external users via `e-means` inverse cluster density (`n_c^{-cluster_balance_power}`)
         so mainstream pop/metal listeners cannot outvote niche electronic/jazz listeners 10:1.
      3. Power-damping covariance eigenvalues (`evals ** eig_damp`) and clamping the precision condition
         number to `cond_max` (`<= 10.0`), while preserving `trace(P_eb) = D`.
    """
    from sklearn.cluster import MiniBatchKMeans

    N, D = emb.shape
    p = Path(ext_npz_path).resolve()
    st = p.stat()
    excl_t = frozenset(int(x) for x in exclude_track_ids) if exclude_track_ids else frozenset()
    excl_a = frozenset(int(x) for x in exclude_artist_ids) if exclude_artist_ids else frozenset()
    excl_u = frozenset(int(x) for x in exclude_user_ids) if exclude_user_ids else frozenset()
    X_valid = _load_filtered_taste_csr(
        str(p),
        st.st_mtime_ns,
        st.st_size,
        N,
        excl_t,
        excl_a,
        int(max_users),
        int(min_items),
        int(seed),
        excl_u,
    )
    if X_valid.shape[0] < max(32, D // 4):
        return np.eye(D, dtype=np.float32)

    # 1. Item-level IPS weighting
    if ips_gamma > 0.0:
        pop = np.asarray(X_valid.getnnz(axis=0), dtype=np.float64)
        w_item = np.where(pop > 0, (pop + 1.0) ** (-float(ips_gamma)), 0.0).astype(np.float32)
        nz_w = w_item[w_item > 0]
        if len(nz_w) > 0:
            w_item /= float(np.median(nz_w))
        X_use = X_valid @ sparse.diags(w_item)
    else:
        X_use = X_valid

    T = X_use @ np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(T, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-6
    T = (T[ok] / norms[ok]).astype(np.float64)
    U_ok = T.shape[0]
    if U_ok < max(32, D // 4):
        return np.eye(D, dtype=np.float32)

    # 2. Genre/taste-cluster inverse-density user weighting (e-means style balancing)
    u_w = np.ones(U_ok, dtype=np.float64)
    if n_clusters >= 2 and cluster_balance_power > 0.0 and U_ok >= n_clusters * 16:
        km = MiniBatchKMeans(n_clusters=int(n_clusters), random_state=int(seed), batch_size=2048, n_init=3)
        labels = km.fit_predict(T.astype(np.float32))
        cnts = np.bincount(labels, minlength=int(n_clusters)).astype(np.float64)
        u_w = np.maximum(cnts[labels], 1.0) ** (-float(cluster_balance_power))
    u_w /= max(float(u_w.sum()), 1e-12)

    # 3. Weighted Ledoit-Wolf style oracle shrinkage covariance -> power-damped precision (cond <= cond_max)
    cov = (T.T * u_w[None, :]) @ T
    cov = 0.5 * (cov + cov.T)
    tr_scale = float(np.trace(cov)) / float(D)
    cov_norm = cov / max(tr_scale, 1e-8)
    # Mild analytical shrinkage toward I (alpha = 0.08) for finite-sample stability
    cov_norm = 0.92 * cov_norm + 0.08 * np.eye(D, dtype=np.float64)

    evals, evecs = np.linalg.eigh(cov_norm)
    evals = np.maximum(evals, 1e-6)
    if eig_damp != 1.0:
        evals = evals ** float(eig_damp)
    # Enforce exact cond_max bound on precision eigenvalues
    max_ev = float(evals.max())
    min_floor = max_ev / max(float(cond_max), 1.0)
    evals = np.maximum(evals, min_floor)
    prec = (evecs * (1.0 / evals)[None, :]) @ evecs.T
    prec = 0.5 * (prec + prec.T)
    prec = prec * (float(D) / max(float(np.trace(prec)), 1e-8))
    if float(eb_prec_power) != 1.0:
        return apply_precision_power(prec, eb_prec_power=float(eb_prec_power))
    return prec.astype(np.float32)


def compute_exposure_background_gram(
    emb: np.ndarray,
    track_pop: np.ndarray,
    *,
    eta: float = 0.50,
    allow_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exposure/popularity-weighted background Gram `G_pop` (A03, FM-2).

    Replacing uniform `G_all = E^T E / N` with `G_pop = sum_i w_i e_i e_i^T` where
    `w_i proportional to (1 + log1p(pop_i))^eta` penalizes over-exposed mainstream directions
    during per-user Ridge solving, lifting IPS Cold & Long-Tail NDCG.
    """
    E = np.asarray(emb, dtype=np.float32)
    N, D = E.shape
    pop = np.maximum(np.asarray(track_pop, dtype=np.float64), 0.0)
    if len(pop) != N:
        raise ValueError(f"track_pop length {len(pop)} != emb rows {N}")
    w = (1.0 + np.log1p(pop)) ** float(eta)
    if allow_mask is not None:
        m = np.asarray(allow_mask, dtype=bool)
        w = np.where(m, w, 0.0)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        G = (E.T @ E) / float(max(N, 1))
    else:
        wn = (w / w_sum).astype(np.float32)
        G = (E * wn[:, None]).T @ E
    G = 0.5 * (G + G.T)
    return G.astype(np.float32)


def sample_external_unseen_artist_users(
    ext_npz_path: str | Path,
    track_artist_id: np.ndarray,
    *,
    n_users: int = 3500,
    min_tracks: int = 16,
    max_tracks: int = 400,
    min_artists: int = 8,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    seed: int = 7,
) -> list[dict]:
    """Sample real external ListenBrainz users with strict 80/20 unseen-artist splits (0/939 corpus users)."""
    rng = np.random.default_rng(seed)
    N = len(track_artist_id)
    allow = np.ones(N, dtype=bool)
    if exclude_track_ids:
        allow[list(int(x) for x in exclude_track_ids)] = False
    if exclude_artist_ids:
        allow &= ~np.isin(track_artist_id, list(int(x) for x in exclude_artist_ids))

    with np.load(ext_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)

    U_ext = len(t_ptr) - 1
    perm = rng.permutation(U_ext)
    out: list[dict] = []
    for u in perm:
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        L = p1 - p0
        if L < min_tracks or L > max_tracks:
            continue
        idxs = t_idx[p0:p1]
        cnts = t_cnt[p0:p1]
        m = allow[idxs]
        idxs = idxs[m].astype(np.int64)
        cnts = cnts[m].astype(np.float32)
        if len(idxs) < min_tracks:
            continue
        arts = track_artist_id[idxs]
        uniq_a = np.unique(arts)
        if len(uniq_a) < min_artists:
            continue
        n_hold = max(2, int(round(0.20 * len(uniq_a))))
        hold_a = set(rng.choice(uniq_a, size=n_hold, replace=False).tolist())
        is_hold = np.array([int(a) in hold_a for a in arts], dtype=bool)
        if is_hold.sum() < 2 or (~is_hold).sum() < 10:
            continue
        tr_idx = idxs[~is_hold]
        tr_w = np.log1p(cnts[~is_hold]).astype(np.float32)
        te_idx = idxs[is_hold]
        te_cnt = cnts[is_hold]
        seen_a = set(int(a) for a in track_artist_id[tr_idx])
        out.append({
            "user_idx": int(u),
            "train_items": (tr_idx, tr_w),
            "seen_artists": seen_a,
            "test_tracks": set(int(x) for x in te_idx),
            "test_plays": {int(x): float(c) for x, c in zip(te_idx, te_cnt)},
        })
        if len(out) >= n_users:
            break
    return out


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Harvest 10k+ external public ListenBrainz users (zero eval leakage)")
    ap.add_argument("--bench-dir", default="data/bench_p6")
    ap.add_argument("--out", default=None)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--target-users", type=int, default=0)
    ap.add_argument("--fullexport-max-seconds", type=float, default=360.0)
    args = ap.parse_args()
    bdir = Path(args.bench_dir)
    out_p = Path(args.out) if args.out else (bdir / "external_lb_10k.npz")
    meta = harvest_external_listenbrainz(
        bdir,
        out_p,
        n_days=args.days,
        max_workers=args.workers,
        target_unique_users=args.target_users,
        fullexport_max_seconds=args.fullexport_max_seconds,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
