"""Phase 6 leak-free 5-regime multi-user benchmark evaluation harness.

Evaluates every model across 200+ diverse ListenBrainz users and reports mean + 95% user-level
bootstrap CIs on:
  1. overall_chrono           (NDCG@20, Recall@50, MRR)
  2. chrono_new               (NDCG@20, Recall@50, MRR — strictly unheard tracks before cutoff)
  3. cold_unseen_artist       (NDCG@20, Recall@50, ROC-AUC — 20% artists stripped from train & ACARec)
  4. session_next_cross_artist(Hit@20, MRR — strictly different artist than immediately preceding track)
  5. long_tail_and_diversity  (Long-Tail NDCG@20, Novelty, ILD, Unique Artists@20, Calibration KL)
plus per-genre / listener-cluster slices!
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.api_cache import map_deezer_scores, map_lb_cf_scores
from eigenrhythm.bench.baselines import (
    BenchEigenConfig,
    EASERModel,
    PrecomputedCatalogTensors,
    build_acarec_embeddings,
    build_cooccurrence_pairs,
    rerank_calibrated_mmr,
    score_exp_centroid_session,
    score_frozen_knn,
    score_users_streaming,
    train_bench_cf_projector,
    train_sasrec,
    train_user_eigenrhythm_members,
    tune_easer_l2,
)
from eigenrhythm.bench.dynamicity import compute_dynamicity_features

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures & strictly leak-free splitters
# ---------------------------------------------------------------------------


@dataclass
class UserData:
    user_name: str
    genre_bucket: str
    listens: list[tuple[int, int]]  # sorted ascending by ts: (ts, catalog_idx)


@dataclass
class TemporalSplit:
    cutoff_ts: int
    train_events: list[tuple[int, int]]
    test_events: list[tuple[int, int]]
    train_tracks: set[int]
    overall_test_tracks: set[int]
    new_test_tracks: set[int]


@dataclass
class ColdArtistSplit:
    train_events: list[tuple[int, int]]
    seen_artists: set[int]
    held_out_artists: set[int]
    test_tracks: set[int]


@dataclass
class SessionEvalCase:
    prefix_events: list[tuple[int, int]]  # strictly ts < target_ts
    target_idx: int
    target_ts: int
    prev_idx: int
    prev_artist_id: int


def make_temporal_split(listens: list[tuple[int, int]], train_frac: float = 0.80) -> TemporalSplit:
    """Strict per-user temporal split with ZERO timestamp overlap (`max(train_ts) < min(test_ts)`)."""
    ordered = sorted(listens, key=lambda x: x[0])
    if len(ordered) < 2:
        return TemporalSplit(0, ordered, [], {i for _, i in ordered}, set(), set())

    uniq_ts = sorted({ts for ts, _ in ordered})
    if len(uniq_ts) < 2:
        return TemporalSplit(ordered[-1][0] + 1, ordered, [], {i for _, i in ordered}, set(), set())

    # Choose cutoff timestamp so ~80% of events are strictly `< cutoff_ts`
    cut_pos = max(1, min(len(ordered) - 1, int(len(ordered) * train_frac)))
    cutoff_ts = ordered[cut_pos][0]
    # Ensure strictly non-empty train and test with strict `<` vs `>=`
    if cutoff_ts <= ordered[0][0]:
        cutoff_ts = uniq_ts[1]

    train_ev = [(ts, idx) for ts, idx in ordered if ts < cutoff_ts]
    test_ev = [(ts, idx) for ts, idx in ordered if ts >= cutoff_ts]
    train_tr = {idx for _, idx in train_ev}
    all_test_tr = {idx for _, idx in test_ev}
    new_test_tr = all_test_tr - train_tr
    return TemporalSplit(
        cutoff_ts=cutoff_ts,
        train_events=train_ev,
        test_events=test_ev,
        train_tracks=train_tr,
        overall_test_tracks=all_test_tr,
        new_test_tracks=new_test_tr,
    )


def make_cold_artist_split(
    listens: list[tuple[int, int]],
    track_artist_id: np.ndarray,
    *,
    holdout_frac: float = 0.20,
    seed: int = 42,
) -> ColdArtistSplit:
    """Hold out `holdout_frac` of a user's artists completely from training (pure unseen-artist cold-start)."""
    artists = sorted({int(track_artist_id[idx]) for _, idx in listens})
    if len(artists) < 5:
        return ColdArtistSplit(listens, set(artists), set(), set())
    rng = np.random.default_rng(seed)
    n_hold = max(2, int(round(len(artists) * holdout_frac)))
    n_hold = min(n_hold, len(artists) - 3)
    held = set(int(a) for a in rng.choice(artists, size=n_hold, replace=False))
    train_ev = [(ts, idx) for ts, idx in listens if int(track_artist_id[idx]) not in held]
    test_tr = {idx for _, idx in listens if int(track_artist_id[idx]) in held}
    seen = {int(track_artist_id[idx]) for _, idx in train_ev}
    assert seen.isdisjoint(held), "cold artist leakage detected"
    return ColdArtistSplit(train_events=train_ev, seen_artists=seen, held_out_artists=held, test_tracks=test_tr)


def make_session_samples(
    listens: list[tuple[int, int]],
    cutoff_ts: int,
    track_artist_id: np.ndarray,
    *,
    max_len: int = 12,
    session_gap_s: int = 1800,
    min_prefix: int = 2,
    max_cases_per_user: int = 40,
) -> list[SessionEvalCase]:
    """Build strictly causal post-cutoff next-track transitions with a strictly different artist than prev."""
    ordered = sorted(listens, key=lambda x: x[0])
    cases: list[SessionEvalCase] = []
    hist: list[tuple[int, int]] = []
    for ts, idx in ordered:
        if ts >= cutoff_ts and len(hist) >= min_prefix:
            prev_ts, prev_idx = hist[-1]
            dt = ts - prev_ts
            prev_art = int(track_artist_id[prev_idx])
            tgt_art = int(track_artist_id[idx])
            if 0 < dt <= session_gap_s and tgt_art != prev_art:
                # Strictly `< ts` causal prefix!
                prefix = [(t, i) for t, i in hist[-max_len:] if t < ts]
                if len(prefix) >= min_prefix:
                    cases.append(
                        SessionEvalCase(
                            prefix_events=prefix,
                            target_idx=idx,
                            target_ts=ts,
                            prev_idx=prev_idx,
                            prev_artist_id=prev_art,
                        )
                    )
        hist.append((ts, idx))
    if len(cases) > max_cases_per_user:
        # Uniform deterministic stride so heavy users don't dominate runtime
        step = len(cases) / max_cases_per_user
        cases = [cases[int(i * step)] for i in range(max_cases_per_user)]
    return cases


# ---------------------------------------------------------------------------
# Ranking, cold-start, long-tail, diversity, calibration & bootstrap metrics
# ---------------------------------------------------------------------------


def rank_metrics_from_top(ranked: np.ndarray, targets: set[int], k_ndcg: int = 20, k_rec: int = 50) -> dict[str, float]:
    """Compute NDCG@k_ndcg, Recall@k_rec, MRR given ranked catalog indices (best first)."""
    if not targets or len(ranked) == 0:
        return {"ndcg": 0.0, "recall": 0.0, "mrr": 0.0}
    dcg = 0.0
    for r, idx in enumerate(ranked[:k_ndcg]):
        if int(idx) in targets:
            dcg += 1.0 / math.log2(r + 2.0)
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(min(k_ndcg, len(targets))))
    ndcg = dcg / max(idcg, 1e-8)

    hits_rec = sum(1 for idx in ranked[:k_rec] if int(idx) in targets)
    recall = hits_rec / len(targets)

    mrr = 0.0
    for r, idx in enumerate(ranked):
        if int(idx) in targets:
            mrr = 1.0 / (r + 1.0)
            break
    return {"ndcg": float(ndcg), "recall": float(recall), "mrr": float(mrr)}


def roc_auc_from_sorted_desc(
    sorted_desc: np.ndarray,
    pos_sorted_desc: np.ndarray,
    *,
    distinct_desc: np.ndarray | None = None,
) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U) from pre-sorted descending scores, handling ties cleanly."""
    s_arr = np.asarray(sorted_desc, dtype=np.float64)
    if s_arr.size > 0 and not np.all(np.isfinite(s_arr)):
        raise ValueError("roc_auc_from_sorted_desc received non-finite scores (NaN/Inf)")
    n = len(s_arr)
    n_pos = int(pos_sorted_desc.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    if distinct_desc is None:
        distinct_desc = np.flatnonzero(s_arr[1:] != s_arr[:-1])
    # Fast path when all scores are distinct (common for continuous model scores):
    # descending index i corresponds to ascending 1-based rank (n - i).
    if len(distinct_desc) == n - 1:
        pos_idx = np.flatnonzero(pos_sorted_desc)
        pos_ranks = float(n_pos * n - int(pos_idx.sum()))
    else:
        # Descending group [a, b) corresponds to ascending 1-based ranks [n - b + 1, n - a],
        # whose exact mean rank is n + 0.5 - 0.5 * (a + b).
        starts = np.empty(len(distinct_desc) + 1, dtype=np.int64)
        ends = np.empty(len(distinct_desc) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = distinct_desc + 1
        ends[:-1] = distinct_desc + 1
        ends[-1] = n
        cs = np.empty(n + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(pos_sorted_desc, out=cs[1:])
        pos_in_g = cs[ends] - cs[starts]
        nz = pos_in_g > 0
        avg_r = float(n) + 0.5 - 0.5 * (starts[nz] + ends[nz])
        pos_ranks = float(np.dot(pos_in_g[nz], avg_r))
    u = pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def average_precision_from_sorted_desc(
    sorted_desc: np.ndarray,
    pos_sorted_desc: np.ndarray,
    *,
    distinct_desc: np.ndarray | None = None,
) -> float:
    """Exact tie-aware PR-AUC (Average Precision) matching `sklearn.metrics.average_precision_score`."""
    s_arr = np.asarray(sorted_desc, dtype=np.float64)
    if s_arr.size > 0 and not np.all(np.isfinite(s_arr)):
        raise ValueError("average_precision_from_sorted_desc received non-finite scores (NaN/Inf)")
    n = len(s_arr)
    n_pos = int(pos_sorted_desc.sum())
    if n_pos == 0 or n_pos == n:
        return 0.0
    if distinct_desc is None:
        distinct_desc = np.flatnonzero(s_arr[1:] != s_arr[:-1])
    tps = np.cumsum(pos_sorted_desc, dtype=np.int64)
    if len(distinct_desc) == n - 1:
        pos_idx = np.flatnonzero(pos_sorted_desc)
        return float(np.sum(tps[pos_idx] / (pos_idx + 1.0)) / float(n_pos))
    thr_idx = np.empty(len(distinct_desc) + 1, dtype=np.int64)
    thr_idx[:-1] = distinct_desc
    thr_idx[-1] = n - 1
    tps_u = tps[thr_idx]
    delta_tp = np.empty_like(tps_u)
    delta_tp[0] = tps_u[0]
    delta_tp[1:] = np.diff(tps_u)
    nz = delta_tp > 0
    prec = tps_u[nz] / (thr_idx[nz] + 1.0)
    return float(np.dot(delta_tp[nz], prec) / float(n_pos))


def fast_roc_auc(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U) handling ties cleanly (vectorized NumPy)."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.size > 0 and not np.all(np.isfinite(sc)):
        raise ValueError("fast_roc_auc received non-finite scores (NaN/Inf)")
    pm = np.asarray(pos_mask, dtype=bool)
    n_pos = int(pm.sum())
    n_neg = len(pm) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(-sc, kind="quicksort")
    return roc_auc_from_sorted_desc(sc[order], pm[order])


def fit_catalog_taste_clusters(audio_emb: np.ndarray, k_clusters: int = 16, seed: int = 7) -> np.ndarray:
    """Deterministic spherical k-means over neutral frozen catalog audio embeddings -> cluster_id (N,)."""
    N, D = audio_emb.shape
    X = audio_emb / (np.linalg.norm(audio_emb, axis=1, keepdims=True) + 1e-8)
    rng = np.random.default_rng(seed)
    K = min(k_clusters, N)
    # k-means++ init
    centers = [X[int(rng.integers(0, N))]]
    for _ in range(1, K):
        sims = np.max(X @ np.stack(centers).T, axis=1)
        dist = np.maximum(1.0 - sims, 1e-6)
        p = dist / dist.sum()
        centers.append(X[int(rng.choice(N, p=p))])
    C = np.stack(centers)
    assign = np.zeros(N, dtype=np.int64)
    for _ in range(20):
        assign = np.argmax(X @ C.T, axis=1)
        new_c = []
        for k in range(K):
            m = assign == k
            if m.any():
                ck = X[m].mean(axis=0)
                new_c.append(ck / (np.linalg.norm(ck) + 1e-8))
            else:
                new_c.append(C[k])
        C = np.stack(new_c)
    return assign.astype(np.int64)


def diversity_and_calibration_metrics(
    top20: np.ndarray,
    track_artist_id: np.ndarray,
    neutral_emb: np.ndarray,
    train_user_pop: np.ndarray,
    n_total_users: int,
    cluster_ids: np.ndarray,
    user_cluster_dist: np.ndarray,
    cal_alpha: float = 0.01,
) -> dict[str, float]:
    """Compute Novelty (-log2 pop), Intra-List Diversity (ILD), Unique Artists@20, Calibration KL."""
    if len(top20) == 0:
        return {"novelty": 0.0, "ild": 0.0, "unique_artists": 0.0, "calibration_kl": 0.0}
    # 1. Novelty: mean -log2((pop + 1) / (U + 1))
    probs = (train_user_pop[top20].astype(np.float64) + 1.0) / (n_total_users + 1.0)
    novelty = float(np.mean(-np.log2(probs)))

    # 2. ILD: mean pairwise 1 - cos(e_i, e_j) over i != j in neutral frozen audio space
    E = neutral_emb[top20]
    m = len(top20)
    if m >= 2:
        sim = E @ E.T
        triu = sim[np.triu_indices(m, k=1)]
        ild = float(np.mean(1.0 - np.clip(triu, -1.0, 1.0)))
    else:
        ild = 0.0

    # 3. Unique Artists@20
    uniq_art = float(len({int(track_artist_id[i]) for i in top20}))

    # 4. Steck (RecSys 2018) Taste-Facet Calibration KL(P_user || Q_tilde)
    K = len(user_cluster_dist)
    q = np.zeros(K, dtype=np.float64)
    for idx in top20:
        q[int(cluster_ids[idx])] += 1.0
    q /= max(len(top20), 1)
    p = user_cluster_dist.astype(np.float64)
    q_tilde = (1.0 - cal_alpha) * q + cal_alpha * p
    mask = p > 1e-12
    kl = float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q_tilde[mask], 1e-12))))
    return {
        "novelty": novelty,
        "ild": ild,
        "unique_artists": uniq_art,
        "calibration_kl": kl,
    }


def bootstrap_ci(values: list[float] | np.ndarray, *, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    """Compute mean and 95% user-level bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    mean = float(arr.mean())
    if len(arr) == 1:
        return {"mean": round(mean, 5), "ci_lo": round(mean, 5), "ci_hi": round(mean, 5), "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": round(mean, 5), "ci_lo": round(float(lo), 5), "ci_hi": round(float(hi), 5), "n": int(len(arr))}


def rank_subset(scores: np.ndarray, candidate_indices: np.ndarray, top_k: int = 100) -> np.ndarray:
    """Return top_k catalog indices from `candidate_indices` sorted descending by `scores`."""
    if len(candidate_indices) == 0:
        return np.zeros(0, dtype=np.int64)
    sc = scores[candidate_indices]
    k = min(top_k, len(candidate_indices))
    if k >= len(candidate_indices):
        order = np.argsort(sc)[::-1]
        return candidate_indices[order]
    part = np.argpartition(sc, -k)[-k:]
    part = part[np.argsort(sc[part])[::-1]]
    return candidate_indices[part]


# ---------------------------------------------------------------------------
# Full Benchmark Loader & Runner
# ---------------------------------------------------------------------------


def load_corpus_metadata_only(
    bench_dir: Path,
    *,
    min_matched_listens: int = 80,
    min_matched_tracks: int = 35,
    min_matched_artists: int = 15,
) -> dict:
    """Load corpus metadata, qualified users, listens, and API caches in canonical `track_id` order.

    Canonical `ORDER BY track_id` matches `build_bench_manifest()` and `embeddings_v2/keys.json`
    1-to-1, so non-audio baselines can run and cache scores before audio extraction finishes.
    """
    con = sqlite3.connect(str(bench_dir / "corpus.sqlite"))
    con.row_factory = sqlite3.Row

    rows = con.execute(
        "SELECT track_id, norm_artist, norm_title, artist, title, recording_mbid, artist_mbid, "
        "deezer_track_id, deezer_artist_id, selection_tier "
        "FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id"
    ).fetchall()
    chunks_dir = bench_dir / "chunks"
    cat_meta: list[dict] = []
    for r in rows:
        tid = int(r["track_id"])
        if all((chunks_dir / f"b{tid:06d}_{k}.opus").exists() for k in range(3)):
            cat_meta.append(dict(r))

    N = len(cat_meta)
    tid_to_idx = {int(m["track_id"]): i for i, m in enumerate(cat_meta)}
    uniq_artists = sorted({m["norm_artist"] for m in cat_meta})
    art_map = {a: i for i, a in enumerate(uniq_artists)}
    track_artist_id = np.array([art_map[m["norm_artist"]] for m in cat_meta], dtype=np.int64)

    u_rows = con.execute(
        """
        SELECT user_name, genre_bucket
        FROM users
        WHERE accepted=1
          AND matched_listens >= ?
          AND matched_tracks >= ?
          AND matched_artists >= ?
        ORDER BY user_name
        """,
        (min_matched_listens, min_matched_tracks, min_matched_artists),
    ).fetchall()
    qual_names = {r["user_name"]: r["genre_bucket"] for r in u_rows}

    by_user: dict[str, list[tuple[int, int]]] = {u: [] for u in qual_names}
    for r in con.execute("SELECT user_name, ts, track_id FROM user_listens ORDER BY user_name, ts"):
        u = r["user_name"]
        if u in by_user:
            idx = tid_to_idx.get(int(r["track_id"]))
            if idx is not None:
                by_user[u].append((int(r["ts"]), idx))
    con.close()

    users = [
        UserData(user_name=u, genre_bucket=qual_names[u], listens=sorted(by_user[u], key=lambda x: x[0]))
        for u in sorted(qual_names.keys())
        if len(by_user[u]) >= min_matched_listens
    ]

    api_dir = bench_dir / "api_cache"
    lb_art = json.loads((api_dir / "lb_similar_artists.json").read_text()) if (api_dir / "lb_similar_artists.json").exists() else {}
    lb_rec = json.loads((api_dir / "lb_similar_recordings.json").read_text()) if (api_dir / "lb_similar_recordings.json").exists() else {}
    dz_cache = json.loads((api_dir / "deezer_artist_recs.json").read_text()) if (api_dir / "deezer_artist_recs.json").exists() else {}

    return {
        "N": N,
        "track_ids": np.array([int(m["track_id"]) for m in cat_meta], dtype=np.int64),
        "users": users,
        "catalog": cat_meta,
        "track_artist_id": track_artist_id,
        "lb_art_cache": lb_art,
        "lb_rec_cache": lb_rec,
        "dz_cache": dz_cache,
    }


def run_non_audio_baselines(bench_dir: Path, *, seed: int = 7) -> dict:
    """Run & cache all non-audio baselines (Popularity, EASE^R, SASRec, LB CF API, Deezer API)."""
    t0 = time.time()
    torch.set_num_threads(max(1, min(16, (os.cpu_count() or 8))))
    data = load_corpus_metadata_only(bench_dir)
    N: int = data["N"]
    users: list[UserData] = data["users"]
    U = len(users)
    cat_meta: list[dict] = data["catalog"]
    track_artist_id: np.ndarray = data["track_artist_id"]
    log.info("non-audio benchmark: U=%d users, N=%d tracks, A=%d artists", U, N, int(track_artist_id.max() + 1))

    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + i) for i, u in enumerate(users)]
    sess_cases = [
        make_session_samples(u.listens, t_splits[i].cutoff_ts, track_artist_id, max_len=12, session_gap_s=1800)
        for i, u in enumerate(users)
    ]

    # Strict zero-leakage sanity assertions on every user
    for ui in range(U):
        tsp, csp = t_splits[ui], c_splits[ui]
        if tsp.train_events and tsp.test_events:
            assert max(t for t, _ in tsp.train_events) < min(t for t, _ in tsp.test_events)
        assert tsp.new_test_tracks.isdisjoint(tsp.train_tracks)
        assert csp.seen_artists.isdisjoint(csp.held_out_artists)

    X_temp = np.zeros((U, N), dtype=np.float32)
    X_cold = np.zeros((U, N), dtype=np.float32)
    train_user_pop = np.zeros(N, dtype=np.int64)
    train_play_pop = np.zeros(N, dtype=np.float32)
    for ui in range(U):
        ct: dict[int, int] = {}
        for _, idx in t_splits[ui].train_events:
            ct[idx] = ct.get(idx, 0) + 1
        for idx, c in ct.items():
            X_temp[ui, idx] = math.log1p(c)
            train_user_pop[idx] += 1
            train_play_pop[idx] += math.log1p(c)
        cc: dict[int, int] = {}
        for _, idx in c_splits[ui].train_events:
            cc[idx] = cc.get(idx, 0) + 1
        for idx, c in cc.items():
            X_cold[ui, idx] = math.log1p(c)

    pop_score = train_user_pop.astype(np.float32) + 0.01 * train_play_pop
    cold_pop = (X_cold > 0).sum(axis=0).astype(np.float32) + 0.01 * X_cold.sum(axis=0)
    pop_median = float(np.median(pop_score))
    long_tail_mask = pop_score <= pop_median
    all_indices = np.arange(N, dtype=np.int64)

    # 1. Tune EASE^R L2 strictly on internal pre-cutoff 85/15 split
    X_int_tr = np.zeros((U, N), dtype=np.float32)
    int_val_tgts: list[set[int]] = []
    int_tr_seen: list[set[int]] = []
    for ui in range(U):
        sub_sp = make_temporal_split(t_splits[ui].train_events, train_frac=0.85)
        int_tr_seen.append(sub_sp.train_tracks)
        int_val_tgts.append(sub_sp.new_test_tracks)
        for _, idx in sub_sp.train_events:
            X_int_tr[ui, idx] += 1.0
    X_int_tr = np.log1p(X_int_tr)
    best_l2, l2_grid_res = tune_easer_l2(X_int_tr, int_val_tgts, int_tr_seen)
    log.info("EASE^R tuned L2=%.1f (val grid=%s)", best_l2, l2_grid_res)

    easer_temp_scores = EASERModel(l2_reg=best_l2).fit(X_temp).predict_all(X_temp)
    easer_cold_scores = EASERModel(l2_reg=best_l2).fit(X_cold).predict_all(X_cold)

    # 2. Train SASRec (temporal & cold_unseen_artist)
    log.info("training SASRec (temporal & cold-artist)...")
    seq_temp = [[idx for _, idx in sp.train_events] for sp in t_splits]
    sasrec_temp = train_sasrec(seq_temp, N, epochs=12, seed=seed)
    sasrec_temp_scores = sasrec_temp.score_prefixes(seq_temp)

    seq_cold = [[idx for _, idx in sp.train_events] for sp in c_splits]
    sasrec_cold = train_sasrec(seq_cold, N, epochs=12, seed=seed + 1)
    sasrec_cold_scores = sasrec_cold.score_prefixes(seq_cold)

    flat_prefixes: list[list[int]] = []
    flat_map: list[tuple[int, int]] = []
    for ui, cases in enumerate(sess_cases):
        for ci, case in enumerate(cases):
            flat_prefixes.append([idx for _, idx in case.prefix_events])
            flat_map.append((ui, ci))
    sasrec_sess_logits = sasrec_temp.score_prefixes(flat_prefixes) if flat_prefixes else np.zeros((0, N), dtype=np.float32)

    # 3. Live ListenBrainz Labs CF API & Deezer Radio/Related API (strictly from train splits!)
    log.info("scoring ListenBrainz Labs CF API and Deezer Radio/Related API...")
    lb_t = np.zeros((U, N), dtype=np.float32)
    lb_c = np.zeros((U, N), dtype=np.float32)
    dz_t = np.zeros((U, N), dtype=np.float32)
    dz_c = np.zeros((U, N), dtype=np.float32)
    lb_art, lb_rec, dz_cache = data["lb_art_cache"], data["lb_rec_cache"], data["dz_cache"]
    for ui in range(U):
        wt_t: dict[int, float] = {}
        for _, idx in t_splits[ui].train_events:
            wt_t[idx] = wt_t.get(idx, 0.0) + 1.0
        wt_t = {k: math.log1p(v) for k, v in wt_t.items()}
        for ti, sc in map_lb_cf_scores(wt_t, cat_meta, lb_art, lb_rec).items():
            lb_t[ui, ti] = sc
        for ti, sc in map_deezer_scores(wt_t, cat_meta, dz_cache).items():
            dz_t[ui, ti] = sc

        wt_c: dict[int, float] = {}
        for _, idx in c_splits[ui].train_events:
            wt_c[idx] = wt_c.get(idx, 0.0) + 1.0
        wt_c = {k: math.log1p(v) for k, v in wt_c.items()}
        for ti, sc in map_lb_cf_scores(wt_c, cat_meta, lb_art, lb_rec).items():
            lb_c[ui, ti] = sc
        for ti, sc in map_deezer_scores(wt_c, cat_meta, dz_cache).items():
            dz_c[ui, ti] = sc

    # Save reusable cache for run_full_benchmark
    np.savez(
        bench_dir / "non_audio_cache.npz",
        track_ids=data["track_ids"],
        user_names=np.array([u.user_name for u in users]),
        easer_tuned_l2=np.array(best_l2, dtype=np.float32),
        easer_l2_grid_json=np.array(json.dumps(l2_grid_res)),
        ease_r_t=easer_temp_scores,
        ease_r_c=easer_cold_scores,
        sasrec_t=sasrec_temp_scores,
        sasrec_c=sasrec_cold_scores,
        sasrec_sess=sasrec_sess_logits,
        lb_t=lb_t,
        lb_c=lb_c,
        dz_t=dz_t,
        dz_c=dz_c,
    )

    # Evaluate all 5 non-audio baselines immediately
    t_map = {
        "popularity": np.broadcast_to(pop_score[None, :], (U, N)),
        "ease_r": easer_temp_scores,
        "sasrec": sasrec_temp_scores,
        "listenbrainz_cf_api": lb_t,
        "deezer_radio_api": dz_t,
    }
    c_map = {
        "popularity": np.broadcast_to(cold_pop[None, :], (U, N)),
        "ease_r": easer_cold_scores,
        "sasrec": sasrec_cold_scores,
        "listenbrainz_cf_api": lb_c,
        "deezer_radio_api": dz_c,
    }

    models_out: dict[str, dict] = {}
    for mname in ("popularity", "ease_r", "sasrec", "listenbrainz_cf_api", "deezer_radio_api"):
        mo = {"ndcg@20": [], "recall@50": [], "mrr": []}
        mn = {"ndcg@20": [], "recall@50": [], "mrr": []}
        mc = {"ndcg@20": [], "recall@50": [], "roc_auc": []}
        mlt = {"long_tail_ndcg@20": [], "novelty@20": [], "unique_artists@20": []}
        for ui in range(U):
            tsp, csp = t_splits[ui], c_splits[ui]
            sc_t, sc_c = t_map[mname][ui], c_map[mname][ui]
            if tsp.overall_test_tracks:
                rm = rank_metrics_from_top(rank_subset(sc_t, all_indices, 100), tsp.overall_test_tracks)
                mo["ndcg@20"].append(rm["ndcg"]); mo["recall@50"].append(rm["recall"]); mo["mrr"].append(rm["mrr"])
            unh_mask = np.ones(N, dtype=bool)
            if tsp.train_tracks:
                unh_mask[list(tsp.train_tracks)] = False
            unh = np.where(unh_mask)[0]
            top_new = rank_subset(sc_t, unh, 100)
            if tsp.new_test_tracks:
                rm_n = rank_metrics_from_top(top_new, tsp.new_test_tracks)
                mn["ndcg@20"].append(rm_n["ndcg"]); mn["recall@50"].append(rm_n["recall"]); mn["mrr"].append(rm_n["mrr"])
                lt_tgt = {ti for ti in tsp.new_test_tracks if long_tail_mask[ti]}
                if lt_tgt:
                    lt_unh = unh[long_tail_mask[unh]]
                    rm_lt = rank_metrics_from_top(rank_subset(sc_t, lt_unh, 50), lt_tgt)
                    mlt["long_tail_ndcg@20"].append(rm_lt["ndcg"])
            top20 = top_new[:20]
            probs = (train_user_pop[top20].astype(np.float64) + 1.0) / (U + 1.0)
            mlt["novelty@20"].append(float(np.mean(-np.log2(probs))))
            mlt["unique_artists@20"].append(float(len({int(track_artist_id[i]) for i in top20})))
            if csp.test_tracks:
                cand_c = np.where(np.array([int(a) not in csp.seen_artists for a in track_artist_id], dtype=bool))[0]
                rm_c = rank_metrics_from_top(rank_subset(sc_c, cand_c, 100), csp.test_tracks)
                pos_m = np.array([int(idx) in csp.test_tracks for idx in cand_c], dtype=bool)
                mc["ndcg@20"].append(rm_c["ndcg"]); mc["recall@50"].append(rm_c["recall"]); mc["roc_auc"].append(fast_roc_auc(sc_c[cand_c], pos_m))
        models_out[mname] = {
            "overall_chrono": {k: bootstrap_ci(v) for k, v in mo.items()},
            "chrono_new": {k: bootstrap_ci(v) for k, v in mn.items()},
            "cold_unseen_artist": {k: bootstrap_ci(v) for k, v in mc.items()},
            "long_tail_and_diversity": {k: bootstrap_ci(v) for k, v in mlt.items()},
        }

    # Session next cross-artist for Popularity, EASE^R, SASRec
    sas_lookup = {flat_map[i]: sasrec_sess_logits[i] for i in range(len(flat_map))}
    sess_out: dict[str, dict] = {}
    for sm in ("popularity", "ease_r", "sasrec"):
        uh, um = [], []
        for ui, cases in enumerate(sess_cases):
            if not cases:
                continue
            ch, cm = [], []
            for ci, case in enumerate(cases):
                same_a = track_artist_id == case.prev_artist_id
                sc = pop_score if sm == "popularity" else (easer_temp_scores[ui] if sm == "ease_r" else sas_lookup[(ui, ci)])
                rank = int(((sc > float(sc[case.target_idx])) & (~same_a)).sum()) + 1
                ch.append(1.0 if rank <= 20 else 0.0)
                cm.append(1.0 / rank)
            uh.append(float(np.mean(ch)))
            um.append(float(np.mean(cm)))
        sess_out[sm] = {"hit@20": bootstrap_ci(uh), "mrr": bootstrap_ci(um)}

    res = {
        "meta": {
            "n_users": U,
            "n_catalog_tracks": N,
            "n_session_users": sum(1 for sc in sess_cases if sc),
            "n_session_cases": len(flat_prefixes),
            "easer_tuned_l2": best_l2,
            "easer_l2_grid": l2_grid_res,
            "wall_seconds": round(time.time() - t0, 1),
        },
        "models": models_out,
        "session_next_cross_artist": sess_out,
    }
    (bench_dir / "non_audio_results.json").write_text(json.dumps(res, indent=2))
    log.info("non-audio baselines finished in %.1fs -> non_audio_results.json", res["meta"]["wall_seconds"])
    return res


def load_benchmark_corpus(
    bench_dir: Path,
    *,
    min_matched_listens: int = 80,
    min_matched_tracks: int = 35,
    min_matched_artists: int = 15,
) -> dict:
    """Load corpus.sqlite, v2 embeddings, and API caches aligned to catalog index `0..N-1`."""
    v2_dir = bench_dir / "embeddings_v2"
    keys = json.loads((v2_dir / "keys.json").read_text())
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    N = len(keys)

    con = sqlite3.connect(str(bench_dir / "corpus.sqlite"))
    con.row_factory = sqlite3.Row

    # Catalog metadata aligned 0..N-1
    cat_meta: list[dict] = [None] * N  # type: ignore[list-item]
    for r in con.execute(
        "SELECT track_id, norm_artist, norm_title, artist, title, recording_mbid, artist_mbid, "
        "deezer_track_id, deezer_artist_id, selection_tier FROM catalog_tracks WHERE chunk_status='ok'"
    ):
        idx = tid_to_idx.get(int(r["track_id"]))
        if idx is not None:
            cat_meta[idx] = dict(r)
    assert all(m is not None for m in cat_meta), "catalog metadata mismatch with v2 keys.json"

    # Canonical artist IDs 0..A-1
    uniq_artists = sorted({m["norm_artist"] for m in cat_meta})
    art_map = {a: i for i, a in enumerate(uniq_artists)}
    track_artist_id = np.array([art_map[m["norm_artist"]] for m in cat_meta], dtype=np.int64)

    # Qualified users
    u_rows = con.execute(
        """
        SELECT user_name, genre_bucket
        FROM users
        WHERE accepted=1
          AND matched_listens >= ?
          AND matched_tracks >= ?
          AND matched_artists >= ?
        ORDER BY user_name
        """,
        (min_matched_listens, min_matched_tracks, min_matched_artists),
    ).fetchall()
    qual_names = {r["user_name"]: r["genre_bucket"] for r in u_rows}

    by_user: dict[str, list[tuple[int, int]]] = {u: [] for u in qual_names}
    for r in con.execute("SELECT user_name, ts, track_id FROM user_listens ORDER BY user_name, ts"):
        u = r["user_name"]
        if u in by_user:
            idx = tid_to_idx.get(int(r["track_id"]))
            if idx is not None:
                by_user[u].append((int(r["ts"]), idx))
    con.close()

    users = [
        UserData(user_name=u, genre_bucket=qual_names[u], listens=sorted(by_user[u], key=lambda x: x[0]))
        for u in sorted(qual_names.keys())
        if len(by_user[u]) >= min_matched_listens
    ]

    # Load memmapped v2 arrays
    omar = np.load(v2_dir / "omar.npy", mmap_mode="r")
    mulan = np.load(v2_dir / "mulan.npy", mmap_mode="r")
    omar_temporal = np.load(v2_dir / "omar_temporal.npy", mmap_mode="r")
    omar_stems = np.load(v2_dir / "omar_stems.npy", mmap_mode="r")
    stem_active = np.load(v2_dir / "stem_active.npy", mmap_mode="r")
    dynamics = np.load(v2_dir / "dynamics.npy", mmap_mode="r")

    dyn_cache = v2_dir / "dynamicity_12d.npy"
    if dyn_cache.exists():
        dynamicity = np.load(dyn_cache).astype(np.float32)
    else:
        log.info("computing 12-dim universal intra-track dynamicity features...")
        dynamicity = compute_dynamicity_features(omar_temporal, omar_stems, stem_active, dynamics)
        np.save(dyn_cache, dynamicity)

    # Load API caches if present
    api_dir = bench_dir / "api_cache"
    lb_art = json.loads((api_dir / "lb_similar_artists.json").read_text()) if (api_dir / "lb_similar_artists.json").exists() else {}
    lb_rec = json.loads((api_dir / "lb_similar_recordings.json").read_text()) if (api_dir / "lb_similar_recordings.json").exists() else {}
    dz_cache = json.loads((api_dir / "deezer_artist_recs.json").read_text()) if (api_dir / "deezer_artist_recs.json").exists() else {}

    return {
        "N": N,
        "users": users,
        "catalog": cat_meta,
        "track_artist_id": track_artist_id,
        "omar": omar,
        "mulan": mulan,
        "omar_temporal": omar_temporal,
        "omar_stems": omar_stems,
        "stem_active": stem_active,
        "dynamics": dynamics,
        "dynamicity": dynamicity,
        "lb_art_cache": lb_art,
        "lb_rec_cache": lb_rec,
        "dz_cache": dz_cache,
    }


def run_full_benchmark(
    bench_dir: Path,
    *,
    n_members: int = 3,
    epochs: int = 16,
    eigen_workers: int = 8,
    device: str = "auto",
    seed: int = 7,
) -> dict:
    """Execute the complete leak-free 5-regime Phase 6 benchmark suite and save results.json."""
    t_start = time.time()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    is_gpu = dev.startswith("cuda")
    torch.set_num_threads(max(1, min(16, (os.cpu_count() or 8))))
    data = load_benchmark_corpus(bench_dir)
    N: int = data["N"]
    users: list[UserData] = data["users"]
    U = len(users)
    cat_meta: list[dict] = data["catalog"]
    track_artist_id: np.ndarray = data["track_artist_id"]
    log.info("loaded Phase 6 benchmark: U=%d users, N=%d tracks, A=%d unique artists, device=%s", U, N, int(track_artist_id.max() + 1), dev)

    # 1. Build strictly leak-free splits for every user
    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + i) for i, u in enumerate(users)]
    sess_cases = [
        make_session_samples(u.listens, t_splits[i].cutoff_ts, track_artist_id, max_len=12, session_gap_s=1800)
        for i, u in enumerate(users)
    ]

    # Build strictly pre-cutoff training interaction matrix X_temp (U, N) & cold matrix X_cold (U, N)
    X_temp = np.zeros((U, N), dtype=np.float32)
    X_cold = np.zeros((U, N), dtype=np.float32)
    train_user_pop = np.zeros(N, dtype=np.int64)
    train_play_pop = np.zeros(N, dtype=np.float32)
    for ui in range(U):
        counts_t: dict[int, int] = {}
        for _, idx in t_splits[ui].train_events:
            counts_t[idx] = counts_t.get(idx, 0) + 1
        for idx, c in counts_t.items():
            X_temp[ui, idx] = math.log1p(c)
            train_user_pop[idx] += 1
            train_play_pop[idx] += math.log1p(c)

        counts_c: dict[int, int] = {}
        for _, idx in c_splits[ui].train_events:
            counts_c[idx] = counts_c.get(idx, 0) + 1
        for idx, c in counts_c.items():
            X_cold[ui, idx] = math.log1p(c)

    # Bottom-50% global training popularity mask for Long-Tail NDCG@20
    pop_score = train_user_pop.astype(np.float32) + 0.01 * train_play_pop
    pop_median = float(np.median(pop_score))
    long_tail_mask = pop_score <= pop_median
    long_tail_indices = np.where(long_tail_mask)[0]
    all_indices = np.arange(N, dtype=np.int64)
    log.info(
        "training popularity: median=%.2f, long-tail tracks=%d/%d (%.1f%%), users w/ session cases=%d",
        pop_median, len(long_tail_indices), N, 100.0 * len(long_tail_indices) / N,
        sum(1 for sc in sess_cases if sc),
    )

    # 2. Precompute catalog tensors & neutral taste clusters for ILD + Calibration KL
    cat_base = PrecomputedCatalogTensors(
        data["omar_temporal"],
        data["mulan"],
        data["omar_stems"],
        data["stem_active"],
        data["dynamics"],
        data["dynamicity"],
        seed=seed,
    )
    neutral_emb = cat_base.anchor_audio  # (N, 1536) L2-normalized frozen OMAR-RQ + MuQ-MuLan
    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)

    # Precompute each user's historical taste-cluster distribution P_user strictly on temporal train_events
    user_cluster_dists: list[np.ndarray] = []
    for ui in range(U):
        p = np.zeros(K_CLUSTERS, dtype=np.float64)
        for _, idx in t_splits[ui].train_events:
            p[int(cluster_ids[idx])] += 1.0
        p /= max(p.sum(), 1.0)
        user_cluster_dists.append(p)

    # 3. Train or reuse cached global non-audio CF models (strictly leak-free, separate temporal vs cold!)
    na_cache_p = bench_dir / "non_audio_cache.npz"
    cached_na = None
    if na_cache_p.exists():
        with np.load(na_cache_p, allow_pickle=False) as d:
            want_tids = np.array([int(m["track_id"]) for m in cat_meta], dtype=np.int64)
            want_unames = np.array([u.user_name for u in users])
            if (
                np.array_equal(d["track_ids"], want_tids)
                and np.array_equal(d["user_names"], want_unames)
            ):
                cached_na = {k: np.array(d[k]) for k in d.files}
                log.info("reusing verified non_audio_cache.npz (EASE^R, SASRec, LB CF, Deezer)")

    if cached_na is not None:
        best_l2 = float(cached_na["easer_tuned_l2"])
        l2_grid_res = json.loads(str(cached_na["easer_l2_grid_json"]))
        easer_temp_scores = cached_na["ease_r_t"]
        easer_cold_scores = cached_na["ease_r_c"]
        sasrec_temp_scores = cached_na["sasrec_t"]
        sasrec_cold_scores = cached_na["sasrec_c"]
        sasrec_temp = None
        cached_sasrec_sess = cached_na["sasrec_sess"]
    else:
        # 3a. Tune EASE^R L2 strictly on internal pre-cutoff 85/15 validation split
        X_int_tr = np.zeros((U, N), dtype=np.float32)
        int_val_tgts: list[set[int]] = []
        int_tr_seen: list[set[int]] = []
        for ui in range(U):
            sub_sp = make_temporal_split(t_splits[ui].train_events, train_frac=0.85)
            int_tr_seen.append(sub_sp.train_tracks)
            int_val_tgts.append(sub_sp.new_test_tracks)
            for _, idx in sub_sp.train_events:
                X_int_tr[ui, idx] += 1.0
        X_int_tr = np.log1p(X_int_tr)
        best_l2, l2_grid_res = tune_easer_l2(X_int_tr, int_val_tgts, int_tr_seen)
        log.info("EASE^R tuned L2=%.1f (val grid=%s)", best_l2, l2_grid_res)

        easer_temp = EASERModel(l2_reg=best_l2).fit(X_temp)
        easer_temp_scores = easer_temp.predict_all(X_temp)
        easer_cold = EASERModel(l2_reg=best_l2).fit(X_cold)
        easer_cold_scores = easer_cold.predict_all(X_cold)

        # 3b. Train SASRec strictly on temporal train sequences and cold-artist train sequences
        log.info("training SASRec (temporal & cold-artist)...")
        seq_temp = [[idx for _, idx in sp.train_events] for sp in t_splits]
        sasrec_temp = train_sasrec(seq_temp, N, epochs=12, seed=seed)
        sasrec_temp_scores = sasrec_temp.score_prefixes(seq_temp)

        seq_cold = [[idx for _, idx in sp.train_events] for sp in c_splits]
        sasrec_cold = train_sasrec(seq_cold, N, epochs=12, seed=seed + 1)
        sasrec_cold_scores = sasrec_cold.score_prefixes(seq_cold)
        cached_sasrec_sess = None

    # 3c. Train Global SigLIP CF-to-Audio Projector + ACARec (separate temporal vs cold_artist!)
    log.info("training Global SigLIP CF-to-Audio Projector (temporal & cold-artist, device=%s)...", dev)
    pairs_t, w_t = build_cooccurrence_pairs(X_temp, track_artist_id, min_cooccur=2, seed=seed)
    _, cf_emb_temp = train_bench_cf_projector(
        data["omar"], data["mulan"], data["omar_stems"], data["stem_active"], data["dynamics"],
        pairs_t, w_t, track_artist_id, epochs=10, device=dev, seed=seed,
    )
    ac_emb_temp, ac_msk_temp = build_acarec_embeddings(cf_emb_temp, track_artist_id)

    pairs_c, w_c = build_cooccurrence_pairs(X_cold, track_artist_id, min_cooccur=2, seed=seed + 1)
    _, cf_emb_cold = train_bench_cf_projector(
        data["omar"], data["mulan"], data["omar_stems"], data["stem_active"], data["dynamics"],
        pairs_c, w_c, track_artist_id, epochs=10, device=dev, seed=seed + 1,
    )
    ac_emb_cold, ac_msk_cold = build_acarec_embeddings(cf_emb_cold, track_artist_id)

    cat_cf_temp = PrecomputedCatalogTensors(
        data["omar_temporal"], data["mulan"], data["omar_stems"], data["stem_active"],
        data["dynamics"], data["dynamicity"], cf_emb=cf_emb_temp, ac_emb=ac_emb_temp, ac_mask=ac_msk_temp, seed=seed,
    )
    cat_cf_cold = PrecomputedCatalogTensors(
        data["omar_temporal"], data["mulan"], data["omar_stems"], data["stem_active"],
        data["dynamics"], data["dynamicity"], cf_emb=cf_emb_cold, ac_emb=ac_emb_cold, ac_mask=ac_msk_cold, seed=seed,
    )
    if is_gpu:
        log.info("pinning catalog fp16 tensors to GPU VRAM (~2.0 GB)...")
        cat_base.to_device(dev)
        # Share the exact same GPU audio buffers across cat_cf_temp and cat_cf_cold (saves 4 GB VRAM!)
        for cat_cf in (cat_cf_temp, cat_cf_cold):
            cat_cf.device = dev
            cat_cf._om_mu_t = cat_base._om_mu_t
            cat_cf._om_sd_t = cat_base._om_sd_t
            cat_cf._mu_mu_t = cat_base._mu_mu_t
            cat_cf._mu_sd_t = cat_base._mu_sd_t
            cat_cf._st_mu_t = cat_base._st_mu_t
            cat_cf._st_sd_t = cat_base._st_sd_t
            cat_cf._ot_dev = cat_base._ot_dev
            cat_cf._mu_dev = cat_base._mu_dev
            cat_cf._st_dev = cat_base._st_dev
            cat_cf._act_dev = cat_base._act_dev
            cat_cf._dn_dev = cat_base._dn_dev
            cat_cf._rdn_dev = cat_base._rdn_dev
            cat_cf._dy_dev = cat_base._dy_dev
            cat_cf._cf_dev = torch.from_numpy(cat_cf.cf_emb).to(dev)
            cat_cf._ac_dev = torch.from_numpy(cat_cf.ac_emb).to(dev)
            cat_cf._acm_dev = torch.from_numpy(cat_cf.ac_mask).to(dev)
            cat_cf._gpu_loaded = True

    # 4. Collect full score matrices `(U, N)` for every model on Temporal and Cold-Artist regimes
    temporal_scores: dict[str, np.ndarray] = {}
    cold_scores: dict[str, np.ndarray] = {}
    rerank_models: set[str] = set()

    # Popularity
    temporal_scores["popularity"] = np.broadcast_to(pop_score[None, :], (U, N)).copy()
    cold_pop = (X_cold > 0).sum(axis=0).astype(np.float32) + 0.01 * X_cold.sum(axis=0)
    cold_scores["popularity"] = np.broadcast_to(cold_pop[None, :], (U, N)).copy()

    # EASE^R & SASRec
    temporal_scores["ease_r"] = easer_temp_scores
    cold_scores["ease_r"] = easer_cold_scores
    temporal_scores["sasrec"] = sasrec_temp_scores
    cold_scores["sasrec"] = sasrec_cold_scores

    # Frozen OMAR-RQ kNN, Frozen MuQ-MuLan kNN, Live LB Labs CF API, Live Deezer Radio/Related API
    log.info("scoring frozen OMAR-RQ, MuQ-MuLan, Live ListenBrainz CF API, and Live Deezer API...")
    for nm in ("frozen_omar_rq", "frozen_muq_mulan"):
        temporal_scores[nm] = np.zeros((U, N), dtype=np.float32)
        cold_scores[nm] = np.zeros((U, N), dtype=np.float32)

    if cached_na is not None and "lb_t" in cached_na and "dz_t" in cached_na:
        temporal_scores["listenbrainz_cf_api"] = cached_na["lb_t"]
        cold_scores["listenbrainz_cf_api"] = cached_na["lb_c"]
        temporal_scores["deezer_radio_api"] = cached_na["dz_t"]
        cold_scores["deezer_radio_api"] = cached_na["dz_c"]
        need_api_map = False
    else:
        for nm in ("listenbrainz_cf_api", "deezer_radio_api"):
            temporal_scores[nm] = np.zeros((U, N), dtype=np.float32)
            cold_scores[nm] = np.zeros((U, N), dtype=np.float32)
        need_api_map = True

    lb_art = data["lb_art_cache"]
    lb_rec = data["lb_rec_cache"]
    dz_cache = data["dz_cache"]

    for ui in range(U):
        # Temporal train weights
        wt_t: dict[int, float] = {}
        for _, idx in t_splits[ui].train_events:
            wt_t[idx] = wt_t.get(idx, 0.0) + 1.0
        wt_t = {k: math.log1p(v) for k, v in wt_t.items()}

        temporal_scores["frozen_omar_rq"][ui] = score_frozen_knn(cat_base.omar_vec, wt_t)
        temporal_scores["frozen_muq_mulan"][ui] = score_frozen_knn(cat_base.mulan_vec, wt_t)

        if need_api_map:
            for ti, sc in map_lb_cf_scores(wt_t, cat_meta, lb_art, lb_rec).items():
                temporal_scores["listenbrainz_cf_api"][ui, ti] = sc
            for ti, sc in map_deezer_scores(wt_t, cat_meta, dz_cache).items():
                temporal_scores["deezer_radio_api"][ui, ti] = sc

        # Cold-artist train weights (strictly seen artists ONLY!)
        wt_c: dict[int, float] = {}
        for _, idx in c_splits[ui].train_events:
            wt_c[idx] = wt_c.get(idx, 0.0) + 1.0
        wt_c = {k: math.log1p(v) for k, v in wt_c.items()}

        cold_scores["frozen_omar_rq"][ui] = score_frozen_knn(cat_base.omar_vec, wt_c)
        cold_scores["frozen_muq_mulan"][ui] = score_frozen_knn(cat_base.mulan_vec, wt_c)

        if need_api_map:
            for ti, sc in map_lb_cf_scores(wt_c, cat_meta, lb_art, lb_rec).items():
                cold_scores["listenbrainz_cf_api"][ui, ti] = sc
            for ti, sc in map_deezer_scores(wt_c, cat_meta, dz_cache).items():
                cold_scores["deezer_radio_api"][ui, ti] = sc

    # 5. Train & score eigenrhythm Phase 5 + Step-3 Ablations across all 200+ users!
    eigen_configs = [
        BenchEigenConfig(
            name="eigenrhythm_p5",
            use_dynamicity=False, use_cf_distill=False, use_acarec=False,
            artist_cap=False, calibrated_rerank=False, n_members=n_members, epochs=epochs, seed=seed,
        ),
        BenchEigenConfig(
            name="eigenrhythm_+dynamicity",
            use_dynamicity=True, use_cf_distill=False, use_acarec=False,
            artist_cap=False, calibrated_rerank=False, n_members=n_members, epochs=epochs, seed=seed,
        ),
        BenchEigenConfig(
            name="eigenrhythm_+cf_distill",
            use_dynamicity=False, use_cf_distill=True, use_acarec=True,
            artist_cap=False, calibrated_rerank=False, n_members=n_members, epochs=epochs, seed=seed,
        ),
        BenchEigenConfig(
            name="eigenrhythm_+artist_cap_cal",
            use_dynamicity=False, use_cf_distill=False, use_acarec=False,
            artist_cap=True, calibrated_rerank=True, n_members=n_members, epochs=epochs, seed=seed,
        ),
        BenchEigenConfig(
            name="eigenrhythm_p6_full",
            use_dynamicity=True, use_cf_distill=True, use_acarec=True,
            artist_cap=True, calibrated_rerank=True, n_members=n_members, epochs=epochs, seed=seed,
        ),
    ]

    # Store taste embeddings from eigenrhythm_p5 and eigenrhythm_p6_full for session_next_cross_artist!
    user_taste_embs_p5: list[np.ndarray | None] = [None] * U
    user_taste_embs_p6: list[np.ndarray | None] = [None] * U

    # Use thread-level parallelism with controlled PyTorch intra-op threads
    prev_threads = torch.get_num_threads()
    workers = max(1, min(eigen_workers, (os.cpu_count() or 8) // 2))
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // workers))
    vcache_dir = bench_dir / "variant_cache"
    vcache_dir.mkdir(parents=True, exist_ok=True)
    cold_masks = [sp.held_out_artists for sp in c_splits]

    for ecfg in eigen_configs:
        t_v = time.time()
        want_emb = ecfg.name in ("eigenrhythm_p5", "eigenrhythm_p6_full")
        ck_p = vcache_dir / f"{ecfg.name}.npz"
        if ck_p.exists() and not want_emb:
            with np.load(ck_p) as d:
                if d["sc_t"].shape == (U, N) and d["sc_c"].shape == (U, N):
                    temporal_scores[ecfg.name] = np.array(d["sc_t"])
                    cold_scores[ecfg.name] = np.array(d["sc_c"])
                    if ecfg.calibrated_rerank:
                        rerank_models.add(ecfg.name)
                    log.info("loaded cached scores for %s", ecfg.name)
                    continue

        log.info("training %s across %d users (temporal + cold_unseen_artist, workers=%d)...", ecfg.name, U, workers)
        cat_t = cat_cf_temp if ecfg.use_cf_distill else cat_base
        cat_c = cat_cf_cold if ecfg.use_cf_distill else cat_base

        def _train_t(ui: int):
            return train_user_eigenrhythm_members(
                cat_t, t_splits[ui].train_events, track_artist_id, ecfg,
                mask_acarec_artists=None, user_seed_offset=ui, device=dev,
            )

        def _train_c(ui: int):
            # STRICT ZERO-LEAKAGE: on cold_unseen_artist, mask ACARec completely for user's held-out artists!
            return train_user_eigenrhythm_members(
                cat_c, c_splits[ui].train_events, track_artist_id, ecfg,
                mask_acarec_artists=c_splits[ui].held_out_artists, user_seed_offset=ui + 10000, device=dev,
            )

        if is_gpu:
            trained_t = []
            for ui in range(U):
                trained_t.append(_train_t(ui))
                if (ui + 1) % 32 == 0 or (ui + 1) == U:
                    log.info("  %s temporal trained %d/%d (%.1fs)", ecfg.name, ui + 1, U, time.time() - t_v)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                trained_t = list(ex.map(_train_t, range(U)))
        log.info("  %s temporal trained in %.1fs; streaming score pass...", ecfg.name, time.time() - t_v)
        sc_t, embs_t = score_users_streaming(
            cat_t, trained_t, track_artist_id, ecfg,
            mask_acarec_per_user=None, return_embs=want_emb, chunk_size=1024 if is_gpu else 512,
            workers=workers, device=dev,
        )
        del trained_t

        t_c0 = time.time()
        if is_gpu:
            trained_c = []
            for ui in range(U):
                trained_c.append(_train_c(ui))
                if (ui + 1) % 32 == 0 or (ui + 1) == U:
                    log.info("  %s cold_artist trained %d/%d (%.1fs)", ecfg.name, ui + 1, U, time.time() - t_c0)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                trained_c = list(ex.map(_train_c, range(U)))
        log.info("  %s cold_artist trained in %.1fs; streaming score pass...", ecfg.name, time.time() - t_c0)
        sc_c, _ = score_users_streaming(
            cat_c, trained_c, track_artist_id, ecfg,
            mask_acarec_per_user=cold_masks, return_embs=False, chunk_size=1024 if is_gpu else 512,
            workers=workers, device=dev,
        )
        del trained_c

        if ecfg.name == "eigenrhythm_p5":
            user_taste_embs_p5 = embs_t
        elif ecfg.name == "eigenrhythm_p6_full":
            user_taste_embs_p6 = embs_t

        np.savez(ck_p, sc_t=sc_t, sc_c=sc_c)
        temporal_scores[ecfg.name] = sc_t
        cold_scores[ecfg.name] = sc_c
        if ecfg.calibrated_rerank:
            rerank_models.add(ecfg.name)
        log.info("  %s complete in %.1fs", ecfg.name, time.time() - t_v)

    torch.set_num_threads(prev_threads)

    # 6. Evaluate Regimes 1, 2, 3, and 5 across all models (with 95% user-level bootstrap CIs + per-genre slices)
    model_order = [
        "popularity",
        "ease_r",
        "sasrec",
        "frozen_omar_rq",
        "frozen_muq_mulan",
        "listenbrainz_cf_api",
        "deezer_radio_api",
        "eigenrhythm_p5",
        "eigenrhythm_+dynamicity",
        "eigenrhythm_+cf_distill",
        "eigenrhythm_+artist_cap_cal",
        "eigenrhythm_p6_full",
    ]
    genres = sorted({u.genre_bucket for u in users})

    results_by_model: dict[str, dict] = {}
    per_genre_results: dict[str, dict[str, dict]] = {g: {} for g in genres}

    for mname in model_order:
        sc_t_mat = temporal_scores[mname]
        sc_c_mat = cold_scores[mname]
        do_rerank = mname in rerank_models

        m_overall: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "mrr": []}
        m_new: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "mrr": []}
        m_cold: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "roc_auc": []}
        m_lt_div: dict[str, list[float]] = {
            "long_tail_ndcg@20": [],
            "novelty@20": [],
            "ild@20": [],
            "unique_artists@20": [],
            "calibration_kl@20": [],
        }
        g_track: dict[str, dict[str, list[float]]] = {
            g: {"overall_ndcg@20": [], "new_ndcg@20": [], "cold_ndcg@20": [], "cold_auc": [], "lt_ndcg@20": []}
            for g in genres
        }

        for ui, u in enumerate(users):
            g = u.genre_bucket
            tsp = t_splits[ui]
            csp = c_splits[ui]
            sc_t = sc_t_mat[ui]
            sc_c = sc_c_mat[ui]

            # Regime 1: overall_chrono (full shared catalog)
            if tsp.overall_test_tracks:
                if do_rerank:
                    top_ov = rerank_calibrated_mmr(
                        sc_t, all_indices, track_artist_id, cluster_ids, user_cluster_dists[ui], neutral_emb, top_k=50
                    )
                else:
                    top_ov = rank_subset(sc_t, all_indices, top_k=100)
                rm = rank_metrics_from_top(top_ov, tsp.overall_test_tracks)
                m_overall["ndcg@20"].append(rm["ndcg"])
                m_overall["recall@50"].append(rm["recall"])
                m_overall["mrr"].append(rm["mrr"])
                g_track[g]["overall_ndcg@20"].append(rm["ndcg"])

            # Regime 2: chrono_new (strictly tracks never played before cutoff)
            unheard_mask = np.ones(N, dtype=bool)
            if tsp.train_tracks:
                unheard_mask[list(tsp.train_tracks)] = False
            unheard_idx = np.where(unheard_mask)[0]

            if do_rerank:
                top_new = rerank_calibrated_mmr(
                    sc_t, unheard_idx, track_artist_id, cluster_ids, user_cluster_dists[ui], neutral_emb, top_k=50
                )
            else:
                top_new = rank_subset(sc_t, unheard_idx, top_k=100)

            if tsp.new_test_tracks:
                rm_n = rank_metrics_from_top(top_new, tsp.new_test_tracks)
                m_new["ndcg@20"].append(rm_n["ndcg"])
                m_new["recall@50"].append(rm_n["recall"])
                m_new["mrr"].append(rm_n["mrr"])
                g_track[g]["new_ndcg@20"].append(rm_n["ndcg"])

                # Regime 5a: Long-Tail NDCG@20 (bottom 50% global train popularity in chrono_new)
                lt_targets = {ti for ti in tsp.new_test_tracks if long_tail_mask[ti]}
                if lt_targets:
                    lt_unheard = unheard_idx[long_tail_mask[unheard_idx]]
                    if do_rerank:
                        top_lt = rerank_calibrated_mmr(
                            sc_t, lt_unheard, track_artist_id, cluster_ids, user_cluster_dists[ui], neutral_emb, top_k=50
                        )
                    else:
                        top_lt = rank_subset(sc_t, lt_unheard, top_k=50)
                    rm_lt = rank_metrics_from_top(top_lt, lt_targets)
                    m_lt_div["long_tail_ndcg@20"].append(rm_lt["ndcg"])
                    g_track[g]["lt_ndcg@20"].append(rm_lt["ndcg"])

            # Regime 5b: Novelty, ILD, Unique Artists@20, Calibration KL on chrono_new top-20
            dc = diversity_and_calibration_metrics(
                top_new[:20],
                track_artist_id,
                neutral_emb,
                train_user_pop,
                U,
                cluster_ids,
                user_cluster_dists[ui],
            )
            m_lt_div["novelty@20"].append(dc["novelty"])
            m_lt_div["ild@20"].append(dc["ild"])
            m_lt_div["unique_artists@20"].append(dc["unique_artists"])
            m_lt_div["calibration_kl@20"].append(dc["calibration_kl"])

            # Regime 3: cold_unseen_artist (candidate pool = all tracks NOT by user's seen training artists!)
            if csp.test_tracks:
                unseen_art_mask = np.array([int(a) not in csp.seen_artists for a in track_artist_id], dtype=bool)
                cand_c = np.where(unseen_art_mask)[0]
                if do_rerank:
                    # Compute user cluster dist strictly from cold-artist training events
                    p_c = np.zeros(K_CLUSTERS, dtype=np.float64)
                    for _, idx in csp.train_events:
                        p_c[int(cluster_ids[idx])] += 1.0
                    p_c /= max(p_c.sum(), 1.0)
                    top_c = rerank_calibrated_mmr(
                        sc_c, cand_c, track_artist_id, cluster_ids, p_c, neutral_emb, top_k=50
                    )
                else:
                    top_c = rank_subset(sc_c, cand_c, top_k=100)
                rm_c = rank_metrics_from_top(top_c, csp.test_tracks)
                pos_mask_c = np.array([int(idx) in csp.test_tracks for idx in cand_c], dtype=bool)
                auc_c = fast_roc_auc(sc_c[cand_c], pos_mask_c)
                m_cold["ndcg@20"].append(rm_c["ndcg"])
                m_cold["recall@50"].append(rm_c["recall"])
                m_cold["roc_auc"].append(auc_c)
                g_track[g]["cold_ndcg@20"].append(rm_c["ndcg"])
                g_track[g]["cold_auc"].append(auc_c)

        results_by_model[mname] = {
            "overall_chrono": {k: bootstrap_ci(v) for k, v in m_overall.items()},
            "chrono_new": {k: bootstrap_ci(v) for k, v in m_new.items()},
            "cold_unseen_artist": {k: bootstrap_ci(v) for k, v in m_cold.items()},
            "long_tail_and_diversity": {k: bootstrap_ci(v) for k, v in m_lt_div.items()},
        }
        for g in genres:
            per_genre_results[g][mname] = {k: bootstrap_ci(v) for k, v in g_track[g].items()}

    # 7. Regime 4: session_next_cross_artist (Hit@20, MRR)
    log.info("evaluating Regime 4 (session_next_cross_artist)...")
    session_models = [
        "popularity",
        "ease_r",
        "sasrec",
        "frozen_omar_rq_session",
        "frozen_muq_mulan_session",
        "eigenrhythm_p5_static",
        "eigenrhythm_p5_exp_centroid",
        "eigenrhythm_p6_exp_centroid",
    ]
    sess_user_hits: dict[str, list[float]] = {m: [] for m in session_models}
    sess_user_mrrs: dict[str, list[float]] = {m: [] for m in session_models}

    # Flatten all session prefixes for fast batched SASRec inference
    flat_prefixes: list[list[int]] = []
    flat_map: list[tuple[int, int]] = []
    for ui, cases in enumerate(sess_cases):
        for ci, case in enumerate(cases):
            flat_prefixes.append([idx for _, idx in case.prefix_events])
            flat_map.append((ui, ci))
    if cached_sasrec_sess is not None and cached_sasrec_sess.shape[0] == len(flat_prefixes):
        sasrec_sess_logits = cached_sasrec_sess
    else:
        assert sasrec_temp is not None
        sasrec_sess_logits = sasrec_temp.score_prefixes(flat_prefixes) if flat_prefixes else np.zeros((0, N), dtype=np.float32)
    sas_lookup: dict[tuple[int, int], np.ndarray] = {
        flat_map[i]: sasrec_sess_logits[i] for i in range(len(flat_map))
    }

    for ui, cases in enumerate(sess_cases):
        if not cases:
            continue
        u_hits = {m: [] for m in session_models}
        u_mrrs = {m: [] for m in session_models}
        p5_stat = temporal_scores["eigenrhythm_p5"][ui]
        p6_stat = temporal_scores["eigenrhythm_p6_full"][ui]
        p5_emb = user_taste_embs_p5[ui] if user_taste_embs_p5[ui] is not None else neutral_emb
        p6_emb = user_taste_embs_p6[ui] if user_taste_embs_p6[ui] is not None else neutral_emb

        for ci, case in enumerate(cases):
            # Strictly exclude immediately preceding artist from candidate universe
            same_prev_art = track_artist_id == case.prev_artist_id
            tgt = case.target_idx

            cand_scores: dict[str, np.ndarray] = {
                "popularity": pop_score,
                "ease_r": easer_temp_scores[ui],
                "sasrec": sas_lookup[(ui, ci)],
                "frozen_omar_rq_session": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, cat_base.omar_vec, temporal_scores["frozen_omar_rq"][ui], blend_alpha=0.55
                ),
                "frozen_muq_mulan_session": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, cat_base.mulan_vec, temporal_scores["frozen_muq_mulan"][ui], blend_alpha=0.55
                ),
                "eigenrhythm_p5_static": p5_stat,
                "eigenrhythm_p5_exp_centroid": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, p5_emb, p5_stat, blend_alpha=0.50
                ),
                "eigenrhythm_p6_exp_centroid": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, p6_emb, p6_stat, blend_alpha=0.50
                ),
            }
            for m, sc in cand_scores.items():
                tgt_sc = float(sc[tgt])
                # Strict rank among different-artist tracks
                better = int(((sc > tgt_sc) & (~same_prev_art)).sum())
                rank = better + 1
                u_hits[m].append(1.0 if rank <= 20 else 0.0)
                u_mrrs[m].append(1.0 / rank)

        for m in session_models:
            sess_user_hits[m].append(float(np.mean(u_hits[m])))
            sess_user_mrrs[m].append(float(np.mean(u_mrrs[m])))

    session_results = {
        m: {
            "hit@20": bootstrap_ci(sess_user_hits[m]),
            "mrr": bootstrap_ci(sess_user_mrrs[m]),
        }
        for m in session_models
    }

    # Summarize corpus & runtime metadata
    genre_counts = {g: sum(1 for u in users if u.genre_bucket == g) for g in genres}
    total_listens = sum(len(u.listens) for u in users)
    out = {
        "meta": {
            "n_users": U,
            "n_catalog_tracks": N,
            "n_catalog_artists": int(track_artist_id.max() + 1),
            "total_matched_listens": total_listens,
            "genre_counts": genre_counts,
            "n_long_tail_tracks": int(len(long_tail_indices)),
            "n_session_users": sum(1 for sc in sess_cases if sc),
            "n_session_cases": len(flat_prefixes),
            "easer_tuned_l2": best_l2,
            "easer_l2_grid": l2_grid_res,
            "cf_pairs_temporal": int(len(pairs_t)),
            "cf_pairs_cold": int(len(pairs_c)),
            "eigen_n_members": n_members,
            "eigen_epochs": epochs,
            "wall_seconds": round(time.time() - t_start, 1),
        },
        "models": results_by_model,
        "session_next_cross_artist": session_results,
        "per_genre": per_genre_results,
    }
    res_p = bench_dir / "results.json"
    res_p.write_text(json.dumps(out, indent=2))
    log.info("Phase 6 benchmark complete in %.1fs -> %s", out["meta"]["wall_seconds"], res_p)
    return out


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 6 multi-user benchmark evaluation suite")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--n-members", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--non-audio-only", action="store_true", help="Run & cache only non-audio baselines")
    args = ap.parse_args()
    if args.non_audio_only:
        run_non_audio_baselines(Path(args.dir))
    else:
        run_full_benchmark(
            Path(args.dir),
            n_members=args.n_members,
            epochs=args.epochs,
            eigen_workers=args.workers,
            device=args.device,
        )


if __name__ == "__main__":
    main()
