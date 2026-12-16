"""Stage 3: Full 1,000-User Underground Benchmark & 250-User Commercial API Showdown.

Evaluates on all 1,000 held-out underground ListenBrainz users (strict 80/20 unseen-artist split
+ strict 0-play track holdout Regime 6 + strict 5-fold 0-play-artist audit) plus live commercial
streaming APIs (`Deezer Radio`, `YTM Radio`, `Tidal v2`) on a stratified 250-user subset:

Models:
  - `popularity_ext_lb`       (external LB playcount baseline, 0/1,000 benchmark users)
  - `ease_r_ext_lb`           (external LB EASE^R only, 0/1,000 benchmark users)
  - `hybrid_audio_ease_r`     (50/50 Hybrid Audio + External EASE^R)
  - `pure_audio_1track`       (MuLan + CLAP2-L + MERT-v1-330M + OMAR-RQ, ZERO CF anywhere)
  - `pure_audio_+art_coh`     (Pure Audio + LOO artist coherence, ZERO CF anywhere)
  - `eigenrhythm_1track_rr`   (EigenRhythm p6f+CLAP2-L 1-track + ListNetRerankerMLP)
  - `eigenrhythm_flagship_cap2` (EigenRhythm p6f+CLAP2-L Flagship +art_coh + RR, cap=2)
  - `eigenrhythm_maxdiv_cap1` (EigenRhythm p6f+CLAP2-L Max-Div +art_coh + RR, cap=1)
  - `eigenrhythm_peak_capNone`(EigenRhythm p6f+CLAP2-L Peak +art_coh + RR, cap=None)
  - `deezer_radio_api`, `ytm_radio_api`, `tidal_v2_api` (250-user stratified subset)

Strictly CPU (`torch.set_num_threads(8)`), strictly read-only on `corpus.sqlite` and `data/bench_p6/`.
Writes `results_underground_1k.json` and `ug1k_cf_embeddings.npz`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.eval_p6b import rank_subset_tiebreak
from eigenrhythm.bench.eval_suite import (
    UserData,
    bootstrap_ci,
    fast_roc_auc,
    make_cold_artist_split,
    make_temporal_split,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    compute_external_rdlae_fease_matrix,
    fit_external_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    _pack_events,
    compute_top_k_diversity,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k,
)
from eigenrhythm.bench.frontier_apis import make_zero_play_holdout
from eigenrhythm.bench.frontier_models import pca_whiten_embeddings
from eigenrhythm.bench.phase6e import _build_internal_val_split
from eigenrhythm.bench.phase6f_probes import (
    _pca_whiten_drop_pc1,
    build_clap2_extra_rerank_features,
    whiten_clap2_views,
)
from eigenrhythm.bench.underground_1k import DEFAULT_BENCH_DIR, MACRO_GENRES
from eigenrhythm.bench.underground_1k.commercial_apis import score_and_audit_commercial_apis
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.reranker_v1 import (
    SINGLE_TRACK_FEATURE_COUNT,
    build_top_k_rerank_features,
    fast_ridge_weights_for_view,
    predict_listnet_reranker,
    splice_top_k_scores,
    train_listnet_mlp_reranker,
)
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    build_temporal_stats_embedding,
    train_attentive_stats_cf_projector,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Extended Metrics (PR-AUC, Hit@5/10/20, Recall@20/50/100, Coverage@20, Gini@20, Genre KL@20)
# ---------------------------------------------------------------------------


def fast_pr_auc(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """Tie-grouped exact Average Precision (PR-AUC) matching `sklearn.metrics.average_precision_score`."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.size > 0 and not np.all(np.isfinite(sc)):
        raise ValueError("fast_pr_auc received non-finite scores (NaN/Inf)")
    n_pos = int(pos_mask.sum())
    if n_pos == 0 or len(sc) == 0:
        return 0.0
    pm = np.asarray(pos_mask, dtype=np.int64)
    order = np.argsort(-sc, kind="mergesort")
    sc_s = sc[order]
    y_s = pm[order]
    cum_tp = np.cumsum(y_s, dtype=np.float64)
    # Distinct descending score thresholds (exact tie-group endpoints)
    distinct = np.flatnonzero(np.diff(sc_s) != 0)
    ends = np.append(distinct, len(sc_s) - 1)
    tp = cum_tp[ends]
    cnt = (ends + 1).astype(np.float64)
    prev_tp = np.concatenate(([0.0], tp[:-1]))
    d_tp = tp - prev_tp
    return float(np.sum((d_tp / float(n_pos)) * (tp / cnt)))


def _fit_inductive_pca_whiten(
    X_all: np.ndarray,
    fit_mask: np.ndarray,
    *,
    eps_ratio: float,
    power: float,
) -> np.ndarray:
    """Fit PCA whitening strictly on `fit_mask` tracks and transform all tracks (0 transductive leakage)."""
    Xf = np.asarray(X_all, dtype=np.float64)
    X_fit = Xf[fit_mask]
    mu = X_fit.mean(axis=0, keepdims=True)
    Xc_fit = X_fit - mu
    cov = (Xc_fit.T @ Xc_fit) / float(max(len(X_fit) - 1, 1))
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    eps = float(eps_ratio) * float(eigvals.max() + 1e-12)
    scale = np.power(eigvals + eps, -float(power))
    W = (eigvecs * scale[None, :]) @ eigvecs.T
    out = (Xf - mu) @ W
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
    return out.astype(np.float32)


def _compute_inductive_csls(
    E_all: np.ndarray,
    fit_mask: np.ndarray,
    k_nn: int = 20,
) -> np.ndarray:
    """Compute CSLS hubness strictly against `fit_mask` reference tracks (0 held-out coupling)."""
    ref = E_all[fit_mask]
    k_eff = min(int(k_nn), max(1, len(ref) - 1))
    r_out = np.zeros(len(E_all), dtype=np.float32)
    for i0 in range(0, len(E_all), 2048):
        i1 = min(len(E_all), i0 + 2048)
        sim = E_all[i0:i1] @ ref.T
        sim = np.where(sim > 0.9999, -1e9, sim)
        topk = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
        r_out[i0:i1] = topk.mean(axis=1)
    return r_out


def combine_track_and_artist_coherence(
    track_scores: np.ndarray,
    art_scores: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    beta: float,
    tau: float = 2.0,
) -> np.ndarray:
    """Combine track & LOO artist-coherence scores with `n_other / (n_other + tau)` shrinkage.

    1-track artists (`n_other == 0`) receive strictly zero artist-coherence shift (no artificial
    `-mean/std` penalty), while multi-track artists are z-scored strictly within the multi-track
    pool and shrunk by `n_other / (n_other + tau)`.
    """
    tz = zscore_rows(track_scores)
    if float(beta) <= 0.0:
        return tz.astype(np.float32)
    _, inv, cnts = np.unique(track_artist_id, return_inverse=True, return_counts=True)
    n_other = (cnts[inv] - 1).astype(np.float32)
    has_sib = n_other > 0
    shrink = (n_other / (n_other + float(tau))).astype(np.float32)
    az = np.zeros_like(art_scores, dtype=np.float32)
    if np.any(has_sib):
        sub = np.asarray(art_scores[:, has_sib], dtype=np.float32)
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, keepdims=True) + 1e-6
        az[:, has_sib] = (sub - mu) / sd
    return (tz + float(beta) * (az * shrink[None, :])).astype(np.float32)


def tune_beta_shrunk_internal(
    tr_val_scores: np.ndarray,
    ar_val_scores: np.ndarray,
    track_artist_id: np.ndarray,
    val_targets: list[set[int]],
    val_seen: list[set[int]],
    *,
    beta_grid: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55),
    tau: float = 2.0,
) -> tuple[float, dict[float, float]]:
    """Tune shrunk LOO artist-coherence `beta` strictly on pre-cutoff internal validation."""
    U, N = tr_val_scores.shape
    best_b = 0.0
    best_ndcg = -1.0
    scores_by_b: dict[float, float] = {}
    for b in beta_grid:
        comb = combine_track_and_artist_coherence(tr_val_scores, ar_val_scores, track_artist_id, beta=b, tau=tau)
        nds = []
        for ui in range(U):
            tgts = val_targets[ui]
            if not tgts:
                continue
            uh = np.ones(N, dtype=bool)
            if val_seen[ui]:
                uh[list(val_seen[ui])] = False
            top = fast_rank_subset(comb[ui], np.where(uh)[0], top_k=20)
            nds.append(extended_rank_metrics(top, tgts)["ndcg@20"])
        val_m = float(np.mean(nds)) if nds else 0.0
        scores_by_b[float(b)] = round(val_m, 5)
        if val_m > best_ndcg:
            best_ndcg = val_m
            best_b = float(b)
    return best_b, scores_by_b


def extended_rank_metrics(ranked: np.ndarray, targets: set[int]) -> dict[str, float]:
    """Compute NDCG@20, MRR, Hit@5/10/20, Recall@20/50/100 from top-100 ranked catalog indices."""
    if not targets or len(ranked) == 0:
        return {
            "ndcg@20": 0.0, "mrr": 0.0,
            "hit@5": 0.0, "hit@10": 0.0, "hit@20": 0.0,
            "recall@20": 0.0, "recall@50": 0.0, "recall@100": 0.0,
        }
    dcg = 0.0
    for r, idx in enumerate(ranked[:20]):
        if int(idx) in targets:
            dcg += 1.0 / math.log2(r + 2.0)
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(min(20, len(targets))))
    ndcg20 = dcg / max(idcg, 1e-8)

    mrr = 0.0
    for r, idx in enumerate(ranked):
        if int(idx) in targets:
            mrr = 1.0 / (r + 1.0)
            break

    n_t = float(len(targets))
    h5 = 1.0 if any(int(x) in targets for x in ranked[:5]) else 0.0
    h10 = 1.0 if any(int(x) in targets for x in ranked[:10]) else 0.0
    h20 = 1.0 if any(int(x) in targets for x in ranked[:20]) else 0.0
    r20 = sum(1 for x in ranked[:20] if int(x) in targets) / n_t
    r50 = sum(1 for x in ranked[:50] if int(x) in targets) / n_t
    r100 = sum(1 for x in ranked[:100] if int(x) in targets) / n_t
    return {
        "ndcg@20": float(ndcg20),
        "mrr": float(mrr),
        "hit@5": float(h5),
        "hit@10": float(h10),
        "hit@20": float(h20),
        "recall@20": float(r20),
        "recall@50": float(r50),
        "recall@100": float(r100),
    }


def compute_gini(counts: np.ndarray) -> float:
    """Compute Gini index in [0, 1] over non-negative exposure counts (lower = fairer long-tail)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(x)
    tot = float(x.sum())
    if n == 0 or tot <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x)) / (n * tot) - (n + 1.0) / n)


def genre_calibration_kl(
    top20: np.ndarray,
    track_genre_id: np.ndarray,
    user_genre_dist: np.ndarray,
    n_genres: int,
    alpha: float = 0.01,
) -> float:
    """KL(p_user || q_rec_smoothed) over the 6 macro-genres (lower = better genre calibration)."""
    q = np.zeros(n_genres, dtype=np.float64)
    if len(top20) > 0:
        for gi in track_genre_id[top20]:
            q[int(gi)] += 1.0
        q /= float(len(top20))
    q_s = (1.0 - alpha) * q + alpha * user_genre_dist
    mask = user_genre_dist > 1e-12
    return float(np.sum(user_genre_dist[mask] * np.log(user_genre_dist[mask] / np.maximum(q_s[mask], 1e-12))))


def compute_novelty_at_k(top_k: np.ndarray, train_user_pop: np.ndarray, n_users: int) -> float:
    """Mean self-information `-log2(pop / n_users)` of top-K recommended items."""
    if len(top_k) == 0:
        return 0.0
    p = np.maximum(train_user_pop[top_k].astype(np.float64), 0.5) / float(max(n_users, 1))
    return float(np.mean(-np.log2(np.clip(p, 1e-9, 1.0))))


def compute_win_rate(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 7,
) -> dict:
    """Exact per-user win / tie / loss rate and paired delta bootstrap CI."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"n_users": 0, "win_pct": 0.0, "tie_pct": 0.0, "loss_pct": 0.0, "delta": bootstrap_ci([])}
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = n - wins - losses
    return {
        "n_users": n,
        "win_pct": round(100.0 * wins / n, 2),
        "tie_pct": round(100.0 * ties / n, 2),
        "loss_pct": round(100.0 * losses / n, 2),
        "non_tie_win_pct": round(100.0 * wins / max(wins + losses, 1), 2),
        "delta_ndcg@20": bootstrap_ci(diff.tolist(), n_boot=n_boot, seed=seed),
    }


# ---------------------------------------------------------------------------
# Corpus Loader & Audio View Builder (with Strict Health Gate Assertions!)
# ---------------------------------------------------------------------------


def load_ug1k_corpus(bench_dir: Path, *, r6_seed: int = 7) -> dict:
    """Load `corpus.sqlite` (read-only) + `embeddings_v2/keys.json` + exact splits for all 1,000 users."""
    v2_dir = bench_dir / "embeddings_v2"
    keys = json.loads((v2_dir / "keys.json").read_text())
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    N = len(keys)

    db_uri = f"file:{(bench_dir / 'corpus.sqlite').resolve()}?mode=ro"
    con = sqlite3.connect(db_uri, uri=True)
    con.row_factory = sqlite3.Row

    cat_meta: list[dict] = [None] * N  # type: ignore[list-item]
    for r in con.execute(
        """
        SELECT track_id, norm_artist, norm_title, artist, title, recording_mbid, artist_mbid,
               macro_genre, pop_tier, lb_artist_listeners, lb_track_listeners, lb_track_plays,
               audio_source, deezer_track_id, deezer_artist_id, deezer_nb_fan, deezer_rank
        FROM catalog_tracks
        WHERE chunk_status = 'ok'
        """
    ):
        idx = tid_to_idx.get(int(r["track_id"]))
        if idx is not None:
            cat_meta[idx] = dict(r)
    assert all(m is not None for m in cat_meta), "catalog metadata mismatch with keys.json"

    uniq_artists = sorted({m["norm_artist"] for m in cat_meta})
    art_to_id = {a: i for i, a in enumerate(uniq_artists)}
    track_artist_id = np.array([art_to_id[m["norm_artist"]] for m in cat_meta], dtype=np.int64)

    genre_to_id = {g: i for i, g in enumerate(MACRO_GENRES)}
    track_genre_id = np.array([genre_to_id[m["macro_genre"]] for m in cat_meta], dtype=np.int64)
    is_ultra_ug = np.array([m["pop_tier"] == "ultra_underground" for m in cat_meta], dtype=bool)

    user_rows = con.execute(
        "SELECT user_name, genre_bucket, is_api_subset FROM users ORDER BY user_name ASC"
    ).fetchall()
    listens_by_u: dict[str, list[tuple[int, int]]] = {str(r["user_name"]): [] for r in user_rows}
    for r in con.execute("SELECT user_name, ts, track_id FROM user_listens ORDER BY user_name, ts"):
        idx = tid_to_idx.get(int(r["track_id"]))
        un = str(r["user_name"])
        if idx is not None and un in listens_by_u:
            listens_by_u[un].append((int(r["ts"]), idx))
    con.close()

    users: list[UserData] = []
    api_subset_mask: list[bool] = []
    for r in user_rows:
        un = str(r["user_name"])
        evs = listens_by_u[un]
        if len(evs) >= 20:
            users.append(UserData(user_name=un, genre_bucket=str(r["genre_bucket"]), listens=evs))
            api_subset_mask.append(bool(r["is_api_subset"]))

    U = len(users)
    api_indices = [i for i, flag in enumerate(api_subset_mask) if flag]

    # Build strict temporal, cold unseen-artist, and Regime 6 (artist-grouped 0-play holdout) splits
    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + ui) for ui, u in enumerate(users)]
    held_r6_set = make_zero_play_holdout(N, holdout_frac=0.20, seed=r6_seed, track_artist_id=track_artist_id)
    held_r6_artists = {int(track_artist_id[i]) for i in held_r6_set if 0 <= i < N}
    held_r6_arr = np.array(sorted(held_r6_set), dtype=np.int64)

    t_train_items, t_train_rec = [], []
    c_train_items, c_train_rec = [], []
    r6_train_items = []
    c_sticky_test_tracks: list[set[int]] = []
    r6_test_tracks: list[set[int]] = []
    r6_seen_artists: list[set[int]] = []

    train_user_pop = np.zeros(N, dtype=np.int64)
    global_train_plays = np.zeros(N, dtype=np.float64)
    user_genre_dists: list[np.ndarray] = []
    c_user_genre_dists: list[np.ndarray] = []

    # Load strictly disjoint external LB track plays for unbiased IPS weights
    ext_track_plays = np.zeros(N, dtype=np.float64)
    ext_p = bench_dir / "external_lb_underground.npz"
    if ext_p.exists():
        with np.load(ext_p, allow_pickle=False) as d_ext:
            np.add.at(
                ext_track_plays,
                np.asarray(d_ext["t_idx"], dtype=np.int64),
                np.asarray(d_ext["t_cnt"], dtype=np.float64),
            )

    for ui, u in enumerate(users):
        tsp = t_splits[ui]
        csp = c_splits[ui]
        ti, tw, tr = _pack_events(tsp.train_events)
        t_train_items.append((ti.astype(np.int64), tw.astype(np.float32)))
        t_train_rec.append(tr.astype(np.float32))
        for idx in tsp.train_tracks:
            train_user_pop[idx] += 1
        for _, idx in tsp.train_events:
            global_train_plays[idx] += 1.0

        gd = np.zeros(len(MACRO_GENRES), dtype=np.float64)
        for _, idx in tsp.train_events:
            gd[int(track_genre_id[idx])] += 1.0
        gd /= max(gd.sum(), 1.0)
        user_genre_dists.append(gd)

        gd_c = np.zeros(len(MACRO_GENRES), dtype=np.float64)
        for _, idx in csp.train_events:
            gd_c[int(track_genre_id[idx])] += 1.0
        gd_c /= max(gd_c.sum(), 1.0)
        c_user_genre_dists.append(gd_c)

        ci, cw, cr = _pack_events(csp.train_events)
        c_train_items.append((ci.astype(np.int64), cw.astype(np.float32)))
        c_train_rec.append(cr.astype(np.float32))

        # Sticky >=3 plays among held-out unseen-artist test tracks
        play_cnt = Counter(idx for _, idx in u.listens)
        c_sticky_test_tracks.append({idx for idx in csp.test_tracks if play_cnt[idx] >= 3})

        # Strict Regime 6: exclude BOTH held-out 0-play tracks AND all held-R6 / seen-artist sibling tracks!
        r6_te = {idx for _, idx in u.listens if idx in held_r6_set}
        r6_te_arts = {int(track_artist_id[idx]) for idx in r6_te} | held_r6_artists
        r6_tr_evs = [
            (ts, idx) for ts, idx in u.listens
            if idx not in held_r6_set and int(track_artist_id[idx]) not in r6_te_arts
        ]
        ri, rw, _ = _pack_events(r6_tr_evs)
        r6_train_items.append((ri.astype(np.int64), rw.astype(np.float32)))
        r6_test_tracks.append(r6_te)
        r6_seen_artists.append({int(track_artist_id[idx]) for _, idx in r6_tr_evs})

    # Long-tail mask: bottom 50% by external + global play popularity
    pop_order = np.array([int(m["lb_track_listeners"]) for m in cat_meta], dtype=np.float64)
    med_pop = float(np.median(pop_order))
    long_tail_mask = pop_order <= med_pop

    return {
        "N": N,
        "A": len(uniq_artists),
        "U": U,
        "catalog": cat_meta,
        "track_artist_id": track_artist_id,
        "track_genre_id": track_genre_id,
        "is_ultra_ug": is_ultra_ug,
        "users": users,
        "api_indices": api_indices,
        "t_splits": t_splits,
        "c_splits": c_splits,
        "held_r6_set": held_r6_set,
        "held_r6_artists": held_r6_artists,
        "held_r6_arr": held_r6_arr,
        "t_train_items": t_train_items,
        "t_train_rec": t_train_rec,
        "c_train_items": c_train_items,
        "c_train_rec": c_train_rec,
        "r6_train_items": r6_train_items,
        "c_sticky_test_tracks": c_sticky_test_tracks,
        "r6_test_tracks": r6_test_tracks,
        "r6_seen_artists": r6_seen_artists,
        "train_user_pop": train_user_pop,
        "global_train_plays": global_train_plays,
        "ext_track_plays": ext_track_plays,
        "long_tail_mask": long_tail_mask,
        "user_genre_dists": user_genre_dists,
        "c_user_genre_dists": c_user_genre_dists,
    }


def build_ug1k_audio_views(bench_dir: Path, *, seed: int = 7) -> tuple[dict[str, np.ndarray], dict[str, dict], np.ndarray, np.ndarray]:
    """Build strictly unsupervised whitened views for MuLan, CLAP2-L, MERT-v1-330M, OMAR-RQ + health audit."""
    v2_dir = bench_dir / "embeddings_v2"
    dyn_3 = np.asarray(np.load(v2_dir / "dynamics.npy", mmap_mode="r"), dtype=np.float32)  # (N, 3, 8)
    dyn_mean = dyn_3.mean(axis=1)
    mix_db = dyn_mean[:, 0].astype(np.float32)
    # Z-scored dynamics vector for CF projector auxiliary input
    dyn_w = (dyn_mean - dyn_mean.mean(axis=0, keepdims=True)) / (dyn_mean.std(axis=0, keepdims=True) + 1e-6)
    dyn_w = (dyn_w / (np.linalg.norm(dyn_w, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    views: dict[str, np.ndarray] = {}
    health: dict[str, dict] = {}

    def _register(name: str, emb: np.ndarray, *, compute_hub: bool = True) -> None:
        arr = np.asarray(emb, dtype=np.float32)
        rep = check_embedding_health(arr, raw_loudness=mix_db, seed=seed)
        if not rep["ok"]:
            log.warning("view %s failed initial health check (%s); retrying with drop_pc1=True", name, rep["failures"])
            arr = _pca_whiten_drop_pc1(arr, k=min(arr.shape[1] - 1, 384), eps_ratio=0.01, power=0.50, drop_pc1=True, seed=seed)
            rep = check_embedding_health(arr, raw_loudness=mix_db, seed=seed)
        assert rep["ok"], f"view {name} failed embedding health gate: {rep['failures']}"
        views[name] = arr
        if compute_hub:
            views[f"r_{name}"] = compute_csls_hubness(arr, 20)
        health[name] = {
            "ok": bool(rep["ok"]),
            "dim": int(rep["dim"]),
            "pc1_var_ratio": round(float(rep["pc1_var_ratio"]), 5),
            "max_loudness_pc_corr": round(float(rep["max_loudness_pc_corr"]), 5),
            "mean_pair_cosine": round(float(rep["mean_pair_cosine"]), 5),
        }

    # 1. MuQ-MuLan-large
    mulan_3 = np.asarray(np.load(v2_dir / "mulan.npy", mmap_mode="r"), dtype=np.float32)
    mu_mean = mulan_3.mean(axis=1)
    _register("mu_s", pca_whiten_embeddings(mu_mean, eps_ratio=0.002, power=0.5))
    _register("mu_m", pca_whiten_embeddings(mu_mean, eps_ratio=0.025, power=0.5))
    _register("mu_st", build_temporal_stats_embedding(mulan_3, k=512, eps_ratio=0.005, seed=seed))

    # 2. CLAP2-L (`PCAWhitener(drop_pc1=True, power=0.50)`)
    clap2_3 = np.asarray(np.load(v2_dir / "clap2_l.npy", mmap_mode="r"), dtype=np.float32)
    c2_views, c2_health = whiten_clap2_views(clap2_3, mix_db, seed=seed)
    views.update(c2_views)
    health.update(c2_health)

    # 3. MERT-v1-330M (3 layer groups + temporal std)
    mert_raw = np.asarray(np.load(v2_dir / "mert_330m.npy", mmap_mode="r"), dtype=np.float32)
    g_parts = []
    for g in range(mert_raw.shape[2]):
        mg = mert_raw[:, :, g, :].mean(axis=1)
        wg = pca_whiten_embeddings(mg, eps_ratio=0.01, power=0.5, n_components=256)
        rep_g = check_embedding_health(wg, raw_loudness=mix_db, seed=seed + g)
        if not rep_g["ok"]:
            wg = PCAWhitener.fit(mg, k=256, lam=0.02, drop_pc1=True, seed=seed + g).transform(mg, l2_norm=True)
        g_parts.append(wg)
    mert_cat = np.concatenate(g_parts, axis=1)
    mert_cat /= np.linalg.norm(mert_cat, axis=1, keepdims=True) + 1e-8
    _register("mert_s", pca_whiten_embeddings(mert_cat, eps_ratio=0.005, power=0.5, n_components=512))
    _register("mert_m", pca_whiten_embeddings(mert_cat, eps_ratio=0.05, power=0.5, n_components=512))

    mstd_3 = np.asarray(np.load(v2_dir / "mert_330m_std.npy", mmap_mode="r"), dtype=np.float32)
    mstd_mean = mstd_3.mean(axis=1)
    mstd_w = pca_whiten_embeddings(mstd_mean, eps_ratio=0.02, power=0.5, n_components=256)
    if not check_embedding_health(mstd_w, raw_loudness=mix_db, seed=seed + 9)["ok"]:
        mstd_w = PCAWhitener.fit(mstd_mean, k=256, lam=0.03, drop_pc1=True, seed=seed + 9).transform(mstd_mean, l2_norm=True)
    _register("mert_std", mstd_w, compute_hub=False)

    # 4. Loudness-clean OMAR-RQ (3 layer groups, drop_pc1=True!)
    omar_raw = np.asarray(np.load(v2_dir / "omar.npy", mmap_mode="r"), dtype=np.float32)  # (N, 3, 3, 1024)
    om_parts = []
    for g in range(omar_raw.shape[2]):
        og = omar_raw[:, :, g, :].mean(axis=1)
        om_parts.append(_pca_whiten_drop_pc1(og, k=128, eps_ratio=0.02, power=0.50, drop_pc1=True, seed=seed + 20 + g))
    omar_cat = np.concatenate(om_parts, axis=1)
    omar_cat /= np.linalg.norm(omar_cat, axis=1, keepdims=True) + 1e-8
    _register("omar_w", _pca_whiten_drop_pc1(omar_cat, k=256, eps_ratio=0.01, power=0.50, drop_pc1=True, seed=seed + 25))
    _register("omar_m", _pca_whiten_drop_pc1(omar_cat, k=256, eps_ratio=0.05, power=0.50, drop_pc1=True, seed=seed + 26))

    # Neutral frozen audio embedding for ILD@20 (L2-normed concat of MuLan + CLAP2-L + MERT)
    neutral = np.concatenate([views["mu_s"][:, :256], views["clap2_s"][:, :256], views["mert_s"][:, :256]], axis=1)
    neutral = (neutral / (np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    return views, health, neutral, dyn_w


# ---------------------------------------------------------------------------
# Full Evaluation Harness (1,000 Users + Per-Genre + Pop-Tier + 250-User Subset)
# ---------------------------------------------------------------------------


def evaluate_ug1k_model(
    corpus: dict,
    neutral_emb: np.ndarray,
    *,
    temporal_scores: np.ndarray,
    cold_scores: np.ndarray,
    r6_scores: np.ndarray | None,
    user_indices: list[int] | None = None,
    max_per_artist: int | None = None,
    is_sparse_api: bool = False,
    n_boot: int = 500,
    seed: int = 7,
) -> tuple[dict, dict, dict, np.ndarray]:
    """Compute full Phase 7b metric suite with 95% CIs, per-genre, pop-tier, and per-user cold NDCG@20."""
    N = corpus["N"]
    arts = corpus["track_artist_id"]
    track_genre_id = corpus["track_genre_id"]
    is_ultra = corpus["is_ultra_ug"]
    users = corpus["users"]
    u_idxs = user_indices if user_indices is not None else list(range(corpus["U"]))
    U_eval = len(u_idxs)
    n_genres = len(MACRO_GENRES)
    held_r6 = corpus["held_r6_arr"]

    m_cold: dict[str, list[float]] = {
        k: [] for k in (
            "ndcg@20", "roc_auc", "pr_auc", "mrr",
            "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100",
            "ips_cold_ndcg@20", "long_tail_ndcg@20",
            "unique_artists@20", "ild@20", "novelty@20", "genre_calibration_kl@20",
        )
    }
    m_sticky = {"ndcg@20": [], "roc_auc": []}
    m_new: dict[str, list[float]] = {
        k: [] for k in (
            "ndcg@20", "mrr", "hit@20", "recall@50", "long_tail_ndcg@20",
            "unique_artists@20", "ild@20", "novelty@20", "genre_calibration_kl@20",
        )
    }
    m_r6: dict[str, list[float]] = {
        k: [] for k in ("ndcg@20", "roc_auc", "pr_auc", "mrr", "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100")
    }

    per_genre: dict[str, dict[str, list[float]]] = {
        g: {"cold_ndcg@20": [], "cold_roc_auc": [], "cold_pr_auc": [], "cold_hit@20": [], "cold_recall@50": [], "ips_cold_ndcg@20": [], "r6_ndcg@20": []}
        for g in MACRO_GENRES
    }
    per_tier: dict[str, dict[str, list[float]]] = {
        "ultra_underground": {"cold_ndcg@20": [], "cold_roc_auc": [], "cold_hit@20": [], "cold_recall@50": []},
        "indie_underground": {"cold_ndcg@20": [], "cold_roc_auc": [], "cold_hit@20": [], "cold_recall@50": []},
    }

    cold_exposure = np.zeros(N, dtype=np.int64)
    new_exposure = np.zeros(N, dtype=np.int64)
    per_user_cold_ndcg = np.zeros(U_eval, dtype=np.float64)

    for loc_i, ui in enumerate(u_idxs):
        u = users[ui]
        g = u.genre_bucket
        sc_t = temporal_scores[loc_i if len(temporal_scores) == U_eval else ui]
        sc_c = cold_scores[loc_i if len(cold_scores) == U_eval else ui]

        # 1. Chrono New (strictly unheard tracks)
        tsp = corpus["t_splits"][ui]
        uh_mask = np.ones(N, dtype=bool)
        if tsp.train_tracks:
            uh_mask[list(tsp.train_tracks)] = False
        uh_idx = np.where(uh_mask)[0]
        if is_sparse_api:
            top_nw = rank_subset_tiebreak(sc_t, uh_idx, top_k=100, seed=seed + ui * 17)
        else:
            top_nw = fast_rank_subset_artist_capped(sc_t, uh_idx, arts, top_k=100, max_per_artist=max_per_artist)

        if len(top_nw) > 0:
            np.add.at(new_exposure, top_nw[:20], 1)
        if tsp.new_test_tracks:
            rm_n = extended_rank_metrics(top_nw, tsp.new_test_tracks)
            m_new["ndcg@20"].append(rm_n["ndcg@20"])
            m_new["mrr"].append(rm_n["mrr"])
            m_new["hit@20"].append(rm_n["hit@20"])
            m_new["recall@50"].append(rm_n["recall@50"])

            lt_tgts = {ti for ti in tsp.new_test_tracks if corpus["long_tail_mask"][ti]}
            if lt_tgts:
                lt_uh = uh_idx[corpus["long_tail_mask"][uh_idx]]
                top_lt = (
                    rank_subset_tiebreak(sc_t, lt_uh, top_k=50, seed=seed + ui * 19)
                    if is_sparse_api
                    else fast_rank_subset_artist_capped(sc_t, lt_uh, arts, top_k=50, max_per_artist=max_per_artist)
                )
                m_new["long_tail_ndcg@20"].append(extended_rank_metrics(top_lt, lt_tgts)["ndcg@20"])

        nw_ua, nw_ild = compute_top_k_diversity(top_nw, arts, neutral_emb, k=20)
        m_new["unique_artists@20"].append(nw_ua)
        m_new["ild@20"].append(nw_ild)
        m_new["novelty@20"].append(compute_novelty_at_k(top_nw[:20], corpus["train_user_pop"], corpus["U"]))
        m_new["genre_calibration_kl@20"].append(
            genre_calibration_kl(top_nw[:20], track_genre_id, corpus["user_genre_dists"][ui], n_genres)
        )

        # 2. Cold Unseen-Artist (80/20 artist split) + Sticky + IPS + Long-Tail + Pop-Tier
        csp = corpus["c_splits"][ui]
        tgts_c = csp.test_tracks
        if tgts_c:
            seen_arr = np.fromiter(csp.seen_artists, dtype=np.int64, count=len(csp.seen_artists))
            cand_c = np.where(~np.isin(arts, seen_arr))[0]
            if is_sparse_api:
                top_c = rank_subset_tiebreak(sc_c, cand_c, top_k=100, seed=seed + ui * 23)
            else:
                top_c = fast_rank_subset_artist_capped(sc_c, cand_c, arts, top_k=100, max_per_artist=max_per_artist)

            if len(top_c) > 0:
                np.add.at(cold_exposure, top_c[:20], 1)

            rm_c = extended_rank_metrics(top_c, tgts_c)
            tgt_arr = np.fromiter(tgts_c, dtype=np.int64, count=len(tgts_c))
            pos_mask_c = np.isin(cand_c, tgt_arr)
            auc_c = fast_roc_auc(sc_c[cand_c], pos_mask_c)
            pr_c = fast_pr_auc(sc_c[cand_c], pos_mask_c)
            ips_plays = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
            ips_c = ips_debiased_ndcg_at_k(top_c, tgts_c, ips_plays, k=20)

            per_user_cold_ndcg[loc_i] = rm_c["ndcg@20"]
            for k in ("ndcg@20", "mrr", "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100"):
                m_cold[k].append(rm_c[k])
            m_cold["roc_auc"].append(auc_c)
            m_cold["pr_auc"].append(pr_c)
            m_cold["ips_cold_ndcg@20"].append(ips_c)

            c_ua, c_ild = compute_top_k_diversity(top_c, arts, neutral_emb, k=20)
            m_cold["unique_artists@20"].append(c_ua)
            m_cold["ild@20"].append(c_ild)
            m_cold["novelty@20"].append(compute_novelty_at_k(top_c[:20], corpus["train_user_pop"], corpus["U"]))
            m_cold["genre_calibration_kl@20"].append(
                genre_calibration_kl(
                    top_c[:20],
                    track_genre_id,
                    corpus.get("c_user_genre_dists", corpus["user_genre_dists"])[ui],
                    n_genres,
                )
            )

            # Long-tail cold unseen-artist
            lt_c = {ti for ti in tgts_c if corpus["long_tail_mask"][ti]}
            if lt_c:
                cand_lt = cand_c[corpus["long_tail_mask"][cand_c]]
                top_lt_c = (
                    rank_subset_tiebreak(sc_c, cand_lt, top_k=50, seed=seed + ui * 29)
                    if is_sparse_api
                    else fast_rank_subset_artist_capped(sc_c, cand_lt, arts, top_k=50, max_per_artist=max_per_artist)
                )
                m_cold["long_tail_ndcg@20"].append(extended_rank_metrics(top_lt_c, lt_c)["ndcg@20"])

            # Sticky (>=3 plays) cold unseen-artist
            st_tgts = corpus["c_sticky_test_tracks"][ui]
            if st_tgts:
                rm_st = extended_rank_metrics(top_c, st_tgts)
                st_arr = np.fromiter(st_tgts, dtype=np.int64, count=len(st_tgts))
                m_sticky["ndcg@20"].append(rm_st["ndcg@20"])
                m_sticky["roc_auc"].append(fast_roc_auc(sc_c[cand_c], np.isin(cand_c, st_arr)))

            # Per-genre slice
            per_genre[g]["cold_ndcg@20"].append(rm_c["ndcg@20"])
            per_genre[g]["cold_roc_auc"].append(auc_c)
            per_genre[g]["cold_pr_auc"].append(pr_c)
            per_genre[g]["cold_hit@20"].append(rm_c["hit@20"])
            per_genre[g]["cold_recall@50"].append(rm_c["recall@50"])
            per_genre[g]["ips_cold_ndcg@20"].append(ips_c)

            # Popularity-tier slices (`ultra_underground` vs `indie_underground` candidates & targets)
            for tier_name, tier_mask in (("ultra_underground", is_ultra), ("indie_underground", ~is_ultra)):
                t_tgts = {ti for ti in tgts_c if tier_mask[ti]}
                if t_tgts:
                    cand_t = cand_c[tier_mask[cand_c]]
                    if len(cand_t) > len(t_tgts):
                        top_tier = (
                            rank_subset_tiebreak(sc_c, cand_t, top_k=50, seed=seed + ui * 37)
                            if is_sparse_api
                            else fast_rank_subset_artist_capped(sc_c, cand_t, arts, top_k=50, max_per_artist=max_per_artist)
                        )
                        rm_t = extended_rank_metrics(top_tier, t_tgts)
                        ta = np.fromiter(t_tgts, dtype=np.int64, count=len(t_tgts))
                        per_tier[tier_name]["cold_ndcg@20"].append(rm_t["ndcg@20"])
                        per_tier[tier_name]["cold_roc_auc"].append(fast_roc_auc(sc_c[cand_t], np.isin(cand_t, ta)))
                        per_tier[tier_name]["cold_hit@20"].append(rm_t["hit@20"])
                        per_tier[tier_name]["cold_recall@50"].append(rm_t["recall@50"])

        # 3. Regime 6: Strict 0-Play Track Holdout (zero seen-artist sibling leakage!)
        if r6_scores is not None and corpus["r6_test_tracks"][ui]:
            sc_r = r6_scores[loc_i if len(r6_scores) == U_eval else ui]
            r6_seen = corpus["r6_seen_artists"][ui]
            if r6_seen:
                seen_r6_arr = np.fromiter(r6_seen, dtype=np.int64, count=len(r6_seen))
                r6_pool = held_r6[~np.isin(arts[held_r6], seen_r6_arr)]
            else:
                r6_pool = held_r6
            if is_sparse_api or max_per_artist is None:
                top_r = rank_subset_tiebreak(sc_r, r6_pool, top_k=100, seed=seed + ui * 31)
            else:
                top_r = fast_rank_subset_artist_capped(sc_r, r6_pool, arts, top_k=100, max_per_artist=max_per_artist)
            rm_r = extended_rank_metrics(top_r, corpus["r6_test_tracks"][ui])
            tr_arr = np.fromiter(corpus["r6_test_tracks"][ui], dtype=np.int64, count=len(corpus["r6_test_tracks"][ui]))
            pm_r = np.isin(r6_pool, tr_arr)
            for k in ("ndcg@20", "mrr", "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100"):
                m_r6[k].append(rm_r[k])
            m_r6["roc_auc"].append(fast_roc_auc(sc_r[r6_pool], pm_r))
            m_r6["pr_auc"].append(fast_pr_auc(sc_r[r6_pool], pm_r))
            per_genre[g]["r6_ndcg@20"].append(rm_r["ndcg@20"])

    cold_cov = float(np.mean(cold_exposure > 0))
    cold_gini = compute_gini(cold_exposure)
    new_cov = float(np.mean(new_exposure > 0))
    new_gini = compute_gini(new_exposure)

    res = {
        "n_users": U_eval,
        "max_per_artist": max_per_artist,
        "cold_unseen_artist": {
            **{k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_cold.items()},
            "catalog_coverage@20": round(cold_cov, 5),
            "gini@20": round(cold_gini, 5),
        },
        "cold_sticky_adoption_p3": {
            "ndcg@20": bootstrap_ci(m_sticky["ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(m_sticky["roc_auc"], n_boot=n_boot, seed=seed),
            "n_users": len(m_sticky["ndcg@20"]),
        },
        "chrono_new": {
            **{k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_new.items()},
            "catalog_coverage@20": round(new_cov, 5),
            "gini@20": round(new_gini, 5),
        },
    }
    if r6_scores is not None:
        res["zero_play_cold_start"] = {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_r6.items()}

    per_g_out = {g: {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in vals.items() if v} for g, vals in per_genre.items()}
    per_t_out = {t: {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in vals.items() if v} for t, vals in per_tier.items()}
    return res, per_g_out, per_t_out, per_user_cold_ndcg


# ---------------------------------------------------------------------------
# Reranker Helper (1-track + artist-coherent with CLAP2-L)
# ---------------------------------------------------------------------------


def _train_ug1k_reranker_pair(
    ext_path: Path,
    views_dict: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
    clap2_views: tuple[np.ndarray, np.ndarray, np.ndarray | None],
    *,
    precs: dict[str, np.ndarray] | None = None,
    eb_mix: float = 0.50,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    n_users: int = 3000,
    top_k: int = 200,
    seed: int = 7,
    u_v3: EigenRhythmUnifiedV3 | None = None,
    beta_art: float = 0.0,
):
    """Train 1-track and +artist `ListNetRerankerMLP` strictly on leak-free external LB users."""
    N = len(track_artist_id)
    allow = np.ones(N, dtype=bool)
    if exclude_track_ids:
        allow[[int(x) for x in exclude_track_ids]] = False
    if exclude_artist_ids:
        allow &= ~np.isin(track_artist_id, [int(x) for x in exclude_artist_ids])

    ext_users = sample_external_unseen_artist_users(
        ext_path,
        track_artist_id,
        n_users=n_users,
        exclude_track_ids=exclude_track_ids,
        exclude_artist_ids=exclude_artist_ids,
        seed=seed,
    )
    ext_items = [u["train_items"] for u in ext_users]
    if u_v3 is not None:
        ext_base_1t, ext_art_raw = u_v3.score_components(
            ext_items, track_artist_id, compute_artist_coherence=True
        )
        ext_base_art = combine_track_and_artist_coherence(
            ext_base_1t, ext_art_raw, track_artist_id, beta=float(beta_art), tau=2.0
        )
    else:
        W_cf = fast_ridge_weights_for_view(views_dict["cf_s"], ext_items, track_artist_id, prec_mat=(precs or {}).get("cf_s"), eb_mix=eb_mix)
        W_mu = fast_ridge_weights_for_view(views_dict["mu_s"], ext_items, track_artist_id, prec_mat=(precs or {}).get("mu_s"), eb_mix=eb_mix)
        W_me = fast_ridge_weights_for_view(views_dict["mert_s"], ext_items, track_artist_id, prec_mat=(precs or {}).get("mert_s"), eb_mix=eb_mix)
        ext_base_1t = (
            0.65 * zscore_rows(W_cf @ views_dict["cf_s"].T)
            + 0.25 * zscore_rows(W_mu @ views_dict["mu_s"].T)
            + 0.10 * zscore_rows(W_me @ views_dict["mert_s"].T)
        ).astype(np.float32)
        ext_base_art = ext_base_1t

    def _make_cands_and_labels(base_sc: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        cands: list[np.ndarray] = []
        y = np.zeros((len(ext_users), top_k), dtype=np.float32)
        for ui, u in enumerate(ext_users):
            seen_arr = np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))
            pool = np.where((~np.isin(track_artist_id, seen_arr)) & allow)[0]
            tk = fast_rank_subset(base_sc[ui], pool, top_k=top_k)
            cands.append(tk)
            for ki, tid in enumerate(tk):
                pl = u["test_plays"].get(int(tid), 0.0)
                if pl > 0:
                    y[ui, ki] = 2.5 if pl >= 3.0 else 1.0
        return cands, y

    c2_s, r_c2_s, c2_prec = clap2_views
    if ext_base_art is ext_base_1t:
        ext_cands_1t, ext_y_1t = _make_cands_and_labels(ext_base_1t)
        Xb, _ = build_top_k_rerank_features(
            ext_items, ext_cands_1t, ext_base_1t, views_dict, track_artist_id,
            precs=precs, eb_mix=eb_mix, include_artist_features=True,
        )
        Xc2, _ = build_clap2_extra_rerank_features(
            ext_items, ext_cands_1t, c2_s, r_c2_s, views_dict["mu_s"], track_artist_id,
            clap2_prec=c2_prec, eb_mix=eb_mix, include_artist_features=True,
        )
        X_1t = np.concatenate([Xb[:, :, :SINGLE_TRACK_FEATURE_COUNT], Xc2[:, :, :3]], axis=2)
        X_art = np.concatenate([Xb, Xc2], axis=2)
        ext_y_art = ext_y_1t
    else:
        ext_cands_1t, ext_y_1t = _make_cands_and_labels(ext_base_1t)
        Xb_1t, _ = build_top_k_rerank_features(
            ext_items, ext_cands_1t, ext_base_1t, views_dict, track_artist_id,
            precs=precs, eb_mix=eb_mix, include_artist_features=False,
        )
        Xc2_1t, _ = build_clap2_extra_rerank_features(
            ext_items, ext_cands_1t, c2_s, r_c2_s, views_dict["mu_s"], track_artist_id,
            clap2_prec=c2_prec, eb_mix=eb_mix, include_artist_features=False,
        )
        X_1t = np.concatenate([Xb_1t, Xc2_1t], axis=2)

        ext_cands_art, ext_y_art = _make_cands_and_labels(ext_base_art)
        Xb_art, _ = build_top_k_rerank_features(
            ext_items, ext_cands_art, ext_base_art, views_dict, track_artist_id,
            precs=precs, eb_mix=eb_mix, include_artist_features=True,
        )
        Xc2_art, _ = build_clap2_extra_rerank_features(
            ext_items, ext_cands_art, c2_s, r_c2_s, views_dict["mu_s"], track_artist_id,
            clap2_prec=c2_prec, eb_mix=eb_mix, include_artist_features=True,
        )
        X_art = np.concatenate([Xb_art, Xc2_art], axis=2)

    mlp_1t = train_listnet_mlp_reranker(X_1t, ext_y_1t, epochs=18, seed=seed)
    mlp_art = train_listnet_mlp_reranker(X_art, ext_y_art, epochs=18, seed=seed + 1)
    return mlp_1t, mlp_art, len(ext_users)


# ---------------------------------------------------------------------------
# Main End-to-End Stage 3 Runner
# ---------------------------------------------------------------------------


def run_ug1k_benchmark(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    *,
    seed: int = 7,
    run_strict_5fold_audit: bool = True,
    run_commercial_apis: bool = True,
) -> dict:
    """Execute full Phase 7b 1,000-user underground benchmark -> `results_underground_1k.json`."""
    t_start = time.time()
    torch.set_num_threads(16)

    corpus = load_ug1k_corpus(bench_dir, r6_seed=seed)
    N, A, U = corpus["N"], corpus["A"], corpus["U"]
    arts = corpus["track_artist_id"]
    api_indices = corpus["api_indices"]
    held_r6_set = corpus["held_r6_set"]
    ext_npz = bench_dir / "external_lb_underground.npz"

    with np.load(ext_npz, allow_pickle=False) as d_ext:
        ext_meta = json.loads(bytes(d_ext["meta_json"]).decode("utf-8"))
        assert int(ext_meta.get("overlap_with_bench_users", -1)) == 0, "LEAKAGE: non-zero benchmark overlap!"
        ext_track_plays = np.zeros(N, dtype=np.float64)
        np.add.at(ext_track_plays, np.asarray(d_ext["t_idx"], dtype=np.int64), np.asarray(d_ext["t_cnt"], dtype=np.float64))

    log.info("loaded ug1k corpus: N=%d tracks, A=%d artists, U=%d users (%d API subset), ext_users=%d (0 overlap)",
             N, A, U, len(api_indices), ext_meta["n_ext_unique_users"])

    # 1. Audio Views & Strict Health Gate
    log.info("=== STAGE 1: Unsupervised Whitening & Embedding Health Gate ===")
    views, health, neutral_emb, dyn_w = build_ug1k_audio_views(bench_dir, seed=seed)
    log.info("all %d audio views passed health gate!", len(health))

    val_items, val_recs, val_tgts, val_seen = _build_internal_val_split(corpus["t_splits"])
    models_1k: dict[str, dict] = {}
    per_genre_1k: dict[str, dict] = {}
    per_tier_1k: dict[str, dict] = {}
    per_user_cold_1k: dict[str, np.ndarray] = {}
    models_250: dict[str, dict] = {}
    per_user_cold_250: dict[str, np.ndarray] = {}

    def _record_1k(
        name: str,
        st: np.ndarray,
        sc: np.ndarray,
        sr: np.ndarray | None,
        *,
        max_per_artist: int | None = None,
        record_250: bool = False,
        is_sparse_api: bool = False,
    ):
        res, pg, pt, pu = evaluate_ug1k_model(
            corpus, neutral_emb, temporal_scores=st, cold_scores=sc, r6_scores=sr,
            max_per_artist=max_per_artist, is_sparse_api=is_sparse_api, n_boot=500, seed=seed,
        )
        models_1k[name] = res
        per_genre_1k[name] = pg
        per_tier_1k[name] = pt
        per_user_cold_1k[name] = pu
        cd = res["cold_unseen_artist"]
        stk = res["cold_sticky_adoption_p3"]
        r6_ndcg = res["zero_play_cold_start"]["ndcg@20"]["mean"] if sr is not None else 0.0
        log.info(
            "  %-28s | cold=%.4f auc=%.4f pr=%.4f hit20=%.3f r50=%.4f | stk=%.4f ips=%.4f lt=%.4f | r6=%.4f | ua=%.2f ild=%.4f cov=%.3f",
            name, cd["ndcg@20"]["mean"], cd["roc_auc"]["mean"], cd["pr_auc"]["mean"],
            cd["hit@20"]["mean"], cd["recall@50"]["mean"],
            stk["ndcg@20"]["mean"], cd["ips_cold_ndcg@20"]["mean"], cd["long_tail_ndcg@20"]["mean"],
            r6_ndcg, cd["unique_artists@20"]["mean"], cd["ild@20"]["mean"], cd["catalog_coverage@20"],
        )
        if record_250:
            res250, _, _, pu250 = evaluate_ug1k_model(
                corpus, neutral_emb, temporal_scores=st, cold_scores=sc, r6_scores=sr,
                user_indices=api_indices, max_per_artist=max_per_artist, is_sparse_api=is_sparse_api, n_boot=500, seed=seed,
            )
            models_250[name] = res250
            per_user_cold_250[name] = pu250

    # 2. Baseline 1: Popularity (external LB playcount, random zero-tie-breaking)
    log.info("=== STAGE 2: Baselines (`Popularity`, `EASE^R`, `Pure Audio`, `Hybrid Audio-EASE^R`) ===")
    pop_vec = np.log1p(ext_track_plays).astype(np.float32)
    pop_r6 = pop_vec.copy()
    pop_r6[list(held_r6_set)] = 0.0
    pop_mat = np.broadcast_to(pop_vec[None, :], (U, N)).copy()
    pop_r6_mat = np.broadcast_to(pop_r6[None, :], (U, N)).copy()
    _record_1k("popularity_ext_lb", pop_mat, pop_mat, pop_r6_mat, is_sparse_api=True)

    # 3. Baseline 2: Pure Audio (MuLan + CLAP2-L + MERT-v1-330M + OMAR-RQ, ZERO CF anywhere!)
    pure_specs = [
        UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.31, w_local=0.16, w_csls=0.12),
        UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.07),
        UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.11, w_local=0.06),
        UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.10, w_local=0.05),
        UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.02),
    ]
    u_pure_t = EigenRhythmUnifiedV3(pure_specs, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.0))
    u_pure_r = EigenRhythmUnifiedV3(pure_specs, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=0.0))
    pa_t, pa_art_t = u_pure_t.score_components(corpus["t_train_items"], arts, user_recs=corpus["t_train_rec"], compute_artist_coherence=True)
    pa_c, pa_art_c = u_pure_t.score_components(corpus["c_train_items"], arts, user_recs=corpus["c_train_rec"], compute_artist_coherence=True)
    pa_r, pa_art_r = u_pure_r.score_components(corpus["r6_train_items"], arts, compute_artist_coherence=True)
    _record_1k("pure_audio_1track", pa_t, pa_c, pa_r, record_250=True)

    vt_pa, va_pa = u_pure_t.score_components(val_items, arts, user_recs=val_recs, compute_artist_coherence=True)
    beta_pa, _ = tune_beta_shrunk_internal(vt_pa, va_pa, arts, val_tgts, val_seen, beta_grid=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55), tau=2.0)
    pa_coh_t = combine_track_and_artist_coherence(pa_t, pa_art_t, arts, beta=beta_pa, tau=2.0)
    pa_coh_c = combine_track_and_artist_coherence(pa_c, pa_art_c, arts, beta=beta_pa, tau=2.0)
    pa_coh_r = combine_track_and_artist_coherence(pa_r, pa_art_r, arts, beta=beta_pa, tau=2.0)
    _record_1k("pure_audio_+art_coh", pa_coh_t, pa_coh_c, pa_coh_r, record_250=False)

    # 4. Baseline 3 & 4: External LB EASE^R & Hybrid Audio-EASE^R
    w_rank = 512 if N > 14_000 else 0
    B_ease, _, _, _ = compute_external_rdlae_fease_matrix(
        ext_npz, ease_l2=25.0, prop_alpha=0.0, rdlae_xi=0.0, woodbury_rank=w_rank, seed=seed,
    )
    B_ease_r6, _, _, _ = compute_external_rdlae_fease_matrix(
        ext_npz, exclude_track_ids=held_r6_set, ease_l2=25.0, prop_alpha=0.0, rdlae_xi=0.0, woodbury_rank=w_rank, seed=seed + 10,
    )

    def _score_ease(B_mat: np.ndarray, items_list: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        out = np.zeros((U, N), dtype=np.float32)
        for ui, (idxs, w) in enumerate(items_list):
            if len(idxs) > 0:
                out[ui] = (w.astype(np.float32) @ B_mat[idxs]).astype(np.float32)
        return out

    ease_t = _score_ease(B_ease, corpus["t_train_items"])
    ease_c = _score_ease(B_ease, corpus["c_train_items"])
    ease_r = _score_ease(B_ease_r6, corpus["r6_train_items"])
    del B_ease, B_ease_r6
    _record_1k("ease_r_ext_lb", ease_t, ease_c, ease_r, record_250=True, is_sparse_api=True)

    hyb_t = (0.50 * zscore_rows(ease_t) + 0.50 * zscore_rows(pa_t)).astype(np.float32)
    hyb_c = (0.50 * zscore_rows(ease_c) + 0.50 * zscore_rows(pa_c)).astype(np.float32)
    hyb_r = (0.50 * zscore_rows(ease_r) + 0.50 * zscore_rows(pa_r)).astype(np.float32)
    _record_1k("hybrid_audio_ease_r", hyb_t, hyb_c, hyb_r, record_250=True)

    # 5. EigenRhythm p6f+CLAP2-L (RDLAE + AttentiveStatsCFProjector + EB-Ridge + ListNetRerankerMLP)
    log.info("=== STAGE 3: EigenRhythm p6f+CLAP2-L (100%% Audio-Only Inference, 0/1,000 Overlap) ===")
    cf_inputs = [
        views["mu_s"], views["mu_m"], views["mu_st"],
        views["mert_s"], views["mert_m"], views["mert_std"],
        views["clap2_s"], views["clap2_m"], views["clap2_st"],
        views["omar_w"], views["omar_m"], dyn_w,
    ]
    anchor_idx = (0, 1, 3, 6)

    held_r6_artists = corpus["held_r6_artists"]
    r6_fit_mask = ~np.isin(arts, list(held_r6_artists))
    cf_cache_p = bench_dir / "ug1k_cf_embeddings.npz"
    cf_cache_key = f"ret01_sym_union_v3_r6art_N{N}_seed{seed}_wr{w_rank}"
    cf_cache_ok = False
    if cf_cache_p.exists():
        with np.load(cf_cache_p, allow_pickle=False) as d_cf:
            stored_key = bytes(d_cf["cache_key"]).decode("utf-8") if "cache_key" in d_cf else ""
            if stored_key == cf_cache_key:
                log.info("reusing verified CF projector cache (%s): %s", cf_cache_key, cf_cache_p)
                cf_main_s = np.asarray(d_cf["cf_main_s"], dtype=np.float32)
                cf_main_m = np.asarray(d_cf["cf_main_m"], dtype=np.float32)
                r_cf_main_s = np.asarray(d_cf["r_cf_main_s"], dtype=np.float32)
                r_cf_main_m = np.asarray(d_cf["r_cf_main_m"], dtype=np.float32)
                cf_r6_s = np.asarray(d_cf["cf_r6_s"], dtype=np.float32)
                cf_r6_m = np.asarray(d_cf["cf_r6_m"], dtype=np.float32)
                r_cf_r6_s = np.asarray(d_cf["r_cf_r6_s"], dtype=np.float32)
                r_cf_r6_m = np.asarray(d_cf["r_cf_r6_m"], dtype=np.float32)
                cf_cache_ok = True
            else:
                log.info("invalidating stale CF cache (stored=%r != expected=%r)", stored_key, cf_cache_key)
    if not cf_cache_ok:
        ext_main = build_external_rdlae_fease_cf_pairs_and_svd(
            ext_npz, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
            woodbury_rank=w_rank, top_k_per_track=35, svd_dim=384, seed=seed,
        )
        log.info("external RDLAE main: %d pairs, %d SVD-covered tracks", ext_main["n_pairs"], ext_main["n_svd_covered_tracks"])
        _, cf_main_raw = train_attentive_stats_cf_projector(
            cf_inputs, ext_main["pairs"], ext_main["weights"], arts,
            anchor_indices=anchor_idx, svd_target=ext_main["svd_target"], svd_mask=ext_main["svd_mask"],
            proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed,
        )
        cf_main_s = pca_whiten_embeddings(cf_main_raw, eps_ratio=0.005, power=0.5)
        cf_main_m = pca_whiten_embeddings(cf_main_raw, eps_ratio=0.04, power=0.5)
        r_cf_main_s = compute_csls_hubness(cf_main_s, 20)
        r_cf_main_m = compute_csls_hubness(cf_main_m, 20)

        ext_r6 = build_external_rdlae_fease_cf_pairs_and_svd(
            ext_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists,
            ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
            woodbury_rank=w_rank, top_k_per_track=35, svd_dim=384, seed=seed + 10,
        )
        _, cf_r6_raw = train_attentive_stats_cf_projector(
            cf_inputs, ext_r6["pairs"], ext_r6["weights"], arts,
            anchor_indices=anchor_idx, svd_target=ext_r6["svd_target"], svd_mask=ext_r6["svd_mask"],
            proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed + 10,
        )
        cf_r6_s = _fit_inductive_pca_whiten(cf_r6_raw, r6_fit_mask, eps_ratio=0.005, power=0.5)
        cf_r6_m = _fit_inductive_pca_whiten(cf_r6_raw, r6_fit_mask, eps_ratio=0.04, power=0.5)
        r_cf_r6_s = _compute_inductive_csls(cf_r6_s, r6_fit_mask, 20)
        r_cf_r6_m = _compute_inductive_csls(cf_r6_m, r6_fit_mask, 20)

        np.savez_compressed(
            cf_cache_p,
            cache_key=np.frombuffer(cf_cache_key.encode("utf-8"), dtype=np.uint8),
            cf_main_s=cf_main_s, cf_main_m=cf_main_m, r_cf_main_s=r_cf_main_s, r_cf_main_m=r_cf_main_m,
            cf_r6_s=cf_r6_s, cf_r6_m=cf_r6_m, r_cf_r6_s=r_cf_r6_s, r_cf_r6_m=r_cf_r6_m,
        )

    # Verify embedding health on CF-projected views too!
    mix_db = np.asarray(np.load(bench_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)[:, 0]
    for nm, arr in (("cf_main_s", cf_main_s), ("cf_r6_s", cf_r6_s)):
        rep = check_embedding_health(arr, raw_loudness=mix_db, seed=seed)
        assert rep["ok"], f"{nm} failed embedding health gate: {rep['failures']}"
        health[nm] = {
            "ok": bool(rep["ok"]),
            "dim": int(rep["dim"]),
            "pc1_var_ratio": round(float(rep["pc1_var_ratio"]), 5),
            "max_loudness_pc_corr": round(float(rep["max_loudness_pc_corr"]), 5),
            "mean_pair_cosine": round(float(rep["mean_pair_cosine"]), 5),
        }

    EB_MIX = 0.50
    K_TOP = 200
    precs_main = {
        "cf_s": fit_external_taste_precision(cf_main_s, ext_npz, max_users=25000, seed=seed),
        "cf_m": fit_external_taste_precision(cf_main_m, ext_npz, max_users=25000, seed=seed),
        "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, max_users=25000, seed=seed),
        "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, max_users=25000, seed=seed),
        "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, max_users=25000, seed=seed),
        "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, max_users=25000, seed=seed),
    }
    precs_r6 = {
        "cf_s": fit_external_taste_precision(cf_r6_s, ext_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists, max_users=25000, seed=seed + 10),
        "cf_m": fit_external_taste_precision(cf_r6_m, ext_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists, max_users=25000, seed=seed + 10),
        "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists, max_users=25000, seed=seed + 10),
        "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists, max_users=25000, seed=seed + 10),
        "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists, max_users=25000, seed=seed + 10),
        "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists, max_users=25000, seed=seed + 10),
    }

    def _make_v3_specs(cfs, rcfs, cfm, rcfm, pm):
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.16, w_csls=0.16, eb_prec=pm.get("cf_s")),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.08, w_local=0.04, w_csls=0.04, eb_prec=pm.get("cf_m")),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.08, w_local=0.04, w_csls=0.03, eb_prec=pm.get("mu_s")),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03, eb_prec=pm.get("mu_m")),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.04, w_local=0.02, eb_prec=pm.get("mert_s")),
            UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.03, w_local=0.02, eb_prec=pm.get("clap2_s")),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.01),
        ]

    u_v3_t = EigenRhythmUnifiedV3(_make_v3_specs(cf_main_s, r_cf_main_s, cf_main_m, r_cf_main_m, precs_main), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
    u_v3_r = EigenRhythmUnifiedV3(_make_v3_specs(cf_r6_s, r_cf_r6_s, cf_r6_m, r_cf_r6_m, precs_r6), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX))
    eb_t, art_t = u_v3_t.score_components(corpus["t_train_items"], arts, user_recs=corpus["t_train_rec"], compute_artist_coherence=True)
    eb_c, art_c = u_v3_t.score_components(corpus["c_train_items"], arts, user_recs=corpus["c_train_rec"], compute_artist_coherence=True)
    eb_r, art_r = u_v3_r.score_components(corpus["r6_train_items"], arts, compute_artist_coherence=True)

    vt_eb, va_eb = u_v3_t.score_components(val_items, arts, user_recs=val_recs, compute_artist_coherence=True)
    best_beta, _ = tune_beta_shrunk_internal(vt_eb, va_eb, arts, val_tgts, val_seen, beta_grid=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55), tau=2.0)
    coh_t = combine_track_and_artist_coherence(eb_t, art_t, arts, beta=best_beta, tau=2.0)
    coh_c = combine_track_and_artist_coherence(eb_c, art_c, arts, beta=best_beta, tau=2.0)
    coh_r = combine_track_and_artist_coherence(eb_r, art_r, arts, beta=best_beta, tau=2.0)

    # Reranker (trained strictly on external LB users, 0/1,000 benchmark overlap!)
    v_dict_m = {
        "cf_s": cf_main_s, "r_cf_s": r_cf_main_s,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["omar_m"], "r_stems": views["r_omar_m"],
    }
    v_dict_r = {**v_dict_m, "cf_s": cf_r6_s, "r_cf_s": r_cf_r6_s}
    mlp_1m, mlp_am, n_rr_u = _train_ug1k_reranker_pair(
        ext_npz, v_dict_m, arts, (views["clap2_s"], views["r_clap2_s"], precs_main["clap2_s"]),
        precs=precs_main, eb_mix=EB_MIX, n_users=3000, top_k=K_TOP, seed=seed,
        u_v3=u_v3_t, beta_art=best_beta,
    )
    mlp_1r, mlp_ar, _ = _train_ug1k_reranker_pair(
        ext_npz, v_dict_r, arts, (views["clap2_s"], views["r_clap2_s"], precs_r6["clap2_s"]),
        precs=precs_r6, eb_mix=EB_MIX, exclude_track_ids=held_r6_set, exclude_artist_ids=held_r6_artists,
        n_users=2500, top_k=K_TOP, seed=seed + 10,
        u_v3=u_v3_r, beta_art=best_beta,
    )
    log.info("trained ListNetRerankerMLP on %d leak-free external LB users (beta_art=%.2f)", n_rr_u, best_beta)

    def _build_cands(bt, bc, br):
        tc, cc, rc = [], [], []
        for ui in range(U):
            uh = np.ones(N, dtype=bool)
            if corpus["t_splits"][ui].train_tracks:
                uh[list(corpus["t_splits"][ui].train_tracks)] = False
            tc.append(fast_rank_subset(bt[ui], np.where(uh)[0], top_k=K_TOP))
            seen_arr = np.fromiter(corpus["c_splits"][ui].seen_artists, dtype=np.int64, count=len(corpus["c_splits"][ui].seen_artists))
            cc.append(fast_rank_subset(bc[ui], np.where(~np.isin(arts, seen_arr))[0], top_k=K_TOP))
            r6_seen = corpus["r6_seen_artists"][ui]
            if r6_seen:
                sr_arr = np.fromiter(r6_seen, dtype=np.int64, count=len(r6_seen))
                r6_pool = corpus["held_r6_arr"][~np.isin(arts[corpus["held_r6_arr"]], sr_arr)]
            else:
                r6_pool = corpus["held_r6_arr"]
            rc.append(fast_rank_subset(br[ui], r6_pool, top_k=K_TOP))
        return tc, cc, rc

    def _apply_rr(mlp, base_t, base_c, base_r, include_art: bool):
        tc, cc, rc = _build_cands(base_t, base_c, base_r)
        def _cat(u_items, cands, bsc, vd, pm, u_recs=None, rb=0.0):
            Xb, _ = build_top_k_rerank_features(
                u_items, cands, bsc, vd, arts, user_recs=u_recs, rec_boost=rb,
                precs=pm, eb_mix=EB_MIX, include_artist_features=include_art,
            )
            Xc, _ = build_clap2_extra_rerank_features(
                u_items, cands, views["clap2_s"], views["r_clap2_s"], vd["mu_s"], arts,
                user_recs=u_recs, rec_boost=rb, clap2_prec=pm.get("clap2_s"), eb_mix=EB_MIX,
                include_artist_features=include_art,
            )
            return np.concatenate([Xb, Xc], axis=2)

        Xt = _cat(corpus["t_train_items"], tc, base_t, v_dict_m, precs_main, u_recs=corpus["t_train_rec"], rb=0.45)
        Xc = _cat(corpus["c_train_items"], cc, base_c, v_dict_m, precs_main, u_recs=corpus["c_train_rec"], rb=0.45)
        Xr = _cat(corpus["r6_train_items"], rc, base_r, v_dict_r, precs_r6, u_recs=None, rb=0.0)
        st = splice_top_k_scores(base_t, tc, predict_listnet_reranker(mlp[0], Xt))
        sc = splice_top_k_scores(base_c, cc, predict_listnet_reranker(mlp[0], Xc))
        sr = splice_top_k_scores(base_r, rc, predict_listnet_reranker(mlp[1], Xr))
        return st, sc, sr

    rr1_t, rr1_c, rr1_r = _apply_rr((mlp_1m, mlp_1r), eb_t, eb_c, eb_r, include_art=False)
    _record_1k("eigenrhythm_1track_rr", rr1_t, rr1_c, rr1_r, max_per_artist=None, record_250=True)

    rra_t, rra_c, rra_r = _apply_rr((mlp_am, mlp_ar), coh_t, coh_c, coh_r, include_art=True)
    _record_1k("eigenrhythm_flagship_cap2", rra_t, rra_c, rra_r, max_per_artist=2, record_250=True)
    _record_1k("eigenrhythm_maxdiv_cap1", rra_t, rra_c, rra_r, max_per_artist=1, record_250=True)
    _record_1k("eigenrhythm_peak_capNone", rra_t, rra_c, rra_r, max_per_artist=None, record_250=True)

    # 6. Strict 5-Fold Brand-New 0-Play-Artist Audit!
    strict_5fold_audit: dict = {}
    if run_strict_5fold_audit:
        log.info("=== STAGE 4: Strict 5-Fold 0-Play-Artist Audit (held-out artists stripped EVEN from external LB!) ===")
        rng_f = np.random.default_rng(seed + 99)
        perm_a = rng_f.permutation(A)
        fold_buckets = np.array_split(perm_a, 5)
        metric_keys = ("ndcg@20", "roc_auc", "pr_auc", "mrr", "hit@20", "recall@50", "ips_cold_ndcg@20", "sticky_ndcg@20")
        # Aggregate per-user across folds before bootstrapping so CIs reflect `n_users` (not 5x correlated rows)
        per_user_fold_metrics: dict[str, dict[int, list[float]]] = {k: {} for k in metric_keys}
        n_user_fold_evals = 0

        for fi, f_arts in enumerate(fold_buckets):
            excl_a_set = {int(x) for x in f_arts}
            fold_train_track_mask = ~np.isin(arts, list(excl_a_set))
            ext_f = build_external_rdlae_fease_cf_pairs_and_svd(
                ext_npz, exclude_artist_ids=excl_a_set, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
                woodbury_rank=max(w_rank, 384), top_k_per_track=30, svd_dim=384, seed=seed + 200 + fi,
            )
            _, cf_f_raw = train_attentive_stats_cf_projector(
                cf_inputs, ext_f["pairs"], ext_f["weights"], arts,
                anchor_indices=anchor_idx, svd_target=ext_f["svd_target"], svd_mask=ext_f["svd_mask"],
                proj_dim=512, steps=1100, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed + 200 + fi,
            )
            cf_fs = _fit_inductive_pca_whiten(cf_f_raw, fold_train_track_mask, eps_ratio=0.005, power=0.5)
            cf_fm = _fit_inductive_pca_whiten(cf_f_raw, fold_train_track_mask, eps_ratio=0.04, power=0.5)
            r_cf_fs = _compute_inductive_csls(cf_fs, fold_train_track_mask, 20)
            r_cf_fm = _compute_inductive_csls(cf_fm, fold_train_track_mask, 20)
            pm_f = {
                "cf_s": fit_external_taste_precision(cf_fs, ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "cf_m": fit_external_taste_precision(cf_fm, ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
            }
            u_f = EigenRhythmUnifiedV3(_make_v3_specs(cf_fs, r_cf_fs, cf_fm, r_cf_fm, pm_f), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))

            # Build per-user fold train (strictly excluding `excl_a_set`) and evaluate over FULL unseen-artist pool (~16.9k tracks)!
            fold_uids: list[int] = []
            fold_train_items, fold_train_recs, fold_seen_arts = [], [], []
            fold_tgts, fold_sticky = [], []
            for uid, u in enumerate(corpus["users"]):
                tr_ev = [(ts, idx) for ts, idx in u.listens if int(arts[idx]) not in excl_a_set]
                te_tr = {idx for _, idx in u.listens if int(arts[idx]) in excl_a_set}
                if len(tr_ev) < 10 or not te_tr:
                    continue
                ti, tw, tr = _pack_events(tr_ev)
                fold_uids.append(uid)
                fold_train_items.append((ti.astype(np.int64), tw.astype(np.float32)))
                fold_train_recs.append(tr.astype(np.float32))
                fold_seen_arts.append({int(arts[idx]) for _, idx in tr_ev})
                fold_tgts.append(te_tr)
                pc = Counter(idx for _, idx in u.listens)
                fold_sticky.append({idx for idx in te_tr if pc[idx] >= 3})

            sc_f_eb, sc_f_art = u_f.score_components(fold_train_items, arts, user_recs=fold_train_recs, compute_artist_coherence=True)
            sc_f = combine_track_and_artist_coherence(sc_f_eb, sc_f_art, arts, beta=best_beta, tau=2.0)
            ips_plays = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
            for j, tgts in enumerate(fold_tgts):
                uid = fold_uids[j]
                seen_arr = np.fromiter(fold_seen_arts[j], dtype=np.int64, count=len(fold_seen_arts[j]))
                cand_pool = np.where(~np.isin(arts, seen_arr))[0]
                top_f = fast_rank_subset_artist_capped(sc_f[j], cand_pool, arts, top_k=100, max_per_artist=None)
                rm_f = extended_rank_metrics(top_f, tgts)
                ta = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
                pm_f_mask = np.isin(cand_pool, ta)
                per_user_fold_metrics["ndcg@20"].setdefault(uid, []).append(rm_f["ndcg@20"])
                per_user_fold_metrics["roc_auc"].setdefault(uid, []).append(fast_roc_auc(sc_f[j, cand_pool], pm_f_mask))
                per_user_fold_metrics["pr_auc"].setdefault(uid, []).append(fast_pr_auc(sc_f[j, cand_pool], pm_f_mask))
                per_user_fold_metrics["mrr"].setdefault(uid, []).append(rm_f["mrr"])
                per_user_fold_metrics["hit@20"].setdefault(uid, []).append(rm_f["hit@20"])
                per_user_fold_metrics["recall@50"].setdefault(uid, []).append(rm_f["recall@50"])
                per_user_fold_metrics["ips_cold_ndcg@20"].setdefault(uid, []).append(ips_debiased_ndcg_at_k(top_f, tgts, ips_plays, k=20))
                if fold_sticky[j]:
                    per_user_fold_metrics["sticky_ndcg@20"].setdefault(uid, []).append(extended_rank_metrics(top_f, fold_sticky[j])["ndcg@20"])
                n_user_fold_evals += 1
            log.info("  strict 5-fold [%d/5] done: cum_eval_user_folds=%d", fi + 1, n_user_fold_evals)

        user_clustered_metrics = {
            k: [float(np.mean(vals)) for _u, vals in sorted(umap.items())]
            for k, umap in per_user_fold_metrics.items()
        }
        strict_5fold_audit = {
            "n_users": len(user_clustered_metrics["ndcg@20"]),
            "n_user_fold_evals": n_user_fold_evals,
            "ci_unit": "user_mean_across_folds",
            "candidate_pool": "full_unseen_artist",
            "max_per_artist": None,
            **{k: bootstrap_ci(v, n_boot=500, seed=seed) for k, v in user_clustered_metrics.items()},
        }
        log.info("strict 5-fold 0-play-artist audit: NDCG@20=%.4f ROC-AUC=%.4f PR-AUC=%.4f",
                 strict_5fold_audit["ndcg@20"]["mean"], strict_5fold_audit["roc_auc"]["mean"], strict_5fold_audit["pr_auc"]["mean"])

    # Save per-user cold NDCG@20 vectors for instant paired win-rate computation in Stage 5
    np.savez_compressed(bench_dir / "ug1k_per_user_cold.npz", **per_user_cold_1k)

    # 7. Commercial Streaming API Showdown on ALL 1,000 Underground Users
    api_coverage_audits: dict[str, dict] = {}
    win_rates_1k: dict[str, dict] = {}
    if run_commercial_apis:
        log.info("=== STAGE 5: Live Commercial Streaming API Showdown (All %d Underground Users) ===", U)
        api_res = score_and_audit_commercial_apis(
            bench_dir,
            corpus["catalog"],
            corpus["users"],
            corpus["t_train_items"],
            corpus["c_train_items"],
            corpus["r6_train_items"],
            [sp.seen_artists for sp in corpus["c_splits"]],
            [sp.test_tracks for sp in corpus["c_splits"]],
            arts,
            top_k_per_user=6,
            r6_seed=seed,
        )
        for api_name, payload in api_res.items():
            api_coverage_audits[api_name] = payload["coverage_audit"]
            res1k, pg1k, pt1k, pu1k = evaluate_ug1k_model(
                corpus, neutral_emb,
                temporal_scores=payload["temporal"], cold_scores=payload["cold"], r6_scores=payload["r6"],
                user_indices=None, is_sparse_api=True, n_boot=500, seed=seed,
            )
            models_1k[api_name] = res1k
            per_genre_1k[api_name] = pg1k
            per_tier_1k[api_name] = pt1k
            per_user_cold_1k[api_name] = pu1k
            cd = res1k["cold_unseen_artist"]
            log.info(
                "  [1000u] %-20s | cold=%.4f auc=%.4f pr=%.4f hit20=%.3f r50=%.4f r6=%.4f | seed_miss=%.1f%% test_unreached=%.1f%%",
                api_name, cd["ndcg@20"]["mean"], cd["roc_auc"]["mean"], cd["pr_auc"]["mean"],
                cd["hit@20"]["mean"], cd["recall@50"]["mean"], res1k["zero_play_cold_start"]["ndcg@20"]["mean"],
                payload["coverage_audit"]["seed_artists_miss_pct"],
                payload["coverage_audit"]["cold_test_tracks_missed_pct"],
            )

        for our_m in ("pure_audio_1track", "eigenrhythm_1track_rr", "eigenrhythm_maxdiv_cap1", "eigenrhythm_flagship_cap2", "eigenrhythm_peak_capNone"):
            if our_m not in per_user_cold_1k:
                continue
            win_rates_1k[our_m] = {}
            for api_name in ("tidal_v2_api", "ytm_radio_api", "deezer_radio_api"):
                if api_name in per_user_cold_1k:
                    win_rates_1k[our_m][api_name] = compute_win_rate(
                        per_user_cold_1k[our_m], per_user_cold_1k[api_name], n_boot=500, seed=seed
                    )

    # Assemble & write results_underground_1k.json
    cat_summary_p = bench_dir / "corpus_summary.json"
    cat_summary = json.loads(cat_summary_p.read_text()) if cat_summary_p.exists() else {}
    colab_meta_p = bench_dir / "embeddings_v2" / "colab_ug1k_run.json"
    colab_meta = json.loads(colab_meta_p.read_text()) if colab_meta_p.exists() else {}

    out = {
        "benchmark": "bench_underground_1k",
        "wall_seconds": round(time.time() - t_start, 1),
        "n_tracks": N,
        "n_unique_artists": A,
        "n_users": U,
        "n_api_eval_users": U,
        "max_tracks_per_artist_in_catalog": int(np.bincount(arts).max()),
        "cap2_is_noop": bool(int(np.bincount(arts).max()) <= 2),
        "art_coh_shrinkage_tau": 2.0,
        "ips_weights_source": "disjoint_external_lb",
        "r6_seen_artist_siblings_excluded": True,
        "external_lb_meta": ext_meta,
        "corpus_summary": cat_summary,
        "colab_extraction": colab_meta,
        "embedding_health": health,
        "all_views_passed_health": all(v.get("ok", False) for k, v in health.items() if k != "clap2_raw"),
        "tuned_betas": {"pure_audio_art_coh": beta_pa, "eigenrhythm_art_coh": best_beta},
        "models_1000_users": models_1k,
        "per_genre_1000_users": per_genre_1k,
        "per_popularity_tier_1000_users": per_tier_1k,
        "strict_5fold_0play_artist_audit": strict_5fold_audit,
        "commercial_api_coverage_audit": api_coverage_audits,
        "per_user_win_rates_1000": win_rates_1k,
    }
    res_p = bench_dir / "results_underground_1k.json"
    tmp_p = res_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=2))
    os.replace(tmp_p, res_p)
    log.info("saved full Phase 7b results to %s in %.1fm!", res_p, (time.time() - t_start) / 60.0)
    return out


def run_ug1k_stage45_merge(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    *,
    seed: int = 7,
    run_stage4: bool = True,
    run_stage5: bool = True,
) -> dict:
    """Fast Stage 4 (strict 5-fold 0-play-artist audit) and/or Stage 5 (full 1,000-user commercial API showdown
    + per-user win rates) merging cleanly into an existing `results_underground_1k.json`.
    """
    t0 = time.time()
    torch.set_num_threads(16)
    res_p = bench_dir / "results_underground_1k.json"
    out = json.loads(res_p.read_text())

    corpus = load_ug1k_corpus(bench_dir, r6_seed=seed)
    N, A, U = corpus["N"], corpus["A"], corpus["U"]
    arts = corpus["track_artist_id"]
    ext_npz = bench_dir / "external_lb_underground.npz"
    best_beta = float((out.get("tuned_betas") or {}).get("eigenrhythm_art_coh", 0.35))

    views, _, neutral_emb, dyn_w = build_ug1k_audio_views(bench_dir, seed=seed)
    EB_MIX = 0.50
    w_rank = 512 if N > 14_000 else 0

    def _make_v3_specs(cfs, rcfs, cfm, rcfm, pm):
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.16, w_csls=0.16, eb_prec=pm.get("cf_s")),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.08, w_local=0.04, w_csls=0.04, eb_prec=pm.get("cf_m")),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.08, w_local=0.04, w_csls=0.03, eb_prec=pm.get("mu_s")),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03, eb_prec=pm.get("mu_m")),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.04, w_local=0.02, eb_prec=pm.get("mert_s")),
            UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.03, w_local=0.02, eb_prec=pm.get("clap2_s")),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.01),
        ]

    # --- STAGE 4: Strict 5-Fold 0-Play-Artist Audit ---
    if run_stage4:
        log.info("=== STAGE 4 (MERGE): Strict 5-Fold 0-Play-Artist Audit (16 threads) ===")
        cf_inputs = [
            views["mu_s"], views["mu_m"], views["mu_st"],
            views["mert_s"], views["mert_m"], views["mert_std"],
            views["clap2_s"], views["clap2_m"], views["clap2_st"],
            views["omar_w"], views["omar_m"], dyn_w,
        ]
        anchor_idx = (0, 1, 3, 6)
        rng_f = np.random.default_rng(seed + 99)
        fold_buckets = np.array_split(rng_f.permutation(A), 5)
        metric_keys = ("ndcg@20", "roc_auc", "pr_auc", "mrr", "hit@20", "recall@50", "ips_cold_ndcg@20", "sticky_ndcg@20")
        per_user_fold_metrics: dict[str, dict[int, list[float]]] = {k: {} for k in metric_keys}
        n_user_fold_evals = 0

        for fi, f_arts in enumerate(fold_buckets):
            excl_a_set = {int(x) for x in f_arts}
            fold_train_track_mask = ~np.isin(arts, list(excl_a_set))
            ext_f = build_external_rdlae_fease_cf_pairs_and_svd(
                ext_npz, exclude_artist_ids=excl_a_set, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
                woodbury_rank=max(w_rank, 384), top_k_per_track=30, svd_dim=384, seed=seed + 200 + fi,
            )
            _, cf_f_raw = train_attentive_stats_cf_projector(
                cf_inputs, ext_f["pairs"], ext_f["weights"], arts,
                anchor_indices=anchor_idx, svd_target=ext_f["svd_target"], svd_mask=ext_f["svd_mask"],
                proj_dim=512, steps=1100, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed + 200 + fi,
            )
            cf_fs = _fit_inductive_pca_whiten(cf_f_raw, fold_train_track_mask, eps_ratio=0.005, power=0.5)
            cf_fm = _fit_inductive_pca_whiten(cf_f_raw, fold_train_track_mask, eps_ratio=0.04, power=0.5)
            r_cf_fs = _compute_inductive_csls(cf_fs, fold_train_track_mask, 20)
            r_cf_fm = _compute_inductive_csls(cf_fm, fold_train_track_mask, 20)
            pm_f = {
                "cf_s": fit_external_taste_precision(cf_fs, ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "cf_m": fit_external_taste_precision(cf_fm, ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
                "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, exclude_artist_ids=excl_a_set, max_users=20000, seed=seed + 200 + fi),
            }
            u_f = EigenRhythmUnifiedV3(_make_v3_specs(cf_fs, r_cf_fs, cf_fm, r_cf_fm, pm_f), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))

            fold_uids: list[int] = []
            fold_train_items, fold_train_recs, fold_seen_arts, fold_tgts, fold_sticky = [], [], [], [], []
            for uid, u in enumerate(corpus["users"]):
                tr_ev = [(ts, idx) for ts, idx in u.listens if int(arts[idx]) not in excl_a_set]
                te_tr = {idx for _, idx in u.listens if int(arts[idx]) in excl_a_set}
                if len(tr_ev) < 10 or not te_tr:
                    continue
                ti, tw, tr = _pack_events(tr_ev)
                fold_uids.append(uid)
                fold_train_items.append((ti.astype(np.int64), tw.astype(np.float32)))
                fold_train_recs.append(tr.astype(np.float32))
                fold_seen_arts.append({int(arts[idx]) for _, idx in tr_ev})
                fold_tgts.append(te_tr)
                pc = Counter(idx for _, idx in u.listens)
                fold_sticky.append({idx for idx in te_tr if pc[idx] >= 3})

            sc_f_eb, sc_f_art = u_f.score_components(fold_train_items, arts, user_recs=fold_train_recs, compute_artist_coherence=True)
            sc_f = combine_track_and_artist_coherence(sc_f_eb, sc_f_art, arts, beta=best_beta, tau=2.0)
            ips_plays = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
            for j, tgts in enumerate(fold_tgts):
                uid = fold_uids[j]
                seen_arr = np.fromiter(fold_seen_arts[j], dtype=np.int64, count=len(fold_seen_arts[j]))
                cand_pool = np.where(~np.isin(arts, seen_arr))[0]
                top_f = fast_rank_subset_artist_capped(sc_f[j], cand_pool, arts, top_k=100, max_per_artist=None)
                rm_f = extended_rank_metrics(top_f, tgts)
                ta = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
                pm_f_mask = np.isin(cand_pool, ta)
                per_user_fold_metrics["ndcg@20"].setdefault(uid, []).append(rm_f["ndcg@20"])
                per_user_fold_metrics["roc_auc"].setdefault(uid, []).append(fast_roc_auc(sc_f[j, cand_pool], pm_f_mask))
                per_user_fold_metrics["pr_auc"].setdefault(uid, []).append(fast_pr_auc(sc_f[j, cand_pool], pm_f_mask))
                per_user_fold_metrics["mrr"].setdefault(uid, []).append(rm_f["mrr"])
                per_user_fold_metrics["hit@20"].setdefault(uid, []).append(rm_f["hit@20"])
                per_user_fold_metrics["recall@50"].setdefault(uid, []).append(rm_f["recall@50"])
                per_user_fold_metrics["ips_cold_ndcg@20"].setdefault(uid, []).append(ips_debiased_ndcg_at_k(top_f, tgts, ips_plays, k=20))
                if fold_sticky[j]:
                    per_user_fold_metrics["sticky_ndcg@20"].setdefault(uid, []).append(extended_rank_metrics(top_f, fold_sticky[j])["ndcg@20"])
                n_user_fold_evals += 1
            log.info("  strict 5-fold [%d/5] done (%.1fm): cum_eval_user_folds=%d", fi + 1, (time.time() - t0) / 60.0, n_user_fold_evals)

        user_clustered_metrics = {
            k: [float(np.mean(vals)) for _u, vals in sorted(umap.items())]
            for k, umap in per_user_fold_metrics.items()
        }
        out = json.loads(res_p.read_text())
        out["strict_5fold_0play_artist_audit"] = {
            "n_users": len(user_clustered_metrics["ndcg@20"]),
            "n_user_fold_evals": n_user_fold_evals,
            "ci_unit": "user_mean_across_folds",
            "candidate_pool": "full_unseen_artist",
            "max_per_artist": None,
            **{k: bootstrap_ci(v, n_boot=500, seed=seed) for k, v in user_clustered_metrics.items()},
        }
        tmp_p = res_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(out, indent=2))
        os.replace(tmp_p, res_p)
        log.info(
            "Stage 4 5-fold audit saved in %.1fm: NDCG@20=%.4f ROC-AUC=%.4f",
            (time.time() - t0) / 60.0,
            out["strict_5fold_0play_artist_audit"]["ndcg@20"]["mean"],
            out["strict_5fold_0play_artist_audit"]["roc_auc"]["mean"],
        )

    # --- STAGE 5: Full ALL-1,000-User Commercial Streaming API Showdown & Win Rates ---
    if run_stage5:
        log.info("=== STAGE 5 (MERGE): Full %d-User Commercial Streaming API Showdown & Win Rates ===", U)
        all_users = corpus["users"]
        c_items = corpus["c_train_items"]

        pu_cache_p = bench_dir / "ug1k_per_user_cold.npz"
        if not pu_cache_p.exists():
            raise FileNotFoundError(f"Missing {pu_cache_p}; run core eval before --stage5-only")
        with np.load(pu_cache_p, allow_pickle=False) as d_pu:
            per_user_cold_1k: dict[str, np.ndarray] = {k: np.asarray(d_pu[k], dtype=np.float64) for k in d_pu.files}

        api_res = score_and_audit_commercial_apis(
            bench_dir,
            corpus["catalog"],
            all_users,
            corpus["t_train_items"],
            c_items,
            corpus["r6_train_items"],
            [sp.seen_artists for sp in corpus["c_splits"]],
            [sp.test_tracks for sp in corpus["c_splits"]],
            arts,
            top_k_per_user=6,
            r6_seed=seed,
        )
        out = json.loads(res_p.read_text())
        models_1k = dict(out.get("models_1000_users") or {})
        per_genre_1k = dict(out.get("per_genre_1000_users") or {})
        per_tier_1k = dict(out.get("per_popularity_tier_1000_users") or {})
        api_coverage_audits: dict[str, dict] = {}

        for api_name, payload in api_res.items():
            api_coverage_audits[api_name] = payload["coverage_audit"]
            res1k, pg1k, pt1k, pu1k = evaluate_ug1k_model(
                corpus, neutral_emb,
                temporal_scores=payload["temporal"], cold_scores=payload["cold"], r6_scores=payload["r6"],
                user_indices=None, is_sparse_api=True, n_boot=500, seed=seed,
            )
            models_1k[api_name] = res1k
            per_genre_1k[api_name] = pg1k
            per_tier_1k[api_name] = pt1k
            per_user_cold_1k[api_name] = pu1k
            cd = res1k["cold_unseen_artist"]
            log.info(
                "  [1000u] %-20s | cold=%.4f auc=%.4f pr=%.4f hit20=%.3f r50=%.4f r6=%.4f | seed_miss=%.1f%% test_unreached=%.1f%%",
                api_name, cd["ndcg@20"]["mean"], cd["roc_auc"]["mean"], cd["pr_auc"]["mean"],
                cd["hit@20"]["mean"], cd["recall@50"]["mean"], res1k["zero_play_cold_start"]["ndcg@20"]["mean"],
                payload["coverage_audit"]["seed_artists_miss_pct"],
                payload["coverage_audit"]["cold_test_tracks_missed_pct"],
            )

        win_rates_1k: dict[str, dict] = {}
        for our_m in ("pure_audio_1track", "eigenrhythm_1track_rr", "eigenrhythm_maxdiv_cap1", "eigenrhythm_flagship_cap2", "eigenrhythm_peak_capNone"):
            if our_m not in per_user_cold_1k:
                continue
            win_rates_1k[our_m] = {}
            for api_name in ("tidal_v2_api", "ytm_radio_api", "deezer_radio_api"):
                win_rates_1k[our_m][api_name] = compute_win_rate(
                    per_user_cold_1k[our_m], per_user_cold_1k[api_name], n_boot=500, seed=seed
                )

        out["n_api_eval_users"] = U
        out["models_1000_users"] = models_1k
        out["per_genre_1000_users"] = per_genre_1k
        out["per_popularity_tier_1000_users"] = per_tier_1k
        out["commercial_api_coverage_audit"] = api_coverage_audits
        out["per_user_win_rates_1000"] = win_rates_1k
        tmp_p = res_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(out, indent=2))
        os.replace(tmp_p, res_p)
        log.info("Stage 5 full 1,000-user commercial API showdown & win rates saved to %s (%.1fm)", res_p, (time.time() - t0) / 60.0)

    return out


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 7b 1,000-user underground discovery benchmark")
    ap.add_argument("--dir", default=str(DEFAULT_BENCH_DIR))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-5fold", action="store_true")
    ap.add_argument("--skip-apis", action="store_true")
    ap.add_argument("--resume-stage45", action="store_true")
    ap.add_argument("--stage4-only", action="store_true")
    ap.add_argument("--stage5-only", action="store_true")
    args = ap.parse_args()
    if args.stage4_only:
        run_ug1k_stage45_merge(Path(args.dir), seed=args.seed, run_stage4=True, run_stage5=False)
    elif args.stage5_only:
        run_ug1k_stage45_merge(Path(args.dir), seed=args.seed, run_stage4=False, run_stage5=True)
    elif args.resume_stage45:
        run_ug1k_stage45_merge(Path(args.dir), seed=args.seed, run_stage4=True, run_stage5=True)
    else:
        run_ug1k_benchmark(
            Path(args.dir),
            seed=args.seed,
            run_strict_5fold_audit=not args.skip_5fold,
            run_commercial_apis=not args.skip_apis,
        )


if __name__ == "__main__":
    main()
