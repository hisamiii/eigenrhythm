"""Phase 6b Frontier Benchmark Suite: YTM Radio, Tidal v2, Hybrid Audio-EASE^R, Multimodal HSTU & Regime 6.

Strictly read-only on `corpus.sqlite`, `embeddings_v2/*`, `non_audio_cache.npz`, and `results.json`.
Writes results exclusively to `data/bench_p6/results_p6b.json` matching the `results.json` schema
with 95% user-level bootstrap CIs, per-genre slices, and Regime 6 (`zero_play_cold_start`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.api_cache import map_deezer_scores, map_lb_cf_scores
from eigenrhythm.bench.baselines import (
    EASERModel,
    score_exp_centroid_session,
    score_frozen_knn,
    train_sasrec,
    tune_easer_l2,
)
from eigenrhythm.bench.eval_suite import (
    UserData,
    bootstrap_ci,
    diversity_and_calibration_metrics,
    fast_roc_auc,
    fit_catalog_taste_clusters,
    make_cold_artist_split,
    make_session_samples,
    make_temporal_split,
    rank_metrics_from_top,
)
from eigenrhythm.bench.frontier_apis import (
    CatalogMatcher,
    make_zero_play_holdout,
    map_tidal_scores,
    map_ytm_plus_related_scores,
    map_ytm_scores,
)
from eigenrhythm.bench.frontier_models import (
    HybridAudioEASER,
    pca_whiten_embeddings,
    train_multimodal_hstu,
    tune_hybrid_audio_easer,
)

log = logging.getLogger(__name__)


def load_p6b_corpus_readonly(
    bench_dir: Path,
    *,
    min_matched_listens: int = 80,
    min_matched_tracks: int = 35,
    min_matched_artists: int = 15,
) -> dict:
    """Strictly read-only loader aligned to `embeddings_v2/keys.json` (10,247 tracks, 258 users)."""
    v2_dir = bench_dir / "embeddings_v2"
    keys = json.loads((v2_dir / "keys.json").read_text())
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    N = len(keys)

    db_uri = f"file:{(bench_dir / 'corpus.sqlite').resolve()}?mode=ro"
    con = sqlite3.connect(db_uri, uri=True)
    con.row_factory = sqlite3.Row

    cat_meta: list[dict] = [None] * N  # type: ignore[list-item]
    for r in con.execute(
        "SELECT track_id, norm_artist, norm_title, artist, title, recording_mbid, artist_mbid, "
        "deezer_track_id, deezer_artist_id, selection_tier FROM catalog_tracks WHERE chunk_status='ok'"
    ):
        idx = tid_to_idx.get(int(r["track_id"]))
        if idx is not None:
            cat_meta[idx] = dict(r)
    assert all(m is not None for m in cat_meta), "catalog metadata mismatch with v2 keys.json"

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

    # Read-only memmapped audio arrays needed for neutral diversity space + MuQ-MuLan models
    omar_temporal = np.load(v2_dir / "omar_temporal.npy", mmap_mode="r")
    mulan = np.load(v2_dir / "mulan.npy", mmap_mode="r")

    # Neutral frozen audio space matching `PrecomputedCatalogTensors.anchor_audio` bit-for-bit
    om_pooled = np.asarray(omar_temporal, dtype=np.float32).mean(axis=(1, 2, 3))  # (N, 1024)
    om_p_n = (om_pooled - om_pooled.mean(axis=0, keepdims=True)) / (om_pooled.std(axis=0, keepdims=True) + 1e-6)
    om_p_n /= np.linalg.norm(om_p_n, axis=1, keepdims=True) + 1e-8

    mu_pooled = np.asarray(mulan, dtype=np.float32).mean(axis=1)  # (N, 512)
    mu_raw = (mu_pooled / (np.linalg.norm(mu_pooled, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    neutral_emb = np.concatenate([om_p_n, mu_raw], axis=1)
    neutral_emb /= np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8
    neutral_emb = neutral_emb.astype(np.float32)

    # Read-only API caches
    api_dir = bench_dir / "api_cache"
    def _load_json(name: str) -> dict:
        p = api_dir / name
        return json.loads(p.read_text()) if p.exists() else {}

    return {
        "N": N,
        "users": users,
        "catalog": cat_meta,
        "track_artist_id": track_artist_id,
        "mulan_raw": mu_raw,
        "neutral_emb": neutral_emb,
        "lb_art_cache": _load_json("lb_similar_artists.json"),
        "lb_rec_cache": _load_json("lb_similar_recordings.json"),
        "dz_cache": _load_json("deezer_artist_recs.json"),
        "ytm_cache": _load_json("ytm_radio_cache.json"),
        "tidal_cache": _load_json("tidal_v2_cache.json"),
    }


def _events_to_log1p_weights(events: list[tuple[int, int]]) -> dict[int, float]:
    counts: dict[int, int] = {}
    for _, idx in events:
        counts[idx] = counts.get(idx, 0) + 1
    return {k: math.log1p(v) for k, v in counts.items()}


def dedupe_ranked_by_deezer_track_id(
    ranked_indices: np.ndarray,
    deezer_track_ids: Sequence[int | None] | np.ndarray | None,
    *,
    top_k: int | None = None,
) -> np.ndarray:
    """Deduplicate bit-identical preview tracks sharing a positive `deezer_track_id` in ranked order (P1-5)."""
    arr = np.asarray(ranked_indices, dtype=np.int64)
    if len(arr) == 0 or deezer_track_ids is None:
        return arr[:top_k] if top_k is not None else arr
    seen_dz: set[int] = set()
    kept: list[int] = []
    limit = int(top_k) if top_k is not None else len(arr)
    for ti in arr.tolist():
        dz = deezer_track_ids[ti] if 0 <= ti < len(deezer_track_ids) else None
        if dz is not None:
            try:
                dz_i = int(dz)
            except (TypeError, ValueError):
                dz_i = 0
            if dz_i > 0:
                if dz_i in seen_dz:
                    continue
                seen_dz.add(dz_i)
        kept.append(ti)
        if len(kept) >= limit:
            break
    return np.asarray(kept, dtype=np.int64)


def rank_subset_tiebreak(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    *,
    top_k: int = 100,
    seed: int = 7,
    deezer_track_ids: Sequence[int | None] | np.ndarray | None = None,
) -> np.ndarray:
    """Rank `candidate_indices` descending by `scores` with deterministic random tie-breaking.

    Prevents flat-zero scores (e.g. `popularity` and `ease_r` on strictly 0-play Regime 6 tracks)
    from leaking catalog `track_id` insertion order via index-order tie-breaking, and optionally
    deduplicates bit-identical `deezer_track_id` previews so duplicates never consume multiple Top-K slots.
    """
    n = len(candidate_indices)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    sc = scores[candidate_indices]
    rng = np.random.default_rng(seed)
    tie_key = rng.random(n)
    order = np.lexsort((tie_key, -sc))
    ranked = candidate_indices[order]
    if deezer_track_ids is not None:
        return dedupe_ranked_by_deezer_track_id(ranked, deezer_track_ids, top_k=min(top_k, n))
    return ranked[: min(top_k, n)]


def evaluate_zero_play_cold_start(
    r6_scores: dict[str, np.ndarray],
    r6_test_tracks: list[set[int]],
    held_indices: np.ndarray,
    users: list[UserData],
    external_history_models: set[str],
    *,
    seed: int = 7,
) -> tuple[dict[str, dict], dict[str, dict[str, dict]]]:
    """Evaluate Regime 6 (`zero_play_cold_start`) across all models with 95% bootstrap CIs + per-genre."""
    genres = sorted({u.genre_bucket for u in users})
    out: dict[str, dict] = {}
    per_genre: dict[str, dict[str, dict]] = {g: {} for g in genres}

    for mname, sc_mat in r6_scores.items():
        ndcgs: list[float] = []
        recs: list[float] = []
        aucs: list[float] = []
        g_nd: dict[str, list[float]] = {g: [] for g in genres}
        g_auc: dict[str, list[float]] = {g: [] for g in genres}

        for ui, u in enumerate(users):
            tgts = r6_test_tracks[ui]
            if not tgts:
                continue
            sc = sc_mat[ui]
            top = rank_subset_tiebreak(sc, held_indices, top_k=100, seed=seed + ui * 31)
            rm = rank_metrics_from_top(top, tgts, k_ndcg=20, k_rec=50)
            pos_m = np.array([int(idx) in tgts for idx in held_indices], dtype=bool)
            auc = fast_roc_auc(sc[held_indices], pos_m)

            ndcgs.append(rm["ndcg"])
            recs.append(rm["recall"])
            aucs.append(auc)
            g_nd[u.genre_bucket].append(rm["ndcg"])
            g_auc[u.genre_bucket].append(auc)

        out[mname] = {
            "ndcg@20": bootstrap_ci(ndcgs),
            "recall@50": bootstrap_ci(recs),
            "roc_auc": bootstrap_ci(aucs),
            "uses_external_play_history": mname in external_history_models,
        }
        for g in genres:
            per_genre[g][mname] = {
                "r6_ndcg@20": bootstrap_ci(g_nd[g]),
                "r6_roc_auc": bootstrap_ci(g_auc[g]),
            }

    return out, per_genre


def run_phase6b_benchmark(
    bench_dir: Path,
    *,
    hstu_epochs: int = 12,
    sasrec_r6_epochs: int = 12,
    device: str = "cpu",
    seed: int = 7,
) -> dict:
    """Execute the complete Phase 6b frontier benchmark and save `results_p6b.json`."""
    t0 = time.time()
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 8) // 2)))

    data = load_p6b_corpus_readonly(bench_dir)
    N: int = data["N"]
    users: list[UserData] = data["users"]
    U = len(users)
    cat_meta: list[dict] = data["catalog"]
    track_artist_id: np.ndarray = data["track_artist_id"]
    mulan_raw: np.ndarray = data["mulan_raw"]
    neutral_emb: np.ndarray = data["neutral_emb"]
    log.info("Phase 6b loaded: U=%d users, N=%d tracks, A=%d artists", U, N, int(track_artist_id.max() + 1))

    # 1. Exact 258-user splits from eval_suite.py + Regime 6 deterministic 20% global track holdout (seed=7)
    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + i) for i, u in enumerate(users)]
    sess_cases = [
        make_session_samples(u.listens, t_splits[i].cutoff_ts, track_artist_id, max_len=12, session_gap_s=1800)
        for i, u in enumerate(users)
    ]

    held_r6_set = make_zero_play_holdout(N, holdout_frac=0.20, seed=seed)
    held_r6_arr = np.array(sorted(held_r6_set), dtype=np.int64)
    r6_train_events: list[list[tuple[int, int]]] = []
    r6_test_tracks: list[set[int]] = []
    for u in users:
        tr = [(ts, idx) for ts, idx in u.listens if idx not in held_r6_set]
        te = {idx for _, idx in u.listens if idx in held_r6_set}
        r6_train_events.append(tr)
        r6_test_tracks.append(te)

    # Strict zero-leakage assertions across all splits
    for ui in range(U):
        tsp, csp = t_splits[ui], c_splits[ui]
        if tsp.train_events and tsp.test_events:
            assert max(t for t, _ in tsp.train_events) < min(t for t, _ in tsp.test_events)
        assert tsp.new_test_tracks.isdisjoint(tsp.train_tracks)
        assert csp.seen_artists.isdisjoint(csp.held_out_artists)
        assert all(idx not in held_r6_set for _, idx in r6_train_events[ui])
        assert all(idx in held_r6_set for idx in r6_test_tracks[ui])

    # Build interaction matrices X_temp, X_cold, X_r6
    X_temp = np.zeros((U, N), dtype=np.float32)
    X_cold = np.zeros((U, N), dtype=np.float32)
    X_r6 = np.zeros((U, N), dtype=np.float32)
    train_user_pop = np.zeros(N, dtype=np.int64)
    train_play_pop = np.zeros(N, dtype=np.float32)

    for ui in range(U):
        for idx, w in _events_to_log1p_weights(t_splits[ui].train_events).items():
            X_temp[ui, idx] = w
            train_user_pop[idx] += 1
            train_play_pop[idx] += w
        for idx, w in _events_to_log1p_weights(c_splits[ui].train_events).items():
            X_cold[ui, idx] = w
        for idx, w in _events_to_log1p_weights(r6_train_events[ui]).items():
            X_r6[ui, idx] = w

    assert (X_r6[:, held_r6_arr] == 0.0).all(), "Regime 6 zero-play leakage detected in X_r6!"

    pop_score = train_user_pop.astype(np.float32) + 0.01 * train_play_pop
    pop_median = float(np.median(pop_score))
    long_tail_mask = pop_score <= pop_median
    all_indices = np.arange(N, dtype=np.int64)

    # Neutral taste clusters matching eval_suite.py identically
    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)
    user_cluster_dists: list[np.ndarray] = []
    for ui in range(U):
        p = np.zeros(K_CLUSTERS, dtype=np.float64)
        for _, idx in t_splits[ui].train_events:
            p[int(cluster_ids[idx])] += 1.0
        p /= max(p.sum(), 1.0)
        user_cluster_dists.append(p)

    # 2. Unsupervised PCA-whitening of MuQ-MuLan (zero user labels; eps_ratio=0.002 selected on internal 85/15 val)
    log.info("computing unsupervised PCA-whitened MuQ-MuLan embeddings...")
    mulan_pca = pca_whiten_embeddings(mulan_raw, eps_ratio=0.002, power=0.5)

    # 3. Load read-only EASE^R tuned L2 & cached temporal/cold scores if available
    best_l2 = 150.0
    cached_easer_t = None
    cached_easer_c = None
    na_p = bench_dir / "non_audio_cache.npz"
    if na_p.exists():
        with np.load(na_p, allow_pickle=False) as d:
            want_tids = np.array([int(m["track_id"]) for m in cat_meta], dtype=np.int64)
            want_unames = np.array([u.user_name for u in users])
            if np.array_equal(d["track_ids"], want_tids) and np.array_equal(d["user_names"], want_unames):
                best_l2 = float(d["easer_tuned_l2"])
                cached_easer_t = np.array(d["ease_r_t"], dtype=np.float32)
                cached_easer_c = np.array(d["ease_r_c"], dtype=np.float32)
                log.info("reused read-only EASE^R L2=%.1f and cached temporal/cold scores", best_l2)

    # Internal pre-cutoff 85/15 split for strictly leak-free hyperparameter tuning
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

    if cached_easer_t is None or cached_easer_c is None:
        best_l2, _ = tune_easer_l2(X_int_tr, int_val_tgts, int_tr_seen)
        cached_easer_t = EASERModel(l2_reg=best_l2).fit(X_temp).predict_all(X_temp)
        cached_easer_c = EASERModel(l2_reg=best_l2).fit(X_cold).predict_all(X_cold)

    # 4. Tune & fit Hybrid Audio-EASE^R across Temporal, Cold-Artist, and Regime 6
    log.info("tuning Hybrid Audio-EASE^R on internal pre-cutoff validation split...")
    hyb_cfg, hyb_tune_info = tune_hybrid_audio_easer(
        X_int_tr, mulan_pca, int_val_tgts, int_tr_seen, easer_l2=best_l2, seed=seed,
    )
    log.info("Hybrid Audio-EASE^R tuned: %s", hyb_tune_info["best_weights"])

    hyb_t = HybridAudioEASER(hyb_cfg).fit_predict(X_temp, mulan_pca, precomputed_cf_scores=cached_easer_t)
    hyb_c = HybridAudioEASER(hyb_cfg).fit_predict(X_cold, mulan_pca, precomputed_cf_scores=cached_easer_c)

    # Regime 6 EASE^R & Hybrid Audio-EASE^R (strictly fit on X_r6 with 0 plays on held-out 20% tracks!)
    log.info("fitting Regime 6 zero-play EASE^R & Hybrid Audio-EASE^R...")
    easer_r6_scores = EASERModel(l2_reg=best_l2).fit(X_r6).predict_all(X_r6)
    assert np.allclose(easer_r6_scores[:, held_r6_arr], 0.0, atol=1e-6), "EASE^R must output 0 on 0-play items"
    hyb_r6 = HybridAudioEASER(hyb_cfg).fit_predict(X_r6, mulan_pca, precomputed_cf_scores=easer_r6_scores)

    # Regime 6 SASRec (strictly trained on r6_train_events!)
    log.info("training Regime 6 zero-play SASRec (%d epochs)...", sasrec_r6_epochs)
    seq_r6_ids = [[idx for _, idx in ev] for ev in r6_train_events]
    sasrec_r6 = train_sasrec(seq_r6_ids, N, epochs=sasrec_r6_epochs, device=device, seed=seed + 2)
    sasrec_r6_scores = sasrec_r6.score_prefixes(seq_r6_ids, device=device)

    # 5. Train Multimodal HSTU across Temporal, Cold-Artist, and Regime 6
    log.info("training Multimodal HSTU (temporal, %d epochs)...", hstu_epochs)
    hstu_temp = train_multimodal_hstu(
        [sp.train_events for sp in t_splits],
        mulan_pca,
        epochs=hstu_epochs,
        id_dropout=0.25,
        device=device,
        seed=seed,
    )
    hstu_t_scores = hstu_temp.score_event_prefixes([sp.train_events for sp in t_splits], device=device)

    # Flatten session prefixes for Multimodal HSTU Regime 4 evaluation
    flat_sess_prefixes: list[list[tuple[int, int]]] = []
    flat_sess_map: list[tuple[int, int]] = []
    for ui, cases in enumerate(sess_cases):
        for ci, case in enumerate(cases):
            flat_sess_prefixes.append(case.prefix_events)
            flat_sess_map.append((ui, ci))
    hstu_sess_logits = hstu_temp.score_event_prefixes(flat_sess_prefixes, device=device)
    hstu_sess_lookup = {flat_sess_map[i]: hstu_sess_logits[i] for i in range(len(flat_sess_map))}

    log.info("training Multimodal HSTU (cold_unseen_artist, %d epochs)...", hstu_epochs)
    hstu_cold = train_multimodal_hstu(
        [sp.train_events for sp in c_splits],
        mulan_pca,
        epochs=hstu_epochs,
        id_dropout=0.25,
        device=device,
        seed=seed + 1,
    )
    hstu_c_scores = hstu_cold.score_event_prefixes([sp.train_events for sp in c_splits], device=device)

    log.info("training Multimodal HSTU (zero_play_cold_start, %d epochs)...", hstu_epochs)
    hstu_r6 = train_multimodal_hstu(
        r6_train_events,
        mulan_pca,
        epochs=hstu_epochs,
        id_dropout=0.25,
        device=device,
        seed=seed + 2,
    )
    hstu_r6_scores = hstu_r6.score_event_prefixes(r6_train_events, device=device)

    # 6. Score Frozen MuQ-MuLan (raw & PCA-whitened) + External APIs (YTM, Tidal, Deezer, LB CF)
    log.info("scoring frozen MuQ-MuLan (raw + PCA-whitened) and frontier APIs (YTM, Tidal, Deezer, LB CF)...")
    ytm_cache = data["ytm_cache"]
    tidal_cache = data["tidal_cache"]
    dz_cache = data["dz_cache"]
    lb_art = data["lb_art_cache"]
    lb_rec = data["lb_rec_cache"]

    ytm_matcher = CatalogMatcher(cat_meta)
    tidal_matcher = CatalogMatcher(cat_meta, isrc_by_track_id=tidal_cache.get("isrc_by_track_id") or {})

    mu_pca_t = np.zeros((U, N), dtype=np.float32)
    mu_pca_c = np.zeros((U, N), dtype=np.float32)
    mu_pca_r6 = np.zeros((U, N), dtype=np.float32)
    mu_raw_r6 = np.zeros((U, N), dtype=np.float32)

    ytm_t = np.zeros((U, N), dtype=np.float32)
    ytm_c = np.zeros((U, N), dtype=np.float32)
    ytm_r6 = np.zeros((U, N), dtype=np.float32)

    ytm_rel_t = np.zeros((U, N), dtype=np.float32)
    ytm_rel_c = np.zeros((U, N), dtype=np.float32)
    ytm_rel_r6 = np.zeros((U, N), dtype=np.float32)

    tidal_t = np.zeros((U, N), dtype=np.float32)
    tidal_c = np.zeros((U, N), dtype=np.float32)
    tidal_r6 = np.zeros((U, N), dtype=np.float32)

    dz_r6 = np.zeros((U, N), dtype=np.float32)
    lb_r6 = np.zeros((U, N), dtype=np.float32)

    for ui in range(U):
        wt_t = _events_to_log1p_weights(t_splits[ui].train_events)
        wt_c = _events_to_log1p_weights(c_splits[ui].train_events)
        wt_r6 = _events_to_log1p_weights(r6_train_events[ui])

        mu_pca_t[ui] = score_frozen_knn(mulan_pca, wt_t)
        mu_pca_c[ui] = score_frozen_knn(mulan_pca, wt_c)
        mu_pca_r6[ui] = score_frozen_knn(mulan_pca, wt_r6)
        mu_raw_r6[ui] = score_frozen_knn(mulan_raw, wt_r6)

        for ti, sc in map_ytm_scores(wt_t, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_t[ui, ti] = sc
        for ti, sc in map_ytm_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_c[ui, ti] = sc
        for ti, sc in map_ytm_scores(wt_r6, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_r6[ui, ti] = sc

        for ti, sc in map_ytm_plus_related_scores(wt_t, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_rel_t[ui, ti] = sc
        for ti, sc in map_ytm_plus_related_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_rel_c[ui, ti] = sc
        for ti, sc in map_ytm_plus_related_scores(wt_r6, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_rel_r6[ui, ti] = sc

        for ti, sc in map_tidal_scores(wt_t, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            tidal_t[ui, ti] = sc
        for ti, sc in map_tidal_scores(wt_c, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            tidal_c[ui, ti] = sc
        for ti, sc in map_tidal_scores(wt_r6, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            tidal_r6[ui, ti] = sc

        for ti, sc in map_deezer_scores(wt_r6, cat_meta, dz_cache).items():
            dz_r6[ui, ti] = sc
        for ti, sc in map_lb_cf_scores(wt_r6, cat_meta, lb_art, lb_rec).items():
            lb_r6[ui, ti] = sc

    # 7. Evaluate Regimes 1, 2, 3, and 5 for all Phase 6b models (matching eval_suite.py schema)
    p6b_temporal = {
        "frozen_muq_mulan_pca_whitened": mu_pca_t,
        "ytm_radio_api": ytm_t,
        "ytm_radio_plus_related_api": ytm_rel_t,
        "tidal_v2_api": tidal_t,
        "hybrid_audio_easer": hyb_t,
        "multimodal_hstu": hstu_t_scores,
    }
    p6b_cold = {
        "frozen_muq_mulan_pca_whitened": mu_pca_c,
        "ytm_radio_api": ytm_c,
        "ytm_radio_plus_related_api": ytm_rel_c,
        "tidal_v2_api": tidal_c,
        "hybrid_audio_easer": hyb_c,
        "multimodal_hstu": hstu_c_scores,
    }

    genres = sorted({u.genre_bucket for u in users})
    results_by_model: dict[str, dict] = {}
    per_genre_results: dict[str, dict[str, dict]] = {g: {} for g in genres}

    for mname, sc_t_mat in p6b_temporal.items():
        sc_c_mat = p6b_cold[mname]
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
            tsp, csp = t_splits[ui], c_splits[ui]
            sc_t, sc_c = sc_t_mat[ui], sc_c_mat[ui]

            # Regime 1: overall_chrono
            if tsp.overall_test_tracks:
                rm = rank_metrics_from_top(
                    rank_subset_tiebreak(sc_t, all_indices, top_k=100, seed=seed + ui * 31 + 1),
                    tsp.overall_test_tracks,
                )
                m_overall["ndcg@20"].append(rm["ndcg"])
                m_overall["recall@50"].append(rm["recall"])
                m_overall["mrr"].append(rm["mrr"])
                g_track[g]["overall_ndcg@20"].append(rm["ndcg"])

            # Regime 2: chrono_new
            unheard_mask = np.ones(N, dtype=bool)
            if tsp.train_tracks:
                unheard_mask[list(tsp.train_tracks)] = False
            unheard_idx = np.where(unheard_mask)[0]
            top_new = rank_subset_tiebreak(sc_t, unheard_idx, top_k=100, seed=seed + ui * 31 + 2)

            if tsp.new_test_tracks:
                rm_n = rank_metrics_from_top(top_new, tsp.new_test_tracks)
                m_new["ndcg@20"].append(rm_n["ndcg"])
                m_new["recall@50"].append(rm_n["recall"])
                m_new["mrr"].append(rm_n["mrr"])
                g_track[g]["new_ndcg@20"].append(rm_n["ndcg"])

                lt_targets = {ti for ti in tsp.new_test_tracks if long_tail_mask[ti]}
                if lt_targets:
                    lt_unheard = unheard_idx[long_tail_mask[unheard_idx]]
                    rm_lt = rank_metrics_from_top(
                        rank_subset_tiebreak(sc_t, lt_unheard, top_k=50, seed=seed + ui * 31 + 3),
                        lt_targets,
                    )
                    m_lt_div["long_tail_ndcg@20"].append(rm_lt["ndcg"])
                    g_track[g]["lt_ndcg@20"].append(rm_lt["ndcg"])

            # Regime 5: Diversity & Calibration
            dc = diversity_and_calibration_metrics(
                top_new[:20], track_artist_id, neutral_emb, train_user_pop, U, cluster_ids, user_cluster_dists[ui],
            )
            m_lt_div["novelty@20"].append(dc["novelty"])
            m_lt_div["ild@20"].append(dc["ild"])
            m_lt_div["unique_artists@20"].append(dc["unique_artists"])
            m_lt_div["calibration_kl@20"].append(dc["calibration_kl"])

            # Regime 3: cold_unseen_artist
            if csp.test_tracks:
                cand_c = np.where(np.array([int(a) not in csp.seen_artists for a in track_artist_id], dtype=bool))[0]
                top_c = rank_subset_tiebreak(sc_c, cand_c, top_k=100, seed=seed + ui * 31 + 4)
                rm_c = rank_metrics_from_top(top_c, csp.test_tracks)
                pos_m = np.array([int(idx) in csp.test_tracks for idx in cand_c], dtype=bool)
                auc_c = fast_roc_auc(sc_c[cand_c], pos_m)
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

    # 8. Evaluate Regime 4 (`session_next_cross_artist`) for Phase 6b models
    sess_models = [
        "frozen_muq_mulan_pca_whitened_session",
        "hybrid_audio_easer",
        "multimodal_hstu",
    ]
    sess_hits: dict[str, list[float]] = {m: [] for m in sess_models}
    sess_mrrs: dict[str, list[float]] = {m: [] for m in sess_models}
    for ui, cases in enumerate(sess_cases):
        if not cases:
            continue
        uh = {m: [] for m in sess_models}
        um = {m: [] for m in sess_models}
        for ci, case in enumerate(cases):
            same_prev_art = track_artist_id == case.prev_artist_id
            tgt = case.target_idx
            cands = {
                "frozen_muq_mulan_pca_whitened_session": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, mulan_pca, mu_pca_t[ui], blend_alpha=0.55,
                ),
                "hybrid_audio_easer": hyb_t[ui],
                "multimodal_hstu": hstu_sess_lookup[(ui, ci)],
            }
            for m, sc in cands.items():
                rank = int(((sc > float(sc[tgt])) & (~same_prev_art)).sum()) + 1
                uh[m].append(1.0 if rank <= 20 else 0.0)
                um[m].append(1.0 / rank)
        for m in sess_models:
            sess_hits[m].append(float(np.mean(uh[m])))
            sess_mrrs[m].append(float(np.mean(um[m])))

    session_results = {
        m: {"hit@20": bootstrap_ci(sess_hits[m]), "mrr": bootstrap_ci(sess_mrrs[m])}
        for m in sess_models
    }

    # 9. Evaluate Regime 6 (`zero_play_cold_start`)
    r6_pop = (X_r6 > 0).sum(axis=0).astype(np.float32) + 0.01 * X_r6.sum(axis=0)
    r6_scores = {
        "popularity": np.broadcast_to(r6_pop[None, :], (U, N)),
        "ease_r": easer_r6_scores,
        "sasrec": sasrec_r6_scores,
        "frozen_muq_mulan": mu_raw_r6,
        "frozen_muq_mulan_pca_whitened": mu_pca_r6,
        "hybrid_audio_easer": hyb_r6,
        "multimodal_hstu": hstu_r6_scores,
        "listenbrainz_cf_api": lb_r6,
        "deezer_radio_api": dz_r6,
        "ytm_radio_api": ytm_r6,
        "ytm_radio_plus_related_api": ytm_rel_r6,
        "tidal_v2_api": tidal_r6,
    }
    ext_models = {
        "listenbrainz_cf_api",
        "deezer_radio_api",
        "ytm_radio_api",
        "ytm_radio_plus_related_api",
        "tidal_v2_api",
    }
    r6_results, r6_per_genre = evaluate_zero_play_cold_start(
        r6_scores, r6_test_tracks, held_r6_arr, users, ext_models, seed=seed,
    )

    # API cache diagnostics
    ytm_seed_count = sum(1 for k in ytm_cache if k != "related_artists")
    ytm_nonempty = sum(1 for k, v in ytm_cache.items() if k != "related_artists" and isinstance(v, dict) and v.get("radio"))
    ytm_rel_map = ytm_cache.get("related_artists") or {}
    ytm_rel_nonempty = sum(1 for v in ytm_rel_map.values() if isinstance(v, dict) and v.get("related"))
    tidal_matched = sum(
        1 for v in (tidal_cache.get("track_by_track_id") or {}).values()
        if v.get("tidal_track_id")
    )
    tidal_sim_tr = sum(1 for v in (tidal_cache.get("similar_tracks") or {}).values() if v)
    tidal_sim_art = sum(1 for v in (tidal_cache.get("similar_artists") or {}).values() if v)

    out = {
        "meta": {
            "phase": "6b",
            "n_users": U,
            "n_catalog_tracks": N,
            "n_catalog_artists": int(track_artist_id.max() + 1),
            "genre_counts": {g: sum(1 for u in users if u.genre_bucket == g) for g in genres},
            "n_long_tail_tracks": int(long_tail_mask.sum()),
            "n_session_users": sum(1 for sc in sess_cases if sc),
            "n_session_cases": len(flat_sess_prefixes),
            "r6_holdout_seed": seed,
            "r6_holdout_frac": 0.20,
            "r6_n_held_tracks": int(len(held_r6_arr)),
            "r6_n_users_with_targets": int(sum(1 for t in r6_test_tracks if t)),
            "easer_tuned_l2": best_l2,
            "hybrid_audio_easer_tuning": hyb_tune_info,
            "hstu_epochs": hstu_epochs,
            "sasrec_r6_epochs": sasrec_r6_epochs,
            "api_cache_stats": {
                "ytm_cached_seeds": ytm_seed_count,
                "ytm_nonempty_radio": ytm_nonempty,
                "ytm_related_artists_cached": len(ytm_rel_map),
                "ytm_related_artists_nonempty": ytm_rel_nonempty,
                "tidal_isrcs_cached": len(tidal_cache.get("isrc_by_track_id") or {}),
                "tidal_tracks_matched": tidal_matched,
                "tidal_similar_tracks_nonempty": tidal_sim_tr,
                "tidal_similar_artists_nonempty": tidal_sim_art,
            },
            "wall_seconds": round(time.time() - t0, 1),
        },
        "models": results_by_model,
        "session_next_cross_artist": session_results,
        "zero_play_cold_start": r6_results,
        "per_genre": per_genre_results,
        "zero_play_per_genre": r6_per_genre,
    }

    out_p = bench_dir / "results_p6b.json"
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=2))
    os.replace(tmp_p, out_p)
    log.info("Phase 6b benchmark complete in %.1fs -> %s", out["meta"]["wall_seconds"], out_p)
    return out


def update_p6b_with_ytm_related(bench_dir: Path, *, seed: int = 7) -> dict:
    """Evaluate `ytm_radio_plus_related_api` and merge cleanly into existing `results_p6b.json`.

    Keeps all existing saved model rows (`hybrid_audio_easer`, `multimodal_hstu`, `tidal_v2_api`,
    `ytm_radio_api`, `frozen_muq_mulan_pca_whitened`, etc.) completely untouched without retraining,
    and asserts recomputed `ytm_radio_api` matches the saved row to verify exact split/metric parity.
    """
    t0 = time.time()
    out_p = bench_dir / "results_p6b.json"
    existing = json.loads(out_p.read_text())

    data = load_p6b_corpus_readonly(bench_dir)
    N: int = data["N"]
    users: list[UserData] = data["users"]
    U = len(users)
    cat_meta: list[dict] = data["catalog"]
    track_artist_id: np.ndarray = data["track_artist_id"]
    neutral_emb: np.ndarray = data["neutral_emb"]
    ytm_cache = data["ytm_cache"]

    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + i) for i, u in enumerate(users)]
    held_r6_set = make_zero_play_holdout(N, holdout_frac=0.20, seed=seed)
    held_r6_arr = np.array(sorted(held_r6_set), dtype=np.int64)
    r6_train_events = [[(ts, idx) for ts, idx in u.listens if idx not in held_r6_set] for u in users]
    r6_test_tracks = [{idx for _, idx in u.listens if idx in held_r6_set} for u in users]

    train_user_pop = np.zeros(N, dtype=np.int64)
    train_play_pop = np.zeros(N, dtype=np.float32)
    for ui in range(U):
        for idx, w in _events_to_log1p_weights(t_splits[ui].train_events).items():
            train_user_pop[idx] += 1
            train_play_pop[idx] += w
    pop_score = train_user_pop.astype(np.float32) + 0.01 * train_play_pop
    long_tail_mask = pop_score <= float(np.median(pop_score))
    all_indices = np.arange(N, dtype=np.int64)

    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)
    user_cluster_dists: list[np.ndarray] = []
    for ui in range(U):
        p = np.zeros(K_CLUSTERS, dtype=np.float64)
        for _, idx in t_splits[ui].train_events:
            p[int(cluster_ids[idx])] += 1.0
        p /= max(p.sum(), 1.0)
        user_cluster_dists.append(p)

    matcher = CatalogMatcher(cat_meta)
    ytm_t = np.zeros((U, N), dtype=np.float32)
    ytm_c = np.zeros((U, N), dtype=np.float32)
    ytm_r6 = np.zeros((U, N), dtype=np.float32)
    ytm_rel_t = np.zeros((U, N), dtype=np.float32)
    ytm_rel_c = np.zeros((U, N), dtype=np.float32)
    ytm_rel_r6 = np.zeros((U, N), dtype=np.float32)

    for ui in range(U):
        wt_t = _events_to_log1p_weights(t_splits[ui].train_events)
        wt_c = _events_to_log1p_weights(c_splits[ui].train_events)
        wt_r6 = _events_to_log1p_weights(r6_train_events[ui])
        for ti, sc in map_ytm_scores(wt_t, cat_meta, ytm_cache, matcher=matcher).items():
            ytm_t[ui, ti] = sc
        for ti, sc in map_ytm_scores(wt_c, cat_meta, ytm_cache, matcher=matcher).items():
            ytm_c[ui, ti] = sc
        for ti, sc in map_ytm_scores(wt_r6, cat_meta, ytm_cache, matcher=matcher).items():
            ytm_r6[ui, ti] = sc

        for ti, sc in map_ytm_plus_related_scores(wt_t, cat_meta, ytm_cache, matcher=matcher).items():
            ytm_rel_t[ui, ti] = sc
        for ti, sc in map_ytm_plus_related_scores(wt_c, cat_meta, ytm_cache, matcher=matcher).items():
            ytm_rel_c[ui, ti] = sc
        for ti, sc in map_ytm_plus_related_scores(wt_r6, cat_meta, ytm_cache, matcher=matcher).items():
            ytm_rel_r6[ui, ti] = sc

    genres = sorted({u.genre_bucket for u in users})

    def _eval_regimes_1235(sc_t_mat: np.ndarray, sc_c_mat: np.ndarray) -> tuple[dict, dict[str, dict]]:
        m_ov: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "mrr": []}
        m_nw: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "mrr": []}
        m_cd: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "roc_auc": []}
        m_lt: dict[str, list[float]] = {
            "long_tail_ndcg@20": [], "novelty@20": [], "ild@20": [], "unique_artists@20": [], "calibration_kl@20": [],
        }
        g_tr: dict[str, dict[str, list[float]]] = {
            g: {"overall_ndcg@20": [], "new_ndcg@20": [], "cold_ndcg@20": [], "cold_auc": [], "lt_ndcg@20": []}
            for g in genres
        }
        for ui, u in enumerate(users):
            g = u.genre_bucket
            tsp, csp = t_splits[ui], c_splits[ui]
            sc_t, sc_c = sc_t_mat[ui], sc_c_mat[ui]

            if tsp.overall_test_tracks:
                rm = rank_metrics_from_top(
                    rank_subset_tiebreak(sc_t, all_indices, top_k=100, seed=seed + ui * 31 + 1),
                    tsp.overall_test_tracks,
                )
                m_ov["ndcg@20"].append(rm["ndcg"])
                m_ov["recall@50"].append(rm["recall"])
                m_ov["mrr"].append(rm["mrr"])
                g_tr[g]["overall_ndcg@20"].append(rm["ndcg"])

            unh_mask = np.ones(N, dtype=bool)
            if tsp.train_tracks:
                unh_mask[list(tsp.train_tracks)] = False
            unh = np.where(unh_mask)[0]
            top_new = rank_subset_tiebreak(sc_t, unh, top_k=100, seed=seed + ui * 31 + 2)
            if tsp.new_test_tracks:
                rm_n = rank_metrics_from_top(top_new, tsp.new_test_tracks)
                m_nw["ndcg@20"].append(rm_n["ndcg"])
                m_nw["recall@50"].append(rm_n["recall"])
                m_nw["mrr"].append(rm_n["mrr"])
                g_tr[g]["new_ndcg@20"].append(rm_n["ndcg"])

                lt_t = {ti for ti in tsp.new_test_tracks if long_tail_mask[ti]}
                if lt_t:
                    lt_unh = unh[long_tail_mask[unh]]
                    rm_lt = rank_metrics_from_top(
                        rank_subset_tiebreak(sc_t, lt_unh, top_k=50, seed=seed + ui * 31 + 3),
                        lt_t,
                    )
                    m_lt["long_tail_ndcg@20"].append(rm_lt["ndcg"])
                    g_tr[g]["lt_ndcg@20"].append(rm_lt["ndcg"])

            dc = diversity_and_calibration_metrics(
                top_new[:20], track_artist_id, neutral_emb, train_user_pop, U, cluster_ids, user_cluster_dists[ui],
            )
            m_lt["novelty@20"].append(dc["novelty"])
            m_lt["ild@20"].append(dc["ild"])
            m_lt["unique_artists@20"].append(dc["unique_artists"])
            m_lt["calibration_kl@20"].append(dc["calibration_kl"])

            if csp.test_tracks:
                cand_c = np.where(np.array([int(a) not in csp.seen_artists for a in track_artist_id], dtype=bool))[0]
                top_c = rank_subset_tiebreak(sc_c, cand_c, top_k=100, seed=seed + ui * 31 + 4)
                rm_c = rank_metrics_from_top(top_c, csp.test_tracks)
                pos_m = np.array([int(idx) in csp.test_tracks for idx in cand_c], dtype=bool)
                auc_c = fast_roc_auc(sc_c[cand_c], pos_m)
                m_cd["ndcg@20"].append(rm_c["ndcg"])
                m_cd["recall@50"].append(rm_c["recall"])
                m_cd["roc_auc"].append(auc_c)
                g_tr[g]["cold_ndcg@20"].append(rm_c["ndcg"])
                g_tr[g]["cold_auc"].append(auc_c)

        res_m = {
            "overall_chrono": {k: bootstrap_ci(v) for k, v in m_ov.items()},
            "chrono_new": {k: bootstrap_ci(v) for k, v in m_nw.items()},
            "cold_unseen_artist": {k: bootstrap_ci(v) for k, v in m_cd.items()},
            "long_tail_and_diversity": {k: bootstrap_ci(v) for k, v in m_lt.items()},
        }
        res_g = {g: {k: bootstrap_ci(v) for k, v in g_tr[g].items()} for g in genres}
        return res_m, res_g

    # Verify exact parity with saved ytm_radio_api before merging ytm_radio_plus_related_api
    chk_ytm, _ = _eval_regimes_1235(ytm_t, ytm_c)
    saved_ytm = existing["models"]["ytm_radio_api"]
    assert chk_ytm["overall_chrono"]["ndcg@20"]["mean"] == saved_ytm["overall_chrono"]["ndcg@20"]["mean"], "ytm_radio_api parity mismatch"
    assert chk_ytm["cold_unseen_artist"]["ndcg@20"]["mean"] == saved_ytm["cold_unseen_artist"]["ndcg@20"]["mean"], "ytm_radio_api cold parity mismatch"

    rel_res, rel_pg = _eval_regimes_1235(ytm_rel_t, ytm_rel_c)
    r6_new, r6_new_pg = evaluate_zero_play_cold_start(
        {"ytm_radio_api": ytm_r6, "ytm_radio_plus_related_api": ytm_rel_r6},
        r6_test_tracks,
        held_r6_arr,
        users,
        {"ytm_radio_api", "ytm_radio_plus_related_api"},
        seed=seed,
    )
    assert r6_new["ytm_radio_api"]["ndcg@20"]["mean"] == existing["zero_play_cold_start"]["ytm_radio_api"]["ndcg@20"]["mean"], "ytm_radio_api r6 parity mismatch"

    # Insert ytm_radio_plus_related_api right after ytm_radio_api while keeping all other rows untouched
    def _insert_after(d: dict, after_key: str, new_key: str, new_val) -> dict:
        out_d = {}
        inserted = False
        for k, v in d.items():
            if k == new_key:
                continue
            out_d[k] = v
            if k == after_key:
                out_d[new_key] = new_val
                inserted = True
        if not inserted:
            out_d[new_key] = new_val
        return out_d

    existing["models"] = _insert_after(existing["models"], "ytm_radio_api", "ytm_radio_plus_related_api", rel_res)
    existing["zero_play_cold_start"] = _insert_after(
        existing["zero_play_cold_start"], "ytm_radio_api", "ytm_radio_plus_related_api", r6_new["ytm_radio_plus_related_api"],
    )
    for g in genres:
        existing["per_genre"][g] = _insert_after(
            existing["per_genre"][g], "ytm_radio_api", "ytm_radio_plus_related_api", rel_pg[g],
        )
        existing["zero_play_per_genre"][g] = _insert_after(
            existing["zero_play_per_genre"][g], "ytm_radio_api", "ytm_radio_plus_related_api", r6_new_pg[g]["ytm_radio_plus_related_api"],
        )

    ytm_rel_map = ytm_cache.get("related_artists") or {}
    existing["meta"]["api_cache_stats"]["ytm_cached_seeds"] = sum(1 for k in ytm_cache if k != "related_artists")
    existing["meta"]["api_cache_stats"]["ytm_nonempty_radio"] = sum(
        1 for k, v in ytm_cache.items() if k != "related_artists" and isinstance(v, dict) and v.get("radio")
    )
    existing["meta"]["api_cache_stats"]["ytm_related_artists_cached"] = len(ytm_rel_map)
    existing["meta"]["api_cache_stats"]["ytm_related_artists_nonempty"] = sum(
        1 for v in ytm_rel_map.values() if isinstance(v, dict) and v.get("related")
    )

    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(existing, indent=2))
    os.replace(tmp_p, out_p)
    log.info("updated results_p6b.json with ytm_radio_plus_related_api in %.1fs", time.time() - t0)
    return existing


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 6b frontier benchmark suite")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--hstu-epochs", type=int, default=12)
    ap.add_argument("--sasrec-r6-epochs", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--ytm-related-only",
        action="store_true",
        help="Evaluate ytm_radio_plus_related_api and merge into existing results_p6b.json without retraining",
    )
    args = ap.parse_args()
    if args.ytm_related_only:
        update_p6b_with_ytm_related(Path(args.dir))
    else:
        run_phase6b_benchmark(
            Path(args.dir),
            hstu_epochs=args.hstu_epochs,
            sasrec_r6_epochs=args.sasrec_r6_epochs,
            device=args.device,
        )


if __name__ == "__main__":
    main()
