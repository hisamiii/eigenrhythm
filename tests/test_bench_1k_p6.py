"""Unit tests for the 1,000-user zero-leakage stress test & failure-mode dissection (`bench_1k_p6.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eigenrhythm.bench.bench_1k_p6 import (
    average_precision_exact,
    compute_stage1_stage2_headroom,
    compute_win_rates,
    evaluate_model_1k,
    gini_coefficient,
    sample_stratified_1k_users,
    score_local_knn_probe,
    score_multicluster_maxsim,
    select_stratified_commercial_subset,
    write_filtered_external_train_npz,
)


def _make_synthetic_ext_npz(tmp_path: Path, n_users: int = 80, n_tracks: int = 300, n_artists: int = 60) -> Path:
    rng = np.random.default_rng(123)
    arts = np.arange(n_tracks, dtype=np.int32) % n_artists

    ptrs = [0]
    idxs_all = []
    cnts_all = []
    # Create users across all 4 activity buckets (25-40, 41-90, 91-200, 201+)
    lengths = (
        [30] * (n_users // 4)
        + [55] * (n_users // 4)
        + [120] * (n_users // 4)
        + [220] * (n_users - 3 * (n_users // 4))
    )
    for L in lengths:
        chosen = np.sort(rng.choice(n_tracks, size=L, replace=False)).astype(np.int32)
        cnts = rng.integers(1, 7, size=L, dtype=np.int32)
        idxs_all.append(chosen)
        cnts_all.append(cnts)
        ptrs.append(ptrs[-1] + L)

    meta = {"excluded_corpus_users": 939, "n_external_track_users_ge2": n_users}
    out_p = tmp_path / "synthetic_ext.npz"
    np.savez_compressed(
        out_p,
        t_ptr=np.asarray(ptrs, dtype=np.int64),
        t_idx=np.concatenate(idxs_all),
        t_cnt=np.concatenate(cnts_all),
        track_artist_id=arts,
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    return out_p


def test_stratified_split_and_zero_leakage_filter(tmp_path: Path) -> None:
    ext_p = _make_synthetic_ext_npz(tmp_path, n_users=80, n_tracks=300, n_artists=60)
    held_r6 = np.arange(0, 60, dtype=np.int64)

    eval_users, eval_orig_ids, summary = sample_stratified_1k_users(
        ext_p,
        held_r6,
        n_light=6,
        n_medium=6,
        n_heavy_mid=3,
        n_heavy_super=3,
        seed=7,
    )
    assert len(eval_users) == 18
    assert summary["sampled_counts"] == {
        "light_25_40": 6,
        "med_41_90": 6,
        "heavy_91_200": 3,
        "heavy_201p": 3,
    }

    # Verify strict unseen-artist and strict R6 isolation for every user
    held_r6_set = set(held_r6.tolist())
    for u in eval_users:
        assert u["c_seen_artists"].isdisjoint(u["c_held_artists"])
        assert len(u["c_test_tracks"]) >= 2
        assert len(u["c_train_items"][0]) >= 10
        assert all(int(t) not in held_r6_set for t in u["r6_train_items"][0])
        assert all(int(t) in held_r6_set for t in u["r6_test_tracks"])

    # Verify filtered training npz strips ALL eval users with 0 overlap
    train_p = tmp_path / "train_filtered.npz"
    tmeta = write_filtered_external_train_npz(ext_p, eval_orig_ids, train_p)
    assert tmeta["zero_overlap_verified"] is True
    assert tmeta["n_train_track_users"] == 80 - 18
    assert tmeta["excluded_eval_1k_users"] == 18
    with np.load(train_p, allow_pickle=False) as d:
        tr_ids = set(d["train_orig_ids"].tolist())
        ev_ids = set(d["eval_orig_ids"].tolist())
        assert tr_ids.isdisjoint(ev_ids)
        assert len(tr_ids) == 62
        assert len(d["t_ptr"]) - 1 == 62

    # Verify stratified commercial subset picks balanced tiers
    sub = select_stratified_commercial_subset(eval_users, n_per_tier=3)
    assert len(sub) == 9
    assert len(set(sub.tolist())) == 9


def test_metrics_pr_auc_gini_win_rates_and_headroom(tmp_path: Path) -> None:
    # Exact PR-AUC & Gini checks
    scores = np.array([0.9, 0.8, 0.4, 0.2, 0.1], dtype=np.float32)
    pos = np.array([True, False, True, False, False], dtype=bool)
    ap = average_precision_exact(scores, pos)
    assert ap == pytest.approx(0.5 * (1.0 + 2.0 / 3.0), abs=1e-6)

    assert gini_coefficient(np.ones(100)) == pytest.approx(0.0, abs=1e-6)
    one_hot = np.zeros(100)
    one_hot[0] = 100.0
    assert gini_coefficient(one_hot) == pytest.approx(0.99, abs=1e-6)

    # Full evaluate_model_1k + win rates + headroom decomposition on synthetic users
    ext_p = _make_synthetic_ext_npz(tmp_path, n_users=40, n_tracks=300, n_artists=60)
    held_r6 = np.arange(0, 60, dtype=np.int64)
    eval_users, _, _ = sample_stratified_1k_users(
        ext_p, held_r6, n_light=3, n_medium=3, n_heavy_mid=2, n_heavy_super=2, seed=11
    )
    U, N = len(eval_users), 300
    arts = np.arange(N, dtype=np.int64) % 60
    rng = np.random.default_rng(99)
    emb = rng.normal(size=(N, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8

    # Perfect vs random cold scores
    perfect_c = rng.uniform(-0.1, 0.1, size=(U, N)).astype(np.float32)
    for ui, u in enumerate(eval_users):
        for tid in u["c_test_tracks"]:
            perfect_c[ui, tid] = 10.0
    rand_c = rng.uniform(-0.1, 0.1, size=(U, N)).astype(np.float32)

    train_pop = rng.integers(1, 50, size=N, dtype=np.int64)
    train_plays = train_pop.astype(np.float64) * 2.0
    lt_mask = train_pop <= np.median(train_pop)
    cl_ids = np.arange(N, dtype=np.int64) % 4
    u_cl = [np.full(4, 0.25) for _ in range(U)]
    t_gp = np.full((N, 6), 1.0 / 6.0, dtype=np.float32)
    u_gp = [np.full(6, 1.0 / 6.0) for _ in range(U)]

    sum_p, pu_p = evaluate_model_1k(
        eval_users, perfect_c, None,
        track_artist_id=arts, neutral_emb=emb,
        train_user_pop=train_pop, train_play_sum=train_plays, n_train_users=50,
        long_tail_mask=lt_mask, held_r6_indices=held_r6,
        cluster_ids=cl_ids, user_cluster_dists=u_cl,
        track_genre_probs=t_gp, user_genre_dists=u_gp,
        n_boot=50, seed=7,
    )
    _sum_r, pu_r = evaluate_model_1k(
        eval_users, rand_c, None,
        track_artist_id=arts, neutral_emb=emb,
        train_user_pop=train_pop, train_play_sum=train_plays, n_train_users=50,
        long_tail_mask=lt_mask, held_r6_indices=held_r6,
        cluster_ids=cl_ids, user_cluster_dists=u_cl,
        track_genre_probs=t_gp, user_genre_dists=u_gp,
        n_boot=50, seed=7,
    )
    assert sum_p["cold_unseen_artist"]["ndcg@20"]["mean"] == pytest.approx(1.0, abs=1e-4)
    assert sum_p["cold_unseen_artist"]["roc_auc"]["mean"] == pytest.approx(1.0, abs=1e-4)
    assert sum_p["cold_unseen_artist"]["pr_auc"]["mean"] == pytest.approx(1.0, abs=1e-4)
    assert sum_p["cold_unseen_artist"]["hit@5"]["mean"] == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < sum_p["diversity_and_catalog"]["catalog_coverage@20_pct"] <= 100.0
    assert 0.0 <= sum_p["diversity_and_catalog"]["gini@20"] <= 1.0

    wr = compute_win_rates(pu_p, pu_r, n_boot=50, seed=7)
    assert wr["ndcg@20"]["win_rate_all_pct"] == 100.0
    assert wr["roc_auc"]["win_rate_all_pct"] == 100.0

    # Stage-1 vs Stage-2 headroom decomposition invariants
    hdr, _ = compute_stage1_stage2_headroom(
        eval_users, rand_c, rand_c, perfect_c, perfect_c, arts,
        ks=(20, 50, 200), oracle_ks=(50, 200), n_boot=50, seed=7,
    )
    dec = hdr["flagship_art_coh"]["decomposition_unconstrained"]
    assert 0.0 <= dec["oracle_top200_ndcg@20"] <= 1.0
    assert dec["stage1_retrieval_miss_top200"] == pytest.approx(1.0 - dec["oracle_top200_ndcg@20"], abs=1e-4)

    # Multi-cluster & local kNN probes return finite (U, N) score matrices
    u_items = [u["c_train_items"] for u in eval_users]
    hub = np.zeros(N, dtype=np.float32)
    mc = score_multicluster_maxsim(emb, hub, u_items, k_clusters=3, seed=7)
    kn = score_local_knn_probe(emb, hub, u_items, k=5)
    assert mc.shape == (U, N) and np.isfinite(mc).all()
    assert kn.shape == (U, N) and np.isfinite(kn).all()
