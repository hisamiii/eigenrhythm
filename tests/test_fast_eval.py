"""Unit & speed tests for fast local discovery pack & true-discovery metrics (`fast_eval.py`)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from eigenrhythm.bench.fast_eval import (
    FastEvalPack,
    evaluate_candidate_scorer,
    evaluate_scores,
    format_true_discovery_table,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)

REAL_FAST_PACK = Path(__file__).resolve().parents[1] / "data" / "bench_p6" / "fast_pack.npz"


def test_ips_debiased_ndcg_upweights_obscure_gems_over_mainstream_hits():
    # Track 0 is mainstream (99 global plays -> weight 1/sqrt(100) = 0.10)
    # Track 1 is an obscure gem (0 global plays -> weight 1/sqrt(1) = 1.00)
    global_plays = np.array([99, 0, 10, 5], dtype=np.int64)
    positives = {0, 1}

    # Putting the obscure gem at rank 1 beats putting the mainstream track at rank 1!
    gem_first = ips_debiased_ndcg_at_k(np.array([1, 0, 2, 3]), positives, global_plays, k=20)
    mainstream_first = ips_debiased_ndcg_at_k(np.array([0, 1, 2, 3]), positives, global_plays, k=20)
    assert math.isclose(gem_first, 1.0, rel_tol=1e-6)
    assert mainstream_first < gem_first - 0.15

    # Only hitting the obscure gem at rank 1 outweighs only hitting the mainstream track at rank 1
    only_gem = ips_debiased_ndcg_at_k(np.array([1, 2, 3]), positives, global_plays, k=20)
    only_mainstream = ips_debiased_ndcg_at_k(np.array([0, 2, 3]), positives, global_plays, k=20)
    assert only_gem > only_mainstream * 5.0


def test_evaluate_scores_sticky_adoption_and_ips_synthetic():
    rng = np.random.default_rng(7)
    N, U, D = 80, 6, 32
    emb = rng.normal(size=(N, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    art = np.repeat(np.arange(20, dtype=np.int64), 4)
    plays = np.array([100 if i % 2 == 0 else 0 for i in range(N)], dtype=np.int64)

    pack = FastEvalPack(
        N=N,
        U=U,
        mu_sharp=emb,
        mu_mid=emb,
        mu_smooth=emb,
        omar_w=emb,
        stems_w=emb,
        dynamicity_v2=np.zeros((N, 13), dtype=np.float32),
        dynamics=np.zeros((N, 16), dtype=np.float32),
        dynamics_w=np.zeros((N, 16), dtype=np.float32),
        r_sharp=np.zeros(N, dtype=np.float32),
        r_mid=np.zeros(N, dtype=np.float32),
        r_smooth=np.zeros(N, dtype=np.float32),
        r_omar=np.zeros(N, dtype=np.float32),
        r_stems=np.zeros(N, dtype=np.float32),
        track_artist_id=art,
        train_user_pop=plays,
        global_train_plays=plays,
        long_tail_mask=(plays == 0),
        held_r6_indices=np.arange(60, 80, dtype=np.int64),
        user_genres=["rock"] * U,
        user_folds=np.arange(U, dtype=np.int64) % 5,
        t_train_items=[(np.arange(0, 12, dtype=np.int64), np.ones(12, dtype=np.float32)) for _ in range(U)],
        t_train_rec=[np.linspace(0, 1, 12, dtype=np.float32) for _ in range(U)],
        t_overall_test=[{12, 13, 14} for _ in range(U)],
        t_new_test=[{12, 13, 14} for _ in range(U)],
        t_train_set=[set(range(12)) for _ in range(U)],
        c_train_items=[(np.arange(0, 12, dtype=np.int64), np.ones(12, dtype=np.float32)) for _ in range(U)],
        c_train_rec=[np.linspace(0, 1, 12, dtype=np.float32) for _ in range(U)],
        c_seen_artists=[{0, 1, 2} for _ in range(U)],
        c_test_tracks=[{40, 41, 42} for _ in range(U)],
        # Only track 41 was replayed >= 3 times (sticky), and only for users 0..3!
        c_sticky_test_tracks=[{41} if u < 4 else set() for u in range(U)],
        r6_train_items=[(np.arange(0, 12, dtype=np.int64), np.ones(12, dtype=np.float32)) for _ in range(U)],
        r6_test_tracks=[{61, 65} for _ in range(U)],
        reference_scoreboards={},
    )

    # Perfect oracle score for sticky track 41 & obscure track 41
    oracle_cold = np.zeros((U, N), dtype=np.float32)
    oracle_cold[:, 41] = 10.0
    oracle_cold[:, 40] = 5.0
    oracle_cold[:, 42] = 4.0
    oracle_r6 = np.zeros((U, N), dtype=np.float32)
    oracle_r6[:, [61, 65]] = 10.0

    ev = evaluate_scores(pack, temporal_scores=oracle_cold, cold_scores=oracle_cold, r6_scores=oracle_r6, n_boot=50)
    assert ev["cold_sticky_adoption_p3"]["n_users"] == 4
    assert math.isclose(ev["cold_sticky_adoption_p3"]["ndcg@20"]["mean"], 1.0, rel_tol=1e-5)
    assert math.isclose(ev["cold_sticky_adoption_p3"]["roc_auc"]["mean"], 1.0, rel_tol=1e-5)
    assert math.isclose(ev["cold_ips_debiased"]["ips_ndcg@20"]["mean"], 1.0, rel_tol=1e-5)
    assert math.isclose(ev["zero_play_cold_start"]["roc_auc"]["mean"], 1.0, rel_tol=1e-5)

    tbl = format_true_discovery_table({
        "m1": {
            "cold_ndcg@20": 0.12,
            "cold_roc_auc": 0.80,
            "sticky_p3_ndcg@20": 0.10,
            "sticky_p3_roc_auc": 0.81,
            "sticky_p3_n_users": 200,
            "ips_cold_ndcg@20": 0.09,
        }
    })
    assert "IPS Cold NDCG@20" in tbl and "`m1`" in tbl


@pytest.mark.skipif(not REAL_FAST_PACK.exists(), reason="local data/bench_p6/fast_pack.npz not present")
def test_real_fast_pack_loads_and_evaluates_under_15s():
    t0 = time.time()
    pack = load_fast_pack(REAL_FAST_PACK)
    res = evaluate_candidate_scorer(pack, "whitened_mulan_centroid", n_boot=200)
    elapsed = time.time() - t0

    assert pack.U == 258 and pack.N == 10247
    assert elapsed < 15.0, f"fast_eval took {elapsed:.2f}s (>= 15s limit)"
    assert res["cold_unseen_artist"]["roc_auc"]["mean"] > 0.72
    assert res["cold_sticky_adoption_p3"]["n_users"] > 100
    assert res["cold_ips_debiased"]["ips_ndcg@20"]["mean"] > 0.0
    assert "true_discovery_baselines" in pack.reference_scoreboards
    assert "phase6c" in pack.reference_scoreboards
