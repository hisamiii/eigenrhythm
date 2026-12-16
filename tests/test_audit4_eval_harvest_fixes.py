"""Comprehensive CPU regression tests for Wave-4 Audit (b610af09) Eval/Ranker/Harvest/Colab fixes.

Covers findings #3 (eval callers), #4, #5, #6 (previews.py), #7, #8, #9, #13, #14, #15, #16,
#17, #18, #19, #20, #21, and #22 strictly on CPU with zero network/Colab/GPU/HF calls.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from torch import nn

from eigenrhythm.bench import academic_suite, bench_1k_p6, eval_harness, eval_suite, fast_eval
from eigenrhythm.bench.underground_1k import commercial_apis, corpus as ug_corpus, evaluate as ug_eval, genres as ug_genres
from eigenrhythm.config import Config
from eigenrhythm.harvest import (
    history as h_history,
    listenbrainz_cf as h_lbcf,
    previews as h_previews,
    resolvers as h_resolvers,
    slskd_client as h_slskd,
    slskd_neighbors as h_neighbors,
    underground as h_underground,
)
from eigenrhythm.model.unified_v3 import (
    AttentiveStatsCFProjector,
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    solve_eb_ridge_weights_fast,
    train_attentive_stats_cf_projector,
)
from eigenrhythm.textnorm import norm_artist


def _load_script_module(rel_path: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# #5: NaN/Inf fail-closed metrics & Hard Gates 1, 3, 4
# ---------------------------------------------------------------------------


def test_nan_inf_fail_closed_ranking_metrics() -> None:
    pm = np.array([True, True, False, False], dtype=bool)
    for bad in (
        np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float64),
        np.array([1.0, np.nan, 0.5, 0.0], dtype=np.float64),
        np.array([np.inf, 1.0, 0.5, 0.0], dtype=np.float64),
        np.array([1.0, 0.5, -np.inf, 0.0], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="non-finite"):
            eval_suite.fast_roc_auc(bad, pm)
        with pytest.raises(ValueError, match="non-finite"):
            eval_suite.roc_auc_from_sorted_desc(bad, pm)
        with pytest.raises(ValueError, match="non-finite"):
            eval_suite.average_precision_from_sorted_desc(bad, pm)
        with pytest.raises(ValueError, match="non-finite"):
            bench_1k_p6.average_precision_exact(bad, pm)
        with pytest.raises(ValueError, match="non-finite"):
            ug_eval.fast_pr_auc(bad, pm)


def test_gate1_corrupt_held_supports_2d_item_masked_sparse_and_torch() -> None:
    rng = np.random.default_rng(7)
    U, N = 24, 60
    held = np.zeros(N, dtype=bool)
    held[45:] = True

    # 1. 2D (U, N) dense ndarray masked along axis 1 (items)
    X_dense = rng.standard_normal((U, N)).astype(np.float32)

    def leaky_2d(d: dict) -> np.ndarray:
        return d["X"].mean(axis=1, keepdims=True)  # reads held cols!

    def clean_2d(d: dict) -> dict:
        tr = d["X"][:, ~held]
        mu = tr.mean(axis=1, keepdims=True)
        return {"mu": mu, "centered": d["X"] - mu}

    with pytest.raises(eval_harness.HardGateViolation, match="zero_leakage"):
        eval_harness.assert_zero_leakage(leaky_2d, {"X": X_dense}, held, atol=1e-6)
    assert eval_harness.assert_zero_leakage(clean_2d, {"X": X_dense}, held, atol=0.0)["passed"] is True

    # 2. scipy.sparse.csr_matrix (both with nonzeros in held cols and all-zero held cols)
    X_sp = sp.csr_matrix(np.where(rng.random((U, N)) > 0.7, rng.uniform(1.0, 5.0, (U, N)), 0.0).astype(np.float32))

    def leaky_sp(m: sp.csr_matrix) -> np.ndarray:
        return np.asarray(m.sum(axis=1))

    def clean_sp(m: sp.csr_matrix) -> np.ndarray:
        return np.asarray(m[:, ~held].sum(axis=1))

    with pytest.raises(eval_harness.HardGateViolation, match="zero_leakage"):
        eval_harness.assert_zero_leakage(leaky_sp, X_sp, held, atol=1e-6)
    assert eval_harness.assert_zero_leakage(clean_sp, X_sp, held, atol=0.0)["passed"] is True

    X_sp_zero_held = X_sp.tolil()
    X_sp_zero_held[:, held] = 0.0
    X_sp_zero_held = X_sp_zero_held.tocsr()
    with pytest.raises(eval_harness.HardGateViolation, match="zero_leakage"):
        eval_harness.assert_zero_leakage(leaky_sp, X_sp_zero_held, held, atol=1e-6)

    # 3. torch.Tensor (item-masked 2D)
    X_t = torch.from_numpy(X_dense.copy())

    def leaky_t(t: torch.Tensor) -> torch.Tensor:
        return t.mean(dim=1)

    def clean_t(t: torch.Tensor) -> torch.Tensor:
        return t[:, ~torch.from_numpy(held)].mean(dim=1)

    with pytest.raises(eval_harness.HardGateViolation, match="zero_leakage"):
        eval_harness.assert_zero_leakage(leaky_t, X_t, held, atol=1e-6)
    assert eval_harness.assert_zero_leakage(clean_t, X_t, held, atol=0.0)["passed"] is True


def test_gate3_and_gate4_fail_closed_on_nan_inf() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(eval_harness.HardGateViolation, match="non-finite"):
            eval_harness.assert_beats_placebo_and_null(
                candidate_score=bad, baseline_score=0.5, placebo_score=0.4,
            )
        with pytest.raises(eval_harness.HardGateViolation, match="non-finite"):
            eval_harness.assert_beats_placebo_and_null(
                candidate_score=0.7, baseline_score=0.5, placebo_score=bad,
            )
        with pytest.raises(eval_harness.HardGateViolation, match="non-finite"):
            eval_harness.assert_beats_placebo_and_null(
                candidate_score=0.7, baseline_score=0.5, null_scores=[0.5, bad],
            )

    m = nn.Linear(4, 1)
    m(torch.randn(8, 4)).pow(2).mean().backward()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(eval_harness.HardGateViolation, match="non-finite"):
            eval_harness.assert_neural_health(m, codebook_util=bad)


# ---------------------------------------------------------------------------
# #13: Gate 2 per-user de-mean & _prepare_pop_prior post-mask pop_floor
# ---------------------------------------------------------------------------


def test_gate2_catches_depth_inflation_masked_by_user_offsets() -> None:
    rng = np.random.default_rng(13)
    arts = np.concatenate([np.arange(100), np.repeat(np.arange(100, 110), 20)]).astype(np.int64)
    U, N = 80, len(arts)
    mu_u = rng.normal(0.0, 8.0, size=(U, 1))
    sc = mu_u + rng.standard_normal((U, N))
    sc[:, arts >= 100] = mu_u + 2.05 * rng.standard_normal((U, int((arts >= 100).sum())))

    with pytest.raises(eval_harness.HardGateViolation, match="depth_variance_flat"):
        eval_harness.assert_depth_variance_flat(sc, arts, max_ratio=1.05)

    # Also catches with unseen_masks ndarray and pool sequence
    um = np.ones((U, N), dtype=bool)
    um[:, :5] = False
    with pytest.raises(eval_harness.HardGateViolation, match="depth_variance_flat"):
        eval_harness.assert_depth_variance_flat(sc, arts, unseen_masks=um, max_ratio=1.05)

    pools = [np.flatnonzero(um[u]) for u in range(U)]
    with pytest.raises(eval_harness.HardGateViolation, match="depth_variance_flat"):
        eval_harness.assert_depth_variance_flat(sc, arts, unseen_masks=pools, max_ratio=1.05)

    # Flat within-user variance STILL passes even with huge user offsets
    sc_flat = mu_u + rng.standard_normal((U, N))
    rep = eval_harness.assert_depth_variance_flat(sc_flat, arts, unseen_masks=um, max_ratio=1.10)
    assert rep["passed"] is True


def test_pop_prior_floor_applied_after_candidate_masking() -> None:
    scores = np.array([[0.2, 0.8, 1.0, 1.0]], dtype=np.float64)
    pm = np.array([[True, False, False, False]], dtype=bool)
    cm = np.array([[True, True, False, False]], dtype=bool)
    pop_prior = np.array([[1.0, 2.0, 1e13, 1e13]], dtype=np.float64)
    m = eval_harness.compute_bits_per_play_metrics(scores, pm, cm, tau=1.0, pop_prior=pop_prior, pop_floor=1e-12)
    expected = -math.log2(1.0 / 3.0)
    assert m["pop_bits"] == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# #17, #19, #22 (eval): tiebreak_zeros, pr_auc/gkl preserved, short-pool padding
# ---------------------------------------------------------------------------


def test_rank_top_tiebreak_zeros_breaks_id_order_bias() -> None:
    N = 1000
    zeros = np.zeros(N, dtype=np.float32)
    pool = np.arange(N, dtype=np.int64)
    arts = np.arange(N, dtype=np.int64)
    t1 = eval_harness._rank_top(zeros, pool, arts, 20, None, seed=7)
    t2 = academic_suite._rank_top(zeros, pool, arts, 20, None, seed=11)
    assert not np.array_equal(t1[:5], np.arange(N - 20, N - 15))
    assert not np.array_equal(t1[:5], np.arange(5))
    assert not np.array_equal(t1, t2)

    # fast_eval.evaluate_scores fails closed on NaN cold_scores
    pack = fast_eval.FastEvalPack(
        N=10,
        U=1,
        track_artist_id=np.arange(10, dtype=np.int64),
        mu_sharp=np.eye(10, 4, dtype=np.float32),
        mu_mid=np.eye(10, 4, dtype=np.float32),
        mu_smooth=np.eye(10, 4, dtype=np.float32),
        omar_w=np.eye(10, 4, dtype=np.float32),
        stems_w=np.eye(10, 4, dtype=np.float32),
        dynamics_w=np.zeros((10, 4), dtype=np.float32),
        dynamics=np.zeros((10, 9), dtype=np.float32),
        dynamicity_v2=np.zeros((10, 4), dtype=np.float32),
        r_sharp=np.zeros(10, dtype=np.float32),
        r_mid=np.zeros(10, dtype=np.float32),
        r_smooth=np.zeros(10, dtype=np.float32),
        r_omar=np.zeros(10, dtype=np.float32),
        r_stems=np.zeros(10, dtype=np.float32),
        train_user_pop=np.ones(10, dtype=np.int32),
        global_train_plays=np.ones(10, dtype=np.int32),
        long_tail_mask=np.ones(10, dtype=bool),
        held_r6_indices=np.array([8, 9], dtype=np.int64),
        user_genres=["indie"],
        user_folds=np.zeros(1, dtype=np.int32),
        t_train_items=[(np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32))],
        t_train_rec=[np.array([1.0, 1.0], dtype=np.float32)],
        t_overall_test=[{2}],
        t_new_test=[{2}],
        t_train_set=[{0, 1}],
        c_train_items=[(np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32))],
        c_train_rec=[np.array([1.0, 1.0], dtype=np.float32)],
        c_seen_artists=[{0, 1}],
        c_test_tracks=[{2, 3}],
        c_sticky_test_tracks=[{2}],
        r6_train_items=[(np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32))],
        r6_test_tracks=[{8}],
        reference_scoreboards={},
    )
    bad_sc = np.zeros((1, 10), dtype=np.float32)
    bad_sc[0, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fast_eval.evaluate_scores(pack, cold_scores=bad_sc, n_boot=10)


def test_eval_bench_p6_preserves_pr_auc_and_genre_kl() -> None:
    rng = np.random.default_rng(22)
    N = 40
    arts = np.arange(N, dtype=np.int64)
    sc = rng.standard_normal((4, N)).astype(np.float32)
    eval_users = [
        {
            "c_train_items": (np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32)),
            "c_seen_artists": {0, 1},
            "c_test_tracks": {10, 11},
            "c_sticky_test_tracks": {10},
            "r6_test_tracks": set(),
            "activity_bucket": "light_25_40",
        }
        for _ in range(4)
    ]
    ctx = {
        "arts": arts,
        "eval_users": eval_users,
        "plays_p6": np.ones(N, dtype=np.float64),
        "lt_mask": np.ones(N, dtype=bool),
        "neutral_emb": np.eye(N, 8, dtype=np.float32),
        "track_dom_genre": np.arange(N, dtype=np.int64) % 6,
        "held_r6": None,
    }
    plugin = eval_harness.CallableRankerPlugin("dummy", lambda _c: sc)
    res = eval_harness.eval_bench_p6(plugin, ctx, cap=None, n_boot=20, enforce_depth_gate=False)
    assert "pr_auc" in res and math.isfinite(res["pr_auc"])
    assert "genre_kl@20" in res and math.isfinite(res["genre_kl@20"])


def test_academic_suite_short_pool_padding_does_not_duplicate_positive_labels() -> None:
    N = 10
    arts = np.arange(N, dtype=np.int64)
    base_scores = np.array([[float(i) for i in range(N)]], dtype=np.float32)
    # Only 5 items in unseen pool, K=12, and the LOWEST-scoring item in pool (0) is the positive
    pool = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    users = [{"seed_tracks": [5, 6], "target_tracks": {0}}]
    views = {"v": np.eye(N, 4, dtype=np.float32)}
    out = academic_suite._build_stage2_candidates_and_features(
        users,
        [pool],
        base_scores,
        {"v": base_scores},
        {"v": base_scores},
        views,
        arts,
        np.zeros(N, dtype=np.float32),
        top_k=12,
    )
    # Exactly 1 positive label (at index 4), NEVER duplicated into padded indices 5..11!
    assert float(out["Y"][0].sum()) == 1.0
    assert float(out["Y"][0, 4]) == 1.0
    assert float(out["Y"][0, 5:].sum()) == 0.0


# ---------------------------------------------------------------------------
# #3, #4, #8, #18: Artist canonicalization, ug1k R6/stage45/genres
# ---------------------------------------------------------------------------


def test_academic_suite_load_p6_catalog_ro_canonicalizes_and_accepts_override(tmp_path: Path) -> None:
    bdir = tmp_path / "bench_p6"
    (bdir / "embeddings_v2").mkdir(parents=True)
    keys = ["t:1", "t:2", "t:3"]
    (bdir / "embeddings_v2" / "keys.json").write_text(json.dumps(keys))
    np.savez(
        bdir / "fast_pack_p6f.npz",
        track_artist_id=np.array([0, 1, 2], dtype=np.int64),
        held_r6_indices=np.array([2], dtype=np.int64),
    )
    con = sqlite3.connect(bdir / "corpus.sqlite")
    con.execute(
        "CREATE TABLE catalog_tracks (track_id INT, norm_artist TEXT, norm_title TEXT, "
        "artist TEXT, title TEXT, chunk_status TEXT, artist_mbid TEXT, deezer_track_id INT)"
    )
    # Track 1 & 2 share the same artist_mbid -> must canonicalize to same artist ID!
    con.executemany(
        "INSERT INTO catalog_tracks VALUES (?,?,?,?,?,?,?,?)",
        [
            (1, "alias a", "song 1", "Alias A", "Song 1", "ok", "11111111-1111-1111-1111-111111111111", 101),
            (2, "alias b", "song 2", "Alias B", "Song 2", "ok", "11111111-1111-1111-1111-111111111111", 102),
            (3, "other", "song 3", "Other", "Song 3", "ok", "22222222-2222-2222-2222-222222222222", 103),
        ],
    )
    con.commit()
    con.close()

    cat = academic_suite.load_p6_catalog_ro(tmp_path)
    assert int(cat["track_artist_id"][0]) == int(cat["track_artist_id"][1])
    assert int(cat["track_artist_id"][0]) != int(cat["track_artist_id"][2])

    override = np.array([10, 20, 30], dtype=np.int64)
    cat_ov = academic_suite.load_p6_catalog_ro(tmp_path, track_artist_id_override=override)
    assert np.array_equal(cat_ov["track_artist_id"], override)


def test_ug1k_load_corpus_r6_excludes_all_same_artist_siblings_and_cold_genre_clean(tmp_path: Path) -> None:
    bdir = tmp_path / "ug1k"
    (bdir / "embeddings_v2").mkdir(parents=True)
    # 50 tracks across 10 multi-track artists (5 tracks per artist)
    N = 50
    keys = [f"u:{i}" for i in range(N)]
    (bdir / "embeddings_v2" / "keys.json").write_text(json.dumps(keys))

    con = sqlite3.connect(bdir / "corpus.sqlite")
    con.execute(
        "CREATE TABLE catalog_tracks ("
        "track_id INT, norm_artist TEXT, norm_title TEXT, artist TEXT, title TEXT, "
        "recording_mbid TEXT, artist_mbid TEXT, macro_genre TEXT, pop_tier TEXT, "
        "lb_artist_listeners INT, lb_track_listeners INT, lb_track_plays INT, "
        "audio_source TEXT, deezer_track_id INT, deezer_artist_id INT, deezer_nb_fan INT, "
        "deezer_rank INT, chunk_status TEXT)"
    )
    con.execute("CREATE TABLE users (user_name TEXT, genre_bucket TEXT, is_api_subset INT)")
    con.execute("CREATE TABLE user_listens (user_name TEXT, ts INT, track_id INT)")
    genres = ("indie_shoegaze_postpunk", "hiphop_rap", "metal_punk_hardcore", "electronic_idm_dnb", "jazz_ambient_exp", "folk_psych_world")
    for i in range(N):
        a_id = i // 5
        con.execute(
            "INSERT INTO catalog_tracks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                i, f"art_{a_id}", f"song_{i}", f"Art {a_id}", f"Song {i}",
                "", "", genres[a_id % 6], "ultra_underground",
                20, 10 + i, 50 + i, "deezer", 1000 + i, 200 + a_id, 500, 10000, "ok",
            ),
        )
    con.execute("INSERT INTO users VALUES ('u1', 'indie_shoegaze_postpunk', 1)")
    for i in range(N):
        con.execute("INSERT INTO user_listens VALUES ('u1', ?, ?)", (1000 + i * 10, i))
    con.commit()
    con.close()

    corp = ug_eval.load_ug1k_corpus(bdir, r6_seed=7)
    arts = corp["track_artist_id"]
    held_r6 = corp["held_r6_set"]
    held_arts = {int(arts[i]) for i in held_r6}
    unheld_arts = {int(arts[i]) for i in range(N) if i not in held_r6}
    # Zero same-artist siblings split across held vs unheld R6!
    assert len(held_arts & unheld_arts) == 0
    # Zero held-R6 artist tracks in user's r6_train_items!
    r6_tr_idxs = corp["r6_train_items"][0][0]
    assert not any(int(arts[i]) in held_arts for i in r6_tr_idxs)
    # Cold genre distribution strictly built from c_splits.train_events (not t_splits)
    assert "c_user_genre_dists" in corp
    assert len(corp["c_user_genre_dists"]) == 1


def test_ug1k_inductive_whitening_and_csls_pass_gate1_zero_leakage() -> None:
    rng = np.random.default_rng(8)
    X = rng.standard_normal((80, 16)).astype(np.float32)
    held = np.zeros(80, dtype=bool)
    held[64:] = True

    def inductive_fit(arr: np.ndarray) -> dict[str, np.ndarray]:
        w = ug_eval._fit_inductive_pca_whiten(arr, ~held, eps_ratio=0.01, power=0.5)
        r = ug_eval._compute_inductive_csls(w, ~held, k_nn=10)
        return {"w": w, "r": r}

    rep = eval_harness.assert_zero_leakage(inductive_fit, X, held, atol=1e-6)
    assert rep["passed"] is True
    assert rep["max_abs_diff"] <= 1e-6


def test_ug1k_genres_denylist_oi_and_happy_hardcore() -> None:
    for artist in ("The Beatles", "The Weeknd", "The Rolling Stones", "The Smiths", "The Cure"):
        assert norm_artist(artist) in ug_genres.MAINSTREAM_DENYLIST, f"{artist} missing from denylist"
    assert ug_genres.classify_tags_to_macro_genre([("oi!", 5)]) == "metal_punk_hardcore"
    assert ug_genres.classify_tags_to_macro_genre([("oi! punk", 3)]) == "metal_punk_hardcore"
    assert ug_genres.classify_tags_to_macro_genre([("happy hardcore", 5)]) == "electronic_idm_dnb"
    assert ug_genres.classify_api_genre_string("Happy Hardcore") == "electronic_idm_dnb"


# ---------------------------------------------------------------------------
# #14, #20, #21: unified_v3 & bench_1k_p6
# ---------------------------------------------------------------------------


def test_unified_v3_loo_rhub_masks_siblings_and_keys_cache_by_artist_ids() -> None:
    rng = np.random.default_rng(14)
    N, D = 120, 32
    # Artist 0 has 20 identical-ish sibling tracks; artists 1..100 have 1 track each
    arts1 = np.concatenate([np.zeros(20, dtype=np.int64), np.arange(1, 101, dtype=np.int64)])
    E = rng.standard_normal((N, D)).astype(np.float32)
    base = rng.standard_normal(D).astype(np.float32)
    E[:20] = base[None, :] + 0.05 * rng.standard_normal((20, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8

    rh_dummy = np.zeros(N, dtype=np.float32)
    spec = UnifiedViewSpec("v", E, rh_dummy, w_ridge=0.5, w_csls=0.5)
    model = EigenRhythmUnifiedV3([spec])
    loo1 = model._get_loo_emb(spec, arts1)
    r_loo1 = model._get_loo_rhub(spec, loo1, arts1, k=10)
    assert r_loo1 is not None
    # Deep artist's LOO r_hub must NOT be inflated by its 19 near-identical siblings (~0.99)!
    assert float(r_loo1[:20].mean()) < 0.50

    # Changing track_artist_id must NOT return stale cached LOO embeddings or r_hub!
    arts2 = np.arange(N, dtype=np.int64)
    loo2 = model._get_loo_emb(spec, arts2)
    r_loo2 = model._get_loo_rhub(spec, loo2, arts2, k=10)
    assert not np.allclose(loo1, loo2)
    assert r_loo2 is not None and not np.allclose(r_loo1, r_loo2)


def test_unified_v3_csls_neg_penalty_scale_and_unseen_depth_bins() -> None:
    rng = np.random.default_rng(141)
    N, D = 60, 16
    E = rng.standard_normal((N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    arts = np.arange(N, dtype=np.int64)
    u_items = [(np.array([0, 1, 2], dtype=np.int64), np.array([1.0, 1.0, 1.0], dtype=np.float32))]
    neg_items = [(np.array([3, 4], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32))]
    cfg = UnifiedV3Config(neg_local_penalty=0.5)
    # With r_hub=zeros, out_csls and out_loc must experience identical 1x neg_pen shift!
    spec = UnifiedViewSpec("v", E, np.zeros(N, dtype=np.float32), w_local=1.0, w_csls=1.0, csls_alpha=0.22)
    from eigenrhythm.model.unified_v3 import _score_one_view_unified
    _, loc_no_neg, csls_no_neg = _score_one_view_unified(spec, u_items, None, arts, cfg, user_neg_items=None)
    _, loc_neg, csls_neg = _score_one_view_unified(spec, u_items, None, arts, cfg, user_neg_items=neg_items)
    assert loc_no_neg is not None and loc_neg is not None and csls_no_neg is not None and csls_neg is not None
    diff_loc = loc_no_neg - loc_neg
    diff_csls = csls_no_neg - csls_neg
    assert np.allclose(diff_loc, diff_csls, atol=1e-5)

    # combine_track_and_artist_coherence(variance_preserve=True, unseen_mask=...) ignores seen tracks
    arts_d = np.concatenate([np.arange(30), np.repeat(np.arange(30, 32), 2), np.repeat(np.arange(32, 34), 20)]).astype(np.int64)
    tr = rng.standard_normal((4, len(arts_d))).astype(np.float32)
    ar = rng.standard_normal((4, len(arts_d))).astype(np.float32)
    unseen = np.ones((4, len(arts_d)), dtype=bool)
    unseen[:, :5] = False
    unseen[:, 34:38] = False  # 4 seen tracks in d>=16 bin
    c_clean = combine_track_and_artist_coherence(tr, ar, arts_d, beta=0.4, variance_preserve=True, unseen_mask=unseen)
    tr_pert = tr.copy()
    ar_pert = ar.copy()
    tr_pert[~unseen] = 999.0
    ar_pert[~unseen] = -999.0
    c_pert = combine_track_and_artist_coherence(tr_pert, ar_pert, arts_d, beta=0.4, variance_preserve=True, unseen_mask=unseen)
    assert np.allclose(c_clean[unseen], c_pert[unseen], atol=1e-6)


def test_attentive_stats_projector_zero_row_jitter_and_solve_eb_ridge_neg_default() -> None:
    torch.manual_seed(20)
    proj = AttentiveStatsCFProjector(view_dims=[32, 32], anchor_indices=(0,), proj_dim=16)
    proj.train()
    v0 = torch.nn.functional.normalize(torch.randn(8, 32), dim=-1)
    v1 = torch.nn.functional.normalize(torch.randn(8, 32), dim=-1)
    v1[0] = 0.0  # silent stem row!
    # Hook delta_mlp input to verify zero-row stays strictly zero AND norms are balanced
    captured: list[torch.Tensor] = []
    h = proj.delta_mlp[0].register_forward_hook(lambda _m, inp, _out: captured.append(inp[0].detach()))
    try:
        out = proj([v0, v1], noise_std=0.20)
    finally:
        h.remove()
    assert out.shape == (8, 16)
    x_in = captured[0]
    # Last 32 dims correspond to v1: row 0 must remain strictly zero (not random unit vector)!
    assert float(x_in[0, -32:].abs().max().item()) == 0.0
    # Active block norms (stats vs v0) must be balanced (~1:1, not 22:1 / 750:1)
    stats_norm = float(x_in[1, : proj.att_stats.out_dim].norm().item())
    v0_norm = float(x_in[1, proj.att_stats.out_dim : proj.att_stats.out_dim + 32].norm().item())
    assert 0.5 <= (stats_norm / max(v0_norm, 1e-6)) <= 2.0

    # solve_eb_ridge_weights_fast(..., user_neg_items=...) must NOT drop negatives when v3_cfg=None
    rng = np.random.default_rng(20)
    E = rng.standard_normal((40, 12)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    arts = np.arange(40, dtype=np.int64)
    u_items = [(np.array([0, 1, 2], dtype=np.int64), np.array([1.0, 1.0, 1.0], dtype=np.float32))]
    neg_items = [(np.array([5, 6], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32))]
    w_no_neg = solve_eb_ridge_weights_fast(E, u_items, arts, v3_cfg=None, user_neg_items=None)
    w_with_neg = solve_eb_ridge_weights_fast(E, u_items, arts, v3_cfg=None, user_neg_items=neg_items)
    w_explicit = solve_eb_ridge_weights_fast(E, u_items, arts, v3_cfg=UnifiedV3Config(), user_neg_items=neg_items)
    assert not np.allclose(w_no_neg, w_with_neg)
    assert np.allclose(w_with_neg, w_explicit, atol=1e-6)

    # Smoke train_attentive_stats_cf_projector to verify no_decay param groups train cleanly
    pairs = np.array([[i, (i + 7) % 40] for i in range(40)], dtype=np.int64)
    weights = np.ones(40, dtype=np.float32)
    m_tr, cf_emb = train_attentive_stats_cf_projector([E, E], pairs, weights, arts, proj_dim=16, steps=4, batch_size=16)
    assert cf_emb.shape == (40, 16) and np.all(np.isfinite(cf_emb))
    assert isinstance(m_tr, AttentiveStatsCFProjector)


def test_bench_1k_p6_cap2_retrieval_miss_separates_cap2_ceiling() -> None:
    N = 250
    # Artist 0 has 5 tracks (all targets for user 0 -> cap=2 ceiling < 1.0 even with 100% recall!)
    arts = np.arange(N, dtype=np.int64)
    arts[:5] = 0
    eval_users = [{"c_seen_artists": {249}, "c_test_tracks": {0, 1, 2, 3, 4}}]
    # Stage-1 ranks targets 0..4 at the very top (100% recall in top-200)
    sc = np.linspace(0.0, -10.0, N, dtype=np.float32)[None, :]
    modes, _ = bench_1k_p6.compute_stage1_stage2_headroom(
        eval_users, sc, sc, sc, sc, arts, n_boot=10,
    )
    dec = modes["flagship_art_coh"]["decomposition_cap2"]
    assert dec["artist_cap2_ceiling_cost"] > 0.0
    assert dec["stage1_cap2_retrieval_miss_top200"] == 0.0
    assert dec["oracle_full_cap2_ndcg@20"] == dec["oracle_top200_cap2_ndcg@20"]


# ---------------------------------------------------------------------------
# #6 (previews), #9, #16, #22 (harvest)
# ---------------------------------------------------------------------------


def test_harvest_previews_kana_v_digraphs_and_resolvers_guards(tmp_path: Path) -> None:
    assert h_previews._kana_romaji("ヴァ ヴィ ヴェ ヴォ ヴ") == "va vi ve vo vu"

    # _ytdlp_metadata_matches: fail closed on empty, karaoke, and wrong artist
    assert h_resolvers._ytdlp_metadata_matches("Underground Artist", "Home", {}) is False
    assert h_resolvers._ytdlp_metadata_matches(
        "Underground Artist", "Home", {"title": "Home (Karaoke Instrumental)", "uploader": "Karaoke King"}
    ) is False
    assert h_resolvers._ytdlp_metadata_matches(
        "Underground Artist", "Home", {"title": "Home", "uploader": "Wrong Artist"}
    ) is False
    assert h_resolvers._ytdlp_metadata_matches(
        "Aphex Twin", "Avril 14th", {"title": "Aphex Twin - Avril 14th", "uploader": "Warp Records"}
    ) is True

    # resolve_deezer / resolve_itunes reject empty strings & karaoke versions
    class _FakeHttp:
        def json(self, url, **kwargs):
            if "deezer" in url:
                return {"data": [
                    {"id": 1, "title": "Home (Karaoke Version)", "artist": {"name": "Band"}, "preview": "http://x/1.mp3", "readable": True},
                    {"id": 2, "title": "", "artist": {"name": ""}, "preview": "http://x/2.mp3", "readable": True},
                ]}
            return {"results": [
                {"trackId": 1, "trackName": "Home (Karaoke Version)", "artistName": "Band", "previewUrl": "http://x/1.m4a"},
                {"trackId": 2, "trackName": "", "artistName": "", "previewUrl": "http://x/2.m4a"},
            ]}

    cfg = Config({}, tmp_path)
    assert h_resolvers.resolve_deezer("", "", _FakeHttp(), cfg) is None
    assert h_resolvers.resolve_deezer("Band", "Home", _FakeHttp(), cfg) is None
    assert h_resolvers.resolve_itunes("", "", _FakeHttp(), cfg) is None
    assert h_resolvers.resolve_itunes("Band", "Home", _FakeHttp(), cfg) is None

    # _wait_for_slskd_file prefers matching parent directory + size over colliding basename
    wrong_dir = tmp_path / "wrong_album"
    right_dir = tmp_path / "right_album"
    wrong_dir.mkdir()
    right_dir.mkdir()
    (wrong_dir / "01.flac").write_bytes(b"x" * 2000)
    (right_dir / "01.flac").write_bytes(b"y" * 5000)

    class _FakeSlskd:
        def downloads(self):
            return [{"username": "u", "directories": [{"files": [{"filename": "right_album/01.flac", "state": "Completed, Succeeded"}]}]}]

    cand = h_slskd.Candidate("u", "right_album/01.flac", 5000, "flac", None, None, None, None, True, 100, 0)
    hit = h_resolvers._wait_for_slskd_file(_FakeSlskd(), cand, tmp_path, timeout_s=1.0, poll_s=0.0)
    assert hit == right_dir / "01.flac"


def test_harvest_underground_history_slskd_lbcf_neighbors_corpus_commercial() -> None:
    # underground.py: "Part 1 - Dawn" must NOT become fake artist "Part 1"
    def _fake_runner(_cmd, **_kwargs):
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "uploader": "Real Artist",
                "entries": [{"url": "https://x.bandcamp.com/track/part-1-dawn", "title": "Part 1 - Dawn", "duration": 180}],
            }),
            stderr="",
        )

    entries, err = h_underground.enumerate_ytdlp_page("https://x.bandcamp.com", ytdlp_bin="yt-dlp", runner=_fake_runner)
    assert err is None and len(entries) == 1
    assert entries[0]["artist"] == "Real Artist"
    assert entries[0]["title"] == "Part 1 - Dawn"

    # history.py: reject readable=False and reject "dj" == "dj khaled"
    class _FakeHistHttp:
        def json(self, url, **kwargs):
            return {"data": [
                {"id": 1, "title": "Track", "artist": {"name": "DJ Khaled"}, "preview": "http://x/1.mp3", "readable": True},
                {"id": 2, "title": "Track", "artist": {"name": "DJ"}, "preview": "http://x/2.mp3", "readable": False},
            ]}

    assert h_history._search(_FakeHistHttp(), "https://api.deezer.com", "DJ", "Track") is None

    # slskd_client.py: exact-match .mp3 outranks unrelated .flac
    c_flac = h_slskd.Candidate("u1", "Other/Completely Different.flac", 30_000_000, "flac", None, None, None, None, True, 1000, 0)
    c_mp3 = h_slskd.Candidate("u2", "Boards of Canada/Roygbiv.mp3", 5_000_000, "mp3", 320, None, None, None, True, 500, 0)
    ranked = h_slskd.rank_candidates([c_flac, c_mp3], "Boards of Canada", "Roygbiv")
    assert ranked[0] == c_mp3

    # listenbrainz_cf.py: multi-artist MBIDs do not bind secondary MBIDs to primary artist
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE tracks (id INT, artist TEXT, title TEXT)")
    con.execute("CREATE TABLE quodlibet_tracks (track_id INT, mb_artist_id TEXT, mb_track_id TEXT)")
    con.execute("CREATE TABLE lastfm_scrobbles (artist TEXT, title TEXT, mbid TEXT)")
    con.execute("CREATE TABLE listenbrainz_listens (artist TEXT, title TEXT, recording_mbid TEXT)")
    mb1 = "11111111-1111-1111-1111-111111111111"
    mb2 = "22222222-2222-2222-2222-222222222222"
    con.execute("INSERT INTO tracks VALUES (1, 'Artist One feat. Artist Two', 'Song')")
    con.execute("INSERT INTO quodlibet_tracks VALUES (1, ?, '')", (f"{mb1}\n{mb2}",))
    art_map, _ = h_lbcf._collect_catalog_mbids(con)
    assert art_map[mb1] == "artist one"
    assert art_map[mb2] == "artist two"
    con.close()

    # slskd_neighbors.py: preserve leading numeric band name "100 Gecs"
    assert h_neighbors.parse_shared_path("Music", "100 Gecs - money machine.flac")[:2] == ("100 Gecs", "money machine")
    assert h_neighbors.parse_shared_path("Music", "01 - 100 Gecs - money machine.flac")[:2] == ("100 Gecs", "money machine")
    assert h_neighbors.parse_shared_path("Artist/Album", "01 Track Name.flac") == ("Artist", "Track Name", "Album")

    # ug1k/corpus.py: reject exact-title remix
    remix = {"title": "Home (Club Remix)", "preview": "http://x/r.mp3"}
    assert ug_corpus._match_track_from_list("home", frozenset(), [remix]) is None

    # ug1k/commercial_apis.py: reject wrong artist even on exact title
    wrong_ytm = {"title": "Home", "artists": [{"name": "Completely Different Artist"}], "videoId": "abc"}
    assert commercial_apis._score_ug1k_ytm_candidate(wrong_ytm, "underground artist", "home", frozenset()) == 0.0


# ---------------------------------------------------------------------------
# #7 & #15: train_encoder_v2_colab.py & w3_train_worker.py
# ---------------------------------------------------------------------------


def test_colab_cli_tail_default_symmetric_prefix_guard_libopus_and_artist_pair_prob() -> None:
    colab_mod = _load_script_module("scripts/train_encoder_v2_colab.py", "train_encoder_v2_colab_mod")
    worker_mod = _load_script_module("scripts/w3_train_worker.py", "w3_train_worker_mod")

    # #7: --unmasked-tail-frac defaults to None so v22_defaults() 0.08 wins
    ns = colab_mod.parse_args(["--version", "v2.2", "--dry-run"])
    assert ns.unmasked_tail_frac is None
    base_v22 = colab_mod.TrainColabConfig.v22_defaults()
    assert base_v22.unmasked_tail_frac == pytest.approx(0.08)

    # #15a: Symmetric HF prefix guard & path traversal rejection in BOTH scripts
    for fn in (colab_mod._validate_hf_ckpt_prefix, worker_mod.validate_hf_ckpt_prefix):
        with pytest.raises(ValueError, match="Namespace isolation"):
            fn("v2.1", "wave3_v22_checkpoints")
        with pytest.raises(ValueError, match="Namespace isolation"):
            fn("v2.2", "wave3_v2_checkpoints")
        with pytest.raises(ValueError, match="traversal"):
            fn("v2.2", "foo/../wave3_v2_checkpoints")
        assert fn("v2.1", "wave3_v2_checkpoints") == "wave3_v2_checkpoints"
        assert fn("v2.2", "wave3_v22_checkpoints") == "wave3_v22_checkpoints"

    # #15b & #15c: libopus0 check not dead, and --stage2-artist-pair-prob forwarded
    dcfg = colab_mod.TrainColabConfig.v22_defaults(stage2_artist_pair_prob=0.25)
    script = colab_mod._build_remote_train_script(dcfg)
    assert "or soxr is not None" not in script
    assert "find_library('opus')" in script
    assert "--stage2-artist-pair-prob 0.25" in script


def test_w3_train_worker_stage2_val_ema_swap_restores_live_weights() -> None:
    worker_mod = _load_script_module("scripts/w3_train_worker.py", "w3_train_worker_mod2")
    from eigenrhythm.encoder_v2.distill import CFOnlyModelEMA

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cf_w = nn.Parameter(torch.ones(4, 4))

        def forward_cf_from_frozen_features(self, x: torch.Tensor, return_svd: bool = False) -> dict[str, torch.Tensor]:
            return {"cf_emb": x @ self.cf_w}

    class _DummyCrit:
        def __call__(self, oa, ob, **kwargs):
            loss = (oa["cf_emb"] - ob["cf_emb"]).pow(2).mean()
            return loss, {"loss_siglip": float(loss.item())}

    model = _DummyModel()
    ema = CFOnlyModelEMA(model, decay=0.9)
    with torch.no_grad():
        ema.shadow["cf_w"].fill_(2.0)  # distinct EMA shadow vs live 1.0

    vb = {
        "frozen_a": torch.eye(4),
        "frozen_b": torch.eye(4),
        "local_a": torch.arange(4),
        "local_b": torch.arange(4),
    }
    res = worker_mod.evaluate_stage2_cf_val(
        model, _DummyCrit(), [vb], device=torch.device("cpu"), ema=ema, use_ema=True,
    )
    assert "val_loss_siglip" in res and "val_mrr" in res
    # Live weights must be restored identically to 1.0 after EMA eval!
    assert torch.allclose(model.cf_w.detach(), torch.ones(4, 4))
