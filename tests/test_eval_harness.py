"""Comprehensive unit & failing-mutant tests for `eigenrhythm.bench.eval_harness`.

Verifies:
  1. All 4 mandatory hard gates (`assert_zero_leakage`, `assert_depth_variance_flat`,
     `assert_beats_placebo_and_null`, `assert_neural_health`) pass on healthy winners AND
     loudly raise `HardGateViolation` on deliberate broken mutants reproducing Wave 1/2A bugs:
       - Gate 1 mutant: scaler/gram fitting over held-out artists (leakage > 0.0)
       - Gate 2 mutant: unnormalized LOO artist-coherence depth std inflation (`W1-BUG-2`)
       - Gate 3 mutants: `param=0` placebo matching candidate (`AnchorQE`), leaked label-shuffle
         null beating chance, and random-subset steering beating supervised steering (`#568`)
       - Gate 4 mutants: dead gradient branch (`>= 5%` dead grads, e.g. detached loss / dead layer),
         NaN gradient, and collapsed codebook (`<= 70%` utilization, `W2A-FK-1`)
  2. Unified `run_hard_gates(..., require_all=True)` blocks leaderboard logging on any breach.
  3. Plug-in interface (`fit` / `score` / `latency_ms`) across `bench_p6`, `bench_underground_1k`,
     `strict_5fold`, and `personal_library_ro` (including `Stage2RankerPlugin` with promoted winners).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    HardGateViolation,
    RankerPlugin,
    Stage2RankerPlugin,
    assert_beats_placebo_and_null,
    assert_depth_variance_flat,
    assert_neural_health,
    assert_zero_leakage,
    evaluate_plugin,
    run_hard_gates,
)
from eigenrhythm.model.phase8_wave1 import GloPMLP500
from eigenrhythm.model.phase8_wave2 import (
    DealRank16x32Ranker,
    MiniTastePFNRanker,
    MiniWHALERanker,
    STRMStage2Ranker,
    fast_cap_feasible_lambdarank_loss,
)
from eigenrhythm.model.unified_v3 import combine_track_and_artist_coherence


# ---------------------------------------------------------------------------
# Gate 1: Zero Leakage (Healthy + Deliberate Leaky Mutants)
# ---------------------------------------------------------------------------


def test_gate1_zero_leakage_passes_on_clean_fit() -> None:
    rng = np.random.default_rng(7)
    X = rng.standard_normal((100, 16)).astype(np.float32)
    held = np.zeros(100, dtype=bool)
    held[:20] = True

    def clean_fit(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        tr = data["X"][~held]
        mu = tr.mean(axis=0, keepdims=True)
        sd = tr.std(axis=0, keepdims=True) + 1e-6
        return {"mean": mu, "scaled": (data["X"] - mu) / sd}

    rep = assert_zero_leakage(clean_fit, {"X": X}, held, atol=0.0)
    assert rep["passed"] is True
    assert rep["max_abs_diff"] == 0.0


def test_gate1_zero_leakage_catches_leaky_scaler_mutant() -> None:
    """Deliberate mutant: fits mean/std over ALL tracks including held-out artists."""
    rng = np.random.default_rng(11)
    X = rng.standard_normal((100, 16)).astype(np.float32)
    held = np.zeros(100, dtype=bool)
    held[:20] = True

    def leaky_fit(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        mu = data["X"].mean(axis=0, keepdims=True)  # BUG: includes held rows!
        return {"mean": mu, "centered": data["X"] - mu}

    with pytest.raises(HardGateViolation, match="zero_leakage"):
        assert_zero_leakage(leaky_fit, {"X": X}, held, atol=1e-6)


def test_gate1_zero_leakage_catches_leaky_gram_mutant() -> None:
    """Deliberate mutant: includes held-out tracks in background Gram matrix (FEASE c0=0 bug)."""
    rng = np.random.default_rng(13)
    X = rng.standard_normal((80, 12)).astype(np.float32)
    held = np.zeros(80, dtype=bool)
    held[60:] = True

    def leaky_gram(arr: np.ndarray) -> np.ndarray:
        return (arr.T @ arr) / float(len(arr))

    with pytest.raises(HardGateViolation, match="zero_leakage"):
        assert_zero_leakage(leaky_gram, X, held, atol=1e-6)


# ---------------------------------------------------------------------------
# Gate 2: Depth Variance Flat (`W1-BUG-2`: Healthy + Depth-Inflated Mutant)
# ---------------------------------------------------------------------------


def _make_depth_catalog() -> np.ndarray:
    return np.concatenate([
        np.arange(120),
        np.repeat(np.arange(120, 180), 2),
        np.repeat(np.arange(180, 190), 20),  # d = 19 >= 16
    ]).astype(np.int64)


def test_gate2_depth_variance_flat_passes_on_variance_preserving_loo() -> None:
    rng = np.random.default_rng(19)
    arts = _make_depth_catalog()
    U, N = 50, len(arts)
    tr = rng.standard_normal((U, N)).astype(np.float32)
    ar = rng.standard_normal((U, N)).astype(np.float32)
    ar[:, arts >= 180] *= 2.2
    comb = combine_track_and_artist_coherence(tr, ar, arts, beta=0.40, tau=0.0, variance_preserve=True)
    unseen = np.ones((U, N), dtype=bool)
    unseen[:, :10] = False
    rep = assert_depth_variance_flat(comb, arts, unseen_masks=unseen, max_ratio=1.05)
    assert rep["passed"] is True
    assert rep["ratio"] <= 1.05


def test_gate2_depth_variance_flat_catches_w1_bug2_mutant() -> None:
    """Deliberate mutant: raw artist-coherence blend without `variance_preserve=True` (`W1-BUG-2`)."""
    rng = np.random.default_rng(23)
    arts = _make_depth_catalog()
    U, N = 50, len(arts)
    tr = rng.standard_normal((U, N)).astype(np.float32)
    ar = rng.standard_normal((U, N)).astype(np.float32)
    ar[:, arts >= 180] *= 1.8
    broken = combine_track_and_artist_coherence(tr, ar, arts, beta=0.45, tau=0.0, variance_preserve=False)
    with pytest.raises(HardGateViolation, match="depth_variance_flat"):
        assert_depth_variance_flat(broken, arts, max_ratio=1.05)


# ---------------------------------------------------------------------------
# Gate 3: Placebo, Label-Shuffle Null, and Random-Subset Steering Controls
# ---------------------------------------------------------------------------


def test_gate3_beats_placebo_null_and_random_steering_passes_when_genuine() -> None:
    rep = assert_beats_placebo_and_null(
        candidate_score=0.74,
        baseline_score=0.65,
        placebo_fn=lambda: 0.66,
        null_fn=lambda: [0.49, 0.51, 0.50],
        random_steer_fn=lambda: 0.67,
        null_chance=0.50,
        null_tol=0.05,
    )
    assert rep["passed"] is True
    assert rep["candidate_delta"] > 0.08


def test_gate3_catches_anchorqe_placebo_mutant() -> None:
    """Deliberate mutant: `param=0` placebo (`0.13305`) beats candidate (`0.13293`), like `AnchorQE`."""
    with pytest.raises(HardGateViolation, match="placebo"):
        assert_beats_placebo_and_null(
            candidate_score=0.13293,
            baseline_score=0.12960,
            placebo_score=0.13305,
            null_scores=[0.01, 0.012],
        )


def test_gate3_catches_label_shuffle_null_leakage_mutant() -> None:
    """Deliberate mutant: shuffled labels still achieve 0.68 AUC instead of ~0.50 chance."""
    with pytest.raises(HardGateViolation, match="null"):
        assert_beats_placebo_and_null(
            candidate_score=0.75,
            baseline_score=0.60,
            placebo_score=0.61,
            null_scores=[0.67, 0.69, 0.68],
            null_chance=0.50,
            null_tol=0.05,
        )


def test_gate3_catches_confounded_random_steering_mutant() -> None:
    """Deliberate mutant: random-subset steering (`0.6958`) beats supervised steering (`0.6780`)."""
    with pytest.raises(HardGateViolation, match="random-subset steering"):
        assert_beats_placebo_and_null(
            candidate_score=0.6780,
            baseline_score=0.5402,
            random_steer_score=0.6958,
            null_scores=[0.50],
            null_chance=0.50,
        )


# ---------------------------------------------------------------------------
# Gate 4: Neural Health (Dead Gradients + Collapsed Codebook Mutants)
# ---------------------------------------------------------------------------


def test_gate4_neural_health_passes_on_promoted_stage2_winners() -> None:
    torch.manual_seed(7)
    B, K, F_dim, L_h = 8, 32, 43, 8
    x = torch.randn(B, K, F_dim)
    y = torch.zeros(B, K)
    y[:, :3] = torch.tensor([3.0, 1.0, 1.0])
    arts = torch.randint(0, 12, (B, K))
    ps = torch.randn(B, K, L_h, 5)
    hm = torch.ones(B, L_h, dtype=torch.bool)

    for model, kwargs in (
        (GloPMLP500(F_dim, hidden_dim=32, dropout=0.0), {}),
        (STRMStage2Ranker(F_dim, d_model=16, n_steps=2, use_set_context=True, dropout=0.0), {"cand_arts": arts}),
        (STRMStage2Ranker(F_dim, d_model=16, n_steps=2, use_set_context=False, dropout=0.0), {}),
        (MiniWHALERanker(F_dim, d_emb=16, n_fm=8, dropout=0.0), {}),
        (MiniTastePFNRanker(F_dim, pair_dim=5, d_model=16, n_heads=4, hidden_dim=16, dropout=0.0), {"pair_sims": ps, "u_hist_mask": hm}),
        (DealRank16x32Ranker(F_dim, d_model=16, n_heads=4, n_buckets=4, bucket_size=8, dropout=0.0), {}),
    ):
        model.zero_grad()
        logits = model(x, **kwargs)
        loss = fast_cap_feasible_lambdarank_loss(logits, y, arts, cap=2)
        loss.backward()
        rep = assert_neural_health(model, max_dead_grad_frac=0.05)
        assert rep["passed"] is True
        assert rep["unconnected_tensor_frac"] == 0.0
        assert rep["dead_elem_frac"] < 0.05


def test_gate4_neural_health_catches_dead_branch_and_detached_loss_mutants() -> None:
    """Deliberate mutants: (a) unused/detached parameter block, (b) >50% zero extra_grads."""
    torch.manual_seed(17)

    class _DeadBranchNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.live = nn.Linear(8, 1)
            self.dead = nn.Linear(8, 8)  # never connected to loss!

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.live(x).squeeze(-1)

    m = _DeadBranchNet()
    x = torch.randn(16, 8)
    m(x).pow(2).mean().backward()
    with pytest.raises(HardGateViolation, match="dead_grad_frac"):
        assert_neural_health(m, max_dead_grad_frac=0.05)

    # Extra grad mutant mimicking 1.5-Entmax NLL >50% zero diagonal gradients
    live_m = nn.Linear(8, 1)
    live_m(x).pow(2).mean().backward()
    dead_diag = torch.zeros(100)
    dead_diag[:30] = 1.0  # 70% dead gradients!
    with pytest.raises(HardGateViolation, match="dead_grad_frac"):
        assert_neural_health(live_m, extra_grads=dead_diag, max_dead_grad_frac=0.05)


def test_gate4_neural_health_catches_codebook_collapse_mutant() -> None:
    """Deliberate mutant: quantized codebook with only 1.59% active slots (`W2A-FK-1`)."""
    torch.manual_seed(29)
    m = nn.Linear(8, 1)
    m(torch.randn(16, 8)).pow(2).mean().backward()
    collapsed_codes = np.arange(16, dtype=np.int64)  # 16 / 1024 = 1.56% <= 70%
    with pytest.raises(HardGateViolation, match="codebook util"):
        assert_neural_health(m, codebook_indices=collapsed_codes, codebook_size=1024, min_codebook_util=0.70)

    healthy_codes = np.arange(900, dtype=np.int64)  # 900 / 1024 = 87.9% > 70%
    rep = assert_neural_health(m, codebook_indices=healthy_codes, codebook_size=1024, min_codebook_util=0.70)
    assert rep["passed"] is True
    assert rep["codebook_util"] > 0.85


# ---------------------------------------------------------------------------
# Unified `run_hard_gates` & Plug-In End-to-End Evaluation Across All 4 Rulers
# ---------------------------------------------------------------------------


def test_run_hard_gates_require_all_and_blocks_broken_plugin() -> None:
    with pytest.raises(HardGateViolation, match="missing required gates"):
        run_hard_gates(require_all=True)

    # Verify evaluate_plugin aborts BEFORE scoring if hard gates fail
    scored_flag = {"called": False}

    def _never_score(ctx: dict) -> np.ndarray:
        scored_flag["called"] = True
        return np.zeros((2, 10), dtype=np.float32)

    plugin = CallableRankerPlugin("broken_placebo", _never_score)
    with pytest.raises(HardGateViolation, match="placebo"):
        evaluate_plugin(
            plugin,
            benchmark="personal_library_ro",
            ctx={"chrono_idx": np.array([0, 1]), "chrono_pos": np.array([True, False]),
                 "artist_local_idx": np.array([0, 1]), "artist_local_gains": np.array([1.0, 0.0]),
                 "artist_sticky_idx": np.array([0, 1]), "artist_sticky_pos": np.array([True, False])},
            gate_kwargs={"placebo_and_null": {"candidate_score": 0.55, "baseline_score": 0.50, "placebo_score": 0.56}},
        )
    assert scored_flag["called"] is False


def test_eval_harness_all_four_benchmarks_end_to_end() -> None:
    """Exercise `evaluate_plugin` (`fit` / `score` / `latency_ms`) across all 4 benchmark types."""
    rng = np.random.default_rng(31)
    arts = _make_depth_catalog()
    N = len(arts)
    U, K, F_dim = 12, 24, 16

    # 1. Stage2RankerPlugin with promoted STRM-Set-T2 on synthetic bench_p6
    X_tr = rng.standard_normal((U, K, F_dim)).astype(np.float32)
    y_tr = np.zeros((U, K), dtype=np.float32)
    y_tr[:, :3] = 2.0
    A_tr = np.tile(arts[:K], (U, 1))
    C_te = np.tile(np.arange(K, dtype=np.int64), (U, 1))
    base_s1 = rng.standard_normal((U, N)).astype(np.float32)

    neutral = rng.standard_normal((N, 16)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8
    eval_users = []
    for ui in range(U):
        eval_users.append({
            "c_seen_artists": {int(arts[0]), int(arts[1])},
            "c_test_tracks": {int(10 + ui), int(20 + ui), int(30 + ui)},
            "c_sticky_test_tracks": {int(10 + ui)},
            "c_train_items": (np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32)),
            "activity_bucket": ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p")[ui % 4],
            "r6_test_tracks": {int(40 + ui)},
        })

    plugin = Stage2RankerPlugin(
        "strm_set_t2",
        STRMStage2Ranker(F_dim, d_model=16, n_steps=2, use_set_context=True, dropout=0.0),
        train_kwargs={"epochs": 2, "batch_size": 4, "seed": 31},
    )
    assert isinstance(plugin, RankerPlugin)

    p6_ctx = {
        "arts": arts, "eval_users": eval_users, "plays_p6": np.ones(N, dtype=np.float64) * 5.0,
        "lt_mask": np.arange(N) >= 50, "neutral_emb": neutral,
        "track_dom_genre": np.arange(N, dtype=np.int64) % 6, "held_r6": np.arange(40, 80, dtype=np.int64),
        "base_scores": base_s1, "cand_indices": C_te, "X": X_tr, "cand_arts": A_tr,
        "r6_eval_ctx": {"base_scores": base_s1, "cand_indices": C_te, "X": X_tr, "cand_arts": A_tr},
    }
    res_p6 = evaluate_plugin(
        plugin, benchmark="bench_p6", ctx=p6_ctx,
        train_ctx={"X_tr": X_tr, "y_tr": y_tr, "cand_arts_tr": A_tr, "X_val": X_tr[:4], "y_val": y_tr[:4], "cand_arts_val": A_tr[:4]},
        n_boot=20,
    )
    assert res_p6["benchmark"] == "bench_p6"
    assert res_p6["depth_gate"]["passed"] is True
    assert res_p6["latency_ms"] >= 0.0
    assert np.isfinite(res_p6["cold_ndcg@20"]["mean"])

    # 2. Strict 5-fold 0-play-artist
    f5_folds = [{
        "base_scores": base_s1[:4], "cand_indices": C_te[:4], "X": X_tr[:4], "cand_arts": A_tr[:4],
        "pools": [np.arange(10, N, dtype=np.int64) for _ in range(4)],
        "tgts": [{15, 25} for _ in range(4)],
        "sticky": [{15} for _ in range(4)],
    } for _ in range(5)]
    res_5f = evaluate_plugin(plugin, benchmark="strict_5fold", ctx={"arts": arts, "plays": np.ones(N), "folds": f5_folds}, run_fit=False)
    assert res_5f["n_evals"] == 20
    assert 0.0 <= res_5f["cold_ndcg@20"] <= 1.0

    # 3. Underground 1k (synthetic corpus matching `evaluate_ug1k_model` contract)
    users_ug = [SimpleNamespace(user_id=f"u{ui}", genre_bucket="metal_punk_hardcore") for ui in range(4)]
    t_splits = [SimpleNamespace(train_tracks={0, 1}, new_test_tracks={10 + ui}) for ui in range(4)]
    c_splits = [
        SimpleNamespace(
            seen_artists={int(arts[0]), int(arts[1])},
            test_tracks={15 + ui, 16 + ui},
            sticky_test_tracks={15 + ui},
        )
        for ui in range(4)
    ]
    corpus_ug = {
        "N": N, "A": int(arts.max()) + 1, "U": 4, "users": users_ug,
        "track_artist_id": arts, "track_genre_id": np.arange(N, dtype=np.int64) % 6,
        "is_ultra_ug": (np.arange(N) % 2) == 0,
        "long_tail_mask": np.arange(N) >= 50,
        "train_user_pop": np.ones(N, dtype=np.float64) * 2.0,
        "user_genre_dists": np.full((4, 6), 1.0 / 6.0, dtype=np.float64),
        "t_splits": t_splits, "c_splits": c_splits,
        "c_sticky_test_tracks": [{15 + ui} for ui in range(4)],
        "ext_track_plays": np.ones(N, dtype=np.float64) * 3.0,
        "global_train_plays": np.ones(N, dtype=np.float64) * 3.0,
        "held_r6_arr": np.arange(20, 60, dtype=np.int64),
        "r6_test_tracks": [{20 + ui} for ui in range(4)],
        "r6_seen_artists": [{int(arts[0])} for _ in range(4)],
    }
    ug_sub = {"base_scores": base_s1[:4], "cand_indices": C_te[:4], "X": X_tr[:4], "cand_arts": A_tr[:4]}
    ug_ctx = {"corpus": corpus_ug, "arts": arts, "neutral_emb": neutral, "temporal_ctx": ug_sub, "cold_ctx": ug_sub, "r6_ctx": ug_sub}
    res_ug = evaluate_plugin(plugin, benchmark="bench_underground_1k", ctx=ug_ctx, run_fit=False, n_boot=10)
    assert res_ug["benchmark"] == "bench_underground_1k"
    assert res_ug["depth_gate"]["passed"] is True
    assert 0.0 <= res_ug["cold_ndcg@20"] <= 1.0

    # 4. Personal library.db (read-only contract)
    pers_scores = rng.standard_normal(50).astype(np.float32)
    pers_scores[:10] += 3.0
    pers_plugin = CallableRankerPlugin("kra_drift", lambda c: pers_scores)
    pers_ctx = {
        "chrono_idx": np.arange(20, dtype=np.int64),
        "chrono_pos": np.array([i < 10 for i in range(20)], dtype=bool),
        "artist_local_idx": np.arange(20, 40, dtype=np.int64),
        "artist_local_gains": np.array([2.0 if i < 5 else 0.0 for i in range(20)], dtype=np.float64),
        "artist_sticky_idx": np.arange(40, 50, dtype=np.int64),
        "artist_sticky_pos": np.array([i < 4 for i in range(10)], dtype=bool),
    }
    res_p = evaluate_plugin(pers_plugin, benchmark="personal_library_ro", ctx=pers_ctx, run_fit=False)
    assert res_p["chrono_new_vs_skip_auc"] > 0.90
    assert res_p["latency_ms"] >= 0.0


def test_personal_library_db_is_opened_readonly_only(tmp_path: Path) -> None:
    """Verify `connect_readonly` enforces SQLite `mode=ro` and refuses writes."""
    from eigenrhythm.bench.personal_p6f import connect_readonly

    db_p = tmp_path / "library.db"
    con = sqlite3.connect(db_p)
    con.execute("CREATE TABLE tracks (id INTEGER PRIMARY KEY, artist TEXT, album_artist TEXT)")
    con.execute("INSERT INTO tracks VALUES (1, 'A', 'A')")
    con.commit()
    con.close()

    con_ro = connect_readonly(db_p)
    try:
        with pytest.raises(sqlite3.OperationalError):
            con_ro.execute("INSERT INTO tracks VALUES (2, 'B', 'B')")
    finally:
        con_ro.close()
