"""CPU regression tests for Wave-2 Audit Finding #14 (`personal_library_v2`)."""

from __future__ import annotations

import numpy as np

from eigenrhythm.bench.personal_library_v2 import (
    _safe_artist_key,
    build_inductive_personal_joint,
    calibrate_disjoint_artist_val_tau,
    calibrate_unseen_chrono_tau,
    fit_transform_inductive_whitener,
    score_personal_chrono_zero_leak,
    solve_contrastive_personal_ridge,
)


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels]
    neg = scores[~labels]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / max(pos.size * neg.size, 1))


def test_contrastive_ridge_beats_positive_only_collapse_with_shared_hub_offset() -> None:
    """Audit #14: balanced contrastive ridge separates taste signal even under a strong shared hub offset."""
    rng = np.random.default_rng(7)
    n_items = 200
    d = 32

    hub = np.zeros(d, dtype=np.float64)
    hub[0] = 3.0  # strong common hub direction shared by all tracks (with slight negative tilt on positives)
    taste = np.zeros(d, dtype=np.float64)
    taste[1] = 1.0

    # 80 positive tracks (first 40 train, next 40 test) and 120 negative/unplayed tracks (60 train, 60 test)
    emb = rng.standard_normal((n_items, d)) * 0.25
    is_pos = np.zeros(n_items, dtype=bool)
    is_pos[:40] = True
    is_pos[100:140] = True

    # Negatives have slightly larger hub projection than positives (causes positive-only ridge to invert!)
    emb[is_pos] += 0.8 * hub + 0.6 * taste
    emb[~is_pos] += 1.2 * hub - 0.6 * taste
    emb = (emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    train_mask = np.zeros(n_items, dtype=bool)
    train_mask[:100] = True
    test_mask = ~train_mask

    ev_i = np.arange(40, dtype=np.int64)
    ev_t = np.linspace(1_700_000_000.0, 1_700_100_000.0, 40)

    # Naive positive-only ridge (old buggy behavior): collapses because it aligns with hub direction!
    x_p = emb[ev_i].astype(np.float64)
    coef_pos_only = np.linalg.solve(x_p.T @ x_p + 8.0 * np.eye(d), x_p.sum(axis=0))
    s_pos_only = emb.astype(np.float64) @ coef_pos_only
    auc_pos_only = _roc_auc(s_pos_only[test_mask], is_pos[test_mask])

    # Fixed contrastive ridge: cancels common hub offset and isolates taste direction!
    s_contrastive = solve_contrastive_personal_ridge(
        emb, ev_i, ev_t, train_pool_mask=train_mask, lam=8.0, bg_scale=1.0
    )
    auc_contrastive = _roc_auc(s_contrastive[test_mask], is_pos[test_mask])

    assert auc_pos_only < 0.70
    assert auc_contrastive > 0.95


def test_inductive_whitener_invariant_to_held_out_artist_perturbations() -> None:
    """Audit #14: inductive PCA whitening fit on ~held_art_mask must be invariant to held-out tracks."""
    rng = np.random.default_rng(19)
    n_items = 80
    fit_mask = np.zeros(n_items, dtype=bool)
    fit_mask[:60] = True

    raw_a = rng.standard_normal((n_items, 32)).astype(np.float32)
    raw_b = raw_a.copy()
    # Wildly perturb held-out tracks [60:80]
    raw_b[60:] = rng.standard_normal((20, 32)).astype(np.float32) * 50.0 + 100.0

    wa = fit_transform_inductive_whitener(raw_a, fit_mask, k=16, seed=7)
    wb = fit_transform_inductive_whitener(raw_b, fit_mask, k=16, seed=7)
    assert np.allclose(wa[fit_mask], wb[fit_mask], atol=1e-6)

    # Also verify full multi-view joint builder invariance
    ja = build_inductive_personal_joint(raw_a, raw_a, raw_a, None, fit_mask, seed=7)
    jb = build_inductive_personal_joint(raw_b, raw_b, raw_b, None, fit_mask, seed=7)
    assert np.allclose(ja[fit_mask], jb[fit_mask], atol=1e-6)


def test_unseen_chrono_tau_excludes_in_sample_repeat_plays() -> None:
    """Audit #14: chrono tau calibration must exclude tracks already played before cutoff."""
    cutoff = 1_000
    keys = [f"k{i}" for i in range(12)]
    local_mask = np.ones(12, dtype=bool)
    held_art_mask = np.zeros(12, dtype=bool)
    held_art_mask[10:] = True

    # k0, k1: repeat plays (played BOTH before and after cutoff -> MUST be excluded!)
    # k2, k3: genuinely unseen post-cutoff plays (played ONLY >= cutoff -> included!)
    # k4..k9: unplayed negatives
    plays = {
        "k0": [500.0, 1200.0],
        "k1": [600.0, 1300.0],
        "k2": [1100.0],
        "k3": [1400.0],
    }
    scores_a = np.array([10.0, 10.0, 1.5, 1.2, -0.5, -0.2, 0.1, -0.8, 0.0, -0.3, 0.0, 0.0], dtype=np.float32)
    scores_b = scores_a.copy()
    # Massively perturb repeat-play scores k0, k1: calibrated tau MUST be identical!
    scores_b[0] = -999.0
    scores_b[1] = 999.0

    cal_a = calibrate_unseen_chrono_tau(scores_a, plays, keys, cutoff, local_mask=local_mask, held_art_mask=held_art_mask)
    cal_b = calibrate_unseen_chrono_tau(scores_b, plays, keys, cutoff, local_mask=local_mask, held_art_mask=held_art_mask)
    assert cal_a is not None and cal_b is not None
    assert cal_a["n_val_unseen_pos"] == 2
    assert cal_a["n_val_unseen_cand"] == 8  # 10 non-held local tracks minus 2 pre-cutoff tracks
    assert cal_a["tau"] == cal_b["tau"]


def test_disjoint_artist_val_tau_never_touches_held_out_artists_and_handles_empty_artists() -> None:
    """Audit #14 + #15: disjoint artist-val tau is invariant to held-out artists & empty artists don't collapse."""
    assert _safe_artist_key("t1", "") != _safe_artist_key("t2", "")
    assert _safe_artist_key("t1", "  ") != _safe_artist_key("t2", None)
    assert _safe_artist_key("t1", "Radiohead") == "Radiohead"

    rng = np.random.default_rng(42)
    n_items = 60
    keys = [f"t{i}" for i in range(n_items)]
    # 15 distinct artists, 4 tracks each; last 3 artists are held-out test artists
    art_of = {f"t{i}": f"artist_{i // 4}" for i in range(n_items)}
    local_mask = np.ones(n_items, dtype=bool)
    held_art_mask = np.array([int(art_of[k].split("_")[1]) >= 12 for k in keys], dtype=bool)

    mu_a = rng.standard_normal((n_items, 24)).astype(np.float32)
    c2_a = rng.standard_normal((n_items, 24)).astype(np.float32)
    mx_a = rng.standard_normal((n_items, 24)).astype(np.float32)
    # Give played tracks a learnable signal along dim 0
    plays_a = {f"t{i}": [1_700_000_000.0 + i * 10.0] for i in range(0, n_items, 2)}
    for i in range(0, n_items, 2):
        mu_a[i, 0] += 2.0
        c2_a[i, 0] += 2.0

    # Perturb held-out artist embeddings and plays drastically
    mu_b = mu_a.copy()
    c2_b = c2_a.copy()
    mx_b = mx_a.copy()
    mu_b[held_art_mask] = -100.0
    c2_b[held_art_mask] = 100.0
    mx_b[held_art_mask] = 50.0
    plays_b = {k: v for k, v in plays_a.items() if not held_art_mask[int(k[1:])]}

    cal_a = calibrate_disjoint_artist_val_tau(
        mu_a, c2_a, mx_a, None, keys=keys, art_of=art_of, plays_by_key=plays_a,
        local_mask=local_mask, held_art_mask=held_art_mask, seed=7,
    )
    cal_b = calibrate_disjoint_artist_val_tau(
        mu_b, c2_b, mx_b, None, keys=keys, art_of=art_of, plays_by_key=plays_b,
        local_mask=local_mask, held_art_mask=held_art_mask, seed=7,
    )
    assert cal_a is not None and cal_b is not None
    assert np.isfinite(cal_a["tau"]) and cal_a["tau"] > 0.0
    assert abs(cal_a["tau"] - cal_b["tau"]) < 1e-12


def test_chrono_zero_future_leakage_20seed_gaussian_noise_null() -> None:
    """Gate blocker #1: chrono scoring must never leak post-cutoff labels (20-seed Gaussian null ~0.50)."""
    n_items = 240
    cutoff = 1_700_000_000
    keys = [f"k{i}" for i in range(n_items)]
    local_mask = np.ones(n_items, dtype=bool)

    # Layout:
    #   [0..79]:   pre-cutoff played tracks (t < cutoff)
    #   [80..119]: post-cutoff unseen positives (t >= cutoff, chrono_pos=True)
    #   [120..159]: post-cutoff unseen skips in quodlibet (chrono_pos=False, no pre-cutoff activity)
    #   [160..239]: unplayed background tracks
    plays_a: dict[str, list[float]] = {}
    ql_a: dict[str, dict[str, int]] = {}
    for i in range(80):
        plays_a[f"k{i}"] = [float(cutoff - (i + 1) * 3600)]
    for i in range(80, 120):
        plays_a[f"k{i}"] = [float(cutoff + (i - 79) * 3600)]
    for i in range(120, 160):
        ql_a[f"k{i}"] = {"skip_count": 2, "play_count": 0, "last_played": 0, "last_started": 0}

    # Swapped future labels: swap which post-cutoff tracks are positives vs skips
    plays_b = {k: list(v) for k, v in plays_a.items() if int(k[1:]) < 80}
    ql_b: dict[str, dict[str, int]] = {}
    for i in range(120, 160):
        plays_b[f"k{i}"] = [float(cutoff + (i - 119) * 3600)]
    for i in range(80, 120):
        ql_b[f"k{i}"] = {"skip_count": 2, "play_count": 0, "last_played": 0, "last_started": 0}

    ch_idx = np.arange(80, 160, dtype=np.int64)
    ch_pos = np.array([i < 120 for i in ch_idx], dtype=bool)

    aucs: list[float] = []
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        mu = rng.standard_normal((n_items, 32)).astype(np.float32)
        c2 = rng.standard_normal((n_items, 32)).astype(np.float32)
        mx = rng.standard_normal((n_items, 32)).astype(np.float32)
        s_a = score_personal_chrono_zero_leak(
            mu, c2, mx, None,
            keys=keys,
            plays_by_key=plays_a,
            quodlibet_by_key=ql_a,
            local_mask=local_mask,
            cutoff=cutoff,
            seed=seed,
        )
        if seed == 0:
            # Strict mathematical proof: flipping post-cutoff labels cannot alter s_chrono by 1 bit
            s_b = score_personal_chrono_zero_leak(
                mu, c2, mx, None,
                keys=keys,
                plays_by_key=plays_b,
                quodlibet_by_key=ql_b,
                local_mask=local_mask,
                cutoff=cutoff,
                seed=seed,
            )
            assert np.array_equal(s_a, s_b)
        aucs.append(_roc_auc(s_a[ch_idx], ch_pos))

    mean_auc = float(np.mean(aucs))
    assert 0.46 < mean_auc < 0.54, f"20-seed Gaussian noise chrono AUC leaked: mean={mean_auc:.5f}"
