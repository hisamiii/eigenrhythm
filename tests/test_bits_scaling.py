"""Unit and mutant-resistant tests for zero-leakage bits-per-play and Chinchilla scaling in `eval_harness`."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    HardGateViolation,
    assert_zero_leakage,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
    evaluate_plugin,
    fit_chinchilla_bayes_floor,
)


def _reference_bits_per_play_f64(
    scores: np.ndarray,
    pos_mask: np.ndarray,
    cand_mask: np.ndarray,
    tau: float,
    pop_prior: np.ndarray | None = None,
    pop_floor: float = 1e-12,
) -> dict[str, float | None]:
    """Slow, transparent float64 reference implementation for cross-checking."""
    sc = np.asarray(scores, dtype=np.float64)
    pm = np.asarray(pos_mask, dtype=bool)
    cm = np.asarray(cand_mask, dtype=bool)
    user_bpps, play_bpps = [], []
    user_unif, play_unif = [], []
    user_pop, play_pop = [], []
    raw_pop = np.asarray(pop_prior, dtype=np.float64) if pop_prior is not None else None

    for u in range(sc.shape[0]):
        pos_idx = np.flatnonzero(pm[u])
        if len(pos_idx) == 0:
            continue
        c_idx = np.flatnonzero(cm[u])
        logits = sc[u, c_idx] / float(tau)
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        pos_in_c = np.searchsorted(c_idx, pos_idx)
        bits_u = -np.log2(probs[pos_in_c])
        user_bpps.append(float(np.mean(bits_u)))
        play_bpps.extend(bits_u.tolist())
        u_bits = math.log2(len(c_idx))
        user_unif.append(u_bits)
        play_unif.extend([u_bits] * len(pos_idx))
        if raw_pop is not None:
            r_u = raw_pop if raw_pop.ndim == 1 else raw_pop[u]
            rc = r_u[c_idx]
            tot = float(np.sum(rc))
            pq = np.maximum(rc / tot, pop_floor) if tot > 0.0 else np.full(len(c_idx), pop_floor, dtype=np.float64)
            pq /= np.sum(pq)
            pbits_u = -np.log2(pq[pos_in_c])
            user_pop.append(float(np.mean(pbits_u)))
            play_pop.extend(pbits_u.tolist())

    return {
        "bits_per_play": float(np.mean(user_bpps)),
        "bits_per_play_micro": float(np.mean(play_bpps)),
        "uniform_bits": float(np.mean(user_unif)),
        "uniform_bits_micro": float(np.mean(play_unif)),
        "pop_bits": float(np.mean(user_pop)) if raw_pop is not None else None,
        "pop_bits_micro": float(np.mean(play_pop)) if raw_pop is not None else None,
    }


# ---------------------------------------------------------------------------
# 1. Proper Scoring Rule & Disjoint-Val Temperature Calibration
# ---------------------------------------------------------------------------


def test_proper_scoring_rule_true_distribution_beats_miscalibrated_and_wrong() -> None:
    """True log-probabilities minimize expected bits_per_play (strictly proper scoring rule)."""
    rng = np.random.default_rng(101)
    n_u, n_i = 600, 32
    true_logits = rng.normal(0.0, 1.3, size=(n_u, n_i))
    true_logits -= true_logits.max(axis=1, keepdims=True)
    p_true = np.exp(true_logits)
    p_true /= p_true.sum(axis=1, keepdims=True)
    entropy_bits = float(np.mean(-np.sum(p_true * np.log2(np.maximum(p_true, 1e-300)), axis=1)))

    # Draw 1 positive play per user from the true categorical distribution
    pos = np.zeros((n_u, n_i), dtype=bool)
    cdf = np.cumsum(p_true, axis=1)
    draws = rng.random(n_u)
    for u in range(n_u):
        y = int(np.searchsorted(cdf[u], draws[u]))
        pos[u, min(y, n_i - 1)] = True

    true_m = compute_bits_per_play_metrics(np.log(p_true), pos, tau=1.0)
    overconf_m = compute_bits_per_play_metrics(np.log(p_true), pos, tau=0.25)
    underconf_m = compute_bits_per_play_metrics(np.log(p_true), pos, tau=4.0)
    wrong_m = compute_bits_per_play_metrics(-np.log(p_true), pos, tau=1.0)

    assert abs(true_m["bits_per_play"] - entropy_bits) < 0.15
    assert true_m["bits_per_play"] < overconf_m["bits_per_play"] - 0.5
    assert true_m["bits_per_play"] < underconf_m["bits_per_play"] - 0.5
    assert true_m["bits_per_play"] < wrong_m["bits_per_play"] - 3.0
    assert true_m["bits_saved_vs_uniform"] > 0.5
    assert wrong_m["bits_saved_vs_uniform"] < 0.0


def test_overconfident_wrong_model_penalized_vs_val_calibrated() -> None:
    """Overconfident noisy model is heavily penalized at tau=1.0; disjoint val calibration fixes it."""
    rng = np.random.default_rng(202)
    n_val, n_te, n_i = 200, 300, 64

    def _sample_split(n_u: int) -> tuple[np.ndarray, np.ndarray]:
        latent = rng.normal(0.0, 1.0, size=(n_u, n_i))
        probs = np.exp(latent - latent.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        pos = np.zeros((n_u, n_i), dtype=bool)
        for u in range(n_u):
            pos[u, rng.choice(n_i, p=probs[u])] = True
        # Overconfident model: 8x logit scale + additive noise (creates confident wrong predictions)
        raw_scores = 8.0 * (0.7 * latent + 0.7 * rng.normal(0.0, 1.0, size=(n_u, n_i)))
        return raw_scores.astype(np.float32), pos

    val_scores, val_pos = _sample_split(n_val)
    te_scores, te_pos = _sample_split(n_te)

    cal = calibrate_softmax_temperature(val_scores, val_pos)
    assert cal["tau"] > 5.0
    assert cal["converged"] is True
    assert cal["prob_sum_max_err"] < 1e-6
    assert cal["val_bits_per_play"] < cal["uncalibrated_val_bits_per_play"] - 5.0

    te_uncal = compute_bits_per_play_metrics(te_scores, te_pos, tau=1.0)
    te_cal = compute_bits_per_play_metrics(te_scores, te_pos, tau=cal["tau"])

    # Overconfident uncalibrated model is catastrophically worse than uniform
    assert te_uncal["bits_per_play"] > te_uncal["uniform_bits"] + 5.0
    assert te_uncal["bits_saved_vs_uniform"] < -5.0
    # Disjoint-val calibrated temperature strictly beats uniform and uncalibrated
    assert te_cal["bits_per_play"] < te_cal["uniform_bits"]
    assert te_cal["bits_saved_vs_uniform"] > 0.1
    assert te_cal["bits_per_play"] < te_uncal["bits_per_play"] - 5.0


def test_calibration_scale_shift_invariance_and_edge_regimes() -> None:
    """Calibrated tau scales linearly with score scale, is shift-invariant, and handles edge cases."""
    rng = np.random.default_rng(303)
    n_u, n_i = 80, 24
    s = rng.normal(0.0, 1.0, size=(n_u, n_i))
    cand = rng.random((n_u, n_i)) > 0.15
    pos = np.zeros((n_u, n_i), dtype=bool)
    for u in range(n_u):
        c_idx = np.flatnonzero(cand[u])
        logits = 1.6 * s[u, c_idx]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        pos[u, rng.choice(c_idx, size=2, replace=False, p=p)] = True

    c0 = calibrate_softmax_temperature(s, pos, cand)
    scale = 3.7
    c_scaled = calibrate_softmax_temperature(s * scale, pos, cand)
    assert c_scaled["tau"] == pytest.approx(c0["tau"] * scale, rel=1e-4)
    assert c_scaled["val_bits_per_play"] == pytest.approx(c0["val_bits_per_play"], abs=1e-6)

    shifts = rng.uniform(-50.0, 50.0, size=(n_u, 1))
    c_shifted = calibrate_softmax_temperature(s + shifts, pos, cand)
    assert c_shifted["tau"] == pytest.approx(c0["tau"], rel=1e-5)
    assert c_shifted["val_bits_per_play"] == pytest.approx(c0["val_bits_per_play"], abs=1e-6)

    # Constant scores -> clean tau=1.0 and exact uniform_bits
    c_const = calibrate_softmax_temperature(np.full((n_u, n_i), 4.2), pos, cand)
    assert c_const["tau"] == pytest.approx(1.0)
    assert c_const["prob_sum_max_err"] < 1e-10

    # Anti-correlated scores -> tau hits upper bound cleanly (never <= 0 or NaN)
    c_anti = calibrate_softmax_temperature(-2.0 * s, pos, cand, tau_bounds=(1e-2, 500.0))
    assert c_anti["tau"] > 100.0
    assert c_anti["tau"] <= 500.0
    assert c_anti["prob_sum_max_err"] < 1e-6

    # Micro objective vs user_mean objective with unequal positives per user
    pos_unbal = np.zeros((n_u, n_i), dtype=bool)
    for u in range(n_u):
        c_idx = np.flatnonzero(cand[u])
        k_pos = 1 if u < n_u // 2 else 5
        pos_unbal[u, c_idx[:k_pos]] = True
    c_u = calibrate_softmax_temperature(s, pos_unbal, cand, objective="user_mean")
    c_m = calibrate_softmax_temperature(s, pos_unbal, cand, objective="micro")
    assert c_u["tau"] > 0.0 and c_m["tau"] > 0.0
    assert c_u["objective"] == "user_mean" and c_m["objective"] == "micro"


# ---------------------------------------------------------------------------
# 2. Zero-Leakage Gate Verification (Healthy + Deliberate Leaky Mutant)
# ---------------------------------------------------------------------------


def test_zero_leakage_disjoint_val_tau_passes_gate1_and_catches_leaky_mutant() -> None:
    """Gate 1 passes when tau is fit strictly on val users and fails if test users leak into tau."""
    rng = np.random.default_rng(404)
    n_tot, n_i = 120, 32
    held_test = np.zeros(n_tot, dtype=bool)
    held_test[60:] = True  # second half = held-out test users

    scores = rng.normal(0.0, 1.5, size=(n_tot, n_i))
    pos = np.zeros((n_tot, n_i), dtype=bool)
    for u in range(n_tot):
        p = np.exp(scores[u] - scores[u].max())
        p /= p.sum()
        pos[u, rng.choice(n_i, p=p)] = True

    data = {"scores": scores, "pos": pos}

    def clean_val_fit(d: dict[str, np.ndarray]) -> dict[str, float]:
        cal = calibrate_softmax_temperature(d["scores"][~held_test], d["pos"][~held_test])
        return {"tau": cal["tau"], "val_bpp": cal["val_bits_per_play"]}

    rep = assert_zero_leakage(clean_val_fit, data, held_test, atol=0.0)
    assert rep["passed"] is True
    assert rep["max_abs_diff"] == 0.0

    # Deliberate leaky mutant: tunes tau on ALL users (val + held-out test)!
    def leaky_all_fit(d: dict[str, np.ndarray]) -> dict[str, float]:
        cal = calibrate_softmax_temperature(d["scores"], d["pos"])
        return {"tau": cal["tau"], "val_bpp": cal["val_bits_per_play"]}

    with pytest.raises(HardGateViolation, match="zero_leakage"):
        assert_zero_leakage(leaky_all_fit, data, held_test, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Exact Uniform/Pop Sanity Checks, Micro vs Macro, Edge Cases & Speed
# ---------------------------------------------------------------------------


def test_uniform_bits_exact_sanity_and_micro_vs_macro_difference() -> None:
    """Verify exact log2(|C_u|) uniform_bits, micro vs macro weighting, and 1-candidate edge case."""
    n_i = 64
    cand_sizes = [2, 8, 16, 64]
    pos_counts = [1, 2, 1, 4]
    n_u = len(cand_sizes)
    cand = np.zeros((n_u, n_i), dtype=bool)
    pos = np.zeros((n_u, n_i), dtype=bool)
    for u, (nc, np_) in enumerate(zip(cand_sizes, pos_counts)):
        cand[u, :nc] = True
        pos[u, :np_] = True

    # Constant scores -> exact uniform_bits
    const_scores = np.full((n_u, n_i), 7.5, dtype=np.float64)
    m = compute_bits_per_play_metrics(const_scores, pos, cand, tau=2.3)

    expected_unif_macro = float(np.mean([math.log2(nc) for nc in cand_sizes]))
    expected_unif_micro = float(sum(np_ * math.log2(nc) for nc, np_ in zip(cand_sizes, pos_counts)) / sum(pos_counts))
    assert expected_unif_macro != pytest.approx(expected_unif_micro)

    assert m["uniform_bits"] == pytest.approx(expected_unif_macro, abs=1e-12)
    assert m["uniform_bits_micro"] == pytest.approx(expected_unif_micro, abs=1e-12)
    assert m["bits_per_play"] == pytest.approx(expected_unif_macro, abs=1e-12)
    assert m["bits_per_play_micro"] == pytest.approx(expected_unif_micro, abs=1e-12)
    assert m["bits_saved_vs_uniform"] == pytest.approx(0.0, abs=1e-12)
    assert m["bits_saved_vs_uniform_micro"] == pytest.approx(0.0, abs=1e-12)
    assert m["pop_bits"] is None
    assert m["bits_saved_vs_pop"] is None
    assert m["n_users"] == n_u
    assert m["n_positives"] == sum(pos_counts)

    # Non-constant scores cross-checked against transparent float64 reference
    rng = np.random.default_rng(505)
    sc = rng.normal(0.0, 2.0, size=(n_u, n_i))
    m_sc = compute_bits_per_play_metrics(sc, pos, cand, tau=1.3)
    ref = _reference_bits_per_play_f64(sc, pos, cand, tau=1.3)
    assert m_sc["bits_per_play"] == pytest.approx(ref["bits_per_play"], abs=1e-12)
    assert m_sc["bits_per_play_micro"] == pytest.approx(ref["bits_per_play_micro"], abs=1e-12)

    # Single-candidate edge case -> exact 0.0 bits
    m_single = compute_bits_per_play_metrics(
        np.array([[3.0, -9.0]]), np.array([[True, False]]), np.array([[True, False]]),
        tau=1.0, pop_prior=np.array([0.0, 1.0]),
    )
    assert m_single["bits_per_play"] == pytest.approx(0.0, abs=1e-12)
    assert m_single["uniform_bits"] == pytest.approx(0.0, abs=1e-12)
    assert m_single["pop_bits"] == pytest.approx(0.0, abs=1e-12)


def test_pop_prior_cmi_identity_and_zero_count_floor_smoothing() -> None:
    """Verify bits_saved_vs_pop == 0 for log(pop_prior), positive CMI for taste, and no log2(0)."""
    rng = np.random.default_rng(606)
    n_u, n_i = 80, 48
    pop_counts = np.exp(rng.normal(2.0, 1.5, size=n_i))
    pop_counts[:6] = 0.0  # cold items with 0 train plays -> must be floor-smoothed, never log2(0)!
    pop_prior = pop_counts / pop_counts.sum()

    cand = rng.random((n_u, n_i)) > 0.1
    pos = np.zeros((n_u, n_i), dtype=bool)
    for u in range(n_u):
        c_idx = np.flatnonzero(cand[u])
        # Guarantee some users hit a zero-play cold track
        pos[u, c_idx[0]] = True
        pos[u, c_idx[-1]] = True

    # 1. Exact identity: scores = log(post-mask smoothed pop_prior) at tau=1.0 -> bits_saved_vs_pop == 0
    pop_logits = np.zeros((n_u, n_i), dtype=np.float64)
    for u in range(n_u):
        c_idx = np.flatnonzero(cand[u])
        rc = pop_prior[c_idx]
        pq = np.maximum(rc / rc.sum(), 1e-12)
        pq /= pq.sum()
        pop_logits[u, c_idx] = np.log(pq)
    m_pop_model = compute_bits_per_play_metrics(pop_logits, pos, cand, tau=1.0, pop_prior=pop_prior, pop_floor=1e-12)
    ref = _reference_bits_per_play_f64(pop_logits, pos, cand, tau=1.0, pop_prior=pop_prior, pop_floor=1e-12)
    assert math.isfinite(m_pop_model["pop_bits"])
    assert m_pop_model["pop_bits"] == pytest.approx(ref["pop_bits"], abs=1e-11)
    assert m_pop_model["bits_per_play"] == pytest.approx(m_pop_model["pop_bits"], abs=1e-11)
    assert m_pop_model["bits_saved_vs_pop"] == pytest.approx(0.0, abs=1e-11)
    assert m_pop_model["bits_saved_vs_pop_micro"] == pytest.approx(0.0, abs=1e-11)

    # 2. Uniform pop_prior -> pop_bits == uniform_bits
    m_unif_pop = compute_bits_per_play_metrics(pop_logits, pos, cand, tau=1.0, pop_prior=np.ones(n_i))
    assert m_unif_pop["pop_bits"] == pytest.approx(m_unif_pop["uniform_bits"], abs=1e-12)
    assert m_unif_pop["bits_saved_vs_pop"] == pytest.approx(m_unif_pop["bits_saved_vs_uniform"], abs=1e-12)

    # 3. Personalized audio model beating popularity yields positive conditional mutual information
    audio_scores = np.where(pos, 4.0, 0.0) + 0.1 * rng.standard_normal((n_u, n_i))
    m_audio = compute_bits_per_play_metrics(audio_scores, pos, cand, tau=1.0, pop_prior=pop_prior)
    assert m_audio["bits_saved_vs_pop"] > 1.0
    assert m_audio["bits_saved_vs_uniform"] > 1.0


def test_validation_guards_and_masked_nonfinite_isolation() -> None:
    """Reject invalid tau/masks/valid-NaNs while isolating non-finite values on masked-out items."""
    scores = np.array([[1.0, 2.0, 3.0], [0.5, -0.5, 1.5]], dtype=np.float64)
    pos = np.array([[True, False, False], [False, True, False]], dtype=bool)
    cand = np.array([[True, True, False], [True, True, False]], dtype=bool)

    with pytest.raises(ValueError, match="tau"):
        compute_bits_per_play_metrics(scores, pos, cand, tau=0.0)
    with pytest.raises(ValueError, match="tau"):
        compute_bits_per_play_metrics(scores, pos, cand, tau=-1.0)
    with pytest.raises(ValueError, match="tau"):
        compute_bits_per_play_metrics(scores, pos, cand, tau=float("nan"))

    # Positive outside candidate mask must fail loudly
    bad_pos = np.array([[False, False, True], [False, True, False]], dtype=bool)
    with pytest.raises(ValueError, match="subset"):
        compute_bits_per_play_metrics(scores, bad_pos, cand, tau=1.0)

    # All-zero or negative pop_prior must fail loudly
    with pytest.raises(ValueError, match="positive"):
        compute_bits_per_play_metrics(scores, pos, cand, tau=1.0, pop_prior=np.zeros(3))
    with pytest.raises(ValueError, match="non-negative"):
        compute_bits_per_play_metrics(scores, pos, cand, tau=1.0, pop_prior=np.array([1.0, -0.1, 1.0]))

    # Non-finite on VALID candidate fails loudly; non-finite on MASKED-OUT item is cleanly ignored
    scores_valid_nan = scores.copy()
    scores_valid_nan[0, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_bits_per_play_metrics(scores_valid_nan, pos, cand, tau=1.0)

    scores_masked_inf = scores.copy()
    scores_masked_inf[0, 2] = np.inf
    scores_masked_inf[1, 2] = np.nan
    m_clean = compute_bits_per_play_metrics(scores, pos, cand, tau=1.0)
    m_masked = compute_bits_per_play_metrics(scores_masked_inf, pos, cand, tau=1.0)
    assert m_masked["bits_per_play"] == pytest.approx(m_clean["bits_per_play"], abs=1e-12)


def test_fast_vectorized_1000x17303_accuracy_and_speed() -> None:
    """Verify fast vectorized path matches exact float64 reference and handles 1,000 x 17,303 swiftly."""
    rng = np.random.default_rng(707)
    n_u, n_i = 1000, 17303
    scores = rng.standard_normal((n_u, n_i)).astype(np.float32)
    cand = rng.random((n_u, n_i)) > 0.05
    pos = np.zeros((n_u, n_i), dtype=bool)
    for u in range(n_u):
        pos[u, np.flatnonzero(cand[u])[:4]] = True
    pop = rng.random(n_i).astype(np.float64) + 0.01
    pop /= pop.sum()

    # Warmup + timed runs
    _ = compute_bits_per_play_metrics(scores, pos, cand, tau=0.8, pop_prior=pop)
    times_ms = []
    out = {}
    for _ in range(3):
        t0 = time.perf_counter()
        out = compute_bits_per_play_metrics(scores, pos, cand, tau=0.8, pop_prior=pop)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert min(times_ms) < 150.0, f"1000x17303 bits_per_play too slow: {times_ms}"

    # Verify numerical accuracy against exact float64 on a 25-user slice triggered through fast path
    # (confirming the fast path itself by checking a 20x17303 = 346,060 > 262,144 slice)
    sub_s, sub_p, sub_c = scores[:20].copy(), pos[:20], cand[:20]
    # Also inject a masked-out +inf and huge +1e6 score to exercise the fast-path row fallback!
    masked_cols0 = np.flatnonzero(~sub_c[0])
    masked_cols1 = np.flatnonzero(~sub_c[1])
    if len(masked_cols0) > 0:
        sub_s[0, masked_cols0[0]] = np.float32(np.inf)
    if len(masked_cols1) > 0:
        sub_s[1, masked_cols1[0]] = np.float32(1e6)

    fast_sub = compute_bits_per_play_metrics(sub_s, sub_p, sub_c, tau=0.8, pop_prior=pop)
    ref_sub = _reference_bits_per_play_f64(scores[:20], sub_p, sub_c, tau=0.8, pop_prior=pop)
    assert fast_sub["bits_per_play"] == pytest.approx(ref_sub["bits_per_play"], abs=1e-4)
    assert fast_sub["bits_per_play_micro"] == pytest.approx(ref_sub["bits_per_play_micro"], abs=1e-4)
    assert fast_sub["pop_bits"] == pytest.approx(ref_sub["pop_bits"], abs=1e-4)
    assert fast_sub["uniform_bits"] == pytest.approx(ref_sub["uniform_bits"], abs=1e-10)
    assert out["n_users"] == n_u and out["n_positives"] == 4 * n_u


# ---------------------------------------------------------------------------
# 4. Empirical Chinchilla Scaling-Law / Bayes-Ceiling Fitter (`L_inf`)
# ---------------------------------------------------------------------------


def test_chinchilla_noiseless_exact_recovery_and_input_formats() -> None:
    """Recover exact (L_inf, A, alpha, B, beta) and pct_of_bayes_optimal on noiseless 4x4 scaling grid."""
    ns = np.array([1e4, 1e5, 1e6, 1e7])
    ds = np.array([1e3, 1e4, 1e5, 1e6])
    nn, dd = np.meshgrid(ns, ds)
    n_f, d_f = nn.ravel(), dd.ravel()
    true_linf, true_a, true_alpha, true_b, true_beta = 8.20, 120.0, 0.42, 45.0, 0.35
    l_clean = true_linf + true_a / (n_f ** true_alpha) + true_b / (d_f ** true_beta)
    uniform_bits = 14.08

    tuples = [(float(n), float(d), float(lv)) for n, d, lv in zip(n_f, d_f, l_clean)]
    dicts = [{"N_params": n, "D_samples": d, "bits_per_play": lv} for n, d, lv in tuples]
    arr = np.column_stack([n_f, d_f, l_clean])

    fit_t = fit_chinchilla_bayes_floor(tuples, uniform_bits=uniform_bits, n_boot=40, seed=7)
    fit_d = fit_chinchilla_bayes_floor(dicts, uniform_bits=uniform_bits, n_boot=0, seed=7)
    fit_a = fit_chinchilla_bayes_floor(arr, uniform_bits=uniform_bits, n_boot=0, seed=7)

    assert fit_t["L_inf"] == pytest.approx(true_linf, abs=1e-4)
    assert fit_t["alpha"] == pytest.approx(true_alpha, abs=1e-3)
    assert fit_t["beta"] == pytest.approx(true_beta, abs=1e-3)
    assert fit_t["A"] == pytest.approx(true_a, rel=2e-2)
    assert fit_t["B"] == pytest.approx(true_b, rel=2e-2)
    assert fit_t["rmse_bits"] < 1e-5
    assert fit_t["r2"] > 0.999999
    assert fit_t["converged"] is True

    # Exact pct_of_bayes_optimal identity
    expected_pct = (uniform_bits - float(np.min(l_clean))) / (uniform_bits - fit_t["L_inf"])
    assert fit_t["pct_of_bayes_optimal"] == pytest.approx(expected_pct, abs=1e-12)
    assert len(fit_t["pct_of_bayes_optimal_per_point"]) == len(l_clean)
    assert fit_t["L_inf_ci"]["n_boot"] == 40
    assert fit_t["L_inf_ci"]["ci_lo"] <= fit_t["L_inf"] + 1e-4
    assert fit_t["L_inf_ci"]["ci_hi"] >= fit_t["L_inf"] - 1e-4

    # All three input formats yield identical parameter estimates
    assert fit_d["L_inf"] == pytest.approx(fit_t["L_inf"], abs=1e-8)
    assert fit_a["L_inf"] == pytest.approx(fit_t["L_inf"], abs=1e-8)


def test_chinchilla_noisy_plus_outlier_recovery_and_bootstrap_ci() -> None:
    """Huber L-BFGS-B recovers L_inf under Gaussian noise + outlier with well-calibrated bootstrap CI."""
    rng = np.random.default_rng(808)
    ns = np.array([1e4, 5e4, 2e5, 1e6, 5e6])
    ds = np.array([2e3, 1e4, 5e4, 2.5e5, 1e6])
    nn, dd = np.meshgrid(ns, ds)
    n_f, d_f = nn.ravel(), dd.ravel()
    true_linf = 7.60
    l_clean = true_linf + 90.0 / (n_f ** 0.40) + 60.0 / (d_f ** 0.36)
    l_noisy = l_clean + rng.normal(0.0, 0.025, size=len(l_clean))
    l_noisy[0] += 0.65  # severe outlier that Huber must dampen

    fit = fit_chinchilla_bayes_floor(
        np.column_stack([n_f, d_f, l_noisy]),
        uniform_bits=14.0,
        huber_delta=0.05,
        n_boot=120,
        ci_level=0.95,
        seed=808,
    )
    assert abs(fit["L_inf"] - true_linf) < 0.15
    ci = fit["L_inf_ci"]
    assert ci["ci_lo"] < ci["ci_hi"]
    assert ci["ci_lo"] - 0.05 <= true_linf <= ci["ci_hi"] + 0.05
    assert fit["pct_of_bayes_optimal_ci"] is not None
    assert fit["pct_of_bayes_optimal_ci"]["ci_lo"] < fit["pct_of_bayes_optimal_ci"]["ci_hi"]


def test_chinchilla_data_vs_param_bottleneck_diagnostics() -> None:
    """Correctly distinguishes data-limited, param-limited, and balanced regimes at frontier."""
    ns = np.array([1e4, 1e5, 1e6, 1e7])
    ds = np.array([1e3, 1e4, 1e5, 1e6])
    nn, dd = np.meshgrid(ns, ds)
    n_f, d_f = nn.ravel(), dd.ravel()

    # Data-limited: huge data excess at frontier (1e7, 1e6), tiny param excess
    l_data = 8.0 + 15.0 / (n_f ** 0.50) + 200.0 / (d_f ** 0.30)
    fit_data = fit_chinchilla_bayes_floor(np.column_stack([n_f, d_f, l_data]), n_boot=0)
    bn_d = fit_data["data_vs_param_bottleneck"]
    assert bn_d["dominant"] == "data_limited"
    assert bn_d["data_excess_frac"] > 0.85
    assert bn_d["gain_2x_data_bits"] > bn_d["gain_2x_params_bits"]

    # Param-limited: huge param excess at frontier, tiny data excess
    l_param = 8.0 + 400.0 / (n_f ** 0.32) + 8.0 / (d_f ** 0.55)
    fit_param = fit_chinchilla_bayes_floor(np.column_stack([n_f, d_f, l_param]), n_boot=0)
    bn_p = fit_param["data_vs_param_bottleneck"]
    assert bn_p["dominant"] == "param_limited"
    assert bn_p["param_excess_frac"] > 0.85
    assert bn_p["gain_2x_params_bits"] > bn_p["gain_2x_data_bits"]

    # Balanced at explicit eval_point where A/N^alpha == B/D^beta
    l_bal = 8.0 + 100.0 / (n_f ** 0.50) + 100.0 / (d_f ** 0.50)
    fit_bal = fit_chinchilla_bayes_floor(
        np.column_stack([n_f, d_f, l_bal]), eval_point=(1e5, 1e5), n_boot=0,
    )
    bn_b = fit_bal["data_vs_param_bottleneck"]
    assert bn_b["dominant"] == "balanced"
    assert abs(bn_b["param_excess_frac"] - 0.5) < 0.05
    assert abs(bn_b["data_excess_frac"] - 0.5) < 0.05


def test_chinchilla_minimum_4_points_bounds_and_validation() -> None:
    """Supports exact minimum 4 measurements, enforces parameter bounds, and rejects invalid inputs."""
    # Exact 4 points (1D scaling in D at fixed N)
    pts_4 = [(1e6, 1e3, 10.5), (1e6, 1e4, 9.4), (1e6, 1e5, 8.9), (1e6, 1e6, 8.65)]
    fit4 = fit_chinchilla_bayes_floor(pts_4, uniform_bits=14.0, n_boot=30, seed=11)
    assert fit4["L_inf"] >= 0.0
    assert fit4["A"] >= 0.0 and fit4["B"] >= 0.0
    assert fit4["alpha"] > 0.0 and fit4["beta"] > 0.0
    assert fit4["L_inf"] < 8.65
    assert fit4["identifiable"] is False
    assert fit4["underdetermined"] is True
    assert fit4["data_vs_param_bottleneck"]["dominant"] == "unidentifiable"
    assert len(fit4["warnings"]) >= 1

    # Mutant resistance: even on adversarial upward-sloping loss, bounds hold strictly
    adv_pts = [(1e4, 1e3, 8.0), (1e5, 1e4, 8.5), (1e6, 1e5, 9.0), (1e7, 1e6, 9.5)]
    fit_adv = fit_chinchilla_bayes_floor(adv_pts, n_boot=10, seed=13)
    assert fit_adv["L_inf"] >= 0.0
    assert fit_adv["A"] >= 0.0 and fit_adv["B"] >= 0.0
    assert fit_adv["alpha"] > 0.0 and fit_adv["beta"] > 0.0

    # Validation errors
    with pytest.raises(ValueError, match=">= 4"):
        fit_chinchilla_bayes_floor(pts_4[:3])
    with pytest.raises(ValueError, match="N_params > 0"):
        fit_chinchilla_bayes_floor([(0.0, 1e3, 9.0), *pts_4[1:]])
    with pytest.raises(ValueError, match="vary"):
        fit_chinchilla_bayes_floor([(1e5, 1e4, 9.0)] * 4)


# ---------------------------------------------------------------------------
# 5. Backward-Compatible Wiring into `eval_harness.py` Runners
# ---------------------------------------------------------------------------


def test_eval_harness_optional_bits_metrics_wiring_is_backward_compatible() -> None:
    """Existing eval_harness calls remain unchanged; opt-in bits_metrics works cleanly with disjoint val."""
    rng = np.random.default_rng(909)
    arts = np.concatenate([
        np.arange(120),
        np.repeat(np.arange(120, 180), 2),
        np.repeat(np.arange(180, 190), 20),
    ]).astype(np.int64)
    n_i = len(arts)
    n_u = 8

    base_te = rng.standard_normal((n_u, n_i)).astype(np.float32)
    base_te -= base_te.mean(axis=0, keepdims=True)
    # Match d==0 and d>=16 std so synthetic random scores cleanly satisfy Gate 2
    base_te[:, :120] /= float(base_te[:, :120].std())
    base_te[:, 240:] /= float(base_te[:, 240:].std())
    base_val = rng.standard_normal((n_u, n_i)).astype(np.float32)
    neutral = rng.standard_normal((n_i, 8)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8

    def _make_users(offset: int) -> list[dict]:
        return [{
            "c_seen_artists": {int(arts[0]), int(arts[1])},
            "c_test_tracks": {int(offset + ui), int(offset + 20 + ui)},
            "c_sticky_test_tracks": {int(offset + ui)},
            "c_train_items": (np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32)),
            "activity_bucket": ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p")[ui % 4],
            "r6_test_tracks": {int(60 + ui)},
        } for ui in range(n_u)]

    plugin = CallableRankerPlugin("linear_test", lambda c: c["base_scores"])
    p6_ctx = {
        "arts": arts, "eval_users": _make_users(10), "plays_p6": np.ones(n_i, dtype=np.float64) * 5.0,
        "lt_mask": np.arange(n_i) >= 50, "neutral_emb": neutral,
        "track_dom_genre": np.arange(n_i, dtype=np.int64) % 6, "held_r6": np.arange(60, 100, dtype=np.int64),
        "base_scores": base_te,
    }
    val_ctx = {"arts": arts, "eval_users": _make_users(12), "base_scores": base_val}
    pop_prior = np.linspace(1.0, 10.0, n_i)

    # Default call: completely unchanged (no bits_metrics key)
    res_default = evaluate_plugin(plugin, benchmark="bench_p6", ctx=p6_ctx, run_fit=False, n_boot=10)
    assert "bits_metrics" not in res_default

    # Opt-in with disjoint val_ctx and train-only pop_prior
    res_bits = evaluate_plugin(
        plugin, benchmark="bench_p6", ctx=p6_ctx, run_fit=False, n_boot=10,
        val_ctx=val_ctx, pop_prior=pop_prior,
    )
    bm = res_bits["bits_metrics"]
    assert bm["tau_source"] == "disjoint_val"
    assert bm["tau"] > 0.0
    assert bm["val_calibration"]["tau"] == pytest.approx(bm["tau"])
    assert math.isfinite(bm["bits_per_play"])
    assert math.isfinite(bm["bits_saved_vs_pop"])

    # Perturbing test scores must NOT alter the disjoint val tau!
    p6_ctx_pert = dict(p6_ctx, base_scores=base_te * 5.0 + 3.0)
    res_bits_pert = evaluate_plugin(
        plugin, benchmark="bench_p6", ctx=p6_ctx_pert, run_fit=False, n_boot=10,
        val_ctx=val_ctx, pop_prior=pop_prior,
    )
    assert res_bits_pert["bits_metrics"]["tau"] == bm["tau"]

    # Opt-in on strict_5fold with explicit fixed bits_tau (no pop_prior -> None)
    f5_folds = [{
        "base_scores": base_te[:4],
        "pools": [np.arange(10, n_i, dtype=np.int64) for _ in range(4)],
        "tgts": [{15, 25} for _ in range(4)],
        "sticky": [{15} for _ in range(4)],
    }]
    res_5f = evaluate_plugin(
        plugin, benchmark="strict_5fold", ctx={"arts": arts, "plays": np.ones(n_i), "folds": f5_folds},
        run_fit=False, bits_tau=1.5,
    )
    assert res_5f["bits_metrics"]["tau"] == pytest.approx(1.5)
    assert res_5f["bits_metrics"]["tau_source"] == "fixed_external"
    assert res_5f["bits_metrics"]["pop_bits"] is None
    assert res_5f["bits_metrics"]["bits_saved_vs_pop"] is None

    # Opt-in on bench_underground_1k with default fixed tau=1.0
    users_ug = [SimpleNamespace(user_id=f"u{ui}", genre_bucket="metal_punk_hardcore") for ui in range(4)]
    t_splits = [SimpleNamespace(train_tracks={0, 1}, new_test_tracks={10 + ui}) for ui in range(4)]
    c_splits = [
        SimpleNamespace(seen_artists={int(arts[0]), int(arts[1])}, test_tracks={15 + ui}, sticky_test_tracks={15 + ui})
        for ui in range(4)
    ]
    corpus_ug = {
        "N": n_i, "A": int(arts.max()) + 1, "U": 4, "users": users_ug,
        "track_artist_id": arts, "track_genre_id": np.arange(n_i, dtype=np.int64) % 6,
        "is_ultra_ug": (np.arange(n_i) % 2) == 0, "long_tail_mask": np.arange(n_i) >= 50,
        "train_user_pop": np.ones(n_i, dtype=np.float64) * 2.0,
        "user_genre_dists": np.full((4, 6), 1.0 / 6.0, dtype=np.float64),
        "t_splits": t_splits, "c_splits": c_splits, "c_sticky_test_tracks": [{15 + ui} for ui in range(4)],
        "ext_track_plays": np.ones(n_i, dtype=np.float64) * 3.0,
        "global_train_plays": np.ones(n_i, dtype=np.float64) * 3.0,
        "held_r6_arr": np.arange(20, 60, dtype=np.int64),
        "r6_test_tracks": [{20 + ui} for ui in range(4)],
        "r6_seen_artists": [{int(arts[0])} for _ in range(4)],
    }
    ug_sub = {"base_scores": base_te[:4]}
    ug_ctx = {"corpus": corpus_ug, "arts": arts, "neutral_emb": neutral, "temporal_ctx": ug_sub, "cold_ctx": ug_sub, "r6_ctx": ug_sub}
    res_ug = evaluate_plugin(
        plugin, benchmark="bench_underground_1k", ctx=ug_ctx, run_fit=False, n_boot=10,
        include_bits_metrics=True,
    )
    assert res_ug["bits_metrics"]["tau"] == pytest.approx(1.0)
    assert res_ug["bits_metrics"]["tau_source"] == "fixed_default_1.0"


# ---------------------------------------------------------------------------
# 6. Adversarial Gate Regressions (Blockers 1-5 & Minor Notes)
# ---------------------------------------------------------------------------


def test_calibrate_above_262k_normal_10x_sharp_tau_and_shifts() -> None:
    """Blocker 1: calibrate_softmax_temperature never crashes or drifts above 262,144 elements."""
    rng = np.random.default_rng(1001)
    n_u, n_i = 100, 3000  # 300,000 > 262,144
    scores_f32 = rng.standard_normal((n_u, n_i)).astype(np.float32)
    cand = rng.random((n_u, n_i)) > 0.05
    pos = np.zeros((n_u, n_i), dtype=bool)
    # Plant realistic sharp but non-degenerate positives (sampled from softmax(scores / 0.15))
    # so the true optimal tau is strictly interior (~0.15) and scales cleanly by 10x.
    for u in range(n_u):
        c_idx = np.flatnonzero(cand[u])
        logits = scores_f32[u, c_idx].astype(np.float64) / 0.15
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        pos[u, rng.choice(c_idx, p=p)] = True

    # Normal float32 with sharp interior optimal tau (~0.15)
    cal0 = calibrate_softmax_temperature(scores_f32, pos, cand)
    assert 0.05 < cal0["tau"] < 0.5
    assert cal0["prob_sum_max_err"] < 1e-6

    # 10x scaled float32 scores
    cal_10x = calibrate_softmax_temperature(scores_f32 * np.float32(10.0), pos, cand)
    assert cal_10x["tau"] == pytest.approx(cal0["tau"] * 10.0, rel=1e-3)
    assert cal_10x["val_bits_per_play"] == pytest.approx(cal0["val_bits_per_play"], abs=1e-5)
    assert cal_10x["prob_sum_max_err"] < 1e-6

    # Perfectly separable sharp-tau boundary case (tau -> tau_lo)
    scores_sep = scores_f32.copy()
    pos_sep = np.zeros_like(pos)
    for u in range(n_u):
        c_idx = np.flatnonzero(cand[u])
        best_pos = c_idx[np.argmax(scores_sep[u, c_idx])]
        pos_sep[u, best_pos] = True
        scores_sep[u, best_pos] += np.float32(3.5)
    cal_sharp = calibrate_softmax_temperature(scores_sep, pos_sep, cand, tau_bounds=(1e-3, 10.0))
    assert cal_sharp["tau"] > 0.0
    assert cal_sharp["prob_sum_max_err"] < 1e-6

    # +1e5 shift on float32 (preserve float32 representation) and +1e7 shift on float64
    cal_shift_f32 = calibrate_softmax_temperature(scores_f32 + np.float32(1e5), pos, cand)
    assert cal_shift_f32["prob_sum_max_err"] < 1e-6

    scores_f64 = scores_f32.astype(np.float64)
    cal_f64 = calibrate_softmax_temperature(scores_f64, pos, cand)
    cal_shift_f64 = calibrate_softmax_temperature(scores_f64 + 1e7, pos, cand)
    assert cal_shift_f64["tau"] == pytest.approx(cal_f64["tau"], rel=1e-5)
    assert cal_shift_f64["val_bits_per_play"] == pytest.approx(cal_f64["val_bits_per_play"], abs=1e-6)
    assert cal_shift_f64["prob_sum_max_err"] < 1e-6


def test_large_matrix_shift_invariance_1e7_and_pop_floor_1e45() -> None:
    """Blocker 2: exact +1e7 shift invariance and float64 pop_floor=1e-45 above 262,144 elements."""
    rng = np.random.default_rng(1002)
    n_u, n_i = 100, 3000  # 300,000 > 262,144
    scores_f64 = rng.standard_normal((n_u, n_i))
    cand = rng.random((n_u, n_i)) > 0.05
    pos = np.zeros((n_u, n_i), dtype=bool)
    for u in range(n_u):
        c_idx = np.flatnonzero(cand[u])
        pos[u, c_idx[0]] = True
        pos[u, c_idx[1]] = True

    # +1e7 shift invariance in float64 must hold to machine precision (~1e-9, not 4.15e-2!)
    m_base = compute_bits_per_play_metrics(scores_f64, pos, cand, tau=0.7)
    m_shift = compute_bits_per_play_metrics(scores_f64 + 1e7, pos, cand, tau=0.7)
    assert m_shift["bits_per_play"] == pytest.approx(m_base["bits_per_play"], abs=1e-8)
    assert m_shift["bits_per_play_micro"] == pytest.approx(m_base["bits_per_play_micro"], abs=1e-8)

    # pop_floor = 1e-45 (below float32 min normal 1.17e-38) with zero-count positive cold items
    pop = rng.random(n_i) + 0.01
    pop[:20] = 0.0  # ensure pos at c_idx[0]/c_idx[1] frequently hits zero-count cold items
    pop /= pop.sum()
    m_pop = compute_bits_per_play_metrics(scores_f64, pos, cand, tau=0.7, pop_prior=pop, pop_floor=1e-45)
    ref_pop = _reference_bits_per_play_f64(scores_f64, pos, cand, tau=0.7, pop_prior=pop, pop_floor=1e-45)
    assert math.isfinite(m_pop["pop_bits"])
    assert m_pop["pop_bits"] == pytest.approx(ref_pop["pop_bits"], abs=1e-9)
    assert m_pop["pop_bits_micro"] == pytest.approx(ref_pop["pop_bits_micro"], abs=1e-9)
    assert m_pop["bits_per_play"] == pytest.approx(ref_pop["bits_per_play"], abs=1e-9)


def test_chinchilla_identifiability_collinear_1d_and_underdetermined() -> None:
    """Blocker 3: expose identifiability diagnostics and never fabricate bottleneck on unidentifiable designs."""
    # 1. Well-posed 4x4 grid -> identifiable=True, no warnings
    ns = np.array([1e4, 1e5, 1e6, 1e7])
    ds = np.array([1e3, 1e4, 1e5, 1e6])
    nn, dd = np.meshgrid(ns, ds)
    n_f, d_f = nn.ravel(), dd.ravel()
    l_grid = 8.0 + 100.0 / (n_f ** 0.40) + 50.0 / (d_f ** 0.35)
    fit_ok = fit_chinchilla_bayes_floor(np.column_stack([n_f, d_f, l_grid]), n_boot=0)
    assert fit_ok["identifiable"] is True
    assert fit_ok["underdetermined"] is False
    assert fit_ok["warnings"] == []
    assert fit_ok["dof"] == 11
    assert fit_ok["n_unique_N"] == 4 and fit_ok["n_unique_D"] == 4
    assert abs(fit_ok["log_nd_corr"]) < 1e-6
    assert fit_ok["data_vs_param_bottleneck"]["dominant"] in ("data_limited", "param_limited", "balanced")

    # 2. Collinear D = 20 * N (compute-optimal ray) -> unidentifiable with collinearity warning
    n_col = np.geomspace(1e4, 1e7, 8)
    d_col = 20.0 * n_col
    l_col = 8.0 + 100.0 / (n_col ** 0.40) + 50.0 / (d_col ** 0.35)
    fit_col = fit_chinchilla_bayes_floor(np.column_stack([n_col, d_col, l_col]), n_boot=0)
    assert fit_col["identifiable"] is False
    assert abs(fit_col["log_nd_corr"]) >= 0.999
    assert any("collinear_log_ND" in w for w in fit_col["warnings"])
    assert fit_col["data_vs_param_bottleneck"]["dominant"] == "unidentifiable"
    assert fit_col["data_vs_param_bottleneck"]["identifiable"] is False

    # 3. Fixed-N 1D sweep (8 points) -> unidentifiable with constant_N warning
    d_1d = np.geomspace(1e3, 1e6, 8)
    n_1d = np.full_like(d_1d, 1e6)
    l_1d = 8.2 + 50.0 / (d_1d ** 0.35)
    fit_1dn = fit_chinchilla_bayes_floor(np.column_stack([n_1d, d_1d, l_1d]), n_boot=0)
    assert fit_1dn["identifiable"] is False
    assert fit_1dn["n_unique_N"] == 1 and fit_1dn["n_unique_D"] == 8
    assert fit_1dn["log_nd_corr"] is None
    assert any("constant_N" in w for w in fit_1dn["warnings"])
    assert fit_1dn["data_vs_param_bottleneck"]["dominant"] == "unidentifiable"

    # 4. Fixed-D 1D sweep (8 points) -> unidentifiable with constant_D warning
    fit_1dd = fit_chinchilla_bayes_floor(np.column_stack([d_1d, n_1d, l_1d]), n_boot=0)
    assert fit_1dd["identifiable"] is False
    assert fit_1dd["n_unique_D"] == 1 and fit_1dd["n_unique_N"] == 8
    assert any("constant_D" in w for w in fit_1dd["warnings"])
    assert fit_1dd["data_vs_param_bottleneck"]["dominant"] == "unidentifiable"

    # 5. 4-point non-collinear 2D sweep -> underdetermined (dof = -1), unidentifiable
    pts_under = [
        (1e4, 1e3, 8.0 + 100.0 / (1e4 ** 0.4) + 50.0 / (1e3 ** 0.35)),
        (1e6, 1e3, 8.0 + 100.0 / (1e6 ** 0.4) + 50.0 / (1e3 ** 0.35)),
        (1e4, 1e6, 8.0 + 100.0 / (1e4 ** 0.4) + 50.0 / (1e6 ** 0.35)),
        (1e6, 1e6, 8.0 + 100.0 / (1e6 ** 0.4) + 50.0 / (1e6 ** 0.35)),
    ]
    fit_u4 = fit_chinchilla_bayes_floor(pts_under, n_boot=0)
    assert fit_u4["underdetermined"] is True
    assert fit_u4["dof"] == -1
    assert fit_u4["identifiable"] is False
    assert any("underdetermined" in w for w in fit_u4["warnings"])
    assert fit_u4["data_vs_param_bottleneck"]["dominant"] == "unidentifiable"


def test_chinchilla_narrow_alpha_beta_bounds_no_crash() -> None:
    """Blocker 4: valid narrow alpha_bounds=(0.001, 0.02) and beta_bounds=(3.0, 5.0) never crash restarts."""
    ns = np.array([1e4, 1e5, 1e6, 1e7])
    ds = np.array([1e3, 1e4, 1e5, 1e6])
    nn, dd = np.meshgrid(ns, ds)
    n_f, d_f = nn.ravel(), dd.ravel()
    l_vals = 8.0 + 2.0 / (n_f ** 0.01) + 1e10 / (d_f ** 3.5)

    fit_narrow = fit_chinchilla_bayes_floor(
        np.column_stack([n_f, d_f, l_vals]),
        alpha_bounds=(0.001, 0.02),
        beta_bounds=(3.0, 5.0),
        n_restarts=16,
        n_boot=10,
        seed=1004,
    )
    assert 0.001 <= fit_narrow["alpha"] <= 0.02
    assert 3.0 <= fit_narrow["beta"] <= 5.0
    assert fit_narrow["L_inf"] >= 0.0
    assert math.isfinite(fit_narrow["huber_loss"])


def test_ug1k_val_ctx_with_cold_ctx_structure() -> None:
    """Blocker 5: load_ug1k_context-shaped val_ctx scores val_ctx['cold_ctx'] cleanly without KeyError."""
    rng = np.random.default_rng(1005)
    arts = np.concatenate([
        np.arange(120),
        np.repeat(np.arange(120, 180), 2),
        np.repeat(np.arange(180, 190), 20),
    ]).astype(np.int64)
    n_i = len(arts)
    neutral = rng.standard_normal((n_i, 8)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8

    def _make_ug_scores(seed_offset: int) -> np.ndarray:
        r = np.random.default_rng(1005 + seed_offset)
        s = r.standard_normal((4, n_i)).astype(np.float32)
        s -= s.mean(axis=0, keepdims=True)
        s[:, :120] /= float(s[:, :120].std())
        s[:, 240:] /= float(s[:, 240:].std())
        return s

    def _make_ug_ctx(scores: np.ndarray, track_offset: int) -> dict:
        users_ug = [SimpleNamespace(user_id=f"u{ui}", genre_bucket="metal_punk_hardcore") for ui in range(4)]
        t_splits = [SimpleNamespace(train_tracks={0, 1}, new_test_tracks={10 + ui}) for ui in range(4)]
        c_splits = [
            SimpleNamespace(
                seen_artists={int(arts[0]), int(arts[1])},
                test_tracks={track_offset + ui, track_offset + 10 + ui},
                sticky_test_tracks={track_offset + ui},
            )
            for ui in range(4)
        ]
        corpus_ug = {
            "N": n_i, "A": int(arts.max()) + 1, "U": 4, "users": users_ug,
            "track_artist_id": arts, "track_genre_id": np.arange(n_i, dtype=np.int64) % 6,
            "is_ultra_ug": (np.arange(n_i) % 2) == 0, "long_tail_mask": np.arange(n_i) >= 50,
            "train_user_pop": np.ones(n_i, dtype=np.float64) * 2.0,
            "user_genre_dists": np.full((4, 6), 1.0 / 6.0, dtype=np.float64),
            "t_splits": t_splits, "c_splits": c_splits,
            "c_sticky_test_tracks": [{track_offset + ui} for ui in range(4)],
            "ext_track_plays": np.ones(n_i, dtype=np.float64) * 3.0,
            "global_train_plays": np.ones(n_i, dtype=np.float64) * 3.0,
            "held_r6_arr": np.arange(20, 60, dtype=np.int64),
            "r6_test_tracks": [{20 + ui} for ui in range(4)],
            "r6_seen_artists": [{int(arts[0])} for ui in range(4)],
        }
        # Exactly mirrors load_ug1k_context: NO top-level base_scores/X!
        sub = {"base_scores": scores}
        return {
            "corpus": corpus_ug, "arts": arts, "neutral_emb": neutral,
            "temporal_ctx": sub, "cold_ctx": sub, "r6_ctx": sub,
        }

    # Strict plugin that raises KeyError if called with top-level ug1k dict instead of cold_ctx
    plugin = CallableRankerPlugin("strict_ug1k", lambda c: c["base_scores"])
    ug_te = _make_ug_ctx(_make_ug_scores(1), track_offset=15)
    ug_val = _make_ug_ctx(_make_ug_scores(2), track_offset=30)

    res = evaluate_plugin(
        plugin, benchmark="bench_underground_1k", ctx=ug_te, run_fit=False, n_boot=10,
        val_ctx=ug_val,
    )
    bm = res["bits_metrics"]
    assert bm["tau_source"] == "disjoint_val"
    assert bm["tau"] > 0.0
    assert math.isfinite(bm["bits_per_play"])

    # Perturbing test cold_ctx scores must NOT change val-calibrated tau
    ug_te_pert = _make_ug_ctx(_make_ug_scores(1) * 4.0 + 2.0, track_offset=15)
    res_pert = evaluate_plugin(
        plugin, benchmark="bench_underground_1k", ctx=ug_te_pert, run_fit=False, n_boot=10,
        val_ctx=ug_val,
    )
    assert res_pert["bits_metrics"]["tau"] == bm["tau"]


def test_extreme_finite_scores_1e306_and_zero_positive_row_nan_alignment() -> None:
    """Minor notes: no float64 overflow on 1e306 with tau=1e-3, and aligned zero-positive row NaN handling."""
    rng = np.random.default_rng(1006)
    offsets = rng.normal(0.0, 0.5, size=(10, 16))
    pos = np.zeros((10, 16), dtype=bool)
    pos[:, 0] = True
    cand = np.ones((10, 16), dtype=bool)

    # Extreme finite 1e306 scores with tau=1e-3 (beta=1e3) would overflow sc64 * beta (>1.8e308)
    # unless row max is subtracted before scaling by beta!
    sc_const_huge = np.full((10, 16), 1e306, dtype=np.float64)
    m_const_huge = compute_bits_per_play_metrics(sc_const_huge, pos, cand, tau=1e-3)
    assert math.isfinite(m_const_huge["bits_per_play"])
    assert m_const_huge["bits_per_play"] == pytest.approx(math.log2(16), abs=1e-12)

    sc_sep_huge = np.full((10, 16), 1e306 - 1e295, dtype=np.float64)
    sc_sep_huge[:, 0] = 1e306
    m_sep_huge = compute_bits_per_play_metrics(sc_sep_huge, pos, cand, tau=1e-3)
    assert math.isfinite(m_sep_huge["bits_per_play"])
    assert m_sep_huge["bits_per_play"] == pytest.approx(0.0, abs=1e-12)

    cal_huge = calibrate_softmax_temperature(sc_const_huge, pos, cand, tau_bounds=(1e-3, 1e3))
    assert cal_huge["tau"] == pytest.approx(1.0)
    assert cal_huge["prob_sum_max_err"] < 1e-6

    # Aligned zero-positive row NaN handling: row 0 has 0 positives and NaN scores -> ignored in BOTH
    sc_zero_nan = offsets.copy()
    pos_zero = pos.copy()
    pos_zero[0, :] = False
    sc_zero_nan[0, 3] = np.nan

    cal_z = calibrate_softmax_temperature(sc_zero_nan, pos_zero, cand)
    m_z = compute_bits_per_play_metrics(sc_zero_nan, pos_zero, cand, tau=cal_z["tau"])
    assert cal_z["n_val_users"] == 9
    assert m_z["n_users"] == 9
    assert math.isfinite(m_z["bits_per_play"])

    # Active row with NaN on valid candidate still fails loudly in BOTH
    sc_active_nan = offsets.copy()
    sc_active_nan[1, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_softmax_temperature(sc_active_nan, pos_zero, cand)
    with pytest.raises(ValueError, match="non-finite"):
        compute_bits_per_play_metrics(sc_active_nan, pos_zero, cand, tau=1.0)


def test_chinchilla_steep_downward_extrapolation_kills_drop_L_inf_nonneg_mutant() -> None:
    """Minor note: steep downward curve would drive unconstrained L_inf < 0 (kills M4b_drop_L_inf_nonneg_bound)."""
    from scipy.optimize import minimize

    ns = np.array([1e2, 1e3, 1e4, 1e5])
    ds = np.array([1e2, 1e3, 1e4, 1e5])
    nn, dd = np.meshgrid(ns, ds)
    n_f, d_f = nn.ravel(), dd.ravel()
    # Synthetic curve whose true unconstrained asymptote is negative (-2.5), clipped to >= 0 observed losses
    l_steep = -2.5 + 15.0 / (n_f ** 0.12) + 12.0 / (d_f ** 0.12)
    assert np.all(l_steep > 0.0)

    # Confirm an unconstrained mutant (dropping L_inf >= 0) recovers L_inf < -1.0 on this exact dataset
    def _unconstrained_loss(p: np.ndarray) -> float:
        pred = p[0] + p[1] / (n_f ** p[2]) + p[3] / (d_f ** p[4])
        return float(np.mean((pred - l_steep) ** 2))

    uncon = minimize(
        _unconstrained_loss,
        x0=np.array([-2.0, 14.0, 0.12, 11.0, 0.12]),
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, None), (1e-3, 5.0), (0.0, None), (1e-3, 5.0)],
    )
    assert uncon.x[0] < -1.0  # proves M4b_drop_L_inf_nonneg_bound mutant would go strongly negative!

    # Bounded fitter MUST enforce L_inf >= 0.0 and bootstrap CI lower bound >= 0.0
    fit = fit_chinchilla_bayes_floor(np.column_stack([n_f, d_f, l_steep]), n_boot=30, seed=1007)
    assert fit["L_inf"] >= 0.0
    assert fit["L_inf_ci"]["ci_lo"] >= 0.0
    assert fit["A"] >= 0.0 and fit["B"] >= 0.0
    assert fit["alpha"] > 0.0 and fit["beta"] > 0.0
