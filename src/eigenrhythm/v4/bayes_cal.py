"""Exp 7a: Closed-Form Bayesian Ridge Predictive Variance & Uncertainty Calibration (`BayesCal`).

Uses the exact per-user Ridge SPD system `A_u = L_u L_u^T` matching `eigenrhythm.model.unified_v3`:
    A_u = X_p^T diag(w_r) X_p + (bg * L) G_all + lam_eff * P_reg  [+ alpha_n X_n^T diag(w_n) X_n]
    w_u* = A_u^{-1} b_u

Computes exact candidate predictive variance:
    leverage(u, c) = ||L_u^{-1} e_c||_2^2 = e_c^T A_u^{-1} e_c
    sigma^2(u, c)  = sigma_u^2 * (1 + ||L_u^{-1} e_c||_2^2)

and Bayesian probit-calibrated score:
    z_cal(u, c) = (<e_c, w_u*> - mu_bg(u)) / sqrt(tau_0^2 + kappa * sigma^2(u, c))
    p_cal(u, c) = Phi(z_cal(u, c))

Zero test-target leakage: `mu_bg(u) = <mean(E_train), w_u*>`, `G_all` is formed solely from
train embeddings, and `(tau_0, kappa)` are tuned strictly on disjoint validation users.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.linalg
from scipy.special import ndtr

from eigenrhythm.model.unified_v3 import (
    UnifiedV3Config,
    compute_adaptive_eb_params,
)

SigmaMode = Literal["empirical_bayes", "residual", "unit"]
VarianceTerm = Literal["predictive", "epistemic"]


def _assert_finite_array(arr: np.ndarray, name: str) -> None:
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"FAIL-CLOSED: non-finite (NaN/Inf) values detected in `{name}`")


@dataclass(frozen=True)
class BayesCalConfig:
    """Configuration for closed-form Bayesian Ridge uncertainty calibration (`BayesCal`)."""

    tau_0: float = 0.15
    kappa: float = 1.0
    lam: float = 10.0
    bg: float = 3.0
    eb_mix: float = 0.0
    art_alpha: float = 0.25
    sigma_mode: SigmaMode = "empirical_bayes"
    variance_term: VarianceTerm = "predictive"
    min_sigma_sq: float = 1e-6

    def __post_init__(self) -> None:
        if not (math.isfinite(float(self.tau_0)) and float(self.tau_0) > 0.0):
            raise ValueError(f"tau_0 must be finite and > 0, got {self.tau_0}")
        if not (math.isfinite(float(self.kappa)) and float(self.kappa) >= 0.0):
            raise ValueError(f"kappa must be finite and >= 0, got {self.kappa}")
        if not (math.isfinite(float(self.lam)) and float(self.lam) > 0.0):
            raise ValueError(f"lam must be finite and > 0, got {self.lam}")
        if not (math.isfinite(float(self.bg)) and float(self.bg) >= 0.0):
            raise ValueError(f"bg must be finite and >= 0, got {self.bg}")
        if not (math.isfinite(float(self.eb_mix)) and 0.0 <= float(self.eb_mix) <= 1.0):
            raise ValueError(f"eb_mix must be in [0, 1], got {self.eb_mix}")
        if not (math.isfinite(float(self.min_sigma_sq)) and float(self.min_sigma_sq) > 0.0):
            raise ValueError(f"min_sigma_sq must be finite and > 0, got {self.min_sigma_sq}")
        if self.sigma_mode not in ("empirical_bayes", "residual", "unit"):
            raise ValueError(f"Unknown sigma_mode={self.sigma_mode!r}")
        if self.variance_term not in ("predictive", "epistemic"):
            raise ValueError(f"Unknown variance_term={self.variance_term!r}")


@dataclass
class BayesRidgeResult:
    """Outputs of exact closed-form Bayesian Ridge scoring & posterior predictive variance."""

    W: np.ndarray            # (U, D) float32 exact Ridge weights w_u*
    raw_scores: np.ndarray   # (U, N_ev) float32 <e_c, w_u*>
    mu_bg: np.ndarray        # (U,) float32 <mean(E_train), w_u*>
    leverage: np.ndarray     # (U, N_ev) float32 exact ||L_u^{-1} e_c||_2^2 = e_c^T A_u^{-1} e_c
    sigma_u_sq: np.ndarray   # (U,) float32 per-user residual noise variance sigma_u^2
    pred_var: np.ndarray     # (U, N_ev) float32 sigma_u^2 * (1 + leverage) [or * leverage]
    hist_lens: np.ndarray    # (U,) int32 number of training items per user


def _compute_user_pos_weights(
    idxs: np.ndarray,
    y: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    art_alpha: float,
    user_rec: np.ndarray | None = None,
    rec_boost: float = 0.0,
    rec_pow: float = 1.5,
) -> np.ndarray:
    """Compute normalized positive Ridge weights `wr` matching `unified_v3.solve_eb_ridge_weights_fast`."""
    L = len(idxs)
    w_r = np.asarray(y, dtype=np.float64).copy()
    _assert_finite_array(w_r, "user_item_weights")
    if float(np.min(w_r)) < 0.0:
        raise ValueError("Positive item weights must be non-negative")
    if rec_boost > 0.0 and user_rec is not None and len(user_rec) == L:
        rec_arr = np.asarray(user_rec, dtype=np.float64)
        _assert_finite_array(rec_arr, "user_recs")
        w_r *= 1.0 + float(rec_boost) * (rec_arr ** float(rec_pow))
    if art_alpha > 0.0:
        u_arts = track_artist_id[idxs]
        _, inv, cnt = np.unique(u_arts, return_inverse=True, return_counts=True)
        w_r *= cnt[inv].astype(np.float64) ** (-float(art_alpha))
    mean_w = float(w_r.mean())
    if mean_w <= 0.0:
        return np.ones(L, dtype=np.float64)
    return w_r / (mean_w + 1e-8)


def build_user_ridge_system(
    emb: np.ndarray,
    idxs: np.ndarray,
    y: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    bg_gram: np.ndarray | None = None,
    prec_mat: np.ndarray | None = None,
    lam: float = 10.0,
    bg: float = 3.0,
    eb_mix: float = 0.0,
    art_alpha: float = 0.25,
    user_rec: np.ndarray | None = None,
    rec_boost: float = 0.0,
    rec_pow: float = 1.5,
    v3_cfg: UnifiedV3Config | None = None,
    neg_idxs: np.ndarray | None = None,
    neg_w: np.ndarray | None = None,
    neg_alpha: float = 0.0,
    neg_target: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Assemble exact `(A_u, b_u, wr, lam_eff, eb_eff)` in float64 matching `unified_v3.py`.

    Returns:
      - `A_u`: `(D, D)` float64 symmetric positive-definite precision matrix.
      - `b_u`: `(D,)` float64 right-hand side vector.
      - `wr`: `(L,)` float64 normalized positive weights (`mean ~= 1.0`).
      - `lam_eff`, `eb_eff`: effective regularization parameters for this history length `L`.
    """
    E = np.asarray(emb, dtype=np.float64)
    _assert_finite_array(E, "emb")
    N, D = E.shape
    idx_arr = np.asarray(idxs, dtype=np.int64)
    L = len(idx_arr)
    arts = np.asarray(track_artist_id, dtype=np.int64)

    use_adaptive = v3_cfg is not None and bool(v3_cfg.adaptive_shrinkage)
    if use_adaptive and v3_cfg is not None:
        lam_eff, eb_eff, art_a_eff = compute_adaptive_eb_params(max(L, 1), lam, v3_cfg)
    else:
        lam_eff, eb_eff, art_a_eff = float(lam), float(eb_mix), float(art_alpha)

    if bg_gram is not None:
        G_all = np.asarray(bg_gram, dtype=np.float64)
        _assert_finite_array(G_all, "bg_gram")
    else:
        G_all = (E.T @ E) / float(max(N, 1))
    G_all = 0.5 * (G_all + G_all.T)

    I_d = np.eye(D, dtype=np.float64)
    if prec_mat is not None and eb_eff > 0.0:
        P_eb = np.asarray(prec_mat, dtype=np.float64)
        _assert_finite_array(P_eb, "prec_mat")
        P_eb = 0.5 * (P_eb + P_eb.T)
        P_reg = (1.0 - eb_eff) * I_d + eb_eff * P_eb
    else:
        P_reg = I_d

    if L == 0:
        A_u = float(lam_eff) * P_reg
        return A_u, np.zeros(D, dtype=np.float64), np.zeros(0, dtype=np.float64), lam_eff, eb_eff

    wr = _compute_user_pos_weights(
        idx_arr, y, arts,
        art_alpha=art_a_eff, user_rec=user_rec, rec_boost=rec_boost, rec_pow=rec_pow,
    )
    Xp = E[idx_arr]
    A_u = (Xp * wr[:, None]).T @ Xp + float(bg * L) * G_all + float(lam_eff) * P_reg
    b_u = Xp.T @ wr

    if neg_idxs is not None and neg_w is not None and float(neg_alpha) > 0.0 and len(neg_idxs) > 0:
        nw_raw = np.maximum(np.asarray(neg_w, dtype=np.float64), 0.0)
        _assert_finite_array(nw_raw, "neg_w")
        if float(nw_raw.sum()) > 0.0:
            nw = nw_raw / (float(nw_raw.mean()) + 1e-8)
            Xn = E[np.asarray(neg_idxs, dtype=np.int64)]
            A_u = A_u + (Xn * (float(neg_alpha) * nw)[:, None]).T @ Xn
            if float(neg_target) > 0.0:
                b_u = b_u - float(neg_alpha * neg_target) * (Xn.T @ nw)

    A_u = 0.5 * (A_u + A_u.T)
    return A_u, b_u, wr, lam_eff, eb_eff


def cholesky_predictive_variance(
    A_u_or_L_u: np.ndarray,
    cand_emb: np.ndarray,
    *,
    sigma_u_sq: float = 1.0,
    is_cholesky: bool = False,
    variance_term: VarianceTerm = "predictive",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact `(leverage, pred_var)` from SPD `A_u` or its lower-triangular Cholesky `L_u`.

    Computes `Z = L_u^{-1} E_c^T` via one batched triangular solve:
        `leverage[c] = ||L_u^{-1} e_c||_2^2 = e_c^T A_u^{-1} e_c`
        `pred_var[c] = sigma_u_sq * (1 + leverage[c])` (when `variance_term == "predictive"`)
                     or `sigma_u_sq * leverage[c]`     (when `variance_term == "epistemic"`).
    """
    mat = np.asarray(A_u_or_L_u, dtype=np.float64)
    E_c = np.asarray(cand_emb, dtype=np.float64)
    _assert_finite_array(mat, "A_u_or_L_u")
    _assert_finite_array(E_c, "cand_emb")
    s2 = float(sigma_u_sq)
    if not (math.isfinite(s2) and s2 > 0.0):
        raise ValueError(f"sigma_u_sq must be finite and > 0, got {sigma_u_sq}")
    if E_c.ndim == 1:
        E_c = E_c[None, :]
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or E_c.shape[1] != mat.shape[0]:
        raise ValueError(f"Incompatible shapes: mat={mat.shape}, cand_emb={E_c.shape}")

    if is_cholesky:
        L_u = mat
    else:
        L_u = scipy.linalg.cholesky(0.5 * (mat + mat.T), lower=True, check_finite=False)

    Z = scipy.linalg.solve_triangular(L_u, E_c.T, lower=True, check_finite=False)
    leverage = np.maximum(np.sum(Z * Z, axis=0), 0.0)
    _assert_finite_array(leverage, "leverage")
    if variance_term == "predictive":
        pred_var = s2 * (1.0 + leverage)
    elif variance_term == "epistemic":
        pred_var = s2 * leverage
    else:
        raise ValueError(f"Unknown variance_term={variance_term!r}")
    return leverage.astype(np.float32), pred_var.astype(np.float32)


def estimate_user_noise_variance(
    Xp: np.ndarray,
    wr: np.ndarray,
    w_u: np.ndarray,
    bg_gram: np.ndarray,
    bg: float,
    *,
    df_eff: float = 0.0,
    mode: SigmaMode = "empirical_bayes",
    min_sigma_sq: float = 1e-6,
) -> float:
    """Estimate per-user residual noise variance `sigma_u^2` from user's own history & catalog Gram."""
    if mode == "unit":
        return 1.0
    L = int(Xp.shape[0])
    if L == 0:
        return 1.0
    wr64 = np.asarray(wr, dtype=np.float64)
    w64 = np.asarray(w_u, dtype=np.float64)
    pred_pos = np.asarray(Xp, dtype=np.float64) @ w64
    resid_pos = 1.0 - pred_pos
    sse_pos = float(np.sum(wr64 * resid_pos * resid_pos))
    w_sum = float(np.sum(wr64))

    if mode == "residual":
        return float(max(sse_pos / max(w_sum, 1.0), float(min_sigma_sq)))

    # Empirical-Bayes total weighted residual variance (positive y=1 + background y=0 terms)
    bg_quad = float(w64 @ (np.asarray(bg_gram, dtype=np.float64) @ w64))
    sse_bg = float(bg) * float(L) * max(bg_quad, 0.0)
    n_eff = w_sum + float(bg) * float(L)
    dof = max(n_eff - float(np.clip(df_eff, 0.0, max(n_eff - 1.0, 0.0))), 1.0)
    sigma_sq = (sse_pos + sse_bg) / dof
    if not math.isfinite(sigma_sq):
        raise ValueError("FAIL-CLOSED: non-finite sigma_u^2 estimate")
    return float(max(sigma_sq, float(min_sigma_sq)))


def apply_bayes_cal(
    raw_scores: np.ndarray,
    mu_bg: np.ndarray,
    pred_var: np.ndarray,
    *,
    tau_0: float = 0.15,
    kappa: float = 1.0,
    return_probit: bool = True,
) -> np.ndarray:
    """Compute exact Bayesian probit calibrated scores:

        z_cal(u, c) = (raw_scores(u, c) - mu_bg(u)) / sqrt(tau_0^2 + kappa * pred_var(u, c))
        p_cal(u, c) = Phi(z_cal(u, c))    if return_probit else z_cal(u, c)
    """
    t0 = float(tau_0)
    kp = float(kappa)
    if not (math.isfinite(t0) and t0 > 0.0):
        raise ValueError(f"tau_0 must be finite and > 0, got {tau_0}")
    if not (math.isfinite(kp) and kp >= 0.0):
        raise ValueError(f"kappa must be finite and >= 0, got {kappa}")

    sc = np.asarray(raw_scores, dtype=np.float64)
    mu = np.asarray(mu_bg, dtype=np.float64)
    pv = np.asarray(pred_var, dtype=np.float64)
    _assert_finite_array(sc, "raw_scores")
    _assert_finite_array(mu, "mu_bg")
    _assert_finite_array(pv, "pred_var")
    if pv.size > 0 and float(np.min(pv)) < -1e-7:
        raise ValueError(f"FAIL-CLOSED: negative pred_var detected (min={float(np.min(pv)):.3e})")
    pv = np.maximum(pv, 0.0)

    if sc.ndim == 2 and mu.ndim == 1:
        mu = mu[:, None]
    denom = np.sqrt(t0 * t0 + kp * pv)
    z_cal = (sc - mu) / denom
    if return_probit:
        # Keep float64 for Phi(z) so z in [5.2, 8.2] never silently saturates to exact 1.0 in float32
        # (which causes RANK-01 index-order tie-breaking inflation on heavy users!).
        out = ndtr(z_cal)
        _assert_finite_array(out, "bayes_cal_out")
        return out.astype(np.float64)
    _assert_finite_array(z_cal, "bayes_cal_out")
    return z_cal.astype(np.float32)


def bayesian_ridge_score_and_variance(
    emb: np.ndarray,
    user_items: Sequence[tuple[np.ndarray, np.ndarray]],
    track_artist_id: np.ndarray,
    *,
    eval_emb: np.ndarray | None = None,
    prec_mat: np.ndarray | None = None,
    bg_gram: np.ndarray | None = None,
    eb_mix: float = 0.0,
    lam: float = 10.0,
    bg: float = 3.0,
    art_alpha: float = 0.25,
    user_recs: Sequence[np.ndarray] | None = None,
    rec_boost: float = 0.0,
    rec_pow: float = 1.5,
    v3_cfg: UnifiedV3Config | None = None,
    user_neg_items: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    sigma_mode: SigmaMode = "empirical_bayes",
    variance_term: VarianceTerm = "predictive",
    min_sigma_sq: float = 1e-6,
    use_woodbury: bool = True,
    fast_eval_fp32: bool = False,
    n_workers: int | None = None,
) -> BayesRidgeResult:
    """Compute exact closed-form Ridge weights, raw scores, and Cholesky predictive variance for all users.

    Mathematically identical (`max_abs_diff < 1e-5`) to forming `A_u = L_u L_u^T` per user and
    solving `L_u Z = E_ev^T`, while accelerating fixed-`P_reg` and length-grouped `L < D` users
    via exact simultaneous-eigenbasis Woodbury identity:
        e_c^T A_u^{-1} e_c = e_c^T M_L^{-1} e_c - ||L_K^{-1} (V e_c)||_2^2.
    """
    U = len(user_items)
    E_tr = np.ascontiguousarray(emb, dtype=np.float64)
    _assert_finite_array(E_tr, "emb")
    N_tr, D = E_tr.shape
    E_ev = E_tr if eval_emb is None else np.ascontiguousarray(eval_emb, dtype=np.float64)
    if eval_emb is not None:
        _assert_finite_array(E_ev, "eval_emb")
    N_ev = E_ev.shape[0]
    if E_ev.shape[1] != D:
        raise ValueError(f"eval_emb dim {E_ev.shape[1]} != train emb dim {D}")

    W_out = np.zeros((U, D), dtype=np.float32)
    raw_out = np.zeros((U, N_ev), dtype=np.float32)
    mu_bg_out = np.zeros((U,), dtype=np.float32)
    lev_out = np.zeros((U, N_ev), dtype=np.float32)
    sig2_out = np.ones((U,), dtype=np.float32)
    pvar_out = np.ones((U, N_ev), dtype=np.float32)
    lens_out = np.zeros((U,), dtype=np.int32)
    if U == 0 or N_tr == 0 or N_ev == 0 or D == 0:
        return BayesRidgeResult(W_out, raw_out, mu_bg_out, lev_out, sig2_out, pvar_out, lens_out)

    arts_all = np.asarray(track_artist_id, dtype=np.int64)
    if len(arts_all) != N_tr:
        raise ValueError(f"track_artist_id len {len(arts_all)} != emb rows {N_tr}")

    if bg_gram is not None:
        G_all = np.asarray(bg_gram, dtype=np.float64)
        _assert_finite_array(G_all, "bg_gram")
    else:
        G_all = (E_tr.T @ E_tr) / float(max(N_tr, 1))
    G_all = 0.5 * (G_all + G_all.T)
    mean_tr = E_tr.mean(axis=0)  # (D,) train-catalog mean vector (zero test leakage)

    P_eb = np.asarray(prec_mat, dtype=np.float64) if prec_mat is not None else None
    if P_eb is not None:
        _assert_finite_array(P_eb, "prec_mat")
        P_eb = 0.5 * (P_eb + P_eb.T)
    I_d = np.eye(D, dtype=np.float64)

    use_adaptive = v3_cfg is not None and bool(v3_cfg.adaptive_shrinkage)
    if v3_cfg is not None:
        neg_alpha = float(v3_cfg.neg_ridge_alpha)
        neg_target = float(v3_cfg.neg_ridge_target)
    elif user_neg_items is not None:
        neg_alpha = float(UnifiedV3Config.neg_ridge_alpha)
        neg_target = float(UnifiedV3Config.neg_ridge_target)
    else:
        neg_alpha = 0.0
        neg_target = 0.0

    # Parse user histories & effective weights once
    wr_list: list[np.ndarray | None] = [None] * U
    params_list: list[tuple[float, float]] = [(float(lam), float(eb_mix))] * U
    neg_parsed: list[tuple[np.ndarray, np.ndarray] | None] = [None] * U
    active_users: list[int] = []

    for ui, (idxs_raw, y_raw) in enumerate(user_items):
        idxs = np.asarray(idxs_raw, dtype=np.int64)
        L = len(idxs)
        lens_out[ui] = L
        if L == 0:
            continue
        if use_adaptive and v3_cfg is not None:
            lam_eff, eb_eff, art_a_eff = compute_adaptive_eb_params(L, lam, v3_cfg)
        else:
            lam_eff, eb_eff, art_a_eff = float(lam), float(eb_mix), float(art_alpha)
        params_list[ui] = (lam_eff, eb_eff)
        wr_list[ui] = _compute_user_pos_weights(
            idxs,
            np.asarray(y_raw, dtype=np.float64),
            arts_all,
            art_alpha=art_a_eff,
            user_rec=user_recs[ui] if (user_recs is not None and ui < len(user_recs)) else None,
            rec_boost=rec_boost,
            rec_pow=rec_pow,
        )
        if user_neg_items is not None and ui < len(user_neg_items) and neg_alpha > 0.0:
            n_idx_raw, n_w_raw = user_neg_items[ui]
            if len(n_idx_raw) > 0:
                nw_arr = np.maximum(np.asarray(n_w_raw, dtype=np.float64), 0.0)
                _assert_finite_array(nw_arr, "neg_weights")
                if float(nw_arr.sum()) > 0.0:
                    neg_parsed[ui] = (
                        np.asarray(n_idx_raw, dtype=np.int64),
                        nw_arr / (float(nw_arr.mean()) + 1e-8),
                    )
        active_users.append(ui)

    if not active_users:
        return BayesRidgeResult(W_out, raw_out, mu_bg_out, lev_out, sig2_out, pvar_out, lens_out)

    workers = (
        int(n_workers)
        if n_workers is not None
        else min(8, max(1, (os.cpu_count() or 4) // 2))
    )
    try:
        from threadpoolctl import threadpool_limits as _tp_limits
    except Exception:  # noqa: BLE001
        from contextlib import nullcontext as _tp_limits  # type: ignore[assignment]

    wb_users = (
        [
            ui
            for ui in active_users
            if int(lens_out[ui]) < D and neg_parsed[ui] is None and wr_list[ui] is not None
        ]
        if use_woodbury
        else []
    )
    wb_set = set(wb_users)
    direct_users = [ui for ui in active_users if ui not in wb_set]

    fixed_p_reg = (not use_adaptive) or (P_eb is None)

    # Path 1: Fixed P_reg simultaneous-eigenbasis Woodbury (exact to ~1e-6 vs direct Cholesky!)
    if wb_users and fixed_p_reg:
        try:
            if P_eb is not None and eb_mix > 0.0:
                P_reg64 = (1.0 - float(eb_mix)) * I_d + float(eb_mix) * P_eb
                eigvals64, Q64 = scipy.linalg.eigh(G_all, P_reg64, check_finite=False)
            else:
                eigvals64, Q64 = scipy.linalg.eigh(G_all, check_finite=False)
            eigvals64 = np.maximum(eigvals64, 0.0)
            E_tr_q = np.ascontiguousarray(E_tr @ Q64, dtype=np.float64)
            E_ev_q = E_tr_q if eval_emb is None else np.ascontiguousarray(E_ev @ Q64, dtype=np.float64)
            E_ev_q_f32 = np.ascontiguousarray(E_ev_q, dtype=np.float32)
            E_ev_q_sq_f32 = E_ev_q_f32 * E_ev_q_f32 if fast_eval_fp32 else None
            E_ev_q_sq = None if fast_eval_fp32 else (E_ev_q * E_ev_q)

            def _wb_eig_worker(u_chunk: list[int]) -> None:
                for ui in u_chunk:
                    idxs = np.asarray(user_items[ui][0], dtype=np.int64)
                    L = len(idxs)
                    wr = wr_list[ui]
                    assert wr is not None
                    lam_eff, _ = params_list[ui]
                    d_L = float(bg * L) * eigvals64 + float(lam_eff)
                    inv_d = 1.0 / d_L
                    sw = np.sqrt(wr)
                    Xw_q = E_tr_q[idxs] * sw[:, None]      # (L, D)
                    V_q = Xw_q * inv_d[None, :]            # (L, D)
                    K = V_q @ Xw_q.T                       # (L, L)
                    K.flat[:: L + 1] += 1.0
                    L_K = scipy.linalg.cholesky(0.5 * (K + K.T), lower=True, check_finite=False)
                    alpha = scipy.linalg.cho_solve((L_K, True), sw, check_finite=False)
                    w_q = V_q.T @ alpha                    # (D,)
                    w_u = Q64 @ w_q                        # (D,)

                    # Exact leverage via matrix associativity: L_K^{-1} (V_q E_ev_q^T) == (L_K^{-1} V_q) E_ev_q^T
                    # Reuses Z_v = L_K^{-1} V_q (tiny L x D) for BOTH leverage and df_eff!
                    Z_v = scipy.linalg.solve_triangular(L_K, V_q, lower=True, check_finite=False)  # (L, D)
                    if fast_eval_fp32 and E_ev_q_sq_f32 is not None:
                        base_lev32 = E_ev_q_sq_f32 @ inv_d.astype(np.float32)
                        Z32 = Z_v.astype(np.float32) @ E_ev_q_f32.T  # (L, N_ev) pure SGEMM!
                        lev = np.maximum(
                            base_lev32.astype(np.float64) - np.sum(Z32 * Z32, axis=0, dtype=np.float64),
                            0.0,
                        )
                    else:
                        assert E_ev_q_sq is not None
                        base_lev = E_ev_q_sq @ inv_d
                        Z = Z_v @ E_ev_q.T
                        lev = np.maximum(base_lev - np.sum(Z * Z, axis=0), 0.0)

                    # Exact df_eff = D - lam_eff * tr(A_u^{-1} P_reg) = D - lam_eff * (sum(inv_d) - ||Z_v||_F^2)
                    tr_inv_p = float(np.sum(inv_d) - np.sum(Z_v * Z_v))
                    df_eff = float(D) - float(lam_eff) * max(tr_inv_p, 0.0)
                    s2 = estimate_user_noise_variance(
                        E_tr[idxs], wr, w_u, G_all, bg,
                        df_eff=df_eff, mode=sigma_mode, min_sigma_sq=min_sigma_sq,
                    )

                    W_out[ui] = w_u.astype(np.float32)
                    raw_out[ui] = (E_ev_q_f32 @ w_q.astype(np.float32))
                    mu_bg_out[ui] = np.float32(float(mean_tr @ w_u))
                    lev_out[ui] = lev.astype(np.float32)
                    sig2_out[ui] = np.float32(s2)
                    pvar_out[ui] = (
                        (s2 * (1.0 + lev)) if variance_term == "predictive" else (s2 * lev)
                    ).astype(np.float32)

            if len(wb_users) >= 16 and workers > 1:
                chunks = [wb_users[i::workers] for i in range(min(workers, len(wb_users)))]
                with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                    list(ex.map(_wb_eig_worker, chunks))
            else:
                _wb_eig_worker(wb_users)
            wb_users = []
        except np.linalg.LinAlgError:
            direct_users.extend(wb_users)
            wb_users = []

    # Path 2: Adaptive P_eb grouped by history length L (exact Woodbury per group)
    if wb_users and P_eb is not None and use_adaptive:
        try:
            by_L: dict[int, list[int]] = defaultdict(list)
            for ui in wb_users:
                by_L[int(lens_out[ui])].append(ui)
            groups = sorted(by_L.items(), key=lambda kv: -(len(kv[1]) * kv[0]))
            E_ev_f32 = np.ascontiguousarray(E_ev, dtype=np.float32)

            def _wb_grp_worker(grp_chunk: list[tuple[int, list[int]]]) -> None:
                for L, u_list in grp_chunk:
                    lam_eff, eb_eff, _ = compute_adaptive_eb_params(L, lam, v3_cfg)  # type: ignore[arg-type]
                    P_reg = ((1.0 - eb_eff) * I_d + eb_eff * P_eb) if eb_eff > 0.0 else I_d
                    M_L = float(bg * L) * G_all + float(lam_eff) * P_reg
                    M_L = 0.5 * (M_L + M_L.T)
                    L_M = scipy.linalg.cholesky(M_L, lower=True, check_finite=False)
                    # Precompute base_lev = ||L_M^{-1} E_ev^T||_2^2 ONCE for all users with length L
                    if len(u_list) == 1:
                        # Direct DxD Cholesky is faster for a singleton L group
                        ui = u_list[0]
                        idxs = np.asarray(user_items[ui][0], dtype=np.int64)
                        wr = wr_list[ui]
                        assert wr is not None
                        Xp = E_tr[idxs]
                        A_u = M_L + (Xp * wr[:, None]).T @ Xp
                        b_u = Xp.T @ wr
                        L_u = scipy.linalg.cholesky(0.5 * (A_u + A_u.T), lower=True, check_finite=False)
                        w_u = scipy.linalg.cho_solve((L_u, True), b_u, check_finite=False)
                        lev, _ = cholesky_predictive_variance(
                            L_u, E_ev, sigma_u_sq=1.0, is_cholesky=True, variance_term=variance_term
                        )
                        lev64 = lev.astype(np.float64)
                        # df_eff via tr(A_u^{-1} P_reg)
                        Z_p = scipy.linalg.solve_triangular(L_u, scipy.linalg.cholesky(P_reg, lower=True, check_finite=False), lower=True, check_finite=False)
                        df_eff = float(D) - float(lam_eff) * float(np.sum(Z_p * Z_p))
                        s2 = estimate_user_noise_variance(
                            Xp, wr, w_u, G_all, bg,
                            df_eff=df_eff, mode=sigma_mode, min_sigma_sq=min_sigma_sq,
                        )
                        W_out[ui] = w_u.astype(np.float32)
                        raw_out[ui] = E_ev_f32 @ w_u.astype(np.float32)
                        mu_bg_out[ui] = np.float32(float(mean_tr @ w_u))
                        lev_out[ui] = lev
                        sig2_out[ui] = np.float32(s2)
                        pvar_out[ui] = (
                            (s2 * (1.0 + lev64)) if variance_term == "predictive" else (s2 * lev64)
                        ).astype(np.float32)
                        continue

                    Z_ev = scipy.linalg.solve_triangular(L_M, E_ev.T, lower=True, check_finite=False)  # (D, N_ev)
                    base_lev = np.sum(Z_ev * Z_ev, axis=0)  # (N_ev,)
                    M_inv = scipy.linalg.cho_solve((L_M, True), I_d, check_finite=False)
                    tr_m_p = float(np.sum(M_inv * P_reg))

                    for ui in u_list:
                        idxs = np.asarray(user_items[ui][0], dtype=np.int64)
                        wr = wr_list[ui]
                        assert wr is not None
                        sw = np.sqrt(wr)
                        Xp = E_tr[idxs]
                        Xw = Xp * sw[:, None]      # (L, D)
                        V = Xw @ M_inv             # (L, D)
                        K = V @ Xw.T
                        K.flat[:: L + 1] += 1.0
                        L_K = scipy.linalg.cholesky(0.5 * (K + K.T), lower=True, check_finite=False)
                        alpha = scipy.linalg.cho_solve((L_K, True), sw, check_finite=False)
                        w_u = V.T @ alpha

                        Z_v = scipy.linalg.solve_triangular(L_K, V, lower=True, check_finite=False)
                        if fast_eval_fp32:
                            Z32 = Z_v.astype(np.float32) @ E_ev_f32.T
                            lev = np.maximum(base_lev - np.sum(Z32 * Z32, axis=0, dtype=np.float64), 0.0)
                        else:
                            Z = Z_v @ E_ev.T
                            lev = np.maximum(base_lev - np.sum(Z * Z, axis=0), 0.0)

                        # tr(A_u^{-1} P_reg) = tr(M_L^{-1} P_reg) - tr(K^{-1} V P_reg V^T)
                        VP = V @ P_reg
                        Z_vp = scipy.linalg.solve_triangular(L_K, VP, lower=True, check_finite=False)
                        tr_inv_p = max(tr_m_p - float(np.sum(Z_vp * Z_v)), 0.0)
                        df_eff = float(D) - float(lam_eff) * tr_inv_p
                        s2 = estimate_user_noise_variance(
                            Xp, wr, w_u, G_all, bg,
                            df_eff=df_eff, mode=sigma_mode, min_sigma_sq=min_sigma_sq,
                        )
                        W_out[ui] = w_u.astype(np.float32)
                        raw_out[ui] = E_ev_f32 @ w_u.astype(np.float32)
                        mu_bg_out[ui] = np.float32(float(mean_tr @ w_u))
                        lev_out[ui] = lev.astype(np.float32)
                        sig2_out[ui] = np.float32(s2)
                        pvar_out[ui] = (
                            (s2 * (1.0 + lev)) if variance_term == "predictive" else (s2 * lev)
                        ).astype(np.float32)

            if len(groups) >= 4 and workers > 1:
                g_chunks = [groups[i::workers] for i in range(min(workers, len(groups)))]
                with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=len(g_chunks)) as ex:
                    list(ex.map(_wb_grp_worker, g_chunks))
            else:
                _wb_grp_worker(groups)
            wb_users = []
        except np.linalg.LinAlgError:
            direct_users.extend(wb_users)
            wb_users = []

    # Path 3: Direct DxD Cholesky (handles L >= D, negative skip items, or use_woodbury=False)
    rem_users = direct_users + wb_users
    if rem_users:
        E_ev_f32 = np.ascontiguousarray(E_ev, dtype=np.float32)

        def _direct_worker(u_chunk: list[int]) -> None:
            for ui in u_chunk:
                idxs = np.asarray(user_items[ui][0], dtype=np.int64)
                y_u = np.asarray(user_items[ui][1], dtype=np.float64)
                neg = neg_parsed[ui]
                A_u, b_u, wr, lam_eff, eb_eff = build_user_ridge_system(
                    E_tr, idxs, y_u, arts_all,
                    bg_gram=G_all, prec_mat=P_eb,
                    lam=lam, bg=bg, eb_mix=eb_mix, art_alpha=art_alpha,
                    user_rec=user_recs[ui] if (user_recs is not None and ui < len(user_recs)) else None,
                    rec_boost=rec_boost, rec_pow=rec_pow, v3_cfg=v3_cfg,
                    neg_idxs=neg[0] if neg is not None else None,
                    neg_w=neg[1] if neg is not None else None,
                    neg_alpha=neg_alpha, neg_target=neg_target,
                )
                L_u = scipy.linalg.cholesky(A_u, lower=True, check_finite=False)
                w_u = scipy.linalg.cho_solve((L_u, True), b_u, check_finite=False)
                if fast_eval_fp32:
                    L_u_inv = scipy.linalg.solve_triangular(L_u, I_d, lower=True, check_finite=False).astype(np.float32)
                    Z32 = L_u_inv @ E_ev_f32.T  # pure BLAS SGEMM!
                    lev64 = np.maximum(np.sum(Z32 * Z32, axis=0, dtype=np.float64), 0.0)
                    lev = lev64.astype(np.float32)
                else:
                    lev, _ = cholesky_predictive_variance(
                        L_u, E_ev, sigma_u_sq=1.0, is_cholesky=True, variance_term=variance_term
                    )
                    lev64 = lev.astype(np.float64)

                P_reg = ((1.0 - eb_eff) * I_d + eb_eff * P_eb) if (P_eb is not None and eb_eff > 0.0) else I_d
                L_p = scipy.linalg.cholesky(P_reg, lower=True, check_finite=False)
                Z_p = scipy.linalg.solve_triangular(L_u, L_p, lower=True, check_finite=False)
                df_eff = float(D) - float(lam_eff) * float(np.sum(Z_p * Z_p))
                s2 = estimate_user_noise_variance(
                    E_tr[idxs], wr, w_u, G_all, bg,
                    df_eff=df_eff, mode=sigma_mode, min_sigma_sq=min_sigma_sq,
                )

                W_out[ui] = w_u.astype(np.float32)
                raw_out[ui] = E_ev_f32 @ w_u.astype(np.float32)
                mu_bg_out[ui] = np.float32(float(mean_tr @ w_u))
                lev_out[ui] = lev
                sig2_out[ui] = np.float32(s2)
                pvar_out[ui] = (
                    (s2 * (1.0 + lev64)) if variance_term == "predictive" else (s2 * lev64)
                ).astype(np.float32)

        if len(rem_users) >= 16 and workers > 1:
            r_chunks = [rem_users[i::workers] for i in range(min(workers, len(rem_users)))]
            with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=len(r_chunks)) as ex:
                list(ex.map(_direct_worker, r_chunks))
        else:
            _direct_worker(rem_users)

    return BayesRidgeResult(
        W=W_out,
        raw_scores=raw_out,
        mu_bg=mu_bg_out,
        leverage=lev_out,
        sigma_u_sq=sig2_out,
        pred_var=pvar_out,
        hist_lens=lens_out,
    )


def fuse_multiview_bayes_cal(
    view_results: Sequence[BayesRidgeResult],
    view_weights: Sequence[float],
    *,
    view_scales: Sequence[float] | None = None,
    tau_0: float = 0.15,
    kappa: float = 1.0,
    return_probit: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse multiple independent Bayesian Ridge view posteriors into `(cal_scores, fused_mean, fused_var)`.

    Under independent view posteriors with global (non-user-specific!) scale factors `scale_v > 0`:
        fused_mean(u, c) = sum_v (w_v / scale_v) * (raw_v(u, c) - mu_bg_v(u))
        fused_var(u, c)  = sum_v (w_v / scale_v)^2 * pred_var_v(u, c)
    Critically, NO per-user row z-scoring is applied, preserving exact cross-user posterior scaling!
    """
    if len(view_results) == 0 or len(view_results) != len(view_weights):
        raise ValueError("view_results and view_weights must be non-empty and equal length")
    scales = [1.0] * len(view_results) if view_scales is None else [float(s) for s in view_scales]
    if len(scales) != len(view_results) or any((not math.isfinite(s) or s <= 0.0) for s in scales):
        raise ValueError(f"view_scales must be finite and > 0, got {scales}")

    shape = view_results[0].raw_scores.shape
    mean_acc = np.zeros(shape, dtype=np.float64)
    var_acc = np.zeros(shape, dtype=np.float64)
    for res, w_raw, s_v in zip(view_results, view_weights, scales):
        w_eff = float(w_raw) / s_v
        if not math.isfinite(w_eff):
            raise ValueError(f"Non-finite view weight/scale: w={w_raw}, scale={s_v}")
        if w_eff == 0.0:
            continue
        mean_acc += w_eff * (res.raw_scores.astype(np.float64) - res.mu_bg.astype(np.float64)[:, None])
        var_acc += (w_eff * w_eff) * np.maximum(res.pred_var.astype(np.float64), 0.0)

    zeros_mu = np.zeros((shape[0],), dtype=np.float64)
    cal = apply_bayes_cal(
        mean_acc, zeros_mu, var_acc,
        tau_0=tau_0, kappa=kappa, return_probit=return_probit,
    )
    return cal, mean_acc.astype(np.float32), var_acc.astype(np.float32)


def fit_bayes_cal_hyperparams(
    val_mean: np.ndarray,
    val_var: np.ndarray,
    val_pools: Sequence[np.ndarray],
    val_targets: Sequence[set[int] | Sequence[int]],
    *,
    tau_grid: Sequence[float] = (0.01, 0.03, 0.08, 0.15, 0.30, 0.60, 1.0),
    kappa_grid: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
    return_probit: bool = True,
) -> tuple[float, float, dict[str, Any]]:
    """Select `(tau_0, kappa)` strictly on disjoint validation users minimizing held-out `bits_per_play`."""
    from eigenrhythm.bench.eval_harness import (
        _masks_from_pools_and_targets,
        calibrate_softmax_temperature,
        compute_bits_per_play_metrics,
    )

    n_items = int(val_mean.shape[1])
    val_pm, val_cm = _masks_from_pools_and_targets(n_items, val_pools, val_targets)
    zeros_mu = np.zeros((val_mean.shape[0],), dtype=np.float64)

    # Split val users 50/50 internally so temperature tau & (tau_0, kappa) do not overfit each other
    u_val = int(val_mean.shape[0])
    mid = max(1, u_val // 2)
    best_bpp = float("inf")
    best_pair = (0.15, 1.0)
    grid_records: list[dict[str, float]] = []

    for t0 in tau_grid:
        for kp in kappa_grid:
            sc = apply_bayes_cal(
                val_mean, zeros_mu, val_var,
                tau_0=float(t0), kappa=float(kp), return_probit=return_probit,
            )
            cal_t = calibrate_softmax_temperature(sc[:mid], val_pm[:mid], val_cm[:mid])
            m = compute_bits_per_play_metrics(
                sc[mid:], val_pm[mid:], val_cm[mid:], tau=float(cal_t["tau"])
            )
            bpp = float(m["bits_per_play"])
            grid_records.append({"tau_0": float(t0), "kappa": float(kp), "val_bpp": bpp})
            if math.isfinite(bpp) and bpp < best_bpp:
                best_bpp = bpp
                best_pair = (float(t0), float(kp))

    return best_pair[0], best_pair[1], {
        "best_tau_0": best_pair[0],
        "best_kappa": best_pair[1],
        "best_val_bpp": round(best_bpp, 5),
        "n_grid": len(grid_records),
    }
