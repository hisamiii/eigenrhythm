"""Inductive Bi-Level Full-Catalog-Gram Ridge Posterior Uncertainty & Cross-User Calibration (`BayesCal`).

Directly addresses `docs/V4_FRONTIER_RESEARCH.md` Section 0 #2/#6, Axis 2, Exp #2/#7 and
`docs/FAILURE_MODES_DEEP_AUDIT.md` FM-7:
  1. Solves the exact Bi-Level Full-Catalog-Gram Ridge system per user via SPD Cholesky
     (`scipy.linalg.cho_factor` / `solve_triangular`, avoiding MKL `SLASWP` bugs):
         A_u = X_u^T W_u X_u + (bg * L_u) * G_all + lam(L_u) * P_reg + alpha_n * X_n^T W_n X_n
     with eigenvalue-damped `P_eb^p` (`p = 0.5`, reducing condition number `98.5 -> 9.9`),
     WITHOUT blind L2-normalization of `w_u^*` (preserving natural per-aspect SNR weighting!).
  2. Extracts exact closed-form epistemic predictive variance `v_u(x) = x^T A_u^{-1} x`
     and Bayesian posterior predictive t-statistic:
         t_Bayes(u, x) = (x^T w_u^* - mu_bg(u)) / sqrt(tau_0^2 + kappa * sigma_u^2 * v_u(x))
     which automatically shrinks overconfident sparse `light_25_40` outliers (`+6.57` z at
     `7.5% P@1`) down below confident `heavy_201p` predictions (`+4.31` z at `57.2% P@1`).
  3. Provides `InductivePosteriorCalibrator` fit strictly on disjoint train users with
     bucket-balanced sample weights, outputting well-calibrated `[0, 1]` hit probabilities
     plus cross-user monotonicity (`Spearman`), `ECE`, Brier, and `bpp` diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from scipy.stats import spearmanr

from eigenrhythm.model.phase8_wave1 import compute_ece


@dataclass(frozen=True)
class BiLevelRidgeConfig:
    """Configuration for exact Bi-Level Full-Catalog-Gram Ridge with posterior variance."""

    lam: float = 10.0
    bg: float = 3.0
    eb_mix: float = 0.0
    eb_prec_power: float = 0.5
    art_alpha: float = 0.25
    adaptive_shrinkage: bool = True
    lam_ref_len: float = 64.0
    lam_len_power: float = 0.35
    neg_alpha: float = 0.0
    neg_target: float = 0.0
    tau0_sq: float = 0.02
    var_scale: float = 1.0
    prior_lam: float | None = None


def _assert_finite(arr: np.ndarray, label: str) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
        raise ValueError(f"FAIL-CLOSED: non-finite values in '{label}'")
    return a


def _damp_precision_matrix(prec_mat: np.ndarray, power: float) -> np.ndarray:
    """Compute SPD matrix power `P^power` (e.g. `P^0.5` drops cond `98.5 -> 9.9`)."""
    P = _assert_finite(np.asarray(prec_mat, dtype=np.float64), "prec_mat")
    P = 0.5 * (P + P.T)
    if abs(float(power) - 1.0) <= 1e-6:
        return P.astype(np.float32)
    eigvals, eigvecs = scipy.linalg.eigh(P, check_finite=False)
    eigvals_d = np.maximum(eigvals, 1e-4) ** float(power)
    # Rescale to preserve trace = D (mean eigenvalue = 1.0)
    eigvals_d *= float(P.shape[0]) / max(float(eigvals_d.sum()), 1e-8)
    P_d = (eigvecs * eigvals_d[None, :]) @ eigvecs.T
    P_d = 0.5 * (P_d + P_d.T)
    return P_d.astype(np.float32)


def _adaptive_lambda(L: int, cfg: BiLevelRidgeConfig) -> float:
    if not cfg.adaptive_shrinkage:
        return float(cfg.lam)
    ratio = max(float(L), 1.0) / max(float(cfg.lam_ref_len), 1.0)
    return float(cfg.lam) * (ratio ** (-float(cfg.lam_len_power)))


def solve_bilevel_ridge_with_posterior(
    emb: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    track_artist_id: np.ndarray,
    *,
    cfg: BiLevelRidgeConfig | None = None,
    prec_mat: np.ndarray | None = None,
    bg_gram: np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    user_neg_items: list[tuple[np.ndarray, np.ndarray]] | None = None,
    user_recs: list[np.ndarray] | None = None,
    user_true_lengths: Sequence[float] | np.ndarray | None = None,
    rec_boost: float = 0.0,
    rec_pow: float = 1.5,
) -> dict[str, np.ndarray]:
    """Solve exact Bi-Level Full-Catalog-Gram Ridge + closed-form posterior variance per user.

    Crucially does NOT blindly L2-normalize `w_u^*` (preserving exact SNR scaling across
    history lengths `L` and across aspects). Uses SPD Cholesky (`cho_factor`/`solve_triangular`)
    for both `w_u^*` and exact candidate leverage `v_u(c) = ||L_u^{-1} x_c||_2^2 = x_c^T A_u^{-1} x_c`.

    Returns dict with:
      - `weights`: `(U, D)` float32 un-normalized Ridge taste vectors `w_u^*`
      - `raw_scores`: `(U, K)` float32 predictive means `x_c^T w_u^*`
      - `bg_mean`: `(U,)` float32 catalog background score mean `mu_cat^T w_u^*`
      - `epist_var`: `(U, K)` float32 exact leverage `x_c^T A_u^{-1} x_c` (strictly > 0)
      - `noise_var`: `(U,)` float32 empirical residual variance `sigma_u^2`
      - `post_std`: `(U, K)` float32 predictive std `sqrt(noise_var * (tau0_sq + var_scale * epist_var))`
      - `bayes_t`: `(U, K)` float32 Bayesian posterior t-stat `(raw_scores - bg_mean) / post_std`
      - `eff_df`: `(U,)` float32 effective degrees of freedom `tr(A_u^{-1} X_u^T W_u X_u)`
    """
    rcfg = cfg or BiLevelRidgeConfig()
    E_raw = np.asarray(emb, dtype=np.float32)
    arts = np.asarray(track_artist_id, dtype=np.int64)
    if E_raw.ndim != 2:
        raise ValueError(f"FAIL-CLOSED: expected 2D emb, got {E_raw.shape}")
    N, D = E_raw.shape
    if len(arts) != N:
        raise ValueError(f"FAIL-CLOSED: track_artist_id len ({len(arts)}) != N ({N})")
    am: np.ndarray | None = None
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (N,) or int(am.sum()) < 1:
            raise ValueError(f"FAIL-CLOSED: invalid allow_mask shape={am.shape} active={int(am.sum())} for N={N}")
        _assert_finite(E_raw[am], "emb[allow_mask]")
    else:
        _assert_finite(E_raw, "emb")
    E = E_raw
    U = len(user_items)
    if len(cand_indices_per_user) != U:
        raise ValueError("FAIL-CLOSED: cand_indices_per_user length != U")
    K = max((len(c) for c in cand_indices_per_user), default=0)

    weights = np.zeros((U, D), dtype=np.float32)
    raw_scores = np.zeros((U, K), dtype=np.float32)
    bg_mean = np.zeros(U, dtype=np.float32)
    epist_var = np.ones((U, K), dtype=np.float32)
    noise_var = np.ones(U, dtype=np.float32)
    post_std = np.ones((U, K), dtype=np.float32)
    bayes_t = np.zeros((U, K), dtype=np.float32)
    eff_df = np.zeros(U, dtype=np.float32)
    if U == 0 or N == 0 or D == 0:
        return {
            "weights": weights,
            "raw_scores": raw_scores,
            "bg_mean": bg_mean,
            "epist_var": epist_var,
            "noise_var": noise_var,
            "post_std": post_std,
            "bayes_t": bayes_t,
            "eff_df": eff_df,
        }

    E64 = E.astype(np.float64)
    E_bg = E64[am] if am is not None else E64
    cat_mean = E_bg.mean(axis=0)
    if bg_gram is not None:
        G_all = _assert_finite(np.asarray(bg_gram, dtype=np.float64), "bg_gram")
    else:
        G_all = (E_bg.T @ E_bg) / float(max(E_bg.shape[0], 1))
    G_all = 0.5 * (G_all + G_all.T)
    I_d = np.eye(D, dtype=np.float64)
    P_eb = _damp_precision_matrix(prec_mat, rcfg.eb_prec_power).astype(np.float64) if prec_mat is not None else None

    for ui in range(U):
        idxs_raw, y_raw = user_items[ui]
        cands = np.asarray(cand_indices_per_user[ui], dtype=np.int64)
        L = len(idxs_raw)
        k_act = len(cands)
        if L == 0:
            continue

        idxs = np.asarray(idxs_raw, dtype=np.int64)
        wr = np.maximum(_assert_finite(np.asarray(y_raw, dtype=np.float64), f"user_items[{ui}].y"), 1e-4).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            wr *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** float(rec_pow))
        if rcfg.art_alpha > 0.0:
            _, inv, cnt = np.unique(arts[idxs], return_inverse=True, return_counts=True)
            wr *= cnt[inv].astype(np.float64) ** (-float(rcfg.art_alpha))
        wr = wr / (float(wr.mean()) + 1e-8)
        L_eff = float(L)
        if user_true_lengths is not None:
            l_true = float(user_true_lengths[ui])
            if not math.isfinite(l_true) or l_true <= 0.0:
                raise ValueError(f"FAIL-CLOSED: invalid user_true_lengths[{ui}]={l_true}")
            if l_true > L_eff:
                wr = wr * (l_true / L_eff)
                L_eff = l_true

        lam_eff = _adaptive_lambda(int(round(L_eff)), rcfg)
        if P_eb is not None and rcfg.eb_mix > 0.0:
            P_reg = (1.0 - float(rcfg.eb_mix)) * I_d + float(rcfg.eb_mix) * P_eb
        else:
            P_reg = I_d

        Xp = _assert_finite(E64[idxs], f"emb[user_items[{ui}]]")  # (L, D)
        Xw_pos = Xp * np.sqrt(wr)[:, None]
        data_prec = Xw_pos.T @ Xw_pos + (float(rcfg.bg) * L_eff) * G_all
        A = data_prec + lam_eff * P_reg
        b = Xp.T @ wr

        if user_neg_items is not None and ui < len(user_neg_items) and rcfg.neg_alpha > 0.0:
            n_idx_raw, n_w_raw = user_neg_items[ui]
            if len(n_idx_raw) > 0:
                nw = np.maximum(np.asarray(n_w_raw, dtype=np.float64), 0.0)
                if float(nw.sum()) > 0.0:
                    nw = nw / (float(nw.mean()) + 1e-8)
                    Xn = E64[np.asarray(n_idx_raw, dtype=np.int64)]
                    Xnw = Xn * np.sqrt(float(rcfg.neg_alpha) * nw)[:, None]
                    neg_prec = Xnw.T @ Xnw
                    data_prec = data_prec + neg_prec
                    A = A + neg_prec
                    if rcfg.neg_target > 0.0:
                        b = b - float(rcfg.neg_alpha * rcfg.neg_target) * (Xn.T @ nw)

        A = 0.5 * (A + A.T)
        try:
            L_chol = scipy.linalg.cholesky(A, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            A.flat[:: D + 1] += 1e-3
            L_chol = scipy.linalg.cholesky(A, lower=True, check_finite=False)

        w_u = scipy.linalg.cho_solve((L_chol, True), b, check_finite=False)
        weights[ui] = w_u.astype(np.float32)
        mu_bg_u = float(cat_mean @ w_u)
        bg_mean[ui] = np.float32(mu_bg_u)

        # Bayesian posterior precision uses a FIXED prior independent of history length `L`
        # (ensuring strict Loewner monotonicity: more plays strictly shrink epistemic variance!).
        if rcfg.prior_lam is not None:
            lam_prior = float(rcfg.prior_lam)
        else:
            # Dimension-calibrated fixed prior matched to catalog Gram trace `tr(G_all) ~ 1`
            lam_prior = min(float(rcfg.lam), max(0.25, 20.0 * (1.0 + float(rcfg.bg)) / float(max(D, 1))))

        if abs(lam_prior - lam_eff) <= 1e-6:
            L_post = L_chol
        else:
            A_post = 0.5 * (data_prec + lam_prior * P_reg + (data_prec + lam_prior * P_reg).T)
            try:
                L_post = scipy.linalg.cholesky(A_post, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                A_post.flat[:: D + 1] += 1e-3
                L_post = scipy.linalg.cholesky(A_post, lower=True, check_finite=False)

        # Effective degrees of freedom: tr(A_post^{-1} Xw_pos^T Xw_pos) = ||L_post^{-1} Xw_pos^T||_F^2
        Z_hist = scipy.linalg.solve_triangular(L_post, Xw_pos.T, lower=True, check_finite=False)
        df_u = float(np.sum(Z_hist * Z_hist))
        eff_df[ui] = np.float32(df_u)

        # Empirical Bayes residual noise variance around positive targets (y_hat vs 1.0)
        pred_pos = Xp @ w_u
        rss = float(np.sum(wr * ((1.0 - pred_pos) ** 2)))
        # Prior-stabilized inverse-gamma posterior mean for noise variance
        sig2_u = (rss + 2.0) / (L_eff + 2.0)
        noise_var[ui] = np.float32(max(sig2_u, 1e-4))

        if k_act > 0:
            Xc = _assert_finite(E64[cands], f"emb[cands[{ui}]]")  # (k_act, D)
            sc_u = Xc @ w_u
            Z_cand = scipy.linalg.solve_triangular(L_post, Xc.T, lower=True, check_finite=False)
            ev_u = np.maximum(np.sum(Z_cand * Z_cand, axis=0), 1e-8)
            pstd_u = np.sqrt(np.maximum(sig2_u * (float(rcfg.tau0_sq) + float(rcfg.var_scale) * ev_u), 1e-8))
            t_u = (sc_u - mu_bg_u) / pstd_u

            raw_scores[ui, :k_act] = sc_u.astype(np.float32)
            epist_var[ui, :k_act] = ev_u.astype(np.float32)
            post_std[ui, :k_act] = pstd_u.astype(np.float32)
            bayes_t[ui, :k_act] = t_u.astype(np.float32)

    return {
        "weights": weights,
        "raw_scores": raw_scores,
        "bg_mean": bg_mean,
        "epist_var": epist_var,
        "noise_var": noise_var,
        "post_std": post_std,
        "bayes_t": bayes_t,
        "eff_df": eff_df,
    }


def solve_multiaspect_bilevel_ridge(
    aspect_embs: Mapping[str, np.ndarray],
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    track_artist_id: np.ndarray,
    *,
    aspect_weights: Mapping[str, float] | None = None,
    cfg: BiLevelRidgeConfig | None = None,
    precs: Mapping[str, np.ndarray] | None = None,
    bg_grams: Mapping[str, np.ndarray] | None = None,
    allow_mask: np.ndarray | None = None,
    precision_weighted: bool = True,
) -> dict[str, Any]:
    """Combine multiple un-normalized Bi-Level Ridge aspects preserving natural SNR weighting.

    Directly implements `V4_FRONTIER_RESEARCH.md` Exp #2: each aspect solves its own
    full-catalog-Gram Ridge WITHOUT blind L2-normalization of `w_{u,a}^*`. When
    `precision_weighted=True`, combines aspects via exact Gaussian Product-of-Experts
    (inverse-predictive-variance weighting) so coherent high-SNR aspects dominate noisy ones.
    """
    if not aspect_embs:
        raise ValueError("FAIL-CLOSED: aspect_embs must be non-empty")
    rcfg = cfg or BiLevelRidgeConfig()
    names = list(aspect_embs.keys())
    aw = {k: float((aspect_weights or {}).get(k, 1.0 / len(names))) for k in names}
    if any((not math.isfinite(v) or v < 0.0) for v in aw.values()) or sum(aw.values()) <= 0.0:
        raise ValueError(f"FAIL-CLOSED: invalid aspect_weights {aw}")

    per_aspect: dict[str, dict[str, np.ndarray]] = {}
    agg_num: np.ndarray | None = None
    agg_den: np.ndarray | None = None
    agg_var: np.ndarray | None = None
    for name in names:
        res = solve_bilevel_ridge_with_posterior(
            aspect_embs[name],
            user_items,
            cand_indices_per_user,
            track_artist_id,
            cfg=rcfg,
            prec_mat=(precs or {}).get(name),
            bg_gram=(bg_grams or {}).get(name),
            allow_mask=allow_mask,
        )
        per_aspect[name] = res
        g = float(aw[name])
        centered = (res["raw_scores"] - res["bg_mean"][:, None]).astype(np.float64)
        var_a = np.maximum(res["post_std"].astype(np.float64) ** 2, 1e-8)
        if precision_weighted:
            prec_a = g / var_a
            agg_num = (prec_a * centered) if agg_num is None else (agg_num + prec_a * centered)
            agg_den = prec_a if agg_den is None else (agg_den + prec_a)
        else:
            agg_num = (g * centered) if agg_num is None else (agg_num + g * centered)
            agg_var = ((g * g) * var_a) if agg_var is None else (agg_var + (g * g) * var_a)

    assert agg_num is not None
    if precision_weighted:
        assert agg_den is not None
        safe_den = np.maximum(agg_den, 1e-8)
        agg_mean = (agg_num / safe_den).astype(np.float32)
        agg_std = np.sqrt(1.0 / safe_den).astype(np.float32)
    else:
        assert agg_var is not None
        agg_mean = agg_num.astype(np.float32)
        agg_std = np.sqrt(np.maximum(agg_var, 1e-8)).astype(np.float32)
    agg_t = (agg_mean / np.maximum(agg_std, 1e-6)).astype(np.float32)
    return {
        "raw_scores": agg_mean,
        "post_std": agg_std,
        "bayes_t": agg_t,
        "per_aspect": per_aspect,
        "aspect_weights": aw,
    }


def bayescal_probit_scores(
    raw_scores: np.ndarray,
    post_var: np.ndarray,
    *,
    bg_mean: np.ndarray | float = 0.0,
    tau0_sq: float = 0.02,
    kappa: float = 1.0,
    shift: float = 0.0,
) -> np.ndarray:
    """Zero-training closed-form Bayesian probit predictive score `Phi((mu - mu_bg - shift) / sqrt(tau0^2 + kappa * var))`."""
    mu = _assert_finite(np.asarray(raw_scores, dtype=np.float64), "raw_scores")
    pv = _assert_finite(np.asarray(post_var, dtype=np.float64), "post_var")
    if np.any(pv < 0.0):
        raise ValueError("FAIL-CLOSED: post_var must be non-negative")
    if float(tau0_sq) <= 0.0 or float(kappa) < 0.0:
        raise ValueError("FAIL-CLOSED: tau0_sq must be > 0 and kappa >= 0")
    bg = np.asarray(bg_mean, dtype=np.float64)
    if bg.ndim == 1 and mu.ndim == 2:
        bg = bg[:, None]
    denom = np.sqrt(float(tau0_sq) + float(kappa) * pv)
    z = (mu - bg - float(shift)) / denom
    return np.clip(ndtr(z), 1e-6, 1.0 - 1e-6).astype(np.float32)


DEFAULT_LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("light_25_40", 0, 40),
    ("med_41_90", 41, 90),
    ("heavy_91_200", 91, 200),
    ("heavy_201p", 201, None),
)


def _assign_length_bucket(length: float, buckets: Sequence[tuple[str, int, int | None]]) -> str:
    for name, lo, hi in buckets:
        if length >= float(lo) and (hi is None or length <= float(hi)):
            return name
    return buckets[-1][0]


class InductivePosteriorCalibrator:
    """Inductive cross-user Bayesian probability calibrator fixing 7.6x calibration inversion.

    Features per `(user, candidate)`:
        `[score_z, bayes_t, log_post_std, log1p(L), user_entropy]`
    Fits regularized logistic calibration strictly on disjoint training users (with optional
    history-bucket-equalized sample weights so `light_25_40` is never drowned 2.6x by `heavy_201p`).
    Strictly inductive: zero user IDs, zero item IDs, zero catalog popularity inputs.
    """

    def __init__(
        self,
        coef: np.ndarray,
        intercept: float,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        *,
        l2_c: float = 1.0,
    ):
        self.coef = _assert_finite(np.asarray(coef, dtype=np.float64), "coef")
        self.intercept = float(intercept)
        self.feat_mean = _assert_finite(np.asarray(feat_mean, dtype=np.float64), "feat_mean")
        self.feat_std = _assert_finite(np.asarray(feat_std, dtype=np.float64), "feat_std")
        self.l2_c = float(l2_c)

    @staticmethod
    def _build_design(
        score_z: np.ndarray,
        bayes_t: np.ndarray,
        post_std: np.ndarray,
        user_lengths: np.ndarray,
        user_entropies: np.ndarray | None = None,
    ) -> np.ndarray:
        sz = _assert_finite(np.asarray(score_z, dtype=np.float64), "score_z")
        bt = _assert_finite(np.asarray(bayes_t, dtype=np.float64), "bayes_t")
        ps = _assert_finite(np.asarray(post_std, dtype=np.float64), "post_std")
        if np.any(ps <= 0.0):
            raise ValueError("FAIL-CLOSED: post_std must be strictly positive")
        ul = _assert_finite(np.asarray(user_lengths, dtype=np.float64), "user_lengths")
        if sz.ndim == 2:
            U, K = sz.shape
            if bt.shape != (U, K) or ps.shape != (U, K):
                raise ValueError("FAIL-CLOSED: mismatched (U, K) shapes for calibration inputs")
            if ul.shape == (U,):
                ul_2d = np.broadcast_to(ul[:, None], (U, K))
            elif ul.shape == (U, K):
                ul_2d = ul
            else:
                raise ValueError(f"FAIL-CLOSED: user_lengths shape {ul.shape} incompatible with ({U}, {K})")
            if user_entropies is None:
                ue_2d = np.zeros((U, K), dtype=np.float64)
            else:
                ue = _assert_finite(np.asarray(user_entropies, dtype=np.float64), "user_entropies")
                ue_2d = np.broadcast_to(ue[:, None], (U, K)) if ue.shape == (U,) else ue
            return np.column_stack([
                sz.ravel(),
                bt.ravel(),
                np.log(np.maximum(ps.ravel(), 1e-6)),
                np.log1p(np.maximum(ul_2d.ravel(), 0.0)),
                ue_2d.ravel(),
            ])
        if sz.ndim == 1:
            n = len(sz)
            ue = np.zeros(n, dtype=np.float64) if user_entropies is None else _assert_finite(np.asarray(user_entropies, dtype=np.float64), "user_entropies")
            return np.column_stack([
                sz,
                bt,
                np.log(np.maximum(ps, 1e-6)),
                np.log1p(np.maximum(ul, 0.0)),
                ue,
            ])
        raise ValueError(f"FAIL-CLOSED: expected 1D or 2D score_z, got shape {sz.shape}")

    @classmethod
    def fit(
        cls,
        score_z: np.ndarray,
        bayes_t: np.ndarray,
        post_std: np.ndarray,
        user_lengths: np.ndarray,
        y_hit: np.ndarray,
        *,
        user_entropies: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        l2_c: float = 1.0,
        balance_length_buckets: bool = True,
    ) -> "InductivePosteriorCalibrator":
        X_full = cls._build_design(score_z, bayes_t, post_std, user_lengths, user_entropies)
        y_raw = _assert_finite(np.asarray(y_hit, dtype=np.float64), "y_hit").ravel()
        if len(y_raw) != len(X_full):
            raise ValueError(f"FAIL-CLOSED: y_hit length ({len(y_raw)}) != design rows ({len(X_full)})")

        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool).ravel()
            if len(vm) != len(X_full):
                raise ValueError("FAIL-CLOSED: valid_mask length mismatch")
            X = X_full[vm]
            y = (y_raw[vm] > 0.0).astype(np.float64)
        else:
            X = X_full
            y = (y_raw > 0.0).astype(np.float64)

        if len(X) == 0:
            raise ValueError("FAIL-CLOSED: zero valid rows for InductivePosteriorCalibrator.fit")

        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
        Xn = (X - mu) / sd
        if len(np.unique(y)) < 2:
            p_base = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
            return cls(np.zeros(X.shape[1]), math.log(p_base / (1.0 - p_base)), mu, sd, l2_c=l2_c)

        if balance_length_buckets:
            # Equalize total sample weight across the 4 history-length buckets (FM-11 fix)
            lens = np.expm1(np.maximum(X[:, 3], 0.0))
            b_names = [_assign_length_bucket(float(lv), DEFAULT_LENGTH_BUCKETS) for lv in lens]
            counts: dict[str, int] = {}
            for bn in b_names:
                counts[bn] = counts.get(bn, 0) + 1
            n_active = max(len(counts), 1)
            sw = np.array([len(X) / float(n_active * counts[bn]) for bn in b_names], dtype=np.float64)
        else:
            sw = np.ones(len(X), dtype=np.float64)

        # Exact strictly-convex L2-regularized logistic regression via SciPy L-BFGS-B
        # (fast, deterministic, zero sklearn deprecation warnings).
        n_feat = Xn.shape[1]
        reg = 1.0 / max(float(l2_c), 1e-6)
        w_sum = float(sw.sum())
        p0 = float(np.clip(np.dot(sw, y) / max(w_sum, 1e-8), 1e-5, 1.0 - 1e-5))
        theta0 = np.zeros(n_feat + 1, dtype=np.float64)
        theta0[n_feat] = math.log(p0 / (1.0 - p0))

        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w_vec = theta[:n_feat]
            b_val = theta[n_feat]
            z = np.clip(Xn @ w_vec + b_val, -30.0, 30.0)
            p = expit(z)
            # Numerically stable softplus(-z) + (1 - y) * z = log1p(exp(z)) - y * z
            nll = np.logaddexp(0.0, z) - y * z
            loss = float(np.dot(sw, nll)) + 0.5 * reg * float(np.dot(w_vec, w_vec))
            err = sw * (p - y)
            grad = np.empty_like(theta)
            grad[:n_feat] = Xn.T @ err + reg * w_vec
            grad[n_feat] = float(err.sum())
            return loss, grad

        opt = minimize(_obj_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
        coef = opt.x[:n_feat]
        intercept = float(opt.x[n_feat])
        return cls(coef, intercept, mu, sd, l2_c=l2_c)

    def predict_proba(
        self,
        score_z: np.ndarray,
        bayes_t: np.ndarray,
        post_std: np.ndarray,
        user_lengths: np.ndarray,
        *,
        user_entropies: np.ndarray | None = None,
    ) -> np.ndarray:
        orig_shape = np.asarray(score_z).shape
        X = self._build_design(score_z, bayes_t, post_std, user_lengths, user_entropies)
        Xn = (X - self.feat_mean[None, :]) / self.feat_std[None, :]
        logits = np.clip(Xn @ self.coef + self.intercept, -20.0, 20.0)
        probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
        return probs.reshape(orig_shape)


def evaluate_cross_user_calibration(
    scores_or_probs: np.ndarray,
    y_true: np.ndarray,
    user_lengths: np.ndarray,
    *,
    is_probability: bool = False,
    top_k: int = 20,
    buckets: Sequence[tuple[str, int, int | None]] = DEFAULT_LENGTH_BUCKETS,
    n_ece_bins: int = 10,
) -> dict[str, Any]:
    """Measure cross-user calibration monotonicity across `light_25_40` .. `heavy_201p` buckets.

    Computes per-bucket mean Top-1 score/prob, empirical `P@1`, `P@top_k`, `Hit@top_k`,
    cross-user `Spearman(top1_score, empirical_p1)` across users and across bucket means,
    plus `ECE`, Brier score, and binary cross-entropy (bits) when `is_probability=True`.
    """
    sc = _assert_finite(np.asarray(scores_or_probs, dtype=np.float64), "scores_or_probs")
    y = _assert_finite(np.asarray(y_true, dtype=np.float64), "y_true")
    ul = _assert_finite(np.asarray(user_lengths, dtype=np.float64), "user_lengths")
    if sc.ndim != 2 or y.shape != sc.shape or ul.shape != (sc.shape[0],):
        raise ValueError("FAIL-CLOSED: shape mismatch in evaluate_cross_user_calibration")

    U, K = sc.shape
    k_eff = min(int(top_k), K)
    top1_sc = np.empty(U, dtype=np.float64)
    top1_hit = np.empty(U, dtype=np.float64)
    topk_prec = np.empty(U, dtype=np.float64)
    topk_hit = np.empty(U, dtype=np.float64)

    for u in range(U):
        order = np.argsort(-sc[u], kind="mergesort")
        top1_sc[u] = sc[u, order[0]]
        top1_hit[u] = 1.0 if y[u, order[0]] > 0.0 else 0.0
        tk = order[:k_eff]
        tk_hits = (y[u, tk] > 0.0).astype(np.float64)
        topk_prec[u] = float(tk_hits.mean()) if k_eff > 0 else 0.0
        topk_hit[u] = 1.0 if float(tk_hits.sum()) > 0.0 else 0.0

    bucket_stats: dict[str, dict[str, float]] = {}
    b_top1_sc: list[float] = []
    b_p1: list[float] = []
    for b_name, lo, hi in buckets:
        m = (ul >= float(lo)) & (ul <= float(hi) if hi is not None else np.ones(U, dtype=bool))
        n_b = int(m.sum())
        if n_b == 0:
            continue
        m_sc = float(top1_sc[m].mean())
        m_p1 = float(top1_hit[m].mean())
        bucket_stats[b_name] = {
            "n_users": float(n_b),
            "mean_top1_score": round(m_sc, 5),
            "empirical_p1": round(m_p1, 5),
            "empirical_p_at_k": round(float(topk_prec[m].mean()), 5),
            "empirical_hit_at_k": round(float(topk_hit[m].mean()), 5),
        }
        b_top1_sc.append(m_sc)
        b_p1.append(m_p1)

    if len(b_top1_sc) >= 2 and np.std(b_top1_sc) > 1e-12 and np.std(b_p1) > 1e-12:
        rho_bucket = float(spearmanr(b_top1_sc, b_p1).statistic)
    else:
        rho_bucket = 0.0

    if U >= 3 and np.std(top1_sc) > 1e-12 and np.std(top1_hit) > 1e-12:
        rho_user_p1 = float(spearmanr(top1_sc, top1_hit).statistic)
    else:
        rho_user_p1 = 0.0

    if U >= 3 and np.std(top1_sc) > 1e-12 and np.std(topk_hit) > 1e-12:
        rho_user_hitk = float(spearmanr(top1_sc, topk_hit).statistic)
    else:
        rho_user_hitk = 0.0

    out: dict[str, Any] = {
        "buckets": bucket_stats,
        "bucket_spearman_top1_vs_p1": round(0.0 if not math.isfinite(rho_bucket) else rho_bucket, 5),
        "user_spearman_top1_vs_p1": round(0.0 if not math.isfinite(rho_user_p1) else rho_user_p1, 5),
        "user_spearman_top1_vs_hitk": round(0.0 if not math.isfinite(rho_user_hitk) else rho_user_hitk, 5),
        "overall_p1": round(float(top1_hit.mean()), 5),
        "overall_hit_at_k": round(float(topk_hit.mean()), 5),
    }

    if is_probability:
        p_clip = np.clip(sc, 1e-6, 1.0 - 1e-6)
        y_bin = (y > 0.0).astype(np.float64)
        out["top1_ece"] = round(compute_ece(np.clip(top1_sc, 0.0, 1.0), top1_hit, n_bins=n_ece_bins), 5)
        out["top1_brier"] = round(float(np.mean((np.clip(top1_sc, 0.0, 1.0) - top1_hit) ** 2)), 5)
        out["all_ece"] = round(compute_ece(p_clip.ravel(), y_bin.ravel(), n_bins=n_ece_bins), 5)
        bce_bits = -(y_bin * np.log2(p_clip) + (1.0 - y_bin) * np.log2(1.0 - p_clip))
        out["all_bce_bits"] = round(float(np.mean(bce_bits)), 5)

    return out
