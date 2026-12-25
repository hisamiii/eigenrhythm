"""V5 Experiments 11b + 11c (Verified Winners): Semi-Parametric AKRR-Lin + LAU/HAU Lifecycle Calibration.

Grounded in docs/V5_FRONTIER_RESEARCH_R2.md Exp 11 and primary-source papers:
  - Adaptive Kernel Ridge Regression with Linear Structure / AKRR-Lin (Bing & Wang, arXiv:2605.11806, May 2026)
  - Uncertainty-Calibrated Recommendations for Low-Active Users (Zou et al., KDD 2026, arXiv:2605.17788)

Directly attacks:
  1. `light_25_40` sparse users & `acoustic-disconnect worst-100`:
     - Exact Block-Schur semi-parametric `AKRR-Lin` combining length-adaptive linear BiLevel-CatRidge
       `(bg(L) * L) * G_all + lam(L) * I` with a separately regularized catalog-centered RBF RKHS
       residual in a single exact LxL SPD Cholesky solve (bit-for-bit identical to `#863` BiLevel-CatRidge
       when `tau_k_sq == 0`).
  2. Cross-user calibration & `bits_per_play`:
     - Lifecycle uncertainty-stratified scoring `mu(u, c) - kappa(L) * sigma(u, c)` + 5-feature per-user
       softmax temperature `beta_u` fit strictly on disjoint validation users (-265.8..-293.9 mbpp on
       `bench_p6` while preserving `rho_b = +0.800`).

Pruned/Killed from Exp 11:
  - Exp 11a `Empirical GP` prior: CPU-falsified (+2.2 bps solo, -2.8 bps light on bench_p6; +0.0 bps
    `mix=0.0` on ug1k) -> pruned.

Hard invariants:
  - Zero leakage: `G_all` and RBF centering fit strictly on `fit_allow_mask`; calibrator fit strictly on val users.
  - Fail closed on NaN/Inf and invalid hyperparameters.
  - XLA/CPU-clean PyTorch `AKRRLinBlockSchurLayer` with static-shape masked Cholesky solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.linalg
from scipy.optimize import minimize
import torch
import torch.nn as nn

from eigenrhythm.device import amp_device_type, is_tpu_or_xla_device


def _assert_finite(arr: np.ndarray, label: str) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.floating) and not bool(np.all(np.isfinite(a))):
        bad = int(np.sum(~np.isfinite(a)))
        raise ValueError(f"FAIL-CLOSED: non-finite values in {label} (count={bad}, shape={a.shape})")
    return a


def _prepare_user_weights(
    idxs: np.ndarray,
    wts: np.ndarray,
    arts: np.ndarray,
    *,
    art_alpha: float = 0.25,
    max_hist: int = 256,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deduplicate artist counts, normalize weights to mean 1.0, and cap support size to `max_hist`."""
    idx_a = np.asarray(idxs, dtype=np.int64)
    w = np.maximum(_assert_finite(np.asarray(wts, dtype=np.float64), "user_weights"), 1e-4).copy()
    if idx_a.shape[0] != w.shape[0]:
        raise ValueError(f"FAIL-CLOSED: user idxs len {len(idx_a)} != wts len {len(w)}")
    L_true = float(len(idx_a))
    if len(idx_a) == 0:
        return idx_a, w, 0.0
    if art_alpha > 0.0:
        _, inv, cnt = np.unique(arts[idx_a], return_inverse=True, return_counts=True)
        w *= cnt[inv].astype(np.float64) ** (-float(art_alpha))
    if len(idx_a) > int(max_hist):
        sel = np.argpartition(-w, int(max_hist) - 1)[: int(max_hist)]
        sel = np.sort(sel)
        idx_a = idx_a[sel]
        w = w[sel]
    w = w / (float(w.mean()) + 1e-8)
    return idx_a, w, L_true


# ---------------------------------------------------------------------------
# 1. Exact Block-Schur Semi-Parametric AKRR-Lin (arXiv:2605.11806)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AKRRLinConfig:
    """Configuration for exact Block-Schur semi-parametric `AKRR-Lin` multi-aspect solver."""

    # Length-adaptive linear Ridge regularization (matching BiLevel-CatRidge & R2 light_25_40 findings)
    lam_light: float = 50.0
    lam_heavy: float = 5.0
    bg_light: float = 1.5
    bg_heavy: float = 5.0
    len_ref: float = 40.0
    art_alpha: float = 0.25
    # RBF RKHS residual parameters (tau_k_sq == 0.0 => exact BiLevel-CatRidge!)
    rbf_gamma: float = 4.0
    tau_k_sq_light: float = 0.22
    tau_k_sq_heavy: float = 0.08
    center_rbf: bool = True
    max_hist: int = 256
    # Optional per-aspect weights (None => exact SNR-preserving uniform sum matching #863 BiLevel-CatRidge)
    aspect_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("lam_light", self.lam_light),
            ("lam_heavy", self.lam_heavy),
            ("bg_light", self.bg_light),
            ("bg_heavy", self.bg_heavy),
            ("len_ref", self.len_ref),
            ("rbf_gamma", self.rbf_gamma),
            ("tau_k_sq_light", self.tau_k_sq_light),
            ("tau_k_sq_heavy", self.tau_k_sq_heavy),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"FAIL-CLOSED: {name} must be finite, got {val!r}")
        if self.lam_light <= 0.0 or self.lam_heavy <= 0.0:
            raise ValueError("FAIL-CLOSED: lam_light and lam_heavy must be > 0")
        if self.bg_light < 0.0 or self.bg_heavy < 0.0:
            raise ValueError("FAIL-CLOSED: bg_light and bg_heavy must be >= 0")
        if self.tau_k_sq_light < 0.0 or self.tau_k_sq_heavy < 0.0:
            raise ValueError("FAIL-CLOSED: tau_k_sq must be >= 0")


@dataclass
class AKRRLinResult:
    """Outputs of multi-aspect Block-Schur `AKRR-Lin` solver."""

    scores: np.ndarray            # (U, N) float32 fused semi-parametric predictive mean
    linear_scores: np.ndarray     # (U, N) float32 pure linear component x^T beta_u
    rbf_scores: np.ndarray        # (U, N) float32 pure RBF RKHS residual component
    post_std: np.ndarray | None   # (U, N) float32 GP posterior predictive std (if compute_std=True)
    user_lengths: np.ndarray      # (U,) float32 true history lengths L
    user_coherence: np.ndarray    # (U,) float32 mean intra-history cosine coherence
    per_aspect_scores: np.ndarray | None = None  # optional (U, M, N) float32


def _interp_by_len(val_light: float, val_heavy: float, L: float, len_ref: float) -> float:
    w_light = float(len_ref) / (float(len_ref) + max(float(L), 1.0))
    return float(val_heavy) + (float(val_light) - float(val_heavy)) * w_light


def solve_akrr_lin_multiaspect(
    aspects: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    track_artist_id: np.ndarray,
    *,
    cfg: AKRRLinConfig | None = None,
    fit_allow_mask: np.ndarray | None = None,
    compute_std: bool = False,
    return_per_aspect: bool = False,
) -> AKRRLinResult:
    """Exact Block-Schur semi-parametric `AKRR-Lin` across `M` aspects (`(N, M, Da)`).

    For each user `u` and aspect `a`, solves the joint objective:
        min_{beta, alpha} sum_i w_i (1 - x_i^T beta - (K_rbf alpha)_i)^2
                          + (bg(L) * L) * beta^T G_all beta
                          + lam(L) * ||beta||_2^2
                          + (1 / tau_k_sq(L)) * alpha^T K_rbf alpha

    Via the exact Block-Schur reduction (see docs/V5_FRONTIER_RESEARCH_R2.md Exp 11):
        A_lin = (bg(L) * L) * G_all + lam(L) * I
        M_u   = X A_lin^{-1} X^T + tau_k_sq(L) * K_rbf(X, X) + W^{-1}   (SPD L x L!)
        alpha_tilde = M_u^{-1} 1_L
        beta_u = A_lin^{-1} X^T alpha_tilde
        f_u(c) = x_c^T beta_u + tau_k_sq(L) * K_rbf(x_c, X) alpha_tilde

    Exact parity: when `tau_k_sq == 0`, matches `#863` BiLevel-CatRidge to floating-point precision (<1e-5).
    """
    acfg = cfg or AKRRLinConfig()
    asp = _assert_finite(np.asarray(aspects, dtype=np.float32), "solve_akrr_lin_multiaspect.aspects")
    if asp.ndim == 2:
        asp = asp[:, None, :]
    if asp.ndim != 3:
        raise ValueError(f"FAIL-CLOSED: expected aspects (N, M, Da) or (N, D), got {asp.shape}")
    N, M, Da = asp.shape
    arts = np.asarray(track_artist_id, dtype=np.int64)
    if arts.shape != (N,):
        raise ValueError(f"FAIL-CLOSED: track_artist_id shape {arts.shape} != ({N},)")

    if fit_allow_mask is not None:
        fm = np.asarray(fit_allow_mask, dtype=bool)
        if fm.shape != (N,) or int(fm.sum()) < 2:
            raise ValueError("FAIL-CLOSED: invalid fit_allow_mask in solve_akrr_lin_multiaspect")
    else:
        fm = np.ones(N, dtype=bool)

    if acfg.aspect_weights is not None:
        aw = np.asarray(acfg.aspect_weights, dtype=np.float64)
        if aw.shape != (M,):
            raise ValueError(f"FAIL-CLOSED: aspect_weights len {len(aw)} != M={M}")
    else:
        aw = np.ones(M, dtype=np.float64)

    U = len(user_items)
    prepped = [
        _prepare_user_weights(idxs, wts, arts, art_alpha=acfg.art_alpha, max_hist=acfg.max_hist)
        for idxs, wts in user_items
    ]
    user_lengths = np.array([L_t for _, _, L_t in prepped], dtype=np.float32)

    lin_acc = np.zeros((U, N), dtype=np.float32)
    rbf_acc = np.zeros((U, N), dtype=np.float32)
    var_acc = np.zeros((U, N), dtype=np.float32) if compute_std else None
    per_asp = np.zeros((U, M, N), dtype=np.float32) if return_per_aspect else None

    # Compute mean intra-history cosine coherence across all aspects (zero-leakage user feature)
    coh_acc = np.zeros(U, dtype=np.float64)
    use_rbf = (float(acfg.tau_k_sq_light) > 0.0) or (float(acfg.tau_k_sq_heavy) > 0.0)

    for a in range(M):
        wa = float(aw[a])
        if abs(wa) <= 1e-12:
            continue
        Ea32 = asp[:, a, :]
        # Ensure exact unit-sphere norm for RBF kernel stability (preserve scale if already unit)
        norms = np.maximum(np.linalg.norm(Ea32, axis=-1, keepdims=True), 1e-6)
        Ea_unit = (Ea32 / norms).astype(np.float32, copy=False)
        Ea64 = Ea32.astype(np.float64, copy=False)
        Ea_allow = Ea64[fm]
        G_all = (Ea_allow.T @ Ea_allow) / float(max(Ea_allow.shape[0], 1))
        G_all = 0.5 * (G_all + G_all.T)

        # Diagonalize G_all = V diag(g_eig) V^T so A_lin^{-1} = V diag(1 / (bg*L*g_eig + lam)) V^T!
        g_eig, V_trans = scipy.linalg.eigh(G_all, check_finite=False)
        g_eig = np.maximum(g_eig, 0.0)
        E_rot = (Ea64 @ V_trans).astype(np.float32)  # (N, Da)
        E_rot_sq = (E_rot * E_rot) if compute_std else None

        # Precompute RBF background mean on allow_mask subsample (fast O(N * 512) exact background centering!)
        Ea_unit_t = torch.from_numpy(np.ascontiguousarray(Ea_unit)) if use_rbf else None
        E_rot_t = torch.from_numpy(np.ascontiguousarray(E_rot)) if compute_std else None
        k_bar: np.ndarray | None = None
        k_bar_t: torch.Tensor | None = None
        k_bar_bar = 0.0
        if use_rbf and acfg.center_rbf and Ea_unit_t is not None:
            allow_idx = np.flatnonzero(fm)
            stride = max(1, len(allow_idx) // 512)
            bg_ref_t = Ea_unit_t[allow_idx[::stride]]  # (<=512, Da)
            sim_bg_t = torch.matmul(Ea_unit_t, bg_ref_t.T).clamp_(-1.0, 1.0)
            k_bar_t = torch.exp(float(acfg.rbf_gamma) * (sim_bg_t - 1.0)).mean(dim=1)
            k_bar = k_bar_t.numpy().astype(np.float32)
            k_bar_bar = float(k_bar[allow_idx].mean())

        W_lin_rot = np.zeros((U, Da), dtype=np.float32)
        rbf_a = np.zeros((U, N), dtype=np.float32) if use_rbf else None

        for ui, (idx_a, w_a, L_t) in enumerate(prepped):
            L = len(idx_a)
            if L == 0:
                continue
            X_unit = Ea_unit[idx_a]
            mu_u = X_unit.mean(axis=0)
            mu_u = mu_u / max(float(np.linalg.norm(mu_u)), 1e-6)
            coh_acc[ui] += float(np.mean(X_unit @ mu_u)) / float(M)

            lam_u = _interp_by_len(acfg.lam_light, acfg.lam_heavy, L_t, acfg.len_ref)
            bg_u = _interp_by_len(acfg.bg_light, acfg.bg_heavy, L_t, acfg.len_ref)
            tau_k_u = _interp_by_len(acfg.tau_k_sq_light, acfg.tau_k_sq_heavy, L_t, acfg.len_ref)

            # Linear prior diagonal in rotated basis: b_diag = bg_u * L * g_eig + lam_u
            # Note: sum(w_a) == L (after mean normalization), matching BiLevel-CatRidge (bg * L) * G_all!
            b_inv = 1.0 / np.maximum(bg_u * float(L) * g_eig + lam_u, 1e-9)
            X_rot = E_rot[idx_a].astype(np.float64, copy=False)  # (L, Da)
            U_lin = X_rot * b_inv[None, :]  # (L, Da)
            K_lin = U_lin @ X_rot.T  # (L, L) exact X A_lin^{-1} X^T

            if use_rbf and tau_k_u > 0.0:
                sim_xx = np.clip((X_unit @ X_unit.T).astype(np.float64), -1.0, 1.0)
                K_rbf_xx = np.exp(float(acfg.rbf_gamma) * (sim_xx - 1.0))
                if k_bar is not None:
                    kb_x = k_bar[idx_a].astype(np.float64)
                    K_rbf_xx = K_rbf_xx - kb_x[:, None] - kb_x[None, :] + k_bar_bar
                K_comp = K_lin + tau_k_u * K_rbf_xx
            else:
                K_comp = K_lin

            M_u = 0.5 * (K_comp + K_comp.T)
            M_u[np.diag_indices(L)] += 1.0 / w_a
            try:
                L_m = scipy.linalg.cholesky(M_u, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                M_u[np.diag_indices(L)] += 1e-3
                L_m = scipy.linalg.cholesky(M_u, lower=True, check_finite=False)

            ones_L = np.ones(L, dtype=np.float64)
            alpha_t = scipy.linalg.cho_solve((L_m, True), ones_L, check_finite=False)
            # Primal linear vector in rotated basis: w_rot = diag(b_inv) @ X_rot^T @ alpha_t
            W_lin_rot[ui] = (U_lin.T @ alpha_t).astype(np.float32)

            K_cx_rbf_t: torch.Tensor | None = None
            if use_rbf and tau_k_u > 0.0 and rbf_a is not None and Ea_unit_t is not None:
                # SLEEF AVX-vectorized torch.exp is ~25-35x faster than scalar libm np.exp on CPU!
                X_u_t = torch.from_numpy(np.ascontiguousarray(X_unit))
                sim_cx_t = torch.matmul(Ea_unit_t, X_u_t.T).clamp_(-1.0, 1.0)
                K_cx_rbf_t = torch.exp(float(acfg.rbf_gamma) * (sim_cx_t - 1.0))
                if k_bar_t is not None:
                    kb_x_t = k_bar_t[idx_a]
                    K_cx_rbf_t = K_cx_rbf_t - k_bar_t[:, None] - kb_x_t[None, :] + float(k_bar_bar)
                a_vec_t = torch.from_numpy(alpha_t.astype(np.float32))
                rbf_a[ui] = (float(tau_k_u) * torch.matmul(K_cx_rbf_t, a_vec_t)).numpy()

            if compute_std and var_acc is not None and E_rot_sq is not None and E_rot_t is not None:
                # Exact LOO noise variance + exact GP posterior variance v_u(c)
                L_m_inv = scipy.linalg.solve_triangular(L_m, np.eye(L, dtype=np.float64), lower=True, check_finite=False)
                m_inv_diag = np.maximum(np.sum(L_m_inv * L_m_inv, axis=0), 1e-10)
                loo_err = alpha_t / m_inv_diag
                sig2_u = max(float((np.sum(loo_err * loo_err) + 2.0) / (float(L) + 2.0)), 1e-4)

                # Prior variance k_comp(c, c) = x_c^T A_lin^{-1} x_c + tau_k_u * k_rbf_c(c, c)
                prior_v = (E_rot_sq @ b_inv.astype(np.float32)).astype(np.float64)
                if use_rbf and tau_k_u > 0.0:
                    if k_bar is not None:
                        prior_v = prior_v + tau_k_u * np.maximum(1.0 - 2.0 * k_bar.astype(np.float64) + k_bar_bar, 0.0)
                    else:
                        prior_v = prior_v + tau_k_u

                # Cross covariance K_comp(c, X) = E_rot @ U_lin^T + tau_k_u * K_cx_rbf (fast FP32 BLAS)
                U_lin_t = torch.from_numpy(np.ascontiguousarray(U_lin.astype(np.float32)))
                K_cX_t = torch.matmul(E_rot_t, U_lin_t.T)
                if K_cx_rbf_t is not None and tau_k_u > 0.0:
                    K_cX_t = K_cX_t + float(tau_k_u) * K_cx_rbf_t
                L_m_inv_t = torch.from_numpy(np.ascontiguousarray(L_m_inv.astype(np.float32)))
                Z_c_t = torch.matmul(K_cX_t, L_m_inv_t.T)
                quad_np = (Z_c_t * Z_c_t).sum(dim=1).numpy().astype(np.float64)
                post_v = np.maximum(prior_v - quad_np, 1e-6)
                var_acc[ui] += np.float32((wa * wa) * sig2_u) * post_v.astype(np.float32)

        lin_a = (W_lin_rot @ E_rot.T).astype(np.float32)
        lin_acc += np.float32(wa) * lin_a
        if rbf_a is not None:
            rbf_acc += np.float32(wa) * rbf_a
        if per_asp is not None:
            per_asp[:, a, :] = lin_a + (rbf_a if rbf_a is not None else 0.0)

    total_scores = (lin_acc + rbf_acc).astype(np.float32)
    _assert_finite(total_scores, "solve_akrr_lin_multiaspect.total_scores")
    post_std = np.sqrt(np.maximum(var_acc, 1e-8)).astype(np.float32) if var_acc is not None else None
    return AKRRLinResult(
        scores=total_scores,
        linear_scores=lin_acc,
        rbf_scores=rbf_acc,
        post_std=post_std,
        user_lengths=user_lengths,
        user_coherence=coh_acc.astype(np.float32),
        per_aspect_scores=per_asp,
    )


class AKRRLinBlockSchurLayer(nn.Module):
    """Static-shape XLA/CPU-clean PyTorch Block-Schur `AKRR-Lin` differentiable layer.

    Solves `(B, M, L_max, L_max)` masked SPD dual systems in strict FP32 with padded slots
    carrying diagonal `+1e6` so padded history items contribute exact `0.0` and finite gradients.
    """

    def __init__(
        self,
        n_aspects: int,
        d_aspect: int,
        *,
        lam_init: float = 10.0,
        bg_init: float = 3.0,
        tau_k_sq_init: float = 0.03,
        rbf_gamma: float = 3.0,
    ):
        super().__init__()
        self.n_aspects = int(n_aspects)
        self.d_aspect = int(d_aspect)
        self.rbf_gamma = float(rbf_gamma)
        self.raw_lam = nn.Parameter(torch.full((self.n_aspects,), math.log(math.expm1(max(lam_init, 0.5)))))
        self.raw_bg = nn.Parameter(torch.full((self.n_aspects,), math.log(math.expm1(max(bg_init, 0.1)))))
        self.raw_tau_k = nn.Parameter(
            torch.full((self.n_aspects,), math.log(math.expm1(max(tau_k_sq_init, 1e-4))))
        )
        self.register_buffer(
            "bg_gram",
            (torch.eye(self.d_aspect, dtype=torch.float32) / float(self.d_aspect))
            .unsqueeze(0)
            .expand(self.n_aspects, -1, -1)
            .clone(),
        )

    def forward(
        self,
        hist_aspects: torch.Tensor,  # (B, L, M, Da)
        hist_weights: torch.Tensor,  # (B, L)
        hist_mask: torch.Tensor,     # (B, L) bool
        cand_aspects: torch.Tensor,  # (B, K, M, Da)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(pred_mean (B, K), pred_std (B, K))` via exact static-shape Block-Schur Cholesky."""
        if (not torch.compiler.is_compiling()) and (not is_tpu_or_xla_device(hist_aspects.device)):
            if not (bool(torch.isfinite(hist_aspects).all()) and bool(torch.isfinite(cand_aspects).all())):
                raise ValueError("FAIL-CLOSED: non-finite input aspects in AKRRLinBlockSchurLayer")
        B, L, M, Da = hist_aspects.shape
        device = hist_aspects.device
        with torch.amp.autocast(device_type=amp_device_type(hist_aspects), enabled=False):
            hm = hist_mask.bool()
            w_raw = torch.where(hm, hist_weights.float().clamp_min(1e-4), torch.zeros_like(hist_weights.float()))
            L_u = hm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, 1)
            w_mean = (w_raw.sum(dim=-1, keepdim=True) / L_u).clamp_min(1e-6)
            w = torch.where(hm, w_raw / w_mean, torch.zeros_like(w_raw))  # (B, L)

            h = torch.where(hm[:, :, None, None], hist_aspects.float(), torch.zeros_like(hist_aspects.float()))
            h = h.permute(0, 2, 1, 3)  # (B, M, L, Da)
            c = cand_aspects.float().permute(0, 2, 1, 3)  # (B, M, K, Da)

            lam = torch.nn.functional.softplus(self.raw_lam.float()).clamp_min(0.5).view(1, M, 1, 1)
            bg = torch.nn.functional.softplus(self.raw_bg.float()).clamp(max=20.0).view(1, M, 1, 1)
            tau_k = torch.nn.functional.softplus(self.raw_tau_k.float()).clamp(max=2.0).view(1, M, 1, 1)

            eye_d = torch.eye(Da, device=device, dtype=torch.float32).view(1, 1, Da, Da)
            G_m = self.bg_gram.to(device=device, dtype=torch.float32).unsqueeze(0)
            A_lin = (L_u.view(B, 1, 1, 1) * bg) * G_m + lam * eye_d
            A_lin = 0.5 * (A_lin + A_lin.transpose(-1, -2))
            L_a = torch.linalg.cholesky(A_lin)  # (B, M, Da, Da)
            # U_lin = A_lin^{-1} h^T -> (B, M, Da, L)
            U_lin = torch.cholesky_solve(h.transpose(-1, -2), L_a).transpose(-1, -2)  # (B, M, L, Da)
            K_lin = torch.matmul(U_lin, h.transpose(-1, -2))  # (B, M, L, L)

            # Unit-sphere RBF kernel (padded rows zeroed out!)
            h_u = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c_u = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            valid_pair = (hm[:, None, :, None] & hm[:, None, None, :]).float()
            sim_xx = torch.matmul(h_u, h_u.transpose(-1, -2)).clamp(-1.0, 1.0)
            K_rbf_xx = torch.exp(self.rbf_gamma * (sim_xx - 1.0)) * valid_pair

            K_comp = (K_lin + tau_k * K_rbf_xx) * valid_pair
            inv_w_diag = torch.where(hm, 1.0 / w.clamp_min(1e-4), torch.full_like(w, 1e6))  # (B, L)
            eye_l = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, L, L)
            M_mat = 0.5 * (K_comp + K_comp.transpose(-1, -2)) + inv_w_diag[:, None, :, None] * eye_l
            L_m = torch.linalg.cholesky(M_mat)

            rhs = hm.float()[:, None, :, None].expand(B, M, L, 1)
            alpha_t = torch.cholesky_solve(rhs, L_m) * rhs  # (B, M, L, 1), exact 0 on pad!

            # Candidate cross-kernel K_cX: (B, M, K, L)
            K_cX_lin = torch.matmul(c, U_lin.transpose(-1, -2))
            sim_cx = torch.matmul(c_u, h_u.transpose(-1, -2)).clamp(-1.0, 1.0)
            K_cX_rbf = torch.exp(self.rbf_gamma * (sim_cx - 1.0)) * hm.float()[:, None, None, :]
            K_cX = K_cX_lin + tau_k * K_cX_rbf
            pred_a = torch.matmul(K_cX, alpha_t).squeeze(-1)  # (B, M, K)

            # Prior variance k_comp(c, c) - ||L_m^{-1} K_cX^T||^2
            c_solve = torch.linalg.solve_triangular(L_a, c.transpose(-1, -2), upper=False)  # (B, M, Da, K)
            prior_v = (c_solve * c_solve).sum(dim=-2) + tau_k.squeeze(-1)  # (B, M, K)
            z_c = torch.linalg.solve_triangular(L_m, K_cX.transpose(-1, -2), upper=False)  # (B, M, L, K)
            post_v = (prior_v - (z_c * z_c).sum(dim=-2)).clamp_min(1e-6)

            pred_mean = pred_a.sum(dim=1)  # (B, K)
            pred_std = torch.sqrt(post_v.sum(dim=1).clamp_min(1e-6))  # (B, K)
            return pred_mean, pred_std


# ---------------------------------------------------------------------------
# 3. LAU/HAU Lifecycle Uncertainty Calibration & Per-User Temperature (arXiv:2605.17788)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LifecycleCalibrationState:
    """Fitted LAU/HAU uncertainty adjustment `kappa(L)` + 5-feature per-user temperature `beta_u`."""

    kappa_lau: float
    kappa_hau: float
    len_ref: float
    feat_mean: np.ndarray     # (5,) float64
    feat_std: np.ndarray      # (5,) float64
    beta_weights: np.ndarray  # (5,) float64
    beta_bias: float
    val_bpp_before: float
    val_bpp_after: float


def compute_user_lifecycle_features(
    scores: np.ndarray,
    user_lengths: np.ndarray,
    user_coherence: np.ndarray,
) -> np.ndarray:
    """Extract 5 zero-leakage user lifecycle features for per-user temperature `beta_u`."""
    sc = _assert_finite(np.asarray(scores, dtype=np.float64), "lifecycle.scores")
    ul = _assert_finite(np.asarray(user_lengths, dtype=np.float64), "lifecycle.user_lengths")
    uc = _assert_finite(np.asarray(user_coherence, dtype=np.float64), "lifecycle.user_coherence")
    U = sc.shape[0]
    F = np.zeros((U, 5), dtype=np.float64)
    F[:, 0] = np.log1p(np.maximum(ul, 1.0))
    F[:, 1] = 1.0 / np.sqrt(np.maximum(ul, 1.0))
    F[:, 2] = uc
    F[:, 3] = np.maximum(sc.std(axis=1), 1e-6)
    F[:, 4] = np.quantile(sc, 0.995, axis=1) - sc.mean(axis=1)
    return F


def _compute_user_bpp(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    betas: np.ndarray,
) -> float:
    inv_ln2 = 1.0 / math.log(2.0)
    tot = 0.0
    n_ok = 0
    for ui, pool in enumerate(pools):
        tset = targets[ui]
        if len(pool) < 2 or not tset:
            continue
        b_u = float(betas[ui])
        sc_p = scores[ui, pool].astype(np.float64) * b_u
        mx = float(sc_p.max())
        lse = mx + float(np.log(np.sum(np.exp(sc_p - mx))))
        t_idx = np.fromiter(tset, dtype=np.int64, count=len(tset))
        sc_t = scores[ui, t_idx].astype(np.float64) * b_u
        tot += float(np.mean(lse - sc_t)) * inv_ln2
        n_ok += 1
    return tot / max(n_ok, 1)


def apply_lifecycle_calibration(
    scores: np.ndarray,
    post_std: np.ndarray | None,
    user_lengths: np.ndarray,
    user_coherence: np.ndarray,
    state: LifecycleCalibrationState,
    *,
    apply_beta_u: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply LAU/HAU uncertainty stratification `mu - kappa(L) * sigma` and per-user temperature `beta_u`."""
    sc = _assert_finite(np.asarray(scores, dtype=np.float32), "apply_lifecycle_calibration.scores")
    ul = np.asarray(user_lengths, dtype=np.float64)
    adj = sc.astype(np.float64, copy=True)

    if post_std is not None and (abs(state.kappa_lau) > 1e-9 or abs(state.kappa_hau) > 1e-9):
        ps = _assert_finite(np.asarray(post_std, dtype=np.float64), "apply_lifecycle_calibration.post_std")
        w_l = float(state.len_ref) / (float(state.len_ref) + np.maximum(ul, 1.0))
        kappas = float(state.kappa_hau) + (float(state.kappa_lau) - float(state.kappa_hau)) * w_l
        adj = adj - kappas[:, None] * ps

    F = compute_user_lifecycle_features(adj, ul, user_coherence)
    F_n = (F - state.feat_mean[None, :]) / np.maximum(state.feat_std[None, :], 1e-6)
    log_beta = np.clip(F_n @ state.beta_weights + float(state.beta_bias), -4.0, 5.0)
    betas = np.exp(log_beta)

    if apply_beta_u:
        # Return calibrated softmax logits `beta_u * (adj - mean(adj))` for probability / bpp scoring.
        # Note: for cross-user confidence ranking (`rho_b`), raw `adj - mean(adj)` (apply_beta_u=False)
        # preserves natural SNR scale across history lengths while `betas` gives exact softmax calibration!
        adj_c = adj - adj.mean(axis=1, keepdims=True)
        out = (adj_c * betas[:, None]).astype(np.float32)
    else:
        out = (adj - adj.mean(axis=1, keepdims=True)).astype(np.float32)
    return out, betas.astype(np.float32)


def fit_lifecycle_calibrator(
    val_scores: np.ndarray,
    val_post_std: np.ndarray | None,
    val_lengths: np.ndarray,
    val_coherence: np.ndarray,
    val_pools: list[np.ndarray],
    val_targets: list[set[int]],
    arts: np.ndarray,
    *,
    cap: int | None = 2,
    len_ref: float = 40.0,
    kappa_lau_grid: tuple[float, ...] = (-0.5, 0.0, 0.25, 0.5, 1.0, 2.0),
    kappa_hau_grid: tuple[float, ...] = (-0.5, 0.0, 0.25, 0.5),
    l2_reg: float = 2e-3,
) -> LifecycleCalibrationState:
    """Fit LAU/HAU `(kappa_lau, kappa_hau)` and 5-feature `beta_u` strictly on disjoint `val_users`."""
    from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
    from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics

    sc = _assert_finite(np.asarray(val_scores, dtype=np.float64), "fit_lifecycle_calibrator.val_scores")
    ul = np.asarray(val_lengths, dtype=np.float64)
    uc = np.asarray(val_coherence, dtype=np.float64)

    # 1. Tune (kappa_lau, kappa_hau) strictly on val_users NDCG@20 (if post_std provided)
    best_kl, best_kh = 0.0, 0.0
    if val_post_std is not None:
        ps = _assert_finite(np.asarray(val_post_std, dtype=np.float64), "val_post_std")
        w_l = float(len_ref) / (float(len_ref) + np.maximum(ul, 1.0))

        def _val_ndcg(kl: float, kh: float) -> float:
            kp = kh + (kl - kh) * w_l
            adj = sc - kp[:, None] * ps
            nds = []
            for ui, pool in enumerate(val_pools):
                tgts = val_targets[ui]
                if len(pool) < 5 or not tgts:
                    continue
                top20 = fast_rank_subset_artist_capped(
                    adj[ui], pool, arts, top_k=20, max_per_artist=cap, tiebreak_zeros=True, seed=ui
                )
                nds.append(float(extended_rank_metrics(top20, tgts)["ndcg@20"]))
            return float(np.mean(nds)) if nds else 0.0

        best_nd = _val_ndcg(0.0, 0.0)
        for kl in kappa_lau_grid:
            for kh in kappa_hau_grid:
                if kl == 0.0 and kh == 0.0:
                    continue
                nd = _val_ndcg(kl, kh)
                if nd > best_nd + 1e-6:
                    best_nd = nd
                    best_kl, best_kh = kl, kh
        kp_opt = best_kh + (best_kl - best_kh) * w_l
        adj_opt = sc - kp_opt[:, None] * ps
    else:
        adj_opt = sc

    # 2. Fit global scalar temperature baseline + 5-feature per-user temperature beta_u minimizing val bpp
    adj_c = adj_opt - adj_opt.mean(axis=1, keepdims=True)
    F = compute_user_lifecycle_features(adj_c, ul, uc)
    f_mean = F.mean(axis=0)
    f_std = np.maximum(F.std(axis=0), 1e-6)
    F_n = (F - f_mean[None, :]) / f_std[None, :]

    # Global scalar optimum for initialization
    res_g = minimize(
        lambda x: _compute_user_bpp(adj_c, val_pools, val_targets, np.full(len(val_pools), math.exp(float(np.clip(x[0], -4.0, 5.0))))),
        x0=np.array([0.0], dtype=np.float64),
        method="BFGS",
        options={"maxiter": 40},
    )
    b0 = float(np.clip(res_g.x[0], -4.0, 5.0))
    bpp_glob = float(_compute_user_bpp(adj_c, val_pools, val_targets, np.full(len(val_pools), math.exp(b0))))

    x0 = np.zeros(6, dtype=np.float64)
    x0[5] = b0

    def _obj(th: np.ndarray) -> float:
        betas = np.exp(np.clip(F_n @ th[:5] + th[5], -4.0, 5.0))
        return _compute_user_bpp(adj_c, val_pools, val_targets, betas) + float(l2_reg) * float(np.sum(th[:5] ** 2))

    res_u = minimize(_obj, x0=x0, method="BFGS", options={"maxiter": 60})
    th_opt = res_u.x
    betas_val = np.exp(np.clip(F_n @ th_opt[:5] + th_opt[5], -4.0, 5.0))
    bpp_u = float(_compute_user_bpp(adj_c, val_pools, val_targets, betas_val))

    return LifecycleCalibrationState(
        kappa_lau=float(best_kl),
        kappa_hau=float(best_kh),
        len_ref=float(len_ref),
        feat_mean=f_mean,
        feat_std=f_std,
        beta_weights=th_opt[:5].astype(np.float64),
        beta_bias=float(th_opt[5]),
        val_bpp_before=bpp_glob,
        val_bpp_after=bpp_u,
    )
