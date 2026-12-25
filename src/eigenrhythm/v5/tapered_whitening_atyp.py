"""V5 Experiment 14a (Verified Winner): Asymmetric Spectral-Tapered ZCA + Length-Adaptive DualTaper.

Grounded in Ahnouch & Elaachak (arXiv:2609.23117, Sep 2026) and docs/V5_FRONTIER_RESEARCH_R2.md Exp 14:
  1. Constant power=0.50 P0-1 ZCA whitening amplifies trailing noise eigenvectors (PR -> 99.2% flat),
     sharpening top-20 on dense histories while dropping global ROC-AUC and hurting sparse `light_25_40`
     and `ultra_underground` users.
  2. Asymmetric Spectral-Tapered ZCA replaces constant power=0.50 with a monotonic spectral taper:
         p(j) = p_tail + (p_head - p_tail) * sigmoid(log((eig_j + eps) / (eig_cut + eps)) / tau_p)
         inv_scale_j = (eig_j + eps)^(-p(j))
     preserving full de-coning on dominant anisotropic PCs (p_head=0.50) while attenuating trailing
     noise amplification (p_tail < 0.50) in the exact original ZCA coordinate frame.
  3. Length-Adaptive `DualTaper` blends sharp P0-1 ZCA (for dense `heavy_201p` histories) with
     Tapered-ZCA (for sparse `light_25_40` histories) using `w(L) = w_heavy + (w_light - w_heavy) * L_ref/(L_ref+L)`.
  4. Zero-Cost Mahalanobis Semantic Atypicality `log(||(x - mu) @ W_zca||_2^2 + eps)` is retained as a
     +0 FLOPs diagnostic side output. (Note: Stage-1 `AtypicalityOODGate` Exp 14b was CPU-falsified:
     -15.4 bps cap2 and Gate 2 depth_ratio=1.0538 > 1.05 on bench_p6 -> pruned.)

Hard invariants:
  - Zero leakage: statistics fit strictly on `fit_mask` with runtime artist-disjointness checks.
  - Fail closed on NaN/Inf, malformed shapes, invalid hyperparameters, or < 2 fit rows.
  - XLA/CPU-clean PyTorch `TaperedAspectZCALayer` (static shapes, FP32 whitening math).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from eigenrhythm.device import amp_device_type, is_tpu_or_xla_device


def _assert_finite_np(arr: np.ndarray, label: str) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.floating) and not bool(np.all(np.isfinite(a))):
        bad = int(np.sum(~np.isfinite(a)))
        raise ValueError(f"FAIL-CLOSED: non-finite values in {label} (count={bad}, shape={a.shape})")
    return a


def _assert_artist_disjoint(
    fit_mask: np.ndarray,
    track_artist_ids: np.ndarray | None,
    forbidden_artist_ids: np.ndarray | set[int] | None,
    *,
    label: str,
) -> None:
    if track_artist_ids is None or forbidden_artist_ids is None:
        return
    arts = np.asarray(track_artist_ids, dtype=np.int64)
    if arts.ndim != 1 or arts.shape[0] != fit_mask.shape[0]:
        raise ValueError(
            f"FAIL-CLOSED: {label} track_artist_ids shape {arts.shape} != fit_mask shape {fit_mask.shape}"
        )
    if isinstance(forbidden_artist_ids, set):
        forb = np.fromiter(forbidden_artist_ids, dtype=np.int64, count=len(forbidden_artist_ids))
    else:
        forb = np.asarray(forbidden_artist_ids, dtype=np.int64).ravel()
    if forb.size == 0:
        return
    fit_arts = arts[fit_mask]
    overlap = np.intersect1d(fit_arts, forb)
    if overlap.size > 0:
        raise AssertionError(
            f"FAIL-CLOSED: {label} artist-disjointness violation: {overlap.size} forbidden artists leaked into fit_mask"
        )


def _tapered_fingerprint(mu: np.ndarray, mat: np.ndarray) -> str:
    mu_f = np.ascontiguousarray(np.asarray(mu, dtype=np.float32))
    mat_f = np.ascontiguousarray(np.asarray(mat, dtype=np.float32))
    _assert_finite_np(mu_f, "tapered_zca.mu")
    _assert_finite_np(mat_f, "tapered_zca.mat")
    h = hashlib.sha256()
    h.update(b"eigenrhythm/v5/tapered-aspect-zca/v1")
    for arr in (mu_f, mat_f):
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class TaperedWhiteningConfig:
    """Configuration for Asymmetric Spectral-Tapered ZCA whitening (`Exp 14`)."""

    eps_ratio: float = 0.02
    power_head: float = 0.50
    power_tail: float = 0.25
    taper_frac: float = 0.50
    taper_temp: float = 0.35
    drop_pc1: bool = False
    min_eps: float = 1e-7
    # Optional per-aspect override for power_tail (e.g., stronger tail damping on CF aspect)
    cf_aspect_idx: int | None = None
    cf_power_tail: float | None = None
    cf_eps_ratio: float | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("eps_ratio", self.eps_ratio),
            ("power_head", self.power_head),
            ("power_tail", self.power_tail),
            ("taper_frac", self.taper_frac),
            ("taper_temp", self.taper_temp),
            ("min_eps", self.min_eps),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"FAIL-CLOSED: {name} must be finite, got {val!r}")
        if self.eps_ratio <= 0.0:
            raise ValueError(f"FAIL-CLOSED: eps_ratio must be > 0, got {self.eps_ratio}")
        if not (0.0 <= self.power_tail <= self.power_head <= 1.0):
            raise ValueError(
                f"FAIL-CLOSED: require 0 <= power_tail ({self.power_tail}) <= power_head ({self.power_head}) <= 1"
            )
        if not (0.0 < self.taper_frac < 1.0):
            raise ValueError(f"FAIL-CLOSED: taper_frac must be in (0, 1), got {self.taper_frac}")
        if self.taper_temp <= 0.0:
            raise ValueError(f"FAIL-CLOSED: taper_temp must be > 0, got {self.taper_temp}")
        if self.cf_power_tail is not None and not (0.0 <= float(self.cf_power_tail) <= self.power_head):
            raise ValueError(
                f"FAIL-CLOSED: cf_power_tail ({self.cf_power_tail}) must lie in [0, power_head={self.power_head}]"
            )
        if self.cf_eps_ratio is not None and float(self.cf_eps_ratio) <= 0.0:
            raise ValueError(f"FAIL-CLOSED: cf_eps_ratio must be > 0, got {self.cf_eps_ratio}")


@dataclass
class TaperedAspectZCAState:
    """Fitted unsupervised Asymmetric Spectral-Tapered ZCA state across `M` aspects."""

    mu: np.ndarray            # (M, Da) float32
    mat: np.ndarray           # (M, Da, Da) float32 symmetric frame-preserving ZCA matrices
    eigenvalues: np.ndarray   # (M, Da) float32 sorted descending
    taper_powers: np.ndarray  # (M, Da) float32 monotonic p(j) in [power_tail, power_head]
    atyp_mean: np.ndarray     # (M,) float32 mean log-atypicality on fit_mask
    atyp_std: np.ndarray      # (M,) float32 std log-atypicality on fit_mask
    cfg: TaperedWhiteningConfig
    n_fit: int
    fingerprint: str


def compute_spectral_taper_powers(
    eigvals_desc: np.ndarray,
    *,
    eps: float,
    power_head: float,
    power_tail: float,
    taper_frac: float,
    taper_temp: float,
) -> np.ndarray:
    """Compute smooth monotonic spectral taper `p(j) in [power_tail, power_head]` for descending eigenvalues."""
    ev = np.maximum(np.asarray(eigvals_desc, dtype=np.float64), 0.0)
    D = int(ev.shape[0])
    if D == 0:
        return np.zeros(0, dtype=np.float64)
    if abs(float(power_head) - float(power_tail)) <= 1e-12:
        return np.full(D, float(power_head), dtype=np.float64)
    cut_idx = min(max(int(round(float(taper_frac) * (D - 1))), 0), D - 1)
    eig_cut = float(ev[cut_idx])
    log_ratio = np.log((ev + float(eps)) / (eig_cut + float(eps)))
    logits = np.clip(log_ratio / max(float(taper_temp), 1e-6), -40.0, 40.0)
    sig = 1.0 / (1.0 + np.exp(-logits))
    powers = float(power_tail) + (float(power_head) - float(power_tail)) * sig
    return np.clip(powers, float(power_tail), float(power_head))


def fit_tapered_aspect_zca(
    aspects: np.ndarray,
    *,
    cfg: TaperedWhiteningConfig | None = None,
    fit_mask: np.ndarray | None = None,
    track_artist_ids: np.ndarray | None = None,
    forbidden_artist_ids: np.ndarray | set[int] | None = None,
) -> TaperedAspectZCAState:
    """Fit Asymmetric Spectral-Tapered ZCA strictly on `fit_mask` (zero target/sibling leakage)."""
    tcfg = cfg or TaperedWhiteningConfig()
    asp = np.asarray(aspects, dtype=np.float32)
    if asp.ndim != 3:
        raise ValueError(f"FAIL-CLOSED: expected aspects shape (N, M, Da), got {asp.shape}")
    N, M, Da = asp.shape
    if fit_mask is not None:
        fm = np.asarray(fit_mask, dtype=bool)
        if fm.shape != (N,):
            raise ValueError(f"FAIL-CLOSED: fit_mask shape {fm.shape} != ({N},)")
    else:
        fm = np.ones(N, dtype=bool)

    n_fit = int(fm.sum())
    if n_fit < 2:
        raise ValueError(f"FAIL-CLOSED: fit_tapered_aspect_zca requires >= 2 fit rows, got {n_fit}")
    _assert_artist_disjoint(fm, track_artist_ids, forbidden_artist_ids, label="fit_tapered_aspect_zca")

    sub = asp[fm]
    _assert_finite_np(sub, "fit_tapered_aspect_zca.sub")
    sub_n = sub / np.maximum(np.linalg.norm(sub, axis=-1, keepdims=True), 1e-6)

    mu = np.zeros((M, Da), dtype=np.float32)
    mat = np.zeros((M, Da, Da), dtype=np.float32)
    eig_store = np.zeros((M, Da), dtype=np.float32)
    pow_store = np.zeros((M, Da), dtype=np.float32)
    atyp_mean = np.zeros(M, dtype=np.float32)
    atyp_std = np.ones(M, dtype=np.float32)

    for a in range(M):
        xa = sub_n[:, a, :].astype(np.float64, copy=False)
        m_a = xa.mean(axis=0, keepdims=True)
        xc = xa - m_a
        cov = (xc.T @ xc) / float(max(1, xc.shape[0]))
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        is_cf = tcfg.cf_aspect_idx is not None and a == int(tcfg.cf_aspect_idx)
        eps_r = float(tcfg.cf_eps_ratio) if (is_cf and tcfg.cf_eps_ratio is not None) else float(tcfg.eps_ratio)
        p_tail = float(tcfg.cf_power_tail) if (is_cf and tcfg.cf_power_tail is not None) else float(tcfg.power_tail)
        eps_a = max(eps_r * float(np.mean(eigvals)), float(tcfg.min_eps))

        p_vec = compute_spectral_taper_powers(
            eigvals,
            eps=eps_a,
            power_head=float(tcfg.power_head),
            power_tail=p_tail,
            taper_frac=float(tcfg.taper_frac),
            taper_temp=float(tcfg.taper_temp),
        )
        inv_s = (eigvals + eps_a) ** (-p_vec)
        if tcfg.drop_pc1 and Da > 1:
            inv_s[0] = 0.0

        w_a = (eigvecs * inv_s[None, :]) @ eigvecs.T
        w_a = 0.5 * (w_a + w_a.T)

        # Compute fit-set log Mahalanobis atypicality stats (zero-cost side output!)
        xw_fit = xc @ w_a
        maha_sq = np.sum(xw_fit * xw_fit, axis=-1)
        log_atyp_fit = np.log(np.maximum(maha_sq, 1e-8))
        atyp_mean[a] = np.float32(np.mean(log_atyp_fit))
        atyp_std[a] = np.float32(max(float(np.std(log_atyp_fit)), 1e-4))

        mu[a] = m_a[0].astype(np.float32)
        mat[a] = w_a.astype(np.float32)
        eig_store[a] = eigvals.astype(np.float32)
        pow_store[a] = p_vec.astype(np.float32)

    fp = _tapered_fingerprint(mu, mat)
    return TaperedAspectZCAState(
        mu=mu,
        mat=mat,
        eigenvalues=eig_store,
        taper_powers=pow_store,
        atyp_mean=atyp_mean,
        atyp_std=atyp_std,
        cfg=tcfg,
        n_fit=n_fit,
        fingerprint=fp,
    )


def apply_tapered_aspect_zca(
    aspects: np.ndarray,
    state: TaperedAspectZCAState,
    *,
    return_atypicality: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Apply fitted Asymmetric Spectral-Tapered ZCA and extract pre-L2 Mahalanobis log-atypicality.

    Returns:
      - If `return_atypicality=True`: `(whitened_aspects (N, M, Da), log_atyp (N, M))` both float32.
      - Otherwise: `whitened_aspects (N, M, Da)` float32.
    """
    asp = _assert_finite_np(np.asarray(aspects, dtype=np.float32), "apply_tapered_aspect_zca.aspects")
    if asp.ndim != 3:
        raise ValueError(f"FAIL-CLOSED: expected aspects shape (N, M, Da), got {asp.shape}")
    N, M, Da = asp.shape
    mu_f = _assert_finite_np(np.asarray(state.mu, dtype=np.float32), "state.mu")
    mat_f = _assert_finite_np(np.asarray(state.mat, dtype=np.float32), "state.mat")
    if mu_f.shape != (M, Da) or mat_f.shape != (M, Da, Da):
        raise ValueError(
            f"FAIL-CLOSED: state shape mismatch mu={mu_f.shape}, mat={mat_f.shape} for aspects {(N, M, Da)}"
        )

    asp_n = asp / np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    out = np.empty_like(asp_n, dtype=np.float32)
    log_atyp = np.empty((N, M), dtype=np.float32)

    for a in range(M):
        xc = asp_n[:, a, :] - mu_f[a][None, :]
        xw = xc @ mat_f[a]
        maha_sq = np.sum(xw * xw, axis=-1)
        log_atyp[:, a] = np.log(np.maximum(maha_sq, 1e-8)).astype(np.float32)
        out[:, a, :] = xw / np.maximum(np.sqrt(np.maximum(maha_sq, 1e-12))[:, None], 1e-6)

    _assert_finite_np(out, "apply_tapered_aspect_zca.out")
    if return_atypicality:
        return out, log_atyp
    return out


class TaperedAspectZCALayer(nn.Module):
    """Static-shape XLA/CPU-clean PyTorch Asymmetric Spectral-Tapered ZCA + Mahalanobis atypicality layer."""

    def __init__(self, n_aspects: int, d_aspect: int):
        super().__init__()
        self.n_aspects = int(n_aspects)
        self.d_aspect = int(d_aspect)
        self.register_buffer("mu", torch.zeros(self.n_aspects, self.d_aspect, dtype=torch.float32))
        self.register_buffer(
            "mat",
            torch.eye(self.d_aspect, dtype=torch.float32).unsqueeze(0).expand(self.n_aspects, -1, -1).clone(),
        )
        self.register_buffer("atyp_mean", torch.zeros(self.n_aspects, dtype=torch.float32))
        self.register_buffer("atyp_std", torch.ones(self.n_aspects, dtype=torch.float32))

    @classmethod
    def from_state(cls, state: TaperedAspectZCAState) -> "TaperedAspectZCALayer":
        M, Da = state.mu.shape
        layer = cls(M, Da)
        with torch.no_grad():
            layer.mu.copy_(torch.from_numpy(np.asarray(state.mu, dtype=np.float32)))
            layer.mat.copy_(torch.from_numpy(np.asarray(state.mat, dtype=np.float32)))
            layer.atyp_mean.copy_(torch.from_numpy(np.asarray(state.atyp_mean, dtype=np.float32)))
            layer.atyp_std.copy_(torch.from_numpy(np.asarray(state.atyp_std, dtype=np.float32)))
        return layer

    def forward(self, aspects: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transform `(..., M, Da)` -> `(whitened (..., M, Da), log_atyp (..., M), z_atyp (..., M))` in FP32."""
        if (not torch.compiler.is_compiling()) and (not is_tpu_or_xla_device(aspects.device)):
            if not bool(torch.isfinite(aspects).all()):
                raise ValueError("FAIL-CLOSED: non-finite aspects passed to TaperedAspectZCALayer")
        with torch.amp.autocast(device_type=amp_device_type(aspects), enabled=False):
            x = aspects.float()
            x_n = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            xc = x_n - self.mu.to(device=x.device, dtype=torch.float32)
            xw = torch.einsum("...md,mde->...me", xc, self.mat.to(device=x.device, dtype=torch.float32))
            maha_sq = (xw * xw).sum(dim=-1)
            log_atyp = torch.log(maha_sq.clamp_min(1e-8))
            z_atyp = (log_atyp - self.atyp_mean.to(device=x.device)) / self.atyp_std.to(device=x.device).clamp_min(1e-4)
            out = xw / torch.sqrt(maha_sq.clamp_min(1e-12)).unsqueeze(-1).clamp_min(1e-6)
        return out.to(dtype=aspects.dtype), log_atyp, z_atyp


def build_item_atypicality_features(
    log_atyp: np.ndarray,
    state: TaperedAspectZCAState,
    *,
    audio_aspect_indices: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6),
    cf_aspect_idx: int = 7,
) -> dict[str, np.ndarray]:
    """Compute standardized audio atypicality, CF atypicality, and CF-minus-audio OOD gap (`+0 FLOPs`)."""
    la = _assert_finite_np(np.asarray(log_atyp, dtype=np.float32), "log_atyp")
    if la.ndim != 2:
        raise ValueError(f"FAIL-CLOSED: expected log_atyp (N, M), got {la.shape}")
    N, M = la.shape
    z_all = (la - state.atyp_mean[None, :]) / np.maximum(state.atyp_std[None, :], 1e-4)
    aud_idx = [int(i) for i in audio_aspect_indices if 0 <= int(i) < M]
    if not aud_idx:
        raise ValueError("FAIL-CLOSED: audio_aspect_indices resolved to empty set")
    z_aud = z_all[:, aud_idx].mean(axis=1).astype(np.float32)
    if 0 <= int(cf_aspect_idx) < M:
        z_cf = z_all[:, int(cf_aspect_idx)].astype(np.float32)
        delta_cf_aud = (z_cf - z_aud).astype(np.float32)
    else:
        z_cf = np.zeros(N, dtype=np.float32)
        delta_cf_aud = np.zeros(N, dtype=np.float32)
    feats = np.stack([z_aud, z_cf, delta_cf_aud], axis=1).astype(np.float32)
    return {
        "z_atyp_audio": z_aud,
        "z_atyp_cf": z_cf,
        "delta_atyp_cf_audio": delta_cf_aud,
        "features": feats,
    }


@dataclass(frozen=True)
class DualTaperBlendParams:
    """Length-adaptive fusion weights between sharp P0-1 ZCA (`p=0.50`) and Tapered ZCA (`p_tail < 0.50`).

    Sparse `light_25_40` users (`D / L ~ 8..10`) receive stronger tail-noise suppression (`w_light`),
    while `heavy_201p` users (`L ~ D`) retain sharp full-spectrum resolution (`w_heavy`).
    """

    w_light: float = 0.50
    w_heavy: float = 0.25
    len_ref: float = 40.0

    def __post_init__(self) -> None:
        for name, val in (("w_light", self.w_light), ("w_heavy", self.w_heavy), ("len_ref", self.len_ref)):
            if not math.isfinite(float(val)):
                raise ValueError(f"FAIL-CLOSED: {name} must be finite, got {val!r}")
        if not (0.0 <= self.w_light <= 1.0 and 0.0 <= self.w_heavy <= 1.0):
            raise ValueError("FAIL-CLOSED: DualTaper weights must lie in [0, 1]")
        if self.len_ref <= 0.0:
            raise ValueError("FAIL-CLOSED: len_ref must be > 0")


def apply_length_adaptive_dual_taper(
    sharp_scores: np.ndarray,
    tapered_scores: np.ndarray,
    user_lengths: np.ndarray,
    params: DualTaperBlendParams,
    *,
    preserve_sharp_scale: bool = True,
) -> np.ndarray:
    """Fuse sharp P0-1 and tapered-ZCA score matrices via length-adaptive weight `w(L)`.

    When `preserve_sharp_scale=True`, rescales the fused score per user back to `sharp_scores`'s
    natural row std so cross-user SNR calibration (`rho_b`) is strictly preserved!
    """
    s_sh = _assert_finite_np(np.asarray(sharp_scores, dtype=np.float32), "dual_taper.sharp_scores")
    s_tp = _assert_finite_np(np.asarray(tapered_scores, dtype=np.float32), "dual_taper.tapered_scores")
    ul = _assert_finite_np(np.asarray(user_lengths, dtype=np.float64), "dual_taper.user_lengths")
    if s_sh.shape != s_tp.shape or s_sh.ndim != 2 or ul.shape != (s_sh.shape[0],):
        raise ValueError(f"FAIL-CLOSED: shape mismatch in apply_length_adaptive_dual_taper: {s_sh.shape}, {s_tp.shape}, {ul.shape}")

    sh_mu = s_sh.mean(axis=1, keepdims=True)
    sh_sd = np.maximum(s_sh.std(axis=1, keepdims=True), 1e-6)
    tp_mu = s_tp.mean(axis=1, keepdims=True)
    tp_sd = np.maximum(s_tp.std(axis=1, keepdims=True), 1e-6)

    z_sh = (s_sh - sh_mu) / sh_sd
    z_tp = (s_tp - tp_mu) / tp_sd
    wl = float(params.len_ref) / (float(params.len_ref) + np.maximum(ul, 1.0))
    w_u = (float(params.w_heavy) + (float(params.w_light) - float(params.w_heavy)) * wl).astype(np.float32)
    fused_z = (1.0 - w_u[:, None]) * z_sh + w_u[:, None] * z_tp
    if preserve_sharp_scale:
        fused_sd = np.maximum(fused_z.std(axis=1, keepdims=True), 1e-6)
        return ((fused_z / fused_sd) * sh_sd).astype(np.float32)
    return fused_z.astype(np.float32)


def fit_length_adaptive_dual_taper_val(
    val_sharp: np.ndarray,
    val_tapered: np.ndarray,
    val_lengths: np.ndarray,
    val_pools: list[np.ndarray],
    val_targets: list[set[int]],
    arts: np.ndarray,
    *,
    cap: int | None = 2,
    len_ref: float = 40.0,
    w_light_grid: tuple[float, ...] = (0.0, 0.25, 0.45, 0.65),
    w_heavy_grid: tuple[float, ...] = (0.0, 0.20, 0.40),
    auc_tiebreak: float = 0.03,
) -> tuple[DualTaperBlendParams, dict[str, Any]]:
    """Tune `(w_light, w_heavy)` strictly on disjoint validation users (zero test peeking)."""
    from eigenrhythm.bench.eval_suite import fast_roc_auc
    from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
    from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics

    def _eval(sc: np.ndarray) -> tuple[float, float]:
        nds, aucs = [], []
        for ui, pool in enumerate(val_pools):
            tgts = val_targets[ui]
            if len(pool) < 5 or not tgts:
                continue
            top20 = fast_rank_subset_artist_capped(
                sc[ui], pool, arts, top_k=20, max_per_artist=cap, tiebreak_zeros=True, seed=ui
            )
            nds.append(float(extended_rank_metrics(top20, tgts)["ndcg@20"]))
            pm = np.isin(pool, np.fromiter(tgts, dtype=np.int64, count=len(tgts)))
            aucs.append(float(fast_roc_auc(sc[ui, pool], pm)))
        return (float(np.mean(nds)) if nds else 0.0), (float(np.mean(aucs)) if aucs else 0.5)

    best_p = DualTaperBlendParams(w_light=0.0, w_heavy=0.0, len_ref=len_ref)
    b_nd, b_auc = _eval(val_sharp)
    best_obj = b_nd + float(auc_tiebreak) * b_auc
    best_nd, best_auc = b_nd, b_auc

    for wl in w_light_grid:
        for wh in w_heavy_grid:
            if wl < wh - 1e-9:
                continue  # Enforce monotonic physical prior: sparse users >= heavy users in tail damping!
            p = DualTaperBlendParams(w_light=wl, w_heavy=wh, len_ref=len_ref)
            sc = apply_length_adaptive_dual_taper(val_sharp, val_tapered, val_lengths, p)
            nd, au = _eval(sc)
            obj = nd + float(auc_tiebreak) * au
            if obj > best_obj + 1e-7:
                best_obj = obj
                best_p = p
                best_nd, best_auc = nd, au

    return best_p, {
        "val_base_ndcg20": round(b_nd, 5),
        "val_base_auc": round(b_auc, 5),
        "val_best_ndcg20": round(best_nd, 5),
        "val_best_auc": round(best_auc, 5),
        "w_light": best_p.w_light,
        "w_heavy": best_p.w_heavy,
    }
