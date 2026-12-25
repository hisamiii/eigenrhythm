"""Unsupervised catalog PCA/ZCA whitening utilities (strictly zero user labels).

Fixes two critical audio representation failures identified in the Phase 6 audit:
  1. `MuQ-MuLan` anisotropy: raw embeddings sit in a narrow cone (mean pairwise cosine ~0.42,
     99.4% variance in top 64 dims). Shrunk PCA whitening restores isotropic subgenre/timbre geometry.
  2. `OMAR-RQ` loudness PC1: raw embeddings put 84-97% of variance in PC1 (r~0.96 with mix_db).
     Shrunk PCA whitening rescales PC1 to unit variance alongside all remaining acoustic axes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


@dataclass
class PCAWhitener:
    """Unsupervised shrunk PCA whitener fitted strictly on unlabeled catalog audio."""

    mean: np.ndarray        # (1, D) float64
    components: np.ndarray  # (D, K) float64
    inv_scale: np.ndarray   # (1, K) float64
    eigenvalues: np.ndarray # (K,) float64
    k: int
    lam: float
    power: float = 0.5
    drop_pc1: bool = False

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        *,
        k: int = 384,
        lam: float = 1e-3,
        power: float = 0.5,
        drop_pc1: bool = False,
        max_samples: int | None = None,
        seed: int = 7,
    ) -> "PCAWhitener":
        """Fit shrunk PCA whitening `(X - mu) @ V_k / (eig_k + lam)^power` strictly on catalog `X`."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            arr = arr.reshape(-1, arr.shape[-1])
        N, D = arr.shape
        if max_samples is not None and N > max_samples:
            rng = np.random.default_rng(seed)
            sel = rng.choice(N, size=max_samples, replace=False)
            fit_x = arr[sel]
        else:
            fit_x = arr

        mu = fit_x.mean(axis=0, keepdims=True)
        Xc = fit_x - mu
        # Thin SVD via covariance eigen-decomposition when N >> D (much faster & exact for D <= 1024)
        n_fit = fit_x.shape[0]
        if n_fit > D * 2:
            cov = (Xc.T @ Xc) / max(n_fit, 1)
            cov = 0.5 * (cov + cov.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)[::-1]
            eigvals = np.maximum(eigvals[order], 0.0)
            vt = eigvecs[:, order].T
        else:
            _, s, vt = np.linalg.svd(Xc, full_matrices=False)
            eigvals = (s ** 2) / max(n_fit, 1)

        start = 1 if (drop_pc1 and len(eigvals) > 1) else 0
        end = min(start + int(k), len(eigvals))
        V = vt[start:end].T.copy()  # (D, k_eff)
        eig_k = eigvals[start:end].copy()
        inv_scale = (eig_k + float(lam)) ** (-float(power))
        return cls(
            mean=mu,
            components=V,
            inv_scale=inv_scale[None, :],
            eigenvalues=eig_k,
            k=int(end - start),
            lam=float(lam),
            power=float(power),
            drop_pc1=bool(drop_pc1),
        )

    def transform(self, X: np.ndarray, *, l2_norm: bool = True) -> np.ndarray:
        """Project arbitrary `(..., D)` array into whitened `(..., K)` float32 space."""
        arr = np.asarray(X, dtype=np.float64)
        orig_shape = arr.shape[:-1]
        flat = arr.reshape(-1, arr.shape[-1])
        proj = ((flat - self.mean) @ self.components) * self.inv_scale
        if l2_norm:
            proj = _l2_normalize(proj, axis=1)
        return proj.reshape(*orig_shape, self.k).astype(np.float32)

    def to_dict(self) -> dict[str, np.ndarray]:
        """Serialize whitener parameters to a plain dict of NumPy arrays (safe for np.savez)."""
        return {
            "mean": np.asarray(self.mean, dtype=np.float64),
            "components": np.asarray(self.components, dtype=np.float64),
            "inv_scale": np.asarray(self.inv_scale, dtype=np.float64),
            "eigenvalues": np.asarray(self.eigenvalues, dtype=np.float64),
            "meta": np.asarray([self.k, self.lam, self.power, 1.0 if self.drop_pc1 else 0.0], dtype=np.float64),
        }

    @classmethod
    def from_dict(cls, data: dict[str, np.ndarray]) -> "PCAWhitener":
        """Reconstruct a `PCAWhitener` from `to_dict()` / `.npz` arrays."""
        meta = np.asarray(data["meta"], dtype=np.float64).ravel()
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            components=np.asarray(data["components"], dtype=np.float64),
            inv_scale=np.asarray(data["inv_scale"], dtype=np.float64),
            eigenvalues=np.asarray(data["eigenvalues"], dtype=np.float64),
            k=int(round(float(meta[0]))),
            lam=float(meta[1]),
            power=float(meta[2]),
            drop_pc1=bool(meta[3] >= 0.5),
        )

    def save(self, path: str | Path) -> None:
        """Save whitener parameters to an `.npz` file."""
        np.savez(path, **self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "PCAWhitener":
        """Load whitener parameters from an `.npz` file."""
        with np.load(path, allow_pickle=False) as d:
            return cls.from_dict({k: d[k] for k in d.files})


def zca_whiten_drop_pc1(
    X: np.ndarray,
    *,
    eps_ratio: float = 0.005,
    power: float = 0.50,
    drop_pc1: bool = True,
    max_samples: int | None = 40_000,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Unsupervised L2-norm + ZCA whitening (`drop_pc1=True`, `power=0.50`) preserving original basis & dim `D`.

    Maps anisotropic / loudness-dominated raw teacher arrays (`rand_cos` up to `0.997`) to isotropic
    unit-norm targets (`|rand_cos| < 0.05`, `pc1_var_ratio < 0.05`) in the original `D`-dim space.
    """
    arr = np.asarray(X, dtype=np.float64)
    orig_shape = arr.shape[:-1]
    D = int(arr.shape[-1])
    flat = arr.reshape(-1, D)
    flat_n = _l2_normalize(flat, axis=1)
    xc = flat_n - flat_n.mean(axis=0, keepdims=True)
    mean_eig = float(np.sum(xc * xc) / max((flat_n.shape[0] - 1) * D, 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    k_eff = min(D - (1 if drop_pc1 else 0), flat_n.shape[0] - 2)
    wh = PCAWhitener.fit(
        flat_n, k=k_eff, lam=lam, power=power, drop_pc1=drop_pc1, max_samples=max_samples, seed=seed
    )
    zca_mat = (wh.components * wh.inv_scale) @ wh.components.T  # (D, D)
    proj = (flat_n - wh.mean) @ zca_mat
    proj = _l2_normalize(proj, axis=1).reshape(*orig_shape, D).astype(np.float32)
    return proj, {"mean": wh.mean.astype(np.float32), "zca_mat": zca_mat.astype(np.float32)}


def fit_whiten_matrix(
    X: np.ndarray,
    *,
    k: int = 384,
    lam: float = 1e-3,
    power: float = 0.5,
    drop_pc1: bool = False,
    l2_norm: bool = True,
    max_samples: int | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, PCAWhitener]:
    """Convenience wrapper: fit PCAWhitener on `X` and return `(X_whitened, whitener)`."""
    w = PCAWhitener.fit(
        X, k=k, lam=lam, power=power, drop_pc1=drop_pc1, max_samples=max_samples, seed=seed
    )
    return w.transform(X, l2_norm=l2_norm), w


def whiten_with_eps_ratio(
    emb: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
    k: int = 384,
    eps_ratio: float = 0.005,
    power: float = 0.50,
    drop_pc1: bool = False,
    seed: int = 7,
) -> tuple[np.ndarray, PCAWhitener]:
    """Eigen-scaled allow-only PCA whitening (`lam = max(eps_ratio * mean_eig, 1e-7)`).

    Single source of truth for zero-leakage cone-scale-invariant PCA whitening (Audit3 P0-1 / V4 Exp 3).
    """
    eps_r = float(eps_ratio)
    if not np.isfinite(eps_r) or eps_r < 0.0:
        raise ValueError(f"eps_ratio must be finite and >= 0.0, got {eps_ratio!r}")
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"emb must be a non-empty 2D array, got shape {arr.shape}")
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (arr.shape[0],):
            raise ValueError(f"allow_mask shape {am.shape} != ({arr.shape[0]},)")
        fit_rows = arr[am]
        if fit_rows.shape[0] < 2:
            raise ValueError(f"allow_mask must keep at least 2 fit rows, got {fit_rows.shape[0]}")
    else:
        fit_rows = arr
    if not np.all(np.isfinite(fit_rows)):
        raise ValueError("Non-finite values detected in whitening fit split")

    n_fit, d = fit_rows.shape
    k_eff = min(int(k), d - (1 if drop_pc1 else 0), max(n_fit - 2, 1))
    k_eff = max(1, k_eff)
    fit_f64 = fit_rows.astype(np.float64)
    xc = fit_f64 - fit_f64.mean(axis=0, keepdims=True)
    mean_eig = float(np.sum(xc * xc) / max((n_fit - 1) * d, 1))
    lam_eff = max(eps_r * mean_eig, 1e-7)
    w = PCAWhitener.fit(
        fit_rows,
        k=k_eff,
        lam=lam_eff,
        power=float(power),
        drop_pc1=bool(drop_pc1),
        seed=int(seed),
    )
    out = w.transform(arr, l2_norm=True).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values produced by whiten_with_eps_ratio")
    return out, w


def whiten_cf_embeddings(
    cf_raw: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
    k: int | None = None,
    cf_whiten_eps_ratio: float = 0.005,
    power: float = 0.50,
    seed: int = 7,
) -> tuple[np.ndarray, PCAWhitener]:
    """Whiten inductive CF projector embeddings with dedicated `cf_whiten_eps_ratio` (V4 Exp 3)."""
    arr = np.asarray(cf_raw, dtype=np.float32)
    k_use = int(arr.shape[-1]) if k is None else int(k)
    return whiten_with_eps_ratio(
        arr,
        allow_mask=allow_mask,
        k=k_use,
        eps_ratio=float(cf_whiten_eps_ratio),
        power=float(power),
        drop_pc1=False,
        seed=int(seed),
    )


def precision_condition_number(prec: np.ndarray, *, eig_floor: float = 1e-12) -> float:
    """Return spectral condition number `lambda_max / max(lambda_min, eig_floor)` of symmetric `prec`."""
    arr = np.asarray(prec, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"prec must be a non-empty square matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("prec contains non-finite values")
    sym = 0.5 * (arr + arr.T)
    evals = np.linalg.eigvalsh(sym)
    ev_max = float(np.max(evals))
    ev_min = max(float(np.min(evals)), float(eig_floor))
    return float(ev_max / ev_min)


def apply_precision_power(
    prec: np.ndarray,
    *,
    eb_prec_power: float = 1.0,
    eig_floor: float = 1e-6,
) -> np.ndarray:
    """Raise SPD taste precision matrix `P_eb` to spectral power `eb_prec_power` with `trace(P) == D`.

    When `eb_prec_power == 0.5`, compresses condition number quadratically (`cond -> sqrt(cond)`,
    e.g. `98.5 -> 9.9`), damping mainstream popularity over-conditioning while keeping `P_eb` SPD.
    When `eb_prec_power == 1.0`, returns an exact float32 copy for bit-compatible legacy behavior.
    """
    p = float(eb_prec_power)
    ef = float(eig_floor)
    if not np.isfinite(p) or p < 0.0:
        raise ValueError(f"eb_prec_power must be finite and >= 0.0, got {eb_prec_power!r}")
    if not np.isfinite(ef) or ef <= 0.0:
        raise ValueError(f"eig_floor must be finite and > 0.0, got {eig_floor!r}")
    arr = np.asarray(prec, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"prec must be a non-empty square matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("prec contains non-finite values")

    d = int(arr.shape[0])
    if p == 1.0:
        return np.asarray(prec, dtype=np.float32).copy()
    if p == 0.0:
        return np.eye(d, dtype=np.float32)

    sym = 0.5 * (arr + arr.T)
    evals, evecs = np.linalg.eigh(sym)
    evals_p = np.power(np.maximum(evals, ef), p)
    out = (evecs * evals_p[None, :]) @ evecs.T
    out = 0.5 * (out + out.T)
    tr = float(np.trace(out))
    if not np.isfinite(tr) or tr <= 1e-12:
        raise ValueError("apply_precision_power produced degenerate trace")
    out *= float(d) / tr
    return out.astype(np.float32)


def rank_quantile_bounded(X: np.ndarray) -> np.ndarray:
    """Transform each feature column via empirical rank-quantile -> inverse-normal -> tanh(z / 2).

    Maps every column smoothly into (-1, 1) with zero heavy-tail outliers, strictly unsupervised
    over the catalog.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    else:
        squeeze = False
    N, D = arr.shape
    out = np.zeros((N, D), dtype=np.float32)
    if N <= 1:
        return out[:, 0] if squeeze else out

    # Approximate inverse normal CDF (Beasley-Springer-Moro / Acklam rational approximation)
    # Using scipy.special.ndtri if available, else fast erfcinv fallback via torch.erfinv
    import torch

    for d in range(D):
        col = np.nan_to_num(arr[:, d], nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(col) < 1e-12:
            out[:, d] = 0.0
            continue
        order = np.argsort(col, kind="mergesort")
        s_col = col[order]
        # Average rank for ties (RET-09): identical values receive identical quantiles regardless of row index
        avg_pos = np.empty(N, dtype=np.float64)
        breaks = np.flatnonzero(s_col[1:] != s_col[:-1]) + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [N]))
        for s_i, e_i in zip(starts, ends):
            avg_pos[s_i:e_i] = 0.5 * float(s_i + e_i - 1)
        ranks = np.empty(N, dtype=np.float64)
        ranks[order] = (avg_pos + 0.5) / float(N)
        # Uniform (0, 1) -> standard normal -> tanh(z / 2) in (-1, 1)
        u_clip = np.clip(2.0 * ranks - 1.0, -0.999999, 0.999999)
        z = np.sqrt(2.0) * torch.erfinv(torch.from_numpy(u_clip)).numpy()
        out[:, d] = np.tanh(z / 2.0).astype(np.float32)
    return out[:, 0] if squeeze else out
