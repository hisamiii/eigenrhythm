"""Automated ML signal-health diagnostics & regression guardrails.

Detects the exact silent representation, noise-SNR, and auxiliary-head pathologies uncovered in
the Phase 6c & Phase 6d signal-math audits so they can never regress:

  1. `check_embedding_health`:
     - Finite values & non-degenerate vector norms
     - PC1 explained variance ratio (`<= 0.25` after whitening; raw OMAR-RQ fails at ~0.845!)
     - Loudness confound correlation `max(|r(PC1..3, raw_loudness)|) <= 0.50`
     - Mean random-pair cosine anisotropy (`<= 0.25`; raw MuQ-MuLan fails at ~0.42!)
  2. `check_noise_snr`:
     - Verifies injected Gaussian noise std relative to signal per-coordinate std (`<= 0.25`).
  3. `check_auxiliary_bounds`:
     - Verifies extreme `|z| = 4` inputs stay finite & bounded (`<= max_abs`), sweet-spot
       heads have non-positive 2nd derivative around their peak (`d^2/dz^2 <= 0`), and no
       convex U-shape outlier explosion (`0.5*(f(+z) + f(-z)) > f(0)`) occurs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch


def _to_numpy_2d(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().float().numpy()
    else:
        arr = np.asarray(x, dtype=np.float64)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim > 2:
        return arr.reshape(-1, arr.shape[-1])
    return arr


def _pearson_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) < 3 or len(a) != len(b):
        return 0.0
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return 0.0
    aa = a[m] - a[m].mean()
    bb = b[m] - b[m].mean()
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-12:
        return 0.0
    return float(abs(np.dot(aa, bb) / denom))


def check_embedding_health(
    emb: np.ndarray | torch.Tensor,
    raw_loudness: np.ndarray | torch.Tensor | None = None,
    *,
    max_pc1_var: float = 0.25,
    max_loudness_corr: float = 0.50,
    max_anisotropy: float = 0.25,
    min_median_norm: float = 1e-3,
    max_samples: int = 4096,
    n_pairs: int = 4096,
    seed: int = 7,
    raise_on_fail: bool = False,
) -> dict:
    """Audit an embedding matrix `(N, D)` for cone anisotropy, loudness PC1 dominance, and degeneracies.

    Returns a diagnostic report dict containing `ok: bool`, `failures: list[str]`, and exact
    measured quantities (`pc1_var_ratio`, `max_loudness_pc_corr`, `mean_pair_cosine`,
    `all_finite`, `min_norm`, `median_norm`).
    """
    X = _to_numpy_2d(emb)
    N, D = X.shape
    failures: list[str] = []

    all_finite = bool(np.isfinite(X).all())
    if not all_finite:
        failures.append("embedding contains NaN or Inf values")
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        X_clean = X

    norms = np.linalg.norm(X_clean, axis=1)
    min_norm = float(norms.min()) if N > 0 else 0.0
    median_norm = float(np.median(norms)) if N > 0 else 0.0
    mean_norm = float(norms.mean()) if N > 0 else 0.0
    if N < 4 or D < 2:
        failures.append(f"degenerate embedding shape ({N}, {D})")
    if median_norm < min_median_norm:
        failures.append(f"degenerate median norm {median_norm:.3e} < {min_median_norm:.3e}")

    rng = np.random.default_rng(seed)
    if N > max_samples:
        sel = rng.choice(N, size=max_samples, replace=False)
        Xs = X_clean[sel]
        loud_s = (
            _to_numpy_2d(raw_loudness).ravel()[sel]
            if raw_loudness is not None
            else None
        )
    else:
        Xs = X_clean
        loud_s = _to_numpy_2d(raw_loudness).ravel() if raw_loudness is not None else None

    # 1. PCA explained variance ratio of PC1 and top-3 PC projections
    Xc = Xs - Xs.mean(axis=0, keepdims=True)
    n_fit = Xs.shape[0]
    if n_fit > D * 2:
        cov = (Xc.T @ Xc) / max(n_fit, 1)
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        top_vecs = eigvecs[:, order[: min(3, D)]]
    else:
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        eigvals = (s ** 2) / max(n_fit, 1)
        top_vecs = vt[: min(3, len(vt))].T

    tot_var = float(eigvals.sum())
    pc1_var_ratio = float(eigvals[0] / max(tot_var, 1e-12)) if len(eigvals) > 0 and tot_var > 0 else 1.0
    if pc1_var_ratio > max_pc1_var:
        failures.append(f"PC1 explained variance {pc1_var_ratio:.4f} > {max_pc1_var:.4f}")

    # 2. Loudness confound correlation across PC1..PC3
    pc_loud_corrs: list[float] = []
    max_loudness_pc_corr = 0.0
    if loud_s is not None and len(loud_s) == n_fit and top_vecs.shape[1] > 0:
        scores = Xc @ top_vecs  # (n_fit, <=3)
        for j in range(scores.shape[1]):
            pc_loud_corrs.append(_pearson_abs(scores[:, j], loud_s))
        max_loudness_pc_corr = max(pc_loud_corrs) if pc_loud_corrs else 0.0
        if max_loudness_pc_corr > max_loudness_corr:
            failures.append(
                f"max |r(PC1..3, raw_loudness)| = {max_loudness_pc_corr:.4f} > {max_loudness_corr:.4f}"
            )

    # 3. Mean random-pair cosine anisotropy
    unit_s = Xs / np.maximum(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-8)
    if n_fit >= 2:
        idx_a = rng.integers(0, n_fit, size=n_pairs)
        idx_b = rng.integers(0, n_fit, size=n_pairs)
        diff = idx_a != idx_b
        if diff.any():
            pair_cos = np.sum(unit_s[idx_a[diff]] * unit_s[idx_b[diff]], axis=1)
            mean_pair_cosine = float(pair_cos.mean())
        else:
            mean_pair_cosine = 0.0
    else:
        mean_pair_cosine = 0.0
    if abs(mean_pair_cosine) > max_anisotropy:
        failures.append(f"mean random-pair cosine anisotropy {mean_pair_cosine:.4f} > {max_anisotropy:.4f}")

    report = {
        "ok": len(failures) == 0,
        "failures": failures,
        "n_samples": int(N),
        "dim": int(D),
        "all_finite": all_finite,
        "min_norm": min_norm,
        "median_norm": median_norm,
        "mean_norm": mean_norm,
        "pc1_var_ratio": pc1_var_ratio,
        "pc_loudness_corrs": pc_loud_corrs,
        "max_loudness_pc_corr": max_loudness_pc_corr,
        "mean_pair_cosine": mean_pair_cosine,
    }
    if raise_on_fail and not report["ok"]:
        raise AssertionError("embedding health check failed: " + "; ".join(failures))
    return report


def check_noise_snr(
    x: np.ndarray | torch.Tensor,
    noise_std: float,
    max_ratio: float = 0.25,
    *,
    raise_on_fail: bool = False,
) -> dict:
    """Verify additive Gaussian jitter `noise_std` is strictly bounded relative to `x.std()`."""
    arr = x.detach().cpu().float().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)
    arr = np.asarray(arr, dtype=np.float64)
    failures: list[str] = []
    if not np.isfinite(arr).all():
        failures.append("signal x contains NaN or Inf values")
    sig_std = float(np.std(arr))
    if sig_std <= 1e-12:
        ratio = float("inf") if noise_std > 0 else 0.0
        failures.append(f"degenerate signal std {sig_std:.3e}")
    else:
        ratio = float(noise_std) / sig_std
        if ratio > max_ratio:
            failures.append(
                f"noise/signal std ratio {ratio:.4f} (noise_std={noise_std:.4g}, signal_std={sig_std:.4g}) > {max_ratio:.4f}"
            )
    report = {
        "ok": len(failures) == 0,
        "failures": failures,
        "signal_std": sig_std,
        "noise_std": float(noise_std),
        "snr_ratio": ratio,
        "max_ratio": float(max_ratio),
    }
    if raise_on_fail and not report["ok"]:
        raise AssertionError("noise SNR check failed: " + "; ".join(failures))
    return report


def check_auxiliary_bounds(
    fn: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    *,
    z_extreme: float = 4.0,
    max_abs: float = 1.5,
    require_concave: bool = True,
    curvature_tol: float = 1e-3,
    seed: int = 7,
    raise_on_fail: bool = False,
) -> dict:
    """Audit an auxiliary head `fn: (B, dim) -> (B,)` for outlier boundedness & sweet-spot concavity.

    Checks:
      1. Finite outputs across zero, standard-normal, axis-aligned `±z_extreme`, and corner `±z_extreme` inputs.
      2. Bounded magnitude: `max(|fn(z)|) <= max_abs` even at `|z| = z_extreme`.
      3. Sweet-spot concavity (`require_concave=True`):
         - Non-positive 2nd derivative `d^2 f / dz_i^2 <= curvature_tol` at the 1D sweet-spot peak
           along every axis `i` (verifies genuine concave peak, not convex U-shape).
         - Zero U-shape outlier explosion: for every axis `i`, `0.5 * (f(+z_ext e_i) + f(-z_ext e_i)) <= f(0) + tol`
           or at most bounded by the peak value `f(z_peak) + tol`, and `f(±z_ext e_i) <= f(z_peak) + tol`.
    """
    dim = int(dim)
    z_ext = float(z_extreme)
    failures: list[str] = []

    gen = torch.Generator(device="cpu").manual_seed(seed)
    eye = torch.eye(dim, dtype=torch.float32)
    probes = [
        torch.zeros((1, dim), dtype=torch.float32),
        torch.randn((64, dim), generator=gen, dtype=torch.float32),
        eye * z_ext,
        -eye * z_ext,
        torch.full((1, dim), z_ext, dtype=torch.float32),
        torch.full((1, dim), -z_ext, dtype=torch.float32),
        torch.sign(torch.randn((16, dim), generator=gen, dtype=torch.float32)) * z_ext,
    ]
    z_all = torch.cat(probes, dim=0)

    with torch.no_grad():
        y_all = fn(z_all).reshape(-1).float()

    all_finite = bool(torch.isfinite(y_all).all().item())
    if not all_finite:
        failures.append("auxiliary head produced NaN or Inf values")
        max_abs_val = float("inf")
    else:
        max_abs_val = float(y_all.abs().max().item())
        if max_abs_val > max_abs:
            failures.append(f"max |fn(z)| = {max_abs_val:.4f} > max_abs {max_abs:.4f} at |z|={z_ext}")

    max_peak_d2 = float("-inf")
    max_extreme_excess = float("-inf")
    if require_concave and all_finite:
        grid = torch.linspace(-2.0, 2.0, 41, dtype=torch.float32)
        h = 0.05
        with torch.no_grad():
            for d in range(dim):
                # 1D slice along axis d to locate sweet-spot maximum
                zg = torch.zeros((len(grid), dim), dtype=torch.float32)
                zg[:, d] = grid
                yg = fn(zg).reshape(-1).float()
                best_i = int(torch.argmax(yg).item())
                z_star = float(grid[best_i].item())
                f_peak = float(yg[best_i].item())

                # Central 2nd finite difference at the peak (interior if boundary was hit)
                z_eval = max(-1.5, min(1.5, z_star))
                zp = torch.zeros((3, dim), dtype=torch.float32)
                zp[0, d] = z_eval - h
                zp[1, d] = z_eval
                zp[2, d] = z_eval + h
                yp = fn(zp).reshape(-1).float()
                d2 = float((yp[0] - 2.0 * yp[1] + yp[2]).item() / (h * h))
                if d2 > max_peak_d2:
                    max_peak_d2 = d2

                # Extreme tails must NEVER exceed the sweet-spot peak (catches convex U-shapes like z^2 - 1)
                ze = torch.zeros((2, dim), dtype=torch.float32)
                ze[0, d] = z_ext
                ze[1, d] = -z_ext
                ye = fn(ze).reshape(-1).float()
                # Both extreme tails simultaneously rising above f(0) is a textbook convex U-shape
                f0 = float(yg[20].item())
                u_excess = float(min(ye[0].item(), ye[1].item()) - f0)
                tail_excess = float(max(ye[0].item(), ye[1].item()) - f_peak)
                excess = max(u_excess, tail_excess)
                if excess > max_extreme_excess:
                    max_extreme_excess = excess

        if max_peak_d2 > curvature_tol:
            failures.append(f"non-concave peak curvature d^2f/dz^2 = {max_peak_d2:.4f} > {curvature_tol:.4f}")
        if max_extreme_excess > curvature_tol:
            failures.append(
                f"extreme tail exceeds sweet-spot peak / U-shape detected (excess={max_extreme_excess:.4f})"
            )

    report = {
        "ok": len(failures) == 0,
        "failures": failures,
        "dim": dim,
        "z_extreme": z_ext,
        "all_finite": all_finite,
        "max_abs_val": max_abs_val,
        "max_peak_d2": max_peak_d2 if max_peak_d2 != float("-inf") else 0.0,
        "max_extreme_excess": max_extreme_excess if max_extreme_excess != float("-inf") else 0.0,
    }
    if raise_on_fail and not report["ok"]:
        raise AssertionError("auxiliary bounds check failed: " + "; ".join(failures))
    return report
