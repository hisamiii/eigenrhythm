"""Single-source-of-truth unsupervised audio-only P0-1 ZCA aspect whitening helpers."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def fit_aspect_p01_zca(
    aspects: np.ndarray,
    *,
    eps_ratio: float = 0.02,
    fit_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-aspect unsupervised audio-only P0-1 ZCA `(mu, W_zca)` (single source of truth).

    Strictly fits on `fit_indices` when provided (zero val/test leakage). Returns:
      - `mu`: `(M, Da)` float32 mean per aspect
      - `mat`: `(M, Da, Da)` float32 symmetric ZCA matrix `V @ diag(1 / sqrt(eig + lam)) @ V^T`
    """
    asp = np.asarray(aspects, dtype=np.float32)
    if asp.ndim != 3:
        raise ValueError(f"Expected aspects shape (N, M, Da), got {asp.shape}")
    sub = asp[fit_indices] if fit_indices is not None else asp
    sub = sub / np.maximum(np.linalg.norm(sub, axis=-1, keepdims=True), 1e-6)
    if not np.all(np.isfinite(sub)):
        raise ValueError(
            "FAIL-CLOSED: fit_aspect_p01_zca fit rows contain NaN/Inf; refusing to fit whitening "
            "statistics on non-finite data (nan/inf must fail closed, never silently poison mu/mat)."
        )
    _, M, Da = sub.shape
    mu = np.zeros((M, Da), dtype=np.float32)
    mat = np.zeros((M, Da, Da), dtype=np.float32)
    for a in range(M):
        xa = sub[:, a, :].astype(np.float64, copy=False)
        m_a = xa.mean(axis=0, keepdims=True)
        xc = xa - m_a
        cov = (xc.T @ xc) / float(max(1, xc.shape[0]))
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        lam = max(float(eps_ratio) * float(np.mean(eigvals)), 1e-7)
        inv_s = 1.0 / np.sqrt(eigvals + lam)
        w_a = (eigvecs * inv_s[None, :]) @ eigvecs.T
        mu[a] = m_a[0].astype(np.float32)
        mat[a] = w_a.astype(np.float32)
    return mu, mat


def apply_aspect_p01_zca(aspects: np.ndarray, mu: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Apply per-aspect P0-1 ZCA `(mu, W_zca)` followed by L2-normalization in FP32."""
    asp = np.asarray(aspects, dtype=np.float32)
    if asp.ndim != 3:
        raise ValueError(f"Expected aspects shape (N, M, Da), got {asp.shape}")
    mu_f = np.asarray(mu, dtype=np.float32)
    mat_f = np.asarray(mat, dtype=np.float32)
    M, Da = int(asp.shape[1]), int(asp.shape[2])
    if mu_f.shape != (M, Da):
        raise ValueError(f"Expected zca mu shape {(M, Da)}, got {mu_f.shape}")
    if mat_f.shape != (M, Da, Da):
        raise ValueError(f"Expected zca mat shape {(M, Da, Da)}, got {mat_f.shape}")
    if not (np.all(np.isfinite(mu_f)) and np.all(np.isfinite(mat_f))):
        raise ValueError("aspect ZCA mu / mat contains non-finite values")
    asp_n = asp / np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    out = np.empty_like(asp_n, dtype=np.float32)
    for a in range(M):
        xc = asp_n[:, a, :] - mu_f[a][None, :]
        xw = xc @ mat_f[a]
        out[:, a, :] = xw / np.maximum(np.linalg.norm(xw, axis=-1, keepdims=True), 1e-6)
    return out


def zca_transform_fingerprint(mu: Any, mat: Any) -> str:
    """SHA-256 fingerprint of a P0-1 ZCA `(mu, mat)` transform (single source of truth).

    Both arrays are canonicalized to C-contiguous float32 before hashing, so the same
    transform yields the same fingerprint regardless of input dtype, byte order, or
    memory layout (torch tensors, float64 numpy, non-contiguous views all agree when
    their float32 values agree). Shape mismatches and non-finite values fail closed.

    Used to verify transform identity across artifact boundaries (e.g. the ZCA baked
    into an eval bundle npz vs the ZCA baked into a live encoder at bank refresh):
    comparing fingerprints catches two DIFFERENT whitened spaces that a raw-vs-whitened
    mode check cannot see.
    """
    mu_f = np.ascontiguousarray(np.asarray(mu, dtype=np.float32))
    mat_f = np.ascontiguousarray(np.asarray(mat, dtype=np.float32))
    if mu_f.ndim != 2 or mat_f.ndim != 3:
        raise ValueError(
            f"FAIL-CLOSED: zca fingerprint expects mu (M, Da) and mat (M, Da, Da), "
            f"got mu.shape={mu_f.shape} mat.shape={mat_f.shape}"
        )
    if mat_f.shape != (mu_f.shape[0], mu_f.shape[1], mu_f.shape[1]):
        raise ValueError(
            f"FAIL-CLOSED: zca fingerprint mat shape {mat_f.shape} != expected "
            f"{(mu_f.shape[0], mu_f.shape[1], mu_f.shape[1])} for mu shape {mu_f.shape}"
        )
    if not (bool(np.all(np.isfinite(mu_f))) and bool(np.all(np.isfinite(mat_f)))):
        raise ValueError("FAIL-CLOSED: zca fingerprint mu / mat contains non-finite values")
    h = hashlib.sha256()
    h.update(b"eigenrhythm/encoder_v3/p01-zca-transform/v1")
    for arr in (mu_f, mat_f):
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def normalize_zca_fingerprint(value: Any, *, label: str = "zca transform fingerprint") -> str:
    """Validate a stored ZCA transform fingerprint (64 hex chars); fail closed on malformed."""
    s = str(value).strip().lower()
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(
            f"FAIL-CLOSED: {label} must be exactly 64 hexadecimal characters, got {value!r}"
        )
    return s
