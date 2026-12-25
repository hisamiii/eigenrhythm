"""DualGCN Topology-Smoothed 3-Hop PPR Inductive Audio-to-CF Distillation (arXiv:2610.19578).

Productionizes #873 (docs/V5_FRONTIER_RESEARCH_R2.md, Exp 9) with strict zero-leakage
`allow_only` enforcement across every stage of the pipeline:
  1. Strict artist-disjoint `allow_mask` resolution (fail-closed on any artist split or
     non-integer ID; disallowed tracks and artists are stripped BEFORE forming `X_cf`,
     `EASE^R`, 3-hop `PPR`, audio kNN `S_aud`, `DualGCN` matrix, or spectral SVD).
  2. Topology-smoothed 3-hop PPR teacher:
       S1 = D^{-1/2} topk(max(B_EASE, 0)) D^{-1/2}
       PPR = w1 * S1 + w2 * S1^2 + w3 * S1^3  (zero diagonal at each hop)
       S_aud = D_a^{-1/2} topk(max(cos_aud - I, 0)) D_a^{-1/2}
       M_dual = cf_weight * PPR + audio_prior_beta * S_aud + cross_diff_gamma * (PPR @ S_aud)
     Factorized symmetrically into `k`-dim unit-norm spectral targets strictly over `allow_mask`.
  3. Inductive audio-to-CF distillation heads:
       - `DualGCNRidgeHead`: exact Cholesky Ridge + optional `allow_only` PCA whitening +
         optional `DiffCold` train-bank-only warm retrieval anchor.
       - `DualGCNMLPHead` / `DualGCNMLPNet`: static-shape XLA-compatible residual MLP trained
         with magnitude-agnostic cosine + MSE distillation strictly on `allow_mask`.
  4. Strict 5-fold artist-disjoint CV helper supporting both:
       - `strict_fold_graph=True` (zero graph/SVD/projector leakage per fold, with train-only
         orthogonal Procrustes alignment onto fold 0 for unified OOF evaluation), and
       - `strict_fold_graph=False` (shared train-user graph parity mode for #873 Probe C).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import cho_factor, cho_solve, orthogonal_procrustes
from scipy.sparse import csr_matrix, diags
from torch import nn

from eigenrhythm.bench.id_validation import validate_integer_ids
from eigenrhythm.model.whitening import PCAWhitener


# ---------------------------------------------------------------------------
# Internal Numerics & Validation Helpers
# ---------------------------------------------------------------------------


def _assert_finite_np(arr: np.ndarray, label: str) -> None:
    if not bool(np.all(np.isfinite(arr))):
        n_bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"FAIL-CLOSED: {label} contains {n_bad} non-finite (NaN/Inf) value(s)")


def _safe_l2_norm_np(x: np.ndarray, *, axis: int = -1, eps: float = 1e-8, label: str = "array") -> np.ndarray:
    """L2-normalize float32 array; fails closed on NaN/Inf and maps zero-norm rows to exact 0.0."""
    arr = np.asarray(x, dtype=np.float32)
    _assert_finite_np(arr, label)
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    safe_denom = np.where(norms > eps, norms, 1.0).astype(np.float32)
    out = np.where(norms > eps, arr / safe_denom, np.zeros_like(arr, dtype=np.float32))
    return out.astype(np.float32, copy=False)


def _safe_l2_norm_torch(x: torch.Tensor, *, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Static-shape XLA-safe FP32 L2-normalize preserving zero-norm rows as 0.0 (no NaN)."""
    xf = x.float()
    norms = xf.norm(dim=dim, keepdim=True)
    finite = torch.isfinite(xf).all(dim=dim, keepdim=True)
    normed = torch.where(norms > eps, xf / norms.clamp_min(eps), torch.zeros_like(xf))
    out = torch.where(finite, normed, xf)
    return out.to(dtype=x.dtype)


def _fit_allow_only_whitener(
    emb: np.ndarray,
    *,
    allow_mask: np.ndarray,
    k: int,
    eps_ratio: float = 0.02,
    power: float = 0.50,
    seed: int = 7,
) -> PCAWhitener:
    """Fit `PCAWhitener` strictly on `emb[allow_mask]` without ever reading `emb[~allow_mask]`."""
    am = np.asarray(allow_mask, dtype=bool).reshape(-1)
    fit_rows = np.asarray(emb[am], dtype=np.float32)
    _assert_finite_np(fit_rows, "dualgcn whitener fit_rows")
    n_fit, d = fit_rows.shape
    if n_fit < 3:
        raise ValueError(f"FAIL-CLOSED: need >= 3 allowed rows to fit whitener, got {n_fit}")
    fit64 = fit_rows.astype(np.float64)
    xc = fit64 - fit64.mean(axis=0, keepdims=True)
    mean_eig = float(np.sum(xc * xc) / max((n_fit - 1) * d, 1))
    lam_eff = max(float(eps_ratio) * mean_eig, 1e-9)
    k_eff = max(1, min(int(k), d, n_fit - 2))
    return PCAWhitener.fit(
        fit_rows,
        k=k_eff,
        lam=lam_eff,
        power=float(power),
        drop_pc1=False,
        seed=int(seed),
    )


def _transform_safe_whitener(whitener: PCAWhitener, emb: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """Apply fitted `PCAWhitener` cleanly while preserving zero-norm inputs as exact 0.0 rows."""
    arr = np.asarray(emb, dtype=np.float32)
    _assert_finite_np(arr, "dualgcn whitener transform input")
    row_norms = np.linalg.norm(arr, axis=-1)
    zero_rows = row_norms <= eps
    out = whitener.transform(arr, l2_norm=False).astype(np.float32)
    out = _safe_l2_norm_np(out, axis=-1, eps=eps, label="dualgcn whitened output")
    if bool(np.any(zero_rows)):
        out[zero_rows] = 0.0
    return out


# ---------------------------------------------------------------------------
# Strict Artist-Disjoint `allow_only` Enforcement
# ---------------------------------------------------------------------------


def resolve_strict_artist_disjoint_allow_mask(
    n_items: int,
    track_artist_id: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
    exclude_track_ids: Sequence[int] | set[int] | np.ndarray | None = None,
    exclude_artist_ids: Sequence[int] | set[int] | np.ndarray | None = None,
    expand_excluded_track_siblings: bool = True,
    min_allowed: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve and verify a strictly artist-disjoint boolean `allow_mask` of shape `(n_items,)`.

    Enforces:
      - `track_artist_id`, `exclude_track_ids`, and `exclude_artist_ids` are validated via
        `validate_integer_ids` (no floats, bools, strings, or out-of-range IDs).
      - If `allow_mask` is passed, it MUST NOT split any artist across allowed and disallowed rows
        (fails closed with `ValueError("FAIL-CLOSED: ...")` on any split artist!).
      - If `exclude_track_ids` is passed with `expand_excluded_track_siblings=True` (default), all
        tracks belonging to any excluded track's artist are also excluded so artist-disjointness holds.
      - Final runtime assertion verifies `allowed_artists` and `excluded_artists` are strictly disjoint.

    Returns `(resolved_allow_mask, allowed_artist_ids, excluded_artist_ids)`.
    """
    n = int(n_items)
    if n < min_allowed:
        raise ValueError(f"FAIL-CLOSED: n_items={n} < min_allowed={min_allowed}")
    arts = validate_integer_ids(track_artist_id, label="dualgcn track_artist_id")
    if arts.shape != (n,):
        raise ValueError(f"FAIL-CLOSED: track_artist_id shape {arts.shape} != ({n},)")

    if allow_mask is not None:
        am_raw = np.asarray(allow_mask)
        if am_raw.dtype != np.bool_ or am_raw.shape != (n,):
            raise ValueError(
                f"FAIL-CLOSED: allow_mask must be 1-D bool array of shape ({n},), "
                f"got shape={am_raw.shape} dtype={am_raw.dtype}"
            )
        mask = am_raw.copy()
        # Verify caller's allow_mask itself does not split any artist across train/test!
        if bool(np.any(mask)) and bool(np.any(~mask)):
            a_in = set(np.unique(arts[mask]).tolist())
            a_out = set(np.unique(arts[~mask]).tolist())
            overlap = a_in & a_out
            if overlap:
                sample_ov = sorted(overlap)[:5]
                raise ValueError(
                    f"FAIL-CLOSED: allow_mask splits {len(overlap)} artist(s) across allowed and "
                    f"excluded tracks (sample artist_ids={sample_ov}); strict artist-disjointness violated."
                )
    else:
        mask = np.ones((n,), dtype=bool)

    if exclude_track_ids is not None:
        ex_t = validate_integer_ids(exclude_track_ids, label="dualgcn exclude_track_ids", n_items=n)
        if ex_t.size > 0:
            mask[ex_t] = False
            if expand_excluded_track_siblings:
                sib_arts = np.unique(arts[ex_t])
                mask[np.isin(arts, sib_arts)] = False

    if exclude_artist_ids is not None:
        ex_a = validate_integer_ids(exclude_artist_ids, label="dualgcn exclude_artist_ids")
        if ex_a.size > 0:
            mask[np.isin(arts, ex_a)] = False

    n_allow = int(mask.sum())
    if n_allow < int(min_allowed):
        raise ValueError(
            f"FAIL-CLOSED: resolved allow_mask has only {n_allow} allowed tracks (< min_allowed={min_allowed})"
        )

    allowed_artists = np.unique(arts[mask])
    excluded_artists = np.unique(arts[~mask]) if bool(np.any(~mask)) else np.zeros((0,), dtype=np.int64)
    if excluded_artists.size > 0 and not set(allowed_artists.tolist()).isdisjoint(set(excluded_artists.tolist())):
        raise ValueError("FAIL-CLOSED: artist overlap detected between allowed and excluded partitions")
    return mask, allowed_artists, excluded_artists


def make_artist_disjoint_folds(
    track_artist_id: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 7,
) -> np.ndarray:
    """Assign every track to a fold in `[0, n_folds)` with strict artist-disjointness."""
    k = int(n_folds)
    if k < 2:
        raise ValueError(f"FAIL-CLOSED: n_folds must be >= 2, got {k}")
    arts = validate_integer_ids(track_artist_id, label="fold track_artist_id")
    uniq_a = np.unique(arts)
    if uniq_a.size < k:
        raise ValueError(f"FAIL-CLOSED: only {uniq_a.size} unique artists for n_folds={k}")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(uniq_a)
    art_to_fold = {int(a): int(i % k) for i, a in enumerate(perm)}
    tfold = np.fromiter((art_to_fold[int(a)] for a in arts), dtype=np.int64, count=arts.size)
    # Runtime disjointness assertion across every fold
    for f in range(k):
        a_te = set(np.unique(arts[tfold == f]).tolist())
        a_tr = set(np.unique(arts[tfold != f]).tolist())
        assert a_te.isdisjoint(a_tr), f"FAIL-CLOSED: fold {f} leaked artist across train/test!"
    return tfold


# ---------------------------------------------------------------------------
# Configs & Result Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualGCNPPRConfig:
    """Configuration for DualGCN topology-smoothed 3-hop PPR spectral target construction."""

    ease_l2: float = 500.0
    s1_top_k: int = 80
    ppr_weights: tuple[float, float, float] = (0.55, 0.30, 0.15)
    audio_knn_k: int = 40
    cf_weight: float = 0.70
    audio_prior_beta: float = 0.30
    cross_diff_gamma: float = 0.25
    svd_dim: int = 128
    svd_oversample: int = 24
    svd_power_iters: int = 2
    zero_same_artist_cf: bool = True
    min_user_nnz: int = 2
    max_user_nnz: int = 1500
    user_norm: bool = False
    cholesky_block: int = 1024
    audio_knn_chunk: int = 1024
    s2_prune_k: int | None = None
    seed: int = 7

    def __post_init__(self) -> None:
        if not math.isfinite(self.ease_l2) or self.ease_l2 <= 0.0:
            raise ValueError(f"ease_l2 must be finite and > 0, got {self.ease_l2}")
        if self.s1_top_k < 1 or self.audio_knn_k < 1 or self.svd_dim < 1:
            raise ValueError("s1_top_k, audio_knn_k, and svd_dim must be >= 1")
        if len(self.ppr_weights) != 3 or any((not math.isfinite(w)) or w < 0.0 for w in self.ppr_weights):
            raise ValueError(f"ppr_weights must be 3 non-negative finite floats, got {self.ppr_weights}")
        if sum(self.ppr_weights) <= 0.0:
            raise ValueError("ppr_weights sum must be > 0")
        for name, val in (
            ("cf_weight", self.cf_weight),
            ("audio_prior_beta", self.audio_prior_beta),
            ("cross_diff_gamma", self.cross_diff_gamma),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val}")


@dataclass(frozen=True)
class DualGCNHeadConfig:
    """Configuration for inductive audio-to-CF distillation head (`ridge` or `mlp`)."""

    kind: str = "ridge"  # "ridge" or "mlp"
    ridge_alpha: float = 25.0
    mlp_hidden_dim: int = 512
    mlp_dropout: float = 0.20
    mlp_epochs: int = 15
    mlp_batch_size: int = 256
    mlp_lr: float = 1e-3
    mlp_skip_lr: float = 1e-4
    mlp_weight_decay: float = 5e-2
    mlp_mse_weight: float = 0.25
    whiten_out: bool = True
    whiten_eps_ratio: float = 0.02
    whiten_power: float = 0.50
    warm_anchor_k: int = 16
    warm_anchor_lambda: float = 0.0
    warm_anchor_temp: float = 0.10
    seed: int = 7

    def __post_init__(self) -> None:
        if self.kind not in ("ridge", "mlp"):
            raise ValueError(f"kind must be 'ridge' or 'mlp', got {self.kind!r}")
        if not math.isfinite(self.ridge_alpha) or self.ridge_alpha <= 0.0:
            raise ValueError(f"ridge_alpha must be finite and > 0, got {self.ridge_alpha}")
        if not math.isfinite(self.warm_anchor_lambda) or self.warm_anchor_lambda < 0.0:
            raise ValueError(f"warm_anchor_lambda must be >= 0, got {self.warm_anchor_lambda}")
        if not math.isfinite(self.warm_anchor_temp) or self.warm_anchor_temp <= 0.0:
            raise ValueError(f"warm_anchor_temp must be > 0, got {self.warm_anchor_temp}")


@dataclass
class DualGCNTargetResult:
    """Strict zero-leakage spectral target matrix & provenance."""

    svd_target: np.ndarray        # (N, k_eff) float32; exact 0.0 outside allow_mask
    target_mask: np.ndarray       # (N,) bool; active allowed rows with non-zero graph support
    allow_mask: np.ndarray        # (N,) bool; strict artist-disjoint allowed catalog rows
    allowed_artist_ids: np.ndarray
    excluded_artist_ids: np.ndarray
    mode: str
    stats: dict[str, Any]


@dataclass
class DualGCNFoldResult:
    """Outputs from strict 5-fold artist-disjoint DualGCN distillation."""

    z_oof_raw: np.ndarray         # (N, k) float32 unwhitened OOF predictions
    z_oof_whitened: np.ndarray    # (N, k) float32 whitened OOF predictions (fit strictly on allow)
    fold_ids: np.ndarray          # (N,) int64 artist-disjoint fold assignment
    mean_cos_5fold: float | None  # Cosine alignment against held-out target when shared reference provided
    r2_5fold: float | None        # R^2 against held-out target when shared reference provided
    per_fold_stats: list[dict[str, Any]]
    strict_fold_graph: bool
    mode: str
    head_kind: str


# ---------------------------------------------------------------------------
# Sparse Graph Builders (Strictly Compact Over `allow_idx`)
# ---------------------------------------------------------------------------


def _top_k_csr_dense(mat: np.ndarray, k: int, *, threshold: float = 1e-6) -> csr_matrix:
    """Extract top-`k` strictly positive entries per row from a dense `(N, N)` matrix into CSR."""
    n = int(mat.shape[0])
    k_eff = max(1, min(int(k), max(n - 1, 1)))
    rs: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    for i in range(n):
        row = mat[i]
        nz = np.flatnonzero(row > threshold)
        if nz.size == 0:
            continue
        if nz.size > k_eff:
            top = nz[np.argpartition(-row[nz], k_eff - 1)[:k_eff]]
        else:
            top = nz
        rs.append(np.full(top.size, i, dtype=np.int32))
        cs.append(top.astype(np.int32))
        vs.append(row[top].astype(np.float32))
    if not rs:
        return csr_matrix((n, n), dtype=np.float32)
    return csr_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=(n, n), dtype=np.float32)


def _prune_csr_topk(mat: csr_matrix, k: int, *, threshold: float = 1e-6) -> csr_matrix:
    """Prune each CSR row to at most top-`k` entries strictly above `threshold`."""
    mat = mat.tocsr()
    n = int(mat.shape[0])
    k_eff = max(1, int(k))
    rs: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data
    for i in range(n):
        s, e = int(indptr[i]), int(indptr[i + 1])
        if s == e:
            continue
        vals = data[s:e]
        cols = indices[s:e]
        keep = vals > threshold
        if not bool(np.any(keep)):
            continue
        vals = vals[keep]
        cols = cols[keep]
        if vals.size > k_eff:
            sel = np.argpartition(-vals, k_eff - 1)[:k_eff]
            vals = vals[sel]
            cols = cols[sel]
        rs.append(np.full(cols.size, i, dtype=np.int32))
        cs.append(cols.astype(np.int32))
        vs.append(vals.astype(np.float32))
    if not rs:
        return csr_matrix((n, n), dtype=np.float32)
    return csr_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=(n, n), dtype=np.float32)


def _sym_degree_normalize(mat: csr_matrix) -> csr_matrix:
    """Compute `D^{-1/2} mat D^{-1/2}` with exact 0.0 for isolated zero-degree nodes."""
    deg = np.asarray(mat.sum(axis=1)).ravel().astype(np.float64)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    d_inv = diags(inv_sqrt, format="csr", dtype=np.float32)
    return (d_inv @ mat @ d_inv).tocsr()


def build_audio_knn_graph(
    audio_sub: np.ndarray,
    *,
    k: int = 40,
    chunk_size: int = 1024,
    threshold: float = 1e-6,
) -> csr_matrix:
    """Build normalized top-`k` positive cosine audio kNN graph strictly over `audio_sub` (`N_a, D`).

    Uses chunked matmuls so memory stays `O(chunk_size * N_a)` rather than `O(N_a^2)`.
    Zero-norm rows have empty neighborhoods (never NaN). Fails closed on NaN/Inf.
    """
    X = _safe_l2_norm_np(audio_sub, axis=-1, label="audio_knn audio_sub")
    n = int(X.shape[0])
    if n <= 1:
        return csr_matrix((n, n), dtype=np.float32)
    k_eff = max(1, min(int(k), n - 1))
    rs: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    bs = max(64, int(chunk_size))
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        sim = (X[i0:i1] @ X.T).astype(np.float32, copy=False)
        for off in range(i1 - i0):
            row = sim[off]
            row[i0 + off] = -1.0  # exclude self
            nz = np.flatnonzero(row > threshold)
            if nz.size == 0:
                continue
            if nz.size > k_eff:
                top = nz[np.argpartition(-row[nz], k_eff - 1)[:k_eff]]
            else:
                top = nz
            rs.append(np.full(top.size, i0 + off, dtype=np.int32))
            cs.append(top.astype(np.int32))
            vs.append(row[top].astype(np.float32))
    if not rs:
        return csr_matrix((n, n), dtype=np.float32)
    raw = csr_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=(n, n), dtype=np.float32)
    return _sym_degree_normalize(raw)


def build_ease_s1_graph(
    t_ptr: np.ndarray,
    t_idx: np.ndarray,
    t_cnt: np.ndarray,
    *,
    n_items: int,
    allow_idx: np.ndarray,
    track_artist_sub: np.ndarray | None = None,
    ease_l2: float = 500.0,
    top_k: int = 80,
    zero_same_artist: bool = False,
    min_user_nnz: int = 2,
    max_user_nnz: int = 1500,
    user_norm: bool = False,
    exclude_user_ids: Sequence[int] | set[int] | np.ndarray | None = None,
    cholesky_block: int = 1024,
) -> csr_matrix:
    """Build normalized 1-hop `EASE^R` CSR graph strictly over compact allowed index `allow_idx`.

    Disallowed tracks are dropped BEFORE forming the user-item CSR or Gram matrix so held-out
    tracks/artists cannot influence a single floating-point operation.
    """
    n = int(n_items)
    a_idx = np.asarray(allow_idx, dtype=np.int64).reshape(-1)
    n_a = int(a_idx.size)
    if n_a == 0:
        return csr_matrix((0, 0), dtype=np.float32)

    inv_map = np.full((n,), -1, dtype=np.int32)
    inv_map[a_idx] = np.arange(n_a, dtype=np.int32)

    t_ptr_a = np.asarray(t_ptr, dtype=np.int64)
    t_idx_a = np.asarray(t_idx, dtype=np.int64)
    t_cnt_a = np.asarray(t_cnt, dtype=np.float32)
    _assert_finite_np(t_cnt_a, "dualgcn t_cnt")

    n_u = int(t_ptr_a.size) - 1
    if n_u <= 0 or t_idx_a.size == 0:
        return csr_matrix((n_a, n_a), dtype=np.float32)

    in_range = (t_idx_a >= 0) & (t_idx_a < n)
    mapped = np.full(t_idx_a.shape, -1, dtype=np.int32)
    mapped[in_range] = inv_map[t_idx_a[in_range]]
    keep = mapped >= 0
    if not bool(np.any(keep)):
        return csr_matrix((n_a, n_a), dtype=np.float32)

    u_rows = np.repeat(np.arange(n_u, dtype=np.int32), np.diff(t_ptr_a))[keep]
    cols = mapped[keep]
    vals = np.log1p(np.maximum(t_cnt_a[keep], 0.0)).astype(np.float32)

    X_cf = csr_matrix((vals, (u_rows, cols)), shape=(n_u, n_a), dtype=np.float32)
    nnz = np.diff(X_cf.indptr)
    allow_u = (nnz >= int(min_user_nnz)) & (nnz <= int(max_user_nnz))
    if exclude_user_ids is not None:
        ex_u = validate_integer_ids(exclude_user_ids, label="dualgcn exclude_user_ids")
        valid_ex = ex_u[(ex_u >= 0) & (ex_u < n_u)]
        if valid_ex.size > 0:
            allow_u[valid_ex] = False
    X_cf = X_cf[allow_u]
    if X_cf.shape[0] == 0 or X_cf.nnz == 0:
        return csr_matrix((n_a, n_a), dtype=np.float32)

    if user_norm:
        u_sc = (1.0 / np.sqrt(np.maximum(np.diff(X_cf.indptr), 1).astype(np.float32))).astype(np.float32)
        X_cf = diags(u_sc, format="csr", dtype=np.float32) @ X_cf

    G = (X_cf.T @ X_cf).toarray().astype(np.float32)
    del X_cf
    G[np.diag_indices(n_a)] += np.float32(ease_l2)
    cfac = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)

    B32 = np.empty((n_a, n_a), dtype=np.float32)
    blk = max(64, int(cholesky_block))
    for s in range(0, n_a, blk):
        e = min(s + blk, n_a)
        rhs = np.zeros((n_a, e - s), dtype=np.float32)
        rhs[np.arange(s, e), np.arange(e - s)] = 1.0
        Pb = cho_solve(cfac, rhs, check_finite=False)
        diag_p = np.maximum(Pb[np.arange(s, e), np.arange(e - s)], 1e-12)
        B32[:, s:e] = -(Pb / diag_p[None, :])
    del G, cfac
    np.fill_diagonal(B32, 0.0)
    if zero_same_artist and track_artist_sub is not None:
        arts_sub = np.asarray(track_artist_sub, dtype=np.int64)
        B32[arts_sub[:, None] == arts_sub[None, :]] = 0.0

    S1_raw = _top_k_csr_dense(np.maximum(B32, 0.0), k=int(top_k), threshold=1e-6)
    del B32
    return _sym_degree_normalize(S1_raw)


def compute_3hop_ppr_graph(
    S1: csr_matrix,
    *,
    ppr_weights: tuple[float, float, float] = (0.55, 0.30, 0.15),
    s2_prune_k: int | None = None,
) -> csr_matrix:
    """Compute zero-diagonal 3-hop Personalized PageRank `w1*S1 + w2*S1^2 + w3*S1^3`."""
    w1, w2, w3 = (float(ppr_weights[0]), float(ppr_weights[1]), float(ppr_weights[2]))
    S1_c = S1.tocsr().astype(np.float32, copy=False)
    PPR = (w1 * S1_c).tocsr()
    if w2 > 0.0 or w3 > 0.0:
        S2 = (S1_c @ S1_c).tocsr()
        S2.setdiag(0.0)
        S2.eliminate_zeros()
        if s2_prune_k is not None:
            S2 = _prune_csr_topk(S2, int(s2_prune_k))
        if w2 > 0.0:
            PPR = (PPR + w2 * S2).tocsr()
        if w3 > 0.0:
            S3 = (S1_c @ S2).tocsr()
            S3.setdiag(0.0)
            S3.eliminate_zeros()
            PPR = (PPR + w3 * S3).tocsr()
    PPR.setdiag(0.0)
    PPR.eliminate_zeros()
    return PPR


def _randomized_sym_spectral_embedding(
    M_sub: csr_matrix,
    *,
    svd_dim: int,
    oversample: int = 24,
    power_iters: int = 0,
    seed: int = 7,
) -> np.ndarray:
    """Randomized symmetric spectral factorization of `0.5 * (M_sub + M_sub^T)` -> L2-normed `(N_a, k)`."""
    n_a = int(M_sub.shape[0])
    k_eff = max(1, min(int(svd_dim), max(n_a - 1, 1)))
    r_dim = min(n_a, k_eff + max(int(oversample), 4))
    rng = np.random.default_rng(int(seed))
    om = rng.standard_normal((n_a, r_dim)).astype(np.float32)

    def _sym_mv(V: np.ndarray) -> np.ndarray:
        return (0.5 * (M_sub @ V + M_sub.T @ V)).astype(np.float32, copy=False)

    Y = _sym_mv(om)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(max(int(power_iters), 0)):
        Y = _sym_mv(Q)
        Q, _ = np.linalg.qr(Y, mode="reduced")
    Bs = _sym_mv(Q).T  # (r_dim, n_a) -> wait: Q^T M_sym Q is (r_dim, r_dim), Probe C used Bs = (M_sym Q)^T
    # Match Probe C exact formulation: Bs = (M_sym @ Q)^T has shape (r, n_a); SVD of Bs = Us @ diag(Ss) @ Vt
    # Note: Q @ Us gives left singular vectors of M_sym @ Q; equivalently SVD(M_sym @ Q) = (Q @ U_b) * S
    Us, Ss, _ = np.linalg.svd(Bs.astype(np.float64), full_matrices=False)
    k_take = min(k_eff, int(Us.shape[1]))
    Z_raw = (Q.astype(np.float64) @ Us[:, :k_take]) * np.sqrt(np.maximum(Ss[:k_take], 0.0))[None, :]
    Z = _safe_l2_norm_np(Z_raw.astype(np.float32), axis=-1, label="dualgcn spectral Z")
    if k_take < k_eff:
        pad = np.zeros((n_a, k_eff - k_take), dtype=np.float32)
        Z = np.concatenate([Z, pad], axis=1)
    return Z


def build_dualgcn_ppr_targets(
    t_ptr: np.ndarray,
    t_idx: np.ndarray,
    t_cnt: np.ndarray,
    track_artist_id: np.ndarray,
    audio_emb: np.ndarray,
    *,
    cfg: DualGCNPPRConfig | None = None,
    allow_mask: np.ndarray | None = None,
    exclude_track_ids: Sequence[int] | set[int] | np.ndarray | None = None,
    exclude_artist_ids: Sequence[int] | set[int] | np.ndarray | None = None,
    exclude_user_ids: Sequence[int] | set[int] | np.ndarray | None = None,
    mode: str = "dualgcn_ppr",
    precomputed_s1: csr_matrix | None = None,
) -> DualGCNTargetResult:
    """Build strict zero-leakage `allow_only` spectral targets for `1hop`, `3hop_ppr`, or `dualgcn_ppr`.

    NEVER reads `audio_emb[~allow_mask]` or interactions touching `~allow_mask`. Every excluded track
    and artist receives exact `0.0` in `svd_target` and `False` in `target_mask`.
    """
    if mode not in ("1hop", "3hop_ppr", "dualgcn_ppr"):
        raise ValueError(f"FAIL-CLOSED: mode must be '1hop', '3hop_ppr', or 'dualgcn_ppr', got {mode!r}")
    c = cfg or DualGCNPPRConfig()
    n_items = int(audio_emb.shape[0])
    am, allowed_artists, excluded_artists = resolve_strict_artist_disjoint_allow_mask(
        n_items,
        track_artist_id,
        allow_mask=allow_mask,
        exclude_track_ids=exclude_track_ids,
        exclude_artist_ids=exclude_artist_ids,
    )
    arts = validate_integer_ids(track_artist_id, label="dualgcn target track_artist_id")
    allow_idx = np.flatnonzero(am)
    n_a = int(allow_idx.size)

    if precomputed_s1 is not None:
        if tuple(precomputed_s1.shape) != (n_a, n_a):
            raise ValueError(
                f"FAIL-CLOSED: precomputed_s1 shape {precomputed_s1.shape} != expected ({n_a}, {n_a})"
            )
        S1 = precomputed_s1.tocsr()
    else:
        S1 = build_ease_s1_graph(
            t_ptr,
            t_idx,
            t_cnt,
            n_items=n_items,
            allow_idx=allow_idx,
            track_artist_sub=arts[allow_idx],
            ease_l2=c.ease_l2,
            top_k=c.s1_top_k,
            zero_same_artist=c.zero_same_artist_cf,
            min_user_nnz=c.min_user_nnz,
            max_user_nnz=c.max_user_nnz,
            user_norm=c.user_norm,
            exclude_user_ids=exclude_user_ids,
            cholesky_block=c.cholesky_block,
        )

    if mode == "1hop":
        M_sub = S1
    elif mode == "3hop_ppr":
        M_sub = compute_3hop_ppr_graph(S1, ppr_weights=c.ppr_weights, s2_prune_k=c.s2_prune_k)
    else:
        PPR = compute_3hop_ppr_graph(S1, ppr_weights=c.ppr_weights, s2_prune_k=c.s2_prune_k)
        # Strictly read ONLY allowed rows of audio_emb (zero leakage from ~allow_mask!)
        audio_sub = np.asarray(audio_emb[allow_idx], dtype=np.float32)
        S_aud = build_audio_knn_graph(audio_sub, k=c.audio_knn_k, chunk_size=c.audio_knn_chunk)
        M_sub = (
            float(c.cf_weight) * PPR
            + float(c.audio_prior_beta) * S_aud
            + float(c.cross_diff_gamma) * (PPR @ S_aud)
        ).tocsr()

    row_support = np.asarray(M_sub.sum(axis=1)).ravel() + np.asarray(M_sub.sum(axis=0)).ravel()
    active_sub = row_support > 1e-8

    k_eff = max(1, min(int(c.svd_dim), max(n_a - 1, 1)))
    Z_sub = _randomized_sym_spectral_embedding(
        M_sub,
        svd_dim=k_eff,
        oversample=c.svd_oversample,
        power_iters=c.svd_power_iters,
        seed=c.seed,
    )
    Z_sub[~active_sub] = 0.0

    Z_full = np.zeros((n_items, k_eff), dtype=np.float32)
    Z_full[allow_idx] = Z_sub
    target_mask = np.zeros((n_items,), dtype=bool)
    target_mask[allow_idx] = active_sub

    # Runtime fail-closed zero-leakage assertions
    _assert_finite_np(Z_full, "dualgcn svd_target")
    if bool(np.any(~am)):
        assert bool(np.all(Z_full[~am] == 0.0)), "FAIL-CLOSED: non-zero target leaked outside allow_mask!"
        assert not bool(np.any(target_mask[~am])), "FAIL-CLOSED: target_mask True outside allow_mask!"

    stats = {
        "mode": mode,
        "n_items": n_items,
        "n_allowed_tracks": n_a,
        "n_excluded_tracks": n_items - n_a,
        "n_allowed_artists": int(allowed_artists.size),
        "n_excluded_artists": int(excluded_artists.size),
        "n_active_targets": int(target_mask.sum()),
        "svd_dim": k_eff,
        "m_sub_nnz": int(M_sub.nnz),
    }
    return DualGCNTargetResult(
        svd_target=Z_full,
        target_mask=target_mask,
        allow_mask=am,
        allowed_artist_ids=allowed_artists,
        excluded_artist_ids=excluded_artists,
        mode=mode,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Inductive Audio-to-CF Distillation Heads (Ridge & XLA-Safe Residual MLP)
# ---------------------------------------------------------------------------


def _apply_diffcold_warm_anchor(
    pred_n: np.ndarray,
    X_q_n: np.ndarray,
    bank_x: np.ndarray,
    bank_z: np.ndarray,
    *,
    k: int,
    lam: float,
    temp: float,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Optional DiffCold (arXiv:2606.12245) warm-bank retrieval refinement strictly over train bank."""
    if lam <= 0.0 or bank_x.shape[0] == 0:
        return pred_n
    n_q = int(X_q_n.shape[0])
    n_b = int(bank_x.shape[0])
    k_eff = max(1, min(int(k), n_b))
    out = np.empty_like(pred_n, dtype=np.float32)
    q_norms = np.linalg.norm(X_q_n, axis=-1)
    inv_t = 1.0 / max(float(temp), 1e-4)
    for i0 in range(0, n_q, chunk_size):
        i1 = min(i0 + chunk_size, n_q)
        sim = (X_q_n[i0:i1] @ bank_x.T).astype(np.float32, copy=False)
        if n_b > k_eff:
            top_idx = np.argpartition(-sim, k_eff - 1, axis=1)[:, :k_eff]
            top_sim = np.take_along_axis(sim, top_idx, axis=1)
        else:
            top_idx = np.broadcast_to(np.arange(n_b, dtype=np.int64)[None, :], (i1 - i0, n_b))
            top_sim = sim
        logits = (top_sim - top_sim.max(axis=1, keepdims=True)) * inv_t
        w = np.exp(logits)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        # Gather bank_z: (B, k_eff, d_out)
        anc = np.einsum("bk,bkd->bd", w, bank_z[top_idx]).astype(np.float32)
        blended = _safe_l2_norm_np(pred_n[i0:i1] + float(lam) * anc, axis=-1, label="diffcold blended")
        zero_m = q_norms[i0:i1] <= 1e-8
        if bool(np.any(zero_m)):
            blended[zero_m] = 0.0
        out[i0:i1] = blended
    return out


class DualGCNRidgeHead:
    """Closed-form inductive Ridge audio-to-CF distillation head with strict `allow_only` fit."""

    def __init__(self, cfg: DualGCNHeadConfig | None = None) -> None:
        self.cfg = cfg or DualGCNHeadConfig(kind="ridge")
        self.W: np.ndarray | None = None
        self.whitener: PCAWhitener | None = None
        self.bank_x: np.ndarray | None = None
        self.bank_z: np.ndarray | None = None
        self.fit_stats: dict[str, Any] = {}

    def fit(
        self,
        X_aud: np.ndarray,
        Z_target: np.ndarray,
        *,
        allow_mask: np.ndarray,
        target_mask: np.ndarray | None = None,
        track_artist_id: np.ndarray | None = None,
    ) -> "DualGCNRidgeHead":
        n_items = int(X_aud.shape[0])
        if Z_target.shape[0] != n_items:
            raise ValueError(f"FAIL-CLOSED: X_aud rows ({n_items}) != Z_target rows ({Z_target.shape[0]})")
        if track_artist_id is not None:
            am, _, _ = resolve_strict_artist_disjoint_allow_mask(n_items, track_artist_id, allow_mask=allow_mask)
        else:
            am = np.asarray(allow_mask, dtype=bool).reshape(-1)
            if am.shape != (n_items,):
                raise ValueError(f"FAIL-CLOSED: allow_mask shape {am.shape} != ({n_items},)")
        fit_mask = am.copy()
        if target_mask is not None:
            tm = np.asarray(target_mask, dtype=bool).reshape(-1)
            if tm.shape != (n_items,):
                raise ValueError(f"FAIL-CLOSED: target_mask shape {tm.shape} != ({n_items},)")
            fit_mask &= tm
        if int(fit_mask.sum()) < 3:
            raise ValueError(f"FAIL-CLOSED: need >= 3 fit rows for DualGCNRidgeHead, got {int(fit_mask.sum())}")

        # Strictly slice ONLY fit_mask rows (NEVER inspect ~allow_mask rows!)
        Xtr = _safe_l2_norm_np(X_aud[fit_mask], axis=-1, label="dualgcn ridge Xtr")
        Ytr = np.asarray(Z_target[fit_mask], dtype=np.float64)
        _assert_finite_np(Ytr, "dualgcn ridge Ytr")

        X64 = Xtr.astype(np.float64)
        d_in = int(X64.shape[1])
        A = X64.T @ X64
        A[np.diag_indices(d_in)] += float(self.cfg.ridge_alpha)
        cfac = cho_factor(A, lower=True, check_finite=False)
        W64 = cho_solve(cfac, X64.T @ Ytr, check_finite=False)
        _assert_finite_np(W64, "dualgcn ridge W")
        self.W = W64.astype(np.float32)

        if self.cfg.warm_anchor_lambda > 0.0:
            self.bank_x = Xtr.copy()
            self.bank_z = _safe_l2_norm_np(Ytr.astype(np.float32), axis=-1, label="dualgcn bank_z")
        else:
            self.bank_x = None
            self.bank_z = None

        # Fit optional post-prediction whitener strictly on allowed train predictions
        self.whitener = None
        if self.cfg.whiten_out:
            pred_tr = self._predict_raw_from_normed(Xtr)
            self.whitener = _fit_allow_only_whitener(
                pred_tr,
                allow_mask=np.ones(pred_tr.shape[0], dtype=bool),
                k=int(pred_tr.shape[1]),
                eps_ratio=self.cfg.whiten_eps_ratio,
                power=self.cfg.whiten_power,
                seed=self.cfg.seed,
            )

        self.fit_stats = {
            "n_fit": int(fit_mask.sum()),
            "d_in": d_in,
            "d_out": int(self.W.shape[1]),
            "ridge_alpha": float(self.cfg.ridge_alpha),
            "whiten_out": bool(self.whitener is not None),
        }
        return self

    def _predict_raw_from_normed(self, X_n: np.ndarray) -> np.ndarray:
        assert self.W is not None, "DualGCNRidgeHead must be fit before predict()"
        raw = (X_n.astype(np.float64) @ self.W.astype(np.float64)).astype(np.float32)
        pred_n = _safe_l2_norm_np(raw, axis=-1, label="dualgcn ridge pred")
        zero_m = np.linalg.norm(X_n, axis=-1) <= 1e-8
        if bool(np.any(zero_m)):
            pred_n[zero_m] = 0.0
        if self.bank_x is not None and self.bank_z is not None and self.cfg.warm_anchor_lambda > 0.0:
            pred_n = _apply_diffcold_warm_anchor(
                pred_n,
                X_n,
                self.bank_x,
                self.bank_z,
                k=self.cfg.warm_anchor_k,
                lam=self.cfg.warm_anchor_lambda,
                temp=self.cfg.warm_anchor_temp,
            )
        return pred_n

    def predict(
        self,
        X_aud: np.ndarray,
        *,
        apply_whitening: bool = True,
        return_unnormalized: bool = False,
    ) -> np.ndarray:
        """Inductively predict CF-space embeddings strictly from audio features `X_aud`."""
        if self.W is None:
            raise RuntimeError("DualGCNRidgeHead must be fit before calling predict()")
        X_n = _safe_l2_norm_np(X_aud, axis=-1, label="dualgcn ridge predict X_aud")
        if return_unnormalized:
            raw = (X_n.astype(np.float64) @ self.W.astype(np.float64)).astype(np.float32)
            _assert_finite_np(raw, "dualgcn ridge raw pred")
            return raw
        pred = self._predict_raw_from_normed(X_n)
        if apply_whitening and self.whitener is not None:
            pred = _transform_safe_whitener(self.whitener, pred)
        return pred


class DualGCNMLPNet(nn.Module):
    """Static-shape XLA-compatible 2-layer residual MLP for magnitude-agnostic DualGCN distillation."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        hidden_dim: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.in_norm = nn.LayerNorm(self.d_in)
        self.skip = nn.Linear(self.d_in, self.d_out, bias=False)
        self.fc1 = nn.Linear(self.d_in, int(hidden_dim))
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden_dim), self.d_out)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.full((self.d_out,), 0.05, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map `(B, d_in)` audio features to unit-norm `(B, d_out)` (zero-norm inputs -> exact 0.0)."""
        x_norm_flag = x.float().norm(dim=-1, keepdim=True) > 1e-6
        # Apply skip directly on raw unit-norm x for exact step-0 Ridge warm-start parity (no sqrt(D) LN scale jump!)
        base = self.skip(x)
        h0 = self.in_norm(x)
        delta = self.fc2(self.drop(self.act(self.fc1(h0))))
        comb = base + self.res_scale.to(dtype=delta.dtype) * delta
        out = _safe_l2_norm_torch(comb, dim=-1, eps=1e-6)
        return torch.where(x_norm_flag, out, torch.zeros_like(out))


class DualGCNMLPHead:
    """Inductive cosine+MSE residual MLP audio-to-CF distillation head with strict `allow_only` fit."""

    def __init__(self, cfg: DualGCNHeadConfig | None = None) -> None:
        self.cfg = cfg or DualGCNHeadConfig(kind="mlp")
        self.net: DualGCNMLPNet | None = None
        self.whitener: PCAWhitener | None = None
        self.bank_x: np.ndarray | None = None
        self.bank_z: np.ndarray | None = None
        self.fit_stats: dict[str, Any] = {}

    def fit(
        self,
        X_aud: np.ndarray,
        Z_target: np.ndarray,
        *,
        allow_mask: np.ndarray,
        target_mask: np.ndarray | None = None,
        track_artist_id: np.ndarray | None = None,
    ) -> "DualGCNMLPHead":
        n_items = int(X_aud.shape[0])
        if Z_target.shape[0] != n_items:
            raise ValueError(f"FAIL-CLOSED: X_aud rows ({n_items}) != Z_target rows ({Z_target.shape[0]})")
        if track_artist_id is not None:
            am, _, _ = resolve_strict_artist_disjoint_allow_mask(n_items, track_artist_id, allow_mask=allow_mask)
        else:
            am = np.asarray(allow_mask, dtype=bool).reshape(-1)
            if am.shape != (n_items,):
                raise ValueError(f"FAIL-CLOSED: allow_mask shape {am.shape} != ({n_items},)")
        fit_mask = am.copy()
        if target_mask is not None:
            tm = np.asarray(target_mask, dtype=bool).reshape(-1)
            if tm.shape != (n_items,):
                raise ValueError(f"FAIL-CLOSED: target_mask shape {tm.shape} != ({n_items},)")
            fit_mask &= tm
        n_fit = int(fit_mask.sum())
        if n_fit < 4:
            raise ValueError(f"FAIL-CLOSED: need >= 4 fit rows for DualGCNMLPHead, got {n_fit}")

        # Strictly read ONLY fit_mask rows
        Xtr = _safe_l2_norm_np(X_aud[fit_mask], axis=-1, label="dualgcn mlp Xtr")
        Ytr = _safe_l2_norm_np(Z_target[fit_mask], axis=-1, label="dualgcn mlp Ytr")

        torch.manual_seed(int(self.cfg.seed))
        rng = np.random.default_rng(int(self.cfg.seed))
        d_in, d_out = int(Xtr.shape[1]), int(Ytr.shape[1])
        net = DualGCNMLPNet(
            d_in,
            d_out,
            hidden_dim=int(self.cfg.mlp_hidden_dim),
            dropout=float(self.cfg.mlp_dropout),
        )
        # Warm-start skip layer from closed-form Ridge for fast deterministic convergence on CPU
        X64 = Xtr.astype(np.float64)
        A = X64.T @ X64
        A[np.diag_indices(d_in)] += float(self.cfg.ridge_alpha)
        cfac = cho_factor(A, lower=True, check_finite=False)
        W_init = cho_solve(cfac, X64.T @ Ytr.astype(np.float64), check_finite=False).astype(np.float32)
        with torch.no_grad():
            net.skip.weight.copy_(torch.from_numpy(W_init.T))

        skip_params = list(net.skip.parameters())
        skip_ids = {id(p) for p in skip_params}
        mlp_params = [p for p in net.parameters() if id(p) not in skip_ids]
        opt = torch.optim.AdamW(
            [
                {"params": skip_params, "lr": float(self.cfg.mlp_skip_lr), "weight_decay": float(self.cfg.mlp_weight_decay) * 0.2},
                {"params": mlp_params, "lr": float(self.cfg.mlp_lr), "weight_decay": float(self.cfg.mlp_weight_decay)},
            ]
        )
        epochs = max(1, int(self.cfg.mlp_epochs))
        bs = max(8, min(int(self.cfg.mlp_batch_size), n_fit))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        X_t = torch.from_numpy(Xtr)
        Y_t = torch.from_numpy(Ytr)
        net.train()
        final_loss = 0.0
        for _ in range(epochs):
            perm = rng.permutation(n_fit)
            ep_loss = 0.0
            n_steps = 0
            for s in range(0, n_fit, bs):
                idx = perm[s : s + bs]
                xb = X_t[idx]
                yb = Y_t[idx]
                opt.zero_grad(set_to_none=True)
                pred = net(xb)
                cos_loss = (1.0 - (pred * yb).sum(dim=-1)).mean()
                mse_loss = F.mse_loss(pred, yb)
                loss = cos_loss + float(self.cfg.mlp_mse_weight) * mse_loss
                if not bool(torch.isfinite(loss).item()):
                    raise ValueError("FAIL-CLOSED: non-finite loss in DualGCNMLPHead.fit()")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.detach().item())
                n_steps += 1
            sched.step()
            final_loss = ep_loss / max(n_steps, 1)

        net.eval()
        self.net = net

        if self.cfg.warm_anchor_lambda > 0.0:
            self.bank_x = Xtr.copy()
            self.bank_z = Ytr.copy()
        else:
            self.bank_x = None
            self.bank_z = None

        self.whitener = None
        if self.cfg.whiten_out:
            pred_tr = self._predict_raw_from_normed(Xtr)
            self.whitener = _fit_allow_only_whitener(
                pred_tr,
                allow_mask=np.ones(pred_tr.shape[0], dtype=bool),
                k=int(pred_tr.shape[1]),
                eps_ratio=self.cfg.whiten_eps_ratio,
                power=self.cfg.whiten_power,
                seed=self.cfg.seed,
            )

        self.fit_stats = {
            "n_fit": n_fit,
            "d_in": d_in,
            "d_out": d_out,
            "epochs": epochs,
            "final_loss": round(final_loss, 5),
            "whiten_out": bool(self.whitener is not None),
        }
        return self

    @torch.no_grad()
    def _predict_raw_from_normed(self, X_n: np.ndarray, *, batch_size: int = 2048) -> np.ndarray:
        assert self.net is not None, "DualGCNMLPHead must be fit before predict()"
        self.net.eval()
        n = int(X_n.shape[0])
        out = np.empty((n, self.net.d_out), dtype=np.float32)
        for i0 in range(0, n, batch_size):
            i1 = min(i0 + batch_size, n)
            xb = torch.from_numpy(np.ascontiguousarray(X_n[i0:i1], dtype=np.float32))
            out[i0:i1] = self.net(xb).detach().cpu().numpy()
        _assert_finite_np(out, "dualgcn mlp pred")
        if self.bank_x is not None and self.bank_z is not None and self.cfg.warm_anchor_lambda > 0.0:
            out = _apply_diffcold_warm_anchor(
                out,
                X_n,
                self.bank_x,
                self.bank_z,
                k=self.cfg.warm_anchor_k,
                lam=self.cfg.warm_anchor_lambda,
                temp=self.cfg.warm_anchor_temp,
            )
        return out

    def predict(self, X_aud: np.ndarray, *, apply_whitening: bool = True) -> np.ndarray:
        """Inductively predict CF-space embeddings strictly from audio features `X_aud`."""
        if self.net is None:
            raise RuntimeError("DualGCNMLPHead must be fit before calling predict()")
        X_n = _safe_l2_norm_np(X_aud, axis=-1, label="dualgcn mlp predict X_aud")
        pred = self._predict_raw_from_normed(X_n)
        if apply_whitening and self.whitener is not None:
            pred = _transform_safe_whitener(self.whitener, pred)
        return pred


# ---------------------------------------------------------------------------
# Strict 5-Fold Artist-Disjoint Distillation Runner
# ---------------------------------------------------------------------------


def run_strict_5fold_dualgcn_distillation(
    t_ptr: np.ndarray,
    t_idx: np.ndarray,
    t_cnt: np.ndarray,
    track_artist_id: np.ndarray,
    audio_graph_emb: np.ndarray,
    audio_distill_X: np.ndarray,
    *,
    ppr_cfg: DualGCNPPRConfig | None = None,
    head_cfg: DualGCNHeadConfig | None = None,
    n_folds: int = 5,
    mode: str = "dualgcn_ppr",
    strict_fold_graph: bool = True,
    exclude_user_ids: Sequence[int] | set[int] | np.ndarray | None = None,
    precomputed_s1_global: csr_matrix | None = None,
    precomputed_s1_by_fold: dict[int, csr_matrix] | None = None,
    seed: int = 7,
) -> DualGCNFoldResult:
    """Run strict artist-disjoint `n_folds` CV audio-to-CF distillation.

    When `strict_fold_graph=True` (default, 100% zero leakage):
      - For each fold `f`, fold-`f` artists are excluded BEFORE `X_cf`, `EASE^R`, `PPR`,
        `S_aud`, `Dual_PPR`, spectral SVD, and head training.
      - To assemble a single coordinate-consistent OOF matrix across all `n_folds`, fold `f > 0`
        predictions are orthogonally Procrustes-aligned onto fold `0`'s predicted basis using
        STRICTLY the overlapping train rows `(fold != 0) & (fold != f)` (zero test-fold rows!).
    When `strict_fold_graph=False` (shared train-user graph parity mode matching #873 Probe C):
      - Spectral targets `Z` are built once from the train-user graph, and each fold holds out
        fold-`f` artists strictly from the distillation head fit (computing exact 5-fold `cos` & `R^2`).
    """
    pcfg = ppr_cfg or DualGCNPPRConfig(seed=int(seed))
    hcfg = head_cfg or DualGCNHeadConfig(seed=int(seed))
    arts = validate_integer_ids(track_artist_id, label="5fold track_artist_id")
    n_items = int(arts.size)
    if audio_graph_emb.shape[0] != n_items or audio_distill_X.shape[0] != n_items:
        raise ValueError("FAIL-CLOSED: audio_graph_emb / audio_distill_X row count mismatch with track_artist_id")

    tfold = make_artist_disjoint_folds(arts, n_folds=int(n_folds), seed=int(seed))
    per_fold_stats: list[dict[str, Any]] = []

    def _make_head(fold_idx: int) -> DualGCNRidgeHead | DualGCNMLPHead:
        hc = DualGCNHeadConfig(
            kind=hcfg.kind,
            ridge_alpha=hcfg.ridge_alpha,
            mlp_hidden_dim=hcfg.mlp_hidden_dim,
            mlp_dropout=hcfg.mlp_dropout,
            mlp_epochs=hcfg.mlp_epochs,
            mlp_batch_size=hcfg.mlp_batch_size,
            mlp_lr=hcfg.mlp_lr,
            mlp_skip_lr=hcfg.mlp_skip_lr,
            mlp_weight_decay=hcfg.mlp_weight_decay,
            mlp_mse_weight=hcfg.mlp_mse_weight,
            whiten_out=False,  # whiten unified OOF matrix strictly via allow_only after fold assembly
            whiten_eps_ratio=hcfg.whiten_eps_ratio,
            whiten_power=hcfg.whiten_power,
            warm_anchor_k=hcfg.warm_anchor_k,
            warm_anchor_lambda=hcfg.warm_anchor_lambda,
            warm_anchor_temp=hcfg.warm_anchor_temp,
            seed=int(hcfg.seed) + fold_idx,
        )
        return DualGCNRidgeHead(hc) if hc.kind == "ridge" else DualGCNMLPHead(hc)

    if not strict_fold_graph:
        # Shared train-user graph parity mode (#873 Probe C exact protocol)
        tgt_res = build_dualgcn_ppr_targets(
            t_ptr,
            t_idx,
            t_cnt,
            arts,
            audio_graph_emb,
            cfg=pcfg,
            allow_mask=np.ones((n_items,), dtype=bool),
            exclude_user_ids=exclude_user_ids,
            mode=mode,
            precomputed_s1=precomputed_s1_global,
        )
        Z_ref = tgt_res.svd_target
        tmask_ref = tgt_res.target_mask
        k_out = int(Z_ref.shape[1])
        Z_oof = np.zeros((n_items, k_out), dtype=np.float32)
        cos_list: list[float] = []
        r2_list: list[float] = []

        for f in range(int(n_folds)):
            te = tfold == f
            tr = ~te
            assert set(np.unique(arts[tr]).tolist()).isdisjoint(set(np.unique(arts[te]).tolist()))
            head = _make_head(f)
            head.fit(
                audio_distill_X,
                Z_ref,
                allow_mask=tr,
                target_mask=tmask_ref,
                track_artist_id=arts,
            )
            pred_te = head.predict(audio_distill_X[te], apply_whitening=False)
            Z_oof[te] = pred_te

            eval_m = tmask_ref[te]
            if bool(np.any(eval_m)):
                z_true = Z_ref[te][eval_m]
                z_pr = pred_te[eval_m]
                cos_f = float(np.sum(z_pr * z_true, axis=1).mean())
                if isinstance(head, DualGCNRidgeHead):
                    raw_te = head.predict(audio_distill_X[te], apply_whitening=False, return_unnormalized=True)[eval_m]
                else:
                    raw_te = z_pr
                ss_res = float(np.sum((z_true - raw_te) ** 2))
                ss_tot = float(np.sum((z_true - z_true.mean(axis=0, keepdims=True)) ** 2))
                r2_f = 1.0 - ss_res / max(ss_tot, 1e-12)
            else:
                cos_f, r2_f = 0.0, 0.0
            cos_list.append(cos_f)
            r2_list.append(r2_f)
            per_fold_stats.append({
                "fold": f,
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "mean_cos": round(cos_f, 5),
                "r2": round(r2_f, 5),
            })

        mean_cos = float(np.mean(cos_list))
        mean_r2 = float(np.mean(r2_list))
    else:
        # Strict per-fold graph exclusion (zero test-artist presence in X_cf, PPR, S_aud, SVD, or head!)
        Z_oof = np.zeros((n_items, int(pcfg.svd_dim)), dtype=np.float32)
        anchor_pred_f0: np.ndarray | None = None
        k_out = int(pcfg.svd_dim)

        for f in range(int(n_folds)):
            te = tfold == f
            tr = ~te
            assert set(np.unique(arts[tr]).tolist()).isdisjoint(set(np.unique(arts[te]).tolist()))
            tgt_f = build_dualgcn_ppr_targets(
                t_ptr,
                t_idx,
                t_cnt,
                arts,
                audio_graph_emb,
                cfg=pcfg,
                allow_mask=tr,
                exclude_user_ids=exclude_user_ids,
                mode=mode,
                precomputed_s1=(precomputed_s1_by_fold.get(f) if precomputed_s1_by_fold is not None else None),
            )
            if f == 0:
                k_out = int(tgt_f.svd_target.shape[1])
                Z_oof = np.zeros((n_items, k_out), dtype=np.float32)

            head = _make_head(f)
            head.fit(
                audio_distill_X,
                tgt_f.svd_target,
                allow_mask=tr,
                target_mask=tgt_f.target_mask,
                track_artist_id=arts,
            )
            pred_all_f = head.predict(audio_distill_X, apply_whitening=False)
            if f == 0:
                anchor_pred_f0 = pred_all_f
                Z_oof[te] = pred_all_f[te]
                align_cos = 1.0
            else:
                assert anchor_pred_f0 is not None
                # Fit orthogonal Procrustes STRICTLY on overlapping allowed train rows (never fold 0 or fold f test!)
                overlap_tr = (tfold != 0) & (tfold != f)
                R_f, _ = orthogonal_procrustes(
                    pred_all_f[overlap_tr].astype(np.float64),
                    anchor_pred_f0[overlap_tr].astype(np.float64),
                )
                R_f32 = R_f.astype(np.float32)
                aligned_te = _safe_l2_norm_np(pred_all_f[te] @ R_f32, axis=-1, label="procrustes aligned te")
                Z_oof[te] = aligned_te
                ov_al = _safe_l2_norm_np(pred_all_f[overlap_tr] @ R_f32, axis=-1, label="procrustes aligned ov")
                align_cos = float(np.sum(ov_al * anchor_pred_f0[overlap_tr], axis=1).mean())

            per_fold_stats.append({
                "fold": f,
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "n_active_targets": int(tgt_f.target_mask.sum()),
                "procrustes_train_overlap_cos": round(align_cos, 5),
            })

        mean_cos = None
        mean_r2 = None

    if hcfg.whiten_out:
        # Note: fold-level Z_oof is already 100% OOF; fit whitener cleanly per fold or on full OOF
        # To keep zero-leakage strict even for whitening, whiten each fold's OOF rows using a whitener
        # fitted strictly on the OTHER 4 folds' OOF predictions!
        Z_oof_w = np.zeros_like(Z_oof)
        for f in range(int(n_folds)):
            te = tfold == f
            tr = ~te
            w_f = _fit_allow_only_whitener(
                Z_oof,
                allow_mask=tr,
                k=k_out,
                eps_ratio=hcfg.whiten_eps_ratio,
                power=hcfg.whiten_power,
                seed=int(hcfg.seed) + f,
            )
            if f == 0:
                Z_oof_w[te] = _transform_safe_whitener(w_f, Z_oof[te])
                w_ref_tr_0 = _transform_safe_whitener(w_f, Z_oof)
            else:
                # Procrustes-align fold-f whitened basis onto fold-0 whitened basis using overlapping train rows
                w_all_f = _transform_safe_whitener(w_f, Z_oof)
                overlap_tr = (tfold != 0) & (tfold != f)
                Rw, _ = orthogonal_procrustes(
                    w_all_f[overlap_tr].astype(np.float64),
                    w_ref_tr_0[overlap_tr].astype(np.float64),
                )
                Z_oof_w[te] = _safe_l2_norm_np(w_all_f[te] @ Rw.astype(np.float32), axis=-1, label="whiten aligned")
    else:
        Z_oof_w = Z_oof.copy()

    _assert_finite_np(Z_oof, "dualgcn z_oof_raw")
    _assert_finite_np(Z_oof_w, "dualgcn z_oof_whitened")

    return DualGCNFoldResult(
        z_oof_raw=Z_oof,
        z_oof_whitened=Z_oof_w,
        fold_ids=tfold,
        mean_cos_5fold=round(mean_cos, 5) if mean_cos is not None else None,
        r2_5fold=round(mean_r2, 5) if mean_r2 is not None else None,
        per_fold_stats=per_fold_stats,
        strict_fold_graph=bool(strict_fold_graph),
        mode=mode,
        head_kind=hcfg.kind,
    )
