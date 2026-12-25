"""Instrumental Ceiling Breaker: Craft + Early-Layer Acoustics + Sub-Manifold Local ZCA (K=8).

Productionizes #873 (docs/V5_FRONTIER_RESEARCH_R2.md, Exp 12) with strict `allow_only`
zero-leakage guarantees and feature-contract enforcement (`dynamics[:, 8] == mix_db` masked):
  1. `craft_ab_dyn_40d`: Audiobox Aesthetics (`PQ/PC/CE/CU` mean+std, 8d) + `dynamicity_12d` (12d)
     + loudness-masked `dynamics_16` (`dynamics[:, 8] = 0`, 16d) + `stem_active` (4d).
  2. `mert_L0` (+ `mert_std`): early acoustic layer-0 MERT-330M tap (monotonically beats L1/L2).
  3. `omar_temp_delta`: late-minus-early temporal trajectory delta (drop/build-up arc in electronic).
  4. `SubManifoldLocalZCA` (`K=8` spherical k-means + per-cluster local regularized ZCA + allow-only
     background Gram eigendecomposition), plus static-shape XLA-compatible `SubManifoldLocalZCATorch`.

Zero-leakage invariant: `allow_mask` is strictly enforced on every fit call (and artist-disjointness
verified whenever `track_artist_id` is supplied). Disallowed rows are NEVER read during `fit()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from torch import nn

from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.whitening import PCAWhitener
from eigenrhythm.v5.dualgcn_ppr import (
    _assert_finite_np,
    _fit_allow_only_whitener,
    _safe_l2_norm_np,
    _safe_l2_norm_torch,
    _transform_safe_whitener,
    resolve_strict_artist_disjoint_allow_mask,
)

# Canonical AGENTS.md feature contract: dynamics[:, 8] = mix_db
MIX_DB_DYNAMICS_INDEX: int = 8


# ---------------------------------------------------------------------------
# Feature Extractors (Pure Audio, Loudness-Masked)
# ---------------------------------------------------------------------------


def mask_mix_db_np(
    dynamics: np.ndarray,
    *,
    mix_db_index: int = MIX_DB_DYNAMICS_INDEX,
) -> np.ndarray:
    """Zero out `dynamics[..., 8]` (`mix_db`) to enforce the loudness-invariance contract."""
    arr = np.array(dynamics, dtype=np.float32, copy=True)
    if arr.ndim < 2:
        raise ValueError(f"FAIL-CLOSED: dynamics must be >= 2D, got shape {arr.shape}")
    if arr.shape[-1] > int(mix_db_index):
        arr[..., int(mix_db_index)] = 0.0
    return arr


def extract_audiobox_8d_raw(audiobox: np.ndarray) -> np.ndarray:
    """Extract 8-d Audiobox Aesthetics `[PQ, PC, CE, CU]` mean + std across chunks."""
    ab = np.asarray(audiobox, dtype=np.float32)
    if ab.ndim == 3:
        if ab.shape[-1] != 4:
            raise ValueError(f"FAIL-CLOSED: audiobox expected last dim 4, got shape {ab.shape}")
        return np.concatenate([ab.mean(axis=1), ab.std(axis=1)], axis=1).astype(np.float32)
    if ab.ndim == 2 and ab.shape[1] == 8:
        return ab.astype(np.float32, copy=False)
    raise ValueError(f"FAIL-CLOSED: audiobox must be (N, C, 4) or (N, 8), got shape {ab.shape}")


def extract_craft_ab_dyn_40d_raw(
    audiobox: np.ndarray,
    dyn12: np.ndarray,
    dyn16: np.ndarray,
    stem_active: np.ndarray,
    *,
    mask_mix_db: bool = True,
) -> np.ndarray:
    """Assemble exact 40-d production-craft feature vector `[ab_mean(4), ab_std(4), dyn12(12), dyn16(16), sact(4)]`.

    Enforces `dynamics[:, 8] = 0.0` (`mix_db` masked) by default per AGENTS.md & Exp 12 contract.
    """
    ab8 = extract_audiobox_8d_raw(audiobox)
    n = int(ab8.shape[0])

    d12 = np.asarray(dyn12, dtype=np.float32)
    if d12.ndim == 3:
        d12 = d12.mean(axis=1)
    if d12.shape != (n, 12):
        raise ValueError(f"FAIL-CLOSED: dyn12 expected shape ({n}, 12), got {d12.shape}")

    d16 = np.asarray(dyn16, dtype=np.float32)
    if d16.ndim == 3:
        d16 = d16.mean(axis=1)
    if d16.shape != (n, 16):
        raise ValueError(f"FAIL-CLOSED: dyn16 expected shape ({n}, 16), got {d16.shape}")
    if mask_mix_db:
        d16 = mask_mix_db_np(d16, mix_db_index=MIX_DB_DYNAMICS_INDEX)

    sact = np.asarray(stem_active, dtype=np.float32)
    if sact.ndim == 3:
        sact = sact.mean(axis=1)
    if sact.shape != (n, 4):
        raise ValueError(f"FAIL-CLOSED: stem_active expected shape ({n}, 4), got {sact.shape}")

    out = np.concatenate([ab8, d12, d16, sact], axis=1).astype(np.float32)
    assert out.shape == (n, 40), f"Expected (N, 40), got {out.shape}"
    return out


def extract_fallback_craft_raw(
    *,
    dyn16: np.ndarray | None = None,
    stem_active: np.ndarray | None = None,
    trajectory: np.ndarray | None = None,
    raw_dyn: np.ndarray | None = None,
    mask_mix_db: bool = True,
) -> np.ndarray:
    """Graceful craft feature builder when Audiobox/dyn12 are absent (e.g. ug1k)."""
    parts: list[np.ndarray] = []
    if dyn16 is not None:
        d = np.asarray(dyn16, dtype=np.float32)
        if d.ndim == 3:
            d = d.mean(axis=1)
        if mask_mix_db and d.shape[-1] > MIX_DB_DYNAMICS_INDEX:
            d = mask_mix_db_np(d, mix_db_index=MIX_DB_DYNAMICS_INDEX)
        parts.append(d)
    if stem_active is not None:
        sa = np.asarray(stem_active, dtype=np.float32)
        if sa.ndim == 3:
            sa = sa.mean(axis=1)
        parts.append(sa)
    if trajectory is not None:
        tr = np.asarray(trajectory, dtype=np.float32)
        if tr.ndim == 3:
            tr = tr.mean(axis=1)
        parts.append(tr)
    if raw_dyn is not None:
        rd = np.asarray(raw_dyn, dtype=np.float32)
        if rd.ndim == 3:
            rd = rd.mean(axis=1)
        if mask_mix_db and rd.shape[-1] > MIX_DB_DYNAMICS_INDEX:
            rd = mask_mix_db_np(rd, mix_db_index=MIX_DB_DYNAMICS_INDEX)
        parts.append(rd)
    if not parts:
        raise ValueError("FAIL-CLOSED: extract_fallback_craft_raw requires at least one non-None array")
    n0 = int(parts[0].shape[0])
    if any(int(p.shape[0]) != n0 for p in parts):
        raise ValueError("FAIL-CLOSED: mismatched row counts in extract_fallback_craft_raw")
    return np.concatenate(parts, axis=1).astype(np.float32)


def extract_mert_l0_raw(mert_330m: np.ndarray, *, layer_idx: int = 0) -> np.ndarray:
    """Extract early-layer MERT-330M acoustic representation (`layer_idx=0` by default)."""
    arr = np.asarray(mert_330m, dtype=np.float32)
    if arr.ndim == 4:
        # (N, C, L, D)
        if not (0 <= int(layer_idx) < arr.shape[2]):
            raise ValueError(f"FAIL-CLOSED: layer_idx={layer_idx} out of bounds for shape {arr.shape}")
        return arr[:, :, int(layer_idx), :].mean(axis=1).astype(np.float32)
    if arr.ndim == 3:
        # (N, L, D)
        if not (0 <= int(layer_idx) < arr.shape[1]):
            raise ValueError(f"FAIL-CLOSED: layer_idx={layer_idx} out of bounds for shape {arr.shape}")
        return arr[:, int(layer_idx), :].astype(np.float32, copy=False)
    raise ValueError(f"FAIL-CLOSED: mert_330m must be 3D or 4D, got shape {arr.shape}")


def extract_mert_std_raw(mert_std: np.ndarray) -> np.ndarray:
    """Extract MERT temporal flux std `(N, D)` from `(N, C, D)` or `(N, D)`."""
    arr = np.asarray(mert_std, dtype=np.float32)
    if arr.ndim == 3:
        return arr.mean(axis=1).astype(np.float32)
    if arr.ndim == 2:
        return arr.astype(np.float32, copy=False)
    raise ValueError(f"FAIL-CLOSED: mert_std must be 2D or 3D, got shape {arr.shape}")


def extract_omar_temp_delta_raw(
    omar_temporal: np.ndarray,
    *,
    layer_idx: int = 1,
    edge_tokens: int = 2,
) -> np.ndarray:
    """Extract late-minus-early temporal trajectory delta (drop/build-up arc).

    Accepts:
      - 5D raw `omar_temporal.npy` `(N, C, K_t, L, D)` (selects mid `layer_idx=1`, averages chunks `C`)
      - 4D student sub-tokens `stream_mix_k` `(N, C, K_t, D)` (averages chunks `C`)
      - 3D pre-averaged sub-tokens `(N, K_t, D)`
    """
    arr = np.asarray(omar_temporal, dtype=np.float32)
    if arr.ndim == 5:
        if not (0 <= int(layer_idx) < arr.shape[3]):
            raise ValueError(f"FAIL-CLOSED: layer_idx={layer_idx} out of bounds for shape {arr.shape}")
        t_sub = arr[:, :, :, int(layer_idx), :].mean(axis=1)  # (N, K_t, D)
    elif arr.ndim == 4:
        t_sub = arr.mean(axis=1)  # (N, K_t, D)
    elif arr.ndim == 3:
        t_sub = arr
    else:
        raise ValueError(f"FAIL-CLOSED: omar_temporal must be 3D, 4D, or 5D, got shape {arr.shape}")

    k_t = int(t_sub.shape[1])
    if k_t < 2:
        raise ValueError(f"FAIL-CLOSED: need >= 2 temporal sub-tokens for delta, got {k_t}")
    e_tok = max(1, min(int(edge_tokens), k_t // 2))
    delta = t_sub[:, -e_tok:, :].mean(axis=1) - t_sub[:, :e_tok, :].mean(axis=1)
    return delta.astype(np.float32)


# ---------------------------------------------------------------------------
# Strict Allow-Only Craft + Early-Acoustic Whitening Pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CraftFeatureConfig:
    """Whitening configuration for craft + early-acoustic + temporal-arc views."""

    craft_k: int = 40
    craft_eps_ratio: float = 0.02
    audiobox_k: int = 8
    audiobox_eps_ratio: float = 0.02
    mert_l0_k: int = 256
    mert_l0_eps_ratio: float = 0.01
    mert_std_k: int = 256
    mert_std_eps_ratio: float = 0.01
    omar_temp_delta_k: int = 256
    omar_temp_delta_eps_ratio: float = 0.01
    mask_mix_db: bool = True
    seed: int = 7


class CraftAcousticFeaturePipeline:
    """Strictly `allow_only` fitted whitener bank for craft, MERT-L0, MERT-std, and OMAR temp delta."""

    def __init__(self, cfg: CraftFeatureConfig | None = None) -> None:
        self.cfg = cfg or CraftFeatureConfig()
        self.whiteners: dict[str, PCAWhitener] = {}
        self.fit_stats: dict[str, Any] = {}

    def _spec_for(self, name: str, d_in: int) -> tuple[int, float, int]:
        c = self.cfg
        if name == "craft_ab_dyn_40d":
            return min(int(c.craft_k), d_in), float(c.craft_eps_ratio), int(c.seed) + 40
        if name == "audiobox_8d":
            return min(int(c.audiobox_k), d_in), float(c.audiobox_eps_ratio), int(c.seed) + 41
        if name == "mert_L0":
            return min(int(c.mert_l0_k), d_in), float(c.mert_l0_eps_ratio), int(c.seed) + 20
        if name == "mert_std":
            return min(int(c.mert_std_k), d_in), float(c.mert_std_eps_ratio), int(c.seed) + 25
        if name == "omar_temp_delta":
            return min(int(c.omar_temp_delta_k), d_in), float(c.omar_temp_delta_eps_ratio), int(c.seed) + 32
        return min(int(c.craft_k), d_in), float(c.craft_eps_ratio), int(c.seed) + 50

    def fit(
        self,
        raw_features: Mapping[str, np.ndarray],
        *,
        allow_mask: np.ndarray,
        track_artist_id: np.ndarray | None = None,
    ) -> "CraftAcousticFeaturePipeline":
        """Fit per-view `PCAWhitener` strictly on `allow_mask` (NEVER reads `~allow_mask` rows)."""
        if not raw_features:
            raise ValueError("FAIL-CLOSED: raw_features must be non-empty")
        first = next(iter(raw_features.values()))
        n_items = int(first.shape[0])
        if track_artist_id is not None:
            am, _, _ = resolve_strict_artist_disjoint_allow_mask(n_items, track_artist_id, allow_mask=allow_mask)
        else:
            am = np.asarray(allow_mask, dtype=bool).reshape(-1)
            if am.shape != (n_items,):
                raise ValueError(f"FAIL-CLOSED: allow_mask shape {am.shape} != ({n_items},)")
        if int(am.sum()) < 3:
            raise ValueError(f"FAIL-CLOSED: need >= 3 allowed rows, got {int(am.sum())}")

        self.whiteners.clear()
        self.fit_stats = {"n_fit": int(am.sum()), "views": {}}
        for name, arr in raw_features.items():
            if int(arr.shape[0]) != n_items or arr.ndim != 2:
                raise ValueError(f"FAIL-CLOSED: view {name!r} expected 2D shape ({n_items}, D), got {arr.shape}")
            k_v, eps_v, seed_v = self._spec_for(name, int(arr.shape[1]))
            w = _fit_allow_only_whitener(
                arr,
                allow_mask=am,
                k=k_v,
                eps_ratio=eps_v,
                power=0.50,
                seed=seed_v,
            )
            self.whiteners[name] = w
            self.fit_stats["views"][name] = {"d_in": int(arr.shape[1]), "k_out": int(w.k), "eps_ratio": eps_v}
        return self

    def transform(self, raw_features: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Transform raw feature dict into whitened float32 unit vectors (zero-norm safe, NaN fail-closed)."""
        if not self.whiteners:
            raise RuntimeError("CraftAcousticFeaturePipeline must be fit before transform()")
        out: dict[str, np.ndarray] = {}
        for name, w in self.whiteners.items():
            if name not in raw_features:
                raise KeyError(f"FAIL-CLOSED: missing feature {name!r} in transform()")
            out[name] = _transform_safe_whitener(w, raw_features[name])
        return out


# ---------------------------------------------------------------------------
# Strict Allow-Only Background-Gram Woodbury/Cholesky Ridge Scorer
# ---------------------------------------------------------------------------


def precompute_allow_only_gram_eig(
    E: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(E_rot, eigvals, eigvecs)` with background Gram `G_all` fit STRICTLY on `allow_mask`.

    When `allow_mask` is provided, `G_all = E[allow]^T E[allow] / N_allow` never reads `E[~allow]`.
    """
    arr = np.asarray(E, dtype=np.float32)
    _assert_finite_np(arr, "gram E")
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool).reshape(-1)
        if am.shape != (arr.shape[0],) or int(am.sum()) < 2:
            raise ValueError("FAIL-CLOSED: invalid allow_mask for background Gram")
        E_fit = arr[am].astype(np.float64)
    else:
        E_fit = arr.astype(np.float64)
    G = (E_fit.T @ E_fit) / float(max(E_fit.shape[0], 1))
    G = 0.5 * (G + G.T)
    ev, V = np.linalg.eigh(G)
    ev = np.maximum(ev, 0.0).astype(np.float64)
    E_rot = (arr.astype(np.float64) @ V).astype(np.float32)
    return E_rot, ev, V.astype(np.float64)


def woodbury_bg_ridge_scores(
    E_rot: np.ndarray,
    eigvals: np.ndarray,
    user_items: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 10.0,
    bg: float = 3.0,
    weight_mode: str = "mean_norm",
    zscore_output: bool = True,
) -> np.ndarray:
    """Exact closed-form background-Gram Ridge (auto primal DxD vs dual LxL) with zero leakage."""
    if weight_mode not in ("log1p", "mean_norm"):
        raise ValueError(f"weight_mode must be 'log1p' or 'mean_norm', got {weight_mode!r}")
    n_items, d = E_rot.shape
    n_users = len(user_items)
    W_all = np.zeros((n_users, d), dtype=np.float32)
    ev = np.asarray(eigvals, dtype=np.float64)

    for ui, (idxs, wts) in enumerate(user_items):
        idxs_a = np.asarray(idxs, dtype=np.int64)
        L = int(idxs_a.size)
        if L == 0:
            continue
        raw_w = np.asarray(wts, dtype=np.float64)
        if weight_mode == "log1p":
            w = np.maximum(np.log1p(np.maximum(raw_w, 0.0)), 1e-4)
            scale_l = max(float(w.sum()), 1.0)
        else:
            w = np.maximum(raw_w, 1e-4)
            w = w / (float(w.mean()) + 1e-8)
            scale_l = float(L)

        b_diag = float(bg) * scale_l * ev + max(float(lam), 1e-6)
        X = E_rot[idxs_a].astype(np.float64, copy=False)
        if L <= d:
            b_inv = 1.0 / b_diag
            U = X * b_inv[None, :]
            M = U @ X.T
            M[np.diag_indices_from(M)] += 1.0 / w
            cf = cho_factor(M, lower=True, check_finite=False)
            alpha = cho_solve(cf, np.ones(L, dtype=np.float64), check_finite=False)
            W_all[ui] = (U.T @ alpha).astype(np.float32)
        else:
            Xw = X * w[:, None]
            A = Xw.T @ X
            A[np.diag_indices(d)] += b_diag
            cf = cho_factor(A, lower=True, check_finite=False)
            W_all[ui] = cho_solve(cf, Xw.sum(axis=0), check_finite=False).astype(np.float32)

    scores = (W_all @ E_rot.T).astype(np.float32)
    _assert_finite_np(scores, "woodbury_bg_ridge_scores")
    if zscore_output:
        scores = zscore_rows(scores).astype(np.float32)
    return scores


# ---------------------------------------------------------------------------
# Unsupervised Sub-Manifold Local ZCA (K=8, Strictly Fit on `allow_only`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubManifoldLocalZCAConfig:
    """Configuration for unsupervised audio-only Sub-Manifold Local ZCA (`K=8`)."""

    n_clusters: int = 8
    k_local: int = 128
    eps_ratio: float = 0.02
    power: float = 0.50
    kmeans_iters: int = 15
    soft_temp: float = 6.0
    min_cluster_size: int = 50
    ridge_lam: float = 12.0
    ridge_bg: float = 3.0
    seed: int = 7

    def __post_init__(self) -> None:
        if self.n_clusters < 1 or self.k_local < 1 or self.kmeans_iters < 1:
            raise ValueError("n_clusters, k_local, and kmeans_iters must be >= 1")
        if not math.isfinite(self.eps_ratio) or self.eps_ratio <= 0.0:
            raise ValueError(f"eps_ratio must be finite and > 0, got {self.eps_ratio}")
        if not math.isfinite(self.soft_temp) or self.soft_temp <= 0.0:
            raise ValueError(f"soft_temp must be finite and > 0, got {self.soft_temp}")
        if self.min_cluster_size < 3:
            raise ValueError(f"min_cluster_size must be >= 3, got {self.min_cluster_size}")


class SubManifoldLocalZCATorch(nn.Module):
    """Static-shape XLA-compatible PyTorch transform for fitted `SubManifoldLocalZCA`.

    Maps `(B, D)` -> `(z_local: (B, K, k_local), soft_w: (B, K))` with zero dynamic loops,
    zero host sync, `bf16` safety, and zero-norm input preservation.
    """

    def __init__(
        self,
        centroids: np.ndarray,
        means: np.ndarray,
        proj_mats: np.ndarray,
        active_mask: np.ndarray,
        *,
        soft_temp: float = 6.0,
    ) -> None:
        super().__init__()
        self.soft_temp = float(soft_temp)
        self.register_buffer("centroids", torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32)))
        self.register_buffer("means", torch.from_numpy(np.ascontiguousarray(means, dtype=np.float32)))
        self.register_buffer("proj_mats", torch.from_numpy(np.ascontiguousarray(proj_mats, dtype=np.float32)))
        self.register_buffer("active_mask", torch.from_numpy(np.ascontiguousarray(active_mask, dtype=bool)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape transform `(B, D) -> (z_local: (B, K, k_local), soft_w: (B, K))`."""
        x_f = x.float()
        has_norm = x_f.norm(dim=-1, keepdim=True) > 1e-6  # (B, 1)
        x_n = _safe_l2_norm_torch(x_f, dim=-1, eps=1e-6)  # (B, D)

        # Soft cluster membership masked strictly to active clusters
        logits = self.soft_temp * torch.matmul(x_n, self.centroids.float().t())  # (B, K)
        logits = logits.masked_fill(~self.active_mask.unsqueeze(0), -1e4)
        soft_w = torch.softmax(logits, dim=-1)
        # Zero-norm rows receive uniform distribution over active clusters
        unif = self.active_mask.float().unsqueeze(0)
        unif = unif / unif.sum(dim=-1, keepdim=True).clamp_min(1.0)
        soft_w = torch.where(has_norm, soft_w, unif)

        # Batched local whitening projection: (B, 1, D) - (1, K, D) -> (B, K, D) @ (K, D, k_local) -> (B, K, k_local)
        xc = x_n.unsqueeze(1) - self.means.float().unsqueeze(0)
        z_raw = torch.einsum("bkd,kdo->bko", xc, self.proj_mats.float())
        z_loc = _safe_l2_norm_torch(z_raw, dim=-1, eps=1e-6)
        z_loc = z_loc * self.active_mask.float().view(1, -1, 1)
        z_loc = torch.where(has_norm.unsqueeze(-1), z_loc, torch.zeros_like(z_loc))
        return z_loc.to(dtype=x.dtype), soft_w.to(dtype=x.dtype)


class SubManifoldLocalZCA:
    """Unsupervised `K=8` spherical k-means + local ZCA whitener strictly fit on `allow_only` catalog.

    Zero-leakage guarantee: centroids, cluster assignments, local `PCAWhitener`s, AND per-cluster
    background Gram matrices `G_c` are fitted EXCLUSIVELY on `E_base[allow_mask]`.
    """

    def __init__(self, cfg: SubManifoldLocalZCAConfig | None = None) -> None:
        self.cfg = cfg or SubManifoldLocalZCAConfig()
        self.centroids: np.ndarray | None = None            # (K, D) float32
        self.active_clusters: list[int] = []
        self.whiteners: dict[int, PCAWhitener] = {}
        self.gram_eigvecs: dict[int, np.ndarray] = {}       # (k_c, k_c) float64
        self.gram_eigvals: dict[int, np.ndarray] = {}       # (k_c,) float64
        self.fit_stats: dict[str, Any] = {}

    def fit(
        self,
        E_base: np.ndarray,
        *,
        allow_mask: np.ndarray,
        track_artist_id: np.ndarray | None = None,
    ) -> "SubManifoldLocalZCA":
        """Fit spherical k-means + per-cluster local ZCA + allow-only Grams strictly on `allow_mask`."""
        n_items = int(E_base.shape[0])
        if E_base.ndim != 2:
            raise ValueError(f"FAIL-CLOSED: E_base must be 2D, got shape {E_base.shape}")
        if track_artist_id is not None:
            am, _, _ = resolve_strict_artist_disjoint_allow_mask(n_items, track_artist_id, allow_mask=allow_mask)
        else:
            am = np.asarray(allow_mask, dtype=bool).reshape(-1)
            if am.shape != (n_items,):
                raise ValueError(f"FAIL-CLOSED: allow_mask shape {am.shape} != ({n_items},)")

        # Strictly slice ONLY allowed rows! Disallowed rows are NEVER read!
        X_allow = _safe_l2_norm_np(E_base[am], axis=-1, label="local_zca E_base[allow_mask]")
        n_allow, d = X_allow.shape
        k_req = int(self.cfg.n_clusters)
        if n_allow < max(k_req, 4):
            raise ValueError(f"FAIL-CLOSED: need >= max(n_clusters={k_req}, 4) allowed rows, got {n_allow}")

        rng = np.random.default_rng(int(self.cfg.seed))
        init_idx = rng.choice(n_allow, size=k_req, replace=False)
        centroids = X_allow[init_idx].copy()
        labels = np.zeros(n_allow, dtype=np.int64)

        for _ in range(int(self.cfg.kmeans_iters)):
            sims = X_allow @ centroids.T
            labels = np.argmax(sims, axis=1)
            for c in range(k_req):
                m = labels == c
                if bool(np.any(m)):
                    centroids[c] = _safe_l2_norm_np(X_allow[m].mean(axis=0, keepdims=True), axis=-1, label="centroid")[0]
                else:
                    # Deterministic empty-cluster re-seed to point with minimum max-similarity
                    farthest = int(np.argmin(sims.max(axis=1)))
                    centroids[c] = X_allow[farthest]

        # Final assignment after last centroid update
        labels = np.argmax(X_allow @ centroids.T, axis=1)

        self.centroids = centroids.astype(np.float32)
        self.active_clusters = []
        self.whiteners.clear()
        self.gram_eigvecs.clear()
        self.gram_eigvals.clear()

        min_sz = min(int(self.cfg.min_cluster_size), max(3, n_allow // (2 * k_req)))
        cluster_sizes: list[int] = []
        for c in range(k_req):
            m = labels == c
            cnt = int(m.sum())
            cluster_sizes.append(cnt)
            if cnt < min_sz:
                continue
            Xc = X_allow[m]
            w_c = _fit_allow_only_whitener(
                Xc,
                allow_mask=np.ones(cnt, dtype=bool),
                k=min(int(self.cfg.k_local), d, cnt - 2),
                eps_ratio=float(self.cfg.eps_ratio),
                power=float(self.cfg.power),
                seed=int(self.cfg.seed) + c,
            )
            # Fit background Gram STRICTLY on allowed catalog rows transformed by w_c!
            E_allow_loc = _transform_safe_whitener(w_c, X_allow)
            _, ev_c, V_c = precompute_allow_only_gram_eig(E_allow_loc, allow_mask=None)
            self.active_clusters.append(c)
            self.whiteners[c] = w_c
            self.gram_eigvecs[c] = V_c
            self.gram_eigvals[c] = ev_c

        if not self.active_clusters:
            # Fallback to single global cluster on X_allow (still strictly allow_only!)
            w_g = _fit_allow_only_whitener(
                X_allow,
                allow_mask=np.ones(n_allow, dtype=bool),
                k=min(int(self.cfg.k_local), d, n_allow - 2),
                eps_ratio=float(self.cfg.eps_ratio),
                power=float(self.cfg.power),
                seed=int(self.cfg.seed),
            )
            E_allow_loc = _transform_safe_whitener(w_g, X_allow)
            _, ev_g, V_g = precompute_allow_only_gram_eig(E_allow_loc, allow_mask=None)
            self.active_clusters = [0]
            self.whiteners[0] = w_g
            self.gram_eigvecs[0] = V_g
            self.gram_eigvals[0] = ev_g

        self.fit_stats = {
            "n_allow": n_allow,
            "d_in": d,
            "n_clusters_requested": k_req,
            "n_clusters_active": len(self.active_clusters),
            "effective_min_cluster_size": min_sz,
            "cluster_sizes": cluster_sizes,
            "cluster_k_dims": {c: int(self.whiteners[c].k) for c in self.active_clusters},
        }
        return self

    def soft_membership(self, E_base: np.ndarray) -> np.ndarray:
        """Compute soft cluster weights `(N, K_active)` over active clusters (zero-norm safe)."""
        if self.centroids is None or not self.active_clusters:
            raise RuntimeError("SubManifoldLocalZCA must be fit before soft_membership()")
        X = _safe_l2_norm_np(E_base, axis=-1, label="local_zca soft_membership E_base")
        act_cents = self.centroids[self.active_clusters]  # (K_act, D)
        logits = float(self.cfg.soft_temp) * (X @ act_cents.T).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        zero_rows = np.linalg.norm(X, axis=-1) <= 1e-8
        if bool(np.any(zero_rows)):
            w[zero_rows] = 1.0 / float(len(self.active_clusters))
        return w.astype(np.float32)

    def transform_cluster_embeddings(self, E_base: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Return `(cluster_embeddings_list, soft_weights)` for all active clusters."""
        if self.centroids is None or not self.active_clusters:
            raise RuntimeError("SubManifoldLocalZCA must be fit before transform_cluster_embeddings()")
        X = _safe_l2_norm_np(E_base, axis=-1, label="local_zca transform E_base")
        soft_w = self.soft_membership(X)
        embs = [_transform_safe_whitener(self.whiteners[c], X) for c in self.active_clusters]
        return embs, soft_w

    def score_users(
        self,
        E_base: np.ndarray,
        user_items: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        lam: float | None = None,
        bg: float | None = None,
        weight_mode: str = "mean_norm",
    ) -> np.ndarray:
        """Score users via soft-blended per-cluster local-ZCA background-Gram Ridge (zero leakage)."""
        if self.centroids is None or not self.active_clusters:
            raise RuntimeError("SubManifoldLocalZCA must be fit before score_users()")
        X = _safe_l2_norm_np(E_base, axis=-1, label="local_zca score_users E_base")
        soft_w = self.soft_membership(X)  # (N, K_act)
        n_items = int(X.shape[0])
        n_users = len(user_items)
        lam_eff = float(self.cfg.ridge_lam if lam is None else lam)
        bg_eff = float(self.cfg.ridge_bg if bg is None else bg)

        out = np.zeros((n_users, n_items), dtype=np.float32)
        for pos, c in enumerate(self.active_clusters):
            E_loc = _transform_safe_whitener(self.whiteners[c], X)
            E_rot = (E_loc.astype(np.float64) @ self.gram_eigvecs[c]).astype(np.float32)
            sc_c = woodbury_bg_ridge_scores(
                E_rot,
                self.gram_eigvals[c],
                user_items,
                lam=lam_eff,
                bg=bg_eff,
                weight_mode=weight_mode,
                zscore_output=True,
            )
            out += sc_c * soft_w[:, pos][None, :]
        out = zscore_rows(out).astype(np.float32)
        _assert_finite_np(out, "local_zca score_users output")
        return out

    def to_torch_module(self) -> SubManifoldLocalZCATorch:
        """Export fitted local ZCA bank to static-shape XLA-compatible `SubManifoldLocalZCATorch`."""
        if self.centroids is None or not self.active_clusters:
            raise RuntimeError("SubManifoldLocalZCA must be fit before to_torch_module()")
        K, D = self.centroids.shape
        k_pad = max(int(self.whiteners[c].k) for c in self.active_clusters)
        means = np.zeros((K, D), dtype=np.float32)
        proj_mats = np.zeros((K, D, k_pad), dtype=np.float32)
        active_mask = np.zeros((K,), dtype=bool)
        for c in self.active_clusters:
            w = self.whiteners[c]
            active_mask[c] = True
            means[c] = w.mean.reshape(-1).astype(np.float32)
            proj_c = (w.components * w.inv_scale).astype(np.float32)  # (D, k_c)
            proj_mats[c, :, : proj_c.shape[1]] = proj_c
        return SubManifoldLocalZCATorch(
            centroids=self.centroids,
            means=means,
            proj_mats=proj_mats,
            active_mask=active_mask,
            soft_temp=self.cfg.soft_temp,
        )
