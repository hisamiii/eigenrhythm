"""Phase 6b frontier audio-CF hybrid and sequential multimodal baselines.

Includes:
  - Unsupervised catalog PCA-whitening for frozen foundation embeddings (`MuQ-MuLan`)
  - `HybridAudioEASER`: closed-form hybrid combining warm `EASE^R` + closed-form Ridge audio-to-CF
    bridge + PCA-whitened `MuQ-MuLan` local multi-facet kNN (strictly leak-free across warm,
    unseen-artist, and 0-play cold-start regimes)
  - `MultimodalHSTUNet` & `train_multimodal_hstu`: PyTorch implementation of Meta's Hierarchical
    Sequential Transduction Units (Zhai et al., ICML 2024) with pointwise SiLU relative-time
    attention, SiLU gating, PCA-whitened `MuQ-MuLan` projection, and ID-dropout residual embeddings.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.bench.baselines import EASERModel, score_frozen_knn

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Unsupervised Catalog PCA-Whitening (Anisotropy Removal for MuQ-MuLan)
# ---------------------------------------------------------------------------


def _pca_eigenbasis(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(eig_desc, V_desc)` for centered `(N, D)` float64 `Z` using fast cov+eigh when `N > 2*D`."""
    N, D = Z.shape
    denom = float(max(N - 1, 1))
    if N > D * 2:
        cov = (Z.T @ Z) / denom
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eig = np.maximum(eigvals[order], 0.0)
        V = eigvecs[:, order]
    else:
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        eig = (S**2) / denom
        V = Vt.T
    # Deterministic sign canonicalization (largest-magnitude entry positive per column)
    if V.size > 0:
        max_idx = np.argmax(np.abs(V), axis=0)
        signs = np.where(V[max_idx, np.arange(V.shape[1])] < 0.0, -1.0, 1.0)
        V = V * signs[None, :]
    return eig, V


def pca_whiten_multi_scale(
    emb: np.ndarray,
    eps_ratios: list[float] | tuple[float, ...],
    *,
    power: float = 0.5,
    n_components: int | None = None,
) -> list[np.ndarray]:
    """Compute regularized PCA-whitening across multiple `eps_ratios` using ONE shared eigendecomposition."""
    X = np.asarray(emb, dtype=np.float64)
    if X.ndim == 3:
        X = X.mean(axis=1)
    N, _D = X.shape
    if N < 2:
        out = X.astype(np.float32)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
        return [out.copy() for _ in eps_ratios]

    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    Z = X - X.mean(axis=0, keepdims=True)
    eig, V = _pca_eigenbasis(Z)
    k = len(eig) if n_components is None else max(1, min(int(n_components), len(eig)))
    Z_proj = Z @ V[:, :k]  # (N, k) computed once!
    eig_k = eig[:k]
    mean_eig = float(np.mean(eig))

    outs: list[np.ndarray] = []
    for eps_ratio in eps_ratios:
        eps = max(float(eps_ratio) * mean_eig, 1e-6)
        scale = (eig_k + eps) ** (-float(power))
        W = Z_proj * scale[None, :]
        W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
        outs.append(W.astype(np.float32))
    return outs


def pca_whiten_embeddings(
    emb: np.ndarray,
    *,
    eps_ratio: float = 0.05,
    power: float = 0.5,
    n_components: int | None = None,
) -> np.ndarray:
    """Unsupervised regularized PCA-whitening over unlabeled catalog embeddings `(N, D)`.

    Uses ZERO user labels or interaction data. Centers `emb`, whitens singular directions with
    shrinkage `eps = eps_ratio * mean(eig)` to remove hubness/anisotropy without amplifying
    trailing noise, and L2-normalizes every track vector.
    """
    return pca_whiten_multi_scale(
        emb,
        (eps_ratio,),
        power=power,
        n_components=n_components,
    )[0]


# ---------------------------------------------------------------------------
# 2. Closed-Form Hybrid Audio-EASE^R (`hybrid_audio_easer`)
# ---------------------------------------------------------------------------


@dataclass
class HybridAudioEASERConfig:
    easer_l2: float = 150.0
    ridge_l2: float = 12.0
    w_cf: float = 0.65
    w_ridge: float = 0.25
    w_knn: float = 0.15
    knn_k: int = 15
    knn_centroid_weight: float = 0.45
    ridge_cf_mix: float = 0.60  # target = (1 - mix) * X_warm + mix * norm(S_cf_warm)


class HybridAudioEASER:
    """Closed-form hybrid combining warm EASE^R + Audio-Ridge CF bridge + PCA-whitened kNN.

    Strictly leak-free:
      - EASE^R fits only on training interaction matrix `X`.
      - Audio-Ridge fits `W = (E_warm^T E_warm + lam I)^{-1} E_warm^T Y_warm^T` strictly over
        warm items (`(X > 0).sum(axis=0) > 0`), transferring both direct user taste and
        multi-user collaborative structure into PCA-whitened audio space so strictly 0-play
        and unseen-artist items receive rich, calibrated closed-form predictions.
      - Local multi-facet kNN scores directly in PCA-whitened `MuQ-MuLan` space.
    """

    def __init__(self, cfg: HybridAudioEASERConfig | None = None):
        self.cfg = cfg or HybridAudioEASERConfig()
        self.easer: EASERModel | None = None
        self.W_ridge: np.ndarray | None = None  # (D, U)
        self.cf_scale: float = 1.0
        self.warm_mask: np.ndarray | None = None

    def fit_predict(
        self,
        X_train: np.ndarray,
        audio_whitened: np.ndarray,
        *,
        precomputed_cf_scores: np.ndarray | None = None,
        train_warm_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit on `(U, N)` interaction matrix `X_train` and `(N, D)` whitened audio -> `(U, N)` scores.

        When `train_warm_mask` is supplied (strictly from training interactions), never recomputes
        `warm_mask` from eval users `X_train` and normalizes `S_cf` per user row so eval users have
        zero transductive coupling and train-warm items are never wiped to `0.0`.
        """
        Xf = np.asarray(X_train, dtype=np.float32)
        E = np.asarray(audio_whitened, dtype=np.float32)
        U, N = Xf.shape
        D = E.shape[1]

        # 1. Warm collaborative filtering scores via EASE^R
        if precomputed_cf_scores is not None:
            S_cf = np.asarray(precomputed_cf_scores, dtype=np.float32).copy()
        else:
            self.easer = EASERModel(l2_reg=self.cfg.easer_l2).fit(Xf)
            S_cf = self.easer.predict_all(Xf)

        if train_warm_mask is not None:
            warm_mask = np.asarray(train_warm_mask, dtype=bool)
            if warm_mask.shape != (N,):
                raise ValueError(f"train_warm_mask shape {warm_mask.shape} != ({N},)")
        else:
            warm_mask = (Xf > 0).sum(axis=0) > 0
        self.warm_mask = warm_mask
        # Guarantee strictly 0 CF contribution on 0-play cold items
        S_cf[:, ~warm_mask] = 0.0

        # Scale S_cf without shifting zero so 0-play items stay strictly neutral.
        # Use per-user std when `train_warm_mask` is given to guarantee 0 transductive eval-user coupling.
        warm_vals = S_cf[:, warm_mask]
        if train_warm_mask is not None:
            if warm_vals.shape[1] > 0:
                cf_row_sd = np.maximum(np.std(warm_vals, axis=1, keepdims=True), 1e-6).astype(np.float32)
                self.cf_scale = float(np.mean(cf_row_sd))
                S_cf_norm = S_cf / cf_row_sd
            else:
                self.cf_scale = 1.0
                S_cf_norm = S_cf
        else:
            cf_std = float(np.std(warm_vals)) if warm_vals.size > 0 else 1.0
            self.cf_scale = max(cf_std, 1e-6)
            S_cf_norm = S_cf / self.cf_scale

        # 2. Closed-form Audio-to-CF Ridge Bridge strictly over warm items
        warm_idx = np.where(warm_mask)[0]
        if len(warm_idx) >= 2:
            E_w = E[warm_idx]  # (N_w, D)
            # Combine direct user log1p listens + EASE^R collaborative target on warm items
            X_w = Xf[:, warm_idx]  # (U, N_w)
            x_row_sd = np.std(X_w, axis=1, keepdims=True) + 1e-6
            X_w_norm = X_w / x_row_sd

            S_w = S_cf[:, warm_idx]
            s_row_sd = np.std(S_w, axis=1, keepdims=True) + 1e-6
            S_w_norm = S_w / s_row_sd

            mix = float(self.cfg.ridge_cf_mix)
            Y_w = (1.0 - mix) * X_w_norm + mix * S_w_norm  # (U, N_w)

            # Solve (E_w^T E_w + lam I) W = E_w^T Y_w^T in float64 for numerical stability
            A = (E_w.T @ E_w).astype(np.float64)
            A[np.arange(D), np.arange(D)] += float(self.cfg.ridge_l2)
            rhs = (E_w.T @ Y_w.T).astype(np.float64)  # (D, U)
            W = np.linalg.solve(A, rhs).astype(np.float32)  # (D, U)
            self.W_ridge = W
            S_ridge = (E @ W).T  # (U, N)
        else:
            self.W_ridge = np.zeros((D, U), dtype=np.float32)
            S_ridge = np.zeros((U, N), dtype=np.float32)

        # Standardize S_ridge per user
        r_mu = S_ridge.mean(axis=1, keepdims=True)
        r_sd = S_ridge.std(axis=1, keepdims=True) + 1e-6
        S_ridge_z = (S_ridge - r_mu) / r_sd

        # 3. Local multi-facet kNN in PCA-whitened audio space
        S_knn = np.zeros((U, N), dtype=np.float32)
        for u in range(U):
            nz = np.where(Xf[u] > 0)[0]
            if len(nz) == 0:
                continue
            wt = {int(i): float(Xf[u, i]) for i in nz}
            S_knn[u] = score_frozen_knn(
                E,
                wt,
                k=self.cfg.knn_k,
                centroid_weight=self.cfg.knn_centroid_weight,
            )
        k_mu = S_knn.mean(axis=1, keepdims=True)
        k_sd = S_knn.std(axis=1, keepdims=True) + 1e-6
        S_knn_z = (S_knn - k_mu) / k_sd

        total = (
            float(self.cfg.w_cf) * S_cf_norm
            + float(self.cfg.w_ridge) * S_ridge_z
            + float(self.cfg.w_knn) * S_knn_z
        )
        return total.astype(np.float32)


def tune_hybrid_audio_easer(
    X_int_tr: np.ndarray,
    audio_whitened: np.ndarray,
    val_targets: list[set[int]],
    train_seen: list[set[int]],
    *,
    easer_l2: float = 150.0,
    seed: int = 7,
) -> tuple[HybridAudioEASERConfig, dict]:
    """Tune HybridAudioEASER hyperparameters strictly on an internal pre-cutoff validation split.

    Evaluates a small principled grid on BOTH warm `chrono_new` validation AND an internal
    15% cold-track holdout carved strictly out of `X_int_tr` so the selected config balances
    warm accuracy and 0-play cold-start generalization with ZERO test leakage.
    """
    U, N = X_int_tr.shape
    # Precompute EASE^R once for the warm internal split
    easer_warm = EASERModel(l2_reg=easer_l2).fit(X_int_tr)
    S_cf_warm = easer_warm.predict_all(X_int_tr)

    # Internal cold-track validation slice carved strictly from warm tracks in X_int_tr
    rng = np.random.default_rng(seed + 101)
    warm_all = np.where((X_int_tr > 0).sum(axis=0) > 0)[0]
    n_int_cold = max(1, int(round(len(warm_all) * 0.15)))
    int_cold_set = set(int(x) for x in rng.choice(warm_all, size=n_int_cold, replace=False))
    int_cold_arr = np.array(sorted(int_cold_set), dtype=np.int64)

    X_int_cold = X_int_tr.copy()
    X_int_cold[:, int_cold_arr] = 0.0
    easer_ic = EASERModel(l2_reg=easer_l2).fit(X_int_cold)
    S_cf_ic = easer_ic.predict_all(X_int_cold)
    ic_targets: list[set[int]] = [
        {int(i) for i in np.where(X_int_tr[u] > 0)[0] if int(i) in int_cold_set}
        for u in range(U)
    ]

    def _mean_ndcg20(scores: np.ndarray, targets: list[set[int]], cand_fn) -> float:
        vals = []
        for u, tgt in enumerate(targets):
            if not tgt:
                continue
            cands = cand_fn(u)
            if len(cands) == 0:
                continue
            sc = scores[u, cands]
            k = min(20, len(cands))
            part = np.argpartition(sc, -k)[-k:] if k < len(cands) else np.arange(len(cands))
            top = cands[part[np.argsort(sc[part])[::-1]]]
            dcg = sum(1.0 / math.log2(r + 2.0) for r, idx in enumerate(top) if int(idx) in tgt)
            idcg = sum(1.0 / math.log2(r + 2.0) for r in range(min(20, len(tgt))))
            vals.append(dcg / max(idcg, 1e-8))
        return float(np.mean(vals)) if vals else 0.0

    # First pick best ridge_l2 + ridge_cf_mix on internal cold-track validation
    best_cold_score = -1.0
    best_ridge_l2 = 12.0
    best_mix = 0.60
    cold_grid_log: dict[str, float] = {}
    for rl2 in (5.0, 15.0, 40.0):
        for rmix in (0.0, 0.50, 0.75):
            cfg = HybridAudioEASERConfig(
                easer_l2=easer_l2, ridge_l2=rl2, ridge_cf_mix=rmix,
                w_cf=0.0, w_ridge=0.65, w_knn=0.35,
            )
            sc = HybridAudioEASER(cfg).fit_predict(X_int_cold, audio_whitened, precomputed_cf_scores=S_cf_ic)
            nd = _mean_ndcg20(sc, ic_targets, lambda _u: int_cold_arr)
            cold_grid_log[f"rl2={rl2}_mix={rmix}"] = round(nd, 5)
            if nd > best_cold_score:
                best_cold_score = nd
                best_ridge_l2 = rl2
                best_mix = rmix

    # Next pick best (w_cf, w_ridge, w_knn) on warm chrono_new internal validation
    all_idx = np.arange(N, dtype=np.int64)
    unh_by_u = [
        all_idx[~np.isin(all_idx, list(train_seen[u]))] if train_seen[u] else all_idx
        for u in range(U)
    ]
    best_warm_score = -1.0
    best_weights = (0.70, 0.20, 0.10)
    warm_grid_log: dict[str, float] = {}
    for w_cf, w_r, w_k in (
        (0.80, 0.12, 0.08),
        (0.70, 0.20, 0.10),
        (0.60, 0.25, 0.15),
        (0.50, 0.30, 0.20),
    ):
        cfg = HybridAudioEASERConfig(
            easer_l2=easer_l2, ridge_l2=best_ridge_l2, ridge_cf_mix=best_mix,
            w_cf=w_cf, w_ridge=w_r, w_knn=w_k,
        )
        sc = HybridAudioEASER(cfg).fit_predict(X_int_tr, audio_whitened, precomputed_cf_scores=S_cf_warm)
        nd = _mean_ndcg20(sc, val_targets, lambda u: unh_by_u[u])
        warm_grid_log[f"cf={w_cf}_r={w_r}_k={w_k}"] = round(nd, 5)
        if nd > best_warm_score:
            best_warm_score = nd
            best_weights = (w_cf, w_r, w_k)

    best_cfg = HybridAudioEASERConfig(
        easer_l2=easer_l2,
        ridge_l2=best_ridge_l2,
        ridge_cf_mix=best_mix,
        w_cf=best_weights[0],
        w_ridge=best_weights[1],
        w_knn=best_weights[2],
    )
    return best_cfg, {
        "best_ridge_l2": best_ridge_l2,
        "best_ridge_cf_mix": best_mix,
        "best_weights": {"w_cf": best_weights[0], "w_ridge": best_weights[1], "w_knn": best_weights[2]},
        "cold_val_grid": cold_grid_log,
        "warm_val_grid": warm_grid_log,
    }


# ---------------------------------------------------------------------------
# 3. Multimodal HSTU (Meta ICML 2024: Pointwise SiLU Relative-Time Attention)
# ---------------------------------------------------------------------------


class HSTULayer(nn.Module):
    """Single Hierarchical Sequential Transduction Unit (Zhai et al., ICML 2024).

    Replaces softmax attention + separate FFN with:
      1. Unified pointwise projection `[U, V, Q, K] = split(SiLU(W_uvqk(LayerNorm(x))))`
      2. Pointwise aggregated SiLU attention with causal mask + relative position & time biases:
         `A = SiLU(Q K^T / sqrt(d_h) + RAB_pos + RAB_time) * mask / valid_len`
      3. SiLU-gated spatial aggregation: `x + Drop(W_o(LayerNorm(A V) * U))`
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        max_len: int = 50,
        n_time_buckets: int = 16,
        dropout: float = 0.20,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_len = max_len
        self.n_time_buckets = n_time_buckets

        self.in_norm = nn.LayerNorm(d_model)
        self.uvqk = nn.Linear(d_model, 4 * d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        # Relative position bias for distance (i - j) in [0, max_len - 1]
        self.rab_pos = nn.Parameter(torch.zeros(n_heads, max_len))
        # Relative log-time-gap bias for bucket in [0, n_time_buckets - 1]
        self.rab_time = nn.Parameter(torch.zeros(n_heads, n_time_buckets))

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        time_buckets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)
            pad_mask: (B, L) bool, True where position is padding
            time_buckets: (B, L, L) int64 bucket indices in `[0, n_time_buckets - 1]`
        """
        B, L, D = x.shape
        H, dh = self.n_heads, self.d_head

        h = self.in_norm(x)
        uvqk = F.silu(self.uvqk(h))  # (B, L, 4*D)
        u, v, q, k = uvqk.chunk(4, dim=-1)

        q = q.view(B, L, H, dh).transpose(1, 2)  # (B, H, L, dh)
        k = k.view(B, L, H, dh).transpose(1, 2)
        v = v.view(B, L, H, dh).transpose(1, 2)

        # Scaled dot product + relative position bias + relative time bias
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)  # (B, H, L, L)

        idx = torch.arange(L, device=x.device)
        rel_pos = (idx[:, None] - idx[None, :]).clamp(0, self.max_len - 1)  # (L, L)
        pos_bias = self.rab_pos[:, rel_pos].unsqueeze(0)  # (1, H, L, L)

        # Gather time bias: rab_time is (H, T), time_buckets is (B, L, L) -> (B, H, L, L)
        tb = time_buckets.clamp(0, self.n_time_buckets - 1)
        time_bias = self.rab_time[:, tb].permute(1, 0, 2, 3)  # (B, H, L, L)

        # Causal + key-padding mask (True = allowed)
        causal_ok = torch.tril(torch.ones((L, L), dtype=torch.bool, device=x.device))  # (L, L)
        key_ok = ~pad_mask  # (B, L)
        valid_mask = causal_ok.unsqueeze(0) & key_ok.unsqueeze(1)  # (B, L, L)

        # HSTU pointwise SiLU aggregated attention normalized by valid prefix length
        attn = F.silu(scores + pos_bias + time_bias)
        attn = attn.masked_fill(~valid_mask.unsqueeze(1), 0.0)
        denom = valid_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(1)  # (B, 1, L, 1)
        attn = attn / denom

        out = torch.matmul(attn, v)  # (B, H, L, dh)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        gated = self.attn_norm(out) * u
        return x + self.drop(self.out_proj(gated))


def compute_time_buckets(ts_mat: torch.Tensor, n_buckets: int = 16) -> torch.Tensor:
    """Map pairwise timestamp deltas `(B, L)` -> `(B, L, L)` log-minute bucket indices."""
    dt = (ts_mat.unsqueeze(2) - ts_mat.unsqueeze(1)).clamp(min=0).float()  # (B, L, L)
    # 0 -> <1m, 1 -> ~1m, 2 -> ~3m, ..., 15 -> >20 days
    buckets = torch.floor(torch.log2(1.0 + dt / 60.0)).long()
    return buckets.clamp(0, n_buckets - 1)


class MultimodalHSTUNet(nn.Module):
    """Multimodal HSTU combining frozen PCA-whitened audio projection + learnable residual IDs."""

    def __init__(
        self,
        audio_emb: np.ndarray,
        *,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 50,
        n_time_buckets: int = 16,
        dropout: float = 0.25,
        id_dropout: float = 0.35,
    ):
        super().__init__()
        N, audio_dim = audio_emb.shape
        self.n_items = N
        self.audio_dim = audio_dim
        self.d_model = d_model
        self.max_len = max_len
        self.n_time_buckets = n_time_buckets
        self.id_dropout = id_dropout

        # Index 0 is padding (all zeros), indices 1..N are catalog items
        pad_audio = np.zeros((N + 1, audio_dim), dtype=np.float32)
        pad_audio[1:] = np.asarray(audio_emb, dtype=np.float32)
        self.register_buffer("audio_table", torch.from_numpy(pad_audio))
        # Tracks which items were seen in training; cold 0-play items keep strictly 0 residual ID
        self.register_buffer("warm_mask", torch.ones(N + 1, dtype=torch.bool))
        self.warm_mask[0] = False

        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.res_id_emb = nn.Embedding(N + 1, d_model, padding_idx=0)
        nn.init.normal_(self.res_id_emb.weight, std=0.01)
        with torch.no_grad():
            self.res_id_emb.weight[0].zero_()

        self.item_norm = nn.LayerNorm(d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            HSTULayer(
                d_model=d_model,
                n_heads=n_heads,
                max_len=max_len,
                n_time_buckets=n_time_buckets,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

    def set_warm_items(self, warm_item_indices: set[int]) -> None:
        """Mark observed training items and strictly zero residual IDs for all 0-play items."""
        mask = torch.zeros(self.n_items + 1, dtype=torch.bool, device=self.warm_mask.device)
        if warm_item_indices:
            idx_t = torch.tensor(sorted(warm_item_indices), dtype=torch.long, device=mask.device) + 1
            mask[idx_t] = True
        self.warm_mask.copy_(mask)
        with torch.no_grad():
            self.res_id_emb.weight[~self.warm_mask] = 0.0

    def all_item_repr(self, *, drop_id: bool = False) -> torch.Tensor:
        """Compute normalized multimodal item representations `(N, D)` for all catalog items."""
        a = self.audio_proj(self.audio_table[1:])  # (N, D)
        r = self.res_id_emb.weight[1:] * self.warm_mask[1:].unsqueeze(-1).float()
        if drop_id and self.training and self.id_dropout > 0.0:
            keep = (torch.rand((self.n_items, 1), device=a.device) >= self.id_dropout).float()
            r = r * keep
        h = self.item_norm(a + r)
        return F.normalize(h, dim=-1)

    def encode_item_ids(self, seq_1idx: torch.Tensor, *, drop_id: bool = False) -> torch.Tensor:
        """Encode `(B, L)` 1-indexed sequence items -> `(B, L, D)` with zeroed padding."""
        a = self.audio_proj(self.audio_table[seq_1idx])  # (B, L, D)
        r = self.res_id_emb(seq_1idx) * self.warm_mask[seq_1idx].unsqueeze(-1).float()
        if drop_id and self.training and self.id_dropout > 0.0:
            keep = (torch.rand(seq_1idx.shape + (1,), device=a.device) >= self.id_dropout).float()
            r = r * keep
        h = self.item_norm(a + r)
        return h.masked_fill((seq_1idx == 0).unsqueeze(-1), 0.0)

    def encode(self, seq_1idx: torch.Tensor, ts_mat: torch.Tensor, *, drop_id: bool = False) -> torch.Tensor:
        """Run HSTU stack over `(B, L)` 1-indexed items + Unix timestamps -> normalized `(B, L, D)`."""
        B, L = seq_1idx.shape
        pos = torch.arange(L, device=seq_1idx.device).unsqueeze(0)
        x = self.encode_item_ids(seq_1idx, drop_id=drop_id) + self.pos_emb(pos)
        x = self.emb_drop(x)
        pad_mask = seq_1idx == 0
        tb = compute_time_buckets(ts_mat, n_buckets=self.n_time_buckets)
        for layer in self.layers:
            x = layer(x, pad_mask=pad_mask, time_buckets=tb)
        return F.normalize(self.out_norm(x), dim=-1)

    @torch.no_grad()
    def score_event_prefixes(
        self,
        prefixes: list[list[tuple[int, int]]],
        *,
        batch_size: int = 256,
        device: str = "cpu",
    ) -> np.ndarray:
        """Score all N catalog items given `[(ts, item_idx), ...]` prefixes -> `(M, N)` float32."""
        self.eval()
        M = len(prefixes)
        out = np.zeros((M, self.n_items), dtype=np.float32)
        if M == 0:
            return out
        H_all = self.all_item_repr(drop_id=False).to(device)  # (N, D)
        scale = self.logit_scale.exp().clamp(1.0, 30.0)

        for i0 in range(0, M, batch_size):
            batch_p = prefixes[i0 : i0 + batch_size]
            B = len(batch_p)
            seq = torch.zeros((B, self.max_len), dtype=torch.long, device=device)
            ts = torch.zeros((B, self.max_len), dtype=torch.long, device=device)
            lengths = torch.zeros(B, dtype=torch.long, device=device)
            for b, p in enumerate(batch_p):
                if not p:
                    continue
                tail = p[-self.max_len :]
                L = len(tail)
                ts[b, :L] = torch.tensor([int(t) for t, _ in tail], dtype=torch.long, device=device)
                seq[b, :L] = torch.tensor([int(x) + 1 for _, x in tail], dtype=torch.long, device=device)
                lengths[b] = L - 1
            h = self.encode(seq, ts, drop_id=False)
            last_h = h[torch.arange(B, device=device), lengths]  # (B, D)
            logits = (last_h @ H_all.T) * scale
            out[i0 : i0 + B] = logits.cpu().numpy()
        return out


def train_multimodal_hstu(
    user_event_sequences: list[list[tuple[int, int]]],
    audio_emb: np.ndarray,
    *,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    max_len: int = 50,
    n_time_buckets: int = 16,
    dropout: float = 0.25,
    id_dropout: float = 0.35,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2.0e-3,
    weight_decay: float = 2e-2,
    stride: int = 16,
    device: str = "cpu",
    seed: int = 7,
) -> MultimodalHSTUNet:
    """Train MultimodalHSTUNet strictly on timestamped training event sequences."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Track strictly observed training items so cold 0-play items keep strictly 0 residual IDs
    warm_items: set[int] = set()
    windows: list[list[tuple[int, int]]] = []
    for seq in user_event_sequences:
        if len(seq) < 3:
            continue
        clean: list[tuple[int, int]] = []
        for ts, x in seq:
            xi = int(x)
            warm_items.add(xi)
            if len(clean) >= 2 and clean[-1][1] == xi and clean[-2][1] == xi:
                continue
            clean.append((int(ts), xi))
        if len(clean) < 3:
            continue
        if len(clean) <= max_len + 1:
            windows.append(clean)
        else:
            for start in range(0, len(clean) - max_len, stride):
                windows.append(clean[start : start + max_len + 1])
            windows.append(clean[-(max_len + 1) :])

    model = MultimodalHSTUNet(
        audio_emb=audio_emb,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_len=max_len,
        n_time_buckets=n_time_buckets,
        dropout=dropout,
        id_dropout=id_dropout,
    ).to(device)
    model.set_warm_items(warm_items)
    if not windows:
        return model.cpu()

    M = len(windows)
    inp_arr = np.zeros((M, max_len), dtype=np.int64)
    ts_arr = np.zeros((M, max_len), dtype=np.int64)
    tgt_arr = np.full((M, max_len), -100, dtype=np.int64)
    for idx, w in enumerate(windows):
        x = w[:-1][-max_len:]
        y = w[1:][-max_len:]
        L = len(x)
        ts_arr[idx, :L] = np.array([t for t, _ in x], dtype=np.int64)
        inp_arr[idx, :L] = np.array([i + 1 for _, i in x], dtype=np.int64)
        sup_start = max(0, L - 12)
        tgt_arr[idx, sup_start:L] = np.array([i for _, i in y[sup_start:L]], dtype=np.int64)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, (M + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep))

    model.train()
    for ep in range(epochs):
        perm = rng.permutation(M)
        tot_loss = 0.0
        n_b = 0
        for i0 in range(0, M, batch_size):
            bi = perm[i0 : i0 + batch_size]
            xb = torch.from_numpy(inp_arr[bi]).to(device)
            tb = torch.from_numpy(ts_arr[bi]).to(device)
            yb = torch.from_numpy(tgt_arr[bi]).to(device)

            h = model.encode(xb, tb, drop_id=True)  # (B, L, D)
            valid = yb != -100
            if not valid.any():
                continue
            hv = h[valid]  # (K, D)
            yv = yb[valid]  # (K,)

            # Apply ID dropout on catalog output representations too so audio branch learns cleanly
            H_all = model.all_item_repr(drop_id=True)  # (N, D)
            scale = model.logit_scale.exp().clamp(1.0, 30.0)
            logits = (hv @ H_all.T) * scale
            loss = F.cross_entropy(logits, yv, label_smoothing=0.05)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
            n_b += 1
        if ep in (0, epochs // 2, epochs - 1):
            log.info(
                "MultimodalHSTU epoch %d/%d loss=%.4f scale=%.2f (windows=%d, warm=%d)",
                ep + 1, epochs, tot_loss / max(n_b, 1),
                float(model.logit_scale.exp().clamp(1.0, 30.0).item()),
                M, len(warm_items),
            )

    # Re-enforce strictly 0 residual IDs on 0-play items after final AdamW weight-decay step
    model.set_warm_items(warm_items)
    model.eval()
    return model.cpu()
