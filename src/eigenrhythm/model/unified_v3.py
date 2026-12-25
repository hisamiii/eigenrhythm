"""Phase 6e Unified Single Architecture (`EigenRhythmUnifiedV3`) & Attentive-Stats Multi-Teacher CF Projector.

Eliminates the Phase 6c Head A vs Head B split into ONE single unified architecture:
  1. `build_temporal_stats_embedding`: Unsupervised `[mean(h_t), std(h_t), mean(|dh|), max(|dh|)]`
     temporal statistics pooling + PCA whitening (with loudness-clean `drop_pc1=True` where needed).
  2. `AttentiveStatsCFProjector`: Learned multi-query Attentive Statistics Pooling over multi-teacher
     whitened audio views (`MuQ-MuLan`, `CLAP-music`, `MERT-v1-330M`, `OMAR-RQ`, `4-stems`, `dynamics`),
     trained with SigLIP + symmetric InfoNCE + spectral PPMI-SVD target alignment + acoustic geometry
     preservation. At inference time takes **100% raw audio embeddings ONLY** (zero CF lookup,
     zero play counts, zero artist IDs).
  3. `EigenRhythmUnifiedV3`: ONE unified closed-form scoring architecture combining:
       - Artist-balanced, ACT-R recency-weighted Precision-Whitened Ridge (`global AUC + cold top-20`)
       - Multi-scale local neighborhood Soft-OR (`k=(5, 15)`) with optional CSLS hubness contrast
         (`chrono_new + long_tail + zero_play_cold_start`)
       - Optional bounded concave dynamicity bonus (passes `diagnostics.check_auxiliary_bounds`)
       - Optional leak-free embedding-level Leave-One-Out Pure-Audio Artist-Centroid Coherence
         (zero play counts, zero CF, zero single-track variance bias; `beta` tuned on internal val)
       - Unified exponential-recency session-next adaptation for Regime 4.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.bench.frontier_models import pca_whiten_embeddings
from eigenrhythm.model.heads_v2 import score_concave_dynamicity_ridge, zscore_rows
from eigenrhythm.model.whitening import PCAWhitener

# ---------------------------------------------------------------------------
# 1. Unsupervised Temporal-Statistics Pooling & Embedding-Level LOO Centroids
# ---------------------------------------------------------------------------


def build_temporal_stats_embedding(
    seq_emb: np.ndarray,
    *,
    k: int = 512,
    eps_ratio: float = 0.005,
    drop_pc1: bool = False,
    seed: int = 7,
    allow_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pool `(N, T, D)` temporal/section embeddings via `[mean, std, mean|diff|, max|diff|]` + PCA whitening.

    When `allow_mask` is supplied (P0-7 zero-leakage), PCA whitening is fit strictly on
    `allow_mask == True` rows and applied inductively to all `N` rows.
    """
    arr = np.asarray(seq_emb, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (N, T, D) array, got shape {arr.shape}")
    N, T, _D = arr.shape
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    unit = arr / np.maximum(norms, 1e-8)

    mu = unit.mean(axis=1)
    sd = unit.std(axis=1)
    if T >= 2:
        diff = np.abs(unit[:, 1:, :] - unit[:, :-1, :])
        d_mean = diff.mean(axis=1)
        d_max = diff.max(axis=1)
    else:
        d_mean = np.zeros_like(mu)
        d_max = np.zeros_like(mu)

    feats = np.concatenate([mu, sd, d_mean, d_max], axis=1)  # (N, 4*D)
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (N,):
            raise ValueError(f"allow_mask shape {am.shape} != ({N},)")
        fit_feats = feats[am]
        n_fit = int(fit_feats.shape[0])
        k_eff = min(int(k), feats.shape[1] - (1 if drop_pc1 else 0), max(n_fit - 2, 1))
        fit_f64 = fit_feats.astype(np.float64)
        xc = fit_f64 - fit_f64.mean(axis=0, keepdims=True)
        mean_eig = float(np.sum(xc * xc) / max((n_fit - 1) * feats.shape[1], 1))
        lam = max(float(eps_ratio) * mean_eig, 1e-7)
        w = PCAWhitener.fit(fit_feats, k=k_eff, lam=lam, power=0.5, drop_pc1=drop_pc1, seed=seed)
        return w.transform(feats, l2_norm=True)
    k_eff = min(int(k), feats.shape[1], max(N - 2, 1))
    if drop_pc1:
        # Audit3 P0-1: Scale `lam` by `mean_eig` (not absolute eps_ratio) for cone-scale invariance
        f64 = feats.astype(np.float64)
        xc = f64 - f64.mean(axis=0, keepdims=True)
        mean_eig = float(np.sum(xc * xc) / max((N - 1) * feats.shape[1], 1))
        lam = max(float(eps_ratio) * mean_eig, 1e-7)
        w = PCAWhitener.fit(feats, k=k_eff, lam=lam, power=0.5, drop_pc1=True, seed=seed)
        return w.transform(feats, l2_norm=True)
    return pca_whiten_embeddings(feats, eps_ratio=eps_ratio, power=0.5, n_components=k_eff)


def make_loo_artist_embeddings(
    emb: np.ndarray,
    track_artist_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly unit-norm leave-one-out artist audio centroids (ZERO play counts, ZERO CF!).

    For every track `i` whose artist has `>= 2` tracks in the catalog, computes:
        `c_loo(i) = normalize(sum_{j != i, artist(j) == artist(i)} emb[j])`
    For single-track artists (`count == 1`), `c_loo(i) = normalize(emb[i])`, keeping exact
    unit-norm parity so multi-track vs single-track artists suffer ZERO variance or count bias.
    """
    arr = np.asarray(emb, dtype=np.float64)
    _N, D = arr.shape
    arts = np.asarray(track_artist_id, dtype=np.int64)
    uniq, inv, cnts = np.unique(arts, return_inverse=True, return_counts=True)
    A = len(uniq)
    art_sum = np.zeros((A, D), dtype=np.float64)
    np.add.at(art_sum, inv, arr)
    has_multi = cnts[inv] >= 2
    loo = np.where(has_multi[:, None], art_sum[inv] - arr, arr)
    norms = np.linalg.norm(loo, axis=1, keepdims=True)
    # Safe fallback to self if opposite vectors cancelled
    loo = np.where(norms > 1e-6, loo / np.maximum(norms, 1e-8), arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8))
    return loo.astype(np.float32), has_multi


# ---------------------------------------------------------------------------
# 2. Attentive-Statistics Multi-Teacher SigLIP + InfoNCE + SVD CF Projector
# ---------------------------------------------------------------------------


class MultiQueryAttentiveStatsPool(nn.Module):
    """Bitter-Lesson multi-query Attentive Statistics Pooling over multi-teacher / temporal tokens.

    Given `H: (B, T, D_tok)`, learns `Q` query vectors that attend over tokens `t=1..T` and output
    concatenated attention-weighted means AND standard deviations `[mu_q, sigma_q]` so the model
    discovers dynamicity, contrast, and unnamed structural/vibe axes end-to-end.
    """

    def __init__(self, d_tok: int = 192, n_queries: int = 4):
        super().__init__()
        self.d_tok = int(d_tok)
        self.n_queries = int(n_queries)
        self.queries = nn.Parameter(torch.randn(n_queries, d_tok) / math.sqrt(d_tok))
        self.key_proj = nn.Linear(d_tok, d_tok, bias=False)
        self.val_proj = nn.Linear(d_tok, d_tok, bias=False)
        self.norm = nn.LayerNorm(d_tok)
        self.out_dim = 2 * n_queries * d_tok

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, T, D_tok)
        h = self.norm(tokens)
        k = self.key_proj(h)  # (B, T, D)
        v = self.val_proj(h)  # (B, T, D)
        att_logits = torch.einsum("qd,btd->bqt", self.queries, k) / math.sqrt(self.d_tok)
        att_w = torch.softmax(att_logits, dim=-1)  # (B, Q, T)
        mu = torch.einsum("bqt,btd->bqd", att_w, v)  # (B, Q, D)
        diff_sq = (v.unsqueeze(1) - mu.unsqueeze(2)).pow(2)  # (B, Q, T, D)
        var = torch.einsum("bqt,bqtd->bqd", att_w, diff_sq).clamp(min=1e-5)
        sd = torch.sqrt(var)
        return torch.cat([mu, sd], dim=-1).reshape(tokens.shape[0], self.out_dim)


class AttentiveStatsCFProjector(nn.Module):
    """Audio-only multi-teacher CF projector using Multi-Query Attentive Statistics Pooling.

    At inference time consumes ONLY raw whitened audio views (zero CF lookup, zero play counts,
    zero artist IDs). Anchors residually to a learnable blend of primary audio views so 0-play
    and rare long-tail tracks preserve crisp acoustic geometry.
    """

    def __init__(
        self,
        view_dims: list[int],
        *,
        anchor_indices: tuple[int, ...] = (0, 1),
        proj_dim: int = 384,
        d_tok: int = 192,
        n_queries: int = 4,
        hidden_dim: int = 512,
        svd_dim: int = 0,
        dropout: float = 0.28,
    ):
        super().__init__()
        self.view_dims = [int(d) for d in view_dims]
        self.n_views = len(self.view_dims)
        self.anchor_indices = tuple(int(i) for i in anchor_indices if 0 <= int(i) < self.n_views)
        if not self.anchor_indices:
            self.anchor_indices = (0,)
        self.proj_dim = int(proj_dim)
        self.svd_dim = int(svd_dim)

        # Project every audio view into a shared token space + learned view-type embeddings
        self.view_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d_tok), nn.LayerNorm(d_tok), nn.GELU())
            for d in self.view_dims
        ])
        self.view_type_emb = nn.Parameter(torch.randn(1, self.n_views, d_tok) * 0.02)
        self.att_stats = MultiQueryAttentiveStatsPool(d_tok=d_tok, n_queries=n_queries)

        # Anchor skip path (projects each primary teacher view to `proj_dim` with learnable softmax blend)
        self.anchor_projs = nn.ModuleList([
            nn.Identity() if self.view_dims[idx] == proj_dim else nn.Linear(self.view_dims[idx], proj_dim, bias=False)
            for idx in self.anchor_indices
        ])
        self.anchor_logits = nn.Parameter(torch.zeros(len(self.anchor_indices)))

        # Residual fusion MLP consuming both attentive-stats summary AND direct concatenated views
        cat_dim = sum(self.view_dims)
        in_mlp = self.att_stats.out_dim + cat_dim
        self.in_drop = nn.Dropout(dropout)
        self.delta_mlp = nn.Sequential(
            nn.Linear(in_mlp, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, proj_dim),
        )
        nn.init.normal_(self.delta_mlp[-1].weight, std=0.015)
        nn.init.zeros_(self.delta_mlp[-1].bias)

        self.delta_scale = nn.Parameter(torch.tensor(0.65))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-2.5))

        # Optional auxiliary spectral PPMI-SVD alignment head (training-only!)
        self.svd_head = nn.Linear(proj_dim, svd_dim, bias=False) if svd_dim > 0 else None

    def forward(
        self,
        views: list[torch.Tensor],
        *,
        noise_std: float = 0.0,
    ) -> torch.Tensor:
        if len(views) != self.n_views:
            raise ValueError(f"Expected {self.n_views} views, got {len(views)}")

        proc_views: list[torch.Tensor] = []
        for vi, t in enumerate(views):
            row_norm = t.detach().norm(dim=-1, keepdim=True)
            nonzero = row_norm > 1e-6
            if self.training and noise_std > 0.0:
                # Calibrated relative Gaussian jitter (strictly SNR <= noise_std <= 0.25 for any dim D!)
                # Preserve exact zero rows (e.g. silent stems) instead of projecting noise to random unit vectors.
                active = t.detach()[nonzero.squeeze(-1)]
                t_sd = active.std().clamp(min=1e-4) if active.numel() >= 2 else t.detach().std().clamp(min=1e-4)
                t_j = t + (float(noise_std) * t_sd) * torch.randn_like(t)
                if t.shape[-1] >= 32:
                    t_j = F.normalize(t_j, dim=-1)
                t_j = torch.where(nonzero, t_j, torch.zeros_like(t))
                proc_views.append(t_j)
            else:
                proc_views.append(t)

        # Learnable skip anchor over primary audio teachers
        aw = torch.softmax(self.anchor_logits, dim=0)
        base = None
        for k_i, idx in enumerate(self.anchor_indices):
            ak = F.normalize(self.anchor_projs[k_i](proc_views[idx]), dim=-1)
            base = aw[k_i] * ak if base is None else (base + aw[k_i] * ak)
        base = F.normalize(base, dim=-1)

        # Multi-query attentive statistics pooling across view tokens
        toks = torch.stack([self.view_projs[vi](proc_views[vi]) for vi in range(self.n_views)], dim=1)
        toks = toks + self.view_type_emb
        stats = self.att_stats(toks)

        # Balance block L2 norms (1:1 energy across `stats` and each active direct view, keeping zero rows 0)
        stats_bal = F.normalize(stats, dim=-1)
        views_bal = [
            torch.where(v.detach().norm(dim=-1, keepdim=True) > 1e-6, F.normalize(v, dim=-1), torch.zeros_like(v))
            for v in proc_views
        ]
        x_all = torch.cat([stats_bal, *views_bal], dim=-1)
        delta = self.delta_mlp(self.in_drop(x_all))
        return F.normalize(base + self.delta_scale.clamp(0.0, 2.0) * delta, dim=-1)


def train_attentive_stats_cf_projector(
    views: list[np.ndarray],
    pairs: np.ndarray,
    weights: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    anchor_indices: tuple[int, ...] = (0, 1),
    svd_target: np.ndarray | None = None,
    svd_mask: np.ndarray | None = None,
    neg_pairs: np.ndarray | None = None,
    neg_weights: np.ndarray | None = None,
    neg_pair_weight: float = 0.0,
    neg_margin: float = 0.0,
    neg_batch_size: int | None = None,
    proj_dim: int = 384,
    steps: int = 900,
    batch_size: int = 384,
    lr: float = 1.5e-3,
    geo_weight: float = 0.35,
    svd_weight: float = 0.25,
    noise_std: float = 0.12,
    device: str = "cpu",
    seed: int = 7,
) -> tuple[AttentiveStatsCFProjector, np.ndarray]:
    """Train `AttentiveStatsCFProjector` on cross-artist co-listening pairs + optional spectral SVD targets.

    At inference time projects ALL `N` catalog tracks **100% from raw audio views** (zero CF lookup!).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = views[0].shape[0]
    view_dims = [int(v.shape[1]) for v in views]
    svd_dim = int(svd_target.shape[1]) if (svd_target is not None and svd_weight > 0.0) else 0

    model = AttentiveStatsCFProjector(
        view_dims=view_dims,
        anchor_indices=anchor_indices,
        proj_dim=proj_dim,
        svd_dim=svd_dim,
    ).to(device)

    vt = [torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device) for v in views]
    t_art = torch.from_numpy(np.asarray(track_artist_id, dtype=np.int64)).to(device)
    t_svd = torch.from_numpy(np.asarray(svd_target, dtype=np.float32)).to(device) if svd_dim > 0 else None
    t_svdm = torch.from_numpy(np.asarray(svd_mask, dtype=bool)).to(device) if (svd_dim > 0 and svd_mask is not None) else None

    # Frozen reference acoustic anchor views (list supports heterogeneous teacher dims!)
    anc_refs = [F.normalize(vt[i], dim=-1) for i in model.anchor_indices]

    if len(pairs) < 16:
        model.eval()
        with torch.no_grad():
            cf = model(vt).cpu().numpy().astype(np.float32)
        return model.cpu(), cf

    p_prob = np.asarray(weights, dtype=np.float64)
    p_prob = p_prob / (p_prob.sum() + 1e-12)
    B = min(int(batch_size), max(32, len(pairs)))

    use_neg_pairs = (
        neg_pairs is not None
        and len(neg_pairs) > 0
        and float(neg_pair_weight) > 0.0
    )
    if use_neg_pairs:
        neg_pairs_arr = np.asarray(neg_pairs, dtype=np.int64)
        if neg_pairs_arr.ndim != 2 or neg_pairs_arr.shape[1] != 2:
            raise ValueError(f"neg_pairs must have shape (M, 2), got {neg_pairs_arr.shape}")
        if not np.all(track_artist_id[neg_pairs_arr[:, 0]] != track_artist_id[neg_pairs_arr[:, 1]]):
            raise ValueError("same-artist negative pair passed to train_attentive_stats_cf_projector")
        nw_raw = (
            np.ones(len(neg_pairs_arr), dtype=np.float64)
            if neg_weights is None
            else np.maximum(np.asarray(neg_weights, dtype=np.float64), 0.0)
        )
        if len(nw_raw) != len(neg_pairs_arr) or not np.all(np.isfinite(nw_raw)) or float(nw_raw.sum()) <= 0.0:
            raise ValueError("neg_weights must be finite, non-negative, match neg_pairs length, and sum > 0")
        neg_prob = nw_raw / float(nw_raw.sum())
        B_neg = min(int(neg_batch_size) if neg_batch_size is not None else B, len(neg_pairs_arr))
        neg_rng = np.random.default_rng(int(seed) + 4242)
    else:
        neg_pairs_arr = None
        neg_prob = None
        B_neg = 0
        neg_rng = None
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pl = pname.lower()
        if p.ndim < 2 or "bias" in pl or "norm" in pl or "emb" in pl or "queries" in pl:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    param_groups = [
        {"params": decay_params, "weight_decay": 0.05},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.12)

    dev_t = torch.device(device)
    use_gpu_sample = dev_t.type == "cuda" and torch.cuda.is_available() and len(pairs) > 0
    if use_gpu_sample:
        pairs_t = torch.from_numpy(np.ascontiguousarray(pairs, dtype=np.int64)).to(dev_t)
        p_prob_t = torch.from_numpy(np.ascontiguousarray(p_prob, dtype=np.float32)).to(dev_t)
        # Pre-sample in bounded chunks to avoid per-step CPU rng.choice + H2D transfer
        sample_chunk = 256
        gen_gpu = torch.Generator(device=dev_t).manual_seed(int(seed) + 17)
        sel_buf: torch.Tensor | None = None
        swap_buf: torch.Tensor | None = None
        buf_pos = sample_chunk
    else:
        pairs_t = None
        p_prob_t = None

    model.train()
    for _ in range(steps):
        if use_gpu_sample and pairs_t is not None and p_prob_t is not None:
            if buf_pos >= sample_chunk or sel_buf is None or swap_buf is None:
                rem_steps = sample_chunk
                sel_buf = torch.multinomial(
                    p_prob_t, num_samples=B * rem_steps, replacement=True, generator=gen_gpu
                ).view(rem_steps, B)
                swap_buf = torch.rand((rem_steps, B), device=dev_t, generator=gen_gpu) < 0.5
                buf_pos = 0
            sel_t = sel_buf[buf_pos]
            swap_t = swap_buf[buf_pos]
            buf_pos += 1
            p_b = pairs_t[sel_t]
            ia = torch.where(swap_t, p_b[:, 1], p_b[:, 0])
            ib = torch.where(swap_t, p_b[:, 0], p_b[:, 1])
        else:
            sel = rng.choice(len(pairs), size=B, p=p_prob, replace=len(pairs) < B)
            # Randomly orient each undirected pair so `a < b` canonicalization cannot bias rows vs cols
            swap = rng.random(B) < 0.5
            p0 = pairs[sel, 0]
            p1 = pairs[sel, 1]
            ia_np = np.where(swap, p1, p0)
            ib_np = np.where(swap, p0, p1)
            ia = torch.from_numpy(ia_np).to(device)
            ib = torch.from_numpy(ib_np).to(device)

        # Single concatenated 2*B (+ 2*B_neg when signed B^- edges active) forward pass
        if use_neg_pairs and neg_pairs_arr is not None and neg_prob is not None and neg_rng is not None:
            nsel = neg_rng.choice(len(neg_pairs_arr), size=B_neg, p=neg_prob, replace=len(neg_pairs_arr) < B_neg)
            nswap = neg_rng.random(B_neg) < 0.5
            np0 = neg_pairs_arr[nsel, 0]
            np1 = neg_pairs_arr[nsel, 1]
            na = torch.from_numpy(np.where(nswap, np1, np0)).to(device)
            nb = torch.from_numpy(np.where(nswap, np0, np1)).to(device)
            i_both = torch.cat([ia, ib], dim=0)
            i_all = torch.cat([i_both, na, nb], dim=0)
            z_all = model([v[i_all] for v in vt], noise_std=noise_std)
            z_both = z_all[: 2 * B]
            z_na = z_all[2 * B : 2 * B + B_neg]
            z_nb = z_all[2 * B + B_neg :]
        else:
            i_both = torch.cat([ia, ib], dim=0)
            z_both = model([v[i_both] for v in vt], noise_std=noise_std)
            z_na = None
            z_nb = None
        za = z_both[:B]
        zb = z_both[B:]

        scale = model.logit_scale.exp().clamp(1.0, 35.0)
        sim_raw = za @ zb.T
        sim = sim_raw * scale

        # Mask out same-artist, identical-track, and same-anchor/target off-diagonal collisions (RET-02)
        same_art = (
            (t_art[ia][:, None] == t_art[ib][None, :])
            | (ia[:, None] == ib[None, :])
            | (ia[:, None] == ia[None, :])
            | (ib[:, None] == ib[None, :])
        )
        same_art.fill_diagonal_(False)

        # 1. SigLIP pairwise loss (normalized by B, not B^2, per Zhai et al.)
        labels = 2.0 * torch.eye(B, device=device) - 1.0
        sig_mat = F.softplus(-labels * (sim + model.logit_bias)).masked_fill(same_art, 0.0)
        loss_sig = sig_mat.sum() / float(max(B, 1))

        # 2. Symmetric InfoNCE loss
        inf_logits = sim.masked_fill(same_art, -1e9)
        tgt = torch.arange(B, device=device)
        loss_nce = 0.5 * (F.cross_entropy(inf_logits, tgt) + F.cross_entropy(inf_logits.T, tgt))

        # 3. Acoustic geometry preservation on negative pairs
        neg_m = (~same_art) & (~torch.eye(B, dtype=torch.bool, device=device))
        if neg_m.any() and geo_weight > 0.0:
            # Average pairwise cosine across anchor teachers
            froz_sim = torch.zeros((B, B), device=device)
            for ar in anc_refs:
                froz_sim = froz_sim + (ar[ia] @ ar[ib].T)
            froz_sim = froz_sim / float(len(anc_refs))
            loss_geo = F.mse_loss(sim_raw[neg_m], froz_sim[neg_m])
        else:
            loss_geo = torch.tensor(0.0, device=device)

        # 4. Spectral PPMI-SVD target alignment (only on SVD-covered tracks!)
        if t_svd is not None and model.svd_head is not None and svd_weight > 0.0:
            m_svd = t_svdm[i_both] if t_svdm is not None else (t_svd[i_both].norm(dim=-1) > 1e-4)
            if m_svd.any():
                pred_s = F.normalize(model.svd_head(z_both[m_svd]), dim=-1)
                tgt_s = F.normalize(t_svd[i_both[m_svd]], dim=-1)
                loss_svd = (1.0 - (pred_s * tgt_s).sum(dim=-1)).mean()
            else:
                loss_svd = torch.tensor(0.0, device=device)
        else:
            loss_svd = torch.tensor(0.0, device=device)

        # 5. Optional conditional hard-negative repulsion (`B_ij < 0` signed CF pairs, V4 Exp 3)
        if use_neg_pairs and z_na is not None and z_nb is not None:
            neg_cos = (z_na * z_nb).sum(dim=-1)
            loss_neg = F.softplus((neg_cos - float(neg_margin)) * scale).mean()
        else:
            loss_neg = torch.tensor(0.0, device=device)

        loss = (
            0.30 * loss_sig
            + 0.70 * loss_nce
            + float(geo_weight) * loss_geo
            + float(svd_weight) * loss_svd
            + float(neg_pair_weight) * loss_neg
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        all_cf = np.zeros((N, proj_dim), dtype=np.float32)
        for i0 in range(0, N, 2048):
            i1 = min(N, i0 + 2048)
            all_cf[i0:i1] = model([v[i0:i1] for v in vt]).cpu().numpy()
    return model.cpu(), all_cf


# ---------------------------------------------------------------------------
# 3. ONE Unified Closed-Form User-Scoring Architecture (`EigenRhythmUnifiedV3`)
# ---------------------------------------------------------------------------


@dataclass
class UnifiedViewSpec:
    """Configuration for one audio / CF-projected view inside `EigenRhythmUnifiedV3`."""

    name: str
    emb: np.ndarray                  # (N, D) unit-norm float32
    r_hub: np.ndarray | None = None  # (N,) catalog CSLS hubness
    w_ridge: float = 0.0             # Global precision-whitened Mahalanobis Ridge weight
    w_local: float = 0.0             # Multi-scale local neighborhood Soft-OR (isotropic) weight
    w_csls: float = 0.0              # Multi-scale CSLS-debiased local neighborhood Soft-OR weight
    ridge_lam: float = 10.0
    ridge_bg: float = 3.0
    knn_ks: tuple[int, ...] = (5, 15)
    csls_alpha: float = 0.22
    eb_prec: np.ndarray | None = None  # Optional (D, D) Ledoit-Wolf Sigma_taste^{-1} for EB-Ridge
    bg_gram: np.ndarray | None = None  # Optional (D, D) exposure/popularity-weighted background Gram G_pop (A03)


@dataclass
class UnifiedV3Config:
    """Hyperparameters for `EigenRhythmUnifiedV3` (ONE single unified architecture across all regimes)."""

    ridge_art_alpha: float = 0.25    # Artist-balance de-duplication exponent for global Ridge
    rec_boost: float = 0.45          # ACT-R recency boost on recent listens (when recency available)
    rec_pow: float = 1.5
    dyn_weight: float = 0.0          # Optional bounded concave dynamicity bonus weight
    artist_coherence_beta: float = 0.0  # Leave-one-out pure-audio artist-centroid coherence weight
    artist_coherence_tau: float = 0.0   # Depth backoff tau: beta_eff(n) = beta * (1 - exp(-n / tau)); 0 = disabled
    artist_coherence_scale_preserve: bool = False  # If True, uses (1+beta-beta_eff)*tz + beta_eff*az instead of tz + beta_eff*az
    artist_coherence_variance_preserve: bool = False  # If True (A03), divides by sqrt(1 + beta_eff^2 + 2*beta_eff*rho_ta) for exact unit std
    eb_mix: float = 0.0              # Blend weight in [0, 1] for Empirical Bayes Sigma_taste^{-1} prior
    # Optional history-length-adaptive EB-Ridge regularization (Phase 6g)
    adaptive_shrinkage: bool = False
    lam_light: float = 20.0          # Regularization scale as history length L -> 0
    lam_heavy: float = 6.0           # Regularization scale as history length L -> inf
    lam_ref_len: float = 60.0        # Smooth rational midpoint L_ref for length adaptation
    eb_mix_light: float = 0.72       # EB prior blend for light users (L << L_ref)
    eb_mix_heavy: float = 0.35       # EB prior blend for heavy users (L >> L_ref)
    art_alpha_light: float | None = None  # Optional higher artist-balance alpha for light users
    # Optional known-artist / known-track affinity for full-radio / overall_chrono mode (strictly 0.0 on unseen artists!)
    known_artist_boost: float = 0.0
    known_track_boost: float = 0.0
    # Optional closed-form negative / skip-subspace Ridge & local repulsion parameters (Phase 6g)
    neg_ridge_alpha: float = 0.50    # Relative Gram weight of negative/skipped items (keeps A strictly SPD)
    neg_ridge_target: float = 0.50   # Negative target magnitude in RHS b = Xp^T wp - alpha * target * Xn^T vn
    neg_local_penalty: float = 0.25  # Optional local/CSLS repulsion weight for skipped items


def compute_adaptive_eb_params(
    hist_len: int,
    base_lam: float,
    cfg: UnifiedV3Config,
) -> tuple[float, float, float]:
    """Return `(lam_eff, eb_mix_eff, art_alpha_eff)` for a user with history length `hist_len`."""
    if not cfg.adaptive_shrinkage:
        return float(base_lam), float(cfg.eb_mix), float(cfg.ridge_art_alpha)
    ref = max(float(cfg.lam_ref_len), 1.0)
    w_light = ref / (ref + float(max(int(hist_len), 1)))
    lam_eff = (float(cfg.lam_heavy) + (float(cfg.lam_light) - float(cfg.lam_heavy)) * w_light) * (float(base_lam) / 10.0)
    lam_eff = max(lam_eff, 1e-3)
    eb_eff = float(cfg.eb_mix_heavy) + (float(cfg.eb_mix_light) - float(cfg.eb_mix_heavy)) * w_light
    eb_eff = float(np.clip(eb_eff, 0.0, 1.0))
    art_a = float(cfg.ridge_art_alpha)
    if cfg.art_alpha_light is not None:
        art_a = art_a + (float(cfg.art_alpha_light) - art_a) * w_light
    return lam_eff, eb_eff, art_a


def compute_artist_other_counts(track_artist_id: np.ndarray) -> np.ndarray:
    """Return per-track count `n_other` of OTHER catalog tracks sharing the same artist (`count - 1`)."""
    arts = np.asarray(track_artist_id, dtype=np.int64)
    _, inv, cnts = np.unique(arts, return_inverse=True, return_counts=True)
    return np.maximum(cnts[inv] - 1, 0).astype(np.float32)


def combine_track_and_artist_coherence(
    tr_scores: np.ndarray,
    ar_scores: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    beta: float,
    tau: float = 0.0,
    scale_preserve: bool = True,
    variance_preserve: bool = False,
    unseen_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Combine track & LOO artist-centroid scores with optional smooth depth backoff `beta_eff(n) = beta*(1-exp(-n/tau))`.

    When `variance_preserve=True` (A03 / FM-2 fix), normalizes each track by exact analytical standard
    deviation `sqrt(1 + beta_eff^2 + 2 * beta_eff * rho_ta)` so 1-track underground artists and
    50-track mainstream artists share identical variance (zero popularity variance-inflation leakage).
    When `unseen_mask` (`(N,)` or `(U, N)` bool) is provided, depth-bin stats and `rho_ta` are fit
    strictly on unseen tracks.
    """
    def _zscore_masked(mat: np.ndarray, um: np.ndarray | None) -> np.ndarray:
        if um is None:
            return zscore_rows(mat)
        arr = np.asarray(mat, dtype=np.float32)
        um2 = np.broadcast_to(um[None, :] if um.ndim == 1 else um, arr.shape)
        cnt = um2.sum(axis=1, keepdims=True)
        out = zscore_rows(arr)
        valid = cnt[:, 0] >= 2
        if np.any(valid):
            mv = um2[valid]
            av = arr[valid].astype(np.float64)
            cv = cnt[valid].astype(np.float64)
            mu = np.where(mv, av, 0.0).sum(axis=1, keepdims=True) / cv
            var = np.where(mv, (av - mu) ** 2, 0.0).sum(axis=1, keepdims=True) / cv
            sd = np.sqrt(np.maximum(var, 0.0)) + 1e-6
            out[valid] = ((av - mu) / sd).astype(np.float32)
        return out

    um_arr = np.asarray(unseen_mask, dtype=bool) if unseen_mask is not None else None
    tz = _zscore_masked(tr_scores, um_arr)
    if beta <= 0.0:
        return tz.astype(np.float32)
    n_other = compute_artist_other_counts(track_artist_id)
    has_sib = n_other > 0.0
    if variance_preserve and np.any(has_sib):
        # Depth-conditioned variance normalization (`W1-BUG-2` / `FM-2` fix):
        # Fit depth-bin stats strictly on unseen tracks (when `unseen_mask` is given) and cover
        # all depth bins with >= 2 unseen items (never skip sparse bins < 8).
        az = _zscore_masked(ar_scores, um_arr)
        depth_bins = (
            (n_other == 1.0),
            (n_other == 2.0),
            (n_other >= 3.0) & (n_other <= 5.0),
            (n_other >= 6.0) & (n_other <= 15.0),
            (n_other >= 16.0),
        )
        az_dn = az.copy()
        U_mat, N_mat = az.shape
        um2 = (
            np.broadcast_to(um_arr[None, :] if um_arr.ndim == 1 else um_arr, (U_mat, N_mat))
            if um_arr is not None
            else None
        )
        for bmask in depth_bins:
            b_idx = np.flatnonzero(bmask)
            if len(b_idx) < 2:
                continue
            if um2 is None:
                sub = az[:, b_idx]
                sd_b = sub.std(axis=1, keepdims=True)
                mu_b = sub.mean(axis=1, keepdims=True)
                az_dn[:, b_idx] = (sub - mu_b) / np.maximum(sd_b, 1e-4) + mu_b
            else:
                m_u = um2[:, b_idx]
                cnt_u = m_u.sum(axis=1, keepdims=True)
                valid_u = cnt_u[:, 0] >= 2
                if np.any(valid_u):
                    rows_v = np.flatnonzero(valid_u)
                    sub_v = az[rows_v][:, b_idx].astype(np.float64)
                    mv = m_u[rows_v]
                    cv = cnt_u[rows_v].astype(np.float64)
                    mu_v = np.where(mv, sub_v, 0.0).sum(axis=1, keepdims=True) / cv
                    var_v = np.where(mv, (sub_v - mu_v) ** 2, 0.0).sum(axis=1, keepdims=True) / cv
                    sd_v = np.sqrt(np.maximum(var_v, 0.0))
                    az_dn[np.ix_(rows_v, b_idx)] = ((sub_v - mu_v) / np.maximum(sd_v, 1e-4) + mu_v).astype(np.float32)

        beta_eff = (
            float(beta) * (1.0 - np.exp(-n_other / float(tau)))
            if tau > 0.0
            else np.where(has_sib, float(beta), 0.0).astype(np.float32)
        )
        if um2 is None:
            tz_m = tz[:, has_sib]
            az_m = az_dn[:, has_sib]
            tz_mc = tz_m - tz_m.mean(axis=1, keepdims=True)
            az_mc = az_m - az_m.mean(axis=1, keepdims=True)
            denom = np.sqrt((tz_mc * tz_mc).sum(axis=1) * (az_mc * az_mc).sum(axis=1)) + 1e-6
            rho_ta = np.clip((tz_mc * az_mc).sum(axis=1) / denom, -0.5, 0.99).astype(np.float32)
        else:
            sib_m = um2 & has_sib[None, :]
            cnt_s = sib_m.sum(axis=1, keepdims=True)
            rho_ta = np.zeros(U_mat, dtype=np.float32)
            valid_s = cnt_s[:, 0] >= 2
            if np.any(valid_s):
                ms = sib_m[valid_s]
                cs = cnt_s[valid_s].astype(np.float64)
                tz_v = tz[valid_s].astype(np.float64)
                az_v = az_dn[valid_s].astype(np.float64)
                mu_tz = np.where(ms, tz_v, 0.0).sum(axis=1, keepdims=True) / cs
                mu_az = np.where(ms, az_v, 0.0).sum(axis=1, keepdims=True) / cs
                dz = np.where(ms, tz_v - mu_tz, 0.0)
                da = np.where(ms, az_v - mu_az, 0.0)
                denom = np.sqrt((dz * dz).sum(axis=1) * (da * da).sum(axis=1)) + 1e-6
                rho_ta[valid_s] = np.clip((dz * da).sum(axis=1) / denom, -0.5, 0.99).astype(np.float32)
        b_row = beta_eff[None, :]
        std_eff = np.sqrt(np.maximum(1.0 + b_row * b_row + 2.0 * b_row * rho_ta[:, None], 1e-6))
        comb = (tz + b_row * az_dn) / std_eff
        return comb.astype(np.float32)

    az = zscore_rows(ar_scores)
    if tau <= 0.0:
        return (tz + float(beta) * az).astype(np.float32)
    beta_eff = float(beta) * (1.0 - np.exp(-n_other / float(tau)))  # (N,)
    if scale_preserve:
        # Keeps exact scale `(1 + beta)` for both thin (`n=0`) and deep (`n->inf`) artists (zero count bias!)
        return ((1.0 + float(beta) - beta_eff[None, :]) * tz + beta_eff[None, :] * az).astype(np.float32)
    return (tz + beta_eff[None, :] * az).astype(np.float32)


def compute_known_artist_log_plays(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    track_artist_id: np.ndarray,
) -> np.ndarray:
    """Compute `(U, N)` matrix of `log1p(user_artist_plays)` from training histories.

    Invariant: for every track whose artist does NOT appear in the user's training history,
    `user_artist_plays == 0`, so `log1p(0) == 0.0` identically.
    """
    U = len(user_items)
    arts = np.asarray(track_artist_id, dtype=np.int64)
    N = len(arts)
    out = np.zeros((U, N), dtype=np.float32)
    if U == 0 or N == 0:
        return out
    n_art = int(arts.max()) + 1
    if n_art <= 0:
        return out
    valid_cat = (arts >= 0) & (arts < n_art)
    safe_arts = np.where(valid_cat, arts, 0)
    for ui, (idxs, y) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        # `y` is typically `log1p(play_count)`; `expm1(max(y, 0))` recovers raw play counts cleanly.
        idx_arr = np.asarray(idxs, dtype=np.int64)
        plays = np.expm1(np.maximum(np.asarray(y, dtype=np.float64), 0.0))
        a_u = arts[idx_arr]
        ok_u = (a_u >= 0) & (a_u < n_art)
        if not np.any(ok_u):
            continue
        art_plays = np.zeros(n_art, dtype=np.float64)
        np.add.at(art_plays, a_u[ok_u], plays[ok_u])
        out[ui] = np.where(valid_cat, np.log1p(art_plays[safe_arts]), 0.0).astype(np.float32)
    return out


def compute_known_track_log_plays(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    n_tracks: int,
    *,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.45,
    rec_pow: float = 1.5,
) -> np.ndarray:
    """Compute `(U, N)` matrix of recency-weighted `log1p(user_track_plays)` from training histories.

    Invariant: for every unheard track (all of `chrono_new`, `cold_unseen_artist`, `Sticky`, `IPS`,
    and held-out `Regime 6`), `user_track_plays == 0`, so this matrix is `0.0` identically.
    """
    U = len(user_items)
    out = np.zeros((U, int(n_tracks)), dtype=np.float32)
    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        w = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w = w * (1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** float(rec_pow)))
        out[ui, idxs] = w.astype(np.float32)
    return out


def _solve_direct_ridge_one(
    E_np: np.ndarray,
    G_all: np.ndarray,
    I_np: np.ndarray,
    P_eb: np.ndarray | None,
    idxs: np.ndarray,
    wr: np.ndarray,
    lam_eff: float,
    eb_eff: float,
    bg: float,
    *,
    neg_idxs: np.ndarray | None = None,
    neg_w: np.ndarray | None = None,
    neg_alpha: float = 0.0,
    neg_target: float = 0.0,
) -> np.ndarray:
    """Direct SPD Cholesky solve for one user (handles L >= D or negative skip items)."""
    L = len(idxs)
    Xp = E_np[idxs]
    if P_eb is not None and eb_eff > 0.0:
        P_reg = np.float32(1.0 - eb_eff) * I_np + np.float32(eb_eff) * P_eb
    else:
        P_reg = I_np
    A = (Xp * wr[:, None]).T @ Xp + np.float32(bg * L) * G_all + np.float32(lam_eff) * P_reg
    b = Xp.T @ wr
    if neg_idxs is not None and neg_w is not None and neg_alpha > 0.0:
        Xn = E_np[neg_idxs]
        Xnw = Xn * np.sqrt(np.float32(neg_alpha) * neg_w)[:, None]
        A = A + Xnw.T @ Xnw
        if neg_target > 0.0:
            b = b - np.float32(neg_alpha * neg_target) * (Xn.T @ neg_w)
    try:
        c_fac, low = scipy.linalg.cho_factor(A, overwrite_a=True, check_finite=False)
        return scipy.linalg.cho_solve((c_fac, low), b, check_finite=False).astype(np.float32)
    except np.linalg.LinAlgError:
        try:
            return np.linalg.solve(A, b).astype(np.float32)
        except np.linalg.LinAlgError:
            return (b / np.float32(float(L) + float(lam_eff))).astype(np.float32)


def solve_eb_ridge_weights_fast(
    emb: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    track_artist_id: np.ndarray,
    *,
    prec_mat: np.ndarray | None = None,
    eb_mix: float = 0.0,
    lam: float = 10.0,
    bg: float = 3.0,
    art_alpha: float = 0.25,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
    rec_pow: float = 1.5,
    v3_cfg: UnifiedV3Config | None = None,
    user_neg_items: list[tuple[np.ndarray, np.ndarray]] | None = None,
    bg_gram: np.ndarray | None = None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Fast exact per-user (EB-)Ridge solver `(U, D)` float32 using Woodbury identity & parallel Cholesky.

    Mathematically identical to solving `(Xw^T Xw + (bg*L)*G_all + lam*P_reg) w = Xp^T wr` per user
    (max abs diff <= 1e-6), while running 10-25x faster via:
      1. Generalized eigenbasis diagonalization of `(G_all, P_reg)` + LxL Woodbury Cholesky when `P_reg` is fixed.
      2. Cached `M_L^{-1}` by unique history length `L` + parallel LxL Woodbury Cholesky for adaptive `eb_mix(L)`.
      3. Direct DxD Cholesky fallback for users with `L >= D` or explicit negative skip histories.
    """
    U = len(user_items)
    E_np = np.ascontiguousarray(emb, dtype=np.float32)
    N, D = E_np.shape
    W = np.zeros((U, D), dtype=np.float32)
    if U == 0 or N == 0 or D == 0:
        return W

    arts_all = np.asarray(track_artist_id, dtype=np.int64)
    use_adaptive = v3_cfg is not None and v3_cfg.adaptive_shrinkage
    if v3_cfg is not None:
        neg_alpha = float(v3_cfg.neg_ridge_alpha)
        neg_target = float(v3_cfg.neg_ridge_target)
    elif user_neg_items is not None:
        neg_alpha = float(UnifiedV3Config.neg_ridge_alpha)
        neg_target = float(UnifiedV3Config.neg_ridge_target)
    else:
        neg_alpha = 0.0
        neg_target = 0.0

    # 1. Precompute normalized positive weights `wr` and effective params per user (vectorized artist dedup!)
    wr_list: list[np.ndarray | None] = [None] * U
    params_list: list[tuple[float, float]] = [(float(lam), float(eb_mix))] * U
    neg_parsed: list[tuple[np.ndarray, np.ndarray] | None] = [None] * U
    active_users: list[int] = []

    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        if use_adaptive and v3_cfg is not None:
            lam_eff, eb_eff, art_a_eff = compute_adaptive_eb_params(L, lam, v3_cfg)
        else:
            lam_eff, eb_eff, art_a_eff = float(lam), float(eb_mix), float(art_alpha)
        params_list[ui] = (lam_eff, eb_eff)

        w_r = np.asarray(y, dtype=np.float64).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w_r *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** float(rec_pow))
        if art_a_eff > 0.0:
            u_arts = arts_all[idxs]
            _, inv, cnt = np.unique(u_arts, return_inverse=True, return_counts=True)
            w_r *= cnt[inv].astype(np.float64) ** (-float(art_a_eff))
        wr_list[ui] = (w_r / (w_r.mean() + 1e-8)).astype(np.float32)

        if user_neg_items is not None and ui < len(user_neg_items) and neg_alpha > 0.0:
            n_idx_raw, n_w_raw = user_neg_items[ui]
            if len(n_idx_raw) > 0:
                nw_arr = np.maximum(np.asarray(n_w_raw, dtype=np.float64), 0.0)
                if float(nw_arr.sum()) > 0.0:
                    neg_parsed[ui] = (
                        np.asarray(n_idx_raw, dtype=np.int64),
                        (nw_arr / (nw_arr.mean() + 1e-8)).astype(np.float32),
                    )
        active_users.append(ui)

    if not active_users:
        return W

    if bg_gram is not None:
        G_all = np.ascontiguousarray(bg_gram, dtype=np.float32)
    else:
        G_all = ((E_np.T @ E_np) / np.float32(max(N, 1))).astype(np.float32)
    G_all = np.float32(0.5) * (G_all + G_all.T)
    I_np = np.eye(D, dtype=np.float32)
    P_eb = np.ascontiguousarray(prec_mat, dtype=np.float32) if prec_mat is not None else None
    if P_eb is not None:
        P_eb = np.float32(0.5) * (P_eb + P_eb.T)

    # Split users into Woodbury-eligible (L < D, non-negative wr, and no negative skip items) vs direct DxD fallback
    wb_users = [
        ui
        for ui in active_users
        if len(user_items[ui][0]) < D and neg_parsed[ui] is None and wr_list[ui] is not None and bool(np.all(wr_list[ui] >= 0.0))
    ]
    wb_set = set(wb_users)
    direct_users = [ui for ui in active_users if ui not in wb_set]

    n_workers = min(16, max(1, (os.cpu_count() or 4) // 2 if (os.cpu_count() or 4) >= 8 else (os.cpu_count() or 4)))

    try:
        from threadpoolctl import threadpool_limits as _tp_limits
    except Exception:  # noqa: BLE001
        from contextlib import nullcontext as _tp_limits  # type: ignore[assignment]

    # Fixed P_reg case (either non-adaptive OR P_eb is None so P_reg == I):
    # Simultaneous diagonalization of (G_all, P_reg) reduces EVERY user's M_L^{-1} to a 1D vector!
    fixed_p_reg = (not use_adaptive) or (P_eb is None)
    if wb_users and fixed_p_reg and len(wb_users) >= 8:
        try:
            if P_eb is not None and eb_mix > 0.0:
                P_reg64 = (1.0 - float(eb_mix)) * np.eye(D, dtype=np.float64) + float(eb_mix) * P_eb.astype(np.float64)
                eigvals64, Q64 = scipy.linalg.eigh(G_all.astype(np.float64), P_reg64, check_finite=False)
            else:
                eigvals64, Q64 = scipy.linalg.eigh(G_all.astype(np.float64), check_finite=False)
            eigvals_t = torch.from_numpy(np.maximum(eigvals64, 0.0).astype(np.float32))
            Q = np.ascontiguousarray(Q64, dtype=np.float32)
            E_q_t = torch.from_numpy(np.ascontiguousarray(E_np @ Q, dtype=np.float32))
            W_q = np.zeros((U, D), dtype=np.float32)

            def _wb_eig_worker(u_chunk: list[int]) -> None:
                for ui in u_chunk:
                    idxs = user_items[ui][0]
                    L = len(idxs)
                    wr = wr_list[ui]
                    assert wr is not None
                    lam_eff, _ = params_list[ui]
                    inv_d = 1.0 / (float(bg * L) * eigvals_t + float(lam_eff))
                    sw = torch.from_numpy(np.sqrt(wr))
                    Xw_q = E_q_t[idxs] * sw[:, None]
                    V_q = Xw_q * inv_d[None, :]
                    K = V_q @ Xw_q.T
                    K.diagonal().add_(1.0)
                    chol_K = torch.linalg.cholesky(K)
                    alpha = torch.cholesky_solve(sw[:, None], chol_K)[:, 0]
                    W_q[ui] = (V_q.T @ alpha).numpy()

            if len(wb_users) >= 32 and n_workers > 1:
                chunks = [wb_users[i::n_workers] for i in range(n_workers)]
                prev_t = torch.get_num_threads()
                torch.set_num_threads(1)
                try:
                    with ThreadPoolExecutor(max_workers=n_workers) as ex:
                        list(ex.map(_wb_eig_worker, chunks))
                finally:
                    torch.set_num_threads(prev_t)
            else:
                _wb_eig_worker(wb_users)
            W[wb_users] = W_q[wb_users] @ Q.T
            wb_users = []
        except (np.linalg.LinAlgError, RuntimeError):
            # Fall back to direct solves if P_reg is ill-conditioned
            direct_users.extend(wb_users)
            wb_users = []

    # Adaptive P_eb case: 3-tier length-grouped torch Cholesky (GPU-batched when CUDA/ROCm enabled!)
    #   - c_L == 1: direct (D, D) Cholesky + 1-RHS solve (4x fewer FLOPs than inverting M_L!)
    #   - c_L >= 2 and c_L * L < D: factor M_L once + solve c_L * L columns + LxL Woodbury
    #   - c_L * L >= D: invert M_L once + matmul + LxL Woodbury
    if wb_users and P_eb is not None and use_adaptive:
        try:
            by_L: dict[int, list[int]] = defaultdict(list)
            for ui in wb_users:
                by_L[len(user_items[ui][0])].append(ui)
            groups = list(by_L.items())
            groups.sort(key=lambda kv: -(len(kv[1]) * kv[0] + (D if len(kv[1]) > 1 else 0)))

            dev_r = torch.device(device) if device is not None else torch.device("cpu")
            use_gpu_r = dev_r.type == "cuda" and torch.cuda.is_available() and len(wb_users) >= 32 and D >= 64
            if use_gpu_r:
                I_g = torch.eye(D, dtype=torch.float32, device=dev_r)
                G_g = torch.from_numpy(G_all).to(dev_r)
                P_g = torch.from_numpy(P_eb).to(dev_r)
                E_g = torch.from_numpy(E_np).to(dev_r)
                W_g = torch.zeros((U, D), dtype=torch.float32, device=dev_r)
                # Keep per-subbatch VRAM comfortably under ~256 MiB
                for L, u_list in groups:
                    lam_eff, eb_eff, _ = compute_adaptive_eb_params(L, lam, v3_cfg)  # type: ignore[arg-type]
                    P_reg = ((1.0 - eb_eff) * I_g + eb_eff * P_g) if eb_eff > 0.0 else I_g
                    M_base = (float(bg * L)) * G_g + float(lam_eff) * P_reg
                    c_L = len(u_list)
                    if c_L == 1:
                        ui = u_list[0]
                        idxs_t = torch.from_numpy(np.asarray(user_items[ui][0], dtype=np.int64)).to(dev_r)
                        wr_t = torch.from_numpy(wr_list[ui]).to(dev_r)  # type: ignore[arg-type]
                        Xp = E_g[idxs_t]
                        A = M_base + (Xp * wr_t[:, None]).T @ Xp
                        b = Xp.T @ wr_t
                        chol = torch.linalg.cholesky(A)
                        W_g[ui] = torch.cholesky_solve(b[:, None], chol)[:, 0]
                    else:
                        chol_M = torch.linalg.cholesky(M_base)
                        max_sub = max(1, int((16 * 1024 * 1024) // max(L * D, 1)))
                        for s0 in range(0, c_L, max_sub):
                            u_sub = u_list[s0 : s0 + max_sub]
                            b_sz = len(u_sub)
                            idx_mat = torch.from_numpy(
                                np.stack([np.asarray(user_items[ui][0], dtype=np.int64) for ui in u_sub])
                            ).to(dev_r)
                            sw_mat = torch.from_numpy(
                                np.sqrt(np.stack([wr_list[ui] for ui in u_sub]))  # type: ignore[arg-type]
                            ).to(dev_r)
                            Xw = E_g[idx_mat] * sw_mat.unsqueeze(2)
                            V = torch.cholesky_solve(Xw.reshape(-1, D).T, chol_M).T.reshape(b_sz, L, D)
                            K = torch.bmm(V, Xw.transpose(1, 2))
                            K.diagonal(dim1=1, dim2=2).add_(1.0)
                            chol_K = torch.linalg.cholesky(K)
                            alpha = torch.cholesky_solve(sw_mat.unsqueeze(2), chol_K)
                            u_idx_t = torch.tensor(u_sub, dtype=torch.long, device=dev_r)
                            W_g[u_idx_t] = torch.bmm(V.transpose(1, 2), alpha).squeeze(2)
                W[wb_users] = W_g[wb_users].cpu().numpy()
                del I_g, G_g, P_g, E_g, W_g
                wb_users = []
            else:
                I_t = torch.eye(D, dtype=torch.float32)
                G_t = torch.from_numpy(G_all)
                P_t = torch.from_numpy(P_eb)
                E_t = torch.from_numpy(E_np)

                def _wb_grouped_worker(grp_chunk: list[tuple[int, list[int]]]) -> None:
                    for L, u_list in grp_chunk:
                        lam_eff, eb_eff, _ = compute_adaptive_eb_params(L, lam, v3_cfg)  # type: ignore[arg-type]
                        P_reg = ((1.0 - eb_eff) * I_t + eb_eff * P_t) if eb_eff > 0.0 else I_t
                        M_base = (float(bg * L)) * G_t + float(lam_eff) * P_reg
                        c_L = len(u_list)
                        if c_L == 1:
                            ui = u_list[0]
                            idxs = user_items[ui][0]
                            wr = wr_list[ui]
                            assert wr is not None
                            wr_t = torch.from_numpy(wr)
                            Xp = E_t[idxs]
                            A = M_base + (Xp * wr_t[:, None]).T @ Xp
                            b = Xp.T @ wr_t
                            chol = torch.linalg.cholesky(A)
                            W[ui] = torch.cholesky_solve(b[:, None], chol)[:, 0].numpy()
                        elif c_L * L < D:
                            chol_M = torch.linalg.cholesky(M_base)
                            sw_list = [torch.from_numpy(np.sqrt(wr_list[ui])) for ui in u_list]  # type: ignore[arg-type]
                            Xw_list = [E_t[user_items[ui][0]] * sw[:, None] for ui, sw in zip(u_list, sw_list)]
                            X_cat = torch.cat(Xw_list, dim=0)
                            V_cat = torch.cholesky_solve(X_cat.T, chol_M).T
                            off = 0
                            for ui, Xw, sw in zip(u_list, Xw_list, sw_list):
                                V = V_cat[off : off + L]
                                off += L
                                K = V @ Xw.T
                                K.diagonal().add_(1.0)
                                chol_K = torch.linalg.cholesky(K)
                                alpha = torch.cholesky_solve(sw[:, None], chol_K)[:, 0]
                                W[ui] = (V.T @ alpha).numpy()
                        else:
                            chol_M = torch.linalg.cholesky(M_base)
                            M_inv = torch.cholesky_solve(I_t, chol_M)
                            for ui in u_list:
                                idxs = user_items[ui][0]
                                wr = wr_list[ui]
                                assert wr is not None
                                sw = torch.from_numpy(np.sqrt(wr))
                                Xw = E_t[idxs] * sw[:, None]
                                V = Xw @ M_inv
                                K = V @ Xw.T
                                K.diagonal().add_(1.0)
                                chol_K = torch.linalg.cholesky(K)
                                alpha = torch.cholesky_solve(sw[:, None], chol_K)[:, 0]
                                W[ui] = (V.T @ alpha).numpy()

                if len(groups) >= 4 and n_workers > 1:
                    g_chunks = [groups[i::n_workers] for i in range(min(n_workers, len(groups)))]
                    prev_t = torch.get_num_threads()
                    torch.set_num_threads(1)
                    try:
                        with ThreadPoolExecutor(max_workers=len(g_chunks)) as ex:
                            list(ex.map(_wb_grouped_worker, g_chunks))
                    finally:
                        torch.set_num_threads(prev_t)
                else:
                    _wb_grouped_worker(groups)
                wb_users = []
        except (np.linalg.LinAlgError, RuntimeError):
            direct_users.extend(wb_users)
            wb_users = []

    # Direct DxD Cholesky fallback for remaining users (small U, L >= D, or negative skip items)
    rem_users = direct_users + wb_users
    if rem_users:
        def _direct_worker(u_chunk: list[int]) -> None:
            for ui in u_chunk:
                idxs = user_items[ui][0]
                wr = wr_list[ui]
                assert wr is not None
                lam_eff, eb_eff = params_list[ui]
                neg = neg_parsed[ui]
                W[ui] = _solve_direct_ridge_one(
                    E_np, G_all, I_np, P_eb, idxs, wr, lam_eff, eb_eff, bg,
                    neg_idxs=neg[0] if neg is not None else None,
                    neg_w=neg[1] if neg is not None else None,
                    neg_alpha=neg_alpha,
                    neg_target=neg_target,
                )

        if len(rem_users) >= 16 and n_workers > 1:
            r_chunks = [rem_users[i::n_workers] for i in range(min(n_workers, len(rem_users)))]
            with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=len(r_chunks)) as ex:
                list(ex.map(_direct_worker, r_chunks))
        else:
            _direct_worker(rem_users)

    return W


@torch.no_grad()
def _score_one_view_unified(
    spec: UnifiedViewSpec,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    user_recs: list[np.ndarray] | None,
    track_artist_id: np.ndarray,
    cfg: UnifiedV3Config,
    *,
    eval_emb: np.ndarray | None = None,
    eval_r_hub: np.ndarray | None = None,
    user_neg_items: list[tuple[np.ndarray, np.ndarray]] | None = None,
    precomputed_W: torch.Tensor | None = None,
    return_W: bool = False,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, torch.Tensor | None]:
    """Compute (ridge, local_knn, csls_knn) score matrices `(U, N)` for one view in float32."""
    need_r = spec.w_ridge > 0.0
    need_l = spec.w_local > 0.0
    need_c = spec.w_csls > 0.0
    if not (need_r or need_l or need_c):
        return (None, None, None, None) if return_W else (None, None, None)

    U = len(user_items)
    E_tr_np = np.ascontiguousarray(spec.emb, dtype=np.float32)
    N, _D = E_tr_np.shape
    E_ev_np = E_tr_np if eval_emb is None else np.ascontiguousarray(eval_emb, dtype=np.float32)
    dev_s = torch.device(device) if device is not None else torch.device("cpu")
    use_gpu_s = dev_s.type == "cuda" and torch.cuda.is_available() and N >= 1024 and U >= 16
    E_tr = torch.from_numpy(E_tr_np)
    E_ev = E_tr if eval_emb is None else torch.from_numpy(E_ev_np)
    rh_ev_src = spec.r_hub if eval_r_hub is None else eval_r_hub
    rh_tr_t = (
        torch.from_numpy(np.asarray(spec.r_hub, dtype=np.float32))
        if (spec.r_hub is not None and spec.csls_alpha > 0.0)
        else None
    )
    csls_shift_np = (
        (float(spec.csls_alpha) * np.asarray(rh_ev_src, dtype=np.float32))
        if (rh_ev_src is not None and spec.csls_alpha > 0.0)
        else None
    )

    # 1. Fast Woodbury / parallel Cholesky EB-Ridge solve
    if need_r and precomputed_W is None:
        W_np = solve_eb_ridge_weights_fast(
            E_tr_np,
            user_items,
            track_artist_id,
            prec_mat=spec.eb_prec,
            eb_mix=cfg.eb_mix,
            lam=spec.ridge_lam,
            bg=spec.ridge_bg,
            art_alpha=cfg.ridge_art_alpha,
            user_recs=user_recs,
            rec_boost=cfg.rec_boost,
            rec_pow=cfg.rec_pow,
            v3_cfg=cfg,
            user_neg_items=user_neg_items,
            bg_gram=spec.bg_gram,
            device=dev_s if use_gpu_s else None,
        )
        W: torch.Tensor | None = torch.from_numpy(W_np)
    else:
        W = precomputed_W

    out_loc = np.zeros((U, N), dtype=np.float32) if need_l else None
    out_csls = np.zeros((U, N), dtype=np.float32) if need_c else None

    # 2. Fast single-topk local & CSLS scoring (reusing S_full = E_tr @ E_ev.T when total refs > N)
    if need_l or need_c:
        wb_list: list[torch.Tensor | None] = [None] * U
        neg_list: list[tuple[np.ndarray, torch.Tensor] | None] = [None] * U
        active_u: list[int] = []
        total_refs = 0

        for ui, (idxs, y) in enumerate(user_items):
            L = len(idxs)
            if L == 0:
                continue
            w_base = np.asarray(y, dtype=np.float64).copy()
            if cfg.rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
                w_base *= 1.0 + float(cfg.rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** float(cfg.rec_pow))
            wb_list[ui] = torch.from_numpy((w_base / (w_base.mean() + 1e-8)).astype(np.float32))
            if user_neg_items is not None and ui < len(user_neg_items) and cfg.neg_local_penalty > 0.0:
                n_idx_raw, n_w_raw = user_neg_items[ui]
                if len(n_idx_raw) > 0:
                    nw_arr = np.maximum(np.asarray(n_w_raw, dtype=np.float64), 0.0)
                    if float(nw_arr.sum()) > 0.0:
                        neg_list[ui] = (
                            np.asarray(n_idx_raw, dtype=np.int64),
                            torch.from_numpy((nw_arr / (nw_arr.mean() + 1e-8)).astype(np.float32)),
                        )
            active_u.append(ui)
            total_refs += L

        if active_u:
            knn_ks = tuple(int(k) for k in spec.knn_ks)
            max_k = max(knn_ks)
            need_sort = len(knn_ks) > 1
            inv_n_ks = 1.0 / float(len(knn_ks))
            use_gpu_knn = use_gpu_s and (N * N * 4 <= 2 * 1024**3)
            if use_gpu_knn:
                E_tr_g = E_tr.to(dev_s)
                E_ev_g = E_tr_g if eval_emb is None else E_ev.to(dev_s)
                use_s_full_g = (N <= 20_000) and (total_refs > N)
                S_full_g = (E_tr_g @ E_ev_g.T) if use_s_full_g else None
                rh_tr_g = rh_tr_t.to(dev_s) if rh_tr_t is not None else None
                csls_shift_g = (
                    torch.from_numpy(csls_shift_np).to(dev_s) if csls_shift_np is not None else None
                )
                out_loc_g = torch.zeros((U, N), dtype=torch.float32, device=dev_s) if need_l else None
                out_csls_g = torch.zeros((U, N), dtype=torch.float32, device=dev_s) if need_c else None
                half_a = 0.5 * float(spec.csls_alpha)

                def _topk_wm_gpu(sim_mat: torch.Tensor, wb_g: torch.Tensor, L_u: int) -> torch.Tensor:
                    kk_max = min(max_k, L_u)
                    if kk_max < L_u:
                        vals, ix = torch.topk(sim_mat, kk_max, dim=0, sorted=need_sort)
                    elif need_sort:
                        vals, ix = torch.sort(sim_mat, dim=0, descending=True)
                    else:
                        vals, ix = sim_mat, None
                    acc = torch.zeros(N, dtype=torch.float32, device=dev_s)
                    if ix is not None:
                        tw_all = wb_g[ix]
                        for k in knn_ks:
                            kk = min(k, L_u)
                            vk = vals[:kk]
                            tw = tw_all[:kk]
                            acc.add_((vk * tw).sum(dim=0) / (tw.sum(dim=0) + 1e-8))
                    else:
                        wn = wb_g / (wb_g.sum() + 1e-8)
                        acc.add_(wn @ vals)
                    return acc * inv_n_ks

                for ui in active_u:
                    idxs_np = np.asarray(user_items[ui][0], dtype=np.int64)
                    L_u = len(idxs_np)
                    idxs_g = torch.from_numpy(idxs_np).to(dev_s)
                    wb_t = wb_list[ui]
                    assert wb_t is not None
                    wb_g = wb_t.to(dev_s)
                    sim_g = S_full_g[idxs_g] if S_full_g is not None else (E_tr_g[idxs_g] @ E_ev_g.T)

                    neg_pen_g = None
                    neg_info = neg_list[ui]
                    if neg_info is not None:
                        n_idx_np, n_wt = neg_info
                        n_idx_g = torch.from_numpy(n_idx_np).to(dev_s)
                        n_wt_g = n_wt.to(dev_s)
                        sim_n = S_full_g[n_idx_g] if S_full_g is not None else (E_tr_g[n_idx_g] @ E_ev_g.T)
                        kn = min(5, len(n_idx_np))
                        vn, inx = torch.topk(sim_n, kn, dim=0, sorted=False)
                        twn = n_wt_g[inx]
                        neg_pen_g = float(cfg.neg_local_penalty) * ((vn * twn).sum(dim=0) / (twn.sum(dim=0) + 1e-8))

                    if out_loc_g is not None:
                        res_l = _topk_wm_gpu(sim_g, wb_g, L_u)
                        if neg_pen_g is not None:
                            res_l = res_l - neg_pen_g
                        out_loc_g[ui] = res_l

                    if out_csls_g is not None:
                        if rh_tr_g is not None:
                            sim_c = sim_g - half_a * rh_tr_g[idxs_g].unsqueeze(1)
                            res_c = _topk_wm_gpu(sim_c, wb_g, L_u)
                        else:
                            res_c = _topk_wm_gpu(sim_g, wb_g, L_u)
                        if csls_shift_g is not None:
                            res_c = res_c - 0.5 * csls_shift_g
                        if neg_pen_g is not None:
                            res_c = res_c - neg_pen_g
                        out_csls_g[ui] = res_c

                if out_loc_g is not None:
                    out_loc = out_loc_g.cpu().numpy()
                if out_csls_g is not None:
                    out_csls = out_csls_g.cpu().numpy()
                del S_full_g, E_tr_g, E_ev_g, rh_tr_g, csls_shift_g, out_loc_g, out_csls_g
            else:
                use_s_full = (N <= 20_000) and (total_refs > N)
                S_full = (E_tr @ E_ev.T) if use_s_full else None

                def _topk_weighted_mean(sim_mat: torch.Tensor, wb_t: torch.Tensor, L: int) -> np.ndarray:
                    kk_max = min(max_k, L)
                    if kk_max < L:
                        vals, ix = torch.topk(sim_mat, kk_max, dim=0, sorted=need_sort)
                    else:
                        if need_sort:
                            vals, ix = torch.sort(sim_mat, dim=0, descending=True)
                        else:
                            vals = sim_mat
                            ix = None
                    acc = torch.zeros(N, dtype=torch.float32)
                    if ix is not None:
                        tw_all = wb_t[ix]
                        for k in knn_ks:
                            kk = min(k, L)
                            vk = vals[:kk]
                            tw = tw_all[:kk]
                            acc.add_((vk * tw).sum(dim=0) / (tw.sum(dim=0) + 1e-8))
                    else:
                        wn = wb_t / (wb_t.sum() + 1e-8)
                        acc.add_(wn @ vals)
                    return (acc * inv_n_ks).numpy()

                def _score_knn_chunk(u_chunk: list[int]) -> None:
                    for ui in u_chunk:
                        idxs = user_items[ui][0]
                        L = len(idxs)
                        wb_t = wb_list[ui]
                        assert wb_t is not None
                        if S_full is not None:
                            sim_t = S_full[idxs]  # (L, N) contiguous row gather
                        else:
                            sim_t = E_tr[idxs] @ E_ev.T  # (L, N)

                        neg_pen = None
                        neg_info = neg_list[ui]
                        if neg_info is not None:
                            n_idx, n_wt = neg_info
                            sim_n = S_full[n_idx] if S_full is not None else (E_tr[n_idx] @ E_ev.T)
                            kn = min(5, len(n_idx))
                            vn, inx = torch.topk(sim_n, kn, dim=0, sorted=False)
                            twn = n_wt[inx]
                            neg_pen = (float(cfg.neg_local_penalty) * ((vn * twn).sum(dim=0) / (twn.sum(dim=0) + 1e-8))).numpy()

                        if out_loc is not None:
                            res_loc = _topk_weighted_mean(sim_t, wb_t, L)
                            if neg_pen is not None:
                                res_loc = res_loc - neg_pen
                            out_loc[ui] = res_loc

                        if out_csls is not None:
                            # Exact two-sided CSLS (RET-04) on 1x cosine scale:
                            # sim(i, j) - 0.5 * alpha * r_tr(i) - 0.5 * alpha * r_ev(j) - neg_pen
                            # keeping `sim_t`, `csls_alpha`, and `neg_pen` on consistent 1x scale.
                            if rh_tr_t is not None:
                                sim_c = sim_t - (0.5 * float(spec.csls_alpha)) * rh_tr_t[idxs].unsqueeze(1)
                                res_csls = _topk_weighted_mean(sim_c, wb_t, L)
                            else:
                                res_csls = _topk_weighted_mean(sim_t, wb_t, L)
                            if csls_shift_np is not None:
                                res_csls = res_csls - 0.5 * csls_shift_np
                            if neg_pen is not None:
                                res_csls = res_csls - neg_pen
                            out_csls[ui] = res_csls

                n_cpu = os.cpu_count() or 4
                # Memory-latency-bound S_full[idxs] + topk scales cleanly across SMT threads (32 on Zen 5)
                n_workers = min(32, max(1, n_cpu))
                if len(active_u) >= 16 and n_workers > 1:
                    prev_threads = torch.get_num_threads()
                    try:
                        torch.set_num_threads(1)
                        u_chunks = [active_u[i::n_workers] for i in range(n_workers)]
                        with ThreadPoolExecutor(max_workers=n_workers) as ex:
                            list(ex.map(_score_knn_chunk, u_chunks))
                    finally:
                        torch.set_num_threads(prev_threads)
                else:
                    _score_knn_chunk(active_u)
                del S_full

    out_r = (W @ E_ev.T).numpy().astype(np.float32) if (need_r and W is not None) else None
    if return_W:
        return out_r, out_loc, out_csls, W
    return out_r, out_loc, out_csls


class EigenRhythmUnifiedV3:
    """ONE single unified user-scoring architecture across ALL discovery regimes."""

    def __init__(
        self,
        views: list[UnifiedViewSpec],
        cfg: UnifiedV3Config | None = None,
        *,
        device: str | torch.device | None = None,
        precomputed_loo_cache: dict[tuple[str, int, bytes], np.ndarray] | None = None,
        precomputed_loo_rhub_cache: dict[tuple[str, int, bytes], np.ndarray] | None = None,
    ):
        if not views:
            raise ValueError("EigenRhythmUnifiedV3 requires at least one UnifiedViewSpec")
        self.views = views
        self.cfg = cfg or UnifiedV3Config()
        self.device = device
        self._loo_cache: dict[tuple[str, int, bytes], np.ndarray] = (
            precomputed_loo_cache if precomputed_loo_cache is not None else {}
        )
        self._loo_rhub_cache: dict[tuple[str, int, bytes], np.ndarray] = (
            precomputed_loo_rhub_cache if precomputed_loo_rhub_cache is not None else {}
        )

    @staticmethod
    def _artist_key(spec_name: str, track_artist_id: np.ndarray | None) -> tuple[str, int, bytes]:
        if track_artist_id is None:
            return (spec_name, -1, b"")
        a = np.ascontiguousarray(track_artist_id, dtype=np.int64)
        return (spec_name, int(a.size), hashlib.blake2b(a.tobytes(), digest_size=8).digest())

    def _get_loo_emb(self, spec: UnifiedViewSpec, track_artist_id: np.ndarray) -> np.ndarray:
        ck = self._artist_key(spec.name, track_artist_id)
        if ck not in self._loo_cache:
            loo_e, _ = make_loo_artist_embeddings(spec.emb, track_artist_id)
            self._loo_cache[ck] = loo_e
        return self._loo_cache[ck]

    @torch.no_grad()
    def _get_loo_rhub(
        self,
        spec: UnifiedViewSpec,
        loo_e: np.ndarray,
        track_artist_id: np.ndarray | None = None,
        k: int = 20,
    ) -> np.ndarray | None:
        if spec.r_hub is None:
            return None
        ck = self._artist_key(spec.name, track_artist_id)
        if ck not in self._loo_rhub_cache:
            N = loo_e.shape[0]
            if N <= 1:
                self._loo_rhub_cache[ck] = np.zeros(N, dtype=np.float32)
            else:
                kk = min(k, N - 1)
                dev_r = torch.device(self.device) if self.device is not None else torch.device("cpu")
                use_gpu_r = dev_r.type == "cuda" and torch.cuda.is_available() and N >= 1024
                Q = torch.from_numpy(np.ascontiguousarray(loo_e, dtype=np.float32)).to(dev_r if use_gpu_r else "cpu")
                K_mat = torch.from_numpy(np.ascontiguousarray(spec.emb, dtype=np.float32)).to(dev_r if use_gpu_r else "cpu")
                arts_t = (
                    torch.from_numpy(np.ascontiguousarray(track_artist_id, dtype=np.int64)).to(dev_r if use_gpu_r else "cpu")
                    if track_artist_id is not None and len(track_artist_id) == N
                    else None
                )
                r = np.zeros(N, dtype=np.float32)
                eff_chunk = max(128, min(1024, int((64 * 1024 * 1024) // max(N, 1)))) if use_gpu_r else 1024
                for i0 in range(0, N, eff_chunk):
                    i1 = min(N, i0 + eff_chunk)
                    sim = Q[i0:i1] @ K_mat.T
                    if arts_t is not None:
                        same_art = arts_t[i0:i1, None] == arts_t[None, :]
                        sim = sim.masked_fill(same_art, -1e9)
                        valid_cnt = (~same_art).sum(dim=1)
                        if int(valid_cnt.min().item()) >= kk:
                            r[i0:i1] = torch.topk(sim, kk, dim=1, sorted=False).values.mean(dim=1).cpu().numpy()
                        else:
                            for ri in range(i1 - i0):
                                vc = int(valid_cnt[ri].item())
                                if vc > 0:
                                    r[i0 + ri] = float(torch.topk(sim[ri], min(kk, vc), sorted=False).values.mean().item())
                                else:
                                    r[i0 + ri] = 0.0
                    else:
                        rows = torch.arange(i1 - i0, device=sim.device)
                        sim[rows, rows + i0] = -1e9
                        r[i0:i1] = torch.topk(sim, kk, dim=1, sorted=False).values.mean(dim=1).cpu().numpy()
                self._loo_rhub_cache[ck] = r
        return self._loo_rhub_cache[ck]

    def score_components(
        self,
        user_items: list[tuple[np.ndarray, np.ndarray]],
        track_artist_id: np.ndarray,
        *,
        user_recs: list[np.ndarray] | None = None,
        dynamicity_v2: np.ndarray | None = None,
        compute_artist_coherence: bool = False,
        user_neg_items: list[tuple[np.ndarray, np.ndarray]] | None = None,
        return_W_dict: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None] | tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray]]:
        """Return `(track_scores (U, N), loo_artist_centroid_scores (U, N) | None)` (plus optional `W_dict`)."""
        U = len(user_items)
        N = self.views[0].emb.shape[0]
        track_tot = np.zeros((U, N), dtype=np.float32)
        art_tot = np.zeros((U, N), dtype=np.float32) if compute_artist_coherence else None
        w_dict: dict[str, np.ndarray] = {}
        w_sum = 0.0

        def _zscore_excl_seen(mat: np.ndarray) -> np.ndarray:
            """Z-score each user row strictly on items outside user's seen history (Audit #5 P1-7)."""
            arr = np.asarray(mat, dtype=np.float32)
            out_z = np.empty_like(arr)
            for ui in range(U):
                row = arr[ui]
                seen_idx = user_items[ui][0] if ui < len(user_items) else ()
                if len(seen_idx) > 0 and len(seen_idx) < N:
                    m = np.ones(N, dtype=bool)
                    m[np.asarray(seen_idx, dtype=np.int64)] = False
                    ref = row[m]
                else:
                    ref = row
                mu = float(ref.mean()) if ref.size > 0 else 0.0
                sd = float(ref.std()) if ref.size > 0 else 1.0
                if sd < 1e-8:
                    sd = 1.0
                out_z[ui] = (row - mu) / sd
            return out_z

        for spec in self.views:
            sr, sl, sc, W_cached = _score_one_view_unified(
                spec, user_items, user_recs, track_artist_id, self.cfg,
                user_neg_items=user_neg_items, return_W=True, device=self.device,
            )
            if return_W_dict and W_cached is not None:
                w_dict[spec.name] = W_cached.numpy()
            if sr is not None:
                track_tot += float(spec.w_ridge) * _zscore_excl_seen(sr)
                w_sum += float(spec.w_ridge)
            if sl is not None:
                track_tot += float(spec.w_local) * _zscore_excl_seen(sl)
                w_sum += float(spec.w_local)
            if sc is not None:
                track_tot += float(spec.w_csls) * _zscore_excl_seen(sc)
                w_sum += float(spec.w_csls)

            if compute_artist_coherence and art_tot is not None:
                loo_e = self._get_loo_emb(spec, track_artist_id)
                loo_rhub = self._get_loo_rhub(spec, loo_e, track_artist_id) if spec.w_csls > 0.0 else None
                # Reuse exact solved Ridge weights W_cached when scoring LOO artist audio centroids!
                asr, asl, asc = _score_one_view_unified(
                    spec, user_items, user_recs, track_artist_id, self.cfg,
                    eval_emb=loo_e, eval_r_hub=loo_rhub,
                    user_neg_items=user_neg_items,
                    precomputed_W=W_cached,
                    device=self.device,
                )
                if asr is not None:
                    art_tot += float(spec.w_ridge) * _zscore_excl_seen(asr)
                if asl is not None:
                    art_tot += float(spec.w_local) * _zscore_excl_seen(asl)
                if asc is not None:
                    art_tot += float(spec.w_csls) * _zscore_excl_seen(asc)

        if w_sum > 0.0:
            track_tot /= w_sum
            if art_tot is not None:
                art_tot /= w_sum

        # Audit #5 P1-7: Prevent chrono_new LOO self-history leak on seen artists (e.g. 2-track seen
        # artist where LOO centroid == user's own history track, giving cos = 1.0). Neutralize LOO
        # artist coherence to 0.0 for tracks belonging to artists already in the user's history.
        if art_tot is not None and U > 0 and N > 0:
            arts_arr = np.asarray(track_artist_id, dtype=np.int64)
            n_art = int(arts_arr.max()) + 1
            if n_art > 0:
                valid_cat = (arts_arr >= 0) & (arts_arr < n_art)
                safe_arts = np.where(valid_cat, arts_arr, 0)
                for ui, (idxs, _w) in enumerate(user_items):
                    if len(idxs) == 0:
                        continue
                    seen_a = arts_arr[np.asarray(idxs, dtype=np.int64)]
                    ok_a = seen_a[(seen_a >= 0) & (seen_a < n_art)]
                    if ok_a.size == 0:
                        continue
                    sm = np.zeros(n_art, dtype=bool)
                    sm[ok_a] = True
                    seen_art_mask = valid_cat & sm[safe_arts]
                    art_tot[ui, seen_art_mask] = 0.0

        if self.cfg.dyn_weight > 0.0 and dynamicity_v2 is not None:
            dyn_b = score_concave_dynamicity_ridge(dynamicity_v2, user_items, lam=8.0, max_bonus=0.20)
            track_tot = zscore_rows(track_tot) + float(self.cfg.dyn_weight) * dyn_b

        if return_W_dict:
            return track_tot, art_tot, w_dict
        return track_tot, art_tot

    def score(
        self,
        user_items: list[tuple[np.ndarray, np.ndarray]],
        track_artist_id: np.ndarray,
        *,
        user_recs: list[np.ndarray] | None = None,
        dynamicity_v2: np.ndarray | None = None,
        artist_coherence_beta: float | None = None,
        artist_coherence_tau: float | None = None,
        known_artist_boost: float | None = None,
        known_track_boost: float | None = None,
        user_neg_items: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> np.ndarray:
        """Compute final unified `(U, N)` score matrix (with optional LOO artist coherence & known-artist affinity)."""
        beta = float(self.cfg.artist_coherence_beta if artist_coherence_beta is None else artist_coherence_beta)
        tau = float(self.cfg.artist_coherence_tau if artist_coherence_tau is None else artist_coherence_tau)
        ka_boost = float(self.cfg.known_artist_boost if known_artist_boost is None else known_artist_boost)
        kt_boost = float(self.cfg.known_track_boost if known_track_boost is None else known_track_boost)

        tr_sc, ar_sc = self.score_components(
            user_items,
            track_artist_id,
            user_recs=user_recs,
            dynamicity_v2=dynamicity_v2,
            compute_artist_coherence=(beta > 0.0),
            user_neg_items=user_neg_items,
        )
        if beta > 0.0 and ar_sc is not None:
            unseen_mask: np.ndarray | None = None
            if self.cfg.artist_coherence_variance_preserve and len(user_items) > 0:
                arts_arr = np.asarray(track_artist_id, dtype=np.int64)
                N_cat = len(arts_arr)
                unseen_mask = np.ones((len(user_items), N_cat), dtype=bool)
                n_art = int(arts_arr.max()) + 1 if N_cat > 0 else 0
                valid_cat = (arts_arr >= 0) & (arts_arr < n_art) if n_art > 0 else np.zeros(N_cat, dtype=bool)
                safe_arts = np.where(valid_cat, arts_arr, 0)
                for ui, (idxs, _w) in enumerate(user_items):
                    if len(idxs) > 0 and n_art > 0:
                        seen_a = arts_arr[np.asarray(idxs, dtype=np.int64)]
                        sm = np.zeros(n_art, dtype=bool)
                        sm[seen_a[(seen_a >= 0) & (seen_a < n_art)]] = True
                        unseen_mask[ui] = ~(valid_cat & sm[safe_arts])
            out = combine_track_and_artist_coherence(
                tr_sc,
                ar_sc,
                track_artist_id,
                beta=beta,
                tau=tau,
                scale_preserve=self.cfg.artist_coherence_scale_preserve,
                variance_preserve=self.cfg.artist_coherence_variance_preserve,
                unseen_mask=unseen_mask,
            )
        else:
            # Always z-score when beta == 0 so known_artist_boost / known_track_boost share the
            # exact same unit-variance scale as the beta > 0 path (RET-08).
            out = zscore_rows(tr_sc) if (ka_boost > 0.0 or kt_boost > 0.0) else tr_sc

        if ka_boost > 0.0:
            # Add AFTER z-scoring so every unseen-artist track (`user_artist_plays == 0`) has EXACTLY 0.0 delta!
            out = (out + ka_boost * compute_known_artist_log_plays(user_items, track_artist_id)).astype(np.float32)
        if kt_boost > 0.0:
            out = (
                out
                + kt_boost
                * compute_known_track_log_plays(
                    user_items,
                    out.shape[1],
                    user_recs=user_recs,
                    rec_boost=self.cfg.rec_boost,
                    rec_pow=self.cfg.rec_pow,
                )
            ).astype(np.float32)
        return out

    def build_session_embedding(self) -> np.ndarray:
        """Concatenate weighted unit-norm views for Regime 4 exponential-recency session scoring."""
        parts = []
        for spec in self.views:
            wt = float(spec.w_ridge + spec.w_local + spec.w_csls)
            if wt <= 0.0:
                continue
            parts.append(math.sqrt(wt) * np.asarray(spec.emb, dtype=np.float32))
        mat = np.concatenate(parts, axis=1)
        mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        return mat.astype(np.float32)


def tune_artist_coherence_beta_internal(
    tr_val_scores: np.ndarray,
    ar_val_scores: np.ndarray,
    val_targets: list[set[int]],
    val_seen: list[set[int]],
    *,
    beta_grid: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80),
    track_artist_id: np.ndarray | None = None,
    tau: float = 0.0,
    scale_preserve: bool = True,
    variance_preserve: bool = True,
    cap: int | None = None,
) -> tuple[float, dict[float, float]]:
    """Tune leave-one-out artist-centroid coherence `beta` strictly on internal pre-cutoff validation!"""
    from eigenrhythm.bench.eval_suite import rank_metrics_from_top
    from eigenrhythm.bench.fast_eval import fast_rank_subset

    U, N = tr_val_scores.shape
    unseen_mask = np.ones((U, N), dtype=bool)
    for ui in range(U):
        if val_seen[ui]:
            unseen_mask[ui, list(val_seen[ui])] = False
    tz = zscore_rows(tr_val_scores)
    az = zscore_rows(ar_val_scores)
    best_b = 0.0
    best_ndcg = -1.0
    scores_by_b: dict[float, float] = {}
    for b in beta_grid:
        if track_artist_id is not None:
            comb = combine_track_and_artist_coherence(
                tr_val_scores,
                ar_val_scores,
                track_artist_id,
                beta=float(b),
                tau=float(tau),
                scale_preserve=bool(scale_preserve),
                variance_preserve=bool(variance_preserve),
                unseen_mask=unseen_mask,
            )
        else:
            comb = tz + float(b) * az
        nds = []
        for ui in range(U):
            tgts = val_targets[ui]
            if not tgts:
                continue
            uh = np.where(unseen_mask[ui])[0]
            if cap is not None and int(cap) > 0 and track_artist_id is not None:
                from eigenrhythm.bench.eval_p6b import capped_top_k_from_sorted

                ord_u = uh[np.argsort(-comb[ui, uh], kind="mergesort")]
                top = capped_top_k_from_sorted(ord_u, track_artist_id, top_k=20, max_per_artist=int(cap))
            else:
                top = fast_rank_subset(comb[ui], uh, top_k=20)
            nds.append(rank_metrics_from_top(top, tgts, k_ndcg=20, k_rec=20)["ndcg"])
        mean_nd = float(np.mean(nds)) if nds else 0.0
        scores_by_b[float(b)] = round(mean_nd, 5)
        if mean_nd > best_ndcg:
            best_ndcg = mean_nd
            best_b = float(b)
    return best_b, scores_by_b
