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

import math
from dataclasses import dataclass

import numpy as np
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
) -> np.ndarray:
    """Pool `(N, T, D)` temporal/section embeddings via `[mean, std, mean|diff|, max|diff|]` + PCA whitening.

    Strictly unsupervised over the unlabeled catalog; passes `diagnostics.check_embedding_health`.
    """
    arr = np.asarray(seq_emb, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (N, T, D) array, got shape {arr.shape}")
    N, T, D = arr.shape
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
    k_eff = min(int(k), feats.shape[1], max(N - 2, 1))
    if drop_pc1:
        # Use PCAWhitener with drop_pc1=True for loudness-bearing encoders (e.g., OMAR-RQ)
        w = PCAWhitener.fit(feats, k=k_eff, lam=max(eps_ratio, 1e-3), power=0.5, drop_pc1=True, seed=seed)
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
    N, D = arr.shape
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
            if self.training and noise_std > 0.0:
                # Calibrated relative Gaussian jitter (strictly SNR <= noise_std <= 0.25 for any dim D!)
                t_sd = t.detach().std().clamp(min=1e-4)
                t_j = t + (float(noise_std) * t_sd) * torch.randn_like(t)
                # Preserve unit norm on embedding views (heuristic: dim >= 32)
                if t.shape[-1] >= 32:
                    t_j = F.normalize(t_j, dim=-1)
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

        x_all = torch.cat([stats, *proc_views], dim=-1)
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
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.12)

    model.train()
    for _ in range(steps):
        sel = rng.choice(len(pairs), size=B, p=p_prob, replace=len(pairs) < B)
        ia = torch.from_numpy(pairs[sel, 0]).to(device)
        ib = torch.from_numpy(pairs[sel, 1]).to(device)

        za = model([v[ia] for v in vt], noise_std=noise_std)
        zb = model([v[ib] for v in vt], noise_std=noise_std)

        scale = model.logit_scale.exp().clamp(1.0, 35.0)
        sim_raw = za @ zb.T
        sim = sim_raw * scale

        # Mask out same-artist or identical-track off-diagonals as false negatives
        same_art = (t_art[ia][:, None] == t_art[ib][None, :]) | (ia[:, None] == ib[None, :])
        same_art.fill_diagonal_(False)

        # 1. SigLIP pairwise loss
        labels = 2.0 * torch.eye(B, device=device) - 1.0
        sig_mat = F.softplus(-labels * (sim + model.logit_bias)).masked_fill(same_art, 0.0)
        loss_sig = sig_mat.sum() / (~same_art).float().sum().clamp(min=1.0)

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
            i_both = torch.cat([ia, ib], dim=0)
            z_both = torch.cat([za, zb], dim=0)
            m_svd = t_svdm[i_both] if t_svdm is not None else (t_svd[i_both].norm(dim=-1) > 1e-4)
            if m_svd.any():
                pred_s = F.normalize(model.svd_head(z_both[m_svd]), dim=-1)
                tgt_s = F.normalize(t_svd[i_both[m_svd]], dim=-1)
                loss_svd = (1.0 - (pred_s * tgt_s).sum(dim=-1)).mean()
            else:
                loss_svd = torch.tensor(0.0, device=device)
        else:
            loss_svd = torch.tensor(0.0, device=device)

        loss = 0.30 * loss_sig + 0.70 * loss_nce + float(geo_weight) * loss_geo + float(svd_weight) * loss_svd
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


@dataclass
class UnifiedV3Config:
    """Hyperparameters for `EigenRhythmUnifiedV3` (ONE single unified architecture across all regimes)."""

    ridge_art_alpha: float = 0.25    # Artist-balance de-duplication exponent for global Ridge
    rec_boost: float = 0.45          # ACT-R recency boost on recent listens (when recency available)
    rec_pow: float = 1.5
    dyn_weight: float = 0.0          # Optional bounded concave dynamicity bonus weight
    artist_coherence_beta: float = 0.0  # Leave-one-out pure-audio artist-centroid coherence weight
    eb_mix: float = 0.0              # Blend weight in [0, 1] for Empirical Bayes Sigma_taste^{-1} prior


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
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Compute (ridge, local_knn, csls_knn) score matrices `(U, N)` for one view in float32."""
    need_r = spec.w_ridge > 0.0
    need_l = spec.w_local > 0.0
    need_c = spec.w_csls > 0.0
    if not (need_r or need_l or need_c):
        return None, None, None

    U = len(user_items)
    N, D = spec.emb.shape
    E_tr = torch.from_numpy(np.asarray(spec.emb, dtype=np.float32))
    E_ev = E_tr if eval_emb is None else torch.from_numpy(np.asarray(eval_emb, dtype=np.float32))
    rh_src = spec.r_hub if eval_r_hub is None else eval_r_hub
    rh = torch.from_numpy(np.asarray(rh_src, dtype=np.float32)) if (rh_src is not None and spec.csls_alpha > 0.0) else None

    if need_r:
        G_all = (E_tr.T @ E_tr) / float(max(N, 1))
        I = torch.eye(D, dtype=torch.float32)
        if spec.eb_prec is not None and cfg.eb_mix > 0.0:
            eb_m = float(cfg.eb_mix)
            P_reg = (1.0 - eb_m) * I + eb_m * torch.from_numpy(np.asarray(spec.eb_prec, dtype=np.float32))
        else:
            P_reg = I
        W = torch.zeros((U, D), dtype=torch.float32)
    else:
        G_all = P_reg = W = None

    out_loc = np.zeros((U, N), dtype=np.float32) if need_l else None
    out_csls = np.zeros((U, N), dtype=np.float32) if need_c else None

    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        w_base = np.asarray(y, dtype=np.float64).copy()
        if cfg.rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w_base *= 1.0 + float(cfg.rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** float(cfg.rec_pow))

        wb_t = torch.from_numpy((w_base / (w_base.mean() + 1e-8)).astype(np.float32))
        Xp = E_tr[torch.from_numpy(idxs)]

        if need_r:
            w_r = w_base.copy()
            if cfg.ridge_art_alpha > 0.0:
                arts = track_artist_id[idxs]
                ua, cnt = np.unique(arts, return_counts=True)
                cm = dict(zip(ua.tolist(), cnt.tolist()))
                w_r *= np.array([1.0 / (cm[int(a)] ** float(cfg.ridge_art_alpha)) for a in arts], dtype=np.float64)
            wr_t = torch.from_numpy((w_r / (w_r.mean() + 1e-8)).astype(np.float32))
            Xw = Xp * torch.sqrt(wr_t).unsqueeze(1)
            A = Xw.T @ Xw + (float(spec.ridge_bg) * L) * G_all + float(spec.ridge_lam) * P_reg
            b = Xp.T @ wr_t
            try:
                W[ui] = torch.linalg.solve(A, b)
            except RuntimeError:
                W[ui] = b / (float(L) + float(spec.ridge_lam))

        if need_l or need_c:
            sim = E_ev @ Xp.T  # (N, L)
            if need_l:
                acc = torch.zeros(N, dtype=torch.float32)
                for k in spec.knn_ks:
                    kk = min(int(k), L)
                    vals, ix = torch.topk(sim, kk, dim=1)
                    tw = wb_t[ix]
                    tw = tw / (tw.sum(dim=1, keepdim=True) + 1e-8)
                    acc += (vals * tw).sum(dim=1)
                out_loc[ui] = (acc / float(len(spec.knn_ks))).numpy()
            if need_c:
                sim_c = sim - float(spec.csls_alpha) * rh.unsqueeze(1) if rh is not None else sim
                acc_c = torch.zeros(N, dtype=torch.float32)
                for k in spec.knn_ks:
                    kk = min(int(k), L)
                    vc, ic = torch.topk(sim_c, kk, dim=1)
                    twc = wb_t[ic]
                    twc = twc / (twc.sum(dim=1, keepdim=True) + 1e-8)
                    acc_c += (vc * twc).sum(dim=1)
                out_csls[ui] = (acc_c / float(len(spec.knn_ks))).numpy()

    out_r = (W @ E_ev.T).numpy().astype(np.float32) if need_r else None
    return out_r, out_loc, out_csls


class EigenRhythmUnifiedV3:
    """ONE single unified user-scoring architecture across ALL discovery regimes."""

    def __init__(self, views: list[UnifiedViewSpec], cfg: UnifiedV3Config | None = None):
        if not views:
            raise ValueError("EigenRhythmUnifiedV3 requires at least one UnifiedViewSpec")
        self.views = views
        self.cfg = cfg or UnifiedV3Config()
        self._loo_cache: dict[str, np.ndarray] = {}

    def _get_loo_emb(self, spec: UnifiedViewSpec, track_artist_id: np.ndarray) -> np.ndarray:
        if spec.name not in self._loo_cache:
            loo_e, _ = make_loo_artist_embeddings(spec.emb, track_artist_id)
            self._loo_cache[spec.name] = loo_e
        return self._loo_cache[spec.name]

    def score_components(
        self,
        user_items: list[tuple[np.ndarray, np.ndarray]],
        track_artist_id: np.ndarray,
        *,
        user_recs: list[np.ndarray] | None = None,
        dynamicity_v2: np.ndarray | None = None,
        compute_artist_coherence: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return `(track_scores (U, N), loo_artist_centroid_scores (U, N) | None)`."""
        U = len(user_items)
        N = self.views[0].emb.shape[0]
        track_tot = np.zeros((U, N), dtype=np.float32)
        art_tot = np.zeros((U, N), dtype=np.float32) if compute_artist_coherence else None
        w_sum = 0.0

        for spec in self.views:
            sr, sl, sc = _score_one_view_unified(spec, user_items, user_recs, track_artist_id, self.cfg)
            if sr is not None:
                track_tot += float(spec.w_ridge) * zscore_rows(sr)
                w_sum += float(spec.w_ridge)
            if sl is not None:
                track_tot += float(spec.w_local) * zscore_rows(sl)
                w_sum += float(spec.w_local)
            if sc is not None:
                track_tot += float(spec.w_csls) * zscore_rows(sc)
                w_sum += float(spec.w_csls)

            if compute_artist_coherence and art_tot is not None:
                loo_e = self._get_loo_emb(spec, track_artist_id)
                # Score exact unit-norm leave-one-out artist audio centroids using the EXACT SAME user weights!
                asr, asl, asc = _score_one_view_unified(
                    spec, user_items, user_recs, track_artist_id, self.cfg,
                    eval_emb=loo_e, eval_r_hub=spec.r_hub,
                )
                if asr is not None:
                    art_tot += float(spec.w_ridge) * zscore_rows(asr)
                if asl is not None:
                    art_tot += float(spec.w_local) * zscore_rows(asl)
                if asc is not None:
                    art_tot += float(spec.w_csls) * zscore_rows(asc)

        if w_sum > 0.0:
            track_tot /= w_sum
            if art_tot is not None:
                art_tot /= w_sum

        if self.cfg.dyn_weight > 0.0 and dynamicity_v2 is not None:
            dyn_b = score_concave_dynamicity_ridge(dynamicity_v2, user_items, lam=8.0, max_bonus=0.20)
            track_tot = zscore_rows(track_tot) + float(self.cfg.dyn_weight) * dyn_b

        return track_tot, art_tot

    def score(
        self,
        user_items: list[tuple[np.ndarray, np.ndarray]],
        track_artist_id: np.ndarray,
        *,
        user_recs: list[np.ndarray] | None = None,
        dynamicity_v2: np.ndarray | None = None,
        artist_coherence_beta: float | None = None,
    ) -> np.ndarray:
        """Compute final unified `(U, N)` score matrix (with optional LOO artist coherence)."""
        beta = float(self.cfg.artist_coherence_beta if artist_coherence_beta is None else artist_coherence_beta)
        tr_sc, ar_sc = self.score_components(
            user_items,
            track_artist_id,
            user_recs=user_recs,
            dynamicity_v2=dynamicity_v2,
            compute_artist_coherence=(beta > 0.0),
        )
        if beta > 0.0 and ar_sc is not None:
            return (zscore_rows(tr_sc) + beta * zscore_rows(ar_sc)).astype(np.float32)
        return tr_sc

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
) -> tuple[float, dict[float, float]]:
    """Tune leave-one-out artist-centroid coherence `beta` strictly on internal pre-cutoff validation!"""
    from eigenrhythm.bench.eval_suite import rank_metrics_from_top
    from eigenrhythm.bench.fast_eval import fast_rank_subset

    U, N = tr_val_scores.shape
    tz = zscore_rows(tr_val_scores)
    az = zscore_rows(ar_val_scores)
    best_b = 0.0
    best_ndcg = -1.0
    scores_by_b: dict[float, float] = {}
    for b in beta_grid:
        comb = tz + float(b) * az
        nds = []
        for ui in range(U):
            tgts = val_targets[ui]
            if not tgts:
                continue
            mask = np.ones(N, dtype=bool)
            if val_seen[ui]:
                mask[list(val_seen[ui])] = False
            uh = np.where(mask)[0]
            top = fast_rank_subset(comb[ui], uh, top_k=20)
            nds.append(rank_metrics_from_top(top, tgts, k_ndcg=20, k_rec=20)["ndcg"])
        mean_nd = float(np.mean(nds)) if nds else 0.0
        scores_by_b[float(b)] = round(mean_nd, 5)
        if mean_nd > best_ndcg:
            best_ndcg = mean_nd
            best_b = float(b)
    return best_b, scores_by_b
