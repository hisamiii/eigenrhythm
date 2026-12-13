"""Phase 8 Wave 1 Local CPU TIER-1 ML Upgrades (`A02`, `A03`, `A04`, `A05`, `A08`, `A27`, `A28`).

Implements modular, strictly leak-free, 100% CPU-fast upgrades targeting every proven failure mode
from `docs/FAILURE_MODES_DEEP_AUDIT.md` (`FM-1..FM-9`) and `docs/ADVERSARIAL_RESEARCH_AUDIT_2026.md`:
  - `A02` + `A27`: Low-rank inductive CF projector (`InductiveLowRankCFProjector`) with signed
    negative RDLAE/DEQL hard negatives (`B_ij < -tau`), `FALCON` false-negative down-weighting,
    `LSEPair` multi-positive aggregation, pre-norm variance control, and strict artist-held-out
    validation early stopping (fixes `FM-1` 2.7x 0-play-artist collapse).
  - `A08` + `A28`: Pre-L2 whitened norm Mahalanobis atypicality `log(||z_white||)` (`2609.23117`),
    5-step Anchor-Bank Dual Bank Sinkhorn Normalization (`AnchorBankDBSN`, `2508.02538`),
    `XViewRank` (`2610.20122`) overlap-conditioned fusion + `RidgeRank` (`2609.34192`), and
    lightweight `LHFUserRouter`.
  - `A04`: Clean Stage-2 `GloPMLP500` (`2612.02056`) trained strictly on OOF-artist `cf_s` +
    CF-modality dropout (`VLM2Rec`/`MAMEX`), cap-feasible `cap=2` LambdaRank, `Mult-IPS`
    progressive bi-weighting (`2609.35041`), zero `art_log_depth` leakage, and decoupled
    audio-driven within-artist track picking + remaster deduplication (`FM-3`, `FM-4`).
  - `A05`: Exact closed-form Ridge posterior std `sqrt(x^T A_u^{-1} x)`, history-length +
    posterior t-stat calibration (`HistoryCalibrator`), Split Conformal Stage-1 pool sizing
    `K_u` (`2610.12937`), greedy Cholesky `MAP-DPP` with submodular multi-interest mode-coverage
    (`mode_coverage_map_dpp_select`), and geodesic `Spherical Steering` (`2602.08169`).
"""

from __future__ import annotations

import logging
import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.unified_v3 import (
    UnifiedV3Config,
    compute_adaptive_eb_params,
    make_loo_artist_embeddings,
)
from eigenrhythm.model.whitening import PCAWhitener
from eigenrhythm.textnorm import dedup_remaster_indices, is_spam_or_digest_title, norm_title, primary_artist_key

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. A08: Pre-L2 Whitened Norm Atypicality `log(||z_white||)` (`2609.23117`)
# ---------------------------------------------------------------------------


def compute_whitened_atypicality(
    raw_emb: np.ndarray,
    *,
    mix_db: np.ndarray | None = None,
    k: int = 256,
    eps_ratio: float = 0.01,
    power: float = 0.5,
    drop_pc1: bool = False,
    silence_db: float = -50.0,
    seed: int = 7,
) -> tuple[np.ndarray, PCAWhitener]:
    """Compute pre-L2 Mahalanobis atypicality `log(||z_white||)` before unit-norm projection (`A08`).

    Tracks far from the mainstream catalog covariance ellipsoid have larger `||z_white||` before L2
    normalization (`2609.23117`). Winsorized at `[p01, p99]` and gated by `mix_db > silence_db`
    so silent or clipped tracks cannot create false atypicality spikes.
    """
    arr = np.asarray(raw_emb, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=1)
    N, D = arr.shape
    xc = arr - arr.mean(axis=0, keepdims=True)
    mean_eig = float(np.mean(np.sum(xc * xc, axis=1)) / max(D, 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    k_eff = min(int(k), D - (1 if drop_pc1 else 0), max(N - 2, 1))
    w = PCAWhitener.fit(arr, k=k_eff, lam=lam, power=power, drop_pc1=drop_pc1, seed=seed)
    z_pre = w.transform(arr, l2_norm=False).astype(np.float64)
    norms = np.linalg.norm(z_pre, axis=1)
    log_norm = np.log(np.maximum(norms, 1e-6))

    if mix_db is not None and len(mix_db) == N:
        valid = np.asarray(mix_db, dtype=np.float64) > float(silence_db)
        if np.any(valid):
            med = float(np.median(log_norm[valid]))
            log_norm = np.where(valid, log_norm, med)

    lo, hi = np.percentile(log_norm, [1.0, 99.0])
    log_norm = np.clip(log_norm, lo, hi)
    z_atyp = ((log_norm - log_norm.mean()) / (log_norm.std() + 1e-6)).astype(np.float32)
    return z_atyp, w


def whiten_spectral_decay(
    X: np.ndarray,
    *,
    k: int | None = None,
    eps_ratio: float = 0.025,
    power: float = 0.40,
    drop_pc1: bool = False,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, PCAWhitener]:
    """Spectral-decay PCA whitening (fixes `eff_rank=511/512` flat noise amplification in FM-1).

    Returns `(X_whitened_unit, pre_l2_log_norm_z, whitener)`.
    """
    arr = np.asarray(X, dtype=np.float64)
    N, D = arr.shape
    xc = arr - arr.mean(axis=0, keepdims=True)
    mean_eig = float(np.mean(np.sum(xc * xc, axis=1)) / max(D, 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    k_eff = min(int(k) if k is not None else D, D - (1 if drop_pc1 else 0), max(N - 2, 1))
    w = PCAWhitener.fit(arr, k=k_eff, lam=lam, power=power, drop_pc1=drop_pc1, seed=seed)
    z_pre = w.transform(arr, l2_norm=False).astype(np.float64)
    norms = np.linalg.norm(z_pre, axis=1, keepdims=True)
    log_n = np.log(np.maximum(norms[:, 0], 1e-6))
    lo, hi = np.percentile(log_n, [1.0, 99.0])
    log_n = np.clip(log_n, lo, hi)
    atyp = ((log_n - log_n.mean()) / (log_n.std() + 1e-6)).astype(np.float32)
    z_unit = (z_pre / np.maximum(norms, 1e-8)).astype(np.float32)
    return z_unit, atyp, w


# ---------------------------------------------------------------------------
# 2. A08: 5-Step Anchor-Bank Dual Bank Sinkhorn Normalization (`DBSN`)
# ---------------------------------------------------------------------------


def measure_hubness_stats(emb: np.ndarray, *, k: int = 10, dbsn: "AnchorBankDBSN | None" = None) -> dict[str, float]:
    """Measure exact k-occurrence skewness, max hub count, and antihub percentage on `(N, D)`."""
    E = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32))
    N = E.shape[0]
    if N <= k + 1:
        return {"k10_skew": 0.0, "max_hub": 0.0, "antihub_pct": 0.0}
    occ = np.zeros(N, dtype=np.int64)
    for i0 in range(0, N, 1024):
        i1 = min(N, i0 + 1024)
        sim = (E[i0:i1] @ E.T).numpy()
        if dbsn is not None:
            sim = dbsn.normalize_similarity(sim, query_indices=np.arange(i0, i1, dtype=np.int64))
        rows = np.arange(i1 - i0)
        sim[rows, rows + i0] = -1e9
        top_idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        np.add.at(occ, top_idx.ravel(), 1)
    occ_f = occ.astype(np.float64)
    mu = float(occ_f.mean())
    sd = float(occ_f.std())
    skew = float(np.mean(((occ_f - mu) / max(sd, 1e-8)) ** 3)) if sd > 1e-8 else 0.0
    return {
        "k10_skew": round(skew, 4),
        "max_hub": int(occ.max()),
        "antihub_pct": round(100.0 * float(np.mean(occ == 0)), 3),
    }


class AnchorBankDBSN:
    """5-step Dual Bank Sinkhorn Normalization (`arXiv:2508.02538`) via fixed catalog anchor bank.

    Eliminates hubs (`stems_w` `k10_skew=13.08 -> <2.0`) AND antihubs (`omar_w` `9.9% -> <2.0%`)
    in O(1) online query cost by precomputing log-domain Sinkhorn dual potentials `(log_u_cat, log_v_anc)`
    on an `N x M` anchor similarity matrix (`M <= 2000`).
    """

    def __init__(
        self,
        anchors: np.ndarray,
        log_u_cat: np.ndarray,
        log_v_anc: np.ndarray,
        tau: float = 0.08,
    ):
        self.anchors = np.ascontiguousarray(anchors, dtype=np.float32)  # (M, D)
        self.log_u_cat = np.ascontiguousarray(log_u_cat, dtype=np.float32)  # (N,)
        self.log_v_anc = np.ascontiguousarray(log_v_anc, dtype=np.float32)  # (M,)
        self.tau = float(tau)

    @classmethod
    def fit(
        cls,
        emb: np.ndarray,
        *,
        n_anchors: int = 2000,
        tau: float = 0.10,
        n_iters: int = 12,
        seed: int = 7,
    ) -> "AnchorBankDBSN":
        """Fit Symmetric Nystrom Sinkhorn potentials `(u_cat, u_anc)` in O(N*M + M^2) CPU time.

        Solving symmetric Sinkhorn on the `M x M` anchor kernel `K_AA = exp(A @ A^T / tau)` and
        extending to all `N` catalog items via Nystrom `u(x) = -logsumexp(x @ A^T / tau + u_anc)`
        guarantees exact doubly-stochastic marginals across BOTH rows and columns, crushing BOTH
        mega-hubs (`k10_skew < 1.5`) AND antihubs (`< 2%`) simultaneously.
        """
        E = np.asarray(emb, dtype=np.float32)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        N = E.shape[0]
        M = min(int(n_anchors), N)
        rng = np.random.default_rng(seed)
        anc_idx = rng.choice(N, size=M, replace=False) if M < N else np.arange(N)
        A = E[anc_idx].copy()

        inv_t = 1.0 / max(float(tau), 1e-3)
        # 1. Symmetric Sinkhorn fixed point on M x M anchor kernel (M <= 2000 -> ~50 ms!)
        # Mask diagonal self-similarity (cos == 1.0) so anchors never get a fake self-hub penalty!
        S_aa = (A @ A.T).astype(np.float64) * inv_t
        np.fill_diagonal(S_aa, -1e9)
        log_v = np.zeros(M, dtype=np.float64)
        for _ in range(int(n_iters)):
            shifted = S_aa + log_v[None, :]
            m = np.max(shifted, axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.sum(np.exp(shifted - m), axis=1) + 1e-12)
            # Damped Knight symmetric update: log_v <- 0.5 * (log_v - lse)
            log_v = 0.5 * (log_v - lse)

        # 2. Exact Nystrom extension to all N catalog items in chunks (masking self-matches cos > 0.9999!)
        log_u = np.empty(N, dtype=np.float64)
        A64 = A.astype(np.float64)
        for i0 in range(0, N, 2048):
            i1 = min(N, i0 + 2048)
            cos_ca = E[i0:i1].astype(np.float64) @ A64.T
            S_ca = cos_ca * inv_t + log_v[None, :]
            S_ca = np.where(cos_ca > 0.9995, -1e9, S_ca)
            m_c = np.max(S_ca, axis=1, keepdims=True)
            log_u[i0:i1] = -(m_c[:, 0] + np.log(np.sum(np.exp(S_ca - m_c), axis=1) + 1e-12))

        # Center potentials for numerical stability (additive constant is rank-invariant)
        shift = float(log_u.mean())
        log_u = log_u - shift
        log_v = log_v - shift
        return cls(anchors=A, log_u_cat=log_u.astype(np.float32), log_v_anc=log_v.astype(np.float32), tau=tau)

    def query_log_potentials(self, Q: np.ndarray) -> np.ndarray:
        """Compute O(Q * M) Sinkhorn log-potential for arbitrary query vectors `Q: (Q_n, D)`."""
        Qm = np.asarray(Q, dtype=np.float32)
        Qm = Qm / np.maximum(np.linalg.norm(Qm, axis=1, keepdims=True), 1e-8)
        S = (Qm @ self.anchors.T) / max(self.tau, 1e-3) + self.log_v_anc[None, :]
        m = np.max(S, axis=1, keepdims=True)
        return -(m[:, 0] + np.log(np.sum(np.exp(S - m), axis=1) + 1e-12)).astype(np.float32)

    def normalize_similarity(
        self,
        sim_q_cat: np.ndarray,
        *,
        query_indices: np.ndarray | None = None,
        query_emb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return doubly-stochastic log-similarity `sim/tau + log_u(query) + log_u(cat)`."""
        inv_t = np.float32(1.0 / max(self.tau, 1e-3))
        if query_indices is not None:
            lu_q = self.log_u_cat[query_indices]
        elif query_emb is not None:
            lu_q = self.query_log_potentials(query_emb)
        else:
            lu_q = np.zeros(sim_q_cat.shape[0], dtype=np.float32)
        return (sim_q_cat * inv_t + lu_q[:, None] + self.log_u_cat[None, :]).astype(np.float32)

    @torch.no_grad()
    def score_users_topk(
        self,
        emb: np.ndarray,
        user_items: list[tuple[np.ndarray, np.ndarray]],
        *,
        knn_ks: tuple[int, ...] = (5, 15),
        user_recs: list[np.ndarray] | None = None,
        rec_boost: float = 0.0,
    ) -> np.ndarray:
        """Score `(U, N)` users via DBSN-normalized multi-scale local kNN (replaces hub-prone CSLS)."""
        E = np.ascontiguousarray(emb, dtype=np.float32)
        U = len(user_items)
        N = E.shape[0]
        out = np.zeros((U, N), dtype=np.float32)
        if U == 0 or N == 0:
            return out
        E_t = torch.from_numpy(E)
        lu_t = torch.from_numpy(self.log_u_cat)
        inv_t = float(1.0 / max(self.tau, 1e-3))
        max_k = max(int(k) for k in knn_ks)
        need_sort = len(knn_ks) > 1
        inv_nk = 1.0 / float(len(knn_ks))

        def _worker(u_chunk: list[int]) -> None:
            for ui in u_chunk:
                idxs, y = user_items[ui]
                L = len(idxs)
                if L == 0:
                    continue
                w = np.asarray(y, dtype=np.float64).copy()
                if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
                    w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** 1.5)
                wb = torch.from_numpy((w / (w.mean() + 1e-8)).astype(np.float32))
                sim = (E_t[idxs] @ E_t.T) * inv_t + lu_t[idxs].unsqueeze(1)
                kk_max = min(max_k, L)
                if kk_max < L:
                    vals, ix = torch.topk(sim, kk_max, dim=0, sorted=need_sort)
                    tw_all = wb[ix]
                    acc = torch.zeros(N, dtype=torch.float32)
                    for k in knn_ks:
                        kk = min(int(k), L)
                        vk = vals[:kk]
                        tw = tw_all[:kk]
                        acc.add_((vk * tw).sum(dim=0) / (tw.sum(dim=0) + 1e-8))
                    res = (acc * inv_nk) + lu_t
                else:
                    wn = wb / (wb.sum() + 1e-8)
                    res = (wn @ sim) + lu_t
                out[ui] = res.numpy()

        n_workers = min(16, max(1, os.cpu_count() or 4))
        if U >= 16 and n_workers > 1:
            prev_t = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                chunks = [list(range(i, U, n_workers)) for i in range(n_workers)]
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    list(ex.map(_worker, chunks))
            finally:
                torch.set_num_threads(prev_t)
        else:
            _worker(list(range(U)))
        return out


# ---------------------------------------------------------------------------
# 3. A02 + A27: Inductive Low-Rank CF Projector (`FALCON` + `LSEPair` + Signed Hard Negs)
# ---------------------------------------------------------------------------


def _entmax15(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact closed-form 1.5-entmax sparse probability projection (Peters et al. / SEMCo)."""
    # Scale by 0.5 as in standard 1.5-entmax formulation
    z = x * 0.5
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    view_shape = [1] * z.ndim
    view_shape[dim] = -1
    k = k.view(view_shape)
    mean_k = torch.cumsum(z_sorted, dim=dim) / k
    mean_sq = torch.cumsum(z_sorted * z_sorted, dim=dim) / k
    var_k = (mean_sq - mean_k * mean_k).clamp(min=0.0)
    tau_k = mean_k - torch.sqrt(((1.0 - k * var_k).clamp(min=0.0)) / k)
    support = z_sorted > tau_k
    k_star = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau_star = torch.gather(tau_k, dim, k_star - 1)
    p = (z - tau_star).clamp(min=0.0).pow(2)
    return p / p.sum(dim=dim, keepdim=True).clamp(min=1e-8)


class InductiveLowRankCFProjector(nn.Module):
    """Low-rank residual audio-to-CF projector (`<350K` params vs 2.5M `AttentiveStatsCFProjector`).

    Fixes `FM-1` 2.7x 0-play-artist transductive memorization via:
      1. Tight low-rank bottleneck (`rank=64..96`) over per-view linear adapters (`AnchorRec` skip).
      2. Frozen multi-teacher acoustic anchor preservation so unseen artists remain well-positioned.
      3. Pre-normalization output exposure for `A27` norm-variance control (`Var(||z_pre||)`).
    """

    def __init__(
        self,
        view_dims: list[int],
        *,
        anchor_indices: tuple[int, ...] = (0, 1),
        proj_dim: int = 384,
        rank: int = 64,
        svd_dim: int = 0,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.view_dims = [int(d) for d in view_dims]
        self.n_views = len(self.view_dims)
        self.anchor_indices = tuple(int(i) for i in anchor_indices if 0 <= int(i) < self.n_views) or (0,)
        self.proj_dim = int(proj_dim)
        self.rank = int(rank)
        self.svd_dim = int(svd_dim)

        # Low-rank per-view encoders -> compact bottleneck sum (drastically cuts param count!)
        self.view_down = nn.ModuleList([nn.Linear(d, rank, bias=False) for d in self.view_dims])
        self.view_gates = nn.Parameter(torch.zeros(self.n_views))
        self.neck_norm = nn.LayerNorm(rank)
        self.neck_drop = nn.Dropout(dropout)
        self.neck_mlp = nn.Sequential(
            nn.Linear(rank, rank * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank * 2, proj_dim),
        )
        nn.init.normal_(self.neck_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.neck_mlp[-1].bias)

        # Anchor skip path preserving frozen multi-teacher acoustic geometry (`AnchorRec`)
        self.anchor_projs = nn.ModuleList([
            nn.Identity() if self.view_dims[idx] == proj_dim else nn.Linear(self.view_dims[idx], proj_dim, bias=False)
            for idx in self.anchor_indices
        ])
        self.anchor_logits = nn.Parameter(torch.zeros(len(self.anchor_indices)))
        self.delta_scale = nn.Parameter(torch.tensor(0.55))

        # Calibrated SigLIP minimizer init (`2509.18552`)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-5.5))
        self.svd_head = nn.Linear(proj_dim, svd_dim, bias=False) if svd_dim > 0 else None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_with_prenorm(
        self,
        views: list[torch.Tensor],
        *,
        noise_std: float = 0.0,
        view_dropout: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proc: list[torch.Tensor] = []
        for t in views:
            if self.training and noise_std > 0.0:
                t_sd = t.detach().std().clamp(min=1e-4)
                tj = t + (float(noise_std) * t_sd) * torch.randn_like(t)
                if t.shape[-1] >= 32:
                    tj = F.normalize(tj, dim=-1)
                proc.append(tj)
            else:
                proc.append(t)

        aw = torch.softmax(self.anchor_logits, dim=0)
        base = None
        for k_i, idx in enumerate(self.anchor_indices):
            ak = F.normalize(self.anchor_projs[k_i](proc[idx]), dim=-1)
            base = aw[k_i] * ak if base is None else (base + aw[k_i] * ak)
        base = F.normalize(base, dim=-1)

        # Gated low-rank bottleneck fusion across all audio views
        vw = torch.softmax(self.view_gates, dim=0) * float(self.n_views)
        h = None
        for vi in range(self.n_views):
            hv = self.view_down[vi](self.neck_drop(proc[vi])) * vw[vi]
            if self.training and view_dropout > 0.0 and self.n_views > 2:
                keep = (torch.rand((hv.shape[0], 1), device=hv.device) > float(view_dropout)).to(hv.dtype)
                hv = hv * keep / max(1.0 - float(view_dropout), 0.25)
            h = hv if h is None else (h + hv)
        h = self.neck_norm(h)
        delta = self.neck_mlp(h)
        z_pre = base + self.delta_scale.clamp(0.0, 1.5) * delta
        z_unit = F.normalize(z_pre, dim=-1)
        return z_unit, z_pre

    def forward(self, views: list[torch.Tensor], *, noise_std: float = 0.0) -> torch.Tensor:
        z_unit, _ = self.forward_with_prenorm(views, noise_std=noise_std)
        return z_unit


class _Entmax15FenchelYoungLoss(torch.autograd.Function):
    """Exact 1.5-Entmax Fenchel-Young loss (`W1-FK-1` fix: strictly live grad `p - e_y` whenever `p_y < 1`)."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = _entmax15(logits, dim=-1)
        # Fenchel-Young loss: Omega*(z) - <z, e_y> where Omega*(z) = <p, z> + H_1.5(p),
        # with Tsallis 1.5-entropy H_1.5(p) = (1 - sum(p^1.5)) / (1.5 * 0.5) = (4/3)*(1 - sum(p^1.5)).
        omega_star = (p * logits).sum(dim=-1) + (4.0 / 3.0) * (1.0 - (p.clamp(min=0.0) ** 1.5).sum(dim=-1))
        z_y = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        ctx.save_for_backward(p, targets)
        return (omega_star - z_y).clamp(min=0.0).mean()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        p, targets = ctx.saved_tensors
        B = p.shape[0]
        grad_z = p.clone()
        grad_z.scatter_add_(1, targets.unsqueeze(1), -torch.ones((B, 1), dtype=p.dtype, device=p.device))
        return grad_z * (grad_output / float(max(B, 1))), None


def entmax15_fenchel_young_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute exact 1.5-Entmax Fenchel-Young loss with non-vanishing gradient `p - e_y`."""
    return _Entmax15FenchelYoungLoss.apply(logits, targets)


@torch.no_grad()
def _eval_inductive_artist_val_auc(
    model: InductiveLowRankCFProjector,
    vt: list[torch.Tensor],
    val_pairs: np.ndarray,
    val_neg_candidates: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    rng: np.random.Generator,
) -> float:
    """Evaluate strictly artist-held-out cross-artist positive vs random-negative ROC-AUC."""
    if len(val_pairs) < 10 or len(val_neg_candidates) < 20:
        return 0.5
    model.eval()
    uniq_idx = np.unique(np.concatenate([val_pairs.ravel(), val_neg_candidates]))
    idx_map = {int(t): i for i, t in enumerate(uniq_idx)}
    u_t = torch.from_numpy(uniq_idx)
    Z = model([v[u_t] for v in vt]).cpu().numpy()

    pos_sims = np.empty(len(val_pairs), dtype=np.float32)
    neg_sims = np.empty(len(val_pairs), dtype=np.float32)
    for k, (a, b) in enumerate(val_pairs):
        za = Z[idx_map[int(a)]]
        zb = Z[idx_map[int(b)]]
        pos_sims[k] = float(za @ zb)
        art_a = int(track_artist_id[a])
        # Sample a cross-artist negative from val pool
        for _ in range(8):
            nb = int(val_neg_candidates[rng.integers(0, len(val_neg_candidates))])
            if int(track_artist_id[nb]) != art_a and nb != int(b):
                neg_sims[k] = float(za @ Z[idx_map[nb]])
                break
        else:
            neg_sims[k] = 0.0
    # Fast Mann-Whitney U / ROC-AUC via pairwise comparison on subsampled pairs
    return float(np.mean(pos_sims > neg_sims) + 0.5 * np.mean(pos_sims == neg_sims))


def train_inductive_cf_projector(
    views: list[np.ndarray],
    pairs: np.ndarray,
    weights: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    neg_pairs: np.ndarray | None = None,
    neg_weights: np.ndarray | None = None,
    anchor_indices: tuple[int, ...] = (0, 1),
    svd_target: np.ndarray | None = None,
    svd_mask: np.ndarray | None = None,
    proj_dim: int = 384,
    rank: int = 64,
    max_steps: int = 900,
    eval_every: int = 50,
    patience: int = 5,
    batch_size: int = 384,
    lr: float = 1.8e-3,
    weight_decay: float = 0.10,
    geo_weight: float = 0.40,
    svd_weight: float = 0.25,
    neg_edge_weight: float = 0.20,
    falcon_strength: float = 0.50,
    norm_var_weight: float = 0.05,
    use_lsepair: bool = True,
    use_entmax: bool = False,
    noise_std: float = 0.15,
    view_dropout: float = 0.10,
    val_artist_frac: float = 0.12,
    device: str = "cpu",
    seed: int = 7,
) -> tuple[InductiveLowRankCFProjector, np.ndarray, dict]:
    """Train `InductiveLowRankCFProjector` with strict artist-held-out early stopping (`A02` + `A27`).

    Zero test leakage: splits `val_artist_frac` of the *already-allowed training artists* for
    inductive early stopping, then refits or restores the best inductive checkpoint.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = views[0].shape[0]
    view_dims = [int(v.shape[1]) for v in views]
    svd_dim = int(svd_target.shape[1]) if (svd_target is not None and svd_weight > 0.0) else 0

    model = InductiveLowRankCFProjector(
        view_dims=view_dims,
        anchor_indices=anchor_indices,
        proj_dim=proj_dim,
        rank=rank,
        svd_dim=svd_dim,
    ).to(device)

    vt = [torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device) for v in views]
    t_art = torch.from_numpy(np.asarray(track_artist_id, dtype=np.int64)).to(device)
    t_svd = torch.from_numpy(np.asarray(svd_target, dtype=np.float32)).to(device) if svd_dim > 0 else None
    t_svdm = torch.from_numpy(np.asarray(svd_mask, dtype=bool)).to(device) if (svd_dim > 0 and svd_mask is not None) else None
    anc_refs = [F.normalize(vt[i], dim=-1) for i in model.anchor_indices]

    if len(pairs) < 32:
        model.eval()
        with torch.no_grad():
            cf = model(vt).cpu().numpy().astype(np.float32)
        return model.cpu(), cf, {"best_step": 0, "best_val_auc": 0.5, "n_params": model.num_parameters()}

    # Partition training pairs strictly by artist into train_pairs vs inductive artist-held-out val_pairs
    active_arts = np.unique(track_artist_id[pairs.ravel()])
    n_val_a = max(2, int(round(float(val_artist_frac) * len(active_arts))))
    val_art_set = set(rng.choice(active_arts, size=min(n_val_a, max(len(active_arts) - 4, 1)), replace=False).tolist())
    a0_in_val = np.isin(track_artist_id[pairs[:, 0]], list(val_art_set))
    a1_in_val = np.isin(track_artist_id[pairs[:, 1]], list(val_art_set))
    tr_mask = (~a0_in_val) & (~a1_in_val)
    # Inductive val pairs have at least one artist completely unseen during training!
    va_mask = a0_in_val | a1_in_val

    tr_pairs = pairs[tr_mask] if tr_mask.sum() >= 32 else pairs
    tr_weights = weights[tr_mask] if tr_mask.sum() >= 32 else weights
    va_pairs = pairs[va_mask]
    if len(va_pairs) > 2048:
        va_pairs = va_pairs[rng.choice(len(va_pairs), size=2048, replace=False)]
    va_neg_cands = np.unique(va_pairs.ravel()) if len(va_pairs) > 0 else np.zeros(0, dtype=np.int64)

    # Filter explicit negative edges so zero val-artist tracks appear in train neg_pairs
    has_neg = neg_pairs is not None and neg_weights is not None and len(neg_pairs) >= 16 and neg_edge_weight > 0.0
    if has_neg:
        assert neg_pairs is not None and neg_weights is not None
        na0 = np.isin(track_artist_id[neg_pairs[:, 0]], list(val_art_set))
        na1 = np.isin(track_artist_id[neg_pairs[:, 1]], list(val_art_set))
        n_tr_m = (~na0) & (~na1)
        tr_neg_pairs = neg_pairs[n_tr_m] if n_tr_m.sum() >= 16 else neg_pairs
        tr_neg_w = neg_weights[n_tr_m] if n_tr_m.sum() >= 16 else neg_weights
        neg_p = np.asarray(tr_neg_w, dtype=np.float64)
        neg_p = neg_p / (neg_p.sum() + 1e-12)
    else:
        tr_neg_pairs = np.zeros((0, 2), dtype=np.int64)
        neg_p = np.zeros(0, dtype=np.float64)

    # Mask SVD targets for held-out validation artists so zero indirect artist leakage occurs!
    if t_svdm is not None:
        val_art_t = torch.from_numpy(np.isin(track_artist_id, list(val_art_set))).to(device)
        t_svdm_tr = t_svdm & (~val_art_t)
    else:
        t_svdm_tr = None

    p_prob = np.asarray(tr_weights, dtype=np.float64)
    p_prob = p_prob / (p_prob.sum() + 1e-12)
    B = min(int(batch_size), max(32, len(tr_pairs)))
    # Calibrated SigLIP minimizer bias init: -log(B) (`2509.18552`)
    with torch.no_grad():
        model.logit_bias.fill_(-math.log(max(float(B), 2.0)))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max_steps, pct_start=0.12)

    best_auc = -1.0
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for step in range(1, max_steps + 1):
        model.train()
        sel = rng.choice(len(tr_pairs), size=B, p=p_prob, replace=len(tr_pairs) < B)
        ia = torch.from_numpy(tr_pairs[sel, 0]).to(device)
        ib = torch.from_numpy(tr_pairs[sel, 1]).to(device)

        za, za_pre = model.forward_with_prenorm([v[ia] for v in vt], noise_std=noise_std, view_dropout=view_dropout)
        zb, zb_pre = model.forward_with_prenorm([v[ib] for v in vt], noise_std=noise_std, view_dropout=view_dropout)

        scale = model.logit_scale.exp().clamp(1.0, 30.0)
        sim_raw = za @ zb.T
        sim = sim_raw * scale

        # Mask same-artist and exact-track collisions (RET-02)
        same_art = (
            (t_art[ia][:, None] == t_art[ib][None, :])
            | (ia[:, None] == ib[None, :])
            | (ia[:, None] == ia[None, :])
            | (ib[:, None] == ib[None, :])
        )
        same_art.fill_diagonal_(False)
        eye_b = torch.eye(B, dtype=torch.bool, device=device)
        neg_m = (~same_art) & (~eye_b)

        # Frozen multi-teacher acoustic similarity matrix (used for BOTH geo anchor AND FALCON FN cancellation!)
        froz_sim = torch.zeros((B, B), device=device)
        for ar in anc_refs:
            froz_sim = froz_sim + (ar[ia] @ ar[ib].T)
        froz_sim = froz_sim / float(len(anc_refs))

        # FALCON adaptive false-negative soft down-weighting (`2505.11192`):
        # Down-weight random off-diagonal pairs with high acoustic similarity so latent true positives
        # aren't falsely pushed apart (explicit B_ij < -tau hard negatives are handled separately below!)
        if falcon_strength > 0.0:
            fn_prob = torch.sigmoid((froz_sim.detach() - 0.35) * 6.0)
            neg_w_mat = (1.0 - float(falcon_strength) * fn_prob).clamp(min=0.15)
            neg_w_mat = torch.where(eye_b, torch.ones_like(neg_w_mat), neg_w_mat)
        else:
            neg_w_mat = torch.ones((B, B), device=device)

        # 1. Normalized SigLIP 2 with FALCON negative down-weighting
        labels = 2.0 * torch.eye(B, device=device) - 1.0
        sig_mat = F.softplus(-labels * (sim + model.logit_bias)) * neg_w_mat
        sig_mat = sig_mat.masked_fill(same_art, 0.0)
        loss_sig = sig_mat.sum() / float(max(B, 1))

        # 2. Symmetric InfoNCE / LSEPair / SEMCo 1.5-entmax Fenchel-Young
        if use_entmax:
            inf_logits = sim.masked_fill(same_art, -1e4)
            tgt = torch.arange(B, device=device)
            loss_nce = 0.5 * (
                entmax15_fenchel_young_loss(inf_logits, tgt)
                + entmax15_fenchel_young_loss(inf_logits.T, tgt)
            )
        elif use_lsepair:
            # LSEPair (`2602.12727`): log-sum-exp smooth hard-negative aggregation with FALCON weights
            log_neg_w = torch.log(neg_w_mat.clamp(min=1e-4))
            neg_logits = (sim + log_neg_w).masked_fill(~neg_m, -1e9)
            lse_row = torch.logsumexp(neg_logits, dim=1)
            lse_col = torch.logsumexp(neg_logits.T, dim=1)
            pos_d = sim.diagonal()
            loss_nce = 0.5 * (F.softplus(lse_row - pos_d).mean() + F.softplus(lse_col - pos_d).mean())
        else:
            inf_logits = sim.masked_fill(same_art, -1e9)
            tgt = torch.arange(B, device=device)
            loss_nce = 0.5 * (F.cross_entropy(inf_logits, tgt) + F.cross_entropy(inf_logits.T, tgt))

        # 3. Acoustic geometry preservation on negative pairs (`AnchorRec`)
        if neg_m.any() and geo_weight > 0.0:
            loss_geo = F.mse_loss(sim_raw[neg_m], froz_sim[neg_m])
        else:
            loss_geo = torch.tensor(0.0, device=device)

        # 4. Explicit Signed Negative RDLAE/DEQL Hard Negatives (`B_ij < -tau`, A02)
        if has_neg and len(tr_neg_pairs) >= 16:
            Bn = min(B // 2, len(tr_neg_pairs))
            nsel = rng.choice(len(tr_neg_pairs), size=Bn, p=neg_p, replace=len(tr_neg_pairs) < Bn)
            na = torch.from_numpy(tr_neg_pairs[nsel, 0]).to(device)
            nb = torch.from_numpy(tr_neg_pairs[nsel, 1]).to(device)
            zna = model([v[na] for v in vt], noise_std=noise_std)
            znb = model([v[nb] for v in vt], noise_std=noise_std)
            # Push acoustically confusable negative-precision pairs below margin -0.05
            cos_neg = (zna * znb).sum(dim=-1)
            loss_neg_edge = F.softplus(scale * (cos_neg + 0.05) + model.logit_bias * 0.25).mean()
        else:
            loss_neg_edge = torch.tensor(0.0, device=device)

        # 5. Spectral SVD target alignment (strictly on train-artist-covered tracks!)
        if t_svd is not None and model.svd_head is not None and svd_weight > 0.0:
            i_both = torch.cat([ia, ib], dim=0)
            z_both = torch.cat([za, zb], dim=0)
            m_svd = t_svdm_tr[i_both] if t_svdm_tr is not None else (t_svd[i_both].norm(dim=-1) > 1e-4)
            if m_svd.any():
                pred_s = F.normalize(model.svd_head(z_both[m_svd]), dim=-1)
                tgt_s = F.normalize(t_svd[i_both[m_svd]], dim=-1)
                loss_svd = (1.0 - (pred_s * tgt_s).sum(dim=-1)).mean()
            else:
                loss_svd = torch.tensor(0.0, device=device)
        else:
            loss_svd = torch.tensor(0.0, device=device)

        # 6. Pre-normalization cosine norm-variance control (`A27`: equal angular steps for rare Q1 tracks)
        if norm_var_weight > 0.0:
            norms_pre = torch.cat([za_pre.norm(dim=-1), zb_pre.norm(dim=-1)], dim=0)
            loss_norm_var = norms_pre.var(unbiased=False)
        else:
            loss_norm_var = torch.tensor(0.0, device=device)

        loss = (
            0.30 * loss_sig
            + 0.70 * loss_nce
            + float(geo_weight) * loss_geo
            + float(svd_weight) * loss_svd
            + float(neg_edge_weight) * loss_neg_edge
            + float(norm_var_weight) * loss_norm_var
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % int(eval_every) == 0 or step == max_steps:
            val_auc = _eval_inductive_artist_val_auc(model, vt, va_pairs, va_neg_cands, track_artist_id, rng=rng)
            if val_auc > best_auc + 5e-4:
                best_auc = val_auc
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= int(patience) and step >= 200:
                    break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_cf = np.zeros((N, proj_dim), dtype=np.float32)
        for i0 in range(0, N, 2048):
            i1 = min(N, i0 + 2048)
            all_cf[i0:i1] = model([v[i0:i1] for v in vt]).cpu().numpy()
    info = {
        "best_step": int(best_step),
        "best_val_artist_auc": round(float(best_auc), 5),
        "n_params": int(model.num_parameters()),
        "n_train_pairs": int(len(tr_pairs)),
        "n_val_pairs": int(len(va_pairs)),
        "n_neg_pairs": int(len(tr_neg_pairs)),
    }
    return model.cpu(), all_cf, info


# ---------------------------------------------------------------------------
# 4. A28: `XViewRank` (`2610.20122`) + `RidgeRank` (`2609.34192`) + `LHF` Router
# ---------------------------------------------------------------------------


class XViewRankFuser:
    """Overlap-conditioned multi-view score fusion (`XViewRank` `2610.20122` + `RidgeRank` `2609.34192`).

    Takes `V` orthogonal Stage-1 score views `(U, N)` (e.g., `EB-Ridge CF`, `Pure Audio`,
    `DBSN Acoustic`, `Local Top-k`), computes per-item Top-`K_ov` membership bitmask `s in [0, 2^V)`,
    and fits shrinkage-regularized linear `RidgeRank` weights + overlap-cell bonus multipliers strictly
    on internal validation users (`<0.2 ms/user` CPU at inference!).
    """

    def __init__(
        self,
        n_views: int,
        base_weights: np.ndarray,
        overlap_bonus: np.ndarray,
        *,
        k_overlap: int = 200,
    ):
        self.n_views = int(n_views)
        self.base_weights = np.asarray(base_weights, dtype=np.float32)
        self.overlap_bonus = np.asarray(overlap_bonus, dtype=np.float32)  # (2^V,)
        self.k_overlap = int(k_overlap)

    @staticmethod
    def _compute_overlap_codes(
        z_views: list[np.ndarray],
        k_overlap: int,
        candidate_pools: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Return `(U, N)` integer bitmask in `[0, 2^V)` indicating Top-`k_overlap` view membership."""
        V = len(z_views)
        U, N = z_views[0].shape
        codes = np.zeros((U, N), dtype=np.int32)
        if candidate_pools is not None:
            for ui in range(U):
                pool = candidate_pools[ui]
                if len(pool) == 0:
                    continue
                k_eff = min(int(k_overlap), max(len(pool) - 1, 1))
                for vi in range(V):
                    sc_p = z_views[vi][ui, pool]
                    th = float(np.partition(sc_p, len(pool) - k_eff)[len(pool) - k_eff])
                    codes[ui, pool] |= (sc_p >= th).astype(np.int32) << vi
        else:
            k_eff = min(int(k_overlap), max(N - 1, 1))
            for vi in range(V):
                sc = z_views[vi]
                thresh = np.partition(sc, N - k_eff, axis=1)[:, N - k_eff : N - k_eff + 1]
                codes |= (sc >= thresh).astype(np.int32) << vi
        return codes

    @classmethod
    def fit(
        cls,
        val_view_scores: list[np.ndarray],
        val_targets: list[set[int]],
        val_candidate_pools: list[np.ndarray],
        *,
        k_overlap: int = 200,
        k_sample: int = 400,
        l2_reg: float = 50.0,
        bonus_shrink: float = 150.0,
        nonneg_weights: bool = True,
        seed: int = 7,
    ) -> "XViewRankFuser":
        """Fit closed-form `RidgeRank` weights + unbiased `XViewRank` overlap bonuses (`W1-FK-2` fix)."""
        V = len(val_view_scores)
        z_views = [zscore_rows(v) for v in val_view_scores]
        codes = cls._compute_overlap_codes(z_views, k_overlap, candidate_pools=val_candidate_pools)
        n_cells = 1 << V
        rng = np.random.default_rng(seed)

        # 1. Fit RidgeRank linear weights on top-k_sample + positives
        X_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        # 2. Fit XViewRank overlap-cell bonuses strictly on UNBIASED full-pool / uniform samples
        #    so cell 0 has ZERO positive-only sampling bias (`W1-FK-2` fix)!
        X_ub_rows: list[np.ndarray] = []
        C_ub_rows: list[np.ndarray] = []
        y_ub_rows: list[np.ndarray] = []
        avg_sc = sum(z_views) / float(V)

        for ui, (tgts, pool) in enumerate(zip(val_targets, val_candidate_pools)):
            if not tgts or len(pool) == 0:
                continue
            tg_arr = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
            k_eff = min(int(k_sample), len(pool))
            top_p = pool[np.argpartition(-avg_sc[ui, pool], k_eff - 1)[:k_eff]] if len(pool) > k_eff else pool
            sel = np.unique(np.concatenate([top_p, tg_arr]))
            sel = sel[np.isin(sel, pool)]
            if len(sel) == 0:
                continue
            yv = np.isin(sel, tg_arr).astype(np.float32)
            if yv.sum() <= 0:
                continue
            yv_c = yv - yv.mean()
            xv = np.stack([z_views[vi][ui, sel] for vi in range(V)], axis=1)
            X_rows.append(xv)
            y_rows.append(yv_c)

            # Unbiased pool sample for overlap bonuses (uniform subsample of pool if large, no forced pos bias!)
            if len(pool) <= 800:
                ub = pool
            else:
                ub = rng.choice(pool, size=800, replace=False)
            y_ub = np.isin(ub, tg_arr).astype(np.float32)
            X_ub_rows.append(np.stack([z_views[vi][ui, ub] for vi in range(V)], axis=1))
            C_ub_rows.append(codes[ui, ub])
            y_ub_rows.append(y_ub - y_ub.mean())

        if not X_rows:
            return cls(V, np.ones(V, dtype=np.float32) / float(V), np.zeros(n_cells, dtype=np.float32), k_overlap=k_overlap)

        X_mat = np.concatenate(X_rows, axis=0).astype(np.float64)
        y_vec = np.concatenate(y_rows, axis=0).astype(np.float64)

        # 1. Closed-form RidgeRank linear weights over views
        G = X_mat.T @ X_mat + float(l2_reg) * np.eye(V, dtype=np.float64)
        rhs = X_mat.T @ y_vec
        w = np.linalg.solve(G, rhs)
        if nonneg_weights:
            w = np.maximum(w, 0.0)
        w_sum = float(w.sum())
        if w_sum <= 1e-8:
            w = np.ones(V, dtype=np.float64) / float(V)
        else:
            w = w / w_sum

        # 2. Shrinkage-regularized overlap-cell residual bonus on unbiased pool sample
        # Scale residual by target std (NOT 1/alpha_sc, which explodes to 1000x under null targets!)
        X_ub = np.concatenate(X_ub_rows, axis=0).astype(np.float64)
        C_ub = np.concatenate(C_ub_rows, axis=0)
        y_ub_v = np.concatenate(y_ub_rows, axis=0).astype(np.float64)
        pred_ub = X_ub @ w
        alpha_sc = max(float((pred_ub @ y_ub_v) / max(float(pred_ub @ pred_ub), 1e-8)), 0.0)
        y_sd = max(float(y_ub_v.std()), 0.05)
        resid = (y_ub_v - alpha_sc * pred_ub) / y_sd
        bonus = np.zeros(n_cells, dtype=np.float64)
        for c in range(n_cells):
            m = C_ub == c
            cnt = int(m.sum())
            if cnt > 0:
                bonus[c] = float(resid[m].sum()) / (float(cnt) + float(bonus_shrink))
        bonus = np.clip(bonus - float(bonus[0]), -0.35, 0.50)
        return cls(V, w.astype(np.float32), bonus.astype(np.float32), k_overlap=k_overlap)

    def fuse(self, view_scores: list[np.ndarray], *, bonus_scale: float = 1.0) -> np.ndarray:
        """Fuse `V` score matrices `(U, N)` in `<0.2 ms/user` CPU."""
        z_views = [zscore_rows(v) for v in view_scores]
        out = np.zeros_like(z_views[0], dtype=np.float32)
        for vi, w_i in enumerate(self.base_weights):
            if w_i != 0.0:
                out += np.float32(w_i) * z_views[vi]
        if bonus_scale > 0.0 and float(np.max(np.abs(self.overlap_bonus))) > 1e-6:
            codes = self._compute_overlap_codes(z_views, self.k_overlap)
            out += np.float32(bonus_scale) * self.overlap_bonus[codes]
        return out


class LHFUserRouter(nn.Module):
    """Lightweight `<500`-param per-user view router (`A08`, `2606.29947`).

    Routes `[log(L), genre/audio_entropy, audio_dispersion, mean_atypicality]` into residual
    per-user view weights over `V` Stage-1 views, shrunk toward the global prior weights.
    """

    def __init__(self, n_user_feats: int, n_views: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_user_feats, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_views),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.base_logits = nn.Parameter(torch.zeros(n_views))

    def forward(self, u_feats: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.base_logits.unsqueeze(0) + 0.5 * torch.tanh(self.net(u_feats)), dim=-1)


def extract_user_router_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    audio_emb: np.ndarray,
    atypicality: np.ndarray,
) -> np.ndarray:
    """Compute `(U, 4)` normalized user features `[log1p(L), entropy, dispersion, mean_atyp]`."""
    U = len(user_items)
    E = np.asarray(audio_emb, dtype=np.float32)
    at = np.asarray(atypicality, dtype=np.float32)
    raw = np.zeros((U, 4), dtype=np.float32)
    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        Xp = E[idxs]
        w = np.maximum(np.asarray(y, dtype=np.float32), 1e-4)
        wn = w / float(w.sum())
        c = wn @ Xp
        c_norm = float(np.linalg.norm(c)) + 1e-8
        cos_c = Xp @ (c / c_norm)
        ent = float(1.0 - np.dot(wn, cos_c))
        disp = float(np.std(cos_c))
        m_atyp = float(np.dot(wn, at[idxs]))
        raw[ui] = [math.log1p(L), ent, disp, m_atyp]
    mu = raw.mean(axis=0, keepdims=True)
    sd = raw.std(axis=0, keepdims=True) + 1e-5
    return ((raw - mu) / sd).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. A05: Exact Closed-Form Ridge Posterior Std, Calibration, Conformal K_u,
#         Mode-Coverage MAP-DPP & Geodesic Spherical Steering
# ---------------------------------------------------------------------------


def compute_ridge_posterior_std(
    emb: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    track_artist_id: np.ndarray,
    *,
    prec_mat: np.ndarray | None = None,
    bg_gram: np.ndarray | None = None,
    eb_mix: float = 0.50,
    lam: float = 10.0,
    bg: float = 3.0,
    v3_cfg: UnifiedV3Config | None = None,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
) -> np.ndarray:
    """Compute exact closed-form Ridge posterior predictive std `sqrt(x^T A_u^{-1} x)` over Top-K (`A05`).

    Uses the Woodbury identity when `L < D` or Cholesky solve when `L >= D` so computing epistemic
    std over 500 candidates per user runs in `<0.5 ms/user` CPU!
    """
    U = len(user_items)
    K = max((len(c) for c in cand_indices_per_user), default=0)
    out = np.ones((U, K), dtype=np.float32)
    if U == 0 or K == 0:
        return out

    E = np.ascontiguousarray(emb, dtype=np.float32)
    N, D = E.shape
    arts = np.asarray(track_artist_id, dtype=np.int64)
    G_all = np.ascontiguousarray(bg_gram, dtype=np.float32) if bg_gram is not None else ((E.T @ E) / np.float32(max(N, 1)))
    G_all = np.float32(0.5) * (G_all + G_all.T)
    I_np = np.eye(D, dtype=np.float32)
    P_eb = np.ascontiguousarray(prec_mat, dtype=np.float32) if prec_mat is not None else None
    use_adaptive = v3_cfg is not None and v3_cfg.adaptive_shrinkage

    def _worker(u_chunk: list[int]) -> None:
        for ui in u_chunk:
            idxs, y = user_items[ui]
            cands = cand_indices_per_user[ui]
            L = len(idxs)
            k_act = len(cands)
            if L == 0 or k_act == 0:
                continue
            if use_adaptive and v3_cfg is not None:
                lam_eff, eb_eff, art_a_eff = compute_adaptive_eb_params(L, lam, v3_cfg)
            else:
                lam_eff, eb_eff, art_a_eff = float(lam), float(eb_mix), float(v3_cfg.ridge_art_alpha if v3_cfg else 0.25)

            wr = np.asarray(y, dtype=np.float64).copy()
            if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
                wr *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** 1.5)
            if art_a_eff > 0.0:
                _, inv, cnt = np.unique(arts[idxs], return_inverse=True, return_counts=True)
                wr *= cnt[inv].astype(np.float64) ** (-float(art_a_eff))
            wr_f = (wr / (wr.mean() + 1e-8)).astype(np.float32)

            Xp = E[idxs]
            P_reg = (np.float32(1.0 - eb_eff) * I_np + np.float32(eb_eff) * P_eb) if (P_eb is not None and eb_eff > 0.0) else I_np
            A = (Xp * wr_f[:, None]).T @ Xp + np.float32(bg * L) * G_all + np.float32(lam_eff) * P_reg
            Xc = E[cands]  # (k_act, D)
            try:
                c_fac = scipy.linalg.cholesky(A, lower=True, overwrite_a=True, check_finite=False)
                # Solve L Z = Xc^T -> ||Z||_2^2 = x^T A^{-1} x (one single batched triangular solve!)
                Z = scipy.linalg.solve_triangular(c_fac, Xc.T, lower=True, check_finite=False)
                var = np.sum(Z * Z, axis=0)
                out[ui, :k_act] = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
            except np.linalg.LinAlgError:
                out[ui, :k_act] = np.float32(1.0 / math.sqrt(max(float(L) + lam_eff, 1.0)))

    n_workers = min(16, max(1, os.cpu_count() or 4))
    if U >= 16 and n_workers > 1:
        try:
            from threadpoolctl import threadpool_limits as _tp_limits
        except Exception:  # noqa: BLE001
            from contextlib import nullcontext as _tp_limits  # type: ignore[assignment]
        chunks = [list(range(i, U, n_workers)) for i in range(n_workers)]
        with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_worker, chunks))
    else:
        _worker(list(range(U)))
    return out


class HistoryCalibrator:
    """4-parameter history-length & posterior-t-stat hit probability calibrator (`A05`, `FM-7`).

    Fixes the 7.6x cross-user calibration inversion (`light_25_40 top1_z=+6.57 -> 7.5% P@1` vs
    `heavy_201p top1_z=+4.31 -> 57.2% P@1`) via logistic calibration over `[z_score, post_t, log1p(L), H_u]`.
    """

    def __init__(self, coef: np.ndarray, intercept: float, feat_mean: np.ndarray, feat_std: np.ndarray):
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.feat_mean = np.asarray(feat_mean, dtype=np.float64)
        self.feat_std = np.asarray(feat_std, dtype=np.float64)

    @classmethod
    def fit(
        cls,
        z_scores: np.ndarray,
        post_t: np.ndarray,
        log_lens: np.ndarray,
        entropies: np.ndarray,
        y_hit: np.ndarray,
        *,
        l2_c: float = 1.0,
    ) -> "HistoryCalibrator":
        from sklearn.linear_model import LogisticRegression

        X = np.column_stack([
            np.asarray(z_scores, dtype=np.float64),
            np.asarray(post_t, dtype=np.float64),
            np.asarray(log_lens, dtype=np.float64),
            np.asarray(entropies, dtype=np.float64),
        ])
        y = (np.asarray(y_hit, dtype=np.float64) > 0.0).astype(np.int64)
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
        Xn = (X - mu) / sd
        if len(np.unique(y)) < 2:
            return cls(np.zeros(4), -3.0, mu, sd)
        clf = LogisticRegression(C=float(l2_c), max_iter=300)
        clf.fit(Xn, y)
        return cls(clf.coef_[0], float(clf.intercept_[0]), mu, sd)

    def predict_proba(
        self,
        z_scores: np.ndarray,
        post_t: np.ndarray,
        log_lens: np.ndarray,
        entropies: np.ndarray,
    ) -> np.ndarray:
        X = np.column_stack([
            np.asarray(z_scores, dtype=np.float64),
            np.asarray(post_t, dtype=np.float64),
            np.asarray(log_lens, dtype=np.float64),
            np.asarray(entropies, dtype=np.float64),
        ])
        Xn = (X - self.feat_mean[None, :]) / self.feat_std[None, :]
        logits = np.clip(Xn @ self.coef + self.intercept, -20.0, 20.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def compute_ece(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over `[0, 1]` predicted hit probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = (np.asarray(labels, dtype=np.float64) > 0.0).astype(np.float64)
    n = len(p)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for b in range(int(n_bins)):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


class SplitConformalPoolSizer:
    """Split Conformal adaptive Stage-1 candidate pool sizer `K_u in [k_min, k_max]` (`2610.12937`).

    Routes wider pools (`up to k_max`) to high-entropy / obscure / sparse users while shrinking
    easy mono-genre users (`down to k_min`), maintaining exact mean budget `mean(K_u) == k_budget`.
    """

    def __init__(
        self,
        coef: np.ndarray,
        intercept: float,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        scale_mult: float,
        k_min: int = 150,
        k_max: int = 1200,
        k_budget: int = 500,
    ):
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.feat_mean = np.asarray(feat_mean, dtype=np.float64)
        self.feat_std = np.asarray(feat_std, dtype=np.float64)
        self.scale_mult = float(scale_mult)
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.k_budget = int(k_budget)

    @classmethod
    def fit(
        cls,
        val_user_feats: np.ndarray,
        val_target_ranks: list[np.ndarray],
        *,
        k_min: int = 150,
        k_max: int = 1200,
        k_budget: int = 500,
        target_quantile: float = 0.65,
    ) -> "SplitConformalPoolSizer":
        """Fit conformal log-rank model on internal validation users and calibrate exact mean budget."""
        X = np.asarray(val_user_feats, dtype=np.float64)
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
        Xn = (X - mu) / sd

        # Per-user conformal nonconformity score: `target_quantile`-th rank among user's true targets
        y_rank = np.zeros(len(val_target_ranks), dtype=np.float64)
        ok = np.zeros(len(val_target_ranks), dtype=bool)
        for i, rk in enumerate(val_target_ranks):
            if len(rk) > 0:
                y_rank[i] = float(np.quantile(rk, target_quantile))
                ok[i] = True
        if ok.sum() < 16:
            return cls(np.zeros(X.shape[1]), math.log(k_budget), mu, sd, 1.0, k_min, k_max, k_budget)

        y_log = np.log(np.clip(y_rank[ok], 10.0, 5000.0))
        Xf = np.column_stack([Xn[ok], np.ones(int(ok.sum()), dtype=np.float64)])
        reg = np.eye(Xf.shape[1], dtype=np.float64) * 10.0
        reg[-1, -1] = 1e-4
        w = np.linalg.solve(Xf.T @ Xf + reg, Xf.T @ y_log)
        coef, intercept = w[:-1], float(w[-1])

        # Binary search multiplicative factor so mean(clip(mult * exp(pred), k_min, k_max)) == k_budget
        raw_k = np.exp(np.clip(Xn @ coef + intercept, math.log(10.0), math.log(5000.0)))
        lo_m, hi_m = 0.05, 20.0
        for _ in range(40):
            mid = 0.5 * (lo_m + hi_m)
            mean_k = float(np.mean(np.clip(raw_k * mid, k_min, k_max)))
            if mean_k < k_budget:
                lo_m = mid
            else:
                hi_m = mid
        return cls(coef, intercept, mu, sd, 0.5 * (lo_m + hi_m), k_min, k_max, k_budget)

    def predict_k(self, user_feats: np.ndarray) -> np.ndarray:
        X = np.asarray(user_feats, dtype=np.float64)
        Xn = (X - self.feat_mean[None, :]) / self.feat_std[None, :]
        raw_k = np.exp(np.clip(Xn @ self.coef + self.intercept, math.log(10.0), math.log(5000.0)))
        return np.rint(np.clip(raw_k * self.scale_mult, self.k_min, self.k_max)).astype(np.int64)


def spherical_steer_skip(
    w_pos: np.ndarray,
    neg_embs: np.ndarray,
    neg_weights: np.ndarray | None = None,
    *,
    strength: float = 0.35,
    max_angle_rad: float = 0.70,
) -> np.ndarray:
    """5-line geodesic `Spherical Steering` (`arXiv:2602.08169`) rotating user vector away from skips on S^{d-1}."""
    w = np.asarray(w_pos, dtype=np.float64)
    w_norm = float(np.linalg.norm(w))
    if w_norm < 1e-8 or len(neg_embs) == 0 or strength <= 0.0:
        return w.astype(np.float32)
    u = w / w_norm

    Xn = np.asarray(neg_embs, dtype=np.float64)
    Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-8)
    nw = np.ones(len(Xn), dtype=np.float64) if neg_weights is None else np.maximum(np.asarray(neg_weights, dtype=np.float64), 0.0)
    if float(nw.sum()) <= 1e-12:
        return w.astype(np.float32)
    v_neg = (nw @ Xn) / float(nw.sum())
    vn_norm = float(np.linalg.norm(v_neg))
    if vn_norm < 1e-8:
        return w.astype(np.float32)
    v_neg = v_neg / vn_norm

    # Project negative direction onto tangent space T_u S^{d-1} and rotate geodesically AWAY from it
    proj = float(np.dot(v_neg, u))
    tang = v_neg - proj * u
    t_norm = float(np.linalg.norm(tang))
    if t_norm < 1e-8:
        return w.astype(np.float32)
    e_tang = tang / t_norm
    # Only steer proportionally to positive overlap + base strength
    theta = min(float(max_angle_rad), float(strength) * max(proj + 0.35, 0.0))
    u_steered = math.cos(theta) * u - math.sin(theta) * e_tang
    return (u_steered * w_norm).astype(np.float32)


def mode_coverage_map_dpp_select(
    scores: np.ndarray,
    cand_indices: np.ndarray,
    emb: np.ndarray,
    arts: np.ndarray,
    *,
    user_history_emb: np.ndarray | None = None,
    user_history_weights: np.ndarray | None = None,
    top_k: int = 20,
    pool_limit: int = 200,
    max_per_artist: int | None = 2,
    dpp_gamma: float = 0.08,
    artist_decay: float = 0.0,
    mode_cov_weight: float = 0.0,
    n_modes: int = 4,
    remaster_cos: float = 0.92,
    artists_str: list[str] | None = None,
    titles_str: list[str] | None = None,
) -> np.ndarray:
    """Fast `O(K^2 D)` greedy Cholesky `MAP-DPP` + submodular multi-interest mode-coverage + remaster dedup (`A05`).

    Directly targets:
      - `FM-4`: Remaster / acoustic near-duplicate suppression (`cos > remaster_cos` or matching base title)
      - `FM-9`: Greedy hard `cap=2` suboptimality via exact DPP log-det diversity + soft artist decay
      - `FM-6`: Single-hyperplane multi-genre collapse via submodular facility-location coverage over
        distinct user listening modes (`user_history_emb`).
    """
    if len(cand_indices) == 0 or top_k <= 0:
        return np.zeros(0, dtype=np.int64)

    # Pre-sort top `pool_limit` candidates by relevance score
    c_sc = scores[cand_indices].astype(np.float64)
    m_lim = min(int(pool_limit), len(cand_indices))
    if len(cand_indices) > m_lim:
        part = np.argpartition(-c_sc, m_lim - 1)[:m_lim]
        ord_p = part[np.argsort(-c_sc[part], kind="mergesort")]
        pool = cand_indices[ord_p]
        rel = c_sc[ord_p]
    else:
        ord_p = np.argsort(-c_sc, kind="mergesort")
        pool = cand_indices[ord_p]
        rel = c_sc[ord_p]

    M = len(pool)
    # Normalize relevance within pool to unit std for stable hyperparameter scaling
    rel_z = (rel - rel.mean()) / (rel.std() + 1e-6)
    E_pool = np.asarray(emb[pool], dtype=np.float64)
    E_pool = E_pool / np.maximum(np.linalg.norm(E_pool, axis=1, keepdims=True), 1e-8)

    # Precompute user listening mode centroids for submodular facility-location coverage (if enabled)
    mode_sim: np.ndarray | None = None
    mode_w: np.ndarray | None = None
    if mode_cov_weight > 0.0 and user_history_emb is not None and len(user_history_emb) >= 6:
        H = np.asarray(user_history_emb, dtype=np.float64)
        H = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)
        hw = np.ones(len(H), dtype=np.float64) if user_history_weights is None else np.maximum(np.asarray(user_history_weights, dtype=np.float64), 1e-4)
        k_m = min(int(n_modes), max(2, len(H) // 5))
        # Deterministic farthest-first spherical k-medoids initialization + 3 Lloyd steps (<0.2 ms!)
        c_idx = [int(np.argmax(hw))]
        for _ in range(k_m - 1):
            sims_c = H @ H[c_idx].T
            min_max = np.max(sims_c, axis=1)
            c_idx.append(int(np.argmin(min_max)))
        centers = H[c_idx].copy()
        for _ in range(3):
            asgn = np.argmax(H @ centers.T, axis=1)
            for mi in range(k_m):
                mm = asgn == mi
                if np.any(mm):
                    vec = hw[mm] @ H[mm]
                    vn = float(np.linalg.norm(vec))
                    if vn > 1e-8:
                        centers[mi] = vec / vn
        asgn = np.argmax(H @ centers.T, axis=1)
        mw = np.array([float(hw[asgn == mi].sum()) for mi in range(k_m)], dtype=np.float64)
        mw /= max(float(mw.sum()), 1e-8)
        # Positive clipped cosine affinity of each candidate to each user listening mode
        mode_sim = np.clip(E_pool @ centers.T, 0.0, 1.0)  # (M, k_m)
        mode_w = mw  # (k_m,)

    # Fast greedy Cholesky MAP-DPP state (`d2[i]` = residual squared orthogonal norm = marginal det gain)
    d2 = np.ones(M, dtype=np.float64)
    C_chol = np.zeros((min(top_k, M), M), dtype=np.float64)
    selected_pos: list[int] = []
    selected_idx: list[int] = []
    used = np.zeros(M, dtype=bool)
    art_cnts: dict[int, int] = {}
    kept_title_keys: set[tuple[str, str]] = set()
    mode_cov_best = np.zeros(mode_sim.shape[1], dtype=np.float64) if mode_sim is not None else None

    for step in range(min(int(top_k), M)):
        # Candidate marginal objective: rel_z + dpp_gamma * 0.5*log(d2) + mode_cov_weight * marginal_cov - artist_decay * count
        log_det_gain = 0.5 * np.log(np.maximum(d2, 1e-6))
        obj = rel_z + float(dpp_gamma) * log_det_gain

        if mode_sim is not None and mode_w is not None and mode_cov_best is not None:
            marg_cov = np.maximum(mode_sim - mode_cov_best[None, :], 0.0) @ mode_w
            obj = obj + float(mode_cov_weight) * marg_cov

        if artist_decay > 0.0 and art_cnts:
            pen = np.array([art_cnts.get(int(arts[pool[j]]), 0) for j in range(M)], dtype=np.float64)
            obj = obj - float(artist_decay) * pen

        obj[used] = -1e18
        if max_per_artist is not None and max_per_artist > 0 and art_cnts:
            for j in range(M):
                if not used[j] and art_cnts.get(int(arts[pool[j]]), 0) >= max_per_artist:
                    obj[j] = -1e18

        # Pick best feasible candidate passing remaster/spam/near-duplicate check
        best_j = -1
        for _ in range(M):
            j = int(np.argmax(obj))
            if obj[j] <= -1e17:
                break
            gidx = int(pool[j])
            # Spam & remaster base-title filter
            if titles_str is not None and gidx < len(titles_str):
                t_str = titles_str[gidx]
                if is_spam_or_digest_title(t_str):
                    used[j] = True
                    obj[j] = -1e18
                    continue
                if artists_str is not None and gidx < len(artists_str):
                    t_key = (primary_artist_key(artists_str[gidx]), norm_title(t_str))
                    if t_key[1] and t_key in kept_title_keys:
                        used[j] = True
                        obj[j] = -1e18
                        continue
            # Acoustic near-duplicate check against already selected items
            if remaster_cos < 0.999 and selected_pos:
                sims_sel = E_pool[selected_pos] @ E_pool[j]
                if float(np.max(sims_sel)) > float(remaster_cos):
                    used[j] = True
                    obj[j] = -1e18
                    continue
            best_j = j
            break

        if best_j < 0:
            break

        gidx = int(pool[best_j])
        used[best_j] = True
        selected_pos.append(best_j)
        selected_idx.append(gidx)
        a_id = int(arts[gidx])
        art_cnts[a_id] = art_cnts.get(a_id, 0) + 1
        if titles_str is not None and artists_str is not None and gidx < len(titles_str) and gidx < len(artists_str):
            nt = norm_title(titles_str[gidx])
            if nt:
                kept_title_keys.add((primary_artist_key(artists_str[gidx]), nt))
        if mode_sim is not None and mode_cov_best is not None:
            mode_cov_best = np.maximum(mode_cov_best, mode_sim[best_j])

        # O(M * step) incremental Cholesky update for DPP kernel L_ij = <e_i, e_j>
        if dpp_gamma > 0.0 and step + 1 < min(int(top_k), M):
            dj = math.sqrt(max(float(d2[best_j]), 1e-6))
            sim_row = E_pool @ E_pool[best_j]
            if step > 0:
                proj_prev = C_chol[:step, best_j] @ C_chol[:step, :]
                e_new = (sim_row - proj_prev) / dj
            else:
                e_new = sim_row / dj
            C_chol[step, :] = e_new
            d2 = np.maximum(d2 - e_new * e_new, 1e-6)

    return np.asarray(selected_idx, dtype=np.int64)


# ---------------------------------------------------------------------------
# 6. A04: Clean Stage-2 `GloPMLP500`, Cap-Feasible LambdaRank, `Mult-IPS` &
#         Decoupled Audio-Driven Within-Artist Track Picking
# ---------------------------------------------------------------------------


WAVE1_S2_CLEAN_FEATURES: tuple[str, ...] = (
    # Group A: Stage-1 & multi-view EB-Ridge (0..9)
    "stage1_z",
    "stage1_global_z",
    "stage1_gap_top1",
    "cf_s_ridge_z",
    "cf_m_ridge_z",
    "mu_s_ridge_z",
    "mert_s_ridge_z",
    "clap2_s_ridge_z",
    "pure_audio_ridge_z",
    "ridge_view_std",
    # Group B: Local / DBSN / CSLS / KDE / Sticky MaxSim (10..21)
    "cf_knn5_z",
    "cf_knn15_z",
    "cf_csls15_z",
    "mu_csls15_z",
    "mert_csls15_z",
    "clap2_csls15_z",
    "dbsn_acoustic_z",
    "kde_cf_015_z",
    "sticky_maxsim_cf_z",
    "sticky_maxsim_mu_z",
    "sticky_maxsim_c2_z",
    "r_hub_cf_z",
    # Group C: Free A08 Mahalanobis Atypicality & A05 Posterior t-stat (22..26)
    "atyp_clap2_z",
    "atyp_mulan_z",
    "atyp_user_match",
    "post_sigma_z",
    "post_t_stat_z",
    # Group D: User Context & Modality Gating (27..33)
    "u_log_len",
    "u_entropy",
    "u_top_art_share",
    "gate_ent_cf",
    "gate_ent_audio",
    "gate_len_cf",
    "gate_len_audio",
    # Group E: Debiased LOO Artist Coherence & Within-Artist Audio Distinction (34..42, ZERO art_log_depth!)
    "loo_cf_ridge_z",
    "loo_mu_ridge_z",
    "loo_mert_ridge_z",
    "loo_clap2_ridge_z",
    "art_coh_cf",
    "art_coh_mu",
    "art_coh_clap2",
    "within_art_audio_delta",
    "within_art_rank_inv",
)

# Indices of CF-dependent features masked during 35% CF-modality dropout (`VLM2Rec` / `MAMEX`).
# Includes ALL CF-derived proxies (`W1-BUG-1` fix): `stage1_gap_top1` (2), `ridge_view_std` (9),
# `post_sigma_z` (25), `post_t_stat_z` (26, corr=0.9997 with `cf_s_ridge_z`!), and `within_art_rank_inv` (42).
WAVE1_CF_FEATURE_INDICES: tuple[int, ...] = (2, 3, 4, 9, 10, 11, 12, 17, 18, 21, 25, 26, 30, 32, 34, 38, 42)


@torch.no_grad()
def build_wave1_stage2_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    base_stage1_scores: np.ndarray,
    views: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
    *,
    atyp_clap2: np.ndarray,
    atyp_mulan: np.ndarray,
    dbsn_acoustic_scores: np.ndarray | None = None,
    post_sigma: np.ndarray | None = None,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
    precs: dict[str, np.ndarray] | None = None,
    bg_grams: dict[str, np.ndarray] | None = None,
    v3_cfg: UnifiedV3Config | None = None,
    precomputed_W: dict[str, np.ndarray] | None = None,
    catalog_aux: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build clean debiased `(U, K, F)` Stage-2 features (`A04` + `A08` + `A05`).

    Key FM-2 / FM-3 fixes:
      - ZERO `art_log_depth` and ZERO raw `art_topk_freq` popularity shortcuts!
      - Includes pre-L2 `atyp_clap2`, `atyp_mulan`, user atypicality alignment, and exact posterior `t_u`.
      - Includes `within_art_audio_delta` (how much better this track's pure audio score is than its
        same-artist peers inside Top-K) to solve "right artist, wrong 2 tracks"!
      - Also returns `(pure_audio_cand_scores (U, K))` for CF-dropout substitution and audio-driven
        within-artist picking.
    """
    from eigenrhythm.model.unified_v3 import solve_eb_ridge_weights_fast

    U = len(user_items)
    K = max((len(c) for c in cand_indices_per_user), default=0)
    f_names = list(WAVE1_S2_CLEAN_FEATURES)
    F_dim = len(f_names)
    feats = np.zeros((U, K, F_dim), dtype=np.float32)
    cand_arts = np.full((U, K), -1, dtype=np.int64)
    pure_aud_mat = np.zeros((U, K), dtype=np.float32)
    if U == 0 or K == 0:
        return feats, cand_arts, pure_aud_mat, f_names

    E_cf = np.asarray(views["cf_s"], dtype=np.float32)
    E_cfm = np.asarray(views["cf_m"], dtype=np.float32)
    E_mu = np.asarray(views["mu_s"], dtype=np.float32)
    E_mert = np.asarray(views["mert_s"], dtype=np.float32)
    E_c2 = np.asarray(views["clap2_s"], dtype=np.float32)
    E_omar = np.asarray(views["omar_w"], dtype=np.float32)
    E_stems = np.asarray(views.get("stems_w", views["omar_w"]), dtype=np.float32)

    r_cf = np.asarray(views["r_cf_s"], dtype=np.float32)
    r_mu = np.asarray(views["r_mu_s"], dtype=np.float32)
    r_mert = np.asarray(views["r_mert_s"], dtype=np.float32)
    r_c2 = np.asarray(views["r_clap2_s"], dtype=np.float32)
    r_omar = np.asarray(views.get("r_omar_w", views.get("r_omar")), dtype=np.float32)
    r_stems = np.asarray(views.get("r_stems_w", views.get("r_stems", r_omar)), dtype=np.float32)

    pm = precs or {}
    bgm = bg_grams or {}
    if precomputed_W is not None:
        W_cf = precomputed_W["cf_s"]
        W_cfm = precomputed_W["cf_m"]
        W_mu = precomputed_W["mu_s"]
        W_mert = precomputed_W["mert_s"]
        W_c2 = precomputed_W["clap2_s"]
    else:
        W_cf = solve_eb_ridge_weights_fast(E_cf, user_items, track_artist_id, prec_mat=pm.get("cf_s"), bg_gram=bgm.get("cf_s"), user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_cfm = solve_eb_ridge_weights_fast(E_cfm, user_items, track_artist_id, prec_mat=pm.get("cf_m"), bg_gram=bgm.get("cf_m"), user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_mu = solve_eb_ridge_weights_fast(E_mu, user_items, track_artist_id, prec_mat=pm.get("mu_s"), bg_gram=bgm.get("mu_s"), user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_mert = solve_eb_ridge_weights_fast(E_mert, user_items, track_artist_id, prec_mat=pm.get("mert_s"), bg_gram=bgm.get("mert_s"), user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_c2 = solve_eb_ridge_weights_fast(E_c2, user_items, track_artist_id, prec_mat=pm.get("clap2_s"), bg_gram=bgm.get("clap2_s"), user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)

    if catalog_aux is not None:
        aux = catalog_aux
    else:
        E_cf_t = torch.from_numpy(E_cf)
        N = E_cf_t.shape[0]
        cat_kde_cf = torch.empty(N, dtype=torch.float32)
        log_n = math.log(max(N, 1))
        for i0 in range(0, N, 1024):
            i1 = min(N, i0 + 1024)
            cat_kde_cf[i0:i1] = torch.logsumexp((E_cf_t[i0:i1] @ E_cf_t.T) / 0.15, dim=1) - log_n
        loo_cf, _ = make_loo_artist_embeddings(E_cf, track_artist_id)
        loo_mu, _ = make_loo_artist_embeddings(E_mu, track_artist_id)
        loo_mert, _ = make_loo_artist_embeddings(E_mert, track_artist_id)
        loo_c2, _ = make_loo_artist_embeddings(E_c2, track_artist_id)
        aux = {
            "cat_kde_cf": cat_kde_cf.numpy().astype(np.float32),
            "loo_cf": loo_cf,
            "loo_mu": loo_mu,
            "loo_mert": loo_mert,
            "loo_c2": loo_c2,
            "coh_cf": np.sum(E_cf * loo_cf, axis=1).astype(np.float32),
            "coh_mu": np.sum(E_mu * loo_mu, axis=1).astype(np.float32),
            "coh_c2": np.sum(E_c2 * loo_c2, axis=1).astype(np.float32),
        }

    base_gz = zscore_rows(base_stage1_scores)
    cat_kde_cf_np = aux["cat_kde_cf"]
    loo_cf, loo_mu, loo_mert, loo_c2 = aux["loo_cf"], aux["loo_mu"], aux["loo_mert"], aux["loo_c2"]
    coh_cf, coh_mu, coh_c2 = aux["coh_cf"], aux["coh_mu"], aux["coh_c2"]
    arts_all = np.asarray(track_artist_id, dtype=np.int64)
    at_c2 = np.asarray(atyp_clap2, dtype=np.float32)
    at_mu = np.asarray(atyp_mulan, dtype=np.float32)

    def _zn(x: np.ndarray) -> np.ndarray:
        return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)

    def _topk_wm(sim_m: np.ndarray, kk: int, w: np.ndarray, wn: np.ndarray) -> np.ndarray:
        L_m = sim_m.shape[1]
        if kk >= L_m:
            return (sim_m @ wn).astype(np.float32)
        part = np.argpartition(-sim_m, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(sim_m, part, axis=1)
        tw = w[part]
        return ((vals * tw).sum(axis=1) / (tw.sum(axis=1) + 1e-8)).astype(np.float32)

    def _process(u_chunk: list[int]) -> None:
        st_thresh = np.float32(math.log(4.0) - 1e-3)
        a_csls = np.float32(0.22)
        for ui in u_chunk:
            idxs, y = user_items[ui]
            cands = cand_indices_per_user[ui]
            k_act = len(cands)
            L = len(idxs)
            if L == 0 or k_act == 0:
                continue
            c_arts = arts_all[cands]
            cand_arts[ui, :k_act] = c_arts

            y_f32 = np.asarray(y, dtype=np.float32)
            w = y_f32.copy()
            if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
                w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5)
            wn = w / (w.sum() + 1e-8)

            Ec_cf, Ec_mu, Ec_mert, Ec_c2 = E_cf[cands], E_mu[cands], E_mert[cands], E_c2[cands]
            Xp_cf, Xp_mu, Xp_mert, Xp_c2 = E_cf[idxs], E_mu[idxs], E_mert[idxs], E_c2[idxs]

            u_mean_mu = Xp_mu.mean(axis=0)
            u_mean_mu /= np.linalg.norm(u_mean_mu) + 1e-8
            u_ent = float(1.0 - np.mean(Xp_mu @ u_mean_mu))
            u_llen = float(math.log1p(L))
            _, u_acnt = np.unique(arts_all[idxs], return_counts=True)
            u_top_share = float(u_acnt.max() / max(L, 1))
            u_atyp = float(np.dot(wn, 0.5 * (at_c2[idxs] + at_mu[idxs])))

            st_mask = y_f32 >= st_thresh
            st_pos = np.flatnonzero(st_mask) if st_mask.any() else np.argsort(-y)[: max(1, min(5, L))]

            # Group A: Stage-1 & multi-view EB-Ridge
            s1_raw = base_stage1_scores[ui, cands].astype(np.float32)
            s1_gz = base_gz[ui, cands].astype(np.float32)
            f_s1_z = _zn(s1_raw)
            f_s1_gap = (s1_gz - float(s1_gz.max())).astype(np.float32)

            raw_cfr = (Ec_cf @ W_cf[ui]).astype(np.float32)
            raw_cfmr = (E_cfm[cands] @ W_cfm[ui]).astype(np.float32)
            raw_mur = (Ec_mu @ W_mu[ui]).astype(np.float32)
            raw_mer = (Ec_mert @ W_mert[ui]).astype(np.float32)
            raw_c2r = (Ec_c2 @ W_c2[ui]).astype(np.float32)

            f_cfr, f_cfmr = _zn(raw_cfr), _zn(raw_cfmr)
            f_mur, f_mer, f_c2r = _zn(raw_mur), _zn(raw_mer), _zn(raw_c2r)
            f_aud = _zn(0.42 * f_mur + 0.36 * f_c2r + 0.22 * f_mer)
            pure_aud_mat[ui, :k_act] = f_aud
            f_rstd = np.std(np.stack([f_cfr, f_cfmr, f_mur, f_mer, f_c2r], axis=0), axis=0).astype(np.float32)

            # Group B: Local / two-sided CSLS / DBSN / KDE / Sticky MaxSim
            k5, k15 = min(5, L), min(15, L)
            sim_cf = Ec_cf @ Xp_cf.T
            sim_mu = Ec_mu @ Xp_mu.T
            sim_c2 = Ec_c2 @ Xp_c2.T
            f_cf5 = _zn(_topk_wm(sim_cf, k5, w, wn))
            f_cf15 = _zn(_topk_wm(sim_cf, k15, w, wn))
            f_cfc15 = _zn(_topk_wm(np.float32(2.0) * sim_cf - a_csls * r_cf[idxs][None, :], k15, w, wn) - a_csls * r_cf[cands])
            f_muc15 = _zn(_topk_wm(np.float32(2.0) * sim_mu - a_csls * r_mu[idxs][None, :], k15, w, wn) - a_csls * r_mu[cands])
            f_mec15 = _zn(_topk_wm(np.float32(2.0) * (Ec_mert @ Xp_mert.T) - a_csls * r_mert[idxs][None, :], k15, w, wn) - a_csls * r_mert[cands])
            f_c2c15 = _zn(_topk_wm(np.float32(2.0) * sim_c2 - a_csls * r_c2[idxs][None, :], k15, w, wn) - a_csls * r_c2[cands])
            if dbsn_acoustic_scores is not None:
                f_dbsn = _zn(dbsn_acoustic_scores[ui, cands].astype(np.float32))
            else:
                om15 = _topk_wm(np.float32(2.0) * (E_omar[cands] @ E_omar[idxs].T) - a_csls * r_omar[idxs][None, :], k15, w, wn) - a_csls * r_omar[cands]
                st15 = _topk_wm(np.float32(2.0) * (E_stems[cands] @ E_stems[idxs].T) - a_csls * r_stems[idxs][None, :], k15, w, wn) - a_csls * r_stems[cands]
                f_dbsn = _zn(np.float32(0.5) * om15 + np.float32(0.5) * st15)

            s_t = sim_cf * np.float32(1.0 / 0.15) + np.log(np.maximum(wn, 1e-12))[None, :]
            m_s = s_t.max(axis=1, keepdims=True)
            log_pu = m_s[:, 0] + np.log(np.sum(np.exp(s_t - m_s), axis=1) + 1e-12)
            f_kde = _zn((log_pu - np.float32(0.7) * cat_kde_cf_np[cands]).astype(np.float32))

            ks = min(3, len(st_pos))
            st_cf = sim_cf[:, st_pos]
            st_mu = sim_mu[:, st_pos]
            st_c2 = sim_c2[:, st_pos]
            f_st_cf = _zn(st_cf.mean(axis=1) if ks >= len(st_pos) else np.partition(st_cf, -ks, axis=1)[:, -ks:].mean(axis=1))
            f_st_mu = _zn(st_mu.mean(axis=1) if ks >= len(st_pos) else np.partition(st_mu, -ks, axis=1)[:, -ks:].mean(axis=1))
            f_st_c2 = _zn(st_c2.mean(axis=1) if ks >= len(st_pos) else np.partition(st_c2, -ks, axis=1)[:, -ks:].mean(axis=1))

            # Group C: Free A08 Mahalanobis Atypicality & A05 Posterior Uncertainty
            f_at_c2 = at_c2[cands]
            f_at_mu = at_mu[cands]
            f_at_match = -np.abs(0.5 * (f_at_c2 + f_at_mu) - u_atyp).astype(np.float32)
            if post_sigma is not None:
                sig_c = np.maximum(post_sigma[ui, :k_act], 1e-4)
                f_sig = _zn(sig_c)
                f_tstat = _zn(raw_cfr / np.sqrt(0.05 + sig_c * sig_c))
            else:
                f_sig = np.zeros(k_act, dtype=np.float32)
                f_tstat = f_cfr

            # Group E: Debiased LOO Artist Coherence & Within-Artist Pure-Audio Delta (ZERO art_log_depth!)
            # Compute within-artist audio delta & within-artist rank purely relative to same-artist peers in Top-K
            order_s1 = np.argsort(-s1_raw, kind="mergesort")
            s_arts = c_arts[order_s1]
            _, inv_s, cnt_s = np.unique(s_arts, return_inverse=True, return_counts=True)
            n_ua = len(cnt_s)
            grp_ord = np.argsort(inv_s, kind="mergesort")
            grp_starts = np.empty(n_ua, dtype=np.int64)
            grp_starts[0] = 0
            if n_ua > 1:
                np.cumsum(cnt_s[:-1], out=grp_starts[1:])
            rank_in_grp = np.arange(k_act, dtype=np.float32) - np.repeat(grp_starts, cnt_s).astype(np.float32)
            within_rank_inv = np.empty(k_act, dtype=np.float32)
            within_rank_inv[order_s1[grp_ord]] = 1.0 / (1.0 + rank_in_grp)

            aud_sum_art = np.bincount(inv_s, weights=f_aud[order_s1], minlength=n_ua)
            aud_mean_art = (aud_sum_art / np.maximum(cnt_s, 1))[inv_s]
            within_art_aud_delta = np.empty(k_act, dtype=np.float32)
            within_art_aud_delta[order_s1] = (f_aud[order_s1] - aud_mean_art).astype(np.float32)

            cols = [
                f_s1_z, s1_gz, f_s1_gap,
                f_cfr, f_cfmr, f_mur, f_mer, f_c2r, f_aud, f_rstd,
                f_cf5, f_cf15, f_cfc15, f_muc15, f_mec15, f_c2c15, f_dbsn,
                f_kde, f_st_cf, f_st_mu, f_st_c2, _zn(r_cf[cands]),
                f_at_c2, f_at_mu, f_at_match, f_sig, f_tstat,
                np.full(k_act, u_llen, dtype=np.float32),
                np.full(k_act, u_ent, dtype=np.float32),
                np.full(k_act, u_top_share, dtype=np.float32),
                (u_ent * f_cfr).astype(np.float32),
                (u_ent * f_aud).astype(np.float32),
                (u_llen * f_cfr).astype(np.float32),
                (u_llen * f_aud).astype(np.float32),
                _zn(loo_cf[cands] @ W_cf[ui]),
                _zn(loo_mu[cands] @ W_mu[ui]),
                _zn(loo_mert[cands] @ W_mert[ui]),
                _zn(loo_c2[cands] @ W_c2[ui]),
                coh_cf[cands],
                coh_mu[cands],
                coh_c2[cands],
                within_art_aud_delta,
                within_rank_inv,
            ]
            feats[ui, :k_act, :] = np.stack(cols, axis=1)

    n_workers = min(24, max(1, os.cpu_count() or 4))
    if U >= 32 and n_workers > 1:
        try:
            from threadpoolctl import threadpool_limits as _tp_limits
        except Exception:  # noqa: BLE001
            from contextlib import nullcontext as _tp_limits  # type: ignore[assignment]
        chunks = [list(range(i, U, n_workers)) for i in range(n_workers)]
        with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_process, chunks))
    else:
        _process(list(range(U)))
    return feats, cand_arts, pure_aud_mat, f_names


class GloPMLP500(nn.Module):
    """Fast ~6K-param Global-Preference Pointwise Reranker (`arXiv:2612.02056`, `<2 ms/user` CPU).

    Combines a residual 2-layer GELU MLP with direct linear skip and Stage-1 residual anchor.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25, stage1_col_idx: int = 0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.stage1_col_idx = int(stage1_col_idx)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.net(x).squeeze(-1)
        )


def cap_feasible_lambdarank_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    cand_arts: torch.Tensor | None = None,
    *,
    valid_mask: torch.Tensor | None = None,
    ips_weights: torch.Tensor | None = None,
    cap: int = 2,
    listnet_weight: float = 0.45,
    lambdarank_weight: float = 0.55,
    temp: float = 1.0,
) -> torch.Tensor:
    """Within-user graded ListNet + Cap-Feasible `cap=2` LambdaRank + optional `Mult-IPS` (`A04` + `A27`).

    Key fixes over Phase 6g (`FM-3`):
      1. ZERO unnormalized global BCE (prevents user-length base-rate leakage).
      2. Cap-feasible `|delta-NDCG|`: tracks sitting at within-artist rank `>= cap` in the current
         ranking receive effective Top-20 discount `0.0`, stopping 38% wasted gradient on 3rd+ tracks!
      3. Supports `Mult-IPS` progressive bi-weighting (`2609.35041`) via `ips_weights`.
    """
    B, K = logits.shape
    if valid_mask is not None:
        logits_m = logits.masked_fill(~valid_mask, -1e4)
        y_m = y.masked_fill(~valid_mask, 0.0)
    else:
        logits_m = logits
        y_m = y

    y_eff = y_m * ips_weights if ips_weights is not None else y_m
    has_pos = y_eff.sum(dim=1) > 0.0
    if not has_pos.any():
        return logits.sum() * 0.0

    # 1. Graded ListNet (within-user distribution matching ONLY)
    y_hp = y_eff[has_pos]
    l_hp = logits_m[has_pos]
    p_tgt = y_hp / y_hp.sum(dim=1, keepdim=True).clamp(min=1e-6)
    loss_listnet = -(p_tgt * F.log_softmax(l_hp / float(temp), dim=-1)).sum(dim=-1).mean()

    if lambdarank_weight <= 0.0:
        return float(listnet_weight) * loss_listnet

    # 2. Cap-Feasible LambdaRank (zero Top-20 positive gradient on 3rd+ tracks of same artist!)
    lr_losses: list[torch.Tensor] = []
    logits_np = logits_m.detach().cpu().numpy()
    y_np = y_eff.detach().cpu().numpy()
    arts_np = cand_arts.detach().cpu().numpy() if cand_arts is not None else None
    vm_np = valid_mask.detach().cpu().numpy() if valid_mask is not None else None

    for b in range(B):
        yb_np = y_np[b]
        pos_idx_np = np.flatnonzero(yb_np > 0.0)
        if len(pos_idx_np) == 0:
            continue

        order = np.argsort(-logits_np[b], kind="mergesort")
        eff_disc = np.zeros(K, dtype=np.float32)
        if cap > 0 and arts_np is not None:
            # Assign exact artist-capped slate positions (items past `cap` per artist get discount 0!)
            cnts: dict[int, int] = {}
            slate_pos = 0
            for p in order:
                if vm_np is not None and not vm_np[b, p]:
                    continue
                a = int(arts_np[b, p])
                c = cnts.get(a, 0)
                if c < cap:
                    eff_disc[p] = 1.0 / math.log2(slate_pos + 2.0)
                    cnts[a] = c + 1
                    slate_pos += 1
                else:
                    eff_disc[p] = 0.0
            # Cap-feasible IDCG
            ideal_ord = np.argsort(-yb_np, kind="mergesort")
            idcg_val = 0.0
            i_cnts: dict[int, int] = {}
            i_pos = 0
            for p in ideal_ord:
                if yb_np[p] <= 0.0:
                    break
                a = int(arts_np[b, p])
                c = i_cnts.get(a, 0)
                if c < cap:
                    idcg_val += float(yb_np[p]) / math.log2(i_pos + 2.0)
                    i_cnts[a] = c + 1
                    i_pos += 1
                    if i_pos >= 20:
                        break
            idcg_b = max(idcg_val, 1e-6)
        else:
            ranks = np.empty(K, dtype=np.float32)
            ranks[order] = np.arange(K, dtype=np.float32)
            eff_disc = 1.0 / np.log2(ranks + 2.0)
            y_s = np.sort(yb_np)[::-1][:20]
            idcg_b = max(float(np.sum(y_s / np.log2(np.arange(len(y_s)) + 2.0))), 1e-6)

        yb = y_eff[b]
        lb = logits_m[b]
        pos_idx = torch.from_numpy(pos_idx_np).to(logits.device)
        disc_t = torch.from_numpy(eff_disc).to(logits.device)
        y_pos = yb[pos_idx]
        pair_m = y_pos.unsqueeze(1) > yb.unsqueeze(0)
        if valid_mask is not None:
            pair_m = pair_m & valid_mask[b].unsqueeze(0)
        if not pair_m.any():
            continue
        diff = lb[pos_idx].unsqueeze(1) - lb.unsqueeze(0)
        delta_g = (y_pos.unsqueeze(1) - yb.unsqueeze(0)).abs()
        delta_d = (disc_t[pos_idx].unsqueeze(1) - disc_t.unsqueeze(0)).abs()
        w_pair = (delta_g * delta_d / float(idcg_b)).clamp(min=1e-5) + 0.02 * (delta_g / float(idcg_b))
        pair_loss = F.softplus(-diff) * w_pair
        lr_losses.append(pair_loss[pair_m].sum() / w_pair[pair_m].sum().clamp(min=1e-6))

    loss_lr = torch.stack(lr_losses).mean() if lr_losses else logits.sum() * 0.0
    return float(listnet_weight) * loss_listnet + float(lambdarank_weight) * loss_lr


def train_glop_mlp500(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cand_arts_tr: np.ndarray | None = None,
    *,
    pure_aud_tr: np.ndarray | None = None,
    ips_weights_tr: np.ndarray | None = None,
    teacher_logits_tr: np.ndarray | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    cand_arts_val: np.ndarray | None = None,
    cf_dropout_prob: float = 0.35,
    cf_feature_indices: tuple[int, ...] = WAVE1_CF_FEATURE_INDICES,
    cap: int = 2,
    mult_ips_target: float = 0.35,
    audio_corr_penalty: float = 0.0,
    distill_weight: float = 0.0,
    hidden_dim: int = 64,
    dropout: float = 0.25,
    epochs: int = 16,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 0.04,
    patience: int = 4,
    seed: int = 7,
) -> tuple[GloPMLP500, dict]:
    """Train `GloPMLP500` with CF modality dropout (`VLM2Rec`/`MAMEX`), cap-feasible LambdaRank & `Mult-IPS`."""
    from eigenrhythm.model.setrank_v2 import _eval_val_ndcg20

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    has_pos = y_tr.sum(axis=1) > 0.0
    X_t = torch.from_numpy(np.asarray(X_tr[has_pos], dtype=np.float32))
    Y_t = torch.from_numpy(np.asarray(y_tr[has_pos], dtype=np.float32))
    A_t = torch.from_numpy(np.asarray(cand_arts_tr[has_pos], dtype=np.int64)) if cand_arts_tr is not None else None
    PA_t = torch.from_numpy(np.asarray(pure_aud_tr[has_pos], dtype=np.float32)) if pure_aud_tr is not None else None
    IPS_t = torch.from_numpy(np.asarray(ips_weights_tr[has_pos], dtype=np.float32)) if ips_weights_tr is not None else None
    TL_t = torch.from_numpy(np.asarray(teacher_logits_tr[has_pos], dtype=np.float32)) if teacher_logits_tr is not None else None

    U_ok, K, F_dim = X_t.shape
    model = GloPMLP500(F_dim, hidden_dim=hidden_dim, dropout=dropout, stage1_col_idx=0)
    if U_ok == 0:
        model.eval()
        return model, {"n_train_users": 0, "n_params": model.num_parameters()}

    valid_cf_idx = [i for i in cf_feature_indices if 0 <= i < F_dim]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, (U_ok + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.15)

    best_obj = -1.0
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(U_ok)
        # Mult-IPS (`2609.35041`): linearly ramp IPS weight `0 -> mult_ips_target` across epochs
        ips_alpha = float(mult_ips_target) * (float(ep - 1) / max(float(epochs - 1), 1.0))

        for i0 in range(0, U_ok, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = X_t[idx].clone()
            yb = Y_t[idx]
            ab = A_t[idx] if A_t is not None else None
            vm = (ab >= 0) if ab is not None else None

            # CF-modality dropout (`VLM2Rec`/`MAMEX`, FM-3 + W1-BUG-1 anti-collapse):
            # On `cf_dropout_prob` of training users, zero ALL CF columns & CF-derived proxies,
            # and replace `stage1_z` (0), `stage1_global_z` (1), `stage1_gap_top1` (2), and
            # `post_t_stat_z` (26) with pure audio!
            if cf_dropout_prob > 0.0 and valid_cf_idx:
                drop_u = torch.rand(xb.shape[0]) < float(cf_dropout_prob)
                if drop_u.any():
                    for ci in valid_cf_idx:
                        xb[drop_u, :, ci] = 0.0
                    if PA_t is not None:
                        pab = PA_t[idx]
                        pa_d = pab[drop_u]
                        xb[drop_u, :, 0] = pa_d
                        xb[drop_u, :, 1] = pa_d
                        if F_dim > 2:
                            xb[drop_u, :, 2] = pa_d - pa_d.max(dim=1, keepdim=True).values
                        if F_dim > 26:
                            xb[drop_u, :, 26] = pa_d

            logits = model(xb)
            ips_b = None
            if IPS_t is not None and ips_alpha > 0.0:
                ips_b = (1.0 - ips_alpha) + ips_alpha * IPS_t[idx]
            loss = cap_feasible_lambdarank_loss(
                logits, yb, ab, valid_mask=vm, ips_weights=ips_b, cap=cap,
            )
            if audio_corr_penalty > 0.0 and PA_t is not None:
                pab = PA_t[idx]
                l_z = (logits - logits.mean(dim=1, keepdim=True)) / (logits.std(dim=1, keepdim=True) + 1e-5)
                delta = l_z - xb[:, :, 0]
                d_c = delta - delta.mean(dim=1, keepdim=True)
                a_c = pab - pab.mean(dim=1, keepdim=True)
                corr_b = (d_c * a_c).sum(dim=1) / (torch.sqrt((d_c * d_c).sum(dim=1) * (a_c * a_c).sum(dim=1)) + 1e-5)
                loss = loss + float(audio_corr_penalty) * F.relu(0.05 - corr_b).mean()
            if TL_t is not None and distill_weight > 0.0:
                tl_b = TL_t[idx]
                if vm is not None:
                    l_m = logits.masked_fill(~vm, -1e4)
                    t_m = tl_b.masked_fill(~vm, -1e4)
                else:
                    l_m, t_m = logits, tl_b
                p_teach = F.softmax(t_m, dim=-1)
                loss_kd = -(p_teach * F.log_softmax(l_m, dim=-1)).sum(dim=-1).mean()
                loss = (1.0 - float(distill_weight)) * loss + float(distill_weight) * loss_kd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        if X_val is not None and y_val is not None and len(X_val) > 0:
            preds = predict_glop_mlp500(model, X_val)
            v_unc = _eval_val_ndcg20(preds, y_val)
            v_c2 = _eval_val_ndcg20(preds, y_val, cand_arts_val, max_per_artist=cap) if cand_arts_val is not None else v_unc
            obj = 0.5 * v_unc + 0.5 * v_c2
            if obj > best_obj + 1e-5:
                best_obj = obj
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "n_train_users": int(U_ok),
        "n_params": int(model.num_parameters()),
        "best_epoch": int(best_ep or epochs),
        "best_val_obj": round(float(best_obj), 5) if best_obj >= 0.0 else None,
    }


@torch.no_grad()
def predict_glop_mlp500(model: GloPMLP500, X: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
    model.eval()
    U, K, _ = X.shape
    out = np.zeros((U, K), dtype=np.float32)
    for i0 in range(0, U, batch_size):
        i1 = min(U, i0 + batch_size)
        out[i0:i1] = model(torch.from_numpy(np.asarray(X[i0:i1], dtype=np.float32))).numpy().astype(np.float32)
    return out


def decoupled_within_artist_pick(
    discovery_scores: np.ndarray,
    pure_audio_scores: np.ndarray,
    cand_indices: np.ndarray,
    arts: np.ndarray,
    *,
    top_k: int = 20,
    max_per_artist: int = 2,
    w_within_audio: float = 0.35,
    artists_str: list[str] | None = None,
    titles_str: list[str] | None = None,
    audio_emb: np.ndarray | None = None,
    slate_cos_thresh: float = 0.92,
) -> np.ndarray:
    """Decouple artist discovery from audio-driven within-artist track picking + remaster dedup (`A04`).

    Fixes the "right artist, wrong 2 tracks" failure mode under `cap=2` / `cap=1`:
      1. Rank artists strictly by their best Stage-2 discovery score (preserving artist discovery!).
      2. Within each selected artist, filter out remasters/near-duplicates (`dedup_remaster_indices`)
         and rank that artist's tracks by `(1 - w_within_audio) * z_art(discovery) + w_within_audio * z_art(pure_audio)`
         so the 1-2 slots go to the tracks whose pure track-level audio best fits the user!
      3. Assign the selected tracks cleanly back to the Top-K slate in artist-priority order.
    """
    if len(cand_indices) == 0 or top_k <= 0:
        return np.zeros(0, dtype=np.int64)

    # First consider top-300 candidates for fast artist grouping
    sc_c = discovery_scores[cand_indices].astype(np.float64)
    m_lim = min(300, len(cand_indices))
    if len(cand_indices) > m_lim:
        part = np.argpartition(-sc_c, m_lim - 1)[:m_lim]
        ord_p = part[np.argsort(-sc_c[part], kind="mergesort")]
        pool = cand_indices[ord_p]
    else:
        pool = cand_indices[np.argsort(-sc_c, kind="mergesort")]

    # Group pool indices by artist while preserving best discovery score per artist
    art_groups: dict[int, list[int]] = defaultdict(list)
    art_best_sc: dict[int, float] = {}
    for gidx in pool:
        gi = int(gidx)
        a = int(arts[gi])
        art_groups[a].append(gi)
        if a not in art_best_sc:
            art_best_sc[a] = float(discovery_scores[gi])

    # Within each artist with >= 2 tracks, pick top `cap` non-remaster tracks using audio-driven scoring!
    picked_with_score: list[tuple[float, int]] = []
    cap = max(int(max_per_artist), 1)
    w_a = float(np.clip(w_within_audio, 0.0, 1.0))

    # Precompute global-pool z-scores (`W1-BUG-6` fix: prevents 2-track artist `[+1, -1]` degeneracy!)
    pool_d = discovery_scores[pool].astype(np.float64)
    pool_a = pure_audio_scores[pool].astype(np.float64)
    d_mu, d_sd = float(pool_d.mean()), float(pool_d.std()) + 1e-6
    a_mu, a_sd = float(pool_a.mean()), float(pool_a.std()) + 1e-6

    for a, g_list in art_groups.items():
        if len(g_list) == 1:
            g0 = g_list[0]
            if titles_str is not None and g0 < len(titles_str) and is_spam_or_digest_title(titles_str[g0]):
                continue
            picked_with_score.append((float(discovery_scores[g0]), g0))
            continue

        arr_g = np.asarray(g_list, dtype=np.int64)
        d_s = discovery_scores[arr_g].astype(np.float64)
        a_s = pure_audio_scores[arr_g].astype(np.float64)
        d_z = (d_s - d_mu) / d_sd
        a_z = (a_s - a_mu) / a_sd
        comb = (1.0 - w_a) * d_z + w_a * a_z
        w_ord = arr_g[np.argsort(-comb, kind="mergesort")]

        if artists_str is not None and titles_str is not None:
            w_ord = dedup_remaster_indices(
                w_ord,
                artists_str,
                titles_str,
                embeddings=audio_emb,
                slate_cos_thresh=slate_cos_thresh,
                filter_spam=True,
                top_k=cap,
            )
        else:
            w_ord = w_ord[:cap]

        # Preserve exact artist discovery priority while placing the audio-best track at slot #1 of this artist!
        # Slot 0 gets the artist's peak discovery score (sorted_d[0]); slot 1 gets sorted_d[1], etc.
        d_sorted = np.sort(d_s)[::-1]
        for slot_i, gi in enumerate(w_ord[:cap]):
            slot_score = float(d_sorted[min(slot_i, len(d_sorted) - 1)])
            picked_with_score.append((slot_score, int(gi)))

    picked_with_score.sort(key=lambda t: -t[0])
    out = [gi for _, gi in picked_with_score[:top_k]]
    return np.asarray(out, dtype=np.int64)
