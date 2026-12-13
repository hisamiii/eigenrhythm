"""Lean Top-200 Supervised Reranker (`ListNetRerankerMLP`) with 5-View Per-User Gating (Phase 6f).

Trained directly on thousands of real external ListenBrainz users (strictly 0/939 corpus users,
strict 80/20 unseen-artist splits, play-count grading `sticky >= 3` > `1-2 plays` > hard negatives).
Consumes fast scalar features over the Top-200 candidates retrieved by `EigenRhythmUnifiedV3`:
  - Base UnifiedV3 score + per-view Ridge/kNN/CSLS scores (`cf_s`, `mu_s`, `mert_s`, `omar_w`, `stems_w`)
  - Closed-form Bayesian `KDE-Ratio` (`tau=0.15`)
  - Exact cosine MaxSim to top sticky plays (`plays >= 3`)
  - CSLS catalog hubness (`r_cf_s`, `r_mu_s`)
  - User taste entropy & history length + explicit 5-view per-user gating interactions
  - Optional leak-free embedding-level LOO artist-centroid scores & self-coherence (cleanly toggleable
    so single-track vs artist-coherent modes stay strictly separated).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.unified_v3 import (
    UnifiedV3Config,
    compute_adaptive_eb_params,
    make_loo_artist_embeddings,
)

SINGLE_TRACK_FEATURE_COUNT = 20

RERANK_FEATURE_NAMES: tuple[str, ...] = (
    # Strictly single-track features (indices 0..19)
    "v3_z",
    "cf_ridge",
    "mu_ridge",
    "mert_ridge",
    "cf_knn5",
    "cf_knn15",
    "cf_csls15",
    "mu_knn15",
    "mert_knn15",
    "omar_stems_csls",
    "kde_cf_015",
    "sticky_maxsim_cf",
    "sticky_maxsim_mu",
    "r_hub_cf",
    "r_hub_mu",
    "u_log_len",
    "u_entropy",
    "gate_ent_cf",
    "gate_ent_mu",
    "gate_ent_mert",
    # Optional leak-free LOO artist-level features (indices 20..25)
    "loo_cf_ridge",
    "loo_mu_ridge",
    "loo_mert_ridge",
    "loo_cf_knn15",
    "art_coh_cf",
    "art_coh_mu",
)


@torch.no_grad()
def fast_ridge_weights_for_view(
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
    v3_cfg: UnifiedV3Config | None = None,
) -> np.ndarray:
    """Compute per-user (EB-)Ridge weight matrix `(U, D)` for one view in float32."""
    U = len(user_items)
    N, D = emb.shape
    E = torch.from_numpy(np.asarray(emb, dtype=np.float32))
    G_all = (E.T @ E) / float(max(N, 1))
    I = torch.eye(D, dtype=torch.float32)
    P_eb = torch.from_numpy(np.asarray(prec_mat, dtype=np.float32)) if prec_mat is not None else None
    use_adaptive = v3_cfg is not None and v3_cfg.adaptive_shrinkage
    if not use_adaptive:
        if P_eb is not None and eb_mix > 0.0:
            P_reg_fixed = (1.0 - float(eb_mix)) * I + float(eb_mix) * P_eb
        else:
            P_reg_fixed = I
    else:
        P_reg_fixed = None

    W = torch.zeros((U, D), dtype=torch.float32)
    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        if use_adaptive and v3_cfg is not None:
            lam_eff, eb_eff, art_a_eff = compute_adaptive_eb_params(L, lam, v3_cfg)
        else:
            lam_eff, eb_eff, art_a_eff = float(lam), float(eb_mix), float(art_alpha)
        w = np.asarray(y, dtype=np.float64).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float64) ** 1.5)
        if art_a_eff > 0.0:
            arts = track_artist_id[idxs]
            ua, cnt = np.unique(arts, return_counts=True)
            cm = dict(zip(ua.tolist(), cnt.tolist()))
            w *= np.array([1.0 / (cm[int(a)] ** float(art_a_eff)) for a in arts], dtype=np.float64)
        wr_t = torch.from_numpy((w / (w.mean() + 1e-8)).astype(np.float32))
        Xp = E[torch.from_numpy(idxs)]
        Xw = Xp * torch.sqrt(wr_t).unsqueeze(1)
        if P_reg_fixed is not None:
            P_reg = P_reg_fixed
        elif P_eb is not None and eb_eff > 0.0:
            P_reg = (1.0 - eb_eff) * I + eb_eff * P_eb
        else:
            P_reg = I
        A = Xw.T @ Xw + (float(bg) * L) * G_all + float(lam_eff) * P_reg
        b = Xp.T @ wr_t
        try:
            W[ui] = torch.linalg.solve(A, b)
        except RuntimeError:
            W[ui] = b / (float(L) + float(lam_eff))
    return W.numpy().astype(np.float32)


@torch.no_grad()
def build_top_k_rerank_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    base_v3_scores: np.ndarray,
    views: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
    *,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
    precs: dict[str, np.ndarray] | None = None,
    eb_mix: float = 0.0,
    include_artist_features: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Extract fast per-candidate scalar features `(U, K, F)` over Top-K candidates per user."""
    U = len(user_items)
    K = max((len(c) for c in cand_indices_per_user), default=0)
    f_names = list(RERANK_FEATURE_NAMES if include_artist_features else RERANK_FEATURE_NAMES[:SINGLE_TRACK_FEATURE_COUNT])
    F_dim = len(f_names)
    feats = np.zeros((U, K, F_dim), dtype=np.float32)
    if U == 0 or K == 0:
        return feats, f_names

    E_cf = np.asarray(views["cf_s"], dtype=np.float32)
    E_mu = np.asarray(views["mu_s"], dtype=np.float32)
    E_mert = np.asarray(views["mert_s"], dtype=np.float32)
    E_omar = np.asarray(views["omar_w"], dtype=np.float32)
    E_stems = np.asarray(views["stems_w"], dtype=np.float32)
    r_cf = np.asarray(views["r_cf_s"], dtype=np.float32)
    r_mu = np.asarray(views["r_mu_s"], dtype=np.float32)
    r_mert = np.asarray(views["r_mert_s"], dtype=np.float32)
    r_omar = np.asarray(views["r_omar"], dtype=np.float32)
    r_stems = np.asarray(views["r_stems"], dtype=np.float32)

    if include_artist_features:
        loo_cf, _ = make_loo_artist_embeddings(E_cf, track_artist_id)
        loo_mu, _ = make_loo_artist_embeddings(E_mu, track_artist_id)
        loo_mert, _ = make_loo_artist_embeddings(E_mert, track_artist_id)
        coh_cf = np.sum(E_cf * loo_cf, axis=1).astype(np.float32)
        coh_mu = np.sum(E_mu * loo_mu, axis=1).astype(np.float32)
    else:
        loo_cf = loo_mu = loo_mert = coh_cf = coh_mu = None

    W_cf = fast_ridge_weights_for_view(E_cf, user_items, track_artist_id, prec_mat=(precs or {}).get("cf_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost)
    W_mu = fast_ridge_weights_for_view(E_mu, user_items, track_artist_id, prec_mat=(precs or {}).get("mu_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost)
    W_mert = fast_ridge_weights_for_view(E_mert, user_items, track_artist_id, prec_mat=(precs or {}).get("mert_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost)

    E_cf_t = torch.from_numpy(E_cf)
    N = E_cf_t.shape[0]
    cat_kde_cf = torch.empty(N, dtype=torch.float32)
    log_n = math.log(max(N, 1))
    for i0 in range(0, N, 1024):
        i1 = min(N, i0 + 1024)
        cat_kde_cf[i0:i1] = torch.logsumexp((E_cf_t[i0:i1] @ E_cf_t.T) / 0.15, dim=1) - log_n
    cat_kde_cf_np = cat_kde_cf.numpy()

    def _zn(x: np.ndarray) -> np.ndarray:
        return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)

    for ui, (idxs, y) in enumerate(user_items):
        cands = cand_indices_per_user[ui]
        k_act = len(cands)
        L = len(idxs)
        if L == 0 or k_act == 0:
            continue
        w = np.asarray(y, dtype=np.float32).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w *= (1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5))
        w_norm = w / (w.sum() + 1e-8)

        Xp_cf = E_cf[idxs]
        Xp_mu = E_mu[idxs]
        Xp_mert = E_mert[idxs]
        u_mean_mu = Xp_mu.mean(axis=0)
        u_mean_mu /= np.linalg.norm(u_mean_mu) + 1e-8
        u_ent = float(1.0 - np.mean(Xp_mu @ u_mean_mu))
        u_llen = float(math.log1p(L))

        st_mask = np.asarray(y, dtype=np.float32) >= (math.log(4.0) - 1e-3)
        st_idxs = idxs[st_mask] if st_mask.any() else idxs[np.argsort(-y)[: max(1, min(5, L))]]

        f_v3 = _zn(base_v3_scores[ui, cands])
        f_cfr = _zn(E_cf[cands] @ W_cf[ui])
        f_mur = _zn(E_mu[cands] @ W_mu[ui])
        f_mer = _zn(E_mert[cands] @ W_mert[ui])

        def _topk_wmean(sim_m: np.ndarray, kk: int, *, _L: int = L, _w: np.ndarray = w, _wn: np.ndarray = w_norm) -> np.ndarray:
            if kk >= _L:
                return (sim_m @ _wn).astype(np.float32)
            part = np.argpartition(-sim_m, kk - 1, axis=1)[:, :kk]
            vals = np.take_along_axis(sim_m, part, axis=1)
            tw = _w[part]
            tw /= tw.sum(axis=1, keepdims=True) + 1e-8
            return (vals * tw).sum(axis=1).astype(np.float32)

        k5 = min(5, L)
        k15 = min(15, L)
        sim_cf = E_cf[cands] @ Xp_cf.T
        f_cf5 = _zn(_topk_wmean(sim_cf, k5))
        f_cf15 = _zn(_topk_wmean(sim_cf, k15))
        f_cfc15 = _zn(_topk_wmean(sim_cf - 0.22 * r_cf[cands, None], k15))
        f_mu15 = _zn(_topk_wmean(E_mu[cands] @ Xp_mu.T - 0.22 * r_mu[cands, None], k15))
        f_me15 = _zn(_topk_wmean(E_mert[cands] @ Xp_mert.T - 0.22 * r_mert[cands, None], k15))
        sim_om = E_omar[cands] @ E_omar[idxs].T - 0.22 * r_omar[cands, None]
        sim_st = E_stems[cands] @ E_stems[idxs].T - 0.22 * r_stems[cands, None]
        f_omst = _zn(0.5 * _topk_wmean(sim_om, k15) + 0.5 * _topk_wmean(sim_st, k15))

        s_t = sim_cf / 0.15 + np.log(np.maximum(w_norm, 1e-12))[None, :]
        m_s = s_t.max(axis=1, keepdims=True)
        log_pu = m_s[:, 0] + np.log(np.sum(np.exp(s_t - m_s), axis=1) + 1e-12)
        f_kde = _zn(log_pu - 0.7 * cat_kde_cf_np[cands])

        ks = min(3, len(st_idxs))
        f_st_cf = _zn(np.partition(E_cf[cands] @ E_cf[st_idxs].T, -ks, axis=1)[:, -ks:].mean(axis=1))
        f_st_mu = _zn(np.partition(E_mu[cands] @ E_mu[st_idxs].T, -ks, axis=1)[:, -ks:].mean(axis=1))

        cols = [
            f_v3, f_cfr, f_mur, f_mer,
            f_cf5, f_cf15, f_cfc15,
            f_mu15, f_me15, f_omst,
            f_kde, f_st_cf, f_st_mu,
            _zn(r_cf[cands]), _zn(r_mu[cands]),
            np.full(k_act, u_llen, dtype=np.float32),
            np.full(k_act, u_ent, dtype=np.float32),
            u_ent * f_cfr, u_ent * f_mur, u_ent * f_mer,
        ]
        if include_artist_features and loo_cf is not None and loo_mu is not None and loo_mert is not None:
            cols.extend([
                _zn(loo_cf[cands] @ W_cf[ui]),
                _zn(loo_mu[cands] @ W_mu[ui]),
                _zn(loo_mert[cands] @ W_mert[ui]),
                _zn(_topk_wmean(loo_cf[cands] @ Xp_cf.T, k15)),
                coh_cf[cands],
                coh_mu[cands],
            ])
        feats[ui, :k_act, :] = np.stack(cols, axis=1)
    return feats, f_names


class ListNetRerankerMLP(nn.Module):
    """Lean ~4K-param 2-layer residual MLP reranker with 5-view per-user gating."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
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
        self.lin = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.lin(x) + 0.5 * self.net(x)).squeeze(-1)


def train_listnet_mlp_reranker(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    hidden_dim: int = 64,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 7,
) -> ListNetRerankerMLP:
    """Train `ListNetRerankerMLP` with play-count graded ListNet + weighted BCE loss."""
    torch.manual_seed(seed)
    has_pos = y_tr.sum(axis=1) > 0.0
    X = torch.from_numpy(np.asarray(X_tr[has_pos], dtype=np.float32))
    Y = torch.from_numpy(np.asarray(y_tr[has_pos], dtype=np.float32))
    U_ok, _, F_dim = X.shape
    model = ListNetRerankerMLP(F_dim, hidden_dim=hidden_dim, dropout=0.25)
    if U_ok == 0:
        model.eval()
        return model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(U_ok)
        for i0 in range(0, U_ok, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = X[idx]
            yb = Y[idx]
            logits = model(xb)
            p_tgt = yb / yb.sum(dim=1, keepdim=True).clamp(min=1e-6)
            loss_list = -(p_tgt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            pos_w = torch.where(yb > 0, yb, torch.ones_like(yb))
            loss_bce = F.binary_cross_entropy_with_logits(logits, (yb > 0).float(), weight=pos_w)
            loss = 0.75 * loss_list + 0.25 * loss_bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_listnet_reranker(model: ListNetRerankerMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.from_numpy(np.asarray(X, dtype=np.float32))).numpy().astype(np.float32)


def splice_top_k_scores(
    base_scores: np.ndarray,
    cand_idxs: list[np.ndarray],
    rerank_scores: np.ndarray,
    *,
    alpha: float = 1.0,
) -> np.ndarray:
    """Splice reranked Top-K scores cleanly into global `base_scores`, preserving global AUC."""
    out = zscore_rows(base_scores).copy()
    for ui, cands in enumerate(cand_idxs):
        k_act = len(cands)
        if k_act == 0:
            continue
        b_c = out[ui, cands]
        r_c = rerank_scores[ui, :k_act]
        r_z = (r_c - r_c.mean()) / (r_c.std() + 1e-6)
        b_z = (b_c - b_c.mean()) / (b_c.std() + 1e-6)
        comb = (1.0 - float(alpha)) * b_z + float(alpha) * r_z
        lo = float(b_c.min())
        hi = float(b_c.max())
        c_min, c_max = float(comb.min()), float(comb.max())
        scaled = lo + (comb - c_min) / max(c_max - c_min, 1e-6) * max(hi - lo, 0.5)
        out[ui, cands] = scaled.astype(np.float32)
    return out
