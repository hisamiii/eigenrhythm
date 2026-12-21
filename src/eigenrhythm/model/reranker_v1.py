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
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.unified_v3 import (
    UnifiedV3Config,
    make_loo_artist_embeddings,
    solve_eb_ridge_weights_fast,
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
    return solve_eb_ridge_weights_fast(
        emb,
        user_items,
        track_artist_id,
        prec_mat=prec_mat,
        eb_mix=eb_mix,
        lam=lam,
        bg=bg,
        art_alpha=art_alpha,
        user_recs=user_recs,
        rec_boost=rec_boost,
        v3_cfg=v3_cfg,
    )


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
    v3_cfg: UnifiedV3Config | None = None,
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

    W_cf = fast_ridge_weights_for_view(E_cf, user_items, track_artist_id, prec_mat=(precs or {}).get("cf_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
    W_mu = fast_ridge_weights_for_view(E_mu, user_items, track_artist_id, prec_mat=(precs or {}).get("mu_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
    W_mert = fast_ridge_weights_for_view(E_mert, user_items, track_artist_id, prec_mat=(precs or {}).get("mert_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)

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

    def _topk_wmean_one(sim_m: np.ndarray, kk: int, w: np.ndarray, w_norm: np.ndarray) -> np.ndarray:
        L_m = sim_m.shape[1]
        if kk >= L_m:
            return (sim_m @ w_norm).astype(np.float32)
        part = np.argpartition(-sim_m, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(sim_m, part, axis=1)
        tw = w[part]
        return ((vals * tw).sum(axis=1) / (tw.sum(axis=1) + 1e-8)).astype(np.float32)

    def _topk_wmean_pair(sim_m: np.ndarray, k_lo: int, k_hi: int, w: np.ndarray, w_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        L_m = sim_m.shape[1]
        if k_hi >= L_m:
            r_hi = (sim_m @ w_norm).astype(np.float32)
            r_lo = r_hi if k_lo >= L_m else _topk_wmean_one(sim_m, k_lo, w, w_norm)
            return r_lo, r_hi
        part_hi = np.argpartition(-sim_m, k_hi - 1, axis=1)[:, :k_hi]
        vals_hi = np.take_along_axis(sim_m, part_hi, axis=1)
        tw_hi = w[part_hi]
        r_hi = ((vals_hi * tw_hi).sum(axis=1) / (tw_hi.sum(axis=1) + 1e-8)).astype(np.float32)
        if k_lo >= k_hi:
            return r_hi, r_hi
        sub_lo = np.argpartition(-vals_hi, k_lo - 1, axis=1)[:, :k_lo]
        vals_lo = np.take_along_axis(vals_hi, sub_lo, axis=1)
        tw_lo = np.take_along_axis(tw_hi, sub_lo, axis=1)
        r_lo = ((vals_lo * tw_lo).sum(axis=1) / (tw_lo.sum(axis=1) + 1e-8)).astype(np.float32)
        return r_lo, r_hi

    def _process_chunk(u_indices: list[int]) -> None:
        st_thresh = np.float32(math.log(4.0) - 1e-3)
        for ui in u_indices:
            idxs, y = user_items[ui]
            cands = cand_indices_per_user[ui]
            k_act = len(cands)
            L = len(idxs)
            if L == 0 or k_act == 0:
                continue
            y_f32 = np.asarray(y, dtype=np.float32)
            w = y_f32.copy()
            if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
                w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5)
            w_norm = w / (w.sum() + 1e-8)

            # Gather candidate and history views ONCE per user (avoids redundant fancy-indexing copies)
            Ec_cf = E_cf[cands]
            Ec_mu = E_mu[cands]
            Ec_mert = E_mert[cands]
            Xp_cf = E_cf[idxs]
            Xp_mu = E_mu[idxs]
            Xp_mert = E_mert[idxs]

            u_mean_mu = Xp_mu.mean(axis=0)
            u_mean_mu /= np.linalg.norm(u_mean_mu) + 1e-8
            u_ent = float(1.0 - np.mean(Xp_mu @ u_mean_mu))
            u_llen = float(math.log1p(L))

            st_mask = y_f32 >= st_thresh
            st_pos = np.flatnonzero(st_mask) if st_mask.any() else np.argsort(-y)[: max(1, min(5, L))]

            f_v3 = _zn(base_v3_scores[ui, cands])
            f_cfr = _zn(Ec_cf @ W_cf[ui])
            f_mur = _zn(Ec_mu @ W_mu[ui])
            f_mer = _zn(Ec_mert @ W_mert[ui])

            k5 = min(5, L)
            k15 = min(15, L)
            sim_cf = Ec_cf @ Xp_cf.T
            sim_mu = Ec_mu @ Xp_mu.T
            raw_cf5, raw_cf15 = _topk_wmean_pair(sim_cf, k5, k15, w, w_norm)
            f_cf5 = _zn(raw_cf5)
            f_cf15 = _zn(raw_cf15)
            # Two-sided CSLS (RET-04): penalize both history hubness r[idxs] and candidate hubness r[cands]
            a_csls = np.float32(0.22)
            f_cfc15 = _zn(
                _topk_wmean_one(np.float32(2.0) * sim_cf - a_csls * r_cf[idxs][None, :], k15, w, w_norm)
                - a_csls * r_cf[cands]
            )
            f_mu15 = _zn(
                _topk_wmean_one(np.float32(2.0) * sim_mu - a_csls * r_mu[idxs][None, :], k15, w, w_norm)
                - a_csls * r_mu[cands]
            )
            f_me15 = _zn(
                _topk_wmean_one(np.float32(2.0) * (Ec_mert @ Xp_mert.T) - a_csls * r_mert[idxs][None, :], k15, w, w_norm)
                - a_csls * r_mert[cands]
            )
            raw_om15 = (
                _topk_wmean_one(np.float32(2.0) * (E_omar[cands] @ E_omar[idxs].T) - a_csls * r_omar[idxs][None, :], k15, w, w_norm)
                - a_csls * r_omar[cands]
            )
            raw_st15 = (
                _topk_wmean_one(np.float32(2.0) * (E_stems[cands] @ E_stems[idxs].T) - a_csls * r_stems[idxs][None, :], k15, w, w_norm)
                - a_csls * r_stems[cands]
            )
            f_omst = _zn(np.float32(0.5) * raw_om15 + np.float32(0.5) * raw_st15)

            s_t = sim_cf * np.float32(1.0 / 0.15) + np.log(np.maximum(w_norm, 1e-12))[None, :]
            m_s = s_t.max(axis=1, keepdims=True)
            log_pu = m_s[:, 0] + np.log(np.sum(np.exp(s_t - m_s), axis=1) + 1e-12)
            f_kde = _zn(log_pu - np.float32(0.7) * cat_kde_cf_np[cands])

            # Reuse columns of `sim_cf` & `sim_mu` directly for sticky MaxSim (zero extra GEMMs!)
            ks = min(3, len(st_pos))
            sim_st_cf = sim_cf[:, st_pos]
            sim_st_mu = sim_mu[:, st_pos]
            raw_st_cf = sim_st_cf.mean(axis=1) if ks >= len(st_pos) else np.partition(sim_st_cf, -ks, axis=1)[:, -ks:].mean(axis=1)
            raw_st_mu = sim_st_mu.mean(axis=1) if ks >= len(st_pos) else np.partition(sim_st_mu, -ks, axis=1)[:, -ks:].mean(axis=1)
            f_st_cf = _zn(raw_st_cf)
            f_st_mu = _zn(raw_st_mu)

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
                Lc_cf = loo_cf[cands]
                cols.extend([
                    _zn(Lc_cf @ W_cf[ui]),
                    _zn(loo_mu[cands] @ W_mu[ui]),
                    _zn(loo_mert[cands] @ W_mert[ui]),
                    _zn(_topk_wmean_one(Lc_cf @ Xp_cf.T, k15, w, w_norm)),
                    coh_cf[cands],
                    coh_mu[cands],
                ])
            feats[ui, :k_act, :] = np.stack(cols, axis=1)

    n_cpu = os.cpu_count() or 4
    n_workers = min(32, max(1, n_cpu))
    if U >= 32 and n_workers > 1:
        try:
            from threadpoolctl import threadpool_limits as _tp_limits
        except Exception:  # noqa: BLE001
            from contextlib import nullcontext as _tp_limits  # type: ignore[assignment]
        u_chunks = [list(range(i, U, n_workers)) for i in range(n_workers)]
        with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_process_chunk, u_chunks))
    else:
        _process_chunk(list(range(U)))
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
    valid_mask: np.ndarray | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    val_valid_mask: np.ndarray | None = None,
    hidden_dim: int = 64,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 2e-3,
    patience: int = 5,
    seed: int = 7,
) -> ListNetRerankerMLP:
    """Train `ListNetRerankerMLP` with masked graded ListNet + balanced BCE, cosine LR, and optional early stop."""
    torch.manual_seed(seed)
    y_arr = np.asarray(y_tr, dtype=np.float32)
    vm_arr = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else None
    y_eff = np.where(vm_arr, y_arr, 0.0) if vm_arr is not None else y_arr
    has_pos = y_eff.sum(axis=1) > 0.0
    X = torch.from_numpy(np.asarray(X_tr[has_pos], dtype=np.float32))
    Y = torch.from_numpy(np.asarray(y_eff[has_pos], dtype=np.float32))
    VM = torch.from_numpy(vm_arr[has_pos]) if vm_arr is not None else None
    U_ok, _, F_dim = X.shape
    model = ListNetRerankerMLP(F_dim, hidden_dim=hidden_dim, dropout=0.25)
    if U_ok == 0:
        model.eval()
        return model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    steps_per_ep = max(1, (U_ok + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)

    def _list_loss(logits: torch.Tensor, yb: torch.Tensor, vmb: torch.Tensor | None) -> torch.Tensor:
        if vmb is not None:
            logits_m = logits.masked_fill(~vmb, -1e4)
            yb_m = yb.masked_fill(~vmb, 0.0)
        else:
            logits_m = logits
            yb_m = yb
        hp = yb_m.sum(dim=1) > 0.0
        if not hp.any():
            return logits.sum() * 0.0
        l_hp = logits_m[hp]
        y_hp = yb_m[hp]
        p_tgt = y_hp / y_hp.sum(dim=1, keepdim=True).clamp(min=1e-6)
        loss_list = -(p_tgt * F.log_softmax(l_hp, dim=-1)).sum(dim=-1).mean()
        # Balanced pos/neg BCE (prevents 50:1-100:1 negative dominance at K=200..500)
        vm_hp = vmb[hp] if vmb is not None else torch.ones_like(y_hp, dtype=torch.bool)
        bce_raw = F.binary_cross_entropy_with_logits(logits[hp], (y_hp > 0.0).float(), reduction="none")
        pos_m = vm_hp & (y_hp > 0.0)
        neg_m = vm_hp & (y_hp <= 0.0)
        pos_bce = (bce_raw * y_hp)[pos_m].sum() / y_hp[pos_m].sum().clamp(min=1e-6) if pos_m.any() else logits.sum() * 0.0
        neg_bce = bce_raw[neg_m].mean() if neg_m.any() else logits.sum() * 0.0
        loss_bce = 0.5 * pos_bce + 0.5 * neg_bce
        return 0.75 * loss_list + 0.25 * loss_bce

    best_state = None
    best_val = float("inf")
    no_imp = 0
    X_vt = torch.from_numpy(np.asarray(X_val, dtype=np.float32)) if X_val is not None else None
    Y_vt = torch.from_numpy(np.asarray(y_val, dtype=np.float32)) if y_val is not None else None
    VM_vt = torch.from_numpy(np.asarray(val_valid_mask, dtype=bool)) if val_valid_mask is not None else None

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(U_ok)
        for i0 in range(0, U_ok, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = X[idx]
            yb = Y[idx]
            vmb = VM[idx] if VM is not None else None
            logits = model(xb)
            loss = _list_loss(logits, yb, vmb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if X_vt is not None and Y_vt is not None and len(X_vt) > 0:
            model.eval()
            with torch.no_grad():
                v_loss = float(_list_loss(model(X_vt), Y_vt, VM_vt).item())
            if v_loss < best_val - 1e-5:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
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
    """Splice reranked Top-K scores cleanly into global `base_scores` via exact empirical quantile matching.

    Audit2 P0-4: Maps the blended Top-K rank order onto the exact sorted values `np.sort(b_c)`
    of the Top-K `base_scores` slice. Preserves the exact marginal score distribution of `base_scores`
    (`delta_bpp == 0.0` for any identity-order reranker, zero rank-K boundary cliff, exact `alpha == 0.0` identity).
    """
    out = zscore_rows(base_scores).copy()
    a = float(alpha)
    if a <= 0.0:
        return out
    for ui, cands in enumerate(cand_idxs):
        k_act = len(cands)
        if k_act <= 1:
            continue
        b_c = out[ui, cands].astype(np.float64)
        r_c = rerank_scores[ui, :k_act].astype(np.float64)
        r_z = (r_c - r_c.mean()) / (r_c.std() + 1e-6)
        b_z = (b_c - b_c.mean()) / (b_c.std() + 1e-6)
        comb = (1.0 - a) * b_z + a * r_z
        # Exact empirical quantile matching onto np.sort(b_c) (deterministic tie-break by b_c)
        order = np.lexsort((b_c, comb))
        b_sorted = np.sort(b_c)
        matched = np.empty_like(b_c, dtype=np.float32)
        matched[order] = b_sorted.astype(np.float32)
        out[ui, cands] = matched
    return out
