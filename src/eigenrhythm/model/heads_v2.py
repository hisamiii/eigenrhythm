"""Phase 6c upgraded audio-to-CF projector and three lean, principled user-scoring heads.

Addresses the 6 audited Phase 6 ML bugs with standalone, non-overfitting architectures:
  1. `WhitenedCFProjector`: Residual multi-view SigLIP + symmetric InfoNCE CF projector over
     PCA-whitened `MuQ-MuLan` + whitened `OMAR-RQ` + whitened 4-stems + dynamics (with geometry
     preservation and post-standardization jitter).
  2. Head A (`score_multiview_ridge_kernel`): Closed-form full-catalog regularized Ridge +
     multi-modal von Mises-Fisher (vMF) / spherical-prototype kernel with CSLS hubness correction.
  3. Head B (`LeanSignedMaxSimV2` / `train_score_lean_maxsim_v2`): Fixed-backbone parameter-lean
     Signed MaxSim v2 (zero 1.1M per-user linear layers), k-means++ initialized prototypes +
     global centroid residual, mixed uniform + in-genre hard-negative mining, veto strictly gated
     by presence of explicit negative/skip labels, and optional bounded `ConcaveDynamicityHead`.
  4. Head C (`CrossUserSetToQueryTransformer` / `train_eval_xuser_transformer_5fold`):
     Strict 5-fold user cross-validation rotation-invariant Set-to-Query Attention Transformer
     mapping a listener's history directly to K multi-facet taste queries + global query in
     exact whitened/CF space with per-view cosine scale matching.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.signed_maxsim import ConcaveDynamicityHead

log = logging.getLogger(__name__)


def _l2_norm_np(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def zscore_rows(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=1, keepdims=True)
    sd = mat.std(axis=1, keepdims=True) + 1e-6
    return ((mat - mu) / sd).astype(np.float32)


@torch.no_grad()
def compute_csls_hubness(
    emb: np.ndarray,
    k: int = 20,
    chunk_size: int = 1024,
    *,
    device: str | torch.device | None = None,
    ref_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Unsupervised catalog CSLS hubness r_k(i) = mean cosine to top-k catalog neighbors.

    When `ref_mask` `(N,)` bool is supplied (P0-7 zero-leakage), neighbors are drawn strictly
    from `ref_mask == True` tracks so mutating held-out tracks changes `r_k` on allowed tracks
    by exact `0.0`.
    """
    N = emb.shape[0]
    if N <= 1:
        return np.zeros(N, dtype=np.float32)
    E_np = np.ascontiguousarray(emb, dtype=np.float32)
    if ref_mask is not None:
        rm = np.asarray(ref_mask, dtype=bool)
        if rm.shape != (N,):
            raise ValueError(f"ref_mask shape {rm.shape} != ({N},)")
        ref_idx = np.flatnonzero(rm)
        M = int(ref_idx.size)
        if M <= 1:
            return np.zeros(N, dtype=np.float32)
        kk = min(k, M - 1)
        R_np = np.ascontiguousarray(E_np[ref_idx], dtype=np.float32)
        orig_to_ref = np.full(N, -1, dtype=np.int64)
        orig_to_ref[ref_idx] = np.arange(M, dtype=np.int64)
    else:
        M = N
        kk = min(k, N - 1)
        R_np = E_np
        orig_to_ref = None

    dev = torch.device(device) if device is not None else torch.device("cpu")
    use_gpu = dev.type == "cuda" and torch.cuda.is_available() and N >= 1024
    if use_gpu:
        E = torch.from_numpy(E_np).to(dev)
        R = E if orig_to_ref is None else torch.from_numpy(R_np).to(dev)
        o2r_t = None if orig_to_ref is None else torch.from_numpy(orig_to_ref).to(dev)
        # Keep working similarity chunk <= ~256 MiB VRAM
        eff_chunk = max(128, min(int(chunk_size), int((64 * 1024 * 1024) // max(M, 1))))
        r_t = torch.empty(N, dtype=torch.float32, device=dev)
        for i0 in range(0, N, eff_chunk):
            i1 = min(N, i0 + eff_chunk)
            sim = E[i0:i1] @ R.T
            rows = torch.arange(i1 - i0, device=dev)
            if o2r_t is None:
                sim[rows, rows + i0] = -1e9
            else:
                cols = o2r_t[i0:i1]
                has_self = cols >= 0
                if bool(has_self.any().item()):
                    sim[rows[has_self], cols[has_self]] = -1e9
            r_t[i0:i1] = torch.topk(sim, kk, dim=1, sorted=False).values.mean(dim=1)
        return r_t.cpu().numpy()
    E = torch.from_numpy(E_np)
    R = E if orig_to_ref is None else torch.from_numpy(R_np)
    r = np.zeros(N, dtype=np.float32)
    for i0 in range(0, N, chunk_size):
        i1 = min(N, i0 + chunk_size)
        sim = E[i0:i1] @ R.T
        # Mask exact self-diagonal so unsorted topk excludes self cleanly without needing sorted=True
        rows = torch.arange(i1 - i0)
        if orig_to_ref is None:
            sim[rows, rows + i0] = -1e9
        else:
            cols = torch.from_numpy(orig_to_ref[i0:i1])
            has_self = cols >= 0
            if bool(has_self.any().item()):
                sim[rows[has_self], cols[has_self]] = -1e9
        topv = torch.topk(sim, kk, dim=1, sorted=False).values
        r[i0:i1] = topv.mean(dim=1).numpy()
    return r


def fit_spherical_kmeans_pp(
    X: np.ndarray,
    weights: np.ndarray,
    k_protos: int = 12,
    iters: int = 8,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deterministic weighted spherical k-means++ -> (centers (K_eff, D), assign (L,), K_eff)."""
    L, D = X.shape
    if L == 0:
        return np.zeros((1, D), dtype=np.float32), np.zeros(0, dtype=np.int64), 0
    K_eff = max(1, min(int(k_protos), L))
    wn = np.asarray(weights, dtype=np.float64)
    wn = wn / (wn.sum() + 1e-12)
    Xf = np.asarray(X, dtype=np.float32)

    centers = [Xf[int(np.argmax(wn))]]
    for _ in range(1, K_eff):
        sims = np.max(Xf @ np.stack(centers).T, axis=1)
        dist = np.maximum(1.0 - sims, 1e-6) * wn
        centers.append(Xf[int(np.argmax(dist))])
    C = np.stack(centers).astype(np.float32)
    assign = np.zeros(L, dtype=np.int64)
    for _ in range(iters):
        assign = np.argmax(Xf @ C.T, axis=1)
        new_c = []
        for k in range(K_eff):
            m = assign == k
            if m.any():
                ck = (Xf[m] * wn[m, None]).sum(axis=0)
                new_c.append(ck / (np.linalg.norm(ck) + 1e-8))
            else:
                new_c.append(C[k])
        C = np.stack(new_c).astype(np.float32)
    assign = np.argmax(Xf @ C.T, axis=1)
    return C, assign.astype(np.int64), K_eff


# ---------------------------------------------------------------------------
# 1. Upgraded Whitened-Input Residual SigLIP + InfoNCE CF Projector (Bug #3)
# ---------------------------------------------------------------------------


class WhitenedCFProjector(nn.Module):
    """Residual multi-view SigLIP + InfoNCE projector over PCA-whitened audio views.

    Anchors directly to a learnable blend of sharp + smooth whitened `MuQ-MuLan` via a
    small-initialized residual MLP over `[mu_sharp, mu_smooth, omar_w, stems_w, dynamics_w]`
    so sparse/long-tail artists retain crisp acoustic geometry while co-listened artists align.
    """

    def __init__(
        self,
        mu_dim: int = 384,
        om_dim: int = 384,
        st_dim: int = 384,
        dyn_dim: int = 16,
        proj_dim: int = 384,
        hidden_dim: int = 512,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.mu_dim = int(mu_dim)
        self.proj_dim = int(proj_dim)
        in_dim = mu_dim * 2 + om_dim + st_dim + dyn_dim
        self.in_drop = nn.Dropout(dropout)
        self.delta_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )
        nn.init.normal_(self.delta_mlp[-1].weight, std=0.015)
        nn.init.zeros_(self.delta_mlp[-1].bias)

        self.skip_proj = nn.Linear(mu_dim, proj_dim, bias=False) if mu_dim != proj_dim else None
        self.skip_w = nn.Parameter(torch.tensor(0.30))
        self.delta_scale = nn.Parameter(torch.tensor(0.45))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-2.5))

    def forward(
        self,
        mu_sharp: torch.Tensor,
        mu_smooth: torch.Tensor,
        omar_w: torch.Tensor,
        stems_w: torch.Tensor,
        dynamics_w: torch.Tensor,
        *,
        noise_std: float = 0.0,
    ) -> torch.Tensor:
        if self.training and noise_std > 0.0:
            # Scale jitter relative to each input's per-coordinate std (1/sqrt(D) for unit-norm views)
            # so noise/signal ratio stays strictly calibrated (<= noise_std) regardless of embedding dim!
            def _rel_jitter(t: torch.Tensor) -> torch.Tensor:
                t_sd = t.detach().std().clamp(min=1e-4)
                return F.normalize(t + (float(noise_std) * t_sd) * torch.randn_like(t), dim=-1)

            mu_sharp = _rel_jitter(mu_sharp)
            mu_smooth = _rel_jitter(mu_smooth)
            omar_w = _rel_jitter(omar_w)
            stems_w = _rel_jitter(stems_w)
        a = torch.sigmoid(self.skip_w)
        base = F.normalize(a * mu_sharp + (1.0 - a) * mu_smooth, dim=-1)
        if self.skip_proj is not None:
            base = F.normalize(self.skip_proj(base), dim=-1)
        x = torch.cat([mu_sharp, mu_smooth, 0.40 * omar_w, 0.40 * stems_w, 0.12 * dynamics_w], dim=-1)
        delta = self.delta_mlp(self.in_drop(x))
        return F.normalize(base + self.delta_scale.clamp(0.0, 1.5) * delta, dim=-1)


def train_whitened_cf_projector(
    mu_sharp: np.ndarray,
    mu_smooth: np.ndarray,
    omar_w: np.ndarray,
    stems_w: np.ndarray,
    dynamics_w: np.ndarray,
    pairs: np.ndarray,
    weights: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    proj_dim: int = 384,
    steps: int = 420,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    geo_weight: float = 0.45,
    noise_std: float = 0.12,
    device: str = "cpu",
    seed: int = 7,
) -> tuple[WhitenedCFProjector, np.ndarray]:
    """Train WhitenedCFProjector strictly on provided cross-artist co-listening pairs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = mu_sharp.shape[0]
    model = WhitenedCFProjector(
        mu_dim=mu_sharp.shape[1],
        om_dim=omar_w.shape[1],
        st_dim=stems_w.shape[1],
        dyn_dim=dynamics_w.shape[1],
        proj_dim=proj_dim,
    ).to(device)

    t_sh = torch.from_numpy(np.asarray(mu_sharp, dtype=np.float32)).to(device)
    t_sm = torch.from_numpy(np.asarray(mu_smooth, dtype=np.float32)).to(device)
    t_om = torch.from_numpy(np.asarray(omar_w, dtype=np.float32)).to(device)
    t_st = torch.from_numpy(np.asarray(stems_w, dtype=np.float32)).to(device)
    t_dn = torch.from_numpy(np.asarray(dynamics_w, dtype=np.float32)).to(device)
    t_art = torch.from_numpy(np.asarray(track_artist_id, dtype=np.int64)).to(device)

    if len(pairs) < 16:
        model.eval()
        with torch.no_grad():
            cf = model(t_sh, t_sm, t_om, t_st, t_dn).cpu().numpy().astype(np.float32)
        return model.cpu(), cf

    p_prob = np.asarray(weights, dtype=np.float64)
    p_prob = p_prob / (p_prob.sum() + 1e-12)
    B = min(int(batch_size), max(32, len(pairs)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.06)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)

    model.train()
    for _ in range(steps):
        sel = rng.choice(len(pairs), size=B, p=p_prob, replace=len(pairs) < B)
        ia = torch.from_numpy(pairs[sel, 0]).to(device)
        ib = torch.from_numpy(pairs[sel, 1]).to(device)
        za = model(t_sh[ia], t_sm[ia], t_om[ia], t_st[ia], t_dn[ia], noise_std=noise_std)
        zb = model(t_sh[ib], t_sm[ib], t_om[ib], t_st[ib], t_dn[ib], noise_std=noise_std)

        scale = model.logit_scale.exp().clamp(1.0, 35.0)
        sim_raw = za @ zb.T
        sim = sim_raw * scale
        same_art = (
            (t_art[ia][:, None] == t_art[ib][None, :])
            | (ia[:, None] == ib[None, :])
            | (ia[:, None] == ia[None, :])
            | (ib[:, None] == ib[None, :])
        )
        same_art.fill_diagonal_(False)

        labels = 2.0 * torch.eye(B, device=device) - 1.0
        sig_mat = F.softplus(-labels * (sim + model.logit_bias)).masked_fill(same_art, 0.0)
        loss_sig = sig_mat.sum() / float(max(B, 1))

        inf_logits = sim.masked_fill(same_art, -1e9)
        tgt = torch.arange(B, device=device)
        loss_nce = 0.5 * (F.cross_entropy(inf_logits, tgt) + F.cross_entropy(inf_logits.T, tgt))

        neg_m = (~same_art) & (~torch.eye(B, dtype=torch.bool, device=device))
        if neg_m.any() and geo_weight > 0.0:
            froz_sim = 0.5 * (t_sh[ia] @ t_sh[ib].T) + 0.5 * (t_sm[ia] @ t_sm[ib].T)
            loss_geo = F.mse_loss(sim_raw[neg_m], froz_sim[neg_m])
        else:
            loss_geo = torch.tensor(0.0, device=device)

        loss = 0.35 * loss_sig + 0.65 * loss_nce + float(geo_weight) * loss_geo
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
            all_cf[i0:i1] = model(t_sh[i0:i1], t_sm[i0:i1], t_om[i0:i1], t_st[i0:i1], t_dn[i0:i1]).cpu().numpy()
    return model.cpu(), all_cf


# ---------------------------------------------------------------------------
# 2. Head A: Multi-View Closed-Form Kernel / Ridge (`eigenrhythm_ridge`)
# ---------------------------------------------------------------------------


def score_closed_form_ridge(
    emb: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 10.0,
    bg_weight: float = 3.0,
) -> np.ndarray:
    """Exact closed-form full-catalog regularized Ridge regression per user.

    Solves `(X_pos^T X_pos + bg_weight * |P_u| * G_all + lam * I) w = X_pos^T y_pos`
    where `G_all = (X^T X) / N` is precomputed once across the unlabeled catalog.
    """
    U = len(user_items)
    N, D = emb.shape
    G_all = (emb.astype(np.float64).T @ emb.astype(np.float64)) / max(N, 1)
    I = np.eye(D, dtype=np.float64)
    W = np.zeros((U, D), dtype=np.float32)
    for ui, (idxs, y) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        Xp = emb[idxs].astype(np.float64)
        yn = np.asarray(y, dtype=np.float64)
        yn = yn / (yn.mean() + 1e-8)
        A = Xp.T @ Xp + (bg_weight * len(idxs)) * G_all + lam * I
        b = Xp.T @ yn
        try:
            W[ui] = np.linalg.solve(A, b).astype(np.float32)
        except np.linalg.LinAlgError:
            W[ui] = (Xp.T @ yn / (len(idxs) + lam)).astype(np.float32)
    return (W @ emb.T).astype(np.float32)


@torch.no_grad()
def score_vmf_kernel(
    emb: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    tau: float = 0.14,
    csls_alpha: float = 0.35,
    r_hub: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-modal von Mises-Fisher (LogSumExp) cosine kernel density with CSLS hubness correction."""
    U = len(user_items)
    N = emb.shape[0]
    E_t = torch.from_numpy(np.asarray(emb, dtype=np.float32))
    rh = torch.from_numpy(r_hub.astype(np.float32)) if (r_hub is not None and csls_alpha > 0.0) else None
    out = np.zeros((U, N), dtype=np.float32)
    for ui, (idxs, y) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        Xp = E_t[torch.from_numpy(idxs)]
        sim = E_t @ Xp.T
        if rh is not None:
            sim = sim - float(csls_alpha) * rh[:, None]
        yn = np.asarray(y, dtype=np.float32)
        lw = torch.log(torch.from_numpy(yn / (yn.sum() + 1e-8)).clamp(min=1e-8))
        out[ui] = (float(tau) * torch.logsumexp(sim / float(tau) + lw[None, :], dim=1)).numpy()
    return out


def score_concave_dynamicity_ridge(
    dyn_v2: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 8.0,
    max_bonus: float = 0.25,
) -> np.ndarray:
    """Closed-form bounded concave dynamicity bonus per user (strictly concave Mahalanobis distance)."""
    U = len(user_items)
    N, D = dyn_v2.shape
    u_all = np.asarray(dyn_v2, dtype=np.float64)  # already bounded in (-1, 1)
    cat_var = u_all.var(axis=0) + 1e-4
    out = np.zeros((U, N), dtype=np.float32)
    for ui, (idxs, y) in enumerate(user_items):
        if len(idxs) < 5:
            continue
        Up = u_all[idxs]
        wn = np.asarray(y, dtype=np.float64)
        wn = wn / (wn.sum() + 1e-12)
        mu = (Up * wn[:, None]).sum(axis=0)
        var_u = ((Up - mu[None, :]) ** 2 * wn[:, None]).sum(axis=0)
        # Concentration alpha_d >= 0: higher only when user is tighter than catalog on feature d
        alpha = np.maximum(0.0, (cat_var - var_u) / (cat_var + lam * 1e-2))
        quad_pen = ((u_all - mu[None, :]) ** 2 * alpha[None, :]).sum(axis=1)
        # Normalize & bound cleanly via tanh -> strictly concave in u_all!
        z_pen = (quad_pen - quad_pen.mean()) / (quad_pen.std() + 1e-6)
        out[ui] = (-max_bonus * np.tanh(0.5 * z_pen)).astype(np.float32)
    return out


def score_multiview_ridge_kernel(
    views: list[tuple[str, np.ndarray, np.ndarray | None, float, float]],
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    ridge_lam: float = 10.0,
    ridge_bg: float = 3.0,
    vmf_tau: float = 0.14,
    csls_alpha: float = 0.35,
) -> np.ndarray:
    """Head A: Combine per-view closed-form Ridge + multi-modal vMF+CSLS kernel scores.

    Args:
        views: list of `(name, emb (N, D), r_hub (N,) | None, w_ridge, w_vmf)`.
        user_items: per-user `(train_idxs, train_weights)`.
    """
    U = len(user_items)
    N = views[0][1].shape[0]
    total = np.zeros((U, N), dtype=np.float32)
    w_sum = 0.0
    for _name, emb, r_hub, wr, wv in views:
        if wr > 0.0:
            sr = score_closed_form_ridge(emb, user_items, lam=ridge_lam, bg_weight=ridge_bg)
            total += float(wr) * zscore_rows(sr)
            w_sum += float(wr)
        if wv > 0.0:
            sv = score_vmf_kernel(emb, user_items, tau=vmf_tau, csls_alpha=csls_alpha, r_hub=r_hub)
            total += float(wv) * zscore_rows(sv)
            w_sum += float(wv)
    if w_sum > 0.0:
        total /= w_sum
    return total


# ---------------------------------------------------------------------------
# 3. Head B: Fixed-Backbone Parameter-Lean Signed MaxSim v2 (`eigenrhythm_maxsim_v2`)
# ---------------------------------------------------------------------------


class LeanSignedMaxSimV2(nn.Module):
    """Parameter-lean fixed-backbone Signed MaxSim v2 (~4-10K params/user, zero 1.1M projections).

    Features:
      - Multi-view k-means++ initialized positive prototypes + global centroid residual per view.
      - Learnable view weights, sharpness scale, LSE temperature, and CSLS hubness weight.
      - Asymmetric veto prototypes strictly gated OFF when `use_veto=False` (no explicit skips).
      - Optional bounded `ConcaveDynamicityHead` (strictly concave, zero-initialized).
    """

    def __init__(
        self,
        proto_inits: list[torch.Tensor],
        global_inits: list[torch.Tensor],
        *,
        use_veto: bool = False,
        n_neg_protos: int = 4,
        dynamicity_dim: int = 0,
    ):
        super().__init__()
        self.n_views = len(proto_inits)
        self.use_veto = bool(use_veto)
        self.dynamicity_dim = int(dynamicity_dim)

        self.protos = nn.ParameterList([nn.Parameter(p.clone().float()) for p in proto_inits])
        self.p_bias = nn.ParameterList([nn.Parameter(torch.zeros(p.shape[0])) for p in proto_inits])
        self.g_vecs = nn.ParameterList([nn.Parameter(g.clone().float()) for g in global_inits])
        self.view_logits = nn.Parameter(torch.zeros(self.n_views))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.45)))
        self.global_w = nn.Parameter(torch.tensor(0.65))
        self.csls_w = nn.Parameter(torch.tensor(0.28))

        if self.use_veto:
            d0 = proto_inits[0].shape[1]
            self.neg_protos = nn.Parameter(torch.randn(n_neg_protos, d0) / math.sqrt(d0))
            self.neg_thresh = nn.Parameter(torch.full((n_neg_protos,), 0.45))
            self.raw_veto_lam = nn.Parameter(torch.tensor(-1.0))

        if self.dynamicity_dim > 0:
            self.dyn_head = ConcaveDynamicityHead(self.dynamicity_dim, max_bonus=0.35)
        else:
            self.dyn_head = None

    def score_views(
        self,
        view_tensors: list[torch.Tensor],
        hub_vec: torch.Tensor | list[torch.Tensor | None] | None = None,
        dyn_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vw = torch.softmax(self.view_logits, dim=0)
        scale = self.log_scale.exp().clamp(2.0, 14.0)
        tau = self.log_tau.exp().clamp(0.18, 2.0)
        gw = self.global_w.clamp(0.20, 2.0)
        is_hub_list = isinstance(hub_vec, (list, tuple))
        cw = self.csls_w.clamp(0.0, 0.70) if hub_vec is not None else 0.0

        tot = torch.zeros(view_tensors[0].shape[0], device=view_tensors[0].device, dtype=torch.float32)
        for vi in range(self.n_views):
            z = view_tensors[vi]
            pn = F.normalize(self.protos[vi], dim=-1)
            gn = F.normalize(self.g_vecs[vi], dim=-1)
            hv = hub_vec[vi] if (is_hub_list and vi < len(hub_vec)) else (None if is_hub_list else (hub_vec if vi == 0 else None))
            if hv is not None:
                sim_p = (z @ pn.T - cw * hv.unsqueeze(-1)) * scale + self.p_bias[vi]
                sim_g = (z @ gn - cw * hv) * scale
            else:
                sim_p = (z @ pn.T) * scale + self.p_bias[vi]
                sim_g = (z @ gn) * scale
            tot = tot + vw[vi] * (tau * torch.logsumexp(sim_p / tau, dim=-1) + gw * sim_g)

        if self.use_veto:
            p_neg = F.normalize(self.neg_protos, dim=-1)
            neg_sim = view_tensors[0] @ p_neg.T
            veto = F.softplus(4.0 * (neg_sim - self.neg_thresh)).mean(dim=-1)
            tot = tot - F.softplus(self.raw_veto_lam).clamp(0.05, 2.0) * veto

        if self.dyn_head is not None and dyn_vec is not None:
            tot = tot + self.dyn_head(dyn_vec)
        return tot


def train_score_lean_maxsim_v2(
    views_per_user_fold: list[list[np.ndarray]],
    hub_per_user_fold: list[np.ndarray],
    user_to_fold: list[int],
    user_items: list[tuple[np.ndarray, np.ndarray]],
    track_artist_id: np.ndarray,
    *,
    explicit_neg_items: list[np.ndarray] | None = None,
    dynamicity_v2: np.ndarray | None = None,
    k_protos: int = 12,
    steps: int = 25,
    lr: float = 0.04,
    hard_neg_mode: str = "mixed",  # "mixed" (50% in-genre hard + 50% uniform) or "easy_only" (Phase 6 ablation)
    prox_weight: float = 0.25,
    seed: int = 7,
) -> np.ndarray:
    """Train & score Head B (Fixed-Backbone Lean Signed MaxSim v2) across all users."""
    U = len(user_items)
    N = views_per_user_fold[0][0].shape[0]
    out = np.zeros((U, N), dtype=np.float32)

    fold_vt = [[torch.from_numpy(np.asarray(vw, dtype=np.float32)) for vw in f_views] for f_views in views_per_user_fold]
    fold_ht = [torch.from_numpy(np.asarray(h, dtype=np.float32)) for h in hub_per_user_fold]
    dy_t = torch.from_numpy(np.asarray(dynamicity_v2, dtype=np.float32)) if dynamicity_v2 is not None else None
    dy_dim = int(dynamicity_v2.shape[1]) if dynamicity_v2 is not None else 0

    for ui in range(U):
        idxs, y = user_items[ui]
        if len(idxs) < 3:
            continue
        fi = user_to_fold[ui]
        views = views_per_user_fold[fi]
        V_t = fold_vt[fi]
        r_t = fold_ht[fi]
        n_v = len(views)

        torch.manual_seed(seed + ui * 17)
        rng = np.random.default_rng(seed + ui * 17)

        seen_a = {int(track_artist_id[i]) for i in idxs}
        unseen_pool = np.where(np.array([int(a) not in seen_a for a in track_artist_id], dtype=bool))[0]
        if len(unseen_pool) == 0:
            unseen_pool = np.arange(N, dtype=np.int64)

        p_inits = [torch.from_numpy(fit_spherical_kmeans_pp(vw[idxs], y, k_protos=k_protos)[0]) for vw in views]
        g_inits = []
        for vw in views:
            g = (vw[idxs] * y[:, None]).sum(axis=0)
            g /= np.linalg.norm(g) + 1e-8
            g_inits.append(torch.from_numpy(g.astype(np.float32)))

        # Bug #5 fix: gate use_veto strictly on presence of explicit skip/negative labels!
        neg_exp = explicit_neg_items[ui] if (explicit_neg_items is not None and len(explicit_neg_items[ui]) > 0) else None
        has_explicit_skips = neg_exp is not None and len(neg_exp) > 0

        model = LeanSignedMaxSimV2(
            p_inits, g_inits, use_veto=has_explicit_skips, dynamicity_dim=dy_dim
        )

        # Bug #5 fix: mixed uniform + in-genre hard-negative mining (vs Phase 6 easy_only ablation)
        anc_s = views[0][unseen_pool] @ g_inits[0].numpy()
        if hard_neg_mode == "mixed":
            q_lo, q_hi = np.quantile(anc_s, [0.55, 0.97])
            hard_pool = unseen_pool[(anc_s >= q_lo) & (anc_s <= q_hi)]
            if len(hard_pool) < 64:
                hard_pool = unseen_pool
        else:
            q_ez = float(np.quantile(anc_s, 0.40))
            hard_pool = unseen_pool[anc_s <= q_ez]
            if len(hard_pool) < 32:
                hard_pool = unseen_pool

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        pos_t = torch.from_numpy(idxs)
        y_t = torch.from_numpy((y / (y.mean() + 1e-8)).astype(np.float32))
        neg_exp_t = torch.from_numpy(neg_exp.astype(np.int64)) if has_explicit_skips else None

        model.train()
        for _ in range(steps):
            n_h = min(192, len(hard_pool))
            n_u = min(192, len(unseen_pool))
            if hard_neg_mode == "mixed":
                neg_np = np.concatenate([rng.choice(hard_pool, n_h, replace=False), rng.choice(unseen_pool, n_u, replace=False)])
            else:
                neg_np = rng.choice(hard_pool, min(384, len(hard_pool)), replace=False)
            neg_t = torch.from_numpy(neg_np.astype(np.int64))

            s_pos = model.score_views([vt[pos_t] for vt in V_t], r_t[pos_t], dy_t[pos_t] if dy_t is not None else None)
            s_neg = model.score_views([vt[neg_t] for vt in V_t], r_t[neg_t], dy_t[neg_t] if dy_t is not None else None)

            neg_lse = torch.logsumexp(s_neg, dim=0)
            loss = (y_t * F.softplus(neg_lse - s_pos)).mean()
            if neg_exp_t is not None:
                s_sk = model.score_views([vt[neg_exp_t] for vt in V_t], r_t[neg_exp_t], dy_t[neg_exp_t] if dy_t is not None else None)
                loss = loss + 0.50 * F.softplus(s_sk[:, None] - s_pos[None, :] + 0.5).mean()

            loss_prox = sum(
                (F.normalize(model.protos[vi], dim=-1) - p_inits[vi]).pow(2).mean()
                + (F.normalize(model.g_vecs[vi], dim=-1) - g_inits[vi]).pow(2).mean()
                for vi in range(n_v)
            )
            loss = loss + float(prox_weight) * loss_prox
            if model.dyn_head is not None:
                loss = loss + 0.05 * (model.dyn_head.weight.pow(2).sum() + model.dyn_head.quad_gate.pow(2))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            out[ui] = model.score_views(V_t, r_t, dy_t).numpy()
    return out


# ---------------------------------------------------------------------------
# 4. Head C: Cross-User In-Context Set-to-Query Attention Transformer (`eigenrhythm_xuser_ctx`)
# ---------------------------------------------------------------------------


class CrossUserSetToQueryTransformer(nn.Module):
    """Cross-User In-Context Set-to-Query Attention Transformer (strict 5-fold user CV).

    Reads a user's history via 2-layer Pre-LN Transformer + Cross-Attention over rotation-invariant
    geometric & behavioral features (cluster affinities, intra-history density, playcount, share,
    artist repetition, recency, hubness) and synthesizes `K` multi-facet taste queries + a global
    taste query directly in full whitened/CF catalog space with per-view cosine scale matching.
    """

    def __init__(
        self,
        view_cos_stds: list[float],
        *,
        n_queries: int = 10,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_views = len(view_cos_stds)
        self.n_queries = int(n_queries)
        self.register_buffer(
            "inv_vstd",
            torch.tensor([1.0 / max(float(s), 0.02) for s in view_cos_stds], dtype=torch.float32),
        )
        self.hist_in = nn.Sequential(nn.Linear(self.n_queries + 7, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.hist_enc = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.q_in = nn.Sequential(nn.Linear(5, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_q = nn.LayerNorm(d_model)
        self.q_ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

        self.route_q = nn.Linear(d_model, d_model)
        self.route_k = nn.Linear(d_model, d_model)
        self.route_scale = nn.Parameter(torch.tensor(0.20))
        self.q_bias_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.q_bias_head.weight)
        nn.init.zeros_(self.q_bias_head.bias)

        self.global_gate = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.global_gate[-1].weight)
        nn.init.zeros_(self.global_gate[-1].bias)

        # Initialize primary views stronger than side views (gradient adjusts freely)
        init_loc = torch.tensor([0.55, 0.25] + [0.08] * max(0, self.n_views - 2))[: self.n_views]
        init_glb = torch.tensor([0.55, 0.35] + [0.08] * max(0, self.n_views - 2))[: self.n_views]
        self.raw_w_loc = nn.Parameter(torch.log(torch.expm1(init_loc)))
        self.raw_w_glb = nn.Parameter(torch.log(torch.expm1(init_glb)))
        self.log_tau = nn.Parameter(torch.full((self.n_views,), math.log(1.8)))
        self.logit_temp = nn.Parameter(torch.tensor(math.log(1.2)))

    def forward_user(
        self,
        h_feats: torch.Tensor,
        log_w: torch.Tensor,
        q_stats: torch.Tensor,
        sim_hq: torch.Tensor,
        assign_oh: torch.Tensor,
        pad_mask: torch.Tensor,
        q_pad_mask: torch.Tensor,
        h_views: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        h = self.hist_in(h_feats)
        h = self.hist_enc(h, src_key_padding_mask=pad_mask)
        q = self.q_in(q_stats)
        q = q + self.cross(self.ln_q(q), h, h, key_padding_mask=pad_mask, need_weights=False)[0]
        q = q + self.q_ff(q)

        delta_att = torch.einsum("bkd,bld->bkl", self.route_q(q), self.route_k(h)) / math.sqrt(h.shape[-1])
        att_logits = 4.0 * assign_oh + 8.0 * sim_hq + log_w.unsqueeze(1) + self.route_scale.clamp(-1.0, 2.0) * delta_att
        att_logits = att_logits.masked_fill(pad_mask.unsqueeze(1), -1e9)
        att_w = torch.softmax(att_logits, dim=-1)
        q_bias = (0.5 * torch.tanh(self.q_bias_head(q).squeeze(-1))).masked_fill(q_pad_mask, -1e4)

        g_logits = (log_w + self.global_gate(h).squeeze(-1)).masked_fill(pad_mask, -1e9)
        g_w = torch.softmax(g_logits, dim=-1)

        q_views = [F.normalize(torch.einsum("bkl,bld->bkd", att_w, hv), dim=-1) for hv in h_views]
        g_views = [F.normalize(torch.einsum("bl,bld->bd", g_w, hv), dim=-1) for hv in h_views]
        return q_views, q_bias, g_views

    def score_candidates(
        self,
        q_views: list[torch.Tensor],
        q_bias: torch.Tensor,
        g_views: list[torch.Tensor],
        c_views: list[torch.Tensor],
    ) -> torch.Tensor:
        wl = F.softplus(self.raw_w_loc)
        wg = F.softplus(self.raw_w_glb)
        taus = self.log_tau.exp().clamp(0.4, 8.0)
        scale = self.logit_temp.exp().clamp(0.3, 6.0)

        tot = None
        for vi in range(self.n_views):
            qv, gv, cv = q_views[vi], g_views[vi], c_views[vi]
            inv_s = self.inv_vstd[vi]
            if cv.ndim == 2:
                sim_k = torch.einsum("bkd,nd->bkn", qv, cv) * inv_s + q_bias.unsqueeze(-1)
                sim_g = (gv @ cv.T) * inv_s
            else:
                sim_k = torch.einsum("bkd,bmd->bkm", qv, cv) * inv_s + q_bias.unsqueeze(-1)
                sim_g = torch.einsum("bd,bmd->bm", gv, cv) * inv_s
            tau_v = taus[vi]
            lse = tau_v * torch.logsumexp(sim_k / tau_v, dim=1)
            part = wl[vi] * lse + wg[vi] * sim_g
            tot = part if tot is None else (tot + part)
        return tot * scale


def _pack_user_history_for_transformer(
    idxs: np.ndarray,
    w: np.ndarray,
    rec: np.ndarray,
    primary_emb: np.ndarray,
    r_hub_z: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    K: int = 10,
    max_L: int = 128,
):
    if len(idxs) > max_L:
        top = np.argsort(w)[::-1][:max_L]
        idxs, w, rec = idxs[top], w[top], rec[top]
    L = len(idxs)
    Xp = primary_emb[idxs]
    C_eff, assign, K_eff = fit_spherical_kmeans_pp(Xp, w, k_protos=K, iters=6)
    C = np.zeros((K, Xp.shape[1]), dtype=np.float32)
    if K_eff > 0:
        C[:K_eff] = C_eff
    sim_hq = (C @ Xp.T).astype(np.float32)
    assign_oh = np.zeros((K, L), dtype=np.float32)
    if L > 0:
        assign_oh[assign, np.arange(L)] = 1.0
    S_hh = Xp @ Xp.T
    np.fill_diagonal(S_hh, 0.0)
    mean_s = S_hh.sum(axis=1) / max(L - 1, 1)
    max_s = S_hh.max(axis=1) if L > 1 else np.zeros(L, dtype=np.float32)

    arts = track_artist_id[idxs]
    ac: dict[int, int] = {}
    for a in arts:
        ac[int(a)] = ac.get(int(a), 0) + 1
    art_inv = np.array([1.0 / math.sqrt(ac[int(a)]) for a in arts], dtype=np.float32)
    w_sum = float(w.sum()) + 1e-8
    lw = np.log(np.maximum(w, 1e-4)).astype(np.float32)

    h_f = np.zeros((L, K + 7), dtype=np.float32)
    h_f[:, :K] = sim_hq.T
    h_f[:, K + 0] = np.log1p(w)
    h_f[:, K + 1] = w / w_sum * L
    h_f[:, K + 2] = art_inv
    h_f[:, K + 3] = rec
    h_f[:, K + 4] = r_hub_z[idxs]
    h_f[:, K + 5] = mean_s
    h_f[:, K + 6] = max_s

    q_st = np.zeros((K, 5), dtype=np.float32)
    q_pad = np.ones(K, dtype=bool)
    for k in range(K_eff):
        m = assign == k
        q_pad[k] = False
        if m.any():
            q_st[k] = [
                float(m.mean()),
                float(w[m].sum() / w_sum),
                float(len(set(int(a) for a in arts[m])) / max(int(m.sum()), 1)),
                float(sim_hq[k, m].mean()),
                float(rec[m].mean()),
            ]
    return idxs, h_f, lw, q_st, sim_hq, assign_oh, q_pad


def train_eval_xuser_transformer_5fold(
    views_per_fold: list[list[np.ndarray]],
    folds: list[list[int]],
    user_events_pack: list[tuple[np.ndarray, np.ndarray, np.ndarray]],  # (idxs, w, rec)
    track_artist_id: np.ndarray,
    r_hub_primary: np.ndarray,
    *,
    fold_excluded_artists: list[set[int]] | None = None,
    n_queries: int = 10,
    steps: int = 140,
    batch_users: int = 24,
    lr: float = 3e-3,
    seed: int = 7,
) -> np.ndarray:
    """Strict 5-fold user CV training & scoring of CrossUserSetToQueryTransformer.

    Evaluated users in fold `f` are 100% unseen during fold `f` training. When
    `fold_excluded_artists[f]` is provided (cold_unseen_artist), every track by any excluded
    artist is stripped from ALL training users' histories, targets, and negative pools!
    """
    U = len(user_events_pack)
    N = views_per_fold[0][0].shape[0]
    out = np.zeros((U, N), dtype=np.float32)
    r_hub_z = ((r_hub_primary - r_hub_primary.mean()) / (r_hub_primary.std() + 1e-6)).astype(np.float32)
    max_L = 128

    for fi, f_users in enumerate(folds):
        torch.manual_seed(seed + fi * 13)
        rng = np.random.default_rng(seed + fi * 13)
        val_set = set(f_users)
        tr_users = [u for u in range(U) if u not in val_set]
        excl_a = fold_excluded_artists[fi] if fold_excluded_artists is not None else set()
        if excl_a:
            allow_idx = np.where(np.array([int(a) not in excl_a for a in track_artist_id], dtype=bool))[0]
        else:
            allow_idx = np.arange(N, dtype=np.int64)

        views_np = views_per_fold[fi]
        v_stds = [float((vw[: min(512, N)] @ vw[: min(512, N)].T).std()) for vw in views_np]
        V_t = [torch.from_numpy(np.asarray(vw, dtype=np.float32)) for vw in views_np]

        episodes = []
        for u in tr_users:
            idxs, w, rec = user_events_pack[u]
            if excl_a:
                keep = np.array([int(track_artist_id[i]) not in excl_a for i in idxs], dtype=bool)
                idxs, w, rec = idxs[keep], w[keep], rec[keep]
            if len(idxs) < 8:
                continue
            arts = np.unique(track_artist_id[idxs])
            for ep_i in range(2):
                if ep_i == 0 and len(arts) >= 5:
                    n_h = max(2, int(round(len(arts) * 0.20)))
                    h_arts = set(int(a) for a in rng.choice(arts, size=n_h, replace=False))
                    is_tgt = np.array([int(track_artist_id[i]) in h_arts for i in idxs], dtype=bool)
                else:
                    n_h = max(2, int(round(len(idxs) * 0.20)))
                    t_pos = set(int(p) for p in rng.choice(len(idxs), size=n_h, replace=False))
                    is_tgt = np.array([p in t_pos for p in range(len(idxs))], dtype=bool)
                if is_tgt.all() or (~is_tgt).all():
                    continue
                ctx_i, ctx_w, ctx_r = idxs[~is_tgt], w[~is_tgt], rec[~is_tgt]
                p_idx, h_f, lw, q_st, sim_hq, a_oh, q_pad = _pack_user_history_for_transformer(
                    ctx_i, ctx_w, ctx_r, views_np[0], r_hub_z, track_artist_id, K=n_queries, max_L=max_L
                )
                episodes.append((p_idx, h_f, lw, q_st, sim_hq, a_oh, q_pad, idxs[is_tgt], idxs))

        if not episodes:
            continue

        model = CrossUserSetToQueryTransformer(v_stds, n_queries=n_queries, d_model=64, n_heads=4)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
        model.train()
        for _ in range(steps):
            sel = rng.choice(len(episodes), size=min(batch_users, len(episodes)), replace=False)
            B = len(sel)
            max_len_b = max(len(episodes[s][0]) for s in sel)
            h_idx_pad = torch.zeros((B, max_len_b), dtype=torch.long)
            h_f_pad = torch.zeros((B, max_len_b, n_queries + 7), dtype=torch.float32)
            lw_pad = torch.zeros((B, max_len_b), dtype=torch.float32)
            sim_hq_pad = torch.full((B, n_queries, max_len_b), -1.0, dtype=torch.float32)
            a_oh_pad = torch.zeros((B, n_queries, max_len_b), dtype=torch.float32)
            q_st_pad = torch.zeros((B, n_queries, 5), dtype=torch.float32)
            pad_mask = torch.ones((B, max_len_b), dtype=torch.bool)
            q_pad_mask = torch.ones((B, n_queries), dtype=torch.bool)

            batch_tgts = [
                episodes[s][7] if len(episodes[s][7]) <= 20 else rng.choice(episodes[s][7], 20, replace=False)
                for s in sel
            ]
            inbatch_pool = np.unique(np.concatenate(batch_tgts))
            M_cand = min(384, max(64, len(allow_idx)))
            cand_idx = np.zeros((B, M_cand), dtype=np.int64)
            n_pos_list = []

            for b, s in enumerate(sel):
                p_idx, h_f, lw, q_st, sim_hq, a_oh, q_pad, _, all_u_idx = episodes[s]
                L = len(p_idx)
                h_idx_pad[b, :L] = torch.from_numpy(p_idx)
                h_f_pad[b, :L] = torch.from_numpy(h_f)
                lw_pad[b, :L] = torch.from_numpy(lw)
                sim_hq_pad[b, :, :L] = torch.from_numpy(sim_hq)
                a_oh_pad[b, :, :L] = torch.from_numpy(a_oh)
                q_st_pad[b] = torch.from_numpy(q_st)
                pad_mask[b, :L] = False
                q_pad_mask[b] = torch.from_numpy(q_pad)

                tgts = batch_tgts[b]
                n_pos = min(len(tgts), M_cand - 8)
                tgts = tgts[:n_pos]
                n_neg = M_cand - n_pos
                ib_neg = inbatch_pool[~np.isin(inbatch_pool, all_u_idx)]
                n_ib = min(n_neg // 2, len(ib_neg))
                s_ib = rng.choice(ib_neg, size=n_ib, replace=False) if n_ib > 0 else np.zeros(0, dtype=np.int64)
                u_pool = rng.choice(allow_idx, size=min(n_neg * 2, len(allow_idx)), replace=False)
                u_pool = u_pool[~np.isin(u_pool, all_u_idx)][: (n_neg - n_ib)]
                negs = np.concatenate([s_ib, u_pool])
                if len(negs) == 0:
                    negs = rng.choice(allow_idx, size=n_neg, replace=True)
                elif len(negs) < n_neg:
                    negs = np.pad(negs, (0, n_neg - len(negs)), mode="wrap")
                cand_idx[b, :n_pos] = tgts
                cand_idx[b, n_pos:] = negs[:n_neg]
                n_pos_list.append(n_pos)

            c_t = torch.from_numpy(cand_idx)
            q_v, q_b, g_v = model.forward_user(
                h_f_pad, lw_pad, q_st_pad, sim_hq_pad, a_oh_pad, pad_mask, q_pad_mask,
                [vt[h_idx_pad] for vt in V_t],
            )
            logits = model.score_candidates(q_v, q_b, g_v, [vt[c_t] for vt in V_t])
            losses = []
            for b, np_b in enumerate(n_pos_list):
                neg_lse = torch.logsumexp(logits[b, np_b:], dim=0)
                losses.append(F.softplus(neg_lse - logits[b, :np_b]).mean())
            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            for ui in f_users:
                idxs, w, rec = user_events_pack[ui]
                if len(idxs) == 0:
                    continue
                p_idx, h_f, lw, q_st, sim_hq, a_oh, q_pad = _pack_user_history_for_transformer(
                    idxs, w, rec, views_np[0], r_hub_z, track_artist_id, K=n_queries, max_L=max_L
                )
                L = len(p_idx)
                hi_t = torch.from_numpy(p_idx).unsqueeze(0)
                q_v, q_b, g_v = model.forward_user(
                    torch.from_numpy(h_f).unsqueeze(0),
                    torch.from_numpy(lw).unsqueeze(0),
                    torch.from_numpy(q_st).unsqueeze(0),
                    torch.from_numpy(sim_hq).unsqueeze(0),
                    torch.from_numpy(a_oh).unsqueeze(0),
                    torch.zeros((1, L), dtype=torch.bool),
                    torch.from_numpy(q_pad).unsqueeze(0),
                    [vt[hi_t] for vt in V_t],
                )
                out[ui] = model.score_candidates(q_v, q_b, g_v, V_t)[0].numpy()
    return out
