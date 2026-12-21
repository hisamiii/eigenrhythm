"""Head-to-head competitors and Step-3 generalizable upgrades for the Phase 6 benchmark.

Includes:
  - Popularity baseline
  - EASE^R (Steck WWW 2019, closed-form Gram inversion with L2 tuning)
  - SASRec (PyTorch causal self-attentive sequential ID recommender)
  - Frozen OMAR-RQ kNN / mean-cosine
  - Frozen MuQ-MuLan kNN / mean-cosine
  - Global SigLIP CF-to-audio projector + ACARec artist-catalog pooling (strictly leak-free)
  - eigenrhythm Phase 5 (Energy-Gated Signed MaxSim) + Step-3 ablations:
      +dynamicity, +cf_distill, +artist_cap_cal, and combined p6_full
  - Multi-facet calibrated MMR reranker & exp_centroid session steering
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.signed_maxsim import SignedMaxSimMember
from eigenrhythm.model.taste_projector import GlobalTasteProjector
from eigenrhythm.model.whitening import fit_whiten_matrix

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. EASE^R (Steck WWW 2019, arXiv:1905.03375)
# ---------------------------------------------------------------------------


class EASERModel:
    """Embarrassingly Shallow Autoencoder for Sparse Data (closed-form Gram inversion)."""

    def __init__(self, l2_reg: float = 300.0):
        self.l2_reg = float(l2_reg)
        self.B: np.ndarray | None = None

    def fit(self, X: np.ndarray, l2_reg: float | None = None) -> "EASERModel":
        """Fit closed-form item-item weight matrix B on (U, N) float32 interaction matrix X."""
        if l2_reg is not None:
            self.l2_reg = float(l2_reg)
        Xf = np.asarray(X, dtype=np.float32)
        N = Xf.shape[1]
        G = Xf.T @ Xf  # (N, N)
        diag_idx = np.arange(N)
        G[diag_idx, diag_idx] += np.float32(self.l2_reg)
        # PyTorch Cholesky/inverse uses multi-threaded BLAS/LAPACK cleanly on CPU
        Gt = torch.from_numpy(G)
        try:
            L = torch.linalg.cholesky(Gt)
            P = torch.cholesky_inverse(L).numpy()
        except RuntimeError:
            P = torch.linalg.inv(Gt).numpy()
        diag_p = np.maximum(np.diag(P), 1e-8)
        B = -P / diag_p[None, :]
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        return self

    def predict_all(self, X_query: np.ndarray) -> np.ndarray:
        assert self.B is not None, "EASERModel must be fit first"
        return np.asarray(X_query, dtype=np.float32) @ self.B

    def predict_user(self, x_u: np.ndarray) -> np.ndarray:
        assert self.B is not None, "EASERModel must be fit first"
        return np.asarray(x_u, dtype=np.float32) @ self.B


def tune_easer_l2(
    X_train: np.ndarray,
    val_targets: list[set[int]],
    train_seen: list[set[int]],
    grid: tuple[float, ...] = (50.0, 150.0, 300.0, 600.0, 1200.0),
) -> tuple[float, dict[float, float]]:
    """Select EASE^R L2 regularization strictly on an internal pre-cutoff temporal validation split."""
    Xf = np.asarray(X_train, dtype=np.float32)
    N = Xf.shape[1]
    G_base = Xf.T @ Xf
    diag_idx = np.arange(N)
    results: dict[float, float] = {}
    best_lam = grid[0]
    best_ndcg = -1.0

    for lam in grid:
        G = G_base.copy()
        G[diag_idx, diag_idx] += np.float32(lam)
        Gt = torch.from_numpy(G)
        try:
            L = torch.linalg.cholesky(Gt)
            P = torch.cholesky_inverse(L).numpy()
        except RuntimeError:
            P = torch.linalg.inv(Gt).numpy()
        diag_p = np.maximum(np.diag(P), 1e-8)
        B = -P / diag_p[None, :]
        np.fill_diagonal(B, 0.0)
        scores = Xf @ B.astype(np.float32)

        ndcgs = []
        for u, tgt in enumerate(val_targets):
            if not tgt:
                continue
            sc = scores[u].copy()
            for s in train_seen[u]:
                sc[s] = -1e9
            k = min(20, len(sc))
            if k >= len(sc):
                top20 = np.argsort(sc)[::-1]
            else:
                top20 = np.argpartition(sc, -k)[-k:]
                top20 = top20[np.argsort(sc[top20])[::-1]]
            dcg = sum(1.0 / math.log2(r + 2.0) for r, idx in enumerate(top20) if int(idx) in tgt)
            idcg = sum(1.0 / math.log2(r + 2.0) for r in range(min(20, len(tgt))))
            ndcgs.append(dcg / max(idcg, 1e-8))
        mean_n = float(np.mean(ndcgs)) if ndcgs else 0.0
        results[lam] = round(mean_n, 5)
        if mean_n > best_ndcg:
            best_ndcg = mean_n
            best_lam = lam
    return best_lam, results


# ---------------------------------------------------------------------------
# 2. SASRec (Kang & McAuley ICDM 2018)
# ---------------------------------------------------------------------------


class SASRecNet(nn.Module):
    """Causal self-attentive sequential recommender over catalog item IDs (0 = padding)."""

    def __init__(
        self,
        n_items: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 50,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_items = n_items
        self.d_model = d_model
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def encode(self, seq_1idx: torch.Tensor) -> torch.Tensor:
        """seq_1idx: (B, L) int64 with 0=pad, 1..N=items -> hidden (B, L, D)."""
        B, L = seq_1idx.shape
        pos = torch.arange(L, device=seq_1idx.device).unsqueeze(0)
        x = self.emb_drop(self.item_emb(seq_1idx) + self.pos_emb(pos))
        causal = torch.triu(torch.ones((L, L), dtype=torch.bool, device=seq_1idx.device), diagonal=1)
        pad_mask = seq_1idx == 0
        # Audit #6 P0-11: unmask position 0 (not -1) for all-pad rows so causal query 0 can attend
        # to key 0 instead of masking all keys and producing 100% NaN from softmax(-inf).
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        h = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)
        return self.out_norm(h)

    @torch.no_grad()
    def score_prefixes(self, prefixes: list[list[int]], batch_size: int = 256, device: str = "cpu") -> np.ndarray:
        """Score all N items (0-indexed) given 0-indexed prefix lists -> (len(prefixes), N) float32."""
        self.eval()
        M = len(prefixes)
        out = np.zeros((M, self.n_items), dtype=np.float32)
        W = self.item_emb.weight[1:].to(device)  # (N, D)
        for i0 in range(0, M, batch_size):
            batch_p = prefixes[i0 : i0 + batch_size]
            B = len(batch_p)
            seq = torch.zeros((B, self.max_len), dtype=torch.long, device=device)
            lengths = torch.zeros(B, dtype=torch.long, device=device)
            for b, p in enumerate(batch_p):
                if not p:
                    continue
                tail = p[-self.max_len :]
                L = len(tail)
                seq[b, :L] = torch.tensor([x + 1 for x in tail], dtype=torch.long, device=device)
                lengths[b] = L - 1
            h = self.encode(seq)
            last_h = h[torch.arange(B, device=device), lengths]
            logits = last_h @ W.T
            out[i0 : i0 + B] = logits.cpu().numpy()
        return out


def train_sasrec(
    user_sequences: list[list[int]],
    n_items: int,
    *,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    max_len: int = 50,
    dropout: float = 0.25,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    stride: int = 16,
    device: str = "cpu",
    seed: int = 7,
) -> SASRecNet:
    """Train SASRec with full-catalog cross-entropy strictly on pre-cutoff training sequences."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Build sliding training windows (0-indexed items -> 1-indexed inside model)
    windows: list[list[int]] = []
    for seq in user_sequences:
        if len(seq) < 3:
            continue
        # Compress immediate consecutive self-repeats slightly only if extreme (>3 in a row)
        clean: list[int] = []
        for x in seq:
            if len(clean) >= 2 and clean[-1] == x and clean[-2] == x:
                continue
            clean.append(x)
        if len(clean) < 3:
            continue
        if len(clean) <= max_len + 1:
            windows.append(clean)
        else:
            for start in range(0, len(clean) - max_len, stride):
                windows.append(clean[start : start + max_len + 1])
            windows.append(clean[-(max_len + 1) :])

    model = SASRecNet(
        n_items=n_items,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_len=max_len,
        dropout=dropout,
    ).to(device)
    if not windows:
        return model

    # Pack windows into padded (M, max_len) input & target arrays
    M = len(windows)
    inp_arr = np.zeros((M, max_len), dtype=np.int64)
    tgt_arr = np.full((M, max_len), -100, dtype=np.int64)
    for idx, w in enumerate(windows):
        x = w[:-1][-max_len:]
        y = w[1:][-max_len:]
        L = len(x)
        inp_arr[idx, :L] = np.array(x, dtype=np.int64) + 1
        # Supervise the last 12 positions per window for fast full-catalog CE
        sup_start = max(0, L - 12)
        tgt_arr[idx, sup_start:L] = np.array(y[sup_start:L], dtype=np.int64)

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
            yb = torch.from_numpy(tgt_arr[bi]).to(device)
            h = model.encode(xb)  # (B, L, D)
            valid = yb != -100
            if not valid.any():
                continue
            hv = h[valid]         # (K, D)
            yv = yb[valid]        # (K,)
            logits = hv @ model.item_emb.weight[1:].T
            loss = F.cross_entropy(logits, yv)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
            n_b += 1
        if ep in (0, epochs // 2, epochs - 1):
            log.info("SASRec epoch %d/%d loss=%.4f (windows=%d)", ep + 1, epochs, tot_loss / max(n_b, 1), M)
    model.eval()
    return model.cpu()


# ---------------------------------------------------------------------------
# 3. Frozen Audio kNN / Mean-Cosine (OMAR-RQ, MuQ-MuLan)
# ---------------------------------------------------------------------------


def score_frozen_knn(
    item_emb: np.ndarray,
    train_weights: dict[int, float],
    *,
    k: int = 15,
    centroid_weight: float = 0.45,
) -> np.ndarray:
    """Zero-training frozen audio scorer combining weighted mean-cosine + top-k local kNN cosine."""
    N = item_emb.shape[0]
    if not train_weights:
        return np.zeros(N, dtype=np.float32)
    idxs = np.array(list(train_weights.keys()), dtype=np.int64)
    w = np.array([train_weights[int(i)] for i in idxs], dtype=np.float32)
    w = w / (w.sum() + 1e-8)

    U_mat = item_emb[idxs]  # (M, D), L2-normalized
    sim = item_emb @ U_mat.T  # (N, M)

    # 1. Weighted mean-cosine (exact cosine to weighted user centroid)
    centroid = (U_mat * w[:, None]).sum(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
    s_mean = item_emb @ centroid

    # 2. Local top-k cosine similarity (captures multi-facet taste)
    kk = min(k, len(idxs))
    if kk >= len(idxs):
        s_knn = sim @ w
    else:
        part = np.argpartition(sim, -kk, axis=1)[:, -kk:]
        top_s = np.take_along_axis(sim, part, axis=1)
        top_w = w[part]
        top_w = top_w / (top_w.sum(axis=1, keepdims=True) + 1e-8)
        s_knn = (top_s * top_w).sum(axis=1)

    return (centroid_weight * s_mean + (1.0 - centroid_weight) * s_knn).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Global SigLIP CF-to-Audio Projector + ACARec (strictly leak-free)
# ---------------------------------------------------------------------------


def build_cooccurrence_pairs(
    X_train: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    min_cooccur: int = 2,
    max_pairs: int = 60000,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract cross-artist positive co-listening pairs strictly from the training matrix `X_train`.

    Returns:
        pairs: (M, 2) int64 catalog indices (strictly different artists)
        weights: (M,) float32 PMI-scaled edge weights
    """
    Xb = (X_train > 0).astype(np.float32)
    U, N = Xb.shape
    item_deg = Xb.sum(axis=0)  # (N,)
    # Co-occurrence matrix C = Xb^T @ Xb
    C = Xb.T @ Xb
    np.fill_diagonal(C, 0.0)
    # Upper triangle edges with C >= min_cooccur
    ii, jj = np.where(np.triu(C, k=1) >= min_cooccur)
    if len(ii) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float32)

    # Strictly cross-artist edges so projector learns taste geometry, not artist identity
    cross = track_artist_id[ii] != track_artist_id[jj]
    ii, jj = ii[cross], jj[cross]
    if len(ii) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float32)

    co = C[ii, jj]
    pmi = np.log((co * max(U, 1)) / (np.maximum(item_deg[ii], 1.0) * np.maximum(item_deg[jj], 1.0)) + 1e-6)
    w = np.maximum(pmi, 0.1) * np.log1p(co)

    if len(ii) > max_pairs:
        rng = np.random.default_rng(seed)
        top_keep = np.argpartition(w, -max_pairs)[-max_pairs:]
        rng.shuffle(top_keep)
        ii, jj, w = ii[top_keep], jj[top_keep], w[top_keep]

    pairs = np.stack([ii, jj], axis=1).astype(np.int64)
    return pairs, w.astype(np.float32)


def train_bench_cf_projector(
    omar: np.ndarray,
    mulan: np.ndarray,
    omar_stems: np.ndarray,
    stem_active: np.ndarray,
    dynamics: np.ndarray,
    pairs: np.ndarray,
    weights: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    proj_dim: int = 256,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    device: str = "cpu",
    seed: int = 7,
) -> tuple[GlobalTasteProjector, np.ndarray]:
    """Train GlobalTasteProjector (SigLIP + cross-artist InfoNCE) strictly on training CF pairs.

    Returns (model, all_cf_emb (N, proj_dim) float32).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = omar.shape[0]
    model = GlobalTasteProjector(
        omar_dim=omar.shape[-1],
        n_groups=omar.shape[2],
        mulan_dim=mulan.shape[-1],
        n_stems=omar_stems.shape[2],
        dynamics_dim=dynamics.shape[-1],
        proj_dim=proj_dim,
        hidden_dim=384,
        dropout=0.25,
        use_stems=True,
    ).to(device)

    # Fit standardization buffers on a subsample of catalog audio (unsupervised)
    sub = rng.choice(N, size=min(N, 2048), replace=False)
    om_s = torch.from_numpy(np.asarray(omar[sub], dtype=np.float32))
    mu_s = torch.from_numpy(np.asarray(mulan[sub], dtype=np.float32))
    st_s = torch.from_numpy(np.asarray(omar_stems[sub], dtype=np.float32))
    dn_s = torch.from_numpy(np.asarray(dynamics[sub], dtype=np.float32))
    with torch.no_grad():
        model.om_mu.copy_(om_s.mean(dim=(0, 1), keepdim=True))
        model.om_sd.copy_(om_s.std(dim=(0, 1), keepdim=True) + 1e-6)
        model.mu_mu.copy_(mu_s.mean(dim=(0, 1), keepdim=True))
        model.mu_sd.copy_(mu_s.std(dim=(0, 1), keepdim=True) + 1e-6)
        model.st_mu.copy_(st_s.mean(dim=(0, 1), keepdim=True))
        model.st_sd.copy_(st_s.std(dim=(0, 1), keepdim=True) + 1e-6)
        model.dyn_mu.copy_(dn_s.mean(dim=(0, 1), keepdim=True))
        model.dyn_sd.copy_(dn_s.std(dim=(0, 1), keepdim=True) + 1e-6)

    if len(pairs) < 64:
        log.warning("too few CF pairs (%d) for projector", len(pairs))
        return model.cpu(), np.zeros((N, proj_dim), dtype=np.float32)

    p_prob = weights / (weights.sum() + 1e-8)
    steps_per_ep = min(80, max(20, len(pairs) // batch_size))
    total_steps = epochs * steps_per_ep
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.15)

    if str(device).startswith("cuda"):
        om_all_t = torch.from_numpy(np.array(omar, dtype=np.float16)).to(device)
        mu_all_t = torch.from_numpy(np.array(mulan, dtype=np.float16)).to(device)
        st_all_t = torch.from_numpy(np.array(omar_stems, dtype=np.float16)).to(device)
        ac_all_t = torch.from_numpy(np.array(stem_active, dtype=bool)).to(device)
        dn_all_t = torch.from_numpy(np.array(dynamics, dtype=np.float16)).to(device)

        def _enc(idx_np: np.ndarray) -> torch.Tensor:
            it = torch.from_numpy(np.asarray(idx_np, dtype=np.int64)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return model(
                    om_all_t[it].float(),
                    mu_all_t[it].float(),
                    st_all_t[it].float(),
                    ac_all_t[it],
                    dn_all_t[it].float(),
                ).float()
    else:
        def _enc(idx_np: np.ndarray) -> torch.Tensor:
            return model(
                torch.from_numpy(np.asarray(omar[idx_np], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(mulan[idx_np], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(omar_stems[idx_np], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(stem_active[idx_np], dtype=bool)).to(device),
                torch.from_numpy(np.asarray(dynamics[idx_np], dtype=np.float32)).to(device),
            )

    model.train()
    for step in range(total_steps):
        sel = rng.choice(len(pairs), size=batch_size, p=p_prob, replace=len(pairs) < batch_size)
        ia = pairs[sel, 0]
        ib = pairs[sel, 1]
        za = _enc(ia)
        zb = _enc(ib)
        scale = model.logit_scale.exp().clamp(1.0, 40.0)
        sim = (za @ zb.T) * scale

        # Mask off-diagonal same-item / same-artist false negatives
        a_id = torch.from_numpy(track_artist_id[ia]).to(device)
        b_id = torch.from_numpy(track_artist_id[ib]).to(device)
        i_t = torch.from_numpy(ia).to(device)
        j_t = torch.from_numpy(ib).to(device)
        same_art = (
            (a_id[:, None] == b_id[None, :])
            | (i_t[:, None] == j_t[None, :])
            | (i_t[:, None] == i_t[None, :])
            | (j_t[:, None] == j_t[None, :])
        )
        same_art.fill_diagonal_(False)

        # SigLIP pairwise loss (normalized by B, not B^2) + cross-artist symmetric InfoNCE
        B = za.shape[0]
        labels = 2.0 * torch.eye(B, device=device) - 1.0
        sig_logits = sim + model.logit_bias
        sig_mat = F.softplus(-labels * sig_logits)
        sig_mat = sig_mat.masked_fill(same_art, 0.0)
        loss_sig = sig_mat.sum() / float(max(B, 1))

        inf_logits = sim.masked_fill(same_art, -1e9)
        tgt = torch.arange(B, device=device)
        loss_nce = 0.5 * (F.cross_entropy(inf_logits, tgt) + F.cross_entropy(inf_logits.T, tgt))

        loss = 0.5 * loss_sig + 0.5 * loss_nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (0, total_steps // 2, total_steps - 1):
            log.info("SigLIP CF projector step %d/%d loss=%.4f", step + 1, total_steps, float(loss.item()))

    # Project full catalog from audio alone (zero CF edges at inference!)
    model.eval()
    all_cf = np.zeros((N, proj_dim), dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, N, 512):
            i1 = min(N, i0 + 512)
            idx_np = np.arange(i0, i1)
            all_cf[i0:i1] = _enc(idx_np).cpu().numpy()
    return model.cpu(), all_cf


def build_acarec_embeddings(
    cf_emb: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    exclude_artist_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool artist-level CF-audio centroids (ACARec), strictly masking any artist in `exclude_artist_ids`."""
    N, D = cf_emb.shape
    excl = exclude_artist_ids or set()
    by_art: dict[int, list[int]] = {}
    for i, aid in enumerate(track_artist_id):
        a = int(aid)
        if a in excl:
            continue
        by_art.setdefault(a, []).append(i)

    ac_emb = np.zeros((N, D), dtype=np.float32)
    ac_mask = np.zeros(N, dtype=bool)
    for aid, rows in by_art.items():
        if len(rows) < 2:
            # Need >= 2 tracks to compute leave-one-out artist catalog embedding without self-copy
            continue
        mat = cf_emb[rows]
        tot = mat.sum(axis=0)
        for j, r in enumerate(rows):
            loo = tot - mat[j]
            nrm = np.linalg.norm(loo)
            if nrm > 1e-6:
                ac_emb[r] = loo / nrm
                ac_mask[r] = True
    return ac_emb, ac_mask


# ---------------------------------------------------------------------------
# 5. eigenrhythm Phase 5 (Signed MaxSim) + Step-3 Upgrades
# ---------------------------------------------------------------------------


@dataclass
class BenchEigenConfig:
    name: str
    use_dynamicity: bool = False
    use_cf_distill: bool = False
    use_acarec: bool = False
    acarec_dropout: float = 0.50
    artist_cap: bool = False
    calibrated_rerank: bool = False
    n_members: int = 3
    epochs: int = 16
    batch_size: int = 128
    dim: int = 192
    prototypes: int = 14
    dropout: float = 0.45
    weight_decay: float = 0.22
    lr: float = 1.2e-3
    pu_bg_count: int = 384
    pu_safe_quantile: float = 0.40
    pu_neg_weight: float = 0.25
    seed: int = 7


def compute_user_item_weights(
    train_events: list[tuple[int, int]],
    track_artist_id: np.ndarray,
    *,
    artist_cap: bool = False,
    max_artist_share: float = 0.12,
) -> tuple[dict[int, float], dict[int, int], dict[int, float]]:
    """Compute per-track graded intensity (playcount + ACT-R recency) from strictly pre-cutoff events.

    When `artist_cap=True`, caps any single artist's total weight share so one obsessive artist
    cannot drown out a listener's other taste facets!
    """
    if not train_events:
        return {}, {}, {}
    t_now = max(ts for ts, _ in train_events) + 60.0
    by_item_ts: dict[int, list[int]] = {}
    for ts, idx in train_events:
        by_item_ts.setdefault(int(idx), []).append(int(ts))

    raw_intensity: dict[int, float] = {}
    play_counts: dict[int, int] = {}
    actr_vals: dict[int, float] = {}
    for idx, tlist in by_item_ts.items():
        c = len(tlist)
        play_counts[idx] = c
        # ACT-R base-level activation B_i = log(sum dt^-0.5)
        dts = np.maximum(t_now - np.array(tlist, dtype=np.float64), 60.0) / 3600.0
        actr = float(np.log(np.sum(dts ** -0.5) + 1e-8))
        actr_vals[idx] = actr
        # Graded intensity: log1p(plays) boosted gently by recency
        rec_boost = 0.25 * (1.0 / (1.0 + math.exp(-0.5 * (actr + 2.0))))
        raw_intensity[idx] = float(math.log1p(c) + rec_boost)

    if not artist_cap:
        return raw_intensity, play_counts, actr_vals

    # Cap per-artist total weight share + mild sublinear damping per repeated track by same artist
    art_totals: dict[int, float] = {}
    art_n_tracks: dict[int, int] = {}
    for idx, val in raw_intensity.items():
        a = int(track_artist_id[idx])
        art_totals[a] = art_totals.get(a, 0.0) + val
        art_n_tracks[a] = art_n_tracks.get(a, 0) + 1

    total_w = sum(art_totals.values()) + 1e-8
    cap_val = max_artist_share * total_w
    capped: dict[int, float] = {}
    for idx, val in raw_intensity.items():
        a = int(track_artist_id[idx])
        scale = min(1.0, cap_val / max(art_totals[a], 1e-8))
        # Also apply mild 1 / (n_tracks ** 0.25) balance across tracks of mega-represented artists
        scale *= 1.0 / (max(art_n_tracks[a], 1) ** 0.20)
        capped[idx] = float(max(0.15, val * scale))
    return capped, play_counts, actr_vals


def fit_user_frozen_anchor(
    anchor_vecs: np.ndarray,
    train_weights: dict[int, float],
    *,
    k_protos: int = 8,
    proto_weight: float = 0.25,
    proto_tau: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit multi-prototype spherical k-means++ frozen anchor strictly on user's train items.

    Returns:
        z_all: (N,) float32 z-scored frozen anchor scores across full catalog
        fam_all: (N,) float32 z-scored max prototype cosine familiarity
        protos: (K, D) float32 prototype vectors
    """
    N, D = anchor_vecs.shape
    if not train_weights:
        return np.zeros(N, dtype=np.float32), np.zeros(N, dtype=np.float32), np.zeros((1, D), dtype=np.float32)

    idxs = np.array(list(train_weights.keys()), dtype=np.int64)
    w = np.array([train_weights[int(i)] for i in idxs], dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    X = anchor_vecs[idxs].astype(np.float64)

    centroid = (X * w[:, None]).sum(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-8

    K = max(1, min(k_protos, len(X)))
    centers = [X[int(np.argmax(w))]]
    for _ in range(1, K):
        sims = np.max(X @ np.stack(centers).T, axis=1)
        dist = np.maximum(1.0 - sims, 1e-6) * w
        centers.append(X[int(np.argmax(dist))])
    C = np.stack(centers)
    for _ in range(10):
        assign = np.argmax(X @ C.T, axis=1)
        new_c = []
        for k in range(K):
            m = assign == k
            if m.any():
                ck = (X[m] * w[m, None]).sum(axis=0)
                new_c.append(ck / (np.linalg.norm(ck) + 1e-8))
            else:
                new_c.append(C[k])
        C = np.stack(new_c)

    cent_f = centroid.astype(np.float32)
    C_f = C.astype(np.float32)
    sg = anchor_vecs @ cent_f
    sp_all = anchor_vecs @ C_f.T  # (N, K)
    fam = sp_all.max(axis=1)
    # Numerically stable logsumexp
    m_sp = sp_all.max(axis=1, keepdims=True)
    lse = m_sp[:, 0] + proto_tau * (
        np.log(np.exp((sp_all - m_sp) / proto_tau).sum(axis=1) + 1e-12) - math.log(K)
    )
    raw = (1.0 - proto_weight) * sg + proto_weight * lse

    # Standardize strictly using catalog-neutral or training-item statistics
    z_all = (raw - raw.mean()) / (raw.std() + 1e-6)
    z_fam = (fam - fam.mean()) / (fam.std() + 1e-6)
    return z_all.astype(np.float32), z_fam.astype(np.float32), C_f


class PrecomputedCatalogTensors:
    """Unsupervised catalog-standardized tensors shared across all users for fast training & scoring.

    Standardizing audio tensors over the unlabeled catalog uses ZERO user labels and zero interaction
    data, avoiding redundant per-user normalization of 9,000x18x3x1024 arrays.
    """

    def __init__(
        self,
        omar_temporal: np.ndarray,
        mulan: np.ndarray,
        omar_stems: np.ndarray,
        stem_active: np.ndarray,
        dynamics: np.ndarray,
        dynamicity: np.ndarray,
        cf_emb: np.ndarray | None = None,
        ac_emb: np.ndarray | None = None,
        ac_mask: np.ndarray | None = None,
        seed: int = 7,
    ):
        N = omar_temporal.shape[0]
        self.N = N
        rng = np.random.default_rng(seed)
        sub = rng.choice(N, size=min(N, 2048), replace=False)

        # Compute unsupervised standardization statistics on catalog audio
        om_sub = np.asarray(omar_temporal[sub], dtype=np.float32).mean(axis=2)  # (sub, S, G, C)
        self.om_mu = om_sub.mean(axis=(0, 1), keepdims=True).astype(np.float32)  # (1, 1, G, C)
        self.om_sd = (om_sub.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

        mu_sub = np.asarray(mulan[sub], dtype=np.float32)
        self.mu_mu = mu_sub.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        self.mu_sd = (mu_sub.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

        st_sub = np.asarray(omar_stems[sub], dtype=np.float32)
        self.st_mu = st_sub.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        self.st_sd = (st_sub.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

        dn_all = np.asarray(dynamics, dtype=np.float32)
        self.dn_mu = dn_all.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        self.dn_sd = (dn_all.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

        dy_all = np.asarray(dynamicity, dtype=np.float32)
        self.dy_mu = dy_all.mean(axis=0, keepdims=True).astype(np.float32)
        self.dy_sd = (dy_all.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)

        # Keep raw fp16 memmaps/arrays + small float32 arrays
        self.omar_temporal = omar_temporal
        self.mulan = mulan
        self.omar_stems = omar_stems
        self.stem_active = np.asarray(stem_active, dtype=bool)
        self.raw_dynamics = dn_all
        self.norm_dynamics = (dn_all - self.dn_mu) / self.dn_sd
        self.norm_dynamicity = np.clip((dy_all - self.dy_mu) / self.dy_sd, -4.0, 4.0).astype(np.float32)
        self.cf_emb = cf_emb.astype(np.float32) if cf_emb is not None else None
        self.ac_emb = ac_emb.astype(np.float32) if ac_emb is not None else None
        self.ac_mask = ac_mask.astype(bool) if ac_mask is not None else None

        # Precompute frozen anchor vectors (Phase 6c Bug #1 & #2 fix: PCA-whitened MuQ-MuLan primary
        # + down-weighted whitened OMAR-RQ, avoiding unwhitened MuLan cone and 96.7% loudness PC1!)
        om_pooled = np.asarray(omar_temporal, dtype=np.float32).mean(axis=(1, 2, 3))  # (N, 1024)
        mu_pooled = np.asarray(mulan, dtype=np.float32).mean(axis=1)  # (N, 512)
        if N >= 32:
            mu_p_n, _ = fit_whiten_matrix(mu_pooled, k=min(384, mu_pooled.shape[1]), lam=5e-4, seed=seed)
            om_p_n, _ = fit_whiten_matrix(om_pooled, k=min(256, om_pooled.shape[1]), lam=0.05, drop_pc1=True, seed=seed)
        else:
            om_p_n = (om_pooled - om_pooled.mean(axis=0, keepdims=True)) / (om_pooled.std(axis=0, keepdims=True) + 1e-6)
            om_p_n /= np.linalg.norm(om_p_n, axis=1, keepdims=True) + 1e-8
            mu_c = mu_pooled - mu_pooled.mean(axis=0, keepdims=True)
            mu_p_n = mu_c / (np.linalg.norm(mu_c, axis=1, keepdims=True) + 1e-8)

        self.omar_vec = om_p_n.astype(np.float32)
        self.mulan_vec = mu_p_n.astype(np.float32)
        a_only = np.concatenate([mu_p_n, 0.20 * om_p_n], axis=1)
        a_only /= np.linalg.norm(a_only, axis=1, keepdims=True) + 1e-8
        self.anchor_audio = a_only.astype(np.float32)

        if self.cf_emb is not None:
            cf_n = self.cf_emb / (np.linalg.norm(self.cf_emb, axis=1, keepdims=True) + 1e-8)
            a_cf = np.concatenate([mu_p_n, cf_n, 0.20 * om_p_n], axis=1)
            a_cf /= np.linalg.norm(a_cf, axis=1, keepdims=True) + 1e-8
            self.anchor_audio_cf = a_cf.astype(np.float32)
        else:
            self.anchor_audio_cf = self.anchor_audio

        # Torch buffers for fast batch slicing (supports CPU or VRAM-resident CUDA!)
        self.device = "cpu"
        self._om_mu_t = torch.from_numpy(self.om_mu).unsqueeze(2)  # (1, 1, 1, G, C)
        self._om_sd_t = torch.from_numpy(self.om_sd).unsqueeze(2)
        self._mu_mu_t = torch.from_numpy(self.mu_mu)
        self._mu_sd_t = torch.from_numpy(self.mu_sd)
        self._st_mu_t = torch.from_numpy(self.st_mu)
        self._st_sd_t = torch.from_numpy(self.st_sd)
        self._gpu_loaded = False

    def to_device(self, device: str) -> "PrecomputedCatalogTensors":
        """Move catalog fp16/fp32 tensors into GPU VRAM once (~2.0 GB) for zero-copy training & scoring."""
        dev = str(device)
        if dev == "cpu":
            return self
        self.device = dev
        self._om_mu_t = self._om_mu_t.to(dev)
        self._om_sd_t = self._om_sd_t.to(dev)
        self._mu_mu_t = self._mu_mu_t.to(dev)
        self._mu_sd_t = self._mu_sd_t.to(dev)
        self._st_mu_t = self._st_mu_t.to(dev)
        self._st_sd_t = self._st_sd_t.to(dev)
        self._ot_dev = torch.from_numpy(np.array(self.omar_temporal, dtype=np.float16)).to(dev)
        self._mu_dev = torch.from_numpy(np.array(self.mulan, dtype=np.float16)).to(dev)
        self._st_dev = torch.from_numpy(np.array(self.omar_stems, dtype=np.float16)).to(dev)
        self._act_dev = torch.from_numpy(np.array(self.stem_active, dtype=bool)).to(dev)
        self._dn_dev = torch.from_numpy(self.norm_dynamics).to(dev)
        self._rdn_dev = torch.from_numpy(self.raw_dynamics).to(dev)
        self._dy_dev = torch.from_numpy(self.norm_dynamicity).to(dev)
        self._cf_dev = torch.from_numpy(self.cf_emb).to(dev) if self.cf_emb is not None else None
        self._ac_dev = torch.from_numpy(self.ac_emb).to(dev) if self.ac_emb is not None else None
        self._acm_dev = torch.from_numpy(self.ac_mask).to(dev) if self.ac_mask is not None else None
        self._gpu_loaded = True
        return self

    def fetch_batch(
        self,
        idx: np.ndarray,
        *,
        use_cf: bool = False,
        use_acarec: bool = False,
        use_dynamicity: bool = False,
        mask_out_artists: set[int] | None = None,
        track_artist_id: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if self._gpu_loaded:
            idx_t = torch.from_numpy(np.asarray(idx, dtype=np.int64)).to(self.device)
            o = (self._ot_dev[idx_t].float() - self._om_mu_t) / self._om_sd_t
            m = (self._mu_dev[idx_t].float() - self._mu_mu_t) / self._mu_sd_t
            st = (self._st_dev[idx_t].float() - self._st_mu_t) / self._st_sd_t
            act = self._act_dev[idx_t]
            dn = self._dn_dev[idx_t]
            rdn = self._rdn_dev[idx_t]
            cf = self._cf_dev[idx_t] if (use_cf and self._cf_dev is not None) else None
            ac = None
            acm = None
            if use_acarec and self._ac_dev is not None and self._acm_dev is not None:
                ac = self._ac_dev[idx_t].clone()
                acm = self._acm_dev[idx_t].clone()
                if mask_out_artists and track_artist_id is not None:
                    a_b = track_artist_id[idx]
                    keep = torch.from_numpy(np.array([int(a) not in mask_out_artists for a in a_b], dtype=bool)).to(self.device)
                    acm = acm & keep
                    ac = ac * acm.unsqueeze(-1).float()
            dy = self._dy_dev[idx_t] if use_dynamicity else None
        else:
            o = (torch.from_numpy(np.asarray(self.omar_temporal[idx], dtype=np.float32)) - self._om_mu_t) / self._om_sd_t
            m = (torch.from_numpy(np.asarray(self.mulan[idx], dtype=np.float32)) - self._mu_mu_t) / self._mu_sd_t
            st = (torch.from_numpy(np.asarray(self.omar_stems[idx], dtype=np.float32)) - self._st_mu_t) / self._st_sd_t
            act = torch.from_numpy(self.stem_active[idx])
            dn = torch.from_numpy(self.norm_dynamics[idx])
            rdn = torch.from_numpy(self.raw_dynamics[idx])
            cf = torch.from_numpy(self.cf_emb[idx]) if (use_cf and self.cf_emb is not None) else None
            ac = None
            acm = None
            if use_acarec and self.ac_emb is not None and self.ac_mask is not None:
                ac_np = self.ac_emb[idx].copy()
                acm_np = self.ac_mask[idx].copy()
                if mask_out_artists and track_artist_id is not None:
                    a_b = track_artist_id[idx]
                    for k_i, a_val in enumerate(a_b):
                        if int(a_val) in mask_out_artists:
                            acm_np[k_i] = False
                            ac_np[k_i] = 0.0
                ac = torch.from_numpy(ac_np)
                acm = torch.from_numpy(acm_np)
            dy = torch.from_numpy(self.norm_dynamicity[idx]) if use_dynamicity else None
        return {
            "omar": o,
            "mulan": m,
            "omar_stems": st,
            "stem_active": act,
            "dynamics": dn,
            "raw_dynamics": rdn,
            "cf_emb": cf,
            "artist_cf_emb": ac,
            "artist_cf_mask": acm,
            "dynamicity": dy,
        }


@dataclass
class TrainedUserEigen:
    members: list[SignedMaxSimMember]
    z_anc: np.ndarray
    z_fam: np.ndarray
    valid: bool = True


def train_user_eigenrhythm_members(
    cat: PrecomputedCatalogTensors,
    train_events: list[tuple[int, int]],
    track_artist_id: np.ndarray,
    cfg: BenchEigenConfig,
    *,
    mask_acarec_artists: set[int] | None = None,
    user_seed_offset: int = 0,
    use_bf16: bool = True,
    device: str = "cpu",
) -> TrainedUserEigen:
    """Train a per-user Energy-Gated Signed MaxSim ensemble strictly on `train_events`.

    Uses unique-item all-pairs Bradley-Terry batching (64 positives + 64 PU-safe negatives ->
    up to 4,096 weighted pairwise comparisons per step with 128 forward passes) for 5x speedup
    with strictly richer gradient signal per epoch.
    """
    N = cat.N
    dev = str(device)
    dev_type = "cuda" if dev.startswith("cuda") else "cpu"
    weights_map, play_counts, _ = compute_user_item_weights(
        train_events, track_artist_id, artist_cap=cfg.artist_cap
    )
    if len(weights_map) < 5:
        return TrainedUserEigen([], np.zeros(N, dtype=np.float32), np.zeros(N, dtype=np.float32), valid=False)

    anchor_space = cat.anchor_audio_cf if (cfg.use_cf_distill and cat.cf_emb is not None) else cat.anchor_audio
    z_anc, z_fam, _ = fit_user_frozen_anchor(anchor_space, weights_map)

    pos_idxs = np.array(sorted(weights_map.keys()), dtype=np.int64)
    pos_y = np.array([weights_map[int(i)] for i in pos_idxs], dtype=np.float32)
    pos_plays = np.array([play_counts[int(i)] for i in pos_idxs], dtype=np.int64)
    seen_artists = {int(track_artist_id[i]) for i in pos_idxs}

    # Phase 6c Bug #5 fix: mixed uniform + in-genre hard-negative mining (replaces easy-only q<=0.40)
    is_unseen_art = np.array([int(a) not in seen_artists for a in track_artist_id], dtype=bool)
    cand_bg = np.where(is_unseen_art)[0]
    rng = np.random.default_rng(cfg.seed + user_seed_offset)
    if len(cand_bg) > 0:
        q_lo, q_hi = np.quantile(z_anc[cand_bg], [0.55, 0.97])
        hard_bg = cand_bg[(z_anc[cand_bg] >= q_lo) & (z_anc[cand_bg] <= q_hi)]
        if len(hard_bg) < 32:
            hard_bg = cand_bg
        n_bg = min(cfg.pu_bg_count, len(cand_bg))
        n_hard = min(n_bg // 2, len(hard_bg))
        pick_hard = rng.choice(hard_bg, size=n_hard, replace=False)
        rem_pool = cand_bg[~np.isin(cand_bg, pick_hard)]
        n_unif = min(n_bg - n_hard, len(rem_pool))
        pick_unif = rng.choice(rem_pool, size=n_unif, replace=False) if n_unif > 0 else np.zeros(0, dtype=np.int64)
        bg_idxs = np.concatenate([pick_hard, pick_unif]).astype(np.int64)
    else:
        bg_idxs = np.zeros(0, dtype=np.int64)

    train_idxs = np.concatenate([pos_idxs, bg_idxs])
    Y = np.concatenate([pos_y, np.zeros(len(bg_idxs), dtype=np.float32)])
    n_pos = len(pos_idxs)
    pu_neg_w = np.concatenate(
        [np.ones(n_pos, dtype=np.float32), np.full(len(bg_idxs), cfg.pu_neg_weight, dtype=np.float32)]
    )
    is_repeat = np.concatenate([(pos_plays >= 2).astype(np.float32), np.zeros(len(bg_idxs), dtype=np.float32)])
    is_played = np.concatenate([np.ones(n_pos, dtype=bool), np.zeros(len(bg_idxs), dtype=bool)])

    tr_b = cat.fetch_batch(
        train_idxs,
        use_cf=cfg.use_cf_distill,
        use_acarec=cfg.use_acarec,
        use_dynamicity=cfg.use_dynamicity,
        mask_out_artists=mask_acarec_artists,
        track_artist_id=track_artist_id,
    )
    if dev != "cpu":
        tr_b = {k: (v.to(dev) if v is not None else None) for k, v in tr_b.items()}

    cf_dim = int(cat.cf_emb.shape[1]) if (cfg.use_cf_distill and cat.cf_emb is not None) else 0
    ac_dim = int(cat.ac_emb.shape[1]) if (cfg.use_acarec and cat.ac_emb is not None) else 0
    dy_dim = int(cat.norm_dynamicity.shape[1]) if cfg.use_dynamicity else 0

    pos_p = (0.25 + pos_y) / (0.25 + pos_y).sum()
    Y_t = torch.from_numpy(Y).to(dev)
    pu_w_t = torch.from_numpy(pu_neg_w).to(dev)
    rep_t = torch.from_numpy(is_repeat).to(dev)
    ply_t = torch.from_numpy(is_played).to(dev)

    n_p_batch = min(96, n_pos)
    n_bg_batch = min(96, len(bg_idxs))
    steps_per_ep = 2
    total_steps = cfg.epochs * steps_per_ep

    members: list[SignedMaxSimMember] = []
    for m_i in range(cfg.n_members):
        m_seed = cfg.seed + user_seed_offset * 31 + m_i * 101
        torch.manual_seed(m_seed)
        mrng = np.random.default_rng(m_seed)
        model = SignedMaxSimMember(
            omar_dim=1024,
            n_groups=3,
            mulan_dim=512,
            dim=cfg.dim,
            prototypes=cfg.prototypes,
            n_artists=1,
            dropout=cfg.dropout,
            use_mulan=True,
            temporal_k=6,
            use_stems=True,
            n_stems=4,
            dynamics_dim=16,
            # Phase 6c Bug #5 fix: disable veto when user has zero explicit negative/skip labels
            use_veto=False,
            cf_dim=cf_dim,
            acarec_dim=ac_dim,
            use_ple_heads=True,
            dynamicity_dim=dy_dim,
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total_steps, pct_start=0.15)
        model.train()

        for _ in range(total_steps):
            p_sel = mrng.choice(n_pos, size=n_p_batch, replace=False, p=pos_p)
            if n_bg_batch > 0:
                bg_sel = n_pos + mrng.choice(len(bg_idxs), size=n_bg_batch, replace=False)
                bi = np.concatenate([p_sel, bg_sel])
            else:
                bi = p_sel
            bi_t = torch.from_numpy(bi).to(dev)

            if dev_type == "cuda" and use_bf16:
                o = tr_b["omar"][bi_t].bfloat16()
                o = o + 0.07 * torch.randn_like(o)
                m = tr_b["mulan"][bi_t].bfloat16()
                m = m + 0.07 * torch.randn_like(m)
                st = tr_b["omar_stems"][bi_t].bfloat16()
                st = st + 0.07 * torch.randn_like(st)
            else:
                o = tr_b["omar"][bi_t] + 0.07 * torch.randn_like(tr_b["omar"][bi_t])
                m = tr_b["mulan"][bi_t] + 0.07 * torch.randn_like(tr_b["mulan"][bi_t])
                st = tr_b["omar_stems"][bi_t] + 0.07 * torch.randn_like(tr_b["omar_stems"][bi_t])
            act = tr_b["stem_active"][bi_t]
            dn = tr_b["dynamics"][bi_t]
            rdn = tr_b["raw_dynamics"][bi_t]
            cf = tr_b["cf_emb"][bi_t] if tr_b["cf_emb"] is not None else None
            ac = tr_b["artist_cf_emb"][bi_t] if tr_b["artist_cf_emb"] is not None else None
            acm = tr_b["artist_cf_mask"][bi_t] if tr_b["artist_cf_mask"] is not None else None
            if ac is not None and cfg.acarec_dropout > 0.0:
                km = torch.rand(ac.shape[0], device=dev) >= cfg.acarec_dropout
                acm = (acm & km) if acm is not None else km
                ac = ac * acm.unsqueeze(-1).float()
            dy = tr_b["dynamicity"][bi_t] if tr_b["dynamicity"] is not None else None

            with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    o, m,
                    omar_stems=st, stem_active=act, dynamics=dn, raw_dynamics=rdn,
                    cf_emb=cf, artist_cf_emb=ac, artist_cf_mask=acm, dynamicity=dy,
                )
                sc = out["h_appeal"].float()
                yb = Y_t[bi_t]
                pw_b = pu_w_t[bi_t]

                diff = yb[:, None] - yb[None, :]
                valid_p = diff > 1e-4
                if not valid_p.any():
                    continue
                pair_w = (diff.clamp(0.1, 6.0) ** 1.05) * pw_b[None, :]
                pair_w = pair_w * valid_p.float()
                pair_w = pair_w / pair_w.sum().clamp(min=1e-8)
                loss = (pair_w * F.softplus(-(sc[:, None] - sc[None, :]))).sum()

                pm = ply_t[bi_t]
                if pm.sum() >= 4:
                    loss = loss + 0.30 * F.binary_cross_entropy_with_logits(out["h_sticky"][pm].float(), rep_t[bi_t][pm])

                if dy_dim > 0 and hasattr(model, "dyn_sweet_head"):
                    loss = loss + 0.05 * model.dyn_sweet_head.weight.pow(2).sum()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        members.append(model.cpu())

    return TrainedUserEigen(members=members, z_anc=z_anc, z_fam=z_fam, valid=True)


def score_users_streaming(
    cat: PrecomputedCatalogTensors,
    trained_users: list[TrainedUserEigen],
    track_artist_id: np.ndarray,
    cfg: BenchEigenConfig,
    *,
    mask_acarec_per_user: list[set[int] | None] | None = None,
    return_embs: bool = False,
    chunk_size: int = 512,
    workers: int = 8,
    use_bf16: bool = True,
    device: str = "cpu",
) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """Score ALL users over the full N-item catalog in a single streaming pass over audio tensors."""
    from concurrent.futures import ThreadPoolExecutor

    dev = str(device)
    dev_type = "cuda" if dev.startswith("cuda") else "cpu"
    U = len(trained_users)
    N = cat.N
    n_mem = cfg.n_members
    mem_scores = np.zeros((U, N, n_mem), dtype=np.float32)
    embs_out: list[np.ndarray | None] = [
        (np.zeros((N, cfg.dim), dtype=np.float32) if (return_embs and tu.valid) else None)
        for tu in trained_users
    ]
    valid_uids = [ui for ui, tu in enumerate(trained_users) if tu.valid]

    if dev_type == "cuda":
        # On GPU, move each user's tiny (~2 MB) ensemble to GPU and score all chunks fast in VRAM!
        eff_cs = max(chunk_size, 1024)
        with torch.no_grad():
            for ui in valid_uids:
                tu = trained_users[ui]
                excl = mask_acarec_per_user[ui] if mask_acarec_per_user is not None else None
                mems_g = [m.to(dev) for m in tu.members]
                for i0 in range(0, N, eff_cs):
                    i1 = min(N, i0 + eff_cs)
                    idx_np = np.arange(i0, i1)
                    b = cat.fetch_batch(
                        idx_np,
                        use_cf=cfg.use_cf_distill,
                        use_acarec=cfg.use_acarec,
                        use_dynamicity=cfg.use_dynamicity,
                        mask_out_artists=excl,
                        track_artist_id=track_artist_id,
                    )
                    if not cat._gpu_loaded:
                        b = {k: (v.to(dev) if v is not None else None) for k, v in b.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        for mi, mem in enumerate(mems_g):
                            out = mem(
                                b["omar"], b["mulan"],
                                omar_stems=b["omar_stems"], stem_active=b["stem_active"],
                                dynamics=b["dynamics"], raw_dynamics=b["raw_dynamics"],
                                cf_emb=b["cf_emb"], artist_cf_emb=b["artist_cf_emb"],
                                artist_cf_mask=b["artist_cf_mask"], dynamicity=b["dynamicity"],
                            )
                            mem_scores[ui, i0:i1, mi] = out["score"].float().cpu().numpy()
                            if embs_out[ui] is not None:
                                embs_out[ui][i0:i1] += out["emb"].float().cpu().numpy()
                for mem in mems_g:
                    mem.cpu()
    else:
        with torch.no_grad():
            for i0 in range(0, N, chunk_size):
                i1 = min(N, i0 + chunk_size)
                idx_np = np.arange(i0, i1)
                b = cat.fetch_batch(
                    idx_np,
                    use_cf=cfg.use_cf_distill,
                    use_acarec=cfg.use_acarec,
                    use_dynamicity=cfg.use_dynamicity,
                    mask_out_artists=None,
                    track_artist_id=track_artist_id,
                )
                chunk_arts = track_artist_id[idx_np]

                def _score_one_user(ui: int) -> None:
                    tu = trained_users[ui]
                    ac = b["artist_cf_emb"]
                    acm = b["artist_cf_mask"]
                    if ac is not None and acm is not None and mask_acarec_per_user is not None:
                        excl = mask_acarec_per_user[ui]
                        if excl:
                            keep = torch.from_numpy(np.array([int(a) not in excl for a in chunk_arts], dtype=bool))
                            acm = acm & keep
                            ac = ac * acm.unsqueeze(-1).float()
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                        for mi, mem in enumerate(tu.members):
                            out = mem(
                                b["omar"], b["mulan"],
                                omar_stems=b["omar_stems"], stem_active=b["stem_active"],
                                dynamics=b["dynamics"], raw_dynamics=b["raw_dynamics"],
                                cf_emb=b["cf_emb"], artist_cf_emb=ac, artist_cf_mask=acm,
                                dynamicity=b["dynamicity"],
                            )
                            mem_scores[ui, i0:i1, mi] = out["score"].float().numpy()
                            if embs_out[ui] is not None:
                                embs_out[ui][i0:i1] += out["emb"].float().numpy()

                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(_score_one_user, valid_uids))

    # Apply Phase 5 familiarity + ensemble-uncertainty gated residual anchor per user
    final_scores = np.zeros((U, N), dtype=np.float32)
    for ui in valid_uids:
        tu = trained_users[ui]
        ms = mem_scores[ui]  # (N, M)
        h_mu = ms.mean(axis=0, keepdims=True)
        h_sd = ms.std(axis=0, keepdims=True) + 1e-6
        z_head = (ms - h_mu) / h_sd
        unc = z_head.std(axis=1)
        z_unc = (unc - unc.mean()) / (unc.std() + 1e-6)
        logit = 0.10 + 0.90 * tu.z_fam - 0.90 * z_unc
        gate = 0.20 + 0.65 * (1.0 / (1.0 + np.exp(-np.clip(logit, -12.0, 12.0))))
        final_scores[ui] = (1.0 - gate) * tu.z_anc + gate * z_head.mean(axis=1)
        if embs_out[ui] is not None:
            embs_out[ui] /= np.linalg.norm(embs_out[ui], axis=1, keepdims=True) + 1e-8

    return final_scores, embs_out


def train_and_score_user_eigenrhythm(
    cat: PrecomputedCatalogTensors,
    train_events: list[tuple[int, int]],
    track_artist_id: np.ndarray,
    cfg: BenchEigenConfig,
    *,
    mask_acarec_artists: set[int] | None = None,
    return_emb: bool = False,
    user_seed_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convenience single-user train + score wrapper."""
    tu = train_user_eigenrhythm_members(
        cat, train_events, track_artist_id, cfg,
        mask_acarec_artists=mask_acarec_artists, user_seed_offset=user_seed_offset,
    )
    sc, embs = score_users_streaming(
        cat, [tu], track_artist_id, cfg,
        mask_acarec_per_user=[mask_acarec_artists], return_embs=return_emb, workers=1,
    )
    return sc[0], embs[0]


# ---------------------------------------------------------------------------
# 6. Multi-Facet Calibrated + MMR Reranker (+artist_cap_cal)
# ---------------------------------------------------------------------------


def rerank_calibrated_mmr(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    track_artist_id: np.ndarray,
    cluster_ids: np.ndarray,
    user_cluster_dist: np.ndarray,
    item_emb: np.ndarray,
    *,
    top_k: int = 50,
    pool_size: int = 200,
    lam_cal: float = 0.28,
    lam_mmr: float = 0.14,
    artist_repeat_pen: float = 0.35,
    max_per_artist_top20: int = 2,
) -> np.ndarray:
    """Greedy multi-facet calibrated + MMR reranking over the top `pool_size` candidates.

    Balances relevance (`scores`), Steck (RecSys 2018) taste-cluster calibration (`user_cluster_dist`),
    intra-list audio diversity (MMR), and soft per-artist saturation!
    Returns reranked top_k catalog indices.
    """
    if len(candidate_indices) == 0:
        return np.zeros(0, dtype=np.int64)
    c_sc = scores[candidate_indices]
    P = min(pool_size, len(candidate_indices))
    if P <= top_k:
        order = np.argsort(c_sc)[::-1]
        return candidate_indices[order]

    top_p_local = np.argpartition(c_sc, -P)[-P:]
    top_p_local = top_p_local[np.argsort(c_sc[top_p_local])[::-1]]
    pool = candidate_indices[top_p_local]
    p_sc = scores[pool].astype(np.float64)
    # Normalize relevance into [0, 1] inside the top pool for stable calibration trade-off
    p_sc_n = (p_sc - p_sc.min()) / (p_sc.max() - p_sc.min() + 1e-8)

    K_c = len(user_cluster_dist)
    p_emb = item_emb[pool]  # (P, D) L2-normalized
    sim_mat = p_emb @ p_emb.T  # (P, P)
    p_art = track_artist_id[pool]
    p_cl = cluster_ids[pool]

    chosen_local: list[int] = []
    chosen_mask = np.zeros(P, dtype=bool)
    art_counts: dict[int, int] = {}
    cl_counts = np.zeros(K_c, dtype=np.float64)
    max_sim_chosen = np.full(P, -1.0, dtype=np.float64)

    n_sel = min(top_k, P)
    for step in range(n_sel):
        best_j = -1
        best_val = -1e18
        for j in range(P):
            if chosen_mask[j]:
                continue
            rel = p_sc_n[j]
            # 1. Artist diversity / cap
            ac = art_counts.get(int(p_art[j]), 0)
            art_pen = artist_repeat_pen * ac
            if step < 20 and ac >= max_per_artist_top20:
                art_pen += 0.75
            # 2. Steck calibration marginal gain: favor clusters currently under-represented vs user P(c)
            cj = int(p_cl[j])
            cur_q = cl_counts[cj] / max(step, 1) if step > 0 else 0.0
            cal_gain = max(0.0, float(user_cluster_dist[cj]) - cur_q)
            # 3. MMR cosine redundancy penalty
            mmr_pen = max(0.0, float(max_sim_chosen[j])) if step > 0 else 0.0
            val = rel + lam_cal * cal_gain - lam_mmr * mmr_pen - art_pen
            if val > best_val:
                best_val = val
                best_j = j
        if best_j < 0:
            break
        chosen_local.append(best_j)
        chosen_mask[best_j] = True
        a_sel = int(p_art[best_j])
        art_counts[a_sel] = art_counts.get(a_sel, 0) + 1
        cl_counts[int(p_cl[best_j])] += 1.0
        max_sim_chosen = np.maximum(max_sim_chosen, sim_mat[:, best_j])

    return pool[np.array(chosen_local, dtype=np.int64)]


# ---------------------------------------------------------------------------
# 7. Zero-Param exp_centroid + Implied-Skip Session Steering
# ---------------------------------------------------------------------------


def score_exp_centroid_session(
    prefix_events: list[tuple[int, int]],
    target_ts: int,
    item_emb: np.ndarray,
    static_scores: np.ndarray | None = None,
    *,
    decay: float = 0.65,
    time_tau_s: float = 1800.0,
    skip_dwell_max_s: int = 45,
    skip_beta: float = 0.35,
    blend_alpha: float = 0.45,
) -> np.ndarray:
    """Zero-param exponential-decay session centroid + short-dwell bounce/skip subtraction."""
    N, D = item_emb.shape
    if not prefix_events:
        return static_scores.copy() if static_scores is not None else np.zeros(N, dtype=np.float32)

    pos_q = np.zeros(D, dtype=np.float32)
    neg_q = np.zeros(D, dtype=np.float32)
    w_pos = 0.0
    w_neg = 0.0
    L = len(prefix_events)
    for pos_idx_in_win, (ts, item_i) in enumerate(prefix_events):
        rank_from_end = (L - 1) - pos_idx_in_win
        dt_q = max(0.0, float(target_ts - ts))
        w = (decay ** rank_from_end) * math.exp(-min(dt_q, 14400.0) / max(time_tau_s, 60.0))
        # Detect short-dwell bounce/skip when the next event arrived within 5..45s
        is_bounce = False
        if pos_idx_in_win + 1 < L:
            dwell = prefix_events[pos_idx_in_win + 1][0] - ts
            if 5 <= dwell <= skip_dwell_max_s:
                is_bounce = True
        v = item_emb[item_i]
        if is_bounce:
            neg_q += w * v
            w_neg += w
        else:
            pos_q += w * v
            w_pos += w

    if w_pos <= 0.0:
        # Fallback to last item if all looked short
        q = item_emb[prefix_events[-1][1]].copy()
    else:
        q = pos_q / (np.linalg.norm(pos_q) + 1e-8)
        if w_neg > 0.0:
            q = q - float(skip_beta) * (neg_q / (np.linalg.norm(neg_q) + 1e-8))
            q = q / (np.linalg.norm(q) + 1e-8)

    sims = item_emb @ q
    z_sess = (sims - sims.mean()) / (sims.std() + 1e-6)
    if static_scores is None:
        return z_sess.astype(np.float32)
    z_stat = (static_scores - static_scores.mean()) / (static_scores.std() + 1e-6)
    return ((1.0 - blend_alpha) * z_stat + blend_alpha * z_sess).astype(np.float32)
