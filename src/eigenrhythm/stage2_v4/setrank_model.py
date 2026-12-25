"""Permutation-equivariant cross-candidate SetRank Stage-2 Verifier (`H2-SetRank-Cap2`).

Implements `docs/V4_FRONTIER_RESEARCH.md` Experiment #1:
  - Permutation-equivariant Induced Set Attention (`ISAB`) or full multi-head self-attention
    over Top-K candidates (`K <= 500`) with RMSNorm + QK-Norm.
  - Explicit permutation-equivariant sparse same-artist peer interaction (peer mean + peer max
    strictly over *other* valid tracks of the same artist) independent of `valid_mask` (`RET-03`).
  - Optional candidate-to-history cross-attention block (permutation-equivariant in candidates
    and permutation-invariant in user history tokens).
  - Pure cap-feasible listwise objective (`bce_weight = 0.0` strictly): combines shared
    `fast_cap_feasible_lambdarank_loss` with smooth differentiable `DRPO` Top-20 NDCG loss
    and pure-audio correlation floor guard + stochastic CF-aspect dropout.
  - Full `eval_harness.py` `RankerPlugin` adapter (`Stage2V4Plugin`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.phase8_wave2 import (
    _eval_val_ndcg20_fast,
    build_phase8_wave2_param_groups,
    fast_cap_feasible_lambdarank_loss,
)
from eigenrhythm.stage2_v4.oof_features import (
    STAGE2_V4_CF_FEATURE_INDICES,
    apply_cf_feature_dropout,
    assert_no_banned_features,
    resolve_v4_cf_feature_indices,
)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _QKCrossAttention(nn.Module):
    """Multi-head cross-attention with QK-RMSNorm (permutation-equivariant in queries, invariant in keys)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _RMSNorm(self.d_head)
        self.k_norm = _RMSNorm(self.d_head)
        self.dropout = float(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        *,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = self.q_norm(self.q_proj(q_in).view(B, Lq, self.n_heads, self.d_head)).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(B, Lk, 2, self.n_heads, self.d_head)
        k, v = kv.unbind(dim=2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias: torch.Tensor | None = None
        if key_valid_mask is not None and not bool(key_valid_mask.all()):
            # Avoid all-masked rows producing NaN softmax by keeping attn_bias finite (-1e4).
            attn_bias = torch.zeros((B, 1, 1, Lk), dtype=q.dtype, device=q.device)
            attn_bias = attn_bias.masked_fill(~key_valid_mask[:, None, None, :], -1e4)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        return self.out_drop(self.out_proj(out))


def _sparse_same_artist_peer_mean_max(
    h: torch.Tensor,
    cand_arts: torch.Tensor | None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(B*K*D) permutation-equivariant peer mean & peer max over strictly OTHER same-artist tracks.

    Avoids materializing any O(B*K*K*D) 4D tensor (1,000x lower peak RAM at K=500!) via exact
    per-artist group sum (leave-one-out mean) and top-1/top-2 `scatter_reduce(amax)` (leave-one-out
    max with exact tie handling).
    """
    B, K, D = h.shape
    if cand_arts is None:
        z = torch.zeros_like(h)
        return z, z

    device = h.device
    valid = cand_arts >= 0
    if valid_mask is not None:
        valid = valid & valid_mask
    if not bool(valid.any()):
        z = torch.zeros_like(h)
        return z, z

    # Map every valid `(batch_idx, artist_id)` pair to a unique compact group index in `0..G-1`.
    # Compute group IDs in numpy/torch without sorting `h` so permutation equivariance is exact.
    valid_flat = valid.reshape(-1)
    v_pos = torch.nonzero(valid_flat, as_tuple=False).squeeze(-1)  # (M,)
    b_ids = torch.div(v_pos, K, rounding_mode="floor").to(torch.int64)
    a_ids = cand_arts.reshape(-1)[v_pos].to(torch.int64)
    a_stride = int(a_ids.max().item()) + 2
    keys = b_ids * a_stride + a_ids
    _, inv = torch.unique(keys, sorted=False, return_inverse=True)  # (M,) in [0, G)
    G = int(inv.max().item()) + 1

    h_valid = h.reshape(B * K, D)[v_pos]  # (M, D)
    inv_exp = inv.unsqueeze(-1).expand(-1, D)  # (M, D)

    # 1. Exact leave-one-out peer mean: (group_sum - h_i) / (group_cnt - 1)
    ones = torch.ones((v_pos.shape[0],), dtype=h.dtype, device=device)
    g_cnt = torch.zeros((G,), dtype=h.dtype, device=device).scatter_add(0, inv, ones)  # (G,)
    peer_cnt = (g_cnt[inv] - 1.0).unsqueeze(-1)  # (M, 1)
    has_peers = peer_cnt > 0.5

    if not bool(has_peers.any()):
        z = torch.zeros_like(h)
        return z, z

    g_sum = torch.zeros((G, D), dtype=h.dtype, device=device).scatter_add(0, inv_exp, h_valid)
    p_mean_v = torch.where(has_peers, (g_sum[inv] - h_valid) / peer_cnt.clamp(min=1.0), torch.zeros_like(h_valid))

    # 2. Exact leave-one-out peer max via top-1 and top-2 group amax (exact with ties & autograd!)
    top1_val = torch.zeros((G, D), dtype=h.dtype, device=device).scatter_reduce(
        0, inv_exp, h_valid, reduce="amax", include_self=False,
    )
    top1_gathered = top1_val[inv]  # (M, D)
    is_top1 = h_valid.detach() >= (top1_gathered.detach() - 1e-12)
    top1_tie_cnt = torch.zeros((G, D), dtype=torch.int64, device=device).scatter_add(
        0, inv_exp, is_top1.to(torch.int64),
    )
    need_second = is_top1 & (top1_tie_cnt[inv] == 1)

    # Compute second-largest value per group strictly from non-top1 items
    neg_fill = torch.full_like(h_valid, -1e9)
    h_non_top1 = torch.where(is_top1, neg_fill, h_valid)
    top2_val = torch.zeros((G, D), dtype=h.dtype, device=device).scatter_reduce(
        0, inv_exp, h_non_top1, reduce="amax", include_self=False,
    )
    p_max_v = torch.where(need_second, top2_val[inv], top1_gathered)
    p_max_v = torch.where(has_peers, p_max_v, torch.zeros_like(h_valid))

    peer_mean = torch.zeros((B * K, D), dtype=h.dtype, device=device)
    peer_max = torch.zeros((B * K, D), dtype=h.dtype, device=device)
    peer_mean = peer_mean.index_copy(0, v_pos, p_mean_v).view(B, K, D)
    peer_max = peer_max.index_copy(0, v_pos, p_max_v).view(B, K, D)
    return peer_mean, peer_max


class _V4SetRankBlock(nn.Module):
    """Permutation-equivariant cross-candidate block with ISAB/full attention + artist peer stats."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_inducing: int = 16,
        ffn_mult: int = 2,
        dropout: float = 0.15,
        use_artist_peers: bool = True,
    ):
        super().__init__()
        self.n_inducing = int(n_inducing)
        self.use_artist_peers = bool(use_artist_peers)

        self.norm1 = _RMSNorm(d_model)
        if self.n_inducing > 0:
            self.inducing = nn.Parameter(torch.randn(1, self.n_inducing, d_model) * (1.0 / math.sqrt(d_model)))
            self.mab_encode = _QKCrossAttention(d_model, n_heads, dropout=dropout)
            self.norm_h = _RMSNorm(d_model)
            self.norm2 = _RMSNorm(d_model)
            self.mab_decode = _QKCrossAttention(d_model, n_heads, dropout=dropout)
        else:
            self.self_attn = _QKCrossAttention(d_model, n_heads, dropout=dropout)

        if self.use_artist_peers:
            self.norm_art = _RMSNorm(d_model)
            self.art_proj = nn.Linear(2 * d_model, d_model)
            # Non-zero small init so BOTH `art_gate` and `art_proj` receive live gradients on step 1!
            self.art_gate = nn.Parameter(torch.full((1,), 0.05))

        self.norm_ffn = _RMSNorm(d_model)
        ffn_dim = int(d_model * ffn_mult)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cand_arts: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.n_inducing > 0:
            ind = self.inducing.expand(x.shape[0], -1, -1)
            h = ind + self.mab_encode(ind, self.norm1(x), key_valid_mask=valid_mask)
            x = x + self.mab_decode(self.norm2(x), self.norm_h(h))
        else:
            xn = self.norm1(x)
            x = x + self.self_attn(xn, xn, key_valid_mask=valid_mask)

        if self.use_artist_peers and cand_arts is not None:
            xn_a = self.norm_art(x)
            p_mean, p_max = _sparse_same_artist_peer_mean_max(xn_a, cand_arts, valid_mask=valid_mask)
            x = x + self.art_gate * self.art_proj(torch.cat([p_mean, p_max], dim=-1))

        x = x + self.ffn(self.norm_ffn(x))
        return x


class V4SetRankVerifier(nn.Module):
    """Permutation-equivariant Cross-Candidate SetRank Stage-2 Verifier (`H2-SetRank-Cap2`).

    Guarantees:
      - Exact candidate permutation equivariance in `eval()` mode (including padding & same-artist peers).
      - Optional history cross-attention (`hist_dim > 0`) that is equivariant in candidates
        and invariant in history token order.
      - Zero-overlap standalone module (does not touch `encoder_v3/` or `audio_hstu/`).
      - Runtime fail-closed assertion on non-finite inputs/outputs.
    """

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        n_inducing: int = 16,
        ffn_mult: int = 2,
        dropout: float = 0.15,
        stage1_col_idx: int = 0,
        use_artist_peers: bool = True,
        hist_dim: int = 0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.n_inducing = int(n_inducing)
        self.stage1_col_idx = int(stage1_col_idx)
        self.use_artist_peers = bool(use_artist_peers)
        self.hist_dim = int(hist_dim)

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, self.d_model),
            _RMSNorm(self.d_model),
        )
        self.blocks = nn.ModuleList([
            _V4SetRankBlock(
                self.d_model,
                self.n_heads,
                n_inducing=self.n_inducing,
                ffn_mult=ffn_mult,
                dropout=dropout,
                use_artist_peers=self.use_artist_peers,
            )
            for _ in range(self.n_layers)
        ])

        if self.hist_dim > 0:
            self.hist_proj = nn.Sequential(nn.Linear(self.hist_dim, self.d_model), _RMSNorm(self.d_model))
            self.norm_hc = _RMSNorm(self.d_model)
            self.hist_cross_attn = _QKCrossAttention(self.d_model, self.n_heads, dropout=dropout)
            self.hist_gate = nn.Parameter(torch.full((1,), 0.05))
        else:
            self.hist_proj = None
            self.norm_hc = None
            self.hist_cross_attn = None
            self.hist_gate = None

        self.out_norm = _RMSNorm(self.d_model)
        self.out_head = nn.Linear(self.d_model, 1)
        nn.init.normal_(self.out_head.weight, std=0.02)
        nn.init.zeros_(self.out_head.bias)

        self.lin_skip = nn.Linear(self.in_dim, 1)
        nn.init.normal_(self.lin_skip.weight, std=0.01)
        nn.init.zeros_(self.lin_skip.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        cand_arts: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        hist_tokens: torch.Tensor | None = None,
        hist_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.in_dim:
            raise ValueError(f"FAIL-CLOSED: expected x of shape (B, K, {self.in_dim}), got {tuple(x.shape)}")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("FAIL-CLOSED: non-finite values in V4SetRankVerifier input tensor x")

        # Resolve `valid_mask` strictly independently of `use_artist_peers` (RET-03 fix)
        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.bool, device=x.device)
        elif cand_arts is not None:
            vm = (cand_arts >= 0).to(device=x.device)
        else:
            vm = None

        # Zero invalid feature rows before projection so padded slots never pollute sums/attention
        x_clean = x * vm.unsqueeze(-1).to(x.dtype) if vm is not None else x
        h = self.in_proj(x_clean)
        for blk in self.blocks:
            h = blk(h, cand_arts=cand_arts, valid_mask=vm)

        if self.hist_dim > 0 and hist_tokens is not None:
            if not bool(torch.isfinite(hist_tokens).all()):
                raise ValueError("FAIL-CLOSED: non-finite values in hist_tokens")
            assert self.hist_proj is not None and self.norm_hc is not None
            assert self.hist_cross_attn is not None and self.hist_gate is not None
            hm = hist_mask.to(dtype=torch.bool, device=x.device) if hist_mask is not None else None
            ht_clean = hist_tokens * hm.unsqueeze(-1).to(hist_tokens.dtype) if hm is not None else hist_tokens
            hk = self.hist_proj(ht_clean)
            h = h + self.hist_gate * self.hist_cross_attn(self.norm_hc(h), hk, key_valid_mask=hm)

        delta = self.out_head(self.out_norm(h)).squeeze(-1)
        skip = self.lin_skip(x_clean).squeeze(-1) + self.stage1_skip * x_clean[:, :, self.stage1_col_idx]
        logits = skip + 0.5 * delta
        if vm is not None and not bool(vm.all()):
            logits = logits.masked_fill(~vm, -1e4)

        if not bool(torch.isfinite(logits).all()):
            raise ValueError("FAIL-CLOSED: non-finite logits produced by V4SetRankVerifier")
        return logits


def drpo_smooth_ndcg_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    cand_arts: torch.Tensor | None = None,
    *,
    valid_mask: torch.Tensor | None = None,
    cap: int = 2,
    top_k: int = 20,
    tau: float = 0.5,
) -> torch.Tensor:
    """Smooth differentiable Top-K cap-feasible NDCG surrogate (`DRPO`, arXiv:2410.18127).

    Approximates each positive item's rank smoothly via pairwise sigmoids against all valid
    candidates (`r_hat_p = sum_{j != p} sigmoid((s_j - s_p) / tau)`), discounted by
    `1 / log2(2 + r_hat_p)` and normalized by cap-feasible IDCG@top_k.
    Only top-`cap` positives per artist earn cap-feasible target gain so 3rd+ tracks of the
    same artist do not steal Top-20 gradient.
    """
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(y).all()):
        raise ValueError("FAIL-CLOSED: non-finite logits or targets in drpo_smooth_ndcg_loss")

    B, K = logits.shape
    device = logits.device
    vm = valid_mask.to(dtype=torch.bool, device=device) if valid_mask is not None else torch.ones((B, K), dtype=torch.bool, device=device)
    y_m = y.masked_fill(~vm, 0.0).clamp(min=0.0)
    if not bool((y_m > 0.0).any()):
        return logits.sum() * 0.0

    logits_np = logits.detach().cpu().numpy()
    y_np = y_m.detach().cpu().numpy()
    arts_np = cand_arts.detach().cpu().numpy() if cand_arts is not None else None
    vm_np = vm.detach().cpu().numpy()

    # Cap-feasible gain mask and exact cap-feasible IDCG@top_k
    y_cap_np = y_np.copy()
    idcg_np = np.ones(B, dtype=np.float32)
    inv_log2 = (1.0 / np.log2(np.arange(max(top_k, 1), dtype=np.float64) + 2.0)).astype(np.float32)
    valid_b: list[int] = []

    for b in range(B):
        yb = y_np[b]
        pos_idx = np.flatnonzero(yb > 0.0)
        if len(pos_idx) == 0:
            continue
        valid_b.append(b)
        if cap > 0 and arts_np is not None:
            by_art: dict[int, list[int]] = {}
            for p in pos_idx.tolist():
                if not vm_np[b, p]:
                    continue
                a = int(arts_np[b, p])
                by_art.setdefault(a, []).append(p)
            for p_list in by_art.values():
                if len(p_list) > cap:
                    p_list.sort(key=lambda idx: (float(yb[idx]), float(logits_np[b, idx])), reverse=True)
                    for extra in p_list[cap:]:
                        y_cap_np[b, extra] = 0.0
            i_ord = np.argsort(-y_cap_np[b], kind="mergesort")
            idcg_val = 0.0
            ipos = 0
            for p in i_ord:
                if y_cap_np[b, p] <= 0.0:
                    break
                idcg_val += float(y_cap_np[b, p]) * float(inv_log2[ipos])
                ipos += 1
                if ipos >= top_k:
                    break
            idcg_np[b] = max(idcg_val, 1e-6)
        else:
            y_s = np.sort(yb)[::-1][:top_k]
            idcg_np[b] = max(float(np.sum(y_s * inv_log2[: len(y_s)])), 1e-6)

    if not valid_b:
        return logits.sum() * 0.0

    vb = torch.tensor(valid_b, dtype=torch.long, device=device)
    y_cap = torch.from_numpy(y_cap_np).to(device=device, dtype=logits.dtype)[vb]
    l_v = logits[vb]
    vm_v = vm[vb]
    idcg_v = torch.from_numpy(idcg_np).to(device=device, dtype=logits.dtype)[vb]

    pos_counts = (y_cap > 0.0).sum(dim=1)
    max_p = int(pos_counts.max().item())
    if max_p <= 0:
        return logits.sum() * 0.0

    y_pos, pos_idx = torch.topk(y_cap, k=max_p, dim=1, largest=True, sorted=False)  # (Bv, P)
    l_pos = torch.gather(l_v, 1, pos_idx)  # (Bv, P)

    # Smooth rank of each positive among valid items (excluding self):
    # diff_pj = (l_j - l_p) / tau; higher l_j pushes smooth rank higher -> lower smooth DCG!
    inv_tau = 1.0 / max(float(tau), 1e-3)
    diff = (l_v.unsqueeze(1) - l_pos.unsqueeze(2)) * inv_tau  # (Bv, P, K)
    probs_above = torch.sigmoid(diff) * vm_v.unsqueeze(1).to(logits.dtype)
    # Subtract self contribution (sigmoid(0) == 0.5)
    self_mask = F.one_hot(pos_idx, num_classes=K).to(logits.dtype)
    probs_above = probs_above * (1.0 - self_mask)
    smooth_rank = probs_above.sum(dim=-1)  # (Bv, P) in [0, K-1]

    # Log-base-2 discount: 1 / log2(2 + smooth_rank)
    smooth_disc = math.log(2.0) / torch.log(2.0 + smooth_rank.clamp(min=0.0))
    smooth_dcg = (y_pos * smooth_disc).sum(dim=-1)
    smooth_ndcg = (smooth_dcg / idcg_v).clamp(min=0.0, max=1.5)
    return (1.0 - smooth_ndcg).mean()


def v4_cap_feasible_listwise_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    cand_arts: torch.Tensor | None = None,
    *,
    valid_mask: torch.Tensor | None = None,
    ips_weights: torch.Tensor | None = None,
    pure_audio: torch.Tensor | None = None,
    cap: int = 2,
    listnet_weight: float = 0.35,
    lambdarank_weight: float = 0.45,
    drpo_weight: float = 0.20,
    drpo_tau: float = 0.5,
    audio_corr_penalty: float = 0.05,
    audio_corr_floor: float = 0.10,
) -> torch.Tensor:
    """Pure cap-feasible listwise + smooth DRPO NDCG loss (`bce_weight = 0.0` strictly!).

    Reuses `fast_cap_feasible_lambdarank_loss` (single source of truth) and adds `DRPO`
    smooth Top-20 NDCG loss + pure-audio correlation floor guard.
    """
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(y).all()):
        raise ValueError("FAIL-CLOSED: non-finite logits or targets in v4_cap_feasible_listwise_loss")

    base_loss = fast_cap_feasible_lambdarank_loss(
        logits,
        y,
        cand_arts,
        valid_mask=valid_mask,
        ips_weights=ips_weights,
        cap=cap,
        listnet_weight=listnet_weight,
        lambdarank_weight=lambdarank_weight,
    )
    loss = base_loss
    if drpo_weight > 0.0:
        y_eff = y * ips_weights if ips_weights is not None else y
        loss = loss + float(drpo_weight) * drpo_smooth_ndcg_loss(
            logits, y_eff, cand_arts, valid_mask=valid_mask, cap=cap, tau=drpo_tau,
        )

    if audio_corr_penalty > 0.0 and pure_audio is not None:
        if not bool(torch.isfinite(pure_audio).all()):
            raise ValueError("FAIL-CLOSED: non-finite pure_audio tensor")
        if valid_mask is not None:
            vm_f = valid_mask.to(logits.dtype)
            cnt = vm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            l_mu = (logits * vm_f).sum(dim=1, keepdim=True) / cnt
            a_mu = (pure_audio * vm_f).sum(dim=1, keepdim=True) / cnt
            l_c = (logits - l_mu) * vm_f
            a_c = (pure_audio - a_mu) * vm_f
        else:
            l_c = logits - logits.mean(dim=1, keepdim=True)
            a_c = pure_audio - pure_audio.mean(dim=1, keepdim=True)
        denom = torch.sqrt((l_c * l_c).sum(dim=1) * (a_c * a_c).sum(dim=1) + 1e-5)
        corr_b = (l_c * a_c).sum(dim=1) / denom
        loss = loss + float(audio_corr_penalty) * F.relu(float(audio_corr_floor) - corr_b).mean()

    if not bool(torch.isfinite(loss)):
        raise ValueError("FAIL-CLOSED: non-finite loss in v4_cap_feasible_listwise_loss")
    return loss


@dataclass
class Stage2V4TrainConfig:
    """CPU-friendly training configuration for `V4SetRankVerifier`."""

    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    n_inducing: int = 16
    ffn_mult: int = 2
    dropout: float = 0.15
    use_artist_peers: bool = True
    cf_dropout_prob: float = 0.35
    cap: int = 2
    listnet_weight: float = 0.35
    lambdarank_weight: float = 0.45
    drpo_weight: float = 0.20
    drpo_tau: float = 0.5
    mult_ips_target: float = 0.25
    audio_corr_penalty: float = 0.05
    audio_corr_floor: float = 0.10
    epochs: int = 12
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 0.03
    patience: int = 4
    seed: int = 2026


def train_v4_setrank_verifier(
    model: V4SetRankVerifier,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cand_arts_tr: np.ndarray | None = None,
    *,
    pure_aud_tr: np.ndarray | None = None,
    ips_weights_tr: np.ndarray | None = None,
    hist_tokens_tr: np.ndarray | None = None,
    hist_mask_tr: np.ndarray | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    cand_arts_val: np.ndarray | None = None,
    hist_tokens_val: np.ndarray | None = None,
    hist_mask_val: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    cf_feature_indices: Sequence[int] | None = None,
    cfg: Stage2V4TrainConfig | None = None,
    device: str | torch.device = "cpu",
) -> tuple[V4SetRankVerifier, dict[str, Any]]:
    """Train `V4SetRankVerifier` with artist-disjoint OOF inputs, CF dropout & cap-2 loss."""
    tcfg = cfg or Stage2V4TrainConfig()
    if feature_names is not None:
        assert_no_banned_features(feature_names)
        cf_idx = tuple(cf_feature_indices) if cf_feature_indices is not None else resolve_v4_cf_feature_indices(feature_names)
    else:
        cf_idx = tuple(cf_feature_indices) if cf_feature_indices is not None else STAGE2_V4_CF_FEATURE_INDICES

    dev = torch.device(device)
    torch.manual_seed(int(tcfg.seed))
    rng = np.random.default_rng(int(tcfg.seed))
    t_gen = torch.Generator(device=dev)
    t_gen.manual_seed(int(tcfg.seed) + 17)

    X_arr = np.asarray(X_tr, dtype=np.float32)
    Y_arr = np.asarray(y_tr, dtype=np.float32)
    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(Y_arr)):
        raise ValueError("FAIL-CLOSED: non-finite values in X_tr or y_tr")

    has_pos = Y_arr.sum(axis=1) > 0.0
    X_np = X_arr[has_pos]
    Y_np = Y_arr[has_pos]
    A_np = np.asarray(cand_arts_tr[has_pos], dtype=np.int64) if cand_arts_tr is not None else None
    PA_np = np.asarray(pure_aud_tr[has_pos], dtype=np.float32) if pure_aud_tr is not None else None
    IPS_np = np.asarray(ips_weights_tr[has_pos], dtype=np.float32) if ips_weights_tr is not None else None
    HT_np = np.asarray(hist_tokens_tr[has_pos], dtype=np.float32) if hist_tokens_tr is not None else None
    HM_np = np.asarray(hist_mask_tr[has_pos], dtype=bool) if hist_mask_tr is not None else None

    U_ok = int(X_np.shape[0])
    model = model.to(dev)
    if U_ok == 0:
        model.eval()
        return model.cpu(), {"n_train_users": 0, "n_params": model.num_parameters()}

    opt = torch.optim.AdamW(
        build_phase8_wave2_param_groups(model, weight_decay=tcfg.weight_decay),
        lr=float(tcfg.lr),
    )
    steps_per_ep = max(1, (U_ok + int(tcfg.batch_size) - 1) // int(tcfg.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=float(tcfg.lr),
        total_steps=int(tcfg.epochs) * steps_per_ep,
        pct_start=0.15,
    )

    best_obj = -1.0
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    t0 = time.perf_counter()
    total_lists_seen = 0

    for ep in range(1, int(tcfg.epochs) + 1):
        model.train()
        assert model.training is True
        perm = rng.permutation(U_ok)
        ips_alpha = float(tcfg.mult_ips_target) * (float(ep - 1) / max(float(tcfg.epochs - 1), 1.0))

        for i0 in range(0, U_ok, int(tcfg.batch_size)):
            idx = perm[i0 : i0 + int(tcfg.batch_size)]
            xb = torch.from_numpy(X_np[idx].copy()).to(dev)
            yb = torch.from_numpy(Y_np[idx]).to(dev)
            ab = torch.from_numpy(A_np[idx]).to(dev) if A_np is not None else None
            vm = (ab >= 0) if ab is not None else None
            pab = torch.from_numpy(PA_np[idx]).to(dev) if PA_np is not None else None
            htb = torch.from_numpy(HT_np[idx]).to(dev) if HT_np is not None else None
            hmb = torch.from_numpy(HM_np[idx]).to(dev) if HM_np is not None else None

            if tcfg.cf_dropout_prob > 0.0 and cf_idx:
                xb, _ = apply_cf_feature_dropout(
                    xb,
                    pab,
                    cf_feature_indices=cf_idx,
                    drop_prob=tcfg.cf_dropout_prob,
                    generator=t_gen,
                )

            logits = model(xb, cand_arts=ab, valid_mask=vm, hist_tokens=htb, hist_mask=hmb)
            ips_b = None
            if IPS_np is not None and ips_alpha > 0.0:
                ips_b = (1.0 - ips_alpha) + ips_alpha * torch.from_numpy(IPS_np[idx]).to(dev)

            loss = v4_cap_feasible_listwise_loss(
                logits,
                yb,
                ab,
                valid_mask=vm,
                ips_weights=ips_b,
                pure_audio=pab,
                cap=tcfg.cap,
                listnet_weight=tcfg.listnet_weight,
                lambdarank_weight=tcfg.lambdarank_weight,
                drpo_weight=tcfg.drpo_weight,
                drpo_tau=tcfg.drpo_tau,
                audio_corr_penalty=tcfg.audio_corr_penalty,
                audio_corr_floor=tcfg.audio_corr_floor,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_lists_seen += int(len(idx))

        if X_val is not None and y_val is not None and len(X_val) > 0:
            preds = predict_v4_setrank(
                model,
                X_val,
                cand_arts=cand_arts_val,
                hist_tokens=hist_tokens_val,
                hist_mask=hist_mask_val,
                device=dev,
            )
            v_unc = _eval_val_ndcg20_fast(preds, y_val, seed=int(tcfg.seed))
            v_c2 = (
                _eval_val_ndcg20_fast(preds, y_val, cand_arts_val, max_per_artist=tcfg.cap, seed=int(tcfg.seed))
                if cand_arts_val is not None
                else v_unc
            )
            obj = 0.35 * v_unc + 0.65 * v_c2
            if obj > best_obj + 1e-5:
                best_obj = obj
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= int(tcfg.patience):
                    break

    if best_ep > 0:
        model.load_state_dict(best_state)
    model = model.cpu()
    model.eval()
    assert model.training is False
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return model, {
        "n_train_users": U_ok,
        "n_params": model.num_parameters(),
        "best_epoch": int(best_ep or tcfg.epochs),
        "best_val_obj": round(float(best_obj), 5) if best_obj >= 0.0 else None,
        "train_wall_s": round(elapsed, 3),
        "train_lists_per_sec": round(float(total_lists_seen) / elapsed, 1),
        "device_used": str(dev),
    }


@torch.no_grad()
def predict_v4_setrank(
    model: V4SetRankVerifier,
    X: np.ndarray,
    *,
    cand_arts: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    hist_tokens: np.ndarray | None = None,
    hist_mask: np.ndarray | None = None,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Deterministic `eval()` inference returning `(U, K)` float32 logits."""
    dev = torch.device(device)
    was_training = model.training
    was_dev = next(model.parameters()).device
    if was_dev != dev:
        model = model.to(dev)
    model.eval()
    assert model.training is False

    X_arr = np.asarray(X, dtype=np.float32)
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("FAIL-CLOSED: non-finite values in prediction input X")
    U, K, _ = X_arr.shape
    out = np.zeros((U, K), dtype=np.float32)
    for i0 in range(0, U, int(batch_size)):
        i1 = min(U, i0 + int(batch_size))
        xb = torch.from_numpy(X_arr[i0:i1]).to(dev)
        ab = torch.from_numpy(np.asarray(cand_arts[i0:i1], dtype=np.int64)).to(dev) if cand_arts is not None else None
        vm = torch.from_numpy(np.asarray(valid_mask[i0:i1], dtype=bool)).to(dev) if valid_mask is not None else None
        ht = torch.from_numpy(np.asarray(hist_tokens[i0:i1], dtype=np.float32)).to(dev) if hist_tokens is not None else None
        hm = torch.from_numpy(np.asarray(hist_mask[i0:i1], dtype=bool)).to(dev) if hist_mask is not None else None
        out[i0:i1] = model(xb, cand_arts=ab, valid_mask=vm, hist_tokens=ht, hist_mask=hm).detach().cpu().numpy()

    if was_dev != dev:
        model.to(was_dev)
    if was_training:
        model.train()
    if not np.all(np.isfinite(out)):
        raise ValueError("FAIL-CLOSED: non-finite predictions in predict_v4_setrank")
    return out


class Stage2V4Plugin:
    """`eval_harness.py` `RankerPlugin` wrapper for `V4SetRankVerifier` (`fit` / `score` / `latency_ms`)."""

    def __init__(
        self,
        name: str,
        model: V4SetRankVerifier,
        *,
        train_cfg: Stage2V4TrainConfig | None = None,
        feature_names: Sequence[str] | None = None,
        cf_feature_indices: Sequence[int] | None = None,
        device: str = "cpu",
    ):
        self.name = str(name)
        self.model = model
        self.train_cfg = train_cfg or Stage2V4TrainConfig()
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.cf_feature_indices = tuple(cf_feature_indices) if cf_feature_indices is not None else None
        self.device = str(device)
        self.fit_info: dict[str, Any] = {}

    def fit(self, train_ctx: dict[str, Any]) -> dict[str, Any]:
        self.model, self.fit_info = train_v4_setrank_verifier(
            self.model,
            train_ctx["X_tr"],
            train_ctx["y_tr"],
            train_ctx.get("cand_arts_tr"),
            pure_aud_tr=train_ctx.get("pure_aud_tr"),
            ips_weights_tr=train_ctx.get("ips_weights_tr"),
            hist_tokens_tr=train_ctx.get("hist_tokens_tr"),
            hist_mask_tr=train_ctx.get("hist_mask_tr"),
            X_val=train_ctx.get("X_val"),
            y_val=train_ctx.get("y_val"),
            cand_arts_val=train_ctx.get("cand_arts_val"),
            hist_tokens_val=train_ctx.get("hist_tokens_val"),
            hist_mask_val=train_ctx.get("hist_mask_val"),
            feature_names=self.feature_names,
            cf_feature_indices=self.cf_feature_indices,
            cfg=self.train_cfg,
            device=self.device,
        )
        return self.fit_info

    def score(self, eval_ctx: dict[str, Any]) -> np.ndarray:
        return predict_v4_setrank(
            self.model,
            eval_ctx["X"],
            cand_arts=eval_ctx.get("cand_arts"),
            valid_mask=eval_ctx.get("valid_mask"),
            hist_tokens=eval_ctx.get("hist_tokens"),
            hist_mask=eval_ctx.get("hist_mask"),
            device="cpu",
        )

    def latency_ms(self, eval_ctx: dict[str, Any]) -> float:
        from eigenrhythm.bench.eval_harness import measure_latency_ms

        return measure_latency_ms(self.score, eval_ctx)
