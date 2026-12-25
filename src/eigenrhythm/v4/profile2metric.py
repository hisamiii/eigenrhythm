"""Exp 7b: Permutation-Invariant `Profile2Metric` Hypernetwork (~1M params).

Maps user history summary statistics:
    z_u = [log(1 + L), H_u, eff_artists, mean_p_vocal, drift_u, aspect_coherence_{0..M_a-1}]
(optionally fused with permutation-invariant Pooling-by-Multihead-Attention over history items)
via a Set-Transformer to per-user closed-form Ridge hyperparameters & low-rank metric factors:
    (lam_{u,a}, bg_{u,a}, g_{u,a}, tau_KRA_u, U_{u,a} in R^{D_a x r})

Low-rank metric matrix:
    M_{u,a} = I_{D_a} + tanh(delta_a) * U_{u,a} U_{u,a}^T

Invariants enforced by construction:
  1. Exact step-0 parity with closed-form Ridge (`delta_a = 0` + zero-init scalar delta heads
     => `M_{u,a} == I`, `lam == base_lam`, `bg == base_bg`, `g == base_g`, `tau_KRA == base_tau_kra`).
  2. Strict SPD guarantee for ALL real `delta_a` via smooth Frobenius bound `||U_{u,a}||_F < u_max_norm < 1`
     (`lambda_min(M_{u,a}) >= 1 - u_max_norm^2 > 0`).
  3. Exact permutation invariance to history row ordering (zero positional encodings; timestamps
     sorted internally when computing `drift_u`).
  4. Fail-closed on NaN/Inf in valid inputs while safely sanitizing padded `~hist_mask` slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from eigenrhythm.encoder_v1.model import RMSNorm, SwiGLUConformerFFN
from eigenrhythm.model.phase8_wave2 import solve_kra_temporal_ridge


def _assert_finite_tensor(x: torch.Tensor, name: str) -> None:
    if x.numel() > 0 and not bool(torch.isfinite(x).all().item()):
        raise ValueError(f"FAIL-CLOSED: non-finite (NaN/Inf) values detected in `{name}`")


def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    norm = xf.norm(dim=dim, keepdim=True)
    out = torch.where(norm > eps, xf / norm.clamp_min(eps), torch.zeros_like(xf))
    return out.to(dtype=x.dtype)


@dataclass
class Profile2MetricConfig:
    """Configuration for `Profile2MetricHypernet` (~1.05M params at production `M_a=8, D_a=256, r=8`)."""

    n_aspects: int = 8
    d_aspect: int = 256
    rank: int = 8
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    ffn_dim: int = 256
    u_hidden_dim: int = 32
    d_item_set: int = 64
    n_pma_seeds: int = 4
    dropout: float = 0.0
    use_item_pma: bool = True

    # Base Ridge hyperparameters (matched identically at step 0!)
    base_lam: float = 10.0
    base_bg: float = 3.0
    base_tau_kra: float = 45.0
    base_aspect_weights: tuple[float, ...] | None = None

    # Smooth output bounds
    min_lam: float = 0.5
    max_lam: float = 200.0
    min_bg: float = 0.1
    max_bg: float = 30.0
    min_tau_kra: float = 3.0
    max_tau_kra: float = 365.0
    # Strict SPD bound: ||U||_F < u_max_norm < 1 => lambda_min(I + tanh(delta) U U^T) > 1 - u_max_norm^2
    u_max_norm: float = 0.90
    kra_drift_threshold: float = 0.18
    kra_drift_slope: float = 12.0

    def __post_init__(self) -> None:
        if self.n_aspects < 1 or self.d_aspect < 4 or self.rank < 1:
            raise ValueError("n_aspects, d_aspect (>=4), and rank must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if self.d_item_set % self.n_heads != 0:
            raise ValueError(f"d_item_set={self.d_item_set} not divisible by n_heads={self.n_heads}")
        if not (0.0 < float(self.u_max_norm) < 0.99):
            raise ValueError(f"u_max_norm must be in (0, 0.99) for strict SPD guarantee, got {self.u_max_norm}")
        if not (self.min_lam <= self.base_lam <= self.max_lam):
            raise ValueError("base_lam must lie within [min_lam, max_lam]")
        if not (self.min_bg <= self.base_bg <= self.max_bg):
            raise ValueError("base_bg must lie within [min_bg, max_bg]")
        if not (self.min_tau_kra <= self.base_tau_kra <= self.max_tau_kra):
            raise ValueError("base_tau_kra must lie within [min_tau_kra, max_tau_kra]")
        if self.base_aspect_weights is not None:
            if len(self.base_aspect_weights) != self.n_aspects:
                raise ValueError(
                    f"base_aspect_weights len {len(self.base_aspect_weights)} != n_aspects={self.n_aspects}"
                )
            if any(float(w) <= 0.0 or not math.isfinite(float(w)) for w in self.base_aspect_weights):
                raise ValueError("base_aspect_weights must be finite and strictly positive")

    @classmethod
    def base(cls, **overrides: Any) -> Profile2MetricConfig:
        return cls(**overrides)

    @classmethod
    def tiny(cls, **overrides: Any) -> Profile2MetricConfig:
        params: dict[str, Any] = dict(
            n_aspects=4,
            d_aspect=16,
            rank=4,
            d_model=32,
            n_heads=4,
            n_layers=2,
            ffn_dim=64,
            u_hidden_dim=16,
            d_item_set=16,
            n_pma_seeds=2,
        )
        params.update(overrides)
        return cls(**params)


@dataclass
class UserHistoryStats:
    """Permutation-invariant summary statistics extracted from a batch of user histories."""

    log1p_len: torch.Tensor          # (B,) log(1 + L)
    spectral_entropy: torch.Tensor   # (B,) H_u in [0, 1]
    eff_artists: torch.Tensor        # (B,) log(1 + effective_artist_count)
    mean_p_vocal: torch.Tensor       # (B,) weighted mean p_vocal in [0, 1]
    drift_u: torch.Tensor            # (B,) recent-vs-early cosine distance in [0, 2]
    aspect_coherence: torch.Tensor   # (B, M_a) per-aspect mean off-diagonal pairwise cosine

    def as_vector(self) -> torch.Tensor:
        """Concatenate into `(B, 5 + M_a)` float32 tensor."""
        return torch.cat(
            [
                self.log1p_len.unsqueeze(-1),
                self.spectral_entropy.unsqueeze(-1),
                self.eff_artists.unsqueeze(-1),
                self.mean_p_vocal.unsqueeze(-1),
                self.drift_u.unsqueeze(-1),
                self.aspect_coherence,
            ],
            dim=-1,
        ).float()


@dataclass
class Profile2MetricOutput:
    """Per-user closed-form Ridge hyperparameters & low-rank metric factors."""

    lam: torch.Tensor            # (B, M_a) positive per-user per-aspect Ridge regularization
    bg: torch.Tensor             # (B, M_a) positive per-user per-aspect catalog Gram weight
    g: torch.Tensor              # (B, M_a) simplex aspect weights (sum == 1)
    tau_kra: torch.Tensor        # (B,) positive KRA half-life in days
    U: torch.Tensor              # (B, M_a, D_a, r) bounded low-rank metric factor
    delta_a: torch.Tensor        # (M_a,) raw metric residual gate (0 at step 0)
    kra_gate: torch.Tensor       # (B,) drift-conditioned gate in [0, 1] for KRA forgetting
    stats: UserHistoryStats | None = None

    def metric_matrices(self) -> torch.Tensor:
        """Materialize SPD metric matrices `M_{u,a} = I + tanh(delta_a) * U_{u,a} U_{u,a}^T` of shape `(B, M_a, D_a, D_a)`."""
        B, M, D, _r = self.U.shape
        U_f = self.U.float()
        eye = torch.eye(D, device=U_f.device, dtype=torch.float32).view(1, 1, D, D)
        scale = torch.tanh(self.delta_a.float()).view(1, M, 1, 1)
        return eye + scale * torch.matmul(U_f, U_f.transpose(-1, -2))


def compute_user_history_stats(
    hist_aspects: torch.Tensor,
    hist_mask: torch.Tensor,
    *,
    hist_weights: torch.Tensor | None = None,
    hist_artist_ids: torch.Tensor | None = None,
    hist_p_vocal: torch.Tensor | None = None,
    hist_timestamps: torch.Tensor | None = None,
    fail_on_nonfinite: bool = True,
) -> UserHistoryStats:
    """Extract strictly permutation-invariant user history statistics `[log(1+L), H_u, eff_artists, mean_p_vocal, drift_u, aspect_coherence]`.

    Padded `~hist_mask` slots are sanitized BEFORE arithmetic so NaNs in masked slots cannot corrupt
    outputs; valid slots are checked for finiteness when `fail_on_nonfinite=True`.
    """
    if hist_aspects.ndim != 4:
        raise ValueError(f"hist_aspects must have shape (B, L, M_a, D_a), got {tuple(hist_aspects.shape)}")
    B, L, M, _D = hist_aspects.shape
    device = hist_aspects.device
    hm = hist_mask.to(device=device, dtype=torch.bool)
    if tuple(hm.shape) != (B, L):
        raise ValueError(f"hist_mask shape {tuple(hm.shape)} != {(B, L)}")

    if fail_on_nonfinite and bool(hm.any().item()):
        valid_vals = hist_aspects[hm]
        _assert_finite_tensor(valid_vals, "hist_aspects[hist_mask]")

    ha = torch.where(
        hm[:, :, None, None],
        torch.nan_to_num(hist_aspects.float(), nan=0.0, posinf=0.0, neginf=0.0),
        torch.zeros((B, L, M, _D), device=device, dtype=torch.float32),
    )
    ha_u = _safe_l2_normalize(ha, dim=-1) * hm[:, :, None, None].float()

    if hist_weights is None:
        w = hm.float()
    else:
        if fail_on_nonfinite and bool(hm.any().item()):
            _assert_finite_tensor(hist_weights[hm], "hist_weights[hist_mask]")
        w_raw = torch.nan_to_num(hist_weights.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        w = torch.where(hm, w_raw.clamp_min(0.0), torch.zeros_like(w_raw))

    w_sum = w.sum(dim=-1).clamp_min(1e-8)  # (B,)
    w_norm = w / w_sum.unsqueeze(-1)       # (B, L) sums to 1 on non-empty rows
    n_valid = hm.float().sum(dim=-1)       # (B,)
    log1p_len = torch.log1p(n_valid)

    # 1. Audio-space spectral entropy H_u in [0, 1] from weighted item-item Gram eigenvalues (permutation-invariant!)
    flat_h = _safe_l2_normalize(ha_u.reshape(B, L, -1), dim=-1)  # (B, L, M*D)
    hw = flat_h * torch.sqrt(w_norm.clamp_min(0.0)).unsqueeze(-1)  # (B, L, M*D)
    gram = torch.bmm(hw, hw.transpose(1, 2))  # (B, L, L) PSD, trace <= 1
    gram = 0.5 * (gram + gram.transpose(1, 2))
    # Sort eigenvalues in ascending order (permutation invariant because P G P^T has identical spectrum!)
    eigs = torch.linalg.eigvalsh(gram).clamp_min(0.0)  # (B, L)
    eig_sum = eigs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_eig = eigs / eig_sum
    ent_raw = -(p_eig * torch.log(p_eig.clamp_min(1e-12))).sum(dim=-1)
    max_ent = torch.log(n_valid.clamp_min(2.0))
    spectral_entropy = torch.where(
        n_valid >= 2.0,
        (ent_raw / max_ent).clamp(0.0, 1.0),
        torch.zeros_like(ent_raw),
    )

    # 2. Effective artists: exp(Shannon entropy of artist play mass), log1p-scaled (pure-audio fallback if absent)
    if hist_artist_ids is not None:
        aids = hist_artist_ids.to(device=device, dtype=torch.long)
        eff_art_list: list[torch.Tensor] = []
        for bi in range(B):
            m_b = hm[bi]
            if not bool(m_b.any().item()):
                eff_art_list.append(torch.zeros((), device=device, dtype=torch.float32))
                continue
            a_b = aids[bi, m_b]
            w_b = w_norm[bi, m_b]
            uniq_a, inv_a = torch.unique(a_b, return_inverse=True)
            mass_a = torch.zeros((uniq_a.shape[0],), device=device, dtype=torch.float32)
            mass_a.scatter_add_(0, inv_a, w_b)
            mass_a = mass_a / mass_a.sum().clamp_min(1e-8)
            h_art = -(mass_a * torch.log(mass_a.clamp_min(1e-12))).sum()
            eff_art_list.append(torch.log1p(torch.exp(h_art)))
        eff_artists = torch.stack(eff_art_list, dim=0)
    else:
        eff_artists = torch.log1p(torch.exp(ent_raw))

    # 3. Weighted mean vocal activity p_vocal
    if hist_p_vocal is not None:
        if fail_on_nonfinite and bool(hm.any().item()):
            _assert_finite_tensor(hist_p_vocal[hm], "hist_p_vocal[hist_mask]")
        pv = torch.where(
            hm,
            torch.nan_to_num(hist_p_vocal.to(device=device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0),
            torch.zeros((B, L), device=device, dtype=torch.float32),
        )
        mean_p_vocal = (pv * w_norm).sum(dim=-1)
    else:
        mean_p_vocal = torch.zeros((B,), device=device, dtype=torch.float32)

    # 4. Temporal taste drift (recent half vs early half sorted by timestamps -> strictly permutation-invariant!)
    if hist_timestamps is not None and L >= 4:
        if fail_on_nonfinite and bool(hm.any().item()):
            _assert_finite_tensor(hist_timestamps[hm], "hist_timestamps[hist_mask]")
        ts_raw = hist_timestamps.to(device=device, dtype=torch.float64)
        # Put invalid slots at +inf so valid items sort cleanly to prefix [0..n_valid)
        ts_safe = torch.where(hm, ts_raw, torch.full_like(ts_raw, float("inf")))
        order = torch.argsort(ts_safe, dim=-1, stable=True)  # (B, L)
        idx_exp = order.unsqueeze(-1).expand(B, L, flat_h.shape[-1])
        h_sorted = torch.gather(flat_h, 1, idx_exp)
        w_sorted = torch.gather(w, 1, order)
        m_sorted = torch.gather(hm, 1, order)
        pos_idx = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0)  # (1, L)
        half_pt = (n_valid * 0.5).unsqueeze(1)
        early_m = m_sorted & (pos_idx < half_pt)
        recent_m = m_sorted & (pos_idx >= half_pt)
        ew = (w_sorted * early_m.float()).unsqueeze(-1)
        rw = (w_sorted * recent_m.float()).unsqueeze(-1)
        mu_early = _safe_l2_normalize((h_sorted * ew).sum(dim=1), dim=-1)
        mu_recent = _safe_l2_normalize((h_sorted * rw).sum(dim=1), dim=-1)
        cos_er = (mu_early * mu_recent).sum(dim=-1).clamp(-1.0, 1.0)
        has_both = (early_m.sum(dim=-1) >= 2) & (recent_m.sum(dim=-1) >= 2)
        drift_u = torch.where(has_both, (1.0 - cos_er).clamp_min(0.0), torch.zeros_like(cos_er))
    else:
        drift_u = torch.zeros((B,), device=device, dtype=torch.float32)

    # 5. Per-aspect unbiased mean off-diagonal pairwise cosine coherence (O(L D), permutation-invariant!)
    # sum_{i != j} w_i w_j <v_i, v_j> = ||sum_i w_i v_i||^2 - sum_i w_i^2 ||v_i||^2
    w_sum_vec = torch.einsum("bl,blad->bad", w_norm, ha_u)  # (B, M, D)
    sq_norm_sum = (w_sum_vec * w_sum_vec).sum(dim=-1)       # (B, M)
    item_sq = (ha_u * ha_u).sum(dim=-1)                     # (B, L, M)
    diag_term = torch.einsum("bl,blm->bm", w_norm * w_norm, item_sq)  # (B, M)
    denom_off = (1.0 - (w_norm * w_norm).sum(dim=-1)).clamp_min(1e-6).unsqueeze(-1)  # (B, 1)
    coh_raw = ((sq_norm_sum - diag_term) / denom_off).clamp(-1.0, 1.0)
    aspect_coherence = torch.where((n_valid >= 2.0).unsqueeze(-1), coh_raw, torch.zeros_like(coh_raw))

    return UserHistoryStats(
        log1p_len=log1p_len,
        spectral_entropy=spectral_entropy,
        eff_artists=eff_artists,
        mean_p_vocal=mean_p_vocal,
        drift_u=drift_u,
        aspect_coherence=aspect_coherence,
    )


class _SetAttentionBlock(nn.Module):
    """Pre-RMSNorm permutation-equivariant Multihead Self-Attention + SwiGLU block (zero pos encodings)."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, *, dropout: float = 0.0):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.ln1 = RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))

        self.ln2 = RMSNorm(self.d_model)
        self.ff = SwiGLUConformerFFN(self.d_model, int(ffn_dim), dropout=float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.reshape(B, S, H, Dh)).transpose(1, 2)
        k = self.k_norm(k.reshape(B, S, H, Dh)).transpose(1, 2)
        v = v.reshape(B, S, H, Dh).transpose(1, 2)
        scores = torch.matmul(q.float() * self.scale, k.float().transpose(-2, -1))
        attn = self.drop(torch.softmax(scores, dim=-1).to(dtype=v.dtype))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.out_proj(out)
        x = x + self.ff(self.ln2(x))
        return x


class _PoolingByMultiheadAttention(nn.Module):
    """Permutation-invariant PMA seed cross-attention over masked variable-length history sets."""

    def __init__(self, d_set: int, n_seeds: int, n_heads: int, *, dropout: float = 0.0):
        super().__init__()
        self.d_set = int(d_set)
        self.n_seeds = int(n_seeds)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_set // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.seeds = nn.Parameter(torch.randn(1, self.n_seeds, self.d_set) * (1.0 / math.sqrt(float(self.d_set))))
        self.ln_k = RMSNorm(self.d_set)
        self.q_proj = nn.Linear(self.d_set, self.d_set, bias=False)
        self.k_proj = nn.Linear(self.d_set, self.d_set, bias=False)
        self.v_proj = nn.Linear(self.d_set, self.d_set, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_set, self.d_set, bias=False)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, items: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Pool `(B, L, d_set)` with boolean `mask: (B, L)` into `(B, d_set)` permutation-invariantly."""
        B, L, D = items.shape
        H, Dh = self.n_heads, self.head_dim
        Q = self.n_seeds
        m = mask.to(device=items.device, dtype=torch.bool)
        has_any = m.any(dim=-1)
        m_safe = m.clone()
        k0 = torch.zeros_like(m_safe)
        k0[:, 0] = ~has_any
        m_safe = m_safe | k0

        h = self.ln_k(torch.where(m.unsqueeze(-1), items, torch.zeros_like(items)))
        q = self.q_norm(self.q_proj(self.seeds.to(dtype=h.dtype)).reshape(1, Q, H, Dh).transpose(1, 2)).expand(B, H, Q, Dh)
        k = self.k_norm(self.k_proj(h).reshape(B, L, H, Dh).transpose(1, 2))
        v = self.v_proj(h).reshape(B, L, H, Dh).transpose(1, 2)

        scores = torch.matmul(q.float() * self.scale, k.float().transpose(-2, -1))
        scores = scores.masked_fill(~m_safe[:, None, None, :], -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1).to(dtype=v.dtype))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, Q, D)
        pooled = self.out_proj(ctx).mean(dim=1)
        return torch.where(has_any.unsqueeze(-1), pooled, torch.zeros_like(pooled))


class Profile2MetricHypernet(nn.Module):
    """Permutation-invariant Set-Transformer (~1M params) mapping user profile stats to per-user Ridge metrics."""

    def __init__(self, cfg: Profile2MetricConfig | None = None):
        super().__init__()
        self.cfg = cfg or Profile2MetricConfig.base()
        c = self.cfg
        self.n_aspects = int(c.n_aspects)
        self.d_aspect = int(c.d_aspect)
        self.rank = int(c.rank)

        # Global 5 stats + per-aspect coherence (1) -> per-aspect token embedding
        self.global_stats_proj = nn.Sequential(
            nn.Linear(5 + self.n_aspects, c.d_model),
            RMSNorm(c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.aspect_token_in = nn.Linear(6, c.d_model)
        self.aspect_id_emb = nn.Parameter(
            torch.randn(1, self.n_aspects, c.d_model) * (1.0 / math.sqrt(float(c.d_model)))
        )
        self.profile_token = nn.Parameter(
            torch.randn(1, 1, c.d_model) * (1.0 / math.sqrt(float(c.d_model)))
        )

        # Optional permutation-invariant PMA item-set branch
        self.use_item_pma = bool(c.use_item_pma)
        if self.use_item_pma:
            self.item_in_proj = nn.Linear(self.n_aspects * self.d_aspect, c.d_item_set, bias=False)
            self.item_pma = _PoolingByMultiheadAttention(
                c.d_item_set, c.n_pma_seeds, c.n_heads, dropout=c.dropout
            )
            self.pma_to_model = nn.Linear(c.d_item_set, c.d_model, bias=False)
        else:
            self.item_in_proj = None
            self.item_pma = None
            self.pma_to_model = None

        # Permutation-equivariant Set-Transformer over [PROFILE, asp_0, ..., asp_{M_a-1}]
        self.blocks = nn.ModuleList([
            _SetAttentionBlock(c.d_model, c.n_heads, c.ffn_dim, dropout=c.dropout)
            for _ in range(int(c.n_layers))
        ])
        self.out_norm = RMSNorm(c.d_model)

        # Zero-initialized scalar hyperparameter delta heads => exact step-0 parity with closed-form Ridge!
        self.lam_head = nn.Linear(c.d_model, 1)
        self.bg_head = nn.Linear(c.d_model, 1)
        self.g_head = nn.Linear(c.d_model, 1)
        self.tau_kra_head = nn.Linear(c.d_model, 1)
        for head in (self.lam_head, self.bg_head, self.g_head, self.tau_kra_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        # Factorized per-aspect low-rank metric generator U_{u,a} in R^{D_a x r} (~557k params at base)
        # Non-zero init on U so delta_a receives live non-zero step-0 gradients while M = I + tanh(0) U U^T == I!
        self.u_bottle = nn.Linear(c.d_model, c.u_hidden_dim)
        self.u_act = nn.SiLU()
        self.u_aspect_weights = nn.Parameter(
            torch.randn(self.n_aspects, c.u_hidden_dim, self.d_aspect * self.rank)
            * (1.0 / math.sqrt(float(c.u_hidden_dim * self.d_aspect)))
        )
        # Zero-init delta_a => M_{u,a} = I + tanh(0) U U^T = I identically at step 0!
        self.delta_a = nn.Parameter(torch.zeros(self.n_aspects, dtype=torch.float32))

        base_g = (
            torch.tensor(c.base_aspect_weights, dtype=torch.float32)
            if c.base_aspect_weights is not None
            else torch.ones(self.n_aspects, dtype=torch.float32)
        )
        base_g = base_g / base_g.sum()
        self.register_buffer("base_g_log", torch.log(base_g.clamp_min(1e-8)))

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward_from_stats(
        self,
        stats: UserHistoryStats,
        *,
        pma_ctx: torch.Tensor | None = None,
        fail_on_nonfinite: bool = True,
    ) -> Profile2MetricOutput:
        """Predict `(lam, bg, g, tau_kra, U, delta_a)` strictly from `UserHistoryStats` (+ optional PMA context)."""
        c = self.cfg
        z_vec = stats.as_vector()  # (B, 5 + M_a)
        if fail_on_nonfinite:
            _assert_finite_tensor(z_vec, "user_history_stats")
        B = z_vec.shape[0]
        device = z_vec.device

        global_5 = z_vec[:, :5]  # (B, 5)
        coh = z_vec[:, 5:]       # (B, M_a)
        if coh.shape[1] != self.n_aspects:
            raise ValueError(f"aspect_coherence dim {coh.shape[1]} != n_aspects={self.n_aspects}")

        # Build [PROFILE, asp_0 .. asp_{M_a-1}] token sequence
        prof_tok = self.profile_token.expand(B, 1, -1) + self.global_stats_proj(z_vec).unsqueeze(1)
        if pma_ctx is not None and self.pma_to_model is not None:
            prof_tok = prof_tok + self.pma_to_model(pma_ctx).unsqueeze(1)

        asp_in = torch.cat(
            [global_5.unsqueeze(1).expand(B, self.n_aspects, 5), coh.unsqueeze(-1)],
            dim=-1,
        )  # (B, M_a, 6)
        asp_toks = self.aspect_token_in(asp_in) + self.aspect_id_emb.expand(B, -1, -1)

        seq = torch.cat([prof_tok, asp_toks], dim=1)  # (B, 1 + M_a, d_model)
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.out_norm(seq)

        h_prof = seq[:, 0, :]    # (B, d_model)
        h_asp = seq[:, 1:, :]    # (B, M_a, d_model)

        # Multiplicative bounded Ridge hyperparameters (exact base_* at step 0!)
        d_lam = 3.0 * torch.tanh(self.lam_head(h_asp).squeeze(-1).float() / 3.0)
        lam = (float(c.base_lam) * torch.exp(d_lam)).clamp(float(c.min_lam), float(c.max_lam))

        d_bg = 2.5 * torch.tanh(self.bg_head(h_asp).squeeze(-1).float() / 2.5)
        bg = (float(c.base_bg) * torch.exp(d_bg)).clamp(float(c.min_bg), float(c.max_bg))

        g_logits = self.base_g_log.to(device=device, dtype=torch.float32).unsqueeze(0) + self.g_head(h_asp).squeeze(-1).float()
        g = torch.softmax(g_logits, dim=-1)

        d_tau = 2.5 * torch.tanh(self.tau_kra_head(h_prof).squeeze(-1).float() / 2.5)
        tau_kra = (float(c.base_tau_kra) * torch.exp(d_tau)).clamp(float(c.min_tau_kra), float(c.max_tau_kra))

        # Bounded low-rank metric factors U_{u,a} in R^{D_a x r}: ||U||_F < u_max_norm < 1 => strictly SPD!
        u_hid = self.u_act(self.u_bottle(h_asp))  # (B, M_a, u_hidden)
        u_raw = torch.einsum("bah,ahk->bak", u_hid.float(), self.u_aspect_weights.float())
        u_raw = u_raw.reshape(B, self.n_aspects, self.d_aspect, self.rank)
        frob_sq = (u_raw * u_raw).sum(dim=(-2, -1), keepdim=True)
        u_max = float(c.u_max_norm)
        u_bounded = u_raw / torch.sqrt(1.0 + frob_sq / (u_max * u_max))

        # Smooth drift-conditioned KRA gate in [0, 1] (FM-6: leave full history intact when drift_u is small)
        kra_gate = torch.sigmoid(
            float(c.kra_drift_slope) * (stats.drift_u.float() - float(c.kra_drift_threshold))
        )

        return Profile2MetricOutput(
            lam=lam,
            bg=bg,
            g=g,
            tau_kra=tau_kra,
            U=u_bounded,
            delta_a=self.delta_a,
            kra_gate=kra_gate,
            stats=stats,
        )

    def forward(
        self,
        hist_aspects: torch.Tensor,
        hist_mask: torch.Tensor,
        *,
        hist_weights: torch.Tensor | None = None,
        hist_artist_ids: torch.Tensor | None = None,
        hist_p_vocal: torch.Tensor | None = None,
        hist_timestamps: torch.Tensor | None = None,
        fail_on_nonfinite: bool = True,
    ) -> Profile2MetricOutput:
        """Compute history stats + optional permutation-invariant PMA set summary and emit per-user Ridge metrics."""
        stats = compute_user_history_stats(
            hist_aspects,
            hist_mask,
            hist_weights=hist_weights,
            hist_artist_ids=hist_artist_ids,
            hist_p_vocal=hist_p_vocal,
            hist_timestamps=hist_timestamps,
            fail_on_nonfinite=fail_on_nonfinite,
        )
        pma_ctx: torch.Tensor | None = None
        if self.use_item_pma and self.item_in_proj is not None and self.item_pma is not None:
            B, L, M, D = hist_aspects.shape
            hm = hist_mask.to(device=hist_aspects.device, dtype=torch.bool)
            ha = torch.where(
                hm[:, :, None, None],
                torch.nan_to_num(hist_aspects.float(), nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros((B, L, M, D), device=hist_aspects.device, dtype=torch.float32),
            )
            item_toks = self.item_in_proj(ha.reshape(B, L, M * D))
            pma_ctx = self.item_pma(item_toks, hm)
        return self.forward_from_stats(stats, pma_ctx=pma_ctx, fail_on_nonfinite=fail_on_nonfinite)


def solve_profile2metric_ridge(
    hist_aspects: torch.Tensor,
    hist_weights: torch.Tensor,
    hist_mask: torch.Tensor,
    cand_aspects: torch.Tensor,
    metric_out: Profile2MetricOutput,
    *,
    bg_gram: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable per-user, per-aspect Ridge solver under `Profile2Metric` outputs.

    Solves for each user `u` and aspect `a`:
        A_{u,a} = X_{u,a}^T diag(w_u) X_{u,a} + (bg_{u,a} * L_u) * G_a + lam_{u,a} * M_{u,a}
        w*_{u,a} = A_{u,a}^{-1} X_{u,a}^T w_u
        score(u, c) = sum_a g_{u,a} * <e_{c,a}, w*_{u,a}>

    At step 0 (`delta_a = 0`, `lam = base_lam`, `bg = base_bg`, `g = base_g`), matches closed-form
    isotropic Ridge identically (`max_abs_diff < 1e-6`).
    Returns `(scores: (B, C), weights: (B, M_a, D_a))`.
    """
    B, L, M, D = hist_aspects.shape
    device = hist_aspects.device
    hm = hist_mask.to(device=device, dtype=torch.bool)
    ha = torch.where(hm[:, :, None, None], hist_aspects.float(), torch.zeros_like(hist_aspects, dtype=torch.float32))
    w = torch.where(hm, hist_weights.float().clamp_min(0.0), torch.zeros_like(hist_weights, dtype=torch.float32))
    L_u = hm.float().sum(dim=-1).clamp_min(1.0)  # (B,)

    # Normalize weights to mean 1 over valid items (matching unified_v3.py convention)
    w_mean = w.sum(dim=-1, keepdim=True) / L_u.unsqueeze(-1)
    wr = torch.where(hm, w / (w_mean + 1e-8), torch.zeros_like(w))

    Hw = ha * wr[:, :, None, None]  # (B, L, M, D)
    A = torch.einsum("blai,blaj->baij", Hw, ha)  # (B, M, D, D)
    if bg_gram is not None:
        G = bg_gram.to(device=device, dtype=torch.float32)
        if G.ndim == 3:
            G = G.unsqueeze(0)  # (1, M, D, D)
        A = A + (metric_out.bg.float() * L_u[:, None])[:, :, None, None] * G

    M_mat = metric_out.metric_matrices()  # (B, M, D, D) strictly SPD!
    A = A + metric_out.lam.float()[:, :, None, None] * M_mat
    A = 0.5 * (A + A.transpose(-1, -2))
    rhs = Hw.sum(dim=1).unsqueeze(-1)  # (B, M, D, 1)

    L_chol = torch.linalg.cholesky(A)
    w_star = torch.cholesky_solve(rhs, L_chol).squeeze(-1)  # (B, M, D)

    c_asp = cand_aspects.to(device=device, dtype=torch.float32)
    if c_asp.ndim == 3:
        # Shared catalog (C, M, D)
        per_asp = torch.einsum("bmd,cmd->bcm", w_star, c_asp)
    elif c_asp.ndim == 4:
        # Per-user candidates (B, C, M, D)
        per_asp = torch.einsum("bmd,bcmd->bcm", w_star, c_asp)
    else:
        raise ValueError(f"cand_aspects must be 3D or 4D, got shape {tuple(c_asp.shape)}")

    scores = torch.einsum("bm,bcm->bc", metric_out.g.float(), per_asp)
    return scores, w_star


def solve_drift_gated_kra_ridge(
    emb: np.ndarray,
    event_indices: np.ndarray,
    event_timestamps: np.ndarray,
    *,
    tau_kra_days: float,
    kra_gate: float,
    lam: float = 10.0,
    bg: float = 3.0,
    event_weights: np.ndarray | None = None,
    prec_mat: np.ndarray | None = None,
    eb_mix: float = 0.0,
    bg_gram: np.ndarray | None = None,
) -> np.ndarray:
    """Blend static long-term Ridge with drift-gated `solve_kra_temporal_ridge` (`phase8_wave2.py:1056`).

    When `kra_gate -> 0` (stationary cold-discovery user), preserves full long-term history;
    when `kra_gate -> 1` (drifting session user), smoothly activates `tau_kra_days` forgetting.
    """
    gate = float(np.clip(kra_gate, 0.0, 1.0))
    # Static floor = 1.0 - 0.85 * gate smoothly interpolates from full-history Ridge (gate=0) to KRA (gate=1)
    eff_static_floor = 1.0 - 0.85 * gate
    return solve_kra_temporal_ridge(
        emb,
        event_indices,
        event_timestamps,
        event_weights=event_weights,
        prec_mat=prec_mat,
        eb_mix=eb_mix,
        lam=lam,
        bg_gram=bg_gram,
        bg=bg,
        half_life_days=float(tau_kra_days),
        shift_forget_gamma=0.35 * gate,
        static_floor=eff_static_floor,
    )
