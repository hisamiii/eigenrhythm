"""Exp 5: Multi-Resolution Full-Length (`2-5m`) `SongFormer-AggNet-V4` (`S_max=16`) & Losses.

Upgrades `EncoderV3`'s `SongStructureAggNet` (`S_max=6`, 90s cap) to full-song `S_max=16` (`240s`):
  1. Decoupled preview-invariant core (`z_core`) and coverage-gated macro-structure arc (`z_arc`):
         z_song = L2Norm(z_core + I[W > 2] * beta(W) * z_arc)
     where `z_core` is strictly bag/position-free and duration-free (`W <= 2` => `z_song == z_core`
     identically, preventing the `0.909` full-vs-preview domain shortcut!).
  2. Dedicated `0-15s` intro hook readout `v_intro_hook` from chronological slot `h[:, 0]`.
  3. Static-shape XLA-safe losses:
       - DINO-A preview-to-full `z_core` parity (delegates to `encoder_v3.losses.compute_preview_parity_dino_loss`)
       - Multi-kernel RBF MMD duration-invariance penalty on `z_core` (`W > 2` vs `W <= 2`)
       - `compute_intra_track_spread_loss`: SmoothL1 chunk-dispersion matching + relational chunk-sim KL
         (cures `v2.3`'s `4.55x` intra-track chunk jitter)
       - Optional `SongFormer` functional section boundary auxiliary loss (`intro, verse, chorus, bridge, inst, outro`).

Single source of truth: reuses `mask_mix_db_from_dynamics` (`dynamics[:, 8] == mix_db`),
`compute_relative_window_positions`, `_MaskedAggTransformerBlock`, `_safe_l2_normalize`,
`compute_preview_parity_dino_loss`, and `RMSNorm` directly from `encoder_v1`/`encoder_v3`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.encoder_v1.model import RMSNorm
from eigenrhythm.encoder_v3.config import TASTE_DIRECT_ASPECT_INDEX
from eigenrhythm.encoder_v3.losses import compute_preview_parity_dino_loss
from eigenrhythm.encoder_v3.model import (
    _MaskedAggTransformerBlock,
    _safe_l2_normalize,
    compute_relative_window_positions,
    mask_mix_db_from_dynamics,
)


def _assert_finite_valid(x: torch.Tensor, mask: torch.Tensor | None, name: str) -> None:
    if mask is None:
        if x.numel() > 0 and not bool(torch.isfinite(x).all().item()):
            raise ValueError(f"FAIL-CLOSED: non-finite (NaN/Inf) values detected in `{name}`")
        return
    m = mask.to(device=x.device, dtype=torch.bool)
    if bool(m.any().item()) and not bool(torch.isfinite(x[m]).all().item()):
        raise ValueError(f"FAIL-CLOSED: non-finite (NaN/Inf) values detected in valid entries of `{name}`")


@dataclass
class SongFormerAggNetV4Config:
    """Configuration for `SongFormerAggNetV4` (`S_max=16` = `240s` full-song coverage)."""

    n_aspects: int = 8
    d_aspect: int = 256
    dynamics_dim: int = 16
    max_windows: int = 16
    preview_crop_windows: int = 2

    agg_d_model: int = 512
    agg_n_layers: int = 2
    agg_n_heads: int = 8
    agg_ffn_dim: int = 1024
    agg_dropout: float = 0.0
    n_arc_tokens: int = 4
    n_section_classes: int = 6

    agg_layer_scale_init: float = 0.08
    core_res_gate_init: float = 0.05
    beta_arc_max: float = 0.35
    beta_w_tau: float = 4.0
    beta_init_logit: float = -1.5

    def __post_init__(self) -> None:
        if self.n_aspects < 1 or self.d_aspect < 8:
            raise ValueError(f"Invalid n_aspects={self.n_aspects}, d_aspect={self.d_aspect}")
        if self.max_windows < 3:
            raise ValueError(f"SongFormerAggNetV4 requires max_windows >= 3 (default 16), got {self.max_windows}")
        if not (1 <= self.preview_crop_windows < self.max_windows):
            raise ValueError(
                f"preview_crop_windows={self.preview_crop_windows} must lie in [1, max_windows-1={self.max_windows - 1}]"
            )
        if self.agg_d_model % self.agg_n_heads != 0:
            raise ValueError(f"agg_d_model={self.agg_d_model} not divisible by agg_n_heads={self.agg_n_heads}")
        if self.n_arc_tokens < 1 or self.n_section_classes < 2:
            raise ValueError("n_arc_tokens >= 1 and n_section_classes >= 2 required")
        if not (0.0 < float(self.beta_arc_max) <= 1.0):
            raise ValueError(f"beta_arc_max must be in (0, 1], got {self.beta_arc_max}")
        if float(self.beta_w_tau) <= 0.0:
            raise ValueError(f"beta_w_tau must be > 0, got {self.beta_w_tau}")

    @classmethod
    def base(cls, **overrides: Any) -> SongFormerAggNetV4Config:
        return cls(**overrides)

    @classmethod
    def tiny(cls, **overrides: Any) -> SongFormerAggNetV4Config:
        params: dict[str, Any] = dict(
            n_aspects=8,
            d_aspect=32,
            dynamics_dim=16,
            max_windows=16,
            preview_crop_windows=2,
            agg_d_model=64,
            agg_n_layers=2,
            agg_n_heads=4,
            agg_ffn_dim=128,
            n_arc_tokens=4,
            n_section_classes=6,
        )
        params.update(overrides)
        return cls(**params)


@dataclass
class SongFormerV4LossOutput:
    total: torch.Tensor
    dino_core_parity: torch.Tensor
    mmd_duration_inv: torch.Tensor
    spread_match: torch.Tensor
    spread_rel_kl: torch.Tensor
    section_boundary: torch.Tensor
    mean_chunk_spread: torch.Tensor


class SongFormerAggNetV4(nn.Module):
    """Decoupled `S_max=16` (`240s`) full-song aggregator with `z_core + I[W>2]*beta(W)*z_arc` & `0-15s` intro hook."""

    def __init__(self, cfg: SongFormerAggNetV4Config | None = None):
        super().__init__()
        self.cfg = cfg or SongFormerAggNetV4Config.base()
        c = self.cfg
        self.n_aspects = int(c.n_aspects)
        self.d_aspect = int(c.d_aspect)
        self.d_agg = int(c.agg_d_model)
        self.n_arc_tokens = int(c.n_arc_tokens)
        self.n_heads = int(c.agg_n_heads)
        self.head_dim = self.d_agg // self.n_heads

        in_dim = self.n_aspects * self.d_aspect + int(c.dynamics_dim)

        # --- Stream A: Strictly Position-Free, Duration-Free Core Stream (`z_core`) ---
        self.core_in_norm = RMSNorm(in_dim)
        self.core_in_proj = nn.Linear(in_dim, self.d_agg, bias=False)
        self.core_mlp = nn.Sequential(
            RMSNorm(self.d_agg),
            nn.Linear(self.d_agg, self.d_agg),
            nn.SiLU(),
            nn.Linear(self.d_agg, self.d_agg),
        )
        # Bag-attention scorer (depends ONLY on individual window content -> 0 duration/pos leak!)
        self.core_weight_scorer = nn.Sequential(
            RMSNorm(self.d_agg),
            nn.Linear(self.d_agg, self.d_agg // 4),
            nn.SiLU(),
            nn.Linear(self.d_agg // 4, 1),
        )
        nn.init.normal_(self.core_weight_scorer[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.core_weight_scorer[-1].bias)

        self.core_delta_proj = nn.Linear(self.d_agg, self.n_aspects * self.d_aspect, bias=False)
        self.core_gate = nn.Parameter(
            torch.full((self.n_aspects, 1), float(c.core_res_gate_init), dtype=torch.float32)
        )

        # --- Stream B: Chronological Macro-Structure Arc Stream (`z_arc`, `arc_tokens`, `v_intro_hook`) ---
        self.arc_in_norm = RMSNorm(in_dim)
        self.arc_in_proj = nn.Linear(in_dim, self.d_agg, bias=False)
        self.pos_mlp = nn.Sequential(
            nn.Linear(7, self.d_agg // 2),
            nn.SiLU(),
            nn.Linear(self.d_agg // 2, self.d_agg),
        )
        self.dur_mlp = nn.Sequential(
            nn.Linear(2, self.d_agg // 2),
            nn.SiLU(),
            nn.Linear(self.d_agg // 2, self.d_agg),
        )
        self.blocks = nn.ModuleList([
            _MaskedAggTransformerBlock(
                self.d_agg,
                self.n_heads,
                c.agg_ffn_dim,
                dropout=c.agg_dropout,
                layer_scale_init=c.agg_layer_scale_init,
            )
            for _ in range(int(c.agg_n_layers))
        ])
        self.arc_out_norm = RMSNorm(self.d_agg)

        self.arc_asym_scorer = nn.Sequential(
            RMSNorm(self.d_agg),
            nn.Linear(self.d_agg, self.d_agg // 4),
            nn.SiLU(),
            nn.Linear(self.d_agg // 4, 1),
        )
        nn.init.normal_(self.arc_asym_scorer[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.arc_asym_scorer[-1].bias)

        self.arc_delta_proj = nn.Linear(self.d_agg, self.n_aspects * self.d_aspect, bias=False)
        # Per-aspect learned coverage scale logit for beta(W)
        self.beta_arc_logit = nn.Parameter(
            torch.full((self.n_aspects, 1), float(c.beta_init_logit), dtype=torch.float32)
        )

        # Dedicated 0-15s intro hook readout directly from h[:, 0]
        self.intro_hook_norm = RMSNorm(self.d_agg)
        self.intro_hook_proj = nn.Linear(self.d_agg, self.d_aspect, bias=False)

        # K_s = 4 structural arc cross-attention queries (intro, body, peak, outro)
        self.arc_queries = nn.Parameter(
            torch.randn(self.n_arc_tokens, self.d_agg) * (1.0 / math.sqrt(float(self.d_agg)))
        )
        self.arc_q_norm = RMSNorm(self.head_dim)
        self.arc_k_norm = RMSNorm(self.head_dim)
        self.arc_q_proj = nn.Linear(self.d_agg, self.d_agg, bias=False)
        self.arc_k_proj = nn.Linear(self.d_agg, self.d_agg, bias=False)
        self.arc_v_proj = nn.Linear(self.d_agg, self.d_agg, bias=False)
        self.arc_out_proj = nn.Linear(self.d_agg, self.d_aspect, bias=False)

        # Optional SongFormer functional segment boundary classifier (per window)
        self.section_head = nn.Linear(self.d_agg, int(c.n_section_classes))

    def compute_beta_w(self, valid_cnt_1d: torch.Tensor) -> torch.Tensor:
        """Compute coverage-gated `I[W > 2] * beta(W)` of shape `(B, M_a, 1)` (exact 0 for `W <= 2`)."""
        c = self.cfg
        excess = (valid_cnt_1d.float() - float(c.preview_crop_windows)).clamp_min(0.0)
        is_full = (valid_cnt_1d > float(c.preview_crop_windows)).float()
        cov_ramp = 1.0 - torch.exp(-excess / float(c.beta_w_tau))
        aspect_scale = float(c.beta_arc_max) * torch.sigmoid(self.beta_arc_logit.float())  # (M_a, 1)
        return (is_full * cov_ramp)[:, None, None] * aspect_scale.unsqueeze(0)  # (B, M_a, 1)

    def forward(
        self,
        chunk_aspects: torch.Tensor,
        chunk_dynamics: torch.Tensor,
        window_mask: torch.Tensor,
        *,
        rel_pos: torch.Tensor | None = None,
        duration_sec: torch.Tensor | None = None,
        zero_taste_direct: bool = False,
        return_section_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Aggregate `(B, S, M_a, D_a)` (any static `S` up to `S_max=16`) into decoupled song embeddings."""
        if chunk_aspects.ndim != 4:
            raise ValueError(f"chunk_aspects must have shape (B, S, M_a, D_a), got {tuple(chunk_aspects.shape)}")
        B, S, M, Da = chunk_aspects.shape
        if M != self.n_aspects or Da != self.d_aspect:
            raise ValueError(
                f"Expected (M_a={self.n_aspects}, D_a={self.d_aspect}), got ({M}, {Da})"
            )
        device = chunk_aspects.device
        dtype = chunk_aspects.dtype
        wm = window_mask.to(device=device, dtype=torch.bool)
        if tuple(wm.shape) != (B, S):
            raise ValueError(f"window_mask shape {tuple(wm.shape)} != {(B, S)}")

        # Sanitize padded slots BEFORE any linear/norm so NaN in masked windows cannot poison grads
        ca = torch.where(wm[:, :, None, None], chunk_aspects, torch.zeros_like(chunk_aspects))
        cd = torch.where(wm[:, :, None], chunk_dynamics, torch.zeros_like(chunk_dynamics))
        ca = torch.nan_to_num(ca, nan=0.0, posinf=0.0, neginf=0.0)
        cd = torch.nan_to_num(cd, nan=0.0, posinf=0.0, neginf=0.0)
        # Mandatory feature contract: zero out dynamics[:, 8] (mix_db) before consumption
        cd_nomix = mask_mix_db_from_dynamics(cd)

        valid_cnt_1d = wm.float().sum(dim=-1)  # (B,)
        has_any = wm.any(dim=-1)               # (B,)
        wm_safe = wm.clone()
        k0_guard = torch.zeros_like(wm_safe)
        k0_guard[:, 0] = ~has_any
        wm_safe = wm_safe | k0_guard

        flat_in = torch.cat([ca.reshape(B, S, M * Da), cd_nomix * (1.0 / math.sqrt(512.0))], dim=-1)

        # --- Stream A: Preview-Invariant Bag Core (`z_core`) ---
        hc = self.core_in_proj(self.core_in_norm(flat_in))
        hc = (hc + self.core_mlp(hc)).masked_fill(~wm.unsqueeze(-1), 0.0)

        core_logits = self.core_weight_scorer(hc).squeeze(-1).float()
        core_logits = core_logits.masked_fill(~wm_safe, -1e4)
        w_core_raw = torch.softmax(core_logits, dim=-1) * wm.float()
        w_core = w_core_raw / w_core_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # (B, S)

        base_core = _safe_l2_normalize((ca.float() * w_core[:, :, None, None]).sum(dim=1), dim=-1)
        pooled_hc = (hc.float() * w_core[:, :, None]).sum(dim=1).to(dtype=dtype)
        delta_core = _safe_l2_normalize(self.core_delta_proj(pooled_hc).reshape(B, M, Da).float(), dim=-1)
        c_gate = torch.tanh(self.core_gate.float()).unsqueeze(0)  # (1, M, 1)
        z_core = _safe_l2_normalize(base_core + c_gate * delta_core, dim=-1)
        z_core = torch.where(has_any[:, None, None], z_core, torch.zeros_like(z_core))

        # --- Stream B: Chronological Macro-Structure Arc (`z_arc`, `v_intro_hook`, `arc_tokens`) ---
        if rel_pos is None:
            rp = compute_relative_window_positions(wm)
        else:
            rp = torch.where(wm, rel_pos.to(device=device, dtype=torch.float32), torch.zeros((B, S), device=device))
            rp = torch.nan_to_num(rp, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        if duration_sec is None:
            dur = valid_cnt_1d.clamp_min(1.0) * 15.0
        else:
            dur = torch.nan_to_num(
                duration_sec.to(device=device, dtype=torch.float32), nan=30.0, posinf=600.0, neginf=15.0
            ).clamp(1.0, 3600.0)

        ha = self.arc_in_proj(self.arc_in_norm(flat_in))
        ang1 = rp * math.pi
        ang2 = rp * (2.0 * math.pi)
        ang4 = rp * (4.0 * math.pi)
        pos_feats = torch.stack(
            [rp, torch.sin(ang1), torch.cos(ang1), torch.sin(ang2), torch.cos(ang2), torch.sin(ang4), torch.cos(ang4)],
            dim=-1,
        ).to(dtype=dtype)
        dur_feats = torch.stack(
            [torch.log1p(dur / 60.0), (dur / 240.0).clamp(0.0, 2.0)],
            dim=-1,
        ).to(dtype=dtype)
        use_dur = (valid_cnt_1d > float(self.cfg.preview_crop_windows)).to(dtype=dtype)[:, None, None]
        ha = ha + self.pos_mlp(pos_feats) + use_dur * self.dur_mlp(dur_feats).unsqueeze(1)
        ha = ha.masked_fill(~wm.unsqueeze(-1), 0.0)

        for blk in self.blocks:
            ha = blk(ha, wm)
        h = self.arc_out_norm(ha).masked_fill(~wm.unsqueeze(-1), 0.0)  # (B, S, d_agg)

        # Dedicated 0-15s intro hook readout directly from h[:, 0]
        intro_valid = wm[:, 0]
        v_intro_hook = _safe_l2_normalize(self.intro_hook_proj(self.intro_hook_norm(h[:, 0])), dim=-1)
        v_intro_hook = torch.where(intro_valid[:, None], v_intro_hook, torch.zeros_like(v_intro_hook))

        # Section-asymmetry arc pooling -> z_arc
        arc_logits = self.arc_asym_scorer(h).squeeze(-1).float().masked_fill(~wm_safe, -1e4)
        w_arc_raw = torch.softmax(arc_logits, dim=-1) * wm.float()
        w_arc = w_arc_raw / w_arc_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooled_h = (h.float() * w_arc[:, :, None]).sum(dim=1).to(dtype=dtype)
        z_arc = _safe_l2_normalize(self.arc_delta_proj(pooled_h).reshape(B, M, Da).float(), dim=-1)
        z_arc = torch.where(has_any[:, None, None], z_arc, torch.zeros_like(z_arc))

        # Exact decoupled composition: z_song = L2Norm(z_core + I[W > 2] * beta(W) * z_arc)
        # Use static-shape torch.where so W <= 2 returns bit-for-bit identical z_core (zero re-norm drift!)
        beta_w = self.compute_beta_w(valid_cnt_1d)  # (B, M, 1) exact 0.0 when W <= 2!
        is_full_m = (valid_cnt_1d > float(self.cfg.preview_crop_windows))[:, None, None]
        z_song_full = _safe_l2_normalize(z_core + beta_w * z_arc, dim=-1)
        z_song = torch.where(is_full_m, z_song_full, z_core)
        z_song = torch.where(has_any[:, None, None], z_song, torch.zeros_like(z_song))

        if zero_taste_direct and M > TASTE_DIRECT_ASPECT_INDEX:
            mask_td = torch.ones((1, M, 1), device=device, dtype=torch.float32)
            mask_td[:, TASTE_DIRECT_ASPECT_INDEX, :] = 0.0
            z_core = z_core * mask_td
            z_arc = z_arc * mask_td
            z_song = z_song * mask_td

        # K_s = 4 learned structural arc tokens via cross-attention over h
        H_n, Dh = self.n_heads, self.head_dim
        Q = self.n_arc_tokens
        q = self.arc_q_proj(self.arc_queries.to(dtype=dtype)).reshape(1, Q, H_n, Dh).permute(0, 2, 1, 3)
        q = self.arc_q_norm(q).expand(B, H_n, Q, Dh)
        k = self.arc_k_norm(self.arc_k_proj(h).reshape(B, S, H_n, Dh).permute(0, 2, 1, 3))
        v = self.arc_v_proj(h).reshape(B, S, H_n, Dh).permute(0, 2, 1, 3)
        arc_scores = torch.matmul(q.float() * (1.0 / math.sqrt(float(Dh))), k.float().transpose(-2, -1))
        arc_scores = arc_scores.masked_fill(~wm_safe[:, None, None, :], -1e4)
        arc_w = torch.softmax(arc_scores, dim=-1).to(dtype=dtype)
        arc_ctx = torch.matmul(arc_w, v).transpose(1, 2).reshape(B, Q, self.d_agg)
        arc_tokens = _safe_l2_normalize(self.arc_out_proj(arc_ctx), dim=-1)
        arc_tokens = torch.where(has_any[:, None, None], arc_tokens, torch.zeros_like(arc_tokens))

        song_dyn = (cd.float() * w_core[:, :, None]).sum(dim=1).to(dtype=dtype)

        out: dict[str, torch.Tensor] = {
            "aspects": z_song.to(dtype=dtype),
            "z_song": z_song.to(dtype=dtype),
            "z_core": z_core.to(dtype=dtype),
            "z_arc": z_arc.to(dtype=dtype),
            "beta_w": beta_w.to(dtype=dtype),
            "v_intro_hook": v_intro_hook.to(dtype=dtype),
            "arc_tokens": arc_tokens.to(dtype=dtype),
            "window_weights": w_core.to(dtype=dtype),
            "arc_window_weights": w_arc.to(dtype=dtype),
            "dynamics_16": song_dyn,
            "rel_pos": rp.to(dtype=dtype),
            "agg_hidden": h,
        }
        if return_section_logits:
            sec_logits = self.section_head(h).masked_fill(~wm.unsqueeze(-1), 0.0)
            out["section_logits"] = sec_logits
        return out


# ---------------------------------------------------------------------------
# Exp 5 Static-Shape XLA-Safe Losses
# ---------------------------------------------------------------------------


def compute_dino_core_parity_loss(
    z_core_crop: torch.Tensor,
    z_core_full: torch.Tensor | None,
    valid_mask: torch.Tensor | None = None,
    *,
    student_temp: float = 0.15,
    teacher_temp: float = 0.07,
) -> torch.Tensor:
    """DINO-A preview-to-full `z_core` parity loss (delegates directly to `encoder_v3.losses`)."""
    return compute_preview_parity_dino_loss(
        z_core_crop,
        z_core_full,
        valid_mask=valid_mask,
        student_temp=student_temp,
        teacher_temp=teacher_temp,
    )


def compute_mmd_duration_invariance_loss(
    z_core_full: torch.Tensor,
    z_core_preview: torch.Tensor,
    *,
    mask_full: torch.Tensor | None = None,
    mask_preview: torch.Tensor | None = None,
    sigmas: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),
    fail_on_nonfinite: bool = False,
) -> torch.Tensor:
    """Static-shape XLA-safe multi-kernel RBF MMD^2 duration-invariance penalty between full (`W>2`) and preview (`W<=2`) `z_core`.

    Returns exact `0.0` when either group is empty or distributions coincide identically.
    """
    device = z_core_full.device
    zero = z_core_full.new_zeros((), dtype=torch.float32)
    Bf = z_core_full.shape[0]
    Bp = z_core_preview.shape[0]
    if Bf == 0 or Bp == 0:
        return zero

    mf = (
        torch.ones((Bf,), device=device, dtype=torch.bool)
        if mask_full is None
        else mask_full.to(device=device, dtype=torch.bool)
    )
    mp = (
        torch.ones((Bp,), device=device, dtype=torch.bool)
        if mask_preview is None
        else mask_preview.to(device=device, dtype=torch.bool)
    )
    if fail_on_nonfinite:
        _assert_finite_valid(z_core_full, mf, "z_core_full")
        _assert_finite_valid(z_core_preview, mp, "z_core_preview")

    xf_raw = z_core_full.reshape(Bf, -1).float()
    xp_raw = z_core_preview.reshape(Bp, -1).float()
    fin_f = torch.isfinite(xf_raw).all(dim=-1)
    fin_p = torch.isfinite(xp_raw).all(dim=-1)
    wf = (mf & fin_f).float()
    wp = (mp & fin_p).float()
    nf = wf.sum()
    np_cnt = wp.sum()

    xf = _safe_l2_normalize(torch.nan_to_num(xf_raw, nan=0.0, posinf=0.0, neginf=0.0), dim=-1)
    xp = _safe_l2_normalize(torch.nan_to_num(xp_raw, nan=0.0, posinf=0.0, neginf=0.0), dim=-1)

    # Pairwise squared Euclidean distances on the unit sphere: ||x - y||^2 = 2 - 2 <x, y>
    d_ff = (2.0 - 2.0 * (xf @ xf.T)).clamp_min(0.0)
    d_pp = (2.0 - 2.0 * (xp @ xp.T)).clamp_min(0.0)
    d_fp = (2.0 - 2.0 * (xf @ xp.T)).clamp_min(0.0)

    w_ff = wf[:, None] * wf[None, :]
    w_pp = wp[:, None] * wp[None, :]
    w_fp = wf[:, None] * wp[None, :]
    den_ff = (nf * nf).clamp_min(1.0)
    den_pp = (np_cnt * np_cnt).clamp_min(1.0)
    den_fp = (nf * np_cnt).clamp_min(1.0)

    mmd_total = zero
    for s in sigmas:
        gamma = 1.0 / max(2.0 * float(s) * float(s), 1e-6)
        k_ff = (torch.exp(-gamma * d_ff) * w_ff).sum() / den_ff
        k_pp = (torch.exp(-gamma * d_pp) * w_pp).sum() / den_pp
        k_fp = (torch.exp(-gamma * d_fp) * w_fp).sum() / den_fp
        mmd_total = mmd_total + (k_ff + k_pp - 2.0 * k_fp).clamp_min(0.0)

    mmd_avg = mmd_total / float(max(len(sigmas), 1))
    both_valid = (nf >= 1.0) & (np_cnt >= 1.0)
    return torch.where(both_valid, mmd_avg, zero)


def compute_chunk_spread(
    chunk_aspects: torch.Tensor,
    window_mask: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-track, per-aspect intra-track RMS chunk spread `Std_w(v_{i,w})` over valid windows.

    Args:
      chunk_aspects: `(B, S, M, D)` or `(B, S, D)` chunk embeddings.
      window_mask: `(B, S)` boolean mask.

    Returns:
      - `spread`: `(B, M)` (or `(B,)`) intra-track dispersion `sqrt(mean_w ||v_w - bar_v||_2^2 + eps)`.
      - `multi_mask`: `(B,)` boolean mask indicating tracks with `>= 2` valid windows.
    """
    was_3d = chunk_aspects.ndim == 3
    x = chunk_aspects.unsqueeze(2) if was_3d else chunk_aspects
    B, S, M, D = x.shape
    wm = window_mask.to(device=x.device, dtype=torch.bool)
    wm_f = wm.float()  # (B, S)
    cnt = wm_f.sum(dim=-1)  # (B,)
    multi_mask = cnt >= 2.0

    xc = torch.where(
        wm[:, :, None, None],
        torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0),
        torch.zeros((B, S, M, D), device=x.device, dtype=torch.float32),
    )
    xu = _safe_l2_normalize(xc, dim=-1) * wm_f[:, :, None, None]  # (B, S, M, D)
    mean_v = xu.sum(dim=1, keepdim=True) / cnt.clamp_min(1.0)[:, None, None, None]  # (B, 1, M, D)
    diff = (xu - mean_v) * wm_f[:, :, None, None]
    sq_dev = (diff * diff).sum(dim=-1)  # (B, S, M)
    var_w = sq_dev.sum(dim=1) / cnt.clamp_min(1.0)[:, None]  # (B, M)
    spread = torch.sqrt(var_w.clamp_min(0.0) + float(eps))
    spread = torch.where(multi_mask[:, None], spread, torch.zeros_like(spread))
    if was_3d:
        return spread.squeeze(-1), multi_mask
    return spread, multi_mask


def compute_intra_track_spread_loss(
    chunk_aspects: torch.Tensor,
    window_mask: torch.Tensor,
    *,
    target_spread: float | torch.Tensor | None = 0.25,
    ref_chunk_aspects: torch.Tensor | None = None,
    rel_kl_weight: float = 0.25,
    temp: float = 0.15,
    smooth_l1_beta: float = 0.05,
    fail_on_nonfinite: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Intra-track chunk spread matching + relational chunk-similarity KL loss (cures `4.55x` chunk jitter).

    Formulation (`docs/V4_FRONTIER_RESEARCH.md` Exp 5):
        L_spread = E_i[ SmoothL1(Std_w(v_{i,w}^{stu}) - tau_spread) ] + rel_kl_weight * L_rel_KL(chunk_sims)

    100% static-shape XLA-safe: tracks with `< 2` valid windows are masked cleanly to zero.
    When `ref_chunk_aspects` is supplied:
      - If `target_spread is None`, uses detached `Std_w(v^{ref})` per-track/per-aspect as `tau_spread`.
      - Computes `L_rel_KL` aligning intra-track pairwise chunk cosine structure between student and reference.
    """
    was_3d = chunk_aspects.ndim == 3
    stu = chunk_aspects.unsqueeze(2) if was_3d else chunk_aspects
    B, S, M, D = stu.shape
    device = stu.device
    zero = stu.new_zeros((), dtype=torch.float32)
    wm = window_mask.to(device=device, dtype=torch.bool)

    if fail_on_nonfinite:
        _assert_finite_valid(stu, wm, "chunk_aspects")
        if ref_chunk_aspects is not None:
            ref_chk = ref_chunk_aspects.unsqueeze(2) if ref_chunk_aspects.ndim == 3 else ref_chunk_aspects
            _assert_finite_valid(ref_chk, wm, "ref_chunk_aspects")

    stu_spread, multi_mask = compute_chunk_spread(stu, wm)  # (B, M), (B,)
    valid_f = multi_mask.float()
    n_multi = valid_f.sum()

    if ref_chunk_aspects is not None:
        ref = ref_chunk_aspects.unsqueeze(2) if ref_chunk_aspects.ndim == 3 else ref_chunk_aspects
        ref_spread, _ = compute_chunk_spread(ref.detach(), wm)
    else:
        ref = None
        ref_spread = None

    if target_spread is None:
        if ref_spread is None:
            raise ValueError("Provide either `target_spread` or `ref_chunk_aspects`")
        tgt = ref_spread.detach()
    elif isinstance(target_spread, torch.Tensor):
        tgt = target_spread.to(device=device, dtype=torch.float32)
        if tgt.ndim == 1 and tgt.shape[0] == M:
            tgt = tgt.unsqueeze(0).expand(B, M)
        elif tgt.ndim == 0:
            tgt = tgt.view(1, 1).expand(B, M)
    else:
        tgt = torch.full((B, M), float(target_spread), device=device, dtype=torch.float32)

    per_item_spread = F.smooth_l1_loss(stu_spread, tgt, reduction="none", beta=float(smooth_l1_beta)).mean(dim=-1)  # (B,)
    l_spread = torch.where(n_multi > 0.0, (per_item_spread * valid_f).sum() / n_multi.clamp_min(1.0), zero)

    # Optional relational chunk-similarity KL over valid off-diagonal window pairs (requires S >= 3)
    l_rel_kl = zero
    if ref is not None and float(rel_kl_weight) > 0.0 and S >= 3:
        stu_u = _safe_l2_normalize(
            torch.where(wm[:, :, None, None], torch.nan_to_num(stu.float(), nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(stu, dtype=torch.float32)),
            dim=-1,
        )
        ref_u = _safe_l2_normalize(
            torch.where(wm[:, :, None, None], torch.nan_to_num(ref.detach().float(), nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(ref, dtype=torch.float32)),
            dim=-1,
        )
        # Pairwise chunk cosine similarity per track & aspect: (B, M, S, S)
        sim_s = torch.einsum("bsmd,btmd->bmst", stu_u, stu_u) / max(float(temp), 1e-3)
        sim_r = torch.einsum("bsmd,btmd->bmst", ref_u, ref_u) / max(float(temp), 1e-3)
        eye = torch.eye(S, device=device, dtype=torch.bool).view(1, 1, S, S)
        pair_ok = wm[:, None, :, None] & wm[:, None, None, :] & (~eye)  # (B, 1, S, S)
        row_has_nbr = pair_ok.any(dim=-1) & (wm.float().sum(dim=-1)[:, None, None] >= 3.0)  # (B, 1, S)
        safe_mask = pair_ok | eye
        log_ps = F.log_softmax(sim_s.masked_fill(~safe_mask, -1e4), dim=-1)
        pr = torch.softmax(sim_r.masked_fill(~safe_mask, -1e4), dim=-1)
        kl_row = (pr * (torch.log(pr.clamp_min(1e-8)) - log_ps)).sum(dim=-1)  # (B, M, S)
        row_m = row_has_nbr.expand(B, M, S).float()
        n_rows = row_m.sum()
        l_rel_kl = torch.where(n_rows > 0.0, (kl_row * row_m).sum() / n_rows.clamp_min(1.0), zero)

    total = l_spread + float(rel_kl_weight) * l_rel_kl
    mean_spread = torch.where(
        n_multi > 0.0,
        (stu_spread.mean(dim=-1) * valid_f).sum() / n_multi.clamp_min(1.0),
        zero,
    )
    return total, {
        "spread_match": l_spread,
        "spread_rel_kl": l_rel_kl,
        "mean_chunk_spread": mean_spread,
    }


def compute_section_boundary_loss(
    section_logits: torch.Tensor | None,
    section_targets: torch.Tensor | None,
    window_mask: torch.Tensor,
    boundary_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Static-masked XLA-safe cross-entropy over `SongFormer` functional song sections."""
    if section_logits is None or section_targets is None:
        return window_mask.new_zeros((), dtype=torch.float32)
    B, S, C = section_logits.shape
    device = section_logits.device
    zero = section_logits.new_zeros((), dtype=torch.float32)
    wm = window_mask.to(device=device, dtype=torch.bool)
    tgt = section_targets.to(device=device, dtype=torch.long)
    valid = wm & (tgt >= 0) & (tgt < C)
    if boundary_mask is not None:
        valid = valid & boundary_mask.to(device=device, dtype=torch.bool)
    safe_tgt = torch.where(valid, tgt, torch.zeros_like(tgt))
    ce = F.cross_entropy(section_logits.float().reshape(B * S, C), safe_tgt.reshape(B * S), reduction="none").reshape(B, S)
    vf = valid.float()
    denom = vf.sum()
    return torch.where(denom > 0.0, (ce * vf).sum() / denom.clamp_min(1.0), zero)


def compute_songformer_v4_loss(
    full_out: dict[str, torch.Tensor],
    crop_out: dict[str, torch.Tensor] | None,
    chunk_aspects: torch.Tensor,
    window_mask: torch.Tensor,
    *,
    ref_chunk_aspects: torch.Tensor | None = None,
    target_spread: float | torch.Tensor | None = 0.25,
    section_targets: torch.Tensor | None = None,
    boundary_mask: torch.Tensor | None = None,
    dino_weight: float = 1.0,
    mmd_weight: float = 0.5,
    spread_weight: float = 0.5,
    rel_kl_weight: float = 0.25,
    section_weight: float = 0.2,
) -> SongFormerV4LossOutput:
    """Combined static-shape training loss for `SongFormerAggNetV4`."""
    z_core_full = full_out["z_core"]
    zero = z_core_full.new_zeros((), dtype=torch.float32)
    has_full = window_mask.to(dtype=torch.bool).float().sum(dim=-1) > 2.0

    if crop_out is not None:
        z_core_crop = crop_out["z_core"]
        l_dino = (
            compute_dino_core_parity_loss(z_core_crop, z_core_full.detach(), valid_mask=has_full)
            if float(dino_weight) > 0.0
            else zero
        )
        l_mmd = (
            compute_mmd_duration_invariance_loss(
                z_core_full, z_core_crop, mask_full=has_full, mask_preview=has_full
            )
            if float(mmd_weight) > 0.0
            else zero
        )
    else:
        l_dino = zero
        l_mmd = zero

    l_sp_tot, sp_info = compute_intra_track_spread_loss(
        chunk_aspects,
        window_mask,
        target_spread=target_spread,
        ref_chunk_aspects=ref_chunk_aspects,
        rel_kl_weight=rel_kl_weight,
    )
    l_sec = (
        compute_section_boundary_loss(
            full_out.get("section_logits"), section_targets, window_mask, boundary_mask=boundary_mask
        )
        if float(section_weight) > 0.0
        else zero
    )
    total = (
        float(dino_weight) * l_dino
        + float(mmd_weight) * l_mmd
        + float(spread_weight) * l_sp_tot
        + float(section_weight) * l_sec
    )
    return SongFormerV4LossOutput(
        total=total,
        dino_core_parity=l_dino,
        mmd_duration_inv=l_mmd,
        spread_match=sp_info["spread_match"],
        spread_rel_kl=sp_info["spread_rel_kl"],
        section_boundary=l_sec,
        mean_chunk_spread=sp_info["mean_chunk_spread"],
    )
