"""Exp 4b: `MAMEX` Modality-Complete Aspect Routing (`arXiv:2508.08042`).

Implements candidate-AND-user conditioned aspect gating:

    g_{u,c,a} = softmax_a(
        (logit_{u,a} + W_mod(m_c)_a + U_int(m_u, m_c)_a - beta_voc * (1 - p_vocal(c)) * 1[a == a_voc]) / tau
    )

where `m_c = [p_vocal(c), stem_act_drums(c), stem_act_bass(c), stem_act_other(c),
stem_act_vocals(c), tonal_flat(c)]` is strictly 100% audio-inductive (derived from `#622b`
`stem_active` and loudness-masked `dynamics_16`, with `dynamics[..., 8] == mix_db` explicitly
excluded via `mask_mix_db_from_dynamics`).

When `p_vocal(c) ~ 0` (instrumental `electronic_idm_dnb` / `jazz_ambient_exp` tracks), candidate
gating suppresses the vocal expert and redistributes weight into acoustic/craft experts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.encoder_v3.config import (
    TASTE_DIRECT_ASPECT_INDEX,
    VOCAL_LYRIC_ASPECT_INDEX,
)
from eigenrhythm.encoder_v3.model import (
    MIX_DB_DYNAMICS_INDEX,
    mask_mix_db_from_dynamics,
)

# Verified against `src/eigenrhythm/audio/encoders_v2.py:179-192`
VOCAL_RATIO_DYNAMICS_INDEX: int = 7
FLATNESS_DYNAMICS_INDEX: int = 14
MAMEX_MODALITY_DIM: int = 6


def build_candidate_modality_features(
    stem_active: torch.Tensor,
    dynamics_16: torch.Tensor | None = None,
    *,
    p_vocal: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build strictly audio-inductive `(*lead, 6)` candidate modality completeness vector `m_c`.

    Layout: `[p_vocal(c), stem_act_drums, stem_act_bass, stem_act_other, stem_act_vocals, tonal_flat(c)]`.
    Never reads `dynamics[..., 8]` (`mix_db`); masks `mix_db` via `mask_mix_db_from_dynamics` first.
    """
    if stem_active.shape[-1] != 4:
        raise ValueError(f"stem_active last dim must be 4 (drums,bass,other,vocals), got {tuple(stem_active.shape)}")
    sa = torch.nan_to_num(stem_active.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    if p_vocal is not None:
        pv = torch.nan_to_num(p_vocal.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if pv.ndim == sa.ndim - 1:
            pv = pv.unsqueeze(-1)
        elif pv.shape != (*sa.shape[:-1], 1):
            raise ValueError(f"p_vocal shape {tuple(p_vocal.shape)} incompatible with stem_active {tuple(stem_active.shape)}")
    else:
        pv = sa[..., 3:4]

    if dynamics_16 is not None:
        if dynamics_16.shape[:-1] != sa.shape[:-1]:
            raise ValueError(
                f"dynamics_16 lead shape {tuple(dynamics_16.shape[:-1])} != stem_active {tuple(sa.shape[:-1])}"
            )
        dyn_safe = mask_mix_db_from_dynamics(dynamics_16.float(), mix_db_index=MIX_DB_DYNAMICS_INDEX)
        if dyn_safe.shape[-1] > FLATNESS_DYNAMICS_INDEX:
            flat = torch.nan_to_num(
                dyn_safe[..., FLATNESS_DYNAMICS_INDEX : FLATNESS_DYNAMICS_INDEX + 1],
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
        else:
            flat = torch.zeros_like(pv)
    else:
        flat = torch.zeros_like(pv)

    return torch.cat([pv, sa, flat], dim=-1).to(dtype=stem_active.dtype if stem_active.is_floating_point() else torch.float32)


def build_candidate_modality_features_np(
    stem_active: np.ndarray,
    dynamics_16: np.ndarray | None = None,
    *,
    p_vocal: np.ndarray | None = None,
) -> np.ndarray:
    """NumPy wrapper around `build_candidate_modality_features` (single source of truth)."""
    sa_arr = np.asarray(stem_active, dtype=np.float32)
    if not np.all(np.isfinite(sa_arr)):
        raise ValueError("FAIL-CLOSED: stem_active contains non-finite values")
    dyn_t = None
    if dynamics_16 is not None:
        dyn_arr = np.asarray(dynamics_16, dtype=np.float32)
        if not np.all(np.isfinite(dyn_arr)):
            raise ValueError("FAIL-CLOSED: dynamics_16 contains non-finite values")
        dyn_t = torch.from_numpy(dyn_arr)
    pv_t = None
    if p_vocal is not None:
        pv_arr = np.asarray(p_vocal, dtype=np.float32)
        if not np.all(np.isfinite(pv_arr)):
            raise ValueError("FAIL-CLOSED: p_vocal contains non-finite values")
        pv_t = torch.from_numpy(pv_arr)
    out = build_candidate_modality_features(torch.from_numpy(sa_arr), dyn_t, p_vocal=pv_t)
    return out.numpy().astype(np.float32, copy=False)


def build_user_modality_features_np(
    user_items: Sequence[tuple[np.ndarray, np.ndarray]],
    cand_mod_feats: np.ndarray,
) -> np.ndarray:
    """Compute weighted history mean modality profile `(U, F_mod)` strictly from user train history."""
    m = np.asarray(cand_mod_feats, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"cand_mod_feats must be 2D (N, F_mod), got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("FAIL-CLOSED: cand_mod_feats contains non-finite values")
    out = np.zeros((len(user_items), m.shape[1]), dtype=np.float32)
    for i, (idxs, wts) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        w = np.asarray(wts, dtype=np.float32)
        ws = float(np.sum(w))
        if ws > 1e-8:
            out[i] = (w[:, None] * m[idxs]).sum(axis=0) / ws
        else:
            out[i] = m[idxs].mean(axis=0)
    return out


@dataclass
class MAMEXRouterConfig:
    """Configuration for `MAMEXModalityRouter`."""

    n_aspects: int = 8
    mod_dim: int = MAMEX_MODALITY_DIM
    hidden_dim: int = 32
    vocal_aspect_idx: int = VOCAL_LYRIC_ASPECT_INDEX
    taste_direct_idx: int | None = TASTE_DIRECT_ASPECT_INDEX
    temp: float = 1.0
    gate_floor: float = 0.0
    zero_init: bool = True
    use_user_mod_interaction: bool = True
    vocal_suppress_init: float = 0.0
    max_logit_delta: float = 6.0

    def __post_init__(self) -> None:
        if int(self.n_aspects) < 2:
            raise ValueError(f"n_aspects must be >= 2, got {self.n_aspects}")
        if int(self.mod_dim) < 1:
            raise ValueError(f"mod_dim must be >= 1, got {self.mod_dim}")
        if int(self.hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {self.hidden_dim}")
        if not (0 <= int(self.vocal_aspect_idx) < int(self.n_aspects)):
            raise ValueError(f"vocal_aspect_idx={self.vocal_aspect_idx} out of [0, {self.n_aspects})")
        if self.taste_direct_idx is not None and not (0 <= int(self.taste_direct_idx) < int(self.n_aspects)):
            raise ValueError(f"taste_direct_idx={self.taste_direct_idx} out of [0, {self.n_aspects})")
        if float(self.temp) <= 0.0:
            raise ValueError(f"temp must be > 0, got {self.temp}")
        if not (0.0 <= float(self.gate_floor) < 1.0):
            raise ValueError(f"gate_floor must be in [0, 1), got {self.gate_floor}")
        if float(self.vocal_suppress_init) < 0.0:
            raise ValueError(f"vocal_suppress_init must be >= 0, got {self.vocal_suppress_init}")
        if float(self.max_logit_delta) <= 0.0:
            raise ValueError(f"max_logit_delta must be > 0, got {self.max_logit_delta}")


class MAMEXModalityRouter(nn.Module):
    """Candidate-AND-user conditioned modality-completeness aspect router (`arXiv:2508.08042`).

    XLA-safe static shapes (zero host syncs inside `forward`). When `zero_init=True` and
    `vocal_suppress_init=0.0`, step-0 output equals exact `softmax(user_aspect_logits / temp)`.
    """

    def __init__(self, cfg: MAMEXRouterConfig | None = None):
        super().__init__()
        self.cfg = cfg or MAMEXRouterConfig()
        c = self.cfg

        self.cand_norm = nn.LayerNorm(c.mod_dim)
        self.cand_fc1 = nn.Linear(c.mod_dim, c.hidden_dim)
        self.cand_fc2 = nn.Linear(c.hidden_dim, c.n_aspects)
        self.cand_linear = nn.Linear(c.mod_dim, c.n_aspects)

        self.use_user_mod_interaction = bool(c.use_user_mod_interaction)
        if self.use_user_mod_interaction:
            # Factors user-x-candidate interaction into low-rank bilinear + elementwise Hadamard
            # so shared candidate pools (C, F) avoid materializing (B, C, 2*F) hidden activations.
            self.user_proj = nn.Linear(c.mod_dim, c.hidden_dim)
            self.cand_int_proj = nn.Linear(c.mod_dim, c.hidden_dim)
            self.int_out = nn.Linear(c.hidden_dim, c.n_aspects, bias=False)
            self.hadamard_out = nn.Linear(c.mod_dim, c.n_aspects, bias=False)
        else:
            self.user_proj = None
            self.cand_int_proj = None
            self.int_out = None
            self.hadamard_out = None

        # Explicit non-negative vocal-incompleteness suppression scalar on `vocal_aspect_idx`:
        # forward uses clamp_min(0.0) with straight-through gradient (STE) so init=0.0 gives
        # exact step-0 parity while keeping live gradient on step 0!
        self.raw_vocal_suppress = nn.Parameter(
            torch.tensor(float(c.vocal_suppress_init), dtype=torch.float32)
        )

        # Static one-hot indicator for vocal aspect (zero allocations inside forward)
        voc_oh = torch.zeros(c.n_aspects, dtype=torch.float32)
        voc_oh[int(c.vocal_aspect_idx)] = 1.0
        self.register_buffer("_vocal_onehot", voc_oh, persistent=False)

        if c.zero_init:
            nn.init.zeros_(self.cand_fc2.weight)
            nn.init.zeros_(self.cand_fc2.bias)
            nn.init.zeros_(self.cand_linear.weight)
            nn.init.zeros_(self.cand_linear.bias)
            if self.use_user_mod_interaction:
                assert self.int_out is not None and self.hadamard_out is not None
                nn.init.zeros_(self.int_out.weight)
                nn.init.zeros_(self.hadamard_out.weight)

    def _compute_cand_delta(self, cand_mod: torch.Tensor) -> torch.Tensor:
        """Map `(*lead, F_mod)` -> `(*lead, M)` candidate modality aspect logit delta."""
        w_dt = self.cand_linear.weight.dtype
        cm_w = cand_mod.to(dtype=w_dt)
        m_n = self.cand_norm(cm_w)
        delta = self.cand_linear(cm_w) + self.cand_fc2(F.silu(self.cand_fc1(m_n)))
        return delta.float()

    def forward(
        self,
        user_aspect_logits: torch.Tensor,
        cand_mod_feats: torch.Tensor,
        *,
        user_mod_feats: torch.Tensor | None = None,
        pure_audio_only: bool = False,
        check_finite: bool = False,
    ) -> torch.Tensor:
        """Compute jointly conditioned aspect routing weights `g_{u,c,a}` of shape `(B, C, M)`.

        Args:
          user_aspect_logits: `(B, M)` per-user base aspect logits (or `log(g_u)`).
          cand_mod_feats: `(C, F_mod)` shared candidate pool or `(B, C, F_mod)` per-user candidates,
            with channel 0 equal to `p_vocal(c) in [0, 1]`.
          user_mod_feats: optional `(B, F_mod)` user history modality profile.
          pure_audio_only: when True, strictly zeros `taste_direct_idx` weight.
          check_finite: host-side fail-closed finiteness check (keep False inside XLA trace).
        """
        if check_finite:
            for name, t in (
                ("user_aspect_logits", user_aspect_logits),
                ("cand_mod_feats", cand_mod_feats),
                ("user_mod_feats", user_mod_feats),
            ):
                if t is not None and not bool(torch.isfinite(t).all().item()):
                    raise ValueError(f"FAIL-CLOSED: {name} contains non-finite values")

        if user_aspect_logits.ndim != 2 or user_aspect_logits.shape[-1] != self.cfg.n_aspects:
            raise ValueError(
                f"user_aspect_logits must be (B, {self.cfg.n_aspects}), got {tuple(user_aspect_logits.shape)}"
            )
        if cand_mod_feats.ndim not in (2, 3) or cand_mod_feats.shape[-1] != self.cfg.mod_dim:
            raise ValueError(
                f"cand_mod_feats must be (C, {self.cfg.mod_dim}) or (B, C, {self.cfg.mod_dim}), "
                f"got {tuple(cand_mod_feats.shape)}"
            )

        out_dtype = user_aspect_logits.dtype
        u_log = user_aspect_logits.float()  # (B, M)
        c_mod = cand_mod_feats.float()  # (C, F) or (B, C, F)

        c_delta = self._compute_cand_delta(c_mod)  # (C, M) or (B, C, M)
        if c_mod.ndim == 2:
            logits_delta = c_delta.unsqueeze(0).expand(u_log.shape[0], -1, -1)  # (B, C, M)
            p_voc = c_mod[:, 0].clamp(0.0, 1.0).view(1, -1, 1)  # (1, C, 1)
        else:
            if c_mod.shape[0] != u_log.shape[0]:
                raise ValueError(
                    f"Batch mismatch: user_aspect_logits B={u_log.shape[0]} vs cand_mod_feats B={c_mod.shape[0]}"
                )
            logits_delta = c_delta  # (B, C, M)
            p_voc = c_mod[:, :, 0].clamp(0.0, 1.0).unsqueeze(-1)  # (B, C, 1)

        if self.use_user_mod_interaction and user_mod_feats is not None:
            if user_mod_feats.shape != (u_log.shape[0], self.cfg.mod_dim):
                raise ValueError(
                    f"user_mod_feats must be ({u_log.shape[0]}, {self.cfg.mod_dim}), got {tuple(user_mod_feats.shape)}"
                )
            assert (
                self.user_proj is not None
                and self.cand_int_proj is not None
                and self.int_out is not None
                and self.hadamard_out is not None
            )
            w_dt_u = self.user_proj.weight.dtype
            u_mod_w = user_mod_feats.to(dtype=w_dt_u)
            c_mod_w = cand_mod_feats.to(dtype=w_dt_u)
            u_mod = user_mod_feats.float()
            u_h = F.silu(self.user_proj(u_mod_w)).float()  # (B, H)
            c_h = F.silu(self.cand_int_proj(c_mod_w)).float()  # (C, H) or (B, C, H)
            if c_mod.ndim == 2:
                # Avoid materializing (B, C, H) intermediates: (B, H) @ (H, C) per aspect m in M (M ~ 6-8)
                w_int = self.int_out.weight.float()  # (M, H)
                w_had = self.hadamard_out.weight.float()  # (M, F)
                c_h_t = c_h.transpose(0, 1)  # (H, C)
                c_mod_t = c_mod.transpose(0, 1)  # (F, C)
                int_parts = [torch.matmul(u_h * w_int[m].unsqueeze(0), c_h_t) for m in range(self.cfg.n_aspects)]
                had_parts = [torch.matmul(u_mod * w_had[m].unsqueeze(0), c_mod_t) for m in range(self.cfg.n_aspects)]
                int_delta = torch.stack(int_parts, dim=-1)  # (B, C, M)
                had_delta = torch.stack(had_parts, dim=-1)  # (B, C, M)
            else:
                int_delta = F.linear(u_h.unsqueeze(1) * c_h, self.int_out.weight.float())
                had_delta = F.linear(u_mod.unsqueeze(1) * c_mod, self.hadamard_out.weight.float())
            logits_delta = logits_delta + int_delta + had_delta

        # Bounded modality logit delta prevents runaway saturation while preserving smooth gradients
        lim = float(self.cfg.max_logit_delta)
        logits_delta = lim * torch.tanh(logits_delta / lim)

        # Explicit vocal-incompleteness suppression: straight-through non-negative clamp keeps exact
        # 0.0 at vocal_suppress_init=0.0 while preserving live unit gradient (no ReLU(0) dead grad!).
        raw_vs = self.raw_vocal_suppress.float()
        beta_voc = raw_vs + (raw_vs.clamp_min(0.0) - raw_vs).detach()
        voc_suppress = beta_voc * (1.0 - p_voc) * self._vocal_onehot.float().view(1, 1, -1)

        total_logits = (u_log.unsqueeze(1) + logits_delta - voc_suppress) / float(self.cfg.temp)

        active = torch.ones((1, 1, self.cfg.n_aspects), device=u_log.device, dtype=torch.float32)
        if pure_audio_only and self.cfg.taste_direct_idx is not None:
            td_idx = int(self.cfg.taste_direct_idx)
            td_mask = torch.zeros((1, 1, self.cfg.n_aspects), device=u_log.device, dtype=torch.bool)
            td_mask[0, 0, td_idx] = True
            total_logits = total_logits.masked_fill(td_mask, -1e4)
            active[0, 0, td_idx] = 0.0

        g_soft = torch.softmax(total_logits, dim=-1)
        g_floor = float(self.cfg.gate_floor)
        if g_floor > 0.0:
            g_unif = active / active.sum(dim=-1, keepdim=True).clamp_min(1.0)
            g_uca = (1.0 - g_floor) * g_soft + g_floor * g_unif
        else:
            g_uca = g_soft

        if pure_audio_only and self.cfg.taste_direct_idx is not None:
            g_uca = g_uca * active
            g_uca = g_uca / g_uca.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        return g_uca.to(dtype=out_dtype)

    def score_aspects(
        self,
        aspect_scores: torch.Tensor,
        user_aspect_logits: torch.Tensor,
        cand_mod_feats: torch.Tensor,
        *,
        user_mod_feats: torch.Tensor | None = None,
        pure_audio_only: bool = False,
        check_finite: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute routed scalar scores `(B, C)` and gates `g_{u,c,a}: (B, C, M)` from per-aspect scores `(B, C, M)`."""
        if check_finite and not bool(torch.isfinite(aspect_scores).all().item()):
            raise ValueError("FAIL-CLOSED: aspect_scores contains non-finite values")
        if aspect_scores.ndim != 3 or aspect_scores.shape[-1] != self.cfg.n_aspects:
            raise ValueError(
                f"aspect_scores must be (B, C, {self.cfg.n_aspects}), got {tuple(aspect_scores.shape)}"
            )
        g_uca = self.forward(
            user_aspect_logits,
            cand_mod_feats,
            user_mod_feats=user_mod_feats,
            pure_audio_only=pure_audio_only,
            check_finite=check_finite,
        )
        scores = (aspect_scores.float() * g_uca.float()).sum(dim=-1).to(dtype=aspect_scores.dtype)
        return scores, g_uca
