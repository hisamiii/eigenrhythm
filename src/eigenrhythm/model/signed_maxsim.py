"""Parameter-Lean Energy-Gated Signed MaxSim Late-Interaction Head (Tier S #4, arXiv:2607.05803).

Directly duels the heavier 0.73M-param Factorized Perceiver MIL at 1-user scale:
  - Positive soft-OR over K_pos taste prototypes across all (mix temporal + 4 stems + CF + ACARec) tokens:
      pos(x) = tau_+ * LogSumExp_k ( max_{t,s} <p_k^+, z_{t,s}> / tau_+ + b_k^+ )
  - Asymmetric dealbreaker soft-AND-NOT over K_neg explicit skip-trained negative prototypes,
    gated by per-stem RMS energy gates g_{t,s} in [0, 1] so silent vocal stems on instrumental
    tracks produce g_{t,vocals} ~ 0 and ZERO false vetoes:
      veto(x) = lam_veto * sum_m softplus( max_{t,s in {vocals, mix}} [ g_{t,s} <p_m^-, z_{t,s}> ] - beta_m )
  - Includes PLE-lite decoupled heads (`h_surv`, `h_appeal`, `h_sticky`) matching TasteMember's exact API.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.perceiver import grad_reverse, stem_energy_gate


class ConcaveDynamicityHead(nn.Module):
    """Bounded, strictly concave dynamicity sweet-spot head (Phase 6c Bug #4 fix).

    Prevents the Phase 6 `z^2 - 1` outlier explosion (where unconstrained linear weights learned
    convex U-shapes that rocketed |z|>=3 tracks into top-20):
      1. Squashes inputs via `u = tanh(dz / 2)` strictly into (-1, 1).
      2. Enforces non-positive quadratic curvature `-alpha * (u - tanh(mu))^2` with `alpha >= 0`.
      3. Bounds total output via `max_bonus * tanh(lin - quad)` in (-max_bonus, +max_bonus).
      4. Zero-initialized output (`dyn_bonus == 0` at step 0) with live gradients on step 1.
    """

    def __init__(self, dim: int, max_bonus: float = 0.5):
        super().__init__()
        self.dim = int(dim)
        self.max_bonus = float(max_bonus)
        self.weight = nn.Parameter(torch.zeros(1, self.dim))
        self.mu = nn.Parameter(torch.zeros(self.dim))
        self.raw_alpha = nn.Parameter(torch.full((self.dim,), -1.5))
        # Straight-through non-negative gate initialized at 0.0 -> exact 0 output at init, grad=1
        self.quad_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, dz: torch.Tensor) -> torch.Tensor:
        u = torch.tanh(dz.float() / 2.0)
        lin = F.linear(u, self.weight).squeeze(-1)
        gate_pos = (self.quad_gate.clamp(min=0.0) - self.quad_gate).detach() + self.quad_gate
        alpha = F.softplus(self.raw_alpha) * gate_pos
        sweet = torch.tanh(self.mu)
        quad = (alpha * (u - sweet).pow(2)).sum(dim=-1)
        return self.max_bonus * torch.tanh(lin - quad)


class SignedMaxSimMember(nn.Module):
    def __init__(
        self,
        omar_dim: int = 1024,
        n_groups: int = 3,
        mulan_dim: int = 512,
        dim: int = 192,
        hidden: int = 192,
        prototypes: int = 14,
        n_artists: int = 1,
        dropout: float = 0.45,
        use_mulan: bool = True,
        n_sections: int = 3,
        multi_aspect: bool = True,
        floor_tau: float = 0.5,
        temporal_k: int = 1,
        use_stems: bool = False,
        n_stems: int = 4,
        dynamics_dim: int = 16,
        use_veto: bool = True,
        n_neg_protos: int = 6,
        veto_tau: float = 0.35,
        use_chamfer: bool = False,
        n_moment_bank: int = 48,
        cf_dim: int = 0,
        acarec_dim: int = 0,
        use_ple_heads: bool = True,
        dynamicity_dim: int = 0,
    ):
        super().__init__()
        self.dim = dim
        self.use_mulan = use_mulan
        self.temporal_k = max(1, int(temporal_k))
        self.use_stems = bool(use_stems)
        self.n_stems = int(n_stems)
        self.dynamics_dim = int(dynamics_dim)
        self.use_veto = bool(use_veto)
        self.n_neg_protos = int(n_neg_protos)
        self.cf_dim = int(cf_dim)
        self.acarec_dim = int(acarec_dim)
        self.use_ple_heads = bool(use_ple_heads)
        self.dynamicity_dim = int(dynamicity_dim)
        self.K = prototypes

        # Lean single-linear token encoders (much lower capacity than Perceiver -> resists 1-user overfit)
        self.group_norm = nn.ModuleList([nn.LayerNorm(omar_dim) for _ in range(n_groups)])
        self.group_logits = nn.Parameter(torch.zeros(n_groups))
        self.mulan_norm = nn.LayerNorm(mulan_dim)
        in_dim = omar_dim + (mulan_dim if use_mulan else 0)
        self.in_drop = nn.Dropout(dropout)
        self.mix_proj = nn.Linear(in_dim, dim)
        self.mix_ln = nn.LayerNorm(dim)
        self.section_pos = nn.Parameter(torch.zeros(n_sections, dim))
        if self.temporal_k > 1:
            self.subchunk_pos = nn.Parameter(torch.zeros(self.temporal_k, dim))

        if self.use_stems:
            self.stem_group_norm = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(omar_dim) for _ in range(n_groups)])
                for _ in range(self.n_stems)
            ])
            self.stem_group_logits = nn.Parameter(torch.zeros(self.n_stems, n_groups))
            self.stem_proj = nn.ModuleList([
                nn.Sequential(nn.Dropout(dropout), nn.Linear(omar_dim, dim), nn.LayerNorm(dim))
                for _ in range(self.n_stems)
            ])
            self.stem_type_emb = nn.Parameter(torch.randn(self.n_stems, dim) * 0.02)
            self.dyn_proj = nn.Sequential(nn.LayerNorm(self.dynamics_dim), nn.Linear(self.dynamics_dim, dim))
            self.dyn_gamma = nn.Parameter(torch.tensor(0.15))

        if self.cf_dim > 0:
            self.cf_proj = nn.Sequential(nn.LayerNorm(self.cf_dim), nn.Dropout(dropout * 0.5), nn.Linear(self.cf_dim, dim), nn.LayerNorm(dim))

        if self.acarec_dim > 0:
            self.acarec_proj = nn.Sequential(nn.LayerNorm(self.acarec_dim), nn.Dropout(dropout * 0.5), nn.Linear(self.acarec_dim, dim), nn.LayerNorm(dim))

        # Signed MaxSim prototypes: K_pos positive soft-OR prototypes + K_neg explicit skip-trained veto prototypes
        self.pos_protos = nn.Parameter(torch.randn(prototypes, dim) / math.sqrt(dim))
        self.pos_bias = nn.Parameter(torch.zeros(prototypes))
        self.pos_scale = nn.Parameter(torch.tensor(5.0))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.45)))

        self.neg_protos = nn.Parameter(torch.randn(self.n_neg_protos, dim) / math.sqrt(dim))
        self.neg_thresh = nn.Parameter(torch.full((self.n_neg_protos,), 0.40))
        self.neg_scale = nn.Parameter(torch.tensor(4.0))
        self.raw_veto_lambda = nn.Parameter(torch.tensor(-0.5))

        # PLE-lite decoupled task heads (very lean: 1 linear / tiny bottleneck)
        if self.use_ple_heads:
            hd = max(32, dim // 4)
            self.surv_head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout * 0.5), nn.Linear(dim, hd), nn.GELU(), nn.Linear(hd, 1))
            self.sticky_head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout * 0.5), nn.Linear(dim, hd), nn.GELU(), nn.Linear(hd, 1))

        self.actr_head = nn.Linear(dim, 1)
        self.artist_head = nn.Linear(dim, max(n_artists, 1))

        # Phase 6c Bug #4 fix: bounded, strictly concave dynamicity sweet-spot head
        if self.dynamicity_dim > 0:
            self.dyn_sweet_head = ConcaveDynamicityHead(self.dynamicity_dim, max_bonus=0.5)
            self.dyn_sweet_gate = nn.Parameter(torch.tensor(1.0))

    def _encode_mix(self, omar: torch.Tensor, mulan: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.group_logits, dim=0)
        if omar.ndim == 4:
            g = torch.stack([ln(omar[:, :, i]) for i, ln in enumerate(self.group_norm)], dim=2)
            x = (g * w.view(1, 1, -1, 1)).sum(dim=2)
            if self.use_mulan:
                x = torch.cat([x, self.mulan_norm(mulan)], dim=-1)
            h = self.mix_proj(self.in_drop(x))
            return self.mix_ln(h + self.section_pos[: h.shape[1]])
        B, S, K_t, G, C = omar.shape
        g = torch.stack([ln(omar[:, :, :, i]) for i, ln in enumerate(self.group_norm)], dim=3)
        x = (g * w.view(1, 1, 1, -1, 1)).sum(dim=3)
        if self.use_mulan:
            m_exp = self.mulan_norm(mulan).unsqueeze(2).expand(-1, -1, K_t, -1)
            x = torch.cat([x, m_exp], dim=-1)
        h = self.mix_proj(self.in_drop(x))
        sub_pos = self.subchunk_pos[:K_t].view(1, 1, K_t, self.dim) if self.temporal_k > 1 else 0.0
        h = self.mix_ln(h + self.section_pos[:S].view(1, S, 1, self.dim) + sub_pos)
        return h.reshape(B, S * K_t, self.dim)

    def forward(
        self,
        omar: torch.Tensor,
        mulan: torch.Tensor,
        grl_lambda: float = 0.0,
        *,
        omar_stems: torch.Tensor | None = None,
        stem_active: torch.Tensor | None = None,
        dynamics: torch.Tensor | None = None,
        raw_dynamics: torch.Tensor | None = None,
        cf_emb: torch.Tensor | None = None,
        artist_cf_emb: torch.Tensor | None = None,
        artist_cf_mask: torch.Tensor | None = None,
        dynamicity: torch.Tensor | None = None,
    ) -> dict:
        B = omar.shape[0]
        S = omar.shape[1]
        K_t = omar.shape[2] if omar.ndim == 5 else 1
        n_mix = S * K_t

        mix_tok = self._encode_mix(omar, mulan)  # (B, n_mix, dim)
        tok_list = [mix_tok]
        mask_list = [torch.ones((B, n_mix), dtype=torch.bool, device=mix_tok.device)]
        gate_list = [torch.ones((B, n_mix), dtype=torch.float32, device=mix_tok.device)]

        has_stems_in = self.use_stems and omar_stems is not None and stem_active is not None
        n_stem_toks = 0
        if has_stems_in:
            per_st = []
            for si in range(self.n_stems):
                ws = torch.softmax(self.stem_group_logits[si], dim=0)
                gs = torch.stack(
                    [ln(omar_stems[:, :, si, gi]) for gi, ln in enumerate(self.stem_group_norm[si])],
                    dim=2,
                )
                xs = (gs * ws.view(1, 1, -1, 1)).sum(dim=2)
                hs = self.stem_proj[si](xs) + self.stem_type_emb[si].view(1, 1, -1)
                per_st.append(hs)
            st_tok = torch.stack(per_st, dim=2)  # (B, S, 4, dim)
            if dynamics is not None:
                st_tok = st_tok + self.dyn_gamma * self.dyn_proj(dynamics).unsqueeze(2)
            st_tok = st_tok + self.section_pos[:S].view(1, S, 1, self.dim)
            st_flat = st_tok.reshape(B, S * self.n_stems, self.dim)
            act_flat = stem_active.reshape(B, S * self.n_stems).bool()
            eg_flat = stem_energy_gate(
                stem_active, raw_dynamics if raw_dynamics is not None else dynamics
            ).reshape(B, S * self.n_stems)
            tok_list.append(st_flat * act_flat.unsqueeze(-1).float())
            mask_list.append(act_flat)
            gate_list.append(eg_flat)
            n_stem_toks = S * self.n_stems

        if self.cf_dim > 0 and cf_emb is not None:
            tok_list.append(self.cf_proj(cf_emb.float()).unsqueeze(1))
            mask_list.append(torch.ones((B, 1), dtype=torch.bool, device=mix_tok.device))
            gate_list.append(torch.ones((B, 1), dtype=torch.float32, device=mix_tok.device))

        if self.acarec_dim > 0 and artist_cf_emb is not None:
            ac_tok = self.acarec_proj(artist_cf_emb.float()).unsqueeze(1)
            ac_m = (
                artist_cf_mask.bool().unsqueeze(1)
                if artist_cf_mask is not None
                else (artist_cf_emb.abs().sum(dim=-1, keepdim=True) > 1e-6)
            )
            tok_list.append(ac_tok * ac_m.unsqueeze(-1).float())
            mask_list.append(ac_m)
            gate_list.append(ac_m.float())

        tok = torch.cat(tok_list, dim=1)          # (B, T_all, dim)
        tok_mask = torch.cat(mask_list, dim=1)    # (B, T_all) bool
        tok_egate = torch.cat(gate_list, dim=1)   # (B, T_all) float in [0, 1]
        z_norm = F.normalize(tok, dim=-1)

        # 1. Positive Signed MaxSim (soft-OR across K_pos taste prototypes)
        p_pos = F.normalize(self.pos_protos, dim=-1)  # (K_pos, dim)
        sim_pos = torch.einsum("btd,kd->bkt", z_norm, p_pos)  # (B, K_pos, T_all)
        sim_pos_masked = sim_pos.masked_fill(~tok_mask.unsqueeze(1), -1e4)
        # Smooth max over tokens per prototype (exact MaxSim at low temp, differentiable everywhere)
        max_per_proto = sim_pos_masked.max(dim=-1).values  # (B, K_pos)
        proto_scores = self.pos_scale.abs().clamp(1.0, 12.0) * max_per_proto + self.pos_bias
        tau = self.log_tau.exp().clamp(0.08, 4.0)
        pos_score = tau * torch.logsumexp(proto_scores / tau, dim=-1)  # (B,)

        # 2. Energy-Gated Asymmetric Dealbreaker Veto (soft-AND-NOT over vocals + mix tokens)
        max_veto = torch.zeros(B, device=tok.device, dtype=tok.dtype)
        if self.use_veto:
            p_neg = F.normalize(self.neg_protos, dim=-1)  # (K_neg, dim)
            if has_stems_in:
                voc_idx = [n_mix + sec * self.n_stems + 3 for sec in range(S)]
                v_tok = torch.cat([z_norm[:, :n_mix], z_norm[:, voc_idx]], dim=1)
                v_gate = torch.cat([tok_egate[:, :n_mix], tok_egate[:, voc_idx]], dim=1)
            else:
                v_tok = z_norm[:, :n_mix]
                v_gate = tok_egate[:, :n_mix]
            neg_raw = torch.einsum("btd,md->btm", v_tok, p_neg)
            active_v = v_gate.unsqueeze(-1) > 1e-4
            neg_gated = torch.where(active_v, neg_raw * v_gate.unsqueeze(-1), torch.full_like(neg_raw, -1e4))
            has_any_v = active_v.any(dim=1)
            neg_max = torch.where(has_any_v, neg_gated.max(dim=1).values, torch.zeros_like(neg_raw[:, 0, :]))
            veto_p = F.softplus(self.neg_scale.abs().clamp(0.5, 10.0) * (neg_max - self.neg_thresh))
            lam_v = F.softplus(self.raw_veto_lambda).clamp(0.05, 2.5)
            max_veto = veto_p.mean(dim=-1)
            appeal_score = pos_score - lam_v * max_veto
        else:
            appeal_score = pos_score

        dyn_bonus = torch.zeros(B, device=tok.device, dtype=tok.dtype)
        if self.dynamicity_dim > 0 and dynamicity is not None:
            gate = self.dyn_sweet_gate.clamp(0.0, 1.5)
            dyn_bonus = (gate * self.dyn_sweet_head(dynamicity)).to(tok.dtype)
            appeal_score = appeal_score + dyn_bonus

        # Prototype-weighted embedding & section attention for compatibility + downstream session tokens
        p_resp = torch.softmax(proto_scores / tau, dim=-1)  # (B, K_pos)
        tok_w = torch.softmax(sim_pos_masked * 6.0, dim=-1)  # (B, K_pos, T_all)
        tok_att = (p_resp.unsqueeze(-1) * tok_w).sum(dim=1)  # (B, T_all)
        emb = F.normalize(torch.einsum("bt,btd->bd", tok_att, tok), dim=-1)

        mix_att = tok_att[:, :n_mix].reshape(B, S, K_t).sum(dim=-1)
        if has_stems_in:
            st_att = tok_att[:, n_mix : n_mix + n_stem_toks].reshape(B, S, self.n_stems).sum(dim=-1)
            sec_att = mix_att + st_att
        else:
            sec_att = mix_att
        sec_att = sec_att / (sec_att.sum(dim=-1, keepdim=True) + 1e-6)

        tok_best = sim_pos_masked.max(dim=1).values  # (B, T_all)
        sec_scores = tok_best[:, :n_mix].reshape(B, S, K_t).mean(dim=-1)

        if self.use_ple_heads:
            h_surv = self.surv_head(emb).squeeze(-1) - max_veto
            h_sticky = self.sticky_head(emb).squeeze(-1)
        else:
            h_surv = appeal_score
            h_sticky = appeal_score

        return {
            "score": appeal_score,
            "h_appeal": appeal_score,
            "h_surv": h_surv,
            "h_sticky": h_sticky,
            "peak_appeal": pos_score,
            "att_score": pos_score,
            "section_scores": sec_scores,
            "proto_scores": proto_scores,
            "emb": emb,
            "section_att": sec_att,
            "actr": self.actr_head(emb).squeeze(-1),
            "max_veto": max_veto,
            "dyn_bonus": dyn_bonus,
            "artist_logits": self.artist_head(grad_reverse(emb, grl_lambda)),
        }
