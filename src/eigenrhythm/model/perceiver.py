"""Frontier multi-depth, 4-stem, hierarchical temporal-arc Perceiver MIL taste model.

Supports both:
  - Legacy Phase 1-3 mode (default kwargs): 3 sections x [OMAR-RQ 3 depth groups (1024) + MuQ-MuLan (512)].
  - Frontier Phase 5 mode (per docs/FRONTIER_RESEARCH.md):
      1. Hierarchical temporal-arc sub-tokens (K=6 uniform segments per 15s chunk -> 18 tokens/track)
         with intra-section temporal-arc depthwise conv to capture build-ups, drops, and transitions.
      2. Factorized 4-stem disentanglement (drums, bass, other, vocals) with per-stem depth fusion,
         cross-stem masked self-attention, and RMS energy gates g_{t,s} so silent vocal stems on
         instrumental tracks have g_{t,vocals} ~ 0 and never fire false vetoes.
      3. Dual-space preservation: optional pure-audio Global CF Taste Projector token (`cf_emb`)
         concatenated alongside frozen OMAR-RQ + MuQ-MuLan (zero test-time CF edges).
      4. `ACARec`-style artist-catalog pooling token (`artist_cf_emb`, 50% training modality dropout,
         strictly masked to zero on unseen-artist holdout).
      5. Explicit skip-trained negative-prototype dealbreaker/veto head (`energy-gated soft-AND-NOT`)
         so bad vocal timbre or awful sections actively veto a track instead of being averaged out.
      6. `REACTA` + `PLE`-lite multi-task heads (`h_surv`, `h_appeal`, `h_sticky`) to eliminate
         multi-task negative transfer between cold discovery, skip survival, and repeat stickiness.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return GradReverse.apply(x, lam)


def stem_energy_gate(
    stem_active: torch.Tensor,
    dynamics: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute smooth per-section, per-stem RMS energy gate g_{t,s} in [0, 1] of shape (B, S, 4).

    Guarantees silent/near-silent stems (e.g. vocals on instrumental tracks) have g_{t,s} ~ 0 so
    separation-artifact vectors can never trigger false vetoes.
    """
    act = stem_active.float()  # (B, S, 4)
    if dynamics is None or dynamics.shape[-1] < 8:
        return act
    # dynamics[..., 4:8] holds per-stem energy share (drums, bass, other, vocals) in [0, 1]
    ratios = dynamics.float()[..., 4:8].clamp(0.0, 1.0)
    soft_g = torch.sigmoid((ratios - 0.04) / 0.025)
    return act * soft_g


class TasteMember(nn.Module):
    def __init__(
        self,
        omar_dim: int = 1024,
        n_groups: int = 3,
        mulan_dim: int = 512,
        dim: int = 256,
        hidden: int = 384,
        prototypes: int = 12,
        n_artists: int = 1,
        dropout: float = 0.45,
        use_mulan: bool = True,
        n_sections: int = 3,
        multi_aspect: bool = True,
        floor_tau: float = 0.5,
        # Frontier Phase 5 extensions (all default False/0 for 100% legacy compatibility)
        temporal_k: int = 1,
        use_stems: bool = False,
        n_stems: int = 4,
        dynamics_dim: int = 16,
        use_veto: bool = False,
        n_neg_protos: int = 6,
        veto_tau: float = 0.35,
        use_chamfer: bool = False,
        n_moment_bank: int = 48,
        cf_dim: int = 0,
        acarec_dim: int = 0,
        use_ple_heads: bool = False,
    ):
        super().__init__()
        self.use_mulan = use_mulan
        self.multi_aspect = multi_aspect
        self.floor_tau = floor_tau
        self.temporal_k = max(1, int(temporal_k))
        self.use_stems = bool(use_stems)
        self.n_stems = int(n_stems)
        self.dynamics_dim = int(dynamics_dim)
        self.use_veto = bool(use_veto)
        self.n_neg_protos = int(n_neg_protos)
        self.veto_tau = float(veto_tau)
        self.use_chamfer = bool(use_chamfer)
        self.cf_dim = int(cf_dim)
        self.acarec_dim = int(acarec_dim)
        self.use_ple_heads = bool(use_ple_heads)
        self.dim = dim

        # Full-mix hierarchical depth fusion + bottleneck projection
        self.group_norm = nn.ModuleList([nn.LayerNorm(omar_dim) for _ in range(n_groups)])
        self.group_logits = nn.Parameter(torch.zeros(n_groups))
        self.group_gamma = nn.Parameter(torch.ones(1))
        self.mulan_norm = nn.LayerNorm(mulan_dim)
        in_dim = omar_dim + (mulan_dim if use_mulan else 0)
        self.in_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim, dim)
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.section_pos = nn.Parameter(torch.zeros(n_sections, dim))
        if self.temporal_k > 1:
            self.subchunk_pos = nn.Parameter(torch.zeros(self.temporal_k, dim))
            self.arc_conv = nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=max(1, dim // 32)),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            self.arc_gamma = nn.Parameter(torch.tensor(0.25))

        # Factorized 4-stem disentanglement + cross-stem interaction + dynamics
        if self.use_stems:
            self.stem_group_norm = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(omar_dim) for _ in range(n_groups)])
                for _ in range(self.n_stems)
            ])
            self.stem_group_logits = nn.Parameter(torch.zeros(self.n_stems, n_groups))
            self.stem_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(omar_dim, dim),
                    nn.LayerNorm(dim),
                    nn.GELU(),
                )
                for _ in range(self.n_stems)
            ])
            self.stem_type_emb = nn.Parameter(torch.randn(self.n_stems, dim) * 0.02)
            self.cross_stem_norm = nn.LayerNorm(dim)
            self.cross_stem_attn = nn.MultiheadAttention(
                embed_dim=dim, num_heads=4, dropout=min(dropout * 0.5, 0.25), batch_first=True
            )
            self.dyn_proj = nn.Sequential(
                nn.LayerNorm(self.dynamics_dim),
                nn.Linear(self.dynamics_dim, dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(dim, dim),
            )
            self.dyn_gamma = nn.Parameter(torch.tensor(0.20))

        # Dual-space preservation: optional Global CF-to-Audio Projector token
        if self.cf_dim > 0:
            self.cf_proj = nn.Sequential(
                nn.LayerNorm(self.cf_dim),
                nn.Dropout(dropout * 0.5),
                nn.Linear(self.cf_dim, dim),
                nn.LayerNorm(dim),
            )

        # ACARec-style artist-catalog pooling token (with 50% modality dropout during training)
        if self.acarec_dim > 0:
            self.acarec_proj = nn.Sequential(
                nn.LayerNorm(self.acarec_dim),
                nn.Dropout(dropout * 0.5),
                nn.Linear(self.acarec_dim, dim),
                nn.LayerNorm(dim),
            )

        self.tok_norm = nn.LayerNorm(dim)
        self.K = prototypes
        self.protos = nn.Parameter(torch.randn(prototypes, dim) / math.sqrt(dim))
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, prototypes)  # gated-attention MIL (Ilse et al.) per prototype
        self.proto_bias = nn.Parameter(torch.zeros(prototypes))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.5)))
        self.scale = nn.Parameter(torch.tensor(5.0))

        # Optional Soft-Chamfer favorite-moment bank
        if self.use_chamfer:
            self.moment_bank = nn.Parameter(torch.randn(n_moment_bank, dim) / math.sqrt(dim))
            self.chamfer_weight = nn.Parameter(torch.tensor(0.20))
            self.chamfer_tau = 0.20

        # Explicit Energy-Gated Negative-Prototype Dealbreaker Veto (Signed MaxSim soft-AND-NOT)
        if self.use_veto:
            self.neg_protos = nn.Parameter(torch.randn(self.n_neg_protos, dim) / math.sqrt(dim))
            self.neg_thresh = nn.Parameter(torch.full((self.n_neg_protos,), 0.45))
            self.neg_scale = nn.Parameter(torch.tensor(3.0))
            self.raw_veto_lambda = nn.Parameter(torch.tensor(-0.6))  # softplus ~ 0.44

        # PLE-lite decoupled task-specific heads (S5: h_surv, h_appeal, h_sticky)
        if self.use_ple_heads:
            hd = max(48, dim // 4)
            self.surv_head = nn.Sequential(
                nn.LayerNorm(dim), nn.Dropout(dropout * 0.5), nn.Linear(dim, hd), nn.GELU(), nn.Linear(hd, 1)
            )
            self.appeal_adapter = nn.Sequential(
                nn.LayerNorm(dim), nn.Dropout(dropout * 0.5), nn.Linear(dim, hd), nn.GELU(), nn.Linear(hd, 1)
            )
            self.sticky_head = nn.Sequential(
                nn.LayerNorm(dim), nn.Dropout(dropout * 0.5), nn.Linear(dim, hd), nn.GELU(), nn.Linear(hd, 1)
            )

        self.actr_head = nn.Linear(dim, 1)
        self.artist_head = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, max(n_artists, 1)))

    def fuse(self, omar: torch.Tensor, mulan: torch.Tensor) -> torch.Tensor:
        """Fuse full-mix OMAR + MuLan (supports both legacy 4D and temporal 5D)."""
        w = torch.softmax(self.group_logits, 0)
        if omar.ndim == 4:
            g = torch.stack([ln(omar[:, :, i]) for i, ln in enumerate(self.group_norm)], dim=2)
            x = self.group_gamma * (g * w.view(1, 1, -1, 1)).sum(2)
            if self.use_mulan:
                x = torch.cat([x, self.mulan_norm(mulan)], dim=-1)
            h = self.proj(self.in_drop(x))
            h = h + self.block(h)
            return self.tok_norm(h + self.section_pos[: h.shape[1]])

        B, S, K_t, G, C = omar.shape
        g = torch.stack([ln(omar[:, :, :, i]) for i, ln in enumerate(self.group_norm)], dim=3)
        x = self.group_gamma * (g * w.view(1, 1, 1, -1, 1)).sum(3)
        if self.use_mulan:
            m_exp = self.mulan_norm(mulan).unsqueeze(2).expand(-1, -1, K_t, -1)
            x = torch.cat([x, m_exp], dim=-1)
        h = self.proj(self.in_drop(x))
        h = h + self.block(h)
        if self.temporal_k > 1 and K_t > 1:
            h_flat = h.reshape(B * S, K_t, self.dim).transpose(1, 2)
            h_arc = self.arc_conv(h_flat).transpose(1, 2).reshape(B, S, K_t, self.dim)
            h = h + self.arc_gamma * h_arc
            sub_pos = self.subchunk_pos[:K_t].view(1, 1, K_t, self.dim)
        else:
            sub_pos = 0.0
        sec_pos = self.section_pos[:S].view(1, S, 1, self.dim)
        h = self.tok_norm(h + sec_pos + sub_pos)
        return h.reshape(B, S * K_t, self.dim)

    def fuse_stems(
        self,
        omar_stems: torch.Tensor,
        stem_active: torch.Tensor,
        dynamics: torch.Tensor | None = None,
        raw_dynamics: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse 4 stems -> (stem_tokens (B, S*4, dim), active_mask (B, S*4), energy_gate (B, S*4))."""
        B, S, n_st, G, C = omar_stems.shape
        per_stem = []
        for si in range(n_st):
            ws = torch.softmax(self.stem_group_logits[si], dim=0)
            gs = torch.stack(
                [ln(omar_stems[:, :, si, gi]) for gi, ln in enumerate(self.stem_group_norm[si])],
                dim=2,
            )
            xs = (gs * ws.view(1, 1, -1, 1)).sum(dim=2)
            hs = self.stem_proj[si](xs) + self.stem_type_emb[si].view(1, 1, -1)
            per_stem.append(hs)
        st_tok = torch.stack(per_stem, dim=2)  # (B, S, 4, dim)
        if dynamics is not None:
            st_tok = st_tok + self.dyn_gamma * self.dyn_proj(dynamics).unsqueeze(2)
        st_tok = st_tok + self.section_pos[:S].view(1, S, 1, self.dim)

        act_bs = stem_active.reshape(B * S, n_st).bool()
        st_bs = st_tok.reshape(B * S, n_st, self.dim)
        has_any = act_bs.any(dim=-1, keepdim=True)
        safe_mask = torch.where(has_any, act_bs, torch.ones_like(act_bs))
        st_norm = self.cross_stem_norm(st_bs)
        attn_out, _ = self.cross_stem_attn(
            st_norm, st_norm, st_norm, key_padding_mask=~safe_mask, need_weights=False
        )
        attn_out = attn_out * has_any.unsqueeze(-1).float()
        st_out = self.tok_norm(st_bs + attn_out).reshape(B, S * n_st, self.dim)
        act_flat = stem_active.reshape(B, S * n_st).bool()
        egate = stem_energy_gate(stem_active, raw_dynamics if raw_dynamics is not None else dynamics).reshape(B, S * n_st)
        st_out = st_out * act_flat.unsqueeze(-1).float()
        return st_out, act_flat, egate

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
    ) -> dict:
        B = omar.shape[0]
        S = omar.shape[1]
        K_t = omar.shape[2] if omar.ndim == 5 else 1

        mix_tok = self.fuse(omar, mulan)  # (B, S*K_t, dim)
        if self.use_stems and dynamics is not None and omar_stems is None:
            dyn_h = self.dyn_proj(dynamics)
            if K_t > 1:
                dyn_h = dyn_h.unsqueeze(2).expand(-1, -1, K_t, -1).reshape(B, S * K_t, self.dim)
            mix_tok = self.tok_norm(mix_tok + self.dyn_gamma * dyn_h)

        tok_list = [mix_tok]
        mask_list = [torch.ones((B, mix_tok.shape[1]), dtype=torch.bool, device=mix_tok.device)]
        gate_list = [torch.ones((B, mix_tok.shape[1]), dtype=torch.float32, device=mix_tok.device)]

        has_stems_in = self.use_stems and omar_stems is not None and stem_active is not None
        n_stem_toks = 0
        if has_stems_in:
            st_tok, st_mask, st_egate = self.fuse_stems(
                omar_stems, stem_active, dynamics=dynamics, raw_dynamics=raw_dynamics
            )
            tok_list.append(st_tok)
            mask_list.append(st_mask)
            gate_list.append(st_egate)
            n_stem_toks = st_tok.shape[1]

        if self.cf_dim > 0 and cf_emb is not None:
            cf_tok = self.cf_proj(cf_emb.float()).unsqueeze(1)
            tok_list.append(cf_tok)
            mask_list.append(torch.ones((B, 1), dtype=torch.bool, device=mix_tok.device))
            gate_list.append(torch.ones((B, 1), dtype=torch.float32, device=mix_tok.device))

        if self.acarec_dim > 0 and artist_cf_emb is not None:
            ac_tok = self.acarec_proj(artist_cf_emb.float()).unsqueeze(1)
            ac_m = (
                artist_cf_mask.bool().unsqueeze(1)
                if artist_cf_mask is not None
                else (artist_cf_emb.abs().sum(dim=-1, keepdim=True) > 1e-6)
            )
            ac_tok = ac_tok * ac_m.unsqueeze(-1).float()
            tok_list.append(ac_tok)
            mask_list.append(ac_m)
            gate_list.append(ac_m.float())

        tok = torch.cat(tok_list, dim=1)         # (B, T_all, dim)
        tok_mask = torch.cat(mask_list, dim=1)   # (B, T_all) bool
        tok_egate = torch.cat(gate_list, dim=1)  # (B, T_all) float in [0, 1]

        k = self.k_proj(tok)
        v = self.v_proj(tok)
        p_norm = F.normalize(self.protos, dim=-1)
        logits = torch.einsum("kd,btd->bkt", self.protos, k) / math.sqrt(k.shape[-1])
        logits = logits.masked_fill(~tok_mask.unsqueeze(1), -1e4)
        gate = torch.sigmoid(self.gate(tok)).transpose(1, 2) * tok_mask.unsqueeze(1).float()
        att = torch.softmax(logits, dim=-1) * gate
        att = att / (att.sum(-1, keepdim=True) + 1e-6)
        z = torch.einsum("bkt,btd->bkd", att, v)  # (B, K, dim)

        tau = self.log_tau.exp().clamp(0.05, 5.0)
        scale = self.scale.abs().clamp(1.0, 12.0)
        s = scale * (F.normalize(z, dim=-1) * p_norm).sum(-1) + self.proto_bias
        s_att = tau * torch.logsumexp(s / tau, dim=-1)

        v_norm = F.normalize(v, dim=-1)
        tok_proto = scale * torch.einsum("btd,kd->btk", v_norm, p_norm) + self.proto_bias
        tok_scores = tau * torch.logsumexp(tok_proto / tau, dim=-1)  # (B, T_all)

        n_mix = S * K_t
        mix_scores = tok_scores[:, :n_mix].reshape(B, S, K_t)
        sec_scores = mix_scores.mean(dim=-1)  # (B, S)

        if self.multi_aspect and n_mix > 1:
            mix_flat = tok_scores[:, :n_mix]
            tok_mean = mix_flat.mean(dim=-1)
            tok_peak = mix_flat.max(dim=-1).values
            ft = self.floor_tau
            sec_floor = -ft * torch.logsumexp(-sec_scores / ft, dim=-1)
            if K_t > 1:
                tok_floor = -ft * torch.logsumexp(-mix_flat / ft, dim=-1)
                floor_term = 0.5 * sec_floor + 0.5 * tok_floor
            else:
                floor_term = sec_floor
            tok_std = mix_flat.std(dim=-1, unbiased=False)
            peak_appeal = 0.45 * s_att + 0.25 * tok_mean + 0.10 * tok_peak + 0.20 * floor_term - 0.05 * tok_std
        else:
            peak_appeal = s_att

        chamfer_score = torch.zeros(B, device=tok.device, dtype=tok.dtype)
        if self.use_chamfer:
            mb_n = F.normalize(self.moment_bank, dim=-1)
            sim_m = torch.einsum("btd,md->btm", v_norm, mb_n)
            best_m = self.chamfer_tau * (
                torch.logsumexp(sim_m / self.chamfer_tau, dim=-1) - math.log(mb_n.shape[0])
            )
            best_m = best_m.masked_fill(~tok_mask, -1e4)
            n_valid_t = tok_mask.float().sum(dim=-1).clamp(min=1.0)
            chamfer_score = self.chamfer_tau * (
                torch.logsumexp(best_m / self.chamfer_tau, dim=-1) - torch.log(n_valid_t)
            )
            peak_appeal = peak_appeal + self.chamfer_weight.clamp(-1.0, 2.0) * chamfer_score

        # Energy-gated negative-prototype veto (soft-AND-NOT over mix + vocals stem)
        max_veto = torch.zeros(B, device=tok.device, dtype=tok.dtype)
        if self.use_veto:
            np_norm = F.normalize(self.neg_protos, dim=-1)  # (K_neg, dim)
            # Evaluate on mix temporal tokens + vocals stem tokens (index 3 of each section) when stems present
            if has_stems_in:
                voc_idx = [n_mix + sec * self.n_stems + 3 for sec in range(S)]
                v_cand_tok = torch.cat([v_norm[:, :n_mix], v_norm[:, voc_idx]], dim=1)
                v_cand_gate = torch.cat([tok_egate[:, :n_mix], tok_egate[:, voc_idx]], dim=1)
            else:
                v_cand_tok = v_norm[:, :n_mix]
                v_cand_gate = tok_egate[:, :n_mix]
            neg_raw = torch.einsum("btd,md->btm", v_cand_tok, np_norm)
            active_v = v_cand_gate.unsqueeze(-1) > 1e-4
            neg_gated = torch.where(active_v, neg_raw * v_cand_gate.unsqueeze(-1), torch.full_like(neg_raw, -1e4))
            has_any_v = active_v.any(dim=1)
            neg_max = torch.where(has_any_v, neg_gated.max(dim=1).values, torch.zeros_like(neg_raw[:, 0, :]))
            veto_per_p = F.softplus(self.neg_scale.abs().clamp(0.5, 10.0) * (neg_max - self.neg_thresh))
            lam_v = F.softplus(self.raw_veto_lambda).clamp(0.05, 2.5)
            max_veto = veto_per_p.mean(dim=-1)
            score_raw = peak_appeal - lam_v * max_veto
        else:
            score_raw = peak_appeal

        p = torch.softmax(s / tau, dim=-1)
        emb = F.normalize((p.unsqueeze(-1) * z).sum(1), dim=-1)
        tok_att = (p.unsqueeze(-1) * att).sum(1)
        mix_att = tok_att[:, :n_mix].reshape(B, S, K_t).sum(dim=-1)
        if has_stems_in:
            st_att = tok_att[:, n_mix : n_mix + n_stem_toks].reshape(B, S, self.n_stems).sum(dim=-1)
            sec_att = mix_att + st_att
        else:
            sec_att = mix_att
        sec_att = sec_att / (sec_att.sum(dim=-1, keepdim=True) + 1e-6)

        if self.use_ple_heads:
            h_appeal = score_raw + 0.35 * self.appeal_adapter(emb).squeeze(-1)
            h_surv = self.surv_head(emb).squeeze(-1) - max_veto
            h_sticky = self.sticky_head(emb).squeeze(-1)
            score = h_appeal
        else:
            h_appeal = score_raw
            h_surv = score_raw
            h_sticky = score_raw
            score = score_raw

        out = {
            "score": score,
            "h_appeal": h_appeal,
            "h_surv": h_surv,
            "h_sticky": h_sticky,
            "peak_appeal": peak_appeal,
            "att_score": s_att,
            "section_scores": sec_scores,
            "proto_scores": s,
            "emb": emb,
            "section_att": sec_att,
            "actr": self.actr_head(emb).squeeze(-1),
            "max_veto": max_veto,
            "chamfer": chamfer_score,
        }
        out["artist_logits"] = self.artist_head(grad_reverse(emb, grl_lambda))
        return out


class TasteEnsemble(nn.Module):
    def __init__(self, n_members: int = 5, anchor_protos: int = 8, arch: str = "perceiver", **kw):
        super().__init__()
        self.arch = arch
        if arch == "signed_maxsim":
            from eigenrhythm.model.signed_maxsim import SignedMaxSimMember
            self.members = nn.ModuleList([SignedMaxSimMember(**kw) for _ in range(n_members)])
        else:
            self.members = nn.ModuleList([TasteMember(**kw) for _ in range(n_members)])
        self.kw = dict(kw)
        self.anchor_protos = anchor_protos
        ng = kw.get("n_groups", 3)
        od = kw.get("omar_dim", 1024)
        md = kw.get("mulan_dim", 512)
        ns = kw.get("n_stems", 4)
        dd = kw.get("dynamics_dim", 16)
        cf_d = kw.get("cf_dim", 0)
        ad = od + (md if kw.get("use_mulan", True) else 0) + (cf_d if cf_d > 0 else 0)

        self.register_buffer("om_mu", torch.zeros(1, 1, ng, od))
        self.register_buffer("om_sd", torch.ones(1, 1, ng, od))
        self.register_buffer("mu_mu", torch.zeros(1, 1, md))
        self.register_buffer("mu_sd", torch.ones(1, 1, md))
        if kw.get("use_stems", False):
            self.register_buffer("st_mu", torch.zeros(1, 1, ns, ng, od))
            self.register_buffer("st_sd", torch.ones(1, 1, ns, ng, od))
            self.register_buffer("dyn_mu", torch.zeros(1, 1, dd))
            self.register_buffer("dyn_sd", torch.ones(1, 1, dd))

        # Frozen multi-prototype anchor buffers (fitted strictly on training split)
        self.register_buffer("use_anchor", torch.tensor(0.0))
        self.register_buffer("residual_alpha", torch.tensor(1.0))
        self.register_buffer("anc_om_mu", torch.zeros(1, 1, od))
        self.register_buffer("anc_om_sd", torch.ones(1, 1, od))
        self.register_buffer("anc_om_pc1", torch.zeros(od))
        self.register_buffer("anc_om_weight", torch.tensor(0.25 if kw.get("use_mulan", True) else 1.0))
        self.register_buffer("anc_om_pc1_shrink", torch.tensor(0.85))
        self.register_buffer("anc_mu_mu", torch.zeros(1, 1, md))
        self.register_buffer("anc_centroid", torch.zeros(ad))
        self.register_buffer("anc_protos", torch.zeros(anchor_protos, ad))
        self.register_buffer("anc_mu", torch.tensor(0.0))
        self.register_buffer("anc_sd", torch.tensor(1.0))
        self.register_buffer("anc_proto_weight", torch.tensor(0.25))
        self.register_buffer("anc_proto_tau", torch.tensor(0.20))
        # Uncertainty- & familiarity-gated residual anchor buffers (Phase 3+)
        self.register_buffer("gate_mode", torch.tensor(0.0))
        self.register_buffer("gate_min", torch.tensor(0.25))
        self.register_buffer("gate_max", torch.tensor(0.88))
        self.register_buffer("gate_bias", torch.tensor(0.35))
        self.register_buffer("gate_fam_w", torch.tensor(0.80))
        self.register_buffer("gate_unc_w", torch.tensor(0.80))
        self.register_buffer("fam_mu", torch.tensor(0.0))
        self.register_buffer("fam_sd", torch.tensor(1.0))
        self.register_buffer("unc_mu", torch.tensor(0.0))
        self.register_buffer("unc_sd", torch.tensor(1.0))
        self.register_buffer("head_mu", torch.zeros(max(n_members, 1)))
        self.register_buffer("head_sd", torch.ones(max(n_members, 1)))

    def frozen_anchor_stats(
        self,
        omar: torch.Tensor,
        mulan: torch.Tensor,
        cf_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """return (calibrated frozen multi-prototype anchor score (B,), prototype familiarity max-cosine (B,))."""
        om_raw = omar.float().mean(dim=2) if omar.ndim == 5 else omar.float()
        om_s = (om_raw.mean(dim=2) - self.anc_om_mu) / self.anc_om_sd
        if float(self.anc_om_pc1.norm().item()) > 0.5:
            pc1 = F.normalize(self.anc_om_pc1.float(), dim=0)
            proj1 = torch.einsum("bsd,d->bs", om_s, pc1).unsqueeze(-1) * pc1.view(1, 1, -1)
            om_s = om_s - self.anc_om_pc1_shrink * proj1
        om_s = F.normalize(om_s, dim=-1)
        om_w = float(self.anc_om_weight.item()) if self.kw.get("use_mulan", True) else 1.0
        parts = [om_w * om_s]
        if self.kw.get("use_mulan", True):
            mu_c = mulan.float() - self.anc_mu_mu
            parts.append(F.normalize(mu_c, dim=-1))
        if self.kw.get("cf_dim", 0) > 0:
            if cf_emb is not None:
                cf_s = F.normalize(cf_emb.float(), dim=-1).unsqueeze(1).expand(-1, om_s.shape[1], -1)
            else:
                cf_s = torch.zeros((om_s.shape[0], om_s.shape[1], self.kw["cf_dim"]), device=om_s.device)
            parts.append(cf_s)
        v_sec = F.normalize(torch.cat(parts, dim=-1), dim=-1) if len(parts) > 1 else parts[0]
        v_trk = F.normalize(v_sec.mean(dim=1), dim=-1)
        sg_trk = v_trk @ self.anc_centroid
        sg_sec = v_sec @ self.anc_centroid
        has_protos = bool(self.anc_protos.abs().sum() > 0)
        fam = (v_trk @ self.anc_protos.T).max(dim=-1).values if has_protos else sg_trk
        pw = float(self.anc_proto_weight.item())
        if pw > 0 and has_protos:
            tau = float(self.anc_proto_tau.item())
            sp_all = torch.einsum("bsd,kd->bsk", v_sec, self.anc_protos)
            sp_sec = tau * (torch.logsumexp(sp_all / tau, dim=-1) - math.log(self.anc_protos.shape[0]))
            s_sec = (1.0 - pw) * sg_sec + pw * sp_sec
        else:
            s_sec = sg_sec
        if s_sec.shape[1] > 1:
            raw = 0.50 * sg_trk + 0.25 * s_sec.mean(dim=1) + 0.10 * s_sec.max(dim=1).values + 0.15 * s_sec.min(dim=1).values
        else:
            raw = sg_trk
        return (raw - self.anc_mu) / (self.anc_sd + 1e-6), fam

    def frozen_anchor_scores(
        self,
        omar: torch.Tensor,
        mulan: torch.Tensor,
        cf_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.frozen_anchor_stats(omar, mulan, cf_emb=cf_emb)[0]

    @torch.no_grad()
    def predict(
        self,
        omar: torch.Tensor,
        mulan: torch.Tensor,
        batch: int = 512,
        *,
        omar_stems: torch.Tensor | None = None,
        stem_active: torch.Tensor | None = None,
        dynamics: torch.Tensor | None = None,
        raw_dynamics: torch.Tensor | None = None,
        cf_emb: torch.Tensor | None = None,
        artist_cf_emb: torch.Tensor | None = None,
        artist_cf_mask: torch.Tensor | None = None,
    ) -> dict:
        self.eval()
        outs = {
            "section_att": [], "section_scores": [], "emb": [], "members": [],
            "gate": [], "max_veto": [], "h_surv": [], "h_sticky": [],
        }
        anchored = bool(self.use_anchor.item() > 0.5)
        gated = bool(self.gate_mode.item() > 0.5)
        alpha = float(self.residual_alpha.item())
        has_st_buf = hasattr(self, "st_mu")

        for i in range(0, omar.shape[0], batch):
            raw_o = omar[i : i + batch].float()
            raw_m = mulan[i : i + batch].float()
            if raw_o.ndim == 5:
                o = (raw_o - self.om_mu.unsqueeze(2)) / self.om_sd.unsqueeze(2)
            else:
                o = (raw_o - self.om_mu) / self.om_sd
            m = (raw_m - self.mu_mu) / self.mu_sd

            st_b = act_b = dyn_b = raw_dn_b = None
            cf_b = cf_emb[i : i + batch].float() if cf_emb is not None else None
            ac_b = artist_cf_emb[i : i + batch].float() if artist_cf_emb is not None else None
            acm_b = artist_cf_mask[i : i + batch].bool() if artist_cf_mask is not None else None
            if omar_stems is not None and stem_active is not None:
                raw_st = omar_stems[i : i + batch].float()
                st_b = (raw_st - self.st_mu) / self.st_sd if has_st_buf else raw_st
                act_b = stem_active[i : i + batch].bool()
            if dynamics is not None:
                raw_dn_b = dynamics[i : i + batch].float()
                dyn_b = (raw_dn_b - self.dyn_mu) / self.dyn_sd if has_st_buf else raw_dn_b

            res = [
                mem(
                    o, m, omar_stems=st_b, stem_active=act_b, dynamics=dyn_b, raw_dynamics=raw_dn_b,
                    cf_emb=cf_b, artist_cf_emb=ac_b, artist_cf_mask=acm_b,
                )
                for mem in self.members
            ]
            sc_raw = torch.stack([r["score"] for r in res], 1)  # (B,M)
            if gated:
                z_anc, fam = self.frozen_anchor_stats(raw_o, raw_m, cf_emb=cf_b)
                z_head = (sc_raw - self.head_mu) / (self.head_sd + 1e-6)
                unc = z_head.std(dim=1, unbiased=False)
                z_fam = (fam - self.fam_mu) / (self.fam_sd + 1e-6)
                z_unc = (unc - self.unc_mu) / (self.unc_sd + 1e-6)
                logit = self.gate_bias + self.gate_fam_w * z_fam - self.gate_unc_w * z_unc
                g = self.gate_min + (self.gate_max - self.gate_min) * torch.sigmoid(logit)
                sc = (1.0 - g.unsqueeze(1)) * z_anc.unsqueeze(1) + g.unsqueeze(1) * z_head
                outs["gate"].append(g)
            elif anchored:
                anc = self.frozen_anchor_scores(raw_o, raw_m, cf_emb=cf_b).unsqueeze(1)
                sc = anc + alpha * sc_raw
                outs["gate"].append(torch.full((raw_o.shape[0],), alpha, device=raw_o.device))
            else:
                sc = sc_raw
                outs["gate"].append(torch.ones(raw_o.shape[0], device=raw_o.device))
            outs["members"].append(sc)
            outs["section_att"].append(torch.stack([r["section_att"] for r in res], 0).mean(0))
            outs["section_scores"].append(torch.stack([r["section_scores"] for r in res], 0).mean(0))
            outs["emb"].append(F.normalize(torch.stack([r["emb"] for r in res], 0).mean(0), dim=-1))
            outs["max_veto"].append(torch.stack([r["max_veto"] for r in res], 0).mean(0))
            outs["h_surv"].append(torch.stack([r["h_surv"] for r in res], 0).mean(0))
            outs["h_sticky"].append(torch.stack([r["h_sticky"] for r in res], 0).mean(0))

        return {
            "members": torch.cat(outs["members"]),
            "section_att": torch.cat(outs["section_att"]),
            "section_scores": torch.cat(outs["section_scores"]),
            "emb": torch.cat(outs["emb"]),
            "gate": torch.cat(outs["gate"]),
            "max_veto": torch.cat(outs["max_veto"]),
            "h_surv": torch.cat(outs["h_surv"]),
            "h_sticky": torch.cat(outs["h_sticky"]),
        }


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
