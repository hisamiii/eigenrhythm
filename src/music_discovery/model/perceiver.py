"""multi-depth perceiver MIL taste model (~0.7M params per member, 5-member deep ensemble ~3.6M).

per item input: 3 sections (early / peak / late) x [OMAR-RQ 3 layer-group summaries (1024) + MuQ-MuLan (512)].

  1. SUPERB-style learnable softmax fusion over the 3 OMAR-RQ depth groups (per-group LayerNorm)
  2. concat MuLan -> residual bottleneck projection (1536 -> 256, + MLP block) + section-position embedding
  3. K=12 learned taste prototype queries cross-attend over the 3 section tokens (gated MIL attention)
  4. multi-aspect section pooling: combines attention-pooled score with per-section mean, peak, smooth
     worst-section floor, and mild section-variance penalty so one strong drop cannot mask a bad section
  5. residual anchor mode: `TasteEnsemble` optionally anchors predictions on a calibrated frozen
     multi-prototype cosine score (`score = z_anchor + alpha * neural_residual`), retaining strong
     foundation-model generalisation on unseen artists and small-n OOD previews while learning
     nonlinear taste structure where history supports it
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


class TasteMember(nn.Module):
    def __init__(self, omar_dim: int = 1024, n_groups: int = 3, mulan_dim: int = 512, dim: int = 256,
                 hidden: int = 384, prototypes: int = 12, n_artists: int = 1, dropout: float = 0.45,
                 use_mulan: bool = True, n_sections: int = 3, multi_aspect: bool = True,
                 floor_tau: float = 0.5):
        super().__init__()
        self.use_mulan = use_mulan
        self.multi_aspect = multi_aspect
        self.floor_tau = floor_tau
        self.group_norm = nn.ModuleList([nn.LayerNorm(omar_dim) for _ in range(n_groups)])
        self.group_logits = nn.Parameter(torch.zeros(n_groups))
        self.group_gamma = nn.Parameter(torch.ones(1))
        self.mulan_norm = nn.LayerNorm(mulan_dim)
        in_dim = omar_dim + (mulan_dim if use_mulan else 0)
        self.in_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim, dim)
        self.block = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, dim))
        self.section_pos = nn.Parameter(torch.zeros(n_sections, dim))
        self.tok_norm = nn.LayerNorm(dim)
        self.K = prototypes
        self.protos = nn.Parameter(torch.randn(prototypes, dim) / math.sqrt(dim))
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, prototypes)  # gated-attention MIL (Ilse et al.) per prototype
        self.proto_bias = nn.Parameter(torch.zeros(prototypes))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.5)))
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.actr_head = nn.Linear(dim, 1)
        self.artist_head = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, max(n_artists, 1)))

    def fuse(self, omar: torch.Tensor, mulan: torch.Tensor) -> torch.Tensor:
        """omar (B,S,G,C), mulan (B,S,D) -> section tokens (B,S,dim)."""
        w = torch.softmax(self.group_logits, 0)
        g = torch.stack([ln(omar[:, :, i]) for i, ln in enumerate(self.group_norm)], dim=2)
        x = self.group_gamma * (g * w.view(1, 1, -1, 1)).sum(2)
        if self.use_mulan:
            x = torch.cat([x, self.mulan_norm(mulan)], dim=-1)
        h = self.proj(self.in_drop(x))
        h = h + self.block(h)
        return self.tok_norm(h + self.section_pos[: h.shape[1]])

    def forward(self, omar: torch.Tensor, mulan: torch.Tensor, grl_lambda: float = 0.0) -> dict:
        tok = self.fuse(omar, mulan)                       # (B,S,d)
        k = self.k_proj(tok)
        v = self.v_proj(tok)
        p_norm = F.normalize(self.protos, dim=-1)          # (K,d)
        logits = torch.einsum("kd,bsd->bks", self.protos, k) / math.sqrt(k.shape[-1])
        gate = torch.sigmoid(self.gate(tok)).transpose(1, 2)   # (B,K,S)
        att = torch.softmax(logits, dim=-1) * gate
        att = att / (att.sum(-1, keepdim=True) + 1e-6)
        z = torch.einsum("bks,bsd->bkd", att, v)           # (B,K,d)
        s = self.scale * (F.normalize(z, dim=-1) * p_norm).sum(-1) + self.proto_bias
        tau = self.log_tau.exp().clamp(0.05, 5.0)
        s_att = tau * torch.logsumexp(s / tau, dim=-1)     # (B,)

        # per-section quality scores over prototypes: (B,S,K) -> (B,S)
        v_norm = F.normalize(v, dim=-1)
        sec_proto = self.scale * torch.einsum("bsd,kd->bsk", v_norm, p_norm) + self.proto_bias
        sec_scores = tau * torch.logsumexp(sec_proto / tau, dim=-1)  # (B,S)

        if self.multi_aspect and sec_scores.shape[1] > 1:
            sec_mean = sec_scores.mean(dim=-1)
            sec_peak = sec_scores.max(dim=-1).values
            ft = self.floor_tau
            sec_floor = -ft * torch.logsumexp(-sec_scores / ft, dim=-1)
            sec_std = sec_scores.std(dim=-1, unbiased=False)
            score = 0.45 * s_att + 0.25 * sec_mean + 0.10 * sec_peak + 0.20 * sec_floor - 0.05 * sec_std
        else:
            score = s_att

        p = torch.softmax(s / tau, dim=-1)                 # prototype responsibility
        emb = F.normalize((p.unsqueeze(-1) * z).sum(1), dim=-1)
        sec_att = (p.unsqueeze(-1) * att).sum(1)           # (B,S): which section matched
        out = {"score": score, "att_score": s_att, "section_scores": sec_scores, "proto_scores": s,
               "emb": emb, "section_att": sec_att, "actr": self.actr_head(emb).squeeze(-1)}
        out["artist_logits"] = self.artist_head(grad_reverse(emb, grl_lambda))
        return out


class TasteEnsemble(nn.Module):
    def __init__(self, n_members: int = 5, anchor_protos: int = 8, **kw):
        super().__init__()
        self.members = nn.ModuleList([TasteMember(**kw) for _ in range(n_members)])
        self.kw = dict(kw)
        self.anchor_protos = anchor_protos
        ng = kw.get("n_groups", 3)
        od = kw.get("omar_dim", 1024)
        md = kw.get("mulan_dim", 512)
        ad = od + (md if kw.get("use_mulan", True) else 0)
        self.register_buffer("om_mu", torch.zeros(1, 1, ng, od))
        self.register_buffer("om_sd", torch.ones(1, 1, ng, od))
        self.register_buffer("mu_mu", torch.zeros(1, 1, md))
        self.register_buffer("mu_sd", torch.ones(1, 1, md))
        # frozen multi-prototype anchor buffers (fitted strictly on training split)
        self.register_buffer("use_anchor", torch.tensor(0.0))
        self.register_buffer("residual_alpha", torch.tensor(1.0))
        self.register_buffer("anc_om_mu", torch.zeros(1, 1, od))
        self.register_buffer("anc_om_sd", torch.ones(1, 1, od))
        self.register_buffer("anc_centroid", torch.zeros(ad))
        self.register_buffer("anc_protos", torch.zeros(anchor_protos, ad))
        self.register_buffer("anc_mu", torch.tensor(0.0))
        self.register_buffer("anc_sd", torch.tensor(1.0))
        self.register_buffer("anc_proto_weight", torch.tensor(0.25))
        self.register_buffer("anc_proto_tau", torch.tensor(0.20))
        # uncertainty- & familiarity-gated residual anchor buffers (Phase 3)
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

    def frozen_anchor_stats(self, omar: torch.Tensor, mulan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """return (calibrated frozen multi-prototype anchor score (B,), prototype familiarity max-cosine (B,))."""
        om_s = (omar.float().mean(dim=2) - self.anc_om_mu) / self.anc_om_sd  # (B,S,od)
        om_s = F.normalize(om_s, dim=-1)
        if self.kw.get("use_mulan", True):
            mu_s = F.normalize(mulan.float(), dim=-1)
            v_sec = F.normalize(torch.cat([om_s, mu_s], dim=-1), dim=-1)
        else:
            v_sec = om_s
        v_trk = F.normalize(v_sec.mean(dim=1), dim=-1)
        sg_trk = v_trk @ self.anc_centroid                                   # (B,)
        sg_sec = v_sec @ self.anc_centroid                                   # (B,S)
        has_protos = bool(self.anc_protos.abs().sum() > 0)
        if has_protos:
            fam = (v_trk @ self.anc_protos.T).max(dim=-1).values             # (B,) nearest-prototype cosine
        else:
            fam = sg_trk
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

    def frozen_anchor_scores(self, omar: torch.Tensor, mulan: torch.Tensor) -> torch.Tensor:
        """calibrated frozen multi-prototype cosine score with multi-aspect section floor."""
        return self.frozen_anchor_stats(omar, mulan)[0]

    @torch.no_grad()
    def predict(self, omar: torch.Tensor, mulan: torch.Tensor, batch: int = 512) -> dict:
        self.eval()
        outs = {"section_att": [], "section_scores": [], "emb": [], "members": [], "gate": []}
        anchored = bool(self.use_anchor.item() > 0.5)
        gated = bool(self.gate_mode.item() > 0.5)
        alpha = float(self.residual_alpha.item())
        for i in range(0, omar.shape[0], batch):
            raw_o = omar[i:i + batch].float()
            raw_m = mulan[i:i + batch].float()
            o = (raw_o - self.om_mu) / self.om_sd
            m = (raw_m - self.mu_mu) / self.mu_sd
            res = [mem(o, m) for mem in self.members]
            sc_raw = torch.stack([r["score"] for r in res], 1)   # (B,M)
            if gated:
                z_anc, fam = self.frozen_anchor_stats(raw_o, raw_m)
                z_head = (sc_raw - self.head_mu) / (self.head_sd + 1e-6)
                unc = z_head.std(dim=1, unbiased=False)
                z_fam = (fam - self.fam_mu) / (self.fam_sd + 1e-6)
                z_unc = (unc - self.unc_mu) / (self.unc_sd + 1e-6)
                logit = self.gate_bias + self.gate_fam_w * z_fam - self.gate_unc_w * z_unc
                g = self.gate_min + (self.gate_max - self.gate_min) * torch.sigmoid(logit)
                sc = (1.0 - g.unsqueeze(1)) * z_anc.unsqueeze(1) + g.unsqueeze(1) * z_head
                outs["gate"].append(g)
            elif anchored:
                anc = self.frozen_anchor_scores(raw_o, raw_m).unsqueeze(1)
                sc = anc + alpha * sc_raw
                outs["gate"].append(torch.full((raw_o.shape[0],), alpha))
            else:
                sc = sc_raw
                outs["gate"].append(torch.ones(raw_o.shape[0]))
            outs["members"].append(sc)
            outs["section_att"].append(torch.stack([r["section_att"] for r in res], 0).mean(0))
            outs["section_scores"].append(torch.stack([r["section_scores"] for r in res], 0).mean(0))
            outs["emb"].append(F.normalize(torch.stack([r["emb"] for r in res], 0).mean(0), dim=-1))
        members = torch.cat(outs["members"])
        return {"members": members, "section_att": torch.cat(outs["section_att"]),
                "section_scores": torch.cat(outs["section_scores"]), "emb": torch.cat(outs["emb"]),
                "gate": torch.cat(outs["gate"])}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
