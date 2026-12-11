"""multi-depth perceiver MIL taste model (~0.7M params per member, 5-member deep ensemble ~3.6M).

per item input: 3 sections (early / peak / late) x [OMAR-RQ 3 layer-group summaries (1024) + MuQ-MuLan (512)].

  1. SUPERB-style learnable softmax fusion over the 3 OMAR-RQ depth groups (per-group LayerNorm)
  2. concat MuLan -> residual bottleneck projection (1536 -> 256, + MLP block) + section-position embedding
  3. K=12 learned taste prototype queries cross-attend over the 3 section tokens (gated MIL attention);
     prototype k scores its pooled vector, track score = tau * LogSumExp_k(s_k / tau). multi-genre taste is
     a union of prototypes rather than one averaged centroid, and attention weights say which 15 s
     section matched which prototype.
  4. heads: ACT-R activation regression, artist classifier behind a gradient reversal layer (GRL) so the
     embedding cannot cheat by memorising an artist's mastering chain.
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
                 hidden: int = 384, prototypes: int = 12, n_artists: int = 1, dropout: float = 0.1,
                 use_mulan: bool = True, n_sections: int = 3):
        super().__init__()
        self.use_mulan = use_mulan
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
        logits = torch.einsum("kd,bsd->bks", self.protos, k) / math.sqrt(k.shape[-1])
        gate = torch.sigmoid(self.gate(tok)).transpose(1, 2)   # (B,K,S)
        att = torch.softmax(logits, dim=-1) * gate
        att = att / (att.sum(-1, keepdim=True) + 1e-6)
        z = torch.einsum("bks,bsd->bkd", att, v)           # (B,K,d)
        s = self.scale * (F.normalize(z, dim=-1) * F.normalize(self.protos, dim=-1)).sum(-1) + self.proto_bias
        tau = self.log_tau.exp().clamp(0.05, 5.0)
        score = tau * torch.logsumexp(s / tau, dim=-1)     # (B,)
        p = torch.softmax(s / tau, dim=-1)                 # prototype responsibility
        emb = F.normalize((p.unsqueeze(-1) * z).sum(1), dim=-1)
        sec_att = (p.unsqueeze(-1) * att).sum(1)           # (B,S): which section matched
        out = {"score": score, "proto_scores": s, "emb": emb, "section_att": sec_att,
               "actr": self.actr_head(emb).squeeze(-1)}
        out["artist_logits"] = self.artist_head(grad_reverse(emb, grl_lambda))
        return out


class TasteEnsemble(nn.Module):
    def __init__(self, n_members: int = 5, **kw):
        super().__init__()
        self.members = nn.ModuleList([TasteMember(**kw) for _ in range(n_members)])
        self.kw = kw
        ng = kw.get("n_groups", 3)
        od = kw.get("omar_dim", 1024)
        md = kw.get("mulan_dim", 512)
        self.register_buffer("om_mu", torch.zeros(1, 1, ng, od))
        self.register_buffer("om_sd", torch.ones(1, 1, ng, od))
        self.register_buffer("mu_mu", torch.zeros(1, 1, md))
        self.register_buffer("mu_sd", torch.ones(1, 1, md))

    @torch.no_grad()
    def predict(self, omar: torch.Tensor, mulan: torch.Tensor, batch: int = 512) -> dict:
        self.eval()
        outs = {"mean": [], "std": [], "section_att": [], "emb": [], "members": []}
        for i in range(0, omar.shape[0], batch):
            o = (omar[i:i + batch].float() - self.om_mu) / self.om_sd
            m = (mulan[i:i + batch].float() - self.mu_mu) / self.mu_sd
            res = [mem(o, m) for mem in self.members]
            sc = torch.stack([r["score"] for r in res], 1)       # (B,M)
            # members are calibrated independently: z-normalise each member over the batch population
            # is not possible per batch, so we use raw scores here and standardise at the caller
            outs["members"].append(sc)
            outs["section_att"].append(torch.stack([r["section_att"] for r in res], 0).mean(0))
            outs["emb"].append(F.normalize(torch.stack([r["emb"] for r in res], 0).mean(0), dim=-1))
        members = torch.cat(outs["members"])
        return {"members": members, "section_att": torch.cat(outs["section_att"]), "emb": torch.cat(outs["emb"])}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
