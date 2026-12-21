"""Bounded calibrated InfoNCE (`log-Q` debiased) + prototype load-balance/diversity + graded negative/veto losses (`#731`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def scheduled_maxsim_temp(
    step: int,
    total_steps: int,
    *,
    t_start: float = 0.12,
    t_end: float = 0.03,
) -> float:
    """P1: Smooth-to-sharp cosine schedule for ColBERT MaxSim temperature (`0.12 -> 0.03`)."""
    if total_steps <= 1:
        return float(t_end)
    frac = max(0.0, min(1.0, float(step - 1) / float(total_steps - 1)))
    cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(t_end + (t_start - t_end) * cos_w)


@dataclass
class AudioHSTULossConfig:
    """Loss weighting for log-Q debiased InfoNCE, prototype load-balance/diversity, one-and-done soft negs, and skip veto."""

    infonce_weight: float = 1.0
    proto_balance_weight: float = 0.05  # P1: replaces redundant ListNet (cos=0.997 with InfoNCE)
    listnet_weight: float = 0.0         # Deprecated/disabled by default (redundant with InfoNCE)
    oad_margin_weight: float = 0.18     # P0-6: Tier -1 handled strictly via soft negative margin (0.15-0.20)
    oad_margin: float = 0.50
    skip_veto_weight: float = 0.25
    skip_margin: float = 1.00
    logit_clamp: float = 30.0
    label_smoothing: float = 0.02
    proto_usage_temp: float = 0.10
    corrected_logq: bool = False  # arXiv:2507.09331 (RecSys 2025): exclude deterministic positive from Q


@dataclass
class AudioHSTULossOutput:
    total: torch.Tensor
    infonce: torch.Tensor
    proto_balance: torch.Tensor
    listnet: torch.Tensor
    oad_margin: torch.Tensor
    skip_veto: torch.Tensor


class AudioHSTULoss(nn.Module):
    """Static-shape XLA-safe calibrated multi-objective loss for `AudioHSTU-ColBERT`."""

    def __init__(self, cfg: AudioHSTULossConfig | None = None):
        super().__init__()
        self.cfg = cfg or AudioHSTULossConfig()

    def forward(
        self,
        logits: torch.Tensor,
        pos_mask: torch.Tensor,
        *,
        cand_mask: torch.Tensor | None = None,
        pos_weights: torch.Tensor | None = None,
        oad_neg_mask: torch.Tensor | None = None,
        skip_neg_mask: torch.Tensor | None = None,
        log_q_cand: torch.Tensor | None = None,
        q_pos: torch.Tensor | None = None,
        sim_pm: torch.Tensor | None = None,
        g_u: torch.Tensor | None = None,
    ) -> AudioHSTULossOutput:
        """Compute log-Q debiased InfoNCE + prototype load-balance/diversity + one-and-done & skip margins.

        Args:
          logits: `(B, C)` candidate scores from `AudioHSTUColBERT`.
          pos_mask: `(B, C)` boolean mask of positive target candidates (supports multi-positive `k_causal`).
          cand_mask: optional `(B, C)` boolean mask of valid candidates (False => padded/excluded).
          pos_weights: optional `(B, C)` non-negative graded weights (e.g. `1.5` sticky, `1.0` exploratory).
          oad_neg_mask: optional `(B, C)` boolean mask of Tier `-1` one-and-done soft negatives.
          skip_neg_mask: optional `(B, C)` boolean mask of Tier `-2` skipped hard negatives.
          log_q_cand: optional `(C,)` or `(B, C)` sampling log-probability `log Q(c)` for sampled-softmax
            popularity debiasing (`logits_infonce = logits - log_q_cand`, P1 for `ug1k` `ultra_underground`).
          q_pos: optional `(B, K_u, 8, Da)` positive prototypes for diversity regularization (P1).
          sim_pm: optional `(B, C, K_u, 8)` prototype-candidate similarities for load-balancing (P1).
          g_u: optional `(B, 8)` per-user aspect gate weights.
        """
        B, C = logits.shape
        device = logits.device
        zero = logits.new_zeros((), dtype=torch.float32)

        cm = (
            torch.ones((B, C), device=device, dtype=torch.bool)
            if cand_mask is None
            else cand_mask.to(device=device, dtype=torch.bool)
        )
        pm = pos_mask.to(device=device, dtype=torch.bool) & cm

        # Clamp logits symmetrically to prevent exp overflow and guarantee calibrated bpp
        lim = float(self.cfg.logit_clamp)
        log_f = logits.float().clamp(-lim, lim)

        # P1: Sampled-softmax log-Q popularity debiasing applied to InfoNCE logits only.
        # Default (`corrected_logq=False`): centered log-Q over valid candidates (existing behavior).
        # Opt-in (`corrected_logq=True`, arXiv:2507.09331 RecSys 2025): positive targets are deterministic
        # (prob=1, zero log-Q shift); negatives are importance-weighted by proposal Q'(n) = Q(n) / (1 - Q_pos)
        # excluding positive probability mass, with dynamic denominator normalization -log(K_neg).
        if log_q_cand is not None:
            lq = torch.nan_to_num(log_q_cand.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=-20.0)
            if lq.ndim == 1:
                lq = lq.unsqueeze(0).expand(B, C)
            cm_f = cm.float()
            if self.cfg.corrected_logq:
                neg_mask = cm & (~pm)
                neg_f = neg_mask.float()
                k_neg = neg_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                log_k_neg = torch.log(k_neg)
                q_pos_mass = (torch.exp(lq.clamp(-40.0, 0.0)) * pm.float()).sum(dim=-1, keepdim=True).clamp(0.0, 1.0 - 1e-6)
                log_one_minus_q_pos = torch.log1p(-q_pos_mass)
                neg_log_infonce = (log_f - (lq - log_one_minus_q_pos) - log_k_neg).clamp(-lim, lim)
                log_infonce = torch.where(pm, log_f, neg_log_infonce)
            else:
                lq_valid_mean = (lq * cm_f).sum(dim=-1, keepdim=True) / cm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                lq_centered = (lq - lq_valid_mean) * cm_f
                log_infonce = (log_f - lq_centered).clamp(-lim, lim)
        else:
            log_infonce = log_f

        # Ensure softmax never receives an all-masked row
        row_has_cand = cm.any(dim=-1)
        cm_safe = cm.clone()
        k0 = torch.zeros_like(cm_safe)
        k0[:, 0] = ~row_has_cand
        cm_safe = cm_safe | k0
        masked_logits = log_infonce.masked_fill(~cm_safe, -1e4)
        log_probs = F.log_softmax(masked_logits, dim=-1)  # (B, C)

        # 1. Bounded Calibrated Multi-Positive InfoNCE (log-Q debiased, weighted by sticky vs exploratory tier)
        if pos_weights is not None:
            pw = torch.where(pm, pos_weights.float().clamp_min(0.0), torch.zeros_like(log_f))
        else:
            pw = pm.float()
        pw_sum = pw.sum(dim=-1, keepdim=True)  # (B, 1)
        row_has_pos = (pw_sum.squeeze(-1) > 0.0) & row_has_cand
        target_dist = pw / pw_sum.clamp_min(1e-6)

        eps_ls = float(self.cfg.label_smoothing)
        if eps_ls > 0.0:
            unif = cm.float() / cm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            target_infonce = (1.0 - eps_ls) * target_dist + eps_ls * unif
        else:
            target_infonce = target_dist

        ce_row = -(target_infonce * log_probs).sum(dim=-1)
        n_pos_rows = row_has_pos.float().sum()
        l_infonce = torch.where(
            n_pos_rows > 0.0,
            (ce_row * row_has_pos.float()).sum() / n_pos_rows.clamp_min(1.0),
            zero,
        )

        # 2. P1: Prototype load-balancing + off-diagonal diversity across K_u prototypes (replaces redundant ListNet!)
        l_proto = zero
        if float(self.cfg.proto_balance_weight) > 0.0:
            # 2a. Prototype orthogonality / diversity across K_u prototypes per user & aspect
            if q_pos is not None and int(q_pos.shape[1]) > 1:
                qp = q_pos.float()  # (B, K_u, 8, Da)
                K_u = int(qp.shape[1])
                gram_p = torch.einsum("bmad,bnad->bamn", qp, qp)  # (B, 8, K_u, K_u)
                off_p = ~torch.eye(K_u, device=device, dtype=torch.bool)
                div_per_ba = (gram_p.pow(2) * off_p.float()[None, None, :, :]).sum(dim=(-2, -1)) / float(K_u * (K_u - 1))
                if g_u is not None:
                    l_div = (div_per_ba * g_u.float().detach()).sum(dim=-1).mean()
                else:
                    l_div = div_per_ba.mean()
                l_proto = l_proto + l_div

            # 2b. Soft prototype assignment load-balancing over positive candidates (Switch/MoE balance loss)
            if sim_pm is not None and int(sim_pm.shape[2]) > 1:
                # sim_pm: (B, C, K_u, 8) -> aggregate across aspects with g_u -> (B, C, K_u)
                if g_u is not None:
                    s_bck = (sim_pm.float() * g_u.float().detach()[:, None, None, :]).sum(dim=-1)
                else:
                    s_bck = sim_pm.float().mean(dim=-1)
                K_u = int(s_bck.shape[-1])
                assign_p = torch.softmax(s_bck / max(float(self.cfg.proto_usage_temp), 1e-3), dim=-1)  # (B, C, K_u)
                # Weight over positive candidates across the batch
                pos_w_flat = pm.float() * row_has_pos.float().unsqueeze(-1)  # (B, C)
                n_pos_tot = pos_w_flat.sum()
                bar_p = (assign_p * pos_w_flat.unsqueeze(-1)).sum(dim=(0, 1)) / n_pos_tot.clamp_min(1.0)  # (K_u,)
                l_load = torch.where(
                    n_pos_tot > 0.0,
                    (float(K_u) * bar_p.pow(2).sum() - 1.0).clamp_min(0.0),
                    zero,
                )
                l_proto = l_proto + l_load

        # Optional legacy ListNet (default weight 0.0; dropped in favor of proto_balance)
        if float(self.cfg.listnet_weight) > 0.0:
            rel = torch.where(pm, pw, torch.full_like(log_f, -1e4))
            rel_safe = rel.masked_fill(~cm_safe, -1e4)
            p_true = torch.softmax(rel_safe, dim=-1) * pm.float()
            p_true = p_true / p_true.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            kl_row = (p_true * (torch.log(p_true.clamp_min(1e-8)) - log_probs)).sum(dim=-1)
            l_listnet = torch.where(
                n_pos_rows > 0.0,
                (kl_row * row_has_pos.float()).sum() / n_pos_rows.clamp_min(1.0),
                zero,
            )
        else:
            l_listnet = zero

        # Mean positive score per user for pairwise negative margin losses (on raw calibrated logits)
        pos_mean = (log_f * target_dist).sum(dim=-1, keepdim=True)  # (B, 1)

        # 3. One-and-Done Tier -1 soft-negative margin loss (P0-6: exclusive home of Tier -1!)
        if oad_neg_mask is not None and float(self.cfg.oad_margin_weight) > 0.0:
            om = oad_neg_mask.to(device=device, dtype=torch.bool) & cm & (~pm)
            oad_hinge = F.softplus(log_f - pos_mean + float(self.cfg.oad_margin)) * om.float()
            n_oad = (om & row_has_pos.unsqueeze(-1)).float().sum()
            l_oad = torch.where(
                n_oad > 0.0,
                (oad_hinge * row_has_pos.unsqueeze(-1).float()).sum() / n_oad.clamp_min(1.0),
                zero,
            )
        else:
            l_oad = zero

        # 4. Skip Tier -2 hard-negative margin loss
        if skip_neg_mask is not None and float(self.cfg.skip_veto_weight) > 0.0:
            sm = skip_neg_mask.to(device=device, dtype=torch.bool) & cm & (~pm)
            skip_hinge = F.softplus(log_f - pos_mean + float(self.cfg.skip_margin)) * sm.float()
            n_skip = (sm & row_has_pos.unsqueeze(-1)).float().sum()
            l_skip = torch.where(
                n_skip > 0.0,
                (skip_hinge * row_has_pos.unsqueeze(-1).float()).sum() / n_skip.clamp_min(1.0),
                zero,
            )
        else:
            l_skip = zero

        total = (
            float(self.cfg.infonce_weight) * l_infonce
            + float(self.cfg.proto_balance_weight) * l_proto
            + float(self.cfg.listnet_weight) * l_listnet
            + float(self.cfg.oad_margin_weight) * l_oad
            + float(self.cfg.skip_veto_weight) * l_skip
        )
        return AudioHSTULossOutput(
            total=total,
            infonce=l_infonce,
            proto_balance=l_proto,
            listnet=l_listnet,
            oad_margin=l_oad,
            skip_veto=l_skip,
        )
