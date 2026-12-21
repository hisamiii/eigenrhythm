"""Bounded calibrated InfoNCE + ListNet + graded negative/veto losses for `AudioHSTU-ColBERT` (`#731`)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class AudioHSTULossConfig:
    """Loss weighting for bounded calibrated InfoNCE, ListNet, one-and-done soft negs, and skip veto."""

    infonce_weight: float = 1.0
    listnet_weight: float = 0.35
    oad_margin_weight: float = 0.20
    oad_margin: float = 0.50
    skip_veto_weight: float = 0.25
    skip_margin: float = 1.00
    logit_clamp: float = 30.0
    label_smoothing: float = 0.02


@dataclass
class AudioHSTULossOutput:
    total: torch.Tensor
    infonce: torch.Tensor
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
    ) -> AudioHSTULossOutput:
        """Compute bounded calibrated InfoNCE + ListNet + one-and-done & skip margins.

        Args:
          logits: `(B, C)` candidate scores from `AudioHSTUColBERT`.
          pos_mask: `(B, C)` boolean mask of positive target candidates (supports multi-positive `k_causal`).
          cand_mask: optional `(B, C)` boolean mask of valid candidates (False => padded/excluded).
          pos_weights: optional `(B, C)` non-negative graded weights (e.g. `1.75` sticky, `1.0` exploratory).
          oad_neg_mask: optional `(B, C)` boolean mask of Tier `-1` one-and-done soft negatives.
          skip_neg_mask: optional `(B, C)` boolean mask of Tier `-2` skipped hard negatives.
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

        # Ensure softmax never receives an all-masked row
        row_has_cand = cm.any(dim=-1)
        cm_safe = cm.clone()
        k0 = torch.zeros_like(cm_safe)
        k0[:, 0] = ~row_has_cand
        cm_safe = cm_safe | k0
        masked_logits = log_f.masked_fill(~cm_safe, -1e4)
        log_probs = F.log_softmax(masked_logits, dim=-1)  # (B, C)

        # 1. Bounded Calibrated Multi-Positive InfoNCE (weighted by sticky vs exploratory tier)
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

        # 2. ListNet listwise distribution loss (softmax over graded positive relevance vs predicted probs)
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

        # Mean positive score per user for pairwise negative margin losses
        pos_mean = (log_f * target_dist).sum(dim=-1, keepdim=True)  # (B, 1)

        # 3. One-and-Done Tier -1 soft-negative margin loss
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
            + float(self.cfg.listnet_weight) * l_listnet
            + float(self.cfg.oad_margin_weight) * l_oad
            + float(self.cfg.skip_veto_weight) * l_skip
        )
        return AudioHSTULossOutput(
            total=total,
            infonce=l_infonce,
            listnet=l_listnet,
            oad_margin=l_oad,
            skip_veto=l_skip,
        )
