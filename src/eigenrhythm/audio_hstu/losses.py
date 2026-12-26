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


def shuffled_positives_null_control(
    pos_mask: torch.Tensor,
    pos_weights: torch.Tensor | None = None,
    *,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """#1026 P0-5 batch-internal null control: permute positive-target rows across the batch so each
    row is scored against another user's positives ("same loss, shuffled positives").

    A healthy ranker must sit near chance on this control (infonce ~ ln C, retrieval auc ~ 0.50);
    if the real loss barely moves under the shuffle, the objective is not measuring ranking quality.
    The permutation is drawn on CPU with an optional fixed `seed` (deterministic logs) and moved to
    the mask's device, so it works identically on CPU/CUDA/XLA.
    """
    if pos_mask.ndim != 2:
        raise ValueError(f"pos_mask must be 2D (B, C), got {tuple(pos_mask.shape)}")
    B = int(pos_mask.shape[0])
    if pos_weights is not None and pos_weights.shape != pos_mask.shape:
        raise ValueError(f"pos_weights shape {tuple(pos_weights.shape)} != pos_mask {tuple(pos_mask.shape)}")
    if B < 2:
        return pos_mask.clone(), (pos_weights.clone() if pos_weights is not None else None)
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    perm = torch.randperm(B, generator=gen).to(pos_mask.device)
    null_mask = pos_mask[perm].clone()
    null_weights = pos_weights[perm].clone() if pos_weights is not None else None
    return null_mask, null_weights


@dataclass
class AudioHSTULossConfig:
    """Loss weighting for log-Q debiased InfoNCE, prototype load-balance/diversity, one-and-done soft negs, and skip veto."""

    infonce_weight: float = 1.0
    proto_balance_weight: float = 0.05  # P1: replaces redundant ListNet (cos=0.997 with InfoNCE)
    xuser_unif_weight: float = 0.25     # #731 collapse fix: cross-user q_pos off-diag Gram uniformity
    q_vicreg_weight: float = 0.0        # Optional VICReg full-rank cov+var guard on user query Q (prevents Wiener PR collapse)
    hard_neg_weight: float = 0.0        # Optional top-K unshifted hard-negative InfoNCE (sharpens top-20 NDCG@20)
    hard_neg_k: int = 16
    gate_entropy_weight: float = 0.15   # #731 collapse fix: g_u population + per-user entropy guard
    listnet_weight: float = 0.0         # Deprecated/disabled by default (redundant with InfoNCE)
    oad_margin_weight: float = 0.18     # P0-6: Tier -1 handled strictly via soft negative margin (0.15-0.20)
    oad_margin: float = 0.50
    skip_veto_weight: float = 0.25
    skip_margin: float = 1.00
    logit_clamp: float = 30.0
    label_smoothing: float = 0.02
    proto_usage_temp: float = 0.10
    corrected_logq: bool = False  # arXiv:2507.09331 (RecSys 2025): exclude deterministic positive from Q
    pop_prior_alpha: float = 0.0  # Causal popularity prior (Menon et al. / PDA): 1.0 => Bayes-optimal s*(u,i) = PMI(u,i)!
    batch_hubness_alpha: float = 0.0  # #774: differentiable LOO batch QueryBank LogMeanExp hubness suppression
    batch_hubness_beta: float = 1.0
    mask_same_artist_negatives: bool = True  # Static-shape XLA-safe false-negative masking when artist IDs supplied


@dataclass
class AudioHSTULossOutput:
    total: torch.Tensor
    infonce: torch.Tensor
    proto_balance: torch.Tensor
    listnet: torch.Tensor
    oad_margin: torch.Tensor
    skip_veto: torch.Tensor
    xuser_unif: torch.Tensor | None = None
    gate_entropy: torch.Tensor | None = None
    hard_neg: torch.Tensor | None = None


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
        log_p_prior: torch.Tensor | None = None,
        q_pos: torch.Tensor | None = None,
        sim_pm: torch.Tensor | None = None,
        g_u: torch.Tensor | None = None,
        cand_artist_ids: torch.Tensor | None = None,
        exclude_artist_ids: torch.Tensor | None = None,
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

        # Static-shape XLA-safe same-artist false-negative masking (never masks true positives or explicit OAD/skip negs!)
        if cand_artist_ids is not None and bool(self.cfg.mask_same_artist_negatives) and C > 0:
            ca = cand_artist_ids.to(device=device, dtype=torch.long)
            if ca.ndim == 1:
                ca = ca.unsqueeze(0).expand(B, C)
            ca_valid = (ca >= 0) & cm
            same_art = torch.zeros((B, C), device=device, dtype=torch.bool)
            if exclude_artist_ids is not None:
                ea = exclude_artist_ids.to(device=device, dtype=torch.long)
                same_art = same_art | (((ca.unsqueeze(2) == ea.unsqueeze(1)) & (ea.unsqueeze(1) >= 0)).any(dim=-1) & ca_valid)
            # Also exclude other candidate tracks sharing an artist with any positive target in pm
            k_pos_cap = min(C, 32)
            pos_top_idx = torch.topk(pm.float(), k=k_pos_cap, dim=-1).indices  # (B, k_pos_cap)
            pos_top_ok = torch.gather(pm, 1, pos_top_idx)
            pos_top_art = torch.where(pos_top_ok, torch.gather(ca, 1, pos_top_idx), torch.full_like(pos_top_idx, -1))
            same_pos_art = ((ca.unsqueeze(2) == pos_top_art.unsqueeze(1)) & (pos_top_art.unsqueeze(1) >= 0)).any(dim=-1) & ca_valid
            same_art = same_art | same_pos_art
            explicit_neg = torch.zeros((B, C), device=device, dtype=torch.bool)
            if oad_neg_mask is not None:
                explicit_neg = explicit_neg | oad_neg_mask.to(device=device, dtype=torch.bool)
            if skip_neg_mask is not None:
                explicit_neg = explicit_neg | skip_neg_mask.to(device=device, dtype=torch.bool)
            fn_mask = same_art & (~pm) & (~explicit_neg)
            cm = cm & (~fn_mask)

        # Clamp raw model logits symmetrically to prevent exp overflow and guarantee calibrated bpp
        lim = float(self.cfg.logit_clamp)
        log_f = logits.float().clamp(-lim, lim)
        cm_f = cm.float()

        # #774: Differentiable leave-one-out batch QueryBank LogMeanExp hubness suppression.
        # Computes b_{u,j} = beta * logmeanexp_{u' != u, cm[u',j]}(log_f[u',j] / beta) and subtracts
        # alpha * b_{u,j} from log_f, directly suppressing universal user-manifold hubs during training!
        hub_alpha = float(self.cfg.batch_hubness_alpha)
        if hub_alpha > 0.0 and B >= 2 and C > 0:
            hub_beta = max(float(self.cfg.batch_hubness_beta), 1e-3)
            scaled = log_f / hub_beta  # (B, C)
            if B <= 64:
                off_eye = ~torch.eye(B, device=device, dtype=torch.bool)  # (B, B)
                # m_loo[u, u', c] = True iff u' != u and candidate c is valid for user u'
                m_loo = off_eye.unsqueeze(-1) & cm.unsqueeze(0)  # (B, B, C)
                has_ref = m_loo.any(dim=1)  # (B, C)
                s_exp = scaled.unsqueeze(0).expand(B, B, C)
                # Guard all-masked columns via a safe sentinel so logsumexp never produces -inf/NaN
                s_masked = s_exp.masked_fill(~m_loo, -1e4)
                lse_loo = torch.logsumexp(s_masked, dim=1)  # (B, C)
                cnt_loo = m_loo.float().sum(dim=1).clamp_min(1.0)  # (B, C)
                b_hub = torch.where(has_ref, hub_beta * (lse_loo - torch.log(cnt_loo)), torch.zeros_like(log_f))
            else:
                has_ref = cm.any(dim=0, keepdim=True)  # (1, C)
                s_masked = scaled.masked_fill(~cm, -1e4)
                lse_col = torch.logsumexp(s_masked, dim=0, keepdim=True)
                cnt_col = cm_f.sum(dim=0, keepdim=True).clamp_min(1.0)
                b_hub = torch.where(has_ref, hub_beta * (lse_col - torch.log(cnt_col)), torch.zeros_like(log_f))
            # Center per user across valid candidates so global logit scale is preserved
            b_mean = (b_hub * cm_f).sum(dim=-1, keepdim=True) / cm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            log_f = (log_f - hub_alpha * ((b_hub - b_mean) * cm_f)).clamp(-lim, lim)

        # Optional causal popularity prior (Menon et al. ICLR 2021 / PDA):
        # Adding alpha * log P_train(c) to training logits (dropped at inference!) makes the Bayes-optimal
        # model logit equal to PMI(u, i) = log[P(i|u) / P_train(i)] when alpha=1.0, eliminating global
        # popularity shortcuts on heavy-tailed graphs (gini=0.952) without altering inference!
        pop_alpha = float(self.cfg.pop_prior_alpha)
        if log_p_prior is not None and pop_alpha > 0.0:
            lp = torch.nan_to_num(log_p_prior.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=-20.0)
            if lp.ndim == 1:
                lp = lp.unsqueeze(0).expand(B, C)
            lp_mean = (lp * cm_f).sum(dim=-1, keepdim=True) / cm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            log_eff = log_f + pop_alpha * ((lp - lp_mean) * cm_f)
            infonce_lim = max(lim, 60.0)
        else:
            log_eff = log_f
            infonce_lim = lim

        # P1: Sampled-softmax log-Q popularity debiasing applied to InfoNCE logits only.
        # Default (`corrected_logq=False`): centered log-Q over valid candidates (existing behavior).
        # Opt-in (`corrected_logq=True`, arXiv:2507.09331 RecSys 2025): positive targets are deterministic
        # (prob=1, zero log-Q shift); negatives are importance-weighted by proposal Q'(n) = Q(n) / (1 - Q_pos)
        # excluding positive probability mass, with dynamic denominator normalization -log(K_neg).
        if log_q_cand is not None:
            lq = torch.nan_to_num(log_q_cand.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=-20.0)
            if lq.ndim == 1:
                lq = lq.unsqueeze(0).expand(B, C)
            if self.cfg.corrected_logq:
                neg_mask = cm & (~pm)
                neg_f = neg_mask.float()
                k_neg = neg_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                log_k_neg = torch.log(k_neg)
                q_pos_mass = (torch.exp(lq.clamp(-40.0, 0.0)) * pm.float()).sum(dim=-1, keepdim=True).clamp(0.0, 1.0 - 1e-6)
                log_one_minus_q_pos = torch.log1p(-q_pos_mass)
                neg_log_infonce = (log_eff - (lq - log_one_minus_q_pos) - log_k_neg).clamp(-infonce_lim, infonce_lim)
                log_infonce = torch.where(pm, log_eff.clamp(-infonce_lim, infonce_lim), neg_log_infonce)
            else:
                lq_valid_mean = (lq * cm_f).sum(dim=-1, keepdim=True) / cm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                lq_centered = (lq - lq_valid_mean) * cm_f
                log_infonce = (log_eff - lq_centered).clamp(-infonce_lim, infonce_lim)
        else:
            log_infonce = log_eff.clamp(-infonce_lim, infonce_lim)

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
        # Killer #12: condition all prototype/query/gate aux losses strictly on `row_has_pos` so rows with
        # zero genuine positive targets contribute exact 0.0 loss and 0.0 gradient!
        row_pos_f = row_has_pos.float()  # (B,)
        l_proto = zero
        if float(self.cfg.proto_balance_weight) > 0.0:
            # 2a. Prototype orthogonality / diversity across K_u prototypes per user & active aspect
            # Note: average over ALL active aspects (not g_u.detach()), so low-weight aspects cannot collapse!
            if q_pos is not None and B > 0 and int(q_pos.shape[1]) > 1:
                qp = q_pos.float()  # (B, K_u, 8, Da)
                K_u = int(qp.shape[1])
                gram_p = torch.einsum("bmad,bnad->bamn", qp, qp)  # (B, 8, K_u, K_u)
                off_p = ~torch.eye(K_u, device=device, dtype=torch.bool)
                div_per_ba = (gram_p.pow(2) * off_p.float()[None, None, :, :]).sum(dim=(-2, -1)) / float(K_u * (K_u - 1))
                qp_pos_norm = (qp.norm(dim=-1) * row_pos_f[:, None, None]).sum(dim=(0, 1)) / (
                    n_pos_rows.clamp_min(1.0) * float(K_u)
                )
                active_a = (qp_pos_norm > 1e-4).float()  # (8,)
                n_act = active_a.sum().clamp_min(1.0)
                div_per_b = (div_per_ba * active_a.unsqueeze(0)).sum(dim=-1) / n_act
                l_div = torch.where(
                    n_pos_rows > 0.0,
                    (div_per_b * row_pos_f).sum() / n_pos_rows.clamp_min(1.0),
                    zero,
                )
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
                pos_w_flat = pm.float() * row_pos_f.unsqueeze(-1)  # (B, C)
                n_pos_tot = pos_w_flat.sum()
                bar_p = (assign_p * pos_w_flat.unsqueeze(-1)).sum(dim=(0, 1)) / n_pos_tot.clamp_min(1.0)  # (K_u,)
                l_load = torch.where(
                    n_pos_tot > 0.0,
                    (float(K_u) * bar_p.pow(2).sum() - 1.0).clamp_min(0.0),
                    zero,
                )
                l_proto = l_proto + l_load

        # 2c. #731 collapse fix: Cross-user q_pos batch-uniformity (conditioned on row_has_pos!)
        l_xuser = zero
        if float(self.cfg.xuser_unif_weight) > 0.0 and q_pos is not None and B > 1:
            qp_f = q_pos.float()  # (B, K_u, 8, Da)
            q_mean = qp_f.mean(dim=1)  # (B, 8, Da)
            q_mean_norm = q_mean.norm(dim=-1, keepdim=True)
            q_bar = torch.where(q_mean_norm > 1e-6, q_mean / q_mean_norm.clamp_min(1e-6), torch.zeros_like(q_mean))
            gram_u = torch.einsum("bad,cad->abc", q_bar, q_bar)  # (8, B, B)
            off_u = (~torch.eye(B, device=device, dtype=torch.bool)) & row_has_pos.unsqueeze(1) & row_has_pos.unsqueeze(0)
            n_pairs = off_u.float().sum()
            # Penalize squared off-diagonal cosine across distinct positive-target users on active aspects
            off_sq = (gram_u.pow(2) * off_u.float().unsqueeze(0)).sum(dim=(-2, -1)) / n_pairs.clamp_min(1.0)  # (8,)
            qp_pos_norm = (qp_f.norm(dim=-1) * row_pos_f[:, None, None]).sum(dim=(0, 1)) / (
                n_pos_rows.clamp_min(1.0) * float(max(1, int(qp_f.shape[1])))
            )
            active_a = (qp_pos_norm > 1e-4).float()
            l_xuser = torch.where(
                n_pairs > 0.0,
                (off_sq * active_a).sum() / active_a.sum().clamp_min(1.0),
                zero,
            )

        # 2d. #731 collapse fix: Aspect-gate g_u entropy / load-balance regularizer (conditioned on row_has_pos!)
        l_gate = zero
        if float(self.cfg.gate_entropy_weight) > 0.0 and g_u is not None and B > 0:
            gf = g_u.float().clamp_min(0.0)  # (B, 8)
            M_g = int(gf.shape[-1])
            active_g = torch.ones((M_g,), device=device, dtype=torch.float32)
            # Only exclude aspect 7 (v_taste_direct) when pure_audio_only explicitly zeroed q_pos[:, :, 7, :]
            if q_pos is not None and M_g >= 8:
                q7_act = (q_pos.float()[:, :, 7, :].norm(dim=-1).amax() > 1e-5).to(dtype=torch.float32)
                active_g = torch.cat([active_g[:7], q7_act.unsqueeze(0), active_g[8:]], dim=0)
            m_act = active_g.sum().clamp_min(1.0)
            max_ent = torch.log(m_act)
            # Population-level balance over positive-target rows only
            g_pop = (gf * row_pos_f.unsqueeze(-1)).sum(dim=0) / n_pos_rows.clamp_min(1.0)  # (8,)
            h_pop = -(g_pop * torch.log(g_pop.clamp_min(1e-8)) * active_g).sum()
            kl_pop = (max_ent - h_pop).clamp_min(0.0)
            # Gentle per-user entropy floor over positive-target rows only
            h_user_row = -(gf * torch.log(gf.clamp_min(1e-8)) * active_g.unsqueeze(0)).sum(dim=-1)
            h_user = (h_user_row * row_pos_f).sum() / n_pos_rows.clamp_min(1.0)
            kl_user = (max_ent - h_user).clamp_min(0.0)
            l_gate = torch.where(n_pos_rows > 0.0, 0.75 * kl_pop + 0.25 * kl_user, zero)

        # 2e. Optional VICReg full-rank covariance/variance guard on user mean queries (conditioned on row_has_pos!)
        l_q_vicreg = zero
        if float(self.cfg.q_vicreg_weight) > 0.0 and q_pos is not None and B > 2:
            qp_f = q_pos.float()
            q_mean = qp_f.mean(dim=1)  # (B, 8, Da)
            q_n = q_mean.norm(dim=-1, keepdim=True)
            q_bar = torch.where(q_n > 1e-6, q_mean / q_n.clamp_min(1e-6), torch.zeros_like(q_mean))
            Da_q = int(q_bar.shape[-1])
            q_mean_pos = (q_bar * row_pos_f[:, None, None]).sum(dim=0, keepdim=True) / n_pos_rows.clamp_min(1.0)
            q_c = (q_bar - q_mean_pos) * row_pos_f[:, None, None]  # (B, 8, Da)
            cov_q = torch.einsum("bai,baj->aij", q_c, q_c) / (n_pos_rows - 1.0).clamp_min(1.0)  # (8, Da, Da)
            off_d = (~torch.eye(Da_q, device=device, dtype=torch.bool)).float().unsqueeze(0)
            cov_pen = (cov_q.pow(2) * off_d).sum(dim=(-2, -1)) / float(Da_q)
            std_q = torch.sqrt((q_c.pow(2).sum(dim=0) / n_pos_rows.clamp_min(1.0)).clamp_min(0.0) + 1e-6)  # (8, Da)
            target_std = 1.0 / math.sqrt(float(Da_q))
            var_pen = F.relu(target_std - std_q).mean(dim=-1)
            qp_pos_norm = (qp_f.norm(dim=-1) * row_pos_f[:, None, None]).sum(dim=(0, 1)) / (
                n_pos_rows.clamp_min(1.0) * float(max(1, int(qp_f.shape[1])))
            )
            active_a = (qp_pos_norm > 1e-4).float()
            l_q_vicreg = torch.where(
                n_pos_rows > 2.0,
                ((cov_pen + var_pen) * active_a).sum() / active_a.sum().clamp_min(1.0),
                zero,
            )

        # 2f. Optional top-K unshifted per-positive hard-negative InfoNCE (sharpens top-20 NDCG@20 directly).
        # Step-0 fix (docs/V4_FRONTIER_RESEARCH.md Axis 5): replace scalar-averaged `p_mean_hn` across all
        # k_causal=24 multi-genre positives with exact per-positive contrast:
        #   -log_softmax([s_p, h_1, ..., h_Kh])[0] == softplus(logsumexp(h_logits) - s_p)
        # weighted across individual positives via `target_dist` (100% static-shape XLA-safe!).
        l_hard_neg = zero
        if float(self.cfg.hard_neg_weight) > 0.0 and C > 1:
            neg_m = cm & (~pm)
            k_h = min(int(self.cfg.hard_neg_k), max(1, C - 1))
            neg_sc = log_f.detach().masked_fill(~neg_m, -1e4)
            h_idx = torch.topk(neg_sc, k=k_h, dim=-1).indices  # (B, K_h)
            h_valid = torch.gather(neg_m, 1, h_idx)
            has_hn = row_has_pos & neg_m.any(dim=-1)
            h_logits = torch.gather(log_f, 1, h_idx).masked_fill(~h_valid, -1e4)
            h_logits_safe = torch.where(has_hn.unsqueeze(-1), h_logits, torch.zeros_like(h_logits))
            lse_neg = torch.logsumexp(h_logits_safe, dim=-1, keepdim=True)  # (B, 1)
            per_pos_hn = F.softplus(lse_neg - log_f)  # (B, C)
            hn_row = (per_pos_hn * target_dist).sum(dim=-1)  # (B,)
            n_hn = has_hn.float().sum()
            l_hard_neg = torch.where(
                n_hn > 0.0,
                (hn_row * has_hn.float()).sum() / n_hn.clamp_min(1.0),
                zero,
            )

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
            + float(self.cfg.xuser_unif_weight) * l_xuser
            + float(self.cfg.q_vicreg_weight) * l_q_vicreg
            + float(self.cfg.hard_neg_weight) * l_hard_neg
            + float(self.cfg.gate_entropy_weight) * l_gate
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
            xuser_unif=l_xuser,
            gate_entropy=l_gate,
            hard_neg=l_hard_neg,
        )
