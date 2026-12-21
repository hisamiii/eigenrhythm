"""Phase 3b Offline Discovery-RL / Direct Preference Optimization (`#581`).

Flag-gated preference post-training stage (OFF by default in SFT) that refines a converged
SFT `UserTasteTransformer` on offline discovery preferences:
  - `chosen`: unseen completed tracks that drive long-session return.
  - `rejected`: hard negatives, implicit skips (`dt < 0.4 * dur_prev` or `completion_ratio < skip_threshold`),
    and high-logit popularity traps.
  - KL-anchored to the frozen SFT `UserTasteTransformer` reference model.
  - Inverse-popularity novelty weighting so unseen long-tail discoveries receive higher weight
    than mainstream popularity traps.

All forward paths are strictly fp32 in the loss kernel, branchless (0 `torch._dynamo` graph breaks
when `return_metrics=False`), and fail-closed on non-finite inputs.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eigenrhythm.device import is_tpu_device
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TrackAudioFeatures,
    UserTasteTransformer,
    catalog_table_from_buffers,
    register_catalog_table_buffers,
)


@dataclass
class TasteXfmrDPOConfig:
    """Hyperparameters for Phase 3b KL-anchored inverse-popularity DPO post-training."""

    beta: float = 0.10
    kl_anchor_weight: float = 0.10
    label_smoothing: float = 0.0
    novelty_alpha: float = 0.50
    novelty_pop_ref: float = 1e-3
    novelty_min_weight: float = 0.25
    novelty_max_weight: float = 4.0
    novelty_eps: float = 1e-8
    normalize_novelty_weights: bool = True
    skip_dt_ratio: float = 0.40  # dt < 0.4 * dur_prev => implicit skip
    chosen_min_completion: float = 0.80
    pop_trap_quantile: float = 0.85
    logit_scale_anchor_weight: float = 0.10
    max_logit_scale_drift: float = 0.25

    def __post_init__(self) -> None:
        if float(self.beta) <= 0.0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if float(self.kl_anchor_weight) < 0.0:
            raise ValueError(f"kl_anchor_weight must be >= 0, got {self.kl_anchor_weight}")
        if not (0.0 <= float(self.label_smoothing) < 0.5):
            raise ValueError(f"label_smoothing must be in [0, 0.5), got {self.label_smoothing}")
        if float(self.novelty_alpha) < 0.0:
            raise ValueError(f"novelty_alpha must be >= 0, got {self.novelty_alpha}")
        if not (0.0 < float(self.novelty_min_weight) <= float(self.novelty_max_weight)):
            raise ValueError("novelty weight bounds must satisfy 0 < min_weight <= max_weight")
        if float(self.novelty_pop_ref) <= 0.0 or float(self.novelty_eps) <= 0.0:
            raise ValueError("novelty_pop_ref and novelty_eps must be > 0")
        if not (0.0 < float(self.skip_dt_ratio) < 1.0):
            raise ValueError(f"skip_dt_ratio must be in (0, 1), got {self.skip_dt_ratio}")
        if float(self.logit_scale_anchor_weight) < 0.0:
            raise ValueError(
                f"logit_scale_anchor_weight must be >= 0, got {self.logit_scale_anchor_weight}"
            )
        if float(self.max_logit_scale_drift) < 0.0:
            raise ValueError(
                f"max_logit_scale_drift must be >= 0, got {self.max_logit_scale_drift}"
            )


def is_implicit_skip(
    dt_sec: torch.Tensor | np.ndarray,
    dur_prev_sec: torch.Tensor | np.ndarray,
    *,
    skip_dt_ratio: float = 0.40,
) -> torch.Tensor | np.ndarray:
    """Detect implicit skips where inter-play gap satisfies `0 <= dt < skip_dt_ratio * dur_prev`.

    Safely returns `False` when `dur_prev <= 0` or either value is non-finite.
    """
    ratio = float(skip_dt_ratio)
    if isinstance(dt_sec, torch.Tensor) or isinstance(dur_prev_sec, torch.Tensor):
        dt = torch.as_tensor(dt_sec, dtype=torch.float32)
        dur = torch.as_tensor(dur_prev_sec, dtype=torch.float32, device=dt.device)
        finite = torch.isfinite(dt) & torch.isfinite(dur)
        return finite & (dur > 0.0) & (dt >= 0.0) & (dt < ratio * dur)
    dt_np = np.asarray(dt_sec, dtype=np.float64)
    dur_np = np.asarray(dur_prev_sec, dtype=np.float64)
    finite = np.isfinite(dt_np) & np.isfinite(dur_np)
    return finite & (dur_np > 0.0) & (dt_np >= 0.0) & (dt_np < ratio * dur_np)


def compute_inverse_pop_novelty_weights(
    chosen_pop: torch.Tensor,
    *,
    alpha: float = 0.50,
    pop_ref: float = 1e-3,
    min_weight: float = 0.25,
    max_weight: float = 4.0,
    eps: float = 1e-8,
    valid_mask: torch.Tensor | None = None,
    normalize: bool = False,
) -> torch.Tensor:
    """Compute inverse-popularity novelty weights `clamp((pop_ref / (p + eps)) ** alpha, min, max)`.

    Strictly monotone decreasing in `chosen_pop` whenever `alpha > 0` and unclamped:
    unseen niche tracks (`p1 < p2`) receive strictly higher weight (`w(p1) > w(p2)`).
    Non-finite or negative popularity values are safely sanitized to `pop_ref` (neutral weight `1.0`).
    """
    p = chosen_pop.float()
    finite = torch.isfinite(p) & (p >= 0.0)
    p_safe = torch.where(finite, p, torch.full_like(p, float(pop_ref)))
    ratio = float(pop_ref) / (p_safe + float(eps))
    w = ratio.clamp(min=1e-12).pow(float(alpha))
    w = w.clamp(min=float(min_weight), max=float(max_weight))
    if valid_mask is not None:
        vm = valid_mask.to(device=w.device, dtype=torch.bool)
        w = torch.where(vm, w, torch.zeros_like(w))
        if normalize:
            denom = w.sum() / vm.float().sum().clamp(min=1.0)
            w = w / denom.clamp(min=1e-6)
    elif normalize:
        w = w / w.mean().clamp(min=1e-6)
    return w


class TasteXfmrDPOLoss(nn.Module):
    """KL-anchored inverse-popularity DPO loss for Phase 3b offline discovery-RL.

    Optimizes preference pairs `(y_w, y_l)` where:
      - `y_w` (`chosen`): unseen completed long-session-return tracks.
      - `y_l` (`rejected`): hard negatives / implicit skips (`dt < 0.4 * dur_prev`) /
        high-logit popularity traps.

    Anchored to the frozen SFT reference `UserTasteTransformer` via both the DPO implicit
    reward margin `h = beta * ((s_pi(y_w) - s_pi(y_l)) - (s_ref(y_w) - s_ref(y_l)))` AND an
    explicit KL regularization term (full-candidate KL when full candidate logits are given,
    else pairwise score-drift penalty). When `policy == ref`, `h == 0`, `kl == 0`, and the
    unweighted DPO objective equals exact `ln(2)`.
    """

    def __init__(self, cfg: TasteXfmrDPOConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else TasteXfmrDPOConfig()

    def forward(
        self,
        policy_chosen_scores: torch.Tensor,
        policy_rejected_scores: torch.Tensor,
        ref_chosen_scores: torch.Tensor,
        ref_rejected_scores: torch.Tensor,
        *,
        chosen_pop: torch.Tensor | None = None,
        pair_valid_mask: torch.Tensor | None = None,
        policy_logits_full: torch.Tensor | None = None,
        ref_logits_full: torch.Tensor | None = None,
        cand_valid_mask: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        s_pi_w = policy_chosen_scores.float()
        s_pi_l = policy_rejected_scores.float()
        s_ref_w = ref_chosen_scores.detach().float()
        s_ref_l = ref_rejected_scores.detach().float()

        if s_pi_w.shape != s_pi_l.shape or s_pi_w.shape != s_ref_w.shape or s_pi_w.shape != s_ref_l.shape:
            raise ValueError(
                "All four score tensors must share the same shape, got "
                f"{tuple(s_pi_w.shape)}, {tuple(s_pi_l.shape)}, {tuple(s_ref_w.shape)}, {tuple(s_ref_l.shape)}"
            )

        if pair_valid_mask is not None:
            vm = pair_valid_mask.to(device=s_pi_w.device, dtype=torch.bool)
        else:
            vm = torch.ones_like(s_pi_w, dtype=torch.bool)

        policy_margin = s_pi_w - s_pi_l
        ref_margin = s_ref_w - s_ref_l
        reward_margin = float(c.beta) * (policy_margin - ref_margin)

        eps = float(c.label_smoothing)
        if eps > 0.0:
            per_pair_dpo = -(1.0 - eps) * F.logsigmoid(reward_margin) - eps * F.logsigmoid(-reward_margin)
        else:
            per_pair_dpo = -F.logsigmoid(reward_margin)

        if chosen_pop is not None:
            w_nov = compute_inverse_pop_novelty_weights(
                chosen_pop.to(device=s_pi_w.device),
                alpha=float(c.novelty_alpha),
                pop_ref=float(c.novelty_pop_ref),
                min_weight=float(c.novelty_min_weight),
                max_weight=float(c.novelty_max_weight),
                eps=float(c.novelty_eps),
                valid_mask=vm,
                normalize=bool(c.normalize_novelty_weights),
            )
        else:
            w_nov = vm.float()

        valid_weight_sum = w_nov.sum().clamp(min=1e-6)
        has_valid = vm.any()
        safe_dpo = torch.where(vm, per_pair_dpo * w_nov, torch.zeros_like(per_pair_dpo))
        loss_dpo = torch.where(has_valid, safe_dpo.sum() / valid_weight_sum, safe_dpo.new_zeros(()))

        # Explicit reverse KL anchor KL(pi_theta || pi_ref) to frozen SFT reference (exact 0.0 when policy == ref).
        # Reverse (mode-seeking) KL satisfies 0 * log(0) = 0, letting the policy suppress rejected
        # popularity traps and skipped tracks without incurring linear mode-covering blowup.
        if policy_logits_full is not None and ref_logits_full is not None:
            p_full = policy_logits_full.float()
            r_full = ref_logits_full.detach().float()
            if cand_valid_mask is not None:
                cvm = cand_valid_mask.to(device=p_full.device, dtype=torch.bool)
                # Ensure at least slot 0 is valid per row (branchless)
                row_any = cvm.any(dim=-1)
                c0 = torch.zeros_like(cvm)
                c0[:, 0] = ~row_any
                cvm_safe = cvm | c0
                p_masked = p_full.masked_fill(~cvm_safe, -1e9)
                r_masked = r_full.masked_fill(~cvm_safe, -1e9)
                log_p = F.log_softmax(p_masked, dim=-1)
                log_r = F.log_softmax(r_masked, dim=-1)
                prob_p = torch.softmax(p_masked, dim=-1).masked_fill(~cvm_safe, 0.0)
                row_kl = (prob_p * (log_p - log_r).masked_fill(~cvm_safe, 0.0)).sum(dim=-1)
                safe_row_kl = torch.where(row_any, row_kl, torch.zeros_like(row_kl))
                loss_kl = safe_row_kl.sum() / row_any.float().sum().clamp(min=1.0)
            else:
                log_p = F.log_softmax(p_full, dim=-1)
                log_r = F.log_softmax(r_full, dim=-1)
                prob_p = torch.softmax(p_full, dim=-1)
                loss_kl = (prob_p * (log_p - log_r)).sum(dim=-1).mean()
            loss_kl = loss_kl.clamp(min=0.0)
        else:
            drift_sq = 0.5 * ((s_pi_w - s_ref_w).pow(2) + (s_pi_l - s_ref_l).pow(2))
            safe_drift = torch.where(vm, drift_sq, torch.zeros_like(drift_sq))
            loss_kl = torch.where(has_valid, safe_drift.sum() / vm.float().sum().clamp(min=1.0), safe_drift.new_zeros(()))

        total = loss_dpo + float(c.kl_anchor_weight) * loss_kl

        if not return_metrics:
            return total, {}

        vm_f = vm.float()
        vm_denom = vm_f.sum().clamp(min=1.0)
        win_acc = (((policy_margin > 0.0).float() * vm_f).sum() / vm_denom).detach().item()
        mean_margin = ((policy_margin * vm_f).sum() / vm_denom).detach().item()
        mean_ref_margin = ((ref_margin * vm_f).sum() / vm_denom).detach().item()
        mean_nov_w = (w_nov.sum() / vm_denom).detach().item()
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_dpo": float(loss_dpo.detach().item()),
            "loss_kl": float(loss_kl.detach().item()),
            "dpo_win_acc": float(win_acc),
            "dpo_policy_margin": float(mean_margin),
            "dpo_ref_margin": float(mean_ref_margin),
            "dpo_mean_novelty_weight": float(mean_nov_w),
            "dpo_ln2_baseline": float(math.log(2.0)),
        }
        return total, metrics


@torch.no_grad()
def mine_dpo_preference_indices(
    ref_logits: torch.Tensor,
    pos_mask: torch.Tensor,
    *,
    cand_valid_mask: torch.Tensor | None = None,
    skip_cand_mask: torch.Tensor | None = None,
    cand_dt_sec: torch.Tensor | None = None,
    cand_dur_prev_sec: torch.Tensor | None = None,
    hist_dt_sec: torch.Tensor | None = None,
    hist_dur_prev_sec: torch.Tensor | None = None,
    hist_session_boundary: torch.Tensor | None = None,
    skip_dt_ratio: float = 0.40,
    seen_cand_mask: torch.Tensor | None = None,
    hist_item_idx: torch.Tensor | None = None,
    hist_mask: torch.Tensor | None = None,
    cand_item_idx: torch.Tensor | None = None,
    cand_pop: torch.Tensor | None = None,
    pop_trap_quantile: float = 0.85,
) -> dict[str, torch.Tensor]:
    """Mine `(chosen_idx, rejected_idx)` per row from a candidate pool using the frozen SFT reference.

    `chosen` strictly selects from unseen valid positives (`pos_mask & cand_valid_mask & ~seen_cand_mask`).
    If all positives for a row were already seen in history, `pair_valid_mask[row]` is `False`.

    Strict scale-invariant lexicographic priority for `rejected` (`~pos_mask & cand_valid_mask`):
      1. Implicit skips (`skip_cand_mask` OR `is_implicit_skip(dt, dur_prev, skip_dt_ratio)`) with
         highest reference logit.
      2. High-logit popularity traps (`cand_pop >= quantile(pop_trap_quantile)` over valid finite slots only).
      3. Hardest non-positive negative (highest `ref_logits` among remaining valid negatives).
    """
    logits = torch.nan_to_num(ref_logits.detach().float(), nan=-1e4, posinf=1e4, neginf=-1e4)
    B, C = logits.shape
    pm = pos_mask.to(device=logits.device, dtype=torch.bool)
    vm = (
        cand_valid_mask.to(device=logits.device, dtype=torch.bool)
        if cand_valid_mask is not None
        else torch.ones((B, C), device=logits.device, dtype=torch.bool)
    )
    pm = pm & vm
    neg_mask = vm & (~pm)

    eq_hist_cand: torch.Tensor | None = None
    if hist_item_idx is not None and cand_item_idx is not None:
        h_idx = hist_item_idx.to(device=logits.device, dtype=torch.long)
        c_idx = cand_item_idx.to(device=logits.device, dtype=torch.long)
        eq_hist_cand = c_idx.unsqueeze(-1) == h_idx.unsqueeze(1)
        if hist_mask is not None:
            eq_hist_cand = eq_hist_cand & hist_mask.to(device=logits.device, dtype=torch.bool).unsqueeze(1)

    if seen_cand_mask is not None:
        seen_m = seen_cand_mask.to(device=logits.device, dtype=torch.bool)
    elif eq_hist_cand is not None:
        seen_m = eq_hist_cand.any(dim=-1)
    else:
        seen_m = None

    unseen_pm = (pm & (~seen_m)) if seen_m is not None else pm

    cp_clean: torch.Tensor | None = None
    cp_finite: torch.Tensor | None = None
    q_safe: torch.Tensor | None = None
    if cand_pop is not None:
        cp_raw = cand_pop.to(device=logits.device, dtype=torch.float32)
        cp_finite = torch.isfinite(cp_raw) & (cp_raw >= 0.0)
        cp_valid_for_q = vm & cp_finite
        # Compute linear-interpolated quantile strictly over valid, finite, non-negative slots
        # using pure sort+gather ops (exact parity with torch.nanquantile, zero CPU fallback on TPU/XLA).
        cp_safe_sort = torch.where(cp_valid_for_q, cp_raw, torch.full_like(cp_raw, float("inf")))
        sorted_vals, _ = torch.sort(cp_safe_sort, dim=-1)
        valid_cnt = cp_valid_for_q.sum(dim=-1, keepdim=True)  # (B, 1)
        has_valid_q = valid_cnt > 0
        pos = float(pop_trap_quantile) * (valid_cnt.clamp(min=1).to(dtype=torch.float32) - 1.0)
        lo_idx = pos.floor().long()
        hi_idx = pos.ceil().long()
        frac = pos - lo_idx.to(dtype=torch.float32)
        v_lo = torch.where(has_valid_q, sorted_vals.gather(-1, lo_idx), torch.zeros_like(pos))
        v_hi = torch.where(has_valid_q, sorted_vals.gather(-1, hi_idx), torch.zeros_like(pos))
        q_raw = v_lo + frac * (v_hi - v_lo)
        q_safe = torch.where(has_valid_q & torch.isfinite(q_raw), q_raw, torch.full_like(q_raw, float("inf")))

        # Sanitize non-finite/negative cand_pop to a safe per-row upper fallback so corrupted values
        # never win argmax as pseudo-rare tracks and chosen_pop is always strictly finite.
        cp_zeroed = torch.where(cp_valid_for_q, torch.nan_to_num(cp_raw, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(cp_raw))
        row_fallback = cp_zeroed.max(dim=-1, keepdim=True).values.clamp(min=1e-3)
        cp_clean = torch.where(cp_finite, torch.nan_to_num(cp_raw, nan=0.0, posinf=0.0, neginf=0.0), row_fallback)

    # Chosen: valid UNSEEN positive with lowest sanitized popularity (or highest ref logit if no cand_pop)
    if cp_clean is not None:
        chosen_score = (-cp_clean).masked_fill(~unseen_pm, -float("inf"))
    else:
        chosen_score = logits.masked_fill(~unseen_pm, -float("inf"))
    chosen_idx = chosen_score.argmax(dim=-1)  # (B,)

    # Combine explicit skip mask with live implicit-skip detection (`dt < skip_dt_ratio * dur_prev`)
    eff_skip_mask = torch.zeros((B, C), device=logits.device, dtype=torch.bool)
    if skip_cand_mask is not None:
        eff_skip_mask = eff_skip_mask | skip_cand_mask.to(device=logits.device, dtype=torch.bool)
    if cand_dt_sec is not None and cand_dur_prev_sec is not None:
        imp_cand = is_implicit_skip(
            cand_dt_sec.to(device=logits.device),
            cand_dur_prev_sec.to(device=logits.device),
            skip_dt_ratio=float(skip_dt_ratio),
        )
        eff_skip_mask = eff_skip_mask | imp_cand.to(device=logits.device, dtype=torch.bool)
    if hist_dt_sec is not None and hist_dur_prev_sec is not None and eq_hist_cand is not None:
        # hist_dt_sec[:, t] (delta_prev_sec) is the inter-event time between t-1 and t,
        # measuring how long track t-1 played before moving on to t. Never flag t=0 (dt=0),
        # require both t-1 and t valid in hist_mask, ignore transitions across session
        # boundaries, and attribute the implicit skip to hist_item_idx[:, t-1].
        T_h = int(hist_dt_sec.shape[1])
        imp_hist_item = torch.zeros((B, T_h), device=logits.device, dtype=torch.bool)
        if T_h >= 2:
            trans_skip = is_implicit_skip(
                hist_dt_sec[:, 1:].to(device=logits.device),
                hist_dur_prev_sec[:, 1:].to(device=logits.device),
                skip_dt_ratio=float(skip_dt_ratio),
            ).to(device=logits.device, dtype=torch.bool)
            if hist_mask is not None:
                hm_b = hist_mask.to(device=logits.device, dtype=torch.bool)
                trans_skip = trans_skip & hm_b[:, :-1] & hm_b[:, 1:]
            if hist_session_boundary is not None:
                sb_b = hist_session_boundary.to(device=logits.device).float() >= 0.5
                trans_skip = trans_skip & (~sb_b[:, 1:])
            imp_hist_item[:, :-1] = trans_skip
        eff_skip_mask = eff_skip_mask | (eq_hist_cand & imp_hist_item.unsqueeze(1)).any(dim=-1)

    # Rejected: strict scale-invariant lexicographic tier selection (zero additive offset collisions)
    skip_tier = eff_skip_mask & neg_mask
    pop_tier = (
        (neg_mask & cp_finite & (cp_clean >= q_safe))
        if (cp_clean is not None and cp_finite is not None and q_safe is not None)
        else torch.zeros_like(neg_mask)
    )
    has_skip = skip_tier.any(dim=-1, keepdim=True)
    has_pop = (~has_skip) & pop_tier.any(dim=-1, keepdim=True)
    active_rej_mask = torch.where(has_skip, skip_tier, torch.where(has_pop, pop_tier, neg_mask))
    rej_score = logits.masked_fill(~active_rej_mask, -float("inf"))
    rejected_idx = rej_score.argmax(dim=-1)  # (B,)

    pair_valid = unseen_pm.any(dim=-1) & neg_mask.any(dim=-1)
    chosen_pop_out = (
        torch.gather(cp_clean, 1, chosen_idx.unsqueeze(1)).squeeze(1)
        if cp_clean is not None
        else None
    )
    out: dict[str, torch.Tensor] = {
        "chosen_idx": chosen_idx,
        "rejected_idx": rejected_idx,
        "pair_valid_mask": pair_valid,
    }
    if chosen_pop_out is not None:
        out["chosen_pop"] = chosen_pop_out
    return out


class TasteDPOForwardLossModule(nn.Module):
    """Single-graph compile-clean DPO step wrapper (frozen SFT ref vs trainable policy).

    Keeps both `policy_model` and `ref_model` under matched zero-dropout / zero-CF-dropout
    stochasticity (`match_eval_stochasticity=True`, default) so when `policy == ref`:
    `loss_kl == 0.0`, `dpo_policy_margin == dpo_ref_margin`, and `loss_dpo == ln(2)` identically,
    even when `dpo_mod.train()` is called. Gradients still flow through all trainable `policy_model`
    parameters. Accepts optional precomputed `ref_logits` to avoid redundant double `ref_model` forwards.
    """

    def __init__(
        self,
        policy_model: UserTasteTransformer,
        ref_model: UserTasteTransformer,
        dpo_criterion: TasteXfmrDPOLoss,
        *,
        match_eval_stochasticity: bool = True,
    ):
        super().__init__()
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.dpo_criterion = dpo_criterion
        self.match_eval_stochasticity = bool(match_eval_stochasticity)
        for p in self.ref_model.parameters():
            p.requires_grad = False
        self.ref_model.eval()
        if self.match_eval_stochasticity:
            self.policy_model.eval()

    def train(self, mode: bool = True) -> TasteDPOForwardLossModule:
        """Keep `ref_model` permanently in `.eval()` and match `policy_model` eval stochasticity."""
        super().train(mode)
        self.ref_model.eval()
        if self.match_eval_stochasticity:
            self.policy_model.eval()
        return self

    def forward(
        self,
        hist_audio: TrackAudioFeatures,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        cand_audio: TrackAudioFeatures,
        chosen_idx: torch.Tensor,
        rejected_idx: torch.Tensor,
        *,
        chosen_pop: torch.Tensor | None = None,
        pair_valid_mask: torch.Tensor | None = None,
        cand_valid_mask: torch.Tensor | None = None,
        seen_cand_mask: torch.Tensor | None = None,
        ref_logits: torch.Tensor | None = None,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self.match_eval_stochasticity and self.policy_model.training:
            self.policy_model.eval()
            try:
                pol_out = self.policy_model(hist_audio, hist_engagement, hist_mask, cand_audio=cand_audio)
            finally:
                self.policy_model.train(True)
        else:
            pol_out = self.policy_model(hist_audio, hist_engagement, hist_mask, cand_audio=cand_audio)

        pol_logits = pol_out["logits"]
        if ref_logits is None:
            with torch.no_grad():
                ref_out = self.ref_model(hist_audio, hist_engagement, hist_mask, cand_audio=cand_audio)
            ref_logits_t = ref_out["logits"]
        else:
            ref_logits_t = ref_logits.detach()

        c_idx = chosen_idx.unsqueeze(1)
        r_idx = rejected_idx.unsqueeze(1)
        pol_w = torch.gather(pol_logits, 1, c_idx).squeeze(1)
        pol_l = torch.gather(pol_logits, 1, r_idx).squeeze(1)
        ref_w = torch.gather(ref_logits_t, 1, c_idx).squeeze(1)
        ref_l = torch.gather(ref_logits_t, 1, r_idx).squeeze(1)

        eff_pair_valid = pair_valid_mask
        if seen_cand_mask is not None:
            chosen_seen = torch.gather(
                seen_cand_mask.to(device=pol_logits.device, dtype=torch.bool), 1, c_idx
            ).squeeze(1)
            if eff_pair_valid is None:
                eff_pair_valid = ~chosen_seen
            else:
                eff_pair_valid = eff_pair_valid.to(device=pol_logits.device, dtype=torch.bool) & (~chosen_seen)

        total, metrics = self.dpo_criterion(
            pol_w,
            pol_l,
            ref_w,
            ref_l,
            chosen_pop=chosen_pop,
            pair_valid_mask=eff_pair_valid,
            policy_logits_full=pol_logits,
            ref_logits_full=ref_logits_t,
            cand_valid_mask=cand_valid_mask,
            return_metrics=return_metrics,
        )

        scale_w = float(self.dpo_criterion.cfg.logit_scale_anchor_weight)
        if scale_w > 0.0:
            pol_raw = getattr(self.policy_model, "_orig_mod", self.policy_model)
            ref_raw = getattr(self.ref_model, "_orig_mod", self.ref_model)
            scale_pen = torch.zeros((), device=total.device, dtype=torch.float32)
            if hasattr(pol_raw, "maxsim_head") and hasattr(ref_raw, "maxsim_head"):
                scale_pen = scale_pen + (
                    pol_raw.maxsim_head.log_logit_scale.float()
                    - ref_raw.maxsim_head.log_logit_scale.detach().float()
                ).pow(2)
            if hasattr(pol_raw, "log_temperature") and hasattr(ref_raw, "log_temperature"):
                scale_pen = scale_pen + (
                    pol_raw.log_temperature.float() - ref_raw.log_temperature.detach().float()
                ).pow(2)
            total = total + scale_w * scale_pen
            if return_metrics:
                metrics["loss_logit_scale_anchor"] = float(scale_pen.detach().item())
                metrics["loss_total"] = float(total.detach().item())

        return total, metrics


class TasteIndexedRefLogitsModule(nn.Module):
    """Compile-clean frozen SFT reference forward gathering `hist_audio`/`cand_audio` from HBM."""

    uses_device_catalog: bool = True

    def __init__(self, ref_model: UserTasteTransformer, device_catalog: TrackAudioFeatures):
        super().__init__()
        self.ref_model = ref_model
        for p in self.ref_model.parameters():
            p.requires_grad = False
        self.ref_model.eval()
        register_catalog_table_buffers(self, device_catalog)

    def train(self, mode: bool = True) -> TasteIndexedRefLogitsModule:
        super().train(mode)
        self.ref_model.eval()
        return self

    def forward(
        self,
        hist_item_idx: torch.Tensor,
        cand_item_idx: torch.Tensor,
        completion_ratio: torch.Tensor,
        play_count: torch.Tensor,
        recency_sec: torch.Tensor,
        delta_prev_sec: torch.Tensor,
        session_boundary: torch.Tensor,
        hist_mask: torch.Tensor,
        *,
        rel_age_days: torch.Tensor | None = None,
        prev_is_skip_proxy: torch.Tensor | None = None,
        is_skip_proxy: torch.Tensor | None = None,
        causal_completion_v2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ref_model.training:
            self.ref_model.eval()
        cat = catalog_table_from_buffers(self)
        hist_audio = cat.gather_leading(hist_item_idx)
        cand_audio = cat.gather_leading(cand_item_idx)
        hist_eng = ImplicitEngagement(
            completion_ratio=completion_ratio,
            play_count=play_count,
            recency_sec=recency_sec,
            delta_prev_sec=delta_prev_sec,
            session_boundary=session_boundary,
            rel_age_days=rel_age_days,
            prev_is_skip_proxy=prev_is_skip_proxy,
            is_skip_proxy=is_skip_proxy,
            causal_completion_v2=causal_completion_v2,
        )
        with torch.no_grad():
            out = self.ref_model(hist_audio, hist_eng, hist_mask, cand_audio=cand_audio)
        return out["logits"]


class TasteIndexedDPOForwardLossModule(nn.Module):
    """Single-graph compile-clean DPO step wrapper gathering item embeddings from HBM inside the compiled graph.

    Delegates directly to `TasteDPOForwardLossModule` so `policy == ref` under `.train()`
    preserves exact `KL == 0.0` and `loss_dpo == ln(2)` while transferring only `int32`/`int64`
    index tensors over PCIe H2D.
    """

    uses_device_catalog: bool = True

    def __init__(
        self,
        policy_model: UserTasteTransformer,
        ref_model: UserTasteTransformer,
        dpo_criterion: TasteXfmrDPOLoss,
        device_catalog: TrackAudioFeatures,
        *,
        match_eval_stochasticity: bool = True,
    ):
        super().__init__()
        self.dpo_mod = TasteDPOForwardLossModule(
            policy_model,
            ref_model,
            dpo_criterion,
            match_eval_stochasticity=match_eval_stochasticity,
        )
        register_catalog_table_buffers(self, device_catalog)

    def train(self, mode: bool = True) -> TasteIndexedDPOForwardLossModule:
        super().train(mode)
        self.dpo_mod.train(mode)
        return self

    def forward(
        self,
        hist_item_idx: torch.Tensor,
        cand_item_idx: torch.Tensor,
        completion_ratio: torch.Tensor,
        play_count: torch.Tensor,
        recency_sec: torch.Tensor,
        delta_prev_sec: torch.Tensor,
        session_boundary: torch.Tensor,
        hist_mask: torch.Tensor,
        chosen_idx: torch.Tensor,
        rejected_idx: torch.Tensor,
        *,
        chosen_pop: torch.Tensor | None = None,
        pair_valid_mask: torch.Tensor | None = None,
        cand_valid_mask: torch.Tensor | None = None,
        seen_cand_mask: torch.Tensor | None = None,
        ref_logits: torch.Tensor | None = None,
        rel_age_days: torch.Tensor | None = None,
        prev_is_skip_proxy: torch.Tensor | None = None,
        is_skip_proxy: torch.Tensor | None = None,
        causal_completion_v2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cat = catalog_table_from_buffers(self)
        hist_audio = cat.gather_leading(hist_item_idx)
        cand_audio = cat.gather_leading(cand_item_idx)
        hist_eng = ImplicitEngagement(
            completion_ratio=completion_ratio,
            play_count=play_count,
            recency_sec=recency_sec,
            delta_prev_sec=delta_prev_sec,
            session_boundary=session_boundary,
            rel_age_days=rel_age_days,
            prev_is_skip_proxy=prev_is_skip_proxy,
            is_skip_proxy=is_skip_proxy,
            causal_completion_v2=causal_completion_v2,
        )
        loss, _ = self.dpo_mod(
            hist_audio,
            hist_eng,
            hist_mask,
            cand_audio,
            chosen_idx,
            rejected_idx,
            chosen_pop=chosen_pop,
            pair_valid_mask=pair_valid_mask,
            cand_valid_mask=cand_valid_mask,
            seen_cand_mask=seen_cand_mask,
            ref_logits=ref_logits,
            return_metrics=False,
        )
        return loss


def _is_tpu_compile_target(
    *,
    backend: str | None = None,
    device: torch.device | str | None = None,
) -> bool:
    """Return True when compilation targets TorchTPU (`backend='tpu'` or TPU device)."""
    if backend is not None and str(backend).strip().lower() == "tpu":
        return True
    if device is not None and (is_tpu_device(device) or getattr(device, "type", None) == "tpu"):
        return True
    return False


def should_compile_dpo_ref_module(
    *,
    enable_compile: bool = True,
    backend: str | None = None,
    device: torch.device | str | None = None,
    compile_ref_on_tpu: bool = False,
) -> bool:
    """Decide whether `TasteIndexedRefLogitsModule` should be compiled (`#620`).

    Live V6E1 TorchTPU DPO showed that compiling the `eval`/`no_grad` reference logits module
    under `torch.compile(backend='tpu')` corrupts trailing rows (e.g. `[254, 255]`) to `NaN`,
    while keeping `TasteIndexedRefLogitsModule` eager and compiling only
    `TasteIndexedDPOForwardLossModule` stays 100% finite with exact numerical parity.
    On non-TPU targets (CUDA/CPU), both modules keep their existing compile behavior.
    """
    if not enable_compile:
        return False
    if _is_tpu_compile_target(backend=backend, device=device) and not compile_ref_on_tpu:
        return False
    return True


def build_indexed_dpo_modules(
    policy_model: UserTasteTransformer,
    ref_model: UserTasteTransformer,
    dpo_criterion: TasteXfmrDPOLoss,
    device_catalog: TrackAudioFeatures,
    *,
    enable_compile: bool = True,
    compile_mode: str = "default",
    backend: str | None = None,
    device: torch.device | str | None = None,
    fullgraph: bool = False,
    match_eval_stochasticity: bool = True,
    compile_ref_on_tpu: bool = False,
    compile_fn: Callable[..., nn.Module] | None = None,
) -> tuple[nn.Module, nn.Module]:
    """Build `(ref_mod, dpo_mod)` indexed HBM wrappers with TPU-safe eager ref logits (`#620`).

    On TPU (`is_tpu_device(device)` or `backend == 'tpu'`), keeps `TasteIndexedRefLogitsModule`
    eager by default (`compile_ref_on_tpu=False`) while still compiling
    `TasteIndexedDPOForwardLossModule`. On CUDA/CPU, compiles both when `enable_compile=True`.
    """
    ref_mod: nn.Module = TasteIndexedRefLogitsModule(ref_model, device_catalog)
    dpo_mod: nn.Module = TasteIndexedDPOForwardLossModule(
        policy_model,
        ref_model,
        dpo_criterion,
        device_catalog,
        match_eval_stochasticity=match_eval_stochasticity,
    )
    if not enable_compile:
        return ref_mod, dpo_mod

    if compile_fn is None:
        from eigenrhythm.taste_xfmr.train import maybe_compile_taste_module

        compile_fn = maybe_compile_taste_module

    is_tpu = _is_tpu_compile_target(backend=backend, device=device)
    eff_backend = backend if backend is not None else ("tpu" if is_tpu else None)

    if should_compile_dpo_ref_module(
        enable_compile=True,
        backend=eff_backend,
        device=device,
        compile_ref_on_tpu=compile_ref_on_tpu,
    ):
        ref_mod = compile_fn(
            ref_mod,
            enable_compile=True,
            compile_mode=str(compile_mode),
            backend=eff_backend,
            device=device,
            fullgraph=bool(fullgraph),
        )
    dpo_mod = compile_fn(
        dpo_mod,
        enable_compile=True,
        compile_mode=str(compile_mode),
        backend=eff_backend,
        device=device,
        fullgraph=bool(fullgraph),
    )
    return ref_mod, dpo_mod
