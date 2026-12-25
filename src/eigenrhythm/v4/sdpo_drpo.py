"""V4 Experiment 8: Listwise Plackett-Luce S-DPO + Differentiable Top-20 DRPO + Soft-Cap2.

Implements three XLA/TPU-safe (static shapes, zero dynamic Python loops, zero host syncs under
compilation) listwise preference & artist-diversity primitives:
  1. Multi-negative Plackett-Luce Softmax-DPO (`S-DPO`, arXiv:2406.09215) over graded engagement
     tiers (`sticky > exploratory > unplayed > OAD > skip`, where `unplayed` is PU and never acts
     as a preference winner) with reference log-odds anchoring and exact reverse KL
     (`KL(pi || pi_ref) == 0.0` identically when `pi == pi_ref`).
  2. Differentiable Top-20 NDCG (`DRPO`, arXiv:2410.18127) with smooth Top-20 boundary emphasis,
     tail-preserving gradient flow for positives outside Top-20, and exact vectorized cap-feasible
     IDCG@20 normalization.
  3. `Soft-Cap2` artist-diversity surrogate (differentiable within-artist rank + relevance-aware
     cap feasibility gate + soft repeat decay) that:
       - Suppresses wasted Top-20 gradient on artist rank `>= 3` tracks when the artist's top-`cap`
         slots are already held by equal-or-higher relevance tracks (`FM-3` 38.2% wasted grad).
       - Preserves full upward rescue gradient when a sticky/positive hit sits at artist rank `>= 3`
         behind lower-tier tracks (`FM-9` evicted sticky hits).
       - Provides scale-calibrated `soft_cap2_rerank_scores` / `select_top_k_soft_cap` serving
         rerankers and exact `count_cap_evicted_hits` diagnostics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eigenrhythm.bench.eval_p6b import rank_subset_tiebreak
from eigenrhythm.bench.fast_eval import fast_rank_subset, fast_rank_subset_artist_capped
from eigenrhythm.device import is_tpu_or_xla_device

# Graded engagement tier IDs (`sticky > exploratory > unplayed > OAD > skip`).
# `unplayed` is Positive-Unlabeled (never acts as a Plackett-Luce winner).
TIER_SKIP: int = 0
TIER_OAD: int = 1
TIER_UNPLAYED: int = 2
TIER_EXPLORATORY: int = 3
TIER_STICKY: int = 4


@dataclass
class V4SDPODRPOConfig:
    """Configuration for V4 Experiment 8 (`S-DPO` + `DRPO` + `Soft-Cap2`)."""

    # Plackett-Luce S-DPO (`arXiv:2406.09215`)
    beta: float = 0.15
    temperature: float = 1.0
    kl_anchor_weight: float = 0.10
    sdpo_weight: float = 1.0
    margin_skip: float = 0.50
    margin_oad: float = 0.25
    margin_unplayed: float = 0.0
    margin_sticky_vs_expl: float = 0.10
    sticky_weight: float = 2.0
    exploratory_weight: float = 1.0
    oad_vs_skip_weight: float = 0.25
    use_drpo_dcg_weights_in_sdpo: bool = True

    # Differentiable Top-20 NDCG (`DRPO`, `arXiv:2410.18127`)
    drpo_weight: float = 0.50
    top_k: int = 20
    rank_tau: float = 0.50
    cutoff_tau: float = 2.0
    tail_discount_floor: float = 0.05
    sticky_gain: float = 3.0
    exploratory_gain: float = 1.0
    drpo_gain_mode: str = "linear"  # "linear" (matches Y in {0, 1, 3}) or "exp2" (2^g - 1)

    # Soft-Cap2 artist-diversity surrogate (`FM-3` & `FM-9`)
    artist_cap: int = 2
    artist_rank_tau: float = 0.15
    cap_gate_tau: float = 0.08
    soft_decay_penalty: float = 0.35
    apply_soft_decay_in_loss: bool = True
    suppress_excess_negatives: bool = False  # Keep full negative push on deep-artist unplayed tracks (prevents Gate 2 inflation!)
    excess_neg_floor: float = 1e-4

    # Runtime fail-closed contract assertion (compiled out cleanly under torch.compile / XLA)
    strict_finite_check: bool = True

    def __post_init__(self) -> None:
        if float(self.beta) <= 0.0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if float(self.kl_anchor_weight) < 0.0:
            raise ValueError(f"kl_anchor_weight must be >= 0, got {self.kl_anchor_weight}")
        if float(self.sdpo_weight) < 0.0 or float(self.drpo_weight) < 0.0:
            raise ValueError("sdpo_weight and drpo_weight must be >= 0")
        if int(self.top_k) <= 0:
            raise ValueError(f"top_k must be > 0, got {self.top_k}")
        if float(self.rank_tau) <= 0.0 or float(self.cutoff_tau) <= 0.0:
            raise ValueError("rank_tau and cutoff_tau must be > 0")
        if not (0.0 <= float(self.tail_discount_floor) <= 1.0):
            raise ValueError(f"tail_discount_floor must be in [0, 1], got {self.tail_discount_floor}")
        if float(self.artist_rank_tau) <= 0.0 or float(self.cap_gate_tau) <= 0.0:
            raise ValueError("artist_rank_tau and cap_gate_tau must be > 0")
        if float(self.soft_decay_penalty) < 0.0:
            raise ValueError(f"soft_decay_penalty must be >= 0, got {self.soft_decay_penalty}")
        if not (0.0 < float(self.excess_neg_floor) <= 1.0):
            raise ValueError(f"excess_neg_floor must be in (0, 1], got {self.excess_neg_floor}")
        if self.drpo_gain_mode not in ("linear", "exp2"):
            raise ValueError(f"drpo_gain_mode must be 'linear' or 'exp2', got {self.drpo_gain_mode!r}")


def _should_check_finite(tensor: torch.Tensor, *, enabled: bool) -> bool:
    """True only on eager non-XLA/non-TPU execution (prevents PyTorch/XLA host syncs)."""
    return bool(enabled) and (not torch.compiler.is_compiling()) and (not is_tpu_or_xla_device(tensor.device))


def _check_finite_eager(tensor: torch.Tensor, name: str, *, enabled: bool) -> None:
    """Fail closed on NaN/Inf in eager CPU/CUDA mode; zero-overhead no-op on XLA/TPU/compile."""
    if not _should_check_finite(tensor, enabled=enabled):
        return
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")


def _normalize_valid_mask(
    shape: tuple[int, int],
    valid_mask: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    if valid_mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    vm = valid_mask.to(device=device, dtype=torch.bool)
    if tuple(vm.shape) != shape:
        raise ValueError(f"valid_mask shape {tuple(vm.shape)} != expected {shape}")
    return vm


def _masked_logsumexp(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    dim: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overflow-proof static-shape masked logsumexp with exact 0.0 gradient on empty masks.

    Uses the double-where pattern so empty rows/slices NEVER introduce NaN gradients in PyTorch
    autograd or XLA backward graphs, and extreme values in `[-1e4, +1e4]` never overflow `exp`.
    """
    m = mask.to(device=values.device, dtype=torch.bool)
    has_any = m.any(dim=dim, keepdim=True)
    neg_big = torch.full_like(values, -1e30)
    v_for_max = torch.where(m, values, neg_big)
    v_max = torch.where(
        has_any,
        v_for_max.max(dim=dim, keepdim=True).values,
        torch.zeros_like(has_any, dtype=values.dtype),
    )
    shifted = torch.where(m, values - v_max, torch.zeros_like(values))
    exp_sum = (torch.exp(shifted) * m.to(values.dtype)).sum(dim=dim)
    lse = torch.log(exp_sum.clamp(min=1e-30)) + v_max.squeeze(dim)
    lse_safe = torch.where(has_any.squeeze(dim), lse, torch.zeros_like(lse))
    return lse_safe, has_any.squeeze(dim)


def _masked_log_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static-shape masked `(log_probs, probs, row_has_valid)` with exact 0.0 grads on empty rows."""
    scaled = logits.float() / float(temperature)
    lse, row_any = _masked_logsumexp(scaled, valid_mask, dim=-1)
    log_p = torch.where(valid_mask, scaled - lse.unsqueeze(-1), torch.zeros_like(scaled))
    probs = torch.where(valid_mask, torch.exp(log_p.clamp(max=0.0)), torch.zeros_like(scaled))
    return log_p, probs, row_any


def relevance_to_engagement_tiers(
    relevance: torch.Tensor,
    *,
    sticky_threshold: float = 2.5,
    oad_threshold: float = -0.75,
) -> torch.Tensor:
    """Map continuous graded relevance labels to `TIER_*` integers (static-shape XLA-safe).

    Mapping:
      - `y >= sticky_threshold` (e.g. 3.0)       -> `TIER_STICKY` (4)
      - `0 < y < sticky_threshold` (e.g. 1.0)    -> `TIER_EXPLORATORY` (3)
      - `y == 0`                                 -> `TIER_UNPLAYED` (2)
      - `oad_threshold <= y < 0` (e.g. -0.5)     -> `TIER_OAD` (1)
      - `y < oad_threshold` (e.g. -1.0 or -2.0)  -> `TIER_SKIP` (0)
    """
    y = relevance.float()
    tiers = torch.full(y.shape, TIER_UNPLAYED, dtype=torch.long, device=y.device)
    tiers = torch.where(y < 0.0, torch.full_like(tiers, TIER_OAD), tiers)
    tiers = torch.where(y < float(oad_threshold), torch.full_like(tiers, TIER_SKIP), tiers)
    tiers = torch.where(y > 0.0, torch.full_like(tiers, TIER_EXPLORATORY), tiers)
    tiers = torch.where(y >= float(sticky_threshold), torch.full_like(tiers, TIER_STICKY), tiers)
    return tiers


def tiers_to_dcg_gains(
    tiers: torch.Tensor,
    *,
    sticky_gain: float = 3.0,
    exploratory_gain: float = 1.0,
    oad_gain: float = 0.0,
    skip_gain: float = 0.0,
) -> torch.Tensor:
    """Convert integer `TIER_*` labels into non-negative DCG relevance gains (static-shape)."""
    t = tiers.long()
    gains = torch.zeros(t.shape, dtype=torch.float32, device=t.device)
    if float(skip_gain) != 0.0:
        gains = torch.where(t == TIER_SKIP, torch.full_like(gains, float(skip_gain)), gains)
    if float(oad_gain) != 0.0:
        gains = torch.where(t == TIER_OAD, torch.full_like(gains, float(oad_gain)), gains)
    gains = torch.where(t == TIER_EXPLORATORY, torch.full_like(gains, float(exploratory_gain)), gains)
    gains = torch.where(t >= TIER_STICKY, torch.full_like(gains, float(sticky_gain)), gains)
    return gains


def compute_reverse_kl_anchor(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    temperature: float = 1.0,
    strict_finite_check: bool = True,
) -> torch.Tensor:
    """Compute exact reverse KL `KL(pi_theta || pi_ref)` over valid candidates.

    Exact mathematical identity: when `policy_logits == ref_logits` on all valid entries,
    `log_p - log_r == 0.0` identically and the returned scalar is exact `0.0`.
    """
    p = policy_logits.float()
    r = ref_logits.detach().float()
    if p.ndim != 2 or tuple(p.shape) != tuple(r.shape):
        raise ValueError(f"Expected 2D matching shapes for policy/ref logits, got {tuple(p.shape)} vs {tuple(r.shape)}")
    B, K = p.shape
    vm = _normalize_valid_mask((B, K), valid_mask, p.device)
    if _should_check_finite(p, enabled=strict_finite_check):
        if not bool(torch.isfinite(torch.where(vm, p, torch.zeros_like(p))).all()):
            raise ValueError("policy_logits contains non-finite values on valid slots")
        if not bool(torch.isfinite(torch.where(vm, r, torch.zeros_like(r))).all()):
            raise ValueError("ref_logits contains non-finite values on valid slots")

    log_p, prob_p, row_any = _masked_log_softmax(p, vm, temperature=temperature)
    log_r, _, _ = _masked_log_softmax(r, vm, temperature=temperature)
    diff = torch.where(vm, log_p - log_r, torch.zeros_like(log_p))
    row_kl = (prob_p * diff).sum(dim=-1).clamp(min=0.0)
    safe_row_kl = torch.where(row_any, row_kl, torch.zeros_like(row_kl))
    n_rows = row_any.float().sum().clamp(min=1.0)
    return torch.where(row_any.any(), safe_row_kl.sum() / n_rows, p.sum() * 0.0)


def compute_soft_cap_artist_stats(
    scores: torch.Tensor,
    cand_arts: torch.Tensor | None,
    valid_mask: torch.Tensor | None = None,
    *,
    cap: int = 2,
    artist_rank_tau: float = 0.15,
    cap_gate_tau: float = 0.08,
    relevance: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute 100% vectorized, static-shape within-artist ranks and `Soft-Cap2` gates.

    Returns a dict with:
      - `same_art`: `(B, K, K)` bool (distinct valid tracks sharing `cand_arts >= 0`)
      - `soft_art_rank`: `(B, K)` float32 smooth 0-indexed within-artist rank by `scores`
      - `exact_art_rank`: `(B, K)` int64 exact deterministic tie-broken within-artist rank
      - `slot_gate`: `(B, K)` float32 `sigma((cap - 0.5 - soft_art_rank) / cap_gate_tau)`
      - `ideal_cap_gate`: `(B, K)` float32 relevance-prioritized cap feasibility gate:
          tracks whose artist's top-`cap` slots are ALREADY held by equal-or-higher relevance tracks
          receive `ideal_cap_gate -> 0` (killing wasted `>=3` artist-rank gradient), while a higher-tier
          hit sitting behind lower-tier same-artist tracks keeps `ideal_cap_gate -> 1` (rescue!).
      - `exact_rel_art_rank`: `(B, K)` int64 exact deterministic within-artist rank by `relevance`
    """
    s = scores.float()
    if s.ndim != 2:
        raise ValueError(f"scores must be 2D (B, K), got shape {tuple(s.shape)}")
    B, K = s.shape
    device = s.device
    vm = _normalize_valid_mask((B, K), valid_mask, device)

    ones = torch.ones((B, K), dtype=torch.float32, device=device)
    zeros_f = torch.zeros((B, K), dtype=torch.float32, device=device)
    zeros_i = torch.zeros((B, K), dtype=torch.long, device=device)

    if cand_arts is None or int(cap) <= 0:
        same_false = torch.zeros((B, K, K), dtype=torch.bool, device=device)
        return {
            "same_art": same_false,
            "soft_art_rank": zeros_f,
            "exact_art_rank": zeros_i,
            "slot_gate": torch.where(vm, ones, zeros_f),
            "ideal_cap_gate": torch.where(vm, ones, zeros_f),
            "exact_rel_art_rank": zeros_i,
        }

    arts = cand_arts.to(device=device, dtype=torch.long)
    if tuple(arts.shape) != (B, K):
        raise ValueError(f"cand_arts shape {tuple(arts.shape)} != {(B, K)}")

    valid_art = vm & (arts >= 0)
    eye = torch.eye(K, dtype=torch.bool, device=device).unsqueeze(0)
    # same_art[b, i, j] == True iff i != j and both are valid tracks of the same artist >= 0
    same_art = (arts.unsqueeze(2) == arts.unsqueeze(1)) & valid_art.unsqueeze(2) & valid_art.unsqueeze(1) & (~eye)
    same_f = same_art.float()

    # Pairwise score gap (s_j - s_i) over same-artist peers ONLY (masked to 0 elsewhere for finite grads)
    s_diff = torch.where(same_art, s.unsqueeze(1) - s.unsqueeze(2), torch.zeros((B, K, K), dtype=torch.float32, device=device))
    p_ahead_score = torch.sigmoid(s_diff / float(artist_rank_tau)) * same_f
    soft_art_rank = p_ahead_score.sum(dim=-1)

    # Exact deterministic tie-broken within-artist rank by score (j beats i iff s_j > s_i or (s_j == s_i and j < i))
    idx_ar = torch.arange(K, device=device)
    j_before_i = (idx_ar.unsqueeze(0) < idx_ar.unsqueeze(1)).unsqueeze(0)  # (1, K, K)
    exact_ahead_score = same_art & ((s.unsqueeze(1) > s.unsqueeze(2)) | ((s.unsqueeze(1) == s.unsqueeze(2)) & j_before_i))
    exact_art_rank = exact_ahead_score.long().sum(dim=-1)

    cap_mid = float(cap) - 0.5
    slot_gate = torch.sigmoid((cap_mid - soft_art_rank) / float(cap_gate_tau))
    slot_gate = torch.where(vm, slot_gate, zeros_f)

    if relevance is not None:
        rel = relevance.to(device=device, dtype=torch.float32)
        rel_j = rel.unsqueeze(1)
        rel_i = rel.unsqueeze(2)
        strictly_higher_rel = same_art & (rel_j > rel_i)
        equal_rel = same_art & (rel_j == rel_i)
        # Soft relevance-prioritized artist rank: strictly higher-tier peers count as 1.0,
        # equal-tier peers count smoothly by score order, lower-tier peers count as 0.0!
        soft_rel_art_rank = strictly_higher_rel.float().sum(dim=-1) + (p_ahead_score * equal_rel.float()).sum(dim=-1)
        ideal_cap_gate = torch.sigmoid((cap_mid - soft_rel_art_rank) / float(cap_gate_tau))
        ideal_cap_gate = torch.where(vm, ideal_cap_gate, zeros_f)

        # Exact deterministic within-artist rank by relevance descending (for exact cap-feasible IDCG@20)
        exact_ahead_rel = strictly_higher_rel | (equal_rel & j_before_i)
        exact_rel_art_rank = exact_ahead_rel.long().sum(dim=-1)
    else:
        ideal_cap_gate = slot_gate
        exact_rel_art_rank = exact_art_rank

    return {
        "same_art": same_art,
        "soft_art_rank": soft_art_rank,
        "exact_art_rank": exact_art_rank,
        "slot_gate": slot_gate,
        "ideal_cap_gate": ideal_cap_gate,
        "exact_rel_art_rank": exact_rel_art_rank,
    }


def _compute_soft_decay_offset(soft_art_rank: torch.Tensor, *, cap: int, decay_penalty: float) -> torch.Tensor:
    """Compute smooth artist-repeat decay offset for `art_rank >= 1` (0 for 1st track of each artist)."""
    if float(decay_penalty) <= 0.0 or int(cap) <= 0:
        return torch.zeros_like(soft_art_rank)
    # Exact smooth hinge: ~0 at rank 0, ~1 at rank 1, ~2 at rank 2 (temperature 0.15)
    repeat_excess = F.softplus((soft_art_rank - 0.5) / 0.15) * 0.15
    # Subtract the tiny bias at rank=0 so 1-track artists receive exact 0.0 penalty (pure Python const, XLA-safe)
    zero_bias = math.log1p(math.exp(-0.5 / 0.15)) * 0.15
    return float(decay_penalty) * (repeat_excess - zero_bias).clamp(min=0.0)


def compute_plackett_luce_sdpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    tiers: torch.Tensor,
    *,
    cand_arts: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    ips_weights: torch.Tensor | None = None,
    cfg: V4SDPODRPOConfig | None = None,
    artist_stats: dict[str, torch.Tensor] | None = None,
    drpo_winner_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact XLA-safe multi-negative Plackett-Luce `S-DPO` (`arXiv:2406.09215`) over graded tiers.

    For each preference winner `i` (`sticky`, `exploratory`, or optionally `OAD` vs `skip`),
    contrasts `i` jointly against all valid strictly lower-tier negatives `j` (`tier_j < tier_i`):
      `L_i = softplus(logsumexp_{j in N_i}(beta * (delta_j - delta_i) + m_{ij} + log(g_neg_j)))`
    where `delta = log_softmax(s_pi / T) - log_softmax(s_ref / T)` (exact 0.0 when `pi == pi_ref`).
    """
    c = cfg if cfg is not None else V4SDPODRPOConfig()
    p = policy_logits.float()
    r = ref_logits.detach().float()
    if p.ndim != 2 or tuple(p.shape) != tuple(r.shape):
        raise ValueError(f"Expected 2D matching shapes for policy/ref logits, got {tuple(p.shape)} vs {tuple(r.shape)}")
    B, K = p.shape
    device = p.device
    vm = _normalize_valid_mask((B, K), valid_mask, device)
    t = tiers.to(device=device, dtype=torch.long)
    if tuple(t.shape) != (B, K):
        raise ValueError(f"tiers shape {tuple(t.shape)} != {(B, K)}")

    if _should_check_finite(p, enabled=c.strict_finite_check):
        if not bool(torch.isfinite(torch.where(vm, p, torch.zeros_like(p))).all()):
            raise ValueError("policy_logits contains non-finite values on valid slots")
        if not bool(torch.isfinite(torch.where(vm, r, torch.zeros_like(r))).all()):
            raise ValueError("ref_logits contains non-finite values on valid slots")
        if ips_weights is not None:
            iw_dev = ips_weights.to(device=device)
            if not bool(torch.isfinite(torch.where(vm, iw_dev, torch.zeros_like(iw_dev))).all()):
                raise ValueError("ips_weights contains non-finite values on valid slots")

    log_p, _, _ = _masked_log_softmax(p, vm, temperature=c.temperature)
    log_r, _, _ = _masked_log_softmax(r, vm, temperature=c.temperature)
    delta = torch.where(vm, log_p - log_r, torch.zeros_like(log_p))

    if artist_stats is None:
        # Use integer tiers directly as relevance priority so sticky > exploratory > unplayed > OAD > skip
        with torch.no_grad():
            artist_stats = compute_soft_cap_artist_stats(
                p,
                cand_arts,
                vm,
                cap=c.artist_cap,
                artist_rank_tau=c.artist_rank_tau,
                cap_gate_tau=c.cap_gate_tau,
                relevance=t.float(),
            )

    # Exact O(B*K) algebraic factorization of multi-negative Plackett-Luce S-DPO:
    # Since `tier_i` takes only 3 discrete winner tiers (`STICKY=4`, `EXPLORATORY=3`, `OAD=1`),
    # `logsumexp_{j: t_j < T}(beta*(delta_j - delta_i) + m(T, t_j) + log(g_j))`
    # == `logsumexp_{j: t_j < T}(beta*delta_j + m(T, t_j) + log(g_j)) - beta*delta_i`.
    # Mathematically identical to O(B*K^2) with zero (B, K, K) allocation and 0 graph breaks!
    v_neg = float(c.beta) * delta
    if int(c.artist_cap) > 0 and cand_arts is not None and bool(c.suppress_excess_negatives):
        slot_gate_det = artist_stats["slot_gate"].detach().clamp(min=float(c.excess_neg_floor), max=1.0)
        v_neg = v_neg + torch.log(slot_gate_det)

    # Margin vectors per discrete winner tier T in {STICKY=4, EXPLORATORY=3, OAD=1}
    m_base = torch.zeros((B, K), dtype=torch.float32, device=device)
    if float(c.margin_unplayed) != 0.0:
        m_base = torch.where(t == TIER_UNPLAYED, torch.full_like(m_base, float(c.margin_unplayed)), m_base)
    if float(c.margin_oad) != 0.0:
        m_base = torch.where(t == TIER_OAD, torch.full_like(m_base, float(c.margin_oad)), m_base)
    if float(c.margin_skip) != 0.0:
        m_base = torch.where(t == TIER_SKIP, torch.full_like(m_base, float(c.margin_skip)), m_base)

    m_sticky = m_base
    if float(c.margin_sticky_vs_expl) != 0.0:
        m_sticky = torch.where(t == TIER_EXPLORATORY, torch.full_like(m_sticky, float(c.margin_sticky_vs_expl)), m_sticky)

    lse_st, has_st = _masked_logsumexp(v_neg + m_sticky, vm & (t < TIER_STICKY), dim=-1)  # (B,)
    lse_ex, has_ex = _masked_logsumexp(v_neg + m_base, vm & (t < TIER_EXPLORATORY), dim=-1)  # (B,)
    lse_oa, has_oa = _masked_logsumexp(v_neg + float(c.margin_skip), vm & (t < TIER_OAD), dim=-1)  # (B,)

    is_sticky = vm & (t >= TIER_STICKY)
    is_expl = vm & (t == TIER_EXPLORATORY)
    is_oad_w = vm & (t == TIER_OAD) & (float(c.oad_vs_skip_weight) > 0.0)

    lse_tier = torch.zeros((B, K), dtype=torch.float32, device=device)
    lse_tier = torch.where(is_oad_w, lse_oa.unsqueeze(-1), lse_tier)
    lse_tier = torch.where(is_expl, lse_ex.unsqueeze(-1), lse_tier)
    lse_tier = torch.where(is_sticky, lse_st.unsqueeze(-1), lse_tier)

    has_neg = (is_sticky & has_st.unsqueeze(-1)) | (is_expl & has_ex.unsqueeze(-1)) | (is_oad_w & has_oa.unsqueeze(-1))
    lse_neg = lse_tier - float(c.beta) * delta
    per_item_loss = torch.where(has_neg, F.softplus(lse_neg), torch.zeros_like(lse_neg))

    # Per-winner importance weight: graded tier weight * IPS * Soft-Cap2 ideal feasibility * optional DRPO rank weight
    w_tier = torch.zeros((B, K), dtype=torch.float32, device=device)
    w_tier = torch.where(t >= TIER_STICKY, torch.full_like(w_tier, float(c.sticky_weight)), w_tier)
    w_tier = torch.where(t == TIER_EXPLORATORY, torch.full_like(w_tier, float(c.exploratory_weight)), w_tier)
    if float(c.oad_vs_skip_weight) > 0.0:
        w_tier = torch.where(t == TIER_OAD, torch.full_like(w_tier, float(c.oad_vs_skip_weight)), w_tier)

    w_win = w_tier
    if ips_weights is not None:
        w_win = w_win * ips_weights.to(device=device, dtype=torch.float32).clamp(min=0.0)
    if int(c.artist_cap) > 0 and cand_arts is not None:
        # Suppress wasted gradient on artist rank >= cap winners whose artist already has cap higher/equal hits,
        # while keeping OAD->skip comparisons active if applicable.
        cap_w = torch.where(
            t >= TIER_EXPLORATORY,
            artist_stats["ideal_cap_gate"].detach(),
            torch.ones_like(w_win),
        )
        w_win = w_win * cap_w
    if drpo_winner_weights is not None and c.use_drpo_dcg_weights_in_sdpo:
        w_win = w_win * drpo_winner_weights.detach().to(device=device, dtype=torch.float32).clamp(min=0.0)

    w_eff = torch.where(has_neg, w_win, torch.zeros_like(w_win))
    # Per-row normalization so heavy-hit users do not drown light-hit users
    row_w_sum = w_eff.sum(dim=-1)
    row_active = row_w_sum > 1e-8
    row_loss = (per_item_loss * w_eff).sum(dim=-1) / row_w_sum.clamp(min=1e-8)
    safe_row_loss = torch.where(row_active, row_loss, torch.zeros_like(row_loss))
    loss_sdpo = torch.where(
        row_active.any(),
        safe_row_loss.sum() / row_active.float().sum().clamp(min=1.0),
        p.sum() * 0.0,
    )

    # O(B*K) diagnostic (no (B, K, K) allocation): mean fraction of winners beating max lower-tier negative
    max_lt_st, _ = _masked_logsumexp(p * 100.0, vm & (t < TIER_STICKY), dim=-1)
    max_lt_ex, _ = _masked_logsumexp(p * 100.0, vm & (t < TIER_EXPLORATORY), dim=-1)
    max_lt_oa, _ = _masked_logsumexp(p * 100.0, vm & (t < TIER_OAD), dim=-1)
    max_neg_p = torch.where(
        is_sticky,
        (max_lt_st / 100.0).unsqueeze(-1),
        torch.where(is_expl, (max_lt_ex / 100.0).unsqueeze(-1), (max_lt_oa / 100.0).unsqueeze(-1)),
    )
    win_beats_hardest = ((p > max_neg_p) & has_neg).float().sum() / has_neg.float().sum().clamp(min=1.0)
    stats = {
        "loss_sdpo": loss_sdpo.detach(),
        "sdpo_pair_acc": win_beats_hardest.detach(),
        "sdpo_active_rows": row_active.float().mean().detach(),
        "sdpo_mean_delta_abs": (delta.abs() * vm.float()).sum().detach() / vm.float().sum().clamp(min=1.0).detach(),
    }
    return loss_sdpo, stats


def compute_drpo_top20_ndcg_loss(
    policy_logits: torch.Tensor,
    gains: torch.Tensor,
    *,
    cand_arts: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    ips_weights: torch.Tensor | None = None,
    cfg: V4SDPODRPOConfig | None = None,
    artist_stats: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact static-shape Differentiable Top-20 NDCG (`DRPO`, `arXiv:2410.18127`) + `Soft-Cap2`.

    Computes smooth cap-feasible global ranks using `slot_gate` (only cap-feasible tracks occupy
    global Top-20 slots), smooth Top-20 cutoff discount with a small tail gradient floor, and
    exact vectorized cap-feasible `IDCG@20` normalization (zero Python loops, zero CPU copies).
    """
    c = cfg if cfg is not None else V4SDPODRPOConfig()
    p = policy_logits.float()
    g = gains.to(device=p.device, dtype=torch.float32)
    if p.ndim != 2 or tuple(p.shape) != tuple(g.shape):
        raise ValueError(f"Expected 2D matching shapes for policy_logits/gains, got {tuple(p.shape)} vs {tuple(g.shape)}")
    B, K = p.shape
    device = p.device
    vm = _normalize_valid_mask((B, K), valid_mask, device)

    if _should_check_finite(p, enabled=c.strict_finite_check):
        if not bool(torch.isfinite(torch.where(vm, p, torch.zeros_like(p))).all()):
            raise ValueError("policy_logits contains non-finite values on valid slots")
        if not bool(torch.isfinite(torch.where(vm, g, torch.zeros_like(g))).all()):
            raise ValueError("gains contains non-finite values on valid slots")
        if ips_weights is not None:
            iw_dev = ips_weights.to(device=device)
            if not bool(torch.isfinite(torch.where(vm, iw_dev, torch.zeros_like(iw_dev))).all()):
                raise ValueError("ips_weights contains non-finite values on valid slots")

    g_pos = torch.where(vm, g.clamp(min=0.0), torch.zeros_like(g))
    if c.drpo_gain_mode == "exp2":
        g_pos = torch.where(vm, torch.pow(2.0, g_pos.clamp(max=8.0)) - 1.0, torch.zeros_like(g_pos))
    if ips_weights is not None:
        g_pos = g_pos * ips_weights.to(device=device, dtype=torch.float32).clamp(min=0.0)

    if artist_stats is None:
        with torch.no_grad():
            artist_stats = compute_soft_cap_artist_stats(
                p,
                cand_arts,
                vm,
                cap=c.artist_cap,
                artist_rank_tau=c.artist_rank_tau,
                cap_gate_tau=c.cap_gate_tau,
                relevance=g_pos,
            )

    use_cap = int(c.artist_cap) > 0 and cand_arts is not None
    if use_cap:
        # Suppress 3rd+ positive slot occupancy (`FM-3`), while keeping full negative push on
        # unplayed/negative tracks unless `suppress_excess_negatives=True` (prevents Gate 2 depth inflation!).
        if bool(c.suppress_excess_negatives):
            slot_occ = artist_stats["slot_gate"].detach()
        else:
            slot_occ = torch.where(g_pos > 0.0, artist_stats["slot_gate"].detach(), vm.float())
        ideal_gate = artist_stats["ideal_cap_gate"].detach()
        if c.apply_soft_decay_in_loss and float(c.soft_decay_penalty) > 0.0:
            decay_off = _compute_soft_decay_offset(
                artist_stats["soft_art_rank"].detach(),
                cap=c.artist_cap,
                decay_penalty=c.soft_decay_penalty,
            )
            # Apply soft repeat decay ONLY to positive/multi-track comparison without releasing negative pressure
            s_eff = p - torch.where(g_pos > 0.0, decay_off, torch.zeros_like(decay_off))
        else:
            s_eff = p
    else:
        slot_occ = vm.float()
        ideal_gate = vm.float()
        s_eff = p

    # Smooth cap-feasible global rank r_i = sum_{j != i} slot_occ_j * sigmoid((s_j - s_i) / rank_tau)
    eye = torch.eye(K, dtype=torch.bool, device=device).unsqueeze(0)
    pair_valid = vm.unsqueeze(2) & vm.unsqueeze(1) & (~eye)
    s_diff = torch.where(pair_valid, s_eff.unsqueeze(1) - s_eff.unsqueeze(2), torch.zeros((B, K, K), dtype=torch.float32, device=device))
    p_ahead = torch.sigmoid(s_diff / float(c.rank_tau)) * pair_valid.float()
    soft_rank = (p_ahead * slot_occ.unsqueeze(1)).sum(dim=-1)  # (B, K)

    # Smooth Top-K cutoff discount with tail gradient floor (strictly decreasing in soft_rank >= 0)
    inv_log2_rank = 1.0 / torch.log2(soft_rank + 2.0)
    top_gate = torch.sigmoid((float(c.top_k) - 0.5 - soft_rank) / float(c.cutoff_tau))
    tf = float(c.tail_discount_floor)
    discount = inv_log2_rank * (tf + (1.0 - tf) * top_gate)

    # Cap-feasible gain per item (zeros/suppresses 3rd+ positive of same artist when top-cap already filled)
    g_eff = g_pos * ideal_gate

    # Exact vectorized cap-feasible IDCG@top_k (zero Python loops!)
    if use_cap:
        g_for_idcg = torch.where(artist_stats["exact_rel_art_rank"] < int(c.artist_cap), g_pos, torch.zeros_like(g_pos))
    else:
        g_for_idcg = g_pos
    k_eff = min(K, int(c.top_k))
    top_gains = torch.topk(g_for_idcg, k=k_eff, dim=-1, largest=True, sorted=True).values
    ideal_disc = 1.0 / torch.log2(torch.arange(k_eff, dtype=torch.float32, device=device) + 2.0)
    idcg = (top_gains * ideal_disc.unsqueeze(0)).sum(dim=-1)  # (B,)

    dcg = (g_eff * discount).sum(dim=-1)
    has_pos = idcg > 1e-8
    diff_ndcg = torch.where(has_pos, dcg / idcg.clamp(min=1e-8), torch.zeros_like(dcg))
    # Cap at 1.0 only in metric reporting; do NOT clamp gradient-bearing diff_ndcg away from 1.0
    loss_per_row = torch.where(has_pos, 1.0 - diff_ndcg, torch.zeros_like(diff_ndcg))
    loss_drpo = torch.where(
        has_pos.any(),
        loss_per_row.sum() / has_pos.float().sum().clamp(min=1.0),
        p.sum() * 0.0,
    )

    stats = {
        "loss_drpo": loss_drpo.detach(),
        "drpo_diff_ndcg20": torch.where(
            has_pos.any(),
            diff_ndcg.sum() / has_pos.float().sum().clamp(min=1.0),
            p.new_zeros(()),
        ).detach(),
        "drpo_active_rows": has_pos.float().mean().detach(),
        "drpo_winner_dcg_weights": (discount.detach() / discount.detach().max(dim=-1, keepdim=True).values.clamp(min=1e-6)),
    }
    return loss_drpo, stats


def _materialize_eager_metrics(raw_metrics: dict[str, torch.Tensor]) -> dict[str, float]:
    """Convert detached scalar metric tensors to Python floats on eager (non-XLA) devices only."""
    return {k: float(v.detach().item()) for k, v in raw_metrics.items()}


class V4SDPODRPOLoss(nn.Module):
    """Combined XLA/TPU-safe Listwise `S-DPO` + `DRPO` + `Soft-Cap2` + Reverse-KL objective."""

    def __init__(self, cfg: V4SDPODRPOConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else V4SDPODRPOConfig()

    def forward(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        *,
        tiers: torch.Tensor | None = None,
        gains: torch.Tensor | None = None,
        cand_arts: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        ips_weights: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        if tiers is None and gains is None:
            raise ValueError("At least one of `tiers` or `gains` must be provided")

        p = policy_logits.float()
        r = ref_logits.detach().float()
        if p.ndim != 2 or tuple(p.shape) != tuple(r.shape):
            raise ValueError(f"Expected 2D matching shapes for policy/ref logits, got {tuple(p.shape)} vs {tuple(r.shape)}")
        B, K = p.shape
        device = p.device
        vm = _normalize_valid_mask((B, K), valid_mask, device)

        if tiers is None:
            assert gains is not None
            t_in = relevance_to_engagement_tiers(gains.to(device=device))
        else:
            t_in = tiers.to(device=device, dtype=torch.long)

        if gains is None:
            g_in = tiers_to_dcg_gains(
                t_in,
                sticky_gain=c.sticky_gain,
                exploratory_gain=c.exploratory_gain,
            )
        else:
            g_in = gains.to(device=device, dtype=torch.float32)

        # Shared static-shape Soft-Cap2 artist statistics (detached gates; computed once under no_grad)
        with torch.no_grad():
            artist_stats = compute_soft_cap_artist_stats(
                p,
                cand_arts,
                vm,
                cap=c.artist_cap,
                artist_rank_tau=c.artist_rank_tau,
                cap_gate_tau=c.cap_gate_tau,
                relevance=t_in.float(),
            )

        # 1. Exact reverse KL anchor (always exact 0.0 when policy_logits == ref_logits)
        loss_kl = compute_reverse_kl_anchor(
            p,
            r,
            vm,
            temperature=c.temperature,
            strict_finite_check=c.strict_finite_check,
        )

        # 2. Differentiable Top-20 NDCG (`DRPO`)
        if float(c.drpo_weight) > 0.0 or c.use_drpo_dcg_weights_in_sdpo:
            loss_drpo, drpo_stats = compute_drpo_top20_ndcg_loss(
                p,
                g_in,
                cand_arts=cand_arts,
                valid_mask=vm,
                ips_weights=ips_weights,
                cfg=c,
                artist_stats=artist_stats,
            )
            winner_dcg_w = drpo_stats["drpo_winner_dcg_weights"]
        else:
            loss_drpo = p.sum() * 0.0
            drpo_stats = {
                "loss_drpo": loss_drpo.detach(),
                "drpo_diff_ndcg20": p.new_zeros(()),
                "drpo_active_rows": p.new_zeros(()),
            }
            winner_dcg_w = None

        # 3. Plackett-Luce S-DPO over graded engagement tiers
        if float(c.sdpo_weight) > 0.0:
            loss_sdpo, sdpo_stats = compute_plackett_luce_sdpo_loss(
                p,
                r,
                t_in,
                cand_arts=cand_arts,
                valid_mask=vm,
                ips_weights=ips_weights,
                cfg=c,
                artist_stats=artist_stats,
                drpo_winner_weights=winner_dcg_w,
            )
        else:
            loss_sdpo = p.sum() * 0.0
            sdpo_stats = {
                "loss_sdpo": loss_sdpo.detach(),
                "sdpo_pair_acc": p.new_zeros(()),
                "sdpo_active_rows": p.new_zeros(()),
                "sdpo_mean_delta_abs": p.new_zeros(()),
            }

        total = (
            float(c.sdpo_weight) * loss_sdpo
            + float(c.drpo_weight) * loss_drpo
            + float(c.kl_anchor_weight) * loss_kl
        )

        if not return_metrics:
            return total, {}

        # Measure fraction of positive tracks suppressed by Soft-Cap2 (FM-3 excess rank >= 3 diagnostic)
        is_pos = vm & (t_in >= TIER_EXPLORATORY)
        pos_cnt = is_pos.float().sum().clamp(min=1.0)
        excess_pos_frac = ((artist_stats["exact_art_rank"] >= max(int(c.artist_cap), 1)) & is_pos).float().sum() / pos_cnt
        cap_excess_t = excess_pos_frac.detach() if int(c.artist_cap) > 0 else total.new_zeros(())
        raw_metrics: dict[str, torch.Tensor] = {
            "loss_total": total.detach(),
            "loss_sdpo": loss_sdpo.detach(),
            "loss_drpo": loss_drpo.detach(),
            "loss_kl": loss_kl.detach(),
            "sdpo_pair_acc": sdpo_stats["sdpo_pair_acc"].detach(),
            "drpo_diff_ndcg20": drpo_stats["drpo_diff_ndcg20"].detach(),
            "soft_cap_excess_pos_frac": cap_excess_t,
        }
        if is_tpu_or_xla_device(p.device):
            return total, raw_metrics
        return total, _materialize_eager_metrics(raw_metrics)


class V4SDPODRPOTrainerStep(nn.Module):
    """Single-graph compile-clean policy/ref wrapper enforcing exact `KL == 0.0` under `.train()`.

    Keeps `ref_model` permanently frozen in `.eval()` mode (`requires_grad=False`) and optionally
    matches deterministic eval stochasticity (`match_eval_stochasticity=True`, default) on
    `policy_model` during preference post-training so `policy == ref` yields exact `KL == 0.0`
    even after `wrapper.train()` is called, while preserving full parameter gradients on `policy_model`.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        ref_model: nn.Module,
        criterion: V4SDPODRPOLoss | None = None,
        *,
        match_eval_stochasticity: bool = True,
    ):
        super().__init__()
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.criterion = criterion if criterion is not None else V4SDPODRPOLoss()
        self.match_eval_stochasticity = bool(match_eval_stochasticity)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        if self.match_eval_stochasticity:
            self.policy_model.eval()

    def train(self, mode: bool = True) -> "V4SDPODRPOTrainerStep":
        super().train(mode)
        self.ref_model.eval()
        if self.match_eval_stochasticity:
            self.policy_model.eval()
        return self

    def _call_ranker(self, model: nn.Module, x: torch.Tensor, cand_arts: torch.Tensor | None) -> torch.Tensor:
        if bool(getattr(model, "accepts_extra_kwargs", False)):
            out = model(x, cand_arts=cand_arts)
        else:
            out = model(x)
        return out[0] if isinstance(out, tuple) else out

    def forward(
        self,
        x: torch.Tensor,
        *,
        tiers: torch.Tensor | None = None,
        gains: torch.Tensor | None = None,
        cand_arts: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        ips_weights: torch.Tensor | None = None,
        ref_logits: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Runtime contract assertion (`AGENTS.md` #5): ref_model must NEVER be in train() mode!
        if self.ref_model.training:
            raise RuntimeError("V4SDPODRPOTrainerStep invariant violation: ref_model is in train() mode")
        if self.match_eval_stochasticity and self.policy_model.training:
            raise RuntimeError("V4SDPODRPOTrainerStep invariant violation: policy_model/ref_model mode mismatch")

        policy_logits = self._call_ranker(self.policy_model, x, cand_arts)
        if ref_logits is None:
            with torch.no_grad():
                ref_logits = self._call_ranker(self.ref_model, x, cand_arts)
        return self.criterion(
            policy_logits,
            ref_logits,
            tiers=tiers,
            gains=gains,
            cand_arts=cand_arts,
            valid_mask=valid_mask,
            ips_weights=ips_weights,
            return_metrics=return_metrics,
        )


# ---------------------------------------------------------------------------
# Inference Soft-Cap2 Reranking & Exact FM-3 / FM-9 Eviction Diagnostics
# ---------------------------------------------------------------------------


def soft_cap2_rerank_scores(
    scores: np.ndarray | torch.Tensor,
    cand_arts: np.ndarray | torch.Tensor,
    *,
    cap: int = 2,
    decay_penalty: float = 0.35,
    scale_by_std: bool = True,
    valid_mask: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Apply exact `Soft-Cap2` artist-repeat decay to candidate score matrices `(U, K)`.

    Theorem (submodular within-artist monotonicity): for any `decay_penalty >= 0`, greedy
    sequential selection with `score - eff_pen * artist_count` under hard `cap` produces the
    exact same slate order as sorting candidates with `art_rank < cap` by
    `score - eff_pen * art_rank` descending (with `art_rank >= cap` masked out).
    """
    is_torch = isinstance(scores, torch.Tensor)
    if is_torch:
        s = scores.float()
        arts = torch.as_tensor(cand_arts, dtype=torch.long, device=s.device)
        vm = _normalize_valid_mask(tuple(s.shape), valid_mask if isinstance(valid_mask, torch.Tensor) else None, s.device)
        if _should_check_finite(s, enabled=True) and not bool(
            torch.isfinite(torch.where(vm, s, torch.zeros_like(s))).all()
        ):
            raise ValueError("soft_cap2_rerank_scores received non-finite scores")
        stats = compute_soft_cap_artist_stats(s, arts, vm, cap=cap)
        r_exact = stats["exact_art_rank"].float()
        if scale_by_std:
            cnt = vm.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            mu = torch.where(vm, s, torch.zeros_like(s)).sum(dim=-1, keepdim=True) / cnt
            var = torch.where(vm, (s - mu).pow(2), torch.zeros_like(s)).sum(dim=-1, keepdim=True) / cnt
            sd = torch.sqrt(var + 1e-8)
            eff_pen = float(decay_penalty) * sd
        else:
            eff_pen = torch.full((s.shape[0], 1), float(decay_penalty), dtype=torch.float32, device=s.device)
        adj = s - eff_pen * r_exact
        keep = vm & (stats["exact_art_rank"] < int(cap)) if int(cap) > 0 else vm
        return torch.where(keep, adj, torch.full_like(adj, -1e9))

    s_np = np.asarray(scores, dtype=np.float64)
    arts_np = np.asarray(cand_arts, dtype=np.int64)
    vm_np = np.ones_like(s_np, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if s_np.ndim != 2 or arts_np.shape != s_np.shape:
        raise ValueError(f"Expected 2D matching scores/cand_arts, got {s_np.shape} vs {arts_np.shape}")
    if np.any(vm_np) and not np.all(np.isfinite(s_np[vm_np])):
        raise ValueError("soft_cap2_rerank_scores received non-finite scores")

    U, K = s_np.shape
    out = np.full((U, K), -1e9, dtype=np.float32)
    cap_i = int(cap)
    pen = float(decay_penalty)
    for u in range(U):
        valid_idx = np.flatnonzero(vm_np[u])
        if len(valid_idx) == 0:
            continue
        su = s_np[u, valid_idx]
        eff_pen = pen * float(np.std(su) + 1e-8) if scale_by_std else pen
        order = valid_idx[np.argsort(-su, kind="mergesort")]
        cnts: dict[int, int] = {}
        for idx in order:
            a = int(arts_np[u, idx])
            c_art = cnts.get(a, 0) if a >= 0 else 0
            if cap_i > 0 and a >= 0 and c_art >= cap_i:
                continue
            out[u, idx] = float(s_np[u, idx] - eff_pen * float(c_art))
            if a >= 0:
                cnts[a] = c_art + 1
    return out


def select_top_k_soft_cap(
    scores_1d: np.ndarray,
    candidate_indices: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    top_k: int = 20,
    max_per_artist: int | None = 2,
    decay_penalty: float = 0.35,
    scale_by_std: bool = True,
    tiebreak_zeros: bool = True,
    seed: int = 0,
    pool_limit: int = 500,
) -> np.ndarray:
    """Select Top-K tracks from `candidate_indices` using `Soft-Cap2` artist-repeat decay + hard cap.

    Exact identity check: when `decay_penalty == 0.0`, delegates directly to
    `fast_rank_subset_artist_capped` for 0.00000 difference against greedy `cap=2`.
    """
    sc = np.asarray(scores_1d, dtype=np.float64)
    cands = np.asarray(candidate_indices, dtype=np.int64)
    n = len(cands)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if not np.all(np.isfinite(sc[cands])):
        raise ValueError("select_top_k_soft_cap received non-finite candidate scores")
    if float(decay_penalty) <= 0.0:
        return fast_rank_subset_artist_capped(
            sc,
            cands,
            track_artist_id,
            top_k=top_k,
            max_per_artist=max_per_artist,
            tiebreak_zeros=tiebreak_zeros,
            seed=seed,
        )

    k = min(int(top_k), n)
    cap = int(max_per_artist) if (max_per_artist is not None and int(max_per_artist) > 0) else 0
    pool_k = min(n, max(k * 12, int(pool_limit)))
    if tiebreak_zeros:
        pool = rank_subset_tiebreak(sc, cands, top_k=pool_k, seed=seed)
    else:
        pool = fast_rank_subset(sc, cands, top_k=pool_k)

    # Scale penalty by unseen-candidate score std (consistent across Stage-1/Stage-2 logit scales)
    eff_pen = float(decay_penalty) * float(np.std(sc[cands]) + 1e-8) if scale_by_std else float(decay_penalty)

    kept_idx: list[int] = []
    kept_adj: list[float] = []
    counts: dict[int, int] = {}
    for idx in pool:
        ii = int(idx)
        aid = int(track_artist_id[ii])
        c_art = counts.get(aid, 0)
        if cap > 0 and c_art >= cap:
            continue
        kept_idx.append(ii)
        kept_adj.append(float(sc[ii] - eff_pen * float(c_art)))
        counts[aid] = c_art + 1

    if len(kept_idx) < k and pool_k < n:
        full = rank_subset_tiebreak(sc, cands, top_k=n, seed=seed) if tiebreak_zeros else fast_rank_subset(sc, cands, top_k=n)
        kept_idx = []
        kept_adj = []
        counts = {}
        for idx in full:
            ii = int(idx)
            aid = int(track_artist_id[ii])
            c_art = counts.get(aid, 0)
            if cap > 0 and c_art >= cap:
                continue
            kept_idx.append(ii)
            kept_adj.append(float(sc[ii] - eff_pen * float(c_art)))
            counts[aid] = c_art + 1

    if not kept_idx:
        return np.zeros(0, dtype=np.int64)
    adj_arr = np.asarray(kept_adj, dtype=np.float64)
    idx_arr = np.asarray(kept_idx, dtype=np.int64)
    # Stable mergesort preserves original deterministic tie-break order
    ord_adj = np.argsort(-adj_arr, kind="mergesort")[:k]
    return idx_arr[ord_adj]


def count_cap_evicted_hits(
    scores_mat: np.ndarray,
    unseen_pools: Sequence[np.ndarray],
    targets_list: Sequence[set[int]],
    sticky_list: Sequence[set[int] | None],
    track_artist_id: np.ndarray,
    *,
    top_k: int = 20,
    max_per_artist: int = 2,
    decay_penalty: float = 0.0,
    scale_by_std: bool = True,
) -> dict[str, float | int]:
    """Compute exact FM-3 wasted rank>=3 & FM-9 cap-evicted hit/sticky diagnostics across users."""
    sc = np.asarray(scores_mat, dtype=np.float64)
    arts = np.asarray(track_artist_id, dtype=np.int64)
    n_users = len(unseen_pools)

    unc_hits = 0
    unc_sticky = 0
    cap_hits = 0
    cap_sticky = 0
    evicted_hits = 0
    evicted_sticky = 0
    rescued_hits = 0
    rescued_sticky = 0
    users_with_eviction = 0
    users_with_gt_cap_artist = 0
    rank3plus_hits = 0
    rank3plus_sticky = 0
    ndcg_unc_list: list[float] = []
    ndcg_cap_list: list[float] = []
    sticky_ndcg_cap_list: list[float] = []
    ua_cap_list: list[float] = []

    inv_log2 = 1.0 / np.log2(np.arange(int(top_k), dtype=np.float64) + 2.0)

    def _ndcg_at_k(ranked: np.ndarray, tgts: set[int]) -> float:
        if not tgts or len(ranked) == 0:
            return 0.0
        dcg = sum(float(inv_log2[r]) for r, idx in enumerate(ranked[:top_k]) if int(idx) in tgts)
        idcg = float(np.sum(inv_log2[: min(int(top_k), len(tgts))]))
        return dcg / max(idcg, 1e-8)

    for ui in range(n_users):
        pool = unseen_pools[ui]
        tgts = targets_list[ui]
        st = sticky_list[ui] or set()

        top_unc = fast_rank_subset_artist_capped(
            sc[ui], pool, arts, top_k=top_k, max_per_artist=None, tiebreak_zeros=True, seed=ui,
        )
        top_cap = select_top_k_soft_cap(
            sc[ui],
            pool,
            arts,
            top_k=top_k,
            max_per_artist=max_per_artist,
            decay_penalty=decay_penalty,
            scale_by_std=scale_by_std,
            tiebreak_zeros=True,
            seed=ui,
        )

        unc_set = {int(x) for x in top_unc[:top_k]}
        cap_set = {int(x) for x in top_cap[:top_k]}

        u_h = unc_set & tgts
        c_h = cap_set & tgts
        u_s = unc_set & st
        c_s = cap_set & st

        ev_h = u_h - cap_set
        ev_s = u_s - cap_set
        rs_h = c_h - unc_set
        rs_s = c_s - unc_set

        unc_hits += len(u_h)
        unc_sticky += len(u_s)
        cap_hits += len(c_h)
        cap_sticky += len(c_s)
        evicted_hits += len(ev_h)
        evicted_sticky += len(ev_s)
        rescued_hits += len(rs_h)
        rescued_sticky += len(rs_s)
        if ev_h:
            users_with_eviction += 1

        # FM-3: count unconstrained Top-20 hits sitting at within-artist rank >= max_per_artist
        art_cnts: dict[int, int] = {}
        has_gt_cap = False
        for idx in top_unc[:top_k]:
            ii = int(idx)
            a = int(arts[ii])
            c_a = art_cnts.get(a, 0)
            if c_a >= int(max_per_artist):
                has_gt_cap = True
                if ii in tgts:
                    rank3plus_hits += 1
                if ii in st:
                    rank3plus_sticky += 1
            art_cnts[a] = c_a + 1
        if has_gt_cap:
            users_with_gt_cap_artist += 1

        ndcg_unc_list.append(_ndcg_at_k(top_unc, tgts))
        ndcg_cap_list.append(_ndcg_at_k(top_cap, tgts))
        if st:
            sticky_ndcg_cap_list.append(_ndcg_at_k(top_cap, st))
        ua_cap_list.append(float(len({int(arts[int(x)]) for x in top_cap[:top_k]})))

    return {
        "n_users": int(n_users),
        "unconstrained_hits": int(unc_hits),
        "unconstrained_sticky_hits": int(unc_sticky),
        "capped_hits": int(cap_hits),
        "capped_sticky_hits": int(cap_sticky),
        "evicted_hits": int(evicted_hits),
        "evicted_sticky_hits": int(evicted_sticky),
        "rescued_hits": int(rescued_hits),
        "rescued_sticky_hits": int(rescued_sticky),
        "net_hits_delta": int(cap_hits - unc_hits),
        "net_sticky_delta": int(cap_sticky - unc_sticky),
        "users_with_eviction": int(users_with_eviction),
        "users_with_eviction_pct": round(100.0 * users_with_eviction / max(n_users, 1), 2),
        "users_with_gt_cap_artist_pct": round(100.0 * users_with_gt_cap_artist / max(n_users, 1), 2),
        "wasted_rank3plus_hits": int(rank3plus_hits),
        "wasted_rank3plus_hits_pct": round(100.0 * rank3plus_hits / max(unc_hits, 1), 2),
        "wasted_rank3plus_sticky_hits": int(rank3plus_sticky),
        "ndcg20_unconstrained": round(float(np.mean(ndcg_unc_list)) if ndcg_unc_list else 0.0, 5),
        "ndcg20_capped": round(float(np.mean(ndcg_cap_list)) if ndcg_cap_list else 0.0, 5),
        "sticky_ndcg20_capped": round(float(np.mean(sticky_ndcg_cap_list)) if sticky_ndcg_cap_list else 0.0, 5),
        "unique_artists20_capped": round(float(np.mean(ua_cap_list)) if ua_cap_list else 0.0, 3),
    }
