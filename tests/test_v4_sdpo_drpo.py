"""Strict mutant, invariant, and XLA static-shape unit tests for V4 Exp 8 (`S-DPO` + `DRPO` + `Soft-Cap2`)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from eigenrhythm.bench.eval_harness import assert_neural_health
from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.v4.sdpo_drpo import (
    TIER_EXPLORATORY,
    TIER_OAD,
    TIER_SKIP,
    TIER_STICKY,
    TIER_UNPLAYED,
    V4SDPODRPOConfig,
    V4SDPODRPOLoss,
    V4SDPODRPOTrainerStep,
    compute_drpo_top20_ndcg_loss,
    compute_plackett_luce_sdpo_loss,
    compute_reverse_kl_anchor,
    compute_soft_cap_artist_stats,
    count_cap_evicted_hits,
    relevance_to_engagement_tiers,
    select_top_k_soft_cap,
    soft_cap2_rerank_scores,
)


class _TinyDropoutRanker(nn.Module):
    """Lightweight post-ranker with heavy Dropout to test `.train()` KL==0.0 parity."""

    def __init__(self, in_dim: int = 12, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden, 1),
        )
        self.skip = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.net(x) + self.skip(x)).squeeze(-1)


# ---------------------------------------------------------------------------
# 1. Exact KL == 0.0 (< 1e-7) when pi == pi_ref (including under train() mode)
# ---------------------------------------------------------------------------


def test_exact_kl_zero_when_policy_equals_ref_direct_and_under_train_mode() -> None:
    torch.manual_seed(42)
    B, K = 6, 32
    logits = torch.randn(B, K) * 8.0
    logits[0, :4] = torch.tensor([50.0, -50.0, 25.0, -25.0])
    tiers = torch.full((B, K), TIER_UNPLAYED, dtype=torch.long)
    tiers[:, 0] = TIER_STICKY
    tiers[:, 1] = TIER_EXPLORATORY
    tiers[:, 2] = TIER_OAD
    tiers[:, 3] = TIER_SKIP
    arts = torch.randint(0, 12, (B, K))
    vm = torch.ones((B, K), dtype=torch.bool)
    vm[-1, 10:] = False

    # Direct reverse KL check
    kl_same = compute_reverse_kl_anchor(logits, logits.clone(), vm)
    assert float(kl_same.item()) < 1e-7
    assert float(kl_same.item()) == 0.0

    # Zero-margin Plackett-Luce S-DPO closed-form check when pi == pi_ref:
    # 1 sticky winner vs N=5 negatives -> exact loss = log(1 + 5) = log(6)
    cfg_closed = V4SDPODRPOConfig(
        artist_cap=0,
        margin_skip=0.0,
        margin_oad=0.0,
        margin_unplayed=0.0,
        margin_sticky_vs_expl=0.0,
        oad_vs_skip_weight=0.0,
        use_drpo_dcg_weights_in_sdpo=False,
        drpo_weight=0.0,
        kl_anchor_weight=0.10,
    )
    crit_closed = V4SDPODRPOLoss(cfg_closed)
    s_small = torch.tensor([[3.5, -1.2, 0.4, 2.1, -0.7, 1.0]], requires_grad=True)
    t_small = torch.tensor([[TIER_STICKY, TIER_UNPLAYED, TIER_UNPLAYED, TIER_OAD, TIER_SKIP, TIER_UNPLAYED]])
    loss_c, met_c = crit_closed(s_small, s_small.detach().clone(), tiers=t_small)
    assert met_c["loss_kl"] < 1e-7
    assert abs(met_c["loss_sdpo"] - math.log(6.0)) < 1e-5
    assert torch.isfinite(loss_c)

    # Full combined loss under `.train()` with a stochastic Dropout(0.5) ranker:
    policy = _TinyDropoutRanker(in_dim=12, hidden=16)
    ref = copy.deepcopy(policy)
    step = V4SDPODRPOTrainerStep(policy, ref, V4SDPODRPOLoss(), match_eval_stochasticity=True)
    step.train()
    assert not step.ref_model.training, "ref_model must remain in eval() after step.train()"
    assert not step.policy_model.training, "policy_model must match ref eval stochasticity"

    x = torch.randn(B, K, 12)
    loss, metrics = step(x, tiers=tiers, cand_arts=arts, valid_mask=vm, return_metrics=True)
    assert metrics["loss_kl"] < 1e-7, f"Expected KL < 1e-7 when policy == ref under train(), got {metrics['loss_kl']}"
    loss.backward()
    health = assert_neural_health(policy, max_dead_grad_frac=0.05)
    assert health["passed"] is True

    # Mutant control: perturbing policy weights must make KL strictly positive (not hardcoded 0)
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(0.25)
    _, metrics_diff = step(x, tiers=tiers, cand_arts=arts, valid_mask=vm, return_metrics=True)
    assert metrics_diff["loss_kl"] > 1e-4, f"Expected KL > 1e-4 after weight perturbation, got {metrics_diff['loss_kl']}"


# ---------------------------------------------------------------------------
# 2. Monotonicity: Swapping sticky above OAD/skip/exploratory strictly lowers loss
# ---------------------------------------------------------------------------


def test_monotonicity_swapping_sticky_above_oad_skip_and_tier_margins() -> None:
    # Neutral ref_logits = 0 so KL is symmetric under exact permutation of policy logits!
    ref = torch.zeros((1, 8), dtype=torch.float32)
    arts = torch.arange(8, dtype=torch.long).unsqueeze(0)  # all distinct artists
    tiers = torch.tensor([[TIER_STICKY, TIER_EXPLORATORY, TIER_UNPLAYED, TIER_UNPLAYED, TIER_OAD, TIER_SKIP, TIER_UNPLAYED, TIER_UNPLAYED]])
    cfg = V4SDPODRPOConfig(kl_anchor_weight=0.05, artist_cap=2)
    crit = V4SDPODRPOLoss(cfg)

    # Case A: swap sticky (idx 0) above skip (idx 5)
    s_bad_skip = torch.tensor([[-2.0, 0.5, 0.0, -0.2, 0.1, 2.5, -0.5, -1.0]])
    s_good_skip = s_bad_skip.clone()
    s_good_skip[0, 0], s_good_skip[0, 5] = s_bad_skip[0, 5].item(), s_bad_skip[0, 0].item()

    l_bad_s, m_bad_s = crit(s_bad_skip, ref, tiers=tiers, cand_arts=arts)
    l_good_s, m_good_s = crit(s_good_skip, ref, tiers=tiers, cand_arts=arts)
    assert float(l_good_s.item()) < float(l_bad_s.item())
    assert m_good_s["loss_sdpo"] < m_bad_s["loss_sdpo"]
    assert m_good_s["loss_drpo"] < m_bad_s["loss_drpo"]

    # Case B: swap sticky (idx 0) above OAD (idx 4)
    s_bad_oad = torch.tensor([[-1.5, 0.4, 0.0, -0.2, 2.2, -2.5, -0.5, -1.0]])
    s_good_oad = s_bad_oad.clone()
    s_good_oad[0, 0], s_good_oad[0, 4] = s_bad_oad[0, 4].item(), s_bad_oad[0, 0].item()

    l_bad_o, m_bad_o = crit(s_bad_oad, ref, tiers=tiers, cand_arts=arts)
    l_good_o, m_good_o = crit(s_good_oad, ref, tiers=tiers, cand_arts=arts)
    assert float(l_good_o.item()) < float(l_bad_o.item())
    assert m_good_o["loss_sdpo"] < m_bad_o["loss_sdpo"]
    assert m_good_o["loss_drpo"] < m_bad_o["loss_drpo"]

    # Case C: swap sticky (idx 0) above exploratory (idx 1)
    s_bad_ex = torch.tensor([[0.2, 2.4, -0.5, -0.6, -1.5, -2.0, -0.7, -0.8]])
    s_good_ex = s_bad_ex.clone()
    s_good_ex[0, 0], s_good_ex[0, 1] = s_bad_ex[0, 1].item(), s_bad_ex[0, 0].item()
    l_bad_e, m_bad_e = crit(s_bad_ex, ref, tiers=tiers, cand_arts=arts)
    l_good_e, m_good_e = crit(s_good_ex, ref, tiers=tiers, cand_arts=arts)
    assert float(l_good_e.item()) < float(l_bad_e.item())
    assert m_good_e["loss_sdpo"] < m_bad_e["loss_sdpo"]
    assert m_good_e["loss_drpo"] < m_bad_e["loss_drpo"]

    # Case D: swap OAD (idx 4) above skip (idx 5) strictly lowers S-DPO loss
    s_oad_below = torch.tensor([[3.0, 2.0, 0.0, 0.0, -2.0, 1.5, 0.0, 0.0]])
    s_oad_above = s_oad_below.clone()
    s_oad_above[0, 4], s_oad_above[0, 5] = s_oad_below[0, 5].item(), s_oad_below[0, 4].item()
    l_ob, _ = compute_plackett_luce_sdpo_loss(s_oad_below, ref, tiers, cand_arts=arts, cfg=cfg)
    l_oa, _ = compute_plackett_luce_sdpo_loss(s_oad_above, ref, tiers, cand_arts=arts, cfg=cfg)
    assert float(l_oa.item()) < float(l_ob.item())

    # Case E: graded margin ordering (skip > OAD > unplayed) at identical logits
    s_pair = torch.tensor([[0.0, 1.0]])
    r_pair = torch.zeros_like(s_pair)
    cfg_m = V4SDPODRPOConfig(artist_cap=0, margin_skip=0.6, margin_oad=0.3, margin_unplayed=0.0, oad_vs_skip_weight=0.0)
    l_vs_skip, _ = compute_plackett_luce_sdpo_loss(s_pair, r_pair, torch.tensor([[TIER_STICKY, TIER_SKIP]]), cfg=cfg_m)
    l_vs_oad, _ = compute_plackett_luce_sdpo_loss(s_pair, r_pair, torch.tensor([[TIER_STICKY, TIER_OAD]]), cfg=cfg_m)
    l_vs_unp, _ = compute_plackett_luce_sdpo_loss(s_pair, r_pair, torch.tensor([[TIER_STICKY, TIER_UNPLAYED]]), cfg=cfg_m)
    assert float(l_vs_skip.item()) > float(l_vs_oad.item()) > float(l_vs_unp.item())


# ---------------------------------------------------------------------------
# 3. Soft-Cap2: Artist 3rd Track Gradient Suppression & Evicted Sticky Rescue
# ---------------------------------------------------------------------------


def test_soft_cap2_suppresses_third_track_gradient_and_rescues_evicted_sticky() -> None:
    # Artist 0 has 3 sticky tracks at scores [4.0, 3.0, 2.0]; Artists 1..7 are unplayed [1.5..-1.5].
    # Pushing Artist 0's 3rd track (idx 2, already ranked above all negatives at global rank 2)
    # wastes gradient under cap=2 and must be strongly suppressed relative to uncapped & rank-2 track.
    base_scores = torch.tensor([[4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5]])
    ref_scores = torch.zeros_like(base_scores)
    arts = torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5, 6, 7]])
    tiers_3pos = torch.tensor(
        [[TIER_STICKY, TIER_STICKY, TIER_STICKY, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED]]
    )

    s_unc = base_scores.clone().requires_grad_(True)
    cfg_unc = V4SDPODRPOConfig(artist_cap=0, kl_anchor_weight=0.0)
    loss_unc, _ = V4SDPODRPOLoss(cfg_unc)(s_unc, ref_scores, tiers=tiers_3pos, cand_arts=arts)
    loss_unc.backward()
    g_unc = s_unc.grad[0].detach()

    s_cap = base_scores.clone().requires_grad_(True)
    cfg_cap = V4SDPODRPOConfig(artist_cap=2, kl_anchor_weight=0.0)
    loss_cap, _ = V4SDPODRPOLoss(cfg_cap)(s_cap, ref_scores, tiers=tiers_3pos, cand_arts=arts)
    loss_cap.backward()
    g_cap = s_cap.grad[0].detach()

    # Under uncapped loss, track 2 receives substantial upward push (g_unc[2] < 0).
    assert float(g_unc[2].item()) < -1e-3, f"Expected strong uncapped grad on 3rd track, got {g_unc[2].item()}"
    # Under Soft-Cap2, track 0 and track 1 stay active while track 2 is suppressed by >50x.
    assert float(g_cap[1].item()) < -1e-3, f"Expected active Soft-Cap2 grad on 2nd track, got {g_cap[1].item()}"
    assert abs(float(g_cap[2].item())) < 0.02 * abs(float(g_cap[1].item())), (
        f"Expected 3rd-track grad suppressed <2% of 2nd track, got |g2|={abs(float(g_cap[2])):.6f} vs |g1|={abs(float(g_cap[1])):.6f}"
    )
    assert abs(float(g_cap[2].item())) < 0.02 * abs(float(g_unc[2].item())), (
        f"Expected 3rd-track grad suppressed <2% vs uncapped, got {abs(float(g_cap[2])):.6f} vs {abs(float(g_unc[2])):.6f}"
    )

    # Also verify pure DRPO alone suppresses 3rd track gradient by >50x
    s_drpo = base_scores.clone().requires_grad_(True)
    gains_3pos = torch.tensor([[3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    l_drpo, _ = compute_drpo_top20_ndcg_loss(s_drpo, gains_3pos, cand_arts=arts, cfg=cfg_cap)
    l_drpo.backward()
    assert abs(float(s_drpo.grad[0, 2].item())) < 0.02 * abs(float(s_drpo.grad[0, 1].item()))

    # Contrast: FM-9 evicted sticky rescue!
    # Artist 0's top-2 slots are UNPLAYED (scores 4.0, 3.0), while Artist 0's 3rd track (score 2.0) is STICKY.
    # Soft-Cap2 MUST NOT suppress this sticky hit; it must push idx 2 UP and push idx 0, 1 DOWN!
    tiers_rescue = torch.tensor(
        [[TIER_UNPLAYED, TIER_UNPLAYED, TIER_STICKY, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED]]
    )
    s_res = base_scores.clone().requires_grad_(True)
    loss_res, _ = V4SDPODRPOLoss(cfg_cap)(s_res, ref_scores, tiers=tiers_rescue, cand_arts=arts)
    loss_res.backward()
    g_res = s_res.grad[0].detach()
    assert float(g_res[2].item()) < -1e-2, f"Evicted sticky hit must get strong upward rescue grad, got {g_res[2].item()}"
    assert float(g_res[0].item()) > 0.0 and float(g_res[1].item()) > 0.0, (
        f"Blocking unplayed tracks of same artist must be pushed down, got g0={g_res[0].item()}, g1={g_res[1].item()}"
    )

    # Gate-2 anti-inflation guard (`suppress_excess_negatives=False`, default):
    # A deep artist's 3rd unplayed track (idx 2, negative) MUST still receive positive (downward-pushing)
    # negative gradient comparable to a single-track artist's unplayed track, preventing depth variance drift!
    tiers_deep_neg = torch.tensor(
        [[TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_STICKY, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED, TIER_UNPLAYED]]
    )
    s_dn = torch.tensor([[2.0, 1.5, 1.0, 2.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5]], requires_grad=True)
    loss_dn, _ = V4SDPODRPOLoss(cfg_cap)(s_dn, ref_scores, tiers=tiers_deep_neg, cand_arts=arts)
    loss_dn.backward()
    g_dn = s_dn.grad[0].detach()
    assert float(g_dn[2].item()) > 0.0, f"3rd unplayed track of deep artist must keep downward grad, got {g_dn[2].item()}"
    assert abs(float(g_dn[2].item()) - float(g_dn[4].item())) / max(abs(float(g_dn[4].item())), 1e-6) < 0.05, (
        f"Deep artist 3rd negative grad ({g_dn[2].item():.5f}) diverged from 1-track artist negative grad ({g_dn[4].item():.5f})!"
    )


# ---------------------------------------------------------------------------
# 4. Gradient Finiteness (Extreme Logits, Empty Tiers, Single Artist) + Fail-Closed NaN/Inf
# ---------------------------------------------------------------------------


def test_gradient_finiteness_extreme_logits_empty_tiers_and_single_artist_pool() -> None:
    crit = V4SDPODRPOLoss(V4SDPODRPOConfig(artist_cap=2, beta=0.5))

    # Row 0: extreme logits [-50, +50] across all 5 tiers
    # Row 1: all unplayed (empty positives/skips)
    # Row 2: all sticky (zero lower-tier negatives)
    # Row 3: all-False valid_mask (completely empty row)
    # Row 4: single-artist pool (all tracks share artist_id=7)
    # Row 5: single valid candidate only
    B, K = 6, 24
    g = torch.Generator().manual_seed(17)
    logits = (torch.rand((B, K), generator=g) * 100.0 - 50.0)
    logits[0, 0] = 50.0
    logits[0, 1] = -50.0
    logits[0, 2] = 50.0
    logits[0, 3] = -50.0
    logits = logits.requires_grad_(True)
    ref = (torch.rand((B, K), generator=g) * 100.0 - 50.0)

    tiers = torch.full((B, K), TIER_UNPLAYED, dtype=torch.long)
    tiers[0, :5] = torch.tensor([TIER_STICKY, TIER_EXPLORATORY, TIER_OAD, TIER_SKIP, TIER_STICKY])
    # Row 1 stays all TIER_UNPLAYED
    tiers[2, :] = TIER_STICKY
    tiers[3, 0] = TIER_STICKY
    tiers[4, :4] = torch.tensor([TIER_STICKY, TIER_STICKY, TIER_EXPLORATORY, TIER_SKIP])
    tiers[5, 0] = TIER_STICKY

    arts = torch.randint(0, 8, (B, K), generator=g)
    arts[4, :] = 7  # single-artist pool

    vm = torch.ones((B, K), dtype=torch.bool)
    vm[3, :] = False  # empty row
    vm[5, 1:] = False  # single valid item

    loss, metrics = crit(logits, ref, tiers=tiers, cand_arts=arts, valid_mask=vm)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert all(math.isfinite(v) for v in metrics.values()), f"Non-finite metrics: {metrics}"
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all(), "Found NaN/Inf gradient under extreme logits / edge masks"
    # Empty row (row 3) and masked slots of row 5 must have exact 0.0 gradient
    assert torch.equal(logits.grad[3], torch.zeros(K))
    assert torch.equal(logits.grad[5, 1:], torch.zeros(K - 1))


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_fail_closed_on_nan_inf_inputs(bad_val: float) -> None:
    crit = V4SDPODRPOLoss(V4SDPODRPOConfig(strict_finite_check=True))
    p = torch.randn(2, 10)
    r = torch.randn(2, 10)
    t = torch.full((2, 10), TIER_UNPLAYED, dtype=torch.long)
    t[:, 0] = TIER_STICKY
    a = torch.arange(10).unsqueeze(0).repeat(2, 1)

    p_bad = p.clone()
    p_bad[0, 3] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        crit(p_bad, r, tiers=t, cand_arts=a)

    r_bad = r.clone()
    r_bad[1, 2] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        crit(p, r_bad, tiers=t, cand_arts=a)

    with pytest.raises(ValueError, match="non-finite"):
        soft_cap2_rerank_scores(p_bad.numpy(), a.numpy(), cap=2, decay_penalty=0.35)

    with pytest.raises(ValueError, match="non-finite"):
        select_top_k_soft_cap(p_bad[0].numpy(), np.arange(10, dtype=np.int64), np.arange(10, dtype=np.int64))


# ---------------------------------------------------------------------------
# 5. XLA Static-Shape Sanity: Zero Dynamo Graph Breaks & aot_eager Fullgraph Parity
# ---------------------------------------------------------------------------


def test_xla_static_shape_zero_dynamo_graph_breaks_and_aot_eager_parity() -> None:
    torch.manual_seed(7)
    B, K, F_dim = 4, 24, 12
    policy = _TinyDropoutRanker(in_dim=F_dim, hidden=16)
    ref = copy.deepcopy(policy)
    crit = V4SDPODRPOLoss(V4SDPODRPOConfig(artist_cap=2))
    step = V4SDPODRPOTrainerStep(policy, ref, crit, match_eval_stochasticity=True)

    x = torch.randn(B, K, F_dim)
    y = torch.zeros(B, K)
    y[:, 0] = 3.0
    y[:, 1] = 1.0
    y[:, 2] = -0.5
    y[:, 3] = -1.0
    tiers = relevance_to_engagement_tiers(y)
    arts = torch.randint(0, 10, (B, K))
    vm = torch.ones((B, K), dtype=torch.bool)

    class _CompiledLossOnly(nn.Module):
        def __init__(self, mod: V4SDPODRPOTrainerStep):
            super().__init__()
            self.mod = mod

        def forward(
            self,
            x_in: torch.Tensor,
            t_in: torch.Tensor,
            a_in: torch.Tensor,
            vm_in: torch.Tensor,
        ) -> torch.Tensor:
            loss, _ = self.mod(x_in, tiers=t_in, cand_arts=a_in, valid_mask=vm_in, return_metrics=False)
            return loss

    wrapped = _CompiledLossOnly(step)
    exp = torch._dynamo.explain(wrapped)(x, tiers, arts, vm)
    assert exp.graph_break_count == 0, f"Expected 0 dynamo graph breaks, got {exp.graph_break_count}: {exp.break_reasons}"
    assert exp.graph_count == 1

    # Fullgraph aot_eager parity on forward + backward
    eager_loss = wrapped(x, tiers, arts, vm)
    eager_loss.backward()
    eager_grads = [p.grad.detach().clone() for p in policy.parameters() if p.grad is not None]
    policy.zero_grad(set_to_none=True)

    compiled = torch.compile(wrapped, fullgraph=True, backend="aot_eager")
    comp_loss = compiled(x, tiers, arts, vm)
    comp_loss.backward()
    comp_grads = [p.grad.detach().clone() for p in policy.parameters() if p.grad is not None]

    assert abs(float(eager_loss.item()) - float(comp_loss.item())) <= 1e-4
    assert len(eager_grads) == len(comp_grads) and len(eager_grads) > 0
    for eg, cg in zip(eager_grads, comp_grads):
        assert torch.allclose(eg, cg, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# 6. Soft-Cap2 Inference Reranker Parity, Submodular Theorem & Eviction Diagnostics
# ---------------------------------------------------------------------------


def test_soft_cap2_rerank_zero_decay_identity_and_submodular_equivalence() -> None:
    rng = np.random.default_rng(2026)
    n_items = 120
    track_artist_id = rng.integers(0, 35, size=n_items, dtype=np.int64)
    scores_mat = rng.normal(size=(25, n_items)).astype(np.float32)
    cands = np.arange(n_items, dtype=np.int64)

    # 1. Exact bit-for-bit identity vs greedy cap=2 when decay_penalty == 0.0
    for u in range(25):
        g_top = fast_rank_subset_artist_capped(
            scores_mat[u], cands, track_artist_id, top_k=20, max_per_artist=2, tiebreak_zeros=True, seed=u,
        )
        s_top = select_top_k_soft_cap(
            scores_mat[u], cands, track_artist_id, top_k=20, max_per_artist=2, decay_penalty=0.0, tiebreak_zeros=True, seed=u,
        )
        assert np.array_equal(g_top, s_top)

    # 2. Torch vs NumPy parity & sequential greedy submodular equivalence for decay_penalty=0.35
    cand_arts_2d = np.broadcast_to(track_artist_id[None, :], scores_mat.shape).copy()
    adj_np = soft_cap2_rerank_scores(scores_mat, cand_arts_2d, cap=2, decay_penalty=0.35, scale_by_std=True)
    adj_pt = soft_cap2_rerank_scores(
        torch.from_numpy(scores_mat), torch.from_numpy(cand_arts_2d), cap=2, decay_penalty=0.35, scale_by_std=True,
    ).numpy()
    assert np.allclose(adj_np, adj_pt, atol=1e-4)

    # Verify exact equivalence with sequential greedy selection `s_i - eff_pen * count[art_i]`
    for u in range(10):
        su = scores_mat[u].astype(np.float64)
        eff_pen = 0.35 * float(np.std(su) + 1e-8)
        picked: list[int] = []
        used = np.zeros(n_items, dtype=bool)
        cnts: dict[int, int] = {}
        for _ in range(20):
            best_i = -1
            best_v = -1e18
            for i in range(n_items):
                if used[i]:
                    continue
                c_a = cnts.get(int(track_artist_id[i]), 0)
                if c_a >= 2:
                    continue
                v = su[i] - eff_pen * c_a
                if v > best_v:
                    best_v = v
                    best_i = i
            picked.append(best_i)
            used[best_i] = True
            cnts[int(track_artist_id[best_i])] = cnts.get(int(track_artist_id[best_i]), 0) + 1
        fast_sel = select_top_k_soft_cap(
            scores_mat[u], cands, track_artist_id, top_k=20, max_per_artist=2, decay_penalty=0.35, scale_by_std=True, tiebreak_zeros=False,
        )
        assert np.array_equal(np.asarray(picked, dtype=np.int64), fast_sel)
        # Hard cap=2 respected strictly
        _, counts_out = np.unique(track_artist_id[fast_sel], return_counts=True)
        assert int(counts_out.max()) <= 2

    # 3. Verify artist stats exact_art_rank matches numpy counts
    stats = compute_soft_cap_artist_stats(torch.from_numpy(scores_mat[:4]), torch.from_numpy(cand_arts_2d[:4]), cap=2)
    assert stats["exact_art_rank"].min().item() == 0
    assert (stats["slot_gate"] >= 0.0).all() and (stats["slot_gate"] <= 1.0).all()


# ---------------------------------------------------------------------------
# 7. Gaussian Noise Null Mutant & Real-Data Read-Only Smoke Probe (`AGENTS.md` #2 & #3)
# ---------------------------------------------------------------------------


def test_gaussian_noise_null_mutant_auc_near_half_and_ndcg_near_zero() -> None:
    rng = np.random.default_rng(99)
    n_users, n_items = 200, 1000
    arts = rng.integers(0, 400, size=n_items, dtype=np.int64)
    scores = rng.normal(size=(n_users, n_items)).astype(np.float32)
    pools = [np.arange(n_items, dtype=np.int64) for _ in range(n_users)]
    targets = [set(rng.choice(n_items, size=5, replace=False).tolist()) for _ in range(n_users)]
    stickies = [set(list(t)[:2]) for t in targets]

    diag = count_cap_evicted_hits(scores, pools, targets, stickies, arts, top_k=20, max_per_artist=2, decay_penalty=0.35)
    aucs = [fast_roc_auc(scores[u], np.isin(pools[u], list(targets[u]))) for u in range(n_users)]
    mean_auc = float(np.mean(aucs))
    assert 0.45 <= mean_auc <= 0.55, f"Gaussian noise AUC must be ~0.50, got {mean_auc:.4f}"
    assert float(diag["ndcg20_capped"]) < 0.015, f"Gaussian noise NDCG@20 must be <0.015, got {diag['ndcg20_capped']}"


def test_real_data_readonly_p6_s2_slice_smoke() -> None:
    dd = resolve_data_dir()
    cache_path = dd / "phase8_wave2" / "p6_s2_cache.npz"
    if not cache_path.exists():
        pytest.skip(f"Local read-only cache not present: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as d:
        X = np.asarray(d["X_val"][:8], dtype=np.float32)
        Y = np.asarray(d["Y_val"][:8], dtype=np.float32)
        A = np.asarray(d["A_val"][:8], dtype=np.int64)

    # Slice top-128 candidates for fast CPU smoke (<0.2s)
    X_t = torch.from_numpy(X[:, :128, :])
    Y_t = torch.from_numpy(Y[:, :128])
    A_t = torch.from_numpy(A[:, :128])
    vm_t = A_t >= 0
    tiers_t = relevance_to_engagement_tiers(Y_t)

    policy = _TinyDropoutRanker(in_dim=X_t.shape[-1], hidden=16)
    ref = copy.deepcopy(policy)
    step = V4SDPODRPOTrainerStep(policy, ref, V4SDPODRPOLoss(V4SDPODRPOConfig(artist_cap=2)))
    step.train()
    loss, metrics = step(X_t, tiers=tiers_t, cand_arts=A_t, valid_mask=vm_t, return_metrics=True)
    assert metrics["loss_kl"] < 1e-7
    assert torch.isfinite(loss)
    loss.backward()
    health = assert_neural_health(policy, max_dead_grad_frac=0.05)
    assert health["passed"] is True
