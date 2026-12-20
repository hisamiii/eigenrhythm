"""Comprehensive unit, mathematical-parity, causality, autograd, and speedup tests for ParaTTT."""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")

import pytest
import torch
import torch.nn.functional as F

from eigenrhythm.taste_xfmr.parattt import (
    ParaTTTAdapterConfig,
    ParaTTTMemoryCore,
    ParaTTTTasteAdapter,
    ParaTTTTasteBlock,
    ParaTTTTasteLayer,
    _act_and_deriv,
    _chunk_delta_rule_readout,
    _chunk_gla_scan,
    _feature_clip,
    _feature_clip_vjp,
    _safe_chunk_decays,
)


def _make_contraction_inputs(
    *,
    batch: int = 2,
    heads: int = 2,
    seq_len: int = 48,
    d: int = 16,
    alpha_val: float = 0.72,
    eta_val: float = 0.14,
    dtype: torch.dtype = torch.float64,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    k = F.normalize(torch.randn((batch, heads, seq_len, d), generator=g, dtype=dtype), dim=-1)
    q = F.normalize(torch.randn((batch, heads, seq_len, d), generator=g, dtype=dtype), dim=-1)
    v = 0.6 * F.normalize(torch.randn((batch, heads, seq_len, d), generator=g, dtype=dtype), dim=-1)
    alpha = torch.full((batch, heads, seq_len), alpha_val, dtype=dtype)
    eta = torch.full((batch, heads, seq_len, 2), eta_val, dtype=dtype)
    return k, v, q, alpha, eta


@pytest.mark.parametrize("activation", ["silu", "gelu"])
def test_act_and_deriv_matches_autograd(activation: str) -> None:
    z = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    h, ds = _act_and_deriv(z, activation)
    (grad_z,) = torch.autograd.grad(h.sum(), z)
    assert torch.allclose(ds, grad_z, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("mode", ["soft", "hard", "none"])
def test_feature_clip_vjp_matches_autograd(mode: str) -> None:
    # Include both inside-unit-ball (norm < 1) and outside-unit-ball (norm > 1) vectors
    g_rng = torch.Generator().manual_seed(7)
    u_small = 0.3 * torch.randn(3, 8, generator=g_rng, dtype=torch.float64)
    u_big = 2.5 * torch.randn(3, 8, generator=g_rng, dtype=torch.float64)
    u = torch.cat([u_small, u_big], dim=0).detach().requires_grad_(True)
    cotangent = torch.randn(6, 8, generator=g_rng, dtype=torch.float64)

    phi = _feature_clip(u, mode)
    (autograd_vjp,) = torch.autograd.grad(phi, u, grad_outputs=cotangent)
    analytic_vjp = _feature_clip_vjp(u.detach(), phi.detach(), cotangent, mode)
    assert torch.allclose(analytic_vjp, autograd_vjp, atol=1e-11, rtol=1e-11)


def test_safe_chunk_decays_handles_zero_reset_and_tiny_alpha() -> None:
    alpha = torch.tensor([[0.9, 0.0, 0.8, 0.5, 1e-12, 0.7]], dtype=torch.float64, requires_grad=True)
    gamma, ratio, g_end = _safe_chunk_decays(alpha)
    assert torch.isfinite(gamma).all()
    assert torch.isfinite(ratio).all()
    assert torch.isfinite(g_end).all()
    # Exact reset at index 1
    assert gamma[0, 1].item() == 0.0
    assert gamma[0, 2].item() == 0.0
    assert ratio[0, 2, 0].item() == 0.0
    assert ratio[0, 2, 1].item() == pytest.approx(0.8, abs=1e-12)
    assert g_end[0, 0].item() == 0.0
    assert g_end[0, 5].item() == pytest.approx(1.0, abs=1e-12)
    # Finite backward even with exact zero entry
    (gamma.sum() + ratio.sum() + g_end.sum()).backward()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all()


def test_chunk_gla_and_delta_rule_match_sequential_with_nondivisible_T_and_zero_eta() -> None:
    g = torch.Generator().manual_seed(13)
    B, T, D, Dv = 2, 37, 12, 10  # 37 not divisible by chunk_size=16
    k = F.normalize(torch.randn(B, T, D, generator=g, dtype=torch.float64), dim=-1)
    q = F.normalize(torch.randn(B, T, D, generator=g, dtype=torch.float64), dim=-1)
    v = torch.randn(B, T, Dv, generator=g, dtype=torch.float64)
    alpha = torch.rand(B, T, generator=g, dtype=torch.float64) * 0.6 + 0.35
    alpha[:, 17] = 0.0  # hard session reset mid-chunk
    eta = torch.rand(B, T, generator=g, dtype=torch.float64) * 0.4 + 0.05
    eta[:, 5] = 0.0  # exact zero eta (pad/skip)
    eta[:, 16] = 0.0  # chunk boundary zero eta
    W0 = 0.2 * torch.randn(Dv, D, generator=g, dtype=torch.float64)

    # GLA shifted (queried with k) + unshifted (queried with q) parity
    o_sh, o_un, st_gla = _chunk_gla_scan(k, v, k, alpha, chunk_size=16, shifted=True, return_unshifted_queries=q, return_state=True)
    S = torch.zeros(B, Dv, D, dtype=torch.float64)
    ref_sh, ref_un = [], []
    for t in range(T):
        S_bar = alpha[:, t].view(B, 1, 1) * S
        ref_sh.append(torch.einsum("bvd,bd->bv", S_bar, k[:, t]))
        S = S_bar + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
        ref_un.append(torch.einsum("bvd,bd->bv", S, q[:, t]))
    assert torch.allclose(o_sh, torch.stack(ref_sh, dim=1), atol=1e-11)
    assert torch.allclose(o_un, torch.stack(ref_un, dim=1), atol=1e-11)
    assert torch.allclose(st_gla, S, atol=1e-11)

    # DeltaRule + DeltaRuleGrad parity (exact g = e / eta even when eta == 0!)
    ro = _chunk_delta_rule_readout(k, v, alpha, eta, W0, chunk_size=16, phi_q=q, compute_grad=True, return_state=True)
    S_dr = torch.zeros(B, D, Dv, dtype=torch.float64)
    ref_g, ref_o = [], []
    for t in range(T):
        S_bar = alpha[:, t].view(B, 1, 1) * S_dr
        r_t = v[:, t] - torch.einsum("bdv,bd->bv", S_bar, k[:, t])
        u_t = eta[:, t].unsqueeze(-1) * r_t
        g_t = -torch.einsum("bdv,bv->bd", S_bar + W0.t().unsqueeze(0), r_t)
        S_dr = S_bar + k[:, t].unsqueeze(-1) * u_t.unsqueeze(-2)
        o_t = torch.einsum("bdv,bd->bv", S_dr, q[:, t])
        ref_g.append(g_t)
        ref_o.append(o_t)
    assert torch.isfinite(ro["g"]).all()
    assert torch.allclose(ro["g"], torch.stack(ref_g, dim=1), atol=1e-11)
    assert torch.allclose(ro["o_fast"], torch.stack(ref_o, dim=1), atol=1e-11)
    assert torch.allclose(ro["state"], S_dr.transpose(-1, -2), atol=1e-11)


@pytest.mark.parametrize("hidden_delta_rule", [False, True])
@pytest.mark.parametrize("centered", [False, True])
def test_geometric_convergence_to_sequential_exact(hidden_delta_rule: bool, centered: bool) -> None:
    """Verify ||forward_parattt(k) - forward_sequential_exact()||_inf decays geometrically to < 1e-4."""
    torch.manual_seed(123)
    d = 16
    core = ParaTTTMemoryCore(
        d_in=d,
        d_hidden=d,
        d_out=d,
        n_layers=2,
        n_heads=2,
        activation="silu",
        proj_mode="soft",
        chunk_size=16,
        centered=centered,
        hidden_delta_rule=hidden_delta_rule,
        damping=0.8,
        use_fast_gain=True,
    ).double()
    with torch.no_grad():
        core.w0_list[0].normal_(0.0, 0.2)
        core.w0_list[1].normal_(0.0, 0.25)
        core.log_gain.fill_(0.0)

    k, v, q, alpha, eta = _make_contraction_inputs(
        batch=2, heads=2, seq_len=48, d=d, alpha_val=0.72, eta_val=0.14, dtype=torch.float64, seed=99
    )
    o_ref, st_ref = core.forward_sequential_exact(k, v, q, alpha, eta)

    ks = [1, 2, 3, 5, 8]
    diffs = []
    for it in ks:
        o_par, _ = core.forward_parattt(k, v, q, alpha, eta, n_iters=it, damping=0.8)
        diff = float((o_par - o_ref).abs().max().item())
        diffs.append(diff)

    print(f"\n[conv hdr={hidden_delta_rule} centered={centered}] " + ", ".join(f"k={kk}:{dd:.2e}" for kk, dd in zip(ks, diffs)))
    # Strict monotonic geometric decay across k=1..8 and final tolerance < 1e-4
    for i in range(len(diffs) - 1):
        assert diffs[i + 1] < diffs[i], f"Expected monotonic decay, got {diffs}"
    assert diffs[-1] < 1e-4, f"Expected k=8 max_diff < 1e-4, got {diffs[-1]:.3e}"
    # Verify final state handoff matches sequential exact
    _, st_par = core.forward_parattt(k, v, q, alpha, eta, n_iters=12, damping=0.8, return_state=True)
    assert st_par is not None
    for s_p, s_r in zip(st_par, st_ref):
        assert float((s_p - s_r).abs().max().item()) < 1e-5


def test_proposition1_undamped_finite_step_exactness_and_3layer() -> None:
    """Verify Proposition 1: lambda=1.0, n_iters>=T matches sequential exact with zero contraction needed."""
    torch.manual_seed(55)
    T, d = 10, 8
    core = ParaTTTMemoryCore(
        d_in=d,
        d_hidden=d,
        d_out=d,
        n_layers=3,  # verify L > 2 transposed backward scan as well!
        n_heads=None,
        activation="gelu",
        proj_mode="hard",
        chunk_size=4,
        centered=True,
        hidden_delta_rule=False,
        damping=1.0,
    ).double()
    with torch.no_grad():
        for w in core.w0_list:
            w.normal_(0.0, 0.4)

    g = torch.Generator().manual_seed(55)
    k = torch.randn(2, T, d, generator=g, dtype=torch.float64) * 1.5
    q = torch.randn(2, T, d, generator=g, dtype=torch.float64) * 1.5
    v = torch.randn(2, T, d, generator=g, dtype=torch.float64) * 1.5
    alpha = torch.full((2, T), 0.98, dtype=torch.float64)
    eta = torch.full((2, T, 3), 0.35, dtype=torch.float64)

    o_ref, st_ref = core.forward_sequential_exact(k, v, q, alpha, eta)
    o_par, st_par = core.forward_parattt(k, v, q, alpha, eta, n_iters=T, damping=1.0, return_state=True)
    assert torch.allclose(o_par, o_ref, atol=1e-10, rtol=1e-10)
    assert st_par is not None
    for s_p, s_r in zip(st_par, st_ref):
        assert torch.allclose(s_p, s_r, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_parattt_taste_layer_end_to_end_autograd(dtype: torch.dtype) -> None:
    """Verify finite non-zero gradients through ParaTTTTasteLayer in fp32 and bf16."""
    torch.manual_seed(77)
    B, T, D = 2, 32, 64
    layer = ParaTTTTasteLayer(
        d_model=D,
        n_heads=4,
        n_memory_layers=2,
        n_iters=2,
        chunk_size=16,
        centered=True,
        hidden_delta_rule=True,
        use_short_conv=True,
        use_fast_gain=True,
        use_engagement_mod=True,
        use_dt_mod=True,
    ).to(dtype=dtype)
    # Paper Appendix D sets centered W0_out=0 at init (so hidden W0_0 receives 0 grad on step 0).
    # Initialize W0_out slightly nonzero to test post-step-1 gradient flow through all memory layers.
    with torch.no_grad():
        layer.memory.w0_list[1].normal_(0.0, 0.05)

    x = torch.randn(B, T, D, dtype=dtype, requires_grad=True)
    vm = torch.ones(B, T, dtype=torch.bool)
    vm[1, 24:] = False
    dt_prev = torch.rand(B, T, dtype=dtype) * 5.0
    comp = torch.rand(B, T, dtype=dtype) * 0.5 + 0.5
    plays = torch.randint(1, 10, (B, T)).to(dtype)
    skip = (torch.rand(B, T) < 0.15).to(dtype)

    out = layer(x, valid_mask=vm, dt_prev=dt_prev, completion=comp, plays=plays, skip_flag=skip)
    assert out.shape == (B, T, D)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    assert (out[1, 24:] == 0).all()

    loss = out[vm].float().pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.abs().sum().item()) > 0.0

    dead = 0
    total = 0
    for name, p in layer.named_parameters():
        total += 1
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        if float(p.grad.abs().sum().item()) == 0.0:
            dead += 1
    assert dead == 0, f"Unexpected zero-grad params ({dead}/{total})"


def test_parattt_taste_block_strict_causality_and_pad_mutant() -> None:
    """Perturbing token t+1 (or engagement/dt/pad) yields EXACT 0.0 diff on all outputs <= t."""
    torch.manual_seed(31)
    B, T, D = 2, 40, 64
    block = ParaTTTTasteBlock(d_model=D, n_heads=4, n_iters=2, chunk_size=16)
    with torch.no_grad():
        block.mixer.memory.w0_list[1].normal_(0.0, 0.05)
    block.eval()

    x = torch.randn(B, T, D)
    dt_prev = torch.rand(B, T) * 10.0
    comp = torch.rand(B, T)
    plays = torch.rand(B, T) * 5.0
    skip = (torch.rand(B, T) < 0.2).float()
    vm = torch.ones(B, T, dtype=torch.bool)
    vm[0, 30:] = False

    with torch.no_grad():
        y1 = block(x, valid_mask=vm, dt_prev=dt_prev, completion=comp, plays=plays, skip_flag=skip)

        # Mutate future tokens >= cut (including across chunk boundary)
        cut = 18
        x2 = x.clone()
        x2[:, cut:] = torch.randn_like(x2[:, cut:]) * 50.0
        dt2 = dt_prev.clone()
        dt2[:, cut:] = 9999.0
        comp2 = comp.clone()
        comp2[:, cut:] = 0.0
        plays2 = plays.clone()
        plays2[:, cut:] = 1000.0
        skip2 = skip.clone()
        skip2[:, cut:] = 1.0
        y2 = block(x2, valid_mask=vm, dt_prev=dt2, completion=comp2, plays=plays2, skip_flag=skip2)

        assert float((y1[:, :cut] - y2[:, :cut]).abs().max().item()) == 0.0

        # Adversarial pad-garbage mutant: put 1e6 garbage in masked pad positions
        x_pad = x.clone()
        x_pad[0, 30:] = 1e6
        y_pad = block(x_pad, valid_mask=vm, dt_prev=dt_prev, completion=comp, plays=plays, skip_flag=skip)
        assert torch.isfinite(y_pad).all()
        assert float((y1[0, :30] - y_pad[0, :30]).abs().max().item()) == 0.0
        assert float(y_pad[0, 30:].abs().max().item()) == 0.0


def test_parattt_taste_adapter_causality_trailing_pad_and_synthetic_signal() -> None:
    """Verify strict prefix-only causality, trailing-pad skip safety, and positive synthetic lift."""
    torch.manual_seed(11)
    D, T_cut, T_full, M = 32, 24, 36, 40
    cfg = ParaTTTAdapterConfig(
        d_in=D,
        d_hidden=D,
        n_iters=3,
        chunk_size=16,
        alpha_base=0.95,
        eta_hidden=0.12,
        eta_readout=0.30,
        residual_blend=0.6,
        prior_strength=4.0,
    )
    adapter = ParaTTTTasteAdapter(cfg)

    # Full sequence with trailing padding at [T_cut:T_full]
    prefix = F.normalize(torch.randn(T_full, D), dim=-1)
    cands = F.normalize(torch.randn(M, D), dim=-1)
    vm = torch.zeros(T_full, dtype=torch.bool)
    vm[:T_cut] = True
    skip_v = torch.zeros(T_full, dtype=torch.bool)
    skip_v[3] = True
    skip_v[T_cut - 1] = True  # MUST be cleared by adapter!
    skip_v[T_cut:] = True

    s_clean, prof_clean = adapter.score_candidates(prefix, cands, valid_mask=vm, skip_v=skip_v, return_profile=True)
    assert not bool(prof_clean["skip_v_safe"][0, T_cut - 1].item())
    assert int(prof_clean["last_valid"][0].item()) == T_cut - 1

    # Perturb suffix >= T_cut with garbage -> exact 0.0 diff!
    prefix_mut = prefix.clone()
    prefix_mut[T_cut:] = 1e5
    skip_mut = skip_v.clone()
    skip_mut[T_cut - 1] = False
    skip_mut[T_cut:] = False
    s_mut = adapter.score_candidates(prefix_mut, cands, valid_mask=vm, skip_v=skip_mut)
    assert torch.isfinite(s_mut).all()
    assert float((s_clean - s_mut).abs().max().item()) == 0.0

    # Synthetic cyclic-shift transition test: user listens along a deterministic orthogonal rotation R
    # where x_{t+1} = R x_t; adapter should beat raw centroid baseline on predicting next track!
    g = torch.Generator().manual_seed(2026)
    Q_mat, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    seq = [F.normalize(torch.randn(D, generator=g), dim=-1)]
    for _ in range(40):
        nxt = Q_mat @ seq[-1] + 0.08 * torch.randn(D, generator=g)
        seq.append(F.normalize(nxt, dim=-1))
    seq_t = torch.stack(seq, dim=0)
    hist = seq_t[:40]
    true_next = seq_t[40]
    cand_bank = torch.cat([true_next.unsqueeze(0), F.normalize(torch.randn(49, D, generator=g), dim=-1)], dim=0)
    scores_ada = adapter.score_candidates(hist, cand_bank)
    centroid = F.normalize(hist.mean(dim=0, keepdim=True), dim=-1)
    scores_base = (centroid @ cand_bank.t()).squeeze(0)
    rank_ada = int((scores_ada > scores_ada[0]).sum().item()) + 1
    rank_base = int((scores_base > scores_base[0]).sum().item()) + 1
    assert rank_ada <= rank_base
    assert scores_ada[0].item() > scores_base[0].item()


def test_parattt_prefill_to_decode_handoff() -> None:
    """Prefill with ParaTTT + streaming O(1) step_decode matches full sequential exact."""
    torch.manual_seed(9)
    d = 12
    core = ParaTTTMemoryCore(
        d_in=d, d_hidden=d, d_out=d, n_layers=2, n_heads=1, proj_mode="soft", chunk_size=16, centered=True, hidden_delta_rule=True
    ).double()
    with torch.no_grad():
        core.w0_list[0].normal_(0.0, 0.2)
        core.w0_list[1].normal_(0.0, 0.2)

    k, v, q, alpha, eta = _make_contraction_inputs(batch=1, heads=1, seq_len=35, d=d, alpha_val=0.72, eta_val=0.14, seed=21)
    t_pre = 27
    o_full, _ = core.forward_sequential_exact(k, v, q, alpha, eta)
    _, state = core.forward_parattt(
        k[..., :t_pre, :], v[..., :t_pre, :], q[..., :t_pre, :], alpha[..., :t_pre], eta[..., :t_pre, :],
        n_iters=12, damping=0.8, return_state=True,
    )
    assert state is not None
    dec_outs = []
    for t in range(t_pre, 35):
        o_t, state, _ = core.step_decode(k[..., t, :], v[..., t, :], q[..., t, :], alpha[..., t], eta[..., t, :], state)
        dec_outs.append(o_t)
    o_dec = torch.stack(dec_outs, dim=-2)
    max_diff = float((o_dec - o_full[..., t_pre:, :]).abs().max().item())
    assert max_diff < 1e-4, f"Prefill->decode mismatch: {max_diff:.3e}"


def test_cpu_speedup_parattt_vs_sequential() -> None:
    """Benchmark vectorized CPU wall-clock of forward_parattt(n_iters=2) vs forward_sequential_exact."""
    torch.manual_seed(0)
    B, H, D = 2, 4, 32
    core = ParaTTTMemoryCore(
        d_in=D, d_hidden=D, d_out=D, n_layers=2, n_heads=H, chunk_size=64, centered=True, hidden_delta_rule=True
    )
    core.eval()

    with torch.no_grad():
        for T in (256, 512):
            k = F.normalize(torch.randn(B, H, T, D), dim=-1)
            q = F.normalize(torch.randn(B, H, T, D), dim=-1)
            v = torch.randn(B, H, T, D) * 0.5
            alpha = torch.full((B, H, T), 0.92)
            eta = torch.full((B, H, T, 2), 0.15)

            # Warmup
            _ = core.forward_parattt(k, v, q, alpha, eta, n_iters=2)
            _ = core.forward_sequential_exact(k, v, q, alpha, eta)

            t_par_runs = []
            t_seq_runs = []
            for _ in range(3):
                t0 = time.perf_counter()
                o_par, _ = core.forward_parattt(k, v, q, alpha, eta, n_iters=2)
                t_par_runs.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            o_seq, _ = core.forward_sequential_exact(k, v, q, alpha, eta)
            t_seq_runs.append((time.perf_counter() - t1) * 1000.0)
            t_par = sorted(t_par_runs)[1]
            t_seq = t_seq_runs[0]

            assert torch.isfinite(o_par).all() and torch.isfinite(o_seq).all()
            speedup = t_seq / max(t_par, 1e-6)
            print(f"\n[speedup T={T} B={B} H={H} D={D}] parattt(n=2)={t_par:.2f}ms seq_exact={t_seq:.2f}ms speedup={speedup:.2f}x")
            assert t_par < t_seq, f"Expected ParaTTT faster than Python sequential loop at T={T}"


@pytest.mark.parametrize("norm_scale_sqrt_d", [False, True])
def test_b1_dhead64_contraction_fwd_and_bwd_convergence(norm_scale_sqrt_d: bool) -> None:
    """b1 regression: ParaTTTTasteLayer contracts cleanly at D=256, H=4, d_head=64, T=64 (fwd + bwd)."""
    torch.manual_seed(303)
    B, T, D, H = 2, 64, 256, 4
    layer = ParaTTTTasteLayer(
        d_model=D,
        n_heads=H,
        n_memory_layers=2,
        n_iters=2,
        chunk_size=32,
        centered=True,
        hidden_delta_rule=True,
        proj_mode="soft",
        norm_scale_sqrt_d=norm_scale_sqrt_d,
    )
    if not norm_scale_sqrt_d:
        assert layer.norm_scale_sqrt_d is False
    with torch.no_grad():
        layer.memory.w0_list[0].normal_(0.0, 0.1)
        layer.memory.w0_list[1].normal_(0.0, 0.1)
        # Slightly raise eta & tighten decay to test realistic non-trivial contraction at d_head=64
        layer.eta_proj.bias.fill_(-1.2)
        layer.dt_bias.fill_(-0.5)

    x_base = torch.randn(B, T, D)
    target = torch.randn(B, T, D)

    def _run(n_iters: int | None, use_seq: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        layer.zero_grad(set_to_none=True)
        x_in = x_base.clone().detach().requires_grad_(True)
        out = layer(x_in, n_iters=n_iters, use_sequential=use_seq)
        loss = F.mse_loss(out, target)
        loss.backward()
        grads = {"x": x_in.grad.detach().clone()}
        for name, p in layer.named_parameters():
            if p.grad is not None:
                grads[name] = p.grad.detach().clone()
        return out.detach(), grads

    out_seq, g_seq = _run(None, True)
    out_n2, g_n2 = _run(2, False)
    out_n8, g_n8 = _run(8, False)

    assert torch.isfinite(out_n2).all() and torch.isfinite(out_n8).all()
    fwd_n2 = float((out_n2 - out_seq).abs().max().item())
    fwd_n8 = float((out_n8 - out_seq).abs().max().item())
    gx_n2 = float((g_n2["x"] - g_seq["x"]).abs().max().item())
    gx_n8 = float((g_n8["x"] - g_seq["x"]).abs().max().item())
    gw0_n2 = float((g_n2["memory.w0_list.0"] - g_seq["memory.w0_list.0"]).abs().max().item())
    gw0_n8 = float((g_n8["memory.w0_list.0"] - g_seq["memory.w0_list.0"]).abs().max().item())

    print(
        f"\n[b1 sqrt_d={norm_scale_sqrt_d}] fwd n2={fwd_n2:.3e} n8={fwd_n8:.3e} | "
        f"dx n2={gx_n2:.3e} n8={gx_n8:.3e} | dw0 n2={gw0_n2:.3e} n8={gw0_n8:.3e}"
    )
    assert fwd_n8 < fwd_n2 and fwd_n8 < 1e-4
    assert gx_n8 < gx_n2 and gx_n8 < 1e-4
    assert gw0_n8 < gw0_n2 and gw0_n8 < 1e-4


def test_b2_bf16_autocast_keeps_memory_core_fp32_accurate() -> None:
    """b2 regression: CPU bf16 autocast cannot silently downcast ParaTTTMemoryCore internal matmuls."""
    torch.manual_seed(404)
    B, T, D, H = 2, 64, 256, 4
    d_head = D // H

    core = ParaTTTMemoryCore(
        d_in=d_head,
        d_hidden=d_head,
        d_out=d_head,
        n_layers=2,
        n_heads=H,
        chunk_size=32,
        centered=True,
        hidden_delta_rule=True,
        proj_mode="soft",
    )
    with torch.no_grad():
        core.w0_list[0].normal_(0.0, 0.15)
        core.w0_list[1].normal_(0.0, 0.15)

    k = F.normalize(torch.randn(B, H, T, d_head), dim=-1)
    q = F.normalize(torch.randn(B, H, T, d_head), dim=-1)
    v = 0.5 * F.normalize(torch.randn(B, H, T, d_head), dim=-1)
    alpha = torch.full((B, H, T), 0.85)
    eta = torch.full((B, H, T, 2), 0.15)

    out_fp32, _ = core.forward_parattt(k, v, q, alpha, eta, n_iters=3)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac, _ = core.forward_parattt(k, v, q, alpha, eta, n_iters=3)
    assert out_ac.dtype == torch.float32
    assert torch.isfinite(out_ac).all()
    core_diff = float((out_ac - out_fp32).abs().max().item())
    assert core_diff < 1e-6, f"MemoryCore autocast drift too large: {core_diff:.3e}"

    # Full ParaTTTTasteLayer under CPU bf16 autocast stays finite and tightly accurate
    layer = ParaTTTTasteLayer(d_model=D, n_heads=H, n_iters=2, chunk_size=32, centered=True, hidden_delta_rule=True)
    with torch.no_grad():
        layer.memory.w0_list[0].normal_(0.0, 0.1)
        layer.memory.w0_list[1].normal_(0.0, 0.1)
    x = torch.randn(B, T, D, requires_grad=True)
    dt_prev = torch.rand(B, T) * 5.0
    comp = torch.rand(B, T) * 0.5 + 0.5
    plays = torch.randint(1, 10, (B, T)).float()
    skip = (torch.rand(B, T) < 0.2).float()
    out_l_fp32 = layer(x, dt_prev=dt_prev, completion=comp, plays=plays, skip_flag=skip)
    x_ac = x.detach().clone().requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_l_ac = layer(x_ac, dt_prev=dt_prev, completion=comp, plays=plays, skip_flag=skip)
        loss_ac = out_l_ac.float().pow(2).mean()
    loss_ac.backward()

    assert torch.isfinite(out_l_ac).all()
    assert x_ac.grad is not None and torch.isfinite(x_ac.grad).all()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad under bf16 autocast: {name}"
    layer_diff = float((out_l_ac.float() - out_l_fp32.float()).abs().max().item())
    assert layer_diff < 5e-2, f"Layer bf16 autocast drift too large: {layer_diff:.3e}"
    print(f"\n[b2 autocast] core_diff={core_diff:.3e} layer_diff={layer_diff:.3e}")


def test_b3_nan_in_masked_pad_slots_exact_zero_poisoning() -> None:
    """b3 regression: NaN in masked pad slots (x, dt_prev, engagement) gives exact parity and zero NaN grads."""
    torch.manual_seed(505)
    B, T, D, H = 2, 32, 64, 4
    vm = torch.ones(B, T, dtype=torch.bool)
    vm[0, 22:] = False
    vm[1, 18:] = False

    def _run_case(module: torch.nn.Module, fill_val: float) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        module.zero_grad(set_to_none=True)
        x = torch.randn(B, T, D)
        dt_prev = torch.rand(B, T) * 5.0
        comp = torch.rand(B, T) * 0.5 + 0.5
        plays = torch.randint(1, 10, (B, T)).float()
        skip = (torch.rand(B, T) < 0.2).float()

        x[~vm] = fill_val
        dt_prev[~vm] = fill_val
        comp[~vm] = fill_val
        plays[~vm] = fill_val
        skip[~vm] = fill_val

        x.requires_grad_(True)
        out = module(x, valid_mask=vm, dt_prev=dt_prev, completion=comp, plays=plays, skip_flag=skip)
        loss = out[vm].pow(2).mean()
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
        return out.detach(), x.grad.detach().clone(), grads

    for cls, kwargs in (
        (ParaTTTTasteLayer, dict(d_model=D, n_heads=H, n_iters=2, chunk_size=16)),
        (ParaTTTTasteBlock, dict(d_model=D, n_heads=H, n_iters=2, chunk_size=16)),
    ):
        torch.manual_seed(606)
        mod = cls(**kwargs)
        if hasattr(mod, "memory"):
            with torch.no_grad():
                mod.memory.w0_list[1].normal_(0.0, 0.05)
        else:
            with torch.no_grad():
                mod.mixer.memory.w0_list[1].normal_(0.0, 0.05)

        torch.manual_seed(707)
        out_zero, gx_zero, g_zero = _run_case(mod, 0.0)
        torch.manual_seed(707)
        out_nan, gx_nan, g_nan = _run_case(mod, float("nan"))

        assert torch.isfinite(out_nan).all(), f"{cls.__name__} output poisoned by masked NaN!"
        assert torch.equal(out_nan, out_zero), f"{cls.__name__} output differs from zero-padded input!"
        assert torch.isfinite(gx_nan).all(), f"{cls.__name__} dx poisoned by masked NaN!"
        assert torch.equal(gx_nan[vm], gx_zero[vm]), f"{cls.__name__} valid dx differs!"
        assert float(gx_nan[~vm].abs().max().item()) == 0.0
        for name in g_zero:
            assert name in g_nan, f"Missing grad for {name}"
            assert torch.isfinite(g_nan[name]).all(), f"{cls.__name__} grad {name} poisoned by masked NaN!"
            assert torch.equal(g_nan[name], g_zero[name]), f"{cls.__name__} grad {name} differs from zero-pad!"
