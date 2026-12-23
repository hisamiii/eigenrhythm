"""CPU-only verification tests for ParaTTT hybrid + Final-Block Width Branching in UserTasteTransformer.

Covers:
  - Strict zero-leakage causality (encode_history_causal & encode_user_state) for
    parattt_hybrid=True, final_block_branch=True, and both combined.
  - Strictly causal engagement contract (causal_completion_v2 / prev_is_skip_proxy /
    delta_prev_sec — NEVER unshifted is_skip_proxy or completion_v2 at position t).
  - NaN in masked pad slots -> exact parity with zero-padded inputs + zero NaN in grads.
  - CPU bfloat16 autocast forward + backward finite grads.
  - 0%-CF aspect gate invariance (exact 0.0) with wave0_aspect6 + new options.
  - Warm-start load from a standard wave0_aspect6 state_dict + full backward grad flow
    to every ParaTTTTasteBlock and branch-gate parameter.
  - Fail-closed warm-start mutant checks (shape mismatch, NaN tensor).
  - Default-off parity & CLI flag defaults in trainer scripts.
  - JSON config round-trip for tuple/list parattt_layer_indices.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteTransformerBlock,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.parattt import ParaTTTTasteBlock

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _make_cfg(
    *,
    use_parattt_hybrid: bool = False,
    parattt_layer_indices: tuple[int, ...] = (1, 3),
    use_final_block_branch: bool = False,
    final_branch_n: int = 2,
    wave0: bool = True,
    n_layers: int = 4,
    parattt_chunk_size: int = 4,
    parattt_n_iters: int = 2,
    dropout: float = 0.0,
) -> TasteXfmrConfig:
    common = dict(
        d_model=64,
        d_section=32,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        n_layers=n_layers,
        n_pos_cross_layers=1,
        n_neg_cross_layers=1,
        n_pos_queries=4,
        n_neg_queries=2,
        n_streams=5,
        temporal_k=3,
        compact_dim=16,
        trajectory_dim=6,
        dynamics_dim=16,
        n_stems_gate=4,
        global_acoustic_dim=24,
        acoustic_mrl_dim=16,
        clap2_l_dim=12,
        cf_dim=16,
        dropout=dropout,
        use_parattt_hybrid=use_parattt_hybrid,
        parattt_layer_indices=parattt_layer_indices,
        parattt_chunk_size=parattt_chunk_size,
        parattt_n_iters=parattt_n_iters,
        parattt_use_hdr=True,
        parattt_centered=True,
        use_final_block_branch=use_final_block_branch,
        final_branch_n=final_branch_n,
    )
    if wave0:
        return TasteXfmrConfig.wave0_aspect6(preset="tiny", **common)
    return TasteXfmrConfig(**common)


def _make_audio(
    lead: tuple[int, ...],
    cfg: TasteXfmrConfig,
    seed: int = 0,
    *,
    zero_cf: bool = False,
) -> TrackAudioFeatures:
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = cfg.temporal_k
    stream = torch.randn(*lead, cfg.n_streams, k, cfg.compact_dim, generator=g)
    traj = torch.randn(*lead, cfg.trajectory_dim, generator=g)
    dyn = torch.randn(*lead, cfg.dynamics_dim, generator=g)
    stem = (torch.rand(*lead, k, cfg.n_stems_gate, generator=g) > 0.3).float()
    glob = (
        F.normalize(torch.randn(*lead, cfg.global_acoustic_dim, generator=g), dim=-1)
        if cfg.global_acoustic_dim > 0
        else None
    )
    mrl = (
        F.normalize(torch.randn(*lead, cfg.acoustic_mrl_dim, generator=g), dim=-1)
        if cfg.acoustic_mrl_dim > 0
        else None
    )
    c2l = (
        F.normalize(torch.randn(*lead, cfg.clap2_l_dim, generator=g), dim=-1)
        if cfg.clap2_l_dim > 0
        else None
    )
    if cfg.cf_dim > 0:
        if zero_cf:
            cf = torch.zeros(*lead, cfg.cf_dim)
        else:
            cf = F.normalize(torch.randn(*lead, cfg.cf_dim, generator=g), dim=-1)
    else:
        cf = None
    return TrackAudioFeatures(
        stream_compact=stream,
        trajectory=traj,
        dynamics_16=dyn,
        stem_active=stem,
        global_acoustic=glob,
        acoustic_mrl_emb=mrl,
        clap2_l_emb=c2l,
        cf_emb=cf,
    )


def _make_engagement(
    B: int,
    T: int,
    seed: int = 1,
    *,
    include_causal_comp_v2: bool = True,
) -> ImplicitEngagement:
    g = torch.Generator(device="cpu").manual_seed(seed)
    comp = torch.rand(B, T, generator=g).clamp(0.05, 1.0)
    causal_comp = torch.rand(B, T, generator=g).clamp(0.05, 1.0)
    plays = torch.randint(1, 6, (B, T), generator=g).float()
    rec = torch.rand(B, T, generator=g) * 86400.0
    dt = torch.rand(B, T, generator=g) * 3600.0 + 10.0
    sb = (torch.rand(B, T, generator=g) > 0.7).float()
    sb[:, 0] = 1.0
    rel_age = torch.cumsum(dt / 86400.0, dim=-1)
    prev_skip = (torch.rand(B, T, generator=g) > 0.6).float()
    prev_skip[:, 0] = 0.0
    is_skip = (torch.rand(B, T, generator=g) > 0.5).float()
    return ImplicitEngagement(
        completion_ratio=comp,
        play_count=plays,
        recency_sec=rec,
        delta_prev_sec=dt,
        session_boundary=sb,
        rel_age_days=rel_age,
        prev_is_skip_proxy=prev_skip,
        is_skip_proxy=is_skip,
        causal_completion_v2=causal_comp if include_causal_comp_v2 else None,
    )


def _clone_audio(a: TrackAudioFeatures) -> TrackAudioFeatures:
    return TrackAudioFeatures(
        stream_compact=a.stream_compact.clone(),
        trajectory=a.trajectory.clone(),
        dynamics_16=a.dynamics_16.clone(),
        stem_active=a.stem_active.clone(),
        global_acoustic=a.global_acoustic.clone() if a.global_acoustic is not None else None,
        acoustic_mrl_emb=a.acoustic_mrl_emb.clone() if a.acoustic_mrl_emb is not None else None,
        clap2_l_emb=a.clap2_l_emb.clone() if a.clap2_l_emb is not None else None,
        cf_emb=a.cf_emb.clone() if a.cf_emb is not None else None,
    )


def _clone_eng(e: ImplicitEngagement) -> ImplicitEngagement:
    return ImplicitEngagement(
        completion_ratio=e.completion_ratio.clone(),
        play_count=e.play_count.clone(),
        recency_sec=e.recency_sec.clone(),
        delta_prev_sec=e.delta_prev_sec.clone(),
        session_boundary=e.session_boundary.clone(),
        rel_age_days=e.rel_age_days.clone() if e.rel_age_days is not None else None,
        prev_is_skip_proxy=e.prev_is_skip_proxy.clone() if e.prev_is_skip_proxy is not None else None,
        is_skip_proxy=e.is_skip_proxy.clone() if e.is_skip_proxy is not None else None,
        causal_completion_v2=(
            e.causal_completion_v2.clone() if e.causal_completion_v2 is not None else None
        ),
    )


@pytest.mark.parametrize(
    "use_parattt,use_branch",
    [(True, False), (False, True), (True, True)],
)
def test_strict_zero_leakage_causality(use_parattt: bool, use_branch: bool) -> None:
    torch.manual_seed(7)
    cfg = _make_cfg(
        use_parattt_hybrid=use_parattt,
        parattt_layer_indices=(1, 3),
        use_final_block_branch=use_branch,
        final_branch_n=2,
        n_layers=4,
    )
    model = UserTasteTransformer(cfg).eval()
    model.assert_no_item_id_tables()

    if use_parattt:
        assert isinstance(model.history_blocks[0], TasteTransformerBlock)
        assert isinstance(model.history_blocks[1], ParaTTTTasteBlock)
        assert isinstance(model.history_blocks[2], TasteTransformerBlock)
        assert isinstance(model.history_blocks[3], ParaTTTTasteBlock)
    else:
        assert all(isinstance(b, TasteTransformerBlock) for b in model.history_blocks)

    B, T = 2, 16
    cutoff = 8  # Perturb indices >= cutoff (i.e. t+1..T-1 for t = cutoff-1)
    audio1 = _make_audio((B, T), cfg, seed=11)
    audio2 = _clone_audio(audio1)
    audio2.stream_compact[:, cutoff:] = torch.randn_like(audio2.stream_compact[:, cutoff:]) * 5.0
    audio2.trajectory[:, cutoff:] = torch.randn_like(audio2.trajectory[:, cutoff:]) * 5.0
    audio2.dynamics_16[:, cutoff:] = torch.randn_like(audio2.dynamics_16[:, cutoff:]) * 5.0
    audio2.global_acoustic[:, cutoff:] = F.normalize(torch.randn_like(audio2.global_acoustic[:, cutoff:]), dim=-1)
    audio2.cf_emb[:, cutoff:] = F.normalize(torch.randn_like(audio2.cf_emb[:, cutoff:]), dim=-1)

    eng1 = _make_engagement(B, T, seed=13)
    eng2 = _clone_eng(eng1)
    eng2.completion_ratio[:, cutoff:] = 0.01
    eng2.causal_completion_v2[:, cutoff:] = 0.99
    eng2.play_count[:, cutoff:] = 42.0
    eng2.recency_sec[:, cutoff:] = 999999.0
    eng2.delta_prev_sec[:, cutoff:] = 77777.0
    eng2.session_boundary[:, cutoff:] = 1.0 - eng2.session_boundary[:, cutoff:]
    eng2.rel_age_days[:, cutoff:] = 500.0
    eng2.prev_is_skip_proxy[:, cutoff:] = 1.0 - eng2.prev_is_skip_proxy[:, cutoff:]
    eng2.is_skip_proxy[:, cutoff:] = 1.0 - eng2.is_skip_proxy[:, cutoff:]

    hist_mask = torch.ones(B, T, dtype=torch.bool)
    hist_mask[1, 13:] = False

    with torch.no_grad():
        enc1 = model.encode_history_causal(audio1, eng1, hist_mask)
        enc2 = model.encode_history_causal(audio2, eng2, hist_mask)
        diff_hist = (enc1["hist_ctx"][:, :cutoff] - enc2["hist_ctx"][:, :cutoff]).abs().max().item()
        assert diff_hist == 0.0, f"encode_history_causal leaked future into 0..{cutoff-1}: {diff_hist}"

        # encode_user_state with prefix_len=cutoff must be invariant to perturbations at >= cutoff
        st1 = model.encode_user_state(audio1, eng1, hist_mask, prefix_len=cutoff)
        st2 = model.encode_user_state(audio2, eng2, hist_mask, prefix_len=cutoff)
        for k in ("hist_ctx", "user_pos_queries", "user_neg_queries", "user_aspect_queries"):
            diff_st = (st1[k] - st2[k]).abs().max().item()
            assert diff_st == 0.0, f"encode_user_state[{k}] leaked future >= {cutoff}: {diff_st}"

        # Even if unshifted is_skip_proxy is flipped at ALL positions on ParaTTT engagement gate,
        # ParaTTT never reads is_skip_proxy so hist_ctx must change by exact 0.0.
        eng_flip_skip = _clone_eng(eng1)
        eng_flip_skip.is_skip_proxy = 1.0 - eng1.is_skip_proxy
        enc_flip = model.encode_history_causal(audio1, eng_flip_skip, hist_mask)
        diff_skip = (enc1["hist_ctx"] - enc_flip["hist_ctx"]).abs().max().item()
        assert diff_skip == 0.0, f"hist_ctx leaked unshifted is_skip_proxy: {diff_skip}"


def test_heard_mask_skip_override_reads_shifted_prev_field_only() -> None:
    """Mutant tests for the skip-proxy causality fix in `encode_history_causal`.

    The heard_mask skip override must read ONLY `prev_is_skip_proxy` (shifted:
    prev[t] == is[t-1], the gap ts[t] - ts[t-1] observed at t). The unshifted
    `is_skip_proxy[t]` encodes ts[t+1] - ts[t] (next-event timing) and must never
    influence hist_ctx. Controls: (1) shifted field still fires the override
    (not dead code), (2) unshifted field cannot fire it, (3) no backward leak
    (off-by-one check), (4) NaN in the shifted field fails safe (no override).
    """
    torch.manual_seed(31)
    cfg = _make_cfg(n_layers=2)
    assert cfg.causal_heard_section_mask
    model = UserTasteTransformer(cfg).eval()

    B, T = 2, 12
    s = 5  # probe position (not last valid, so old-code masks would not hide it)
    audio = _make_audio((B, T), cfg, seed=33)
    eng = _make_engagement(B, T, seed=35)
    # Deterministic proxy-tier branch with an observable override: low completion
    # at s shrinks heard sections from K to 1 when the override fires.
    eng.completion_ratio = torch.full((B, T), 0.9)
    eng.completion_ratio[:, s] = 0.05
    eng.causal_completion_v2 = None
    eng.completion_is_proxy = True
    hist_mask = torch.ones(B, T, dtype=torch.bool)

    base = _clone_eng(eng)
    base.prev_is_skip_proxy = torch.zeros(B, T)
    base.is_skip_proxy = torch.zeros(B, T)

    eng_prev = _clone_eng(base)
    eng_prev.prev_is_skip_proxy[:, s] = 1.0  # shifted field fires override
    eng_is = _clone_eng(base)
    eng_is.is_skip_proxy[:, s] = 1.0  # unshifted field must NOT fire it
    eng_nan = _clone_eng(base)
    eng_nan.prev_is_skip_proxy[:, s] = float("nan")  # must fail safe (no override)

    with torch.no_grad():
        h_base = model.encode_history_causal(audio, base, hist_mask)["hist_ctx"]
        h_prev = model.encode_history_causal(audio, eng_prev, hist_mask)["hist_ctx"]
        h_is = model.encode_history_causal(audio, eng_is, hist_mask)["hist_ctx"]
        h_nan = model.encode_history_causal(audio, eng_nan, hist_mask)["hist_ctx"]

    d_is = (h_base - h_is).abs().max().item()
    assert d_is == 0.0, f"unshifted is_skip_proxy still drives heard_mask: {d_is}"
    d_nan = (h_base - h_nan).abs().max().item()
    assert d_nan == 0.0, f"NaN prev_is_skip_proxy must fail safe to no-override: {d_nan}"
    d_prev = (h_base - h_prev).abs().amax(dim=-1)  # (B, T)
    assert d_prev[:, s].max().item() > 0.0, "shifted prev_is_skip_proxy override is dead code"
    assert d_prev[:, :s].max().item() == 0.0, "prev override leaked backwards (off-by-one)"


def test_parattt_prefers_causal_completion_v2_over_unshifted_completion() -> None:
    """When causal_completion_v2 is supplied, flipping unshifted completion_ratio only changes
    upstream audio/engagement tokenizers if used; isolate ParaTTTTasteBlock directly."""
    torch.manual_seed(17)
    cfg = _make_cfg(use_parattt_hybrid=True, parattt_layer_indices=(0,), n_layers=2)
    model = UserTasteTransformer(cfg).eval()
    pblk = model.history_blocks[0]
    assert isinstance(pblk, ParaTTTTasteBlock)

    B, T = 2, 10
    hist_mask = torch.ones(B, T, dtype=torch.bool)
    audio = _make_audio((B, T), cfg, seed=19)
    eng = _make_engagement(B, T, seed=23, include_causal_comp_v2=True)

    # Set non-zero weights on eng_eta_proj so completion changes actually affect output
    with torch.no_grad():
        pblk.mixer.eng_eta_proj.weight.fill_(0.5)

    captured: list[torch.Tensor | None] = []
    orig_fwd = pblk.forward

    def _spy(x, valid_mask=None, **kwargs):
        captured.append(kwargs.get("completion"))
        captured.append(kwargs.get("skip_flag"))
        return orig_fwd(x, valid_mask=valid_mask, **kwargs)

    pblk.forward = _spy  # type: ignore[method-assign]
    with torch.no_grad():
        model.encode_history_causal(audio, eng, hist_mask)

    assert captured[0] is not None and captured[1] is not None
    assert torch.equal(captured[0], eng.causal_completion_v2)
    assert not torch.equal(captured[0], eng.completion_ratio)
    assert torch.equal(captured[1], eng.prev_is_skip_proxy)
    assert not torch.equal(captured[1], eng.is_skip_proxy)


@pytest.mark.parametrize(
    "use_parattt,use_branch",
    [(True, False), (False, True), (True, True)],
)
def test_nan_in_masked_pad_slots_exact_parity_and_clean_grads(
    use_parattt: bool, use_branch: bool
) -> None:
    torch.manual_seed(31)
    cfg = _make_cfg(
        use_parattt_hybrid=use_parattt,
        parattt_layer_indices=(1, 3),
        use_final_block_branch=use_branch,
        final_branch_n=2,
        n_layers=4,
    )
    model_zero = UserTasteTransformer(cfg).train()
    model_nan = copy.deepcopy(model_zero).train()

    B, T, C = 2, 12, 4
    hist_mask = torch.ones(B, T, dtype=torch.bool)
    hist_mask[0, 8:] = False
    hist_mask[1, 5:] = False

    audio_zero = _make_audio((B, T), cfg, seed=37)
    audio_nan = _clone_audio(audio_zero)
    eng_zero = _make_engagement(B, T, seed=41)
    eng_nan = _clone_eng(eng_zero)
    cand = _make_audio((B, C), cfg, seed=43)

    inv = ~hist_mask
    for t in (
        audio_zero.stream_compact,
        audio_zero.trajectory,
        audio_zero.dynamics_16,
        audio_zero.stem_active,
        audio_zero.global_acoustic,
        audio_zero.acoustic_mrl_emb,
        audio_zero.clap2_l_emb,
        audio_zero.cf_emb,
    ):
        assert t is not None
        t[inv] = 0.0
    for t in (
        audio_nan.stream_compact,
        audio_nan.trajectory,
        audio_nan.dynamics_16,
        audio_nan.stem_active,
        audio_nan.global_acoustic,
        audio_nan.acoustic_mrl_emb,
        audio_nan.clap2_l_emb,
        audio_nan.cf_emb,
    ):
        assert t is not None
        t[inv] = float("nan")

    for t in (
        eng_zero.completion_ratio,
        eng_zero.play_count,
        eng_zero.recency_sec,
        eng_zero.delta_prev_sec,
        eng_zero.session_boundary,
        eng_zero.rel_age_days,
        eng_zero.prev_is_skip_proxy,
        eng_zero.is_skip_proxy,
        eng_zero.causal_completion_v2,
    ):
        assert t is not None
        t[inv] = 0.0
    for t in (
        eng_nan.completion_ratio,
        eng_nan.play_count,
        eng_nan.recency_sec,
        eng_nan.delta_prev_sec,
        eng_nan.session_boundary,
        eng_nan.rel_age_days,
        eng_nan.prev_is_skip_proxy,
        eng_nan.is_skip_proxy,
        eng_nan.causal_completion_v2,
    ):
        assert t is not None
        t[inv] = float("nan")

    out_z = model_zero(audio_zero, eng_zero, hist_mask, cand)
    out_n = model_nan(audio_nan, eng_nan, hist_mask, cand)

    assert torch.isfinite(out_n["logits"]).all()
    assert torch.isfinite(out_n["hist_ctx"]).all()
    assert torch.allclose(out_z["hist_ctx"], out_n["hist_ctx"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_z["logits"], out_n["logits"], atol=1e-6, rtol=1e-6)

    loss_z = out_z["logits"].pow(2).mean()
    loss_n = out_n["logits"].pow(2).mean()
    loss_z.backward()
    loss_n.backward()

    for name, p_n in model_nan.named_parameters():
        if p_n.grad is not None:
            assert torch.isfinite(p_n.grad).all(), f"Non-finite grad on {name}"
            p_z_grad = dict(model_zero.named_parameters())[name].grad
            if p_z_grad is not None:
                assert torch.allclose(p_z_grad, p_n.grad, atol=1e-5, rtol=1e-5), (
                    f"Grad mismatch on {name}"
                )


@pytest.mark.parametrize(
    "use_parattt,use_branch",
    [(True, False), (False, True), (True, True)],
)
def test_cpu_bf16_autocast_forward_backward_finite(
    use_parattt: bool, use_branch: bool
) -> None:
    torch.manual_seed(53)
    cfg = _make_cfg(
        use_parattt_hybrid=use_parattt,
        parattt_layer_indices=(1, 3),
        use_final_block_branch=use_branch,
        final_branch_n=2,
        n_layers=4,
    )
    model = UserTasteTransformer(cfg).train()
    B, T, C = 2, 12, 4
    hist_mask = torch.ones(B, T, dtype=torch.bool)
    hist_mask[0, 9:] = False
    audio = _make_audio((B, T), cfg, seed=59)
    eng = _make_engagement(B, T, seed=61)
    cand = _make_audio((B, C), cfg, seed=67)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(audio, eng, hist_mask, cand)
        loss = F.cross_entropy(out["logits"].float(), torch.zeros(B, dtype=torch.long))
    assert torch.isfinite(loss), f"Non-finite bf16 loss: {loss}"
    loss.backward()

    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite bf16 grad on {name}"


def test_zero_cf_aspect_gate_invariance_exact_zero() -> None:
    torch.manual_seed(71)
    cfg = _make_cfg(
        use_parattt_hybrid=True,
        parattt_layer_indices=(1, 3),
        use_final_block_branch=True,
        final_branch_n=2,
        wave0=True,
        n_layers=4,
    )
    model = UserTasteTransformer(cfg).eval()
    B, T, C = 2, 10, 4
    hist_mask = torch.ones(B, T, dtype=torch.bool)
    audio_0cf = _make_audio((B, T), cfg, seed=73, zero_cf=True)
    eng = _make_engagement(B, T, seed=79)
    cand_0cf = _make_audio((B, C), cfg, seed=83, zero_cf=True)

    with torch.no_grad():
        out = model(audio_0cf, eng, hist_mask, cand_0cf)
    # Aspect index 5 is "cf" in ASPECT_NAMES_6 = ("mulan", "clap2", "clap2_l", "mert", "stems", "cf")
    cf_gate = out["user_aspect_gates"][:, 5]
    assert cf_gate.abs().max().item() == 0.0, f"0%-CF gate leak: {cf_gate}"
    # Also verify exact invariance when cf_emb is None
    audio_none = _clone_audio(audio_0cf)
    audio_none.cf_emb = None
    with torch.no_grad():
        out_none = model(audio_none, eng, hist_mask, cand_0cf)
    assert out_none["user_aspect_gates"][:, 5].abs().max().item() == 0.0


def test_warm_start_from_wave0_state_dict_and_full_grad_flow() -> None:
    torch.manual_seed(89)
    base_cfg = _make_cfg(
        use_parattt_hybrid=False,
        use_final_block_branch=False,
        wave0=True,
        n_layers=4,
    )
    base_model = UserTasteTransformer(base_cfg).eval()
    base_sd = copy.deepcopy(base_model.state_dict())

    # 1. Warm-start branch-only model -> step-0 branch-0 weight ~1.0 (near-exact parity)
    br_cfg = _make_cfg(
        use_parattt_hybrid=False,
        use_final_block_branch=True,
        final_branch_n=2,
        wave0=True,
        n_layers=4,
    )
    br_model = UserTasteTransformer(br_cfg).eval()
    rep_br = br_model.load_state_dict_warm_start(base_sd)
    assert "final_branch_offsets" in rep_br["missing"]
    assert "final_branch_gate.weight" in rep_br["missing"]
    assert "final_branch_gate.bias" in rep_br["missing"]
    assert len(rep_br["unexpected"]) == 0
    with torch.no_grad():
        w0 = torch.softmax(br_model.final_branch_gate.bias, dim=-1)[0].item()
    assert w0 > 0.99, f"Expected step-0 branch-0 weight ~1.0, got {w0}"

    B, T, C = 2, 12, 4
    hist_mask = torch.ones(B, T, dtype=torch.bool)
    audio = _make_audio((B, T), base_cfg, seed=97)
    eng = _make_engagement(B, T, seed=101)
    cand = _make_audio((B, C), base_cfg, seed=103)
    with torch.no_grad():
        base_out = base_model(audio, eng, hist_mask, cand)["logits"]
        br_out = br_model(audio, eng, hist_mask, cand)["logits"]
    assert (base_out - br_out).abs().max().item() < 1e-3

    # 2. Warm-start combined ParaTTT + Final-Block Width Branching from wave0_aspect6 state_dict
    hyb_cfg = _make_cfg(
        use_parattt_hybrid=True,
        parattt_layer_indices=(1, 3),
        use_final_block_branch=True,
        final_branch_n=2,
        wave0=True,
        n_layers=4,
    )
    hyb_model = UserTasteTransformer(hyb_cfg).train()
    rep = hyb_model.load_state_dict_warm_start(base_sd)
    assert len(rep["loaded"]) > 0
    assert any(k.startswith("history_blocks.1.mixer.") for k in rep["missing"])
    assert any(k.startswith("history_blocks.3.mixer.") for k in rep["missing"])
    assert "final_branch_offsets" in rep["missing"]
    assert "final_branch_gate.weight" in rep["missing"]
    # Non-replaced transformer blocks loaded cleanly
    assert "history_blocks.0.attn.o_proj.weight" in rep["loaded"] or any(
        k.startswith("history_blocks.0.attn.") for k in rep["loaded"]
    )
    assert any(k.startswith("history_blocks.2.attn.") for k in rep["loaded"])

    out = hyb_model(audio, eng, hist_mask, cand)
    loss = F.cross_entropy(out["logits"], torch.zeros(B, dtype=torch.long))
    loss.backward()

    # Every ParaTTTTasteBlock parameter and every branch-gate parameter must receive finite non-zero grad!
    zero_grad_params: list[str] = []
    for name, p in hyb_model.named_parameters():
        is_target = (
            name.startswith("history_blocks.1.")
            or name.startswith("history_blocks.3.")
            or name.startswith("final_branch_")
        )
        if not is_target:
            continue
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if float(p.grad.abs().max().item()) == 0.0:
            zero_grad_params.append(name)
    assert not zero_grad_params, f"Zero grads on ParaTTT/branch params: {zero_grad_params}"

    # 3. Fail-closed mutant checks on load_state_dict_warm_start
    bad_shape_sd = copy.deepcopy(base_sd)
    bad_shape_sd["history_norm.weight"] = torch.ones(base_cfg.d_model + 1)
    with pytest.raises(ValueError, match="incompatible shape"):
        hyb_model.load_state_dict_warm_start(bad_shape_sd)

    bad_nan_sd = copy.deepcopy(base_sd)
    bad_nan_sd["history_norm.weight"] = torch.full_like(base_sd["history_norm.weight"], float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        hyb_model.load_state_dict_warm_start(bad_nan_sd)


def test_default_off_parity_config_roundtrip_and_cli_flags() -> None:
    cfg = TasteXfmrConfig.wave0_aspect6(preset="tiny", d_model=64, d_section=32, n_heads=4, n_kv_heads=4, ffn_dim=128, n_layers=3)
    assert cfg.use_parattt_hybrid is False
    assert cfg.parattt_layer_indices == (1, 3)
    assert cfg.parattt_chunk_size == 32
    assert cfg.parattt_n_iters == 2
    assert cfg.parattt_use_hdr is True
    assert cfg.parattt_centered is True
    assert cfg.use_final_block_branch is False
    assert cfg.final_branch_n == 2

    # JSON round-trip converts list back to tuple cleanly
    raw_json = json.loads(json.dumps(cfg.to_dict()))
    assert isinstance(raw_json["parattt_layer_indices"], list)
    cfg_rt = TasteXfmrConfig(**raw_json)
    assert isinstance(cfg_rt.parattt_layer_indices, tuple)
    assert cfg_rt.to_dict() == cfg.to_dict()

    # Layer index filtering >= n_layers
    cfg_filt = _make_cfg(use_parattt_hybrid=True, parattt_layer_indices=(1, 3, 99), n_layers=3)
    m_filt = UserTasteTransformer(cfg_filt)
    assert isinstance(m_filt.history_blocks[0], TasteTransformerBlock)
    assert isinstance(m_filt.history_blocks[1], ParaTTTTasteBlock)
    assert isinstance(m_filt.history_blocks[2], TasteTransformerBlock)

    # Default-off model creates zero ParaTTT or branch modules/params
    m_off = UserTasteTransformer(cfg)
    assert all(isinstance(b, TasteTransformerBlock) for b in m_off.history_blocks)
    assert m_off.final_branch_offsets is None
    assert m_off.final_branch_gate is None
    assert not any(
        ("mixer" in k or "final_branch" in k) for k in m_off.state_dict().keys()
    )

    # CLI flags default to False in both trainers
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    import train_gradcache_cotrain as tgc

    args_gc = tgc.parse_args([
        "--frontend-cache-dir", "/tmp/f",
        "--shard-dir", "/tmp/s",
        "--encoder-ckpt", "/tmp/e.pt",
        "--tastexfmr-ckpt", "/tmp/t.pt",
        "--output-dir", "/tmp/o",
    ])
    assert args_gc.parattt_hybrid is False
    assert args_gc.final_block_branch is False
    args_gc_on = tgc.parse_args([
        "--frontend-cache-dir", "/tmp/f",
        "--shard-dir", "/tmp/s",
        "--encoder-ckpt", "/tmp/e.pt",
        "--tastexfmr-ckpt", "/tmp/t.pt",
        "--output-dir", "/tmp/o",
        "--parattt-hybrid",
        "--final-block-branch",
    ])
    assert args_gc_on.parattt_hybrid is True
    assert args_gc_on.final_block_branch is True

    src_c22 = (_SCRIPTS_DIR / "train_tastexfmr_causal22k.py").read_text(encoding="utf-8")
    assert '"--parattt-hybrid"' in src_c22
    assert '"--final-block-branch"' in src_c22


def test_gradcache_step_propagates_causal_completion_v2_and_blocks_ts_lookahead() -> None:
    """Blocker 1 regression: GradCacheCoTrainer.step must propagate causal_completion_v2 across
    anchor + causal paths (including TasteGradCacheForwardLossModule & fallback to hist_engagement),
    and perturbing unshifted ts[t+1]-derived completion_ratio / is_skip_proxy must change loss_causal
    by exact 0.0."""
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
    from eigenrhythm.taste_xfmr.gradcache_cotrain import (
        GradCacheCoTrainConfig,
        GradCacheCoTrainer,
        InMemoryFrontendStore,
    )

    torch.manual_seed(201)
    enc_cfg = EncoderV2BaseConfig(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3.1-w4-wide",
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        d_model=64,
        n_early_layers=0,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        early_ffn_dim=128,
        dropout=0.0,
        readout_heads=4,
        use_qk_norm=True,
        drop_ratio=0.0,
        mxu_align_tokens=0,
        attn_impl="sdpa",
        fused_layer_weighting=True,
        use_block_attnres=False,
        loop_upper_repeats=1,
        with_teacher_heads=False,
        with_acoustic_mrl_head=True,
        acoustic_mrl_dim=256,
        cf_dim=512,
        use_clap2_l_head=True,
        clap2_l_dim=960,
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=64,
        cf_side_adapter_ffn_dim=128,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=2,
        isolate_dynamics_trunk=True,
        use_subln=True,
        contiguous_energy_bands=True,
        use_trajectory_delta=False,
        cf_per_group_norm=True,
    )
    enc = EncoderV2Base(enc_cfg)
    taste_cfg = TasteXfmrConfig.wave0_aspect6(
        "tiny",
        include_cf=True,
        cf_dim=512,
        clap2_l_dim=960,
        d_aspect=32,
        n_pos_prototypes=8,
        cf_dropout_prob=0.0,
        max_seq_len=32,
        n_layers=3,
        use_parattt_hybrid=True,
        parattt_layer_indices=(1,),
        parattt_chunk_size=4,
        parattt_n_iters=2,
        dropout=0.0,
    )
    taste = UserTasteTransformer(taste_cfg)
    pblk = taste.history_blocks[1]
    assert isinstance(pblk, ParaTTTTasteBlock)
    with torch.no_grad():
        pblk.mixer.eng_eta_proj.weight.fill_(0.5)

    n_items, n_frames = 24, 48
    g = torch.Generator().manual_seed(203)
    feats_u8 = torch.randint(0, 256, (n_items, 240, n_frames), generator=g, dtype=torch.uint8)
    lo = torch.randn((n_items, 240, 1), generator=g) * 0.1
    sc = torch.rand((n_items, 240, 1), generator=g) * 0.05 + 0.005
    aux = torch.randn((n_items, n_frames, 4), generator=g) * 0.2
    store = InMemoryFrontendStore(feats_u8, aux, lo_sc=torch.cat([lo, sc], dim=-1))

    B, T, C, K = 2, 8, 6, 4
    hist_idx = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]], dtype=torch.long)
    cand_idx = torch.tensor([[16, 17, 18, 19, 20, 21], [17, 18, 19, 20, 21, 22]], dtype=torch.long)
    hist_mask = torch.ones((B, T), dtype=torch.bool)
    pos_mask = torch.zeros((B, C), dtype=torch.bool)
    pos_mask[:, 0] = True

    comp_unshifted = torch.full((B, T), 0.12, dtype=torch.float32)
    comp_causal = torch.full((B, T), 0.87, dtype=torch.float32)
    prev_skip = torch.zeros((B, T), dtype=torch.float32)
    prev_skip[:, 2] = 1.0
    is_skip = torch.ones((B, T), dtype=torch.float32)
    play = torch.ones((B, T), dtype=torch.float32)
    rec = torch.linspace(1000.0, 10.0, T).unsqueeze(0).expand(B, T).clone()
    dp = torch.full((B, T), 120.0, dtype=torch.float32)
    sb = torch.zeros((B, T), dtype=torch.float32)
    sb[:, 0] = 1.0
    rel_age = torch.linspace(0.0, 5.0, T).unsqueeze(0).expand(B, T).clone()

    h_eng = ImplicitEngagement(
        completion_ratio=comp_unshifted,
        play_count=play,
        recency_sec=rec,
        delta_prev_sec=dp,
        session_boundary=sb,
        rel_age_days=rel_age,
        prev_is_skip_proxy=prev_skip,
        is_skip_proxy=is_skip,
        causal_completion_v2=comp_causal,
    )
    c_eng = ImplicitEngagement(
        completion_ratio=comp_causal.clone(),
        play_count=play.clone(),
        recency_sec=torch.zeros_like(rec),
        delta_prev_sec=dp.clone(),
        session_boundary=sb.clone(),
        rel_age_days=rel_age.clone(),
        prev_is_skip_proxy=prev_skip.clone(),
        is_skip_proxy=None,
        causal_completion_v2=comp_causal.clone(),
    )
    c_pos = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.long)
    c_item = torch.tensor([[2, 3, 4, 5], [10, 11, 12, 13]], dtype=torch.long)
    c_art = c_item.clone()
    c_valid = torch.ones((B, K), dtype=torch.bool)

    batch = {
        "hist_item_idx": hist_idx,
        "cand_item_idx": cand_idx,
        "hist_mask": hist_mask,
        "causal_hist_mask": hist_mask.clone(),
        "pos_mask": pos_mask,
        "hist_engagement": h_eng,
        "causal_hist_engagement": c_eng,
        "causal_pos": c_pos,
        "causal_item_idx": c_item,
        "causal_artist_id": c_art,
        "causal_valid_mask": c_valid,
    }
    gc_cfg = GradCacheCoTrainConfig(
        u_static=32,
        micro_bs=16,
        encoder_unfreeze_blocks=1,
        anchor_weight=0.0,
        use_bf16=False,
        k_causal=K,
        causal_loss_weight=1.0,
    )
    trainer = GradCacheCoTrainer(enc, taste, store, gc_cfg, device="cpu", use_ema=False)

    # 1. Verify both anchor and causal paths deliver causal_completion_v2 & prev_is_skip_proxy
    captured: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
    orig_fwd = pblk.forward

    def _spy(x, valid_mask=None, **kwargs):
        captured.append((kwargs.get("completion"), kwargs.get("skip_flag")))
        return orig_fwd(x, valid_mask=valid_mask, **kwargs)

    pblk.forward = _spy  # type: ignore[method-assign]
    try:
        m_full = trainer.step(batch, step_optimizers=False, return_metrics=True)
    finally:
        pblk.forward = orig_fwd  # type: ignore[method-assign]

    assert len(captured) >= 2, f"Expected >=2 ParaTTT calls (anchor+causal), got {len(captured)}"
    for comp_seen, skip_seen in captured:
        assert comp_seen is not None and torch.equal(comp_seen, comp_causal)
        assert not torch.equal(comp_seen, comp_unshifted)
        assert skip_seen is not None and torch.equal(skip_seen, prev_skip)
        assert not torch.equal(skip_seen, is_skip)
    assert float(m_full["loss_causal"]) > 0.0

    # 2. Fallback path: causal_hist_engagement=None -> falls back to hist_engagement.
    # Perturbing unshifted completion_ratio, is_skip_proxy, and recency_sec (ts[t+1] lookahead)
    # must change loss_causal by EXACT 0.0!
    batch_fb_a = dict(batch)
    batch_fb_a["causal_hist_engagement"] = None
    batch_fb_b = dict(batch)
    batch_fb_b["causal_hist_engagement"] = None
    batch_fb_b["hist_engagement"] = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.99, dtype=torch.float32),
        play_count=play,
        recency_sec=torch.full((B, T), 99999.0, dtype=torch.float32),
        delta_prev_sec=dp,
        session_boundary=sb,
        rel_age_days=rel_age,
        prev_is_skip_proxy=prev_skip,
        is_skip_proxy=torch.zeros((B, T), dtype=torch.float32),
        causal_completion_v2=comp_causal,
    )
    m_a = trainer.step(batch_fb_a, step_optimizers=False, return_metrics=True)
    m_b = trainer.step(batch_fb_b, step_optimizers=False, return_metrics=True)
    assert m_a["loss_causal"] == m_b["loss_causal"], (
        f"Future ts[t+1] leaked into fallback loss_causal: {m_a['loss_causal']} vs {m_b['loss_causal']}"
    )


def test_warm_start_split_clap2_l_parity_and_fail_closed() -> None:
    """Blocker 2 regression: warm-starting legacy packed 2496-d (n_aspects=0) -> split-clap2_l
    must permute columns for exact audio_tokenizer parity (trk_cos == 1.0) when src_cfg is given,
    and must fail closed (ValueError) when src_cfg is omitted."""
    from eigenrhythm.taste_xfmr.model import build_clap2_l_col_perm, pool_track_section_vectors

    base_glob, c2l_d, mrl_d, cf_d = 24, 12, 16, 16
    torch.manual_seed(307)
    legacy_cfg = TasteXfmrConfig(
        d_model=64,
        d_section=32,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        n_layers=3,
        n_pos_cross_layers=1,
        n_neg_cross_layers=1,
        n_pos_queries=4,
        n_neg_queries=2,
        n_streams=5,
        temporal_k=3,
        compact_dim=16,
        trajectory_dim=6,
        dynamics_dim=16,
        n_stems_gate=4,
        global_acoustic_dim=base_glob + c2l_d,
        clap2_l_dim=0,
        acoustic_mrl_dim=mrl_d,
        cf_dim=cf_d,
        n_aspects=0,
        dropout=0.0,
    )
    legacy_model = UserTasteTransformer(legacy_cfg).eval()
    legacy_sd = copy.deepcopy(legacy_model.state_dict())

    split_cfg = TasteXfmrConfig.wave0_aspect6(
        "tiny",
        d_model=64,
        d_section=32,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        n_layers=3,
        n_pos_cross_layers=1,
        n_neg_cross_layers=1,
        n_pos_queries=4,
        n_neg_queries=2,
        n_streams=5,
        temporal_k=3,
        compact_dim=16,
        trajectory_dim=6,
        dynamics_dim=16,
        n_stems_gate=4,
        global_acoustic_dim=base_glob,
        clap2_l_dim=c2l_d,
        acoustic_mrl_dim=mrl_d,
        cf_dim=cf_d,
        d_aspect=16,
        n_pos_prototypes=8,
        dropout=0.0,
        use_parattt_hybrid=True,
        parattt_layer_indices=(1,),
    )
    split_model = UserTasteTransformer(split_cfg).eval()

    # 1. Fail closed when src_cfg is omitted for legacy (n_aspects == 0) -> split-clap2_l
    with pytest.raises(ValueError, match="src_cfg is required"):
        split_model.load_state_dict_warm_start(legacy_sd)

    # 2. Exact audio_tokenizer parity (trk_cos == 1.0) when src_cfg is provided
    rep = split_model.load_state_dict_warm_start(
        legacy_sd, src_cfg=legacy_cfg, allow_pos_query_expand=True
    )
    assert any(k.startswith("history_blocks.1.mixer.") for k in rep["missing"])

    g = torch.Generator().manual_seed(311)
    N, K = 4, split_cfg.temporal_k
    sc = torch.randn(N, split_cfg.n_streams, K, split_cfg.compact_dim, generator=g)
    tr = torch.randn(N, split_cfg.trajectory_dim, generator=g)
    dy = torch.randn(N, split_cfg.dynamics_dim, generator=g)
    sa = (torch.rand(N, K, split_cfg.n_stems_gate, generator=g) > 0.3).float()
    glob_base = F.normalize(torch.randn(N, base_glob, generator=g), dim=-1)
    c2l = F.normalize(torch.randn(N, c2l_d, generator=g), dim=-1)
    mrl = F.normalize(torch.randn(N, mrl_d, generator=g), dim=-1)
    cf = F.normalize(torch.randn(N, cf_d, generator=g), dim=-1)

    legacy_audio = TrackAudioFeatures(
        stream_compact=sc,
        trajectory=tr,
        dynamics_16=dy,
        stem_active=sa,
        global_acoustic=torch.cat([glob_base, c2l], dim=-1),
        acoustic_mrl_emb=mrl,
        clap2_l_emb=None,
        cf_emb=cf,
    )
    split_audio = TrackAudioFeatures(
        stream_compact=sc,
        trajectory=tr,
        dynamics_16=dy,
        stem_active=sa,
        global_acoustic=glob_base,
        acoustic_mrl_emb=mrl,
        clap2_l_emb=c2l,
        cf_emb=cf,
    )
    with torch.no_grad():
        sec_leg, _, _ = legacy_model.audio_tokenizer(legacy_audio)
        sec_spl, _, _ = split_model.audio_tokenizer(split_audio)
        v_leg = pool_track_section_vectors(sec_leg)
        v_spl = pool_track_section_vectors(sec_spl)
        trk_cos = float(F.cosine_similarity(v_leg, v_spl, dim=-1).min().item())
        max_diff = float((sec_leg - sec_spl).abs().max().item())
    assert trk_cos > 1.0 - 1e-6, f"Expected trk_cos == 1.0 after clap2_l perm, got {trk_cos}"
    assert max_diff < 1e-5, f"Expected section token parity after clap2_l perm, got {max_diff}"

    # 3. Fail-closed bounds mutant on shared permutation helper
    with pytest.raises(ValueError, match="invalid for raw_sec_dim"):
        build_clap2_l_col_perm((10, 12, 16), 30)


def test_train_tastexfmr_causal22k_propagates_causal_completion_v2() -> None:
    """Ensure train_tastexfmr_causal22k.compute_dual_causal_loss routes h_causal_comp_v2 into
    encode_history_causal rather than dropping it via legacy _to_engagement."""
    src_c22 = (_SCRIPTS_DIR / "train_tastexfmr_causal22k.py").read_text(encoding="utf-8")
    assert 'if "h_causal_comp_v2" in batch:' in src_c22
    assert "causal_completion_v2=c_comp" in src_c22
    assert "prev_is_skip_proxy=" in src_c22

