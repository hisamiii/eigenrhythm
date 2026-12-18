"""CPU-only unit, adversarial mutant, and Dynamo graph-break tests for `#621` Stage-2 unfrozen trunk + hard negs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.v2_suite import load_encoder_checkpoint
from eigenrhythm.encoder_v2 import (
    CFOnlyModelEMA,
    EncoderV2Base,
    EncoderV2BaseConfig,
    EncoderV2Stage2Loss,
    HardNegativeTable,
    Stage2UnfrozenForwardLossModule,
    build_cosine_scheduler,
    build_stage1_anchor_reference,
    build_v2_adamw,
    compute_v2_acoustic_anchor_loss,
    load_v2_checkpoint,
    load_wide_stage2_pairs,
    mine_teacher_hard_negatives,
    save_v2_checkpoint,
    stage2_v2_train_step,
    verify_hard_negative_table,
)
from scripts import w3_train_worker as w3


def _compact_v23_cfg(**overrides) -> EncoderV2BaseConfig:
    kw = dict(
        arch_version="v2.3-w4-wide",
        chunk_samples=48_000,  # 2.0s @ 24 kHz -> T_f=192 -> 32 patches
        stem_type="mxu_patch",
        stem_ffn_dim=96,
        d_model=64,
        n_early_layers=0,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        dropout=0.0,
        readout_heads=4,
        drop_ratio=0.0,
        attn_impl="diff_fused_math",
        fused_layer_weighting=True,
        compact_dim=32,
        mulan_dim=64,
        clap2_dim=64,
        mert_dim=64,
        cf_dim=256,
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=48,
        cf_side_adapter_ffn_dim=96,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=2,
        cf_per_group_norm=True,
        with_acoustic_mrl_head=True,
        isolate_dynamics_trunk=True,
        use_subln=True,
        contiguous_energy_bands=True,
        use_trajectory_delta=False,
        with_teacher_heads=False,
    )
    kw.update(overrides)
    return EncoderV2BaseConfig(**kw)


def _synth_feats_aux(B: int, T_f: int = 192, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, 240, T_f, generator=g, dtype=torch.float32) * 0.5
    aux = torch.randn(B, T_f, 4, generator=g, dtype=torch.float32) * 0.25
    return feats, aux


def test_frozen_default_exact_zero_trunk_grad_and_zero_acoustic_drift():
    """Default Stage-2 (`unfreeze_blocks=0, hard_neg_k=0`) keeps exact 0.0 trunk grad and 0.0 acoustic drift."""
    args = w3.parse_args([])
    tcfg = w3._train_cfg_from_args(args)
    assert tcfg.stage2_unfreeze_blocks == 0
    assert tcfg.stage2_hard_neg_k == 0
    assert tcfg.stage2_anchor_weight == 0.0

    torch.manual_seed(11)
    model = EncoderV2Base(_compact_v23_cfg())
    fa, aa = _synth_feats_aux(4, seed=1)
    fb, ab = _synth_feats_aux(4, seed=2)

    model.eval()
    with torch.no_grad():
        s1_before = {k: v.detach().clone() for k, v in model.forward_features(fa, aa, return_teacher=False).items()}

    unfrozen = model.enter_stage2_unfrozen_trunk(0)
    assert unfrozen == ()
    assert model.stage2_frozen_trunk is True
    assert model.stage2_unfrozen_blocks == 0

    crit = EncoderV2Stage2Loss()
    opt = build_v2_adamw(model, crit, lr=2e-4, stage="stage2")
    ema = CFOnlyModelEMA(model, decay=0.99)
    assert all(k.startswith("cf_branch.") for k in ema.shadow.keys())

    # Check gradients explicitly before optimizer step
    model.train()
    out_a = model(feats=fa, aux_stats=aa, include_cf=True)
    out_b = model(feats=fb, aux_stats=ab, include_cf=True)
    loss, _ = crit(out_a, out_b)
    loss.backward()

    for name, p in model.named_parameters():
        if name.startswith("cf_branch."):
            assert p.requires_grad
        else:
            assert not p.requires_grad
            assert p.grad is None, f"Frozen param {name} unexpectedly received grad"

    cf_grad_norm = sum(
        float(p.grad.detach().abs().sum().item())
        for p in model.cf_branch.parameters()
        if p.grad is not None
    )
    assert cf_grad_norm > 0.0

    # Run 2 full train steps + EMA apply and verify bit-exact 0.0 acoustic drift
    for step_i in range(2):
        m = stage2_v2_train_step(
            model,
            crit,
            opt,
            feats_a=fa,
            aux_a=aa,
            feats_b=fb,
            aux_b=ab,
            artist_a=torch.tensor([1, 2, 3, 4]),
            artist_b=torch.tensor([5, 6, 7, 8]),
            ema=ema,
        )
        assert np.isfinite(m["loss_total"]), f"Non-finite loss at step {step_i}: {m}"

    ema.copy_to(model)
    diffs = w3.verify_stage2_acoustic_invariance(model, s1_before, fa, aa)
    assert all(v == 0.0 for v in diffs.values()), f"Expected exact 0.0 drift, got {diffs}"


def test_unfrozen_top_blocks_grad_flow_and_exact_llrd_formula():
    """Unfreezing top N blocks flows finite grads into top N blocks + cf_emb, 0 into lower blocks, exact LLRD."""
    torch.manual_seed(17)
    model = EncoderV2Base(_compact_v23_cfg(n_layers=4))
    unfrozen = model.enter_stage2_unfrozen_trunk(2)
    assert unfrozen == (2, 3)
    assert model.stage2_frozen_trunk is False
    assert model.stage2_unfrozen_blocks == 2
    assert model.stage2_unfrozen_block_indices == (2, 3)

    # train() must keep frozen lower blocks/stem/heads in .eval() and unfrozen top blocks + cf_branch in .train()
    model.train()
    assert model.stem.training is False
    assert model.layers[0].training is False
    assert model.layers[1].training is False
    assert model.layers[2].training is True
    assert model.layers[3].training is True
    assert model.cf_branch.training is True
    assert model.mulan_head.training is False

    base_lr = 2e-4
    trunk_lr = 5e-5
    lr_decay = 0.8
    crit = EncoderV2Stage2Loss(anchor_weight=0.25, hard_neg_weight=2.5, hard_neg_temp=0.07)
    opt = build_v2_adamw(
        model,
        crit,
        lr=base_lr,
        trunk_lr=trunk_lr,
        lr_decay=lr_decay,
        weight_decay=0.05,
        stage="stage2",
    )

    # Verify exact exponential LLRD formula per param group
    group_lrs = {g["group_name"]: g["lr"] for g in opt.param_groups}
    group_wds = {g["group_name"]: g["weight_decay"] for g in opt.param_groups}
    assert group_lrs["cf_head_decay"] == pytest.approx(base_lr, rel=1e-9)
    assert group_lrs["cf_head_no_decay"] == pytest.approx(base_lr, rel=1e-9)
    assert group_lrs["trunk_layer_3_decay"] == pytest.approx(trunk_lr * (lr_decay ** 0), rel=1e-9)
    assert group_lrs["trunk_layer_3_no_decay"] == pytest.approx(trunk_lr * (lr_decay ** 0), rel=1e-9)
    assert group_lrs["trunk_layer_2_decay"] == pytest.approx(trunk_lr * (lr_decay ** 1), rel=1e-9)
    assert group_lrs["trunk_layer_2_no_decay"] == pytest.approx(trunk_lr * (lr_decay ** 1), rel=1e-9)
    assert "trunk_layer_0_decay" not in group_lrs
    assert "trunk_layer_1_decay" not in group_lrs
    assert group_wds["cf_head_no_decay"] == 0.0
    assert group_wds["trunk_layer_3_no_decay"] == 0.0
    assert group_wds["trunk_layer_3_decay"] == pytest.approx(0.05)

    # Verify cosine scheduler preserves exact LLRD ratios across steps
    sched = build_cosine_scheduler(opt, warmup_steps=2, total_steps=10)
    opt.step()
    sched.step()
    lrs_after = {g["group_name"]: g["lr"] for g in opt.param_groups}
    assert lrs_after["trunk_layer_2_decay"] / lrs_after["trunk_layer_3_decay"] == pytest.approx(lr_decay, rel=1e-6)
    assert lrs_after["trunk_layer_3_decay"] / lrs_after["cf_head_decay"] == pytest.approx(trunk_lr / base_lr, rel=1e-6)

    # Verify EMA tracks cf_branch AND unfrozen top 2 blocks, NOT frozen lower blocks/stem
    ema = CFOnlyModelEMA(model, decay=0.99)
    ema_keys = set(ema.shadow.keys())
    assert any(k.startswith("cf_branch.") for k in ema_keys)
    assert any(k.startswith("layers.2.") for k in ema_keys)
    assert any(k.startswith("layers.3.") for k in ema_keys)
    assert not any(k.startswith(("layers.0.", "layers.1.", "stem.", "mulan_head.")) for k in ema_keys)

    # Verify gradient flow: nonzero finite grads in layers[2], layers[3], cf_branch; None in layers[0..1], stem, heads
    anchor_ref = build_stage1_anchor_reference(model)
    fa, aa = _synth_feats_aux(4, seed=10)
    fb, ab = _synth_feats_aux(4, seed=11)
    fhn, ahn = _synth_feats_aux(8, seed=12)
    fhn = fhn.view(4, 2, *fhn.shape[1:])
    ahn = ahn.view(4, 2, *ahn.shape[1:])

    step_mod = Stage2UnfrozenForwardLossModule(model, crit, anchor_ref=anchor_ref)
    opt.zero_grad(set_to_none=True)
    loss = step_mod(
        fa,
        aa,
        fb,
        ab,
        feats_hard_neg=fhn,
        aux_hard_neg=ahn,
        artist_a=torch.tensor([1, 2, 3, 4]),
        artist_b=torch.tensor([5, 6, 7, 8]),
    )
    assert torch.isfinite(loss)
    loss.backward()

    for idx in (0, 1):
        for n, p in model.layers[idx].named_parameters():
            assert not p.requires_grad and p.grad is None, f"Frozen layers.{idx}.{n} got grad!"
    for n, p in model.stem.named_parameters():
        assert not p.requires_grad and p.grad is None, f"Frozen stem.{n} got grad!"

    for idx in (2, 3):
        grads = [p.grad for p in model.layers[idx].parameters() if p.grad is not None]
        assert len(grads) == len(list(model.layers[idx].parameters()))
        assert all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum().item()) for g in grads) > 0.0

    cf_grads = [p.grad for p in model.cf_branch.parameters() if p.grad is not None]
    assert cf_grads and all(torch.isfinite(g).all() for g in cf_grads)
    assert sum(float(g.abs().sum().item()) for g in cf_grads) > 0.0

    # Verify unfreeze_blocks=-1 unfreezes all 4 transformer blocks while keeping stem/heads frozen
    unfrozen_all = model.enter_stage2_unfrozen_trunk(-1)
    assert unfrozen_all == (0, 1, 2, 3)
    assert all(not p.requires_grad for p in model.stem.parameters())
    opt_all = build_v2_adamw(model, crit, lr=base_lr, trunk_lr=trunk_lr, lr_decay=lr_decay, stage="stage2")
    lrs_all = {g["group_name"]: g["lr"] for g in opt_all.param_groups}
    for bi in range(4):
        assert lrs_all[f"trunk_layer_{bi}_decay"] == pytest.approx(trunk_lr * (lr_decay ** (3 - bi)), rel=1e-9)


def test_stage1_acoustic_anchor_zero_at_init_positive_under_mutant_and_eval_locked():
    """Stage-1 anchor is 0.0 at init, strictly positive under weight perturbation mutant, and permanently .eval()."""
    torch.manual_seed(23)
    model = EncoderV2Base(_compact_v23_cfg(n_layers=3))
    anchor_ref = build_stage1_anchor_reference(model)

    # Anti-bug invariant: calling .train(True) on anchor_ref must NEVER switch ref_model out of .eval()
    anchor_ref.train(True)
    assert anchor_ref.training is False
    assert anchor_ref.ref_model.training is False
    assert all(not p.requires_grad for p in anchor_ref.parameters())

    model.enter_stage2_unfrozen_trunk(2)
    fa, aa = _synth_feats_aux(4, seed=30)

    # Exact 0.0 at init when weights match Stage-1 reference
    out_init = model.forward_features(fa, aa, return_teacher=False, include_cf=True)
    anc = anchor_ref(fa, aa)
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "acoustic_mrl_emb", "dynamics_16", "stem_active"):
        assert k in out_init and k in anc
    l_init = compute_v2_acoustic_anchor_loss(out_init, anc)
    assert torch.isfinite(l_init)
    assert float(l_init.item()) == 0.0

    # Mutant: perturb unfrozen top block weights -> anchor loss strictly > 0 and flows finite grads into top block
    with torch.no_grad():
        for p in model.layers[-1].parameters():
            p.add_(0.05 * torch.randn_like(p))
    out_mut = model.forward_features(fa, aa, return_teacher=False, include_cf=True)
    l_mut = compute_v2_acoustic_anchor_loss(out_mut, anc)
    assert torch.isfinite(l_mut)
    assert float(l_mut.item()) > 1e-5
    l_mut.backward()
    top_grad_sum = sum(
        float(p.grad.detach().abs().sum().item())
        for p in model.layers[-1].parameters()
        if p.grad is not None
    )
    assert top_grad_sum > 0.0

    # Also verify bfloat16 reference snapshot runs cleanly and produces finite loss
    anchor_bf16 = build_stage1_anchor_reference(model, dtype=torch.bfloat16)
    anc_bf = anchor_bf16(fa, aa)
    l_bf = compute_v2_acoustic_anchor_loss(out_mut.copy(), anc_bf)
    assert torch.isfinite(l_bf)


def test_teacher_hard_neg_miner_exclusions_and_high_cosine_twins(tmp_path: Path):
    """Miner strictly excludes self, co-listened positives, same-artist (when enabled), blocked IDs, and picks twins."""
    rng = np.random.default_rng(42)
    N, D = 24, 32
    base = rng.standard_normal((N, D)).astype(np.float32)

    # Anchor 0 has unit vector e0; plant near-twins at indices 1..5 with distinct exclusion reasons!
    e0 = np.zeros(D, dtype=np.float32)
    e0[0] = 1.0
    base[0] = e0
    # Make remaining tracks orthogonal-ish (low cosine with anchor 0)
    base[6:, 0] = -0.3

    # Track 1: co-listened via explicit edge (0, 1) -> MUST be excluded
    base[1] = e0 + 0.01 * rng.standard_normal(D).astype(np.float32)
    # Track 2: co-listened via user_item_csr -> MUST be excluded
    base[2] = e0 + 0.02 * rng.standard_normal(D).astype(np.float32)
    # Track 3: blocked orig_id -> MUST be excluded
    base[3] = e0 + 0.015 * rng.standard_normal(D).astype(np.float32)
    # Track 4: same artist as anchor 0 -> excluded iff exclude_same_artist=True
    base[4] = e0 + 0.025 * rng.standard_normal(D).astype(np.float32)
    # Track 5: cross-artist, NOT co-listened, NOT blocked -> MUST be rank-1 teacher-hard negative!
    base[5] = e0 + 0.03 * rng.standard_normal(D).astype(np.float32)

    # Multi-head embedding dict
    emb_dict = {"mulan": base, "clap2": base * 2.0, "mert": base * 0.5}
    orig_ids = np.arange(1000, 1000 + N, dtype=np.int64)
    artist_ids = np.arange(N, dtype=np.int64)
    artist_ids[4] = artist_ids[0]  # track 4 shares artist with anchor 0
    co_edges = np.array([[0, 1], [6, 7]], dtype=np.int64)
    # User 0 listened to tracks 0 and 2 -> CSR co-listen edge (0, 2)
    user_csr = (np.array([0, 2], dtype=np.int64), np.array([0, 2], dtype=np.int64))
    blocked_orig = {int(orig_ids[3])}

    tbl = mine_teacher_hard_negatives(
        emb_dict,
        top_k=4,
        co_listen_edges=co_edges,
        user_item_csr=user_csr,
        artist_ids=artist_ids,
        exclude_same_artist=True,
        blocked_orig_ids=blocked_orig,
        orig_ids=orig_ids,
        chunk_size=8,
    )
    stats = verify_hard_negative_table(
        tbl,
        co_listen_edges=co_edges,
        user_item_csr=user_csr,
        artist_ids=artist_ids,
        exclude_same_artist=True,
        blocked_orig_ids=blocked_orig,
        orig_ids=orig_ids,
    )
    assert stats["n_tracks"] == N
    assert int(tbl.indices[0, 0]) == 5, f"Expected twin 5 at rank-1, got {tbl.indices[0]}"
    assert float(tbl.cosines[0, 0]) > 0.95
    for forbidden in (0, 1, 2, 3, 4):
        assert forbidden not in set(tbl.indices[0].tolist())
    assert not bool(tbl.valid[3].any()), "Blocked anchor row must have no valid slots"

    # When exclude_same_artist=False, same-artist twin 4 IS allowed (and beats 5 because closer to e0)
    tbl_allow_same = mine_teacher_hard_negatives(
        emb_dict,
        top_k=4,
        co_listen_edges=co_edges,
        user_item_csr=user_csr,
        artist_ids=artist_ids,
        exclude_same_artist=False,
        blocked_orig_ids=blocked_orig,
        orig_ids=orig_ids,
    )
    assert 4 in set(tbl_allow_same.indices[0, :2].tolist())
    assert 5 in set(tbl_allow_same.indices[0, :2].tolist())
    for forbidden in (0, 1, 2, 3):
        assert forbidden not in set(tbl_allow_same.indices[0].tolist())

    # Save / reload round-trip + fail-closed zero-leakage abort on blocked orig_id
    npz_p = tmp_path / "hard_negs.npz"
    tbl.save_npz(npz_p)
    reloaded = HardNegativeTable.load_npz(npz_p, expected_orig_ids=orig_ids, blocked_orig_ids=blocked_orig)
    assert np.array_equal(reloaded.indices, tbl.indices)
    assert np.array_equal(reloaded.valid, tbl.valid)

    # Static-shape sampling clamps invalid -1 slots safely to index 0 with mask 0.0
    s_idx, s_mask = reloaded.sample_for_anchors(np.array([0, 3], dtype=np.int64), k=3, rng=rng)
    assert s_idx.shape == (2, 3) and s_mask.shape == (2, 3)
    assert float(s_mask[0].sum()) == 3.0
    assert float(s_mask[1].sum()) == 0.0
    assert (s_idx >= 0).all()

    # Adversarial mutants: NaN embeddings -> ValueError; injected co-listen/self/blocked leaks -> AssertionError
    bad_emb = base.copy()
    bad_emb[2, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        mine_teacher_hard_negatives(bad_emb, top_k=2)

    mut_self = HardNegativeTable(tbl.indices.copy(), tbl.cosines.copy(), tbl.valid.copy(), orig_ids=orig_ids)
    mut_self.indices[0, 0] = 0
    with pytest.raises(AssertionError, match="Self"):
        verify_hard_negative_table(mut_self)

    mut_pos = HardNegativeTable(tbl.indices.copy(), tbl.cosines.copy(), tbl.valid.copy(), orig_ids=orig_ids)
    mut_pos.indices[0, 0] = 2
    with pytest.raises(AssertionError, match="CSR co-listened"):
        verify_hard_negative_table(mut_pos, user_item_csr=user_csr)

    mut_blk = HardNegativeTable(tbl.indices.copy(), tbl.cosines.copy(), tbl.valid.copy(), orig_ids=orig_ids)
    mut_blk.indices[0, 0] = 3
    with pytest.raises(AssertionError, match="Blocked"):
        verify_hard_negative_table(mut_blk, blocked_orig_ids=blocked_orig, orig_ids=orig_ids)


def test_static_shape_infonce_hard_neg_anchor_zero_dynamo_breaks_and_bf16_fp32_grads():
    """Static-shape InfoNCE + [B, K] hard negs + Stage-1 anchor has 0 Dynamo graph breaks and finite fp32/bf16 grads."""
    torch.manual_seed(31)
    model = EncoderV2Base(_compact_v23_cfg(n_layers=3))
    anchor_ref = build_stage1_anchor_reference(model)
    model.enter_stage2_unfrozen_trunk(2)
    crit = EncoderV2Stage2Loss(
        anchor_weight=0.25,
        hard_neg_weight=2.5,
        hard_neg_temp=0.07,
        mrl_dims=(64, 128, 256),
    )
    step_mod = Stage2UnfrozenForwardLossModule(model, crit, anchor_ref=anchor_ref)

    B, K = 4, 3
    fa, aa = _synth_feats_aux(B, seed=40)
    fb, ab = _synth_feats_aux(B, seed=41)
    fhn, ahn = _synth_feats_aux(B * K, seed=42)
    fhn = fhn.view(B, K, *fhn.shape[1:])
    ahn = ahn.view(B, K, *ahn.shape[1:])
    hn_valid = torch.ones((B, K), dtype=torch.float32)
    hn_valid[0, -1] = 0.0  # exercise masked-out slot without data-dependent branches
    pw = torch.ones((B,), dtype=torch.float32)
    art_a = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    art_b = torch.tensor([5, 6, 7, 8], dtype=torch.long)
    idx_a = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    idx_b = torch.tensor([4, 5, 6, 7], dtype=torch.long)

    # 1. Verify ZERO TorchDynamo graph breaks on full forward + anchor + hard-neg InfoNCE loss!
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(step_mod)(
        fa,
        aa,
        fb,
        ab,
        feats_hard_neg=fhn,
        aux_hard_neg=ahn,
        hard_neg_valid=hn_valid,
        pair_weights=pw,
        artist_a=art_a,
        artist_b=art_b,
        idx_a=idx_a,
        idx_b=idx_b,
    )
    assert explanation.graph_break_count == 0, (
        f"Expected 0 Dynamo graph breaks, got {explanation.graph_break_count}: {explanation.break_reasons}"
    )

    # 2. Verify finite fp32 and bf16 gradients
    for use_bf16 in (False, True):
        model.zero_grad(set_to_none=True)
        crit.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            loss = step_mod(
                fa,
                aa,
                fb,
                ab,
                feats_hard_neg=fhn,
                aux_hard_neg=ahn,
                hard_neg_valid=hn_valid,
                pair_weights=pw,
                artist_a=art_a,
                artist_b=art_b,
                idx_a=idx_a,
                idx_b=idx_b,
            )
        assert torch.isfinite(loss), f"Non-finite loss (bf16={use_bf16})"
        loss.backward()
        trainable = model.stage2_trainable_parameters()
        assert trainable
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)

    # 3. Adversarial monotonicity & zero-mask check on hard_neg_weight
    with torch.no_grad():
        out_a = model.forward_features(fa, aa, include_cf=True)
        out_b = model.forward_features(fb, ab, include_cf=True)
        zhn = model.forward_features(fhn.reshape(B * K, *fhn.shape[2:]), ahn.reshape(B * K, *ahn.shape[2:]), include_cf=True)["cf_emb"].view(B, K, -1)

    c0 = EncoderV2Stage2Loss(hard_neg_weight=0.0, hard_neg_temp=0.07)
    c1 = EncoderV2Stage2Loss(hard_neg_weight=1.0, hard_neg_temp=0.07)
    c5 = EncoderV2Stage2Loss(hard_neg_weight=5.0, hard_neg_temp=0.07)
    _, m0 = c0(out_a, out_b, hard_neg_cf_emb=zhn, hard_neg_valid=hn_valid)
    _, m1 = c1(out_a, out_b, hard_neg_cf_emb=zhn, hard_neg_valid=hn_valid)
    _, m5 = c5(out_a, out_b, hard_neg_cf_emb=zhn, hard_neg_valid=hn_valid)
    assert m0["loss_hard_neg_infonce"] == 0.0
    assert m5["loss_hard_neg_infonce"] > m1["loss_hard_neg_infonce"] > 0.0

    # All-invalid mask contributes 0.0 even when hard_neg_cf_emb equals positive anchor
    _, m_inv = c5(out_a, out_b, hard_neg_cf_emb=zhn, hard_neg_valid=torch.zeros((B, K)))
    assert m_inv["loss_hard_neg_infonce"] == 0.0


def test_checkpoint_save_load_parity_and_eval_v2_inductive_compat(tmp_path: Path):
    """Unfrozen Stage-2 checkpoint saves/reloads cleanly with `load_v2_checkpoint` and `eval_v2_inductive` loader."""
    torch.manual_seed(47)
    model = EncoderV2Base(_compact_v23_cfg(n_layers=3))
    anchor_ref = build_stage1_anchor_reference(model)
    model.enter_stage2_unfrozen_trunk(2)

    crit = EncoderV2Stage2Loss(anchor_weight=0.2, hard_neg_weight=2.5, hard_neg_temp=0.07)
    opt = build_v2_adamw(model, crit, lr=2e-4, trunk_lr=5e-5, lr_decay=0.85, stage="stage2")
    sched = build_cosine_scheduler(opt, warmup_steps=1, total_steps=4)
    ema = CFOnlyModelEMA(model, decay=0.95)

    fa, aa = _synth_feats_aux(4, seed=50)
    fb, ab = _synth_feats_aux(4, seed=51)
    fhn, ahn = _synth_feats_aux(8, seed=52)
    fhn = fhn.view(4, 2, *fhn.shape[1:])
    ahn = ahn.view(4, 2, *ahn.shape[1:])

    for _ in range(2):
        stage2_v2_train_step(
            model,
            crit,
            opt,
            feats_a=fa,
            aux_a=aa,
            feats_b=fb,
            aux_b=ab,
            feats_hard_neg=fhn,
            aux_hard_neg=ahn,
            anchor_ref=anchor_ref,
            scheduler=sched,
            ema=ema,
        )

    ckpt_path = tmp_path / "stage2_unfrozen.pt"
    save_v2_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        criterion=crit,
        ema=ema,
        step=2,
        stage="stage2",
    )

    # Apply EMA to live model for reference comparison
    ema.copy_to(model)
    model.eval()
    with torch.no_grad():
        ref_out = model.forward_features(fa, aa, include_cf=True)

    # 1. Reload via load_v2_checkpoint(model=None, use_ema=True)
    loaded_meta = load_v2_checkpoint(ckpt_path, model=None, use_ema=True)
    m_v2 = loaded_meta["model"]
    assert m_v2.stage2_unfrozen_blocks == 2
    m_v2.eval()
    with torch.no_grad():
        out_v2 = m_v2.forward_features(fa, aa, include_cf=True)
    for key in ("cf_emb", "mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "acoustic_mrl_emb", "dynamics_16"):
        assert float((out_v2[key] - ref_out[key]).abs().max().item()) == 0.0

    # 2. Reload via eval_v2_inductive's load_encoder_checkpoint(..., use_ema=True)
    m_eval, eval_meta = load_encoder_checkpoint(ckpt_path, device="cpu", with_teacher_heads=False, use_ema=True)
    assert eval_meta["loaded_from_ema"] is True
    m_eval.eval()
    with torch.no_grad():
        out_eval = m_eval.forward_features(fa, aa, include_cf=True)
    for key in ("cf_emb", "mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "acoustic_mrl_emb", "dynamics_16"):
        assert float((out_eval[key] - ref_out[key]).abs().max().item()) == 0.0

    # 3. Fail-closed NaN mutant in save_v2_checkpoint
    with torch.no_grad():
        next(model.layers[-1].parameters()).fill_(float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        save_v2_checkpoint(tmp_path / "bad.pt", model=model, stage="stage2")


def test_wide_pair_loader_alignment_zero_leakage_and_popularity_subsampling(tmp_path: Path):
    """Wide pair loader aligns orig_idx, drops blocked/unaligned/same-artist, and dampens hubs with pop_temp < 1."""
    # 20 tracks, orig_ids = 100..119, track 0 is a mega-hub connected to tracks 1..15; tracks 16..19 are long-tail.
    n_tracks = 20
    orig_ids = np.arange(100, 100 + n_tracks, dtype=np.int64)
    orig_to_local = {int(oi): i for i, oi in enumerate(orig_ids)}
    artist_ids = np.arange(n_tracks, dtype=np.int64)
    artist_ids[1] = artist_ids[0]  # same-artist pair (100, 101) should be filtered when exclude_same_artist_pos=True
    blocked_orig = {102}  # track 2 is blocked -> MUST be dropped

    ta_list, tb_list, tw_list = [], [], []
    # Mega-hub edges from track 0 (orig 100) to tracks 1..15
    for j in range(1, 16):
        ta_list.append(100)
        tb_list.append(100 + j)
        tw_list.append(1.0)
    # Long-tail disjoint pairs (16, 17) and (18, 19)
    ta_list.extend([116, 118])
    tb_list.extend([117, 119])
    tw_list.extend([1.0, 1.0])
    # Poison edges: out-of-catalog orig 999999, self pair (116, 116), zero-weight edge (116, 118)
    ta_list.extend([999999, 116, 116])
    tb_list.extend([116, 116, 118])
    tw_list.extend([1.0, 1.0, 0.0])

    npz_path = tmp_path / "wide_lb_pairs.npz"
    np.savez(
        npz_path,
        track_a=np.asarray(ta_list, dtype=np.int64),
        track_b=np.asarray(tb_list, dtype=np.int64),
        weight=np.asarray(tw_list, dtype=np.float32),
    )

    tbl_raw = load_wide_stage2_pairs(
        npz_path,
        orig_to_local=orig_to_local,
        n_tracks=n_tracks,
        local_artist_id=artist_ids,
        blocked_orig_ids=blocked_orig,
        exclude_same_artist_pos=True,
        pop_temp=1.0,
    )
    tbl_temp = load_wide_stage2_pairs(
        npz_path,
        orig_to_local=orig_to_local,
        n_tracks=n_tracks,
        local_artist_id=artist_ids,
        blocked_orig_ids=blocked_orig,
        exclude_same_artist_pos=True,
        pop_temp=0.2,
    )

    # Strict exclusions verified: no blocked track 2, no same-artist track 1, no self pairs, no unaligned
    assert tbl_raw.n_pairs == 15  # 13 hub edges (3..15) + 2 long-tail edges
    all_nodes = set(tbl_raw.track_a.tolist()) | set(tbl_raw.track_b.tolist())
    assert 2 not in all_nodes and 1 not in all_nodes
    assert bool((tbl_raw.track_a != tbl_raw.track_b).all())

    # Popularity subsampling (pop_temp=0.2) must boost long-tail pair probability vs pop_temp=1.0!
    tail_mask_raw = (tbl_raw.track_a >= 16) & (tbl_raw.track_b >= 16)
    tail_mask_temp = (tbl_temp.track_a >= 16) & (tbl_temp.track_b >= 16)
    p_tail_raw = float(tbl_raw.sample_probs[tail_mask_raw].sum())
    p_tail_temp = float(tbl_temp.sample_probs[tail_mask_temp].sum())
    assert p_tail_temp > p_tail_raw * 2.0, f"Expected pop_temp=0.2 to boost long-tail ({p_tail_temp} vs {p_tail_raw})"

    # Fail-closed on NaN weights
    bad_npz = tmp_path / "bad_pairs.npz"
    np.savez(
        bad_npz,
        track_a=np.array([100, 103], dtype=np.int64),
        track_b=np.array([104, 105], dtype=np.int64),
        weight=np.array([1.0, np.nan], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="NaN/Inf"):
        load_wide_stage2_pairs(bad_npz, orig_to_local=orig_to_local, n_tracks=n_tracks)


def _build_tiny_stage2_disk_fixture(tmp_path: Path, n_tracks: int = 16, T_f: int = 192):
    """Build a tiny on-disk bench_manifest + DiskFrontendMmapCache + wide_pairs.npz for CPU e2e tests."""
    manifest = []
    keys = []
    for i in range(n_tracks):
        ck = f"chunk_{i:03d}"
        keys.append(ck)
        manifest.append(
            {
                "local_idx": i,
                "orig_idx": 500 + i,
                "artist_id": i,  # distinct artists for clean splits
                "chunks": [ck],
            }
        )
    manifest_path = tmp_path / "bench_train_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Build wide pairs across tracks (disjoint dense cliques so train/val split both have pairs!)
    ta, tb, tw = [], [], []
    for i in range(n_tracks):
        for j in range(i + 1, n_tracks):
            # Connect pairs that share parity so graph has both edges AND non-edges for hard-neg mining!
            if (i % 2) == (j % 2):
                ta.append(500 + i)
                tb.append(500 + j)
                tw.append(1.0)
    pairs_path = tmp_path / "wide_pairs.npz"
    np.savez(
        pairs_path,
        track_a=np.asarray(ta, dtype=np.int64),
        track_b=np.asarray(tb, dtype=np.int64),
        weight=np.asarray(tw, dtype=np.float32),
    )

    fe_dir = tmp_path / "fe_mmap"
    fe_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(99)
    f_arr = (rng.standard_normal((n_tracks, 240, T_f)) * 0.3).astype(np.float16)
    a_arr = (rng.standard_normal((n_tracks, T_f, 4)) * 0.2).astype(np.float16)
    (fe_dir / "frontend_feats_fp16.bin").write_bytes(f_arr.tobytes())
    (fe_dir / "frontend_aux_fp16.bin").write_bytes(a_arr.tobytes())
    (fe_dir / "frontend_meta.json").write_text(
        json.dumps(
            {
                "keys": keys,
                "n_tracks": n_tracks,
                "n_samples": 48_000,
                "n_channels": 240,
                "n_frames": T_f,
                "aux_dim": 4,
                "dtype": "float16",
            }
        ),
        encoding="utf-8",
    )
    fe_cache = w3.DiskFrontendMmapCache(fe_dir, n_samples=48_000)
    fe_cache.load_meta()

    ds = w3.AlignedStage2CFDataset(manifest_path, wide_pairs_path=pairs_path, wide_pair_pop_temp=0.75, seed=7)
    return manifest_path, pairs_path, fe_cache, ds


def test_end_to_end_w3_worker_unfrozen_hardneg_and_frozen_compat_cpu(tmp_path: Path):
    """End-to-end CPU `run_production_training` for both frozen default (0.0 drift) and unfrozen+anchor+hardneg."""
    torch.manual_seed(61)
    manifest_path, pairs_path, fe_cache, ds = _build_tiny_stage2_disk_fixture(tmp_path, n_tracks=16)

    # Save a tiny Stage-1 checkpoint
    cfg = _compact_v23_cfg(n_layers=3)
    m_s1 = EncoderV2Base(cfg)
    s1_ckpt = tmp_path / "stage1_final.pt"
    save_v2_checkpoint(s1_ckpt, model=m_s1, step=10, stage="stage1")

    # 1. Default frozen trunk (`unfreeze_blocks=0, hard_neg_k=0`) -> exact 0.0 acoustic drift
    tcfg_frozen = w3.TrainV2Config(
        version="v2.3",
        arch_preset="v2.3-w4-wide",
        stage="stage2",
        work_dir=str(tmp_path / "run_frozen"),
        device="cpu",
        num_workers=0,
        batch_size=4,
        stage2_batch_size=4,
        total_steps_stage2=2,
        stage2_use_frozen_cache=False,
        stage2_ema_decay=0.95,
        stage2_val_frac=0.0,
        stage2_unfreeze_blocks=0,
        stage2_hard_neg_k=0,
        stage2_anchor_weight=0.0,
        use_compile=False,
        push_checkpoints_to_hf=False,
        ckpt_every_steps=0,
        resume_from=str(s1_ckpt),
        seed=7,
    )
    res_frozen = w3.run_production_training(
        tcfg_frozen,
        model_cfg=cfg,
        stage2_dataset=ds,
        stage2_opus_cache=fe_cache,
    )
    assert all(v == 0.0 for v in res_frozen["stage2_invariance_diffs"].values())

    # 2. Unfrozen top-2 blocks + Stage-1 anchor + teacher-hard negative mining + wide pairs
    tcfg_unfrozen = w3.TrainV2Config(
        version="v2.3",
        arch_preset="v2.3-w4-wide",
        stage="stage2",
        work_dir=str(tmp_path / "run_unfrozen"),
        device="cpu",
        num_workers=0,
        batch_size=4,
        stage2_batch_size=4,
        total_steps_stage2=2,
        stage2_use_frozen_cache=True,  # must auto-disable cleanly when unfrozen!
        stage2_ema_decay=0.95,
        stage2_val_frac=0.25,
        stage2_val_every_steps=2,
        stage2_unfreeze_blocks=2,
        stage2_lr_decay=0.85,
        stage2_trunk_lr=5e-5,
        stage2_anchor_weight=0.25,
        stage2_hard_neg_k=2,
        stage2_hard_neg_weight=2.5,
        stage2_hard_neg_temp=0.07,
        hard_neg_exclude_same_artist=True,
        stage2_pairs_path=str(pairs_path),
        use_compile=False,
        push_checkpoints_to_hf=False,
        ckpt_every_steps=0,
        resume_from=str(s1_ckpt),
        seed=7,
    )
    res_unfrozen = w3.run_production_training(
        tcfg_unfrozen,
        model_cfg=cfg,
        stage2_dataset=ds,
        stage2_opus_cache=fe_cache,
    )
    assert all(np.isfinite(v) for v in res_unfrozen["stage2_invariance_diffs"].values())
    s2_ckpt = Path(tcfg_unfrozen.work_dir) / "stage2_final.pt"
    assert s2_ckpt.is_file()
    m_loaded, meta_loaded = load_encoder_checkpoint(s2_ckpt, device="cpu", with_teacher_heads=False, use_ema=True)
    assert meta_loaded["loaded_from_ema"] is True
    assert m_loaded.cfg.arch_version == "v2.3-w4-wide"
