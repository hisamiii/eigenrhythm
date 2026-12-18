"""Comprehensive CPU tests & adversarial mutant checks for #626 Stage-1 geometry polish & 960-d clap2_l."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types
import wave

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from eigenrhythm.encoder_v2.distill import (
    ALL4_WHITENED_TEACHER_KEYS,
    STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES,
    CompiledPostBackwardStep,
    CompiledSingleGraphStage1Step,
    CompiledTeacherWhitener,
    EncoderV2Stage1Loss,
    Stage1ForwardLossModule,
    TeacherZCAWhitener,
    UnwrappedModelEMA,
    build_stage1_warmstart_cosine_scheduler,
    build_v2_adamw,
    init_stage1_from_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
)
from eigenrhythm.encoder_v2.export_onnx import export_v2_fp32_onnx, verify_v2_onnx_parity
from eigenrhythm.encoder_v2.model import (
    ARCH_PRESET_NAMES,
    ONNX_V22_OUTPUT_NAMES,
    ONNX_V231_POLISH_OUTPUT_NAMES,
    EncoderV2Base,
    EncoderV2BaseConfig,
)
from scripts.extract_clap2_l_catalog import (
    CLAP2_L_DIM,
    CLAP2_SAMPLE_RATE,
    Clap2LCatalogConfig,
    ThroughputGateError,
    ZeroLeakageViolationError,
    compute_wave_3chunk_offsets,
    decode_audio_bytes_mono_32k,
    load_clap2_l_model,
    run_clap2_l_catalog_extraction,
    run_clap2_l_throughput_gate,
    save_clap2_l_shard,
    slice_and_normalize_chunks_32k,
)
from scripts.w3_teacher_worker import save_teacher_shard
from scripts.w3_train_worker import (
    PairedChunkStage1BatchSampler,
    TrainV2Config,
    Wave3TeacherShardIndex,
    _train_cfg_from_args,
    assemble_stage1_resume_batch,
    build_model_from_train_cfg,
    collate_stage1_paired_chunks,
    fit_stage1_teacher_whitener,
    parse_args,
    slice_stage1_targets_subbatch,
)


def _tiny_cfg(
    *,
    use_clap2_l_head: bool = False,
    clap2_l_dim: int = 960,
    cf_dim: int = 256,
    mrl_dims: tuple[int, ...] = (64, 128, 256),
    with_acoustic_mrl_head: bool = True,
    with_teacher_heads: bool = True,
    use_trajectory_delta: bool = False,
) -> EncoderV2BaseConfig:
    return EncoderV2BaseConfig(
        arch_version="v2.3.1-polish" if use_clap2_l_head else "v2.3-w4-wide",
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        d_model=64,
        n_early_layers=0,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        dropout=0.0,
        readout_heads=4,
        drop_ratio=0.0,
        compact_dim=32,
        mulan_dim=64,
        clap2_dim=64,
        mert_dim=64,
        cf_dim=cf_dim,
        mrl_dims=mrl_dims,
        with_acoustic_mrl_head=with_acoustic_mrl_head,
        acoustic_mrl_dim=64,
        acoustic_mrl_dims=(16, 32, 64),
        use_clap2_l_head=use_clap2_l_head,
        clap2_l_dim=clap2_l_dim,
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=32,
        cf_side_adapter_ffn_dim=64,
        cf_side_adapter_fusion_dim=64,
        isolate_dynamics_trunk=True,
        use_subln=True,
        contiguous_energy_bands=True,
        use_trajectory_delta=use_trajectory_delta,
        teacher_omar_dim=64,
        teacher_mert_dim=64,
        teacher_clap2_mid_dim=64,
        svd_dim=32,
        with_teacher_heads=with_teacher_heads,
        attn_impl="diff_fused_math",
    )


def _dummy_feats_aux(model: EncoderV2Base, batch_size: int = 4, n_frames: int = 120) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(42)
    feats = torch.randn(batch_size, int(model.frontend.out_channels), n_frames, generator=g)
    aux = torch.randn(batch_size, n_frames, 4, generator=g)
    return feats, aux


def _make_stage1_targets(
    B: int,
    *,
    d_mu: int = 64,
    d_c2: int = 64,
    d_c2l: int = 960,
    d_mert: int = 64,
    d_omar: int = 64,
    K: int = 6,
    G: int = 3,
    include_clap2_l: bool = True,
    include_paired: bool = False,
    seed: int = 7,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t: dict[str, torch.Tensor] = {
        "mulan": F.normalize(torch.randn(B, d_mu, generator=g), dim=-1),
        "valid_mulan": torch.ones(B, dtype=torch.bool),
        "clap2_mid": F.normalize(torch.randn(B, d_c2, generator=g), dim=-1),
        "clap2": F.normalize(torch.randn(B, d_c2, generator=g), dim=-1),
        "valid_clap2": torch.ones(B, dtype=torch.bool),
        "mert_ep_alf": F.normalize(torch.randn(B, d_mert, generator=g), dim=-1),
        "mert_groups": F.normalize(torch.randn(B, G, d_mert, generator=g), dim=-1),
        "valid_mert": torch.ones(B, dtype=torch.bool),
        "omar_mix_k": F.normalize(torch.randn(B, K, d_omar, generator=g), dim=-1),
        "omar_mix_g": F.normalize(torch.randn(B, G, d_omar, generator=g), dim=-1),
        "valid_omar_mix": torch.ones(B, dtype=torch.bool),
        "omar_stems": F.normalize(torch.randn(B, 4, d_omar, generator=g), dim=-1),
        "stem_active": torch.rand(B, K, 4, generator=g),
        "stem_valid_mask": torch.ones(B, 4, dtype=torch.bool),
        "valid_stem_active": torch.ones(B, dtype=torch.bool),
        "valid_omar_stems": torch.ones(B, dtype=torch.bool),
        "dynamics": torch.randn(B, 16, generator=g) * 0.2,
        "valid_dynamics": torch.ones(B, dtype=torch.bool),
        "loudness_norm_mask": torch.tensor([i % 2 == 0 for i in range(B)], dtype=torch.bool),
    }
    if include_clap2_l:
        t["clap2_l"] = F.normalize(torch.randn(B, d_c2l, generator=g), dim=-1)
        t["valid_clap2_l"] = torch.ones(B, dtype=torch.bool)
    if include_paired:
        assert B % 2 == 0
        gids = torch.arange(B // 2).repeat_interleave(2)
        t["same_track_mask"] = gids.unsqueeze(1) == gids.unsqueeze(0)
        t["pair_valid"] = torch.ones(B // 2, dtype=torch.bool)
    return t


def _write_mock_teacher_shard(
    shard_dir: Path,
    *,
    stems: list[str],
    track_ids: list[str],
    packs: list[str] | None = None,
    seed: int = 11,
) -> Path:
    rng = np.random.default_rng(seed)
    N = len(stems)
    embs = {
        "mulan": rng.standard_normal((N, 32)).astype(np.float32),
        "clap2_mid": rng.standard_normal((N, 32)).astype(np.float32),
        "mert_ep_alf": rng.standard_normal((N, 32)).astype(np.float32),
        "mert_groups": rng.standard_normal((N, 3, 32)).astype(np.float32),
        "omar_mix_k": rng.standard_normal((N, 6, 32)).astype(np.float32),
        "omar_mix_g": rng.standard_normal((N, 3, 32)).astype(np.float32),
        "omar_stems": rng.standard_normal((N, 4, 32)).astype(np.float32),
        "stem_active": rng.uniform(0.2, 0.9, size=(N, 6, 4)).astype(np.float32),
        "dynamics": rng.normal(-0.5, 0.15, size=(N, 16)).astype(np.float32),
    }
    masks = {
        "valid_mulan": np.ones(N, dtype=bool),
        "valid_clap2": np.ones(N, dtype=bool),
        "valid_mert": np.ones(N, dtype=bool),
        "valid_omar_mix": np.ones(N, dtype=bool),
        "valid_omar_stems": np.ones(N, dtype=bool),
        "valid_stem_active": np.ones(N, dtype=bool),
        "stem_valid_mask": np.ones((N, 4), dtype=bool),
        "valid_dynamics": np.ones(N, dtype=bool),
    }
    pks = packs or ["wave3_pack"] * N
    return save_teacher_shard(shard_dir, 0, track_ids=track_ids, stems=stems, packs=pks, embeddings=embs, masks=masks)


# ---------------------------------------------------------------------------
# 1. Backwards Compatibility (`v2.3` / `v2.3.1` strict=True & ONNX parity)
# ---------------------------------------------------------------------------


def test_backwards_compat_v23_strict_load_and_identical_outputs(tmp_path: Path):
    cfg_v23 = _tiny_cfg(use_clap2_l_head=False)
    m_old = EncoderV2Base(cfg_v23).eval()
    assert m_old.pool_clap2_l is None
    assert m_old.clap2_l_head is None
    assert "clap2_l" not in m_old.head_norms
    assert "clap2_l" not in m_old.layer_weights
    assert m_old.serving_output_names() == ONNX_V22_OUTPUT_NAMES

    sd = {k: v.clone() for k, v in m_old.state_dict().items()}
    m_new = EncoderV2Base(EncoderV2BaseConfig.from_dict(cfg_v23.to_dict())).eval()
    incompat = m_new.load_state_dict(sd, strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys

    feats, aux = _dummy_feats_aux(m_old, batch_size=2)
    with torch.no_grad():
        out_old = m_old.forward_features(feats, aux, return_teacher=True)
        out_new = m_new.forward_features(feats, aux, return_teacher=True)
    assert "clap2_l_emb" not in out_new
    for k in out_old:
        assert torch.allclose(out_old[k], out_new[k], atol=1e-6), f"Output mismatch for {k}"

    # Default EncoderV2Stage1Loss has exact legacy 8 keys and identical loss when new weights == 0.0
    crit_a = EncoderV2Stage1Loss()
    assert set(crit_a.log_vars.keys()) == set(EncoderV2Stage1Loss.TEACHER_KEYS)
    assert "disp_ema_clap2_l" not in dict(crit_a.named_buffers())
    crit_b = EncoderV2Stage1Loss(
        w_clap2_l=0.0,
        koleo_weight=0.0,
        rel_kl_weight=0.0,
        cross_head_cov_weight=0.0,
        vicreg_var_weight=0.0,
        chunk_consistency_weight=0.0,
    )
    crit_b.load_state_dict(crit_a.state_dict(), strict=True)
    tgts = _make_stage1_targets(2, include_clap2_l=False)
    la, _ = crit_a(out_old, tgts, return_metrics=True)
    lb, _ = crit_b(out_new, tgts, return_metrics=True)
    assert torch.allclose(la, lb, atol=1e-6)


def test_clap2_l_head_shape_freezing_and_onnx_export(tmp_path: Path):
    assert "v2.3.1-polish" in ARCH_PRESET_NAMES
    assert "clap2_l" in EncoderV2Base.ACOUSTIC_HEAD_FAMILIES

    cfg_pol = EncoderV2BaseConfig.from_preset("v2.3.1-polish")
    assert cfg_pol.use_clap2_l_head is True
    assert cfg_pol.clap2_l_dim == 960
    assert cfg_pol.cf_dim == 512

    m = EncoderV2Base(_tiny_cfg(use_clap2_l_head=True, clap2_l_dim=960)).eval()
    assert m.serving_output_names() == ONNX_V231_POLISH_OUTPUT_NAMES
    feats, aux = _dummy_feats_aux(m, batch_size=3)
    with torch.no_grad():
        out = m.forward_features(feats, aux, return_teacher=True)
    assert "clap2_l_emb" in out
    assert tuple(out["clap2_l_emb"].shape) == (3, 960)
    norms = out["clap2_l_emb"].norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Stage-2 freezing MUST freeze pool_clap2_l, clap2_l_head, head_norms.clap2_l, layer_weights.clap2_l
    m.enter_stage2_frozen_trunk()
    for pfx in STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES:
        matched = [p for n, p in m.named_parameters() if n.startswith(pfx)]
        assert matched, f"Expected params for {pfx}"
        assert all(not p.requires_grad for p in matched), f"{pfx} not frozen in Stage-2 frozen trunk"
    m.enter_stage2_unfrozen_trunk(unfreeze_blocks=1)
    for pfx in STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES:
        matched = [p for n, p in m.named_parameters() if n.startswith(pfx)]
        assert all(not p.requires_grad for p in matched), f"{pfx} not frozen in Stage-2 unfrozen trunk"
    m.exit_stage2_frozen_trunk()

    # ONNX export & PocketFFT parity with clap2_l_emb included
    m_small = EncoderV2Base(_tiny_cfg(use_clap2_l_head=True, clap2_l_dim=64, with_teacher_heads=False)).eval()
    onnx_p = export_v2_fp32_onnx(m_small, tmp_path / "v231_polish.onnx")
    rep = verify_v2_onnx_parity(m_small, onnx_p, min_cosine=0.999)
    assert "clap2_l_emb" in rep
    assert rep["clap2_l_emb"]["cosine"] >= 0.999


# ---------------------------------------------------------------------------
# 2. Warm-Start Strict Whitelist, Fail-Closed Mismatches, LR Mult & Trunk Freeze
# ---------------------------------------------------------------------------


def test_warmstart_strict_whitelist_ema_and_fail_closed(tmp_path: Path):
    cfg_v23 = _tiny_cfg(use_clap2_l_head=False, cf_dim=256, mrl_dims=(64, 128, 256))
    src_model = EncoderV2Base(cfg_v23)
    ema = UnwrappedModelEMA(src_model, decay=0.5)
    # Perturb model weights so EMA shadow differs visibly from raw model_state
    with torch.no_grad():
        for p in src_model.parameters():
            p.add_(0.25)
    ema.update(src_model)
    ckpt_p = tmp_path / "v23_stage1.pt"
    save_v2_checkpoint(ckpt_p, model=src_model, ema=ema, step=1000, stage="stage1")

    # Warm-start v2.3.1-polish (new clap2_l head + 512-d cf_branch) with EMA preferred
    cfg_pol = _tiny_cfg(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512, mrl_dims=(64, 128, 256, 512))
    dst_ema = EncoderV2Base(cfg_pol)
    info_ema = init_stage1_from_checkpoint(dst_ema, ckpt_p, use_ema=True, allow_cf_branch_mismatch=True)
    assert info_ema["used_ema"] is True
    assert info_ema["n_loaded"] > 0
    assert any(k.startswith("pool_clap2_l.") for k in info_ema["new_module_keys"])
    assert any(k.startswith("clap2_l_head.") for k in info_ema["new_module_keys"])
    # Pretrained trunk parameter matches EMA shadow (NOT raw model_state)
    sample_key = "mulan_head.1.weight"
    assert torch.allclose(dst_ema.state_dict()[sample_key], ema.shadow[sample_key])
    assert not torch.allclose(dst_ema.state_dict()[sample_key], src_model.state_dict()[sample_key])

    # With use_ema=False, loads raw model_state instead of EMA shadow
    dst_raw = EncoderV2Base(cfg_pol)
    info_raw = init_stage1_from_checkpoint(dst_raw, ckpt_p, use_ema=False, allow_cf_branch_mismatch=True)
    assert info_raw["used_ema"] is False
    assert torch.allclose(dst_raw.state_dict()[sample_key], src_model.state_dict()[sample_key])

    # Fail-closed #1: cf_branch mismatch fails when allow_cf_branch_mismatch=False
    with pytest.raises(ValueError, match="shape mismatch|unexpected"):
        init_stage1_from_checkpoint(EncoderV2Base(cfg_pol), ckpt_p, use_ema=True, allow_cf_branch_mismatch=False)

    # Fail-closed #2: unexpected extra key
    blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    blob_unexp = dict(blob)
    blob_unexp["model_state"] = dict(blob["model_state"], rogue_extra_weight=torch.zeros(4))
    p_unexp = tmp_path / "bad_unexp.pt"
    torch.save(blob_unexp, p_unexp)
    with pytest.raises(ValueError, match="unexpected key"):
        init_stage1_from_checkpoint(EncoderV2Base(cfg_pol), p_unexp, use_ema=False, allow_cf_branch_mismatch=True)

    # Fail-closed #3: non-whitelisted missing backbone key
    blob_miss = dict(blob)
    ms_miss = {k: v for k, v in blob["model_state"].items() if not k.startswith("layers.0.")}
    blob_miss["model_state"] = ms_miss
    blob_miss["ema_state"] = {"shadow": {k: v for k, v in blob["ema_state"]["shadow"].items() if not k.startswith("layers.0.")}}
    p_miss = tmp_path / "bad_miss.pt"
    torch.save(blob_miss, p_miss)
    with pytest.raises(ValueError, match="non-whitelisted missing key"):
        init_stage1_from_checkpoint(EncoderV2Base(cfg_pol), p_miss, use_ema=True, allow_cf_branch_mismatch=True)

    # Fail-closed #4: shape mismatch on pretrained head
    blob_shape = dict(blob)
    ms_shape = dict(blob["model_state"])
    ms_shape["mulan_head.3.weight"] = torch.zeros(12, 64)
    blob_shape["model_state"] = ms_shape
    blob_shape["ema_state"] = {}
    p_shape = tmp_path / "bad_shape.pt"
    torch.save(blob_shape, p_shape)
    with pytest.raises(ValueError, match="shape mismatch"):
        init_stage1_from_checkpoint(EncoderV2Base(cfg_pol), p_shape, use_ema=False, allow_cf_branch_mismatch=True)

    # Fail-closed #5: NaN tensor in checkpoint
    blob_nan = dict(blob)
    ms_nan = dict(blob["model_state"])
    ms_nan["mulan_head.1.weight"] = ms_nan["mulan_head.1.weight"].clone()
    ms_nan["mulan_head.1.weight"][0, 0] = float("nan")
    blob_nan["model_state"] = ms_nan
    blob_nan["ema_state"] = {}
    p_nan = tmp_path / "bad_nan.pt"
    torch.save(blob_nan, p_nan)
    with pytest.raises(ValueError, match="non-finite"):
        init_stage1_from_checkpoint(EncoderV2Base(cfg_pol), p_nan, use_ema=False, allow_cf_branch_mismatch=True)


def test_warmstart_new_head_lr_mult_and_static_trunk_freeze_steps():
    model = EncoderV2Base(_tiny_cfg(use_clap2_l_head=True, clap2_l_dim=64))
    crit = EncoderV2Stage1Loss(w_clap2_l=3.0)
    base_lr = 1e-3
    opt = build_v2_adamw(
        model,
        crit,
        lr=base_lr,
        weight_decay=0.05,
        stage="stage1",
        exclude_cf_in_stage1=True,
        new_head_lr_mult=5.0,
        separate_new_head_groups=True,
    )
    new_groups = [g for g in opt.param_groups if g.get("is_new_head")]
    trunk_groups = [g for g in opt.param_groups if not g.get("is_new_head")]
    assert len(new_groups) >= 1 and len(trunk_groups) >= 1
    assert all(math.isclose(g["lr"], base_lr * 5.0, rel_tol=1e-6) for g in new_groups)
    assert all(math.isclose(g["lr"], base_lr, rel_tol=1e-6) for g in trunk_groups)

    sched = build_stage1_warmstart_cosine_scheduler(
        opt, warmup_steps=4, total_steps=20, freeze_trunk_steps=3, min_lr_ratio=0.05
    )

    # During steps 0..2 (< freeze_trunk_steps): trunk LR == 0.0, new_head LR > 0, requires_grad stays True!
    assert all(p.requires_grad for p in model.parameters())
    trunk_snap = {n: p.detach().clone() for n, p in model.named_parameters() if not n.startswith(STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES)}
    new_snap = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith(STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES)}

    feats, aux = _dummy_feats_aux(model, batch_size=4)
    tgts = _make_stage1_targets(4, d_c2l=64, include_clap2_l=True)
    for step in range(3):
        assert all(g["lr"] == 0.0 for g in trunk_groups), f"Trunk LR non-zero at freeze step {step}"
        assert all(g["lr"] > 0.0 for g in new_groups), f"New-head LR zero at step {step}"
        opt.zero_grad(set_to_none=True)
        out = model.forward_features(feats, aux, return_teacher=True, include_cf=False)
        loss, _ = crit(out, tgts, return_metrics=False)
        loss.backward()
        opt.step()
        sched.step()
        # requires_grad never mutated
        assert all(p.requires_grad for p in model.parameters())

    # Trunk weights are BITWISE UNCHANGED during trunk-freeze warmup (even with weight_decay=0.05!)
    for n, snap in trunk_snap.items():
        assert torch.equal(model.state_dict()[n], snap), f"Trunk weight {n} drifted during freeze_trunk_steps!"
    # Newly initialized clap2_l head weights DID update!
    new_moved = any(not torch.equal(model.state_dict()[n], snap) for n, snap in new_snap.items())
    assert new_moved, "Expected new clap2_l head params to update during freeze_trunk_steps"

    # At step == 3 (>= freeze_trunk_steps), trunk LR becomes > 0 and trunk weights now update!
    assert all(g["lr"] > 0.0 for g in trunk_groups)
    opt.zero_grad(set_to_none=True)
    out = model.forward_features(feats, aux, return_teacher=True, include_cf=False)
    loss, _ = crit(out, tgts, return_metrics=False)
    loss.backward()
    opt.step()
    trunk_moved = any(
        not torch.equal(model.state_dict()[n], snap)
        for n, snap in trunk_snap.items()
        if not n.startswith("cf_branch.")
    )
    assert trunk_moved, "Expected trunk weights to update after freeze_trunk_steps"


# ---------------------------------------------------------------------------
# 3. `clap2_l` Whitener (H9 `mix_db`) & Fail-Closed Sidecar Alignment
# ---------------------------------------------------------------------------


def test_clap2_l_whitener_h9_and_fail_closed_sidecar_alignment(tmp_path: Path):
    assert "clap2_l" in ALL4_WHITENED_TEACHER_KEYS
    main_dir = tmp_path / "main_shards"
    stems = [f"trk{i:02d}_c{c}" for i in range(10) for c in (0, 1)]
    tids = [f"trk{i:02d}" for i in range(10) for _ in (0, 1)]
    packs = ["wave3_pack" if i < 5 else "wave4_pack" for i in range(10) for _ in (0, 1)]
    _write_mock_teacher_shard(main_dir, stems=stems, track_ids=tids, packs=packs)

    # Create properly aligned sidecar shards in shuffled order
    rng = np.random.default_rng(99)
    sidecar_dir = tmp_path / "clap2_l_sidecars"
    perm = rng.permutation(len(stems))
    embs_all = rng.standard_normal((len(stems), CLAP2_L_DIM)).astype(np.float32)
    embs_all /= np.linalg.norm(embs_all, axis=1, keepdims=True)
    # Inject loudness correlation on Wave-3 rows only (H9 test)
    mix_db_w3 = np.linspace(-1.0, 1.0, len(stems))
    loud_dir = rng.standard_normal(CLAP2_L_DIM).astype(np.float32)
    loud_dir /= np.linalg.norm(loud_dir)
    for idx_i in range(10):  # wave3 rows
        embs_all[idx_i] = embs_all[idx_i] + 0.5 * mix_db_w3[idx_i] * loud_dir
    save_clap2_l_shard(
        sidecar_dir,
        0,
        embeddings=embs_all[perm],
        valid_mask=np.ones(len(stems), dtype=bool),
        track_keys=[tids[i] for i in perm],
        stems=[stems[i] for i in perm],
        chunk_indices=[int(stems[i].split("_c")[1]) for i in perm],
        offsets_s=[0.0 if stems[i].endswith("_c0") else 7.5 for i in perm],
        packs=[packs[i] for i in perm],
    )

    idx = Wave3TeacherShardIndex(main_dir, clap2_l_sidecar_dirs=sidecar_dir, require_full_clap2_l_coverage=True)
    assert "clap2_l" in idx.array_keys and "valid_clap2_l" in idx.array_keys
    assert idx.clap2_l_sidecar_stats["n_matched"] == len(stems)
    # Verify exact row alignment despite shuffled sidecar order
    gathered = idx.gather_numpy("clap2_l", list(range(len(stems)))).astype(np.float32)
    assert np.allclose(gathered, embs_all.astype(np.float16).astype(np.float32), atol=1e-3)

    # Fit ZCA whitener with H9 loudness-norm mask + clap2_l key
    tr_ids = list(range(16))
    va_ids = list(range(16, 20))
    w = fit_stage1_teacher_whitener(
        idx,
        tr_ids,
        val_indices=va_ids,
        keys=ALL4_WHITENED_TEACHER_KEYS,
        whitener_mode="zca",
        remove_loudness_pc=True,
        drop_pc1=False,
        use_loudness_norm_mask=True,
    )
    assert isinstance(w, TeacherZCAWhitener)
    assert "clap2_l" in w.stats
    cw = CompiledTeacherWhitener(w)
    tgt_batch = idx.fetch_targets(va_ids, torch.device("cpu"))
    out_w = cw(tgt_batch)
    assert out_w["clap2_l"].shape == (4, CLAP2_L_DIM)
    assert torch.isfinite(out_w["clap2_l"]).all()

    # Fail-closed mutant #1: wrong chunk_idx (0 overlap)
    bad_ci_dir = tmp_path / "bad_ci"
    distinct_tids = [f"trk{i:02d}" for i in range(4)]
    save_clap2_l_shard(
        bad_ci_dir,
        0,
        embeddings=embs_all[:4],
        valid_mask=np.ones(4, dtype=bool),
        track_keys=distinct_tids,
        stems=[f"{t}_c2" for t in distinct_tids],
        chunk_indices=[2, 2, 2, 2],
        offsets_s=[15.0] * 4,
        packs=packs[:4],
    )
    with pytest.raises(ValueError, match="0/.*matched"):
        Wave3TeacherShardIndex(main_dir, clap2_l_sidecar_dirs=bad_ci_dir)

    # Fail-closed mutant #2: duplicate (track_key, chunk_idx)
    bad_dup_dir = tmp_path / "bad_dup"
    save_clap2_l_shard(
        bad_dup_dir,
        0,
        embeddings=embs_all[:2],
        valid_mask=np.ones(2, dtype=bool),
        track_keys=["trk00", "trk00"],
        stems=["trk00_c0", "trk00_c0"],
        chunk_indices=[0, 0],
        offsets_s=[0.0, 0.0],
        packs=["wave3_pack", "wave3_pack"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        Wave3TeacherShardIndex(main_dir, clap2_l_sidecar_dirs=bad_dup_dir)

    # Fail-closed mutant #3: incomplete coverage with require_full_clap2_l_coverage=True
    partial_dir = tmp_path / "partial"
    save_clap2_l_shard(
        partial_dir,
        0,
        embeddings=embs_all[:4],
        valid_mask=np.ones(4, dtype=bool),
        track_keys=tids[:4],
        stems=stems[:4],
        chunk_indices=[0, 1, 0, 1],
        offsets_s=[0.0, 7.5, 0.0, 7.5],
        packs=packs[:4],
    )
    with pytest.raises(ValueError, match="incomplete coverage"):
        Wave3TeacherShardIndex(main_dir, clap2_l_sidecar_dirs=partial_dir, require_full_clap2_l_coverage=True)


# ---------------------------------------------------------------------------
# 4. KoLeo Anti-Hubness + Batch Relational-KL (`F1` + `F5`)
# ---------------------------------------------------------------------------


def test_koleo_same_track_masking_anti_hub_gradient_and_nan_safety():
    crit = EncoderV2Stage1Loss(koleo_weight=1.0, koleo_eps=1e-4)

    # Same-track pair (0, 1) are nearly identical; (2, 3) are far orthogonal vectors
    base = torch.zeros(4, 8)
    base[0, 0] = 1.0
    base[1, 0] = 0.9999
    base[1, 1] = 0.0141
    base[2, 2] = 1.0
    base[3, 3] = 1.0

    # Without same_track_mask: (0, 1) strongly repel each other (small min_dist -> large -log(min_dist))
    s_no_mask = base.clone().requires_grad_(True)
    vm = torch.ones(4, dtype=torch.bool)
    l_no_mask, _ = crit._koleo_loss(s_no_mask, vm, same_track_mask=None)
    l_no_mask.backward()
    grad_0_no_mask = s_no_mask.grad[0].clone()

    # With same_track_mask[0, 1] = True: (0, 1) do NOT repel each other!
    same_mask = torch.eye(4, dtype=torch.bool)
    same_mask[0, 1] = True
    same_mask[1, 0] = True
    s_masked = base.clone().requires_grad_(True)
    l_masked, _ = crit._koleo_loss(s_masked, vm, same_track_mask=same_mask)
    l_masked.backward()
    assert float(l_no_mask.item()) > float(l_masked.item()) + 2.0
    # Repulsion component along e1 (separating 0 from 1) is large without mask and ~0 with mask
    assert abs(float(grad_0_no_mask[1].item())) > 10.0
    assert abs(float(s_masked.grad[0, 1].item())) < 1e-4

    # Anti-hub gradient: gradient descent strictly increases min_dist on collapsed cluster
    hub = F.normalize(torch.ones(6, 16) + 0.02 * torch.randn(6, 16), dim=-1).detach().requires_grad_(True)
    vm6 = torch.ones(6, dtype=torch.bool)
    l0, _ = crit._koleo_loss(hub, vm6)
    l0.backward()
    assert torch.isfinite(hub.grad).all()
    hub_step = F.normalize(hub.detach() - 0.05 * hub.grad, dim=-1)
    l1, _ = crit._koleo_loss(hub_step, vm6)
    assert float(l1.item()) < float(l0.item()), "KoLeo gradient step must spread collapsed hub apart"

    # Invalid rows & all-invalid safety
    vm_bad = torch.tensor([True, False, True, False])
    s_inv = base.clone()
    s_inv[1] = float("nan")
    s_inv.requires_grad_(True)
    l_inv, act_inv = crit._koleo_loss(s_inv, vm_bad)
    assert torch.isfinite(l_inv) and float(act_inv.item()) == 1.0
    l_inv.backward()
    assert torch.isfinite(s_inv.grad[0]).all() and torch.isfinite(s_inv.grad[2]).all()

    l_zero, act_zero = crit._koleo_loss(base, torch.zeros(4, dtype=torch.bool))
    assert float(l_zero.item()) == 0.0 and float(act_zero.item()) == 0.0


def test_rel_kl_exactness_same_track_mask_and_nan_safety():
    tau = 0.1
    crit = EncoderV2Stage1Loss(rel_kl_weight=1.0, rel_kl_temp=tau)
    g = torch.Generator().manual_seed(77)
    T = F.normalize(torch.randn(6, 32, generator=g), dim=-1)
    S_same = T.clone().requires_grad_(True)
    vm = torch.ones(6, dtype=torch.bool)
    gids = torch.tensor([0, 0, 1, 1, 2, 2])
    same_mask = gids.unsqueeze(1) == gids.unsqueeze(0)

    # Exact 0 when student == teacher
    l_exact, act = crit._pairwise_rel_kl_loss(S_same, T, vm, same_track_mask=same_mask)
    assert float(act.item()) == 1.0
    assert abs(float(l_exact.item())) < 1e-6

    # Manual reference check for non-identical S != T with same_track_mask
    S_diff = F.normalize(torch.randn(6, 32, generator=g), dim=-1).requires_grad_(True)
    l_diff, _ = crit._pairwise_rel_kl_loss(S_diff, T, vm, same_track_mask=same_mask)
    assert float(l_diff.item()) > 0.0
    t_sim = (T @ T.T) / tau
    s_sim = (S_diff.detach() @ S_diff.detach().T) / tau
    manual_rows = []
    for i in range(6):
        cols = [j for j in range(6) if j != i and not bool(same_mask[i, j])]
        pt = F.softmax(t_sim[i, cols], dim=0)
        lpt = F.log_softmax(t_sim[i, cols], dim=0)
        lps = F.log_softmax(s_sim[i, cols], dim=0)
        manual_rows.append(float((pt * (lpt - lps)).sum().item()))
    assert math.isclose(float(l_diff.item()), float(np.mean(manual_rows)), rel_tol=1e-4, abs_tol=1e-5)

    # NaN/Inf mutant on invalid teacher row -> scrubbed cleanly BEFORE normalize, finite loss & grads
    T_nan = T.clone()
    T_nan[0] = float("nan")
    T_nan[1] = float("inf")
    vm_partial = torch.tensor([False, False, True, True, True, True])
    S_p = S_diff.detach().clone().requires_grad_(True)
    l_p, _ = crit._pairwise_rel_kl_loss(S_p, T_nan, vm_partial, same_track_mask=same_mask)
    assert torch.isfinite(l_p)
    l_p.backward()
    assert torch.isfinite(S_p.grad).all()
    assert float(S_p.grad[0].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Cross-Head VICReg Covariance & Variance Floor (`F2`)
# ---------------------------------------------------------------------------


def test_cross_head_vicreg_decorrelation_and_variance_floor():
    crit = EncoderV2Stage1Loss(cross_head_cov_weight=1.0, vicreg_var_weight=1.0, vicreg_var_gamma=1.0)
    rng = torch.Generator().manual_seed(123)
    B, D = 64, 16
    # Build two orthonormal-ish isotropic heads vs two identical redundant heads
    raw1 = torch.randn(B, D, generator=rng)
    raw2 = torch.randn(B, D, generator=rng)
    h1 = F.normalize(raw1, dim=-1)
    h2_indep = F.normalize(raw2, dim=-1)
    h2_dup = h1.clone()
    vm = torch.ones(B, dtype=torch.bool)

    cov_indep, var_indep = crit._cross_head_vicreg_loss([("mulan", h1, vm), ("clap2", h2_indep, vm)])
    cov_dup, _ = crit._cross_head_vicreg_loss([("mulan", h1, vm), ("clap2", h2_dup, vm)])
    assert float(cov_dup.item()) > float(cov_indep.item()) + 0.5

    # Gradient step reduces cross-head redundancy
    p1 = h1.clone().requires_grad_(True)
    p2 = (h1.clone() + 0.05 * torch.randn(B, D, generator=rng)).detach().requires_grad_(True)
    cov0, _ = crit._cross_head_vicreg_loss([("mulan", p1, vm), ("clap2", p2, vm)])
    cov0.backward()
    assert torch.isfinite(p1.grad).all() and torch.isfinite(p2.grad).all()
    p1_next = F.normalize(p1.detach() - 0.05 * p1.grad, dim=-1)
    p2_next = F.normalize(p2.detach() - 0.05 * p2.grad, dim=-1)
    cov1, _ = crit._cross_head_vicreg_loss([("mulan", p1_next, vm), ("clap2", p2_next, vm)])
    assert float(cov1.item()) < float(cov0.item())

    # Collapsed rank-1 head triggers strictly larger variance floor penalty than isotropic head
    collapsed = F.normalize(torch.ones(B, D) + 1e-3 * torch.randn(B, D, generator=rng), dim=-1)
    _, var_col = crit._cross_head_vicreg_loss([("mulan", collapsed, vm)])
    assert float(var_col.item()) > float(var_indep.item()) + 0.3

    # Respects valid_* mask (invalid rows with garbage do not poison covariance)
    h1_bad = h1.clone()
    h1_bad[0] = float("nan")
    vm_bad = vm.clone()
    vm_bad[0] = False
    cov_m, var_m = crit._cross_head_vicreg_loss([("mulan", h1_bad, vm_bad), ("clap2", h2_indep, vm)])
    assert torch.isfinite(cov_m) and torch.isfinite(var_m)


# ---------------------------------------------------------------------------
# 6. 2-Chunk-Per-Track Sampler & Intra-Track Consistency Loss (`F4`)
# ---------------------------------------------------------------------------


def test_paired_chunk_sampler_collate_and_consistency_loss(tmp_path: Path):
    # Odd batch size must fail closed
    with pytest.raises(ValueError, match="even"):
        PairedChunkStage1BatchSampler(["t0", "t0", "t1", "t1"], batch_size=3)

    # Mix of 3-chunk, 2-chunk, and 1-chunk tracks
    shard_dir = tmp_path / "shards"
    stems = [
        "trkA_c0", "trkA_c1", "trkA_c2",
        "trkB_c0", "trkB_c1",
        "trkC_c0", "trkC_c1",
        "trkSingle_c1",
    ]
    tids = ["trkA", "trkA", "trkA", "trkB", "trkB", "trkC", "trkC", "trkSingle"]
    _write_mock_teacher_shard(shard_dir, stems=stems, track_ids=tids)
    idx = Wave3TeacherShardIndex(shard_dir)

    # Mock frontend cache via minimal dummy audio_store wrapper? Use TarAudioOffsetIndex or synthetic dataset test:
    sampler = PairedChunkStage1BatchSampler(idx.track_keys, batch_size=8, seed=7)
    assert sampler.n_multi_chunk_tracks == 3
    assert sampler.n_single_chunk_tracks == 1

    # State dict determinism
    st = sampler.state_dict()
    batch1 = next(iter(sampler))
    sampler2 = PairedChunkStage1BatchSampler(idx.track_keys, batch_size=8, seed=99)
    sampler2.load_state_dict(st)
    batch2 = next(iter(sampler2))
    assert batch1 == batch2
    assert len(batch1) == 8

    # Collate emits static pair_valid (B//2,) and same_track_mask (B, B)
    tk_to_gid = {k: i for i, k in enumerate(dict.fromkeys(idx.track_keys))}
    fake_items = []
    for pos in batch1:
        t = idx.fetch_item_tensors(pos)
        t["_pair_track_group_id"] = torch.tensor(tk_to_gid[idx.track_keys[pos]], dtype=torch.int64)
        t["_pair_chunk_pos_id"] = torch.tensor(pos, dtype=torch.int64)
        fake_items.append((torch.zeros(2, 16), t))
    _, collated = collate_stage1_paired_chunks(fake_items)
    assert tuple(collated["pair_valid"].shape) == (4,)
    assert tuple(collated["same_track_mask"].shape) == (8, 8)
    # Every adjacent pair (2k, 2k+1) has same_track_mask True; 1-chunk track has pair_valid False
    for k in range(4):
        p_a, p_b = batch1[2 * k], batch1[2 * k + 1]
        assert bool(collated["same_track_mask"][2 * k, 2 * k + 1].item()) is True
        if idx.track_keys[p_a] == "trkSingle":
            assert p_a == p_b
            assert bool(collated["pair_valid"][k].item()) is False
        else:
            assert p_a != p_b
            assert idx.track_keys[p_a] == idx.track_keys[p_b]
            assert bool(collated["pair_valid"][k].item()) is True

    # Chunk consistency loss math: exact match == 0, jitter > 0, collapse > 0, pair_valid=False == 0
    crit = EncoderV2Stage1Loss(chunk_consistency_weight=1.0)
    g = torch.Generator().manual_seed(55)
    t_a = F.normalize(torch.randn(4, 32, generator=g), dim=-1)
    t_b = F.normalize(t_a + 0.15 * torch.randn(4, 32, generator=g), dim=-1)
    T = torch.stack([t_a, t_b], dim=1).reshape(8, 32)
    vm = torch.ones(8, dtype=torch.bool)
    pv = torch.ones(4, dtype=torch.bool)

    l_match, act_m = crit._chunk_consistency_loss(T.clone(), T, vm, pv)
    assert float(act_m.item()) == 1.0 and float(l_match.item()) < 1e-5

    # 4.55x excess jitter -> large spread penalty + delta MSE, grad shrinks spread
    s_b_jit = F.normalize(t_a + 1.2 * torch.randn(4, 32, generator=g), dim=-1)
    S_jit = torch.stack([t_a.clone(), s_b_jit], dim=1).reshape(8, 32).detach().requires_grad_(True)
    l_jit, _ = crit._chunk_consistency_loss(S_jit, T, vm, pv)
    assert float(l_jit.item()) > 0.5
    l_jit.backward()
    assert torch.isfinite(S_jit.grad).all()
    S_next = F.normalize(S_jit.detach() - 0.1 * S_jit.grad, dim=-1)
    dist_before = (S_jit.detach()[0::2] - S_jit.detach()[1::2]).norm(dim=-1).mean().item()
    dist_after = (S_next[0::2] - S_next[1::2]).norm(dim=-1).mean().item()
    assert dist_after < dist_before

    # Collapse to 0 (s_a == s_b while t_a != t_b) is STILL penalized by delta MSE
    S_col = torch.stack([t_a, t_a], dim=1).reshape(8, 32)
    l_col, _ = crit._chunk_consistency_loss(S_col, T, vm, pv)
    assert float(l_col.item()) > 1e-3

    # pair_valid=False (1-chunk tracks) yields exact 0 loss and 0 grad
    S_z = S_jit.detach().clone().requires_grad_(True)
    l_z, act_z = crit._chunk_consistency_loss(S_z, T, vm, torch.zeros(4, dtype=torch.bool))
    assert float(l_z.item()) == 0.0 and float(act_z.item()) == 0.0

    # Invalid teacher row with NaN -> finite loss & finite grads
    T_nan = T.clone()
    T_nan[0] = float("nan")
    vm_nan = vm.clone()
    vm_nan[0] = False
    S_n = S_jit.detach().clone().requires_grad_(True)
    l_n, _ = crit._chunk_consistency_loss(S_n, T_nan, vm_nan, pv)
    assert torch.isfinite(l_n)
    l_n.backward()
    assert torch.isfinite(S_n.grad).all()
    assert float(S_n.grad[0].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 7. Zero Dynamo Graph Breaks (`torch._dynamo.explain`) & `v2.3.1-polish` Preset
# ---------------------------------------------------------------------------


def test_zero_dynamo_graph_breaks_stage1_all_geometry_losses_enabled():
    torch._dynamo.reset()
    model = EncoderV2Base(_tiny_cfg(use_clap2_l_head=True, clap2_l_dim=64)).train()
    crit = EncoderV2Stage1Loss(
        w_clap2_l=3.0,
        weight_floors={"mulan": 3.3, "clap2": 3.3, "clap2_l": 3.0},
        log_var_upper_bounds={"mulan": -0.10, "clap2": -0.10, "clap2_l": -0.10},
        rel_cos_weight=0.25,
        koleo_weight=0.05,
        rel_kl_weight=0.50,
        rel_kl_temp=0.1,
        cross_head_cov_weight=0.04,
        vicreg_var_weight=0.10,
        vicreg_var_gamma=1.0,
        chunk_consistency_weight=0.50,
        chunk_consistency_heads=("mulan", "clap2", "clap2_l", "mert"),
    ).train()

    # Include CompiledTeacherWhitener with clap2_l & H9 loudness_norm_mask inside compiled graph
    w = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, drop_pc1=False)
    rng = np.random.default_rng(7)
    loud = rng.normal(-0.5, 0.2, size=32)
    norm_mask = np.array([i % 2 == 0 for i in range(32)], dtype=bool)
    for k, d in (("mulan", 64), ("clap2_mid", 64), ("clap2", 64), ("clap2_l", 64), ("mert_ep_alf", 64)):
        w.fit_key(k, rng.standard_normal((32, d)).astype(np.float32), loudness=loud, loudness_norm_mask=norm_mask)
    cw = CompiledTeacherWhitener(w)

    fwd_loss = Stage1ForwardLossModule(model, crit, teacher_whitener=cw)
    feats, aux = _dummy_feats_aux(model, batch_size=6, n_frames=120)
    targets = _make_stage1_targets(6, d_c2l=64, include_clap2_l=True, include_paired=True)

    # First verify eager forward+backward is finite & logs all new metrics
    out = model.forward_features(feats, aux, return_teacher=True, include_cf=False)
    loss_eager, metrics = crit(out, cw(targets), return_metrics=True)
    assert torch.isfinite(loss_eager)
    for mk in (
        "loss_clap2_l",
        "loss_koleo",
        "loss_rel_kl",
        "loss_rel_kl_clap2_l",
        "loss_cross_head_cov",
        "loss_vicreg_var",
        "loss_chunk_consistency",
    ):
        assert mk in metrics and math.isfinite(metrics[mk]), f"Missing/non-finite metric {mk}"
    loss_eager.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for n, p in model.named_parameters() if not n.startswith("cf_branch.") and n != "trajectory_delta.0.weight" and not n.startswith("trajectory_delta."))

    # Verify ZERO Dynamo graph breaks across full whitener + model + all #626 losses!
    explanation = torch._dynamo.explain(fwd_loss)(feats, aux, targets)
    assert explanation.graph_break_count == 0, (
        f"Expected 0 Dynamo graph breaks, got {explanation.graph_break_count}: {explanation.break_reasons}"
    )
    assert explanation.graph_count == 1


def test_v231_polish_preset_and_cli_wiring():
    tcfg = TrainV2Config.v231_polish_defaults()
    assert tcfg.arch_preset == "v2.3.1-polish"
    assert tcfg.use_clap2_l_head is True
    assert tcfg.clap2_l_dim == 960
    assert tcfg.whitener_use_loudness_norm_mask is True
    assert tcfg.stage1_w_clap2_l > 0.0
    assert tcfg.stage1_koleo_weight > 0.0
    assert tcfg.stage1_rel_kl_weight > 0.0
    assert tcfg.stage1_cross_head_cov_weight > 0.0
    assert tcfg.stage1_vicreg_var_weight > 0.0
    assert tcfg.stage1_chunks_per_track == 2
    assert tcfg.stage1_chunk_consistency_weight > 0.0
    assert tcfg.new_head_lr_mult == 5.0
    assert tcfg.warmstart_freeze_trunk_steps == 500
    assert tcfg.cf_dim == 512

    args = parse_args([
        "--arch-preset", "v2.3.1-polish",
        "--init-from-stage1", "/tmp/v23_stage1.pt",
        "--stage1-chunks-per-track", "2",
        "--new-head-lr-mult", "5.0",
        "--warmstart-freeze-trunk-steps", "500",
    ])
    parsed_cfg = _train_cfg_from_args(args)
    assert parsed_cfg.arch_preset == "v2.3.1-polish"
    assert parsed_cfg.init_from_stage1 == "/tmp/v23_stage1.pt"
    assert parsed_cfg.init_from_stage1_use_ema is True
    assert parsed_cfg.use_clap2_l_head is True
    assert parsed_cfg.stage1_chunks_per_track == 2
    assert parsed_cfg.whitener_use_loudness_norm_mask is True

    # Reject combining --resume-from and --init-from-stage1
    with pytest.raises(ValueError, match="Cannot combine"):
        TrainV2Config.v231_polish_defaults(resume_from="/tmp/a.pt", init_from_stage1="/tmp/b.pt")

    # build_model_from_train_cfg honors use_clap2_l_head
    small_cfg = TrainV2Config.v231_polish_defaults(arch_preset=None, model_preset=None)
    m_pol = build_model_from_train_cfg(
        small_cfg, model_cfg=_tiny_cfg(use_clap2_l_head=False, cf_dim=512, mrl_dims=(64, 128, 256, 512))
    )
    assert m_pol.cfg.use_clap2_l_head is True
    assert m_pol.clap2_l_head is not None


# ---------------------------------------------------------------------------
# 8. Standalone `scripts/extract_clap2_l_catalog.py` CPU Mock Pipeline
# ---------------------------------------------------------------------------


class _MockClap2LModel:
    def __init__(self, dim: int = CLAP2_L_DIM, *, inject_nan: bool = False):
        self.dim = dim
        self.inject_nan = inject_nan
        self.calls = 0

    def encode_audio(self, batch: dict[str, torch.Tensor], normalize: bool = True) -> torch.Tensor:
        self.calls += 1
        x = batch["wav"]  # (B, L)
        # Deterministic linear-ish projection from waveform summary -> 960-d
        g = torch.Generator().manual_seed(17)
        proj = torch.randn(x.shape[1], self.dim, generator=g)
        out = x @ proj
        if normalize:
            out = F.normalize(out, dim=-1)
        if self.inject_nan:
            out[0, 0] = float("nan")
        return out


class _MockHfApi:
    def __init__(self):
        self.uploaded: list[tuple[str, str]] = []

    def upload_file(self, *, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str) -> None:
        self.uploaded.append((path_in_repo, repo_id))


def test_extract_clap2_l_catalog_mock_pipeline_gate_resume_and_zero_leakage(tmp_path: Path):
    # 1. Exact Wave-3+4 3-chunk offsets on 30s audio (chunk_s=15.0 -> 0.0, 7.5, 15.0)
    wav30 = np.sin(np.linspace(0, 100, 30 * CLAP2_SAMPLE_RATE, dtype=np.float32))
    offsets = compute_wave_3chunk_offsets(wav30, sr=CLAP2_SAMPLE_RATE, chunk_s=15.0)
    assert offsets == [0.0, 7.5, 15.0]

    def _mock_preproc(inp: tuple[torch.Tensor, int]) -> dict[str, torch.Tensor]:
        w, _sr = inp
        # Downsample sharply to keep CPU mock instant
        return {"wav": w.squeeze(0)[::1600].float()}

    # 2. Pre-launch throughput gate PASS & fail-closed checks
    mock_model = _MockClap2LModel(dim=CLAP2_L_DIM)
    gate = run_clap2_l_throughput_gate(
        mock_model,
        _mock_preproc,
        device=torch.device("cpu"),
        batch_size=4,
        chunk_s=15.0,
        n_chunks_per_track=3,
        max_ms_per_track=5000.0,
    )
    assert gate["passed"] is True and gate["dim"] == CLAP2_L_DIM

    with pytest.raises(ThroughputGateError, match="non-finite"):
        run_clap2_l_throughput_gate(
            _MockClap2LModel(dim=CLAP2_L_DIM, inject_nan=True),
            _mock_preproc,
            device=torch.device("cpu"),
            batch_size=2,
            chunk_s=15.0,
            max_ms_per_track=5000.0,
        )

    with pytest.raises(ThroughputGateError, match="shape mismatch"):
        run_clap2_l_throughput_gate(
            _MockClap2LModel(dim=512),
            _mock_preproc,
            device=torch.device("cpu"),
            batch_size=2,
            chunk_s=15.0,
            max_ms_per_track=5000.0,
        )

    with pytest.raises(ThroughputGateError, match="throughput gate FAILED"):
        run_clap2_l_throughput_gate(
            _MockClap2LModel(dim=CLAP2_L_DIM),
            _mock_preproc,
            device=torch.device("cpu"),
            batch_size=2,
            chunk_s=15.0,
            max_ms_per_track=1e-9,
        )

    # 3. Manifest + blocklist zero-leakage check
    manifest_p = tmp_path / "manifest.jsonl"
    tracks = [
        {"track_key": f"tk_{i:03d}", "track_id": f"tk_{i:03d}", "stem": f"tk_{i:03d}", "pack": "wave3_pack", "artist": f"Art{i}", "title": f"Song{i}"}
        for i in range(6)
    ]
    manifest_p.write_text("\n".join(json.dumps(r) for r in tracks) + "\n", encoding="utf-8")

    bad_bl = tmp_path / "bad_bl.json"
    bad_bl.write_text(json.dumps({"blocked_artists": ["Art2"]}), encoding="utf-8")
    with pytest.raises(ZeroLeakageViolationError):
        run_clap2_l_catalog_extraction(
            Clap2LCatalogConfig(
                manifest_paths=(str(manifest_p),),
                audio_roots=(str(tmp_path),),
                out_dir=str(tmp_path / "out_leak"),
                blocklist_paths=(str(bad_bl),),
                device="cpu",
                batch_size=2,
                shard_size=6,
                max_ms_per_track=5000.0,
            ),
            model=_MockClap2LModel(),
            clap_preproc=_mock_preproc,
            audio_decoder=lambda _r: wav30,
        )

    # 4. End-to-end extraction -> fp16 shards -> mock incremental HF upload -> resume skips all shards -> attaches cleanly to Wave3TeacherShardIndex!
    clean_bl = tmp_path / "clean_bl.json"
    clean_bl.write_text(json.dumps({"blocked_artists": ["EvalOnlyArtist999"]}), encoding="utf-8")
    out_dir = tmp_path / "clap2_l_out"
    hf_api = _MockHfApi()
    m_ext = _MockClap2LModel()
    cfg = Clap2LCatalogConfig(
        manifest_paths=(str(manifest_p),),
        audio_roots=(str(tmp_path),),
        out_dir=str(out_dir),
        blocklist_paths=(str(clean_bl),),
        chunk_s=15.0,
        chunk_indices=(0, 1, 2),
        batch_size=4,
        shard_size=9,  # 3 tracks * 3 chunks = 9 rows -> 2 shards total
        device="cpu",
        max_ms_per_track=5000.0,
        push_to_hf=True,
        resume=True,
    )
    res1 = run_clap2_l_catalog_extraction(
        cfg,
        model=m_ext,
        clap_preproc=_mock_preproc,
        audio_decoder=lambda r: wav30 * (0.2 + 0.05 * int(r["track_key"].split("_")[1])),
        hf_api=hf_api,
    )
    assert res1["n_tracks"] == 6
    assert res1["total_rows"] == 18
    assert res1["total_valid_rows"] == 18
    assert len(res1["shards_written"]) == 2
    assert len(res1["shards_resumed"]) == 0
    assert len(hf_api.uploaded) == 4  # 2 shards * (.npz + .json)

    # Verify fp16 storage
    with np.load(out_dir / "clap2_l_shard_0000.npz", allow_pickle=False) as d0:
        assert d0["clap2_l"].dtype == np.float16
        assert d0["clap2_l"].shape == (9, CLAP2_L_DIM)
        assert np.all(d0["valid_clap2_l"])

    # Resume run skips both completed shards without calling encoder beyond the 1-batch gate
    m_res = _MockClap2LModel()
    hf_api2 = _MockHfApi()
    res2 = run_clap2_l_catalog_extraction(
        cfg, model=m_res, clap_preproc=_mock_preproc, audio_decoder=lambda _r: wav30, hf_api=hf_api2
    )
    assert len(res2["shards_written"]) == 0
    assert len(res2["shards_resumed"]) == 2
    assert len(hf_api2.uploaded) == 0
    assert m_res.calls == 2  # only warmup + timed gate batch

    # Attach produced sidecar shards directly to Wave3TeacherShardIndex!
    main_dir = tmp_path / "main_3chunk"
    main_stems = [f"tk_{i:03d}_c{c}" for i in range(6) for c in (0, 1, 2)]
    main_tids = [f"tk_{i:03d}" for i in range(6) for _ in (0, 1, 2)]
    _write_mock_teacher_shard(main_dir, stems=main_stems, track_ids=main_tids)
    joined = Wave3TeacherShardIndex(main_dir, clap2_l_sidecar_dirs=out_dir, require_full_clap2_l_coverage=True)
    assert joined.clap2_l_sidecar_stats["n_matched"] == 18
    assert joined.clap2_l_sidecar_stats["n_valid"] == 18


# ---------------------------------------------------------------------------
# 9. Gate Regression Tests (Subsplit Paired Targets, Resume Parity,
#    open_clip Unwrap + 45s 30s-Cap Parity, Clean Frozen-Trunk Moments)
# ---------------------------------------------------------------------------


def test_paired_subsplit_and_deterministic_resume_step_parity():
    torch.manual_seed(31)
    B = 8
    model = EncoderV2Base(_tiny_cfg(use_clap2_l_head=True, clap2_l_dim=96))
    feats_all, aux_all = _dummy_feats_aux(model, batch_size=B)
    # Construct 8 dataset-like items: 3 paired 2-chunk tracks + 1 single-chunk track repeated
    group_ids = [10, 10, 20, 20, 30, 30, 40, 40]
    pos_ids = [0, 1, 2, 3, 4, 5, 6, 6]
    items: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    for i in range(B):
        x_it = {
            "feats": feats_all[i],
            "aux_stats": aux_all[i],
        }
        t_it = {
            "mulan": F.normalize(torch.randn(64), dim=-1),
            "clap2_mid": F.normalize(torch.randn(64), dim=-1),
            "clap2_l": F.normalize(torch.randn(96), dim=-1),
            "mert_ep_alf": F.normalize(torch.randn(64), dim=-1),
            "stream_compact": F.normalize(torch.randn(32), dim=-1),
            "valid_mulan": torch.tensor(True),
            "valid_clap2": torch.tensor(True),
            "valid_clap2_l": torch.tensor(True),
            "valid_mert": torch.tensor(True),
            "valid_stream_compact": torch.tensor(True),
            "_pair_track_group_id": torch.tensor(group_ids[i], dtype=torch.int64),
            "_pair_chunk_pos_id": torch.tensor(pos_ids[i], dtype=torch.int64),
        }
        items.append((x_it, t_it))

    # 1. Parity between main DataLoader collate and deterministic resume batch assembly
    x_main, tgt_main = collate_stage1_paired_chunks(items)
    x_res, tgt_res = assemble_stage1_resume_batch(
        items,
        device=torch.device("cpu"),
        defer_u8_dequant=False,
        use_paired_chunks=True,
    )
    assert set(tgt_res.keys()) == set(tgt_main.keys())
    assert "_pair_track_group_id" not in tgt_res and "_pair_chunk_pos_id" not in tgt_res
    assert "same_track_mask" in tgt_res and "pair_valid" in tgt_res
    assert tgt_res["same_track_mask"].shape == (B, B)
    assert tgt_res["pair_valid"].shape == (B // 2,)
    assert torch.equal(tgt_res["same_track_mask"], tgt_main["same_track_mask"])
    assert torch.equal(tgt_res["pair_valid"], tgt_main["pair_valid"])
    assert tgt_res["pair_valid"].tolist() == [True, True, True, False]
    assert torch.allclose(x_res["feats"], x_main["feats"])
    assert torch.allclose(x_res["aux_stats"], x_main["aux_stats"])

    # 2. tail_subsplit=2 slicing preserves 2D same_track_mask (4, 4) and pair_valid (2,)
    sub0 = slice_stage1_targets_subbatch(tgt_res, 0, 4, chunks_per_track=2)
    sub1 = slice_stage1_targets_subbatch(tgt_res, 4, 8, chunks_per_track=2)
    assert sub0["same_track_mask"].shape == (4, 4)
    assert sub1["same_track_mask"].shape == (4, 4)
    assert torch.equal(sub0["same_track_mask"], tgt_res["same_track_mask"][0:4, 0:4])
    assert torch.equal(sub1["same_track_mask"], tgt_res["same_track_mask"][4:8, 4:8])
    assert sub0["pair_valid"].shape == (2,) and sub0["pair_valid"].tolist() == [True, True]
    assert sub1["pair_valid"].shape == (2,) and sub1["pair_valid"].tolist() == [True, False]
    assert sub0["mulan"].shape == (4, 64) and sub1["clap2_l"].shape == (4, 96)

    # 3. Fail-closed ValueError on odd sub-batch boundaries/size or malformed same_track_mask
    with pytest.raises(ValueError, match="even sub-batch"):
        slice_stage1_targets_subbatch(tgt_res, 0, 3, chunks_per_track=2)
    with pytest.raises(ValueError, match="even sub-batch"):
        slice_stage1_targets_subbatch(tgt_res, 1, 5, chunks_per_track=2)
    bad_tgt = dict(tgt_res)
    bad_tgt["same_track_mask"] = torch.zeros(B, B - 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="square"):
        slice_stage1_targets_subbatch(bad_tgt, 0, 4, chunks_per_track=2)

    # 4. End-to-end CompiledSingleGraphStage1Step across tail_subsplit=2 microbatches with all #626 losses
    crit = EncoderV2Stage1Loss(
        w_clap2_l=1.0,
        koleo_weight=0.05,
        rel_kl_weight=0.1,
        cross_head_cov_weight=0.04,
        vicreg_var_weight=0.04,
        chunk_consistency_weight=0.1,
    )
    opt = build_v2_adamw(model, crit, lr=1e-3, weight_decay=0.01, stage="stage1", exclude_cf_in_stage1=True)
    ema = UnwrappedModelEMA(model, decay=0.99)
    pb = CompiledPostBackwardStep(opt, model, ema=ema, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend=None)
    fwd_loss = Stage1ForwardLossModule(model, crit)
    sg = CompiledSingleGraphStage1Step(fwd_loss, pb, compile_backend=None)
    for sb_i, (s0, s1) in enumerate(((0, 4), (4, 8))):
        sg.run_microbatch(
            feats=x_res["feats"][s0:s1].contiguous(),
            aux_stats=x_res["aux_stats"][s0:s1].contiguous(),
            targets=slice_stage1_targets_subbatch(tgt_res, s0, s1, chunks_per_track=2),
            is_first=(sb_i == 0),
            loss_scale=0.5,
        )
    res_step = sg.step_optimizer(loss_scale=0.5, ema=ema, return_metrics=True, error_if_nonfinite=True)
    assert math.isfinite(res_step["loss_total"])
    assert math.isfinite(res_step["grad_norm"]) and res_step["grad_norm"] > 0.0


def test_clap2_l_open_clip_unwrap_and_45s_audio_max_s_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Verify open_clip callable-factory unwrap (0-arg factory -> actual preprocessor)
    #    AND direct 1-arg preprocessor fallback (TypeError -> returned directly)
    class _DummyClapModel:
        def __init__(self):
            self.was_eval = False
            self.moved_to = None

        def eval(self):
            self.was_eval = True
            return self

        def to(self, dev):
            self.moved_to = dev
            return self

    def _real_preproc(audio_sr: tuple[torch.Tensor, int]) -> dict[str, torch.Tensor]:
        w, _sr = audio_sr
        return {"wav": w.squeeze(0)[::1600].float()}

    # Case A: open_clip returns 0-arg factory returning `_real_preproc`
    fake_oc_factory = types.ModuleType("open_clip")
    fake_oc_factory.create_model_from_pretrained = lambda _hub: (_DummyClapModel(), lambda: _real_preproc)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "open_clip", fake_oc_factory)
    m_a, pre_a = load_clap2_l_model(torch.device("cpu"))
    assert m_a.was_eval and m_a.moved_to == torch.device("cpu")
    assert pre_a is _real_preproc
    out_a = pre_a((torch.ones(1, 3200), CLAP2_SAMPLE_RATE))
    assert "wav" in out_a and out_a["wav"].shape == (2,)

    # Case B: open_clip returns already-instantiated 1-arg preprocessor
    fake_oc_direct = types.ModuleType("open_clip")
    fake_oc_direct.create_model_from_pretrained = lambda _hub: (_DummyClapModel(), _real_preproc)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "open_clip", fake_oc_direct)
    m_b, pre_b = load_clap2_l_model(torch.device("cpu"))
    assert m_b.was_eval
    assert pre_b is _real_preproc

    # 2. Verify 45.0s audio is capped at 30.0s -> exact [0.0, 7.5, 15.0] offsets (NOT [0.0, 15.0, 30.0]!)
    n_45s = 45 * CLAP2_SAMPLE_RATE
    t = np.linspace(0.0, 45.0, n_45s, dtype=np.float32)
    wav45 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # Direct `slice_and_normalize_chunks_32k` on 45s float32 waveform
    pieces = slice_and_normalize_chunks_32k(wav45, chunk_s=15.0, chunk_indices=(0, 1, 2))
    assert [off for _ci, off, _w, _ok in pieces] == [0.0, 7.5, 15.0]
    assert all(ok for _ci, _off, _w, ok in pieces)

    # Real 45s WAV file on disk decoded via default `_default_decoder` in `run_clap2_l_catalog_extraction`
    wav_path = tmp_path / "track_45s.wav"
    pcm16 = np.clip(wav45 * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(CLAP2_SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    decoded = decode_audio_bytes_mono_32k(wav_path.read_bytes(), max_s=30.0)
    assert len(decoded) == 30 * CLAP2_SAMPLE_RATE

    manifest_p = tmp_path / "manifest_45s.jsonl"
    manifest_p.write_text(
        json.dumps(
            {
                "track_key": "tk_45s",
                "track_id": "tk_45s",
                "stem": "tk_45s",
                "pack": "wave4_pack",
                "audio_path": str(wav_path),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_45s"
    res = run_clap2_l_catalog_extraction(
        Clap2LCatalogConfig(
            manifest_paths=(str(manifest_p),),
            audio_roots=(str(tmp_path),),
            out_dir=str(out_dir),
            chunk_s=15.0,
            chunk_indices=(0, 1, 2),
            batch_size=3,
            shard_size=3,
            device="cpu",
            max_ms_per_track=5000.0,
        ),
        model=_MockClap2LModel(dim=CLAP2_L_DIM),
        clap_preproc=_real_preproc,
        audio_decoder=None,  # exercises `_default_decoder` with `max_s=30.0`!
    )
    assert res["total_rows"] == 3 and res["total_valid_rows"] == 3
    with np.load(out_dir / "clap2_l_shard_0000.npz", allow_pickle=False) as d:
        assert d["offset_s"].tolist() == [0.0, 7.5, 15.0]
        assert np.all(d["valid_clap2_l"])


def test_warmstart_freeze_trunk_clean_moments_compiled_and_eager_zero_dynamo_breaks():
    torch.manual_seed(43)
    B = 4
    probe_m = EncoderV2Base(_tiny_cfg(use_clap2_l_head=True, clap2_l_dim=96))
    feats, aux = _dummy_feats_aux(probe_m, batch_size=B)
    targets = {
        "mulan": F.normalize(torch.randn(B, 64), dim=-1),
        "clap2_mid": F.normalize(torch.randn(B, 64), dim=-1),
        "clap2_l": F.normalize(torch.randn(B, 96), dim=-1),
        "mert_ep_alf": F.normalize(torch.randn(B, 64), dim=-1),
        "valid_mulan": torch.ones(B, dtype=torch.bool),
        "valid_clap2": torch.ones(B, dtype=torch.bool),
        "valid_clap2_l": torch.ones(B, dtype=torch.bool),
        "valid_mert": torch.ones(B, dtype=torch.bool),
    }

    def _make_setup():
        torch.manual_seed(43)
        m = EncoderV2Base(_tiny_cfg(use_clap2_l_head=True, clap2_l_dim=96))
        c = EncoderV2Stage1Loss(w_clap2_l=1.0)
        opt = build_v2_adamw(
            m,
            c,
            lr=1e-3,
            weight_decay=0.05,
            stage="stage1",
            exclude_cf_in_stage1=True,
            separate_new_head_groups=True,
            new_head_lr_mult=5.0,
        )
        sched = build_stage1_warmstart_cosine_scheduler(
            opt,
            warmup_steps=2,
            total_steps=10,
            freeze_trunk_steps=3,
            min_lr_ratio=0.1,
        )
        ema = UnwrappedModelEMA(m, decay=0.99)
        trunk_params = [p for g in opt.param_groups if not g.get("is_new_head", False) for p in g["params"]]
        new_head_params = [p for g in opt.param_groups if g.get("is_new_head", False) for p in g["params"]]
        assert trunk_params and new_head_params
        return m, c, opt, sched, ema, trunk_params, new_head_params

    # --- Part A: CompiledPostBackwardStep (0 host syncs, 0 Dynamo graph breaks) ---
    m_c, c_c, opt_c, sched_c, ema_c, trunk_c, head_c = _make_setup()
    pb = CompiledPostBackwardStep(
        opt_c,
        m_c,
        ema=ema_c,
        grad_clip=1.0,
        skip_ema_prefixes=("cf_branch.",),
        compile_backend=None,
    )
    trunk_snap_c = [p.detach().clone() for p in trunk_c]
    head_snap_c = [p.detach().clone() for p in head_c]

    for step in range(3):
        opt_c.zero_grad(set_to_none=True)
        out = m_c(feats=feats, aux_stats=aux, return_teacher=True, include_cf=False)
        loss, _ = c_c(out, targets, return_metrics=False)
        loss.backward()
        # Verify trunk really receives non-zero gradients during warmup (static graph!)
        assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in trunk_c)
        res_pb = pb.step()
        assert res_pb is not None
        sched_c.step()

    pb.sync_optimizer_state_steps()
    # Frozen trunk: bitwise identical weights, clean exp_avg == 0, exp_avg_sq == 0, step == 0!
    for p, p0 in zip(trunk_c, trunk_snap_c, strict=True):
        assert torch.equal(p.detach(), p0)
        st = opt_c.state.get(p)
        if st is not None:
            assert float(st["step"].item() if isinstance(st["step"], torch.Tensor) else st["step"]) == 0.0
            assert torch.all(st["exp_avg"] == 0.0)
            assert torch.all(st["exp_avg_sq"] == 0.0)

    # New clap2_l head: actively updated with step == 3 and non-zero moments!
    assert any(not torch.equal(p.detach(), p0) for p, p0 in zip(head_c, head_snap_c, strict=True))
    for p in head_c:
        st = opt_c.state[p]
        assert float(st["step"].item() if isinstance(st["step"], torch.Tensor) else st["step"]) == 3.0
        assert float(st["exp_avg_sq"].abs().max()) > 0.0

    # Verify ZERO Dynamo graph breaks on CompiledPostBackwardStep's fused AdamW+EMA core!
    grads_pg = [[p.grad if p.grad is not None else torch.zeros_like(p) for p in sp["params"]] for sp in pb._group_specs]
    params_pg = [sp["params"] for sp in pb._group_specs]
    ea_pg = [sp["exp_avgs"] for sp in pb._group_specs]
    eas_pg = [sp["exp_avg_sqs"] for sp in pb._group_specs]
    st_ts = [sp["step_t"] for sp in pb._group_specs]
    lr_vec = pb._refresh_lr_device()
    expl = torch._dynamo.explain(pb._step_explicit_fn)(
        grads_pg, params_pg, ea_pg, eas_pg, pb._ema_dsts, lr_vec, st_ts, pb._ema_step_t
    )
    assert expl.graph_break_count == 0, (
        f"Expected 0 Dynamo graph breaks in CompiledPostBackwardStep, got {expl.graph_break_count}: {expl.break_reasons}"
    )
    assert expl.graph_count == 1

    # Unfrozen step (step == 3 -> trunk LR > 0): trunk now steps cleanly from step=0 -> step=1!
    m_c2, c_c2, opt_c2, sched_c2, ema_c2, trunk_c2, _head_c2 = _make_setup()
    pb2 = CompiledPostBackwardStep(
        opt_c2,
        m_c2,
        ema=ema_c2,
        grad_clip=1.0,
        skip_ema_prefixes=("cf_branch.",),
        compile_backend=None,
    )
    trunk_snap_c2 = [p.detach().clone() for p in trunk_c2]
    for _ in range(4):
        opt_c2.zero_grad(set_to_none=True)
        out = m_c2(feats=feats, aux_stats=aux, return_teacher=True, include_cf=False)
        loss, _ = c_c2(out, targets, return_metrics=False)
        loss.backward()
        assert pb2.step() is not None
        sched_c2.step()
    pb2.sync_optimizer_state_steps()
    assert any(not torch.equal(p.detach(), p0) for p, p0 in zip(trunk_c2, trunk_snap_c2, strict=True))
    trunk_steps = [
        float(opt_c2.state[p]["step"].item()) for p in trunk_c2 if p in opt_c2.state and "step" in opt_c2.state[p]
    ]
    assert trunk_steps and all(s == 1.0 for s in trunk_steps)

    # --- Part B: Eager `stage1_v2_train_step` (no post_bwd_step) ---
    m_e, c_e, opt_e, sched_e, ema_e, trunk_e, head_e = _make_setup()
    trunk_snap_e = [p.detach().clone() for p in trunk_e]
    head_snap_e = [p.detach().clone() for p in head_e]
    for _ in range(3):
        stage1_v2_train_step(
            m_e,
            c_e,
            opt_e,
            targets=targets,
            feats=feats,
            aux_stats=aux,
            scheduler=sched_e,
            ema=ema_e,
            grad_clip=1.0,
            return_metrics=True,
            error_if_nonfinite=True,
        )
    # Gradients are restored on trunk after eager step, weights untouched, and NO moments/step accumulated!
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in trunk_e)
    for p, p0 in zip(trunk_e, trunk_snap_e, strict=True):
        assert torch.equal(p.detach(), p0)
        st = opt_e.state.get(p)
        assert st is None or (
            float(st["step"].item() if isinstance(st["step"], torch.Tensor) else st["step"]) == 0.0
            and torch.all(st["exp_avg"] == 0.0)
            and torch.all(st["exp_avg_sq"] == 0.0)
        )
    assert any(not torch.equal(p.detach(), p0) for p, p0 in zip(head_e, head_snap_e, strict=True))
    for p in head_e:
        st = opt_e.state[p]
        assert float(st["step"].item() if isinstance(st["step"], torch.Tensor) else st["step"]) == 3.0
        assert float(st["exp_avg_sq"].abs().max()) > 0.0

    # Step 3 (first unfrozen step): trunk now starts cleanly at step == 1!
    stage1_v2_train_step(
        m_e,
        c_e,
        opt_e,
        targets=targets,
        feats=feats,
        aux_stats=aux,
        scheduler=sched_e,
        ema=ema_e,
        grad_clip=1.0,
        return_metrics=True,
        error_if_nonfinite=True,
    )
    assert any(not torch.equal(p.detach(), p0) for p, p0 in zip(trunk_e, trunk_snap_e, strict=True))
    trunk_steps_e = [
        float(opt_e.state[p]["step"].item()) for p in trunk_e if p in opt_e.state and "step" in opt_e.state[p]
    ]
    assert trunk_steps_e and all(s == 1.0 for s in trunk_steps_e)
