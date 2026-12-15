"""CPU-only unit tests for `encoder_v2.2` (`#596`) upgrades & `v2.1` backwards compatibility.

Covers:
  1. Legacy `v2.1` checkpoint (`stage2_final.pt`) `strict=True` load & parity.
  2. `v2.2` Stage-1 forward/backward finite in `fp32` and `bf16` (`include_cf=False` and `True`),
     plus `4M-8M` CF side-adapter parameter budget check at full `v22_base()` scale.
  3. All-4 teacher ZCA whitener + oblique loudness-PC removal (`|corr(emb, mix_db)| < 1e-5`
     on synthetic linear loudness confound; safe on rank-deficient, constant `mix_db`, and `NaN`).
  4. Input loudness & spectral-tilt EQ jitter + zero unjittered loudness leak through `aux_stats`
     into trunk representations + trunk-isolated `dynamics_16` gradients + branchless hygiene.
  5. Exact `0.0` acoustic head drift, `S1 vs S2` trunk invariance (`CKA == 1.0`), and zero non-CF
     gradients in Stage-2 with `cf_side_adapter=True` (both `fp32` and `bf16`).
  6. Frozen-trunk Stage-2 feature cache exact parity (`<= 1e-5` fp32 / `<= 1e-2` bf16) against
     live `model(feats, aux, include_cf=True)` and end-to-end cached Stage-2 training (`cpu`/`mmap`).
  7. Stage-1 `ema_state` loading into Stage-2 (matches `ema_state`, NOT raw `model_state`) and
     `CFOnlyModelEMA` bit-exact acoustic head preservation.
  8. `acoustic_mrl_emb` head shape/normalization/MRL loss + `v2_suite.py` extraction compatibility.
  9. Stage-2 held-out CF val split strict track/artist disjointness + `evaluate_stage2_cf_val` +
     `v2.2` Colab runner namespace isolation (`wave3_v22_checkpoints/`).
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from eigenrhythm.bench.v2_suite import (
    build_encoder_views,
    extract_catalog_embeddings_torch,
    load_encoder_checkpoint,
    verify_stage1_vs_stage2_non_forgetting,
)
from eigenrhythm.encoder_v2.distill import (
    ALL4_WHITENED_TEACHER_KEYS,
    CFOnlyModelEMA,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    Stage2CachedForwardLossModule,
    TeacherZCAWhitener,
    UnwrappedModelEMA,
    build_cosine_scheduler,
    build_v2_adamw,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_cached_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.model import (
    ONNX_V22_OUTPUT_NAMES,
    ONNX_V2_OUTPUT_NAMES,
    EncoderV2Base,
    EncoderV2BaseConfig,
    Stage2GatedCFSideAdapter,
    build_encoder_v22_base,
    build_encoder_v2_base,
)
from scripts.train_encoder_v2_colab import (
    TrainColabConfig,
    _build_remote_train_script,
    run_train_colab,
)
from scripts.w3_teacher_worker import ZeroLeakageViolationError, save_teacher_shard
from scripts.w3_train_worker import (
    WHITENED_TEACHER_KEYS_V22,
    AlignedStage2CFDataset,
    CachedStage2PairDataset,
    PreflightConfig,
    estimate_stage1_peak_vram_gb,
    select_optimal_batch_size,
    ShmOpusCache,
    TrainV2Config,
    Wave3TeacherShardIndex,
    apply_teacher_whitener_torch,
    evaluate_stage2_cf_val,
    extract_stage2_frozen_trunk_cache,
    fit_stage1_teacher_whitener,
    run_production_training,
    split_stage2_cf_train_val,
    verify_stage2_acoustic_invariance,
)


def _tiny_v22_cfg(
    *,
    with_acoustic_mrl_head: bool = True,
    cf_side_adapter: bool = True,
    isolate_dynamics_trunk: bool = True,
    with_teacher_heads: bool = True,
    chunk_samples: int = 48_000,
) -> EncoderV2BaseConfig:
    """Fast CPU-test `v2.2` config exercising exact `EncoderV2Base` codepaths."""
    return EncoderV2BaseConfig(
        tier="base",
        arch_version="v2.2-w3-base",
        chunk_samples=chunk_samples,
        d_model=64,
        n_early_layers=1,
        n_layers=4,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=4,
        use_qk_norm=True,
        drop_ratio=0.40,
        compact_dim=32,
        mulan_dim=64,
        clap2_dim=64,
        mert_dim=64,
        cf_dim=256,
        cf_adapter_layers=1,
        cf_adapter_rank=16,
        with_acoustic_mrl_head=with_acoustic_mrl_head,
        acoustic_mrl_dim=256,
        cf_side_adapter=cf_side_adapter,
        cf_side_adapter_layers=4,
        cf_side_adapter_dim=48,
        cf_side_adapter_ffn_dim=96,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=4,
        isolate_dynamics_trunk=isolate_dynamics_trunk,
        teacher_omar_dim=64,
        teacher_mert_dim=64,
        teacher_clap2_mid_dim=64,
        svd_dim=32,
        dropout=0.0,
        with_teacher_heads=with_teacher_heads,
    )


def _make_targets(cfg: EncoderV2BaseConfig, B: int, seed: int = 13) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "mulan": torch.randn(B, cfg.mulan_dim, generator=g),
        "clap2_mid": torch.randn(B, cfg.teacher_clap2_mid_dim, generator=g),
        "clap2": torch.randn(B, cfg.clap2_dim, generator=g),
        "mert_ep_alf": torch.randn(B, cfg.teacher_mert_dim, generator=g),
        "mert_groups": torch.randn(B, cfg.teacher_mert_groups, cfg.teacher_mert_dim, generator=g),
        "omar_mix_k": torch.randn(B, cfg.temporal_k, cfg.teacher_omar_dim, generator=g),
        "omar_mix_g": torch.randn(B, cfg.teacher_n_groups, cfg.teacher_omar_dim, generator=g),
        "omar_stems": torch.randn(B, 4, cfg.teacher_omar_dim, generator=g),
        "stem_active": torch.rand(B, cfg.temporal_k, 4, generator=g),
        "dynamics": torch.randn(B, cfg.dynamics_dim, generator=g),
        "valid_mulan": torch.ones(B, dtype=torch.bool),
        "valid_clap2": torch.ones(B, dtype=torch.bool),
        "valid_mert": torch.ones(B, dtype=torch.bool),
        "valid_omar_mix": torch.ones(B, dtype=torch.bool),
        "valid_omar_stems": torch.ones(B, dtype=torch.bool),
        "stem_valid_mask": torch.ones(B, 4, dtype=torch.bool),
        "valid_dynamics": torch.ones(B, dtype=torch.bool),
    }


def _make_synthetic_audio_tar(tmp_path: Path, stems: list[str], *, seconds: float = 2.0, sr: int = 24_000) -> Path:
    tar_path = tmp_path / "audio_00.tar"
    n_samples = int(seconds * sr)
    t = np.linspace(0.0, seconds, n_samples, endpoint=False, dtype=np.float32)
    with tarfile.open(tar_path, "w") as tf:
        for i, st in enumerate(stems):
            freq = 180.0 + 35.0 * (i % 11)
            wav = np.stack([0.15 * np.sin(2.0 * np.pi * freq * t), 0.12 * np.cos(2.0 * np.pi * (freq * 1.25) * t)], axis=1)
            wav_p = tmp_path / f"{st}.wav"
            sf.write(str(wav_p), wav, sr, subtype="PCM_16")
            tf.add(wav_p, arcname=f"{st}.wav")
            wav_p.unlink()
    return tar_path


def _resolve_local_v21_ckpt() -> Path | None:
    candidates = [
        Path("data/wave3_v2_checkpoints/stage2_final.pt"),
        Path("/home/q/Development/Projects/music-discovery/data/wave3_v2_checkpoints/stage2_final.pt"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# 1. Legacy v2.1 Checkpoint Strict-Load & Parity
# ---------------------------------------------------------------------------


def test_v21_legacy_checkpoint_strict_load_and_parity():
    ckpt_path = _resolve_local_v21_ckpt()
    if ckpt_path is None:
        pytest.skip("Local data/wave3_v2_checkpoints/stage2_final.pt not present")

    # 1. Load with v2_suite auto-loader (strict=True, no teacher heads)
    model_serv, meta = load_encoder_checkpoint(ckpt_path, device="cpu", with_teacher_heads=False)
    assert isinstance(model_serv, EncoderV2Base)
    assert meta["family"] == "encoder_v2"
    assert model_serv.cfg.with_acoustic_mrl_head is False
    assert model_serv.cfg.cf_side_adapter is False
    assert model_serv.cfg.isolate_dynamics_trunk is False
    assert model_serv.acoustic_mrl_head is None

    # 2. Load raw state_dict directly with strict=True on default v2.1 config (with_teacher_heads=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_from_ckpt = EncoderV2BaseConfig.from_dict(ckpt["cfg"])
    model_full = EncoderV2Base(cfg_from_ckpt).eval()
    model_full.load_state_dict(ckpt["model_state"], strict=True)

    # 3. Verify bit-for-bit forward parity between full checkpoint and serving loader on deterministic input
    g = torch.Generator().manual_seed(7)
    feats = torch.randn(1, 240, 144, generator=g)
    aux = torch.randn(1, 144, 4, generator=g)
    with torch.no_grad():
        out_full = model_full.forward_features(feats, aux, return_teacher=False, include_cf=True)
        out_serv = model_serv.forward_features(feats, aux, return_teacher=False, include_cf=True)
    assert "acoustic_mrl_emb" not in out_full
    for k in ONNX_V2_OUTPUT_NAMES:
        assert k in out_full and torch.isfinite(out_full[k]).all()
        diff = float((out_full[k] - out_serv[k]).abs().max().item())
        assert diff == 0.0, f"Parity mismatch on {k}: {diff}"


# ---------------------------------------------------------------------------
# 2. v2.2 Base Budget & Stage-1 Forward/Backward Finite in fp32 & bf16
# ---------------------------------------------------------------------------


def test_v22_base_param_budget_and_config_preset():
    m21 = build_encoder_v2_base()
    m22 = build_encoder_v22_base()
    c21 = m21.count_parameters()
    c22 = m22.count_parameters()

    assert 115_000_000 <= c21["serving"] <= 135_000_000
    assert 115_000_000 <= c22["serving"] <= 135_000_000
    assert c22["frontend"] == 0
    # Higher-capacity Stage-2 CF side-adapter strictly in 4M-8M range
    assert 4_000_000 <= c22["cf_branch_serving"] <= 8_000_000, f"Unexpected cf_side_adapter params: {c22}"
    assert isinstance(m22.cf_branch, Stage2GatedCFSideAdapter)
    assert m22.acoustic_mrl_head is not None
    assert m22.cfg.arch_version == "v2.2-w3-base"
    # Round-trip to_dict / from_dict
    cfg_rt = EncoderV2BaseConfig.from_dict(m22.cfg.to_dict())
    assert cfg_rt == m22.cfg


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("include_cf", [False, True])
def test_v22_stage1_forward_backward_finite(dtype: torch.dtype, include_cf: bool):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss(
        dispersive_weight=0.05,
        mulan_dispersive_weight=0.08,
        clap2_dispersive_weight=0.06,
        acoustic_mrl_weight=1.5,
    )
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    targets = _make_targets(cfg, B=4, seed=21)

    with torch.amp.autocast(device_type="cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)):
        out = model(feats=feats, aux_stats=aux, return_teacher=True, include_cf=include_cf)
        loss, metrics = crit(out, targets, return_metrics=True)
        if include_cf:
            loss = loss + 0.05 * out["cf_emb"].float().square().mean()

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert ("cf_emb" in out) is include_cf
    assert "acoustic_mrl_emb" in out and out["acoustic_mrl_emb"].shape == (4, 256)
    assert "loss_acoustic_mrl" in metrics and "loss_dispersive_mulan" in metrics and "loss_dispersive_clap2" in metrics
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite output {k}"

    loss.backward()
    # Trunk params get finite gradients
    for name, p in model.layers.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad trunk grad {name}"
    # Acoustic MRL head gets finite gradients
    for name, p in model.acoustic_mrl_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad acoustic_mrl grad {name}"
    # When include_cf=False, CF side-adapter is completely skipped (zero grad / overhead)
    for name, p in model.cf_branch.named_parameters():
        if not include_cf:
            assert p.grad is None, f"CF param {name} should not receive grad when include_cf=False"
        elif "svd_head" not in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad CF grad {name}"


# ---------------------------------------------------------------------------
# 3. All-4 Teacher ZCA Whitener + Oblique Loudness-PC Removal
# ---------------------------------------------------------------------------


def test_teacher_zca_whitener_oblique_loudness_removal_and_edge_cases(tmp_path: Path):
    rng = np.random.default_rng(42)
    N, D = 512, 32

    # Build synthetic clean embeddings strictly orthogonal to centered mix_db + strong linear loudness confound
    mix_db = rng.normal(-10.0, 4.0, size=N).astype(np.float64)
    l_c = mix_db - mix_db.mean()
    x_clean = rng.normal(0.0, 1.0, size=(N, D))
    # Remove finite-sample correlation between x_clean and mix_db so confound is purely linear
    x_clean = x_clean - np.outer(l_c, (x_clean.T @ l_c) / np.dot(l_c, l_c))
    # Add anisotropic cone mean + correlated covariance + strong loudness vector v * l_c
    mean_cone = rng.normal(2.5, 0.5, size=(1, D))
    loud_vec = rng.normal(0.0, 1.5, size=(D,))
    x_confounded = (mean_cone + x_clean + np.outer(l_c, loud_vec)).astype(np.float32)

    # Confirm strong initial loudness correlation (> 0.85)
    raw_corrs = [abs(float(np.corrcoef(x_confounded[:, j], mix_db)[0, 1])) for j in range(D)]
    assert max(raw_corrs) > 0.85

    w = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, drop_pc1=False, zca_eps_ratio=0.05)
    w.fit_key("mulan", x_confounded, loudness=mix_db)

    # Pre-L2-norm correlation with mix_db MUST be ~0 (< 1e-5) across every single dimension!
    y_pre = w.transform_key("mulan", x_confounded, normalize=False)
    assert np.isfinite(y_pre).all()
    pre_corrs = [
        abs(float(np.corrcoef(y_pre[:, j], mix_db)[0, 1]))
        for j in range(D)
        if np.std(y_pre[:, j]) > 1e-6
    ]
    assert max(pre_corrs) < 1e-5, f"Oblique loudness residual too high: {max(pre_corrs)}"

    # Post-L2-norm embeddings are unit-norm, isotropic (low mean pair cos), and low loudness corr
    y_norm = w.transform_key("mulan", x_confounded, normalize=True)
    np.testing.assert_allclose(np.linalg.norm(y_norm, axis=-1), 1.0, atol=1e-5)
    pair_cos = float(((y_norm @ y_norm.T).sum() - N) / (N * (N - 1)))
    assert abs(pair_cos) < 0.05
    post_corrs = [abs(float(np.corrcoef(y_norm[:, j], mix_db)[0, 1])) for j in range(D)]
    assert max(post_corrs) < 0.08

    # Torch vs Numpy parity + save/load round-trip
    t_out = w.transform_tensor("mulan", torch.from_numpy(x_confounded), normalize=True)
    np.testing.assert_allclose(t_out.numpy(), y_norm, atol=1e-5)
    wp = w.save(tmp_path / "zca_whitener.npz")
    w_rt = TeacherZCAWhitener.load(wp)
    np.testing.assert_allclose(w_rt.transform_key("mulan", x_confounded), y_norm, atol=1e-5)

    # Edge cases: rank-deficient, constant mix_db, NaN/Inf embeddings, NaN mix_db, zero rows
    x_rank2 = (rng.normal(size=(64, 2)) @ rng.normal(size=(2, D))).astype(np.float32)
    x_rank2[0, :] = np.nan
    x_rank2[1, :] = np.inf
    x_rank2[2, :] = 0.0
    const_mix = np.full((64,), -14.0, dtype=np.float32)
    nan_mix = np.full((64,), np.nan, dtype=np.float32)
    for key_name, l_vec in (("rank_const", const_mix), ("rank_nan", nan_mix)):
        w_edge = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True)
        w_edge.fit_key(key_name, x_rank2, loudness=l_vec)
        out_edge = w_edge.transform_key(key_name, x_rank2)
        assert np.isfinite(out_edge).all()
        assert np.all(out_edge[0] == 0.0) and np.all(out_edge[1] == 0.0) and np.all(out_edge[2] == 0.0)
        np.testing.assert_allclose(np.linalg.norm(out_edge[3:], axis=-1), 1.0, atol=1e-4)


def test_all4_teacher_whitener_fit_zero_leakage(tmp_path: Path):
    cfg = _tiny_v22_cfg()
    stems = [f"s_{i:03d}" for i in range(20)]
    tgts = _make_targets(cfg, B=20, seed=5)
    emb_np = {k: v.numpy() for k, v in tgts.items() if not k.startswith("valid_") and k != "stem_valid_mask"}
    mask_np = {k: v.numpy() for k, v in tgts.items() if k.startswith("valid_") or k == "stem_valid_mask"}
    save_teacher_shard(tmp_path, 0, track_ids=stems, stems=stems, packs=["wave3_pack"] * 20, embeddings=emb_np, masks=mask_np)
    idx = Wave3TeacherShardIndex(tmp_path)

    tr_ids = list(range(16))
    va_ids = list(range(16, 20))
    with pytest.raises(ZeroLeakageViolationError):
        fit_stage1_teacher_whitener(idx, tr_ids, val_indices=[tr_ids[0]], keys=WHITENED_TEACHER_KEYS_V22, whitener_mode="zca", remove_loudness_pc=True)

    w = fit_stage1_teacher_whitener(
        idx,
        tr_ids,
        val_indices=va_ids,
        keys=WHITENED_TEACHER_KEYS_V22,
        whitener_mode="zca",
        remove_loudness_pc=True,
        drop_pc1=False,
    )
    assert isinstance(w, TeacherZCAWhitener)
    # All 4 semantic teacher families covered (`mulan`, `clap2_mid`, `mert_*`, `omar_*`)
    for k in ("mulan", "clap2_mid", "mert_ep_alf", "mert_groups", "omar_mix_k", "omar_mix_g", "omar_stems"):
        assert k in w.stats, f"Missing whitened teacher key {k}"
    assert set(ALL4_WHITENED_TEACHER_KEYS) == set(WHITENED_TEACHER_KEYS_V22)
    raw_batch = idx.fetch_targets(va_ids, torch.device("cpu"))
    white_batch = apply_teacher_whitener_torch(raw_batch, w)
    for k in ("mulan", "clap2_mid", "mert_ep_alf", "omar_mix_k"):
        assert torch.isfinite(white_batch[k]).all()


# ---------------------------------------------------------------------------
# 4. Input Loudness/EQ Jitter & Zero Unjittered Loudness Leak via aux_stats
# ---------------------------------------------------------------------------


def test_input_loudness_eq_jitter_and_zero_aux_stats_trunk_leak():
    cfg = _tiny_v22_cfg(isolate_dynamics_trunk=True)
    model = EncoderV2Base(cfg).eval()

    g = torch.Generator().manual_seed(99)
    feats = torch.randn(4, 240, 144, generator=g)
    # Make item 0 mono (zero side_mel 96:144) to test mono zero-gate preservation
    feats[0, 96:144, :] = 0.0
    aux = torch.randn(4, 144, 4, generator=g)
    aux[:, :, 3] = torch.tensor([0.0, 0.4, 0.6, 0.8]).view(4, 1)

    # 1. Stage1LoudnessEQAugment jitters feats + matching aux_stats + masks valid_dynamics cleanly
    aug = Stage1LoudnessEQAugment(
        Stage1LoudnessEQAugConfig(
            p_loudness=1.0,
            loudness_jitter_db=(-6.0, 6.0),
            p_eq_tilt=1.0,
            eq_tilt_db=(-2.5, 2.5),
            p_mono_fold=0.0,
            p_stereo_jitter=0.0,
            p_noise=0.0,
        )
    ).train()
    vd = torch.ones(4, dtype=torch.bool)
    f_aug, a_aug, tgt_aug, loud_mask = aug(feats, aux, {"valid_dynamics": vd.clone()}, generator=torch.Generator().manual_seed(7))
    assert f_aug.shape == feats.shape and a_aug.shape == aux.shape
    assert torch.isfinite(f_aug).all() and torch.isfinite(a_aug).all()
    assert bool(loud_mask.all().item())
    assert tgt_aug is not None and not bool(tgt_aug["valid_dynamics"].any().item())
    # Mono zero-gate on item 0 side_mel strictly preserved
    assert float(f_aug[0, 96:144, :].abs().max().item()) == 0.0
    # Loudness & energy channels + aux_stats[..., 0] actually shifted
    assert float((f_aug[:, 0:96, :] - feats[:, 0:96, :]).abs().max().item()) > 1e-3
    assert float((f_aug[:, 228:237, :] - feats[:, 228:237, :]).abs().max().item()) > 1e-3
    assert float((a_aug[:, :, 0] - aux[:, :, 0]).abs().max().item()) > 1e-4

    # 2. Zero unjittered loudness leak from aux_stats into trunk OR any non-dynamics head!
    aux_shifted = aux.clone()
    aux_shifted[:, :, 0] = aux_shifted[:, :, 0] + 0.5  # huge constant loudness offset (~+43 dB!)
    with torch.no_grad():
        out_base, stacked_base, _ = model._forward_acoustic_trunk(feats, aux, return_teacher=False)
        out_shift, stacked_shift, _ = model._forward_acoustic_trunk(feats, aux_shifted, return_teacher=False)

    # Exact 0.0 difference in ALL trunk layers AND all trunk-only heads!
    assert float((stacked_base - stacked_shift).abs().max().item()) == 0.0
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "acoustic_mrl_emb"):
        assert float((out_base[k] - out_shift[k]).abs().max().item()) == 0.0, f"Loudness leaked via aux_stats into {k}!"
    # Relative-RMS heads (stem_active, trajectory) cancel constant loudness offset up to fp32 ULP (<= 1e-6)
    for k in ("stem_active", "trajectory"):
        assert float((out_base[k] - out_shift[k]).abs().max().item()) <= 1e-6, f"Loudness leaked via aux_stats into {k}!"
    # dynamics_16 MUST respond to true loudness in aux_stats
    assert float((out_base["dynamics_16"] - out_shift["dynamics_16"]).abs().max().item()) > 1e-3

    # 3. With isolate_dynamics_trunk=True, dynamics_16 loss sends ZERO gradient into trunk layers!
    model.train()
    model.set_drop_ratio(0.0)
    model.zero_grad(set_to_none=True)
    out_tr = model(feats=feats, aux_stats=aux, include_cf=False)
    dyn_loss = out_tr["dynamics_16"].pow(2).mean()
    dyn_loss.backward()
    for name, p in model.layers.named_parameters():
        assert p.grad is None, f"dynamics_16 leaked gradient into trunk param {name}"
    for name, p in model.early_layers.named_parameters():
        assert p.grad is None, f"dynamics_16 leaked gradient into early param {name}"
    for name, p in model.dynamics_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# 5. Stage-2 Exact 0.0 Acoustic Drift & Zero Non-CF Gradients (fp32 & bf16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stage2_cf_side_adapter_zero_drift_and_zero_trunk_grads(dtype: torch.dtype):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    g = torch.Generator().manual_seed(31)
    feats_probe = torch.randn(4, 240, 144, generator=g)
    aux_probe = torch.randn(4, 144, 4, generator=g)

    # Capture Stage-1 acoustic outputs AND all trunk layer states before Stage-2
    with torch.no_grad():
        s1_out, s1_stacked, _ = model._forward_acoustic_trunk(feats_probe, aux_probe, return_teacher=False)
        s1_before = {k: v.detach().clone() for k, v in model.forward_features(feats_probe, aux_probe, include_cf=True).items()}

    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt2 = build_v2_adamw(model, crit2, lr=5e-4, stage="stage2")
    ema_s2 = CFOnlyModelEMA(model, decay=0.9)

    # Verify zero non-CF parameters have requires_grad=True
    for name, p in model.named_parameters():
        if name.startswith("cf_branch."):
            assert p.requires_grad is True
        else:
            assert p.requires_grad is False

    # Run 3 Stage-2 optimization steps
    feats_a = torch.randn(4, 240, 144, generator=g)
    aux_a = torch.randn(4, 144, 4, generator=g)
    feats_b = torch.randn(4, 240, 144, generator=g)
    aux_b = torch.randn(4, 144, 4, generator=g)
    for _ in range(3):
        if dtype == torch.bfloat16:
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                metrics = stage2_v2_train_step(
                    model,
                    crit2,
                    opt2,
                    feats_a=feats_a,
                    aux_a=aux_a,
                    feats_b=feats_b,
                    aux_b=aux_b,
                    ema=ema_s2,
                )
        else:
            metrics = stage2_v2_train_step(
                model,
                crit2,
                opt2,
                feats_a=feats_a,
                aux_a=aux_a,
                feats_b=feats_b,
                aux_b=aux_b,
                ema=ema_s2,
            )
        assert np.isfinite(metrics["loss_total"])
        for name, p in model.named_parameters():
            if not name.startswith("cf_branch."):
                assert p.grad is None, f"Frozen param {name} got non-None grad in Stage-2!"

    # Apply CF-only EMA and verify STILL exact 0.0 acoustic head invariance (no 1-ULP drift!)
    ema_s2.copy_to(model)
    diffs = verify_stage2_acoustic_invariance(model, s1_before, feats_probe, aux_probe)
    assert "acoustic_mrl_emb" in diffs
    for k, d in diffs.items():
        assert d == 0.0, f"Stage-2 acoustic drift on {k}: {d}"

    # Verify exact trunk layer invariance (cross-CKA == 1.00000) AND active CF update
    model.eval()
    with torch.no_grad():
        _s2_out, s2_stacked, _ = model._forward_acoustic_trunk(feats_probe, aux_probe, return_teacher=False)
        s2_after = model.forward_features(feats_probe, aux_probe, include_cf=True)
    assert float((s1_stacked - s2_stacked).abs().max().item()) == 0.0
    assert float((s2_after["cf_emb"] - s1_before["cf_emb"]).abs().max().item()) > 1e-4


# ---------------------------------------------------------------------------
# 6. Frozen-Trunk Stage-2 Feature Cache Parity (fp32 <= 1e-5, bf16 <= 1e-2)
# ---------------------------------------------------------------------------


def test_stage2_frozen_trunk_cache_mathematical_parity_and_training(tmp_path: Path):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    model.enter_stage2_frozen_trunk()

    g = torch.Generator().manual_seed(55)
    feats = torch.randn(4, 240, 144, generator=g)
    aux = torch.randn(4, 144, 4, generator=g)

    # 1. Exact fp32 parity (`<= 1e-5`) between cached forward and live `model(feats, aux, include_cf=True)`
    model.eval()
    with torch.no_grad():
        live_out = model(feats=feats, aux_stats=aux, return_teacher=True, include_cf=True)
        frozen_fp32 = model.extract_frozen_cf_inputs(feats, aux)
        cached_fp32 = model.forward_cf_from_frozen_features(frozen_fp32, return_svd=True)
    diff_fp32 = float((live_out["cf_emb"] - cached_fp32["cf_emb"]).abs().max().item())
    svd_diff_fp32 = float((live_out["cf_svd"] - cached_fp32["cf_svd"]).abs().max().item())
    assert diff_fp32 <= 1e-5, f"fp32 cached CF parity failed: {diff_fp32}"
    assert svd_diff_fp32 <= 1e-5, f"fp32 cached CF SVD parity failed: {svd_diff_fp32}"

    # 2. bf16 cache storage parity (`<= 1e-2`)
    frozen_bf16 = {k: v.to(torch.bfloat16) for k, v in frozen_fp32.items()}
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        cached_bf16 = model.forward_cf_from_frozen_features(frozen_bf16, return_svd=True)
    diff_bf16 = float((live_out["cf_emb"].float() - cached_bf16["cf_emb"].float()).abs().max().item())
    assert diff_bf16 <= 1e-2, f"bf16 cached CF parity failed: {diff_bf16}"

    # 3. End-to-end `extract_stage2_frozen_trunk_cache` + `CachedStage2PairDataset` + `stage2_v2_cached_train_step`
    stems = [f"s2c_{i:03d}" for i in range(8)]
    tar_p = _make_synthetic_audio_tar(tmp_path, stems, seconds=2.0)
    opus_cache = ShmOpusCache(tmp_path / "s2_opus", n_samples=cfg.chunk_samples)
    opus_cache.load_from_tars([tar_p])
    man_p = tmp_path / "s2_manifest.json"
    man_p.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 100 + i, "artist_id": i, "chunks": [stems[i]]} for i in range(8)]),
        encoding="utf-8",
    )
    pairs = np.array([[i, (i + 1) % 8] for i in range(8)] * 4, dtype=np.int32)
    cf_npz = tmp_path / "s2_targets.npz"
    np.savez(
        cf_npz,
        orig_train_indices=np.arange(100, 108, dtype=np.int32),
        pairs=pairs,
        weights=np.ones(len(pairs), dtype=np.float32),
        svd_64=np.random.default_rng(7).normal(size=(8, cfg.svd_dim)).astype(np.float32),
        svd_mask=np.ones(8, dtype=bool),
    )
    s2_ds = AlignedStage2CFDataset(man_p, stage2_cf_targets_path=cf_npz, seed=7)

    for storage_mode in ("cpu", "mmap"):
        frozen_cache = extract_stage2_frozen_trunk_cache(
            model,
            s2_ds,
            opus_cache,
            device=torch.device("cpu"),
            batch_size=4,
            n_samples=cfg.chunk_samples,
            storage_dtype=torch.float32 if storage_mode == "cpu" else torch.float16,
            cache_dir=tmp_path / f"cache_{storage_mode}",
            prefer_storage=storage_mode,
        )
        assert frozen_cache.storage == storage_mode
        assert len(frozen_cache) == 8

        pair_ds = CachedStage2PairDataset(s2_ds, frozen_cache, seed=7)
        s1_snap = {k: v.detach().clone() for k, v in model.forward_features(feats, aux, include_cf=True).items()}
        crit2 = EncoderV2Stage2Loss()
        opt2 = build_v2_adamw(model, crit2, lr=5e-4, stage="stage2")
        sched2 = build_cosine_scheduler(opt2, warmup_steps=1, total_steps=4)
        ema_s2 = CFOnlyModelEMA(model, decay=0.9)

        for _ in range(3):
            b = pair_ds.sample_batch(4, torch.device("cpu"), out_dtype=torch.float32)
            m = stage2_v2_cached_train_step(
                model,
                crit2,
                opt2,
                frozen_a=b["frozen_a"],
                frozen_b=b["frozen_b"],
                pair_weights=b["pair_weights"],
                artist_a=b["artist_a"],
                artist_b=b["artist_b"],
                idx_a=b["local_a"],
                idx_b=b["local_b"],
                svd_target_a=b["svd_target_a"],
                svd_target_b=b["svd_target_b"],
                scheduler=sched2,
                ema=ema_s2,
            )
            assert np.isfinite(m["loss_total"])
            for name, p in model.named_parameters():
                if not name.startswith("cf_branch."):
                    assert p.grad is None
        ema_s2.copy_to(model)
        diffs = verify_stage2_acoustic_invariance(model, s1_snap, feats, aux)
        assert all(d == 0.0 for d in diffs.values())


# ---------------------------------------------------------------------------
# 7. Stage-1 ema_state Loading into Stage-2
# ---------------------------------------------------------------------------


def test_stage2_loads_stage1_ema_state_not_raw_model_state(tmp_path: Path):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    ema = UnwrappedModelEMA(model, decay=0.5)
    crit1 = EncoderV2Stage1Loss()
    opt1 = build_v2_adamw(model, crit1, lr=2e-2, stage="stage1")

    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    tgts = _make_targets(cfg, B=4, seed=71)
    for _ in range(2):
        stage1_v2_train_step(model, crit1, opt1, targets=tgts, feats=feats, aux_stats=aux, ema=ema)

    # Confirm raw model weights and EMA shadow weights measurably differ
    raw_w = model.mulan_head[1].weight.detach().clone()
    ema_w = ema.shadow["mulan_head.1.weight"].detach().clone()
    assert float((raw_w - ema_w).abs().max().item()) > 1e-4

    ckpt_p = save_v2_checkpoint(
        tmp_path / "stage1_final.pt",
        model=model,
        ema=ema,
        step=2,
        stage="stage1",
    )

    # Loading with use_ema=True MUST load ema_state, NOT raw model_state
    m_ema = EncoderV2Base(cfg)
    meta_ema = load_v2_checkpoint(ckpt_p, model=m_ema, use_ema=True, restore_rng=False)
    assert meta_ema["loaded_from_ema"] is True
    assert float((m_ema.mulan_head[1].weight.detach() - ema_w).abs().max().item()) == 0.0
    assert float((m_ema.mulan_head[1].weight.detach() - raw_w).abs().max().item()) > 1e-4

    # Loading with use_ema=False loads raw model_state
    m_raw = EncoderV2Base(cfg)
    meta_raw = load_v2_checkpoint(ckpt_p, model=m_raw, use_ema=False, restore_rng=False)
    assert meta_raw["loaded_from_ema"] is False
    assert float((m_raw.mulan_head[1].weight.detach() - raw_w).abs().max().item()) == 0.0

    # Fallback cleanly when ema_state is absent
    ckpt_no_ema = save_v2_checkpoint(tmp_path / "stage1_no_ema.pt", model=model, ema=None, step=2, stage="stage1")
    m_fb = EncoderV2Base(cfg)
    meta_fb = load_v2_checkpoint(ckpt_no_ema, model=m_fb, use_ema=True, restore_rng=False)
    assert meta_fb["loaded_from_ema"] is False
    assert float((m_fb.mulan_head[1].weight.detach() - raw_w).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 8. acoustic_mrl_emb Head & v2_suite.py Extraction Compatibility
# ---------------------------------------------------------------------------


def test_acoustic_mrl_head_and_v2_suite_extraction(tmp_path: Path):
    cfg22 = _tiny_v22_cfg(with_teacher_heads=False, chunk_samples=360_000)
    model22 = EncoderV2Base(cfg22).eval()
    cfg21 = _tiny_v22_cfg(
        with_acoustic_mrl_head=False, cf_side_adapter=False, isolate_dynamics_trunk=False, with_teacher_heads=False, chunk_samples=360_000
    )
    model21 = EncoderV2Base(cfg21).eval()

    # Check serving tuple length: 9 for v2.2 vs 8 for v2.1
    f_in = torch.randn(2, 240, 144)
    a_in = torch.randn(2, 144, 4)
    with torch.no_grad():
        s22 = model22.forward_serving_features(f_in, a_in)
        s21 = model21.forward_serving_features(f_in, a_in)
    assert len(s22) == len(ONNX_V22_OUTPUT_NAMES) == 9
    assert len(s21) == len(ONNX_V2_OUTPUT_NAMES) == 8
    np.testing.assert_allclose(torch.linalg.vector_norm(s22[-1], dim=-1).numpy(), 1.0, atol=1e-5)

    # Create 6 tiny 2s wav chunks and run extract_catalog_embeddings_torch + build_encoder_views
    keys = [f"track:{i}" for i in range(6)]
    chunk_paths: list[list[Path]] = []
    t = np.linspace(0.0, 2.0, 48_000, endpoint=False, dtype=np.float32)
    for i in range(6):
        p = tmp_path / f"tr_{i}.wav"
        wav = np.stack([0.15 * np.sin(2.0 * np.pi * (200 + 40 * i) * t), 0.1 * np.cos(2.0 * np.pi * (250 + 30 * i) * t)], axis=1)
        sf.write(str(p), wav, 24_000, subtype="PCM_16")
        chunk_paths.append([p])

    out_v22_npz = tmp_path / "emb_v22.npz"
    pay22 = extract_catalog_embeddings_torch(model22, keys, chunk_paths, out_npz=out_v22_npz, device="cpu", batch_size=3, num_workers=1)
    assert "acoustic_mrl_emb" in pay22
    assert pay22["acoustic_mrl_emb"].shape == (6, 1, 256)
    assert np.isfinite(pay22["acoustic_mrl_emb"]).all()
    views22, health22 = build_encoder_views(out_v22_npz, include_cf=True, seed=7)
    assert "acoustic_mrl_d64" in views22 and views22["acoustic_mrl_d64"].shape == (6, 64)
    assert "acoustic_mrl_d256" in views22 and views22["acoustic_mrl_d256"].shape == (6, 256)
    assert "acoustic_mrl_d64" in health22 and "acoustic_mrl_d256" in health22

    # Legacy v2.1 extraction MUST NOT emit acoustic_mrl_emb
    out_v21_npz = tmp_path / "emb_v21.npz"
    pay21 = extract_catalog_embeddings_torch(model21, keys, chunk_paths, out_npz=out_v21_npz, device="cpu", batch_size=3, num_workers=1)
    assert "acoustic_mrl_emb" not in pay21

    # verify_stage1_vs_stage2_non_forgetting checks acoustic_mrl_emb on v2.2
    rep = verify_stage1_vs_stage2_non_forgetting(model22, model22, feats=f_in, aux_stats=a_in, strict=True)
    assert "acoustic_mrl_emb" in rep["checked_heads"]
    assert rep["per_head_max_abs_diff"]["acoustic_mrl_emb"] == 0.0


# ---------------------------------------------------------------------------
# 9. Stage-2 Held-Out CF Val Split Strict Disjointness + End-to-End v2.2 + Colab Namespace
# ---------------------------------------------------------------------------


def test_stage2_cf_val_split_strict_disjointness_and_eval(tmp_path: Path):
    # Build 24 tracks across 12 distinct artists (2 tracks/artist) + user listening lists
    n_tracks = 24
    man_rows = [
        {"local_idx": i, "orig_idx": 1000 + i, "artist_id": i // 2, "chunks": [f"tr_{i:03d}.wav"]}
        for i in range(n_tracks)
    ]
    man_p = tmp_path / "man.json"
    man_p.write_text(json.dumps(man_rows), encoding="utf-8")

    # Create dense users so both train and val splits have plenty of >=2-track users
    rng = np.random.default_rng(11)
    t_ptr = [0]
    t_idx_list: list[int] = []
    t_cnt_list: list[int] = []
    for _ in range(40):
        chosen = rng.choice(n_tracks, size=8, replace=False)
        t_idx_list.extend([1000 + int(c) for c in chosen])
        t_cnt_list.extend([int(rng.integers(1, 10)) for _ in chosen])
        t_ptr.append(len(t_idx_list))
    surg_p = tmp_path / "surgical.npz"
    np.savez(
        surg_p,
        t_ptr=np.asarray(t_ptr, dtype=np.int64),
        t_idx=np.asarray(t_idx_list, dtype=np.int32),
        t_cnt=np.asarray(t_cnt_list, dtype=np.int32),
    )

    base_ds = AlignedStage2CFDataset(man_p, surgical_npz_path=surg_p, seed=7)
    train_ds, val_ds, info = split_stage2_cf_train_val(base_ds, val_frac=0.25, seed=7)
    assert info["enabled"] is True
    assert info["artist_disjoint"] is True
    assert val_ds is not None

    # Strict zero track overlap AND zero artist overlap across sampled pairs!
    assert train_ds.active_local_indices.isdisjoint(val_ds.active_local_indices)
    assert train_ds.active_artist_ids.isdisjoint(val_ds.active_artist_ids)
    tr_batch = train_ds.sample_aligned_pairs(32)
    va_batch = val_ds.sample_aligned_pairs(32)
    tr_tracks = set(tr_batch["local_a"].tolist()) | set(tr_batch["local_b"].tolist())
    va_tracks = set(va_batch["local_a"].tolist()) | set(va_batch["local_b"].tolist())
    tr_artists = set(tr_batch["artist_a"].tolist()) | set(tr_batch["artist_b"].tolist())
    va_artists = set(va_batch["artist_a"].tolist()) | set(va_batch["artist_b"].tolist())
    assert tr_tracks.isdisjoint(va_tracks)
    assert tr_artists.isdisjoint(va_artists)

    # Evaluate held-out val metrics cleanly
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    crit2 = EncoderV2Stage2Loss()
    g = torch.Generator().manual_seed(9)
    val_batches = [
        {
            "feats_a": torch.randn(8, 240, 144, generator=g),
            "aux_a": torch.randn(8, 144, 4, generator=g),
            "feats_b": torch.randn(8, 240, 144, generator=g),
            "aux_b": torch.randn(8, 144, 4, generator=g),
            "pair_weights": torch.ones(8),
            "artist_a": torch.arange(8),
            "artist_b": torch.arange(8, 16),
            "local_a": torch.arange(8),
            "local_b": torch.arange(8, 16),
        }
    ]
    val_metrics = evaluate_stage2_cf_val(model, crit2, val_batches, device=torch.device("cpu"))
    assert "val_loss_siglip" in val_metrics and np.isfinite(val_metrics["val_loss_siglip"])
    assert 0.0 <= val_metrics["val_r@10"] <= 1.0
    assert 0.0 < val_metrics["val_mrr"] <= 1.0


def test_v22_end_to_end_pipeline_and_colab_namespace_isolation(tmp_path: Path):
    # 1. Colab runner v2.2 namespace isolation & safety invariants (0 CU dry-run)
    dcfg22 = TrainColabConfig.v22_defaults()
    assert dcfg22.version == "v2.2"
    assert dcfg22.hf_ckpt_prefix == "wave3_v22_checkpoints"
    assert dcfg22.steps_stage2 == 16_000
    plan = run_train_colab(dcfg22, dry_run=True)
    assert plan["version"] == "v2.2"
    assert plan["round1_has_l4"] is False
    assert plan["execution_mode"] == "foreground_timeout_0"
    assert plan["stop_on_exception"] is False
    script_txt = _build_remote_train_script(dcfg22)
    assert '--version "v2.2"' in script_txt
    assert '--hf-ckpt-prefix "wave3_v22_checkpoints"' in script_txt
    assert "--stage2-frozen-cache" in script_txt

    # Refuses accidental write of v2.2 into legacy v2.1 checkpoint prefix!
    with pytest.raises(ValueError, match="Namespace isolation violation"):
        run_train_colab(TrainColabConfig(version="v2.2", hf_ckpt_prefix="wave3_v2_checkpoints"), dry_run=True)

    # 2. End-to-end CPU synthetic Stage-1 -> EMA handoff -> Cached Stage-2 with held-out CF val
    n_tracks = 16
    stems = [f"e2e_{i:03d}" for i in range(n_tracks)]
    cfg = _tiny_v22_cfg(chunk_samples=48_000)
    tar_p = _make_synthetic_audio_tar(tmp_path, stems, seconds=2.0)
    tgts = _make_targets(cfg, B=n_tracks, seed=101)
    shard_dir = tmp_path / "shards"
    save_teacher_shard(
        shard_dir,
        0,
        track_ids=stems,
        stems=stems,
        packs=["wave3_pack"] * n_tracks,
        embeddings={k: v.numpy() for k, v in tgts.items() if not k.startswith("valid_") and k != "stem_valid_mask"},
        masks={k: v.numpy() for k, v in tgts.items() if k.startswith("valid_") or k == "stem_valid_mask"},
    )
    union_rows = [
        {"track_id": f"fma:{s}", "stem": s, "norm_artist": f"art_{i}", "norm_title": f"title_{i}", "pack": "wave3_pack"}
        for i, s in enumerate(stems)
    ]
    bl_p = tmp_path / "bl.json"
    bl_p.write_text(json.dumps({"audio_blocked_artists": ["blocked_other"]}), encoding="utf-8")

    s1_opus = ShmOpusCache(tmp_path / "s1_opus", n_samples=cfg.chunk_samples)
    s1_opus.load_from_tars([tar_p])

    s2_man_p = tmp_path / "s2_man.json"
    s2_man_p.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 200 + i, "artist_id": i // 2, "chunks": [stems[i]]} for i in range(n_tracks)]),
        encoding="utf-8",
    )
    rng = np.random.default_rng(7)
    t_ptr = [0]
    t_idx_l: list[int] = []
    t_cnt_l: list[int] = []
    for _ in range(32):
        chosen = rng.choice(n_tracks, size=8, replace=False)
        t_idx_l.extend([200 + int(c) for c in chosen])
        t_cnt_l.extend([3] * len(chosen))
        t_ptr.append(len(t_idx_l))
    surg_p = tmp_path / "s2_surg.npz"
    np.savez(surg_p, t_ptr=np.asarray(t_ptr, dtype=np.int64), t_idx=np.asarray(t_idx_l, dtype=np.int32), t_cnt=np.asarray(t_cnt_l, dtype=np.int32))
    s2_ds = AlignedStage2CFDataset(s2_man_p, surgical_npz_path=surg_p, seed=7)

    tcfg = TrainV2Config.v22_defaults(
        stage="both",
        work_dir=str(tmp_path / "work_v22"),
        shm_opus_dir=str(tmp_path / "shm_v22"),
        audio_cache_mode="tar_index",
        num_workers=0,
        batch_size=4,
        total_steps_stage1=2,
        total_steps_stage2=3,
        warmup_steps=1,
        val_frac=0.25,
        stage2_val_frac=0.25,
        stage2_val_every_steps=2,
        stage2_use_frozen_cache=True,
        stage2_cache_storage="cpu",
        use_compile=False,
        push_checkpoints_to_hf=False,
        seed=7,
    )
    res = run_production_training(
        tcfg,
        teacher_shard_dir=shard_dir,
        stage1_opus_cache=s1_opus,
        stage2_dataset=s2_ds,
        stage2_opus_cache=s1_opus,
        model_cfg=cfg,
        preflight_cfg=PreflightConfig(
            preflight_seconds=0.01,
            min_mfu_pct=0.0,
            min_measured_steps=1,
            warmup_steps=1,
            verify_zero_leakage=True,
            verify_checkpoint_resume=True,
        ),
        union_rows=union_rows,
        blocklist_paths=[bl_p],
    )
    assert res["version"] == "v2.2"
    assert res["teacher_whitener"]["mode"] == "zca"
    assert res["teacher_whitener"]["remove_loudness_pc"] is True
    assert "mulan" in res["teacher_whitener"]["keys"]
    assert "clap2_mid" in res["teacher_whitener"]["keys"]
    assert res["stage2_init"]["loaded_from_ema"] is True
    assert res["stage2_init"]["source"] == "ema_state"
    assert res["stage2_frozen_cache"]["enabled"] is True
    assert res["stage2_split"]["enabled"] is True
    assert res["stage2_split"]["zero_track_overlap_verified"] is True
    assert "val_loss_siglip" in res["stage2_val"]
    assert "val_r@10" in res["stage2_val"]
    assert "val_mrr" in res["stage2_val"]
    assert res["stage2_invariance_diffs"]["acoustic_mrl_emb"] == 0.0
    assert all(v == 0.0 for v in res["stage2_invariance_diffs"].values())


def test_v22_stage1_compile_friendly_zero_graph_breaks():
    """Verify new Stage-1 loudness/EQ aug and v2.2 model forward have zero dynamo graph breaks."""
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    model.set_drop_ratio(0.0)
    aug = Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()).train()

    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)

    def _aug_only(f: torch.Tensor, a: torch.Tensor):
        f2, a2, _t, _m = aug(f, a, None)
        return f2, a2

    exp_aug = torch._dynamo.explain(_aug_only)(feats, aux)
    assert exp_aug.graph_break_count == 0, f"Stage1LoudnessEQAugment graph breaks: {exp_aug.break_reasons}"

    def _fwd_s1(f: torch.Tensor, a: torch.Tensor):
        out = model(feats=f, aux_stats=a, return_teacher=True, include_cf=False)
        return out["mulan_emb"], out["clap2_emb"], out["acoustic_mrl_emb"]

    exp_fwd = torch._dynamo.explain(_fwd_s1)(feats, aux)
    assert exp_fwd.graph_break_count == 0, f"EncoderV2Base v2.2 Stage-1 forward graph breaks: {exp_fwd.break_reasons}"

    # Full fused Stage-1 (aug + SpecAugment + model + loss) must have 0 graph breaks
    crit1 = EncoderV2Stage1Loss(
        mulan_dispersive_weight=0.06,
        clap2_dispersive_weight=0.04,
        acoustic_mrl_weight=0.35,
    ).train()
    spec_aug = FeatureSpecAugment().train()
    s1_mod = Stage1ForwardLossModule(model, crit1, input_aug=aug, spec_aug=spec_aug)
    tgts = _make_targets(cfg, 4, seed=19)
    torch._dynamo.reset()

    def _s1_fused(f: torch.Tensor, a: torch.Tensor, t: dict[str, torch.Tensor]):
        return s1_mod(f, a, t, apply_input_aug=True, apply_spec_aug=True)

    exp_s1_full = torch._dynamo.explain(_s1_fused)(feats, aux, tgts)
    assert exp_s1_full.graph_break_count == 0, (
        f"Stage1ForwardLossModule graph breaks: {exp_s1_full.break_reasons}"
    )

    # Full fused Stage-2 cached (batched [frozen_a, frozen_b] cf_branch + crit2) must have 0 graph breaks
    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss().train()
    s2_mod = Stage2CachedForwardLossModule(model, crit2)
    frozen_a = model.extract_frozen_cf_inputs(feats, aux)
    frozen_b = model.extract_frozen_cf_inputs(torch.randn(4, 240, 144), torch.randn(4, 144, 4))
    pw = torch.ones(4)
    art_a = torch.arange(4)
    art_b = torch.arange(4, 8)
    torch._dynamo.reset()

    def _s2_fused(fa, fb, w, aa, ab):
        return s2_mod(fa, fb, pair_weights=w, artist_a=aa, artist_b=ab, idx_a=aa, idx_b=ab, need_svd=False)

    exp_s2_full = torch._dynamo.explain(_s2_fused)(frozen_a, frozen_b, pw, art_a, art_b)
    assert exp_s2_full.graph_break_count == 0, (
        f"Stage2CachedForwardLossModule graph breaks: {exp_s2_full.break_reasons}"
    )


def test_v22_zero_sync_steps_foreach_ema_and_h100_vram_selection():
    """Verify zero-sync train steps, vectorized _foreach_lerp_ EMA parity, and H100 unmasked VRAM safety."""
    torch.manual_seed(11)
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    crit1 = EncoderV2Stage1Loss(acoustic_mrl_weight=0.35).train()
    opt1 = build_v2_adamw(model, crit1, lr=1e-3, stage="stage1")
    ema = UnwrappedModelEMA(model, decay=0.9)
    ref_shadow = {k: v.detach().clone() for k, v in ema.shadow.items()}
    assert set(ema.shadow.keys()) == set(model.state_dict().keys())

    s1_mod = Stage1ForwardLossModule(model, crit1)
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    tgts = _make_targets(cfg, 4, seed=23)

    # Zero-sync Stage-1 step (`return_metrics=False`) returns `_loss_tensor` and updates EMA accurately
    res1 = stage1_v2_train_step(
        model,
        crit1,
        opt1,
        targets=tgts,
        feats=feats,
        aux_stats=aux,
        compiled_step_module=s1_mod,
        apply_input_aug=False,
        apply_spec_aug=False,
        ema=ema,
        return_metrics=False,
    )
    assert "_loss_tensor" in res1 and torch.isfinite(res1["_loss_tensor"]).item()
    assert set(ema.shadow.keys()) == set(model.state_dict().keys())
    d = ema.current_decay()
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            ref = ref_shadow[k] * d + v.detach() * (1.0 - d)
            assert (ema.shadow[k] - ref).abs().max().item() < 1e-5

    # Zero-sync Stage-2 cached step (`return_metrics=False`) + CFOnlyModelEMA exact 0.0 trunk drift
    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss().train()
    opt2 = build_v2_adamw(model, crit2, lr=1e-3, stage="stage2")
    ema2 = CFOnlyModelEMA(model, decay=0.9)
    s2_mod = Stage2CachedForwardLossModule(model, crit2)

    fa = model.extract_frozen_cf_inputs(feats, aux)
    fb = model.extract_frozen_cf_inputs(torch.randn(4, 240, 144), torch.randn(4, 144, 4))
    model.eval()
    with torch.no_grad():
        oa_sep = model.forward_cf_from_frozen_features(fa, return_svd=False)["cf_emb"]
        fab = {k: torch.cat([fa[k], fb[k]], dim=0) for k in fa}
        oa_bat = model.forward_cf_from_frozen_features(fab, return_svd=False)["cf_emb"].chunk(2, dim=0)[0]
    assert (oa_sep - oa_bat).abs().max().item() <= 1e-5

    res2 = stage2_v2_cached_train_step(
        model,
        crit2,
        opt2,
        frozen_a=fa,
        frozen_b=fb,
        compiled_step_module=s2_mod,
        ema=ema2,
        return_metrics=False,
    )
    assert "_loss_tensor" in res2 and torch.isfinite(res2["_loss_tensor"]).item()
    assert all(k.startswith("cf_branch.") for k in ema2.shadow.keys())

    # H100 unmasked VRAM safety (`B=512` unmasked exceeds 80GB; `unmasked_safe=True` picks 384 -> ~61GB)
    assert estimate_stage1_peak_vram_gb(384, drop_ratio=0.0) < 65.0
    assert estimate_stage1_peak_vram_gb(512, drop_ratio=0.0) > 78.0
    assert select_optimal_batch_size("NVIDIA H100 80GB HBM3", 80.0, unmasked_safe=False) == (512, 1)
    assert select_optimal_batch_size("NVIDIA H100 80GB HBM3", 80.0, unmasked_safe=True) == (384, 1)
    assert select_optimal_batch_size("NVIDIA RTX PRO 6000 Blackwell", 96.0, unmasked_safe=True) == (512, 1)
    assert select_optimal_batch_size("NVIDIA A100-SXM4-40GB", 40.0, unmasked_safe=True) == (192, 1)
    assert select_optimal_batch_size("NVIDIA L40S", 48.0, unmasked_safe=True) == (256, 1)


