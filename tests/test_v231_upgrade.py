"""Comprehensive unit, adversarial mutant, Dynamo 0-graph-break, and interop tests for `v2.3.1` Stage-1 + Stage-2 upgrades.

Strictly CPU-only, covering:
  - Part A.1: H9 `loudness_norm_mask` wiring & `v2.3.1` preset/CLI + legacy compatibility
  - Part A.2: `CLAP2`/`MuLan` weight boost, `log_var` ceiling / `min_eff_weight` floor, static-shape
    batch relational-cosine loss (MSE & Huber + NaN/mask mutants), and deterministic Wave-4 upsampling + resume
  - Part A.3: OMAR whitener per-head `zca_eps_ratio` (`omar_*`) + `max_loud_w_norm` regularization + resume validation
  - Part B.1: `Stage2GatedCFSideAdapter` `cf_dim=512`, `mrl_dims=(64,128,256,512)`, `svd_dim=384`,
    gated RMS-equalized `[mulan, clap2, mert]` acoustic residual, checkpoint persistence, and 256->512 upgrade
  - Part B.2: `EncoderV2Stage2Loss` hybrid `SymInfoNCE + SigLIP2`, `min_logit_scale` floor, `384-d` SVD,
    negative-pair acoustic geometry MSE anchor, and `#621` unfrozen-trunk + LLRD + anchor + hard-neg interop
  - Part B.3: End-to-end `cf_dim=512` compatibility across `v2_suite`, `v2_inductive_eval`, `export_onnx`,
    `CatalogAudioStore`, `TasteXfmr`, `p9_tastexfmr_worker`, `AlignedStage2CFDataset`, and `#622` GradCache
  - Zero Dynamo graph breaks (`torch._dynamo.explain`) on Stage-1 + Stage-2 cached + Stage-2 unfrozen modules
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import p9_tastexfmr_worker as p9  # noqa: E402
import w3_train_worker as w3  # noqa: E402
from eigenrhythm.bench.v2_inductive_eval import build_rich_encoder_views  # noqa: E402
from eigenrhythm.bench.v2_suite import build_encoder_views  # noqa: E402
from eigenrhythm.encoder_v2.distill import (  # noqa: E402
    CFOnlyModelEMA,
    CompiledTeacherWhitener,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    Stage1ForwardLossModule,
    Stage2CachedForwardLossModule,
    Stage2UnfrozenForwardLossModule,
    TeacherZCAWhitener,
    build_stage1_anchor_reference,
    build_v2_adamw,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage2_v2_cached_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.export_onnx import (  # noqa: E402
    export_v2_fp32_onnx,
    verify_v2_onnx_parity,
)
from eigenrhythm.encoder_v2.model import (  # noqa: E402
    EncoderV2Base,
    EncoderV2BaseConfig,
)
from eigenrhythm.taste_xfmr.gradcache_cotrain import (  # noqa: E402
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    InMemoryFrontendStore,
)
from eigenrhythm.taste_xfmr.model import (  # noqa: E402
    ImplicitEngagement,
    TasteXfmrConfig,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.train import (  # noqa: E402
    CatalogAudioStore,
    TasteLossConfig,
    make_synthetic_taste_batch,
)


def _tiny_v231_cfg(
    *,
    cf_dim: int = 512,
    mrl_dims: tuple[int, ...] = (64, 128, 256, 512),
    svd_dim: int = 384,
    use_acoustic_cf_residual: bool = True,
    with_teacher_heads: bool = True,
    n_layers: int = 2,
    chunk_samples: int = 24_000,
) -> EncoderV2BaseConfig:
    return EncoderV2BaseConfig(
        arch_version="v2.3.1-w4-wide" if cf_dim == 512 else "v2.3-w4-wide",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        d_model=64,
        n_early_layers=0,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        early_ffn_dim=128,
        dropout=0.0,
        readout_heads=4,
        attn_impl="diff_fused_math",
        use_qk_norm=True,
        use_subln=True,
        contiguous_energy_bands=True,
        with_acoustic_mrl_head=True,
        cf_side_adapter=True,
        cf_side_adapter_layers=1,
        cf_side_adapter_dim=32,
        cf_side_adapter_ffn_dim=64,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=4,
        cf_dim=cf_dim,
        mrl_dims=mrl_dims,
        svd_dim=svd_dim,
        use_acoustic_cf_residual=use_acoustic_cf_residual,
        isolate_dynamics_trunk=True,
        use_trajectory_delta=False,
        cf_per_group_norm=True,
        with_teacher_heads=with_teacher_heads,
        drop_ratio=0.0,
        chunk_samples=chunk_samples,
    )


def _make_stage1_targets(B: int, *, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "mulan": torch.randn(B, 512, generator=g),
        "clap2_mid": torch.randn(B, 1024, generator=g),
        "mert_ep_alf": torch.randn(B, 1024, generator=g),
        "mert_groups": torch.randn(B, 3, 1024, generator=g),
        "omar_mix_k": torch.randn(B, 6, 1024, generator=g),
        "omar_mix_g": torch.randn(B, 3, 1024, generator=g),
        "omar_stems": torch.randn(B, 4, 3, 1024, generator=g),
        "stem_active": torch.rand(B, 4, generator=g).clamp(0.2, 0.9),
        "dynamics": torch.randn(B, 16, generator=g),
        "valid_mulan": torch.ones(B, dtype=torch.bool),
        "valid_clap2": torch.ones(B, dtype=torch.bool),
        "valid_mert": torch.ones(B, dtype=torch.bool),
        "valid_omar_mix": torch.ones(B, dtype=torch.bool),
        "valid_omar_stems": torch.ones(B, dtype=torch.bool),
        "valid_dynamics": torch.ones(B, dtype=torch.bool),
        "stem_valid_mask": torch.ones(B, 4, dtype=torch.bool),
        "loudness_norm_mask": torch.tensor([i % 2 == 0 for i in range(B)], dtype=torch.bool),
    }


def _write_mock_teacher_shards(tmp_path: Path, n_w3: int = 12, n_w4: int = 8) -> w3.Wave3TeacherShardIndex:
    rng = np.random.default_rng(19)
    d3 = tmp_path / "wave3_shards"
    d4 = tmp_path / "wave4_shards"
    d3.mkdir(parents=True, exist_ok=True)
    d4.mkdir(parents=True, exist_ok=True)

    def _save_shard(path: Path, prefix: str, n: int, pack: str, norm_loud: bool) -> None:
        mix_db = rng.normal(-14.0 if norm_loud else -10.0, 0.2 if norm_loud else 4.0, size=(n,)).astype(np.float32)
        dyn = rng.normal(0.0, 1.0, size=(n, 16)).astype(np.float32)
        dyn[:, 8] = mix_db
        # Inject strong loudness axis on non-normalized Wave-3 mulan rows
        loud_dir = rng.normal(0.0, 1.0, size=(1, 16)).astype(np.float32)
        loud_dir /= np.linalg.norm(loud_dir) + 1e-8
        mu = rng.normal(0.0, 1.0, size=(n, 16)).astype(np.float32)
        if not norm_loud:
            mu = mu + 0.8 * (mix_db[:, None] - mix_db.mean()) * loud_dir
        om = rng.normal(0.0, 1.0, size=(n, 4, 16)).astype(np.float32)
        np.savez(
            path,
            track_ids=np.asarray([f"{prefix}_t{i}" for i in range(n)]),
            stems=np.asarray([f"{prefix}_s{i}" for i in range(n)]),
            packs=np.asarray([pack for _ in range(n)]),
            mulan=mu,
            omar_stems=om,
            dynamics=dyn,
            valid_mulan=np.ones(n, dtype=bool),
            valid_omar_stems=np.ones(n, dtype=bool),
            stem_valid_mask=np.ones((n, 4), dtype=bool),
            valid_dynamics=np.ones(n, dtype=bool),
        )
        path.with_suffix(".json").write_text(
            json.dumps({"normalize_teacher_loudness": bool(norm_loud)}),
            encoding="utf-8",
        )

    _save_shard(d3 / "teacher_shard_000.npz", "w3", n_w3, "wave3_fma", False)
    _save_shard(d4 / "teacher_shard_000.npz", "w4", n_w4, "wave4_expansion", True)
    return w3.Wave3TeacherShardIndex([d3, d4])


# ---------------------------------------------------------------------------
# Part A.1: H9 loudness_norm_mask & v2.3.1 preset/CLI wiring
# ---------------------------------------------------------------------------


def test_part_a1_v231_preset_cli_and_h9_loudness_norm_mask(tmp_path: Path):
    # Legacy v2.3 defaults remain untouched
    legacy_v23 = w3.TrainV2Config.v23_defaults()
    assert legacy_v23.version == "v2.3"
    assert legacy_v23.arch_preset == "v2.3-w4-wide"
    assert legacy_v23.cf_dim is None
    assert legacy_v23.svd_dim is None
    assert legacy_v23.use_acoustic_cf_residual is None
    assert legacy_v23.stage1_rel_cos_weight == 0.0
    assert legacy_v23.wave4_upsample_factor == 1.0
    assert legacy_v23.stage2_siglip_weight == 1.0
    assert legacy_v23.stage2_sym_infonce_weight == 0.0
    assert legacy_v23.stage2_min_logit_scale == 1.0
    assert legacy_v23.stage2_geo_anchor_weight == 0.0
    assert legacy_v23.whitener_omar_zca_eps_ratio is None
    assert legacy_v23.whitener_max_loud_w_norm is None

    # v2.3.1 CLI preset wires every Part A + Part B default cleanly
    args = w3.parse_args(["--version", "v2.3.1", "--stage", "both", "--include-wave4"])
    tcfg = w3._train_cfg_from_args(args)
    assert tcfg.version == "v2.3.1"
    assert tcfg.arch_preset == "v2.3.1-w4-wide"
    assert tcfg.hf_ckpt_prefix == "wave4_v231_checkpoints"
    assert tcfg.whitener_use_loudness_norm_mask is True
    assert tcfg.whitener_omar_zca_eps_ratio == pytest.approx(0.10)
    assert tcfg.whitener_max_loud_w_norm == pytest.approx(10.0)
    assert tcfg.stage1_w_mulan == pytest.approx(3.0)
    assert tcfg.stage1_w_clap2 == pytest.approx(3.0)
    assert tcfg.stage1_min_eff_weight_mulan == pytest.approx(3.3)
    assert tcfg.stage1_min_eff_weight_clap2 == pytest.approx(3.3)
    assert tcfg.stage1_log_var_hi_mulan == pytest.approx(-0.10)
    assert tcfg.stage1_log_var_hi_clap2 == pytest.approx(-0.10)
    assert tcfg.stage1_rel_cos_weight == pytest.approx(0.25)
    assert tcfg.wave4_upsample_factor == pytest.approx(2.0)
    assert tcfg.cf_dim == 512
    assert tcfg.mrl_dims == (64, 128, 256, 512)
    assert tcfg.svd_dim == 384
    assert tcfg.use_acoustic_cf_residual is True
    assert tcfg.stage2_siglip_weight == pytest.approx(0.30)
    assert tcfg.stage2_sym_infonce_weight == pytest.approx(0.70)
    assert tcfg.stage2_min_logit_scale == pytest.approx(10.0)
    assert tcfg.stage2_geo_anchor_weight == pytest.approx(0.10)

    # Namespace isolation: v2.3.1 cannot overwrite legacy v2.1/v2.2/v2.3 checkpoints
    for forbidden in ("wave3_v2_checkpoints", "wave3_v22_checkpoints", "wave4_v23_checkpoints"):
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            w3.validate_hf_ckpt_prefix("v2.3.1", forbidden)
    with pytest.raises(ValueError, match="Namespace isolation violation"):
        w3.validate_hf_ckpt_prefix("v2.3", "wave4_v231_checkpoints")

    # H9 loudness_norm_mask toggle in fit_stage1_teacher_whitener
    shard_idx = _write_mock_teacher_shards(tmp_path)
    all_ids = list(range(len(shard_idx)))
    assert int(shard_idx.get_loudness_norm_mask(all_ids).sum()) == 8
    assert int(shard_idx.get_wave4_mask(all_ids).sum()) == 8

    w_on = w3.fit_stage1_teacher_whitener(
        shard_idx,
        all_ids,
        keys=("mulan", "omar_stems"),
        whitener_mode="zca",
        remove_loudness_pc=True,
        zca_eps_ratio=0.05,
        zca_eps_ratio_by_key={"omar_*": 0.10},
        max_loud_w_norm=10.0,
        use_loudness_norm_mask=True,
    )
    w_off = w3.fit_stage1_teacher_whitener(
        shard_idx,
        all_ids,
        keys=("mulan", "omar_stems"),
        whitener_mode="zca",
        remove_loudness_pc=True,
        zca_eps_ratio=0.05,
        use_loudness_norm_mask=False,
    )
    assert isinstance(w_on, TeacherZCAWhitener)
    assert isinstance(w_off, TeacherZCAWhitener)
    assert not np.allclose(w_on.stats["mulan"]["loud_b"], w_off.stats["mulan"]["loud_b"])
    assert w_on.resolve_zca_eps_ratio("omar_stems") == pytest.approx(0.10)
    assert w_on.resolve_zca_eps_ratio("mulan") == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Part A.2: CLAP2/MuLan boost, rel_cos loss, and deterministic Wave-4 upsampling
# ---------------------------------------------------------------------------


def test_part_a2_clap2_mulan_weights_floor_and_log_var_ceiling_mutant():
    crit = EncoderV2Stage1Loss(
        teacher_weights={"clap2": 3.0, "mulan": 3.0},
        weight_floors={"clap2": 3.3, "mulan": 3.3},
        log_var_upper_bounds={"clap2": -0.10, "mulan": -0.10},
    )
    assert crit.teacher_weights["clap2"] == pytest.approx(3.0)
    assert crit.teacher_weights["mulan"] == pytest.approx(3.0)
    assert crit.teacher_weights["mert"] == pytest.approx(2.0)

    # Adversarial mutant: drive log_vars extremely high -> ceiling & floor MUST hold!
    with torch.no_grad():
        crit.log_vars["clap2"].fill_(100.0)
        crit.log_vars["mulan"].fill_(100.0)
        crit.log_vars["mert"].fill_(0.0)

    lv_c2 = float(crit.bounded_log_var("clap2").item())
    lv_mu = float(crit.bounded_log_var("mulan").item())
    eff_c2 = float(crit.effective_weight_tensor("clap2").item())
    eff_mu = float(crit.effective_weight_tensor("mulan").item())
    eff_me = float(crit.effective_weight_tensor("mert").item())

    assert lv_c2 <= -0.10 + 1e-5
    assert lv_mu <= -0.10 + 1e-5
    assert eff_c2 >= 3.3 - 1e-6
    assert eff_mu >= 3.3 - 1e-6
    assert eff_c2 > eff_me, "CLAP2 effective weight must stay above MERT even under extreme log_var"

    # Invalid upper bound below lo fails closed
    with pytest.raises(ValueError, match="log_var_upper_bounds"):
        EncoderV2Stage1Loss(log_var_bounds=(-0.5, 0.7), log_var_upper_bounds={"clap2": -1.0})


def test_part_a2_relational_cosine_loss_exact_masking_and_nan_mutants():
    torch.manual_seed(23)
    B = 6
    crit_mse = EncoderV2Stage1Loss(rel_cos_weight=0.5, rel_cos_loss_type="mse")
    crit_huber = EncoderV2Stage1Loss(rel_cos_weight=0.5, rel_cos_loss_type="huber")

    # Orthogonal-projected student & teacher with identical pairwise cosines (even 512-d vs 1024-d!)
    base = torch.randn(B, 512)
    t_512 = base.clone()
    q_orth, _ = torch.linalg.qr(torch.randn(1024, 512))
    t_1024 = base @ q_orth.T  # preserves exact pairwise cosine matrix across dim change!
    valid = torch.ones(B, dtype=torch.bool)

    l_exact, act_exact = crit_mse._pairwise_rel_cos_loss(base, t_1024, valid)
    assert float(act_exact.item()) == 1.0
    assert float(l_exact.item()) < 1e-10

    # Mutant 1: inject NaN/Inf on masked-out rows -> MUST be 100% finite with zero NaN grads
    s_req = base.clone().requires_grad_(True)
    t_dirty = t_512.clone()
    t_dirty[0] = float("nan")
    t_dirty[1] = float("inf")
    s_dirty = s_req.clone()
    mask_partial = torch.tensor([False, False, True, True, True, True])
    # Sanitize as forward() does
    t_clean, t_ok = torch.where(torch.isfinite(t_dirty), t_dirty, torch.zeros_like(t_dirty)), mask_partial
    # Perturb valid rows so loss > 0
    s_pert = s_dirty + 0.3 * torch.randn_like(s_dirty)
    l_mse, act_m = crit_mse._pairwise_rel_cos_loss(s_pert, t_clean, t_ok)
    l_hub, _ = crit_huber._pairwise_rel_cos_loss(s_pert, t_clean, t_ok)
    assert float(act_m.item()) == 1.0
    assert math.isfinite(float(l_mse.item())) and float(l_mse.item()) > 0.0
    assert math.isfinite(float(l_hub.item())) and float(l_hub.item()) > 0.0
    l_mse.backward()
    assert s_req.grad is not None and torch.isfinite(s_req.grad).all()
    assert float(s_req.grad[:2].abs().max().item()) == 0.0, "Masked rows must receive zero gradient"
    assert float(s_req.grad[2:].abs().max().item()) > 0.0, "Valid rows must receive non-zero gradient"

    # Mutant 2: all-invalid mask -> returns exact 0.0, active=0.0, zero NaNs
    l_empty, act_empty = crit_mse._pairwise_rel_cos_loss(base, t_512, torch.zeros(B, dtype=torch.bool))
    assert float(l_empty.item()) == 0.0
    assert float(act_empty.item()) == 0.0

    # End-to-end forward parity when rel_cos_weight=0.0 vs >0.0
    cfg = _tiny_v231_cfg(cf_dim=256, mrl_dims=(64, 128, 256), svd_dim=64, use_acoustic_cf_residual=False)
    model = EncoderV2Base(cfg).train()
    feats = torch.randn(B, 240, 96)
    aux = torch.randn(B, 96, 4)
    out = model.forward_features(feats, aux, return_teacher=True, include_cf=False)
    targets = _make_stage1_targets(B, seed=4)
    c0 = EncoderV2Stage1Loss(rel_cos_weight=0.0)
    c1 = EncoderV2Stage1Loss(rel_cos_weight=0.25)
    loss0, m0 = c0(out, targets, return_metrics=True)
    loss1, m1 = c1(out, targets, return_metrics=True)
    assert "loss_rel_cos" not in m0
    assert m1["loss_rel_cos"] > 0.0
    assert float((loss1 - loss0).item()) == pytest.approx(0.25 * m1["loss_rel_cos"], rel=1e-4, abs=1e-5)


def test_part_a2_wave4_deterministic_upsampling_and_resume():
    n_items = 60
    positions = np.arange(n_items, dtype=np.int64)
    w4_mask = np.zeros(n_items, dtype=bool)
    w4_mask[40:] = True  # 20 Wave-4 tracks, 40 non-Wave-4 tracks

    # Factor 1.0 preserves exact count
    d1 = w3.build_wave4_upsampled_deck(positions, w4_mask, 1.0, rng=np.random.default_rng(7))
    assert len(d1) == 60
    assert int(w4_mask[d1].sum()) == 20

    # Factor 2.0 doubles Wave-4 count (40 + 2*20 = 80) and is bit-identical across runs
    d2_a = w3.build_wave4_upsampled_deck(positions, w4_mask, 2.0, rng=np.random.default_rng(11))
    d2_b = w3.build_wave4_upsampled_deck(positions, w4_mask, 2.0, rng=np.random.default_rng(11))
    assert np.array_equal(d2_a, d2_b)
    assert len(d2_a) == 80
    assert int(w4_mask[d2_a].sum()) == 40
    # Zero intra-batch duplicates for batch size 8 (copies spaced ~40 apart!)
    for start in range(0, len(d2_a) - 8 + 1, 8):
        chunk = d2_a[start : start + 8]
        assert len(set(chunk.tolist())) == 8, f"Intra-batch duplicate in upsampled deck at {start}: {chunk}"

    # Fractional factor 1.5 -> 40 + 30 = 70
    d15 = w3.build_wave4_upsampled_deck(positions, w4_mask, 1.5, rng=np.random.default_rng(13))
    assert len(d15) == 70
    assert int(w4_mask[d15].sum()) == 30

    # Mutant: factor < 1.0 fails closed
    with pytest.raises(ValueError, match="wave4_upsample_factor"):
        w3.build_wave4_upsampled_deck(positions, w4_mask, 0.5, rng=np.random.default_rng(1))

    # DeterministicWave4UpsampledBatchSampler exact mid-epoch resume parity
    samp_a = w3.DeterministicWave4UpsampledBatchSampler(
        n_items, batch_size=8, wave4_mask=w4_mask, wave4_upsample_factor=2.0, seed=17
    )
    batches_first = [samp_a._next_batch() for _ in range(4)]
    saved_state = samp_a.state_dict()
    batches_rest_a = [samp_a._next_batch() for _ in range(10)]

    samp_b = w3.DeterministicWave4UpsampledBatchSampler(
        n_items, batch_size=8, wave4_mask=w4_mask, wave4_upsample_factor=2.0, seed=999
    )
    samp_b.load_state_dict(saved_state)
    batches_rest_b = [samp_b._next_batch() for _ in range(10)]
    assert batches_rest_a == batches_rest_b
    assert len(batches_first) == 4


# ---------------------------------------------------------------------------
# Part A.3: OMAR whitener conditioning (zca_eps_ratio_by_key + max_loud_w_norm)
# ---------------------------------------------------------------------------


def test_part_a3_omar_whitener_conditioning_and_resume_validation(tmp_path: Path):
    rng = np.random.default_rng(31)
    N, D = 256, 32
    loud = rng.normal(-10.0, 3.0, size=(N,)).astype(np.float64)
    l_c = loud - loud.mean()

    # Construct ill-conditioned omar_stems with tiny loudness slope -> unregularized loud_w_norm >> 100!
    base_omar = rng.normal(0.0, 0.2, size=(N, D))
    base_omar[:, 16:] *= 0.02  # strong anisotropy / ill-conditioning
    slope_omar = np.zeros(D, dtype=np.float64)
    slope_omar[20] = 0.002  # tiny loudness slope along low-variance tail dim
    omar_vecs = (base_omar + np.outer(l_c, slope_omar)).astype(np.float32)

    # Well-conditioned mulan with normal loudness slope
    base_mu = rng.normal(0.0, 1.0, size=(N, D))
    slope_mu = np.zeros(D, dtype=np.float64)
    slope_mu[0] = 0.25
    mu_vecs = (base_mu + np.outer(l_c, slope_mu)).astype(np.float32)

    w_unreg = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, zca_eps_ratio=0.05)
    rep_om_unreg = w_unreg.fit_key("omar_stems", omar_vecs, loudness=loud)
    assert rep_om_unreg["loud_w_norm"] > 50.0, f"Expected extreme unregularized loud_w_norm, got {rep_om_unreg}"

    w_reg = TeacherZCAWhitener(
        mode="zca",
        remove_loudness_pc=True,
        zca_eps_ratio=0.05,
        zca_eps_ratio_by_key={"omar_*": 0.10},
        max_loud_w_norm=10.0,
    )
    rep_om_reg = w_reg.fit_key("omar_stems", omar_vecs, loudness=loud)
    rep_mu_reg = w_reg.fit_key("mulan", mu_vecs, loudness=loud)

    assert rep_om_reg["zca_eps_ratio_used"] == pytest.approx(0.10)
    assert rep_mu_reg["zca_eps_ratio_used"] == pytest.approx(0.05)
    assert rep_om_reg["loud_w_norm"] <= 10.0 + 1e-4
    assert float(np.linalg.norm(w_reg.stats["omar_stems"]["loud_w"])) <= 10.0 + 1e-4

    # Condition number of omar_stems ZCA matrix must strictly improve with higher eps_ratio=0.10
    cond_unreg = float(np.linalg.cond(w_unreg.stats["omar_stems"]["zca_mat"]))
    cond_reg = float(np.linalg.cond(w_reg.stats["omar_stems"]["zca_mat"]))
    assert cond_reg < cond_unreg

    # Save / reload roundtrip + CompiledTeacherWhitener exact parity
    wp = w_reg.save(tmp_path / "stage1_teacher_whitener.npz")
    w_loaded = TeacherZCAWhitener.load(wp)
    assert w_loaded.zca_eps_ratio_by_key == {"omar_*": 0.10}
    assert w_loaded.max_loud_w_norm == pytest.approx(10.0)

    x_t = torch.from_numpy(omar_vecs[:8])
    out_np = w_loaded.transform_key("omar_stems", omar_vecs[:8])
    out_pt = w_loaded.transform_tensor("omar_stems", x_t).numpy()
    out_comp = CompiledTeacherWhitener(w_loaded)({"omar_stems": x_t})["omar_stems"].numpy()
    assert np.allclose(out_np, out_pt, atol=1e-5)
    assert np.allclose(out_np, out_comp, atol=1e-5)

    # Resume validation catches mismatch on omar_zca_eps_ratio or max_loud_w_norm (fail closed!)
    tcfg_ok = w3.TrainV2Config.v231_defaults(whitener_omar_zca_eps_ratio=0.10, whitener_max_loud_w_norm=10.0)
    reloaded, _ = w3._reload_and_validate_resume_whitener(
        tmp_path / "ckpt.pt", {"teacher_whitener_path": str(wp)}, tcfg_ok, tmp_path
    )
    assert reloaded.max_loud_w_norm == pytest.approx(10.0)

    tcfg_bad_eps = w3.TrainV2Config.v231_defaults(whitener_omar_zca_eps_ratio=0.20, whitener_max_loud_w_norm=10.0)
    with pytest.raises(ValueError, match="zca_eps_ratio_by_key"):
        w3._reload_and_validate_resume_whitener(
            tmp_path / "ckpt.pt", {"teacher_whitener_path": str(wp)}, tcfg_bad_eps, tmp_path
        )

    tcfg_bad_cap = w3.TrainV2Config.v231_defaults(whitener_omar_zca_eps_ratio=0.10, whitener_max_loud_w_norm=5.0)
    with pytest.raises(ValueError, match="max_loud_w_norm"):
        w3._reload_and_validate_resume_whitener(
            tmp_path / "ckpt.pt", {"teacher_whitener_path": str(wp)}, tcfg_bad_cap, tmp_path
        )


# ---------------------------------------------------------------------------
# Part B.1 & B.2: 512-d Stage-2 CF, acoustic residual, hybrid loss, #621 interop
# ---------------------------------------------------------------------------


def test_part_b1_stage2_cf512_svd384_acoustic_residual_and_ckpt_compat(tmp_path: Path):
    # Legacy defaults remain 256 / 64 / False
    c_leg = EncoderV2BaseConfig.v23_w4_wide()
    assert c_leg.cf_dim == 256
    assert c_leg.mrl_dims == (64, 128, 256)
    assert c_leg.svd_dim == 64
    assert c_leg.use_acoustic_cf_residual is False

    # v2.3.1 preset uses 512 / (64,128,256,512) / 384 / True
    c_231 = EncoderV2BaseConfig.v231_w4_wide()
    assert c_231.cf_dim == 512
    assert c_231.mrl_dims == (64, 128, 256, 512)
    assert c_231.svd_dim == 384
    assert c_231.use_acoustic_cf_residual is True

    torch.manual_seed(41)
    cfg = _tiny_v231_cfg(cf_dim=512, mrl_dims=(64, 128, 256, 512), svd_dim=384, use_acoustic_cf_residual=True)
    model = EncoderV2Base(cfg).eval()
    feats = torch.randn(4, 240, 96)
    aux = torch.randn(4, 96, 4)

    with torch.no_grad():
        out_live = model.forward_features(feats, aux, return_teacher=True, include_cf=True)
        frozen = model.extract_frozen_cf_inputs(feats, aux)
        out_frozen = model.forward_cf_from_frozen_features(frozen, return_svd=True)

    assert out_live["cf_emb"].shape == (4, 512)
    assert out_live["cf_svd"].shape == (4, 384)
    assert torch.allclose(out_live["cf_emb"].norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(out_live["cf_svd"].norm(dim=-1), torch.ones(4), atol=1e-5)
    assert float((out_live["cf_emb"] - out_frozen["cf_emb"]).abs().max().item()) < 1e-5
    assert float((out_live["cf_svd"] - out_frozen["cf_svd"]).abs().max().item()) < 1e-5

    # Checkpoint roundtrip auto-reconstructs cf_dim=512 + use_acoustic_cf_residual=True
    ckpt_p = save_v2_checkpoint(tmp_path / "v231_s2.pt", model=model, step=10, stage="stage2")
    loaded = load_v2_checkpoint(ckpt_p, model=None, restore_rng=False)
    m_rec: EncoderV2Base = loaded["model"].eval()
    assert m_rec.cfg.cf_dim == 512
    assert m_rec.cfg.mrl_dims == (64, 128, 256, 512)
    assert m_rec.cfg.svd_dim == 384
    assert m_rec.cfg.use_acoustic_cf_residual is True
    with torch.no_grad():
        out_rec = m_rec.forward_features(feats, aux, return_teacher=True, include_cf=True)
    assert float((out_live["cf_emb"] - out_rec["cf_emb"]).abs().max().item()) == 0.0

    # Upgrade legacy 256-d Stage-1 checkpoint -> 512-d Stage-2 model cleanly via allow_cf_branch_reinit=True
    cfg_256 = _tiny_v231_cfg(cf_dim=256, mrl_dims=(64, 128, 256), svd_dim=64, use_acoustic_cf_residual=False)
    m_s1_256 = EncoderV2Base(cfg_256).eval()
    with torch.no_grad():
        s1_before = m_s1_256.forward_features(feats, aux, return_teacher=False, include_cf=False)
    s1_ckpt = save_v2_checkpoint(tmp_path / "legacy_s1_256.pt", model=m_s1_256, step=50, stage="stage1")

    m_s2_512 = EncoderV2Base(cfg).eval()
    # Strict default MUST fail closed on shape mismatch
    with pytest.raises(RuntimeError):
        load_v2_checkpoint(s1_ckpt, model=m_s2_512, restore_rng=False, allow_cf_branch_reinit=False)
    # Explicit Stage-2 CF upgrade loads 100% of Stage-1 weights identically while reinitializing cf_branch
    load_v2_checkpoint(s1_ckpt, model=m_s2_512, restore_rng=False, allow_cf_branch_reinit=True)
    with torch.no_grad():
        s1_after = m_s2_512.forward_features(feats, aux, return_teacher=False, include_cf=False)
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "stem_active", "dynamics_16"):
        assert float((s1_before[k] - s1_after[k]).abs().max().item()) == 0.0


def test_part_b2_hybrid_sym_infonce_siglip_scale_floor_geo_anchor_and_mutants():
    torch.manual_seed(53)
    B, D = 8, 512
    za = torch.nn.functional.normalize(torch.randn(B, D), dim=-1).requires_grad_(True)
    zb = torch.nn.functional.normalize(torch.randn(B, D), dim=-1).requires_grad_(True)
    mu_a = torch.nn.functional.normalize(torch.randn(B, 512), dim=-1).requires_grad_(True)
    mu_b = torch.nn.functional.normalize(torch.randn(B, 512), dim=-1).requires_grad_(True)
    svd_pred_a = torch.nn.functional.normalize(torch.randn(B, 384), dim=-1).requires_grad_(True)
    svd_pred_b = torch.nn.functional.normalize(torch.randn(B, 384), dim=-1).requires_grad_(True)
    svd_tgt_a = torch.randn(B, 384)
    svd_tgt_b = torch.randn(B, 384)
    svd_tgt_a[0].zero_()  # missing SVD row -> must be masked safely

    out_a = {"cf_emb": za, "mulan_emb": mu_a, "clap2_emb": mu_a, "mert_emb": mu_a, "cf_svd": svd_pred_a}
    out_b = {"cf_emb": zb, "mulan_emb": mu_b, "clap2_emb": mu_b, "mert_emb": mu_b, "cf_svd": svd_pred_b}
    artists = torch.arange(B, dtype=torch.long)

    # 1. Scale floor mutant: force logit_scale below min_logit_scale=10.0 -> clamped identically to 10.0
    crit_low = EncoderV2Stage2Loss(
        init_scale=14.0,
        min_logit_scale=10.0,
        siglip_weight=0.30,
        sym_infonce_weight=0.70,
        geo_anchor_weight=0.10,
        svd_weight=0.25,
        mrl_dims=(64, 128, 256, 512),
    )
    crit_at_floor = EncoderV2Stage2Loss(
        init_scale=10.0,
        min_logit_scale=10.0,
        siglip_weight=0.30,
        sym_infonce_weight=0.70,
        geo_anchor_weight=0.10,
        svd_weight=0.25,
        mrl_dims=(64, 128, 256, 512),
    )
    with torch.no_grad():
        for k in crit_low.core.logit_scale_by_dim:
            crit_low.core.logit_scale_by_dim[k].fill_(math.log(2.0))  # below 10.0!
            crit_at_floor.core.logit_scale_by_dim[k].fill_(math.log(10.0))

    loss_low, m_low = crit_low(
        out_a, out_b, artist_a=artists, artist_b=artists, svd_target_a=svd_tgt_a, svd_target_b=svd_tgt_b
    )
    loss_floor, _ = crit_at_floor(
        out_a, out_b, artist_a=artists, artist_b=artists, svd_target_a=svd_tgt_a, svd_target_b=svd_tgt_b
    )
    assert float((loss_low - loss_floor).abs().item()) < 1e-6
    assert m_low["loss_sym_infonce"] > 0.0
    assert "loss_sym_infonce_d512" in m_low
    assert m_low["loss_siglip"] > 0.0
    assert m_low["loss_geo_anchor"] >= 0.0
    assert m_low["loss_svd"] > 0.0

    # 2. Gradient isolation: geo_anchor + FALCON must NEVER backprop into detached Stage-1 acoustic heads
    loss_low.backward()
    assert za.grad is not None and torch.isfinite(za.grad).all() and float(za.grad.abs().max().item()) > 0.0
    assert svd_pred_a.grad is not None and torch.isfinite(svd_pred_a.grad).all()
    assert float(svd_pred_a.grad[0].abs().max().item()) == 0.0, "Zero-norm missing SVD row must have zero grad"
    assert mu_a.grad is None, "Detached acoustic heads must never receive Stage-2 loss gradients"

    # 3. Rank-collapse mutant on neg_geo_anchor_loss: collapsed cf_emb gets huge penalty vs matching geometry
    orth_q, _ = torch.linalg.qr(torch.randn(D, B))
    orth_vecs = orth_q.T  # (B, D) mutually orthogonal -> off-diag cos == 0
    audio_sim_orth = orth_vecs @ orth_vecs.T
    collapsed = torch.ones((B, D)) / math.sqrt(D)  # all pair cosines == 1.0
    l_geo_match = crit_at_floor.neg_geo_anchor_loss(orth_vecs, orth_vecs, audio_sim_orth)
    l_geo_collapse = crit_at_floor.neg_geo_anchor_loss(collapsed, collapsed, audio_sim_orth)
    assert float(l_geo_match.item()) < 1e-10
    assert float(l_geo_collapse.item()) > 0.9


def test_part_b2_621_unfrozen_hardneg_llrd_and_cached_steps_with_cf512():
    torch.manual_seed(61)
    cfg = _tiny_v231_cfg(
        cf_dim=512, mrl_dims=(64, 128, 256, 512), svd_dim=384, use_acoustic_cf_residual=True, n_layers=2
    )
    model = EncoderV2Base(cfg)
    feats_a = torch.randn(4, 240, 96)
    aux_a = torch.randn(4, 96, 4)
    feats_b = torch.randn(4, 240, 96)
    aux_b = torch.randn(4, 96, 4)
    feats_hn = torch.randn(4, 2, 240, 96)
    aux_hn = torch.randn(4, 2, 96, 4)
    hn_valid = torch.ones(4, 2, dtype=torch.bool)
    svd_a = torch.randn(4, 384)
    svd_b = torch.randn(4, 384)
    artists = torch.arange(4, dtype=torch.long)

    # Path 1: Frozen-trunk cached Stage-2 step (0.0 acoustic drift + finite loss)
    model.eval()
    with torch.no_grad():
        s1_before = {
            k: v.clone()
            for k, v in model.forward_features(feats_a, aux_a, return_teacher=False, include_cf=False).items()
        }
        frozen_a = model.extract_frozen_cf_inputs(feats_a, aux_a)
        frozen_b = model.extract_frozen_cf_inputs(feats_b, aux_b)

    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss(
        init_scale=14.0,
        min_logit_scale=10.0,
        siglip_weight=0.30,
        sym_infonce_weight=0.70,
        geo_anchor_weight=0.10,
        svd_weight=0.25,
        anchor_weight=0.20,
        mrl_dims=(64, 128, 256, 512),
    )
    opt_frozen = build_v2_adamw(model, crit2, lr=1e-3, stage="stage2")
    ema_cf = CFOnlyModelEMA(model, decay=0.9)
    m_cached = stage2_v2_cached_train_step(
        model,
        crit2,
        opt_frozen,
        frozen_a=frozen_a,
        frozen_b=frozen_b,
        artist_a=artists,
        artist_b=artists,
        svd_target_a=svd_a,
        svd_target_b=svd_b,
        ema=ema_cf,
        return_metrics=True,
    )
    assert math.isfinite(m_cached["loss_total"])
    assert m_cached["loss_sym_infonce"] > 0.0
    assert m_cached["loss_geo_anchor"] >= 0.0
    model.eval()
    with torch.no_grad():
        s1_after = model.forward_features(feats_a, aux_a, return_teacher=False, include_cf=False)
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "stem_active", "dynamics_16"):
        assert float((s1_before[k] - s1_after[k]).abs().max().item()) == 0.0

    # Path 2: #621 unfrozen top-1 block + LLRD + Stage1AcousticAnchorRef + [B, K] hard negs
    anchor_ref = build_stage1_anchor_reference(model)
    unfrozen = model.enter_stage2_unfrozen_trunk(1)
    assert unfrozen == (1,)
    opt_unfrozen = build_v2_adamw(model, crit2, lr=1e-3, trunk_lr=1e-4, lr_decay=0.85, stage="stage2")
    # Verify acoustic_cf_res_gate is in no_decay group (weight_decay == 0.0)
    gate_id = id(model.cf_branch.acoustic_cf_res_gate)
    gate_wds = [g["weight_decay"] for g in opt_unfrozen.param_groups if any(id(p) == gate_id for p in g["params"])]
    assert gate_wds == [0.0]

    m_unfrozen = stage2_v2_train_step(
        model,
        crit2,
        opt_unfrozen,
        feats_a=feats_a,
        aux_a=aux_a,
        feats_b=feats_b,
        aux_b=aux_b,
        feats_hard_neg=feats_hn,
        aux_hard_neg=aux_hn,
        hard_neg_valid=hn_valid,
        anchor_ref=anchor_ref,
        artist_a=artists,
        artist_b=artists,
        svd_target_a=svd_a,
        svd_target_b=svd_b,
        return_metrics=True,
    )
    assert math.isfinite(m_unfrozen["loss_total"])
    assert m_unfrozen["loss_anchor"] >= 0.0
    assert m_unfrozen["loss_hard_neg_infonce"] > 0.0
    assert m_unfrozen["loss_sym_infonce"] > 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in model.layers[1].parameters())
    assert all(p.grad is None for p in model.layers[0].parameters())


# ---------------------------------------------------------------------------
# Part B.3: End-to-end cf_dim=512 compatibility + #622 GradCache + ONNX
# ---------------------------------------------------------------------------


def test_part_b3_downstream_cf512_views_store_tastexfmr_onnx_and_622_gradcache(tmp_path: Path):
    rng = np.random.default_rng(71)

    # 1. v2_suite.build_encoder_views & v2_inductive_eval.build_rich_encoder_views preserve full 512-d CF (no 256 truncation!)
    N = 40
    emb_512_p = tmp_path / "emb_512.npz"
    np.savez(
        emb_512_p,
        clap2_emb=rng.normal(size=(N, 3, 512)).astype(np.float32),
        mulan_emb=rng.normal(size=(N, 3, 512)).astype(np.float32),
        mert_emb=rng.normal(size=(N, 3, 512)).astype(np.float32),
        stream_mix=rng.normal(size=(N, 3, 256)).astype(np.float32),
        stream_stems=rng.normal(size=(N, 3, 4, 256)).astype(np.float32),
        stem_active=rng.uniform(0.1, 0.9, size=(N, 3, 4)).astype(np.float32),
        dynamics=rng.normal(size=(N, 3, 16)).astype(np.float32),
        acoustic_mrl_emb=rng.normal(size=(N, 3, 256)).astype(np.float32),
        cf_emb=rng.normal(size=(N, 3, 512)).astype(np.float32),
    )
    views_s, health_s = build_encoder_views(emb_512_p, include_cf=True)
    assert views_s["cf_s"].shape == (N, 512)
    assert "cf_emb_d512" in health_s
    views_r, health_r, _ = build_rich_encoder_views(emb_512_p, include_cf_enc=True)
    assert "cf_emb_d512_raw" in health_r["raw"]
    assert views_r["cf_enc_s"].shape[0] == N

    # Legacy 256-d emb cache still produces 256-d
    emb_256_p = tmp_path / "emb_256.npz"
    np.savez(
        emb_256_p,
        clap2_emb=rng.normal(size=(N, 3, 512)).astype(np.float32),
        mulan_emb=rng.normal(size=(N, 3, 512)).astype(np.float32),
        mert_emb=rng.normal(size=(N, 3, 512)).astype(np.float32),
        stream_mix=rng.normal(size=(N, 3, 256)).astype(np.float32),
        stream_stems=rng.normal(size=(N, 3, 4, 256)).astype(np.float32),
        stem_active=rng.uniform(0.1, 0.9, size=(N, 3, 4)).astype(np.float32),
        dynamics=rng.normal(size=(N, 3, 16)).astype(np.float32),
        cf_emb=rng.normal(size=(N, 3, 256)).astype(np.float32),
    )
    views_256, health_256 = build_encoder_views(emb_256_p, include_cf=True)
    assert views_256["cf_s"].shape == (N, 256)
    assert "cf_emb_d256" in health_256

    # 2. CatalogAudioStore + TasteXfmr + p9_tastexfmr_worker auto-detect cf_dim=512
    cat_p = tmp_path / "catalog_512.npz"
    np.savez(
        cat_p,
        stream_compact=rng.normal(size=(16, 5, 6, 256)).astype(np.float16),
        stem_active=rng.uniform(0.0, 1.0, size=(16, 6, 4)).astype(np.float16),
        dynamics_16=rng.normal(size=(16, 16)).astype(np.float16),
        trajectory=rng.normal(size=(16, 6)).astype(np.float16),
        global_acoustic=rng.normal(size=(16, 1536)).astype(np.float16),
        acoustic_mrl_emb=rng.normal(size=(16, 256)).astype(np.float16),
        cf_emb=rng.normal(size=(16, 512)).astype(np.float16),
    )
    store = CatalogAudioStore.from_path(cat_p, include_cf=True)
    assert store.cf_emb is not None and store.cf_emb.shape == (16, 512)

    p9_cfg = p9.P9WorkerConfig(preset="tiny", v22_all_heads=True, cf_mode="s1_cf")
    mcfg_512 = p9.build_p9_model_config(p9_cfg, detected_cf_dim=int(store.cf_emb.shape[-1]))
    assert mcfg_512.cf_dim == 512
    mcfg_256_default = p9.build_p9_model_config(p9_cfg)
    assert mcfg_256_default.cf_dim == 256

    taste_model = UserTasteTransformer(mcfg_512)
    batch = make_synthetic_taste_batch(mcfg_512, batch_size=2, hist_len=4, n_candidates=4, seed=7)
    out_t = taste_model(
        batch["hist_audio"],
        batch["hist_engagement"],
        batch["hist_mask"],
        cand_audio=batch["cand_audio"],
    )
    assert out_t["logits"].shape == (2, 4) and torch.isfinite(out_t["logits"]).all()

    # 3. AlignedStage2CFDataset loads svd_384 dynamically (and preserves legacy svd_64)
    manifest_p = tmp_path / "bench_train_manifest.json"
    manifest_rows = [
        {"local_idx": i, "orig_idx": 100 + i, "artist_id": i % 4, "chunks": [f"c_{i}"]}
        for i in range(8)
    ]
    manifest_p.write_text(json.dumps(manifest_rows), encoding="utf-8")
    s2_targets_p = tmp_path / "stage2_cf_targets.npz"
    np.savez(
        s2_targets_p,
        orig_train_indices=np.arange(100, 108, dtype=np.int64),
        svd_384=rng.normal(size=(8, 384)).astype(np.float32),
        svd_mask=np.ones(8, dtype=bool),
        pairs=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]], dtype=np.int64),
        weights=np.ones(7, dtype=np.float32),
    )
    s2_ds = w3.AlignedStage2CFDataset(manifest_p, stage2_cf_targets_path=s2_targets_p, svd_dim=384)
    assert s2_ds.svd_targets is not None and s2_ds.svd_targets.shape == (8, 384)
    sample_b = s2_ds.sample_aligned_pairs(4)
    assert sample_b["svd_target_a"].shape == (4, 384)

    # 4. #622 GradCache exact 3-pass co-training with EncoderV2Base(cf_dim=512) + UserTasteTransformer(cf_dim=512)
    enc_cfg = _tiny_v231_cfg(
        cf_dim=512,
        mrl_dims=(64, 128, 256, 512),
        svd_dim=384,
        use_acoustic_cf_residual=True,
        with_teacher_heads=False,
        n_layers=2,
    )
    enc_512 = EncoderV2Base(enc_cfg)
    taste_cfg_512 = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dim=512, cf_dropout_prob=0.0)
    taste_512 = UserTasteTransformer(taste_cfg_512)
    n_tracks = 10
    feats_u8 = torch.randint(0, 256, (n_tracks, 240, 48), dtype=torch.uint8)
    lo_sc = torch.stack(
        [torch.full((n_tracks, 240), -1.0, dtype=torch.float32), torch.full((n_tracks, 240), 1.0 / 128.0, dtype=torch.float32)],
        dim=-1,
    )
    aux_fp16 = torch.randn(n_tracks, 48, 4).to(torch.float16)
    fe_store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    gc_batch = {
        "hist_item_idx": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.int64),
        "cand_item_idx": torch.tensor([[5, 6, 7, 8], [1, 6, 7, 8]], dtype=torch.int64),
        "hist_engagement": ImplicitEngagement(
            completion_ratio=torch.tensor([[0.9, 0.1, 0.9, 0.9], [0.15, 0.9, 0.9, 0.9]], dtype=torch.float32),
            play_count=torch.ones((2, 4), dtype=torch.float32),
            recency_sec=torch.linspace(3600.0, 60.0, 4).unsqueeze(0).expand(2, -1).clone(),
            delta_prev_sec=torch.full((2, 4), 210.0, dtype=torch.float32),
            session_boundary=torch.zeros((2, 4), dtype=torch.float32),
        ),
        "hist_mask": torch.ones((2, 4), dtype=torch.bool),
        "pos_mask": torch.tensor([[True, False, False, False], [True, False, False, False]], dtype=torch.bool),
        "cand_valid_mask": torch.ones((2, 4), dtype=torch.bool),
        "skip_cand_mask": torch.tensor([[False, True, False, False], [False, True, False, False]], dtype=torch.bool),
    }
    gc_trainer = GradCacheCoTrainer(
        enc_512,
        taste_512,
        fe_store,
        GradCacheCoTrainConfig(
            u_static=8,
            micro_bs=2,
            encoder_unfreeze_blocks=1,
            anchor_weight=0.0,
            use_bf16=False,
            use_compile=False,
            encoder_eval_mode=True,
        ),
        loss_cfg=TasteLossConfig(),
        device="cpu",
        use_ema=False,
    )
    gc_metrics = gc_trainer.step(gc_batch, step_optimizers=False)
    assert math.isfinite(gc_metrics["loss_taste"])
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in enc_512.cf_branch.parameters())

    # 5. ONNX export + MRL d64/d128/d256/d512 parity on cf_dim=512 model
    enc_onnx = EncoderV2Base(
        _tiny_v231_cfg(
            cf_dim=512,
            mrl_dims=(64, 128, 256, 512),
            svd_dim=384,
            use_acoustic_cf_residual=True,
            with_teacher_heads=False,
            chunk_samples=24_000,
        )
    ).eval()
    onnx_p = export_v2_fp32_onnx(enc_onnx, tmp_path / "v231_cf512.onnx", chunk_samples=24_000)
    parity = verify_v2_onnx_parity(enc_onnx, onnx_p, chunk_samples=24_000, min_cosine=0.999)
    assert set(parity["cf_emb"]["mrl_cosines"].keys()) == {"d64", "d128", "d256", "d512"}
    assert parity["cf_emb"]["mrl_cosines"]["d512"] >= 0.999


# ---------------------------------------------------------------------------
# Zero Dynamo Graph Breaks (Stage-1 + Stage-2 Cached + Stage-2 Unfrozen)
# ---------------------------------------------------------------------------


def test_zero_dynamo_graph_breaks_stage1_and_stage2_v231():
    torch.manual_seed(83)
    B = 4
    cfg = _tiny_v231_cfg(
        cf_dim=512, mrl_dims=(64, 128, 256, 512), svd_dim=384, use_acoustic_cf_residual=True, n_layers=2
    )
    model = EncoderV2Base(cfg).train()
    feats = torch.randn(B, 240, 96)
    aux = torch.randn(B, 96, 4)

    # 1. Stage-1 forward + loss + CompiledTeacherWhitener (with loudness_norm_mask, omar eps, max_loud_w_norm)
    rng = np.random.default_rng(5)
    whitener = TeacherZCAWhitener(
        mode="zca",
        remove_loudness_pc=True,
        zca_eps_ratio=0.05,
        zca_eps_ratio_by_key={"omar_*": 0.10},
        max_loud_w_norm=10.0,
    )
    loud_fit = rng.normal(-10.0, 3.0, size=(32,))
    nm_fit = np.array([i % 2 == 0 for i in range(32)], dtype=bool)
    whitener.fit_key("mulan", rng.normal(size=(32, 512)).astype(np.float32), loudness=loud_fit, loudness_norm_mask=nm_fit)
    whitener.fit_key("omar_mix_k", rng.normal(size=(32, 6, 1024)).astype(np.float32), loudness=loud_fit, loudness_norm_mask=nm_fit)

    crit1 = EncoderV2Stage1Loss(
        teacher_weights={"clap2": 3.0, "mulan": 3.0},
        weight_floors={"clap2": 3.3, "mulan": 3.3},
        log_var_upper_bounds={"clap2": -0.10, "mulan": -0.10},
        rel_cos_weight=0.25,
        rel_cos_loss_type="mse",
    )
    s1_mod = Stage1ForwardLossModule(model, crit1, teacher_whitener=CompiledTeacherWhitener(whitener))
    targets = _make_stage1_targets(B, seed=12)
    exp_s1 = torch._dynamo.explain(s1_mod)(feats, aux, targets)
    assert exp_s1.graph_break_count == 0, f"Stage-1 Dynamo graph breaks: {exp_s1.break_reasons}"

    # 2. Stage-2 cached forward + hybrid SymInfoNCE/SigLIP2 + geo_anchor + 384-d SVD
    model.eval()
    with torch.no_grad():
        frozen_a = model.extract_frozen_cf_inputs(feats, aux)
        frozen_b = model.extract_frozen_cf_inputs(feats + 0.1, aux)
    model.enter_stage2_frozen_trunk()
    model.train()
    crit2 = EncoderV2Stage2Loss(
        init_scale=14.0,
        min_logit_scale=10.0,
        siglip_weight=0.30,
        sym_infonce_weight=0.70,
        geo_anchor_weight=0.10,
        svd_weight=0.25,
        anchor_weight=0.20,
        mrl_dims=(64, 128, 256, 512),
    )
    artists = torch.arange(B, dtype=torch.long)
    svd_a = torch.randn(B, 384)
    svd_b = torch.randn(B, 384)
    s2_cached_mod = Stage2CachedForwardLossModule(model, crit2)
    exp_s2_c = torch._dynamo.explain(s2_cached_mod)(
        frozen_a,
        frozen_b,
        artist_a=artists,
        artist_b=artists,
        svd_target_a=svd_a,
        svd_target_b=svd_b,
        need_svd=True,
    )
    assert exp_s2_c.graph_break_count == 0, f"Stage-2 cached Dynamo graph breaks: {exp_s2_c.break_reasons}"

    # 3. Stage-2 unfrozen forward + anchor + [B, K] hard negs + hybrid loss
    anchor_ref = build_stage1_anchor_reference(model)
    model.enter_stage2_unfrozen_trunk(1)
    model.train()
    s2_unfrozen_mod = Stage2UnfrozenForwardLossModule(model, crit2, anchor_ref=anchor_ref)
    feats_hn = torch.randn(B, 2, 240, 96)
    aux_hn = torch.randn(B, 2, 96, 4)
    hn_valid = torch.ones(B, 2, dtype=torch.bool)
    exp_s2_u = torch._dynamo.explain(s2_unfrozen_mod)(
        feats,
        aux,
        feats + 0.1,
        aux,
        feats_hard_neg=feats_hn,
        aux_hard_neg=aux_hn,
        hard_neg_valid=hn_valid,
        artist_a=artists,
        artist_b=artists,
        svd_target_a=svd_a,
        svd_target_b=svd_b,
        need_svd=True,
    )
    assert exp_s2_u.graph_break_count == 0, f"Stage-2 unfrozen Dynamo graph breaks: {exp_s2_u.break_reasons}"


# ---------------------------------------------------------------------------
# Gate Blocker 1: `stage2_wide_cf_pairs.npz` `orig_train_indices` remapping
# ---------------------------------------------------------------------------


def test_blocker1_wide_pairs_orig_train_indices_remapping_and_real_artifact(tmp_path: Path) -> None:
    """Blocker 1: remaps local manifest `pairs` via `orig_train_indices` before `orig_to_local`, failing closed on bad inputs."""
    from eigenrhythm.encoder_v2.hard_neg_miner import load_wide_stage2_pairs

    # 1. Synthetic #618-formatted .npz: pairs in local manifest index space [0, M) with non-contiguous orig_train_indices
    #    (gaps like real 138,223 vs 141,781) and NO `index_space` key.
    file_orig_ids = np.array([10, 12, 17, 25, 31, 40, 55, 62], dtype=np.int32)
    # Local indices in file space: 0..7; artists: 0..3 (track 0 & 4 share artist 0 to verify same-artist filtering)
    file_artists = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)
    raw_pairs = np.array(
        [
            [0, 1],  # orig (10, 12) -> diff artist -> keep
            [2, 5],  # orig (17, 40) -> diff artist -> keep
            [3, 7],  # orig (25, 62) -> same artist 3 -> drop
            [0, 4],  # orig (10, 31) -> same artist 0 -> drop
            [6, 1],  # orig (55, 12) -> diff artist -> keep
        ],
        dtype=np.int32,
    )
    raw_weights = np.array([0.8, 0.5, 0.9, 0.7, 0.4], dtype=np.float32)
    syn_npz = tmp_path / "stage2_wide_cf_pairs_syn.npz"
    np.savez(
        syn_npz,
        pairs=raw_pairs,
        weights=raw_weights,
        orig_train_indices=file_orig_ids,
        track_artist_id=file_artists,
    )

    # Worker manifest uses a DIFFERENT permuted local ordering of the same orig IDs (+ an extra track orig=99)
    worker_orig_ids = np.array([99, 62, 12, 55, 10, 40, 25, 31, 17], dtype=np.int64)
    worker_orig_to_local = {int(o): i for i, o in enumerate(worker_orig_ids)}
    orig_to_artist = {int(o): int(a) for o, a in zip(file_orig_ids, file_artists)}
    worker_artist_id = np.array([orig_to_artist.get(int(o), 999) for o in worker_orig_ids], dtype=np.int64)

    tbl = load_wide_stage2_pairs(
        syn_npz,
        orig_to_local=worker_orig_to_local,
        n_tracks=len(worker_orig_ids),
        local_artist_id=worker_artist_id,
        exclude_same_artist_pos=True,
        index_space="auto",
    )
    assert tbl.metadata["remapped_via_orig_train_indices"] is True
    assert tbl.metadata["index_space"] == "orig"
    assert tbl.metadata["n_dropped_unaligned"] == 0
    assert tbl.metadata["n_dropped_same_artist"] == 2

    # Verify 100% exact edge preservation in orig space (0% shifted nodes, 0 same-artist pairs)
    got_orig_edges = [
        (int(worker_orig_ids[a]), int(worker_orig_ids[b]), round(float(w), 6))
        for a, b, w in zip(tbl.track_a, tbl.track_b, tbl.weights)
    ]
    expected_orig_edges = [
        (10, 12, 0.8),
        (17, 40, 0.5),
        (55, 12, 0.4),
    ]
    assert got_orig_edges == expected_orig_edges
    assert int((worker_artist_id[tbl.track_a] == worker_artist_id[tbl.track_b]).sum()) == 0

    # 2. Fail-closed adversarial mutants
    # (a) Explicit index_space="orig" on file with orig_train_indices and no file index_space="orig" -> ValueError
    with pytest.raises(ValueError, match="incompatible with explicit index_space='orig'"):
        load_wide_stage2_pairs(
            syn_npz,
            orig_to_local=worker_orig_to_local,
            n_tracks=len(worker_orig_ids),
            index_space="orig",
        )

    # (b) Out-of-bounds pair index >= len(orig_train_indices) -> ValueError
    oob_npz = tmp_path / "oob_pairs.npz"
    np.savez(
        oob_npz,
        pairs=np.array([[0, 8]], dtype=np.int32),
        weights=np.array([1.0], dtype=np.float32),
        orig_train_indices=file_orig_ids,
    )
    with pytest.raises(ValueError, match="outside \\[0, len\\(orig_train_indices\\)"):
        load_wide_stage2_pairs(oob_npz, orig_to_local=worker_orig_to_local, index_space="auto")

    # (c) Malformed orig_train_indices (float, 2D, negative, duplicate) -> ValueError
    for name, bad_oti in [
        ("float", file_orig_ids.astype(np.float32)),
        ("2d", file_orig_ids.reshape(2, 4)),
        ("neg", np.array([-1, 2, 3, 4], dtype=np.int32)),
        ("dup", np.array([10, 10, 17, 25], dtype=np.int32)),
    ]:
        bad_npz = tmp_path / f"bad_oti_{name}.npz"
        np.savez(
            bad_npz,
            pairs=np.array([[0, 1]], dtype=np.int32),
            weights=np.array([1.0], dtype=np.float32),
            orig_train_indices=bad_oti,
        )
        with pytest.raises(ValueError, match="Malformed orig_train_indices"):
            load_wide_stage2_pairs(bad_npz, orig_to_local=worker_orig_to_local, index_space="auto")

    # (d) File explicitly declares index_space="orig" + orig_train_indices:
    #     - incompatible endpoints absent from orig_train_indices -> fail closed
    bad_orig_declared = tmp_path / "bad_orig_declared.npz"
    np.savez(
        bad_orig_declared,
        pairs=np.array([[0, 1]], dtype=np.int32),  # 0 and 1 are NOT in file_orig_ids=[10, 12, ...]
        weights=np.array([1.0], dtype=np.float32),
        orig_train_indices=file_orig_ids,
        index_space=np.array("orig"),
    )
    with pytest.raises(ValueError, match="absent from orig_train_indices"):
        load_wide_stage2_pairs(bad_orig_declared, orig_to_local=worker_orig_to_local, index_space="auto")

    #     - valid orig endpoints with file index_space="orig" -> succeeds without double-remapping
    good_orig_declared = tmp_path / "good_orig_declared.npz"
    np.savez(
        good_orig_declared,
        pairs=np.array([[10, 12], [17, 40]], dtype=np.int32),
        weights=np.array([0.8, 0.5], dtype=np.float32),
        orig_train_indices=file_orig_ids,
        index_space=np.array("orig"),
    )
    tbl_declared = load_wide_stage2_pairs(
        good_orig_declared,
        orig_to_local=worker_orig_to_local,
        n_tracks=len(worker_orig_ids),
        local_artist_id=worker_artist_id,
        index_space="auto",
    )
    assert tbl_declared.metadata["remapped_via_orig_train_indices"] is False
    assert [
        (int(worker_orig_ids[a]), int(worker_orig_ids[b]))
        for a, b in zip(tbl_declared.track_a, tbl_declared.track_b)
    ] == [(10, 12), (17, 40)]

    # 3. Read-only real #618 artifact smoke & exact edge preservation check (when present locally)
    real_npz = Path(
        "/home/q/Development/Projects/music-discovery/outputs/lb_user_scale/stage2_wide_pairs/stage2_wide_cf_pairs.npz"
    )
    if real_npz.exists():
        with np.load(real_npz, allow_pickle=False) as z:
            real_pairs = z["pairs"].astype(np.int64)
            real_weights = z["weights"].astype(np.float32)
            real_orig = z["orig_train_indices"].astype(np.int64)
            real_art = z["track_artist_id"].astype(np.int64)
        real_o2l = {int(o): i for i, o in enumerate(real_orig.tolist())}
        real_tbl = load_wide_stage2_pairs(
            real_npz,
            orig_to_local=real_o2l,
            n_tracks=len(real_orig),
            local_artist_id=real_art,
            exclude_same_artist_pos=True,
            index_space="auto",
        )
        assert real_tbl.metadata["remapped_via_orig_train_indices"] is True
        assert real_tbl.metadata["n_dropped_unaligned"] == 0
        # Exact edge-by-edge match against ground-truth filtered local pairs (0% shifted nodes!)
        exp_keep = (
            (real_pairs[:, 0] != real_pairs[:, 1])
            & (real_weights > 0.0)
            & (real_art[real_pairs[:, 0]] != real_art[real_pairs[:, 1]])
        )
        assert real_tbl.n_pairs == int(exp_keep.sum())
        assert np.array_equal(real_tbl.track_a, real_pairs[exp_keep, 0])
        assert np.array_equal(real_tbl.track_b, real_pairs[exp_keep, 1])
        assert int((real_art[real_tbl.track_a] == real_art[real_tbl.track_b]).sum()) == 0
        # Explicit index_space="orig" must fail closed on real #618 file
        with pytest.raises(ValueError, match="incompatible with explicit index_space='orig'"):
            load_wide_stage2_pairs(
                real_npz,
                orig_to_local=real_o2l,
                n_tracks=len(real_orig),
                index_space="orig",
            )


# ---------------------------------------------------------------------------
# Gate Blocker 2: `allow_cf_branch_reinit=True, use_ema=True` EMA filtering
# ---------------------------------------------------------------------------


def test_blocker2_load_v2_checkpoint_cf_reinit_drops_all_cf_ema_weights(tmp_path: Path) -> None:
    """Blocker 2: when cf_branch is reinitialized, drop ALL cf_branch.* EMA shadow entries (including shape-matching ones)."""
    from eigenrhythm.encoder_v2.distill import ModelEMA, load_v2_checkpoint, save_v2_checkpoint
    from eigenrhythm.encoder_v2.model import EncoderV2Base

    torch.manual_seed(17)
    cfg_256 = _tiny_v231_cfg(cf_dim=256, mrl_dims=(64, 128, 256), svd_dim=64, use_acoustic_cf_residual=False)
    src_model = EncoderV2Base(cfg_256)
    ema = ModelEMA(src_model, decay=0.999)

    # Make EMA shadow unmistakably distinct from raw model_state on BOTH trunk and cf_branch
    with torch.no_grad():
        for k, v in ema.shadow.items():
            if k.startswith("cf_branch."):
                v.add_(7.5)
            else:
                v.add_(0.25)

    ckpt_path = tmp_path / "stage1_256_with_ema.pt"
    save_v2_checkpoint(ckpt_path, model=src_model, ema=ema, step=100, stage="stage1")

    # Upgrade to v2.3.1 512-d + svd_dim=384 + acoustic residual with use_ema=True
    torch.manual_seed(99)
    cfg_512 = _tiny_v231_cfg(cf_dim=512, mrl_dims=(64, 128, 256, 512), svd_dim=384, use_acoustic_cf_residual=True)
    dst_model = EncoderV2Base(cfg_512)
    fresh_cf_snapshot = {
        k: p.detach().clone()
        for k, p in dst_model.named_parameters()
        if k.startswith("cf_branch.")
    }
    assert len(fresh_cf_snapshot) > 0

    # Confirm there are shape-matching cf_branch.* params between 256-d and 512-d (e.g. tap_projs, side_blocks, fusion_*)
    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()
    shape_matching_cf_keys = [
        k for k in fresh_cf_snapshot
        if k in src_sd and tuple(src_sd[k].shape) == tuple(dst_sd[k].shape)
    ]
    assert len(shape_matching_cf_keys) > 0, "Expected shape-matching cf_branch.* layers to exercise Blocker 2"

    meta = load_v2_checkpoint(
        ckpt_path,
        model=dst_model,
        use_ema=True,
        allow_cf_branch_reinit=True,
    )
    assert meta["loaded_from_ema"] is True

    # 1. EVERY cf_branch.* parameter (including shape-matching tap_projs/side_blocks/fusion_*) MUST keep exact fresh init
    for k, fresh_val in fresh_cf_snapshot.items():
        cur_val = dict(dst_model.named_parameters())[k].detach()
        max_drift = float((cur_val - fresh_val).abs().max().item())
        assert max_drift == 0.0, f"Stale EMA leaked into cf_branch param {k}: max_drift={max_drift}"

    # 2. EVERY non-cf_branch.* parameter MUST match checkpoint EMA shadow with 0.0 drift
    n_trunk_checked = 0
    for k, p in dst_model.named_parameters():
        if k.startswith("cf_branch."):
            continue
        assert k in ema.shadow
        max_ema_drift = float((p.detach() - ema.shadow[k]).abs().max().item())
        assert max_ema_drift == 0.0, f"Non-cf_branch param {k} did not receive exact EMA weight: drift={max_ema_drift}"
        n_trunk_checked += 1
    assert n_trunk_checked > 0

    # 3. Regression check: matching cf_dim=256 checkpoint with allow_cf_branch_reinit=True, use_ema=True
    #    MUST still load cf_branch.* EMA weights!
    same_dst = EncoderV2Base(cfg_256)
    load_v2_checkpoint(ckpt_path, model=same_dst, use_ema=True, allow_cf_branch_reinit=True)
    for k, p in same_dst.named_parameters():
        assert float((p.detach() - ema.shadow[k]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Quick Hardening 1 & 2
# ---------------------------------------------------------------------------


def test_hardening1_rel_cos_loss_masks_invalid_nan_rows_before_normalize() -> None:
    """Hardening 1: direct `_pairwise_rel_cos_loss` with NaN/Inf in masked-out teacher rows stays finite; valid-row NaN fails closed."""
    from eigenrhythm.encoder_v2.distill import EncoderV2Stage1Loss

    torch.manual_seed(23)
    loss_fn = EncoderV2Stage1Loss(rel_cos_weight=0.25, rel_cos_loss_type="mse")
    B, D = 6, 32
    valid_mask = torch.tensor([True, False, True, True, False, True], dtype=torch.bool)

    student_clean = torch.randn(B, D, requires_grad=True)
    teacher_clean = torch.randn(B, D)
    teacher_clean[~valid_mask] = 0.0

    ref_loss, ref_active = loss_fn._pairwise_rel_cos_loss(student_clean, teacher_clean, valid_mask)
    assert torch.isfinite(ref_loss)
    assert float(ref_active.item()) == 1.0

    # Direct call with NaN and +Inf in masked-out teacher rows
    student_nan_test = student_clean.detach().clone().requires_grad_(True)
    teacher_masked_nan = teacher_clean.clone()
    teacher_masked_nan[1, :] = float("nan")
    teacher_masked_nan[4, :] = float("inf")

    masked_loss, masked_active = loss_fn._pairwise_rel_cos_loss(student_nan_test, teacher_masked_nan, valid_mask)
    assert torch.isfinite(masked_loss), f"Expected finite loss with NaN in masked-out rows, got {masked_loss}"
    assert float(masked_active.item()) == 1.0
    assert torch.allclose(masked_loss, ref_loss, atol=1e-6)

    masked_loss.backward()
    assert student_nan_test.grad is not None
    assert torch.isfinite(student_nan_test.grad).all()
    assert float(student_nan_test.grad[~valid_mask].abs().max().item()) == 0.0
    assert float(student_nan_test.grad[valid_mask].abs().max().item()) > 0.0

    # Adversarial mutant: NaN in a VALID teacher row MUST still produce non-finite loss (fail closed)
    teacher_valid_nan = teacher_clean.clone()
    teacher_valid_nan[0, 0] = float("nan")
    bad_loss, _ = loss_fn._pairwise_rel_cos_loss(student_clean.detach(), teacher_valid_nan, valid_mask)
    assert not torch.isfinite(bad_loss), "NaN in valid teacher row must fail closed (non-finite loss)"


def test_hardening2_acoustic_cf_residual_requires_cf_side_adapter() -> None:
    """Hardening 2: use_acoustic_cf_residual=True with cf_side_adapter=False raises ValueError (fail closed)."""
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    with pytest.raises(ValueError, match="use_acoustic_cf_residual=True requires cf_side_adapter=True"):
        EncoderV2BaseConfig(cf_side_adapter=False, use_acoustic_cf_residual=True)

    # Also verify EncoderV2Base.__init__ fails closed if config is mutated after __post_init__
    cfg = _tiny_v231_cfg(use_acoustic_cf_residual=False)
    cfg.cf_side_adapter = False
    cfg.use_acoustic_cf_residual = True
    with pytest.raises(ValueError, match="use_acoustic_cf_residual=True requires cf_side_adapter=True"):
        EncoderV2Base(cfg)

