"""Unit tests verifying all 5 Stage-2 CF, Stage2GatedCFSideAdapter, trajectory_delta, and p6 CSR fixes.

Covers (strictly CPU-only, 0 GPU, 0 Colab, 0 HF network):
  1. Stage-1 `ema_state` (`use_ema=True`) frozen into Stage-2 (+ fallback when absent) in
     `run_production_training` and `run_synthetic_pipeline_smoke`.
  2. `trajectory_delta` gated off & zero-initialized in `v2.2` (`use_trajectory_delta=False`),
     zero random noise injection even with pre-fix random weights, and `strict=True` checkpoint compat.
  3. `Stage2GatedCFSideAdapter` and `Stage2NonForgettingCFBranch` per-group RMS equalization
     eliminating the 15.8x RMSNorm scale crush with `0.0` acoustic drift and `0` Dynamo graph breaks.
  4. `AlignedStage2CFDataset` `t_source_id` balancing, inverse-frequency track debiasing, `0.0%`
     same-artist positive pairs, `neg_pairs` + `dup_or_collab_pairs` affecting loss & gradients, and
     optional strictly zero-leakage surgical artist-user positive pairs.
  5. `prepare_wave3_pack._extract_clean_p6_artist_csr_from_external_lb` recovering full LB2026
     artist-only users/interactions while stripping 100% of `eval_orig_ids` fail-closed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.encoder_v2.distill import (
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    Stage2CachedForwardLossModule,
    UnwrappedModelEMA,
    build_v2_adamw,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_cached_train_step,
)
from eigenrhythm.encoder_v2.model import (
    EncoderV2Base,
    EncoderV2BaseConfig,
    Stage2GatedCFSideAdapter,
    Stage2NonForgettingCFBranch,
)
from prepare_wave3_pack import (
    _derive_artist_csr_from_track_csr,
    _extract_clean_p6_artist_csr_from_external_lb,
)
from w3_train_worker import (
    AlignedStage2CFDataset,
    DiskFrontendMmapCache,
    PreflightConfig,
    TrainV2Config,
    run_production_training,
    run_synthetic_pipeline_smoke,
    split_stage2_cf_train_val,
    verify_stage2_acoustic_invariance,
)


def _tiny_v22_cfg(**overrides) -> EncoderV2BaseConfig:
    kw = dict(
        tier="base",
        arch_version="v2.2-w3-base",
        chunk_samples=48_000,
        d_model=64,
        n_early_layers=1,
        n_layers=2,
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
        with_acoustic_mrl_head=True,
        acoustic_mrl_dim=256,
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=48,
        cf_side_adapter_ffn_dim=96,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=4,
        isolate_dynamics_trunk=True,
        use_trajectory_delta=False,
        cf_per_group_norm=True,
        teacher_omar_dim=64,
        teacher_mert_dim=64,
        teacher_clap2_mid_dim=64,
        svd_dim=32,
        dropout=0.0,
        with_teacher_heads=True,
    )
    kw.update(overrides)
    return EncoderV2BaseConfig(**kw)


def _make_stage1_targets(cfg: EncoderV2BaseConfig, B: int, seed: int = 13) -> dict[str, torch.Tensor]:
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


def _elem_rms(x: torch.Tensor) -> float:
    return float(x.float().pow(2).mean().sqrt().item())


# ---------------------------------------------------------------------------
# Fix 1: Freeze Stage-1 `ema_state` (`use_ema=True`) into Stage-2 (+ fallback)
# ---------------------------------------------------------------------------


def test_fix1_stage2_freezes_stage1_ema_state_and_fallback(tmp_path: Path, caplog):
    torch.manual_seed(17)
    cfg = _tiny_v22_cfg()
    m1 = EncoderV2Base(cfg).train()
    ema = UnwrappedModelEMA(m1, decay=0.5)
    crit1 = EncoderV2Stage1Loss()
    opt1 = build_v2_adamw(m1, crit1, lr=3e-2, stage="stage1")
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    tgts = _make_stage1_targets(cfg, B=4, seed=17)
    for _ in range(2):
        stage1_v2_train_step(m1, crit1, opt1, targets=tgts, feats=feats, aux_stats=aux, ema=ema)

    raw_w = m1.mulan_head[1].weight.detach().clone()
    ema_w = ema.shadow["mulan_head.1.weight"].detach().clone()
    assert float((raw_w - ema_w).abs().max().item()) > 1e-4

    ckpt_with_ema = save_v2_checkpoint(tmp_path / "stage1_final.pt", model=m1, ema=ema, step=2, stage="stage1")
    ckpt_no_ema = save_v2_checkpoint(tmp_path / "stage1_no_ema.pt", model=m1, ema=None, step=2, stage="stage1")

    # Build tiny synthetic Stage-2 manifest + frontend cache + surgical NPZ
    n_tracks = 12
    manifest = [
        {
            "local_idx": i,
            "orig_idx": 100 + i,
            "key": f"track:{100 + i}",
            "artist_id": i % 6,
            "chunks": [f"c{i}_0.opus"],
        }
        for i in range(n_tracks)
    ]
    man_p = tmp_path / "bench_train_manifest.json"
    man_p.write_text(json.dumps(manifest), encoding="utf-8")

    # Simple surgical NPZ with cross-artist users
    t_rows = [[100 + i, 100 + ((i + 1) % n_tracks), 100 + ((i + 2) % n_tracks)] for i in range(n_tracks)]
    t_ptr = np.array([0] + list(np.cumsum([len(r) for r in t_rows])), dtype=np.int64)
    t_idx = np.array([x for r in t_rows for x in r], dtype=np.int32)
    t_cnt = np.ones_like(t_idx, dtype=np.int32)
    t_src = np.zeros(len(t_rows), dtype=np.int8)
    surg_p = tmp_path / "surgical.npz"
    np.savez(surg_p, t_ptr=t_ptr, t_idx=t_idx, t_cnt=t_cnt, t_source_id=t_src)

    s2_ds = AlignedStage2CFDataset(man_p, surgical_npz_path=surg_p, seed=7)

    # Create DiskFrontendMmapCache directly for Stage-2 probe/cache
    fe_dir = tmp_path / "s2_fe"
    fe_dir.mkdir()
    keys = [f"c{i}_0.opus" for i in range(n_tracks)]
    n_frames = cfg.chunk_samples // 250
    f_arr = np.random.default_rng(3).standard_normal((n_tracks, 240, n_frames)).astype(np.float16)
    a_arr = np.random.default_rng(4).standard_normal((n_tracks, n_frames, 4)).astype(np.float16)
    (fe_dir / "frontend_feats_fp16.bin").write_bytes(f_arr.tobytes())
    (fe_dir / "frontend_aux_fp16.bin").write_bytes(a_arr.tobytes())
    (fe_dir / "frontend_meta.json").write_text(
        json.dumps(
            {
                "keys": keys,
                "n_tracks": n_tracks,
                "n_samples": cfg.chunk_samples,
                "n_channels": 240,
                "n_frames": n_frames,
                "aux_dim": 4,
                "dtype": "float16",
            }
        ),
        encoding="utf-8",
    )
    fe_cache = DiskFrontendMmapCache(fe_dir, n_samples=cfg.chunk_samples)
    fe_cache.load_meta()

    # 1. Standalone Stage-2 with default stage2_init_from_ema=True freezes ema_state
    work_ema = tmp_path / "work_ema"
    tcfg_ema = TrainV2Config.v22_defaults(
        stage="stage2",
        device="cpu",
        work_dir=str(work_ema),
        batch_size=4,
        total_steps_stage2=2,
        stage2_use_frozen_cache=True,
        stage2_val_frac=0.0,
        use_compile=False,
        push_checkpoints_to_hf=False,
        ckpt_every_steps=0,
        resume_from=str(ckpt_with_ema),
    )
    caplog.clear()
    res_ema = run_production_training(
        tcfg_ema,
        stage2_dataset=s2_ds,
        stage2_opus_cache=fe_cache,
        model_cfg=cfg,
    )
    assert res_ema["stage2_init"]["source"] == "ema_state"
    assert res_ema["stage2_init"]["loaded_from_ema"] is True
    assert res_ema["stage2_init"]["max_diff_vs_model_state"] > 1e-4
    assert all(v == 0.0 for v in res_ema["stage2_invariance_diffs"].values())

    # Verify stage2_final.pt froze the exact EMA Stage-1 weights (NOT raw model_state!)
    m_loaded = EncoderV2Base(cfg)
    load_v2_checkpoint(work_ema / "stage2_final.pt", model=m_loaded, use_ema=False, restore_rng=False)
    assert float((m_loaded.mulan_head[1].weight.detach() - ema_w).abs().max().item()) == 0.0
    assert float((m_loaded.mulan_head[1].weight.detach() - raw_w).abs().max().item()) > 1e-4

    # 2. Fallback cleanly when ema_state is absent
    work_fb = tmp_path / "work_fb"
    tcfg_fb = TrainV2Config.v22_defaults(
        stage="stage2",
        device="cpu",
        work_dir=str(work_fb),
        batch_size=4,
        total_steps_stage2=1,
        stage2_use_frozen_cache=True,
        stage2_val_frac=0.0,
        use_compile=False,
        push_checkpoints_to_hf=False,
        ckpt_every_steps=0,
        resume_from=str(ckpt_no_ema),
    )
    res_fb = run_production_training(
        tcfg_fb,
        stage2_dataset=s2_ds,
        stage2_opus_cache=fe_cache,
        model_cfg=cfg,
    )
    assert res_fb["stage2_init"]["source"] == "model_state"
    assert res_fb["stage2_init"]["loaded_from_ema"] is False
    m_fb = EncoderV2Base(cfg)
    load_v2_checkpoint(work_fb / "stage2_final.pt", model=m_fb, use_ema=False, restore_rng=False)
    assert float((m_fb.mulan_head[1].weight.detach() - raw_w).abs().max().item()) == 0.0

    # 3. Smoke pipeline (`--stage both`) also freezes Stage-1 EMA weights into Stage-2
    smoke_cfg = TrainV2Config(
        version="v2.2",
        stage="both",
        device="cpu",
        work_dir=str(tmp_path / "work_smoke"),
        batch_size=4,
        total_steps_stage1=2,
        total_steps_stage2=1,
        ema_decay=0.5,
        stage2_init_from_ema=True,
        use_compile=False,
        push_checkpoints_to_hf=False,
    )
    smoke_res = run_synthetic_pipeline_smoke(
        smoke_cfg,
        model_cfg=cfg,
        n_samples=8,
        n_frames=144,
        preflight_cfg=PreflightConfig(
            warmup_steps=1,
            preflight_seconds=0.01,
            min_measured_steps=1,
            min_mfu_pct=0.0,
            verify_checkpoint_resume=False,
            verify_zero_leakage=False,
        ),
    )
    assert smoke_res["stage2_init"]["source"] == "ema_state"
    assert smoke_res["stage2_init"]["loaded_from_ema"] is True
    assert all(v == 0.0 for v in smoke_res["stage2_invariance_diffs"].values())


# ---------------------------------------------------------------------------
# Fix 2: Disable untrained `trajectory_delta` noise + strict checkpoint compat
# ---------------------------------------------------------------------------


def test_fix2_trajectory_delta_disabled_zeroed_and_strict_compat():
    # Config presets: v2.2 disables trajectory_delta, legacy v2.1 defaults True for compat
    assert EncoderV2BaseConfig.v22_base().use_trajectory_delta is False
    assert EncoderV2BaseConfig.base().use_trajectory_delta is True
    # Legacy dict without `use_trajectory_delta` key defaults True
    d_legacy = EncoderV2BaseConfig.base().to_dict()
    d_legacy.pop("use_trajectory_delta")
    assert EncoderV2BaseConfig.from_dict(d_legacy).use_trajectory_delta is True

    cfg_off = _tiny_v22_cfg(use_trajectory_delta=False)
    cfg_on = _tiny_v22_cfg(use_trajectory_delta=True)
    m_off = EncoderV2Base(cfg_off).eval()
    m_on = EncoderV2Base(cfg_on).eval()

    # Output linear projection is zero-initialized when use_trajectory_delta=False
    assert float(m_off.trajectory_delta[-1].weight.abs().max().item()) == 0.0
    assert float(m_off.trajectory_delta[-1].bias.abs().max().item()) == 0.0

    # Strict=True state_dict compatibility in BOTH directions (no added/removed keys!)
    m_on.load_state_dict(m_off.state_dict(), strict=True)
    m_off.load_state_dict(m_on.state_dict(), strict=True)

    # Even if pre-fix random large weights sit in trajectory_delta, use_trajectory_delta=False injects 0.0 noise!
    with torch.no_grad():
        for p in m_off.trajectory_delta.parameters():
            p.copy_(torch.randn_like(p) * 5.0)
        m_on.load_state_dict(m_off.state_dict(), strict=True)

    g = torch.Generator().manual_seed(29)
    feats = torch.randn(3, 240, 144, generator=g)
    aux = torch.randn(3, 144, 4, generator=g)
    with torch.no_grad():
        out_off = m_off.forward_features(feats, aux, include_cf=False)
        out_on = m_on.forward_features(feats, aux, include_cf=False)

    # Confirm m_on WOULD inject significant untrained delta (~0.1-0.25), whereas m_off matches exact traj_raw!
    assert float((out_on["trajectory"] - out_off["trajectory"]).abs().max().item()) > 0.05

    # Recompute exact deterministic traj_raw from m_off outputs + aux_stats
    mix_k = out_off["stream_compact"][:, 0]
    adj_cos = (mix_k[:, 1:, :] * mix_k[:, :-1, :]).sum(dim=-1)
    bar_switchup = (1.0 - adj_cos).mean(dim=-1)
    section_evolution = 1.0 - (mix_k[:, 0, :] * mix_k[:, -1, :]).sum(dim=-1)
    aux_seg = m_off._segment_reshape(aux, cfg_off.temporal_k).mean(dim=2)
    seg_rms = aux_seg[:, :, 0]
    peak_drop_jump = torch.relu(seg_rms[:, 1:] - seg_rms[:, :-1]).amax(dim=-1)
    stem_breathing = out_off["stem_active"].std(dim=1, unbiased=False).mean(dim=-1)
    crest_punch = aux_seg[:, :, 1].mean(dim=-1)
    stereo_width = aux_seg[:, :, 3].mean(dim=-1)
    expected_traj_raw = torch.stack(
        [bar_switchup, section_evolution, peak_drop_jump, stem_breathing, crest_punch, stereo_width],
        dim=-1,
    )
    assert float((out_off["trajectory"] - expected_traj_raw).abs().max().item()) == 0.0

    # disable_trajectory_delta() zeroes output projection and disables injection on an enabled model
    m_on.disable_trajectory_delta()
    assert m_on.cfg.use_trajectory_delta is False
    assert float(m_on.trajectory_delta[-1].weight.abs().max().item()) == 0.0
    with torch.no_grad():
        out_after = m_on.forward_features(feats, aux, include_cf=False)
    assert float((out_after["trajectory"] - expected_traj_raw).abs().max().item()) == 0.0

    # Zero Dynamo graph breaks with use_trajectory_delta=False
    torch._dynamo.reset()
    exp = torch._dynamo.explain(lambda f, a: m_off.forward_features(f, a, include_cf=False)["trajectory"])(feats, aux)
    assert exp.graph_break_count == 0, f"Unexpected Dynamo graph breaks: {exp.break_reasons}"


# ---------------------------------------------------------------------------
# Fix 3: `Stage2GatedCFSideAdapter` per-group RMS equalization (no 15.8x crush)
# ---------------------------------------------------------------------------


def test_fix3_stage2_cf_per_group_norm_equalization_zero_drift_and_zero_dynamo_breaks():
    torch.manual_seed(41)
    B = 8
    d_model = 64
    n_streams = 5
    compact_dim = 256
    mulan_dim = clap2_dim = mert_dim = 512

    # Realistic production scales: unit-norm 512-d embeddings (elem_rms = 0.0442) vs stem_active (~0.70) = 15.8x gap!
    stream_summary = torch.nn.functional.normalize(torch.randn(B, n_streams, compact_dim), dim=-1).reshape(B, -1)
    mulan_emb = torch.nn.functional.normalize(torch.randn(B, mulan_dim), dim=-1)
    clap2_emb = torch.nn.functional.normalize(torch.randn(B, clap2_dim), dim=-1)
    mert_emb = torch.nn.functional.normalize(torch.randn(B, mert_dim), dim=-1)
    stem_active_chunk = torch.full((B, 4), 0.72)

    # 1. Verify Stage2GatedCFSideAdapter equalizes all 5 modality blocks to elem_rms == 1.0 (ratio ~1.0x vs 15.8x)
    adapter_raw = Stage2GatedCFSideAdapter(
        d_model=d_model,
        n_total_layers=4,
        n_streams=n_streams,
        compact_dim=compact_dim,
        mulan_dim=mulan_dim,
        clap2_dim=clap2_dim,
        mert_dim=mert_dim,
        per_group_norm=False,
    )
    adapter_eq = Stage2GatedCFSideAdapter(
        d_model=d_model,
        n_total_layers=4,
        n_streams=n_streams,
        compact_dim=compact_dim,
        mulan_dim=mulan_dim,
        clap2_dim=clap2_dim,
        mert_dim=mert_dim,
        per_group_norm=True,
    )
    # Parameter-free equalization -> 100% strict=True checkpoint parity!
    adapter_eq.load_state_dict(adapter_raw.state_dict(), strict=True)

    sem_raw = adapter_raw._concat_sem_inputs(
        stream_summary=stream_summary,
        mulan_emb=mulan_emb,
        clap2_emb=clap2_emb,
        mert_emb=mert_emb,
        stem_active_chunk=stem_active_chunk,
    )
    sem_eq = adapter_eq._concat_sem_inputs(
        stream_summary=stream_summary,
        mulan_emb=mulan_emb,
        clap2_emb=clap2_emb,
        mert_emb=mert_emb,
        stem_active_chunk=stem_active_chunk,
    )
    slices = [
        (0, n_streams * compact_dim),
        (n_streams * compact_dim, n_streams * compact_dim + mulan_dim),
        (n_streams * compact_dim + mulan_dim, n_streams * compact_dim + 2 * mulan_dim),
        (n_streams * compact_dim + 2 * mulan_dim, n_streams * compact_dim + 3 * mulan_dim),
        (n_streams * compact_dim + 3 * mulan_dim, n_streams * compact_dim + 3 * mulan_dim + 4),
    ]
    rms_raw = [_elem_rms(sem_raw[:, a:b]) for a, b in slices]
    rms_eq = [_elem_rms(sem_eq[:, a:b]) for a, b in slices]
    # Confirm raw path suffered > 15x scale crush while equalized path is within 1.01x!
    assert max(rms_raw) / min(rms_raw) > 15.0
    assert max(rms_eq) / min(rms_eq) < 1.01
    for r in rms_eq:
        assert abs(r - 1.0) < 1e-2

    # 2. Verify Stage2NonForgettingCFBranch also equalizes g_cf (~0.70) + all 5 acoustic/stem blocks when enabled
    branch_eq = Stage2NonForgettingCFBranch(
        d_model=d_model,
        n_total_layers=4,
        n_streams=n_streams,
        compact_dim=compact_dim,
        mulan_dim=mulan_dim,
        clap2_dim=clap2_dim,
        mert_dim=mert_dim,
        per_group_norm=True,
    )
    g_cf = torch.randn(B, 2 * d_model) * 0.70
    cf_eq = branch_eq._concat_cf_inputs(
        g_cf=g_cf,
        stream_summary=stream_summary,
        mulan_emb=mulan_emb,
        clap2_emb=clap2_emb,
        mert_emb=mert_emb,
        stem_active_chunk=stem_active_chunk,
    )
    off = 2 * d_model
    cf_slices = [(0, off)] + [(off + a, off + b) for a, b in slices]
    cf_rms_eq = [_elem_rms(cf_eq[:, a:b]) for a, b in cf_slices]
    assert max(cf_rms_eq) / min(cf_rms_eq) < 1.01

    # 3. Verify 0.0 acoustic drift after Stage-2 training AND 0 Dynamo graph breaks
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    assert isinstance(model.cf_branch, Stage2GatedCFSideAdapter)
    assert model.cf_branch.per_group_norm is True
    f_probe = torch.randn(4, 240, 144)
    a_probe = torch.randn(4, 144, 4)
    with torch.no_grad():
        s1_before = {k: v.detach().clone() for k, v in model.forward_features(f_probe, a_probe).items()}

    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt2 = build_v2_adamw(model, crit2, lr=1e-3, stage="stage2")
    fa = model.extract_frozen_cf_inputs(f_probe, a_probe)
    fb = model.extract_frozen_cf_inputs(torch.randn(4, 240, 144), torch.randn(4, 144, 4))
    neg_m = torch.zeros(4, 4, dtype=torch.float32)
    neg_m[0, 2] = 0.8
    dup_m = torch.zeros(4, 4, dtype=torch.bool)
    dup_m[1, 3] = True
    for _ in range(2):
        stage2_v2_cached_train_step(
            model,
            crit2,
            opt2,
            frozen_a=fa,
            frozen_b=fb,
            artist_a=torch.arange(4),
            artist_b=torch.arange(4, 8),
            idx_a=torch.arange(4),
            idx_b=torch.arange(4, 8),
            neg_weight_matrix=neg_m,
            extra_ignore_mask=dup_m,
        )
    diffs = verify_stage2_acoustic_invariance(model, s1_before, f_probe, a_probe)
    assert all(v == 0.0 for v in diffs.values())

    # Zero Dynamo graph breaks for Stage2CachedForwardLossModule with per_group_norm + hard-neg + extra_ignore_mask
    s2_mod = Stage2CachedForwardLossModule(model, crit2)
    torch._dynamo.reset()
    exp_s2 = torch._dynamo.explain(
        lambda a_d, b_d, nm, dm: s2_mod(
            a_d,
            b_d,
            artist_a=torch.arange(4),
            artist_b=torch.arange(4, 8),
            idx_a=torch.arange(4),
            idx_b=torch.arange(4, 8),
            neg_weight_matrix=nm,
            extra_ignore_mask=dm,
            need_svd=False,
        )
    )(fa, fb, neg_m, dup_m)
    assert exp_s2.graph_break_count == 0, f"Stage2CachedForwardLossModule graph breaks: {exp_s2.break_reasons}"


# ---------------------------------------------------------------------------
# Fix 4: Sampler (`t_source_id`, track debiasing, 0% same-artist, artist users)
#        + Hard-negative (`neg_pairs`) & `dup_or_collab_pairs` loss/grad wiring
# ---------------------------------------------------------------------------


def _build_skewed_multi_source_stage2_fixture(tmp_path: Path):
    """Create a multi-source, power-law-skewed Stage-2 fixture with hard negs, dups, and artist users."""
    # 24 train tracks across 12 artists (2 tracks per artist)
    n_tracks = 24
    manifest = [
        {
            "local_idx": i,
            "orig_idx": 1000 + i,
            "key": f"track:{1000 + i}",
            "artist_id": i // 2,  # 12 artists: 0..11
            "chunks": [f"t{i}_0.opus"],
        }
        for i in range(n_tracks)
    ]
    man_p = tmp_path / "bench_train_manifest.json"
    man_p.write_text(json.dumps(manifest), encoding="utf-8")

    rng = np.random.default_rng(123)
    # Build 200 track-users:
    # - 30 users from source 0 (LB2026: 15% of raw users)
    # - 140 users from source 1 (MPD: 70% of raw users)
    # - 30 users from source 2 (MLHD+: 15% of raw users)
    # Make tracks 0,1,2,3 (artists 0,1) ultra-popular (appear in almost every user),
    # while tracks 16..23 (artists 8..11) are long-tail (appear in only 2-3 users each!).
    # Also add 10 same-artist-only users (tracks 0 & 1, both artist 0) that MUST be filtered out.
    t_rows: list[list[int]] = []
    t_cnts: list[list[int]] = []
    t_srcs: list[int] = []

    for u in range(200):
        sid = 0 if u < 30 else (1 if u < 170 else 2)
        if u < 180:
            # Popular head tracks (artists 0, 1, 2) + 1 medium track
            items = [1000, 1001, 1002, 1003, 1004 + (u % 8)]
        else:
            # Rare tail users (long-tail tracks 16..23 + one head track)
            t_tail = 16 + ((u - 180) % 8)
            t_tail2 = 16 + ((u - 180 + 3) % 8)
            items = [1000, 1000 + t_tail, 1000 + t_tail2]
        t_rows.append(items)
        t_cnts.append([int(rng.integers(1, 10)) for _ in items])
        t_srcs.append(sid)

    # Add 10 same-artist-only users (local 0 & local 1 -> both artist 0)
    for _ in range(10):
        t_rows.append([1000, 1001])
        t_cnts.append([5, 5])
        t_srcs.append(1)

    t_ptr = np.array([0] + list(np.cumsum([len(r) for r in t_rows])), dtype=np.int64)
    t_idx = np.array([x for r in t_rows for x in r], dtype=np.int32)
    t_cnt = np.array([c for r in t_cnts for c in r], dtype=np.int32)
    t_source_id = np.array(t_srcs, dtype=np.int8)

    # Artist-level users (a_ptr/a_idx/a_cnt/a_source_id) including a HELD-OUT artist_id=999 (must NEVER leak!)
    a_rows = []
    a_cnts = []
    a_srcs = []
    for u in range(60):
        sid = u % 5
        a1 = u % 12
        a2 = (u + 5) % 12
        # Include held-out artist 999 on every user to verify strict zero-leakage stripping!
        a_rows.append([a1, a2, 999])
        a_cnts.append([4, 3, 20])
        a_srcs.append(sid)
    a_ptr = np.array([0] + list(np.cumsum([len(r) for r in a_rows])), dtype=np.int64)
    a_idx = np.array([x for r in a_rows for x in r], dtype=np.int32)
    a_cnt = np.array([c for r in a_cnts for c in r], dtype=np.int32)
    a_source_id = np.array(a_srcs, dtype=np.int8)

    surg_p = tmp_path / "surgical.npz"
    np.savez(
        surg_p,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        t_source_id=t_source_id,
        a_ptr=a_ptr,
        a_idx=a_idx,
        a_cnt=a_cnt,
        a_source_id=a_source_id,
    )

    # stage2_cf_targets.npz with explicit FM-1 hard neg_pairs & dup_or_collab_pairs
    neg_pairs = np.array([[0, 4], [2, 6], [1, 8], [3, 10], [5, 12], [7, 14]], dtype=np.int32)
    neg_weights = np.array([1.0, 0.9, 0.85, 0.95, 0.8, 1.0], dtype=np.float32)
    dup_pairs = np.array([[0, 2], [4, 6]], dtype=np.int32)
    svd_64 = rng.standard_normal((n_tracks, 32)).astype(np.float32)
    svd_mask = np.ones(n_tracks, dtype=bool)
    tgt_p = tmp_path / "stage2_cf_targets.npz"
    np.savez(
        tgt_p,
        orig_train_indices=np.array([1000 + i for i in range(n_tracks)], dtype=np.int32),
        svd_64=svd_64,
        svd_mask=svd_mask,
        neg_pairs=neg_pairs,
        neg_weights=neg_weights,
        dup_or_collab_pairs=dup_pairs,
    )
    return man_p, surg_p, tgt_p


def test_fix4_sampler_source_balance_debias_cross_artist_and_artist_users(tmp_path: Path):
    man_p, surg_p, tgt_p = _build_skewed_multi_source_stage2_fixture(tmp_path)

    # 1. Source balancing + debiasing (alpha=0.75) + 0% same-artist positive pairs
    ds_bal = AlignedStage2CFDataset(
        man_p,
        surgical_npz_path=surg_p,
        stage2_cf_targets_path=tgt_p,
        source_weights={0: 0.60, 1: 0.25, 2: 0.15},
        track_debias_alpha=0.75,
        exclude_same_artist_pos=True,
        artist_pair_prob=0.0,
        seed=7,
    )
    assert ds_bal.n_dropped_same_artist_only_users == 10
    assert ds_bal.n_neg_pairs == 6
    assert ds_bal.n_dup_or_collab_pairs == 2

    # Unbalanced baseline (alpha=0.0, uniform across raw users by passing raw-count-proportional weights)
    ds_raw = AlignedStage2CFDataset(
        man_p,
        surgical_npz_path=surg_p,
        stage2_cf_targets_path=tgt_p,
        source_weights={0: 30.0, 1: 140.0, 2: 30.0},
        track_debias_alpha=0.0,
        exclude_same_artist_pos=False,
        artist_pair_prob=0.0,
        seed=7,
    )

    b_bal = ds_bal.sample_aligned_pairs(3000, rng=np.random.default_rng(11))
    b_raw = ds_raw.sample_aligned_pairs(3000, rng=np.random.default_rng(11))

    # (a) Exact 0.0% same-artist positive pairs when exclude_same_artist_pos=True (vs >0% in raw!)
    same_bal = int((b_bal["artist_a"] == b_bal["artist_b"]).sum())
    same_raw = int((b_raw["artist_a"] == b_raw["artist_b"]).sum())
    assert same_bal == 0, f"Expected 0 same-artist positive pairs, got {same_bal}"
    assert same_raw > 200, f"Expected substantial same-artist pairs without fix, got {same_raw}"

    # (b) t_source_id balancing: source 0 (LB2026) ~60% (vs ~15% raw!)
    src0_bal = float((b_bal["source_ids"] == 0).mean())
    src1_bal = float((b_bal["source_ids"] == 1).mean())
    src0_raw = float((b_raw["source_ids"] == 0).mean())
    assert 0.54 <= src0_bal <= 0.66, f"Expected ~0.60 LB2026 share, got {src0_bal:.3f}"
    assert 0.20 <= src1_bal <= 0.30, f"Expected ~0.25 MPD share, got {src1_bal:.3f}"
    assert src0_raw < 0.22

    # (c) Track debiasing: reduces top-4 head-track draw share & boosts tail-track (16..23) draws!
    draws_bal = np.bincount(np.concatenate([b_bal["local_a"], b_bal["local_b"]]), minlength=ds_bal.n_tracks)
    draws_raw = np.bincount(np.concatenate([b_raw["local_a"], b_raw["local_b"]]), minlength=ds_raw.n_tracks)
    head_share_bal = float(draws_bal[:4].sum()) / float(draws_bal.sum())
    head_share_raw = float(draws_raw[:4].sum()) / float(draws_raw.sum())
    tail_share_bal = float(draws_bal[16:].sum()) / float(draws_bal.sum())
    tail_share_raw = float(draws_raw[16:].sum()) / float(draws_raw.sum())
    assert head_share_bal < head_share_raw - 0.10, f"Debiasing did not cut head share: {head_share_bal:.3f} vs {head_share_raw:.3f}"
    assert tail_share_bal > tail_share_raw * 2.0, f"Debiasing did not boost tail share: {tail_share_bal:.3f} vs {tail_share_raw:.3f}"

    # 2. Optional surgical artist-user positive pairs: strictly zero-leakage & 0% same-artist!
    ds_art = AlignedStage2CFDataset(
        man_p,
        surgical_npz_path=surg_p,
        stage2_cf_targets_path=tgt_p,
        artist_pair_prob=0.40,
        seed=9,
    )
    assert ds_art.n_aligned_artist_users == 60
    b_art = ds_art.sample_aligned_pairs(1000, rng=np.random.default_rng(19))
    art_frac = float(b_art["is_artist_pair"].mean())
    assert 0.32 <= art_frac <= 0.48
    assert int((b_art["artist_a"] == b_art["artist_b"]).sum()) == 0
    # Held-out artist 999 MUST NEVER appear
    assert 999 not in set(b_art["artist_a"].tolist() + b_art["artist_b"].tolist())

    # Artist-disjoint train/val split MUST keep artist-user pairs & neg_adj strictly disjoint!
    tr_v, va_v, sp_info = split_stage2_cf_train_val(ds_art, val_frac=0.35, seed=7)
    assert sp_info["enabled"] is True and va_v is not None
    assert tr_v.active_artist_ids.isdisjoint(va_v.active_artist_ids)
    bt = tr_v.sample_aligned_pairs(400, rng=np.random.default_rng(21))
    bv = va_v.sample_aligned_pairs(400, rng=np.random.default_rng(22))
    assert set(bt["artist_a"].tolist() + bt["artist_b"].tolist()).issubset(tr_v.active_artist_ids)
    assert set(bv["artist_a"].tolist() + bv["artist_b"].tolist()).issubset(va_v.active_artist_ids)
    for u, adj in tr_v.neg_adj.items():
        assert u in tr_v.active_local_indices
        assert set(adj.keys()).issubset(tr_v.active_local_indices)


def test_fix4_hard_neg_weight_and_dup_collab_affect_loss_and_gradients(tmp_path: Path):
    man_p, surg_p, tgt_p = _build_skewed_multi_source_stage2_fixture(tmp_path)
    ds = AlignedStage2CFDataset(man_p, surgical_npz_path=surg_p, stage2_cf_targets_path=tgt_p, seed=7)

    # Batch specifically containing known neg_pairs ([0,4], [2,6], [1,8]) and dup_or_collab ([0,2], [4,6])
    local_a = np.array([0, 2, 1, 4], dtype=np.int64)
    local_b = np.array([10, 4, 6, 8], dtype=np.int64)
    neg_mat_np, dup_mat_np = ds.build_batch_pair_matrices(local_a, local_b)
    assert neg_mat_np is not None and dup_mat_np is not None
    assert neg_mat_np[0, 1] == pytest.approx(1.0)   # (0, 4)
    assert neg_mat_np[1, 2] == pytest.approx(0.9)   # (2, 6)
    assert neg_mat_np[2, 3] == pytest.approx(0.85)  # (1, 8)
    assert bool(dup_mat_np[3, 2]) is True           # (4, 6)

    torch.manual_seed(55)
    cfg = _tiny_v22_cfg()
    model_base = EncoderV2Base(cfg).eval()
    model_base.enter_stage2_frozen_trunk()
    fa = model_base.extract_frozen_cf_inputs(torch.randn(4, 240, 144), torch.randn(4, 144, 4))
    fb = model_base.extract_frozen_cf_inputs(torch.randn(4, 240, 144), torch.randn(4, 144, 4))
    art_a = torch.tensor([0, 1, 0, 2])
    art_b = torch.tensor([5, 2, 3, 4])
    idx_a = torch.from_numpy(local_a)
    idx_b = torch.from_numpy(local_b)
    neg_t = torch.from_numpy(neg_mat_np)
    dup_t = torch.from_numpy(dup_mat_np)

    def _run_loss_and_grad(neg_arg, dup_arg, hn_w: float = 2.5):
        m = EncoderV2Base(cfg)
        m.load_state_dict(model_base.state_dict(), strict=True)
        m.enter_stage2_frozen_trunk()
        crit = EncoderV2Stage2Loss(hard_neg_weight=hn_w)
        out_a = m.forward_cf_from_frozen_features(fa)
        out_b = m.forward_cf_from_frozen_features(fb)
        loss, _ = crit(
            out_a,
            out_b,
            artist_a=art_a,
            artist_b=art_b,
            idx_a=idx_a,
            idx_b=idx_b,
            neg_weight_matrix=neg_arg,
            extra_ignore_mask=dup_arg,
        )
        loss.backward()
        g_norm = float(m.cf_branch.cf_out_proj.weight.grad.detach().norm().item())
        g_vec = m.cf_branch.cf_out_proj.weight.grad.detach().clone()
        return float(loss.detach().item()), g_norm, g_vec

    loss_none, _, grad_none = _run_loss_and_grad(None, None, hn_w=2.5)
    loss_hn, _, grad_hn = _run_loss_and_grad(neg_t, None, hn_w=2.5)
    loss_hn_off, _, grad_hn_off = _run_loss_and_grad(neg_t, None, hn_w=1.0)
    loss_dup, _, grad_dup = _run_loss_and_grad(None, dup_t, hn_w=2.5)

    # Hard negatives (hard_neg_weight=2.5) MUST strictly increase loss & change gradients vs None and vs hn_w=1.0!
    assert loss_hn > loss_none + 1e-4
    assert abs(loss_hn_off - loss_none) < 1e-6
    assert float((grad_hn - grad_none).abs().max().item()) > 1e-4

    # dup_or_collab extra_ignore_mask MUST strictly reduce loss & change gradients vs None!
    assert loss_dup < loss_none - 1e-4
    assert float((grad_dup - grad_none).abs().max().item()) > 1e-5


# ---------------------------------------------------------------------------
# Fix 5: `p6` source-0 artist CSR extraction from `external_lb_100k.npz`
# ---------------------------------------------------------------------------


def test_fix5_p6_source0_artist_csr_extraction_zero_leakage_and_recovery(tmp_path: Path):
    """Verify full LB2026 artist CSR recovery + 100% zero-leakage stripping of eval_orig_ids."""
    rng = np.random.default_rng(77)
    n_tracks = 120
    n_artists = 60
    track_artist_id = np.arange(n_tracks, dtype=np.int32) % n_artists

    # Simulate 80 ListenBrainz users sorted by username:
    # - 60 users have >= 2 catalog tracks AND extra artist-only listens (so they appear in BOTH t_ptr & a_ptr!)
    # - 20 users are artist-only (appear ONLY in a_ptr, NOT in t_ptr!)
    # - 8 of the 60 track-users are held-out `eval_orig_ids` (must be 100% stripped from a_ptr!)
    t_rows_idx: list[np.ndarray] = []
    t_rows_cnt: list[np.ndarray] = []
    a_rows_idx: list[np.ndarray] = []
    a_rows_cnt: list[np.ndarray] = []

    eval_user_slots = {5, 14, 22, 31, 40, 52, 63, 71}
    eval_orig_ids: list[int] = []
    true_eval_a_rows: set[int] = set()
    t_u_counter = 0

    for u_global in range(80):
        is_artist_only = (u_global % 4 == 3) and (u_global not in eval_user_slots)
        if not is_artist_only:
            # Track listens across 4-8 distinct artists
            n_t = int(rng.integers(5, 11))
            tracks = np.sort(rng.choice(n_tracks, size=n_t, replace=False)).astype(np.int32)
            cnts = rng.integers(1, 6, size=n_t).astype(np.int32)
            t_rows_idx.append(tracks)
            t_rows_cnt.append(cnts)

            # Artist listens = track-derived artists + 4 extra artist-only catalog artists (and higher counts!)
            a_map: dict[int, int] = {}
            for ti, c in zip(tracks.tolist(), cnts.tolist()):
                ai = int(track_artist_id[ti])
                a_map[ai] = a_map.get(ai, 0) + int(c)
            extra_arts = rng.choice(n_artists, size=4, replace=False).tolist()
            for ea in extra_arts:
                a_map[int(ea)] = a_map.get(int(ea), 0) + int(rng.integers(2, 8))
            a_items = sorted(a_map.items())
            a_rows_idx.append(np.array([k for k, _ in a_items], dtype=np.int32))
            a_rows_cnt.append(np.array([v for _, v in a_items], dtype=np.int32))

            if u_global in eval_user_slots:
                eval_orig_ids.append(t_u_counter)
                true_eval_a_rows.add(len(a_rows_idx) - 1)
            t_u_counter += 1
        else:
            # Artist-only user (absent from t_ptr, present in a_ptr!)
            n_a = int(rng.integers(4, 9))
            arts_u = np.sort(rng.choice(n_artists, size=n_a, replace=False)).astype(np.int32)
            cnts_u = rng.integers(1, 7, size=n_a).astype(np.int32)
            a_rows_idx.append(arts_u)
            a_rows_cnt.append(cnts_u)

    t_ptr = np.array([0] + list(np.cumsum([len(r) for r in t_rows_idx])), dtype=np.int64)
    t_idx = np.concatenate(t_rows_idx)
    t_cnt = np.concatenate(t_rows_cnt)
    a_ptr = np.array([0] + list(np.cumsum([len(r) for r in a_rows_idx])), dtype=np.int64)
    a_idx = np.concatenate(a_rows_idx)
    a_cnt = np.concatenate(a_rows_cnt)

    ext_100k_p = tmp_path / "external_lb_100k.npz"
    np.savez(
        ext_100k_p,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        a_ptr=a_ptr,
        a_idx=a_idx,
        a_cnt=a_cnt,
        track_artist_id=track_artist_id,
    )

    # Compare old buggy derivation from filtered track CSR vs new direct external_lb_100k extraction
    eval_set = set(eval_orig_ids)
    train_t_rows_idx = [r for i, r in enumerate(t_rows_idx) if i not in eval_set]
    train_t_rows_cnt = [r for i, r in enumerate(t_rows_cnt) if i not in eval_set]
    tr_t_ptr = np.array([0] + list(np.cumsum([len(r) for r in train_t_rows_idx])), dtype=np.int64)
    tr_t_idx = np.concatenate(train_t_rows_idx)
    tr_t_cnt = np.concatenate(train_t_rows_cnt)
    old_a_ptr, old_a_idx, _ = _derive_artist_csr_from_track_csr(
        tr_t_ptr, tr_t_idx, tr_t_cnt, track_artist_id, min_artists=2
    )

    new_a_ptr, new_a_idx, new_a_cnt, stats = _extract_clean_p6_artist_csr_from_external_lb(
        ext_100k_p,
        np.asarray(eval_orig_ids, dtype=np.int64),
        expected_track_artist_id=track_artist_id,
    )

    # 1. Exact recovery: keeps artist-only users & extra artist-only interactions (>1.5x vs track-derived!)
    assert stats["eval_users_requested"] == len(eval_orig_ids)
    assert stats["dropped_eval_a_rows"] >= len(eval_orig_ids)
    assert (len(new_a_ptr) - 1) > (len(old_a_ptr) - 1)
    assert len(new_a_idx) > int(1.5 * len(old_a_idx))
    assert len(new_a_cnt) == len(new_a_idx)

    # 2. Zero-leakage verification: ZERO held-out eval artist rows exist in the clean output CSR!
    kept_signatures = {
        tuple(zip(new_a_idx[int(new_a_ptr[i]) : int(new_a_ptr[i + 1])].tolist(), new_a_cnt[int(new_a_ptr[i]) : int(new_a_ptr[i + 1])].tolist()))
        for i in range(len(new_a_ptr) - 1)
    }
    for au in true_eval_a_rows:
        sig = tuple(zip(a_rows_idx[au].tolist(), a_rows_cnt[au].tolist()))
        assert sig not in kept_signatures, f"LEAKAGE: eval artist row {au} survived extraction!"

    # 3. Fail-closed on mismatched track_artist_id or out-of-range eval_orig_id
    with pytest.raises(AssertionError, match="track_artist_id mismatch"):
        _extract_clean_p6_artist_csr_from_external_lb(
            ext_100k_p, eval_orig_ids, expected_track_artist_id=track_artist_id + 1
        )
    with pytest.raises(RuntimeError, match="out of range"):
        _extract_clean_p6_artist_csr_from_external_lb(ext_100k_p, [99999])


# ---------------------------------------------------------------------------
# Wave-2 Audit Fixes: ZCA-Whitened Adaptive FALCON + LayerScale Gates no_decay
# ---------------------------------------------------------------------------


def test_wave2_falcon_whitened_scale_adaptive_activation_and_hard_neg_exemption():
    """Prove adaptive FALCON activates on ZCA-whitened acoustic twins (~0.25-0.40) where fixed 0.55 is dead."""
    torch.manual_seed(91)
    B = 32
    D = 512
    # Simulate ZCA-whitened embeddings: isotropic unit-norm 512-d vectors -> off-diag cos ~ 0.00 +/- 0.044
    raw_a = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    raw_b = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    # Inject 4 unlabeled acoustic twins at off-diagonal positions (0,5), (1,6), (2,7), (3,8) with cos ~ 0.35 (< 0.55!)
    twin_pairs = [(0, 5), (1, 6), (2, 7), (3, 8)]
    for ri, ci in twin_pairs:
        raw_b[ci] = torch.nn.functional.normalize(0.36 * raw_a[ri] + 0.93 * raw_b[ci], dim=-1)

    asim = (raw_a @ raw_b.T).detach()
    eye = torch.eye(B, dtype=torch.bool)
    off_mask = ~eye
    twin_cos = [float(asim[r, c].item()) for r, c in twin_pairs]
    assert all(0.20 <= c < 0.55 for c in twin_cos), f"Expected whitened acoustic twins in [0.20, 0.55), got {twin_cos}"

    # 1. Legacy fixed falcon_thresh=0.55 (falcon_z_thresh=None) is 100% SILENTLY DEAD on whitened embeddings!
    crit_fixed = EncoderV2Stage2Loss(falcon_thresh=0.55, falcon_alpha=0.80, falcon_z_thresh=None)
    fn_fixed = crit_fixed.core.compute_falcon_keep_weights(asim, off_mask)
    assert float(fn_fixed[off_mask].min().item()) == 1.0

    # 2. Default adaptive EncoderV2Stage2Loss (falcon_z_thresh=2.5) activates strongly on whitened twins!
    crit_adapt = EncoderV2Stage2Loss()
    assert crit_adapt.core.falcon_z_thresh == pytest.approx(2.5)
    fn_adapt = crit_adapt.core.compute_falcon_keep_weights(asim, off_mask)
    twin_keeps = [float(fn_adapt[r, c].item()) for r, c in twin_pairs]
    assert all(k < 0.50 for k in twin_keeps), f"Expected adaptive FALCON downweight < 0.50 on twins, got {twin_keeps}"
    # Median random negative remains untouched at 1.0
    assert float(fn_adapt[off_mask].median().item()) == 1.0

    # 3. Verify loss & gradients actually change vs falcon_alpha=0.0 on whitened embeddings!
    za0 = torch.randn(B, 256)
    zb0 = torch.randn(B, 256)
    # Give high (non-collinear) CF cosine (~0.7) to acoustic twins so downweighting changes both loss & tangent grad
    for ri, ci in twin_pairs:
        zb0[ci] = 0.7 * za0[ri] + 0.7 * zb0[ci]
    art_a = torch.arange(B)
    art_b = torch.arange(B, 2 * B)

    def _eval_loss(crit: EncoderV2Stage2Loss, neg_m=None):
        za = za0.clone().detach().requires_grad_(True)
        zb = zb0.clone().detach().requires_grad_(True)
        oa = {"cf_emb": torch.nn.functional.normalize(za, dim=-1), "mulan_emb": raw_a, "clap2_emb": raw_a, "mert_emb": raw_a}
        ob = {"cf_emb": torch.nn.functional.normalize(zb, dim=-1), "mulan_emb": raw_b, "clap2_emb": raw_b, "mert_emb": raw_b}
        loss, _ = crit(oa, ob, artist_a=art_a, artist_b=art_b, neg_weight_matrix=neg_m)
        loss.backward()
        return float(loss.detach().item()), za.grad.detach().clone()

    l_nofal, g_nofal = _eval_loss(EncoderV2Stage2Loss(falcon_alpha=0.0))
    l_fixed, g_fixed = _eval_loss(crit_fixed)
    l_adapt, g_adapt = _eval_loss(crit_adapt)
    # Fixed 0.55 == no FALCON on whitened embeddings, whereas adaptive strictly lowers twin false-neg loss!
    assert abs(l_fixed - l_nofal) < 1e-6
    assert l_adapt < l_nofal - 1e-3
    assert float((g_adapt - g_nofal).abs().max().item()) > 1e-4

    # 4. Explicit hard negatives MUST still override adaptive FALCON (strictly exempted!)
    neg_m = torch.zeros(B, B, dtype=torch.float32)
    for ri, ci in twin_pairs:
        neg_m[ri, ci] = 1.0
    l_adapt_hn, _ = _eval_loss(crit_adapt, neg_m=neg_m)
    assert l_adapt_hn > l_nofal + 1e-3


def test_wave2_layerscale_and_tap_gates_in_no_decay():
    """Verify gamma_conv, gamma_ffn, tap_gates, and fusion_gamma are placed strictly in no_decay (wd=0.0)."""
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg)
    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt = build_v2_adamw(model, crit2, lr=2e-4, weight_decay=0.05, stage="stage2")

    param_wd: dict[int, float] = {}
    for g in opt.param_groups:
        wd = float(g["weight_decay"])
        for p in g["params"]:
            param_wd[id(p)] = wd

    checked_gates: list[str] = []
    checked_linear: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert id(p) in param_wd, f"Missing trainable parameter {name} from optimizer groups"
        if any(tok in name for tok in ("gamma_conv", "gamma_ffn", "tap_gates", "fusion_gamma")):
            assert param_wd[id(p)] == 0.0, f"LayerScale/gate {name} received weight_decay={param_wd[id(p)]} != 0.0!"
            checked_gates.append(name)
        elif name.endswith(".weight") and p.ndim >= 2 and "norm" not in name.lower():
            assert param_wd[id(p)] == pytest.approx(0.05), f"Linear/conv weight {name} missing weight_decay=0.05!"
            checked_linear.append(name)

    assert len(checked_gates) >= 4, f"Expected all 4 LayerScale/tap gate families, got {checked_gates}"
    assert any("gamma_conv" in n for n in checked_gates)
    assert any("gamma_ffn" in n for n in checked_gates)
    assert any("tap_gates" in n for n in checked_gates)
    assert any("fusion_gamma" in n for n in checked_gates)
    assert len(checked_linear) > 0

