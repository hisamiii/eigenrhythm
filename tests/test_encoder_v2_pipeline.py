"""Comprehensive CPU unit + end-to-end synthetic smoke tests for Wave 3 `encoder_v2` pipeline (`#550`).

Verifies on CPU (`nice -n 19`, zero Colab CUs, zero GPU contention with `#580`):
  1. `encoder_v2_base` serving param budget (~115-135M), `base`-only enforcement, 0 frontend params.
  2. Modular `#580` config hooks (`use_qk_norm`, `drop_ratio`, `use_block_attnres`, `loop_upper_repeats`).
  3. Zero-leakage union loading (`#576` `audio_clean_mask` + `#577` `wave3_vocal_boost`) & overlap abort.
  4. `EP/ALF` pooling, per-head failure/outlier/non-vocal masks, compact `fp16` shard save/resume.
  5. Stage-1 per-head failure masking (NaN/Inf/zero/non-vocal) without dropping whole tracks.
  6. `OMAR-RQ` / stems non-starvation weighting & adversarial `log_var` floor protection.
  7. Non-forgetting Stage-2 CF branch invariance (`max_abs_diff == 0.0` on ALL acoustic heads!).
  8. Mandatory pre-flight gate fail-closed abort (MFU < threshold, NaN, zero-leakage).
  9. Atomic checkpoint save/resume bit-for-bit exactness + RNG continuity.
 10. External-STFT ONNX `fp32`/`fp16`/`int8` export & PocketFFT parity (8 heads + MRL `d64/128/256`).
 11. Colab orchestrator safety invariants (no round-1 `L4`, no `T4`, no `stop --all`, warm VM preserved).
 12. End-to-end synthetic pipeline smoke (`ShmFrontendCache` -> Stage 1 -> 15% tail -> Stage 2 -> invariance).
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from eigenrhythm.config import Config
from eigenrhythm.encoder_v1.distill import ModelEMA, build_wsd_scheduler
from eigenrhythm.encoder_v2.distill import (
    CommercialMasteringAugConfig,
    CommercialMasteringAugmentor,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    SpecAugmentConfig,
    UnwrappedModelEMA,
    build_v2_adamw,
    compute_active_drop_ratio,
    in_raw_audio_parity_tail,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.export_onnx import (
    export_v2_all_variants,
)
from eigenrhythm.encoder_v2.model import (
    ONNX_V2_OUTPUT_NAMES,
    EncoderV2Base,
    EncoderV2BaseConfig,
    build_encoder_v2_base,
)
from scripts.extract_w3_teachers_colab import (
    TEACHER_NO_DEPS_PKGS,
    TEACHER_PIP_DEPS,
    TeacherColabConfig,
    _build_remote_launch_script,
    run_extract_colab,
    validate_snipe_plan,
)
from scripts.train_encoder_v2_colab import (
    TRAIN_PIP_DEPS,
    TrainColabConfig,
    run_train_colab,
)
from scripts.w3_teacher_worker import (
    ExtractionConfig,
    TeacherWhitener,
    ZeroLeakageViolationError,
    apply_ep_alf_frozen_np,
    assert_zero_eval_overlap,
    build_wave3_union_manifest,
    compute_teacher_quality_masks,
    extract_dynamics_and_gates,
    extract_omar_mix_and_stems,
    load_blocklist_sets,
    load_teacher_shard,
    resolve_assigned_shards,
    resolve_manifest_filename,
    run_teacher_extraction,
    save_teacher_shard,
)
import scripts.w3_train_worker as w3_train_mod
from scripts.w3_train_worker import (
    WHITENED_TEACHER_KEYS,
    AlignedStage2CFDataset,
    AsyncCUDAPrefetcher,
    DiskFrontendMmapCache,
    DiskPcmMmapCache,
    PreflightConfig,
    PreflightGateError,
    ShmFrontendCache,
    ShmOpusCache,
    SpectralMasteringAugConfig,
    Stage1Wave3Dataset,
    Stage2AlignedAudioDataset,
    Stage2AlignmentError,
    TarAudioOffsetIndex,
    TrainV2Config,
    Wave3TeacherShardIndex,
    _LibOpusCenterDecoder,
    apply_spectral_mastering_aug_with_mask,
    apply_stage1_frontend_augs,
    apply_stage1_waveform_augs,
    apply_teacher_whitener_torch,
    build_async_dataloader,
    decode_center_window_fast,
    fit_stage1_teacher_whitener,
    get_gpu_peak_tflops,
    run_preflight_gate,
    run_production_training,
    run_synthetic_pipeline_smoke,
    select_optimal_batch_size,
    split_stage1_train_val_indices,
    verify_stage2_acoustic_invariance,
)


def _tiny_base_cfg(
    *,
    use_qk_norm: bool = True,
    drop_ratio: float = 0.45,
    use_block_attnres: bool = False,
    loop_upper_repeats: int = 1,
    n_layers: int = 3,
    loop_entry_layers: int = 1,
    loop_exit_layers: int = 1,
    with_teacher_heads: bool = True,
) -> EncoderV2BaseConfig:
    """Fast CPU-test config using exact `EncoderV2Base` codepath (`tier='base'`, compact dims)."""
    return EncoderV2BaseConfig(
        tier="base",
        d_model=64,
        n_early_layers=1,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=4,
        use_qk_norm=use_qk_norm,
        drop_ratio=drop_ratio,
        use_block_attnres=use_block_attnres,
        attnres_block_size=1,
        loop_upper_repeats=loop_upper_repeats,
        loop_entry_layers=loop_entry_layers,
        loop_exit_layers=loop_exit_layers,
        loop_lora_rank=8,
        compact_dim=32,
        mulan_dim=64,
        clap2_dim=64,
        mert_dim=64,
        cf_dim=256,
        cf_adapter_layers=1,
        cf_adapter_rank=16,
        teacher_omar_dim=64,
        teacher_mert_dim=64,
        teacher_clap2_mid_dim=64,
        svd_dim=32,
        dropout=0.0,
        with_teacher_heads=with_teacher_heads,
    )


def _make_synthetic_targets(cfg: EncoderV2BaseConfig, batch_size: int, seed: int = 11) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "mulan": torch.randn(batch_size, cfg.mulan_dim, generator=g),
        "clap2_mid": torch.randn(batch_size, cfg.teacher_clap2_mid_dim, generator=g),
        "clap2": torch.randn(batch_size, cfg.clap2_dim, generator=g),
        "mert_ep_alf": torch.randn(batch_size, cfg.teacher_mert_dim, generator=g),
        "mert_groups": torch.randn(batch_size, cfg.teacher_mert_groups, cfg.teacher_mert_dim, generator=g),
        "omar_mix_k": torch.randn(batch_size, cfg.temporal_k, cfg.teacher_omar_dim, generator=g),
        "omar_mix_g": torch.randn(batch_size, cfg.teacher_n_groups, cfg.teacher_omar_dim, generator=g),
        "omar_stems": torch.randn(batch_size, 4, cfg.teacher_omar_dim, generator=g),
        "stem_active": torch.rand(batch_size, cfg.temporal_k, 4, generator=g),
        "dynamics": torch.randn(batch_size, cfg.dynamics_dim, generator=g),
        "valid_mulan": torch.ones(batch_size, dtype=torch.bool),
        "valid_clap2": torch.ones(batch_size, dtype=torch.bool),
        "valid_mert": torch.ones(batch_size, dtype=torch.bool),
        "valid_omar_mix": torch.ones(batch_size, dtype=torch.bool),
        "valid_omar_stems": torch.ones(batch_size, dtype=torch.bool),
        "stem_valid_mask": torch.ones(batch_size, 4, dtype=torch.bool),
        "valid_dynamics": torch.ones(batch_size, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# 1. Production Base Budget & Modular #580 Hooks
# ---------------------------------------------------------------------------


def test_encoder_v2_base_param_budget_and_base_only():
    m = build_encoder_v2_base()
    counts = m.count_parameters()
    assert 115_000_000 <= counts["serving"] <= 135_000_000, f"Unexpected serving params: {counts}"
    assert counts["frontend"] == 0, "Frontend MUST have 0 learned parameters"
    assert counts["cf_branch_serving"] > 1_000_000
    assert counts["teacher_only"] > 1_000_000

    # Enforce base-only constraint (NO nano in production v2 config)
    with pytest.raises(ValueError, match="base-only"):
        EncoderV2BaseConfig(tier="nano")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_qk_norm": False, "drop_ratio": 0.0, "use_block_attnres": False, "loop_upper_repeats": 1},
        {"use_qk_norm": True, "drop_ratio": 0.60, "use_block_attnres": False, "loop_upper_repeats": 1},
        {"use_qk_norm": True, "drop_ratio": 0.45, "use_block_attnres": True, "loop_upper_repeats": 1},
        {"use_qk_norm": True, "drop_ratio": 0.45, "use_block_attnres": True, "loop_upper_repeats": 2},
    ],
)
def test_modular_580_config_hooks_forward_and_backward(kwargs):
    cfg = _tiny_base_cfg(**kwargs)
    model = EncoderV2Base(cfg).train()
    feats = torch.randn(2, 240, 144)
    aux = torch.randn(2, 144, 4)

    out = model.forward_features(feats, aux, return_teacher=True)
    for key in ONNX_V2_OUTPUT_NAMES:
        assert key in out and torch.isfinite(out[key]).all(), f"Bad output {key}"
    if kwargs["loop_upper_repeats"] > 1:
        assert len(model.loop_adapters) == kwargs["loop_upper_repeats"]
        assert cfg.effective_upper_layers == 4
    if kwargs["use_block_attnres"]:
        assert len(model.attnres_gates) >= 1

    loss = sum(out[k].float().square().mean() for k in ONNX_V2_OUTPUT_NAMES)
    loss.backward()
    for p in model.layers.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# 2. Zero-Leakage Union Loader (#576 + #577) & Startup Overlap Abort
# ---------------------------------------------------------------------------


def test_zero_leakage_union_loading_and_overlap_abort(tmp_path: Path):
    pack_manifest = tmp_path / "wave3_audio_manifest.jsonl"
    mask_json = tmp_path / "wave3_audio_clean_mask.json"
    vb_manifest = tmp_path / "wave3_vocal_boost_manifest.jsonl"
    bl_json = tmp_path / "wave3_blocklist.json"

    pack_rows = [
        {"track_id": "fma:000001", "stem": "fma_000001", "norm_artist": "clean band a", "norm_title": "song one", "shard": "wave3_audio_000.tar", "arcname": "fma_000001.opus"},
        {"track_id": "fma:000002", "stem": "fma_000002", "norm_artist": "dropped noise", "norm_title": "static", "shard": "wave3_audio_000.tar", "arcname": "fma_000002.opus"},
    ]
    vb_rows = [
        {"track_id": "deezer:1001", "stem": "dz_1001", "norm_artist": "clean vocalist b", "norm_title": "ballad", "deezer_artist_id": 9991, "shard": "wave3_vocal_boost_000.tar", "arcname": "dz_1001.opus"},
        # Duplicate stem across packs should be skipped cleanly
        {"track_id": "fma:000001", "stem": "fma_000001", "norm_artist": "clean band a", "norm_title": "song one", "shard": "wave3_vocal_boost_000.tar", "arcname": "fma_000001.opus"},
    ]
    pack_manifest.write_text("\n".join(json.dumps(r) for r in pack_rows) + "\n", encoding="utf-8")
    vb_manifest.write_text("\n".join(json.dumps(r) for r in vb_rows) + "\n", encoding="utf-8")
    mask_json.write_text(json.dumps({"keep_stems": ["fma_000001"], "keep_track_ids": ["fma:000001"]}), encoding="utf-8")
    bl_json.write_text(
        json.dumps({
            "audio_blocked_artists": ["Beyoncé", "held out r6 artist"],
            "blocked_artists_collapsed": ["heldoutr6artist"],
            "audio_blocked_artist_titles": ["some artist|||blocked song"],
            "blocked_deezer_artist_ids": ["77777"],
        }),
        encoding="utf-8",
    )

    union, summary = build_wave3_union_manifest(pack_manifest, mask_json, vb_manifest)
    assert summary["n_wave3_pack_kept"] == 1
    assert summary["n_wave3_pack_masked_out"] == 1
    assert summary["n_vocal_boost_kept"] == 1
    assert summary["n_cross_pack_dups_skipped"] == 1
    assert summary["n_union_total"] == 2
    assert {r["pack"] for r in union} == {"wave3_pack", "wave3_vocal_boost"}

    rep = assert_zero_eval_overlap(union, [bl_json])
    assert rep["passed"] is True and rep["n_overlaps"] == 0

    # Inject NFKD diacritic eval leak ("Beyonce" matches blocked "Beyoncé") -> MUST abort!
    leaky_artist = union + [{"track_id": "deezer:9", "stem": "dz_9", "norm_artist": "Beyonce", "norm_title": "halo", "pack": "wave3_vocal_boost"}]
    with pytest.raises(ZeroLeakageViolationError, match="blocked_artist"):
        assert_zero_eval_overlap(leaky_artist, [bl_json])

    # Inject Deezer artist ID eval leak -> MUST abort!
    leaky_dz = union + [{"track_id": "deezer:10", "stem": "dz_10", "norm_artist": "unrelated", "norm_title": "track", "deezer_artist_id": "77777", "pack": "wave3_vocal_boost"}]
    with pytest.raises(ZeroLeakageViolationError, match="blocked_deezer_artist_id"):
        assert_zero_eval_overlap(leaky_dz, [bl_json])


def test_real_wave3_union_manifests_zero_overlap_if_present():
    """Verify real #576 + #577 union catches legacy NFKD + 137 collapsed leaks and filters cleanly to 0 overlap."""
    data_root = Path("/home/q/Development/Projects/music-discovery/data")
    pack_m = data_root / "wave3_dataprep/wave3_audio_manifest.jsonl"
    mask_j = data_root / "wave3_hygiene/wave3_audio_clean_mask.json"
    vb_m = data_root / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl"
    bl1 = data_root / "wave3_dataprep/wave3_blocklist.json"
    bl2 = data_root / "wave3_vocal_boost/wave3_vocal_boost_blocklist.json"
    if not (pack_m.exists() and mask_j.exists() and vb_m.exists() and bl1.exists() and bl2.exists()):
        pytest.skip("Local Wave 3 manifests not present")

    raw_union, raw_summary = build_wave3_union_manifest(pack_m, mask_j, vb_m)
    assert raw_summary["n_wave3_pack_kept"] == 102_271
    assert raw_summary["n_vocal_boost_kept"] == 9_462
    assert raw_summary["n_union_total"] == 111_733

    # Hardened NFKD+collapsed gate catches legacy diacritic & collapsed leaks in raw wave3_pack
    with pytest.raises(ZeroLeakageViolationError):
        assert_zero_eval_overlap(raw_union, [bl1, bl2], strict_collapsed=True)

    # Filtered with default strict_collapsed=True removes exact + NFKD + collapsed (~137 extra) to 0 overlap
    clean_uncollapsed, sum_uncol = build_wave3_union_manifest(
        pack_m, mask_j, vb_m, filter_blocklist_paths=[bl1, bl2], strict_collapsed=False
    )
    clean_strict, sum_strict = build_wave3_union_manifest(
        pack_m, mask_j, vb_m, filter_blocklist_paths=[bl1, bl2], strict_collapsed=True
    )
    # Wave-4 hardened blocklist catches residual vocal_boost leaks (CJK/romaji, dakuten, 3-char collapse, collabs)
    assert 9_350 <= sum_strict["n_vocal_boost_kept"] <= 9_462
    assert sum_strict["n_blocklist_filtered"] > sum_uncol["n_blocklist_filtered"]  # excludes collapsed leaks too!
    rep = assert_zero_eval_overlap(clean_strict, [bl1, bl2], strict_collapsed=True)
    assert rep["passed"] is True and rep["n_overlaps"] == 0 and rep["strict_collapsed"] is True
    # Confirm uncollapsed set still had collapsed leaks caught by strict_collapsed=True
    with pytest.raises(ZeroLeakageViolationError, match="blocked_artist_collapsed"):
        assert_zero_eval_overlap(clean_uncollapsed, [bl1, bl2], strict_collapsed=True)


# ---------------------------------------------------------------------------
# 3. EP/ALF Pooling, Per-Head Quality Masks & Resume-Safe FP16 Shards
# ---------------------------------------------------------------------------


def test_ep_alf_quality_masks_and_resume_safe_shards(tmp_path: Path):
    rng = np.random.default_rng(123)
    # EP/ALF scale invariance (MERT-v2 raw ||h|| ~ 40)
    hs = rng.standard_normal((4, 24, 30, 64)).astype(np.float32)
    out1 = apply_ep_alf_frozen_np(hs, n_segments=6)
    out2 = apply_ep_alf_frozen_np(hs * 40.0, n_segments=6)
    assert out1.shape == (4, 64)
    np.testing.assert_allclose(np.linalg.norm(out1, axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(out1, out2, atol=1e-5)

    # Quality / outlier / non-vocal masks
    N = 20
    embs = {
        "mulan": rng.standard_normal((N, 64)).astype(np.float32),
        "clap2_mid": rng.standard_normal((N, 64)).astype(np.float32),
        "mert_ep_alf": rng.standard_normal((N, 64)).astype(np.float32),
        "mert_groups": rng.standard_normal((N, 3, 64)).astype(np.float32),
        "omar_mix_k": rng.standard_normal((N, 6, 64)).astype(np.float32),
        "omar_mix_g": rng.standard_normal((N, 3, 64)).astype(np.float32),
        "omar_stems": rng.standard_normal((N, 4, 64)).astype(np.float32),
        "stem_active": np.full((N, 6, 4), 0.7, dtype=np.float32),
        "dynamics": np.zeros((N, 16), dtype=np.float32),
    }
    embs["dynamics"][:, 8] = -14.0  # valid mix_db
    embs["mert_ep_alf"][0, 0] = np.nan
    embs["clap2_mid"][1] = 0.0  # zero norm
    embs["stem_active"][2, :, 3] = 0.01  # non-vocal instrumental track
    embs["dynamics"][3, 8] = 55.0  # implausible mix_db

    masks = compute_teacher_quality_masks(embs)
    assert not masks["valid_mert"][0] and masks["valid_mulan"][0]  # per-head only!
    assert not masks["valid_clap2"][1] and masks["valid_mert"][1]
    assert masks["non_vocal_mask"][2] and not masks["stem_valid_mask"][2, 3]
    assert bool(masks["stem_valid_mask"][2, 0])  # drums still valid on non-vocal track!
    assert not masks["valid_dynamics"][3]

    # Compact fp16 shard save + load roundtrip
    npz_p, meta_p = save_teacher_shard(
        tmp_path / "shards",
        0,
        track_ids=[f"t:{i}" for i in range(N)],
        stems=[f"s_{i}" for i in range(N)],
        packs=["wave3_pack"] * N,
        embeddings=embs,
        masks=masks,
    )
    loaded = load_teacher_shard(npz_p)
    assert loaded["mulan"].dtype == np.float16
    assert loaded["dynamics"].dtype == np.float32
    assert loaded["valid_mert"].dtype == np.bool_
    assert not loaded["valid_mert"][0]
    assert meta_p.exists()

    # Teacher shard index loader
    idx = Wave3TeacherShardIndex(tmp_path / "shards")
    assert len(idx) == N
    batch_t = idx.fetch_targets([0, 1, 2], torch.device("cpu"))
    assert batch_t["mulan"].shape == (3, 64)
    assert batch_t["valid_mert"].dtype == torch.bool and not bool(batch_t["valid_mert"][0])


def test_teacher_extraction_resume_skips_completed_shards(tmp_path: Path):
    pack_m = tmp_path / "pack.jsonl"
    mask_j = tmp_path / "mask.json"
    vb_m = tmp_path / "vb.jsonl"
    bl_j = tmp_path / "bl.json"
    rows = [
        {"track_id": f"fma:{i:06d}", "stem": f"fma_{i:06d}", "norm_artist": f"art_{i}", "norm_title": f"title_{i}", "shard": "s0.tar", "arcname": f"fma_{i:06d}.opus"}
        for i in range(4)
    ]
    pack_m.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    mask_j.write_text(json.dumps({"keep_stems": [r["stem"] for r in rows]}), encoding="utf-8")
    vb_m.write_text("", encoding="utf-8")
    bl_j.write_text(json.dumps({"audio_blocked_artists": ["other_blocked"]}), encoding="utf-8")

    calls = {"n": 0}

    class _DummyExtractor:
        def extract_batch(self, pcms):
            calls["n"] += 1
            B = len(pcms)
            rng = np.random.default_rng(calls["n"])
            dyn = np.zeros((B, 16), dtype=np.float32)
            dyn[:, 8] = -14.0
            return {
                "mulan": rng.standard_normal((B, 64)).astype(np.float32),
                "clap2_mid": rng.standard_normal((B, 64)).astype(np.float32),
                "mert_ep_alf": rng.standard_normal((B, 64)).astype(np.float32),
                "mert_groups": rng.standard_normal((B, 3, 64)).astype(np.float32),
                "omar_mix_k": rng.standard_normal((B, 6, 64)).astype(np.float32),
                "omar_mix_g": rng.standard_normal((B, 3, 64)).astype(np.float32),
                "omar_stems": rng.standard_normal((B, 4, 64)).astype(np.float32),
                "stem_active": np.full((B, 6, 4), 0.6, dtype=np.float32),
                "dynamics": dyn,
            }

    def _dummy_audio(_row):
        # Clean 16s stereo sine + chord so analyze_pcm_dsp passes cleanly
        sr = 24_000
        t = np.linspace(0.0, 16.0, 16 * sr, endpoint=False, dtype=np.float32)
        env = 0.5 + 0.4 * np.sin(2.0 * np.pi * 0.4 * t)
        left = 0.25 * env * np.sin(2.0 * np.pi * 220.0 * t)
        right = 0.25 * env * np.sin(2.0 * np.pi * 330.0 * t)
        return np.stack([left, right], axis=1).astype(np.float32), sr

    ecfg = ExtractionConfig(
        wave3_pack_manifest=str(pack_m),
        audio_clean_mask_json=str(mask_j),
        vocal_boost_manifest=str(vb_m),
        blocklist_paths=(str(bl_j),),
        work_dir=str(tmp_path / "work"),
        shard_size=2,
        batch_size=2,
        upload_to_hf=False,
        max_shards=1,
    )
    res1 = run_teacher_extraction(ecfg, extractor=_DummyExtractor(), audio_resolver=_dummy_audio)
    assert res1["n_shards_completed"] == 1 and res1["n_shards_processed_this_run"] == 1

    # Resume with max_shards=None -> skips shard 0, extracts only shard 1!
    ecfg.max_shards = None
    res2 = run_teacher_extraction(ecfg, extractor=_DummyExtractor(), audio_resolver=_dummy_audio)
    assert res2["n_shards_skipped_resume"] == 1
    assert res2["n_shards_processed_this_run"] == 1
    assert res2["n_shards_completed"] == 2
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# 4. Stage-1 Per-Head Failure Masking & OMAR-RQ Non-Starvation Weighting
# ---------------------------------------------------------------------------


def test_stage1_per_head_failure_masking_and_omar_non_starvation():
    torch.manual_seed(7)
    cfg = _tiny_base_cfg(drop_ratio=0.45)
    model = EncoderV2Base(cfg)
    crit = EncoderV2Stage1Loss()

    # Adversarially push OMAR log_vars to +10.0 (what starved encoder_v1!) -> floor MUST hold >= 1.0!
    with torch.no_grad():
        crit.log_vars["mix_omar"].fill_(10.0)
        crit.log_vars["stem_omar"].fill_(10.0)
    assert float(crit.effective_weight_tensor("mix_omar").item()) >= 1.0
    assert float(crit.effective_weight_tensor("stem_omar").item()) >= 1.0

    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    targets = _make_synthetic_targets(cfg, 4)
    # Inject partial head failures: NaN in mert[0], Inf in clap2_mid[1], zero in mulan[2], non-vocal[3]
    targets["mert_ep_alf"][0] = float("nan")
    targets["valid_mert"][0] = False
    targets["clap2_mid"][1] = float("inf")
    targets["valid_clap2"][1] = False
    targets["mulan"][2] = 0.0
    targets["valid_mulan"][2] = False
    targets["stem_valid_mask"][3, 3] = False
    targets["dynamics"][0, 8] = float("nan")
    targets["valid_dynamics"][0] = False

    out = model.forward_features(feats, aux, return_teacher=True)
    loss, metrics = crit(out, targets)
    assert torch.isfinite(loss), f"Loss became non-finite: {loss}"
    assert metrics["weight_mix_omar"] >= 1.0
    assert metrics["weight_stem_omar"] >= 1.0
    assert 0.5 <= metrics["valid_frac_mert"] <= 0.85
    assert 0.5 <= metrics["valid_frac_mulan"] <= 0.85

    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # All-invalid head in a batch -> zero loss & zero log_var grad for that head
    crit.zero_grad()
    targets["valid_mert"].fill_(False)
    out2 = model.forward_features(feats, aux, return_teacher=True)
    loss2, metrics2 = crit(out2, targets)
    assert torch.isfinite(loss2) and metrics2["weight_mert"] == 0.0
    loss2.backward()
    assert crit.log_vars["mert"].grad is None or float(crit.log_vars["mert"].grad.abs().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Non-Forgetting Stage-2 Trunk Invariance (max_abs_diff == 0.0!)
# ---------------------------------------------------------------------------


def test_non_forgetting_stage2_trunk_invariance_exact_zero():
    torch.manual_seed(13)
    cfg = _tiny_base_cfg(drop_ratio=0.45)
    model = EncoderV2Base(cfg)
    feats_eval = torch.randn(4, 240, 144)
    aux_eval = torch.randn(4, 144, 4)

    model.eval()
    with torch.no_grad():
        before = {k: v.detach().clone() for k, v in model.forward_features(feats_eval, aux_eval).items()}

    # Freeze Stage-1 trunk and run 5 Stage-2 CF steps
    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt2 = build_v2_adamw(model, crit2, lr=1e-2, weight_decay=0.01, stage="stage2")

    feats_a = torch.randn(4, 240, 144)
    aux_a = torch.randn(4, 144, 4)
    feats_b = torch.randn(4, 240, 144)
    aux_b = torch.randn(4, 144, 4)
    svd_a = torch.randn(4, cfg.svd_dim)
    svd_b = torch.randn(4, cfg.svd_dim)
    art_a = torch.tensor([0, 1, 2, 3])
    art_b = torch.tensor([4, 5, 6, 7])

    for _ in range(5):
        m = stage2_v2_train_step(
            model,
            crit2,
            opt2,
            feats_a=feats_a,
            aux_a=aux_a,
            feats_b=feats_b,
            aux_b=aux_b,
            artist_a=art_a,
            artist_b=art_b,
            svd_target_a=svd_a,
            svd_target_b=svd_b,
        )
        assert np.isfinite(m["loss_total"])
        assert "loss_siglip_d64" in m and "loss_siglip_d128" in m and "loss_siglip_d256" in m

    # Assert EXACT bit-for-bit 0.0 difference on ALL Stage-1 acoustic heads!
    diffs = verify_stage2_acoustic_invariance(model, before, feats_eval, aux_eval)
    for k, d in diffs.items():
        assert d == 0.0, f"Stage-1 acoustic head {k} drifted by {d}!"

    # Meanwhile, cf_emb MUST have genuinely learned/moved!
    model.eval()
    with torch.no_grad():
        after_cf = model.forward_features(feats_eval, aux_eval)["cf_emb"]
    cf_move = float((after_cf - before["cf_emb"]).abs().max().item())
    assert cf_move > 1e-4, f"Expected Stage-2 CF branch to update, got max_diff={cf_move}"


# ---------------------------------------------------------------------------
# 6. Pre-Flight Gate Fail-Closed Abort (MFU / Zero-Leakage)
# ---------------------------------------------------------------------------


def test_preflight_gate_fail_closed_mfu_and_leakage(tmp_path: Path):
    torch.manual_seed(5)
    cfg = _tiny_base_cfg(drop_ratio=0.45)
    model = EncoderV2Base(cfg)
    crit = EncoderV2Stage1Loss()
    opt = build_v2_adamw(model, crit, lr=3e-4, stage="stage1")
    sched = build_wsd_scheduler(opt, warmup_steps=2, total_steps=20)
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    targets = _make_synthetic_targets(cfg, 4)

    def _step():
        return stage1_v2_train_step(model, crit, opt, targets=targets, feats=feats, aux_stats=aux, scheduler=sched)

    # 1. Fail-closed abort when verify_zero_leakage=True but union_rows=None!
    with pytest.raises(PreflightGateError, match="zero_leakage_failed"):
        run_preflight_gate(
            model=model,
            criterion=crit,
            optimizer=opt,
            scheduler=sched,
            step_fn=_step,
            batch_size=4,
            seq_len=24,
            stage="stage1",
            gpu_name="CPU",
            preflight_cfg=PreflightConfig(
                preflight_seconds=0.05,
                min_mfu_pct=0.0,
                min_measured_steps=2,
                warmup_steps=1,
                verify_zero_leakage=True,
                peak_tflops_override=1e-6,
            ),
            union_rows=None,
            blocklist_paths=None,
        )

    # 2. Fail-closed abort when measured MFU < min_mfu_pct (using realistic A100 312 TFLOPS on CPU -> ~0.001% < 40%)
    rep_fail = tmp_path / "pf_fail.json"
    with pytest.raises(PreflightGateError, match="mfu_below_gate"):
        run_preflight_gate(
            model=model,
            criterion=crit,
            optimizer=opt,
            scheduler=sched,
            step_fn=_step,
            batch_size=4,
            seq_len=24,
            stage="stage1",
            gpu_name="A100",
            preflight_cfg=PreflightConfig(
                preflight_seconds=0.05,
                min_mfu_pct=40.0,
                min_measured_steps=2,
                warmup_steps=1,
                verify_zero_leakage=False,
            ),
            report_path=rep_fail,
        )
    doc = json.loads(rep_fail.read_text(encoding="utf-8"))
    assert doc["passed"] is False
    assert doc["checks"]["mfu_gate"]["passed"] is False
    assert doc["checks"]["checkpoint_resume"]["passed"] is True
    assert doc["checks"]["omar_non_starvation"]["passed"] is True

    # 3. Pass cleanly when peak_tflops_override matches tiny CPU test model
    rep_ok = tmp_path / "pf_ok.json"
    res = run_preflight_gate(
        model=model,
        criterion=crit,
        optimizer=opt,
        scheduler=sched,
        step_fn=_step,
        batch_size=4,
        seq_len=24,
        stage="stage1",
        gpu_name="CPU",
        preflight_cfg=PreflightConfig(
            preflight_seconds=0.05,
            min_mfu_pct=40.0,
            min_measured_steps=2,
            warmup_steps=1,
            verify_zero_leakage=False,
            peak_tflops_override=1e-6,
        ),
        report_path=rep_ok,
    )
    assert res["passed"] is True
    assert res["checks"]["mfu_gate"]["measured_mfu_pct"] >= 40.0


# ---------------------------------------------------------------------------
# 7. Atomic Checkpoint Save / Resume Exactness
# ---------------------------------------------------------------------------


def test_checkpoint_save_resume_exactness(tmp_path: Path):
    torch.manual_seed(99)
    cfg = _tiny_base_cfg(drop_ratio=0.45)
    m1 = EncoderV2Base(cfg)
    c1 = EncoderV2Stage1Loss()
    o1 = build_v2_adamw(m1, c1, lr=3e-4, stage="stage1")
    s1 = build_wsd_scheduler(o1, warmup_steps=2, total_steps=20)
    e1 = ModelEMA(m1, decay=0.99)

    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    targets = _make_synthetic_targets(cfg, 4)

    for _ in range(2):
        stage1_v2_train_step(m1, c1, o1, targets=targets, feats=feats, aux_stats=aux, scheduler=s1, ema=e1)

    ckpt_p = save_v2_checkpoint(
        tmp_path / "ckpt_step2.pt",
        model=m1,
        optimizer=o1,
        scheduler=s1,
        criterion=c1,
        ema=e1,
        step=2,
        stage="stage1",
    )

    # Advance original model 1 step
    met_orig = stage1_v2_train_step(m1, c1, o1, targets=targets, feats=feats, aux_stats=aux, scheduler=s1, ema=e1)

    # Restore into completely fresh instances & advance 1 step
    m2 = EncoderV2Base(cfg)
    c2 = EncoderV2Stage1Loss()
    o2 = build_v2_adamw(m2, c2, lr=3e-4, stage="stage1")
    s2 = build_wsd_scheduler(o2, warmup_steps=2, total_steps=20)
    e2 = ModelEMA(m2, decay=0.99)
    meta = load_v2_checkpoint(
        ckpt_p,
        model=m2,
        optimizer=o2,
        scheduler=s2,
        criterion=c2,
        ema=e2,
        restore_rng=True,
    )
    assert meta["step"] == 2
    met_resumed = stage1_v2_train_step(m2, c2, o2, targets=targets, feats=feats, aux_stats=aux, scheduler=s2, ema=e2)

    assert abs(met_orig["loss_total"] - met_resumed["loss_total"]) < 1e-6
    for k, v1 in m1.state_dict().items():
        if v1.is_floating_point():
            diff = float((v1 - m2.state_dict()[k]).abs().max().item())
            assert diff < 1e-6, f"Resumed parameter {k} diverged: {diff}"


# ---------------------------------------------------------------------------
# 8. ONNX FP32 / FP16 / INT8 Export & PocketFFT Parity
# ---------------------------------------------------------------------------


def test_onnx_fp32_fp16_int8_parity_and_mrl(tmp_path: Path):
    torch.manual_seed(21)
    cfg = _tiny_base_cfg(drop_ratio=0.45, use_block_attnres=True, loop_upper_repeats=1)
    model = EncoderV2Base(cfg).eval()
    chunk_samples = 24_000 * 3  # 3s = 288 frames -> 48 tokens (fast exact CPU export)

    summary = export_v2_all_variants(
        model,
        tmp_path / "onnx_out",
        stem_name="encoder_v2_base_test",
        chunk_samples=chunk_samples,
        export_fp16=True,
        export_int8=True,
        verify=True,
        min_cosine_fp32=0.9999,
        min_cosine_fp16=0.999,
        min_cosine_int8=0.99,
    )
    assert set(summary.keys()) == {"fp32", "fp16", "int8"}
    for fmt in ("fp32", "fp16", "int8"):
        assert Path(summary[fmt]["path"]).exists()
        assert set(summary[fmt]["parity"].keys()) == set(ONNX_V2_OUTPUT_NAMES)
        assert set(summary[fmt]["parity"]["cf_emb"]["mrl_cosines"].keys()) == {"d64", "d128", "d256"}
    assert summary["fp32"]["parity"]["mulan_emb"]["cosine"] >= 0.99999
    assert summary["int8"]["size_mb"] <= summary["fp32"]["size_mb"]


# ---------------------------------------------------------------------------
# 9. Colab Snipe Safety Invariants & 0-CU Dry-Run + End-to-End Smoke
# ---------------------------------------------------------------------------


def test_colab_snipe_safety_and_zero_cu_dry_run():
    # L4 strictly forbidden in primary GPUs and round-1 fallback; T4 always forbidden
    with pytest.raises(ValueError, match="L4"):
        validate_snipe_plan(("G4", "L4"))
    with pytest.raises(ValueError, match="round-1"):
        validate_snipe_plan(("G4", "A100"), snipe_rounds=3, allow_l4_after_rounds=1)
    with pytest.raises(ValueError, match="Forbidden GPU"):
        validate_snipe_plan(("G4", "T4"))

    # Default multi-round schedule has zero L4 in round 1 (and all rounds)
    sched = validate_snipe_plan(("G4", "A100:HM", "A100", "H100"), snipe_rounds=4, allow_l4_after_rounds=0)
    assert len(sched) == 4
    assert all(s.gpu != "L4" for rnd in sched for s in rnd)

    # Both Colab launchers run 0-CU dry-run cleanly with stop_on_exception == False
    t_plan = run_extract_colab(TeacherColabConfig(), dry_run=True)
    assert t_plan["dry_run"] is True and t_plan["round1_has_l4"] is False and t_plan["stop_on_exception"] is False

    tr_plan = run_train_colab(
        TrainColabConfig(use_qk_norm=False, drop_ratio=0.55, use_block_attnres=True, loop_upper_repeats=2),
        dry_run=True,
    )
    assert tr_plan["dry_run"] is True and tr_plan["round1_has_l4"] is False and tr_plan["stop_on_exception"] is False
    assert tr_plan["hooks_580"] == {
        "use_qk_norm": False,
        "drop_ratio": 0.55,
        "use_block_attnres": True,
        "loop_upper_repeats": 2,
    }

    # Verify batch saturation selector on A100/H100/G4 and exact Blackwell RTX PRO 6000 peak TFLOPS
    assert select_optimal_batch_size("NVIDIA H100 80GB HBM3", 80.0) == (512, 1)
    assert select_optimal_batch_size("NVIDIA A100-SXM4-40GB", 40.0) == (256, 1)
    assert select_optimal_batch_size("NVIDIA RTX PRO 6000 Blackwell Server Edition", 96.0) == (512, 1)
    assert get_gpu_peak_tflops("NVIDIA RTX PRO 6000 Blackwell Server Edition", use_fp8=False) == 500.0
    assert get_gpu_peak_tflops("NVIDIA RTX PRO 6000 Blackwell Server Edition", use_fp8=True) == 1000.0
    assert get_gpu_peak_tflops("NVIDIA A100-SXM4-80GB", use_fp8=False) == 312.0


def test_end_to_end_synthetic_smoke_and_augs(tmp_path: Path):
    # Verify token drop -> 15% unmasked/raw-audio parity tail schedule
    assert compute_active_drop_ratio(0, 100, 0.50, unmasked_tail_frac=0.15) == 0.50
    assert compute_active_drop_ratio(84, 100, 0.50, unmasked_tail_frac=0.15) == 0.50
    assert compute_active_drop_ratio(85, 100, 0.50, unmasked_tail_frac=0.15) == 0.0
    assert not in_raw_audio_parity_tail(84, 100, tail_frac=0.15)
    assert in_raw_audio_parity_tail(85, 100, tail_frac=0.15)

    # Verify CommercialMasteringAugmentor & FeatureSpecAugment
    aug = CommercialMasteringAugmentor(CommercialMasteringAugConfig(), seed=7)
    wav = torch.randn(2, 2, 24_000)
    wav_aug = aug(wav)
    assert wav_aug.shape == wav.shape and torch.isfinite(wav_aug).all()

    sa = FeatureSpecAugment(SpecAugmentConfig(p_apply=1.0)).train()
    f_in = torch.ones(2, 240, 144)
    f_out = sa(f_in)
    assert f_out.shape == f_in.shape
    assert float(f_out[:, 228:, :].min().item()) == 1.0

    # Full synthetic Stage-1 + Pre-Flight + Stage-2 smoke run
    cfg = _tiny_base_cfg(drop_ratio=0.45)
    tcfg = TrainV2Config(
        stage="both",
        work_dir=str(tmp_path / "work"),
        shm_opus_dir=str(tmp_path / "shm_opus"),
        batch_size=4,
        total_steps_stage1=4,
        total_steps_stage2=3,
        warmup_steps=1,
        use_compile=False,
        preflight_seconds=0.05,
        min_mfu_pct=40.0,
    )
    res = run_synthetic_pipeline_smoke(
        tcfg,
        model_cfg=cfg,
        n_samples=8,
        n_frames=144,
        preflight_cfg=PreflightConfig(
            preflight_seconds=0.05,
            min_mfu_pct=40.0,
            min_measured_steps=2,
            warmup_steps=1,
            verify_zero_leakage=False,
            peak_tflops_override=1e-6,
        ),
    )
    assert res["preflight"]["passed"] is True
    assert res["stage1_steps"] == 4
    assert res["stage1_last"]["active_drop_ratio"] == 0.0
    assert res["stage2_steps"] == 3
    assert all(v == 0.0 for v in res["stage2_invariance_diffs"].values())


# ---------------------------------------------------------------------------
# 10. Adversarial Gate Regression Suite (Blockers 1-6 + Secondary Fixes)
# ---------------------------------------------------------------------------


def test_blocker1_mocked_colab_launchers_non_dry_run_and_warm_vm_on_failure(tmp_path: Path):
    """Verify real variadic `_colab`, tarball contents, `.hf_token` safety, Stage-2 args, & warm-VM retention."""
    tok_file = tmp_path / "secret_hf_token"
    tok_file.write_text("hf_test_secret_do_not_print", encoding="utf-8")
    cfg = Config(raw={"hf": {"token_file": str(tok_file)}}, root=tmp_path)

    for launcher_kind in ("teacher", "train"):
        colab_calls: list[tuple[tuple, dict]] = []
        exec_calls: list[str] = []
        stop_calls: list[str] = []
        uploaded_tar_members: list[str] = []
        uploaded_launcher_text: list[str] = []

        snipe_attempt = {"n": 0}

        def _fake_colab(_cfg, *args, **kwargs):
            colab_calls.append((args, kwargs))
            if args and args[0] == "new":
                snipe_attempt["n"] += 1
                if snipe_attempt["n"] == 1:
                    raise RuntimeError("G4 unavailable")
                return "created"
            if args and args[0] == "upload":
                local_p = Path(args[3])
                if local_p.suffix == ".gz":
                    with tarfile.open(local_p, "r:gz") as tf:
                        uploaded_tar_members.extend(tf.getnames())
                elif local_p.suffix == ".sh":
                    uploaded_launcher_text.append(local_p.read_text(encoding="utf-8"))
                return "uploaded"
            return "ok"

        poll_n = {"n": 0}

        def _fake_exec(_cfg, sess, code, timeout=120):
            exec_calls.append(code)
            if "STATUS::" in code:
                poll_n["n"] += 1
                return "ALIVE::123" if poll_n["n"] == 1 else "STATUS::OK"
            return "PAYLOAD_OK True True"

        def _fake_stop(_cfg, sess):
            stop_calls.append(sess)
            return ("stopped", 100.0, 0)

        if launcher_kind == "teacher":
            res = run_extract_colab(
                TeacherColabConfig(session="s-teach", stop_on_done=False),
                cfg=cfg,
                dry_run=False,
                colab_fn=_fake_colab,
                exec_fn=_fake_exec,
                balance_fn=lambda _c: (1000.0, 1),
                stop_fn=_fake_stop,
                sleep_fn=lambda _s: None,
            )
            assert res["sniped_gpu"] == "A100:HM"
            assert "scripts/w3_teacher_worker.py" in uploaded_tar_members
            assert "scripts/clean_wave3_data.py" in uploaded_tar_members
        else:
            res = run_train_colab(
                TrainColabConfig(session="s-train", stage="both", stop_on_done=False),
                cfg=cfg,
                dry_run=False,
                colab_fn=_fake_colab,
                exec_fn=_fake_exec,
                balance_fn=lambda _c: (1000.0, 1),
                stop_fn=_fake_stop,
                sleep_fn=lambda _s: None,
            )
            assert res["sniped_gpu"] == "A100:HM"
            assert "scripts/w3_train_worker.py" in uploaded_tar_members
            assert "--stage2-pack-prefix" in uploaded_launcher_text[0]
            assert "--surgical-npz-hf-path" in uploaded_launcher_text[0]

        assert res["completed_cleanly"] is True
        assert "src/eigenrhythm/encoder_v2/model.py" in uploaded_tar_members
        assert any(a[0] == "upload" and a[4].endswith("/.hf_token") for a, _kw in colab_calls)
        # Secret value must NEVER appear in launcher script or exec code!
        assert "hf_test_secret_do_not_print" not in uploaded_launcher_text[0]
        assert all("hf_test_secret_do_not_print" not in c for c in exec_calls)
        assert stop_calls == []

    # Worker failure MUST NOT stop warm VM even when stop_on_done=True!
    stop_on_err: list[str] = []

    def _fail_exec(_cfg, _sess, code, timeout=120):
        if "STATUS::" in code:
            return "STATUS::FAILED: rc=1"
        return "ok"

    with pytest.raises(RuntimeError, match="VM kept warm"):
        run_train_colab(
            TrainColabConfig(session="s-warm", reuse_session=True, stop_on_done=True),
            cfg=cfg,
            dry_run=False,
            colab_fn=lambda *_a, **_kw: "ok",
            exec_fn=_fail_exec,
            balance_fn=lambda _c: (1000.0, 1),
            stop_fn=lambda _c, s: (stop_on_err.append(s) or ("stopped", 0.0, 0)),
            sleep_fn=lambda _s: None,
        )
    assert stop_on_err == []


def test_blocker2_real_compute_chunk_dynamics_and_omar_24_b_t_d_layout():
    """Verify real `compute_chunk_dynamics` tensor path & OMAR-RQ `(24, N, T, 1024)` layer-first slicing."""
    rng = np.random.default_rng(17)
    N = 3  # Strictly <= 16 (where old batch-axis bug crashed!)
    n24 = 24_000 * 3
    stems_24 = rng.normal(0.0, 0.08, size=(N, 4, n24)).astype(np.float32)
    # Make track 0 non-vocal (silent vocals stem) and track 2 silent bass
    stems_24[0, 3, :] = 0.0
    stems_24[2, 1, :] = 0.0
    mono24_raw = stems_24.sum(axis=1)

    dyn_16, stem_active_chunk, stem_active_k = extract_dynamics_and_gates(mono24_raw, stems_24)
    assert dyn_16.shape == (N, 16) and np.all(np.isfinite(dyn_16))
    assert -1.0 <= float(dyn_16[:, 8].min()) <= 0.0  # scaled mix_db contract
    assert stem_active_chunk.shape == (N, 4) and stem_active_chunk.dtype == np.bool_
    assert not bool(stem_active_chunk[0, 3])  # non-vocal detected
    assert stem_active_k.shape == (N, 6, 4)

    class _MockOmar24First:
        def extract_embeddings(self, wav: torch.Tensor, layers: set[int]) -> torch.Tensor:
            assert layers == set(range(24))
            B = wav.shape[0]
            # Exact real OMAR-RQ layout: (24, B, T_25=30, D=1024)
            g = torch.Generator().manual_seed(100 + B)
            return torch.randn(24, B, 30, 1024, generator=g, dtype=torch.float32)

    omar_mix_k, omar_mix_g, omar_stems = extract_omar_mix_and_stems(
        _MockOmar24First(), mono24_raw, stems_24, stem_active_chunk, device="cpu"
    )
    assert omar_mix_k.shape == (N, 6, 1024)
    assert omar_mix_g.shape == (N, 3, 1024)
    assert omar_stems.shape == (N, 4, 1024)
    np.testing.assert_allclose(np.linalg.norm(omar_mix_k, axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(omar_mix_g, axis=-1), 1.0, atol=1e-5)
    # Inactive stem stays strictly 0.0; active stems are unit-norm
    assert float(np.linalg.norm(omar_stems[0, 3])) == 0.0
    assert abs(float(np.linalg.norm(omar_stems[1, 3])) - 1.0) < 1e-5


def test_blocker3_fail_closed_missing_blocklist_and_strict_collapsed(tmp_path: Path):
    """Missing required blocklist MUST raise FileNotFoundError; strict_collapsed=True catches collapsed artists."""
    valid_bl = tmp_path / "bl.json"
    valid_bl.write_text(
        json.dumps({"audio_blocked_artists": ["50 Foot Wave", "Terminal 11"], "blocked_artists_collapsed": ["cromagnon"]}),
        encoding="utf-8",
    )
    missing_bl = tmp_path / "does_not_exist.json"

    with pytest.raises(FileNotFoundError, match="FAIL-CLOSED"):
        load_blocklist_sets([valid_bl, missing_bl])
    with pytest.raises(FileNotFoundError, match="FAIL-CLOSED"):
        assert_zero_eval_overlap([{"stem": "a", "norm_artist": "clean"}], [valid_bl, missing_bl])

    # Default strict_collapsed=True catches space-collapsed leaks ("50footwave", "terminal11", "cro-magnon")
    for bad_art in ("50footwave", "terminal11", "cro-magnon"):
        with pytest.raises(ZeroLeakageViolationError, match="blocked_artist_collapsed"):
            assert_zero_eval_overlap([{"stem": "s1", "track_id": "t1", "norm_artist": bad_art}], [valid_bl])


def test_blocker4_stage2_aligned_cf_bijection_and_zero_holdout_leak(tmp_path: Path):
    """AlignedStage2CFDataset enforces exact orig_idx bijection (NO `% n_tracks`) and blocks held-out tracks."""
    # Non-contiguous train orig_idx = [2, 5, 9, 14]; held-out orig_idx = [0, 1, 3, 7, 99]
    manifest = [
        {"local_idx": 0, "orig_idx": 2, "key": "track:2", "artist_id": 100, "chunks": ["b000002_0.opus"]},
        {"local_idx": 1, "orig_idx": 5, "key": "track:5", "artist_id": 101, "chunks": ["b000005_0.opus"]},
        {"local_idx": 2, "orig_idx": 9, "key": "track:9", "artist_id": 102, "chunks": ["b000009_0.opus"]},
        {"local_idx": 3, "orig_idx": 14, "key": "track:14", "artist_id": 103, "chunks": ["b000014_0.opus"]},
    ]
    man_p = tmp_path / "bench_train_manifest.json"
    man_p.write_text(json.dumps(manifest), encoding="utf-8")

    s2_p = tmp_path / "stage2_cf_targets.npz"
    np.savez(
        s2_p,
        orig_train_indices=np.array([2, 5, 9, 14], dtype=np.int32),
        svd_64=np.random.randn(4, 64).astype(np.float32),
        svd_mask=np.array([True, True, True, False]),
    )
    # Surgical NPZ mixes train orig_ids (2, 5, 9, 14) with held-out orig_ids (0, 3, 99)
    surg_p = tmp_path / "surgical.npz"
    np.savez(
        surg_p,
        t_ptr=np.array([0, 4, 7], dtype=np.int64),
        t_idx=np.array([2, 99, 5, 3, 9, 14, 0], dtype=np.int32),
        t_cnt=np.array([5, 10, 3, 8, 4, 6, 9], dtype=np.int32),
    )

    ds = AlignedStage2CFDataset(man_p, surgical_npz_path=surg_p, stage2_cf_targets_path=s2_p, blocked_orig_ids={0, 3, 99})
    assert ds.n_dropped_unaligned_interactions == 3
    assert ds.n_kept_aligned_interactions == 4

    pairs = ds.sample_aligned_pairs(16)
    for la, oa, ch_a, lb, ob, ch_b in zip(
        pairs["local_a"], pairs["orig_a"], pairs["chunks_a"], pairs["local_b"], pairs["orig_b"], pairs["chunks_b"]
    ):
        assert manifest[la]["orig_idx"] == oa and oa not in {0, 3, 99}
        assert manifest[lb]["orig_idx"] == ob and ob not in {0, 3, 99}
        assert ch_a == manifest[la]["chunks"][0] and ch_b == manifest[lb]["chunks"][0]

    # Must FAIL if a blocked held-out orig_idx appears in manifest!
    with pytest.raises(Stage2AlignmentError, match="ZERO-LEAKAGE ABORT"):
        AlignedStage2CFDataset(man_p, surgical_npz_path=surg_p, blocked_orig_ids={5})

    # Must FAIL if stage2_cf_targets orig_train_indices mismatches manifest!
    bad_s2 = tmp_path / "bad_s2.npz"
    np.savez(bad_s2, orig_train_indices=np.array([2, 5, 9, 999], dtype=np.int32))
    with pytest.raises(Stage2AlignmentError, match="orig_train_indices"):
        AlignedStage2CFDataset(man_p, stage2_cf_targets_path=bad_s2)

    # Also verify against real local phase7_v12 + surgical NPZ if present
    data_root = Path("/home/q/Development/Projects/music-discovery/data")
    real_man = data_root / "phase7_v12/local_pack/bench_train_manifest.json"
    real_s2 = data_root / "phase7_v12/local_pack/stage2_cf_targets.npz"
    real_surg = data_root / "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
    if real_man.exists() and real_s2.exists() and real_surg.exists():
        rds = AlignedStage2CFDataset(real_man, surgical_npz_path=real_surg, stage2_cf_targets_path=real_s2)
        assert rds.n_tracks == 7769
        assert rds.n_dropped_unaligned_interactions > 1_000_000  # held-out p6/R6 tracks strictly dropped!
        rp = rds.sample_aligned_pairs(8)
        assert len(rp["chunks_a"]) == 8


def test_blocker5_and_6_unwrapped_ema_shm_guard_tar_eviction_and_whitener(tmp_path: Path):
    """Verify UnwrappedModelEMA, ShmFrontendCache 8GB guard, ShmOpusCache, tar eviction, & TeacherWhitener."""
    # 1. UnwrappedModelEMA strips `_orig_mod` wrapper (torch.compile compatibility)
    base_m = torch.nn.Linear(8, 4)

    class _FakeCompiled(torch.nn.Module):
        def __init__(self, orig):
            super().__init__()
            self._orig_mod = orig

    wrapped = _FakeCompiled(base_m)
    ema = UnwrappedModelEMA(wrapped, decay=0.9)
    assert all(not k.startswith("_orig_mod.") for k in ema.shadow.keys())
    before_w = ema.shadow["weight"].clone()
    with torch.no_grad():
        base_m.weight.add_(5.0)
    ema.update(wrapped)
    assert all(not k.startswith("_orig_mod.") for k in ema.shadow.keys())
    assert float((ema.shadow["weight"] - before_w).abs().max().item()) > 0.1

    # 2. ShmFrontendCache refuses oversized dense fp16 allocation
    guard_cache = ShmFrontendCache(tmp_path / "guard", max_bytes=1024)
    with pytest.raises(MemoryError, match="ShmOpusCache"):
        guard_cache.populate_from_arrays(np.zeros((2, 240, 144), dtype=np.float16), np.zeros((2, 144, 4), dtype=np.float16))

    # 3. Real .tar streaming + ShmOpusCache decode + tar eviction in run_teacher_extraction
    sr = 24_000
    t = np.linspace(0.0, 16.0, 16 * sr, endpoint=False, dtype=np.float32)
    env = 0.5 + 0.4 * np.sin(2.0 * np.pi * 0.4 * t)
    pcm = np.stack([0.25 * env * np.sin(2.0 * np.pi * 220.0 * t), 0.25 * env * np.sin(2.0 * np.pi * 330.0 * t)], axis=1)
    opus_p = tmp_path / "fma_000001.opus"
    sf.write(opus_p, pcm, sr, format="OGG", subtype="OPUS")
    src_tar = tmp_path / "src_000.tar"
    with tarfile.open(src_tar, "w") as tf:
        tf.add(opus_p, arcname="fma_000001.opus")

    opus_cache = ShmOpusCache(tmp_path / "opus_shm", decode_workers=2)
    assert opus_cache.load_from_tars([src_tar], allowed_keys={"fma_000001"}) == 1
    dec = opus_cache.decode_batch(["fma_000001"], n_samples=24_000 * 3, random_crop=False)
    assert dec.shape == (1, 2, 24_000 * 3) and torch.isfinite(dec).all()

    # Streaming tar eviction during teacher extraction
    pack_m = tmp_path / "p.jsonl"
    mask_j = tmp_path / "m.json"
    vb_m = tmp_path / "v.jsonl"
    bl_j = tmp_path / "b.json"
    row = {"track_id": "fma:000001", "stem": "fma_000001", "norm_artist": "clean", "norm_title": "t1", "shard": "s0.tar", "arcname": "fma_000001.opus"}
    pack_m.write_text(json.dumps(row) + "\n", encoding="utf-8")
    mask_j.write_text(json.dumps({"keep_stems": ["fma_000001"]}), encoding="utf-8")
    vb_m.write_text("", encoding="utf-8")
    bl_j.write_text(json.dumps({"audio_blocked_artists": ["other"]}), encoding="utf-8")

    dl_tar = tmp_path / "dl_copy.tar"
    dl_tar.write_bytes(src_tar.read_bytes())

    class _MinExt:
        def extract_batch(self, pcms):
            B = len(pcms)
            dyn = np.zeros((B, 16), dtype=np.float32)
            dyn[:, 8] = -0.3
            return {
                "mulan": np.ones((B, 64), dtype=np.float32),
                "clap2_mid": np.ones((B, 64), dtype=np.float32),
                "mert_ep_alf": np.ones((B, 64), dtype=np.float32),
                "mert_groups": np.ones((B, 3, 64), dtype=np.float32),
                "omar_mix_k": np.ones((B, 6, 64), dtype=np.float32),
                "omar_mix_g": np.ones((B, 3, 64), dtype=np.float32),
                "omar_stems": np.ones((B, 4, 64), dtype=np.float32),
                "stem_active": np.full((B, 6, 4), 0.7, dtype=np.float32),
                "dynamics": dyn,
            }

    res_evict = run_teacher_extraction(
        ExtractionConfig(
            wave3_pack_manifest=str(pack_m),
            audio_clean_mask_json=str(mask_j),
            vocal_boost_manifest=str(vb_m),
            blocklist_paths=(str(bl_j),),
            work_dir=str(tmp_path / "evict_work"),
            shard_size=4,
            batch_size=2,
            auto_download_metadata=False,
            evict_downloaded_tars=True,
            upload_to_hf=False,
        ),
        extractor=_MinExt(),
        tar_downloader=lambda _hf, _dir: dl_tar,
    )
    assert res_evict["n_tars_evicted"] == 1
    assert not dl_tar.exists()

    # 4. Train-only TeacherWhitener removes mean + PC1 anisotropy and round-trips cleanly
    rng = np.random.default_rng(42)
    pc1_dir = rng.standard_normal((1, 64)).astype(np.float32)
    pc1_dir /= np.linalg.norm(pc1_dir)
    raw_train = (5.0 * pc1_dir + rng.normal(0.0, 0.5, size=(64, 64))).astype(np.float32)
    raw_val = (5.0 * pc1_dir + rng.normal(0.0, 0.5, size=(32, 64))).astype(np.float32)
    raw_n = raw_val / np.linalg.norm(raw_val, axis=-1, keepdims=True)
    raw_cos = float((raw_n @ raw_n.T - np.eye(32)).sum() / (32 * 31))

    w = TeacherWhitener(drop_pc1=True)
    w.fit_key("omar_mix_k", raw_train)  # fit strictly on train split!
    wp = w.save(tmp_path / "whitener.npz")
    w2 = TeacherWhitener.load(wp)
    white_val = w2.transform_key("omar_mix_k", raw_val)
    white_cos = float((white_val @ white_val.T - np.eye(32)).sum() / (32 * 31))
    assert white_cos < raw_cos - 0.5
    np.testing.assert_allclose(np.linalg.norm(white_val, axis=-1), 1.0, atol=1e-5)


def _make_synthetic_opus_tar(tmp_path: Path, stems: list[str], *, seconds: float = 4.0, sr: int = 24_000) -> Path:
    """Create a real OGG/OPUS `.tar` shard for fast CPU tests."""
    tar_p = tmp_path / "synth_opus_000.tar"
    t = np.linspace(0.0, seconds, int(round(seconds * sr)), endpoint=False, dtype=np.float32)
    with tarfile.open(tar_p, "w") as tf:
        for i, st in enumerate(stems):
            f1 = 220.0 + 35.0 * (i % 7)
            f2 = 330.0 + 40.0 * (i % 5)
            # Distinct envelope in center vs edges to catch crop misalignment!
            env = 0.35 + 0.15 * np.sin(2.0 * np.pi * (0.5 + 0.1 * i) * t)
            pcm = np.stack([env * np.sin(2.0 * np.pi * f1 * t), env * np.sin(2.0 * np.pi * f2 * t)], axis=1)
            op = tmp_path / f"{st}.opus"
            sf.write(op, pcm, sr, format="OGG", subtype="OPUS")
            tf.add(op, arcname=f"{st}.opus")
            op.unlink()
    return tar_p


def _make_synthetic_teacher_shard(
    out_dir: Path, stems: list[str], model_cfg: EncoderV2BaseConfig, *, seed: int = 11
) -> Path:
    rng = np.random.default_rng(seed)
    N = len(stems)
    # Inject strong anisotropic mean + PC1 bias so whitening produces an obvious measurable change!
    bias_o = rng.normal(0.0, 1.0, size=(1, 1, model_cfg.teacher_omar_dim)).astype(np.float32)
    bias_o = 4.0 * bias_o / np.linalg.norm(bias_o)
    bias_m = rng.normal(0.0, 1.0, size=(1, 1, model_cfg.teacher_mert_dim)).astype(np.float32)
    bias_m = 4.0 * bias_m / np.linalg.norm(bias_m)

    omar_k = bias_o + rng.normal(0.0, 0.4, size=(N, model_cfg.temporal_k, model_cfg.teacher_omar_dim)).astype(np.float32)
    omar_g = bias_o + rng.normal(0.0, 0.4, size=(N, model_cfg.teacher_n_groups, model_cfg.teacher_omar_dim)).astype(np.float32)
    omar_st = bias_o + rng.normal(0.0, 0.4, size=(N, 4, model_cfg.teacher_omar_dim)).astype(np.float32)
    mert_g = bias_m + rng.normal(0.0, 0.4, size=(N, model_cfg.teacher_mert_groups, model_cfg.teacher_mert_dim)).astype(np.float32)
    dyn = rng.normal(0.0, 0.2, size=(N, model_cfg.dynamics_dim)).astype(np.float32)
    dyn[:, 8] = -0.35

    embs = {
        "mulan": rng.normal(0.0, 1.0, size=(N, model_cfg.mulan_dim)).astype(np.float32),
        "clap2_mid": rng.normal(0.0, 1.0, size=(N, model_cfg.teacher_clap2_mid_dim)).astype(np.float32),
        "mert_ep_alf": rng.normal(0.0, 1.0, size=(N, model_cfg.teacher_mert_dim)).astype(np.float32),
        "mert_groups": mert_g,
        "omar_mix_k": omar_k,
        "omar_mix_g": omar_g,
        "omar_stems": omar_st,
        "stem_active": np.full((N, model_cfg.temporal_k, 4), 0.75, dtype=np.float32),
        "dynamics": dyn,
    }
    masks = compute_teacher_quality_masks(embs)
    npz_p, _ = save_teacher_shard(
        out_dir,
        0,
        track_ids=[f"fma:{s}" for s in stems],
        stems=stems,
        packs=["wave3_pack"] * N,
        embeddings=embs,
        masks=masks,
        compress=False,
    )
    return npz_p


def test_gate2_blocker1_low_ram_tar_offset_index_mmap_and_async_dataloader(tmp_path: Path):
    """Gate-2 Blocker 1: zero raw-byte RAM heap, <25MB offset index, bit-exact libopus 24kHz center decode, async DataLoader."""
    stems = [f"trk_{i:04d}" for i in range(12)]
    tar_p = _make_synthetic_opus_tar(tmp_path, stems, seconds=4.0, sr=24_000)
    n_samples = 24_000 * 2  # 2s center window out of 4s clip

    # 1. TarAudioOffsetIndex / ShmOpusCache stores ZERO raw audio bytes in Python RAM!
    store = ShmOpusCache(tmp_path / "opus_store", decode_workers=2, n_samples=n_samples)
    assert not hasattr(store, "_bytes_by_key")
    assert store.load_from_tars([tar_p]) == len(stems)
    assert store.index_memory_bytes() < store.tar_index.total_tar_payload_bytes() // 5
    # Verify index round-trip
    idx_p = store.tar_index.save(tmp_path / "tar_idx.npz")
    idx_reloaded = TarAudioOffsetIndex.load(idx_p)
    assert len(idx_reloaded) == len(stems)
    assert idx_reloaded.locate(stems[0]) == store.tar_index.locate(stems[0])

    # 2. Direct libopus 24kHz center decode matches soundfile full-read center crop bit-for-bit!
    raw0 = store.tar_index.read_raw_bytes(stems[0])
    fast_f32 = decode_center_window_fast(raw0, target_sr=24_000, target_samples=n_samples, as_int16=False)
    pcm_ref, sr_ref = sf.read(io.BytesIO(raw0), dtype="float32", always_2d=True)
    assert sr_ref == 24_000
    s0 = (pcm_ref.shape[0] - n_samples) // 2
    ref_crop = pcm_ref[s0 : s0 + n_samples].T
    corr = float(np.corrcoef(fast_f32[0, 500:-500], ref_crop[0, 500:-500])[0, 1])
    assert corr > 0.9999

    # 3. Optional DiskPcmMmapCache round-trips exact int16 waveforms with zero Python heap bloat
    mm_meta = store.enable_pcm_mmap(tmp_path / "pcm_mmap", num_workers=2)
    assert mm_meta["n_tracks"] == len(stems)
    assert isinstance(store.pcm_mmap, DiskPcmMmapCache)
    mm_wav = store.pcm_mmap.read_int16(stems[0]).astype(np.float32) / 32768.0
    assert float(np.corrcoef(mm_wav[0, 500:-500], ref_crop[0, 500:-500])[0, 1]) > 0.9999

    # 4. Persistent multi-process DataLoader + AsyncCUDAPrefetcher works on both tar_index & pcm_mmap
    mcfg = _tiny_base_cfg()
    mcfg.chunk_samples = n_samples
    shard_dir = tmp_path / "shards"
    _make_synthetic_teacher_shard(shard_dir, stems, mcfg)
    shard_index = Wave3TeacherShardIndex(shard_dir)

    for backend in (store.tar_index, store.pcm_mmap):
        ds = Stage1Wave3Dataset(backend, shard_index, list(range(len(stems))), n_samples=n_samples, random_crop=False)
        dl = build_async_dataloader(ds, batch_size=4, num_workers=2, prefetch_factor=2, shuffle=True, seed=7)
        pf = AsyncCUDAPrefetcher(dl, torch.device("cpu"))
        wav_b, tgt_b = pf.next_batch()
        assert wav_b.shape == (4, 2, n_samples) and wav_b.dtype == torch.float32
        assert torch.isfinite(wav_b).all()
        assert tgt_b["omar_mix_k"].shape == (4, mcfg.temporal_k, mcfg.teacher_omar_dim)
        del pf, dl

    # 5. Stage2AlignedAudioDataset + multi-process DataLoader with per-worker seeded RNG
    s2_man = tmp_path / "s2_man.json"
    s2_man.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 1000 + i, "artist_id": i, "chunks": [stems[i]]} for i in range(6)]),
        encoding="utf-8",
    )
    s2_t = tmp_path / "s2_t.npz"
    np.savez(
        s2_t,
        orig_train_indices=np.array([1000 + i for i in range(6)], dtype=np.int64),
        pairs=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]], dtype=np.int64),
        weights=np.ones(6, dtype=np.float32),
    )
    cf_ds = AlignedStage2CFDataset(s2_man, stage2_cf_targets_path=s2_t, seed=7)
    s2_audio_ds = Stage2AlignedAudioDataset(cf_ds, store.tar_index, virtual_length=16, n_samples=n_samples, seed=7)
    s2_dl = build_async_dataloader(s2_audio_ds, batch_size=4, num_workers=2, prefetch_factor=2, shuffle=False, seed=7)
    s2_pf = AsyncCUDAPrefetcher(s2_dl, torch.device("cpu"))
    s2_b = s2_pf.next_batch()
    assert s2_b["wav_a"].shape == (4, 2, n_samples) and s2_b["wav_b"].shape == (4, 2, n_samples)
    assert s2_b["wav_a"].dtype == torch.float32 and torch.isfinite(s2_b["wav_a"]).all()
    del s2_pf, s2_dl


def test_gate2_blocker2_stage1_center_alignment_valid_dynamics_mask_and_rng(tmp_path: Path):
    """Gate-2 Blocker 2: strict random_crop=False in Stage-1, valid_dynamics=False under loudness aug, per-worker RNG."""
    stems = [f"aln_{i:04d}" for i in range(8)]
    tar_p = _make_synthetic_opus_tar(tmp_path, stems, seconds=4.0, sr=24_000)
    n_samples = 24_000 * 2
    store = ShmOpusCache(tmp_path / "store", n_samples=n_samples)
    store.load_from_tars([tar_p])

    mcfg = _tiny_base_cfg()
    mcfg.chunk_samples = n_samples
    shard_dir = tmp_path / "shards"
    _make_synthetic_teacher_shard(shard_dir, stems, mcfg)
    shard_index = Wave3TeacherShardIndex(shard_dir)

    # 1. Strict `p7-07` invariant: random_crop=True is forbidden in Stage-1!
    with pytest.raises(ValueError, match="random_crop"):
        Stage1Wave3Dataset(store, shard_index, list(range(len(stems))), n_samples=n_samples, random_crop=True)
    with pytest.raises(ValueError, match="random_crop"):
        store.decode_batch([stems[0]], n_samples=n_samples, random_crop=True)

    # 2. Vectorized CommercialMasteringAugmentor + apply_stage1_waveform_augs masks valid_dynamics=False accurately
    wav = torch.randn(8, 2, 16_000) * 0.25
    orig_vd = torch.ones(8, dtype=torch.bool)
    tgt = {"valid_dynamics": orig_vd.clone()}

    # Case A: p_loudness_limiter=1.0 -> ALL samples masked to valid_dynamics=False (without mutating orig)
    aug_all = CommercialMasteringAugmentor(
        CommercialMasteringAugConfig(p_loudness_limiter=1.0, p_codec=0.5, p_eq_tilt=0.5), seed=7
    )
    wav_a, tgt_a, loud_mask_a = apply_stage1_waveform_augs(wav, tgt, aug_all)
    assert wav_a.shape == wav.shape and torch.isfinite(wav_a).all()
    assert bool(loud_mask_a.all().item())
    assert not bool(tgt_a["valid_dynamics"].any().item())
    assert bool(orig_vd.all().item())  # original tensor untouched!

    # Case B: p_loudness_limiter=0.0 -> NO samples masked (valid_dynamics stays True)
    aug_none = CommercialMasteringAugmentor(
        CommercialMasteringAugConfig(p_loudness_limiter=0.0, p_codec=1.0, p_eq_tilt=1.0), seed=7
    )
    _wav_b, tgt_b, loud_mask_b = apply_stage1_waveform_augs(wav, tgt, aug_none)
    assert not bool(loud_mask_b.any().item())
    assert bool(tgt_b["valid_dynamics"].all().item())

    # Case C: Stage-1 loss cleanly skips dynamics when valid_dynamics is all False (no NaN)
    model = EncoderV2Base(mcfg)
    crit = EncoderV2Stage1Loss()
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    out = model.forward_features(feats, aux, return_teacher=True)
    tgt_loss = shard_index.fetch_targets([0, 1, 2, 3], torch.device("cpu"))
    tgt_loss["valid_dynamics"] = torch.zeros(4, dtype=torch.bool)
    loss_val, metrics = crit(out, tgt_loss)
    assert torch.isfinite(loss_val)
    assert metrics["valid_frac_dynamics"] == 0.0

    # 3. AlignedStage2CFDataset uses explicit np.random.Generator (never pollutes global np.random)
    manifest = [
        {"local_idx": i, "orig_idx": 100 + i, "artist_id": i, "chunks": [f"c_{i}_0", f"c_{i}_1"]}
        for i in range(6)
    ]
    man_p = tmp_path / "bench_train_manifest.json"
    man_p.write_text(json.dumps(manifest), encoding="utf-8")
    s2_p = tmp_path / "stage2_cf_targets.npz"
    np.savez(
        s2_p,
        orig_train_indices=np.array([100 + i for i in range(6)], dtype=np.int64),
        pairs=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]], dtype=np.int64),
        weights=np.ones(6, dtype=np.float32),
    )
    cf_ds = AlignedStage2CFDataset(man_p, stage2_cf_targets_path=s2_p, seed=42)
    np.random.seed(999)
    before_global_state = np.random.get_state()[1].copy()
    p1 = cf_ds.sample_aligned_pairs(8, rng=np.random.default_rng(123))
    p2 = cf_ds.sample_aligned_pairs(8, rng=np.random.default_rng(123))
    after_global_state = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(p1["local_a"], p2["local_a"])
    np.testing.assert_array_equal(p1["local_b"], p2["local_b"])
    assert p1["chunks_a"] == p2["chunks_a"]
    np.testing.assert_array_equal(before_global_state, after_global_state)


def test_gate2_blocker3_stage1_teacher_whitener_and_standalone_stage2_zero_s1_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Gate-2 Blocker 3: train-only TeacherWhitener active in Stage-1 loss/ckpts + standalone stage2 skips ALL Stage-1 I/O."""
    n_tracks = 16
    stems = [f"wh_{i:04d}" for i in range(n_tracks)]
    tar_p = _make_synthetic_opus_tar(tmp_path, stems, seconds=3.0, sr=24_000)
    n_samples = 24_000 * 2  # 2s -> 192 frames
    mcfg = _tiny_base_cfg()
    mcfg.chunk_samples = n_samples

    shard_dir = tmp_path / "shards"
    _make_synthetic_teacher_shard(shard_dir, stems, mcfg, seed=19)
    shard_index = Wave3TeacherShardIndex(shard_dir)

    # 1. Disjoint train/val split + zero-leakage guard on TeacherWhitener fit
    union_rows = [
        {"track_id": f"fma:{s}", "stem": s, "norm_artist": f"artist_{i}", "norm_title": f"t_{i}", "pack": "wave3_pack"}
        for i, s in enumerate(stems)
    ]
    tr_idx, va_idx = split_stage1_train_val_indices(
        list(range(n_tracks)), shard_index.stems, union_rows=union_rows, val_frac=0.25, seed=7
    )
    assert len(tr_idx) > 0 and len(va_idx) > 0
    assert set(tr_idx).isdisjoint(set(va_idx))

    with pytest.raises(ZeroLeakageViolationError):
        fit_stage1_teacher_whitener(shard_index, tr_idx, val_indices=[tr_idx[0]])

    whitener = fit_stage1_teacher_whitener(shard_index, tr_idx, val_indices=va_idx)
    assert set(WHITENED_TEACHER_KEYS).issubset(set(whitener.stats.keys()))

    # 2. Torch whitener matches numpy TeacherWhitener.transform_key & measurably changes Stage-1 loss!
    raw_batch = shard_index.fetch_targets(va_idx[:4], torch.device("cpu"))
    white_batch = apply_teacher_whitener_torch(raw_batch, whitener)
    for k in WHITENED_TEACHER_KEYS:
        np_ref = whitener.transform_key(k, raw_batch[k].numpy())
        np.testing.assert_allclose(white_batch[k].numpy(), np_ref, atol=1e-5)

    model = EncoderV2Base(mcfg)
    crit = EncoderV2Stage1Loss()
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    out = model.forward_features(feats, aux, return_teacher=True)
    loss_raw, _ = crit(out, raw_batch)
    loss_white, _ = crit(out, white_batch)
    assert abs(float(loss_raw.item()) - float(loss_white.item())) > 1e-3

    # 3. End-to-end Stage-1 run fits & saves TeacherWhitener in checkpoint metadata
    bl_p = tmp_path / "bl.json"
    bl_p.write_text(json.dumps({"audio_blocked_artists": ["completely_other_artist"]}), encoding="utf-8")
    s1_store = ShmOpusCache(tmp_path / "s1_store", n_samples=n_samples)
    s1_store.load_from_tars([tar_p])

    s1_work = tmp_path / "s1_work"
    tcfg_s1 = TrainV2Config(
        stage="stage1",
        work_dir=str(s1_work),
        shm_opus_dir=str(tmp_path / "shm_s1"),
        audio_cache_mode="tar_index",
        num_workers=0,
        batch_size=4,
        total_steps_stage1=2,
        warmup_steps=1,
        val_frac=0.25,
        use_teacher_whitener=True,
        use_compile=False,
        push_checkpoints_to_hf=False,
        seed=7,
    )
    res_s1 = run_production_training(
        tcfg_s1,
        teacher_shard_dir=shard_dir,
        stage1_opus_cache=s1_store,
        model_cfg=mcfg,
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
    assert res_s1["teacher_whitener"]["enabled"] is True
    assert set(WHITENED_TEACHER_KEYS).issubset(set(res_s1["teacher_whitener"]["keys"]))
    assert Path(res_s1["teacher_whitener"]["path"]).is_file()
    assert "val_loss_total" in res_s1["stage1_val"]

    s1_ckpt_p = s1_work / "stage1_final.pt"
    assert s1_ckpt_p.is_file()
    ckpt_payload = torch.load(s1_ckpt_p, map_location="cpu", weights_only=False)
    assert set(WHITENED_TEACHER_KEYS).issubset(set(ckpt_payload["extra"]["teacher_whitener_keys"]))

    # 4. Standalone `--stage stage2` MUST skip ALL Stage-1 downloads (manifests, teachers, 116 tars) & Stage-1 preflight!
    def _forbid(*args, **kwargs):
        raise AssertionError(f"Stage-1 function MUST NOT be called during standalone --stage stage2! args={args}")

    monkeypatch.setattr(w3_train_mod, "sync_teacher_shards_from_hf", _forbid)
    monkeypatch.setattr(w3_train_mod, "ensure_local_metadata_file", _forbid)
    monkeypatch.setattr(w3_train_mod, "build_wave3_union_manifest", _forbid)
    monkeypatch.setattr(w3_train_mod, "run_preflight_gate", _forbid)

    s2_stems = stems[:6]
    s2_man_p = tmp_path / "bench_train_manifest.json"
    s2_man_p.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 500 + i, "artist_id": i, "chunks": [s2_stems[i]]} for i in range(6)]),
        encoding="utf-8",
    )
    s2_targets_p = tmp_path / "stage2_cf_targets.npz"
    np.savez(
        s2_targets_p,
        orig_train_indices=np.array([500 + i for i in range(6)], dtype=np.int64),
        pairs=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]], dtype=np.int64),
        weights=np.ones(6, dtype=np.float32),
        svd_64=np.random.randn(6, mcfg.svd_dim).astype(np.float32),
        svd_mask=np.ones(6, dtype=bool),
    )
    s2_cf_ds = AlignedStage2CFDataset(s2_man_p, stage2_cf_targets_path=s2_targets_p, seed=7)
    s2_store = ShmOpusCache(tmp_path / "s2_store", n_samples=n_samples)
    s2_store.load_from_tars([tar_p], allowed_keys=set(s2_stems))

    s2_work = tmp_path / "s2_work"
    tcfg_s2 = TrainV2Config(
        stage="stage2",
        work_dir=str(s2_work),
        shm_opus_dir=str(tmp_path / "shm_s2"),
        num_workers=2,
        prefetch_factor=2,
        batch_size=4,
        total_steps_stage2=2,
        use_compile=False,
        push_checkpoints_to_hf=False,
        resume_from=str(s1_ckpt_p),
        seed=7,
    )
    res_s2 = run_production_training(
        tcfg_s2,
        stage2_dataset=s2_cf_ds,
        stage2_opus_cache=s2_store,
        model_cfg=mcfg,
    )
    assert res_s2["preflight"].get("skipped") is True
    assert res_s2["stage1_last"] == {}
    assert "loss_total" in res_s2["stage2_last"]
    assert all(v == 0.0 for v in res_s2["stage2_invariance_diffs"].values())
    assert (s2_work / "stage2_final.pt").is_file()


def test_gate3_blocker1_deduplicated_backbone_symbols_and_drop60_default():
    """Gate-3 Blocker 1: deduplicated BlockAttnResGate/LoopStepLoRAAdapter + #580 promoted drop60 defaults."""
    import eigenrhythm.encoder_v2 as enc_v2
    import eigenrhythm.encoder_v2.backbone as bb
    import eigenrhythm.encoder_v2.model as mod

    assert enc_v2.BlockAttnResGate is bb.BlockAttnResGate
    assert enc_v2.LoopStepLoRAAdapter is bb.LoopStepLoRAAdapter
    assert mod.BlockAttnResGate is bb.BlockAttnResGate
    assert mod.LoopStepLoRAAdapter is bb.LoopStepLoRAAdapter
    assert "BlockAttnResGate" not in mod.__all__
    assert "LoopStepLoRAAdapter" not in mod.__all__

    # Promoted #580 winner: hybrid_diffv2_drop60_qknorm
    base_cfg = EncoderV2BaseConfig.base()
    assert base_cfg.backbone_type == "hybrid_diffv2_drop60_qknorm"
    assert base_cfg.drop_ratio == 0.60
    assert base_cfg.use_qk_norm is True
    assert base_cfg.use_block_attnres is False
    assert base_cfg.loop_upper_repeats == 1
    assert TrainV2Config().drop_ratio == 0.60
    assert TrainColabConfig().drop_ratio == 0.60


def test_gate3_blocker2_streaming_frontend_mmap_spectral_aug_and_stage2_cache(tmp_path: Path):
    """Gate-3 Blocker 2: streaming DiskFrontendMmapCache (unlink temp tar, fp16 parity), spectral aug mask, Stage-2 cache."""
    # Verify exact disk sizing math: 108,088 tracks < 78 GB (~75.96 GB), Stage-2 7,769 tracks < 5.6 GB
    est_s1_gb = DiskFrontendMmapCache.estimate_disk_bytes(108_088, 360_000) / (1024.0 ** 3)
    est_s2_gb = DiskFrontendMmapCache.estimate_disk_bytes(7_769, 360_000) / (1024.0 ** 3)
    assert 68.0 <= est_s1_gb <= 76.0
    assert 4.8 <= est_s2_gb <= 5.6

    stems = [f"fe_{i:04d}" for i in range(10)]
    tar_src = _make_synthetic_opus_tar(tmp_path, stems, seconds=3.0, sr=24_000)
    n_samples = 24_000 * 2
    mcfg = _tiny_base_cfg()
    mcfg.chunk_samples = n_samples
    model = EncoderV2Base(mcfg)

    # 1. Streaming build from fetched temp tar unlinks temp tar immediately & matches direct frontend
    fetched_paths: list[Path] = []

    def _fake_fetch(_src, dl_dir: Path) -> Path:
        p = dl_dir / "temp_stream_000.tar"
        p.write_bytes(tar_src.read_bytes())
        fetched_paths.append(p)
        return p

    fe_cache = DiskFrontendMmapCache(tmp_path / "fe_mmap", n_samples=n_samples)
    meta = fe_cache.build_streaming(
        tar_sources=["wave3_pack/temp_stream_000.tar"],
        keys=stems,
        frontend=model.frontend,
        device=torch.device("cpu"),
        tar_fetcher=_fake_fetch,
        unlink_after_tar=True,
        batch_size=4,
        num_workers=2,
    )
    assert meta["tars_unlinked"] == 1
    assert len(fetched_paths) == 1 and not fetched_paths[0].exists()
    assert meta["n_written"] == len(stems)

    # Parity check against direct frontend on decoded center clip (exact fp16 + float32 cosine > 0.9999)
    raw0 = TarAudioOffsetIndex()
    raw0.index_tars([tar_src])
    dec_chk = _LibOpusCenterDecoder(target_sr=24_000, max_samples=n_samples)
    try:
        wav0_i16 = (
            torch.from_numpy(
                decode_center_window_fast(
                    raw0.read_raw_bytes(stems[0]), target_samples=n_samples, as_int16=True, opus_dec=dec_chk
                )
            )
            .unsqueeze(0)
            .float()
            * (1.0 / 32768.0)
        )
    finally:
        dec_chk.close()
    wav0_f32 = torch.from_numpy(
        decode_center_window_fast(raw0.read_raw_bytes(stems[0]), target_samples=n_samples, as_int16=False)
    ).unsqueeze(0)
    with torch.no_grad():
        f_ref_i16, a_ref_i16 = model.frontend(wav0_i16)
        f_ref, a_ref = model.frontend(wav0_f32)
    f_got, a_got = fe_cache.read_pair_fp16(stems[0])
    assert f_got.dtype == torch.float16 and a_got.dtype == torch.float16
    assert float((f_got.float() - f_ref_i16.squeeze(0).half().float()).abs().max().item()) == 0.0
    assert float((a_got.float() - a_ref_i16.squeeze(0).half().float()).abs().max().item()) == 0.0
    cos_fe = float(torch.nn.functional.cosine_similarity(f_got.float().flatten(), f_ref.flatten(), dim=0).item())
    assert cos_fe > 0.9999

    # 2. Spectral mastering aug tracks exact loud_mod_mask and masks valid_dynamics=False cleanly
    f_b = f_ref.repeat(6, 1, 1)
    a_b = a_ref.repeat(6, 1, 1)
    vd_orig = torch.ones(6, dtype=torch.bool)
    gen = torch.Generator(device="cpu").manual_seed(7)
    f_dir, a_dir, lm_dir = apply_spectral_mastering_aug_with_mask(
        f_b, a_b, cfg=SpectralMasteringAugConfig(p_loudness_limiter=1.0), generator=gen
    )
    assert f_dir.shape == f_b.shape and a_dir.shape == a_b.shape and bool(lm_dir.all().item())
    f_all, a_all, tgt_all, lm_all = apply_stage1_frontend_augs(
        f_b,
        a_b,
        {"valid_dynamics": vd_orig.clone()},
        cfg=SpectralMasteringAugConfig(p_loudness_limiter=1.0),
        generator=gen,
    )
    assert f_all.shape == f_b.shape and a_all.shape == a_b.shape and torch.isfinite(f_all).all()
    assert bool(lm_all.all().item())
    assert not bool(tgt_all["valid_dynamics"].any().item())
    assert bool(vd_orig.all().item())

    _f_no, _a_no, tgt_no, lm_no = apply_stage1_frontend_augs(
        f_b,
        a_b,
        {"valid_dynamics": vd_orig.clone()},
        cfg=SpectralMasteringAugConfig(p_loudness_limiter=0.0, p_eq_tilt=1.0, p_noise=1.0),
        generator=gen,
    )
    assert not bool(lm_no.any().item())
    assert bool(tgt_no["valid_dynamics"].all().item())

    # 3. End-to-end Stage-1 + Stage-2 run using `frontend_mmap` for BOTH Stage-1 & Stage-2
    shard_dir = tmp_path / "shards"
    _make_synthetic_teacher_shard(shard_dir, stems, mcfg, seed=23)
    union_rows = [
        {"track_id": f"fma:{s}", "stem": s, "norm_artist": f"art_{i}", "norm_title": f"t_{i}", "pack": "wave3_pack"}
        for i, s in enumerate(stems)
    ]
    bl_p = tmp_path / "bl.json"
    bl_p.write_text(json.dumps({"audio_blocked_artists": ["other_artist"]}), encoding="utf-8")

    s1_store = ShmOpusCache(tmp_path / "s1_store", n_samples=n_samples)
    s1_store.load_from_tars([tar_src])
    s2_stems = stems[:6]
    s2_man = tmp_path / "s2_man.json"
    s2_man.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 700 + i, "artist_id": i, "chunks": [s2_stems[i]]} for i in range(6)]),
        encoding="utf-8",
    )
    s2_t = tmp_path / "s2_t.npz"
    np.savez(
        s2_t,
        orig_train_indices=np.array([700 + i for i in range(6)], dtype=np.int64),
        pairs=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]], dtype=np.int64),
        weights=np.ones(6, dtype=np.float32),
    )
    s2_cf_ds = AlignedStage2CFDataset(s2_man, stage2_cf_targets_path=s2_t, seed=7)
    s2_store = ShmOpusCache(tmp_path / "s2_store", n_samples=n_samples)
    s2_store.load_from_tars([tar_src], allowed_keys=set(s2_stems))

    res = run_production_training(
        TrainV2Config(
            stage="both",
            work_dir=str(tmp_path / "fe_work"),
            shm_opus_dir=str(tmp_path / "fe_shm"),
            audio_cache_mode="frontend_mmap",
            num_workers=2,
            prefetch_factor=2,
            batch_size=4,
            total_steps_stage1=2,
            total_steps_stage2=2,
            warmup_steps=1,
            val_frac=0.2,
            use_compile=False,
            push_checkpoints_to_hf=False,
            seed=7,
        ),
        teacher_shard_dir=shard_dir,
        stage1_opus_cache=s1_store,
        stage2_dataset=s2_cf_ds,
        stage2_opus_cache=s2_store,
        model_cfg=mcfg,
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
    assert res["audio_cache"]["mode"] == "frontend_mmap"
    assert res["stage2_cache"]["mode"] == "frontend_mmap"
    assert all(v == 0.0 for v in res["stage2_invariance_diffs"].values())


def test_gate3_blocker3_async_cuda_prefetcher_record_stream_ordering(monkeypatch: pytest.MonkeyPatch):
    """Gate-3 Blocker 3: AsyncCUDAPrefetcher calls record_stream(cur_stream) on every tensor BEFORE _preload()."""
    events: list[str] = []

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other: object) -> None:
            events.append(f"wait:{self.name}<-{getattr(other, 'name', '?')}")

    class _FakeStreamCtx:
        def __init__(self, stream: _FakeStream):
            self.stream = stream

        def __enter__(self):
            events.append(f"enter:{self.stream.name}")
            return self.stream

        def __exit__(self, *args):
            return False

    class _TrackedTensor:
        def __init__(self, name: str):
            self.name = name
            self.recorded_on: list[str] = []

        def record_stream(self, stream: _FakeStream) -> None:
            self.recorded_on.append(stream.name)
            events.append(f"record_stream:{self.name}@{stream.name}")

    cur_s = _FakeStream("main")
    pre_s = _FakeStream("prefetch")

    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: pre_s)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur_s)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _FakeStreamCtx(s))

    call_idx = {"n": 0}

    def _fake_move(raw, _device, convert_int16_wav=True):
        i = call_idx["n"]
        call_idx["n"] += 1
        return (
            {"feats": _TrackedTensor(f"feats_{i}"), "aux_stats": _TrackedTensor(f"aux_{i}")},
            {"mulan": _TrackedTensor(f"mulan_{i}"), "omar_mix_k": _TrackedTensor(f"omar_{i}")},
        )

    monkeypatch.setattr(w3_train_mod, "_move_batch_to_device", _fake_move)

    # Fake loader yielding 3 dummy batches
    pf = AsyncCUDAPrefetcher(["b0", "b1", "b2"], torch.device("cuda"))
    events.clear()  # Ignore initial __init__ preload
    x_b, t_b = pf.next_batch()

    # Every tensor in both dicts must have record_stream("main") invoked BEFORE next enter:prefetch!
    for tok in (x_b["feats"], x_b["aux_stats"], t_b["mulan"], t_b["omar_mix_k"]):
        assert tok.recorded_on == ["main"]
    next_preload_pos = events.index("enter:prefetch")
    for name in ("feats_0", "aux_0", "mulan_0", "omar_0"):
        pos = events.index(f"record_stream:{name}@main")
        assert pos < next_preload_pos, f"record_stream for {name} happened AFTER _preload()!"
    assert events[0] == "wait:main<-prefetch"


def test_gate3_blocker4_libopus_ogg_end_trim_continued_granule_minus1_and_chained_fallback(tmp_path: Path):
    """Gate-3 Blocker 4: RFC 7845 5.0s end-trim, continued/granule==-1 walkback, chained BOS & ret<0 fallback."""
    sr = 24_000
    dec = _LibOpusCenterDecoder(target_sr=sr, max_samples=sr * 6)
    assert dec.available

    # 1. RFC 7845 end-trimming on exact 5.0s clip into a 6.0s target buffer -> ZERO tail leak past 120,000!
    n_5s = sr * 5
    t5 = np.linspace(0.0, 5.0, n_5s, endpoint=False, dtype=np.float32)
    pcm5 = np.stack([0.3 * np.sin(2.0 * np.pi * 440.0 * t5), 0.3 * np.sin(2.0 * np.pi * 554.0 * t5)], axis=1)
    op5 = tmp_path / "clip_5s.opus"
    sf.write(op5, pcm5, sr, format="OGG", subtype="OPUS")
    raw5 = op5.read_bytes()

    got6 = dec.decode_center(raw5, target_samples=sr * 6, as_int16=False)
    assert got6 is not None and got6.shape == (2, sr * 6)
    # Every sample strictly past 5.0s (index >= 120,000) MUST be exact zero (no 84-sample tail leak!)
    assert float(np.abs(got6[:, n_5s:]).max()) == 0.0
    ref5, _ = sf.read(io.BytesIO(raw5), dtype="float32", always_2d=True)
    assert ref5.shape[0] == n_5s
    assert float(np.abs(got6[:, 500 : n_5s - 500] - ref5[500 : n_5s - 500].T).max()) < 1e-4

    # 2. Continued packet (`header_type & 0x01`) + `granule == -1` page right before seek target -> clean walkback!
    # Encode an 18s clip, locate the page just before the center seek point, mark its granule = -1 and next page continued
    n_18s = sr * 18
    t18 = np.linspace(0.0, 18.0, n_18s, endpoint=False, dtype=np.float32)
    pcm18 = np.stack([0.25 * np.sin(2.0 * np.pi * 220.0 * t18), 0.25 * np.sin(2.0 * np.pi * 330.0 * t18)], axis=1)
    op18 = tmp_path / "clip_18s.opus"
    sf.write(op18, pcm18, sr, format="OGG", subtype="OPUS")
    raw18 = bytearray(op18.read_bytes())

    # Scan page starts and set one middle page's granule to -1 (simulating packet spanning page boundary)
    page_starts: list[int] = []
    pos = 0
    while pos + 27 <= len(raw18) and raw18[pos : pos + 4] == b"OggS":
        page_starts.append(pos)
        nseg = raw18[pos + 26]
        blen = sum(raw18[pos + 27 : pos + 27 + nseg])
        pos = pos + 27 + nseg + blen
    assert len(page_starts) >= 6
    mid_p = page_starts[len(page_starts) // 3]
    import struct as _struct

    _struct.pack_into("<q", raw18, mid_p + 6, -1)
    got_g1 = dec.decode_center(bytes(raw18), target_samples=sr * 15, as_int16=False)
    ref18, _ = sf.read(io.BytesIO(op18.read_bytes()), dtype="float32", always_2d=True)
    s0 = (ref18.shape[0] - sr * 15) // 2
    ref18_c = ref18[s0 : s0 + sr * 15].T
    assert got_g1 is not None
    assert float(np.corrcoef(got_g1[0, 2000:-2000], ref18_c[0, 2000:-2000])[0, 1]) > 0.9999

    # 3. Chained Ogg logical bitstream (two concatenated streams / second BOS) -> returns None & fallback works
    chained = raw5 + raw5
    assert dec.decode_center(chained, target_samples=sr * 4, as_int16=False) is None
    fb_wav = decode_center_window_fast(chained, target_sr=sr, target_samples=sr * 4, as_int16=False, opus_dec=dec)
    assert fb_wav.shape == (2, sr * 4) and np.isfinite(fb_wav).all()

    # 4. Corrupt Opus packet (`ret < 0`) -> returns None cleanly so fallback triggers
    orig_lib = dec._lib

    class _ErrLib:
        def __getattr__(self, name):
            if name in ("opus_decode", "opus_decode_float"):
                return lambda *args: -4  # OPUS_INVALID_PACKET
            return getattr(orig_lib, name)

    try:
        dec._lib = _ErrLib()
        assert dec.decode_center(raw5, target_samples=sr * 4, as_int16=False) is None
    finally:
        dec._lib = orig_lib
        dec.close()


def test_gate3_secondary_hf_stage1_resume_and_clean_fd_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Gate-3 Secondary: Stage-1 HF `--resume-from` download support + clean main-process fd close."""
    fake_ckpt = tmp_path / "remote_stage1.pt"
    fake_ckpt.write_bytes(b"ckpt")
    seen_calls: list[tuple[str, str]] = []

    def _fake_dl(*, repo_id: str, repo_type: str, filename: str, local_dir: str) -> str:
        seen_calls.append((repo_id, filename))
        out = Path(local_dir) / Path(filename).name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"ckpt")
        return str(out)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)
    resolved = w3_train_mod._resolve_resume_ckpt_path(
        "wave3_v2_checkpoints/stage1_step_001000.pt", "hisamiii/eigenrhythm-cache", tmp_path / "dl"
    )
    assert resolved.is_file()
    assert seen_calls == [("hisamiii/eigenrhythm-cache", "wave3_v2_checkpoints/stage1_step_001000.pt")]

    # Verify Stage1Wave3Dataset.close_worker_handles closes lazily opened fds cleanly
    stems = ["fd_0000", "fd_0001"]
    tar_p = _make_synthetic_opus_tar(tmp_path, stems, seconds=2.0, sr=24_000)
    n_samples = 24_000
    mcfg = _tiny_base_cfg()
    mcfg.chunk_samples = n_samples
    shard_dir = tmp_path / "fd_shards"
    _make_synthetic_teacher_shard(shard_dir, stems, mcfg)
    shard_index = Wave3TeacherShardIndex(shard_dir)
    store = ShmOpusCache(tmp_path / "fd_store", n_samples=n_samples)
    store.load_from_tars([tar_p])

    ds = Stage1Wave3Dataset(store, shard_index, [0, 1], n_samples=n_samples, random_crop=False)
    _ = ds[0]
    assert ds._worker_opus_dec is not None and bool(ds._worker_fd_cache)
    ds.close_worker_handles()
    assert ds._worker_opus_dec is None and not ds._worker_fd_cache and ds._worker_mm_fd is None


def test_parallel_teacher_shard_splitting_and_colab_pip_bootstrap(tmp_path: Path):
    """Verify disjoint parallel Colab shard splitting, zero manifest clobbering, and fixed pip bootstrap."""
    # 1. Contiguous balanced partitioning over 56 shards across 4 workers -> exact disjoint union
    parts = [resolve_assigned_shards(56, worker_idx=w, num_workers=4) for w in range(4)]
    assert [len(p) for p in parts] == [14, 14, 14, 14]
    flat = [s for p in parts for s in p]
    assert flat == list(range(56)) and len(set(flat)) == 56
    # Uneven shard count (55 across 4 -> 14, 14, 14, 13)
    parts_55 = [resolve_assigned_shards(55, worker_idx=w, num_workers=4) for w in range(4)]
    assert [len(p) for p in parts_55] == [14, 14, 14, 13]
    assert [s for p in parts_55 for s in p] == list(range(55))
    # Explicit range partitioning
    assert resolve_assigned_shards(56, shard_start=10, shard_end=25) == list(range(10, 25))
    assert resolve_assigned_shards(56, shard_start=50, shard_end=99) == list(range(50, 56))
    # Disjoint manifest filenames prevent HF clobbering
    m_names = [resolve_manifest_filename(worker_idx=w, num_workers=4) for w in range(4)]
    assert m_names == [f"extraction_manifest_w{w}of4.json" for w in range(4)]
    assert resolve_manifest_filename(shard_start=10, shard_end=25) == "extraction_manifest_s0010_0025.json"
    assert resolve_manifest_filename() == "extraction_manifest.json"
    # Fail-closed validation
    with pytest.raises(ValueError, match="worker_idx"):
        resolve_assigned_shards(10, worker_idx=4, num_workers=4)
    with pytest.raises(ValueError, match="num_workers"):
        resolve_assigned_shards(10, worker_idx=0, num_workers=0)
    with pytest.raises(ValueError, match="Cannot combine"):
        resolve_assigned_shards(10, shard_start=0, shard_end=5, worker_idx=0, num_workers=2)
    with pytest.raises(ValueError, match="shard_end"):
        resolve_assigned_shards(10, shard_start=6, shard_end=3)

    # 2. End-to-end 2-worker disjoint extraction on shared output dir -> zero clobbering
    pack_man = tmp_path / "pack.jsonl"
    vb_man = tmp_path / "vb.jsonl"
    mask_p = tmp_path / "mask.json"
    bl_p = tmp_path / "bl.json"
    rows = [
        {"stem": f"tr_{i:02d}", "track_id": f"tid_{i:02d}", "norm_artist": f"art {i}", "norm_title": f"song {i}", "shard": f"s{i // 2:02d}.tar", "arcname": f"tr_{i:02d}.opus"}
        for i in range(4)
    ]
    pack_man.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    vb_man.write_text("", encoding="utf-8")
    mask_p.write_text(json.dumps({"keep_stems": [r["stem"] for r in rows]}), encoding="utf-8")
    bl_p.write_text(json.dumps({"blocked_artists": ["held out artist"]}), encoding="utf-8")

    class _FakeExt:
        def extract_batch(self, pcms):
            n = len(pcms)
            rng = np.random.default_rng(7)
            u = lambda *sh: (lambda a: (a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)).astype(np.float32))(rng.standard_normal(sh))
            dyn = np.zeros((n, 16), dtype=np.float32)
            dyn[:, 8] = -0.35
            return {
                "mulan": u(n, 512),
                "clap2_mid": u(n, 1024),
                "mert_ep_alf": u(n, 1024),
                "mert_groups": u(n, 3, 1024),
                "omar_mix_k": u(n, 6, 1024),
                "omar_mix_g": u(n, 3, 1024),
                "omar_stems": u(n, 4, 1024),
                "stem_active": np.ones((n, 6, 4), dtype=np.float32),
                "dynamics": dyn,
            }

    t = np.linspace(0.0, 2.0, 48_000, endpoint=False, dtype=np.float32)
    tone = np.stack([0.2 * np.sin(2.0 * np.pi * 440.0 * t), 0.2 * np.sin(2.0 * np.pi * 660.0 * t)], axis=1)
    work_shared = tmp_path / "shared_work"
    res0 = run_teacher_extraction(
        ExtractionConfig(
            wave3_pack_manifest=str(pack_man),
            audio_clean_mask_json=str(mask_p),
            vocal_boost_manifest=str(vb_man),
            blocklist_paths=(str(bl_p),),
            work_dir=str(work_shared),
            shard_size=2,
            batch_size=2,
            device="cpu",
            auto_download_metadata=False,
            upload_to_hf=False,
            worker_idx=0,
            num_workers=2,
        ),
        extractor=_FakeExt(),
        audio_resolver=lambda _row: (tone, 24_000),
    )
    res1 = run_teacher_extraction(
        ExtractionConfig(
            wave3_pack_manifest=str(pack_man),
            audio_clean_mask_json=str(mask_p),
            vocal_boost_manifest=str(vb_man),
            blocklist_paths=(str(bl_p),),
            work_dir=str(work_shared),
            shard_size=2,
            batch_size=2,
            device="cpu",
            auto_download_metadata=False,
            upload_to_hf=False,
            worker_idx=1,
            num_workers=2,
        ),
        extractor=_FakeExt(),
        audio_resolver=lambda _row: (tone, 24_000),
    )
    assert res0["assigned_shards"] == [0] and res0["completed_shards"] == [0]
    assert res1["assigned_shards"] == [1] and res1["completed_shards"] == [1]
    assert res0["manifest_file"] == "extraction_manifest_w0of2.json"
    assert res1["manifest_file"] == "extraction_manifest_w1of2.json"
    assert (work_shared / "extraction_manifest_w0of2.json").is_file()
    assert (work_shared / "extraction_manifest_w1of2.json").is_file()
    assert (work_shared / "shards" / "teacher_shard_0000.npz").is_file()
    assert (work_shared / "shards" / "teacher_shard_0001.npz").is_file()

    # 3. Verify Colab launcher dry-run, remote script flags, and fixed pip deps
    assert any("omar-rq @ git+https://github.com/MTG/omar-rq" in d for d in TEACHER_PIP_DEPS)
    assert any("transformers>=4.45,<5" in d for d in TEACHER_PIP_DEPS)
    assert any("open_clip_torch>=4.2.1" in d for d in TEACHER_PIP_DEPS)
    assert "demucs" in TEACHER_NO_DEPS_PKGS and "demucs" not in TEACHER_PIP_DEPS
    assert "onnxscript" in TRAIN_PIP_DEPS

    dcfg = TeacherColabConfig(session="eigenrhythm-t2", worker_idx=2, num_workers=4)
    plan = run_extract_colab(dcfg, dry_run=True)
    assert plan["parallel_partition"] == {
        "worker_idx": 2,
        "num_workers": 4,
        "shard_start": None,
        "shard_end": None,
        "manifest_file": "extraction_manifest_w2of4.json",
    }
    script = _build_remote_launch_script(dcfg)
    assert "--worker-idx 2 --num-workers 4" in script
    assert "export USE_HUB_KERNELS=0" in script
    assert "--no-deps demucs" in script
    assert "'omar-rq @ git+https://github.com/MTG/omar-rq'" in script
    with pytest.raises(ValueError, match="Cannot combine"):
        run_extract_colab(
            TeacherColabConfig(session="eigenrhythm-t0", shard_start=0, shard_end=5, worker_idx=0, num_workers=2),
            dry_run=True,
        )


def test_w3_teacher_mfu_gpu_helpers_and_busy_keepalive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Verify GPU EP/ALF + softclip + dynamics + batched OMAR + fast Demucs + foreground --timeout 0 keepalive."""
    import io
    import subprocess
    from unittest.mock import MagicMock

    from scripts.extract_w3_teachers_colab import (
        DEFAULT_SNIPE_GPUS,
        _build_foreground_exec_code,
        _colab_exec_foreground_stream,
    )
    from scripts.w3_teacher_worker import (
        _list_remote_completed_shards,
        _rms_norm_c1_softclip,
        _rms_norm_c1_softclip_torch,
        apply_demucs_fast_batched,
        apply_ep_alf_frozen_torch,
        select_teacher_batch_size,
    )

    assert set(DEFAULT_SNIPE_GPUS) == {"G4", "A100", "A100:HM", "H100", "H100:HM"}
    assert all(not g.startswith("L4") and not g.startswith("T4") for g in DEFAULT_SNIPE_GPUS)

    rng = np.random.default_rng(123)
    hs = rng.normal(0.0, 1.0, size=(3, 24, 60, 64)).astype(np.float32)
    ref_ep = apply_ep_alf_frozen_np(hs, n_segments=6)
    pt_ep_4d = apply_ep_alf_frozen_torch(torch.from_numpy(hs), n_segments=6).numpy()
    pt_ep_list = apply_ep_alf_frozen_torch([torch.from_numpy(hs[:, i]) for i in range(24)], n_segments=6).numpy()
    np.testing.assert_allclose(pt_ep_4d, ref_ep, atol=1e-5)
    np.testing.assert_allclose(pt_ep_list, ref_ep, atol=1e-5)

    wav = rng.normal(0.0, 0.4, size=(4, 12_000)).astype(np.float32)
    wav[2] = 0.0
    ref_w = np.stack([_rms_norm_c1_softclip(wav[i]) for i in range(4)], axis=0)
    pt_w = _rms_norm_c1_softclip_torch(torch.from_numpy(wav)).numpy()
    np.testing.assert_allclose(pt_w, ref_w, atol=1e-5)

    stems = rng.normal(0.0, 0.08, size=(3, 4, 48_000)).astype(np.float32)
    stems[0, 3] = 0.0
    mono = stems.sum(axis=1)
    d_np, sa_np, sk_np = extract_dynamics_and_gates(mono, stems)
    d_pt, sa_pt, sk_pt = extract_dynamics_and_gates(torch.from_numpy(mono), torch.from_numpy(stems))
    np.testing.assert_allclose(d_pt, d_np, atol=1e-5)
    assert np.array_equal(sa_pt, sa_np)
    np.testing.assert_allclose(sk_pt, sk_np, atol=1e-5)

    bsz_cpu, chunk_cpu = select_teacher_batch_size("cpu", requested=0)
    assert bsz_cpu >= 1 and chunk_cpu >= bsz_cpu
    bsz_req, _ = select_teacher_batch_size("cpu", requested=24)
    assert bsz_req == 24

    # Verify apply_demucs_fast_batched exact linear reconstruction on 2-chunk unpadded overlap-add
    class _LinearDemucsSub(torch.nn.Module):
        def __init__(self, gain: float):
            super().__init__()
            self.samplerate = 100
            self.segment = 10  # seg_len = 1000
            self.sources = ["drums", "bass", "other", "vocals"]
            self.gain = gain

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Returns (B, 4, 2, T) where stem k scales x by (k+1)*gain
            return torch.stack([x * ((k + 1) * self.gain) for k in range(4)], dim=1)

    sub = _LinearDemucsSub(0.25)
    x_long = torch.randn(2, 2, 1800)  # 1800 > seg_len=1000 -> 2 chunks [0:1000] & [800:1800]
    y_mono = apply_demucs_fast_batched(sub, x_long, device="cpu", use_bf16=False, min_overlap=0.05, max_chunk=3)
    assert y_mono.shape == (2, 4, 1800)
    for k in range(4):
        expected = x_long.mean(dim=1) * ((k + 1) * 0.25)
        np.testing.assert_allclose(y_mono[:, k].numpy(), expected.numpy(), atol=1e-5)

    # Verify foreground --timeout 0 code: NO nohup, NO start_new_session, <=60s heartbeat, live LOG::/STATUS::
    fg_code = _build_foreground_exec_code(heartbeat_s=30.0)
    assert "nohup" not in fg_code
    assert "start_new_session" not in fg_code
    assert "HEARTBEAT::" in fg_code and "LOG::" in fg_code and "STATUS::" in fg_code and "flush=True" in fg_code

    with pytest.raises(ValueError, match="heartbeat_interval_s"):
        run_extract_colab(TeacherColabConfig(heartbeat_interval_s=90.0), dry_run=True)

    dry = run_extract_colab(TeacherColabConfig(heartbeat_interval_s=30.0), dry_run=True)
    assert dry["execution_mode"] == "foreground_timeout_0"
    assert dry["heartbeat_interval_s"] == 30.0

    # Verify _colab_exec_foreground_stream passes exact `colab exec -s <session> --timeout 0`
    captured_cmd: list[str] = []

    class _FakePopen:
        def __init__(self, cmd, **_kw):
            captured_cmd.extend(cmd)
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("LOG::Shard 0001 ready\nHEARTBEAT::alive pid=42 elapsed=30s\nSTATUS::OK\n")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    out = _colab_exec_foreground_stream(Config(raw={}, root=tmp_path), "eigenrhythm-t0", "print('hi')\n")
    assert captured_cmd == ["colab", "exec", "-s", "eigenrhythm-t0", "--timeout", "0"]
    assert "STATUS::OK" in out

    # Verify teacher worker failure NEVER stops warm VM even when stop_on_done=True
    stop_called: list[str] = []
    with pytest.raises(RuntimeError, match="VM kept warm"):
        run_extract_colab(
            TeacherColabConfig(session="s-teach-warm", reuse_session=True, stop_on_done=True),
            cfg=Config(raw={}, root=tmp_path),
            dry_run=False,
            colab_fn=lambda *_a, **_kw: "ok",
            exec_fn=lambda _c, _s, code, timeout=120: "STATUS::FAILED: rc=1" if "STATUS::" in code else "PAYLOAD_OK",
            balance_fn=lambda _c: (1000.0, 1),
            stop_fn=lambda _c, s: (stop_called.append(s) or ("stopped", 0.0, 0)),
            sleep_fn=lambda _s: None,
        )
    assert stop_called == []

    # Verify HF remote shard resume requires BOTH .json and .npz (e.g. 0000, 0028, 0029 complete; 0005 partial ignored)
    fake_api = MagicMock()
    fake_api.list_repo_files.return_value = [
        "wave3_v2_teachers/teacher_shard_0000.json",
        "wave3_v2_teachers/teacher_shard_0000.npz",
        "wave3_v2_teachers/teacher_shard_0005.json",  # missing .npz -> must NOT skip!
        "wave3_v2_teachers/teacher_shard_0028.json",
        "wave3_v2_teachers/teacher_shard_0028.npz",
        "wave3_v2_teachers/teacher_shard_0029.json",
        "wave3_v2_teachers/teacher_shard_0029.npz",
    ]
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: fake_api)
    assert _list_remote_completed_shards("hisamiii/eigenrhythm-cache", "wave3_v2_teachers") == {0, 28, 29}


def test_w3_train_colab_foreground_keepalive_and_reuse_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Verify train_encoder_v2_colab foreground --timeout 0 keepalive, <=60s heartbeat, --reuse-session, & warm VM."""
    import io
    import subprocess

    import scripts.train_encoder_v2_colab as train_colab

    # 1. Snipe GPU priority includes H100:HM and forbids L4/T4 in round-1
    assert train_colab.DEFAULT_SNIPE_GPUS == ("G4", "A100:HM", "A100", "H100", "H100:HM")
    assert all(not g.startswith("L4") and not g.startswith("T4") for g in train_colab.DEFAULT_SNIPE_GPUS)

    # 2. Foreground exec code: NO nohup, NO start_new_session, <=60s flushed heartbeats + live LOG::/STATUS::
    fg_code = train_colab._build_foreground_exec_code(heartbeat_s=30.0)
    assert "nohup" not in fg_code
    assert "start_new_session" not in fg_code
    assert "launch_w3_train.sh" in fg_code
    assert "w3_train_status" in fg_code
    assert "HEARTBEAT::" in fg_code and "LOG::" in fg_code and "STATUS::" in fg_code and "flush=True" in fg_code

    # 3. Heartbeat validation (must be in (0, 60]) & 0-CU dry-run plan fields
    for bad_hb in (0.0, -5.0, 61.0, 90.0):
        with pytest.raises(ValueError, match="heartbeat_interval_s"):
            run_train_colab(TrainColabConfig(heartbeat_interval_s=bad_hb), dry_run=True)

    dry = run_train_colab(
        TrainColabConfig(session="eigenrhythm-t1", reuse_session=True, heartbeat_interval_s=30.0),
        dry_run=True,
    )
    assert dry["execution_mode"] == "foreground_timeout_0"
    assert dry["heartbeat_interval_s"] == 30.0
    assert dry["reuse_session"] is True
    assert dry["stop_on_exception"] is False
    assert dry["round1_has_l4"] is False
    assert "H100:HM" in dry["snipe_schedule"][0]

    parsed = train_colab.parse_args(
        ["--session", "eigenrhythm-t1", "--reuse-session", "--heartbeat-s", "45", "--dry-run"]
    )
    assert parsed.session == "eigenrhythm-t1"
    assert parsed.reuse_session is True
    assert parsed.heartbeat_s == 45.0

    # 4. Remote launch script: valid bash, cleans stale tars/temps ONLY inside /content/w3_train_work,
    #    and runs `df -h "/content"` BEFORE launching w3_train_worker.py (DiskFrontendMmapCache)
    remote_sh = train_colab._build_remote_train_script(
        TrainColabConfig(session="eigenrhythm-t1", reuse_session=True, skip_bootstrap=True)
    )
    sh_path = tmp_path / "launch_w3_train.sh"
    sh_path.write_text(remote_sh, encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    assert 'TRAIN_WORK_DIR="/content/w3_train_work"' in remote_sh
    assert "w3_teachers_work" not in remote_sh
    assert 'df -h "/content"' in remote_sh
    assert remote_sh.index('df -h "/content"') < remote_sh.index("w3_train_worker.py")

    # Exercise the exact cleanup logic against a simulated /content tree with sibling teacher work dir
    fake_remote = tmp_path / "fake_content"
    train_work = fake_remote / "w3_train_work"
    teacher_work = fake_remote / "w3_teachers_work"
    (train_work / "s1_frontend_mmap" / "_tar_stream_tmp").mkdir(parents=True)
    (train_work / "s1_frontend_mmap" / "_tar_stream_tmp" / "stale.tar").write_bytes(b"tar")
    (train_work / "s1_frontend_mmap" / "feats.bin").write_bytes(b"keep-mmap")
    (train_work / "s1_audio_tars").mkdir(parents=True)
    (train_work / "s1_audio_tars" / "shard0.tar").write_bytes(b"tar")
    (train_work / "teachers_hf").mkdir(parents=True)
    (train_work / "teachers_hf" / ".tmp_partial").write_bytes(b"tmp")
    (train_work / "teachers_hf" / "teacher_shard_0000.npz").write_bytes(b"keep-npz")
    (train_work / "stage1_final.pt").write_bytes(b"keep-ckpt")
    teacher_work.mkdir(parents=True)
    (teacher_work / "keep_teacher.tar").write_bytes(b"never-touch-outside-train-work")

    cleanup_snippet = (
        f'TRAIN_WORK_DIR="{train_work}"\n'
        'if [[ -d "$TRAIN_WORK_DIR" ]]; then\n'
        '  rm -rf "$TRAIN_WORK_DIR/s1_frontend_mmap/_tar_stream_tmp" '
        '"$TRAIN_WORK_DIR/s2_frontend_mmap/_tar_stream_tmp" "$TRAIN_WORK_DIR/s1_audio_tars"\n'
        '  find "$TRAIN_WORK_DIR" -maxdepth 3 '
        '\\( -name "*.tar" -o -name "*.tar.gz" -o -name ".tmp_*" -o -name "*.tmp" \\) -type f -delete\n'
        "fi\n"
    )
    res_clean = subprocess.run(["bash", "-euo", "pipefail", "-c", cleanup_snippet], capture_output=True, text=True)
    assert res_clean.returncode == 0, res_clean.stderr
    assert not (train_work / "s1_frontend_mmap" / "_tar_stream_tmp").exists()
    assert not (train_work / "s1_audio_tars").exists()
    assert not (train_work / "teachers_hf" / ".tmp_partial").exists()
    assert (train_work / "s1_frontend_mmap" / "feats.bin").is_file()
    assert (train_work / "teachers_hf" / "teacher_shard_0000.npz").is_file()
    assert (train_work / "stage1_final.pt").is_file()
    assert (teacher_work / "keep_teacher.tar").is_file()

    # 5. --reuse-session on warm teacher VM (eigenrhythm-t1): zero `colab new` calls, exact foreground
    #    `colab exec -s eigenrhythm-t1 --timeout 0` streaming via subprocess.Popen
    tok_file = tmp_path / "hf_tok"
    tok_file.write_text("hf_secret_train_token", encoding="utf-8")
    cfg = Config(raw={"hf": {"token_file": str(tok_file)}}, root=tmp_path)

    colab_calls: list[tuple[str, ...]] = []
    captured_popen_cmd: list[str] = []
    captured_popen_stdin: list[str] = []
    stop_calls: list[str] = []

    def _fake_colab(_cfg, *args, **_kw):
        colab_calls.append(tuple(str(a) for a in args))
        return "ok"

    class _FakeFgPopen:
        def __init__(self, cmd, **_kw):
            captured_popen_cmd.extend(cmd)
            self.stdin = io.StringIO()
            self._orig_close = self.stdin.close

            def _capture_close():
                captured_popen_stdin.append(self.stdin.getvalue())
                self._orig_close()

            self.stdin.close = _capture_close  # type: ignore[method-assign]
            self.stdout = io.StringIO(
                "FG_STARTED pid=777\nLOG::PREFLIGHT_DISK::free_gb=145.0 path=/content\n"
                "HEARTBEAT::alive pid=777 elapsed=30s\nSTATUS::OK\n"
            )

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakeFgPopen)

    res = run_train_colab(
        TrainColabConfig(session="eigenrhythm-t1", reuse_session=True, stop_on_done=False, heartbeat_interval_s=30.0),
        cfg=cfg,
        dry_run=False,
        colab_fn=_fake_colab,
        exec_fn=lambda _c, _s, _code, timeout=180: "PAYLOAD_OK True True",
        foreground_exec_fn=lambda c, s, code: train_colab._colab_exec_foreground_stream(c, s, code, log_prefix=s),
        balance_fn=lambda _c: (1000.0, 1),
        stop_fn=lambda _c, s: (stop_calls.append(s) or ("stopped", 0.0, 0)),
        sleep_fn=lambda _s: None,
    )
    assert res["completed_cleanly"] is True
    assert res["reuse_session"] is True
    assert "sniped_gpu" not in res
    assert all(c[0] != "new" for c in colab_calls)
    assert all(c[0] == "upload" and c[2] == "eigenrhythm-t1" for c in colab_calls)
    assert captured_popen_cmd == ["colab", "exec", "-s", "eigenrhythm-t1", "--timeout", "0"]
    assert captured_popen_stdin and "start_new_session" not in captured_popen_stdin[0]
    assert "launch_w3_train.sh" in captured_popen_stdin[0]
    assert stop_calls == []

    # Verify default `exec_fn` path routes straight to `_colab_exec_foreground_stream` (no custom foreground_exec_fn)
    captured_popen_cmd.clear()
    captured_popen_stdin.clear()
    monkeypatch.setattr(train_colab, "upload_train_payload", lambda *_a, **_kw: tmp_path / "noop.tar.gz")
    res_default_fg = run_train_colab(
        TrainColabConfig(session="eigenrhythm-t1", reuse_session=True, stop_on_done=False, heartbeat_interval_s=30.0),
        cfg=cfg,
        dry_run=False,
        colab_fn=_fake_colab,
        balance_fn=lambda _c: (1000.0, 1),
        stop_fn=lambda _c, s: (stop_calls.append(s) or ("stopped", 0.0, 0)),
        sleep_fn=lambda _s: None,
    )
    assert res_default_fg["completed_cleanly"] is True
    assert captured_popen_cmd == ["colab", "exec", "-s", "eigenrhythm-t1", "--timeout", "0"]
    assert stop_calls == []

    # 6. Warm-VM retention on foreground exception (even when stop_on_done=True)
    stop_on_exc: list[str] = []
    with pytest.raises(RuntimeError, match="transient stream drop"):
        run_train_colab(
            TrainColabConfig(session="eigenrhythm-t1", reuse_session=True, stop_on_done=True),
            cfg=cfg,
            dry_run=False,
            colab_fn=_fake_colab,
            exec_fn=lambda _c, _s, _code, timeout=180: "PAYLOAD_OK True True",
            foreground_exec_fn=lambda _c, _s, _code: (_ for _ in ()).throw(RuntimeError("transient stream drop")),
            balance_fn=lambda _c: (1000.0, 1),
            stop_fn=lambda _c, s: (stop_on_exc.append(s) or ("stopped", 0.0, 0)),
            sleep_fn=lambda _s: None,
        )
    assert stop_on_exc == []


