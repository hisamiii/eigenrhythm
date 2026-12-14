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

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.encoder_v1.distill import ModelEMA, build_wsd_scheduler
from eigenrhythm.encoder_v2.distill import (
    CommercialMasteringAugConfig,
    CommercialMasteringAugmentor,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    SpecAugmentConfig,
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
    TeacherColabConfig,
    run_extract_colab,
    validate_snipe_plan,
)
from scripts.train_encoder_v2_colab import (
    TrainColabConfig,
    run_train_colab,
)
from scripts.w3_teacher_worker import (
    ExtractionConfig,
    ZeroLeakageViolationError,
    apply_ep_alf_frozen_np,
    assert_zero_eval_overlap,
    build_wave3_union_manifest,
    compute_teacher_quality_masks,
    load_teacher_shard,
    run_teacher_extraction,
    save_teacher_shard,
)
from scripts.w3_train_worker import (
    PreflightConfig,
    PreflightGateError,
    SurgicalTastePairSampler,
    TrainV2Config,
    Wave3TeacherShardIndex,
    run_preflight_gate,
    run_synthetic_pipeline_smoke,
    select_optimal_batch_size,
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
    """Verify real read-only #576 + #577 union (111,733 raw) catches legacy NFKD leaks and filters cleanly to 0 overlap."""
    data_root = Path("/home/q/Development/Projects/music-discovery/data")
    pack_m = data_root / "wave3_dataprep/wave3_audio_manifest.jsonl"
    mask_j = data_root / "wave3_hygiene/wave3_audio_clean_mask.json"
    vb_m = data_root / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl"
    bl1 = data_root / "wave3_dataprep/wave3_blocklist.json"
    bl2 = data_root / "wave3_vocal_boost/wave3_vocal_boost_blocklist.json"
    if not (pack_m.exists() and mask_j.exists() and vb_m.exists() and bl1.exists()):
        pytest.skip("Local Wave 3 manifests not present")

    # 1. Raw unfiltered union matches exact documented #576 + #577 counts (102,271 + 9,462 = 111,733)
    raw_union, raw_summary = build_wave3_union_manifest(pack_m, mask_j, vb_m)
    assert raw_summary["n_wave3_pack_kept"] == 102_271
    assert raw_summary["n_vocal_boost_kept"] == 9_462
    assert raw_summary["n_union_total"] == 111_733

    # 2. Hardened NFKD+ligature gate catches legacy diacritic leaks in raw wave3_pack (e.g. Erlend Øye)
    with pytest.raises(ZeroLeakageViolationError):
        assert_zero_eval_overlap(raw_union, [bl1])

    # 3. Blocklist-filtered union achieves exact 0 eval overlaps against BOTH #576 and #577 blocklists!
    bls = [p for p in (bl1, bl2) if p.exists()]
    clean_union, clean_summary = build_wave3_union_manifest(
        pack_m, mask_j, vb_m, filter_blocklist_paths=bls
    )
    assert clean_summary["n_vocal_boost_kept"] == 9_462  # #577 vocal boost already had 0 leaks!
    assert clean_summary["n_blocklist_filtered"] >= 38
    rep = assert_zero_eval_overlap(clean_union, bls)
    assert rep["passed"] is True and rep["n_overlaps"] == 0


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

    # 1. Fail-closed abort when measured MFU < min_mfu_pct (using realistic A100 312 TFLOPS on CPU -> ~0.001% < 40%)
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
            ),
            report_path=rep_fail,
        )
    doc = json.loads(rep_fail.read_text(encoding="utf-8"))
    assert doc["passed"] is False
    assert doc["checks"]["mfu_gate"]["passed"] is False
    assert doc["checks"]["checkpoint_resume"]["passed"] is True
    assert doc["checks"]["omar_non_starvation"]["passed"] is True

    # 2. Pass cleanly when peak_tflops_override matches tiny CPU test model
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

    # Verify batch saturation selector on A100/H100/G4
    assert select_optimal_batch_size("NVIDIA H100 80GB HBM3", 80.0) == (512, 1)
    assert select_optimal_batch_size("NVIDIA A100-SXM4-40GB", 40.0) == (256, 1)
    assert select_optimal_batch_size("NVIDIA RTX PRO 6000 G4", 48.0) == (256, 1)


def test_end_to_end_synthetic_smoke_augs_and_surgical_sampler(tmp_path: Path):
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
    assert float(f_out[:, 228:, :].min().item()) == 1.0  # 12 energy descriptors preserved

    # Verify SurgicalTastePairSampler on a synthetic CSR surgical npz
    surg_p = tmp_path / "surgical.npz"
    np.savez(
        surg_p,
        t_ptr=np.array([0, 3, 6], dtype=np.int64),
        t_idx=np.array([0, 1, 2, 1, 2, 3], dtype=np.int32),
        t_cnt=np.array([5, 3, 2, 4, 1, 6], dtype=np.int32),
        track_artist_id=np.array([10, 11, 12, 13], dtype=np.int32),
    )
    sampler = SurgicalTastePairSampler(surg_p, seed=7)
    pairs = sampler.sample_pairs(8)
    assert pairs["idx_a"].shape == (8,) and np.all(pairs["idx_a"] != pairs["idx_b"])

    # Full synthetic Stage-1 + Pre-Flight + Stage-2 smoke run
    cfg = _tiny_base_cfg(drop_ratio=0.45)
    tcfg = TrainV2Config(
        stage="both",
        work_dir=str(tmp_path / "work"),
        shm_cache_dir=str(tmp_path / "shm"),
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
            peak_tflops_override=1e-6,
        ),
    )
    assert res["preflight"]["passed"] is True
    assert res["stage1_steps"] == 4
    assert res["stage1_last"]["active_drop_ratio"] == 0.0  # final step entered 15% unmasked tail!
    assert res["stage2_steps"] == 3
    assert all(v == 0.0 for v in res["stage2_invariance_diffs"].values())
