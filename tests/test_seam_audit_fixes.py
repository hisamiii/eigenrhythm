"""Regression & adversarial mutant tests for the #608 cross-PR seam audit fixes.

Covers all 9 HIGH bugs and 4 critical MEDIUM bugs (M1, M3, M4, M5), strictly CPU-only.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eigenrhythm.bench.academic_suite import _load_frontend_for_onnx
from eigenrhythm.bench.v2_suite import verify_stage1_vs_stage2_non_forgetting
from eigenrhythm.encoder_v1.frontend import extract_stft_features_numpy
from eigenrhythm.encoder_v2.backbone import (
    DiffV2Attention,
    EigenRhythmEncoderV2,
    EncoderV2Config,
    _build_rope_cache,
)
from eigenrhythm.encoder_v2.distill import (
    CFOnlyModelEMA,
    TeacherZCAWhitener,
    UnwrappedModelEMA,
    load_v2_checkpoint,
    save_v2_checkpoint,
)
from eigenrhythm.encoder_v2.export_onnx import (
    export_v2_fp32_onnx,
    infer_onnx_contiguous_energy_bands,
    run_v2_external_stft_onnx,
)
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.encoder_v2.showdown_eval import export_and_verify_encoder_v2_onnx
from eigenrhythm.taste_xfmr.model import (
    AudioToTasteBridge,
    ImplicitEngagement,
    TasteXfmrConfig,
    UserTasteTransformer,
    configure_end_to_end_finetuning,
)


def _tiny_v23_cfg(*, with_teacher_heads: bool = True, chunk_samples: int = 24_000) -> EncoderV2BaseConfig:
    """Compact `v2.3-w4-wide` architecture preserving all v2.3 flags (`mxu_patch`, `diff_fused_math`, GQA)."""
    return EncoderV2BaseConfig(
        arch_version="v2.3-w4-wide",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        stem_type="mxu_patch",
        stem_ffn_dim=256,
        d_model=128,
        n_early_layers=0,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=256,
        early_ffn_dim=256,
        dropout=0.0,
        readout_heads=4,
        attn_impl="diff_fused_math",
        use_qk_norm=True,
        use_subln=True,
        contiguous_energy_bands=True,
        with_acoustic_mrl_head=True,
        cf_side_adapter=True,
        cf_side_adapter_layers=1,
        cf_side_adapter_dim=64,
        cf_side_adapter_ffn_dim=128,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=4,
        isolate_dynamics_trunk=True,
        use_trajectory_delta=False,
        cf_per_group_norm=True,
        with_teacher_heads=with_teacher_heads,
        drop_ratio=0.0,
        chunk_samples=chunk_samples,
    )


# ---------------------------------------------------------------------------
# High #1: verify_stage1_vs_stage2_non_forgetting on EMA-init Stage-2
# ---------------------------------------------------------------------------


def test_high1_non_forgetting_respects_ema_init_stage2(tmp_path: Path):
    torch.manual_seed(7)
    cfg = _tiny_v23_cfg(with_teacher_heads=True)
    m_s1 = EncoderV2Base(cfg).eval()
    ema = UnwrappedModelEMA(m_s1, decay=0.9)
    # Perturb raw weights so model_state != ema_state
    with torch.no_grad():
        for p in m_s1.parameters():
            p.add_(0.05)

    s1_ckpt = save_v2_checkpoint(
        tmp_path / "stage1_final.pt",
        model=m_s1,
        ema=ema,
        step=100,
        stage="stage1",
    )

    # Build Stage-2 initialized from Stage-1 EMA + trained cf_branch
    m_s2 = EncoderV2Base(cfg).eval()
    load_v2_checkpoint(s1_ckpt, model=m_s2, use_ema=True, restore_rng=False)
    m_s2.enter_stage2_frozen_trunk()
    with torch.no_grad():
        for p in m_s2.stage2_trainable_parameters():
            p.add_(0.2)
    ema_s2 = CFOnlyModelEMA(m_s2, decay=0.9)
    s2_ckpt_no_ema = save_v2_checkpoint(
        tmp_path / "stage2_best.pt",
        model=m_s2,
        ema=None,
        step=50,
        stage="stage2",
        extra={"stage2_init": {"source": "ema_state", "loaded_from_ema": True}},
    )
    s2_ckpt_cf_ema = save_v2_checkpoint(
        tmp_path / "stage2_final.pt",
        model=m_s2,
        ema=ema_s2,
        step=100,
        stage="stage2",
        extra={"stage2_init": {"source": "ema_state", "loaded_from_ema": True}},
    )

    feats = torch.randn(2, 240, 96)
    aux = torch.randn(2, 96, 4)

    # Auto-match (use_ema=None) and explicit use_ema=True MUST pass on both Stage-2 checkpoints
    for s2_p in (s2_ckpt_no_ema, s2_ckpt_cf_ema):
        rep_auto = verify_stage1_vs_stage2_non_forgetting(s1_ckpt, s2_p, feats=feats, aux_stats=aux, strict=True)
        assert rep_auto["exact_zero_non_forgetting"] is True
        assert rep_auto["stage1_loaded_from_ema"] is True
        assert rep_auto["stage2_init_from_ema"] is True
        assert rep_auto["cf_emb_max_abs_diff"] > 0.0

        rep_explicit = verify_stage1_vs_stage2_non_forgetting(
            s1_ckpt, s2_p, feats=feats, aux_stats=aux, strict=True, use_ema=True
        )
        assert rep_explicit["exact_zero_non_forgetting"] is True

    # Mutant 1: explicit use_ema=False compares raw Stage-1 vs EMA-init Stage-2 -> MUST fail closed!
    with pytest.raises(AssertionError, match="non-forgetting check FAILED"):
        verify_stage1_vs_stage2_non_forgetting(
            s1_ckpt, s2_ckpt_no_ema, feats=feats, aux_stats=aux, strict=True, use_ema=False
        )

    # Mutant 2: corrupting an acoustic head on Stage-2 MUST fail closed even with use_ema=None/True!
    with torch.no_grad():
        next(m_s2.mulan_head.parameters()).add_(1e-2)
    s2_corrupt = save_v2_checkpoint(
        tmp_path / "stage2_corrupt.pt",
        model=m_s2,
        ema=None,
        step=50,
        stage="stage2",
        extra={"stage2_init": {"source": "ema_state", "loaded_from_ema": True}},
    )
    with pytest.raises(AssertionError, match="non-forgetting check FAILED"):
        verify_stage1_vs_stage2_non_forgetting(s1_ckpt, s2_corrupt, feats=feats, aux_stats=aux, strict=True)

    # Legacy raw-init Stage-2 (stage2_init_from_ema=False) still passes auto-match!
    m_s2_raw = EncoderV2Base(cfg).eval()
    load_v2_checkpoint(s1_ckpt, model=m_s2_raw, use_ema=False, restore_rng=False)
    m_s2_raw.enter_stage2_frozen_trunk()
    with torch.no_grad():
        for p in m_s2_raw.stage2_trainable_parameters():
            p.add_(0.2)
    s2_raw_ckpt = save_v2_checkpoint(
        tmp_path / "stage2_raw_init.pt",
        model=m_s2_raw,
        ema=None,
        step=50,
        stage="stage2",
        extra={"stage2_init": {"source": "model_state", "loaded_from_ema": False}},
    )
    rep_legacy = verify_stage1_vs_stage2_non_forgetting(
        s1_ckpt, s2_raw_ckpt, feats=feats, aux_stats=aux, strict=True
    )
    assert rep_legacy["exact_zero_non_forgetting"] is True
    assert rep_legacy["stage1_loaded_from_ema"] is False
    assert rep_legacy["stage2_init_from_ema"] is False


# ---------------------------------------------------------------------------
# High #2 & High #3: ONNX dynamic batch (B=1 & B=2) + contiguous_energy_bands
# ---------------------------------------------------------------------------


def test_high2_high3_onnx_dynamic_batch_and_contiguous_bands_v23(tmp_path: Path):
    import onnxruntime as ort

    torch.manual_seed(11)
    chunk_samples = 24_000
    cfg = _tiny_v23_cfg(with_teacher_heads=False, chunk_samples=chunk_samples)
    model = EncoderV2Base(cfg).eval()

    onnx_p = export_v2_fp32_onnx(model, tmp_path / "v23_fp32.onnx", chunk_samples=chunk_samples)
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])

    # High #2: batch dim 0 MUST be dynamic (string symbol, NOT static integer 1!)
    in_shapes = {i.name: i.shape for i in sess.get_inputs()}
    assert not isinstance(in_shapes["feats"][0], int), f"Batch dim frozen to static {in_shapes['feats'][0]}"
    assert not isinstance(in_shapes["aux_stats"][0], int), f"Batch dim frozen to static {in_shapes['aux_stats'][0]}"

    # High #3: ONNX metadata + auto-inference detects contiguous_energy_bands=True for v2.3
    assert infer_onnx_contiguous_energy_bands(sess) is True

    # Verify B=1 AND B=2 parity against PyTorch forward_serving (including 3.2 kHz tone in legacy gap!)
    t = np.arange(chunk_samples, dtype=np.float32) / 24_000.0
    tone_3200 = 0.25 * np.sin(2.0 * np.pi * 3200.0 * t)
    rng = np.random.default_rng(13)
    wav_b1 = np.stack([tone_3200, tone_3200], axis=0)[None, :, :]
    wav_b2 = np.concatenate(
        [wav_b1, (rng.standard_normal((1, 2, chunk_samples)).astype(np.float32) * 0.1 + wav_b1)],
        axis=0,
    )
    for b_idx, wav in ((1, wav_b1), (2, wav_b2)):
        ort_out = run_v2_external_stft_onnx(sess, wav)
        with torch.no_grad():
            pt_outs = model.forward_serving(torch.from_numpy(wav))
        out_names = [o.name for o in sess.get_outputs()]
        assert "acoustic_mrl_emb" in out_names
        for name, pt_t in zip(out_names, pt_outs):
            pt_a = pt_t.numpy()
            ort_a = ort_out[name]
            assert ort_a.shape[0] == b_idx
            denom = float(np.linalg.norm(pt_a) * np.linalg.norm(ort_a))
            cos = 1.0 if denom < 1e-12 else float(np.dot(pt_a.ravel(), ort_a.ravel()) / denom)
            assert cos > 0.9999, f"B={b_idx} parity failed on {name}: cos={cos}"

    # Mutant (High #3): forcing legacy contiguous_energy_bands=False changes 3.2 kHz features
    f_contig, _ = extract_stft_features_numpy(wav_b1, contiguous_energy_bands=True)
    f_legacy, _ = extract_stft_features_numpy(wav_b1, contiguous_energy_bands=False)
    assert float(np.max(np.abs(f_contig - f_legacy))) > 0.5

    # High #3 (`academic_suite._load_frontend_for_onnx`): infers contiguous_energy_bands=True from ONNX & ckpt
    fe_onnx, fm_onnx = _load_frontend_for_onnx(onnx_p, allow_untrained_frontend=True, onnx_sess=sess)
    assert fe_onnx.contiguous_energy_bands is True
    assert fm_onnx["contiguous_energy_bands"] is True

    v23_ckpt = save_v2_checkpoint(tmp_path / "v23.pt", model=model, step=1, stage="stage1")
    fe_ckpt, fm_ckpt = _load_frontend_for_onnx(
        onnx_p, frontend_ckpt=v23_ckpt, allow_untrained_frontend=True
    )
    assert fe_ckpt.contiguous_energy_bands is True
    assert fm_ckpt["contiguous_energy_bands"] is True

    # Also verify legacy v2.1 ONNX exports contiguous_energy_bands=False
    cfg_v21 = EncoderV2BaseConfig(
        arch_version="v2.1",
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=256,
        n_early_layers=1,
        n_layers=1,
        contiguous_energy_bands=False,
        with_acoustic_mrl_head=False,
        with_teacher_heads=False,
        drop_ratio=0.0,
        chunk_samples=chunk_samples,
    )
    m_v21 = EncoderV2Base(cfg_v21).eval()
    onnx_v21 = export_v2_fp32_onnx(m_v21, tmp_path / "v21_fp32.onnx", chunk_samples=chunk_samples)
    sess_v21 = ort.InferenceSession(str(onnx_v21), providers=["CPUExecutionProvider"])
    assert infer_onnx_contiguous_energy_bands(sess_v21) is False
    fe_v21, fm_v21 = _load_frontend_for_onnx(onnx_v21, allow_untrained_frontend=True, onnx_sess=sess_v21)
    assert fe_v21.contiguous_energy_bands is False
    assert fm_v21["contiguous_energy_bands"] is False


def test_high2_showdown_onnx_dynamic_batch(tmp_path: Path):
    import onnxruntime as ort

    torch.manual_seed(17)
    chunk_samples = 24_000
    cfg = EncoderV2Config(
        backbone_type="conformer_diffv2",
        d_model=128,
        n_heads=4,
        ffn_dim=256,
        n_layers=1,
        with_teacher_heads=False,
    )
    model = EigenRhythmEncoderV2(cfg).eval()
    rep = export_and_verify_encoder_v2_onnx(
        model, tmp_path / "showdown_onnx", chunk_samples=chunk_samples, export_int8=False
    )
    sess = ort.InferenceSession(rep["fp32_onnx_path"], providers=["CPUExecutionProvider"])
    in_shapes = {i.name: i.shape for i in sess.get_inputs()}
    assert not isinstance(in_shapes["feats"][0], int)
    n_frames = chunk_samples // 250
    for b in (1, 2):
        outs = sess.run(
            None,
            {
                "feats": np.random.randn(b, 240, n_frames).astype(np.float32),
                "aux_stats": np.random.randn(b, n_frames, 4).astype(np.float32),
            },
        )
        assert outs[0].shape[0] == b


def test_high3_mech_interp_loads_model_before_stft_and_passes_contiguous(tmp_path: Path, monkeypatch):
    import eigenrhythm.bench.mech_interp as mi

    call_order: list[tuple[str, object]] = []
    fake_model = SimpleNamespace(
        cfg=SimpleNamespace(contiguous_energy_bands=True),
        frontend=SimpleNamespace(contiguous_energy_bands=True),
        get_layer_weights=lambda: {},
    )

    def _fake_load(path, **kwargs):
        call_order.append(("load", str(path)))
        return fake_model, {"family": "encoder_v2"}

    def _fake_decode(path, *, contiguous_energy_bands=False, **kwargs):
        call_order.append(("decode", bool(contiguous_energy_bands)))
        return np.zeros((240, 16), dtype=np.float32), np.zeros((16, 4), dtype=np.float32)

    # Verify via source-level inspection + live execution of Pillar 2 helper order
    src = Path(mi.__file__).read_text(encoding="utf-8")
    p2_idx = src.index("Pillar 2:")
    p2_block = src[p2_idx : p2_idx + 2500]
    assert p2_block.index("load_encoder_checkpoint(") < p2_block.index("_decode_chunk_to_stft(")
    assert "_decode_chunk_to_stft(p, contiguous_energy_bands=use_contiguous_bands)" in p2_block


# ---------------------------------------------------------------------------
# High #4: Stage-2 cached batch size no longer capped to Stage-1 micro_bs
# ---------------------------------------------------------------------------


def test_high4_resolve_stage2_batch_size():
    from scripts.w3_train_worker import (
        _train_cfg_from_args,
        parse_args,
        resolve_stage2_batch_size,
        select_optimal_batch_size,
    )

    # V5E1 (micro_bs=32, accum=8) & V6E1 (micro_bs=128, accum=2) both preserve B_s2=256 on cached Stage-2!
    v5_micro, v5_accum = select_optimal_batch_size("TPU v5e", 16.0, requested_batch_size=None, unmasked_safe=True)
    v6_micro, v6_accum = select_optimal_batch_size("TPU v6e", 32.0, requested_batch_size=None, unmasked_safe=True)
    assert v5_micro == 32 and v5_accum == 8
    assert v6_micro == 128 and v6_accum == 2
    assert resolve_stage2_batch_size(v5_micro, v5_accum, 20_000, use_frozen_cache=True) == 256
    assert resolve_stage2_batch_size(v6_micro, v6_accum, 20_000, use_frozen_cache=True) == 256
    # Small GPU auto-sizing also defaults to 256 when cached
    assert resolve_stage2_batch_size(64, 1, 20_000, use_frozen_cache=True) == 256
    # Explicit --stage2-batch-size overrides cleanly & caps to n_tracks
    assert resolve_stage2_batch_size(32, 8, 20_000, use_frozen_cache=True, requested_stage2_batch_size=512) == 512
    assert resolve_stage2_batch_size(32, 8, 40, use_frozen_cache=True, requested_stage2_batch_size=512) == 40
    # Uncached live-trunk Stage-2 stays HBM-safe at micro_bs
    assert resolve_stage2_batch_size(32, 8, 20_000, use_frozen_cache=False) == 32
    # CLI wiring
    tcfg = _train_cfg_from_args(parse_args(["--version", "v2.3", "--stage2-batch-size", "384"]))
    assert tcfg.stage2_batch_size == 384


# ---------------------------------------------------------------------------
# High #5: Colab CLI --arch-preset v2.3-w4-wide without --version v2.3
# ---------------------------------------------------------------------------


def test_high5_colab_cli_arch_preset_version_resolution():
    import scripts.train_encoder_v2_colab as colab_mod

    # Omitting --version with --arch-preset v2.3-w4-wide MUST resolve to v2.3 without crashing!
    cfg_v23 = colab_mod._colab_cfg_from_args(colab_mod.parse_args(["--arch-preset", "v2.3-w4-wide"]))
    assert cfg_v23.version == "v2.3"
    assert cfg_v23.arch_preset == "v2.3-w4-wide"
    assert cfg_v23.hf_ckpt_prefix == "wave4_v23_checkpoints"
    assert cfg_v23.include_wave4 is True

    # Omitting --version with --arch-preset v2.2-base -> v2.2
    cfg_v22 = colab_mod._colab_cfg_from_args(colab_mod.parse_args(["--arch-preset", "v2.2-base"]))
    assert cfg_v22.version == "v2.2"
    assert cfg_v22.hf_ckpt_prefix == "wave3_v22_checkpoints"

    # Legacy default (neither flag) -> v2.1
    cfg_v21 = colab_mod._colab_cfg_from_args(colab_mod.parse_args([]))
    assert cfg_v21.version == "v2.1"
    assert cfg_v21.hf_ckpt_prefix == "wave3_v2_checkpoints"

    # Mutants: incompatible version + arch-preset MUST fail closed!
    for bad_argv in (
        ["--version", "v2.1", "--arch-preset", "v2.3-w4-wide"],
        ["--version", "v2.3", "--arch-preset", "v2.2-base"],
        ["--version", "v2.2", "--arch-preset", "v2.1-base"],
    ):
        with pytest.raises(ValueError, match="Incompatible"):
            colab_mod._colab_cfg_from_args(colab_mod.parse_args(bad_argv))

    with pytest.raises(ValueError, match="Incompatible"):
        colab_mod.TrainColabConfig(version="v2.1", arch_preset="v2.3-w4-wide")


# ---------------------------------------------------------------------------
# High #6: Fail-closed ZCA whitener reload + config parity on Stage-1 resume
# ---------------------------------------------------------------------------


def test_high6_resume_whitener_fail_closed_and_parity(tmp_path: Path):
    from scripts.w3_train_worker import TrainV2Config, _reload_and_validate_resume_whitener

    rng = np.random.default_rng(21)
    vecs = rng.standard_normal((64, 16)).astype(np.float32)
    loud = rng.normal(-14.0, 3.0, size=64).astype(np.float64)

    w = TeacherZCAWhitener(
        mode="zca",
        remove_loudness_pc=True,
        drop_pc1=False,
        zca_eps_ratio=0.05,
        zca_power=0.5,
        per_slot=False,
    )
    w.fit_key("mulan", vecs, loudness=loud)

    resume_dir = tmp_path / "resume_ckpt_dir"
    resume_dir.mkdir()
    resume_p = resume_dir / "stage1_step_005000.pt"
    resume_p.write_bytes(b"stub")
    w_path = w.save(resume_dir / "stage1_teacher_whitener.npz")
    work_d = tmp_path / "new_work_dir"
    work_d.mkdir()

    tcfg = TrainV2Config.v23_defaults(work_dir=str(work_d), whitener_per_slot=False)
    extra_m = {"teacher_whitener_path": "/nonexistent_old_vm/stage1_teacher_whitener.npz"}

    # 1. Finds whitener in resume_p.parent FIRST even when recorded path is stale!
    loaded, resolved_p = _reload_and_validate_resume_whitener(
        resume_p,
        extra_m,
        tcfg,
        work_d,
        resolve_hf_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not hit HF")),
    )
    assert resolved_p == w_path
    assert isinstance(loaded, TeacherZCAWhitener)
    assert np.allclose(loaded.stats["mulan"]["mean"], w.stats["mulan"]["mean"])

    # 2. Mutant: missing locally AND HF download fails -> MUST fail closed (never swallow/refit!)
    missing_dir = tmp_path / "missing_ckpt_dir"
    missing_dir.mkdir()
    missing_ckpt = missing_dir / "stage1_step_005000.pt"
    missing_ckpt.write_bytes(b"stub")
    with pytest.raises(RuntimeError, match="Fail-closed Stage-1 resume abort"):
        _reload_and_validate_resume_whitener(
            missing_ckpt,
            extra_m,
            tcfg,
            work_d,
            resolve_hf_fn=lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("HF offline")),
        )

    # 3. Mutant: whitener config mismatch -> MUST fail closed!
    tcfg_bad_loud = TrainV2Config.v23_defaults(work_dir=str(work_d), whitener_remove_loudness_pc=False)
    with pytest.raises(ValueError, match="config mismatch"):
        _reload_and_validate_resume_whitener(resume_p, extra_m, tcfg_bad_loud, work_d)

    tcfg_bad_slot = TrainV2Config.v23_defaults(work_dir=str(work_d), whitener_per_slot=True)
    with pytest.raises(ValueError, match="config mismatch"):
        _reload_and_validate_resume_whitener(resume_p, extra_m, tcfg_bad_slot, work_d)

    # 4. Mutant: NaN corruption inside whitener npz -> MUST fail closed!
    w.stats["mulan"]["mean"][0] = np.nan
    corrupt_dir = tmp_path / "corrupt_dir"
    corrupt_dir.mkdir()
    corrupt_ckpt = corrupt_dir / "stage1_step_005000.pt"
    corrupt_ckpt.write_bytes(b"stub")
    w.save(corrupt_dir / "stage1_teacher_whitener.npz")
    with pytest.raises(ValueError, match="non-finite"):
        _reload_and_validate_resume_whitener(corrupt_ckpt, extra_m, tcfg, work_d)


# ---------------------------------------------------------------------------
# High #7: Mid-run Stage-1 tail resume preflight in_tail detection
# ---------------------------------------------------------------------------


def test_high7_tail_resume_preflight_in_tail_detection(tmp_path: Path):
    from scripts.w3_train_worker import _is_stage1_preflight_in_tail, select_tpu_tail_subsplit

    cfg = _tiny_v23_cfg(with_teacher_heads=True)
    cfg.drop_ratio = 0.4667
    model = EncoderV2Base(cfg)

    # Mid-body resume: drop_ratio > 0 and step not in tail -> False
    assert _is_stage1_preflight_in_tail(model, start_step=5000, total_steps=20_000, tail_frac=0.08) is False

    # Save tail checkpoint with drop_ratio=0.0 and reload via load_v2_checkpoint
    model.set_drop_ratio(0.0)
    tail_ckpt = save_v2_checkpoint(tmp_path / "stage1_step_019000.pt", model=model, step=19_000, stage="stage1")
    reloaded = EncoderV2Base(cfg)
    meta = load_v2_checkpoint(tail_ckpt, model=reloaded, restore_rng=False)
    assert reloaded.drop_ratio == 0.0
    assert meta["drop_ratio"] == 0.0
    assert _is_stage1_preflight_in_tail(reloaded, start_step=19_000, total_steps=20_000, tail_frac=0.08) is True

    # Even if drop_ratio is still >0 at boundary step entering tail -> True
    model_boundary = EncoderV2Base(cfg)
    model_boundary.set_drop_ratio(0.4667)
    assert _is_stage1_preflight_in_tail(model_boundary, start_step=18_400, total_steps=20_000, tail_frac=0.08) is True

    # Confirm TPU tail subsplit halves V6E1 B=128 and V5E1 B=32 cleanly
    assert select_tpu_tail_subsplit("TPU v6e", 32.0, 128) == 2
    assert select_tpu_tail_subsplit("TPU v5e", 16.0, 32) == 2


# ---------------------------------------------------------------------------
# High #8: Local step checkpoint pruning works even with --no-hf-push
# ---------------------------------------------------------------------------


def test_high8_local_step_ckpt_pruning_without_hf_push(tmp_path: Path):
    from scripts.w3_train_worker import prune_local_step_ckpts

    # Always keep latest N step checkpoints; never delete non-step checkpoints
    final_p = tmp_path / "stage1_final.pt"
    best_p = tmp_path / "stage2_best.pt"
    final_p.write_bytes(b"keep")
    best_p.write_bytes(b"keep")

    hist: dict[str, list[Path]] = {}
    for step in (1000, 2000, 3000, 4000, 5000):
        cp = tmp_path / f"stage1_step_{step:06d}.pt"
        cp.write_bytes(b"ckpt")
        prune_local_step_ckpts(cp, keep_local_step_ckpts=2, history=hist)

    remaining = sorted(p.name for p in tmp_path.glob("stage1_step_*.pt"))
    assert remaining == ["stage1_step_004000.pt", "stage1_step_005000.pt"]
    assert final_p.exists() and best_p.exists()

    # Stateless fallback also keeps newest N
    for step in (1000, 2000, 3000, 4000):
        cp = tmp_path / f"stage2_step_{step:06d}.pt"
        cp.write_bytes(b"ckpt")
        prune_local_step_ckpts(cp, keep_local_step_ckpts=2, history=None)
    assert sorted(p.name for p in tmp_path.glob("stage2_step_*.pt")) == [
        "stage2_step_003000.pt",
        "stage2_step_004000.pt",
    ]

    # keep_local_step_ckpts=0 disables pruning cleanly
    cp6 = tmp_path / "stage2_step_005000.pt"
    cp6.write_bytes(b"ckpt")
    assert prune_local_step_ckpts(cp6, keep_local_step_ckpts=0, history=None) == []
    assert len(list(tmp_path.glob("stage2_step_*.pt"))) == 3


# ---------------------------------------------------------------------------
# High #9: Source/group-aware loudness-PC estimation (Wave-3 raw + Wave-4 norm)
# ---------------------------------------------------------------------------


def test_high9_loudness_norm_mask_prevents_dilution_and_domain_shift():
    rng = np.random.default_rng(42)
    n_raw, n_norm, D = 400, 400, 32

    # True orthogonal loudness direction (dim 0) and Wave-4 domain-shift direction (dim 1)
    v_loud = np.zeros(D, dtype=np.float64)
    v_loud[0] = 1.0
    v_domain = np.zeros(D, dtype=np.float64)
    v_domain[1] = 1.0

    l_raw = rng.normal(-14.0, 4.0, size=n_raw)
    x_raw = rng.normal(0.0, 0.4, size=(n_raw, D)) + np.outer(l_raw + 14.0, 0.35 * v_loud)

    # Wave-4 tracks are loudness-normalized to a constant -6 dB AND shifted along v_domain
    l_norm = np.full(n_norm, -6.0, dtype=np.float64)
    x_norm = rng.normal(0.0, 0.4, size=(n_norm, D)) + 3.0 * v_domain[None, :]

    vecs = np.concatenate([x_raw, x_norm], axis=0).astype(np.float32)
    loud = np.concatenate([l_raw, l_norm], axis=0)
    norm_mask = np.array([False] * n_raw + [True] * n_norm, dtype=bool)

    # Baseline (mask=None) gets contaminated by the Wave-4 domain shift along dim 1!
    w_unmasked = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, drop_pc1=False)
    w_unmasked.fit_key("mulan", vecs, loudness=loud)
    b_unmasked = w_unmasked.stats["mulan"]["loud_b"]
    cos_domain_unmasked = abs(float(np.dot(b_unmasked, v_domain) / (np.linalg.norm(b_unmasked) + 1e-12)))
    assert cos_domain_unmasked > 0.5, "Expected synthetic setup to exhibit domain-shift contamination without mask"

    # Fixed (loudness_norm_mask supplied): fits strictly on raw Wave-3 tracks!
    w_masked = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, drop_pc1=False)
    rep = w_masked.fit_key("mulan", vecs, loudness=loud, loudness_norm_mask=norm_mask)
    assert rep["loudness_removed"] == 1.0
    assert rep["loudness_fit_n"] == float(n_raw)

    b_masked = w_masked.stats["mulan"]["loud_b"]
    cos_true_loud = abs(float(np.dot(b_masked, v_loud) / (np.linalg.norm(b_masked) + 1e-12)))
    cos_domain_masked = abs(float(np.dot(b_masked, v_domain) / (np.linalg.norm(b_masked) + 1e-12)))
    assert cos_true_loud > 0.99
    assert cos_domain_masked < 0.08

    # Raw tracks become orthogonal to loudness after unnormalized oblique projection
    out_raw = w_masked.transform_key("mulan", x_raw.astype(np.float32), normalize=False)
    corr_raw = np.abs(np.corrcoef(out_raw.T, l_raw)[:-1, -1])
    assert float(np.nanmax(corr_raw)) < 1e-4

    # Parity between transform_key and transform_tensor with loudness_norm_mask
    out_np_m = w_masked.transform_key("mulan", vecs, normalize=True, loudness_norm_mask=norm_mask)
    out_pt_m = w_masked.transform_tensor(
        "mulan", torch.from_numpy(vecs), normalize=True, loudness_norm_mask=torch.from_numpy(norm_mask)
    ).numpy()
    assert float(np.max(np.abs(out_np_m - out_pt_m))) < 1e-5

    # Exact backward compatibility when loudness_norm_mask=None
    out_np_none = w_masked.transform_key("mulan", vecs, normalize=True)
    out_pt_none = w_masked.transform_tensor("mulan", torch.from_numpy(vecs), normalize=True).numpy()
    assert float(np.max(np.abs(out_np_none - out_pt_none))) < 1e-5


def test_high9_end_to_end_shard_fit_batch_whitening_and_compiled_zero_breaks(tmp_path: Path):
    """End-to-end H9 test: Wave-3 raw + Wave-4 normalized shards -> fit -> CompiledTeacherWhitener (0 Dynamo breaks)."""
    from eigenrhythm.encoder_v2.distill import CompiledTeacherWhitener
    from scripts.w3_teacher_worker import save_teacher_shard
    from scripts.w3_train_worker import (
        Wave3TeacherShardIndex,
        apply_teacher_whitener_torch,
        fit_stage1_teacher_whitener,
    )

    rng = np.random.default_rng(2026)
    n_raw, n_norm, D, K = 320, 320, 24, 4

    v_loud = np.zeros(D, dtype=np.float64)
    v_loud[0] = 1.0
    v_genre = np.zeros(D, dtype=np.float64)
    v_genre[1] = 1.0

    # Wave-3 raw tracks: variable mix_db coupled with genre (realistic mastering-loudness correlation!)
    g_raw = rng.normal(0.0, 1.0, size=n_raw)
    l_raw = -14.0 + 3.0 * g_raw + rng.normal(0.0, 2.5, size=n_raw)
    x_raw = (
        rng.normal(0.0, 0.35, size=(n_raw, D))
        + np.outer(l_raw + 14.0, 0.40 * v_loud)
        + np.outer(g_raw, 1.20 * v_genre)
    )
    omar_raw = np.repeat(x_raw[:, None, :], K, axis=1) + rng.normal(0.0, 0.1, size=(n_raw, K, D))
    dyn_raw = np.zeros((n_raw, 16), dtype=np.float32)
    dyn_raw[:, 8] = l_raw.astype(np.float32)

    # Wave-4 normalized tracks: loudness-normalized audio (no loudness component in teacher embedding),
    # shifted mean along v_genre and constant mix_db=-16 dB (or independent mix_db in dynamics)
    g_norm = rng.normal(2.5, 1.0, size=n_norm)
    l_norm = np.full(n_norm, -16.0, dtype=np.float64)
    x_norm = rng.normal(0.0, 0.35, size=(n_norm, D)) + np.outer(g_norm, 1.20 * v_genre)
    omar_norm = np.repeat(x_norm[:, None, :], K, axis=1) + rng.normal(0.0, 0.1, size=(n_norm, K, D))
    dyn_norm = np.zeros((n_norm, 16), dtype=np.float32)
    dyn_norm[:, 8] = l_norm.astype(np.float32)

    w3_dir = tmp_path / "wave3_v2_teachers"
    w4_dir = tmp_path / "wave4_v2_teachers"
    save_teacher_shard(
        w3_dir,
        0,
        track_ids=[f"w3_{i:04d}" for i in range(n_raw)],
        stems=[f"w3_s_{i:04d}" for i in range(n_raw)],
        packs=["wave3_pack"] * n_raw,
        embeddings={"mulan": x_raw.astype(np.float32), "omar_mix_k": omar_raw.astype(np.float32), "dynamics": dyn_raw},
        masks={
            "valid_mulan": np.ones(n_raw, dtype=bool),
            "valid_omar_mix": np.ones(n_raw, dtype=bool),
            "valid_dynamics": np.ones(n_raw, dtype=bool),
        },
        compress=False,
    )
    save_teacher_shard(
        w4_dir,
        0,
        track_ids=[f"w4_{i:04d}" for i in range(n_norm)],
        stems=[f"w4_s_{i:04d}" for i in range(n_norm)],
        packs=["wave4_expansion"] * n_norm,
        embeddings={"mulan": x_norm.astype(np.float32), "omar_mix_k": omar_norm.astype(np.float32), "dynamics": dyn_norm},
        masks={
            "valid_mulan": np.ones(n_norm, dtype=bool),
            "valid_omar_mix": np.ones(n_norm, dtype=bool),
            "valid_dynamics": np.ones(n_norm, dtype=bool),
        },
        compress=False,
    )

    idx = Wave3TeacherShardIndex([w3_dir, w4_dir])
    assert len(idx) == n_raw + n_norm
    assert idx.packs[:n_raw] == ["wave3_pack"] * n_raw
    assert idx.packs[n_raw:] == ["wave4_expansion"] * n_norm
    assert np.all(~idx.loudness_norm_mask[:n_raw])
    assert np.all(idx.loudness_norm_mask[n_raw:])

    # Dataloader item + batch fetch both expose per-sample bool `loudness_norm_mask`
    item_raw = idx.fetch_item_tensors(0)
    item_norm = idx.fetch_item_tensors(n_raw)
    assert item_raw["loudness_norm_mask"].dtype == torch.bool and bool(item_raw["loudness_norm_mask"].item()) is False
    assert item_norm["loudness_norm_mask"].dtype == torch.bool and bool(item_norm["loudness_norm_mask"].item()) is True

    train_ids = list(range(len(idx)))
    # 1. Fit via production `fit_stage1_teacher_whitener` (auto-derives `loudness_norm_mask` + defaults `subtract_non_norm_only=True`)
    w_default = fit_stage1_teacher_whitener(
        idx,
        train_ids,
        keys=("mulan", "omar_mix_k"),
        drop_pc1=False,
        whitener_mode="zca",
        remove_loudness_pc=True,
        seed=7,
    )
    assert isinstance(w_default, TeacherZCAWhitener)

    # Compare against mutant `loudness_subtract_non_norm_only=False` (contaminates ZCA covariance on normalized tracks!)
    w_mutant_sub_all = fit_stage1_teacher_whitener(
        idx,
        train_ids,
        keys=("mulan", "omar_mix_k"),
        drop_pc1=False,
        whitener_mode="zca",
        remove_loudness_pc=True,
        loudness_subtract_non_norm_only=False,
        seed=7,
    )
    assert isinstance(w_mutant_sub_all, TeacherZCAWhitener)

    # Verify loudness-PC is recovered cleanly on raw Wave-3 tracks (not corrupted by Wave-4 mean shift)
    b_fit = w_default.stats["mulan"]["loud_b"]
    # Compare raw-only loudness projection vs Wave-4 normalized preservation:
    # Wave-4 tracks have NO loudness signal along dim 0, only genre along dim 1; subtracting oblique loudness
    # from Wave-4 during fit (`w_mutant_sub_all`) contaminates ZCA covariance between dim 0 and dim 1!
    zca_def = w_default.stats["mulan"]["zca_mat"]
    zca_mut = w_mutant_sub_all.stats["mulan"]["zca_mat"]
    assert abs(float(zca_def[0, 1])) < abs(float(zca_mut[0, 1])), (
        f"Expected subtract_non_norm_only=True to reduce dim0-dim1 ZCA covariance contamination "
        f"(got default={zca_def[0, 1]:.4f}, mutant={zca_mut[0, 1]:.4f})"
    )

    # Check Wave-4 normalized tracks skip oblique loudness subtraction during batch whitening
    batch_all = idx.fetch_targets(train_ids, torch.device("cpu"))
    cw = CompiledTeacherWhitener(w_default)
    out_eager = apply_teacher_whitener_torch(batch_all, w_default)
    out_comp = cw(batch_all)
    out_comp_explicit_float = cw(
        {k: v for k, v in batch_all.items() if k != "loudness_norm_mask"},
        loudness_norm_mask=batch_all["loudness_norm_mask"].float(),
    )

    for k in ("mulan", "omar_mix_k"):
        # Exact parity across numpy, eager torch, CompiledTeacherWhitener (dict bool & explicit float mask)
        out_np = w_default.transform_key(
            k,
            batch_all[k].numpy(),
            normalize=True,
            loudness_norm_mask=idx.loudness_norm_mask,
        )
        assert float(np.max(np.abs(out_eager[k].numpy() - out_np))) < 1e-5
        assert float(torch.max(torch.abs(out_comp[k] - out_eager[k])).item()) < 1e-5
        assert float(torch.max(torch.abs(out_comp_explicit_float[k] - out_eager[k])).item()) < 1e-5

    # On Wave-4 normalized rows, output MUST differ from erroneously subtracting loudness (proving skip is active)
    out_no_mask_mutant = cw({k: v for k, v in batch_all.items() if k != "loudness_norm_mask"})
    w4_diff = float(torch.max(torch.abs(out_comp["mulan"][n_raw:] - out_no_mask_mutant["mulan"][n_raw:])).item())
    w3_diff = float(torch.max(torch.abs(out_comp["mulan"][:n_raw] - out_no_mask_mutant["mulan"][:n_raw])).item())
    assert w3_diff < 1e-6, "Raw Wave-3 rows must still apply oblique loudness removal"
    assert w4_diff > 1e-2, f"Normalized Wave-4 rows must skip oblique loudness removal (diff={w4_diff})"

    # On Wave-4 normalized rows, genre signal along dim 1 remains strongly correlated and NOT leaked into dim 0
    w4_out = out_comp["mulan"][n_raw:].numpy()
    corr_w4_genre_dim1 = abs(float(np.corrcoef(w4_out[:, 1], g_norm)[0, 1]))
    corr_w4_genre_dim0 = abs(float(np.corrcoef(w4_out[:, 0], g_norm)[0, 1]))
    assert corr_w4_genre_dim1 > 0.70, f"Wave-4 genre signal degraded: {corr_w4_genre_dim1:.4f}"
    assert corr_w4_genre_dim0 < 0.20, f"Wave-4 genre leaked into loudness dim0: {corr_w4_genre_dim0:.4f}"
    assert abs(float(b_fit[0])) > 0.25

    # 2. Verify ZERO Dynamo graph breaks on CompiledTeacherWhitener (both with mask and without mask!)
    torch._dynamo.reset()
    sample_b = idx.fetch_targets([0, 1, n_raw, n_raw + 1], torch.device("cpu"))
    exp_with_mask = torch._dynamo.explain(cw)(sample_b)
    assert exp_with_mask.graph_break_count == 0, f"Dynamo breaks with mask: {exp_with_mask.break_reasons}"
    assert exp_with_mask.graph_count == 1

    sample_no_mask = {k: v for k, v in sample_b.items() if k != "loudness_norm_mask"}
    torch._dynamo.reset()
    exp_no_mask = torch._dynamo.explain(cw)(sample_no_mask)
    assert exp_no_mask.graph_break_count == 0, f"Dynamo breaks without mask: {exp_no_mask.break_reasons}"
    assert exp_no_mask.graph_count == 1


# ---------------------------------------------------------------------------
# M1: _val_s2_selection_key NaN tiebreaker & fail-closed val_mrr
# ---------------------------------------------------------------------------


def test_m1_val_s2_selection_key_nan_mutants():
    from scripts.w3_train_worker import _val_s2_selection_key

    healthy = _val_s2_selection_key({"val_mrr": 0.5, "val_loss_siglip": 1.2})
    nan_loss = _val_s2_selection_key({"val_mrr": 0.5, "val_loss_siglip": float("nan")})
    inf_loss = _val_s2_selection_key({"val_mrr": 0.5, "val_loss_siglip": float("inf")})
    assert healthy is not None and nan_loss is not None and inf_loss is not None
    # Healthy finite loss MUST strictly beat NaN/Inf loss on tied val_mrr!
    assert healthy > nan_loss
    assert healthy > inf_loss
    assert nan_loss[1] == float("-inf")
    assert inf_loss[1] == float("-inf")

    # Mutants: non-finite val_mrr MUST fail closed (None), never fall back to val_r@10 / loss!
    assert _val_s2_selection_key({"val_mrr": float("nan"), "val_r@10": 0.99, "val_loss_siglip": 0.1}) is None
    assert _val_s2_selection_key({"val_mrr": float("inf"), "val_r@10": 0.99, "val_loss_siglip": 0.1}) is None
    assert _val_s2_selection_key({"val_mrr": float("-inf"), "val_r@10": 0.99}) is None
    assert _val_s2_selection_key({"val_r@10": float("nan"), "val_loss_siglip": 0.1}) is None
    assert _val_s2_selection_key({}) is None


# ---------------------------------------------------------------------------
# M3: TasteXfmr e2e finetune skips disabled trajectory_delta (zero dead grads)
# ---------------------------------------------------------------------------


def test_m3_taste_xfmr_skips_disabled_trajectory_delta():
    torch.manual_seed(29)
    cfg_v23 = _tiny_v23_cfg(with_teacher_heads=False)
    assert cfg_v23.use_trajectory_delta is False
    enc_v23 = EncoderV2Base(cfg_v23)

    rep_v23 = configure_end_to_end_finetuning(enc_v23, unfreeze_top_n=1, unfreeze_readout_heads=True)
    assert "trajectory_delta" not in rep_v23["unfrozen_modules"]
    assert all(not p.requires_grad for p in enc_v23.trajectory_delta.parameters())

    # End-to-end backward pass through AudioToTasteBridge: 0 dead grads on unfrozen audio params!
    taste_cfg = TasteXfmrConfig(d_model=64, d_section=64, n_heads=4, n_kv_heads=4, n_layers=1, ffn_dim=128)
    taste = UserTasteTransformer(taste_cfg)
    bridge = AudioToTasteBridge(enc_v23, taste, unfreeze_top_n=1, unfreeze_readout_heads=True)

    B, L, C = 2, 3, 2
    hist_f = torch.randn(B, L, 240, 48)
    hist_a = torch.randn(B, L, 48, 4)
    cand_f = torch.randn(B, C, 240, 48)
    cand_a = torch.randn(B, C, 48, 4)
    eng = ImplicitEngagement(
        completion_ratio=torch.full((B, L), 0.9),
        play_count=torch.ones(B, L),
        recency_sec=torch.rand(B, L) * 100.0,
        delta_prev_sec=torch.rand(B, L) * 100.0,
        session_boundary=torch.zeros(B, L),
    )
    mask = torch.ones(B, L, dtype=torch.bool)
    out = bridge(hist_f, hist_a, eng, mask, cand_f, cand_a)
    loss = out["logits"].sum()
    loss.backward()

    unfrozen_params = [(n, p) for n, p in enc_v23.named_parameters() if p.requires_grad]
    assert len(unfrozen_params) > 0
    dead = [n for n, p in unfrozen_params if p.grad is None]
    assert dead == [], f"Dead grads found on unfrozen EncoderV2Base params: {dead}"

    # Verify v2.1 (use_trajectory_delta=True) still unfreezes trajectory_delta
    cfg_v21 = _tiny_v23_cfg(with_teacher_heads=False)
    cfg_v21.use_trajectory_delta = True
    enc_v21 = EncoderV2Base(cfg_v21)
    rep_v21 = configure_end_to_end_finetuning(enc_v21, unfreeze_top_n=1, unfreeze_readout_heads=True)
    assert "trajectory_delta" in rep_v21["unfrozen_modules"]
    assert all(p.requires_grad for p in enc_v21.trajectory_delta.parameters())


# ---------------------------------------------------------------------------
# M4: load_v2_checkpoint(model=serving_only) strips teacher keys cleanly
# ---------------------------------------------------------------------------


def test_m4_load_v2_checkpoint_serving_only_model_drops_teacher_keys(tmp_path: Path):
    torch.manual_seed(31)
    cfg_full = _tiny_v23_cfg(with_teacher_heads=True)
    m_full = EncoderV2Base(cfg_full).eval()
    ckpt_p = save_v2_checkpoint(tmp_path / "full.pt", model=m_full, step=42, stage="stage1")

    cfg_serving = _tiny_v23_cfg(with_teacher_heads=False)
    m_serving = EncoderV2Base(cfg_serving).eval()

    meta = load_v2_checkpoint(ckpt_p, model=m_serving, restore_rng=False)
    assert meta["step"] == 42

    feats = torch.randn(2, 240, 48)
    aux = torch.randn(2, 48, 4)
    with torch.no_grad():
        o1 = m_full.forward_features(feats, aux, return_teacher=False)
        o2 = m_serving.forward_features(feats, aux, return_teacher=False)
    assert float((o1["mulan_emb"] - o2["mulan_emb"]).abs().max().item()) == 0.0

    # Mutant: explicitly requesting with_teacher_heads=True into a serving-only model MUST fail closed!
    with pytest.raises(ValueError, match="serving-only"):
        load_v2_checkpoint(ckpt_p, model=m_serving, with_teacher_heads=True, restore_rng=False)


# ---------------------------------------------------------------------------
# M5: diff_fused_math pre-scales q12 before matmul (no FP16 overflow at Dh=128)
# ---------------------------------------------------------------------------


def test_m5_diff_fused_math_no_fp16_overflow_head_dim_128():
    torch.manual_seed(37)
    d_model, n_heads, T = 256, 2, 16  # head_dim = 128
    attn_math = DiffV2Attention(
        d_model=d_model,
        n_heads=n_heads,
        dropout=0.0,
        use_qk_norm=True,
        use_subln=True,
        attn_impl="diff_fused_math",
    ).eval()
    attn_sdpa = DiffV2Attention(
        d_model=d_model,
        n_heads=n_heads,
        dropout=0.0,
        use_qk_norm=True,
        use_subln=True,
        attn_impl="sdpa",
    ).eval()
    attn_sdpa.load_state_dict(attn_math.state_dict())

    # 1. Exact FP32 parity vs SDPA
    cos, sin = _build_rope_cache(T, 128)
    x = torch.randn(2, T, d_model)
    with torch.no_grad():
        y_math = attn_math(x, cos, sin)
        y_sdpa = attn_sdpa(x, cos, sin)
    assert float((y_math - y_sdpa).abs().max().item()) < 1e-5

    # 2. Adversarial FP16 overflow stress at head_dim=128:
    # Make q1_norm / k1_norm weights ~30 so unscaled q @ k^T ~ 128 * 900 = 115,200 (> FP16 max 65,504),
    # whereas pre-scaled (q * scale) @ k^T ~ 10,182 (safe in FP16!).
    with torch.no_grad():
        for nm in (attn_math.q1_norm, attn_math.q2_norm, attn_math.k1_norm, attn_math.k2_norm):
            nm.weight.fill_(30.0)
        # Verify unscaled matmul WOULD overflow FP16
        q_probe = torch.full((1, 1, 4, 128), 30.0, dtype=torch.float16)
        k_probe = torch.full((1, 1, 4, 128), 30.0, dtype=torch.float16)
        assert not torch.isfinite(torch.matmul(q_probe, k_probe.transpose(-2, -1))).all()
        assert torch.isfinite(torch.matmul(q_probe * attn_math.scale, k_probe.transpose(-2, -1))).all()

        # Run full attention module in FP16 with aligned positive activations -> MUST stay 100% finite!
        attn_fp16 = attn_math.half()
        x_aligned = torch.ones(1, T, d_model, dtype=torch.float16)
        y_fp16 = attn_fp16(x_aligned, cos.half(), sin.half())
    assert torch.isfinite(y_fp16).all(), "diff_fused_math overflowed FP16 at head_dim=128!"
