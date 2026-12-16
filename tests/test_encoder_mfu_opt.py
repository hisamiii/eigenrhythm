"""Unit, numerical parity, backward-compat, and adversarial mutant tests for encoder_v2 MFU optimizations."""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eigenrhythm.encoder_v1.model import AttentiveStatsPool, PerHeadLayerWeighting, _build_rope_cache
from eigenrhythm.encoder_v2 import (
    EncoderV2Base,
    EncoderV2BaseConfig,
    EncoderV2Stage1Loss,
    Stage1LoudnessEQAugment,
    compute_upper_seq_len,
    estimate_encoder_v2_base_step_flops,
    load_v2_checkpoint,
    sample_token_drop_indices,
    save_v2_checkpoint,
)
from eigenrhythm.encoder_v2.backbone import DiffV2Attention, apply_rope_indexed
from w3_train_worker import (
    AsyncHFCheckpointUploader,
    TrainV2Config,
    _train_cfg_from_args,
    get_gpu_peak_tflops,
    parse_args,
    select_prunable_hf_step_ckpts,
)


def _tiny_v2_cfg(*, v22: bool = True, dropout: float = 0.0, **overrides) -> EncoderV2BaseConfig:
    base = dict(
        d_model=64,
        n_early_layers=1,
        n_layers=4,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        readout_heads=4,
        stem_c2d=8,
        stem_c_aux=16,
        dropout=dropout,
        drop_ratio=0.60,
        with_teacher_heads=True,
        with_acoustic_mrl_head=v22,
        cf_side_adapter=v22,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=32,
        cf_side_adapter_ffn_dim=64,
        cf_side_adapter_fusion_dim=64,
        isolate_dynamics_trunk=v22,
        use_subln=v22,
        contiguous_energy_bands=v22,
        use_trajectory_delta=not v22,
        cf_per_group_norm=True if v22 else None,
    )
    base.update(overrides)
    return EncoderV2BaseConfig(**base)


# ---------------------------------------------------------------------------
# 1. Async HF Checkpoint Uploader Tests
# ---------------------------------------------------------------------------


def test_async_hf_uploader_atomic_staging_and_clean_drain(tmp_path: Path):
    """Mutating source file right after submit() must NOT corrupt the staged snapshot uploaded in background."""
    uploaded_payloads: dict[str, bytes] = {}
    gate = threading.Event()
    started = threading.Event()

    def _fake_upload(path, hf_repo, hf_ckpt_prefix, *, version=None, remote_name=None):
        started.set()
        gate.wait(timeout=5.0)
        name = remote_name or Path(path).name
        uploaded_payloads[name] = Path(path).read_bytes()
        return f"{hf_ckpt_prefix}/{name}"

    src = tmp_path / "stage2_best.pt"
    src.write_bytes(b"snapshot-v1-bytes")

    staging_dir = tmp_path / ".staging"
    with AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        staging_dir=staging_dir,
        max_in_flight=1,
        upload_fn=_fake_upload,
    ) as up:
        remote = up.submit(src)
        assert remote == "wave3_v22_checkpoints/stage2_best.pt"
        assert started.wait(timeout=3.0)
        # Atomically replace source file while upload is still in flight (mimics save_v2_checkpoint)
        tmp_rep = tmp_path / "stage2_best.pt.tmp"
        tmp_rep.write_bytes(b"snapshot-v2-OVERWRITTEN")
        tmp_rep.replace(src)
        gate.set()

    assert uploaded_payloads == {"stage2_best.pt": b"snapshot-v1-bytes"}
    # Staging directory must have zero leftover staging files
    assert not list(staging_dir.glob("*")) if staging_dir.exists() else True


def test_async_hf_uploader_backpressure_max_one_in_flight(tmp_path: Path):
    """Verify bounded backpressure: max_in_flight=1 never allows 2 concurrent uploads."""
    active = 0
    max_active = 0
    lock = threading.Lock()
    first_started = threading.Event()
    release_first = threading.Event()

    def _slow_upload(path, hf_repo, hf_ckpt_prefix, *, version=None, remote_name=None):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        name = remote_name or Path(path).name
        if name == "stage1_step_001000.pt":
            first_started.set()
            release_first.wait(timeout=5.0)
        time.sleep(0.02)
        with lock:
            active -= 1
        return f"{hf_ckpt_prefix}/{name}"

    f1 = tmp_path / "stage1_step_001000.pt"
    f2 = tmp_path / "stage1_step_002000.pt"
    f1.write_bytes(b"ckpt1")
    f2.write_bytes(b"ckpt2")

    up = AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        max_in_flight=1,
        upload_fn=_slow_upload,
    )
    t0 = time.perf_counter()
    up.submit(f1, is_step_ckpt=True)
    # First submit returns immediately (non-blocking)
    assert (time.perf_counter() - t0) < 0.5
    assert first_started.wait(timeout=3.0)

    # Release first upload after 0.15s from another thread; second submit must block until slot frees
    def _delayed_release():
        time.sleep(0.15)
        release_first.set()

    rel_t = threading.Thread(target=_delayed_release, daemon=True)
    rel_t.start()
    t1 = time.perf_counter()
    up.submit(f2, is_step_ckpt=True)
    blocked_s = time.perf_counter() - t1
    completed = up.close(raise_on_error=True)
    rel_t.join(timeout=2.0)

    assert max_active == 1, f"Backpressure violated: max_active={max_active}"
    assert blocked_s >= 0.10, f"Second submit should have waited for in-flight upload, took {blocked_s:.3f}s"
    assert len(completed) == 2


def test_async_hf_uploader_error_propagation_fail_closed(tmp_path: Path):
    """Background upload failure MUST propagate explicitly on wait()/close()/next submit()."""

    def _failing_upload(path, hf_repo, hf_ckpt_prefix, *, version=None, remote_name=None):
        raise ConnectionError("simulated HF 503")

    f1 = tmp_path / "stage1_step_001000.pt"
    f2 = tmp_path / "stage1_step_002000.pt"
    f1.write_bytes(b"a")
    f2.write_bytes(b"b")

    up = AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        upload_fn=_failing_upload,
    )
    up.submit(f1, is_step_ckpt=True)
    with pytest.raises(RuntimeError, match="Async HF checkpoint upload failed"):
        up.wait(raise_on_error=True)
    with pytest.raises(RuntimeError, match="Async HF checkpoint upload failed"):
        up.submit(f2, is_step_ckpt=True)
    with pytest.raises(RuntimeError, match="Async HF checkpoint upload failed"):
        up.close(raise_on_error=True)


def test_async_hf_uploader_namespace_guard_and_step_ckpt_pruning(tmp_path: Path):
    """Fail-closed namespace isolation on init + bounded local step checkpoint disk cleanup."""
    with pytest.raises(ValueError, match="Namespace isolation violation"):
        AsyncHFCheckpointUploader(
            hf_repo="hisamiii/eigenrhythm-cache",
            hf_ckpt_prefix="wave3_v2_checkpoints",
            version="v2.2",
        )

    def _ok_upload(path, hf_repo, hf_ckpt_prefix, *, version=None, remote_name=None):
        return f"{hf_ckpt_prefix}/{remote_name or Path(path).name}"

    files = [tmp_path / f"stage1_step_{s:06d}.pt" for s in (1000, 2000, 3000)]
    for f in files:
        f.write_bytes(b"step-ckpt")
    final_f = tmp_path / "stage1_final.pt"
    final_f.write_bytes(b"final-ckpt")

    with AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        keep_local_step_ckpts=2,
        upload_fn=_ok_upload,
    ) as up:
        for f in files:
            up.submit(f, is_step_ckpt=True)
        up.submit(final_f, is_step_ckpt=False)

    # Oldest step ckpt pruned; 2 newest step ckpts + final ckpt preserved
    assert not files[0].exists()
    assert files[1].exists()
    assert files[2].exists()
    assert final_f.exists()


# ---------------------------------------------------------------------------
# 2. Numerical Parity & Adversarial Mutant Tests
# ---------------------------------------------------------------------------


def test_diffv2_attention_and_layer_weighting_exact_parity():
    """Verify optimized DiffV2Attention, PerHeadLayerWeighting, and AttentiveStatsPool parity."""
    torch.manual_seed(11)
    B, T, D, H = 3, 24, 64, 4
    attn = DiffV2Attention(D, H, dropout=0.0, use_qk_norm=True, use_subln=True).eval()
    x = torch.randn(B, T, D)
    cos, sin = _build_rope_cache(64, D // H)

    # Reference explicit math (separate Q1/Q2/K1/K2 RoPE + explicit attention weights)
    with torch.no_grad():
        q1, q2 = attn.q_proj(x).chunk(2, dim=-1)
        k1, k2 = attn.k_proj(x).chunk(2, dim=-1)
        v = attn.v_proj(x).reshape(B, T, H, D // H).transpose(1, 2)
        q1 = apply_rope_indexed(attn.q1_norm(q1.reshape(B, T, H, D // H).transpose(1, 2)), cos, sin, None)
        q2 = apply_rope_indexed(attn.q2_norm(q2.reshape(B, T, H, D // H).transpose(1, 2)), cos, sin, None)
        k1 = apply_rope_indexed(attn.k1_norm(k1.reshape(B, T, H, D // H).transpose(1, 2)), cos, sin, None)
        k2 = apply_rope_indexed(attn.k2_norm(k2.reshape(B, T, H, D // H).transpose(1, 2)), cos, sin, None)
        lam = torch.sigmoid(attn.lambda_proj(x)).transpose(1, 2).unsqueeze(-1)
        a1 = torch.softmax(torch.matmul(q1, k1.transpose(-2, -1)) * attn.scale, dim=-1)
        a2 = torch.softmax(torch.matmul(q2, k2.transpose(-2, -1)) * attn.scale, dim=-1)
        ref = attn.out_proj(attn.subln(torch.matmul(a1 - lam * a2, v)).transpose(1, 2).reshape(B, T, D))

        got = attn(x, cos[:, :, :T, :], sin[:, :, :T, :], None)
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # PerHeadLayerWeighting: fp32 exact + bf16 stays in bf16 (zero silent fp32 upcast!)
    lw = PerHeadLayerWeighting(6)
    with torch.no_grad():
        lw.logits.copy_(torch.linspace(-1.0, 1.0, 6))
    stacked_fp32 = torch.randn(B, 6, T, D, dtype=torch.float32)
    ref_lw = (stacked_fp32 * torch.softmax(lw.logits, dim=0).view(1, 6, 1, 1)).sum(dim=1)
    assert torch.allclose(lw(stacked_fp32), ref_lw, atol=1e-6)

    stacked_bf16 = stacked_fp32.bfloat16()
    got_bf16 = lw(stacked_bf16)
    assert got_bf16.dtype == torch.bfloat16, f"Expected bf16 output, got {got_bf16.dtype}"
    cos_lw = F.cosine_similarity(got_bf16.float().reshape(-1), ref_lw.reshape(-1), dim=0).item()
    assert cos_lw >= 0.9999

    # AttentiveStatsPool: fp32 exact, bf16 tight parity, fp16 extreme outlier (V12-01) finite!
    pool = AttentiveStatsPool(D).eval()
    with torch.no_grad():
        p_fp32 = pool(x)
        pool_bf16 = AttentiveStatsPool(D).eval().bfloat16()
        pool_bf16.load_state_dict({k: v.bfloat16() for k, v in pool.state_dict().items()})
        p_bf16 = pool_bf16(x.bfloat16())
        assert p_bf16.dtype == torch.bfloat16 and torch.isfinite(p_bf16).all()
        cos_pool = F.cosine_similarity(p_bf16.float().reshape(-1), p_fp32.reshape(-1), dim=0).item()
        assert cos_pool >= 0.9999

        pool_fp16 = AttentiveStatsPool(D).eval().half()
        x16 = torch.randn(2, 16, D, dtype=torch.float16) * 0.5
        x16[0, 3, 5] = torch.tensor(300.0, dtype=torch.float16)
        p16 = pool_fp16(x16)
        assert p16.dtype == torch.float16 and torch.isfinite(p16).all()


def test_selective_grad_checkpoint_exact_parity_and_finite_grads():
    """Selective layer-wise grad checkpointing (`every=2`) must match `gc=0` outputs & gradients."""
    torch.manual_seed(21)
    cfg0 = _tiny_v2_cfg(v22=True, dropout=0.0, drop_ratio=0.0, grad_checkpoint=False)
    m0 = EncoderV2Base(cfg0).train()
    m2 = EncoderV2Base(_tiny_v2_cfg(v22=True, dropout=0.0, drop_ratio=0.0, grad_checkpoint=True, grad_checkpoint_every=2)).train()
    m2.load_state_dict(m0.state_dict(), strict=True)

    feats = torch.randn(2, 240, 144)
    aux = torch.randn(2, 144, 4)

    o0 = m0.forward_features(feats, aux, return_teacher=True, include_cf=False)
    o2 = m2.forward_features(feats, aux, return_teacher=True, include_cf=False)
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "dynamics_16", "acoustic_mrl_emb"):
        assert torch.allclose(o0[k], o2[k], atol=1e-5, rtol=1e-5), f"Mismatch in {k}"

    l0 = o0["mulan_emb"].pow(2).mean() + o0["stream_compact"].pow(2).mean() + o0["dynamics_16"].pow(2).mean()
    l2 = o2["mulan_emb"].pow(2).mean() + o2["stream_compact"].pow(2).mean() + o2["dynamics_16"].pow(2).mean()
    l0.backward()
    l2.backward()

    checked = 0
    for (n0, p0), (n2, p2) in zip(m0.named_parameters(), m2.named_parameters()):
        assert n0 == n2
        if p0.grad is not None:
            assert p2.grad is not None and torch.isfinite(p2.grad).all(), f"Bad grad on {n0}"
            assert torch.allclose(p0.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {n0}"
            checked += 1
    assert checked > 20


def test_adversarial_nan_inf_and_noise_mutants():
    """Adversarial mutant check: NaN/Inf inputs MUST propagate non-finite (never silently mask to 0/PASS)."""
    torch.manual_seed(33)
    m = EncoderV2Base(_tiny_v2_cfg(v22=True, dropout=0.0, drop_ratio=0.0)).train()
    feats = torch.randn(2, 240, 144)
    aux = torch.randn(2, 144, 4)

    feats_nan = feats.clone()
    feats_nan[0, 5, 10] = float("nan")
    out_nan = m.forward_features(feats_nan, aux, return_teacher=True, include_cf=False)
    assert not torch.isfinite(out_nan["mulan_emb"]).all(), "NaN input must not silently collapse to finite output"

    feats_inf = feats.clone()
    feats_inf[1, 2, 3] = float("inf")
    out_inf = m.forward_features(feats_inf, aux, return_teacher=True, include_cf=False)
    assert not torch.isfinite(out_inf["mulan_emb"]).all(), "Inf input must not silently collapse to finite output"

    # Stage1LoudnessEQAugment preserves bf16 dtype and mono zero-gate
    aug = Stage1LoudnessEQAugment()
    f_bf16 = torch.randn(4, 240, 144, dtype=torch.bfloat16)
    f_bf16[:, 96:144, :] = 0.0  # strict mono
    a_bf16 = torch.randn(4, 144, 4, dtype=torch.bfloat16)
    f_out, a_out, _, _ = aug(f_bf16, a_bf16, None)
    assert f_out.dtype == torch.bfloat16 and a_out.dtype == torch.bfloat16
    assert torch.isfinite(f_out).all()
    assert float(f_out[:, 96:144, :].abs().max()) == 0.0, "Mono side_mel zero-gate broken under bf16 aug!"


# ---------------------------------------------------------------------------
# 3. Checkpoint & Architecture Backward Compatibility (v2.1 & v2.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v22", [False, True])
def test_v21_and_v22_checkpoint_backward_compat_and_strict_load(tmp_path: Path, v22: bool):
    """Legacy v2.1/v2.2 config dicts & state_dicts must load strictly with zero unexpected/missing keys."""
    cfg = _tiny_v2_cfg(v22=v22, dropout=0.0)
    # Simulate legacy checkpoint config dict missing new optimization fields
    legacy_dict = cfg.to_dict()
    for new_key in ("grad_checkpoint_every", "grad_checkpoint_early", "mxu_align_tokens"):
        legacy_dict.pop(new_key, None)
    restored_cfg = EncoderV2BaseConfig.from_dict(legacy_dict)
    assert restored_cfg.grad_checkpoint_every == 1
    assert restored_cfg.grad_checkpoint_early is True
    assert restored_cfg.mxu_align_tokens == 0

    m1 = EncoderV2Base(restored_cfg)
    # Non-persistent bf16 RoPE caches MUST NOT pollute state_dict
    sd = m1.state_dict()
    assert "rope_cos_bf16" not in sd and "rope_sin_bf16" not in sd
    assert "rope_cos" not in sd and "rope_sin" not in sd

    opt = torch.optim.AdamW(m1.parameters(), lr=1e-4)
    crit = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5 if v22 else 0.0)
    ckpt_p = tmp_path / f"compat_{'v22' if v22 else 'v21'}.pt"
    save_v2_checkpoint(ckpt_p, model=m1, optimizer=opt, criterion=crit, step=10, stage="stage1")

    m2 = EncoderV2Base(restored_cfg)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-4)
    crit2 = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5 if v22 else 0.0)
    meta = load_v2_checkpoint(ckpt_p, model=m2, optimizer=opt2, criterion=crit2, restore_rng=False)
    assert meta["step"] == 10
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), f"Weight mismatch after round-trip on {k}"


# ---------------------------------------------------------------------------
# 4. MXU-128 Token Alignment & Honest FLOPs / Peak TFLOPS Accounting
# ---------------------------------------------------------------------------


def test_mxu_128_token_alignment_and_unmasked_tail():
    """Verify exact 128-token alignment when mxu_align_tokens=128 and 240 tokens when dr=0.00."""
    # Without alignment: dr=0.60 -> 96, dr=0.4667 -> 126 (stratified K=6), dr=0.00 -> 240
    assert compute_upper_seq_len(240, 0.60, stratified_segment_drop=True, temporal_k=6, mxu_align_tokens=0) == 96
    assert compute_upper_seq_len(240, 0.4667, stratified_segment_drop=True, temporal_k=6, mxu_align_tokens=0) == 126
    assert compute_upper_seq_len(240, 0.00, stratified_segment_drop=True, temporal_k=6, mxu_align_tokens=0) == 240

    # With MXU-128 alignment: dr=0.4667 & dr=0.60 -> exact 128; dr=0.00 -> exact 240
    assert compute_upper_seq_len(240, 0.4667, stratified_segment_drop=True, temporal_k=6, mxu_align_tokens=128) == 128
    assert compute_upper_seq_len(240, 0.60, stratified_segment_drop=True, temporal_k=6, mxu_align_tokens=128) == 128
    assert compute_upper_seq_len(240, 0.00, stratified_segment_drop=True, temporal_k=6, mxu_align_tokens=128) == 240

    g = torch.Generator().manual_seed(5)
    pos = sample_token_drop_indices(4, 240, 0.4667, n_segments=6, align_to=128, generator=g)
    assert pos.shape == (4, 128)
    assert int(pos.min()) >= 0 and int(pos.max()) < 240
    # Strictly ascending unique indices per batch element
    assert bool((pos[:, 1:] > pos[:, :-1]).all())

    # End-to-end forward pass on EncoderV2Base with mxu_align_tokens=128
    m = EncoderV2Base(_tiny_v2_cfg(v22=True, drop_ratio=0.4667, mxu_align_tokens=128)).train()
    feats = torch.randn(2, 240, 1440)
    aux = torch.randn(2, 1440, 4)
    out = m.forward_features(feats, aux, return_teacher=True, include_cf=False)
    assert out["stream_compact"].shape == (2, 5, 6, 256)
    assert out["mulan_emb"].shape == (2, 512)
    assert torch.isfinite(out["mulan_emb"]).all()


def test_flops_estimator_separates_model_vs_recompute_and_radeon_peak():
    """Honest FLOPs accounting: model FLOPs invariant to gc; hardware FLOPs add exact recompute."""
    cfg_gc0 = EncoderV2BaseConfig.v22_base(drop_ratio=0.0)
    cfg_gc2 = EncoderV2BaseConfig.v22_base(drop_ratio=0.0)
    cfg_gc2.grad_checkpoint = True
    cfg_gc2.grad_checkpoint_every = 2
    cfg_gc1 = EncoderV2BaseConfig.v22_base(drop_ratio=0.0)
    cfg_gc1.grad_checkpoint = True
    cfg_gc1.grad_checkpoint_every = 1

    m0 = estimate_encoder_v2_base_step_flops(cfg_gc0, 48, active_drop_ratio=0.0, include_grad_checkpoint_recompute=False)
    m2 = estimate_encoder_v2_base_step_flops(cfg_gc2, 48, active_drop_ratio=0.0, include_grad_checkpoint_recompute=False)
    m1 = estimate_encoder_v2_base_step_flops(cfg_gc1, 48, active_drop_ratio=0.0, include_grad_checkpoint_recompute=False)
    assert math.isclose(m0, m2, rel_tol=1e-9) and math.isclose(m0, m1, rel_tol=1e-9)

    hw0 = estimate_encoder_v2_base_step_flops(cfg_gc0, 48, active_drop_ratio=0.0, include_grad_checkpoint_recompute=True)
    hw2 = estimate_encoder_v2_base_step_flops(cfg_gc2, 48, active_drop_ratio=0.0, include_grad_checkpoint_recompute=True)
    hw1 = estimate_encoder_v2_base_step_flops(cfg_gc1, 48, active_drop_ratio=0.0, include_grad_checkpoint_recompute=True)
    assert math.isclose(hw0, m0, rel_tol=1e-9)
    assert m0 < hw2 < hw1

    # MXU-128 aligned FLOPs > unaligned dr=0.4667 (128 vs 126 tokens)
    cfg_unaligned = EncoderV2BaseConfig.v22_base(drop_ratio=0.4667)
    cfg_mxu128 = EncoderV2BaseConfig.v22_base(drop_ratio=0.4667)
    cfg_mxu128.mxu_align_tokens = 128
    f_126 = estimate_encoder_v2_base_step_flops(cfg_unaligned, 48, active_drop_ratio=0.4667)
    f_128 = estimate_encoder_v2_base_step_flops(cfg_mxu128, 48, active_drop_ratio=0.4667)
    assert f_128 > f_126

    # Radeon 8060S peak TFLOPS no longer falls back to 0.5 CPU
    assert math.isclose(get_gpu_peak_tflops("Radeon 8060S Graphics"), 59.392, rel_tol=1e-6)
    assert math.isclose(get_gpu_peak_tflops("TPU v5e-1"), 197.0, rel_tol=1e-6)
    assert math.isclose(get_gpu_peak_tflops("TPU v6e-1"), 918.0, rel_tol=1e-6)

    # TrainV2Config defaults include async HF push, remote pruning & selective gc/mxu fields
    tcfg = TrainV2Config.v22_defaults()
    assert tcfg.async_hf_push is True
    assert tcfg.keep_local_step_ckpts == 2
    assert tcfg.keep_hf_step_ckpts == 2
    assert tcfg.purge_hf_lfs_history is False
    assert tcfg.grad_checkpoint_every == 1
    assert tcfg.mxu_align_tokens == 0

    cli_cfg = _train_cfg_from_args(parse_args(["--version", "v2.2", "--keep-hf-step-ckpts", "3", "--purge-hf-lfs-history"]))
    assert cli_cfg.keep_hf_step_ckpts == 3
    assert cli_cfg.purge_hf_lfs_history is True


# ---------------------------------------------------------------------------
# 5. Bounded Remote HF Step-Checkpoint Pruning Safety Tests (Strictly Mocked)
# ---------------------------------------------------------------------------


def test_select_prunable_hf_step_ckpts_strict_safety_boundaries():
    """Never touch *_final.pt, *_best.pt, *.npz, *.json, subdirs, other stages, or other prefixes."""
    mixed_paths = [
        "wave3_v22_checkpoints/stage1_step_001000.pt",
        "wave3_v22_checkpoints/stage1_step_002000.pt",
        "wave3_v22_checkpoints/stage1_step_003000.pt",
        "wave3_v22_checkpoints/stage1_step_004000.pt",
        "wave3_v22_checkpoints/stage2_step_001000.pt",
        "wave3_v22_checkpoints/stage1_final.pt",
        "wave3_v22_checkpoints/stage2_final.pt",
        "wave3_v22_checkpoints/stage2_best.pt",
        "wave3_v22_checkpoints/stage1_teacher_whitener.npz",
        "wave3_v22_checkpoints/preflight_report.json",
        "wave3_v22_checkpoints/training_metrics.json",
        "wave3_v22_checkpoints/stage1_step_000500.pt.bak",
        "wave3_v22_checkpoints/nested/stage1_step_000500.pt",
        "wave3_v22_checkpoints_backup/stage1_step_000500.pt",
        "wave3_v2_checkpoints/stage1_step_000500.pt",
    ]
    pruned = select_prunable_hf_step_ckpts(
        mixed_paths,
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        stage_prefix="stage1_step_",
        keep_count=2,
        just_uploaded_remote="wave3_v22_checkpoints/stage1_step_004000.pt",
    )
    assert pruned == [
        "wave3_v22_checkpoints/stage1_step_001000.pt",
        "wave3_v22_checkpoints/stage1_step_002000.pt",
    ]

    # keep_count=0 disables pruning completely
    assert (
        select_prunable_hf_step_ckpts(
            mixed_paths,
            hf_ckpt_prefix="wave3_v22_checkpoints",
            version="v2.2",
            stage_prefix="stage1_step_",
            keep_count=0,
            just_uploaded_remote="wave3_v22_checkpoints/stage1_step_004000.pt",
        )
        == []
    )

    # Defense-in-depth: never prune the just-uploaded checkpoint even if older than existing steps
    pruned_out_of_order = select_prunable_hf_step_ckpts(
        mixed_paths,
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        stage_prefix="stage1_step_",
        keep_count=2,
        just_uploaded_remote="wave3_v22_checkpoints/stage1_step_001000.pt",
    )
    assert "wave3_v22_checkpoints/stage1_step_001000.pt" not in pruned_out_of_order

    # Namespace isolation violation still fails closed
    with pytest.raises(ValueError, match="Namespace isolation violation"):
        select_prunable_hf_step_ckpts(
            mixed_paths,
            hf_ckpt_prefix="wave3_v2_checkpoints",
            version="v2.2",
            stage_prefix="stage1_step_",
            keep_count=2,
        )


def test_async_hf_uploader_remote_prune_after_upload_and_disabled_mode(tmp_path: Path):
    """Prunes older remote step ckpts ONLY after upload succeeds; respects keep_hf_step_ckpts=0."""
    from types import SimpleNamespace

    remote_tree: set[str] = {
        # Pre-existing resumed-session checkpoints + protected artifacts
        "wave3_v22_checkpoints/stage1_step_001000.pt",
        "wave3_v22_checkpoints/stage1_step_002000.pt",
        "wave3_v22_checkpoints/stage1_final.pt",
        "wave3_v22_checkpoints/stage2_best.pt",
        "wave3_v22_checkpoints/stage1_teacher_whitener.npz",
        "wave3_v22_checkpoints/training_metrics.json",
        "wave3_v2_checkpoints/stage1_step_000500.pt",
    }
    events: list[tuple[str, str]] = []

    class _FakeHfApi:
        def list_repo_tree(self, *, repo_id, path_in_repo, recursive=False, repo_type=None):
            assert repo_type == "dataset" and recursive is False
            events.append(("list", path_in_repo))
            return [SimpleNamespace(path=p) for p in sorted(remote_tree) if p.startswith(f"{path_in_repo}/")]

        def delete_file(self, *, path_in_repo, repo_id, repo_type=None, commit_message=None):
            assert repo_type == "dataset"
            events.append(("delete", path_in_repo))
            remote_tree.discard(path_in_repo)

        def list_lfs_files(self, repo_id, *, repo_type=None):
            raise AssertionError("list_lfs_files must NOT be called when purge_hf_lfs_history=False")

        def permanently_delete_lfs_files(self, repo_id, lfs_files, *, rewrite_history=True, repo_type=None):
            raise AssertionError("permanently_delete_lfs_files must NOT be called when purge_hf_lfs_history=False")

    def _upload_ok(path, hf_repo, hf_ckpt_prefix, *, version=None, remote_name=None):
        remote = f"{hf_ckpt_prefix}/{remote_name or Path(path).name}"
        events.append(("upload", remote))
        remote_tree.add(remote)
        return remote

    f3 = tmp_path / "stage1_step_003000.pt"
    f4 = tmp_path / "stage1_step_004000.pt"
    f_final = tmp_path / "stage1_final.pt"
    for f in (f3, f4, f_final):
        f.write_bytes(b"ckpt")

    with AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        keep_local_step_ckpts=0,
        keep_hf_step_ckpts=2,
        purge_hf_lfs_history=False,
        upload_fn=_upload_ok,
        hf_api=_FakeHfApi(),
    ) as up:
        up.submit(f3, is_step_ckpt=True)
        up.wait(raise_on_error=True)
        # Upload of 003000 MUST precede delete of 001000
        assert events.index(("upload", "wave3_v22_checkpoints/stage1_step_003000.pt")) < events.index(
            ("delete", "wave3_v22_checkpoints/stage1_step_001000.pt")
        )
        assert "wave3_v22_checkpoints/stage1_step_001000.pt" not in remote_tree
        assert "wave3_v22_checkpoints/stage1_step_002000.pt" in remote_tree
        assert "wave3_v22_checkpoints/stage1_step_003000.pt" in remote_tree

        up.submit(f4, is_step_ckpt=True)
        up.submit(f_final, is_step_ckpt=False)

    assert "wave3_v22_checkpoints/stage1_step_002000.pt" not in remote_tree
    assert "wave3_v22_checkpoints/stage1_step_003000.pt" in remote_tree
    assert "wave3_v22_checkpoints/stage1_step_004000.pt" in remote_tree
    # Protected files & cross-prefix files MUST remain untouched
    for protected in (
        "wave3_v22_checkpoints/stage1_final.pt",
        "wave3_v22_checkpoints/stage2_best.pt",
        "wave3_v22_checkpoints/stage1_teacher_whitener.npz",
        "wave3_v22_checkpoints/training_metrics.json",
        "wave3_v2_checkpoints/stage1_step_000500.pt",
    ):
        assert protected in remote_tree

    # keep_hf_step_ckpts=0 must NEVER list or delete
    events.clear()
    f5 = tmp_path / "stage1_step_005000.pt"
    f5.write_bytes(b"ckpt5")
    with AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        keep_hf_step_ckpts=0,
        upload_fn=_upload_ok,
        hf_api=_FakeHfApi(),
    ) as up0:
        up0.submit(f5, is_step_ckpt=True)
    assert not any(ev[0] in ("list", "delete") for ev in events)

    # Failed upload must NEVER trigger remote deletes
    events.clear()

    def _upload_fail(*args, **kwargs):
        raise ConnectionError("HF timeout")

    f6 = tmp_path / "stage1_step_006000.pt"
    f6.write_bytes(b"ckpt6")
    up_fail = AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        keep_hf_step_ckpts=2,
        upload_fn=_upload_fail,
        hf_api=_FakeHfApi(),
    )
    up_fail.submit(f6, is_step_ckpt=True)
    with pytest.raises(RuntimeError, match="Async HF checkpoint upload failed"):
        up_fail.close(raise_on_error=True)
    assert not any(ev[0] == "delete" for ev in events)


def test_async_hf_uploader_remote_delete_error_graceful_and_optin_lfs_purge(tmp_path: Path):
    """Remote 404/network delete errors warn without crashing; opt-in LFS purge targets ONLY pruned step ckpts."""
    from types import SimpleNamespace

    remote_tree = [
        "wave3_v22_checkpoints/stage1_step_001000.pt",
        "wave3_v22_checkpoints/stage1_step_002000.pt",
        "wave3_v22_checkpoints/stage1_step_003000.pt",
        "wave3_v22_checkpoints/stage1_final.pt",
        "wave3_pack/shard_00.tar",
    ]
    deleted_calls: list[str] = []
    purged_lfs_names: list[str] = []

    class _FlakyDeleteAndLfsApi:
        def list_repo_tree(self, *, repo_id, path_in_repo, recursive=False, repo_type=None):
            return [SimpleNamespace(path=p) for p in remote_tree if p.startswith(f"{path_in_repo}/")]

        def delete_file(self, *, path_in_repo, repo_id, repo_type=None, commit_message=None):
            deleted_calls.append(path_in_repo)
            if path_in_repo.endswith("stage1_step_001000.pt"):
                raise RuntimeError("404 Not Found: already deleted")

        def list_lfs_files(self, repo_id, *, repo_type=None):
            assert repo_type == "dataset"
            return [
                SimpleNamespace(filename=p, size=1_000_000)
                for p in (
                    "wave3_v22_checkpoints/stage1_step_001000.pt",
                    "wave3_v22_checkpoints/stage1_step_002000.pt",
                    "wave3_v22_checkpoints/stage1_step_003000.pt",
                    "wave3_v22_checkpoints/stage1_step_004000.pt",
                    "wave3_v22_checkpoints/stage1_final.pt",
                    "wave3_pack/shard_00.tar",
                )
            ]

        def permanently_delete_lfs_files(self, repo_id, lfs_files, *, rewrite_history=True, repo_type=None):
            assert rewrite_history is True and repo_type == "dataset"
            for lf in lfs_files:
                purged_lfs_names.append(lf.filename)

    def _upload_ok(path, hf_repo, hf_ckpt_prefix, *, version=None, remote_name=None):
        return f"{hf_ckpt_prefix}/{remote_name or Path(path).name}"

    f4 = tmp_path / "stage1_step_004000.pt"
    f4.write_bytes(b"ckpt4")

    # Even though 001000 raises 404, 002000 still deletes cleanly and training does NOT crash!
    with AsyncHFCheckpointUploader(
        hf_repo="hisamiii/eigenrhythm-cache",
        hf_ckpt_prefix="wave3_v22_checkpoints",
        version="v2.2",
        keep_hf_step_ckpts=2,
        purge_hf_lfs_history=True,
        upload_fn=_upload_ok,
        hf_api=_FlakyDeleteAndLfsApi(),
    ) as up:
        up.submit(f4, is_step_ckpt=True)

    assert deleted_calls == [
        "wave3_v22_checkpoints/stage1_step_001000.pt",
        "wave3_v22_checkpoints/stage1_step_002000.pt",
    ]
    # Only the successfully deleted step ckpt (002000) has its LFS blob purged; never final/pack/kept ckpts!
    assert purged_lfs_names == ["wave3_v22_checkpoints/stage1_step_002000.pt"]


# ---------------------------------------------------------------------------
# 6. Adversarial Gate Regressions: fp16 Autocast V12-01, bf16 LayerWeighting,
#    and try/finally Uploader Cleanup on Exception
# ---------------------------------------------------------------------------


def _autocast_test_devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("dev", _autocast_test_devices())
def test_v12_01_attentive_stats_pool_and_encoder_v2_fp16_autocast_no_overflow(dev: str):
    """V12-01 regression: fp16 autocast MUST NOT downcast AttentiveStatsPool variance to fp16."""
    if dev == "cuda" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False
    torch.manual_seed(101)

    # (a) Standalone AttentiveStatsPool(64) with x[0, 3, 5] = 400.0 (both fp32 & fp16 inputs!)
    pool = AttentiveStatsPool(64).to(dev).train()
    for inp_dtype in (torch.float32, torch.float16):
        pool.zero_grad(set_to_none=True)
        x = (torch.randn(2, 16, 64, device=dev, dtype=inp_dtype) * 0.5).detach()
        x[0, 3, 5] = 400.0
        x.requires_grad_(True)
        with torch.amp.autocast(device_type=dev, dtype=torch.float16):
            out = pool(x)
            loss = out.float().pow(2).mean()
        assert torch.isfinite(out).all(), f"{dev}/{inp_dtype}: AttentiveStatsPool overflowed under fp16 autocast"
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), f"{dev}/{inp_dtype}: non-finite input grad"
        for name, p in pool.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"{dev}/{inp_dtype}: non-finite param grad on {name}"

    # (b) Full EncoderV2Base under fp16 autocast with head_norms["mulan"].weight = 300.0
    m = EncoderV2Base(_tiny_v2_cfg(v22=True, dropout=0.0, drop_ratio=0.0)).to(dev).eval()
    with torch.no_grad():
        m.head_norms["mulan"].weight.fill_(300.0)
    feats = torch.randn(2, 240, 144, device=dev)
    aux = torch.randn(2, 144, 4, device=dev)
    with torch.no_grad(), torch.amp.autocast(device_type=dev, dtype=torch.float16):
        outs = m.forward_features(feats, aux, return_teacher=True, include_cf=False)
    for k, v in outs.items():
        if torch.is_tensor(v):
            assert torch.isfinite(v).all(), f"{dev}: EncoderV2Base fp16 autocast produced NaN/Inf in {k}"


@pytest.mark.parametrize("dev", _autocast_test_devices())
def test_per_head_layer_weighting_stays_bf16_under_bf16_autocast(dev: str):
    """PerHeadLayerWeighting must NOT silently promote bf16 -> fp32 under torch.amp.autocast(bfloat16)."""
    if dev == "cuda" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False
    torch.manual_seed(102)

    lw = PerHeadLayerWeighting(6).to(dev).eval()
    with torch.no_grad():
        lw.logits.copy_(torch.linspace(-1.0, 1.0, 6, device=dev))
    stacked_fp32 = torch.randn(2, 6, 16, 64, device=dev, dtype=torch.float32)
    ref = (stacked_fp32 * torch.softmax(lw.logits, dim=0).view(1, 6, 1, 1)).sum(dim=1)
    stacked_bf16 = stacked_fp32.bfloat16()

    with torch.no_grad(), torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
        out = lw(stacked_bf16)
    assert out.dtype == torch.bfloat16, f"{dev}: expected bfloat16 under bf16 autocast, got {out.dtype}"
    cos = F.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
    assert cos >= 0.9999, f"{dev}: bf16 autocast parity cos={cos:.6f} < 0.9999"

    # End-to-end check inside EncoderV2Base under real bf16 autocast
    m = EncoderV2Base(_tiny_v2_cfg(v22=True, dropout=0.0, drop_ratio=0.0)).to(dev).eval()
    seen: dict[str, tuple[torch.dtype, torch.dtype]] = {}

    def _rec(key: str):
        def _hook(_mod, inp, out_t):
            seen[key] = (inp[0].dtype, out_t.dtype)

        return _hook

    hooks = [
        m.layer_weights["mulan"].register_forward_hook(_rec("lw")),
        m.head_norms["mulan"].register_forward_hook(_rec("hn")),
        m.pool_mulan.register_forward_hook(_rec("pool")),
    ]
    feats = torch.randn(2, 240, 144, device=dev)
    aux = torch.randn(2, 144, 4, device=dev)
    try:
        with torch.no_grad(), torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
            _ = m.forward_features(feats, aux, return_teacher=True, include_cf=False)
    finally:
        for h in hooks:
            h.remove()

    assert seen["lw"] == (torch.bfloat16, torch.bfloat16), f"{dev}: lw promoted: {seen}"
    assert seen["hn"] == (torch.bfloat16, torch.bfloat16), f"{dev}: hn promoted: {seen}"
    assert seen["pool"] == (torch.bfloat16, torch.bfloat16), f"{dev}: pool promoted: {seen}"


def test_hf_uploader_cleanup_on_exception_and_keyboard_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Uploader try/finally MUST clean up staging dir and drain/cancel without masking training exceptions."""
    import w3_train_worker as w3

    # (a) Context manager with failing upload + training RuntimeError: original RuntimeError MUST NOT be masked
    staging_a = tmp_path / "staging_a"
    f1 = tmp_path / "stage1_step_001000.pt"
    f1.write_bytes(b"ckpt-a")

    def _failing_upload(*args, **kwargs):
        raise ConnectionError("HF 503 during crash")

    with pytest.raises(RuntimeError, match="simulated OOM"):
        with AsyncHFCheckpointUploader(
            hf_repo="hisamiii/eigenrhythm-cache",
            hf_ckpt_prefix="wave3_v22_checkpoints",
            version="v2.2",
            staging_dir=staging_a,
            upload_fn=_failing_upload,
        ) as up_a:
            up_a.submit(f1, is_step_ckpt=True)
            time.sleep(0.05)
            raise RuntimeError("simulated OOM")

    assert not up_a._worker.is_alive()
    assert not staging_a.exists()

    # (b) KeyboardInterrupt triggers drain=False: cancels unstarted queued items & cleans staging files
    staging_b = tmp_path / "staging_b"
    f2 = tmp_path / "stage1_step_002000.pt"
    f2.write_bytes(b"ckpt-b")
    uploaded_b: list[str] = []

    def _fast_upload(path, hf_repo, hf_ckpt_prefix, *, version=None, remote_name=None):
        name = remote_name or Path(path).name
        uploaded_b.append(name)
        return f"{hf_ckpt_prefix}/{name}"

    with pytest.raises(KeyboardInterrupt):
        with AsyncHFCheckpointUploader(
            hf_repo="hisamiii/eigenrhythm-cache",
            hf_ckpt_prefix="wave3_v22_checkpoints",
            version="v2.2",
            staging_dir=staging_b,
            upload_fn=_fast_upload,
        ) as up_b:
            up_b.submit(f2, is_step_ckpt=True)
            raise KeyboardInterrupt()

    assert not up_b._worker.is_alive()
    assert not staging_b.exists()

    # (c) End-to-end run_production_training try/finally closes hf_uploader and preserves original exception
    close_calls: list[dict[str, object]] = []
    created_uploaders: list[AsyncHFCheckpointUploader] = []
    orig_cls = w3.AsyncHFCheckpointUploader

    class _SpyUploader(orig_cls):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("upload_fn", _fast_upload)
            super().__init__(*args, **kwargs)
            created_uploaders.append(self)

        def close(self, *, raise_on_error: bool = True, drain: bool = True) -> list[str]:
            close_calls.append({"raise_on_error": raise_on_error, "drain": drain})
            res = super().close(raise_on_error=raise_on_error, drain=drain)
            if len(close_calls) == 2:
                raise OSError("simulated close error that must not mask training exc")
            return res

    monkeypatch.setattr(w3, "AsyncHFCheckpointUploader", _SpyUploader)

    def _boom_oom(*args, **kwargs):
        # Create a staging artifact first so cleanup is genuinely exercised
        st_dir = created_uploaders[-1]._staging_dir
        assert st_dir is not None
        st_dir.mkdir(parents=True, exist_ok=True)
        (st_dir / "orphan_tmp.pt").write_bytes(b"stale")
        raise RuntimeError("simulated training OOM")

    monkeypatch.setattr(w3, "ensure_local_metadata_file", _boom_oom)

    def _make_tcfg(work_sub: str) -> TrainV2Config:
        tcfg = TrainV2Config.v22_defaults()
        tcfg.device = "cpu"
        tcfg.stage = "stage1"
        tcfg.work_dir = str(tmp_path / work_sub)
        tcfg.push_checkpoints_to_hf = True
        tcfg.async_hf_push = True
        tcfg.use_compile = False
        tcfg.use_fp8 = False
        tcfg.micro_batch_size = 2
        return tcfg

    with pytest.raises(RuntimeError, match="simulated training OOM"):
        w3.run_production_training(_make_tcfg("run_oom"), model_cfg=_tiny_v2_cfg(v22=True))

    assert len(close_calls) == 1
    assert close_calls[0] == {"raise_on_error": False, "drain": True}
    assert not created_uploaders[0]._worker.is_alive()
    assert not (tmp_path / "run_oom" / ".hf_upload_staging").exists()

    # Even if close() itself raises during exception cleanup, the original training exception propagates unmasked
    with pytest.raises(RuntimeError, match="simulated training OOM"):
        w3.run_production_training(_make_tcfg("run_oom_close_err"), model_cfg=_tiny_v2_cfg(v22=True))
    assert len(close_calls) == 2
    assert close_calls[1] == {"raise_on_error": False, "drain": True}

    # KeyboardInterrupt inside run_production_training calls close(raise_on_error=False, drain=False)
    def _boom_kb(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(w3, "ensure_local_metadata_file", _boom_kb)
    with pytest.raises(KeyboardInterrupt):
        w3.run_production_training(_make_tcfg("run_kb"), model_cfg=_tiny_v2_cfg(v22=True))
    assert len(close_calls) == 3
    assert close_calls[2] == {"raise_on_error": False, "drain": False}
    assert not created_uploaders[2]._worker.is_alive()
