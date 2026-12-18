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


def test_bench_resolve_device_tpu_never_calls_internal_torch_tpu_is_available(monkeypatch):
    """Adversarial mutant test: bench_encoder_mfu.resolve_device('tpu') must use torch.accelerator, never torch.tpu.is_available()."""
    import types

    import bench_encoder_mfu as bem

    class _FakeTorchTpu:
        @staticmethod
        def is_available():
            raise RuntimeError(
                "is_available is internal to TorchTPU and can only be called by the PyTorch framework"
            )

    monkeypatch.setattr(torch, "tpu", _FakeTorchTpu, raising=False)
    monkeypatch.setattr(bem, "tpu_available", lambda: True)
    monkeypatch.setattr(bem, "tpu_hardware_info", lambda _dev=None: ("TPU v6e-1", 32.0))
    monkeypatch.setattr(bem, "xla_available", lambda: False)

    fake_dev = types.SimpleNamespace(type="tpu", index=0)
    orig_device = torch.device

    def _safe_device(arg):
        if isinstance(arg, str) and arg.startswith("tpu"):
            return fake_dev
        return orig_device(arg)

    monkeypatch.setattr(bem.torch, "device", _safe_device)
    dev, name = bem.resolve_device("tpu")
    assert dev is fake_dev
    assert name == "TPU v6e-1"
    assert bem.get_peak_tflops(name) == 918.0

    # Fail-closed when neither torch_tpu nor torch_xla is available (still never calls torch.tpu.is_available)
    monkeypatch.setattr(bem, "tpu_available", lambda: False)
    with pytest.raises(RuntimeError, match="neither torch_tpu"):
        bem.resolve_device("tpu")


def test_compiled_teacher_whitener_and_u8_dequant_parity_mutants_and_zero_graph_breaks():
    """Verify CompiledTeacherWhitener + Stage1ForwardLossModule u8 dequant: exact parity, NaN/Inf fail-safe, 0 state_dict keys, 0 Dynamo graph breaks."""
    import numpy as np

    from eigenrhythm.encoder_v2 import (
        CompiledTeacherWhitener,
        FeatureSpecAugment,
        Stage1ForwardLossModule,
        Stage1LoudnessEQAugment,
        TeacherZCAWhitener,
    )
    from w3_train_worker import _move_batch_to_device

    rng = np.random.default_rng(77)
    n_fit = 64
    mulan_np = rng.standard_normal((n_fit, 512)).astype(np.float32)
    mert_g_np = rng.standard_normal((n_fit, 3, 1024)).astype(np.float32)
    loud_np = rng.standard_normal((n_fit,)).astype(np.float32)

    zca = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, drop_pc1=False)
    zca.fit_key("mulan", mulan_np, loudness=loud_np)
    zca.fit_key("mert_groups", mert_g_np, loudness=loud_np)

    cw = CompiledTeacherWhitener(zca)
    # Zero checkpoint state_dict keys (all buffers persistent=False)
    assert dict(cw.state_dict()) == {}

    # Parity check including adversarial NaN, Inf, and zero-norm rows
    batch_mulan = torch.from_numpy(rng.standard_normal((6, 512)).astype(np.float32))
    batch_mulan[1, 10] = float("nan")
    batch_mulan[2, 5] = float("inf")
    batch_mulan[3].zero_()
    batch_mert_g = torch.from_numpy(rng.standard_normal((6, 3, 1024)).astype(np.float32))
    batch_mert_g[4, 1, 7] = float("-inf")

    tgt = {"mulan": batch_mulan.clone(), "mert_groups": batch_mert_g.clone(), "valid_mulan": torch.ones(6, dtype=torch.bool)}
    ref = zca.apply_to_targets_torch(tgt)
    got = cw(tgt)

    for k in ("mulan", "mert_groups"):
        assert torch.isfinite(got[k]).all(), f"Non-finite output for {k}"
        assert torch.allclose(got[k], ref[k], atol=1e-6, rtol=1e-5), f"Parity mismatch on {k}"
    # Mutant rows must stay strictly zero (never NaN/Inf)
    assert float(got["mulan"][1].abs().max().item()) == 0.0
    assert float(got["mulan"][2].abs().max().item()) == 0.0
    assert float(got["mulan"][3].abs().max().item()) == 0.0
    assert float(got["mert_groups"][4, 1].abs().max().item()) == 0.0

    # Deferred u8 dequant parity in _move_batch_to_device + Stage1ForwardLossModule (0 graph breaks!)
    torch.manual_seed(3)
    B, C, Tf = 4, 240, 144
    f_u8 = torch.randint(0, 256, (B, C, Tf), dtype=torch.uint8)
    f_sc = torch.stack([torch.randn(B, C) * 0.5, torch.rand(B, C) * 0.05 + 0.01], dim=-1).half()
    aux = torch.randn(B, Tf, 4)
    aux[:, :, 3] = torch.sigmoid(aux[:, :, 3])

    deferred = _move_batch_to_device(
        {"feats_u8": f_u8, "feats_lo_sc": f_sc, "aux_stats": aux},
        torch.device("cpu"),
        defer_u8_dequant=True,
    )
    assert "feats_u8" in deferred and "feats_lo_sc" in deferred and "feats" not in deferred
    eager_unpacked = _move_batch_to_device(
        {"feats_u8": f_u8, "feats_lo_sc": f_sc, "aux_stats": aux},
        torch.device("cpu"),
        defer_u8_dequant=False,
    )
    assert "feats" in eager_unpacked

    cfg = _tiny_v2_cfg(v22=True, dropout=0.0)
    model = EncoderV2Base(cfg).eval()
    crit = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5).eval()
    aug = Stage1LoudnessEQAugment().eval()
    spec = FeatureSpecAugment().eval()
    fused_u8 = Stage1ForwardLossModule(
        model, crit, input_aug=aug, spec_aug=spec, teacher_whitener=cw, input_dtype=torch.float32
    )

    tgt_full = {
        "mulan": batch_mulan[:B].clone(),
        "valid_mulan": torch.ones(B, dtype=torch.bool),
        "mert_groups": batch_mert_g[:B].clone(),
        "valid_mert": torch.ones(B, dtype=torch.bool),
    }
    loss_u8 = fused_u8(
        None,
        deferred["aux_stats"],
        tgt_full,
        feats_u8=deferred["feats_u8"],
        feats_lo_sc=deferred["feats_lo_sc"],
        apply_input_aug=False,
        apply_spec_aug=False,
    )
    # Compare against eager dequant + eager whitener
    tgt_ref = zca.apply_to_targets_torch(tgt_full)
    out_ref = model(feats=eager_unpacked["feats"], aux_stats=eager_unpacked["aux_stats"], return_teacher=True, include_cf=False)
    loss_ref, _ = crit(out_ref, tgt_ref, return_metrics=False)
    assert torch.isfinite(loss_u8) and torch.allclose(loss_u8, loss_ref, atol=1e-5, rtol=1e-5)

    # Dynamo explain: 0 graph breaks with whitener + u8 dequant + aug + spec_aug!
    torch._dynamo.reset()
    model.train()
    aug.train()
    spec.train()
    exp = torch._dynamo.explain(fused_u8)(
        None,
        deferred["aux_stats"],
        tgt_full,
        feats_u8=deferred["feats_u8"],
        feats_lo_sc=deferred["feats_lo_sc"],
        apply_input_aug=True,
        apply_spec_aug=True,
    )
    assert int(exp.graph_break_count) == 0, f"Unexpected Dynamo graph breaks: {exp.break_reasons}"


def test_diffv2_fused_qkv_and_diff_fused_math_parity_mutants_and_zero_graph_breaks():
    """Verify DiffV2Attention fused QKV+lambda and diff_fused_math parity, GQA, mutants, and 0 graph breaks."""
    torch.manual_seed(42)
    B, T, D, H = 2, 16, 128, 4
    cos, sin = _build_rope_cache(64, D // H)

    for n_kv_heads in (H, 2):
        ref = DiffV2Attention(
            D, H, dropout=0.0, n_kv_heads=n_kv_heads, use_qk_norm=True, use_subln=True, attn_impl="sdpa", fused_qkv=False
        ).eval()
        sdpa_fused = DiffV2Attention(
            D, H, dropout=0.0, n_kv_heads=n_kv_heads, use_qk_norm=True, use_subln=True, attn_impl="sdpa", fused_qkv=True
        ).eval()
        math_fused = DiffV2Attention(
            D,
            H,
            dropout=0.0,
            n_kv_heads=n_kv_heads,
            use_qk_norm=True,
            use_subln=True,
            attn_impl="diff_fused_math",
            fused_qkv=True,
        ).eval()

        # 0 state_dict key differences across all 3 variants
        assert set(ref.state_dict().keys()) == set(sdpa_fused.state_dict().keys())
        assert set(ref.state_dict().keys()) == set(math_fused.state_dict().keys())
        sdpa_fused.load_state_dict(ref.state_dict())
        math_fused.load_state_dict(ref.state_dict())

        x = torch.randn(B, T, D, requires_grad=True)
        x_s = x.detach().clone().requires_grad_(True)
        x_m = x.detach().clone().requires_grad_(True)

        y_ref = ref(x, cos[:, :, :T, :], sin[:, :, :T, :])
        y_sdpa = sdpa_fused(x_s, cos[:, :, :T, :], sin[:, :, :T, :])
        y_math = math_fused(x_m, cos[:, :, :T, :], sin[:, :, :T, :])

        assert torch.allclose(y_ref, y_sdpa, atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_ref, y_math, atol=1e-5, rtol=1e-5)

        # Backward gradient parity on input and all parameters
        grad_out = torch.randn_like(y_ref)
        (y_ref * grad_out).sum().backward()
        (y_sdpa * grad_out).sum().backward()
        (y_math * grad_out).sum().backward()

        assert torch.allclose(x.grad, x_s.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(x.grad, x_m.grad, atol=1e-4, rtol=1e-4)
        for (k, p_r), (_, p_s), (_, p_m) in zip(
            ref.named_parameters(), sdpa_fused.named_parameters(), math_fused.named_parameters(), strict=True
        ):
            assert p_r.grad is not None and p_s.grad is not None and p_m.grad is not None
            assert torch.allclose(p_r.grad, p_s.grad, atol=1e-4, rtol=1e-4), f"sdpa grad mismatch on {k}"
            assert torch.allclose(p_r.grad, p_m.grad, atol=1e-4, rtol=1e-4), f"diff_fused_math grad mismatch on {k}"

    # Adversarial mutant 1: common-mode noise cancellation under train() + dropout=0.25 must be exact 0.0
    for impl in ("sdpa", "diff_fused_math"):
        attn = DiffV2Attention(64, 4, dropout=0.25, use_qk_norm=True, use_subln=True, attn_impl=impl).train()
        with torch.no_grad():
            wq1 = attn.q_proj.weight[:64].clone()
            attn.q_proj.weight[64:].copy_(wq1)
            attn.q_proj.bias[64:].copy_(attn.q_proj.bias[:64])
            wk1 = attn.k_proj.weight[:64].clone()
            attn.k_proj.weight[64:].copy_(wk1)
            attn.k_proj.bias[64:].copy_(attn.k_proj.bias[:64])
            attn.q2_norm.weight.copy_(attn.q1_norm.weight)
            attn.k2_norm.weight.copy_(attn.k1_norm.weight)
            attn.lambda_proj.weight.zero_()
            attn.lambda_proj.bias.fill_(100.0)  # sigmoid(100) == 1.0
            attn.out_proj.bias.zero_()
        c64, s64 = _build_rope_cache(32, 16)
        out_cm = attn(torch.randn(2, 8, 64), c64[:, :, :8, :], s64[:, :, :8, :])
        assert float(out_cm.abs().max().item()) < 1e-6, f"Common-mode leakage in {impl}: {out_cm.abs().max().item()}"

        # Adversarial mutant 2: NaN input propagates non-finite (never masked to 0)
        x_nan = torch.randn(2, 8, 64)
        x_nan[0, 0, 0] = float("nan")
        out_nan = attn(x_nan, c64[:, :, :8, :], s64[:, :, :8, :])
        assert not bool(torch.isfinite(out_nan).all().item())

        # Zero Dynamo graph breaks
        torch._dynamo.reset()
        exp = torch._dynamo.explain(attn)(torch.randn(2, 8, 64), c64[:, :, :8, :], s64[:, :, :8, :])
        assert int(exp.graph_break_count) == 0, f"{impl} graph breaks: {exp.break_reasons}"


def test_fused_layer_weighting_and_small_q_cross_attn_parity_and_isolation():
    """Verify fused multi-head layer weighting + fused KV small-Q cross-attn match unfused reference & preserve trunk isolation."""
    import copy
    from eigenrhythm.encoder_v2 import MultiQueryStemCrossAttention

    torch.manual_seed(17)
    # 1. MultiQueryStemCrossAttention eval parity vs unfused SDPA reference
    x_seg = torch.randn(2, 6, 16, 192)
    mca = MultiQueryStemCrossAttention(192, n_queries=5, n_heads=6, dropout=0.0).eval()
    y_opt = mca(x_seg)
    with torch.no_grad():
        kv = mca.norm_kv(x_seg)
        q = mca.q_proj(mca.queries).reshape(1, 1, 5, 6, 32).permute(0, 1, 3, 2, 4).expand(2, 6, 6, 5, 32).reshape(12, 6, 5, 32)
        k = mca.k_proj(kv).reshape(2, 6, 16, 6, 32).permute(0, 1, 3, 2, 4).reshape(12, 6, 16, 32)
        v = mca.v_proj(kv).reshape(2, 6, 16, 6, 32).permute(0, 1, 3, 2, 4).reshape(12, 6, 16, 32)
        y_ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        y_ref = mca.out_proj(y_ref.reshape(2, 6, 6, 5, 32).permute(0, 3, 1, 2, 4).reshape(2, 5, 6, 192))
    assert torch.allclose(y_opt, y_ref, atol=1e-5, rtol=1e-5)

    # 2. EncoderV2Base fused_layer_weighting=True vs False (both isolate_dynamics_trunk=True and False, include_cf=True/False)
    for iso in (True, False):
        cfg_ref = _tiny_v2_cfg(v22=True)
        cfg_ref.dropout = 0.0
        cfg_ref.drop_ratio = 0.0
        cfg_ref.isolate_dynamics_trunk = iso
        cfg_ref.fused_layer_weighting = False
        cfg_opt = copy.deepcopy(cfg_ref)
        cfg_opt.fused_layer_weighting = True

        m_ref = EncoderV2Base(cfg_ref).eval()
        m_opt = EncoderV2Base(cfg_opt).eval()
        m_opt.load_state_dict(m_ref.state_dict())

        feats = torch.randn(2, 240, 144)
        aux = torch.randn(2, 144, 4)
        for inc_cf in (False, True):
            o_ref = m_ref(feats=feats, aux_stats=aux, return_teacher=True, include_cf=inc_cf)
            o_opt = m_opt(feats=feats, aux_stats=aux, return_teacher=True, include_cf=inc_cf)
            assert set(o_ref.keys()) == set(o_opt.keys())
            for k in o_ref:
                assert torch.allclose(o_ref[k], o_opt[k], atol=1e-5, rtol=1e-5), (
                    f"Mismatch on {k} (iso={iso}, cf={inc_cf}): max={(o_ref[k] - o_opt[k]).abs().max().item()}"
                )

    # Adversarial mutant: dynamics trunk isolation must remain exact (0 grad on layers.0 from dynamics_16!)
    cfg_iso = _tiny_v2_cfg(v22=True)
    cfg_iso.dropout = 0.0
    cfg_iso.drop_ratio = 0.0
    cfg_iso.isolate_dynamics_trunk = True
    cfg_iso.fused_layer_weighting = True
    m_iso = EncoderV2Base(cfg_iso).train()
    o_iso = m_iso(feats=torch.randn(2, 240, 144), aux_stats=torch.randn(2, 144, 4), include_cf=False)
    o_iso["dynamics_16"].sum().backward()
    assert m_iso.layers[0].attn.q_proj.weight.grad is None or float(m_iso.layers[0].attn.q_proj.weight.grad.abs().max().item()) == 0.0
    assert m_iso.dynamics_head[0].weight.grad is not None and float(m_iso.dynamics_head[0].weight.grad.abs().max().item()) > 0.0


def test_compiled_post_backward_step_parity_cf_exclusion_and_zero_graph_breaks():
    """Verify CompiledPostBackwardStep matches eager clip+AdamW+EMA to <1e-6, excludes cf_branch, fails closed on NaN, and has 0 graph breaks."""
    import copy
    from bench_encoder_mfu import build_synthetic_stage1_batch
    from eigenrhythm.encoder_v2 import CompiledPostBackwardStep, build_v2_adamw, stage1_v2_train_step
    from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, build_wsd_scheduler

    torch.manual_seed(99)
    cfg = _tiny_v2_cfg(v22=True)
    cfg.dropout = 0.0
    cfg.drop_ratio = 0.0

    m_ref = EncoderV2Base(cfg).train()
    c_ref = EncoderV2Stage1Loss().train()
    m_opt = copy.deepcopy(m_ref).train()
    c_opt = copy.deepcopy(c_ref).train()

    # Check Stage-1 cf_branch exclusion
    opt_full = build_v2_adamw(m_ref, c_ref, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=False)
    opt_excl = build_v2_adamw(m_opt, c_opt, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    n_full = sum(len(g["params"]) for g in opt_full.param_groups)
    n_excl = sum(len(g["params"]) for g in opt_excl.param_groups)
    cf_count = sum(1 for n, p in m_opt.named_parameters() if p.requires_grad and n.startswith("cf_branch."))
    assert cf_count > 0 and (n_full - n_excl) == cf_count

    # Run 3 consecutive steps with varying WSD LR comparing eager vs CompiledPostBackwardStep
    opt_ref = build_v2_adamw(m_ref, c_ref, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched_ref = build_wsd_scheduler(opt_ref, warmup_steps=5, total_steps=20)
    ema_ref = UnwrappedModelEMA(m_ref, decay=0.99, skip_prefixes=("cf_branch.",))

    sched_opt = build_wsd_scheduler(opt_excl, warmup_steps=5, total_steps=20)
    ema_opt = UnwrappedModelEMA(m_opt, decay=0.99, skip_prefixes=("cf_branch.",))
    post_bwd = CompiledPostBackwardStep(
        opt_excl, m_opt, ema=ema_opt, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend=None
    )

    cf_init = {n: p.detach().clone() for n, p in m_opt.named_parameters() if n.startswith("cf_branch.")}
    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=99)

    for _step in range(3):
        stage1_v2_train_step(
            m_ref, c_ref, opt_ref, targets=targets, feats=feats, aux_stats=aux,
            scheduler=sched_ref, ema=ema_ref, grad_clip=1.0, return_metrics=False, error_if_nonfinite=False,
        )
        stage1_v2_train_step(
            m_opt, c_opt, opt_excl, targets=targets, feats=feats, aux_stats=aux,
            scheduler=sched_opt, ema=ema_opt, grad_clip=1.0, return_metrics=False, error_if_nonfinite=False,
            post_bwd_step=post_bwd,
        )

    post_bwd.sync_optimizer_state_steps()
    for (n, pr), (_, po) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
        tol = 2e-5 if n.endswith(".score.3.bias") else 1e-6  # score.3.bias is shift-invariant before softmax (grad ~1e-10)
        assert torch.allclose(pr, po, atol=tol, rtol=1e-5), f"Param drift on {n}: {(pr - po).abs().max().item()}"
    for k in ema_ref.shadow:
        tol = 2e-5 if k.endswith(".score.3.bias") else 1e-6
        assert torch.allclose(ema_ref.shadow[k], ema_opt.shadow[k], atol=tol, rtol=1e-5), f"EMA drift on {k}"
    # Untouched cf_branch must have exact 0.0 drift in both model and EMA shadow
    for n, init_t in cf_init.items():
        assert float((ema_opt.shadow[n] - init_t).abs().max().item()) == 0.0
    # Synced optimizer state step == 3.0
    for g in opt_excl.param_groups:
        for p in g["params"]:
            if p in opt_excl.state and "step" in opt_excl.state[p]:
                st_v = opt_excl.state[p]["step"]
                assert float(st_v.item() if isinstance(st_v, torch.Tensor) else st_v) == 3.0

    # Zero Dynamo graph breaks on the fused post-backward step function
    torch._dynamo.reset()
    grads_per_group = [[torch.randn_like(p) for p in sp["params"]] for sp in post_bwd._group_specs]
    lr_ts = [sp["lr_t"] for sp in post_bwd._group_specs]
    step_ts = [sp["step_t"] for sp in post_bwd._group_specs]
    exp = torch._dynamo.explain(post_bwd._raw_step_fn)(grads_per_group, lr_ts, step_ts, post_bwd._ema_step_t)
    assert int(exp.graph_count) == 1 and int(exp.graph_break_count) == 0, (
        f"CompiledPostBackwardStep graph breaks: {exp.break_reasons}"
    )

    # Adversarial mutant: NaN input with error_if_nonfinite=True MUST abort before mutating weights/EMA
    snap_w = {n: p.detach().clone() for n, p in m_opt.named_parameters()}
    feats_nan = feats.clone()
    feats_nan[0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Non-finite Stage-1 step"):
        stage1_v2_train_step(
            m_opt, c_opt, opt_excl, targets=targets, feats=feats_nan, aux_stats=aux,
            scheduler=sched_opt, ema=ema_opt, grad_clip=1.0, return_metrics=False, error_if_nonfinite=True,
            post_bwd_step=post_bwd,
        )
    for n, p in m_opt.named_parameters():
        assert torch.equal(p, snap_w[n]), f"Weight {n} mutated despite NaN fail-closed!"


def test_compiled_post_backward_step_nan_inf_fail_closed_direct():
    """Blocker 1 regression: CompiledPostBackwardStep.step() directly on NaN/+Inf/-Inf grads (error_if_nonfinite=False) must be a bit-exact no-op with 0 Dynamo breaks."""
    from bench_encoder_mfu import build_synthetic_stage1_batch
    from eigenrhythm.encoder_v2 import CompiledPostBackwardStep, build_v2_adamw, stage1_v2_train_step
    from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, build_wsd_scheduler

    torch.manual_seed(123)
    cfg = _tiny_v2_cfg(v22=True)
    cfg.dropout = 0.0
    cfg.drop_ratio = 0.0
    model = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss().train()
    opt = build_v2_adamw(model, crit, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched = build_wsd_scheduler(opt, warmup_steps=5, total_steps=20)
    ema = UnwrappedModelEMA(model, decay=0.99, skip_prefixes=("cf_branch.",))
    post_bwd = CompiledPostBackwardStep(
        opt, model, ema=ema, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend=None
    )

    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=123)
    # Step 1: valid finite step so params, exp_avg, exp_avg_sq, step_t, ema_step_t are non-zero
    stage1_v2_train_step(
        model, crit, opt, targets=targets, feats=feats, aux_stats=aux,
        scheduler=sched, ema=ema, grad_clip=1.0, return_metrics=False, error_if_nonfinite=False,
        post_bwd_step=post_bwd,
    )
    post_bwd.sync_optimizer_state_steps()
    assert ema.num_updates == 1

    # Snapshot EVERY param, EMA shadow, exp_avg, exp_avg_sq, step_t, ema_step_t
    snap_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    snap_crit = {n: p.detach().clone() for n, p in crit.named_parameters()}
    snap_ema = {k: v.detach().clone() for k, v in ema.shadow.items()}
    snap_m = {id(p): opt.state[p]["exp_avg"].detach().clone() for sp in post_bwd._group_specs for p in sp["params"]}
    snap_v = {id(p): opt.state[p]["exp_avg_sq"].detach().clone() for sp in post_bwd._group_specs for p in sp["params"]}
    snap_steps = [sp["step_t"].detach().clone() for sp in post_bwd._group_specs]
    snap_ema_step = post_bwd._ema_step_t.detach().clone()

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        # Populate finite grads on all active params, then poison a single grad element
        for sp in post_bwd._group_specs:
            for p in sp["params"]:
                p.grad = torch.randn_like(p) * 0.01
        first_p = post_bwd._group_specs[0]["params"][0]
        first_p.grad.view(-1)[0] = bad_val

        res = post_bwd.step()
        assert res is not None
        tot_norm, _ = res
        assert not bool(torch.isfinite(tot_norm).item()), f"Expected non-finite total_norm for {bad_val}"

        for n, p in model.named_parameters():
            assert torch.equal(p, snap_params[n]), f"Model param {n} mutated on bad_val={bad_val}!"
        for n, p in crit.named_parameters():
            assert torch.equal(p, snap_crit[n]), f"Crit param {n} mutated on bad_val={bad_val}!"
        for k, v in ema.shadow.items():
            assert torch.equal(v, snap_ema[k]), f"EMA shadow {k} mutated on bad_val={bad_val}!"
        for sp, st0 in zip(post_bwd._group_specs, snap_steps, strict=True):
            assert torch.equal(sp["step_t"], st0), f"step_t incremented on bad_val={bad_val}!"
            for p in sp["params"]:
                assert torch.equal(opt.state[p]["exp_avg"], snap_m[id(p)]), f"exp_avg mutated on bad_val={bad_val}!"
                assert torch.equal(opt.state[p]["exp_avg_sq"], snap_v[id(p)]), f"exp_avg_sq mutated on bad_val={bad_val}!"
        assert torch.equal(post_bwd._ema_step_t, snap_ema_step), f"ema_step_t incremented on bad_val={bad_val}!"
        post_bwd.sync_optimizer_state_steps()
        assert ema.num_updates == 1

    # Also verify step-1 NaN (before any finite step: step_t == 0 -> safe_st prevents 0-div!)
    m0 = EncoderV2Base(cfg).train()
    c0 = EncoderV2Stage1Loss().train()
    o0 = build_v2_adamw(m0, c0, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    e0 = UnwrappedModelEMA(m0, decay=0.99, skip_prefixes=("cf_branch.",))
    pb0 = CompiledPostBackwardStep(o0, m0, ema=e0, grad_clip=1.0, compile_backend=None)
    s0_p = {n: p.detach().clone() for n, p in m0.named_parameters()}
    for g in o0.param_groups:
        for p in g["params"]:
            p.grad = torch.full_like(p, float("inf"))
    pb0.step()
    pb0.sync_optimizer_state_steps()
    for n, p in m0.named_parameters():
        assert torch.equal(p, s0_p[n])
    assert e0.num_updates == 0

    # Confirm recovery on next valid finite step (step_t & ema.num_updates advance to 2)
    stage1_v2_train_step(
        model, crit, opt, targets=targets, feats=feats, aux_stats=aux,
        scheduler=sched, ema=ema, grad_clip=1.0, return_metrics=False, error_if_nonfinite=False,
        post_bwd_step=post_bwd,
    )
    post_bwd.sync_optimizer_state_steps()
    assert ema.num_updates == 2
    assert all(float(sp["step_t"].item()) == 2.0 for sp in post_bwd._group_specs)

    # Zero Dynamo graph breaks on the NaN/Inf-gated step function
    torch._dynamo.reset()
    gs = [[torch.randn_like(p) for p in sp["params"]] for sp in post_bwd._group_specs]
    exp = torch._dynamo.explain(post_bwd._raw_step_fn)(
        gs, [sp["lr_t"] for sp in post_bwd._group_specs], [sp["step_t"] for sp in post_bwd._group_specs], post_bwd._ema_step_t
    )
    assert int(exp.graph_count) == 1 and int(exp.graph_break_count) == 0, f"Graph breaks: {exp.break_reasons}"


def test_resume_legacy_cba81ea_stage1_checkpoint_under_default_exclude_cf(tmp_path):
    """Blocker 2 regression: resuming a cba81ea-style Stage-1 ckpt (with cf_branch in opt1) under default exclude_cf_in_stage1=True must succeed and preserve active AdamW moments."""
    from bench_encoder_mfu import build_synthetic_stage1_batch
    from eigenrhythm.encoder_v2 import build_v2_adamw, load_v2_checkpoint, save_v2_checkpoint, stage1_v2_train_step
    from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, build_wsd_scheduler
    import w3_train_worker as w3

    torch.manual_seed(77)
    cfg = _tiny_v2_cfg(v22=True)
    cfg.dropout = 0.0
    cfg.drop_ratio = 0.0

    # 1. Simulate legacy cba81ea Stage-1 training (exclude_cf_in_stage1=False)
    m_leg = EncoderV2Base(cfg).train()
    c_leg = EncoderV2Stage1Loss().train()
    opt_leg = build_v2_adamw(m_leg, c_leg, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=False)
    sched_leg = build_wsd_scheduler(opt_leg, warmup_steps=5, total_steps=20)
    ema_leg = UnwrappedModelEMA(m_leg, decay=0.99)
    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=77)
    for _ in range(2):
        stage1_v2_train_step(
            m_leg, c_leg, opt_leg, targets=targets, feats=feats, aux_stats=aux,
            scheduler=sched_leg, ema=ema_leg, grad_clip=1.0, return_metrics=False, error_if_nonfinite=False,
        )
    ckpt_p = save_v2_checkpoint(
        tmp_path / "cba81ea_stage1.pt",
        model=m_leg, optimizer=opt_leg, scheduler=sched_leg, criterion=c_leg, ema=ema_leg, step=2, stage="stage1",
    )

    # 2. Resume under default TrainV2Config (exclude_cf_in_stage1=True)
    default_tcfg = w3.TrainV2Config.v22_defaults()
    assert default_tcfg.exclude_cf_in_stage1 is True
    args_no_excl = w3.parse_args(["--no-exclude-cf-in-stage1"])
    tcfg_no_excl = w3._train_cfg_from_args(args_no_excl)
    assert tcfg_no_excl.exclude_cf_in_stage1 is False

    m_new = EncoderV2Base(cfg).train()
    c_new = EncoderV2Stage1Loss().train()
    opt_new = build_v2_adamw(m_new, c_new, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched_new = build_wsd_scheduler(opt_new, warmup_steps=5, total_steps=20)
    ema_new = UnwrappedModelEMA(m_new, decay=0.99, skip_prefixes=("cf_branch.",))
    meta = load_v2_checkpoint(
        ckpt_p, model=m_new, optimizer=opt_new, scheduler=sched_new, criterion=c_new, ema=ema_new, restore_rng=False
    )
    assert meta["step"] == 2

    # Every active Stage-1 param's AdamW state (step, exp_avg, exp_avg_sq) must match legacy bit-for-bit!
    leg_by_name = {n: p for n, p in m_leg.named_parameters()}
    new_by_name = {n: p for n, p in m_new.named_parameters()}
    checked = 0
    for name, p_new in new_by_name.items():
        if name.startswith("cf_branch."):
            assert p_new not in opt_new.state
            continue
        p_leg = leg_by_name[name]
        if p_leg in opt_leg.state and "exp_avg" in opt_leg.state[p_leg]:
            assert p_new in opt_new.state
            assert torch.equal(opt_new.state[p_new]["exp_avg"], opt_leg.state[p_leg]["exp_avg"])
            assert torch.equal(opt_new.state[p_new]["exp_avg_sq"], opt_leg.state[p_leg]["exp_avg_sq"])
            assert float(opt_new.state[p_new]["step"].item()) == 2.0
            checked += 1
    assert checked > 20

    # 3. Reverse direction: save exclude_cf=True ckpt and load with --no-exclude-cf-in-stage1
    ckpt_excl = save_v2_checkpoint(
        tmp_path / "new_excl_stage1.pt",
        model=m_new, optimizer=opt_new, scheduler=sched_new, criterion=c_new, ema=ema_new, step=2, stage="stage1",
    )
    m_rev = EncoderV2Base(cfg).train()
    c_rev = EncoderV2Stage1Loss().train()
    opt_rev = build_v2_adamw(m_rev, c_rev, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=False)
    load_v2_checkpoint(ckpt_excl, model=m_rev, optimizer=opt_rev, criterion=c_rev, restore_rng=False)
    rev_by_name = {n: p for n, p in m_rev.named_parameters()}
    for name, p_rev in rev_by_name.items():
        if not name.startswith("cf_branch.") and new_by_name[name] in opt_new.state:
            assert torch.equal(opt_rev.state[p_rev]["exp_avg"], opt_new.state[new_by_name[name]]["exp_avg"])

    # 4. Adversarial mutant: corrupted optimizer param_group length must still fail closed with ValueError
    raw_bad = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    raw_bad["optimizer_state"]["param_groups"][0]["params"] = raw_bad["optimizer_state"]["param_groups"][0]["params"][:-3]
    bad_p = tmp_path / "corrupt_stage1.pt"
    torch.save(raw_bad, bad_p)
    with pytest.raises(ValueError):
        load_v2_checkpoint(bad_p, model=m_new, optimizer=opt_new, criterion=c_new, restore_rng=False)


def test_stage1_final_ckpt_syncs_compiled_post_bwd_step_and_ema_updates(tmp_path):
    """Blocker 3 regression: stage1_final.pt saved after CompiledPostBackwardStep steps must have synced opt step & ema.num_updates."""
    from bench_encoder_mfu import build_synthetic_stage1_batch
    from eigenrhythm.encoder_v2 import CompiledPostBackwardStep, build_v2_adamw, save_v2_checkpoint, stage1_v2_train_step
    from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, build_wsd_scheduler

    torch.manual_seed(55)
    cfg = _tiny_v2_cfg(v22=True)
    cfg.dropout = 0.0
    cfg.drop_ratio = 0.0
    model = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss().train()
    opt = build_v2_adamw(model, crit, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched = build_wsd_scheduler(opt, warmup_steps=5, total_steps=20)
    ema = UnwrappedModelEMA(model, decay=0.99, skip_prefixes=("cf_branch.",))
    post_bwd = CompiledPostBackwardStep(opt, model, ema=ema, grad_clip=1.0, compile_backend=None)

    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=55)
    for _ in range(4):
        stage1_v2_train_step(
            model, crit, opt, targets=targets, feats=feats, aux_stats=aux,
            scheduler=sched, ema=ema, grad_clip=1.0, return_metrics=False, error_if_nonfinite=False,
            post_bwd_step=post_bwd,
        )

    # Sync right before final checkpoint save (matching w3_train_worker.py before stage1_final.pt)
    post_bwd.sync_optimizer_state_steps()
    final_p = save_v2_checkpoint(
        tmp_path / "stage1_final.pt",
        model=model, optimizer=opt, scheduler=sched, criterion=crit, ema=ema, step=4, stage="stage1",
    )
    loaded = torch.load(final_p, map_location="cpu", weights_only=False)
    assert loaded["ema_state"]["num_updates"] == 4
    st_dict = loaded["optimizer_state"]["state"]
    assert len(st_dict) > 0
    for pid, st_entry in st_dict.items():
        sv = st_entry["step"]
        step_val = float(sv.item() if isinstance(sv, torch.Tensor) else sv)
        assert step_val == 4.0, f"Stale optimizer step {step_val} != 4.0 for param id {pid}"


def test_fused_layer_weighting_backward_hooks_and_fp16_autocast_dtype():
    """Blocker 4 regression: backward hooks on layer_weights fire cleanly, fp32 inputs under fp16 autocast never downcast, and 0 Dynamo breaks."""
    torch.manual_seed(31)
    cfg = _tiny_v2_cfg(v22=True)
    cfg.dropout = 0.0
    cfg.drop_ratio = 0.0
    cfg.fused_layer_weighting = True

    # 1. register_full_backward_hook on layer_weights['mulan'] MUST fire
    m_hook = EncoderV2Base(cfg).train()
    bwd_fired = {"count": 0}

    def _bwd_hook(_mod, _gin, _gout):
        bwd_fired["count"] += 1

    h = m_hook.layer_weights["mulan"].register_full_backward_hook(_bwd_hook)
    try:
        out = m_hook(feats=torch.randn(2, 240, 144), aux_stats=torch.randn(2, 144, 4), include_cf=False)
        out["mulan_emb"].sum().backward()
    finally:
        h.remove()
    assert bwd_fired["count"] == 1, f"Expected full backward hook to fire once, got {bwd_fired['count']}"

    # 2. fp32 stacked_2d under fp16 autocast must NOT be silently downcast to fp16 by fused torch.mm
    m_fp = EncoderV2Base(cfg).eval()
    seen_hn_dtype: list[torch.dtype] = []
    # Force layer_outs to fp32 by wrapping stem/early/upper in fp32 while entering fp16 autocast around head_norms
    # Verify via direct hook on head_norms['mulan'] when layer_outs remain fp32 under CPU fp16 autocast
    h_hn = m_fp.head_norms["mulan"].register_forward_pre_hook(lambda _m, inp: seen_hn_dtype.append(inp[0].dtype))
    # Patch trunk to output fp32 layer_outs inside fp16 autocast so stacked_2d is genuinely fp32!
    orig_upper = m_fp._run_upper_stack

    def _fp32_upper(cur, cos, sin, pids):
        with torch.amp.autocast(device_type="cpu", enabled=False):
            outs = orig_upper(cur.float(), cos.float(), sin.float(), pids)
        return [o.float() for o in outs]

    m_fp._run_upper_stack = _fp32_upper  # type: ignore[method-assign]
    orig_early = m_fp.early_layers[0].forward

    def _fp32_early(x):
        with torch.amp.autocast(device_type="cpu", enabled=False):
            return orig_early(x.float()).float()

    m_fp.early_layers[0].forward = _fp32_early  # type: ignore[method-assign]
    try:
        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.float16):
            _ = m_fp.forward_features(torch.randn(2, 240, 144), torch.randn(2, 144, 4), include_cf=False)
    finally:
        h_hn.remove()
    assert seen_hn_dtype == [torch.float32], f"fp32 stacked_2d was downcast under fp16 autocast: {seen_hn_dtype}"

    # 3. 0 Dynamo graph breaks with fused_layer_weighting=True (no hooks attached)
    m_dyn = EncoderV2Base(cfg).eval()
    torch._dynamo.reset()
    exp = torch._dynamo.explain(m_dyn)(feats=torch.randn(2, 240, 144), aux_stats=torch.randn(2, 144, 4), include_cf=False)
    assert int(exp.graph_break_count) == 0, f"Fused layer weighting Dynamo graph breaks: {exp.break_reasons}"


def test_multi_query_cross_attn_fp16_prescale_no_overflow():
    """Secondary 1 regression: MultiQueryStemCrossAttention Q<=16 pre-scales q before matmul so large fp16 inputs never overflow to Inf/NaN."""
    from eigenrhythm.encoder_v2 import MultiQueryStemCrossAttention

    torch.manual_seed(88)
    mca_fp32 = MultiQueryStemCrossAttention(192, n_queries=5, n_heads=6, dropout=0.0).eval()
    # Set q_proj/k_proj/v_proj weights so unscaled dot product across Dh=32 exceeds fp16 max (65504)
    # while pre-scaled (q / sqrt(32)) @ k^T stays finite (~16000 < 65504)!
    with torch.no_grad():
        mca_fp32.queries.fill_(1.0)
        mca_fp32.q_proj.weight.fill_(0.35)
        mca_fp32.q_proj.bias.zero_()
        mca_fp32.k_proj.weight.fill_(0.35)
        mca_fp32.k_proj.bias.zero_()
        mca_fp32.v_proj.weight.copy_(torch.eye(192) * 0.1)
        mca_fp32.v_proj.bias.zero_()
        mca_fp32.out_proj.weight.copy_(torch.eye(192))
        mca_fp32.out_proj.bias.zero_()

    mca_fp16 = MultiQueryStemCrossAttention(192, n_queries=5, n_heads=6, dropout=0.0).eval()
    mca_fp16.load_state_dict(mca_fp32.state_dict())
    mca_fp16 = mca_fp16.half()

    x = torch.ones(2, 6, 8, 192)
    # Confirm unscaled matmul WOULD overflow fp16 (sanity check that test actually exercises the bug!)
    with torch.no_grad():
        kv16 = mca_fp16.norm_kv(x.half())
        q16 = mca_fp16.q_proj(mca_fp16.queries).reshape(1, 1, 5, 6, 32).permute(0, 1, 3, 2, 4)
        k16 = mca_fp16.k_proj(kv16).reshape(2, 6, 8, 6, 32).permute(0, 1, 3, 2, 4)
        unscaled_logits = torch.matmul(q16, k16.transpose(-2, -1))
        assert bool(torch.isinf(unscaled_logits).any().item()), "Test setup must trigger fp16 overflow without pre-scaling"

        out16 = mca_fp16(x.half())
        out32 = mca_fp32(x)
    assert bool(torch.isfinite(out16).all().item()), "MultiQueryStemCrossAttention overflowed fp16 despite pre-scaling!"
    assert torch.allclose(out16.float(), out32, atol=1e-2, rtol=1e-2)


def _assert_fx_roofline_simulator_invariants(*, compact: bool) -> None:
    import sim_tpu_cuda_roofline as sim

    ov = (
        dict(
            d_model_override=128,
            head_dim_override=64,
            n_kv_heads_override=2,
            ffn_dim_override=256,
            n_layers_override=6,
            n_early_layers_override=1,
            stem_c2d_override=8,
        )
        if compact
        else {}
    )
    st_base = sim.trace_stage1_step(
        config_label="sim_test_base",
        batch_size=8,
        grad_accum=1,
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=False,
        include_whitener=True,
        use_u8_dequant=True,
        exclude_cf_from_opt_ema=False,
        compiled_post_bwd=False,
        fused_layer_weighting=False,
        **ov,
    )
    st_opt = sim.trace_stage1_step(
        config_label="sim_test_opt",
        batch_size=8,
        grad_accum=2,
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=False,
        include_whitener=True,
        use_u8_dequant=True,
        exclude_cf_from_opt_ema=True,
        compiled_post_bwd=True,
        fused_layer_weighting=True,
        **ov,
    )

    # FX-traced honest FLOPs must match canonical estimate_encoder_v2_base_step_flops closely
    traced_tot = st_base.traced_honest_flops_fw + st_base.traced_honest_flops_bw
    rel_flops_err = abs(traced_tot - st_base.canonical_model_flops) / max(1.0, st_base.canonical_model_flops)
    max_err = 0.05 if compact else 0.02
    assert rel_flops_err < max_err, f"FX FLOPs vs canonical mismatch: {rel_flops_err:.4f}"

    # Monotonicity invariants: MXU-128 padded >= honest, fused HBM < unfused HBM
    assert (st_base.traced_mxu128_flops_fw + st_base.traced_mxu128_flops_bw) >= traced_tot
    assert (st_base.fused_hbm_bytes_fw + st_base.fused_hbm_bytes_bw) < (
        st_base.unfused_hbm_bytes_fw + st_base.unfused_hbm_bytes_bw
    )
    assert (st_opt.fused_hbm_bytes_fw + st_opt.fused_hbm_bytes_bw) < (
        st_base.fused_hbm_bytes_fw + st_base.fused_hbm_bytes_bw
    )

    # Every hardware spec yields finite positive MFU, and compiled_post_bwd strictly cuts post_bwd_ms
    for hw_name, hw in sim.HARDWARE_SPECS.items():
        p_base = sim.predict_roofline(st_base, hw, compiled=True, include_ema=True)
        p_opt = sim.predict_roofline(st_opt, hw, compiled=True, include_ema=True)
        assert math.isfinite(p_base.model_mfu_pct) and p_base.model_mfu_pct > 0.0
        assert math.isfinite(p_opt.model_mfu_pct) and p_opt.model_mfu_pct > p_base.model_mfu_pct, (
            f"Expected optimized Stage-1 loop to beat baseline MFU on {hw_name}: {p_opt.model_mfu_pct} <= {p_base.model_mfu_pct}"
        )
        assert p_opt.post_bwd_ms < p_base.post_bwd_ms


def test_fx_roofline_simulator_invariants_and_monotonicity():
    """Verify calibrated FX roofline simulator FLOPs exactness, MXU-128 monotonicity, HBM fusion, and post_bwd savings (compact CPU dims)."""
    _assert_fx_roofline_simulator_invariants(compact=True)


@pytest.mark.slow
def test_fx_roofline_simulator_full_width_v22_base_contract():
    """Full-width 130M v2.2-base FX roofline simulator FLOPs (<2%) and HBM/MFU monotonicity contract."""
    _assert_fx_roofline_simulator_invariants(compact=False)



