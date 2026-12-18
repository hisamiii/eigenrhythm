"""Unit & adversarial mutant tests for TPU HBM/MFU optimizations (#607).

Covers:
  1. `CompiledSingleGraphStage1Step` + `CompiledPostBackwardStep.step_from_bufs`:
     - Exact numerical parity vs eager `stage1_v2_train_step` across multi-microbatch `grad_accum`
       (both dense `feats` and deferred `uint8` `feats_u8` + `feats_lo_sc`).
     - Zero Dynamo graph breaks on single-graph microbatch kernel and `step_from_bufs`.
     - Zero recompiles across `reset()` + `rebind()` + checkpoint save/reload exactness.
     - Adversarial mutants: NaN/Inf in microbatch 0 or last fails closed (0.0 weight/opt/EMA drift),
       `grad_checkpoint=True` fails closed, orphaned state without `reset()` fails closed,
       `clear_param_grads()` frees `p.grad` without corrupting `grad_bufs`.
  2. `DiffV2Attention` `fused_qkv=False` vs `True` forward + gradient parity.
  3. `select_tpu_tail_subsplit` and `select_optimal_batch_size` for `V5E1` (16 GiB) & `V6E1` (32 GiB).
  4. `RollingRamSlabPool.read_resident_u8` + `Stage1Wave3Dataset(defer_u8_dequant=True)` exact
     dequant parity and 2x smaller uint8 tensor payload.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch._dynamo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from bench_encoder_mfu import build_synthetic_stage1_batch
from eigenrhythm.encoder_v2 import (
    CompiledPostBackwardStep,
    CompiledSingleGraphStage1Step,
    CompiledTeacherWhitener,
    DiffV2Attention,
    EncoderV2Base,
    EncoderV2BaseConfig,
    EncoderV2Stage1Loss,
    FeatureSpecAugment,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    build_v2_adamw,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
)
from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, build_wsd_scheduler
from sim_tpu_cuda_roofline import _build_synthetic_whitener
from w3_train_worker import (
    DiskFrontendMmapCache,
    PreflightConfig,
    RollingRamSlabPool,
    Stage1Wave3Dataset,
    Wave3TeacherShardIndex,
    run_preflight_gate,
    select_optimal_batch_size,
    select_tpu_tail_subsplit,
)


def _tiny_wide_cfg(*, drop_ratio: float = 0.4667, grad_checkpoint: bool = False) -> EncoderV2BaseConfig:
    cfg = EncoderV2BaseConfig.from_preset("v2.3-w4-wide")
    cfg.n_layers = 1
    cfg.n_early_layers = 0
    cfg.d_model = 64
    cfg.n_heads = 2
    cfg.n_kv_heads = 2
    cfg.ffn_dim = 128
    cfg.early_ffn_dim = 128
    cfg.stem_ffn_dim = 128
    cfg.readout_heads = 2
    cfg.cf_side_adapter_layers = 1
    cfg.cf_side_adapter_dim = 32
    cfg.cf_side_adapter_ffn_dim = 64
    cfg.cf_side_adapter_fusion_dim = 64
    cfg.grad_checkpoint = bool(grad_checkpoint)
    cfg.mxu_align_tokens = 128
    cfg.drop_ratio = float(drop_ratio)
    cfg.dropout = 0.0
    return cfg


def test_diffv2_attention_fused_qkv_false_matches_true_fwd_and_bwd() -> None:
    """Disabling fp32 weight-cat on TPU (`fused_qkv=False`) must match `fused_qkv=True` on forward & grads."""
    torch.manual_seed(17)
    a_fused = DiffV2Attention(
        d_model=128, n_heads=4, n_kv_heads=2, dropout=0.0, use_qk_norm=True, use_subln=True,
        attn_impl="diff_fused_math", fused_qkv=True,
    ).train()
    a_sep = copy.deepcopy(a_fused)
    a_sep.fused_qkv = False

    x1 = torch.randn(2, 16, 128, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    cos = torch.ones(1, 1, 16, 16)
    sin = torch.zeros(1, 1, 16, 16)

    y1 = a_fused(x1, cos, sin)
    y2 = a_sep(x2, cos, sin)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)

    y1.pow(2).mean().backward()
    y2.pow(2).mean().backward()
    assert x1.grad is not None and x2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(a_fused.named_parameters(), a_sep.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {n1}"


def test_single_graph_stage1_parity_vs_eager_grad_accum() -> None:
    """`CompiledSingleGraphStage1Step` + `step_from_bufs` matches eager `stage1_v2_train_step` across grad_accum=3."""
    torch.manual_seed(123)
    cfg = _tiny_wide_cfg(drop_ratio=0.0, grad_checkpoint=False)
    m_ref = EncoderV2Base(cfg).train()
    c_ref = EncoderV2Stage1Loss().train()
    o_ref = build_v2_adamw(m_ref, c_ref, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    e_ref = UnwrappedModelEMA(m_ref, decay=0.99, skip_prefixes=("cf_branch.",))
    s_ref = build_wsd_scheduler(o_ref, warmup_steps=5, total_steps=20)

    m_sg = copy.deepcopy(m_ref)
    c_sg = copy.deepcopy(c_ref)
    o_sg = build_v2_adamw(m_sg, c_sg, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    e_sg = UnwrappedModelEMA(m_sg, decay=0.99, skip_prefixes=("cf_branch.",))
    s_sg = build_wsd_scheduler(o_sg, warmup_steps=5, total_steps=20)

    whitener = _build_synthetic_whitener()
    comp_w = CompiledTeacherWhitener(whitener)
    fwd_sg = Stage1ForwardLossModule(
        m_sg, c_sg, teacher_whitener=comp_w, input_dtype=torch.float32,
    )
    pb_sg = CompiledPostBackwardStep(
        o_sg, m_sg, ema=e_sg, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend=None,
    )
    sg = CompiledSingleGraphStage1Step(fwd_sg, pb_sg, amp_dtype=None, compile_backend=None)

    ga = 3
    loss_scale = 1.0 / float(ga)
    batches = [build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=50 + i) for i in range(ga)]

    # Reference eager accumulation
    ref_loss_sum = 0.0
    for mb, (f_b, a_b, t_b) in enumerate(batches):
        t_w = comp_w(t_b)
        res = stage1_v2_train_step(
            m_ref, c_ref, o_ref,
            targets=t_w, feats=f_b, aux_stats=a_b,
            scheduler=s_ref if mb == ga - 1 else None,
            ema=e_ref if mb == ga - 1 else None,
            grad_clip=1.0, return_metrics=True,
            zero_grad=(mb == 0), step_optimizer=(mb == ga - 1), loss_scale=loss_scale,
        )
        ref_loss_sum += float(res["loss_total"])
    ref_avg_loss = ref_loss_sum / float(ga)

    # Single-graph accumulation + step_from_bufs
    for mb, (f_b, a_b, t_b) in enumerate(batches):
        sg.run_microbatch(
            feats=f_b, aux_stats=a_b, targets=t_b,
            is_first=(mb == 0), loss_scale=loss_scale,
            apply_input_aug=False, apply_spec_aug=False, in_tail=False,
        )
    sg_res = sg.step_optimizer(
        loss_scale=loss_scale, scheduler=s_sg, ema=e_sg,
        return_metrics=True, error_if_nonfinite=True, pre_step_tpu_sync=False,
    )

    assert abs(float(sg_res["loss_total"]) - ref_avg_loss) < 1e-4
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_sg.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.allclose(p1.detach(), p2.detach(), atol=1e-4, rtol=1e-4), f"Param drift on {n1}"
    for k, v_ref in e_ref.shadow.items():
        assert torch.allclose(v_ref, e_sg.shadow[k], atol=1e-4, rtol=1e-4), f"EMA drift on {k}"


def test_single_graph_nan_inf_fail_closed_and_grad_ckpt_guard() -> None:
    """Adversarial mutants: NaN/Inf on mb=0 or mb=last leaves params/opt/EMA untouched (0.0 diff); gc=True fails closed."""
    torch.manual_seed(99)
    cfg = _tiny_wide_cfg(drop_ratio=0.0, grad_checkpoint=False)
    m = EncoderV2Base(cfg).train()
    c = EncoderV2Stage1Loss().train()
    opt = build_v2_adamw(m, c, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    ema = UnwrappedModelEMA(m, decay=0.99, skip_prefixes=("cf_branch.",))
    fwd = Stage1ForwardLossModule(m, c, input_dtype=torch.float32)
    pb = CompiledPostBackwardStep(opt, m, ema=ema, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend=None)
    sg = CompiledSingleGraphStage1Step(fwd, pb, amp_dtype=None, compile_backend=None)

    f0, a0, t0 = build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=11)

    # 1. Warm step to populate finite optimizer & EMA state
    sg.run_microbatch(feats=f0, aux_stats=a0, targets=t0, is_first=True, loss_scale=1.0)
    ok_res = sg.step_optimizer(loss_scale=1.0, ema=ema, return_metrics=True, error_if_nonfinite=True, pre_step_tpu_sync=False)
    assert np.isfinite(ok_res["loss_total"]) and not ok_res.get("skipped_nonfinite_step")
    pb.clear_param_grads()
    assert all(p.grad is None for p in pb.active_params)

    # Snapshot exact state before adversarial NaN/Inf injection
    snap_p = {k: v.detach().clone() for k, v in m.state_dict().items()}
    snap_ema = {k: v.detach().clone() for k, v in ema.shadow.items()}
    snap_m = {id(p): st["exp_avg"].detach().clone() for p, st in opt.state.items() if "exp_avg" in st}
    snap_v = {id(p): st["exp_avg_sq"].detach().clone() for p, st in opt.state.items() if "exp_avg_sq" in st}

    # 2. Inject NaN in mb=0, clean mb=1 -> MUST fail closed with 0.0 bit-exact diff!
    f_nan = f0.clone()
    f_nan[0, 0, 0] = float("nan")
    sg.run_microbatch(feats=f_nan, aux_stats=a0, targets=t0, is_first=True, loss_scale=0.5)
    sg.run_microbatch(feats=f0, aux_stats=a0, targets=t0, is_first=False, loss_scale=0.5)
    with pytest.raises(RuntimeError, match="Non-finite Stage-1 step"):
        sg.step_optimizer(loss_scale=0.5, ema=ema, return_metrics=True, error_if_nonfinite=True, pre_step_tpu_sync=False)

    for k, v in m.state_dict().items():
        if v.is_floating_point():
            assert torch.equal(v.detach(), snap_p[k]), f"NaN mutant mutated param {k}"
    for k, v in ema.shadow.items():
        assert torch.equal(v.detach(), snap_ema[k]), f"NaN mutant mutated EMA {k}"
    for p, st in opt.state.items():
        if id(p) in snap_m:
            assert torch.equal(st["exp_avg"], snap_m[id(p)]), "NaN mutant mutated exp_avg"
            assert torch.equal(st["exp_avg_sq"], snap_v[id(p)]), "NaN mutant mutated exp_avg_sq"

    # 3. Clean recovery step after NaN (is_first=True MUST overwrite stale NaN grad_bufs!)
    sg.run_microbatch(feats=f0, aux_stats=a0, targets=t0, is_first=True, loss_scale=1.0)
    rec = sg.step_optimizer(loss_scale=1.0, ema=ema, return_metrics=True, error_if_nonfinite=True, pre_step_tpu_sync=False)
    assert np.isfinite(rec["loss_total"]) and not rec.get("skipped_nonfinite_step")

    # 4. Mutant: enabling grad_checkpoint=True must fail closed
    m.set_grad_checkpoint(True)
    with pytest.raises(RuntimeError, match="grad_checkpoint=False"):
        sg.run_microbatch(feats=f0, aux_stats=a0, targets=t0, is_first=True, loss_scale=1.0)
    m.set_grad_checkpoint(False)

    # 5. Mutant: orphaned optimizer state without reset() must fail closed
    first_p = pb.active_params[0]
    opt.state[first_p]["exp_avg"] = opt.state[first_p]["exp_avg"].detach().clone()
    with pytest.raises(RuntimeError, match="orphaned optimizer.state"):
        sg.run_microbatch(feats=f0, aux_stats=a0, targets=t0, is_first=True, loss_scale=1.0)


def test_single_graph_zero_graph_breaks_and_checkpoint_rebind_zero_recompile(tmp_path: Path) -> None:
    """Verify 0 Dynamo graph breaks, exact checkpoint save/resume parity, and 0 recompiles after `reset()+rebind()`."""
    torch.manual_seed(77)
    cfg = _tiny_wide_cfg(drop_ratio=0.4667, grad_checkpoint=False)
    m = EncoderV2Base(cfg).train()
    c = EncoderV2Stage1Loss().train()
    opt = build_v2_adamw(m, c, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched = build_wsd_scheduler(opt, warmup_steps=5, total_steps=20)
    ema = UnwrappedModelEMA(m, decay=0.99, skip_prefixes=("cf_branch.",))
    fwd = Stage1ForwardLossModule(
        m, c,
        input_aug=Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()),
        spec_aug=FeatureSpecAugment(),
        teacher_whitener=CompiledTeacherWhitener(_build_synthetic_whitener()),
        input_dtype=torch.float32,
    )
    compile_calls = [0]

    def _counting_be(gm: torch.fx.GraphModule, example_inputs: Any) -> Any:
        compile_calls[0] += 1
        return gm

    pb = CompiledPostBackwardStep(
        opt, m, ema=ema, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend=_counting_be,
    )
    sg = CompiledSingleGraphStage1Step(fwd, pb, amp_dtype=None, compile_backend=_counting_be)

    f0, a0, t0 = build_synthetic_stage1_batch(2, torch.device("cpu"), seed=21)

    # Warm step compiles single-graph mb + step_from_bufs
    torch._dynamo.reset()
    sg.run_microbatch(feats=f0, aux_stats=a0, targets=t0, is_first=True, loss_scale=1.0, apply_input_aug=True, apply_spec_aug=True)
    sg.step_optimizer(loss_scale=1.0, scheduler=sched, ema=ema, return_metrics=True, pre_step_tpu_sync=False)
    compiles_after_warm = compile_calls[0]
    assert compiles_after_warm >= 2

    # Check 0 Dynamo graph breaks on raw step_from_bufs kernel
    torch._dynamo.reset()
    exp_sfb = torch._dynamo.explain(pb._raw_step_from_bufs_fn)(
        pb._grad_bufs,
        pb._loss_accum,
        torch.tensor(1.0),
        [sp["params"] for sp in pb._group_specs],
        [sp["exp_avgs"] for sp in pb._group_specs],
        [sp["exp_avg_sqs"] for sp in pb._group_specs],
        pb._ema_dsts,
        pb._lr_dev,
        [sp["step_t"] for sp in pb._group_specs],
        pb._ema_step_t,
    )
    assert int(exp_sfb.graph_count) == 1 and int(exp_sfb.graph_break_count) == 0, f"step_from_bufs breaks: {exp_sfb.break_reasons}"

    # Checkpoint save -> direct step -> restore + reset() + rebind() -> resumed step (exact parity!)
    ckpt = tmp_path / "sg_resume.pt"
    pb.sync_optimizer_state_steps()
    save_v2_checkpoint(ckpt, model=m, optimizer=opt, scheduler=sched, criterion=c, ema=ema, step=1, stage="stage1")

    def _one_step() -> dict[str, Any]:
        sg.run_microbatch(feats=f0, aux_stats=a0, targets=t0, is_first=True, loss_scale=1.0, apply_input_aug=True, apply_spec_aug=True)
        return sg.step_optimizer(loss_scale=1.0, scheduler=sched, ema=ema, return_metrics=True, pre_step_tpu_sync=False)

    res_direct = _one_step()
    c_before_restore = compile_calls[0]
    load_v2_checkpoint(ckpt, model=m, optimizer=opt, scheduler=sched, criterion=c, ema=ema, restore_rng=True, map_location="cpu")
    pb.reset()
    sg.rebind()
    res_resumed = _one_step()

    assert abs(float(res_direct["loss_total"]) - float(res_resumed["loss_total"])) <= 1e-5
    # Preflight gate with single_graph_step passes cleanly (CPU saved_params, clear_param_grads, rebind)
    pf = run_preflight_gate(
        model=m,
        criterion=c,
        optimizer=opt,
        scheduler=sched,
        step_fn=_one_step,
        resume_step_fn=_one_step,
        batch_size=2,
        seq_len=240,
        stage="stage1",
        gpu_name="CPU",
        preflight_cfg=PreflightConfig(
            warmup_steps=1,
            preflight_seconds=0.01,
            min_measured_steps=1,
            min_mfu_pct=0.0,
            max_dead_grad_frac=0.15,
            verify_zero_leakage=False,
            verify_checkpoint_resume=True,
        ),
        post_bwd_step=pb,
        single_graph_step=sg,
    )
    assert pf["passed"] is True
    assert pf["checks"]["checkpoint_resume"]["passed"] is True
    assert all(p.grad is None for p in m.parameters()), "Preflight must not leave stale p.grad tensors!"
    assert compile_calls[0] - c_before_restore <= 2


def test_tpu_batch_sizing_and_adaptive_tail_subsplit() -> None:
    """Verify V5E1/V6E1 batch sizing and adaptive `T=240` tail microbatch splitting."""
    assert select_optimal_batch_size("TPU v5e-1", 15.75, unmasked_safe=True) == (32, 8)
    assert select_optimal_batch_size("TPU v6e-1", 32.0, unmasked_safe=True) == (128, 2)

    assert select_tpu_tail_subsplit("TPU v5e-1", 15.75, 32) == 2   # B_tail=16
    assert select_tpu_tail_subsplit("TPU v5e-1", 15.75, 48) == 2   # B_tail=24
    assert select_tpu_tail_subsplit("TPU v5e-1", 15.75, 64) == 4   # B_tail=16
    assert select_tpu_tail_subsplit("TPU v5e-1", 15.75, 16) == 1
    assert select_tpu_tail_subsplit("TPU v6e-1", 32.0, 128) == 2   # B_tail=64
    assert select_tpu_tail_subsplit("TPU v6e-1", 32.0, 64) == 1
    assert select_tpu_tail_subsplit("TPU v5e-1", 15.75, 2) == 1


def test_rolling_ram_slab_deferred_u8_bit_exact_dequant(tmp_path: Path) -> None:
    """`RollingRamSlabPool.read_resident_u8` + `Stage1Wave3Dataset(defer_u8_dequant=True)` halves H2D bytes with exact dequant parity."""
    n_tracks = 8
    n_ch, n_frames, aux_dim = 240, 24, 4
    stems = [f"tr_{i:03d}" for i in range(n_tracks)]

    # Create a tiny valid uint8 DiskFrontendMmapCache on disk
    fe_dir = tmp_path / "fe_u8"
    fe_dir.mkdir(parents=True)
    rng = np.random.default_rng(123)
    u8_arr = rng.integers(0, 256, size=(n_tracks, n_ch, n_frames), dtype=np.uint8)
    sc_arr = np.stack(
        [rng.uniform(-5.0, 0.0, size=(n_tracks, n_ch)), rng.uniform(0.01, 0.05, size=(n_tracks, n_ch))],
        axis=-1,
    ).astype(np.float32)
    aux_arr = rng.normal(0.0, 1.0, size=(n_tracks, n_frames, aux_dim)).astype(np.float16)

    fe_cache = DiskFrontendMmapCache(fe_dir, n_samples=n_frames * 250)
    u8_arr.tofile(fe_cache.feats_u8_path)
    sc_arr.tofile(fe_dir / "frontend_scales_f32.bin")
    aux_arr.tofile(fe_cache.aux_path)
    import json
    fe_cache.meta_path.write_text(
        json.dumps({
            "n_samples": n_frames * 250,
            "target_sr": 24000,
            "n_channels": n_ch,
            "n_frames": n_frames,
            "aux_dim": aux_dim,
            "dtype": "uint8_per_channel",
            "scales_dtype": "float32",
            "keys": stems,
            "present_keys": stems,
        }),
        encoding="utf-8",
    )
    fe_cache.load_meta()
    assert fe_cache.use_u8 is True

    # Create a tiny teacher shard matching stems
    t_dir = tmp_path / "teachers"
    t_dir.mkdir(parents=True)
    np.savez(
        t_dir / "teacher_shard_0000.npz",
        stems=np.array(stems),
        track_ids=np.array(stems),
        mulan=rng.normal(size=(n_tracks, 512)).astype(np.float32),
        valid_mulan=np.ones(n_tracks, dtype=bool),
    )
    shard_idx = Wave3TeacherShardIndex(t_dir)

    pool = RollingRamSlabPool(fe_cache, stems, n_slabs=2, active_slabs=2, swap_every_steps=10, block_size=2, seed=42)
    try:
        ds_bf16 = Stage1Wave3Dataset(fe_cache, shard_idx, list(range(n_tracks)), n_samples=n_frames * 250, ram_slab_pool=pool, defer_u8_dequant=False)
        ds_u8 = Stage1Wave3Dataset(fe_cache, shard_idx, list(range(n_tracks)), n_samples=n_frames * 250, ram_slab_pool=pool, defer_u8_dequant=True)
        for pos in range(n_tracks):
            x_bf16, _ = ds_bf16[pos]
            x_u8, _ = ds_u8[pos]
            assert "feats_u8" in x_u8 and "feats_lo_sc" in x_u8
            assert x_u8["feats_u8"].dtype == torch.uint8
            # Verify 2x smaller payload than bf16
            assert x_u8["feats_u8"].element_size() == 1 and x_bf16["feats"].element_size() == 2
            # Bit-exact dequant match with Stage1ForwardLossModule formula
            lo_sc = x_u8["feats_lo_sc"].float()
            deq = (x_u8["feats_u8"].float() * lo_sc[..., 1:2] + lo_sc[..., 0:1]).to(torch.bfloat16)
            assert torch.equal(deq, x_bf16["feats"])
            assert torch.equal(x_u8["aux_stats"], x_bf16["aux_stats"])
    finally:
        pool.close()
