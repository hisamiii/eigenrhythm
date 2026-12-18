"""Unit & adversarial mutant tests for compiled full-step / microbatch-accumulation XLA/TPU Stage-1 path."""

from __future__ import annotations

import ast
import collections
import copy
import inspect
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import torch
import torch._dynamo
from functorch.compile import make_boxed_func
from torch._functorch.aot_autograd import aot_module_simplified
from torch.profiler import ProfilerActivity, profile, record_function

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from bench_encoder_mfu import build_synthetic_stage1_batch
from eigenrhythm.encoder_v2 import (
    CompiledPostBackwardStep,
    EncoderV2Base,
    EncoderV2BaseConfig,
    EncoderV2Stage1Loss,
    FeatureSpecAugment,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    build_v2_adamw,
    stage1_v2_train_step,
)
from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, build_wsd_scheduler
from sim_tpu_cuda_roofline import _build_synthetic_whitener
from w3_train_worker import PreflightConfig, run_preflight_gate


def _tiny_v23_cfg(*, drop_ratio: float = 0.4667, grad_checkpoint: bool = True) -> EncoderV2BaseConfig:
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
    cfg.grad_checkpoint_every = 1
    cfg.grad_checkpoint_early = True
    cfg.mxu_align_tokens = 128
    cfg.drop_ratio = float(drop_ratio)
    cfg.dropout = 0.0
    return cfg


def _make_counting_backend(
    tag: str,
    compile_events: list[tuple[str, str, int]],
    compiled_inv: collections.Counter[str],
):
    def backend(gm: torch.fx.GraphModule, example_inputs: Any) -> Any:
        compile_events.append((tag, "dynamo", len(list(gm.graph.nodes))))

        def fw_compiler(fw_gm: torch.fx.GraphModule, _fw_inputs: Any) -> Any:
            compile_events.append((tag, "aot_fw", len(list(fw_gm.graph.nodes))))

            def wrapped_fw(*args: Any) -> Any:
                compiled_inv[f"{tag}:fw"] += 1
                with record_function("__COMPILED_REGION__"):
                    return fw_gm(*args)

            return make_boxed_func(wrapped_fw)

        def bw_compiler(bw_gm: torch.fx.GraphModule, _bw_inputs: Any) -> Any:
            compile_events.append((tag, "aot_bw", len(list(bw_gm.graph.nodes))))

            def wrapped_bw(*args: Any) -> Any:
                compiled_inv[f"{tag}:bw"] += 1
                with record_function("__COMPILED_REGION__"):
                    return bw_gm(*args)

            return make_boxed_func(wrapped_bw)

        return aot_module_simplified(
            gm,
            example_inputs,
            fw_compiler=fw_compiler,
            bw_compiler=bw_compiler,
            keep_inference_input_mutations=True,
        )

    return backend


def _count_eager_device_ops(prof: Any) -> collections.Counter[str]:
    events = prof.events()
    comp_iv = [(e.time_range.start, e.time_range.end) for e in events if e.name == "__COMPILED_REGION__"]
    metadata = {"aten::detach", "aten::detach_", "aten::lift_fresh"}
    eager_dev: collections.Counter[str] = collections.Counter()
    for e in events:
        if not e.name.startswith("aten::") or e.name in metadata:
            continue
        s, en = e.time_range.start, e.time_range.end
        if any(cs <= s and en <= ce for cs, ce in comp_iv):
            continue
        eager_dev[e.name] += 1
    return eager_dev


def test_compiled_fullstep_zero_graph_breaks() -> None:
    """Verify 0 Dynamo graph breaks on Stage1ForwardLossModule (T=128 & T=240) + accum + step_accum."""
    torch.manual_seed(42)
    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), seed=42)

    m0 = EncoderV2Base(_tiny_v23_cfg()).train()
    c0 = EncoderV2Stage1Loss().train()
    o0 = build_v2_adamw(m0, c0, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    e0 = UnwrappedModelEMA(m0, decay=0.99, skip_prefixes=("cf_branch.",))
    fwd0 = Stage1ForwardLossModule(
        m0,
        c0,
        input_aug=Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()),
        spec_aug=FeatureSpecAugment(),
        tail_input_aug=Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig.mono_only()),
        teacher_whitener=_build_synthetic_whitener(),
        input_dtype=torch.float32,
    )
    pb0 = CompiledPostBackwardStep(o0, m0, ema=e0, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend=None)
    stage1_v2_train_step(
        m0, c0, o0, targets=targets, feats=feats, aux_stats=aux, compiled_step_module=fwd0,
        ema=e0, post_bwd_step=pb0, return_metrics=False,
    )

    torch._dynamo.reset()
    m0.set_drop_ratio(0.4667)
    exp_128 = torch._dynamo.explain(fwd0)(feats, aux, targets, apply_input_aug=True, apply_spec_aug=True, in_tail=False)
    assert int(exp_128.graph_count) == 1 and int(exp_128.graph_break_count) == 0, f"T=128 breaks: {exp_128.break_reasons}"

    torch._dynamo.reset()
    m0.set_drop_ratio(0.0)
    exp_240 = torch._dynamo.explain(fwd0)(feats, aux, targets, apply_input_aug=True, apply_spec_aug=False, in_tail=True)
    assert int(exp_240.graph_count) == 1 and int(exp_240.graph_break_count) == 0, f"T=240 breaks: {exp_240.break_reasons}"

    fake_grads = tuple(torch.randn_like(p) for p in pb0.active_params)
    torch._dynamo.reset()
    exp_acc = torch._dynamo.explain(pb0._raw_accum_fn)(
        fake_grads, pb0._grad_bufs, pb0._loss_accum, torch.tensor(1.0), pb0._true_t
    )
    assert int(exp_acc.graph_count) == 1 and int(exp_acc.graph_break_count) == 0, f"accum breaks: {exp_acc.break_reasons}"

    torch._dynamo.reset()
    exp_step = torch._dynamo.explain(pb0._raw_step_accum_fn)(
        fake_grads,
        pb0._grad_bufs,
        pb0._loss_accum,
        torch.tensor(1.0),
        pb0._false_t,
        torch.tensor(0.5),
        [sp["params"] for sp in pb0._group_specs],
        [sp["exp_avgs"] for sp in pb0._group_specs],
        [sp["exp_avg_sqs"] for sp in pb0._group_specs],
        pb0._ema_dsts,
        pb0._lr_dev,
        [sp["step_t"] for sp in pb0._group_specs],
        pb0._ema_step_t,
    )
    assert int(exp_step.graph_count) == 1 and int(exp_step.graph_break_count) == 0, f"step_accum breaks: {exp_step.break_reasons}"


@pytest.mark.parametrize("ga", [2, 6])
def test_compiled_fullstep_zero_graph_breaks_and_bounded_10step_recompiles(ga: int) -> None:
    """Verify 0 eager AccumulateGrad/aliasing ops and <=4 Dynamo compiles over 10 steps (T=128 -> reset -> T=240)."""
    torch.manual_seed(42)
    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), seed=42)

    # 10-step trace for grad_accum in (2, 6):
    # step 0 metrics=True, steps 1..6 T=128 with checkpoint+EMA restore + reset() before step 4, steps 7..9 T=240 tail
    for ga in (ga,):
        torch._dynamo.reset()
        compile_events: list[tuple[str, str, int]] = []
        compiled_inv: collections.Counter[str] = collections.Counter()

        m = EncoderV2Base(_tiny_v23_cfg()).train()
        c = EncoderV2Stage1Loss().train()
        opt = build_v2_adamw(m, c, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
        sched = build_wsd_scheduler(opt, warmup_steps=5, total_steps=20)
        ema = UnwrappedModelEMA(m, decay=0.99, skip_prefixes=("cf_branch.",))
        fwd = Stage1ForwardLossModule(
            m,
            c,
            input_aug=Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()),
            spec_aug=FeatureSpecAugment(),
            tail_input_aug=Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig.mono_only()),
            teacher_whitener=_build_synthetic_whitener(),
            input_dtype=torch.float32,
        )
        cfwd = torch.compile(fwd, backend=_make_counting_backend("fwd_loss", compile_events, compiled_inv), dynamic=False)
        pb = CompiledPostBackwardStep(
            opt,
            m,
            ema=ema,
            grad_clip=1.0,
            skip_ema_prefixes=("cf_branch.",),
            compile_backend=_make_counting_backend("post_bwd", compile_events, compiled_inv),
        )
        loss_scale = 1.0 / float(ga)
        for step in range(10):
            in_tail = step >= 7
            m.set_drop_ratio(0.0 if in_tail else 0.4667)
            want_metrics = step == 0
            if step == 4:
                pb.sync_optimizer_state_steps()
                for st in opt.state.values():
                    if "exp_avg" in st:
                        st["exp_avg"] = st["exp_avg"].detach().clone()
                    if "exp_avg_sq" in st:
                        st["exp_avg_sq"] = st["exp_avg_sq"].detach().clone()
                ema.load_state_dict(
                    {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                        for k, v in ema.state_dict().items()
                    }
                )
                pb.reset()

            ev0 = len(compile_events)
            compiled_inv.clear()
            if step in (2, 8):
                with profile(activities=[ProfilerActivity.CPU]) as prof:
                    for mb in range(ga):
                        stage1_v2_train_step(
                            m, c, opt, targets=targets, feats=feats, aux_stats=aux,
                            compiled_step_module=cfwd, apply_input_aug=True, apply_spec_aug=(not in_tail),
                            in_tail=in_tail, scheduler=sched if mb == ga - 1 else None,
                            ema=ema if mb == ga - 1 else None, grad_clip=1.0,
                            return_metrics=(want_metrics and mb == ga - 1),
                            error_if_nonfinite=(want_metrics and mb == ga - 1),
                            zero_grad=(mb == 0), step_optimizer=(mb == ga - 1),
                            loss_scale=loss_scale, post_bwd_step=pb,
                        )
                eager_dev = _count_eager_device_ops(prof)
                # Zero eager AccumulateGrad (`aten::add_`), zero aliasing `empty`/`set_`, only tiny lr_vec copy!
                assert eager_dev.get("aten::add_", 0) == 0, f"Unexpected eager AccumulateGrad add_: {eager_dev}"
                assert eager_dev.get("aten::set_", 0) == 0, f"Unexpected aliasing set_: {eager_dev}"
                assert eager_dev.get("aten::empty", 0) == 0, f"Unexpected aliasing empty: {eager_dev}"
                assert eager_dev.get("aten::copy_", 0) <= 1, f"Expected <=1 H2D lr copy_, got: {eager_dev}"
                assert sum(eager_dev.values()) <= 10, f"Too many steady-state eager ops: {eager_dev}"
            else:
                for mb in range(ga):
                    stage1_v2_train_step(
                        m, c, opt, targets=targets, feats=feats, aux_stats=aux,
                        compiled_step_module=cfwd, apply_input_aug=True, apply_spec_aug=(not in_tail),
                        in_tail=in_tail, scheduler=sched if mb == ga - 1 else None,
                        ema=ema if mb == ga - 1 else None, grad_clip=1.0,
                        return_metrics=(want_metrics and mb == ga - 1),
                        error_if_nonfinite=(want_metrics and mb == ga - 1),
                        zero_grad=(mb == 0), step_optimizer=(mb == ga - 1),
                        loss_scale=loss_scale, post_bwd_step=pb,
                    )
            if step == 4:
                assert len(compile_events) == ev0, f"Preflight reset() triggered unexpected recompiles: {compile_events[ev0:]}"
            assert compiled_inv["fwd_loss:fw"] == ga and compiled_inv["fwd_loss:bw"] == ga
            assert compiled_inv["post_bwd:fw"] == ga  # (ga - 1) accum + 1 fused post_bwd

        n_dyn = sum(1 for e in compile_events if e[1] == "dynamo")
        n_aot = sum(1 for e in compile_events if e[1] in ("aot_fw", "aot_bw"))
        assert n_dyn == 4, f"[ga={ga}] Expected 4 Dynamo frames (T=128 fwd, accum, step_accum, T=240 fwd), got {n_dyn}: {compile_events}"
        assert n_aot == 6, f"[ga={ga}] Expected 6 AOT graphs, got {n_aot}: {compile_events}"


@pytest.mark.parametrize("grad_accum", [2, 6])
def test_compiled_fullstep_grad_accum_exact_parity(grad_accum: int) -> None:
    """Verify exact 3-step numerical parity (<1e-5) vs eager grad_accum (including log-step metrics and cf_branch isolation)."""
    torch._dynamo.reset()
    torch.manual_seed(77)
    cfg = _tiny_v23_cfg(drop_ratio=0.0, grad_checkpoint=True)
    m_ref = EncoderV2Base(cfg).train()
    c_ref = EncoderV2Stage1Loss().train()
    m_new = copy.deepcopy(m_ref).train()
    c_new = copy.deepcopy(c_ref).train()

    opt_ref = build_v2_adamw(m_ref, c_ref, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched_ref = build_wsd_scheduler(opt_ref, warmup_steps=5, total_steps=20)
    ema_ref = UnwrappedModelEMA(m_ref, decay=0.99, skip_prefixes=("cf_branch.",))

    opt_new = build_v2_adamw(m_new, c_new, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched_new = build_wsd_scheduler(opt_new, warmup_steps=5, total_steps=20)
    ema_new = UnwrappedModelEMA(m_new, decay=0.99, skip_prefixes=("cf_branch.",))

    cf_init = {n: p.detach().clone() for n, p in m_new.named_parameters() if n.startswith("cf_branch.")}
    fwd_new = Stage1ForwardLossModule(m_new, c_new, input_dtype=torch.float32)
    compiled_fwd = torch.compile(fwd_new, backend="aot_eager", dynamic=False)
    pb = CompiledPostBackwardStep(
        opt_new, m_new, ema=ema_new, grad_clip=1.0, skip_ema_prefixes=("cf_branch.",), compile_backend="aot_eager"
    )

    batches = [build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=200 + i) for i in range(grad_accum * 3)]
    loss_scale = 1.0 / float(grad_accum)
    for step in range(3):
        mb_sum_ref: torch.Tensor | None = None
        for mb in range(grad_accum):
            feats, aux, targets = batches[step * grad_accum + mb]
            is_first = mb == 0
            is_last = mb == grad_accum - 1
            r_ref = stage1_v2_train_step(
                m_ref, c_ref, opt_ref, targets=targets, feats=feats, aux_stats=aux,
                scheduler=sched_ref if is_last else None, ema=ema_ref if is_last else None,
                grad_clip=1.0, return_metrics=(step == 0 and is_last), error_if_nonfinite=(step == 0 and is_last),
                zero_grad=is_first, step_optimizer=is_last, loss_scale=loss_scale,
                prior_loss_tensor=mb_sum_ref if is_last else None,
            )
            if not is_last:
                lt = r_ref.get("_loss_tensor")
                if isinstance(lt, torch.Tensor):
                    mb_sum_ref = lt if mb_sum_ref is None else (mb_sum_ref + lt)
            r_new = stage1_v2_train_step(
                m_new, c_new, opt_new, targets=targets, feats=feats, aux_stats=aux,
                compiled_step_module=compiled_fwd,
                scheduler=sched_new if is_last else None, ema=ema_new if is_last else None,
                grad_clip=1.0, return_metrics=(step == 0 and is_last), error_if_nonfinite=(step == 0 and is_last),
                zero_grad=is_first, step_optimizer=is_last, loss_scale=loss_scale,
                post_bwd_step=pb,
            )
            if step == 0 and is_last:
                assert abs(float(r_ref["loss_total"]) - float(r_new["loss_total"])) < 1e-5
                assert abs(float(r_ref["grad_norm"]) - float(r_new["grad_norm"])) < 1e-5
                assert abs(float(r_ref["ema_decay"]) - float(r_new["ema_decay"])) < 1e-6

    pb.sync_optimizer_state_steps()
    max_p_diff = max(float((pr - pn).abs().max().item()) for pr, pn in zip(m_ref.parameters(), m_new.parameters(), strict=True))
    max_c_diff = max(float((pr - pn).abs().max().item()) for pr, pn in zip(c_ref.parameters(), c_new.parameters(), strict=True))
    max_ema_diff = max(float((ema_ref.shadow[k] - ema_new.shadow[k]).abs().max().item()) for k in ema_ref.shadow)
    assert max_p_diff < 1e-5, f"max_param_diff={max_p_diff}"
    assert max_c_diff < 1e-5, f"max_crit_diff={max_c_diff}"
    assert max_ema_diff < 1e-5, f"max_ema_diff={max_ema_diff}"
    assert ema_new.num_updates == 3
    for n, p0 in cf_init.items():
        assert torch.equal(ema_new.shadow[n], p0)


@pytest.mark.parametrize("grad_clip", [1.0, 0.0])
def test_compiled_fullstep_nan_inf_fail_closed_all_microbatches_and_recovery(grad_clip: float) -> None:
    """Adversarial mutant: NaN/+Inf/-Inf in mb=0 OR mb=last (with error_if_nonfinite False/True and grad_clip 1.0/0.0) mutates 0 params/EMA/moments/steps, and next clean step recovers."""
    torch._dynamo.reset()
    torch.manual_seed(91)
    cfg = _tiny_v23_cfg(drop_ratio=0.0, grad_checkpoint=False)
    m = EncoderV2Base(cfg).train()
    c = EncoderV2Stage1Loss().train()
    opt = build_v2_adamw(m, c, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched = build_wsd_scheduler(opt, warmup_steps=5, total_steps=20)
    ema = UnwrappedModelEMA(m, decay=0.99, skip_prefixes=("cf_branch.",))
    fwd = Stage1ForwardLossModule(m, c, input_dtype=torch.float32)
    cfwd = torch.compile(fwd, backend="aot_eager", dynamic=False)
    pb = CompiledPostBackwardStep(
        opt, m, ema=ema, grad_clip=grad_clip, skip_ema_prefixes=("cf_branch.",), compile_backend="aot_eager"
    )

    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=91)
    ga = 2
    loss_scale = 0.5

    # Step 1: clean finite step so moments, steps, and EMA are non-zero
    for mb in range(ga):
        stage1_v2_train_step(
            m, c, opt, targets=targets, feats=feats, aux_stats=aux,
            compiled_step_module=cfwd, scheduler=sched if mb == 1 else None, ema=ema if mb == 1 else None,
            grad_clip=grad_clip, return_metrics=False, error_if_nonfinite=False,
            zero_grad=(mb == 0), step_optimizer=(mb == 1), loss_scale=loss_scale, post_bwd_step=pb,
        )
    pb.sync_optimizer_state_steps()
    assert ema.num_updates == 1

    snap_m = {n: p.detach().clone() for n, p in m.named_parameters()}
    snap_c = {n: p.detach().clone() for n, p in c.named_parameters()}
    snap_ema = {k: v.detach().clone() for k, v in ema.shadow.items()}
    snap_exp_avg = {id(p): opt.state[p]["exp_avg"].detach().clone() for p in pb.active_params}
    snap_exp_sq = {id(p): opt.state[p]["exp_avg_sq"].detach().clone() for p in pb.active_params}
    snap_steps = [sp["step_t"].detach().clone() for sp in pb._group_specs]
    snap_ema_step = pb._ema_step_t.detach().clone()  # type: ignore[union-attr]

    def _assert_zero_mutations(label: str) -> None:
        for n, p in m.named_parameters():
            assert torch.equal(p, snap_m[n]), f"{label}: model param {n} mutated!"
        for n, p in c.named_parameters():
            assert torch.equal(p, snap_c[n]), f"{label}: crit param {n} mutated!"
        for k, v in ema.shadow.items():
            assert torch.equal(v, snap_ema[k]), f"{label}: ema shadow {k} mutated!"
        for p in pb.active_params:
            assert torch.equal(opt.state[p]["exp_avg"], snap_exp_avg[id(p)]), f"{label}: exp_avg mutated!"
            assert torch.equal(opt.state[p]["exp_avg_sq"], snap_exp_sq[id(p)]), f"{label}: exp_avg_sq mutated!"
        for sp, s0 in zip(pb._group_specs, snap_steps, strict=True):
            assert torch.equal(sp["step_t"], s0), f"{label}: step_t mutated!"
        assert torch.equal(pb._ema_step_t, snap_ema_step), f"{label}: ema_step_t mutated!"  # type: ignore[arg-type]

    # Mutant A: mb=0 poisoned with NaN / +Inf (mb=1 clean) under silent steady-state (error_if_nonfinite=False)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_feats = feats.clone()
        bad_feats[0, 0, 0] = bad_val
        stage1_v2_train_step(
            m, c, opt, targets=targets, feats=bad_feats, aux_stats=aux,
            compiled_step_module=cfwd, grad_clip=grad_clip, return_metrics=False, error_if_nonfinite=False,
            zero_grad=True, step_optimizer=False, loss_scale=loss_scale, post_bwd_step=pb,
        )
        stage1_v2_train_step(
            m, c, opt, targets=targets, feats=feats, aux_stats=aux,
            compiled_step_module=cfwd, scheduler=None, ema=ema, grad_clip=grad_clip,
            return_metrics=False, error_if_nonfinite=False,
            zero_grad=False, step_optimizer=True, loss_scale=loss_scale, post_bwd_step=pb,
        )
        _assert_zero_mutations(f"mb0_silent_{bad_val}")

    # Mutant B: mb=1 poisoned with NaN under error_if_nonfinite=True -> raises RuntimeError AND 0 mutations
    bad_feats = feats.clone()
    bad_feats[0, 0, 0] = float("nan")
    stage1_v2_train_step(
        m, c, opt, targets=targets, feats=feats, aux_stats=aux,
        compiled_step_module=cfwd, grad_clip=grad_clip, return_metrics=False, error_if_nonfinite=False,
        zero_grad=True, step_optimizer=False, loss_scale=loss_scale, post_bwd_step=pb,
    )
    with pytest.raises(RuntimeError, match="Non-finite Stage-1 step"):
        stage1_v2_train_step(
            m, c, opt, targets=targets, feats=bad_feats, aux_stats=aux,
            compiled_step_module=cfwd, scheduler=sched, ema=ema, grad_clip=grad_clip,
            return_metrics=True, error_if_nonfinite=True,
            zero_grad=False, step_optimizer=True, loss_scale=loss_scale, post_bwd_step=pb,
        )
    _assert_zero_mutations("mb1_error_if_nonfinite")

    # Mutant C: direct poisoned grad_bufs / step_from_grads with +Inf grad & finite loss -> 0 mutations
    bad_grads = tuple(torch.randn_like(p) * 0.01 for p in pb.active_params)
    bad_grads[0].view(-1)[0] = float("inf")
    pb.accumulate_microbatch(bad_grads, torch.tensor(1.0), is_first=True)
    clean_grads = tuple(torch.randn_like(p) * 0.01 for p in pb.active_params)
    tot_n, _eff_l = pb.step_from_grads(clean_grads, torch.tensor(1.0), is_first=False, loss_scale=0.5)
    assert not bool(torch.isfinite(tot_n).item())
    _assert_zero_mutations("direct_inf_grad_mb0")

    # Recovery: next clean step (mb=0 is_first=True overwrites stale NaN/Inf in grad_bufs!) advances to step 2
    for mb in range(ga):
        res_rec = stage1_v2_train_step(
            m, c, opt, targets=targets, feats=feats, aux_stats=aux,
            compiled_step_module=cfwd, scheduler=sched if mb == 1 else None, ema=ema if mb == 1 else None,
            grad_clip=grad_clip, return_metrics=(mb == 1), error_if_nonfinite=(mb == 1),
            zero_grad=(mb == 0), step_optimizer=(mb == 1), loss_scale=loss_scale, post_bwd_step=pb,
        )
    assert "skipped_nonfinite_step" not in res_rec
    pb.sync_optimizer_state_steps()
    assert ema.num_updates == 2
    assert all(float(sp["step_t"].item()) == 2.0 for sp in pb._group_specs)


def test_compiled_fullstep_preflight_gate_and_orphaned_state_fail_closed(tmp_path: Path) -> None:
    """Verify full run_preflight_gate with compiled grad_accum + Check 2 dead-grad health + Check 3 resume + reset() + orphaned-state guard."""
    torch._dynamo.reset()
    torch.manual_seed(55)
    cfg = _tiny_v23_cfg(drop_ratio=0.0, grad_checkpoint=False)
    m = EncoderV2Base(cfg).train()
    c = EncoderV2Stage1Loss().train()
    opt = build_v2_adamw(m, c, lr=3e-4, weight_decay=0.05, stage="stage1", exclude_cf_in_stage1=True)
    sched = build_wsd_scheduler(opt, warmup_steps=5, total_steps=20)
    ema = UnwrappedModelEMA(m, decay=0.99, skip_prefixes=("cf_branch.",))

    compile_events: list[tuple[str, str, int]] = []
    compiled_inv: collections.Counter[str] = collections.Counter()
    fwd = Stage1ForwardLossModule(m, c, input_dtype=torch.float32)
    cfwd = torch.compile(fwd, backend=_make_counting_backend("fwd_loss", compile_events, compiled_inv), dynamic=False)
    pb = CompiledPostBackwardStep(
        opt,
        m,
        ema=ema,
        grad_clip=1.0,
        skip_ema_prefixes=("cf_branch.",),
        compile_backend=_make_counting_backend("post_bwd", compile_events, compiled_inv),
    )

    feats, aux, targets = build_synthetic_stage1_batch(2, torch.device("cpu"), t_frames=144, seed=55)
    gate_calls = [0]

    def _step_fn() -> dict[str, Any]:
        gate_calls[0] += 1
        want_m = gate_calls[0] <= 2
        res: dict[str, Any] = {}
        for mb in range(2):
            res = stage1_v2_train_step(
                m, c, opt, targets=targets, feats=feats, aux_stats=aux,
                compiled_step_module=cfwd, scheduler=sched if mb == 1 else None, ema=ema if mb == 1 else None,
                grad_clip=1.0, return_metrics=(want_m and mb == 1), error_if_nonfinite=False,
                zero_grad=(mb == 0), step_optimizer=(mb == 1), loss_scale=0.5, post_bwd_step=pb,
            )
        return res

    def _resume_step_fn() -> dict[str, Any]:
        return stage1_v2_train_step(
            m, c, opt, targets=targets, feats=feats, aux_stats=aux,
            scheduler=sched, grad_clip=1.0, return_metrics=True,
        )

    pre_ema = {k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in ema.state_dict().items()}
    report = run_preflight_gate(
        model=m,
        criterion=c,
        optimizer=opt,
        scheduler=sched,
        step_fn=_step_fn,
        resume_step_fn=_resume_step_fn,
        batch_size=4,
        seq_len=240,
        stage="stage1",
        gpu_name="CPU",
        preflight_cfg=PreflightConfig(
            preflight_seconds=0.05,
            min_mfu_pct=0.0,
            warmup_steps=2,
            min_measured_steps=2,
            verify_zero_leakage=False,
            verify_checkpoint_resume=True,
            max_dead_grad_frac=0.10,
        ),
        report_path=tmp_path / "pf.json",
        post_bwd_step=pb,
    )
    assert report["passed"] is True
    assert report["checks"]["neural_health"]["passed"] is True
    assert report["checks"]["neural_health"]["dead_grad_frac"] <= 0.10
    assert report["checks"]["checkpoint_resume"]["passed"] is True

    # Post-preflight EMA restore + reset() must rebind cleanly with ZERO new compilations!
    ema.load_state_dict(pre_ema)
    pb.reset()
    ev_before_post_pf = len(compile_events)
    for mb in range(2):
        stage1_v2_train_step(
            m, c, opt, targets=targets, feats=feats, aux_stats=aux,
            compiled_step_module=cfwd, scheduler=sched if mb == 1 else None, ema=ema if mb == 1 else None,
            grad_clip=1.0, return_metrics=(mb == 1), error_if_nonfinite=(mb == 1),
            zero_grad=(mb == 0), step_optimizer=(mb == 1), loss_scale=0.5, post_bwd_step=pb,
        )
    assert len(compile_events) == ev_before_post_pf, (
        f"Post-preflight reset() caused unexpected recompilation: {compile_events[ev_before_post_pf:]}"
    )

    # Orphaned optimizer.state guard MUST fail closed if state is replaced without reset()
    p0 = pb.active_params[0]
    opt.state[p0]["exp_avg"] = opt.state[p0]["exp_avg"].detach().clone()
    with pytest.raises(RuntimeError, match="orphaned optimizer.state"):
        pb.accumulate_microbatch(tuple(torch.zeros_like(p) for p in pb.active_params), torch.tensor(1.0), is_first=True)
    pb.reset()


def test_compiled_fullstep_torchtpu214_safe_ops_contract() -> None:
    """Guardrail: CompiledPostBackwardStep must never call TorchTPU 2.14 incompatible _foreach_addcmul_/_foreach_addcdiv_ or .fill_() on device scalars."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(CompiledPostBackwardStep)))
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "_foreach_addcmul_" not in called_attrs
    assert "_foreach_addcdiv_" not in called_attrs
    assert "fill_" not in called_attrs
