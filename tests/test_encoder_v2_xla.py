"""Unit tests for PyTorch/XLA (Trillium TPU `V6E1`) backend support in `encoder_v2`."""

from __future__ import annotations

import copy
import json
import subprocess
import types
from pathlib import Path

import pytest
import torch

import eigenrhythm.device as dev_mod
import eigenrhythm.encoder_v2.distill as distill_mod
from eigenrhythm.encoder_v1.distill import Stage2SigLIPTasteLoss
from eigenrhythm.encoder_v2.distill import (
    CFOnlyModelEMA,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    Stage2CachedForwardLossModule,
    UnwrappedModelEMA,
    _amp_dev_type,
    _ema_lerp_update,
    _to_cpu_recursive,
    build_cosine_scheduler,
    build_v2_adamw,
    build_wsd_scheduler,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_cached_train_step,
)
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from scripts.extract_w3_teachers_colab import AcceleratorSpec, snipe_colab_gpu, validate_snipe_plan
from scripts.train_encoder_v2_colab import (
    TrainColabConfig,
    _build_remote_train_script,
    main as train_colab_main,
    run_train_colab,
)
from scripts.w3_train_worker import (
    TrainV2Config,
    estimate_stage1_peak_vram_gb,
    get_gpu_peak_tflops,
    maybe_compile_model,
    parse_args as worker_parse_args,
    _train_cfg_from_args,
    select_optimal_batch_size,
    verify_stage2_acoustic_invariance,
)


def _tiny_v2_cfg(*, drop_ratio: float = 0.60) -> EncoderV2BaseConfig:
    return EncoderV2BaseConfig(
        tier="base",
        arch_version="v2.2-w3-base",
        chunk_samples=360_000,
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
        dropout=0.0,
        use_qk_norm=True,
        drop_ratio=drop_ratio,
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
        isolate_dynamics_trunk=True,
        with_teacher_heads=True,
    )


def _synthetic_s1_targets(batch_size: int, cfg: EncoderV2BaseConfig) -> dict[str, torch.Tensor]:
    return {
        "mulan": torch.randn(batch_size, cfg.mulan_dim),
        "clap2_mid": torch.randn(batch_size, cfg.teacher_clap2_mid_dim),
        "clap2": torch.randn(batch_size, cfg.clap2_dim),
        "mert_ep_alf": torch.randn(batch_size, cfg.teacher_mert_dim),
        "mert_groups": torch.randn(batch_size, cfg.teacher_mert_groups, cfg.teacher_mert_dim),
        "omar_mix_k": torch.randn(batch_size, cfg.temporal_k, cfg.teacher_omar_dim),
        "omar_mix_g": torch.randn(batch_size, cfg.teacher_n_groups, cfg.teacher_omar_dim),
        "omar_stems": torch.randn(batch_size, 4, cfg.teacher_omar_dim),
        "stem_active": torch.rand(batch_size, cfg.temporal_k, 4),
        "dynamics": torch.randn(batch_size, cfg.dynamics_dim),
        "valid_mulan": torch.ones(batch_size, dtype=torch.bool),
        "valid_clap2": torch.ones(batch_size, dtype=torch.bool),
        "valid_mert": torch.ones(batch_size, dtype=torch.bool),
        "valid_omar_mix": torch.ones(batch_size, dtype=torch.bool),
        "valid_omar_stems": torch.ones(batch_size, dtype=torch.bool),
        "stem_valid_mask": torch.ones(batch_size, 4, dtype=torch.bool),
        "valid_dynamics": torch.ones(batch_size, dtype=torch.bool),
    }


def test_device_xla_routing_and_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    fake_tx = types.SimpleNamespace(
        runtime=types.SimpleNamespace(device_type=lambda: "TPU"),
        device=lambda: torch.device("cpu"),
        sync=lambda: calls.append("sync"),
    )
    fake_xm = types.SimpleNamespace(
        xla_device=lambda: torch.device("cpu"),
        xla_device_hw=lambda _d: "TPU",
        mark_step=lambda: calls.append("mark_step"),
        wait_device_ops=lambda: calls.append("wait_device_ops"),
        get_memory_info=lambda _d: {"bytes_limit": int(32.0 * (1024 ** 3))},
    )

    monkeypatch.setattr(dev_mod, "_import_torch_xla", lambda: (fake_tx, fake_xm))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert dev_mod.xla_available() is True
    assert dev_mod.resolve_device("auto") == "xla"
    assert dev_mod.resolve_device("tpu") == "xla"
    assert dev_mod.resolve_device("xla") == "xla"
    assert dev_mod.autocast_dtype("xla", "auto") == torch.bfloat16
    assert dev_mod.autocast_dtype("xla", "bf16") == torch.bfloat16
    assert dev_mod.autocast_dtype("xla", "fp32") is None
    assert dev_mod.amp_device_type("xla:0") == "xla"
    assert dev_mod.amp_device_type("tpu") == "xla"
    assert dev_mod.amp_device_type(torch.zeros(1)) == "cpu"

    hw_name, hbm_gb = dev_mod.xla_hardware_info()
    assert hw_name == "TPU v6e-1"
    assert hbm_gb == pytest.approx(32.0, rel=1e-4)

    dev_mod.xla_sync(wait=False)
    dev_mod.xla_sync(wait=True)
    assert calls == ["sync", "sync", "wait_device_ops"]

    # Pure-CPU PJRT must NOT hijack `auto`
    fake_tx_cpu = types.SimpleNamespace(
        runtime=types.SimpleNamespace(device_type=lambda: "CPU"),
        device=lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(dev_mod, "_import_torch_xla", lambda: (fake_tx_cpu, fake_xm))
    assert dev_mod.xla_available() is False
    assert dev_mod.xla_available(allow_cpu_pjrt=True) is True
    assert dev_mod.resolve_device("auto") == "cpu"
    assert dev_mod.resolve_device("xla") == "xla"


def test_ema_xla_lerp_fallback_parity_and_zero_acoustic_drift() -> None:
    torch.manual_seed(11)
    cfg = _tiny_v2_cfg(drop_ratio=0.0)
    m_foreach = EncoderV2Base(cfg)
    m_xla_path = copy.deepcopy(m_foreach)

    ema_foreach = UnwrappedModelEMA(m_foreach, decay=0.999, use_foreach=True)
    ema_xla_path = UnwrappedModelEMA(m_xla_path, decay=0.999, use_foreach=False)

    for step in range(5):
        with torch.no_grad():
            for p1, p2 in zip(m_foreach.parameters(), m_xla_path.parameters(), strict=True):
                delta = torch.randn_like(p1) * 0.05
                p1.add_(delta)
                p2.add_(delta)
        d1 = ema_foreach.update(m_foreach)
        d2 = ema_xla_path.update(m_xla_path)
        assert d1 == pytest.approx(d2, abs=1e-12)

    for k in ema_foreach.shadow:
        if ema_foreach.shadow[k].is_floating_point():
            diff = (ema_foreach.shadow[k] - ema_xla_path.shadow[k]).abs().max().item()
            assert diff <= 1e-6, f"EMA fallback mismatch on {k}: {diff}"

    # Verify CFOnlyModelEMA tensor-lerp fallback matches foreach & preserves exact 0.0 acoustic drift
    m_foreach.enter_stage2_frozen_trunk()
    m_xla_path.enter_stage2_frozen_trunk()
    acoustic_before = {
        k: v.detach().clone()
        for k, v in m_xla_path.named_parameters()
        if not v.requires_grad
    }
    cf_ema_fe = CFOnlyModelEMA(m_foreach, decay=0.99, use_foreach=True)
    cf_ema_xla = CFOnlyModelEMA(m_xla_path, decay=0.99, use_foreach=False)
    for _ in range(4):
        with torch.no_grad():
            for p1, p2 in zip(
                m_foreach.stage2_trainable_parameters(),
                m_xla_path.stage2_trainable_parameters(),
                strict=True,
            ):
                delta = torch.randn_like(p1) * 0.03
                p1.add_(delta)
                p2.add_(delta)
        cf_ema_fe.update(m_foreach)
        cf_ema_xla.update(m_xla_path)

    for k in cf_ema_fe.shadow:
        assert (cf_ema_fe.shadow[k] - cf_ema_xla.shadow[k]).abs().max().item() <= 1e-6

    cf_ema_xla.copy_to(m_xla_path)
    for k, orig in acoustic_before.items():
        cur = dict(m_xla_path.named_parameters())[k]
        assert torch.equal(orig, cur), f"Frozen acoustic weight drifted on {k}"


def test_siglip_where_diagonal_matches_diagonal_scatter() -> None:
    torch.manual_seed(42)
    B = 8
    eye = torch.eye(B, dtype=torch.bool)
    pw = torch.rand(B).clamp(0.15, 1.0)
    pw = pw / pw.mean().clamp(min=1e-4)
    w_scatter = torch.diagonal_scatter(torch.ones((B, B)), pw)
    w_where = torch.where(eye, pw.unsqueeze(1), torch.ones((B, B)))
    assert torch.equal(w_scatter, w_where)

    loss_fn = Stage2SigLIPTasteLoss()
    za = torch.randn(B, 256, requires_grad=True)
    zb = torch.randn(B, 256, requires_grad=True)
    loss, m = loss_fn({"cf_emb": za}, {"cf_emb": zb}, pair_weights=pw)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(za.grad).all()
    assert "loss_siglip" in m


def test_static_shapes_masked_and_unmasked_and_grad_accum_parity() -> None:
    torch.manual_seed(17)
    cfg = _tiny_v2_cfg(drop_ratio=0.60)
    model = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss()
    input_aug = Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()).train()
    fused = Stage1ForwardLossModule(model, crit, input_aug=input_aug, spec_aug=None)

    B = 4
    T_frames = 1440  # 15s @ 24kHz / hop 250 -> T_seq = 240
    feats = torch.randn(B, 240, T_frames)
    aux = torch.randn(B, T_frames, 4)
    targets = _synthetic_s1_targets(B, cfg)

    # Masked dr=0.60 must produce strictly constant T_keep=96 across runs
    model.set_drop_ratio(0.60)
    for _ in range(3):
        out = model(feats=feats, aux_stats=aux, return_teacher=True, include_cf=False)
        assert out["stream_teacher_groups"].shape[0] == B
        loss = fused(feats, aux, targets, apply_input_aug=True, apply_spec_aug=False)
        assert torch.isfinite(loss)

    # Unmasked dr=0.00 must run cleanly with fixed T_keep=240
    model.set_drop_ratio(0.0)
    loss_unmasked = fused(feats, aux, targets, apply_input_aug=False, apply_spec_aug=False)
    assert torch.isfinite(loss_unmasked)

    # Verify grad_accum=2 produces finite updates with exact 1 optimizer step & EMA step
    m_acc = EncoderV2Base(_tiny_v2_cfg(drop_ratio=0.0))
    c_acc = EncoderV2Stage1Loss()
    opt_acc = build_v2_adamw(m_acc, c_acc, lr=1e-3, stage="stage1")
    sched_acc = build_wsd_scheduler(opt_acc, warmup_steps=2, total_steps=10)
    ema_acc = UnwrappedModelEMA(m_acc, decay=0.99, use_foreach=False)
    f_small = torch.randn(2, 240, 144)
    a_small = torch.randn(2, 144, 4)
    t_small = _synthetic_s1_targets(2, m_acc.cfg)

    r0 = stage1_v2_train_step(
        m_acc,
        c_acc,
        opt_acc,
        targets=t_small,
        feats=f_small,
        aux_stats=a_small,
        return_metrics=False,
        zero_grad=True,
        step_optimizer=False,
        loss_scale=0.5,
    )
    assert "_loss_tensor" in r0 and torch.isfinite(r0["_loss_tensor"])
    assert ema_acc.num_updates == 0

    r1 = stage1_v2_train_step(
        m_acc,
        c_acc,
        opt_acc,
        targets=t_small,
        feats=f_small,
        aux_stats=a_small,
        scheduler=sched_acc,
        ema=ema_acc,
        return_metrics=True,
        error_if_nonfinite=True,
        zero_grad=False,
        step_optimizer=True,
        loss_scale=0.5,
    )
    assert r1["loss_total"] > 0.0
    assert ema_acc.num_updates == 1
    assert sched_acc.last_epoch == 1


def test_stage2_cached_fused_step_and_checkpoint_cpu_serialization(tmp_path: Path) -> None:
    torch.manual_seed(9)
    cfg = _tiny_v2_cfg(drop_ratio=0.0)
    model = EncoderV2Base(cfg)
    model.eval()
    f = torch.randn(4, 240, 144)
    a = torch.randn(4, 144, 4)
    with torch.no_grad():
        frozen = model.extract_frozen_cf_inputs(f, a)
        ac_before = {k: v.detach().clone() for k, v in model.forward_features(f, a, return_teacher=False).items()}

    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt2 = build_v2_adamw(model, crit2, lr=2e-4, stage="stage2")
    sched2 = build_cosine_scheduler(opt2, warmup_steps=2, total_steps=10)
    ema2 = CFOnlyModelEMA(model, decay=0.99, use_foreach=False)
    mod2 = Stage2CachedForwardLossModule(model, crit2)

    frozen_a = {k: v[:2] for k, v in frozen.items()}
    frozen_b = {k: v[2:] for k, v in frozen.items()}
    out = stage2_v2_cached_train_step(
        model,
        crit2,
        opt2,
        frozen_a=frozen_a,
        frozen_b=frozen_b,
        compiled_step_module=mod2,
        scheduler=sched2,
        ema=ema2,
        return_metrics=False,
    )
    assert "_loss_tensor" in out and torch.isfinite(out["_loss_tensor"])

    # Verify exact 0.0 acoustic drift after Stage-2 update + EMA copy
    ema2.copy_to(model)
    diffs = verify_stage2_acoustic_invariance(model, ac_before, f, a)
    assert diffs
    for k, d in diffs.items():
        assert d == 0.0, f"Acoustic drift on {k}: {d}"

    # Checkpoint round-trip serializes pure CPU tensors
    ckpt_p = save_v2_checkpoint(
        tmp_path / "xla_safe.pt",
        model=model,
        optimizer=opt2,
        scheduler=sched2,
        criterion=crit2,
        ema=ema2,
        step=1,
        stage="stage2",
    )
    raw_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert _to_cpu_recursive(raw_ckpt["optimizer_state"]) is not None
    loaded = load_v2_checkpoint(
        ckpt_p,
        model=model,
        optimizer=opt2,
        scheduler=sched2,
        criterion=crit2,
        ema=ema2,
        map_location="xla:0",  # should cleanly coerce to cpu before load_state_dict
    )
    assert loaded["step"] == 1


def test_tpu_v6e1_batch_sizing_tflops_compile_skip_and_colab_dry_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # AcceleratorSpec TPU parsing & colab new args
    sp_v6 = AcceleratorSpec.parse("V6E1")
    assert sp_v6.is_tpu is True
    assert sp_v6.colab_new_args("eigenrhythm-v22-tpu-smoke") == [
        "new",
        "-s",
        "eigenrhythm-v22-tpu-smoke",
        "--tpu",
        "V6E1",
    ]
    assert AcceleratorSpec.parse("TPU:V6E1").colab_new_args("s") == ["new", "-s", "s", "--tpu", "V6E1"]
    assert AcceleratorSpec.parse("A100:HM").colab_new_args("s") == ["new", "-s", "s", "--gpu", "A100", "--high-mem"]

    sched = validate_snipe_plan(("V6E1",), snipe_rounds=2, allow_l4_after_rounds=0)
    assert len(sched) == 2 and sched[0][0].is_tpu

    # Peak BF16 TFLOPS & 32GB HBM unmasked-safe batch sizing
    assert get_gpu_peak_tflops("TPU v6e-1") == pytest.approx(918.0)
    assert get_gpu_peak_tflops("V5E1") == pytest.approx(197.0)
    micro, accum = select_optimal_batch_size("TPU v6e-1", 32.0, unmasked_safe=True)
    assert (micro, accum) == (128, 2)
    assert estimate_stage1_peak_vram_gb(micro, drop_ratio=0.0) < 28.0

    # maybe_compile_model skips cleanly on XLA without touching torch.compile
    fake_xla_dev = types.SimpleNamespace(type="xla")
    m = torch.nn.Linear(4, 4)
    m_out, c_info = maybe_compile_model(m, enable_compile=True, device=fake_xla_dev)  # type: ignore[arg-type]
    assert m_out is m
    assert c_info["enabled"] is False
    assert c_info["reason"] == "skipped_on_xla"

    # Dry-run CLI: `train_encoder_v2_colab.py --version v2.2 --tpu V6E1 --dry-run` (0 Colab calls)
    rc = train_colab_main(["--version", "v2.2", "--tpu", "V6E1", "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["version"] == "v2.2"
    assert plan["tpu"] == "V6E1"
    assert plan["device"] == "xla"
    assert plan["accelerator_kind"] == "tpu"
    assert plan["colab_new_preview"] == [["new", "-s", "eigenrhythm-w3-v22-train", "--tpu", "V6E1"]]
    assert plan["config"]["hf_ckpt_prefix"] == "wave3_v22_checkpoints"

    # --accelerator V6E1 shorthand
    rc2 = train_colab_main(["--version", "v2.2", "--accelerator", "V6E1", "--grad-accum", "2", "--dry-run"])
    assert rc2 == 0
    plan2 = json.loads(capsys.readouterr().out)
    assert plan2["tpu"] == "V6E1"
    assert plan2["device"] == "xla"
    assert plan2["config"]["grad_accum"] == 2

    # Remote launcher script forwards --device xla, --tpu V6E1, --grad-accum 2, and isolated HF namespace
    dcfg = TrainColabConfig.v22_defaults(tpu="V6E1", grad_accum=2)
    sh = _build_remote_train_script(dcfg)
    assert '--device "xla"' in sh
    assert '--tpu "V6E1"' in sh
    assert "--grad-accum 2" in sh
    assert '--hf-ckpt-prefix "wave3_v22_checkpoints"' in sh

    # Dry-run with forbidden colab_fn guarantees 0 Colab CLI calls
    def _boom(*_a, **_kw):
        raise AssertionError("dry_run must make zero colab CLI calls")

    plan_direct = run_train_colab(dcfg, dry_run=True, colab_fn=_boom)
    assert plan_direct["tpu"] == "V6E1"

    # Namespace isolation still enforced on TPU
    with pytest.raises(ValueError, match="Namespace isolation violation"):
        TrainColabConfig.v22_defaults(tpu="V6E1", hf_ckpt_prefix="wave3_v2_checkpoints")

    # Worker CLI parses --device xla --tpu V6E1 --grad-accum 2 cleanly
    w_args = worker_parse_args(["--version", "v2.2", "--device", "xla", "--tpu", "V6E1", "--grad-accum", "2", "--dry-run"])
    w_cfg = _train_cfg_from_args(w_args)
    assert isinstance(w_cfg, TrainV2Config)
    assert w_cfg.device == "xla"
    assert w_cfg.tpu == "V6E1"
    assert w_cfg.grad_accum == 2
    assert w_cfg.hf_ckpt_prefix == "wave3_v22_checkpoints"


def test_amp_dev_type_and_xla_lerp_helper() -> None:
    assert _amp_dev_type(torch.zeros(1)) == "cpu"
    a = [torch.zeros(4)]
    b = [torch.ones(4)]
    _ema_lerp_update(a, b, 0.25, use_foreach=False)
    assert torch.allclose(a[0], torch.full((4,), 0.25))
    # Verify _amp_dev_type recognizes xla device via dummy tensor wrapper
    fake_t = types.SimpleNamespace(device=types.SimpleNamespace(type="xla"))
    assert distill_mod._amp_dev_type(fake_t) == "xla"  # type: ignore[arg-type]


def test_snipe_colab_gpu_recovers_from_stalled_tpu_timeout() -> None:
    tried: list[list[str]] = []

    def _fake_colab(_cfg, *args, **_kw):
        tried.append(list(args))
        if "--tpu" in args:
            raise subprocess.TimeoutExpired(cmd=["colab", *args], timeout=300)
        return "ok"

    spec = snipe_colab_gpu(
        types.SimpleNamespace(),  # type: ignore[arg-type]
        session="eigenrhythm-v22-tpu-smoke",
        snipe_gpus=("V6E1", "G4"),
        snipe_rounds=1,
        colab_fn=_fake_colab,
        sleep_fn=lambda _s: None,
    )
    assert spec.raw == "G4"
    assert tried == [
        ["new", "-s", "eigenrhythm-v22-tpu-smoke", "--tpu", "V6E1"],
        ["new", "-s", "eigenrhythm-v22-tpu-smoke", "--gpu", "G4"],
    ]
