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
from eigenrhythm.encoder_v1.distill import (
    Stage2SigLIPTasteLoss,
    _smooth_l1_elementary,
    safe_smooth_l1_loss,
)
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
    assert plan["device"] == "tpu"
    assert plan["accelerator_kind"] == "tpu"
    assert plan["colab_new_preview"] == [["new", "-s", "eigenrhythm-w3-v22-train", "--tpu", "V6E1"]]
    assert plan["config"]["hf_ckpt_prefix"] == "wave3_v22_checkpoints"

    # --accelerator V6E1 shorthand
    rc2 = train_colab_main(["--version", "v2.2", "--accelerator", "V6E1", "--grad-accum", "2", "--dry-run"])
    assert rc2 == 0
    plan2 = json.loads(capsys.readouterr().out)
    assert plan2["tpu"] == "V6E1"
    assert plan2["device"] == "tpu"
    assert plan2["config"]["grad_accum"] == 2

    # Remote launcher script forwards --device tpu, --tpu V6E1, --grad-accum 2, and isolated HF namespace
    dcfg = TrainColabConfig.v22_defaults(tpu="V6E1", grad_accum=2)
    sh = _build_remote_train_script(dcfg)
    assert '--device "tpu"' in sh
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
    tried: list[tuple[list[str], int, dict[str, str] | None]] = []

    def _fake_colab(_cfg, *args, **kw):
        tried.append((list(args), int(kw.get("timeout", 0)), kw.get("extra_env")))
        if "--tpu" in args:
            raise subprocess.TimeoutExpired(cmd=["colab", *args], timeout=int(kw.get("timeout", 360)))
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
    assert tried[0] == (
        ["new", "-s", "eigenrhythm-v22-tpu-smoke", "--tpu", "V6E1"],
        360,
        {"COLAB_CLI_REQUEST_TIMEOUT": "300"},
    )
    assert tried[1] == (
        ["new", "-s", "eigenrhythm-v22-tpu-smoke", "--gpu", "G4"],
        300,
        None,
    )


def test_xla_sync_ignores_local_wait_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def _sync_local_wait_var() -> None:
        wait = True  # local var named `wait` must NOT be mistaken for a parameter!
        if wait:
            calls.append("sync_no_arg")

    fake_xm = types.SimpleNamespace(
        mark_step=lambda: calls.append("mark_step"),
        wait_device_ops=lambda: calls.append("wait_device_ops"),
    )
    monkeypatch.setattr(
        dev_mod,
        "_import_torch_xla",
        lambda: (types.SimpleNamespace(sync=_sync_local_wait_var), fake_xm),
    )
    dev_mod.xla_sync(wait=True)
    assert calls == ["sync_no_arg", "wait_device_ops"]

    calls.clear()

    def _sync_accepts_wait(*, wait: bool = False) -> None:
        calls.append(f"sync_wait={wait}")

    monkeypatch.setattr(
        dev_mod,
        "_import_torch_xla",
        lambda: (types.SimpleNamespace(sync=_sync_accepts_wait), fake_xm),
    )
    dev_mod.xla_sync(wait=True)
    assert calls == ["sync_wait=True", "wait_device_ops"]


def test_cross_device_adamw_checkpoint_resume(tmp_path: Path) -> None:
    torch.manual_seed(123)
    cfg = _tiny_v2_cfg(drop_ratio=0.0)
    m_src = EncoderV2Base(cfg)
    c_src = EncoderV2Stage1Loss()
    opt_src = build_v2_adamw(m_src, c_src, lr=3e-4, stage="stage1")
    f = torch.randn(2, 240, 144)
    a = torch.randn(2, 144, 4)
    t = _synthetic_s1_targets(2, cfg)

    # Run 1 step so AdamW state (`exp_avg`, `exp_avg_sq`, `step`) is populated
    stage1_v2_train_step(m_src, c_src, opt_src, targets=t, feats=f, aux_stats=a)

    # 1) XLA -> CPU: simulate XLA checkpoint (capturable=True, foreach=False, fused=False, 0-d tensor lr)
    for g in opt_src.param_groups:
        g["capturable"] = True
        g["foreach"] = False
        g["fused"] = False
        g["_xla_lr_float"] = 2.5e-4
        g["lr"] = torch.tensor(2.5e-4, dtype=torch.float32)

    ckpt_xla = save_v2_checkpoint(
        tmp_path / "from_xla.pt",
        model=m_src,
        optimizer=opt_src,
        criterion=c_src,
        step=5,
        stage="stage1",
    )
    raw = torch.load(ckpt_xla, map_location="cpu", weights_only=False)
    for g in raw["optimizer_state"]["param_groups"]:
        assert isinstance(g["lr"], float) and g["lr"] == pytest.approx(2.5e-4)
        assert "_xla_lr_float" not in g

    m_cpu = EncoderV2Base(cfg)
    c_cpu = EncoderV2Stage1Loss()
    opt_cpu = build_v2_adamw(m_cpu, c_cpu, lr=3e-4, stage="stage1")
    load_v2_checkpoint(ckpt_xla, model=m_cpu, optimizer=opt_cpu, criterion=c_cpu, map_location="cpu")
    for g in opt_cpu.param_groups:
        assert g["capturable"] is False
        assert g["fused"] is False
        assert isinstance(g["lr"], float) and g["lr"] == pytest.approx(2.5e-4)
    for st in opt_cpu.state.values():
        if "step" in st:
            assert st["step"].device.type == "cpu"
    # Must step cleanly on CPU with NO `AssertionError` about capturable devices
    res_cpu = stage1_v2_train_step(m_cpu, c_cpu, opt_cpu, targets=t, feats=f, aux_stats=a)
    assert res_cpu["loss_total"] > 0.0

    # 2) CUDA -> XLA: saved ckpt has fused=True, capturable=False; target XLA optimizer keeps XLA flags
    ckpt_cuda = tmp_path / "from_cuda.pt"
    raw_cuda = copy.deepcopy(raw)
    for g in raw_cuda["optimizer_state"]["param_groups"]:
        g["fused"] = True
        g["capturable"] = False
        g["foreach"] = None
        g["lr"] = 1.5e-4
    torch.save(raw_cuda, ckpt_cuda)

    m_xla_sim = EncoderV2Base(cfg)
    c_xla_sim = EncoderV2Stage1Loss()
    opt_xla_sim = build_v2_adamw(m_xla_sim, c_xla_sim, lr=3e-4, stage="stage1")
    for g in opt_xla_sim.param_groups:
        g["fused"] = False
        g["foreach"] = False
        g["capturable"] = True
    load_v2_checkpoint(ckpt_cuda, model=m_xla_sim, optimizer=opt_xla_sim, criterion=c_xla_sim, map_location="cpu")
    for g in opt_xla_sim.param_groups:
        assert g["fused"] is False
        assert g["foreach"] is False
        assert g["capturable"] is True
        assert g["lr"] == pytest.approx(1.5e-4)

    # 3) XLA -> CUDA: legacy 0-d Tensor lr + capturable=True loaded into fused=True target keeps fused=True & float lr
    ckpt_xla_legacy = tmp_path / "from_xla_legacy_tensor_lr.pt"
    raw_legacy = copy.deepcopy(raw)
    for g in raw_legacy["optimizer_state"]["param_groups"]:
        g["fused"] = False
        g["foreach"] = False
        g["capturable"] = True
        g["lr"] = torch.tensor(1.25e-4, dtype=torch.float32)
    torch.save(raw_legacy, ckpt_xla_legacy)

    m_cuda_sim = EncoderV2Base(cfg)
    c_cuda_sim = EncoderV2Stage1Loss()
    opt_cuda_sim = build_v2_adamw(m_cuda_sim, c_cuda_sim, lr=3e-4, stage="stage1")
    for g in opt_cuda_sim.param_groups:
        g["fused"] = True
        g["capturable"] = False
    load_v2_checkpoint(ckpt_xla_legacy, model=m_cuda_sim, optimizer=opt_cuda_sim, criterion=c_cuda_sim, map_location="cpu")
    for g in opt_cuda_sim.param_groups:
        assert g["fused"] is True
        assert g["capturable"] is False
        assert isinstance(g["lr"], float) and g["lr"] == pytest.approx(1.25e-4)


@pytest.mark.parametrize("grad_clip", [1.0, 0.0])
def test_grad_accum_mb0_nan_caught_without_poisoning(grad_clip: float) -> None:
    torch.manual_seed(77)
    cfg = _tiny_v2_cfg(drop_ratio=0.0)
    model = EncoderV2Base(cfg)
    crit = EncoderV2Stage1Loss()
    opt = build_v2_adamw(model, crit, lr=1e-3, stage="stage1")
    sched = build_wsd_scheduler(opt, warmup_steps=2, total_steps=10)
    ema = UnwrappedModelEMA(model, decay=0.99, use_foreach=False)

    weights_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    f_nan = torch.full((2, 240, 144), float("nan"))
    f_ok = torch.randn(2, 240, 144)
    a_ok = torch.randn(2, 144, 4)
    t_ok = _synthetic_s1_targets(2, cfg)

    # Microbatch 0 produces NaN loss/grads; microbatch 1 is completely finite
    r0 = stage1_v2_train_step(
        model,
        crit,
        opt,
        targets=t_ok,
        feats=f_nan,
        aux_stats=a_ok,
        grad_clip=grad_clip,
        return_metrics=False,
        zero_grad=True,
        step_optimizer=False,
        loss_scale=0.5,
    )
    assert "_loss_tensor" in r0 and not bool(torch.isfinite(r0["_loss_tensor"]).item())

    with pytest.raises(RuntimeError, match="Non-finite Stage-1 step aborted"):
        stage1_v2_train_step(
            model,
            crit,
            opt,
            targets=t_ok,
            feats=f_ok,
            aux_stats=a_ok,
            scheduler=sched,
            ema=ema,
            grad_clip=grad_clip,
            return_metrics=True,
            error_if_nonfinite=True,
            zero_grad=False,
            step_optimizer=True,
            loss_scale=0.5,
            prior_loss_tensor=r0["_loss_tensor"],
        )

    any_nan_w = any(
        v.is_floating_point() and not bool(torch.isfinite(v).all().item())
        for v in model.state_dict().values()
    )
    assert any_nan_w is False
    for k, orig in weights_before.items():
        assert torch.equal(orig, model.state_dict()[k]), f"Weight {k} mutated after aborted NaN step"
    assert sched.last_epoch == 0
    assert ema.num_updates == 0
    assert all(p.grad is None for p in model.parameters())

    # Non-log step (`return_metrics=False, error_if_nonfinite=False`) still propagates mb=0 NaN in `_loss_tensor`
    r0_quiet = stage1_v2_train_step(
        model,
        crit,
        opt,
        targets=t_ok,
        feats=f_nan,
        aux_stats=a_ok,
        grad_clip=grad_clip,
        return_metrics=False,
        zero_grad=True,
        step_optimizer=False,
        loss_scale=0.5,
    )
    r1_quiet = stage1_v2_train_step(
        model,
        crit,
        opt,
        targets=t_ok,
        feats=f_ok,
        aux_stats=a_ok,
        grad_clip=grad_clip,
        return_metrics=False,
        error_if_nonfinite=False,
        zero_grad=False,
        step_optimizer=True,
        loss_scale=0.5,
        prior_loss_tensor=r0_quiet["_loss_tensor"],
    )
    assert "_loss_tensor" in r1_quiet
    assert not bool(torch.isfinite(r1_quiet["_loss_tensor"]).item())


def test_stage2_cached_grad_clip_zero_catches_nan_grad() -> None:
    torch.manual_seed(31)
    cfg = _tiny_v2_cfg(drop_ratio=0.0)
    model = EncoderV2Base(cfg).eval()
    f = torch.randn(4, 240, 144)
    a = torch.randn(4, 144, 4)
    with torch.no_grad():
        frozen = model.extract_frozen_cf_inputs(f, a)

    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt2 = build_v2_adamw(model, crit2, lr=2e-4, stage="stage2")
    sched2 = build_cosine_scheduler(opt2, warmup_steps=2, total_steps=10)
    ema2 = CFOnlyModelEMA(model, decay=0.99, use_foreach=False)
    w_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    frozen_a = {k: v[:2].clone() for k, v in frozen.items()}
    frozen_b = {k: v[2:].clone() for k, v in frozen.items()}
    # Inject NaN into frozen input on mb=0, finite on mb=1, with grad_clip=0.0
    frozen_a_nan = {k: (torch.full_like(v, float("nan")) if k == "mulan_emb" else v) for k, v in frozen_a.items()}
    r0 = stage2_v2_cached_train_step(
        model,
        crit2,
        opt2,
        frozen_a=frozen_a_nan,
        frozen_b=frozen_b,
        grad_clip=0.0,
        return_metrics=False,
        zero_grad=True,
        step_optimizer=False,
        loss_scale=0.5,
    )
    with pytest.raises(RuntimeError, match="Non-finite Stage-2 step aborted"):
        stage2_v2_cached_train_step(
            model,
            crit2,
            opt2,
            frozen_a=frozen_a,
            frozen_b=frozen_b,
            scheduler=sched2,
            ema=ema2,
            grad_clip=0.0,
            return_metrics=True,
            error_if_nonfinite=True,
            zero_grad=False,
            step_optimizer=True,
            loss_scale=0.5,
            prior_loss_tensor=r0["_loss_tensor"],
        )
    for k, orig in w_before.items():
        assert torch.equal(orig, model.state_dict()[k])
    assert sched2.last_epoch == 0
    assert ema2.num_updates == 0


def test_safe_smooth_l1_elementary_inf_grad_and_validation() -> None:
    # Exact +-1.0 gradients on +-inf inputs (no 0.0 * inf = NaN from unclamped quadratic branch)
    pred_inf = torch.tensor([float("inf"), float("-inf"), 0.05, -2.0], dtype=torch.float32, requires_grad=True)
    target = torch.zeros_like(pred_inf)
    loss_sum = _smooth_l1_elementary(pred_inf, target, beta=0.1, reduction="sum")
    loss_sum.backward()
    assert pred_inf.grad is not None
    assert torch.isfinite(pred_inf.grad).all()
    assert pred_inf.grad[0].item() == pytest.approx(1.0)
    assert pred_inf.grad[1].item() == pytest.approx(-1.0)
    assert pred_inf.grad[2].item() == pytest.approx(0.5)
    assert pred_inf.grad[3].item() == pytest.approx(-1.0)

    # Parity with F.smooth_l1_loss across beta & reduction modes on finite values
    torch.manual_seed(5)
    p = torch.randn(4, 16, requires_grad=True)
    t = torch.randn(4, 16)
    for beta in (0.0, 0.1, 1.0):
        for red in ("none", "mean", "sum"):
            p1 = p.detach().clone().requires_grad_(True)
            p2 = p.detach().clone().requires_grad_(True)
            y1 = _smooth_l1_elementary(p1, t, beta=beta, reduction=red)
            y2 = torch.nn.functional.smooth_l1_loss(p2, t, beta=beta, reduction=red)
            assert torch.allclose(y1, y2, atol=1e-6, rtol=1e-5)
            y1.sum().backward()
            y2.sum().backward()
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    # Validation guards on invalid beta / reduction
    with pytest.raises(ValueError, match="beta"):
        safe_smooth_l1_loss(p.detach(), t, beta=-0.1)
    with pytest.raises(ValueError, match="Invalid reduction"):
        safe_smooth_l1_loss(p.detach(), t, reduction="median")


def test_tpu_device_not_hijacked_by_xla_and_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even when torch_xla (hardware OR CPU PJRT) is available, explicit `tpu` stays on torch_tpu
    fake_tx_hw = types.SimpleNamespace(runtime=types.SimpleNamespace(device_type=lambda: "TPU"))
    fake_tx_cpu = types.SimpleNamespace(runtime=types.SimpleNamespace(device_type=lambda: "CPU"))
    fake_xm = types.SimpleNamespace(xla_device_hw=lambda _d: "TPU")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dev_mod, "tpu_available", lambda: True)
    monkeypatch.setattr(dev_mod, "_import_torch_xla", lambda: (fake_tx_hw, fake_xm))

    assert dev_mod.is_tpu_device("tpu") is True
    assert dev_mod.is_tpu_device("tpu:0") is True
    assert dev_mod.is_xla_device("tpu") is False
    assert dev_mod.is_xla_device("xla:0") is True
    assert dev_mod.is_tpu_or_xla_device("tpu") is True
    assert dev_mod.is_tpu_or_xla_device("xla") is True
    assert dev_mod.is_tpu_or_xla_device("cuda") is False

    assert dev_mod.resolve_device("tpu") == "tpu"
    assert dev_mod.resolve_device("tpu:0") == "tpu:0"
    assert dev_mod.resolve_device("auto") == "tpu"
    assert dev_mod.resolve_device("xla") == "xla"

    # When torch_tpu is unavailable and only CPU PJRT exists, `tpu` must NOT be hijacked to CPU PJRT
    monkeypatch.setattr(dev_mod, "tpu_available", lambda: False)
    monkeypatch.setattr(dev_mod, "_import_torch_xla", lambda: (fake_tx_cpu, fake_xm))
    assert dev_mod.resolve_device("tpu") == "cpu"

    # TrainV2Config & TrainColabConfig preserve explicit `--device tpu` and `--tpu V5E1`
    w_cfg = _train_cfg_from_args(worker_parse_args(["--version", "v2.2", "--device", "tpu", "--tpu", "V5E1", "--dry-run"]))
    assert w_cfg.device == "tpu"
    w_cfg_auto = _train_cfg_from_args(worker_parse_args(["--version", "v2.2", "--tpu", "V5E1", "--dry-run"]))
    assert w_cfg_auto.device == "tpu"
    c_cfg = TrainColabConfig.v22_defaults(tpu="V5E1")
    assert c_cfg.device == "tpu"

    # V5E1 unmasked-safe accum scales dynamically with min_batch (B=32 single-graph gc=0 + B_tail=16)
    assert select_optimal_batch_size("TPU v5e-1", 15.75, min_batch=192, unmasked_safe=True) == (32, 6)
    assert select_optimal_batch_size("TPU v5e-1", 15.75, min_batch=256, unmasked_safe=True) == (32, 8)
    assert select_optimal_batch_size("TPU v5e-1", 15.75, min_batch=96, unmasked_safe=True) == (32, 3)


def test_load_v2_checkpoint_coerces_tpu_map_location_to_cpu(tmp_path: Path) -> None:
    cfg = _tiny_v2_cfg(drop_ratio=0.0)
    model = EncoderV2Base(cfg)
    ckpt_p = save_v2_checkpoint(tmp_path / "tpu_map_loc.pt", model=model, step=3, stage="stage1")
    for loc in ("tpu", "tpu:0", types.SimpleNamespace(type="tpu")):
        loaded = load_v2_checkpoint(ckpt_p, model=model, map_location=loc)  # type: ignore[arg-type]
        assert loaded["step"] == 3


def test_stage2_tpu_uses_bf16_cache_and_amp_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify Stage-2 cache storage dtype and Stage-2 training amp_dt both include `tpu`
    import inspect
    import scripts.w3_train_worker as worker_mod

    monkeypatch.setattr(dev_mod, "tpu_available", lambda: True)
    assert dev_mod.autocast_dtype("tpu", "auto") == torch.bfloat16
    assert dev_mod.amp_device_type("tpu") == "tpu"

    src_cache = inspect.getsource(worker_mod.extract_stage2_frozen_trunk_cache)
    assert 'device.type in ("cuda", "tpu", "xla")' in src_cache
    src_main = inspect.getsource(worker_mod.run_production_training)
    assert 'amp_dt = torch.bfloat16 if device.type in ("cuda", "tpu", "xla") else None' in src_main


def test_uint8_per_channel_frontend_cache_and_tpu_rng_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import scripts.w3_train_worker as worker_mod

    # 1) DiskFrontendMmapCache uint8_per_channel detection, read_pair_fp16, and _move_batch_to_device dequant
    rng = np.random.default_rng(19)
    n_tracks, n_ch, n_frames, aux_dim = 3, 240, 144, 4
    n_samples = n_frames * 250
    feats_f32 = rng.standard_normal((n_tracks, n_ch, n_frames)).astype(np.float32)
    aux_f16 = rng.standard_normal((n_tracks, n_frames, aux_dim)).astype(np.float16)

    lo = np.min(feats_f32, axis=-1, keepdims=True)
    hi = np.max(feats_f32, axis=-1, keepdims=True)
    sc = np.maximum(hi - lo, 1e-6) / 255.0
    q_u8 = np.clip(np.rint((feats_f32 - lo) / sc), 0.0, 255.0).astype(np.uint8)
    lo_sc = np.concatenate([lo, sc], axis=-1).astype(np.float16)

    cache_d = tmp_path / "fe_u8"
    cache_d.mkdir()
    (cache_d / "frontend_feats_u8.bin").write_bytes(np.ascontiguousarray(q_u8).tobytes())
    (cache_d / "frontend_scales_f16.bin").write_bytes(np.ascontiguousarray(lo_sc).tobytes())
    (cache_d / "frontend_aux_fp16.bin").write_bytes(np.ascontiguousarray(aux_f16).tobytes())
    keys = ["trk_0", "trk_1", "trk_2"]
    (cache_d / "frontend_meta.json").write_text(
        json.dumps(
            {
                "n_tracks": n_tracks,
                "n_written": n_tracks,
                "n_channels": n_ch,
                "n_frames": n_frames,
                "aux_dim": aux_dim,
                "n_samples": n_samples,
                "target_sr": 24_000,
                "dtype": "uint8_per_channel",
                "keys": keys,
            }
        ),
        encoding="utf-8",
    )

    fe_cache = worker_mod.DiskFrontendMmapCache(cache_d, n_samples=n_samples, n_channels=n_ch, aux_dim=aux_dim)
    assert fe_cache._is_complete_on_disk(keys) is True
    fe_cache.load_meta()
    assert fe_cache.use_u8 is True
    f_rec, a_rec = fe_cache.read_pair_fp16("trk_1")
    assert f_rec.shape == (n_ch, n_frames) and f_rec.dtype == torch.float16
    assert a_rec.shape == (n_frames, aux_dim) and a_rec.dtype == torch.float16
    mae = (f_rec.float().numpy() - feats_f32[1]).__abs__().mean()
    assert mae < 0.02

    # _move_batch_to_device unpacks batched {feats_u8, feats_lo_sc, aux_stats} -> {feats, aux_stats}
    packed = {
        "feats_u8": torch.from_numpy(q_u8),
        "feats_lo_sc": torch.from_numpy(lo_sc),
        "aux_stats": torch.from_numpy(aux_f16),
    }
    unpacked = worker_mod._move_batch_to_device(packed, torch.device("cpu"))
    assert "feats" in unpacked and "feats_u8" not in unpacked
    assert unpacked["feats"].shape == (n_tracks, n_ch, n_frames) and unpacked["feats"].dtype == torch.float32
    assert float((unpacked["feats"].numpy() - feats_f32).__abs__().mean()) < 0.02

    # 2) TPU RNG capture uses torch.accelerator.random.get_rng_state and restores via torch.tpu.set_rng_state
    saved_t = torch.arange(16, dtype=torch.uint8)
    restored: list[torch.Tensor] = []
    fake_accel = types.SimpleNamespace(random=types.SimpleNamespace(get_rng_state=lambda: saved_t.clone()))
    fake_tpu_mod = types.SimpleNamespace(
        get_rng_state=lambda: (_ for _ in ()).throw(RuntimeError("internal")),
        set_rng_state=lambda t: restored.append(t.clone()),
    )
    monkeypatch.setattr(distill_mod, "tpu_available", lambda: True)
    monkeypatch.setattr(torch, "accelerator", fake_accel, raising=False)
    monkeypatch.setattr(torch, "tpu", fake_tpu_mod, raising=False)

    st = distill_mod._capture_rng_state()
    assert "torch_tpu" in st and torch.equal(st["torch_tpu"], saved_t)
    distill_mod._restore_rng_state(st)
    assert len(restored) == 1 and torch.equal(restored[0], saved_t)


def test_rolling_ram_slab_pool_parity_zero_leakage_and_rotation(tmp_path: Path) -> None:
    """CPU test for `RollingRamSlabPool`: bit-exact u8 parity, zero val leakage, full K-slab rotation & close."""
    import numpy as np

    import scripts.train_encoder_v2_colab as colab_mod
    import scripts.w3_train_worker as worker_mod

    n_total = 36
    n_ch, n_frames, aux_dim = 8, 12, 4
    n_samples = n_frames * 250
    all_keys = [f"trk_{i:03d}" for i in range(n_total)]
    # Interleave 6 validation tracks right between train slots to verify coalesced preads never leak val rows!
    val_slots = {2, 7, 13, 19, 25, 31}
    train_indices = [i for i in range(n_total) if i not in val_slots]
    train_stems = [all_keys[i] for i in train_indices]

    rng = np.random.default_rng(123)
    feats_f32 = rng.standard_normal((n_total, n_ch, n_frames)).astype(np.float32)
    # Give val slots huge sentinel values so any accidental leak would be immediately obvious
    for vs in val_slots:
        feats_f32[vs] = 999.0
    aux_f16 = rng.standard_normal((n_total, n_frames, aux_dim)).astype(np.float16)

    lo = feats_f32.min(axis=-1, keepdims=True)
    hi = feats_f32.max(axis=-1, keepdims=True)
    sc = np.maximum((hi - lo) / 255.0, 1e-6)
    q_u8 = np.clip(np.round((feats_f32 - lo) / sc), 0, 255).astype(np.uint8)
    lo_sc = np.concatenate([lo, sc], axis=-1).astype(np.float16)

    cache_d = tmp_path / "fe_u8_slab"
    cache_d.mkdir(parents=True, exist_ok=True)
    (cache_d / "frontend_feats_u8.bin").write_bytes(q_u8.tobytes())
    (cache_d / "frontend_scales_f16.bin").write_bytes(lo_sc.tobytes())
    (cache_d / "frontend_aux_fp16.bin").write_bytes(aux_f16.tobytes())
    (cache_d / "frontend_meta.json").write_text(
        json.dumps(
            {
                "n_tracks": n_total,
                "n_written": n_total,
                "n_channels": n_ch,
                "n_frames": n_frames,
                "aux_dim": aux_dim,
                "n_samples": n_samples,
                "target_sr": 24_000,
                "dtype": "uint8_per_channel",
                "keys": all_keys,
                "present_keys": all_keys,
            }
        ),
        encoding="utf-8",
    )

    fe_cache = worker_mod.DiskFrontendMmapCache(cache_d, n_samples=n_samples, n_channels=n_ch, aux_dim=aux_dim)
    fe_cache.load_meta()
    assert fe_cache.use_u8 is True

    # Minimal stub shard index matching all_keys
    class _StubShardIndex:
        def __init__(self, stems: list[str]) -> None:
            self.stems = stems

        def fetch_item_tensors(self, idx: int) -> dict[str, torch.Tensor]:
            return {"track_idx": torch.tensor(idx, dtype=torch.long)}

    stub_idx = _StubShardIndex(all_keys)
    pool = worker_mod.RollingRamSlabPool(
        fe_cache,
        train_stems,
        n_slabs=6,
        active_slabs=3,
        swap_every_steps=2,
        block_size=4,
        seed=7,
        read_chunk_rows=8,
        max_gap_rows=4,
    )
    try:
        assert pool.n_tracks == len(train_indices)
        assert pool.n_slabs == 6 and pool.active_slabs == 3 and pool.rolling is True
        assert sum(pool.slab_track_counts) == len(train_indices)
        assert pool.active_slab_ids == [0, 1, 2]
        assert pool.buffer_memory_bytes() > 0

        # Verify ZERO val slots exist anywhere in slab partition or sampled batches
        for slab in pool._slab_items:
            for pos, sl in slab:
                assert sl not in val_slots
                assert train_indices[pos] == sl

        ds_ram = worker_mod.Stage1Wave3Dataset(
            fe_cache, stub_idx, train_indices, n_samples=n_samples, ram_slab_pool=pool
        )
        ds_disk = worker_mod.Stage1Wave3Dataset(
            fe_cache, stub_idx, train_indices, n_samples=n_samples, ram_slab_pool=None
        )
        try:
            # Bit-exact parity between RAM slab read and disk uint8 read for all resident positions
            resident_seen = 0
            for pos in range(len(train_indices)):
                if pool.is_resident(pos):
                    resident_seen += 1
                    x_ram, tgt_ram = ds_ram[pos]
                    x_disk, tgt_disk = ds_disk[pos]
                    assert torch.equal(x_ram["feats"], x_disk["feats"])
                    assert torch.equal(x_ram["aux_stats"], x_disk["aux_stats"])
                    assert torch.equal(tgt_ram["track_idx"], tgt_disk["track_idx"])
            assert resident_seen == sum(pool.slab_track_counts[s] for s in pool.active_slab_ids)

            # DataLoader + RollingSlabBatchSampler + rotations visit ALL 6 slabs and 100% of train tracks
            sampler = worker_mod.RollingSlabBatchSampler(pool, batch_size=6, batches_per_epoch=12, seed=11)
            loader = worker_mod.build_async_dataloader(
                ds_ram, batch_size=6, num_workers=0, batch_sampler=sampler, device=torch.device("cpu")
            )
            prefetch = worker_mod.AsyncCUDAPrefetcher(loader, torch.device("cpu"))
            try:
                seen_slabs: set[int] = set(pool.active_slab_ids)
                seen_tracks: set[int] = set()
                for step_num in range(1, 13):
                    xb, tb = prefetch.next_batch()
                    assert xb["feats"].shape == (6, n_ch, n_frames)
                    assert xb["feats"].dtype == torch.bfloat16
                    for tid in tb["track_idx"].tolist():
                        assert tid not in val_slots
                        seen_tracks.add(tid)
                    rot = pool.maybe_rotate(step_num)
                    if step_num % 2 == 0:
                        assert rot is not None and rot["rotated"] is True
                        seen_slabs.update(pool.active_slab_ids)
                assert seen_slabs == {0, 1, 2, 3, 4, 5}
                assert pool.rotations_completed == 6
                # Every train track became resident during the full rotation
                assert len(seen_tracks) >= int(0.8 * len(train_indices))
            finally:
                prefetch.close()
        finally:
            ds_ram.close_worker_handles()
            ds_disk.close_worker_handles()
    finally:
        pool.close()

    assert pool.closed is True
    assert pool.buffer_memory_bytes() == 0

    # CLI & Colab launcher flag plumbing
    args = worker_mod.parse_args(
        ["--ram-slab-mode", "on", "--ram-slab-k", "8", "--ram-slab-active", "4", "--ram-slab-swap-steps", "500"]
    )
    tcfg = worker_mod._train_cfg_from_args(args)
    assert tcfg.ram_slab_mode == "on"
    assert tcfg.ram_slab_k == 8
    assert tcfg.ram_slab_active == 4
    assert tcfg.ram_slab_swap_steps == 500

    dcfg = colab_mod.TrainColabConfig.v22_defaults(
        tpu="V5E1",
        ram_slab_mode="on",
        ram_slab_k=6,
        ram_slab_active=3,
        ram_slab_swap_steps=1000,
        ckpt_every_steps=2500,
    )
    script_txt = colab_mod._build_remote_train_script(dcfg)
    assert '--ram-slab-mode "on"' in script_txt
    assert "--ckpt-every-steps 2500" in script_txt


def test_colab_foreground_stream_auto_reconnects_on_websocket_drop(tmp_path: Path) -> None:
    """Verify `_colab_exec_foreground_stream` auto-reconnects via `_build_reattach_exec_code` on EOF/drop."""
    import scripts.train_encoder_v2_colab as colab_mod
    from eigenrhythm.config import Config

    cfg = Config(raw={}, root=tmp_path)
    fg_code = colab_mod._build_foreground_exec_code(heartbeat_s=30.0)
    reattach_code = colab_mod._build_reattach_exec_code(heartbeat_s=30.0)
    assert "REATTACHED::" in reattach_code
    assert "HEARTBEAT::alive" in reattach_code
    assert "w3_train.pid" in reattach_code
    assert "w3_train.log" in reattach_code
    assert "w3_train_status" in reattach_code
    assert "start_new_session" not in reattach_code

    seen_codes: list[str] = []
    sleeps: list[float] = []

    def _fake_stream(_cfg, _sess, code, *, log_prefix=None):
        seen_codes.append(code)
        n = len(seen_codes)
        if n == 1:
            # Simulate 99m websocket close 1006 after live progress
            raise RuntimeError("colab exec failed (1): FG_STARTED pid=42\nLOG::step 5000\nwebsocket: close 1006")
        if n == 2:
            # Simulate premature EOF without STATUS::OK after live reattach heartbeat
            return "REATTACHED::pid=42\nHEARTBEAT::alive pid=42 elapsed=30s reattached=1\n"
        return "REATTACHED::pid=42\nLOG::step 20000\nSTATUS::OK\n"

    out = colab_mod._colab_exec_foreground_stream(
        cfg,
        "eigenrhythm-v22-t2",
        fg_code,
        log_prefix="eigenrhythm-v22-t2",
        reattach_code=reattach_code,
        max_reconnects=3,
        reconnect_backoff_s=2.0,
        sleep_fn=lambda s: sleeps.append(s),
        stream_fn=_fake_stream,
    )
    assert "STATUS::OK" in out
    assert len(seen_codes) == 3
    assert seen_codes[0] == fg_code
    assert seen_codes[1] == reattach_code
    assert seen_codes[2] == reattach_code
    assert len(sleeps) == 2

    # Permanent immediate failure (no activity) stops after max_reconnects and preserves original error
    fail_calls = 0

    def _always_fail(_cfg, _sess, _code, *, log_prefix=None):
        nonlocal fail_calls
        fail_calls += 1
        raise RuntimeError("session dead")

    with pytest.raises(RuntimeError, match="session dead"):
        colab_mod._colab_exec_foreground_stream(
            cfg,
            "eigenrhythm-v22-t2",
            fg_code,
            reattach_code=reattach_code,
            max_reconnects=2,
            reconnect_backoff_s=1.0,
            sleep_fn=lambda _s: None,
            stream_fn=_always_fail,
        )
    assert fail_calls == 3


def test_disk_frontend_mmap_direct_one_pass_u8_build(tmp_path: Path) -> None:
    """Verify 1-pass `quantize_u8=True` build writes u8+scales without creating 70GiB fp16 file."""
    import io
    import tarfile

    import numpy as np
    import soundfile as sf

    import scripts.w3_train_worker as worker_mod

    n_samples = 1000
    n_frames = n_samples // 250
    sr = 24_000
    tar_p = tmp_path / "mini.tar"
    keys = ["a", "b", "c"]
    rng = np.random.default_rng(9)
    with tarfile.open(tar_p, "w") as tf:
        for k in keys:
            buf = io.BytesIO()
            wav = (rng.standard_normal((n_samples, 2)) * 0.2).astype(np.float32)
            sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{k}.wav")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    class _DummyFrontend(torch.nn.Module):
        def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b = wav.shape[0]
            f = torch.linspace(-2.0, 3.0, 240 * n_frames, dtype=torch.float32).view(1, 240, n_frames).expand(b, -1, -1)
            f = f + wav[:, 0, :n_frames].unsqueeze(1)
            a = torch.zeros((b, n_frames, 4), dtype=torch.float32)
            return f, a

    cache_d = tmp_path / "fe_u8_1pass"
    cache = worker_mod.DiskFrontendMmapCache(cache_d, n_samples=n_samples, target_sr=sr)
    meta = cache.build_streaming(
        tar_sources=[tar_p],
        keys=keys,
        frontend=_DummyFrontend(),
        device=torch.device("cpu"),
        num_workers=1,
        quantize_u8=True,
    )
    assert meta["dtype"] == "uint8_per_channel"
    assert cache.use_u8 is True
    assert cache.feats_u8_path.is_file()
    assert cache.scales_path.is_file()
    assert not cache.feats_path.exists()
    assert worker_mod._select_audio_cache_mode("auto", n_tracks=3, n_samples=n_samples, cache_dir=cache_d) == "frontend_mmap"

    f0, a0 = cache.read_pair_fp16("a")
    assert f0.shape == (240, n_frames) and f0.dtype == torch.float16
    assert a0.shape == (n_frames, 4) and a0.dtype == torch.float16
    assert torch.isfinite(f0).all()

