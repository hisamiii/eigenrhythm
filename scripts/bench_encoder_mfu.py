#!/usr/bin/env python3
"""Standalone synthetic MFU, HBM, and per-stage microbenchmark for `encoder_v2`.

Safe across CUDA, ROCm (Strix Halo Radeon 8060S — strictly NO `rocprofv3`), TPU/XLA, and CPU:
uses only `torch.cuda.synchronize()` / `tpu_sync` / `xla_sync`, `time.perf_counter()`, and
`torch.cuda.max_memory_allocated()`.

Reports:
- Per-module wall-clock breakdown (Aug, ConvStem, EarlyConvNeXt, RoPE/Drop, DiffV2 Attn,
  DiffV2 MLP, LayerWeight+Readout, Loss/Heads, Backward, Optimizer)
- True realized TFLOPS & MFU% separating Model FLOPs (3x fwd) vs Hardware FLOPs (3x + ckpt recompute)
- Peak VRAM / HBM (GiB allocated & reserved)
- Numerical parity vs fp32 or saved reference snapshot, plus Dynamo graph-break check
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eigenrhythm.device import (
    amp_device_type,
    get_xla_device,
    tpu_available,
    tpu_hardware_info,
    tpu_sync,
    xla_available,
    xla_hardware_info,
    xla_sync,
)
from eigenrhythm.encoder_v2 import (
    CompiledPostBackwardStep,
    EncoderV2Stage1Loss,
    FeatureSpecAugment,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugment,
    build_encoder_v22_base,
    build_encoder_v2_base,
    build_encoder_v2_preset,
    build_v2_adamw,
    estimate_encoder_v2_base_step_flops,
    stage1_v2_train_step,
)

# Dense peak BF16 TFLOPS reference (matching scripts/w3_train_worker.py & w3_backbone_showdown.py)
PEAK_BF16_TFLOPS: dict[str, float] = {
    "RTX PRO 6000 BLACKWELL": 500.0,
    "RTX PRO 6000": 500.0,
    "BLACKWELL": 500.0,
    "H200": 989.0,
    "H100": 989.0,
    "L40S": 362.0,
    "A100": 312.0,
    "L4": 121.0,
    "RADEON 8060S": 59.392,
    "8060S": 59.392,
    "TPU V6E": 918.0,
    "V6E1": 918.0,
    "TRILLIUM": 918.0,
    "TPU V5P": 459.0,
    "TPU V5E": 197.0,
    "V5E1": 197.0,
    "TPU": 197.0,
    "CPU": 0.5,
}


def resolve_device(device_arg: str) -> tuple[torch.device, str]:
    d = device_arg.lower().strip()
    if d == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        dev = torch.device("cuda:0")
        name = torch.cuda.get_device_name(0)
        return dev, name
    if d == "tpu":
        if tpu_available():
            dev = torch.device("tpu:0")
            name, _hbm = tpu_hardware_info(dev)
            return dev, name or "TPU"
        if xla_available():
            dev = get_xla_device()
            name, _hbm = xla_hardware_info(dev)
            return dev, name or f"TPU ({dev})"
        raise RuntimeError("--device tpu requested but neither torch_tpu (torch.accelerator) nor torch_xla is available")
    if d == "cpu":
        return torch.device("cpu"), "CPU"
    raise ValueError(f"Unsupported --device {device_arg!r}; expected cuda|tpu|cpu")


def get_peak_tflops(gpu_name: str, override: float | None = None) -> float:
    if override is not None and override > 0.0:
        return float(override)
    upper = (gpu_name or "CPU").upper()
    for key in sorted(PEAK_BF16_TFLOPS.keys(), key=len, reverse=True):
        if key in upper:
            return float(PEAK_BF16_TFLOPS[key])
    return 312.0 if ("CUDA" in upper or "NVIDIA" in upper) else 0.5


def device_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "tpu":
        tpu_sync(wait=True)
    elif device.type == "xla":
        xla_sync(wait=True)


def reset_peak_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "tpu":
        acc = getattr(torch, "accelerator", None)
        if acc is not None:
            for fn_name in ("empty_cache", "reset_peak_memory_stats"):
                fn = getattr(acc, fn_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass


def read_peak_memory_gib(device: torch.device) -> tuple[float, float]:
    if device.type == "cuda":
        alloc = torch.cuda.max_memory_allocated(device) / float(1024**3)
        resv = torch.cuda.max_memory_reserved(device) / float(1024**3)
        return alloc, resv
    if device.type == "tpu":
        acc = getattr(torch, "accelerator", None)
        if acc is not None:
            alloc, resv = 0.0, 0.0
            for attr, is_resv in (("max_memory_allocated", False), ("max_memory_reserved", True)):
                fn = getattr(acc, attr, None)
                if callable(fn):
                    try:
                        val = float(fn()) / float(1024**3)
                        if is_resv:
                            resv = val
                        else:
                            alloc = val
                    except Exception:
                        pass
            return alloc, resv
    return 0.0, 0.0


def measure_empirical_gemm_peak_tflops(
    device: torch.device,
    *,
    use_bf16: bool = True,
    use_compile: bool = True,
    dim: int | None = None,
    reps: int = 8,
) -> dict[str, Any]:
    """Measure empirical dense square GEMM TFLOPS ceiling on the active device."""
    n = int(dim) if dim is not None else (512 if device.type == "cpu" else 4096)
    dt = torch.bfloat16 if (use_bf16 and device.type in ("cuda", "tpu", "xla")) else torch.float32
    a = torch.randn((n, n), device=device, dtype=dt)
    b = torch.randn((n, n), device=device, dtype=dt)

    def _gemm_block(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = x @ y
        for _ in range(max(0, int(reps) - 1)):
            out = out + (x @ y)
        return out

    fn: Any = _gemm_block
    compiled = False
    if use_compile and device.type in ("cuda", "tpu"):
        try:
            torch._dynamo.reset()
            fn = (
                torch.compile(_gemm_block, backend="tpu", dynamic=False)
                if device.type == "tpu"
                else torch.compile(_gemm_block, mode="default", dynamic=False)
            )
            compiled = True
        except Exception:
            fn = _gemm_block

    for _ in range(3):
        _ = fn(a, b)
    device_sync(device)

    iters = 10 if device.type != "cpu" else 3
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn(a, b)
    device_sync(device)
    elapsed_s = max(1e-9, time.perf_counter() - t0)
    total_flops = float(iters) * float(reps) * 2.0 * float(n) * float(n) * float(n)
    tf = (total_flops / elapsed_s) / 1e12
    del a, b, fn
    reset_peak_memory(device)
    return {
        "dim": n,
        "reps": int(reps),
        "dtype": str(dt).replace("torch.", ""),
        "compiled": compiled,
        "tflops": round(tf, 3),
    }


def build_synthetic_stage1_batch(
    batch_size: int,
    device: torch.device,
    *,
    t_frames: int = 1440,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Build deterministic synthetic Stage-1 features, aux_stats, and all v2.2 teacher targets."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    B = int(batch_size)
    K = 6
    G = 3

    feats = torch.randn((B, 240, t_frames), generator=g, dtype=torch.float32).to(device)
    aux_stats = torch.randn((B, t_frames, 4), generator=g, dtype=torch.float32).to(device)
    aux_stats[:, :, 3] = torch.sigmoid(aux_stats[:, :, 3])

    def _unit(shape: tuple[int, ...]) -> torch.Tensor:
        t = torch.randn(shape, generator=g, dtype=torch.float32)
        t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return t.to(device)

    valid_all = torch.ones((B,), dtype=torch.bool, device=device)
    targets: dict[str, torch.Tensor] = {
        "mulan": _unit((B, 512)),
        "valid_mulan": valid_all,
        "clap2": _unit((B, 512)),
        "clap2_mid": _unit((B, 1024)),
        "valid_clap2": valid_all,
        "mert_whitened": _unit((B, 512)),
        "mert_ep_alf": _unit((B, 1024)),
        "mert_groups": _unit((B, G, 1024)),
        "valid_mert": valid_all,
        "omar_mix": _unit((B, K, G, 1024)),
        "valid_omar_mix": valid_all,
        "omar_stems": _unit((B, 4, K, G, 1024)),
        "valid_omar_stems": valid_all,
        "stem_active": torch.rand((B, K, 4), generator=g, dtype=torch.float32).to(device),
        "dynamics": torch.randn((B, 16), generator=g, dtype=torch.float32).to(device),
        "valid_dynamics": valid_all,
        "trajectory": torch.rand((B, 6), generator=g, dtype=torch.float32).to(device),
    }
    return feats, aux_stats, targets


def compute_step_flops_breakdown(
    model: nn.Module,
    batch_size: int,
    *,
    seq_len: int = 240,
    drop_ratio: float = 0.60,
    stage: str = "stage1",
) -> dict[str, float]:
    """Compute both Model FLOPs (3x fwd) and Hardware FLOPs (adding grad-checkpoint recompute)."""
    cfg = model.cfg
    # Prefer extended helper if available
    try:
        model_flops = float(
            estimate_encoder_v2_base_step_flops(
                cfg,
                batch_size=batch_size,
                seq_len=seq_len,
                active_drop_ratio=drop_ratio,
                stage=stage,
                include_grad_checkpoint_recompute=False,
            )
        )
        hw_flops = float(
            estimate_encoder_v2_base_step_flops(
                cfg,
                batch_size=batch_size,
                seq_len=seq_len,
                active_drop_ratio=drop_ratio,
                stage=stage,
                include_grad_checkpoint_recompute=True,
            )
        )
        recompute_flops = max(0.0, hw_flops - model_flops)
    except TypeError:
        model_flops = float(
            estimate_encoder_v2_base_step_flops(
                cfg,
                batch_size=batch_size,
                seq_len=seq_len,
                active_drop_ratio=drop_ratio,
                stage=stage,
            )
        )
        # Fallback recompute accounting for baseline before model.py update
        recompute_flops = 0.0
        if getattr(model, "grad_checkpoint", False) and stage == "stage1":
            B = int(batch_size)
            T_full = int(seq_len)
            dr = float(drop_ratio)
            if dr <= 0.0:
                T_upper = T_full
            elif cfg.stratified_segment_drop and (T_full % cfg.temporal_k == 0):
                w = T_full // cfg.temporal_k
                T_upper = cfg.temporal_k * max(1, min(w, int(round(w * (1.0 - dr)))))
            else:
                T_upper = max(1, min(T_full, int(round(T_full * (1.0 - dr)))))
            D = int(cfg.d_model)
            H = int(cfg.n_heads)
            Hkv = int(cfg.n_kv_heads or H)
            Dh = D // H
            ffn = int(cfg.ffn_dim)
            k_conv = int(cfg.conv_kernel)
            early_fwd = int(cfg.n_early_layers) * 2.0 * B * T_full * (D * k_conv + 3 * D * int(cfg.early_ffn_dim))
            q_dim = H * Dh
            kv_dim = Hkv * Dh
            attn_proj = D * (2 * q_dim + 2 * kv_dim + kv_dim + H + D)
            attn_qk_av = 4.0 * H * T_upper * T_upper * Dh
            upper_fwd = int(cfg.effective_upper_layers) * 2.0 * B * (
                T_upper * attn_proj + attn_qk_av + T_upper * (3 * D * ffn)
            )
            recompute_flops = early_fwd + upper_fwd
        hw_flops = model_flops + recompute_flops
    return {
        "model_flops": model_flops,
        "recompute_flops": recompute_flops,
        "hardware_flops": hw_flops,
    }


def profile_per_module_ms(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    aug_mod: nn.Module,
    spec_aug_mod: nn.Module,
    feats: torch.Tensor,
    aux_stats: torch.Tensor,
    targets: dict[str, torch.Tensor],
    *,
    device: torch.device,
    use_bf16: bool,
    n_iters: int = 5,
) -> dict[str, float]:
    """Safe wall-clock per-stage breakdown using forward hooks + device_sync (zero rocprofv3)."""
    buckets: dict[str, list[float]] = {
        "Aug": [],
        "ConvStem": [],
        "EarlyConvNeXt": [],
        "DiffV2_Attn": [],
        "DiffV2_MLP": [],
        "LayerWeight_Readout": [],
        "Loss_Heads": [],
        "Backward": [],
        "Optimizer": [],
        "Total_Hooked": [],
    }

    amp_dt = torch.bfloat16 if (use_bf16 and device.type in ("cuda", "tpu", "xla")) else None
    dev_type = amp_device_type(device)
    use_amp = amp_dt is not None

    # Use pre/post hooks on key submodules inside eager model
    stage_accum: dict[str, float] = {}
    t_starts: dict[int, float] = {}
    hooks: list[Any] = []

    def _make_hooks(bucket_name: str):
        def _pre(_mod, _inp):
            device_sync(device)
            t_starts[id(_mod)] = time.perf_counter()

        def _post(_mod, _inp, _out):
            device_sync(device)
            dt = (time.perf_counter() - t_starts[id(_mod)]) * 1000.0
            stage_accum[bucket_name] = stage_accum.get(bucket_name, 0.0) + dt

        return _pre, _post

    def _register(mod: nn.Module, name: str):
        pre, post = _make_hooks(name)
        hooks.append(mod.register_forward_pre_hook(pre))
        hooks.append(mod.register_forward_hook(post))

    _register(model.stem, "ConvStem")
    for eblk in model.early_layers:
        _register(eblk, "EarlyConvNeXt")
    for blk in model.layers:
        _register(blk.attn, "DiffV2_Attn")
        _register(blk.ff, "DiffV2_MLP")

    try:
        # 1 warmup
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev_type, dtype=amp_dt or torch.bfloat16, enabled=use_amp):
            f_a, a_a, t_a, _ = aug_mod(feats, aux_stats, targets)
            f_a = spec_aug_mod(f_a)
            out = model.forward_features(f_a, a_a, return_teacher=True, include_cf=False)
            loss, _ = criterion(out, t_a, return_metrics=False)
        loss.backward()
        optimizer.step()
        device_sync(device)

        for _ in range(max(1, int(n_iters))):
            stage_accum.clear()
            optimizer.zero_grad(set_to_none=True)
            device_sync(device)
            t_total0 = time.perf_counter()

            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dt or torch.bfloat16, enabled=use_amp):
                f_a, a_a, t_a, _ = aug_mod(feats, aux_stats, targets)
                f_a = spec_aug_mod(f_a)
            device_sync(device)
            t_aug = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dt or torch.bfloat16, enabled=use_amp):
                out = model.forward_features(f_a, a_a, return_teacher=True, include_cf=False)
            device_sync(device)
            t_model_fwd = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dt or torch.bfloat16, enabled=use_amp):
                loss, _ = criterion(out, t_a, return_metrics=False)
            device_sync(device)
            t_loss = (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            loss.backward()
            device_sync(device)
            t_bwd = (time.perf_counter() - t3) * 1000.0

            t4 = time.perf_counter()
            optimizer.step()
            device_sync(device)
            t_opt = (time.perf_counter() - t4) * 1000.0

            t_total = (time.perf_counter() - t_total0) * 1000.0

            stem_ms = stage_accum.get("ConvStem", 0.0)
            early_ms = stage_accum.get("EarlyConvNeXt", 0.0)
            attn_ms = stage_accum.get("DiffV2_Attn", 0.0)
            mlp_ms = stage_accum.get("DiffV2_MLP", 0.0)
            rest_fwd_ms = max(0.0, t_model_fwd - (stem_ms + early_ms + attn_ms + mlp_ms))

            buckets["Aug"].append(t_aug)
            buckets["ConvStem"].append(stem_ms)
            buckets["EarlyConvNeXt"].append(early_ms)
            buckets["DiffV2_Attn"].append(attn_ms)
            buckets["DiffV2_MLP"].append(mlp_ms)
            buckets["LayerWeight_Readout"].append(rest_fwd_ms)
            buckets["Loss_Heads"].append(t_loss)
            buckets["Backward"].append(t_bwd)
            buckets["Optimizer"].append(t_opt)
            buckets["Total_Hooked"].append(t_total)
    finally:
        for h in hooks:
            h.remove()

    return {k: round(sum(v) / max(1, len(v)), 3) for k, v in buckets.items()}


def _build_bench_model(
    version: str,
    *,
    arch_preset: str | None = None,
    drop_ratio: float = 0.0,
    with_teacher_heads: bool = True,
):
    if arch_preset:
        return build_encoder_v2_preset(
            arch_preset,
            drop_ratio=float(drop_ratio),
            with_teacher_heads=with_teacher_heads,
        )
    builder = build_encoder_v22_base if version == "v2.2" else build_encoder_v2_base
    return builder(drop_ratio=float(drop_ratio), with_teacher_heads=with_teacher_heads)


def capture_parity_snapshot(
    version: str,
    device: torch.device,
    *,
    use_bf16: bool,
    drop_ratio: float = 0.0,
    batch_size: int = 4,
    seed: int = 42,
    arch_preset: str | None = None,
) -> dict[str, torch.Tensor]:
    """Run deterministic forward+backward on small batch and return outputs, loss, and sample grads."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = _build_bench_model(
        version, arch_preset=arch_preset, drop_ratio=drop_ratio, with_teacher_heads=True
    ).to(device)
    model.eval()  # Disable dropout randomness for deterministic numerical parity
    # Keep training grads enabled
    crit = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5 if model.cfg.with_acoustic_mrl_head else 0.0).to(device)
    crit.eval()
    feats, aux_stats, targets = build_synthetic_stage1_batch(batch_size, device, seed=seed + 7)

    amp_dt = torch.bfloat16 if (use_bf16 and device.type in ("cuda", "tpu", "xla")) else None
    dev_type = amp_device_type(device)
    with torch.amp.autocast(device_type=dev_type, dtype=amp_dt or torch.bfloat16, enabled=(amp_dt is not None)):
        out = model.forward_features(feats, aux_stats, return_teacher=True, include_cf=False)
        loss, _ = crit(out, targets, return_metrics=False)
    loss.backward()
    device_sync(device)

    snap: dict[str, torch.Tensor] = {
        "loss": loss.detach().float().cpu(),
    }
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_compact", "stem_active_logits", "dynamics_16", "trajectory"):
        if k in out:
            snap[f"out_{k}"] = out[k].detach().float().cpu()
    if "acoustic_mrl_emb" in out:
        snap["out_acoustic_mrl_emb"] = out["acoustic_mrl_emb"].detach().float().cpu()
    for name in (
        "stem.fuse_proj.weight",
        "stem.patch_proj.weight",
        "layers.0.attn.q_proj.weight",
        "layers.0.attn.out_proj.weight",
        "layers.0.ff.w12.weight",
        "layer_weights.mulan.logits",
        "mulan_head.1.weight",
    ):
        for pn, p in model.named_parameters():
            if pn == name and p.grad is not None:
                snap[f"grad_{name}"] = p.grad.detach().float().cpu()
                break
    return snap


def compare_parity_snapshots(ref: dict[str, torch.Tensor], cur: dict[str, torch.Tensor]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    all_finite = True
    min_cos = 1.0
    max_abs = 0.0
    for k, rv in ref.items():
        if k not in cur:
            continue
        cv = cur[k]
        fin = bool(torch.isfinite(cv).all().item())
        all_finite = all_finite and fin
        diff = (cv - rv).abs().max().item() if fin else float("inf")
        max_abs = max(max_abs, diff)
        if rv.numel() > 1:
            r_flat = rv.reshape(-1)
            c_flat = cv.reshape(-1)
            denom = (r_flat.norm() * c_flat.norm()).clamp(min=1e-12)
            cos = float((r_flat @ c_flat / denom).item()) if fin else float("nan")
            min_cos = min(min_cos, cos)
        else:
            cos = 1.0 if diff < 1e-3 else 0.0
        report[k] = {"cos": round(cos, 6), "max_abs_diff": round(diff, 6), "finite": fin}
    return {
        "all_finite": all_finite,
        "min_cos": round(min_cos, 6),
        "max_abs_diff": round(max_abs, 6),
        "details": report,
    }


def check_dynamo_graph_breaks(
    version: str,
    device: torch.device,
    *,
    drop_ratio: float,
    mxu_align_tokens: int | None = None,
    grad_checkpoint: int = 0,
    use_bf16: bool = False,
    arch_preset: str | None = None,
    attn_impl: str | None = None,
) -> dict[str, Any]:
    """Run `torch._dynamo.explain` on `Stage1ForwardLossModule` to verify 0 graph breaks."""
    torch._dynamo.reset()
    model = _build_bench_model(
        version, arch_preset=arch_preset, drop_ratio=drop_ratio, with_teacher_heads=True
    ).to(device)
    eff_attn_impl = str(attn_impl) if attn_impl is not None else str(model.cfg.attn_impl)
    model.cfg.attn_impl = eff_attn_impl
    for blk in model.layers:
        if hasattr(blk, "attn") and hasattr(blk.attn, "attn_impl"):
            blk.attn.attn_impl = eff_attn_impl
    model.set_grad_checkpoint(bool(grad_checkpoint))
    if mxu_align_tokens is not None:
        eff_mxu = max(0, int(mxu_align_tokens))
        if hasattr(model, "set_mxu_align_tokens"):
            model.set_mxu_align_tokens(eff_mxu)
        else:
            model.cfg.mxu_align_tokens = eff_mxu
    model.train()
    crit = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5 if model.cfg.with_acoustic_mrl_head else 0.0).to(device)
    aug = Stage1LoudnessEQAugment().to(device)
    spec = FeatureSpecAugment().to(device)
    fused = Stage1ForwardLossModule(model, crit, input_aug=aug, spec_aug=spec)
    feats, aux_stats, targets = build_synthetic_stage1_batch(4, device, seed=99)
    amp_dt = torch.bfloat16 if (use_bf16 and device.type in ("cuda", "tpu", "xla")) else None
    dev_type = amp_device_type(device)
    with torch.amp.autocast(device_type=dev_type, dtype=amp_dt or torch.bfloat16, enabled=(amp_dt is not None)):
        exp = torch._dynamo.explain(fused)(
            feats, aux_stats, targets, apply_input_aug=True, apply_spec_aug=True, in_tail=False
        )
    return {
        "graph_count": int(exp.graph_count),
        "graph_break_count": int(exp.graph_break_count),
        "break_reasons": [str(r) for r in (exp.break_reasons or [])[:5]],
    }


def run_single_config(
    *,
    version: str,
    device: torch.device,
    gpu_name: str,
    batch_size: int,
    drop_ratio: float,
    mxu_align_tokens: int | None,
    grad_checkpoint: int,
    grad_checkpoint_every: int,
    use_compile: bool,
    compile_mode: str,
    use_bf16: bool,
    warmup_steps: int,
    bench_steps: int,
    target_seconds: float,
    profile_modules: bool,
    peak_tflops_override: float | None,
    attn_impl: str | None = None,
    compiled_post_bwd: bool = False,
    exclude_cf: bool = False,
    arch_preset: str | None = None,
) -> dict[str, Any]:
    reset_peak_memory(device)
    torch._dynamo.reset()

    if device.type == "cuda" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False
    elif device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    model = _build_bench_model(
        version, arch_preset=arch_preset, drop_ratio=float(drop_ratio), with_teacher_heads=True
    ).to(device)
    eff_attn_impl = str(attn_impl) if attn_impl is not None else str(model.cfg.attn_impl)
    model.cfg.attn_impl = eff_attn_impl
    for blk in model.layers:
        if hasattr(blk, "attn") and hasattr(blk.attn, "attn_impl"):
            blk.attn.attn_impl = eff_attn_impl
    if grad_checkpoint_every > 1:
        try:
            model.set_grad_checkpoint(bool(grad_checkpoint), every=int(grad_checkpoint_every))
        except TypeError:
            model.set_grad_checkpoint(bool(grad_checkpoint))
    else:
        model.set_grad_checkpoint(bool(grad_checkpoint))
    if mxu_align_tokens is not None:
        eff_mxu = max(0, int(mxu_align_tokens))
        if hasattr(model, "set_mxu_align_tokens"):
            model.set_mxu_align_tokens(eff_mxu)
        else:
            model.cfg.mxu_align_tokens = eff_mxu
    resolved_mxu_align = int(getattr(model.cfg, "mxu_align_tokens", 0))

    model.train()
    crit = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5 if model.cfg.with_acoustic_mrl_head else 0.0).to(device)
    aug_mod = Stage1LoudnessEQAugment().to(device)
    spec_aug_mod = FeatureSpecAugment().to(device)
    opt = build_v2_adamw(
        model,
        crit,
        lr=3e-4,
        weight_decay=0.05,
        stage="stage1",
        exclude_cf_in_stage1=bool(exclude_cf),
    )

    feats, aux_stats, targets = build_synthetic_stage1_batch(batch_size, device, seed=1234)
    amp_dt = torch.bfloat16 if (use_bf16 and device.type in ("cuda", "tpu", "xla")) else None

    # Measure effective T_upper directly from model config / helper
    from eigenrhythm.encoder_v2.backbone import sample_token_drop_indices

    if drop_ratio <= 0.0:
        t_upper_actual = 240
    else:
        try:
            pos_probe = sample_token_drop_indices(
                1,
                240,
                drop_ratio,
                n_segments=model.cfg.temporal_k if model.cfg.stratified_segment_drop else None,
                align_to=resolved_mxu_align if resolved_mxu_align > 0 else None,
                device=torch.device("cpu"),
            )
        except TypeError:
            pos_probe = sample_token_drop_indices(
                1,
                240,
                drop_ratio,
                n_segments=model.cfg.temporal_k if model.cfg.stratified_segment_drop else None,
                device=torch.device("cpu"),
            )
        t_upper_actual = int(pos_probe.shape[1])

    # Optional per-module breakdown in eager mode (before compile)
    module_breakdown: dict[str, float] = {}
    if profile_modules:
        module_breakdown = profile_per_module_ms(
            model,
            crit,
            opt,
            aug_mod,
            spec_aug_mod,
            feats,
            aux_stats,
            targets,
            device=device,
            use_bf16=use_bf16,
            n_iters=4,
        )

    fused_mod = Stage1ForwardLossModule(
        model,
        crit,
        input_aug=aug_mod,
        spec_aug=spec_aug_mod,
        input_dtype=amp_dt,
    )
    compiled_mod: nn.Module | None = fused_mod
    if use_compile and device.type in ("cuda", "tpu"):
        if device.type == "tpu":
            compiled_mod = torch.compile(fused_mod, backend="tpu", dynamic=False)
        else:
            compiled_mod = torch.compile(fused_mod, mode=compile_mode, dynamic=False)

    trainable_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not (exclude_cf and n.startswith("cf_branch."))
    ] + [
        p for p in crit.parameters() if p.requires_grad
    ]
    post_bwd_step: CompiledPostBackwardStep | None = (
        CompiledPostBackwardStep(
            opt,
            model,
            ema=None,
            grad_clip=1.0,
            skip_ema_prefixes=("cf_branch.",) if exclude_cf else (),
            compile_backend=("tpu" if device.type == "tpu" else ("inductor" if device.type == "cuda" else None))
            if use_compile
            else None,
            compile_mode=compile_mode,
        )
        if compiled_post_bwd
        else None
    )

    # Warmup (includes compile time if --compile)
    t_warm0 = time.perf_counter()
    for _ in range(max(1, int(warmup_steps))):
        stage1_v2_train_step(
            model,
            crit,
            opt,
            feats=feats,
            aux_stats=aux_stats,
            targets=targets,
            compiled_step_module=compiled_mod,
            apply_input_aug=True,
            apply_spec_aug=True,
            in_tail=False,
            trainable_params=trainable_params,
            amp_dtype=amp_dt,
            return_metrics=False,
            error_if_nonfinite=False,
            post_bwd_step=post_bwd_step,
        )
    device_sync(device)
    warmup_s = time.perf_counter() - t_warm0

    # Reset peak memory right before timed run so peak reflects steady-state step
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    device_sync(device)
    t0 = time.perf_counter()
    n_done = 0
    loss_accum: torch.Tensor | None = None
    while True:
        res = stage1_v2_train_step(
            model,
            crit,
            opt,
            feats=feats,
            aux_stats=aux_stats,
            targets=targets,
            compiled_step_module=compiled_mod,
            apply_input_aug=True,
            apply_spec_aug=True,
            in_tail=False,
            trainable_params=trainable_params,
            amp_dtype=amp_dt,
            return_metrics=False,
            error_if_nonfinite=False,
            post_bwd_step=post_bwd_step,
        )
        lt = res.get("_loss_tensor")
        if isinstance(lt, torch.Tensor):
            loss_accum = lt if loss_accum is None else (loss_accum + lt)
        n_done += 1
        if n_done >= int(bench_steps):
            if target_seconds <= 0.0:
                break
            device_sync(device)
            if (time.perf_counter() - t0) >= float(target_seconds):
                break
    device_sync(device)
    elapsed_s = max(1e-6, time.perf_counter() - t0)

    finite_ok = True
    if loss_accum is not None:
        finite_ok = bool(torch.isfinite(loss_accum).item())

    peak_alloc_gib, peak_resv_gib = read_peak_memory_gib(device)
    flops_info = compute_step_flops_breakdown(model, batch_size, seq_len=240, drop_ratio=drop_ratio, stage="stage1")
    peak_tflops = get_peak_tflops(gpu_name, override=peak_tflops_override)

    ms_per_step = 1000.0 * elapsed_s / max(1, n_done)
    samples_per_s = (float(batch_size) * float(n_done)) / elapsed_s
    model_tflops = (float(n_done) * flops_info["model_flops"]) / (elapsed_s * 1e12)
    hw_tflops = (float(n_done) * flops_info["hardware_flops"]) / (elapsed_s * 1e12)
    model_mfu_pct = 100.0 * model_tflops / max(peak_tflops, 1e-9)
    hw_mfu_pct = 100.0 * hw_tflops / max(peak_tflops, 1e-9)

    result = {
        "version": version,
        "device": device.type,
        "accelerator": gpu_name,
        "batch_size": int(batch_size),
        "drop_ratio": float(drop_ratio),
        "t_upper": int(t_upper_actual),
        "mxu_align_tokens": int(resolved_mxu_align),
        "attn_impl": str(eff_attn_impl),
        "arch_preset": arch_preset,
        "grad_checkpoint": int(grad_checkpoint),
        "grad_checkpoint_every": int(grad_checkpoint_every),
        "compile": bool(use_compile),
        "compile_mode": compile_mode if use_compile else "eager",
        "bf16": bool(use_bf16),
        "steps_measured": int(n_done),
        "warmup_s": round(warmup_s, 2),
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_step": round(ms_per_step, 2),
        "samples_per_s": round(samples_per_s, 2),
        "step_model_tflops": round(flops_info["model_flops"] / 1e12, 6),
        "step_recompute_tflops": round(flops_info["recompute_flops"] / 1e12, 6),
        "step_hw_tflops": round(flops_info["hardware_flops"] / 1e12, 6),
        "achieved_model_tflops": round(model_tflops, 3),
        "achieved_hw_tflops": round(hw_tflops, 3),
        "peak_tflops": round(peak_tflops, 3),
        "model_mfu_pct": round(model_mfu_pct, 2),
        "hw_mfu_pct": round(hw_mfu_pct, 2),
        "peak_vram_alloc_gib": round(peak_alloc_gib, 3),
        "peak_vram_reserved_gib": round(peak_resv_gib, 3),
        "finite_ok": finite_ok,
        "module_breakdown_ms": module_breakdown,
    }

    del compiled_mod, fused_mod, opt, crit, model, feats, aux_stats, targets
    reset_peak_memory(device)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone synthetic MFU/HBM microbenchmark for encoder_v2")
    p.add_argument("--device", choices=("cuda", "tpu", "cpu"), default="cuda")
    p.add_argument("--version", choices=("v2.1", "v2.2"), default="v2.2")
    p.add_argument(
        "--arch-preset",
        choices=("v2.1-base", "v2.2-base", "v2.3-w4-wide"),
        default=None,
        help="Optional opt-in architecture preset (e.g. 'v2.3-w4-wide')",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--drop-ratio",
        type=str,
        default="0.60,0.4667,0.00",
        help="Single float or comma-separated sweep (e.g. 0.60,0.4667,0.00)",
    )
    p.add_argument(
        "--mxu-align-tokens",
        type=int,
        default=None,
        help="Optional token alignment multiple (e.g. 128; 0 disables; omitted uses preset default)",
    )
    p.add_argument("--grad-checkpoint", type=int, choices=(0, 1), default=0)
    p.add_argument("--grad-checkpoint-every", type=int, default=1, help="Selective grad-ckpt stride (1=all, 2=every 2nd)")
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument(
        "--attn-impl",
        choices=("auto", "sdpa", "diff_fused_math"),
        default=None,
        help="Attention kernel implementation (omitted uses preset default)",
    )
    p.add_argument("--compiled-post-bwd", action="store_true", default=False)
    p.add_argument("--exclude-cf", action="store_true", default=False)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--bench-steps", type=int, default=15)
    p.add_argument("--seconds", type=float, default=0.0, help="Minimum timed seconds per config (0 = fixed bench-steps)")
    p.add_argument("--profile-modules", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--peak-tflops", type=float, default=None)
    p.add_argument("--measure-gemm-peak", action="store_true", default=False, help="Measure empirical 4096x4096 BF16 GEMM peak TFLOPS")
    p.add_argument("--save-ref", type=str, default=None, help="Save deterministic parity snapshot (.pt)")
    p.add_argument("--compare-ref", type=str, default=None, help="Compare parity snapshot against saved .pt")
    p.add_argument("--check-dynamo", action="store_true", default=False)
    p.add_argument("--json-out", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device, gpu_name = resolve_device(args.device)
    drop_ratios = [float(x.strip()) for x in str(args.drop_ratio).split(",") if x.strip()]

    print(
        f"[bench_encoder_mfu] version={args.version} arch_preset={args.arch_preset} device={device} ({gpu_name}) "
        f"B={args.batch_size} bf16={args.bf16} compile={args.compile} gc={args.grad_checkpoint} "
        f"gc_every={args.grad_checkpoint_every} mxu_align={args.mxu_align_tokens}"
    )

    all_results: dict[str, Any] = {
        "device": device.type,
        "accelerator": gpu_name,
        "version": args.version,
        "arch_preset": args.arch_preset,
        "runs": [],
    }
    emp_gemm_tf: float | None = None
    if args.measure_gemm_peak:
        gemm_info = measure_empirical_gemm_peak_tflops(device, use_bf16=args.bf16, use_compile=True)
        emp_gemm_tf = float(gemm_info["tflops"])
        all_results["empirical_gemm_peak"] = gemm_info
        ds_peak = get_peak_tflops(gpu_name, override=args.peak_tflops)
        print(
            f"  empirical GEMM peak ({gemm_info['dim']}x{gemm_info['dim']} {gemm_info['dtype']} "
            f"compiled={gemm_info['compiled']}): {emp_gemm_tf:.2f} TF "
            f"({100.0 * emp_gemm_tf / max(ds_peak, 1e-9):.1f}% of datasheet {ds_peak:.1f} TF)"
        )

    for dr in drop_ratios:
        res = run_single_config(
            version=args.version,
            device=device,
            gpu_name=gpu_name,
            batch_size=args.batch_size,
            drop_ratio=dr,
            mxu_align_tokens=args.mxu_align_tokens,
            grad_checkpoint=args.grad_checkpoint,
            grad_checkpoint_every=args.grad_checkpoint_every,
            use_compile=args.compile,
            compile_mode=args.compile_mode,
            use_bf16=args.bf16,
            warmup_steps=args.warmup_steps,
            bench_steps=args.bench_steps,
            target_seconds=args.seconds,
            profile_modules=args.profile_modules,
            peak_tflops_override=args.peak_tflops,
            attn_impl=args.attn_impl,
            compiled_post_bwd=args.compiled_post_bwd,
            exclude_cf=args.exclude_cf,
            arch_preset=args.arch_preset,
        )
        if emp_gemm_tf is not None and emp_gemm_tf > 0.0:
            res["empirical_gemm_tflops"] = round(emp_gemm_tf, 3)
            res["pct_empirical_gemm_peak"] = round(100.0 * float(res["achieved_model_tflops"]) / emp_gemm_tf, 2)
        all_results["runs"].append(res)
        emp_suffix = (
            f" | {res['pct_empirical_gemm_peak']:5.2f}% empGEMM"
            if "pct_empirical_gemm_peak" in res
            else ""
        )
        print(
            f"  dr={dr:.4f} T={res['t_upper']:3d} | {res['ms_per_step']:6.2f} ms/step | "
            f"{res['samples_per_s']:6.1f} samp/s | "
            f"model={res['achieved_model_tflops']:5.2f} TF ({res['model_mfu_pct']:5.2f}% MFU{emp_suffix}) | "
            f"hw={res['achieved_hw_tflops']:5.2f} TF ({res['hw_mfu_pct']:5.2f}% MFU) | "
            f"VRAM={res['peak_vram_alloc_gib']:.2f} GiB (resv {res['peak_vram_reserved_gib']:.2f}) | "
            f"finite={res['finite_ok']}"
        )
        if res["module_breakdown_ms"]:
            mb = res["module_breakdown_ms"]
            parts = " ".join(f"{k}={v:.1f}ms" for k, v in mb.items())
            print(f"    breakdown: {parts}")

    if args.save_ref:
        snap_fp32 = capture_parity_snapshot(args.version, device, use_bf16=False, drop_ratio=0.0, arch_preset=args.arch_preset)
        snap_bf16 = capture_parity_snapshot(args.version, device, use_bf16=True, drop_ratio=0.0, arch_preset=args.arch_preset)
        ref_p = Path(args.save_ref)
        ref_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"fp32": snap_fp32, "bf16": snap_bf16}, ref_p)
        print(f"  saved parity reference to {ref_p}")

    if args.compare_ref:
        ref_bundle = torch.load(args.compare_ref, map_location="cpu", weights_only=True)
        cur_fp32 = capture_parity_snapshot(args.version, device, use_bf16=False, drop_ratio=0.0, arch_preset=args.arch_preset)
        cur_bf16 = capture_parity_snapshot(args.version, device, use_bf16=True, drop_ratio=0.0, arch_preset=args.arch_preset)
        p32 = compare_parity_snapshots(ref_bundle["fp32"], cur_fp32)
        p16 = compare_parity_snapshots(ref_bundle["bf16"], cur_bf16)
        all_results["parity_fp32"] = p32
        all_results["parity_bf16"] = p16
        print(
            f"  parity fp32: finite={p32['all_finite']} min_cos={p32['min_cos']:.6f} max_abs={p32['max_abs_diff']:.6f}"
        )
        print(
            f"  parity bf16: finite={p16['all_finite']} min_cos={p16['min_cos']:.6f} max_abs={p16['max_abs_diff']:.6f}"
        )

    if args.check_dynamo:
        dyn = check_dynamo_graph_breaks(
            args.version,
            device,
            drop_ratio=drop_ratios[0],
            mxu_align_tokens=args.mxu_align_tokens,
            grad_checkpoint=args.grad_checkpoint,
            use_bf16=args.bf16,
            arch_preset=args.arch_preset,
            attn_impl=args.attn_impl,
        )
        all_results["dynamo"] = dyn
        print(
            f"  dynamo: graphs={dyn['graph_count']} graph_breaks={dyn['graph_break_count']} "
            f"reasons={dyn['break_reasons']}"
        )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"  wrote json report to {out_p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
