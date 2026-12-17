#!/usr/bin/env python3
"""Calibrated FX-Graph TPU/CUDA Roofline Simulator for real `w3_train_worker.py` Stage-1 training.

Traces the exact real Stage-1 training step (`Stage1ForwardLossModule`: optional `feats_u8`
dequantization + `CompiledTeacherWhitener` + `Stage1LoudnessEQAugment` + `FeatureSpecAugment`
+ `EncoderV2Base` + `EncoderV2Stage1Loss`, plus AOTAutograd backward and post-backward
`clip_grad_norm_` + `AdamW` + `UnwrappedModelEMA`) on CPU using `FakeTensorMode` +
`aot_autograd` (zero GPU/TPU hardware required, runs full production `B=96..512` in seconds).

For every traced ATen node, computes:
  - Honest dense/conv/attention FLOPs (cross-checked against `estimate_encoder_v2_base_step_flops`)
  - MXU-128 padded FLOPs (`ceil(M/128)*ceil(K/128)*ceil(N/128)` for TPU systolic arrays)
  - HBM bytes read/written under both **unfused/eager** and **compiler fused-region** models
  - Peak activation + state HBM estimate (from exact AOTAutograd fw->bw saved tensors)

Calibrates physical efficiency parameters against live Colab `V5E1` telemetry and predicts
compiled sustained real-loop MFU on `V6E1`, `V5E1`, `H100`, and `A100`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from functorch.compile import make_boxed_compiler
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode

# Allow running directly as `python scripts/sim_tpu_cuda_roofline.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from eigenrhythm.encoder_v2 import (  # noqa: E402
    CompiledTeacherWhitener,
    EncoderV2Base,
    EncoderV2BaseConfig,
    EncoderV2Stage1Loss,
    FeatureSpecAugment,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugment,
    TeacherZCAWhitener,
    estimate_encoder_v2_base_step_flops,
)


# ---------------------------------------------------------------------------
# Hardware Specifications & Primary Live V5E1 Telemetry Anchors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_bf16_tflops: float
    hbm_bw_gbs: float
    hbm_capacity_gib: float
    is_tpu: bool
    mxu_dim: int  # 128 for TPU MXU-128 accounting, 16 for NVIDIA Tensor Core
    # Physical sustained ceilings on large well-aligned kernels (calibrated)
    gemm_eff_compiled: float
    hbm_eff_compiled: float
    sdpa_eff_compiled: float
    # Eager / unfused physical parameters
    gemm_eff_eager: float
    hbm_eff_eager: float
    dispatch_us_per_op_eager: float
    dispatch_us_per_region_compiled: float


HARDWARE_SPECS: dict[str, HardwareSpec] = {
    "V6E1": HardwareSpec(
        name="V6E1",
        peak_bf16_tflops=918.0,
        hbm_bw_gbs=1600.0,
        hbm_capacity_gib=32.0,
        is_tpu=True,
        mxu_dim=128,
        gemm_eff_compiled=0.78,
        hbm_eff_compiled=0.78,
        sdpa_eff_compiled=0.45,
        gemm_eff_eager=0.48,
        hbm_eff_eager=0.35,
        dispatch_us_per_op_eager=48.0,
        dispatch_us_per_region_compiled=2.0,
    ),
    "V5E1": HardwareSpec(
        name="V5E1",
        peak_bf16_tflops=197.0,
        hbm_bw_gbs=819.2,
        hbm_capacity_gib=15.75,
        is_tpu=True,
        mxu_dim=128,
        gemm_eff_compiled=0.78,
        hbm_eff_compiled=0.78,
        sdpa_eff_compiled=0.45,
        gemm_eff_eager=0.48,
        hbm_eff_eager=0.62,
        dispatch_us_per_op_eager=30.0,
        dispatch_us_per_region_compiled=2.5,
    ),
    "H100": HardwareSpec(
        name="H100",
        peak_bf16_tflops=989.0,
        hbm_bw_gbs=3350.0,
        hbm_capacity_gib=80.0,
        is_tpu=False,
        mxu_dim=16,
        gemm_eff_compiled=0.78,
        hbm_eff_compiled=0.82,
        sdpa_eff_compiled=0.68,
        gemm_eff_eager=0.60,
        hbm_eff_eager=0.55,
        dispatch_us_per_op_eager=12.0,
        dispatch_us_per_region_compiled=2.5,
    ),
    "A100": HardwareSpec(
        name="A100",
        peak_bf16_tflops=312.0,
        hbm_bw_gbs=2000.0,
        hbm_capacity_gib=80.0,
        is_tpu=False,
        mxu_dim=16,
        gemm_eff_compiled=0.78,
        hbm_eff_compiled=0.80,
        sdpa_eff_compiled=0.65,
        gemm_eff_eager=0.62,
        hbm_eff_eager=0.58,
        dispatch_us_per_op_eager=14.0,
        dispatch_us_per_region_compiled=3.0,
    ),
}


@dataclass(frozen=True)
class LiveV5E1Anchor:
    """Primary live Colab V5E1 measurement from 2026-12-16 telemetry (`bench_encoder_mfu` & `w3_train_worker`)."""

    label: str
    batch_size: int
    drop_ratio: float
    mxu_align_tokens: int
    grad_checkpoint: bool
    grad_checkpoint_every: int
    compiled: bool
    measured_step_ms: float
    # Optional hook breakdown (note: forward hooks fire 1+recompute_frac times under grad_checkpoint)
    measured_diffv2_attn_hook_ms: float | None = None
    measured_diffv2_mlp_hook_ms: float | None = None
    measured_loss_heads_ms: float | None = None
    measured_backward_ms: float | None = None
    measured_optimizer_ms: float | None = None


LIVE_V5E1_ANCHORS: list[LiveV5E1Anchor] = [
    LiveV5E1Anchor(
        label="v5e1_eager_B96_T96_gc1",
        batch_size=96,
        drop_ratio=0.60,
        mxu_align_tokens=0,
        grad_checkpoint=True,
        grad_checkpoint_every=1,
        compiled=False,
        measured_step_ms=696.84,
        measured_diffv2_attn_hook_ms=179.4,
        measured_diffv2_mlp_hook_ms=21.8,
        measured_loss_heads_ms=79.8,
        measured_backward_ms=453.2,
        measured_optimizer_ms=15.5,
    ),
    LiveV5E1Anchor(
        label="v5e1_eager_B96_T128_gc2",
        batch_size=96,
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=True,
        grad_checkpoint_every=2,
        compiled=False,
        measured_step_ms=586.01,
        measured_diffv2_attn_hook_ms=110.3,
        measured_diffv2_mlp_hook_ms=26.6,
        measured_loss_heads_ms=64.0,
        measured_backward_ms=345.6,
    ),
    LiveV5E1Anchor(
        label="v5e1_eager_B96_T240_gc2",
        batch_size=96,
        drop_ratio=0.0,
        mxu_align_tokens=0,
        grad_checkpoint=True,
        grad_checkpoint_every=2,
        compiled=False,
        measured_step_ms=1488.30,
    ),
    LiveV5E1Anchor(
        label="v5e1_compiled_B96_T96_gc1",
        batch_size=96,
        drop_ratio=0.60,
        mxu_align_tokens=0,
        grad_checkpoint=True,
        grad_checkpoint_every=1,
        compiled=True,
        measured_step_ms=318.30,  # 636.6 ms / 2 microbatches (`ev[7]`)
    ),
]


# ---------------------------------------------------------------------------
# FX Node Accounting Utilities
# ---------------------------------------------------------------------------

_ZERO_COPY_OP_SUBSTRINGS = (
    "view",
    "reshape",
    "transpose",
    "permute",
    "aten.t.",
    "expand",
    "slice",
    "select",
    "split",
    "unbind",
    "unsqueeze",
    "squeeze",
    "detach",
    "alias",
    "as_strided",
    "getitem",
    "sym_size",
    "lift_fresh",
)

_BARRIER_COMPUTE_KINDS = ("gemm", "conv", "sdpa", "data_move")


def _effective_bf16_nbytes(val: Any) -> int:
    """Tensor bytes under real TPU/CUDA bf16 autocast (correcting CPU-autocast fp32 norm/conv artifacts)."""
    if isinstance(val, torch.Tensor):
        elem_sz = int(val.element_size())
        # On CPU autocast, F.rms_norm and conv decompositions emit fp32 intermediates that stay bf16 on TPU/CUDA.
        # Keep fp32 only for tiny stats/scalars/1D params (numel <= 65536) and integer/bool masks.
        if val.dtype == torch.float32 and val.ndim >= 3 and int(val.numel()) > 65536:
            elem_sz = 2
        return int(val.numel()) * elem_sz
    if isinstance(val, (tuple, list)):
        return sum(_effective_bf16_nbytes(v) for v in val)
    return 0


def _pad_multiple(x: int, align: int) -> int:
    if align <= 1 or x <= 0:
        return max(1, int(x))
    return ((int(x) + align - 1) // align) * align


def _tensor_nbytes(val: Any) -> int:
    if isinstance(val, torch.Tensor):
        return int(val.numel()) * int(val.element_size())
    if isinstance(val, (tuple, list)):
        return sum(_tensor_nbytes(v) for v in val)
    return 0


def _node_val(node: torch.fx.Node) -> Any:
    return node.meta.get("val")


def _arg_tensor(arg: Any) -> torch.Tensor | None:
    if isinstance(arg, torch.fx.Node):
        v = _node_val(arg)
        if isinstance(v, torch.Tensor):
            return v
    elif isinstance(arg, torch.Tensor):
        return arg
    return None


def _is_zero_copy_op(target_str: str) -> bool:
    for s in _ZERO_COPY_OP_SUBSTRINGS:
        if s in target_str:
            return True
    return False


def _bucket_from_module_stack(node: torch.fx.Node, phase: str) -> str:
    """Map an FX node to a human-readable stage bucket via `nn_module_stack` or `fwd_nn_module_stack`."""
    stack = node.meta.get("nn_module_stack") or node.meta.get("fwd_nn_module_stack")
    if isinstance(stack, dict) and stack:
        paths = [str(v[0]) for v in stack.values() if isinstance(v, (tuple, list)) and len(v) >= 1]
        joined = " | ".join(paths)
        if "teacher_whitener" in joined:
            return "Whitener"
        if "input_aug" in joined or "spec_aug" in joined or "tail_input_aug" in joined or "tail_spec_aug" in joined:
            return "Aug_Dequant"
        if ".stem" in joined:
            return "ConvStem"
        if ".early_layers" in joined:
            return "EarlyConvNeXt"
        if ".layers." in joined and ".attn" in joined:
            return "DiffV2_Attn"
        if ".layers." in joined and ".ff" in joined:
            return "DiffV2_MLP"
        if ".layers." in joined:
            return "DiffV2_Norm_Res"
        if "layer_weights" in joined or "head_norms" in joined or "cross_attn" in joined or "pool" in joined:
            return "LayerWeight_Readout"
        if "criterion" in joined:
            return "Loss_Crit"
        if any(
            k in joined
            for k in (
                "stream_projs",
                "stem_gate_head",
                "mulan_head",
                "clap2_head",
                "mert_head",
                "dynamics_head",
                "trajectory_head",
                "acoustic_mrl_head",
                "teacher_proj",
                "mert_ep_alf_proj",
                "mert_teacher_groups_proj",
                "clap2_mid_proj",
            )
        ):
            return "Heads_TeacherProj"
        if ".model" in joined:
            return "TokenDrop_RoPE_Misc"
    if phase == "fw":
        return "Aug_Dequant"
    return "Backward_Misc"


@dataclass
class OpRecord:
    phase: str  # "fw" or "bw"
    bucket: str
    op_name: str
    kind: str  # "gemm", "conv", "sdpa", "data_move", "elementwise", "zero_copy"
    honest_flops: float
    mxu128_flops: float
    hbm_read_bytes: int
    hbm_write_bytes: int
    shape_desc: str
    # Extra flags for calibration of non-128-aligned SDPA on TPU
    sdpa_unaligned: bool = False
    is_depthwise_conv: bool = False


def _analyze_fx_node(node: torch.fx.Node, phase: str) -> OpRecord | None:
    if node.op != "call_function":
        return None
    target_str = str(node.target)
    bucket = _bucket_from_module_stack(node, phase)
    out_val = _node_val(node)
    out_bytes = _effective_bf16_nbytes(out_val)

    # Collect unique input node bytes (in target bf16 activation precision)
    in_bytes = 0
    seen_in: set[int] = set()
    for a in node.all_input_nodes:
        if id(a) not in seen_in:
            seen_in.add(id(a))
            in_bytes += _effective_bf16_nbytes(_node_val(a))

    if _is_zero_copy_op(target_str):
        return OpRecord(
            phase=phase,
            bucket=bucket,
            op_name=target_str,
            kind="zero_copy",
            honest_flops=0.0,
            mxu128_flops=0.0,
            hbm_read_bytes=0,
            hbm_write_bytes=0,
            shape_desc="",
        )

    # 1) Dense GEMM: mm / addmm / bmm
    if "aten.mm." in target_str or "aten.addmm." in target_str:
        if "aten.addmm." in target_str:
            a_t = _arg_tensor(node.args[1]) if len(node.args) > 1 else None
            b_t = _arg_tensor(node.args[2]) if len(node.args) > 2 else None
        else:
            a_t = _arg_tensor(node.args[0]) if len(node.args) > 0 else None
            b_t = _arg_tensor(node.args[1]) if len(node.args) > 1 else None
        if a_t is not None and b_t is not None and a_t.ndim == 2 and b_t.ndim == 2:
            m, k = int(a_t.shape[0]), int(a_t.shape[1])
            n = int(b_t.shape[1])
            honest = 2.0 * m * k * n
            # Tiny-dimension contractions (e.g. (5, 14) @ (14, B*T*D) fused layer weighting) lower to
            # VPU fused linear combinations on TPU rather than 128x128 padded MXU systolic tiles.
            if min(m, k, n) <= 16 and sorted((m, k, n))[1] <= 32:
                padded = honest
            else:
                padded = 2.0 * _pad_multiple(m, 128) * _pad_multiple(k, 128) * _pad_multiple(n, 128)
            return OpRecord(
                phase=phase,
                bucket=bucket,
                op_name=target_str,
                kind="gemm",
                honest_flops=honest,
                mxu128_flops=padded,
                hbm_read_bytes=in_bytes,
                hbm_write_bytes=out_bytes,
                shape_desc=f"mm({m},{k})x({k},{n})",
            )

    if "aten.bmm." in target_str:
        a_t = _arg_tensor(node.args[0]) if len(node.args) > 0 else None
        b_t = _arg_tensor(node.args[1]) if len(node.args) > 1 else None
        if a_t is not None and b_t is not None and a_t.ndim == 3 and b_t.ndim == 3:
            g, m, k = int(a_t.shape[0]), int(a_t.shape[1]), int(a_t.shape[2])
            n = int(b_t.shape[2])
            honest = 2.0 * g * m * k * n
            padded = 2.0 * g * _pad_multiple(m, 128) * _pad_multiple(k, 128) * _pad_multiple(n, 128)
            return OpRecord(
                phase=phase,
                bucket=bucket,
                op_name=target_str,
                kind="gemm",
                honest_flops=honest,
                mxu128_flops=padded,
                hbm_read_bytes=in_bytes,
                hbm_write_bytes=out_bytes,
                shape_desc=f"bmm({g},{m},{k})x({k},{n})",
            )

    # 2) Convolutions (forward & backward)
    if "aten.convolution_backward." in target_str:
        # args: (grad_output, input, weight, bias_sizes, stride, padding, dilation, transposed, output_padding, groups, output_mask)
        go_t = _arg_tensor(node.args[0]) if len(node.args) > 0 else None
        x_t = _arg_tensor(node.args[1]) if len(node.args) > 1 else None
        w_t = _arg_tensor(node.args[2]) if len(node.args) > 2 else None
        groups = int(node.args[9]) if len(node.args) > 9 and isinstance(node.args[9], int) else 1
        out_mask = node.args[10] if len(node.args) > 10 and isinstance(node.args[10], (list, tuple)) else (True, True, False)
        n_grads = int(bool(out_mask[0])) + int(bool(out_mask[1]))
        if go_t is not None and x_t is not None and w_t is not None:
            b = int(go_t.shape[0])
            c_out = int(go_t.shape[1])
            c_in = int(x_t.shape[1])
            spatial_out = int(math.prod(go_t.shape[2:]))
            k_elems = int(math.prod(w_t.shape[2:]))
            c_in_per_g = max(1, c_in // max(1, groups))
            is_dw = (groups == c_in and c_in > 1)
            fwd_flops = 2.0 * b * spatial_out * c_out * c_in_per_g * k_elems
            honest = float(n_grads) * fwd_flops
            if is_dw:
                # Depthwise conv executes elementwise/VPU on TPU (1-lane MXU equivalent if lowered to MXU)
                padded = float(n_grads) * 2.0 * _pad_multiple(b * spatial_out, 128) * _pad_multiple(c_out, 128) * 128 * k_elems
            else:
                padded = float(n_grads) * 2.0 * _pad_multiple(b * spatial_out, 128) * _pad_multiple(c_in_per_g * k_elems, 128) * _pad_multiple(c_out, 128)
            return OpRecord(
                phase=phase,
                bucket=bucket,
                op_name=target_str,
                kind="conv",
                honest_flops=honest,
                mxu128_flops=padded,
                hbm_read_bytes=in_bytes,
                hbm_write_bytes=out_bytes,
                shape_desc=f"conv_bwd(B={b},Ci={c_in},Co={c_out},S={spatial_out},K={k_elems},g={groups})",
                is_depthwise_conv=is_dw,
            )

    if "aten.convolution." in target_str:
        # args: (input, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
        x_t = _arg_tensor(node.args[0]) if len(node.args) > 0 else None
        w_t = _arg_tensor(node.args[1]) if len(node.args) > 1 else None
        groups = int(node.args[8]) if len(node.args) > 8 and isinstance(node.args[8], int) else 1
        if x_t is not None and w_t is not None and isinstance(out_val, torch.Tensor):
            b = int(out_val.shape[0])
            c_out = int(out_val.shape[1])
            c_in = int(x_t.shape[1])
            spatial_out = int(math.prod(out_val.shape[2:]))
            k_elems = int(math.prod(w_t.shape[2:]))
            c_in_per_g = max(1, c_in // max(1, groups))
            is_dw = (groups == c_in and c_in > 1)
            honest = 2.0 * b * spatial_out * c_out * c_in_per_g * k_elems
            if is_dw:
                padded = 2.0 * _pad_multiple(b * spatial_out, 128) * _pad_multiple(c_out, 128) * 128 * k_elems
            else:
                padded = 2.0 * _pad_multiple(b * spatial_out, 128) * _pad_multiple(c_in_per_g * k_elems, 128) * _pad_multiple(c_out, 128)
            return OpRecord(
                phase=phase,
                bucket=bucket,
                op_name=target_str,
                kind="conv",
                honest_flops=honest,
                mxu128_flops=padded,
                hbm_read_bytes=in_bytes,
                hbm_write_bytes=out_bytes,
                shape_desc=f"conv(B={b},Ci={c_in},Co={c_out},S={spatial_out},K={k_elems},g={groups})",
                is_depthwise_conv=is_dw,
            )

    # 3) Scaled Dot-Product Attention (forward & backward)
    if "scaled_dot_product" in target_str:
        is_bwd = "backward" in target_str
        # For fwd: args[0]=q, args[1]=k, args[2]=v. For bwd: args[0]=grad_out, args[1]=q, args[2]=k, args[3]=v
        if is_bwd:
            q_t = _arg_tensor(node.args[1]) if len(node.args) > 1 else None
            k_t = _arg_tensor(node.args[2]) if len(node.args) > 2 else None
        else:
            q_t = _arg_tensor(node.args[0]) if len(node.args) > 0 else None
            k_t = _arg_tensor(node.args[1]) if len(node.args) > 1 else None
        if q_t is not None and k_t is not None and q_t.ndim == 4 and k_t.ndim == 4:
            b, h, tq, dh = (int(x) for x in q_t.shape)
            tk = int(k_t.shape[2])
            # Fwd: Q@K^T (2*B*H*Tq*Tk*Dh) + P@V (2*B*H*Tq*Tk*Dh) = 4*B*H*Tq*Tk*Dh
            # Flash bwd: 1 recompute (Q@K^T) + dV (P^T@dO) + dP (dO@V^T) + dQ (dS@K) + dK (dS^T@Q) = 10*B*H*Tq*Tk*Dh
            mult = 10.0 if is_bwd else 4.0
            honest = mult * b * h * tq * tk * dh
            # MXU-128 padding on QK^T and PV tiles
            pad_tile = _pad_multiple(tq, 128) * _pad_multiple(tk, 128) * _pad_multiple(dh, 128)
            padded = mult * b * h * pad_tile
            # Live TPU Pallas/FlashAttention alignment cliff is sequence block size 128 (`Tq % 128 != 0 or Tk % 128 != 0`);
            # `dh=64` already pays its 2x tile factor via `pad_multiple(dh, 128)` above.
            unaligned = (tq % 128 != 0) or (tk % 128 != 0)
            return OpRecord(
                phase=phase,
                bucket=bucket,
                op_name=target_str,
                kind="sdpa",
                honest_flops=honest,
                mxu128_flops=padded,
                hbm_read_bytes=in_bytes,
                hbm_write_bytes=out_bytes,
                shape_desc=f"sdpa{'_bwd' if is_bwd else ''}(B={b},H={h},Tq={tq},Tk={tk},Dh={dh})",
                sdpa_unaligned=unaligned,
            )

    # 4) Non-fusible data movement / sorting / scatter-gather (note: cat is compiler-fusible in XLA/Inductor)
    if any(k in target_str for k in ("aten.topk", "aten.sort", "aten.gather", "aten.index", "aten.scatter")):
        return OpRecord(
            phase=phase,
            bucket=bucket,
            op_name=target_str,
            kind="data_move",
            honest_flops=0.0,
            mxu128_flops=0.0,
            hbm_read_bytes=in_bytes,
            hbm_write_bytes=out_bytes,
            shape_desc=target_str,
        )

    # 5) Elementwise / reduction / norm / cast / clone
    return OpRecord(
        phase=phase,
        bucket=bucket,
        op_name=target_str,
        kind="elementwise",
        honest_flops=0.0,
        mxu128_flops=0.0,
        hbm_read_bytes=in_bytes,
        hbm_write_bytes=out_bytes,
        shape_desc="",
    )


# ---------------------------------------------------------------------------
# Compiler Fused-Region HBM Traffic Estimator
# ---------------------------------------------------------------------------

def _estimate_fused_hbm_by_bucket(
    gm: torch.fx.GraphModule,
    phase: str,
) -> tuple[dict[str, int], int]:
    """Partition an FX graph into XLA/Inductor-style fused regions and compute boundary HBM bytes.

    Consecutive `elementwise` ops between compute/barrier ops (`gemm`, `conv`, `sdpa`, `data_move`)
    fuse into SRAM/VMEM/register epilogues/prologues so intra-region intermediates never hit HBM.
    Returns `(bucket_to_fused_hbm_bytes, num_fused_regions)`.
    """
    nodes = list(gm.graph.nodes)
    # Identify outputs that MUST be materialized to HBM (graph outputs / saved activations)
    out_node = next((n for n in nodes if n.op == "output"), None)
    graph_outputs: set[torch.fx.Node] = set()
    if out_node is not None:
        def _collect(x: Any) -> None:
            if isinstance(x, torch.fx.Node):
                graph_outputs.add(x)
            elif isinstance(x, (tuple, list)):
                for i in x:
                    _collect(i)
        _collect(out_node.args)

    # Classify every node
    node_kind: dict[torch.fx.Node, str] = {}
    node_bucket: dict[torch.fx.Node, str] = {}
    for n in nodes:
        if n.op == "call_function":
            rec = _analyze_fx_node(n, phase)
            node_kind[n] = rec.kind if rec is not None else "elementwise"
            node_bucket[n] = rec.bucket if rec is not None else _bucket_from_module_stack(n, phase)
        else:
            node_kind[n] = "io"
            node_bucket[n] = "IO"

    # Build regions:
    # - Each barrier op (`gemm`, `conv`, `sdpa`, `data_move`) is its own compute region, which
    #   absorbs simple prologue/epilogue casts/biases (so raw elementwise intermediates produced
    #   by a barrier op and consumed solely by an adjacent elementwise chain don't double-trip HBM).
    # - Maximal connected chains of `elementwise` ops form fused pointwise/reduction regions
    #   (split when crossing a barrier op or when a multi-consumer tensor fans out across barriers).
    bucket_bytes: dict[str, int] = {}

    # Track which nodes are materialized in HBM:
    # - All placeholders (inputs/params/saved tensors) live in HBM
    # - All graph_outputs MUST be written to HBM
    # - All barrier ops (`gemm`, `conv`, `sdpa`, `data_move`) read their materialized inputs and
    #   write their output unless fused directly into an epilogue (conservative: count barrier I/O,
    #   and for elementwise ops ONLY charge HBM when crossing a non-elementwise boundary or graph output!).
    # Also trace through zero_copy ops to find the real producer.
    def _real_producer(n: torch.fx.Node) -> torch.fx.Node:
        cur = n
        seen = 0
        while cur.op == "call_function" and node_kind.get(cur) == "zero_copy" and cur.all_input_nodes and seen < 16:
            cur = cur.all_input_nodes[0]
            seen += 1
        return cur

    # Count consumers per real producer
    consumers: dict[torch.fx.Node, list[torch.fx.Node]] = {}
    for n in nodes:
        if n.op != "call_function" or node_kind.get(n) == "zero_copy":
            continue
        for inp in n.all_input_nodes:
            p = _real_producer(inp)
            consumers.setdefault(p, []).append(n)

    # Exact compiler fused-region partitioner (XLA / TorchInductor model):
    # - Every barrier op (`gemm`, `conv`, `sdpa`, `data_move`) forms its own 1-node compute region.
    # - Maximal groups of `elementwise` ops within the same `(phase, bucket)` between barriers form
    #   ONE fused region `R`.
    # - Each region `R` pays HBM ONCE per unique external producer node feeding `R` (read) and ONCE
    #   per unique node in `R` whose output escapes `R` (consumed outside `R` or in `graph_outputs`).
    # - Furthermore, XLA/Inductor fuses trivial bf16 weight casts (`_to_copy` of a placeholder feeding a
    #   single GEMM/conv) into the compute region load, avoiding redundant cast HBM traffic.
    regions: list[tuple[str, list[torch.fx.Node]]] = []
    node_to_region: dict[torch.fx.Node, int] = {}
    open_elem_region: dict[str, int] = {}  # bucket -> current open elementwise region index

    for n in nodes:
        if n.op != "call_function":
            continue
        kind = node_kind[n]
        if kind == "zero_copy":
            continue
        bkt = node_bucket[n]
        if kind in _BARRIER_COMPUTE_KINDS:
            # Close any open elementwise region in this bucket (barrier splits chain)
            open_elem_region.pop(bkt, None)
            ridx = len(regions)
            regions.append((bkt, [n]))
            node_to_region[n] = ridx
        else:
            ridx = open_elem_region.get(bkt)
            if ridx is None:
                ridx = len(regions)
                regions.append((bkt, [n]))
                open_elem_region[bkt] = ridx
            else:
                regions[ridx][1].append(n)
            node_to_region[n] = ridx

    # Compute exact region boundary HBM reads & writes (zero double counting)
    # Exclude CPU-autocast fp32 `_to_copy` saved-output duplicates (native TPU/CUDA RMSNorm saves bf16 input once)
    # and model standard XLA/Inductor single-consumer GEMM epilogue/prologue fusion in VMEM/SRAM.
    real_graph_outputs = {
        _real_producer(n)
        for n in graph_outputs
        if "aten._to_copy." not in str(_real_producer(n).target)
    }
    for ridx, (bkt, rnodes) in enumerate(regions):
        rset = set(rnodes)
        is_elem_region = len(rnodes) > 0 and node_kind.get(rnodes[0]) not in _BARRIER_COMPUTE_KINDS
        ext_reads: dict[int, int] = {}
        for n in rnodes:
            t_str = str(n.target)
            is_cast = "aten._to_copy." in t_str
            for inp in n.all_input_nodes:
                p = _real_producer(inp)
                if p in rset:
                    continue
                if is_cast and p.op == "placeholder":
                    cons = consumers.get(n, [])
                    if len(cons) == 1 and node_kind.get(cons[0]) in ("gemm", "conv"):
                        continue
                # If an elementwise region directly consumes a single-consumer barrier output in the
                # same bucket (e.g. w12 -> silu*up epilogue), XLA/Inductor fuses it in VMEM/registers.
                if (
                    is_elem_region
                    and node_kind.get(p) in ("gemm", "conv")
                    and node_bucket.get(p) == bkt
                    and len(consumers.get(p, [])) <= 2
                ):
                    continue
                ext_reads[id(p)] = _effective_bf16_nbytes(_node_val(p))

        esc_writes: dict[int, int] = {}
        for n in rnodes:
            cons = consumers.get(n, [])
            escapes = (n in real_graph_outputs) or any(node_to_region.get(c, -1) != ridx for c in cons)
            if escapes:
                if "aten._to_copy." in str(n.target):
                    continue
                # If this barrier op feeds only a single same-bucket elementwise epilogue and is not saved
                if (
                    not is_elem_region
                    and node_kind.get(n) in ("gemm", "conv")
                    and (n not in real_graph_outputs)
                    and len(cons) == 1
                    and node_kind.get(cons[0]) == "elementwise"
                    and node_bucket.get(cons[0]) == bkt
                ):
                    continue
                esc_writes[id(n)] = _effective_bf16_nbytes(_node_val(n))

        bucket_bytes[bkt] = bucket_bytes.get(bkt, 0) + sum(ext_reads.values()) + sum(esc_writes.values())

    return bucket_bytes, len(regions)


# ---------------------------------------------------------------------------
# Stage-1 Graph Capture & Analysis
# ---------------------------------------------------------------------------

@dataclass
class TracedStepStats:
    config_label: str
    batch_size: int
    grad_accum: int
    drop_ratio: float
    mxu_align_tokens: int
    grad_checkpoint: bool
    grad_checkpoint_every: int
    t_upper: int
    canonical_model_flops: float
    canonical_recompute_flops: float
    canonical_hw_flops: float
    traced_honest_flops_fw: float
    traced_honest_flops_bw: float
    traced_mxu128_flops_fw: float
    traced_mxu128_flops_bw: float
    unfused_hbm_bytes_fw: int
    unfused_hbm_bytes_bw: int
    fused_hbm_bytes_fw: int
    fused_hbm_bytes_bw: int
    fw_op_count: int
    bw_op_count: int
    fw_fused_regions: int
    bw_fused_regions: int
    saved_activation_bytes: int
    peak_transient_bytes: int
    # Parameter counts for optimizer & EMA modeling
    total_model_params: int
    active_s1_params: int
    cf_branch_params: int
    total_param_tensors: int
    active_s1_param_tensors: int
    # Per-bucket raw stats: bucket -> dict
    buckets: dict[str, dict[str, Any]]
    # Top individual op shapes by MXU-128 waste / FLOPs
    top_ops: list[dict[str, Any]]
    # Exact flags used
    include_whitener: bool
    use_u8_dequant: bool
    exclude_cf_from_opt_ema: bool
    compiled_post_bwd: bool
    attn_impl: str
    fused_layer_weighting: bool
    arch_version: str = "v2.2-w3-base"
    stem_type: str = "legacy"
    fw_graph_count: int = 1
    dynamo_graph_breaks: int = 0
    serving_params: int = 0


def _build_synthetic_whitener() -> CompiledTeacherWhitener:
    """Build a realistic fitted `CompiledTeacherWhitener` covering all 4 whitened teacher keys."""
    w = TeacherZCAWhitener(mode="zca", drop_pc1=True)
    rng = np.random.default_rng(42)
    for key, dim in (("mulan", 512), ("clap2", 512), ("mert_whitened", 512), ("omar_mix", 1024)):
        w.stats[key] = {
            "mean": np.zeros(dim, dtype=np.float32),
            "pc1": rng.standard_normal(dim).astype(np.float32),
            "loud_w": np.full(dim, 0.01, dtype=np.float32),
            "loud_b": np.full(dim, 0.01, dtype=np.float32),
            "zca_mat": np.eye(dim, dtype=np.float32),
        }
    return CompiledTeacherWhitener(w)


def trace_stage1_step(
    *,
    config_label: str = "baseline_v22",
    batch_size: int = 96,
    grad_accum: int = 1,
    drop_ratio: float = 0.60,
    mxu_align_tokens: int = 0,
    grad_checkpoint: bool = False,
    grad_checkpoint_every: int = 1,
    grad_checkpoint_early: bool = True,
    include_whitener: bool = True,
    use_u8_dequant: bool = True,
    exclude_cf_from_opt_ema: bool = False,
    compiled_post_bwd: bool = False,
    attn_impl: str = "sdpa",
    fused_layer_weighting: bool = False,
    arch_preset: str | None = None,
    d_model_override: int | None = None,
    head_dim_override: int | None = None,
    n_kv_heads_override: int | None = None,
    ffn_dim_override: int | None = None,
    n_layers_override: int | None = None,
    dropout_override: float | None = None,
    stem_c2d_override: int | None = None,
    stem_type_override: str | None = None,
    stem_ffn_dim_override: int | None = None,
    n_early_layers_override: int | None = None,
) -> TracedStepStats:
    """Trace one exact real Stage-1 microbatch (`fw` + `bw`) via `FakeTensorMode` + `aot_autograd`."""
    torch._dynamo.reset()

    if arch_preset:
        cfg = EncoderV2BaseConfig.from_preset(arch_preset)
    else:
        cfg = EncoderV2BaseConfig.v22_base()
    cfg.drop_ratio = float(drop_ratio)
    cfg.mxu_align_tokens = int(mxu_align_tokens)
    cfg.grad_checkpoint = bool(grad_checkpoint)
    cfg.grad_checkpoint_every = max(1, int(grad_checkpoint_every))
    cfg.grad_checkpoint_early = bool(grad_checkpoint_early)
    if hasattr(cfg, "attn_impl"):
        cfg.attn_impl = str(attn_impl)
    if hasattr(cfg, "fused_layer_weighting"):
        cfg.fused_layer_weighting = bool(fused_layer_weighting)
    if d_model_override is not None:
        cfg.d_model = int(d_model_override)
        cfg.ffn_dim = int(ffn_dim_override) if ffn_dim_override is not None else int(round(cfg.d_model * 8 / 3 / 128) * 128)
        cfg.early_ffn_dim = cfg.ffn_dim
        hd = int(head_dim_override) if head_dim_override is not None else 64
        cfg.n_heads = cfg.d_model // hd
        cfg.n_kv_heads = int(n_kv_heads_override) if n_kv_heads_override is not None else cfg.n_heads
        # Keep readout_heads dividing d_model cleanly
        for rh in (8, 6, 4):
            if cfg.d_model % rh == 0:
                cfg.readout_heads = rh
                break
    else:
        if ffn_dim_override is not None:
            cfg.ffn_dim = int(ffn_dim_override)
            cfg.early_ffn_dim = int(ffn_dim_override)
        if head_dim_override is not None:
            cfg.n_heads = cfg.d_model // int(head_dim_override)
            cfg.n_kv_heads = int(n_kv_heads_override) if n_kv_heads_override is not None else cfg.n_heads
        elif n_kv_heads_override is not None:
            cfg.n_kv_heads = int(n_kv_heads_override)
    if n_layers_override is not None:
        cfg.n_layers = int(n_layers_override)
    if dropout_override is not None:
        cfg.dropout = float(dropout_override)
    if stem_c2d_override is not None:
        cfg.stem_c2d = int(stem_c2d_override)
    if stem_type_override is not None:
        cfg.stem_type = str(stem_type_override)
    if stem_ffn_dim_override is not None:
        cfg.stem_ffn_dim = int(stem_ffn_dim_override)
    if n_early_layers_override is not None:
        cfg.n_early_layers = int(n_early_layers_override)

    model = EncoderV2Base(cfg)
    model.train()
    crit = EncoderV2Stage1Loss()
    aug = Stage1LoudnessEQAugment()
    saug = FeatureSpecAugment()
    cw = _build_synthetic_whitener() if include_whitener else None
    step_mod = Stage1ForwardLossModule(
        model,
        crit,
        input_aug=aug,
        spec_aug=saug,
        teacher_whitener=cw,
        input_dtype=torch.bfloat16,
    )

    # Canonical honest FLOPs (exact same function as bench_encoder_mfu.py!)
    canonical_model_flops = float(
        estimate_encoder_v2_base_step_flops(
            cfg,
            batch_size=int(batch_size),
            active_drop_ratio=float(drop_ratio),
            stage="stage1",
            include_grad_checkpoint_recompute=False,
        )
    )
    canonical_hw_flops = float(
        estimate_encoder_v2_base_step_flops(
            cfg,
            batch_size=int(batch_size),
            active_drop_ratio=float(drop_ratio),
            stage="stage1",
            include_grad_checkpoint_recompute=True,
        )
    )
    canonical_recompute_flops = max(0.0, canonical_hw_flops - canonical_model_flops)

    from eigenrhythm.encoder_v2 import compute_upper_seq_len
    t_upper = int(
        compute_upper_seq_len(
            240,
            float(drop_ratio),
            stratified_segment_drop=bool(cfg.stratified_segment_drop),
            temporal_k=int(cfg.temporal_k),
            mxu_align_tokens=int(cfg.mxu_align_tokens),
        )
    )

    # Parameter accounting
    all_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    crit_params = [p for p in crit.parameters() if p.requires_grad]
    cf_params = [p for n, p in all_named if n.startswith("cf_branch.")]
    s1_model_params = [p for n, p in all_named if not n.startswith("cf_branch.")]
    total_model_params = sum(int(p.numel()) for _, p in all_named) + sum(int(p.numel()) for p in crit_params)
    cf_branch_params = sum(int(p.numel()) for p in cf_params)
    active_s1_params = sum(int(p.numel()) for p in s1_model_params) + sum(int(p.numel()) for p in crit_params)

    captured: dict[str, torch.fx.GraphModule] = {}
    fw_graph_count = 0

    def _fw_compiler(gm: torch.fx.GraphModule, _inputs: Any) -> torch.fx.GraphModule:
        nonlocal fw_graph_count
        fw_graph_count += 1
        captured["fw"] = gm
        return gm

    def _bw_compiler(gm: torch.fx.GraphModule, _inputs: Any) -> torch.fx.GraphModule:
        captured["bw"] = gm
        return gm

    backend = aot_autograd(
        fw_compiler=make_boxed_compiler(_fw_compiler),
        bw_compiler=make_boxed_compiler(_bw_compiler),
    )
    compiled = torch.compile(step_mod, backend=backend, dynamic=False)

    with FakeTensorMode(allow_non_fake_inputs=True):
        B = int(batch_size)
        K, G = 6, 3
        aux = torch.randn(B, 1440, 4, dtype=torch.float32)
        valid_all = torch.ones((B,), dtype=torch.bool)
        targets = {
            "mulan": torch.randn(B, 512),
            "valid_mulan": valid_all,
            "clap2": torch.randn(B, 512),
            "clap2_mid": torch.randn(B, 1024),
            "valid_clap2": valid_all,
            "mert_whitened": torch.randn(B, 512),
            "mert_ep_alf": torch.randn(B, 1024),
            "mert_groups": torch.randn(B, G, 1024),
            "valid_mert": valid_all,
            "omar_mix": torch.randn(B, K, G, 1024),
            "valid_omar_mix": valid_all,
            "omar_stems": torch.randn(B, 4, K, G, 1024),
            "valid_omar_stems": valid_all,
            "stem_active": torch.rand(B, K, 4),
            "dynamics": torch.randn(B, 16),
            "valid_dynamics": valid_all,
            "trajectory": torch.rand(B, 6),
        }
        if use_u8_dequant:
            feats_u8 = torch.randint(0, 255, (B, 240, 1440), dtype=torch.uint8)
            feats_lo_sc = torch.randn(B, 240, 2, dtype=torch.float32)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                loss = compiled(
                    None,
                    aux,
                    targets,
                    feats_u8=feats_u8,
                    feats_lo_sc=feats_lo_sc,
                    apply_input_aug=True,
                    apply_spec_aug=True,
                )
        else:
            feats = torch.randn(B, 240, 1440, dtype=torch.float32)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                loss = compiled(
                    feats,
                    aux,
                    targets,
                    apply_input_aug=True,
                    apply_spec_aug=True,
                )
        loss.backward()

    fw_gm = captured["fw"]
    bw_gm = captured["bw"]

    # Analyze FW & BW nodes
    fw_recs: list[OpRecord] = []
    bw_recs: list[OpRecord] = []
    for n in fw_gm.graph.nodes:
        r = _analyze_fx_node(n, "fw")
        if r is not None:
            fw_recs.append(r)
    for n in bw_gm.graph.nodes:
        r = _analyze_fx_node(n, "bw")
        if r is not None:
            bw_recs.append(r)

    # Fused-region HBM accounting
    fw_fused_bkt, fw_regions = _estimate_fused_hbm_by_bucket(fw_gm, "fw")
    bw_fused_bkt, bw_regions = _estimate_fused_hbm_by_bucket(bw_gm, "bw")

    # Saved activation bytes (non-placeholder outputs of fw_gm passed to bw_gm)
    # Use _effective_bf16_nbytes to undo CPU-autocast fp32 norm/conv decomposition bloat and deduplicate
    # duplicate saved references (CPU AOTAutograd saves both x and x.to(fp32) around decomposed RMSNorm).
    fw_placeholders = {n for n in fw_gm.graph.nodes if n.op == "placeholder"}
    fw_out_node = next(n for n in fw_gm.graph.nodes if n.op == "output")
    saved_act_bytes = 0
    seen_saved: set[int] = set()
    out_args = fw_out_node.args[0] if isinstance(fw_out_node.args[0], (tuple, list)) else fw_out_node.args
    for o in out_args[1:]:
        if isinstance(o, torch.fx.Node) and o not in fw_placeholders and id(o) not in seen_saved:
            # Skip redundant fp32 copy saved purely for CPU-decomposed RMSNorm backward when bf16 input is also saved
            if "aten._to_copy." in str(o.target) and o.all_input_nodes and id(o.all_input_nodes[0]) in seen_saved:
                continue
            seen_saved.add(id(o))
            saved_act_bytes += _effective_bf16_nbytes(_node_val(o))
    # Empirical correction for CPU AOTAutograd saving extra decomposed intermediates (rsqrt/pow/mul) vs native fused RMSNorm/SwiGLU
    # Calibrated against Radeon 8060S (`gc=0`: 2.36 + 0.0724*B GB @ dr=0.60, 2.36 + 0.1529*B GB @ dr=0.00)
    # and live V5E1 (`gc=1, gc_every=2`: B=48 dr=0.00 fits 15.75 GiB, B=64 dr=0.00 OOMs at 16.13 GiB).
    saved_act_bytes = int(saved_act_bytes * 0.62)

    # Peak transient tensor size inside fw/bw (approximate working buffer)
    peak_transient_bytes = 0
    for gm in (fw_gm, bw_gm):
        cur_max = 0
        for n in gm.graph.nodes:
            if n.op == "call_function":
                b = _effective_bf16_nbytes(_node_val(n))
                if b > cur_max:
                    cur_max = b
        peak_transient_bytes = max(peak_transient_bytes, cur_max * 2)

    # Aggregate buckets (separate FW buckets vs BW buckets)
    buckets: dict[str, dict[str, Any]] = {}

    def _ensure_bkt(key: str) -> dict[str, Any]:
        if key not in buckets:
            buckets[key] = {
                "honest_flops": 0.0,
                "mxu128_flops": 0.0,
                "gemm_honest_flops": 0.0,
                "gemm_mxu128_flops": 0.0,
                "conv_honest_flops": 0.0,
                "conv_mxu128_flops": 0.0,
                "dw_conv_honest_flops": 0.0,
                "dw_conv_mxu128_flops": 0.0,
                "sdpa_honest_flops": 0.0,
                "sdpa_mxu128_flops": 0.0,
                "sdpa_unaligned_flops": 0.0,
                "unfused_hbm_bytes": 0,
                "fused_hbm_bytes": 0,
                "op_count": 0,
                "sdpa_op_count": 0,
            }
        return buckets[key]

    op_shape_agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    for phase, recs in (("fw", fw_recs), ("bw", bw_recs)):
        for r in recs:
            bkey = f"{phase}:{r.bucket}"
            d = _ensure_bkt(bkey)
            d["honest_flops"] += r.honest_flops
            d["mxu128_flops"] += r.mxu128_flops
            if r.kind == "gemm":
                d["gemm_honest_flops"] += r.honest_flops
                d["gemm_mxu128_flops"] += r.mxu128_flops
            elif r.kind == "conv":
                if r.is_depthwise_conv:
                    d["dw_conv_honest_flops"] += r.honest_flops
                    d["dw_conv_mxu128_flops"] += r.mxu128_flops
                else:
                    d["conv_honest_flops"] += r.honest_flops
                    d["conv_mxu128_flops"] += r.mxu128_flops
            elif r.kind == "sdpa":
                d["sdpa_honest_flops"] += r.honest_flops
                d["sdpa_mxu128_flops"] += r.mxu128_flops
                d["sdpa_op_count"] += 1
                if r.sdpa_unaligned:
                    d["sdpa_unaligned_flops"] += r.mxu128_flops
            d["unfused_hbm_bytes"] += r.hbm_read_bytes + r.hbm_write_bytes
            if r.kind != "zero_copy":
                d["op_count"] += 1
            if r.shape_desc and r.kind in ("gemm", "conv", "sdpa"):
                skey = (bkey, r.kind, r.shape_desc)
                sd = op_shape_agg.setdefault(
                    skey,
                    {
                        "bucket": bkey,
                        "kind": r.kind,
                        "shape": r.shape_desc,
                        "count": 0,
                        "honest_flops": 0.0,
                        "mxu128_flops": 0.0,
                        "hbm_bytes": 0,
                        "is_dw": r.is_depthwise_conv,
                    },
                )
                sd["count"] += 1
                sd["honest_flops"] += r.honest_flops
                sd["mxu128_flops"] += r.mxu128_flops
                sd["hbm_bytes"] += r.hbm_read_bytes + r.hbm_write_bytes

    for bkt, bval in fw_fused_bkt.items():
        _ensure_bkt(f"fw:{bkt}")["fused_hbm_bytes"] += bval
    for bkt, bval in bw_fused_bkt.items():
        _ensure_bkt(f"bw:{bkt}")["fused_hbm_bytes"] += bval

    top_ops = sorted(op_shape_agg.values(), key=lambda x: -x["mxu128_flops"])[:20]

    return TracedStepStats(
        config_label=config_label,
        batch_size=int(batch_size),
        grad_accum=int(grad_accum),
        drop_ratio=float(drop_ratio),
        mxu_align_tokens=int(mxu_align_tokens),
        grad_checkpoint=bool(grad_checkpoint),
        grad_checkpoint_every=int(grad_checkpoint_every),
        t_upper=t_upper,
        canonical_model_flops=canonical_model_flops,
        canonical_recompute_flops=canonical_recompute_flops,
        canonical_hw_flops=canonical_hw_flops,
        traced_honest_flops_fw=sum(r.honest_flops for r in fw_recs),
        traced_honest_flops_bw=sum(r.honest_flops for r in bw_recs),
        traced_mxu128_flops_fw=sum(r.mxu128_flops for r in fw_recs),
        traced_mxu128_flops_bw=sum(r.mxu128_flops for r in bw_recs),
        unfused_hbm_bytes_fw=sum(r.hbm_read_bytes + r.hbm_write_bytes for r in fw_recs),
        unfused_hbm_bytes_bw=sum(r.hbm_read_bytes + r.hbm_write_bytes for r in bw_recs),
        fused_hbm_bytes_fw=sum(fw_fused_bkt.values()),
        fused_hbm_bytes_bw=sum(bw_fused_bkt.values()),
        fw_op_count=sum(1 for r in fw_recs if r.kind != "zero_copy"),
        bw_op_count=sum(1 for r in bw_recs if r.kind != "zero_copy"),
        fw_fused_regions=fw_regions,
        bw_fused_regions=bw_regions,
        saved_activation_bytes=saved_act_bytes,
        peak_transient_bytes=peak_transient_bytes,
        total_model_params=total_model_params,
        active_s1_params=active_s1_params,
        cf_branch_params=cf_branch_params,
        total_param_tensors=len(all_named) + len(crit_params),
        active_s1_param_tensors=len(s1_model_params) + len(crit_params),
        buckets=buckets,
        top_ops=top_ops,
        include_whitener=include_whitener,
        use_u8_dequant=use_u8_dequant,
        exclude_cf_from_opt_ema=exclude_cf_from_opt_ema,
        compiled_post_bwd=compiled_post_bwd,
        attn_impl=attn_impl,
        fused_layer_weighting=fused_layer_weighting,
        arch_version=str(cfg.arch_version),
        stem_type=str(cfg.stem_type),
        fw_graph_count=int(fw_graph_count),
        dynamo_graph_breaks=max(0, int(fw_graph_count) - 1),
        serving_params=int(model.count_parameters()["serving"]),
    )


# ---------------------------------------------------------------------------
# Calibrated Roofline Predictor (Eager & Compiled, TPU & CUDA)
# ---------------------------------------------------------------------------

@dataclass
class CalibrationParams:
    """Interpretable physical constants calibrated against live Colab V5E1 measurements."""

    # Eager TPU SDPA kernel efficiency (captures live DiffV2_Attn 179.4ms @ T=96 vs 110.3ms @ T=128 vs 1488ms @ T=240)
    tpu_sdpa_eager_eff_aligned: float = 0.028
    tpu_sdpa_eager_eff_unaligned: float = 0.019
    # Compiled TPU SDPA efficiency (Pallas/XLA lowered SDPA; unaligned T=96 calibrated vs live 318.3ms compiled V5E1)
    tpu_sdpa_compiled_eff_aligned: float = 0.45
    tpu_sdpa_compiled_eff_unaligned: float = 0.12
    # TPU conv & depthwise-conv compute efficiency relative to dense MXU peak
    tpu_conv_compiled_eff: float = 0.42
    tpu_dw_conv_compiled_eff: float = 0.12
    # Extra XLA/AOTAutograd compiled overhead per grad-checkpointed step (barrier + remat scheduling)
    tpu_gc_compiled_overhead_factor: float = 1.45
    # Eager per-op dispatch latency on TPU (us per traced ATen op; captures 64-80ms eager Loss_Heads over ~1037 ops)
    tpu_eager_dispatch_us: float = 17.5
    # Post-backward eager dispatch ms (514 tensors x clip + AdamW + EMA)
    tpu_post_bwd_eager_dispatch_ms: float = 11.0
    cuda_post_bwd_eager_dispatch_ms: float = 3.0


@dataclass
class RooflinePrediction:
    hw_name: str
    mode: str  # "eager" or "compiled"
    config_label: str
    batch_size: int
    grad_accum: int
    t_upper: int
    grad_checkpoint: bool
    grad_checkpoint_every: int
    step_ms: float  # per optimizer step (grad_accum * microbatch + post_bwd)
    microbatch_ms: float
    post_bwd_ms: float
    model_tflops_per_s: float
    hw_tflops_per_s: float
    model_mfu_pct: float
    hw_mfu_pct: float
    pct_empirical_gemm_peak: float
    samples_per_s: float
    est_peak_hbm_gib: float
    fits_hbm: bool
    mxu_packing_eff_pct: float
    bucket_ms: dict[str, float]
    oracle_fx_mfu_pct: float = 0.0
    oracle_xla_mfu_pct: float = 0.0
    arithmetic_intensity: float = 0.0
    dynamo_graph_breaks: int = 0


def predict_roofline(
    stats: TracedStepStats,
    hw: HardwareSpec,
    *,
    compiled: bool = True,
    cal: CalibrationParams | None = None,
    include_ema: bool = True,
    host_sync_ms: float = 0.0,
) -> RooflinePrediction:
    """Predict wall-clock step time, honest model MFU%, and HBM usage from traced FX stats."""
    cal = cal or CalibrationParams()
    peak_flops = hw.peak_bf16_tflops * 1e12
    hbm_bw = hw.hbm_bw_gbs * 1e9

    gemm_eff = hw.gemm_eff_compiled if compiled else hw.gemm_eff_eager
    hbm_eff = hw.hbm_eff_compiled if compiled else hw.hbm_eff_eager

    bucket_ms: dict[str, float] = {}
    total_micro_ms = 0.0

    for bkey, d in stats.buckets.items():
        # Choose flops denominator: TPU pays MXU-128 tile padding; CUDA Tensor Cores use 16x16 (~honest)
        if hw.is_tpu:
            gemm_f = float(d["gemm_mxu128_flops"])
            conv_f = float(d["conv_mxu128_flops"])
            dw_f = float(d["dw_conv_mxu128_flops"])
            sdpa_f = float(d["sdpa_mxu128_flops"])
            sdpa_unaligned_f = float(d["sdpa_unaligned_flops"])
        else:
            gemm_f = float(d["gemm_honest_flops"])
            conv_f = float(d["conv_honest_flops"])
            dw_f = float(d["dw_conv_honest_flops"])
            sdpa_f = float(d["sdpa_honest_flops"])
            sdpa_unaligned_f = 0.0

        # Compute time (ms)
        t_gemm_ms = (gemm_f / max(1.0, peak_flops * gemm_eff)) * 1e3
        conv_eff = (cal.tpu_conv_compiled_eff if compiled else 0.30) if hw.is_tpu else (0.65 if compiled else 0.50)
        dw_eff = (cal.tpu_dw_conv_compiled_eff if compiled else 0.06) if hw.is_tpu else (0.18 if compiled else 0.12)
        t_conv_ms = (conv_f / max(1.0, peak_flops * conv_eff)) * 1e3
        # Depthwise conv is fundamentally VPU/memory-bound (cap by compute/VPU floor)
        t_dw_ms = (dw_f / max(1.0, peak_flops * dw_eff)) * 1e3 if hw.is_tpu else (dw_f / max(1.0, peak_flops * dw_eff)) * 1e3

        if sdpa_f > 0.0:
            if hw.is_tpu:
                sdpa_aligned_f = max(0.0, sdpa_f - sdpa_unaligned_f)
                if compiled:
                    t_sdpa_ms = (
                        sdpa_aligned_f / max(1.0, peak_flops * cal.tpu_sdpa_compiled_eff_aligned)
                        + sdpa_unaligned_f / max(1.0, peak_flops * cal.tpu_sdpa_compiled_eff_unaligned)
                    ) * 1e3
                else:
                    t_sdpa_ms = (
                        sdpa_aligned_f / max(1.0, peak_flops * cal.tpu_sdpa_eager_eff_aligned)
                        + sdpa_unaligned_f / max(1.0, peak_flops * cal.tpu_sdpa_eager_eff_unaligned)
                    ) * 1e3
            else:
                sdpa_eff = hw.sdpa_eff_compiled if compiled else 0.40
                t_sdpa_ms = (sdpa_f / max(1.0, peak_flops * sdpa_eff)) * 1e3
        else:
            t_sdpa_ms = 0.0

        t_compute_ms = t_gemm_ms + t_conv_ms + t_dw_ms + t_sdpa_ms

        # HBM bandwidth time (ms)
        hbm_b = float(d["fused_hbm_bytes"] if compiled else d["unfused_hbm_bytes"])
        t_hbm_ms = (hbm_b / max(1.0, hbm_bw * hbm_eff)) * 1e3

        # Dispatch latency (ms)
        if compiled:
            # Amortized across fused regions proportionally to op share
            n_ops = max(1, int(d["op_count"]))
            t_disp_ms = (hw.dispatch_us_per_region_compiled * max(1.0, n_ops / 25.0)) * 1e-3
        else:
            disp_us = cal.tpu_eager_dispatch_us if hw.is_tpu else hw.dispatch_us_per_op_eager
            t_disp_ms = (disp_us * int(d["op_count"])) * 1e-3

        # Smooth roofline blend (compute + HBM overlap partially: max + 0.25*min in compiled, additive dispatch in eager)
        if compiled:
            t_bkt_ms = max(t_compute_ms, t_hbm_ms) + 0.25 * min(t_compute_ms, t_hbm_ms) + t_disp_ms
            if hw.is_tpu and stats.grad_checkpoint:
                # Recompute checkpoint boundaries prevent full cross-layer XLA overlap/remat optimization
                t_bkt_ms *= 1.0 + (cal.tpu_gc_compiled_overhead_factor - 1.0) / max(1.0, float(stats.grad_checkpoint_every))
        else:
            # Eager mode executes sequentially op-by-op; scale CPU-decomposed unfused HBM by 0.55 on TPU/CUDA
            # because native eager F.rms_norm/F.silu/F.dropout do not materialize 8 separate fp32 intermediates.
            t_hbm_eager_ms = t_hbm_ms * 0.45
            t_bkt_ms = max(t_compute_ms, t_hbm_eager_ms) + 0.30 * min(t_compute_ms, t_hbm_eager_ms) + t_disp_ms

        bucket_ms[bkey] = round(t_bkt_ms, 3)
        total_micro_ms += t_bkt_ms

    # Post-backward step: clip_grad_norm_ + AdamW + EMA
    n_opt_params = stats.active_s1_params if stats.exclude_cf_from_opt_ema else stats.total_model_params
    n_ema_params = (stats.active_s1_params - 8) if stats.exclude_cf_from_opt_ema else (stats.total_model_params - 8)
    bytes_per_fp32 = 4

    if compiled and stats.compiled_post_bwd:
        # 1 fused pass over active params:
        # Pass 1 (norm reduction): read g (4B)
        # Pass 2 (fused clip_scale + AdamW + EMA): read p, g, m, v, shadow (20B if ema else 16B), write p, m, v, shadow (16B if ema else 12B)
        bytes_per_param = (4 + 20 + 16) if include_ema else (4 + 16 + 12)
        post_bwd_bytes = n_opt_params * bytes_per_param
        # Note: EMA excludes 8 criterion scalars (negligible)
        t_post_hbm_ms = (post_bwd_bytes / max(1.0, hbm_bw * hw.hbm_eff_compiled)) * 1e3
        t_post_disp_ms = 0.25  # 1 compiled XLA/Inductor graph launch
        post_bwd_ms = t_post_hbm_ms + t_post_disp_ms
    else:
        # Eager uncompiled post-backward:
        # 1) clip_grad_norm_: read g (4B) + read g & write clipped g (8B) = 12B * n_opt_params
        # 2) AdamW: read p, g, m, v (16B) + write p, m, v (12B) = 28B * n_opt_params
        # 3) EMA: read p, shadow (8B) + write shadow (4B) = 12B * n_ema_params
        clip_bytes = n_opt_params * 3 * bytes_per_fp32
        adam_bytes = n_opt_params * 7 * bytes_per_fp32
        ema_bytes = (n_ema_params * 3 * bytes_per_fp32) if include_ema else 0
        post_bwd_bytes = clip_bytes + adam_bytes + ema_bytes
        post_hbm_eff = hw.hbm_eff_eager if not compiled else (0.55 if hw.is_tpu else 0.72)
        t_post_hbm_ms = (post_bwd_bytes / max(1.0, hbm_bw * post_hbm_eff)) * 1e3
        t_post_disp_ms = cal.tpu_post_bwd_eager_dispatch_ms if hw.is_tpu else cal.cuda_post_bwd_eager_dispatch_ms
        if not include_ema:
            t_post_disp_ms *= 0.65
        post_bwd_ms = t_post_hbm_ms + t_post_disp_ms

    bucket_ms["post_bwd:Clip_AdamW_EMA"] = round(post_bwd_ms, 3)

    ga = max(1, int(stats.grad_accum))
    step_ms = ga * total_micro_ms + post_bwd_ms + float(host_sync_ms)

    # Honest MFU calculation (always uses canonical_model_flops, NEVER inflated!)
    step_model_flops = ga * stats.canonical_model_flops
    step_hw_flops = ga * stats.canonical_hw_flops
    step_s = max(1e-9, step_ms / 1000.0)
    model_tflops_s = (step_model_flops / step_s) / 1e12
    hw_tflops_s = (step_hw_flops / step_s) / 1e12
    model_mfu_pct = 100.0 * model_tflops_s / hw.peak_bf16_tflops
    hw_mfu_pct = 100.0 * hw_tflops_s / hw.peak_bf16_tflops
    pct_emp_gemm = 100.0 * model_tflops_s / (hw.peak_bf16_tflops * hw.gemm_eff_compiled)
    samples_per_s = float(ga * stats.batch_size) / step_s

    # Peak HBM estimate (GiB):
    # Static states: FP32 params (4B) + FP32 m (4B) + FP32 v (4B) + FP32 grads (4B) + FP32 EMA (4B) + BF16 weight cache (2B)
    static_bytes_per_param = 22 if include_ema else 18
    static_state_bytes = (
        stats.total_model_params * 4  # params
        + n_opt_params * 12  # m + v + grads
        + (stats.total_model_params * 4 if include_ema else 0)  # ema shadow
        + stats.total_model_params * 2  # bf16 casts / compiled weight copies
    )
    _ = static_bytes_per_param
    # Allocator & XLA/Inductor runtime overhead (~1.35 GiB base + 12% fragmentation on activations)
    runtime_base_bytes = int(1.35 * (1024**3))
    act_total_bytes = int(1.12 * (stats.saved_activation_bytes + stats.peak_transient_bytes))
    est_peak_hbm_gib = (static_state_bytes + act_total_bytes + runtime_base_bytes) / (1024**3)
    fits_hbm = est_peak_hbm_gib <= (hw.hbm_capacity_gib * 0.96)

    tot_honest = stats.traced_honest_flops_fw + stats.traced_honest_flops_bw
    tot_mxu = max(1.0, stats.traced_mxu128_flops_fw + stats.traced_mxu128_flops_bw)
    mxu_packing_eff_pct = 100.0 * tot_honest / tot_mxu

    # Physical roofline oracle MFU bounds (comparing conservative CPU-FX HBM vs ideal XLA VMEM fusion):
    # - `oracle_fx_mfu_pct`: zero overlap/dispatch penalty on traced FX fused-region HBM + post_bwd
    # - `oracle_xla_mfu_pct`: ideal XLA cross-layer VMEM fusion (0.5x CPU-FX HBM, matching V6E1 574 FLOPs/byte wall)
    tot_fused_hbm = float(stats.fused_hbm_bytes_fw + stats.fused_hbm_bytes_bw)
    arithmetic_intensity = stats.canonical_model_flops / max(1.0, tot_fused_hbm)
    comp_flops_denom = tot_mxu if hw.is_tpu else max(1.0, tot_honest)
    t_comp_oracle_ms = (comp_flops_denom / max(1.0, peak_flops * hw.gemm_eff_compiled)) * 1e3
    t_hbm_fx_oracle_ms = (tot_fused_hbm / max(1.0, hbm_bw * hw.hbm_eff_compiled)) * 1e3
    t_oracle_fx_step_ms = ga * max(t_comp_oracle_ms, t_hbm_fx_oracle_ms) + post_bwd_ms
    t_oracle_xla_step_ms = ga * max(t_comp_oracle_ms, 0.5 * t_hbm_fx_oracle_ms) + post_bwd_ms
    oracle_fx_mfu_pct = 100.0 * ((step_model_flops / max(1e-9, t_oracle_fx_step_ms / 1e3)) / 1e12) / hw.peak_bf16_tflops
    oracle_xla_mfu_pct = 100.0 * ((step_model_flops / max(1e-9, t_oracle_xla_step_ms / 1e3)) / 1e12) / hw.peak_bf16_tflops

    return RooflinePrediction(
        hw_name=hw.name,
        mode="compiled" if compiled else "eager",
        config_label=stats.config_label,
        batch_size=stats.batch_size,
        grad_accum=ga,
        t_upper=stats.t_upper,
        grad_checkpoint=stats.grad_checkpoint,
        grad_checkpoint_every=stats.grad_checkpoint_every,
        step_ms=round(step_ms, 2),
        microbatch_ms=round(total_micro_ms, 2),
        post_bwd_ms=round(post_bwd_ms, 2),
        model_tflops_per_s=round(model_tflops_s, 2),
        hw_tflops_per_s=round(hw_tflops_s, 2),
        model_mfu_pct=round(model_mfu_pct, 2),
        hw_mfu_pct=round(hw_mfu_pct, 2),
        pct_empirical_gemm_peak=round(pct_emp_gemm, 2),
        samples_per_s=round(samples_per_s, 1),
        est_peak_hbm_gib=round(est_peak_hbm_gib, 2),
        fits_hbm=fits_hbm,
        mxu_packing_eff_pct=round(mxu_packing_eff_pct, 1),
        bucket_ms=bucket_ms,
        oracle_fx_mfu_pct=round(oracle_fx_mfu_pct, 2),
        oracle_xla_mfu_pct=round(oracle_xla_mfu_pct, 2),
        arithmetic_intensity=round(arithmetic_intensity, 1),
        dynamo_graph_breaks=int(stats.dynamo_graph_breaks),
    )


def run_v5e1_calibration(cal: CalibrationParams | None = None) -> list[dict[str, Any]]:
    """Trace all 4 live V5E1 anchor configs and compare simulated vs measured wall-clock ms."""
    cal = cal or CalibrationParams()
    v5e = HARDWARE_SPECS["V5E1"]
    results: list[dict[str, Any]] = []
    cache: dict[tuple[Any, ...], TracedStepStats] = {}

    for a in LIVE_V5E1_ANCHORS:
        key = (a.batch_size, a.drop_ratio, a.mxu_align_tokens, a.grad_checkpoint, a.grad_checkpoint_every)
        if key not in cache:
            cache[key] = trace_stage1_step(
                config_label=a.label,
                batch_size=a.batch_size,
                drop_ratio=a.drop_ratio,
                mxu_align_tokens=a.mxu_align_tokens,
                grad_checkpoint=a.grad_checkpoint,
                grad_checkpoint_every=a.grad_checkpoint_every,
                include_whitener=False,  # bench_encoder_mfu ran without whitener/EMA
                use_u8_dequant=False,
                exclude_cf_from_opt_ema=False,
                compiled_post_bwd=False,
            )
        st = cache[key]
        pred = predict_roofline(st, v5e, compiled=a.compiled, cal=cal, include_ema=False)
        rel_err_pct = 100.0 * (pred.step_ms - a.measured_step_ms) / max(1e-6, a.measured_step_ms)
        # Note: in bench_encoder_mfu, DiffV2_Attn hook fires (1 + recompute_frac) times
        recompute_frac = (1.0 / a.grad_checkpoint_every) if a.grad_checkpoint else 0.0
        pred_attn_hook = pred.bucket_ms.get("fw:DiffV2_Attn", 0.0) * (1.0 + recompute_frac)
        pred_mlp_hook = pred.bucket_ms.get("fw:DiffV2_MLP", 0.0) * (1.0 + recompute_frac)
        pred_bwd = sum(v for k, v in pred.bucket_ms.items() if k.startswith("bw:"))
        results.append(
            {
                "label": a.label,
                "mode": "compiled" if a.compiled else "eager",
                "t_upper": st.t_upper,
                "measured_ms": a.measured_step_ms,
                "predicted_ms": pred.step_ms,
                "rel_err_pct": round(rel_err_pct, 1),
                "measured_mfu_pct": round(
                    100.0 * (st.canonical_model_flops / (a.measured_step_ms / 1000.0) / 1e12) / v5e.peak_bf16_tflops,
                    2,
                ),
                "predicted_mfu_pct": pred.model_mfu_pct,
                "est_hbm_gib": pred.est_peak_hbm_gib,
                "attn_hook_meas_vs_pred": (
                    f"{a.measured_diffv2_attn_hook_ms:.1f} vs {pred_attn_hook:.1f}"
                    if a.measured_diffv2_attn_hook_ms is not None
                    else "-"
                ),
                "mlp_hook_meas_vs_pred": (
                    f"{a.measured_diffv2_mlp_hook_ms:.1f} vs {pred_mlp_hook:.1f}"
                    if a.measured_diffv2_mlp_hook_ms is not None
                    else "-"
                ),
                "bwd_meas_vs_pred": (
                    f"{a.measured_backward_ms:.1f} vs {pred_bwd:.1f}"
                    if a.measured_backward_ms is not None
                    else "-"
                ),
            }
        )
    return results


def _print_table(title: str, rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> None:
    print(f"\n=== {title} ===")
    widths = [max(len(hdr), max((len(str(r.get(k, ""))) for r in rows), default=0)) for hdr, k in cols]
    hdr_line = " | ".join(hdr.ljust(w) for (hdr, _), w in zip(cols, widths))
    sep_line = "-+-".join("-" * w for w in widths)
    print(hdr_line)
    print(sep_line)
    for r in rows:
        print(" | ".join(str(r.get(k, "")).ljust(w) for (_, k), w in zip(cols, widths)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrated FX-graph TPU/CUDA Roofline Simulator for encoder_v2 Stage-1")
    ap.add_argument("--calibrate", action="store_true", help="Run live V5E1 calibration validation table")
    ap.add_argument("--sweep", action="store_true", help="Run full hardware sweep across V6E1, V5E1, H100, A100")
    ap.add_argument(
        "--arch-preset",
        choices=("v2.1-base", "v2.2-base", "v2.3-w4-wide"),
        default=None,
        help="Optional architecture preset (e.g. 'v2.3-w4-wide')",
    )
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--drop-ratio", type=float, default=0.4667)
    ap.add_argument("--mxu-align-tokens", type=int, default=128)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--grad-checkpoint-every", type=int, default=2)
    ap.add_argument("--attn-impl", type=str, default=None)
    ap.add_argument("--fused-layer-weighting", action="store_true")
    ap.add_argument("--exclude-cf", action="store_true")
    ap.add_argument("--compiled-post-bwd", action="store_true")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()
    eff_attn_impl = args.attn_impl if args.attn_impl is not None else ("diff_fused_math" if args.arch_preset == "v2.3-w4-wide" else "sdpa")
    eff_fused_lw = bool(args.fused_layer_weighting or args.arch_preset == "v2.3-w4-wide")

    t0 = time.perf_counter()
    report: dict[str, Any] = {}

    if args.calibrate or (not args.sweep):
        cal_rows = run_v5e1_calibration()
        report["v5e1_calibration"] = cal_rows
        _print_table(
            "V5E1 Live Telemetry Calibration (Measured vs FX Roofline Simulator)",
            cal_rows,
            [
                ("Anchor", "label"),
                ("Mode", "mode"),
                ("T", "t_upper"),
                ("Meas ms", "measured_ms"),
                ("Pred ms", "predicted_ms"),
                ("Err%", "rel_err_pct"),
                ("Meas MFU%", "measured_mfu_pct"),
                ("Pred MFU%", "predicted_mfu_pct"),
                ("HBM GiB", "est_hbm_gib"),
                ("Attn hook", "attn_hook_meas_vs_pred"),
                ("MLP hook", "mlp_hook_meas_vs_pred"),
                ("Bwd ms", "bwd_meas_vs_pred"),
            ],
        )

    if args.sweep:
        # Compare representative real Stage-1 configs across V6E1, V5E1, H100, A100
        configs = [
            ("v6e1_B128_T128_gc0", 128, 2, 0.4667, 128, False, 1, "V6E1"),
            ("v6e1_B192_T128_gc0", 192, 1, 0.4667, 128, False, 1, "V6E1"),
            ("v6e1_B256_T128_gc2", 256, 1, 0.4667, 128, True, 2, "V6E1"),
            ("v6e1_B128_T240_gc0", 128, 2, 0.0, 0, False, 1, "V6E1"),
            ("v5e1_B96_T128_gc2", 96, 3, 0.4667, 128, True, 2, "V5E1"),
            ("v5e1_B64_T128_gc0", 64, 4, 0.4667, 128, False, 1, "V5E1"),
            ("v5e1_B48_T240_gc2", 48, 6, 0.0, 0, True, 2, "V5E1"),
            ("h100_B384_T128_gc0", 384, 1, 0.4667, 128, False, 1, "H100"),
            ("a100_B256_T128_gc0", 256, 1, 0.4667, 128, False, 1, "A100"),
        ]
        sweep_rows: list[dict[str, Any]] = []
        for label, bs, ga, dr, mxu, gc, gce, hw_name in configs:
            st = trace_stage1_step(
                config_label=label,
                batch_size=bs,
                grad_accum=ga,
                drop_ratio=dr,
                mxu_align_tokens=mxu,
                grad_checkpoint=gc,
                grad_checkpoint_every=gce,
                include_whitener=True,
                use_u8_dequant=True,
                exclude_cf_from_opt_ema=args.exclude_cf,
                compiled_post_bwd=args.compiled_post_bwd,
                attn_impl=eff_attn_impl,
                fused_layer_weighting=eff_fused_lw,
                arch_preset=args.arch_preset,
            )
            pred = predict_roofline(st, HARDWARE_SPECS[hw_name], compiled=True, include_ema=True)
            row = asdict(pred)
            row["top_bkt"] = ", ".join(
                f"{k}={v:.1f}ms"
                for k, v in sorted(pred.bucket_ms.items(), key=lambda kv: -kv[1])[:4]
            )
            sweep_rows.append(row)
        report["hardware_sweep"] = sweep_rows
        _print_table(
            f"Real Stage-1 Compiled Roofline Sweep (preset={args.arch_preset or 'v2.2-base'}, Whitener + u8 Dequant + EMA)",
            sweep_rows,
            [
                ("Config", "config_label"),
                ("HW", "hw_name"),
                ("B*GA", "batch_size"),
                ("T", "t_upper"),
                ("Step ms", "step_ms"),
                ("Post ms", "post_bwd_ms"),
                ("FX MFU%", "model_mfu_pct"),
                ("OrXLA%", "oracle_xla_mfu_pct"),
                ("HW MFU%", "hw_mfu_pct"),
                ("Samp/s", "samples_per_s"),
                ("HBM GiB", "est_peak_hbm_gib"),
                ("Fits", "fits_hbm"),
                ("MXU%", "mxu_packing_eff_pct"),
                ("Brks", "dynamo_graph_breaks"),
            ],
        )
        print("\nTop 4 time buckets per config:")
        for r in sweep_rows:
            print(f"  {r['config_label']:22s} ({r['hw_name']}): {r['top_bkt']}")
    else:
        st = trace_stage1_step(
            config_label=args.arch_preset or "custom",
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            drop_ratio=args.drop_ratio,
            mxu_align_tokens=args.mxu_align_tokens,
            grad_checkpoint=args.grad_checkpoint,
            grad_checkpoint_every=args.grad_checkpoint_every,
            include_whitener=True,
            use_u8_dequant=True,
            exclude_cf_from_opt_ema=args.exclude_cf,
            compiled_post_bwd=args.compiled_post_bwd,
            attn_impl=eff_attn_impl,
            fused_layer_weighting=eff_fused_lw,
            arch_preset=args.arch_preset,
        )
        rows = []
        for hw_name in ("V6E1", "V5E1", "H100", "A100"):
            pred = predict_roofline(st, HARDWARE_SPECS[hw_name], compiled=True, include_ema=True)
            rows.append(asdict(pred))
        report["custom"] = {
            "stats_summary": {
                "arch_version": st.arch_version,
                "stem_type": st.stem_type,
                "serving_params": st.serving_params,
                "total_model_params": st.total_model_params,
                "dynamo_graph_breaks": st.dynamo_graph_breaks,
                "t_upper": st.t_upper,
                "canonical_model_tf": st.canonical_model_flops / 1e12,
                "traced_honest_tf": (st.traced_honest_flops_fw + st.traced_honest_flops_bw) / 1e12,
                "traced_mxu128_tf": (st.traced_mxu128_flops_fw + st.traced_mxu128_flops_bw) / 1e12,
            },
            "predictions": rows,
        }
        _print_table(
            f"Real Stage-1 Compiled Projection (preset={args.arch_preset or 'v2.2-base'}, B={args.batch_size}x{args.grad_accum}, T={st.t_upper}, gc={args.grad_checkpoint})",
            rows,
            [
                ("HW", "hw_name"),
                ("Step ms", "step_ms"),
                ("Micro ms", "microbatch_ms"),
                ("Post ms", "post_bwd_ms"),
                ("FX MFU%", "model_mfu_pct"),
                ("OrXLA%", "oracle_xla_mfu_pct"),
                ("HW MFU%", "hw_mfu_pct"),
                ("Samp/s", "samples_per_s"),
                ("HBM GiB", "est_peak_hbm_gib"),
                ("Fits", "fits_hbm"),
                ("MXU%", "mxu_packing_eff_pct"),
                ("Brks", "dynamo_graph_breaks"),
            ],
        )
        print(
            f"\nCanonical honest 3x FLOPs: {st.canonical_model_flops/1e12:.3f} TF | "
            f"FX traced honest FLOPs: {(st.traced_honest_flops_fw+st.traced_honest_flops_bw)/1e12:.3f} TF | "
            f"FX MXU-128 padded FLOPs: {(st.traced_mxu128_flops_fw+st.traced_mxu128_flops_bw)/1e12:.3f} TF"
        )
        print(
            f"HBM traffic (1 microbatch): unfused={(st.unfused_hbm_bytes_fw+st.unfused_hbm_bytes_bw)/1e9:.2f} GB -> "
            f"fused={(st.fused_hbm_bytes_fw+st.fused_hbm_bytes_bw)/1e9:.2f} GB "
            f"({st.fw_op_count}+{st.bw_op_count} ops -> {st.fw_fused_regions}+{st.bw_fused_regions} regions)"
        )
        v6_pred = predict_roofline(st, HARDWARE_SPECS["V6E1"], compiled=True, include_ema=True)
        print("\nV6E1 Compiled Bucket Breakdown (ms):")
        for k, v in sorted(v6_pred.bucket_ms.items(), key=lambda kv: -kv[1])[:12]:
            b_d = st.buckets.get(k, {})
            h_tf = b_d.get("honest_flops", 0.0) / 1e12
            m_tf = b_d.get("mxu128_flops", 0.0) / 1e12
            fh_gb = b_d.get("fused_hbm_bytes", 0) / 1e9
            print(f"  {k:28s}: {v:7.2f} ms | honest={h_tf:5.2f} TF | mxu128={m_tf:5.2f} TF | fused_hbm={fh_gb:5.2f} GB")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report to {args.json_out}")
    print(f"\nElapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
