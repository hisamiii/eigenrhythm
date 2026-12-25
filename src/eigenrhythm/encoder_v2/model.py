"""Wave 3 `encoder_v2` `base` Production Model (`#550`).

Implements the promoted `hybrid_diffv2_drop45` foundation audio encoder (~115-135M serving params)
with modular `#580` architecture hooks, promoted `#573` multi-teacher readout heads, a strictly
non-forgetting Stage-2 CF adapter branch, and zero-parameter external-STFT ONNX serving parity.

Key components:
  1. **Stateless Frontend**: `StereoMultiResFrontend` (0 learned parameters, exact PocketFFT parity).
  2. **Promoted Trunk (`hybrid_diffv2_drop45`)**:
     - `FreqTimeConv2dStem` (`240 -> d_model`, stride 6 -> 240 tokens / 15s, 480 tokens / 30s)
     - Early local `ConvNeXt1DBlock` layers (full unmasked sequence before token dropping)
     - Upper Pure RoPE `DIFF V2` Transformer stack (`PureRoPEDiffV2Block`) with stratified
       AudioMAE random token dropping (`drop_ratio`, exact RoPE `pos_ids`) + 15% unmasked tail
     - Modular `#580` config hooks:
         * `use_qk_norm: bool` (per-head RMSNorm QK-Norm in `DiffV2Attention`)
         * `drop_ratio: float` (AudioMAE upper-stack token drop ratio, default `0.45`)
         * `use_block_attnres: bool` (optional Wave 2B A15a `BlockAttnResGate` residual routing)
         * `loop_upper_repeats: int` (optional Wave 2B A12 weight-shared looped upper core with
           per-loop `LoopStepLoRAAdapter` specialization; `1` = standard unshared stack)
     - `PerHeadLayerWeighting` across all effective trunk layers per acoustic head family.
  3. **Multi-Query / Per-Stem Cross-Attention Readout + `#573` Promoted Teacher Heads**:
     - `MultiQueryStemCrossAttention`: multi-head per-stem cross-attention over `K=6` temporal
       windows producing `stream_compact (B, 5, K, 256)` (`mix, drums, bass, other, vocals`)
       and dedicated `stem_active (B, K, 4)` gate logits/probabilities.
     - Promoted `#573` acoustic heads:
         * `mulan_emb (B, 512)` -> `MuQ-MuLan`
         * `clap2_emb (B, 512)` + Stage-1 `clap2_mid_teacher (B, 1024)` -> `CLAP2-L` `[7,8,9,10]` + EP/ALF
         * `mert_emb (B, 512)` + Stage-1 `mert_teacher_ep_alf (B, 1024)` + `mert_teacher_groups (B, 3, 1024)`
           -> `MERT-v2-30s` + EP/ALF
         * `stream_teacher_groups (B, 5, K, 3, 1024)` + `stream_teacher (B, 5, K, 1024)`
           -> `OMAR-RQ` + `htdemucs_ft` stems
     - `dynamics_16 (B, 16)` (preserving `dynamics[:, 8] = mix_db`) + `trajectory (B, 6)`.
  4. **Non-Forgetting Stage-2 CF Branch (`Stage2NonForgettingCFBranch`)**:
     - Sits strictly downstream of the frozen Stage-1 trunk with its own `PerHeadLayerWeighting`,
       residual LoRA bottleneck adapter stack (`CFResidualLoRAAdapter`), `AttentiveStatsPool`,
       and Matryoshka (`MRL`) `d64/128/256` `cf_head`.
     - Calling `enter_stage2_frozen_trunk()` freezes every Stage-1 parameter and locks Stage-1
       modules in `.eval()` mode, mathematically guaranteeing `max_abs_diff == 0.0` (100.0%
       preservation) on `mulan_emb`, `clap2_emb`, `mert_emb`, `stream_compact`, `stem_active`,
       `dynamics_16`, and `trajectory` across arbitrary Stage-2 optimization steps.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as _torch_grad_checkpoint


def _grad_checkpoint(fn: Any, *args: Any, use_reentrant: bool = False) -> Any:
    """Device-safe activation checkpointing that uses `torch_xla.utils.checkpoint` on XLA devices.

    Standard `torch.utils.checkpoint.checkpoint` lacks XLA `optimization_barrier`, allowing XLA CSE
    to merge forward and recomputed forward graphs and silently defeat activation checkpointing on
    PyTorch/XLA TPUs (causing HBM OOM at larger micro-batches).
    """
    first_t = next((a for a in args if isinstance(a, torch.Tensor)), None)
    if first_t is not None and first_t.device.type == "xla":
        try:
            from torch_xla.utils.checkpoint import checkpoint as _xla_ckpt  # type: ignore[import-not-found]

            return _xla_ckpt(fn, *args)
        except Exception:  # noqa: BLE001
            pass
    return _torch_grad_checkpoint(fn, *args, use_reentrant=use_reentrant)

from eigenrhythm.device import amp_device_type
from eigenrhythm.encoder_v1.frontend import (
    CHUNK_SAMPLES,
    FUSED_N_FFT,
    HOP_LENGTH,
    SAMPLE_RATE,
    StereoMultiResFrontend,
)
from eigenrhythm.encoder_v1.model import (
    MRL_CF_DIMS,
    AttentiveStatsPool,
    FreqTimeConv2dStem,
    MERTTeacherProjector,
    PerHeadLayerWeighting,
    RMSNorm,
    SwiGLUConformerFFN,
    TeacherDistillProjector,
    _build_rope_cache,
    extract_mrl_prefixes,
)
from eigenrhythm.encoder_v2.backbone import (
    BlockAttnResGate,
    ConvNeXt1DBlock,
    LoopStepLoRAAdapter,
    PureRoPEDiffV2Block,
    _parameter_free_rmsnorm,
    compute_upper_seq_len,
    gather_sequence_tokens,
    sample_token_drop_indices,
)

ONNX_V2_INPUT_NAMES: tuple[str, ...] = ("feats", "aux_stats")
ONNX_V2_OUTPUT_NAMES: tuple[str, ...] = (
    "stream_compact",
    "stem_active",
    "mulan_emb",
    "clap2_emb",
    "mert_emb",
    "cf_emb",
    "dynamics_16",
    "trajectory",
)
ONNX_V22_OUTPUT_NAMES: tuple[str, ...] = ONNX_V2_OUTPUT_NAMES + ("acoustic_mrl_emb",)
ONNX_V231_POLISH_OUTPUT_NAMES: tuple[str, ...] = ONNX_V22_OUTPUT_NAMES + ("clap2_l_emb",)
ARCH_PRESET_NAMES: tuple[str, ...] = (
    "v2.1-base",
    "v2.2-base",
    "v2.3-w4-wide",
    "v2.3.1-w4-wide",
    "v2.3.1-polish",
)
STEM_TYPES: tuple[str, ...] = ("legacy", "mxu_patch")


class MXUPatchAudioStem(nn.Module):
    """MXU-128 friendly spectro-temporal audio patch stem (`stem_type="mxu_patch"`).

    Replaces narrow `Conv2d(1->16->32)` + depthwise `ConvNeXt1D` layers with pure MXU-128 aligned
    dense projections (`K=1920=15*128`, `3*d_model`, `SwiGLU`) while preserving:
      1. Exact 6x temporal subsampling (`T_frames=1440 -> T_out=240`, matching `FreqTimeConv2dStem`).
      2. Exact per-stream channel calibration (`mid`, floored-RMS `side`, `cqt`, `energy`) for
         mono/stereo invariance (`V12-02`) and `-6/+6 dB` loudness invariance.
      3. Zero `Conv2d` / depthwise `Conv1d` ops, zero Dynamo graph breaks, and pure ONNX-safe ops.
    """

    def __init__(
        self,
        n_mels_mid: int,
        n_mels_side: int,
        n_cqt_bins: int,
        n_energy_feats: int,
        d_model: int,
        *,
        stem_ffn_dim: int = 2048,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_mels_mid = int(n_mels_mid)
        self.n_mels_side = int(n_mels_side)
        self.n_cqt_bins = int(n_cqt_bins)
        self.n_energy_feats = int(n_energy_feats)
        self.in_channels = self.n_mels_mid + self.n_mels_side + self.n_cqt_bins + self.n_energy_feats
        self.d_model = int(d_model)
        self.stem_ffn_dim = int(stem_ffn_dim)
        self.patch_frames = 8
        self.temporal_stride = 6

        # Identical per-stream channel calibration to FreqTimeConv2dStem (preserves mono/stereo & loudness invariance)
        self.mid_feat_norm = RMSNorm(self.n_mels_mid)
        self.side_feat_norm = RMSNorm(self.n_mels_side)
        self.cqt_feat_norm = RMSNorm(self.n_cqt_bins)
        self.energy_feat_norm = RMSNorm(self.n_energy_feats)

        # Overlapping 8-frame stride-6 patch projection (240 * 8 = 1920 = 15 * 128 exact MXU-128 alignment!)
        patch_dim = self.in_channels * self.patch_frames
        self.patch_norm = RMSNorm(patch_dim)
        self.patch_proj = nn.Linear(patch_dim, self.d_model)

        # Local 3-token (~208 ms) context mixing via dense MXU-128 GEMM (replaces EarlyConvNeXt depthwise Conv1d)
        self.ctx_norm = RMSNorm(self.d_model)
        self.ctx_proj = nn.Linear(3 * self.d_model, self.d_model)
        self.ctx_drop = nn.Dropout(float(dropout))

        # Residual SwiGLU spectro-temporal refinement block
        self.ff_norm = RMSNorm(self.d_model)
        self.ff = SwiGLUConformerFFN(self.d_model, self.stem_ffn_dim, dropout=float(dropout))
        self.out_norm = RMSNorm(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform `(B, 240, T_frames)` or `(B, 1, 240, T_frames)` -> `(B, T_out, d_model)`."""
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.ndim != 3:
            raise ValueError(f"MXUPatchAudioStem expected 3D (B, F, T) or 4D (B, 1, F, T), got shape {tuple(x.shape)}")
        B, C, T = x.shape
        if C != self.in_channels:
            raise ValueError(f"MXUPatchAudioStem expected C={self.in_channels}, got C={C}")

        i0 = self.n_mels_mid
        i1 = i0 + self.n_mels_side
        i2 = i1 + self.n_cqt_bins

        x_t = x.transpose(1, 2)  # (B, T, 240)
        mid = self.mid_feat_norm(x_t[:, :, :i0])
        # Preserve frontend `side_gate` attenuation with floored RMS denominator >= 1.0 (V12-02)
        side_in = x_t[:, :, i0:i1]
        side_f = side_in.float()
        side_rms = torch.sqrt(side_f.pow(2).mean(dim=-1, keepdim=True) + self.side_feat_norm.eps)
        side = ((side_f / torch.clamp(side_rms, min=1.0)) * self.side_feat_norm.weight.float()).to(side_in.dtype)
        cqt = self.cqt_feat_norm(x_t[:, :, i1:i2])
        eng = self.energy_feat_norm(x_t[:, :, i2:])
        cal = torch.cat([mid, side, cqt, eng], dim=-1)  # (B, T, C)

        stride = self.temporal_stride
        rem = T % stride
        if rem != 0:
            pad_n = stride - rem
            cal = torch.cat([cal, cal[:, -1:, :].expand(B, pad_n, C)], dim=1)
            T = T + pad_n
        T_out = T // stride

        # Pure reshape + boundary slice + concat -> overlapping 8-frame patches (100% ONNX & Dynamo safe)
        core = cal.reshape(B, T_out, stride, C)  # (B, T_out, 6, C)
        z_frame = torch.zeros((B, 1, 1, C), device=cal.device, dtype=cal.dtype)
        left = torch.cat([z_frame, core[:, :-1, stride - 1 : stride, :]], dim=1)
        right = torch.cat([core[:, 1:, 0:1, :], z_frame], dim=1)
        patches = torch.cat([left, core, right], dim=2).reshape(B, T_out, self.patch_frames * C)

        h = F.silu(self.patch_proj(self.patch_norm(patches)))  # (B, T_out, D)

        # 3-token local temporal context fusion (pure 3*D -> D MXU GEMM)
        hn = self.ctx_norm(h)
        z_tok = torch.zeros((B, 1, self.d_model), device=h.device, dtype=h.dtype)
        h_ctx = torch.cat(
            [
                torch.cat([z_tok, hn[:, :-1, :]], dim=1),
                hn,
                torch.cat([hn[:, 1:, :], z_tok], dim=1),
            ],
            dim=-1,
        )
        h = h + self.ctx_drop(self.ctx_proj(h_ctx))
        h = h + self.ff(self.ff_norm(h))
        return self.out_norm(h)


def _gated_stream_summary(stream_compact: torch.Tensor, stem_active: torch.Tensor) -> torch.Tensor:
    """Compute `(B, n_streams * compact_dim)` summary with silent stems gated out by `stem_active`."""
    B, n_streams, _K, D = stream_compact.shape
    if n_streams <= 1:
        return stream_compact.mean(dim=2).reshape(B, -1)
    mix_mean = stream_compact[:, :1].mean(dim=2)  # (B, 1, D)
    gate = stem_active.transpose(1, 2).unsqueeze(-1).to(dtype=stream_compact.dtype)  # (B, 4, K, 1)
    stems_gated = (stream_compact[:, 1:] * gate).mean(dim=2)  # (B, 4, D)
    return torch.cat([mix_mean, stems_gated], dim=1).reshape(B, n_streams * D)


class MultiQueryStemCrossAttention(nn.Module):
    """Multi-head per-stem cross-attention readout over `K` temporal segments (ONNX-safe).

    Each learned query (`mix, drums, bass, other, vocals` or 4 stems for gating) performs
    multi-head cross-attention against all tokens within each temporal segment `(B, K, W, D)`
    to produce `(B, n_queries, K, D)` with zero custom ops and exact ONNX parity.
    """

    def __init__(
        self,
        d_model: int,
        n_queries: int,
        n_heads: int = 4,
        dropout: float = 0.0,
        *,
        use_qk_norm: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_queries = int(n_queries)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.queries = nn.Parameter(torch.randn(self.n_queries, self.d_model) / math.sqrt(float(self.d_model)))
        self.norm_kv = RMSNorm(self.d_model)
        self.use_qk_norm = bool(use_qk_norm)
        if self.use_qk_norm:
            self.norm_q: nn.Module | None = RMSNorm(self.d_model)
            self.q_norm: nn.Module | None = RMSNorm(self.head_dim)
            self.k_norm: nn.Module | None = RMSNorm(self.head_dim)
        else:
            self.norm_q = None
            self.q_norm = None
            self.k_norm = None
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(float(dropout))

    def forward(
        self,
        h_seg: torch.Tensor,
        *,
        seg_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend `(B, K, W, D)` -> `(B, n_queries, K, D)` with optional `(B, K, W)` key mask."""
        B, K, W, D = h_seg.shape
        H, Dh = self.n_heads, self.head_dim
        Q = self.n_queries

        kv = self.norm_kv(h_seg)
        q_in = self.norm_q(self.queries) if self.norm_q is not None else self.queries
        # Queries: (Q, D) -> (1, 1, H, Q, Dh)
        q = self.q_proj(q_in).reshape(1, 1, Q, H, Dh).permute(0, 1, 3, 2, 4)
        if self.q_norm is not None:
            q = self.q_norm(q)

        if torch.onnx.is_in_onnx_export():
            k = self.k_proj(kv).reshape(B, K, W, H, Dh).permute(0, 1, 3, 2, 4)
            if self.k_norm is not None:
                k = self.k_norm(k)
            v = self.v_proj(kv).reshape(B, K, W, H, Dh).permute(0, 1, 3, 2, 4)
            logits = torch.matmul(q * self.scale, k.transpose(-2, -1))  # (B, K, H, Q, W)
            if seg_valid_mask is not None:
                logits = logits.masked_fill(~seg_valid_mask[:, :, None, None, :], -1e4)
            w = self.attn_drop(torch.softmax(logits, dim=-1))
            out = torch.matmul(w, v)  # (B, K, H, Q, Dh)
        else:
            if kv.device.type in ("tpu", "xla"):
                # Avoid fp32 parameter concat inside F.linear on TPU/XLA (breaks XLA weight layout fusion)
                k_raw = self.k_proj(kv)
                v_raw = self.v_proj(kv)
            else:
                # Fuse k_proj + v_proj into 1 GEMM (halves kv HBM reads & eliminates backward d_kv add)
                w_kv = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
                b_kv = (
                    torch.cat((self.k_proj.bias, self.v_proj.bias), dim=0)
                    if self.k_proj.bias is not None
                    else None
                )
                k_raw, v_raw = F.linear(kv, w_kv, b_kv).chunk(2, dim=-1)
            k = k_raw.reshape(B, K, W, H, Dh).permute(0, 1, 3, 2, 4)
            if self.k_norm is not None:
                k = self.k_norm(k)
            v = v_raw.reshape(B, K, W, H, Dh).permute(0, 1, 3, 2, 4)

            if Q <= 16:
                # For tiny Q (Q=4,5 stems), explicit matmul+fp32-softmax avoids TPU FlashAttention/SDPA
                # 128-row padding waste (32x MXU waste on Q=4) and fuses cleanly in XLA/Inductor.
                # Pre-scale q BEFORE matmul to prevent fp16 dot-product overflow.
                logits = torch.matmul(q * self.scale, k.transpose(-2, -1))  # (B, K, H, Q, W)
                if seg_valid_mask is not None:
                    logits = logits.masked_fill(~seg_valid_mask[:, :, None, None, :], -1e4)
                w = self.attn_drop(torch.softmax(logits, dim=-1, dtype=torch.float32).to(dtype=v.dtype))
                out = torch.matmul(w, v)  # (B, K, H, Q, Dh)
            else:
                q_exp = q.expand(B, K, H, Q, Dh).reshape(B * K, H, Q, Dh)
                k_flat = k.reshape(B * K, H, W, Dh)
                v_flat = v.reshape(B * K, H, W, Dh)
                drop_p = float(self.attn_drop.p) if self.training else 0.0
                attn_m = (
                    seg_valid_mask.reshape(B * K, 1, 1, W)
                    if seg_valid_mask is not None
                    else None
                )
                out = F.scaled_dot_product_attention(
                    q_exp, k_flat, v_flat, attn_mask=attn_m, dropout_p=drop_p, is_causal=False
                )
                out = out.reshape(B, K, H, Q, Dh)
        out = out.permute(0, 3, 1, 2, 4).reshape(B, Q, K, D)
        return self.out_proj(out)


class CFResidualLoRAAdapterBlock(nn.Module):
    """Residual LoRA bottleneck + local depthwise mixing adapter strictly inside Stage-2 CF branch."""

    def __init__(self, d_model: int, rank: int = 64, dropout: float = 0.1):
        super().__init__()
        r = max(8, int(rank))
        self.norm1 = RMSNorm(d_model)
        self.down = nn.Linear(d_model, r, bias=False)
        self.act = nn.SiLU()
        self.dw = nn.Conv1d(r, r, kernel_size=7, padding=3, groups=r)
        self.drop = nn.Dropout(float(dropout))
        self.up = nn.Linear(r, d_model, bias=False)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)
        self.alpha = nn.Parameter(torch.full((1,), 0.2, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.down(self.norm1(x)))
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.up(self.drop(self.act(h)))
        return x + self.alpha.to(x.dtype) * h


def _rms_equalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free per-block RMS equalization to unit element-RMS (`elem_rms == 1.0`, ONNX/Dynamo-safe)."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * inv_rms).to(dtype=x.dtype)


class Stage2NonForgettingCFBranch(nn.Module):
    """Isolated Stage-2 CF branch: reads frozen multi-layer trunk + acoustic heads without mutating them.

    Produces Matryoshka (`MRL`) nested `[64, 128, 256]` `cf_emb` (and optional training-only `cf_svd`)
    while preserving 100.0% (`max_abs_diff == 0.0`) of Stage-1 acoustic `mulan`, `clap2`, `mert`,
    `stream_compact`, `stem_active`, `dynamics_16`, and `trajectory` outputs.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_total_layers: int,
        n_streams: int,
        compact_dim: int,
        mulan_dim: int,
        clap2_dim: int,
        mert_dim: int,
        cf_dim: int = 256,
        adapter_layers: int = 2,
        adapter_rank: int = 64,
        dropout: float = 0.1,
        use_layer_weighting: bool = True,
        with_svd_head: bool = True,
        svd_dim: int = 64,
        per_group_norm: bool = False,
    ):
        super().__init__()
        self.use_layer_weighting = bool(use_layer_weighting)
        self.per_group_norm = bool(per_group_norm)
        self.layer_w_cf = PerHeadLayerWeighting(n_total_layers) if self.use_layer_weighting else None
        self.in_norm = RMSNorm(d_model)
        self.adapters = nn.ModuleList([
            CFResidualLoRAAdapterBlock(d_model, rank=adapter_rank, dropout=dropout)
            for _ in range(max(1, int(adapter_layers)))
        ])
        self.out_norm = RMSNorm(d_model)
        self.pool_cf = AttentiveStatsPool(d_model)

        # Fuse pooled adapted sequence + frozen acoustic embeddings + stream/stem summaries
        cf_in = 2 * d_model + n_streams * compact_dim + mulan_dim + clap2_dim + mert_dim + 4
        hidden = max(512, d_model)
        self.cf_head = nn.Sequential(
            RMSNorm(cf_in),
            nn.Linear(cf_in, hidden),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, cf_dim),
        )
        self.svd_head: nn.Linear | None = nn.Linear(cf_dim, svd_dim, bias=False) if with_svd_head else None

    def _concat_cf_inputs(
        self,
        *,
        g_cf: torch.Tensor,
        stream_summary: torch.Tensor,
        mulan_emb: torch.Tensor,
        clap2_emb: torch.Tensor,
        mert_emb: torch.Tensor,
        stem_active_chunk: torch.Tensor,
    ) -> torch.Tensor:
        if self.per_group_norm:
            return torch.cat(
                [
                    _rms_equalize(g_cf),
                    _rms_equalize(stream_summary),
                    _rms_equalize(mulan_emb),
                    _rms_equalize(clap2_emb),
                    _rms_equalize(mert_emb),
                    _rms_equalize(stem_active_chunk),
                ],
                dim=-1,
            )
        return torch.cat(
            [g_cf, stream_summary, mulan_emb, clap2_emb, mert_emb, stem_active_chunk],
            dim=-1,
        )

    def forward(
        self,
        stacked_layers: torch.Tensor,
        last_hidden: torch.Tensor,
        *,
        stream_compact: torch.Tensor,
        stem_active_chunk: torch.Tensor,
        mulan_emb: torch.Tensor,
        clap2_emb: torch.Tensor,
        mert_emb: torch.Tensor,
        stem_active: torch.Tensor | None = None,
        detach_trunk: bool = False,
        return_svd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del stem_active
        if detach_trunk:
            stacked_layers = stacked_layers.detach()
            last_hidden = last_hidden.detach()
            stream_compact = stream_compact.detach()
            stem_active_chunk = stem_active_chunk.detach()
            mulan_emb = mulan_emb.detach()
            clap2_emb = clap2_emb.detach()
            mert_emb = mert_emb.detach()

        h = self.layer_w_cf(stacked_layers) if self.layer_w_cf is not None else last_hidden
        h = self.in_norm(h)
        for blk in self.adapters:
            h = blk(h)
        h = self.out_norm(h)
        g_cf = self.pool_cf(h)

        B = g_cf.shape[0]
        stream_summary = stream_compact.mean(dim=2).reshape(B, -1)
        cf_in = self._concat_cf_inputs(
            g_cf=g_cf,
            stream_summary=stream_summary,
            mulan_emb=mulan_emb,
            clap2_emb=clap2_emb,
            mert_emb=mert_emb,
            stem_active_chunk=stem_active_chunk,
        )
        cf_emb = F.normalize(self.cf_head(cf_in), dim=-1)
        cf_svd = (
            F.normalize(self.svd_head(cf_emb), dim=-1)
            if (return_svd and self.svd_head is not None)
            else None
        )
        return cf_emb, cf_svd

    def forward_from_frozen(
        self,
        *,
        stacked_layers: torch.Tensor,
        last_hidden: torch.Tensor,
        stream_summary: torch.Tensor,
        stem_active_chunk: torch.Tensor,
        mulan_emb: torch.Tensor,
        clap2_emb: torch.Tensor,
        mert_emb: torch.Tensor,
        return_svd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.layer_w_cf(stacked_layers) if self.layer_w_cf is not None else last_hidden
        h = self.in_norm(h)
        for blk in self.adapters:
            h = blk(h)
        h = self.out_norm(h)
        g_cf = self.pool_cf(h)
        cf_in = self._concat_cf_inputs(
            g_cf=g_cf,
            stream_summary=stream_summary,
            mulan_emb=mulan_emb,
            clap2_emb=clap2_emb,
            mert_emb=mert_emb,
            stem_active_chunk=stem_active_chunk,
        )
        cf_emb = F.normalize(self.cf_head(cf_in), dim=-1)
        cf_svd = (
            F.normalize(self.svd_head(cf_emb), dim=-1)
            if (return_svd and self.svd_head is not None)
            else None
        )
        return cf_emb, cf_svd


class _SwiGLUFFN(nn.Module):
    """Compact SwiGLU feed-forward block (ONNX- and torch.compile-safe)."""

    def __init__(self, d_in: int, d_hidden: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_in, d_hidden, bias=False)
        self.w_up = nn.Linear(d_in, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_in, bias=False)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class CFSideAdapterBlock(nn.Module):
    """Residual depthwise-Conv1d + SwiGLU block inside `Stage2GatedCFSideAdapter` (`v2.2`)."""

    def __init__(self, d_side: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm_conv = RMSNorm(d_side)
        self.dw_conv = nn.Conv1d(d_side, d_side, kernel_size=7, padding=3, groups=d_side)
        self.pw_conv = nn.Linear(d_side, d_side, bias=False)
        self.drop_conv = nn.Dropout(float(dropout))
        self.gamma_conv = nn.Parameter(torch.full((1, 1, d_side), 0.2, dtype=torch.float32))

        self.norm_ffn = RMSNorm(d_side)
        self.ffn = _SwiGLUFFN(d_side, ffn_dim, dropout=dropout)
        self.gamma_ffn = nn.Parameter(torch.full((1, 1, d_side), 0.2, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hc = self.norm_conv(x)
        hc = self.dw_conv(hc.transpose(1, 2)).transpose(1, 2)
        hc = self.pw_conv(self.drop_conv(F.silu(hc)))
        x = x + self.gamma_conv.to(x.dtype) * hc
        x = x + self.gamma_ffn.to(x.dtype) * self.ffn(self.norm_ffn(x))
        return x


class Stage2GatedCFSideAdapter(nn.Module):
    """Higher-capacity (`v2.2`, ~4M-8M params) multi-layer gated CF side-adapter.

    Taps the last `n_tap` (default 4: `upper_8..upper_11`) frozen trunk states strictly via
    `.detach()` when `detach_trunk=True`, progressively fuses them through gated SwiGLU +
    depthwise-conv side blocks, pools temporally via `AttentiveStatsPool`, and performs
    residual gated fusion with detached semantic/stream summaries (`mulan_emb`, `clap2_emb`,
    `mert_emb`, `stream_compact`, `stem_active_chunk`) before producing MRL `[64, 128, 256]`
    unit-norm `cf_emb`.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_total_layers: int,
        n_streams: int,
        compact_dim: int,
        mulan_dim: int,
        clap2_dim: int,
        mert_dim: int,
        cf_dim: int = 256,
        tap_layers: int = 4,
        side_dim: int = 320,
        side_ffn_dim: int = 640,
        fusion_dim: int = 512,
        temporal_stride: int = 4,
        dropout: float = 0.1,
        with_svd_head: bool = True,
        svd_dim: int = 64,
        per_group_norm: bool = True,
        use_acoustic_cf_residual: bool = False,
    ):
        super().__init__()
        self.per_group_norm = bool(per_group_norm)
        self.use_acoustic_cf_residual = bool(use_acoustic_cf_residual)
        self.cf_dim = int(cf_dim)
        self.svd_dim = int(svd_dim)
        self.n_tap = max(1, min(int(tap_layers), int(n_total_layers)))
        self.temporal_stride = max(1, int(temporal_stride))
        d_side = min(int(side_dim), max(32, int(d_model)))
        f_side = min(int(side_ffn_dim), max(64, 2 * d_side))
        f_dim = min(int(fusion_dim), max(64, int(d_model)))
        self.d_side = d_side
        self.fusion_dim = f_dim
        self.layer_w_cf: PerHeadLayerWeighting | None = None

        self.tap_projs = nn.ModuleList([
            nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_side, bias=False))
            for _ in range(self.n_tap)
        ])
        self.tap_gates = nn.ParameterList([
            nn.Parameter(torch.full((1, 1, d_side), 0.25, dtype=torch.float32))
            for _ in range(max(0, self.n_tap - 1))
        ])
        self.side_blocks = nn.ModuleList([
            CFSideAdapterBlock(d_side, f_side, dropout=dropout)
            for _ in range(self.n_tap)
        ])
        self.out_norm = RMSNorm(d_side)
        self.pool_cf = AttentiveStatsPool(d_side)

        sem_in = n_streams * compact_dim + mulan_dim + clap2_dim + mert_dim + 4
        self.seq_proj = nn.Sequential(RMSNorm(2 * d_side), nn.Linear(2 * d_side, f_dim))
        self.sem_proj = nn.Sequential(RMSNorm(sem_in), nn.Linear(sem_in, f_dim))
        self.fusion_gate = nn.Linear(2 * f_dim, f_dim)
        self.fusion_norm = RMSNorm(f_dim)
        self.fusion_ffn = _SwiGLUFFN(f_dim, f_dim, dropout=dropout)
        self.fusion_gamma = nn.Parameter(torch.full((1, f_dim), 0.25, dtype=torch.float32))
        self.cf_out_norm = RMSNorm(f_dim)
        self.cf_out_proj = nn.Linear(f_dim, cf_dim)
        if self.use_acoustic_cf_residual:
            ac_res_in = int(mulan_dim) + int(clap2_dim) + int(mert_dim)
            self.acoustic_cf_res_norm: RMSNorm | None = RMSNorm(ac_res_in)
            self.acoustic_cf_res_proj: nn.Linear | None = nn.Linear(ac_res_in, int(cf_dim))
            self.acoustic_cf_res_gate: nn.Parameter | None = nn.Parameter(
                torch.full((1, int(cf_dim)), 0.25, dtype=torch.float32)
            )
        else:
            self.acoustic_cf_res_norm = None
            self.acoustic_cf_res_proj = None
            self.acoustic_cf_res_gate = None
        self.svd_head: nn.Linear | None = nn.Linear(cf_dim, svd_dim, bias=False) if with_svd_head else None

    def _concat_sem_inputs(
        self,
        *,
        stream_summary: torch.Tensor,
        mulan_emb: torch.Tensor,
        clap2_emb: torch.Tensor,
        mert_emb: torch.Tensor,
        stem_active_chunk: torch.Tensor,
    ) -> torch.Tensor:
        """Equalize each semantic/acoustic/stem block independently before concatenation (fixes 15.8x RMS crush)."""
        if self.per_group_norm:
            return torch.cat(
                [
                    _rms_equalize(stream_summary),
                    _rms_equalize(mulan_emb),
                    _rms_equalize(clap2_emb),
                    _rms_equalize(mert_emb),
                    _rms_equalize(stem_active_chunk),
                ],
                dim=-1,
            )
        return torch.cat(
            [stream_summary, mulan_emb, clap2_emb, mert_emb, stem_active_chunk],
            dim=-1,
        )

    def pool_tapped_states(self, stacked_layers: torch.Tensor) -> torch.Tensor:
        """Select last `n_tap` layers and apply deterministic temporal stride pooling."""
        tapped = stacked_layers[:, -self.n_tap :, :, :]  # (B, n_tap, T, d_model)
        if self.temporal_stride > 1 and tapped.shape[2] >= self.temporal_stride:
            B, N, T, D = tapped.shape
            x = tapped.reshape(B * N, T, D).transpose(1, 2)
            x = F.avg_pool1d(x, kernel_size=self.temporal_stride, stride=self.temporal_stride)
            tapped = x.transpose(1, 2).reshape(B, N, x.shape[2], D)
        return tapped

    def forward_from_frozen(
        self,
        *,
        cf_tapped: torch.Tensor,
        stream_summary: torch.Tensor,
        stem_active_chunk: torch.Tensor,
        mulan_emb: torch.Tensor,
        clap2_emb: torch.Tensor,
        mert_emb: torch.Tensor,
        return_svd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run strictly the CF side-adapter from pre-extracted frozen trunk/acoustic tensors."""
        s = self.tap_projs[0](cf_tapped[:, 0])
        s = self.side_blocks[0](s)
        for idx in range(1, self.n_tap):
            inj = self.tap_projs[idx](cf_tapped[:, idx])
            s = s + torch.tanh(self.tap_gates[idx - 1].to(s.dtype)) * inj
            s = self.side_blocks[idx](s)

        g_cf = self.pool_cf(self.out_norm(s))  # (B, 2 * d_side)
        sem_in = self._concat_sem_inputs(
            stream_summary=stream_summary,
            mulan_emb=mulan_emb,
            clap2_emb=clap2_emb,
            mert_emb=mert_emb,
            stem_active_chunk=stem_active_chunk,
        )
        h_seq = self.seq_proj(g_cf)
        h_sem = self.sem_proj(sem_in)
        gate = torch.sigmoid(self.fusion_gate(torch.cat([h_seq, h_sem], dim=-1)))
        h = gate * h_seq + (1.0 - gate) * h_sem
        h = h + self.fusion_gamma.to(h.dtype) * self.fusion_ffn(self.fusion_norm(h))
        cf_pre = self.cf_out_proj(self.cf_out_norm(h))
        if (
            self.use_acoustic_cf_residual
            and self.acoustic_cf_res_norm is not None
            and self.acoustic_cf_res_proj is not None
            and self.acoustic_cf_res_gate is not None
        ):
            ac_eq = torch.cat(
                [
                    _rms_equalize(mulan_emb),
                    _rms_equalize(clap2_emb),
                    _rms_equalize(mert_emb),
                ],
                dim=-1,
            )
            ac_res = self.acoustic_cf_res_proj(self.acoustic_cf_res_norm(ac_eq))
            cf_pre = cf_pre + torch.tanh(self.acoustic_cf_res_gate.to(cf_pre.dtype)) * ac_res
        cf_emb = F.normalize(cf_pre, dim=-1)
        cf_svd = (
            F.normalize(self.svd_head(cf_emb), dim=-1)
            if (return_svd and self.svd_head is not None)
            else None
        )
        return cf_emb, cf_svd

    def forward(
        self,
        stacked_layers: torch.Tensor,
        last_hidden: torch.Tensor,
        *,
        stream_compact: torch.Tensor,
        stem_active_chunk: torch.Tensor,
        mulan_emb: torch.Tensor,
        clap2_emb: torch.Tensor,
        mert_emb: torch.Tensor,
        stem_active: torch.Tensor | None = None,
        detach_trunk: bool = False,
        return_svd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del last_hidden
        if detach_trunk:
            stacked_layers = stacked_layers.detach()
            stream_compact = stream_compact.detach()
            stem_active_chunk = stem_active_chunk.detach()
            if stem_active is not None:
                stem_active = stem_active.detach()
            mulan_emb = mulan_emb.detach()
            clap2_emb = clap2_emb.detach()
            mert_emb = mert_emb.detach()

        cf_tapped = self.pool_tapped_states(stacked_layers)
        if stem_active is not None:
            stream_summary = _gated_stream_summary(stream_compact, stem_active)
        else:
            gate_k = stem_active_chunk.unsqueeze(1).expand(-1, stream_compact.shape[2], -1)
            stream_summary = _gated_stream_summary(stream_compact, gate_k)
        return self.forward_from_frozen(
            cf_tapped=cf_tapped,
            stream_summary=stream_summary,
            stem_active_chunk=stem_active_chunk,
            mulan_emb=mulan_emb,
            clap2_emb=clap2_emb,
            mert_emb=mert_emb,
            return_svd=return_svd,
        )


@dataclass
class EncoderV2BaseConfig:
    """Production `encoder_v2` `base`-only config with modular `#580` ablation hooks.

    Default `.base()` preset targets ~124M serving parameters (inside the 115-135M window)
    using the `#579` promoted `hybrid_diffv2_drop45` trunk.
    """

    tier: str = "base"
    backbone_type: str = "hybrid_diffv2_drop60_qknorm"
    arch_version: str = "v2.1-w3-base"
    sample_rate: int = SAMPLE_RATE
    hop_length: int = HOP_LENGTH
    chunk_samples: int = CHUNK_SAMPLES
    n_fft: int = FUSED_N_FFT

    # Stateless frontend dimensions (0 learned parameters)
    n_mels_mid: int = 96
    n_mels_side: int = 48
    n_cqt_bins: int = 84
    n_energy_feats: int = 12
    stem_c2d: int = 32
    stem_c_aux: int = 96
    stem_type: str = "legacy"  # "legacy" (FreqTimeConv2dStem) | "mxu_patch" (MXUPatchAudioStem)
    stem_ffn_dim: int = 2048

    # Promoted hybrid_diffv2_drop45 base trunk (~124M serving params)
    d_model: int = 768
    n_early_layers: int = 2
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int | None = 12
    ffn_dim: int = 2048
    early_ffn_dim: int = 2048
    conv_kernel: int = 15
    dropout: float = 0.1
    max_seq_len: int = 1024
    use_layer_weighting: bool = True

    # ---- Modular `#580` Architecture Hooks (promoted winner: `hybrid_diffv2_drop60_qknorm`) ----
    use_qk_norm: bool = True
    drop_ratio: float = 0.60
    use_block_attnres: bool = False
    attnres_block_size: int = 2
    loop_upper_repeats: int = 1
    loop_entry_layers: int = 2
    loop_exit_layers: int = 2
    loop_lora_rank: int = 16
    stratified_segment_drop: bool = True

    # Multi-query / per-stem cross-attention readout + serving dims
    readout_heads: int = 4
    temporal_k: int = 6
    n_streams: int = 5
    compact_dim: int = 256
    mulan_dim: int = 512
    clap2_dim: int = 512
    mert_dim: int = 512
    cf_dim: int = 256
    mrl_dims: tuple[int, ...] = MRL_CF_DIMS
    dynamics_dim: int = 16
    trajectory_dim: int = 6

    # Non-forgetting Stage-2 CF adapter branch
    cf_adapter_layers: int = 2
    cf_adapter_rank: int = 64

    # ---- `encoder_v2.2` (`#596`) Upgrades (all default False for 100% v2.1 checkpoint parity) ----
    with_acoustic_mrl_head: bool = False
    acoustic_mrl_dim: int = 256
    acoustic_mrl_dims: tuple[int, ...] = MRL_CF_DIMS
    use_clap2_l_head: bool = False
    clap2_l_dim: int = 960
    cf_side_adapter: bool = False
    cf_side_adapter_layers: int = 4
    cf_side_adapter_dim: int = 320
    cf_side_adapter_ffn_dim: int = 640
    cf_side_adapter_fusion_dim: int = 512
    cf_side_temporal_stride: int = 4
    use_acoustic_cf_residual: bool = False
    isolate_dynamics_trunk: bool = False
    use_subln: bool = False
    contiguous_energy_bands: bool = False
    use_trajectory_delta: bool = True
    cf_per_group_norm: bool | None = None
    grad_checkpoint: bool = False
    grad_checkpoint_every: int = 1
    grad_checkpoint_early: bool = True
    mxu_align_tokens: int = 0
    attn_impl: str = "sdpa"
    fused_layer_weighting: bool = True
    # Audit #6 P0-3 / P0-12 stability controls (default-off on legacy presets for #622b / v2.3.1-polish compat)
    cross_attn_qk_norm: bool = False
    diff_lambda_bounds: tuple[float, float] | None = None
    rope_fp32: bool = True
    layer_scale_init: float = 0.0
    drop_path_rate: float = 0.0
    # V4 Exp 4a: Opt-in zero-init Embedding Skip Connections (ESC, arXiv:2612.36000)
    use_esc: bool = False
    esc_start_layer: int = 4

    # Stage-1 promoted `#573` teacher projection dims (training-only, excluded from ONNX)
    teacher_omar_dim: int = 1024
    teacher_n_groups: int = 3
    teacher_mert_dim: int = 1024
    teacher_mert_groups: int = 3
    teacher_clap2_mid_dim: int = 1024
    svd_dim: int = 64
    with_teacher_heads: bool = True

    def __post_init__(self) -> None:
        if self.tier != "base":
            raise ValueError(f"encoder_v2 production pipeline is base-only (got tier={self.tier!r})")
        if self.stem_type not in STEM_TYPES:
            raise ValueError(f"Unsupported stem_type={self.stem_type!r}; expected one of {STEM_TYPES}")
        if int(self.stem_ffn_dim) < 1:
            raise ValueError(f"stem_ffn_dim must be >= 1, got {self.stem_ffn_dim}")
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.d_model % self.readout_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by readout_heads={self.readout_heads}")
        if not (0.0 <= float(self.drop_ratio) < 1.0):
            raise ValueError(f"drop_ratio must be in [0.0, 1.0), got {self.drop_ratio}")
        if int(self.loop_upper_repeats) < 1:
            raise ValueError(f"loop_upper_repeats must be >= 1, got {self.loop_upper_repeats}")
        if int(self.attnres_block_size) < 1:
            raise ValueError(f"attnres_block_size must be >= 1, got {self.attnres_block_size}")
        if int(self.esc_start_layer) < 0:
            raise ValueError(f"esc_start_layer must be >= 0, got {self.esc_start_layer}")
        if int(self.loop_upper_repeats) > 1:
            min_needed = int(self.loop_entry_layers) + int(self.loop_exit_layers) + 1
            if int(self.n_layers) < min_needed:
                raise ValueError(
                    f"loop_upper_repeats={self.loop_upper_repeats} requires n_layers >= {min_needed} "
                    f"(entry={self.loop_entry_layers}, exit={self.loop_exit_layers}), got {self.n_layers}"
                )
        if self.use_acoustic_cf_residual and not self.cf_side_adapter:
            raise ValueError(
                "use_acoustic_cf_residual=True requires cf_side_adapter=True "
                "(Stage2GatedCFSideAdapter); legacy Stage2NonForgettingCFBranch does not support it"
            )
        if int(self.clap2_l_dim) < 16:
            raise ValueError(f"clap2_l_dim must be >= 16, got {self.clap2_l_dim}")

    @property
    def token_drop_ratio(self) -> float:
        """Backward-compatible alias for `drop_ratio`."""
        return float(self.drop_ratio)

    @property
    def n_core_layers(self) -> int:
        if int(self.loop_upper_repeats) <= 1:
            return 0
        return int(self.n_layers) - int(self.loop_entry_layers) - int(self.loop_exit_layers)

    @property
    def effective_upper_layers(self) -> int:
        if int(self.loop_upper_repeats) <= 1:
            return int(self.n_layers)
        return (
            int(self.loop_entry_layers)
            + self.n_core_layers * int(self.loop_upper_repeats)
            + int(self.loop_exit_layers)
        )

    @property
    def total_backbone_layers(self) -> int:
        return int(self.n_early_layers) + self.effective_upper_layers

    @classmethod
    def base(
        cls,
        *,
        use_qk_norm: bool = True,
        drop_ratio: float = 0.60,
        use_block_attnres: bool = False,
        loop_upper_repeats: int = 1,
        with_teacher_heads: bool = True,
    ) -> EncoderV2BaseConfig:
        """Canonical `encoder_v2_base` (~125M serving params) preset (`#580` `hybrid_diffv2_drop60_qknorm`)."""
        return cls(
            tier="base",
            backbone_type="hybrid_diffv2_drop60_qknorm",
            d_model=768,
            n_early_layers=2,
            n_layers=12,
            n_heads=12,
            n_kv_heads=12,
            ffn_dim=2048,
            early_ffn_dim=2048,
            stem_c2d=32,
            stem_c_aux=96,
            readout_heads=6,
            use_qk_norm=bool(use_qk_norm),
            drop_ratio=float(drop_ratio),
            use_block_attnres=bool(use_block_attnres),
            loop_upper_repeats=int(loop_upper_repeats),
            with_teacher_heads=bool(with_teacher_heads),
        )

    @classmethod
    def v22_base(
        cls,
        *,
        use_qk_norm: bool = True,
        drop_ratio: float = 0.60,
        use_block_attnres: bool = False,
        loop_upper_repeats: int = 1,
        with_teacher_heads: bool = True,
    ) -> EncoderV2BaseConfig:
        """Canonical `encoder_v2.2` (`#596`) `base` preset (~130M serving params).

        Enables:
          - Compact `acoustic_mrl_emb` (`256-d` unit-norm, MRL `[64, 128, 256]`) coarse head
          - Higher-capacity frozen-trunk multi-layer gated CF side-adapter (~7.2M trainable params)
          - Trunk-isolated `dynamics_16` gradient flow (`isolate_dynamics_trunk=True`) so `mix_db`
            never leaks mastering loudness into `upper_0..upper_11`
        """
        return cls(
            tier="base",
            backbone_type="hybrid_diffv2_drop60_qknorm",
            arch_version="v2.2-w3-base",
            d_model=768,
            n_early_layers=2,
            n_layers=12,
            n_heads=12,
            n_kv_heads=12,
            ffn_dim=2048,
            early_ffn_dim=2048,
            stem_c2d=32,
            stem_c_aux=96,
            readout_heads=6,
            use_qk_norm=bool(use_qk_norm),
            drop_ratio=float(drop_ratio),
            use_block_attnres=bool(use_block_attnres),
            loop_upper_repeats=int(loop_upper_repeats),
            with_teacher_heads=bool(with_teacher_heads),
            with_acoustic_mrl_head=True,
            acoustic_mrl_dim=256,
            acoustic_mrl_dims=MRL_CF_DIMS,
            cf_side_adapter=True,
            cf_side_adapter_layers=4,
            cf_side_adapter_dim=320,
            cf_side_adapter_ffn_dim=640,
            cf_side_adapter_fusion_dim=512,
            cf_side_temporal_stride=4,
            isolate_dynamics_trunk=True,
            use_subln=True,
            contiguous_energy_bands=True,
            use_trajectory_delta=False,
            cf_per_group_norm=True,
        )

    @classmethod
    def v23_w4_wide(
        cls,
        *,
        use_qk_norm: bool = True,
        drop_ratio: float = 0.4667,
        mxu_align_tokens: int = 128,
        attn_impl: str = "diff_fused_math",
        use_block_attnres: bool = False,
        loop_upper_repeats: int = 1,
        with_teacher_heads: bool = True,
    ) -> EncoderV2BaseConfig:
        """Wave-4 MXU-128 aligned wide `V6E1` 40%+ MFU preset (`v2.3-w4-wide`, ~230M serving params).

        Pareto-optimal V6E1 roofline design (benchmarked vs `d=1024`/`1280` & `L=12`/`14`):
          - `d_model=1024`, `n_layers=12`, `n_early_layers=0`, `head_dim=128`, `n_heads=8`,
            GQA `n_kv_heads=4` (2:1 paired-Q/K DiffV2), `ffn_dim=3584` (`28*128`), `dropout=0.0`
          - `stem_type="mxu_patch"` (`MXUPatchAudioStem`, `stem_ffn_dim=2560`, zero narrow `Conv2d`
            and zero depthwise `Conv1d`, 97.4% MXU-128 packing efficiency)
          - Preserves all `v2.2` heads (`mulan`, `clap2`, `mert`, `omar`/5-stream, `dynamics_16`,
            `stem_active`, `acoustic_mrl_emb`, `cf_branch` gated side-adapter), `PerHeadLayerWeighting`
            fused path, and exact `-6/+6 dB` loudness invariance.
        """
        return cls(
            tier="base",
            backbone_type="wide_mxu_diffv2_drop47_qknorm",
            arch_version="v2.3-w4-wide",
            stem_type="mxu_patch",
            stem_ffn_dim=2560,
            d_model=1024,
            n_early_layers=0,
            n_layers=12,
            n_heads=8,
            n_kv_heads=4,
            ffn_dim=3584,
            early_ffn_dim=3584,
            dropout=0.0,
            readout_heads=8,
            use_qk_norm=bool(use_qk_norm),
            drop_ratio=float(drop_ratio),
            mxu_align_tokens=int(mxu_align_tokens),
            attn_impl=str(attn_impl),
            fused_layer_weighting=True,
            use_block_attnres=bool(use_block_attnres),
            loop_upper_repeats=int(loop_upper_repeats),
            with_teacher_heads=bool(with_teacher_heads),
            with_acoustic_mrl_head=True,
            acoustic_mrl_dim=256,
            acoustic_mrl_dims=MRL_CF_DIMS,
            cf_side_adapter=True,
            cf_side_adapter_layers=4,
            cf_side_adapter_dim=320,
            cf_side_adapter_ffn_dim=640,
            cf_side_adapter_fusion_dim=512,
            cf_side_temporal_stride=4,
            isolate_dynamics_trunk=True,
            use_subln=True,
            contiguous_energy_bands=True,
            use_trajectory_delta=False,
            cf_per_group_norm=True,
        )

    @classmethod
    def v231_w4_wide(
        cls,
        *,
        use_qk_norm: bool = True,
        drop_ratio: float = 0.4667,
        mxu_align_tokens: int = 128,
        attn_impl: str = "diff_fused_math",
        use_block_attnres: bool = False,
        loop_upper_repeats: int = 1,
        with_teacher_heads: bool = True,
        cf_dim: int = 512,
        mrl_dims: tuple[int, ...] = (64, 128, 256, 512),
        svd_dim: int = 384,
        use_acoustic_cf_residual: bool = True,
    ) -> EncoderV2BaseConfig:
        """Wave-4 `v2.3.1` wide preset: `v2.3-w4-wide` trunk + scaled 512-d CF side-adapter + 384-d SVD."""
        cfg = cls.v23_w4_wide(
            use_qk_norm=use_qk_norm,
            drop_ratio=drop_ratio,
            mxu_align_tokens=mxu_align_tokens,
            attn_impl=attn_impl,
            use_block_attnres=use_block_attnres,
            loop_upper_repeats=loop_upper_repeats,
            with_teacher_heads=with_teacher_heads,
        )
        cfg.arch_version = "v2.3.1-w4-wide"
        cfg.cf_dim = int(cf_dim)
        cfg.mrl_dims = tuple(int(d) for d in mrl_dims)
        cfg.svd_dim = int(svd_dim)
        cfg.use_acoustic_cf_residual = bool(use_acoustic_cf_residual)
        return cfg

    @classmethod
    def v231_polish(
        cls,
        *,
        use_qk_norm: bool = True,
        drop_ratio: float = 0.4667,
        mxu_align_tokens: int = 128,
        attn_impl: str = "diff_fused_math",
        use_block_attnres: bool = False,
        loop_upper_repeats: int = 1,
        with_teacher_heads: bool = True,
        cf_dim: int = 512,
        mrl_dims: tuple[int, ...] = (64, 128, 256, 512),
        svd_dim: int = 384,
        use_acoustic_cf_residual: bool = True,
        clap2_l_dim: int = 960,
    ) -> EncoderV2BaseConfig:
        """Wave-4 `v2.3.1-polish` preset (`#626`): `v2.3.1-w4-wide` + 960-d text-aligned `clap2_l` head."""
        cfg = cls.v231_w4_wide(
            use_qk_norm=use_qk_norm,
            drop_ratio=drop_ratio,
            mxu_align_tokens=mxu_align_tokens,
            attn_impl=attn_impl,
            use_block_attnres=use_block_attnres,
            loop_upper_repeats=loop_upper_repeats,
            with_teacher_heads=with_teacher_heads,
            cf_dim=cf_dim,
            mrl_dims=mrl_dims,
            svd_dim=svd_dim,
            use_acoustic_cf_residual=use_acoustic_cf_residual,
        )
        cfg.arch_version = "v2.3.1-polish"
        cfg.use_clap2_l_head = True
        cfg.clap2_l_dim = int(clap2_l_dim)
        return cfg

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        use_qk_norm: bool = True,
        drop_ratio: float | None = None,
        use_block_attnres: bool = False,
        loop_upper_repeats: int = 1,
        with_teacher_heads: bool = True,
    ) -> EncoderV2BaseConfig:
        """Single source of truth for constructing an `EncoderV2BaseConfig` from a named arch preset."""
        p = str(preset).strip().lower().replace("_", "-")
        if p in ("v2.1", "v2.1-base", "v21", "v21-base", "base"):
            return cls.base(
                use_qk_norm=use_qk_norm,
                drop_ratio=0.60 if drop_ratio is None else float(drop_ratio),
                use_block_attnres=use_block_attnres,
                loop_upper_repeats=loop_upper_repeats,
                with_teacher_heads=with_teacher_heads,
            )
        if p in ("v2.2", "v2.2-base", "v22", "v22-base"):
            return cls.v22_base(
                use_qk_norm=use_qk_norm,
                drop_ratio=0.60 if drop_ratio is None else float(drop_ratio),
                use_block_attnres=use_block_attnres,
                loop_upper_repeats=loop_upper_repeats,
                with_teacher_heads=with_teacher_heads,
            )
        if p in ("v2.3-w4-wide", "v23-w4-wide", "v2.3", "w4-wide"):
            return cls.v23_w4_wide(
                use_qk_norm=use_qk_norm,
                drop_ratio=0.4667 if drop_ratio is None else float(drop_ratio),
                use_block_attnres=use_block_attnres,
                loop_upper_repeats=loop_upper_repeats,
                with_teacher_heads=with_teacher_heads,
            )
        if p in ("v2.3.1-w4-wide", "v231-w4-wide", "v2.3.1", "v231"):
            return cls.v231_w4_wide(
                use_qk_norm=use_qk_norm,
                drop_ratio=0.4667 if drop_ratio is None else float(drop_ratio),
                use_block_attnres=use_block_attnres,
                loop_upper_repeats=loop_upper_repeats,
                with_teacher_heads=with_teacher_heads,
            )
        if p in ("v2.3.1-polish", "v231-polish", "v2.3.1-w4-wide-polish", "v231-w4-wide-polish"):
            return cls.v231_polish(
                use_qk_norm=use_qk_norm,
                drop_ratio=0.4667 if drop_ratio is None else float(drop_ratio),
                use_block_attnres=use_block_attnres,
                loop_upper_repeats=loop_upper_repeats,
                with_teacher_heads=with_teacher_heads,
            )
        raise ValueError(
            f"Unknown encoder_v2 arch preset {preset!r}; expected one of {ARCH_PRESET_NAMES}"
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mrl_dims"] = list(self.mrl_dims)
        d["acoustic_mrl_dims"] = list(self.acoustic_mrl_dims)
        if self.diff_lambda_bounds is not None:
            d["diff_lambda_bounds"] = [float(self.diff_lambda_bounds[0]), float(self.diff_lambda_bounds[1])]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> EncoderV2BaseConfig:
        d = dict(data)
        if "mrl_dims" in d:
            d["mrl_dims"] = tuple(int(x) for x in d["mrl_dims"])
        if "acoustic_mrl_dims" in d:
            d["acoustic_mrl_dims"] = tuple(int(x) for x in d["acoustic_mrl_dims"])
        if d.get("diff_lambda_bounds") is not None:
            b = d["diff_lambda_bounds"]
            d["diff_lambda_bounds"] = (float(b[0]), float(b[1]))
        return cls(**d)


class EncoderV2Base(nn.Module):
    """Wave 3 production `encoder_v2` `base` foundation audio encoder (`#550`)."""

    BASE_ACOUSTIC_HEAD_FAMILIES: tuple[str, ...] = ("stream", "gate", "mulan", "clap2", "mert", "dynamics")
    ACOUSTIC_HEAD_FAMILIES: tuple[str, ...] = (
        "stream",
        "gate",
        "mulan",
        "clap2",
        "clap2_l",
        "mert",
        "dynamics",
    )

    def __init__(self, cfg: EncoderV2BaseConfig | None = None):
        super().__init__()
        self.cfg = cfg or EncoderV2BaseConfig.base()
        c = self.cfg
        self.drop_ratio = float(c.drop_ratio)
        self.grad_checkpoint: bool = bool(c.grad_checkpoint)
        self.grad_checkpoint_every: int = max(1, int(c.grad_checkpoint_every))
        self.grad_checkpoint_early: bool = bool(c.grad_checkpoint_early)
        self.mxu_align_tokens: int = max(0, int(c.mxu_align_tokens))
        self._stage2_frozen_trunk: bool = False
        self._stage2_unfrozen_blocks: int = 0
        self._stage2_unfrozen_block_indices: tuple[int, ...] = ()

        # 1. Zero-parameter stateless external-STFT frontend
        self.frontend = StereoMultiResFrontend(
            sample_rate=c.sample_rate,
            hop_length=c.hop_length,
            n_fft=c.n_fft,
            n_mels_mid=c.n_mels_mid,
            n_mels_side=c.n_mels_side,
            n_cqt_bins=c.n_cqt_bins,
            n_energy_feats=c.n_energy_feats,
            contiguous_energy_bands=c.contiguous_energy_bands,
        )
        if c.stem_type == "mxu_patch":
            self.stem: nn.Module = MXUPatchAudioStem(
                n_mels_mid=c.n_mels_mid,
                n_mels_side=c.n_mels_side,
                n_cqt_bins=c.n_cqt_bins,
                n_energy_feats=c.n_energy_feats,
                d_model=c.d_model,
                stem_ffn_dim=c.stem_ffn_dim,
                dropout=c.dropout,
            )
        else:
            self.stem = FreqTimeConv2dStem(
                n_mels_mid=c.n_mels_mid,
                n_mels_side=c.n_mels_side,
                n_cqt_bins=c.n_cqt_bins,
                n_energy_feats=c.n_energy_feats,
                c2d=c.stem_c2d,
                c_aux=c.stem_c_aux,
                d_model=c.d_model,
            )

        cos, sin = _build_rope_cache(c.max_seq_len, c.d_model // c.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos_bf16", cos.to(torch.bfloat16), persistent=False)
        self.register_buffer("rope_sin_bf16", sin.to(torch.bfloat16), persistent=False)

        # 2. Early local ConvNeXt1D blocks (full unmasked sequence prior to AudioMAE drop)
        self.early_layers = nn.ModuleList([
            ConvNeXt1DBlock(c.d_model, c.early_ffn_dim, kernel_size=c.conv_kernel, dropout=c.dropout)
            for _ in range(int(c.n_early_layers))
        ])

        # 3. Upper Pure RoPE DIFF V2 Transformer stack (+ #580 modular hooks + Audit #6 LayerScale/DropPath)
        n_u = int(c.n_layers)
        dp_rates = [
            float(c.drop_path_rate) * (li / max(n_u - 1, 1)) if float(c.drop_path_rate) > 0.0 else 0.0
            for li in range(n_u)
        ]
        self.layers = nn.ModuleList([
            PureRoPEDiffV2Block(
                c.d_model,
                c.n_heads,
                c.ffn_dim,
                c.dropout,
                n_kv_heads=c.n_kv_heads,
                use_qk_norm=c.use_qk_norm,
                use_subln=c.use_subln,
                attn_impl=c.attn_impl,
                lambda_bounds=c.diff_lambda_bounds,
                layer_scale_init=c.layer_scale_init,
                drop_path=dp_rates[li],
                use_esc=(bool(c.use_esc) and li >= int(c.esc_start_layer)),
            )
            for li in range(n_u)
        ])

        # #580 Hook: optional per-loop LoRA specialization when loop_upper_repeats > 1
        if int(c.loop_upper_repeats) > 1:
            self.loop_adapters = nn.ModuleList([
                LoopStepLoRAAdapter(c.d_model, rank=c.loop_lora_rank)
                for _ in range(int(c.loop_upper_repeats))
            ])
        else:
            self.loop_adapters = nn.ModuleList()

        # #580 Hook: optional Block AttnRes gates across upper-stack blocks
        self.use_block_attnres = bool(c.use_block_attnres)
        self.attnres_block_size = int(c.attnres_block_size)
        if self.use_block_attnres:
            eff_u = c.effective_upper_layers
            n_gates = max(1, (eff_u - 1) // self.attnres_block_size)
            self.attnres_gates = nn.ModuleList([BlockAttnResGate(c.d_model) for _ in range(n_gates)])
        else:
            self.attnres_gates = nn.ModuleList()

        # 4. Per-head-family RMSNorm & PerHeadLayerWeighting (acoustic heads only; CF lives in cf_branch)
        self._acoustic_head_families: tuple[str, ...] = (
            self.ACOUSTIC_HEAD_FAMILIES if c.use_clap2_l_head else self.BASE_ACOUSTIC_HEAD_FAMILIES
        )
        self.head_norms = nn.ModuleDict({k: RMSNorm(c.d_model) for k in self._acoustic_head_families})
        n_tot = c.total_backbone_layers
        self.use_layer_weighting = bool(c.use_layer_weighting)
        if self.use_layer_weighting:
            self.layer_weights = nn.ModuleDict({
                k: PerHeadLayerWeighting(n_tot) for k in self._acoustic_head_families
            })
        else:
            self.layer_weights = nn.ModuleDict()

        # 5. Multi-query / per-stem cross-attention readout
        self.stream_cross_attn = MultiQueryStemCrossAttention(
            c.d_model,
            n_queries=c.n_streams,
            n_heads=c.readout_heads,
            dropout=c.dropout,
            use_qk_norm=c.cross_attn_qk_norm,
        )
        self.stream_projs = nn.ModuleList([
            nn.Sequential(RMSNorm(c.d_model), nn.Linear(c.d_model, c.compact_dim))
            for _ in range(c.n_streams)
        ])

        self.gate_cross_attn = MultiQueryStemCrossAttention(
            c.d_model,
            n_queries=4,
            n_heads=c.readout_heads,
            dropout=c.dropout,
            use_qk_norm=c.cross_attn_qk_norm,
        )
        self.stem_id_emb = nn.Parameter(torch.randn(4, c.d_model) * 0.02)
        self.stem_gate_head = nn.Sequential(
            RMSNorm(c.d_model + 4),
            nn.Linear(c.d_model + 4, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, 1),
        )

        # 6. Dedicated attentive stats pooling + promoted `#573` acoustic serving heads
        self.pool_mulan = AttentiveStatsPool(c.d_model)
        self.pool_clap2 = AttentiveStatsPool(c.d_model)
        self.pool_mert = AttentiveStatsPool(c.d_model)
        self.pool_dynamics = AttentiveStatsPool(c.d_model)
        if c.use_clap2_l_head:
            self.pool_clap2_l: AttentiveStatsPool | None = AttentiveStatsPool(c.d_model)
            clap2_l_mid = max(512, c.d_model)
            self.clap2_l_head: nn.Module | None = nn.Sequential(
                RMSNorm(2 * c.d_model),
                nn.Linear(2 * c.d_model, clap2_l_mid),
                nn.SiLU(),
                nn.Linear(clap2_l_mid, c.clap2_l_dim),
            )
        else:
            self.pool_clap2_l = None
            self.clap2_l_head = None

        self.mulan_head = nn.Sequential(
            RMSNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.mulan_dim),
        )
        clap2_mid = max(256, c.d_model // 2)
        self.clap2_head = nn.Sequential(
            RMSNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, clap2_mid),
            nn.SiLU(),
            nn.Linear(clap2_mid, c.clap2_dim),
        )
        mert_mid = max(256, c.d_model // 2)
        self.mert_head = nn.Sequential(
            RMSNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, mert_mid),
            nn.SiLU(),
            nn.Linear(mert_mid, c.mert_dim),
        )

        self.dynamics_head = nn.Sequential(
            RMSNorm(2 * c.d_model + 8),
            nn.Linear(2 * c.d_model + 8, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, c.dynamics_dim),
        )
        self.trajectory_delta = nn.Sequential(
            RMSNorm(2 * c.d_model + c.trajectory_dim),
            nn.Linear(2 * c.d_model + c.trajectory_dim, c.d_model // 4),
            nn.SiLU(),
            nn.Linear(c.d_model // 4, c.trajectory_dim),
        )
        if not c.use_trajectory_delta:
            # Zero-init output projection when unsupervised while keeping exact state_dict keys for v2.1/v2.2 compat
            out_lin = self.trajectory_delta[-1]
            if isinstance(out_lin, nn.Linear):
                nn.init.zeros_(out_lin.weight)
                if out_lin.bias is not None:
                    nn.init.zeros_(out_lin.bias)

        # 6b. Optional `v2.2` compact Acoustic MRL-64/128/256 coarse retrieval head (frozen in Stage-2)
        if c.with_acoustic_mrl_head:
            ac_in = c.mulan_dim + c.clap2_dim + c.mert_dim + c.n_streams * c.compact_dim
            ac_hid = min(512, max(128, c.d_model))
            self.acoustic_mrl_head: nn.Module | None = nn.Sequential(
                RMSNorm(ac_in),
                nn.Linear(ac_in, ac_hid),
                nn.SiLU(),
                nn.Linear(ac_hid, c.acoustic_mrl_dim),
            )
        else:
            self.acoustic_mrl_head = None

        # 7. Dedicated Non-Forgetting Stage-2 CF Branch (legacy v2.1 or v2.2 gated multi-layer side-adapter)
        use_cf_group_norm = bool(c.cf_side_adapter if c.cf_per_group_norm is None else c.cf_per_group_norm)
        if c.cf_side_adapter:
            self.cf_branch: Stage2NonForgettingCFBranch | Stage2GatedCFSideAdapter = Stage2GatedCFSideAdapter(
                d_model=c.d_model,
                n_total_layers=n_tot,
                n_streams=c.n_streams,
                compact_dim=c.compact_dim,
                mulan_dim=c.mulan_dim,
                clap2_dim=c.clap2_dim,
                mert_dim=c.mert_dim,
                cf_dim=c.cf_dim,
                tap_layers=c.cf_side_adapter_layers,
                side_dim=c.cf_side_adapter_dim,
                side_ffn_dim=c.cf_side_adapter_ffn_dim,
                fusion_dim=c.cf_side_adapter_fusion_dim,
                temporal_stride=c.cf_side_temporal_stride,
                dropout=c.dropout,
                with_svd_head=c.with_teacher_heads,
                svd_dim=c.svd_dim,
                per_group_norm=use_cf_group_norm,
                use_acoustic_cf_residual=c.use_acoustic_cf_residual,
            )
        else:
            if c.use_acoustic_cf_residual:
                raise ValueError(
                    "use_acoustic_cf_residual=True requires cf_side_adapter=True "
                    "(Stage2GatedCFSideAdapter); legacy Stage2NonForgettingCFBranch does not support it"
                )
            self.cf_branch = Stage2NonForgettingCFBranch(
                d_model=c.d_model,
                n_total_layers=n_tot,
                n_streams=c.n_streams,
                compact_dim=c.compact_dim,
                mulan_dim=c.mulan_dim,
                clap2_dim=c.clap2_dim,
                mert_dim=c.mert_dim,
                cf_dim=c.cf_dim,
                adapter_layers=c.cf_adapter_layers,
                adapter_rank=c.cf_adapter_rank,
                dropout=c.dropout,
                use_layer_weighting=c.use_layer_weighting,
                with_svd_head=c.with_teacher_heads,
                svd_dim=c.svd_dim,
                per_group_norm=use_cf_group_norm,
            )

        # 8. Stage-1 training-only teacher adaptor heads (NEVER in ONNX serving graph!)
        if c.with_teacher_heads:
            self.teacher_proj: TeacherDistillProjector | None = TeacherDistillProjector(
                c.compact_dim, c.n_streams, c.teacher_n_groups, c.teacher_omar_dim
            )
            self.mert_ep_alf_proj: nn.Module | None = nn.Sequential(
                RMSNorm(c.mert_dim),
                nn.Linear(c.mert_dim, c.teacher_mert_dim, bias=False),
            )
            self.mert_teacher_groups_proj: MERTTeacherProjector | None = MERTTeacherProjector(
                2 * c.d_model, n_groups=c.teacher_mert_groups, teacher_dim=c.teacher_mert_dim
            )
            self.clap2_mid_proj: nn.Module | None = nn.Sequential(
                RMSNorm(c.clap2_dim),
                nn.Linear(c.clap2_dim, c.teacher_clap2_mid_dim, bias=False),
            )
        else:
            self.teacher_proj = None
            self.mert_ep_alf_proj = None
            self.mert_teacher_groups_proj = None
            self.clap2_mid_proj = None

    @property
    def stage2_frozen_trunk(self) -> bool:
        return self._stage2_frozen_trunk

    @property
    def stage2_unfrozen_blocks(self) -> int:
        return int(self._stage2_unfrozen_blocks)

    @property
    def stage2_unfrozen_block_indices(self) -> tuple[int, ...]:
        return self._stage2_unfrozen_block_indices

    @property
    def stage2_mode_active(self) -> bool:
        """True in either frozen-trunk Stage-2 or unfrozen-top-trunk Stage-2 mode."""
        return bool(self._stage2_frozen_trunk or self._stage2_unfrozen_blocks > 0)

    @property
    def token_drop_ratio(self) -> float:
        return float(self.drop_ratio)

    def set_drop_ratio(self, ratio: float) -> None:
        """Dynamically adjust training token-drop ratio (e.g., 0.45 -> 0.0 for final 15% unmasked tail)."""
        r = float(ratio)
        if not (0.0 <= r < 1.0):
            raise ValueError(f"drop_ratio must be in [0.0, 1.0), got {ratio}")
        self.drop_ratio = r

    set_token_drop_ratio = set_drop_ratio

    def set_grad_checkpoint(
        self,
        enabled: bool,
        *,
        every: int | None = None,
        checkpoint_early: bool | None = None,
    ) -> None:
        """Enable or disable activation checkpointing (optionally selective every `k`-th upper block)."""
        self.grad_checkpoint = bool(enabled)
        self.cfg.grad_checkpoint = bool(enabled)
        if every is not None:
            ev = int(every)
            if ev < 1:
                raise ValueError(f"grad_checkpoint_every must be >= 1, got {every}")
            self.grad_checkpoint_every = ev
            self.cfg.grad_checkpoint_every = ev
        if checkpoint_early is not None:
            self.grad_checkpoint_early = bool(checkpoint_early)
            self.cfg.grad_checkpoint_early = bool(checkpoint_early)

    def set_mxu_align_tokens(self, align_to: int) -> None:
        """Set optional token-drop alignment multiple (e.g. `128` for TPU MXU-128; `0` disables)."""
        val = int(align_to)
        if val < 0:
            raise ValueError(f"mxu_align_tokens must be >= 0, got {align_to}")
        self.mxu_align_tokens = val
        self.cfg.mxu_align_tokens = val

    @property
    def trajectory_delta_enabled(self) -> bool:
        """Whether the residual `trajectory_delta` MLP is active during serving."""
        return bool(self.cfg.use_trajectory_delta)

    def set_trajectory_delta_enabled(self, enabled: bool) -> None:
        """Enable or disable the residual `trajectory_delta` MLP (unified onto `self.cfg.use_trajectory_delta`)."""
        self.cfg.use_trajectory_delta = bool(enabled)

    def is_trajectory_delta_untrained(self, *, atol: float = 1e-6) -> bool:
        """Detect whether `trajectory_delta` is disabled/untrained (disabled cfg, zeroed out_lin, or RMSNorm == 1.0)."""
        if not self.cfg.use_trajectory_delta:
            return True
        out_lin = self.trajectory_delta[-1]
        if isinstance(out_lin, nn.Linear):
            with torch.no_grad():
                w_max = float(out_lin.weight.detach().float().abs().max().item())
                b_max = float(out_lin.bias.detach().float().abs().max().item()) if out_lin.bias is not None else 0.0
                if max(w_max, b_max) <= float(atol):
                    return True
        norm_mod = self.trajectory_delta[0]
        w = getattr(norm_mod, "weight", None)
        if not isinstance(w, torch.Tensor):
            return False
        with torch.no_grad():
            return bool(float((w.detach().float() - 1.0).abs().max().item()) <= float(atol))

    def disable_trajectory_delta(self) -> None:
        """Disable `trajectory_delta` residual noise injection and zero its output projection."""
        self.cfg.use_trajectory_delta = False
        out_lin = self.trajectory_delta[-1]
        if isinstance(out_lin, nn.Linear):
            with torch.no_grad():
                out_lin.weight.zero_()
                if out_lin.bias is not None:
                    out_lin.bias.zero_()

    def _stage1_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [
            self.frontend,
            self.stem,
            self.early_layers,
            self.layers,
            self.loop_adapters,
            self.attnres_gates,
            self.head_norms,
            self.layer_weights,
            self.stream_cross_attn,
            self.stream_projs,
            self.gate_cross_attn,
            self.stem_gate_head,
            self.pool_mulan,
            self.pool_clap2,
            self.pool_mert,
            self.pool_dynamics,
            self.mulan_head,
            self.clap2_head,
            self.mert_head,
            self.dynamics_head,
            self.trajectory_delta,
        ]
        for opt in (
            self.pool_clap2_l,
            self.clap2_l_head,
            self.acoustic_mrl_head,
            self.teacher_proj,
            self.mert_ep_alf_proj,
            self.mert_teacher_groups_proj,
            self.clap2_mid_proj,
        ):
            if opt is not None:
                mods.append(opt)
        return mods

    def enter_stage2_frozen_trunk(self) -> None:
        """Freeze 100% of Stage-1 trunk + acoustic heads; unfreeze ONLY `self.cf_branch`."""
        self._stage2_frozen_trunk = True
        self._stage2_unfrozen_blocks = 0
        self._stage2_unfrozen_block_indices = ()
        self.drop_ratio = 0.0
        for p in self.parameters():
            p.requires_grad = False
        for m in self._stage1_modules():
            m.eval()
        for p in self.cf_branch.parameters():
            p.requires_grad = True
        self.cf_branch.train()

    def enter_stage2_unfrozen_trunk(self, unfreeze_blocks: int = 0) -> tuple[int, ...]:
        """Configure Stage-2 training with top `N` transformer blocks unfrozen (`0` = frozen, `-1` = all).

        Keeps frontend, stem, early ConvNeXt layers, frozen lower transformer blocks, and acoustic
        head projection weights frozen in `.eval()`, while enabling gradients on the top `k` blocks
        in `self.layers` and on `self.cf_branch`.
        """
        n_req = int(unfreeze_blocks)
        if n_req < -1:
            raise ValueError(f"unfreeze_blocks must be >= -1, got {unfreeze_blocks}")
        if n_req == 0:
            self.enter_stage2_frozen_trunk()
            return ()

        n_layers = len(self.layers)
        if n_layers == 0:
            self.enter_stage2_frozen_trunk()
            return ()

        k = n_layers if n_req == -1 else min(n_req, n_layers)
        start_idx = n_layers - k
        unfrozen = tuple(range(start_idx, n_layers))

        self._stage2_frozen_trunk = False
        self._stage2_unfrozen_blocks = k
        self._stage2_unfrozen_block_indices = unfrozen
        self.drop_ratio = 0.0

        for p in self.parameters():
            p.requires_grad = False
        for m in self._stage1_modules():
            m.eval()

        for idx in unfrozen:
            blk = self.layers[idx]
            for p in blk.parameters():
                p.requires_grad = True
            blk.train()

        for p in self.cf_branch.parameters():
            p.requires_grad = True
        self.cf_branch.train()
        return unfrozen

    def exit_stage2_frozen_trunk(self) -> None:
        """Restore full-model trainability (Stage-1 / end-to-end)."""
        self._stage2_frozen_trunk = False
        self._stage2_unfrozen_blocks = 0
        self._stage2_unfrozen_block_indices = ()
        for p in self.parameters():
            p.requires_grad = True

    def stage2_trainable_parameters(self) -> list[nn.Parameter]:
        """Return trainable Stage-2 parameters (`cf_branch` + any unfrozen top trunk blocks)."""
        if self._stage2_unfrozen_blocks > 0:
            return [p for p in self.parameters() if p.requires_grad]
        return [p for p in self.cf_branch.parameters() if p.requires_grad]

    def train(self, mode: bool = True) -> EncoderV2Base:
        """Keep frozen Stage-1 modules strictly in `.eval()` during Stage-2 (frozen or top-unfrozen)."""
        super().train(mode)
        if self._stage2_frozen_trunk:
            for m in self._stage1_modules():
                m.eval()
            self.cf_branch.train(mode)
        elif self._stage2_unfrozen_blocks > 0:
            for m in self._stage1_modules():
                m.eval()
            for idx in self._stage2_unfrozen_block_indices:
                self.layers[idx].train(mode)
            self.cf_branch.train(mode)
        return self

    def _segment_reshape(self, x: torch.Tensor, k: int) -> torch.Tensor:
        B, T, D = x.shape
        rem = T % k
        if rem != 0:
            pad_n = k - rem
            tail = x[:, -1:, :].expand(B, pad_n, D)
            x = torch.cat([x, tail], dim=1)
            T = T + pad_n
        return x.reshape(B, k, T // k, D)

    def _segment_pack_with_mask(
        self,
        x: torch.Tensor,
        k: int,
        *,
        active_pos_ids: torch.Tensor | None = None,
        orig_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Pack `(B, T_cur, D)` into `(B, K, W_max, D)` with exact `active_pos_ids // seg_w == k` mask (Audit2 P0-5)."""
        B, T_cur, D = x.shape
        if active_pos_ids is None or orig_seq_len is None or (int(orig_seq_len) % k != 0) or (T_cur % k == 0):
            return self._segment_reshape(x, k), None
        from eigenrhythm.encoder_v2.backbone import compute_balanced_segment_quotas

        quotas = compute_balanced_segment_quotas(T_cur, k)
        w_max = max(quotas)
        seg_slices: list[torch.Tensor] = []
        mask_slices: list[torch.Tensor] = []
        off = 0
        for qs in quotas:
            seg_x = x[:, off : off + qs, :]
            if qs < w_max:
                pad_n = w_max - qs
                seg_x = torch.cat([seg_x, x.new_zeros((B, pad_n, D))], dim=1)
                m_s = torch.cat(
                    [
                        torch.ones((B, qs), device=x.device, dtype=torch.bool),
                        torch.zeros((B, pad_n), device=x.device, dtype=torch.bool),
                    ],
                    dim=1,
                )
            else:
                m_s = torch.ones((B, qs), device=x.device, dtype=torch.bool)
            seg_slices.append(seg_x)
            mask_slices.append(m_s)
            off += qs
        return torch.stack(seg_slices, dim=1), torch.stack(mask_slices, dim=1)

    def _run_upper_stack(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor | None,
        *,
        x_0_norm: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        c = self.cfg
        upper_outs: list[torch.Tensor] = []
        block_states: list[torch.Tensor] = [h]
        step_idx = 0
        use_ckpt = (
            self.grad_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and not self._stage2_frozen_trunk
            and not torch.onnx.is_in_onnx_export()
        )
        ckpt_every = max(1, int(self.grad_checkpoint_every))

        def _apply_step(blk: nn.Module, cur: torch.Tensor, *, block_idx: int) -> torch.Tensor:
            nonlocal step_idx
            if self.use_block_attnres and step_idx > 0 and (step_idx % self.attnres_block_size == 0):
                gate_idx = min(len(self.attnres_gates) - 1, (step_idx // self.attnres_block_size) - 1)
                cur = self.attnres_gates[gate_idx](cur, block_states)
            can_ckpt_blk = (
                self._stage2_unfrozen_blocks == 0
                or block_idx in self._stage2_unfrozen_block_indices
            )
            use_blk_esc = (x_0_norm is not None) and bool(getattr(blk, "use_esc", False))
            if use_ckpt and can_ckpt_blk and (step_idx % ckpt_every == 0):
                if use_blk_esc:
                    cur = _grad_checkpoint(blk, cur, cos, sin, pos_ids, None, x_0_norm, use_reentrant=False)
                elif pos_ids is None:
                    cur = _grad_checkpoint(blk, cur, cos, sin, use_reentrant=False)
                else:
                    cur = _grad_checkpoint(blk, cur, cos, sin, pos_ids, use_reentrant=False)
            else:
                if use_blk_esc:
                    cur = blk(cur, cos, sin, pos_ids=pos_ids, x_0_norm=x_0_norm)
                else:
                    cur = blk(cur, cos, sin, pos_ids=pos_ids)
            if self.use_block_attnres and ((step_idx + 1) % self.attnres_block_size == 0):
                block_states.append(cur)
            step_idx += 1
            return cur

        if int(c.loop_upper_repeats) <= 1:
            for li, blk in enumerate(self.layers):
                h = _apply_step(blk, h, block_idx=li)
                upper_outs.append(h)
            return upper_outs

        n_entry = int(c.loop_entry_layers)
        n_exit = int(c.loop_exit_layers)
        n_layers = len(self.layers)
        entry_end = n_entry
        exit_start = n_layers - n_exit

        for li in range(entry_end):
            h = _apply_step(self.layers[li], h, block_idx=li)
            upper_outs.append(h)

        for rep in range(int(c.loop_upper_repeats)):
            adapter = self.loop_adapters[rep]
            for li in range(entry_end, exit_start):
                h = _apply_step(self.layers[li], h, block_idx=li)
                h = adapter(h)
                upper_outs.append(h)

        for li in range(exit_start, n_layers):
            h = _apply_step(self.layers[li], h, block_idx=li)
            upper_outs.append(h)

        return upper_outs

    def _forward_acoustic_trunk(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        *,
        return_teacher: bool = False,
        pos_ids: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        c = self.cfg
        K = c.temporal_k

        h = self.stem(feats)  # (B, T_seq, d_model)
        B, T_seq, _ = h.shape
        x_0_norm = _parameter_free_rmsnorm(h) if bool(c.use_esc) else None

        if T_seq <= self.rope_cos.shape[2]:
            if (not c.rope_fp32) and h.dtype == torch.bfloat16 and not torch.onnx.is_in_onnx_export():
                cos, sin = self.rope_cos_bf16, self.rope_sin_bf16
            else:
                cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(T_seq, c.d_model // c.n_heads)
            rope_dt = torch.float32 if c.rope_fp32 else h.dtype
            cos, sin = cos.to(h.device, rope_dt), sin.to(h.device, rope_dt)

        # 1. Early local ConvNeXt1D blocks on full unmasked sequence
        use_early_ckpt = (
            self.grad_checkpoint
            and self.grad_checkpoint_early
            and self.training
            and torch.is_grad_enabled()
            and not self._stage2_frozen_trunk
            and self._stage2_unfrozen_blocks == 0
            and not torch.onnx.is_in_onnx_export()
        )
        early_outs: list[torch.Tensor] = []
        for eblk in self.early_layers:
            if use_early_ckpt:
                h = _grad_checkpoint(eblk, h, use_reentrant=False)
            else:
                h = eblk(h)
            early_outs.append(h)

        # 2. Optional AudioMAE stratified (or MXU-128 aligned) token dropping before upper DIFF V2 stack
        active_pos_ids: torch.Tensor | None = None
        if not torch.onnx.is_in_onnx_export():
            if pos_ids is not None:
                active_pos_ids = pos_ids.to(device=h.device, dtype=torch.long)
            elif (
                self.training
                and not self._stage2_frozen_trunk
                and self._stage2_unfrozen_blocks == 0
                and self.drop_ratio > 0.0
            ):
                active_pos_ids = sample_token_drop_indices(
                    B,
                    T_seq,
                    self.drop_ratio,
                    n_segments=K if c.stratified_segment_drop else None,
                    align_to=self.mxu_align_tokens if self.mxu_align_tokens > 0 else None,
                    device=h.device,
                )

        if active_pos_ids is not None:
            h = gather_sequence_tokens(h, active_pos_ids)
            if x_0_norm is not None:
                x_0_norm = gather_sequence_tokens(x_0_norm, active_pos_ids)
            layer_outs: list[torch.Tensor] = [gather_sequence_tokens(eo, active_pos_ids) for eo in early_outs]
            # Pre-gather RoPE cos/sin ONCE for all upper layers (eliminates 48 redundant gathers/step)
            cos_upper = cos[0, 0][active_pos_ids].unsqueeze(1)
            sin_upper = sin[0, 0][active_pos_ids].unsqueeze(1)
            if (not c.rope_fp32) and cos_upper.dtype != h.dtype:
                cos_upper = cos_upper.to(dtype=h.dtype)
                sin_upper = sin_upper.to(dtype=h.dtype)
            upper_pos_ids: torch.Tensor | None = None
        else:
            layer_outs = list(early_outs)
            cos_upper = cos[:, :, :T_seq, :]
            sin_upper = sin[:, :, :T_seq, :]
            if (not c.rope_fp32) and cos_upper.dtype != h.dtype:
                cos_upper = cos_upper.to(dtype=h.dtype)
                sin_upper = sin_upper.to(dtype=h.dtype)
            upper_pos_ids = None

        # 3. Upper DIFF V2 stack (with optional Block AttnRes, ESC, & looped core)
        upper_outs = self._run_upper_stack(h, cos_upper, sin_upper, upper_pos_ids, x_0_norm=x_0_norm)
        layer_outs.extend(upper_outs)
        return self._finish_acoustic_trunk_from_layers(
            layer_outs,
            aux_stats,
            return_teacher=return_teacher,
            active_pos_ids=active_pos_ids,
            orig_seq_len=T_seq,
        )

    def _finish_acoustic_trunk_from_layers(
        self,
        layer_outs: list[torch.Tensor],
        aux_stats: torch.Tensor,
        *,
        return_teacher: bool = False,
        active_pos_ids: torch.Tensor | None = None,
        orig_seq_len: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        c = self.cfg
        K = c.temporal_k
        last_hidden = layer_outs[-1]

        # 4. Per-head learned layer weighting + dedicated head norms
        # Fused 2D `mm` over contiguous `(L_tot, B*T*D)` computes all active head combinations in ONE
        # pass (1x read of `stacked` forward + 1x write backward), eliminating 4x giant `(B, 14, T, D)`
        # backward `aten.add.Tensor` gradient accumulations (~6.5 GB HBM saved/step at B=128) with
        # zero checkpoint/state_dict changes and exact numerical parity.
        has_lw_hooks = any(
            bool(
                getattr(m, "_forward_hooks", None)
                or getattr(m, "_forward_pre_hooks", None)
                or getattr(m, "_backward_hooks", None)
                or getattr(m, "_backward_pre_hooks", None)
            )
            for m in self.layer_weights.values()
        )
        if self.use_layer_weighting and bool(c.fused_layer_weighting) and not has_lw_hooks:
            stacked_l = torch.stack(layer_outs, dim=0)  # contiguous (L_tot, B, T_cur, D)
            L_tot = stacked_l.shape[0]
            B_s, T_s, D_s = stacked_l.shape[1], stacked_l.shape[2], stacked_l.shape[3]
            stacked_2d = stacked_l.reshape(L_tot, B_s * T_s * D_s)
            # Run `torch.mm` with autocast disabled so exact `stacked_2d.dtype` is always preserved
            # (prevents silent fp32 -> fp16 downcast under fp16 autocast while keeping bf16 in bf16).
            mm_dev = amp_device_type(stacked_2d)
            has_clap2_l = self.pool_clap2_l is not None
            if bool(c.isolate_dynamics_trunk):
                main_names = (
                    ("stream", "gate", "mulan", "clap2", "clap2_l", "mert")
                    if has_clap2_l
                    else ("stream", "gate", "mulan", "clap2", "mert")
                )
                w_main = torch.stack(
                    [F.softmax(self.layer_weights[k].logits.float(), dim=0) for k in main_names],
                    dim=0,
                ).to(dtype=stacked_2d.dtype)
                with torch.amp.autocast(device_type=mm_dev, enabled=False):
                    h_main = torch.mm(w_main, stacked_2d).view(len(main_names), B_s, T_s, D_s)
                h_stream = self.head_norms["stream"](h_main[0])
                h_gate = self.head_norms["gate"](h_main[1])
                h_mulan = self.head_norms["mulan"](h_main[2])
                h_clap2 = self.head_norms["clap2"](h_main[3])
                if has_clap2_l:
                    h_clap2_l: torch.Tensor | None = self.head_norms["clap2_l"](h_main[4])
                    h_mert = self.head_norms["mert"](h_main[5])
                else:
                    h_clap2_l = None
                    h_mert = self.head_norms["mert"](h_main[4])
                w_dyn = F.softmax(self.layer_weights["dynamics"].logits.float(), dim=0).to(dtype=stacked_2d.dtype)
                with torch.amp.autocast(device_type=mm_dev, enabled=False):
                    h_dyn_in = torch.mm(w_dyn.unsqueeze(0), stacked_2d.detach()).view(B_s, T_s, D_s)
                h_dyn = self.head_norms["dynamics"](h_dyn_in)
            else:
                all_names = self._acoustic_head_families
                w_all = torch.stack(
                    [F.softmax(self.layer_weights[k].logits.float(), dim=0) for k in all_names],
                    dim=0,
                ).to(dtype=stacked_2d.dtype)
                with torch.amp.autocast(device_type=mm_dev, enabled=False):
                    h_all = torch.mm(w_all, stacked_2d).view(len(all_names), B_s, T_s, D_s)
                h_stream = self.head_norms["stream"](h_all[0])
                h_gate = self.head_norms["gate"](h_all[1])
                h_mulan = self.head_norms["mulan"](h_all[2])
                h_clap2 = self.head_norms["clap2"](h_all[3])
                if has_clap2_l:
                    h_clap2_l = self.head_norms["clap2_l"](h_all[4])
                    h_mert = self.head_norms["mert"](h_all[5])
                    h_dyn = self.head_norms["dynamics"](h_all[6])
                else:
                    h_clap2_l = None
                    h_mert = self.head_norms["mert"](h_all[4])
                    h_dyn = self.head_norms["dynamics"](h_all[5])
            # Zero-copy view for optional downstream CF branch (unused when include_cf=False)
            stacked = stacked_l.transpose(0, 1)
        else:
            stacked = torch.stack(layer_outs, dim=1)  # (B, L_tot, T_cur, D)

            def _select_head(name: str, *, detach_trunk: bool = False) -> torch.Tensor:
                st = stacked.detach() if detach_trunk else stacked
                lh = last_hidden.detach() if detach_trunk else last_hidden
                if self.use_layer_weighting:
                    return self.head_norms[name](self.layer_weights[name](st))
                return self.head_norms[name](lh)

            h_stream = _select_head("stream")
            h_gate = _select_head("gate")
            h_mulan = _select_head("mulan")
            h_clap2 = _select_head("clap2")
            h_clap2_l = _select_head("clap2_l") if self.pool_clap2_l is not None else None
            h_mert = _select_head("mert")
            # In v2.2 (`isolate_dynamics_trunk=True`), dynamics_16 reads detached trunk states + aux_stats
            # so mix_db supervision stays honest without pushing loudness gradients into upper_0..upper_11.
            h_dyn = _select_head("dynamics", detach_trunk=bool(c.isolate_dynamics_trunk))

        # 5. Multi-query / per-stem cross-attention readout (exact segment mask under MXU-128 drop, Audit2 P0-5)
        h_stream_seg, seg_vm = self._segment_pack_with_mask(
            h_stream, K, active_pos_ids=active_pos_ids, orig_seq_len=orig_seq_len
        )
        stream_h = self.stream_cross_attn(h_stream_seg, seg_valid_mask=seg_vm)  # (B, 5, K, D)
        stream_raw = torch.stack([proj(stream_h[:, s]) for s, proj in enumerate(self.stream_projs)], dim=1)
        stream_compact = F.normalize(stream_raw, dim=-1)  # (B, 5, K, 256)

        aux_seg = self._segment_reshape(aux_stats, K).mean(dim=2)
        aux_global = torch.cat([aux_stats.mean(dim=1), aux_stats.amax(dim=1)], dim=-1)

        h_gate_seg, gate_vm = self._segment_pack_with_mask(
            h_gate, K, active_pos_ids=active_pos_ids, orig_seq_len=orig_seq_len
        )
        gate_base = self.gate_cross_attn(h_gate_seg, seg_valid_mask=gate_vm)
        stems_gate_h = gate_base + self.stem_id_emb.to(dtype=gate_base.dtype).view(1, 4, 1, -1)
        aux_seg_rel = torch.cat(
            [aux_seg[:, :, 0:1] - aux_seg[:, :, 0:1].mean(dim=1, keepdim=True), aux_seg[:, :, 1:]],
            dim=-1,
        )
        aux_k_exp = aux_seg_rel.unsqueeze(1).expand(-1, 4, -1, -1)
        gate_in = torch.cat([stems_gate_h, aux_k_exp], dim=-1)
        stem_active_logits = self.stem_gate_head(gate_in).squeeze(-1).transpose(1, 2).contiguous()  # (B, K, 4)
        stem_active = torch.sigmoid(stem_active_logits)
        stem_active_chunk = stem_active.mean(dim=1)  # (B, 4)

        # 6. Global acoustic serving heads
        g_mulan = self.pool_mulan(h_mulan)
        g_clap2 = self.pool_clap2(h_clap2)
        g_mert = self.pool_mert(h_mert)
        g_dyn = self.pool_dynamics(h_dyn)

        mulan_emb = F.normalize(self.mulan_head(g_mulan), dim=-1)
        clap2_emb = F.normalize(self.clap2_head(g_clap2), dim=-1)
        mert_emb = F.normalize(self.mert_head(g_mert), dim=-1)
        dynamics_16 = self.dynamics_head(torch.cat([g_dyn, aux_global], dim=-1))

        # Structural trajectory (deterministic core + bounded residual delta)
        mix_k = stream_compact[:, 0]
        adj_cos = (mix_k[:, 1:, :] * mix_k[:, :-1, :]).sum(dim=-1)
        bar_switchup = (1.0 - adj_cos).mean(dim=-1)
        section_evolution = 1.0 - (mix_k[:, 0, :] * mix_k[:, -1, :]).sum(dim=-1)
        seg_rms = aux_seg[:, :, 0]
        peak_drop_jump = F.relu(seg_rms[:, 1:] - seg_rms[:, :-1]).amax(dim=-1)
        stem_breathing = stem_active.std(dim=1, unbiased=False).mean(dim=-1)
        crest_punch = aux_seg[:, :, 1].mean(dim=-1)
        stereo_width = aux_seg[:, :, 3].mean(dim=-1)

        traj_raw = torch.stack(
            [bar_switchup, section_evolution, peak_drop_jump, stem_breathing, crest_punch, stereo_width],
            dim=-1,
        )
        if c.use_trajectory_delta:
            traj_delta = 0.25 * torch.tanh(self.trajectory_delta(torch.cat([g_dyn, traj_raw], dim=-1)))
            trajectory = traj_raw + traj_delta
        else:
            trajectory = traj_raw

        out: dict[str, torch.Tensor] = {
            "stream_compact": stream_compact,
            "stem_active_logits": stem_active_logits,
            "stem_active": stem_active,
            "stem_active_chunk": stem_active_chunk,
            "mulan_emb": mulan_emb,
            "clap2_emb": clap2_emb,
            "mert_emb": mert_emb,
            "dynamics_16": dynamics_16,
            "trajectory": trajectory,
        }
        if self.pool_clap2_l is not None and self.clap2_l_head is not None and h_clap2_l is not None:
            g_clap2_l = self.pool_clap2_l(h_clap2_l)
            out["clap2_l_emb"] = F.normalize(self.clap2_l_head(g_clap2_l), dim=-1)
        if self.acoustic_mrl_head is not None:
            # Detach all serving head inputs so MRL Gram loss never contaminates dedicated serving heads,
            # and gate silent stems out of stream_summary via stem_active before averaging.
            stream_summary = _gated_stream_summary(stream_compact.detach(), stem_active.detach())
            ac_in = torch.cat(
                [mulan_emb.detach(), clap2_emb.detach(), mert_emb.detach(), stream_summary],
                dim=-1,
            )
            out["acoustic_mrl_emb"] = F.normalize(self.acoustic_mrl_head(ac_in), dim=-1)

        if return_teacher:
            if self.teacher_proj is not None:
                t_grp, t_mean = self.teacher_proj(stream_compact)
                out["stream_teacher_groups"] = t_grp
                out["stream_teacher"] = t_mean
            if self.mert_ep_alf_proj is not None:
                out["mert_teacher_ep_alf"] = F.normalize(self.mert_ep_alf_proj(mert_emb), dim=-1)
            if self.mert_teacher_groups_proj is not None:
                out["mert_teacher_groups"] = self.mert_teacher_groups_proj(g_mert)
            if self.clap2_mid_proj is not None:
                out["clap2_mid_teacher"] = F.normalize(self.clap2_mid_proj(clap2_emb), dim=-1)

        return out, stacked, last_hidden

    def forward_frozen_prefix(
        self,
        feats: torch.Tensor,
        *,
        start_idx: int,
    ) -> torch.Tensor:
        """Run deterministic frozen prefix (`stem + early_layers + layers[:start_idx]`).

        Returns a contiguous `(B, n_frozen, T_seq, D)` tensor when `use_esc=False`, or
        `(B, 1 + n_frozen, T_seq, D)` with `x_0_norm` packed at slice `0` when `use_esc=True`,
        so GradCache Pass 3 and `#852` `ref_622b` prefix-sharing run only the unfrozen suffix
        `layers[start_idx:] + readout + cf_branch` with exact mathematical parity.
        """
        c = self.cfg
        s_idx = int(start_idx)
        if s_idx <= 0 or s_idx > len(self.layers):
            raise ValueError(f"start_idx must be in [1, {len(self.layers)}], got {s_idx}")
        if int(c.loop_upper_repeats) > 1:
            raise ValueError("forward_frozen_prefix does not support loop_upper_repeats > 1")
        if bool(self.use_block_attnres):
            raise ValueError("forward_frozen_prefix does not support use_block_attnres=True")

        h = self.stem(feats)
        x_0_norm = _parameter_free_rmsnorm(h) if bool(c.use_esc) else None
        _B, T_seq, _D = h.shape
        if T_seq <= self.rope_cos.shape[2]:
            if (not c.rope_fp32) and h.dtype == torch.bfloat16 and not torch.onnx.is_in_onnx_export():
                cos, sin = self.rope_cos_bf16, self.rope_sin_bf16
            else:
                cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(T_seq, c.d_model // c.n_heads)
            rope_dt = torch.float32 if c.rope_fp32 else h.dtype
            cos, sin = cos.to(h.device, rope_dt), sin.to(h.device, rope_dt)

        layer_outs: list[torch.Tensor] = []
        for eblk in self.early_layers:
            h = eblk(h)
            layer_outs.append(h)

        cos_upper = cos[:, :, :T_seq, :]
        sin_upper = sin[:, :, :T_seq, :]
        if (not c.rope_fp32) and cos_upper.dtype != h.dtype:
            cos_upper = cos_upper.to(dtype=h.dtype)
            sin_upper = sin_upper.to(dtype=h.dtype)

        for li in range(s_idx):
            blk = self.layers[li]
            if (x_0_norm is not None) and bool(getattr(blk, "use_esc", False)):
                h = blk(h, cos_upper, sin_upper, pos_ids=None, x_0_norm=x_0_norm)
            else:
                h = blk(h, cos_upper, sin_upper, pos_ids=None)
            layer_outs.append(h)
        if x_0_norm is not None:
            return torch.stack([x_0_norm, *layer_outs], dim=1).contiguous()
        return torch.stack(layer_outs, dim=1).contiguous()

    def forward_features_from_prefix(
        self,
        frozen_prefix_outs: torch.Tensor,
        aux_stats: torch.Tensor,
        *,
        start_idx: int,
        return_teacher: bool = False,
        include_cf: bool = True,
        x_0_norm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Finish acoustic trunk + optional CF branch from cached `forward_frozen_prefix` states."""
        c = self.cfg
        s_idx = int(start_idx)
        n_slices = int(frozen_prefix_outs.shape[1])
        expected_frozen = len(self.early_layers) + s_idx
        if bool(c.use_esc):
            if x_0_norm is None:
                if n_slices != expected_frozen + 1:
                    raise ValueError(
                        f"FAIL-CLOSED: forward_features_from_prefix with use_esc=True requires x_0_norm "
                        f"(expected {expected_frozen + 1} packed slices [x_0_norm, layers...] or explicit x_0_norm, "
                        f"got {n_slices} slices)"
                    )
                x_0_norm = frozen_prefix_outs[:, 0]
                prefix_layers = frozen_prefix_outs[:, 1:]
            else:
                if n_slices == expected_frozen + 1:
                    prefix_layers = frozen_prefix_outs[:, 1:]
                elif n_slices == expected_frozen:
                    prefix_layers = frozen_prefix_outs
                else:
                    raise ValueError(
                        f"frozen_prefix_outs has {n_slices} slices, expected {expected_frozen} "
                        f"(or {expected_frozen + 1} with packed x_0_norm)"
                    )
        else:
            if n_slices != expected_frozen:
                raise ValueError(
                    f"frozen_prefix_outs has {n_slices} layers, expected {expected_frozen} "
                    f"(early={len(self.early_layers)} + start_idx={s_idx})"
                )
            prefix_layers = frozen_prefix_outs

        n_frozen = int(prefix_layers.shape[1])
        T_seq = int(prefix_layers.shape[2])
        h = prefix_layers[:, -1]
        if T_seq <= self.rope_cos.shape[2]:
            if (not c.rope_fp32) and h.dtype == torch.bfloat16 and not torch.onnx.is_in_onnx_export():
                cos, sin = self.rope_cos_bf16, self.rope_sin_bf16
            else:
                cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(T_seq, c.d_model // c.n_heads)
            rope_dt = torch.float32 if c.rope_fp32 else h.dtype
            cos, sin = cos.to(h.device, rope_dt), sin.to(h.device, rope_dt)
        cos_upper = cos[:, :, :T_seq, :]
        sin_upper = sin[:, :, :T_seq, :]
        if (not c.rope_fp32) and cos_upper.dtype != h.dtype:
            cos_upper = cos_upper.to(dtype=h.dtype)
            sin_upper = sin_upper.to(dtype=h.dtype)

        layer_outs: list[torch.Tensor] = [prefix_layers[:, i] for i in range(n_frozen)]
        use_ckpt = (
            self.grad_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and not self._stage2_frozen_trunk
            and not torch.onnx.is_in_onnx_export()
        )
        ckpt_every = max(1, int(self.grad_checkpoint_every))
        for li in range(s_idx, len(self.layers)):
            blk = self.layers[li]
            can_ckpt = (
                self._stage2_unfrozen_blocks == 0
                or li in self._stage2_unfrozen_block_indices
            )
            use_blk_esc = (x_0_norm is not None) and bool(getattr(blk, "use_esc", False))
            if use_ckpt and can_ckpt and (li % ckpt_every == 0):
                if use_blk_esc:
                    h = _grad_checkpoint(blk, h, cos_upper, sin_upper, None, None, x_0_norm, use_reentrant=False)
                else:
                    h = _grad_checkpoint(blk, h, cos_upper, sin_upper, use_reentrant=False)
            else:
                if use_blk_esc:
                    h = blk(h, cos_upper, sin_upper, pos_ids=None, x_0_norm=x_0_norm)
                else:
                    h = blk(h, cos_upper, sin_upper, pos_ids=None)
            layer_outs.append(h)

        out, stacked, last_hidden = self._finish_acoustic_trunk_from_layers(
            layer_outs, aux_stats, return_teacher=return_teacher
        )
        if include_cf:
            cf_emb, cf_svd = self.cf_branch(
                stacked,
                last_hidden,
                stream_compact=out["stream_compact"],
                stem_active_chunk=out["stem_active_chunk"],
                stem_active=out["stem_active"],
                mulan_emb=out["mulan_emb"],
                clap2_emb=out["clap2_emb"],
                mert_emb=out["mert_emb"],
                detach_trunk=self._stage2_frozen_trunk,
                return_svd=return_teacher,
            )
            out["cf_emb"] = cf_emb
            if cf_svd is not None:
                out["cf_svd"] = cf_svd
        return out

    def forward_features(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        *,
        return_teacher: bool = False,
        pos_ids: torch.Tensor | None = None,
        include_cf: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Forward pass from precomputed STFT features `(B, 240, T_f)` + `aux_stats (B, T_f, 4)`."""
        if self._stage2_frozen_trunk and not torch.onnx.is_in_onnx_export():
            with torch.no_grad():
                out, stacked, last_hidden = self._forward_acoustic_trunk(
                    feats, aux_stats, return_teacher=return_teacher, pos_ids=pos_ids
                )
        else:
            out, stacked, last_hidden = self._forward_acoustic_trunk(
                feats, aux_stats, return_teacher=return_teacher, pos_ids=pos_ids
            )

        if include_cf:
            cf_emb, cf_svd = self.cf_branch(
                stacked,
                last_hidden,
                stream_compact=out["stream_compact"],
                stem_active_chunk=out["stem_active_chunk"],
                stem_active=out["stem_active"],
                mulan_emb=out["mulan_emb"],
                clap2_emb=out["clap2_emb"],
                mert_emb=out["mert_emb"],
                detach_trunk=self._stage2_frozen_trunk,
                return_svd=return_teacher,
            )
            out["cf_emb"] = cf_emb
            if cf_svd is not None:
                out["cf_svd"] = cf_svd
        return out

    @torch.no_grad()
    def extract_frozen_cf_inputs(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run the frozen acoustic trunk ONCE in eval mode and return compact inputs for `cf_branch`.

        Guarantees exact mathematical parity with live `forward_features(..., include_cf=True)`
        when passed to `forward_cf_from_frozen_features(...)` while eliminating 100% of trunk
        compute during Stage-2 optimization.
        """
        was_train = self.training
        prev_drop = self.drop_ratio
        self.eval()
        self.set_drop_ratio(0.0)
        try:
            out, stacked, last_hidden = self._forward_acoustic_trunk(
                feats, aux_stats, return_teacher=False, pos_ids=None
            )
        finally:
            self.set_drop_ratio(prev_drop)
            if was_train:
                self.train()

        B = int(out["mulan_emb"].shape[0])
        if isinstance(self.cf_branch, Stage2GatedCFSideAdapter):
            stream_summary = _gated_stream_summary(out["stream_compact"], out["stem_active"]).detach()
        else:
            stream_summary = out["stream_compact"].mean(dim=2).reshape(B, -1).detach()
        frozen: dict[str, torch.Tensor] = {
            "stream_summary": stream_summary,
            "stem_active_chunk": out["stem_active_chunk"].detach(),
            "mulan_emb": out["mulan_emb"].detach(),
            "clap2_emb": out["clap2_emb"].detach(),
            "mert_emb": out["mert_emb"].detach(),
        }
        if isinstance(self.cf_branch, Stage2GatedCFSideAdapter):
            frozen["cf_tapped"] = self.cf_branch.pool_tapped_states(stacked).detach()
        else:
            frozen["stacked_layers"] = stacked.detach()
            frozen["last_hidden"] = last_hidden.detach()
        return frozen

    def forward_cf_from_frozen_features(
        self,
        frozen_feats: dict[str, torch.Tensor],
        *,
        return_svd: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run ONLY `self.cf_branch` from cached frozen trunk features (ZERO trunk forward overhead)."""
        stream_summary = frozen_feats["stream_summary"].detach()
        stem_active_chunk = frozen_feats["stem_active_chunk"].detach()
        mulan_emb = frozen_feats["mulan_emb"].detach()
        clap2_emb = frozen_feats["clap2_emb"].detach()
        mert_emb = frozen_feats["mert_emb"].detach()

        if isinstance(self.cf_branch, Stage2GatedCFSideAdapter):
            cf_emb, cf_svd = self.cf_branch.forward_from_frozen(
                cf_tapped=frozen_feats["cf_tapped"].detach(),
                stream_summary=stream_summary,
                stem_active_chunk=stem_active_chunk,
                mulan_emb=mulan_emb,
                clap2_emb=clap2_emb,
                mert_emb=mert_emb,
                return_svd=return_svd,
            )
        else:
            cf_emb, cf_svd = self.cf_branch.forward_from_frozen(
                stacked_layers=frozen_feats["stacked_layers"].detach(),
                last_hidden=frozen_feats["last_hidden"].detach(),
                stream_summary=stream_summary,
                stem_active_chunk=stem_active_chunk,
                mulan_emb=mulan_emb,
                clap2_emb=clap2_emb,
                mert_emb=mert_emb,
                return_svd=return_svd,
            )

        out: dict[str, torch.Tensor] = {
            "cf_emb": cf_emb,
            "mulan_emb": mulan_emb,
            "clap2_emb": clap2_emb,
            "mert_emb": mert_emb,
        }
        if cf_svd is not None:
            out["cf_svd"] = cf_svd
        return out

    def serving_output_names(self) -> tuple[str, ...]:
        """Return exact ordered serving output tensor names for ONNX export & parity checks."""
        names = list(ONNX_V2_OUTPUT_NAMES)
        if self.acoustic_mrl_head is not None:
            names.append("acoustic_mrl_emb")
        if self.clap2_l_head is not None:
            names.append("clap2_l_emb")
        return tuple(names)

    def forward_serving_features(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out = self.forward_features(feats, aux_stats, return_teacher=False)
        outs: list[torch.Tensor] = [
            out["stream_compact"],
            out["stem_active"],
            out["mulan_emb"],
            out["clap2_emb"],
            out["mert_emb"],
            out["cf_emb"],
            out["dynamics_16"],
            out["trajectory"],
        ]
        if "acoustic_mrl_emb" in out:
            outs.append(out["acoustic_mrl_emb"])
        if "clap2_l_emb" in out:
            outs.append(out["clap2_l_emb"])
        return tuple(outs)

    def forward_serving(
        self, audio: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        feats, aux_stats = self.frontend(audio)
        return self.forward_serving_features(feats, aux_stats)

    def forward(
        self,
        audio: torch.Tensor | None = None,
        *,
        feats: torch.Tensor | None = None,
        aux_stats: torch.Tensor | None = None,
        return_teacher: bool = False,
        pos_ids: torch.Tensor | None = None,
        include_cf: bool = True,
    ) -> dict[str, torch.Tensor]:
        if feats is None or aux_stats is None:
            assert audio is not None, "Either audio or (feats, aux_stats) must be supplied"
            feats, aux_stats = self.frontend(audio)
        return self.forward_features(
            feats,
            aux_stats,
            return_teacher=return_teacher,
            pos_ids=pos_ids,
            include_cf=include_cf,
        )

    def get_layer_weights(self) -> dict[str, list[float]]:
        if not self.use_layer_weighting:
            return {}
        out = {
            k: [round(float(v), 4) for v in mod.weights().detach().cpu()]
            for k, mod in self.layer_weights.items()
        }
        if self.cf_branch.layer_w_cf is not None:
            out["cf"] = [round(float(v), 4) for v in self.cf_branch.layer_w_cf.weights().detach().cpu()]
        return out

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        frontend_params = sum(p.numel() for p in self.frontend.parameters())
        teacher_only = 0
        for mod in (
            self.teacher_proj,
            self.mert_ep_alf_proj,
            self.mert_teacher_groups_proj,
            self.clap2_mid_proj,
            self.cf_branch.svd_head,
        ):
            if mod is not None:
                teacher_only += sum(p.numel() for p in mod.parameters())
        serving = total - teacher_only
        backbone = (
            sum(p.numel() for p in self.early_layers.parameters())
            + sum(p.numel() for p in self.layers.parameters())
            + sum(p.numel() for p in self.loop_adapters.parameters())
            + sum(p.numel() for p in self.attnres_gates.parameters())
        )
        stem = sum(p.numel() for p in self.stem.parameters()) + frontend_params
        cf_branch_serving = sum(p.numel() for p in self.cf_branch.parameters()) - (
            sum(p.numel() for p in self.cf_branch.svd_head.parameters())
            if self.cf_branch.svd_head is not None
            else 0
        )
        acoustic_heads = serving - backbone - stem - cf_branch_serving
        return {
            "serving": serving,
            "teacher_only": teacher_only,
            "total": total,
            "frontend": frontend_params,
            "stem_and_frontend": stem,
            "backbone": backbone,
            "acoustic_heads": acoustic_heads,
            "cf_branch_serving": cf_branch_serving,
        }


class EncoderV2BaseServingWrapper(nn.Module):
    """External-STFT ONNX export wrapper exposing strictly the 8 serving tensors (zero teacher heads)."""

    def __init__(self, encoder: EncoderV2Base, *, external_stft: bool = True):
        super().__init__()
        self.encoder = encoder
        self.external_stft = bool(external_stft)

    def forward(
        self,
        x: torch.Tensor,
        aux_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if self.external_stft:
            assert aux_stats is not None, "aux_stats required when external_stft=True"
            return self.encoder.forward_serving_features(x, aux_stats)
        return self.encoder.forward_serving(x)


def build_encoder_v2_base(
    *,
    use_qk_norm: bool = True,
    drop_ratio: float = 0.60,
    use_block_attnres: bool = False,
    loop_upper_repeats: int = 1,
    with_teacher_heads: bool = True,
) -> EncoderV2Base:
    """Factory helper for the canonical Wave 3 `encoder_v2_base` (~124M serving params)."""
    cfg = EncoderV2BaseConfig.base(
        use_qk_norm=use_qk_norm,
        drop_ratio=drop_ratio,
        use_block_attnres=use_block_attnres,
        loop_upper_repeats=loop_upper_repeats,
        with_teacher_heads=with_teacher_heads,
    )
    return EncoderV2Base(cfg)


def build_encoder_v22_base(
    *,
    use_qk_norm: bool = True,
    drop_ratio: float = 0.60,
    use_block_attnres: bool = False,
    loop_upper_repeats: int = 1,
    with_teacher_heads: bool = True,
) -> EncoderV2Base:
    """Factory helper for `encoder_v2.2` (`#596`) `base` (~130M serving params)."""
    cfg = EncoderV2BaseConfig.v22_base(
        use_qk_norm=use_qk_norm,
        drop_ratio=drop_ratio,
        use_block_attnres=use_block_attnres,
        loop_upper_repeats=loop_upper_repeats,
        with_teacher_heads=with_teacher_heads,
    )
    return EncoderV2Base(cfg)


def build_encoder_v23_w4_wide(
    *,
    use_qk_norm: bool = True,
    drop_ratio: float = 0.4667,
    mxu_align_tokens: int = 128,
    attn_impl: str = "diff_fused_math",
    use_block_attnres: bool = False,
    loop_upper_repeats: int = 1,
    with_teacher_heads: bool = True,
) -> EncoderV2Base:
    """Factory helper for the Wave-4 wide `V6E1` preset (`v2.3-w4-wide`, ~230M serving params)."""
    cfg = EncoderV2BaseConfig.v23_w4_wide(
        use_qk_norm=use_qk_norm,
        drop_ratio=drop_ratio,
        mxu_align_tokens=mxu_align_tokens,
        attn_impl=attn_impl,
        use_block_attnres=use_block_attnres,
        loop_upper_repeats=loop_upper_repeats,
        with_teacher_heads=with_teacher_heads,
    )
    return EncoderV2Base(cfg)


def build_encoder_v2_preset(
    preset: str,
    *,
    use_qk_norm: bool = True,
    drop_ratio: float | None = None,
    use_block_attnres: bool = False,
    loop_upper_repeats: int = 1,
    with_teacher_heads: bool = True,
) -> EncoderV2Base:
    """Factory helper building an `EncoderV2Base` from any named preset (`v2.1-base`, `v2.2-base`, `v2.3-w4-wide`)."""
    cfg = EncoderV2BaseConfig.from_preset(
        preset,
        use_qk_norm=use_qk_norm,
        drop_ratio=drop_ratio,
        use_block_attnres=use_block_attnres,
        loop_upper_repeats=loop_upper_repeats,
        with_teacher_heads=with_teacher_heads,
    )
    return EncoderV2Base(cfg)


def estimate_encoder_v2_base_step_flops(
    cfg: EncoderV2BaseConfig,
    batch_size: int,
    *,
    seq_len: int = 240,
    active_drop_ratio: float | None = None,
    stage: str = "stage1",
    include_grad_checkpoint_recompute: bool = False,
) -> float:
    """Estimate forward + backward FLOPs per training step for MFU calculation.

    Counts exact dense GEMMs, Conv2d stem, ConvNeXt1D early blocks, DIFF V2 QK^T/AV attention
    (accounting for `loop_upper_repeats`, `use_block_attnres`, `active_drop_ratio`, and
    `mxu_align_tokens`), multi-query cross-attention readout, serving/teacher heads, and CF branch.

    When `include_grad_checkpoint_recompute=False` (default), returns standard Model FLOPs (`3x`
    forward for Stage-1, `1x` trunk + `3x` CF for Stage-2). When `True`, adds the extra `1x`
    forward recomputation FLOPs for checkpointed early/upper blocks so Hardware MFU is reported
    separately and honestly from Model MFU.
    """
    B = int(batch_size)
    T_full = int(seq_len)
    dr = float(cfg.drop_ratio if active_drop_ratio is None else active_drop_ratio)
    if stage == "stage2":
        T_upper = T_full
    else:
        T_upper = compute_upper_seq_len(
            T_full,
            dr,
            stratified_segment_drop=bool(cfg.stratified_segment_drop),
            temporal_k=int(cfg.temporal_k),
            mxu_align_tokens=int(cfg.mxu_align_tokens),
        )

    D = int(cfg.d_model)
    H = int(cfg.n_heads)
    Hkv = int(cfg.n_kv_heads or H)
    Dh = D // H
    ffn = int(cfg.ffn_dim)
    k_conv = int(cfg.conv_kernel)
    T_frames = T_full * 6

    fwd_trunk = 0.0
    # 1. Stem
    if getattr(cfg, "stem_type", "legacy") == "mxu_patch":
        in_c = cfg.n_mels_mid + cfg.n_mels_side + cfg.n_cqt_bins + cfg.n_energy_feats
        patch_dim = 8 * in_c
        stem_ffn = int(getattr(cfg, "stem_ffn_dim", 2048))
        fwd_trunk += 2.0 * B * T_full * (patch_dim * D + 3 * D * D + 3 * D * stem_ffn)
    else:
        c1 = max(8, cfg.stem_c2d // 2)
        c2 = cfg.stem_c2d
        ca = cfg.stem_c_aux
        fwd_trunk += 2.0 * B * (1 * c1 * 3 * 5 * 48 * (T_frames // 2) + c1 * c2 * 3 * 5 * 16 * T_full)
        fwd_trunk += 2.0 * B * (1 * c1 * 3 * 5 * 42 * (T_frames // 2) + c1 * c2 * 3 * 5 * 14 * T_full)
        aux_in = cfg.n_mels_side + cfg.n_energy_feats
        fwd_trunk += 2.0 * B * (aux_in * ca * 5 * (T_frames // 2) + ca * ca * 5 * T_full)
        fuse_in = (16 + 14) * c2 + ca
        fwd_trunk += 2.0 * B * T_full * fuse_in * D

    # 2. Early ConvNeXt1D blocks (full sequence)
    early_block_fwd = 2.0 * B * T_full * (D * k_conv + 3 * D * int(cfg.early_ffn_dim))
    n_early = int(cfg.n_early_layers)
    fwd_trunk += float(n_early) * early_block_fwd

    # 3. Upper DIFF V2 blocks (at T_upper, respecting effective looped depth)
    q_dim = H * Dh
    kv_dim = Hkv * Dh
    eff_u = cfg.effective_upper_layers
    attn_proj = D * (2 * q_dim + 2 * kv_dim + kv_dim + H + D)
    attn_qk_av = 4.0 * H * T_upper * T_upper * Dh
    upper_block_fwd = 2.0 * B * (T_upper * attn_proj + attn_qk_av + T_upper * (3 * D * ffn))
    fwd_trunk += float(eff_u) * upper_block_fwd
    if cfg.use_block_attnres:
        n_gates = max(1, (eff_u - 1) // int(cfg.attnres_block_size))
        fwd_trunk += 2.0 * B * T_upper * n_gates * (D * D)
    if int(cfg.loop_upper_repeats) > 1:
        fwd_trunk += 2.0 * B * T_upper * cfg.n_core_layers * int(cfg.loop_upper_repeats) * (2 * D * cfg.loop_lora_rank)

    # 4. Acoustic readout + heads
    fwd_trunk += 2.0 * B * (
        T_upper * (2 * 3 * D * D)  # stream + gate cross-attn KV projections
        + T_upper * (4 * (D * (D // 2)))  # 4x AttentiveStatsPool
        + cfg.n_streams * cfg.temporal_k * D * cfg.compact_dim
        + 2 * D * D + D * cfg.mulan_dim
        + 2 * D * (D // 2) + (D // 2) * cfg.clap2_dim
        + 2 * D * (D // 2) + (D // 2) * cfg.mert_dim
        + (2 * D + 8) * (D // 2) + (D // 2) * cfg.dynamics_dim
    )
    if cfg.with_acoustic_mrl_head:
        ac_in = cfg.mulan_dim + cfg.clap2_dim + cfg.mert_dim + cfg.n_streams * cfg.compact_dim
        ac_hid = min(512, max(128, D))
        fwd_trunk += 2.0 * B * (ac_in * ac_hid + ac_hid * cfg.acoustic_mrl_dim)
    if cfg.use_clap2_l_head:
        c2l_mid = max(512, D)
        fwd_trunk += 2.0 * B * (
            T_upper * (D * (D // 2))
            + 2 * D * c2l_mid
            + c2l_mid * cfg.clap2_l_dim
        )

    if cfg.with_teacher_heads and stage == "stage1":
        fwd_trunk += 2.0 * B * (
            cfg.n_streams * cfg.temporal_k * cfg.compact_dim * cfg.teacher_omar_dim * (1 + cfg.teacher_n_groups)
            + cfg.mert_dim * cfg.teacher_mert_dim
            + 2 * D * cfg.teacher_mert_dim * cfg.teacher_mert_groups
            + cfg.clap2_dim * cfg.teacher_clap2_mid_dim
        )

    # 5. Stage-2 CF branch
    if cfg.cf_side_adapter:
        n_tap = max(1, min(int(cfg.cf_side_adapter_layers), cfg.total_backbone_layers))
        d_side = min(int(cfg.cf_side_adapter_dim), max(32, D))
        f_side = min(int(cfg.cf_side_adapter_ffn_dim), max(64, 2 * d_side))
        f_dim = min(int(cfg.cf_side_adapter_fusion_dim), max(64, D))
        t_side = max(1, T_upper // max(1, int(cfg.cf_side_temporal_stride)))
        sem_in = cfg.n_streams * cfg.compact_dim + cfg.mulan_dim + cfg.clap2_dim + cfg.mert_dim + 4
        fwd_cf = 2.0 * B * (
            n_tap * t_side * (D * d_side + d_side * 7 + d_side * d_side + 3 * d_side * f_side)
            + t_side * (d_side * (d_side // 2))
            + (2 * d_side) * f_dim
            + sem_in * f_dim
            + (2 * f_dim) * f_dim
            + 3 * f_dim * f_dim
            + f_dim * cfg.cf_dim
        )
    else:
        cf_in = 2 * D + cfg.n_streams * cfg.compact_dim + cfg.mulan_dim + cfg.clap2_dim + cfg.mert_dim + 4
        cf_hidden = max(512, D)
        fwd_cf = 2.0 * B * (
            int(cfg.cf_adapter_layers) * T_upper * (2 * D * cfg.cf_adapter_rank + cfg.cf_adapter_rank * 7)
            + T_upper * (D * (D // 2))
            + cf_in * cf_hidden + cf_hidden * cfg.cf_dim
        )
    if stage == "stage2":
        # Trunk runs under torch.no_grad() (1x fwd only); CF branch runs fwd + bwd (3x)
        return float(fwd_trunk + 3.0 * fwd_cf)
    # Stage-1 always skips CF branch (`include_cf=False`)
    recompute_fwd = 0.0
    if include_grad_checkpoint_recompute and bool(cfg.grad_checkpoint):
        if bool(cfg.grad_checkpoint_early):
            recompute_fwd += float(n_early) * early_block_fwd
        ckpt_every = max(1, int(cfg.grad_checkpoint_every))
        n_ckpt_upper = sum(1 for idx in range(eff_u) if (idx % ckpt_every == 0))
        recompute_fwd += float(n_ckpt_upper) * upper_block_fwd
    return float(3.0 * fwd_trunk + recompute_fwd)


__all__ = [
    "ARCH_PRESET_NAMES",
    "MRL_CF_DIMS",
    "ONNX_V22_OUTPUT_NAMES",
    "ONNX_V2_INPUT_NAMES",
    "ONNX_V2_OUTPUT_NAMES",
    "STEM_TYPES",
    "CFResidualLoRAAdapterBlock",
    "CFSideAdapterBlock",
    "EncoderV2Base",
    "EncoderV2BaseConfig",
    "EncoderV2BaseServingWrapper",
    "MXUPatchAudioStem",
    "MultiQueryStemCrossAttention",
    "Stage2GatedCFSideAdapter",
    "Stage2NonForgettingCFBranch",
    "build_encoder_v22_base",
    "build_encoder_v23_w4_wide",
    "build_encoder_v2_base",
    "build_encoder_v2_preset",
    "estimate_encoder_v2_base_step_flops",
    "extract_mrl_prefixes",
]
