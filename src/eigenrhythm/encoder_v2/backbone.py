"""Reusable Wave 3 (`#579` / `#550`) `encoder_v2` backbone blocks and AudioMAE token dropping.

Supports 4 parameter-matched showdown architectures at `nano`/medium scale (~20-25M serving params)
and scales cleanly to `encoder_v2 base`:
  1. `conformer_diffv2`: Wave 2B A15 winner (RoPE Conformer + `DIFF V2` attention, full sequence).
  2. `pure_rope_diffv2_full`: Pure RoPE + `DIFF V2` Transformer after `FreqTimeConv2dStem`, full seq.
  3. `pure_rope_diffv2_drop45`: Pure RoPE + `DIFF V2` Transformer with 45% AudioMAE random token
     dropping during training (exact original RoPE time positions preserved; full sequence at eval
     and during the final 15% unmasked parity tail).
  4. `hybrid_diffv2_drop45`: Strong local `ConvNeXt1D` early layers (full sequence) + Pure RoPE +
     `DIFF V2` Transformer upper layers with 45% token dropping in the upper stack (+ 15% tail).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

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
    ConformerConvModule,
    FreqTimeConv2dStem,
    MERTTeacherProjector,
    PerHeadLayerWeighting,
    RMSNorm,
    SwiGLUConformerFFN,
    TeacherDistillProjector,
    _build_rope_cache,
)

BACKBONE_TYPES: tuple[str, ...] = (
    "conformer_diffv2",
    "pure_rope_diffv2_full",
    "pure_rope_diffv2_drop45",
    "hybrid_diffv2_drop45",
)

UPPER_ABLATION_CANDIDATES: tuple[str, ...] = (
    "hybrid_diffv2_drop45_qknorm",
    "hybrid_diffv2_drop60_qknorm",
    "hybrid_diffv2_drop45_attnres_qknorm",
    "hybrid_diffv2_drop45_looped_upper_qknorm",
)


def apply_rope_indexed(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply real-valued RoPE to `(B, H, T, D)` preserving exact original time positions.

    Audit #6 P0-3: Performs the RoPE rotation in FP32 when `cos`/`sin` are FP32 (or whenever
    `x` is reduced precision) before casting back to `x.dtype`, eliminating `bf16` unit-circle
    phase drift (`0.00551` -> `1.19e-7`).
    """
    orig_dtype = x.dtype
    use_fp32 = (cos.dtype == torch.float32) or (orig_dtype in (torch.bfloat16, torch.float16))
    work_dtype = torch.float32 if use_fp32 else orig_dtype
    if pos_ids is None:
        t = x.shape[2]
        if cos.shape[2] == t and cos.dtype == work_dtype:
            c, s = cos, sin
        else:
            c = cos[:, :, :t, :].to(dtype=work_dtype)
            s = sin[:, :, :t, :].to(dtype=work_dtype)
    else:
        # cos/sin: (1, 1, max_len, D/2) -> base: (max_len, D/2)
        base_c = cos[0, 0]
        base_s = sin[0, 0]
        # Gather -> (B, T, D/2) -> (B, 1, T, D/2)
        c = base_c[pos_ids].unsqueeze(1).to(dtype=work_dtype)
        s = base_s[pos_ids].unsqueeze(1).to(dtype=work_dtype)
    xw = x.to(dtype=work_dtype) if x.dtype != work_dtype else x
    x1, x2 = xw.chunk(2, dim=-1)
    out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out


def compute_upper_seq_len(
    seq_len: int,
    drop_ratio: float,
    *,
    stratified_segment_drop: bool = True,
    temporal_k: int = 6,
    mxu_align_tokens: int = 0,
) -> int:
    """Single source of truth for upper-stack kept token count `T_upper`.

    When `mxu_align_tokens > 0` (e.g. `128` for TPU v5e/v6e MXU-128 systolic arrays) and
    `drop_ratio > 0.0`, snaps `T_upper` to the nearest positive multiple of `mxu_align_tokens`
    not exceeding `seq_len`. When `drop_ratio <= 0.0`, always returns exact `seq_len`.
    """
    t = int(seq_len)
    dr = float(drop_ratio)
    if dr <= 0.0:
        return t
    align = int(mxu_align_tokens or 0)
    if align > 0 and t >= align:
        raw_keep = max(1, min(t, int(round(t * (1.0 - dr)))))
        snapped = int(round(raw_keep / float(align))) * align
        max_aligned = (t // align) * align
        return max(align, min(max_aligned, snapped))
    k = int(temporal_k)
    if stratified_segment_drop and k > 1 and (t % k == 0):
        w = t // k
        w_keep = max(1, min(w, int(round(w * (1.0 - dr)))))
        return k * w_keep
    return max(1, min(t, int(round(t * (1.0 - dr)))))


def compute_balanced_segment_quotas(t_keep: int, n_segments: int) -> tuple[int, ...]:
    """Compute center-balanced per-segment token quotas summing to `t_keep` (Audit2 P0-5).

    For `t_keep=128, n_segments=6`, returns `(21, 21, 22, 22, 21, 21)` so MXU-128 alignment
    is preserved with 0.0% out-of-window tokens and 0.0% tail duplication.
    """
    k = int(n_segments)
    tk = int(t_keep)
    q, rem = divmod(tk, k)
    start = (k - rem) // 2
    return tuple(q + (1 if start <= s < start + rem else 0) for s in range(k))


def sample_token_drop_indices(
    batch_size: int,
    seq_len: int,
    drop_ratio: float,
    *,
    n_segments: int | None = None,
    align_to: int | None = None,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample AudioMAE-style random kept token indices `(B, T_keep)` in ascending time order.

    If `n_segments` is provided and evenly divides `seq_len`, ALWAYS applies stratified random
    dropping within each temporal window using `compute_balanced_segment_quotas(T_keep, K)`
    (e.g. `[21, 21, 22, 22, 21, 21]` for `T_keep=128, K=6`) so downstream `K`-segment heads
    stay 100% aligned to their temporal windows while preserving exact RoPE `pos_ids` and
    MXU-128 alignment.
    """
    b = int(batch_size)
    t = int(seq_len)
    dr = float(drop_ratio)
    if not (0.0 <= dr < 1.0):
        raise ValueError(f"drop_ratio must be in [0.0, 1.0), got {drop_ratio}")
    if dr == 0.0:
        return torch.arange(t, device=device, dtype=torch.long).unsqueeze(0).expand(b, t).contiguous()

    k = int(n_segments) if (n_segments is not None and int(n_segments) > 1) else 1
    t_keep = compute_upper_seq_len(
        t,
        dr,
        stratified_segment_drop=(k > 1),
        temporal_k=k,
        mxu_align_tokens=int(align_to or 0),
    )

    if k > 1 and (t % k == 0):
        w = t // k
        if t_keep % k == 0:
            w_keep = t_keep // k
            noise = torch.rand(b, k, w, device=device, generator=generator)
            local_idx = torch.topk(noise, k=w_keep, dim=-1, largest=False).indices
            local_idx = torch.sort(local_idx, dim=-1).values  # (B, K, w_keep)
            offsets = (torch.arange(k, device=device, dtype=torch.long) * w).view(1, k, 1)
            pos_ids = (local_idx + offsets).reshape(b, k * w_keep)
            return pos_ids
        # Audit2 P0-5: Balanced per-segment quotas (e.g. [21, 21, 22, 22, 21, 21] for 128/6)
        quotas = compute_balanced_segment_quotas(t_keep, k)
        if max(quotas) <= w and min(quotas) >= 1:
            seg_parts: list[torch.Tensor] = []
            for s_idx, qs in enumerate(quotas):
                noise_s = torch.rand(b, w, device=device, generator=generator)
                idx_s = torch.topk(noise_s, k=qs, dim=-1, largest=False).indices
                idx_s = torch.sort(idx_s, dim=-1).values + (s_idx * w)
                seg_parts.append(idx_s)
            return torch.cat(seg_parts, dim=-1)

    noise = torch.rand(b, t, device=device, generator=generator)
    pos_ids = torch.topk(noise, k=t_keep, dim=-1, largest=False).indices
    return torch.sort(pos_ids, dim=-1).values


def gather_sequence_tokens(x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
    """Gather `(B, T_keep, D)` tokens from `(B, T, D)` using `pos_ids: (B, T_keep)`."""
    idx = pos_ids.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, dim=1, index=idx)


class DiffV2Attention(nn.Module):
    """Wave 2B A15 promoted Differential Transformer V2 (`DIFF V2`) noise-cancelling RoPE attention.

    Computes `out = (softmax(q1 @ k1^T * scale) - sigmoid(lambda(x)) * softmax(q2 @ k2^T * scale)) @ v`
    equivalently via two fused Flash/AOTriton SDPA calls `o1 - lam * o2` during PyTorch execution,
    and falls back to explicit matmul+softmax during ONNX export for zero custom ops.
    Supports optional GQA (`n_kv_heads`), per-head RMSNorm QK-Norm, and exact `pos_ids` RoPE.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        *,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
        use_subln: bool = False,
        attn_impl: str = "sdpa",
        fused_qkv: bool = True,
        lambda_bounds: tuple[float, float] | None = None,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        if attn_impl not in ("sdpa", "diff_fused_math", "auto"):
            raise ValueError(f"Unsupported attn_impl={attn_impl!r}; expected 'sdpa', 'diff_fused_math', or 'auto'")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads if n_kv_heads is not None else n_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.dropout = float(dropout)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_subln = bool(use_subln)
        self.attn_impl = str(attn_impl)
        self.fused_qkv = bool(fused_qkv)
        if lambda_bounds is not None:
            lo, hi = float(lambda_bounds[0]), float(lambda_bounds[1])
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(f"lambda_bounds must satisfy 0 <= lo < hi <= 1, got {lambda_bounds}")
            self.lambda_bounds: tuple[float, float] | None = (lo, hi)
        else:
            self.lambda_bounds = None

        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(self.d_model, 2 * self.q_dim)
        self.k_proj = nn.Linear(self.d_model, 2 * self.kv_dim)
        self.v_proj = nn.Linear(self.d_model, self.kv_dim)
        self.q1_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.q2_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.k1_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.k2_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.lambda_proj = nn.Linear(self.d_model, self.n_heads)
        self.subln: nn.Module | None = RMSNorm(self.head_dim) if self.use_subln else None
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(self.dropout)
        self.out_drop = nn.Dropout(self.dropout)

    def _expand_kv(self, t: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return t
        B, Hkv, T, Dh = t.shape
        return t.unsqueeze(2).expand(B, Hkv, self.n_rep, T, Dh).reshape(B, self.n_heads, T, Dh)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape

        if torch.onnx.is_in_onnx_export():
            q1, q2 = self.q_proj(x).chunk(2, dim=-1)
            k1, k2 = self.k_proj(x).chunk(2, dim=-1)
            v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

            q1 = apply_rope_indexed(
                self.q1_norm(q1.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin, pos_ids
            )
            q2 = apply_rope_indexed(
                self.q2_norm(q2.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin, pos_ids
            )
            k1 = apply_rope_indexed(
                self.k1_norm(k1.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)), cos, sin, pos_ids
            )
            k2 = apply_rope_indexed(
                self.k2_norm(k2.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)), cos, sin, pos_ids
            )

            k1 = self._expand_kv(k1)
            k2 = self._expand_kv(k2)
            v = self._expand_kv(v)

            lam_sig = torch.sigmoid(self.lambda_proj(x)).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
            if self.lambda_bounds is not None:
                lo, hi = self.lambda_bounds
                lam = lo + (hi - lo) * lam_sig
            else:
                lam = lam_sig
            a1 = torch.softmax(torch.matmul(q1 * self.scale, k1.transpose(-2, -1)), dim=-1)
            a2 = torch.softmax(torch.matmul(q2 * self.scale, k2.transpose(-2, -1)), dim=-1)
            out = torch.matmul(a1 - lam * a2, v)
            if self.subln is not None:
                out = self.subln(out)
            out = self.attn_drop(out)
        else:
            # Fused QKV+lambda projection reads `x` from HBM once instead of 4x on CUDA/CPU.
            # On TPU (`tpu` TorchTPU or `xla` PyTorch/XLA), concatenating 4 separate fp32 nn.Parameters
            # into an unaligned (N=3592) tensor breaks XLA weight layout fusion & slows 1L DiffV2Attention
            # by 3.27x (8.35ms -> 2.55ms on V5E1) and compile time by 4.5x; run the 4 projections directly.
            if self.fused_qkv and x.device.type not in ("tpu", "xla"):
                w_qkvl = torch.cat(
                    (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.lambda_proj.weight),
                    dim=0,
                )
                b_qkvl = (
                    torch.cat(
                        (self.q_proj.bias, self.k_proj.bias, self.v_proj.bias, self.lambda_proj.bias),
                        dim=0,
                    )
                    if self.q_proj.bias is not None
                    else None
                )
                qkvl = F.linear(x, w_qkvl, b_qkvl)
                q_all, k_all, v_raw, lam_raw = qkvl.split(
                    (2 * self.q_dim, 2 * self.kv_dim, self.kv_dim, self.n_heads),
                    dim=-1,
                )
            else:
                q_all = self.q_proj(x)
                k_all = self.k_proj(x)
                v_raw = self.v_proj(x)
                lam_raw = self.lambda_proj(x)

            v = v_raw.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            lam_sig = torch.sigmoid(lam_raw).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
            if self.lambda_bounds is not None:
                lo, hi = self.lambda_bounds
                lam = lo + (hi - lo) * lam_sig
            else:
                lam = lam_sig

            # Keep fused F.rms_norm(..., weight) inside q1_norm/q2_norm/k1_norm/k2_norm so autograd
            # never saves both pre-norm and post-norm tensors (saving ~2.4 GB HBM traffic across 12
            # layers at B=128) while keeping 2 RoPE calls instead of 4.
            q1, q2 = q_all.chunk(2, dim=-1)
            k1, k2 = k_all.chunk(2, dim=-1)
            q1 = self.q1_norm(q1.reshape(B, T, self.n_heads, self.head_dim))
            q2 = self.q2_norm(q2.reshape(B, T, self.n_heads, self.head_dim))
            q12 = torch.cat((q1.transpose(1, 2), q2.transpose(1, 2)), dim=1)  # (B, 2H, T, Dh)

            k1 = self.k1_norm(k1.reshape(B, T, self.n_kv_heads, self.head_dim))
            k2 = self.k2_norm(k2.reshape(B, T, self.n_kv_heads, self.head_dim))
            if self.n_rep == 1:
                k12 = torch.cat((k1.transpose(1, 2), k2.transpose(1, 2)), dim=1)
            else:
                k12 = torch.cat(
                    (self._expand_kv(k1.transpose(1, 2)), self._expand_kv(k2.transpose(1, 2))),
                    dim=1,
                )
                v = self._expand_kv(v)

            q12 = apply_rope_indexed(q12, cos, sin, pos_ids)
            k12 = apply_rope_indexed(k12, cos, sin, pos_ids)

            # Audit #6 P0-3 length safety: never materialize quadratic (B, 2H, T, T) scores for T > 1024
            use_diff_math = (
                (self.attn_impl == "diff_fused_math" and T <= 1024)
                or (self.attn_impl == "auto" and x.device.type in ("tpu", "xla") and T <= 192)
            )
            if use_diff_math:
                # Algebraic DiffV2 factorization: (A1 - lam * A2) @ V == A1 @ V - lam * (A2 @ V).
                # Eliminates `v12 = cat([v, v])`, halves P@V FLOPs & output HBM, and lowers to pure
                # MXU bmm + VMEM-fused fp32 softmax on TPU (bypassing Pallas SDPA head_dim=64 overhead).
                # Scale q12 BEFORE matmul so head_dim=128 never overflows FP16 on ROCm/CUDA autocast.
                scores = torch.matmul(q12 * self.scale, k12.transpose(-2, -1))  # (B, 2H, T, T)
                attn_w = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=v.dtype)
                a1, a2 = attn_w.chunk(2, dim=1)
                out = torch.matmul(a1 - lam * a2, v)
            else:
                # Batch (q1, q2) into a single fused SDPA call with dropout_p=0.0 so q1 & q2 never draw
                # independent dropout masks (which destroys differential common-mode cancellation!).
                v12 = torch.cat([v, v], dim=1)
                o12 = F.scaled_dot_product_attention(q12, k12, v12, dropout_p=0.0, is_causal=False)
                o1, o2 = o12.chunk(2, dim=1)
                out = o1 - lam * o2

            if self.subln is not None:
                out = self.subln(out)
            out = self.attn_drop(out)

        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out_drop(self.out_proj(out))


class RoPEConformerDiffV2Block(nn.Module):
    """Wave 2B A15 winner block: Macaron SwiGLU + DIFF V2 RoPE Attention + Depthwise 1D Conv."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        conv_kernel: int = 15,
        dropout: float = 0.1,
        *,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
        use_subln: bool = False,
        attn_impl: str = "sdpa",
    ):
        super().__init__()
        self.ln_ff1 = RMSNorm(d_model)
        self.ff1 = SwiGLUConformerFFN(d_model, ffn_dim, dropout)

        self.ln_attn = RMSNorm(d_model)
        self.attn = DiffV2Attention(
            d_model,
            n_heads,
            dropout=dropout,
            n_kv_heads=n_kv_heads,
            use_qk_norm=use_qk_norm,
            use_subln=use_subln,
            attn_impl=attn_impl,
        )

        self.ln_conv = RMSNorm(d_model)
        self.conv = ConformerConvModule(d_model, conv_kernel, dropout)

        self.ln_ff2 = RMSNorm(d_model)
        self.ff2 = SwiGLUConformerFFN(d_model, ffn_dim, dropout)

        self.ln_out = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ln_ff1(x))
        x = x + self.attn(self.ln_attn(x), cos, sin, pos_ids=pos_ids)
        x = x + self.conv(self.ln_conv(x))
        x = x + 0.5 * self.ff2(self.ln_ff2(x))
        return self.ln_out(x)


def _parameter_free_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free FP32-safe RMSNorm for Embedding Skip Connections (`ESC`, arXiv:2612.36000)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(dtype=x.dtype)


class PureRoPEDiffV2Block(nn.Module):
    """Pure Pre-RMSNorm Transformer block with DIFF V2 RoPE Attention + SwiGLU FFN (zero 1D convs).

    Supports opt-in zero-init Embedding Skip Connections (`use_esc=True`, arXiv:2612.36000):
    `x = x + alpha_l * RMSNorm(x_0)` with `alpha_l = 0.0` at step 0 for exact `#622b` warm-start parity.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
        *,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
        use_subln: bool = False,
        attn_impl: str = "sdpa",
        lambda_bounds: tuple[float, float] | None = None,
        layer_scale_init: float = 0.0,
        drop_path: float = 0.0,
        use_esc: bool = False,
    ):
        super().__init__()
        self.ln_attn = RMSNorm(d_model)
        self.attn = DiffV2Attention(
            d_model,
            n_heads,
            dropout=dropout,
            n_kv_heads=n_kv_heads,
            use_qk_norm=use_qk_norm,
            use_subln=use_subln,
            attn_impl=attn_impl,
            lambda_bounds=lambda_bounds,
        )
        self.ln_ff = RMSNorm(d_model)
        self.ff = SwiGLUConformerFFN(d_model, ffn_dim, dropout)
        ls_val = float(layer_scale_init)
        if ls_val < 0.0:
            raise ValueError(f"layer_scale_init must be >= 0.0, got {layer_scale_init}")
        if ls_val > 0.0:
            # 1D LayerScale parameters (excluded from weight decay by ndim < 2)
            self.ls_attn: nn.Parameter | None = nn.Parameter(torch.full((d_model,), ls_val))
            self.ls_ff: nn.Parameter | None = nn.Parameter(torch.full((d_model,), ls_val))
        else:
            self.ls_attn = None
            self.ls_ff = None
        dp = float(drop_path)
        if not (0.0 <= dp < 1.0):
            raise ValueError(f"drop_path must be in [0.0, 1.0), got {drop_path}")
        self.drop_path = dp
        self.use_esc = bool(use_esc)
        if self.use_esc:
            # 1D zero-init scalar alpha_l (excluded from weight decay by ndim < 2; exact step-0 parity)
            self.esc_alpha: nn.Parameter | None = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.esc_alpha = None

    def _apply_drop_path(self, h: torch.Tensor) -> torch.Tensor:
        if self.drop_path <= 0.0 or not self.training:
            return h
        keep_prob = 1.0 - self.drop_path
        shape = (h.shape[0],) + (1,) * (h.ndim - 1)
        rand = h.new_empty(shape).bernoulli_(keep_prob)
        return h * rand / keep_prob

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        x_0: torch.Tensor | None = None,
        x_0_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        a = self.attn(self.ln_attn(x), cos, sin, pos_ids=pos_ids)
        if self.ls_attn is not None:
            a = a * self.ls_attn
        x = x + self._apply_drop_path(a)
        f = self.ff(self.ln_ff(x))
        if self.ls_ff is not None:
            f = f * self.ls_ff
        x = x + self._apply_drop_path(f)
        if self.esc_alpha is not None:
            if x_0_norm is not None:
                skip_src = x_0_norm
            elif x_0 is not None:
                skip_src = _parameter_free_rmsnorm(x_0)
            else:
                raise ValueError(
                    "FAIL-CLOSED: PureRoPEDiffV2Block(use_esc=True) requires x_0 or x_0_norm "
                    "(refusing silent ESC no-op / dead esc_alpha gradient)"
                )
            x = x + self.esc_alpha.to(dtype=x.dtype) * skip_src.to(dtype=x.dtype)
        return x


class ConvNeXt1DBlock(nn.Module):
    """Fast O(T) local acoustic ConvNeXt-style 1D block (depthwise Conv1d + RMSNorm + SwiGLU).

    Runs on the full unmasked sequence before upper-stack token dropping in `hybrid_diffv2_drop45`,
    infusing local transient/harmonic neighborhood context into every token before 45% masking.
    """

    def __init__(self, d_model: int, ffn_dim: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.norm = RMSNorm(d_model)
        self.ff = SwiGLUConformerFFN(d_model, ffn_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        h = self.ff(self.norm(h))
        return x + h


class BlockAttnResGate(nn.Module):
    """Depth-wise Block Attention Residuals (`Block AttnRes`, arXiv:2603.15031) gate.

    Computes token-conditioned + learned pseudo-query softmax attention over earlier block
    summaries with RMSNorm-normalized keys (`k_norm`) so deeper layers do not drown out
    earlier representations. Uses pure MatMul + Softmax ops for zero-custom-op ONNX parity.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.q_norm = RMSNorm(self.d_model)
        self.k_norm = RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pseudo_query = nn.Parameter(torch.zeros(self.d_model))
        self.scale = 1.0 / math.sqrt(float(self.d_model))
        self.alpha = nn.Parameter(torch.full((1,), 0.2))

    def forward(self, cur_h: torch.Tensor, prev_blocks: list[torch.Tensor]) -> torch.Tensor:
        q = self.q_proj(self.q_norm(cur_h)) + self.pseudo_query.to(dtype=cur_h.dtype)  # (B, T, D)
        stack_v = torch.stack(prev_blocks, dim=2)  # (B, T, P, D)
        stack_k = self.k_norm(stack_v)  # (B, T, P, D)
        logits = torch.matmul(stack_k, q.unsqueeze(-1)).squeeze(-1) * self.scale  # (B, T, P)
        weights = torch.softmax(logits, dim=-1)  # (B, T, P)
        attended = torch.matmul(weights.unsqueeze(-2), stack_v).squeeze(-2)  # (B, T, D)
        return cur_h + self.alpha.to(dtype=attended.dtype) * attended


class LoopStepLoRAAdapter(nn.Module):
    """Per-loop rank-r RMSNorm residual adapter enabling looped upper-stack step specialization."""

    def __init__(self, d_model: int, rank: int = 8):
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.norm = RMSNorm(self.d_model)
        self.down = nn.Linear(self.d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.d_model, bias=False)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)
        self.scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale.to(dtype=x.dtype) * self.up(F.silu(self.down(self.norm(x))))


@dataclass
class EncoderV2Config:
    tier: str = "nano"
    backbone_type: str = "conformer_diffv2"
    arch_version: str = "v2.0-w3"
    sample_rate: int = SAMPLE_RATE
    hop_length: int = HOP_LENGTH
    chunk_samples: int = CHUNK_SAMPLES
    n_fft: int = FUSED_N_FFT
    # Front-end dimensions (identical to v1.2)
    n_mels_mid: int = 96
    n_mels_side: int = 48
    n_cqt_bins: int = 84
    n_energy_feats: int = 12
    stem_c2d: int = 24
    stem_c_aux: int = 64
    # Backbone dimensions
    d_model: int = 384
    n_early_layers: int = 0
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int | None = 6
    ffn_dim: int = 448
    early_ffn_dim: int = 896
    conv_kernel: int = 15
    dropout: float = 0.1
    max_seq_len: int = 1024
    use_qk_norm: bool = True
    use_block_attnres: bool = False
    attnres_block_size: int = 3
    use_esc: bool = False
    esc_start_layer: int = 4
    loop_upper_repeats: int = 1
    loop_upper_entry: int = 3
    loop_upper_exit: int = 3
    loop_lora_rank: int = 8
    use_layer_weighting: bool = True
    # AudioMAE-style token dropping (training-only; 0.0 during unmasked tail & eval)
    token_drop_ratio: float = 0.0
    stratified_segment_drop: bool = True
    # Factorized serving output dimensions (100% compatible with v1.2 serving contract)
    temporal_k: int = 6
    n_streams: int = 5
    compact_dim: int = 256
    mulan_dim: int = 512
    clap2_dim: int = 512
    cf_dim: int = 256
    mrl_dims: tuple[int, ...] = MRL_CF_DIMS
    dynamics_dim: int = 16
    trajectory_dim: int = 6
    # Optional Stage 1 teacher projection dims (excluded from ONNX serving export)
    teacher_omar_dim: int = 1024
    teacher_n_groups: int = 3
    teacher_mert_dim: int = 1024
    teacher_mert_groups: int = 3
    svd_dim: int = 64
    with_teacher_heads: bool = True

    def __post_init__(self) -> None:
        if self.backbone_type not in BACKBONE_TYPES:
            raise ValueError(f"Unknown backbone_type {self.backbone_type!r}; expected one of {BACKBONE_TYPES}")
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            self.n_kv_heads = self.n_heads
        if not (0.0 <= float(self.token_drop_ratio) < 1.0):
            raise ValueError(f"token_drop_ratio must be in [0, 1), got {self.token_drop_ratio}")
        if int(self.attnres_block_size) < 1:
            raise ValueError(f"attnres_block_size must be >= 1, got {self.attnres_block_size}")
        if int(self.esc_start_layer) < 0:
            raise ValueError(f"esc_start_layer must be >= 0, got {self.esc_start_layer}")
        if bool(self.use_esc) and self.backbone_type == "conformer_diffv2":
            raise ValueError("use_esc=True is only supported on PureRoPEDiffV2Block backbones, not conformer_diffv2")
        if int(self.loop_upper_repeats) < 1:
            raise ValueError(f"loop_upper_repeats must be >= 1, got {self.loop_upper_repeats}")
        if int(self.loop_upper_repeats) > 1:
            if int(self.loop_upper_entry) < 0 or int(self.loop_upper_exit) < 0:
                raise ValueError(
                    f"loop_upper_entry/exit must be >= 0, got {self.loop_upper_entry}/{self.loop_upper_exit}"
                )
            n_core = int(self.n_layers) - int(self.loop_upper_entry) - int(self.loop_upper_exit)
            if n_core < 1:
                raise ValueError(
                    f"Looped upper stack requires >=1 middle core layer, got n_layers={self.n_layers}, "
                    f"entry={self.loop_upper_entry}, exit={self.loop_upper_exit}"
                )
            if int(self.loop_lora_rank) < 1:
                raise ValueError(f"loop_lora_rank must be >= 1, got {self.loop_lora_rank}")

    @property
    def n_loop_core_layers(self) -> int:
        if int(self.loop_upper_repeats) <= 1:
            return 0
        return int(self.n_layers) - int(self.loop_upper_entry) - int(self.loop_upper_exit)

    @property
    def n_effective_upper_layers(self) -> int:
        if int(self.loop_upper_repeats) <= 1:
            return int(self.n_layers)
        return (
            int(self.loop_upper_entry)
            + self.n_loop_core_layers * int(self.loop_upper_repeats)
            + int(self.loop_upper_exit)
        )

    @property
    def total_backbone_layers(self) -> int:
        return int(self.n_early_layers) + self.n_effective_upper_layers

    @classmethod
    def showdown_preset(cls, backbone_type: str, *, with_teacher_heads: bool = True) -> EncoderV2Config:
        """Parameter-matched (~22M serving / ~26.5M total) showdown presets for all 4 candidates."""
        bt = backbone_type.strip().lower()
        if bt == "conformer_diffv2":
            return cls(
                tier="nano",
                backbone_type=bt,
                d_model=384,
                n_early_layers=0,
                n_layers=8,
                n_heads=6,
                n_kv_heads=6,
                ffn_dim=448,
                conv_kernel=15,
                stem_c2d=24,
                stem_c_aux=64,
                token_drop_ratio=0.0,
                with_teacher_heads=with_teacher_heads,
            )
        if bt == "pure_rope_diffv2_full":
            return cls(
                tier="nano",
                backbone_type=bt,
                d_model=384,
                n_early_layers=0,
                n_layers=10,
                n_heads=6,
                n_kv_heads=6,
                ffn_dim=896,
                conv_kernel=15,
                stem_c2d=24,
                stem_c_aux=64,
                token_drop_ratio=0.0,
                with_teacher_heads=with_teacher_heads,
            )
        if bt == "pure_rope_diffv2_drop45":
            return cls(
                tier="nano",
                backbone_type=bt,
                d_model=384,
                n_early_layers=0,
                n_layers=10,
                n_heads=6,
                n_kv_heads=6,
                ffn_dim=896,
                conv_kernel=15,
                stem_c2d=24,
                stem_c_aux=64,
                token_drop_ratio=0.45,
                with_teacher_heads=with_teacher_heads,
            )
        if bt == "hybrid_diffv2_drop45":
            return cls(
                tier="nano",
                backbone_type=bt,
                d_model=384,
                n_early_layers=2,
                n_layers=9,
                n_heads=6,
                n_kv_heads=6,
                ffn_dim=896,
                early_ffn_dim=896,
                conv_kernel=15,
                stem_c2d=24,
                stem_c_aux=64,
                token_drop_ratio=0.45,
                with_teacher_heads=with_teacher_heads,
            )
        raise ValueError(f"Unknown showdown backbone_type {backbone_type!r}; expected one of {BACKBONE_TYPES}")

    @classmethod
    def upper_ablation_preset(cls, candidate_name: str, *, with_teacher_heads: bool = True) -> EncoderV2Config:
        """Parameter-matched (~22.5M serving) #580 upper-Transformer ablation presets on `hybrid_diffv2`."""
        name = candidate_name.strip().lower()
        base = cls.showdown_preset("hybrid_diffv2_drop45", with_teacher_heads=with_teacher_heads)
        base.use_qk_norm = True
        if name == "hybrid_diffv2_drop45_qknorm":
            return base
        if name == "hybrid_diffv2_drop60_qknorm":
            base.token_drop_ratio = 0.60
            return base
        if name == "hybrid_diffv2_drop45_attnres_qknorm":
            base.use_block_attnres = True
            base.attnres_block_size = 3
            return base
        if name == "hybrid_diffv2_drop45_looped_upper_qknorm":
            # Matched serving params (9 physical upper layers: 3 entry + 3 core x T=2 + 3 exit = 12 eff. layers)
            base.loop_upper_repeats = 2
            base.loop_upper_entry = 3
            base.loop_upper_exit = 3
            base.loop_lora_rank = 8
            return base
        raise ValueError(
            f"Unknown upper ablation candidate {candidate_name!r}; expected one of {UPPER_ABLATION_CANDIDATES}"
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mrl_dims"] = list(self.mrl_dims)
        return d


class EigenRhythmEncoderV2(nn.Module):
    """Modular Wave 3 standalone audio encoder supporting all 4 DIFF V2 backbone architectures."""

    def __init__(self, cfg: EncoderV2Config):
        super().__init__()
        self.cfg = cfg
        c = self.cfg
        self.token_drop_ratio = float(c.token_drop_ratio)

        self.frontend = StereoMultiResFrontend(
            sample_rate=c.sample_rate,
            hop_length=c.hop_length,
            n_fft=c.n_fft,
            n_mels_mid=c.n_mels_mid,
            n_mels_side=c.n_mels_side,
            n_cqt_bins=c.n_cqt_bins,
            n_energy_feats=c.n_energy_feats,
        )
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

        # Optional early local ConvNeXt1D blocks (run on full sequence before token dropping)
        self.early_layers = nn.ModuleList([
            ConvNeXt1DBlock(c.d_model, c.early_ffn_dim, kernel_size=c.conv_kernel, dropout=c.dropout)
            for _ in range(int(c.n_early_layers))
        ])

        # Main attention backbone stack
        if c.backbone_type == "conformer_diffv2":
            self.layers = nn.ModuleList([
                RoPEConformerDiffV2Block(
                    c.d_model,
                    c.n_heads,
                    c.ffn_dim,
                    c.conv_kernel,
                    c.dropout,
                    n_kv_heads=c.n_kv_heads,
                    use_qk_norm=c.use_qk_norm,
                )
                for _ in range(int(c.n_layers))
            ])
        else:
            self.layers = nn.ModuleList([
                PureRoPEDiffV2Block(
                    c.d_model,
                    c.n_heads,
                    c.ffn_dim,
                    c.dropout,
                    n_kv_heads=c.n_kv_heads,
                    use_qk_norm=c.use_qk_norm,
                    use_esc=(bool(c.use_esc) and li >= int(c.esc_start_layer)),
                )
                for li in range(int(c.n_layers))
            ])

        self.use_block_attnres = bool(c.use_block_attnres)
        if self.use_block_attnres:
            eff_upper = c.n_effective_upper_layers
            self.attnres_block_size = max(1, min(int(c.attnres_block_size), max(1, eff_upper // 2)))
            n_gates = max(1, eff_upper // self.attnres_block_size)
            self.attnres_gates = nn.ModuleList([BlockAttnResGate(c.d_model) for _ in range(n_gates)])
        else:
            self.attnres_block_size = 0
            self.attnres_gates = nn.ModuleList()

        self.loop_upper_repeats = int(c.loop_upper_repeats)
        if self.loop_upper_repeats > 1:
            self.loop_adapters = nn.ModuleList([
                LoopStepLoRAAdapter(c.d_model, rank=int(c.loop_lora_rank))
                for _ in range(self.loop_upper_repeats)
            ])
        else:
            self.loop_adapters = nn.ModuleList()

        self.head_norms = nn.ModuleDict({
            k: RMSNorm(c.d_model)
            for k in ("stream", "gate", "mulan", "clap2", "cf", "dynamics")
        })

        n_tot_layers = c.total_backbone_layers
        self.use_layer_weighting = bool(c.use_layer_weighting)
        if self.use_layer_weighting:
            self.layer_w_stream = PerHeadLayerWeighting(n_tot_layers)
            self.layer_w_gate = PerHeadLayerWeighting(n_tot_layers)
            self.layer_w_mulan = PerHeadLayerWeighting(n_tot_layers)
            self.layer_w_clap2 = PerHeadLayerWeighting(n_tot_layers)
            self.layer_w_cf = PerHeadLayerWeighting(n_tot_layers)
            self.layer_w_dynamics = PerHeadLayerWeighting(n_tot_layers)
        else:
            self.layer_w_stream = None
            self.layer_w_gate = None
            self.layer_w_mulan = None
            self.layer_w_clap2 = None
            self.layer_w_cf = None
            self.layer_w_dynamics = None

        # Serving heads (identical contract to EigenRhythmEncoderV1 v1.2)
        self.stream_queries = nn.Parameter(torch.randn(c.n_streams, c.d_model) / math.sqrt(c.d_model))
        self.stream_projs = nn.ModuleList([
            nn.Sequential(RMSNorm(c.d_model), nn.Linear(c.d_model, c.compact_dim))
            for _ in range(c.n_streams)
        ])

        self.gate_queries = nn.Parameter(torch.randn(4, c.d_model) / math.sqrt(c.d_model))
        self.stem_id_emb = nn.Parameter(torch.randn(4, c.d_model) * 0.02)
        self.stem_gate_head = nn.Sequential(
            RMSNorm(c.d_model + 4),
            nn.Linear(c.d_model + 4, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, 1),
        )

        self.pool_mulan = AttentiveStatsPool(c.d_model)
        self.pool_clap2 = AttentiveStatsPool(c.d_model)
        self.pool_cf = AttentiveStatsPool(c.d_model)
        self.pool_dynamics = AttentiveStatsPool(c.d_model)

        self.mulan_head = nn.Sequential(
            RMSNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.mulan_dim),
        )

        clap2_mid = max(128, c.d_model // 2)
        self.clap2_head = nn.Sequential(
            RMSNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, clap2_mid),
            nn.SiLU(),
            nn.Linear(clap2_mid, c.clap2_dim),
        )

        cf_in = 2 * c.d_model + c.n_streams * c.compact_dim + 4
        self.cf_head = nn.Sequential(
            RMSNorm(cf_in),
            nn.Linear(cf_in, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.cf_dim),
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

        if c.with_teacher_heads:
            self.teacher_proj: TeacherDistillProjector | None = TeacherDistillProjector(
                c.compact_dim, c.n_streams, c.teacher_n_groups, c.teacher_omar_dim
            )
            self.pool_mert: AttentiveStatsPool | None = AttentiveStatsPool(c.d_model)
            self.mert_teacher_head: MERTTeacherProjector | None = MERTTeacherProjector(
                2 * c.d_model, n_groups=c.teacher_mert_groups, teacher_dim=c.teacher_mert_dim
            )
            self.svd_head: nn.Linear | None = nn.Linear(c.cf_dim, c.svd_dim, bias=False)
        else:
            self.teacher_proj = None
            self.pool_mert = None
            self.mert_teacher_head = None
            self.svd_head = None

    def set_token_drop_ratio(self, ratio: float) -> None:
        """Dynamically adjust training token-drop ratio (e.g., 0.45 -> 0.0 for final 15% unmasked tail)."""
        r = float(ratio)
        if not (0.0 <= r < 1.0):
            raise ValueError(f"token_drop_ratio must be in [0, 1), got {ratio}")
        self.token_drop_ratio = r

    def _segment_reshape(self, x: torch.Tensor, k: int) -> torch.Tensor:
        B, T, D = x.shape
        rem = T % k
        if rem != 0:
            pad_n = k - rem
            tail = x[:, -1:, :].expand(B, pad_n, D)
            x = torch.cat([x, tail], dim=1)
            T = T + pad_n
        return x.reshape(B, k, T // k, D)

    def _stream_attend(self, h_seq: torch.Tensor, k: int, queries: torch.Tensor | None = None) -> torch.Tensor:
        h_seg = self._segment_reshape(h_seq, k)
        q_mat = self.stream_queries if queries is None else queries
        q_scale = 1.0 / math.sqrt(self.cfg.d_model)
        att_logits = torch.matmul(h_seg, q_mat.transpose(0, 1)) * q_scale
        att_w = torch.softmax(att_logits, dim=2)
        return torch.matmul(att_w.transpose(-2, -1), h_seg).transpose(1, 2).contiguous()

    def forward_features(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        *,
        return_teacher: bool = False,
        pos_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass from precomputed STFT features `(B, 240, T_f)` + `aux_stats (B, T_f, 4)`."""
        c = self.cfg
        K = c.temporal_k

        h = self.stem(feats)  # (B, T_seq, d_model)
        B, T_seq, _ = h.shape
        x_0_norm = _parameter_free_rmsnorm(h) if bool(c.use_esc) else None

        if T_seq <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(T_seq, c.d_model // c.n_heads)
            cos, sin = cos.to(h.device, h.dtype), sin.to(h.device, h.dtype)

        # 1. Optional early local ConvNeXt1D blocks run at full sequence resolution
        early_outs: list[torch.Tensor] = []
        for eblk in self.early_layers:
            h = eblk(h)
            early_outs.append(h)

        # 2. Optional AudioMAE token dropping before the pure-Transformer upper stack
        # Never drop during ONNX export or eval unless explicit pos_ids were supplied for testing
        active_pos_ids: torch.Tensor | None = None
        if not torch.onnx.is_in_onnx_export():
            if pos_ids is not None:
                active_pos_ids = pos_ids.to(device=h.device, dtype=torch.long)
            elif self.training and self.token_drop_ratio > 0.0 and c.backbone_type != "conformer_diffv2":
                active_pos_ids = sample_token_drop_indices(
                    B,
                    T_seq,
                    self.token_drop_ratio,
                    n_segments=K if c.stratified_segment_drop else None,
                    device=h.device,
                )

        if active_pos_ids is not None:
            h = gather_sequence_tokens(h, active_pos_ids)
            if x_0_norm is not None:
                x_0_norm = gather_sequence_tokens(x_0_norm, active_pos_ids)
            layer_outs: list[torch.Tensor] = [gather_sequence_tokens(eo, active_pos_ids) for eo in early_outs]
        else:
            layer_outs = list(early_outs)

        # 3. Main DIFF V2 backbone layers (with optional middle-block looping & Block AttnRes)
        block_states: list[torch.Tensor] = [h] if self.use_block_attnres else []
        upper_idx = 0
        gate_idx = 0

        def _apply_upper_block(cur: torch.Tensor, blk: nn.Module) -> torch.Tensor:
            nonlocal upper_idx, gate_idx
            if x_0_norm is not None and isinstance(blk, PureRoPEDiffV2Block) and blk.use_esc:
                cur = blk(cur, cos, sin, pos_ids=active_pos_ids, x_0_norm=x_0_norm)
            else:
                cur = blk(cur, cos, sin, pos_ids=active_pos_ids)
            upper_idx += 1
            if (
                self.use_block_attnres
                and (upper_idx % self.attnres_block_size == 0)
                and gate_idx < len(self.attnres_gates)
            ):
                block_states.append(cur)
                cur = self.attnres_gates[gate_idx](cur, block_states)
                gate_idx += 1
            layer_outs.append(cur)
            return cur

        if self.loop_upper_repeats == 1:
            for blk in self.layers:
                h = _apply_upper_block(h, blk)
        else:
            n_entry = int(c.loop_upper_entry)
            core_end = int(c.n_layers) - int(c.loop_upper_exit)
            for idx in range(n_entry):
                h = _apply_upper_block(h, self.layers[idx])
            for loop_idx in range(self.loop_upper_repeats):
                h = self.loop_adapters[loop_idx](h)
                for idx in range(n_entry, core_end):
                    h = _apply_upper_block(h, self.layers[idx])
            for idx in range(core_end, int(c.n_layers)):
                h = _apply_upper_block(h, self.layers[idx])

        # 4. Per-head learned layer weighting & dedicated head norms
        if self.use_layer_weighting:
            stacked = torch.stack(layer_outs, dim=1)  # (B, L_tot, T_cur, D)
            h_stream = self.head_norms["stream"](self.layer_w_stream(stacked))
            h_gate = self.head_norms["gate"](self.layer_w_gate(stacked))
            h_mulan = self.head_norms["mulan"](self.layer_w_mulan(stacked))
            h_clap2 = self.head_norms["clap2"](self.layer_w_clap2(stacked))
            h_cf = self.head_norms["cf"](self.layer_w_cf(stacked))
            h_dyn = self.head_norms["dynamics"](self.layer_w_dynamics(stacked))
        else:
            h_stream = self.head_norms["stream"](h)
            h_gate = self.head_norms["gate"](h)
            h_mulan = self.head_norms["mulan"](h)
            h_clap2 = self.head_norms["clap2"](h)
            h_cf = self.head_norms["cf"](h)
            h_dyn = self.head_norms["dynamics"](h)

        # 5. Serving heads (exact v1.2 serving contract)
        stream_h = self._stream_attend(h_stream, K)
        stream_raw = torch.stack([proj(stream_h[:, s]) for s, proj in enumerate(self.stream_projs)], dim=1)
        stream_compact = F.normalize(stream_raw, dim=-1)

        aux_seg = self._segment_reshape(aux_stats, K).mean(dim=2)
        aux_global = torch.cat([aux_stats.mean(dim=1), aux_stats.amax(dim=1)], dim=-1)

        stems_only_h = self._stream_attend(h_gate, K, queries=self.gate_queries) + self.stem_id_emb.view(1, 4, 1, -1)
        aux_seg_rel = torch.cat(
            [aux_seg[:, :, 0:1] - aux_seg[:, :, 0:1].mean(dim=1, keepdim=True), aux_seg[:, :, 1:]],
            dim=-1,
        )
        aux_k_exp = aux_seg_rel.unsqueeze(1).expand(-1, 4, -1, -1)
        gate_in = torch.cat([stems_only_h, aux_k_exp], dim=-1)
        stem_active_logits = self.stem_gate_head(gate_in).squeeze(-1).transpose(1, 2).contiguous()
        stem_active = torch.sigmoid(stem_active_logits)
        stem_active_chunk = stem_active.mean(dim=1)

        g_mulan = self.pool_mulan(h_mulan)
        g_clap2 = self.pool_clap2(h_clap2)
        g_cf = self.pool_cf(h_cf)
        g_dyn = self.pool_dynamics(h_dyn)

        mulan_emb = F.normalize(self.mulan_head(g_mulan), dim=-1)
        clap2_emb = F.normalize(self.clap2_head(g_clap2), dim=-1)

        stream_summary = stream_compact.mean(dim=2).reshape(B, -1)
        cf_in = torch.cat([g_cf, stream_summary, stem_active_chunk], dim=-1)
        cf_emb = F.normalize(self.cf_head(cf_in), dim=-1)

        dynamics_16 = self.dynamics_head(torch.cat([g_dyn, aux_global], dim=-1))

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
        traj_delta = 0.25 * torch.tanh(self.trajectory_delta(torch.cat([g_dyn, traj_raw], dim=-1)))
        trajectory = traj_raw + traj_delta

        out: dict[str, torch.Tensor] = {
            "stream_compact": stream_compact,
            "stem_active_logits": stem_active_logits,
            "stem_active": stem_active,
            "stem_active_chunk": stem_active_chunk,
            "mulan_emb": mulan_emb,
            "clap2_emb": clap2_emb,
            "cf_emb": cf_emb,
            "dynamics_16": dynamics_16,
            "trajectory": trajectory,
        }

        if return_teacher and self.teacher_proj is not None:
            t_grp, t_mean = self.teacher_proj(stream_compact)
            out["stream_teacher_groups"] = t_grp
            out["stream_teacher"] = t_mean
        if return_teacher and self.mert_teacher_head is not None and self.pool_mert is not None:
            g_stream = self.pool_mert(h_stream)
            out["mert_teacher_groups"] = self.mert_teacher_head(g_stream)
        if return_teacher and self.svd_head is not None:
            out["cf_svd"] = F.normalize(self.svd_head(cf_emb), dim=-1)
        return out

    def forward_serving_features(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward_features(feats, aux_stats, return_teacher=False)
        return (
            out["stream_compact"],
            out["stem_active"],
            out["mulan_emb"],
            out["clap2_emb"],
            out["cf_emb"],
            out["dynamics_16"],
            out["trajectory"],
        )

    def forward_serving(
        self, audio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, aux_stats = self.frontend(audio)
        return self.forward_serving_features(feats, aux_stats)

    def forward(
        self,
        audio: torch.Tensor,
        *,
        return_teacher: bool = False,
        pos_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        feats, aux_stats = self.frontend(audio)
        return self.forward_features(feats, aux_stats, return_teacher=return_teacher, pos_ids=pos_ids)

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        teacher_only = 0
        for mod in (self.teacher_proj, self.pool_mert, self.mert_teacher_head, self.svd_head):
            if mod is not None:
                teacher_only += sum(p.numel() for p in mod.parameters())
        serving = total - teacher_only
        backbone = (
            sum(p.numel() for p in self.layers.parameters())
            + sum(p.numel() for p in self.early_layers.parameters())
            + sum(p.numel() for p in self.attnres_gates.parameters())
            + sum(p.numel() for p in self.loop_adapters.parameters())
        )
        stem = sum(p.numel() for p in self.stem.parameters()) + sum(p.numel() for p in self.frontend.parameters())
        heads = serving - backbone - stem
        return {
            "serving": serving,
            "teacher_only": teacher_only,
            "total": total,
            "stem_and_frontend": stem,
            "backbone": backbone,
            "serving_heads": heads,
        }


class EncoderV2ServingWrapper(nn.Module):
    """Thin external-STFT ONNX export wrapper exposing strictly the 7 serving tensors."""

    def __init__(self, encoder: EigenRhythmEncoderV2, *, external_stft: bool = True):
        super().__init__()
        self.encoder = encoder
        self.external_stft = bool(external_stft)

    def forward(
        self,
        x: torch.Tensor,
        aux_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.external_stft:
            assert aux_stats is not None, "aux_stats required when external_stft=True"
            return self.encoder.forward_serving_features(x, aux_stats)
        return self.encoder.forward_serving(x)


def build_encoder_v2(backbone_type: str, *, with_teacher_heads: bool = True) -> EigenRhythmEncoderV2:
    """Factory helper for all Wave 3 showdown (#579) and upper-ablation (#580) architectures."""
    bt = backbone_type.strip().lower()
    if bt in UPPER_ABLATION_CANDIDATES:
        cfg = EncoderV2Config.upper_ablation_preset(bt, with_teacher_heads=with_teacher_heads)
    else:
        cfg = EncoderV2Config.showdown_preset(bt, with_teacher_heads=with_teacher_heads)
    return EigenRhythmEncoderV2(cfg)


def estimate_encoder_v2_step_flops(
    cfg: EncoderV2Config,
    batch_size: int,
    *,
    seq_len: int = 240,
    active_drop_ratio: float | None = None,
) -> float:
    """Estimate total forward + backward (`3x fwd`) floating-point ops per training step.

    Counts exact dense GEMM, Conv2d stem, Conv1d depthwise/pointwise, DIFF V2 QK^T/AV attention,
    SwiGLU FFN, and serving/teacher head FLOPs (2 FLOPs per MAC) so MFU % is apples-to-apples
    across Conformer, Pure Transformer, and 45%-token-dropped Hybrid runs.
    """
    B = int(batch_size)
    T_full = int(seq_len)
    dr = float(cfg.token_drop_ratio if active_drop_ratio is None else active_drop_ratio)
    if cfg.backbone_type == "conformer_diffv2" or dr <= 0.0:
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
    T_frames = T_full * 6

    fwd = 0.0

    # 1. FreqTimeConv2dStem (Mid 2D + CQT 2D + Aux 1D + fuse linear)
    c1 = max(8, cfg.stem_c2d // 2)
    c2 = cfg.stem_c2d
    ca = cfg.stem_c_aux
    # Mid: (96, T_frames) -> (48, T_frames/2) -> (16, T_full)
    fwd += 2.0 * B * (1 * c1 * 3 * 5 * 48 * (T_frames // 2) + c1 * c2 * 3 * 5 * 16 * T_full)
    # CQT: (84, T_frames) -> (42, T_frames/2) -> (14, T_full)
    fwd += 2.0 * B * (1 * c1 * 3 * 5 * 42 * (T_frames // 2) + c1 * c2 * 3 * 5 * 14 * T_full)
    # Aux 1D: (60, T_frames) -> (ca, T_frames/2) -> (ca, T_full)
    aux_in = cfg.n_mels_side + cfg.n_energy_feats
    fwd += 2.0 * B * (aux_in * ca * 5 * (T_frames // 2) + ca * ca * 5 * T_full)
    # Fuse projection: ((16+14)*c2 + ca) -> D
    fuse_in = (16 + 14) * c2 + ca
    fwd += 2.0 * B * T_full * fuse_in * D

    # 2. Early ConvNeXt1D blocks (full T_full)
    for _ in range(int(cfg.n_early_layers)):
        # depthwise conv + SwiGLU (w12: D->2*early_ffn, w3: early_ffn->D)
        fwd += 2.0 * B * T_full * (D * k_conv + 3 * D * int(cfg.early_ffn_dim))

    # 3. Main DIFF V2 layers (at T_upper; uses effective upper depth for looped stacks)
    q_dim = H * Dh
    kv_dim = Hkv * Dh
    eff_upper = cfg.n_effective_upper_layers
    for _ in range(eff_upper):
        # DIFF V2 attention linear projections: q(2*q_dim), k(2*kv_dim), v(kv_dim), lam(H), out(D)
        attn_proj = D * (2 * q_dim + 2 * kv_dim + kv_dim + H + D)
        # DIFF V2 attention matmuls: 2x (Q @ K^T + A @ V) = 4 * H * T_upper^2 * Dh
        attn_qk_av = 2.0 * (2 * H * T_upper * T_upper * Dh)
        fwd += 2.0 * B * (T_upper * attn_proj + attn_qk_av)

        if cfg.backbone_type == "conformer_diffv2":
            # 2x Macaron SwiGLU FFN
            fwd += 2.0 * B * T_upper * (2 * 3 * D * ffn)
            # ConformerConvModule: pw1 (D->2D) + dw (D*k) + pw2 (D->D)
            fwd += 2.0 * B * T_upper * (3 * D * D + D * k_conv)
        else:
            # 1x SwiGLU FFN
            fwd += 2.0 * B * T_upper * (3 * D * ffn)

    if int(cfg.loop_upper_repeats) > 1:
        # Per-loop rank-r adapter: down (D -> r) + up (r -> D)
        fwd += 2.0 * B * T_upper * int(cfg.loop_upper_repeats) * (2 * D * int(cfg.loop_lora_rank))

    if bool(cfg.use_block_attnres):
        bs = max(1, min(int(cfg.attnres_block_size), max(1, eff_upper // 2)))
        n_gates = max(1, eff_upper // bs)
        for gi in range(n_gates):
            n_prev = gi + 2  # initial state + (gi + 1) completed blocks
            # q_proj (D->D) + dot-products (n_prev * D) + weighted sum (n_prev * D)
            fwd += 2.0 * B * T_upper * (D * D + 2 * n_prev * D)

    # 4. Serving + Teacher heads (approximate dominant linear ops)
    fwd += 2.0 * B * (
        T_upper * (4 * (D * (D // 2) + (D // 2)))  # 4x AttentiveStatsPool
        + cfg.n_streams * cfg.temporal_k * D * cfg.compact_dim  # stream_projs
        + 2 * D * D + D * cfg.mulan_dim  # mulan_head
        + 2 * D * (D // 2) + (D // 2) * cfg.clap2_dim  # clap2_head
        + (2 * D + cfg.n_streams * cfg.compact_dim + 4) * D + D * cfg.cf_dim  # cf_head
        + (2 * D + 8) * (D // 2) + (D // 2) * cfg.dynamics_dim  # dynamics_head
    )
    if cfg.with_teacher_heads:
        fwd += 2.0 * B * (
            cfg.n_streams * cfg.temporal_k * cfg.compact_dim * cfg.teacher_omar_dim * (1 + cfg.teacher_n_groups)
            + 2 * D * cfg.teacher_mert_dim * cfg.teacher_mert_groups
            + cfg.cf_dim * cfg.svd_dim
        )

    # Standard fwd + bwd training multiplier (~3x fwd FLOPs)
    return float(3.0 * fwd)
