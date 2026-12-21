"""EigenRhythmEncoderV1 (v1.2): Two-Tier Standalone Foundation Audio Encoder (Zero HTDemucs at Inference).

Battle-hardened v1.2 upgrades over v1.1:
  - External-STFT ONNX serving (`forward_features(feats, aux_stats)` + PocketFFT `extract_stft_features_numpy`)
    eliminating ORT's slow CPU `STFT` op and making the serving graph 100% static-shape Hexagon HTP native
  - 2D Freq-Time Conv stem (`FreqTimeConv2dStem`) over Mid-Mel (96) + CQT (84) fused with Side-Mel (48) +
    energy (12) for native pitch-shift / harmonic-transposition invariance
  - Matched-parameter SwiGLU Macaron FFN + pure-PyTorch `RMSNorm` everywhere (zero `LayerNorm` / `BatchNorm`)
  - Grouped-Query Attention (`GQA`: `12` Q / `4` KV heads on `base`, `6` Q / `2` KV heads on `nano`, `head_dim=64`)
    with RMSNorm `QK-Norm` + real-valued RoPE for clean Hexagon/CPU vector lanes & fast FlashAttention training
  - `clap2_emb` (`512-d`, whitened `drop_pc1=True, power=0.50`) promoted from training-only to a serving head
    with dedicated `PerHeadLayerWeighting` so `CLAP2-L`'s 0-play sticky lift & text steering survive at serving
  - Per-head learned `WavLM`/`MERT`-style softmax layer-weighting + Matryoshka (`MRL`) `[64, 128, 256]` `cf_emb`

Config tiers:
  - `base` (~112M serving params, 100-125M tier): desktop/laptop local inference (CPU / GPU / NPU / ONNX).
  - `nano` (~18M serving params, 15-20M tier): phone / ultra-fast local ONNX INT8 tier.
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

STREAM_NAMES = ("mix", "drums", "bass", "other", "vocals")
STEM_NAMES = ("drums", "bass", "other", "vocals")
TRAJECTORY_NAMES = (
    "bar_switchup",
    "section_evolution",
    "peak_drop_jump",
    "stem_breathing",
    "crest_punch",
    "stereo_width",
)
MRL_CF_DIMS: tuple[int, ...] = (64, 128, 256)
VERIFIED_STAGE1_TEACHER_NAMES: tuple[str, ...] = (
    "MuQ-MuLan",
    "CLAP2-L",
    "MERT-v1-330M",
    "OMAR-RQ-mix",
    "OMAR-RQ-4stems",
)


@dataclass
class EncoderV1Config:
    tier: str = "base"
    arch_version: str = "v1.2"
    sample_rate: int = SAMPLE_RATE
    hop_length: int = HOP_LENGTH
    chunk_samples: int = CHUNK_SAMPLES
    n_fft: int = FUSED_N_FFT
    # Front-end dimensions
    n_mels_mid: int = 96
    n_mels_side: int = 48
    n_cqt_bins: int = 84
    n_energy_feats: int = 12
    # 2D Freq-Time Conv stem channels
    stem_c2d: int = 48
    stem_c_aux: int = 128
    # Conformer backbone (RoPE GQA + QK-Norm + SwiGLU + RMSNorm + Per-Head Layer Weighting)
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int | None = 4
    ffn_dim: int = 1152
    conv_kernel: int = 15
    subsampling_mid: int = 384  # retained for config compatibility
    dropout: float = 0.1
    max_seq_len: int = 1024
    use_qk_norm: bool = True
    use_layer_weighting: bool = True
    # Factorized serving output dimensions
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
    teacher_clap2_dim: int = 512  # alias kept for backward compatibility
    teacher_mert_dim: int = 1024
    teacher_mert_groups: int = 3
    svd_dim: int = 64
    with_teacher_heads: bool = True

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            self.n_kv_heads = self.n_heads

    @classmethod
    def base(cls, *, with_teacher_heads: bool = True) -> EncoderV1Config:
        """~112M serving params (100-125M tier), GQA 12Q/4KV (head_dim=64), SwiGLU 1152."""
        return cls(
            tier="base",
            arch_version="v1.2",
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=4,
            ffn_dim=1152,
            conv_kernel=15,
            stem_c2d=48,
            stem_c_aux=128,
            subsampling_mid=384,
            dropout=0.1,
            with_teacher_heads=with_teacher_heads,
        )

    @classmethod
    def nano(cls, *, with_teacher_heads: bool = True) -> EncoderV1Config:
        """~18M serving params (15-20M tier), GQA 6Q/2KV (head_dim=64), SwiGLU 448."""
        return cls(
            tier="nano",
            arch_version="v1.2",
            d_model=384,
            n_layers=8,
            n_heads=6,
            n_kv_heads=2,
            ffn_dim=448,
            conv_kernel=15,
            stem_c2d=24,
            stem_c_aux=64,
            subsampling_mid=256,
            dropout=0.1,
            with_teacher_heads=with_teacher_heads,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mrl_dims"] = list(self.mrl_dims)
        return d


def extract_mrl_prefixes(
    cf_emb: torch.Tensor,
    dims: tuple[int, ...] = MRL_CF_DIMS,
) -> dict[int, torch.Tensor]:
    """Slice and L2-normalize Matryoshka (`MRL`) nested `[64, 128, 256]` prefixes from `cf_emb`."""
    max_d = int(cf_emb.shape[-1])
    out: dict[int, torch.Tensor] = {}
    for d in dims:
        di = int(d)
        if 0 < di <= max_d:
            out[di] = F.normalize(cf_emb[..., :di], dim=-1)
    return out


def _build_rope_cache(max_len: int, head_dim: int, base: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute real-valued RoPE cos/sin tables of shape `(1, 1, max_len, head_dim // 2)`."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    pos = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (max_len, half)
    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # (1, 1, max_len, half)
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply real-valued rotary position embedding to `(B, H, T, D)` tensor."""
    t = x.shape[2]
    c = cos[:, :, :t, :].to(dtype=x.dtype)
    s = sin[:, :, :t, :].to(dtype=x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RMSNorm(nn.Module):
    """RMSNorm using fused `F.rms_norm` at runtime and pure-PyTorch fp32 path during ONNX export (V12-01 safe)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export():
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.dim,), w, self.eps)
        xf = x.float()
        rms_inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((xf * rms_inv) * self.weight.float()).to(x.dtype)


class PerHeadLayerWeighting(nn.Module):
    """WavLM/MERT-style learned softmax layer weighting over all `L` Conformer blocks (`L` floats/head)."""

    def __init__(self, num_layers: int):
        super().__init__()
        self.num_layers = int(num_layers)
        self.logits = nn.Parameter(torch.zeros(self.num_layers))

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=0)

    def forward(self, stacked_layers: torch.Tensor) -> torch.Tensor:
        """Aggregate `stacked_layers: (B, L, T, D)` -> `(B, T, D)` via learned softmax weights."""
        w = torch.softmax(self.logits.float(), dim=0).to(dtype=stacked_layers.dtype)  # (L,)
        return (stacked_layers * w.view(1, self.num_layers, 1, 1)).sum(dim=1, dtype=stacked_layers.dtype)


def _conv_out_len(length: int, kernel: int, stride: int, padding: int) -> int:
    return (length + 2 * padding - kernel) // stride + 1


class FreqTimeConv2dStem(nn.Module):
    """2D Freq-Time Conv stem over Mid-Mel (96) + CQT (84) fused with Side-Mel (48) + Energy (12).

    Provides native pitch-shift / harmonic-transposition equivariance on the 2D time-frequency
    planes while preserving exact 6x temporal subsampling: 96 Hz (1,440 frames) -> 16 Hz (240 tokens).
    """

    def __init__(
        self,
        n_mels_mid: int,
        n_mels_side: int,
        n_cqt_bins: int,
        n_energy_feats: int,
        c2d: int,
        c_aux: int,
        d_model: int,
    ):
        super().__init__()
        self.n_mels_mid = int(n_mels_mid)
        self.n_mels_side = int(n_mels_side)
        self.n_cqt_bins = int(n_cqt_bins)
        self.n_energy_feats = int(n_energy_feats)
        self.in_channels = self.n_mels_mid + self.n_mels_side + self.n_cqt_bins + self.n_energy_feats
        c1 = max(8, int(c2d) // 2)
        c2 = int(c2d)
        ca = int(c_aux)

        # Independent per-stream channel calibration inside ONNX graph (V12-02: prevents mono side_mel=0 shifting mid/cqt std!)
        self.mid_feat_norm = RMSNorm(self.n_mels_mid)
        self.side_feat_norm = RMSNorm(self.n_mels_side)
        self.cqt_feat_norm = RMSNorm(self.n_cqt_bins)
        self.energy_feat_norm = RMSNorm(self.n_energy_feats)

        # Mid-Mel 2D Conv branch: (B, 1, 96, T) -> (B, c1, 48, T/2) -> (B, c2, 16, T/6)
        self.mid_conv1 = nn.Conv2d(1, c1, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2))
        self.mid_norm1 = RMSNorm(c1)
        self.mid_conv2 = nn.Conv2d(c1, c2, kernel_size=(3, 5), stride=(3, 3), padding=(1, 2))
        self.mid_norm2 = RMSNorm(c2)

        # CQT 2D Conv branch: (B, 1, 84, T) -> (B, c1, 42, T/2) -> (B, c2, 14, T/6)
        self.cqt_conv1 = nn.Conv2d(1, c1, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2))
        self.cqt_norm1 = RMSNorm(c1)
        self.cqt_conv2 = nn.Conv2d(c1, c2, kernel_size=(3, 5), stride=(3, 3), padding=(1, 2))
        self.cqt_norm2 = RMSNorm(c2)

        # Side-Mel (48) + Energy/Crest/Stereo (12) = 60 channels -> 6x temporal 1D Conv branch
        aux_in = self.n_mels_side + self.n_energy_feats
        self.aux_conv1 = nn.Conv1d(aux_in, ca, kernel_size=5, stride=2, padding=2)
        self.aux_norm1 = RMSNorm(ca)
        self.aux_conv2 = nn.Conv1d(ca, ca, kernel_size=5, stride=3, padding=2)
        self.aux_norm2 = RMSNorm(ca)

        mid_f = _conv_out_len(_conv_out_len(self.n_mels_mid, 3, 2, 1), 3, 3, 1)
        cqt_f = _conv_out_len(_conv_out_len(self.n_cqt_bins, 3, 2, 1), 3, 3, 1)
        fuse_in = (mid_f + cqt_f) * c2 + ca

        self.fuse_norm = RMSNorm(fuse_in)
        self.fuse_proj = nn.Linear(fuse_in, d_model)
        self.out_norm = RMSNorm(d_model)
        self.act = nn.SiLU()

    def _run_2d_branch(
        self,
        x2d: torch.Tensor,
        conv1: nn.Conv2d,
        norm1: RMSNorm,
        conv2: nn.Conv2d,
        norm2: RMSNorm,
    ) -> torch.Tensor:
        h = conv1(x2d)  # (B, c1, F1, T1)
        h = self.act(norm1(h.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        h = conv2(h)    # (B, c2, F2, T2)
        h = self.act(norm2(h.permute(0, 2, 3, 1)))  # (B, F2, T2, c2)
        B, F2, T2, C2 = h.shape
        return h.permute(0, 2, 1, 3).reshape(B, T2, F2 * C2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`(B, 240, T_frames)` -> `(B, T_seq, d_model)` with strict per-stream normalization (mono/stereo invariant)."""
        i0 = self.n_mels_mid
        i1 = i0 + self.n_mels_side
        i2 = i1 + self.n_cqt_bins

        mid_mel = self.mid_feat_norm(x[:, :i0, :].transpose(1, 2)).transpose(1, 2).unsqueeze(1)    # (B, 1, 96, T)
        # Preserve frontend `side_gate` attenuation: floor RMS denominator at 1.0 so true stereo
        # (rms ~ 1) stays unit-calibrated while gated near-mono codec noise (rms << 1) is never
        # amplified back up by scale-invariant RMSNorm(eps=1e-6).
        side_in = x[:, i0:i1, :].transpose(1, 2)
        side_f = side_in.float()
        side_rms = torch.sqrt(side_f.pow(2).mean(dim=-1, keepdim=True) + self.side_feat_norm.eps)
        side_mel = (
            (side_f / torch.clamp(side_rms, min=1.0)) * self.side_feat_norm.weight.float()
        ).to(side_in.dtype).transpose(1, 2)                                                        # (B, 48, T)
        cqt_log = self.cqt_feat_norm(x[:, i1:i2, :].transpose(1, 2)).transpose(1, 2).unsqueeze(1)  # (B, 1, 84, T)
        energy = self.energy_feat_norm(x[:, i2:, :].transpose(1, 2)).transpose(1, 2)               # (B, 12, T)

        h_mid = self._run_2d_branch(mid_mel, self.mid_conv1, self.mid_norm1, self.mid_conv2, self.mid_norm2)
        h_cqt = self._run_2d_branch(cqt_log, self.cqt_conv1, self.cqt_norm1, self.cqt_conv2, self.cqt_norm2)

        h_aux = self.aux_conv1(torch.cat([side_mel, energy], dim=1))
        h_aux = self.act(self.aux_norm1(h_aux.transpose(1, 2))).transpose(1, 2)
        h_aux = self.aux_conv2(h_aux)
        h_aux = self.act(self.aux_norm2(h_aux.transpose(1, 2)))  # (B, T_seq, c_aux)

        fused = torch.cat([h_mid, h_cqt, h_aux], dim=-1)
        return self.act(self.out_norm(self.fuse_proj(self.fuse_norm(fused))))


ConvSubsamplingStem = FreqTimeConv2dStem


class RoPEGQAAttention(nn.Module):
    """Grouped-Query Self-Attention with RMSNorm QK-Norm + real-valued RoPE (ONNX/Hexagon/FlashAttn friendly)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        dropout: float = 0.1,
        *,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} not divisible by n_heads={n_heads}"
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads if n_kv_heads is not None else n_heads)
        assert self.n_heads % self.n_kv_heads == 0, (
            f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}"
        )
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        assert self.head_dim % 2 == 0, f"head_dim={self.head_dim} must be even for RoPE"
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.dropout = float(dropout)
        self.use_qk_norm = bool(use_qk_norm)

        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(self.d_model, self.q_dim + 2 * self.kv_dim)
        self.q_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x)
        q, k, v = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)       # (B, Hq, T, Dh)
        k = k.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)    # (B, Hkv, T, Dh)
        v = v.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)    # (B, Hkv, T, Dh)

        q = _apply_rope(self.q_norm(q), cos, sin)
        k = _apply_rope(self.k_norm(k), cos, sin)

        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim).reshape(
                B, self.n_heads, T, self.head_dim
            )
            v = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim).reshape(
                B, self.n_heads, T, self.head_dim
            )

        if torch.onnx.is_in_onnx_export():
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = self.attn_drop(torch.softmax(attn, dim=-1))
            out = torch.matmul(attn, v)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False
            )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out_drop(self.out_proj(out))


RoPEMultiHeadAttention = RoPEGQAAttention


class ConformerConvModule(nn.Module):
    """Conformer depthwise-separable local convolution module (RMSNorm, zero BatchNorm/LayerNorm)."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.norm = RMSNorm(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.pw1(x).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)  # GLU
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.act(self.norm(h))
        return self.drop(self.pw2(h))


class SwiGLUConformerFFN(nn.Module):
    """Matched-parameter Macaron SwiGLU feed-forward module with fused gate+up projection."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * ffn_dim)
        self.drop1 = nn.Dropout(dropout)
        self.w3 = nn.Linear(ffn_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w12(x).chunk(2, dim=-1)
        return self.drop2(self.w3(self.drop1(F.silu(gate) * up)))


ConformerFFN = SwiGLUConformerFFN


class RoPEConformerBlock(nn.Module):
    """Order-aware Macaron Conformer block: SwiGLU + RoPE GQA QK-Norm + Depthwise Conv + RMSNorm everywhere."""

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
    ):
        super().__init__()
        self.ln_ff1 = RMSNorm(d_model)
        self.ff1 = SwiGLUConformerFFN(d_model, ffn_dim, dropout)

        self.ln_attn = RMSNorm(d_model)
        self.attn = RoPEGQAAttention(
            d_model, n_heads, n_kv_heads=n_kv_heads, dropout=dropout, use_qk_norm=use_qk_norm
        )

        self.ln_conv = RMSNorm(d_model)
        self.conv = ConformerConvModule(d_model, conv_kernel, dropout)

        self.ln_ff2 = RMSNorm(d_model)
        self.ff2 = SwiGLUConformerFFN(d_model, ffn_dim, dropout)

        self.ln_out = RMSNorm(d_model)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ln_ff1(x))
        x = x + self.attn(self.ln_attn(x), cos, sin)
        x = x + self.conv(self.ln_conv(x))
        x = x + 0.5 * self.ff2(self.ln_ff2(x))
        return self.ln_out(x)


class AttentiveStatsPool(nn.Module):
    """Attentive mean + std pooling over sequence `(B, T, D)` -> `(B, 2 * D)`."""

    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    @staticmethod
    def _stats_pool_fp32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean = (xf * w).sum(dim=1)
        var = ((xf - mean.unsqueeze(1)).pow(2) * w).sum(dim=1)
        std = torch.sqrt(var.clamp(min=0.0) + 1e-6)
        return torch.cat([mean, std], dim=-1).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(x).float(), dim=1)  # (B, T, 1)
        dev_type = x.device.type
        ac_avail = dev_type in ("cuda", "cpu", "xla", "mps", "xpu", "hpu", "ipu")
        ac_fp16 = (
            ac_avail
            and torch.is_autocast_enabled(dev_type)
            and torch.get_autocast_dtype(dev_type) == torch.float16
        )
        if x.dtype == torch.float16 or ac_fp16:
            # fp16 max=65504 overflows x^2 on |x|>=256 (V12-01); disable autocast so variance stays fp32
            if ac_avail:
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    return self._stats_pool_fp32(x, w)
            return self._stats_pool_fp32(x, w)
        # bf16 (max=3.4e38) & fp32: avoid allocating two extra (B, T, D) fp32 activation tensors
        w_t = w.to(dtype=x.dtype).transpose(1, 2)  # (B, 1, T)
        mean = torch.bmm(w_t, x).squeeze(1)  # (B, D)
        diff = x - mean.unsqueeze(1)
        var = torch.bmm(w_t, diff * diff).squeeze(1).float()
        std = torch.sqrt(var.clamp(min=0.0) + 1e-6).to(dtype=x.dtype)
        return torch.cat([mean, std], dim=-1)


class TeacherDistillProjector(nn.Module):
    """AM-RADIO-style lightweight teacher-space adaptor heads (Stage 1 distillation only).

    Projects compact 256-d 5-stream embeddings into OMAR-RQ's 3-depth-group 1024-d teacher space
    (`(B, 5, K, 3, 1024)`) and mean-group 1024-d space (`(B, 5, K, 1024)`). Excluded from ONNX
    serving graphs so inference stays compact and fast.
    """

    def __init__(self, compact_dim: int = 256, n_streams: int = 5, n_groups: int = 3, teacher_dim: int = 1024):
        super().__init__()
        self.n_streams = n_streams
        self.n_groups = n_groups
        self.teacher_dim = teacher_dim
        self.stream_projs = nn.ModuleList([
            nn.Sequential(RMSNorm(compact_dim), nn.Linear(compact_dim, teacher_dim, bias=False))
            for _ in range(n_streams)
        ])
        self.group_projs = nn.ModuleList([
            nn.Sequential(RMSNorm(compact_dim), nn.Linear(compact_dim, teacher_dim))
            for _ in range(n_groups)
        ])

    def forward(self, stream_compact: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B, 5, K, 256)` -> `(stream_teacher_groups (B, 5, K, G, 1024), stream_teacher_mean (B, 5, K, 1024))`."""
        per_s = [proj(stream_compact[:, s]) for s, proj in enumerate(self.stream_projs)]
        base = torch.stack(per_s, dim=1)  # (B, 5, K, 1024)
        grp_offsets = torch.stack([gp(stream_compact) for gp in self.group_projs], dim=3)  # (B, 5, K, G, 1024)
        grouped = base.unsqueeze(3) + grp_offsets
        return grouped, grouped.mean(dim=3)


class MERTTeacherProjector(nn.Module):
    """Stage 1 training-only projector into `MERT-v1-330M` 3 depth-group 1024-d teacher space."""

    def __init__(self, in_dim: int, n_groups: int = 3, teacher_dim: int = 1024):
        super().__init__()
        self.n_groups = int(n_groups)
        self.teacher_dim = int(teacher_dim)
        self.norm = RMSNorm(in_dim)
        self.group_heads = nn.ModuleList([nn.Linear(in_dim, teacher_dim) for _ in range(self.n_groups)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`(B, in_dim)` -> `(B, G=3, 1024)` L2-normalized per depth group."""
        h = self.norm(x)
        if torch.onnx.is_in_onnx_export():
            outs = torch.stack([head(h) for head in self.group_heads], dim=1)
        else:
            w_all = torch.cat([head.weight for head in self.group_heads], dim=0)
            b_all = (
                torch.cat([head.bias for head in self.group_heads], dim=0)
                if all(head.bias is not None for head in self.group_heads)
                else None
            )
            outs = F.linear(h, w_all, b_all).reshape(h.shape[0], self.n_groups, self.teacher_dim)
        return F.normalize(outs, dim=-1)


class EigenRhythmEncoderV1(nn.Module):
    """Standalone foundation audio encoder (v1.2) replacing HTDemucs + 4-teacher stack in one pass."""

    def __init__(self, cfg: EncoderV1Config | None = None):
        super().__init__()
        self.cfg = cfg or EncoderV1Config.base()
        c = self.cfg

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

        # RoPE cache buffer (non-persistent so checkpoints stay lean & deterministic)
        cos, sin = _build_rope_cache(c.max_seq_len, c.d_model // c.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.layers = nn.ModuleList([
            RoPEConformerBlock(
                c.d_model,
                c.n_heads,
                c.ffn_dim,
                c.conv_kernel,
                c.dropout,
                n_kv_heads=c.n_kv_heads,
                use_qk_norm=c.use_qk_norm,
            )
            for _ in range(c.n_layers)
        ])
        # Dedicated per-head-family RMSNorm (V12-04: decouples layer-weighted subspaces!)
        self.head_norms = nn.ModuleDict({
            k: RMSNorm(c.d_model)
            for k in ("stream", "gate", "mulan", "clap2", "cf", "dynamics")
        })

        # Per-head learned WavLM/MERT-style softmax layer-weighting (L floats per target head!)
        self.use_layer_weighting = bool(c.use_layer_weighting)
        if self.use_layer_weighting:
            self.layer_w_stream = PerHeadLayerWeighting(c.n_layers)
            self.layer_w_gate = PerHeadLayerWeighting(c.n_layers)
            self.layer_w_mulan = PerHeadLayerWeighting(c.n_layers)
            self.layer_w_clap2 = PerHeadLayerWeighting(c.n_layers)
            self.layer_w_cf = PerHeadLayerWeighting(c.n_layers)
            self.layer_w_dynamics = PerHeadLayerWeighting(c.n_layers)
        else:
            self.layer_w_stream = None
            self.layer_w_gate = None
            self.layer_w_mulan = None
            self.layer_w_clap2 = None
            self.layer_w_cf = None
            self.layer_w_dynamics = None

        # 1. 5-Stream Disentangled Temporal Sub-Token Head (mix, drums, bass, other, vocals) x K=6
        self.stream_queries = nn.Parameter(torch.randn(c.n_streams, c.d_model) / math.sqrt(c.d_model))
        self.stream_projs = nn.ModuleList([
            nn.Sequential(
                RMSNorm(c.d_model),
                nn.Linear(c.d_model, c.compact_dim),
            )
            for _ in range(c.n_streams)
        ])

        # 2. Per-stem, per-token RMS activity gate head (V12-04: dedicated gate_queries + stem_id_emb!)
        self.gate_queries = nn.Parameter(torch.randn(4, c.d_model) / math.sqrt(c.d_model))
        self.stem_id_emb = nn.Parameter(torch.randn(4, c.d_model) * 0.02)
        self.stem_gate_head = nn.Sequential(
            RMSNorm(c.d_model + 4),
            nn.Linear(c.d_model + 4, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, 1),
        )

        # Dedicated attentive stats pooling per global head family (V12-04)
        self.pool_mulan = AttentiveStatsPool(c.d_model)
        self.pool_clap2 = AttentiveStatsPool(c.d_model)
        self.pool_cf = AttentiveStatsPool(c.d_model)
        self.pool_dynamics = AttentiveStatsPool(c.d_model)

        # 3. MuQ-MuLan 512-d music-text alignment serving head
        self.mulan_head = nn.Sequential(
            RMSNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.mulan_dim),
        )

        # 4. CLAP2-L 512-d whitened audio-text serving head (~0.75 MB INT8 on base, ~0.35 MB on nano)
        clap2_mid = max(128, c.d_model // 2)
        self.clap2_head = nn.Sequential(
            RMSNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, clap2_mid),
            nn.SiLU(),
            nn.Linear(clap2_mid, c.clap2_dim),
        )

        # 5. Global CF taste-aligned MRL-nested [64, 128, 256] track embedding serving head
        cf_in = 2 * c.d_model + c.n_streams * c.compact_dim + 4
        self.cf_head = nn.Sequential(
            RMSNorm(cf_in),
            nn.Linear(cf_in, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.cf_dim),
        )

        # 6. Intra-track structural / dynamicity serving heads (16-d v2 dynamics + 6-d universal trajectory)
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

        # Optional Stage 1 / Stage 2 training-only teacher adaptor heads (NEVER in ONNX serving graph!)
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

    def _segment_reshape(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Partition `(B, T, D)` evenly into `(B, K, W, D)` with clean tail pad if T % K != 0."""
        B, T, D = x.shape
        rem = T % k
        if rem != 0:
            pad_n = k - rem
            tail = x[:, -1:, :].expand(B, pad_n, D)
            x = torch.cat([x, tail], dim=1)
            T = T + pad_n
        return x.reshape(B, k, T // k, D)

    def _stream_attend(self, h_seq: torch.Tensor, k: int, queries: torch.Tensor | None = None) -> torch.Tensor:
        """Pool `(B, T, D)` into `S` streams over `K` segments -> `(B, S, K, D)`."""
        h_seg = self._segment_reshape(h_seq, k)  # (B, K, W, d_model)
        q_mat = self.stream_queries if queries is None else queries
        q_scale = 1.0 / math.sqrt(self.cfg.d_model)
        att_logits = torch.matmul(h_seg, q_mat.transpose(0, 1)) * q_scale
        att_w = torch.softmax(att_logits, dim=2)
        return torch.matmul(att_w.transpose(-2, -1), h_seg).transpose(1, 2).contiguous()

    def get_layer_weights(self) -> dict[str, list[float]]:
        """Inspect learned softmax layer weights per serving head (diagnostic / interpretability)."""
        if not self.use_layer_weighting:
            return {}
        return {
            "stream": [round(float(v), 4) for v in self.layer_w_stream.weights().detach().cpu()],
            "gate": [round(float(v), 4) for v in self.layer_w_gate.weights().detach().cpu()],
            "mulan": [round(float(v), 4) for v in self.layer_w_mulan.weights().detach().cpu()],
            "clap2": [round(float(v), 4) for v in self.layer_w_clap2.weights().detach().cpu()],
            "cf": [round(float(v), 4) for v in self.layer_w_cf.weights().detach().cpu()],
            "dynamics": [round(float(v), 4) for v in self.layer_w_dynamics.weights().detach().cpu()],
        }

    def forward_features(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        *,
        return_teacher: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass from precomputed external-STFT features `(B, 240, T_f)` + `aux_stats (B, T_f, 4)`."""
        c = self.cfg
        K = c.temporal_k

        h = self.stem(feats)  # (B, T_seq, d_model)

        # Ensure RoPE cache covers sequence length (dynamic lengths > max_seq_len handled safely)
        if h.shape[1] <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(h.shape[1], c.d_model // c.n_heads)
            cos, sin = cos.to(h.device, h.dtype), sin.to(h.device, h.dtype)

        layer_outs: list[torch.Tensor] = []
        for blk in self.layers:
            h = blk(h, cos, sin)
            layer_outs.append(h)

        if self.use_layer_weighting:
            stacked = torch.stack(layer_outs, dim=1)  # (B, L, T_seq, d_model)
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

        # 1. 5-Stream Disentangled Attentive Pooling inside each of the K=6 temporal windows
        stream_h = self._stream_attend(h_stream, K)  # (B, 5, K, d_model)
        stream_raw = torch.stack(
            [proj(stream_h[:, s]) for s, proj in enumerate(self.stream_projs)], dim=1
        )  # (B, 5, K, compact_dim)
        stream_compact = F.normalize(stream_raw, dim=-1)

        # Pool frame-level acoustic stats into K segments for gate & trajectory heads
        aux_seg = self._segment_reshape(aux_stats, K).mean(dim=2)  # (B, K, 4): [log_rms, crest, flux, width]
        aux_global = torch.cat([aux_stats.mean(dim=1), aux_stats.amax(dim=1)], dim=-1)  # (B, 8)

        # 2. Per-stem, per-token RMS activity gates (4 stems: drums, bass, other, vocals; dedicated gate_queries + stem_id_emb)
        stems_only_h = self._stream_attend(h_gate, K, queries=self.gate_queries) + self.stem_id_emb.view(1, 4, 1, -1)
        aux_seg_rel = torch.cat(
            [aux_seg[:, :, 0:1] - aux_seg[:, :, 0:1].mean(dim=1, keepdim=True), aux_seg[:, :, 1:]],
            dim=-1,
        )
        aux_k_exp = aux_seg_rel.unsqueeze(1).expand(-1, 4, -1, -1)  # (B, 4, K, 4)
        gate_in = torch.cat([stems_only_h, aux_k_exp], dim=-1)  # (B, 4, K, d_model + 4)
        stem_active_logits = self.stem_gate_head(gate_in).squeeze(-1).transpose(1, 2).contiguous()  # (B, K, 4)
        stem_active = torch.sigmoid(stem_active_logits)
        stem_active_chunk = stem_active.mean(dim=1)  # (B, 4)

        # Dedicated global sequence attentive stats per head family (V12-04)
        g_mulan = self.pool_mulan(h_mulan)  # (B, 2 * d_model)
        g_clap2 = self.pool_clap2(h_clap2)  # (B, 2 * d_model)
        g_cf = self.pool_cf(h_cf)           # (B, 2 * d_model)
        g_dyn = self.pool_dynamics(h_dyn)   # (B, 2 * d_model)

        # 3. MuQ-MuLan 512-d music-text aligned serving embedding
        mulan_emb = F.normalize(self.mulan_head(g_mulan), dim=-1)  # (B, 512)

        # 4. CLAP2-L 512-d whitened audio-text serving embedding
        clap2_emb = F.normalize(self.clap2_head(g_clap2), dim=-1)  # (B, 512)

        # 5. Global CF taste-aligned 256-d MRL-nested [64, 128, 256] track embedding
        stream_summary = stream_compact.mean(dim=2).reshape(h.shape[0], -1)  # (B, 5 * 256)
        cf_in = torch.cat([g_cf, stream_summary, stem_active_chunk], dim=-1)
        cf_emb = F.normalize(self.cf_head(cf_in), dim=-1)  # (B, 256)

        # 6. Intra-track structural / dynamicity heads
        dynamics_16 = self.dynamics_head(torch.cat([g_dyn, aux_global], dim=-1))  # (B, 16)

        # Direct differentiable universal trajectory scalars (refined via bounded residual MLP)
        mix_k = stream_compact[:, 0]  # (B, K, 256), unit-norm
        adj_cos = (mix_k[:, 1:, :] * mix_k[:, :-1, :]).sum(dim=-1)  # (B, K-1)
        bar_switchup = (1.0 - adj_cos).mean(dim=-1)
        section_evolution = 1.0 - (mix_k[:, 0, :] * mix_k[:, -1, :]).sum(dim=-1)
        seg_rms = aux_seg[:, :, 0]  # (B, K)
        peak_drop_jump = F.relu(seg_rms[:, 1:] - seg_rms[:, :-1]).amax(dim=-1)
        stem_breathing = stem_active.std(dim=1, unbiased=False).mean(dim=-1)
        crest_punch = aux_seg[:, :, 1].mean(dim=-1)
        stereo_width = aux_seg[:, :, 3].mean(dim=-1)

        traj_raw = torch.stack(
            [bar_switchup, section_evolution, peak_drop_jump, stem_breathing, crest_punch, stereo_width],
            dim=-1,
        )  # (B, 6)
        traj_delta = 0.25 * torch.tanh(self.trajectory_delta(torch.cat([g_dyn, traj_raw], dim=-1)))
        trajectory = traj_raw + traj_delta

        out: dict[str, torch.Tensor] = {
            "stream_compact": stream_compact,          # (B, 5, K=6, 256)
            "stem_active_logits": stem_active_logits,  # (B, K=6, 4)
            "stem_active": stem_active,                # (B, K=6, 4)
            "stem_active_chunk": stem_active_chunk,    # (B, 4)
            "mulan_emb": mulan_emb,                    # (B, 512)
            "clap2_emb": clap2_emb,                    # (B, 512)
            "cf_emb": cf_emb,                          # (B, 256) (MRL nested [64, 128, 256])
            "dynamics_16": dynamics_16,                # (B, 16)
            "trajectory": trajectory,                  # (B, 6)
        }

        if return_teacher and self.teacher_proj is not None:
            t_grp, t_mean = self.teacher_proj(stream_compact)
            out["stream_teacher_groups"] = t_grp  # (B, 5, K=6, 3, 1024)
            out["stream_teacher"] = t_mean        # (B, 5, K=6, 1024)
        if return_teacher and self.mert_teacher_head is not None and self.pool_mert is not None:
            g_stream = self.pool_mert(h_stream)
            out["mert_teacher_groups"] = self.mert_teacher_head(g_stream)  # (B, 3, 1024)
        if return_teacher and self.svd_head is not None:
            out["cf_svd"] = F.normalize(self.svd_head(cf_emb), dim=-1)  # (B, 64)
        return out

    def forward_serving_features(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flat-tuple inference pass from precomputed STFT features (v1.2 ONNX / Hexagon HTP target).

        Returns:
            stream_compact: `(B, 5, K=6, 256)` L2-normalized
            stem_active:    `(B, K=6, 4)` probabilities in `[0, 1]`
            mulan_emb:      `(B, 512)` L2-normalized
            clap2_emb:      `(B, 512)` L2-normalized (whitened CLAP2-L)
            cf_emb:         `(B, 256)` L2-normalized (MRL-nested `[64, 128, 256]` prefixes!)
            dynamics_16:    `(B, 16)`
            trajectory:     `(B, 6)`
        """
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
        """End-to-end flat-tuple inference pass from stereo/mono 24 kHz waveforms."""
        feats, aux_stats = self.frontend(audio)
        return self.forward_serving_features(feats, aux_stats)

    def forward(self, audio: torch.Tensor, *, return_teacher: bool = False) -> dict[str, torch.Tensor]:
        """Single end-to-end forward pass over stereo `(B, 2, T)` or mono `(B, T)` 24 kHz audio."""
        feats, aux_stats = self.frontend(audio)
        return self.forward_features(feats, aux_stats, return_teacher=return_teacher)

    def count_parameters(self) -> dict[str, int]:
        """Return exact parameter counts split by serving backbone vs training-only teacher heads."""
        total = sum(p.numel() for p in self.parameters())
        teacher_only = 0
        for mod in (self.teacher_proj, self.pool_mert, self.mert_teacher_head, self.svd_head):
            if mod is not None:
                teacher_only += sum(p.numel() for p in mod.parameters())
        serving = total - teacher_only
        backbone = sum(p.numel() for p in self.layers.parameters())
        stem = sum(p.numel() for p in self.stem.parameters()) + sum(p.numel() for p in self.frontend.parameters())
        heads = serving - backbone - stem
        return {
            "serving": serving,
            "teacher_only": teacher_only,
            "total": total,
            "stem_and_frontend": stem,
            "conformer_backbone": backbone,
            "serving_heads": heads,
        }


class EncoderV1ServingWrapper(nn.Module):
    """Thin ONNX export wrapper exposing strictly the external-STFT serving graph (zero teacher heads)."""

    def __init__(self, encoder: EigenRhythmEncoderV1, *, external_stft: bool = True):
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


def build_encoder_v1(tier: str = "base", *, with_teacher_heads: bool = True) -> EigenRhythmEncoderV1:
    """Factory helper for `base` (~112M serving params) and `nano` (~18M serving params)."""
    t = tier.strip().lower()
    if t == "base":
        return EigenRhythmEncoderV1(EncoderV1Config.base(with_teacher_heads=with_teacher_heads))
    if t == "nano":
        return EigenRhythmEncoderV1(EncoderV1Config.nano(with_teacher_heads=with_teacher_heads))
    raise ValueError(f"Unknown encoder_v1 tier {tier!r}; expected 'base' or 'nano'")
