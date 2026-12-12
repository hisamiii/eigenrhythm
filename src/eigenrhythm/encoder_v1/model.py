"""EigenRhythmEncoderV1: Two-Tier Standalone Foundation Audio Encoder (Zero HTDemucs at Inference).

Config tiers:
  - `base` (~100-130M serving params): desktop/laptop local inference (CPU / GPU / NPU / ONNX).
  - `nano` (~15-20M serving params): phone / ultra-fast local ONNX INT8 tier.

Single forward pass on stereo/mono 24 kHz 15s audio produces all 5 factorized outputs:
  1. `stream_compact`: `(B, 5, K=6, 256)` disentangled (`mix`, `drums`, `bass`, `other`, `vocals`)
     temporal sub-tokens (+ optional `stream_teacher` `(B, 5, K=6, G=3, 1024)` during Stage 1).
  2. `stem_active`: `(B, K=6, 4)` per-stem, per-token RMS activity gates in `[0, 1]`
     (in `drums, bass, other, vocals` order; instrumental tracks produce `vocal_activity ~= 0`).
  3. `mulan_emb`: `(B, 512)` L2-normalized `MuQ-MuLan`-aligned music-text embedding.
  4. `cf_emb`: `(B, 256)` L2-normalized global CF taste-aligned track embedding.
  5. `dynamics_16`: `(B, 16)` + `trajectory`: `(B, 6)` universal structural/dynamicity scalars
     (`bar_switchup`, `section_evolution`, `peak_drop_jump`, `stem_breathing`, `crest_punch`,
      `stereo_width`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.encoder_v1.frontend import (
    CHUNK_SAMPLES,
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


@dataclass
class EncoderV1Config:
    tier: str = "base"
    sample_rate: int = SAMPLE_RATE
    hop_length: int = HOP_LENGTH
    chunk_samples: int = CHUNK_SAMPLES
    # Front-end dimensions
    n_mels_mid: int = 96
    n_mels_side: int = 48
    n_cqt_bins: int = 84
    n_energy_feats: int = 12
    # Conformer backbone
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    ffn_dim: int = 1536
    conv_kernel: int = 15
    subsampling_mid: int = 384
    dropout: float = 0.1
    max_seq_len: int = 1024
    # Factorized output dimensions
    temporal_k: int = 6
    n_streams: int = 5
    compact_dim: int = 256
    mulan_dim: int = 512
    cf_dim: int = 256
    dynamics_dim: int = 16
    trajectory_dim: int = 6
    # Optional Stage 1 teacher projection dims (excluded from ONNX serving export)
    teacher_omar_dim: int = 1024
    teacher_n_groups: int = 3
    svd_dim: int = 64
    with_teacher_heads: bool = True

    @classmethod
    def base(cls, *, with_teacher_heads: bool = True) -> EncoderV1Config:
        """~112M serving params (100-130M tier) for desktop/laptop local inference."""
        return cls(
            tier="base",
            d_model=768,
            n_layers=12,
            n_heads=12,
            ffn_dim=1536,
            conv_kernel=15,
            subsampling_mid=384,
            dropout=0.1,
            with_teacher_heads=with_teacher_heads,
        )

    @classmethod
    def nano(cls, *, with_teacher_heads: bool = True) -> EncoderV1Config:
        """~17.5M serving params (15-20M tier) for phone / ultra-fast local ONNX INT8."""
        return cls(
            tier="nano",
            d_model=320,
            n_layers=10,
            n_heads=5,
            ffn_dim=640,
            conv_kernel=15,
            subsampling_mid=256,
            dropout=0.1,
            with_teacher_heads=with_teacher_heads,
        )

    def to_dict(self) -> dict:
        return asdict(self)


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
    c = cos[:, :, :t, :]
    s = sin[:, :, :t, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class ConvSubsamplingStem(nn.Module):
    """Order-preserving 6x temporal subsampling stem: 96 Hz (1,440 frames) -> 16 Hz (240 tokens)."""

    def __init__(self, in_channels: int, mid_channels: int, d_model: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, mid_channels, kernel_size=5, stride=2, padding=2)
        self.norm1 = nn.LayerNorm(mid_channels)
        self.conv2 = nn.Conv1d(mid_channels, d_model, kernel_size=5, stride=3, padding=2)
        self.norm2 = nn.LayerNorm(d_model)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`(B, C_in, T_frames)` -> `(B, T_seq, d_model)`."""
        h = self.conv1(x)
        h = self.act(self.norm1(h.transpose(1, 2))).transpose(1, 2)
        h = self.conv2(h)
        h = self.act(self.norm2(h.transpose(1, 2)))
        return h


class RoPEMultiHeadAttention(nn.Module):
    """Multi-head self-attention with real-valued RoPE (100% ONNX & INT8 friendly)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} not divisible by n_heads={n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0, f"head_dim={self.head_dim} must be even for RoPE"
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        return self.out_drop(self.out_proj(out))


class ConformerConvModule(nn.Module):
    """Conformer depthwise-separable local convolution module (LayerNorm, zero BatchNorm)."""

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
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.pw1(x).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)  # GLU
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.act(self.norm(h))
        return self.drop(self.pw2(h))


class ConformerFFN(nn.Module):
    """Macaron half-step feed-forward module."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class RoPEConformerBlock(nn.Module):
    """Order-aware Macaron Conformer block with RoPE MHSA + depthwise ConvModule."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, conv_kernel: int = 15, dropout: float = 0.1):
        super().__init__()
        self.ln_ff1 = nn.LayerNorm(d_model)
        self.ff1 = ConformerFFN(d_model, ffn_dim, dropout)

        self.ln_attn = nn.LayerNorm(d_model)
        self.attn = RoPEMultiHeadAttention(d_model, n_heads, dropout)

        self.ln_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvModule(d_model, conv_kernel, dropout)

        self.ln_ff2 = nn.LayerNorm(d_model)
        self.ff2 = ConformerFFN(d_model, ffn_dim, dropout)

        self.ln_out = nn.LayerNorm(d_model)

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
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(x), dim=1)  # (B, T, 1)
        mean = (x * w).sum(dim=1)
        var = ((x - mean.unsqueeze(1)).pow(2) * w).sum(dim=1)
        std = torch.sqrt(var + 1e-6)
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
            nn.Sequential(nn.LayerNorm(compact_dim), nn.Linear(compact_dim, teacher_dim))
            for _ in range(n_streams)
        ])
        self.group_projs = nn.ModuleList([
            nn.Linear(compact_dim, teacher_dim)
            for _ in range(n_groups)
        ])

    def forward(self, stream_compact: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B, 5, K, 256)` -> `(stream_teacher_groups (B, 5, K, G, 1024), stream_teacher_mean (B, 5, K, 1024))`."""
        per_s = [proj(stream_compact[:, s]) for s, proj in enumerate(self.stream_projs)]
        base = torch.stack(per_s, dim=1)  # (B, 5, K, 1024)
        grp_offsets = torch.stack([gp(stream_compact) for gp in self.group_projs], dim=3)  # (B, 5, K, G, 1024)
        grouped = base.unsqueeze(3) + grp_offsets
        return grouped, grouped.mean(dim=3)


class EigenRhythmEncoderV1(nn.Module):
    """Standalone foundation audio encoder replacing HTDemucs + OMAR-RQ + MuQ-MuLan in one pass."""

    def __init__(self, cfg: EncoderV1Config | None = None):
        super().__init__()
        self.cfg = cfg or EncoderV1Config.base()
        c = self.cfg

        self.frontend = StereoMultiResFrontend(
            sample_rate=c.sample_rate,
            hop_length=c.hop_length,
            n_mels_mid=c.n_mels_mid,
            n_mels_side=c.n_mels_side,
            n_cqt_bins=c.n_cqt_bins,
            n_energy_feats=c.n_energy_feats,
        )
        self.stem = ConvSubsamplingStem(self.frontend.out_channels, c.subsampling_mid, c.d_model)

        # RoPE cache buffer (non-persistent so checkpoints stay lean & deterministic)
        cos, sin = _build_rope_cache(c.max_seq_len, c.d_model // c.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.layers = nn.ModuleList([
            RoPEConformerBlock(c.d_model, c.n_heads, c.ffn_dim, c.conv_kernel, c.dropout)
            for _ in range(c.n_layers)
        ])
        self.final_norm = nn.LayerNorm(c.d_model)

        # 1. 5-Stream Disentangled Temporal Sub-Token Head (mix, drums, bass, other, vocals) x K=6
        self.stream_queries = nn.Parameter(torch.randn(c.n_streams, c.d_model) / math.sqrt(c.d_model))
        self.stream_projs = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(c.d_model),
                nn.Linear(c.d_model, c.compact_dim),
            )
            for _ in range(c.n_streams)
        ])

        # 2. Per-stem, per-token RMS activity gate head (drums, bass, other, vocals) x K=6
        self.stem_gate_head = nn.Sequential(
            nn.LayerNorm(c.d_model + 4),
            nn.Linear(c.d_model + 4, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, 1),
        )

        # Global sequence attentive pooling for track-level heads
        self.global_pool = AttentiveStatsPool(c.d_model)

        # 3. MuQ-MuLan 512-d music-text alignment head
        self.mulan_head = nn.Sequential(
            nn.LayerNorm(2 * c.d_model),
            nn.Linear(2 * c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.mulan_dim),
        )

        # 4. Global CF taste-aligned 256-d track embedding head
        cf_in = 2 * c.d_model + c.n_streams * c.compact_dim + 4
        self.cf_head = nn.Sequential(
            nn.LayerNorm(cf_in),
            nn.Linear(cf_in, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.cf_dim),
        )

        # 5. Intra-track structural / dynamicity heads (16-d v2 dynamics + 6-d universal trajectory)
        self.dynamics_head = nn.Sequential(
            nn.LayerNorm(2 * c.d_model + 8),
            nn.Linear(2 * c.d_model + 8, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, c.dynamics_dim),
        )
        self.trajectory_delta = nn.Sequential(
            nn.LayerNorm(2 * c.d_model + c.trajectory_dim),
            nn.Linear(2 * c.d_model + c.trajectory_dim, c.d_model // 4),
            nn.SiLU(),
            nn.Linear(c.d_model // 4, c.trajectory_dim),
        )

        # Optional Stage 1/Stage 2 training-only heads (never needed at ONNX inference)
        self.teacher_proj: TeacherDistillProjector | None = (
            TeacherDistillProjector(c.compact_dim, c.n_streams, c.teacher_n_groups, c.teacher_omar_dim)
            if c.with_teacher_heads
            else None
        )
        self.svd_head = nn.Linear(c.cf_dim, c.svd_dim, bias=False) if c.with_teacher_heads else None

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

    def forward_serving(
        self, audio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flat-tuple inference pass optimized for ONNX export (zero Python dicts / zero teacher heads).

        Returns:
            stream_compact: `(B, 5, K=6, 256)` L2-normalized
            stem_active:    `(B, K=6, 4)` probabilities in `[0, 1]`
            mulan_emb:      `(B, 512)` L2-normalized
            cf_emb:         `(B, 256)` L2-normalized
            dynamics_16:    `(B, 16)`
            trajectory:     `(B, 6)`
        """
        out = self.forward(audio, return_teacher=False)
        return (
            out["stream_compact"],
            out["stem_active"],
            out["mulan_emb"],
            out["cf_emb"],
            out["dynamics_16"],
            out["trajectory"],
        )

    def forward(self, audio: torch.Tensor, *, return_teacher: bool = False) -> dict[str, torch.Tensor]:
        """Single forward pass over stereo `(B, 2, T)` or mono `(B, T)` 24 kHz audio."""
        c = self.cfg
        K = c.temporal_k

        feats, aux_stats = self.frontend(audio)  # feats: (B, 240, T_f), aux_stats: (B, T_f, 4)
        h = self.stem(feats)  # (B, T_seq, d_model)

        # Ensure RoPE cache covers sequence length (dynamic lengths > max_seq_len handled safely)
        if h.shape[1] <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(h.shape[1], c.d_model // c.n_heads)
            cos, sin = cos.to(h.device, h.dtype), sin.to(h.device, h.dtype)

        for blk in self.layers:
            h = blk(h, cos, sin)
        h = self.final_norm(h)  # (B, T_seq, d_model)

        # 1. 5-Stream Disentangled Attentive Pooling inside each of the K=6 temporal windows
        h_seg = self._segment_reshape(h, K)  # (B, K, W, d_model)
        q_scale = 1.0 / math.sqrt(c.d_model)
        # (B, K, W, d_model) @ (d_model, 5) -> (B, K, W, 5)
        att_logits = torch.matmul(h_seg, self.stream_queries.transpose(0, 1)) * q_scale
        att_w = torch.softmax(att_logits, dim=2)  # softmax over W frames inside each segment
        # Weighted sum over W -> (B, K, 5, d_model) -> (B, 5, K, d_model)
        stream_h = torch.matmul(att_w.transpose(-2, -1), h_seg).transpose(1, 2).contiguous()

        stream_raw = torch.stack(
            [proj(stream_h[:, s]) for s, proj in enumerate(self.stream_projs)], dim=1
        )  # (B, 5, K, compact_dim)
        stream_compact = F.normalize(stream_raw, dim=-1)

        # Pool frame-level acoustic stats into K segments for gate & trajectory heads
        aux_seg = self._segment_reshape(aux_stats, K).mean(dim=2)  # (B, K, 4): [log_rms, crest, flux, width]
        aux_global = torch.cat([aux_stats.mean(dim=1), aux_stats.amax(dim=1)], dim=-1)  # (B, 8)

        # 2. Per-stem, per-token RMS activity gates (4 stems: drums, bass, other, vocals)
        # Use relative per-segment loudness (clip-mean subtracted) so stem_active is strictly
        # loudness-invariant while dynamics_head below keeps true raw loudness in aux_global.
        stems_only_h = stream_h[:, 1:5]  # (B, 4, K, d_model)
        aux_seg_rel = torch.cat(
            [aux_seg[:, :, 0:1] - aux_seg[:, :, 0:1].mean(dim=1, keepdim=True), aux_seg[:, :, 1:]],
            dim=-1,
        )
        aux_k_exp = aux_seg_rel.unsqueeze(1).expand(-1, 4, -1, -1)  # (B, 4, K, 4)
        gate_in = torch.cat([stems_only_h, aux_k_exp], dim=-1)  # (B, 4, K, d_model + 4)
        stem_active_logits = self.stem_gate_head(gate_in).squeeze(-1).transpose(1, 2).contiguous()  # (B, K, 4)
        stem_active = torch.sigmoid(stem_active_logits)
        stem_active_chunk = stem_active.mean(dim=1)  # (B, 4)

        # Global sequence attentive stats
        g_pool = self.global_pool(h)  # (B, 2 * d_model)

        # 3. MuQ-MuLan 512-d music-text aligned embedding
        mulan_emb = F.normalize(self.mulan_head(g_pool), dim=-1)  # (B, 512)

        # 4. Global CF taste-aligned 256-d track embedding
        stream_summary = stream_compact.mean(dim=2).reshape(h.shape[0], -1)  # (B, 5 * 256)
        cf_in = torch.cat([g_pool, stream_summary, stem_active_chunk], dim=-1)
        cf_emb = F.normalize(self.cf_head(cf_in), dim=-1)  # (B, 256)

        # 5. Intra-track structural / dynamicity heads
        dynamics_16 = self.dynamics_head(torch.cat([g_pool, aux_global], dim=-1))  # (B, 16)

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
        traj_delta = 0.25 * torch.tanh(self.trajectory_delta(torch.cat([g_pool, traj_raw], dim=-1)))
        trajectory = traj_raw + traj_delta

        out: dict[str, torch.Tensor] = {
            "stream_compact": stream_compact,          # (B, 5, K=6, 256)
            "stem_active_logits": stem_active_logits,  # (B, K=6, 4)
            "stem_active": stem_active,                # (B, K=6, 4)
            "stem_active_chunk": stem_active_chunk,    # (B, 4)
            "mulan_emb": mulan_emb,                    # (B, 512)
            "cf_emb": cf_emb,                          # (B, 256)
            "dynamics_16": dynamics_16,                # (B, 16)
            "trajectory": trajectory,                  # (B, 6)
        }

        if return_teacher and self.teacher_proj is not None:
            t_grp, t_mean = self.teacher_proj(stream_compact)
            out["stream_teacher_groups"] = t_grp  # (B, 5, K=6, 3, 1024)
            out["stream_teacher"] = t_mean        # (B, 5, K=6, 1024)
        if return_teacher and self.svd_head is not None:
            out["cf_svd"] = F.normalize(self.svd_head(cf_emb), dim=-1)  # (B, 64)
        return out

    def count_parameters(self) -> dict[str, int]:
        """Return exact parameter counts split by serving backbone vs training-only teacher heads."""
        total = sum(p.numel() for p in self.parameters())
        teacher_only = 0
        if self.teacher_proj is not None:
            teacher_only += sum(p.numel() for p in self.teacher_proj.parameters())
        if self.svd_head is not None:
            teacher_only += sum(p.numel() for p in self.svd_head.parameters())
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
    """Thin ONNX export wrapper exposing strictly the serving graph (zero teacher heads)."""

    def __init__(self, encoder: EigenRhythmEncoderV1):
        super().__init__()
        self.encoder = encoder

    def forward(
        self, audio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder.forward_serving(audio)


def build_encoder_v1(tier: str = "base", *, with_teacher_heads: bool = True) -> EigenRhythmEncoderV1:
    """Factory helper for `base` (~113M serving params) and `nano` (~17.5M serving params)."""
    t = tier.strip().lower()
    if t == "base":
        return EigenRhythmEncoderV1(EncoderV1Config.base(with_teacher_heads=with_teacher_heads))
    if t == "nano":
        return EigenRhythmEncoderV1(EncoderV1Config.nano(with_teacher_heads=with_teacher_heads))
    raise ValueError(f"Unknown encoder_v1 tier {tier!r}; expected 'base' or 'nano'")
