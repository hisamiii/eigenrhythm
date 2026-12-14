"""Phase 9 (`#581`) 10M-50M Raw-Embedding Cross-Attention User-Taste Transformer.

Architecture highlights:
  - **Zero item-ID lookup tables**: operates 100% on raw `encoder_v2_base` audio embeddings
    (`stream_compact`, `trajectory`, `dynamics_16`, `stem_active`) so unseen cold-start tracks
    generalize zero-shot and item-ID permutations are mathematically invariant.
  - **Pure `bf16` RoPE + `DIFF V2` + `QK-Norm`**: causal user-history Transformer stack plus
    multi-query Cross-Attention `DIFF V2` readout, matching `encoder_v2`'s noise-cancelling
    differential attention (`o1 - sigmoid(lambda(x)) * o2`) and per-head RMSNorm QK-Norm.
  - **Continuous implicit engagement tokenization**: encodes completion ratio / skip-time
    (`0.0..1.0`), play count / repeat signal, multi-scale recency and inter-event gaps, and
    session boundaries without requiring explicit like/dislike clicks.
  - **Multi-token song-section `MaxSim` scoring head**: represents every candidate song as
    `K=6` section tokens (from `stream_compact` + `stem_active` + `trajectory` + `dynamics_16`)
    and computes ColBERT-style late interaction `sum_m w_m * max_k <q_m, s_k>`.
  - **Explicit token-level negative skip-veto head**: dedicated negative-taste prototypes
    cross-attending over section tokens of skipped history events (`completion < skip_threshold`),
    producing a calibrated bounded non-positive penalty (`-max_veto <= veto <= 0.0`, exact `0.0`
    when the user has no skipped events).
  - **End-to-end audio-to-taste fine-tuning hook**: `AudioToTasteBridge` +
    `configure_end_to_end_finetuning(audio_encoder, unfreeze_top_n)` for jointly unfreezing the
    top `N` `encoder_v2_base` transformer layers with the User-Taste Transformer.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.encoder_v1.model import RMSNorm, _build_rope_cache
from eigenrhythm.encoder_v2.backbone import apply_rope_indexed


# ---------------------------------------------------------------------------
# Feature Containers & Configuration
# ---------------------------------------------------------------------------


@dataclass
class TrackAudioFeatures:
    """Raw `encoder_v2_base` audio representation for history tracks or candidate tracks.

    Leading batch/sequence dimensions `(*lead)` can be `(B, T)` for user histories,
    `(B, C)` for per-user candidate pools, `(C,)` for a shared catalog, or `(N,)` for tracks.
    Contract: `dynamics_16[..., 8]` is strictly `mix_db`.
    """

    stream_compact: torch.Tensor  # (*lead, 5, K, 256)
    trajectory: torch.Tensor  # (*lead, K)
    dynamics_16: torch.Tensor  # (*lead, 16) with [..., 8] == mix_db
    stem_active: torch.Tensor  # (*lead, K, 4)
    global_acoustic: torch.Tensor | None = None  # optional (*lead, D_glob)

    @property
    def lead_shape(self) -> tuple[int, ...]:
        return tuple(self.stream_compact.shape[:-3])

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TrackAudioFeatures:
        return TrackAudioFeatures(
            stream_compact=self.stream_compact.to(device=device, dtype=dtype),
            trajectory=self.trajectory.to(device=device, dtype=dtype),
            dynamics_16=self.dynamics_16.to(device=device, dtype=dtype),
            stem_active=self.stem_active.to(device=device, dtype=dtype),
            global_acoustic=(
                self.global_acoustic.to(device=device, dtype=dtype)
                if self.global_acoustic is not None
                else None
            ),
        )

    def gather_leading(self, indices: torch.Tensor) -> TrackAudioFeatures:
        """Index a 1D catalog `TrackAudioFeatures` `(N, ...)` with arbitrary integer tensor `indices`."""
        idx = indices.to(device=self.stream_compact.device, dtype=torch.long)
        return TrackAudioFeatures(
            stream_compact=self.stream_compact[idx],
            trajectory=self.trajectory[idx],
            dynamics_16=self.dynamics_16[idx],
            stem_active=self.stem_active[idx],
            global_acoustic=(
                self.global_acoustic[idx] if self.global_acoustic is not None else None
            ),
        )

    @classmethod
    def from_encoder_v2_outputs(
        cls,
        outputs: dict[str, torch.Tensor],
        *,
        include_global_heads: bool = False,
    ) -> TrackAudioFeatures:
        """Build directly from `EncoderV2Base.forward_features(...)` output dictionary."""
        glob: torch.Tensor | None = None
        if include_global_heads:
            parts = [
                outputs[k]
                for k in ("mulan_emb", "clap2_emb", "mert_emb")
                if k in outputs and outputs[k] is not None
            ]
            if parts:
                glob = torch.cat(parts, dim=-1)
        return cls(
            stream_compact=outputs["stream_compact"],
            trajectory=outputs["trajectory"],
            dynamics_16=outputs["dynamics_16"],
            stem_active=outputs["stem_active"],
            global_acoustic=glob,
        )


@dataclass
class ImplicitEngagement:
    """Continuous implicit engagement signals per history event `(B, T)` (no like/dislike clicks)."""

    completion_ratio: torch.Tensor  # (B, T) in [0.0, 1.0]; < skip_threshold => implicit skip
    play_count: torch.Tensor  # (B, T) >= 0.0
    recency_sec: torch.Tensor  # (B, T) >= 0.0 seconds before prediction time
    delta_prev_sec: torch.Tensor  # (B, T) >= 0.0 seconds since previous event
    session_boundary: torch.Tensor  # (B, T) in {0.0, 1.0}

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> ImplicitEngagement:
        return ImplicitEngagement(
            completion_ratio=self.completion_ratio.to(device=device, dtype=dtype),
            play_count=self.play_count.to(device=device, dtype=dtype),
            recency_sec=self.recency_sec.to(device=device, dtype=dtype),
            delta_prev_sec=self.delta_prev_sec.to(device=device, dtype=dtype),
            session_boundary=self.session_boundary.to(device=device, dtype=dtype),
        )


@dataclass
class TasteXfmrConfig:
    """Configuration for the 10M (`base`) and ~40-50M (`large`) User-Taste Transformer."""

    preset: str = "base"
    # Raw encoder_v2_base feature contract
    n_streams: int = 5
    temporal_k: int = 6
    compact_dim: int = 256
    trajectory_dim: int = 6
    dynamics_dim: int = 16
    n_stems_gate: int = 4
    global_acoustic_dim: int = 0

    # Backbone dimensions (defaults aligned 1:1 with `TasteXfmrConfig.base()`, 10.27M params)
    d_model: int = 320
    d_section: int = 256
    n_heads: int = 5
    n_kv_heads: int = 5
    ffn_dim: int = 896
    n_layers: int = 3
    n_pos_cross_layers: int = 2
    n_neg_cross_layers: int = 1
    n_pos_queries: int = 8
    n_neg_queries: int = 4

    # Attention / RoPE / regularization
    use_qk_norm: bool = True
    dropout: float = 0.1
    max_seq_len: int = 512
    rope_theta: float = 10000.0

    # Engagement, MaxSim, Skip-Veto & temperature calibration
    skip_threshold: float = 0.30
    # Mask unheard song sections k >= ceil(clamp(completion_ratio, 0, 1) * K) on history events
    # in both RawAudioSectionTokenizer and SkipVetoHead. Assumes K sections span [0%, 100%] of
    # the track/clip chronologically (set False only for non-chronological single-chunk previews).
    causal_heard_section_mask: bool = True
    max_veto_penalty: float = 6.0
    veto_init_margin: float = 0.25
    veto_init_beta: float = 4.0
    maxsim_temp: float = 0.0  # 0.0 => exact ColBERT hard max_k; >0 => smooth logsumexp
    init_logit_scale: float = 8.0
    init_temperature: float = 1.0
    min_temperature: float = 0.02
    max_temperature: float = 10.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(f"head_dim={self.d_model // self.n_heads} must be even for RoPE")
        if self.temporal_k < 1:
            raise ValueError(f"temporal_k must be >= 1, got {self.temporal_k}")
        if not (0.0 < float(self.skip_threshold) < 1.0):
            raise ValueError(f"skip_threshold must be in (0, 1), got {self.skip_threshold}")
        if float(self.max_veto_penalty) <= 0.0:
            raise ValueError(f"max_veto_penalty must be > 0, got {self.max_veto_penalty}")
        if not (0.0 < float(self.min_temperature) < float(self.max_temperature)):
            raise ValueError("temperature bounds must satisfy 0 < min_temperature < max_temperature")

    @classmethod
    def base(cls, **overrides: Any) -> TasteXfmrConfig:
        """~10M-parameter preset (64-aligned Tensor Core dims, ~10.27M params)."""
        params: dict[str, Any] = dict(
            preset="base",
            d_model=320,
            d_section=256,
            n_heads=5,
            n_kv_heads=5,
            ffn_dim=896,
            n_layers=3,
            n_pos_cross_layers=2,
            n_neg_cross_layers=1,
            n_pos_queries=8,
            n_neg_queries=4,
            dropout=0.1,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def large(cls, **overrides: Any) -> TasteXfmrConfig:
        """~46M-parameter preset (64/128-aligned Tensor Core dims, target 40M-50M params)."""
        params: dict[str, Any] = dict(
            preset="large",
            d_model=512,
            d_section=384,
            n_heads=8,
            n_kv_heads=8,
            ffn_dim=1536,
            n_layers=6,
            n_pos_cross_layers=3,
            n_neg_cross_layers=2,
            n_pos_queries=12,
            n_neg_queries=6,
            dropout=0.1,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def tiny(cls, **overrides: Any) -> TasteXfmrConfig:
        """Lightweight preset (~1M params) for fast CPU unit tests."""
        params: dict[str, Any] = dict(
            preset="tiny",
            d_model=128,
            d_section=64,
            n_heads=4,
            n_kv_heads=4,
            ffn_dim=256,
            n_layers=2,
            n_pos_cross_layers=1,
            n_neg_cross_layers=1,
            n_pos_queries=4,
            n_neg_queries=2,
            dropout=0.0,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> TasteXfmrConfig:
        key = str(name).strip().lower()
        if key == "base":
            return cls.base(**overrides)
        if key == "large":
            return cls.large(**overrides)
        if key == "tiny":
            return cls.tiny(**overrides)
        raise ValueError(f"Unknown TasteXfmrConfig preset {name!r}; expected 'base', 'large', or 'tiny'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Building Blocks: SwiGLU, Causal DIFF V2 Attention, Cross DIFF V2 Attention
# ---------------------------------------------------------------------------


class SwiGLUFFN(nn.Module):
    """BF16-friendly gated SwiGLU feed-forward network."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class CausalDiffV2Attention(nn.Module):
    """Causal RoPE + `DIFF V2` noise-cancelling attention with per-head RMSNorm QK-Norm.

    Computes `out = (softmax(q1 @ k1^T * s + mask) - sigmoid(lambda(x)) * softmax(q2 @ k2^T * s + mask)) @ v`
    using two fused `F.scaled_dot_product_attention` calls. Strictly enforces causal masking
    `j <= i` intersected with `valid_mask[b, j]` while unmasking the self-diagonal on padded
    rows so padded queries never produce NaN gradients.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        *,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads if n_kv_heads is not None else n_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.use_qk_norm = bool(use_qk_norm)

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(self.d_model, 2 * q_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, 2 * kv_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, kv_dim, bias=False)
        self.q1_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.q2_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.k1_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.k2_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.lambda_proj = nn.Linear(self.d_model, self.n_heads)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(self.dropout)

    def _expand_kv(self, t: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return t
        B, Hkv, T, Dh = t.shape
        return t.unsqueeze(2).expand(B, Hkv, self.n_rep, T, Dh).reshape(B, self.n_heads, T, Dh)

    @staticmethod
    def _build_causal_mask(
        B: int,
        T: int,
        valid_mask: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        if valid_mask is None:
            return None
        tril = torch.ones((T, T), device=device, dtype=torch.bool).tril()
        # Allow attending to key j iff j <= i and key j is valid.
        key_ok = valid_mask.to(device=device, dtype=torch.bool)  # (B, T)
        allowed = tril.unsqueeze(0) & key_ok.unsqueeze(1)  # (B, T, T)
        # Prevent all-False rows (which yield NaN in softmax) by allowing self-diagonal when empty.
        empty_row = ~allowed.any(dim=-1)  # (B, T)
        if empty_row.any():
            eye = torch.eye(T, device=device, dtype=torch.bool).unsqueeze(0)
            allowed = allowed | (empty_row.unsqueeze(-1) & eye)
        return allowed.unsqueeze(1)  # (B, 1, T, T)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        q1, q2 = self.q_proj(x).chunk(2, dim=-1)
        k1, k2 = self.k_proj(x).chunk(2, dim=-1)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q1 = apply_rope_indexed(
            self.q1_norm(q1.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)),
            cos,
            sin,
            pos_ids,
        )
        q2 = apply_rope_indexed(
            self.q2_norm(q2.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)),
            cos,
            sin,
            pos_ids,
        )
        k1 = apply_rope_indexed(
            self.k1_norm(k1.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)),
            cos,
            sin,
            pos_ids,
        )
        k2 = apply_rope_indexed(
            self.k2_norm(k2.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)),
            cos,
            sin,
            pos_ids,
        )

        k1 = self._expand_kv(k1)
        k2 = self._expand_kv(k2)
        v = self._expand_kv(v)

        lam = torch.sigmoid(self.lambda_proj(x)).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
        drop_p = self.dropout if self.training else 0.0

        attn_mask = self._build_causal_mask(B, T, valid_mask, x.device)
        if attn_mask is None:
            o1 = F.scaled_dot_product_attention(q1, k1, v, dropout_p=drop_p, is_causal=True)
            o2 = F.scaled_dot_product_attention(q2, k2, v, dropout_p=drop_p, is_causal=True)
        else:
            o1 = F.scaled_dot_product_attention(
                q1, k1, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )
            o2 = F.scaled_dot_product_attention(
                q2, k2, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )

        out = (o1 - lam * o2).transpose(1, 2).reshape(B, T, D)
        out = self.out_drop(self.out_proj(out))
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(dtype=out.dtype)
        return out


class CrossDiffV2Attention(nn.Module):
    """Multi-query Cross-Attention `DIFF V2` + `QK-Norm` over variable-length key/value memories.

    Safely handles empty masks (e.g. users with zero skipped history events) by guarding SDPA
    against all-False rows and zeroing the cross-attention update for empty-memory rows.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        *,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads if n_kv_heads is not None else n_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.use_qk_norm = bool(use_qk_norm)

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(self.d_model, 2 * q_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, 2 * kv_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, kv_dim, bias=False)
        self.q1_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.q2_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.k1_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.k2_norm = RMSNorm(self.head_dim) if self.use_qk_norm else nn.Identity()
        self.lambda_proj = nn.Linear(self.d_model, self.n_heads)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(self.dropout)

    def _expand_kv(self, t: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return t
        B, Hkv, S, Dh = t.shape
        return t.unsqueeze(2).expand(B, Hkv, self.n_rep, S, Dh).reshape(B, self.n_heads, S, Dh)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        kv_valid_mask: torch.Tensor | None = None,
        kv_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend `q_in: (B, Q, D)` over `kv_in: (B, S, D)` with optional `kv_valid_mask: (B, S)`."""
        B, Q, D = q_in.shape
        S = kv_in.shape[1]
        if S == 0:
            return torch.zeros_like(q_in)

        q1, q2 = self.q_proj(q_in).chunk(2, dim=-1)
        k1, k2 = self.k_proj(kv_in).chunk(2, dim=-1)
        v = self.v_proj(kv_in).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q1 = self.q1_norm(q1.reshape(B, Q, self.n_heads, self.head_dim).transpose(1, 2))
        q2 = self.q2_norm(q2.reshape(B, Q, self.n_heads, self.head_dim).transpose(1, 2))
        k1 = self._expand_kv(self.k1_norm(k1.reshape(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)))
        k2 = self._expand_kv(self.k2_norm(k2.reshape(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)))
        v = self._expand_kv(v)

        lam = torch.sigmoid(self.lambda_proj(q_in)).transpose(1, 2).unsqueeze(-1)  # (B, H, Q, 1)

        has_any: torch.Tensor | None = None
        attn_mask: torch.Tensor | None = None
        if kv_valid_mask is not None:
            kv_ok = kv_valid_mask.to(device=q_in.device, dtype=torch.bool)
            has_any = kv_ok.any(dim=-1)  # (B,)
            safe_ok = kv_ok.clone()
            if (~has_any).any():
                safe_ok[~has_any, 0] = True
            if kv_bias is not None:
                # Float additive mask: 0 where allowed, large negative where masked.
                neg_inf = torch.finfo(q1.dtype).min / 4.0
                attn_mask = torch.where(
                    safe_ok[:, None, None, :],
                    kv_bias.to(device=q_in.device, dtype=q1.dtype),
                    torch.full((1,), neg_inf, device=q_in.device, dtype=q1.dtype),
                )
            else:
                attn_mask = safe_ok[:, None, None, :]  # (B, 1, 1, S)
        elif kv_bias is not None:
            attn_mask = kv_bias.to(device=q_in.device, dtype=q1.dtype)

        drop_p = self.dropout if self.training else 0.0
        o1 = F.scaled_dot_product_attention(q1, k1, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        o2 = F.scaled_dot_product_attention(q2, k2, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        out = (o1 - lam * o2).transpose(1, 2).reshape(B, Q, D)
        out = self.out_drop(self.out_proj(out))
        if has_any is not None:
            out = out * has_any[:, None, None].to(dtype=out.dtype)
        return out


class TasteTransformerBlock(nn.Module):
    """Pre-RMSNorm causal RoPE `DIFF V2` + SwiGLU block for user history encoding."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
        *,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalDiffV2Attention(
            d_model,
            n_heads,
            dropout=dropout,
            n_kv_heads=n_kv_heads,
            use_qk_norm=use_qk_norm,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, valid_mask=valid_mask, pos_ids=pos_ids)
        x = x + self.ffn(self.norm2(x))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class CrossTasteBlock(nn.Module):
    """Pre-RMSNorm Cross-Attention `DIFF V2` + SwiGLU block for multi-query taste readout."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
        *,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.cross_attn = CrossDiffV2Attention(
            d_model,
            n_heads,
            dropout=dropout,
            n_kv_heads=n_kv_heads,
            use_qk_norm=use_qk_norm,
        )
        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_dim, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_valid_mask: torch.Tensor | None = None,
        kv_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = q + self.cross_attn(
            self.norm_q(q),
            self.norm_kv(kv),
            kv_valid_mask=kv_valid_mask,
            kv_bias=kv_bias,
        )
        q = q + self.ffn(self.norm_ffn(q))
        return q


# ---------------------------------------------------------------------------
# Audio Section Tokenizer & Implicit Engagement Tokenizer
# ---------------------------------------------------------------------------


def _sanitize_completion_ratio(
    completion_ratio: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sanitize `completion_ratio` to finite fp32 values in `[0.0, 1.0]` (`NaN`/`-inf` -> `0.0`, `+inf` -> `1.0`)."""
    t = completion_ratio.to(device=device, dtype=torch.float32) if device is not None else completion_ratio.float()
    return torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def build_heard_section_mask(
    completion_ratio: torch.Tensor,
    temporal_k: int,
) -> torch.Tensor:
    """Compute boolean mask `(*lead, K)` of sections causally heard given `completion_ratio`.

    Assumes the `K` song sections span `[0%, 100%]` of the track (or clip relative to
    `completion_ratio`) in chronological order:
      - `comp_safe = nan_to_num(completion_ratio.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)`
      - `n_heard = ceil(comp_safe * K).clamp(1, K)`
      - Section `k` is heard iff `k < n_heard`.
      - `completion_ratio <= 0.0` (and `NaN`/`-inf`) always retain `k=0` valid (prevents all-False
        softmax/SDPA NaN and platform-dependent `NaN -> int64` cast UB).
      - Out-of-domain values (e.g. `-0.1`, `1.5`, `±inf`) clamp safely to `[0.0, 1.0]`.
    """
    K = int(temporal_k)
    if K < 1:
        raise ValueError(f"temporal_k must be >= 1, got {temporal_k}")
    comp_safe = _sanitize_completion_ratio(completion_ratio)
    n_heard = torch.ceil(comp_safe * float(K)).long().clamp(1, K)
    k_idx = torch.arange(K, device=completion_ratio.device).view(*([1] * completion_ratio.ndim), K)
    return k_idx < n_heard.unsqueeze(-1)


class RawAudioSectionTokenizer(nn.Module):
    """Converts raw `encoder_v2_base` embeddings into `K` song-section tokens + track token.

    Zero item-ID embeddings: strictly a function of `(stream_compact, trajectory, dynamics_16,
    stem_active, [global_acoustic])`. Preserves `dynamics_16[..., 8] = mix_db`.
    """

    def __init__(self, cfg: TasteXfmrConfig):
        super().__init__()
        self.cfg = cfg
        self.temporal_k = int(cfg.temporal_k)
        self.n_streams = int(cfg.n_streams)
        self.compact_dim = int(cfg.compact_dim)
        self.dynamics_dim = int(cfg.dynamics_dim)
        self.trajectory_dim = int(cfg.trajectory_dim)
        self.n_stems_gate = int(cfg.n_stems_gate)
        self.global_acoustic_dim = int(cfg.global_acoustic_dim)

        raw_sec_dim = (
            self.n_streams * self.compact_dim
            + self.n_stems_gate
            + self.trajectory_dim
            + 1  # section-indexed trajectory scalar (or 0 when k >= trajectory_dim)
            + self.dynamics_dim
            + self.global_acoustic_dim
        )
        self.sec_in_norm = RMSNorm(raw_sec_dim)
        self.sec_proj = nn.Sequential(
            nn.Linear(raw_sec_dim, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        self.sec_pos_emb = nn.Parameter(
            torch.randn(self.temporal_k, cfg.d_model) * (1.0 / math.sqrt(float(cfg.d_model)))
        )
        self.sec_out_norm = RMSNorm(cfg.d_model)

        # Projection to L2-normalized section space for MaxSim & token-level Skip-Veto
        self.section_head = nn.Linear(cfg.d_model, cfg.d_section, bias=False)

        # Attentive pooling over the K sections + explicit dynamics/trajectory residual for track token
        self.pool_scorer = nn.Linear(cfg.d_model, 1)
        self.dyn_traj_proj = nn.Sequential(
            RMSNorm(self.dynamics_dim + self.trajectory_dim),
            nn.Linear(self.dynamics_dim + self.trajectory_dim, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        self.track_out_norm = RMSNorm(cfg.d_model)

    def forward(
        self,
        audio: TrackAudioFeatures,
        section_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode raw `TrackAudioFeatures` with arbitrary leading dims `(*lead)`.

        Args:
          audio: raw `TrackAudioFeatures` with leading shape `(*lead)`.
          section_valid_mask: optional `(*lead, K)` boolean mask indicating which chronological
            sections were causally heard (used for history events only; `None` for candidates).
            When provided, masked sections (`False`) are excluded from `pool_scorer` softmax
            (`-1e9` in fp32) and zeroed before pooling into `track_token`, guaranteeing zero
            forward/backward influence of unheard section features (`stream_compact[..., k, :]`,
            `stem_active[..., k, :]`) on `track_token` and downstream `hist_ctx`. At least `k=0`
            is always kept valid to prevent all-False softmax NaNs. Track-level global summaries
            (`dynamics_16`, `trajectory`, optional `global_acoustic`) are clip-level descriptors
            rather than section-indexed tokens and remain unmasked.

        Returns:
          - `section_tokens`: `(*lead, K, d_section)` L2-normalized for `MaxSim` & `SkipVeto`
          - `section_hidden`: `(*lead, K, d_model)` pre-head section states for token-level skip KV
          - `track_token`: `(*lead, d_model)` fused per-track token for the history Transformer
        """
        sc = audio.stream_compact
        traj = audio.trajectory
        dyn = audio.dynamics_16
        sa = audio.stem_active

        if sc.shape[-3:] != (self.n_streams, self.temporal_k, self.compact_dim):
            raise ValueError(
                f"stream_compact trailing shape must be {(self.n_streams, self.temporal_k, self.compact_dim)}, "
                f"got {tuple(sc.shape[-3:])}"
            )
        if sa.shape[-2:] != (self.temporal_k, self.n_stems_gate):
            raise ValueError(
                f"stem_active trailing shape must be {(self.temporal_k, self.n_stems_gate)}, "
                f"got {tuple(sa.shape[-2:])}"
            )
        if dyn.shape[-1] != self.dynamics_dim:
            raise ValueError(f"dynamics_16 last dim must be {self.dynamics_dim}, got {dyn.shape[-1]}")
        if traj.shape[-1] != self.trajectory_dim:
            raise ValueError(f"trajectory last dim must be {self.trajectory_dim}, got {traj.shape[-1]}")

        lead = sc.shape[:-3]
        K = self.temporal_k
        flat_n = math.prod(lead) if lead else 1

        valid_f: torch.Tensor | None = None
        if section_valid_mask is not None:
            if tuple(section_valid_mask.shape) != (*lead, K):
                raise ValueError(
                    f"section_valid_mask shape must be {(*lead, K)}, got {tuple(section_valid_mask.shape)}"
                )
            valid_f = section_valid_mask.to(device=sc.device, dtype=torch.bool).reshape(flat_n, K)
            has_any = valid_f.any(dim=-1)
            if (~has_any).any():
                valid_f = valid_f.clone()
                valid_f[~has_any, 0] = True

        sc_f = sc.reshape(flat_n, self.n_streams, K, self.compact_dim)
        sa_f = sa.reshape(flat_n, K, self.n_stems_gate).clamp(0.0, 1.0)
        dyn_f = dyn.reshape(flat_n, self.dynamics_dim)
        traj_f = traj.reshape(flat_n, self.trajectory_dim)

        # Soft stem gating on non-mix streams [drums, bass, other, vocals] so silent stems don't pollute timbre.
        mix_stream = sc_f[:, 0:1, :, :]  # (N, 1, K, C)
        stem_gates = (0.25 + 0.75 * sa_f.transpose(1, 2)).unsqueeze(-1)  # (N, 4, K, 1)
        gated_stems = sc_f[:, 1:, :, :] * stem_gates  # (N, 4, K, C)
        fused_streams = torch.cat([mix_stream, gated_stems], dim=1)  # (N, 5, K, C)
        # Reorder to (N, K, 5 * C)
        sec_streams = fused_streams.permute(0, 2, 1, 3).reshape(flat_n, K, self.n_streams * self.compact_dim)

        dyn_exp = dyn_f.unsqueeze(1).expand(flat_n, K, self.dynamics_dim)
        traj_exp = traj_f.unsqueeze(1).expand(flat_n, K, self.trajectory_dim)
        if self.trajectory_dim == K:
            traj_scalar = traj_f.unsqueeze(-1)  # (N, K, 1)
        else:
            traj_scalar = traj_f.mean(dim=-1, keepdim=True).unsqueeze(1).expand(flat_n, K, 1)

        parts = [sec_streams, sa_f, traj_exp, traj_scalar, dyn_exp]
        if self.global_acoustic_dim > 0:
            if audio.global_acoustic is None:
                g_f = torch.zeros(
                    (flat_n, self.global_acoustic_dim),
                    device=sc.device,
                    dtype=sc.dtype,
                )
            else:
                g_f = audio.global_acoustic.reshape(flat_n, self.global_acoustic_dim)
            parts.append(g_f.unsqueeze(1).expand(flat_n, K, self.global_acoustic_dim))

        raw_sec = torch.cat(parts, dim=-1)
        sec_h = self.sec_proj(self.sec_in_norm(raw_sec))
        sec_h = self.sec_out_norm(sec_h + self.sec_pos_emb.to(dtype=sec_h.dtype).unsqueeze(0))

        # L2-normalized section tokens for ColBERT MaxSim & SkipVeto matching
        sec_tok = F.normalize(self.section_head(sec_h).float(), dim=-1, eps=1e-6).to(dtype=sec_h.dtype)

        # Attentive pooling across K sections (restricted to valid/heard sections when masked)
        # + track-level dynamics/trajectory residual.
        pool_logits = self.pool_scorer(sec_h).float()  # (N, K, 1) in fp32 (bf16-safe)
        if valid_f is not None:
            valid_col = valid_f.unsqueeze(-1)  # (N, K, 1)
            pool_logits = pool_logits.masked_fill(~valid_col, -1e9)
            pool_w = torch.softmax(pool_logits, dim=1).masked_fill(~valid_col, 0.0).to(dtype=sec_h.dtype)
            sec_h_pool = sec_h.masked_fill(~valid_col, 0.0)
            pooled = (sec_h_pool * pool_w).sum(dim=1)  # (N, D)
        else:
            pool_w = torch.softmax(pool_logits, dim=1).to(dtype=sec_h.dtype)  # (N, K, 1)
            pooled = (sec_h * pool_w).sum(dim=1)  # (N, D)
        dyn_traj_res = self.dyn_traj_proj(torch.cat([dyn_f, traj_f], dim=-1))
        track_tok = self.track_out_norm(pooled + dyn_traj_res)

        return (
            sec_tok.reshape(*lead, K, self.cfg.d_section),
            sec_h.reshape(*lead, K, self.cfg.d_model),
            track_tok.reshape(*lead, self.cfg.d_model),
        )


class ImplicitEngagementTokenizer(nn.Module):
    """Encodes continuous implicit user engagement (no explicit like/dislike clicks) via FiLM + residual."""

    _RECENCY_SCALES: tuple[float, ...] = (60.0, 3600.0, 86400.0, 604800.0, 2592000.0)
    _DELTA_SCALES: tuple[float, ...] = (10.0, 60.0, 600.0, 3600.0, 86400.0)
    ENGAGEMENT_FEAT_DIM: int = 18

    def __init__(self, cfg: TasteXfmrConfig):
        super().__init__()
        self.skip_threshold = float(cfg.skip_threshold)
        self.d_model = int(cfg.d_model)

        self.in_norm = RMSNorm(self.ENGAGEMENT_FEAT_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(self.ENGAGEMENT_FEAT_DIM, cfg.d_model),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(cfg.d_model, 2 * cfg.d_model),
        )
        # Initialize FiLM scale head near zero so initial modulation starts near identity.
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.02)

        self.session_boundary_emb = nn.Parameter(
            torch.randn(cfg.d_model) * (0.5 / math.sqrt(float(cfg.d_model)))
        )

    def build_features(self, eng: ImplicitEngagement) -> torch.Tensor:
        """Transform raw continuous behavioral signals into normalized 18-D feature tensor `(B, T, 18)`."""
        comp = _sanitize_completion_ratio(eng.completion_ratio)
        comp_sq = comp * comp
        soft_skip = ((self.skip_threshold - comp) / self.skip_threshold).clamp(0.0, 1.0)
        is_skip = (comp < self.skip_threshold).float()
        is_full = (comp >= 0.80).float()

        plays = eng.play_count.float().clamp(min=0.0)
        log_plays = torch.log1p(plays)
        play_norm = log_plays / 4.0
        play_sat = log_plays / (1.0 + log_plays)

        rec = eng.recency_sec.float().clamp(min=0.0)
        rec_feats = [torch.log1p(rec / s) / 10.0 for s in self._RECENCY_SCALES]

        dt = eng.delta_prev_sec.float().clamp(min=0.0)
        dt_feats = [torch.log1p(dt / s) / 10.0 for s in self._DELTA_SCALES]

        sess = eng.session_boundary.float().clamp(0.0, 1.0)

        return torch.stack(
            [
                comp,
                comp_sq,
                soft_skip,
                is_skip,
                is_full,
                play_norm,
                play_sat,
                *rec_feats,
                *dt_feats,
                sess,
            ],
            dim=-1,
        )

    def forward(
        self,
        track_tokens: torch.Tensor,
        eng: ImplicitEngagement,
    ) -> torch.Tensor:
        """Fuse implicit engagement into history track tokens `(B, T, D)`."""
        feats = self.build_features(eng).to(dtype=track_tokens.dtype)
        shift, scale_raw = self.mlp(self.in_norm(feats)).chunk(2, dim=-1)
        scale = 1.0 + 0.5 * torch.tanh(scale_raw)
        sess_gate = eng.session_boundary.to(dtype=track_tokens.dtype).clamp(0.0, 1.0).unsqueeze(-1)
        sess_add = sess_gate * self.session_boundary_emb.to(dtype=track_tokens.dtype).view(1, 1, -1)
        return track_tokens * scale + shift + sess_add


# ---------------------------------------------------------------------------
# Multi-Token Song-Section MaxSim Head & Token-Level Skip-Veto Head
# ---------------------------------------------------------------------------


class MaxSimScoringHead(nn.Module):
    """ColBERT-style multi-query user-taste -> multi-token song-section `MaxSim` scorer."""

    def __init__(self, cfg: TasteXfmrConfig):
        super().__init__()
        self.cfg = cfg
        self.maxsim_temp = float(cfg.maxsim_temp)
        self.query_proj = nn.Linear(cfg.d_model, cfg.d_section, bias=False)
        self.query_weight_head = nn.Linear(cfg.d_model, 1)
        self.log_logit_scale = nn.Parameter(
            torch.tensor(math.log(float(cfg.init_logit_scale)), dtype=torch.float32)
        )

    def project_queries(self, pos_query_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project positive taste query states `(B, M_pos, D)` -> L2-normed queries & softmax weights."""
        q_sec = F.normalize(self.query_proj(pos_query_states).float(), dim=-1, eps=1e-6).to(
            dtype=pos_query_states.dtype
        )
        w = torch.softmax(self.query_weight_head(pos_query_states).squeeze(-1).float(), dim=-1).to(
            dtype=pos_query_states.dtype
        )
        return q_sec, w

    def score_sections(
        self,
        user_pos_queries: torch.Tensor,
        query_weights: torch.Tensor,
        cand_sections: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute multi-token `MaxSim` scores between users and candidate song sections.

        Args:
          user_pos_queries: `(B, M_pos, d_section)` L2-normalized.
          query_weights: `(B, M_pos)` positive weights summing to 1.
          cand_sections: `(B, C, K, d_section)` or shared catalog `(C, K, d_section)` L2-normalized.

        Returns:
          `pos_scores (B, C)`, `max_sim_per_query (B, C, M_pos)`, `best_section_idx (B, C, M_pos)`.
        """
        q = user_pos_queries.float()
        s = cand_sections.float()
        if s.ndim == 3:
            # Shared catalog (C, K, D)
            sim = torch.einsum("bmd,ckd->bcmk", q, s)
        elif s.ndim == 4:
            # Per-user candidates (B, C, K, D)
            sim = torch.einsum("bmd,bckd->bcmk", q, s)
        else:
            raise ValueError(f"cand_sections must be 3D or 4D, got shape {tuple(cand_sections.shape)}")

        hard_max, best_sec = sim.max(dim=-1)
        if self.maxsim_temp > 0.0:
            k_f = float(s.shape[-2])
            max_sim = self.maxsim_temp * (
                torch.logsumexp(sim / self.maxsim_temp, dim=-1) - math.log(k_f)
            )
        else:
            max_sim = hard_max

        raw_score = (max_sim * query_weights.float().unsqueeze(1)).sum(dim=-1)
        logit_scale = self.log_logit_scale.exp().clamp(1.0, 50.0)
        pos_scores = (raw_score * logit_scale).to(dtype=user_pos_queries.dtype)
        return pos_scores, max_sim, best_sec


class SkipVetoHead(nn.Module):
    """Explicit token-level negative skip-veto head producing bounded non-positive penalties (`<= 0`).

    Dedicated negative-taste prototypes cross-attend directly over the `K` song-section tokens
    of skipped history events (`completion_ratio < skip_threshold`).
    Guarantees:
      1. `-max_veto_penalty <= veto_penalty <= 0.0` always.
      2. Exact `0.0` penalty when a user has zero skipped history events.
      3. Strictly monotonic: higher cosine match to a skipped acoustic section yields a strictly
         more negative penalty (lowering candidate score).
    """

    def __init__(self, cfg: TasteXfmrConfig):
        super().__init__()
        self.cfg = cfg
        self.skip_threshold = float(cfg.skip_threshold)
        self.causal_heard_section_mask = bool(cfg.causal_heard_section_mask)
        self.max_veto_penalty = float(cfg.max_veto_penalty)
        self.n_neg_queries = int(cfg.n_neg_queries)

        self.neg_prototypes = nn.Parameter(
            torch.randn(self.n_neg_queries, cfg.d_model) * (1.0 / math.sqrt(float(cfg.d_model)))
        )
        # Fuse section hidden state + contextualized history state + skip severity for token-level KV
        self.skip_kv_fuse = nn.Sequential(
            RMSNorm(2 * cfg.d_model + 1),
            nn.Linear(2 * cfg.d_model + 1, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        self.cross_blocks = nn.ModuleList([
            CrossTasteBlock(
                cfg.d_model,
                cfg.n_heads,
                cfg.ffn_dim,
                dropout=cfg.dropout,
                n_kv_heads=cfg.n_kv_heads,
                use_qk_norm=cfg.use_qk_norm,
            )
            for _ in range(int(cfg.n_neg_cross_layers))
        ])
        self.out_norm = RMSNorm(cfg.d_model)
        self.neg_proj = nn.Linear(cfg.d_model, cfg.d_section, bias=False)
        self.neg_weight_head = nn.Linear(cfg.d_model, 1)

        # Calibrated monotonic veto parameters (beta > 0 via softplus; margin unrestricted)
        inv_sp_beta = math.log(math.expm1(max(float(cfg.veto_init_beta), 0.1)))
        self.raw_beta = nn.Parameter(torch.tensor(inv_sp_beta, dtype=torch.float32))
        self.margin = nn.Parameter(torch.tensor(float(cfg.veto_init_margin), dtype=torch.float32))

    def encode_skip_prototypes(
        self,
        hist_ctx: torch.Tensor,
        hist_sec_hidden: torch.Tensor,
        completion_ratio: torch.Tensor,
        hist_mask: torch.Tensor,
        *,
        heard_section_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cross-attend negative-taste prototypes over section tokens of skipped history events.

        Args:
          hist_ctx: `(B, T, D)` causal history states.
          hist_sec_hidden: `(B, T, K, D)` raw audio section hidden states for history tracks.
          completion_ratio: `(B, T)` in `[0, 1]` (clamped safely for OOD values).
          hist_mask: `(B, T)` boolean valid history mask.
          heard_section_mask: optional `(B, T, K)` boolean mask of causally heard sections.
            When omitted and `cfg.causal_heard_section_mask=True`, computed via
            `build_heard_section_mask(completion_ratio, K)` so unheard sections `k >= n_heard`
            are strictly excluded from skip-veto cross-attention.

        Returns:
          `neg_queries (B, M_neg, d_section)`, `neg_weights (B, M_neg)`, `has_skips (B,) bool`.
        """
        B, T, K, D = hist_sec_hidden.shape
        comp_safe = _sanitize_completion_ratio(completion_ratio, device=hist_ctx.device)
        skip_event_mask = hist_mask.bool() & (comp_safe < self.skip_threshold)  # (B, T)
        has_skips = skip_event_mask.any(dim=-1)  # (B,)

        skip_severity = (
            (self.skip_threshold - comp_safe) / self.skip_threshold
        ).clamp(0.0, 1.0)
        sev_exp = skip_severity[:, :, None, None].expand(B, T, K, 1).to(dtype=hist_ctx.dtype)
        ctx_exp = hist_ctx.unsqueeze(2).expand(B, T, K, D)
        kv_tok = self.skip_kv_fuse(torch.cat([hist_sec_hidden, ctx_exp, sev_exp], dim=-1))
        kv_flat = kv_tok.reshape(B, T * K, D)

        if heard_section_mask is not None:
            if tuple(heard_section_mask.shape) != (B, T, K):
                raise ValueError(
                    f"heard_section_mask shape must be {(B, T, K)}, got {tuple(heard_section_mask.shape)}"
                )
            heard_mask = heard_section_mask.to(device=hist_ctx.device, dtype=torch.bool)
            kv_mask = (skip_event_mask.unsqueeze(2) & heard_mask).reshape(B, T * K)
            kv_flat = kv_flat.masked_fill(~kv_mask.unsqueeze(-1), 0.0)
        elif self.causal_heard_section_mask:
            heard_mask = build_heard_section_mask(comp_safe, K)
            kv_mask = (skip_event_mask.unsqueeze(2) & heard_mask).reshape(B, T * K)
            kv_flat = kv_flat.masked_fill(~kv_mask.unsqueeze(-1), 0.0)
        else:
            kv_mask = skip_event_mask.unsqueeze(2).expand(B, T, K).reshape(B, T * K)

        q = self.neg_prototypes.to(dtype=hist_ctx.dtype).unsqueeze(0).expand(B, self.n_neg_queries, D)
        for blk in self.cross_blocks:
            q = blk(q, kv_flat, kv_valid_mask=kv_mask)
        q = self.out_norm(q)

        neg_q = F.normalize(self.neg_proj(q).float(), dim=-1, eps=1e-6).to(dtype=hist_ctx.dtype)
        neg_w = torch.softmax(self.neg_weight_head(q).squeeze(-1).float(), dim=-1).to(dtype=hist_ctx.dtype)
        return neg_q, neg_w, has_skips

    def compute_veto(
        self,
        neg_queries: torch.Tensor,
        neg_weights: torch.Tensor,
        has_skips: torch.Tensor,
        cand_sections: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute bounded non-positive veto penalty `(B, C)` (`<= 0.0`) and match score `(B, C)`."""
        q = neg_queries.float()
        s = cand_sections.float()
        if s.ndim == 3:
            sim = torch.einsum("bmd,ckd->bcmk", q, s)
        elif s.ndim == 4:
            sim = torch.einsum("bmd,bckd->bcmk", q, s)
        else:
            raise ValueError(f"cand_sections must be 3D or 4D, got shape {tuple(cand_sections.shape)}")

        # Worst-case section match per negative prototype: one hated section triggers veto.
        sec_max = sim.max(dim=-1).values  # (B, C, M_neg)
        worst_proto = sec_max.max(dim=-1).values  # (B, C)
        weighted_proto = (sec_max * neg_weights.float().unsqueeze(1)).sum(dim=-1)  # (B, C)
        neg_match = 0.65 * worst_proto + 0.35 * weighted_proto  # (B, C)

        beta = F.softplus(self.raw_beta) + 1e-3  # strictly positive slope
        excess = F.softplus(beta * (neg_match - self.margin))  # strictly > 0, monotonic in neg_match
        bounded = self.max_veto_penalty * torch.tanh(excess / self.max_veto_penalty)
        veto_f32 = torch.where(
            has_skips.unsqueeze(-1),
            -bounded,
            torch.zeros_like(bounded),
        )
        veto_penalty = veto_f32.to(dtype=neg_queries.dtype)
        return veto_penalty, neg_match.to(dtype=neg_queries.dtype)


# ---------------------------------------------------------------------------
# Main User-Taste Transformer Model
# ---------------------------------------------------------------------------


class UserTasteTransformer(nn.Module):
    """10M-50M Raw-Embedding Cross-Attention User-Taste Transformer (`#581`).

    Zero item-ID lookup tables: generalizes 100% zero-shot to cold-start tracks using raw
    `encoder_v2_base` embeddings (`stream_compact`, `trajectory`, `dynamics_16`, `stem_active`).
    """

    def __init__(self, cfg: TasteXfmrConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else TasteXfmrConfig.base()
        c = self.cfg

        self.audio_tokenizer = RawAudioSectionTokenizer(c)
        self.engagement_tokenizer = ImplicitEngagementTokenizer(c)

        # Causal RoPE + DIFF V2 + QK-Norm user history encoder
        self.history_blocks = nn.ModuleList([
            TasteTransformerBlock(
                c.d_model,
                c.n_heads,
                c.ffn_dim,
                dropout=c.dropout,
                n_kv_heads=c.n_kv_heads,
                use_qk_norm=c.use_qk_norm,
            )
            for _ in range(int(c.n_layers))
        ])
        self.history_norm = RMSNorm(c.d_model)

        # Multi-query positive user-taste cross-attention stack
        self.pos_queries = nn.Parameter(
            torch.randn(c.n_pos_queries, c.d_model) * (1.0 / math.sqrt(float(c.d_model)))
        )
        self.pos_cross_blocks = nn.ModuleList([
            CrossTasteBlock(
                c.d_model,
                c.n_heads,
                c.ffn_dim,
                dropout=c.dropout,
                n_kv_heads=c.n_kv_heads,
                use_qk_norm=c.use_qk_norm,
            )
            for _ in range(int(c.n_pos_cross_layers))
        ])
        self.pos_out_norm = RMSNorm(c.d_model)
        # Engagement bias weight for positive cross-attention keys (favors completed/replayed events)
        self.pos_eng_bias_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        self.maxsim_head = MaxSimScoringHead(c)
        self.skip_veto_head = SkipVetoHead(c)

        # Calibrated softmax temperature parameter (clamped to [min_temperature, max_temperature])
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(float(c.init_temperature)), dtype=torch.float32)
        )

        # Precomputed RoPE cache
        rope_cos, rope_sin = _build_rope_cache(
            c.max_seq_len, c.d_model // c.n_heads, base=float(c.rope_theta)
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(
            float(self.cfg.min_temperature), float(self.cfg.max_temperature)
        )

    def param_count(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def assert_no_item_id_tables(self) -> None:
        """Guardrail invariant: verify zero `nn.Embedding` lookup tables exist anywhere in the model."""
        bad = [name for name, mod in self.named_modules() if isinstance(mod, nn.Embedding)]
        if bad:
            raise AssertionError(f"Item-ID nn.Embedding tables are strictly forbidden: {bad}")

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[2]:
            return self.rope_cos.to(device=device, dtype=dtype), self.rope_sin.to(device=device, dtype=dtype)
        cos, sin = _build_rope_cache(
            seq_len, self.cfg.d_model // self.cfg.n_heads, base=float(self.cfg.rope_theta)
        )
        return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)

    def encode_candidates(self, cand_audio: TrackAudioFeatures) -> torch.Tensor:
        """Encode candidate tracks `(*lead)` into L2-normalized `(*lead, K, d_section)` section tokens."""
        sec_tokens, _, _ = self.audio_tokenizer(cand_audio)
        return sec_tokens

    def encode_history_causal(
        self,
        hist_audio: TrackAudioFeatures,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        *,
        pos_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the causal RoPE + `DIFF V2` history encoder over `(B, T)` user interactions.

        Strictly causal across both event time (`hist_ctx[:, t]` depends ONLY on history indices
        `0..t`, never `> t`) and within-track section time (when `cfg.causal_heard_section_mask=True`,
        history event `t` pools only sections `k < ceil(clamp(completion_ratio[t], 0, 1) * K)`
        with `k=0` always retained).
        """
        heard_mask: torch.Tensor | None = None
        if self.cfg.causal_heard_section_mask:
            heard_mask = build_heard_section_mask(
                hist_engagement.completion_ratio.to(device=hist_audio.stream_compact.device),
                self.cfg.temporal_k,
            )
        sec_tokens, sec_hidden, track_tokens = self.audio_tokenizer(
            hist_audio,
            section_valid_mask=heard_mask,
        )
        x = self.engagement_tokenizer(track_tokens, hist_engagement)
        mask_b = hist_mask.to(device=x.device, dtype=torch.bool)
        x = x * mask_b.unsqueeze(-1).to(dtype=x.dtype)

        T = x.shape[1]
        max_pos = int(pos_ids.max().item()) + 1 if pos_ids is not None and pos_ids.numel() > 0 else T
        cos, sin = self._get_rope(max(T, max_pos), x.device, x.dtype)

        for blk in self.history_blocks:
            x = blk(x, cos, sin, valid_mask=mask_b, pos_ids=pos_ids)

        hist_ctx = self.history_norm(x) * mask_b.unsqueeze(-1).to(dtype=x.dtype)
        return {
            "hist_ctx": hist_ctx,
            "hist_sec_tokens": sec_tokens,
            "hist_sec_hidden": sec_hidden,
            "hist_mask": mask_b,
        }

    def encode_user_state(
        self,
        hist_audio: TrackAudioFeatures,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        *,
        prefix_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode user history (optionally truncated strictly to `prefix_len`) into taste + skip states."""
        if prefix_len is not None:
            p = int(prefix_len)
            hist_audio = TrackAudioFeatures(
                stream_compact=hist_audio.stream_compact[:, :p],
                trajectory=hist_audio.trajectory[:, :p],
                dynamics_16=hist_audio.dynamics_16[:, :p],
                stem_active=hist_audio.stem_active[:, :p],
                global_acoustic=(
                    hist_audio.global_acoustic[:, :p]
                    if hist_audio.global_acoustic is not None
                    else None
                ),
            )
            hist_engagement = ImplicitEngagement(
                completion_ratio=hist_engagement.completion_ratio[:, :p],
                play_count=hist_engagement.play_count[:, :p],
                recency_sec=hist_engagement.recency_sec[:, :p],
                delta_prev_sec=hist_engagement.delta_prev_sec[:, :p],
                session_boundary=hist_engagement.session_boundary[:, :p],
            )
            hist_mask = hist_mask[:, :p]

        enc = self.encode_history_causal(hist_audio, hist_engagement, hist_mask)
        hist_ctx = enc["hist_ctx"]
        hist_sec_hidden = enc["hist_sec_hidden"]
        mask_b = enc["hist_mask"]
        B = hist_ctx.shape[0]

        # Positive taste queries cross-attend over history with engagement-weighted attention bias
        # (completed & replayed tracks get positive attention prior; skipped tracks get negative prior).
        comp = _sanitize_completion_ratio(hist_engagement.completion_ratio, device=hist_ctx.device)
        plays = torch.log1p(hist_engagement.play_count.to(device=hist_ctx.device, dtype=torch.float32).clamp(min=0.0))
        eng_signal = (comp - float(self.cfg.skip_threshold)) + 0.15 * plays
        pos_bias = (self.pos_eng_bias_scale * eng_signal)[:, None, None, :]  # (B, 1, 1, T)

        q_pos = self.pos_queries.to(dtype=hist_ctx.dtype).unsqueeze(0).expand(B, self.cfg.n_pos_queries, self.cfg.d_model)
        for blk in self.pos_cross_blocks:
            q_pos = blk(q_pos, hist_ctx, kv_valid_mask=mask_b, kv_bias=pos_bias)
        q_pos = self.pos_out_norm(q_pos)
        pos_sec_q, pos_w = self.maxsim_head.project_queries(q_pos)

        # Negative skip-veto prototypes cross-attend over section tokens of skipped events ONLY.
        neg_sec_q, neg_w, has_skips = self.skip_veto_head.encode_skip_prototypes(
            hist_ctx=hist_ctx,
            hist_sec_hidden=hist_sec_hidden,
            completion_ratio=hist_engagement.completion_ratio.to(device=hist_ctx.device),
            hist_mask=mask_b,
        )

        return {
            "hist_ctx": hist_ctx,
            "user_pos_queries": pos_sec_q,
            "user_pos_weights": pos_w,
            "user_neg_queries": neg_sec_q,
            "user_neg_weights": neg_w,
            "has_skips": has_skips,
        }

    def score_candidate_sections(
        self,
        user_state: dict[str, torch.Tensor],
        cand_sections: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Score pre-encoded candidate section tokens `(B, C, K, d_sec)` or `(C, K, d_sec)`."""
        pos_scores, max_sim_per_q, best_sec = self.maxsim_head.score_sections(
            user_state["user_pos_queries"],
            user_state["user_pos_weights"],
            cand_sections,
        )
        veto_penalty, neg_match = self.skip_veto_head.compute_veto(
            user_state["user_neg_queries"],
            user_state["user_neg_weights"],
            user_state["has_skips"],
            cand_sections,
        )
        raw_scores = pos_scores + veto_penalty
        tau = self.temperature.to(dtype=raw_scores.dtype)
        logits = raw_scores / tau if apply_temperature else raw_scores
        return {
            "logits": logits,
            "raw_scores": raw_scores,
            "pos_scores": pos_scores,
            "veto_penalty": veto_penalty,
            "neg_match": neg_match,
            "max_sim_per_query": max_sim_per_q,
            "best_section_idx": best_sec,
            "temperature": tau,
        }

    def forward(
        self,
        hist_audio: TrackAudioFeatures,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        cand_audio: TrackAudioFeatures | None = None,
        *,
        cand_sections: torch.Tensor | None = None,
        prefix_len: int | None = None,
        apply_temperature: bool = True,
    ) -> dict[str, torch.Tensor]:
        """End-to-end forward: encode user taste & skip vetoes, then score candidate songs."""
        if cand_sections is None:
            if cand_audio is None:
                raise ValueError("Must provide either cand_audio or pre-encoded cand_sections")
            cand_sections = self.encode_candidates(cand_audio)

        user_state = self.encode_user_state(
            hist_audio,
            hist_engagement,
            hist_mask,
            prefix_len=prefix_len,
        )
        scored = self.score_candidate_sections(
            user_state,
            cand_sections,
            apply_temperature=apply_temperature,
        )
        scored.update(user_state)
        return scored


# ---------------------------------------------------------------------------
# End-to-End Audio-to-Taste Fine-Tuning Hook (`encoder_v2_base` integration)
# ---------------------------------------------------------------------------


_ENCODER_V2_CORE_READOUT_ATTRS: tuple[str, ...] = (
    "stream_cross_attn",
    "stream_projs",
    "gate_cross_attn",
    "stem_id_emb",
    "stem_gate_head",
    "pool_dynamics",
    "dynamics_head",
    "trajectory_delta",
)
_ENCODER_V2_GLOBAL_READOUT_ATTRS: tuple[str, ...] = (
    "pool_mulan",
    "mulan_head",
    "pool_clap2",
    "clap2_head",
    "pool_mert",
    "mert_head",
)
_ENCODER_V2_CORE_FAMILIES: tuple[str, ...] = ("stream", "gate", "dynamics")
_ENCODER_V2_GLOBAL_FAMILIES: tuple[str, ...] = ("mulan", "clap2", "mert")


def _require_attr(obj: nn.Module, name: str) -> Any:
    if not hasattr(obj, name):
        raise AttributeError(
            f"audio_encoder ({type(obj).__name__}) is missing required EncoderV2Base attribute {name!r}"
        )
    return getattr(obj, name)


def _unfreeze_module_or_param(obj: Any, name: str) -> None:
    if isinstance(obj, nn.Parameter):
        obj.requires_grad = True
    elif isinstance(obj, nn.Module):
        for p in obj.parameters():
            p.requires_grad = True
    else:
        raise AttributeError(
            f"Expected nn.Module or nn.Parameter for {name!r}, got {type(obj).__name__}"
        )


def configure_end_to_end_finetuning(
    audio_encoder: nn.Module,
    *,
    unfreeze_top_n: int = 0,
    unfreeze_readout_heads: bool = True,
    include_global_heads: bool = False,
) -> dict[str, Any]:
    """Freeze `EncoderV2Base` and optionally unfreeze only its top `N` transformer layers + readout heads.

    Fail-closed against real `EncoderV2Base` module structure: raises `AttributeError` if any
    expected trunk (`layers`) or acoustic readout module/parameter (`stream_cross_attn`,
    `stream_projs`, `gate_cross_attn`, `stem_id_emb`, `stem_gate_head`, `pool_dynamics`,
    `dynamics_head`, `trajectory_delta`, `head_norms`, `layer_weights`) is missing.
    """
    n = int(unfreeze_top_n)
    if n < 0:
        raise ValueError(f"unfreeze_top_n must be >= 0, got {unfreeze_top_n}")

    for p in audio_encoder.parameters():
        p.requires_grad = False

    upper = _require_attr(audio_encoder, "layers")
    if not isinstance(upper, nn.ModuleList):
        raise AttributeError(
            f"audio_encoder.layers must be nn.ModuleList, got {type(upper).__name__}"
        )

    unfrozen_modules: list[str] = []

    if n > 0:
        start_idx = max(0, len(upper) - n)
        for idx in range(start_idx, len(upper)):
            _unfreeze_module_or_param(upper[idx], f"layers[{idx}]")
            unfrozen_modules.append(f"layers[{idx}]")

        if unfreeze_readout_heads:
            readout_attrs = list(_ENCODER_V2_CORE_READOUT_ATTRS)
            families = list(_ENCODER_V2_CORE_FAMILIES)
            if include_global_heads:
                readout_attrs.extend(_ENCODER_V2_GLOBAL_READOUT_ATTRS)
                families.extend(_ENCODER_V2_GLOBAL_FAMILIES)

            for attr in readout_attrs:
                sub = _require_attr(audio_encoder, attr)
                _unfreeze_module_or_param(sub, attr)
                unfrozen_modules.append(attr)

            head_norms = _require_attr(audio_encoder, "head_norms")
            if not isinstance(head_norms, nn.ModuleDict):
                raise AttributeError(f"audio_encoder.head_norms must be nn.ModuleDict, got {type(head_norms).__name__}")
            for fam in families:
                if fam not in head_norms:
                    raise AttributeError(f"audio_encoder.head_norms missing required family key {fam!r}")
                _unfreeze_module_or_param(head_norms[fam], f"head_norms[{fam}]")
                unfrozen_modules.append(f"head_norms[{fam}]")

            layer_weights = _require_attr(audio_encoder, "layer_weights")
            if not isinstance(layer_weights, nn.ModuleDict):
                raise AttributeError(
                    f"audio_encoder.layer_weights must be nn.ModuleDict, got {type(layer_weights).__name__}"
                )
            if getattr(audio_encoder, "use_layer_weighting", len(layer_weights) > 0):
                for fam in families:
                    if fam not in layer_weights:
                        raise AttributeError(f"audio_encoder.layer_weights missing required family key {fam!r}")
                    _unfreeze_module_or_param(layer_weights[fam], f"layer_weights[{fam}]")
                    unfrozen_modules.append(f"layer_weights[{fam}]")

    trainable_params = sum(p.numel() for p in audio_encoder.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in audio_encoder.parameters())
    return {
        "unfreeze_top_n": n,
        "unfrozen_modules": unfrozen_modules,
        "trainable_audio_params": trainable_params,
        "total_audio_params": total_params,
    }


class AudioToTasteBridge(nn.Module):
    """Joint wrapper connecting an `EncoderV2Base` audio encoder directly to `UserTasteTransformer`.

    Supports both frozen audio extraction (`unfreeze_top_n=0`, runs encoder under `torch.no_grad()`)
    and joint end-to-end fine-tuning (`unfreeze_top_n > 0`, backpropagates taste gradients into the
    top `N` `encoder_v2_base` transformer layers + active acoustic readout modules).
    """

    def __init__(
        self,
        audio_encoder: nn.Module,
        taste_model: UserTasteTransformer,
        *,
        unfreeze_top_n: int = 0,
        unfreeze_readout_heads: bool = True,
        include_global_heads: bool = False,
    ):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.taste_model = taste_model
        self.include_global_heads = bool(include_global_heads)
        self.finetune_report = configure_end_to_end_finetuning(
            self.audio_encoder,
            unfreeze_top_n=unfreeze_top_n,
            unfreeze_readout_heads=unfreeze_readout_heads,
            include_global_heads=include_global_heads,
        )
        self.unfreeze_top_n = int(unfreeze_top_n)

    def extract_audio_features(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> TrackAudioFeatures:
        """Run `audio_encoder` on `(*lead, 240, T_frames)` + `(*lead, T_frames, 4)` -> `TrackAudioFeatures`."""
        lead = feats.shape[:-2]
        flat_n = math.prod(lead) if lead else 1
        f_flat = feats.reshape(flat_n, feats.shape[-2], feats.shape[-1])
        a_flat = aux_stats.reshape(flat_n, aux_stats.shape[-2], aux_stats.shape[-1])

        def _call() -> dict[str, torch.Tensor]:
            if hasattr(self.audio_encoder, "forward_features"):
                return self.audio_encoder.forward_features(f_flat, a_flat, return_teacher=False)
            return self.audio_encoder(f_flat, a_flat)

        if self.unfreeze_top_n == 0:
            self.audio_encoder.eval()
            with torch.no_grad():
                out = _call()
        else:
            out = _call()

        taf = TrackAudioFeatures.from_encoder_v2_outputs(
            out, include_global_heads=self.include_global_heads
        )
        return TrackAudioFeatures(
            stream_compact=taf.stream_compact.reshape(*lead, *taf.stream_compact.shape[1:]),
            trajectory=taf.trajectory.reshape(*lead, *taf.trajectory.shape[1:]),
            dynamics_16=taf.dynamics_16.reshape(*lead, *taf.dynamics_16.shape[1:]),
            stem_active=taf.stem_active.reshape(*lead, *taf.stem_active.shape[1:]),
            global_acoustic=(
                taf.global_acoustic.reshape(*lead, *taf.global_acoustic.shape[1:])
                if taf.global_acoustic is not None
                else None
            ),
        )

    def forward(
        self,
        hist_feats: torch.Tensor,
        hist_aux: torch.Tensor,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_aux: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hist_audio = self.extract_audio_features(hist_feats, hist_aux)
        cand_audio = self.extract_audio_features(cand_feats, cand_aux)
        return self.taste_model(hist_audio, hist_engagement, hist_mask, cand_audio=cand_audio)
