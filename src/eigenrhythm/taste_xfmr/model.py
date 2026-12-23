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
    """Raw `encoder_v2` / `encoder_v2.2` audio representation for history or candidate tracks.

    Leading batch/sequence dimensions `(*lead)` can be `(B, T)` for user histories,
    `(B, C)` for per-user candidate pools, `(C,)` for a shared catalog, or `(N,)` for tracks.
    Supports all 8 `encoder_v2.2` acoustic heads (`stream_compact`, `stem_active`, `dynamics_16`,
    `trajectory`, `mulan_emb`+`clap2_emb`+`mert_emb` in `global_acoustic`, and `acoustic_mrl_emb`)
    plus optional Stage-2 `cf_emb` (omitted / zeroed in `0%-CF` mode).
    Contract: `dynamics_16[..., 8]` is strictly `mix_db`.
    """

    stream_compact: torch.Tensor  # (*lead, 5, K, 256)
    trajectory: torch.Tensor  # (*lead, K)
    dynamics_16: torch.Tensor  # (*lead, 16) with [..., 8] == mix_db
    stem_active: torch.Tensor  # (*lead, K, 4)
    global_acoustic: torch.Tensor | None = None  # optional (*lead, D_glob) e.g. mulan+clap2+mert (1536)
    acoustic_mrl_emb: torch.Tensor | None = None  # optional (*lead, 256) encoder_v2.2 MRL acoustic head
    cf_emb: torch.Tensor | None = None  # optional (*lead, 256/512) Stage-2 CF head (None in 0%-CF mode)
    clap2_l_emb: torch.Tensor | None = None  # optional (*lead, 960) encoder_v2.3 CLAP2-L head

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
            acoustic_mrl_emb=(
                self.acoustic_mrl_emb.to(device=device, dtype=dtype)
                if self.acoustic_mrl_emb is not None
                else None
            ),
            cf_emb=(
                self.cf_emb.to(device=device, dtype=dtype)
                if self.cf_emb is not None
                else None
            ),
            clap2_l_emb=(
                self.clap2_l_emb.to(device=device, dtype=dtype)
                if self.clap2_l_emb is not None
                else None
            ),
        )

    def with_cf_zeroed(self) -> TrackAudioFeatures:
        """Return a shallow view with `cf_emb=None` for strict `0%-CF` pure-audio scoring."""
        return TrackAudioFeatures(
            stream_compact=self.stream_compact,
            trajectory=self.trajectory,
            dynamics_16=self.dynamics_16,
            stem_active=self.stem_active,
            global_acoustic=self.global_acoustic,
            acoustic_mrl_emb=self.acoustic_mrl_emb,
            cf_emb=None,
            clap2_l_emb=self.clap2_l_emb,
        )

    def gather_leading(self, indices: torch.Tensor) -> TrackAudioFeatures:
        """Index a 1D catalog `TrackAudioFeatures` `(N, ...)` with arbitrary integer tensor `indices`.

        Uses `torch.index_select` over flattened indices plus a static reshape so compiled
        TorchTPU/XLA/Inductor steps lower directly to a static-shape gather with zero graph
        breaks and native `int32`/`int64` index support.
        """
        idx = indices.to(device=self.stream_compact.device)
        if idx.dtype not in (torch.int32, torch.int64):
            idx = idx.to(dtype=torch.int64)
        lead = tuple(idx.shape)
        flat_idx = idx.reshape(-1)

        def _sel(t: torch.Tensor) -> torch.Tensor:
            return torch.index_select(t, 0, flat_idx).reshape(*lead, *t.shape[1:])

        return TrackAudioFeatures(
            stream_compact=_sel(self.stream_compact),
            trajectory=_sel(self.trajectory),
            dynamics_16=_sel(self.dynamics_16),
            stem_active=_sel(self.stem_active),
            global_acoustic=(
                _sel(self.global_acoustic) if self.global_acoustic is not None else None
            ),
            acoustic_mrl_emb=(
                _sel(self.acoustic_mrl_emb) if self.acoustic_mrl_emb is not None else None
            ),
            cf_emb=(
                _sel(self.cf_emb) if self.cf_emb is not None else None
            ),
            clap2_l_emb=(
                _sel(self.clap2_l_emb) if self.clap2_l_emb is not None else None
            ),
        )

    @classmethod
    def from_encoder_v2_outputs(
        cls,
        outputs: dict[str, torch.Tensor],
        *,
        include_global_heads: bool = False,
        include_acoustic_mrl: bool = False,
        include_cf: bool = False,
        include_clap2_l: bool = False,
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
        mrl = outputs.get("acoustic_mrl_emb") if include_acoustic_mrl else None
        cf = outputs.get("cf_emb") if include_cf else None
        clap2_l = outputs.get("clap2_l_emb") if include_clap2_l else None
        return cls(
            stream_compact=outputs["stream_compact"],
            trajectory=outputs["trajectory"],
            dynamics_16=outputs["dynamics_16"],
            stem_active=outputs["stem_active"],
            global_acoustic=glob,
            acoustic_mrl_emb=mrl,
            cf_emb=cf,
            clap2_l_emb=clap2_l,
        )


def register_catalog_table_buffers(module: nn.Module, catalog: TrackAudioFeatures) -> None:
    """Register frozen on-device catalog tensors as `persistent=False` buffers on a step wrapper.

    Keeps the catalog outside `UserTasteTransformer` (preserving `assert_no_item_id_tables()`),
    strictly non-trainable (`requires_grad=False`), and excluded from `state_dict()` checkpoints.
    """
    module.register_buffer("_cat_stream_compact", catalog.stream_compact.detach(), persistent=False)
    module.register_buffer("_cat_trajectory", catalog.trajectory.detach(), persistent=False)
    module.register_buffer("_cat_dynamics_16", catalog.dynamics_16.detach(), persistent=False)
    module.register_buffer("_cat_stem_active", catalog.stem_active.detach(), persistent=False)
    module.register_buffer(
        "_cat_global_acoustic",
        catalog.global_acoustic.detach() if catalog.global_acoustic is not None else None,
        persistent=False,
    )
    module.register_buffer(
        "_cat_acoustic_mrl_emb",
        catalog.acoustic_mrl_emb.detach() if catalog.acoustic_mrl_emb is not None else None,
        persistent=False,
    )
    module.register_buffer(
        "_cat_cf_emb",
        catalog.cf_emb.detach() if catalog.cf_emb is not None else None,
        persistent=False,
    )
    module.register_buffer(
        "_cat_clap2_l_emb",
        catalog.clap2_l_emb.detach() if catalog.clap2_l_emb is not None else None,
        persistent=False,
    )


def catalog_table_from_buffers(module: nn.Module) -> TrackAudioFeatures:
    """Reconstruct a `TrackAudioFeatures` view from buffers registered via `register_catalog_table_buffers`."""
    return TrackAudioFeatures(
        stream_compact=getattr(module, "_cat_stream_compact"),
        trajectory=getattr(module, "_cat_trajectory"),
        dynamics_16=getattr(module, "_cat_dynamics_16"),
        stem_active=getattr(module, "_cat_stem_active"),
        global_acoustic=getattr(module, "_cat_global_acoustic"),
        acoustic_mrl_emb=getattr(module, "_cat_acoustic_mrl_emb"),
        cf_emb=getattr(module, "_cat_cf_emb"),
        clap2_l_emb=getattr(module, "_cat_clap2_l_emb", None),
    )


@dataclass
class ImplicitEngagement:
    """Continuous implicit engagement signals per history event `(B, T)` (no like/dislike clicks)."""

    completion_ratio: torch.Tensor  # (B, T) in [0.0, 1.0]; < skip_threshold => implicit skip
    play_count: torch.Tensor  # (B, T) >= 0.0
    recency_sec: torch.Tensor  # (B, T) >= 0.0 seconds before prediction time
    delta_prev_sec: torch.Tensor  # (B, T) >= 0.0 seconds since previous event
    session_boundary: torch.Tensor  # (B, T) in {0.0, 1.0}
    # Optional v2 strictly causal & skip-veto signals (None preserves exact legacy behavior)
    rel_age_days: torch.Tensor | None = None  # (B, T) >= 0.0 elapsed days since user's first listen
    prev_is_skip_proxy: torch.Tensor | None = None  # (B, T) in {0.0, 1.0} (causal shift of prior skip)
    is_skip_proxy: torch.Tensor | None = None  # (B, T) in {0.0, 1.0} (observed skip for SkipVetoHead)
    causal_completion_v2: torch.Tensor | None = None  # (B, T) in [0.0, 1.0] (strictly causal completion for ParaTTT)
    completion_is_proxy: bool = False  # True when completion_ratio is an engagement-tier proxy (not true playback frac)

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
            rel_age_days=(
                self.rel_age_days.to(device=device, dtype=dtype)
                if self.rel_age_days is not None
                else None
            ),
            prev_is_skip_proxy=(
                self.prev_is_skip_proxy.to(device=device, dtype=dtype)
                if self.prev_is_skip_proxy is not None
                else None
            ),
            is_skip_proxy=(
                self.is_skip_proxy.to(device=device, dtype=dtype)
                if self.is_skip_proxy is not None
                else None
            ),
            causal_completion_v2=(
                self.causal_completion_v2.to(device=device, dtype=dtype)
                if self.causal_completion_v2 is not None
                else None
            ),
            completion_is_proxy=bool(self.completion_is_proxy),
        )


ASPECT_NAMES_6: tuple[str, ...] = ("mulan", "clap2", "clap2_l", "mert", "stems", "cf")


@dataclass
class TasteXfmrConfig:
    """Configuration for the 10M (`base`) and ~40-50M (`large`) User-Taste Transformer."""

    preset: str = "base"
    # Raw encoder_v2 / encoder_v2.2 feature contract
    n_streams: int = 5
    temporal_k: int = 6
    compact_dim: int = 256
    trajectory_dim: int = 6
    dynamics_dim: int = 16
    n_stems_gate: int = 4
    global_acoustic_dim: int = 0
    acoustic_mrl_dim: int = 0
    clap2_l_dim: int = 0
    cf_dim: int = 0
    cf_dropout_prob: float = 0.0

    # Opt-in Wave 0 multi-aspect un-bottlenecking & expanded prototypes (0/False => exact legacy parity)
    n_aspects: int = 0  # 0 => legacy single-vector bottleneck; 6 => (mulan, clap2, clap2_l, mert, stems, cf)
    d_aspect: int = 128  # per-aspect L2-normed embedding dim when n_aspects > 0
    n_pos_prototypes: int = 0  # 0 => use n_pos_queries; >0 => expanded positive prototype count (e.g. 24)
    use_max_prototype_routing: bool = False  # max-routed prototype aggregation for eclectic Q4 users
    use_v2_session_recency_emb: bool = False  # causal v2 session/recency/prev-skip residual embedding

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

    # Phase 2 Crucible (R1+R2+R3) session-geometry primitives (default-enabled; disable for exact legacy parity)
    use_step_coherence: bool = True
    use_monotone_tail_guard: bool = True
    use_causal_taste_islands: bool = True
    n_taste_islands: int = 4
    session_ema_decay: float = 0.75
    island_ema_decay: float = 0.25
    island_dormant_mask: bool = True
    use_catalog_mean_center: bool = True
    use_crucible_head: bool = True

    # Opt-in ParaTTT hybrid sequence layers (default-off => exact legacy parity)
    use_parattt_hybrid: bool = False
    parattt_layer_indices: tuple[int, ...] = (1, 3)
    parattt_chunk_size: int = 32
    parattt_n_iters: int = 2
    parattt_use_hdr: bool = True
    parattt_centered: bool = True

    # Opt-in Final-Block Width Branching (arXiv:2612.04683; default-off => exact legacy parity)
    use_final_block_branch: bool = False
    final_branch_n: int = 2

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
        if int(self.n_taste_islands) < 1:
            raise ValueError(f"n_taste_islands must be >= 1, got {self.n_taste_islands}")
        if not (0.0 < float(self.session_ema_decay) <= 1.0):
            raise ValueError(f"session_ema_decay must be in (0, 1], got {self.session_ema_decay}")
        if not (0.0 < float(self.island_ema_decay) <= 1.0):
            raise ValueError(f"island_ema_decay must be in (0, 1], got {self.island_ema_decay}")
        if int(self.acoustic_mrl_dim) < 0 or int(self.cf_dim) < 0 or int(self.clap2_l_dim) < 0:
            raise ValueError("acoustic_mrl_dim, clap2_l_dim, and cf_dim must be >= 0")
        if not (0.0 <= float(self.cf_dropout_prob) <= 1.0):
            raise ValueError(f"cf_dropout_prob must be in [0, 1], got {self.cf_dropout_prob}")
        if int(self.n_aspects) not in (0, 6):
            raise ValueError(f"n_aspects must be 0 (legacy) or 6 (Wave-0 aspect split), got {self.n_aspects}")
        if int(self.n_aspects) > 0 and int(self.d_aspect) < 16:
            raise ValueError(f"d_aspect must be >= 16 when n_aspects > 0, got {self.d_aspect}")
        if int(self.n_pos_prototypes) < 0:
            raise ValueError(f"n_pos_prototypes must be >= 0, got {self.n_pos_prototypes}")
        if not isinstance(self.parattt_layer_indices, tuple):
            self.parattt_layer_indices = tuple(int(i) for i in self.parattt_layer_indices)
        else:
            self.parattt_layer_indices = tuple(int(i) for i in self.parattt_layer_indices)
        if any(i < 0 for i in self.parattt_layer_indices):
            raise ValueError(f"parattt_layer_indices must be >= 0, got {self.parattt_layer_indices}")
        if int(self.parattt_chunk_size) < 1:
            raise ValueError(f"parattt_chunk_size must be >= 1, got {self.parattt_chunk_size}")
        if int(self.parattt_n_iters) < 1:
            raise ValueError(f"parattt_n_iters must be >= 1, got {self.parattt_n_iters}")
        if int(self.final_branch_n) < 1:
            raise ValueError(f"final_branch_n must be >= 1, got {self.final_branch_n}")

    @property
    def effective_n_pos_queries(self) -> int:
        return int(self.n_pos_prototypes) if int(self.n_pos_prototypes) > 0 else int(self.n_pos_queries)

    @classmethod
    def small(cls, **overrides: Any) -> TasteXfmrConfig:
        """~10-17M-parameter preset (64-aligned Tensor Core dims, Phase 3 small tier)."""
        params: dict[str, Any] = dict(
            preset="small",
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
    def medium(cls, **overrides: Any) -> TasteXfmrConfig:
        """~24-26M-parameter preset (64-aligned Tensor Core dims, upper 10M-30M tier)."""
        params: dict[str, Any] = dict(
            preset="medium",
            d_model=448,
            d_section=256,
            n_heads=7,
            n_kv_heads=7,
            ffn_dim=1152,
            n_layers=5,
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
    def with_v22_heads(
        cls,
        preset: str = "base",
        *,
        include_cf: bool = True,
        cf_dim: int | None = None,
        cf_dropout_prob: float = 0.25,
        **overrides: Any,
    ) -> TasteXfmrConfig:
        """Build a preset wired for all 8 `encoder_v2.2`/`v2.3.1` acoustic heads + optional Stage-2 `cf_emb`."""
        eff_cf_dim = 0 if not include_cf else (256 if cf_dim is None else int(cf_dim))
        v22_defaults: dict[str, Any] = dict(
            global_acoustic_dim=1536,  # mulan_emb (512) + clap2_emb (512) + mert_emb (512)
            acoustic_mrl_dim=256,  # acoustic_mrl_emb (256)
            cf_dim=eff_cf_dim,
            cf_dropout_prob=float(cf_dropout_prob) if eff_cf_dim > 0 else 0.0,
        )
        v22_defaults.update(overrides)
        return cls.from_preset(preset, **v22_defaults)

    @classmethod
    def wave0_aspect6(
        cls,
        preset: str = "base",
        *,
        include_cf: bool = True,
        cf_dim: int | None = None,
        clap2_l_dim: int = 960,
        d_aspect: int = 128,
        n_pos_prototypes: int = 24,
        cf_dropout_prob: float = 0.25,
        max_seq_len: int = 4096,
        **overrides: Any,
    ) -> TasteXfmrConfig:
        """Opt-in Wave-0 un-bottlenecked preset: `M_a=6` aspects + `M_pos=24` prototypes + v2 session/recency."""
        eff_cf_dim = 0 if not include_cf else (512 if cf_dim is None else int(cf_dim))
        w0_defaults: dict[str, Any] = dict(
            global_acoustic_dim=1536,  # mulan (512) + clap2 (512) + mert (512)
            acoustic_mrl_dim=256,
            clap2_l_dim=int(clap2_l_dim),
            cf_dim=eff_cf_dim,
            cf_dropout_prob=float(cf_dropout_prob) if eff_cf_dim > 0 else 0.0,
            n_aspects=6,
            d_aspect=int(d_aspect),
            n_pos_prototypes=int(n_pos_prototypes),
            use_max_prototype_routing=True,
            use_v2_session_recency_emb=True,
            max_seq_len=int(max_seq_len),
        )
        w0_defaults.update(overrides)
        return cls.from_preset(preset, **w0_defaults)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> TasteXfmrConfig:
        key = str(name).strip().lower()
        if key == "small":
            return cls.small(**overrides)
        if key == "base":
            return cls.base(**overrides)
        if key == "medium":
            return cls.medium(**overrides)
        if key == "large":
            return cls.large(**overrides)
        if key == "tiny":
            return cls.tiny(**overrides)
        raise ValueError(
            f"Unknown TasteXfmrConfig preset {name!r}; expected 'tiny', 'small', 'base', 'medium', or 'large'"
        )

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
        # Prevent all-False rows (which yield NaN in softmax) by allowing self-diagonal when empty (branchless).
        empty_row = ~allowed.any(dim=-1)  # (B, T)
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
        # Audit2 P1-1: Dual SDPA calls must use dropout_p=0.0 so independent random masks
        # never break differential common-mode noise cancellation (`o1 - lam * o2`);
        # regularization is preserved by `self.out_drop`.
        drop_p = 0.0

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
            # Branchless fallback: unmask index 0 on empty rows to keep SDPA finite (output is zeroed below).
            s0_force = torch.zeros_like(kv_ok)
            s0_force[:, 0] = ~has_any
            safe_ok = kv_ok | s0_force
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

        # Audit2 P1-1: Keep SDPA dropout_p=0.0 inside CrossDiffV2Attention so dual SDPA calls
        # preserve exact differential common-mode cancellation (regularization via self.out_drop).
        drop_p = 0.0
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


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-6)))


def _sanitize_completion_ratio(
    completion_ratio: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sanitize `completion_ratio` to finite fp32 values in `[0.0, 1.0]` (`NaN`/`-inf` -> `0.0`, `+inf` -> `1.0`)."""
    t = completion_ratio.to(device=device, dtype=torch.float32) if device is not None else completion_ratio.float()
    return torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def _sanitize_nonneg_scalar(
    x: torch.Tensor,
    *,
    max_val: float = 1e7,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sanitize non-negative scalar signals (`delta_prev_sec`, `recency_sec`, `play_count`) to finite fp32 `[0, max_val]`."""
    t = x.to(device=device, dtype=torch.float32) if device is not None else x.float()
    return torch.nan_to_num(t, nan=0.0, posinf=float(max_val), neginf=0.0).clamp(0.0, float(max_val))


def _sanitize_unit_flag(
    x: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sanitize `[0, 1]` indicator signals (`session_boundary`) to finite fp32 `[0.0, 1.0]`."""
    t = x.to(device=device, dtype=torch.float32) if device is not None else x.float()
    return torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize along last dim in fp32 with exact 0.0 output and finite 0.0 grad on zero/NaN vectors."""
    x32 = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    sq_norm = (x32 * x32).sum(dim=-1, keepdim=True)
    has_norm = sq_norm > (eps * eps)
    safe_sq = torch.where(has_norm, sq_norm, torch.ones_like(sq_norm))
    inv_norm = torch.rsqrt(safe_sq)
    return torch.where(has_norm, x32 * inv_norm, torch.zeros_like(x32))


def pool_track_section_vectors(
    section_tokens: torch.Tensor,
    section_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool `(*lead, K, D)` section tokens into L2-normalized track vectors `(*lead, D)` in fp32.

    When `section_valid_mask` (`(*lead, K)` bool) is provided, strictly excludes masked (unheard)
    sections from both forward pooling and backward gradients (`0.0` leakage).
    """
    sec = section_tokens.float()
    if section_valid_mask is not None:
        vm = section_valid_mask.to(device=sec.device, dtype=torch.bool)
        if tuple(vm.shape) != tuple(sec.shape[:-1]):
            raise ValueError(
                f"section_valid_mask shape must be {tuple(sec.shape[:-1])}, got {tuple(vm.shape)}"
            )
        has_any = vm.any(dim=-1)
        k0_force = torch.zeros_like(vm)
        k0_force[..., 0] = ~has_any
        vm = vm | k0_force
        sec_masked = sec.masked_fill(~vm.unsqueeze(-1), 0.0)
        denom = vm.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        pooled = sec_masked.sum(dim=-2) / denom
    else:
        pooled = sec.mean(dim=-2)
    return _safe_l2_normalize(pooled)


def compute_causal_session_geometry(
    track_vecs: torch.Tensor,
    delta_prev_sec: torch.Tensor,
    session_boundary: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    positive_mask: torch.Tensor | None = None,
    session_ema_decay: float = 0.75,
    n_islands: int = 4,
    island_ema_decay: float = 0.25,
    compute_islands: bool = True,
    return_step_islands: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute strictly causal 4-dim step-coherence telemetry `z_step(t)` and `K` spherical taste islands.

    Causality contract:
      - At every step `t`, `z_step[:, t]` = `[<x_{t-1}, x_{t-2}>, <x_{t-1}, mu_sess>, <mu_long, mu_sess>,
        log1p(dt_prev / 60)]` uses strictly past positive events `< t` (with `session_boundary[:, t] >= 0.5`
        resetting the current session state `mu_sess`, `x_{t-1}`, `x_{t-2}`, `dt_prev` before reading
        `z_step[:, t]`, and safe zero-fill at `t=0, 1` / single-track sessions).
      - When `positive_mask` is provided (e.g. `completion_ratio >= skip_threshold`), skipped tracks
        (`~positive_mask`) are NOT folded into `prev1`, `prev2`, `sess_ema`, `long_sum`, or positive
        taste `island_prototypes`, keeping `mu_sess_final` and islands pure positive taste while
        still allowing `SkipVetoHead` to process skipped tracks separately.
      - Causal spherical taste islands at step `t` (`step_island_prototypes[:, t]`) depend strictly on
        past valid non-zero positive plays `< t`, never touching event `t`, `> t`, or candidates.
      - Final prediction-time states (`z_step_final`, `mu_sess_final`, `mu_long_final`,
        `island_prototypes`, `island_weights`, `island_valid`) reflect all valid positive history events
        `0..T-1` and ignore padded (`~valid_mask`) and skipped (`~positive_mask`) positions.
    """
    if track_vecs.ndim != 3:
        raise ValueError(f"track_vecs must have shape (B, T, D), got {tuple(track_vecs.shape)}")
    B, T, D = track_vecs.shape
    device = track_vecs.device
    K = int(n_islands) if compute_islands else 0
    decay = float(session_ema_decay)
    isl_alpha = float(island_ema_decay)

    x_norm = _safe_l2_normalize(track_vecs)  # (B, T, D) fp32
    x_has_norm = (x_norm * x_norm).sum(dim=-1) > 1e-10  # (B, T) bool
    dt_safe = _sanitize_nonneg_scalar(delta_prev_sec, device=device)  # (B, T) fp32
    sess_b = _sanitize_unit_flag(session_boundary, device=device) >= 0.5  # (B, T) bool
    valid = valid_mask.to(device=device, dtype=torch.bool)  # (B, T) bool
    if positive_mask is not None:
        if tuple(positive_mask.shape) != (B, T):
            raise ValueError(
                f"positive_mask must have shape {(B, T)}, got {tuple(positive_mask.shape)}"
            )
        pos_valid = valid & positive_mask.to(device=device, dtype=torch.bool)
    else:
        pos_valid = valid

    zeros_bd = torch.zeros((B, D), device=device, dtype=torch.float32)
    zeros_b = torch.zeros((B,), device=device, dtype=torch.float32)

    prev1 = zeros_bd
    prev2 = zeros_bd
    sess_ema = zeros_bd
    long_sum = zeros_bd
    sess_len = torch.zeros((B,), device=device, dtype=torch.long)
    prev_dt = zeros_b

    if K > 0:
        isl_c = torch.zeros((B, K, D), device=device, dtype=torch.float32)
        isl_cnt = torch.zeros((B, K), device=device, dtype=torch.float32)
        isl_val = torch.zeros((B, K), device=device, dtype=torch.bool)
        k_arange = torch.arange(K, device=device)
    else:
        isl_c = torch.zeros((B, 0, D), device=device, dtype=torch.float32)
        isl_cnt = torch.zeros((B, 0), device=device, dtype=torch.float32)
        isl_val = torch.zeros((B, 0), device=device, dtype=torch.bool)
        k_arange = torch.empty((0,), device=device, dtype=torch.long)

    def _compute_z_vec(
        p1: torch.Tensor,
        p2: torch.Tensor,
        s_ema: torch.Tensor,
        l_sum: torch.Tensor,
        s_len: torch.Tensor,
        p_dt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_s = _safe_l2_normalize(s_ema)
        mu_l = _safe_l2_normalize(l_sum)
        has_1 = (s_len >= 1).float()
        has_2 = (s_len >= 2).float()
        c_x1_x2 = (p1 * p2).sum(dim=-1) * has_2
        c_x1_sess = (p1 * mu_s).sum(dim=-1) * has_1
        rho = (mu_l * mu_s).sum(dim=-1) * has_1
        log_dt = torch.log1p(p_dt / 60.0) * has_2
        return torch.stack([c_x1_x2, c_x1_sess, rho, log_dt], dim=-1), mu_s, mu_l

    z_steps: list[torch.Tensor] = []
    step_isl_c: list[torch.Tensor] = []
    step_isl_pi: list[torch.Tensor] = []
    step_isl_val: list[torch.Tensor] = []

    for t in range(T):
        v_t = valid[:, t]
        is_bound = v_t & sess_b[:, t]
        r_mask_d = is_bound.unsqueeze(-1)

        # Reset session-local state on session_boundary == 1.0 before reading z_step(t)
        prev1 = torch.where(r_mask_d, zeros_bd, prev1)
        prev2 = torch.where(r_mask_d, zeros_bd, prev2)
        sess_ema = torch.where(r_mask_d, zeros_bd, sess_ema)
        sess_len = torch.where(is_bound, torch.zeros_like(sess_len), sess_len)
        prev_dt = torch.where(is_bound, zeros_b, prev_dt)

        # Strictly causal telemetry & islands BEFORE observing track t
        z_t, _, _ = _compute_z_vec(prev1, prev2, sess_ema, long_sum, sess_len, prev_dt)
        z_t = torch.where(v_t.unsqueeze(-1), z_t, torch.zeros_like(z_t))
        z_steps.append(z_t)

        if return_step_islands and K > 0:
            pi_t = isl_cnt / isl_cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)
            step_isl_c.append(isl_c)
            step_isl_pi.append(pi_t)
            step_isl_val.append(isl_val)

        # Fold valid POSITIVE track t into causal positive-taste state for subsequent steps (> t)
        # and prediction time (t = T); skipped tracks (~pos_valid) never corrupt mu_sess_final or islands.
        x_t = x_norm[:, t, :]
        p_t = pos_valid[:, t]
        active_x = p_t & x_has_norm[:, t]
        p_d = p_t.unsqueeze(-1)
        ax_d = active_x.unsqueeze(-1)

        new_prev_dt = torch.where(sess_len >= 1, dt_safe[:, t], zeros_b)
        prev_dt = torch.where(p_t, new_prev_dt, prev_dt)

        new_prev2 = prev1
        new_prev1 = x_t
        new_sess_ema = torch.where((sess_len == 0).unsqueeze(-1), x_t, decay * sess_ema + x_t)

        prev2 = torch.where(p_d, new_prev2, prev2)
        prev1 = torch.where(p_d, new_prev1, prev1)
        sess_ema = torch.where(p_d, new_sess_ema, sess_ema)
        sess_len = torch.where(p_t, sess_len + 1, sess_len)
        long_sum = torch.where(ax_d, long_sum + x_t, long_sum)

        if K > 0:
            n_filled = isl_val.sum(dim=-1)
            sims = (isl_c * x_t.unsqueeze(1)).sum(dim=-1)
            sims_masked = sims.masked_fill(~isl_val, -2.0)
            max_sim, best_k = sims_masked.max(dim=-1)

            should_seed = active_x & ((n_filled == 0) | ((n_filled < K) & (max_sim < 0.95)))
            should_ema = active_x & (~should_seed)

            seed_slot = n_filled.clamp(max=K - 1)
            seed_mask = should_seed.unsqueeze(-1) & (k_arange.unsqueeze(0) == seed_slot.unsqueeze(-1))
            ema_mask = should_ema.unsqueeze(-1) & (k_arange.unsqueeze(0) == best_k.unsqueeze(-1))

            ema_updated = _safe_l2_normalize((1.0 - isl_alpha) * isl_c + isl_alpha * x_t.unsqueeze(1))
            x_exp = x_t.unsqueeze(1).expand(B, K, D)

            isl_c = torch.where(seed_mask.unsqueeze(-1), x_exp, isl_c)
            isl_c = torch.where(ema_mask.unsqueeze(-1), ema_updated, isl_c)
            isl_cnt = torch.where(seed_mask, torch.ones_like(isl_cnt), isl_cnt)
            isl_cnt = torch.where(ema_mask, isl_cnt + 1.0, isl_cnt)
            isl_val = isl_val | seed_mask

    z_step = torch.stack(z_steps, dim=1) if T > 0 else torch.zeros((B, 0, 4), device=device, dtype=torch.float32)
    z_step_final, mu_sess_final, mu_long_final = _compute_z_vec(
        prev1, prev2, sess_ema, long_sum, sess_len, prev_dt
    )
    isl_pi = (
        isl_cnt / isl_cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if K > 0
        else torch.zeros((B, 0), device=device, dtype=torch.float32)
    )

    out: dict[str, torch.Tensor] = {
        "z_step": z_step,
        "z_step_final": z_step_final,
        "mu_sess_final": mu_sess_final,
        "mu_long_final": mu_long_final,
        "island_prototypes": isl_c,
        "island_weights": isl_pi,
        "island_valid": isl_val,
    }
    if return_step_islands and K > 0:
        out["step_island_prototypes"] = (
            torch.stack(step_isl_c, dim=1)
            if T > 0
            else torch.zeros((B, 0, K, D), device=device, dtype=torch.float32)
        )
        out["step_island_weights"] = (
            torch.stack(step_isl_pi, dim=1)
            if T > 0
            else torch.zeros((B, 0, K), device=device, dtype=torch.float32)
        )
        out["step_island_valid"] = (
            torch.stack(step_isl_val, dim=1)
            if T > 0
            else torch.zeros((B, 0, K), device=device, dtype=torch.bool)
        )
    return out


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


def fit_global_head_means(
    global_acoustic: torch.Tensor | Any,
    head_dims: tuple[int, ...] = (512, 512, 512),
    *,
    allow_mask: torch.Tensor | Any | None = None,
) -> torch.Tensor:
    """Fit train-only per-head mean vectors for global acoustic heads (Audit2 P0-2).

    Returns a flat `(sum(head_dims),)` fp32 tensor storing the mean of each L2-normalized head
    computed strictly on `allow_mask == True` rows (zero test/held-out leakage).
    """
    g = torch.as_tensor(global_acoustic, dtype=torch.float32)
    if g.ndim != 2:
        raise ValueError(f"global_acoustic must be 2D (N, D), got shape {tuple(g.shape)}")
    if sum(head_dims) != int(g.shape[1]):
        raise ValueError(f"sum(head_dims)={sum(head_dims)} != global_acoustic dim {int(g.shape[1])}")
    if allow_mask is not None:
        am = torch.as_tensor(allow_mask, dtype=torch.bool, device=g.device)
        if am.shape != (int(g.shape[0]),):
            raise ValueError(f"allow_mask shape {tuple(am.shape)} != ({int(g.shape[0])},)")
        g_fit = g[am]
    else:
        g_fit = g
    if int(g_fit.shape[0]) == 0:
        return torch.zeros((int(g.shape[1]),), dtype=torch.float32, device=g.device)
    means: list[torch.Tensor] = []
    off = 0
    for d in head_dims:
        sub = F.normalize(g_fit[:, off : off + int(d)], dim=-1, eps=1e-6)
        means.append(sub.mean(dim=0))
        off += int(d)
    return torch.cat(means, dim=0)


def center_and_renorm_global_heads(
    global_acoustic: torch.Tensor,
    head_means: torch.Tensor,
    head_dims: tuple[int, ...] = (512, 512, 512),
) -> torch.Tensor:
    """Center each global acoustic head by its train-only mean and L2-renormalize (Audit2 P0-2)."""
    if sum(head_dims) != int(global_acoustic.shape[-1]):
        raise ValueError(
            f"sum(head_dims)={sum(head_dims)} != global_acoustic last dim {int(global_acoustic.shape[-1])}"
        )
    mu = head_means.to(device=global_acoustic.device, dtype=torch.float32)
    g_f = global_acoustic.float()
    parts: list[torch.Tensor] = []
    off = 0
    for d in head_dims:
        sl = slice(off, off + int(d))
        sub = F.normalize(g_f[..., sl], dim=-1, eps=1e-6)
        centered = sub - mu[sl]
        parts.append(F.normalize(centered, dim=-1, eps=1e-6))
        off += int(d)
    return torch.cat(parts, dim=-1).to(dtype=global_acoustic.dtype)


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
        self.acoustic_mrl_dim = int(cfg.acoustic_mrl_dim)
        self.clap2_l_dim = int(cfg.clap2_l_dim)
        self.cf_dim = int(cfg.cf_dim)
        self.cf_dropout_prob = float(cfg.cf_dropout_prob)
        self.n_aspects = int(cfg.n_aspects)
        self.d_aspect = int(cfg.d_aspect)
        self.register_buffer("global_head_means", None, persistent=False)
        self._global_head_dims: tuple[int, ...] = ()

        raw_sec_dim = (
            self.n_streams * self.compact_dim
            + self.n_stems_gate
            + self.trajectory_dim
            + 1  # section-indexed trajectory scalar (or 0 when k >= trajectory_dim)
            + self.dynamics_dim
            + self.global_acoustic_dim
            + self.acoustic_mrl_dim
            + self.clap2_l_dim
            + self.cf_dim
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

        # Opt-in Wave-0 M_a=6 multi-aspect subspace projections (mulan, clap2, clap2_l, mert, stems, cf).
        # Omitted completely when n_aspects == 0 for exact legacy state_dict parity.
        self._packed_global_2496 = False
        if self.n_aspects == 6:
            stems_in_dim = (
                self.n_streams * self.compact_dim
                + self.n_stems_gate
                + self.trajectory_dim
                + 1
                + self.dynamics_dim
                + self.acoustic_mrl_dim
            )
            if self.global_acoustic_dim == 2496:
                if self.clap2_l_dim != 0:
                    raise ValueError(
                        "Ambiguous Wave-0 global_acoustic_dim=2496 with non-zero clap2_l_dim="
                        f"{self.clap2_l_dim}; expected global_acoustic_dim=1536 when clap2_l_emb is separate."
                    )
                self._packed_global_2496 = True
                aspect_in_dims: list[int] = [
                    512,  # mulan  [0:512]
                    512,  # clap2  [512:1024]
                    960,  # clap2_l [1536:2496]
                    512,  # mert   [1024:1536]
                    stems_in_dim,
                    max(self.cf_dim, 1),
                ]
            else:
                if self.global_acoustic_dim >= 3 and self.global_acoustic_dim % 3 != 0:
                    raise ValueError(
                        f"Wave-0 global_acoustic_dim={self.global_acoustic_dim} must be 1536, 2496 (packed), or divisible by 3."
                    )
                glob_slice = self.global_acoustic_dim // 3 if self.global_acoustic_dim >= 3 else self.global_acoustic_dim
                aspect_in_dims = [
                    max(glob_slice, 1),  # mulan
                    max(glob_slice, 1),  # clap2
                    max(self.clap2_l_dim, 1),  # clap2_l
                    max(self.global_acoustic_dim - 2 * glob_slice if self.global_acoustic_dim >= 3 else glob_slice, 1),  # mert
                    stems_in_dim,  # stems + dynamics + trajectory + optional mrl
                    max(self.cf_dim, 1),  # cf
                ]
            self.aspect_projs = nn.ModuleList([
                nn.Sequential(
                    RMSNorm(d_in),
                    nn.Linear(d_in, self.d_aspect, bias=False),
                    nn.SiLU(),
                    nn.Linear(self.d_aspect, self.d_aspect, bias=False),
                )
                for d_in in aspect_in_dims
            ])
            self.aspect_in_dims = tuple(aspect_in_dims)
        else:
            self.aspect_projs = None
            self.aspect_in_dims = ()

    def _compute_aspect_tokens(
        self,
        *,
        flat_n: int,
        K: int,
        device: torch.device,
        dtype: torch.dtype,
        g_f: torch.Tensor | None,
        clap2_l_f: torch.Tensor | None,
        stems_parts: list[torch.Tensor],
        cf_f: torch.Tensor | None,
    ) -> torch.Tensor:
        """Build L2-normalized `(N, K, 6, d_aspect)` disentangled aspect tokens."""
        assert self.aspect_projs is not None

        def _pad_or_slice(t: torch.Tensor | None, target_d: int) -> torch.Tensor:
            if t is None:
                return torch.zeros((flat_n, K, target_d), device=device, dtype=dtype)
            if t.ndim == 2:
                t = t.unsqueeze(1).expand(flat_n, K, t.shape[-1])
            if t.shape[-1] == target_d:
                return t
            if t.shape[-1] > target_d:
                return t[..., :target_d]
            pad = torch.zeros((flat_n, K, target_d - t.shape[-1]), device=device, dtype=dtype)
            return torch.cat([t, pad], dim=-1)

        if self._packed_global_2496 and g_f is not None:
            # Explicit modality boundaries: [mulan(512), clap2(512), mert(512), clap2_l(960)].
            mulan_in = g_f[:, 0:512]
            clap2_in = g_f[:, 512:1024]
            mert_in = g_f[:, 1024:1536]
            clap2_l_in = g_f[:, 1536:2496]
        elif g_f is not None and self.global_acoustic_dim >= 3:
            gs = self.global_acoustic_dim // 3
            mulan_in = g_f[:, :gs]
            clap2_in = g_f[:, gs : 2 * gs]
            mert_in = g_f[:, 2 * gs :]
            clap2_l_in = clap2_l_f
        else:
            mulan_in = g_f
            clap2_in = g_f
            mert_in = g_f
            clap2_l_in = clap2_l_f

        stems_raw = torch.cat(stems_parts, dim=-1)
        raw_inputs = [
            _pad_or_slice(mulan_in, self.aspect_in_dims[0]),
            _pad_or_slice(clap2_in, self.aspect_in_dims[1]),
            _pad_or_slice(clap2_l_in, self.aspect_in_dims[2]),
            _pad_or_slice(mert_in, self.aspect_in_dims[3]),
            stems_raw,
            _pad_or_slice(cf_f, self.aspect_in_dims[5]),
        ]
        vecs: list[torch.Tensor] = []
        for proj, inp in zip(self.aspect_projs, raw_inputs, strict=True):
            h = proj(inp).float()
            # Keep exact zero tensor for absent/dropped modalities so unit-norm doesn't amplify epsilon noise.
            norm = h.norm(dim=-1, keepdim=True)
            v = torch.where(norm > 1e-6, h / norm.clamp_min(1e-6), torch.zeros_like(h))
            vecs.append(v.to(dtype=dtype))
        return torch.stack(vecs, dim=2)  # (N, K, 6, d_aspect)

    def _prepare_inputs(
        self,
        audio: TrackAudioFeatures,
        cf_keep_mask: torch.Tensor | None = None,
    ) -> tuple[tuple[int, ...], int, int, list[torch.Tensor], list[torch.Tensor], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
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

        lead = tuple(sc.shape[:-3])
        K = self.temporal_k
        flat_n = math.prod(lead) if lead else 1

        sc_f = sc.reshape(flat_n, self.n_streams, K, self.compact_dim)
        sa_f = sa.reshape(flat_n, K, self.n_stems_gate).clamp(0.0, 1.0)
        dyn_f = dyn.reshape(flat_n, self.dynamics_dim)
        traj_f = traj.reshape(flat_n, self.trajectory_dim)

        # Soft stem gating on non-mix streams [drums, bass, other, vocals] so silent stems don't pollute timbre.
        mix_stream = sc_f[:, 0:1, :, :]  # (N, 1, K, C)
        stem_gates = (0.25 + 0.75 * sa_f.transpose(1, 2)).unsqueeze(-1)  # (N, 4, K, 1)
        gated_stems = sc_f[:, 1:, :, :] * stem_gates  # (N, 4, K, C)
        fused_streams = torch.cat([mix_stream, gated_stems], dim=1)  # (N, 5, K, C)
        sec_streams = fused_streams.permute(0, 2, 1, 3).reshape(flat_n, K, self.n_streams * self.compact_dim)

        dyn_exp = dyn_f.unsqueeze(1).expand(flat_n, K, self.dynamics_dim)
        traj_exp = traj_f.unsqueeze(1).expand(flat_n, K, self.trajectory_dim)
        if self.trajectory_dim == K:
            traj_scalar = traj_f.unsqueeze(-1)  # (N, K, 1)
        else:
            traj_scalar = traj_f.mean(dim=-1, keepdim=True).unsqueeze(1).expand(flat_n, K, 1)

        # Balance raw scalar dims (stem_active, trajectory, dynamics_16) to match unit-norm
        # embedding coordinate RMS (~1/sqrt(512)) so 26 scalars never consume ~40% of sec_in_norm energy.
        scalar_scale = 1.0 / math.sqrt(512.0)
        sa_bal = sa_f * scalar_scale
        traj_bal = traj_exp * scalar_scale
        traj_s_bal = traj_scalar * scalar_scale
        dyn_bal = dyn_exp * scalar_scale

        stems_parts = [sec_streams, sa_bal, traj_bal, traj_s_bal, dyn_bal]
        parts = list(stems_parts)

        g_f: torch.Tensor | None = None
        if self.global_acoustic_dim > 0:
            if audio.global_acoustic is None:
                g_f = torch.zeros(
                    (flat_n, self.global_acoustic_dim),
                    device=sc.device,
                    dtype=sc.dtype,
                )
            else:
                g_f = audio.global_acoustic.reshape(flat_n, self.global_acoustic_dim)
                if self.global_head_means is not None and self._global_head_dims:
                    g_f = center_and_renorm_global_heads(g_f, self.global_head_means, self._global_head_dims)
            parts.append(g_f.unsqueeze(1).expand(flat_n, K, self.global_acoustic_dim))

        if self.acoustic_mrl_dim > 0:
            if audio.acoustic_mrl_emb is None:
                m_f = torch.zeros(
                    (flat_n, self.acoustic_mrl_dim),
                    device=sc.device,
                    dtype=sc.dtype,
                )
            else:
                m_f = audio.acoustic_mrl_emb.reshape(flat_n, self.acoustic_mrl_dim)
            m_exp = m_f.unsqueeze(1).expand(flat_n, K, self.acoustic_mrl_dim)
            parts.append(m_exp)
            stems_parts.append(m_exp)

        clap2_l_f: torch.Tensor | None = None
        if self.clap2_l_dim > 0:
            if audio.clap2_l_emb is None:
                clap2_l_f = torch.zeros(
                    (flat_n, self.clap2_l_dim),
                    device=sc.device,
                    dtype=sc.dtype,
                )
            else:
                clap2_l_f = audio.clap2_l_emb.reshape(flat_n, self.clap2_l_dim)
            parts.append(clap2_l_f.unsqueeze(1).expand(flat_n, K, self.clap2_l_dim))

        cf_f: torch.Tensor | None = None
        if self.cf_dim > 0:
            if audio.cf_emb is None:
                cf_f = torch.zeros(
                    (flat_n, self.cf_dim),
                    device=sc.device,
                    dtype=sc.dtype,
                )
            else:
                cf_f = audio.cf_emb.reshape(flat_n, self.cf_dim)
                if cf_keep_mask is not None:
                    km = cf_keep_mask.to(device=sc.device, dtype=cf_f.dtype)
                    if km.ndim == 1 and len(lead) >= 1 and int(km.shape[0]) == int(lead[0]):
                        km_exp = km.reshape(lead[0], *([1] * (len(lead) - 1))).expand(*lead)
                    elif tuple(km.shape) == tuple(lead):
                        km_exp = km
                    else:
                        raise ValueError(
                            f"cf_keep_mask shape {tuple(km.shape)} incompatible with lead shape {tuple(lead)}"
                        )
                    cf_f = cf_f * km_exp.reshape(flat_n, 1)
                elif self.training and self.cf_dropout_prob > 0.0:
                    if len(lead) >= 2:
                        keep_u = (
                            torch.rand((lead[0],), device=sc.device, dtype=torch.float32)
                            >= self.cf_dropout_prob
                        ).to(dtype=cf_f.dtype)
                        keep = (
                            keep_u.reshape(lead[0], *([1] * (len(lead) - 1)))
                            .expand(*lead)
                            .reshape(flat_n, 1)
                        )
                    else:
                        keep = (
                            torch.rand((flat_n, 1), device=sc.device, dtype=torch.float32)
                            >= self.cf_dropout_prob
                        ).to(dtype=cf_f.dtype)
                    cf_f = cf_f * keep
            parts.append(cf_f.unsqueeze(1).expand(flat_n, K, self.cf_dim))

        return lead, K, flat_n, parts, stems_parts, g_f, clap2_l_f, cf_f

    def encode_aspects(
        self,
        audio: TrackAudioFeatures,
        *,
        cf_keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Encode candidate/history audio into `(*lead, K, 6, d_aspect)` when `n_aspects==6`, else `None`."""
        if self.aspect_projs is None:
            return None
        sc = audio.stream_compact
        lead, K, flat_n, _, stems_parts, g_f, clap2_l_f, cf_f = self._prepare_inputs(
            audio, cf_keep_mask=cf_keep_mask
        )
        aspect_tok = self._compute_aspect_tokens(
            flat_n=flat_n,
            K=K,
            device=sc.device,
            dtype=sc.dtype,
            g_f=g_f,
            clap2_l_f=clap2_l_f,
            stems_parts=stems_parts,
            cf_f=cf_f,
        )
        return aspect_tok.reshape(*lead, K, self.n_aspects, self.d_aspect)

    def forward(
        self,
        audio: TrackAudioFeatures,
        section_valid_mask: torch.Tensor | None = None,
        cf_keep_mask: torch.Tensor | None = None,
        *,
        return_aspects: bool = False,
    ) -> Any:
        """Encode raw `TrackAudioFeatures` with arbitrary leading dims `(*lead)`.

        Returns `(section_tokens, section_hidden, track_token)` by default for 100% backward
        compatibility. When `return_aspects=True`, returns a 4-tuple appending
        `aspect_tokens: (*lead, K, n_aspects, d_aspect)` (or `None` when `n_aspects==0`).
        """
        sc = audio.stream_compact
        traj = audio.trajectory
        dyn = audio.dynamics_16
        lead, K, flat_n, parts, stems_parts, g_f, clap2_l_f, cf_f = self._prepare_inputs(
            audio, cf_keep_mask=cf_keep_mask
        )

        valid_f: torch.Tensor | None = None
        if section_valid_mask is not None:
            if tuple(section_valid_mask.shape) != (*lead, K):
                raise ValueError(
                    f"section_valid_mask shape must be {(*lead, K)}, got {tuple(section_valid_mask.shape)}"
                )
            valid_f = section_valid_mask.to(device=sc.device, dtype=torch.bool).reshape(flat_n, K)
            has_any = valid_f.any(dim=-1)
            k0_force = torch.zeros_like(valid_f)
            k0_force[:, 0] = ~has_any
            valid_f = valid_f | k0_force

        dyn_f = dyn.reshape(flat_n, self.dynamics_dim)
        traj_f = traj.reshape(flat_n, self.trajectory_dim)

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

        out_tuple = (
            sec_tok.reshape(*lead, K, self.cfg.d_section),
            sec_h.reshape(*lead, K, self.cfg.d_model),
            track_tok.reshape(*lead, self.cfg.d_model),
        )
        if not return_aspects:
            return out_tuple
        if self.aspect_projs is None:
            return (*out_tuple, None)
        aspect_tok = self._compute_aspect_tokens(
            flat_n=flat_n,
            K=K,
            device=sc.device,
            dtype=sc.dtype,
            g_f=g_f,
            clap2_l_f=clap2_l_f,
            stems_parts=stems_parts,
            cf_f=cf_f,
        )
        return (*out_tuple, aspect_tok.reshape(*lead, K, self.n_aspects, self.d_aspect))


class ImplicitEngagementTokenizer(nn.Module):
    """Encodes continuous implicit user engagement (no explicit like/dislike clicks) via FiLM + residual."""

    _RECENCY_SCALES: tuple[float, ...] = (60.0, 3600.0, 86400.0, 604800.0, 2592000.0)
    _DELTA_SCALES: tuple[float, ...] = (10.0, 60.0, 600.0, 3600.0, 86400.0)
    ENGAGEMENT_FEAT_DIM: int = 18

    def __init__(self, cfg: TasteXfmrConfig):
        super().__init__()
        self.skip_threshold = float(cfg.skip_threshold)
        self.d_model = int(cfg.d_model)
        self.use_step_coherence = bool(cfg.use_step_coherence)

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

        # Optional Phase 2 causal 4-dim step-coherence conditioning path (omitted when disabled for exact legacy parity)
        if self.use_step_coherence:
            self.step_coherence_norm = RMSNorm(4)
            self.step_coherence_mlp = nn.Sequential(
                nn.Linear(4, 32),
                nn.SiLU(),
                nn.Linear(32, cfg.d_model),
            )
            nn.init.zeros_(self.step_coherence_mlp[-1].bias)
            nn.init.normal_(self.step_coherence_mlp[-1].weight, mean=0.0, std=0.02)
        else:
            self.step_coherence_norm = None
            self.step_coherence_mlp = None

        # Opt-in Wave-0 causal session/recency/prev-skip residual embedding (omitted when False)
        self.use_v2_session_recency_emb = bool(cfg.use_v2_session_recency_emb)
        if self.use_v2_session_recency_emb:
            self.v2_sess_rec_norm = RMSNorm(4)
            self.v2_sess_rec_mlp = nn.Sequential(
                nn.Linear(4, 32),
                nn.SiLU(),
                nn.Linear(32, cfg.d_model),
            )
            nn.init.zeros_(self.v2_sess_rec_mlp[-1].bias)
            nn.init.normal_(self.v2_sess_rec_mlp[-1].weight, mean=0.0, std=0.02)
        else:
            self.v2_sess_rec_norm = None
            self.v2_sess_rec_mlp = None

    def build_features(self, eng: ImplicitEngagement) -> torch.Tensor:
        """Transform raw continuous behavioral signals into normalized 18-D feature tensor `(B, T, 18)`."""
        comp = _sanitize_completion_ratio(eng.completion_ratio)
        comp_sq = comp * comp
        soft_skip = ((self.skip_threshold - comp) / self.skip_threshold).clamp(0.0, 1.0)
        is_skip = (comp < self.skip_threshold).float()
        is_full = (comp >= 0.80).float()

        plays = _sanitize_nonneg_scalar(eng.play_count)
        log_plays = torch.log1p(plays)
        play_norm = log_plays / 4.0
        play_sat = log_plays / (1.0 + log_plays)

        rec = _sanitize_nonneg_scalar(eng.recency_sec)
        rec_feats = [torch.log1p(rec / s) / 10.0 for s in self._RECENCY_SCALES]

        dt = _sanitize_nonneg_scalar(eng.delta_prev_sec)
        dt_feats = [torch.log1p(dt / s) / 10.0 for s in self._DELTA_SCALES]

        sess = _sanitize_unit_flag(eng.session_boundary)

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
        *,
        z_step: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse implicit engagement (and optional causal 4-dim `z_step(t)`) into history track tokens `(B, T, D)`."""
        feats = self.build_features(eng).to(dtype=track_tokens.dtype)
        shift, scale_raw = self.mlp(self.in_norm(feats)).chunk(2, dim=-1)
        scale = 1.0 + 0.5 * torch.tanh(scale_raw)
        sess_gate = _sanitize_unit_flag(eng.session_boundary, device=track_tokens.device).to(
            dtype=track_tokens.dtype
        ).unsqueeze(-1)
        sess_add = sess_gate * self.session_boundary_emb.to(dtype=track_tokens.dtype).view(1, 1, -1)
        out = track_tokens * scale + shift + sess_add
        if self.step_coherence_mlp is not None and self.step_coherence_norm is not None and z_step is not None:
            z_in = torch.nan_to_num(z_step.float(), nan=0.0, posinf=0.0, neginf=0.0).to(dtype=track_tokens.dtype)
            out = out + self.step_coherence_mlp(self.step_coherence_norm(z_in))
        if self.v2_sess_rec_mlp is not None and self.v2_sess_rec_norm is not None:
            dev = track_tokens.device
            same_sess = 1.0 - _sanitize_unit_flag(eng.session_boundary, device=dev)
            log_dt = torch.log1p(_sanitize_nonneg_scalar(eng.delta_prev_sec, device=dev)) / 15.0
            if eng.rel_age_days is not None:
                rel_age = torch.log1p(_sanitize_nonneg_scalar(eng.rel_age_days, device=dev)) / 10.0
            else:
                rel_age = torch.zeros_like(log_dt)
            if eng.prev_is_skip_proxy is not None:
                prev_skip = _sanitize_unit_flag(eng.prev_is_skip_proxy, device=dev)
            else:
                prev_skip = torch.zeros_like(log_dt)
            v2_feats = torch.stack([rel_age, prev_skip, log_dt, same_sess], dim=-1).to(dtype=track_tokens.dtype)
            out = out + self.v2_sess_rec_mlp(self.v2_sess_rec_norm(v2_feats))
        return out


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


class MultiAspectColBERTScoringHead(nn.Module):
    """Aspect-routed ColBERT MaxSim head for Wave-0 un-bottlenecked `M_a=6` subspaces.

    Maintains `M_a` separate unit-norm embedding subspaces (`mulan`, `clap2`, `clap2_l`, `mert`,
    `stems`, `cf`) with:
      1. Per-user dynamic aspect gating `g_u in Delta^{M_a}` (automatically masks out `cf` when
         `cf_active_mask` is False or `cfg.cf_dim == 0`).
      2. Optional max-routed prototype aggregation (`use_max_prototype_routing=True`) across
         `M_pos` taste prototypes (e.g. `24`) so eclectic `Q4` listeners hold disjoint genre
         islands without softmax averaging interference.
    """

    def __init__(self, cfg: TasteXfmrConfig):
        super().__init__()
        self.cfg = cfg
        self.n_aspects = int(cfg.n_aspects)
        self.d_aspect = int(cfg.d_aspect)
        self.register_buffer("global_head_means", None, persistent=False)
        self._global_head_dims: tuple[int, ...] = ()
        self.cf_aspect_idx = 5  # ("mulan", "clap2", "clap2_l", "mert", "stems", "cf")
        self.maxsim_temp = float(cfg.maxsim_temp)
        self.use_max_prototype_routing = bool(cfg.use_max_prototype_routing)

        self.aspect_query_proj = nn.Linear(cfg.d_model, self.n_aspects * self.d_aspect, bias=False)
        self.proto_weight_head = nn.Linear(cfg.d_model, 1)
        self.aspect_gate_head = nn.Sequential(
            RMSNorm(cfg.d_model),
            nn.Linear(cfg.d_model, self.n_aspects),
        )
        self.log_logit_scale = nn.Parameter(
            torch.tensor(math.log(float(cfg.init_logit_scale)), dtype=torch.float32)
        )
        # Learnable blend favoring the multi-aspect head while keeping legacy MaxSim head alive.
        self.aspect_blend_logit = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def project_user_aspects(
        self,
        pos_query_states: torch.Tensor,
        *,
        cf_active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project `(B, M_pos, D)` -> aspect queries `(B, M_pos, M_a, d_a)`, proto weights `(B, M_pos)`, aspect gates `(B, M_a)`."""
        B, M_pos, _ = pos_query_states.shape
        q_raw = self.aspect_query_proj(pos_query_states).reshape(
            B, M_pos, self.n_aspects, self.d_aspect
        )
        q_asp = F.normalize(q_raw.float(), dim=-1, eps=1e-6).to(dtype=pos_query_states.dtype)
        proto_w = torch.softmax(
            self.proto_weight_head(pos_query_states).squeeze(-1).float(), dim=-1
        ).to(dtype=pos_query_states.dtype)

        u_summary = pos_query_states.mean(dim=1)  # (B, D)
        gate_logits = self.aspect_gate_head(u_summary).float()  # (B, M_a)
        if int(self.cfg.cf_dim) == 0:
            gate_logits = gate_logits.clone()
            gate_logits[:, self.cf_aspect_idx] = -1e9
        elif cf_active_mask is not None:
            cf_on = cf_active_mask.to(device=gate_logits.device, dtype=torch.bool)
            if cf_on.ndim != 1 or int(cf_on.shape[0]) != B:
                raise ValueError(f"cf_active_mask must have shape ({B},), got {tuple(cf_on.shape)}")
            cf_mask = torch.zeros_like(gate_logits, dtype=torch.bool)
            cf_mask[:, self.cf_aspect_idx] = ~cf_on
            gate_logits = gate_logits.masked_fill(cf_mask, -1e9)
        aspect_gates = torch.softmax(gate_logits, dim=-1).to(dtype=pos_query_states.dtype)
        return q_asp, proto_w, aspect_gates

    def score_aspects(
        self,
        user_aspect_queries: torch.Tensor,
        proto_weights: torch.Tensor,
        aspect_gates: torch.Tensor,
        cand_aspects: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute aspect-routed ColBERT MaxSim scores `(B, C)` and per-aspect scores `(B, C, M_a)`."""
        q = user_aspect_queries.float()
        s = cand_aspects.float()
        if s.ndim == 4:
            # Shared candidates (C, K, M_a, d_a)
            sim = torch.einsum("bmad,ckad->bcmak", q, s)
        elif s.ndim == 5:
            # Per-user candidates (B, C, K, M_a, d_a)
            sim = torch.einsum("bmad,bckad->bcmak", q, s)
        else:
            raise ValueError(
                f"cand_aspects must be 4D or 5D, got shape {tuple(cand_aspects.shape)}"
            )

        if self.maxsim_temp > 0.0:
            k_f = float(s.shape[-3])
            sec_max = self.maxsim_temp * (
                torch.logsumexp(sim / self.maxsim_temp, dim=-1) - math.log(k_f)
            )
        else:
            sec_max = sim.max(dim=-1).values  # (B, C, M_pos, M_a)

        w_m = proto_weights.float()[:, None, :, None]  # (B, 1, M_pos, 1)
        weighted_m = (sec_max * w_m).sum(dim=2)  # (B, C, M_a)
        if self.use_max_prototype_routing:
            hard_max_m = sec_max.max(dim=2).values  # (B, C, M_a)
            # Dominant hard-max prototype routing with gentle weighted gradient path (prevents dead prototypes)
            per_aspect = 0.75 * hard_max_m + 0.25 * weighted_m
        else:
            per_aspect = weighted_m

        # Re-normalize aspect gates over active (non-zero) candidate aspects (no div-by-zero).
        if s.ndim == 4:
            # (C, K, M_a, d_a) -> (1, C, M_a)
            cand_active = (torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).abs().amax(dim=(1, 3)) > 1e-6).unsqueeze(0)
        else:
            # (B, C, K, M_a, d_a) -> (B, C, M_a)
            cand_active = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).abs().amax(dim=(2, 4)) > 1e-6
        g = aspect_gates.float().unsqueeze(1)  # (B, 1, M_a)
        g_masked = g * cand_active.to(dtype=g.dtype)
        g_denom = g_masked.sum(dim=-1, keepdim=True)
        g_norm = torch.where(
            g_denom > 1e-12,
            g_masked / g_denom.clamp_min(1e-12),
            torch.zeros_like(g_masked),
        )
        raw_score = (per_aspect * g_norm).sum(dim=-1)  # (B, C)
        logit_scale = self.log_logit_scale.exp().clamp(1.0, 50.0)
        aspect_scores = (raw_score * logit_scale).to(dtype=user_aspect_queries.dtype)
        return aspect_scores, per_aspect.to(dtype=user_aspect_queries.dtype)


def _mask_last_valid_position(flags: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Zero out the last `True` index per row in `flags` `(B, T)` (safe for right/left/unpadded rows)."""
    if valid_mask.ndim != 2:
        raise ValueError(f"valid_mask must be 2D (B, T), got shape {tuple(valid_mask.shape)}")
    T = int(valid_mask.shape[1])
    if T == 0:
        return flags
    vm = valid_mask.to(device=flags.device, dtype=torch.bool)
    pos = torch.arange(T, device=flags.device).unsqueeze(0)
    last_idx = torch.where(vm, pos, torch.full_like(pos, -1)).amax(dim=-1)  # (B,)
    is_last = (pos == last_idx.unsqueeze(-1)) & vm
    return flags.masked_fill(is_last, 0)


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
        skip_mask_override: torch.Tensor | None = None,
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
          skip_mask_override: optional `(B, T)` boolean/0-1 mask of observed implicit skips
            (e.g. `is_skip_proxy` from `shards_4096_v2`), unioned with `comp < skip_threshold`.

        Returns:
          `neg_queries (B, M_neg, d_section)`, `neg_weights (B, M_neg)`, `has_skips (B,) bool`.
        """
        B, T, K, D = hist_sec_hidden.shape
        comp_safe = _sanitize_completion_ratio(completion_ratio, device=hist_ctx.device)
        hm_bool = hist_mask.to(device=hist_ctx.device, dtype=torch.bool)
        skip_event_mask = hm_bool & (comp_safe < self.skip_threshold)  # (B, T)
        ov_f: torch.Tensor | None = None
        if skip_mask_override is not None:
            # Never allow unshifted `is_skip_proxy[L_b - 1]` (derived from ts[L_b] - ts[L_b - 1])
            # to leak target-timestamp info into skip prototypes or `has_skips`.
            ov_f = _mask_last_valid_position(
                _sanitize_unit_flag(skip_mask_override, device=hist_ctx.device), hm_bool
            )
            ov = ov_f >= 0.5
            skip_event_mask = skip_event_mask | (hm_bool & ov)
        has_skips = skip_event_mask.any(dim=-1)  # (B,)

        skip_severity = (
            (self.skip_threshold - comp_safe) / self.skip_threshold
        ).clamp(0.0, 1.0)
        if ov_f is not None:
            # Ensure explicit rapid-advance skips carry non-zero severity even if completion_ratio wasn't lowered.
            skip_severity = torch.where(ov_f >= 0.5, torch.clamp(skip_severity, min=0.5), skip_severity)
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


class CrucibleSessionScoringHead(nn.Module):
    """Phase 2 Crucible (R1+R2+R3) single-softmax session-geometry scoring head.

    Integrates verified 0-CU crucible winners cleanly on top of `MaxSimScoringHead`:
      1. Auxiliary residual session-gating head (`w_r(z_step) * r - w_q(z_step) * r^2`) using
         4-dim causal step-coherence telemetry `z_step`.
      2. Smooth Monotone Soft-OR Tail Guard (`0.95 * tanh(softplus(raw_w_or) * r / 0.95)` scaled
         against positive `softplus(raw_w_p)`), guaranteeing `d logit / d p_long >= 0.05` across
         `r in [-100, +100]` in both `fp32` and `bf16`.
      3. Additive single-softmax causal `K=4` dormant-masked taste islands (`AddK4_masked`, ZERO
         2-component mixture, ZERO MVT patch clock).
      4. Optional `O(D)` negative-only train-catalog mean centering (`-softplus(raw_w_hub) <= 0`,
         exact `0.0` when `catalog_mean` buffer is zero-initialized / unset).
    """

    def __init__(self, cfg: TasteXfmrConfig):
        super().__init__()
        self.use_step_coherence = bool(cfg.use_step_coherence)
        self.use_monotone_tail_guard = bool(cfg.use_monotone_tail_guard)
        self.use_causal_taste_islands = bool(cfg.use_causal_taste_islands)
        self.island_dormant_mask = bool(cfg.island_dormant_mask)
        self.use_catalog_mean_center = bool(cfg.use_catalog_mean_center)

        if self.use_monotone_tail_guard:
            # Init softplus(raw_w_p) = 0.95 so 0.05 + w_p = 1.0 (exact identity scale at r=0)
            self.raw_w_p = nn.Parameter(torch.tensor(_inv_softplus(0.95), dtype=torch.float32))
            self.raw_w_or = nn.Parameter(torch.tensor(_inv_softplus(0.05), dtype=torch.float32))

        if self.use_step_coherence:
            self.b_r = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.v_r = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.b_q = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.v_q = nn.Parameter(torch.zeros(4, dtype=torch.float32))

        if self.use_causal_taste_islands:
            self.w_isl = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.raw_beta_m = nn.Parameter(torch.tensor(_inv_softplus(4.9), dtype=torch.float32))
            if self.island_dormant_mask:
                self.raw_beta_mask = nn.Parameter(torch.tensor(_inv_softplus(4.9), dtype=torch.float32))

        if self.use_catalog_mean_center:
            self.raw_w_hub = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))

    @property
    def hub_weight(self) -> torch.Tensor:
        """Strictly non-positive anti-hubness weight `-softplus(raw_w_hub) <= 0.0`."""
        if not self.use_catalog_mean_center:
            return torch.tensor(0.0, dtype=torch.float32)
        return -F.softplus(self.raw_w_hub.float())

    def combine_long_and_session(
        self,
        p_long: torch.Tensor,
        r_sess: torch.Tensor,
        z_step: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Combine long-term taste `p_long (B, C)` with session similarity `r_sess (B, C)`.

        Returns `(fused_scores, monotone_p_slope)` in `p_long.dtype`.
        When `use_monotone_tail_guard=True`, `monotone_p_slope >= 0.05 > 0` everywhere for all
        `r_sess in [-100, +100]` in both `fp32` and `bf16`.
        """
        out_dtype = p_long.dtype
        p = p_long.float()
        r = torch.nan_to_num(r_sess.float(), nan=0.0, posinf=100.0, neginf=-100.0)

        if self.use_monotone_tail_guard:
            w_p = F.softplus(self.raw_w_p.float())
            w_or = F.softplus(self.raw_w_or.float())
            alpha_or = 0.95 * torch.tanh(w_or * r / 0.95)
            slope_p = 0.05 + w_p * (1.0 - alpha_or)
            fused = p * slope_p
        else:
            slope_p = torch.ones_like(p)
            fused = p

        if self.use_step_coherence:
            if z_step is not None:
                z = torch.nan_to_num(z_step.float(), nan=0.0, posinf=0.0, neginf=0.0)
                g_r = self.b_r.float() + (z @ self.v_r.float()).unsqueeze(-1)
                g_q = self.b_q.float() + (z @ self.v_q.float()).unsqueeze(-1)
            else:
                g_r = self.b_r.float()
                g_q = self.b_q.float()
            fused = fused + g_r * r - g_q * (r * r)

        return fused.to(dtype=out_dtype), slope_p.to(dtype=out_dtype)

    def compute_dormant_island_score(
        self,
        cand_vecs: torch.Tensor,
        mu_sess: torch.Tensor,
        island_prototypes: torch.Tensor,
        island_weights: torch.Tensor,
        island_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute additive single-softmax dormant-masked `K=4` taste-island score `(B, C)`."""
        c32 = cand_vecs.float()
        isl_c = island_prototypes.float()
        if c32.ndim == 2:
            isl_sim = torch.einsum("cd,bkd->bck", c32, isl_c)
        elif c32.ndim == 3:
            isl_sim = torch.einsum("bcd,bkd->bck", c32, isl_c)
        else:
            raise ValueError(f"cand_vecs must be 2D or 3D, got shape {tuple(cand_vecs.shape)}")

        valid = island_valid.to(device=isl_sim.device, dtype=torch.bool)
        has_islands = valid.any(dim=-1)  # (B,)

        if self.island_dormant_mask:
            sess_isl_sim = (mu_sess.float().unsqueeze(1) * isl_c).sum(dim=-1)  # (B, K)
            beta_mask = F.softplus(self.raw_beta_mask.float()) + 0.1
            sess_logits = (beta_mask * sess_isl_sim).masked_fill(~valid, -1e9)
            safe_sess_logits = torch.where(has_islands.unsqueeze(-1), sess_logits, torch.zeros_like(sess_logits))
            active_prob = (
                torch.where(
                    has_islands.unsqueeze(-1),
                    torch.softmax(safe_sess_logits, dim=-1),
                    torch.zeros_like(sess_logits),
                )
                * valid.float()
            )
            dormant_mask = (1.0 - active_prob).clamp(min=0.0)
        else:
            dormant_mask = valid.float()

        w_k = island_weights.float().clamp(min=0.0) * dormant_mask * valid.float()
        w_sum = w_k.sum(dim=-1, keepdim=True)
        has_dormant = (w_sum.squeeze(-1) > 1e-6) & has_islands
        w_norm = w_k / w_sum.clamp(min=1e-6)

        beta_m = F.softplus(self.raw_beta_m.float()) + 0.1
        log_w = torch.log(w_norm.clamp(min=0.0) + 1e-4)
        term = (log_w.unsqueeze(1) + beta_m * isl_sim).masked_fill(~valid.unsqueeze(1), -1e9)
        safe_term = torch.where(has_dormant[:, None, None], term, torch.zeros_like(term))
        p_isl = torch.where(
            has_dormant.unsqueeze(-1),
            torch.logsumexp(safe_term, dim=-1) / beta_m,
            torch.zeros_like(isl_sim[:, :, 0]),
        )
        island_score = self.w_isl.float() * p_isl
        return island_score, p_isl, dormant_mask

    def compute_catalog_mean_penalty(
        self,
        cand_vecs: torch.Tensor,
        catalog_mean: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Compute `O(D)` negative-only train-catalog mean anti-hubness penalty `(B, C)` (`<= 0` for hubs)."""
        c32 = cand_vecs.float()
        cat_m = torch.nan_to_num(catalog_mean.float(), nan=0.0, posinf=0.0, neginf=0.0)
        hub_sim = torch.matmul(c32, cat_m)  # (C,) or (B, C)
        if hub_sim.ndim == 1:
            hub_sim = hub_sim.unsqueeze(0).expand(batch_size, -1)
        return self.hub_weight * hub_sim

    def forward(
        self,
        pos_scores: torch.Tensor,
        cand_sections: torch.Tensor,
        *,
        mu_sess: torch.Tensor,
        z_step_final: torch.Tensor | None = None,
        island_prototypes: torch.Tensor | None = None,
        island_weights: torch.Tensor | None = None,
        island_valid: torch.Tensor | None = None,
        catalog_mean: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute single-softmax fused positive + session + dormant-island + anti-hubness score."""
        out_dtype = pos_scores.dtype
        B, C = pos_scores.shape
        cand_vecs = pool_track_section_vectors(cand_sections, section_valid_mask=None)  # (C, D) or (B, C, D) fp32

        if cand_vecs.ndim == 2:
            r_sess = torch.matmul(mu_sess.float(), cand_vecs.t())  # (B, C)
        elif cand_vecs.ndim == 3:
            r_sess = (cand_vecs * mu_sess.float().unsqueeze(1)).sum(dim=-1)  # (B, C)
        else:
            raise ValueError(f"cand_sections must be 3D or 4D, got shape {tuple(cand_sections.shape)}")

        fused_scores, slope_p = self.combine_long_and_session(pos_scores, r_sess, z_step_final)
        total_f32 = fused_scores.float()

        if (
            self.use_causal_taste_islands
            and island_prototypes is not None
            and island_weights is not None
            and island_valid is not None
        ):
            island_score, p_isl, dormant_mask = self.compute_dormant_island_score(
                cand_vecs,
                mu_sess,
                island_prototypes,
                island_weights,
                island_valid,
            )
            total_f32 = total_f32 + island_score
        else:
            island_score = torch.zeros((B, C), device=pos_scores.device, dtype=torch.float32)
            p_isl = island_score
            dormant_mask = torch.zeros((B, 0), device=pos_scores.device, dtype=torch.float32)

        if self.use_catalog_mean_center and catalog_mean is not None:
            hub_penalty = self.compute_catalog_mean_penalty(cand_vecs, catalog_mean, B)
            total_f32 = total_f32 + hub_penalty
        else:
            hub_penalty = torch.zeros((B, C), device=pos_scores.device, dtype=torch.float32)

        return {
            "fused_scores": total_f32.to(dtype=out_dtype),
            "session_fused_scores": fused_scores,
            "session_sim": r_sess.to(dtype=out_dtype),
            "monotone_p_slope": slope_p,
            "island_scores": island_score.to(dtype=out_dtype),
            "island_affinity": p_isl.to(dtype=out_dtype),
            "island_dormant_mask": dormant_mask.to(dtype=out_dtype),
            "hub_penalty": hub_penalty.to(dtype=out_dtype),
        }


# ---------------------------------------------------------------------------
# Main User-Taste Transformer Model
# ---------------------------------------------------------------------------


def _is_legacy_state_dict(state_dict: dict[str, torch.Tensor]) -> bool:
    """Return True if `state_dict` appears to come from a legacy (`n_aspects == 0`) TasteXfmr."""
    return not any(k.startswith("audio_tokenizer.aspect_projs.") for k in state_dict.keys())


def compute_split_clap2_l_perm(
    src_cfg: TasteXfmrConfig,
    dst_cfg: TasteXfmrConfig,
) -> tuple[int, int, int] | None:
    """Return `(off_mid, clap2_l_dim, acoustic_mrl_dim)` when upgrading legacy packed `global_acoustic`
    (which contains `[mulan+clap2+mert, clap2_l]`) to Wave-0 split `clap2_l` layout, else `None`."""
    c2l_d = int(dst_cfg.clap2_l_dim)
    mrl_d = int(dst_cfg.acoustic_mrl_dim)
    if (
        int(src_cfg.clap2_l_dim) != 0
        or c2l_d <= 0
        or mrl_d <= 0
        or int(src_cfg.acoustic_mrl_dim) != mrl_d
    ):
        return None
    base_glob = int(dst_cfg.global_acoustic_dim)
    if int(src_cfg.global_acoustic_dim) != base_glob + c2l_d:
        return None
    for attr in ("n_streams", "compact_dim", "n_stems_gate", "trajectory_dim", "dynamics_dim"):
        if int(getattr(src_cfg, attr)) != int(getattr(dst_cfg, attr)):
            raise ValueError(
                f"Fail-closed: incompatible {attr} during split-clap2_l upgrade: "
                f"src={getattr(src_cfg, attr)} vs dst={getattr(dst_cfg, attr)}"
            )
    prefix_d = (
        int(src_cfg.n_streams) * int(src_cfg.compact_dim)
        + int(src_cfg.n_stems_gate)
        + int(src_cfg.trajectory_dim)
        + 1
        + int(src_cfg.dynamics_dim)
    )
    return (prefix_d + base_glob, c2l_d, mrl_d)


def build_clap2_l_col_perm(
    split_clap2_l_perm: tuple[int, int, int],
    raw_sec_dim: int,
) -> torch.Tensor:
    """Build exact column permutation from legacy `[..., base_glob, clap2_l, mrl, cf]`
    to Wave-0 split `[..., base_glob, mrl, clap2_l, cf]` layout."""
    off_mid, c2l_d, mrl_d = (int(v) for v in split_clap2_l_perm)
    if off_mid < 0 or c2l_d <= 0 or mrl_d <= 0 or off_mid + c2l_d + mrl_d > int(raw_sec_dim):
        raise ValueError(
            f"Fail-closed: split_clap2_l_perm {split_clap2_l_perm} invalid for raw_sec_dim={raw_sec_dim}"
        )
    return torch.cat([
        torch.arange(0, off_mid, dtype=torch.long),
        torch.arange(off_mid + c2l_d, off_mid + c2l_d + mrl_d, dtype=torch.long),
        torch.arange(off_mid, off_mid + c2l_d, dtype=torch.long),
        torch.arange(off_mid + c2l_d + mrl_d, int(raw_sec_dim), dtype=torch.long),
    ])


def apply_clap2_l_col_perm(
    key: str,
    tensor: torch.Tensor,
    col_perm: torch.Tensor,
) -> torch.Tensor:
    """Apply `col_perm` to `audio_tokenizer` input norm/projection tensors."""
    if key in ("audio_tokenizer.sec_in_norm.weight", "audio_tokenizer.sec_in_norm.bias"):
        return tensor.index_select(0, col_perm.to(device=tensor.device))
    if key == "audio_tokenizer.sec_proj.0.weight":
        return tensor.index_select(1, col_perm.to(device=tensor.device))
    return tensor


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

        # Causal RoPE + DIFF V2 + QK-Norm user history encoder (with opt-in ParaTTT hybrid blocks)
        self._parattt_layer_set: frozenset[int] = (
            frozenset(int(i) for i in c.parattt_layer_indices if 0 <= int(i) < int(c.n_layers))
            if c.use_parattt_hybrid
            else frozenset()
        )
        self._has_parattt_hybrid: bool = bool(self._parattt_layer_set)
        if self._has_parattt_hybrid:
            from eigenrhythm.taste_xfmr.parattt import ParaTTTTasteBlock

            res_std = 0.02 / math.sqrt(max(1.0, 2.0 * float(c.n_layers)))
            blocks: list[nn.Module] = []
            for layer_idx in range(int(c.n_layers)):
                if layer_idx in self._parattt_layer_set:
                    pblk = ParaTTTTasteBlock(
                        c.d_model,
                        c.n_heads,
                        ffn_dim=c.ffn_dim,
                        dropout=c.dropout,
                        d_hidden=c.d_model // c.n_heads,
                        chunk_size=int(c.parattt_chunk_size),
                        n_iters=int(c.parattt_n_iters),
                        hidden_delta_rule=bool(c.parattt_use_hdr),
                        centered=bool(c.parattt_centered),
                        norm_scale_sqrt_d=False,
                    )
                    # Smooth small-scale residual init so warm-started representations stay stable
                    # while keeping immediate step-1 gradients flowing to every ParaTTT parameter.
                    nn.init.normal_(pblk.mixer.o_proj.weight, mean=0.0, std=res_std)
                    nn.init.normal_(pblk.w_down.weight, mean=0.0, std=res_std)
                    blocks.append(pblk)
                else:
                    blocks.append(
                        TasteTransformerBlock(
                            c.d_model,
                            c.n_heads,
                            c.ffn_dim,
                            dropout=c.dropout,
                            n_kv_heads=c.n_kv_heads,
                            use_qk_norm=c.use_qk_norm,
                        )
                    )
            self.history_blocks = nn.ModuleList(blocks)
        else:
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

        # Opt-in Final-Block Width Branching (arXiv:2612.04683; strictly causal per-position gate)
        self._has_final_block_branch: bool = bool(
            c.use_final_block_branch and int(c.final_branch_n) >= 2 and int(c.n_layers) >= 1
        )
        if self._has_final_block_branch:
            n_br = int(c.final_branch_n)
            offsets = torch.empty(n_br - 1, c.d_model)
            nn.init.normal_(offsets, mean=0.0, std=1e-2)
            self.final_branch_offsets = nn.Parameter(offsets)
            self.final_branch_gate = nn.Linear(c.d_model, n_br, bias=True)
            nn.init.zeros_(self.final_branch_gate.weight)
            with torch.no_grad():
                # P1-3: Init secondary branches at -1.5 (not -6.0) so softmax stays active (~18%)
                # and branch-2 gate gradients aren't attenuated by ~40,000x.
                self.final_branch_gate.bias.fill_(-1.5)
                self.final_branch_gate.bias[0] = 0.0
        else:
            self.register_parameter("final_branch_offsets", None)
            self.final_branch_gate = None

        # Multi-query positive user-taste cross-attention stack
        n_pos_q = c.effective_n_pos_queries
        self.pos_queries = nn.Parameter(
            torch.randn(n_pos_q, c.d_model) * (1.0 / math.sqrt(float(c.d_model)))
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
        self.aspect_head: MultiAspectColBERTScoringHead | None = (
            MultiAspectColBERTScoringHead(c) if int(c.n_aspects) > 0 else None
        )
        self.skip_veto_head = SkipVetoHead(c)

        # Phase 2 Crucible session-geometry scoring head + optional non-trainable catalog_mean buffer
        self._has_crucible_primitives = bool(
            c.use_step_coherence
            or c.use_monotone_tail_guard
            or c.use_causal_taste_islands
            or c.use_catalog_mean_center
        )
        if self._has_crucible_primitives and bool(c.use_crucible_head):
            self.crucible_head: CrucibleSessionScoringHead | None = CrucibleSessionScoringHead(c)
        else:
            self.crucible_head = None

        if c.use_catalog_mean_center:
            self.register_buffer("catalog_mean", torch.zeros(c.d_section, dtype=torch.float32))
        else:
            self.register_buffer("catalog_mean", None, persistent=False)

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

    def load_state_dict_warm_start(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        src_cfg: TasteXfmrConfig | dict[str, Any] | None = None,
        allow_pos_query_expand: bool = False,
    ) -> dict[str, list[str]]:
        """Warm-start matching weights via `strict=False`, preserving new ParaTTT/branch params.

        When `src_cfg` is provided, automatically permutes `audio_tokenizer` input columns if
        upgrading a legacy packed-`global_acoustic` (`2496-d`) checkpoint into split-`clap2_l`
        layout via the shared `compute_split_clap2_l_perm` / `build_clap2_l_col_perm` helpers.
        Fails closed (`ValueError`) if `src_cfg` is omitted when loading a legacy (`n_aspects == 0`)
        state_dict into a split-`clap2_l` (`clap2_l_dim > 0` and `acoustic_mrl_dim > 0`) target,
        on incompatible shapes (except optional `pos_queries` row expansion), or on non-finite tensors.
        """
        col_perm_t: torch.Tensor | None = None
        if src_cfg is not None:
            src_cfg_obj = src_cfg if isinstance(src_cfg, TasteXfmrConfig) else TasteXfmrConfig(**src_cfg)
            split_perm = compute_split_clap2_l_perm(src_cfg_obj, self.cfg)
            if split_perm is not None:
                raw_sec_d = int(self.audio_tokenizer.sec_in_norm.weight.shape[0])
                col_perm_t = build_clap2_l_col_perm(split_perm, raw_sec_d)
        elif (
            int(self.cfg.clap2_l_dim) > 0
            and int(self.cfg.acoustic_mrl_dim) > 0
            and _is_legacy_state_dict(state_dict)
        ):
            raise ValueError(
                "Fail-closed: src_cfg is required when warm-starting a split-clap2_l model "
                f"(clap2_l_dim={self.cfg.clap2_l_dim}, acoustic_mrl_dim={self.cfg.acoustic_mrl_dim}) "
                "from a legacy (n_aspects == 0) state_dict to prevent silent clap2_l <-> acoustic_mrl swap."
            )

        dst_state = self.state_dict()
        loaded_state: dict[str, torch.Tensor] = {}
        loaded_keys: list[str] = []
        missing_keys: list[str] = []
        for k, dst_t in dst_state.items():
            if k not in state_dict:
                missing_keys.append(k)
                continue
            src_t = state_dict[k].to(device=dst_t.device, dtype=dst_t.dtype)
            if tuple(src_t.shape) == tuple(dst_t.shape):
                if col_perm_t is not None:
                    src_t = apply_clap2_l_col_perm(k, src_t, col_perm_t)
                loaded_state[k] = src_t
                loaded_keys.append(k)
            elif (
                allow_pos_query_expand
                and k == "pos_queries"
                and src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.shape[1] == dst_t.shape[1]
            ):
                merged = dst_t.clone()
                n_copy = min(int(src_t.shape[0]), int(dst_t.shape[0]))
                merged[:n_copy] = src_t[:n_copy]
                loaded_state[k] = merged
                loaded_keys.append(k)
            else:
                raise ValueError(
                    f"Fail-closed: incompatible shape during warm-start for key={k!r}: "
                    f"ckpt={tuple(src_t.shape)} vs model={tuple(dst_t.shape)}"
                )
        unexpected_keys = [k for k in state_dict.keys() if k not in dst_state]
        self.load_state_dict(loaded_state, strict=False)
        for k, v in self.state_dict().items():
            if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
                raise ValueError(f"Fail-closed: non-finite tensor after warm-start for key={k!r}")
        return {
            "loaded": loaded_keys,
            "missing": missing_keys,
            "unexpected": unexpected_keys,
        }

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[2]:
            return self.rope_cos.to(device=device, dtype=dtype), self.rope_sin.to(device=device, dtype=dtype)
        cos, sin = _build_rope_cache(
            seq_len, self.cfg.d_model // self.cfg.n_heads, base=float(self.cfg.rope_theta)
        )
        return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)

    def encode_candidates(
        self,
        cand_audio: TrackAudioFeatures,
        *,
        cf_keep_mask: torch.Tensor | None = None,
        return_aspects: bool = False,
    ) -> Any:
        """Encode candidate tracks `(*lead)` into L2-normalized `(*lead, K, d_section)` section tokens.

        When `return_aspects=True`, returns `(sec_tokens, aspect_tokens)` where `aspect_tokens`
        has shape `(*lead, K, n_aspects, d_aspect)` (or `None` when `n_aspects == 0`).
        """
        if return_aspects:
            sec_tokens, _, _, aspect_tokens = self.audio_tokenizer(
                cand_audio, cf_keep_mask=cf_keep_mask, return_aspects=True
            )
            return sec_tokens, aspect_tokens
        sec_tokens, _, _ = self.audio_tokenizer(cand_audio, cf_keep_mask=cf_keep_mask)
        return sec_tokens

    @torch.no_grad()
    def set_global_head_means(
        self,
        head_means: torch.Tensor | None,
        head_dims: tuple[int, ...] = (512, 512, 512),
    ) -> None:
        """Install train-only per-head mean vectors for zero-retrain global head centering (Audit2 P0-2)."""
        if head_means is None:
            self.audio_tokenizer.global_head_means = None
            self.audio_tokenizer._global_head_dims = ()
            return
        if sum(head_dims) != int(self.cfg.global_acoustic_dim):
            raise ValueError(
                f"sum(head_dims)={sum(head_dims)} != global_acoustic_dim={self.cfg.global_acoustic_dim}"
            )
        dev = next(self.parameters()).device
        self.audio_tokenizer.global_head_means = head_means.detach().to(device=dev, dtype=torch.float32).clone()
        self.audio_tokenizer._global_head_dims = tuple(int(d) for d in head_dims)

    @torch.no_grad()
    def set_catalog_mean(
        self,
        mean_vec: torch.Tensor | None,
        *,
        normalize: bool = True,
    ) -> torch.Tensor | None:
        """Set (or zero-reset if `None`) the non-trainable `catalog_mean` buffer for `CatMean_neg_only`."""
        if not self.cfg.use_catalog_mean_center or self.catalog_mean is None:
            raise RuntimeError("catalog_mean buffer is disabled (set use_catalog_mean_center=True)")
        if mean_vec is None:
            self.catalog_mean.zero_()
            return self.catalog_mean
        if mean_vec.ndim != 1 or int(mean_vec.shape[0]) != int(self.cfg.d_section):
            raise ValueError(
                f"catalog_mean must have shape ({self.cfg.d_section},), got {tuple(mean_vec.shape)}"
            )
        vec = torch.nan_to_num(
            mean_vec.detach().to(device=self.catalog_mean.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if normalize:
            vec = _safe_l2_normalize(vec.unsqueeze(0)).squeeze(0)
        self.catalog_mean.copy_(vec)
        return self.catalog_mean

    @torch.no_grad()
    def fit_catalog_mean(
        self,
        train_catalog_audio: TrackAudioFeatures,
        *,
        batch_size: int = 512,
    ) -> torch.Tensor:
        """Fit `catalog_mean` strictly from train-split catalog tracks (zero val/test leakage)."""
        if not self.cfg.use_catalog_mean_center or self.catalog_mean is None:
            raise RuntimeError("catalog_mean buffer is disabled (set use_catalog_mean_center=True)")
        n_cat = int(train_catalog_audio.stream_compact.shape[0])
        if n_cat <= 0:
            self.catalog_mean.zero_()
            return self.catalog_mean
        dev = self.catalog_mean.device
        param_dtype = next(self.parameters()).dtype
        was_training = self.training
        self.eval()
        try:
            acc_dtype = torch.float32 if dev.type in ("tpu", "xla") else torch.float64
            acc = torch.zeros(self.cfg.d_section, device=dev, dtype=acc_dtype)
            step = max(1, int(batch_size))
            for start in range(0, n_cat, step):
                end = min(start + step, n_cat)
                sub = TrackAudioFeatures(
                    stream_compact=train_catalog_audio.stream_compact[start:end],
                    trajectory=train_catalog_audio.trajectory[start:end],
                    dynamics_16=train_catalog_audio.dynamics_16[start:end],
                    stem_active=train_catalog_audio.stem_active[start:end],
                    global_acoustic=(
                        train_catalog_audio.global_acoustic[start:end]
                        if train_catalog_audio.global_acoustic is not None
                        else None
                    ),
                    acoustic_mrl_emb=(
                        train_catalog_audio.acoustic_mrl_emb[start:end]
                        if train_catalog_audio.acoustic_mrl_emb is not None
                        else None
                    ),
                    cf_emb=(
                        train_catalog_audio.cf_emb[start:end]
                        if train_catalog_audio.cf_emb is not None
                        else None
                    ),
                    clap2_l_emb=(
                        train_catalog_audio.clap2_l_emb[start:end]
                        if train_catalog_audio.clap2_l_emb is not None
                        else None
                    ),
                ).to(device=dev, dtype=param_dtype)
                sec_tok = self.encode_candidates(sub)
                track_vecs = pool_track_section_vectors(sec_tok, section_valid_mask=None)
                acc = acc + track_vecs.to(dtype=acc_dtype).sum(dim=0)
            mean_vec = (acc / float(n_cat)).float()
            out = self.set_catalog_mean(mean_vec, normalize=True)
            assert out is not None
            return out
        finally:
            self.train(was_training)

    def encode_history_causal(
        self,
        hist_audio: TrackAudioFeatures,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        *,
        pos_ids: torch.Tensor | None = None,
        return_step_islands: bool = False,
        cf_keep_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the causal RoPE + `DIFF V2` history encoder over `(B, T)` user interactions.

        Strictly causal across both event time (`hist_ctx[:, t]` depends ONLY on history indices
        `0..t`, never `> t`) and within-track section time (when `cfg.causal_heard_section_mask=True`,
        history event `t` pools only sections `k < ceil(clamp(completion_ratio[t], 0, 1) * K)`
        with `k=0` always retained).
        """
        mask_b = hist_mask.to(device=hist_audio.stream_compact.device, dtype=torch.bool)
        if self._has_parattt_hybrid or self._has_final_block_branch:
            # Replace NaN/Inf in masked pad slots before audio/engagement tokenizers so backward
            # through RMSNorm/Linear cannot produce 0.0 * NaN = NaN grads (e.g. sec_pos_emb).
            def _mf_tail(t: torch.Tensor | None) -> torch.Tensor | None:
                if t is None:
                    return None
                m = mask_b.view(*mask_b.shape, *([1] * (t.ndim - mask_b.ndim)))
                return t.masked_fill(~m, 0.0)

            hist_audio = TrackAudioFeatures(
                stream_compact=_mf_tail(hist_audio.stream_compact),  # type: ignore[arg-type]
                trajectory=_mf_tail(hist_audio.trajectory),  # type: ignore[arg-type]
                dynamics_16=_mf_tail(hist_audio.dynamics_16),  # type: ignore[arg-type]
                stem_active=_mf_tail(hist_audio.stem_active),  # type: ignore[arg-type]
                global_acoustic=_mf_tail(hist_audio.global_acoustic),
                acoustic_mrl_emb=_mf_tail(hist_audio.acoustic_mrl_emb),
                cf_emb=_mf_tail(hist_audio.cf_emb),
                clap2_l_emb=_mf_tail(hist_audio.clap2_l_emb),
            )
            hist_engagement = ImplicitEngagement(
                completion_ratio=_mf_tail(hist_engagement.completion_ratio),  # type: ignore[arg-type]
                play_count=_mf_tail(hist_engagement.play_count),  # type: ignore[arg-type]
                recency_sec=_mf_tail(hist_engagement.recency_sec),  # type: ignore[arg-type]
                delta_prev_sec=_mf_tail(hist_engagement.delta_prev_sec),  # type: ignore[arg-type]
                session_boundary=_mf_tail(hist_engagement.session_boundary),  # type: ignore[arg-type]
                rel_age_days=_mf_tail(hist_engagement.rel_age_days),
                prev_is_skip_proxy=_mf_tail(hist_engagement.prev_is_skip_proxy),
                is_skip_proxy=_mf_tail(hist_engagement.is_skip_proxy),
                causal_completion_v2=_mf_tail(hist_engagement.causal_completion_v2),
                completion_is_proxy=bool(hist_engagement.completion_is_proxy),
            )

        heard_mask: torch.Tensor | None = None
        if self.cfg.causal_heard_section_mask:
            if (
                hist_engagement.completion_is_proxy
                or hist_engagement.causal_completion_v2 is not None
                or hist_engagement.is_skip_proxy is not None
            ):
                # P0-5: Engagement-tier proxies (e.g. v1 constant 0.76 or v2 COMP_ONE_PLAY=0.55)
                # are NOT chronological playback fractions; keep all K sections valid unless
                # explicit rapid-advance skip (shifted `prev_is_skip_proxy >= 0.5`, see below).
                comp_dev = hist_engagement.completion_ratio.to(device=hist_audio.stream_compact.device)
                comp_for_mask = torch.ones_like(comp_dev)
                if hist_engagement.prev_is_skip_proxy is not None:
                    # Strict causality (skip-proxy incident): the skip override must read the
                    # SHIFTED field only. `is_skip_proxy[t]` encodes ts[t+1] - ts[t] (next-event
                    # timing), so any same-position read leaks the future into hist_ctx[t].
                    # `prev_is_skip_proxy[t] == is_skip_proxy[t-1]` (gap ts[t] - ts[t-1], observed
                    # at t; shard packers set prev[0] = 0), so hist_ctx[t] depends only on
                    # is_skip_proxy[0..t-1]. No last-valid mask is needed here: prev[last_valid]
                    # describes an observed in-history gap, not the target timestamp. Callers that
                    # pass only unshifted `is_skip_proxy` (without `prev_is_skip_proxy`) get the
                    # P0-5 all-sections-heard default -- the model never consumes unshifted values.
                    skip_p = hist_engagement.prev_is_skip_proxy.to(
                        device=comp_dev.device, dtype=comp_dev.dtype
                    )
                    comp_for_mask = torch.where(skip_p >= 0.5, comp_dev, comp_for_mask)
                heard_mask = build_heard_section_mask(comp_for_mask, self.cfg.temporal_k)
            else:
                heard_mask = build_heard_section_mask(
                    hist_engagement.completion_ratio.to(device=hist_audio.stream_compact.device),
                    self.cfg.temporal_k,
                )
        sec_tokens, sec_hidden, track_tokens = self.audio_tokenizer(
            hist_audio,
            section_valid_mask=heard_mask,
            cf_keep_mask=cf_keep_mask,
        )
        mask_b = hist_mask.to(device=track_tokens.device, dtype=torch.bool)

        geom: dict[str, torch.Tensor] | None = None
        if self._has_crucible_primitives:
            hist_track_vecs = pool_track_section_vectors(sec_tokens, section_valid_mask=heard_mask)
            comp_clean = _sanitize_completion_ratio(
                hist_engagement.completion_ratio, device=track_tokens.device
            )
            pos_event_mask = mask_b & (comp_clean >= float(self.cfg.skip_threshold))
            geom = compute_causal_session_geometry(
                hist_track_vecs,
                hist_engagement.delta_prev_sec,
                hist_engagement.session_boundary,
                mask_b,
                positive_mask=pos_event_mask,
                session_ema_decay=float(self.cfg.session_ema_decay),
                n_islands=int(self.cfg.n_taste_islands),
                island_ema_decay=float(self.cfg.island_ema_decay),
                compute_islands=bool(self.cfg.use_causal_taste_islands),
                return_step_islands=bool(return_step_islands),
            )

        x = self.engagement_tokenizer(
            track_tokens,
            hist_engagement,
            z_step=geom["z_step"] if (geom is not None and self.cfg.use_step_coherence) else None,
        )
        if self._has_parattt_hybrid or self._has_final_block_branch:
            x = x.masked_fill(~mask_b.unsqueeze(-1), 0.0)
        else:
            x = x * mask_b.unsqueeze(-1).to(dtype=x.dtype)

        T = x.shape[1]
        max_pos = int(pos_ids.max().item()) + 1 if pos_ids is not None and pos_ids.numel() > 0 else T
        cos, sin = self._get_rope(max(T, max_pos), x.device, x.dtype)

        # Strictly causal engagement signals for ParaTTT layers: NEVER pass unshifted is_skip_proxy
        # or unshifted completion_v2 (when causal_completion_v2 is available).
        pt_dt_prev: torch.Tensor | None = None
        pt_comp: torch.Tensor | None = None
        pt_plays: torch.Tensor | None = None
        pt_prev_skip: torch.Tensor | None = None
        if self._has_parattt_hybrid:
            pt_dt_prev = _sanitize_nonneg_scalar(
                hist_engagement.delta_prev_sec, device=x.device
            ).masked_fill(~mask_b, 0.0)
            comp_src = (
                hist_engagement.causal_completion_v2
                if hist_engagement.causal_completion_v2 is not None
                else hist_engagement.completion_ratio
            )
            pt_comp = _sanitize_completion_ratio(comp_src, device=x.device).masked_fill(~mask_b, 0.0)
            pt_plays = _sanitize_nonneg_scalar(
                hist_engagement.play_count, device=x.device
            ).masked_fill(~mask_b, 0.0)
            if hist_engagement.prev_is_skip_proxy is not None:
                pt_prev_skip = _sanitize_unit_flag(
                    hist_engagement.prev_is_skip_proxy, device=x.device
                ).masked_fill(~mask_b, 0.0)

        def _run_block(
            blk_idx: int,
            blk: nn.Module,
            h_in: torch.Tensor,
            h_mask: torch.Tensor,
            h_pos_ids: torch.Tensor | None,
            h_dt: torch.Tensor | None,
            h_comp: torch.Tensor | None,
            h_plays: torch.Tensor | None,
            h_skip: torch.Tensor | None,
        ) -> torch.Tensor:
            if blk_idx in self._parattt_layer_set:
                return blk(
                    h_in,
                    valid_mask=h_mask,
                    dt_prev=h_dt,
                    completion=h_comp,
                    plays=h_plays,
                    skip_flag=h_skip,
                )
            return blk(h_in, cos, sin, valid_mask=h_mask, pos_ids=h_pos_ids)

        n_blocks = len(self.history_blocks)
        for blk_idx, blk in enumerate(self.history_blocks):
            is_branched_last = (
                self._has_final_block_branch
                and blk_idx == n_blocks - 1
                and self.final_branch_offsets is not None
                and self.final_branch_gate is not None
            )
            if is_branched_last:
                n_br = int(self.cfg.final_branch_n)
                h_base = x.masked_fill(~mask_b.unsqueeze(-1), 0.0)
                branches = [h_base]
                for k_br in range(n_br - 1):
                    off = self.final_branch_offsets[k_br].to(dtype=h_base.dtype).view(1, 1, -1)
                    branches.append((h_base + off).masked_fill(~mask_b.unsqueeze(-1), 0.0))
                h_all = torch.cat(branches, dim=0)
                mask_all = mask_b.repeat(n_br, 1)
                if pos_ids is None:
                    pos_all = None
                elif pos_ids.ndim == 2:
                    pos_all = pos_ids.repeat(n_br, 1)
                else:
                    pos_all = pos_ids
                dt_all = pt_dt_prev.repeat(n_br, 1) if pt_dt_prev is not None else None
                comp_all = pt_comp.repeat(n_br, 1) if pt_comp is not None else None
                plays_all = pt_plays.repeat(n_br, 1) if pt_plays is not None else None
                skip_all = pt_prev_skip.repeat(n_br, 1) if pt_prev_skip is not None else None
                y_all = _run_block(
                    blk_idx, blk, h_all, mask_all, pos_all, dt_all, comp_all, plays_all, skip_all
                )
                y_br = torch.stack(y_all.chunk(n_br, dim=0), dim=2)  # (B, T, N, D)
                g_logits = self.final_branch_gate(h_base).float()
                g = torch.softmax(g_logits, dim=-1).to(dtype=y_br.dtype)  # (B, T, N)
                x = (g.unsqueeze(-1) * y_br).sum(dim=2).masked_fill(~mask_b.unsqueeze(-1), 0.0)
            elif self._has_parattt_hybrid or self._has_final_block_branch:
                x = _run_block(
                    blk_idx, blk, x, mask_b, pos_ids, pt_dt_prev, pt_comp, pt_plays, pt_prev_skip
                )
                x = x.masked_fill(~mask_b.unsqueeze(-1), 0.0)
            else:
                x = blk(x, cos, sin, valid_mask=mask_b, pos_ids=pos_ids)

        if self._has_parattt_hybrid or self._has_final_block_branch:
            hist_ctx = self.history_norm(x).masked_fill(~mask_b.unsqueeze(-1), 0.0)
        else:
            hist_ctx = self.history_norm(x) * mask_b.unsqueeze(-1).to(dtype=x.dtype)
        out: dict[str, torch.Tensor] = {
            "hist_ctx": hist_ctx,
            "hist_sec_tokens": sec_tokens,
            "hist_sec_hidden": sec_hidden,
            "hist_mask": mask_b,
        }
        if geom is not None:
            out.update(geom)
        return out

    def encode_user_state(
        self,
        hist_audio: TrackAudioFeatures,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        *,
        prefix_len: int | None = None,
        cf_keep_mask: torch.Tensor | None = None,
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
                acoustic_mrl_emb=(
                    hist_audio.acoustic_mrl_emb[:, :p]
                    if hist_audio.acoustic_mrl_emb is not None
                    else None
                ),
                cf_emb=(
                    hist_audio.cf_emb[:, :p]
                    if hist_audio.cf_emb is not None
                    else None
                ),
                clap2_l_emb=(
                    hist_audio.clap2_l_emb[:, :p]
                    if hist_audio.clap2_l_emb is not None
                    else None
                ),
            )
            hist_engagement = ImplicitEngagement(
                completion_ratio=hist_engagement.completion_ratio[:, :p],
                play_count=hist_engagement.play_count[:, :p],
                recency_sec=hist_engagement.recency_sec[:, :p],
                delta_prev_sec=hist_engagement.delta_prev_sec[:, :p],
                session_boundary=hist_engagement.session_boundary[:, :p],
                rel_age_days=(
                    hist_engagement.rel_age_days[:, :p]
                    if hist_engagement.rel_age_days is not None
                    else None
                ),
                prev_is_skip_proxy=(
                    hist_engagement.prev_is_skip_proxy[:, :p]
                    if hist_engagement.prev_is_skip_proxy is not None
                    else None
                ),
                is_skip_proxy=(
                    hist_engagement.is_skip_proxy[:, :p]
                    if hist_engagement.is_skip_proxy is not None
                    else None
                ),
                causal_completion_v2=(
                    hist_engagement.causal_completion_v2[:, :p]
                    if hist_engagement.causal_completion_v2 is not None
                    else None
                ),
                completion_is_proxy=bool(hist_engagement.completion_is_proxy),
            )
            hist_mask = hist_mask[:, :p]

        enc = self.encode_history_causal(
            hist_audio, hist_engagement, hist_mask, cf_keep_mask=cf_keep_mask
        )
        hist_ctx = enc["hist_ctx"]
        hist_sec_hidden = enc["hist_sec_hidden"]
        mask_b = enc["hist_mask"]
        B = hist_ctx.shape[0]

        # Positive taste queries cross-attend over history with engagement-weighted attention bias
        # (completed & replayed tracks get positive attention prior; skipped tracks get negative prior).
        comp = _sanitize_completion_ratio(hist_engagement.completion_ratio, device=hist_ctx.device)
        plays = torch.log1p(_sanitize_nonneg_scalar(hist_engagement.play_count, device=hist_ctx.device))
        eng_signal = (comp - float(self.cfg.skip_threshold)) + 0.15 * plays
        pos_bias = (self.pos_eng_bias_scale * eng_signal)[:, None, None, :]  # (B, 1, 1, T)

        q_pos = self.pos_queries.to(dtype=hist_ctx.dtype).unsqueeze(0).expand(
            B, self.cfg.effective_n_pos_queries, self.cfg.d_model
        )
        for blk in self.pos_cross_blocks:
            q_pos = blk(q_pos, hist_ctx, kv_valid_mask=mask_b, kv_bias=pos_bias)
        q_pos = self.pos_out_norm(q_pos)
        pos_sec_q, pos_w = self.maxsim_head.project_queries(q_pos)

        # Negative skip-veto prototypes cross-attend over section tokens of skipped events ONLY.
        # Mask last valid history index so `is_skip_proxy[L_b - 1]` cannot leak target timestamp.
        safe_skip_override = (
            _mask_last_valid_position(
                _sanitize_unit_flag(hist_engagement.is_skip_proxy, device=hist_ctx.device), mask_b
            )
            if hist_engagement.is_skip_proxy is not None
            else None
        )
        neg_sec_q, neg_w, has_skips = self.skip_veto_head.encode_skip_prototypes(
            hist_ctx=hist_ctx,
            hist_sec_hidden=hist_sec_hidden,
            completion_ratio=hist_engagement.completion_ratio.to(device=hist_ctx.device),
            hist_mask=mask_b,
            skip_mask_override=safe_skip_override,
        )

        state: dict[str, torch.Tensor] = {
            "hist_ctx": hist_ctx,
            "user_pos_queries": pos_sec_q,
            "user_pos_weights": pos_w,
            "user_neg_queries": neg_sec_q,
            "user_neg_weights": neg_w,
            "has_skips": has_skips,
        }
        if self.aspect_head is not None:
            if cf_keep_mask is not None:
                cf_active = cf_keep_mask.to(device=hist_ctx.device, dtype=torch.bool)
            else:
                cf_active = torch.ones((B,), device=hist_ctx.device, dtype=torch.bool)
            if hist_audio.cf_emb is None:
                cf_active = torch.zeros((B,), device=hist_ctx.device, dtype=torch.bool)
            else:
                cf_clean = torch.nan_to_num(
                    hist_audio.cf_emb.to(device=hist_ctx.device, dtype=torch.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                cf_has_data = (cf_clean.abs().amax(dim=-1) * mask_b.float()).amax(dim=-1) > 1e-6
                cf_active = cf_active & cf_has_data
            ua_q, ua_w, ua_g = self.aspect_head.project_user_aspects(q_pos, cf_active_mask=cf_active)
            state["user_aspect_queries"] = ua_q
            state["user_aspect_proto_weights"] = ua_w
            state["user_aspect_gates"] = ua_g
        if self._has_crucible_primitives:
            for k in (
                "z_step",
                "z_step_final",
                "mu_sess_final",
                "mu_long_final",
                "island_prototypes",
                "island_weights",
                "island_valid",
            ):
                if k in enc:
                    state[k] = enc[k]
        return state

    def score_candidate_sections(
        self,
        user_state: dict[str, torch.Tensor],
        cand_sections: torch.Tensor,
        *,
        cand_aspects: torch.Tensor | None = None,
        apply_temperature: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Score pre-encoded candidate section tokens `(B, C, K, d_sec)` or `(C, K, d_sec)`."""
        legacy_pos_scores, max_sim_per_q, best_sec = self.maxsim_head.score_sections(
            user_state["user_pos_queries"],
            user_state["user_pos_weights"],
            cand_sections,
        )
        aspect_scores: torch.Tensor | None = None
        per_aspect_scores: torch.Tensor | None = None
        if self.aspect_head is not None:
            assert cand_aspects is not None, (
                "Fail-closed Audit2 P0-1: cand_aspects is required when self.aspect_head is not None "
                "(pass return_aspects=True to encode_candidates)."
            )
            if "user_aspect_queries" in user_state:
                aspect_scores, per_aspect_scores = self.aspect_head.score_aspects(
                    user_state["user_aspect_queries"],
                    user_state["user_aspect_proto_weights"],
                    user_state["user_aspect_gates"],
                    cand_aspects,
                )
                alpha = torch.sigmoid(self.aspect_head.aspect_blend_logit).to(dtype=legacy_pos_scores.dtype)
                pos_scores = alpha * aspect_scores + (1.0 - alpha) * legacy_pos_scores
            else:
                pos_scores = legacy_pos_scores
        else:
            pos_scores = legacy_pos_scores

        veto_penalty, neg_match = self.skip_veto_head.compute_veto(
            user_state["user_neg_queries"],
            user_state["user_neg_weights"],
            user_state["has_skips"],
            cand_sections,
        )

        crucible_out: dict[str, torch.Tensor] | None = None
        if self.crucible_head is not None and "mu_sess_final" in user_state:
            crucible_out = self.crucible_head(
                pos_scores,
                cand_sections,
                mu_sess=user_state["mu_sess_final"],
                z_step_final=user_state.get("z_step_final"),
                island_prototypes=user_state.get("island_prototypes"),
                island_weights=user_state.get("island_weights"),
                island_valid=user_state.get("island_valid"),
                catalog_mean=self.catalog_mean,
            )
            raw_scores = crucible_out["fused_scores"] + veto_penalty
        else:
            raw_scores = pos_scores + veto_penalty

        tau = self.temperature.to(dtype=raw_scores.dtype)
        logits = raw_scores / tau if apply_temperature else raw_scores
        result: dict[str, torch.Tensor] = {
            "logits": logits,
            "raw_scores": raw_scores,
            "pos_scores": pos_scores,
            "veto_penalty": veto_penalty,
            "neg_match": neg_match,
            "max_sim_per_query": max_sim_per_q,
            "best_section_idx": best_sec,
            "temperature": tau,
        }
        if aspect_scores is not None and per_aspect_scores is not None:
            result["aspect_pos_scores"] = aspect_scores
            result["per_aspect_scores"] = per_aspect_scores
            result["legacy_pos_scores"] = legacy_pos_scores
        if crucible_out is not None:
            result.update(crucible_out)
        return result

    def forward(
        self,
        hist_audio: TrackAudioFeatures,
        hist_engagement: ImplicitEngagement,
        hist_mask: torch.Tensor,
        cand_audio: TrackAudioFeatures | None = None,
        *,
        cand_sections: torch.Tensor | None = None,
        cand_aspects: torch.Tensor | None = None,
        prefix_len: int | None = None,
        apply_temperature: bool = True,
    ) -> dict[str, torch.Tensor]:
        """End-to-end forward: encode user taste & skip vetoes, then score candidate songs."""
        # Draw a single per-user CF modality dropout mask shared across both history and candidates
        # so cf_dropout_prob fraction of training users genuinely see the 0%-CF pure-audio regime.
        cf_keep_mask: torch.Tensor | None = None
        if self.training and self.cfg.cf_dim > 0 and self.cfg.cf_dropout_prob > 0.0:
            B_u = int(hist_audio.stream_compact.shape[0])
            cf_keep_mask = (
                torch.rand((B_u,), device=hist_audio.stream_compact.device, dtype=torch.float32)
                >= float(self.cfg.cf_dropout_prob)
            )

        need_aspects = self.aspect_head is not None
        if cand_sections is None:
            if cand_audio is None:
                raise ValueError("Must provide either cand_audio or pre-encoded cand_sections")
            cand_lead = cand_audio.stream_compact.shape[:-3]
            if cf_keep_mask is not None and len(cand_lead) == 1:
                dev_c = cand_audio.stream_compact.device
                cand_with_cf, asp_with_cf = self.encode_candidates(
                    cand_audio,
                    cf_keep_mask=torch.ones(cand_lead, device=dev_c, dtype=torch.bool),
                    return_aspects=True,
                )
                cand_no_cf, asp_no_cf = self.encode_candidates(
                    cand_audio,
                    cf_keep_mask=torch.zeros(cand_lead, device=dev_c, dtype=torch.bool),
                    return_aspects=True,
                )
                cand_sections = torch.where(
                    cf_keep_mask[:, None, None, None],
                    cand_with_cf.unsqueeze(0),
                    cand_no_cf.unsqueeze(0),
                )
                if need_aspects and asp_with_cf is not None and asp_no_cf is not None:
                    cand_aspects = torch.where(
                        cf_keep_mask[:, None, None, None, None],
                        asp_with_cf.unsqueeze(0),
                        asp_no_cf.unsqueeze(0),
                    )
            else:
                cand_cf_keep = (
                    cf_keep_mask
                    if (
                        cf_keep_mask is not None
                        and len(cand_lead) >= 2
                        and int(cand_lead[0]) == int(cf_keep_mask.shape[0])
                    )
                    else None
                )
                if need_aspects:
                    cand_sections, cand_aspects = self.encode_candidates(
                        cand_audio, cf_keep_mask=cand_cf_keep, return_aspects=True
                    )
                else:
                    cand_sections = self.encode_candidates(cand_audio, cf_keep_mask=cand_cf_keep)

        user_state = self.encode_user_state(
            hist_audio,
            hist_engagement,
            hist_mask,
            prefix_len=prefix_len,
            cf_keep_mask=cf_keep_mask,
        )
        scored = self.score_candidate_sections(
            user_state,
            cand_sections,
            cand_aspects=cand_aspects,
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
            if hasattr(audio_encoder, "trajectory_delta_enabled") and callable(audio_encoder.trajectory_delta_enabled):
                use_traj_delta = bool(audio_encoder.trajectory_delta_enabled())
            else:
                use_traj_delta = bool(getattr(getattr(audio_encoder, "cfg", None), "use_trajectory_delta", True))
            readout_attrs = [
                attr
                for attr in _ENCODER_V2_CORE_READOUT_ATTRS
                if use_traj_delta or attr != "trajectory_delta"
            ]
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
        include_acoustic_mrl: bool = False,
        include_cf: bool = False,
        include_clap2_l: bool = False,
    ):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.taste_model = taste_model
        self.include_global_heads = bool(include_global_heads)
        self.include_acoustic_mrl = bool(include_acoustic_mrl)
        self.include_cf = bool(include_cf)
        self.include_clap2_l = bool(include_clap2_l)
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
            out,
            include_global_heads=self.include_global_heads,
            include_acoustic_mrl=self.include_acoustic_mrl,
            include_cf=self.include_cf,
            include_clap2_l=self.include_clap2_l,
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
            acoustic_mrl_emb=(
                taf.acoustic_mrl_emb.reshape(*lead, *taf.acoustic_mrl_emb.shape[1:])
                if taf.acoustic_mrl_emb is not None
                else None
            ),
            cf_emb=(
                taf.cf_emb.reshape(*lead, *taf.cf_emb.shape[1:])
                if taf.cf_emb is not None
                else None
            ),
            clap2_l_emb=(
                taf.clap2_l_emb.reshape(*lead, *taf.clap2_l_emb.shape[1:])
                if taf.clap2_l_emb is not None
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
