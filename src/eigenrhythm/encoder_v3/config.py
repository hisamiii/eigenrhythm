"""Configuration & canonical aspect/teacher contracts for `EncoderV3-Chunk/AggNet` (`#731`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, FUSED_N_FFT, HOP_LENGTH, SAMPLE_RATE
from eigenrhythm.encoder_v2.model import EncoderV2BaseConfig

ASPECT_NAMES_8: tuple[str, ...] = (
    "v_timbre_inst",
    "v_rhythm_groove",
    "v_vocal_lyric",
    "v_harmony_melody",
    "v_production_era",
    "v_section_arc",
    "v_semantic_mood",
    "v_taste_direct",
)
VOCAL_LYRIC_ASPECT_INDEX: int = 2
TASTE_DIRECT_ASPECT_INDEX: int = 7

OPTIONAL_TEACHER_NAMES: tuple[str, ...] = (
    "vocal_lyric",
    "mulan",
    "bs_roformer_stems",
    "acoustic_descriptors",
)


@dataclass
class EncoderV3Config:
    """XLA-native `EncoderV3-Chunk/AggNet` configuration (`V6E1` primary, `G4`/`A100` compatible).

    Default `base()` matches `#622b` (`v2.3.1-polish`, `MXUPatchAudioStem` + 12L `PureRoPEDiffV2Block`,
    `d_model=1024`) with Audit #6 stability defaults ON, `pool_cf_temperature=3.0`, `M_a=8` tap-routed
    aspect adapters (`256-d` each), and a 2-layer Level-2 `SongStructureAggNet` over `S_max=6` windows.
    """

    arch_version: str = "v3.0-chunk-aggnet"
    sample_rate: int = SAMPLE_RATE
    hop_length: int = HOP_LENGTH
    chunk_samples: int = CHUNK_SAMPLES
    n_fft: int = FUSED_N_FFT

    # Frontend channels (240 total; dynamics[:, 8] == mix_db)
    n_mels_mid: int = 96
    n_mels_side: int = 48
    n_cqt_bins: int = 84
    n_energy_feats: int = 12
    stem_type: str = "mxu_patch"
    stem_ffn_dim: int = 2560

    # Level-1 chunk trunk (1:1 #622b v2.3.1-polish geometry for exact warm-start)
    d_model: int = 1024
    n_early_layers: int = 0
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 4
    ffn_dim: int = 3584
    dropout: float = 0.0
    max_seq_len: int = 1024
    readout_heads: int = 8
    temporal_k: int = 6
    n_streams: int = 5
    compact_dim: int = 256
    mulan_dim: int = 512
    clap2_dim: int = 512
    mert_dim: int = 512
    clap2_l_dim: int = 960
    cf_dim: int = 512
    acoustic_mrl_dim: int = 256
    dynamics_dim: int = 16
    trajectory_dim: int = 6
    cf_side_adapter: bool = True
    cf_side_adapter_layers: int = 4
    cf_side_adapter_dim: int = 320
    cf_side_adapter_ffn_dim: int = 640
    cf_side_adapter_fusion_dim: int = 512
    cf_side_temporal_stride: int = 4
    use_acoustic_cf_residual: bool = True
    drop_ratio: float = 0.4667
    mxu_align_tokens: int = 128
    attn_impl: str = "diff_fused_math"
    grad_checkpoint: bool = False
    grad_checkpoint_every: int = 1

    # Audit #6 stability defaults ON (eliminates #622b L10/11 SwiGLU ff.w3 rank crush)
    use_qk_norm: bool = True
    cross_attn_qk_norm: bool = True
    use_subln: bool = True
    rope_fp32: bool = True
    diff_lambda_bounds: tuple[float, float] | None = (0.05, 0.95)
    layer_scale_init: float = 0.1
    drop_path_rate: float = 0.05
    # V4 Exp 4a: Opt-in zero-init Embedding Skip Connections (ESC, arXiv:2612.36000)
    use_esc: bool = False
    esc_start_layer: int = 4

    # WSP #732 finding: cures pool_cf single-token collapse (eff_n 13.7 -> 44.4 / 60)
    pool_cf_temperature: float = 3.0

    # Multi-layer tap routing + M_a=8 disentangled 256-d aspect adapters
    tap_layers: tuple[int, ...] = (4, 7, 10, 11)
    n_aspects: int = 8
    d_aspect: int = 256
    aspect_ffn_dim: int = 512
    aspect_res_gate_init: float = 0.05  # P0-4: above bf16 rounding floor (no 1e-4 starvation!)
    # Step-0 fix (docs/V4_FRONTIER_RESEARCH.md Axis 3 / Exp #2):
    # "unsquashed_v2" eliminates the 1472->256 random squash on [mulan, clap2_l] and cone-collapsed
    # mert/stream_compact duplication via complementary orthogonal partitions (and optional train-only SVD);
    # "legacy_v1" preserves pre-fix checkpoint loading compatibility.
    aspect_seed_layout: str = "unsquashed_v2"

    # Level-2 SongStructureAggNet over static S_max=6 chronological 15s windows
    max_windows: int = 6
    agg_d_model: int = 512
    agg_n_layers: int = 2
    agg_n_heads: int = 8
    agg_ffn_dim: int = 1024
    agg_dropout: float = 0.0
    n_arc_tokens: int = 4
    agg_layer_scale_init: float = 0.08  # P0-4: live bf16 gradients at step-0
    agg_res_gate_init: float = 0.05     # P0-4: live bf16 gradients at step-0

    # Default lean preview-to-full parity (variable-W crop dropout, 0 extra forward pass)
    preview_crop_prob: float = 0.50
    preview_crop_windows: int = 2

    # Optional static-masked offline teacher projection dims (all default disabled via teacher_mask=0)
    teacher_vocal_lyric_dim: int = 2048  # Qwen3-ASR-1.7B audio_tower output_dim=2048 (legacy 1280 compat via from_dict)
    teacher_mulan_dim: int = 512
    teacher_stem_dim: int = 512  # BS-RoFormer 3 stems (vocal, accomp, rhythm) x 512
    teacher_n_stems: int = 3
    teacher_acoustic_desc_dim: int = 64  # AcousticBrainz / allin1 descriptors

    def __post_init__(self) -> None:
        if self.n_aspects != 8:
            raise ValueError(f"EncoderV3Config requires n_aspects=8 (ASPECT_NAMES_8), got {self.n_aspects}")
        if self.d_aspect < 16:
            raise ValueError(f"d_aspect must be >= 16, got {self.d_aspect}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} not divisible by n_kv_heads={self.n_kv_heads}")
        if self.agg_d_model % self.agg_n_heads != 0:
            raise ValueError(f"agg_d_model={self.agg_d_model} not divisible by agg_n_heads={self.agg_n_heads}")
        if self.max_windows < 2:
            raise ValueError(f"max_windows must be >= 2, got {self.max_windows}")
        if self.n_arc_tokens < 1:
            raise ValueError(f"n_arc_tokens must be >= 1, got {self.n_arc_tokens}")
        if float(self.pool_cf_temperature) <= 0.0:
            raise ValueError(f"pool_cf_temperature must be > 0, got {self.pool_cf_temperature}")
        if not (0.0 <= float(self.preview_crop_prob) <= 1.0):
            raise ValueError(f"preview_crop_prob must be in [0, 1], got {self.preview_crop_prob}")
        if not (1 <= int(self.preview_crop_windows) <= int(self.max_windows)):
            raise ValueError(
                f"preview_crop_windows={self.preview_crop_windows} must be in [1, max_windows={self.max_windows}]"
            )
        if self.aspect_seed_layout not in ("unsquashed_v2", "legacy_v1"):
            raise ValueError(
                f"Unsupported aspect_seed_layout={self.aspect_seed_layout!r}; "
                "expected 'unsquashed_v2' or 'legacy_v1'"
            )
        self.tap_layers = tuple(int(i) for i in self.tap_layers)
        if not self.tap_layers:
            raise ValueError("tap_layers must be non-empty")
        if int(self.esc_start_layer) < 0:
            raise ValueError(f"esc_start_layer must be >= 0, got {self.esc_start_layer}")
        if self.diff_lambda_bounds is not None:
            lo, hi = float(self.diff_lambda_bounds[0]), float(self.diff_lambda_bounds[1])
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(f"diff_lambda_bounds must satisfy 0 <= lo < hi <= 1, got {self.diff_lambda_bounds}")
            self.diff_lambda_bounds = (lo, hi)

    def to_encoder_v2_config(self) -> EncoderV2BaseConfig:
        """Build the underlying Level-1 `EncoderV2BaseConfig` with Audit #6 stability wired in."""
        mrl_dims = tuple(d for d in (64, 128, 256, 512) if d <= int(self.cf_dim))
        if not mrl_dims:
            mrl_dims = (int(self.cf_dim),)
        ac_mrl_dims = tuple(d for d in (64, 128, 256) if d <= int(self.acoustic_mrl_dim))
        if not ac_mrl_dims:
            ac_mrl_dims = (int(self.acoustic_mrl_dim),)
        return EncoderV2BaseConfig(
            tier="base",
            backbone_type="wide_mxu_diffv2_drop47_qknorm",
            arch_version="v2.3.1-polish",
            sample_rate=self.sample_rate,
            hop_length=self.hop_length,
            chunk_samples=self.chunk_samples,
            n_fft=self.n_fft,
            n_mels_mid=self.n_mels_mid,
            n_mels_side=self.n_mels_side,
            n_cqt_bins=self.n_cqt_bins,
            n_energy_feats=self.n_energy_feats,
            stem_type=self.stem_type,
            stem_ffn_dim=self.stem_ffn_dim,
            d_model=self.d_model,
            n_early_layers=self.n_early_layers,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            ffn_dim=self.ffn_dim,
            early_ffn_dim=self.ffn_dim,
            dropout=self.dropout,
            max_seq_len=self.max_seq_len,
            use_layer_weighting=True,
            use_qk_norm=self.use_qk_norm,
            drop_ratio=self.drop_ratio,
            mxu_align_tokens=self.mxu_align_tokens,
            attn_impl=self.attn_impl,
            fused_layer_weighting=True,
            readout_heads=self.readout_heads,
            temporal_k=self.temporal_k,
            n_streams=self.n_streams,
            compact_dim=self.compact_dim,
            mulan_dim=self.mulan_dim,
            clap2_dim=self.clap2_dim,
            mert_dim=self.mert_dim,
            cf_dim=self.cf_dim,
            mrl_dims=mrl_dims,
            dynamics_dim=self.dynamics_dim,
            trajectory_dim=self.trajectory_dim,
            with_acoustic_mrl_head=True,
            acoustic_mrl_dim=self.acoustic_mrl_dim,
            acoustic_mrl_dims=ac_mrl_dims,
            use_clap2_l_head=True,
            clap2_l_dim=self.clap2_l_dim,
            cf_side_adapter=self.cf_side_adapter,
            cf_side_adapter_layers=self.cf_side_adapter_layers,
            cf_side_adapter_dim=self.cf_side_adapter_dim,
            cf_side_adapter_ffn_dim=self.cf_side_adapter_ffn_dim,
            cf_side_adapter_fusion_dim=self.cf_side_adapter_fusion_dim,
            cf_side_temporal_stride=self.cf_side_temporal_stride,
            use_acoustic_cf_residual=self.use_acoustic_cf_residual,
            isolate_dynamics_trunk=True,
            use_subln=self.use_subln,
            contiguous_energy_bands=True,
            use_trajectory_delta=False,
            cf_per_group_norm=True,
            grad_checkpoint=self.grad_checkpoint,
            grad_checkpoint_every=self.grad_checkpoint_every,
            cross_attn_qk_norm=self.cross_attn_qk_norm,
            diff_lambda_bounds=self.diff_lambda_bounds,
            rope_fp32=self.rope_fp32,
            layer_scale_init=self.layer_scale_init,
            drop_path_rate=self.drop_path_rate,
            use_esc=self.use_esc,
            esc_start_layer=self.esc_start_layer,
            with_teacher_heads=False,
        )

    @classmethod
    def base(cls, **overrides: Any) -> EncoderV3Config:
        """Production `V6E1` MXU-128 `EncoderV3-Chunk/AggNet` preset (~258.8M params)."""
        return cls(**overrides)

    @classmethod
    def from_622b_warmstart(cls, **overrides: Any) -> EncoderV3Config:
        """Primary `#622b` warm-start preset: zero-mutation trunk (`diff_lambda_bounds=None`, `ls=1.0`), `pool_cf T=3.0`."""
        params: dict[str, Any] = dict(
            cross_attn_qk_norm=False,  # matches #622b cross-attention weights exactly at step-0
            diff_lambda_bounds=None,   # P0-3: #622b trained with diff_lambda_bounds=None; avoid 12L affine mutation!
            layer_scale_init=1.0,      # identity scale at step-0 so #622b forward matches cleanly
            drop_path_rate=0.0,
            pool_cf_temperature=3.0,
            drop_ratio=0.0,            # full unmasked sequence during warm-started end-to-end training
            aspect_res_gate_init=0.05, # P0-4: non-starving bf16 gate init
            agg_layer_scale_init=0.08,
            agg_res_gate_init=0.05,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def tiny(cls, **overrides: Any) -> EncoderV3Config:
        """Lightweight deterministic CPU preset (~1.5M params) for fast adversarial tests."""
        params: dict[str, Any] = dict(
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            ffn_dim=128,
            stem_ffn_dim=128,
            readout_heads=4,
            compact_dim=32,
            mulan_dim=32,
            clap2_dim=32,
            mert_dim=32,
            clap2_l_dim=48,
            cf_dim=64,
            acoustic_mrl_dim=32,
            cf_side_adapter_layers=2,
            cf_side_adapter_dim=32,
            cf_side_adapter_ffn_dim=64,
            cf_side_adapter_fusion_dim=64,
            cf_side_temporal_stride=2,
            drop_ratio=0.0,
            mxu_align_tokens=0,
            attn_impl="sdpa",
            tap_layers=(0, 1, 2, 3),
            d_aspect=32,
            aspect_ffn_dim=64,
            max_windows=6,
            agg_d_model=64,
            agg_n_layers=2,
            agg_n_heads=4,
            agg_ffn_dim=128,
            n_arc_tokens=4,
            teacher_vocal_lyric_dim=32,
            teacher_mulan_dim=32,
            teacher_stem_dim=32,
            teacher_acoustic_desc_dim=16,
        )
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tap_layers"] = list(self.tap_layers)
        if self.diff_lambda_bounds is not None:
            d["diff_lambda_bounds"] = [float(self.diff_lambda_bounds[0]), float(self.diff_lambda_bounds[1])]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EncoderV3Config:
        d = dict(data)
        # Backward compatibility: checkpoints saved before aspect_seed_layout used legacy_v1 seed_dims
        if "aspect_seed_layout" not in d:
            d["aspect_seed_layout"] = "legacy_v1"
        # Backward compatibility: legacy pre-2048 checkpoints that omitted teacher_vocal_lyric_dim used 1280
        if "teacher_vocal_lyric_dim" not in d:
            d["teacher_vocal_lyric_dim"] = 1280
        if "tap_layers" in d:
            d["tap_layers"] = tuple(int(x) for x in d["tap_layers"])
        if d.get("diff_lambda_bounds") is not None:
            b = d["diff_lambda_bounds"]
            d["diff_lambda_bounds"] = (float(b[0]), float(b[1]))
        return cls(**d)
