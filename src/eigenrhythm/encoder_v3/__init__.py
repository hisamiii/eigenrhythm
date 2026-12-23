"""`#731` V6E1 XLA-native `EncoderV3-Chunk/AggNet` package."""

from eigenrhythm.encoder_v3.config import (
    ASPECT_NAMES_8,
    OPTIONAL_TEACHER_NAMES,
    TASTE_DIRECT_ASPECT_INDEX,
    VOCAL_LYRIC_ASPECT_INDEX,
    EncoderV3Config,
)
from eigenrhythm.encoder_v3.losses import (
    EncoderV3LossOutput,
    apply_variable_w_crop_dropout,
    compute_622b_anchor_loss,
    compute_aspect_uniformity_loss,
    compute_cross_aspect_decorrelation_loss,
    compute_encoder_v3_aux_losses,
    compute_optional_teacher_distill_loss,
    compute_preview_parity_dino_loss,
    compute_v3_aspect_anchor_loss,
    compute_vocal_lyric_teacher_loss,
)
from eigenrhythm.encoder_v3.model import (
    MIX_DB_DYNAMICS_INDEX,
    AspectTapAdapterBank,
    EncoderV3ChunkAggNet,
    SongStructureAggNet,
    TemperedAttentiveStatsPool,
    compute_relative_window_positions,
    mask_mix_db_from_dynamics,
)
from eigenrhythm.encoder_v3.zca import (
    apply_aspect_p01_zca,
    fit_aspect_p01_zca,
    normalize_zca_fingerprint,
    zca_transform_fingerprint,
)

__all__ = [
    "ASPECT_NAMES_8",
    "MIX_DB_DYNAMICS_INDEX",
    "OPTIONAL_TEACHER_NAMES",
    "TASTE_DIRECT_ASPECT_INDEX",
    "VOCAL_LYRIC_ASPECT_INDEX",
    "AspectTapAdapterBank",
    "EncoderV3ChunkAggNet",
    "EncoderV3Config",
    "EncoderV3LossOutput",
    "SongStructureAggNet",
    "TemperedAttentiveStatsPool",
    "apply_aspect_p01_zca",
    "apply_variable_w_crop_dropout",
    "compute_622b_anchor_loss",
    "compute_aspect_uniformity_loss",
    "compute_cross_aspect_decorrelation_loss",
    "compute_encoder_v3_aux_losses",
    "compute_optional_teacher_distill_loss",
    "compute_preview_parity_dino_loss",
    "compute_relative_window_positions",
    "compute_v3_aspect_anchor_loss",
    "compute_vocal_lyric_teacher_loss",
    "fit_aspect_p01_zca",
    "mask_mix_db_from_dynamics",
    "normalize_zca_fingerprint",
    "zca_transform_fingerprint",
]
