"""`#731` V6E1 XLA-native `AudioHSTU-ColBERT` package (`~35-50M` params)."""

from eigenrhythm.audio_hstu.config import (
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_ONE_AND_DONE,
    ENGAGEMENT_TIER_PAD,
    ENGAGEMENT_TIER_SKIP,
    ENGAGEMENT_TIER_STICKY,
    AudioHSTUConfig,
)
from eigenrhythm.audio_hstu.losses import (
    AudioHSTULoss,
    AudioHSTULossConfig,
    AudioHSTULossOutput,
    scheduled_maxsim_temp,
    shuffled_positives_null_control,
)
from eigenrhythm.audio_hstu.model import (
    AspectSkipVetoHead,
    AudioHSTUColBERT,
    GradedEngagement,
    HSTUBlock,
    SlowMemoryBank,
    SlowMemoryInput,
    TrackV3Features,
    compute_catalog_bg_gram,
    compute_emb_norm_vs_playcount_corr,
    compute_static_top5_csls_hubness,
    fuse_item_projection_into_encoder,
)

__all__ = [
    "ENGAGEMENT_TIER_EXPLORATORY",
    "ENGAGEMENT_TIER_ONE_AND_DONE",
    "ENGAGEMENT_TIER_PAD",
    "ENGAGEMENT_TIER_SKIP",
    "ENGAGEMENT_TIER_STICKY",
    "AspectSkipVetoHead",
    "AudioHSTUColBERT",
    "AudioHSTUConfig",
    "AudioHSTULoss",
    "AudioHSTULossConfig",
    "AudioHSTULossOutput",
    "GradedEngagement",
    "HSTUBlock",
    "SlowMemoryBank",
    "SlowMemoryInput",
    "TrackV3Features",
    "compute_catalog_bg_gram",
    "compute_emb_norm_vs_playcount_corr",
    "compute_static_top5_csls_hubness",
    "fuse_item_projection_into_encoder",
    "scheduled_maxsim_temp",
    "shuffled_positives_null_control",
]
