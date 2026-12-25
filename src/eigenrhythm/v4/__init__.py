"""EigenRhythm V4 experimental frontier modules (Experiments 4 & 6).

Isolated modules minimizing merge surface across `encoder_v2`, `encoder_v3`, and `audio_hstu`:
  - `mamex_router`: Exp 4b `MAMEX` candidate-AND-user modality-complete aspect routing (arXiv:2508.08042).
  - `mima_veto`: Exp 6a `Gated-MIMA` static 5-step Sinkhorn multi-interest residual (arXiv:2609.12842)
    + Exp 6b `Signed MaxSim` skip veto (arXiv:2607.05803) and zero-leakage `lb_2852_skips` loader/joiner.
"""

from eigenrhythm.v4.mamex_router import (
    FLATNESS_DYNAMICS_INDEX,
    MAMEX_MODALITY_DIM,
    VOCAL_RATIO_DYNAMICS_INDEX,
    MAMEXModalityRouter,
    MAMEXRouterConfig,
    build_candidate_modality_features,
    build_candidate_modality_features_np,
    build_user_modality_features_np,
)
from eigenrhythm.v4.mima_veto import (
    OAD_FLAG_ABANDONED_90D,
    OAD_FLAG_SHARED_90D,
    OAD_REC_BYTES,
    OAD_REC_DTYPE,
    SKIP_FLAG_DUR_GUARD_120S,
    SKIP_FLAG_DUR_KNOWN,
    SKIP_REC_BYTES,
    SKIP_REC_DTYPE,
    GatedMIMAConfig,
    GatedMIMAMultiInterestResidual,
    LB2852SkipDataset,
    SignedMaxSimVetoConfig,
    SignedMaxSimVetoHead,
    aggregate_catalog_skip_stats,
    compute_audio_spectral_entropy,
    compute_within_proto_cos,
    extract_sinkhorn_prototypes,
    join_lb_skips_to_user_histories,
    load_lb_2852_skips,
    mima_exclusive_assign,
    mima_exclusive_assignment_loss,
)

__all__ = [
    "FLATNESS_DYNAMICS_INDEX",
    "MAMEX_MODALITY_DIM",
    "VOCAL_RATIO_DYNAMICS_INDEX",
    "MAMEXModalityRouter",
    "MAMEXRouterConfig",
    "build_candidate_modality_features",
    "build_candidate_modality_features_np",
    "build_user_modality_features_np",
    "OAD_FLAG_ABANDONED_90D",
    "OAD_FLAG_SHARED_90D",
    "OAD_REC_BYTES",
    "OAD_REC_DTYPE",
    "SKIP_FLAG_DUR_GUARD_120S",
    "SKIP_FLAG_DUR_KNOWN",
    "SKIP_REC_BYTES",
    "SKIP_REC_DTYPE",
    "GatedMIMAConfig",
    "GatedMIMAMultiInterestResidual",
    "LB2852SkipDataset",
    "SignedMaxSimVetoConfig",
    "SignedMaxSimVetoHead",
    "aggregate_catalog_skip_stats",
    "compute_audio_spectral_entropy",
    "compute_within_proto_cos",
    "extract_sinkhorn_prototypes",
    "join_lb_skips_to_user_histories",
    "load_lb_2852_skips",
    "mima_exclusive_assign",
    "mima_exclusive_assignment_loss",
]
