"""EigenRhythm V4 modular frontier ML components (isolated to prevent merge conflicts)."""

from eigenrhythm.v4.semco_loss import (
    SEMCoContrastiveLoss,
    SEMCoLossConfig,
    SEMCoLossOutput,
    build_same_artist_false_neg_mask,
    compute_per_positive_hard_neg_loss,
    compute_pre_l2_norm_var_loss,
    entmax15,
    entmax_alpha,
    entmax_bisect,
    entmax_fenchel_young_loss,
    verify_semco_batch_zero_leakage,
)

__all__ = [
    "SEMCoContrastiveLoss",
    "SEMCoLossConfig",
    "SEMCoLossOutput",
    "build_same_artist_false_neg_mask",
    "compute_per_positive_hard_neg_loss",
    "compute_pre_l2_norm_var_loss",
    "entmax15",
    "entmax_alpha",
    "entmax_bisect",
    "entmax_fenchel_young_loss",
    "verify_semco_batch_zero_leakage",
]
