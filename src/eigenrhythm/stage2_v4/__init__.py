"""Stage-2 V4: Zero-Leakage OOF SetRank Verifier, Cap-2 Reranker & Bi-Level Ridge Calibration.

Clean, standalone post-v3 Stage-2 modules implementing the #1 highest-headroom v4 breakthrough
from `docs/V4_FRONTIER_RESEARCH.md` (zero overlap with `encoder_v3/` or `audio_hstu/`):
  - `oof_features.py`: Strict artist-disjoint OOF inductive CF & leak-free Stage-2 features.
  - `setrank_model.py`: Permutation-equivariant cross-candidate SetRank verifier + cap-feasible
    listwise/DRPO loss + stochastic CF-aspect dropout + `RankerPlugin` adapter.
  - `cap_aware_rerank.py`: Artist-cap-aware (`cap=2`) within-artist pair refinement + soft-cap2
    diminishing-return slate reranking + cap-feasible evaluation diagnostics.
  - `posterior_calib.py`: Closed-form Bi-Level Full-Catalog-Gram Ridge posterior variance
    (`BayesCal`) and inductive cross-user probability calibration fixing the 7.6x
    `light_25_40` vs `heavy_201p` calibration inversion.
"""

from eigenrhythm.stage2_v4.cap_aware_rerank import (
    CapAwareRerankConfig,
    compare_against_greedy_cap2,
    compute_cap_aware_metrics,
    rerank_cap_aware_batch,
    rerank_cap_aware_single,
)
from eigenrhythm.stage2_v4.oof_features import (
    BANNED_LEAK_FEATURE_NAMES,
    STAGE2_V4_CF_FEATURE_INDICES,
    STAGE2_V4_FEATURE_NAMES,
    OOFArtistSplit,
    Stage2V4FeatureConfig,
    apply_cf_feature_dropout,
    assert_no_banned_features,
    build_oof_inductive_cf_embeddings,
    build_oof_stage2_features,
    fit_inductive_ridge_cf_projector,
    make_artist_disjoint_folds,
)
from eigenrhythm.stage2_v4.posterior_calib import (
    BiLevelRidgeConfig,
    InductivePosteriorCalibrator,
    bayescal_probit_scores,
    evaluate_cross_user_calibration,
    solve_bilevel_ridge_with_posterior,
    solve_multiaspect_bilevel_ridge,
)
from eigenrhythm.stage2_v4.setrank_model import (
    Stage2V4Plugin,
    Stage2V4TrainConfig,
    V4SetRankVerifier,
    drpo_smooth_ndcg_loss,
    predict_v4_setrank,
    train_v4_setrank_verifier,
    v4_cap_feasible_listwise_loss,
)

__all__ = [
    "BANNED_LEAK_FEATURE_NAMES",
    "BiLevelRidgeConfig",
    "CapAwareRerankConfig",
    "InductivePosteriorCalibrator",
    "OOFArtistSplit",
    "STAGE2_V4_CF_FEATURE_INDICES",
    "STAGE2_V4_FEATURE_NAMES",
    "Stage2V4FeatureConfig",
    "Stage2V4Plugin",
    "Stage2V4TrainConfig",
    "V4SetRankVerifier",
    "apply_cf_feature_dropout",
    "assert_no_banned_features",
    "bayescal_probit_scores",
    "build_oof_inductive_cf_embeddings",
    "build_oof_stage2_features",
    "compare_against_greedy_cap2",
    "compute_cap_aware_metrics",
    "drpo_smooth_ndcg_loss",
    "evaluate_cross_user_calibration",
    "fit_inductive_ridge_cf_projector",
    "make_artist_disjoint_folds",
    "predict_v4_setrank",
    "rerank_cap_aware_batch",
    "rerank_cap_aware_single",
    "solve_bilevel_ridge_with_posterior",
    "solve_multiaspect_bilevel_ridge",
    "train_v4_setrank_verifier",
    "v4_cap_feasible_listwise_loss",
]
