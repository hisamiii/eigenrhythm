"""EigenRhythm V4 Frontier Research Modules (Experiments 5 & 7).

Contains standalone, zero-leakage V4 building blocks isolated under `src/eigenrhythm/v4/`:
  - `bayes_cal`: Closed-form Cholesky Bayesian Ridge predictive variance & probit calibration (Exp 7a).
  - `profile2metric`: Permutation-invariant Set-Transformer hypernetwork for per-user Ridge metrics (Exp 7b).
  - `songformer_aggnet`: Full-song `S_max=16` decoupled `z_core + beta(W)*z_arc` aggregator & losses (Exp 5).
"""

from __future__ import annotations

from eigenrhythm.v4.bayes_cal import (
    BayesCalConfig,
    BayesRidgeResult,
    apply_bayes_cal,
    bayesian_ridge_score_and_variance,
    build_user_ridge_system,
    cholesky_predictive_variance,
    estimate_user_noise_variance,
    fit_bayes_cal_hyperparams,
    fuse_multiview_bayes_cal,
)
from eigenrhythm.v4.profile2metric import (
    Profile2MetricConfig,
    Profile2MetricHypernet,
    Profile2MetricOutput,
    UserHistoryStats,
    compute_user_history_stats,
    solve_drift_gated_kra_ridge,
    solve_profile2metric_ridge,
)
from eigenrhythm.v4.songformer_aggnet import (
    SongFormerAggNetV4,
    SongFormerAggNetV4Config,
    SongFormerV4LossOutput,
    compute_chunk_spread,
    compute_dino_core_parity_loss,
    compute_intra_track_spread_loss,
    compute_mmd_duration_invariance_loss,
    compute_section_boundary_loss,
    compute_songformer_v4_loss,
)

__all__ = [
    "BayesCalConfig",
    "BayesRidgeResult",
    "Profile2MetricConfig",
    "Profile2MetricHypernet",
    "Profile2MetricOutput",
    "SongFormerAggNetV4",
    "SongFormerAggNetV4Config",
    "SongFormerV4LossOutput",
    "UserHistoryStats",
    "apply_bayes_cal",
    "bayesian_ridge_score_and_variance",
    "build_user_ridge_system",
    "cholesky_predictive_variance",
    "compute_chunk_spread",
    "compute_dino_core_parity_loss",
    "compute_intra_track_spread_loss",
    "compute_mmd_duration_invariance_loss",
    "compute_section_boundary_loss",
    "compute_songformer_v4_loss",
    "compute_user_history_stats",
    "estimate_user_noise_variance",
    "fit_bayes_cal_hyperparams",
    "fuse_multiview_bayes_cal",
    "solve_drift_gated_kra_ridge",
    "solve_profile2metric_ridge",
]
