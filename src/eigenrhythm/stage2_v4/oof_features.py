"""Strict artist-disjoint OOF inductive CF & leak-free Stage-2 V4 feature generation.

Eliminates the three root causes of legacy Stage-2 0-play-artist collapse (`-27.3%`):
  1. Strict artist-disjoint K-fold OOF inductive CF projection: fold-`f` tracks are NEVER
     projected with any model that saw ANY track of any artist in fold `f` (verified by
     runtime artist-ID disjointness assertions).
  2. Zero popularity / artist-depth shortcut columns (`art_log_depth`, `art_topk_freq`, etc.
     are explicitly banned and rejected fail-closed at runtime).
  3. SHA-256 Stage-1 fp32 contract fingerprinting (`compute_stage1_fingerprint`) + complete
     stochastic CF-aspect dropout (`apply_cf_feature_dropout`) replacing Stage-1 anchors
     with pure audio during training so Stage-2 cannot memorize `cf_s` shortcuts or learn
     negative weights on pure audio.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import torch

from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.phase8_wave1 import compute_ridge_posterior_std
from eigenrhythm.model.phase8_wave2 import infer_cf_feature_indices
from eigenrhythm.model.unified_v3 import UnifiedV3Config, solve_eb_ridge_weights_fast
from eigenrhythm.taste_xfmr.stage1_contract import compute_stage1_fingerprint

BANNED_LEAK_FEATURE_NAMES: frozenset[str] = frozenset({
    "art_log_depth",
    "art_topk_freq",
    "art_depth",
    "artist_track_count",
    "artist_pop",
    "track_pop",
    "pop_rank",
    "play_count",
    "stage1_rank_pct",
})

STAGE2_V4_FEATURE_NAMES: tuple[str, ...] = (
    # Group A: Stage-1 scale-locked anchors (0..2)
    "stage1_z",
    "stage1_global_z",
    "stage1_gap_top1",
    # Group B: Strict artist-disjoint OOF CF & pure-audio geometry (3..9)
    "oof_cf_ridge_z",
    "pure_audio_ridge_z",
    "local_top3_audio_z",
    "max_hist_cos_z",
    "cand_hubness_csls_z",
    "oof_cf_audio_agree",
    "oof_cf_audio_diff",
    # Group C: Closed-form Bayesian Ridge uncertainty (10..11)
    "post_sigma_z",
    "post_t_stat_z",
    # Group D: Cross-modal vocal completeness / MAMEX interaction (12..13)
    "cand_vocal_act",
    "user_cand_vocal_interact",
    # Group E: Depth-free within-artist competition signals (14..16)
    "within_art_audio_delta",
    "within_art_s1_rank_inv",
    "within_art_aud_rank_inv",
    # Group F: User history summary context (17..19)
    "u_log_len",
    "u_entropy",
    "u_top_art_share",
)

# Resolve CF-dependent columns dynamically via shared `infer_cf_feature_indices` plus
# explicit Stage-2 V4 CF-proxy columns so CF dropout masks every CF signal completely.
_EXTRA_V4_CF_PROXY_NAMES: frozenset[str] = frozenset({
    "within_art_s1_rank_inv",
})


def resolve_v4_cf_feature_indices(feature_names: Sequence[str]) -> tuple[int, ...]:
    """Resolve all CF-dependent and CF-proxy feature indices for stochastic CF dropout."""
    base = set(infer_cf_feature_indices(list(feature_names)))
    for idx, raw_name in enumerate(feature_names):
        name = str(raw_name).strip().lower()
        if name in _EXTRA_V4_CF_PROXY_NAMES:
            base.add(idx)
    return tuple(sorted(base))


STAGE2_V4_CF_FEATURE_INDICES: tuple[int, ...] = resolve_v4_cf_feature_indices(STAGE2_V4_FEATURE_NAMES)


def assert_no_banned_features(feature_names: Sequence[str]) -> None:
    """Fail closed if any banned popularity, depth, or positional-anchor feature is present."""
    bad = [str(n) for n in feature_names if str(n).strip().lower() in BANNED_LEAK_FEATURE_NAMES]
    if bad:
        raise ValueError(f"FAIL-CLOSED: banned popularity/depth shortcut features detected: {bad}")


def _assert_finite_array(arr: np.ndarray, *, label: str) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
        raise ValueError(f"FAIL-CLOSED: non-finite values in '{label}'")
    return a


def _safe_l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    if xf.size == 0:
        return np.zeros(0, dtype=np.float32)
    sd = float(xf.std())
    if not math.isfinite(sd) or sd <= 1e-8:
        return np.zeros(xf.shape, dtype=np.float32)
    return ((xf - float(xf.mean())) / (sd + 1e-6)).astype(np.float32)


@dataclass(frozen=True)
class OOFArtistSplit:
    """Deterministic artist-disjoint K-fold split over a track catalog."""

    n_folds: int
    track_fold: np.ndarray  # (N,) int32 in [0, n_folds)
    artist_to_fold: dict[int, int]

    def verify_artist_disjointness(self, track_artist_id: np.ndarray) -> dict[str, int]:
        """Runtime contract assertion: every canonical artist (>= 0) maps to strictly one fold."""
        arts = np.asarray(track_artist_id, dtype=np.int64)
        if arts.ndim != 1 or len(arts) != len(self.track_fold):
            raise ValueError(
                f"FAIL-CLOSED: track_artist_id length ({len(arts)}) != track_fold ({len(self.track_fold)})"
            )
        if self.n_folds < 2:
            raise ValueError(f"FAIL-CLOSED: n_folds must be >= 2, got {self.n_folds}")
        if np.any((self.track_fold < 0) | (self.track_fold >= self.n_folds)):
            raise ValueError("FAIL-CLOSED: track_fold contains out-of-range fold indices")

        fold_artist_sets: list[set[int]] = [set() for _ in range(self.n_folds)]
        for a, f in zip(arts.tolist(), self.track_fold.tolist()):
            if a < 0:
                continue
            expected_f = self.artist_to_fold.get(a)
            if expected_f is None or expected_f != f:
                raise ValueError(
                    f"FAIL-CLOSED: artist {a} assigned to fold {f} != recorded fold {expected_f}"
                )
            fold_artist_sets[f].add(a)

        for i in range(self.n_folds):
            for j in range(i + 1, self.n_folds):
                overlap = fold_artist_sets[i] & fold_artist_sets[j]
                if overlap:
                    raise ValueError(
                        f"FAIL-CLOSED: artist leakage across folds {i} and {j}: {len(overlap)} shared artists"
                    )
        return {
            "n_tracks": int(len(arts)),
            "n_folds": int(self.n_folds),
            "n_canonical_artists": int(sum(len(s) for s in fold_artist_sets)),
            "cross_fold_artist_overlaps": 0,
        }


def make_artist_disjoint_folds(
    track_artist_id: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 2026,
) -> OOFArtistSplit:
    """Assign tracks to `n_folds` balanced folds with strict artist-ID disjointness.

    All tracks of any canonical artist (`artist_id >= 0`) are placed in the exact same fold.
    Negative sentinel artist IDs (`< 0`, unknown artist) are never merged and are distributed
    individually across folds.
    """
    arts = np.asarray(track_artist_id, dtype=np.int64)
    if arts.ndim != 1 or len(arts) == 0:
        raise ValueError("FAIL-CLOSED: track_artist_id must be a non-empty 1D array")
    k_folds = int(n_folds)
    if k_folds < 2:
        raise ValueError(f"FAIL-CLOSED: n_folds must be >= 2, got {k_folds}")

    valid_mask = arts >= 0
    unique_arts, counts = np.unique(arts[valid_mask], return_counts=True)
    if len(unique_arts) < k_folds:
        raise ValueError(
            f"FAIL-CLOSED: need at least {k_folds} unique canonical artists for {k_folds}-fold OOF, "
            f"got {len(unique_arts)}"
        )

    rng = np.random.default_rng(int(seed))
    tie_noise = rng.random(len(unique_arts))
    # Largest-first bin packing with seeded tie-breaking yields tightly balanced track counts per fold
    order = np.lexsort((tie_noise, -counts))
    fold_loads = np.zeros(k_folds, dtype=np.int64)
    artist_to_fold: dict[int, int] = {}
    for idx in order.tolist():
        a_id = int(unique_arts[idx])
        c_a = int(counts[idx])
        target_f = int(np.argmin(fold_loads))
        artist_to_fold[a_id] = target_f
        fold_loads[target_f] += c_a

    track_fold = np.empty(len(arts), dtype=np.int32)
    for ti, a_id in enumerate(arts.tolist()):
        if a_id >= 0:
            track_fold[ti] = artist_to_fold[a_id]
        else:
            target_f = int(np.argmin(fold_loads))
            track_fold[ti] = target_f
            fold_loads[target_f] += 1

    split = OOFArtistSplit(n_folds=k_folds, track_fold=track_fold, artist_to_fold=artist_to_fold)
    split.verify_artist_disjointness(arts)
    return split


@dataclass(frozen=True)
class InductiveRidgeCFProjector:
    """Closed-form linear Ridge audio -> CF projector fit strictly on train-fold artists."""

    weight: np.ndarray  # (D_in, D_out) float32
    x_mean: np.ndarray  # (D_in,) float32
    y_mean: np.ndarray  # (D_out,) float32
    lam: float
    n_train_tracks: int

    def predict(self, audio_emb: np.ndarray, *, l2_norm: bool = True) -> np.ndarray:
        X = _assert_finite_array(np.asarray(audio_emb, dtype=np.float32), label="audio_emb")
        if X.ndim != 2 or X.shape[1] != self.weight.shape[0]:
            raise ValueError(
                f"FAIL-CLOSED: audio_emb shape {X.shape} incompatible with projector ({self.weight.shape[0]}, ...)"
            )
        pred = (X - self.x_mean[None, :]) @ self.weight + self.y_mean[None, :]
        _assert_finite_array(pred, label="predicted_cf_emb")
        return _safe_l2_normalize(pred) if l2_norm else pred.astype(np.float32)


def fit_inductive_ridge_cf_projector(
    audio_emb: np.ndarray,
    cf_target: np.ndarray,
    allow_mask: np.ndarray,
    *,
    lam: float = 5.0,
) -> InductiveRidgeCFProjector:
    """Fit an inductive Ridge audio-to-CF map STRICTLY on `allow_mask == True` rows.

    Perturbing `audio_emb[~allow_mask]` or `cf_target[~allow_mask]` produces exact `0.0` change
    in the returned projector weights and means.
    """
    X_all = np.asarray(audio_emb, dtype=np.float64)
    Y_all = np.asarray(cf_target, dtype=np.float64)
    am = np.asarray(allow_mask, dtype=bool)
    if X_all.ndim != 2 or Y_all.ndim != 2:
        raise ValueError(f"FAIL-CLOSED: expected 2D audio_emb/cf_target, got {X_all.shape} / {Y_all.shape}")
    if X_all.shape[0] != Y_all.shape[0] or am.shape != (X_all.shape[0],):
        raise ValueError("FAIL-CLOSED: mismatched row counts across audio_emb, cf_target, and allow_mask")
    if not np.any(am):
        raise ValueError("FAIL-CLOSED: allow_mask has zero training rows")
    if not math.isfinite(float(lam)) or float(lam) <= 0.0:
        raise ValueError(f"FAIL-CLOSED: lam must be finite and > 0, got {lam}")

    # Slice strictly to `am` BEFORE any finite check or statistic so held-out data is never read.
    X_tr = _assert_finite_array(X_all[am], label="audio_emb[allow_mask]")
    Y_tr = _assert_finite_array(Y_all[am], label="cf_target[allow_mask]")
    n_tr, d_in = X_tr.shape

    x_mu = X_tr.mean(axis=0)
    y_mu = Y_tr.mean(axis=0)
    Xc = X_tr - x_mu[None, :]
    Yc = Y_tr - y_mu[None, :]

    # SPD Cholesky solve: (Xc^T Xc + lam * n_tr_scale * I) W = Xc^T Yc
    # Scale ridge gently with mean diagonal energy for dimension/sample stability.
    mean_diag = float(np.mean(np.sum(Xc * Xc, axis=0))) if d_in > 0 else 1.0
    reg = float(lam) * max(mean_diag / max(float(d_in), 1.0), 1.0)
    gram = Xc.T @ Xc
    gram.flat[:: d_in + 1] += reg
    rhs = Xc.T @ Yc
    c_fac, low = scipy.linalg.cho_factor(gram, overwrite_a=True, check_finite=False)
    W = scipy.linalg.cho_solve((c_fac, low), rhs, check_finite=False)
    _assert_finite_array(W, label="inductive_cf_projector_W")

    return InductiveRidgeCFProjector(
        weight=W.astype(np.float32),
        x_mean=x_mu.astype(np.float32),
        y_mean=y_mu.astype(np.float32),
        lam=float(lam),
        n_train_tracks=int(n_tr),
    )


def build_oof_inductive_cf_embeddings(
    audio_emb: np.ndarray,
    cf_target: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    folds: OOFArtistSplit | None = None,
    n_folds: int = 5,
    lam: float = 5.0,
    seed: int = 2026,
    eval_holdout_mask: np.ndarray | None = None,
    l2_norm: bool = True,
) -> tuple[np.ndarray, OOFArtistSplit, dict[str, Any]]:
    """Generate strictly artist-disjoint OOF inductive CF embeddings `(N, D_cf)` float32.

    For every fold `f`, the projector predicting tracks in fold `f` is fit ONLY on tracks
    where `(track_fold != f)` (and `~eval_holdout_mask` if provided). Runtime assertions
    verify zero canonical-artist overlap between every fold's train and prediction sets.
    If `eval_holdout_mask` is supplied, tracks in `eval_holdout_mask` are NEVER used to fit
    ANY fold projector and are predicted using the full non-held-out inductive projector.
    """
    X = np.asarray(audio_emb, dtype=np.float32)
    Y = np.asarray(cf_target, dtype=np.float32)
    arts = np.asarray(track_artist_id, dtype=np.int64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or len(arts) != X.shape[0]:
        raise ValueError("FAIL-CLOSED: shape mismatch across audio_emb, cf_target, and track_artist_id")

    N, D_cf = Y.shape
    split = folds if folds is not None else make_artist_disjoint_folds(arts, n_folds=n_folds, seed=seed)
    split_stats = split.verify_artist_disjointness(arts)

    if eval_holdout_mask is not None:
        held = np.asarray(eval_holdout_mask, dtype=bool)
        if held.shape != (N,):
            raise ValueError(f"FAIL-CLOSED: eval_holdout_mask shape {held.shape} != ({N},)")
        # Expand holdout to complete artist closure so no sibling track of a held artist leaks in!
        held_arts = {int(a) for a in arts[held].tolist() if a >= 0}
        if held_arts:
            held = held | np.isin(arts, np.fromiter(held_arts, dtype=np.int64, count=len(held_arts)))
    else:
        held = np.zeros(N, dtype=bool)

    oof = np.zeros((N, D_cf), dtype=np.float32)
    fold_train_counts: list[int] = []
    for f in range(split.n_folds):
        val_mask = (split.track_fold == f) & (~held)
        if not np.any(val_mask):
            fold_train_counts.append(0)
            continue
        train_mask = (split.track_fold != f) & (~held)
        if not np.any(train_mask):
            raise ValueError(f"FAIL-CLOSED: fold {f} has zero eligible training tracks")
        tr_arts = {int(a) for a in arts[train_mask].tolist() if a >= 0}
        va_arts = {int(a) for a in arts[val_mask].tolist() if a >= 0}
        if not tr_arts.isdisjoint(va_arts):
            raise ValueError(
                f"FAIL-CLOSED: artist leakage inside fold {f}: {len(tr_arts & va_arts)} shared artists"
            )
        proj = fit_inductive_ridge_cf_projector(X, Y, train_mask, lam=lam)
        oof[val_mask] = proj.predict(X[val_mask], l2_norm=l2_norm)
        fold_train_counts.append(int(train_mask.sum()))

    if np.any(held):
        train_all = ~held
        if not np.any(train_all):
            raise ValueError("FAIL-CLOSED: eval_holdout_mask excludes 100% of catalog tracks")
        tr_arts = {int(a) for a in arts[train_all].tolist() if a >= 0}
        he_arts = {int(a) for a in arts[held].tolist() if a >= 0}
        if not tr_arts.isdisjoint(he_arts):
            raise ValueError("FAIL-CLOSED: artist leakage between train catalog and eval_holdout_mask")
        proj_held = fit_inductive_ridge_cf_projector(X, Y, train_all, lam=lam)
        oof[held] = proj_held.predict(X[held], l2_norm=l2_norm)

    _assert_finite_array(oof, label="oof_inductive_cf_embeddings")
    meta = {
        **split_stats,
        "lam": float(lam),
        "n_eval_holdout_tracks": int(held.sum()),
        "fold_train_counts": fold_train_counts,
        "artist_disjoint_verified": True,
    }
    return oof, split, meta


@dataclass(frozen=True)
class Stage2V4FeatureConfig:
    """Configuration for leak-free Stage-2 V4 candidate feature construction."""

    eb_mix: float = 0.0
    lam: float = 10.0
    bg: float = 3.0
    csls_k: int = 10
    csls_alpha: float = 0.22
    require_unseen_artist_candidates: bool = False
    stage1_contract_name: str = "stage2_v4_oof"


def _compute_csls_hubness_fast(
    emb: np.ndarray,
    *,
    k: int = 10,
    allow_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-track mean top-k cosine hubness `r_k(x)` in O(N * N_ref) batched matmuls.

    When `allow_mask` is provided, restricts the neighbor gallery STRICTLY to `emb[allow_mask]`
    (zero leakage from held-out tracks into catalog hubness scores!).
    """
    E = _safe_l2_normalize(np.asarray(emb, dtype=np.float32))
    N = E.shape[0]
    if N <= 1:
        return np.zeros(N, dtype=np.float32)

    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (N,):
            raise ValueError(f"FAIL-CLOSED: allow_mask shape {am.shape} != ({N},)")
        allow_idx = np.flatnonzero(am)
        n_ref = int(allow_idx.size)
        if n_ref <= 1:
            return np.zeros(N, dtype=np.float32)
        E_ref = E[allow_idx]
        pos_in_ref = np.full(N, -1, dtype=np.int64)
        pos_in_ref[allow_idx] = np.arange(n_ref, dtype=np.int64)
        kk = min(max(int(k), 1), n_ref - 1)
        out = np.empty(N, dtype=np.float32)
        Et = E_ref.T
        for i0 in range(0, N, 1024):
            i1 = min(N, i0 + 1024)
            sim = E[i0:i1] @ Et
            ref_cols = pos_in_ref[i0:i1]
            has_self = ref_cols >= 0
            if np.any(has_self):
                sim[np.flatnonzero(has_self), ref_cols[has_self]] = -2.0
            part = np.partition(sim, -kk, axis=1)[:, -kk:]
            out[i0:i1] = part.mean(axis=1)
        return out

    kk = min(max(int(k), 1), N - 1)
    out = np.empty(N, dtype=np.float32)
    Et = E.T
    for i0 in range(0, N, 1024):
        i1 = min(N, i0 + 1024)
        sim = E[i0:i1] @ Et
        rows = np.arange(i1 - i0)
        sim[rows, rows + i0] = -2.0
        part = np.partition(sim, -kk, axis=1)[:, -kk:]
        out[i0:i1] = part.mean(axis=1)
    return out


def _within_artist_rank_inv(scores: np.ndarray, c_arts: np.ndarray) -> np.ndarray:
    """Compute `1 / (1 + rank_within_artist)` ordered descending by `scores` (deterministic)."""
    k_act = len(scores)
    if k_act == 0:
        return np.zeros(0, dtype=np.float32)
    order = np.argsort(-scores, kind="mergesort")
    s_arts = c_arts[order]
    counts: dict[int, int] = {}
    out = np.empty(k_act, dtype=np.float32)
    for pos, a in zip(order.tolist(), s_arts.tolist()):
        if a < 0:
            out[pos] = 1.0
            continue
        r = counts.get(a, 0)
        out[pos] = 1.0 / float(1 + r)
        counts[a] = r + 1
    return out


def build_oof_stage2_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    base_stage1_scores: np.ndarray,
    *,
    oof_cf_emb: np.ndarray,
    pure_audio_emb: np.ndarray,
    track_artist_id: np.ndarray,
    allow_mask: np.ndarray | None = None,
    vocal_activity: np.ndarray | None = None,
    post_sigma: np.ndarray | None = None,
    v3_cfg: UnifiedV3Config | None = None,
    cfg: Stage2V4FeatureConfig | None = None,
    stage1_config_dict: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Build leak-free `(U, K, 20)` Stage-2 V4 features with SHA-256 Stage-1 contract.

    Runtime invariants enforced (fail-closed):
      - All input embeddings and Stage-1 scores must be finite.
      - Zero banned popularity/depth shortcut columns.
      - Candidate indices per user are verified disjoint from that user's own `train_items`
        (and from seen training artists when `cfg.require_unseen_artist_candidates=True`).
      - Stage-1 fp32 SHA-256 fingerprint is computed via shared `compute_stage1_fingerprint`.
    """
    fcfg = cfg or Stage2V4FeatureConfig()
    f_names = list(STAGE2_V4_FEATURE_NAMES)
    assert_no_banned_features(f_names)

    E_cf = _safe_l2_normalize(_assert_finite_array(np.asarray(oof_cf_emb, dtype=np.float32), label="oof_cf_emb"))
    E_aud = _safe_l2_normalize(_assert_finite_array(np.asarray(pure_audio_emb, dtype=np.float32), label="pure_audio_emb"))
    S1 = _assert_finite_array(np.asarray(base_stage1_scores, dtype=np.float32), label="base_stage1_scores")
    arts = np.asarray(track_artist_id, dtype=np.int64)

    U = len(user_items)
    N = E_aud.shape[0]
    if E_cf.shape[0] != N or len(arts) != N:
        raise ValueError("FAIL-CLOSED: catalog size mismatch across oof_cf_emb, pure_audio_emb, track_artist_id")
    if S1.shape != (U, N):
        raise ValueError(f"FAIL-CLOSED: base_stage1_scores shape {S1.shape} != ({U}, {N})")
    if len(cand_indices_per_user) != U:
        raise ValueError("FAIL-CLOSED: cand_indices_per_user length != number of users")

    # Verify strict train-candidate disjointness for every user
    for ui, ((tr_idxs, _), cands) in enumerate(zip(user_items, cand_indices_per_user)):
        tr_arr = np.asarray(tr_idxs, dtype=np.int64)
        c_arr = np.asarray(cands, dtype=np.int64)
        if c_arr.size > 0 and (int(c_arr.min()) < 0 or int(c_arr.max()) >= N):
            raise ValueError(f"FAIL-CLOSED: user {ui} has out-of-range candidate track index")
        tr_set = set(tr_arr.tolist())
        if tr_set & set(c_arr.tolist()):
            raise ValueError(f"FAIL-CLOSED: user {ui} candidate pool overlaps own history train_items")
        if fcfg.require_unseen_artist_candidates and len(tr_arr) > 0 and len(c_arr) > 0:
            seen_a = {int(a) for a in arts[tr_arr].tolist() if a >= 0}
            cand_a = {int(a) for a in arts[c_arr].tolist() if a >= 0}
            if seen_a & cand_a:
                raise ValueError(f"FAIL-CLOSED: user {ui} candidate pool contains seen training artist(s)")

    K = max((len(c) for c in cand_indices_per_user), default=0)
    F_dim = len(f_names)
    feats = np.zeros((U, K, F_dim), dtype=np.float32)
    cand_arts = np.full((U, K), -1, dtype=np.int64)
    pure_aud_mat = np.zeros((U, K), dtype=np.float32)

    s1_cfg_map = dict(stage1_config_dict) if stage1_config_dict is not None else {
        "contract": fcfg.stage1_contract_name,
        "lam": fcfg.lam,
        "bg": fcfg.bg,
        "eb_mix": fcfg.eb_mix,
    }
    score_sha, cfg_sha = compute_stage1_fingerprint(S1, s1_cfg_map)
    if U == 0 or K == 0:
        return feats, cand_arts, pure_aud_mat, f_names, {
            "score_sha256": score_sha,
            "config_sha256": cfg_sha,
            "cf_feature_indices": list(STAGE2_V4_CF_FEATURE_INDICES),
        }

    # Shared closed-form EB-Ridge solvers (single source of truth from unified_v3.py)
    am: np.ndarray | None = None
    bg_gram_cf: np.ndarray | None = None
    bg_gram_aud: np.ndarray | None = None
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (N,) or int(am.sum()) < 2:
            raise ValueError(f"FAIL-CLOSED: invalid allow_mask shape={am.shape} active={int(am.sum())} for N={N}")
        E_cf_am = E_cf[am].astype(np.float64, copy=False)
        E_aud_am = E_aud[am].astype(np.float64, copy=False)
        bg_gram_cf = ((E_cf_am.T @ E_cf_am) / float(E_cf_am.shape[0])).astype(np.float32)
        bg_gram_aud = ((E_aud_am.T @ E_aud_am) / float(E_aud_am.shape[0])).astype(np.float32)

    W_cf = solve_eb_ridge_weights_fast(
        E_cf, user_items, arts, eb_mix=fcfg.eb_mix, lam=fcfg.lam, bg=fcfg.bg, v3_cfg=v3_cfg, bg_gram=bg_gram_cf,
    )
    W_aud = solve_eb_ridge_weights_fast(
        E_aud, user_items, arts, eb_mix=fcfg.eb_mix, lam=fcfg.lam, bg=fcfg.bg, v3_cfg=v3_cfg, bg_gram=bg_gram_aud,
    )
    if post_sigma is None:
        sigma_mat = compute_ridge_posterior_std(
            E_aud,
            user_items,
            cand_indices_per_user,
            arts,
            eb_mix=fcfg.eb_mix,
            lam=fcfg.lam,
            bg=fcfg.bg,
            v3_cfg=v3_cfg,
            bg_gram=bg_gram_aud,
        )
    else:
        sigma_mat = _assert_finite_array(np.asarray(post_sigma, dtype=np.float32), label="post_sigma")
        if sigma_mat.shape != (U, K):
            raise ValueError(f"FAIL-CLOSED: post_sigma shape {sigma_mat.shape} != ({U}, {K})")

    if am is not None:
        s1_am = S1[:, am].astype(np.float64, copy=False)
        s1_mu = s1_am.mean(axis=1, keepdims=True)
        s1_sd = np.maximum(s1_am.std(axis=1, keepdims=True), 1e-6)
        S1_gz = ((S1.astype(np.float64, copy=False) - s1_mu) / s1_sd).astype(np.float32)
    else:
        S1_gz = zscore_rows(S1)
    r_hub_aud = _compute_csls_hubness_fast(E_aud, k=fcfg.csls_k, allow_mask=am)
    voc = (
        np.clip(_assert_finite_array(np.asarray(vocal_activity, dtype=np.float32), label="vocal_activity"), 0.0, 1.0)
        if vocal_activity is not None
        else np.zeros(N, dtype=np.float32)
    )
    if voc.shape != (N,):
        raise ValueError(f"FAIL-CLOSED: vocal_activity shape {voc.shape} != ({N},)")

    for ui in range(U):
        tr_idxs_raw, y_raw = user_items[ui]
        cands = np.asarray(cand_indices_per_user[ui], dtype=np.int64)
        L = len(tr_idxs_raw)
        k_act = len(cands)
        if L == 0 or k_act == 0:
            continue
        tr_idxs = np.asarray(tr_idxs_raw, dtype=np.int64)
        w = np.maximum(np.asarray(y_raw, dtype=np.float32), 1e-4)
        wn = w / float(w.sum() + 1e-8)

        c_arts = arts[cands]
        cand_arts[ui, :k_act] = c_arts

        Ec_cf = E_cf[cands]
        Ec_aud = E_aud[cands]
        Xh_aud = E_aud[tr_idxs]

        # User history summary statistics (purely inductive from audio + history counts)
        u_mean = Xh_aud.mean(axis=0)
        u_mean = u_mean / float(np.linalg.norm(u_mean) + 1e-8)
        u_ent = float(np.clip(1.0 - float(np.mean(Xh_aud @ u_mean)), 0.0, 2.0))
        u_llen = float(math.log1p(L))
        _, u_acnt = np.unique(arts[tr_idxs], return_counts=True)
        u_top_share = float(u_acnt.max() / max(L, 1))
        u_voc = float(np.dot(wn, voc[tr_idxs]))

        # Group A: Stage-1 anchors
        s1_raw = S1[ui, cands]
        f_s1_z = _zscore_1d(s1_raw)
        f_s1_gz = S1_gz[ui, cands].astype(np.float32)
        f_s1_gap = (f_s1_gz - float(f_s1_gz.max())).astype(np.float32)

        # Group B: OOF CF & Pure Audio geometry
        raw_cf = (Ec_cf @ W_cf[ui]).astype(np.float32)
        raw_aud = (Ec_aud @ W_aud[ui]).astype(np.float32)
        f_cf_z = _zscore_1d(raw_cf)
        f_aud_z = _zscore_1d(raw_aud)
        pure_aud_mat[ui, :k_act] = f_aud_z

        sim_aud = Ec_aud @ Xh_aud.T  # (k_act, L)
        k3 = min(3, L)
        if k3 >= L:
            loc3 = sim_aud.mean(axis=1)
        else:
            loc3 = np.partition(sim_aud, -k3, axis=1)[:, -k3:].mean(axis=1)
        f_loc3_z = _zscore_1d(loc3)
        f_max_cos_z = _zscore_1d(sim_aud.max(axis=1))
        f_hub_z = _zscore_1d(r_hub_aud[cands])
        f_agree = (f_cf_z * f_aud_z).astype(np.float32)
        f_diff = (f_cf_z - f_aud_z).astype(np.float32)

        # Group C: Posterior uncertainty (exact closed-form Ridge predictive std + t-stat)
        sig_u = np.maximum(sigma_mat[ui, :k_act], 1e-4)
        f_sig_z = _zscore_1d(sig_u)
        t_u = raw_aud / np.sqrt(0.05 + sig_u * sig_u)
        f_t_z = _zscore_1d(t_u)

        # Group D: Cross-modal vocal completeness / MAMEX interaction
        f_cand_voc = voc[cands].astype(np.float32)
        f_voc_inter = (u_voc * f_cand_voc).astype(np.float32)

        # Group E: Depth-free within-artist competition signals
        f_within_aud_delta = np.zeros(k_act, dtype=np.float32)
        valid_a = c_arts >= 0
        if np.any(valid_a):
            uniq_ca, inv_ca, cnt_ca = np.unique(c_arts[valid_a], return_inverse=True, return_counts=True)
            sum_ca = np.bincount(inv_ca, weights=f_aud_z[valid_a], minlength=len(uniq_ca))
            mean_ca = (sum_ca / np.maximum(cnt_ca, 1))[inv_ca]
            f_within_aud_delta[valid_a] = (f_aud_z[valid_a] - mean_ca).astype(np.float32)

        f_within_s1_rank = _within_artist_rank_inv(s1_raw, c_arts)
        f_within_aud_rank = _within_artist_rank_inv(raw_aud, c_arts)

        # Group F: User context
        f_llen = np.full(k_act, u_llen, dtype=np.float32)
        f_ent = np.full(k_act, u_ent, dtype=np.float32)
        f_tsh = np.full(k_act, u_top_share, dtype=np.float32)

        cols = [
            f_s1_z, f_s1_gz, f_s1_gap,
            f_cf_z, f_aud_z, f_loc3_z, f_max_cos_z, f_hub_z, f_agree, f_diff,
            f_sig_z, f_t_z,
            f_cand_voc, f_voc_inter,
            f_within_aud_delta, f_within_s1_rank, f_within_aud_rank,
            f_llen, f_ent, f_tsh,
        ]
        feats[ui, :k_act, :] = np.stack(cols, axis=1)

    _assert_finite_array(feats, label="stage2_v4_features")
    meta = {
        "score_sha256": score_sha,
        "config_sha256": cfg_sha,
        "cf_feature_indices": list(STAGE2_V4_CF_FEATURE_INDICES),
        "n_users": int(U),
        "top_k": int(K),
        "n_features": int(F_dim),
    }
    return feats, cand_arts, pure_aud_mat, f_names, meta


def apply_cf_feature_dropout(
    x: torch.Tensor,
    pure_audio: torch.Tensor | None,
    *,
    cf_feature_indices: Sequence[int] = STAGE2_V4_CF_FEATURE_INDICES,
    drop_prob: float = 0.35,
    stage1_anchor_indices: tuple[int, int, int] = (0, 1, 2),
    drop_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply user-level stochastic CF-aspect dropout to `(B, K, F)` Stage-2 feature tensors.

    For dropped users, zeroes ALL CF and CF-proxy columns and replaces Stage-1 anchor
    columns `(stage1_z, stage1_global_z, stage1_gap_top1)` with pure-audio equivalents so
    the reranker generalizes strictly to 0-play unseen artists without subtracting audio.

    Returns `(x_out, dropped_user_mask (B,) bool)`.
    """
    if x.ndim != 3:
        raise ValueError(f"FAIL-CLOSED: expected 3D (B, K, F) tensor, got {tuple(x.shape)}")
    B, _K, F_dim = x.shape
    if drop_mask is not None:
        drop_u = drop_mask.to(device=x.device, dtype=torch.bool)
        if drop_u.shape != (B,):
            raise ValueError(f"FAIL-CLOSED: drop_mask shape {tuple(drop_u.shape)} != ({B},)")
    else:
        p = float(drop_prob)
        if p <= 0.0:
            return x, torch.zeros(B, dtype=torch.bool, device=x.device)
        if p >= 1.0:
            drop_u = torch.ones(B, dtype=torch.bool, device=x.device)
        else:
            drop_u = torch.rand(B, device=x.device, generator=generator) < p

    if not drop_u.any():
        return x, drop_u

    out = x.clone()
    valid_cf = [int(i) for i in cf_feature_indices if 0 <= int(i) < F_dim]
    if valid_cf:
        cf_idx_t = torch.tensor(valid_cf, dtype=torch.long, device=x.device)
        keep = (~drop_u).view(-1, 1, 1).to(out.dtype)
        out[:, :, cf_idx_t] = out[:, :, cf_idx_t] * keep

    if pure_audio is not None:
        pa_d = pure_audio[drop_u].to(device=x.device, dtype=out.dtype)
        s1_z_idx, s1_gz_idx, s1_gap_idx = stage1_anchor_indices
        if 0 <= s1_z_idx < F_dim:
            out[drop_u, :, s1_z_idx] = pa_d
        if 0 <= s1_gz_idx < F_dim:
            out[drop_u, :, s1_gz_idx] = pa_d
        if 0 <= s1_gap_idx < F_dim:
            out[drop_u, :, s1_gap_idx] = pa_d - pa_d.max(dim=1, keepdim=True).values

    return out, drop_u
