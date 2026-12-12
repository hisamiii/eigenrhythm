"""Zero-extraction-cost universal intra-track dynamicity features (Step-3 upgrade).

Computed directly from already-extracted v2 arrays (`omar_temporal.npy`, `omar_stems.npy`,
`stem_active.npy`, `dynamics.npy`) with ZERO additional audio decoding or GPU passes:

  [0..2]  step_mean_g{0,1,2}  : mean bar-to-bar cosine distance 1 - cos(h_t, h_{t+1}) per OMAR depth group
  [3..5]  step_max_g{0,1,2}   : max bar-to-bar cosine jump (drops / switches / transitions) per depth group
  [6..8]  xchunk_div_g{0,1,2} : cross-section (early / peak / late) pairwise cosine divergence per depth group
  [9]     stem_energy_var     : variance of 4-stem energy shares across sections (arrangement contrast)
  [10]    stem_timbre_drift   : mean cross-section cosine drift within active stems
  [11]    loudness_flux_var   : macro-dynamic contrast (std of mix RMS + spectral flux across sections)

Exposed into a lightweight per-user linear + quadratic sweet-spot branch:
    score_dyn(x) = w1^T z + w2^T (z^2 - 1)
so each listener can learn both monotonic (more/less dynamic) and inverted-U sweet-spot preferences
over repetition vs structural variety.
"""

from __future__ import annotations

import numpy as np

DYNAMICITY_NAMES = (
    "step_mean_g0",
    "step_mean_g1",
    "step_mean_g2",
    "step_max_g0",
    "step_max_g1",
    "step_max_g2",
    "xchunk_div_g0",
    "xchunk_div_g1",
    "xchunk_div_g2",
    "stem_energy_var",
    "stem_timbre_drift",
    "loudness_flux_var",
)
DYNAMICITY_DIM = len(DYNAMICITY_NAMES)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def compute_dynamicity_features(
    omar_temporal: np.ndarray,
    omar_stems: np.ndarray | None = None,
    stem_active: np.ndarray | None = None,
    dynamics: np.ndarray | None = None,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute (N, 12) float32 universal intra-track dynamicity features in streaming batches.

    Args:
        omar_temporal: (N, S, K, G, C) array (fp16 or fp32), typically S=3, K=6, G=3, C=1024
        omar_stems: optional (N, S, 4, G, C) array
        stem_active: optional (N, S, 4) bool array
        dynamics: optional (N, S, 16) array (indices 4:8 = stem shares, 8 = mix_db, 10 = flux_mean)

    Returns:
        (N, 12) float32 finite array.
    """
    N, S, K, G, _ = omar_temporal.shape
    if G != 3:
        raise ValueError(f"expected 3 OMAR depth groups, got {G}")
    out = np.zeros((N, DYNAMICITY_DIM), dtype=np.float32)

    for i0 in range(0, N, batch_size):
        i1 = min(N, i0 + batch_size)
        ot = np.asarray(omar_temporal[i0:i1], dtype=np.float32)  # (B, S, K, 3, C)
        B = ot.shape[0]
        ot_n = _l2_norm(ot, axis=-1)

        # 1. Bar-to-bar consecutive step cosine distance (1 - cos) per depth group
        if K >= 2:
            cos_step = (ot_n[:, :, :-1] * ot_n[:, :, 1:]).sum(axis=-1)  # (B, S, K-1, 3)
            dist_step = np.clip(1.0 - cos_step, 0.0, 2.0)
            out[i0:i1, 0:3] = dist_step.mean(axis=(1, 2))               # step_mean_g0..2
            out[i0:i1, 3:6] = dist_step.max(axis=2).mean(axis=1)        # step_max_g0..2

        # 2. Cross-section (early / peak / late) pairwise cosine divergence per depth group
        sec_mean = _l2_norm(ot.mean(axis=2), axis=-1)                   # (B, S, 3, C)
        if S >= 2:
            pair_dists = []
            for a in range(S):
                for b in range(a + 1, S):
                    c_ab = (sec_mean[:, a] * sec_mean[:, b]).sum(axis=-1)  # (B, 3)
                    pair_dists.append(np.clip(1.0 - c_ab, 0.0, 2.0))
            out[i0:i1, 6:9] = np.mean(pair_dists, axis=0)               # xchunk_div_g0..2

        # 3. Stem-arrangement energy variance + macro-dynamic loudness/flux contrast across sections
        if dynamics is not None:
            dn = np.asarray(dynamics[i0:i1], dtype=np.float32)          # (B, S, 16)
            if S >= 2 and dn.shape[-1] >= 11:
                stem_shares = dn[:, :, 4:8]                             # (B, S, 4)
                out[i0:i1, 9] = stem_shares.std(axis=1).mean(axis=-1)
                mix_db = dn[:, :, 8]                                    # (B, S)
                flux_m = dn[:, :, 10]                                   # (B, S)
                out[i0:i1, 11] = 0.5 * (mix_db.std(axis=1) + flux_m.std(axis=1))

        # 4. Cross-section timbre drift within active stems
        if omar_stems is not None and S >= 2:
            st = np.asarray(omar_stems[i0:i1], dtype=np.float32)        # (B, S, 4, 3, C)
            st_p = _l2_norm(st.mean(axis=3), axis=-1)                   # (B, S, 4, C)
            act = (
                np.asarray(stem_active[i0:i1], dtype=bool)
                if stem_active is not None
                else np.ones((B, S, st.shape[2]), dtype=bool)
            )
            num = np.zeros(B, dtype=np.float32)
            den = np.zeros(B, dtype=np.float32)
            for a in range(S):
                for b in range(a + 1, S):
                    both = act[:, a] & act[:, b]                        # (B, 4)
                    d_ab = np.clip(1.0 - (st_p[:, a] * st_p[:, b]).sum(axis=-1), 0.0, 2.0)
                    num += (d_ab * both).sum(axis=-1)
                    den += both.sum(axis=-1)
            out[i0:i1, 10] = np.where(den > 0, num / np.maximum(den, 1.0), 0.0)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
