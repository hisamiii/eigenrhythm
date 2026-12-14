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

from eigenrhythm.model.whitening import PCAWhitener, rank_quantile_bounded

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
DYNAMICITY_V2_NAMES = DYNAMICITY_NAMES + ("mulan_xchunk_div",)
DYNAMICITY_V2_DIM = len(DYNAMICITY_V2_NAMES)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def compute_dynamicity_features(
    omar_temporal: np.ndarray,
    omar_stems: np.ndarray | None = None,
    stem_active: np.ndarray | None = None,
    dynamics: np.ndarray | None = None,
    *,
    mulan: np.ndarray | None = None,
    whiten_omar: bool = True,
    whiten_k: int = 256,
    whiten_lam_frac: float = 0.05,
    bounded_transform: bool = False,
    batch_size: int = 512,
    seed: int = 7,
) -> np.ndarray:
    """Compute universal intra-track dynamicity features in streaming batches.

    When `whiten_omar=True` and `N >= 32`, fits strictly unsupervised catalog PCA whitening per
    OMAR depth group (and active stems) before computing cosine distances so loudness PC1
    (84-97% raw variance) does not dominate temporal divergence. When `mulan` is provided,
    appends `mulan_xchunk_div` (cross-section divergence in whitened MuQ-MuLan space, dim=13).
    When `bounded_transform=True`, applies catalog rank-quantile -> `tanh(z / 2)` into (-1, 1).
    """
    N, S, K, G, C = omar_temporal.shape
    if G != 3:
        raise ValueError(f"expected 3 OMAR depth groups, got {G}")
    out_dim = DYNAMICITY_V2_DIM if mulan is not None else DYNAMICITY_DIM
    out = np.zeros((N, out_dim), dtype=np.float32)

    # Unsupervised catalog PCA whiteners (only when catalog is large enough to estimate covariance)
    do_whiten = bool(whiten_omar and N >= 32 and C >= 16)
    om_whiteners: list[PCAWhitener] | None = None
    st_whitener: PCAWhitener | None = None
    mu_whitener: PCAWhitener | None = None
    if do_whiten:
        rng = np.random.default_rng(seed)
        sub = rng.choice(N, size=min(N, 2048), replace=False)
        ot_sub = np.asarray(omar_temporal[sub], dtype=np.float32)  # (sub, S, K, G, C)
        om_whiteners = []
        k_eff = min(whiten_k, C)
        for g in range(G):
            flat_g = ot_sub[:, :, :, g, :].reshape(-1, C)
            # Use eig[1]-scaled shrinkage so loudness PC1 is normalized to unit scale
            tmp_c = flat_g.astype(np.float64) - flat_g.astype(np.float64).mean(axis=0, keepdims=True)
            cov_g = (tmp_c.T @ tmp_c) / max(len(tmp_c), 1)
            eigs_g = np.sort(np.linalg.eigvalsh(cov_g))[::-1]
            lam_g = float(max(whiten_lam_frac * float(eigs_g[min(1, len(eigs_g) - 1)]), 1e-4))
            om_whiteners.append(PCAWhitener.fit(flat_g, k=k_eff, lam=lam_g, max_samples=6000, seed=seed + g))
        if omar_stems is not None:
            st_sub = np.asarray(omar_stems[sub], dtype=np.float32).mean(axis=3)  # (sub, S, 4, C)
            n_stems = st_sub.shape[2]
            st_whiteners: list[PCAWhitener | None] = []
            for st_i in range(n_stems):
                st_i_arr = st_sub[:, :, st_i, :]  # (sub, S, C)
                if stem_active is not None:
                    act_i = np.asarray(stem_active[sub], dtype=bool)[:, :, st_i]
                    st_valid = st_i_arr[act_i]
                else:
                    st_valid = st_i_arr.reshape(-1, C)
                if len(st_valid) >= 32:
                    st_whiteners.append(
                        PCAWhitener.fit(st_valid, k=min(192, C), lam=0.01, drop_pc1=True, max_samples=6000, seed=seed + 10 + st_i)
                    )
                else:
                    st_whiteners.append(None)
            st_whitener = st_whiteners if any(w is not None for w in st_whiteners) else None
        if mulan is not None:
            mu_sub = np.asarray(mulan[sub], dtype=np.float32).reshape(-1, mulan.shape[-1])
            mu_whitener = PCAWhitener.fit(mu_sub, k=min(256, mulan.shape[-1]), lam=1e-3, max_samples=6000, seed=seed + 20)

    for i0 in range(0, N, batch_size):
        i1 = min(N, i0 + batch_size)
        ot = np.asarray(omar_temporal[i0:i1], dtype=np.float32)  # (B, S, K, 3, C)
        B = ot.shape[0]

        if om_whiteners is not None:
            # Whiten per depth group -> L2-normalized (B, S, K, 3, k_eff)
            ot_w = np.stack([om_whiteners[g].transform(ot[:, :, :, g, :], l2_norm=True) for g in range(G)], axis=3)
            ot_n = ot_w
            sec_raw = ot.mean(axis=2)  # (B, S, 3, C)
            sec_mean = np.stack([om_whiteners[g].transform(sec_raw[:, :, g, :], l2_norm=True) for g in range(G)], axis=2)
        else:
            ot_n = _l2_norm(ot, axis=-1)
            sec_mean = _l2_norm(ot.mean(axis=2), axis=-1)

        # 1. Bar-to-bar consecutive step cosine distance (1 - cos) per depth group
        if K >= 2:
            cos_step = (ot_n[:, :, :-1] * ot_n[:, :, 1:]).sum(axis=-1)  # (B, S, K-1, 3)
            dist_step = np.clip(1.0 - cos_step, 0.0, 2.0)
            out[i0:i1, 0:3] = dist_step.mean(axis=(1, 2))               # step_mean_g0..2
            out[i0:i1, 3:6] = dist_step.max(axis=2).mean(axis=1)        # step_max_g0..2

        # 2. Cross-section (early / peak / late) pairwise cosine divergence per depth group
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

        # 4. Cross-section timbre drift within active stems (in whitened stem space when available)
        if omar_stems is not None and S >= 2:
            st = np.asarray(omar_stems[i0:i1], dtype=np.float32)        # (B, S, 4, 3, C)
            st_avg = st.mean(axis=3)                                    # (B, S, 4, C)
            if st_whitener is not None:
                st_parts = []
                for st_i, sw in enumerate(st_whitener):
                    if sw is not None:
                        st_parts.append(sw.transform(st_avg[:, :, st_i, :], l2_norm=True))
                    else:
                        st_parts.append(_l2_norm(st_avg[:, :, st_i, :], axis=-1))
                # Pad/align dims if fallback mixed raw and whitened stems
                d_max = max(p.shape[-1] for p in st_parts)
                st_p = np.stack(
                    [
                        np.pad(p, ((0, 0), (0, 0), (0, d_max - p.shape[-1]))) if p.shape[-1] < d_max else p
                        for p in st_parts
                    ],
                    axis=2,
                )
            else:
                st_p = _l2_norm(st_avg, axis=-1)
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

        # 5. Cross-section divergence in whitened MuQ-MuLan space (semantic/genre evolution)
        if mulan is not None and S >= 2:
            mu_b = np.asarray(mulan[i0:i1], dtype=np.float32)           # (B, S, Dm)
            mu_n = mu_whitener.transform(mu_b, l2_norm=True) if mu_whitener is not None else _l2_norm(mu_b, axis=-1)
            m_dists = []
            for a in range(S):
                for b in range(a + 1, S):
                    m_dists.append(np.clip(1.0 - (mu_n[:, a] * mu_n[:, b]).sum(axis=-1), 0.0, 2.0))
            out[i0:i1, 12] = np.mean(m_dists, axis=0)

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if bounded_transform:
        return rank_quantile_bounded(out)
    return out
