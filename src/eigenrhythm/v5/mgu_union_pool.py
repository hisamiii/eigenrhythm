"""V5 Experiment 10b (Verified Recall Winner): Strictly Depth-Free MGU-500 Multi-Geometry Union Pool.

Grounded in docs/V5_FRONTIER_RESEARCH_R2.md Exp 10:
  - Constructs each user's Top-500 candidate pool as the deterministic union of complementary
    audio-inductive retrievers (`AKRR-Lin`, `Tapered-ZCA`, `RBF residual`, `Local-MaxSim`), lifting
    recall across the hardest residual slices (`bench_p6`: all +0.90 pp, `light_25_40` +1.20 pp,
    `worst-100` +3.00 pp; `ug1k`: `uug` +0.94 pp).
  - Strictly depth-free features only (zero artist-count / catalog-depth proxies, zero DBSN hub bias).

Pruned/Killed mechanisms from Exp 10 & Exp 13 (CPU-falsified on bench_p6 & ug1k):
  - Exp 10a `DBSN`: -15.0 bps solo / -40.2 bps stacked on bench_p6; -7.2 bps stacked on ug1k (KILL).
  - Exp 13a `CCBQP-FW`: -0.9 bps solo / -2.3..-4.1 bps stacked on bench_p6 (KILL).
  - Exp 13b `DIRECTOR@MGU-500`: depth-free collapsed -76.7 bps vs base / -85.6 bps vs Step 2 on p6
    and -44.5 / -69.1 bps on ug1k once artist-count and inverted-DBSN shortcuts were removed (KILL).

Hard invariants:
  - Zero leakage: runtime seen-artist assertion when `seen_artists_per_user` is provided.
  - Fail closed on NaN/Inf or shape mismatches.
  - Deterministic SHA-256 contract fingerprint over candidate pools and feature schema.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


def _assert_finite_np(arr: np.ndarray, label: str) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.floating) and not bool(np.all(np.isfinite(a))):
        bad = int(np.sum(~np.isfinite(a)))
        raise ValueError(f"FAIL-CLOSED: non-finite values in {label} (count={bad}, shape={a.shape})")
    return a


def _row_zscore(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
    return ((x - mu) / sd).astype(np.float32)


def compute_local_maxsim_scores(
    emb: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    top_k_hist: int = 3,
    max_hist: int = 256,
) -> np.ndarray:
    """Non-centroid-cancelling Top-K history MaxSim score matrix `(U, N)` for `worst-100` recall.

    Directly targets R2 Section 1.4's finding that `acoustic-disconnect worst-100` hits have
    `mean_aud_cos = +0.0017` yet `top3_aud_cos = +0.2200` and `max_aud_cos = +0.2491`.
    """
    E = _assert_finite_np(np.asarray(emb, dtype=np.float32), "compute_local_maxsim_scores.emb")
    E = E / np.maximum(np.linalg.norm(E, axis=-1, keepdims=True), 1e-6)
    N = E.shape[0]
    U = len(user_items)
    out = np.zeros((U, N), dtype=np.float32)
    k_h = max(1, int(top_k_hist))

    for ui, (idxs, wts) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        idx_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.asarray(wts, dtype=np.float32), 1e-4)
        if len(idx_a) > int(max_hist):
            sel = np.argpartition(-w, int(max_hist) - 1)[: int(max_hist)]
            idx_a = idx_a[sel]
        sims = E @ E[idx_a].T  # (N, L)
        L_act = sims.shape[1]
        if L_act <= k_h:
            out[ui] = sims.mean(axis=1)
        else:
            part = np.partition(sims, L_act - k_h, axis=1)[:, L_act - k_h :]
            out[ui] = part.mean(axis=1)
    return out


@dataclass
class MGUPoolResult:
    """Multi-Geometry Union candidate pool `(U, K)` and strictly depth-free feature tensor `(U, K, F)`."""

    cand_indices: np.ndarray      # (U, K) int64 track indices (-1 padded if pool < K)
    cand_arts: np.ndarray         # (U, K) int64 canonical artist IDs (-1 padded)
    features: np.ndarray          # (U, K, F) float32 depth-free features
    feature_names: tuple[str, ...]
    base_scores: np.ndarray       # (U, K) float32 primary geometry z-scores
    contract_sha256: str


def select_mgu_union_candidates(
    geom_scores: Mapping[str, np.ndarray],
    pools: list[np.ndarray],
    arts: np.ndarray,
    *,
    quotas: Mapping[str, int],
    total_k: int = 500,
    primary_name: str | None = None,
    item_extra_feats: np.ndarray | None = None,
    item_extra_names: tuple[str, ...] = (),
    user_ctx_feats: np.ndarray | None = None,
    user_ctx_names: tuple[str, ...] = (),
    seen_artists_per_user: list[set[int] | np.ndarray] | None = None,
) -> MGUPoolResult:
    """Build deterministic depth-free `MGU-500` union pool & features with fail-closed zero-leakage checks."""
    g_names = list(quotas.keys())
    if not g_names:
        raise ValueError("FAIL-CLOSED: quotas must be non-empty")
    p_name = primary_name or g_names[0]
    if p_name not in geom_scores:
        raise ValueError(f"FAIL-CLOSED: primary_name {p_name!r} missing from geom_scores")

    U = len(pools)
    N = int(len(arts))
    arts_a = np.asarray(arts, dtype=np.int64)
    G = len(g_names)
    g_z: list[np.ndarray] = []
    for gn in g_names:
        mat = _assert_finite_np(np.asarray(geom_scores[gn], dtype=np.float32), f"geom_scores[{gn}]")
        if mat.shape != (U, N):
            raise ValueError(f"FAIL-CLOSED: geom_scores[{gn}] shape {mat.shape} != ({U}, {N})")
        g_z.append(_row_zscore(mat))
    p_idx = g_names.index(p_name)

    extra_f: np.ndarray | None = None
    n_extra = 0
    if item_extra_feats is not None:
        extra_f = _assert_finite_np(np.asarray(item_extra_feats, dtype=np.float32), "item_extra_feats")
        if extra_f.ndim == 1:
            extra_f = extra_f[:, None]
        if extra_f.shape[0] != N:
            raise ValueError(f"FAIL-CLOSED: item_extra_feats rows {extra_f.shape[0]} != N={N}")
        n_extra = extra_f.shape[1]

    u_ctx: np.ndarray | None = None
    n_uctx = 0
    if user_ctx_feats is not None:
        u_ctx = _assert_finite_np(np.asarray(user_ctx_feats, dtype=np.float32), "user_ctx_feats")
        if u_ctx.ndim == 1:
            u_ctx = u_ctx[:, None]
        if u_ctx.shape[0] != U:
            raise ValueError(f"FAIL-CLOSED: user_ctx_feats rows {u_ctx.shape[0]} != U={U}")
        n_uctx = u_ctx.shape[1]

    K = int(total_k)
    # Strictly depth-free feature layout (zero artist-count or catalog-depth proxies!)
    F_dim = 3 * G + 4 + 1 + n_extra + n_uctx
    feat_names: list[str] = (
        [f"z_{g}" for g in g_names]
        + [f"rr_{g}" for g in g_names]
        + [f"inq_{g}" for g in g_names]
        + ["geom_mean_z", "geom_max_z", "geom_std_z", "geom_rr_sum"]
        + ["art_within_z_delta"]
        + (list(item_extra_names) if len(item_extra_names) == n_extra else [f"item_extra_{i}" for i in range(n_extra)])
        + (list(user_ctx_names) if len(user_ctx_names) == n_uctx else [f"user_ctx_{i}" for i in range(n_uctx)])
    )

    C_out = np.full((U, K), -1, dtype=np.int64)
    A_out = np.full((U, K), -1, dtype=np.int64)
    X_out = np.zeros((U, K, F_dim), dtype=np.float32)
    B_out = np.full((U, K), -1e4, dtype=np.float32)

    for ui in range(U):
        pool = np.asarray(pools[ui], dtype=np.int64)
        n_p = len(pool)
        if n_p == 0:
            continue
        if seen_artists_per_user is not None:
            sa = seen_artists_per_user[ui]
            sa_arr = (
                np.fromiter(sa, dtype=np.int64, count=len(sa))
                if isinstance(sa, set)
                else np.asarray(sa, dtype=np.int64)
            )
            if sa_arr.size > 0 and bool(np.any(np.isin(arts_a[pool], sa_arr))):
                raise AssertionError(f"FAIL-CLOSED: seen artist leaked into MGU pool for user {ui}")

        g_orders: list[np.ndarray] = []
        g_ranks_on_pool: list[np.ndarray] = []
        for gi in range(G):
            sc_p = g_z[gi][ui, pool]
            ord_p = np.argsort(-sc_p, kind="mergesort")
            g_orders.append(ord_p)
            r_p = np.empty(n_p, dtype=np.int32)
            r_p[ord_p] = np.arange(n_p, dtype=np.int32)
            g_ranks_on_pool.append(r_p)

        picked_set: set[int] = set()
        picked_local: list[int] = []
        inq_sets: list[set[int]] = []
        for gi, gn in enumerate(g_names):
            q_g = min(int(quotas[gn]), n_p)
            top_local = g_orders[gi][:q_g].tolist()
            inq_sets.append(set(top_local))
            for lp in top_local:
                if lp not in picked_set and len(picked_local) < K:
                    picked_set.add(lp)
                    picked_local.append(lp)

        if len(picked_local) < min(K, n_p):
            for lp in g_orders[p_idx].tolist():
                if lp not in picked_set:
                    picked_set.add(lp)
                    picked_local.append(lp)
                    if len(picked_local) >= K:
                        break

        k_act = len(picked_local)
        loc_arr = np.asarray(picked_local, dtype=np.int64)
        c_ids = pool[loc_arr]
        c_arts = arts_a[c_ids]
        C_out[ui, :k_act] = c_ids
        A_out[ui, :k_act] = c_arts

        z_mat = np.stack([g_z[gi][ui, c_ids] for gi in range(G)], axis=1)
        rr_mat = np.stack(
            [1.0 / (g_ranks_on_pool[gi][loc_arr].astype(np.float32) + 10.0) for gi in range(G)], axis=1
        )
        inq_mat = np.stack(
            [np.array([1.0 if lp in inq_sets[gi] else 0.0 for lp in picked_local], dtype=np.float32) for gi in range(G)],
            axis=1,
        )
        B_out[ui, :k_act] = z_mat[:, p_idx]

        # Strictly depth-free zero-mean within-artist delta (0.0 for singleton artists)
        p_z = z_mat[:, p_idx].astype(np.float64)
        uniq_a, inv_a, cnt_a = np.unique(c_arts, return_inverse=True, return_counts=True)
        sum_a = np.bincount(inv_a, weights=p_z, minlength=len(uniq_a))
        mean_a = (sum_a / np.maximum(cnt_a, 1))[inv_a]
        art_delta = (p_z - mean_a).astype(np.float32)

        cols = [
            z_mat,
            rr_mat,
            inq_mat,
            z_mat.mean(axis=1, keepdims=True),
            z_mat.max(axis=1, keepdims=True),
            z_mat.std(axis=1, keepdims=True),
            rr_mat.sum(axis=1, keepdims=True),
            art_delta[:, None],
        ]
        if extra_f is not None:
            cols.append(extra_f[c_ids])
        if u_ctx is not None:
            cols.append(np.broadcast_to(u_ctx[ui][None, :], (k_act, n_uctx)))

        X_out[ui, :k_act, :] = np.concatenate(cols, axis=1).astype(np.float32)

    h = hashlib.sha256()
    h.update(b"eigenrhythm/v5/mgu-500/v1")
    h.update(str((g_names, [int(quotas[g]) for g in g_names], K, feat_names)).encode("utf-8"))
    h.update(np.ascontiguousarray(C_out).tobytes())
    return MGUPoolResult(
        cand_indices=C_out,
        cand_arts=A_out,
        features=X_out,
        feature_names=tuple(feat_names),
        base_scores=B_out,
        contract_sha256=h.hexdigest(),
    )
