#!/usr/bin/env python3
"""Read-only CPU forensics for EigenRhythm V5 Frontier R2 across the 4 hardest residual slices:
  (1) ug1k ultra_underground (5-40 listeners) vs indie_underground
  (2) jazz_ambient_exp & electronic (3x instrumental ceiling) on ug1k + bench_p6
  (3) bench_p6 light_25_40 (-514 bps AUC, 38.8% zero-hit, 7.6x inverted calibration)
  (4) bench_p6 acoustic-disconnect worst-100 (train_test_audio_cos ~ 0.01, EASE^R / Tidal rescue)

Strictly CPU-only, read-only SQLite (?mode=ro), zero final_test access, zero leakage
(all hyperparameters tuned strictly on disjoint val splits and evaluated on dev bench splits).
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eigenrhythm.bench.bench_1k_p6 import (  # noqa: E402
    MACRO_GENRES,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.fast_eval import (  # noqa: E402
    canonicalize_entity_artist_ids,
    load_fast_pack,
)
from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus  # noqa: E402
from eigenrhythm.bench.v2_inductive_eval import sample_ug1k_ext_users  # noqa: E402
from eigenrhythm.bench.v2_suite import compute_disjoint_bits_per_play  # noqa: E402
from eigenrhythm.model.whitening import PCAWhitener  # noqa: E402


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x32, axis=axis, keepdims=True)
    return (x32 / np.maximum(n, eps)).astype(np.float32)


def _zscore_rows(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
    return ((x - mu) / sd).astype(np.float32)


def _whiten_p01(
    emb: np.ndarray,
    *,
    k: int = 256,
    eps_ratio: float = 0.01,
    power: float = 0.50,
    seed: int = 7,
) -> np.ndarray:
    arr = np.asarray(emb, dtype=np.float32)
    arr = arr - arr.mean(axis=0, keepdims=True)
    n, d = arr.shape
    k_eff = max(1, min(int(k), d, n - 2))
    if d > 1024:
        # Fast randomized subspace iteration (2 power iters) avoids O(D^3) dense eigh for D=6144
        rng = np.random.default_rng(seed)
        oversamp = min(k_eff + 32, d)
        omega = rng.standard_normal((d, oversamp)).astype(np.float32)
        Y = arr @ omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(2):
            Z = arr.T @ Q
            Q_z, _ = np.linalg.qr(Z, mode="reduced")
            Y = arr @ Q_z
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = (Q.T @ arr).astype(np.float64)
        _, s, vt = np.linalg.svd(B, full_matrices=False)
        eig_k = (s[:k_eff] ** 2) / max(n - 1, 1)
        mean_eig = float(np.sum(arr.astype(np.float64) ** 2) / max((n - 1) * d, 1))
        lam = max(float(eps_ratio) * mean_eig, 1e-9)
        proj = (arr.astype(np.float64) @ vt[:k_eff].T) * ((eig_k + lam) ** (-float(power)))[None, :]
        out = _l2_norm(proj.astype(np.float32), axis=1)
        assert np.all(np.isfinite(out)), "Non-finite whitened embedding (rSVD)!"
        return out
    cov = (arr.T @ arr).astype(np.float64) / max(n - 1, 1)
    mean_eig = float(np.trace(cov) / max(d, 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-9)
    w = PCAWhitener.fit(arr, k=k_eff, lam=lam, power=power, drop_pc1=False, seed=seed)
    out = w.transform(arr, l2_norm=True).astype(np.float32)
    assert np.all(np.isfinite(out)), "Non-finite whitened embedding!"
    return out


def _participation_ratio(x: np.ndarray) -> tuple[float, float, float]:
    """Return (PR, pc1_var_ratio, mean_pair_cos) for rows of x."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[0] < 3:
        return 0.0, 0.0, 0.0
    xc = arr - arr.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(arr.shape[0] - 1, 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s1 = float(eig.sum())
    s2 = float(np.sum(eig * eig))
    pr = float((s1 * s1) / max(s2, 1e-18))
    pc1 = float(eig[-1] / max(s1, 1e-18))
    xn = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    mu = xn.mean(axis=0)
    n = arr.shape[0]
    mean_cos = float((n * float(np.dot(mu, mu)) - 1.0) / max(n - 1, 1))
    return pr, pc1, mean_cos


def _precompute_gram_eig(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (E_rot, eigvals) where G_all = E^T E / N = V diag(d) V^T and E_rot = E @ V."""
    E64 = np.asarray(E, dtype=np.float64)
    G = (E64.T @ E64) / max(E64.shape[0], 1)
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 0.0)
    E_rot = (E64 @ eigvecs).astype(np.float32)
    return E_rot, eigvals.astype(np.float64)


def _woodbury_ridge_scores(
    E_rot: np.ndarray,
    eigvals: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 10.0,
    bg: float = 3.0,
    lam_per_user: np.ndarray | None = None,
    bg_per_user: np.ndarray | None = None,
    top_k_pcs: int | None = None,
    return_post_var: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact closed-form background-Gram Ridge (auto-switching primal DxD vs dual LxL) + optional post_var."""
    n_items, d = E_rot.shape
    if top_k_pcs is not None and top_k_pcs < d:
        E_use = np.ascontiguousarray(E_rot[:, -top_k_pcs:], dtype=np.float32)
        ev_use = eigvals[-top_k_pcs:].astype(np.float64)
    else:
        E_use = E_rot
        ev_use = eigvals
    d_use = E_use.shape[1]

    n_users = len(user_items)
    W_all = np.zeros((n_users, d_use), dtype=np.float32)
    post_var = np.zeros((n_users, n_items), dtype=np.float32) if return_post_var else None
    E_sq = (E_use * E_use) if return_post_var else None

    for ui, (idxs, wts) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        idxs_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.log1p(np.maximum(np.asarray(wts, dtype=np.float64), 0.0)), 1e-4)
        w_sum = float(w.sum())
        lam_u = float(lam_per_user[ui]) if lam_per_user is not None else float(lam)
        bg_u = float(bg_per_user[ui]) if bg_per_user is not None else float(bg)
        b_diag = bg_u * max(w_sum, 1.0) * ev_use + max(lam_u, 1e-6)
        X = E_use[idxs_a].astype(np.float64, copy=False)

        if L <= d_use:
            b_inv = 1.0 / b_diag
            U = X * b_inv[None, :]
            M = U @ X.T
            M[np.diag_indices_from(M)] += 1.0 / w
            c_fac = cho_factor(M, lower=True, check_finite=False)
            alpha = cho_solve(c_fac, np.ones(L, dtype=np.float64), check_finite=False)
            W_all[ui] = (U.T @ alpha).astype(np.float32)
            if return_post_var:
                M_inv = cho_solve(c_fac, np.eye(L, dtype=np.float64), check_finite=False)
                loo_err = alpha / np.maximum(np.diag(M_inv), 1e-12)
                sigma2 = float(np.mean(loo_err * loo_err))
                base_lev = E_sq @ b_inv.astype(np.float32)
                Q = E_use @ U.T.astype(np.float32)
                quad = np.sum((Q @ M_inv.astype(np.float32)) * Q, axis=1)
                post_var[ui] = (sigma2 * (1.0 + np.maximum(base_lev - quad, 0.0))).astype(np.float32)
        else:
            Xw = X * w[:, None]
            A = Xw.T @ X
            A[np.diag_indices(d_use)] += b_diag
            rhs = Xw.sum(axis=0)
            c_fac = cho_factor(A, lower=True, check_finite=False)
            w_u = cho_solve(c_fac, rhs, check_finite=False)
            W_all[ui] = w_u.astype(np.float32)
            if return_post_var:
                A_inv = cho_solve(c_fac, np.eye(d_use, dtype=np.float64), check_finite=False)
                pred_tr = X @ w_u
                h_diag = w * np.sum((X @ A_inv) * X, axis=1)
                loo_err = (1.0 - pred_tr) / np.maximum(1.0 - h_diag, 1e-4)
                sigma2 = float(np.mean(loo_err * loo_err))
                A_inv32 = A_inv.astype(np.float32)
                lev = np.maximum(np.sum((E_use @ A_inv32) * E_use, axis=1), 0.0)
                post_var[ui] = (sigma2 * (1.0 + lev)).astype(np.float32)

    scores = (W_all @ E_use.T).astype(np.float32)
    assert np.all(np.isfinite(scores)), "Non-finite scores in _woodbury_ridge_scores"
    return scores, post_var


def _woodbury_gcv_loo_ridge(
    E_rot: np.ndarray,
    eigvals: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    lam_grid: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0),
    bg: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-user closed-form LOO-CV lambda selection (auto primal DxD vs dual LxL)."""
    d = E_rot.shape[1]
    n_users = len(user_items)
    W_all = np.zeros((n_users, d), dtype=np.float32)
    chosen_lam = np.zeros(n_users, dtype=np.float32)
    eye_d = np.eye(d, dtype=np.float64)

    for ui, (idxs, wts) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        idxs_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.log1p(np.maximum(np.asarray(wts, dtype=np.float64), 0.0)), 1e-4)
        w_sum = float(w.sum())
        X = E_rot[idxs_a].astype(np.float64, copy=False)
        best_err = float("inf")
        best_wu: np.ndarray | None = None
        best_l = lam_grid[0]

        if L <= d:
            inv_w = 1.0 / w
            ones = np.ones(L, dtype=np.float64)
            eye_L = np.eye(L, dtype=np.float64)
            for lam in lam_grid:
                b_inv = 1.0 / (bg * max(w_sum, 1.0) * eigvals + lam)
                U = X * b_inv[None, :]
                M = U @ X.T
                M[np.diag_indices_from(M)] += inv_w
                c_fac = cho_factor(M, lower=True, check_finite=False)
                alpha = cho_solve(c_fac, ones, check_finite=False)
                M_inv = cho_solve(c_fac, eye_L, check_finite=False)
                loo_r = alpha / np.maximum(np.diag(M_inv), 1e-12)
                mse = float(np.mean(loo_r * loo_r))
                if mse < best_err:
                    best_err = mse
                    best_l = lam
                    best_wu = (U.T @ alpha).astype(np.float32)
        else:
            Xw = X * w[:, None]
            G_u = Xw.T @ X
            rhs = Xw.sum(axis=0)
            for lam in lam_grid:
                A = G_u.copy()
                A[np.diag_indices(d)] += bg * max(w_sum, 1.0) * eigvals + lam
                c_fac = cho_factor(A, lower=True, check_finite=False)
                w_u = cho_solve(c_fac, rhs, check_finite=False)
                A_inv = cho_solve(c_fac, eye_d, check_finite=False)
                pred_tr = X @ w_u
                h_diag = w * np.sum((X @ A_inv) * X, axis=1)
                loo_r = (1.0 - pred_tr) / np.maximum(1.0 - h_diag, 1e-4)
                mse = float(np.mean(loo_r * loo_r))
                if mse < best_err:
                    best_err = mse
                    best_l = lam
                    best_wu = w_u.astype(np.float32)
        chosen_lam[ui] = best_l
        assert best_wu is not None
        W_all[ui] = best_wu
    return (W_all @ E_rot.T).astype(np.float32), chosen_lam


def _kernel_ridge_scores(
    E: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    kind: str = "rbf",
    gamma: float = 4.0,
    power: float = 2.0,
    lam: float = 1.0,
    csls_r: np.ndarray | None = None,
    csls_w: float = 0.0,
    max_hist: int = 256,
) -> np.ndarray:
    """Non-linear Kernel Ridge (RBF or cosine-power), capping support points to top-weight max_hist."""
    E32 = _l2_norm(E)
    n_items = E32.shape[0]
    n_users = len(user_items)
    scores = np.zeros((n_users, n_items), dtype=np.float32)

    for ui, (idxs, wts) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        idxs_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.log1p(np.maximum(np.asarray(wts, dtype=np.float64), 0.0)), 1e-4)
        if len(idxs_a) > max_hist:
            sel = np.argpartition(-w, max_hist - 1)[:max_hist]
            idxs_a = idxs_a[sel]
            w = w[sel]
        X = E32[idxs_a]
        S_xx = (X @ X.T).astype(np.float64)
        S_cx = (E32 @ X.T).astype(np.float32)
        if kind == "rbf":
            K_xx = np.exp(gamma * (S_xx - 1.0))
            K_cx = np.exp(gamma * (S_cx - 1.0))
        elif kind == "cos_pow":
            K_xx = np.sign(S_xx) * (np.abs(S_xx) ** power)
            K_cx = np.sign(S_cx) * (np.abs(S_cx) ** power)
        elif kind == "poly2":
            K_xx = (1.0 + S_xx) ** 2
            K_cx = (1.0 + S_cx) ** 2
        else:
            raise ValueError(kind)
        M = K_xx.copy()
        M[np.diag_indices_from(M)] += lam / w
        c_fac = cho_factor(M, lower=True, check_finite=False)
        alpha = cho_solve(c_fac, np.ones(len(idxs_a), dtype=np.float64), check_finite=False)
        s = (K_cx @ alpha.astype(np.float32)).astype(np.float32)
        if csls_r is not None and csls_w > 0.0:
            s = s - float(csls_w) * csls_r
        scores[ui] = s
    assert np.all(np.isfinite(scores)), "Non-finite kernel ridge scores"
    return scores


def _local_topk_maxsim_scores(
    E: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    top_m: int = 3,
    tau: float = 0.08,
) -> np.ndarray:
    """Multi-interest local top-m smooth MaxSim score per user (audio-inductive)."""
    E32 = _l2_norm(E)
    n_items = E32.shape[0]
    n_users = len(user_items)
    scores = np.zeros((n_users, n_items), dtype=np.float32)
    for ui, (idxs, _wts) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        X = E32[np.asarray(idxs, dtype=np.int64)]
        S = E32 @ X.T  # (N, L)
        k_eff = min(top_m, S.shape[1])
        if k_eff == S.shape[1]:
            top = S
        else:
            top = np.partition(S, S.shape[1] - k_eff, axis=1)[:, -k_eff:]
        if tau > 0:
            mx = top.max(axis=1, keepdims=True)
            scores[ui] = (mx[:, 0] + tau * np.log(np.mean(np.exp((top - mx) / tau), axis=1))).astype(np.float32)
        else:
            scores[ui] = top.mean(axis=1).astype(np.float32)
    return scores


def _eval_multi_masks(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    masks_dict: dict[str, np.ndarray | None],
    *,
    arts: np.ndarray | None = None,
    cap: int | None = None,
) -> dict[str, dict[str, float]]:
    """Single-sort multi-slice evaluator (sorts each user pool ONCE across all masks!)."""
    n_items = scores.shape[1]
    dcg_w = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    acc: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in ("ndcg20", "auc", "p1", "hit20", "hit200", "hit500", "rec20", "rec200", "rec500", "orc200", "orc500")}
        for k in masks_dict
    }
    t_flag = np.zeros(n_items, dtype=bool)
    for ui, pool in enumerate(pools):
        tset = targets[ui]
        if len(pool) < 5 or not tset:
            continue
        t_idx = np.fromiter(tset, dtype=np.int64, count=len(tset))
        t_flag[t_idx] = True
        order = np.argsort(-scores[ui, pool], kind="mergesort")
        ranked_all = pool[order]
        y_all = t_flag[ranked_all]

        for mname, imask in masks_dict.items():
            if imask is None:
                ranked = ranked_all
                y_bin = y_all
            else:
                keep = imask[ranked_all]
                ranked = ranked_all[keep]
                y_bin = y_all[keep]
            n_pos = int(y_bin.sum())
            n_tot = len(y_bin)
            n_neg = n_tot - n_pos
            if n_tot < 5 or n_pos == 0:
                continue
            if cap is not None and arts is not None:
                counts: dict[int, int] = {}
                top20_y = []
                for idx_pos, tid in enumerate(ranked):
                    a = int(arts[tid])
                    c = counts.get(a, 0)
                    if c < cap:
                        counts[a] = c + 1
                        top20_y.append(1.0 if y_bin[idx_pos] else 0.0)
                        if len(top20_y) == 20:
                            break
                rel20 = np.asarray(top20_y, dtype=np.float64)
            else:
                rel20 = y_bin[:20].astype(np.float64)
            idcg = float(dcg_w[: min(n_pos, 20)].sum())
            d = acc[mname]
            d["ndcg20"].append(float(np.dot(rel20, dcg_w[: len(rel20)]) / max(idcg, 1e-12)))
            d["p1"].append(float(rel20[0]) if len(rel20) > 0 else 0.0)
            s20 = float(rel20.sum())
            d["hit20"].append(1.0 if s20 > 0 else 0.0)
            d["rec20"].append(s20 / n_pos)
            h200 = int(y_bin[:200].sum())
            h500 = int(y_bin[:500].sum())
            d["hit200"].append(1.0 if h200 > 0 else 0.0)
            d["hit500"].append(1.0 if h500 > 0 else 0.0)
            d["rec200"].append(h200 / n_pos)
            d["rec500"].append(h500 / n_pos)
            d["orc200"].append(float(dcg_w[: min(h200, 20)].sum() / max(idcg, 1e-12)))
            d["orc500"].append(float(dcg_w[: min(h500, 20)].sum() / max(idcg, 1e-12)))
            if n_neg > 0:
                pos_positions = np.where(y_bin)[0]
                n_after = (n_tot - 1 - pos_positions) - (n_pos - 1 - np.arange(n_pos))
                d["auc"].append(float(n_after.sum() / (n_pos * n_neg)))
        t_flag[t_idx] = False

    out: dict[str, dict[str, float]] = {}
    for mname, d in acc.items():
        out[mname] = {
            "n_eval_users": len(d["ndcg20"]),
            "ndcg20": float(np.mean(d["ndcg20"])) if d["ndcg20"] else 0.0,
            "roc_auc": float(np.mean(d["auc"])) if d["auc"] else 0.0,
            "p_at_1": float(np.mean(d["p1"])) if d["p1"] else 0.0,
            "hit20": float(np.mean(d["hit20"])) if d["hit20"] else 0.0,
            "hit200": float(np.mean(d["hit200"])) if d["hit200"] else 0.0,
            "hit500": float(np.mean(d["hit500"])) if d["hit500"] else 0.0,
            "rec20": float(np.mean(d["rec20"])) if d["rec20"] else 0.0,
            "rec200": float(np.mean(d["rec200"])) if d["rec200"] else 0.0,
            "rec500": float(np.mean(d["rec500"])) if d["rec500"] else 0.0,
            "oracle200_ndcg20": float(np.mean(d["orc200"])) if d["orc200"] else 0.0,
            "oracle500_ndcg20": float(np.mean(d["orc500"])) if d["orc500"] else 0.0,
        }
    return out


def _subset_auc_and_ndcg(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    *,
    arts: np.ndarray | None = None,
    cap: int | None = None,
    item_mask: np.ndarray | None = None,
    user_indices: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute cold NDCG@20, ROC-AUC, Hit@20/200/500, Rec@20/200/500, Oracle@200/500 on slice."""
    if user_indices is not None:
        u_idx = [int(i) for i in user_indices]
        sub_sc = scores[u_idx]
        sub_p = [pools[i] for i in u_idx]
        sub_t = [targets[i] for i in u_idx]
        return _eval_multi_masks(sub_sc, sub_p, sub_t, {"s": item_mask}, arts=arts, cap=cap)["s"]
    return _eval_multi_masks(scores, pools, targets, {"s": item_mask}, arts=arts, cap=cap)["s"]


def _cluster_local_whitened_scores(
    E_base: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    n_clusters: int = 8,
    k_local: int = 128,
    eps_ratio: float = 0.02,
    seed: int = 7,
) -> np.ndarray:
    """100% audio-inductive unsupervised K-means sub-manifold local ZCA Ridge scorer."""
    rng = np.random.default_rng(seed)
    X = _l2_norm(E_base)
    n, d = X.shape
    # Fast spherical k-means (15 iters)
    init_idx = rng.choice(n, size=n_clusters, replace=False)
    centroids = X[init_idx].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(15):
        sims = X @ centroids.T
        labels = np.argmax(sims, axis=1)
        for c in range(n_clusters):
            m = labels == c
            if m.sum() > 0:
                centroids[c] = _l2_norm(X[m].mean(axis=0, keepdims=True))[0]

    # Soft cluster weights for each item (temperature softmax over cosine)
    soft_w = np.exp(6.0 * (X @ centroids.T))
    soft_w /= np.maximum(soft_w.sum(axis=1, keepdims=True), 1e-8)

    # Fit local ZCA per cluster and score each user within clusters they occupy
    n_users = len(user_items)
    out = np.zeros((n_users, n), dtype=np.float32)
    for c in range(n_clusters):
        m = labels == c
        if m.sum() < 50:
            continue
        Xc = X[m]
        mu = Xc.mean(axis=0, keepdims=True)
        Xc_c = (Xc - mu).astype(np.float64)
        cov = (Xc_c.T @ Xc_c) / max(Xc_c.shape[0] - 1, 1)
        mean_eig = float(np.trace(cov) / max(d, 1))
        lam = max(eps_ratio * mean_eig, 1e-8)
        k_eff = min(k_local, d, int(m.sum()) - 2)
        w_loc = PCAWhitener.fit(Xc, k=k_eff, lam=lam, power=0.5, drop_pc1=False, seed=seed + c)
        E_loc = w_loc.transform(X, l2_norm=True).astype(np.float32)
        E_rot, ev = _precompute_gram_eig(E_loc)
        sc_c, _ = _woodbury_ridge_scores(E_rot, ev, user_items, lam=12.0, bg=3.0)
        sc_c = _zscore_rows(sc_c)
        # Weight candidate score by candidate soft membership in cluster c
        out += sc_c * soft_w[:, c][None, :].astype(np.float32)
    return _zscore_rows(out)


def run_ug1k_slices(data_root: Path, outputs_root: Path) -> dict[str, Any]:
    """Slices (i) ultra_underground and (ii-a) jazz_ambient_exp & electronic_idm_dnb on ug1k."""
    t0 = time.perf_counter()
    ug_dir = data_root / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=7)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_tracks = len(arts)
    c_items = corpus["c_train_items"]
    test_pools = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]
    test_targets = [sp.test_tracks for sp in corpus["c_splits"]]

    # Load track metadata strictly read-only (?mode=ro)
    con = sqlite3.connect(f"file:{ug_dir / 'corpus.sqlite'}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT track_id, pop_tier, macro_genre, lb_artist_listeners, lb_track_listeners "
            "FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id"
        ).fetchall()
    finally:
        con.close()
    # Map corpus track_ids to index 0..n_tracks-1 via keys.json
    with open(ug_dir / "embeddings_v2" / "keys.json", encoding="utf-8") as fh:
        keys = json.load(fh)
    tid_to_meta = {int(r[0]): r for r in rows}
    pop_tiers = []
    macro_genres = []
    lb_art_l = np.zeros(n_tracks, dtype=np.int64)
    lb_trk_l = np.zeros(n_tracks, dtype=np.int64)
    for i, k in enumerate(keys):
        tid = int(str(k).split(":")[-1])
        r = tid_to_meta[tid]
        pop_tiers.append(str(r[1]))
        macro_genres.append(str(r[2]))
        lb_art_l[i] = int(r[3])
        lb_trk_l[i] = int(r[4])
    pop_tiers_arr = np.asarray(pop_tiers)
    macro_genres_arr = np.asarray(macro_genres)
    uug_mask = pop_tiers_arr == "ultra_underground"
    indie_mask = pop_tiers_arr == "indie_underground"

    # Load external LB train users to build disjoint val_users + CF anchor density
    with np.load(ug_dir / "external_lb_underground.npz", allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0
    _ug_tr_u, ug_val_u = sample_ug1k_ext_users(
        t_ptr_u, t_idx_u, t_cnt_u, arts, exclude_track_ids=None, max_users=3400, sample_seed=707
    )
    ug_val_ids = {int(u["user_idx"]) for u in ug_val_u}
    u_keep = np.ones(len(t_ptr_u) - 1, dtype=bool)
    u_keep[list(ug_val_ids)] = False
    ev_keep = np.repeat(u_keep, np.diff(t_ptr_u))
    cf_train_pop = np.bincount(t_idx_u[ev_keep].astype(np.int64), minlength=n_tracks)
    val_items = [u["train_items"] for u in ug_val_u[:400]]
    val_pools = [
        np.where(~np.isin(arts, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0]
        for u in ug_val_u[:400]
    ]
    val_targets = [u["test_tracks"] for u in ug_val_u[:400]]

    # Load cached P0-1 views + Whisper vocal + Qwen3-ASR AuT + inductive CF
    p01_dir = outputs_root / "p01_whitening_reeval"
    views: dict[str, np.ndarray] = {}
    with np.load(p01_dir / ".cache_ug1k_views_p01.npz", allow_pickle=False) as dv:
        for k in ("mu_s", "clap2_s", "clap2_l_s", "mert_s", "mert_std", "omar_w", "stems_w",
                  "dyn_stem_traj_w", "acoustic_mrl_w", "cf_enc_s", "r_mu_s", "r_clap2_l_s", "r_mert_s"):
            views[k] = np.asarray(dv[k], dtype=np.float32)
    with np.load(p01_dir / ".cache_ug1k_vocal_p01.npz", allow_pickle=False) as dv:
        views["whisper_v"] = np.asarray(dv["emb_v"], dtype=np.float32)
    with np.load(p01_dir / "cf_cache" / "ug1k_622b_p01_cf_wave2_s7_c2l_cfenc.npz", allow_pickle=False) as dc:
        views["cf_main_s"] = np.asarray(dc["cf_main_s"], dtype=np.float32)
        views["cf_main_m"] = np.asarray(dc["cf_main_m"], dtype=np.float32)
        views["r_cf_main_s"] = np.asarray(dc["r_cf_main_s"], dtype=np.float32)

    # Load Qwen3-ASR-1.7B AuT embeddings (3 layers x mean/std x 1024)
    qwen_npz = outputs_root / "bet12_vocal_shootout" / "ug1k_v_qwen3_asr.npz"
    with np.load(qwen_npz, allow_pickle=False) as dq:
        hs = np.asarray(dq["hidden_mean_std"], dtype=np.float32)  # (17303, 3, 2, 1024)
    q_parts = [_l2_norm(hs[:, li, si, :]) for li in range(3) for si in range(2)]
    q_concat = _l2_norm(np.concatenate(q_parts, axis=1))
    views["qwen3_aut_w"] = _whiten_p01(q_concat, k=384, eps_ratio=0.01, seed=7)
    del hs, q_parts, q_concat
    gc.collect()
    print(f"[ug1k] views+qwen3 loaded t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # Load raw dynamics (for mix_db & acoustic stats)
    dyn_ug = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    views["dynamics_w"] = _whiten_p01(dyn_ug, k=min(16, dyn_ug.shape[1]), eps_ratio=0.02, seed=7)

    # 1. Score individual modalities via exact Woodbury Ridge on ug1k (1,000 users)
    mod_names = [
        "mu_s", "clap2_s", "clap2_l_s", "mert_s", "mert_std", "omar_w",
        "stems_w", "dyn_stem_traj_w", "acoustic_mrl_w", "whisper_v",
        "qwen3_aut_w", "cf_enc_s", "cf_main_s", "cf_main_m", "dynamics_w",
    ]
    mod_scores: dict[str, np.ndarray] = {}
    mod_val_scores: dict[str, np.ndarray] = {}
    mod_uug_table: dict[str, Any] = {}
    mod_genre_table: dict[str, dict[str, float]] = {}

    ug_masks: dict[str, np.ndarray | None] = {"all": None, "uug": uug_mask, "indie": indie_mask}
    for g in sorted(set(macro_genres)):
        ug_masks[f"g:{g}"] = macro_genres_arr == g

    # Keep only the views needed for composites in RAM to stay <2.6 GiB RSS
    keep_mods = {"mu_s", "clap2_s", "clap2_l_s", "mert_s", "stems_w", "whisper_v", "qwen3_aut_w", "cf_main_s", "cf_main_m"}
    for m in mod_names:
        E_rot, ev = _precompute_gram_eig(views[m])
        sc_te, _ = _woodbury_ridge_scores(E_rot, ev, c_items, lam=10.0, bg=3.0)
        sc_te = _zscore_rows(sc_te)
        if m in keep_mods:
            mod_scores[m] = sc_te
        if m in ("mu_s", "clap2_s", "clap2_l_s", "mert_s", "stems_w", "qwen3_aut_w", "cf_main_s", "cf_main_m"):
            sc_va, _ = _woodbury_ridge_scores(E_rot, ev, val_items, lam=10.0, bg=3.0)
            mod_val_scores[m] = _zscore_rows(sc_va)

        mm = _eval_multi_masks(sc_te, test_pools, test_targets, ug_masks)
        all_m, uug_m, ind_m = mm["all"], mm["uug"], mm["indie"]
        mod_uug_table[m] = {
            "all_ndcg20": round(all_m["ndcg20"], 5),
            "all_auc": round(all_m["roc_auc"], 5),
            "uug_ndcg20": round(uug_m["ndcg20"], 5),
            "uug_auc": round(uug_m["roc_auc"], 5),
            "indie_ndcg20": round(ind_m["ndcg20"], 5),
            "indie_auc": round(ind_m["roc_auc"], 5),
        }
        mod_genre_table[m] = {
            g: {"ndcg20": round(mm[f"g:{g}"]["ndcg20"], 5), "auc": round(mm[f"g:{g}"]["roc_auc"], 5)}
            for g in sorted(set(macro_genres))
        }
        if m not in keep_mods:
            del sc_te
    print(f"[ug1k] modalities done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # Composite baselines: PA 5-head, PA + AuT, and S1 (PA + Whisper + CF)
    sc_pa = _zscore_rows(
        0.30 * mod_scores["mu_s"] + 0.25 * mod_scores["clap2_s"] + 0.15 * mod_scores["clap2_l_s"]
        + 0.20 * mod_scores["mert_s"] + 0.10 * mod_scores["stems_w"]
    )
    sc_pa_aut = _zscore_rows(0.85 * sc_pa + 0.15 * mod_scores["qwen3_aut_w"])
    sc_s1 = _zscore_rows(0.45 * sc_pa + 0.08 * mod_scores["whisper_v"] + 0.35 * mod_scores["cf_main_s"] + 0.12 * mod_scores["cf_main_m"])
    sc_s1_aut = _zscore_rows(0.42 * sc_pa + 0.12 * mod_scores["qwen3_aut_w"] + 0.34 * mod_scores["cf_main_s"] + 0.12 * mod_scores["cf_main_m"])

    va_pa = _zscore_rows(
        0.30 * mod_val_scores["mu_s"] + 0.25 * mod_val_scores["clap2_s"] + 0.15 * mod_val_scores["clap2_l_s"]
        + 0.20 * mod_val_scores["mert_s"] + 0.10 * mod_val_scores["stems_w"]
    )
    va_cf = _zscore_rows(0.75 * mod_val_scores["cf_main_s"] + 0.25 * mod_val_scores["cf_main_m"])
    te_cf = _zscore_rows(0.75 * mod_scores["cf_main_s"] + 0.25 * mod_scores["cf_main_m"])

    # Recall & Oracle funnel for uug vs indie vs all + per-genre
    funnels = {
        "pa_5head_all": _subset_auc_and_ndcg(sc_pa, test_pools, test_targets),
        "pa_5head_uug": _subset_auc_and_ndcg(sc_pa, test_pools, test_targets, item_mask=uug_mask),
        "pa_5head_indie": _subset_auc_and_ndcg(sc_pa, test_pools, test_targets, item_mask=indie_mask),
        "pa_aut_all": _subset_auc_and_ndcg(sc_pa_aut, test_pools, test_targets),
        "pa_aut_uug": _subset_auc_and_ndcg(sc_pa_aut, test_pools, test_targets, item_mask=uug_mask),
        "s1_cf_all": _subset_auc_and_ndcg(sc_s1, test_pools, test_targets),
        "s1_cf_uug": _subset_auc_and_ndcg(sc_s1, test_pools, test_targets, item_mask=uug_mask),
        "s1_cf_indie": _subset_auc_and_ndcg(sc_s1, test_pools, test_targets, item_mask=indie_mask),
        "s1_aut_all": _subset_auc_and_ndcg(sc_s1_aut, test_pools, test_targets),
        "s1_aut_uug": _subset_auc_and_ndcg(sc_s1_aut, test_pools, test_targets, item_mask=uug_mask),
    }
    genre_funnels = {}
    for g in sorted(set(macro_genres)):
        gm = macro_genres_arr == g
        genre_funnels[g] = {
            "n_tracks": int(gm.sum()),
            "uug_frac": round(float((gm & uug_mask).sum() / max(gm.sum(), 1)), 4),
            "pa_5head": _subset_auc_and_ndcg(sc_pa, test_pools, test_targets, item_mask=gm),
            "pa_aut": _subset_auc_and_ndcg(sc_pa_aut, test_pools, test_targets, item_mask=gm),
            "s1_cf": _subset_auc_and_ndcg(sc_s1, test_pools, test_targets, item_mask=gm),
        }

    # 2. Geometry & Anti-Hub Forensics: ultra_underground vs indie_underground
    E_audio = _l2_norm(np.concatenate([views["mu_s"][:, :256], views["clap2_l_s"][:, :256], views["mert_s"][:, :256]], axis=1))
    # Audio-space distance to nearest high-support CF anchor (cf_train_pop >= 5)
    anchor_idx = np.where(cf_train_pop >= 5)[0]
    E_anc = E_audio[anchor_idx]
    nn_cf_cos = np.zeros(n_tracks, dtype=np.float32)
    nn_top10_cos = np.zeros(n_tracks, dtype=np.float32)
    bs = 2048
    for i in range(0, n_tracks, bs):
        blk = E_audio[i : i + bs]
        s_anc = blk @ E_anc.T
        # Exclude self if inside anchor_idx
        part = np.partition(s_anc, s_anc.shape[1] - 11, axis=1)[:, -11:]
        nn_cf_cos[i : i + bs] = np.sort(part, axis=1)[:, -2]  # nearest OTHER CF anchor
        nn_top10_cos[i : i + bs] = np.sort(part, axis=1)[:, :-1].mean(axis=1)

    # Artist depth per track
    _, inv_a, cnt_a = np.unique(arts, return_inverse=True, return_counts=True)
    art_depth = cnt_a[inv_a]

    # Mean score gap between uug hits vs indie top-20 false positives
    uug_hit_scores, uug_miss_scores, indie_fp_scores = [], [], []
    for ui in range(len(test_pools)):
        pool = test_pools[ui]
        tset = test_targets[ui]
        sc = sc_s1[ui, pool]
        top20 = set(pool[np.argsort(-sc)[:20]].tolist())
        for t in tset:
            if uug_mask[t]:
                if t in top20:
                    uug_hit_scores.append(float(sc_s1[ui, t]))
                else:
                    uug_miss_scores.append(float(sc_s1[ui, t]))
        for t in top20:
            if indie_mask[t] and t not in tset:
                indie_fp_scores.append(float(sc_s1[ui, t]))

    uug_geometry = {
        "n_uug_tracks": int(uug_mask.sum()),
        "n_indie_tracks": int(indie_mask.sum()),
        "cf_zero_play_frac_uug": round(float((cf_train_pop[uug_mask] == 0).mean()), 4),
        "cf_zero_play_frac_indie": round(float((cf_train_pop[indie_mask] == 0).mean()), 4),
        "median_cf_train_pop_uug": float(np.median(cf_train_pop[uug_mask])),
        "median_cf_train_pop_indie": float(np.median(cf_train_pop[indie_mask])),
        "mean_r_mu_s_uug": round(float(views["r_mu_s"][uug_mask].mean()), 5),
        "mean_r_mu_s_indie": round(float(views["r_mu_s"][indie_mask].mean()), 5),
        "mean_r_cf_main_s_uug": round(float(views["r_cf_main_s"][uug_mask].mean()), 5),
        "mean_r_cf_main_s_indie": round(float(views["r_cf_main_s"][indie_mask].mean()), 5),
        "mean_nn_cf_anchor_cos_uug": round(float(nn_cf_cos[uug_mask].mean()), 5),
        "mean_nn_cf_anchor_cos_indie": round(float(nn_cf_cos[indie_mask].mean()), 5),
        "mean_top10_cf_anchor_cos_uug": round(float(nn_top10_cos[uug_mask].mean()), 5),
        "mean_top10_cf_anchor_cos_indie": round(float(nn_top10_cos[indie_mask].mean()), 5),
        "mean_art_depth_uug": round(float(art_depth[uug_mask].mean()), 4),
        "mean_art_depth_indie": round(float(art_depth[indie_mask].mean()), 4),
        "mean_s1_score_uug_hits": round(float(np.mean(uug_hit_scores)), 4),
        "mean_s1_score_uug_misses": round(float(np.mean(uug_miss_scores)), 4),
        "mean_s1_score_indie_top20_fp": round(float(np.mean(indie_fp_scores)), 4),
    }

    # 3. $0 CU Mechanistic Tests on ultra_underground (val-tuned on ug_val_u!)
    # (a) Candidate-Side Epistemic CF-Trust Gating: downweight cf_main on low-density / OOD audio tracks
    best_gate = {"val_ndcg20": -1.0}
    nn_z = (nn_top10_cos - nn_top10_cos.mean()) / max(nn_top10_cos.std(), 1e-6)
    for slope in (0.5, 1.0, 2.0):
        for shift in (-1.0, -0.5, 0.0, 0.5):
            for base_w in (0.35, 0.45, 0.55):
                g_c = 1.0 / (1.0 + np.exp(-slope * (nn_z - shift)))
                w_c = (base_w * g_c).astype(np.float32)
                sc_v = (1.0 - w_c[None, :]) * va_pa + w_c[None, :] * va_cf
                vm = _subset_auc_and_ndcg(sc_v, val_pools, val_targets)
                if vm["ndcg20"] > best_gate["val_ndcg20"]:
                    best_gate = {"val_ndcg20": vm["ndcg20"], "slope": slope, "shift": shift, "base_w": base_w}
    g_best = 1.0 / (1.0 + np.exp(-best_gate["slope"] * (nn_z - best_gate["shift"])))
    w_best = (best_gate["base_w"] * g_best).astype(np.float32)
    sc_epistemic_gate = (1.0 - w_best[None, :]) * sc_pa + w_best[None, :] * te_cf
    # Compare vs static optimal base_w on val
    best_static_w, best_static_v = 0.45, -1.0
    for bw in (0.25, 0.35, 0.45, 0.55, 0.65):
        vm = _subset_auc_and_ndcg((1.0 - bw) * va_pa + bw * va_cf, val_pools, val_targets)
        if vm["ndcg20"] > best_static_v:
            best_static_v, best_static_w = vm["ndcg20"], bw
    sc_static_opt = (1.0 - best_static_w) * sc_pa + best_static_w * te_cf

    # (b) Non-linear Kernel Ridge (RBF) & Local Top-3 MaxSim residual on PA
    sc_rbf_pa = _zscore_rows(_kernel_ridge_scores(E_audio, c_items, kind="rbf", gamma=4.0, lam=1.0))
    sc_cospow_pa = _zscore_rows(_kernel_ridge_scores(E_audio, c_items, kind="cos_pow", power=2.0, lam=2.0))
    sc_maxsim_pa = _zscore_rows(_local_topk_maxsim_scores(E_audio, c_items, top_m=3, tau=0.08))
    sc_pa_plus_rbf = _zscore_rows(0.70 * sc_pa + 0.30 * sc_rbf_pa)
    sc_pa_plus_maxsim = _zscore_rows(0.80 * sc_pa + 0.20 * sc_maxsim_pa)

    # (c) Audio-only unsupervised sub-manifold local ZCA (K=8) for Slice (ii) instrumental genres!
    sc_local_zca = _cluster_local_whitened_scores(E_audio, c_items, n_clusters=8, k_local=128, eps_ratio=0.02, seed=7)
    sc_pa_plus_loczca = _zscore_rows(0.75 * sc_pa + 0.25 * sc_local_zca)

    # 4. Within-Genre Effective Rank (PR) & Anisotropy Test (Slice ii)
    within_genre_geom: dict[str, Any] = {}
    for g in sorted(set(macro_genres)):
        gm = macro_genres_arr == g
        within_genre_geom[g] = {}
        for view_k in ("mu_s", "clap2_l_s", "mert_s", "omar_w", "stems_w", "qwen3_aut_w", "cf_main_s"):
            pr, pc1, mcos = _participation_ratio(views[view_k][gm])
            within_genre_geom[g][view_k] = {"pr": round(pr, 2), "pc1": round(pc1, 4), "mean_cos": round(mcos, 4)}

    mechanistic_ug1k = {
        "static_pa_cf_opt": {
            "w_cf": best_static_w,
            "all": _subset_auc_and_ndcg(sc_static_opt, test_pools, test_targets),
            "uug": _subset_auc_and_ndcg(sc_static_opt, test_pools, test_targets, item_mask=uug_mask),
        },
        "epistemic_cf_trust_gate": {
            "params": best_gate,
            "mean_w_cf_uug": round(float(w_best[uug_mask].mean()), 4),
            "mean_w_cf_indie": round(float(w_best[indie_mask].mean()), 4),
            "all": _subset_auc_and_ndcg(sc_epistemic_gate, test_pools, test_targets),
            "uug": _subset_auc_and_ndcg(sc_epistemic_gate, test_pools, test_targets, item_mask=uug_mask),
        },
        "pa_rbf_kernel_solo": {
            "all": _subset_auc_and_ndcg(sc_rbf_pa, test_pools, test_targets),
            "uug": _subset_auc_and_ndcg(sc_rbf_pa, test_pools, test_targets, item_mask=uug_mask),
        },
        "pa_cospow2_solo": {
            "all": _subset_auc_and_ndcg(sc_cospow_pa, test_pools, test_targets),
            "uug": _subset_auc_and_ndcg(sc_cospow_pa, test_pools, test_targets, item_mask=uug_mask),
        },
        "pa_plus_rbf_blend": {
            "all": _subset_auc_and_ndcg(sc_pa_plus_rbf, test_pools, test_targets),
            "uug": _subset_auc_and_ndcg(sc_pa_plus_rbf, test_pools, test_targets, item_mask=uug_mask),
        },
        "pa_plus_local_maxsim": {
            "all": _subset_auc_and_ndcg(sc_pa_plus_maxsim, test_pools, test_targets),
            "uug": _subset_auc_and_ndcg(sc_pa_plus_maxsim, test_pools, test_targets, item_mask=uug_mask),
        },
        "pa_plus_submanifold_local_zca": {
            "all": _subset_auc_and_ndcg(sc_pa_plus_loczca, test_pools, test_targets),
            "uug": _subset_auc_and_ndcg(sc_pa_plus_loczca, test_pools, test_targets, item_mask=uug_mask),
            "jazz_ambient_exp": _subset_auc_and_ndcg(
                sc_pa_plus_loczca, test_pools, test_targets, item_mask=(macro_genres_arr == "jazz_ambient_exp")
            ),
            "electronic_idm_dnb": _subset_auc_and_ndcg(
                sc_pa_plus_loczca, test_pools, test_targets, item_mask=(macro_genres_arr == "electronic_idm_dnb")
            ),
        },
        "submanifold_local_zca_solo": {
            "all": _subset_auc_and_ndcg(sc_local_zca, test_pools, test_targets),
            "jazz_ambient_exp": _subset_auc_and_ndcg(
                sc_local_zca, test_pools, test_targets, item_mask=(macro_genres_arr == "jazz_ambient_exp")
            ),
            "electronic_idm_dnb": _subset_auc_and_ndcg(
                sc_local_zca, test_pools, test_targets, item_mask=(macro_genres_arr == "electronic_idm_dnb")
            ),
        },
    }

    raw_mu_ug = np.asarray(np.load(ug_dir / "embeddings_v2" / "mulan.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    w_mu_raw = PCAWhitener.fit(raw_mu_ug, k=256, lam=1e-4, power=0.5, drop_pc1=False, seed=7)
    z_pre_l2 = w_mu_raw.transform(raw_mu_ug, l2_norm=False)
    atyp_maha_sq = np.sum(z_pre_l2 * z_pre_l2, axis=1).astype(np.float64)
    uug_geometry["atyp_maha_sq_uug_mean"] = round(float(atyp_maha_sq[uug_mask].mean()), 3)
    uug_geometry["atyp_maha_sq_indie_mean"] = round(float(atyp_maha_sq[indie_mask].mean()), 3)
    uug_geometry["atyp_maha_sq_spearman_vs_cf_pop"] = round(float(spearmanr(atyp_maha_sq, cf_train_pop).statistic), 4)
    uug_geometry["atyp_maha_sq_spearman_vs_nn_cos"] = round(float(spearmanr(atyp_maha_sq, nn_top10_cos).statistic), 4)

    print(f"[ug1k] complete t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)
    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "funnels": funnels,
        "genre_funnels": genre_funnels,
        "uug_geometry": uug_geometry,
        "modality_uug_table": mod_uug_table,
        "modality_genre_table": mod_genre_table,
        "within_genre_geometry": within_genre_geom,
        "mechanistic_ug1k": mechanistic_ug1k,
    }


def _top_k_csr(mat: np.ndarray, k: int = 80) -> csr_matrix:
    """Prune positive matrix to top-k entries per row as memory-lean CSR (~10 MB for 10k items)."""
    n = mat.shape[0]
    rows_l, cols_l, vals_l = [], [], []
    for i in range(n):
        r = mat[i]
        nz = np.where(r > 1e-6)[0]
        if len(nz) == 0:
            continue
        if len(nz) > k:
            top = nz[np.argpartition(-r[nz], k - 1)[:k]]
        else:
            top = nz
        rows_l.append(np.full(len(top), i, dtype=np.int32))
        cols_l.append(top.astype(np.int32))
        vals_l.append(r[top].astype(np.float32))
    if not rows_l:
        return csr_matrix((n, n), dtype=np.float32)
    return csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, n), dtype=np.float32)


def _fit_ease_and_multihop_cf(
    t_ptr: np.ndarray,
    t_idx: np.ndarray,
    t_cnt: np.ndarray,
    n_items: int,
    *,
    lam: float = 500.0,
) -> tuple[np.ndarray, csr_matrix, csr_matrix]:
    """Memory-lean (<600 MB peak) train-only EASE^R B (float32) + sparse CSR 2-hop S2 & 3-hop PPR."""
    n_users = len(t_ptr) - 1
    rows = np.repeat(np.arange(n_users, dtype=np.int32), np.diff(t_ptr))
    vals = np.log1p(np.maximum(t_cnt.astype(np.float32), 0.0))
    X = csr_matrix((vals, (rows, t_idx.astype(np.int32))), shape=(n_users, n_items), dtype=np.float32)
    G = (X.T @ X).toarray().astype(np.float32)
    del X, rows, vals
    G[np.diag_indices(n_items)] += np.float32(lam)
    # In-place float32 Cholesky + block-wise inverse (avoids 1.7 GB float64 inv spike!)
    c_fac = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
    B32 = np.empty((n_items, n_items), dtype=np.float32)
    blk = 1024
    for s in range(0, n_items, blk):
        e = min(s + blk, n_items)
        rhs = np.zeros((n_items, e - s), dtype=np.float32)
        rhs[np.arange(s, e), np.arange(e - s)] = 1.0
        P_blk = cho_solve(c_fac, rhs, check_finite=False)
        diag_blk = np.maximum(P_blk[np.arange(s, e), np.arange(e - s)], 1e-12)
        B32[:, s:e] = -(P_blk / diag_blk[None, :])
    del G, c_fac
    gc.collect()
    np.fill_diagonal(B32, 0.0)

    # Sparse top-80 positive transition matrix for fast low-RAM 2-hop & 3-hop PPR
    S1_raw = _top_k_csr(np.maximum(B32, 0.0), k=80)
    deg = np.maximum(np.asarray(S1_raw.sum(axis=1)).ravel(), 1e-6)
    inv_sqrt = (1.0 / np.sqrt(deg)).astype(np.float32)
    D_inv = csr_matrix((inv_sqrt, (np.arange(n_items), np.arange(n_items))), shape=(n_items, n_items), dtype=np.float32)
    S1 = (D_inv @ S1_raw @ D_inv).tocsr()
    del S1_raw, D_inv
    S2 = (S1 @ S1).tocsr()
    S2.setdiag(0.0)
    S2.eliminate_zeros()
    S3 = (S1 @ S2).tocsr()
    S3.setdiag(0.0)
    S3.eliminate_zeros()
    PPR = (0.55 * S1 + 0.30 * S2 + 0.15 * S3).tocsr()
    del S1, S3
    return B32, S2, PPR


def run_bench_p6_slices(data_root: Path, outputs_root: Path) -> dict[str, Any]:
    """Slices (ii-b) bench_p6 instrumental features, (iii) light_25_40, and (iv) acoustic-disconnect worst-100."""
    t0 = time.perf_counter()
    bdir = data_root / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _genre_probs, track_dom_genre = load_catalog_meta_and_genres(bdir)
    arts = canonicalize_entity_artist_ids(
        np.asarray(pack.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    n_tracks = len(arts)
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts
    )
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        t_ptr_40k = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx_40k = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt_40k = np.asarray(d["t_cnt"], dtype=np.int32)
        meta_p = json.loads(bytes(d["meta_json"]).decode("utf-8"))
        assert meta_p["zero_overlap_verified"] is True
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz, held_r6, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100,
        seed=9001, track_artist_id_override=arts
    )
    val_orig_ids = train_orig_ids[val_local_ids]
    assert set(val_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    c_train = [u["c_train_items"] for u in eval_users]
    c_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]
    c_targets = [u["c_test_tracks"] for u in eval_users]
    v_train = [u["c_train_items"] for u in val_users]
    v_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    v_targets = [u["c_test_tracks"] for u in val_users]
    pop_prior = np.maximum(pop_p6, 0.0) + 1e-6

    # Canonical user length buckets from sample_stratified_1k_users
    test_lens = np.array([len(u["c_test_tracks"]) for u in eval_users], dtype=np.int64)
    bucket_order = ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p")
    buckets = {
        b: np.array([i for i, u in enumerate(eval_users) if u["activity_bucket"] == b], dtype=np.int64)
        for b in bucket_order
    }
    val_buckets = {
        b: np.array([i for i, u in enumerate(val_users) if u["activity_bucket"] == b], dtype=np.int64)
        for b in bucket_order
    }

    # Load cached P0-1 views + #714 scores + inductive CF
    p01_dir = outputs_root / "p01_whitening_reeval"
    views: dict[str, np.ndarray] = {}
    with np.load(p01_dir / ".cache_p6_views_p01.npz", allow_pickle=False) as dv:
        for k in ("mu_s", "clap2_s", "clap2_l_s", "mert_s", "mert_std", "omar_w", "stems_w",
                  "dyn_stem_traj_w", "acoustic_mrl_w", "cf_enc_s"):
            views[k] = np.asarray(dv[k], dtype=np.float32)
    with np.load(p01_dir / ".cache_p6_vocal_p01.npz", allow_pickle=False) as dv:
        views["whisper_v"] = np.asarray(dv["emb_v"], dtype=np.float32)
    with np.load(p01_dir / "cf_cache" / "p6_622b_p01_cf_wave2_s7_c2l_cfenc.npz", allow_pickle=False) as dc:
        views["cf_main_s"] = np.asarray(dc["cf_main_s"], dtype=np.float32)
        views["cf_main_m"] = np.asarray(dc["cf_main_m"], dtype=np.float32)
    with np.load(p01_dir / ".cache_p6_714_cold_scores.npz", allow_pickle=False) as ds:
        sc_714_cold = np.asarray(ds["sc_cold"], dtype=np.float32)
    with np.load(p01_dir / ".cache_p6_714_s1_cold.npz", allow_pickle=False) as ds:
        s1_714_cold = np.asarray(ds["s1_cold"], dtype=np.float32)

    # --- SLICE (ii-b): Fine-grained untapped raw audio features on bench_p6 electronic & jazz ---
    ev2 = bdir / "embeddings_v2"
    raw_stems = np.load(ev2 / "omar_stems.npy", mmap_mode="r")  # (10247, 3, 4, 3, 1024)
    raw_temp = np.load(ev2 / "omar_temporal.npy", mmap_mode="r")  # (10247, 3, 6, 3, 1024)
    raw_mert = np.load(ev2 / "mert_330m.npy", mmap_mode="r")  # (10247, 3, 3, 1024)
    raw_mert_std = np.asarray(np.load(ev2 / "mert_330m_std.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    raw_audiobox = np.asarray(np.load(ev2 / "audiobox_aesthetics.npy", mmap_mode="r"), dtype=np.float32)  # (N,3,4)
    raw_dyn12 = np.asarray(np.load(ev2 / "dynamicity_12d.npy", mmap_mode="r"), dtype=np.float32)
    raw_dyn16 = np.asarray(np.load(ev2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    raw_stem_act = np.asarray(np.load(ev2 / "stem_active.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)

    fine_feats: dict[str, np.ndarray] = {}
    stem_names = ("drums", "bass", "other", "vocals")
    for si, sname in enumerate(stem_names):
        # Average across 3 chunks and 3 layers per stem -> (10247, 1024)
        st = np.asarray(raw_stems[:, :, si, :, :], dtype=np.float32).mean(axis=(1, 2))
        fine_feats[f"stem_{sname}"] = _whiten_p01(st, k=256, eps_ratio=0.01, seed=7 + si)
    # Layer-wise MERT (early acoustic L0 vs mid L1 vs late semantic L2)
    for li in range(3):
        ml = np.asarray(raw_mert[:, :, li, :], dtype=np.float32).mean(axis=1)
        fine_feats[f"mert_L{li}"] = _whiten_p01(ml, k=256, eps_ratio=0.01, seed=20 + li)
    fine_feats["raw_mert_std"] = _whiten_p01(raw_mert_std, k=256, eps_ratio=0.01, seed=25)
    # Temporal trajectory features from omar_temporal (mean, std across 6 sub-tokens, late-minus-early delta)
    t_sub = np.asarray(raw_temp[:, :, :, 1, :], dtype=np.float32).mean(axis=1)  # (N, 6, 1024) mid layer
    t_std = t_sub.std(axis=1)
    t_delta = t_sub[:, -2:, :].mean(axis=1) - t_sub[:, :2, :].mean(axis=1)
    fine_feats["omar_temp_std"] = _whiten_p01(t_std, k=256, eps_ratio=0.01, seed=31)
    fine_feats["omar_temp_delta"] = _whiten_p01(t_delta, k=256, eps_ratio=0.01, seed=32)
    del t_sub, t_std, t_delta
    # Production aesthetics + dynamicity + dynamics + stem activity
    ab_feat = np.concatenate([raw_audiobox.mean(axis=1), raw_audiobox.std(axis=1), raw_dyn12, raw_dyn16, raw_stem_act], axis=1)
    fine_feats["craft_ab_dyn_40d"] = _whiten_p01(ab_feat, k=min(40, ab_feat.shape[1]), eps_ratio=0.02, seed=40)
    fine_feats["audiobox_8d"] = _whiten_p01(
        np.concatenate([raw_audiobox.mean(axis=1), raw_audiobox.std(axis=1)], axis=1), k=8, eps_ratio=0.02, seed=41
    )
    gc.collect()

    dom_genre_arr = np.asarray([MACRO_GENRES[int(i)] for i in track_dom_genre])
    # Also compute baseline PA 5-head on bench_p6
    pa_scores_parts = {}
    for k in ("mu_s", "clap2_s", "clap2_l_s", "mert_s", "stems_w", "whisper_v", "cf_main_s"):
        er, ev = _precompute_gram_eig(views[k])
        sc_k, _ = _woodbury_ridge_scores(er, ev, c_train, lam=10.0, bg=3.0)
        pa_scores_parts[k] = _zscore_rows(sc_k)
    sc_pa_p6 = _zscore_rows(
        0.30 * pa_scores_parts["mu_s"] + 0.25 * pa_scores_parts["clap2_s"] + 0.15 * pa_scores_parts["clap2_l_s"]
        + 0.20 * pa_scores_parts["mert_s"] + 0.10 * pa_scores_parts["stems_w"]
    )

    p6_genre_fine_table: dict[str, Any] = {}
    target_genres = ("electronic", "jazz_classical_world", "metal_punk", "pop", "rock_indie", "hiphop_rnb")
    # Evaluate baseline PA and each fine feature solo + blended (0.85 PA + 0.15 feat) on each genre
    p6_g_masks: dict[str, np.ndarray | None] = {"all": None}
    for g in target_genres:
        p6_g_masks[g] = dom_genre_arr == g
    m_pa_p6 = _eval_multi_masks(sc_pa_p6, c_pools, c_targets, p6_g_masks, arts=arts, cap=2)
    m_714_s1 = _eval_multi_masks(s1_714_cold, c_pools, c_targets, p6_g_masks, arts=arts, cap=2)
    p6_genre_fine_table["baseline_pa_5head"] = {g: m_pa_p6[g] for g in target_genres}
    p6_genre_fine_table["baseline_714_s1"] = {g: m_714_s1[g] for g in target_genres}
    for fname, emb in fine_feats.items():
        er, ev = _precompute_gram_eig(emb)
        sc_f, _ = _woodbury_ridge_scores(er, ev, c_train, lam=10.0, bg=3.0)
        sc_f = _zscore_rows(sc_f)
        sc_blend = _zscore_rows(0.85 * sc_pa_p6 + 0.15 * sc_f)
        mf = _eval_multi_masks(sc_f, c_pools, c_targets, p6_g_masks, arts=arts, cap=2)
        mb = _eval_multi_masks(sc_blend, c_pools, c_targets, p6_g_masks, arts=arts, cap=2)
        p6_genre_fine_table[fname] = {
            "all_solo": mf["all"],
            "all_blend_pa": mb["all"],
            "by_genre_solo_auc": {g: round(mf[g]["roc_auc"], 5) for g in target_genres},
            "by_genre_blend_ndcg20": {g: round(mb[g]["ndcg20"], 5) for g in target_genres},
            "by_genre_blend_auc": {g: round(mb[g]["roc_auc"], 5) for g in target_genres},
        }
    print(f"[p6] fine genre feats done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # --- SLICE (iii): light_25_40 (-514 bps AUC, 38.8% zero-hit, 7.6x inverted calibration) ---
    bucket_funnel_714: dict[str, Any] = {}
    bucket_funnel_s1: dict[str, Any] = {}
    top1_z_by_b, p1_by_b = [], []
    for bname, uidxs in buckets.items():
        m714 = _subset_auc_and_ndcg(sc_714_cold, c_pools, c_targets, arts=arts, cap=2, user_indices=uidxs)
        ms1 = _subset_auc_and_ndcg(s1_714_cold, c_pools, c_targets, arts=arts, cap=2, user_indices=uidxs)
        # Compute mean top1_z on pool for zscore_rows(sc_714_cold)
        sc_z = _zscore_rows(sc_714_cold)
        t1z = [float(sc_z[ui, c_pools[ui]].max()) for ui in uidxs]
        m714["mean_top1_z"] = round(float(np.mean(t1z)), 4)
        m714["zero_hit20_frac"] = round(1.0 - m714["hit20"], 4)
        m714["mean_n_test_tracks"] = round(float(test_lens[uidxs].mean()), 2)
        m714["median_n_test_tracks"] = float(np.median(test_lens[uidxs]))
        bucket_funnel_714[bname] = m714
        bucket_funnel_s1[bname] = ms1
        top1_z_by_b.append(m714["mean_top1_z"])
        p1_by_b.append(m714["p_at_1"])

    # Anatomy of light_25_40 zero-hit vs hit users
    E_audio_p6 = _l2_norm(
        np.concatenate([views["mu_s"][:, :256], views["clap2_l_s"][:, :256], views["mert_s"][:, :256]], axis=1)
    )
    light_zero_stats, light_hit_stats = [], []
    for ui in buckets["light_25_40"]:
        pool = c_pools[ui]
        tset = c_targets[ui]
        sc = sc_714_cold[ui, pool]
        ranked = pool[np.argsort(-sc)]
        # cap=2 top20
        counts: dict[int, int] = {}
        top20 = []
        for tid in ranked:
            a = int(arts[tid])
            if counts.get(a, 0) < 2:
                counts[a] = counts.get(a, 0) + 1
                top20.append(int(tid))
                if len(top20) == 20:
                    break
        is_hit = any(t in tset for t in top20)
        tr_idx = np.asarray(c_train[ui][0], dtype=np.int64)
        te_idx = np.asarray(list(tset), dtype=np.int64)
        # Audio coherence & spectral entropy
        X_tr = E_audio_p6[tr_idx]
        X_te = E_audio_p6[te_idx]
        cos_mat = X_te @ X_tr.T
        mean_cos = float(cos_mat.mean())
        max_cos = float(cos_mat.max(axis=1).mean())
        top3_cos = float(np.sort(cos_mat, axis=1)[:, -min(3, cos_mat.shape[1]):].mean())
        sv = np.linalg.svd(X_tr - X_tr.mean(axis=0, keepdims=True), compute_uv=False)
        sv2 = (sv * sv) / max(float(np.sum(sv * sv)), 1e-12)
        h_u = float(-np.sum(sv2 * np.log(np.maximum(sv2, 1e-12))))
        rec = {
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "n_train_art": len(set(arts[tr_idx].tolist())),
            "mean_train_pop": float(pop_p6[tr_idx].mean()),
            "mean_test_pop": float(pop_p6[te_idx].mean()),
            "mean_audio_cos": mean_cos,
            "top3_audio_cos": top3_cos,
            "max_audio_cos": max_cos,
            "spectral_entropy": h_u,
            "hit200": float(any(int(t) in tset for t in ranked[:200])),
            "hit500": float(any(int(t) in tset for t in ranked[:500])),
        }
        (light_hit_stats if is_hit else light_zero_stats).append(rec)

    def _agg_recs(recs: list[dict[str, float]]) -> dict[str, float]:
        if not recs:
            return {}
        return {k: round(float(np.mean([r[k] for r in recs])), 4) for k in recs[0]}

    # Direct $0 CU Mechanistic Tests on light_25_40 (strictly tuned on val_users n=600!)
    # Use joint 512-d whitened space [audio + cf_main] so we can compute exact Woodbury post_var & LOO cleanly
    E_s1_512 = _whiten_p01(
        np.concatenate([views["mu_s"][:, :192], views["clap2_l_s"][:, :192], views["mert_s"][:, :128], views["cf_main_s"][:, :384]], axis=1),
        k=512, eps_ratio=0.015, seed=7,
    )
    E_s1_rot, ev_s1 = _precompute_gram_eig(E_s1_512)
    # Baseline fixed Ridge (lam=10, bg=3) + exact posterior variance
    va_base, va_var = _woodbury_ridge_scores(E_s1_rot, ev_s1, v_train, lam=10.0, bg=3.0, return_post_var=True)
    te_base, te_var = _woodbury_ridge_scores(E_s1_rot, ev_s1, c_train, lam=10.0, bg=3.0, return_post_var=True)
    assert va_var is not None and te_var is not None

    # Test 1: Val-tuned per-bucket (lam, bg) + subspace truncation top_k_pcs(L)
    best_bucket_cfg: dict[str, dict[str, float]] = {}
    te_lam_arr = np.full(len(eval_users), 10.0, dtype=np.float64)
    te_bg_arr = np.full(len(eval_users), 3.0, dtype=np.float64)
    for bname, v_uidxs in val_buckets.items():
        sub_v_train = [v_train[i] for i in v_uidxs]
        sub_v_pools = [v_pools[i] for i in v_uidxs]
        sub_v_targets = [v_targets[i] for i in v_uidxs]
        best_v = {"ndcg20": -1.0, "lam": 10.0, "bg": 3.0}
        for lam_c in (3.0, 10.0, 30.0, 100.0):
            for bg_c in (1.0, 3.0, 10.0):
                sc_v, _ = _woodbury_ridge_scores(E_s1_rot, ev_s1, sub_v_train, lam=lam_c, bg=bg_c)
                m = _subset_auc_and_ndcg(sc_v, sub_v_pools, sub_v_targets, arts=arts, cap=2)
                if m["ndcg20"] > best_v["ndcg20"]:
                    best_v = {"ndcg20": m["ndcg20"], "lam": lam_c, "bg": bg_c, "auc": m["roc_auc"]}
        best_bucket_cfg[bname] = best_v
        te_lam_arr[buckets[bname]] = best_v["lam"]
        te_bg_arr[buckets[bname]] = best_v["bg"]
    te_len_adapt, _ = _woodbury_ridge_scores(
        E_s1_rot, ev_s1, c_train, lam_per_user=te_lam_arr, bg_per_user=te_bg_arr
    )
    va_lam_arr = np.full(len(val_users), 10.0, dtype=np.float64)
    va_bg_arr = np.full(len(val_users), 3.0, dtype=np.float64)
    for bname, v_uidxs in val_buckets.items():
        va_lam_arr[v_uidxs] = best_bucket_cfg[bname]["lam"]
        va_bg_arr[v_uidxs] = best_bucket_cfg[bname]["bg"]
    va_len_adapt, _ = _woodbury_ridge_scores(
        E_s1_rot, ev_s1, v_train, lam_per_user=va_lam_arr, bg_per_user=va_bg_arr
    )

    # Test 2: Closed-form per-user LOO-CV lambda selection
    te_gcv, te_gcv_lams = _woodbury_gcv_loo_ridge(E_s1_rot, ev_s1, c_train, bg=3.0)
    va_gcv, _ = _woodbury_gcv_loo_ridge(E_s1_rot, ev_s1, v_train, bg=3.0)

    # Test 3: Low-rank subspace truncation specifically for light_25_40 (k=64, 128, 256 vs 512)
    light_subspace_sweep = {}
    for k_pc in (64, 128, 192, 256, 384, 512):
        sc_k, _ = _woodbury_ridge_scores(E_s1_rot, ev_s1, [c_train[i] for i in buckets["light_25_40"]], lam=10.0, bg=3.0, top_k_pcs=k_pc)
        light_subspace_sweep[str(k_pc)] = _subset_auc_and_ndcg(
            sc_k, [c_pools[i] for i in buckets["light_25_40"]], [c_targets[i] for i in buckets["light_25_40"]], arts=arts, cap=2
        )

    # Test 4: Exact Bayesian Posterior Predictive Calibration (BayesCal) tuned on val_users!
    # raw score / sqrt(tau0^2 + kappa * post_var) after centering per-user background mean
    va_mu = va_base.mean(axis=1, keepdims=True)
    te_mu = te_base.mean(axis=1, keepdims=True)
    best_bcal = {"bpp": 999.0}
    for tau0 in (0.02, 0.06, 0.15):
        for kappa in (0.0, 0.5, 2.0, 8.0):
            s_v = (va_base - va_mu) / np.sqrt(tau0 * tau0 + kappa * np.maximum(va_var, 0.0))
            s_t = (te_base - te_mu) / np.sqrt(tau0 * tau0 + kappa * np.maximum(te_var, 0.0))
            half = len(val_users) // 2
            bpp_v = compute_disjoint_bits_per_play(
                s_v[:half], v_pools[:half], v_targets[:half],
                s_v[half:], v_pools[half:], v_targets[half:], pop_prior=pop_prior,
            )["bits_per_play"]
            if bpp_v < best_bcal["bpp"]:
                best_bcal = {"bpp": float(bpp_v), "tau0": tau0, "kappa": kappa}
                best_bcal_va = s_v
                best_bcal_te = s_t
    print(f"[p6] light_25_40 + bayesCal done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    bpp_base_z = compute_disjoint_bits_per_play(
        _zscore_rows(va_base), v_pools, v_targets, _zscore_rows(te_base), c_pools, c_targets, pop_prior=pop_prior
    )
    bpp_base_raw = compute_disjoint_bits_per_play(
        va_base, v_pools, v_targets, te_base, c_pools, c_targets, pop_prior=pop_prior
    )
    bpp_bcal = compute_disjoint_bits_per_play(
        best_bcal_va, v_pools, v_targets, best_bcal_te, c_pools, c_targets, pop_prior=pop_prior
    )
    bpp_len_adapt = compute_disjoint_bits_per_play(
        va_len_adapt, v_pools, v_targets, te_len_adapt, c_pools, c_targets, pop_prior=pop_prior
    )

    # Check cross-user calibration Spearman(top1_score, P@1) across all 1,000 users & 4 buckets
    def _cal_spearman(sc_mat: np.ndarray) -> dict[str, Any]:
        t1_sc, t1_hit = [], []
        b_sc, b_p1 = {}, {}
        for bname, uidxs in buckets.items():
            bs_l, bp_l = [], []
            for ui in uidxs:
                p = c_pools[ui]
                idx_top = p[int(np.argmax(sc_mat[ui, p]))]
                v = float(sc_mat[ui, idx_top])
                h = 1.0 if int(idx_top) in c_targets[ui] else 0.0
                t1_sc.append(v)
                t1_hit.append(h)
                bs_l.append(v)
                bp_l.append(h)
            b_sc[bname] = round(float(np.mean(bs_l)), 4)
            b_p1[bname] = round(float(np.mean(bp_l)), 4)
        rho_all = float(spearmanr(t1_sc, t1_hit).statistic)
        rho_b = float(spearmanr([b_sc[k] for k in buckets], [b_p1[k] for k in buckets]).statistic)
        return {"user_spearman_top1_p1": round(rho_all, 4), "bucket_spearman": round(rho_b, 4), "bucket_top1_score": b_sc, "bucket_p1": b_p1}

    # Test 5: Non-linear Kernel Ridge (RBF) on E_s1_512 for light_25_40
    te_rbf_s1 = _kernel_ridge_scores(E_s1_512, c_train, kind="rbf", gamma=3.5, lam=1.0)
    va_rbf_s1 = _kernel_ridge_scores(E_s1_512, v_train, kind="rbf", gamma=3.5, lam=1.0)
    bpp_rbf_s1 = compute_disjoint_bits_per_play(va_rbf_s1, v_pools, v_targets, te_rbf_s1, c_pools, c_targets, pop_prior=pop_prior)

    light_25_40_results = {
        "bucket_funnels_714": bucket_funnel_714,
        "bucket_funnels_s1": bucket_funnel_s1,
        "light_zero_hit_anatomy": {"n": len(light_zero_stats), "stats": _agg_recs(light_zero_stats)},
        "light_hit_anatomy": {"n": len(light_hit_stats), "stats": _agg_recs(light_hit_stats)},
        "val_tuned_bucket_lam_bg": best_bucket_cfg,
        "gcv_loo_mean_lam_by_bucket": {b: round(float(te_gcv_lams[u].mean()), 2) for b, u in buckets.items()},
        "light_subspace_pc_sweep": {k: {"ndcg20": round(v["ndcg20"], 5), "auc": round(v["roc_auc"], 5)} for k, v in light_subspace_sweep.items()},
        "models_comparison": {
            "ridge_fixed_zscore": {
                "all": _subset_auc_and_ndcg(_zscore_rows(te_base), c_pools, c_targets, arts=arts, cap=2),
                "light_25_40": _subset_auc_and_ndcg(_zscore_rows(te_base), c_pools, c_targets, arts=arts, cap=2, user_indices=buckets["light_25_40"]),
                "bpp": round(float(bpp_base_z["bits_per_play"]), 5),
                "cal": _cal_spearman(_zscore_rows(te_base)),
            },
            "ridge_fixed_raw": {
                "all": _subset_auc_and_ndcg(te_base, c_pools, c_targets, arts=arts, cap=2),
                "light_25_40": _subset_auc_and_ndcg(te_base, c_pools, c_targets, arts=arts, cap=2, user_indices=buckets["light_25_40"]),
                "bpp": round(float(bpp_base_raw["bits_per_play"]), 5),
                "cal": _cal_spearman(te_base),
            },
            "ridge_len_adaptive_lam_bg": {
                "all": _subset_auc_and_ndcg(te_len_adapt, c_pools, c_targets, arts=arts, cap=2),
                "light_25_40": _subset_auc_and_ndcg(te_len_adapt, c_pools, c_targets, arts=arts, cap=2, user_indices=buckets["light_25_40"]),
                "bpp": round(float(bpp_len_adapt["bits_per_play"]), 5),
                "cal": _cal_spearman(te_len_adapt),
            },
            "ridge_gcv_loo_per_user": {
                "all": _subset_auc_and_ndcg(te_gcv, c_pools, c_targets, arts=arts, cap=2),
                "light_25_40": _subset_auc_and_ndcg(te_gcv, c_pools, c_targets, arts=arts, cap=2, user_indices=buckets["light_25_40"]),
            },
            "bayescal_cholesky_post_var": {
                "val_params": {k: v for k, v in best_bcal.items() if k != "bpp"},
                "all": _subset_auc_and_ndcg(best_bcal_te, c_pools, c_targets, arts=arts, cap=2),
                "light_25_40": _subset_auc_and_ndcg(best_bcal_te, c_pools, c_targets, arts=arts, cap=2, user_indices=buckets["light_25_40"]),
                "bpp": round(float(bpp_bcal["bits_per_play"]), 5),
                "cal": _cal_spearman(best_bcal_te),
            },
            "rbf_kernel_ridge": {
                "all": _subset_auc_and_ndcg(te_rbf_s1, c_pools, c_targets, arts=arts, cap=2),
                "light_25_40": _subset_auc_and_ndcg(te_rbf_s1, c_pools, c_targets, arts=arts, cap=2, user_indices=buckets["light_25_40"]),
                "bpp": round(float(bpp_rbf_s1["bits_per_play"]), 5),
                "cal": _cal_spearman(te_rbf_s1),
            },
        },
    }

    # Free large light_25_40 score/variance arrays BEFORE EASE^R + multi-hop CF to keep RSS <= 2.6 GiB
    del va_base, te_base, va_var, te_var, best_bcal_va, best_bcal_te, te_len_adapt, va_len_adapt
    del te_gcv, va_gcv, te_rbf_s1, va_rbf_s1, pa_scores_parts, E_s1_512, E_s1_rot
    gc.collect()

    # --- SLICE (iv): Acoustic-Disconnect Worst-100 (train_test_audio_cos ~ 0.01) ---
    # Compute train_test_audio_cos (mean, top3, max) across all 1,000 users
    u_mean_cos = np.zeros(len(eval_users), dtype=np.float32)
    u_top3_cos = np.zeros(len(eval_users), dtype=np.float32)
    u_max_cos = np.zeros(len(eval_users), dtype=np.float32)
    for ui in range(len(eval_users)):
        tr_idx = np.asarray(c_train[ui][0], dtype=np.int64)
        te_idx = np.asarray(list(c_targets[ui]), dtype=np.int64)
        cm = E_audio_p6[te_idx] @ E_audio_p6[tr_idx].T
        u_mean_cos[ui] = float(cm.mean())
        u_top3_cos[ui] = float(np.sort(cm, axis=1)[:, -min(3, cm.shape[1]):].mean())
        u_max_cos[ui] = float(cm.max(axis=1).mean())

    worst100_cos = np.argsort(u_mean_cos)[:100]
    best100_cos = np.argsort(u_mean_cos)[-100:]

    # Fit exact train-only EASE^R (float32), sparse 2-hop S2, and sparse 3-hop PPR on ext_lb_train_40k
    B_ease, S2_cf, PPR_cf = _fit_ease_and_multihop_cf(t_ptr_40k, t_idx_40k, t_cnt_40k, n_tracks, lam=500.0)
    print(f"[p6] EASE+PPR fitted t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)
    sc_ease = np.zeros((len(eval_users), n_tracks), dtype=np.float32)
    sc_s2hop = np.zeros((len(eval_users), n_tracks), dtype=np.float32)
    sc_ppr = np.zeros((len(eval_users), n_tracks), dtype=np.float32)
    for ui, (idxs, wts) in enumerate(c_train):
        idx_a = np.asarray(idxs, dtype=np.int64)
        w = np.log1p(np.maximum(np.asarray(wts, dtype=np.float32), 0.0))
        w /= max(float(w.sum()), 1e-6)
        sc_ease[ui] = w @ B_ease[idx_a]
        sc_s2hop[ui] = np.asarray(w @ S2_cf[idx_a]).ravel()
        sc_ppr[ui] = np.asarray(w @ PPR_cf[idx_a]).ravel()

    # Test 5-fold ARTIST-DISJOINT audio-inductive predictability of 1-hop EASE^R vs 2-hop/3-hop PPR!
    rng = np.random.default_rng(7)
    uniq_arts = np.unique(arts)
    perm_arts = rng.permutation(uniq_arts)
    art_fold = {int(a): int(i % 5) for i, a in enumerate(perm_arts)}
    track_fold = np.array([art_fold[int(a)] for a in arts], dtype=np.int64)

    X_aud_ind = _l2_norm(
        np.concatenate([
            views["mu_s"], views["clap2_l_s"], views["mert_s"], views["whisper_v"][:, :256],
            fine_feats["stem_drums"][:, :128], fine_feats["stem_bass"][:, :128], fine_feats["stem_other"][:, :128],
            fine_feats["craft_ab_dyn_40d"],
        ], axis=1)
    )

    def _inductive_5fold_distill(M_target: Any, k_svd: int = 128) -> tuple[np.ndarray, float]:
        # Randomized SVD via symmetric matvec (works for both dense ndarray and sparse CSR!)
        omega = rng.standard_normal((n_tracks, k_svd + 24)).astype(np.float32)
        Y = 0.5 * (M_target @ omega + M_target.T @ omega)
        Q, _ = np.linalg.qr(Y)
        B_small = (0.5 * (M_target @ Q + M_target.T @ Q)).T
        U_s, S_s, _ = np.linalg.svd(B_small, full_matrices=False)
        Z_tgt = (Q @ U_s[:, :k_svd]) * np.sqrt(np.maximum(S_s[:k_svd], 0.0))[None, :]
        Z_tgt = _l2_norm(Z_tgt)

        Z_oof = np.zeros_like(Z_tgt)
        r2_folds = []
        for f in range(5):
            te_m = track_fold == f
            tr_m = ~te_m
            Xtr = X_aud_ind[tr_m].astype(np.float64)
            Ytr = Z_tgt[tr_m].astype(np.float64)
            G = Xtr.T @ Xtr + 25.0 * np.eye(Xtr.shape[1], dtype=np.float64)
            W = np.linalg.solve(G, Xtr.T @ Ytr)
            pred = (X_aud_ind[te_m].astype(np.float64) @ W).astype(np.float32)
            Z_oof[te_m] = _l2_norm(pred)
            yt = Z_tgt[te_m]
            ss_res = float(np.sum((yt - pred) ** 2))
            ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
            r2_folds.append(1.0 - ss_res / max(ss_tot, 1e-12))
        return _whiten_p01(Z_oof, k=k_svd, eps_ratio=0.02, seed=7), float(np.mean(r2_folds))

    Z_ind_1hop, r2_1hop = _inductive_5fold_distill(_top_k_csr(np.maximum(B_ease, 0.0), k=80), k_svd=128)
    Z_ind_ppr, r2_ppr = _inductive_5fold_distill(PPR_cf, k_svd=128)
    Z_ind_signed, r2_signed = _inductive_5fold_distill(B_ease, k_svd=128)
    del B_ease, S2_cf, PPR_cf
    gc.collect()

    er1, ev1 = _precompute_gram_eig(Z_ind_1hop)
    sc_ind_1hop, _ = _woodbury_ridge_scores(er1, ev1, c_train, lam=10.0, bg=3.0)
    erp, evp = _precompute_gram_eig(Z_ind_ppr)
    sc_ind_ppr, _ = _woodbury_ridge_scores(erp, evp, c_train, lam=10.0, bg=3.0)
    ers, evs = _precompute_gram_eig(Z_ind_signed)
    sc_ind_signed, _ = _woodbury_ridge_scores(ers, evs, c_train, lam=10.0, bg=3.0)

    # Local MaxSim on audio for worst-100 centroid cancellation test
    sc_maxsim_p6 = _local_topk_maxsim_scores(E_audio_p6, c_train, top_m=3, tau=0.06)

    # Decompose EASE^R-rescued hits in worst100_cos!
    rescued_hits_info = []
    n_ease_rescued_users = 0
    n_s2_rescued_users = 0
    n_ppr_rescued_users = 0
    for ui in worst100_cos:
        pool = c_pools[ui]
        tset = c_targets[ui]
        top20_714 = set(pool[np.argsort(-sc_714_cold[ui, pool])[:20]].tolist())
        top20_ease = set(pool[np.argsort(-sc_ease[ui, pool])[:20]].tolist())
        top20_s2 = set(pool[np.argsort(-sc_s2hop[ui, pool])[:20]].tolist())
        top20_ppr = set(pool[np.argsort(-sc_ppr[ui, pool])[:20]].tolist())
        top200_maxsim = set(pool[np.argsort(-sc_maxsim_p6[ui, pool])[:200]].tolist())
        top200_indppr = set(pool[np.argsort(-sc_ind_ppr[ui, pool])[:200]].tolist())
        if len(top20_ease & tset) > len(top20_714 & tset):
            n_ease_rescued_users += 1
        if len(top20_s2 & tset) > len(top20_714 & tset):
            n_s2_rescued_users += 1
        if len(top20_ppr & tset) > len(top20_714 & tset):
            n_ppr_rescued_users += 1
        tr_idx = np.asarray(c_train[ui][0], dtype=np.int64)
        for tid in (top20_ease & tset) - top20_714:
            cs = E_audio_p6[tid] @ E_audio_p6[tr_idx].T
            voc_cs = views["whisper_v"][tid] @ views["whisper_v"][tr_idx].T
            ab_cs = fine_feats["audiobox_8d"][tid] @ fine_feats["audiobox_8d"][tr_idx].T
            rescued_hits_info.append({
                "mean_aud_cos": float(cs.mean()),
                "top3_aud_cos": float(np.sort(cs)[-min(3, len(cs)):].mean()),
                "max_aud_cos": float(cs.max()),
                "max_voc_cos": float(voc_cs.max()),
                "max_ab_cos": float(ab_cs.max()),
                "in_maxsim_top200": float(tid in top200_maxsim),
                "in_indppr_top200": float(tid in top200_indppr),
                "pop": float(pop_p6[tid]),
                "same_dom_genre_as_any_train": float(dom_genre_arr[tid] in set(dom_genre_arr[tr_idx].tolist())),
            })

    worst100_results = {
        "worst100_mean_aud_cos": round(float(u_mean_cos[worst100_cos].mean()), 5),
        "worst100_top3_aud_cos": round(float(u_top3_cos[worst100_cos].mean()), 5),
        "worst100_max_aud_cos": round(float(u_max_cos[worst100_cos].mean()), 5),
        "best100_mean_aud_cos": round(float(u_mean_cos[best100_cos].mean()), 5),
        "best100_max_aud_cos": round(float(u_max_cos[best100_cos].mean()), 5),
        "n_ease_rescued_users_over_714": n_ease_rescued_users,
        "n_2hop_rescued_users_over_714": n_s2_rescued_users,
        "n_ppr_rescued_users_over_714": n_ppr_rescued_users,
        "ease_rescued_tracks_n": len(rescued_hits_info),
        "ease_rescued_tracks_anatomy": _agg_recs(rescued_hits_info),
        "5fold_artist_disjoint_audio_to_graph_r2": {
            "1hop_ease_pos": round(r2_1hop, 5),
            "3hop_ppr": round(r2_ppr, 5),
            "signed_ease": round(r2_signed, 5),
        },
        "models_on_worst100_cos": {
            "pa_5head": _subset_auc_and_ndcg(sc_pa_p6, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "s1_714": _subset_auc_and_ndcg(s1_714_cold, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "full_714": _subset_auc_and_ndcg(sc_714_cold, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "local_maxsim_audio": _subset_auc_and_ndcg(sc_maxsim_p6, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "inductive_5fold_1hop": _subset_auc_and_ndcg(sc_ind_1hop, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "inductive_5fold_3hop_ppr": _subset_auc_and_ndcg(sc_ind_ppr, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "inductive_5fold_signed_ease": _subset_auc_and_ndcg(sc_ind_signed, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "warm_ease_r_1hop": _subset_auc_and_ndcg(sc_ease, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "warm_cf_2hop": _subset_auc_and_ndcg(sc_s2hop, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
            "warm_cf_3hop_ppr": _subset_auc_and_ndcg(sc_ppr, c_pools, c_targets, arts=arts, cap=2, user_indices=worst100_cos),
        },
        "models_on_all1000_inductive_multihop": {
            "inductive_5fold_1hop": _subset_auc_and_ndcg(sc_ind_1hop, c_pools, c_targets, arts=arts, cap=2),
            "inductive_5fold_3hop_ppr": _subset_auc_and_ndcg(sc_ind_ppr, c_pools, c_targets, arts=arts, cap=2),
            "inductive_5fold_signed_ease": _subset_auc_and_ndcg(sc_ind_signed, c_pools, c_targets, arts=arts, cap=2),
            "blend_714s1_plus_ind_ppr_025": _subset_auc_and_ndcg(
                _zscore_rows(s1_714_cold) + 0.25 * _zscore_rows(sc_ind_ppr), c_pools, c_targets, arts=arts, cap=2
            ),
            "blend_714s1_plus_ind_signed_025": _subset_auc_and_ndcg(
                _zscore_rows(s1_714_cold) + 0.25 * _zscore_rows(sc_ind_signed), c_pools, c_targets, arts=arts, cap=2
            ),
            "warm_ease_r_1hop": _subset_auc_and_ndcg(sc_ease, c_pools, c_targets, arts=arts, cap=2),
            "warm_cf_3hop_ppr": _subset_auc_and_ndcg(sc_ppr, c_pools, c_targets, arts=arts, cap=2),
        },
    }

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "p6_genre_fine_features": p6_genre_fine_table,
        "light_25_40": light_25_40_results,
        "acoustic_disconnect_worst100": worst100_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only CPU forensics on the 4 hardest residual failure slices.")
    ap.add_argument("--data-root", type=Path, default=Path("/home/q/Development/Projects/music-discovery/data"))
    ap.add_argument("--outputs-root", type=Path, default=Path("/home/q/Development/Projects/music-discovery/outputs"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--only", choices=("all", "ug1k", "p6"), default="all")
    args = ap.parse_args()

    t0 = time.perf_counter()
    res: dict[str, Any] = {
        "schema": "eigenrhythm_v5_r2_slice_forensics_v1",
        "final_test_touched": False,
        "sqlite_mode": "ro",
        "device": "cpu",
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "p6"):
        res["bench_p6"] = run_bench_p6_slices(args.data_root, args.outputs_root)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        gc.collect()
    if args.only in ("all", "ug1k"):
        res["ug1k"] = run_ug1k_slices(args.data_root, args.outputs_root)
        gc.collect()
    res["total_wall_s"] = round(time.perf_counter() - t0, 2)
    res["peak_rss_gib"] = round(_rss_gib(), 3)

    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[forensics_v5_r2_slices] DONE wall={res['total_wall_s']}s peak_rss={res['peak_rss_gib']:.3f} GiB -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
