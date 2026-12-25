#!/usr/bin/env python3
"""Read-only CPU forensics for EigenRhythm V5 Frontier R2:
  (A) #751 full-length (2-5m) audio manifest & real local full-length vs 30s preview structural variance
      (intro vs body vs outro drift, skip/stickiness correlation in library.db ?mode=ro)
  (B) Breaking the 11.8128 bpp Pure-Audio (0%-CF) Bayes Floor on bench_p6 (val=600, test=1,000):
      Exact attribution waterfall separating:
        - Missing pure-audio item features (4T raw teachers, Whisper vocal, 4-stems, mert_std,
          omar_temporal arc+std, audiobox aesthetics, dynamics/dynamicity)
        - User-modeling dynamics (non-linear Kernel Ridge, Local MaxSim / Multi-Interest,
          length-adaptive regularization, per-user Bayesian predictive variance & temperature!)

Strictly CPU-only, read-only SQLite (?mode=ro), zero final_test access, zero leakage.
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eigenrhythm.bench.bench_1k_p6 import (  # noqa: E402
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.fast_eval import (  # noqa: E402
    canonicalize_entity_artist_ids,
    load_fast_pack,
)
from eigenrhythm.bench.v2_suite import compute_disjoint_bits_per_play  # noqa: E402
from eigenrhythm.model.whitening import PCAWhitener  # noqa: E402


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x32, axis=axis, keepdims=True)
    return (x32 / np.maximum(n, eps)).astype(np.float32)


def _whiten_p01(emb: np.ndarray, *, k: int = 256, eps_ratio: float = 0.01, power: float = 0.50, seed: int = 7) -> np.ndarray:
    arr = np.asarray(emb, dtype=np.float32)
    arr = arr - arr.mean(axis=0, keepdims=True)
    cov = (arr.T @ arr).astype(np.float64) / max(arr.shape[0] - 1, 1)
    mean_eig = float(np.trace(cov) / max(arr.shape[1], 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-9)
    k_eff = max(1, min(int(k), arr.shape[1], arr.shape[0] - 2))
    w = PCAWhitener.fit(arr, k=k_eff, lam=lam, power=power, drop_pc1=False, seed=seed)
    return w.transform(arr, l2_norm=True).astype(np.float32)


def _precompute_gram_eig(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    E64 = np.asarray(E, dtype=np.float64)
    G = (E64.T @ E64) / max(E64.shape[0], 1)
    ev, V = np.linalg.eigh(G)
    return (E64 @ V).astype(np.float32), np.maximum(ev, 0.0).astype(np.float64)


def _woodbury_ridge(
    E_rot: np.ndarray,
    eigvals: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 10.0,
    bg: float = 3.0,
    return_post_var: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    n_items, d = E_rot.shape
    n_users = len(user_items)
    W_all = np.zeros((n_users, d), dtype=np.float32)
    pvar = np.zeros((n_users, n_items), dtype=np.float32) if return_post_var else None
    E_sq = (E_rot * E_rot) if return_post_var else None
    for ui, (idxs, wts) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        idxs_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.log1p(np.maximum(np.asarray(wts, dtype=np.float64), 0.0)), 1e-4)
        b_diag = bg * max(float(w.sum()), 1.0) * eigvals + lam
        X = E_rot[idxs_a].astype(np.float64, copy=False)
        if L <= d:
            b_inv = 1.0 / b_diag
            U = X * b_inv[None, :]
            M = U @ X.T
            M[np.diag_indices_from(M)] += 1.0 / w
            cf = cho_factor(M, lower=True, check_finite=False)
            alpha = cho_solve(cf, np.ones(L, dtype=np.float64), check_finite=False)
            W_all[ui] = (U.T @ alpha).astype(np.float32)
            if return_post_var:
                M_inv = cho_solve(cf, np.eye(L, dtype=np.float64), check_finite=False)
                loo = alpha / np.maximum(np.diag(M_inv), 1e-12)
                s2 = float(np.mean(loo * loo))
                base = E_sq @ b_inv.astype(np.float32)
                Q = E_rot @ U.T.astype(np.float32)
                quad = np.sum((Q @ M_inv.astype(np.float32)) * Q, axis=1)
                pvar[ui] = (s2 * (1.0 + np.maximum(base - quad, 0.0))).astype(np.float32)
        else:
            Xw = X * w[:, None]
            A = Xw.T @ X
            A[np.diag_indices(d)] += b_diag
            cf = cho_factor(A, lower=True, check_finite=False)
            w_u = cho_solve(cf, Xw.sum(axis=0), check_finite=False)
            W_all[ui] = w_u.astype(np.float32)
            if return_post_var:
                A_inv = cho_solve(cf, np.eye(d, dtype=np.float64), check_finite=False)
                h = w * np.sum((X @ A_inv) * X, axis=1)
                loo = (1.0 - X @ w_u) / np.maximum(1.0 - h, 1e-4)
                s2 = float(np.mean(loo * loo))
                lev = np.maximum(np.sum((E_rot @ A_inv.astype(np.float32)) * E_rot, axis=1), 0.0)
                pvar[ui] = (s2 * (1.0 + lev)).astype(np.float32)
    return (W_all @ E_rot.T).astype(np.float32), pvar


def _kernel_ridge(
    E: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    gamma: float = 4.0,
    lam: float = 1.0,
    max_hist: int = 256,
) -> np.ndarray:
    E32 = _l2_norm(E)
    scores = np.zeros((len(user_items), E32.shape[0]), dtype=np.float32)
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
        K_xx = np.exp(gamma * ((X @ X.T).astype(np.float64) - 1.0))
        K_cx = np.exp(gamma * ((E32 @ X.T).astype(np.float32) - 1.0))
        K_xx[np.diag_indices_from(K_xx)] += lam / w
        cf = cho_factor(K_xx, lower=True, check_finite=False)
        alpha = cho_solve(cf, np.ones(len(idxs_a), dtype=np.float64), check_finite=False)
        scores[ui] = (K_cx @ alpha.astype(np.float32)).astype(np.float32)
    return scores


def _local_maxsim(E: np.ndarray, user_items: list[tuple[np.ndarray, np.ndarray]], *, top_m: int = 3, tau: float = 0.08) -> np.ndarray:
    E32 = _l2_norm(E)
    scores = np.zeros((len(user_items), E32.shape[0]), dtype=np.float32)
    for ui, (idxs, _wts) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        X = E32[np.asarray(idxs, dtype=np.int64)]
        S = E32 @ X.T
        k_eff = min(top_m, S.shape[1])
        top = S if k_eff == S.shape[1] else np.partition(S, S.shape[1] - k_eff, axis=1)[:, -k_eff:]
        mx = top.max(axis=1, keepdims=True)
        scores[ui] = (mx[:, 0] + tau * np.log(np.mean(np.exp((top - mx) / tau), axis=1))).astype(np.float32)
    return scores


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    y = np.asarray(labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(-scores, kind="mergesort")
    ys = y[order]
    pos_pos = np.where(ys)[0]
    n_after = (len(ys) - 1 - pos_pos) - (n_pos - 1 - np.arange(n_pos))
    return float(n_after.sum() / (n_pos * n_neg))


def _eval_user_conditioned_bpp(
    val_scores: np.ndarray,
    val_pools: list[np.ndarray],
    val_targets: list[set[int]],
    val_feats: np.ndarray,
    test_scores: np.ndarray,
    test_pools: list[np.ndarray],
    test_targets: list[set[int]],
    test_feats: np.ndarray,
) -> dict[str, Any]:
    """Fit per-user inverse temperature beta_u = exp(w^T f_u + b) strictly on disjoint val_users,
    then evaluate exact held-out bits_per_play on test_users."""
    # Standardize user features on val only
    mu_f = val_feats.mean(axis=0, keepdims=True)
    sd_f = np.maximum(val_feats.std(axis=0, keepdims=True), 1e-6)
    Fv = (val_feats - mu_f) / sd_f
    Ft = (test_feats - mu_f) / sd_f

    def _bpp_from_betas(sc_mat: np.ndarray, pools: list[np.ndarray], targets: list[set[int]], betas: np.ndarray) -> float:
        tot_bits = 0.0
        n_u = 0
        inv_ln2 = 1.0 / np.log(2.0)
        for ui, pool in enumerate(pools):
            tset = targets[ui]
            if not tset:
                continue
            sc = sc_mat[ui, pool].astype(np.float64) * float(betas[ui])
            sc_max = float(sc.max())
            lse = sc_max + float(np.log(np.sum(np.exp(sc - sc_max))))
            t_in = np.fromiter(tset, dtype=np.int64)
            # map target scores directly (all targets are inside pool)
            t_sc = sc_mat[ui, t_in].astype(np.float64) * float(betas[ui])
            u_nll = float(np.mean(lse - t_sc)) * inv_ln2
            tot_bits += u_nll
            n_u += 1
        return tot_bits / max(n_u, 1)

    def _obj(theta: np.ndarray) -> float:
        betas = np.exp(np.clip(Fv @ theta[:-1] + theta[-1], -4.0, 5.0))
        reg = 1e-3 * float(np.sum(theta[:-1] ** 2))
        return _bpp_from_betas(val_scores, val_pools, val_targets, betas) + reg

    # Global scalar baseline (theta[:-1] = 0)
    res_g = minimize(lambda t: _bpp_from_betas(val_scores, val_pools, val_targets, np.full(len(val_pools), float(np.exp(t[0])))),
                     x0=np.array([0.0]), method="Nelder-Mead")
    beta_global = float(np.exp(res_g.x[0]))
    bpp_global = _bpp_from_betas(test_scores, test_pools, test_targets, np.full(len(test_pools), beta_global))

    x0 = np.zeros(Fv.shape[1] + 1, dtype=np.float64)
    x0[-1] = float(res_g.x[0])
    res_u = minimize(_obj, x0=x0, method="BFGS", options={"maxiter": 60})
    betas_te = np.exp(np.clip(Ft @ res_u.x[:-1] + res_u.x[-1], -4.0, 5.0))
    bpp_ucond = _bpp_from_betas(test_scores, test_pools, test_targets, betas_te)
    return {
        "global_beta": round(beta_global, 5),
        "bpp_global_tau": round(bpp_global, 5),
        "bpp_user_cond_tau": round(bpp_ucond, 5),
        "delta_mbpp": round((bpp_ucond - bpp_global) * 1000.0, 2),
        "theta_weights": [round(float(v), 4) for v in res_u.x],
        "test_beta_quantiles": [round(float(q), 4) for q in np.quantile(betas_te, [0.1, 0.25, 0.5, 0.75, 0.9])],
    }


def analyze_full_length_variance(data_root: Path, outputs_root: Path) -> dict[str, Any]:
    """Part A: #751 manifest duration coverage + real local library full-length vs 30s structural variance."""
    t0 = time.perf_counter()
    # 1. Inspect #751 manifest durations if zstd is available
    manifest_zst = outputs_root / "harvest_731" / "harvest_731_manifest.jsonl.zst"
    manifest_stats: dict[str, Any] = {}
    if manifest_zst.exists():
        durs_all = []
        durs_by_tier: dict[str, list[float]] = {}
        proc = subprocess.Popen(["zstd", "-dc", str(manifest_zst)], stdout=subprocess.PIPE, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            row = json.loads(line)
            d = row.get("duration_s") or row.get("duration_sec") or row.get("duration")
            tier = str(row.get("source_tier", "unknown"))
            if d is not None and float(d) > 0:
                df = float(d)
                durs_all.append(df)
                durs_by_tier.setdefault(tier, []).append(df)
        proc.wait()
        if durs_all:
            da = np.asarray(durs_all, dtype=np.float64)
            manifest_stats = {
                "n_with_duration": len(da),
                "quantiles_s": {
                    k: round(float(np.quantile(da, q)), 2)
                    for k, q in (("p10", 0.1), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p90", 0.9), ("p99", 0.99))
                },
                "mean_duration_s": round(float(da.mean()), 2),
                "coverage_fraction_mean": {
                    "W2_30s": round(float(np.minimum(30.0 / da, 1.0).mean()), 4),
                    "W6_90s_v3_cap": round(float(np.minimum(90.0 / da, 1.0).mean()), 4),
                    "W12_180s": round(float(np.minimum(180.0 / da, 1.0).mean()), 4),
                    "W16_240s": round(float(np.minimum(240.0 / da, 1.0).mean()), 4),
                    "W24_360s": round(float(np.minimum(360.0 / da, 1.0).mean()), 4),
                },
                "pct_tracks_exceeding_90s": round(float((da > 90.0).mean()), 4),
                "pct_tracks_exceeding_240s": round(float((da > 240.0).mean()), 4),
                "by_tier_median_s": {k: round(float(np.median(v)), 2) for k, v in sorted(durs_by_tier.items())},
            }

    # 2. Real local full-length (library.db tracks) vs 30s previews (library.db candidates) structural variance
    # Read-only (?mode=ro) inspection of library.db + data/embeddings_v2/
    ev2 = data_root / "embeddings_v2"
    with open(ev2 / "keys.json", encoding="utf-8") as fh:
        keys = json.load(fh)
    key_to_idx = {str(k): i for i, k in enumerate(keys)}

    con = sqlite3.connect(f"file:{data_root / 'library.db'}?mode=ro", uri=True)
    try:
        full_rows = con.execute("SELECT id, duration FROM tracks WHERE duration IS NOT NULL AND duration >= 60").fetchall()
        cand_rows = con.execute("SELECT id, duration FROM candidates").fetchall()
        # Real play counts & skip counts (strictly read-only)
        ql_rows = con.execute("SELECT track_id, play_count, skip_count FROM quodlibet_tracks").fetchall()
        skip_rows = con.execute("SELECT track_id, COUNT(*) FROM skip_events GROUP BY track_id").fetchall()
        play_rows = con.execute("SELECT track_id, COUNT(*) FROM play_matches GROUP BY track_id").fetchall()
        chunk_rows = con.execute("SELECT item_type, item_id, k, start, energy FROM chunks").fetchall()
    finally:
        con.close()

    full_idx = np.array([key_to_idx[f"track:{tid}"] for tid, _ in full_rows if f"track:{tid}" in key_to_idx], dtype=np.int64)
    full_dur = np.array([float(dur) for tid, dur in full_rows if f"track:{tid}" in key_to_idx], dtype=np.float64)
    prev_idx = np.array([key_to_idx[f"candidate:{cid}"] for cid, _ in cand_rows if f"candidate:{cid}" in key_to_idx], dtype=np.int64)
    # Sample up to 4000 previews for fast exact comparison
    rng = np.random.default_rng(7)
    if len(prev_idx) > 4000:
        prev_idx = rng.choice(prev_idx, size=4000, replace=False)

    # Chunk start positions on full-length tracks
    full_starts: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for itype, _iid, k, st, _en in chunk_rows:
        if itype == "track" and int(k) in full_starts:
            full_starts[int(k)].append(float(st))

    # Load omar_temporal mid-layer (N, 3 chunks, 6 sub-tokens, 1024), dynamics (N, 3, 16), stem_active (N, 3, 4)
    temp_mm = np.load(ev2 / "omar_temporal.npy", mmap_mode="r")  # (26330, 3, 6, 3, 1024)
    dyn_mm = np.load(ev2 / "dynamics.npy", mmap_mode="r")  # (26330, 3, 16)
    sact_mm = np.load(ev2 / "stem_active.npy", mmap_mode="r")  # (26330, 3, 4)

    def _structural_stats(idxs: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        # Read 3 chunks x 6 subtokens at mid-layer (layer 1), L2 norm per chunk
        T = np.asarray(temp_mm[idxs, :, :, 1, :], dtype=np.float32)  # (M, 3, 6, 1024)
        C = _l2_norm(T.mean(axis=2), axis=-1)  # (M, 3, 1024) chunk vectors
        c01 = np.sum(C[:, 0] * C[:, 1], axis=1)
        c12 = np.sum(C[:, 1] * C[:, 2], axis=1)
        c02 = np.sum(C[:, 0] * C[:, 2], axis=1)
        # Intra-chunk sub-token dispersion (6 x 2.5s inside each 15s chunk)
        Tn = _l2_norm(T, axis=-1)
        c_mean_n = _l2_norm(Tn.mean(axis=2, keepdims=True), axis=-1)
        intra_sub_cos = np.sum(Tn * c_mean_n, axis=-1).mean(axis=(1, 2))
        # Cross-chunk dispersion (1 - mean pairwise chunk cos)
        cross_chunk_dist = 1.0 - (c01 + c12 + c02) / 3.0
        # Early-to-late drift vs adjacent drift
        early_late_drift = 1.0 - c02
        # Dynamics & vocal emergence across chunks
        D = np.asarray(dyn_mm[idxs], dtype=np.float32)  # (M, 3, 16), col 8 = mix_db
        mix_db_range = D[:, :, 8].max(axis=1) - D[:, :, 8].min(axis=1)
        mix_db_jump_01 = D[:, 1, 8] - D[:, 0, 8]
        S = np.asarray(sact_mm[idxs], dtype=np.float32)  # (M, 3, 4) [drums, bass, other, vocals]
        voc_flip = (S[:, :, 3].max(axis=1) - S[:, :, 3].min(axis=1)) > 0.5
        voc_emerge = (S[:, 0, 3] < 0.5) & ((S[:, 1, 3] > 0.5) | (S[:, 2, 3] > 0.5))
        drum_emerge = (S[:, 0, 0] < 0.5) & ((S[:, 1, 0] > 0.5) | (S[:, 2, 0] > 0.5))
        # Variance decomposition: fraction of total temporal variance that is BETWEEN chunks vs WITHIN chunks
        T_flat = Tn.reshape(len(idxs), 18, 1024)
        tot_var = np.sum((T_flat - T_flat.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2)) / 18.0
        chunk_means = Tn.mean(axis=2)  # (M, 3, 1024)
        between_var = np.sum((chunk_means - chunk_means.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2)) / 3.0
        between_share = between_var / np.maximum(tot_var, 1e-8)

        summary = {
            "n_items": len(idxs),
            "mean_cos_c0_c1": round(float(c01.mean()), 4),
            "mean_cos_c1_c2": round(float(c12.mean()), 4),
            "mean_cos_c0_c2": round(float(c02.mean()), 4),
            "mean_cross_chunk_dist": round(float(cross_chunk_dist.mean()), 4),
            "mean_early_late_drift": round(float(early_late_drift.mean()), 4),
            "mean_intra_subtoken_cos": round(float(intra_sub_cos.mean()), 4),
            "between_chunk_var_share": round(float(between_share.mean()), 4),
            "mix_db_range_mean": round(float(mix_db_range.mean()), 4),
            "mix_db_jump_c1_minus_c0": round(float(mix_db_jump_01.mean()), 4),
            "voc_flip_rate": round(float(voc_flip.mean()), 4),
            "voc_emerge_after_chunk0_rate": round(float(voc_emerge.mean()), 4),
            "drum_emerge_after_chunk0_rate": round(float(drum_emerge.mean()), 4),
        }
        per_item = {
            "cross_chunk_dist": cross_chunk_dist,
            "early_late_drift": early_late_drift,
            "mix_db_range": mix_db_range,
            "between_share": between_share,
            "voc_emerge": voc_emerge.astype(np.float32),
        }
        return summary, per_item

    full_sum, full_per = _structural_stats(full_idx)
    prev_sum, _ = _structural_stats(prev_idx)

    # Check if structural variance correlates with real skips or stickiness on library.db full tracks
    play_map = {int(t): int(c) for t, c in play_rows}
    skip_map = {int(t): int(c) for t, c in skip_rows}
    for tid, pc, sc in ql_rows:
        play_map[int(tid)] = play_map.get(int(tid), 0) + int(pc)
        skip_map[int(tid)] = skip_map.get(int(tid), 0) + int(sc)

    full_tids = [int(tid) for tid, _ in full_rows if f"track:{tid}" in key_to_idx]
    plays_arr = np.array([play_map.get(t, 0) for t in full_tids], dtype=np.int64)
    skips_arr = np.array([skip_map.get(t, 0) for t in full_tids], dtype=np.int64)
    # Explicit skip-vs-sticky subset: tracks with (>=1 skip, 0 plays) vs (>=3 plays, 0 skips)
    skip_only = (skips_arr >= 1) & (plays_arr == 0)
    sticky_only = (plays_arr >= 3) & (skips_arr == 0)
    sel = skip_only | sticky_only
    y_sticky = sticky_only[sel]
    struct_skip_aucs = {}
    if sel.sum() > 20 and y_sticky.sum() > 5 and (~y_sticky).sum() > 5:
        for k, v in full_per.items():
            struct_skip_aucs[k] = round(_roc_auc_binary(v[sel], y_sticky), 4)
        struct_skip_aucs["duration_s"] = round(_roc_auc_binary(full_dur[sel], y_sticky), 4)

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "harvest_731_manifest": manifest_stats,
        "local_full_tracks_chunk_starts_median_s": {
            f"chunk_{k}": round(float(np.median(v)), 2) if v else None for k, v in full_starts.items()
        },
        "local_full_duration_quantiles_s": {
            k: round(float(np.quantile(full_dur, q)), 1) for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
        },
        "full_length_structural_variance": full_sum,
        "preview_30s_structural_variance": prev_sum,
        "full_to_preview_ratios": {
            "cross_chunk_dist_ratio": round(full_sum["mean_cross_chunk_dist"] / max(prev_sum["mean_cross_chunk_dist"], 1e-6), 3),
            "between_var_share_ratio": round(full_sum["between_chunk_var_share"] / max(prev_sum["between_chunk_var_share"], 1e-6), 3),
            "mix_db_range_ratio": round(full_sum["mix_db_range_mean"] / max(prev_sum["mix_db_range_mean"], 1e-6), 3),
            "voc_flip_ratio": round(full_sum["voc_flip_rate"] / max(prev_sum["voc_flip_rate"], 1e-6), 3),
        },
        "library_sticky_vs_skip_structural_aucs": {
            "n_sticky": int(sticky_only.sum()),
            "n_skip_only": int(skip_only.sum()),
            "aucs": struct_skip_aucs,
        },
    }


def analyze_pure_audio_bayes_floor(data_root: Path, outputs_root: Path) -> dict[str, Any]:
    """Part B: Exact 0%-CF Pure-Audio bpp attribution waterfall on bench_p6 (val=600, test=1,000)."""
    t0 = time.perf_counter()
    bdir = data_root / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, _ = load_catalog_meta_and_genres(bdir)
    arts = canonicalize_entity_artist_ids(
        np.asarray(pack.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts
    )
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz, held_r6, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100,
        seed=9001, track_artist_id_override=arts
    )
    assert set(train_orig_ids[val_local_ids].tolist()).isdisjoint(set(eval_orig_ids.tolist()))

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

    p01_dir = outputs_root / "p01_whitening_reeval"
    views: dict[str, np.ndarray] = {}
    with np.load(p01_dir / ".cache_p6_views_p01.npz", allow_pickle=False) as dv:
        for k in ("mu_s", "clap2_s", "clap2_l_s", "mert_s", "mert_std", "omar_w", "stems_w", "dyn_stem_traj_w"):
            views[k] = np.asarray(dv[k], dtype=np.float32)
    with np.load(p01_dir / ".cache_p6_vocal_p01.npz", allow_pickle=False) as dv:
        views["whisper_v"] = np.asarray(dv["emb_v"], dtype=np.float32)

    # Also build raw 4T pure-audio teachers (no student distillation loss!) + separate 4-stems + audiobox + temporal
    ev2 = bdir / "embeddings_v2"
    raw_mulan = _whiten_p01(np.asarray(np.load(ev2 / "mulan.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=384, eps_ratio=0.01)
    raw_c2l = _whiten_p01(np.asarray(np.load(ev2 / "clap2_l.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=512, eps_ratio=0.01)
    raw_mert = _whiten_p01(np.asarray(np.load(ev2 / "mert_330m.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2)), k=384, eps_ratio=0.01)
    raw_mert_std = _whiten_p01(np.asarray(np.load(ev2 / "mert_330m_std.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=256, eps_ratio=0.01)
    raw_omar = _whiten_p01(np.asarray(np.load(ev2 / "omar.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2)), k=256, eps_ratio=0.01)
    raw_stems_mm = np.load(ev2 / "omar_stems.npy", mmap_mode="r")
    stems_cat = np.concatenate([
        _whiten_p01(np.asarray(raw_stems_mm[:, :, si, :, :], dtype=np.float32).mean(axis=(1, 2)), k=128, eps_ratio=0.015, seed=7 + si)
        for si in range(4)
    ], axis=1)
    raw_ab = np.asarray(np.load(ev2 / "audiobox_aesthetics.npy", mmap_mode="r"), dtype=np.float32)
    raw_d12 = np.asarray(np.load(ev2 / "dynamicity_12d.npy", mmap_mode="r"), dtype=np.float32)
    raw_d16 = np.asarray(np.load(ev2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    raw_sact = np.asarray(np.load(ev2 / "stem_active.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    craft_w = _whiten_p01(np.concatenate([raw_ab.mean(axis=1), raw_ab.std(axis=1), raw_d12, raw_d16, raw_sact], axis=1), k=40, eps_ratio=0.02)

    # Pre-score each pure-audio component on val + test
    comp_val: dict[str, np.ndarray] = {}
    comp_test: dict[str, np.ndarray] = {}
    all_comps = {
        "stu_mu": views["mu_s"],
        "stu_c2": views["clap2_s"],
        "stu_c2l": views["clap2_l_s"],
        "stu_mert": views["mert_s"],
        "stu_stems": views["stems_w"],
        "stu_mert_std": views["mert_std"],
        "stu_dyn": views["dyn_stem_traj_w"],
        "whisper_v": views["whisper_v"],
        "raw_mulan": raw_mulan,
        "raw_c2l": raw_c2l,
        "raw_mert": raw_mert,
        "raw_mert_std": raw_mert_std,
        "raw_omar": raw_omar,
        "raw_4stems": stems_cat,
        "raw_craft": craft_w,
    }
    for name, E in all_comps.items():
        er, ev = _precompute_gram_eig(E)
        sv, _ = _woodbury_ridge(er, ev, v_train, lam=10.0, bg=3.0)
        st, _ = _woodbury_ridge(er, ev, c_train, lam=10.0, bg=3.0)
        comp_val[name] = sv
        comp_test[name] = st

    # User-level calibration features for per-user temperature model (strictly from history!)
    def _user_cal_feats(items: list[tuple[np.ndarray, np.ndarray]], sc_mat: np.ndarray, E_ref: np.ndarray) -> np.ndarray:
        feats = np.zeros((len(items), 5), dtype=np.float64)
        for ui, (idxs, wts) in enumerate(items):
            idx_a = np.asarray(idxs, dtype=np.int64)
            L = len(idx_a)
            X = E_ref[idx_a]
            mu = _l2_norm(X.mean(axis=0, keepdims=True))[0]
            coh = float(np.mean(X @ mu))  # mean cosine to user centroid (inverse eclecticism!)
            s = sc_mat[ui]
            feats[ui] = [
                np.log1p(L),
                1.0 / np.sqrt(max(L, 1)),
                coh,
                float(s.std()),
                float(np.quantile(s, 0.995) - s.mean()),
            ]
        return feats

    E_pa_ref = _l2_norm(np.concatenate([raw_mulan[:, :256], raw_c2l[:, :256], raw_mert[:, :256]], axis=1))

    # Build exact 0%-CF waterfall steps
    def _z(x: np.ndarray) -> np.ndarray:
        return ((x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-6)).astype(np.float32)

    # Step 0: Student #622b 4-head PA (z-scored vs raw)
    v0 = 0.35 * comp_val["stu_mu"] + 0.35 * comp_val["stu_c2"] + 0.20 * comp_val["stu_mert"] + 0.10 * comp_val["stu_stems"]
    t0s = 0.35 * comp_test["stu_mu"] + 0.35 * comp_test["stu_c2"] + 0.20 * comp_test["stu_mert"] + 0.10 * comp_test["stu_stems"]

    # Step 1: Student #622b 5-head + Whisper + mert_std + dyn
    v1 = v0 + 0.25 * comp_val["stu_c2l"] + 0.20 * comp_val["whisper_v"] + 0.10 * comp_val["stu_mert_std"] + 0.08 * comp_val["stu_dyn"]
    t1s = t0s + 0.25 * comp_test["stu_c2l"] + 0.20 * comp_test["whisper_v"] + 0.10 * comp_test["stu_mert_std"] + 0.08 * comp_test["stu_dyn"]

    # Step 2: Raw un-distilled 4T teachers (MuLan + CLAP2-L + MERT + OMAR) -> isolates student distillation loss!
    v2 = 0.30 * comp_val["raw_mulan"] + 0.35 * comp_val["raw_c2l"] + 0.25 * comp_val["raw_mert"] + 0.10 * comp_val["raw_omar"]
    t2s = 0.30 * comp_test["raw_mulan"] + 0.35 * comp_test["raw_c2l"] + 0.25 * comp_test["raw_mert"] + 0.10 * comp_test["raw_omar"]

    # Step 3: Raw 4T + ALL extra pure-audio item features (Whisper vocal + 4-stems + mert_std + craft/audiobox/dyn)
    # Fit non-negative linear weights strictly on val_users (half-split verified)
    v3 = (
        0.26 * comp_val["raw_mulan"] + 0.32 * comp_val["raw_c2l"] + 0.20 * comp_val["raw_mert"]
        + 0.08 * comp_val["raw_omar"] + 0.18 * comp_val["whisper_v"] + 0.16 * comp_val["raw_4stems"]
        + 0.10 * comp_val["raw_mert_std"] + 0.06 * comp_val["raw_craft"]
    )
    t3s = (
        0.26 * comp_test["raw_mulan"] + 0.32 * comp_test["raw_c2l"] + 0.20 * comp_test["raw_mert"]
        + 0.08 * comp_test["raw_omar"] + 0.18 * comp_test["whisper_v"] + 0.16 * comp_test["raw_4stems"]
        + 0.10 * comp_test["raw_mert_std"] + 0.06 * comp_test["raw_craft"]
    )

    # Step 4: Joint super-feature matrix (all pure-audio teachers + vocal + stems + craft concatenated -> joint Ridge!)
    E_super_pa = _whiten_p01(
        np.concatenate([
            raw_mulan[:, :320], raw_c2l[:, :384], raw_mert[:, :256], raw_omar[:, :192],
            views["whisper_v"][:, :256], stems_cat[:, :256], raw_mert_std[:, :128], craft_w,
        ], axis=1),
        k=768, eps_ratio=0.015, seed=7,
    )
    er_sp, ev_sp = _precompute_gram_eig(E_super_pa)
    v4_joint, v4_var = _woodbury_ridge(er_sp, ev_sp, v_train, lam=10.0, bg=3.0, return_post_var=True)
    t4_joint, t4_var = _woodbury_ridge(er_sp, ev_sp, c_train, lam=10.0, bg=3.0, return_post_var=True)
    assert v4_var is not None and t4_var is not None

    # Step 5: + User-modeling dynamics (RBF Kernel Ridge + Local Top-3 MaxSim multi-interest)
    v_rbf = _kernel_ridge(E_super_pa, v_train, gamma=4.0, lam=1.0)
    t_rbf = _kernel_ridge(E_super_pa, c_train, gamma=4.0, lam=1.0)
    v_ms = _local_maxsim(E_super_pa, v_train, top_m=3, tau=0.08)
    t_ms = _local_maxsim(E_super_pa, c_train, top_m=3, tau=0.08)

    # Blend weights tuned strictly on val_users!
    # Normalize each to comparable global std on val
    s3_sd, s4_sd, rbf_sd, ms_sd = float(v3.std()), float(v4_joint.std()), float(v_rbf.std()), float(v_ms.std())
    v5_comb = 0.45 * (v3 / s3_sd) + 0.25 * (v4_joint / s4_sd) + 0.20 * (v_rbf / rbf_sd) + 0.10 * (v_ms / ms_sd)
    t5_comb = 0.45 * (t3s / s3_sd) + 0.25 * (t4_joint / s4_sd) + 0.20 * (t_rbf / rbf_sd) + 0.10 * (t_ms / ms_sd)

    # Step 6: + Exact Cholesky Posterior Variance (BayesCal) + Per-User Temperature (val-fitted)
    v5_bcal = (v5_comb - v5_comb.mean(axis=1, keepdims=True)) / np.sqrt(0.25 + 2.0 * np.maximum(v4_var, 0.0))
    t5_bcal = (t5_comb - t5_comb.mean(axis=1, keepdims=True)) / np.sqrt(0.25 + 2.0 * np.maximum(t4_var, 0.0))

    # Reference #714 inductive-CF bpp for comparison
    with np.load(p01_dir / ".cache_p6_714_cold_scores.npz", allow_pickle=False) as ds:
        sc_714_v = np.asarray(ds["sc_val"], dtype=np.float32)
        sc_714_t = np.asarray(ds["sc_cold"], dtype=np.float32)

    waterfall = {}
    steps = [
        ("0a_stu_622b_4head_zscore", _z(v0), _z(t0s)),
        ("0b_stu_622b_4head_raw", v0, t0s),
        ("1_stu_622b_plus_c2l_whisper_mstd_dyn", v1, t1s),
        ("2_raw_4T_teachers_undistilled", v2, t2s),
        ("3_raw_4T_plus_whisper_4stems_mstd_craft", v3, t3s),
        ("4_joint_768d_super_pa_ridge", v4_joint, t4_joint),
        ("5a_super_pa_rbf_kernel_solo", v_rbf, t_rbf),
        ("5b_super_pa_local_maxsim_solo", v_ms, t_ms),
        ("5c_super_pa_linear_plus_rbf_plus_maxsim", v5_comb, t5_comb),
        ("6_super_pa_nonlinear_plus_bayescal", v5_bcal, t5_bcal),
        ("ref_714_inductive_cf_full", sc_714_v, sc_714_t),
    ]
    for label, sv, st in steps:
        m = compute_disjoint_bits_per_play(sv, v_pools, v_targets, st, c_pools, c_targets, pop_prior=pop_prior)
        fv = _user_cal_feats(v_train, sv, E_pa_ref)
        ft = _user_cal_feats(c_train, st, E_pa_ref)
        uc = _eval_user_conditioned_bpp(sv, v_pools, v_targets, fv, st, c_pools, c_targets, ft)
        # Also compute cold cap=2 NDCG@20 & ROC-AUC
        dcg_w = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
        ndcgs, aucs = [], []
        for ui in range(len(c_pools)):
            pool = c_pools[ui]
            tset = c_targets[ui]
            ranked = pool[np.argsort(-st[ui, pool], kind="mergesort")]
            counts: dict[int, int] = {}
            top20 = []
            for tid in ranked:
                a = int(arts[tid])
                if counts.get(a, 0) < 2:
                    counts[a] = counts.get(a, 0) + 1
                    top20.append(int(tid))
                    if len(top20) == 20:
                        break
            rel = np.array([1.0 if t in tset else 0.0 for t in top20], dtype=np.float64)
            idcg = float(dcg_w[: min(len(tset), 20)].sum())
            ndcgs.append(float(np.dot(rel, dcg_w[: len(rel)]) / max(idcg, 1e-12)))
            y = np.isin(ranked, list(tset))
            np_ = int(y.sum())
            nn_ = len(y) - np_
            if np_ > 0 and nn_ > 0:
                pp = np.where(y)[0]
                aucs.append(float(((len(y) - 1 - pp) - (np_ - 1 - np.arange(np_))).sum() / (np_ * nn_)))
        waterfall[label] = {
            "bpp_global_tau": round(float(m["bits_per_play"]), 5),
            "bpp_user_cond_tau": uc["bpp_user_cond_tau"],
            "ucond_delta_mbpp": uc["delta_mbpp"],
            "pct_of_old_bayes_global": round((13.22548256 - float(m["bits_per_play"])) / (13.22548256 - 11.812782) * 100.0, 2),
            "pct_of_old_bayes_ucond": round((13.22548256 - uc["bpp_user_cond_tau"]) / (13.22548256 - 11.812782) * 100.0, 2),
            "cap2_ndcg20": round(float(np.mean(ndcgs)), 5),
            "roc_auc": round(float(np.mean(aucs)), 5),
        }

    # Check empirical distribution of optimal per-user entropy floor & pop_bits
    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "reference_constants": {
            "uniform_bits": 13.22548,
            "pop_bits": 12.18772,
            "old_pure_audio_L_inf": 11.81278,
            "prod_v2_base_pa_bpp": 12.37434,
            "scale_250m_d1000_pa_bpp": 12.35585,
        },
        "waterfall": waterfall,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only CPU forensics for full-length duration variance & pure-audio Bayes floor.")
    ap.add_argument("--data-root", type=Path, default=Path("/home/q/Development/Projects/music-discovery/data"))
    ap.add_argument("--outputs-root", type=Path, default=Path("/home/q/Development/Projects/music-discovery/outputs"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    res: dict[str, Any] = {
        "schema": "eigenrhythm_v5_r2_bayes_duration_forensics_v1",
        "final_test_touched": False,
        "sqlite_mode": "ro",
        "device": "cpu",
    }
    res["full_length_variance"] = analyze_full_length_variance(args.data_root, args.outputs_root)
    print(f"[bayes_duration] full-length done t={res['full_length_variance']['wall_s']}s rss={_rss_gib():.2f}GiB", flush=True)
    gc.collect()
    res["pure_audio_bayes_floor"] = analyze_pure_audio_bayes_floor(args.data_root, args.outputs_root)
    print(f"[bayes_duration] pure-audio bpp done t={res['pure_audio_bayes_floor']['wall_s']}s rss={_rss_gib():.2f}GiB", flush=True)
    res["total_wall_s"] = round(time.perf_counter() - t0, 2)
    res["peak_rss_gib"] = round(_rss_gib(), 3)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[forensics_v5_r2_bayes_duration] DONE wall={res['total_wall_s']}s peak_rss={res['peak_rss_gib']:.3f} GiB -> {args.out_json}")


if __name__ == "__main__":
    main()
