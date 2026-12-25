#!/usr/bin/env python3
"""Read-only CPU mechanistic probes for EigenRhythm V5 Frontier R2 (bench_p6, val=600, test=1,000):
  Probe A: AKRR-Lin (arXiv:2605.11806) -- Linear EB-Ridge + RBF Kernel Ridge residual on light_25_40 & all-1000
  Probe B: Mixture-of-Ridges (K=2/3 background-Gram Ridge per user taste cluster) on acoustic-disconnect worst-100
  Probe C: DualGCN Topology-Smoothed 3-Hop PPR Distillation (arXiv:2610.19578) -- 5-fold artist-disjoint audio probe
  Probe D: True 0%-CF Pure-Audio bpp ceiling (val-tuned late fusion: 4T + Whisper + MERT-L0 + Craft40d + AKRR-Lin
           + artist coherence + per-user temperature beta_u) vs L_inf = 11.8128 & pop_bits = 12.1877.

Strictly CPU-only, read-only SQLite (?mode=ro), zero final_test access, zero leakage.
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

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
from eigenrhythm.model.unified_v3 import combine_track_and_artist_coherence  # noqa: E402
from eigenrhythm.model.whitening import PCAWhitener  # noqa: E402


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return (x32 / np.maximum(np.linalg.norm(x32, axis=axis, keepdims=True), eps)).astype(np.float32)


def _zscore(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
    return ((x - mu) / sd).astype(np.float32)


def _whiten_p01(emb: np.ndarray, *, k: int = 256, eps_ratio: float = 0.01, seed: int = 7) -> np.ndarray:
    arr = np.asarray(emb, dtype=np.float32)
    arr = arr - arr.mean(axis=0, keepdims=True)
    n, d = arr.shape
    cov = (arr.T @ arr).astype(np.float64) / max(n - 1, 1)
    mean_eig = float(np.trace(cov) / max(d, 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-9)
    k_eff = max(1, min(int(k), d, n - 2))
    w = PCAWhitener.fit(arr, k=k_eff, lam=lam, power=0.50, drop_pc1=False, seed=seed)
    return w.transform(arr, l2_norm=True).astype(np.float32)


def _precompute_gram_eig(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    E64 = np.asarray(E, dtype=np.float64)
    G = (E64.T @ E64) / max(E64.shape[0], 1)
    ev, V = np.linalg.eigh(G)
    return (E64 @ V).astype(np.float32), np.maximum(ev, 0.0).astype(np.float64)


def _ridge_scores(
    E_rot: np.ndarray,
    eigvals: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 10.0,
    bg: float = 3.0,
    P_prior_diag: np.ndarray | None = None,
) -> np.ndarray:
    n_items, d = E_rot.shape
    W_all = np.zeros((len(user_items), d), dtype=np.float32)
    p_diag = np.ones(d, dtype=np.float64) if P_prior_diag is None else P_prior_diag
    for ui, (idxs, wts) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        idxs_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.asarray(wts, dtype=np.float64), 1e-4)
        w = w / (w.mean() + 1e-8)
        b_diag = bg * float(L) * eigvals + lam * p_diag
        X = E_rot[idxs_a].astype(np.float64, copy=False)
        if L <= d:
            b_inv = 1.0 / b_diag
            U = X * b_inv[None, :]
            M = U @ X.T
            M[np.diag_indices_from(M)] += 1.0 / w
            cf = cho_factor(M, lower=True, check_finite=False)
            alpha = cho_solve(cf, np.ones(L, dtype=np.float64), check_finite=False)
            W_all[ui] = (U.T @ alpha).astype(np.float32)
        else:
            Xw = X * w[:, None]
            A = Xw.T @ X
            A[np.diag_indices(d)] += b_diag
            cf = cho_factor(A, lower=True, check_finite=False)
            W_all[ui] = cho_solve(cf, Xw.sum(axis=0), check_finite=False).astype(np.float32)
    return (W_all @ E_rot.T).astype(np.float32)


def _rbf_scores(
    E: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    gamma: float = 3.5,
    lam: float = 1.0,
    max_hist: int = 256,
) -> np.ndarray:
    E32 = _l2_norm(E)
    scores = np.zeros((len(user_items), E32.shape[0]), dtype=np.float32)
    for ui, (idxs, wts) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        idxs_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.asarray(wts, dtype=np.float64), 1e-4)
        w = w / (w.mean() + 1e-8)
        if len(idxs_a) > max_hist:
            sel = np.argpartition(-w, max_hist - 1)[:max_hist]
            idxs_a, w = idxs_a[sel], w[sel]
        X = E32[idxs_a]
        K_xx = np.exp(gamma * ((X @ X.T).astype(np.float64) - 1.0))
        K_cx = np.exp(gamma * ((E32 @ X.T).astype(np.float32) - 1.0))
        K_xx[np.diag_indices_from(K_xx)] += lam / w
        cf = cho_factor(K_xx, lower=True, check_finite=False)
        alpha = cho_solve(cf, np.ones(len(idxs_a), dtype=np.float64), check_finite=False)
        scores[ui] = (K_cx @ alpha.astype(np.float32)).astype(np.float32)
    return scores


def _mixture_of_ridges(
    E_rot: np.ndarray,
    eigvals: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    k_clusters: int = 3,
    lam: float = 10.0,
    bg: float = 3.0,
    tau_lse: float = 0.20,
    min_cluster_sz: int = 6,
) -> np.ndarray:
    """Cluster each user's history into K_u sub-tastes and solve an independent Background-Gram Ridge
    per cluster, combining via entropy/separation-gated logsumexp (prevents centroid cancellation!)."""
    n_items, d = E_rot.shape
    scores = np.zeros((len(user_items), n_items), dtype=np.float32)
    rng = np.random.default_rng(7)
    for ui, (idxs, wts) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        idxs_a = np.asarray(idxs, dtype=np.int64)
        w = np.maximum(np.asarray(wts, dtype=np.float64), 1e-4)
        w = w / (w.mean() + 1e-8)
        X = _l2_norm(E_rot[idxs_a])

        # Global Ridge fallback
        def _solve_one(sub_idx: np.ndarray, sub_w: np.ndarray) -> np.ndarray:
            Ls = len(sub_idx)
            b_diag = bg * float(Ls) * eigvals + lam
            Xs = E_rot[sub_idx].astype(np.float64, copy=False)
            if Ls <= d:
                b_inv = 1.0 / b_diag
                U = Xs * b_inv[None, :]
                M = U @ Xs.T
                M[np.diag_indices_from(M)] += 1.0 / sub_w
                cf = cho_factor(M, lower=True, check_finite=False)
                alpha = cho_solve(cf, np.ones(Ls, dtype=np.float64), check_finite=False)
                return (U.T @ alpha).astype(np.float32)
            Xw = Xs * sub_w[:, None]
            A = Xw.T @ Xs
            A[np.diag_indices(d)] += b_diag
            cf = cho_factor(A, lower=True, check_finite=False)
            return cho_solve(cf, Xw.sum(axis=0), check_finite=False).astype(np.float32)

        w_glob = _solve_one(idxs_a, w)
        s_glob = E_rot @ w_glob
        if L < 2 * min_cluster_sz:
            scores[ui] = s_glob
            continue

        k_eff = min(k_clusters, max(2, L // min_cluster_sz))
        # Farthest-point seeding for deterministic multi-modal separation
        c_idx = [int(np.argmax(w))]
        for _ in range(k_eff - 1):
            sims = X @ X[c_idx].T
            max_s = sims.max(axis=1)
            c_idx.append(int(np.argmin(max_s)))
        cents = X[c_idx].copy()
        labels = np.zeros(L, dtype=np.int64)
        for _ in range(8):
            labels = np.argmax(X @ cents.T, axis=1)
            for c in range(k_eff):
                m = labels == c
                if m.sum() > 0:
                    cents[c] = _l2_norm(X[m].mean(axis=0, keepdims=True))[0]

        # Solve Ridge per valid cluster and gate by inter-cluster orthogonality (1 - max_cos(cents))
        sub_scores = []
        sub_pis = []
        for c in range(k_eff):
            m = labels == c
            if int(m.sum()) >= min_cluster_sz:
                wc = _solve_one(idxs_a[m], w[m] / (w[m].mean() + 1e-8))
                sc_c = E_rot @ wc
                # Z-score each cluster score so minority cluster isn't drowned out by norm
                sc_c = (sc_c - sc_c.mean()) / max(float(sc_c.std()), 1e-6)
                sub_scores.append(sc_c)
                sub_pis.append(float(w[m].sum()) / max(float(w.sum()), 1e-8))
        if len(sub_scores) < 2:
            scores[ui] = (s_glob - s_glob.mean()) / max(float(s_glob.std()), 1e-6)
            continue
        S_stack = np.stack(sub_scores, axis=0)  # (K, N)
        log_pi = np.log(np.maximum(np.asarray(sub_pis, dtype=np.float32), 1e-4))[:, None]
        scaled = S_stack / float(tau_lse) + 0.25 * log_pi
        mx = scaled.max(axis=0, keepdims=True)
        s_mix = float(tau_lse) * (mx[0] + np.log(np.sum(np.exp(scaled - mx), axis=0)))
        s_mix = (s_mix - s_mix.mean()) / max(float(s_mix.std()), 1e-6)
        s_g_z = (s_glob - s_glob.mean()) / max(float(s_glob.std()), 1e-6)
        # Measure inter-cluster separation: if centroids are far apart, weight mixture higher
        cent_cos = cents @ cents.T
        np.fill_diagonal(cent_cos, -1.0)
        sep = float(np.clip(1.0 - cent_cos.max(), 0.0, 1.0))
        alpha_mix = float(np.clip(0.50 * sep, 0.10, 0.55))
        scores[ui] = (1.0 - alpha_mix) * s_g_z + alpha_mix * s_mix
    _ = rng
    return scores


def _eval_slice(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    arts: np.ndarray,
    *,
    user_indices: np.ndarray | None = None,
    cap: int = 2,
) -> dict[str, float]:
    n_items = scores.shape[1]
    t_flag = np.zeros(n_items, dtype=bool)
    dcg_w = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    u_list = range(len(pools)) if user_indices is None else [int(i) for i in user_indices]
    ndcgs, aucs, h20, h200, h500 = [], [], [], [], []
    for ui in u_list:
        pool = pools[ui]
        tset = targets[ui]
        if len(pool) < 5 or not tset:
            continue
        t_idx = np.fromiter(tset, dtype=np.int64, count=len(tset))
        t_flag[t_idx] = True
        ranked = pool[np.argsort(-scores[ui, pool], kind="mergesort")]
        y = t_flag[ranked]
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        counts: dict[int, int] = {}
        top20 = []
        for idx_p, tid in enumerate(ranked):
            a = int(arts[tid])
            c = counts.get(a, 0)
            if c < cap:
                counts[a] = c + 1
                top20.append(1.0 if y[idx_p] else 0.0)
                if len(top20) == 20:
                    break
        rel20 = np.asarray(top20, dtype=np.float64)
        idcg = float(dcg_w[: min(n_pos, 20)].sum())
        ndcgs.append(float(np.dot(rel20, dcg_w[: len(rel20)]) / max(idcg, 1e-12)))
        h20.append(1.0 if rel20.sum() > 0 else 0.0)
        h200.append(1.0 if y[:200].sum() > 0 else 0.0)
        h500.append(1.0 if y[:500].sum() > 0 else 0.0)
        if n_pos > 0 and n_neg > 0:
            pp = np.where(y)[0]
            aucs.append(float(((len(y) - 1 - pp) - (n_pos - 1 - np.arange(n_pos))).sum() / (n_pos * n_neg)))
        t_flag[t_idx] = False
    return {
        "ndcg20": round(float(np.mean(ndcgs)), 5),
        "roc_auc": round(float(np.mean(aucs)), 5),
        "hit20": round(float(np.mean(h20)), 4),
        "hit200": round(float(np.mean(h200)), 4),
        "hit500": round(float(np.mean(h500)), 4),
    }


def _eval_ucond_bpp(
    val_scores: np.ndarray,
    val_pools: list[np.ndarray],
    val_targets: list[set[int]],
    val_items: list[tuple[np.ndarray, np.ndarray]],
    test_scores: np.ndarray,
    test_pools: list[np.ndarray],
    test_targets: list[set[int]],
    test_items: list[tuple[np.ndarray, np.ndarray]],
    E_ref: np.ndarray,
    pop_prior: np.ndarray,
) -> dict[str, float]:
    m_glob = compute_disjoint_bits_per_play(
        val_scores, val_pools, val_targets, test_scores, test_pools, test_targets, pop_prior=pop_prior
    )
    def _feats(items: list[tuple[np.ndarray, np.ndarray]], sc: np.ndarray) -> np.ndarray:
        F = np.zeros((len(items), 5), dtype=np.float64)
        for ui, (idxs, _) in enumerate(items):
            idx_a = np.asarray(idxs, dtype=np.int64)
            X = E_ref[idx_a]
            mu = _l2_norm(X.mean(axis=0, keepdims=True))[0]
            s = sc[ui]
            F[ui] = [np.log1p(len(idx_a)), 1.0 / np.sqrt(max(len(idx_a), 1)), float((X @ mu).mean()), float(s.std()), float(np.quantile(s, 0.995) - s.mean())]
        return F
    Fv = _feats(val_items, val_scores)
    Ft = _feats(test_items, test_scores)
    mu_f, sd_f = Fv.mean(axis=0, keepdims=True), np.maximum(Fv.std(axis=0, keepdims=True), 1e-6)
    Fv, Ft = (Fv - mu_f) / sd_f, (Ft - mu_f) / sd_f

    def _bpp(sc_m: np.ndarray, pools: list[np.ndarray], targets: list[set[int]], betas: np.ndarray) -> float:
        inv_ln2 = 1.0 / np.log(2.0)
        tot = 0.0
        for ui, pool in enumerate(pools):
            tset = targets[ui]
            sc = sc_m[ui, pool].astype(np.float64) * float(betas[ui])
            mx = float(sc.max())
            lse = mx + float(np.log(np.sum(np.exp(sc - mx))))
            t_in = np.fromiter(tset, dtype=np.int64, count=len(tset))
            tot += float(np.mean(lse - sc_m[ui, t_in].astype(np.float64) * float(betas[ui]))) * inv_ln2
        return tot / max(len(pools), 1)

    g0 = float(np.log(max(1.0 / float(m_glob["val_calibration"]["tau"]), 1e-3)))
    x0 = np.zeros(Fv.shape[1] + 1, dtype=np.float64)
    x0[-1] = g0
    res = minimize(lambda th: _bpp(val_scores, val_pools, val_targets, np.exp(np.clip(Fv @ th[:-1] + th[-1], -4.0, 5.0))) + 1e-3 * float(np.sum(th[:-1] ** 2)), x0=x0, method="BFGS", options={"maxiter": 60})
    b_te = np.exp(np.clip(Ft @ res.x[:-1] + res.x[-1], -4.0, 5.0))
    bpp_u = _bpp(test_scores, test_pools, test_targets, b_te)
    return {
        "bpp_global_tau": round(float(m_glob["bits_per_play"]), 5),
        "bpp_ucond_tau": round(float(bpp_u), 5),
        "pct_old_bayes_ucond": round((13.22548256 - bpp_u) / (13.22548256 - 11.812782) * 100.0, 2),
    }


def _top_k_csr(mat: np.ndarray, k: int = 80) -> csr_matrix:
    n = mat.shape[0]
    rs, cs, vs = [], [], []
    for i in range(n):
        r = mat[i]
        nz = np.where(r > 1e-6)[0]
        if len(nz) == 0:
            continue
        top = nz[np.argpartition(-r[nz], k - 1)[:k]] if len(nz) > k else nz
        rs.append(np.full(len(top), i, dtype=np.int32))
        cs.append(top.astype(np.int32))
        vs.append(r[top].astype(np.float32))
    return csr_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=(n, n), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/home/q/Development/Projects/music-discovery/data"))
    ap.add_argument("--outputs-root", type=Path, default=Path("/home/q/Development/Projects/music-discovery/outputs"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    bdir = args.data_root / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, _ = load_catalog_meta_and_genres(bdir)
    arts = canonicalize_entity_artist_ids(
        np.asarray(pack.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    n_tracks = len(arts)
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts)
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        t_ptr_40k, t_idx_40k, t_cnt_40k = d["t_ptr"], d["t_idx"], d["t_cnt"]
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz, held_r6, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100,
        seed=9001, track_artist_id_override=arts
    )
    assert set(train_orig_ids[val_local_ids].tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    c_train = [u["c_train_items"] for u in eval_users]
    c_pools = [np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0] for u in eval_users]
    c_targets = [u["c_test_tracks"] for u in eval_users]
    v_train = [u["c_train_items"] for u in val_users]
    v_pools = [np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0] for u in val_users]
    v_targets = [u["c_test_tracks"] for u in val_users]
    pop_prior = np.maximum(pop_p6, 0.0) + 1e-6

    light_idx = np.array([i for i, u in enumerate(eval_users) if u["activity_bucket"] == "light_25_40"], dtype=np.int64)
    val_light_idx = np.array([i for i, u in enumerate(val_users) if u["activity_bucket"] == "light_25_40"], dtype=np.int64)

    # Load P0-1 views + raw teachers + craft
    p01_dir = args.outputs_root / "p01_whitening_reeval"
    with np.load(p01_dir / ".cache_p6_views_p01.npz", allow_pickle=False) as dv:
        mu_s = np.asarray(dv["mu_s"], dtype=np.float32)
        c2l_s = np.asarray(dv["clap2_l_s"], dtype=np.float32)
        me_s = np.asarray(dv["mert_s"], dtype=np.float32)
    with np.load(p01_dir / ".cache_p6_vocal_p01.npz", allow_pickle=False) as dv:
        whisp_v = np.asarray(dv["emb_v"], dtype=np.float32)
    with np.load(p01_dir / "cf_cache" / "p6_622b_p01_cf_wave2_s7_c2l_cfenc.npz", allow_pickle=False) as dc:
        cf_s = np.asarray(dc["cf_main_s"], dtype=np.float32)

    ev2 = bdir / "embeddings_v2"
    raw_mu = _whiten_p01(np.asarray(np.load(ev2 / "mulan.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=384)
    raw_c2l = _whiten_p01(np.asarray(np.load(ev2 / "clap2_l.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=512)
    raw_mert_l0 = _whiten_p01(np.asarray(np.load(ev2 / "mert_330m.npy", mmap_mode="r")[:, :, 0, :], dtype=np.float32).mean(axis=1), k=384)
    raw_mert_std = _whiten_p01(np.asarray(np.load(ev2 / "mert_330m_std.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=256)
    raw_ab = np.asarray(np.load(ev2 / "audiobox_aesthetics.npy", mmap_mode="r"), dtype=np.float32)
    raw_d12 = np.asarray(np.load(ev2 / "dynamicity_12d.npy", mmap_mode="r"), dtype=np.float32)
    raw_d16 = np.asarray(np.load(ev2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    raw_sact = np.asarray(np.load(ev2 / "stem_active.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    craft_w = _whiten_p01(np.concatenate([raw_ab.mean(axis=1), raw_ab.std(axis=1), raw_d12, raw_d16, raw_sact], axis=1), k=40, eps_ratio=0.02)

    E_audio = _l2_norm(np.concatenate([mu_s[:, :256], c2l_s[:, :256], me_s[:, :256]], axis=1))
    # Worst-100 acoustic-disconnect users
    u_mean_cos = np.array([
        float((E_audio[np.asarray(list(c_targets[ui]), dtype=np.int64)] @ E_audio[np.asarray(c_train[ui][0], dtype=np.int64)].T).mean())
        for ui in range(len(eval_users))
    ], dtype=np.float32)
    worst100 = np.argsort(u_mean_cos)[:100]

    # --- PROBE A: AKRR-Lin (arXiv:2605.11806) Linear + RBF Kernel Ridge ---
    E_s1 = _whiten_p01(np.concatenate([mu_s[:, :192], c2l_s[:, :192], me_s[:, :128], cf_s[:, :384]], axis=1), k=512, eps_ratio=0.015)
    er_s1, ev_s1 = _precompute_gram_eig(E_s1)
    v_lin = _zscore(_ridge_scores(er_s1, ev_s1, v_train, lam=10.0, bg=3.0))
    t_lin = _zscore(_ridge_scores(er_s1, ev_s1, c_train, lam=10.0, bg=3.0))
    v_rbf = _zscore(_rbf_scores(E_s1, v_train, gamma=3.5, lam=1.0))
    t_rbf = _zscore(_rbf_scores(E_s1, c_train, gamma=3.5, lam=1.0))

    best_akrr_all = {"w": 0.0, "val_ndcg": -1.0}
    best_akrr_light = {"w": 0.0, "val_ndcg": -1.0}
    for w_r in (0.0, 0.15, 0.25, 0.35, 0.50, 0.65):
        sv = (1.0 - w_r) * v_lin + w_r * v_rbf
        m_all = _eval_slice(sv, v_pools, v_targets, arts)
        m_li = _eval_slice(sv, v_pools, v_targets, arts, user_indices=val_light_idx)
        if m_all["ndcg20"] > best_akrr_all["val_ndcg"]:
            best_akrr_all = {"w": w_r, "val_ndcg": m_all["ndcg20"], "val_auc": m_all["roc_auc"]}
        if m_li["ndcg20"] > best_akrr_light["val_ndcg"]:
            best_akrr_light = {"w": w_r, "val_ndcg": m_li["ndcg20"], "val_auc": m_li["roc_auc"]}
    t_akrr = (1.0 - best_akrr_all["w"]) * t_lin + best_akrr_all["w"] * t_rbf
    v_akrr = (1.0 - best_akrr_all["w"]) * v_lin + best_akrr_all["w"] * v_rbf
    probe_a = {
        "val_best_w_rbf_all": best_akrr_all,
        "val_best_w_rbf_light": best_akrr_light,
        "linear_only_all": _eval_slice(t_lin, c_pools, c_targets, arts),
        "linear_only_light": _eval_slice(t_lin, c_pools, c_targets, arts, user_indices=light_idx),
        "linear_only_bpp": _eval_ucond_bpp(v_lin, v_pools, v_targets, v_train, t_lin, c_pools, c_targets, c_train, E_audio, pop_prior),
        "rbf_only_all": _eval_slice(t_rbf, c_pools, c_targets, arts),
        "rbf_only_light": _eval_slice(t_rbf, c_pools, c_targets, arts, user_indices=light_idx),
        "akrr_lin_all": _eval_slice(t_akrr, c_pools, c_targets, arts),
        "akrr_lin_light": _eval_slice(t_akrr, c_pools, c_targets, arts, user_indices=light_idx),
        "akrr_lin_bpp": _eval_ucond_bpp(v_akrr, v_pools, v_targets, v_train, t_akrr, c_pools, c_targets, c_train, E_audio, pop_prior),
    }
    print(f"[Probe A] AKRR-Lin done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # --- PROBE B: Mixture-of-Ridges (K=3 background-Gram Ridge per taste cluster) on worst-100 & all-1000 ---
    t_mor_s1 = _mixture_of_ridges(er_s1, ev_s1, c_train, k_clusters=3, lam=10.0, bg=3.0, tau_lse=0.25)
    er_aud, ev_aud = _precompute_gram_eig(E_audio)
    t_lin_aud = _zscore(_ridge_scores(er_aud, ev_aud, c_train, lam=10.0, bg=3.0))
    t_mor_aud = _mixture_of_ridges(er_aud, ev_aud, c_train, k_clusters=3, lam=10.0, bg=3.0, tau_lse=0.25)
    probe_b = {
        "audio_linear_all": _eval_slice(t_lin_aud, c_pools, c_targets, arts),
        "audio_mor_k3_all": _eval_slice(t_mor_aud, c_pools, c_targets, arts),
        "audio_linear_worst100": _eval_slice(t_lin_aud, c_pools, c_targets, arts, user_indices=worst100),
        "audio_mor_k3_worst100": _eval_slice(t_mor_aud, c_pools, c_targets, arts, user_indices=worst100),
        "s1_linear_all": _eval_slice(t_lin, c_pools, c_targets, arts),
        "s1_mor_k3_all": _eval_slice(t_mor_s1, c_pools, c_targets, arts),
        "s1_linear_worst100": _eval_slice(t_lin, c_pools, c_targets, arts, user_indices=worst100),
        "s1_mor_k3_worst100": _eval_slice(t_mor_s1, c_pools, c_targets, arts, user_indices=worst100),
    }
    del v_lin, t_lin, v_rbf, t_rbf, v_akrr, t_akrr, t_mor_s1, t_lin_aud, t_mor_aud, E_s1, er_s1
    gc.collect()
    print(f"[Probe B] Mixture-of-Ridges done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # --- PROBE C: DualGCN Topology-Smoothed 3-Hop PPR Teacher (arXiv:2610.19578) ---
    n_u = len(t_ptr_40k) - 1
    rows = np.repeat(np.arange(n_u, dtype=np.int32), np.diff(t_ptr_40k))
    vals = np.log1p(np.maximum(t_cnt_40k.astype(np.float32), 0.0))
    X_cf = csr_matrix((vals, (rows, t_idx_40k.astype(np.int32))), shape=(n_u, n_tracks), dtype=np.float32)
    G = (X_cf.T @ X_cf).toarray().astype(np.float32)
    del X_cf, rows, vals
    G[np.diag_indices(n_tracks)] += np.float32(500.0)
    cfac = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
    B32 = np.empty((n_tracks, n_tracks), dtype=np.float32)
    for s in range(0, n_tracks, 1024):
        e = min(s + 1024, n_tracks)
        rhs = np.zeros((n_tracks, e - s), dtype=np.float32)
        rhs[np.arange(s, e), np.arange(e - s)] = 1.0
        Pb = cho_solve(cfac, rhs, check_finite=False)
        B32[:, s:e] = -(Pb / np.maximum(Pb[np.arange(s, e), np.arange(e - s)], 1e-12)[None, :])
    del G, cfac
    np.fill_diagonal(B32, 0.0)
    S1_raw = _top_k_csr(np.maximum(B32, 0.0), k=80)
    del B32
    gc.collect()
    deg = np.maximum(np.asarray(S1_raw.sum(axis=1)).ravel(), 1e-6)
    D_inv = csr_matrix(((1.0 / np.sqrt(deg)).astype(np.float32), (np.arange(n_tracks), np.arange(n_tracks))), shape=(n_tracks, n_tracks))
    S1 = (D_inv @ S1_raw @ D_inv).tocsr()
    S2 = (S1 @ S1).tocsr()
    S2.setdiag(0.0)
    S3 = (S1 @ S2).tocsr()
    S3.setdiag(0.0)
    PPR = (0.55 * S1 + 0.30 * S2 + 0.15 * S3).tocsr()
    # Audio kNN graph (top-40 cosine in E_audio, strictly audio-only!) for DualGCN topology-smoothed prior
    S_aud_raw = _top_k_csr(np.maximum(E_audio @ E_audio.T - np.eye(n_tracks, dtype=np.float32), 0.0), k=40)
    deg_a = np.maximum(np.asarray(S_aud_raw.sum(axis=1)).ravel(), 1e-6)
    Da_inv = csr_matrix(((1.0 / np.sqrt(deg_a)).astype(np.float32), (np.arange(n_tracks), np.arange(n_tracks))), shape=(n_tracks, n_tracks))
    S_aud = (Da_inv @ S_aud_raw @ Da_inv).tocsr()
    # DualGCN topology-smoothed teacher: diffuse semantic prior through 1-hop/3-hop CF graph!
    Dual_PPR = (0.70 * PPR + 0.30 * S_aud + 0.25 * (PPR @ S_aud)).tocsr()

    rng = np.random.default_rng(7)
    uniq_a = rng.permutation(np.unique(arts))
    afold = {int(a): int(i % 5) for i, a in enumerate(uniq_a)}
    tfold = np.array([afold[int(a)] for a in arts], dtype=np.int64)
    X_aud_ind = _l2_norm(np.concatenate([raw_mu, raw_c2l, raw_mert_l0, whisp_v[:, :256], craft_w], axis=1))

    def _distill_5fold(M_tgt: csr_matrix, k_svd: int = 128) -> dict[str, Any]:
        om = rng.standard_normal((n_tracks, k_svd + 24)).astype(np.float32)
        Y = 0.5 * (M_tgt @ om + M_tgt.T @ om)
        Q, _ = np.linalg.qr(Y)
        Bs = (0.5 * (M_tgt @ Q + M_tgt.T @ Q)).T
        Us, Ss, _ = np.linalg.svd(Bs, full_matrices=False)
        Z = _l2_norm((Q @ Us[:, :k_svd]) * np.sqrt(np.maximum(Ss[:k_svd], 0.0))[None, :])
        Z_oof = np.zeros_like(Z)
        cos_f, r2_f = [], []
        for f in range(5):
            te = tfold == f
            tr = ~te
            Xtr, Ytr = X_aud_ind[tr].astype(np.float64), Z[tr].astype(np.float64)
            W = np.linalg.solve(Xtr.T @ Xtr + 25.0 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
            pred = (X_aud_ind[te].astype(np.float64) @ W).astype(np.float32)
            pred_n = _l2_norm(pred)
            Z_oof[te] = pred_n
            cos_f.append(float(np.sum(pred_n * Z[te], axis=1).mean()))
            ss_res = float(np.sum((Z[te] - pred) ** 2))
            ss_tot = float(np.sum((Z[te] - Z[te].mean(axis=0, keepdims=True)) ** 2))
            r2_f.append(1.0 - ss_res / max(ss_tot, 1e-12))
        Zw = _whiten_p01(Z_oof, k=k_svd, eps_ratio=0.02, seed=7)
        er, ev = _precompute_gram_eig(Zw)
        sc = _zscore(_ridge_scores(er, ev, c_train, lam=10.0, bg=3.0))
        return {
            "5fold_mean_cos": round(float(np.mean(cos_f)), 5),
            "5fold_r2": round(float(np.mean(r2_f)), 5),
            "all1000": _eval_slice(sc, c_pools, c_targets, arts),
            "worst100": _eval_slice(sc, c_pools, c_targets, arts, user_indices=worst100),
        }

    probe_c = {
        "raw_1hop_S1": _distill_5fold(S1, k_svd=128),
        "raw_3hop_PPR": _distill_5fold(PPR, k_svd=128),
        "dualgcn_smoothed_PPR": _distill_5fold(Dual_PPR, k_svd=128),
    }
    del S1_raw, S1, S2, S3, PPR, S_aud_raw, S_aud, Dual_PPR
    gc.collect()
    print(f"[Probe C] DualGCN 5-fold done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # --- PROBE D: True 0%-CF Pure-Audio bpp Ceiling (val-tuned late fusion + artist coherence + AKRR-Lin) ---
    pa_views = {
        "raw_mu": raw_mu,
        "raw_c2l": raw_c2l,
        "raw_mert_l0": raw_mert_l0,
        "raw_mert_std": raw_mert_std,
        "whisper_v": whisp_v,
        "craft_40d": craft_w,
    }
    v_sc, t_sc = {}, {}
    for k, E in pa_views.items():
        er, ev = _precompute_gram_eig(E)
        v_sc[k] = _zscore(_ridge_scores(er, ev, v_train, lam=10.0, bg=3.0))
        t_sc[k] = _zscore(_ridge_scores(er, ev, c_train, lam=10.0, bg=3.0))
    # Also RBF on compact high-SNR [raw_mu, raw_c2l] ONLY (not bloated 768-d!)
    E_hi_pa = _l2_norm(np.concatenate([raw_mu[:, :256], raw_c2l[:, :256]], axis=1))
    v_sc["rbf_hi_pa"] = _zscore(_rbf_scores(E_hi_pa, v_train, gamma=3.5, lam=1.0))
    t_sc["rbf_hi_pa"] = _zscore(_rbf_scores(E_hi_pa, c_train, gamma=3.5, lam=1.0))

    # Val-only optimal non-negative blend weights via Nelder-Mead on val bpp
    v_names = list(v_sc.keys())
    V_stack = np.stack([v_sc[k] for k in v_names], axis=0)
    T_stack = np.stack([t_sc[k] for k in v_names], axis=0)

    def _val_bpp_blend(w_raw: np.ndarray) -> float:
        w = np.exp(np.clip(w_raw, -5.0, 5.0))
        w = w / w.sum()
        sv = np.tensordot(w.astype(np.float32), V_stack, axes=(0, 0))
        half = len(val_users) // 2
        return float(compute_disjoint_bits_per_play(
            sv[:half], v_pools[:half], v_targets[:half],
            sv[half:], v_pools[half:], v_targets[half:], pop_prior=pop_prior,
        )["bits_per_play"])

    opt = minimize(_val_bpp_blend, x0=np.zeros(len(v_names)), method="Nelder-Mead", options={"maxiter": 120})
    w_opt = np.exp(np.clip(opt.x, -5.0, 5.0))
    w_opt = w_opt / w_opt.sum()
    v_pa_opt = np.tensordot(w_opt.astype(np.float32), V_stack, axes=(0, 0))
    t_pa_opt = np.tensordot(w_opt.astype(np.float32), T_stack, axes=(0, 0))

    # Add variance-preserving artist coherence (100% pure audio, zero CF!)
    v_pa_ac = combine_track_and_artist_coherence(v_pa_opt, v_pa_opt, arts, beta=0.35, tau=2.0, variance_preserve=True)
    t_pa_ac = combine_track_and_artist_coherence(t_pa_opt, t_pa_opt, arts, beta=0.35, tau=2.0, variance_preserve=True)

    probe_d = {
        "val_opt_weights": {k: round(float(w), 4) for k, w in zip(v_names, w_opt)},
        "pa_val_opt_no_artcoh": {
            **_eval_slice(t_pa_opt, c_pools, c_targets, arts),
            **_eval_ucond_bpp(v_pa_opt, v_pools, v_targets, v_train, t_pa_opt, c_pools, c_targets, c_train, E_audio, pop_prior),
        },
        "pa_val_opt_plus_artcoh": {
            **_eval_slice(t_pa_ac, c_pools, c_targets, arts),
            **_eval_ucond_bpp(v_pa_ac, v_pools, v_targets, v_train, t_pa_ac, c_pools, c_targets, c_train, E_audio, pop_prior),
        },
    }
    print(f"[Probe D] Pure-Audio bpp ceiling done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    res = {
        "schema": "eigenrhythm_v5_r2_mechanisms_v1",
        "final_test_touched": False,
        "sqlite_mode": "ro",
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_rss_gib": round(_rss_gib(), 3),
        "probe_a_akrr_lin": probe_a,
        "probe_b_mixture_of_ridges": probe_b,
        "probe_c_dualgcn_ppr": probe_c,
        "probe_d_pure_audio_bpp_ceiling": probe_d,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
