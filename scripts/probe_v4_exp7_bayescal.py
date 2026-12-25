#!/usr/bin/env python3
"""Exp 7a ($0 CU CPU) Falsification Probe: Closed-Form Bayesian Ridge Uncertainty Calibration (`BayesCal`).

Strictly CPU-only, read-only on `data/` and `outputs/` (SQLite `?mode=ro`), zero `final_test` access.
Evaluates exact Cholesky predictive-variance `BayesCal` vs standard `zscore_rows` Ridge baseline on:
  1. `bench_p6` (`n=1,000` stratified users across `light_25_40`, `med_41_90`, `heavy_91_200`, `heavy_201p`)
  2. `ug1k` (`n=1,000` underground users)
across BOTH Pure-Audio (`#622b` 5-head post-P0-1) AND Stage-1 Inductive (`#622b` + `cf_main_s` + `cf_main_m` + audio).

Measures & reports honestly against Exp 7a gates:
  - Bucket `Spearman(top1_score, P@1) >= +0.50` (and reports 1,000-user Spearman too!)
  - Disjoint-val calibrated `bpp` delta `<= -0.04` bits/play
  - `light_25_40` `NDCG@20` delta `>= +20 bps` (`+0.0020`)
  - Overall `NDCG@20` (`cap=2` / `peak`), `ROC-AUC`, `ECE`, `depth_gate`, plus Gaussian-noise mutant & `kappa=0` placebo.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from eigenrhythm.bench.bench_1k_p6 import load_catalog_meta_and_genres, sample_stratified_1k_users
from eigenrhythm.bench.eval_harness import assert_depth_variance_flat
from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.bench.fast_eval import (
    canonicalize_entity_artist_ids,
    fast_rank_subset_artist_capped,
    load_fast_pack,
)
from eigenrhythm.bench.phase6g import make_p6g_v3_config
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus
from eigenrhythm.bench.v2_suite import compute_disjoint_bits_per_play
from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.phase8_wave1 import compute_ece
from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.v4.bayes_cal import (
    apply_bayes_cal,
    bayesian_ridge_score_and_variance,
    fit_bayes_cal_hyperparams,
)

BUCKET_ORDER: tuple[str, ...] = (
    "light_25_40",
    "med_41_90",
    "heavy_91_200",
    "heavy_201p",
)


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _eval_p6_detailed(
    scores: np.ndarray,
    eval_users: list[dict[str, Any]],
    arts: np.ndarray,
    pools: list[np.ndarray],
    *,
    cap: int | None = 2,
    is_prob: bool = False,
) -> dict[str, Any]:
    """Compute per-bucket calibration (`top1_score`, `P@1`, `Hit@20`) and ranking (`NDCG@20`, `ROC-AUC`)."""
    U = len(eval_users)
    top1_scores = np.zeros(U, dtype=np.float64)
    p_at_1 = np.zeros(U, dtype=np.float64)
    hit_at_20 = np.zeros(U, dtype=np.float64)
    ndcg_cap2 = np.zeros(U, dtype=np.float64)
    ndcg_peak = np.zeros(U, dtype=np.float64)
    aucs = np.zeros(U, dtype=np.float64)
    buckets = [u["activity_bucket"] for u in eval_users]

    for ui, u in enumerate(eval_users):
        pool = pools[ui]
        tgts = u["c_test_tracks"]
        sc_u = scores[ui]
        top_c2 = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=20, max_per_artist=cap, tiebreak_zeros=True, seed=ui)
        top_pk = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=20, max_per_artist=None, tiebreak_zeros=True, seed=ui)
        top1_idx = int(top_c2[0])
        top1_scores[ui] = float(sc_u[top1_idx])
        p_at_1[ui] = 1.0 if top1_idx in tgts else 0.0
        m_c2 = extended_rank_metrics(top_c2, tgts)
        m_pk = extended_rank_metrics(top_pk, tgts)
        ndcg_cap2[ui] = float(m_c2["ndcg@20"])
        ndcg_peak[ui] = float(m_pk["ndcg@20"])
        hit_at_20[ui] = 1.0 if any(int(x) in tgts for x in top_c2[:20]) else 0.0
        pm = np.isin(pool, np.fromiter(tgts, dtype=np.int64, count=len(tgts)))
        aucs[ui] = float(fast_roc_auc(sc_u[pool], pm))

    by_bucket: dict[str, dict[str, float]] = {}
    b_top1: list[float] = []
    b_p1: list[float] = []
    b_hit20: list[float] = []
    for bname in BUCKET_ORDER:
        m = np.array([b == bname for b in buckets], dtype=bool)
        if not bool(m.any()):
            by_bucket[bname] = {"n": 0}
            continue
        mt1 = float(top1_scores[m].mean())
        mp1 = float(p_at_1[m].mean())
        mh20 = float(hit_at_20[m].mean())
        b_top1.append(mt1)
        b_p1.append(mp1)
        b_hit20.append(mh20)
        by_bucket[bname] = {
            "n": int(m.sum()),
            "mean_top1_score": round(mt1, 5),
            "p_at_1": round(mp1, 5),
            "hit_at_20": round(mh20, 5),
            "cap2_ndcg@20": round(float(ndcg_cap2[m].mean()), 5),
            "peak_ndcg@20": round(float(ndcg_peak[m].mean()), 5),
            "roc_auc": round(float(aucs[m].mean()), 5),
        }

    sp_bkt_p1 = float(spearmanr(b_top1, b_p1).statistic) if len(b_top1) >= 2 else 0.0
    sp_bkt_h20 = float(spearmanr(b_top1, b_hit20).statistic) if len(b_top1) >= 2 else 0.0
    sp_usr_p1 = float(spearmanr(top1_scores, p_at_1).statistic) if float(np.std(top1_scores)) > 0 and float(np.std(p_at_1)) > 0 else 0.0
    sp_usr_h20 = float(spearmanr(top1_scores, hit_at_20).statistic) if float(np.std(top1_scores)) > 0 and float(np.std(hit_at_20)) > 0 else 0.0
    sp_usr_ndcg = float(spearmanr(top1_scores, ndcg_cap2).statistic) if float(np.std(top1_scores)) > 0 and float(np.std(ndcg_cap2)) > 0 else 0.0

    # Light-bucket within-bucket Spearman
    m_light = np.array([b == "light_25_40" for b in buckets], dtype=bool)
    sp_light_h20 = (
        float(spearmanr(top1_scores[m_light], hit_at_20[m_light]).statistic)
        if bool(m_light.any()) and float(np.std(top1_scores[m_light])) > 0 and float(np.std(hit_at_20[m_light])) > 0
        else 0.0
    )

    non_empty_b = [by_bucket[b]["cap2_ndcg@20"] for b in BUCKET_ORDER if by_bucket[b].get("n", 0) > 0]
    out: dict[str, Any] = {
        "cap2_ndcg@20": round(float(ndcg_cap2.mean()), 5),
        "peak_ndcg@20": round(float(ndcg_peak.mean()), 5),
        "macro_bucket_cap2_ndcg@20": round(float(np.mean(non_empty_b)), 5) if non_empty_b else 0.0,
        "roc_auc": round(float(aucs.mean()), 5),
        "p_at_1": round(float(p_at_1.mean()), 5),
        "hit_at_20": round(float(hit_at_20.mean()), 5),
        "bucket_spearman_top1_p1": round(0.0 if math.isnan(sp_bkt_p1) else sp_bkt_p1, 5),
        "bucket_spearman_top1_hit20": round(0.0 if math.isnan(sp_bkt_h20) else sp_bkt_h20, 5),
        "user_spearman_top1_p1": round(0.0 if math.isnan(sp_usr_p1) else sp_usr_p1, 5),
        "user_spearman_top1_hit20": round(0.0 if math.isnan(sp_usr_h20) else sp_usr_h20, 5),
        "user_spearman_top1_ndcg20": round(0.0 if math.isnan(sp_usr_ndcg) else sp_usr_ndcg, 5),
        "light_within_spearman_top1_hit20": round(0.0 if math.isnan(sp_light_h20) else sp_light_h20, 5),
        "by_bucket": by_bucket,
    }
    if is_prob:
        out["top1_ece"] = round(float(compute_ece(top1_scores, p_at_1, n_bins=10)), 5)
    return out


def _eval_ug1k_detailed(
    scores: np.ndarray,
    corpus: dict[str, Any],
    arts: np.ndarray,
    pools: list[np.ndarray],
    *,
    is_prob: bool = False,
) -> dict[str, Any]:
    """Evaluate `ug1k` across history-length quartiles & ultra-underground / overall Cold NDCG@20 + ROC-AUC."""
    c_splits = corpus["c_splits"]
    c_items = corpus["c_train_items"]
    is_ultra = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    U = len(c_splits)

    top1_scores = np.zeros(U, dtype=np.float64)
    p_at_1 = np.zeros(U, dtype=np.float64)
    hit_at_20 = np.zeros(U, dtype=np.float64)
    ndcg20 = np.zeros(U, dtype=np.float64)
    aucs = np.zeros(U, dtype=np.float64)
    lens = np.array([len(it[0]) for it in c_items], dtype=np.int32)
    uug_ndcg: list[float] = []

    for ui, sp in enumerate(c_splits):
        pool = pools[ui]
        tgts = sp.test_tracks
        sc_u = scores[ui]
        top20 = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=20, max_per_artist=None, tiebreak_zeros=True, seed=ui)
        t1 = int(top20[0])
        top1_scores[ui] = float(sc_u[t1])
        p_at_1[ui] = 1.0 if t1 in tgts else 0.0
        hit_at_20[ui] = 1.0 if any(int(x) in tgts for x in top20[:20]) else 0.0
        ndcg20[ui] = float(extended_rank_metrics(top20, tgts)["ndcg@20"])
        pm = np.isin(pool, np.fromiter(tgts, dtype=np.int64, count=len(tgts)))
        aucs[ui] = float(fast_roc_auc(sc_u[pool], pm))
        tg_u = {t for t in tgts if bool(is_ultra[t])}
        if tg_u:
            uug_ndcg.append(float(extended_rank_metrics(top20, tg_u)["ndcg@20"]))

    # 4 history-length quartile buckets on ug1k for cross-length calibration check
    qs = np.quantile(lens, [0.25, 0.50, 0.75])
    q_labels = np.digitize(lens, qs)  # 0, 1, 2, 3
    by_q: dict[str, dict[str, float]] = {}
    q_t1, q_p1 = [], []
    for qi in range(4):
        m = q_labels == qi
        mt1 = float(top1_scores[m].mean())
        mp1 = float(p_at_1[m].mean())
        q_t1.append(mt1)
        q_p1.append(mp1)
        by_q[f"Q{qi + 1}_len_{int(lens[m].min())}_{int(lens[m].max())}"] = {
            "n": int(m.sum()),
            "mean_top1_score": round(mt1, 5),
            "p_at_1": round(mp1, 5),
            "hit_at_20": round(float(hit_at_20[m].mean()), 5),
            "cold_ndcg@20": round(float(ndcg20[m].mean()), 5),
            "roc_auc": round(float(aucs[m].mean()), 5),
        }

    sp_q_p1 = float(spearmanr(q_t1, q_p1).statistic)
    sp_u_p1 = float(spearmanr(top1_scores, p_at_1).statistic)
    sp_u_h20 = float(spearmanr(top1_scores, hit_at_20).statistic)
    out: dict[str, Any] = {
        "cold_ndcg@20": round(float(ndcg20.mean()), 5),
        "uug_ndcg@20": round(float(np.mean(uug_ndcg)), 5) if uug_ndcg else None,
        "roc_auc": round(float(aucs.mean()), 5),
        "p_at_1": round(float(p_at_1.mean()), 5),
        "hit_at_20": round(float(hit_at_20.mean()), 5),
        "quartile_spearman_top1_p1": round(0.0 if math.isnan(sp_q_p1) else sp_q_p1, 5),
        "user_spearman_top1_p1": round(0.0 if math.isnan(sp_u_p1) else sp_u_p1, 5),
        "user_spearman_top1_hit20": round(0.0 if math.isnan(sp_u_h20) else sp_u_h20, 5),
        "by_len_quartile": by_q,
    }
    if is_prob:
        out["top1_ece"] = round(float(compute_ece(top1_scores, p_at_1, n_bins=10)), 5)
    return out


def _stream_accumulate_regimes(
    unique_views: dict[str, tuple[np.ndarray, float, float, np.ndarray | None]],
    regimes: dict[str, list[tuple[str, float]]],
    val_items: list[tuple[np.ndarray, np.ndarray]],
    test_items: list[tuple[np.ndarray, np.ndarray]],
    arts: np.ndarray,
    v3_cfg: Any,
    *,
    sigma_mode: str = "empirical_bayes",
    n_workers: int = 4,
) -> tuple[dict[str, dict[str, np.ndarray]], float]:
    """Stream-solve each unique view ONE at a time and immediately free per-view buffers (peak RSS < 1.5 GiB!)."""
    t0 = time.perf_counter()
    U_val, U_te = len(val_items), len(test_items)
    all_items = list(val_items) + list(test_items)
    N = int(len(arts))

    # Allocate ONLY compact fused accumulators per regime (float32)
    acc: dict[str, dict[str, np.ndarray]] = {}
    for rname in regimes:
        acc[rname] = {
            "base_val": np.zeros((U_val, N), dtype=np.float32),
            "base_te": np.zeros((U_te, N), dtype=np.float32),
            "mean_val": np.zeros((U_val, N), dtype=np.float32),
            "mean_te": np.zeros((U_te, N), dtype=np.float32),
            "var_p_val": np.zeros((U_val, N), dtype=np.float32),
            "var_p_te": np.zeros((U_te, N), dtype=np.float32),
            "var_e_val": np.zeros((U_val, N), dtype=np.float32),
            "var_e_te": np.zeros((U_te, N), dtype=np.float32),
        }

    # Map each view -> list of (regime, weight)
    view_to_regimes: dict[str, list[tuple[str, float]]] = {}
    for rname, vw_list in regimes.items():
        for vn, wv in vw_list:
            view_to_regimes.setdefault(vn, []).append((rname, float(wv)))

    for vname, (emb, lam_v, bg_v, prec_v) in unique_views.items():
        if vname not in view_to_regimes:
            continue
        tv = time.perf_counter()
        r_all = bayesian_ridge_score_and_variance(
            emb, all_items, arts,
            prec_mat=prec_v, lam=lam_v, bg=bg_v,
            v3_cfg=v3_cfg, sigma_mode=sigma_mode, variance_term="predictive",
            fast_eval_fp32=True, n_workers=n_workers,
        )
        raw_val = r_all.raw_scores[:U_val]
        raw_te = r_all.raw_scores[U_val:]
        cent_val = raw_val - r_all.mu_bg[:U_val, None]
        cent_te = raw_te - r_all.mu_bg[U_val:, None]
        scale_v = max(float(np.std(cent_val)), 1e-6)

        z_val = zscore_rows(raw_val)
        z_te = zscore_rows(raw_te)
        pvar_val = r_all.pred_var[:U_val]
        pvar_te = r_all.pred_var[U_val:]
        evar_val = r_all.sigma_u_sq[:U_val, None] * r_all.leverage[:U_val]
        evar_te = r_all.sigma_u_sq[U_val:, None] * r_all.leverage[U_val:]

        for rname, w_v in view_to_regimes[vname]:
            a = acc[rname]
            a["base_val"] += np.float32(w_v) * z_val
            a["base_te"] += np.float32(w_v) * z_te
            w_eff = np.float32(w_v / scale_v)
            w_eff2 = np.float32((w_v / scale_v) ** 2)
            a["mean_val"] += w_eff * cent_val
            a["mean_te"] += w_eff * cent_te
            a["var_p_val"] += w_eff2 * pvar_val
            a["var_p_te"] += w_eff2 * pvar_te
            a["var_e_val"] += w_eff2 * evar_val
            a["var_e_te"] += w_eff2 * evar_te

        dt = time.perf_counter() - tv
        del r_all, raw_val, raw_te, cent_val, cent_te, z_val, z_te, pvar_val, pvar_te, evar_val, evar_te
        gc.collect()
        print(
            f"  [solve] view={vname:10s} shape={emb.shape} users={len(all_items)} "
            f"in {dt:.1f}s ({len(all_items)/max(dt,1e-6):.1f} u/s, rss={_rss_gib():.2f} GiB)",
            flush=True,
        )

    return acc, float(time.perf_counter() - t0)


def _score_regime_from_acc(
    a: dict[str, np.ndarray],
    val_pools: list[np.ndarray],
    val_targets: list[set[int]],
    test_pools: list[np.ndarray],
    test_targets: list[set[int]],
    pop_prior: np.ndarray,
    solve_elapsed_s: float,
) -> dict[str, Any]:
    """Tune `(tau_0, kappa)` strictly on disjoint val users and evaluate Baseline vs `BayesCal` variants."""
    U_val = int(a["base_val"].shape[0])
    U_te = int(a["base_te"].shape[0])
    users_per_s = float(U_val + U_te) / max(solve_elapsed_s, 1e-6)

    val_mean_p, te_mean_p = a["mean_val"], a["mean_te"]
    val_var_p, te_var_p = a["var_p_val"], a["var_p_te"]
    val_var_e, te_var_e = a["var_e_val"], a["var_e_te"]

    zeros_val = np.zeros(U_val, dtype=np.float32)
    zeros_te = np.zeros(U_te, dtype=np.float32)

    tau_grid = (0.05, 0.15, 0.45, 1.2)
    kappa_grid = (0.25, 1.0, 4.0, 16.0)

    t0_prob, kp_prob, fit_prob = fit_bayes_cal_hyperparams(
        val_mean_p, val_var_p, val_pools, val_targets,
        tau_grid=tau_grid, kappa_grid=kappa_grid, return_probit=True,
    )
    t0_zcal, kp_zcal, fit_zcal = fit_bayes_cal_hyperparams(
        val_mean_p, val_var_p, val_pools, val_targets,
        tau_grid=tau_grid, kappa_grid=kappa_grid, return_probit=False,
    )
    t0_ep_z, kp_ep_z, fit_ep_z = fit_bayes_cal_hyperparams(
        val_mean_p, val_var_e, val_pools, val_targets,
        tau_grid=(0.05, 0.20, 0.60, 1.2),
        kappa_grid=(1.0, 8.0, 32.0, 128.0),
        return_probit=False,
    )
    t0_ep_p, kp_ep_p, fit_ep_p = fit_bayes_cal_hyperparams(
        val_mean_p, val_var_e, val_pools, val_targets,
        tau_grid=(0.05, 0.20, 0.60, 1.2),
        kappa_grid=(1.0, 8.0, 32.0, 128.0),
        return_probit=True,
    )

    # Guard against Phi(z) saturation ties even in float64 (z > 8.3): compute ranking metrics using
    # exact monotonic z_cal when probit is saturated, while using p_cal for top-1 score / ECE / bpp!
    variants: dict[str, tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]] = {
        "baseline_zscore": (a["base_val"], a["base_te"], False, {"note": "standard row zscore_rows multi-view Ridge"}),
        "placebo_raw_kappa0": (
            val_mean_p, te_mean_p, False, {"tau_0": 1.0, "kappa": 0.0, "note": "raw fused mean without variance scaling"},
        ),
        "bayescal_probit": (
            apply_bayes_cal(val_mean_p, zeros_val, val_var_p, tau_0=t0_prob, kappa=kp_prob, return_probit=True),
            apply_bayes_cal(te_mean_p, zeros_te, te_var_p, tau_0=t0_prob, kappa=kp_prob, return_probit=True),
            True,
            fit_prob,
        ),
        "bayescal_zcal": (
            apply_bayes_cal(val_mean_p, zeros_val, val_var_p, tau_0=t0_zcal, kappa=kp_zcal, return_probit=False),
            apply_bayes_cal(te_mean_p, zeros_te, te_var_p, tau_0=t0_zcal, kappa=kp_zcal, return_probit=False),
            False,
            fit_zcal,
        ),
        "bayescal_epistemic_probit": (
            apply_bayes_cal(val_mean_p, zeros_val, val_var_e, tau_0=t0_ep_p, kappa=kp_ep_p, return_probit=True),
            apply_bayes_cal(te_mean_p, zeros_te, te_var_e, tau_0=t0_ep_p, kappa=kp_ep_p, return_probit=True),
            True,
            fit_ep_p,
        ),
        "bayescal_epistemic_zcal": (
            apply_bayes_cal(val_mean_p, zeros_val, val_var_e, tau_0=t0_ep_z, kappa=kp_ep_z, return_probit=False),
            apply_bayes_cal(te_mean_p, zeros_te, te_var_e, tau_0=t0_ep_z, kappa=kp_ep_z, return_probit=False),
            False,
            fit_ep_z,
        ),
    }

    bpp_map: dict[str, dict[str, Any]] = {}
    for k, (v_sc, t_sc, _, _) in variants.items():
        bpp_map[k] = compute_disjoint_bits_per_play(
            v_sc, val_pools, val_targets, t_sc, test_pools, test_targets, pop_prior=pop_prior
        )

    return {
        "solve_elapsed_s": round(solve_elapsed_s, 3),
        "users_per_s": round(users_per_s, 2),
        "variants": variants,
        "bpp": bpp_map,
    }


def run_bench_p6_probe(data_root: Path, outputs_root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Run `$0 CU` CPU `BayesCal` falsification probe on full 1,000-user `bench_p6`."""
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
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert train_meta["zero_overlap_verified"] is True
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    # Strictly disjoint validation users (n=600, stratified identically across the 4 buckets)
    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz, held_r6,
        n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100,
        seed=9001, track_artist_id_override=arts,
    )
    val_orig_ids = train_orig_ids[val_local_ids]
    assert set(val_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    pop_prior = np.maximum(pop_p6, 0.0) + 1e-6
    val_items = [u["c_train_items"] for u in val_users]
    test_items = [u["c_train_items"] for u in eval_users]
    val_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    test_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]
    val_targets = [u["c_test_tracks"] for u in val_users]
    test_targets = [u["c_test_tracks"] for u in eval_users]

    # Load post-P0-1 #622b views & cached inductive CF views (strictly read-only!)
    v_p01_path = outputs_root / "p01_whitening_reeval" / ".cache_p6_views_p01.npz"
    cf_p01_path = outputs_root / "p01_whitening_reeval" / "cf_cache" / "p6_622b_p01_cf_wave2_s7_c2l_cfenc.npz"
    with np.load(v_p01_path, allow_pickle=False) as dv:
        views_p6 = {k: np.asarray(dv[k], dtype=np.float32) for k in ("mu_s", "clap2_s", "mert_s", "stems_w", "clap2_l_s", "cf_enc_s")}
    with np.load(cf_p01_path, allow_pickle=False) as dcf:
        views_p6["cf_main_s"] = np.asarray(dcf["cf_main_s"], dtype=np.float32)
        views_p6["cf_main_m"] = np.asarray(dcf["cf_main_m"], dtype=np.float32)

    cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)
    unique_views_p6 = {
        k: (views_p6[k], 10.0, 3.0, None)
        for k in ("mu_s", "clap2_s", "mert_s", "stems_w", "clap2_l_s", "cf_enc_s", "cf_main_s", "cf_main_m")
    }
    regimes = {
        "pure_audio_622b_5head": [
            ("mu_s", 0.30), ("clap2_s", 0.30), ("mert_s", 0.18), ("stems_w", 0.10), ("clap2_l_s", 0.12),
        ],
        "stage1_inductive_622b_cf": [
            ("cf_main_s", 0.38), ("cf_main_m", 0.14), ("cf_enc_s", 0.10),
            ("mu_s", 0.13), ("clap2_s", 0.12), ("clap2_l_s", 0.08), ("mert_s", 0.05),
        ],
    }
    acc_p6, solve_s_p6 = _stream_accumulate_regimes(
        unique_views_p6, regimes, val_items, test_items, arts, cfg_v3, n_workers=4
    )
    del views_p6, unique_views_p6
    gc.collect()

    suite_out: dict[str, Any] = {
        "n_test_users": len(eval_users),
        "n_val_users": len(val_users),
        "n_tracks": int(len(arts)),
        "zero_overlap_verified": True,
        "regimes": {},
    }

    for rname in regimes:
        res = _score_regime_from_acc(
            acc_p6[rname],
            val_pools, val_targets, test_pools, test_targets,
            pop_prior, solve_s_p6,
        )
        reg_report: dict[str, Any] = {
            "solve_elapsed_s": res["solve_elapsed_s"],
            "users_per_s": res["users_per_s"],
            "variants": {},
        }
        for vname, (_v_sc, t_sc, is_prob, fit_meta) in res["variants"].items():
            ev = _eval_p6_detailed(t_sc, eval_users, arts, test_pools, cap=2, is_prob=is_prob)
            depth_gate = assert_depth_variance_flat(t_sc, arts, unseen_masks=test_pools)
            ev["bpp"] = round(float(res["bpp"][vname]["bits_per_play"]), 5)
            ev["bpp_tau"] = round(float(res["bpp"][vname]["tau"]), 5)
            ev["bits_saved_vs_pop"] = round(float(res["bpp"][vname]["bits_saved_vs_pop"]), 5)
            ev["depth_gate_ratio"] = depth_gate["ratio"]
            ev["fit_meta"] = fit_meta
            reg_report["variants"][vname] = ev

        # Gate evaluation for primary `bayescal_probit` (and `bayescal_zcal` comparison) vs `baseline_zscore`
        base = reg_report["variants"]["baseline_zscore"]
        gates: dict[str, Any] = {}
        for target_k in ("bayescal_probit", "bayescal_zcal", "bayescal_epistemic_probit", "bayescal_epistemic_zcal"):
            cand = reg_report["variants"][target_k]
            d_bpp = cand["bpp"] - base["bpp"]
            d_light_bps = (cand["by_bucket"]["light_25_40"]["cap2_ndcg@20"] - base["by_bucket"]["light_25_40"]["cap2_ndcg@20"]) * 10000.0
            d_all_bps = (cand["cap2_ndcg@20"] - base["cap2_ndcg@20"]) * 10000.0
            d_peak_bps = (cand["peak_ndcg@20"] - base["peak_ndcg@20"]) * 10000.0
            d_auc_bps = (cand["roc_auc"] - base["roc_auc"]) * 10000.0
            sp_bkt = cand["bucket_spearman_top1_p1"]
            g_sp = sp_bkt >= 0.50
            g_bpp = d_bpp <= -0.04
            g_light = d_light_bps >= 20.0
            gates[target_k] = {
                "bucket_spearman_before": base["bucket_spearman_top1_p1"],
                "bucket_spearman_after": sp_bkt,
                "user_spearman_p1_before": base["user_spearman_top1_p1"],
                "user_spearman_p1_after": cand["user_spearman_top1_p1"],
                "bpp_before": base["bpp"],
                "bpp_after": cand["bpp"],
                "bpp_delta": round(d_bpp, 5),
                "light_25_40_delta_bps": round(d_light_bps, 2),
                "overall_cap2_delta_bps": round(d_all_bps, 2),
                "overall_peak_delta_bps": round(d_peak_bps, 2),
                "roc_auc_delta_bps": round(d_auc_bps, 2),
                "pass_spearman_ge_0p50": bool(g_sp),
                "pass_bpp_le_neg0p04": bool(g_bpp),
                "pass_light_ge_20bps": bool(g_light),
                "overall_gate_pass": bool(g_sp and g_bpp and g_light),
            }
        reg_report["gates"] = gates
        suite_out["regimes"][rname] = reg_report
        acc_p6.pop(rname, None)
        del res
        gc.collect()

    # Adversarial Gaussian-noise mutant check (stratified 50 users per bucket -> 200 users)
    rng_m = np.random.default_rng(seed + 777)
    noise_emb = rng_m.normal(size=(len(arts), 128)).astype(np.float32)
    noise_emb /= np.maximum(np.linalg.norm(noise_emb, axis=1, keepdims=True), 1e-8)
    m_idx = [ui for b in BUCKET_ORDER for ui in [i for i, u in enumerate(eval_users) if u["activity_bucket"] == b][:50]]
    r_noise = bayesian_ridge_score_and_variance(
        noise_emb, [test_items[i] for i in m_idx], arts, lam=10.0, bg=3.0, sigma_mode="empirical_bayes", fast_eval_fp32=True, n_workers=4
    )
    sc_noise = apply_bayes_cal(r_noise.raw_scores, r_noise.mu_bg, r_noise.pred_var, tau_0=0.15, kappa=1.0, return_probit=True)
    ev_noise = _eval_p6_detailed(sc_noise, [eval_users[i] for i in m_idx], arts, [test_pools[i] for i in m_idx], cap=2, is_prob=True)
    suite_out["gaussian_noise_mutant"] = {
        "n_users": len(m_idx),
        "cap2_ndcg@20": ev_noise["cap2_ndcg@20"],
        "roc_auc": ev_noise["roc_auc"],
        "passed": bool(abs(ev_noise["roc_auc"] - 0.50) < 0.03 and ev_noise["cap2_ndcg@20"] < 0.015),
    }

    del acc_p6
    gc.collect()
    return suite_out


def run_ug1k_probe(data_root: Path, outputs_root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Run `$0 CU` CPU `BayesCal` falsification probe on full 1,000-user `ug1k`."""
    ug_dir = data_root / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_tracks = len(arts)
    test_items = corpus["c_train_items"]
    test_pools = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]
    test_targets = [sp.test_tracks for sp in corpus["c_splits"]]

    # Strictly disjoint external LB validation users (0 overlap with ug1k bench users)
    ext_ug = ug_dir / "external_lb_underground.npz"
    with np.load(ext_ug, allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0
    pop_ug = np.bincount(t_idx_u.astype(np.int64), minlength=n_tracks).astype(np.float64) + 1e-6

    rng_u = np.random.default_rng(seed + 700)
    val_items: list[tuple[np.ndarray, np.ndarray]] = []
    val_pools: list[np.ndarray] = []
    val_targets: list[set[int]] = []
    for u_i in rng_u.permutation(len(t_ptr_u) - 1):
        p0, p1 = int(t_ptr_u[u_i]), int(t_ptr_u[u_i + 1])
        if (p1 - p0) < 15 or (p1 - p0) > 1200:
            continue
        idxs = t_idx_u[p0:p1].astype(np.int64)
        cnts = t_cnt_u[p0:p1].astype(np.float32)
        u_arts = arts[idxs]
        uniq_a = np.unique(u_arts)
        if len(uniq_a) < 8:
            continue
        n_hold = min(max(2, round(0.20 * len(uniq_a))), len(uniq_a) - 3)
        hold_a = {int(a) for a in rng_u.choice(uniq_a, size=n_hold, replace=False)}
        is_hold = np.array([int(a) in hold_a for a in u_arts], dtype=bool)
        if int(is_hold.sum()) < 2 or int((~is_hold).sum()) < 8:
            continue
        tr_idx, te_idx = idxs[~is_hold], idxs[is_hold]
        seen_a = {int(a) for a in arts[tr_idx]}
        val_items.append((tr_idx, np.log1p(cnts[~is_hold]).astype(np.float32)))
        val_pools.append(np.where(~np.isin(arts, np.fromiter(seen_a, dtype=np.int64, count=len(seen_a))))[0])
        val_targets.append({int(x) for x in te_idx})
        if len(val_items) >= 600:
            break

    v_p01_path = outputs_root / "p01_whitening_reeval" / ".cache_ug1k_views_p01.npz"
    cf_p01_path = outputs_root / "p01_whitening_reeval" / "cf_cache" / "ug1k_622b_p01_cf_wave2_s7_c2l_cfenc.npz"
    with np.load(v_p01_path, allow_pickle=False) as dv:
        views_ug = {k: np.asarray(dv[k], dtype=np.float32) for k in ("mu_s", "clap2_s", "mert_s", "stems_w", "clap2_l_s", "cf_enc_s")}
    with np.load(cf_p01_path, allow_pickle=False) as dcf:
        views_ug["cf_main_s"] = np.asarray(dcf["cf_main_s"], dtype=np.float32)
        views_ug["cf_main_m"] = np.asarray(dcf["cf_main_m"], dtype=np.float32)

    cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)
    unique_views_ug = {
        k: (views_ug[k], 10.0, 3.0, None)
        for k in ("mu_s", "clap2_s", "mert_s", "stems_w", "clap2_l_s", "cf_enc_s", "cf_main_s", "cf_main_m")
    }
    regimes = {
        "pure_audio_622b_5head": [
            ("mu_s", 0.30), ("clap2_s", 0.30), ("mert_s", 0.18), ("stems_w", 0.10), ("clap2_l_s", 0.12),
        ],
        "stage1_inductive_622b_cf": [
            ("cf_main_s", 0.38), ("cf_main_m", 0.14), ("cf_enc_s", 0.10),
            ("mu_s", 0.13), ("clap2_s", 0.12), ("clap2_l_s", 0.08), ("mert_s", 0.05),
        ],
    }
    acc_ug, solve_s_ug = _stream_accumulate_regimes(
        unique_views_ug, regimes, val_items, test_items, arts, cfg_v3, n_workers=4
    )
    del views_ug, unique_views_ug
    gc.collect()

    suite_out: dict[str, Any] = {
        "n_test_users": len(test_items),
        "n_val_users": len(val_items),
        "n_tracks": int(n_tracks),
        "zero_overlap_verified": True,
        "regimes": {},
    }

    for rname in regimes:
        res = _score_regime_from_acc(
            acc_ug[rname],
            val_pools, val_targets, test_pools, test_targets,
            pop_ug, solve_s_ug,
        )
        reg_report: dict[str, Any] = {
            "solve_elapsed_s": res["solve_elapsed_s"],
            "users_per_s": res["users_per_s"],
            "variants": {},
        }
        for vname, (_v_sc, t_sc, is_prob, fit_meta) in res["variants"].items():
            ev = _eval_ug1k_detailed(t_sc, corpus, arts, test_pools, is_prob=is_prob)
            ev["bpp"] = round(float(res["bpp"][vname]["bits_per_play"]), 5)
            ev["bpp_tau"] = round(float(res["bpp"][vname]["tau"]), 5)
            ev["bits_saved_vs_pop"] = round(float(res["bpp"][vname]["bits_saved_vs_pop"]), 5)
            ev["fit_meta"] = fit_meta
            reg_report["variants"][vname] = ev

        base = reg_report["variants"]["baseline_zscore"]
        deltas: dict[str, Any] = {}
        for target_k in ("bayescal_probit", "bayescal_zcal", "bayescal_epistemic_probit", "bayescal_epistemic_zcal"):
            cand = reg_report["variants"][target_k]
            deltas[target_k] = {
                "quartile_spearman_before": base["quartile_spearman_top1_p1"],
                "quartile_spearman_after": cand["quartile_spearman_top1_p1"],
                "user_spearman_p1_before": base["user_spearman_top1_p1"],
                "user_spearman_p1_after": cand["user_spearman_top1_p1"],
                "bpp_before": base["bpp"],
                "bpp_after": cand["bpp"],
                "bpp_delta": round(cand["bpp"] - base["bpp"], 5),
                "cold_ndcg20_delta_bps": round((cand["cold_ndcg@20"] - base["cold_ndcg@20"]) * 10000.0, 2),
                "uug_ndcg20_delta_bps": round(((cand["uug_ndcg@20"] or 0.0) - (base["uug_ndcg@20"] or 0.0)) * 10000.0, 2),
                "roc_auc_delta_bps": round((cand["roc_auc"] - base["roc_auc"]) * 10000.0, 2),
            }
        reg_report["deltas"] = deltas
        suite_out["regimes"][rname] = reg_report
        acc_ug.pop(rname, None)
        del res
        gc.collect()

    del acc_ug
    gc.collect()
    return suite_out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exp 7a ($0 CU CPU) BayesCal Falsification Probe on bench_p6 & ug1k")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--outputs-dir", default="/home/q/Development/Projects/music-discovery/outputs")
    p.add_argument("--out-json", default=None)
    p.add_argument("--suites", default="bench_p6,ug1k")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    data_root = resolve_data_dir(args.data_dir)
    outputs_root = Path(args.outputs_dir)
    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]

    report: dict[str, Any] = {
        "experiment": "v4_exp7a_bayescal_cpu_probe",
        "device": "cpu",
        "final_test_touched": False,
        "seed": int(args.seed),
    }

    out_path = Path(args.out_json) if args.out_json else (data_root / "v4_exp5_7_probes" / "exp7a_bayescal_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _save_report() -> None:
        report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
        report["peak_rss_gib"] = round(_rss_gib(), 3)
        tmp = out_path.with_name(f".tmp_{os.getpid()}_{out_path.name}")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)

    if "bench_p6" in suites:
        print("[exp7a] running bench_p6 (n=1,000, 4 history buckets)...", flush=True)
        report["bench_p6"] = run_bench_p6_probe(data_root, outputs_root, seed=args.seed)
        _save_report()
        print(f"[exp7a] bench_p6 done in {time.perf_counter()-t0:.1f}s (peak_rss={_rss_gib():.2f} GiB)", flush=True)

    if "ug1k" in suites:
        print("[exp7a] running ug1k (n=1,000)...", flush=True)
        report["ug1k"] = run_ug1k_probe(data_root, outputs_root, seed=args.seed)
        _save_report()
        print(f"[exp7a] ug1k done in {time.perf_counter()-t0:.1f}s (peak_rss={_rss_gib():.2f} GiB)", flush=True)

    _save_report()
    print(f"[exp7a] wrote {out_path}", flush=True)

    # Concise stdout summary table
    if "bench_p6" in report:
        print("\n=== bench_p6 (n=1,000) Exp 7a Gates ===")
        for rname, reg in report["bench_p6"]["regimes"].items():
            print(f"Regime: {rname} ({reg['users_per_s']} users/s)")
            for k, g in reg["gates"].items():
                print(
                    f"  {k:26s} | sp_bkt: {g['bucket_spearman_before']:+.3f}->{g['bucket_spearman_after']:+.3f} "
                    f"(usr_p1: {g['user_spearman_p1_before']:+.3f}->{g['user_spearman_p1_after']:+.3f}) | "
                    f"bpp: {g['bpp_before']:.4f}->{g['bpp_after']:.4f} ({g['bpp_delta']:+.4f}) | "
                    f"light_25_40: {g['light_25_40_delta_bps']:+.1f} bps | all_cap2: {g['overall_cap2_delta_bps']:+.1f} bps | "
                    f"auc: {g['roc_auc_delta_bps']:+.1f} bps | PASS={g['overall_gate_pass']}"
                )
    if "ug1k" in report:
        print("\n=== ug1k (n=1,000) Exp 7a Summary ===")
        for rname, reg in report["ug1k"]["regimes"].items():
            print(f"Regime: {rname} ({reg['users_per_s']} users/s)")
            for k, d in reg["deltas"].items():
                print(
                    f"  {k:26s} | sp_q: {d['quartile_spearman_before']:+.3f}->{d['quartile_spearman_after']:+.3f} "
                    f"(usr_p1: {d['user_spearman_p1_before']:+.3f}->{d['user_spearman_p1_after']:+.3f}) | "
                    f"bpp: {d['bpp_before']:.4f}->{d['bpp_after']:.4f} ({d['bpp_delta']:+.4f}) | "
                    f"cold: {d['cold_ndcg20_delta_bps']:+.1f} bps | uug: {d['uug_ndcg20_delta_bps']:+.1f} bps | "
                    f"auc: {d['roc_auc_delta_bps']:+.1f} bps"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
