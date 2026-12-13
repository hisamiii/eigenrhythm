"""One-time Stage-1 & Stage-2 candidate matrix cache builder for Phase 8 Wave 2A.

Reuses Wave 1's cached `data/phase8_wave1/` views & A02 OOF/R6/fold5 `.npz` files and saves
complete Stage-1 per-view scores, Stage-2 Top-500 feature matrices, top-32 history arrays,
and strict 5-fold 0-play-artist caches into `data/phase8_wave2/` so every Wave-2A bake-off
runs in seconds on ROCm GPU / CPU!
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.bench.bench_1k_p6 import sample_stratified_1k_users
from eigenrhythm.bench.external_lb_cf import (
    compute_exposure_background_gram,
    fit_debiased_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import _pack_events, fast_rank_subset, load_fast_pack
from eigenrhythm.bench.phase6g import make_p6g_v3_config
from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.phase8_wave1 import (
    AnchorBankDBSN,
    XViewRankFuser,
    build_wave1_stage2_features,
    compute_ridge_posterior_std,
    extract_user_router_features,
)
from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    make_loo_artist_embeddings,
    solve_eb_ridge_weights_fast,
)

log = logging.getLogger(__name__)


def _pack_top_history(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    max_len: int = 32,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack top-`max_len` weighted history track indices/weights/masks for fast GPU TastePFN/LoRA."""
    U = len(user_items)
    h_idx = np.zeros((U, max_len), dtype=np.int32)
    h_w = np.zeros((U, max_len), dtype=np.float32)
    h_mask = np.zeros((U, max_len), dtype=bool)
    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        w = np.asarray(y, dtype=np.float32).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5)
        if L > max_len:
            top = np.argpartition(-w, max_len - 1)[:max_len]
            top = top[np.argsort(-w[top], kind="mergesort")]
        else:
            top = np.argsort(-w, kind="mergesort")
        k = len(top)
        h_idx[ui, :k] = np.asarray(idxs, dtype=np.int32)[top]
        w_sel = w[top]
        h_w[ui, :k] = w_sel / (float(w_sel.mean()) + 1e-6)
        h_mask[ui, :k] = True
    return h_idx, h_w, h_mask


def _build_user_ctx(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    neutral_emb: np.ndarray,
    atyp: np.ndarray,
    arts: np.ndarray,
) -> np.ndarray:
    """Build 5-d user reliability context: `[log_len, entropy, atyp_mean, top_art_share, audio_coh]`."""
    base = extract_user_router_features(user_items, neutral_emb, atyp)  # (U, 4)
    U = len(user_items)
    top_share = np.zeros(U, dtype=np.float32)
    for u, (idxs, _) in enumerate(user_items):
        if len(idxs) > 0:
            _, cnts = np.unique(arts[idxs], return_counts=True)
            top_share[u] = float(cnts.max() / max(len(idxs), 1))
    out = np.column_stack([base, top_share]).astype(np.float32)
    return out


def _build_item_ctx(
    atyp_c2: np.ndarray,
    atyp_mu: np.ndarray,
    r_cf: np.ndarray,
    cf_emb: np.ndarray,
    mu_emb: np.ndarray,
    c2_emb: np.ndarray,
    arts: np.ndarray,
) -> np.ndarray:
    """Build 6-d item reliability context: `[atyp_c2, atyp_mu, r_cf_z, coh_cf, coh_mu, coh_c2]`."""
    loo_cf, _ = make_loo_artist_embeddings(cf_emb, arts)
    loo_mu, _ = make_loo_artist_embeddings(mu_emb, arts)
    loo_c2, _ = make_loo_artist_embeddings(c2_emb, arts)
    coh_cf = np.sum(cf_emb * loo_cf, axis=1).astype(np.float32)
    coh_mu = np.sum(mu_emb * loo_mu, axis=1).astype(np.float32)
    coh_c2 = np.sum(c2_emb * loo_c2, axis=1).astype(np.float32)
    r_z = ((r_cf - r_cf.mean()) / (r_cf.std() + 1e-6)).astype(np.float32)
    return np.column_stack([atyp_c2, atyp_mu, r_z, coh_cf, coh_mu, coh_c2]).astype(np.float32)


def _score_single_views(
    specs: list[UnifiedViewSpec],
    user_items: list[tuple[np.ndarray, np.ndarray]],
    arts: np.ndarray,
    cfg: Any,
    *,
    user_recs: list[np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Score each individual Ridge view independently (z-scored per user) for Soft PoE gating."""
    out: dict[str, np.ndarray] = {}
    for sp in specs:
        if sp.w_ridge <= 0.0:
            continue
        W = solve_eb_ridge_weights_fast(
            sp.emb, user_items, arts,
            prec_mat=sp.eb_prec, bg_gram=sp.bg_gram,
            user_recs=user_recs, rec_boost=cfg.rec_boost, v3_cfg=cfg,
        )
        sc = (W @ sp.emb.T).astype(np.float32)
        out[sp.name] = zscore_rows(sc).astype(np.float32)
    return out


def build_p6_wave2_cache(
    *,
    data_dir: Path | None = None,
    seed: int = 7,
    force: bool = False,
    fold5_only: bool = False,
    skip_fold5: bool = False,
) -> dict[str, Path]:
    """Cache all `bench_p6` Stage-1 views, Stage-2 Top-500 features, and 5-fold matrices."""
    t0 = time.time()
    torch.set_num_threads(16)
    dd = resolve_data_dir(data_dir)
    bench_dir = dd / "bench_p6"
    w1_dir = dd / "phase8_wave1"
    w2_dir = dd / "phase8_wave2"
    w2_dir.mkdir(parents=True, exist_ok=True)

    p_s1 = w2_dir / "p6_s1_cache.npz"
    p_s2 = w2_dir / "p6_s2_cache.npz"
    p_f5 = w2_dir / "p6_fold5_cache.npz"
    if (not force) and (not fold5_only) and p_s1.exists() and p_s2.exists() and p_f5.exists():
        log.info("[p6 cache] Already exists in %s, skipping rebuild.", w2_dir)
        return {"s1": p_s1, "s2": p_s2, "fold5": p_f5}

    pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    arts = pack.track_artist_id
    N, n_art = len(arts), int(arts.max()) + 1
    held_r6 = pack.held_r6_indices
    held_r6_set = {int(x) for x in held_r6}
    eval_users, _, _ = sample_stratified_1k_users(bench_dir / "external_lb_100k.npz", held_r6, seed=2026)

    ext_tr = bench_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(ext_tr, allow_pickle=False) as d:
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)

    vp6 = dict(np.load(w1_dir / "cache_p6_views.npz", allow_pickle=False))
    neutral_emb = np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1).astype(np.float32)
    neutral_emb /= np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8
    atyp_c2, atyp_mu = vp6["atyp_clap2"], vp6["atyp_mulan"]

    with np.load(bench_dir / "bench_1k_cache" / "projectors_1k.npz", allow_pickle=False) as d:
        cf_warm_s = np.asarray(d["cf_c2_main_s"], dtype=np.float32)
        cf_r6_warm_s = np.asarray(d["cf_c2_r6_s"], dtype=np.float32)
    with np.load(w1_dir / "p6_a02_cf_main.npz", allow_pickle=False) as d:
        cf_ind_g = np.asarray(d["cf_ind_g"], dtype=np.float32)
    with np.load(w1_dir / "p6_a02_cf_r6.npz", allow_pickle=False) as d:
        cf_r6_ind_g = np.asarray(d["cf_r6_ind_g"], dtype=np.float32)
    with np.load(w1_dir / "p6_a02_fold5.npz", allow_pickle=False) as d:
        oof_cf_ind_g = np.asarray(d["oof_cf_ind_g"], dtype=np.float32)
        fold5_data = {k: d[k] for k in d.files}

    r_warm_s = compute_csls_hubness(cf_warm_s, 20)
    r_ind_g = compute_csls_hubness(cf_ind_g, 20)
    r_r6_warm_s = compute_csls_hubness(cf_r6_warm_s, 20)
    r_r6_ind_g = compute_csls_hubness(cf_r6_ind_g, 20)
    r_oof_ind_g = compute_csls_hubness(oof_cf_ind_g, 20)

    log.info("[p6 cache] Fitting debiased P_eb & G_pop...")
    precs_deb = {
        k: fit_debiased_taste_precision(arr, ext_tr, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed)
        for k, arr in [
            ("cf_s", cf_warm_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }
    precs_r6_deb = {
        k: fit_debiased_taste_precision(arr, ext_tr, exclude_track_ids=held_r6_set, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed + 10)
        for k, arr in [
            ("cf_s", cf_r6_warm_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }
    allow_r6 = np.ones(N, dtype=bool)
    allow_r6[list(held_r6_set)] = False
    gpop_main = {
        k: compute_exposure_background_gram(arr, pop_p6, eta=0.50)
        for k, arr in [
            ("cf_s", cf_warm_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }
    gpop_r6 = {
        k: compute_exposure_background_gram(arr, pop_p6, eta=0.50, allow_mask=allow_r6)
        for k, arr in [
            ("cf_s", cf_r6_warm_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }

    db_st = AnchorBankDBSN.fit(vp6["stems_w"], n_anchors=2000, tau=0.08, n_iters=15, seed=seed)
    db_om = AnchorBankDBSN.fit(vp6["omar_w"], n_anchors=2000, tau=0.08, n_iters=15, seed=seed)

    # Exact same disjoint internal val (600) + train (5,400) users as Wave 1!
    val_users = sample_external_unseen_artist_users(ext_tr, arts, n_users=600, min_tracks=25, max_tracks=600, min_artists=12, seed=9901)
    val_uid_set = {u["user_idx"] for u in val_users}
    tr_users_raw = sample_external_unseen_artist_users(ext_tr, arts, n_users=6200, min_tracks=20, max_tracks=800, min_artists=10, seed=8801)
    tr_users = [u for u in tr_users_raw if u["user_idx"] not in val_uid_set][:5400]
    assert {u["user_idx"] for u in tr_users}.isdisjoint(val_uid_set)

    def _make_s1_specs(cfs, rcfs, cfi, rcfi, pm, bgm, *, w_cfs=0.50, w_cfi=0.18):
        rw, cw = 0.88, 0.12
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=w_cfs * rw, w_csls=0.50 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_s"), bg_gram=bgm.get("cf_s")),
            UnifiedViewSpec("cf_ind", cfi, rcfi, w_ridge=w_cfi * rw, w_csls=0.25 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_ind"), bg_gram=bgm.get("cf_ind")),
            UnifiedViewSpec("mu_s", vp6["mu_s"], vp6["r_mu_s"], w_ridge=0.12 * rw, w_csls=0.10 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_s"), bg_gram=bgm.get("mu_s")),
            UnifiedViewSpec("mu_m", vp6["mu_m"], vp6["r_mu_m"], w_ridge=0.04 * rw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_m"), bg_gram=bgm.get("mu_m")),
            UnifiedViewSpec("mert_s", vp6["mert_s"], vp6["r_mert_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mert_s"), bg_gram=bgm.get("mert_s")),
            UnifiedViewSpec("clap2_s", vp6["clap2_s"], vp6["r_clap2_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("clap2_s"), bg_gram=bgm.get("clap2_s")),
            UnifiedViewSpec("omar_w", vp6["omar_w"], vp6["r_omar_w"], w_csls=0.025 * cw),
            UnifiedViewSpec("stems_w", vp6["stems_w"], vp6["r_stems_w"], w_csls=0.025 * cw),
        ]

    cfg_s1 = make_p6g_v3_config(artist_coherence_beta=0.0, artist_coherence_tau=0.0)
    sp_main = _make_s1_specs(cf_warm_s, r_warm_s, cf_ind_g, r_ind_g, precs_deb, gpop_main)
    sp_r6 = _make_s1_specs(cf_r6_warm_s, r_r6_warm_s, cf_r6_ind_g, r_r6_ind_g, precs_r6_deb, gpop_r6)
    sp_oof = _make_s1_specs(
        oof_cf_ind_g, r_oof_ind_g, oof_cf_ind_g, r_oof_ind_g,
        {**precs_deb, "cf_s": precs_deb["cf_oof"], "cf_ind": precs_deb["cf_oof"]},
        {**gpop_main, "cf_s": gpop_main["cf_oof"], "cf_ind": gpop_main["cf_oof"]},
        w_cfs=0.34, w_cfi=0.34,
    )
    m_s1_main = EigenRhythmUnifiedV3(sp_main, cfg_s1)
    m_s1_r6 = EigenRhythmUnifiedV3(sp_r6, cfg_s1)
    m_s1_oof = EigenRhythmUnifiedV3(sp_oof, cfg_s1)
    m_pure_aud = EigenRhythmUnifiedV3(sp_main[2:6], cfg_s1)

    val_items = [u["train_items"] for u in val_users]
    c_items = [u["c_train_items"] for u in eval_users]
    r6_items = [u["r6_train_items"] for u in eval_users]

    # 1. Stage-1 view matrices + RidgeRank base
    log.info("[p6 cache] Computing Stage-1 view score matrices (val/eval/r6)...")
    val_tr, val_ar = m_s1_main.score_components(val_items, arts, compute_artist_coherence=True)
    val_aud = m_pure_aud.score(val_items, arts)
    val_dbsn = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], val_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], val_items))

    s1_tr, s1_ar = m_s1_main.score_components(c_items, arts, compute_artist_coherence=True)
    s1_aud = m_pure_aud.score(c_items, arts)
    s1_dbsn = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], c_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], c_items))

    s1_r6_tr, s1_r6_ar = m_s1_r6.score_components(r6_items, arts, compute_artist_coherence=True)
    s1_r6_aud = m_pure_aud.score(r6_items, arts)
    s1_r6_dbsn = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], r6_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], r6_items))

    val_pools = []
    for u in val_users:
        sm = np.zeros(n_art, dtype=bool)
        for a in u["seen_artists"]:
            sm[a] = True
        val_pools.append(np.flatnonzero(~sm[arts]))

    # W1-BUG-2 fix: replace raw depth-inflated `*_ar` (2.33x std ratio) with depth-variance-preserved LOO
    # `combine_track_and_artist_coherence(..., variance_preserve=True)` before RidgeRank fusion!
    beta_p6_loo = 0.25
    val_loo = combine_track_and_artist_coherence(val_tr, val_ar, arts, beta=beta_p6_loo, tau=0.0, variance_preserve=True)
    s1_loo = combine_track_and_artist_coherence(s1_tr, s1_ar, arts, beta=beta_p6_loo, tau=0.0, variance_preserve=True)
    s1_r6_loo = combine_track_and_artist_coherence(s1_r6_tr, s1_r6_ar, arts, beta=beta_p6_loo, tau=0.0, variance_preserve=True)

    xvr_p6 = XViewRankFuser.fit(
        [val_tr, val_loo, val_aud, val_dbsn],
        [u["test_tracks"] for u in val_users],
        val_pools,
        k_overlap=200, k_sample=400, l2_reg=80.0, bonus_shrink=200.0,
    )
    base_s1_val = xvr_p6.fuse([val_tr, val_loo, val_aud, val_dbsn], bonus_scale=0.0)
    base_s1_eval = xvr_p6.fuse([s1_tr, s1_loo, s1_aud, s1_dbsn], bonus_scale=0.0)
    base_s1_r6 = xvr_p6.fuse([s1_r6_tr, s1_r6_loo, s1_r6_aud, s1_r6_dbsn], bonus_scale=0.0)

    # Verify W1-BUG-2 zero depth-variance inflation on unseen-artist cold-start pool (d16+/d0 <= 1.05)
    from eigenrhythm.model.unified_v3 import compute_artist_other_counts
    n_other_p6 = compute_artist_other_counts(arts)
    m0_p6 = n_other_p6 == 0
    m16_p6 = n_other_p6 >= 15
    u0_vals, u16_vals = [], []
    for ui, u in enumerate(eval_users):
        unseen_m = ~np.isin(arts, list(u["c_seen_artists"]))
        u0_vals.append(base_s1_eval[ui, unseen_m & m0_p6])
        u16_vals.append(base_s1_eval[ui, unseen_m & m16_p6])
    unseen_d16_d0 = float(np.concatenate(u16_vals).std() / max(float(np.concatenate(u0_vals).std()), 1e-6))
    full_d16_d0 = float(base_s1_eval[:, m16_p6].std() / max(float(base_s1_eval[:, m0_p6].std()), 1e-6))
    log.info(
        "[p6 cache] W1-BUG-2 depth std check (beta=%.2f, w=%s): unseen d16+/d0=%.4f (<=1.05), full d16+/d0=%.4f",
        beta_p6_loo, np.round(xvr_p6.base_weights, 4).tolist(), unseen_d16_d0, full_d16_d0,
    )
    assert unseen_d16_d0 <= 1.05, f"W1-BUG-2 violated: unseen d16+/d0 = {unseen_d16_d0:.4f} > 1.05"

    # Individual view scores for Soft PoE gating (`A49`)
    val_vdict = _score_single_views(sp_main, val_items, arts, cfg_s1)
    ev_vdict = _score_single_views(sp_main, c_items, arts, cfg_s1)
    r6_vdict = _score_single_views(sp_r6, r6_items, arts, cfg_s1)

    # User & item reliability contexts
    u_ctx_val = _build_user_ctx(val_items, neutral_emb, atyp_c2, arts)
    u_ctx_ev = _build_user_ctx(c_items, neutral_emb, atyp_c2, arts)
    u_ctx_r6 = _build_user_ctx(r6_items, neutral_emb, atyp_c2, arts)
    i_ctx_main = _build_item_ctx(atyp_c2, atyp_mu, r_warm_s, cf_warm_s, vp6["mu_s"], vp6["clap2_s"], arts)
    i_ctx_r6 = _build_item_ctx(atyp_c2, atyp_mu, r_r6_warm_s, cf_r6_warm_s, vp6["mu_s"], vp6["clap2_s"], arts)

    # Save EB-Ridge W_cf for AnchorQE & DiffCold
    W_cf_val = solve_eb_ridge_weights_fast(cf_warm_s, val_items, arts, prec_mat=precs_deb["cf_s"], bg_gram=gpop_main["cf_s"], v3_cfg=cfg_s1)
    W_cf_ev = solve_eb_ridge_weights_fast(cf_warm_s, c_items, arts, prec_mat=precs_deb["cf_s"], bg_gram=gpop_main["cf_s"], v3_cfg=cfg_s1)
    W_cfi_val = solve_eb_ridge_weights_fast(cf_ind_g, val_items, arts, prec_mat=precs_deb["cf_ind"], bg_gram=gpop_main["cf_ind"], v3_cfg=cfg_s1)
    W_cfi_ev = solve_eb_ridge_weights_fast(cf_ind_g, c_items, arts, prec_mat=precs_deb["cf_ind"], bg_gram=gpop_main["cf_ind"], v3_cfg=cfg_s1)
    W_cfi_r6 = solve_eb_ridge_weights_fast(cf_r6_ind_g, r6_items, arts, prec_mat=precs_r6_deb["cf_ind"], bg_gram=gpop_r6["cf_ind"], v3_cfg=cfg_s1)

    s1_dict: dict[str, Any] = {
        "ridgerank_weights": xvr_p6.base_weights.astype(np.float32),
        "p6_loo_beta": np.float32(beta_p6_loo),
        "unseen_d16_d0_ratio": np.float32(unseen_d16_d0),
        "full_d16_d0_ratio": np.float32(full_d16_d0),
        "val_tr": val_tr.astype(np.float16), "val_ar": val_ar.astype(np.float16),
        "val_aud": val_aud.astype(np.float16), "val_dbsn": val_dbsn.astype(np.float16),
        "base_s1_val": base_s1_val.astype(np.float32),
        "s1_tr": s1_tr.astype(np.float16), "s1_ar": s1_ar.astype(np.float16),
        "s1_aud": s1_aud.astype(np.float16), "s1_dbsn": s1_dbsn.astype(np.float16),
        "base_s1_eval": base_s1_eval.astype(np.float32),
        "s1_r6_tr": s1_r6_tr.astype(np.float16), "s1_r6_ar": s1_r6_ar.astype(np.float16),
        "s1_r6_aud": s1_r6_aud.astype(np.float16), "s1_r6_dbsn": s1_r6_dbsn.astype(np.float16),
        "base_s1_r6": base_s1_r6.astype(np.float32),
        "u_ctx_val": u_ctx_val, "u_ctx_ev": u_ctx_ev, "u_ctx_r6": u_ctx_r6,
        "i_ctx_main": i_ctx_main, "i_ctx_r6": i_ctx_r6,
        "W_cf_val": W_cf_val, "W_cf_ev": W_cf_ev,
        "W_cfi_val": W_cfi_val, "W_cfi_ev": W_cfi_ev, "W_cfi_r6": W_cfi_r6,
    }
    for vn in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s"):
        s1_dict[f"val_v_{vn}"] = val_vdict[vn].astype(np.float16)
        s1_dict[f"ev_v_{vn}"] = ev_vdict[vn].astype(np.float16)
        s1_dict[f"r6_v_{vn}"] = r6_vdict[vn].astype(np.float16)
    np.savez_compressed(p_s1, **s1_dict)
    log.info("[p6 cache] Saved %s (%.1fs)", p_s1.name, time.time() - t0)

    # 2. Stage-2 Top-500 features (50% OOF + 50% Main, val, eval, r6) + top-32 history
    K_TOP = 500
    views_s2_main = {
        "cf_s": cf_warm_s, "r_cf_s": r_warm_s, "cf_m": cf_ind_g,
        "mu_s": vp6["mu_s"], "r_mu_s": vp6["r_mu_s"],
        "mert_s": vp6["mert_s"], "r_mert_s": vp6["r_mert_s"],
        "clap2_s": vp6["clap2_s"], "r_clap2_s": vp6["r_clap2_s"],
        "omar_w": vp6["omar_w"], "r_omar_w": vp6["r_omar_w"],
        "stems_w": vp6["stems_w"], "r_stems_w": vp6["r_stems_w"],
    }
    views_s2_oof = {**views_s2_main, "cf_s": oof_cf_ind_g, "r_cf_s": r_oof_ind_g, "cf_m": oof_cf_ind_g}
    views_s2_r6 = {**views_s2_main, "cf_s": cf_r6_warm_s, "r_cf_s": r_r6_warm_s, "cf_m": cf_r6_ind_g}

    ips_item = (1.0 / np.sqrt(np.maximum(pop_p6, 1.0))).astype(np.float32)
    ips_item = np.clip(ips_item / float(np.median(ips_item[pop_p6 > 0])), 0.4, 3.0)

    def _build_s2(users_l, s1_model, v_dict, pm_d, bgm_d, *, include_labels=True, use_base_sc=None):
        U_l = len(users_l)
        X_out = np.zeros((U_l, K_TOP, 43), dtype=np.float32)
        A_out = np.full((U_l, K_TOP), -1, dtype=np.int32)
        PA_out = np.zeros((U_l, K_TOP), dtype=np.float32)
        C_out = np.zeros((U_l, K_TOP), dtype=np.int32)
        Y_out = np.zeros((U_l, K_TOP), dtype=np.float32) if include_labels else None
        IPS_out = np.ones((U_l, K_TOP), dtype=np.float32) if include_labels else None
        for i0 in range(0, U_l, 600):
            i1 = min(U_l, i0 + 600)
            sub_u = users_l[i0:i1]
            sub_items = [u["train_items"] if "train_items" in u else u["c_train_items"] for u in sub_u]
            if use_base_sc is not None:
                bsc = use_base_sc[i0:i1]
            else:
                tr_c, ar_c = s1_model.score_components(sub_items, arts, compute_artist_coherence=True)
                loo_c = combine_track_and_artist_coherence(tr_c, ar_c, arts, beta=beta_p6_loo, tau=0.0, variance_preserve=True)
                aud_c = m_pure_aud.score(sub_items, arts)
                db_c = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], sub_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], sub_items))
                bsc = xvr_p6.fuse([tr_c, loo_c, aud_c, db_c], bonus_scale=0.0)
            sub_cands: list[np.ndarray] = []
            for j, u in enumerate(sub_u):
                sa = u["seen_artists"] if "seen_artists" in u else u["c_seen_artists"]
                sm = np.zeros(n_art, dtype=bool)
                for a in sa:
                    sm[a] = True
                pool = np.flatnonzero(~sm[arts])
                tk = fast_rank_subset(bsc[j], pool, top_k=K_TOP)
                sub_cands.append(tk)
                C_out[i0 + j, : len(tk)] = tk
                if include_labels and Y_out is not None and IPS_out is not None:
                    tp = u["test_plays"]
                    for ki, tid in enumerate(tk):
                        pl = tp.get(int(tid), 0.0)
                        if pl > 0.0:
                            Y_out[i0 + j, ki] = 3.0 if pl >= 3.0 else 1.0
                        IPS_out[i0 + j, ki] = ips_item[int(tid)]
            sig_c = compute_ridge_posterior_std(
                v_dict["cf_s"], sub_items, sub_cands, arts,
                prec_mat=pm_d.get("cf_s"), bg_gram=bgm_d.get("cf_s"), v3_cfg=cfg_s1,
            )
            db_sc_c = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], sub_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], sub_items))
            Xc, Ac, PAc, _ = build_wave1_stage2_features(
                sub_items, sub_cands, bsc, v_dict, arts,
                atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
                dbsn_acoustic_scores=db_sc_c, post_sigma=sig_c,
                precs=pm_d, bg_grams=bgm_d, v3_cfg=cfg_s1,
            )
            X_out[i0:i1] = Xc
            A_out[i0:i1] = Ac.astype(np.int32)
            PA_out[i0:i1] = PAc
        return X_out, A_out, PA_out, C_out, Y_out, IPS_out

    log.info("[p6 cache] Building Stage-2 Top-500 features (tr_oof, tr_main, val, eval, r6)...")
    n_half = len(tr_users) // 2
    pm_oof = {**precs_deb, "cf_s": precs_deb["cf_oof"], "cf_m": precs_deb["cf_oof"]}
    bgm_oof = {**gpop_main, "cf_s": gpop_main["cf_oof"], "cf_m": gpop_main["cf_oof"]}
    pm_main_s2 = {**precs_deb, "cf_m": precs_deb["cf_ind"]}
    bgm_main_s2 = {**gpop_main, "cf_m": gpop_main["cf_ind"]}

    X_tr_oof, A_tr_oof, PA_tr_oof, C_tr_oof, Y_tr_oof, IPS_tr_oof = _build_s2(tr_users[:n_half], m_s1_oof, views_s2_oof, pm_oof, bgm_oof)
    X_tr_main, A_tr_main, PA_tr_main, C_tr_main, Y_tr_main, IPS_tr_main = _build_s2(tr_users[n_half:], m_s1_main, views_s2_main, pm_main_s2, bgm_main_s2)
    X_val, A_val, PA_val, C_val, Y_val, _ = _build_s2(val_users, m_s1_main, views_s2_main, pm_main_s2, bgm_main_s2, use_base_sc=base_s1_val)
    X_val_oof, A_val_oof, PA_val_oof, C_val_oof, Y_val_oof, _ = _build_s2(val_users, m_s1_oof, views_s2_oof, pm_oof, bgm_oof)
    X_te, A_te, PA_te, C_te, _, _ = _build_s2(eval_users, m_s1_main, views_s2_main, pm_main_s2, bgm_main_s2, include_labels=False, use_base_sc=base_s1_eval)

    r6_cands = [fast_rank_subset(base_s1_r6[ui], held_r6, top_k=min(K_TOP, len(held_r6))) for ui in range(len(eval_users))]
    C_r6 = np.zeros((len(eval_users), K_TOP), dtype=np.int32)
    for ui, rc in enumerate(r6_cands):
        C_r6[ui, : len(rc)] = rc
    pm_r6_s2 = {**precs_r6_deb, "cf_m": precs_r6_deb["cf_ind"]}
    bgm_r6_s2 = {**gpop_r6, "cf_m": gpop_r6["cf_ind"]}
    sig_r6 = compute_ridge_posterior_std(cf_r6_warm_s, r6_items, r6_cands, arts, prec_mat=precs_r6_deb["cf_s"], bg_gram=gpop_r6["cf_s"], v3_cfg=cfg_s1)
    X_r6, A_r6, PA_r6, _ = build_wave1_stage2_features(
        r6_items, r6_cands, base_s1_r6, views_s2_r6, arts,
        atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
        dbsn_acoustic_scores=s1_r6_dbsn, post_sigma=sig_r6,
        precs=pm_r6_s2, bg_grams=bgm_r6_s2, v3_cfg=cfg_s1,
    )

    h_tr_oof = _pack_top_history([u["train_items"] for u in tr_users[:n_half]])
    h_tr_main = _pack_top_history([u["train_items"] for u in tr_users[n_half:]])
    h_val = _pack_top_history(val_items)
    h_te = _pack_top_history(c_items)
    h_r6 = _pack_top_history(r6_items)

    np.savez_compressed(
        p_s2,
        X_tr_oof=X_tr_oof.astype(np.float16), A_tr_oof=A_tr_oof, PA_tr_oof=PA_tr_oof.astype(np.float16),
        C_tr_oof=C_tr_oof, Y_tr_oof=Y_tr_oof.astype(np.float16), IPS_tr_oof=IPS_tr_oof.astype(np.float16),
        X_tr_main=X_tr_main.astype(np.float16), A_tr_main=A_tr_main, PA_tr_main=PA_tr_main.astype(np.float16),
        C_tr_main=C_tr_main, Y_tr_main=Y_tr_main.astype(np.float16), IPS_tr_main=IPS_tr_main.astype(np.float16),
        X_val=X_val, A_val=A_val, PA_val=PA_val, C_val=C_val, Y_val=Y_val,
        X_val_oof=X_val_oof.astype(np.float16), A_val_oof=A_val_oof, PA_val_oof=PA_val_oof.astype(np.float16),
        C_val_oof=C_val_oof, Y_val_oof=Y_val_oof.astype(np.float16),
        X_te=X_te, A_te=A_te, PA_te=PA_te, C_te=C_te,
        X_r6=X_r6, A_r6=A_r6.astype(np.int32), PA_r6=PA_r6, C_r6=C_r6,
        h_tr_oof_idx=h_tr_oof[0], h_tr_oof_w=h_tr_oof[1], h_tr_oof_mask=h_tr_oof[2],
        h_tr_main_idx=h_tr_main[0], h_tr_main_w=h_tr_main[1], h_tr_main_mask=h_tr_main[2],
        h_val_idx=h_val[0], h_val_w=h_val[1], h_val_mask=h_val[2],
        h_te_idx=h_te[0], h_te_w=h_te[1], h_te_mask=h_te[2],
        h_r6_idx=h_r6[0], h_r6_w=h_r6[1], h_r6_mask=h_r6[2],
    )
    log.info("[p6 cache] Saved %s (%.1fs)", p_s2.name, time.time() - t0)

    if skip_fold5 and p_f5.exists():
        log.info("[p6 cache] Skipping already-clean %s (--skip-fold5). Done in %.1fs!", p_f5.name, time.time() - t0)
        return {"s1": p_s1, "s2": p_s2, "fold5": p_f5}

    # 3. Strict 5-fold 0-play-artist Stage-1 & Stage-2 cache (n=4,967 user-folds)
    log.info("[p6 cache] Caching strict 5-fold 0-play-artist matrices...")
    f5_save: dict[str, Any] = {}
    for fi in range(5):
        f_arts = fold5_data[f"f_arts_{fi}"]
        excl_a = {int(x) for x in f_arts}
        cf_fi = np.asarray(fold5_data[f"cf_ind_f{fi}"], dtype=np.float32)
        r_fi = compute_csls_hubness(cf_fi, 20)
        pm_fi = {
            k: fit_debiased_taste_precision(arr, ext_tr, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
            )
        }
        allow_fi = ~np.isin(arts, f_arts)
        bgm_fi = {
            k: compute_exposure_background_gram(arr, pop_p6, eta=0.50, allow_mask=allow_fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
            )
        }
        m_fi = EigenRhythmUnifiedV3(_make_s1_specs(cf_fi, r_fi, cf_fi, r_fi, pm_fi, bgm_fi, w_cfs=0.34, w_cfi=0.34), cfg_s1)

        fi_items, fi_seen = [], []
        for u in eval_users:
            tr_i0, tr_w0 = u["c_train_items"]
            te_i0 = np.fromiter(u["c_test_tracks"], dtype=np.int64, count=len(u["c_test_tracks"]))
            te_w0 = np.array([math.log1p(u["c_test_plays"].get(int(t), 1.0)) for t in te_i0], dtype=np.float32)
            all_i = np.concatenate([tr_i0, te_i0])
            all_w = np.concatenate([tr_w0, te_w0])
            in_f = np.isin(arts[all_i], f_arts)
            if in_f.sum() < 1 or (~in_f).sum() < 10:
                continue
            f_tr_i = all_i[~in_f]
            fi_items.append((f_tr_i, all_w[~in_f]))
            fi_seen.append({int(a) for a in arts[f_tr_i]})

        tr_fi, ar_fi = m_fi.score_components(fi_items, arts, compute_artist_coherence=True)
        sc_fi_s1 = combine_track_and_artist_coherence(tr_fi, ar_fi, arts, beta=0.45, tau=0.0, variance_preserve=True)

        fi_cands = []
        C_fi = np.zeros((len(fi_items), K_TOP), dtype=np.int32)
        for j in range(len(fi_items)):
            sm = np.zeros(n_art, dtype=bool)
            for a in fi_seen[j]:
                sm[a] = True
            pool = np.flatnonzero(~sm[arts])
            tk = fast_rank_subset(sc_fi_s1[j], pool, top_k=K_TOP)
            fi_cands.append(tk)
            C_fi[j, : len(tk)] = tk

        v_fi = {**views_s2_main, "cf_s": cf_fi, "r_cf_s": r_fi, "cf_m": cf_fi}
        sig_fi = compute_ridge_posterior_std(cf_fi, fi_items, fi_cands, arts, prec_mat=pm_fi["cf_s"], bg_gram=bgm_fi["cf_s"], v3_cfg=cfg_s1)
        db_fi = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], fi_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], fi_items))
        X_fi, A_fi, PA_fi, _ = build_wave1_stage2_features(
            fi_items, fi_cands, sc_fi_s1, v_fi, arts,
            atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
            dbsn_acoustic_scores=db_fi, post_sigma=sig_fi,
            precs={**pm_fi, "cf_m": pm_fi["cf_ind"]}, bg_grams={**bgm_fi, "cf_m": bgm_fi["cf_ind"]}, v3_cfg=cfg_s1,
        )
        h_fi = _pack_top_history(fi_items)
        f5_save[f"sc_s1_f{fi}"] = sc_fi_s1.astype(np.float16)
        f5_save[f"X_f{fi}"] = X_fi.astype(np.float16)
        f5_save[f"A_f{fi}"] = A_fi.astype(np.int32)
        f5_save[f"PA_f{fi}"] = PA_fi.astype(np.float16)
        f5_save[f"C_f{fi}"] = C_fi
        f5_save[f"h_idx_f{fi}"] = h_fi[0]
        f5_save[f"h_w_f{fi}"] = h_fi[1]
        f5_save[f"h_mask_f{fi}"] = h_fi[2]
        log.info("  [p6 5-fold cache] fold %d/5 done (%.1fs)", fi + 1, time.time() - t0)

    np.savez_compressed(p_f5, **f5_save)
    log.info("[p6 cache] ALL DONE in %.1fs!", time.time() - t0)
    return {"s1": p_s1, "s2": p_s2, "fold5": p_f5}


def build_ug1k_wave2_cache(
    *,
    data_dir: Path | None = None,
    seed: int = 7,
    force: bool = False,
    fold5_only: bool = False,
) -> dict[str, Path]:
    """Cache all `ug1k` Stage-1 views, Stage-2 Top-500 features (full 4k OOF + 2k warm!), and 5-fold matrices."""
    t0 = time.time()
    torch.set_num_threads(16)
    dd = resolve_data_dir(data_dir)
    bench_dir = dd / "bench_underground_1k"
    w1_dir = dd / "phase8_wave1"
    w2_dir = dd / "phase8_wave2"
    w2_dir.mkdir(parents=True, exist_ok=True)

    p_s1 = w2_dir / "ug1k_s1_cache.npz"
    p_s2 = w2_dir / "ug1k_s2_cache.npz"
    p_f5 = w2_dir / "ug1k_fold5_cache.npz"
    if (not force) and p_s1.exists() and p_s2.exists() and p_f5.exists():
        log.info("[ug1k cache] Already exists in %s, skipping rebuild.", w2_dir)
        return {"s1": p_s1, "s2": p_s2, "fold5": p_f5}

    corpus = load_ug1k_corpus(bench_dir, r6_seed=seed)
    arts = corpus["track_artist_id"]
    N, n_art, U = corpus["N"], corpus["A"], corpus["U"]
    held_r6_set = corpus["held_r6_set"]
    ext_npz = bench_dir / "external_lb_underground.npz"

    vug = dict(np.load(w1_dir / "cache_ug1k_views.npz", allow_pickle=False))
    neutral_emb = vug["neutral_emb"]
    atyp_c2, atyp_mu = vug["atyp_clap2"], vug["atyp_mulan"]

    with np.load(ext_npz, allow_pickle=False) as d:
        pop_ug = np.zeros(N, dtype=np.float64)
        np.add.at(pop_ug, np.asarray(d["t_idx"], dtype=np.int64), 1.0)
    with np.load(w1_dir / "ug1k_a02_cf_main.npz", allow_pickle=False) as d:
        cf_deql_s = np.asarray(d["cf_deql_s"], dtype=np.float32)
        cf_ind_g = np.asarray(d["cf_ind_g"], dtype=np.float32)
    with np.load(w1_dir / "ug1k_a02_cf_r6.npz", allow_pickle=False) as d:
        cf_r6_deql_s = np.asarray(d["cf_r6_deql_s"], dtype=np.float32)
        cf_r6_ind_g = np.asarray(d["cf_r6_ind_g"], dtype=np.float32)
    with np.load(w1_dir / "ug1k_a02_fold5.npz", allow_pickle=False) as d:
        oof_cf_ind_g = np.asarray(d["oof_cf_ind_g"], dtype=np.float32)
        ufold5 = {k: d[k] for k in d.files}

    r_deql_s = compute_csls_hubness(cf_deql_s, 20)
    r_ind_g = compute_csls_hubness(cf_ind_g, 20)
    r_r6_deql_s = compute_csls_hubness(cf_r6_deql_s, 20)
    r_r6_ind_g = compute_csls_hubness(cf_r6_ind_g, 20)
    r_oof_ind_g = compute_csls_hubness(oof_cf_ind_g, 20)

    log.info("[ug1k cache] Fitting debiased P_eb & G_pop...")
    precs_m = {
        k: fit_debiased_taste_precision(arr, ext_npz, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed)
        for k, arr in [
            ("cf_s", cf_deql_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }
    precs_r6 = {
        k: fit_debiased_taste_precision(arr, ext_npz, exclude_track_ids=held_r6_set, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed + 10)
        for k, arr in [
            ("cf_s", cf_r6_deql_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }
    allow_r6 = np.ones(N, dtype=bool)
    allow_r6[list(held_r6_set)] = False
    gpop_m = {
        k: compute_exposure_background_gram(arr, pop_ug, eta=0.45)
        for k, arr in [
            ("cf_s", cf_deql_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }
    gpop_r6 = {
        k: compute_exposure_background_gram(arr, pop_ug, eta=0.45, allow_mask=allow_r6)
        for k, arr in [
            ("cf_s", cf_r6_deql_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }
    db_om = AnchorBankDBSN.fit(vug["omar_w"], n_anchors=2000, tau=0.10, n_iters=15, seed=seed)

    def _make_ug_specs(cfs, rcfs, cfi, rcfi, pm, bgm, *, w_cfs=0.48, w_cfi=0.22):
        rw, cw = 0.88, 0.12
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=w_cfs * rw, w_csls=0.45 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_s"), bg_gram=bgm.get("cf_s")),
            UnifiedViewSpec("cf_ind", cfi, rcfi, w_ridge=w_cfi * rw, w_csls=0.25 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_ind"), bg_gram=bgm.get("cf_ind")),
            UnifiedViewSpec("mu_s", vug["mu_s"], vug["r_mu_s"], w_ridge=0.11 * rw, w_csls=0.12 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_s"), bg_gram=bgm.get("mu_s")),
            UnifiedViewSpec("mu_m", vug["mu_m"], vug["r_mu_m"], w_ridge=0.03 * rw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_m"), bg_gram=bgm.get("mu_m")),
            UnifiedViewSpec("mert_s", vug["mert_s"], vug["r_mert_s"], w_ridge=0.08 * rw, w_csls=0.08 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mert_s"), bg_gram=bgm.get("mert_s")),
            UnifiedViewSpec("clap2_s", vug["clap2_s"], vug["r_clap2_s"], w_ridge=0.08 * rw, w_csls=0.08 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("clap2_s"), bg_gram=bgm.get("clap2_s")),
            UnifiedViewSpec("omar_w", vug["omar_w"], vug["r_omar_w"], w_csls=0.02 * cw),
        ]

    cfg_t = make_p6g_v3_config(rec_boost=0.45, artist_coherence_beta=0.0)
    cfg_r = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)
    sp_m = _make_ug_specs(cf_deql_s, r_deql_s, cf_ind_g, r_ind_g, precs_m, gpop_m)
    sp_r6 = _make_ug_specs(cf_r6_deql_s, r_r6_deql_s, cf_r6_ind_g, r_r6_ind_g, precs_r6, gpop_r6)
    sp_oof = _make_ug_specs(
        oof_cf_ind_g, r_oof_ind_g, oof_cf_ind_g, r_oof_ind_g,
        {**precs_m, "cf_s": precs_m["cf_oof"], "cf_ind": precs_m["cf_oof"]},
        {**gpop_m, "cf_s": gpop_m["cf_oof"], "cf_ind": gpop_m["cf_oof"]},
        w_cfs=0.35, w_cfi=0.35,
    )
    m_main_t = EigenRhythmUnifiedV3(sp_m, cfg_t)
    m_main_r = EigenRhythmUnifiedV3(sp_m, cfg_r)
    m_r6 = EigenRhythmUnifiedV3(sp_r6, cfg_r)
    m_oof = EigenRhythmUnifiedV3(sp_oof, cfg_r)
    m_pure_t = EigenRhythmUnifiedV3(sp_m[2:6], cfg_t)
    m_pure_r = EigenRhythmUnifiedV3(sp_m[2:6], cfg_r)

    best_beta_ug = 0.45  # Exact Wave-1 tuned value on pre-cutoff internal val!

    # Disjoint external val (400) + train (4,000) users (exact match to Wave 1!)
    ext_tr_u = sample_external_unseen_artist_users(ext_npz, arts, n_users=4400, min_tracks=14, max_tracks=600, min_artists=8, seed=7701)
    ug_val_ext = ext_tr_u[:400]
    ug_tr_ext = ext_tr_u[400:]
    val_items = [u["train_items"] for u in ug_val_ext]

    log.info("[ug1k cache] Computing Stage-1 view matrices (val_ext/temp/cold/r6)...")
    v_tr, v_ar = m_main_r.score_components(val_items, arts, compute_artist_coherence=True)
    v_aud = m_pure_r.score(val_items, arts)
    v_dbsn = zscore_rows(db_om.score_users_topk(vug["omar_w"], val_items))
    s1_val = combine_track_and_artist_coherence(v_tr, v_ar, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)

    t_tr, t_ar = m_main_t.score_components(corpus["t_train_items"], arts, user_recs=corpus["t_train_rec"], compute_artist_coherence=True)
    c_tr, c_ar = m_main_t.score_components(corpus["c_train_items"], arts, user_recs=corpus["c_train_rec"], compute_artist_coherence=True)
    r_tr, r_ar = m_r6.score_components(corpus["r6_train_items"], arts, compute_artist_coherence=True)

    s1_t = combine_track_and_artist_coherence(t_tr, t_ar, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)
    s1_c = combine_track_and_artist_coherence(c_tr, c_ar, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)
    s1_r = combine_track_and_artist_coherence(r_tr, r_ar, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)
    pa_c = m_pure_t.score(corpus["c_train_items"], arts, user_recs=corpus["c_train_rec"])
    pa_t = m_pure_t.score(corpus["t_train_items"], arts, user_recs=corpus["t_train_rec"])
    pa_r = m_pure_r.score(corpus["r6_train_items"], arts)
    db_c = zscore_rows(db_om.score_users_topk(vug["omar_w"], corpus["c_train_items"], user_recs=corpus["c_train_rec"], rec_boost=0.45))
    db_t = zscore_rows(db_om.score_users_topk(vug["omar_w"], corpus["t_train_items"], user_recs=corpus["t_train_rec"], rec_boost=0.45))
    db_r = zscore_rows(db_om.score_users_topk(vug["omar_w"], corpus["r6_train_items"]))

    val_vdict = _score_single_views(sp_m, val_items, arts, cfg_r)
    c_vdict = _score_single_views(sp_m, corpus["c_train_items"], arts, cfg_t, user_recs=corpus["c_train_rec"])
    t_vdict = _score_single_views(sp_m, corpus["t_train_items"], arts, cfg_t, user_recs=corpus["t_train_rec"])
    r_vdict = _score_single_views(sp_r6, corpus["r6_train_items"], arts, cfg_r)

    u_ctx_val = _build_user_ctx(val_items, neutral_emb, atyp_c2, arts)
    u_ctx_c = _build_user_ctx(corpus["c_train_items"], neutral_emb, atyp_c2, arts)
    u_ctx_t = _build_user_ctx(corpus["t_train_items"], neutral_emb, atyp_c2, arts)
    u_ctx_r = _build_user_ctx(corpus["r6_train_items"], neutral_emb, atyp_c2, arts)
    i_ctx_m = _build_item_ctx(atyp_c2, atyp_mu, r_deql_s, cf_deql_s, vug["mu_s"], vug["clap2_s"], arts)
    i_ctx_r6 = _build_item_ctx(atyp_c2, atyp_mu, r_r6_deql_s, cf_r6_deql_s, vug["mu_s"], vug["clap2_s"], arts)

    s1_dict: dict[str, Any] = {
        "v_tr": v_tr.astype(np.float16), "v_ar": v_ar.astype(np.float16),
        "v_aud": v_aud.astype(np.float16), "v_dbsn": v_dbsn.astype(np.float16),
        "s1_val": s1_val.astype(np.float32),
        "t_tr": t_tr.astype(np.float16), "t_ar": t_ar.astype(np.float16),
        "c_tr": c_tr.astype(np.float16), "c_ar": c_ar.astype(np.float16),
        "r_tr": r_tr.astype(np.float16), "r_ar": r_ar.astype(np.float16),
        "s1_t": s1_t.astype(np.float32), "s1_c": s1_c.astype(np.float32), "s1_r": s1_r.astype(np.float32),
        "pa_c": pa_c.astype(np.float16), "pa_t": pa_t.astype(np.float16), "pa_r": pa_r.astype(np.float16),
        "db_c": db_c.astype(np.float16), "db_t": db_t.astype(np.float16), "db_r": db_r.astype(np.float16),
        "u_ctx_val": u_ctx_val, "u_ctx_c": u_ctx_c, "u_ctx_t": u_ctx_t, "u_ctx_r": u_ctx_r,
        "i_ctx_m": i_ctx_m, "i_ctx_r6": i_ctx_r6,
    }
    for vn in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s"):
        s1_dict[f"val_v_{vn}"] = val_vdict[vn].astype(np.float16)
        s1_dict[f"c_v_{vn}"] = c_vdict[vn].astype(np.float16)
        s1_dict[f"t_v_{vn}"] = t_vdict[vn].astype(np.float16)
        s1_dict[f"r_v_{vn}"] = r_vdict[vn].astype(np.float16)
    np.savez_compressed(p_s1, **s1_dict)
    log.info("[ug1k cache] Saved %s (%.1fs)", p_s1.name, time.time() - t0)

    # 2. Stage-2 features: ALL 4,000 train users on OOF + second 2,000 on warm Main!
    K_TOP = 500
    views_ug_s2_main = {
        "cf_s": cf_deql_s, "r_cf_s": r_deql_s, "cf_m": cf_ind_g,
        "mu_s": vug["mu_s"], "r_mu_s": vug["r_mu_s"],
        "mert_s": vug["mert_s"], "r_mert_s": vug["r_mert_s"],
        "clap2_s": vug["clap2_s"], "r_clap2_s": vug["r_clap2_s"],
        "omar_w": vug["omar_w"], "r_omar_w": vug["r_omar_w"],
        "stems_w": vug["omar_m"], "r_stems_w": vug["r_omar_m"],
    }
    views_ug_s2_oof = {**views_ug_s2_main, "cf_s": oof_cf_ind_g, "r_cf_s": r_oof_ind_g, "cf_m": oof_cf_ind_g}
    views_ug_s2_r6 = {**views_ug_s2_main, "cf_s": cf_r6_deql_s, "r_cf_s": r_r6_deql_s, "cf_m": cf_r6_ind_g}

    ips_ug = (1.0 / np.sqrt(np.maximum(pop_ug, 1.0))).astype(np.float32)
    ips_ug = np.clip(ips_ug / float(np.median(ips_ug[pop_ug > 0])), 0.4, 3.0)

    def _build_ug_s2(users_l, s1_m, v_d, pm_d, bgm_d, *, include_labels=True, use_base_sc=None, pools_override=None, u_recs=None, rb=0.0):
        U_l = len(users_l)
        X_o = np.zeros((U_l, K_TOP, 43), dtype=np.float32)
        A_o = np.full((U_l, K_TOP), -1, dtype=np.int32)
        PA_o = np.zeros((U_l, K_TOP), dtype=np.float32)
        C_o = np.zeros((U_l, K_TOP), dtype=np.int32)
        Y_o = np.zeros((U_l, K_TOP), dtype=np.float32) if include_labels else None
        IPS_o = np.ones((U_l, K_TOP), dtype=np.float32) if include_labels else None
        for i0 in range(0, U_l, 500):
            i1 = min(U_l, i0 + 500)
            sub_u = users_l[i0:i1]
            sub_items = [u["train_items"] for u in sub_u] if isinstance(sub_u[0], dict) else sub_u
            sub_recs = u_recs[i0:i1] if u_recs is not None else None
            if use_base_sc is not None:
                bsc = use_base_sc[i0:i1]
            else:
                tr_c, ar_c = s1_m.score_components(sub_items, arts, user_recs=sub_recs, compute_artist_coherence=True)
                bsc = combine_track_and_artist_coherence(tr_c, ar_c, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)
            sub_c: list[np.ndarray] = []
            for j in range(i1 - i0):
                if pools_override is not None:
                    pool = pools_override[i0 + j]
                else:
                    sm = np.zeros(n_art, dtype=bool)
                    for a in sub_u[j]["seen_artists"]:
                        sm[a] = True
                    pool = np.flatnonzero(~sm[arts])
                tk = fast_rank_subset(bsc[j], pool, top_k=min(K_TOP, len(pool)))
                sub_c.append(tk)
                C_o[i0 + j, : len(tk)] = tk
                if include_labels and Y_o is not None and IPS_o is not None:
                    tp = sub_u[j]["test_plays"]
                    for ki, tid in enumerate(tk):
                        pl = tp.get(int(tid), 0.0)
                        if pl > 0.0:
                            Y_o[i0 + j, ki] = 3.0 if pl >= 3.0 else 1.0
                        IPS_o[i0 + j, ki] = ips_ug[int(tid)]
            cfg_u = cfg_t if rb > 0.0 else cfg_r
            sig_c = compute_ridge_posterior_std(v_d["cf_s"], sub_items, sub_c, arts, prec_mat=pm_d.get("cf_s"), bg_gram=bgm_d.get("cf_s"), v3_cfg=cfg_u, user_recs=sub_recs, rec_boost=rb)
            db_sc_c = zscore_rows(db_om.score_users_topk(vug["omar_w"], sub_items, user_recs=sub_recs, rec_boost=rb))
            Xc, Ac, PAc, _ = build_wave1_stage2_features(
                sub_items, sub_c, bsc, v_d, arts,
                atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
                dbsn_acoustic_scores=db_sc_c, post_sigma=sig_c,
                user_recs=sub_recs, rec_boost=rb,
                precs=pm_d, bg_grams=bgm_d, v3_cfg=cfg_u,
            )
            X_o[i0:i1] = Xc
            A_o[i0:i1] = Ac.astype(np.int32)
            PA_o[i0:i1] = PAc
        return X_o, A_o, PA_o, C_o, Y_o, IPS_o

    log.info("[ug1k cache] Building Stage-2 features (4k OOF + 2k main + val + temp/cold/r6)...")
    n_h = len(ug_tr_ext) // 2
    pm_ug_m = {**precs_m, "cf_m": precs_m["cf_ind"]}
    bgm_ug_m = {**gpop_m, "cf_m": gpop_m["cf_ind"]}
    pm_ug_oof = {**precs_m, "cf_s": precs_m["cf_oof"], "cf_m": precs_m["cf_oof"]}
    bgm_ug_oof = {**gpop_m, "cf_s": gpop_m["cf_oof"], "cf_m": gpop_m["cf_oof"]}

    # Build ALL 4,000 train users on OOF AND second 2,000 on warm Main for fair 100%-OOF vs 50/50 comparison!
    X_u_oof, A_u_oof, PA_u_oof, C_u_oof, Y_u_oof, IPS_u_oof = _build_ug_s2(ug_tr_ext, m_oof, views_ug_s2_oof, pm_ug_oof, bgm_ug_oof)
    X_u_main, A_u_main, PA_u_main, C_u_main, Y_u_main, IPS_u_main = _build_ug_s2(ug_tr_ext[n_h:], m_main_r, views_ug_s2_main, pm_ug_m, bgm_ug_m)
    X_u_val, A_u_val, PA_u_val, C_u_val, Y_u_val, _ = _build_ug_s2(ug_val_ext, m_main_r, views_ug_s2_main, pm_ug_m, bgm_ug_m, use_base_sc=s1_val)
    X_u_val_oof, A_u_val_oof, PA_u_val_oof, C_u_val_oof, Y_u_val_oof, _ = _build_ug_s2(ug_val_ext, m_oof, views_ug_s2_oof, pm_ug_oof, bgm_ug_oof)

    t_pools, c_pools, r_pools = [], [], []
    for ui in range(U):
        uh = np.ones(N, dtype=bool)
        if corpus["t_splits"][ui].train_tracks:
            uh[list(corpus["t_splits"][ui].train_tracks)] = False
        t_pools.append(np.flatnonzero(uh))
        sm = np.zeros(n_art, dtype=bool)
        for a in corpus["c_splits"][ui].seen_artists:
            sm[a] = True
        c_pools.append(np.flatnonzero(~sm[arts]))
        r6s = corpus["r6_seen_artists"][ui]
        if r6s:
            smr = np.zeros(n_art, dtype=bool)
            for a in r6s:
                smr[a] = True
            r_pools.append(corpus["held_r6_arr"][~smr[arts[corpus["held_r6_arr"]]]])
        else:
            r_pools.append(corpus["held_r6_arr"])

    X_ug_t, A_ug_t, PA_ug_t, C_ug_t, _, _ = _build_ug_s2(corpus["t_train_items"], m_main_t, views_ug_s2_main, pm_ug_m, bgm_ug_m, include_labels=False, use_base_sc=s1_t, pools_override=t_pools, u_recs=corpus["t_train_rec"], rb=0.45)
    X_ug_c, A_ug_c, PA_ug_c, C_ug_c, _, _ = _build_ug_s2(corpus["c_train_items"], m_main_t, views_ug_s2_main, pm_ug_m, bgm_ug_m, include_labels=False, use_base_sc=s1_c, pools_override=c_pools, u_recs=corpus["c_train_rec"], rb=0.45)
    pm_ug_r6 = {**precs_r6, "cf_m": precs_r6["cf_ind"]}
    bgm_ug_r6 = {**gpop_r6, "cf_m": gpop_r6["cf_ind"]}
    X_ug_r, A_ug_r, PA_ug_r, C_ug_r, _, _ = _build_ug_s2(corpus["r6_train_items"], m_r6, views_ug_s2_r6, pm_ug_r6, bgm_ug_r6, include_labels=False, use_base_sc=s1_r, pools_override=r_pools, u_recs=None, rb=0.0)

    h_tr_oof = _pack_top_history([u["train_items"] for u in ug_tr_ext])
    h_tr_main = _pack_top_history([u["train_items"] for u in ug_tr_ext[n_h:]])
    h_val = _pack_top_history(val_items)
    h_t = _pack_top_history(corpus["t_train_items"], user_recs=corpus["t_train_rec"], rec_boost=0.45)
    h_c = _pack_top_history(corpus["c_train_items"], user_recs=corpus["c_train_rec"], rec_boost=0.45)
    h_r = _pack_top_history(corpus["r6_train_items"])

    np.savez_compressed(
        p_s2,
        X_u_oof=X_u_oof.astype(np.float16), A_u_oof=A_u_oof, PA_u_oof=PA_u_oof.astype(np.float16),
        C_u_oof=C_u_oof, Y_u_oof=Y_u_oof.astype(np.float16), IPS_u_oof=IPS_u_oof.astype(np.float16),
        X_u_main=X_u_main.astype(np.float16), A_u_main=A_u_main, PA_u_main=PA_u_main.astype(np.float16),
        C_u_main=C_u_main, Y_u_main=Y_u_main.astype(np.float16), IPS_u_main=IPS_u_main.astype(np.float16),
        X_u_val=X_u_val, A_u_val=A_u_val, PA_u_val=PA_u_val, C_u_val=C_u_val, Y_u_val=Y_u_val,
        X_u_val_oof=X_u_val_oof.astype(np.float16), A_u_val_oof=A_u_val_oof, PA_u_val_oof=PA_u_val_oof.astype(np.float16),
        C_u_val_oof=C_u_val_oof, Y_u_val_oof=Y_u_val_oof.astype(np.float16),
        X_ug_t=X_ug_t, A_ug_t=A_ug_t, PA_ug_t=PA_ug_t, C_ug_t=C_ug_t,
        X_ug_c=X_ug_c, A_ug_c=A_ug_c, PA_ug_c=PA_ug_c, C_ug_c=C_ug_c,
        X_ug_r=X_ug_r, A_ug_r=A_ug_r, PA_ug_r=PA_ug_r, C_ug_r=C_ug_r,
        h_tr_oof_idx=h_tr_oof[0], h_tr_oof_w=h_tr_oof[1], h_tr_oof_mask=h_tr_oof[2],
        h_tr_main_idx=h_tr_main[0], h_tr_main_w=h_tr_main[1], h_tr_main_mask=h_tr_main[2],
        h_val_idx=h_val[0], h_val_w=h_val[1], h_val_mask=h_val[2],
        h_t_idx=h_t[0], h_t_w=h_t[1], h_t_mask=h_t[2],
        h_c_idx=h_c[0], h_c_w=h_c[1], h_c_mask=h_c[2],
        h_r_idx=h_r[0], h_r_w=h_r[1], h_r_mask=h_r[2],
    )
    log.info("[ug1k cache] Saved %s (%.1fs)", p_s2.name, time.time() - t0)

    # 3. Strict 5-fold 0-play-artist Stage-1 & Stage-2 cache (n=5,000 user-folds)
    log.info("[ug1k cache] Caching strict 5-fold 0-play-artist matrices...")
    f5_save: dict[str, Any] = {}
    for fi in range(5):
        f_arts = ufold5[f"f_arts_{fi}"]
        excl_a = {int(x) for x in f_arts}
        cf_fi = np.asarray(ufold5[f"cf_ind_f{fi}"], dtype=np.float32)
        r_fi = compute_csls_hubness(cf_fi, 20)
        pm_fi = {
            k: fit_debiased_taste_precision(arr, ext_npz, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
            )
        }
        allow_fi = ~np.isin(arts, f_arts)
        bgm_fi = {
            k: compute_exposure_background_gram(arr, pop_ug, eta=0.45, allow_mask=allow_fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
            )
        }
        m_fi = EigenRhythmUnifiedV3(_make_ug_specs(cf_fi, r_fi, cf_fi, r_fi, pm_fi, bgm_fi, w_cfs=0.35, w_cfi=0.35), cfg_t)

        f_items, f_recs, f_seen = [], [], []
        for u in corpus["users"]:
            tr_ev = [(ts, idx) for ts, idx in u.listens if int(arts[idx]) not in excl_a]
            te_tr = {idx for _, idx in u.listens if int(arts[idx]) in excl_a}
            if len(tr_ev) < 10 or not te_tr:
                continue
            ti, tw, tr = _pack_events(tr_ev)
            f_items.append((ti.astype(np.int64), tw.astype(np.float32)))
            f_recs.append(tr.astype(np.float32))
            f_seen.append({int(arts[idx]) for _, idx in tr_ev})

        tr_fi, ar_fi = m_fi.score_components(f_items, arts, user_recs=f_recs, compute_artist_coherence=True)
        sc_fi_s1 = combine_track_and_artist_coherence(tr_fi, ar_fi, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)

        f_pools = []
        for j in range(len(f_items)):
            sm = np.zeros(n_art, dtype=bool)
            for a in f_seen[j]:
                sm[a] = True
            f_pools.append(np.flatnonzero(~sm[arts]))

        v_fi = {**views_ug_s2_main, "cf_s": cf_fi, "r_cf_s": r_fi, "cf_m": cf_fi}
        X_fi, A_fi, PA_fi, C_fi, _, _ = _build_ug_s2(
            f_items, m_fi, v_fi, {**pm_fi, "cf_m": pm_fi["cf_ind"]}, {**bgm_fi, "cf_m": bgm_fi["cf_ind"]},
            include_labels=False, use_base_sc=sc_fi_s1, pools_override=f_pools, u_recs=f_recs, rb=0.45,
        )
        h_fi = _pack_top_history(f_items, user_recs=f_recs, rec_boost=0.45)
        f5_save[f"sc_s1_f{fi}"] = sc_fi_s1.astype(np.float16)
        f5_save[f"X_f{fi}"] = X_fi.astype(np.float16)
        f5_save[f"A_f{fi}"] = A_fi.astype(np.int32)
        f5_save[f"PA_f{fi}"] = PA_fi.astype(np.float16)
        f5_save[f"C_f{fi}"] = C_fi
        f5_save[f"h_idx_f{fi}"] = h_fi[0]
        f5_save[f"h_w_f{fi}"] = h_fi[1]
        f5_save[f"h_mask_f{fi}"] = h_fi[2]
        log.info("  [ug1k 5-fold cache] fold %d/5 done (%.1fs)", fi + 1, time.time() - t0)

    np.savez_compressed(p_f5, **f5_save)
    log.info("[ug1k cache] ALL DONE in %.1fs!", time.time() - t0)
    return {"s1": p_s1, "s2": p_s2, "fold5": p_f5}


def rebuild_clean_fold5_caches(*, data_dir: Path | None = None, seed: int = 7) -> None:
    """Rebuild ONLY `p6_fold5_cache.npz` & `ug1k_fold5_cache.npz` with strict W1-BUG-4 & W1-BUG-2 fixes."""
    t0 = time.time()
    torch.set_num_threads(16)
    dd = resolve_data_dir(data_dir)
    w1_dir = dd / "phase8_wave1"
    w2_dir = dd / "phase8_wave2"
    K_TOP = 500

    # --- 1. bench_p6 clean 5-fold ---
    bench_dir = dd / "bench_p6"
    pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    arts = pack.track_artist_id
    n_art = int(arts.max()) + 1
    eval_users, _, _ = sample_stratified_1k_users(bench_dir / "external_lb_100k.npz", pack.held_r6_indices, seed=2026)
    ext_tr = bench_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(ext_tr, allow_pickle=False) as d:
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
    vp6 = dict(np.load(w1_dir / "cache_p6_views.npz", allow_pickle=False))
    atyp_c2, atyp_mu = vp6["atyp_clap2"], vp6["atyp_mulan"]
    with np.load(w1_dir / "p6_a02_fold5.npz", allow_pickle=False) as d:
        fold5_data = {k: d[k] for k in d.files}
    db_st = AnchorBankDBSN.fit(vp6["stems_w"], n_anchors=2000, tau=0.08, n_iters=15, seed=seed)
    db_om = AnchorBankDBSN.fit(vp6["omar_w"], n_anchors=2000, tau=0.08, n_iters=15, seed=seed)
    cfg_s1 = make_p6g_v3_config(artist_coherence_beta=0.0, artist_coherence_tau=0.0)
    rw, cw = 0.88, 0.12
    f5_p6: dict[str, Any] = {}
    for fi in range(5):
        f_arts = fold5_data[f"f_arts_{fi}"]
        excl_a = {int(x) for x in f_arts}
        cf_fi = np.asarray(fold5_data[f"cf_ind_f{fi}"], dtype=np.float32)
        r_fi = compute_csls_hubness(cf_fi, 20)
        pm_fi = {
            k: fit_debiased_taste_precision(arr, ext_tr, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            for k, arr in (("cf_s", cf_fi), ("cf_ind", cf_fi), ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]))
        }
        allow_fi = ~np.isin(arts, f_arts)
        bgm_fi = {
            k: compute_exposure_background_gram(arr, pop_p6, eta=0.50, allow_mask=allow_fi)
            for k, arr in (("cf_s", cf_fi), ("cf_ind", cf_fi), ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]))
        }
        specs_fi = [
            UnifiedViewSpec("cf_s", cf_fi, r_fi, w_ridge=0.34 * rw, w_csls=0.50 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["cf_s"], bg_gram=bgm_fi["cf_s"]),
            UnifiedViewSpec("cf_ind", cf_fi, r_fi, w_ridge=0.34 * rw, w_csls=0.25 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["cf_ind"], bg_gram=bgm_fi["cf_ind"]),
            UnifiedViewSpec("mu_s", vp6["mu_s"], vp6["r_mu_s"], w_ridge=0.12 * rw, w_csls=0.10 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["mu_s"], bg_gram=bgm_fi["mu_s"]),
            UnifiedViewSpec("mu_m", vp6["mu_m"], vp6["r_mu_m"], w_ridge=0.04 * rw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["mu_m"], bg_gram=bgm_fi["mu_m"]),
            UnifiedViewSpec("mert_s", vp6["mert_s"], vp6["r_mert_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["mert_s"], bg_gram=bgm_fi["mert_s"]),
            UnifiedViewSpec("clap2_s", vp6["clap2_s"], vp6["r_clap2_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["clap2_s"], bg_gram=bgm_fi["clap2_s"]),
            UnifiedViewSpec("omar_w", vp6["omar_w"], vp6["r_omar_w"], w_csls=0.025 * cw),
            UnifiedViewSpec("stems_w", vp6["stems_w"], vp6["r_stems_w"], w_csls=0.025 * cw),
        ]
        m_fi = EigenRhythmUnifiedV3(specs_fi, cfg_s1)
        fi_items, fi_seen = [], []
        for u in eval_users:
            tr_i0, tr_w0 = u["c_train_items"]
            te_i0 = np.fromiter(u["c_test_tracks"], dtype=np.int64, count=len(u["c_test_tracks"]))
            te_w0 = np.array([math.log1p(u["c_test_plays"].get(int(t), 1.0)) for t in te_i0], dtype=np.float32)
            all_i, all_w = np.concatenate([tr_i0, te_i0]), np.concatenate([tr_w0, te_w0])
            in_f = np.isin(arts[all_i], f_arts)
            if in_f.sum() < 1 or (~in_f).sum() < 10:
                continue
            f_tr_i = all_i[~in_f]
            fi_items.append((f_tr_i, all_w[~in_f]))
            fi_seen.append({int(a) for a in arts[f_tr_i]})
        tr_fi, ar_fi = m_fi.score_components(fi_items, arts, compute_artist_coherence=True)
        sc_fi_s1 = combine_track_and_artist_coherence(tr_fi, ar_fi, arts, beta=0.45, tau=0.0, variance_preserve=True)
        fi_cands = []
        C_fi = np.zeros((len(fi_items), K_TOP), dtype=np.int32)
        for j in range(len(fi_items)):
            sm = np.zeros(n_art, dtype=bool)
            for a in fi_seen[j]:
                sm[a] = True
            pool = np.flatnonzero(~sm[arts])
            tk = fast_rank_subset(sc_fi_s1[j], pool, top_k=K_TOP)
            fi_cands.append(tk)
            C_fi[j, : len(tk)] = tk
        v_fi = {
            "cf_s": cf_fi, "r_cf_s": r_fi, "cf_m": cf_fi,
            "mu_s": vp6["mu_s"], "r_mu_s": vp6["r_mu_s"], "mert_s": vp6["mert_s"], "r_mert_s": vp6["r_mert_s"],
            "clap2_s": vp6["clap2_s"], "r_clap2_s": vp6["r_clap2_s"], "omar_w": vp6["omar_w"], "r_omar_w": vp6["r_omar_w"],
            "stems_w": vp6["stems_w"], "r_stems_w": vp6["r_stems_w"],
        }
        sig_fi = compute_ridge_posterior_std(cf_fi, fi_items, fi_cands, arts, prec_mat=pm_fi["cf_s"], bg_gram=bgm_fi["cf_s"], v3_cfg=cfg_s1)
        db_fi = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], fi_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], fi_items))
        X_fi, A_fi, PA_fi, _ = build_wave1_stage2_features(
            fi_items, fi_cands, sc_fi_s1, v_fi, arts, atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
            dbsn_acoustic_scores=db_fi, post_sigma=sig_fi,
            precs={**pm_fi, "cf_m": pm_fi["cf_ind"]}, bg_grams={**bgm_fi, "cf_m": bgm_fi["cf_ind"]}, v3_cfg=cfg_s1,
        )
        h_fi = _pack_top_history(fi_items)
        f5_p6[f"sc_s1_f{fi}"] = sc_fi_s1.astype(np.float16)
        f5_p6[f"X_f{fi}"] = X_fi.astype(np.float16)
        f5_p6[f"A_f{fi}"] = A_fi.astype(np.int32)
        f5_p6[f"PA_f{fi}"] = PA_fi.astype(np.float16)
        f5_p6[f"C_f{fi}"] = C_fi
        f5_p6[f"h_idx_f{fi}"] = h_fi[0]
        f5_p6[f"h_w_f{fi}"] = h_fi[1]
        f5_p6[f"h_mask_f{fi}"] = h_fi[2]
        log.info("  [clean p6 5-fold] fold %d/5 done (%.1fs)", fi + 1, time.time() - t0)
    np.savez_compressed(w2_dir / "p6_fold5_cache.npz", **f5_p6)

    # --- 2. ug1k clean 5-fold ---
    ub_dir = dd / "bench_underground_1k"
    corpus = load_ug1k_corpus(ub_dir, r6_seed=seed)
    u_arts = corpus["track_artist_id"]
    u_N, u_n_art = corpus["N"], corpus["A"]
    ext_ug = ub_dir / "external_lb_underground.npz"
    with np.load(ext_ug, allow_pickle=False) as d:
        pop_ug = np.zeros(u_N, dtype=np.float64)
        np.add.at(pop_ug, np.asarray(d["t_idx"], dtype=np.int64), 1.0)
    vug = dict(np.load(w1_dir / "cache_ug1k_views.npz", allow_pickle=False))
    with np.load(w1_dir / "ug1k_a02_fold5.npz", allow_pickle=False) as d:
        ufold5 = {k: d[k] for k in d.files}
    db_uom = AnchorBankDBSN.fit(vug["omar_w"], n_anchors=2000, tau=0.10, n_iters=15, seed=seed)
    cfg_ut = make_p6g_v3_config(rec_boost=0.45, artist_coherence_beta=0.0)
    f5_ug: dict[str, Any] = {}
    for fi in range(5):
        f_arts = ufold5[f"f_arts_{fi}"]
        excl_a = {int(x) for x in f_arts}
        cf_fi = np.asarray(ufold5[f"cf_ind_f{fi}"], dtype=np.float32)
        r_fi = compute_csls_hubness(cf_fi, 20)
        pm_fi = {
            k: fit_debiased_taste_precision(arr, ext_ug, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            for k, arr in (("cf_s", cf_fi), ("cf_ind", cf_fi), ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]))
        }
        allow_fi = ~np.isin(u_arts, f_arts)
        bgm_fi = {
            k: compute_exposure_background_gram(arr, pop_ug, eta=0.45, allow_mask=allow_fi)
            for k, arr in (("cf_s", cf_fi), ("cf_ind", cf_fi), ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]))
        }
        specs_fi = [
            UnifiedViewSpec("cf_s", cf_fi, r_fi, w_ridge=0.35 * rw, w_csls=0.45 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["cf_s"], bg_gram=bgm_fi["cf_s"]),
            UnifiedViewSpec("cf_ind", cf_fi, r_fi, w_ridge=0.35 * rw, w_csls=0.25 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["cf_ind"], bg_gram=bgm_fi["cf_ind"]),
            UnifiedViewSpec("mu_s", vug["mu_s"], vug["r_mu_s"], w_ridge=0.11 * rw, w_csls=0.12 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["mu_s"], bg_gram=bgm_fi["mu_s"]),
            UnifiedViewSpec("mu_m", vug["mu_m"], vug["r_mu_m"], w_ridge=0.03 * rw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["mu_m"], bg_gram=bgm_fi["mu_m"]),
            UnifiedViewSpec("mert_s", vug["mert_s"], vug["r_mert_s"], w_ridge=0.08 * rw, w_csls=0.08 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["mert_s"], bg_gram=bgm_fi["mert_s"]),
            UnifiedViewSpec("clap2_s", vug["clap2_s"], vug["r_clap2_s"], w_ridge=0.08 * rw, w_csls=0.08 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_fi["clap2_s"], bg_gram=bgm_fi["clap2_s"]),
            UnifiedViewSpec("omar_w", vug["omar_w"], vug["r_omar_w"], w_csls=0.02 * cw),
        ]
        m_fi = EigenRhythmUnifiedV3(specs_fi, cfg_ut)
        f_items, f_recs, f_seen = [], [], []
        for u in corpus["users"]:
            tr_ev = [(ts, idx) for ts, idx in u.listens if int(u_arts[idx]) not in excl_a]
            te_tr = {idx for _, idx in u.listens if int(u_arts[idx]) in excl_a}
            if len(tr_ev) < 10 or not te_tr:
                continue
            ti, tw, tr = _pack_events(tr_ev)
            f_items.append((ti.astype(np.int64), tw.astype(np.float32)))
            f_recs.append(tr.astype(np.float32))
            f_seen.append({int(u_arts[idx]) for _, idx in tr_ev})
        tr_fi, ar_fi = m_fi.score_components(f_items, u_arts, user_recs=f_recs, compute_artist_coherence=True)
        sc_fi_s1 = combine_track_and_artist_coherence(tr_fi, ar_fi, u_arts, beta=0.45, tau=0.0, variance_preserve=True)
        fi_cands = []
        C_fi = np.zeros((len(f_items), K_TOP), dtype=np.int32)
        for j in range(len(f_items)):
            sm = np.zeros(u_n_art, dtype=bool)
            for a in f_seen[j]:
                sm[a] = True
            pool = np.flatnonzero(~sm[u_arts])
            tk = fast_rank_subset(sc_fi_s1[j], pool, top_k=min(K_TOP, len(pool)))
            fi_cands.append(tk)
            C_fi[j, : len(tk)] = tk
        v_fi = {
            "cf_s": cf_fi, "r_cf_s": r_fi, "cf_m": cf_fi,
            "mu_s": vug["mu_s"], "r_mu_s": vug["r_mu_s"], "mert_s": vug["mert_s"], "r_mert_s": vug["r_mert_s"],
            "clap2_s": vug["clap2_s"], "r_clap2_s": vug["r_clap2_s"], "omar_w": vug["omar_w"], "r_omar_w": vug["r_omar_w"],
            "stems_w": vug["omar_m"], "r_stems_w": vug["r_omar_m"],
        }
        sig_fi = compute_ridge_posterior_std(cf_fi, f_items, fi_cands, u_arts, prec_mat=pm_fi["cf_s"], bg_gram=bgm_fi["cf_s"], v3_cfg=cfg_ut, user_recs=f_recs, rec_boost=0.45)
        db_fi = zscore_rows(db_uom.score_users_topk(vug["omar_w"], f_items, user_recs=f_recs, rec_boost=0.45))
        X_fi, A_fi, PA_fi, _ = build_wave1_stage2_features(
            f_items, fi_cands, sc_fi_s1, v_fi, u_arts, atyp_clap2=vug["atyp_clap2"], atyp_mulan=vug["atyp_mulan"],
            dbsn_acoustic_scores=db_fi, post_sigma=sig_fi, user_recs=f_recs, rec_boost=0.45,
            precs={**pm_fi, "cf_m": pm_fi["cf_ind"]}, bg_grams={**bgm_fi, "cf_m": bgm_fi["cf_ind"]}, v3_cfg=cfg_ut,
        )
        h_fi = _pack_top_history(f_items, user_recs=f_recs, rec_boost=0.45)
        f5_ug[f"sc_s1_f{fi}"] = sc_fi_s1.astype(np.float16)
        f5_ug[f"X_f{fi}"] = X_fi.astype(np.float16)
        f5_ug[f"A_f{fi}"] = A_fi.astype(np.int32)
        f5_ug[f"PA_f{fi}"] = PA_fi.astype(np.float16)
        f5_ug[f"C_f{fi}"] = C_fi
        f5_ug[f"h_idx_f{fi}"] = h_fi[0]
        f5_ug[f"h_w_f{fi}"] = h_fi[1]
        f5_ug[f"h_mask_f{fi}"] = h_fi[2]
        log.info("  [clean ug1k 5-fold] fold %d/5 done (%.1fs)", fi + 1, time.time() - t0)
    np.savez_compressed(w2_dir / "ug1k_fold5_cache.npz", **f5_ug)
    log.info("[clean 5-fold rebuild] ALL DONE in %.1fs!", time.time() - t0)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Build Phase 8 Wave 2A Stage-1/Stage-2 caches")
    ap.add_argument("--which", choices=("all", "p6", "ug1k", "fold5"), default="all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-fold5", action="store_true")
    args = ap.parse_args()
    if args.which == "fold5":
        rebuild_clean_fold5_caches()
    else:
        if args.which in ("all", "p6"):
            build_p6_wave2_cache(force=args.force, skip_fold5=args.skip_fold5)
        if args.which in ("all", "ug1k"):
            build_ug1k_wave2_cache(force=args.force)
