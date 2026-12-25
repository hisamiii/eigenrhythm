#!/usr/bin/env python3
"""$0 CU CPU-Only Verification Probe for Kept V5 Frontier R2 Winners (Exp 14a, 11b+11c, 10b).

Reproduces solo AND stacked deltas on top of `#863`'s `unsquashed_v2` baseline across:
  1. `bench_p6` (`n=1,000`, `light_25_40 .. heavy_201p`, `acoustic-disconnect worst-100`)
  2. `ug1k` (`n=1,000`, `cold_ndcg@20`, `uug_ndcg@20`, `indie_ndcg@20`, `ROC-AUC`, `uug_roc_auc`)

Kept Verified Winners:
  - Exp 14a (`tapered_whitening_atyp.py`): Asymmetric Spectral-Tapered ZCA + Length-Adaptive `DualTaper`
  - Exp 11b + 11c (`light_user_bayes.py`): Exact Block-Schur Semi-Parametric `AKRR-Lin` + LAU/HAU LifecycleCal
  - Exp 10b (`mgu_union_pool.py`): Strictly Depth-Free `MGU-500` Multi-Geometry Union Recall

Pruned/Killed in Offline CPU Falsification (see `data/v5_exp9_15_probe/results_v5_exp9_15.json`):
  - Exp 14b (`AtypicalityOODGate`): -15.4 bps cap2 & Gate 2 FAIL (1.0538 > 1.05) on p6; +6.4/+8.8 bps on ug1k.
  - Exp 11a (`Empirical-GP`): +2.2 bps solo (-2.8 bps light) on p6; +0.0 bps (`mix=0.0`) on ug1k.
  - Exp 10a (`DBSN`): -15.0 bps solo / -40.2 bps stacked on p6; -7.2 bps stacked on ug1k.
  - Exp 13a (`CCBQP-FW`): -0.9 bps solo / -2.3..-4.1 bps stacked on p6.
  - Exp 13b (`DIRECTOR@MGU-500`): depth-free collapsed -76.7/-85.6 bps on p6 and -44.5/-69.1 bps on ug1k.

Hard Invariants:
  - 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""`), `?mode=ro`,
    ZERO `final_test` access, artist-disjoint `allow_mask`, disjoint val tuning, Gate 2 depth flatness <= 1.05,
    and Gaussian-noise negative-control sanity check (`AUC ~ 0.50`, `NDCG < 0.015`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import numpy as np
from scipy.stats import spearmanr
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("/home/q/Development/Projects/music-discovery")
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_731_v3_hstu import build_eval_allow_mask  # noqa: E402
from eigenrhythm.bench.bench_1k_p6 import (  # noqa: E402
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_harness import HardGateViolation, assert_depth_variance_flat  # noqa: E402
from eigenrhythm.bench.eval_suite import fast_roc_auc  # noqa: E402
from eigenrhythm.bench.fast_eval import (  # noqa: E402
    canonicalize_entity_artist_ids,
    fast_rank_subset_artist_capped,
    load_fast_pack,
)
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus  # noqa: E402
from eigenrhythm.bench.v2_inductive_eval import sample_ug1k_ext_users  # noqa: E402
from eigenrhythm.bench.v2_suite import compute_disjoint_bits_per_play  # noqa: E402
from eigenrhythm.encoder_v3.config import EncoderV3Config  # noqa: E402
from eigenrhythm.encoder_v3.model import AspectTapAdapterBank  # noqa: E402
from eigenrhythm.encoder_v3.zca import apply_aspect_p01_zca, fit_aspect_p01_zca  # noqa: E402
from eigenrhythm.v5.light_user_bayes import (  # noqa: E402
    AKRRLinConfig,
    apply_lifecycle_calibration,
    fit_lifecycle_calibrator,
    solve_akrr_lin_multiaspect,
)
from eigenrhythm.v5.mgu_union_pool import (  # noqa: E402
    compute_local_maxsim_scores,
    select_mgu_union_candidates,
)
from eigenrhythm.v5.tapered_whitening_atyp import (  # noqa: E402
    TaperedWhiteningConfig,
    apply_length_adaptive_dual_taper,
    apply_tapered_aspect_zca,
    fit_length_adaptive_dual_taper_val,
    fit_tapered_aspect_zca,
)

BUCKET_ORDER: tuple[str, ...] = ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p")


def _rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _resolve_path(rel: str, root: Path) -> Path:
    for base in (root, MAIN_REPO):
        p = base / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing required artifact {rel} under {root} or {MAIN_REPO}")


def _build_unsquashed_v2_raw_aspects(npz_path: Path, allow_mask: np.ndarray, *, seed: int = 7) -> np.ndarray:
    """Reproduce exact `#863` step-0 `unsquashed_v2` 8-aspect raw bank `(N, 8, 256)` strictly on `allow_mask`."""
    torch.manual_seed(int(seed))
    with np.load(npz_path, allow_pickle=False) as z:
        heads = {
            k: np.asarray(z[k], dtype=np.float32).mean(axis=1)
            for k in ("mulan_emb", "clap2_l_emb", "clap2_emb", "mert_emb", "acoustic_mrl_emb", "cf_emb")
        }
    N = heads["mulan_emb"].shape[0]
    cfg = EncoderV3Config.tiny(
        d_aspect=256,
        mulan_dim=heads["mulan_emb"].shape[-1],
        clap2_l_dim=heads["clap2_l_emb"].shape[-1],
        clap2_dim=heads["clap2_emb"].shape[-1],
        mert_dim=heads["mert_emb"].shape[-1],
        acoustic_mrl_dim=heads["acoustic_mrl_emb"].shape[-1],
        cf_dim=heads["cf_emb"].shape[-1],
        aspect_seed_layout="unsquashed_v2",
    )
    bank = AspectTapAdapterBank(cfg, n_total_layers=cfg.n_layers).eval()
    bank.fit_seed_projections_svd(heads, fit_mask=allow_mask, whiten_eps=None)

    seed_inputs = {
        "v_timbre_inst": heads["clap2_l_emb"],
        "v_rhythm_groove": heads["clap2_emb"],
        "v_vocal_lyric": heads["mulan_emb"],
        "v_harmony_melody": heads["mert_emb"],
        "v_production_era": heads["clap2_l_emb"],
        "v_section_arc": heads["acoustic_mrl_emb"],
        "v_semantic_mood": heads["mulan_emb"],
        "v_taste_direct": heads["cf_emb"],
    }
    aspects = np.empty((N, 8, 256), dtype=np.float32)
    with torch.no_grad():
        for idx, name in enumerate(seed_inputs.keys()):
            ad = bank.adapters[name]
            x_t = torch.from_numpy(seed_inputs[name])
            v = x_t[:, :256] if ad.identity_seed else ad.seed_proj(x_t - ad.seed_mu.unsqueeze(0))
            v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            aspects[:, idx, :] = v.numpy()
    return aspects


def _pool_hit_and_oracle(cand_indices: np.ndarray, cand_arts: np.ndarray, targets: list[set[int]], *, cap: int | None) -> dict[str, float]:
    U, K = cand_indices.shape
    dcg_w = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    hits, oracles = [], []
    for u in range(U):
        tgts = targets[u]
        if not tgts:
            continue
        c_row, a_row = cand_indices[u], cand_arts[u]
        hit_pos = [i for i in range(K) if int(c_row[i]) in tgts]
        hits.append(1.0 if hit_pos else 0.0)
        if cap is None:
            n_rec = min(len(hit_pos), 20)
        else:
            acnt: dict[int, int] = {}
            n_rec = 0
            for p in hit_pos:
                a = int(a_row[p])
                c = acnt.get(a, 0)
                if c < cap:
                    acnt[a] = c + 1
                    n_rec += 1
                    if n_rec >= 20:
                        break
        idcg = float(dcg_w[: min(len(tgts), 20)].sum())
        oracles.append(float(dcg_w[:n_rec].sum() / max(idcg, 1e-12)))
    return {"pool_hit": round(float(np.mean(hits)), 5), "oracle_ndcg20": round(float(np.mean(oracles)), 5)}


def _eval_p6(
    scores: np.ndarray,
    eval_users: list[dict[str, Any]],
    arts: np.ndarray,
    pools: list[np.ndarray],
    w100_idx: np.ndarray,
    *,
    val_scores: np.ndarray | None = None,
    val_pools: list[np.ndarray] | None = None,
    val_targets: list[set[int]] | None = None,
    pop_prior: np.ndarray | None = None,
    betas_test: np.ndarray | None = None,
) -> dict[str, Any]:
    U = len(eval_users)
    nd_c2, aucs, h20, h500, p1, top1 = (np.zeros(U, dtype=np.float64) for _ in range(6))
    buckets = [u["activity_bucket"] for u in eval_users]
    for ui, u in enumerate(eval_users):
        pool, tgts, sc_u = pools[ui], u["c_test_tracks"], scores[ui]
        top_c2 = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=20, max_per_artist=2, tiebreak_zeros=True, seed=ui)
        top1[ui] = float(sc_u[int(top_c2[0])])
        p1[ui] = 1.0 if int(top_c2[0]) in tgts else 0.0
        nd_c2[ui] = float(extended_rank_metrics(top_c2, tgts)["ndcg@20"])
        h20[ui] = 1.0 if any(int(x) in tgts for x in top_c2[:20]) else 0.0
        sc_p = sc_u[pool]
        k500 = min(500, len(pool))
        t500 = pool[np.argpartition(-sc_p, k500 - 1)[:k500]]
        t_arr = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
        h500[ui] = 1.0 if bool(np.any(np.isin(t500, t_arr))) else 0.0
        aucs[ui] = float(fast_roc_auc(sc_p, np.isin(pool, t_arr)))

    by_bucket: dict[str, Any] = {}
    b_t1, b_p1 = [], []
    for bn in BUCKET_ORDER:
        m = np.array([b == bn for b in buckets], dtype=bool)
        if not bool(m.any()):
            continue
        b_t1.append(float(top1[m].mean()))
        b_p1.append(float(p1[m].mean()))
        by_bucket[bn] = {
            "n": int(m.sum()),
            "cap2_ndcg20": round(float(nd_c2[m].mean()), 5),
            "roc_auc": round(float(aucs[m].mean()), 5),
            "zero_hit20": round(1.0 - float(h20[m].mean()), 5),
            "hit500": round(float(h500[m].mean()), 5),
        }
    sp_b = float(spearmanr(b_t1, b_p1).statistic) if len(b_t1) >= 2 else 0.0
    g2_pass = True
    try:
        dg = assert_depth_variance_flat(scores, arts, unseen_masks=pools)
        g2_ratio = round(float(dg["ratio"]), 4)
    except HardGateViolation:
        g2_pass = False
        g2_ratio = round(float(assert_depth_variance_flat(scores, arts, unseen_masks=pools, max_ratio=100.0)["ratio"]), 4)

    out: dict[str, Any] = {
        "cap2_ndcg20": round(float(nd_c2.mean()), 5),
        "roc_auc": round(float(aucs.mean()), 5),
        "zero_hit20": round(1.0 - float(h20.mean()), 5),
        "hit500": round(float(h500.mean()), 5),
        "rho_b": round(0.0 if math.isnan(sp_b) else sp_b, 4),
        "depth_gate_passed": g2_pass,
        "depth_gate_ratio": g2_ratio,
        "worst100": {
            "cap2_ndcg20": round(float(nd_c2[w100_idx].mean()), 5),
            "roc_auc": round(float(aucs[w100_idx].mean()), 5),
            "hit500": round(float(h500[w100_idx].mean()), 5),
        },
        "by_bucket": by_bucket,
    }
    if val_scores is not None and val_pools is not None and val_targets is not None and pop_prior is not None:
        bm = compute_disjoint_bits_per_play(
            val_scores, val_pools, val_targets, scores, pools, [u["c_test_tracks"] for u in eval_users], pop_prior=pop_prior
        )
        out["bpp"] = round(float(bm["bits_per_play"]), 5)
    if betas_test is not None:
        inv_ln2 = 1.0 / math.log(2.0)
        tot = 0.0
        for ui, u in enumerate(eval_users):
            pool = pools[ui]
            t_idx = np.fromiter(u["c_test_tracks"], dtype=np.int64, count=len(u["c_test_tracks"]))
            b_u = float(betas_test[ui])
            sc_p = scores[ui, pool].astype(np.float64) * b_u
            mx = float(sc_p.max())
            lse = mx + float(np.log(np.sum(np.exp(sc_p - mx))))
            tot += float(np.mean(lse - scores[ui, t_idx].astype(np.float64) * b_u)) * inv_ln2
        out["bpp_ucond"] = round(tot / max(U, 1), 5)
    return out


def _eval_ug1k(scores: np.ndarray, corpus: dict[str, Any], arts: np.ndarray, pools: list[np.ndarray]) -> dict[str, Any]:
    c_splits = corpus["c_splits"]
    is_uug = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    U = len(c_splits)
    nd20, aucs, h500 = np.zeros(U), np.zeros(U), np.zeros(U)
    uug_nd, uug_auc, uug_h500 = [], [], []
    for ui, sp in enumerate(c_splits):
        pool, tgts, sc_u = pools[ui], sp.test_tracks, scores[ui]
        top20 = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=20, max_per_artist=None, tiebreak_zeros=True, seed=ui)
        nd20[ui] = float(extended_rank_metrics(top20, tgts)["ndcg@20"])
        sc_p = sc_u[pool]
        k500 = min(500, len(pool))
        t500 = pool[np.argpartition(-sc_p, k500 - 1)[:k500]]
        t_arr = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
        h500[ui] = 1.0 if bool(np.any(np.isin(t500, t_arr))) else 0.0
        aucs[ui] = float(fast_roc_auc(sc_p, np.isin(pool, t_arr)))
        tg_u = {t for t in tgts if bool(is_uug[t])}
        if tg_u:
            uug_nd.append(float(extended_rank_metrics(top20, tg_u)["ndcg@20"]))
            tu = np.fromiter(tg_u, dtype=np.int64, count=len(tg_u))
            uug_h500.append(1.0 if bool(np.any(np.isin(t500, tu))) else 0.0)
            pm_u = np.isin(pool, tu)
            if pm_u.any() and (~pm_u).any():
                uug_auc.append(float(fast_roc_auc(sc_p, pm_u)))
    g2_pass = True
    try:
        dg = assert_depth_variance_flat(scores, arts, unseen_masks=pools, fallback_to_max_depth=True)
        g2_ratio = round(float(dg["ratio"]), 4)
    except HardGateViolation:
        g2_pass = False
        g2_ratio = round(
            float(assert_depth_variance_flat(scores, arts, unseen_masks=pools, max_ratio=100.0, fallback_to_max_depth=True)["ratio"]),
            4,
        )
    return {
        "cold_ndcg20": round(float(nd20.mean()), 5),
        "uug_ndcg20": round(float(np.mean(uug_nd)), 5) if uug_nd else 0.0,
        "roc_auc": round(float(aucs.mean()), 5),
        "uug_roc_auc": round(float(np.mean(uug_auc)), 5) if uug_auc else 0.0,
        "hit500": round(float(h500.mean()), 5),
        "uug_hit500": round(float(np.mean(uug_h500)), 5) if uug_h500 else 0.0,
        "depth_gate_passed": g2_pass,
        "depth_gate_ratio": g2_ratio,
    }


def run_winners_verification(root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Reproduce verified V5 winners (solo + stacked) on `bench_p6` and `ug1k`."""
    t_all = time.perf_counter()

    # --- 1. bench_p6 ---
    t0 = time.perf_counter()
    bdir = _resolve_path("data/bench_p6", root)
    emb_p6 = _resolve_path(
        "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
        "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz",
        root,
    )
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, _ = load_catalog_meta_and_genres(bdir)
    arts = canonicalize_entity_artist_ids(
        np.asarray(pack.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    N = len(arts)
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts
    )
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        pop_prior = np.maximum(np.asarray(d["train_user_pop"], dtype=np.float64), 0.0) + 1e-6
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))
    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz, held_r6, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100,
        seed=9001, track_artist_id_override=arts,
    )
    assert set(train_orig_ids[val_local_ids].tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    allow_mask = build_eval_allow_mask(N, suite="bench_p6", eval_users=eval_users, track_artist_ids=arts)
    held_artists = set(arts[~allow_mask].tolist())
    raw_asp = _build_unsquashed_v2_raw_aspects(emb_p6, allow_mask, seed=seed)
    mu_b, mat_b = fit_aspect_p01_zca(raw_asp, eps_ratio=0.02, fit_indices=np.flatnonzero(allow_mask))
    base_asp = apply_aspect_p01_zca(raw_asp, mu_b, mat_b)

    val_items = [u["c_train_items"] for u in val_users]
    te_items = [u["c_train_items"] for u in eval_users]
    val_pools = [np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0] for u in val_users]
    te_pools = [np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0] for u in eval_users]
    val_targets = [u["c_test_tracks"] for u in val_users]
    te_targets = [u["c_test_tracks"] for u in eval_users]

    E_aud_raw = base_asp[:, :7, :].reshape(N, -1)
    E_aud = E_aud_raw / np.maximum(np.linalg.norm(E_aud_raw, axis=1, keepdims=True), 1e-6)
    assert np.allclose(np.linalg.norm(base_asp, axis=-1), 1.0, atol=1e-4)
    w100 = np.argsort([
        float((E_aud[np.fromiter(te_targets[i], dtype=np.int64, count=len(te_targets[i]))] @ E_aud[np.asarray(te_items[i][0], dtype=np.int64)].T).mean())
        for i in range(len(eval_users))
    ])[:100]

    base_cfg = AKRRLinConfig(lam_light=15.0, lam_heavy=7.0, bg_light=3.0, bg_heavy=3.0, len_ref=64.0, tau_k_sq_light=0.0, tau_k_sq_heavy=0.0)
    ak_cfg = AKRRLinConfig(lam_light=50.0, lam_heavy=5.0, bg_light=1.5, bg_heavy=5.0, len_ref=40.0, rbf_gamma=4.0, tau_k_sq_light=0.22, tau_k_sq_heavy=0.08, center_rbf=True)

    tb = time.perf_counter()
    rv_base = solve_akrr_lin_multiaspect(base_asp, val_items, arts, cfg=base_cfg, fit_allow_mask=allow_mask)
    rt_base = solve_akrr_lin_multiaspect(base_asp, te_items, arts, cfg=base_cfg, fit_allow_mask=allow_mask)
    dt_base_p6 = max(time.perf_counter() - tb, 1e-6)
    m_p6_base = _eval_p6(rt_base.scores, eval_users, arts, te_pools, w100, val_scores=rv_base.scores, val_pools=val_pools, val_targets=val_targets, pop_prior=pop_prior)

    # Exp 14a solo (pt=0.40) + Exp 14a strong tail (pt=0.15)
    st40 = fit_tapered_aspect_zca(raw_asp, cfg=TaperedWhiteningConfig(eps_ratio=0.02, power_head=0.50, power_tail=0.40), fit_mask=allow_mask, track_artist_ids=arts, forbidden_artist_ids=held_artists)
    asp40, _ = apply_tapered_aspect_zca(raw_asp, st40, return_atypicality=True)
    rv_t40 = solve_akrr_lin_multiaspect(asp40, val_items, arts, cfg=base_cfg, fit_allow_mask=allow_mask)
    rt_t40 = solve_akrr_lin_multiaspect(asp40, te_items, arts, cfg=base_cfg, fit_allow_mask=allow_mask)
    m_p6_t40 = _eval_p6(rt_t40.scores, eval_users, arts, te_pools, w100, val_scores=rv_t40.scores, val_pools=val_pools, val_targets=val_targets, pop_prior=pop_prior)

    st15 = fit_tapered_aspect_zca(raw_asp, cfg=TaperedWhiteningConfig(eps_ratio=0.02, power_head=0.50, power_tail=0.15), fit_mask=allow_mask, track_artist_ids=arts, forbidden_artist_ids=held_artists)
    asp15, _ = apply_tapered_aspect_zca(raw_asp, st15, return_atypicality=True)

    # Exp 11b solo (AKRR-Lin) + Exp 11c (LifecycleCal)
    rv_ak = solve_akrr_lin_multiaspect(base_asp, val_items, arts, cfg=ak_cfg, fit_allow_mask=allow_mask, compute_std=True)
    rt_ak = solve_akrr_lin_multiaspect(base_asp, te_items, arts, cfg=ak_cfg, fit_allow_mask=allow_mask, compute_std=True)
    m_p6_ak = _eval_p6(rt_ak.scores, eval_users, arts, te_pools, w100, val_scores=rv_ak.scores, val_pools=val_pools, val_targets=val_targets, pop_prior=pop_prior)

    # Stacked: DualTaper(sharp + pt=0.15) + AKRR-Lin + LifecycleCal
    rv_ak15 = solve_akrr_lin_multiaspect(asp15, val_items, arts, cfg=ak_cfg, fit_allow_mask=allow_mask)
    rt_ak15 = solve_akrr_lin_multiaspect(asp15, te_items, arts, cfg=ak_cfg, fit_allow_mask=allow_mask)
    dt_p6, dt_p6_info = fit_length_adaptive_dual_taper_val(rv_ak.scores, rv_ak15.scores, rv_ak.user_lengths, val_pools, val_targets, arts, cap=2)
    sc_dt_v0 = apply_length_adaptive_dual_taper(rv_ak.scores, rv_ak15.scores, rv_ak.user_lengths, dt_p6)
    sc_dt_t0 = apply_length_adaptive_dual_taper(rt_ak.scores, rt_ak15.scores, rt_ak.user_lengths, dt_p6)
    cal_p6 = fit_lifecycle_calibrator(sc_dt_v0, rv_ak.post_std, rv_ak.user_lengths, rv_ak.user_coherence, val_pools, val_targets, arts, cap=2)
    sc_dt_v, _ = apply_lifecycle_calibration(sc_dt_v0, rv_ak.post_std, rv_ak.user_lengths, rv_ak.user_coherence, cal_p6, apply_beta_u=False)
    sc_dt_t, betas_p6 = apply_lifecycle_calibration(sc_dt_t0, rt_ak.post_std, rt_ak.user_lengths, rt_ak.user_coherence, cal_p6, apply_beta_u=False)
    m_p6_stack = _eval_p6(sc_dt_t, eval_users, arts, te_pools, w100, val_scores=sc_dt_v, val_pools=val_pools, val_targets=val_targets, pop_prior=pop_prior, betas_test=betas_p6)

    # Exp 10b: MGU-500 Recall
    E_flat_raw = base_asp.reshape(N, -1)
    E_flat = E_flat_raw / np.maximum(np.linalg.norm(E_flat_raw, axis=1, keepdims=True), 1e-6)
    ms_p6 = compute_local_maxsim_scores(E_flat, te_items, top_k_hist=3)
    bp_p6 = select_mgu_union_candidates({"b": rt_base.scores}, te_pools, arts, quotas={"b": 500}, total_k=500, seen_artists_per_user=[u["c_seen_artists"] for u in eval_users])
    mp_p6 = select_mgu_union_candidates(
        {"akrr": rt_ak.scores, "t15": rt_ak15.scores, "rbf": rt_ak.rbf_scores, "ms": ms_p6},
        te_pools, arts, quotas={"akrr": 240, "t15": 120, "rbf": 70, "ms": 70}, total_k=500, primary_name="akrr",
        seen_artists_per_user=[u["c_seen_artists"] for u in eval_users],
    )
    m_lt = np.array([u["activity_bucket"] == "light_25_40" for u in eval_users], dtype=bool)
    mgu_p6_recall = {
        "all_base": _pool_hit_and_oracle(bp_p6.cand_indices, bp_p6.cand_arts, te_targets, cap=2),
        "all_mgu": _pool_hit_and_oracle(mp_p6.cand_indices, mp_p6.cand_arts, te_targets, cap=2),
        "light_base": _pool_hit_and_oracle(bp_p6.cand_indices[m_lt], bp_p6.cand_arts[m_lt], [te_targets[i] for i in np.flatnonzero(m_lt)], cap=2),
        "light_mgu": _pool_hit_and_oracle(mp_p6.cand_indices[m_lt], mp_p6.cand_arts[m_lt], [te_targets[i] for i in np.flatnonzero(m_lt)], cap=2),
        "w100_base": _pool_hit_and_oracle(bp_p6.cand_indices[w100], bp_p6.cand_arts[w100], [te_targets[i] for i in w100], cap=2),
        "w100_mgu": _pool_hit_and_oracle(mp_p6.cand_indices[w100], mp_p6.cand_arts[w100], [te_targets[i] for i in w100], cap=2),
    }
    null_p6 = _eval_p6(np.random.default_rng(12345).standard_normal(rt_base.scores.shape).astype(np.float32), eval_users, arts, te_pools, w100)
    p6_out = {
        "baseline_863": m_p6_base,
        "solo_exp14a_pt40": m_p6_t40,
        "solo_exp11b_akrr": m_p6_ak,
        "stacked_dualtaper_akrr_lifecal": m_p6_stack,
        "dual_taper_fit": dt_p6_info,
        "mgu500_recall": mgu_p6_recall,
        "null_gaussian_control": {"cap2_ndcg20": null_p6["cap2_ndcg20"], "roc_auc": null_p6["roc_auc"], "passed": bool(0.47 <= null_p6["roc_auc"] <= 0.53 and null_p6["cap2_ndcg20"] < 0.015)},
        "physics": {"elapsed_s": round(time.perf_counter() - t0, 2), "baseline_users_per_s": round((len(val_items) + len(te_items)) / dt_base_p6, 1), "mb_read": round(emb_p6.stat().st_size / 1e6, 1), "peak_rss_gib": round(_rss_gib(), 3)},
    }
    print(
        f"[p6] base={m_p6_base['cap2_ndcg20']:.5f}/{m_p6_base['roc_auc']:.5f} | "
        f"akrr={m_p6_ak['cap2_ndcg20']:.5f} (+{(m_p6_ak['cap2_ndcg20']-m_p6_base['cap2_ndcg20'])*1e4:.1f} bps) | "
        f"stacked={m_p6_stack['cap2_ndcg20']:.5f} (+{(m_p6_stack['cap2_ndcg20']-m_p6_base['cap2_ndcg20'])*1e4:.1f} bps, "
        f"auc=+{(m_p6_stack['roc_auc']-m_p6_base['roc_auc'])*1e4:.1f}, bpp={(m_p6_stack['bpp_ucond']-m_p6_base['bpp'])*1e3:+.1f} mbpp, rho_b={m_p6_stack['rho_b']})",
        flush=True,
    )
    del raw_asp, base_asp, asp40, asp15
    gc.collect()

    # --- 2. ug1k ---
    t1 = time.perf_counter()
    ug_dir = _resolve_path("data/bench_underground_1k", root)
    emb_ug = _resolve_path(
        "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
        "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz",
        root,
    )
    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts_u = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    Nu = len(arts_u)
    te_u_items = corpus["c_train_items"]
    te_u_pools = [np.where(~np.isin(arts_u, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0] for sp in corpus["c_splits"]]
    te_u_targets = [sp.test_tracks for sp in corpus["c_splits"]]
    with np.load(ug_dir / "external_lb_underground.npz", allow_pickle=False) as d_ext:
        _, ext_val = sample_ug1k_ext_users(
            np.asarray(d_ext["t_ptr"], dtype=np.int64), np.asarray(d_ext["t_idx"], dtype=np.int64),
            np.asarray(d_ext["t_cnt"], dtype=np.float32), arts_u, max_users=1400, sample_seed=707, train_frac=0.72,
        )
    val_u_items = [u["train_items"] for u in ext_val]
    val_u_pools = [np.where(~np.isin(arts_u, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0] for u in ext_val]
    val_u_targets = [u["test_tracks"] for u in ext_val]

    allow_u = build_eval_allow_mask(Nu, suite="ug1k", corpus=corpus, track_artist_ids=arts_u)
    held_au = set(arts_u[~allow_u].tolist())
    raw_u = _build_unsquashed_v2_raw_aspects(emb_ug, allow_u, seed=seed)
    mu_u, mat_u = fit_aspect_p01_zca(raw_u, eps_ratio=0.02, fit_indices=np.flatnonzero(allow_u))
    base_u = apply_aspect_p01_zca(raw_u, mu_u, mat_u)

    tb_u = time.perf_counter()
    rt_u_base = solve_akrr_lin_multiaspect(base_u, te_u_items, arts_u, cfg=base_cfg, fit_allow_mask=allow_u)
    dt_base_ug = max(time.perf_counter() - tb_u, 1e-6)
    m_ug_base = _eval_ug1k(rt_u_base.scores, corpus, arts_u, te_u_pools)

    st40_u = fit_tapered_aspect_zca(raw_u, cfg=TaperedWhiteningConfig(eps_ratio=0.02, power_head=0.50, power_tail=0.40), fit_mask=allow_u, track_artist_ids=arts_u, forbidden_artist_ids=held_au)
    asp40_u, _ = apply_tapered_aspect_zca(raw_u, st40_u, return_atypicality=True)
    m_ug_t40 = _eval_ug1k(solve_akrr_lin_multiaspect(asp40_u, te_u_items, arts_u, cfg=base_cfg, fit_allow_mask=allow_u).scores, corpus, arts_u, te_u_pools)

    st15_u = fit_tapered_aspect_zca(raw_u, cfg=TaperedWhiteningConfig(eps_ratio=0.02, power_head=0.50, power_tail=0.15), fit_mask=allow_u, track_artist_ids=arts_u, forbidden_artist_ids=held_au)
    asp15_u, _ = apply_tapered_aspect_zca(raw_u, st15_u, return_atypicality=True)

    rv_u40_ak = solve_akrr_lin_multiaspect(asp40_u, val_u_items, arts_u, cfg=ak_cfg, fit_allow_mask=allow_u)
    rt_u40_ak = solve_akrr_lin_multiaspect(asp40_u, te_u_items, arts_u, cfg=ak_cfg, fit_allow_mask=allow_u)
    rv_u15_ak = solve_akrr_lin_multiaspect(asp15_u, val_u_items, arts_u, cfg=ak_cfg, fit_allow_mask=allow_u)
    rt_u15_ak = solve_akrr_lin_multiaspect(asp15_u, te_u_items, arts_u, cfg=ak_cfg, fit_allow_mask=allow_u)
    dt_ug, dt_ug_info = fit_length_adaptive_dual_taper_val(rv_u40_ak.scores, rv_u15_ak.scores, rv_u40_ak.user_lengths, val_u_pools, val_u_targets, arts_u, cap=None)
    sc_ug_stack = apply_length_adaptive_dual_taper(rt_u40_ak.scores, rt_u15_ak.scores, rt_u40_ak.user_lengths, dt_ug)
    m_ug_stack = _eval_ug1k(sc_ug_stack, corpus, arts_u, te_u_pools)

    E_fu_raw = asp40_u.reshape(Nu, -1)
    E_fu = E_fu_raw / np.maximum(np.linalg.norm(E_fu_raw, axis=1, keepdims=True), 1e-6)
    ms_ug = compute_local_maxsim_scores(E_fu, te_u_items, top_k_hist=3)
    bp_ug = select_mgu_union_candidates({"b": rt_u_base.scores}, te_u_pools, arts_u, quotas={"b": 500}, total_k=500)
    mp_ug = select_mgu_union_candidates(
        {"akrr": rt_u40_ak.scores, "t15": rt_u15_ak.scores, "rbf": rt_u40_ak.rbf_scores, "ms": ms_ug},
        te_u_pools, arts_u, quotas={"akrr": 240, "t15": 120, "rbf": 70, "ms": 70}, total_k=500, primary_name="akrr",
    )
    is_uug = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    uug_tgts = [{t for t in tgts if bool(is_uug[t])} for tgts in te_u_targets]
    mgu_ug_recall = {
        "all_base": _pool_hit_and_oracle(bp_ug.cand_indices, bp_ug.cand_arts, te_u_targets, cap=None),
        "all_mgu": _pool_hit_and_oracle(mp_ug.cand_indices, mp_ug.cand_arts, te_u_targets, cap=None),
        "uug_base": _pool_hit_and_oracle(bp_ug.cand_indices, bp_ug.cand_arts, uug_tgts, cap=None),
        "uug_mgu": _pool_hit_and_oracle(mp_ug.cand_indices, mp_ug.cand_arts, uug_tgts, cap=None),
    }
    null_ug = _eval_ug1k(np.random.default_rng(12345).standard_normal(rt_u_base.scores.shape).astype(np.float32), corpus, arts_u, te_u_pools)
    ug_out = {
        "baseline_863": m_ug_base,
        "solo_exp14a_pt40": m_ug_t40,
        "stacked_dualtaper_akrr": m_ug_stack,
        "dual_taper_fit": dt_ug_info,
        "mgu500_recall": mgu_ug_recall,
        "null_gaussian_control": {"cold_ndcg20": null_ug["cold_ndcg20"], "roc_auc": null_ug["roc_auc"], "passed": bool(0.47 <= null_ug["roc_auc"] <= 0.53 and null_ug["cold_ndcg20"] < 0.015)},
        "physics": {"elapsed_s": round(time.perf_counter() - t1, 2), "baseline_users_per_s": round(len(te_u_items) / dt_base_ug, 1), "mb_read": round(emb_ug.stat().st_size / 1e6, 1), "peak_rss_gib": round(_rss_gib(), 3)},
    }
    print(
        f"[ug1k] base={m_ug_base['cold_ndcg20']:.5f}/uug={m_ug_base['uug_ndcg20']:.5f}/auc={m_ug_base['roc_auc']:.5f} | "
        f"pt40={m_ug_t40['cold_ndcg20']:.5f} (+{(m_ug_t40['cold_ndcg20']-m_ug_base['cold_ndcg20'])*1e4:.1f}, uug=+{(m_ug_t40['uug_ndcg20']-m_ug_base['uug_ndcg20'])*1e4:.1f}) | "
        f"stacked={m_ug_stack['cold_ndcg20']:.5f} (+{(m_ug_stack['cold_ndcg20']-m_ug_base['cold_ndcg20'])*1e4:.1f}, uug=+{(m_ug_stack['uug_ndcg20']-m_ug_base['uug_ndcg20'])*1e4:.1f}, auc=+{(m_ug_stack['roc_auc']-m_ug_base['roc_auc'])*1e4:.1f})",
        flush=True,
    )
    return {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "peak_rss_gib": round(_rss_gib(), 3),
        "bench_p6": p6_out,
        "ug1k": ug_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=MAIN_REPO)
    ap.add_argument("--out-json", type=Path, default=MAIN_REPO / "data/v5_exp9_15_probe/results_v5_exp9_15_winners.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    payload = run_winners_verification(args.root, seed=args.seed)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved verified winners report to {args.out_json} (elapsed={payload['total_elapsed_s']}s, rss={payload['peak_rss_gib']} GiB)")


if __name__ == "__main__":
    main()
