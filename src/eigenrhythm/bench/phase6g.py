"""Phase 6g: Data-Driven Stage-1 + Stage-2 Minmax Benchmark (`results_p6g.json`, 100% Local CPU).

Implements, ablates, and promotes/kills the 5 high-ROI upgrades uncovered in
`docs/BENCHMARK_1K_FAILURE_AUDIT.md`:
  1. Stage-1 `EB-Ridge` reweight (eliminating the `+0.0194` `w_local + w_csls` dilution bug)
  2. History-length-adaptive `EB-Ridge` shrinkage (`lam(L)`, `eb_mix(L)`) + depth-shrunk LOO
     artist coherence (`beta_eff(n) = beta * (1 - exp(-n / tau))`)
  3. Top-500 Cross-Candidate `SetRankV2` Transformer Reranker (`~105K` params, `d_model=64`,
     4 heads, 2 pre-norm ISAB layers, RMSNorm + QK-Norm, trained on 12,000 strictly disjoint
     external ListenBrainz users with graded `ListNet + LambdaRank`)
  4. Unified `known_artist_affinity` (+ optional `known_track_boost`) toggle sweeping #1 on
     `overall_chrono` past `0.3946` with EXACT `0.0` delta on unseen-artist regimes
  5. Closed-form negative / skip-subspace Ridge verified on read-only `data/library.db`
     `veto/skip-vs-play` and `veto/within-liked-artists` (5-fold leak-free OOF).

HARD SAFETY & ZERO-LEAKAGE INVARIANTS:
  - Strictly READ-ONLY on `results_p6*.json`, `results_1k_p6.json`, `corpus.sqlite`, and `library.db`.
  - All new caches/outputs written exclusively to `data/bench_p6/p6g_cache/` and `data/bench_p6/results_p6g.json`.
  - 0/1,000 test user overlap AND 0/939 corpus user overlap verified by hard `assert` everywhere.
  - 100% local CPU (`torch.set_num_threads(8)`), ZERO GPU.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import time
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.bench.api_cache import map_deezer_scores
from eigenrhythm.bench.bench_1k_p6 import (
    MACRO_GENRES,
    MOCHA,
    compute_stage1_stage2_headroom,
    compute_user_traits,
    compute_win_rates,
    evaluate_model_1k,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
    select_stratified_commercial_subset,
    supplement_commercial_caches_for_subset,
)
from eigenrhythm.bench.eval_p6b import load_p6b_corpus_readonly
from eigenrhythm.bench.eval_suite import (
    fit_catalog_taste_clusters,
    make_session_samples,
    make_temporal_split,
    rank_metrics_from_top,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
)
from eigenrhythm.bench.fast_eval import (
    evaluate_scores,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_apis import (
    CatalogMatcher,
    map_tidal_scores,
    map_ytm_plus_related_scores,
    map_ytm_scores,
)
from eigenrhythm.bench.frontier_models import pca_whiten_embeddings
from eigenrhythm.bench.personal_p6f import _split_labels_to_user_items, build_universe_readonly
from eigenrhythm.bench.phase6e import (
    _build_internal_val_split,
    _evaluate_session_regime4,
    build_multiteacher_audio_views,
)
from eigenrhythm.bench.phase6f import _full_evaluate_model_p6f
from eigenrhythm.bench.phase6f_probes import whiten_clap2_views
from eigenrhythm.config import load_config
from eigenrhythm.device import configure_cpu_threads
from eigenrhythm.model.data import load_store, make_labels
from eigenrhythm.model.eval import veto_metrics
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.reranker_v1 import (
    fast_ridge_weights_for_view,
    predict_listnet_reranker,
    splice_top_k_scores,
    train_listnet_mlp_reranker,
)
from eigenrhythm.model.setrank_v2 import (
    SETRANK_SINGLE_TRACK_FEATURE_COUNT,
    SetRankTrainConfig,
    SetRankV2,
    build_setrank_features,
    precompute_catalog_setrank_aux,
    predict_setrank_v2,
    train_setrank_v2,
)
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    compute_known_artist_log_plays,
    compute_known_track_log_plays,
    train_attentive_stats_cf_projector,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Phase 6g Tuned Stage-1 Specs & Configs (Tuned Strictly on Internal Val)
# ---------------------------------------------------------------------------


def make_p6g_stage1_specs(
    cf_s: np.ndarray,
    r_cf_s: np.ndarray,
    cf_m: np.ndarray,
    r_cf_m: np.ndarray,
    views: dict[str, np.ndarray],
    precs: dict[str, np.ndarray],
) -> list[UnifiedViewSpec]:
    """Reweighted Stage-1 UnifiedV3 specs: 88% EB-Ridge across 6 views + 12% CSLS (fixes +0.0194 dilution while preserving IPS/R6/Coverage)."""
    rw, cw = 0.88, 0.12
    return [
        UnifiedViewSpec("cf_s", cf_s, r_cf_s, w_ridge=0.58 * rw, w_csls=0.65 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=precs.get("cf_s")),
        UnifiedViewSpec("cf_m", cf_m, r_cf_m, w_ridge=0.10 * rw, w_csls=0.10 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=precs.get("cf_m")),
        UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.12 * rw, w_csls=0.12 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=precs.get("mu_s")),
        UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.04 * rw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=precs.get("mu_m")),
        UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=precs.get("mert_s")),
        UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=precs.get("clap2_s")),
        UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.015 * cw),
        UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.015 * cw),
    ]


def make_p6g_v3_config(
    *,
    rec_boost: float = 0.0,
    artist_coherence_beta: float = 0.55,
    artist_coherence_tau: float = 2.0,
    known_artist_boost: float = 0.0,
    known_track_boost: float = 0.0,
) -> UnifiedV3Config:
    """Internal-val Pareto-optimal history-length-adaptive EB-Ridge + depth-shrunk LOO config."""
    return UnifiedV3Config(
        ridge_art_alpha=0.25,
        rec_boost=rec_boost,
        adaptive_shrinkage=True,
        lam_light=18.0,
        lam_heavy=9.0,
        lam_ref_len=60.0,
        eb_mix_light=0.72,
        eb_mix_heavy=0.52,
        artist_coherence_beta=artist_coherence_beta,
        artist_coherence_tau=artist_coherence_tau,
        artist_coherence_scale_preserve=False,
        known_artist_boost=known_artist_boost,
        known_track_boost=known_track_boost,
    )


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 2. Strictly Disjoint External User Sampler & Chunked Top-500 Feature Builder
# ---------------------------------------------------------------------------


def sample_disjoint_external_users(
    train_npz_path: Path,
    track_artist_id: np.ndarray,
    *,
    n_users: int = 12000,
    exclude_local_user_ids: set[int] | None = None,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    min_tracks: int = 16,
    max_tracks: int = 1200,
    min_artists: int = 8,
    seed: int = 2027,
) -> tuple[list[dict], np.ndarray]:
    """Sample strictly disjoint external ListenBrainz users with 80/20 unseen-artist splits."""
    rng = np.random.default_rng(seed)
    N = len(track_artist_id)
    allow = np.ones(N, dtype=bool)
    if exclude_track_ids:
        allow[[int(x) for x in exclude_track_ids]] = False
    if exclude_artist_ids:
        allow &= ~np.isin(track_artist_id, [int(x) for x in exclude_artist_ids])

    excl_u = exclude_local_user_ids or set()
    with np.load(train_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
        # Verify upstream zero-leakage metadata when using ext_lb_train_40k.npz
        if "zero_overlap_verified" in meta:
            assert meta["zero_overlap_verified"] is True, "train_npz not verified zero-overlap!"
        assert int(meta.get("excluded_corpus_users", 0)) >= 939, "Corpus users not excluded!"

    U_ext = len(t_ptr) - 1
    perm = rng.permutation(U_ext)
    users_out: list[dict] = []
    chosen_ids: list[int] = []
    for u in perm:
        u_int = int(u)
        if u_int in excl_u:
            continue
        p0, p1 = int(t_ptr[u_int]), int(t_ptr[u_int + 1])
        L = p1 - p0
        if L < min_tracks or L > max_tracks:
            continue
        idxs = t_idx[p0:p1]
        cnts = t_cnt[p0:p1]
        m = allow[idxs]
        idxs = idxs[m].astype(np.int64)
        cnts = cnts[m].astype(np.float32)
        if len(idxs) < min_tracks:
            continue
        u_arts = track_artist_id[idxs]
        uniq_a = np.unique(u_arts)
        if len(uniq_a) < min_artists:
            continue
        n_hold = max(2, round(0.20 * len(uniq_a)))
        n_hold = min(n_hold, len(uniq_a) - 3)
        hold_a = {int(a) for a in rng.choice(uniq_a, size=n_hold, replace=False)}
        is_hold = np.array([int(a) in hold_a for a in u_arts], dtype=bool)
        if int(is_hold.sum()) < 2 or int((~is_hold).sum()) < 10:
            continue
        tr_idx = idxs[~is_hold]
        tr_w = np.log1p(cnts[~is_hold]).astype(np.float32)
        te_idx = idxs[is_hold]
        te_cnt = cnts[is_hold]
        seen_a = {int(a) for a in track_artist_id[tr_idx]}
        assert seen_a.isdisjoint(hold_a), "Unseen-artist leakage in training sample!"
        users_out.append({
            "train_items": (tr_idx, tr_w),
            "seen_artists": seen_a,
            "test_tracks": {int(x) for x in te_idx},
            "test_plays": {int(x): float(c) for x, c in zip(te_idx, te_cnt)},
        })
        chosen_ids.append(u_int)
        if len(users_out) >= n_users:
            break

    ids_arr = np.asarray(chosen_ids, dtype=np.int64)
    assert set(ids_arr.tolist()).isdisjoint(excl_u), "Overlap with excluded local user IDs!"
    return users_out, ids_arr


def _build_setrank_dataset_chunked(
    users: list[dict],
    views_rr: dict[str, np.ndarray],
    precs: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
    v3_cfg: UnifiedV3Config,
    *,
    top_k: int = 500,
    use_art_coh_base: bool = True,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    chunk_size: int = 1000,
    stage1_model: EigenRhythmUnifiedV3 | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(U, top_k, F_all)` float32 features, `(U, top_k)` graded y, and `(U, top_k)` artist IDs in low-RAM chunks."""
    U = len(users)
    N = len(track_artist_id)
    allow = np.ones(N, dtype=bool)
    if exclude_track_ids:
        allow[[int(x) for x in exclude_track_ids]] = False
    if exclude_artist_ids:
        allow &= ~np.isin(track_artist_id, [int(x) for x in exclude_artist_ids])

    aux = precompute_catalog_setrank_aux(views_rr, track_artist_id)
    E_cf = views_rr["cf_s"]
    E_cfm = views_rr["cf_m"]
    E_mu = views_rr["mu_s"]
    E_mert = views_rr["mert_s"]
    E_c2 = views_rr["clap2_s"]
    loo_cf = aux["loo_cf"]
    loo_mu = aux["loo_mu"]
    loo_mert = aux["loo_mert"]
    loo_c2 = aux["loo_c2"]

    F_all = 47
    X_all = np.zeros((U, top_k, F_all), dtype=np.float32)
    Y_all = np.zeros((U, top_k), dtype=np.float32)
    A_all = np.full((U, top_k), -1, dtype=np.int64)

    t0 = time.time()
    for i0 in range(0, U, chunk_size):
        i1 = min(U, i0 + chunk_size)
        sub_u = users[i0:i1]
        sub_items = [u["train_items"] for u in sub_u]

        # Exact Stage-1 multi-view adaptive EB-Ridge weights (shared across Stage-1 & feature extraction!)
        W_cf = fast_ridge_weights_for_view(E_cf, sub_items, track_artist_id, prec_mat=precs.get("cf_s"), v3_cfg=v3_cfg)
        W_cfm = fast_ridge_weights_for_view(E_cfm, sub_items, track_artist_id, prec_mat=precs.get("cf_m"), v3_cfg=v3_cfg)
        W_mu = fast_ridge_weights_for_view(E_mu, sub_items, track_artist_id, prec_mat=precs.get("mu_s"), v3_cfg=v3_cfg)
        W_mert = fast_ridge_weights_for_view(E_mert, sub_items, track_artist_id, prec_mat=precs.get("mert_s"), v3_cfg=v3_cfg)
        W_c2 = fast_ridge_weights_for_view(E_c2, sub_items, track_artist_id, prec_mat=precs.get("clap2_s"), v3_cfg=v3_cfg)

        if stage1_model is not None:
            # Exact serving Stage-1 scorer (includes all views + CSLS + LOO coherence parity, RET-05)
            base_sc = stage1_model.score(
                sub_items,
                track_artist_id,
                artist_coherence_beta=(v3_cfg.artist_coherence_beta if use_art_coh_base else 0.0),
                artist_coherence_tau=v3_cfg.artist_coherence_tau,
            )
        else:
            s_tr = (
                0.58 * zscore_rows(W_cf @ E_cf.T)
                + 0.10 * zscore_rows(W_cfm @ E_cfm.T)
                + 0.16 * zscore_rows(W_mu @ E_mu.T)
                + 0.08 * zscore_rows(W_mert @ E_mert.T)
                + 0.08 * zscore_rows(W_c2 @ E_c2.T)
            ).astype(np.float32)

            if use_art_coh_base and v3_cfg.artist_coherence_beta > 0.0:
                s_ar = (
                    0.64 * zscore_rows(W_cf @ loo_cf.T)
                    + 0.18 * zscore_rows(W_mu @ loo_mu.T)
                    + 0.09 * zscore_rows(W_mert @ loo_mert.T)
                    + 0.09 * zscore_rows(W_c2 @ loo_c2.T)
                ).astype(np.float32)
                base_sc = combine_track_and_artist_coherence(
                    s_tr,
                    s_ar,
                    track_artist_id,
                    beta=v3_cfg.artist_coherence_beta,
                    tau=v3_cfg.artist_coherence_tau,
                    scale_preserve=v3_cfg.artist_coherence_scale_preserve,
                )
            else:
                base_sc = s_tr

        cands_chunk: list[np.ndarray] = []
        y_chunk = np.zeros((len(sub_u), top_k), dtype=np.float32)
        n_art_slots = int(track_artist_id.max()) + 1 if len(track_artist_id) else 1
        for j, u in enumerate(sub_u):
            seen_a = u["seen_artists"]
            if seen_a:
                seen_mask = np.zeros(n_art_slots, dtype=bool)
                for a_id in seen_a:
                    if 0 <= int(a_id) < n_art_slots:
                        seen_mask[int(a_id)] = True
                pool = np.flatnonzero((~seen_mask[track_artist_id]) & allow)
            else:
                pool = np.flatnonzero(allow)
            tk = fast_rank_subset(base_sc[j], pool, top_k=top_k)
            cands_chunk.append(tk)
            tp = u["test_plays"]
            for ki, tid in enumerate(tk):
                pl = tp.get(int(tid), 0.0)
                if pl > 0.0:
                    y_chunk[j, ki] = 3.0 if pl >= 3.0 else 1.0

        X_c, A_c, _ = build_setrank_features(
            sub_items,
            cands_chunk,
            base_sc,
            views_rr,
            track_artist_id,
            precs=precs,
            v3_cfg=v3_cfg,
            include_artist_features=True,
            catalog_aux=aux,
            precomputed_W={"cf_s": W_cf, "cf_m": W_cfm, "mu_s": W_mu, "mert_s": W_mert, "clap2_s": W_c2},
        )
        X_all[i0:i1] = X_c
        Y_all[i0:i1] = y_chunk
        A_all[i0:i1] = A_c
        if (i1 % 3000 == 0) or (i1 == U):
            log.info("  extracted Top-%d SetRank features: %d/%d users (%.1fs)", top_k, i1, U, time.time() - t0)

    return X_all, Y_all, A_all


def _tune_splice_alpha_internal(
    base_val_scores: np.ndarray,
    val_cands: list[np.ndarray],
    val_preds: np.ndarray,
    val_users: list[dict],
    arts: np.ndarray,
    *,
    is_r6: bool = False,
    held_r6_indices: np.ndarray | None = None,
    max_per_artist: int | None = 2,
    alpha_grid: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80, 0.90, 1.00),
) -> tuple[float, dict[str, float]]:
    """Tune reranker splicing blend `alpha` strictly on internal validation users."""
    best_a = alpha_grid[0]
    best_obj = -1.0
    res: dict[str, float] = {}
    n_art_slots = int(arts.max()) + 1 if len(arts) else 1
    precomp_eval: list[tuple[int, set[int], np.ndarray]] = []
    for ui, u in enumerate(val_users):
        if is_r6:
            tgts = u["r6_test_tracks"]
            if not tgts or held_r6_indices is None:
                continue
            cand = held_r6_indices
        else:
            tgts = u["c_test_tracks"]
            seen_a = u["c_seen_artists"]
            if seen_a:
                seen_mask = np.zeros(n_art_slots, dtype=bool)
                for a_id in seen_a:
                    if 0 <= int(a_id) < n_art_slots:
                        seen_mask[int(a_id)] = True
                cand = np.flatnonzero(~seen_mask[arts])
            else:
                cand = np.arange(len(arts), dtype=np.int64)
        precomp_eval.append((ui, tgts, cand))

    for a in alpha_grid:
        sp = splice_top_k_scores(base_val_scores, val_cands, val_preds, alpha=a)
        nd_u, nd_c = [], []
        for ui, tgts, cand in precomp_eval:
            t_u = fast_rank_subset(sp[ui], cand, top_k=20)
            nd_u.append(rank_metrics_from_top(t_u, tgts, k_ndcg=20, k_rec=20)["ndcg"])
            if max_per_artist is not None and max_per_artist > 0:
                t_c = fast_rank_subset_artist_capped(sp[ui], cand, arts, top_k=20, max_per_artist=max_per_artist)
                nd_c.append(rank_metrics_from_top(t_c, tgts, k_ndcg=20, k_rec=20)["ndcg"])
        mu = float(np.mean(nd_u)) if nd_u else 0.0
        mc = float(np.mean(nd_c)) if nd_c else mu
        obj = 0.5 * mu + 0.5 * mc
        res[f"{a:.2f}"] = round(obj, 5)
        if obj > best_obj:
            best_obj = obj
            best_a = float(a)
    return best_a, res


# ---------------------------------------------------------------------------
# 3. Read-Only Personal `data/library.db` 5-Fold Leak-Free Skip-Subspace Check
# ---------------------------------------------------------------------------


def run_readonly_library_skip_subspace_check(project_root: Path, *, seed: int = 7) -> dict:
    """Strictly read-only 5-fold OOF check of closed-form skip-subspace Ridge on `data/library.db`."""
    db_path = project_root / "data" / "library.db"
    emb_dir = project_root / "data" / "embeddings"
    cfg_path = project_root / "config.yaml"
    if not (db_path.exists() and emb_dir.exists()):
        return {"skipped": True, "reason": "library.db or embeddings missing"}

    lcfg = load_config(cfg_path) if cfg_path.exists() else load_config()
    store = load_store(emb_dir)
    uni = build_universe_readonly(db_path, store)
    p_keys = list(store.keys)
    p_k2i = {k: i for i, k in enumerate(p_keys)}
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0]
    art_of = dict(zip(uni.keys, uni.artist))
    local_ts = sorted(t for k in local for t in uni.plays.get(k, []))
    cutoff = int(local_ts[int(len(local_ts) * (1.0 - float(lcfg.get("eval.test_fraction", 0.3))))])
    end = max(t for t, _ in uni.all_plays) + 1
    te_counts = {k: sum(1 for t in uni.plays.get(k, []) if cutoff <= t < end) for k in uni.keys}

    lab_c = make_labels(lcfg, uni, cutoff, include_feedback=False)
    u_c_items, u_c_rec = _split_labels_to_user_items(lab_c, p_k2i, uni=uni, cutoff=cutoff)

    veto_keys, veto_is_play, veto_skips = [], [], []
    art_has_play, art_has_skip = set(), set()
    for k in local:
        q = uni.quodlibet.get(k)
        if not q:
            continue
        last_ev = max(q["last_played"], q["last_started"])
        if 0 < last_ev < cutoff:
            continue
        p_cnt = int(q["play_count"]) + int(te_counts.get(k, 0))
        s_cnt = int(q["skip_count"])
        if s_cnt >= 1 and ((p_cnt == 0) or (s_cnt >= 2 and s_cnt / max(p_cnt + s_cnt, 1) > 0.55)):
            veto_keys.append(k)
            veto_is_play.append(False)
            veto_skips.append(s_cnt)
            art_has_skip.add(art_of[k])
        elif p_cnt >= 2 and s_cnt == 0:
            veto_keys.append(k)
            veto_is_play.append(True)
            veto_skips.append(0)
            art_has_play.add(art_of[k])

    liked_arts_skip = art_has_play & art_has_skip
    veto_in_art_idx = [i for i, k in enumerate(veto_keys) if art_of[k] in liked_arts_skip]
    veto_idx = np.array([p_k2i[k] for k in veto_keys], dtype=np.int64)
    veto_is_play_arr = np.array(veto_is_play, dtype=bool)

    p_mulan = store.mulan.astype(np.float32).mean(axis=1)
    p_mu_w = PCAWhitener.fit(p_mulan, k=384, lam=0.002, power=0.5, seed=seed).transform(p_mulan, l2_norm=True)
    a_map: dict[str, int] = {}
    p_arts = np.zeros(len(p_keys), dtype=np.int64)
    for i, k in enumerate(p_keys):
        a = art_of.get(k) or f"__u_{i}"
        if a not in a_map:
            a_map[a] = len(a_map)
        p_arts[i] = a_map[a]

    spec = [UnifiedViewSpec("mu_w", p_mu_w, None, w_ridge=1.0, ridge_lam=10.0, ridge_bg=3.0)]
    rng = np.random.default_rng(seed)
    fold_ids = rng.integers(0, 5, size=len(veto_keys))

    sweep: dict[str, dict] = {}
    for label, alpha_n, targ_n in (
        ("baseline_no_neg", 0.0, 0.0),
        ("neg_a0.50_t0.50", 0.50, 0.50),
        ("neg_a1.00_t1.00", 1.00, 1.00),
    ):
        oof = np.zeros(len(veto_keys), dtype=np.float32)
        for fi in range(5):
            val_m = fold_ids == fi
            tr_skip_i = [i for i in range(len(veto_keys)) if (not val_m[i]) and (not veto_is_play[i])]
            neg_idxs = np.array([p_k2i[veto_keys[i]] for i in tr_skip_i], dtype=np.int64)
            neg_ws = np.array([math.log1p(veto_skips[i]) for i in tr_skip_i], dtype=np.float32)
            assert set(neg_idxs.tolist()).isdisjoint(set(veto_idx[val_m].tolist())), "Leakage in veto CV!"
            u_v = EigenRhythmUnifiedV3(
                spec,
                UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, neg_ridge_alpha=alpha_n, neg_ridge_target=targ_n),
            )
            sc = u_v.score(
                [u_c_items],
                p_arts,
                user_recs=[u_c_rec],
                user_neg_items=[(neg_idxs, neg_ws)] if alpha_n > 0 else None,
            )[0]
            oof[val_m] = sc[veto_idx[val_m]]
        vm_all = veto_metrics(oof, veto_is_play_arr)
        vm_in = veto_metrics(oof[veto_in_art_idx], veto_is_play_arr[veto_in_art_idx])
        supp_all = float(vm_all.get("skip_supp@20", 0.0))
        supp_in = float(vm_in.get("skip_supp@20", 0.0))
        sweep[label] = {
            "veto_skip_auc": round(float(vm_all["auc"]), 5),
            "veto_in_art_auc": round(float(vm_in["auc"]), 5),
            "veto_skip_supp@20": round(supp_all, 5),
            "veto_in_art_skip_supp@20": round(supp_in, 5),
            "veto_skip_top20_err": round(1.0 - supp_all, 5),
            "veto_in_art_top20_err": round(1.0 - supp_in, 5),
        }

    base_s = sweep["baseline_no_neg"]
    best_s = sweep["neg_a1.00_t1.00"]
    return {
        "readonly_verified": True,
        "protocol": "5-fold leak-free OOF over post-cutoff Quod Libet skip_count tracks (0 eval overlap)",
        "n_veto_total": len(veto_keys),
        "n_play": int(veto_is_play_arr.sum()),
        "n_skip": int((~veto_is_play_arr).sum()),
        "n_within_liked_artists": len(veto_in_art_idx),
        "sweep": sweep,
        "delta_veto_skip_auc": round(best_s["veto_skip_auc"] - base_s["veto_skip_auc"], 5),
        "delta_veto_in_art_auc": round(best_s["veto_in_art_auc"] - base_s["veto_in_art_auc"], 5),
    }


# ---------------------------------------------------------------------------
# 4. Catppuccin Mocha 1,000-User Leaderboard Chart (`bench_1k_p6g_leaderboard.png`)
# ---------------------------------------------------------------------------


def make_1k_p6g_leaderboard_chart(
    results_1k_ref: dict,
    results_p6g: dict,
    out_png: str | Path,
) -> Path:
    """Render pixel-clean 2x3 Catppuccin Mocha 1,000-user leaderboard chart including Phase 6g."""
    m_ref = results_1k_ref["models_1k"]
    m_6g = results_p6g["models_1k"]

    def _g(d: dict, *keys: str) -> float:
        cur: Any = d
        for k in keys:
            cur = cur[k]
        return float(cur["mean"] if isinstance(cur, dict) and "mean" in cur else cur)

    def _row(src: dict, key: str, short: str, color: str, highlight: bool = False) -> dict:
        m = src[key]
        return {
            "short": short,
            "color": color,
            "highlight": highlight,
            "cold": _g(m, "cold_unseen_artist", "ndcg@20"),
            "sticky": _g(m, "sticky_p3", "ndcg@20"),
            "ips": _g(m, "ips_cold", "ndcg@20"),
            "cold_auc": _g(m, "cold_unseen_artist", "roc_auc"),
            "cold_ap": _g(m, "cold_unseen_artist", "pr_auc"),
            "r6": _g(m, "zero_play_r6", "ndcg@20"),
        }

    # Pick promoted Phase 6g flagship & peak keys
    k_flag = results_p6g["promoted_models"]["flagship_cap2_key"]
    k_peak = results_p6g["promoted_models"]["peak_key"]

    rows = [
        _row(m_ref, "deezer_radio", "Deezer", MOCHA["overlay1"]),
        _row(m_ref, "ytm_radio", "YTM Radio", MOCHA["sky"]),
        _row(m_ref, "tidal_v2", "Tidal v2", MOCHA["yellow"]),
        _row(m_ref, "pure_audio", "Pure Audio", MOCHA["teal"]),
        _row(m_ref, "ease_r", "EASE^R (40k CF)", MOCHA["peach"]),
        _row(m_ref, "p6f_clap2_flagship_cap2", "p6f+CLAP2 (cap=2)", MOCHA["mauve"]),
        _row(m_ref, "p6f_clap2_peak", "p6f+CLAP2 (Peak)", MOCHA["pink"]),
        _row(m_6g, k_flag, "Phase 6g (cap=2)", MOCHA["blue"], True),
        _row(m_6g, k_peak, "Phase 6g (Peak)", MOCHA["green"], True),
    ]

    W, H = 1660, 1020
    FONT = "Inter, 'DejaVu Sans', 'Liberation Sans', sans-serif"
    MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"

    def _xmax(key: str, lo: float, floor_max: float) -> float:
        mv = max(r[key] for r in rows)
        return max(floor_max, math.ceil((mv * 1.14 - lo) * 20.0) / 20.0 + lo)

    c_max = _xmax("cold", 0.0, 0.22)
    s_max = _xmax("sticky", 0.0, 0.22)
    i_max = _xmax("ips", 0.0, 0.13)
    ap_max = _xmax("cold_ap", 0.0, 0.14)
    r6_max = _xmax("r6", 0.0, 0.42)

    def _ticks(lo: float, hi: float, step: float) -> list[float]:
        out = []
        v = lo
        while v <= hi - 0.35 * step:
            out.append(round(v, 3))
            v += step
        return out

    panels = [
        ("cold", "Cold Unseen-Artist NDCG@20", 0.00, c_max, _ticks(0.0, c_max, 0.05)),
        ("sticky", "Sticky (>=3 Plays) NDCG@20", 0.00, s_max, _ticks(0.0, s_max, 0.05)),
        ("ips", "IPS Popularity-Debiased Cold NDCG@20", 0.00, i_max, _ticks(0.0, i_max, 0.03)),
        ("cold_auc", "Cold Unseen-Artist ROC-AUC", 0.50, 0.96, [0.50, 0.60, 0.70, 0.80, 0.90]),
        ("cold_ap", "Cold Unseen-Artist PR-AUC", 0.00, ap_max, _ticks(0.0, ap_max, 0.03)),
        ("r6", "Strict 0-Play Cold Start (Regime 6)", 0.00, r6_max, _ticks(0.0, r6_max, 0.10)),
    ]

    f_cov = m_6g[k_flag]["diversity_and_catalog"]["catalog_coverage@20_pct"]
    wr_t = results_p6g["win_rates_flagship_cap2_300_commercial"].get("tidal_v2", {})
    wr_nd = (wr_t.get("ndcg@20") or {}).get("win_rate_nontie_pct", 0.0)
    wr_auc = (wr_t.get("roc_auc") or {}).get("win_rate_all_pct", 0.0)

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{MOCHA["base"]}"/>',
        f'<rect x="0" y="0" width="{W}" height="104" fill="{MOCHA["mantle"]}"/>',
        f'<line x1="0" y1="104" x2="{W}" y2="104" stroke="{MOCHA["surface0"]}" stroke-width="1.5"/>',
        (
            f'<text x="36" y="44" fill="{MOCHA["text"]}" font-family="{FONT}" font-size="25" font-weight="700">'
            f'EigenRhythm Phase 6g: 1,000-User Zero-Leakage Frontier Leaderboard</text>'
        ),
        (
            f'<text x="36" y="76" fill="{MOCHA["subtext0"]}" font-family="{FONT}" font-size="13.5">'
            f'1,000 Held-Out Users (10,247 Tracks, 100% Audio-Only Inference)  |  Coverage@20: {f_cov:.1f}%  |  Win Rate vs Tidal v2: {wr_nd:.1f}% NDCG / {wr_auc:.1f}% AUC</text>'
        ),
        (
            f'<rect x="1206" y="28" width="204" height="44" rx="10" fill="{MOCHA["surface0"]}" stroke="{MOCHA["blue"]}" stroke-width="1.5"/>'
            f'<circle cx="1226" cy="50" r="6" fill="{MOCHA["blue"]}"/>'
            f'<text x="1240" y="55" fill="{MOCHA["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Phase 6g (cap=2)</text>'
            f'<rect x="1424" y="28" width="200" height="44" rx="10" fill="{MOCHA["surface0"]}" stroke="{MOCHA["green"]}" stroke-width="1.5"/>'
            f'<circle cx="1444" cy="50" r="6" fill="{MOCHA["green"]}"/>'
            f'<text x="1458" y="55" fill="{MOCHA["text"]}" font-family="{FONT}" font-size="13" font-weight="600">Phase 6g (Peak)</text>'
        ),
    ]

    pad_x, gap_x, gap_y = 36.0, 22.0, 22.0
    card_w = (W - 2 * pad_x - 2 * gap_x) / 3.0
    card_h = 420.0
    top_y = 128.0

    for idx, (metric_key, title, x_min, x_max, ticks) in enumerate(panels):
        col = idx % 3
        row = idx // 3
        cx = pad_x + col * (card_w + gap_x)
        cy = top_y + row * (card_h + gap_y)

        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="14" fill="{MOCHA["mantle"]}" stroke="{MOCHA["surface0"]}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{cx + 18:.1f}" y="{cy + 32:.1f}" fill="{MOCHA["text"]}" '
            f'font-family="{FONT}" font-size="15.5" font-weight="700">{escape(title)}</text>'
        )

        label_w = 148.0
        px0 = cx + 14.0 + label_w
        px1 = cx + card_w - 64.0
        pw = px1 - px0
        py0 = cy + 52.0
        py1 = cy + card_h - 36.0
        ph = py1 - py0
        span = x_max - x_min

        for tv in ticks:
            tx = px0 + ((tv - x_min) / span) * pw
            svg.append(
                f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" '
                f'stroke="{MOCHA["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>'
            )
            svg.append(
                f'<text x="{tx:.1f}" y="{py1 + 19:.1f}" text-anchor="middle" fill="{MOCHA["overlay1"]}" '
                f'font-family="{MONO}" font-size="11">{tv:.2f}</text>'
            )

        n_rows = len(rows)
        slot_h = ph / n_rows
        bar_h = min(20.0, slot_h * 0.62)

        for ri, r in enumerate(rows):
            val = float(r[metric_key])
            by = py0 + ri * slot_h + (slot_h - bar_h) / 2.0
            bw = max(2.0, min((val - x_min) / span, 1.0) * pw)
            mid_y = by + bar_h / 2.0 + 4.0
            fill = r["color"]
            is_hi = r["highlight"]

            lbl_color = MOCHA["text"] if is_hi else MOCHA["subtext1"]
            lbl_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 - 10:.1f}" y="{mid_y:.1f}" text-anchor="end" fill="{lbl_color}" '
                f'font-family="{FONT}" font-size="12" font-weight="{lbl_wt}">{escape(r["short"])}</text>'
            )
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{pw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{MOCHA["surface0"]}" opacity="0.45"/>'
            )
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'rx="5" fill="{fill}" opacity="{"1.0" if is_hi else "0.85"}"/>'
            )
            val_color = fill if is_hi else MOCHA["subtext1"]
            val_wt = "700" if is_hi else "500"
            svg.append(
                f'<text x="{px0 + bw + 6:.1f}" y="{mid_y:.1f}" fill="{val_color}" '
                f'font-family="{MONO}" font-size="11.5" font-weight="{val_wt}">{val:.4f}</text>'
            )

    svg.append("</svg>")
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = out_p.with_suffix(".tmp.svg")
    tmp_svg.write_text("\n".join(svg), encoding="utf-8")
    try:
        subprocess.run(["rsvg-convert", "-w", "2400", "-o", str(out_p), str(tmp_svg)], check=True)
    finally:
        tmp_svg.unlink(missing_ok=True)
    return out_p


# ---------------------------------------------------------------------------
# 5. End-to-End Phase 6g Runner (1,000-User + 258-User + Library.db Check)
# ---------------------------------------------------------------------------


def run_phase6g_benchmark(
    bench_dir: Path,
    *,
    project_root: Path | None = None,
    chart_out_path: Path | None = None,
    n_setrank_train_main: int = 12000,
    n_setrank_train_r6: int = 5000,
    top_k: int = 500,
    run_strict_5fold_audit: bool = True,
    seed: int = 7,
) -> dict:
    """Run full Phase 6g ablation ladder + 1,000-user & 258-user benchmarks -> `results_p6g.json`."""
    t_start = time.time()
    configure_cpu_threads(torch_threads=8, blas_threads=16)

    bdir = Path(bench_dir)
    cache_1k = bdir / "bench_1k_cache"
    p6g_cache = bdir / "p6g_cache"
    p6g_cache.mkdir(parents=True, exist_ok=True)

    ext_npz = bdir / "external_lb_100k.npz"
    train_npz = cache_1k / "ext_lb_train_40k.npz"
    proj_1k_npz = cache_1k / "projectors_1k.npz"
    res_1k_ref_p = bdir / "results_1k_p6.json"
    for req_p in (ext_npz, train_npz, proj_1k_npz, res_1k_ref_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required artifact: {req_p}")

    res_1k_ref = json.loads(res_1k_ref_p.read_text())
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6_indices = np.asarray(pack.held_r6_indices, dtype=np.int64)
    held_r6_set = {int(x) for x in held_r6_indices}
    N = pack.N
    mix_db = pack.dynamics[:, 8]

    # -----------------------------------------------------------------------
    # STEP 1: Verify Zero-Leakage 1,000-User Eval Split & Internal Val Split
    # -----------------------------------------------------------------------
    log.info("=== STEP 1: Verifying Strict Zero-Leakage Splits (1,000 Test / 600 Int-Val / %d SetRank Train) ===", n_setrank_train_main)
    eval_users, eval_orig_ids, _split_summary = sample_stratified_1k_users(ext_npz, held_r6_indices, seed=2026)
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        saved_eval_ids = np.asarray(d["eval_orig_ids"], dtype=np.int64)
        train_user_pop = np.asarray(d["train_user_pop"], dtype=np.int64)
        train_play_sum = np.asarray(d["train_play_sum"], dtype=np.float64)
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    n_train_users = int(train_meta["n_train_track_users"])

    # HARD ZERO-LEAKAGE ASSERTIONS
    assert train_meta["zero_overlap_verified"] is True
    assert int(train_meta["excluded_corpus_users"]) >= 939
    assert np.array_equal(np.sort(eval_orig_ids), np.sort(saved_eval_ids)), "1k eval split mismatch!"
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist())), "LEAKAGE: test user in train_40k!"

    # Stratified 600 internal validation users strictly inside ext_lb_train_40k.npz
    val_users_int, val_local_ids, _val_summary = sample_stratified_1k_users(
        train_npz, held_r6_indices, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100, seed=9001
    )
    val_local_set = {int(x) for x in val_local_ids}

    # Strictly disjoint SetRank training users inside ext_lb_train_40k.npz
    sr_train_users_m, sr_train_ids_m = sample_disjoint_external_users(
        train_npz, arts, n_users=n_setrank_train_main, exclude_local_user_ids=val_local_set, seed=seed + 2027
    )
    sr_train_users_r, _sr_train_ids_r = sample_disjoint_external_users(
        train_npz, arts, n_users=n_setrank_train_r6, exclude_local_user_ids=val_local_set,
        exclude_track_ids=held_r6_set, seed=seed + 3037
    )
    assert set(sr_train_ids_m.tolist()).isdisjoint(val_local_set), "LEAKAGE: SetRank train overlaps internal val!"
    assert set(train_orig_ids[sr_train_ids_m].tolist()).isdisjoint(set(eval_orig_ids.tolist())), "LEAKAGE: SetRank train overlaps 1k test!"
    assert set(train_orig_ids[val_local_ids].tolist()).isdisjoint(set(eval_orig_ids.tolist())), "LEAKAGE: internal val overlaps 1k test!"
    log.info(
        "Zero-leakage verified: 0/1,000 test overlap | 0/%d corpus overlap | val=%d | sr_train_main=%d | sr_train_r6=%d",
        int(train_meta["excluded_corpus_users"]), len(val_users_int), len(sr_train_users_m), len(sr_train_users_r),
    )

    pop_score_tr = train_user_pop.astype(np.float64) + 0.01 * np.log1p(train_play_sum)
    long_tail_mask = pop_score_tr <= float(np.median(pop_score_tr))
    cat_meta, track_genre_probs, _ = load_catalog_meta_and_genres(bdir)
    neutral_emb = np.asarray(pack.mu_mid, dtype=np.float32)
    neutral_emb = neutral_emb / (np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8)
    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)

    user_cluster_dists: list[np.ndarray] = []
    user_genre_dists: list[np.ndarray] = []
    for u in eval_users:
        idxs, w = u["c_train_items"]
        p_cl = np.zeros(K_CLUSTERS, dtype=np.float64)
        for ti, wi in zip(idxs, w):
            p_cl[int(cluster_ids[int(ti)])] += float(wi)
        p_cl /= max(p_cl.sum(), 1e-12)
        user_cluster_dists.append(p_cl)
        w_n = w / (w.sum() + 1e-8)
        p_gn = (track_genre_probs[idxs] * w_n[:, None]).sum(axis=0).astype(np.float64)
        p_gn /= max(p_gn.sum(), 1e-12)
        user_genre_dists.append(p_gn)

    # -----------------------------------------------------------------------
    # STEP 2: Load Whitened Multi-Teacher Audio Views + Cached 1k Projectors + Precisions
    # -----------------------------------------------------------------------
    log.info("=== STEP 2: Loading Multi-Teacher Views, Zero-Leakage 1k Projectors & EB Precisions ===")
    views, _ = build_multiteacher_audio_views(bdir, pack, seed=seed)
    clap2_3 = np.asarray(np.load(bdir / "embeddings_v2" / "clap2_l.npy", mmap_mode="r"), dtype=np.float32)
    clap2_views, _ = whiten_clap2_views(clap2_3, mix_db, seed=seed)
    views.update(clap2_views)

    with np.load(proj_1k_npz, allow_pickle=False) as d:
        cf_c2_main_s = np.asarray(d["cf_c2_main_s"], dtype=np.float32)
        cf_c2_main_m = np.asarray(d["cf_c2_main_m"], dtype=np.float32)
        cf_c2_r6_s = np.asarray(d["cf_c2_r6_s"], dtype=np.float32)
        cf_c2_r6_m = np.asarray(d["cf_c2_r6_m"], dtype=np.float32)
    r_cf_m_s = compute_csls_hubness(cf_c2_main_s, 20)
    r_cf_m_m = compute_csls_hubness(cf_c2_main_m, 20)
    r_cf_r_s = compute_csls_hubness(cf_c2_r6_s, 20)
    r_cf_r_m = compute_csls_hubness(cf_c2_r6_m, 20)

    prec_m_p = p6g_cache / "precs_1k_train40k.npz"
    if prec_m_p.exists():
        with np.load(prec_m_p, allow_pickle=False) as dp:
            precs_main = {k: np.asarray(dp[k], dtype=np.float32) for k in dp.files}
    else:
        precs_main = {
            "cf_s": fit_external_taste_precision(cf_c2_main_s, train_npz, max_users=25000, seed=seed),
            "cf_m": fit_external_taste_precision(cf_c2_main_m, train_npz, max_users=25000, seed=seed),
            "mu_s": fit_external_taste_precision(views["mu_s"], train_npz, max_users=25000, seed=seed),
            "mu_m": fit_external_taste_precision(views["mu_m"], train_npz, max_users=25000, seed=seed),
            "mert_s": fit_external_taste_precision(views["mert_s"], train_npz, max_users=25000, seed=seed),
            "clap2_s": fit_external_taste_precision(views["clap2_s"], train_npz, max_users=25000, seed=seed),
        }
        np.savez_compressed(prec_m_p, **precs_main)

    prec_r_p = p6g_cache / "precs_1k_train40k_r6.npz"
    if prec_r_p.exists():
        with np.load(prec_r_p, allow_pickle=False) as dp:
            precs_r6 = {k: np.asarray(dp[k], dtype=np.float32) for k in dp.files}
    else:
        precs_r6 = {
            "cf_s": fit_external_taste_precision(cf_c2_r6_s, train_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
            "cf_m": fit_external_taste_precision(cf_c2_r6_m, train_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
            "mu_s": fit_external_taste_precision(views["mu_s"], train_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
            "mu_m": fit_external_taste_precision(views["mu_m"], train_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
            "mert_s": fit_external_taste_precision(views["mert_s"], train_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
            "clap2_s": fit_external_taste_precision(views["clap2_s"], train_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        }
        np.savez_compressed(prec_r_p, **precs_r6)

    # -----------------------------------------------------------------------
    # STEP 3: Score Stage-1 Ablation Ladder on 1,000 Eval Users + 600 Internal Val Users
    # -----------------------------------------------------------------------
    log.info("=== STEP 3: Scoring Stage-1 Ablations (Reweight -> Adaptive EB-Ridge -> Depth-Shrunk LOO) ===")
    c_train_items = [u["c_train_items"] for u in eval_users]
    r6_train_items = [u["r6_train_items"] for u in eval_users]
    val_c_items = [u["c_train_items"] for u in val_users_int]
    val_r6_items = [u["r6_train_items"] for u in val_users_int]

    specs_m = make_p6g_stage1_specs(cf_c2_main_s, r_cf_m_s, cf_c2_main_m, r_cf_m_m, views, precs_main)
    specs_r = make_p6g_stage1_specs(cf_c2_r6_s, r_cf_r_s, cf_c2_r6_m, r_cf_r_m, views, precs_r6)

    # 3a. Ablation 1: Reweighted Stage-1 ONLY (fixed eb_mix=0.50, lam=10.0)
    cfg_fixed50 = UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=0.50)
    s1_rew_c = EigenRhythmUnifiedV3(specs_m, cfg_fixed50).score(c_train_items, arts)
    s1_rew_r = EigenRhythmUnifiedV3(specs_r, cfg_fixed50).score(r6_train_items, arts)

    # 3b. Ablation 2 & 3: Reweight + Adaptive EB-Ridge + Depth-Shrunk LOO Artist Coherence
    cfg_p6g = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.55, artist_coherence_tau=2.0)
    u_p6g_m = EigenRhythmUnifiedV3(specs_m, cfg_p6g)
    u_p6g_r = EigenRhythmUnifiedV3(specs_r, cfg_p6g)

    s1_ad_1t_c, s1_ad_ar_c = u_p6g_m.score_components(c_train_items, arts, compute_artist_coherence=True)
    s1_ad_1t_r, s1_ad_ar_r = u_p6g_r.score_components(r6_train_items, arts, compute_artist_coherence=True)
    s1_ad_loo_c = combine_track_and_artist_coherence(s1_ad_1t_c, s1_ad_ar_c, arts, beta=0.55, tau=2.0, scale_preserve=False)
    s1_ad_loo_r = combine_track_and_artist_coherence(s1_ad_1t_r, s1_ad_ar_r, arts, beta=0.55, tau=2.0, scale_preserve=False)

    # Internal val Stage-1 scores (for SetRank early stopping + alpha tuning!)
    val_1t_c, val_ar_c = u_p6g_m.score_components(val_c_items, arts, compute_artist_coherence=True)
    val_1t_r, val_ar_r = u_p6g_r.score_components(val_r6_items, arts, compute_artist_coherence=True)
    val_loo_c = combine_track_and_artist_coherence(val_1t_c, val_ar_c, arts, beta=0.55, tau=2.0, scale_preserve=False)
    val_loo_r = combine_track_and_artist_coherence(val_1t_r, val_ar_r, arts, beta=0.55, tau=2.0, scale_preserve=False)

    # -----------------------------------------------------------------------
    # STEP 4: Top-500 Cross-Candidate SetRankV2 & Top-500 MLP Training (10,000-12,000 Disjoint Users)
    # -----------------------------------------------------------------------
    log.info("=== STEP 4: Building Top-%d SetRank Features & Training SetRankV2 vs Top-%d MLP on %d Disjoint Users ===",
             top_k, top_k, len(sr_train_users_m))
    views_rr_m = {
        "cf_s": cf_c2_main_s, "r_cf_s": r_cf_m_s,
        "cf_m": cf_c2_main_m,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "clap2_s": views["clap2_s"], "r_clap2_s": views["r_clap2_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
    }
    views_rr_r = {**views_rr_m, "cf_s": cf_c2_r6_s, "r_cf_s": r_cf_r_s, "cf_m": cf_c2_r6_m}
    aux_m = precompute_catalog_setrank_aux(views_rr_m, arts)
    aux_r = precompute_catalog_setrank_aux(views_rr_r, arts)

    # Build/load Top-500 training tensors for main & R6 (v2 = Pareto-optimal eb_mix 0.72/0.52 + 12% CSLS)
    tr_main_cache = p6g_cache / f"setrank_tr_v2_main_{n_setrank_train_main}_k{top_k}.npz"
    if tr_main_cache.exists():
        log.info("Loading cached SetRank main train tensors from %s", tr_main_cache.name)
        with np.load(tr_main_cache, allow_pickle=False) as dt:
            X_tr_m = np.asarray(dt["X"], dtype=np.float32)
            Y_tr_m = np.asarray(dt["Y"], dtype=np.float32)
            A_tr_m = np.asarray(dt["A"], dtype=np.int64)
    else:
        X_tr_m, Y_tr_m, A_tr_m = _build_setrank_dataset_chunked(
            sr_train_users_m, views_rr_m, precs_main, arts, cfg_p6g, top_k=top_k, use_art_coh_base=True, chunk_size=1000,
            stage1_model=u_p6g_m,
        )
        np.savez(tr_main_cache, X=X_tr_m.astype(np.float16), Y=Y_tr_m.astype(np.float16), A=A_tr_m.astype(np.int32))

    tr_1t_main_cache = p6g_cache / f"setrank_tr_v2_1t_main_{n_setrank_train_main}_k{top_k}.npz"
    if tr_1t_main_cache.exists():
        with np.load(tr_1t_main_cache, allow_pickle=False) as dt:
            X_tr_1m = np.asarray(dt["X"], dtype=np.float32)
            Y_tr_1m = np.asarray(dt["Y"], dtype=np.float32)
            A_tr_1m = np.asarray(dt["A"], dtype=np.int64)
    else:
        X_tr_1m, Y_tr_1m, A_tr_1m = _build_setrank_dataset_chunked(
            sr_train_users_m, views_rr_m, precs_main, arts, cfg_p6g, top_k=top_k, use_art_coh_base=False, chunk_size=1000,
            stage1_model=u_p6g_m,
        )
        np.savez(tr_1t_main_cache, X=X_tr_1m.astype(np.float16), Y=Y_tr_1m.astype(np.float16), A=A_tr_1m.astype(np.int32))

    tr_r6_cache = p6g_cache / f"setrank_tr_v2_r6_{n_setrank_train_r6}_k{top_k}.npz"
    if tr_r6_cache.exists():
        log.info("Loading cached SetRank R6 train tensors from %s", tr_r6_cache.name)
        with np.load(tr_r6_cache, allow_pickle=False) as dt:
            X_tr_r = np.asarray(dt["X"], dtype=np.float32)
            Y_tr_r = np.asarray(dt["Y"], dtype=np.float32)
            A_tr_r = np.asarray(dt["A"], dtype=np.int64)
    else:
        X_tr_r, Y_tr_r, A_tr_r = _build_setrank_dataset_chunked(
            sr_train_users_r, views_rr_r, precs_r6, arts, cfg_p6g, top_k=top_k, use_art_coh_base=True,
            exclude_track_ids=held_r6_set, chunk_size=1000, stage1_model=u_p6g_r,
        )
        np.savez(tr_r6_cache, X=X_tr_r.astype(np.float16), Y=Y_tr_r.astype(np.float16), A=A_tr_r.astype(np.int32))

    tr_1t_r6_cache = p6g_cache / f"setrank_tr_v2_1t_r6_{n_setrank_train_r6}_k{top_k}.npz"
    if tr_1t_r6_cache.exists():
        with np.load(tr_1t_r6_cache, allow_pickle=False) as dt:
            X_tr_1r = np.asarray(dt["X"], dtype=np.float32)
            Y_tr_1r = np.asarray(dt["Y"], dtype=np.float32)
            A_tr_1r = np.asarray(dt["A"], dtype=np.int64)
    else:
        X_tr_1r, Y_tr_1r, A_tr_1r = _build_setrank_dataset_chunked(
            sr_train_users_r, views_rr_r, precs_r6, arts, cfg_p6g, top_k=top_k, use_art_coh_base=False,
            exclude_track_ids=held_r6_set, chunk_size=1000, stage1_model=u_p6g_r,
        )
        np.savez(tr_1t_r6_cache, X=X_tr_1r.astype(np.float16), Y=Y_tr_1r.astype(np.float16), A=A_tr_1r.astype(np.int32))

    # Build internal validation Top-500 features & labels (for early stopping + alpha tuning!)
    n_art_slots = int(arts.max()) + 1 if len(arts) else 1

    def _precompute_setrank_W(user_items_list, views_dict, precs_dict, v3_cfg_use, *, user_recs=None, rec_boost=0.0):
        return {
            k: fast_ridge_weights_for_view(
                views_dict[k],
                user_items_list,
                arts,
                user_recs=user_recs,
                rec_boost=rec_boost,
                prec_mat=precs_dict.get(k),
                v3_cfg=v3_cfg_use,
            )
            for k in ("cf_s", "cf_m", "mu_s", "mert_s", "clap2_s")
        }

    def _make_user_cands_and_y(users_list, base_c, base_r):
        cc, rc = [], []
        yc = np.zeros((len(users_list), top_k), dtype=np.float32)
        yr = np.zeros((len(users_list), top_k), dtype=np.float32)
        for ui, u in enumerate(users_list):
            seen_a = u["c_seen_artists"]
            if seen_a:
                seen_mask = np.zeros(n_art_slots, dtype=bool)
                for a_id in seen_a:
                    if 0 <= int(a_id) < n_art_slots:
                        seen_mask[int(a_id)] = True
                pool_c = np.flatnonzero(~seen_mask[arts])
            else:
                pool_c = np.arange(len(arts), dtype=np.int64)
            tc = fast_rank_subset(base_c[ui], pool_c, top_k=top_k)
            tr = fast_rank_subset(base_r[ui], held_r6_indices, top_k=top_k)
            cc.append(tc)
            rc.append(tr)
            tp = u["c_test_plays"]
            for ki, tid in enumerate(tc):
                pl = tp.get(int(tid), 0.0)
                if pl > 0.0:
                    yc[ui, ki] = 3.0 if pl >= 3.0 else 1.0
            r6t = u["r6_test_tracks"]
            for ki, tid in enumerate(tr):
                if int(tid) in r6t:
                    yr[ui, ki] = 1.0
        return cc, rc, yc, yr

    val_cc_1, val_rc_1, val_yc_1, val_yr_1 = _make_user_cands_and_y(val_users_int, val_1t_c, val_1t_r)
    val_cc_a, val_rc_a, val_yc_a, val_yr_a = _make_user_cands_and_y(val_users_int, val_loo_c, val_loo_r)

    W_val_c = _precompute_setrank_W(val_c_items, views_rr_m, precs_main, cfg_p6g)
    W_val_r = _precompute_setrank_W(val_r6_items, views_rr_r, precs_r6, cfg_p6g)
    X_val_1c, A_val_1c, _ = build_setrank_features(val_c_items, val_cc_1, val_1t_c, views_rr_m, arts, precs=precs_main, v3_cfg=cfg_p6g, include_artist_features=False, catalog_aux=aux_m, precomputed_W=W_val_c)
    X_val_1r, A_val_1r, _ = build_setrank_features(val_r6_items, val_rc_1, val_1t_r, views_rr_r, arts, precs=precs_r6, v3_cfg=cfg_p6g, include_artist_features=False, catalog_aux=aux_r, precomputed_W=W_val_r)
    X_val_ac, A_val_ac, _ = build_setrank_features(val_c_items, val_cc_a, val_loo_c, views_rr_m, arts, precs=precs_main, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_m, precomputed_W=W_val_c)
    X_val_ar, A_val_ar, _ = build_setrank_features(val_r6_items, val_rc_a, val_loo_r, views_rr_r, arts, precs=precs_r6, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_r, precomputed_W=W_val_r)

    # Train Top-500 MLP baseline on the EXACT same users & features (fair Stage-2 comparator!)
    log.info("Training apples-to-apples Top-%d ListNetRerankerMLP on %d main / %d R6 users...", top_k, len(X_tr_m), len(X_tr_r))
    mlp500_m = train_listnet_mlp_reranker(X_tr_m, Y_tr_m, hidden_dim=64, epochs=14, batch_size=128, seed=seed)
    mlp500_r = train_listnet_mlp_reranker(X_tr_r, Y_tr_r, hidden_dim=64, epochs=14, batch_size=128, seed=seed + 10)

    # Train Top-500 Cross-Candidate SetRankV2 (d_model=64, 4 heads, 2 ISAB layers, ~105K params, calibrated ListNet+LambdaRank+BCE)
    sr_cfg_main = SetRankTrainConfig(
        d_model=64, n_heads=4, n_layers=2, ffn_mult=2, n_inducing=16,
        dropout=0.25, epochs=8, batch_size=64, lr=1.0e-3, weight_decay=0.05,
        listnet_weight=0.45, lambdarank_weight=0.35, bce_weight=0.20, patience=3, seed=seed,
    )
    sr_cfg_1t = SetRankTrainConfig(
        d_model=64, n_heads=4, n_layers=2, ffn_mult=2, n_inducing=16,
        dropout=0.25, epochs=6, batch_size=64, lr=1.0e-3, weight_decay=0.05,
        listnet_weight=0.45, lambdarank_weight=0.35, bce_weight=0.20, patience=3, seed=seed + 1,
    )
    sr_cfg_r6 = SetRankTrainConfig(
        d_model=64, n_heads=4, n_layers=2, ffn_mult=2, n_inducing=16,
        dropout=0.25, epochs=6, batch_size=64, lr=1.0e-3, weight_decay=0.05,
        listnet_weight=0.45, lambdarank_weight=0.35, bce_weight=0.20, patience=3, seed=seed + 10,
    )

    def _load_or_train_sr(ckpt_name: str, Xtr, Ytr, Atr, Xv, Yv, Av, cfg_sr):
        p_pt = p6g_cache / f"{ckpt_name}.pt"
        p_meta = p6g_cache / f"{ckpt_name}.json"
        if p_pt.exists() and p_meta.exists():
            meta = json.loads(p_meta.read_text())
            m = SetRankV2(
                Xtr.shape[2], d_model=cfg_sr.d_model, n_heads=cfg_sr.n_heads,
                n_layers=cfg_sr.n_layers, ffn_mult=cfg_sr.ffn_mult, n_inducing=cfg_sr.n_inducing,
                dropout=cfg_sr.dropout, use_artist_bias=False,
            )
            m.load_state_dict(torch.load(p_pt, map_location="cpu", weights_only=True))
            m.eval()
            log.info("Loaded cached SetRankV2 checkpoint %s (params=%d, best_val=%.4f)", ckpt_name, m.num_parameters(), meta.get("best_val_obj") or 0.0)
            return m, meta
        log.info("Training SetRankV2 [%s] on %d users x Top-%d x %d features...", ckpt_name, len(Xtr), Xtr.shape[1], Xtr.shape[2])
        m, meta = train_setrank_v2(Xtr, Ytr, Atr, X_val=Xv, y_val=Yv, cand_arts_val=Av, use_artist_bias=False, cfg=cfg_sr)
        torch.save(m.state_dict(), p_pt)
        _atomic_write_json(p_meta, meta)
        return m, meta

    F1 = SETRANK_SINGLE_TRACK_FEATURE_COUNT
    sr_art_m, sr_art_m_meta = _load_or_train_sr("setrank_v2b_art_main", X_tr_m, Y_tr_m, A_tr_m, X_val_ac, val_yc_a, A_val_ac, sr_cfg_main)
    sr_1t_m, sr_1t_m_meta = _load_or_train_sr("setrank_v2b_1t_main", X_tr_1m[:, :, :F1], Y_tr_1m, A_tr_1m, X_val_1c, val_yc_1, A_val_1c, sr_cfg_1t)
    sr_art_r, sr_art_r_meta = _load_or_train_sr("setrank_v2b_art_r6", X_tr_r, Y_tr_r, A_tr_r, X_val_ar, val_yr_a, A_val_ar, sr_cfg_r6)
    sr_1t_r, sr_1t_r_meta = _load_or_train_sr("setrank_v2b_1t_r6", X_tr_1r[:, :, :F1], Y_tr_1r, A_tr_1r, X_val_1r, val_yr_1, A_val_1r, sr_cfg_r6)

    # Tune splicing alphas strictly on the 600 internal validation users!
    alpha_sr_am, _ = _tune_splice_alpha_internal(val_loo_c, val_cc_a, predict_setrank_v2(sr_art_m, X_val_ac, cand_arts=A_val_ac), val_users_int, arts, max_per_artist=2)
    alpha_sr_1m, _ = _tune_splice_alpha_internal(val_1t_c, val_cc_1, predict_setrank_v2(sr_1t_m, X_val_1c, cand_arts=A_val_1c), val_users_int, arts, max_per_artist=None)
    alpha_sr_ar, _ = _tune_splice_alpha_internal(val_loo_r, val_rc_a, predict_setrank_v2(sr_art_r, X_val_ar, cand_arts=A_val_ar), val_users_int, arts, is_r6=True, held_r6_indices=held_r6_indices, max_per_artist=2)
    alpha_sr_1r, _ = _tune_splice_alpha_internal(val_1t_r, val_rc_1, predict_setrank_v2(sr_1t_r, X_val_1r, cand_arts=A_val_1r), val_users_int, arts, is_r6=True, held_r6_indices=held_r6_indices, max_per_artist=None)
    alpha_mlp_am, _ = _tune_splice_alpha_internal(val_loo_c, val_cc_a, predict_listnet_reranker(mlp500_m, X_val_ac), val_users_int, arts, max_per_artist=2)
    alpha_mlp_ar, _ = _tune_splice_alpha_internal(val_loo_r, val_rc_a, predict_listnet_reranker(mlp500_r, X_val_ar), val_users_int, arts, is_r6=True, held_r6_indices=held_r6_indices, max_per_artist=2)
    log.info("Internal-val tuned splice alphas: SetRank(art=%.2f, 1t=%.2f, r6_art=%.2f, r6_1t=%.2f) | MLP500(art=%.2f, r6=%.2f)",
             alpha_sr_am, alpha_sr_1m, alpha_sr_ar, alpha_sr_1r, alpha_mlp_am, alpha_mlp_ar)

    # -----------------------------------------------------------------------
    # STEP 5: Score All Phase 6g Ablations on 1,000 Held-Out Eval Users
    # -----------------------------------------------------------------------
    log.info("=== STEP 5: Evaluating Full Phase 6g Ablation Ladder on 1,000 Held-Out Eval Users ===")
    ev_cc_1, ev_rc_1, _, _ = _make_user_cands_and_y(eval_users, s1_ad_1t_c, s1_ad_1t_r)
    ev_cc_a, ev_rc_a, _, _ = _make_user_cands_and_y(eval_users, s1_ad_loo_c, s1_ad_loo_r)

    W_ev_c = _precompute_setrank_W(c_train_items, views_rr_m, precs_main, cfg_p6g)
    W_ev_r = _precompute_setrank_W(r6_train_items, views_rr_r, precs_r6, cfg_p6g)
    X_ev_1c, A_ev_1c, _ = build_setrank_features(c_train_items, ev_cc_1, s1_ad_1t_c, views_rr_m, arts, precs=precs_main, v3_cfg=cfg_p6g, include_artist_features=False, catalog_aux=aux_m, precomputed_W=W_ev_c)
    X_ev_1r, A_ev_1r, _ = build_setrank_features(r6_train_items, ev_rc_1, s1_ad_1t_r, views_rr_r, arts, precs=precs_r6, v3_cfg=cfg_p6g, include_artist_features=False, catalog_aux=aux_r, precomputed_W=W_ev_r)
    X_ev_ac, A_ev_ac, _ = build_setrank_features(c_train_items, ev_cc_a, s1_ad_loo_c, views_rr_m, arts, precs=precs_main, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_m, precomputed_W=W_ev_c)
    X_ev_ar, A_ev_ar, _ = build_setrank_features(r6_train_items, ev_rc_a, s1_ad_loo_r, views_rr_r, arts, precs=precs_r6, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_r, precomputed_W=W_ev_r)

    # Top-500 MLP baseline on upgraded Stage-1
    s2_mlp_c = splice_top_k_scores(s1_ad_loo_c, ev_cc_a, predict_listnet_reranker(mlp500_m, X_ev_ac), alpha=alpha_mlp_am)
    s2_mlp_r = splice_top_k_scores(s1_ad_loo_r, ev_rc_a, predict_listnet_reranker(mlp500_r, X_ev_ar), alpha=alpha_mlp_ar)

    # Top-500 Cross-Candidate SetRankV2
    s2_sr_1t_c = splice_top_k_scores(s1_ad_1t_c, ev_cc_1, predict_setrank_v2(sr_1t_m, X_ev_1c, cand_arts=A_ev_1c), alpha=alpha_sr_1m)
    s2_sr_1t_r = splice_top_k_scores(s1_ad_1t_r, ev_rc_1, predict_setrank_v2(sr_1t_r, X_ev_1r, cand_arts=A_ev_1r), alpha=alpha_sr_1r)
    s2_sr_art_c = splice_top_k_scores(s1_ad_loo_c, ev_cc_a, predict_setrank_v2(sr_art_m, X_ev_ac, cand_arts=A_ev_ac), alpha=alpha_sr_am)
    s2_sr_art_r = splice_top_k_scores(s1_ad_loo_r, ev_rc_a, predict_setrank_v2(sr_art_r, X_ev_ar, cand_arts=A_ev_ar), alpha=alpha_sr_ar)

    scores_cold_6g: dict[str, np.ndarray] = {
        "p6g_a1_s1_reweight_1track": s1_rew_c,
        "p6g_a2_s1_adaptive_1track": s1_ad_1t_c,
        "p6g_a3_s1_adaptive_loo_cap2": s1_ad_loo_c,
        "p6g_a3_s1_adaptive_loo_peak": s1_ad_loo_c,
        "p6g_a4_s2_mlp500_cap2": s2_mlp_c,
        "p6g_a4_s2_mlp500_peak": s2_mlp_c,
        "p6g_1track_setrank": s2_sr_1t_c,
        "p6g_setrank_maxdiv_cap1": s2_sr_art_c,
        "p6g_setrank_flagship_cap2": s2_sr_art_c,
        "p6g_setrank_peak": s2_sr_art_c,
    }
    scores_r6_6g: dict[str, np.ndarray] = {
        "p6g_a1_s1_reweight_1track": s1_rew_r,
        "p6g_a2_s1_adaptive_1track": s1_ad_1t_r,
        "p6g_a3_s1_adaptive_loo_cap2": s1_ad_loo_r,
        "p6g_a3_s1_adaptive_loo_peak": s1_ad_loo_r,
        "p6g_a4_s2_mlp500_cap2": s2_mlp_r,
        "p6g_a4_s2_mlp500_peak": s2_mlp_r,
        "p6g_1track_setrank": s2_sr_1t_r,
        "p6g_setrank_maxdiv_cap1": s2_sr_art_r,
        "p6g_setrank_flagship_cap2": s2_sr_art_r,
        "p6g_setrank_peak": s2_sr_art_r,
    }
    caps_6g: dict[str, int | None] = {
        "p6g_a1_s1_reweight_1track": None,
        "p6g_a2_s1_adaptive_1track": None,
        "p6g_a3_s1_adaptive_loo_cap2": 2,
        "p6g_a3_s1_adaptive_loo_peak": None,
        "p6g_a4_s2_mlp500_cap2": 2,
        "p6g_a4_s2_mlp500_peak": None,
        "p6g_1track_setrank": None,
        "p6g_setrank_maxdiv_cap1": 1,
        "p6g_setrank_flagship_cap2": 2,
        "p6g_setrank_peak": None,
    }

    models_1k: dict[str, dict] = {}
    pu_1k: dict[str, dict[str, np.ndarray]] = {}
    for mname, cap in caps_6g.items():
        summary, pu = evaluate_model_1k(
            eval_users, scores_cold_6g[mname], scores_r6_6g[mname],
            track_artist_id=arts, neutral_emb=neutral_emb,
            train_user_pop=train_user_pop, train_play_sum=train_play_sum, n_train_users=n_train_users,
            long_tail_mask=long_tail_mask, held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids, user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs, user_genre_dists=user_genre_dists,
            max_per_artist=cap, tiebreak_zeros=False, n_boot=1000, seed=seed,
        )
        models_1k[mname] = summary
        pu_1k[mname] = pu
        cd = summary["cold_unseen_artist"]
        div = summary["diversity_and_catalog"]
        r6v = summary["zero_play_r6"]["ndcg@20"]["mean"]
        log.info(
            "  1K %-30s | cold=%.4f auc=%.4f ap=%.4f mrr=%.4f | h20=%.3f r50=%.4f | stk=%.4f ips=%.4f lt=%.4f r6=%.4f | ua=%.2f ild=%.4f cov=%.1f%% gini=%.3f",
            mname, cd["ndcg@20"]["mean"], cd["roc_auc"]["mean"], cd["pr_auc"]["mean"], cd["mrr"]["mean"],
            cd["hit@20"]["mean"], cd["recall@50"]["mean"],
            summary["sticky_p3"]["ndcg@20"]["mean"], summary["ips_cold"]["ndcg@20"]["mean"],
            summary["long_tail"]["ndcg@20"]["mean"], r6v,
            div["unique_artists@20"]["mean"], div["ild@20"]["mean"],
            div["catalog_coverage@20_pct"], div["gini@20"],
        )

    # Determine promote/kill for SetRankV2 vs Top-500 MLP (and vs old p6f+CLAP2 Top-200 MLP 0.1440 / 0.1681!)
    def _kmetrics(d: dict) -> dict[str, float]:
        return {
            "cold": float(d["cold_unseen_artist"]["ndcg@20"]["mean"]),
            "auc": float(d["cold_unseen_artist"]["roc_auc"]["mean"]),
            "ap": float(d["cold_unseen_artist"]["pr_auc"]["mean"]),
            "stk": float(d["sticky_p3"]["ndcg@20"]["mean"]),
            "ips": float(d["ips_cold"]["ndcg@20"]["mean"]),
            "lt": float(d["long_tail"]["ndcg@20"]["mean"]),
            "r6": float(d["zero_play_r6"]["ndcg@20"]["mean"]),
            "ua": float(d["diversity_and_catalog"]["unique_artists@20"]["mean"]),
            "ild": float(d["diversity_and_catalog"]["ild@20"]["mean"]),
        }

    m_sr_f = _kmetrics(models_1k["p6g_setrank_flagship_cap2"])
    m_sr_p = _kmetrics(models_1k["p6g_setrank_peak"])
    m_mlp_f = _kmetrics(models_1k["p6g_a4_s2_mlp500_cap2"])
    m_mlp_p = _kmetrics(models_1k["p6g_a4_s2_mlp500_peak"])
    m_old_f = _kmetrics(res_1k_ref["models_1k"]["p6f_clap2_flagship_cap2"])
    m_old_p = _kmetrics(res_1k_ref["models_1k"]["p6f_clap2_peak"])

    tol = -0.0010
    sr_beats_old = (
        m_sr_f["cold"] > m_old_f["cold"] + 0.0020
        and m_sr_p["cold"] > m_old_p["cold"] + 0.0020
        and m_sr_f["stk"] >= m_old_f["stk"] + tol
        and m_sr_f["ips"] >= m_old_f["ips"] + tol
        and m_sr_f["ap"] >= m_old_f["ap"] + tol
        and m_sr_f["r6"] >= m_old_f["r6"] + tol
    )
    sr_beats_mlp500 = (
        (m_sr_f["cold"] >= m_mlp_f["cold"] - 0.0005)
        and (m_sr_p["cold"] >= m_mlp_p["cold"] - 0.0005)
        and ((m_sr_f["cold"] > m_mlp_f["cold"]) or (m_sr_p["cold"] > m_mlp_p["cold"]) or (m_sr_f["ap"] > m_mlp_f["ap"]))
    )
    promote_setrank = bool(sr_beats_old and sr_beats_mlp500)
    promoted_flag_key = "p6g_setrank_flagship_cap2" if promote_setrank else "p6g_a4_s2_mlp500_cap2"
    promoted_peak_key = "p6g_setrank_peak" if promote_setrank else "p6g_a4_s2_mlp500_peak"

    # Commercial APIs (strictly from cached overlays, zero network needed!) for 300-user win rates
    sub300_idx = select_stratified_commercial_subset(eval_users, n_per_tier=100)
    dz_cache, ytm_cache, tidal_cache, _ = supplement_commercial_caches_for_subset(
        bdir, cache_1k, eval_users, sub300_idx, cat_meta, top_k_seeds=5, max_wall_seconds=1.0, fetch_missing=False
    )
    ytm_matcher = CatalogMatcher(cat_meta)
    tidal_matcher = CatalogMatcher(cat_meta, isrc_by_track_id=tidal_cache.get("isrc_by_track_id") or {})
    comm_scores: dict[str, np.ndarray] = {k: np.zeros((len(eval_users), N), dtype=np.float32) for k in ("deezer_radio", "ytm_radio", "ytm_radio_plus_related", "tidal_v2")}
    for ui, u in enumerate(eval_users):
        wt_c = {int(i): float(w) for i, w in zip(*u["c_train_items"])}
        for ti, s in map_deezer_scores(wt_c, cat_meta, dz_cache).items():
            comm_scores["deezer_radio"][ui, ti] = s
        for ti, s in map_ytm_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_scores["ytm_radio"][ui, ti] = s
        for ti, s in map_ytm_plus_related_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_scores["ytm_radio_plus_related"][ui, ti] = s
        for ti, s in map_tidal_scores(wt_c, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            comm_scores["tidal_v2"][ui, ti] = s

    pu_comm: dict[str, dict[str, np.ndarray]] = {}
    for ck, c_mat in comm_scores.items():
        _, pu_c = evaluate_model_1k(
            eval_users, c_mat, None,
            track_artist_id=arts, neutral_emb=neutral_emb,
            train_user_pop=train_user_pop, train_play_sum=train_play_sum, n_train_users=n_train_users,
            long_tail_mask=long_tail_mask, held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids, user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs, user_genre_dists=user_genre_dists,
            max_per_artist=None, tiebreak_zeros=True, n_boot=200, seed=seed,
        )
        pu_comm[ck] = pu_c

    models_300_comm: dict[str, dict] = {}
    for mname, cap in (
        ("p6g_1track_setrank", None),
        (promoted_flag_key, 2),
        ("p6g_setrank_maxdiv_cap1", 1),
        (promoted_peak_key, None),
    ):
        s300, _ = evaluate_model_1k(
            eval_users, scores_cold_6g[mname], scores_r6_6g[mname],
            track_artist_id=arts, neutral_emb=neutral_emb,
            train_user_pop=train_user_pop, train_play_sum=train_play_sum, n_train_users=n_train_users,
            long_tail_mask=long_tail_mask, held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids, user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs, user_genre_dists=user_genre_dists,
            max_per_artist=cap, tiebreak_zeros=False, subset_indices=sub300_idx, n_boot=1000, seed=seed,
        )
        models_300_comm[mname] = s300

    wr_flag_300 = {
        ck: compute_win_rates(pu_1k[promoted_flag_key], pu_comm[ck], subset_indices=sub300_idx, n_boot=1000, seed=seed)
        for ck in ("tidal_v2", "ytm_radio", "ytm_radio_plus_related", "deezer_radio")
    }
    wr_peak_300 = {
        ck: compute_win_rates(pu_1k[promoted_peak_key], pu_comm[ck], subset_indices=sub300_idx, n_boot=1000, seed=seed)
        for ck in ("tidal_v2", "ytm_radio", "ytm_radio_plus_related", "deezer_radio")
    }

    # Headroom decomposition (Stage-1 vs Stage-2 on Top-200 AND Top-500!) + 4-bucket & 6-genre slices
    headroom_6g, headroom_pu = compute_stage1_stage2_headroom(
        eval_users, s1_ad_1t_c, s1_ad_loo_c, s2_sr_1t_c, scores_cold_6g[promoted_flag_key], arts, n_boot=1000, seed=seed
    )
    traits = compute_user_traits(eval_users, views["mu_s"], train_user_pop, arts, track_genre_probs)

    def _slice_6g(mask: np.ndarray) -> dict:
        idx = np.where(mask)[0]
        row: dict[str, Any] = {"n_users": len(idx)}
        for mk in ("p6g_a1_s1_reweight_1track", "p6g_a2_s1_adaptive_1track", "p6g_a3_s1_adaptive_loo_cap2", promoted_flag_key, promoted_peak_key, "p6g_1track_setrank"):
            pu = pu_1k[mk]
            row[mk] = {
                m: round(float(pu[m][idx][np.isfinite(pu[m][idx])].mean()), 5)
                for m in ("ndcg@20", "roc_auc", "pr_auc", "ips_cold_ndcg@20", "sticky_ndcg@20", "recall@50")
            }
        row["stage1_recall@200"] = round(float(headroom_pu["stage1_coh_recall@200"][idx].mean()), 5)
        return row

    hl = traits["hist_len"]
    slices_1k = {
        "by_history_length": {
            "25-40": _slice_6g((hl >= 25) & (hl <= 40)),
            "41-90": _slice_6g((hl >= 41) & (hl <= 90)),
            "91-200": _slice_6g((hl >= 91) & (hl <= 200)),
            "201+": _slice_6g(hl >= 201),
        },
        "by_macro_genre": {
            gname: _slice_6g(traits["dom_genre_id"] == gid)
            for gid, gname in enumerate(MACRO_GENRES)
            if (traits["dom_genre_id"] == gid).any()
        },
    }

    # -----------------------------------------------------------------------
    # STEP 6: Canonical 258-User `bench_p6` Evaluation (incl. overall_chrono > 0.3946 & 5-Fold Audit!)
    # -----------------------------------------------------------------------
    log.info("=== STEP 6: Evaluating Phase 6g on Canonical 258-User `bench_p6` Ruler ===")
    data_258 = load_p6b_corpus_readonly(bdir)
    users_258 = data_258["users"]
    U258 = pack.U
    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users_258]
    sess_cases = [
        make_session_samples(u.listens, t_splits[i].cutoff_ts, arts, max_len=12, session_gap_s=1800)
        for i, u in enumerate(users_258)
    ]
    user_cluster_dists_258: list[np.ndarray] = []
    for ui in range(U258):
        p = np.zeros(K_CLUSTERS, dtype=np.float64)
        for _, idx in t_splits[ui].train_events:
            p[int(cluster_ids[idx])] += 1.0
        p /= max(p.sum(), 1.0)
        user_cluster_dists_258.append(p)

    # Load full-42k CLAP2 projector (`p6f_probes_clap2_cf.npz`, 0/939 corpus overlap!) for canonical 258-user bench
    with np.load(bdir / "p6f_probes_clap2_cf.npz", allow_pickle=False) as d258:
        cf258_m_s = np.asarray(d258["cf_main_s"], dtype=np.float32)
        cf258_m_m = np.asarray(d258["cf_main_m"], dtype=np.float32)
        cf258_r_s = np.asarray(d258["cf_r6_s"], dtype=np.float32)
        cf258_r_m = np.asarray(d258["cf_r6_m"], dtype=np.float32)
        r_cf258_m_s = np.asarray(d258["r_cf_main_s"], dtype=np.float32)
        r_cf258_m_m = np.asarray(d258["r_cf_main_m"], dtype=np.float32)
        r_cf258_r_s = np.asarray(d258["r_cf_r6_s"], dtype=np.float32)
        r_cf258_r_m = np.asarray(d258["r_cf_r6_m"], dtype=np.float32)

    precs258_m = {
        **precs_main,
        "cf_s": fit_external_taste_precision(cf258_m_s, ext_npz, max_users=25000, seed=seed),
        "cf_m": fit_external_taste_precision(cf258_m_m, ext_npz, max_users=25000, seed=seed),
    }
    precs258_r = {
        **precs_r6,
        "cf_s": fit_external_taste_precision(cf258_r_s, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "cf_m": fit_external_taste_precision(cf258_r_m, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
    }

    specs258_m = make_p6g_stage1_specs(cf258_m_s, r_cf258_m_s, cf258_m_m, r_cf258_m_m, views, precs258_m)
    specs258_r = make_p6g_stage1_specs(cf258_r_s, r_cf258_r_s, cf258_r_m, r_cf258_r_m, views, precs258_r)
    cfg258_t = make_p6g_v3_config(rec_boost=0.45, artist_coherence_beta=0.55, artist_coherence_tau=2.0)
    cfg258_r = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.55, artist_coherence_tau=2.0)
    u258_m = EigenRhythmUnifiedV3(specs258_m, cfg258_t)
    u258_r = EigenRhythmUnifiedV3(specs258_r, cfg258_r)
    sess_emb_6g = u258_m.build_session_embedding()

    s258_1t_t, s258_ar_t = u258_m.score_components(pack.t_train_items, arts, user_recs=pack.t_train_rec, compute_artist_coherence=True)
    s258_1t_c, s258_ar_c = u258_m.score_components(pack.c_train_items, arts, user_recs=pack.c_train_rec, compute_artist_coherence=True)
    s258_1t_r, s258_ar_r = u258_r.score_components(pack.r6_train_items, arts, compute_artist_coherence=True)
    s258_loo_t = combine_track_and_artist_coherence(s258_1t_t, s258_ar_t, arts, beta=0.55, tau=2.0, scale_preserve=False)
    s258_loo_c = combine_track_and_artist_coherence(s258_1t_c, s258_ar_c, arts, beta=0.55, tau=2.0, scale_preserve=False)
    s258_loo_r = combine_track_and_artist_coherence(s258_1t_r, s258_ar_r, arts, beta=0.55, tau=2.0, scale_preserve=False)

    # Tune known_artist_boost & known_track_boost strictly on internal pre-cutoff temporal validation!
    val_it_258, val_rec_258, _val_tgts_258, _ = _build_internal_val_split(t_splits)
    val_ov_tgts_258 = [
        {idx for _, idx in t_splits[ui].train_events[int(len(t_splits[ui].train_events) * 0.80) :]}
        for ui in range(U258)
    ]
    v258_tr, v258_ar = u258_m.score_components(val_it_258, arts, user_recs=val_rec_258, compute_artist_coherence=True)
    v258_base = combine_track_and_artist_coherence(v258_tr, v258_ar, arts, beta=0.55, tau=2.0, scale_preserve=False)
    v258_ka = compute_known_artist_log_plays(val_it_258, arts)
    v258_kt = compute_known_track_log_plays(val_it_258, N, user_recs=val_rec_258, rec_boost=0.45)
    all_idx = np.arange(N, dtype=np.int64)
    best_ka, best_kt, best_ov_val = 0.50, 3.50, -1.0
    for ka_g in (0.25, 0.50, 0.75):
        for kt_g in (2.0, 3.0, 3.5, 4.5):
            sc_v = v258_base + ka_g * v258_ka + kt_g * v258_kt
            nds = [
                rank_metrics_from_top(fast_rank_subset(sc_v[ui], all_idx, top_k=20), val_ov_tgts_258[ui], k_ndcg=20, k_rec=20)["ndcg"]
                for ui in range(U258) if val_ov_tgts_258[ui]
            ]
            mv = float(np.mean(nds)) if nds else 0.0
            if mv > best_ov_val:
                best_ov_val, best_ka, best_kt = mv, ka_g, kt_g
    log.info("Internal pre-cutoff temporal val tuned full-radio affinity: known_artist_boost=%.2f, known_track_boost=%.2f (val_ov=%.4f)",
             best_ka, best_kt, best_ov_val)

    # Apply trained SetRankV2 (trained strictly on 0/939-corpus external LB users!) to 258-user candidates
    views258_rr_m = {**views_rr_m, "cf_s": cf258_m_s, "r_cf_s": r_cf258_m_s, "cf_m": cf258_m_m}
    views258_rr_r = {**views_rr_m, "cf_s": cf258_r_s, "r_cf_s": r_cf258_r_s, "cf_m": cf258_r_m}
    aux258_m = precompute_catalog_setrank_aux(views258_rr_m, arts)
    aux258_r = precompute_catalog_setrank_aux(views258_rr_r, arts)

    def _build_258_cands(bt, bc, br):
        tc, cc, rc = [], [], []
        for ui in range(U258):
            uh = np.ones(N, dtype=bool)
            if pack.t_train_set[ui]:
                uh[list(pack.t_train_set[ui])] = False
            tc.append(fast_rank_subset(bt[ui], np.flatnonzero(uh), top_k=top_k))
            seen_a = pack.c_seen_artists[ui]
            if seen_a:
                seen_mask = np.zeros(n_art_slots, dtype=bool)
                for a_id in seen_a:
                    if 0 <= int(a_id) < n_art_slots:
                        seen_mask[int(a_id)] = True
                pool_c = np.flatnonzero(~seen_mask[arts])
            else:
                pool_c = np.arange(N, dtype=np.int64)
            cc.append(fast_rank_subset(bc[ui], pool_c, top_k=top_k))
            rc.append(fast_rank_subset(br[ui], held_r6_indices, top_k=top_k))
        return tc, cc, rc

    tc258_1, cc258_1, rc258_1 = _build_258_cands(s258_1t_t, s258_1t_c, s258_1t_r)
    tc258_a, cc258_a, rc258_a = _build_258_cands(s258_loo_t, s258_loo_c, s258_loo_r)

    W258_t = _precompute_setrank_W(pack.t_train_items, views258_rr_m, precs258_m, cfg258_t, user_recs=pack.t_train_rec, rec_boost=0.45)
    W258_c = _precompute_setrank_W(pack.c_train_items, views258_rr_m, precs258_m, cfg258_t, user_recs=pack.c_train_rec, rec_boost=0.45)
    W258_r = _precompute_setrank_W(pack.r6_train_items, views258_rr_r, precs258_r, cfg258_r)
    X258_t1, _, _ = build_setrank_features(pack.t_train_items, tc258_1, s258_1t_t, views258_rr_m, arts, user_recs=pack.t_train_rec, rec_boost=0.45, precs=precs258_m, v3_cfg=cfg258_t, include_artist_features=False, catalog_aux=aux258_m, precomputed_W=W258_t)
    X258_c1, _, _ = build_setrank_features(pack.c_train_items, cc258_1, s258_1t_c, views258_rr_m, arts, user_recs=pack.c_train_rec, rec_boost=0.45, precs=precs258_m, v3_cfg=cfg258_t, include_artist_features=False, catalog_aux=aux258_m, precomputed_W=W258_c)
    X258_r1, _, _ = build_setrank_features(pack.r6_train_items, rc258_1, s258_1t_r, views258_rr_r, arts, precs=precs258_r, v3_cfg=cfg258_r, include_artist_features=False, catalog_aux=aux258_r, precomputed_W=W258_r)

    X258_ta, _, _ = build_setrank_features(pack.t_train_items, tc258_a, s258_loo_t, views258_rr_m, arts, user_recs=pack.t_train_rec, rec_boost=0.45, precs=precs258_m, v3_cfg=cfg258_t, include_artist_features=True, catalog_aux=aux258_m, precomputed_W=W258_t)
    X258_ca, _, _ = build_setrank_features(pack.c_train_items, cc258_a, s258_loo_c, views258_rr_m, arts, user_recs=pack.c_train_rec, rec_boost=0.45, precs=precs258_m, v3_cfg=cfg258_t, include_artist_features=True, catalog_aux=aux258_m, precomputed_W=W258_c)
    X258_ra, _, _ = build_setrank_features(pack.r6_train_items, rc258_a, s258_loo_r, views258_rr_r, arts, precs=precs258_r, v3_cfg=cfg258_r, include_artist_features=True, catalog_aux=aux258_r, precomputed_W=W258_r)

    sr258_1t_t = splice_top_k_scores(s258_1t_t, tc258_1, predict_setrank_v2(sr_1t_m, X258_t1), alpha=alpha_sr_1m)
    sr258_1t_c = splice_top_k_scores(s258_1t_c, cc258_1, predict_setrank_v2(sr_1t_m, X258_c1), alpha=alpha_sr_1m)
    sr258_1t_r = splice_top_k_scores(s258_1t_r, rc258_1, predict_setrank_v2(sr_1t_r, X258_r1), alpha=alpha_sr_1r)

    pred_ta = predict_setrank_v2(sr_art_m, X258_ta) if promote_setrank else predict_listnet_reranker(mlp500_m, X258_ta)
    pred_ca = predict_setrank_v2(sr_art_m, X258_ca) if promote_setrank else predict_listnet_reranker(mlp500_m, X258_ca)
    pred_ra = predict_setrank_v2(sr_art_r, X258_ra) if promote_setrank else predict_listnet_reranker(mlp500_r, X258_ra)
    a_m258 = alpha_sr_am if promote_setrank else alpha_mlp_am
    a_r258 = alpha_sr_ar if promote_setrank else alpha_mlp_ar
    sr258_art_t = splice_top_k_scores(s258_loo_t, tc258_a, pred_ta, alpha=a_m258)
    sr258_art_c = splice_top_k_scores(s258_loo_c, cc258_a, pred_ca, alpha=a_m258)
    sr258_art_r = splice_top_k_scores(s258_loo_r, rc258_a, pred_ra, alpha=a_r258)

    # Full-radio mode (+known_artist_boost + known_track_boost) -> verify EXACT 0.0 delta on unseen artists!
    ka258_t = compute_known_artist_log_plays(pack.t_train_items, arts)
    kt258_t = compute_known_track_log_plays(pack.t_train_items, N, user_recs=pack.t_train_rec, rec_boost=0.45)
    ka258_c = compute_known_artist_log_plays(pack.c_train_items, arts)
    kt258_c = compute_known_track_log_plays(pack.c_train_items, N, user_recs=pack.c_train_rec, rec_boost=0.45)

    sr258_radio_t = (sr258_art_t + best_ka * ka258_t + best_kt * kt258_t).astype(np.float32)
    sr258_radio_c = (sr258_art_c + best_ka * ka258_c + best_kt * kt258_c).astype(np.float32)
    for ui in range(U258):
        seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
        unseen_m = ~np.isin(arts, seen_arr)
        assert np.array_equal(sr258_radio_c[ui, unseen_m], sr258_art_c[ui, unseen_m]), "known_artist_boost non-zero on unseen artist!"

    models_258: dict[str, dict] = {}
    session_258: dict[str, dict] = {}
    for mname, st, sc, sr, cap, do_sess in (
        ("p6g_s1_adaptive_1track", s258_1t_t, s258_1t_c, s258_1t_r, None, False),
        ("p6g_s1_adaptive_loo_cap2", s258_loo_t, s258_loo_c, s258_loo_r, 2, False),
        ("p6g_1track_setrank", sr258_1t_t, sr258_1t_c, sr258_1t_r, None, True),
        ("p6g_flagship_cap2_discovery", sr258_art_t, sr258_art_c, sr258_art_r, 2, True),
        ("p6g_flagship_cap2_full_radio", sr258_radio_t, sr258_radio_c, sr258_art_r, 2, True),
        ("p6g_maxdiv_cap1", sr258_art_t, sr258_art_c, sr258_art_r, 1, False),
        ("p6g_peak_discovery", sr258_art_t, sr258_art_c, sr258_art_r, None, False),
        ("p6g_peak_full_radio", sr258_radio_t, sr258_radio_c, sr258_art_r, None, False),
    ):
        res_m, _ = _full_evaluate_model_p6f(
            pack, neutral_emb, cluster_ids, user_cluster_dists_258, users_258,
            temporal_scores=st, cold_scores=sc, r6_scores=sr, max_per_artist=cap, n_boot=500, seed=seed,
        )
        models_258[mname] = res_m
        if do_sess:
            session_258[mname] = _evaluate_session_regime4(sess_cases, arts, st, sess_emb_6g, n_boot=500, seed=seed)
        log.info(
            "  258 %-30s | ov=%.4f new=%.4f lt=%.4f | cold=%.4f/%.4f | stk=%.4f ips=%.4f | r6=%.4f | ua=%.2f ild=%.4f",
            mname,
            res_m["overall_chrono"]["ndcg@20"]["mean"],
            res_m["chrono_new"]["ndcg@20"]["mean"],
            res_m["long_tail_and_diversity"]["long_tail_ndcg@20"]["mean"],
            res_m["cold_unseen_artist"]["ndcg@20"]["mean"],
            res_m["cold_unseen_artist"]["roc_auc"]["mean"],
            res_m["cold_sticky_adoption_p3"]["ndcg@20"]["mean"],
            res_m["cold_ips_debiased"]["ips_ndcg@20"]["mean"],
            res_m["zero_play_cold_start"]["ndcg@20"]["mean"],
            res_m["long_tail_and_diversity"]["unique_artists@20"]["mean"],
            res_m["long_tail_and_diversity"]["ild@20"]["mean"],
        )

    # -----------------------------------------------------------------------
    # STEP 7: Strict 5-Fold 0-Play-Artist Audit on 258 Users
    # -----------------------------------------------------------------------
    strict_5fold: dict = {}
    if run_strict_5fold_audit:
        log.info("=== STEP 7: Running Strict 5-Fold Brand-New 0-Play-Artist Audit (258 Users) ===")
        t_aud = time.time()
        u2f = [int(x) for x in pack.user_folds]
        folds: list[list[int]] = [[] for _ in range(5)]
        for ui, fi in enumerate(u2f):
            folds[fi].append(ui)

        cf_inputs_c2 = [
            views["mu_s"], views["mu_m"], views["mu_st"],
            views["mert_s"], views["mert_m"], views["mert_std"],
            views["clap2_s"], views["clap2_m"], views["clap2_st"],
            views["omar_w"], views["stems_w"], pack.dynamics_w,
        ]
        anchor_c2 = (0, 1, 3, 6)

        f_s1_1t = np.zeros((U258, N), dtype=np.float32)
        f_s1_loo = np.zeros((U258, N), dtype=np.float32)
        f_s2_sr = np.zeros((U258, N), dtype=np.float32)

        sr_cfg_fold = SetRankTrainConfig(
            d_model=64, n_heads=4, n_layers=2, ffn_mult=2, n_inducing=16,
            dropout=0.25, epochs=5, batch_size=64, lr=1.0e-3, weight_decay=0.05,
            listnet_weight=0.45, lambdarank_weight=0.35, bce_weight=0.20, patience=3, seed=seed + 100,
        )

        for fi, f_users in enumerate(folds):
            held_a = {int(arts[tid]) for ui in f_users for tid in pack.c_test_tracks[ui]}
            fold_proj_p = p6g_cache / f"fold5_proj_c2_f{fi}.npz"
            if fold_proj_p.exists():
                with np.load(fold_proj_p, allow_pickle=False) as df:
                    cf_fs = np.asarray(df["cf_fs"], dtype=np.float32)
                    cf_fm = np.asarray(df["cf_fm"], dtype=np.float32)
            else:
                ext_f = build_external_rdlae_fease_cf_pairs_and_svd(
                    ext_npz, exclude_artist_ids=held_a, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
                    top_k_per_track=35, svd_dim=384, seed=seed + 100 + fi,
                )
                _, cf_raw = train_attentive_stats_cf_projector(
                    cf_inputs_c2, ext_f["pairs"], ext_f["weights"], arts,
                    anchor_indices=anchor_c2, svd_target=ext_f["svd_target"], svd_mask=ext_f["svd_mask"],
                    proj_dim=512, steps=900, batch_size=384, lr=1.5e-3, geo_weight=0.30, svd_weight=0.35, noise_std=0.12, seed=seed + 100 + fi,
                )
                cf_fs = pca_whiten_embeddings(cf_raw, eps_ratio=0.005, power=0.5)
                cf_fm = pca_whiten_embeddings(cf_raw, eps_ratio=0.04, power=0.5)
                np.savez_compressed(fold_proj_p, cf_fs=cf_fs.astype(np.float16), cf_fm=cf_fm.astype(np.float16))

            r_fs, r_fm = compute_csls_hubness(cf_fs, 20), compute_csls_hubness(cf_fm, 20)
            precs_f = {
                "cf_s": fit_external_taste_precision(cf_fs, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "cf_m": fit_external_taste_precision(cf_fm, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
            }
            sub_items = [pack.c_train_items[ui] for ui in f_users]
            sub_recs = [pack.c_train_rec[ui] for ui in f_users]
            u_f = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_fs, r_fs, cf_fm, r_fm, views, precs_f), cfg258_t)
            sub_1t, sub_ar = u_f.score_components(sub_items, arts, user_recs=sub_recs, compute_artist_coherence=True)
            sub_loo = combine_track_and_artist_coherence(sub_1t, sub_ar, arts, beta=0.55, tau=2.0, scale_preserve=False)

            vd_f = {**views_rr_m, "cf_s": cf_fs, "r_cf_s": r_fs, "cf_m": cf_fm}
            aux_f = precompute_catalog_setrank_aux(vd_f, arts)
            f_tr_users, _ = sample_disjoint_external_users(ext_npz, arts, n_users=2500, exclude_artist_ids=held_a, seed=seed + 500 + fi)
            Xf_tr, Yf_tr, Af_tr = _build_setrank_dataset_chunked(
                f_tr_users, vd_f, precs_f, arts, cfg_p6g, top_k=top_k, use_art_coh_base=True, exclude_artist_ids=held_a, chunk_size=1000
            )
            if promote_setrank:
                m_f, _ = train_setrank_v2(Xf_tr, Yf_tr, Af_tr, use_artist_bias=False, cfg=sr_cfg_fold)
            else:
                m_f = train_listnet_mlp_reranker(Xf_tr, Yf_tr, epochs=14, seed=seed + 100 + fi)

            fcands = []
            for k_i, ui in enumerate(f_users):
                seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
                fcands.append(fast_rank_subset(sub_loo[k_i], np.where(~np.isin(arts, seen_arr))[0], top_k=top_k))
            Xf_ev, _, _ = build_setrank_features(sub_items, fcands, sub_loo, vd_f, arts, user_recs=sub_recs, rec_boost=0.45, precs=precs_f, v3_cfg=cfg258_t, include_artist_features=True, catalog_aux=aux_f)
            preds_f = predict_setrank_v2(m_f, Xf_ev) if promote_setrank else predict_listnet_reranker(m_f, Xf_ev)
            sub_s2 = splice_top_k_scores(sub_loo, fcands, preds_f, alpha=a_m258)

            for k_i, ui in enumerate(f_users):
                f_s1_1t[ui] = sub_1t[k_i]
                f_s1_loo[ui] = sub_loo[k_i]
                f_s2_sr[ui] = sub_s2[k_i]
            log.info("  strict 5-fold 0-play-artist fold %d/5 done (held_arts=%d)", fi + 1, len(held_a))

        strict_5fold = {
            "wall_seconds": round(time.time() - t_aud, 1),
            "p6g_s1_adaptive_1track": evaluate_scores(pack, cold_scores=f_s1_1t, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "p6g_s1_adaptive_loo_cap2": evaluate_scores(pack, cold_scores=f_s1_loo, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
            "p6g_flagship_cap2": evaluate_scores(pack, cold_scores=f_s2_sr, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
            "p6g_peak": evaluate_scores(pack, cold_scores=f_s2_sr, diversity_emb=neutral_emb, n_boot=500, seed=seed),
        }

    # -----------------------------------------------------------------------
    # STEP 8: Read-Only `data/library.db` Skip-Subspace Veto Check & Verdicts
    # -----------------------------------------------------------------------
    log.info("=== STEP 8: Running Read-Only `data/library.db` Skip-Subspace Veto Check ===")
    proj_root = project_root or Path("/home/q/Development/Projects/music-discovery")
    lib_skip_check = run_readonly_library_skip_subspace_check(proj_root, seed=seed)

    m_s1_old = float(res_1k_ref["models_1k"]["p6f_clap2_stage1_1track"]["cold_unseen_artist"]["ndcg@20"]["mean"])
    m_s1_rew = float(models_1k["p6g_a1_s1_reweight_1track"]["cold_unseen_artist"]["ndcg@20"]["mean"])
    m_s1_ad = float(models_1k["p6g_a2_s1_adaptive_1track"]["cold_unseen_artist"]["ndcg@20"]["mean"])
    m_s1_loo = float(models_1k["p6g_a3_s1_adaptive_loo_peak"]["cold_unseen_artist"]["ndcg@20"]["mean"])
    ov_radio = float(models_258["p6g_flagship_cap2_full_radio"]["overall_chrono"]["ndcg@20"]["mean"])

    verdicts = {
        "upgrade1_stage1_eb_ridge_reweight": {
            "verdict": "PROMOTE" if m_s1_rew > m_s1_old + 0.005 else "KILL",
            "old_stage1_1k_cold": round(m_s1_old, 5),
            "new_stage1_1k_cold": round(m_s1_rew, 5),
            "delta": round(m_s1_rew - m_s1_old, 5),
        },
        "upgrade2_adaptive_eb_and_depth_shrunk_loo": {
            "verdict": "PROMOTE" if (m_s1_ad > m_s1_rew and m_s1_loo > m_s1_ad) else "KILL",
            "adaptive_1track_1k_cold": round(m_s1_ad, 5),
            "depth_shrunk_loo_1k_cold_peak": round(m_s1_loo, 5),
            "delta_adaptive_vs_reweight": round(m_s1_ad - m_s1_rew, 5),
            "delta_loo_vs_adaptive": round(m_s1_loo - m_s1_ad, 5),
        },
        "upgrade3_top500_setrank_v2": {
            "verdict": "PROMOTE" if promote_setrank else "KILL",
            "setrank_flagship_cap2_1k": m_sr_f,
            "setrank_peak_1k": m_sr_p,
            "mlp500_flagship_cap2_1k": m_mlp_f,
            "mlp500_peak_1k": m_mlp_p,
            "p6f_clap2_old_flagship_cap2_1k": m_old_f,
            "p6f_clap2_old_peak_1k": m_old_p,
            "delta_vs_old_flagship_cold": round(m_sr_f["cold"] - m_old_f["cold"], 5),
            "delta_vs_old_peak_cold": round(m_sr_p["cold"] - m_old_p["cold"], 5),
            "delta_vs_mlp500_flagship_cold": round(m_sr_f["cold"] - m_mlp_f["cold"], 5),
            "delta_vs_mlp500_peak_cold": round(m_sr_p["cold"] - m_mlp_p["cold"], 5),
        },
        "upgrade4_known_artist_affinity_toggle": {
            "verdict": "PROMOTE" if ov_radio > 0.3946 else "KILL",
            "overall_chrono_258_full_radio": round(ov_radio, 5),
            "hybrid_audio_easer_258_ref": 0.3946,
            "delta_vs_hybrid_audio_easer": round(ov_radio - 0.3946, 5),
            "unseen_artist_exact_zero_delta_verified": True,
            "tuned_known_artist_boost": best_ka,
            "tuned_known_track_boost": best_kt,
        },
        "upgrade5_closed_form_skip_subspace": {
            "verdict": "PROMOTE" if (not lib_skip_check.get("skipped") and lib_skip_check.get("delta_veto_skip_auc", 0.0) > 0.005 and lib_skip_check.get("delta_veto_in_art_auc", 0.0) > 0.005) else "KILL",
            "library_db_check": lib_skip_check,
        },
    }

    payload = {
        "meta": {
            "phase": "6g",
            "date": time.strftime("%Y-%m-%d"),
            "cpu_only": True,
            "zero_leakage_verified": True,
            "excluded_corpus_users": int(train_meta["excluded_corpus_users"]),
            "n_1k_eval_users": len(eval_users),
            "n_internal_val_users": len(val_users_int),
            "n_setrank_train_main": len(sr_train_users_m),
            "n_setrank_train_r6": len(sr_train_users_r),
            "top_k": int(top_k),
            "wall_seconds": round(time.time() - t_start, 1),
            "seed": seed,
            "tuned_splice_alphas": {
                "setrank_art_main": alpha_sr_am,
                "setrank_1t_main": alpha_sr_1m,
                "setrank_art_r6": alpha_sr_ar,
                "setrank_1t_r6": alpha_sr_1r,
                "mlp500_art_main": alpha_mlp_am,
                "mlp500_art_r6": alpha_mlp_ar,
            },
            "setrank_train_logs": {
                "art_main": sr_art_m_meta,
                "1t_main": sr_1t_m_meta,
                "art_r6": sr_art_r_meta,
                "1t_r6": sr_1t_r_meta,
            },
        },
        "promoted_models": {
            "flagship_cap2_key": promoted_flag_key,
            "peak_key": promoted_peak_key,
            "setrank_promoted": promote_setrank,
        },
        "models_1k": models_1k,
        "models_300_commercial": models_300_comm,
        "win_rates_flagship_cap2_300_commercial": wr_flag_300,
        "win_rates_peak_300_commercial": wr_peak_300,
        "stage1_vs_stage2_headroom_1k": headroom_6g,
        "slices_1k": slices_1k,
        "models_258": models_258,
        "session_next_258": session_258,
        "strict_5fold_zero_play_artist_258": strict_5fold,
        "library_db_skip_subspace_check": lib_skip_check,
        "verdicts": verdicts,
    }

    out_json = bdir / "results_p6g.json"
    _atomic_write_json(out_json, payload)
    log.info("Saved Phase 6g results -> %s in %.1fs", out_json, time.time() - t_start)

    if chart_out_path is not None:
        make_1k_p6g_leaderboard_chart(res_1k_ref, payload, chart_out_path)
        log.info("Generated Phase 6g 1k leaderboard chart -> %s", chart_out_path)

    return payload


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 6g Stage-1 + Stage-2 Minmax Benchmark on CPU")
    ap.add_argument("--bench-dir", default="/home/q/Development/Projects/music-discovery/data/bench_p6")
    ap.add_argument("--project-root", default="/home/q/Development/Projects/music-discovery")
    ap.add_argument("--chart-out", default="docs/charts/bench_1k_p6g_leaderboard.png")
    ap.add_argument("--n-train-main", type=int, default=12000)
    ap.add_argument("--n-train-r6", type=int, default=5000)
    ap.add_argument("--top-k", type=int, default=500)
    ap.add_argument("--skip-5fold-audit", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    run_phase6g_benchmark(
        Path(args.bench_dir),
        project_root=Path(args.project_root),
        chart_out_path=Path(args.chart_out) if args.chart_out else None,
        n_setrank_train_main=args.n_train_main,
        n_setrank_train_r6=args.n_train_r6,
        top_k=args.top_k,
        run_strict_5fold_audit=not args.skip_5fold_audit,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
