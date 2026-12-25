#!/usr/bin/env python3
"""$0 CU CPU verification probe for V5 DualGCN 3-Hop PPR + Craft & Sub-Manifold Local ZCA (K=8).

Verifies BOTH solo reproduction and clean stacking on top of #863's `unsquashed_v2` step-0 baseline
across `bench_p6` AND `ug1k`:
  1. Exact strict 5-fold artist-disjoint DualGCN 3-hop PPR reproduction on `bench_p6`
     (both #873 Probe C parity AND strict per-fold graph exclusion, Ridge & MLP) and on `ug1k`.
  2. Productionized `craft_ab_dyn_40d` (loudness-masked `dynamics[:, 8] = 0`) + `mert_L0` +
     `omar_temp_delta` + unsupervised `Sub-Manifold Local ZCA (K=8, strictly fit on allow_only)`.
  3. Combined solo + stacked gains on top of `#863 unsquashed_v2` (both 0%-CF PA and full 8-aspect
     with `v_taste_direct`), with all blend weights fit strictly on disjoint `val_users`, checking:
       - `all-1000` (`cap2`/`cold` NDCG@20, ROC-AUC, Hit@20, Hit@500)
       - strict 0-play-artist (20% artist-disjoint holdout stripped before graph/whitening/SVD/ZCA)
       - `electronic` / `electronic_idm_dnb`
       - `jazz_classical_world` / `jazz_ambient_exp`
       - `ultra_underground` (`ug1k`)
       - `worst-100` (lowest train-test audio-cosine users)
       - `light_25_40` (`bench_p6`)
  4. Hard gates: `assert_depth_variance_flat <= 1.05`, Gaussian-noise negative control (`AUC ~ 0.50`),
     zero `final_test` access, SQLite `?mode=ro` only, CPU-only (`<= 12 GiB` peak RSS).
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
from typing import Any, Sequence

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("/home/q/Development/Projects/music-discovery")
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eigenrhythm.bench.bench_1k_p6 import (  # noqa: E402
    MACRO_GENRES,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_harness import HardGateViolation, assert_depth_variance_flat  # noqa: E402
from eigenrhythm.bench.fast_eval import (  # noqa: E402
    canonicalize_entity_artist_ids,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_apis import make_zero_play_holdout  # noqa: E402
from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus  # noqa: E402
from eigenrhythm.bench.v2_inductive_eval import sample_ug1k_ext_users  # noqa: E402
from eigenrhythm.encoder_v3 import (  # noqa: E402
    ASPECT_NAMES_8,
    EncoderV3Config,
    apply_aspect_p01_zca,
    fit_aspect_p01_zca,
)
from eigenrhythm.encoder_v3.model import AspectTapAdapterBank  # noqa: E402
from eigenrhythm.model.heads_v2 import zscore_rows  # noqa: E402
from eigenrhythm.model.unified_v3 import UnifiedV3Config, compute_adaptive_eb_params  # noqa: E402
from eigenrhythm.v5 import (  # noqa: E402
    CraftAcousticFeaturePipeline,
    CraftFeatureConfig,
    DualGCNHeadConfig,
    DualGCNPPRConfig,
    DualGCNRidgeHead,
    SubManifoldLocalZCA,
    SubManifoldLocalZCAConfig,
    build_dualgcn_ppr_targets,
    build_ease_s1_graph,
    extract_craft_ab_dyn_40d_raw,
    extract_fallback_craft_raw,
    extract_mert_l0_raw,
    extract_omar_temp_delta_raw,
    make_artist_disjoint_folds,
    precompute_allow_only_gram_eig,
    run_strict_5fold_dualgcn_distillation,
    woodbury_bg_ridge_scores,
)
from scripts.eval_731_v3_hstu import build_eval_allow_mask  # noqa: E402


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(arr, axis=axis, keepdims=True)
    return np.where(n > eps, arr / np.maximum(n, eps), 0.0).astype(np.float32)


def _resolve_root(p: Path | None, default_rel: str, required_sub: str = "") -> Path:
    if p is not None and p.exists():
        return p
    for base in (REPO_ROOT, MAIN_REPO):
        cand = base / default_rel
        if cand.exists() and (not required_sub or (cand / required_sub).exists()):
            return cand
    raise FileNotFoundError(f"Could not locate {default_rel}/{required_sub} under {REPO_ROOT} or {MAIN_REPO}")


# ---------------------------------------------------------------------------
# #863 Exact `unsquashed_v2` Step-0 Baseline Builder & BiLevel-CatRidge Scorer
# ---------------------------------------------------------------------------


def build_863_unsquashed_v2_aspects(
    emb_npz: Path,
    allow_mask: np.ndarray,
    *,
    zca_eps_ratio: float = 0.02,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Construct exact `#863` step-0 `unsquashed_v2` 8-aspect embeddings `(N, 8, 256)` strictly on `allow_mask`.

    Uses `AspectTapAdapterBank.fit_seed_projections_svd(..., fit_mask=allow_mask)` +
    `fit_aspect_p01_zca(..., fit_indices=allow_idx)` + `apply_aspect_p01_zca` (single source of truth).
    Also returns cached `#622b` auxiliary arrays needed for ug1k fallbacks (`dynamics`, `stem_active`,
    `trajectory`, `stream_mix_k`).
    """
    torch.manual_seed(int(seed))
    with np.load(emb_npz, allow_pickle=False) as z:
        heads = {
            k: np.asarray(z[k], dtype=np.float32).mean(axis=1)
            for k in ("mulan_emb", "clap2_l_emb", "clap2_emb", "mert_emb", "acoustic_mrl_emb", "cf_emb")
        }
        aux = {
            k: np.asarray(z[k], dtype=np.float32)
            for k in ("dynamics", "stem_active", "trajectory", "stream_mix_k")
            if k in z.files
        }

    cfg = EncoderV3Config.tiny(
        d_aspect=256,
        mulan_dim=int(heads["mulan_emb"].shape[-1]),
        clap2_l_dim=int(heads["clap2_l_emb"].shape[-1]),
        clap2_dim=int(heads["clap2_emb"].shape[-1]),
        mert_dim=int(heads["mert_emb"].shape[-1]),
        acoustic_mrl_dim=int(heads["acoustic_mrl_emb"].shape[-1]),
        cf_dim=int(heads["cf_emb"].shape[-1]),
        aspect_seed_layout="unsquashed_v2",
    )
    bank = AspectTapAdapterBank(cfg, n_total_layers=4).eval()
    am = np.asarray(allow_mask, dtype=bool).reshape(-1)
    bank.fit_seed_projections_svd(heads, fit_mask=am, whiten_eps=None)

    head_for_aspect = {
        "v_timbre_inst": "clap2_l_emb",
        "v_rhythm_groove": "clap2_emb",
        "v_vocal_lyric": "mulan_emb",
        "v_harmony_melody": "mert_emb",
        "v_production_era": "clap2_l_emb",
        "v_section_arc": "acoustic_mrl_emb",
        "v_semantic_mood": "mulan_emb",
        "v_taste_direct": "cf_emb",
    }
    n_items = int(heads["mulan_emb"].shape[0])
    aspects_raw = np.zeros((n_items, 8, 256), dtype=np.float32)
    with torch.no_grad():
        for a_idx, aname in enumerate(ASPECT_NAMES_8):
            x_n = _l2_norm(heads[head_for_aspect[aname]], axis=-1)
            ad = bank.adapters[aname]
            if ad.seed_proj is None:
                v = x_n[:, :256]
            else:
                xt = torch.from_numpy(x_n)
                v = ad.seed_proj(xt - ad.seed_mu).detach().cpu().numpy().astype(np.float32)
            aspects_raw[:, a_idx, :] = _l2_norm(v, axis=-1)

    allow_idx = np.flatnonzero(am)
    mu_z, mat_z = fit_aspect_p01_zca(aspects_raw, eps_ratio=float(zca_eps_ratio), fit_indices=allow_idx)
    aspects_zca = apply_aspect_p01_zca(aspects_raw, mu_z, mat_z)
    assert np.all(np.isfinite(aspects_zca)), "FAIL-CLOSED: non-finite #863 unsquashed_v2 aspects"
    return aspects_zca, aux


def score_863_bilevel_catridge(
    aspects: np.ndarray,
    allow_mask: np.ndarray,
    user_items: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    lam_light: float = 20.0,
    lam_heavy: float = 6.0,
    ref_len: float = 60.0,
    bg: float = 3.0,
    dedup_alpha: float = 0.50,
    already_log1p: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `#863` BiLevel-CatRidge (allow-only `G_all`, length-adaptive `lam(L)`, pure-audio dedup, SNR-preserving).

    Matches `audio_hstu/model.py:1749-1837` (exact pure-audio history redundancy de-duplication with
    `dedup_alpha=0.50`, zero artist IDs). Returns `(scores_pa_0to6, scores_full_0to7)`.
    """
    n_items, n_aspects, d = aspects.shape
    assert n_aspects == 8
    n_users = len(user_items)

    # Precompute allow-only background Gram per aspect + unit-norm flat aspects for pure-audio dedup
    e_rots: list[np.ndarray] = []
    e_vals: list[np.ndarray] = []
    for m in range(n_aspects):
        er, ev, _ = precompute_allow_only_gram_eig(aspects[:, m, :], allow_mask=allow_mask)
        e_rots.append(er)
        e_vals.append(ev)
    h_flat_all = _l2_norm(aspects.reshape(n_items, n_aspects * d), axis=-1) if dedup_alpha > 0.0 else None

    # Solve SNR-preserving primal/dual BiLevel-CatRidge per user & aspect
    eb_cfg = UnifiedV3Config(
        adaptive_shrinkage=True,
        lam_light=float(lam_light),
        lam_heavy=float(lam_heavy),
        lam_ref_len=float(ref_len),
    )
    W_all = np.zeros((n_users, n_aspects, d), dtype=np.float32)
    for ui, (idxs, wts) in enumerate(user_items):
        idxs_a = np.asarray(idxs, dtype=np.int64)
        L = int(idxs_a.size)
        if L == 0:
            continue
        raw_w = np.asarray(wts, dtype=np.float64)
        w = np.maximum(raw_w, 1e-4) if already_log1p else np.maximum(np.log1p(np.maximum(raw_w, 0.0)), 1e-4)
        if h_flat_all is not None and dedup_alpha > 0.0:
            hf = h_flat_all[idxs_a]
            sim_hh = hf @ hf.T
            n_sim = np.maximum(np.maximum(sim_hh - 0.30, 0.0).sum(axis=-1), 1.0).astype(np.float64)
            w = w / np.power(n_sim, float(dedup_alpha))
        w = w / (float(w.mean()) + 1e-8)  # mean-normalized so sum(w) == L (matching audio_hstu/model.py:1760)
        lam_u, _, _ = compute_adaptive_eb_params(L, 10.0, eb_cfg)
        bg_u = float(bg)
        for m in range(n_aspects):
            b_diag = bg_u * float(L) * e_vals[m] + max(lam_u, 1.0)
            X = e_rots[m][idxs_a].astype(np.float64, copy=False)
            if L <= d:
                b_inv = 1.0 / b_diag
                U = X * b_inv[None, :]
                M = U @ X.T
                M[np.diag_indices_from(M)] += 1.0 / w
                cf = cho_factor(M, lower=True, check_finite=False)
                alpha = cho_solve(cf, np.ones(L, dtype=np.float64), check_finite=False)
                W_all[ui, m] = (U.T @ alpha).astype(np.float32)
            else:
                Xw = X * w[:, None]
                A = Xw.T @ X
                A[np.diag_indices(d)] += b_diag
                cf = cho_factor(A, lower=True, check_finite=False)
                W_all[ui, m] = cho_solve(cf, Xw.sum(axis=0), check_finite=False).astype(np.float32)

    # Single per-user RMS normalization across active aspects preserves exact per-aspect SNR ratios (#863!)
    def _aggregate_active(active_idx: Sequence[int]) -> np.ndarray:
        W_sub = W_all[:, active_idx, :]  # (U, Ma, d)
        sq = np.sum(W_sub * W_sub, axis=-1)  # (U, Ma)
        rms = np.sqrt(np.mean(sq, axis=-1, keepdims=True) + 1e-12)  # (U, 1)
        W_norm = W_sub / np.maximum(rms[:, :, None], 1e-6)
        sc = np.zeros((n_users, n_items), dtype=np.float32)
        for pos, m in enumerate(active_idx):
            sc += W_norm[:, pos, :] @ e_rots[m].T
        return zscore_rows(sc).astype(np.float32)

    sc_pa = _aggregate_active(list(range(7)))
    sc_full = _aggregate_active(list(range(8)))
    return sc_pa, sc_full


# ---------------------------------------------------------------------------
# Exact Multi-Slice Evaluation & Val-Only Blend Tuning
# ---------------------------------------------------------------------------


def eval_ranking_slice(
    scores: np.ndarray,
    pools: Sequence[np.ndarray],
    targets: Sequence[set[int]],
    arts: np.ndarray,
    *,
    cap: int | None = 2,
    user_indices: np.ndarray | None = None,
    item_mask: np.ndarray | None = None,
    subpool_item_mask: bool = False,
    fast_ndcg_only: bool = False,
) -> dict[str, float]:
    """Compute exact NDCG@20, ROC-AUC, Hit@20, Hit@200, Hit@500 over full or masked pools/users."""
    n_items = int(scores.shape[1])
    t_flag = np.zeros(n_items, dtype=bool)
    dcg_w = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    u_list = range(len(pools)) if user_indices is None else [int(i) for i in user_indices]

    ndcgs, aucs, h20, h200, h500 = [], [], [], [], []
    for ui in u_list:
        pool_full = pools[ui]
        tset = targets[ui]
        if len(pool_full) < 5 or not tset:
            continue
        if item_mask is not None:
            t_in = [t for t in tset if bool(item_mask[t])]
            if not t_in:
                continue
            pool = pool_full[item_mask[pool_full]] if subpool_item_mask else pool_full
            if len(pool) < 5:
                continue
        else:
            t_in = list(tset)
            pool = pool_full

        t_idx = np.asarray(t_in, dtype=np.int64)
        t_flag[t_idx] = True
        sc_p = scores[ui, pool]
        if fast_ndcg_only:
            # Top-200 argpartition is exact for cap<=2 top-20 (only >200 if one artist has >180 top items)
            k_part = min(len(pool), 256 if cap is not None else 20)
            if k_part < len(pool):
                part_idx = np.argpartition(-sc_p, k_part - 1)[:k_part]
                ord_sub = part_idx[np.argsort(-sc_p[part_idx], kind="mergesort")]
                ranked = pool[ord_sub]
            else:
                ranked = pool[np.argsort(-sc_p, kind="mergesort")]
            y = t_flag[ranked]
            n_pos = len(t_in)
            if cap is None:
                rel20 = y[:20].astype(np.float64)
            else:
                counts: dict[int, int] = {}
                top20: list[float] = []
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
            t_flag[t_idx] = False
            continue

        ranked = pool[np.argsort(-sc_p, kind="mergesort")]
        y = t_flag[ranked]
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        if n_pos == 0:
            t_flag[t_idx] = False
            continue

        if cap is None:
            rel20 = y[:20].astype(np.float64)
        else:
            counts = {}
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
        if n_neg > 0:
            pp = np.where(y)[0]
            aucs.append(float(((len(y) - 1 - pp) - (n_pos - 1 - np.arange(n_pos))).sum() / (n_pos * n_neg)))
        t_flag[t_idx] = False

    return {
        "n_users": int(len(ndcgs)),
        "ndcg20": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 5),
        "roc_auc": round(float(np.mean(aucs)) if aucs else 0.0, 5),
        "hit20": round(float(np.mean(h20)) if h20 else 0.0, 4),
        "hit200": round(float(np.mean(h200)) if h200 else 0.0, 4),
        "hit500": round(float(np.mean(h500)) if h500 else 0.0, 4),
    }


def _tune_scalar_blend_on_val(
    v_base: np.ndarray,
    v_add: np.ndarray,
    val_pools: Sequence[np.ndarray],
    val_targets: Sequence[set[int]],
    arts: np.ndarray,
    *,
    cap: int | None,
    grid: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55),
) -> tuple[float, float]:
    """Tune convex weight `w` on disjoint val users ONLY (zero test leakage)."""
    best_w = 0.0
    best_ndcg = -1.0
    for w in grid:
        sv = (1.0 - float(w)) * v_base + float(w) * v_add
        m = eval_ranking_slice(sv, val_pools, val_targets, arts, cap=cap, fast_ndcg_only=True)
        if m["ndcg20"] > best_ndcg:
            best_ndcg = m["ndcg20"]
            best_w = float(w)
    return best_w, best_ndcg


def _tune_multi_blend_on_val(
    v_base: np.ndarray,
    v_comps: dict[str, np.ndarray],
    val_pools: Sequence[np.ndarray],
    val_targets: Sequence[set[int]],
    arts: np.ndarray,
    *,
    cap: int | None,
    w_grid: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50),
    n_coord_passes: int = 3,
) -> tuple[dict[str, float], float]:
    """Order-invariant coordinate-ascent blend tuning strictly on disjoint val users (`w_base = 1.0`).

    Tries both forward and reverse component orderings strictly on val_users to prevent greedy
    coordinate lock-in, returning whichever weight vector achieves higher val NDCG@20.
    """
    names_fwd = list(v_comps.keys())
    best_overall_w: dict[str, float] = {k: 0.0 for k in names_fwd}
    best_overall_ndcg = eval_ranking_slice(v_base, val_pools, val_targets, arts, cap=cap, fast_ndcg_only=True)["ndcg20"]

    for order in (names_fwd, list(reversed(names_fwd))):
        weights = {k: 0.0 for k in names_fwd}
        cur_v = v_base.copy()
        cur_best = best_overall_ndcg
        for _ in range(int(n_coord_passes)):
            changed = False
            for k in order:
                other = cur_v - weights[k] * v_comps[k]
                best_wk = weights[k]
                for wk in w_grid:
                    cand = other + float(wk) * v_comps[k]
                    m = eval_ranking_slice(cand, val_pools, val_targets, arts, cap=cap, fast_ndcg_only=True)
                    if m["ndcg20"] > cur_best + 1e-6:
                        cur_best = m["ndcg20"]
                        best_wk = float(wk)
                        changed = True
                weights[k] = best_wk
                cur_v = other + best_wk * v_comps[k]
            if not changed:
                break
        if cur_best > best_overall_ndcg + 1e-6:
            best_overall_ndcg = cur_best
            best_overall_w = dict(weights)
    return best_overall_w, best_overall_ndcg


def _apply_blend(base: np.ndarray, comps: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    out = base.astype(np.float32, copy=True)
    for k, w in weights.items():
        if w != 0.0:
            out = out + np.float32(w) * comps[k]
    return zscore_rows(out).astype(np.float32)


def _bps(new_val: float, base_val: float) -> float:
    return round((float(new_val) - float(base_val)) * 10000.0, 2)


def _check_depth_gate(
    scores: np.ndarray,
    arts: np.ndarray,
    pools: Sequence[np.ndarray],
    *,
    max_ratio: float = 1.05,
    fallback_to_max_depth: bool = False,
) -> dict[str, Any]:
    """Run canonical `assert_depth_variance_flat`; record honest PASS/FAIL without hiding breaches."""
    try:
        return assert_depth_variance_flat(
            scores,
            arts,
            unseen_masks=pools,
            max_ratio=max_ratio,
            fallback_to_max_depth=fallback_to_max_depth,
        )
    except HardGateViolation as exc:
        return {"passed": False, "error": str(exc), "max_ratio": float(max_ratio)}


# ---------------------------------------------------------------------------
# Suite 1: bench_p6 Verification
# ---------------------------------------------------------------------------


def run_bench_p6_probe(
    data_root: Path,
    outputs_root: Path,
    *,
    seed: int = 7,
    skip_mlp: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bdir = data_root / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bdir)
    arts = canonicalize_entity_artist_ids(
        np.asarray(pack.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    n_tracks = int(len(arts))
    held_r6_orig = np.asarray(pack.held_r6_indices, dtype=np.int64)
    dom_genre_arr = np.asarray([MACRO_GENRES[int(i)] for i in track_dom_genre])
    elec_mask = dom_genre_arr == "electronic"
    jazz_mask = dom_genre_arr == "jazz_classical_world"

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6_orig, seed=2026, track_artist_id_override=arts
    )
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        t_ptr_40k, t_idx_40k, t_cnt_40k = d["t_ptr"], d["t_idx"], d["t_cnt"]
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz,
        held_r6_orig,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=arts,
    )
    assert set(train_orig_ids[val_local_ids].tolist()).isdisjoint(set(eval_orig_ids.tolist()))
    # Exclude val users from ext_lb_train_40k graph when fitting DualGCN for stacked eval!
    val_local_set = set(int(x) for x in val_local_ids.tolist())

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
    light_idx = np.array([i for i, u in enumerate(eval_users) if u["activity_bucket"] == "light_25_40"], dtype=np.int64)

    # Strict global allow_mask excluding ALL 1,000 test users' targets AND their artist siblings!
    allow_mask_eval = build_eval_allow_mask(
        n_tracks, suite="bench_p6", eval_users=eval_users, track_artist_ids=arts
    )

    # Load P0-1 audio views & raw embeddings_v2 strictly read-only
    p01_dir = outputs_root / "p01_whitening_reeval"
    with np.load(p01_dir / ".cache_p6_views_p01.npz", allow_pickle=False) as dv:
        mu_s = np.asarray(dv["mu_s"], dtype=np.float32)
        c2l_s = np.asarray(dv["clap2_l_s"], dtype=np.float32)
        me_s = np.asarray(dv["mert_s"], dtype=np.float32)
    with np.load(p01_dir / ".cache_p6_vocal_p01.npz", allow_pickle=False) as dv:
        whisp_v = np.asarray(dv["emb_v"], dtype=np.float32)

    ev2 = bdir / "embeddings_v2"
    raw_mu_2d = np.asarray(np.load(ev2 / "mulan.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    raw_c2l_2d = np.asarray(np.load(ev2 / "clap2_l.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    raw_mert_l0 = extract_mert_l0_raw(np.load(ev2 / "mert_330m.npy", mmap_mode="r"))
    raw_ab = np.asarray(np.load(ev2 / "audiobox_aesthetics.npy", mmap_mode="r"), dtype=np.float32)
    raw_d12 = np.asarray(np.load(ev2 / "dynamicity_12d.npy", mmap_mode="r"), dtype=np.float32)
    raw_d16 = np.asarray(np.load(ev2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32)
    raw_sact = np.asarray(np.load(ev2 / "stem_active.npy", mmap_mode="r"), dtype=np.float32)
    raw_craft_masked = extract_craft_ab_dyn_40d_raw(raw_ab, raw_d12, raw_d16, raw_sact, mask_mix_db=True)
    raw_omar_delta = extract_omar_temp_delta_raw(np.load(ev2 / "omar_temporal.npy", mmap_mode="r"))

    E_audio = _l2_norm(np.concatenate([mu_s[:, :256], c2l_s[:, :256], me_s[:, :256]], axis=1))
    u_mean_cos = np.array([
        float((E_audio[np.asarray(list(c_targets[ui]), dtype=np.int64)] @ E_audio[np.asarray(c_train[ui][0], dtype=np.int64)].T).mean())
        for ui in range(len(eval_users))
    ], dtype=np.float32)
    worst100 = np.argsort(u_mean_cos)[:100]

    # Fit Craft + MERT-L0 + OMAR-temp-delta STRICTLY on allow_mask_eval!
    craft_pipe = CraftAcousticFeaturePipeline(CraftFeatureConfig(mert_l0_k=384, mask_mix_db=True, seed=seed))
    craft_raw_map = {
        "craft_ab_dyn_40d": raw_craft_masked,
        "mert_L0": raw_mert_l0,
        "omar_temp_delta": raw_omar_delta,
    }
    craft_pipe.fit(craft_raw_map, allow_mask=allow_mask_eval, track_artist_id=arts)
    craft_w = craft_pipe.transform(craft_raw_map)

    # Also build allow-only whitened raw_mu (384d) and raw_c2l (512d) for DualGCN distillation audio features
    raw_mu_pipe = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=384, craft_eps_ratio=0.01, seed=seed))
    raw_mu_pipe.fit({"raw_mu": raw_mu_2d}, allow_mask=allow_mask_eval, track_artist_id=arts)
    raw_c2l_pipe = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=512, craft_eps_ratio=0.01, seed=seed + 1))
    raw_c2l_pipe.fit({"raw_c2l": raw_c2l_2d}, allow_mask=allow_mask_eval, track_artist_id=arts)
    X_aud_distill = _l2_norm(
        np.concatenate(
            [
                raw_mu_pipe.transform({"raw_mu": raw_mu_2d})["raw_mu"],
                raw_c2l_pipe.transform({"raw_c2l": raw_c2l_2d})["raw_c2l"],
                craft_w["mert_L0"],
                whisp_v[:, :256],
                craft_w["craft_ab_dyn_40d"],
            ],
            axis=1,
        )
    )
    del raw_mu_2d, raw_c2l_2d, raw_ab, raw_d12, raw_d16, raw_sact
    gc.collect()
    print(f"[p6] loaded & whitened views t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # --- PART 1: Deliverable 1 - Exact Strict 5-Fold Artist-Disjoint DualGCN Reproduction ---
    def _score_z_eval(Z_emb: np.ndarray, am_g: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        er, ev, _ = precompute_allow_only_gram_eig(Z_emb, allow_mask=am_g)
        sv = woodbury_bg_ridge_scores(er, ev, v_train, lam=10.0, bg=3.0, weight_mode="mean_norm", zscore_output=True)
        st = woodbury_bg_ridge_scores(er, ev, c_train, lam=10.0, bg=3.0, weight_mode="mean_norm", zscore_output=True)
        return sv, st

    pcfg_p6 = DualGCNPPRConfig(
        ease_l2=500.0,
        s1_top_k=80,
        ppr_weights=(0.55, 0.30, 0.15),
        audio_knn_k=40,
        cf_weight=0.70,
        audio_prior_beta=0.30,
        cross_diff_gamma=0.25,
        svd_dim=128,
        svd_power_iters=2,
        seed=seed,
    )
    pcfg_p6_p0 = DualGCNPPRConfig(
        ease_l2=500.0,
        s1_top_k=80,
        ppr_weights=(0.55, 0.30, 0.15),
        audio_knn_k=40,
        cf_weight=0.70,
        audio_prior_beta=0.30,
        cross_diff_gamma=0.25,
        svd_dim=128,
        svd_power_iters=0,
        zero_same_artist_cf=False,
        min_user_nnz=1,
        max_user_nnz=10**9,
        seed=seed,
    )
    hcfg_ridge = DualGCNHeadConfig(kind="ridge", ridge_alpha=25.0, whiten_out=True, whiten_eps_ratio=0.02, seed=seed)
    hcfg_mlp = DualGCNHeadConfig(
        kind="mlp",
        ridge_alpha=25.0,
        mlp_hidden_dim=512,
        mlp_dropout=0.20,
        mlp_epochs=12,
        mlp_batch_size=256,
        mlp_lr=1e-3,
        mlp_skip_lr=1e-4,
        mlp_weight_decay=5e-2,
        whiten_out=True,
        whiten_eps_ratio=0.02,
        seed=seed,
    )

    # (1a) #873 Probe C parity: BOTH raw unfiltered power_iters=0 (#873 ref) AND production power_iters=2!
    s1_p6_raw = build_ease_s1_graph(
        t_ptr_40k,
        t_idx_40k,
        t_cnt_40k,
        n_items=n_tracks,
        allow_idx=np.arange(n_tracks, dtype=np.int64),
        track_artist_sub=arts,
        ease_l2=pcfg_p6_p0.ease_l2,
        top_k=pcfg_p6_p0.s1_top_k,
        min_user_nnz=1,
        max_user_nnz=10**9,
    )
    p6_5fold_p0_ref: dict[str, Any] = {}
    for mode_name in ("1hop", "dualgcn_ppr"):
        res_p0 = run_strict_5fold_dualgcn_distillation(
            t_ptr_40k,
            t_idx_40k,
            t_cnt_40k,
            arts,
            E_audio,
            X_aud_distill,
            ppr_cfg=pcfg_p6_p0,
            head_cfg=hcfg_ridge,
            n_folds=5,
            mode=mode_name,
            strict_fold_graph=False,
            exclude_user_ids=None,
            precomputed_s1_global=s1_p6_raw,
            seed=seed,
        )
        _, sc_te = _score_z_eval(res_p0.z_oof_whitened, am_g=allow_mask_eval)
        p6_5fold_p0_ref[f"p0_raw_ridge_{mode_name}"] = {
            "5fold_mean_cos": res_p0.mean_cos_5fold,
            "5fold_r2": res_p0.r2_5fold,
            "all1000": eval_ranking_slice(sc_te, c_pools, c_targets, arts, cap=2),
            "worst100": eval_ranking_slice(sc_te, c_pools, c_targets, arts, cap=2, user_indices=worst100),
        }
        del sc_te
    del s1_p6_raw

    s1_p6_global = build_ease_s1_graph(
        t_ptr_40k,
        t_idx_40k,
        t_cnt_40k,
        n_items=n_tracks,
        allow_idx=np.arange(n_tracks, dtype=np.int64),
        track_artist_sub=arts,
        ease_l2=pcfg_p6.ease_l2,
        top_k=pcfg_p6.s1_top_k,
        zero_same_artist=pcfg_p6.zero_same_artist_cf,
        min_user_nnz=pcfg_p6.min_user_nnz,
        max_user_nnz=pcfg_p6.max_user_nnz,
        user_norm=pcfg_p6.user_norm,
    )
    p6_5fold_parity: dict[str, Any] = {**p6_5fold_p0_ref}
    for mode_name in ("1hop", "3hop_ppr", "dualgcn_ppr"):
        res_f = run_strict_5fold_dualgcn_distillation(
            t_ptr_40k,
            t_idx_40k,
            t_cnt_40k,
            arts,
            E_audio,
            X_aud_distill,
            ppr_cfg=pcfg_p6,
            head_cfg=hcfg_ridge,
            n_folds=5,
            mode=mode_name,
            strict_fold_graph=False,
            exclude_user_ids=None,
            precomputed_s1_global=s1_p6_global,
            seed=seed,
        )
        _, sc_te = _score_z_eval(res_f.z_oof_whitened, am_g=allow_mask_eval)
        p6_5fold_parity[f"ridge_{mode_name}"] = {
            "5fold_mean_cos": res_f.mean_cos_5fold,
            "5fold_r2": res_f.r2_5fold,
            "all1000": eval_ranking_slice(sc_te, c_pools, c_targets, arts, cap=2),
            "worst100": eval_ranking_slice(sc_te, c_pools, c_targets, arts, cap=2, user_indices=worst100),
            "electronic_subpool": eval_ranking_slice(sc_te, c_pools, c_targets, arts, cap=2, item_mask=elec_mask, subpool_item_mask=True),
            "jazz_subpool": eval_ranking_slice(sc_te, c_pools, c_targets, arts, cap=2, item_mask=jazz_mask, subpool_item_mask=True),
        }
        del sc_te

    if not skip_mlp:
        res_mlp_par = run_strict_5fold_dualgcn_distillation(
            t_ptr_40k,
            t_idx_40k,
            t_cnt_40k,
            arts,
            E_audio,
            X_aud_distill,
            ppr_cfg=pcfg_p6,
            head_cfg=hcfg_mlp,
            n_folds=5,
            mode="dualgcn_ppr",
            strict_fold_graph=False,
            exclude_user_ids=None,
            precomputed_s1_global=s1_p6_global,
            seed=seed,
        )
        _, sc_te_mlp = _score_z_eval(res_mlp_par.z_oof_whitened, am_g=allow_mask_eval)
        p6_5fold_parity["mlp_dualgcn_ppr"] = {
            "5fold_mean_cos": res_mlp_par.mean_cos_5fold,
            "5fold_r2": res_mlp_par.r2_5fold,
            "all1000": eval_ranking_slice(sc_te_mlp, c_pools, c_targets, arts, cap=2),
            "worst100": eval_ranking_slice(sc_te_mlp, c_pools, c_targets, arts, cap=2, user_indices=worst100),
        }
        del sc_te_mlp
    del s1_p6_global
    gc.collect()
    print(f"[p6] 5fold parity done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # (1b) Strict per-fold graph-excluded 5-fold (test-fold artists stripped BEFORE X_cf/PPR/S_aud/SVD/head + val users excluded!)
    folds_p6 = make_artist_disjoint_folds(arts, n_folds=5, seed=seed)
    s1_p6_by_fold = {
        f: build_ease_s1_graph(
            t_ptr_40k,
            t_idx_40k,
            t_cnt_40k,
            n_items=n_tracks,
            allow_idx=np.flatnonzero(folds_p6 != f),
            track_artist_sub=arts[folds_p6 != f],
            ease_l2=pcfg_p6.ease_l2,
            top_k=pcfg_p6.s1_top_k,
            zero_same_artist=pcfg_p6.zero_same_artist_cf,
            min_user_nnz=pcfg_p6.min_user_nnz,
            max_user_nnz=pcfg_p6.max_user_nnz,
            user_norm=pcfg_p6.user_norm,
            exclude_user_ids=val_local_set,
        )
        for f in range(5)
    }
    p6_5fold_strict: dict[str, Any] = {}
    sc_dualgcn_v: np.ndarray | None = None
    sc_dualgcn_t: np.ndarray | None = None
    for mode_name in ("1hop", "dualgcn_ppr"):
        res_s = run_strict_5fold_dualgcn_distillation(
            t_ptr_40k,
            t_idx_40k,
            t_cnt_40k,
            arts,
            E_audio,
            X_aud_distill,
            ppr_cfg=pcfg_p6,
            head_cfg=hcfg_ridge,
            n_folds=5,
            mode=mode_name,
            strict_fold_graph=True,
            exclude_user_ids=val_local_set,
            precomputed_s1_by_fold=s1_p6_by_fold,
            seed=seed,
        )
        sv_s, st_s = _score_z_eval(res_s.z_oof_whitened, am_g=allow_mask_eval)
        p6_5fold_strict[f"strict_ridge_{mode_name}"] = {
            "all1000": eval_ranking_slice(st_s, c_pools, c_targets, arts, cap=2),
            "worst100": eval_ranking_slice(st_s, c_pools, c_targets, arts, cap=2, user_indices=worst100),
            "electronic": eval_ranking_slice(st_s, c_pools, c_targets, arts, cap=2, item_mask=elec_mask),
            "jazz_classical": eval_ranking_slice(st_s, c_pools, c_targets, arts, cap=2, item_mask=jazz_mask),
            "per_fold_align_cos": [d["procrustes_train_overlap_cos"] for d in res_s.per_fold_stats],
        }
        if mode_name == "dualgcn_ppr":
            sc_dualgcn_v, sc_dualgcn_t = sv_s, st_s
        else:
            del sv_s, st_s
    del s1_p6_by_fold
    gc.collect()
    assert sc_dualgcn_v is not None and sc_dualgcn_t is not None
    print(f"[p6] 5fold strict graph-excluded done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # --- PART 2: #863 `unsquashed_v2` Step-0 Baseline + Craft + Local ZCA (K=8) Stacked Verification ---
    p6_622b_npz = (
        outputs_root
        / "step2_gradcache_cotrain_v2/eval_emb_cache/"
        / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz"
    )
    asp_863_p6, _ = build_863_unsquashed_v2_aspects(p6_622b_npz, allow_mask_eval, seed=seed)
    v_863_pa, v_863_full = score_863_bilevel_catridge(asp_863_p6, allow_mask_eval, v_train)
    t_863_pa, t_863_full = score_863_bilevel_catridge(asp_863_p6, allow_mask_eval, c_train)

    # Craft views Ridge scores (allow-only Gram!)
    craft_v_scores: dict[str, np.ndarray] = {}
    craft_t_scores: dict[str, np.ndarray] = {}
    for cname in ("craft_ab_dyn_40d", "mert_L0", "omar_temp_delta"):
        er_c, ev_c, _ = precompute_allow_only_gram_eig(craft_w[cname], allow_mask=allow_mask_eval)
        craft_v_scores[cname] = woodbury_bg_ridge_scores(er_c, ev_c, v_train, lam=10.0, bg=3.0, zscore_output=True)
        craft_t_scores[cname] = woodbury_bg_ridge_scores(er_c, ev_c, c_train, lam=10.0, bg=3.0, zscore_output=True)

    # Unsupervised Sub-Manifold Local ZCA (K=8), strictly fit on allow_mask_eval!
    t_lz = time.perf_counter()
    local_zca = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=128, eps_ratio=0.02, seed=seed))
    local_zca.fit(E_audio, allow_mask=allow_mask_eval, track_artist_id=arts)
    v_loczca = local_zca.score_users(E_audio, v_train)
    t_loczca = local_zca.score_users(E_audio, c_train)
    loczca_s = time.perf_counter() - t_lz
    print(
        f"[p6] #863 + Craft + LocalZCA(K=8, active={local_zca.fit_stats['n_clusters_active']}) "
        f"done t={time.perf_counter()-t0:.1f}s (loczca={loczca_s:.1f}s) rss={_rss_gib():.2f}GiB",
        flush=True,
    )

    def _eval_all_p6_slices(sc_t: np.ndarray) -> dict[str, Any]:
        return {
            "all1000_cap2": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=2),
            "all1000_peak": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=None),
            "electronic": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=2, item_mask=elec_mask, subpool_item_mask=True),
            "jazz_classical": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=2, item_mask=jazz_mask, subpool_item_mask=True),
            "electronic_fullpool": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=2, item_mask=elec_mask, subpool_item_mask=False),
            "jazz_classical_fullpool": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=2, item_mask=jazz_mask, subpool_item_mask=False),
            "worst100": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=2, user_indices=worst100),
            "light_25_40": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=2, user_indices=light_idx),
        }

    # Diagnostic solo + fixed 85/15 craft/mert_L0/omar_temp_delta on #863 PA (matching #873 Table 1.2)
    craft_solo_and_fixed15: dict[str, Any] = {}
    for cname in ("craft_ab_dyn_40d", "mert_L0", "omar_temp_delta"):
        sc_c = craft_t_scores[cname]
        sc_85_15 = zscore_rows(0.85 * t_863_pa + 0.15 * sc_c)
        craft_solo_and_fixed15[cname] = {
            "solo_all": eval_ranking_slice(sc_c, c_pools, c_targets, arts, cap=2),
            "solo_elec_subpool": eval_ranking_slice(sc_c, c_pools, c_targets, arts, cap=2, item_mask=elec_mask, subpool_item_mask=True),
            "solo_jazz_subpool": eval_ranking_slice(sc_c, c_pools, c_targets, arts, cap=2, item_mask=jazz_mask, subpool_item_mask=True),
            "blend_85_15_on_863_pa_all": eval_ranking_slice(sc_85_15, c_pools, c_targets, arts, cap=2),
            "blend_85_15_on_863_pa_elec": eval_ranking_slice(sc_85_15, c_pools, c_targets, arts, cap=2, item_mask=elec_mask, subpool_item_mask=True),
            "blend_85_15_on_863_pa_jazz": eval_ranking_slice(sc_85_15, c_pools, c_targets, arts, cap=2, item_mask=jazz_mask, subpool_item_mask=True),
        }

    # Combine Craft views with val-only weights on top of each #863 baseline, then stack!
    stacked_results: dict[str, Any] = {}
    final_stacked_full_sc: np.ndarray | None = None
    for bname, v_base, t_base in (
        ("unsquashed_v2_pa_0cf", v_863_pa, t_863_pa),
        ("unsquashed_v2_full_8asp", v_863_full, t_863_full),
    ):
        base_m = _eval_all_p6_slices(t_base)

        # Solo +DualGCN-PPR
        w_dg, _ = _tune_scalar_blend_on_val(v_base, sc_dualgcn_v, v_pools, v_targets, arts, cap=2)
        t_plus_dg = zscore_rows((1.0 - w_dg) * t_base + w_dg * sc_dualgcn_t)
        m_dg = _eval_all_p6_slices(t_plus_dg)

        # Solo +Craft (craft_ab_dyn_40d + mert_L0 + omar_temp_delta)
        w_craft, _ = _tune_multi_blend_on_val(v_base, craft_v_scores, v_pools, v_targets, arts, cap=2)
        t_plus_craft = _apply_blend(t_base, craft_t_scores, w_craft)
        m_craft = _eval_all_p6_slices(t_plus_craft)

        # Solo +Local ZCA (K=8)
        w_lz, _ = _tune_scalar_blend_on_val(v_base, v_loczca, v_pools, v_targets, arts, cap=2)
        t_plus_lz = zscore_rows((1.0 - w_lz) * t_base + w_lz * t_loczca)
        m_lz = _eval_all_p6_slices(t_plus_lz)

        # +Craft + Local ZCA (0%-CF audio stack!)
        v_clz_map = {**craft_v_scores, "local_zca_k8": v_loczca}
        t_clz_map = {**craft_t_scores, "local_zca_k8": t_loczca}
        w_clz, _ = _tune_multi_blend_on_val(v_base, v_clz_map, v_pools, v_targets, arts, cap=2)
        t_plus_clz = _apply_blend(t_base, t_clz_map, w_clz)
        m_clz = _eval_all_p6_slices(t_plus_clz)

        # FULL STACK: DualGCN-PPR + Craft + Local ZCA (K=8)
        v_all_map = {"dualgcn_ppr": sc_dualgcn_v, **craft_v_scores, "local_zca_k8": v_loczca}
        t_all_map = {"dualgcn_ppr": sc_dualgcn_t, **craft_t_scores, "local_zca_k8": t_loczca}
        w_all, _ = _tune_multi_blend_on_val(v_base, v_all_map, v_pools, v_targets, arts, cap=2)
        t_full_stack = _apply_blend(t_base, t_all_map, w_all)
        m_stack = _eval_all_p6_slices(t_full_stack)
        if bname == "unsquashed_v2_full_8asp":
            final_stacked_full_sc = t_full_stack

        d_dg = _bps(m_dg["all1000_cap2"]["ndcg20"], base_m["all1000_cap2"]["ndcg20"])
        d_clz = _bps(m_clz["all1000_cap2"]["ndcg20"], base_m["all1000_cap2"]["ndcg20"])
        d_stack = _bps(m_stack["all1000_cap2"]["ndcg20"], base_m["all1000_cap2"]["ndcg20"])
        sum_solo = d_dg + d_clz
        additivity = round(d_stack / sum_solo, 3) if abs(sum_solo) > 1e-6 else None

        stacked_results[bname] = {
            "baseline": base_m,
            "plus_dualgcn_ppr": {"val_w": w_dg, "metrics": m_dg, "delta_cap2_bps": d_dg, "delta_auc_bps": _bps(m_dg["all1000_cap2"]["roc_auc"], base_m["all1000_cap2"]["roc_auc"])},
            "plus_craft_3view": {"val_w": w_craft, "metrics": m_craft, "delta_cap2_bps": _bps(m_craft["all1000_cap2"]["ndcg20"], base_m["all1000_cap2"]["ndcg20"]), "delta_auc_bps": _bps(m_craft["all1000_cap2"]["roc_auc"], base_m["all1000_cap2"]["roc_auc"])},
            "plus_local_zca_k8": {"val_w": w_lz, "metrics": m_lz, "delta_cap2_bps": _bps(m_lz["all1000_cap2"]["ndcg20"], base_m["all1000_cap2"]["ndcg20"]), "delta_auc_bps": _bps(m_lz["all1000_cap2"]["roc_auc"], base_m["all1000_cap2"]["roc_auc"])},
            "plus_craft_and_local_zca": {"val_w": w_clz, "metrics": m_clz, "delta_cap2_bps": d_clz, "delta_auc_bps": _bps(m_clz["all1000_cap2"]["roc_auc"], base_m["all1000_cap2"]["roc_auc"])},
            "full_stack_dualgcn_craft_loczca": {
                "val_w": w_all,
                "metrics": m_stack,
                "delta_cap2_bps": d_stack,
                "delta_auc_bps": _bps(m_stack["all1000_cap2"]["roc_auc"], base_m["all1000_cap2"]["roc_auc"]),
                "delta_elec_ndcg_bps": _bps(m_stack["electronic"]["ndcg20"], base_m["electronic"]["ndcg20"]),
                "delta_elec_auc_bps": _bps(m_stack["electronic"]["roc_auc"], base_m["electronic"]["roc_auc"]),
                "delta_jazz_ndcg_bps": _bps(m_stack["jazz_classical"]["ndcg20"], base_m["jazz_classical"]["ndcg20"]),
                "delta_jazz_auc_bps": _bps(m_stack["jazz_classical"]["roc_auc"], base_m["jazz_classical"]["roc_auc"]),
                "delta_worst100_auc_bps": _bps(m_stack["worst100"]["roc_auc"], base_m["worst100"]["roc_auc"]),
                "delta_worst100_hit500_pp": round((m_stack["worst100"]["hit500"] - base_m["worst100"]["hit500"]) * 100.0, 2),
                "additivity_ratio_vs_sum_solo": additivity,
            },
        }

    # --- PART 3: Dedicated Strict 0-Play-Artist Holdout (20% Artists Stripped Before ALL Fits!) ---
    held_zpa_set = make_zero_play_holdout(n_tracks, holdout_frac=0.20, seed=seed, track_artist_id=arts)
    held_zpa_mask = np.zeros(n_tracks, dtype=bool)
    held_zpa_mask[list(held_zpa_set)] = True
    allow_zpa = ~held_zpa_mask
    assert set(np.unique(arts[allow_zpa]).tolist()).isdisjoint(set(np.unique(arts[held_zpa_mask]).tolist()))

    # Fit DualGCN (3-hop PPR vs 1-hop) strictly on allow_zpa (0 held-out artists in graph/SVD/projector!)
    s1_zpa = build_ease_s1_graph(
        t_ptr_40k,
        t_idx_40k,
        t_cnt_40k,
        n_items=n_tracks,
        allow_idx=np.flatnonzero(allow_zpa),
        track_artist_sub=arts[allow_zpa],
        ease_l2=pcfg_p6.ease_l2,
        top_k=pcfg_p6.s1_top_k,
        zero_same_artist=pcfg_p6.zero_same_artist_cf,
        min_user_nnz=pcfg_p6.min_user_nnz,
        max_user_nnz=pcfg_p6.max_user_nnz,
        user_norm=pcfg_p6.user_norm,
        exclude_user_ids=val_local_set,
    )
    tgt_zpa_1h = build_dualgcn_ppr_targets(
        t_ptr_40k, t_idx_40k, t_cnt_40k, arts, E_audio, cfg=pcfg_p6, allow_mask=allow_zpa, exclude_user_ids=val_local_set, mode="1hop", precomputed_s1=s1_zpa
    )
    h_1h = DualGCNRidgeHead(hcfg_ridge).fit(X_aud_distill, tgt_zpa_1h.svd_target, allow_mask=allow_zpa, target_mask=tgt_zpa_1h.target_mask, track_artist_id=arts)
    z_zpa_1h = h_1h.predict(X_aud_distill)
    _, sc_zpa_1h = _score_z_eval(z_zpa_1h, am_g=allow_zpa)

    tgt_zpa_dg = build_dualgcn_ppr_targets(
        t_ptr_40k, t_idx_40k, t_cnt_40k, arts, E_audio, cfg=pcfg_p6, allow_mask=allow_zpa, exclude_user_ids=val_local_set, mode="dualgcn_ppr", precomputed_s1=s1_zpa
    )
    del s1_zpa
    h_dg = DualGCNRidgeHead(hcfg_ridge).fit(X_aud_distill, tgt_zpa_dg.svd_target, allow_mask=allow_zpa, target_mask=tgt_zpa_dg.target_mask, track_artist_id=arts)
    z_zpa_dg = h_dg.predict(X_aud_distill)
    sv_zpa_dg, st_zpa_dg = _score_z_eval(z_zpa_dg, am_g=allow_zpa)

    # Fit #863, Craft, and Local ZCA strictly on allow_zpa!
    asp_zpa, _ = build_863_unsquashed_v2_aspects(p6_622b_npz, allow_zpa, seed=seed)
    v_zpa_pa, v_zpa_full = score_863_bilevel_catridge(asp_zpa, allow_zpa, v_train)
    t_zpa_pa, t_zpa_full = score_863_bilevel_catridge(asp_zpa, allow_zpa, c_train)

    cpipe_zpa = CraftAcousticFeaturePipeline(CraftFeatureConfig(mask_mix_db=True, seed=seed))
    cpipe_zpa.fit(craft_raw_map, allow_mask=allow_zpa, track_artist_id=arts)
    cw_zpa = cpipe_zpa.transform(craft_raw_map)
    cv_zpa, ct_zpa = {}, {}
    for cname in ("craft_ab_dyn_40d", "mert_L0", "omar_temp_delta"):
        er_c, ev_c, _ = precompute_allow_only_gram_eig(cw_zpa[cname], allow_mask=allow_zpa)
        cv_zpa[cname] = woodbury_bg_ridge_scores(er_c, ev_c, v_train, lam=10.0, bg=3.0, zscore_output=True)
        ct_zpa[cname] = woodbury_bg_ridge_scores(er_c, ev_c, c_train, lam=10.0, bg=3.0, zscore_output=True)

    lz_zpa = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=128, eps_ratio=0.02, seed=seed))
    lz_zpa.fit(E_audio, allow_mask=allow_zpa, track_artist_id=arts)
    v_lz_zpa = lz_zpa.score_users(E_audio, v_train)
    t_lz_zpa = lz_zpa.score_users(E_audio, c_train)

    w_zpa_pa, _ = _tune_multi_blend_on_val(
        v_zpa_pa, {"dualgcn_ppr": sv_zpa_dg, **cv_zpa, "local_zca_k8": v_lz_zpa}, v_pools, v_targets, arts, cap=2
    )
    t_zpa_pa_stack = _apply_blend(t_zpa_pa, {"dualgcn_ppr": st_zpa_dg, **ct_zpa, "local_zca_k8": t_lz_zpa}, w_zpa_pa)
    w_zpa_full, _ = _tune_multi_blend_on_val(
        v_zpa_full, {"dualgcn_ppr": sv_zpa_dg, **cv_zpa, "local_zca_k8": v_lz_zpa}, v_pools, v_targets, arts, cap=2
    )
    t_zpa_full_stack = _apply_blend(t_zpa_full, {"dualgcn_ppr": st_zpa_dg, **ct_zpa, "local_zca_k8": t_lz_zpa}, w_zpa_full)

    strict_zero_play_artist = {
        "n_held_tracks": int(held_zpa_mask.sum()),
        "n_allowed_tracks": int(allow_zpa.sum()),
        "solo_1hop_on_held_artists": eval_ranking_slice(sc_zpa_1h, c_pools, c_targets, arts, cap=2, item_mask=held_zpa_mask),
        "solo_dualgcn_ppr_on_held_artists": eval_ranking_slice(st_zpa_dg, c_pools, c_targets, arts, cap=2, item_mask=held_zpa_mask),
        "863_pa_baseline_on_held_artists": eval_ranking_slice(t_zpa_pa, c_pools, c_targets, arts, cap=2, item_mask=held_zpa_mask),
        "863_pa_full_stack_on_held_artists": eval_ranking_slice(t_zpa_pa_stack, c_pools, c_targets, arts, cap=2, item_mask=held_zpa_mask),
        "863_full_baseline_on_held_artists": eval_ranking_slice(t_zpa_full, c_pools, c_targets, arts, cap=2, item_mask=held_zpa_mask),
        "863_full_stack_on_held_artists": eval_ranking_slice(t_zpa_full_stack, c_pools, c_targets, arts, cap=2, item_mask=held_zpa_mask),
    }

    # Hard gates: depth variance flat (check baseline + solo V5 modules + stacked) + Gaussian noise negative control
    assert final_stacked_full_sc is not None
    depth_gate_863 = _check_depth_gate(t_863_full, arts, c_pools, max_ratio=1.05)
    depth_gate_dualgcn = assert_depth_variance_flat(sc_dualgcn_t, arts, unseen_masks=c_pools, max_ratio=1.05)
    depth_gate_loczca = assert_depth_variance_flat(t_loczca, arts, unseen_masks=c_pools, max_ratio=1.05)
    depth_gate = _check_depth_gate(final_stacked_full_sc, arts, c_pools, max_ratio=1.05)
    rng_null = np.random.default_rng(seed + 999)
    noise_emb = _l2_norm(rng_null.standard_normal((n_tracks, 128)).astype(np.float32))
    er_n, ev_n, _ = precompute_allow_only_gram_eig(noise_emb, allow_mask=allow_mask_eval)
    sc_null = woodbury_bg_ridge_scores(er_n, ev_n, c_train, lam=10.0, bg=3.0, zscore_output=True)
    null_m = eval_ranking_slice(sc_null, c_pools, c_targets, arts, cap=2)

    # Check #873 Deliverable 1 reproduction criteria explicitly:
    # Compare production DualGCN (power_iters=2) vs BOTH raw #873 1hop baseline (p0_raw) AND converged 1hop (p2)!
    r_p0_1h = p6_5fold_parity["p0_raw_ridge_1hop"]
    r_1h = p6_5fold_parity["ridge_1hop"]
    r_dg = p6_5fold_parity["ridge_dualgcn_ppr"]
    d1_vs_p0_ndcg = _bps(r_dg["all1000"]["ndcg20"], r_p0_1h["all1000"]["ndcg20"])
    d1_vs_p0_auc = _bps(r_dg["all1000"]["roc_auc"], r_p0_1h["all1000"]["roc_auc"])
    d1_vs_p0_w100_auc = _bps(r_dg["worst100"]["roc_auc"], r_p0_1h["worst100"]["roc_auc"])
    d1_vs_p0_w100_h500 = round((r_dg["worst100"]["hit500"] - r_p0_1h["worst100"]["hit500"]) * 100.0, 2)
    d1_vs_p2_ndcg = _bps(r_dg["all1000"]["ndcg20"], r_1h["all1000"]["ndcg20"])
    d1_vs_p2_auc = _bps(r_dg["all1000"]["roc_auc"], r_1h["all1000"]["roc_auc"])

    wall_s = round(time.perf_counter() - t0, 2)
    print(f"[p6] complete wall={wall_s:.1f}s rss={_rss_gib():.2f}GiB", flush=True)
    return {
        "wall_s": wall_s,
        "peak_rss_gib": round(_rss_gib(), 3),
        "n_tracks": n_tracks,
        "allow_mask_eval_tracks": int(allow_mask_eval.sum()),
        "local_zca_fit_stats": local_zca.fit_stats,
        "deliverable1_5fold_parity": p6_5fold_parity,
        "deliverable1_5fold_targets_check": {
            "vs_p0_raw_1hop_ndcg20_bps": d1_vs_p0_ndcg,
            "vs_p0_raw_1hop_roc_auc_bps": d1_vs_p0_auc,
            "vs_p0_raw_1hop_worst100_auc_bps": d1_vs_p0_w100_auc,
            "vs_p0_raw_1hop_worst100_hit500_pp": d1_vs_p0_w100_h500,
            "vs_converged_p2_1hop_ndcg20_bps": d1_vs_p2_ndcg,
            "vs_converged_p2_1hop_roc_auc_bps": d1_vs_p2_auc,
        },
        "deliverable1_5fold_strict_graph_excluded": p6_5fold_strict,
        "craft_solo_and_fixed_85_15_on_863_pa": craft_solo_and_fixed15,
        "stacked_vs_863": stacked_results,
        "strict_zero_play_artist_20pct": strict_zero_play_artist,
        "hard_gates": {
            "depth_variance_flat_863_baseline": depth_gate_863,
            "depth_variance_flat_dualgcn": depth_gate_dualgcn,
            "depth_variance_flat_local_zca": depth_gate_loczca,
            "depth_variance_flat_stacked": depth_gate,
            "gaussian_noise_null": null_m,
            "null_pass": bool(abs(null_m["roc_auc"] - 0.50) <= 0.04 and null_m["ndcg20"] < 0.015),
        },
        "throughput": {
            "local_zca_tracks_per_s": round(n_tracks / max(loczca_s, 1e-3), 1),
            "total_tracks_per_s": round(n_tracks / max(wall_s, 1e-3), 1),
        },
    }


# ---------------------------------------------------------------------------
# Suite 2: ug1k Verification
# ---------------------------------------------------------------------------


def run_ug1k_probe(
    data_root: Path,
    outputs_root: Path,
    *,
    seed: int = 7,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ug_dir = data_root / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_tracks = int(len(arts))
    c_train = corpus["c_train_items"]
    c_pools = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]
    c_targets = [sp.test_tracks for sp in corpus["c_splits"]]

    # Strictly read-only SQLite (?mode=ro) for pop_tier & macro_genre
    con = sqlite3.connect(f"file:{ug_dir / 'corpus.sqlite'}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT track_id, pop_tier, macro_genre FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id"
        ).fetchall()
    finally:
        con.close()
    with open(ug_dir / "embeddings_v2" / "keys.json", encoding="utf-8") as fh:
        keys = json.load(fh)
    tid_to_meta = {int(r[0]): (str(r[1]), str(r[2])) for r in rows}
    pop_tiers = np.asarray([tid_to_meta[int(str(k).split(":")[-1])][0] for k in keys])
    macro_genres = np.asarray([tid_to_meta[int(str(k).split(":")[-1])][1] for k in keys])
    uug_mask = pop_tiers == "ultra_underground"
    elec_mask = macro_genres == "electronic_idm_dnb"
    jazz_mask = macro_genres == "jazz_ambient_exp"

    # External LB train users (disjoint from ug1k bench users!) -> val split + DualGCN CF graph
    with np.load(ug_dir / "external_lb_underground.npz", allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0
    _ug_tr_u, ug_val_u = sample_ug1k_ext_users(
        t_ptr_u, t_idx_u, t_cnt_u, arts, exclude_track_ids=None, max_users=3400, sample_seed=707
    )
    ug_val_ids = {int(u["user_idx"]) for u in ug_val_u}
    v_train = [u["train_items"] for u in ug_val_u[:400]]
    v_pools = [
        np.where(~np.isin(arts, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0]
        for u in ug_val_u[:400]
    ]
    v_targets = [u["test_tracks"] for u in ug_val_u[:400]]

    # Strict global allow_mask excluding ALL 1,000 test users' targets AND artist siblings!
    allow_mask_eval = build_eval_allow_mask(
        n_tracks, suite="ug1k", corpus=corpus, track_artist_ids=arts
    )

    p01_dir = outputs_root / "p01_whitening_reeval"
    with np.load(p01_dir / ".cache_ug1k_views_p01.npz", allow_pickle=False) as dv:
        mu_s = np.asarray(dv["mu_s"], dtype=np.float32)
        c2l_s = np.asarray(dv["clap2_l_s"], dtype=np.float32)
        me_s = np.asarray(dv["mert_s"], dtype=np.float32)
    with np.load(p01_dir / ".cache_ug1k_vocal_p01.npz", allow_pickle=False) as dv:
        whisp_v = np.asarray(dv["emb_v"], dtype=np.float32)

    E_audio = _l2_norm(np.concatenate([mu_s[:, :256], c2l_s[:, :256], me_s[:, :256]], axis=1))
    u_mean_cos = np.array([
        float((E_audio[np.asarray(list(c_targets[ui]), dtype=np.int64)] @ E_audio[np.asarray(c_train[ui][0], dtype=np.int64)].T).mean())
        for ui in range(len(c_targets))
    ], dtype=np.float32)
    worst100 = np.argsort(u_mean_cos)[:100]

    # Build #863 exact `unsquashed_v2` step-0 baseline + extract available student aux views
    ug_622b_npz = (
        outputs_root
        / "step2_gradcache_cotrain_v2/eval_emb_cache/"
        / "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz"
    )
    asp_863_ug, aux_ug = build_863_unsquashed_v2_aspects(ug_622b_npz, allow_mask_eval, seed=seed)
    v_863_pa, v_863_full = score_863_bilevel_catridge(asp_863_ug, allow_mask_eval, v_train)
    t_863_pa, t_863_full = score_863_bilevel_catridge(asp_863_ug, allow_mask_eval, c_train)

    # Raw MERT-L0 (present on disk) + graceful student fallback for craft & omar_temp_delta (honestly noted!)
    ev2_ug = ug_dir / "embeddings_v2"
    raw_mert_l0_ug = extract_mert_l0_raw(np.load(ev2_ug / "mert_330m.npy", mmap_mode="r"))
    raw_craft_ug = extract_fallback_craft_raw(
        dyn16=aux_ug["dynamics"],
        stem_active=aux_ug["stem_active"],
        trajectory=aux_ug["trajectory"],
        mask_mix_db=True,
    )
    raw_temp_delta_ug = extract_omar_temp_delta_raw(aux_ug["stream_mix_k"])

    craft_raw_ug = {
        "craft_fallback_26d": raw_craft_ug,
        "mert_L0": raw_mert_l0_ug,
        "omar_temp_delta": raw_temp_delta_ug,
    }
    cpipe_ug = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=26, mask_mix_db=True, seed=seed))
    cpipe_ug.fit(craft_raw_ug, allow_mask=allow_mask_eval, track_artist_id=arts)
    craft_w_ug = cpipe_ug.transform(craft_raw_ug)

    X_aud_distill_ug = _l2_norm(
        np.concatenate([mu_s[:, :384], c2l_s[:, :384], craft_w_ug["mert_L0"], whisp_v[:, :256], craft_w_ug["craft_fallback_26d"]], axis=1)
    )
    print(f"[ug1k] loaded views + #863 baseline t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    def _score_z_ug(Z_emb: np.ndarray, am_g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        er, ev, _ = precompute_allow_only_gram_eig(Z_emb, allow_mask=am_g)
        sv = woodbury_bg_ridge_scores(er, ev, v_train, lam=10.0, bg=3.0, zscore_output=True)
        st = woodbury_bg_ridge_scores(er, ev, c_train, lam=10.0, bg=3.0, zscore_output=True)
        return sv, st

    # Deliverable 1 on ug1k: strict 5-fold artist-disjoint DualGCN (1hop vs dualgcn_ppr, excluding ug_val_ids!)
    pcfg_ug = DualGCNPPRConfig(
        ease_l2=250.0,  # sparser 23k external users on 17k underground tracks
        s1_top_k=80,
        ppr_weights=(0.55, 0.30, 0.15),
        audio_knn_k=40,
        cf_weight=0.70,
        audio_prior_beta=0.30,
        cross_diff_gamma=0.25,
        svd_dim=128,
        s2_prune_k=256,
        seed=seed,
    )
    hcfg_ug = DualGCNHeadConfig(kind="ridge", ridge_alpha=25.0, whiten_out=True, whiten_eps_ratio=0.02, seed=seed)

    folds_ug = make_artist_disjoint_folds(arts, n_folds=5, seed=seed)
    s1_ug_by_fold = {
        f: build_ease_s1_graph(
            t_ptr_u,
            t_idx_u,
            t_cnt_u,
            n_items=n_tracks,
            allow_idx=np.flatnonzero(folds_ug != f),
            track_artist_sub=arts[folds_ug != f],
            ease_l2=pcfg_ug.ease_l2,
            top_k=pcfg_ug.s1_top_k,
            zero_same_artist=pcfg_ug.zero_same_artist_cf,
            min_user_nnz=pcfg_ug.min_user_nnz,
            max_user_nnz=pcfg_ug.max_user_nnz,
            user_norm=pcfg_ug.user_norm,
            exclude_user_ids=ug_val_ids,
        )
        for f in range(5)
    }
    ug_5fold_dualgcn: dict[str, Any] = {}
    sc_dg_v_ug: np.ndarray | None = None
    sc_dg_t_ug: np.ndarray | None = None
    for mode_name in ("1hop", "dualgcn_ppr"):
        res_u = run_strict_5fold_dualgcn_distillation(
            t_ptr_u,
            t_idx_u,
            t_cnt_u,
            arts,
            E_audio,
            X_aud_distill_ug,
            ppr_cfg=pcfg_ug,
            head_cfg=hcfg_ug,
            n_folds=5,
            mode=mode_name,
            strict_fold_graph=True,
            exclude_user_ids=ug_val_ids,
            precomputed_s1_by_fold=s1_ug_by_fold,
            seed=seed,
        )
        sv_u, st_u = _score_z_ug(res_u.z_oof_whitened, am_g=allow_mask_eval)
        ug_5fold_dualgcn[f"strict_ridge_{mode_name}"] = {
            "all1000": eval_ranking_slice(st_u, c_pools, c_targets, arts, cap=None),
            "uug_fullpool": eval_ranking_slice(st_u, c_pools, c_targets, arts, cap=None, item_mask=uug_mask, subpool_item_mask=False),
            "uug_subpool": eval_ranking_slice(st_u, c_pools, c_targets, arts, cap=None, item_mask=uug_mask, subpool_item_mask=True),
            "electronic": eval_ranking_slice(st_u, c_pools, c_targets, arts, cap=None, item_mask=elec_mask),
            "jazz_ambient_exp": eval_ranking_slice(st_u, c_pools, c_targets, arts, cap=None, item_mask=jazz_mask),
            "worst100": eval_ranking_slice(st_u, c_pools, c_targets, arts, cap=None, user_indices=worst100),
            "per_fold_align_cos": [d["procrustes_train_overlap_cos"] for d in res_u.per_fold_stats],
        }
        if mode_name == "dualgcn_ppr":
            sc_dg_v_ug, sc_dg_t_ug = sv_u, st_u
        else:
            del sv_u, st_u
        gc.collect()
    del s1_ug_by_fold
    gc.collect()
    assert sc_dg_v_ug is not None and sc_dg_t_ug is not None
    print(f"[ug1k] 5fold strict DualGCN done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB", flush=True)

    # Craft + Local ZCA (K=8) strictly fit on allow_mask_eval!
    craft_v_ug, craft_t_ug = {}, {}
    for cname in ("craft_fallback_26d", "mert_L0", "omar_temp_delta"):
        er_c, ev_c, _ = precompute_allow_only_gram_eig(craft_w_ug[cname], allow_mask=allow_mask_eval)
        craft_v_ug[cname] = woodbury_bg_ridge_scores(er_c, ev_c, v_train, lam=10.0, bg=3.0, zscore_output=True)
        craft_t_ug[cname] = woodbury_bg_ridge_scores(er_c, ev_c, c_train, lam=10.0, bg=3.0, zscore_output=True)

    t_lz = time.perf_counter()
    lz_ug = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=128, eps_ratio=0.02, seed=seed))
    lz_ug.fit(E_audio, allow_mask=allow_mask_eval, track_artist_id=arts)
    v_lz_ug = lz_ug.score_users(E_audio, v_train)
    t_lz_ug = lz_ug.score_users(E_audio, c_train)
    loczca_s = time.perf_counter() - t_lz
    print(
        f"[ug1k] Craft + LocalZCA(K=8, active={lz_ug.fit_stats['n_clusters_active']}) "
        f"done t={time.perf_counter()-t0:.1f}s rss={_rss_gib():.2f}GiB",
        flush=True,
    )

    def _eval_all_ug_slices(sc_t: np.ndarray) -> dict[str, Any]:
        return {
            "all1000_cold": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=None),
            "uug_fullpool": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=None, item_mask=uug_mask, subpool_item_mask=False),
            "uug_subpool": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=None, item_mask=uug_mask, subpool_item_mask=True),
            "electronic_idm_dnb": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=None, item_mask=elec_mask, subpool_item_mask=True),
            "jazz_ambient_exp": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=None, item_mask=jazz_mask, subpool_item_mask=True),
            "worst100": eval_ranking_slice(sc_t, c_pools, c_targets, arts, cap=None, user_indices=worst100),
        }

    stacked_ug: dict[str, Any] = {}
    final_stacked_full_ug: np.ndarray | None = None
    for bname, v_base, t_base in (
        ("unsquashed_v2_pa_0cf", v_863_pa, t_863_pa),
        ("unsquashed_v2_full_8asp", v_863_full, t_863_full),
    ):
        base_m = _eval_all_ug_slices(t_base)

        w_dg, _ = _tune_scalar_blend_on_val(v_base, sc_dg_v_ug, v_pools, v_targets, arts, cap=None)
        t_plus_dg = zscore_rows((1.0 - w_dg) * t_base + w_dg * sc_dg_t_ug)
        m_dg = _eval_all_ug_slices(t_plus_dg)

        w_craft, _ = _tune_multi_blend_on_val(v_base, craft_v_ug, v_pools, v_targets, arts, cap=None)
        t_plus_craft = _apply_blend(t_base, craft_t_ug, w_craft)
        m_craft = _eval_all_ug_slices(t_plus_craft)

        w_lz, _ = _tune_scalar_blend_on_val(v_base, v_lz_ug, v_pools, v_targets, arts, cap=None)
        t_plus_lz = zscore_rows((1.0 - w_lz) * t_base + w_lz * t_lz_ug)
        m_lz = _eval_all_ug_slices(t_plus_lz)

        v_clz_map = {**craft_v_ug, "local_zca_k8": v_lz_ug}
        t_clz_map = {**craft_t_ug, "local_zca_k8": t_lz_ug}
        w_clz, _ = _tune_multi_blend_on_val(v_base, v_clz_map, v_pools, v_targets, arts, cap=None)
        t_plus_clz = _apply_blend(t_base, t_clz_map, w_clz)
        m_clz = _eval_all_ug_slices(t_plus_clz)

        v_all_map = {"dualgcn_ppr": sc_dg_v_ug, **craft_v_ug, "local_zca_k8": v_lz_ug}
        t_all_map = {"dualgcn_ppr": sc_dg_t_ug, **craft_t_ug, "local_zca_k8": t_lz_ug}
        w_all, _ = _tune_multi_blend_on_val(v_base, v_all_map, v_pools, v_targets, arts, cap=None)
        t_full_stack = _apply_blend(t_base, t_all_map, w_all)
        m_stack = _eval_all_ug_slices(t_full_stack)
        if bname == "unsquashed_v2_full_8asp":
            final_stacked_full_ug = t_full_stack

        d_dg = _bps(m_dg["all1000_cold"]["ndcg20"], base_m["all1000_cold"]["ndcg20"])
        d_clz = _bps(m_clz["all1000_cold"]["ndcg20"], base_m["all1000_cold"]["ndcg20"])
        d_stack = _bps(m_stack["all1000_cold"]["ndcg20"], base_m["all1000_cold"]["ndcg20"])
        sum_solo = d_dg + d_clz
        additivity = round(d_stack / sum_solo, 3) if abs(sum_solo) > 1e-6 else None

        stacked_ug[bname] = {
            "baseline": base_m,
            "plus_dualgcn_ppr": {"val_w": w_dg, "metrics": m_dg, "delta_cold_bps": d_dg, "delta_uug_bps": _bps(m_dg["uug_fullpool"]["ndcg20"], base_m["uug_fullpool"]["ndcg20"])},
            "plus_craft_3view": {"val_w": w_craft, "metrics": m_craft, "delta_cold_bps": _bps(m_craft["all1000_cold"]["ndcg20"], base_m["all1000_cold"]["ndcg20"]), "delta_uug_bps": _bps(m_craft["uug_fullpool"]["ndcg20"], base_m["uug_fullpool"]["ndcg20"])},
            "plus_local_zca_k8": {"val_w": w_lz, "metrics": m_lz, "delta_cold_bps": _bps(m_lz["all1000_cold"]["ndcg20"], base_m["all1000_cold"]["ndcg20"]), "delta_uug_bps": _bps(m_lz["uug_fullpool"]["ndcg20"], base_m["uug_fullpool"]["ndcg20"])},
            "plus_craft_and_local_zca": {"val_w": w_clz, "metrics": m_clz, "delta_cold_bps": d_clz, "delta_uug_bps": _bps(m_clz["uug_fullpool"]["ndcg20"], base_m["uug_fullpool"]["ndcg20"])},
            "full_stack_dualgcn_craft_loczca": {
                "val_w": w_all,
                "metrics": m_stack,
                "delta_cold_bps": d_stack,
                "delta_auc_bps": _bps(m_stack["all1000_cold"]["roc_auc"], base_m["all1000_cold"]["roc_auc"]),
                "delta_uug_full_bps": _bps(m_stack["uug_fullpool"]["ndcg20"], base_m["uug_fullpool"]["ndcg20"]),
                "delta_uug_sub_bps": _bps(m_stack["uug_subpool"]["ndcg20"], base_m["uug_subpool"]["ndcg20"]),
                "delta_elec_ndcg_bps": _bps(m_stack["electronic_idm_dnb"]["ndcg20"], base_m["electronic_idm_dnb"]["ndcg20"]),
                "delta_jazz_ndcg_bps": _bps(m_stack["jazz_ambient_exp"]["ndcg20"], base_m["jazz_ambient_exp"]["ndcg20"]),
                "delta_worst100_auc_bps": _bps(m_stack["worst100"]["roc_auc"], base_m["worst100"]["roc_auc"]),
                "additivity_ratio_vs_sum_solo": additivity,
            },
        }

    # Strict 0-play-artist 20% holdout on ug1k (13,842 allowed tracks -> full K=8 k_local=128 density!)
    held_zpa_set_ug = make_zero_play_holdout(n_tracks, holdout_frac=0.20, seed=seed, track_artist_id=arts)
    held_zpa_mask_ug = np.zeros(n_tracks, dtype=bool)
    held_zpa_mask_ug[list(held_zpa_set_ug)] = True
    allow_zpa_ug = ~held_zpa_mask_ug
    assert set(np.unique(arts[allow_zpa_ug]).tolist()).isdisjoint(set(np.unique(arts[held_zpa_mask_ug]).tolist()))

    tgt_u_zpa = build_dualgcn_ppr_targets(
        t_ptr_u, t_idx_u, t_cnt_u, arts, E_audio, cfg=pcfg_ug, allow_mask=allow_zpa_ug, exclude_user_ids=ug_val_ids, mode="dualgcn_ppr"
    )
    h_u_zpa = DualGCNRidgeHead(hcfg_ug).fit(X_aud_distill_ug, tgt_u_zpa.svd_target, allow_mask=allow_zpa_ug, target_mask=tgt_u_zpa.target_mask, track_artist_id=arts)
    sv_u_dg_zpa, st_u_dg_zpa = _score_z_ug(h_u_zpa.predict(X_aud_distill_ug), am_g=allow_zpa_ug)

    lz_u_zpa = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=128, eps_ratio=0.02, seed=seed))
    lz_u_zpa.fit(E_audio, allow_mask=allow_zpa_ug, track_artist_id=arts)
    v_lz_u_zpa = lz_u_zpa.score_users(E_audio, v_train)
    t_lz_u_zpa = lz_u_zpa.score_users(E_audio, c_train)

    asp_u_zpa, _ = build_863_unsquashed_v2_aspects(ug_622b_npz, allow_zpa_ug, seed=seed)
    v_u_pa_zpa, v_u_full_zpa = score_863_bilevel_catridge(asp_u_zpa, allow_zpa_ug, v_train)
    t_u_pa_zpa, t_u_full_zpa = score_863_bilevel_catridge(asp_u_zpa, allow_zpa_ug, c_train)

    w_u_zpa_pa, _ = _tune_multi_blend_on_val(
        v_u_pa_zpa, {"dualgcn_ppr": sv_u_dg_zpa, "local_zca_k8": v_lz_u_zpa}, v_pools, v_targets, arts, cap=None
    )
    t_u_pa_zpa_st = _apply_blend(t_u_pa_zpa, {"dualgcn_ppr": st_u_dg_zpa, "local_zca_k8": t_lz_u_zpa}, w_u_zpa_pa)
    w_u_zpa_full, _ = _tune_multi_blend_on_val(
        v_u_full_zpa, {"dualgcn_ppr": sv_u_dg_zpa, "local_zca_k8": v_lz_u_zpa}, v_pools, v_targets, arts, cap=None
    )
    t_u_full_zpa_st = _apply_blend(t_u_full_zpa, {"dualgcn_ppr": st_u_dg_zpa, "local_zca_k8": t_lz_u_zpa}, w_u_zpa_full)

    strict_zpa_ug = {
        "n_held_tracks": int(held_zpa_mask_ug.sum()),
        "n_allowed_tracks": int(allow_zpa_ug.sum()),
        "local_zca_fit_stats": lz_u_zpa.fit_stats,
        "863_pa_baseline_on_held_artists": eval_ranking_slice(t_u_pa_zpa, c_pools, c_targets, arts, cap=None, item_mask=held_zpa_mask_ug),
        "863_pa_stacked_on_held_artists": eval_ranking_slice(t_u_pa_zpa_st, c_pools, c_targets, arts, cap=None, item_mask=held_zpa_mask_ug),
        "863_full_baseline_on_held_artists": eval_ranking_slice(t_u_full_zpa, c_pools, c_targets, arts, cap=None, item_mask=held_zpa_mask_ug),
        "863_full_stacked_on_held_artists": eval_ranking_slice(t_u_full_zpa_st, c_pools, c_targets, arts, cap=None, item_mask=held_zpa_mask_ug),
    }

    assert final_stacked_full_ug is not None
    depth_gate_ug_863 = _check_depth_gate(t_863_full, arts, c_pools, max_ratio=1.05, fallback_to_max_depth=True)
    depth_gate_ug_dg = assert_depth_variance_flat(sc_dg_t_ug, arts, unseen_masks=c_pools, max_ratio=1.05, fallback_to_max_depth=True)
    depth_gate_ug_lz = assert_depth_variance_flat(t_lz_ug, arts, unseen_masks=c_pools, max_ratio=1.05, fallback_to_max_depth=True)
    depth_gate_ug = _check_depth_gate(final_stacked_full_ug, arts, c_pools, max_ratio=1.05, fallback_to_max_depth=True)
    rng_null = np.random.default_rng(seed + 1999)
    noise_ug = _l2_norm(rng_null.standard_normal((n_tracks, 128)).astype(np.float32))
    er_nu, ev_nu, _ = precompute_allow_only_gram_eig(noise_ug, allow_mask=allow_mask_eval)
    sc_null_ug = woodbury_bg_ridge_scores(er_nu, ev_nu, c_train, lam=10.0, bg=3.0, zscore_output=True)
    null_ug = eval_ranking_slice(sc_null_ug, c_pools, c_targets, arts, cap=None)

    wall_s = round(time.perf_counter() - t0, 2)
    print(f"[ug1k] complete wall={wall_s:.1f}s rss={_rss_gib():.2f}GiB", flush=True)
    return {
        "wall_s": wall_s,
        "peak_rss_gib": round(_rss_gib(), 3),
        "n_tracks": n_tracks,
        "allow_mask_eval_tracks": int(allow_mask_eval.sum()),
        "craft_feature_note": (
            "ug1k disk cache lacks raw audiobox_aesthetics.npy, dynamicity_12d.npy, and omar_temporal.npy; "
            "using raw mert_L0 + student dynamics_16 (mix_db masked) + stem_active + trajectory + stream_mix_k delta"
        ),
        "local_zca_fit_stats": lz_ug.fit_stats,
        "deliverable1_5fold_strict_dualgcn": ug_5fold_dualgcn,
        "stacked_vs_863": stacked_ug,
        "strict_zero_play_artist_20pct": strict_zpa_ug,
        "hard_gates": {
            "depth_variance_flat_863_baseline": depth_gate_ug_863,
            "depth_variance_flat_dualgcn": depth_gate_ug_dg,
            "depth_variance_flat_local_zca": depth_gate_ug_lz,
            "depth_variance_flat_stacked": depth_gate_ug,
            "gaussian_noise_null": null_ug,
            "null_pass": bool(abs(null_ug["roc_auc"] - 0.50) <= 0.04 and null_ug["ndcg20"] < 0.015),
        },
        "throughput": {
            "local_zca_tracks_per_s": round(n_tracks / max(loczca_s, 1e-3), 1),
            "total_tracks_per_s": round(n_tracks / max(wall_s, 1e-3), 1),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU $0 CU probe for V5 DualGCN-PPR + Craft & Local ZCA.")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--outputs-root", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "data/v5_dualgcn_craft_probe/results.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--suite", choices=("both", "bench_p6", "ug1k"), default="both")
    args = ap.parse_args()

    t_start = time.perf_counter()
    data_root = _resolve_root(args.data_root, "data", "bench_p6")
    outputs_root = _resolve_root(args.outputs_root, "outputs", "p01_whitening_reeval")

    report: dict[str, Any] = {
        "schema": "eigenrhythm_v5_dualgcn_craft_probe_v1",
        "device": "cpu",
        "final_test_touched": False,
        "sqlite_mode": "ro",
        "seed": int(args.seed),
    }

    if args.suite in ("both", "bench_p6"):
        report["bench_p6"] = run_bench_p6_probe(data_root, outputs_root, seed=args.seed, skip_mlp=args.skip_mlp)
        gc.collect()
    if args.suite in ("both", "ug1k"):
        report["ug1k"] = run_ug1k_probe(data_root, outputs_root, seed=args.seed)
        gc.collect()

    report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    report["peak_rss_gib"] = round(_rss_gib(), 3)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[probe] wrote {args.out_json} wall={report['total_wall_s']}s peak_rss={report['peak_rss_gib']}GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
