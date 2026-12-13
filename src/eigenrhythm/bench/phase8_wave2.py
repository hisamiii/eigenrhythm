"""Phase 8 Wave 2A: Local Fast Falsification Bake-Off & Unified 4-Ruler Evaluation Suite.

Runs disciplined, leak-free falsification bake-offs on top of Wave-1 `master` (`b0acce7`)
using cached Stage-1/Stage-2 matrices (`data/phase8_wave2/`) and Radeon 8060S ROCm GPU
for neural training/eval ablations:
  - Exp 1: 100%-OOF anti-collapse `GloP-MLP500` on `ug1k` (and `bench_p6` OOF audit)
  - Exp 2: Learned soft re-normalized multi-view gating (`ReliabilityGaussianPoEGater`, `A49`)
           with mandatory `Broken-Q` permutation audit (`2606.26473`)
  - Exp 3: `A30` (`PolyNSD` / `DNSD` 4-view zero-CF audio cellular sheaf diffusion)
  - Exp 4: `A13` (`SimFSQ Engram` vs `UltraMemV2-ResMem`, `512..2048` slots, `<3ms` CPU)
           in BOTH CF-residual 5-fold prediction AND Stage-2 reranking
  - Exp 5: `A11` (`STRM` looped/recursive Stage-2 set ranker, `T=2,3,4` vs non-looped `GloP`)
  - Exp 6: `A09` (`Taste2LoRA` multi-slot hypernetwork) & `A10` (`Mini-TastePFN` & `Mini-WHALE`)
  - Exp 7: `A14` (`1-Step MeanFlow` / `DiffCold` conditional cold-start multi-hypothesis generator)
  - Exp 8: `A50` (`DealRank 16x32` listwise reranker + `AnchorQE` IPS-PRF) + `Moirai-Q` + `Condorcet-Nash`
  - Exp 9: `A18` (`KRA` temporal selective-forgetting decay + `GemiRec`) on cleaned `library.db` (`mode=ro`)
  - Unified: Wave-2A Winner Stack evaluated across ALL 4 rulers + warm-paper editorial chart.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from eigenrhythm.bench.bench_1k_p6 import (
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    compute_exposure_background_gram,
    fit_debiased_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)
from eigenrhythm.bench.personal_p6f import (
    SharedFeatureBundle,
    _pool_masked_stems_per_stem,
    _split_labels_to_neg_items,
    _split_labels_to_user_items,
    build_universe_readonly,
    connect_readonly,
)
from eigenrhythm.bench.phase6g import make_p6g_v3_config
from eigenrhythm.bench.phase8_wave1 import _eval_p6_scores
from eigenrhythm.bench.underground_1k.evaluate import (
    evaluate_ug1k_model,
    extended_rank_metrics,
    load_ug1k_corpus,
)
from eigenrhythm.config import load_config
from eigenrhythm.model.data import load_store, make_labels, primary_artist
from eigenrhythm.model.eval import _hash_holdout, metrics as personal_metrics, roc_auc as personal_roc_auc, veto_metrics
from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.phase8_wave1 import (
    GloPMLP500,
    mode_coverage_map_dpp_select,
    spherical_steer_skip,
    train_inductive_cf_projector,
    whiten_spectral_decay,
)
from eigenrhythm.model.phase8_wave2 import (
    DealRank16x32Ranker,
    GemiRecDictionary,
    MiniTastePFNRanker,
    MiniWHALERanker,
    MoiraiQuantileGloP,
    PolyNSDSheafDiffusion,
    SimFSQEngramCFResidual,
    Stage2MemoryRanker,
    STRMStage2Ranker,
    Taste2LoRAStage2Ranker,
    UltraMemV2ResMemCFResidual,
    anchor_qe_prf_score,
    compute_kra_event_weights,
    condorcet_nash_select,
    fit_reliability_poe_gater,
    moirai_pinball_aux_loss,
    pick_torch_device,
    predict_stage2_ranker,
    resolve_data_dir,
    score_multi_hypothesis_lse,
    solve_kra_temporal_ridge,
    train_meanflow_diffcold,
    train_stage2_ranker,
)
from eigenrhythm.model.reranker_v1 import splice_top_k_scores
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    solve_eb_ridge_weights_fast,
)

log = logging.getLogger(__name__)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _cpu_latency_ms_per_user(
    model: torch.nn.Module,
    X_sample: np.ndarray,
    *,
    cand_arts: np.ndarray | None = None,
    extra: dict[str, np.ndarray] | None = None,
    n_warmup: int = 3,
    n_runs: int = 8,
) -> float:
    """Measure exact CPU single-batch inference latency in ms/user."""
    model_cpu = model.cpu()
    model_cpu.eval()
    B = min(32, len(X_sample))
    xb = X_sample[:B]
    ab = cand_arts[:B] if cand_arts is not None else None
    ex = {k: v[:B] for k, v in (extra or {}).items()}
    for _ in range(n_warmup):
        predict_stage2_ranker(model_cpu, xb, cand_arts=ab, extra=ex, batch_size=B, device="cpu")
    t0 = time.perf_counter()
    for _ in range(n_runs):
        predict_stage2_ranker(model_cpu, xb, cand_arts=ab, extra=ex, batch_size=B, device="cpu")
    dt_ms = 1000.0 * (time.perf_counter() - t0) / float(n_runs * B)
    return round(dt_ms, 4)


# ---------------------------------------------------------------------------
# Fast Shared Context Loaders (reusing cached Stage-1/Stage-2 matrices!)
# ---------------------------------------------------------------------------


def _load_p6_ctx(data_dir: Path | None = None) -> dict[str, Any]:
    dd = resolve_data_dir(data_dir)
    bench_dir = dd / "bench_p6"
    w1_dir = dd / "phase8_wave1"
    w2_dir = dd / "phase8_wave2"

    pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    arts = pack.track_artist_id
    N, n_art = len(arts), int(arts.max()) + 1
    held_r6 = pack.held_r6_indices
    held_r6_set = {int(x) for x in held_r6}
    r6_train_arts = {int(arts[i]) for i in range(N) if i not in held_r6_set}

    eval_users, _, _ = sample_stratified_1k_users(bench_dir / "external_lb_100k.npz", held_r6, seed=2026)
    cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bench_dir)
    ext_tr = bench_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(ext_tr, allow_pickle=False) as d:
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        plays_p6 = np.asarray(d["train_play_sum"], dtype=np.float64)
    lt_mask = pop_p6 <= float(np.median(pop_p6[pop_p6 > 0]))

    val_users = sample_external_unseen_artist_users(ext_tr, arts, n_users=600, min_tracks=25, max_tracks=600, min_artists=12, seed=9901)
    val_pools = []
    for u in val_users:
        sm = np.zeros(n_art, dtype=bool)
        for a in u["seen_artists"]:
            sm[a] = True
        val_pools.append(np.flatnonzero(~sm[arts]))

    vp6 = dict(np.load(w1_dir / "cache_p6_views.npz", allow_pickle=False))
    neutral_emb = np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1).astype(np.float32)
    neutral_emb /= np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8

    with np.load(bench_dir / "bench_1k_cache" / "projectors_1k.npz", allow_pickle=False) as d:
        cf_warm_s = np.asarray(d["cf_c2_main_s"], dtype=np.float32)
        cf_r6_warm_s = np.asarray(d["cf_c2_r6_s"], dtype=np.float32)
    with np.load(w1_dir / "p6_a02_cf_main.npz", allow_pickle=False) as d:
        cf_ind_g = np.asarray(d["cf_ind_g"], dtype=np.float32)
        cf_deql_s = np.asarray(d["cf_deql_s"], dtype=np.float32)
    with np.load(w1_dir / "p6_a02_cf_r6.npz", allow_pickle=False) as d:
        cf_r6_ind_g = np.asarray(d["cf_r6_ind_g"], dtype=np.float32)
    with np.load(w1_dir / "p6_a02_fold5.npz", allow_pickle=False) as d:
        f5_a02 = {k: d[k] for k in d.files}

    s1 = dict(np.load(w2_dir / "p6_s1_cache.npz", allow_pickle=False))
    s2 = dict(np.load(w2_dir / "p6_s2_cache.npz", allow_pickle=False))
    f5 = dict(np.load(w2_dir / "p6_fold5_cache.npz", allow_pickle=False))

    # Pre-build strict 5-fold user targets & pools for fast (<1s) 5-fold eval!
    f5_meta = []
    for fi in range(5):
        f_arts = f5_a02[f"f_arts_{fi}"]
        pools_i, tgts_i, sticky_i = [], [], []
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
            sm = np.zeros(n_art, dtype=bool)
            for a in arts[f_tr_i]:
                sm[int(a)] = True
            pools_i.append(np.flatnonzero(~sm[arts]))
            tg = {int(t) for t in all_i[in_f]}
            tgts_i.append(tg)
            sticky_i.append({int(t) for t in all_i[in_f] if float(all_w[all_i == t][0]) >= math.log(4.0) - 1e-3})
        f5_meta.append({"pools": pools_i, "tgts": tgts_i, "sticky": sticky_i})

    return {
        "dd": dd, "bench_dir": bench_dir, "w1_dir": w1_dir, "w2_dir": w2_dir,
        "arts": arts, "N": N, "n_art": n_art, "held_r6": held_r6, "held_r6_set": held_r6_set,
        "r6_train_arts": r6_train_arts, "eval_users": eval_users, "val_users": val_users,
        "val_pools": val_pools, "cat_meta": cat_meta, "track_dom_genre": track_dom_genre,
        "pop_p6": pop_p6, "plays_p6": plays_p6, "lt_mask": lt_mask,
        "vp6": vp6, "neutral_emb": neutral_emb, "cf_warm_s": cf_warm_s, "cf_r6_warm_s": cf_r6_warm_s,
        "cf_ind_g": cf_ind_g, "cf_deql_s": cf_deql_s, "cf_r6_ind_g": cf_r6_ind_g,
        "f5_a02": f5_a02, "s1": s1, "s2": s2, "f5": f5, "f5_meta": f5_meta,
    }


def _load_ug1k_ctx(data_dir: Path | None = None, seed: int = 7) -> dict[str, Any]:
    dd = resolve_data_dir(data_dir)
    bench_dir = dd / "bench_underground_1k"
    w1_dir = dd / "phase8_wave1"
    w2_dir = dd / "phase8_wave2"

    corpus = load_ug1k_corpus(bench_dir, r6_seed=seed)
    arts = corpus["track_artist_id"]
    N, n_art, U = corpus["N"], corpus["A"], corpus["U"]
    ext_npz = bench_dir / "external_lb_underground.npz"
    with np.load(ext_npz, allow_pickle=False) as d:
        pop_ug = np.zeros(N, dtype=np.float64)
        np.add.at(pop_ug, np.asarray(d["t_idx"], dtype=np.int64), 1.0)

    ext_tr_u = sample_external_unseen_artist_users(ext_npz, arts, n_users=4400, min_tracks=14, max_tracks=600, min_artists=8, seed=7701)
    ug_val_ext = ext_tr_u[:400]
    val_pools = []
    for u in ug_val_ext:
        sm = np.zeros(n_art, dtype=bool)
        for a in u["seen_artists"]:
            sm[a] = True
        val_pools.append(np.flatnonzero(~sm[arts]))

    vug = dict(np.load(w1_dir / "cache_ug1k_views.npz", allow_pickle=False))
    with np.load(w1_dir / "ug1k_a02_cf_main.npz", allow_pickle=False) as d:
        cf_deql_s = np.asarray(d["cf_deql_s"], dtype=np.float32)
        cf_ind_g = np.asarray(d["cf_ind_g"], dtype=np.float32)
    with np.load(w1_dir / "ug1k_a02_cf_r6.npz", allow_pickle=False) as d:
        cf_r6_deql_s = np.asarray(d["cf_r6_deql_s"], dtype=np.float32)
        cf_r6_ind_g = np.asarray(d["cf_r6_ind_g"], dtype=np.float32)
    with np.load(w1_dir / "ug1k_a02_fold5.npz", allow_pickle=False) as d:
        uf5_a02 = {k: d[k] for k in d.files}

    s1 = dict(np.load(w2_dir / "ug1k_s1_cache.npz", allow_pickle=False))
    s2 = dict(np.load(w2_dir / "ug1k_s2_cache.npz", allow_pickle=False))
    f5 = dict(np.load(w2_dir / "ug1k_fold5_cache.npz", allow_pickle=False))

    # Build strict 5-fold metadata for fast (<1.5s) 5-fold eval
    f5_meta = []
    for fi in range(5):
        excl_a = {int(x) for x in uf5_a02[f"f_arts_{fi}"]}
        pools_i, tgts_i, sticky_i = [], [], []
        for u in corpus["users"]:
            tr_ev = [(ts, idx) for ts, idx in u.listens if int(arts[idx]) not in excl_a]
            te_tr = {idx for _, idx in u.listens if int(arts[idx]) in excl_a}
            if len(tr_ev) < 10 or not te_tr:
                continue
            sm = np.zeros(n_art, dtype=bool)
            for _, idx in tr_ev:
                sm[int(arts[idx])] = True
            pools_i.append(np.flatnonzero(~sm[arts]))
            tgts_i.append(te_tr)
            pc = Counter(idx for _, idx in u.listens)
            sticky_i.append({idx for idx in te_tr if pc[idx] >= 3})
        f5_meta.append({"pools": pools_i, "tgts": tgts_i, "sticky": sticky_i})

    return {
        "dd": dd, "bench_dir": bench_dir, "w1_dir": w1_dir, "w2_dir": w2_dir,
        "corpus": corpus, "arts": arts, "N": N, "n_art": n_art, "U": U,
        "pop_ug": pop_ug, "ug_val_ext": ug_val_ext, "val_pools": val_pools,
        "vug": vug, "neutral_emb": vug["neutral_emb"], "cf_deql_s": cf_deql_s, "cf_ind_g": cf_ind_g,
        "cf_r6_deql_s": cf_r6_deql_s, "cf_r6_ind_g": cf_r6_ind_g,
        "uf5_a02": uf5_a02, "s1": s1, "s2": s2, "f5": f5, "f5_meta": f5_meta,
    }


def _eval_p6_5fold_stage2(
    ctx: dict[str, Any],
    model: torch.nn.Module,
    *,
    alpha: float = 0.85,
    extra_fn: Any = None,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Fast (~1.5s) exact full-pool 5-fold 0-play-artist eval for any Stage-2 model on `bench_p6`."""
    arts = ctx["arts"]
    plays_p6 = ctx["plays_p6"]
    f5 = ctx["f5"]
    f5_meta = ctx["f5_meta"]
    nd_l, st_l, ips_l = [], [], []
    for fi in range(5):
        sc_s1 = f5[f"sc_s1_f{fi}"].astype(np.float32)
        X_fi = f5[f"X_f{fi}"].astype(np.float32)
        A_fi = f5[f"A_f{fi}"].astype(np.int64)
        C_fi = f5[f"C_f{fi}"].astype(np.int64)
        ex_fi = extra_fn(fi, f5, ctx) if extra_fn is not None else None
        preds = predict_stage2_ranker(model, X_fi, cand_arts=A_fi, extra=ex_fi, batch_size=256, device=device)
        sc_s2 = splice_top_k_scores(sc_s1, [C_fi[j] for j in range(len(C_fi))], preds, alpha=alpha)
        meta = f5_meta[fi]
        for j in range(len(C_fi)):
            pool = meta["pools"][j]
            tg = meta["tgts"][j]
            top = fast_rank_subset_artist_capped(sc_s2[j], pool, arts, top_k=20, max_per_artist=2)
            nd_l.append(extended_rank_metrics(top, tg)["ndcg@20"])
            ips_l.append(ips_debiased_ndcg_at_k(top, tg, plays_p6, k=20))
            if meta["sticky"][j]:
                st_l.append(extended_rank_metrics(top, meta["sticky"][j])["ndcg@20"])
    return {
        "n_evals": len(nd_l),
        "cold_ndcg@20": round(float(np.mean(nd_l)), 5),
        "sticky_ndcg@20": round(float(np.mean(st_l)), 5),
        "ips_ndcg@20": round(float(np.mean(ips_l)), 5),
    }


def _eval_ug1k_5fold_stage2(
    ctx: dict[str, Any],
    model: torch.nn.Module,
    *,
    alpha: float = 0.85,
    extra_fn: Any = None,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Fast (~2s) exact full-pool 5-fold 0-play-artist eval for any Stage-2 model on `ug1k`."""
    corpus = ctx["corpus"]
    ips_plays = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
    f5 = ctx["f5"]
    f5_meta = ctx["f5_meta"]
    nd_l, st_l, ips_l, hit_l = [], [], [], []
    for fi in range(5):
        sc_s1 = f5[f"sc_s1_f{fi}"].astype(np.float32)
        X_fi = f5[f"X_f{fi}"].astype(np.float32)
        A_fi = f5[f"A_f{fi}"].astype(np.int64)
        C_fi = f5[f"C_f{fi}"].astype(np.int64)
        ex_fi = extra_fn(fi, f5, ctx) if extra_fn is not None else None
        preds = predict_stage2_ranker(model, X_fi, cand_arts=A_fi, extra=ex_fi, batch_size=256, device=device)
        sc_s2 = splice_top_k_scores(sc_s1, [C_fi[j] for j in range(len(C_fi))], preds, alpha=alpha)
        meta = f5_meta[fi]
        for j in range(len(C_fi)):
            pool = meta["pools"][j]
            tg = meta["tgts"][j]
            top = fast_rank_subset(sc_s2[j], pool, top_k=20)
            rm = extended_rank_metrics(top, tg)
            nd_l.append(rm["ndcg@20"])
            hit_l.append(rm["hit@20"])
            ips_l.append(ips_debiased_ndcg_at_k(top, tg, ips_plays, k=20))
            if meta["sticky"][j]:
                st_l.append(extended_rank_metrics(top, meta["sticky"][j])["ndcg@20"])
    return {
        "n_evals": len(nd_l),
        "cold_ndcg@20": round(float(np.mean(nd_l)), 5),
        "sticky_ndcg@20": round(float(np.mean(st_l)), 5),
        "ips_ndcg@20": round(float(np.mean(ips_l)), 5),
        "hit@20": round(float(np.mean(hit_l)), 5),
    }


def _eval_val_scores_fast(
    scores: np.ndarray,
    val_users: list[dict],
    val_pools: list[np.ndarray],
    arts: np.ndarray,
    *,
    cap: int | None = 2,
    plays: np.ndarray | None = None,
) -> dict[str, float]:
    """Quick exact evaluation on internal validation users (`cap=2` or `Peak`, + `R@200`, + `IPS`)."""
    nds, r200s, ipss = [], [], []
    for i, u in enumerate(val_users):
        pool = val_pools[i]
        tgts = u["test_tracks"]
        if not tgts or len(pool) == 0:
            continue
        top200 = fast_rank_subset(scores[i], pool, top_k=200)
        if cap is not None and cap > 0:
            top20 = fast_rank_subset_artist_capped(scores[i], pool, arts, top_k=20, max_per_artist=cap)
        else:
            top20 = top200[:20]
        nds.append(extended_rank_metrics(top20, tgts)["ndcg@20"])
        r200s.append(sum(1 for x in top200 if int(x) in tgts) / float(len(tgts)))
        if plays is not None:
            ipss.append(ips_debiased_ndcg_at_k(top20, tgts, plays, k=20))
    out = {"ndcg@20": round(float(np.mean(nds)), 5), "recall@200": round(float(np.mean(r200s)), 5)}
    if ipss:
        out["ips_ndcg@20"] = round(float(np.mean(ipss)), 5)
    return out


def _eval_p6_stage2_quick(
    ctx: dict[str, Any],
    model: torch.nn.Module,
    *,
    alpha: float = 0.85,
    extra_val: dict[str, np.ndarray] | None = None,
    extra_te: dict[str, np.ndarray] | None = None,
    extra_r6: dict[str, np.ndarray] | None = None,
    extra_f5_fn: Any = None,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate a Stage-2 model on `bench_p6` internal val, 1k eval (cap2 + peak), R6, and 5-fold."""
    s1, s2 = ctx["s1"], ctx["s2"]
    arts = ctx["arts"]

    # 1. Internal val (disjoint!)
    p_val = predict_stage2_ranker(model, s2["X_val"], cand_arts=s2["A_val"], extra=extra_val, device=device)
    sp_val = splice_top_k_scores(s1["base_s1_val"], [s2["C_val"][i] for i in range(len(s2["C_val"]))], p_val, alpha=alpha)
    val_c2 = _eval_val_scores_fast(sp_val, ctx["val_users"], ctx["val_pools"], arts, cap=2, plays=ctx["plays_p6"])
    val_pk = _eval_val_scores_fast(sp_val, ctx["val_users"], ctx["val_pools"], arts, cap=None, plays=ctx["plays_p6"])
    val_d = (p_val - p_val.mean(axis=1, keepdims=True)) / (p_val.std(axis=1, keepdims=True) + 1e-6) - s2["X_val"][:, :, 0]
    corr_aud = float(np.corrcoef(val_d.ravel(), s2["PA_val"].ravel())[0, 1])

    # 2. 1,000 test users (cap=2 and Peak) + R6
    p_te = predict_stage2_ranker(model, s2["X_te"], cand_arts=s2["A_te"], extra=extra_te, device=device)
    p_r6 = predict_stage2_ranker(model, s2["X_r6"], cand_arts=s2["A_r6"], extra=extra_r6, device=device)
    sp_te = splice_top_k_scores(s1["base_s1_eval"], [s2["C_te"][i] for i in range(len(s2["C_te"]))], p_te, alpha=alpha)
    sp_r6 = splice_top_k_scores(s1["base_s1_r6"], [s2["C_r6"][i] for i in range(len(s2["C_r6"]))], p_r6, alpha=alpha)

    r_c2, _ = _eval_p6_scores(
        sp_te, ctx["eval_users"], arts, ctx["plays_p6"], ctx["lt_mask"], ctx["neutral_emb"], ctx["track_dom_genre"],
        sc_r6=sp_r6, held_r6=ctx["held_r6"], r6_seen_art_set=ctx["r6_train_arts"], max_per_artist=2, n_boot=100,
    )
    r_pk, _ = _eval_p6_scores(
        sp_te, ctx["eval_users"], arts, ctx["plays_p6"], ctx["lt_mask"], ctx["neutral_emb"], ctx["track_dom_genre"],
        sc_r6=sp_r6, held_r6=ctx["held_r6"], r6_seen_art_set=ctx["r6_train_arts"], max_per_artist=None, n_boot=100,
    )

    # 3. Strict 5-fold 0-play-artist
    f5_m = _eval_p6_5fold_stage2(ctx, model, alpha=alpha, extra_fn=extra_f5_fn, device=device)
    lat_ms = _cpu_latency_ms_per_user(model, s2["X_val"], cand_arts=s2["A_val"], extra=extra_val)

    c2_c = r_c2["cold_unseen_artist"]
    pk_c = r_pk["cold_unseen_artist"]
    return {
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "cpu_ms_per_user": lat_ms,
        "val_cap2": val_c2["ndcg@20"],
        "val_peak": val_pk["ndcg@20"],
        "val_ips": val_c2["ips_ndcg@20"],
        "corr_delta_audio": round(corr_aud, 4),
        "p6_1k_cap2": round(float(c2_c["ndcg@20"]["mean"]), 5),
        "p6_1k_macro": round(float(c2_c["macro_bucket_ndcg@20"]), 5),
        "p6_1k_peak": round(float(pk_c["ndcg@20"]["mean"]), 5),
        "p6_1k_ips_cap2": round(float(c2_c["ips_cold_ndcg@20"]["mean"]), 5),
        "p6_1k_ips_peak": round(float(pk_c["ips_cold_ndcg@20"]["mean"]), 5),
        "p6_1k_r6_peak": round(float(r_pk["zero_play_r6"]["ndcg@20"]["mean"]), 5),
        "p6_1k_sticky_cap2": round(float(r_c2["sticky_p3"]["ndcg@20"]["mean"]), 5),
        "p6_1k_by_bucket": c2_c["by_bucket_ndcg@20"],
        "p6_1k_by_genre": c2_c["by_genre_ndcg@20"],
        "strict_5fold": f5_m,
    }


def _eval_ug1k_stage2_quick(
    ctx: dict[str, Any],
    model: torch.nn.Module,
    *,
    alpha: float = 0.85,
    extra_val: dict[str, np.ndarray] | None = None,
    extra_t: dict[str, np.ndarray] | None = None,
    extra_c: dict[str, np.ndarray] | None = None,
    extra_r: dict[str, np.ndarray] | None = None,
    extra_f5_fn: Any = None,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate a Stage-2 model on `ug1k` internal val, 1k eval (Peak + cap2), genres, tiers, and 5-fold."""
    s1, s2 = ctx["s1"], ctx["s2"]
    arts = ctx["arts"]
    corpus = ctx["corpus"]
    ips_plays = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]

    p_val = predict_stage2_ranker(model, s2["X_u_val"], cand_arts=s2["A_u_val"], extra=extra_val, device=device)
    sp_val = splice_top_k_scores(s1["s1_val"], [s2["C_u_val"][i] for i in range(len(s2["C_u_val"]))], p_val, alpha=alpha)
    val_pk = _eval_val_scores_fast(sp_val, ctx["ug_val_ext"], ctx["val_pools"], arts, cap=None, plays=ips_plays)
    val_d = (p_val - p_val.mean(axis=1, keepdims=True)) / (p_val.std(axis=1, keepdims=True) + 1e-6) - s2["X_u_val"][:, :, 0]
    corr_aud = float(np.corrcoef(val_d.ravel(), s2["PA_u_val"].ravel())[0, 1])

    # Also check OOF val!
    p_voof = predict_stage2_ranker(model, s2["X_u_val_oof"].astype(np.float32), cand_arts=s2["A_u_val_oof"], extra=None, device=device)
    voof_nd = float(np.mean([
        extended_rank_metrics(np.argsort(-p_voof[i])[:20], set(np.flatnonzero(s2["Y_u_val_oof"][i] > 0).tolist()))["ndcg@20"]
        for i in range(len(p_voof)) if np.any(s2["Y_u_val_oof"][i] > 0)
    ]))

    pt = predict_stage2_ranker(model, s2["X_ug_t"], cand_arts=s2["A_ug_t"], extra=extra_t, device=device)
    pc = predict_stage2_ranker(model, s2["X_ug_c"], cand_arts=s2["A_ug_c"], extra=extra_c, device=device)
    pr = predict_stage2_ranker(model, s2["X_ug_r"], cand_arts=s2["A_ug_r"], extra=extra_r, device=device)
    st = splice_top_k_scores(s1["s1_t"], [s2["C_ug_t"][i] for i in range(len(s2["C_ug_t"]))], pt, alpha=alpha)
    sc = splice_top_k_scores(s1["s1_c"], [s2["C_ug_c"][i] for i in range(len(s2["C_ug_c"]))], pc, alpha=alpha)
    sr = splice_top_k_scores(s1["s1_r"], [s2["C_ug_r"][i] for i in range(len(s2["C_ug_r"]))], pr, alpha=alpha)

    r_pk, pg, ptier, _ = evaluate_ug1k_model(corpus, ctx["neutral_emb"], temporal_scores=st, cold_scores=sc, r6_scores=sr, max_per_artist=None, n_boot=100)
    f5_m = _eval_ug1k_5fold_stage2(ctx, model, alpha=alpha, extra_fn=extra_f5_fn, device=device)
    lat_ms = _cpu_latency_ms_per_user(model, s2["X_u_val"], cand_arts=s2["A_u_val"], extra=extra_val)

    cd = r_pk["cold_unseen_artist"]
    return {
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "cpu_ms_per_user": lat_ms,
        "val_peak": val_pk["ndcg@20"],
        "val_ips": val_pk["ips_ndcg@20"],
        "val_oof_ndcg20": round(voof_nd, 5),
        "corr_delta_audio": round(corr_aud, 4),
        "ug1k_cold": round(float(cd["ndcg@20"]["mean"]), 5),
        "ug1k_ultra_5_40": round(float(ptier["ultra_underground"]["cold_ndcg@20"]["mean"]), 5),
        "ug1k_indie_41_500": round(float(ptier["indie_underground"]["cold_ndcg@20"]["mean"]), 5),
        "ug1k_ips": round(float(cd["ips_cold_ndcg@20"]["mean"]), 5),
        "ug1k_r6": round(float(r_pk["zero_play_cold_start"]["ndcg@20"]["mean"]), 5),
        "ug1k_auc": round(float(cd["roc_auc"]["mean"]), 5),
        "ug1k_cov20_pct": round(100.0 * float(cd["catalog_coverage@20"]), 3),
        "ug1k_by_genre": {g: round(float(v["cold_ndcg@20"]["mean"]), 5) for g, v in pg.items()},
        "strict_5fold": f5_m,
    }


# ---------------------------------------------------------------------------
# Helpers for Taste2LoRA (`A09`) & Mini-TastePFN (`A10`) Coordinate-Free Features
# ---------------------------------------------------------------------------


def _build_hist_stats_coord_free(
    h_idx: np.ndarray,
    h_w: np.ndarray,
    h_mask: np.ndarray,
    embs_dict: dict[str, np.ndarray],
    atyp_c2: np.ndarray,
    atyp_mu: np.ndarray,
    arts: np.ndarray,
) -> np.ndarray:
    """Build 8-d coordinate-invariant per-history-item features `(U, L_h, 8)` for `Taste2LoRA`."""
    U, L_h = h_idx.shape
    out = np.zeros((U, L_h, 8), dtype=np.float32)
    E_cf = embs_dict["cf"]
    E_mu = embs_dict["mu"]
    E_c2 = embs_dict["c2"]
    E_me = embs_dict["mert"]
    for u in range(U):
        m = h_mask[u]
        if not np.any(m):
            continue
        ix = h_idx[u, m]
        w = h_w[u, m]
        wn = w / (w.sum() + 1e-6)
        # Per-item cosine to user weighted centroid in each stream (100% coordinate-invariant!)
        for ci, E in enumerate((E_cf, E_mu, E_c2, E_me)):
            Xu = E[ix]
            cen = wn @ Xu
            cen /= np.linalg.norm(cen) + 1e-8
            out[u, m, ci] = (Xu @ cen).astype(np.float32)
        out[u, m, 4] = np.log1p(w).astype(np.float32)
        out[u, m, 5] = atyp_c2[ix].astype(np.float32)
        out[u, m, 6] = atyp_mu[ix].astype(np.float32)
        # Within-history artist multiplicity fraction
        a_u = arts[ix]
        _, inv, cnt = np.unique(a_u, return_inverse=True, return_counts=True)
        out[u, m, 7] = (cnt[inv] / float(max(len(ix), 1))).astype(np.float32)
    return out


def _build_pair_sims_coord_free(
    cands: np.ndarray,
    h_idx: np.ndarray,
    h_w: np.ndarray,
    h_mask: np.ndarray,
    embs_dict: dict[str, np.ndarray],
    *,
    device: torch.device | str = "cuda",
) -> np.ndarray:
    """Compute coordinate-free `(U, K, L_h, 5)` candidate-to-history multi-stream cosines on GPU!"""
    dev = torch.device(device)
    U, K = cands.shape
    L_h = h_idx.shape[1]
    out = np.zeros((U, K, L_h, 5), dtype=np.float16)
    E_cf = torch.from_numpy(embs_dict["cf"]).to(dev)
    E_mu = torch.from_numpy(embs_dict["mu"]).to(dev)
    E_c2 = torch.from_numpy(embs_dict["c2"]).to(dev)
    E_me = torch.from_numpy(embs_dict["mert"]).to(dev)

    with torch.no_grad():
        for i0 in range(0, U, 128):
            i1 = min(U, i0 + 128)
            cb = torch.from_numpy(cands[i0:i1].astype(np.int64)).to(dev)  # (B, K)
            hb = torch.from_numpy(h_idx[i0:i1].astype(np.int64)).to(dev)  # (B, L_h)
            wb = torch.from_numpy(np.log1p(h_w[i0:i1]).astype(np.float32)).to(dev)  # (B, L_h)
            mb = torch.from_numpy(h_mask[i0:i1]).to(dev)  # (B, L_h)
            B = cb.shape[0]
            s_list = []
            for E in (E_cf, E_mu, E_c2, E_me):
                Ec = E[cb]  # (B, K, D)
                Eh = E[hb]  # (B, L_h, D)
                sim = torch.bmm(Ec, Eh.transpose(1, 2))  # (B, K, L_h)
                sim = sim * mb.unsqueeze(1).float()
                s_list.append(sim)
            w_feat = (wb.unsqueeze(1).expand(B, K, L_h)) * mb.unsqueeze(1).float()
            s_list.append(w_feat)
            out[i0:i1] = torch.stack(s_list, dim=-1).half().cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Experiment 1: 100%-OOF Anti-Collapse `GloP-MLP500` on `ug1k` (and `bench_p6`)
# ---------------------------------------------------------------------------


def run_exp1_oof_anticollapse(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Exp 1: Test 100%-OOF + `audio_corr_penalty` on `ug1k` (and `bench_p6` OOF sweep)."""
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [EXP 1] 100%%-OOF Anti-Collapse GloP-MLP500 on ug1k & bench_p6 (device=%s) ===", dev)

    s2_ug = ug["s2"]
    n_h = len(s2_ug["X_u_main"])
    ug_res: dict[str, Any] = {}

    ug_configs = [
        ("ug_glop_50_50_w1", "50_50", 0.0, 0.35),
        ("ug_glop_50_50_acp025", "50_50", 0.25, 0.35),
        ("ug_glop_75_25_acp025", "75_25", 0.25, 0.35),
        ("ug_glop_100oof_acp000", "100_oof", 0.0, 0.35),
        ("ug_glop_100oof_acp025", "100_oof", 0.25, 0.35),
        ("ug_glop_100oof_acp050", "100_oof", 0.50, 0.35),
    ]
    for name, mix, acp, cf_drop in ug_configs:
        if mix == "50_50":
            X_tr = np.concatenate([s2_ug["X_u_oof"][:n_h], s2_ug["X_u_main"]], axis=0).astype(np.float32)
            Y_tr = np.concatenate([s2_ug["Y_u_oof"][:n_h], s2_ug["Y_u_main"]], axis=0).astype(np.float32)
            A_tr = np.concatenate([s2_ug["A_u_oof"][:n_h], s2_ug["A_u_main"]], axis=0).astype(np.int64)
            PA_tr = np.concatenate([s2_ug["PA_u_oof"][:n_h], s2_ug["PA_u_main"]], axis=0).astype(np.float32)
            IPS_tr = np.concatenate([s2_ug["IPS_u_oof"][:n_h], s2_ug["IPS_u_main"]], axis=0).astype(np.float32)
        elif mix == "75_25":
            n_m = n_h // 2
            X_tr = np.concatenate([s2_ug["X_u_oof"][: 2 * n_h - n_m], s2_ug["X_u_main"][:n_m]], axis=0).astype(np.float32)
            Y_tr = np.concatenate([s2_ug["Y_u_oof"][: 2 * n_h - n_m], s2_ug["Y_u_main"][:n_m]], axis=0).astype(np.float32)
            A_tr = np.concatenate([s2_ug["A_u_oof"][: 2 * n_h - n_m], s2_ug["A_u_main"][:n_m]], axis=0).astype(np.int64)
            PA_tr = np.concatenate([s2_ug["PA_u_oof"][: 2 * n_h - n_m], s2_ug["PA_u_main"][:n_m]], axis=0).astype(np.float32)
            IPS_tr = np.concatenate([s2_ug["IPS_u_oof"][: 2 * n_h - n_m], s2_ug["IPS_u_main"][:n_m]], axis=0).astype(np.float32)
        else:
            X_tr = s2_ug["X_u_oof"].astype(np.float32)
            Y_tr = s2_ug["Y_u_oof"].astype(np.float32)
            A_tr = s2_ug["A_u_oof"].astype(np.int64)
            PA_tr = s2_ug["PA_u_oof"].astype(np.float32)
            IPS_tr = s2_ug["IPS_u_oof"].astype(np.float32)

        # Validate on OOF val when 100% OOF, or warm val when mixed (both reported!)
        val_X = s2_ug["X_u_val_oof"].astype(np.float32) if mix == "100_oof" else s2_ug["X_u_val"]
        val_Y = s2_ug["Y_u_val_oof"].astype(np.float32) if mix == "100_oof" else s2_ug["Y_u_val"]
        val_A = s2_ug["A_u_val_oof"].astype(np.int64) if mix == "100_oof" else s2_ug["A_u_val"]

        m = GloPMLP500(X_tr.shape[-1], hidden_dim=64, dropout=0.25)
        m, info = train_stage2_ranker(
            m, X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
            X_val=val_X, y_val=val_Y, cand_arts_val=val_A,
            cf_dropout_prob=cf_drop, cap=2, mult_ips_target=0.35,
            audio_corr_penalty=acp, audio_corr_floor=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
        )
        ev = _eval_ug1k_stage2_quick(ug, m, alpha=0.85, device=dev)
        ev["train_info"] = info
        ug_res[name] = ev
        log.info(
            "  [EXP1 ug1k] %-24s | val=%.4f val_oof=%.4f corr=%.3f | cold=%.4f ultra=%.4f jazz=%.4f folk=%.4f ips=%.4f | 5f=%.4f (stk=%.4f)",
            name, ev["val_peak"], ev["val_oof_ndcg20"], ev["corr_delta_audio"],
            ev["ug1k_cold"], ev["ug1k_ultra_5_40"], ev["ug1k_by_genre"].get("jazz_ambient_exp", 0.0),
            ev["ug1k_by_genre"].get("folk_psych_world", 0.0), ev["ug1k_ips"],
            ev["strict_5fold"]["cold_ndcg@20"], ev["strict_5fold"]["sticky_ndcg@20"],
        )

    # Also check bench_p6: 50/50 baseline vs 50/50 + acp vs 100%-OOF + acp
    s2_p6 = p6["s2"]
    p6_res: dict[str, Any] = {}
    for name, mix, acp in (
        ("p6_glop_50_50_w1", "50_50", 0.0),
        ("p6_glop_50_50_acp025", "50_50", 0.25),
        ("p6_glop_100oof_acp025", "100_oof", 0.25),
    ):
        if mix == "50_50":
            X_tr = np.concatenate([s2_p6["X_tr_oof"], s2_p6["X_tr_main"]], axis=0).astype(np.float32)
            Y_tr = np.concatenate([s2_p6["Y_tr_oof"], s2_p6["Y_tr_main"]], axis=0).astype(np.float32)
            A_tr = np.concatenate([s2_p6["A_tr_oof"], s2_p6["A_tr_main"]], axis=0).astype(np.int64)
            PA_tr = np.concatenate([s2_p6["PA_tr_oof"], s2_p6["PA_tr_main"]], axis=0).astype(np.float32)
            IPS_tr = np.concatenate([s2_p6["IPS_tr_oof"], s2_p6["IPS_tr_main"]], axis=0).astype(np.float32)
            vX, vY, vA = s2_p6["X_val"], s2_p6["Y_val"], s2_p6["A_val"]
        else:
            X_tr = s2_p6["X_tr_oof"].astype(np.float32)
            Y_tr = s2_p6["Y_tr_oof"].astype(np.float32)
            A_tr = s2_p6["A_tr_oof"].astype(np.int64)
            PA_tr = s2_p6["PA_tr_oof"].astype(np.float32)
            IPS_tr = s2_p6["IPS_tr_oof"].astype(np.float32)
            vX = s2_p6["X_val_oof"].astype(np.float32)
            vY = s2_p6["Y_val_oof"].astype(np.float32)
            vA = s2_p6["A_val_oof"].astype(np.int64)
        m = GloPMLP500(X_tr.shape[-1], hidden_dim=64, dropout=0.25)
        m, info = train_stage2_ranker(
            m, X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
            X_val=vX, y_val=vY, cand_arts_val=vA,
            cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
            audio_corr_penalty=acp, audio_corr_floor=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
        )
        ev = _eval_p6_stage2_quick(p6, m, alpha=0.85, device=dev)
        ev["train_info"] = info
        p6_res[name] = ev
        log.info(
            "  [EXP1 p6]   %-24s | val_c2=%.4f corr=%.3f | cap2=%.4f macro=%.4f peak=%.4f ips=%.4f | 5f=%.4f (stk=%.4f)",
            name, ev["val_cap2"], ev["corr_delta_audio"],
            ev["p6_1k_cap2"], ev["p6_1k_macro"], ev["p6_1k_peak"], ev["p6_1k_ips_peak"],
            ev["strict_5fold"]["cold_ndcg@20"], ev["strict_5fold"]["sticky_ndcg@20"],
        )

    out = {"ug1k": ug_res, "bench_p6": p6_res}
    _atomic_write_json(p6["w2_dir"] / "exp1_oof_anticollapse.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 2: Learned Soft Re-Normalized Multi-View Gating (A49 RelPoE + Broken-Q)
# ---------------------------------------------------------------------------


def run_exp2_soft_poe_gating(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Exp 2: Falsify Learned Soft Re-Normalized Multi-View Gaussian PoE + Broken-Q audit (`A49`)."""
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [EXP 2] Soft Re-Normalized Multi-View Gaussian PoE Gating + Broken-Q Audit ===")

    # --- bench_p6 (W1-BUG-2 fix: feed depth-variance-preserved s1_loo, NEVER raw 2.32x-inflated s1_ar!) ---
    s1_p6 = p6["s1"]
    arts_p6 = p6["arts"]
    val_loo_vp = combine_track_and_artist_coherence(s1_p6["val_tr"].astype(np.float32), s1_p6["val_ar"].astype(np.float32), arts_p6, beta=0.45, tau=0.0, variance_preserve=True)
    ev_loo_vp = combine_track_and_artist_coherence(s1_p6["s1_tr"].astype(np.float32), s1_p6["s1_ar"].astype(np.float32), arts_p6, beta=0.45, tau=0.0, variance_preserve=True)
    r6_loo_vp = combine_track_and_artist_coherence(s1_p6["s1_r6_tr"].astype(np.float32), s1_p6["s1_r6_ar"].astype(np.float32), arts_p6, beta=0.45, tau=0.0, variance_preserve=True)

    vnames_p6 = ["cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s", "loo_varpres", "dbsn"]
    val_views_p6 = [s1_p6[f"val_v_{k}"].astype(np.float32) for k in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s")] + [
        val_loo_vp, s1_p6["val_dbsn"].astype(np.float32),
    ]
    ev_views_p6 = [s1_p6[f"ev_v_{k}"].astype(np.float32) for k in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s")] + [
        ev_loo_vp, s1_p6["s1_dbsn"].astype(np.float32),
    ]
    r6_views_p6 = [s1_p6[f"r6_v_{k}"].astype(np.float32) for k in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s")] + [
        r6_loo_vp, s1_p6["s1_r6_dbsn"].astype(np.float32),
    ]
    init_w_p6 = np.array([0.36, 0.14, 0.08, 0.03, 0.06, 0.07, 0.21, 0.05], dtype=np.float32)

    gater_p6, g_info_p6 = fit_reliability_poe_gater(
        val_views_p6, s1_p6["u_ctx_val"], s1_p6["i_ctx_main"],
        [u["test_tracks"] for u in p6["val_users"]], p6["val_pools"],
        init_weights=init_w_p6, epochs=30, lr=3e-3, weight_decay=0.06, entropy_reg=0.015, seed=seed, device=dev,
    )
    sc_val_poe, wstat_val = gater_p6.score_full_catalog(val_views_p6, s1_p6["u_ctx_val"], s1_p6["i_ctx_main"], device=dev)
    sc_val_bq, _ = gater_p6.score_full_catalog(val_views_p6, s1_p6["u_ctx_val"], s1_p6["i_ctx_main"], shuffle_reliability=True, device=dev)
    sc_ev_poe, wstat_ev = gater_p6.score_full_catalog(ev_views_p6, s1_p6["u_ctx_ev"], s1_p6["i_ctx_main"], device=dev)
    sc_ev_bq, _ = gater_p6.score_full_catalog(ev_views_p6, s1_p6["u_ctx_ev"], s1_p6["i_ctx_main"], shuffle_reliability=True, device=dev)
    sc_r6_poe, _ = gater_p6.score_full_catalog(r6_views_p6, s1_p6["u_ctx_r6"], s1_p6["i_ctx_r6"], device=dev)

    # Clean debiased RidgeRank baseline (using variance-preserved val_loo_vp instead of raw ar!)
    from eigenrhythm.model.phase8_wave1 import XViewRankFuser
    xvr_clean = XViewRankFuser.fit(
        [s1_p6["val_tr"].astype(np.float32), val_loo_vp, s1_p6["val_aud"].astype(np.float32), s1_p6["val_dbsn"].astype(np.float32)],
        [u["test_tracks"] for u in p6["val_users"]], p6["val_pools"],
        k_overlap=200, k_sample=400, l2_reg=80.0, bonus_shrink=200.0,
    )
    sc_val_rr_clean = xvr_clean.fuse([s1_p6["val_tr"].astype(np.float32), val_loo_vp, s1_p6["val_aud"].astype(np.float32), s1_p6["val_dbsn"].astype(np.float32)], bonus_scale=0.0)
    sc_ev_rr_clean = xvr_clean.fuse([s1_p6["s1_tr"].astype(np.float32), ev_loo_vp, s1_p6["s1_aud"].astype(np.float32), s1_p6["s1_dbsn"].astype(np.float32)], bonus_scale=0.0)
    sc_r6_rr_clean = xvr_clean.fuse([s1_p6["s1_r6_tr"].astype(np.float32), r6_loo_vp, s1_p6["s1_r6_aud"].astype(np.float32), s1_p6["s1_r6_dbsn"].astype(np.float32)], bonus_scale=0.0)
    # Also test fixed unbiased XViewRank bonus_scale=1.0 (`W1-FK-2` re-check!)
    sc_val_xvr = xvr_clean.fuse([s1_p6["val_tr"].astype(np.float32), val_loo_vp, s1_p6["val_aud"].astype(np.float32), s1_p6["val_dbsn"].astype(np.float32)], bonus_scale=1.0)
    val_xvr = _eval_val_scores_fast(sc_val_xvr, p6["val_users"], p6["val_pools"], p6["arts"], cap=2, plays=p6["plays_p6"])

    val_rr = _eval_val_scores_fast(sc_val_rr_clean, p6["val_users"], p6["val_pools"], p6["arts"], cap=2, plays=p6["plays_p6"])
    val_poe = _eval_val_scores_fast(sc_val_poe, p6["val_users"], p6["val_pools"], p6["arts"], cap=2, plays=p6["plays_p6"])
    val_bq = _eval_val_scores_fast(sc_val_bq, p6["val_users"], p6["val_pools"], p6["arts"], cap=2, plays=p6["plays_p6"])

    r_rr, _ = _eval_p6_scores(
        sc_ev_rr_clean, p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"],
        sc_r6=sc_r6_rr_clean, held_r6=p6["held_r6"], r6_seen_art_set=p6["r6_train_arts"], max_per_artist=2, n_boot=100,
    )
    r_poe, _ = _eval_p6_scores(
        sc_ev_poe, p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"],
        sc_r6=sc_r6_poe, held_r6=p6["held_r6"], r6_seen_art_set=p6["r6_train_arts"], max_per_artist=2, n_boot=100,
    )
    r_bq, _ = _eval_p6_scores(
        sc_ev_bq, p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"],
        sc_r6=sc_r6_poe, held_r6=p6["held_r6"], r6_seen_art_set=p6["r6_train_arts"], max_per_artist=2, n_boot=100,
    )
    # Also test blend of clean RidgeRank + SoftPoE on internal val!
    best_bl = 0.0
    best_bl_v = val_rr["ndcg@20"]
    for bl in (0.25, 0.50, 0.75, 1.0):
        sc_v = (1.0 - bl) * zscore_rows(sc_val_rr_clean) + bl * zscore_rows(sc_val_poe)
        mv = _eval_val_scores_fast(sc_v, p6["val_users"], p6["val_pools"], p6["arts"], cap=2)["ndcg@20"]
        if mv > best_bl_v:
            best_bl_v = mv
            best_bl = bl

    p6_out = {
        "view_names": vnames_p6,
        "fit_info": g_info_p6,
        "learned_weights_eval": wstat_ev,
        "val_ridgerank_clean": val_rr,
        "val_xviewrank_fixed": val_xvr,
        "val_soft_poe": val_poe,
        "val_broken_q": val_bq,
        "val_broken_q_drop": round(val_bq["ndcg@20"] - val_poe["ndcg@20"], 5),
        "best_blend_on_val": {"alpha_poe": best_bl, "val_ndcg20": best_bl_v},
        "eval_ridgerank_cap2": {
            "cold": round(float(r_rr["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
            "macro": round(float(r_rr["cold_unseen_artist"]["macro_bucket_ndcg@20"]), 5),
            "ips": round(float(r_rr["cold_unseen_artist"]["ips_cold_ndcg@20"]["mean"]), 5),
            "r6": round(float(r_rr["zero_play_r6"]["ndcg@20"]["mean"]), 5),
            "by_genre": r_rr["cold_unseen_artist"]["by_genre_ndcg@20"],
            "by_bucket": r_rr["cold_unseen_artist"]["by_bucket_ndcg@20"],
        },
        "eval_soft_poe_cap2": {
            "cold": round(float(r_poe["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
            "macro": round(float(r_poe["cold_unseen_artist"]["macro_bucket_ndcg@20"]), 5),
            "ips": round(float(r_poe["cold_unseen_artist"]["ips_cold_ndcg@20"]["mean"]), 5),
            "r6": round(float(r_poe["zero_play_r6"]["ndcg@20"]["mean"]), 5),
            "by_genre": r_poe["cold_unseen_artist"]["by_genre_ndcg@20"],
            "by_bucket": r_poe["cold_unseen_artist"]["by_bucket_ndcg@20"],
        },
        "eval_broken_q_cap2": {
            "cold": round(float(r_bq["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
            "macro": round(float(r_bq["cold_unseen_artist"]["macro_bucket_ndcg@20"]), 5),
            "broken_q_drop": round(float(r_bq["cold_unseen_artist"]["ndcg@20"]["mean"] - r_poe["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        },
    }
    log.info(
        "  [EXP2 p6]   CleanRR val=%.4f (XVR=%.4f) / 1k=%.4f (macro=%.4f) | SoftPoE val=%.4f / 1k=%.4f (macro=%.4f, R6=%.4f) | Broken-Q drop=%.5f",
        val_rr["ndcg@20"], val_xvr["ndcg@20"], p6_out["eval_ridgerank_cap2"]["cold"], p6_out["eval_ridgerank_cap2"]["macro"],
        val_poe["ndcg@20"], p6_out["eval_soft_poe_cap2"]["cold"], p6_out["eval_soft_poe_cap2"]["macro"],
        p6_out["eval_soft_poe_cap2"]["r6"], p6_out["eval_broken_q_cap2"]["broken_q_drop"],
    )

    # --- ug1k (W1-BUG-2 fix: feed depth-variance-preserved loo instead of raw c_ar!) ---
    s1_ug = ug["s1"]
    arts_ug = ug["arts"]
    uval_loo_vp = combine_track_and_artist_coherence(s1_ug["v_tr"].astype(np.float32), s1_ug["v_ar"].astype(np.float32), arts_ug, beta=0.45, tau=0.0, variance_preserve=True)
    uc_loo_vp = combine_track_and_artist_coherence(s1_ug["c_tr"].astype(np.float32), s1_ug["c_ar"].astype(np.float32), arts_ug, beta=0.45, tau=0.0, variance_preserve=True)
    ut_loo_vp = combine_track_and_artist_coherence(s1_ug["t_tr"].astype(np.float32), s1_ug["t_ar"].astype(np.float32), arts_ug, beta=0.45, tau=0.0, variance_preserve=True)
    ur_loo_vp = combine_track_and_artist_coherence(s1_ug["r_tr"].astype(np.float32), s1_ug["r_ar"].astype(np.float32), arts_ug, beta=0.45, tau=0.0, variance_preserve=True)

    val_views_ug = [s1_ug[f"val_v_{k}"].astype(np.float32) for k in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s")] + [
        uval_loo_vp, s1_ug["v_dbsn"].astype(np.float32),
    ]
    c_views_ug = [s1_ug[f"c_v_{k}"].astype(np.float32) for k in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s")] + [
        uc_loo_vp, s1_ug["db_c"].astype(np.float32),
    ]
    t_views_ug = [s1_ug[f"t_v_{k}"].astype(np.float32) for k in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s")] + [
        ut_loo_vp, s1_ug["db_t"].astype(np.float32),
    ]
    r_views_ug = [s1_ug[f"r_v_{k}"].astype(np.float32) for k in ("cf_s", "cf_ind", "mu_s", "mu_m", "mert_s", "clap2_s")] + [
        ur_loo_vp, s1_ug["db_r"].astype(np.float32),
    ]
    init_w_ug = np.array([0.34, 0.16, 0.08, 0.02, 0.06, 0.06, 0.24, 0.04], dtype=np.float32)
    gater_ug, g_info_ug = fit_reliability_poe_gater(
        val_views_ug, s1_ug["u_ctx_val"], s1_ug["i_ctx_m"],
        [u["test_tracks"] for u in ug["ug_val_ext"]], ug["val_pools"],
        init_weights=init_w_ug, epochs=30, lr=3e-3, weight_decay=0.06, entropy_reg=0.015, seed=seed, device=dev,
    )
    sc_uval_poe, _ = gater_ug.score_full_catalog(val_views_ug, s1_ug["u_ctx_val"], s1_ug["i_ctx_m"], device=dev)
    sc_uval_bq, _ = gater_ug.score_full_catalog(val_views_ug, s1_ug["u_ctx_val"], s1_ug["i_ctx_m"], shuffle_reliability=True, device=dev)
    sc_uc_poe, wstat_ug = gater_ug.score_full_catalog(c_views_ug, s1_ug["u_ctx_c"], s1_ug["i_ctx_m"], device=dev)
    sc_uc_bq, _ = gater_ug.score_full_catalog(c_views_ug, s1_ug["u_ctx_c"], s1_ug["i_ctx_m"], shuffle_reliability=True, device=dev)
    sc_ut_poe, _ = gater_ug.score_full_catalog(t_views_ug, s1_ug["u_ctx_t"], s1_ug["i_ctx_m"], device=dev)
    sc_ur_poe, _ = gater_ug.score_full_catalog(r_views_ug, s1_ug["u_ctx_r"], s1_ug["i_ctx_r6"], device=dev)

    corpus = ug["corpus"]
    ips_ug = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
    uval_base = _eval_val_scores_fast(uval_loo_vp, ug["ug_val_ext"], ug["val_pools"], ug["arts"], cap=None, plays=ips_ug)
    uval_poe = _eval_val_scores_fast(sc_uval_poe, ug["ug_val_ext"], ug["val_pools"], ug["arts"], cap=None, plays=ips_ug)
    uval_bq = _eval_val_scores_fast(sc_uval_bq, ug["ug_val_ext"], ug["val_pools"], ug["arts"], cap=None, plays=ips_ug)

    ru_base, pg_b, pt_b, _ = evaluate_ug1k_model(corpus, ug["neutral_emb"], temporal_scores=ut_loo_vp, cold_scores=uc_loo_vp, r6_scores=ur_loo_vp, max_per_artist=None, n_boot=100)
    ru_poe, pg_p, pt_p, _ = evaluate_ug1k_model(corpus, ug["neutral_emb"], temporal_scores=sc_ut_poe, cold_scores=sc_uc_poe, r6_scores=sc_ur_poe, max_per_artist=None, n_boot=100)
    ru_bq, _, _, _ = evaluate_ug1k_model(corpus, ug["neutral_emb"], temporal_scores=sc_ut_poe, cold_scores=sc_uc_bq, r6_scores=sc_ur_poe, max_per_artist=None, n_boot=100)

    ug_out = {
        "fit_info": g_info_ug,
        "learned_weights_eval": wstat_ug,
        "val_w1_varloo": uval_base,
        "val_soft_poe": uval_poe,
        "val_broken_q": uval_bq,
        "val_broken_q_drop": round(uval_bq["ndcg@20"] - uval_poe["ndcg@20"], 5),
        "eval_w1_varloo": {
            "cold": round(float(ru_base["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
            "ultra": round(float(pt_b["ultra_underground"]["cold_ndcg@20"]["mean"]), 5),
            "ips": round(float(ru_base["cold_unseen_artist"]["ips_cold_ndcg@20"]["mean"]), 5),
            "r6": round(float(ru_base["zero_play_cold_start"]["ndcg@20"]["mean"]), 5),
            "by_genre": {g: round(float(v["cold_ndcg@20"]["mean"]), 5) for g, v in pg_b.items()},
        },
        "eval_soft_poe": {
            "cold": round(float(ru_poe["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
            "ultra": round(float(pt_p["ultra_underground"]["cold_ndcg@20"]["mean"]), 5),
            "ips": round(float(ru_poe["cold_unseen_artist"]["ips_cold_ndcg@20"]["mean"]), 5),
            "r6": round(float(ru_poe["zero_play_cold_start"]["ndcg@20"]["mean"]), 5),
            "by_genre": {g: round(float(v["cold_ndcg@20"]["mean"]), 5) for g, v in pg_p.items()},
        },
        "eval_broken_q": {
            "cold": round(float(ru_bq["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
            "broken_q_drop": round(float(ru_bq["cold_unseen_artist"]["ndcg@20"]["mean"] - ru_poe["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        },
    }
    log.info(
        "  [EXP2 ug1k] W1 varLOO val=%.4f / 1k=%.4f (ultra=%.4f) | SoftPoE val=%.4f / 1k=%.4f (ultra=%.4f, R6=%.4f) | Broken-Q drop=%.5f",
        uval_base["ndcg@20"], ug_out["eval_w1_varloo"]["cold"], ug_out["eval_w1_varloo"]["ultra"],
        uval_poe["ndcg@20"], ug_out["eval_soft_poe"]["cold"], ug_out["eval_soft_poe"]["ultra"],
        ug_out["eval_soft_poe"]["r6"], ug_out["eval_broken_q"]["broken_q_drop"],
    )

    out = {"bench_p6": p6_out, "ug1k": ug_out}
    _atomic_write_json(p6["w2_dir"] / "exp2_soft_poe_gating.json", out)
    # Save cached SoftPoE score matrices if promoted for unified stack!
    np.savez_compressed(
        p6["w2_dir"] / "exp2_soft_poe_scores.npz",
        p6_val=sc_val_poe.astype(np.float16), p6_ev=sc_ev_poe.astype(np.float16), p6_r6=sc_r6_poe.astype(np.float16),
        ug_val=sc_uval_poe.astype(np.float16), ug_c=sc_uc_poe.astype(np.float16), ug_t=sc_ut_poe.astype(np.float16), ug_r=sc_ur_poe.astype(np.float16),
    )
    return out


# ---------------------------------------------------------------------------
# Experiment 3: A30 (`PolyNSD` / `DNSD` 4-View Audio Cellular Sheaf Diffusion)
# ---------------------------------------------------------------------------


def run_exp3_polynsd_sheaf(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
) -> dict[str, Any]:
    """Exp 3: Falsify 100% zero-CF 4-view `PolyNSD`/`DNSD` audio cellular sheaf diffusion (`A30`)."""
    log.info("=== [EXP 3] A30 PolyNSD / DNSD 4-View Zero-CF Audio Sheaf Diffusion ===")

    # --- bench_p6 (100% zero-CF audio views: mu_s, mert_s, clap2_s, stems_w) ---
    t0 = time.perf_counter()
    vp6 = p6["vp6"]
    sheaf_p6 = PolyNSDSheafDiffusion.build_from_views(
        [vp6["mu_s"], vp6["mert_s"], vp6["clap2_s"], vp6["stems_w"]],
        k_nn=12, mutual=True, use_dbsn=True, dbsn_tau=0.10,
        view_weights=[0.30, 0.25, 0.30, 0.15],
        cheb_coeffs=(0.55, 0.32, 0.13),
        dnsd_conflict_gamma=0.30, seed=seed,
    )
    build_ms_p6 = 1000.0 * (time.perf_counter() - t0)

    s1_p6 = p6["s1"]
    # Measure exact SpMV latency per user
    t_sp = time.perf_counter()
    val_diff_s1 = sheaf_p6.diffuse_scores(s1_p6["base_s1_val"])
    spmv_ms_p6 = 1000.0 * (time.perf_counter() - t_sp) / float(len(s1_p6["base_s1_val"]))
    val_diff_aud = sheaf_p6.diffuse_scores(s1_p6["val_aud"].astype(np.float32))

    # Tune blend weight strictly on disjoint internal val!
    base_v = _eval_val_scores_fast(s1_p6["base_s1_val"], p6["val_users"], p6["val_pools"], p6["arts"], cap=2, plays=p6["plays_p6"])
    best_cfg = {"gamma_s1": 0.0, "gamma_aud": 0.0, "val_ndcg": base_v["ndcg@20"], "val_r200": base_v["recall@200"]}
    for gs1 in (0.0, 0.10, 0.20, 0.35, 0.50):
        for gaud in (0.0, 0.05, 0.12):
            if gs1 == 0.0 and gaud == 0.0:
                continue
            sc = (1.0 - gs1 - gaud) * zscore_rows(s1_p6["base_s1_val"]) + gs1 * zscore_rows(val_diff_s1) + gaud * zscore_rows(val_diff_aud)
            mv = _eval_val_scores_fast(sc, p6["val_users"], p6["val_pools"], p6["arts"], cap=2)
            if mv["ndcg@20"] > best_cfg["val_ndcg"]:
                best_cfg = {"gamma_s1": gs1, "gamma_aud": gaud, "val_ndcg": mv["ndcg@20"], "val_r200": mv["recall@200"]}

    # Evaluate on 1k eval (and test pure-audio diffusion vs pure-audio raw!) + strict 5-fold 0-play-artist!
    ev_diff_s1 = sheaf_p6.diffuse_scores(s1_p6["base_s1_eval"])
    ev_diff_aud = sheaf_p6.diffuse_scores(s1_p6["s1_aud"].astype(np.float32))
    r6_diff_s1 = sheaf_p6.diffuse_scores(s1_p6["base_s1_r6"])
    r6_diff_aud = sheaf_p6.diffuse_scores(s1_p6["s1_r6_aud"].astype(np.float32))

    # Pure audio vs PolyNSD-diffused pure audio (isolates zero-CF audio manifold gain!)
    r_pa_raw, _ = _eval_p6_scores(s1_p6["s1_aud"].astype(np.float32), p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, n_boot=100)
    r_pa_dif, _ = _eval_p6_scores(ev_diff_aud, p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, n_boot=100)

    gs1_use = max(best_cfg["gamma_s1"], 0.15) if best_cfg["gamma_s1"] > 0 else 0.15
    gaud_use = best_cfg["gamma_aud"]
    sc_ev_sh = (1.0 - gs1_use - gaud_use) * zscore_rows(s1_p6["base_s1_eval"]) + gs1_use * zscore_rows(ev_diff_s1) + gaud_use * zscore_rows(ev_diff_aud)
    sc_r6_sh = (1.0 - gs1_use - gaud_use) * zscore_rows(s1_p6["base_s1_r6"]) + gs1_use * zscore_rows(r6_diff_s1) + gaud_use * zscore_rows(r6_diff_aud)
    r_s1_sh, _ = _eval_p6_scores(
        sc_ev_sh, p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"],
        sc_r6=sc_r6_sh, held_r6=p6["held_r6"], r6_seen_art_set=p6["r6_train_arts"], max_per_artist=2, n_boot=100,
    )

    # Strict 5-fold 0-play-artist: compare Wave-1 Stage-1 vs Stage-1 + PolyNSD sheaf diffusion!
    f5_raw, f5_sh = [], []
    f5_raw_stk, f5_sh_stk = [], []
    f5_raw_r200, f5_sh_r200 = [], []
    for fi in range(5):
        sc_fi = p6["f5"][f"sc_s1_f{fi}"].astype(np.float32)
        sc_fi_d = sheaf_p6.diffuse_scores(sc_fi)
        sc_fi_bl = (1.0 - gs1_use) * zscore_rows(sc_fi) + gs1_use * zscore_rows(sc_fi_d)
        meta = p6["f5_meta"][fi]
        for j in range(len(sc_fi)):
            pool = meta["pools"][j]
            tg = meta["tgts"][j]
            t_r = fast_rank_subset_artist_capped(sc_fi[j], pool, p6["arts"], top_k=20, max_per_artist=2)
            t_s = fast_rank_subset_artist_capped(sc_fi_bl[j], pool, p6["arts"], top_k=20, max_per_artist=2)
            f5_raw.append(extended_rank_metrics(t_r, tg)["ndcg@20"])
            f5_sh.append(extended_rank_metrics(t_s, tg)["ndcg@20"])
            r2_r = fast_rank_subset(sc_fi[j], pool, top_k=200)
            r2_s = fast_rank_subset(sc_fi_bl[j], pool, top_k=200)
            f5_raw_r200.append(sum(1 for x in r2_r if int(x) in tg) / float(len(tg)))
            f5_sh_r200.append(sum(1 for x in r2_s if int(x) in tg) / float(len(tg)))
            if meta["sticky"][j]:
                f5_raw_stk.append(extended_rank_metrics(t_r, meta["sticky"][j])["ndcg@20"])
                f5_sh_stk.append(extended_rank_metrics(t_s, meta["sticky"][j])["ndcg@20"])

    p6_out = {
        "build_ms": round(build_ms_p6, 1),
        "spmv_ms_per_user": round(spmv_ms_p6, 4),
        "val_base": base_v,
        "val_best_tuned": best_cfg,
        "pure_audio_raw_cap2": round(float(r_pa_raw["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "pure_audio_polynsd_cap2": round(float(r_pa_dif["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "pure_audio_elec_raw": r_pa_raw["cold_unseen_artist"]["by_genre_ndcg@20"].get("electronic", 0.0),
        "pure_audio_elec_polynsd": r_pa_dif["cold_unseen_artist"]["by_genre_ndcg@20"].get("electronic", 0.0),
        "s1_polynsd_1k_cap2": round(float(r_s1_sh["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "s1_polynsd_1k_macro": round(float(r_s1_sh["cold_unseen_artist"]["macro_bucket_ndcg@20"]), 5),
        "s1_polynsd_1k_r6": round(float(r_s1_sh["zero_play_r6"]["ndcg@20"]["mean"]), 5),
        "s1_polynsd_1k_r200": round(float(r_s1_sh["cold_unseen_artist"]["recall@200"]["mean"]), 5),
        "strict_5fold_base_cold": round(float(np.mean(f5_raw)), 5),
        "strict_5fold_polynsd_cold": round(float(np.mean(f5_sh)), 5),
        "strict_5fold_base_sticky": round(float(np.mean(f5_raw_stk)), 5),
        "strict_5fold_polynsd_sticky": round(float(np.mean(f5_sh_stk)), 5),
        "strict_5fold_base_r200": round(float(np.mean(f5_raw_r200)), 5),
        "strict_5fold_polynsd_r200": round(float(np.mean(f5_sh_r200)), 5),
    }
    log.info(
        "  [EXP3 p6]   PureAud %.4f -> %.4f (elec %.4f->%.4f) | S1 val %.4f -> %.4f | 5f %.4f -> %.4f (r200 %.4f->%.4f) | %.3f ms/u",
        p6_out["pure_audio_raw_cap2"], p6_out["pure_audio_polynsd_cap2"],
        p6_out["pure_audio_elec_raw"], p6_out["pure_audio_elec_polynsd"],
        base_v["ndcg@20"], best_cfg["val_ndcg"],
        p6_out["strict_5fold_base_cold"], p6_out["strict_5fold_polynsd_cold"],
        p6_out["strict_5fold_base_r200"], p6_out["strict_5fold_polynsd_r200"],
        spmv_ms_p6,
    )

    # --- ug1k (100% zero-CF audio views: mu_s, mert_s, clap2_s, omar_w) ---
    vug = ug["vug"]
    sheaf_ug = PolyNSDSheafDiffusion.build_from_views(
        [vug["mu_s"], vug["mert_s"], vug["clap2_s"], vug["omar_w"]],
        k_nn=12, mutual=True, use_dbsn=True, dbsn_tau=0.10,
        view_weights=[0.30, 0.25, 0.30, 0.15],
        cheb_coeffs=(0.55, 0.32, 0.13),
        dnsd_conflict_gamma=0.30, seed=seed,
    )
    s1_ug = ug["s1"]
    uval_d = sheaf_ug.diffuse_scores(s1_ug["s1_val"])
    corpus = ug["corpus"]
    ips_ug = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
    ubase_v = _eval_val_scores_fast(s1_ug["s1_val"], ug["ug_val_ext"], ug["val_pools"], ug["arts"], cap=None, plays=ips_ug)
    ubest = {"gamma": 0.0, "val_ndcg": ubase_v["ndcg@20"]}
    for g in (0.10, 0.20, 0.35, 0.50):
        sc = (1.0 - g) * zscore_rows(s1_ug["s1_val"]) + g * zscore_rows(uval_d)
        mv = _eval_val_scores_fast(sc, ug["ug_val_ext"], ug["val_pools"], ug["arts"], cap=None)["ndcg@20"]
        if mv > ubest["val_ndcg"]:
            ubest = {"gamma": g, "val_ndcg": mv}

    gu = max(ubest["gamma"], 0.15) if ubest["gamma"] > 0 else 0.15
    st_u = (1.0 - gu) * zscore_rows(s1_ug["s1_t"]) + gu * zscore_rows(sheaf_ug.diffuse_scores(s1_ug["s1_t"]))
    sc_u = (1.0 - gu) * zscore_rows(s1_ug["s1_c"]) + gu * zscore_rows(sheaf_ug.diffuse_scores(s1_ug["s1_c"]))
    sr_u = (1.0 - gu) * zscore_rows(s1_ug["s1_r"]) + gu * zscore_rows(sheaf_ug.diffuse_scores(s1_ug["s1_r"]))
    ru_sh, pg_sh, pt_sh, _ = evaluate_ug1k_model(corpus, ug["neutral_emb"], temporal_scores=st_u, cold_scores=sc_u, r6_scores=sr_u, max_per_artist=None, n_boot=100)

    uf5_raw, uf5_sh = [], []
    for fi in range(5):
        sc_fi = ug["f5"][f"sc_s1_f{fi}"].astype(np.float32)
        sc_fi_bl = (1.0 - gu) * zscore_rows(sc_fi) + gu * zscore_rows(sheaf_ug.diffuse_scores(sc_fi))
        meta = ug["f5_meta"][fi]
        for j in range(len(sc_fi)):
            pool = meta["pools"][j]
            tg = meta["tgts"][j]
            uf5_raw.append(extended_rank_metrics(fast_rank_subset(sc_fi[j], pool, top_k=20), tg)["ndcg@20"])
            uf5_sh.append(extended_rank_metrics(fast_rank_subset(sc_fi_bl[j], pool, top_k=20), tg)["ndcg@20"])

    ug_out = {
        "val_base": ubase_v,
        "val_best_tuned": ubest,
        "s1_polynsd_cold": round(float(ru_sh["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "s1_polynsd_ultra": round(float(pt_sh["ultra_underground"]["cold_ndcg@20"]["mean"]), 5),
        "s1_polynsd_r6": round(float(ru_sh["zero_play_cold_start"]["ndcg@20"]["mean"]), 5),
        "s1_polynsd_ips": round(float(ru_sh["cold_unseen_artist"]["ips_cold_ndcg@20"]["mean"]), 5),
        "strict_5fold_base_cold": round(float(np.mean(uf5_raw)), 5),
        "strict_5fold_polynsd_cold": round(float(np.mean(uf5_sh)), 5),
    }
    log.info(
        "  [EXP3 ug1k] S1 val %.4f -> %.4f | 1k cold=%.4f ultra=%.4f r6=%.4f | 5f %.4f -> %.4f",
        ubase_v["ndcg@20"], ubest["val_ndcg"], ug_out["s1_polynsd_cold"], ug_out["s1_polynsd_ultra"],
        ug_out["s1_polynsd_r6"], ug_out["strict_5fold_base_cold"], ug_out["strict_5fold_polynsd_cold"],
    )

    out = {"bench_p6": p6_out, "ug1k": ug_out}
    _atomic_write_json(p6["w2_dir"] / "exp3_polynsd_sheaf.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 4: A13 (`SimFSQ Engram` vs `UltraMemV2-ResMem`, 512..2048 slots)
# ---------------------------------------------------------------------------


def _load_or_build_p6_clean_targets(p6: dict[str, Any], *, seed: int = 7) -> dict[str, np.ndarray]:
    """Build strictly fold-clean `Z_tgt_f0/f1` and R6-clean `Z_tgt_r6` (`W2A-BUG-1` fix, zero full-catalog leak!)."""
    cache_p = p6["w2_dir"] / "p6_clean_cf_targets.npz"
    if cache_p.exists():
        return dict(np.load(cache_p, allow_pickle=False))

    vp6 = p6["vp6"]
    ext_tr = p6["bench_dir"] / "bench_1k_cache" / "ext_lb_train_40k.npz"
    aud_side = np.concatenate([vp6["mu_s"][:, :128], vp6["clap2_s"][:, :128]], axis=1).astype(np.float32)
    aud_side /= np.linalg.norm(aud_side, axis=1, keepdims=True) + 1e-8
    f5_a02 = p6["f5_a02"]
    out: dict[str, np.ndarray] = {}
    for fi in range(2):
        excl_a = {int(x) for x in f5_a02[f"f_arts_{fi}"]}
        res = build_external_rdlae_fease_cf_pairs_and_svd(
            ext_tr, audio_side_features=aud_side, exclude_artist_ids=excl_a,
            ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, deql_b=0.25,
            fease_gamma=0.20, l3ae_support_c0=15.0, top_k_per_track=20,
            svd_dim=384, seed=seed + fi,
        )
        Z = res["svd_target"].astype(np.float32)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        out[f"Z_tgt_f{fi}"] = Z
        out[f"svd_mask_f{fi}"] = res["svd_mask"].astype(bool)

    res_r6 = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_tr, audio_side_features=aud_side, exclude_track_ids=p6["held_r6_set"],
        ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, deql_b=0.25,
        fease_gamma=0.20, l3ae_support_c0=15.0, top_k_per_track=20,
        svd_dim=384, seed=seed + 99,
    )
    Z_r6 = res_r6["svd_target"].astype(np.float32)
    Z_r6 /= np.linalg.norm(Z_r6, axis=1, keepdims=True) + 1e-8
    out["Z_tgt_r6"] = Z_r6
    out["svd_mask_r6"] = res_r6["svd_mask"].astype(bool)
    np.savez_compressed(cache_p, **out)
    return out


def _fit_procrustes_align(B_fit: np.ndarray, T_fit: np.ndarray) -> np.ndarray:
    """Fit orthogonal Procrustes map `R` (`D_b x D_t`) minimizing `||B_fit @ R - T_fit||_F` strictly on `fit_m`."""
    M = (B_fit.T @ T_fit).astype(np.float64)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def run_exp4_engram_vs_ultramem(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Exp 4: Head-to-head falsification of `SimFSQ Engram` vs `UltraMemV2-ResMem` (`A13`).

    Fixes `W2A-BUG-1` (strictly fold-clean `Z_tgt_f{fi}` + orthogonal Procrustes basis alignment)
    and `W2A-FK-1` (verifies `>70%` SimFSQ active slot utilization!).
    """
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [EXP 4] A13 SimFSQ Engram vs UltraMemV2-ResMem (Clean Targets + Procrustes + >70%% Slot Util) ===")

    # Part A: Strict 5-fold 0-play-artist CF-Residual prediction (`r_i = Z_tgt_clean - B_aligned`)
    vp6 = p6["vp6"]
    arts = p6["arts"]
    X_aud = np.concatenate([vp6["mu_s"][:, :128], vp6["clap2_s"][:, :128], vp6["mert_s"][:, :128], vp6["stems_w"][:, :64]], axis=1).astype(np.float32)
    X_aud /= np.linalg.norm(X_aud, axis=1, keepdims=True) + 1e-8
    clean_tgts = _load_or_build_p6_clean_targets(p6, seed=seed)
    D_tgt = clean_tgts["Z_tgt_f0"].shape[1]  # 384
    f5_a02 = p6["f5_a02"]
    fold_assign = f5_a02["fold_assign"]

    cf_mem_res: dict[str, Any] = {}
    cfg_s1 = make_p6g_v3_config(artist_coherence_beta=0.0)
    ext_tr = p6["bench_dir"] / "bench_1k_cache" / "ext_lb_train_40k.npz"
    for variant, mk_fn in (
        ("baseline_a02_inductive", None),
        ("engram_512", lambda: SimFSQEngramCFResidual(X_aud.shape[1], D_tgt, n_slots=512, n_heads=4, seed=seed)),
        ("engram_1024", lambda: SimFSQEngramCFResidual(X_aud.shape[1], D_tgt, n_slots=1024, n_heads=4, seed=seed)),
        ("ultramem_resmem_576", lambda: UltraMemV2ResMemCFResidual(X_aud.shape[1], D_tgt, grid_m=24, key_dim=32, val_dim=64, top_k=8)),
        ("ultramem_resmem_1024", lambda: UltraMemV2ResMemCFResidual(X_aud.shape[1], D_tgt, grid_m=32, key_dim=32, val_dim=64, top_k=8)),
        ("ultramem_resmem_2025", lambda: UltraMemV2ResMemCFResidual(X_aud.shape[1], D_tgt, grid_m=45, key_dim=32, val_dim=64, top_k=8)),
    ):
        nd_l, auc_l, cos_va_l = [], [], []
        n_params = 0
        cpu_ms = 0.0
        slot_util = 1.0
        for fi in range(2):
            f_arts = f5_a02[f"f_arts_{fi}"]
            is_ho = fold_assign == fi
            cf_base = np.asarray(f5_a02[f"cf_ind_f{fi}"], dtype=np.float32)
            cf_base /= np.linalg.norm(cf_base, axis=1, keepdims=True) + 1e-8
            Z_tgt_fi = clean_tgts[f"Z_tgt_f{fi}"]
            svd_m_fi = clean_tgts[f"svd_mask_f{fi}"]

            # Strictly non-held-out training artists (`~is_ho & svd_m_fi`), 90/10 artist val split!
            tr_m = (~is_ho) & svd_m_fi
            tr_arts = np.unique(arts[tr_m])
            rng = np.random.default_rng(seed + fi)
            val_a = set(rng.choice(tr_arts, size=max(1, len(tr_arts) // 10), replace=False).tolist())
            va_m = tr_m & np.isin(arts, list(val_a))
            fit_m = tr_m & (~va_m)

            # Orthogonal Procrustes basis alignment strictly fitted on `fit_m` (`W2A-BUG-1` fix!)
            R_proc = _fit_procrustes_align(cf_base[fit_m], Z_tgt_fi[fit_m])
            cf_aligned = cf_base @ R_proc
            cf_aligned /= np.linalg.norm(cf_aligned, axis=1, keepdims=True) + 1e-8

            if mk_fn is None:
                cf_use = cf_aligned
                cos_va_l.append(float(np.mean(np.sum(cf_aligned[va_m] * Z_tgt_fi[va_m], axis=1))))
            else:
                torch.manual_seed(seed + fi)
                mem = mk_fn().to(dev)
                n_params = sum(p.numel() for p in mem.parameters() if p.requires_grad)
                if fi == 0 and isinstance(mem, SimFSQEngramCFResidual):
                    slot_util = mem.measure_slot_utilization(torch.from_numpy(X_aud).to(dev))
                    log.info("  [EXP4A W2A-FK-1 CHECK] %s active_slot_utilization = %.1f%% (must be >70%%)", variant, 100.0 * slot_util)
                    assert slot_util > 0.70, f"SimFSQ codebook collapse detected: {slot_util:.3f}"

                opt = torch.optim.AdamW(mem.parameters(), lr=2e-3, weight_decay=0.05)
                X_f = torch.from_numpy(X_aud[fit_m]).to(dev)
                B_f = torch.from_numpy(cf_aligned[fit_m]).to(dev)
                T_f = torch.from_numpy(Z_tgt_fi[fit_m]).to(dev)
                X_v = torch.from_numpy(X_aud[va_m]).to(dev)
                B_v = torch.from_numpy(cf_aligned[va_m]).to(dev)
                T_v = torch.from_numpy(Z_tgt_fi[va_m]).to(dev)

                best_v = -1.0
                best_st = {k: v.detach().cpu().clone() for k, v in mem.state_dict().items()}
                for ep in range(45):
                    mem.train()
                    perm = torch.randperm(len(X_f), device=dev)
                    for i0 in range(0, len(X_f), 256):
                        sl = perm[i0 : i0 + 256]
                        res, aux = mem(X_f[sl])
                        pred = F.normalize(B_f[sl] + res, dim=-1)
                        loss = (1.0 - (pred * T_f[sl]).sum(dim=-1)).mean() + aux
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    mem.eval()
                    with torch.no_grad():
                        rv, _ = mem(X_v)
                        pv = F.normalize(B_v + rv, dim=-1)
                        vc = float((pv * T_v).sum(dim=-1).mean().item())
                        if vc > best_v:
                            best_v = vc
                            best_st = {k: v.detach().cpu().clone() for k, v in mem.state_dict().items()}
                mem.load_state_dict(best_st)
                mem = mem.cpu().eval()
                if fi == 0:
                    x_bench = torch.from_numpy(X_aud[:500])
                    t_c = time.perf_counter()
                    with torch.no_grad():
                        for _ in range(10):
                            mem(x_bench)
                    cpu_ms = round(1000.0 * (time.perf_counter() - t_c) / 10.0, 3)
                with torch.no_grad():
                    r_all, _ = mem(torch.from_numpy(X_aud))
                    cf_use = F.normalize(torch.from_numpy(cf_aligned) + r_all, dim=-1).numpy().astype(np.float32)
                cos_va_l.append(float(np.mean(np.sum(cf_use[va_m] * Z_tgt_fi[va_m], axis=1))))

            # Score strict 0-play-artist fold using standalone CF Ridge (isolates CF projector quality!)
            excl_a = {int(x) for x in f_arts}
            prec_fi = fit_debiased_taste_precision(cf_use, ext_tr, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            bg_fi = compute_exposure_background_gram(cf_use, p6["pop_p6"], eta=0.50, allow_mask=~is_ho)
            fi_items, fi_pools, fi_tgts = [], [], []
            for u in p6["eval_users"]:
                tr_i0, tr_w0 = u["c_train_items"]
                te_i0 = np.fromiter(u["c_test_tracks"], dtype=np.int64, count=len(u["c_test_tracks"]))
                te_w0 = np.array([math.log1p(u["c_test_plays"].get(int(t), 1.0)) for t in te_i0], dtype=np.float32)
                all_i = np.concatenate([tr_i0, te_i0])
                all_w = np.concatenate([tr_w0, te_w0])
                in_f = np.isin(arts[all_i], f_arts)
                if in_f.sum() < 1 or (~in_f).sum() < 10:
                    continue
                f_tr = all_i[~in_f]
                fi_items.append((f_tr, all_w[~in_f]))
                sm = np.zeros(p6["n_art"], dtype=bool)
                for a in arts[f_tr]:
                    sm[int(a)] = True
                fi_pools.append(np.flatnonzero(~sm[arts]))
                fi_tgts.append({int(t) for t in all_i[in_f]})
            W_u = solve_eb_ridge_weights_fast(cf_use, fi_items, arts, prec_mat=prec_fi, bg_gram=bg_fi, v3_cfg=cfg_s1)
            sc_u = (W_u @ cf_use.T).astype(np.float32)
            for j in range(len(fi_items)):
                pool = fi_pools[j]
                tg = fi_tgts[j]
                top = fast_rank_subset_artist_capped(sc_u[j], pool, arts, top_k=20, max_per_artist=2)
                nd_l.append(extended_rank_metrics(top, tg)["ndcg@20"])
                ta = np.fromiter(tg, dtype=np.int64, count=len(tg))
                auc_l.append(fast_roc_auc(sc_u[j, pool], np.isin(pool, ta)))

        cf_mem_res[variant] = {
            "n_params": int(n_params),
            "active_slot_util": round(float(slot_util), 4),
            "cpu_ms_per_500_tracks": cpu_ms,
            "val_artist_procrustes_cos": round(float(np.mean(cos_va_l)), 5),
            "strict_0play_cf_ndcg@20": round(float(np.mean(nd_l)), 5),
            "strict_0play_cf_auc": round(float(np.mean(auc_l)), 5),
        }
        log.info(
            "  [EXP4 CF-Res] %-22s | util=%.1f%% | va_cos=%.4f | 0play_ndcg=%.4f auc=%.4f | params=%d | %.2fms/500",
            variant, 100.0 * slot_util, cf_mem_res[variant]["val_artist_procrustes_cos"],
            cf_mem_res[variant]["strict_0play_cf_ndcg@20"], cf_mem_res[variant]["strict_0play_cf_auc"], n_params, cpu_ms,
        )

    # Part B: Stage-2 Memory Reranker Bake-Off (Engram vs UltraMemV2-ResMem vs GloP-MLP500) on BOTH p6 & ug1k!
    s2_p6 = p6["s2"]
    X_tr_p6 = np.concatenate([s2_p6["X_tr_oof"], s2_p6["X_tr_main"]], axis=0).astype(np.float32)
    Y_tr_p6 = np.concatenate([s2_p6["Y_tr_oof"], s2_p6["Y_tr_main"]], axis=0).astype(np.float32)
    A_tr_p6 = np.concatenate([s2_p6["A_tr_oof"], s2_p6["A_tr_main"]], axis=0).astype(np.int64)
    PA_tr_p6 = np.concatenate([s2_p6["PA_tr_oof"], s2_p6["PA_tr_main"]], axis=0).astype(np.float32)
    IPS_tr_p6 = np.concatenate([s2_p6["IPS_tr_oof"], s2_p6["IPS_tr_main"]], axis=0).astype(np.float32)

    s2_mem_p6: dict[str, Any] = {}
    for name, mk in (
        ("glop_mlp500_base", lambda: GloPMLP500(43, hidden_dim=64, dropout=0.25)),
        ("s2_engram_512", lambda: Stage2MemoryRanker(43, mode="engram", n_slots=512, hidden_dim=48, seed=seed)),
        ("s2_engram_1024", lambda: Stage2MemoryRanker(43, mode="engram", n_slots=1024, hidden_dim=48, seed=seed)),
        ("s2_ultramem_576", lambda: Stage2MemoryRanker(43, mode="ultramem_resmem", n_slots=576, hidden_dim=48, seed=seed)),
        ("s2_ultramem_1024", lambda: Stage2MemoryRanker(43, mode="ultramem_resmem", n_slots=1024, hidden_dim=48, seed=seed)),
    ):
        m, info = train_stage2_ranker(
            mk(), X_tr_p6, Y_tr_p6, A_tr_p6, pure_aud_tr=PA_tr_p6, ips_weights_tr=IPS_tr_p6,
            X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
            cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
            epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
        )
        ev = _eval_p6_stage2_quick(p6, m, alpha=0.85, device=dev)
        ev["train_info"] = info
        s2_mem_p6[name] = ev
        log.info(
            "  [EXP4 S2 p6] %-20s | val_c2=%.4f | cap2=%.4f peak=%.4f ips=%.4f | 5f=%.4f | %.3f ms/u (%d params)",
            name, ev["val_cap2"], ev["p6_1k_cap2"], ev["p6_1k_peak"], ev["p6_1k_ips_peak"],
            ev["strict_5fold"]["cold_ndcg@20"], ev["cpu_ms_per_user"], ev["n_params"],
        )

    # Also check best Engram vs best UltraMemV2 on ug1k Stage-2!
    s2_ug = ug["s2"]
    n_h = len(s2_ug["X_u_main"])
    X_tr_ug = np.concatenate([s2_ug["X_u_oof"][:n_h], s2_ug["X_u_main"]], axis=0).astype(np.float32)
    Y_tr_ug = np.concatenate([s2_ug["Y_u_oof"][:n_h], s2_ug["Y_u_main"]], axis=0).astype(np.float32)
    A_tr_ug = np.concatenate([s2_ug["A_u_oof"][:n_h], s2_ug["A_u_main"]], axis=0).astype(np.int64)
    PA_tr_ug = np.concatenate([s2_ug["PA_u_oof"][:n_h], s2_ug["PA_u_main"]], axis=0).astype(np.float32)
    IPS_tr_ug = np.concatenate([s2_ug["IPS_u_oof"][:n_h], s2_ug["IPS_u_main"]], axis=0).astype(np.float32)

    s2_mem_ug: dict[str, Any] = {}
    for name, mk in (
        ("ug_s2_engram_1024", lambda: Stage2MemoryRanker(43, mode="engram", n_slots=1024, hidden_dim=48, seed=seed)),
        ("ug_s2_ultramem_1024", lambda: Stage2MemoryRanker(43, mode="ultramem_resmem", n_slots=1024, hidden_dim=48, seed=seed)),
    ):
        m, info = train_stage2_ranker(
            mk(), X_tr_ug, Y_tr_ug, A_tr_ug, pure_aud_tr=PA_tr_ug, ips_weights_tr=IPS_tr_ug,
            X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
            cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35,
            epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
        )
        ev = _eval_ug1k_stage2_quick(ug, m, alpha=0.85, device=dev)
        ev["train_info"] = info
        s2_mem_ug[name] = ev
        log.info(
            "  [EXP4 S2 ug] %-20s | val=%.4f | cold=%.4f ultra=%.4f | 5f=%.4f | %.3f ms/u",
            name, ev["val_peak"], ev["ug1k_cold"], ev["ug1k_ultra_5_40"], ev["strict_5fold"]["cold_ndcg@20"], ev["cpu_ms_per_user"],
        )

    out = {"cf_residual_5fold": cf_mem_res, "stage2_p6": s2_mem_p6, "stage2_ug1k": s2_mem_ug}
    _atomic_write_json(p6["w2_dir"] / "exp4_a13_engram_vs_ultramem.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 5: A11 (`STRM` Looped / Recursive Stage-2 Ranker, T = 2, 3, 4)
# ---------------------------------------------------------------------------


def run_exp5_strm_looped(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Exp 5: Falsify `STRM` looped weight-tied depth (`T=2,3,4`) vs non-looped `GloP-MLP500` (`A11`)."""
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [EXP 5] A11 STRM Looped/Recursive Stage-2 Ranker (T=2,3,4 vs GloP) ===")

    s2_p6 = p6["s2"]
    X_tr_p6 = np.concatenate([s2_p6["X_tr_oof"], s2_p6["X_tr_main"]], axis=0).astype(np.float32)
    Y_tr_p6 = np.concatenate([s2_p6["Y_tr_oof"], s2_p6["Y_tr_main"]], axis=0).astype(np.float32)
    A_tr_p6 = np.concatenate([s2_p6["A_tr_oof"], s2_p6["A_tr_main"]], axis=0).astype(np.int64)
    PA_tr_p6 = np.concatenate([s2_p6["PA_tr_oof"], s2_p6["PA_tr_main"]], axis=0).astype(np.float32)
    IPS_tr_p6 = np.concatenate([s2_p6["IPS_tr_oof"], s2_p6["IPS_tr_main"]], axis=0).astype(np.float32)

    p6_res: dict[str, Any] = {}
    for name, mk in (
        ("glop_mlp500_nonloop", lambda: GloPMLP500(43, hidden_dim=64, dropout=0.25)),
        ("strm_pointwise_T2", lambda: STRMStage2Ranker(43, d_model=48, n_steps=2, use_set_context=False)),
        ("strm_pointwise_T3", lambda: STRMStage2Ranker(43, d_model=48, n_steps=3, use_set_context=False)),
        ("strm_set_T2", lambda: STRMStage2Ranker(43, d_model=32, n_steps=2, use_set_context=True)),
        ("strm_set_T3", lambda: STRMStage2Ranker(43, d_model=32, n_steps=3, use_set_context=True)),
        ("strm_set_T4", lambda: STRMStage2Ranker(43, d_model=32, n_steps=4, use_set_context=True)),
    ):
        m, info = train_stage2_ranker(
            mk(), X_tr_p6, Y_tr_p6, A_tr_p6, pure_aud_tr=PA_tr_p6, ips_weights_tr=IPS_tr_p6,
            X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
            cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
            epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
        )
        ev = _eval_p6_stage2_quick(p6, m, alpha=0.85, device=dev)
        ev["train_info"] = info
        p6_res[name] = ev
        log.info(
            "  [EXP5 p6] %-20s | val_c2=%.4f | cap2=%.4f macro=%.4f peak=%.4f ips=%.4f | 5f=%.4f (stk=%.4f) | %.3f ms/u (%dp)",
            name, ev["val_cap2"], ev["p6_1k_cap2"], ev["p6_1k_macro"], ev["p6_1k_peak"],
            ev["p6_1k_ips_peak"], ev["strict_5fold"]["cold_ndcg@20"], ev["strict_5fold"]["sticky_ndcg@20"],
            ev["cpu_ms_per_user"], ev["n_params"],
        )

    # Also test best STRM on ug1k!
    s2_ug = ug["s2"]
    n_h = len(s2_ug["X_u_main"])
    X_tr_ug = np.concatenate([s2_ug["X_u_oof"][:n_h], s2_ug["X_u_main"]], axis=0).astype(np.float32)
    Y_tr_ug = np.concatenate([s2_ug["Y_u_oof"][:n_h], s2_ug["Y_u_main"]], axis=0).astype(np.float32)
    A_tr_ug = np.concatenate([s2_ug["A_u_oof"][:n_h], s2_ug["A_u_main"]], axis=0).astype(np.int64)
    PA_tr_ug = np.concatenate([s2_ug["PA_u_oof"][:n_h], s2_ug["PA_u_main"]], axis=0).astype(np.float32)
    IPS_tr_ug = np.concatenate([s2_ug["IPS_u_oof"][:n_h], s2_ug["IPS_u_main"]], axis=0).astype(np.float32)

    ug_res: dict[str, Any] = {}
    for name, mk in (
        ("ug_strm_set_T2", lambda: STRMStage2Ranker(43, d_model=32, n_steps=2, use_set_context=True)),
        ("ug_strm_set_T3", lambda: STRMStage2Ranker(43, d_model=32, n_steps=3, use_set_context=True)),
    ):
        m, info = train_stage2_ranker(
            mk(), X_tr_ug, Y_tr_ug, A_tr_ug, pure_aud_tr=PA_tr_ug, ips_weights_tr=IPS_tr_ug,
            X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
            cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35,
            epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
        )
        ev = _eval_ug1k_stage2_quick(ug, m, alpha=0.85, device=dev)
        ev["train_info"] = info
        ug_res[name] = ev
        log.info(
            "  [EXP5 ug] %-20s | val=%.4f | cold=%.4f ultra=%.4f r6=%.4f | 5f=%.4f | %.3f ms/u",
            name, ev["val_peak"], ev["ug1k_cold"], ev["ug1k_ultra_5_40"], ev["ug1k_r6"],
            ev["strict_5fold"]["cold_ndcg@20"], ev["cpu_ms_per_user"],
        )

    out = {"bench_p6": p6_res, "ug1k": ug_res}
    _atomic_write_json(p6["w2_dir"] / "exp5_a11_strm_looped.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 6: A09 (`Taste2LoRA`) & A10 (`Mini-TastePFN` / `Mini-WHALE`)
# ---------------------------------------------------------------------------


def run_exp6_lora_pfn_whale(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Exp 6: Falsify `Taste2LoRA` (`A09`) & `Mini-TastePFN` / `Mini-WHALE` (`A10`) on p6 & ug1k."""
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [EXP 6] A09 Taste2LoRA & A10 Mini-TastePFN / Mini-WHALE ===")

    # --- bench_p6 ---
    s2_p6 = p6["s2"]
    vp6 = p6["vp6"]
    arts_p6 = p6["arts"]
    X_tr = np.concatenate([s2_p6["X_tr_oof"], s2_p6["X_tr_main"]], axis=0).astype(np.float32)
    Y_tr = np.concatenate([s2_p6["Y_tr_oof"], s2_p6["Y_tr_main"]], axis=0).astype(np.float32)
    A_tr = np.concatenate([s2_p6["A_tr_oof"], s2_p6["A_tr_main"]], axis=0).astype(np.int64)
    PA_tr = np.concatenate([s2_p6["PA_tr_oof"], s2_p6["PA_tr_main"]], axis=0).astype(np.float32)
    IPS_tr = np.concatenate([s2_p6["IPS_tr_oof"], s2_p6["IPS_tr_main"]], axis=0).astype(np.float32)

    embs_p6_main = {"cf": p6["cf_warm_s"], "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}
    embs_p6_oof = {"cf": p6["f5_a02"]["oof_cf_ind_g"], "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}
    embs_p6_r6 = {"cf": p6["cf_r6_warm_s"], "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}

    p6_res: dict[str, Any] = {}

    # 6a. Mini-WHALE (`Wukong + HSTU`)
    m_wh, info_wh = train_stage2_ranker(
        MiniWHALERanker(43, d_emb=32, n_fm=16, dropout=0.25),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    ev_wh = _eval_p6_stage2_quick(p6, m_wh, alpha=0.85, device=dev)
    ev_wh["train_info"] = info_wh
    p6_res["mini_whale"] = ev_wh
    log.info("  [EXP6 p6] Mini-WHALE   | val_c2=%.4f | cap2=%.4f macro=%.4f peak=%.4f | 5f=%.4f | %.3f ms/u",
             ev_wh["val_cap2"], ev_wh["p6_1k_cap2"], ev_wh["p6_1k_macro"], ev_wh["p6_1k_peak"],
             ev_wh["strict_5fold"]["cold_ndcg@20"], ev_wh["cpu_ms_per_user"])

    # 6b. Taste2LoRA (`A09`, S=2 multi-slot coordinate-invariant hypernetwork!)
    hs_oof = _build_hist_stats_coord_free(s2_p6["h_tr_oof_idx"], s2_p6["h_tr_oof_w"], s2_p6["h_tr_oof_mask"], embs_p6_oof, vp6["atyp_clap2"], vp6["atyp_mulan"], arts_p6)
    hs_main = _build_hist_stats_coord_free(s2_p6["h_tr_main_idx"], s2_p6["h_tr_main_w"], s2_p6["h_tr_main_mask"], embs_p6_main, vp6["atyp_clap2"], vp6["atyp_mulan"], arts_p6)
    hs_tr = np.concatenate([hs_oof, hs_main], axis=0)
    hm_tr = np.concatenate([s2_p6["h_tr_oof_mask"], s2_p6["h_tr_main_mask"]], axis=0)
    hs_val = _build_hist_stats_coord_free(s2_p6["h_val_idx"], s2_p6["h_val_w"], s2_p6["h_val_mask"], embs_p6_main, vp6["atyp_clap2"], vp6["atyp_mulan"], arts_p6)
    hs_te = _build_hist_stats_coord_free(s2_p6["h_te_idx"], s2_p6["h_te_w"], s2_p6["h_te_mask"], embs_p6_main, vp6["atyp_clap2"], vp6["atyp_mulan"], arts_p6)
    hs_r6 = _build_hist_stats_coord_free(s2_p6["h_r6_idx"], s2_p6["h_r6_w"], s2_p6["h_r6_mask"], embs_p6_r6, vp6["atyp_clap2"], vp6["atyp_mulan"], arts_p6)

    def _f5_lora_p6(fi: int, f5d: dict, c: dict) -> dict[str, np.ndarray]:
        cf_fi = np.asarray(c["f5_a02"][f"cf_ind_f{fi}"], dtype=np.float32)
        em = {"cf": cf_fi, "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}
        hs = _build_hist_stats_coord_free(f5d[f"h_idx_f{fi}"], f5d[f"h_w_f{fi}"], f5d[f"h_mask_f{fi}"], em, vp6["atyp_clap2"], vp6["atyp_mulan"], arts_p6)
        return {"u_hist_stats": hs, "u_hist_mask": f5d[f"h_mask_f{fi}"]}

    m_lora, info_lora = train_stage2_ranker(
        Taste2LoRAStage2Ranker(43, hist_feat_dim=8, hidden_dim=64, lora_rank=4, n_slots=2, dropout=0.25, lora_l2=2e-3),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        extra_tr={"u_hist_stats": hs_tr, "u_hist_mask": hm_tr},
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        extra_val={"u_hist_stats": hs_val, "u_hist_mask": s2_p6["h_val_mask"]},
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    ev_lora = _eval_p6_stage2_quick(
        p6, m_lora, alpha=0.85,
        extra_val={"u_hist_stats": hs_val, "u_hist_mask": s2_p6["h_val_mask"]},
        extra_te={"u_hist_stats": hs_te, "u_hist_mask": s2_p6["h_te_mask"]},
        extra_r6={"u_hist_stats": hs_r6, "u_hist_mask": s2_p6["h_r6_mask"]},
        extra_f5_fn=_f5_lora_p6, device=dev,
    )
    ev_lora["train_info"] = info_lora
    p6_res["taste2lora_s2"] = ev_lora
    log.info("  [EXP6 p6] Taste2LoRA   | val_c2=%.4f | cap2=%.4f macro=%.4f peak=%.4f | 5f=%.4f | %.3f ms/u",
             ev_lora["val_cap2"], ev_lora["p6_1k_cap2"], ev_lora["p6_1k_macro"], ev_lora["p6_1k_peak"],
             ev_lora["strict_5fold"]["cold_ndcg@20"], ev_lora["cpu_ms_per_user"])

    # 6c. Mini-TastePFN (`A10`, coordinate-free pairwise cross-attention over top-32 history!)
    ps_oof = _build_pair_sims_coord_free(s2_p6["C_tr_oof"], s2_p6["h_tr_oof_idx"], s2_p6["h_tr_oof_w"], s2_p6["h_tr_oof_mask"], embs_p6_oof, device=dev)
    ps_main = _build_pair_sims_coord_free(s2_p6["C_tr_main"], s2_p6["h_tr_main_idx"], s2_p6["h_tr_main_w"], s2_p6["h_tr_main_mask"], embs_p6_main, device=dev)
    ps_tr = np.concatenate([ps_oof, ps_main], axis=0)
    ps_val = _build_pair_sims_coord_free(s2_p6["C_val"], s2_p6["h_val_idx"], s2_p6["h_val_w"], s2_p6["h_val_mask"], embs_p6_main, device=dev)
    ps_te = _build_pair_sims_coord_free(s2_p6["C_te"], s2_p6["h_te_idx"], s2_p6["h_te_w"], s2_p6["h_te_mask"], embs_p6_main, device=dev)
    ps_r6 = _build_pair_sims_coord_free(s2_p6["C_r6"], s2_p6["h_r6_idx"], s2_p6["h_r6_w"], s2_p6["h_r6_mask"], embs_p6_r6, device=dev)

    def _f5_pfn_p6(fi: int, f5d: dict, c: dict) -> dict[str, np.ndarray]:
        cf_fi = np.asarray(c["f5_a02"][f"cf_ind_f{fi}"], dtype=np.float32)
        em = {"cf": cf_fi, "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}
        ps = _build_pair_sims_coord_free(f5d[f"C_f{fi}"], f5d[f"h_idx_f{fi}"], f5d[f"h_w_f{fi}"], f5d[f"h_mask_f{fi}"], em, device=dev).astype(np.float32)
        return {"pair_sims": ps, "u_hist_mask": f5d[f"h_mask_f{fi}"]}

    m_pfn, info_pfn = train_stage2_ranker(
        MiniTastePFNRanker(43, pair_dim=5, d_model=24, n_heads=4, hidden_dim=64, dropout=0.20),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        extra_tr={"pair_sims": ps_tr.astype(np.float32), "u_hist_mask": hm_tr},
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        extra_val={"pair_sims": ps_val.astype(np.float32), "u_hist_mask": s2_p6["h_val_mask"]},
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
        epochs=14, batch_size=64, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    ev_pfn = _eval_p6_stage2_quick(
        p6, m_pfn, alpha=0.85,
        extra_val={"pair_sims": ps_val.astype(np.float32), "u_hist_mask": s2_p6["h_val_mask"]},
        extra_te={"pair_sims": ps_te.astype(np.float32), "u_hist_mask": s2_p6["h_te_mask"]},
        extra_r6={"pair_sims": ps_r6.astype(np.float32), "u_hist_mask": s2_p6["h_r6_mask"]},
        extra_f5_fn=_f5_pfn_p6, device=dev,
    )
    ev_pfn["train_info"] = info_pfn
    p6_res["mini_tastepfn"] = ev_pfn
    log.info("  [EXP6 p6] Mini-TastePFN| val_c2=%.4f | cap2=%.4f macro=%.4f peak=%.4f | 5f=%.4f | %.3f ms/u",
             ev_pfn["val_cap2"], ev_pfn["p6_1k_cap2"], ev_pfn["p6_1k_macro"], ev_pfn["p6_1k_peak"],
             ev_pfn["strict_5fold"]["cold_ndcg@20"], ev_pfn["cpu_ms_per_user"])

    # Free large pair_sims before ug1k
    del ps_oof, ps_main, ps_tr, ps_val, ps_te, ps_r6

    # --- ug1k: Test Mini-WHALE + Taste2LoRA + Mini-TastePFN ---
    s2_ug = ug["s2"]
    vug = ug["vug"]
    arts_ug = ug["arts"]
    n_h = len(s2_ug["X_u_main"])
    X_ug = np.concatenate([s2_ug["X_u_oof"][:n_h], s2_ug["X_u_main"]], axis=0).astype(np.float32)
    Y_ug = np.concatenate([s2_ug["Y_u_oof"][:n_h], s2_ug["Y_u_main"]], axis=0).astype(np.float32)
    A_ug = np.concatenate([s2_ug["A_u_oof"][:n_h], s2_ug["A_u_main"]], axis=0).astype(np.int64)
    PA_ug = np.concatenate([s2_ug["PA_u_oof"][:n_h], s2_ug["PA_u_main"]], axis=0).astype(np.float32)
    IPS_ug = np.concatenate([s2_ug["IPS_u_oof"][:n_h], s2_ug["IPS_u_main"]], axis=0).astype(np.float32)

    ug_res: dict[str, Any] = {}
    m_uwh, info_uwh = train_stage2_ranker(
        MiniWHALERanker(43, d_emb=32, n_fm=16, dropout=0.25),
        X_ug, Y_ug, A_ug, pure_aud_tr=PA_ug, ips_weights_tr=IPS_ug,
        X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    ev_uwh = _eval_ug1k_stage2_quick(ug, m_uwh, alpha=0.85, device=dev)
    ev_uwh["train_info"] = info_uwh
    ug_res["ug_mini_whale"] = ev_uwh
    log.info("  [EXP6 ug] Mini-WHALE   | val=%.4f | cold=%.4f ultra=%.4f folk=%.4f jazz=%.4f | 5f=%.4f",
             ev_uwh["val_peak"], ev_uwh["ug1k_cold"], ev_uwh["ug1k_ultra_5_40"],
             ev_uwh["ug1k_by_genre"].get("folk_psych_world", 0.0), ev_uwh["ug1k_by_genre"].get("jazz_ambient_exp", 0.0),
             ev_uwh["strict_5fold"]["cold_ndcg@20"])

    # Taste2LoRA on ug1k (`W2A-BUG-3` fix: strictly use `cf_r6_deql_s` on R6!)
    em_ug_m = {"cf": ug["cf_deql_s"], "mu": vug["mu_s"], "c2": vug["clap2_s"], "mert": vug["mert_s"]}
    em_ug_o = {"cf": ug["uf5_a02"]["oof_cf_ind_g"], "mu": vug["mu_s"], "c2": vug["clap2_s"], "mert": vug["mert_s"]}
    em_ug_r6 = {"cf": ug["cf_r6_deql_s"], "mu": vug["mu_s"], "c2": vug["clap2_s"], "mert": vug["mert_s"]}
    uhs_o = _build_hist_stats_coord_free(s2_ug["h_tr_oof_idx"][:n_h], s2_ug["h_tr_oof_w"][:n_h], s2_ug["h_tr_oof_mask"][:n_h], em_ug_o, vug["atyp_clap2"], vug["atyp_mulan"], arts_ug)
    uhs_m = _build_hist_stats_coord_free(s2_ug["h_tr_main_idx"], s2_ug["h_tr_main_w"], s2_ug["h_tr_main_mask"], em_ug_m, vug["atyp_clap2"], vug["atyp_mulan"], arts_ug)
    uhs_tr = np.concatenate([uhs_o, uhs_m], axis=0)
    uhm_tr = np.concatenate([s2_ug["h_tr_oof_mask"][:n_h], s2_ug["h_tr_main_mask"]], axis=0)
    uhs_val = _build_hist_stats_coord_free(s2_ug["h_val_idx"], s2_ug["h_val_w"], s2_ug["h_val_mask"], em_ug_m, vug["atyp_clap2"], vug["atyp_mulan"], arts_ug)
    uhs_t = _build_hist_stats_coord_free(s2_ug["h_t_idx"], s2_ug["h_t_w"], s2_ug["h_t_mask"], em_ug_m, vug["atyp_clap2"], vug["atyp_mulan"], arts_ug)
    uhs_c = _build_hist_stats_coord_free(s2_ug["h_c_idx"], s2_ug["h_c_w"], s2_ug["h_c_mask"], em_ug_m, vug["atyp_clap2"], vug["atyp_mulan"], arts_ug)
    uhs_r = _build_hist_stats_coord_free(s2_ug["h_r_idx"], s2_ug["h_r_w"], s2_ug["h_r_mask"], em_ug_r6, vug["atyp_clap2"], vug["atyp_mulan"], arts_ug)

    def _f5_lora_ug(fi: int, f5d: dict, c: dict) -> dict[str, np.ndarray]:
        cf_fi = np.asarray(c["uf5_a02"][f"cf_ind_f{fi}"], dtype=np.float32)
        em = {"cf": cf_fi, "mu": vug["mu_s"], "c2": vug["clap2_s"], "mert": vug["mert_s"]}
        hs = _build_hist_stats_coord_free(f5d[f"h_idx_f{fi}"], f5d[f"h_w_f{fi}"], f5d[f"h_mask_f{fi}"], em, vug["atyp_clap2"], vug["atyp_mulan"], arts_ug)
        return {"u_hist_stats": hs, "u_hist_mask": f5d[f"h_mask_f{fi}"]}

    m_ulora, info_ulora = train_stage2_ranker(
        Taste2LoRAStage2Ranker(43, hist_feat_dim=8, hidden_dim=64, lora_rank=4, n_slots=2, dropout=0.25, lora_l2=2e-3),
        X_ug, Y_ug, A_ug, pure_aud_tr=PA_ug, ips_weights_tr=IPS_ug,
        extra_tr={"u_hist_stats": uhs_tr, "u_hist_mask": uhm_tr},
        X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
        extra_val={"u_hist_stats": uhs_val, "u_hist_mask": s2_ug["h_val_mask"]},
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    ev_ulora = _eval_ug1k_stage2_quick(
        ug, m_ulora, alpha=0.85,
        extra_val={"u_hist_stats": uhs_val, "u_hist_mask": s2_ug["h_val_mask"]},
        extra_t={"u_hist_stats": uhs_t, "u_hist_mask": s2_ug["h_t_mask"]},
        extra_c={"u_hist_stats": uhs_c, "u_hist_mask": s2_ug["h_c_mask"]},
        extra_r={"u_hist_stats": uhs_r, "u_hist_mask": s2_ug["h_r_mask"]},
        extra_f5_fn=_f5_lora_ug, device=dev,
    )
    ev_ulora["train_info"] = info_ulora
    ug_res["ug_taste2lora_s2"] = ev_ulora
    log.info("  [EXP6 ug] Taste2LoRA   | val=%.4f | cold=%.4f ultra=%.4f folk=%.4f jazz=%.4f | 5f=%.4f",
             ev_ulora["val_peak"], ev_ulora["ug1k_cold"], ev_ulora["ug1k_ultra_5_40"],
             ev_ulora["ug1k_by_genre"].get("folk_psych_world", 0.0), ev_ulora["ug1k_by_genre"].get("jazz_ambient_exp", 0.0),
             ev_ulora["strict_5fold"]["cold_ndcg@20"])

    out = {"bench_p6": p6_res, "ug1k": ug_res}
    _atomic_write_json(p6["w2_dir"] / "exp6_a09_a10_lora_pfn_whale.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 7: A14 (`1-Step MeanFlow` / `DiffCold` Cold-Start Generation)
# ---------------------------------------------------------------------------


def run_exp7_meanflow_diffcold(
    p6: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Exp 7: Falsify Flow-Matching `DiffCold` multi-hypothesis cold-start (`A14`).

    Fixes `W2A-BUG-1` (strictly fold-clean `Z_tgt_f{fi}` & R6-clean `Z_tgt_r6`) and
    `W2A-FK-2` (proper velocity Flow Matching ODE with verified `mean pairwise cos < 0.70`!).
    """
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [EXP 7] A14 Flow-Matching DiffCold Multi-Hypothesis Cold-Start (Clean Targets + Verified Diversity) ===")

    vp6 = p6["vp6"]
    arts = p6["arts"]
    X_aud = np.concatenate([vp6["mu_s"][:, :128], vp6["clap2_s"][:, :128], vp6["mert_s"][:, :128], vp6["stems_w"][:, :64]], axis=1).astype(np.float32)
    X_aud /= np.linalg.norm(X_aud, axis=1, keepdims=True) + 1e-8
    clean_tgts = _load_or_build_p6_clean_targets(p6, seed=seed)
    ips_w = (1.0 / np.sqrt(np.maximum(p6["pop_p6"], 1.0))).astype(np.float32)
    ips_w = np.clip(ips_w / float(np.median(ips_w[p6["pop_p6"] > 0])), 0.4, 3.0)

    # 1. Strict 5-fold 0-play-artist (folds 0-1) vs deterministic Wave-1 A02 inductive projector!
    f5_a02 = p6["f5_a02"]
    fold_assign = f5_a02["fold_assign"]
    ext_tr = p6["bench_dir"] / "bench_1k_cache" / "ext_lb_train_40k.npz"
    cfg_s1 = make_p6g_v3_config(artist_coherence_beta=0.0)

    det_nd, mf_nd, bl_nd = [], [], []
    det_auc, mf_auc, bl_auc = [], [], []
    det_light, mf_light, bl_light = [], [], []
    mf_info_0: dict[str, Any] = {}
    pw_cos_0 = 0.0

    for fi in range(2):
        f_arts = f5_a02[f"f_arts_{fi}"]
        is_ho = fold_assign == fi
        cf_det = np.asarray(f5_a02[f"cf_ind_f{fi}"], dtype=np.float32)
        cf_det /= np.linalg.norm(cf_det, axis=1, keepdims=True) + 1e-8
        Z_tgt_fi = clean_tgts[f"Z_tgt_f{fi}"]
        svd_m_fi = clean_tgts[f"svd_mask_f{fi}"]

        tr_m = (~is_ho) & svd_m_fi
        tr_arts = np.unique(arts[tr_m])
        rng = np.random.default_rng(seed + fi)
        va_a = set(rng.choice(tr_arts, size=max(1, len(tr_arts) // 10), replace=False).tolist())
        va_m = tr_m & np.isin(arts, list(va_a))
        fit_m = tr_m & (~va_m)

        mf, mf_info = train_meanflow_diffcold(
            X_aud[fit_m], Z_tgt_fi[fit_m], cond_val=X_aud[va_m], target_val=Z_tgt_fi[va_m],
            ips_weights=ips_w[fit_m], hidden_dim=384, epochs=55, batch_size=256, lr=1.5e-3,
            fd_cov_weight=0.15, noise_scale=0.85, seed=seed + fi, device=dev,
        )
        hyps = mf.sample_hypotheses(X_aud, n_hyp=4, n_ode_steps=4, noise_scale=0.85, seed=seed + fi, device=dev)
        if fi == 0:
            mf_info_0 = mf_info
            # Verify multi-hypothesis diversity (`W2A-FK-2` anti-collapse check: mean pairwise cos < 0.70!)
            pw_list = []
            for m1 in range(4):
                for m2 in range(m1 + 1, 4):
                    pw_list.append(float(np.mean(np.sum(hyps[is_ho, m1] * hyps[is_ho, m2], axis=1))))
            pw_cos_0 = float(np.mean(pw_list))
            log.info("  [EXP7 W2A-FK-2 CHECK] M=4 hypothesis mean pairwise cos = %.4f (must be < 0.70)", pw_cos_0)
            assert pw_cos_0 < 0.70, f"DiffCold mode collapse detected: pairwise cos = {pw_cos_0:.4f}"

        excl_a = {int(x) for x in f_arts}
        prec_fi = fit_debiased_taste_precision(cf_det, ext_tr, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
        bg_fi = compute_exposure_background_gram(cf_det, p6["pop_p6"], eta=0.50, allow_mask=~is_ho)
        hyp_mean = hyps.mean(axis=1)
        hyp_mean /= np.linalg.norm(hyp_mean, axis=1, keepdims=True) + 1e-8
        prec_mf = fit_debiased_taste_precision(hyp_mean, ext_tr, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
        bg_mf = compute_exposure_background_gram(hyp_mean, p6["pop_p6"], eta=0.50, allow_mask=~is_ho)

        fi_items, fi_pools, fi_tgts, fi_is_light = [], [], [], []
        for u in p6["eval_users"]:
            tr_i0, tr_w0 = u["c_train_items"]
            te_i0 = np.fromiter(u["c_test_tracks"], dtype=np.int64, count=len(u["c_test_tracks"]))
            te_w0 = np.array([math.log1p(u["c_test_plays"].get(int(t), 1.0)) for t in te_i0], dtype=np.float32)
            all_i = np.concatenate([tr_i0, te_i0])
            all_w = np.concatenate([tr_w0, te_w0])
            in_f = np.isin(arts[all_i], f_arts)
            if in_f.sum() < 1 or (~in_f).sum() < 10:
                continue
            f_tr = all_i[~in_f]
            fi_items.append((f_tr, all_w[~in_f]))
            sm = np.zeros(p6["n_art"], dtype=bool)
            for a in arts[f_tr]:
                sm[int(a)] = True
            fi_pools.append(np.flatnonzero(~sm[arts]))
            fi_tgts.append({int(t) for t in all_i[in_f]})
            fi_is_light.append(u["activity_bucket"] == "light_25_40")

        W_det = solve_eb_ridge_weights_fast(cf_det, fi_items, arts, prec_mat=prec_fi, bg_gram=bg_fi, v3_cfg=cfg_s1)
        W_mf = solve_eb_ridge_weights_fast(hyp_mean, fi_items, arts, prec_mat=prec_mf, bg_gram=bg_mf, v3_cfg=cfg_s1)

        sc_det = zscore_rows((W_det @ cf_det.T).astype(np.float32))
        sc_mf = zscore_rows(score_multi_hypothesis_lse(W_mf, hyps, tau=0.12))
        sc_bl = 0.70 * sc_det + 0.30 * sc_mf

        for j in range(len(fi_items)):
            pool = fi_pools[j]
            tg = fi_tgts[j]
            ta = np.fromiter(tg, dtype=np.int64, count=len(tg))
            pm = np.isin(pool, ta)
            for sc_m, l_nd, l_auc, l_lt in (
                (sc_det, det_nd, det_auc, det_light),
                (sc_mf, mf_nd, mf_auc, mf_light),
                (sc_bl, bl_nd, bl_auc, bl_light),
            ):
                top = fast_rank_subset_artist_capped(sc_m[j], pool, arts, top_k=20, max_per_artist=2)
                nd = extended_rank_metrics(top, tg)["ndcg@20"]
                l_nd.append(nd)
                l_auc.append(fast_roc_auc(sc_m[j, pool], pm))
                if fi_is_light[j]:
                    l_lt.append(nd)

    # 2. Strictly R6-clean target (`Z_tgt_r6`, zero held_r6 leakage!)
    is_r6 = np.zeros(p6["N"], dtype=bool)
    is_r6[p6["held_r6"]] = True
    Z_tgt_r6 = clean_tgts["Z_tgt_r6"]
    r6_fit_m = (~is_r6) & clean_tgts["svd_mask_r6"]
    mf_r6, _ = train_meanflow_diffcold(
        X_aud[r6_fit_m], Z_tgt_r6[r6_fit_m], ips_weights=ips_w[r6_fit_m],
        hidden_dim=384, epochs=55, batch_size=256, lr=1.5e-3, fd_cov_weight=0.15, noise_scale=0.85, seed=seed + 99, device=dev,
    )
    hyps_r6 = mf_r6.sample_hypotheses(X_aud, n_hyp=4, n_ode_steps=4, noise_scale=0.85, seed=seed + 99, device=dev)
    hm_r6 = hyps_r6.mean(axis=1)
    hm_r6 /= np.linalg.norm(hm_r6, axis=1, keepdims=True) + 1e-8
    r6_items = [u["r6_train_items"] for u in p6["eval_users"]]
    prec_r6 = fit_debiased_taste_precision(hm_r6, ext_tr, exclude_track_ids=p6["held_r6_set"], ips_gamma=0.45, cond_max=10.0, seed=seed)
    bg_r6 = compute_exposure_background_gram(hm_r6, p6["pop_p6"], eta=0.50, allow_mask=~is_r6)
    W_r6_mf = solve_eb_ridge_weights_fast(hm_r6, r6_items, arts, prec_mat=prec_r6, bg_gram=bg_r6, v3_cfg=cfg_s1)
    sc_r6_mf = zscore_rows(score_multi_hypothesis_lse(W_r6_mf, hyps_r6, tau=0.12))
    sc_r6_base = zscore_rows(p6["s1"]["base_s1_r6"])
    sc_r6_bl = 0.85 * sc_r6_base + 0.15 * sc_r6_mf

    r6_base_nd, r6_bl_nd, r6_base_unseen, r6_bl_unseen = [], [], [], []
    for ui, u in enumerate(p6["eval_users"]):
        rt = u["r6_test_tracks"]
        if not rt:
            continue
        t_b = fast_rank_subset_artist_capped(sc_r6_base[ui], p6["held_r6"], arts, top_k=20, max_per_artist=2)
        t_m = fast_rank_subset_artist_capped(sc_r6_bl[ui], p6["held_r6"], arts, top_k=20, max_per_artist=2)
        r6_base_nd.append(extended_rank_metrics(t_b, rt)["ndcg@20"])
        r6_bl_nd.append(extended_rank_metrics(t_m, rt)["ndcg@20"])
        rt_u = {t for t in rt if int(arts[t]) not in p6["r6_train_arts"]}
        if rt_u:
            r6_base_unseen.append(extended_rank_metrics(t_b, rt_u)["ndcg@20"])
            r6_bl_unseen.append(extended_rank_metrics(t_m, rt_u)["ndcg@20"])

    out = {
        "model_info": mf_info_0,
        "mean_pairwise_hyp_cos": round(pw_cos_0, 4),
        "strict_0play_2fold": {
            "det_a02_ndcg@20": round(float(np.mean(det_nd)), 5),
            "meanflow_solo_ndcg@20": round(float(np.mean(mf_nd)), 5),
            "det_plus_meanflow_ndcg@20": round(float(np.mean(bl_nd)), 5),
            "det_a02_auc": round(float(np.mean(det_auc)), 5),
            "meanflow_solo_auc": round(float(np.mean(mf_auc)), 5),
            "det_plus_meanflow_auc": round(float(np.mean(bl_auc)), 5),
            "light_25_40_det": round(float(np.mean(det_light)), 5),
            "light_25_40_meanflow": round(float(np.mean(mf_light)), 5),
            "light_25_40_blend": round(float(np.mean(bl_light)), 5),
        },
        "zero_play_r6": {
            "s1_base_r6_ndcg@20": round(float(np.mean(r6_base_nd)), 5),
            "s1_plus_meanflow_r6_ndcg@20": round(float(np.mean(r6_bl_nd)), 5),
            "s1_base_unseen_art_r6": round(float(np.mean(r6_base_unseen)), 5),
            "s1_plus_meanflow_unseen_art_r6": round(float(np.mean(r6_bl_unseen)), 5),
        },
    }
    log.info(
        "  [EXP7 A14] 0-play CF: det=%.4f vs MF=%.4f vs blend=%.4f (AUC %.4f->%.4f, light %.4f->%.4f) | R6 %.4f->%.4f (unseen %.4f->%.4f)",
        out["strict_0play_2fold"]["det_a02_ndcg@20"], out["strict_0play_2fold"]["meanflow_solo_ndcg@20"],
        out["strict_0play_2fold"]["det_plus_meanflow_ndcg@20"], out["strict_0play_2fold"]["det_a02_auc"],
        out["strict_0play_2fold"]["det_plus_meanflow_auc"], out["strict_0play_2fold"]["light_25_40_det"],
        out["strict_0play_2fold"]["light_25_40_blend"], out["zero_play_r6"]["s1_base_r6_ndcg@20"],
        out["zero_play_r6"]["s1_plus_meanflow_r6_ndcg@20"], out["zero_play_r6"]["s1_base_unseen_art_r6"],
        out["zero_play_r6"]["s1_plus_meanflow_unseen_art_r6"],
    )
    _atomic_write_json(p6["w2_dir"] / "exp7_a14_meanflow_diffcold.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 8: A50 (`DealRank 16x32` + `AnchorQE`) + `Moirai-Q` + `Condorcet-Nash`
# ---------------------------------------------------------------------------


def run_exp8_dealrank_anchorqe_moirai_nash(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Exp 8: Falsify `DealRank 16x32`, `AnchorQE` IPS-PRF, `Moirai-Q`, and `Condorcet-Nash`."""
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [EXP 8] A50 DealRank 16x32 + AnchorQE + Moirai-Q + Condorcet-Nash ===")

    s1_p6, s2_p6 = p6["s1"], p6["s2"]
    X_tr = np.concatenate([s2_p6["X_tr_oof"], s2_p6["X_tr_main"]], axis=0).astype(np.float32)
    Y_tr = np.concatenate([s2_p6["Y_tr_oof"], s2_p6["Y_tr_main"]], axis=0).astype(np.float32)
    A_tr = np.concatenate([s2_p6["A_tr_oof"], s2_p6["A_tr_main"]], axis=0).astype(np.int64)
    PA_tr = np.concatenate([s2_p6["PA_tr_oof"], s2_p6["PA_tr_main"]], axis=0).astype(np.float32)
    IPS_tr = np.concatenate([s2_p6["IPS_tr_oof"], s2_p6["IPS_tr_main"]], axis=0).astype(np.float32)

    # 8a. DealRank 16x32 on bench_p6 & ug1k
    m_dr, info_dr = train_stage2_ranker(
        DealRank16x32Ranker(43, d_model=32, n_heads=4, n_buckets=16, bucket_size=32, dropout=0.20),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    ev_dr_p6 = _eval_p6_stage2_quick(p6, m_dr, alpha=0.85, device=dev)
    ev_dr_p6["train_info"] = info_dr
    log.info("  [EXP8 DealRank p6] val_c2=%.4f | cap2=%.4f macro=%.4f peak=%.4f ips=%.4f | 5f=%.4f | %.3f ms/u (%dp)",
             ev_dr_p6["val_cap2"], ev_dr_p6["p6_1k_cap2"], ev_dr_p6["p6_1k_macro"], ev_dr_p6["p6_1k_peak"],
             ev_dr_p6["p6_1k_ips_peak"], ev_dr_p6["strict_5fold"]["cold_ndcg@20"], ev_dr_p6["cpu_ms_per_user"], ev_dr_p6["n_params"])

    s2_ug = ug["s2"]
    n_h = len(s2_ug["X_u_main"])
    X_ug = np.concatenate([s2_ug["X_u_oof"][:n_h], s2_ug["X_u_main"]], axis=0).astype(np.float32)
    Y_ug = np.concatenate([s2_ug["Y_u_oof"][:n_h], s2_ug["Y_u_main"]], axis=0).astype(np.float32)
    A_ug = np.concatenate([s2_ug["A_u_oof"][:n_h], s2_ug["A_u_main"]], axis=0).astype(np.int64)
    PA_ug = np.concatenate([s2_ug["PA_u_oof"][:n_h], s2_ug["PA_u_main"]], axis=0).astype(np.float32)
    IPS_ug = np.concatenate([s2_ug["IPS_u_oof"][:n_h], s2_ug["IPS_u_main"]], axis=0).astype(np.float32)

    m_dr_ug, info_dr_ug = train_stage2_ranker(
        DealRank16x32Ranker(43, d_model=32, n_heads=4, n_buckets=16, bucket_size=32, dropout=0.20),
        X_ug, Y_ug, A_ug, pure_aud_tr=PA_ug, ips_weights_tr=IPS_ug,
        X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    ev_dr_ug = _eval_ug1k_stage2_quick(ug, m_dr_ug, alpha=0.85, device=dev)
    ev_dr_ug["train_info"] = info_dr_ug
    log.info("  [EXP8 DealRank ug] val=%.4f | cold=%.4f ultra=%.4f r6=%.4f | 5f=%.4f | %.3f ms/u",
             ev_dr_ug["val_peak"], ev_dr_ug["ug1k_cold"], ev_dr_ug["ug1k_ultra_5_40"], ev_dr_ug["ug1k_r6"],
             ev_dr_ug["strict_5fold"]["cold_ndcg@20"], ev_dr_ug["cpu_ms_per_user"])

    # 8b. AnchorQE IPS-Weighted Online PRF (`A50`) on bench_p6 Stage-1 (tuned strictly on disjoint internal val!)
    arts = p6["arts"]
    val_seen_m = []
    for u in p6["val_users"]:
        sm = np.zeros(p6["n_art"], dtype=bool)
        for a in u["seen_artists"]:
            sm[a] = True
        val_seen_m.append(sm[arts])
    ev_seen_m = []
    for u in p6["eval_users"]:
        sm = np.zeros(p6["n_art"], dtype=bool)
        for a in u["c_seen_artists"]:
            sm[a] = True
        ev_seen_m.append(sm[arts])

    base_v = _eval_val_scores_fast(s1_p6["base_s1_val"], p6["val_users"], p6["val_pools"], arts, cap=2, plays=p6["plays_p6"])
    best_aqe = {"alpha_max": 0.0, "blend": 0.0, "val_ndcg": base_v["ndcg@20"], "val_r200": base_v["recall@200"]}
    for am in (0.15, 0.25, 0.35):
        W_prf_v, alphas_v = anchor_qe_prf_score(p6["cf_warm_s"], s1_p6["W_cf_val"], val_seen_m, p6["pop_p6"], top_m=10, alpha_max=am, coh_thresh=0.40)
        sc_prf_v = zscore_rows((W_prf_v @ p6["cf_warm_s"].T).astype(np.float32))
        for bl in (0.10, 0.20, 0.35):
            sc_c = (1.0 - bl) * zscore_rows(s1_p6["base_s1_val"]) + bl * sc_prf_v
            mv = _eval_val_scores_fast(sc_c, p6["val_users"], p6["val_pools"], arts, cap=2)
            if mv["recall@200"] > best_aqe["val_r200"] or (mv["ndcg@20"] > best_aqe["val_ndcg"]):
                if mv["ndcg@20"] >= best_aqe["val_ndcg"] - 0.0005 and mv["recall@200"] >= best_aqe["val_r200"]:
                    best_aqe = {"alpha_max": am, "blend": bl, "val_ndcg": mv["ndcg@20"], "val_r200": mv["recall@200"], "mean_alpha": round(float(alphas_v.mean()), 4)}

    am_use = best_aqe["alpha_max"] if best_aqe["alpha_max"] > 0 else 0.20
    bl_use = best_aqe["blend"] if best_aqe["blend"] > 0 else 0.15
    W_prf_ev, alphas_ev = anchor_qe_prf_score(p6["cf_warm_s"], s1_p6["W_cf_ev"], ev_seen_m, p6["pop_p6"], top_m=10, alpha_max=am_use, coh_thresh=0.40)
    sc_prf_ev = (1.0 - bl_use) * zscore_rows(s1_p6["base_s1_eval"]) + bl_use * zscore_rows((W_prf_ev @ p6["cf_warm_s"].T).astype(np.float32))
    r_base_s1, _ = _eval_p6_scores(s1_p6["base_s1_eval"], p6["eval_users"], arts, p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, n_boot=100)
    r_aqe_s1, _ = _eval_p6_scores(sc_prf_ev, p6["eval_users"], arts, p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, n_boot=100)
    aqe_out = {
        "val_base": base_v,
        "val_best": best_aqe,
        "eval_base_cap2": round(float(r_base_s1["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "eval_aqe_cap2": round(float(r_aqe_s1["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "eval_base_r200": round(float(r_base_s1["cold_unseen_artist"]["recall@200"]["mean"]), 5),
        "eval_aqe_r200": round(float(r_aqe_s1["cold_unseen_artist"]["recall@200"]["mean"]), 5),
        "eval_base_light": r_base_s1["cold_unseen_artist"]["by_bucket_ndcg@20"]["light_25_40"],
        "eval_aqe_light": r_aqe_s1["cold_unseen_artist"]["by_bucket_ndcg@20"]["light_25_40"],
        "eval_base_lt": round(float(r_base_s1["cold_unseen_artist"]["long_tail_ndcg@20"]["mean"]), 5),
        "eval_aqe_lt": round(float(r_aqe_s1["cold_unseen_artist"]["long_tail_ndcg@20"]["mean"]), 5),
        "mean_alpha_eval": round(float(alphas_ev.mean()), 4),
    }
    log.info("  [EXP8 AnchorQE] val r200 %.4f->%.4f | 1k cap2 %.4f->%.4f | r200 %.4f->%.4f | light %.4f->%.4f",
             base_v["recall@200"], best_aqe["val_r200"], aqe_out["eval_base_cap2"], aqe_out["eval_aqe_cap2"],
             aqe_out["eval_base_r200"], aqe_out["eval_aqe_r200"], aqe_out["eval_base_light"], aqe_out["eval_aqe_light"])

    # 8c. Moirai-Q Multi-Quantile Uncertainty Head on GloP-MLP500
    m_mq, info_mq = train_stage2_ranker(
        MoiraiQuantileGloP(43, hidden_dim=64, dropout=0.25),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        aux_loss_fn=moirai_pinball_aux_loss,
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    # Tune upside_c and downside_d strictly on internal val!
    best_cd = (0.0, 0.0)
    best_mq_v = -1.0
    for c_up in (0.0, 0.15, 0.30):
        for d_dn in (0.0, 0.15, 0.30):
            m_mq.upside_c, m_mq.downside_d = c_up, d_dn
            pv = predict_stage2_ranker(m_mq, s2_p6["X_val"], device=dev)
            spv = splice_top_k_scores(s1_p6["base_s1_val"], [s2_p6["C_val"][i] for i in range(len(s2_p6["C_val"]))], pv, alpha=0.85)
            mv = _eval_val_scores_fast(spv, p6["val_users"], p6["val_pools"], arts, cap=2)["ndcg@20"]
            if mv > best_mq_v:
                best_mq_v = mv
                best_cd = (c_up, d_dn)
    m_mq.upside_c, m_mq.downside_d = best_cd
    ev_mq = _eval_p6_stage2_quick(p6, m_mq, alpha=0.85, device=dev)
    ev_mq["best_cd_on_val"] = {"upside_c": best_cd[0], "downside_d": best_cd[1]}
    ev_mq["train_info"] = info_mq
    log.info("  [EXP8 Moirai-Q] c=%.2f d=%.2f | val_c2=%.4f | cap2=%.4f peak=%.4f stk=%.4f ips=%.4f | 5f=%.4f",
             best_cd[0], best_cd[1], ev_mq["val_cap2"], ev_mq["p6_1k_cap2"], ev_mq["p6_1k_peak"],
             ev_mq["p6_1k_sticky_cap2"], ev_mq["p6_1k_ips_peak"], ev_mq["strict_5fold"]["cold_ndcg@20"])

    # 8d. Condorcet-Nash (`A36`) vs MAP-DPP + Mode-Coverage on top of GloP-MLP500!
    m_base_g, _ = train_stage2_ranker(
        GloPMLP500(43, hidden_dim=64, dropout=0.25),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    te_preds = predict_stage2_ranker(m_base_g, s2_p6["X_te"], device=dev)
    sp_te_g = splice_top_k_scores(s1_p6["base_s1_eval"], [s2_p6["C_te"][i] for i in range(len(s2_p6["C_te"]))], te_preds, alpha=0.85)
    atyp_avg = 0.5 * (p6["vp6"]["atyp_clap2"] + p6["vp6"]["atyp_mulan"])
    s1_aud_ev = s1_p6["s1_aud"].astype(np.float32)

    def _dpp_fn(ui, sc_u, cand):
        h_idx, h_w = p6["eval_users"][ui]["c_train_items"]
        return mode_coverage_map_dpp_select(
            sc_u, cand, p6["neutral_emb"], arts,
            user_history_emb=p6["neutral_emb"][h_idx], user_history_weights=h_w,
            top_k=20, max_per_artist=2, dpp_gamma=0.06, artist_decay=0.10, mode_cov_weight=0.10,
        )

    def _nash_fn(ui, sc_u, cand):
        h_idx, h_w = p6["eval_users"][ui]["c_train_items"]
        u_at = float(np.mean(atyp_avg[h_idx]))
        at_match = -np.abs(atyp_avg - u_at)
        return condorcet_nash_select(
            sc_u, s1_aud_ev[ui], at_match, cand, p6["neutral_emb"], arts,
            user_history_emb=p6["neutral_emb"][h_idx], user_history_weights=h_w,
            top_k=20, pool_limit=160, max_per_artist=2,
            facet_weights=(0.62, 0.14, 0.12, 0.05, 0.07),
        )

    r_cap2, _ = _eval_p6_scores(sp_te_g, p6["eval_users"], arts, p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, n_boot=100)
    r_dpp, _ = _eval_p6_scores(sp_te_g, p6["eval_users"], arts, p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, custom_top_fn=_dpp_fn, n_boot=100)
    r_nash, _ = _eval_p6_scores(sp_te_g, p6["eval_users"], arts, p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, custom_top_fn=_nash_fn, n_boot=100)

    def _sl_sum(r: dict) -> dict:
        c = r["cold_unseen_artist"]
        return {
            "cold": round(float(c["ndcg@20"]["mean"]), 5),
            "macro": round(float(c["macro_bucket_ndcg@20"]), 5),
            "heavy_201p": c["by_bucket_ndcg@20"]["heavy_201p"],
            "jazz": c["by_genre_ndcg@20"].get("jazz_classical_world", 0.0),
            "ua@20": round(float(c["unique_artists@20"]["mean"]), 3),
            "ild@20": round(float(c["ild@20"]["mean"]), 5),
            "genre_kl@20": round(float(c["genre_calibration_kl@20"]["mean"]), 5),
            "cov@20": c["catalog_coverage@20_pct"],
        }

    slate_out = {"greedy_cap2": _sl_sum(r_cap2), "map_dpp_modecov": _sl_sum(r_dpp), "condorcet_nash": _sl_sum(r_nash)}
    log.info("  [EXP8 Slate] Greedy %.4f (ua=%.2f) | MAP-DPP %.4f (ua=%.2f, heavy=%.4f) | Condorcet-Nash %.4f (ua=%.2f, heavy=%.4f, gKL=%.4f)",
             slate_out["greedy_cap2"]["cold"], slate_out["greedy_cap2"]["ua@20"],
             slate_out["map_dpp_modecov"]["cold"], slate_out["map_dpp_modecov"]["ua@20"], slate_out["map_dpp_modecov"]["heavy_201p"],
             slate_out["condorcet_nash"]["cold"], slate_out["condorcet_nash"]["ua@20"], slate_out["condorcet_nash"]["heavy_201p"],
             slate_out["condorcet_nash"]["genre_kl@20"])

    out = {
        "dealrank_p6": ev_dr_p6,
        "dealrank_ug1k": ev_dr_ug,
        "anchor_qe_p6": aqe_out,
        "moirai_q_p6": ev_mq,
        "slate_diversity_p6": slate_out,
    }
    _atomic_write_json(p6["w2_dir"] / "exp8_a50_dealrank_aqe_moirai_nash.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 9: A18 (`KRA` Temporal Selective-Forgetting + `GemiRec`) on Personal `library.db`
# ---------------------------------------------------------------------------


def run_exp9_kra_personal(
    *,
    data_dir: Path | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Exp 9: Falsify `A18` `KRA` temporal selective forgetting on cleaned personal `library.db` (`mode=ro`) + `GemiRec`."""
    t0 = time.time()
    torch.set_num_threads(16)
    dd = resolve_data_dir(data_dir)
    bench_dir = dd / "bench_p6"
    w2_dir = dd / "phase8_wave2"
    w2_dir.mkdir(parents=True, exist_ok=True)
    db_path = dd / "library.db"
    emb_dir = dd / "embeddings"
    if not (db_path.exists() and emb_dir.exists()):
        return {"skipped": True, "reason": "library.db or embeddings missing"}

    log.info("=== [EXP 9] A18 KRA Temporal Selective-Forgetting on Cleaned Personal library.db (mode=ro) ===")
    cfg = load_config()

    # Cache personal transformed views + bench_p6-fitted inductive projector once in data/phase8_wave2!
    pers_cache_p = w2_dir / "personal_wave2_views.npz"
    bv2 = bench_dir / "embeddings_v2"
    ext_npz = bench_dir / "external_lb_100k.npz"
    store = load_store(emb_dir)
    uni = build_universe_readonly(db_path, store)
    p_keys = list(store.keys)
    p_k2i = {k: i for i, k in enumerate(p_keys)}
    N_p = len(p_keys)

    if pers_cache_p.exists():
        pc = dict(np.load(pers_cache_p, allow_pickle=False))
        p_cf_ind, p_mu_s, p_mu_m, p_mu_st = pc["p_cf_ind"], pc["p_mu_s"], pc["p_mu_m"], pc["p_mu_st"]
        precs_p = {k: pc[f"prec_{k}"] for k in ("cf_ind", "mu_s", "mu_m", "mu_st")}
    else:
        b_mulan = np.asarray(np.load(bv2 / "mulan.npy", mmap_mode="r"), dtype=np.float32)
        b_omar = np.asarray(np.load(bv2 / "omar.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2))
        b_stems = _pool_masked_stems_per_stem(np.load(bv2 / "omar_stems.npy", mmap_mode="r"), np.load(bv2 / "stem_active.npy", mmap_mode="r"))
        b_dyn = np.asarray(np.load(bv2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
        bundle = SharedFeatureBundle.fit(b_mulan, b_omar, b_stems, b_dyn, seed=seed)
        b_views = bundle.transform(b_mulan, b_omar, b_stems, b_dyn)

        pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
        b_arts = pack.track_artist_id
        aud_side = np.concatenate([b_views["mu_s"][:, :128], b_views["omar_w"][:, :128]], axis=1).astype(np.float32)
        aud_side /= np.linalg.norm(aud_side, axis=1, keepdims=True) + 1e-8
        ext_cf = build_external_rdlae_fease_cf_pairs_and_svd(
            ext_npz, audio_side_features=aud_side, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
            deql_b=0.25, fease_gamma=0.20, l3ae_support_c0=15.0, top_k_per_track=35, svd_dim=384,
            preserve_negative_edges=True, neg_top_k_per_track=12, neg_audio_priority_emb=aud_side, seed=seed,
        )
        b_inputs = [b_views["mu_s"], b_views["mu_m"], b_views["mu_st"], b_views["omar_w"], b_views["stems_w"], b_views["dynamics_w"]]
        proj_m, b_cf_raw, _ = train_inductive_cf_projector(
            b_inputs, ext_cf["pairs"], ext_cf["weights"], b_arts,
            neg_pairs=ext_cf["neg_pairs"], neg_weights=ext_cf["neg_weights"],
            anchor_indices=(0, 1), svd_target=ext_cf["svd_target"], svd_mask=ext_cf["svd_mask"],
            proj_dim=512, rank=96, max_steps=750, eval_every=50, patience=5,
            lr=1.8e-3, weight_decay=0.08, geo_weight=0.40, svd_weight=0.30,
            neg_edge_weight=0.20, falcon_strength=0.45, use_lsepair=True, seed=seed,
        )
        b_cf_ind, _, w_cf = whiten_spectral_decay(b_cf_raw, k=512, eps_ratio=0.05, power=0.25, seed=seed)
        precs_p = {
            "cf_ind": fit_debiased_taste_precision(b_cf_ind, ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
            "mu_s": fit_debiased_taste_precision(b_views["mu_s"], ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
            "mu_m": fit_debiased_taste_precision(b_views["mu_m"], ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
            "mu_st": fit_debiased_taste_precision(b_views["mu_st"], ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
        }
        p_mulan = np.asarray(store.mulan, dtype=np.float32)
        p_omar = np.asarray(store.omar, dtype=np.float32).mean(axis=(1, 2))
        p_stems = np.zeros((N_p, 4, 1024), dtype=np.float32)
        p_dyn = np.zeros((N_p, 16), dtype=np.float32)
        v2_present = np.zeros(N_p, dtype=bool)
        v2_idx_arr = np.full(N_p, -1, dtype=np.int64)
        if store.has_v2:
            for i_k, k in enumerate(p_keys):
                r2 = store.v2_index.get(k)
                if r2 is not None:
                    v2_idx_arr[i_k] = r2
                    v2_present[i_k] = True
            present_pos = np.flatnonzero(v2_present)
            for j0 in range(0, len(present_pos), 2048):
                pos_chunk = present_pos[j0 : j0 + 2048]
                rr = v2_idx_arr[pos_chunk]
                p_stems[pos_chunk] = _pool_masked_stems_per_stem(np.asarray(store.omar_stems[rr], dtype=np.float32), np.asarray(store.stem_active[rr], dtype=bool))
                p_dyn[pos_chunk] = np.asarray(store.dynamics[rr], dtype=np.float32).mean(axis=1)
            if not v2_present.all() and v2_present.any():
                p_dyn[~v2_present] = p_dyn[v2_present].mean(axis=0, keepdims=True)
        p_views = bundle.transform(p_mulan, p_omar, p_stems, p_dyn)
        proj_m.eval()
        p_inputs = [p_views["mu_s"], p_views["mu_m"], p_views["mu_st"], p_views["omar_w"], p_views["stems_w"], p_views["dynamics_w"]]
        p_cf_raw = np.zeros((N_p, 512), dtype=np.float32)
        with torch.no_grad():
            for i0 in range(0, N_p, 2048):
                i1 = min(N_p, i0 + 2048)
                p_cf_raw[i0:i1] = proj_m([torch.from_numpy(v[i0:i1]) for v in p_inputs]).numpy()
        p_cf_ind = w_cf.transform(p_cf_raw, l2_norm=True)
        p_mu_s, p_mu_m, p_mu_st = p_views["mu_s"], p_views["mu_m"], p_views["mu_st"]
        np.savez_compressed(
            pers_cache_p,
            p_cf_ind=p_cf_ind, p_mu_s=p_mu_s, p_mu_m=p_mu_m, p_mu_st=p_mu_st,
            **{f"prec_{k}": v for k, v in precs_p.items()},
        )

    art_of = dict(zip(uni.keys, uni.artist))
    con_ro = connect_readonly(db_path)
    try:
        for r in con_ro.execute("SELECT id, artist, album_artist FROM tracks"):
            k = f"track:{r['id']}"
            if k not in art_of:
                art_of[k] = primary_artist(r["artist"] or r["album_artist"])
        for r in con_ro.execute("SELECT id, artist FROM candidates"):
            k = f"candidate:{r['id']}"
            if k not in art_of:
                art_of[k] = primary_artist(r["artist"])
    finally:
        con_ro.close()

    a_map: dict[str, int] = {}
    p_arts = np.zeros(N_p, dtype=np.int64)
    for i, k in enumerate(p_keys):
        a = art_of.get(k) or f"__u_{i}"
        if a not in a_map:
            a_map[a] = len(a_map)
        p_arts[i] = a_map[a]

    # Exact Wave-1 PERS-01 / PERS-02 clean protocols
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0]
    prev = [k for k, s in zip(uni.keys, uni.source) if s == 1]
    local_ts = sorted(t for k in local for t in uni.plays.get(k, []))
    frac = float(cfg.get("eval.test_fraction", 0.3))
    cutoff = int(local_ts[int(len(local_ts) * (1.0 - frac))])
    end = max(t for t, _ in uni.all_plays) + 1
    tr_counts = {k: sum(1 for t in uni.plays.get(k, []) if t < cutoff) for k in local}
    te_counts = {k: sum(1 for t in uni.plays.get(k, []) if cutoff <= t < end) for k in uni.keys}

    lab_c = make_labels(cfg, uni, cutoff, include_feedback=False)
    ql_p_map = dict(zip(lab_c.train_keys, lab_c.ql_plays.tolist()))
    ql_s_map = dict(zip(lab_c.train_keys, lab_c.ql_skips.tolist()))
    u_c_items, u_c_rec = _split_labels_to_user_items(lab_c, p_k2i, uni=uni, cutoff=cutoff)

    # Extract exact chronological pre-cutoff play event stream `(ev_idx, ev_ts)` for KRA!
    ev_idx_l, ev_ts_l = [], []
    for k in local:
        if k not in p_k2i:
            continue
        ki = p_k2i[k]
        for ts in uni.plays.get(k, []):
            if ts < cutoff:
                ev_idx_l.append(ki)
                ev_ts_l.append(float(ts))
    ev_idx = np.asarray(ev_idx_l, dtype=np.int64)
    ev_ts = np.asarray(ev_ts_l, dtype=np.float64)

    # Pre-cutoff internal temporal validation split (70/30 WITHIN ts < cutoff!) to tune KRA hyperparams leak-free!
    pre_sorted = np.sort(ev_ts)
    val_cut = float(pre_sorted[int(0.75 * len(pre_sorted))])
    val_tr_m = ev_ts < val_cut
    val_te_m = (ev_ts >= val_cut) & (ev_ts < cutoff)
    val_tr_set = set(ev_idx[val_tr_m].tolist())
    val_te_new = set(ev_idx[val_te_m].tolist()) - val_tr_set
    local_idx_all = np.array([p_k2i[k] for k in local if k in p_k2i], dtype=np.int64)
    val_eval_pool = np.array([i for i in local_idx_all if i not in val_tr_set], dtype=np.int64)
    val_eval_lab = np.isin(val_eval_pool, list(val_te_new))

    view_list = [
        ("cf_ind", p_cf_ind, precs_p["cf_ind"], 0.45),
        ("mu_s", p_mu_s, precs_p["mu_s"], 0.35),
        ("mu_m", p_mu_m, precs_p["mu_m"], 0.08),
        ("mu_st", p_mu_st, precs_p["mu_st"], 0.12),
    ]

    def _score_kra(ev_i: np.ndarray, ev_t: np.ndarray, hl: float, sg: float, *, fl: float = 0.15, cut_t: float | None = None, neg_idx: np.ndarray | None = None, neg_w: np.ndarray | None = None, steer_str: float = 0.0) -> np.ndarray:
        sc_acc = np.zeros(N_p, dtype=np.float32)
        wt = 0.0
        for _, E, P, wv in view_list:
            w_u = solve_kra_temporal_ridge(
                E, ev_i, ev_t, prec_mat=P, eb_mix=0.45, lam=10.0, bg=3.0,
                half_life_days=hl, shift_forget_gamma=sg, window_size=20,
                shift_cos_thresh=0.25, static_floor=fl, cutoff_ts=cut_t,
            )
            if neg_idx is not None and len(neg_idx) > 0 and steer_str > 0.0:
                w_u = spherical_steer_skip(w_u, E[neg_idx], neg_w, strength=steer_str)
            sv = (E @ w_u).astype(np.float32)
            sv = (sv - sv.mean()) / (sv.std() + 1e-6)
            sc_acc += wv * sv
            wt += wv
        return sc_acc / max(wt, 1e-6)

    # Tune (half_life_days, shift_forget_gamma, static_floor) STRICTLY on pre-cutoff internal temporal split!
    best_kra_cfg = (30.0, 0.35, 0.15)
    best_pre_auc = -1.0
    pre_grid: dict[str, Any] = {}
    for hl in (14.0, 30.0, 60.0, 180.0, 1e6):
        for sg in (0.0, 0.50, 1.50, 3.00):
            fl = 0.15 if hl < 1e5 or sg > 0.0 else 1.0
            _, _, eff_n_val = compute_kra_event_weights(
                p_cf_ind, ev_idx[val_tr_m], ev_ts[val_tr_m],
                half_life_days=hl, shift_forget_gamma=sg, window_size=20,
                shift_cos_thresh=0.25, static_floor=fl, cutoff_ts=val_cut,
            )
            sc_v = _score_kra(ev_idx[val_tr_m], ev_ts[val_tr_m], hl, sg, fl=fl, cut_t=val_cut)
            auc_v = float(personal_roc_auc(sc_v[val_eval_pool], val_eval_lab)) if val_eval_lab.any() else 0.5
            pre_grid[f"hl{int(hl)}_sg{sg:.2f}"] = {"auc": round(auc_v, 5), "eff_n": round(eff_n_val, 1)}
            if auc_v > best_pre_auc:
                best_pre_auc = auc_v
                best_kra_cfg = (hl, sg, fl)
    hl_best, sg_best, fl_best = best_kra_cfg
    _, _, eff_n_full_best = compute_kra_event_weights(
        p_cf_ind, ev_idx, ev_ts, half_life_days=hl_best, shift_forget_gamma=sg_best,
        window_size=20, shift_cos_thresh=0.25, static_floor=fl_best, cutoff_ts=float(cutoff),
    )
    log.info("  [EXP9 KRA] Pre-cutoff internal temporal val best: hl=%.0fd sg=%.2f fl=%.2f (eff_n=%.1f/%d, pre-cut AUC=%.4f vs static=%.4f)",
             hl_best, sg_best, fl_best, eff_n_full_best, len(ev_idx), best_pre_auc, pre_grid["hl1000000_sg0.00"]["auc"])

    # Build clean PERS-01 veto + PU-clean chrono/new sets (exact match to Wave 1!)
    veto_keys, veto_is_play, veto_skips = [], [], []
    art_has_play, art_has_skip = set(), set()
    for k in local:
        if tr_counts.get(k, 0) > 0 or ql_p_map.get(k, 0) > 0 or ql_s_map.get(k, 0) > 0:
            continue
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
    veto_arts = np.array([p_arts[p_k2i[k]] for k in veto_keys], dtype=np.int64)

    new_pos_keys = [k for k in local if tr_counts.get(k, 0) == 0 and ql_p_map.get(k, 0) == 0 and te_counts.get(k, 0) > 0]
    skip_neg_keys = [veto_keys[i] for i in range(len(veto_keys)) if not veto_is_play[i]]
    pu_keys = new_pos_keys + skip_neg_keys
    pu_lab = np.array([True] * len(new_pos_keys) + [False] * len(skip_neg_keys), dtype=bool)
    pu_idx = np.array([p_k2i[k] for k in pu_keys], dtype=np.int64)

    specs_w1 = [
        UnifiedViewSpec("cf_ind", p_cf_ind, None, w_ridge=0.45, eb_prec=precs_p["cf_ind"]),
        UnifiedViewSpec("mu_s", p_mu_s, None, w_ridge=0.35, eb_prec=precs_p["mu_s"]),
        UnifiedViewSpec("mu_m", p_mu_m, None, w_ridge=0.08, eb_prec=precs_p["mu_m"]),
        UnifiedViewSpec("mu_st", p_mu_st, None, w_ridge=0.12, eb_prec=precs_p["mu_st"]),
    ]
    sc_w1_static = EigenRhythmUnifiedV3(specs_w1, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.45)).score([u_c_items], p_arts, user_recs=[u_c_rec])[0]

    chrono_res: dict[str, Any] = {
        "wave1_static_eb_ridge": round(float(personal_roc_auc(sc_w1_static[pu_idx], pu_lab)), 5),
    }
    for lbl, hl, sg, fl in (
        ("kra_precut_tuned", hl_best, sg_best, fl_best),
        ("kra_decay_only_hl14_fl15", 14.0, 0.0, 0.15),
        ("kra_decay_only_hl30_fl15", 30.0, 0.0, 0.15),
        ("kra_session_hl14_sg150_fl15", 14.0, 1.50, 0.15),
        ("kra_session_hl30_sg150_fl15", 30.0, 1.50, 0.15),
        ("kra_session_hl14_sg150_fl00", 14.0, 1.50, 0.00),
    ):
        _, _, en_c = compute_kra_event_weights(p_cf_ind, ev_idx, ev_ts, half_life_days=hl, shift_forget_gamma=sg, window_size=20, shift_cos_thresh=0.25, static_floor=fl, cutoff_ts=float(cutoff))
        sc_k = _score_kra(ev_idx, ev_ts, hl, sg, fl=fl, cut_t=float(cutoff))
        chrono_res[lbl] = {"auc": round(float(personal_roc_auc(sc_k[pu_idx], pu_lab)), 5), "eff_n": round(en_c, 1)}

    # STRICT ARTIST-GROUPED 5-FOLD OOF veto/skip-vs-play (`W1-BUG-5` + `W2A-BUG-2` fix!)
    # Plus mandatory ZERO-SKIP-LABEL controls (`-W_pos` and `unlabeled_post_cutoff_steering`)!
    uniq_va = np.unique(veto_arts)
    rng_v = np.random.default_rng(seed)
    art_to_fold = {int(a): int(f) for a, f in zip(uniq_va, rng_v.integers(0, 5, size=len(uniq_va)))}
    fold_ids = np.array([art_to_fold[int(a)] for a in veto_arts], dtype=np.int64)

    veto_res: dict[str, dict] = {}
    for m_label, mode in (
        ("control_w1_static_no_neg", "w1_none"),
        ("control_neg_w_pos_zero_labels", "neg_w_pos"),
        ("control_unlabeled_steer_zero_labels", "unlabeled_steer"),
        ("wave1_spherical_steer_art5f", "w1_steer"),
        ("kra_tuned_no_neg", "kra_none"),
        ("kra_unlabeled_steer_zero_labels", "kra_unlabeled_steer"),
        ("kra_tuned_spherical_steer_art5f", "kra_steer"),
    ):
        oof = np.zeros(len(veto_keys), dtype=np.float32)
        for fi in range(5):
            vm = fold_ids == fi
            val_art_set = set(veto_arts[vm].tolist())
            if mode in ("unlabeled_steer", "kra_unlabeled_steer"):
                # Unlabeled control: steer away from ALL non-fold post-cutoff tracks (plays + skips equally!)
                tr_all = [i for i in range(len(veto_keys)) if not vm[i]]
                neg_i = np.array([p_k2i[veto_keys[i]] for i in tr_all], dtype=np.int64)
                neg_w = np.ones(len(tr_all), dtype=np.float32)
            else:
                tr_sk = [i for i in range(len(veto_keys)) if (not vm[i]) and (not veto_is_play[i])]
                neg_i = np.array([p_k2i[veto_keys[i]] for i in tr_sk], dtype=np.int64)
                neg_w = np.array([math.log1p(veto_skips[i]) for i in tr_sk], dtype=np.float32)
            assert set(p_arts[neg_i].tolist()).isdisjoint(val_art_set), "Artist overlap leak in personal veto 5-fold!"

            if mode == "w1_none":
                sc = sc_w1_static
            elif mode == "neg_w_pos":
                sc = -sc_w1_static
            elif mode in ("w1_steer", "unlabeled_steer"):
                sc_acc = np.zeros(N_p, dtype=np.float32)
                wt = 0.0
                for _, E, P, wv in view_list:
                    w_pos = solve_eb_ridge_weights_fast(E, [u_c_items], p_arts, prec_mat=P, eb_mix=0.45, lam=10.0, bg=3.0, art_alpha=0.25, user_recs=[u_c_rec], rec_boost=0.45)[0]
                    w_st = spherical_steer_skip(w_pos, E[neg_i], neg_w, strength=0.40)
                    sv = (E @ w_st).astype(np.float32)
                    sc_acc += wv * ((sv - sv.mean()) / (sv.std() + 1e-6))
                    wt += wv
                sc = sc_acc / wt
            elif mode == "kra_none":
                sc = _score_kra(ev_idx, ev_ts, hl_best, sg_best, fl=fl_best, cut_t=float(cutoff))
            else:
                sc = _score_kra(ev_idx, ev_ts, hl_best, sg_best, fl=fl_best, cut_t=float(cutoff), neg_idx=neg_i, neg_w=neg_w, steer_str=0.40)
            oof[vm] = sc[veto_idx[vm]]
        vm_all = veto_metrics(oof, veto_is_play_arr)
        vm_in = veto_metrics(oof[veto_in_art_idx], veto_is_play_arr[veto_in_art_idx]) if veto_in_art_idx else {"auc": 0.0, "skip_supp@20": 0.0}
        veto_res[m_label] = {
            "veto_skip_auc": round(float(vm_all["auc"]), 5),
            "veto_skip_supp@20": round(float(vm_all.get("skip_supp@20", 0.0)), 5),
            "veto_in_art_auc": round(float(vm_in["auc"]), 5),
            "veto_in_art_supp@20": round(float(vm_in.get("skip_supp@20", 0.0)), 5),
        }

    # Unseen-artist `artist/local` & `artist/sticky` with fixed KRA vs Wave-1!
    played_artists = sorted({art_of[k] for k in local})
    held = {a for a in played_artists if _hash_holdout(a)}
    lab_a = make_labels(cfg, uni, end, exclude_artists=held, include_feedback=False)
    a_pool_keys = [k for k in local if art_of[k] in held]
    a_pool_gains = np.array([np.log2(1 + len(uni.plays.get(k, []))) for k in a_pool_keys])
    a_st_keys = [k for k in prev if art_of[k] in held and uni.plays.get(k)]
    a_st_lab = np.array([len(uni.plays[k]) >= 2 for k in a_st_keys])
    a_pool_idx = np.array([p_k2i[k] for k in a_pool_keys], dtype=np.int64)
    a_st_idx = np.array([p_k2i[k] for k in a_st_keys], dtype=np.int64)
    u_a_items, u_a_rec = _split_labels_to_user_items(lab_a, p_k2i, uni=uni, cutoff=end)
    u_a_neg = _split_labels_to_neg_items(lab_a, p_k2i)

    ev_a_i, ev_a_t = [], []
    for k in local:
        if k not in p_k2i or art_of[k] in held:
            continue
        for ts in uni.plays.get(k, []):
            if ts < end:
                ev_a_i.append(p_k2i[k])
                ev_a_t.append(float(ts))
    ev_a_i_arr = np.asarray(ev_a_i, dtype=np.int64)
    ev_a_t_arr = np.asarray(ev_a_t, dtype=np.float64)

    sc_art_w1 = EigenRhythmUnifiedV3(
        specs_w1,
        UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.45, artist_coherence_beta=0.35, artist_coherence_tau=0.0, artist_coherence_variance_preserve=True, neg_ridge_alpha=0.50, neg_ridge_target=0.50),
    ).score([u_a_items], p_arts, user_recs=[u_a_rec], user_neg_items=[u_a_neg] if len(u_a_neg[0]) > 0 else None)[0]
    sc_art_kra = _score_kra(ev_a_i_arr, ev_a_t_arr, hl_best, sg_best, fl=fl_best, cut_t=float(end))
    sc_art_bl = 0.5 * zscore_rows(sc_art_w1[None, :])[0] + 0.5 * zscore_rows(sc_art_kra[None, :])[0]

    art_res = {}
    for lbl, sc_a in (("wave1_varloo", sc_art_w1), ("kra_tuned_1track", sc_art_kra), ("wave1_plus_kra_blend", sc_art_bl)):
        ml = personal_metrics(sc_a[a_pool_idx], a_pool_gains)
        art_res[lbl] = {
            "artist_local_ndcg@20": round(float(ml["ndcg@20"]), 5),
            "artist_local_auc": round(float(ml["auc"]), 5),
            "artist_sticky_auc": round(float(personal_roc_auc(sc_a[a_st_idx], a_st_lab)), 5) if len(a_st_idx) > 0 else 0.0,
        }

    log.info("  [EXP9 chrono/new] W1 static=%.4f | KRA(tuned hl=%.0fd sg=%.2f fl=%.2f, eff_n=%.0f)=%.4f | hl14_sg1.5_fl0=%.4f",
             chrono_res["wave1_static_eb_ridge"], hl_best, sg_best, fl_best, eff_n_full_best,
             chrono_res["kra_precut_tuned"]["auc"], chrono_res["kra_session_hl14_sg150_fl00"]["auc"])
    log.info("  [EXP9 veto ART-5F] W1=%.4f | -W_pos=%.4f | UnlabSteer=%.4f | W1+Steer=%.4f | KRA=%.4f | KRA+Unlab=%.4f | KRA+Steer=%.4f",
             veto_res["control_w1_static_no_neg"]["veto_skip_auc"],
             veto_res["control_neg_w_pos_zero_labels"]["veto_skip_auc"],
             veto_res["control_unlabeled_steer_zero_labels"]["veto_skip_auc"],
             veto_res["wave1_spherical_steer_art5f"]["veto_skip_auc"],
             veto_res["kra_tuned_no_neg"]["veto_skip_auc"],
             veto_res["kra_unlabeled_steer_zero_labels"]["veto_skip_auc"],
             veto_res["kra_tuned_spherical_steer_art5f"]["veto_skip_auc"])
    log.info("  [EXP9 artist]     W1 ndcg=%.4f auc=%.4f stk=%.4f | KRA ndcg=%.4f auc=%.4f stk=%.4f | Blend ndcg=%.4f auc=%.4f stk=%.4f",
             art_res["wave1_varloo"]["artist_local_ndcg@20"], art_res["wave1_varloo"]["artist_local_auc"], art_res["wave1_varloo"]["artist_sticky_auc"],
             art_res["kra_tuned_1track"]["artist_local_ndcg@20"], art_res["kra_tuned_1track"]["artist_local_auc"], art_res["kra_tuned_1track"]["artist_sticky_auc"],
             art_res["wave1_plus_kra_blend"]["artist_local_ndcg@20"], art_res["wave1_plus_kra_blend"]["artist_local_auc"], art_res["wave1_plus_kra_blend"]["artist_sticky_auc"])

    out = {
        "readonly_verified": True,
        "artist_grouped_veto_5fold": True,
        "wall_seconds": round(time.time() - t0, 1),
        "pre_cutoff_val_best_cfg": {"half_life_days": hl_best, "shift_forget_gamma": sg_best, "static_floor": fl_best, "eff_n_full": round(eff_n_full_best, 1), "pre_cut_auc": round(best_pre_auc, 5)},
        "pre_cutoff_val_grid": pre_grid,
        "pu_clean_chrono_new_vs_skips_auc": chrono_res,
        "veto_artist_grouped_5fold_oof": veto_res,
        "artist_unseen_protocols": art_res,
    }
    _atomic_write_json(w2_dir / "exp9_a18_kra_personal.json", out)
    return out


def run_exp9b_gemirec_p6(p6: dict[str, Any], *, seed: int = 7) -> dict[str, Any]:
    """Quick `GemiRec` `K=32` catalog interest dictionary test on `bench_p6` eclectic users."""
    gdict = GemiRecDictionary.fit(p6["neutral_emb"], n_clusters=32, n_iters=12, seed=seed)
    val_items = [u["train_items"] for u in p6["val_users"]]
    ev_items = [u["c_train_items"] for u in p6["eval_users"]]
    sc_gv = gdict.score_secondary_modes(p6["neutral_emb"], val_items, min_plays=4, coh_thresh=0.45)
    sc_ge = gdict.score_secondary_modes(p6["neutral_emb"], ev_items, min_plays=4, coh_thresh=0.45)

    s1_p6 = p6["s1"]
    base_v = _eval_val_scores_fast(s1_p6["base_s1_val"], p6["val_users"], p6["val_pools"], p6["arts"], cap=2)
    best_w, best_nd = 0.0, base_v["ndcg@20"]
    for w in (0.04, 0.08, 0.14):
        sc = zscore_rows(s1_p6["base_s1_val"]) + w * zscore_rows(sc_gv)
        mv = _eval_val_scores_fast(sc, p6["val_users"], p6["val_pools"], p6["arts"], cap=2)["ndcg@20"]
        if mv > best_nd:
            best_nd, best_w = mv, w
    w_use = best_w if best_w > 0 else 0.06
    sc_bl = zscore_rows(s1_p6["base_s1_eval"]) + w_use * zscore_rows(sc_ge)
    rb, _ = _eval_p6_scores(s1_p6["base_s1_eval"], p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, n_boot=100)
    rg, _ = _eval_p6_scores(sc_bl, p6["eval_users"], p6["arts"], p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"], max_per_artist=2, n_boot=100)
    out = {
        "val_base": base_v["ndcg@20"],
        "val_best_w": best_w,
        "val_best_ndcg": best_nd,
        "eval_base_cap2": round(float(rb["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "eval_gemirec_cap2": round(float(rg["cold_unseen_artist"]["ndcg@20"]["mean"]), 5),
        "eval_base_heavy": rb["cold_unseen_artist"]["by_bucket_ndcg@20"]["heavy_201p"],
        "eval_gemirec_heavy": rg["cold_unseen_artist"]["by_bucket_ndcg@20"]["heavy_201p"],
    }
    log.info("  [EXP9b GemiRec] val %.4f->%.4f (w=%.2f) | 1k cap2 %.4f->%.4f | heavy %.4f->%.4f",
             out["val_base"], out["val_best_ndcg"], best_w, out["eval_base_cap2"], out["eval_gemirec_cap2"],
             out["eval_base_heavy"], out["eval_gemirec_heavy"])
    _atomic_write_json(p6["w2_dir"] / "exp9b_gemirec_p6.json", out)
    return out


# ---------------------------------------------------------------------------
# Unified Wave-2A Winner Stack Evaluation (All 4 Rulers) + Warm-Paper Chart
# ---------------------------------------------------------------------------


def run_unified_wave2a_stack(
    p6: dict[str, Any],
    ug: dict[str, Any],
    *,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate the strictly val-promoted Unified Wave-2A Winner Stack across ALL 4 rulers.

    Promoted components (all cleared disjoint internal val without regressing strict 5-fold or IPS):
      - Stage-1: Clean Wave-1 debiased views + `W1-BUG-2` depth-variance-preserved LOO (`AnchorQE` KILLED as placebo)
      - Stage-2: Fixed `W1-BUG-1` complete CF-dropout (including `pair_sims[..., 0]` CF cosine) + `acp` anti-collapse + val-weighted blend of:
        * `A11` `STRM-Set-T2` (`5,840` params, looped recursive set refinement)
        * `A10` `Mini-WHALE` (`Wukong + HSTU`, `0.05 ms/u` CPU, strong R6 + `ug1k` Cold)
        * `A10` `Mini-TastePFN` (`bench_p6`, coordinate-free pairwise cross-attention, +11.4% 5-fold)
        * `A11` `STRM-Pointwise-T2` (`ug1k`, zero R6 density shift) + `A50` `DealRank-16x32` (`ug1k`)
      - Slate: `A05` `MAP-DPP + Mode-Coverage` (beat `Condorcet-Nash` cleanly)
      - Personal: `A18` `KRA` (`hl=14d, fl=0.15`) for temporal `chrono/new` drift (`KRA + Spherical Steering` veto retracted as confounded).
    """
    from eigenrhythm.bench.eval_suite import bootstrap_ci
    from eigenrhythm.bench.underground_1k.evaluate import compute_win_rate

    t0 = time.time()
    dev = pick_torch_device(True) if device is None else torch.device(device)
    log.info("=== [UNIFIED WAVE-2A STACK] Full 4-Ruler Evaluation (device=%s) ===", dev)

    # =========================================================================
    # RULER 1 & 3A: `bench_p6` (1,000 Mainstream Users + Clean Strict 5-Fold!)
    # =========================================================================
    s1_p6, s2_p6 = p6["s1"], p6["s2"]
    vp6, arts_p6 = p6["vp6"], p6["arts"]
    artists_str = [str(m.get("artist") or "") for m in p6["cat_meta"]]
    titles_str = [str(m.get("title") or "") for m in p6["cat_meta"]]

    X_tr = np.concatenate([s2_p6["X_tr_oof"], s2_p6["X_tr_main"]], axis=0).astype(np.float32)
    Y_tr = np.concatenate([s2_p6["Y_tr_oof"], s2_p6["Y_tr_main"]], axis=0).astype(np.float32)
    A_tr = np.concatenate([s2_p6["A_tr_oof"], s2_p6["A_tr_main"]], axis=0).astype(np.int64)
    PA_tr = np.concatenate([s2_p6["PA_tr_oof"], s2_p6["PA_tr_main"]], axis=0).astype(np.float32)
    IPS_tr = np.concatenate([s2_p6["IPS_tr_oof"], s2_p6["IPS_tr_main"]], axis=0).astype(np.float32)
    hm_tr = np.concatenate([s2_p6["h_tr_oof_mask"], s2_p6["h_tr_main_mask"]], axis=0)

    embs_p6_m = {"cf": p6["cf_warm_s"], "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}
    embs_p6_o = {"cf": p6["f5_a02"]["oof_cf_ind_g"], "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}
    embs_p6_r6 = {"cf": p6["cf_r6_warm_s"], "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}

    # Clean W1-BUG-2 depth-variance-preserved Stage-1 base (`AnchorQE` KILLED as placebo per #568)
    s1_p6_clean_val = s1_p6["base_s1_val"].astype(np.float32)
    s1_p6_clean_ev = s1_p6["base_s1_eval"].astype(np.float32)

    # Train promoted Stage-2 heads on bench_p6 with fixed W1-BUG-1 complete CF-dropout!
    m_p6_strm, _ = train_stage2_ranker(
        STRMStage2Ranker(43, d_model=32, n_steps=2, use_set_context=True),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30, audio_corr_penalty=0.10, audio_corr_floor=0.05,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    m_p6_whale, _ = train_stage2_ranker(
        MiniWHALERanker(43, d_emb=32, n_fm=16, dropout=0.25),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30, audio_corr_penalty=0.10, audio_corr_floor=0.05,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed + 1, device=dev,
    )
    ps_tr = np.concatenate([
        _build_pair_sims_coord_free(s2_p6["C_tr_oof"], s2_p6["h_tr_oof_idx"], s2_p6["h_tr_oof_w"], s2_p6["h_tr_oof_mask"], embs_p6_o, device=dev),
        _build_pair_sims_coord_free(s2_p6["C_tr_main"], s2_p6["h_tr_main_idx"], s2_p6["h_tr_main_w"], s2_p6["h_tr_main_mask"], embs_p6_m, device=dev),
    ], axis=0)
    ps_val = _build_pair_sims_coord_free(s2_p6["C_val"], s2_p6["h_val_idx"], s2_p6["h_val_w"], s2_p6["h_val_mask"], embs_p6_m, device=dev)
    ps_te = _build_pair_sims_coord_free(s2_p6["C_te"], s2_p6["h_te_idx"], s2_p6["h_te_w"], s2_p6["h_te_mask"], embs_p6_m, device=dev)
    ps_r6 = _build_pair_sims_coord_free(s2_p6["C_r6"], s2_p6["h_r6_idx"], s2_p6["h_r6_w"], s2_p6["h_r6_mask"], embs_p6_r6, device=dev)

    m_p6_pfn, _ = train_stage2_ranker(
        MiniTastePFNRanker(43, pair_dim=5, d_model=24, n_heads=4, hidden_dim=64, dropout=0.20),
        X_tr, Y_tr, A_tr, pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        extra_tr={"pair_sims": ps_tr.astype(np.float32), "u_hist_mask": hm_tr},
        X_val=s2_p6["X_val"], y_val=s2_p6["Y_val"], cand_arts_val=s2_p6["A_val"],
        extra_val={"pair_sims": ps_val.astype(np.float32), "u_hist_mask": s2_p6["h_val_mask"]},
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30, audio_corr_penalty=0.10, audio_corr_floor=0.05,
        epochs=14, batch_size=64, lr=1.5e-3, patience=4, seed=seed + 2, device=dev,
    )
    del ps_tr

    # Predict & tune ensemble weights strictly on disjoint internal val!
    pv_s = zscore_rows(predict_stage2_ranker(m_p6_strm, s2_p6["X_val"], cand_arts=s2_p6["A_val"], device=dev))
    pv_w = zscore_rows(predict_stage2_ranker(m_p6_whale, s2_p6["X_val"], cand_arts=s2_p6["A_val"], device=dev))
    pv_p = zscore_rows(predict_stage2_ranker(m_p6_pfn, s2_p6["X_val"], cand_arts=s2_p6["A_val"], extra={"pair_sims": ps_val.astype(np.float32), "u_hist_mask": s2_p6["h_val_mask"]}, device=dev))
    best_p6_w = (0.45, 0.25, 0.30)
    best_p6_v = -1.0
    c_val_l = [s2_p6["C_val"][i] for i in range(len(s2_p6["C_val"]))]
    for ws, ww, wp in ((0.50, 0.25, 0.25), (0.45, 0.20, 0.35), (0.60, 0.20, 0.20), (0.35, 0.30, 0.35), (0.40, 0.30, 0.30)):
        comb = ws * pv_s + ww * pv_w + wp * pv_p
        sp_v = splice_top_k_scores(s1_p6_clean_val, c_val_l, comb, alpha=0.85)
        nd_v = _eval_val_scores_fast(sp_v, p6["val_users"], p6["val_pools"], arts_p6, cap=2)["ndcg@20"]
        if nd_v > best_p6_v:
            best_p6_v = nd_v
            best_p6_w = (ws, ww, wp)
    ws_p6, ww_p6, wp_p6 = best_p6_w
    log.info("  [Unified p6] Val-tuned blend (STRM=%.2f, WHALE=%.2f, TastePFN=%.2f) -> val_cap2=%.5f", ws_p6, ww_p6, wp_p6, best_p6_v)

    pe_s = zscore_rows(predict_stage2_ranker(m_p6_strm, s2_p6["X_te"], cand_arts=s2_p6["A_te"], device=dev))
    pe_w = zscore_rows(predict_stage2_ranker(m_p6_whale, s2_p6["X_te"], cand_arts=s2_p6["A_te"], device=dev))
    pe_p = zscore_rows(predict_stage2_ranker(m_p6_pfn, s2_p6["X_te"], cand_arts=s2_p6["A_te"], extra={"pair_sims": ps_te.astype(np.float32), "u_hist_mask": s2_p6["h_te_mask"]}, device=dev))
    pe_comb = ws_p6 * pe_s + ww_p6 * pe_w + wp_p6 * pe_p

    pr_s = zscore_rows(predict_stage2_ranker(m_p6_strm, s2_p6["X_r6"], cand_arts=s2_p6["A_r6"], device=dev))
    pr_w = zscore_rows(predict_stage2_ranker(m_p6_whale, s2_p6["X_r6"], cand_arts=s2_p6["A_r6"], device=dev))
    pr_p = zscore_rows(predict_stage2_ranker(m_p6_pfn, s2_p6["X_r6"], cand_arts=s2_p6["A_r6"], extra={"pair_sims": ps_r6.astype(np.float32), "u_hist_mask": s2_p6["h_r6_mask"]}, device=dev))
    pr_comb = ws_p6 * pr_s + ww_p6 * pr_w + wp_p6 * pr_p
    del ps_val, ps_te, ps_r6

    c_te_l = [s2_p6["C_te"][i] for i in range(len(s2_p6["C_te"]))]
    c_r6_l = [s2_p6["C_r6"][i] for i in range(len(s2_p6["C_r6"]))]
    sc_p6_w2 = splice_top_k_scores(s1_p6_clean_ev, c_te_l, pe_comb, alpha=0.85)
    sc_p6_r6_w2 = splice_top_k_scores(s1_p6["base_s1_r6"], c_r6_l, pr_comb, alpha=0.85)

    p6_models: dict[str, dict] = {}
    p6_pu: dict[str, np.ndarray] = {}

    def _rec_p6(lbl: str, sc: np.ndarray, scr: np.ndarray, cap: int | None, cfn: Any = None):
        r, pu = _eval_p6_scores(
            sc, p6["eval_users"], arts_p6, p6["plays_p6"], p6["lt_mask"], p6["neutral_emb"], p6["track_dom_genre"],
            sc_r6=scr, held_r6=p6["held_r6"], r6_seen_art_set=p6["r6_train_arts"],
            max_per_artist=cap, custom_top_fn=cfn, n_boot=400, seed=seed,
        )
        p6_models[lbl] = r
        p6_pu[lbl] = pu
        c = r["cold_unseen_artist"]
        log.info("  [Unified p6 1k] %-26s | cold=%.4f mac=%.4f cf=%.4f | stk=%.4f ips=%.4f lt=%.4f | r6=%.4f auc=%.4f | ua=%.2f ild=%.4f cov=%.1f%%",
                 lbl, c["ndcg@20"]["mean"], c["macro_bucket_ndcg@20"], c["cap_feasible_ndcg@20"]["mean"],
                 r["sticky_p3"]["ndcg@20"]["mean"], c["ips_cold_ndcg@20"]["mean"], c["long_tail_ndcg@20"]["mean"],
                 r["zero_play_r6"]["ndcg@20"]["mean"], c["roc_auc"]["mean"], c["unique_artists@20"]["mean"], c["ild@20"]["mean"], c["catalog_coverage@20_pct"])

    _rec_p6("w2_p6_s1_clean_cap2", s1_p6_clean_ev, s1_p6["base_s1_r6"], cap=2)
    _rec_p6("w2_p6_unified_cap2", sc_p6_w2, sc_p6_r6_w2, cap=2)
    _rec_p6("w2_p6_unified_peak", sc_p6_w2, sc_p6_r6_w2, cap=None)
    _rec_p6("w2_p6_unified_cap1", sc_p6_w2, sc_p6_r6_w2, cap=1)

    def _dpp_p6(ui, sc_u, cand):
        h_idx, h_w = p6["eval_users"][ui]["c_train_items"]
        return mode_coverage_map_dpp_select(
            sc_u, cand, p6["neutral_emb"], arts_p6,
            user_history_emb=p6["neutral_emb"][h_idx], user_history_weights=h_w,
            top_k=20, max_per_artist=2, dpp_gamma=0.06, artist_decay=0.10, mode_cov_weight=0.10,
            artists_str=artists_str, titles_str=titles_str,
        )

    _rec_p6("w2_p6_unified_mapdpp_cap2", sc_p6_w2, sc_p6_r6_w2, cap=2, cfn=_dpp_p6)

    # Paired win rates vs Wave 1 on bench_p6 (n=1,000)!
    p6_win_rates: dict[str, Any] = {}
    w1_p6_pu_p = p6["w1_dir"] / "p6_wave1_per_user_ndcg.npz"
    if w1_p6_pu_p.exists():
        with np.load(w1_p6_pu_p, allow_pickle=False) as d_w1:
            p6_win_rates["w2_cap2_vs_w1_glop_cap2"] = compute_win_rate(p6_pu["w2_p6_unified_cap2"], d_w1["w1_s2_glop_cap2"], n_boot=400, seed=seed)
            p6_win_rates["w2_peak_vs_w1_glop_peak"] = compute_win_rate(p6_pu["w2_p6_unified_peak"], d_w1["w1_s2_glop_peak"], n_boot=400, seed=seed)
            p6_win_rates["w2_cap1_vs_w1_glop_cap1"] = compute_win_rate(p6_pu["w2_p6_unified_cap1"], d_w1["w1_s2_glop_cap1"], n_boot=400, seed=seed)

    # Clean Strict 5-Fold 0-Play-Artist Audit on `bench_p6` (`n=4,967`, W1-BUG-4 + W1-BUG-2 clean!)
    f5_p6 = p6["f5"]
    f5_s1_nd, f5_s1_stk, f5_s1_ips, f5_s1_auc = [], [], [], []
    f5_w2_nd, f5_w2_stk, f5_w2_ips, f5_w2_auc = [], [], [], []
    for fi in range(5):
        sc_s1 = f5_p6[f"sc_s1_f{fi}"].astype(np.float32)
        X_fi = f5_p6[f"X_f{fi}"].astype(np.float32)
        A_fi = f5_p6[f"A_f{fi}"].astype(np.int64)
        C_fi = f5_p6[f"C_f{fi}"].astype(np.int64)
        cf_fi = np.asarray(p6["f5_a02"][f"cf_ind_f{fi}"], dtype=np.float32)
        em_fi = {"cf": cf_fi, "mu": vp6["mu_s"], "c2": vp6["clap2_s"], "mert": vp6["mert_s"]}
        ps_fi = _build_pair_sims_coord_free(C_fi, f5_p6[f"h_idx_f{fi}"], f5_p6[f"h_w_f{fi}"], f5_p6[f"h_mask_f{fi}"], em_fi, device=dev)
        p_s = zscore_rows(predict_stage2_ranker(m_p6_strm, X_fi, cand_arts=A_fi, device=dev))
        p_w = zscore_rows(predict_stage2_ranker(m_p6_whale, X_fi, cand_arts=A_fi, device=dev))
        p_p = zscore_rows(predict_stage2_ranker(m_p6_pfn, X_fi, cand_arts=A_fi, extra={"pair_sims": ps_fi.astype(np.float32), "u_hist_mask": f5_p6[f"h_mask_f{fi}"]}, device=dev))
        p_fi = ws_p6 * p_s + ww_p6 * p_w + wp_p6 * p_p
        sc_w2 = splice_top_k_scores(sc_s1, [C_fi[j] for j in range(len(C_fi))], p_fi, alpha=0.85)
        meta = p6["f5_meta"][fi]
        for j in range(len(C_fi)):
            pool, tg = meta["pools"][j], meta["tgts"][j]
            pm = np.isin(pool, np.fromiter(tg, dtype=np.int64, count=len(tg)))
            for sc_m, lnd, lst, lips, lauc in (
                (sc_s1, f5_s1_nd, f5_s1_stk, f5_s1_ips, f5_s1_auc),
                (sc_w2, f5_w2_nd, f5_w2_stk, f5_w2_ips, f5_w2_auc),
            ):
                top = fast_rank_subset_artist_capped(sc_m[j], pool, arts_p6, top_k=20, max_per_artist=2)
                lnd.append(extended_rank_metrics(top, tg)["ndcg@20"])
                lips.append(ips_debiased_ndcg_at_k(top, tg, p6["plays_p6"], k=20))
                lauc.append(fast_roc_auc(sc_m[j, pool], pm))
                if meta["sticky"][j]:
                    lst.append(extended_rank_metrics(top, meta["sticky"][j])["ndcg@20"])
    p6_f5_res = {
        "n_evals": len(f5_w2_nd),
        "clean_stage1": {"cold_ndcg@20": bootstrap_ci(f5_s1_nd, n_boot=400, seed=seed), "sticky_ndcg@20": bootstrap_ci(f5_s1_stk, n_boot=400, seed=seed), "ips_ndcg@20": bootstrap_ci(f5_s1_ips, n_boot=400, seed=seed), "roc_auc": bootstrap_ci(f5_s1_auc, n_boot=400, seed=seed)},
        "wave2a_unified": {"cold_ndcg@20": bootstrap_ci(f5_w2_nd, n_boot=400, seed=seed), "sticky_ndcg@20": bootstrap_ci(f5_w2_stk, n_boot=400, seed=seed), "ips_ndcg@20": bootstrap_ci(f5_w2_ips, n_boot=400, seed=seed), "roc_auc": bootstrap_ci(f5_w2_auc, n_boot=400, seed=seed)},
    }
    log.info("  [Unified p6 5f CLEAN] S1=%.4f (stk=%.4f, auc=%.4f) | W2A Unified=%.4f (stk=%.4f, ips=%.4f, auc=%.4f)",
             p6_f5_res["clean_stage1"]["cold_ndcg@20"]["mean"], p6_f5_res["clean_stage1"]["sticky_ndcg@20"]["mean"], p6_f5_res["clean_stage1"]["roc_auc"]["mean"],
             p6_f5_res["wave2a_unified"]["cold_ndcg@20"]["mean"], p6_f5_res["wave2a_unified"]["sticky_ndcg@20"]["mean"], p6_f5_res["wave2a_unified"]["ips_ndcg@20"]["mean"], p6_f5_res["wave2a_unified"]["roc_auc"]["mean"])

    # =========================================================================
    # RULER 2 & 3B: `bench_underground_1k` (1,000 Underground Users + Clean 5-Fold!)
    # =========================================================================
    s1_ug, s2_ug = ug["s1"], ug["s2"]
    corpus, arts_ug = ug["corpus"], ug["arts"]
    ips_ug_p = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
    n_h = len(s2_ug["X_u_main"])
    X_ug = np.concatenate([s2_ug["X_u_oof"][:n_h], s2_ug["X_u_main"]], axis=0).astype(np.float32)
    Y_ug = np.concatenate([s2_ug["Y_u_oof"][:n_h], s2_ug["Y_u_main"]], axis=0).astype(np.float32)
    A_ug = np.concatenate([s2_ug["A_u_oof"][:n_h], s2_ug["A_u_main"]], axis=0).astype(np.int64)
    PA_ug = np.concatenate([s2_ug["PA_u_oof"][:n_h], s2_ug["PA_u_main"]], axis=0).astype(np.float32)
    IPS_ug = np.concatenate([s2_ug["IPS_u_oof"][:n_h], s2_ug["IPS_u_main"]], axis=0).astype(np.float32)

    # Train promoted ug1k Stage-2 heads with fixed W1-BUG-1 CF-dropout + anti-collapse acp=0.20!
    m_ug_whale, _ = train_stage2_ranker(
        MiniWHALERanker(43, d_emb=32, n_fm=16, dropout=0.25),
        X_ug, Y_ug, A_ug, pure_aud_tr=PA_ug, ips_weights_tr=IPS_ug,
        X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20, audio_corr_floor=0.10,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed, device=dev,
    )
    m_ug_strm_pt, _ = train_stage2_ranker(
        STRMStage2Ranker(43, d_model=48, n_steps=2, use_set_context=False),
        X_ug, Y_ug, A_ug, pure_aud_tr=PA_ug, ips_weights_tr=IPS_ug,
        X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20, audio_corr_floor=0.10,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed + 1, device=dev,
    )
    m_ug_dr, _ = train_stage2_ranker(
        DealRank16x32Ranker(43, d_model=32, n_heads=4, n_buckets=16, bucket_size=32, dropout=0.20),
        X_ug, Y_ug, A_ug, pure_aud_tr=PA_ug, ips_weights_tr=IPS_ug,
        X_val=s2_ug["X_u_val"], y_val=s2_ug["Y_u_val"], cand_arts_val=s2_ug["A_u_val"],
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20, audio_corr_floor=0.10,
        epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed + 2, device=dev,
    )

    # Tune blend weights strictly on disjoint ug1k internal val!
    uv_w = zscore_rows(predict_stage2_ranker(m_ug_whale, s2_ug["X_u_val"], device=dev))
    uv_s = zscore_rows(predict_stage2_ranker(m_ug_strm_pt, s2_ug["X_u_val"], device=dev))
    uv_d = zscore_rows(predict_stage2_ranker(m_ug_dr, s2_ug["X_u_val"], device=dev))
    c_uval_l = [s2_ug["C_u_val"][i] for i in range(len(s2_ug["C_u_val"]))]
    best_ug_w = (0.40, 0.30, 0.30)
    best_ug_v = -1.0
    for ww, ws, wd in ((0.40, 0.30, 0.30), (0.50, 0.25, 0.25), (0.35, 0.35, 0.30), (0.30, 0.40, 0.30), (0.45, 0.35, 0.20)):
        comb = ww * uv_w + ws * uv_s + wd * uv_d
        spv = splice_top_k_scores(s1_ug["s1_val"], c_uval_l, comb, alpha=0.85)
        ndv = _eval_val_scores_fast(spv, ug["ug_val_ext"], ug["val_pools"], arts_ug, cap=None)["ndcg@20"]
        if ndv > best_ug_v:
            best_ug_v = ndv
            best_ug_w = (ww, ws, wd)
    ww_u, ws_u, wd_u = best_ug_w
    log.info("  [Unified ug1k] Val-tuned blend (WHALE=%.2f, STRM-Pt=%.2f, DealRank=%.2f) -> val_peak=%.5f", ww_u, ws_u, wd_u, best_ug_v)

    def _pred_ug_ens(X_in: np.ndarray) -> np.ndarray:
        return (
            ww_u * zscore_rows(predict_stage2_ranker(m_ug_whale, X_in, device=dev))
            + ws_u * zscore_rows(predict_stage2_ranker(m_ug_strm_pt, X_in, device=dev))
            + wd_u * zscore_rows(predict_stage2_ranker(m_ug_dr, X_in, device=dev))
        )

    st_ug = splice_top_k_scores(s1_ug["s1_t"], [s2_ug["C_ug_t"][i] for i in range(len(s2_ug["C_ug_t"]))], _pred_ug_ens(s2_ug["X_ug_t"]), alpha=0.85)
    sc_ug = splice_top_k_scores(s1_ug["s1_c"], [s2_ug["C_ug_c"][i] for i in range(len(s2_ug["C_ug_c"]))], _pred_ug_ens(s2_ug["X_ug_c"]), alpha=0.85)
    sr_ug = splice_top_k_scores(s1_ug["s1_r"], [s2_ug["C_ug_r"][i] for i in range(len(s2_ug["C_ug_r"]))], _pred_ug_ens(s2_ug["X_ug_r"]), alpha=0.85)

    ug_models, ug_pg, ug_pt, ug_pu = {}, {}, {}, {}
    for lbl, cap in (("w2_ug_unified_peak", None), ("w2_ug_unified_cap2", 2), ("w2_ug_unified_cap1", 1)):
        r, pg, pt, pu = evaluate_ug1k_model(corpus, ug["neutral_emb"], temporal_scores=st_ug, cold_scores=sc_ug, r6_scores=sr_ug, max_per_artist=cap, n_boot=400, seed=seed)
        ug_models[lbl], ug_pg[lbl], ug_pt[lbl], ug_pu[lbl] = r, pg, pt, pu
        cd = r["cold_unseen_artist"]
        log.info("  [Unified ug1k 1k] %-22s | cold=%.4f ultra=%.4f indie=%.4f ips=%.4f r6=%.4f auc=%.4f cov=%.1f%%",
                 lbl, cd["ndcg@20"]["mean"], pt["ultra_underground"]["cold_ndcg@20"]["mean"],
                 pt["indie_underground"]["cold_ndcg@20"]["mean"], cd["ips_cold_ndcg@20"]["mean"],
                 r["zero_play_cold_start"]["ndcg@20"]["mean"], cd["roc_auc"]["mean"], 100.0 * cd["catalog_coverage@20"])

    # Paired 1,000-user win rates vs Tidal v2, Deezer, YTM, EASE^R, p6f+CLAP2, AND Wave 1!
    ug_win_rates: dict[str, Any] = {}
    pu_ref_p = ug["bench_dir"] / "ug1k_per_user_cold.npz"
    if pu_ref_p.exists():
        with np.load(pu_ref_p, allow_pickle=False) as d_ref:
            for opp in ("tidal_v2_api", "deezer_radio_api", "ytm_radio_api", "ease_r_ext_lb", "eigenrhythm_peak_capNone"):
                if opp in d_ref:
                    ug_win_rates[f"w2_peak_vs_{opp}"] = compute_win_rate(ug_pu["w2_ug_unified_peak"], d_ref[opp], n_boot=400, seed=seed)
    w1_ug_pu_p = ug["w1_dir"] / "ug1k_wave1_per_user_cold.npz"
    if w1_ug_pu_p.exists():
        with np.load(w1_ug_pu_p, allow_pickle=False) as d_w1u:
            ug_win_rates["w2_peak_vs_w1_glop_peak"] = compute_win_rate(ug_pu["w2_ug_unified_peak"], d_w1u["w1_ug_s2_glop_peak"], n_boot=400, seed=seed)
            ug_win_rates["w2_peak_vs_w1_s1_varloo"] = compute_win_rate(ug_pu["w2_ug_unified_peak"], d_w1u["w1_ug_s1_varloo_peak"], n_boot=400, seed=seed)

    # Clean Strict 5-Fold 0-Play-Artist Audit on `ug1k` (`n=5,000`, W1-BUG-4 + W1-BUG-2 clean!)
    f5_ug = ug["f5"]
    uf_s1_nd, uf_s1_stk, uf_s1_ips, uf_s1_hit = [], [], [], []
    uf_w2_nd, uf_w2_stk, uf_w2_ips, uf_w2_hit = [], [], [], []
    for fi in range(5):
        sc_s1 = f5_ug[f"sc_s1_f{fi}"].astype(np.float32)
        X_fi = f5_ug[f"X_f{fi}"].astype(np.float32)
        C_fi = f5_ug[f"C_f{fi}"].astype(np.int64)
        sc_w2 = splice_top_k_scores(sc_s1, [C_fi[j] for j in range(len(C_fi))], _pred_ug_ens(X_fi), alpha=0.85)
        meta = ug["f5_meta"][fi]
        for j in range(len(C_fi)):
            pool, tg = meta["pools"][j], meta["tgts"][j]
            for sc_m, lnd, lst, lips, lhit in (
                (sc_s1, uf_s1_nd, uf_s1_stk, uf_s1_ips, uf_s1_hit),
                (sc_w2, uf_w2_nd, uf_w2_stk, uf_w2_ips, uf_w2_hit),
            ):
                top = fast_rank_subset(sc_m[j], pool, top_k=20)
                rm = extended_rank_metrics(top, tg)
                lnd.append(rm["ndcg@20"])
                lhit.append(rm["hit@20"])
                lips.append(ips_debiased_ndcg_at_k(top, tg, ips_ug_p, k=20))
                if meta["sticky"][j]:
                    lst.append(extended_rank_metrics(top, meta["sticky"][j])["ndcg@20"])
    ug_f5_res = {
        "n_evals": len(uf_w2_nd),
        "clean_stage1": {"cold_ndcg@20": bootstrap_ci(uf_s1_nd, n_boot=400, seed=seed), "sticky_ndcg@20": bootstrap_ci(uf_s1_stk, n_boot=400, seed=seed), "ips_ndcg@20": bootstrap_ci(uf_s1_ips, n_boot=400, seed=seed), "hit@20": bootstrap_ci(uf_s1_hit, n_boot=400, seed=seed)},
        "wave2a_unified": {"cold_ndcg@20": bootstrap_ci(uf_w2_nd, n_boot=400, seed=seed), "sticky_ndcg@20": bootstrap_ci(uf_w2_stk, n_boot=400, seed=seed), "ips_ndcg@20": bootstrap_ci(uf_w2_ips, n_boot=400, seed=seed), "hit@20": bootstrap_ci(uf_w2_hit, n_boot=400, seed=seed)},
    }
    log.info("  [Unified ug1k 5f CLEAN] S1=%.4f (stk=%.4f, hit=%.3f) | W2A Unified=%.4f (stk=%.4f, ips=%.4f, hit=%.3f)",
             ug_f5_res["clean_stage1"]["cold_ndcg@20"]["mean"], ug_f5_res["clean_stage1"]["sticky_ndcg@20"]["mean"], ug_f5_res["clean_stage1"]["hit@20"]["mean"],
             ug_f5_res["wave2a_unified"]["cold_ndcg@20"]["mean"], ug_f5_res["wave2a_unified"]["sticky_ndcg@20"]["mean"], ug_f5_res["wave2a_unified"]["ips_ndcg@20"]["mean"], ug_f5_res["wave2a_unified"]["hit@20"]["mean"])

    # Full end-to-end CPU latency of ALL models in unified Stage-2 stacks (including `_build_pair_sims_coord_free`!)
    B_lat = min(32, len(s2_p6["X_val"]))
    lat_p6_strm = _cpu_latency_ms_per_user(m_p6_strm, s2_p6["X_val"], cand_arts=s2_p6["A_val"])
    lat_p6_whale = _cpu_latency_ms_per_user(m_p6_whale, s2_p6["X_val"])
    # Warmup + time `_build_pair_sims_coord_free` strictly on CPU
    for _ in range(2):
        ps_lat_cpu = _build_pair_sims_coord_free(
            s2_p6["C_val"][:B_lat], s2_p6["h_val_idx"][:B_lat], s2_p6["h_val_w"][:B_lat], s2_p6["h_val_mask"][:B_lat],
            embs_p6_m, device="cpu",
        )
    t_ps0 = time.perf_counter()
    for _ in range(5):
        ps_lat_cpu = _build_pair_sims_coord_free(
            s2_p6["C_val"][:B_lat], s2_p6["h_val_idx"][:B_lat], s2_p6["h_val_w"][:B_lat], s2_p6["h_val_mask"][:B_lat],
            embs_p6_m, device="cpu",
        )
    lat_p6_pair_sims = round(1000.0 * (time.perf_counter() - t_ps0) / float(5 * B_lat), 4)
    lat_p6_pfn = _cpu_latency_ms_per_user(
        m_p6_pfn, s2_p6["X_val"][:B_lat], cand_arts=s2_p6["A_val"][:B_lat],
        extra={"pair_sims": ps_lat_cpu.astype(np.float32), "u_hist_mask": s2_p6["h_val_mask"][:B_lat]},
    )
    lat_p6_total_ms = round(lat_p6_strm + lat_p6_whale + lat_p6_pair_sims + lat_p6_pfn, 3)
    log.info(
        "  [Unified p6 CPU latency] STRM=%.3f + WHALE=%.3f + pair_sims=%.3f + TastePFN=%.3f => total=%.3f ms/u",
        lat_p6_strm, lat_p6_whale, lat_p6_pair_sims, lat_p6_pfn, lat_p6_total_ms,
    )

    lat_ug_whale = _cpu_latency_ms_per_user(m_ug_whale, s2_ug["X_u_val"])
    lat_ug_strm = _cpu_latency_ms_per_user(m_ug_strm_pt, s2_ug["X_u_val"])
    lat_ug_dr = _cpu_latency_ms_per_user(m_ug_dr, s2_ug["X_u_val"])
    lat_ug_ms = round(lat_ug_whale + lat_ug_strm + lat_ug_dr, 3)
    log.info(
        "  [Unified ug1k CPU latency] WHALE=%.3f + STRM-Pt=%.3f + DealRank=%.3f => total=%.3f ms/u",
        lat_ug_whale, lat_ug_strm, lat_ug_dr, lat_ug_ms,
    )

    out = {
        "wall_seconds": round(time.time() - t0, 1),
        "p6_unified": {
            "val_weights": {"strm_set_t2": ws_p6, "mini_whale": ww_p6, "mini_tastepfn": wp_p6},
            "val_cap2_ndcg20": round(best_p6_v, 5),
            "unseen_d16_d0_ratio": round(float(s1_p6.get("unseen_d16_d0_ratio", 0.0)), 4),
            "full_d16_d0_ratio": round(float(s1_p6.get("full_d16_d0_ratio", 0.0)), 4),
            "acp": 0.10,
            "stage2_total_cpu_ms_per_user": lat_p6_total_ms,
            "stage2_cpu_ms_breakdown": {
                "strm_set_t2": round(lat_p6_strm, 4),
                "mini_whale": round(lat_p6_whale, 4),
                "pair_sims_cpu": round(lat_p6_pair_sims, 4),
                "mini_tastepfn": round(lat_p6_pfn, 4),
            },
            "models_1k": p6_models,
            "win_rates_1k": p6_win_rates,
            "strict_5fold_clean": p6_f5_res,
        },
        "ug1k_unified": {
            "val_weights": {"mini_whale": ww_u, "strm_pointwise_t2": ws_u, "dealrank_16x32": wd_u},
            "val_peak_ndcg20": round(best_ug_v, 5),
            "acp": 0.20,
            "stage2_total_cpu_ms_per_user": lat_ug_ms,
            "stage2_cpu_ms_breakdown": {
                "mini_whale": round(lat_ug_whale, 4),
                "strm_pointwise_t2": round(lat_ug_strm, 4),
                "dealrank_16x32": round(lat_ug_dr, 4),
            },
            "models_1k": ug_models,
            "per_genre_1k": ug_pg,
            "per_tier_1k": ug_pt,
            "win_rates_1k": ug_win_rates,
            "strict_5fold_clean": ug_f5_res,
        },
        "personal_a18_kra": _load_json(p6["w2_dir"] / "exp9_a18_kra_personal.json"),
    }
    np.savez_compressed(p6["w2_dir"] / "p6_wave2a_per_user_ndcg.npz", **p6_pu)
    np.savez_compressed(p6["w2_dir"] / "ug1k_wave2a_per_user_cold.npz", **ug_pu)
    _atomic_write_json(p6["w2_dir"] / "results_unified_wave2a.json", out)
    return out


def generate_wave2_editorial_chart(
    unified_res: dict[str, Any],
    *,
    out_png: Path = Path("docs/charts/phase8_wave2_local_comparison.png"),
) -> Path:
    """Render warm-paper editorial 2x3 chart (`#faf9f5` bg, `#23252a` cap, `#d94e2a` vermilion Peak)."""
    import subprocess
    from eigenrhythm.bench.phase8_wave1 import FONT, PAL, _draw_panel

    def _g(d: dict, *ks: str) -> float:
        cur: Any = d
        for k in ks:
            if not isinstance(cur, dict) or k not in cur:
                return 0.0
            cur = cur[k]
        return float(cur["mean"] if isinstance(cur, dict) and "mean" in cur else cur)

    p6_m = unified_res["p6_unified"]["models_1k"]
    ug_m = unified_res["ug1k_unified"]["models_1k"]
    ug_pt = unified_res["ug1k_unified"]["per_tier_1k"]
    p6_f5 = unified_res["p6_unified"]["strict_5fold_clean"]
    ug_f5 = unified_res["ug1k_unified"]["strict_5fold_clean"]
    pers = unified_res.get("personal_a18_kra", {})

    p6_c2 = _g(p6_m["w2_p6_unified_cap2"], "cold_unseen_artist", "ndcg@20")
    p6_pk = _g(p6_m["w2_p6_unified_peak"], "cold_unseen_artist", "ndcg@20")

    ug_c1 = _g(ug_m["w2_ug_unified_cap1"], "cold_unseen_artist", "ndcg@20")
    ug_pk = _g(ug_m["w2_ug_unified_peak"], "cold_unseen_artist", "ndcg@20")
    ug_ult_c1 = _g(ug_pt["w2_ug_unified_cap1"], "ultra_underground", "cold_ndcg@20")
    ug_ult_pk = _g(ug_pt["w2_ug_unified_peak"], "ultra_underground", "cold_ndcg@20")

    W, H = 1680, 960
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{PAL["bg"]}"/>',
        f'<text x="64" y="68" fill="{PAL["ink"]}" font-family="{FONT}" font-size="32" font-weight="800">EigenRhythm Phase 8 Wave 2A</text>',
        f'<text x="64" y="98" fill="{PAL["sub"]}" font-family="{FONT}" font-size="15.5">Local fast falsification winners (STRM-T2 + Mini-WHALE + Mini-TastePFN + DealRank + KRA) · #560/#568 gate verified</text>',
    ]
    col_xs = [64.0, 594.0, 1124.0]
    pw = 492.0
    row1_y = 158.0
    row2_y = 560.0

    # Panel 1: Mainstream 1k (bench_p6)
    _draw_panel(svg, x=col_xs[0], y=row1_y, w=pw, title="Mainstream 1k Cold (NDCG@20)", rows=[
        ("Deezer", 0.0550, PAL["baseline"], "base"),
        ("YouTube Music", 0.1128, PAL["baseline"], "base"),
        ("Tidal v2", 0.1291, PAL["baseline"], "base"),
        ("Wave 1 (cap=2)", 0.1439, PAL["prev"], "prev"),
        ("EASE^R (CF)", 0.1552, PAL["cf"], "cf"),
        ("Wave 2A (cap=2)", p6_c2, PAL["cap"], "cap"),
        ("Wave 2A (Peak)", p6_pk, PAL["peak"], "peak"),
    ])

    # Panel 2: Underground 1k (bench_underground_1k)
    _draw_panel(svg, x=col_xs[1], y=row1_y, w=pw, title="Underground 1k Cold (NDCG@20)", rows=[
        ("YouTube Music", 0.1736, PAL["baseline"], "base"),
        ("EASE^R (CF)", 0.1751, PAL["cf"], "cf"),
        ("Deezer", 0.2183, PAL["baseline"], "base"),
        ("Wave 1 (Peak)", 0.2203, PAL["prev"], "prev"),
        ("Tidal v2", 0.2696, PAL["baseline"], "base"),
        ("Wave 2A (cap=1)", ug_c1, PAL["cap"], "cap"),
        ("Wave 2A (Peak)", ug_pk, PAL["peak"], "peak"),
    ])

    # Panel 3: Ultra-Underground 5-40 (ug1k)
    _draw_panel(svg, x=col_xs[2], y=row1_y, w=pw, title="Ultra-Underground 5-40 (NDCG@20)", rows=[
        ("EASE^R (CF)", 0.0462, PAL["cf"], "cf"),
        ("YouTube Music", 0.0537, PAL["baseline"], "base"),
        ("Deezer", 0.0647, PAL["baseline"], "base"),
        ("Tidal v2", 0.0707, PAL["baseline"], "base"),
        ("Wave 1 GloP", 0.0955, PAL["prev"], "prev"),
        ("Wave 2A (cap=1)", ug_ult_c1, PAL["cap"], "cap"),
        ("Wave 2A (Peak)", ug_ult_pk, PAL["peak"], "peak"),
    ])

    # Panel 4: Clean Strict 5-Fold 0-Play-Artist (bench_p6)
    _draw_panel(svg, x=col_xs[0], y=row2_y, w=pw, title="Clean Strict 5-Fold 0-Play (p6)", rows=[
        ("p6g SetRank Sticky", 0.0365, PAL["baseline"], "base"),
        ("W1 GloP Cold (clean)", 0.0482, PAL["prev"], "prev"),
        ("Clean Stage-1 Cold", _g(p6_f5["clean_stage1"], "cold_ndcg@20"), PAL["cf"], "cf"),
        ("W2A Unified Cold", _g(p6_f5["wave2a_unified"], "cold_ndcg@20"), PAL["cap"], "cap"),
        ("W2A Unified Sticky", _g(p6_f5["wave2a_unified"], "sticky_ndcg@20"), PAL["peak"], "peak"),
    ])

    # Panel 5: Clean Strict 5-Fold 0-Play-Artist (ug1k)
    _draw_panel(svg, x=col_xs[1], y=row2_y, w=pw, title="Clean Strict 5-Fold 0-Play (ug1k)", rows=[
        ("p6f+CLAP2 Sticky", 0.0539, PAL["baseline"], "base"),
        ("p6f+CLAP2 Cold", 0.0846, PAL["prev"], "prev"),
        ("W2A Unified Sticky", _g(ug_f5["wave2a_unified"], "sticky_ndcg@20"), PAL["cap"], "cap"),
        ("Clean Stage-1 Cold", _g(ug_f5["clean_stage1"], "cold_ndcg@20"), PAL["cf"], "cf"),
        ("W2A Unified Cold", _g(ug_f5["wave2a_unified"], "cold_ndcg@20"), PAL["peak"], "peak"),
    ])

    # Panel 6: Personal A18 KRA Temporal Drift (ROC-AUC; supervised veto retracted as confounded per #568)
    ch_w1 = float(pers.get("pu_clean_chrono_new_vs_skips_auc", {}).get("wave1_static_eb_ridge", 0.4361))
    ch_kra30 = float(pers.get("pu_clean_chrono_new_vs_skips_auc", {}).get("kra_decay_only_hl30_fl15", {}).get("auc", 0.5040))
    ch_kra = float(pers.get("pu_clean_chrono_new_vs_skips_auc", {}).get("kra_precut_tuned", {}).get("auc", 0.5101))
    ch_kra0 = float(pers.get("pu_clean_chrono_new_vs_skips_auc", {}).get("kra_session_hl14_sg150_fl00", {}).get("auc", 0.5437))
    vt_w1 = float(pers.get("veto_artist_grouped_5fold_oof", {}).get("control_w1_static_no_neg", {}).get("veto_skip_auc", 0.4336))
    vt_kra = float(pers.get("veto_artist_grouped_5fold_oof", {}).get("kra_tuned_no_neg", {}).get("veto_skip_auc", 0.5402))
    _draw_panel(svg, x=col_xs[2], y=row2_y, w=pw, title="Personal library.db A18 KRA Drift (AUC)", rows=[
        ("W1 static veto (no neg)", vt_w1, PAL["baseline"], "base"),
        ("W1 static chrono/new", ch_w1, PAL["baseline"], "base"),
        ("KRA chrono (hl=30d)", ch_kra30, PAL["prev"], "prev"),
        ("KRA chrono (hl=14d, fl=.15)", ch_kra, PAL["cap"], "cap"),
        ("KRA veto (no neg)", vt_kra, PAL["cap"], "cap"),
        ("KRA chrono (hl=14d, fl=0)", ch_kra0, PAL["peak"], "peak"),
    ], x_min=0.35)

    svg.append("</svg>")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = out_png.with_suffix(".tmp.svg")
    tmp_svg.write_text("\n".join(svg), encoding="utf-8")
    try:
        subprocess.run(["rsvg-convert", "-w", "2400", "-o", str(out_png), str(tmp_svg)], check=True)
    finally:
        tmp_svg.unlink(missing_ok=True)
    return out_png


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 8 Wave 2A Local Fast Falsification Bake-Offs")
    ap.add_argument(
        "--part",
        choices=("all", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7", "exp8", "exp9", "unified", "chart", "bakeoff_gpu", "bakeoff_cpu"),
        default="all",
    )
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    dev = pick_torch_device(True)
    log.info("Phase 8 Wave 2A starting (part=%s, device=%s)", args.part, dev)

    need_p6 = args.part in ("all", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7", "exp8", "unified", "bakeoff_gpu", "bakeoff_cpu")
    need_ug = args.part in ("all", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp8", "unified", "bakeoff_gpu")
    p6 = _load_p6_ctx() if need_p6 else {}
    ug = _load_ug1k_ctx(seed=args.seed) if need_ug else {}

    if args.part in ("all", "exp1", "bakeoff_gpu"):
        run_exp1_oof_anticollapse(p6, ug, seed=args.seed, device=dev)
    if args.part in ("all", "exp2", "bakeoff_gpu"):
        run_exp2_soft_poe_gating(p6, ug, seed=args.seed, device=dev)
    if args.part in ("all", "exp3", "bakeoff_cpu"):
        run_exp3_polynsd_sheaf(p6, ug, seed=args.seed)
    if args.part in ("all", "exp4", "bakeoff_gpu"):
        run_exp4_engram_vs_ultramem(p6, ug, seed=args.seed, device=dev)
    if args.part in ("all", "exp5", "bakeoff_gpu"):
        run_exp5_strm_looped(p6, ug, seed=args.seed, device=dev)
    if args.part in ("all", "exp6", "bakeoff_gpu"):
        run_exp6_lora_pfn_whale(p6, ug, seed=args.seed, device=dev)
    if args.part in ("all", "exp7", "bakeoff_gpu"):
        run_exp7_meanflow_diffcold(p6, seed=args.seed, device=dev)
    if args.part in ("all", "exp8", "bakeoff_gpu"):
        run_exp8_dealrank_anchorqe_moirai_nash(p6, ug, seed=args.seed, device=dev)
    if args.part in ("all", "exp9", "bakeoff_cpu"):
        run_exp9_kra_personal(seed=args.seed)
        if p6:
            run_exp9b_gemirec_p6(p6, seed=args.seed)
    unified_res = None
    if args.part in ("all", "unified"):
        unified_res = run_unified_wave2a_stack(p6, ug, seed=args.seed, device=dev)
    if args.part in ("all", "unified", "chart"):
        if unified_res is None:
            unified_res = _load_json(resolve_data_dir() / "phase8_wave2" / "results_unified_wave2a.json")
        if unified_res:
            generate_wave2_editorial_chart(unified_res)


if __name__ == "__main__":
    main()
