#!/usr/bin/env python3
"""Bet 1.2 Follow-up: Vocal-Activity Gating + Full PA / Stage-1 / Stage-2 W2A Eval on `ug1k` and `bench_p6`.

Hard invariants:
- Strictly 100% audio-inductive (transductive_z_tgt_used=False, zero test-time metadata).
- Vocal-activity gate derived strictly from #622b's audio-inductive `stem_active[:, :, 3]` (zero metadata).
- Never touch sealed final_test (final_test_touched=False).
- Never modify shared data/eval_emb_cache/ or corpus.sqlite (opened ?mode=ro).
- Full 4 mandatory `run_hard_gates(...)` + strict Gaussian noise-mutant checks.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import resource
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

log = logging.getLogger("bet12_s2")

DEFAULT_622B_UG1K_NPZ = Path(
    "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
    "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz"
)
DEFAULT_622B_P6_NPZ = Path(
    "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
    "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz"
)
DEFAULT_622B_CF_CACHE_DIR = Path(
    "outputs/step2_gradcache_cotrain_v2/inductive_eval_c2l_cfenc_fixed/cf_cache"
)
DEFAULT_OUT_DIR = Path("outputs/bet12_vocal_prod_pilot")


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(n, eps)).astype(np.float32)


def _has_non_ascii(s: str | None) -> bool:
    if not s:
        return False
    return any(ord(ch) > 127 for ch in s)


def _orthogonalize_residual(
    X_new: np.ndarray,
    X_base: np.ndarray,
    ridge_lam: float = 100.0,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Project out linear component predictable from X_base (unsupervised catalog audio only).

    When `allow_mask` `(N,)` bool is provided (Audit #5 P0-3), means and ridge projection
    weights are fit strictly on `allow_mask == True` rows so held-out tracks cannot leak.
    """
    X = np.asarray(X_new, dtype=np.float64)
    B = np.asarray(X_base, dtype=np.float64)
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        X_fit = X[am]
        B_fit = B[am]
    else:
        X_fit = X
        B_fit = B
    X_mean = X_fit.mean(axis=0, keepdims=True)
    B_mean = B_fit.mean(axis=0, keepdims=True)
    X_fit_c = X_fit - X_mean
    B_fit_c = B_fit - B_mean
    G = B_fit_c.T @ B_fit_c + ridge_lam * np.eye(B_fit_c.shape[1], dtype=np.float64)
    W = np.linalg.solve(G, B_fit_c.T @ X_fit_c)
    R_fit = X_fit_c - B_fit_c @ W
    r2 = 1.0 - float(np.sum(R_fit * R_fit)) / (float(np.sum(X_fit_c * X_fit_c)) + 1e-12)
    R_all = (X - X_mean) - (B - B_mean) @ W
    return _l2_norm(R_all.astype(np.float32), axis=-1), float(r2)


def apply_vocal_score_gate(
    scores: np.ndarray,
    g_clip: np.ndarray,
    *,
    user_g: np.ndarray | None = None,
    vocal_thresh: float = 0.05,
) -> np.ndarray:
    """Apply vocal-activity gating strictly to positive vocal score contributions (Audit #5 P0-2).

    Z-scores each user's row over vocal tracks (`g_clip >= vocal_thresh`) and clips to `>= 0.0`
    before multiplying by `g_clip` (and optional `user_g`). Instrumentals (`g_clip == 0`) receive
    `0.0` additive boost instead of being promoted above below-median vocal tracks.
    """
    mat = np.asarray(scores, dtype=np.float32)
    g = np.clip(np.asarray(g_clip, dtype=np.float32), 0.0, 1.0)
    voc_mask = g >= float(vocal_thresh)
    if np.any(voc_mask):
        mu = mat[:, voc_mask].mean(axis=1, keepdims=True)
        sd = np.maximum(mat[:, voc_mask].std(axis=1, keepdims=True), 1e-6)
        z_m = (mat - mu) / sd
    else:
        mu = mat.mean(axis=1, keepdims=True)
        sd = np.maximum(mat.std(axis=1, keepdims=True), 1e-6)
        z_m = (mat - mu) / sd
    pos_z = np.maximum(z_m, 0.0)
    mult = (np.asarray(user_g, dtype=np.float32) * g[None, :]) if user_g is not None else g[None, :]
    return (pos_z * mult).astype(np.float32)


def blend_base_with_vocal_view(
    base_scores: np.ndarray,
    solo_vocal_scores: np.ndarray,
    weight: float,
    *,
    gate: np.ndarray | None = None,
) -> np.ndarray:
    """Blend base scores with a solo unit-norm vocal score matrix, applying optional score-level gating.

    When `gate` is provided, applies `apply_vocal_score_gate` strictly at score level so
    `vocal_orth_gated_*` differs from ungated `vocal_orth` on low-vocal tracks while keeping
    unit-norm embeddings in CSLS/Ridge/kNN (zero instrumental rank inversion).
    """
    b = np.asarray(base_scores, dtype=np.float32)
    w = float(weight)
    if gate is not None:
        v_eff = apply_vocal_score_gate(solo_vocal_scores, gate)
    else:
        sv = np.asarray(solo_vocal_scores, dtype=np.float32)
        mu = sv.mean(axis=1, keepdims=True)
        sd = np.maximum(sv.std(axis=1, keepdims=True), 1e-6)
        v_eff = ((sv - mu) / sd).astype(np.float32)
    return ((1.0 - w) * b + w * v_eff).astype(np.float32)


def _compute_cohort_metrics(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    track_mask: np.ndarray,
    k: int = 20,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    aucs: list[float] = []
    ndcgs: list[float] = []
    hits = 0
    total_tgts = 0
    n_users = 0
    for u_i, (pool, tgts) in enumerate(zip(pools, targets)):
        cohort_tgts = [t for t in tgts if track_mask[t]]
        if not cohort_tgts:
            continue
        n_users += 1
        total_tgts += len(cohort_tgts)
        sc = scores[u_i, pool]
        is_pos = np.isin(pool, cohort_tgts)
        is_other = np.isin(pool, list(tgts)) & (~is_pos)
        keep = ~is_other
        y_true = is_pos[keep].astype(np.int32)
        if y_true.sum() > 0 and y_true.sum() < len(y_true):
            aucs.append(float(roc_auc_score(y_true, sc[keep])))
        top_idx = np.argpartition(-sc, min(k, len(sc) - 1))[:k]
        top_idx = top_idx[np.argsort(-sc[top_idx])]
        top_tracks = pool[top_idx]
        dcg = 0.0
        for rank, trk in enumerate(top_tracks, start=1):
            if trk in cohort_tgts:
                dcg += 1.0 / math.log2(rank + 1.0)
                hits += 1
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(k, len(cohort_tgts)) + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return {
        "n_users": n_users,
        "n_targets": total_tgts,
        "auc": float(np.mean(aucs)) if aucs else float("nan"),
        "ndcg@20": float(np.mean(ndcgs)) if ndcgs else float("nan"),
        "recall@20": float(hits / max(total_tgts, 1)),
    }


def _compute_non_ascii_linear_probe_auc(
    X: np.ndarray,
    non_ascii_y: np.ndarray,
    arts: np.ndarray,
    seed: int = 7,
) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(non_ascii_y), dtype=np.float64)
    for tr, va in gkf.split(X, non_ascii_y, groups=arts):
        clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
        clf.fit(X[tr], non_ascii_y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(non_ascii_y, oof))


def _compute_low_vocal_fp_rate(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    low_vocal_mask: np.ndarray,
    k: int = 20,
) -> dict[str, float]:
    fp_total = 0
    fp_low_voc = 0
    for u_i, (pool, tgts) in enumerate(zip(pools, targets)):
        sc = scores[u_i, pool]
        top_idx = np.argpartition(-sc, min(k, len(sc) - 1))[:k]
        for trk in pool[top_idx]:
            if int(trk) not in tgts:
                fp_total += 1
                if low_vocal_mask[int(trk)]:
                    fp_low_voc += 1
    base_rate = float(np.mean(low_vocal_mask))
    fp_rate = float(fp_low_voc / max(fp_total, 1))
    return {
        "low_vocal_fp_rate": fp_rate,
        "catalog_low_vocal_rate": base_rate,
        "enrichment_ratio": float(fp_rate / max(base_rate, 1e-8)),
    }


def _user_mean_voc_act(user_items: list[tuple[np.ndarray, np.ndarray]], voc_act: np.ndarray) -> np.ndarray:
    out = np.zeros(len(user_items), dtype=np.float32)
    for i, (idxs, wts) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        w = np.asarray(wts, dtype=np.float32)
        ws = float(np.sum(w))
        if ws > 1e-8:
            out[i] = float(np.dot(w, voc_act[idxs]) / ws)
        else:
            out[i] = float(np.mean(voc_act[idxs]))
    return out


def rms_normalize_waveform(wav: np.ndarray, *, target_rms: float = 0.1, eps: float = 1e-8) -> np.ndarray:
    """RMS-normalize a 16 kHz audio waveform before ASR extraction (P0-9 loudness invariance)."""
    x = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if not np.isfinite(rms) or rms <= eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x * (float(target_rms) / rms)).astype(np.float32, copy=False)


def _append_vocal_stage2_features(
    X: np.ndarray,
    cands: np.ndarray,
    s_voc_full: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    voc_act: np.ndarray,
) -> np.ndarray:
    """Append 3 strictly audio-inductive vocal features to (U, K, F) Stage-2 matrix:
    [s_voc_cand_z, voc_act_cand, user_voc_act * voc_act_cand].
    """
    u_n, k_n = cands.shape
    rows = np.arange(u_n)[:, None]
    sv_c = s_voc_full[rows, cands].astype(np.float32)
    mu = sv_c.mean(axis=1, keepdims=True)
    sd = np.maximum(sv_c.std(axis=1, keepdims=True), 1e-6)
    sv_z = (sv_c - mu) / sd
    va_c = voc_act[cands].astype(np.float32)
    u_va = _user_mean_voc_act(user_items, voc_act)[:, None]
    va_match = (u_va * va_c).astype(np.float32)
    extra = np.stack([sv_z, va_c, va_match], axis=-1)
    return np.concatenate([X, extra], axis=-1).astype(np.float32)


def _build_vocal_views(
    whisper_npz: Path,
    X_base_concat: np.ndarray,
    mix_db: np.ndarray,
    voc_act: np.ndarray,
    *,
    device: str = "cpu",
    seed: int = 7,
    allow_mask: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], float]:
    from eigenrhythm.bench.v2_inductive_eval import _whiten_with_health_guard
    from eigenrhythm.model.heads_v2 import compute_csls_hubness

    with np.load(whisper_npz, allow_pickle=False) as dw:
        hs = np.asarray(dw["hidden_mean_std"], dtype=np.float32)  # (N, 3, 2, 1280)
    n_tracks = hs.shape[0]
    assert n_tracks == len(mix_db) == len(voc_act)
    assert np.all(np.isfinite(hs)), "Non-finite values in whisper hidden_mean_std!"

    sub_vecs = [_l2_norm(hs[:, li, si, :], axis=-1) for li in range(hs.shape[1]) for si in range(hs.shape[2])]
    voc_concat = _l2_norm(np.concatenate(sub_vecs, axis=1), axis=-1)
    voc_w, _, h_voc = _whiten_with_health_guard(
        voc_concat,
        raw_loudness=mix_db,
        k=512,
        eps_ratio=0.01,
        power=0.50,
        allow_drop_pc1_fallback=True,
        seed=seed,
        allow_mask=allow_mask,
    )
    voc_orth_raw, r2_v = _orthogonalize_residual(
        voc_w, X_base_concat, ridge_lam=100.0, allow_mask=allow_mask
    )
    voc_orth, _, h_voc_o = _whiten_with_health_guard(
        voc_orth_raw,
        raw_loudness=mix_db,
        k=512,
        eps_ratio=0.01,
        power=0.50,
        allow_drop_pc1_fallback=True,
        seed=seed,
        allow_mask=allow_mask,
    )
    assert h_voc_o["ok"], f"Fail-closed P0-9: vocal_orth failed embedding health guard: {h_voc_o}"

    # Audit #5 P0-2: Keep voc_orth strictly unit-norm for compute_csls_hubness and Ridge/kNN so
    # instrumentals never receive r_hub=0.0 and invert CSLS ranking against vocal tracks.
    g_clip = np.clip(voc_act, 0.0, 1.0).astype(np.float32)
    rhub_raw = compute_csls_hubness(voc_w, 20, device=device, ref_mask=allow_mask)
    rhub_orth = compute_csls_hubness(voc_orth, 20, device=device, ref_mask=allow_mask)
    v_views: dict[str, dict[str, Any]] = {
        "vocal_raw": {"emb": voc_w, "rhub": rhub_raw},
        "vocal_orth": {"emb": voc_orth, "rhub": rhub_orth},
    }
    for tag, g in [
        ("vocal_orth_gated_sqrt", np.sqrt(g_clip)),
        ("vocal_orth_gated_p1", g_clip),
        ("vocal_orth_gated_sq", g_clip * g_clip),
    ]:
        v_views[tag] = {"emb": voc_orth, "rhub": rhub_orth, "gate": g}

    rng = np.random.default_rng(seed + 999)
    noise_v = _l2_norm(rng.standard_normal(voc_w.shape).astype(np.float32), axis=-1)
    rhub_noise = compute_csls_hubness(noise_v, 20, device=device, ref_mask=allow_mask)
    v_views["noise_vocal"] = {"emb": noise_v, "rhub": rhub_noise}
    v_views["noise_vocal_gated_p1"] = {
        "emb": noise_v,
        "rhub": rhub_noise,
        "gate": g_clip,
    }

    health = {"vocal_raw": h_voc, "vocal_orth": h_voc_o}
    return v_views, health, float(r2_v)


def _add_native_vocal_spec(
    base_specs: list[Any],
    v_name: str,
    v_emb: np.ndarray,
    v_rhub: np.ndarray,
    w_voc: float,
    *,
    eb_prec: np.ndarray | None = None,
    bg_gram: np.ndarray | None = None,
    audio_only_rescale: bool = False,
) -> list[Any]:
    from eigenrhythm.bench.v2_inductive_eval import UnifiedViewSpec

    out_specs = []
    if audio_only_rescale:
        # Preserve cf_s / cf_m weights; rescale non-CF specs by (1 - w_voc)
        for sp in base_specs:
            is_cf = sp.name in ("cf_s", "cf_m")
            scale = 1.0 if is_cf else (1.0 - w_voc)
            out_specs.append(
                UnifiedViewSpec(
                    sp.name, sp.emb, sp.r_hub,
                    w_ridge=float(sp.w_ridge) * scale,
                    w_csls=float(sp.w_csls) * scale,
                    ridge_lam=sp.ridge_lam,
                    ridge_bg=sp.ridge_bg,
                    eb_prec=sp.eb_prec,
                    bg_gram=sp.bg_gram,
                )
            )
        audio_r_sum = sum(float(sp.w_ridge) for sp in base_specs if sp.name not in ("cf_s", "cf_m"))
        audio_c_sum = sum(float(sp.w_csls) for sp in base_specs if sp.name not in ("cf_s", "cf_m"))
        out_specs.append(
            UnifiedViewSpec(
                v_name, v_emb, v_rhub,
                w_ridge=w_voc * audio_r_sum,
                w_csls=w_voc * audio_c_sum,
                ridge_lam=10.0,
                ridge_bg=3.0,
                eb_prec=eb_prec,
                bg_gram=bg_gram,
            )
        )
    else:
        scale = 1.0 - w_voc
        for sp in base_specs:
            out_specs.append(
                UnifiedViewSpec(
                    sp.name, sp.emb, sp.r_hub,
                    w_ridge=float(sp.w_ridge) * scale,
                    w_csls=float(sp.w_csls) * scale,
                    ridge_lam=sp.ridge_lam,
                    ridge_bg=sp.ridge_bg,
                    eb_prec=sp.eb_prec,
                    bg_gram=sp.bg_gram,
                )
            )
        out_specs.append(
            UnifiedViewSpec(
                v_name, v_emb, v_rhub,
                w_ridge=w_voc * 0.88,
                w_csls=w_voc * 0.12,
                ridge_lam=10.0,
                ridge_bg=3.0,
                eb_prec=eb_prec,
                bg_gram=bg_gram,
            )
        )
    return out_specs


def run_ug1k(
    data_root: Path,
    emb_npz: Path,
    cf_cache_dir: Path,
    whisper_npz: Path,
    out_dir: Path,
    *,
    device: str = "cpu",
    seed: int = 7,
    n_boot: int = 200,
) -> dict[str, Any]:
    from eigenrhythm.bench.eval_harness import CallableRankerPlugin, run_hard_gates
    from eigenrhythm.bench.v2_inductive_eval import (
        WAVE1_CF_FEATURE_INDICES,
        DealRank16x32Ranker,
        EigenRhythmUnifiedV3,
        MiniWHALERanker,
        STRMStage2Ranker,
        UnifiedViewSpec,
        _build_eval_stage2_feats,
        _build_p6_stage2_chunked_clean,
        _compute_stage2_catalog_aux,
        _grid_search_ensemble_weights,
        _make_pure_audio_rich_specs,
        _strip_depth_correlated_cols,
        build_rich_encoder_views,
        combine_track_and_artist_coherence,
        compute_disjoint_bits_per_play,
        compute_exposure_background_gram,
        eval_bench_ug1k,
        extended_rank_metrics,
        fast_rank_subset,
        fit_debiased_taste_precision,
        load_ug1k_corpus,
        make_p6g_v3_config,
        make_stage1_specs_with_optional_heads,
        predict_stage2_ranker,
        sample_ug1k_ext_users,
        score_3chunk_maxsim_stage1,
        splice_top_k_scores,
        train_stage2_ranker,
        zscore_rows,
    )

    t0 = time.perf_counter()
    ug_dir = data_root / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_tracks = len(arts)
    held_r6_ug = {int(x) for x in corpus["held_r6_set"]}
    allow_r6 = np.ones(n_tracks, dtype=bool)
    allow_r6[list(held_r6_ug)] = False

    # Read-only metadata strictly for cohort slicing (NEVER used as features!)
    con = sqlite3.connect(f"file:{ug_dir / 'corpus.sqlite'}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT track_id, artist, title, macro_genre FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id"
    ).fetchall()
    con.close()
    assert len(rows) == n_tracks
    non_ascii_mask = np.array([_has_non_ascii(r[1]) or _has_non_ascii(r[2]) for r in rows], dtype=bool)
    folk_mask = np.array([r[3] == "folk_psych_world" for r in rows], dtype=bool)

    with np.load(data_root / "phase8_wave1" / "cache_ug1k_views.npz", allow_pickle=False) as vug:
        neutral = np.asarray(vug["neutral_emb"], dtype=np.float32)

    dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

    with np.load(emb_npz, allow_pickle=False) as d_emb:
        voc_act = np.asarray(d_emb["stem_active"], dtype=np.float32).mean(axis=1)[:, 3]
        low_vocal_mask = voc_act < np.percentile(voc_act, 25)

    ext_w2_npz = ug_dir / "external_lb_underground.npz"
    with np.load(ext_w2_npz, allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0
    ug_tr_u, ug_val_u = sample_ug1k_ext_users(
        t_ptr_u, t_idx_u, t_cnt_u, arts, exclude_track_ids=None, max_users=3400, sample_seed=seed + 700
    )
    ug_tr_u_r, ug_val_u_r = sample_ug1k_ext_users(
        t_ptr_u, t_idx_u, t_cnt_u, arts, exclude_track_ids=held_r6_ug, max_users=3400, sample_seed=seed + 710
    )
    # P0-8: Exclude ug_val_u / ug_val_u_r user IDs from ext_w2_npz BEFORE fitting pop_ug, prec_m, bg_m, pm_v!
    ug_val_user_ids: set[int] = {int(u["user_idx"]) for u in ug_val_u} | {int(u["user_idx"]) for u in ug_val_u_r}
    u_tot_ug = len(t_ptr_u) - 1
    u_keep_ug = np.ones(u_tot_ug, dtype=bool)
    if ug_val_user_ids:
        u_keep_ug[np.fromiter((u for u in ug_val_user_ids if 0 <= u < u_tot_ug), dtype=np.int64)] = False
    ev_keep_ug = np.repeat(u_keep_ug, np.diff(t_ptr_u))
    pop_ug = np.bincount(t_idx_u[ev_keep_ug].astype(np.int64), minlength=n_tracks).astype(np.float64) + 1e-6

    t_items, c_items, r_items = corpus["t_train_items"], corpus["c_train_items"], corpus["r6_train_items"]
    test_pools = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]
    test_targets = [sp.test_tracks for sp in corpus["c_splits"]]
    val_items_ug = [u["train_items"] for u in ug_val_u]
    val_pools_ug = [
        np.where(~np.isin(arts, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0]
        for u in ug_val_u
    ]
    val_targets_ug = [u["test_tracks"] for u in ug_val_u]
    cfg_ug = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    views, _, _ = build_rich_encoder_views(
        emb_npz, raw_loudness=mix_db_ug, include_cf_enc=True, use_trajectory=True, device=device, seed=seed
    )
    X_base_concat = np.concatenate(
        [views["mu_s"][:, :256], views["clap2_s"][:, :256], views["mert_s"][:, :256], views["clap2_l_s"][:, :256]],
        axis=1,
    ).astype(np.float32)

    allow_r6_ug = np.ones(n_tracks, dtype=bool)
    allow_r6_ug[list(held_r6_ug)] = False
    v_views, v_health, r2_v = _build_vocal_views(whisper_npz, X_base_concat, mix_db_ug, voc_act, device=device, seed=seed)
    v_views_r6, _, _ = _build_vocal_views(
        whisper_npz, X_base_concat, mix_db_ug, voc_act, device=device, seed=seed, allow_mask=allow_r6_ug
    )
    log.info("ug1k vocal views built: orth R2=%.4f, rss=%.2f GiB", r2_v, _rss_gib())

    loo_cache: dict[tuple[str, int, bytes], np.ndarray] = {}
    loo_rhub_cache: dict[tuple[str, int, bytes], np.ndarray] = {}

    def _score_pa(specs: list[UnifiedViewSpec], run_tr: bool = True) -> dict[str, np.ndarray]:
        u = EigenRhythmUnifiedV3(specs, cfg_ug, device=device, precomputed_loo_cache=loo_cache, precomputed_loo_rhub_cache=loo_rhub_cache)
        out_s = {
            "val": combine_track_and_artist_coherence(*u.score_components(val_items_ug, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True).astype(np.float32),
            "cold": combine_track_and_artist_coherence(*u.score_components(c_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True).astype(np.float32),
        }
        if run_tr:
            out_s["temporal"] = combine_track_and_artist_coherence(*u.score_components(t_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True).astype(np.float32)
            out_s["r6"] = combine_track_and_artist_coherence(*u.score_components(r_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True).astype(np.float32)
        return out_s

    def _val_ndcg(sc: np.ndarray) -> float:
        return float(np.mean([
            extended_rank_metrics(fast_rank_subset(sc[i], val_pools_ug[i], top_k=20), val_targets_ug[i])["ndcg@20"]
            for i in range(len(ug_val_u))
        ]))

    def _eval_ug(name: str, sc_d: dict[str, np.ndarray], enforce_depth: bool = False) -> dict[str, Any]:
        has_r6 = "r6" in sc_d
        has_temp = "temporal" in sc_d
        zero_placeholder = np.zeros_like(sc_d["cold"])
        pl = CallableRankerPlugin(name, lambda c: c["base_scores"])
        res = eval_bench_ug1k(
            pl,
            {
                "corpus": corpus,
                "arts": arts,
                "neutral_emb": neutral,
                "temporal_ctx": {"base_scores": sc_d["temporal"] if has_temp else zero_placeholder},
                "cold_ctx": {"base_scores": sc_d["cold"]},
                "r6_ctx": {"base_scores": sc_d["r6"] if has_r6 else zero_placeholder},
            },
            cap=None,
            n_boot=n_boot,
            enforce_depth_gate=enforce_depth,
        )
        bits = compute_disjoint_bits_per_play(sc_d["val"], val_pools_ug, val_targets_ug, sc_d["cold"], test_pools, test_targets, pop_prior=pop_ug)
        return {
            "val_ndcg@20": _val_ndcg(sc_d["val"]),
            "cold_ndcg@20": float(res["cold_ndcg@20"]),
            "ultra_ndcg@20": float(res["ultra_underground_ndcg@20"]),
            "indie_ndcg@20": float(res["indie_underground_ndcg@20"]),
            "r6_ndcg@20": float(res["r6_ndcg@20"]) if has_r6 else None,
            "roc_auc": float(res["roc_auc"]),
            "bpp": float(bits["bits_per_play"]),
            "non_ascii": _compute_cohort_metrics(sc_d["cold"], test_pools, test_targets, non_ascii_mask),
            "folk_psych_world": _compute_cohort_metrics(sc_d["cold"], test_pools, test_targets, folk_mask),
            "low_vocal_fp": _compute_low_vocal_fp_rate(sc_d["cold"], test_pools, test_targets, low_vocal_mask),
        }

    # --- 1. Pure-Audio (0%-CF) vocal-activity gating ablation ---
    pa_base_specs = _make_pure_audio_rich_specs(views, clap2_l_weight=0.10)
    sc_pa_base = _score_pa(pa_base_specs)
    pa_results: dict[str, Any] = {"622b_PA_base": _eval_ug("622b_PA_base", sc_pa_base)}
    log.info(
        "ug1k PA base: cold=%.5f ultra=%.5f indie=%.5f bpp=%.4f low_voc_fp=%.4f",
        pa_results["622b_PA_base"]["cold_ndcg@20"],
        pa_results["622b_PA_base"]["ultra_ndcg@20"],
        pa_results["622b_PA_base"]["indie_ndcg@20"],
        pa_results["622b_PA_base"]["bpp"],
        pa_results["622b_PA_base"]["low_vocal_fp"]["low_vocal_fp_rate"],
    )

    # Score-level gating ablation on PA (using solo vocal_orth + audio-inductive g_cand and g_user*g_cand)
    sc_solo_orth = _score_pa([UnifiedViewSpec("vocal_orth", v_views["vocal_orth"]["emb"], v_views["vocal_orth"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0)], run_tr=True)
    sc_solo_orth_r6 = _score_pa([UnifiedViewSpec("vocal_orth_r6", v_views_r6["vocal_orth"]["emb"], v_views_r6["vocal_orth"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0)], run_tr=True)
    sc_solo_orth["r6"] = sc_solo_orth_r6["r6"]
    sc_solo_noise = _score_pa([UnifiedViewSpec("noise_vocal", v_views["noise_vocal"]["emb"], v_views["noise_vocal"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0)], run_tr=False)
    pa_results["solo_noise_vocal"] = _eval_ug("solo_noise_vocal", sc_solo_noise)

    # Native UnifiedViewSpec (w=0.15) comparison: ungated vs score-gated vocal variants
    native_pa_variants = [
        ("native_vocal_orth_ungated_w015", "vocal_orth", 0.15),
        ("native_vocal_orth_gated_sqrt_w015", "vocal_orth_gated_sqrt", 0.15),
        ("native_vocal_orth_gated_p1_w015", "vocal_orth_gated_p1", 0.15),
        ("native_vocal_orth_gated_sq_w015", "vocal_orth_gated_sq", 0.15),
        ("native_vocal_orth_gated_p1_w020", "vocal_orth_gated_p1", 0.20),
        ("native_noise_vocal_w015", "noise_vocal", 0.15),
    ]
    for label, vk, wv in native_pa_variants:
        run_tr = label in ("native_vocal_orth_ungated_w015", "native_vocal_orth_gated_p1_w015")
        gate_vec = v_views[vk].get("gate")
        if gate_vec is not None:
            split_keys = ("val", "cold", "temporal", "r6") if run_tr else ("val", "cold")
            sc_n = {
                sk: blend_base_with_vocal_view(sc_pa_base[sk], sc_solo_orth[sk], wv, gate=gate_vec)
                for sk in split_keys
            }
        else:
            sp_n = _add_native_vocal_spec(pa_base_specs, vk, v_views[vk]["emb"], v_views[vk]["rhub"], wv, audio_only_rescale=False)
            sc_n = _score_pa(sp_n, run_tr=run_tr)
            if run_tr:
                sp_nr = _add_native_vocal_spec(pa_base_specs, vk, v_views_r6[vk]["emb"], v_views_r6[vk]["rhub"], wv, audio_only_rescale=False)
                sc_n["r6"] = _score_pa(sp_nr, run_tr=True)["r6"]
        r_n = _eval_ug(label, sc_n)
        pa_results[label] = r_n
        log.info(
            "ug1k PA %s: cold=%.5f (%+.5f) ultra=%.5f indie=%.5f auc=%.5f bpp=%.4f non_ascii_ndcg=%.5f low_voc_fp=%.4f",
            label,
            r_n["cold_ndcg@20"],
            r_n["cold_ndcg@20"] - pa_results["622b_PA_base"]["cold_ndcg@20"],
            r_n["ultra_ndcg@20"],
            r_n["indie_ndcg@20"],
            r_n["roc_auc"],
            r_n["bpp"],
            r_n["non_ascii"]["ndcg@20"],
            r_n["low_vocal_fp"]["low_vocal_fp_rate"],
        )

    g_clip = np.clip(voc_act, 0.0, 1.0).astype(np.float32)
    u_g_map = {
        "val": _user_mean_voc_act(val_items_ug, g_clip)[:, None],
        "cold": _user_mean_voc_act(c_items, g_clip)[:, None],
    }
    for sg_tag, use_u in [("score_gate_cand", False), ("score_gate_user_cand", True)]:
        # Audit #5 P0-2: Apply gating strictly to positive vocal score contribution (no instrumental promotion)
        gated_s = {}
        for split_k, mat in sc_solo_orth.items():
            gated_s[split_k] = apply_vocal_score_gate(
                mat, g_clip, user_g=(u_g_map[split_k] if use_u else None)
            )
        best_w, best_vn = 0.0, -1.0
        for w in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
            vn = _val_ndcg((1.0 - w) * zscore_rows(sc_pa_base["val"]) + w * gated_s["val"])
            if vn > best_vn:
                best_vn, best_w = vn, w
        sc_b = {k: ((1.0 - best_w) * zscore_rows(sc_pa_base[k]) + best_w * gated_s[k]).astype(np.float32) for k in gated_s}
        r_sg = _eval_ug(sg_tag, sc_b)
        r_sg["val_tuned_w"] = best_w
        pa_results[sg_tag] = r_sg
        log.info(
            "ug1k PA %s (w=%.2f): cold=%.5f ultra=%.5f low_voc_fp=%.4f",
            sg_tag, best_w, r_sg["cold_ndcg@20"], r_sg["ultra_ndcg@20"], r_sg["low_vocal_fp"]["low_vocal_fp_rate"],
        )

    # Pick best gated embedding variant strictly on disjoint val NDCG@20
    gate_candidates = [
        ("vocal_orth_gated_sqrt", pa_results["native_vocal_orth_gated_sqrt_w015"]["val_ndcg@20"]),
        ("vocal_orth_gated_p1", pa_results["native_vocal_orth_gated_p1_w015"]["val_ndcg@20"]),
        ("vocal_orth_gated_sq", pa_results["native_vocal_orth_gated_sq_w015"]["val_ndcg@20"]),
    ]
    best_gate_key = max(gate_candidates, key=lambda kv: kv[1])[0]
    log.info("ug1k val-selected best vocal-gated embedding: %s (candidates=%s)", best_gate_key, gate_candidates)

    # --- 2. Load cached #622b inductive CF bundle (wave2, 100% OOF for R6) ---
    cf_npz_p = cf_cache_dir / f"ug1k_ind_cf_wave2_s{seed}_c2l_cfenc.npz"
    assert cf_npz_p.exists(), f"Missing cached #622b CF bundle: {cf_npz_p}"
    with np.load(cf_npz_p, allow_pickle=False) as dcf:
        cf_bundle = {k: np.asarray(dcf[k], dtype=np.float32) for k in (
            "cf_main_s", "r_cf_main_s", "cf_main_m", "r_cf_main_m",
            "cf_r6_s", "r_cf_r6_s", "cf_r6_m", "r_cf_r6_m",
            "cf_oof_s", "r_cf_oof_s", "cf_oof_m", "r_cf_oof_m",
        )}

    base_audio_keys = ("mu_s", "mu_m", "mert_s", "clap2_s", "clap2_l_s", "cf_enc_s")
    prec_m = {k: fit_debiased_taste_precision(views[k], ext_w2_npz, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed) for k in base_audio_keys}
    prec_m["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_main_s"], ext_w2_npz, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed)
    prec_m["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_main_m"], ext_w2_npz, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed)
    prec_r = {k: fit_debiased_taste_precision(views[k], ext_w2_npz, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed + 10) for k in base_audio_keys}
    prec_r["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_r6_s"], ext_w2_npz, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed + 10)
    prec_r["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_r6_m"], ext_w2_npz, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed + 10)
    prec_oof = {**prec_r}
    prec_oof["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_oof_s"], ext_w2_npz, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed + 20)
    prec_oof["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_oof_m"], ext_w2_npz, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed + 20)

    bg_m = {k: compute_exposure_background_gram(views[k], pop_ug, eta=0.45) for k in base_audio_keys}
    bg_m["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_main_s"], pop_ug, eta=0.45)
    bg_m["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_main_m"], pop_ug, eta=0.45)
    bg_r = {k: compute_exposure_background_gram(views[k], pop_ug, eta=0.45, allow_mask=allow_r6) for k in base_audio_keys}
    bg_r["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_r6_s"], pop_ug, eta=0.45, allow_mask=allow_r6)
    bg_r["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_r6_m"], pop_ug, eta=0.45, allow_mask=allow_r6)
    bg_oof = {**bg_r}
    bg_oof["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_oof_s"], pop_ug, eta=0.45, allow_mask=allow_r6)
    bg_oof["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_oof_m"], pop_ug, eta=0.45, allow_mask=allow_r6)

    # Base Stage-1 (#622b exact protocol with maxsim_alpha=0.10)
    maxsim_alpha = 0.10
    specs_m_base = make_stage1_specs_with_optional_heads(
        cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"],
        views, prec_m, bg_m, clap2_l_weight=0.10, cf_enc_weight=0.12,
    )
    specs_r_base = make_stage1_specs_with_optional_heads(
        cf_bundle["cf_r6_s"], cf_bundle["r_cf_r6_s"], cf_bundle["cf_r6_m"], cf_bundle["r_cf_r6_m"],
        views, prec_r, bg_r, clap2_l_weight=0.10, cf_enc_weight=0.12,
    )
    u_m_base = EigenRhythmUnifiedV3(specs_m_base, cfg_ug, device=device, precomputed_loo_cache=dict(loo_cache), precomputed_loo_rhub_cache=dict(loo_rhub_cache))
    u_r_base = EigenRhythmUnifiedV3(specs_r_base, cfg_ug, device=device, precomputed_loo_cache=dict(loo_cache), precomputed_loo_rhub_cache=dict(loo_rhub_cache))

    s1_t_tr, s1_t_ar, w_s1_t = u_m_base.score_components(t_items, arts, compute_artist_coherence=True, return_W_dict=True)
    s1_c_tr, s1_c_ar, w_s1_c = u_m_base.score_components(c_items, arts, compute_artist_coherence=True, return_W_dict=True)
    s1_r_tr, s1_r_ar, w_s1_r = u_r_base.score_components(r_items, arts, compute_artist_coherence=True, return_W_dict=True)
    s1_v_tr, s1_v_ar, _ = u_m_base.score_components(val_items_ug, arts, compute_artist_coherence=True, return_W_dict=True)

    s1_base = {
        "temporal": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_t_tr, s1_t_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, t_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_ug, include_clap2_l=True, device=device),
        "cold": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_c_tr, s1_c_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, c_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_ug, include_clap2_l=True, device=device),
        "r6": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_r_tr, s1_r_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, r_items, arts, precs=prec_r, bg_grams=bg_r, v3_cfg=cfg_ug, include_clap2_l=True, device=device),
        "val": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_v_tr, s1_v_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, val_items_ug, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_ug, include_clap2_l=True, device=device),
    }

    s1_results: dict[str, Any] = {"622b_S1_base": _eval_ug("622b_S1_base", s1_base, enforce_depth=True)}
    log.info(
        "ug1k S1 base: cold=%.5f ultra=%.5f indie=%.5f bpp=%.4f low_voc_fp=%.4f",
        s1_results["622b_S1_base"]["cold_ndcg@20"],
        s1_results["622b_S1_base"]["ultra_ndcg@20"],
        s1_results["622b_S1_base"]["indie_ndcg@20"],
        s1_results["622b_S1_base"]["bpp"],
        s1_results["622b_S1_base"]["low_vocal_fp"]["low_vocal_fp_rate"],
    )

    # Pre-build base Stage-2 training/val/eval tensors ONCE so we can re-fit Stage-2 W2A cleanly
    # for raw vocal_orth, gated vocal_orth, and noise mutant!
    top_k = 500
    views_main = {**views, "cf_s": cf_bundle["cf_main_s"], "r_cf_s": cf_bundle["r_cf_main_s"], "cf_m": cf_bundle["cf_main_m"], "r_cf_m": cf_bundle["r_cf_main_m"]}
    views_r6 = {**views, "cf_s": cf_bundle["cf_r6_s"], "r_cf_s": cf_bundle["r_cf_r6_s"], "cf_m": cf_bundle["cf_r6_m"], "r_cf_m": cf_bundle["r_cf_r6_m"]}
    views_oof = {**views, "cf_s": cf_bundle["cf_oof_s"], "r_cf_s": cf_bundle["r_cf_oof_s"], "cf_m": cf_bundle["cf_oof_m"], "r_cf_m": cf_bundle["r_cf_oof_m"]}
    aux_main = _compute_stage2_catalog_aux(views_main, arts, device=device)
    aux_r6 = _compute_stage2_catalog_aux(views_r6, arts, audio_aux=aux_main, device=device)
    aux_oof = _compute_stage2_catalog_aux(views_oof, arts, audio_aux=aux_main, device=device)

    n_half = len(ug_tr_u) // 2
    X_u1, Y_u1, C_u1, A_u1, PA_u1, it_u1 = _build_p6_stage2_chunked_clean(
        ug_tr_u[:n_half], views_oof, prec_oof, bg_oof, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, exclude_track_ids=held_r6_ug, chunk_size=700, device=device, catalog_aux=aux_oof, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )
    X_u2, Y_u2, C_u2, A_u2, PA_u2, it_u2 = _build_p6_stage2_chunked_clean(
        ug_tr_u[n_half:], views_main, prec_m, bg_m, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, chunk_size=700, device=device, catalog_aux=aux_main, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )
    X_utr_base = np.concatenate([X_u1, X_u2], axis=0)
    Y_utr_base = np.concatenate([Y_u1, Y_u2], axis=0)
    C_utr_base = np.concatenate([C_u1, C_u2], axis=0)
    A_utr_base = np.concatenate([A_u1, A_u2], axis=0)
    PA_utr_base = np.concatenate([PA_u1, PA_u2], axis=0)
    it_utr_base = it_u1 + it_u2
    del X_u1, Y_u1, C_u1, A_u1, PA_u1, X_u2, Y_u2, C_u2, A_u2, PA_u2
    gc.collect()

    X_uva_base, Y_uva_base, C_uva_base, A_uva_base, _, it_uva_base = _build_p6_stage2_chunked_clean(
        ug_val_u, views_main, prec_m, bg_m, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, chunk_size=700, device=device, catalog_aux=aux_main, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )
    X_utr_r_base, Y_utr_r_base, C_utr_r_base, A_utr_r_base, PA_utr_r_base, it_utr_r_base = _build_p6_stage2_chunked_clean(
        ug_tr_u_r, views_oof, prec_oof, bg_oof, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, exclude_track_ids=held_r6_ug, chunk_size=700, device=device, catalog_aux=aux_oof, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )
    X_uva_r_base, Y_uva_r_base, C_uva_r_base, A_uva_r_base, _, it_uva_r_base = _build_p6_stage2_chunked_clean(
        ug_val_u_r, views_oof, prec_oof, bg_oof, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, exclude_track_ids=held_r6_ug, chunk_size=700, device=device, catalog_aux=aux_oof, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )

    def _pick_w5(wd: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
        p5 = {k: wd[k] for k in ("cf_s", "cf_m", "mu_s", "mert_s", "clap2_s") if k in wd}
        return p5 if len(p5) == 5 else None

    c_t_base = np.asarray([fast_rank_subset(s1_base["temporal"][i], np.arange(n_tracks), top_k=top_k) for i in range(len(t_items))], dtype=np.int64)
    c_c_base = np.asarray([fast_rank_subset(s1_base["cold"][i], test_pools[i], top_k=top_k) for i in range(len(c_items))], dtype=np.int64)
    c_r_base = np.asarray([fast_rank_subset(s1_base["r6"][i], corpus["held_r6_arr"], top_k=top_k) for i in range(len(r_items))], dtype=np.int64)

    X_et_base, A_et_base, _ = _build_eval_stage2_feats(t_items, c_t_base, s1_base["temporal"], views_main, prec_m, bg_m, arts, cfg_ug, device=device, precomputed_W=_pick_w5(w_s1_t), catalog_aux=aux_main)
    X_ec_base, A_ec_base, _ = _build_eval_stage2_feats(c_items, c_c_base, s1_base["cold"], views_main, prec_m, bg_m, arts, cfg_ug, device=device, precomputed_W=_pick_w5(w_s1_c), catalog_aux=aux_main)
    X_er_base, A_er_base, _ = _build_eval_stage2_feats(r_items, c_r_base, s1_base["r6"], views_r6, prec_r, bg_r, arts, cfg_ug, device=device, precomputed_W=_pick_w5(w_s1_r), catalog_aux=aux_r6)

    s2_results: dict[str, Any] = {}
    # P0-9: Include true `622b_S2w2_base` (maxsim_alpha=0.10, no vocal) control alongside vocal regimes & clean noise mutant!
    for reg_tag, vk in [
        ("base", None),
        ("vocal_orth_ungated", "vocal_orth"),
        (f"vocal_orth_gated_{best_gate_key.split('_')[-1]}", best_gate_key),
        ("noise_mutant", "noise_vocal"),
    ]:
        log.info("=== ug1k S1 + Stage-2 W2A regime: %s (%s) ===", reg_tag, vk)
        if vk is None:
            s1_new = s1_base
            X_utr = X_utr_base.copy()
            X_uva = X_uva_base.copy()
            X_utr_r = X_utr_r_base.copy()
            X_uva_r = X_uva_r_base.copy()
            X_et = X_et_base.copy()
            X_ec = X_ec_base.copy()
            X_er = X_er_base.copy()
        else:
            emb_v = v_views[vk]["emb"]
            rhub_v = v_views[vk]["rhub"]
            emb_vr = v_views_r6[vk]["emb"]
            rhub_vr = v_views_r6[vk]["rhub"]
            gate_v = v_views[vk].get("gate")
            pm_v = fit_debiased_taste_precision(emb_v, ext_w2_npz, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed)
            pr_v = fit_debiased_taste_precision(emb_vr, ext_w2_npz, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, max_users=25000, seed=seed + 10)
            bm_v = compute_exposure_background_gram(emb_v, pop_ug, eta=0.45)
            br_v = compute_exposure_background_gram(emb_vr, pop_ug, eta=0.45, allow_mask=allow_r6)

            um_v = EigenRhythmUnifiedV3(
                [UnifiedViewSpec(vk, emb_v, rhub_v, w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_v, bg_gram=bm_v)],
                cfg_ug, device=device,
            )
            ur_v = EigenRhythmUnifiedV3(
                [UnifiedViewSpec(vk, emb_vr, rhub_vr, w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pr_v, bg_gram=br_v)],
                cfg_ug, device=device,
            )

            def _sc_v(u_obj: EigenRhythmUnifiedV3, items_l: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
                raw_s = combine_track_and_artist_coherence(
                    *u_obj.score_components(items_l, arts, compute_artist_coherence=True),
                    arts,
                    beta=0.35,
                    tau=2.0,
                    variance_preserve=True,
                )
                if gate_v is not None:
                    return apply_vocal_score_gate(raw_s, gate_v)
                return zscore_rows(raw_s).astype(np.float32)

            sv_val = _sc_v(um_v, val_items_ug)
            sv_cold = _sc_v(um_v, c_items)
            sv_temp = _sc_v(um_v, t_items)
            sv_r6 = _sc_v(ur_v, r_items)

            # Tune Stage-1 blend weight strictly on disjoint val users
            best_wv, best_vn = 0.0, -1.0
            for wv in [0.0, 0.04, 0.07, 0.10, 0.14, 0.18]:
                vn = _val_ndcg((1.0 - wv) * s1_base["val"] + wv * sv_val)
                if vn > best_vn:
                    best_vn, best_wv = vn, wv

            s1_new = {
                "val": ((1.0 - best_wv) * s1_base["val"] + best_wv * sv_val).astype(np.float32),
                "cold": ((1.0 - best_wv) * s1_base["cold"] + best_wv * sv_cold).astype(np.float32),
                "temporal": ((1.0 - best_wv) * s1_base["temporal"] + best_wv * sv_temp).astype(np.float32),
                "r6": ((1.0 - best_wv) * s1_base["r6"] + best_wv * sv_r6).astype(np.float32),
            }
            r_s1 = _eval_ug(f"622b_S1_{reg_tag}", s1_new, enforce_depth=True)
            r_s1["val_tuned_w_vocal"] = best_wv
            s1_results[f"622b_S1_{reg_tag}"] = r_s1
            log.info(
                "ug1k S1 %s (w=%.2f): cold=%.5f (%+.5f) ultra=%.5f (%+.5f) indie=%.5f bpp=%.4f low_voc_fp=%.4f",
                reg_tag, best_wv,
                r_s1["cold_ndcg@20"], r_s1["cold_ndcg@20"] - s1_results["622b_S1_base"]["cold_ndcg@20"],
                r_s1["ultra_ndcg@20"], r_s1["ultra_ndcg@20"] - s1_results["622b_S1_base"]["ultra_ndcg@20"],
                r_s1["indie_ndcg@20"], r_s1["bpp"], r_s1["low_vocal_fp"]["low_vocal_fp_rate"],
            )

            # Compute vocal scores for Stage-2 training/val users in chunks
            def _sc_v_chunked(u_obj: EigenRhythmUnifiedV3, items_l: list[tuple[np.ndarray, np.ndarray]], chunk: int = 700) -> np.ndarray:
                parts = []
                for i0 in range(0, len(items_l), chunk):
                    parts.append(_sc_v(u_obj, items_l[i0 : i0 + chunk]))
                return np.concatenate(parts, axis=0)

            sv_tr_c = _sc_v_chunked(um_v, it_utr_base)
            sv_tr_r = _sc_v_chunked(ur_v, it_utr_r_base)
            sv_va_r = _sc_v_chunked(ur_v, it_uva_r_base)

            # P0-9: For noise_mutant, randomize va_c/va_match instead of injecting real #622b stem_active!
            g_use = (
                np.random.default_rng(seed + 4242).uniform(0.0, 1.0, size=g_clip.shape).astype(np.float32)
                if reg_tag == "noise_mutant"
                else g_clip
            )
            X_utr = _append_vocal_stage2_features(X_utr_base, C_utr_base, sv_tr_c, it_utr_base, g_use)
            X_uva = _append_vocal_stage2_features(X_uva_base, C_uva_base, sv_val, it_uva_base, g_use)
            X_utr_r = _append_vocal_stage2_features(X_utr_r_base, C_utr_r_base, sv_tr_r, it_utr_r_base, g_use)
            X_uva_r = _append_vocal_stage2_features(X_uva_r_base, C_uva_r_base, sv_va_r, it_uva_r_base, g_use)
            X_et = _append_vocal_stage2_features(X_et_base, c_t_base, sv_temp, t_items, g_use)
            X_ec = _append_vocal_stage2_features(X_ec_base, c_c_base, sv_cold, c_items, g_use)
            X_er = _append_vocal_stage2_features(X_er_base, c_r_base, sv_r6, r_items, g_use)

        drop_cols = _strip_depth_correlated_cols(X_utr, C_utr_base, arts, (X_utr_r, X_uva, X_uva_r, X_et, X_ec, X_er), max_abs_corr=0.25)
        f_dim = int(X_utr.shape[-1])

        strm_ug, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=False),
            X_utr, Y_utr_base, A_utr_base, pure_aud_tr=PA_utr_base, X_val=X_uva, y_val=Y_uva_base, cand_arts_val=A_uva_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed, device=device,
        )
        whale_ug, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_utr, Y_utr_base, A_utr_base, pure_aud_tr=PA_utr_base, X_val=X_uva, y_val=Y_uva_base, cand_arts_val=A_uva_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 1, device=device,
        )
        deal_ug, _ = train_stage2_ranker(
            DealRank16x32Ranker(f_dim, d_model=32, n_heads=4, n_buckets=16, bucket_size=32, dropout=0.20),
            X_utr, Y_utr_base, A_utr_base, pure_aud_tr=PA_utr_base, X_val=X_uva, y_val=Y_uva_base, cand_arts_val=A_uva_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 2, device=device,
        )
        X_gate_u = X_utr[:32].copy()
        A_gate_u = A_utr_base[:32].copy()

        strm_ugr, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=False),
            X_utr_r, Y_utr_r_base, A_utr_r_base, pure_aud_tr=PA_utr_r_base, X_val=X_uva_r, y_val=Y_uva_r_base, cand_arts_val=A_uva_r_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 10, device=device,
        )
        whale_ugr, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_utr_r, Y_utr_r_base, A_utr_r_base, pure_aud_tr=PA_utr_r_base, X_val=X_uva_r, y_val=Y_uva_r_base, cand_arts_val=A_uva_r_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 11, device=device,
        )
        deal_ugr, _ = train_stage2_ranker(
            DealRank16x32Ranker(f_dim, d_model=32, n_heads=4, n_buckets=16, bucket_size=32, dropout=0.20),
            X_utr_r, Y_utr_r_base, A_utr_r_base, pure_aud_tr=PA_utr_r_base, X_val=X_uva_r, y_val=Y_uva_r_base, cand_arts_val=A_uva_r_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 12, device=device,
        )

        va_preds = {
            "strm_pointwise_t2": predict_stage2_ranker(strm_ug, X_uva, cand_arts=A_uva_base, device=device),
            "mini_whale": predict_stage2_ranker(whale_ug, X_uva, cand_arts=A_uva_base, device=device),
            "dealrank_16x32": predict_stage2_ranker(deal_ug, X_uva, cand_arts=A_uva_base, device=device),
        }
        var_preds = {
            "strm_pointwise_t2": predict_stage2_ranker(strm_ugr, X_uva_r, cand_arts=A_uva_r_base, device=device),
            "mini_whale": predict_stage2_ranker(whale_ugr, X_uva_r, cand_arts=A_uva_r_base, device=device),
            "dealrank_16x32": predict_stage2_ranker(deal_ugr, X_uva_r, cand_arts=A_uva_r_base, device=device),
        }
        val_w_c, va_ens, _ = _grid_search_ensemble_weights(va_preds, Y_uva_base, A_uva_base, cap=None)
        val_w_r, _, _ = _grid_search_ensemble_weights(var_preds, Y_uva_r_base, A_uva_r_base, cap=None)

        et_ens = sum(val_w_c[k] * zscore_rows(predict_stage2_ranker(m, X_et, cand_arts=A_et_base, device=device)) for k, m in (("strm_pointwise_t2", strm_ug), ("mini_whale", whale_ug), ("dealrank_16x32", deal_ug))).astype(np.float32)
        ec_ens = sum(val_w_c[k] * zscore_rows(predict_stage2_ranker(m, X_ec, cand_arts=A_ec_base, device=device)) for k, m in (("strm_pointwise_t2", strm_ug), ("mini_whale", whale_ug), ("dealrank_16x32", deal_ug))).astype(np.float32)
        er_ens = sum(val_w_r[k] * zscore_rows(predict_stage2_ranker(m, X_er, cand_arts=A_er_base, device=device)) for k, m in (("strm_pointwise_t2", strm_ugr), ("mini_whale", whale_ugr), ("dealrank_16x32", deal_ugr))).astype(np.float32)

        best_a_c, best_val_s = 0.80, -1.0
        for a_try in (0.35, 0.50, 0.65, 0.75, 0.85, 0.95):
            sc_try = splice_top_k_scores(s1_new["val"], [C_uva_base[i] for i in range(len(C_uva_base))], va_ens, alpha=a_try)
            nd = _val_ndcg(sc_try)
            if nd > best_val_s:
                best_val_s, best_a_c = nd, a_try

        s2_sc = {
            "val": splice_top_k_scores(s1_new["val"], [C_uva_base[i] for i in range(len(C_uva_base))], va_ens, alpha=best_a_c),
            "temporal": splice_top_k_scores(s1_new["temporal"], [c_t_base[i] for i in range(len(c_t_base))], et_ens, alpha=best_a_c),
            "cold": splice_top_k_scores(s1_new["cold"], [c_c_base[i] for i in range(len(c_c_base))], ec_ens, alpha=best_a_c),
            "r6": splice_top_k_scores(s1_new["r6"], [c_r_base[i] for i in range(len(c_r_base))], er_ens, alpha=0.80),
        }
        r_s2 = _eval_ug(f"622b_S2w2_{reg_tag}", s2_sc, enforce_depth=True)

        # Run all 4 mandatory hard gates on Stage-2 W2A
        dev_g = next(strm_ug.parameters()).device
        strm_ug.train()
        strm_ug.zero_grad(set_to_none=True)
        gp = torch.Generator(device="cpu").manual_seed(seed + 88)
        og = strm_ug(torch.from_numpy(X_gate_u).to(dev_g), cand_arts=torch.from_numpy(A_gate_u).to(dev_g))
        (og * torch.randn(og.shape, generator=gp).to(dev_g)).mean().backward()

        rng_null = np.random.default_rng(seed + 888)
        null_ndcgs = []
        for _ in range(3):
            perm = rng_null.permutation(len(c_items))
            sn = s2_sc["cold"][perm]
            null_ndcgs.append(float(np.mean([
                extended_rank_metrics(fast_rank_subset(sn[i], test_pools[i], top_k=20), test_targets[i])["ndcg@20"]
                for i in range(len(c_items))
            ])))
        held_mask_ug = np.zeros(n_tracks, dtype=bool)
        held_mask_ug[list(held_r6_ug)] = True

        def _fit_ug_r6_gate(emb_in: np.ndarray) -> np.ndarray:
            # Audit #5 P0-3: Audit the vocal orthogonalization pipeline directly on ~held_mask_ug
            voc_o, _ = _orthogonalize_residual(
                emb_in, X_base_concat, ridge_lam=100.0, allow_mask=~held_mask_ug
            )
            return voc_o

        placebo_ndcg = (
            float(s2_results["622b_S2w2_base"]["cold_ndcg@20"])
            if "622b_S2w2_base" in s2_results
            else float(np.mean(null_ndcgs))
        )
        gates = run_hard_gates(
            zero_leakage={"fit_fn": _fit_ug_r6_gate, "clean_data": v_views["vocal_raw"]["emb"], "held_mask": held_mask_ug},
            depth_variance={"scores": s2_sc["cold"], "track_artist_id": arts, "unseen_masks": test_pools, "max_ratio": 1.05, "fallback_to_max_depth": True},
            placebo_and_null={
                "candidate_score": float(r_s2["cold_ndcg@20"]),
                "baseline_score": float(np.mean(null_ndcgs)),
                "placebo_score": placebo_ndcg,
                "null_scores": null_ndcgs,
            },
            neural_health={"model": strm_ug, "max_dead_grad_frac": 0.05},
            require_all=True,
        )
        strm_ug.eval()

        r_s2["val_weights_cold"] = val_w_c
        r_s2["val_weights_r6"] = val_w_r
        r_s2["alpha_c"] = float(best_a_c)
        r_s2["dropped_depth_cols"] = drop_cols
        r_s2["feature_dim"] = f_dim
        r_s2["hard_gates"] = gates
        s2_results[f"622b_S2w2_{reg_tag}"] = r_s2
        log.info(
            "ug1k S2w2 %s: cold=%.5f ultra=%.5f indie=%.5f r6=%.5f auc=%.5f bpp=%.4f non_ascii_ndcg=%.5f low_voc_fp=%.4f gates_ok=%s",
            reg_tag, r_s2["cold_ndcg@20"], r_s2["ultra_ndcg@20"], r_s2["indie_ndcg@20"],
            r_s2["r6_ndcg@20"], r_s2["roc_auc"], r_s2["bpp"], r_s2["non_ascii"]["ndcg@20"],
            r_s2["low_vocal_fp"]["low_vocal_fp_rate"], gates.get("passed", False),
        )
        del X_utr, X_uva, X_utr_r, X_uva_r, X_et, X_ec, X_er
        gc.collect()

    out = {
        "suite": "ug1k",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transductive_z_tgt_used": False,
        "final_test_touched": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rss_peak_gib": round(_rss_gib(), 3),
        "vocal_orth_r2": r2_v,
        "vocal_health": v_health,
        "best_val_gate_key": best_gate_key,
        "pure_audio": pa_results,
        "stage1_inductive": s1_results,
        "stage2_w2a": s2_results,
    }
    _atomic_write_json(out_dir / "ug1k_stage2_w2a_results.json", out)
    return out


def run_bench_p6(
    data_root: Path,
    emb_npz: Path,
    cf_cache_dir: Path,
    whisper_npz: Path,
    out_dir: Path,
    *,
    device: str = "cpu",
    seed: int = 7,
    n_boot: int = 200,
) -> dict[str, Any]:
    from eigenrhythm.bench.eval_harness import CallableRankerPlugin, run_hard_gates
    from eigenrhythm.bench.v2_inductive_eval import (
        WAVE1_CF_FEATURE_INDICES,
        EigenRhythmUnifiedV3,
        MiniTastePFNRanker,
        MiniWHALERanker,
        STRMStage2Ranker,
        UnifiedViewSpec,
        _build_eval_stage2_feats,
        _build_p6_stage2_chunked_clean,
        _compute_stage2_catalog_aux,
        _grid_search_ensemble_weights,
        _make_pure_audio_rich_specs,
        _pack_user_histories,
        _strip_depth_correlated_cols,
        _tune_splice_alpha_internal,
        build_pair_sims_coord_free,
        build_rich_encoder_views,
        canonicalize_entity_artist_ids,
        combine_track_and_artist_coherence,
        compute_disjoint_bits_per_play,
        compute_exposure_background_gram,
        eval_bench_p6,
        extended_rank_metrics,
        fast_rank_subset,
        fast_rank_subset_artist_capped,
        fit_debiased_taste_precision,
        load_catalog_meta_and_genres,
        load_fast_pack,
        make_p6g_v3_config,
        make_stage1_specs_with_optional_heads,
        predict_stage2_ranker,
        sample_disjoint_external_users,
        sample_stratified_1k_users,
        score_3chunk_maxsim_stage1,
        splice_top_k_scores,
        train_stage2_ranker,
        zscore_rows,
    )

    t0 = time.perf_counter()
    bdir = data_root / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bdir)
    if len(cat_meta) == len(pack.track_artist_id):
        arts = canonicalize_entity_artist_ids(
            np.asarray(pack.track_artist_id, dtype=np.int64),
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
    else:
        arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    n_tracks = len(arts)
    held_r6_arr = np.asarray(pack.held_r6_indices, dtype=np.int64)
    held_r6_set = {int(x) for x in held_r6_arr}
    allow_r6 = np.ones(n_tracks, dtype=bool)
    allow_r6[held_r6_arr] = False
    mix_db_p6 = pack.dynamics[:, 8]

    con = sqlite3.connect(f"file:{bdir / 'corpus.sqlite'}?mode=ro", uri=True)
    rows = con.execute("SELECT track_id, artist, title FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id").fetchall()
    con.close()
    assert len(rows) == n_tracks
    non_ascii_mask = np.array([_has_non_ascii(r[1]) or _has_non_ascii(r[2]) for r in rows], dtype=bool)

    with np.load(emb_npz, allow_pickle=False) as d_emb:
        voc_act = np.asarray(d_emb["stem_active"], dtype=np.float32).mean(axis=1)[:, 3]
        low_vocal_mask = voc_act < np.percentile(voc_act, 25)

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6_arr, seed=2026, track_artist_id_override=arts
    )
    train_w2_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_w2_npz, allow_pickle=False) as dp:
        train_orig_ids = np.asarray(dp["train_orig_ids"], dtype=np.int64)
        pop_raw = np.asarray(dp["train_user_pop"], dtype=np.float64)
        plays_p6 = np.asarray(dp["train_play_sum"], dtype=np.float64)
        meta_p = json.loads(bytes(dp["meta_json"]).decode("utf-8"))
        assert meta_p["zero_overlap_verified"] is True
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))
    pop_p6 = np.maximum(pop_raw, 0.0) + 1e-6
    lt_mask = pop_raw <= float(np.median(pop_raw[pop_raw > 0]))

    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_w2_npz, held_r6_arr, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100, seed=9001, track_artist_id_override=arts
    )
    val_local_set = set(int(x) for x in val_local_ids.tolist())
    val_orig_ids = train_orig_ids[val_local_ids]
    assert set(val_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    with np.load(data_root / "phase8_wave1" / "cache_p6_views.npz", allow_pickle=False) as vp6:
        neutral = _l2_norm(np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1))

    c_items = [u["c_train_items"] for u in eval_users]
    r_items = [u["r6_train_items"] for u in eval_users]
    val_c_items = [u["c_train_items"] for u in val_users]
    val_r_items = [u["r6_train_items"] for u in val_users]
    test_pools = [np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0] for u in eval_users]
    test_targets = [u["c_test_tracks"] for u in eval_users]
    val_pools = [np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0] for u in val_users]
    val_targets = [u["c_test_tracks"] for u in val_users]
    cfg_p6 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    views, _, _ = build_rich_encoder_views(
        emb_npz, raw_loudness=mix_db_p6, include_cf_enc=True, use_trajectory=True, device=device, seed=seed
    )
    X_base_concat = np.concatenate(
        [views["mu_s"][:, :256], views["clap2_s"][:, :256], views["mert_s"][:, :256], views["clap2_l_s"][:, :256]],
        axis=1,
    ).astype(np.float32)

    allow_r6_p6 = np.ones(n_tracks, dtype=bool)
    allow_r6_p6[held_r6_arr] = False
    v_views, v_health, r2_v = _build_vocal_views(whisper_npz, X_base_concat, mix_db_p6, voc_act, device=device, seed=seed)
    v_views_r6, _, _ = _build_vocal_views(
        whisper_npz, X_base_concat, mix_db_p6, voc_act, device=device, seed=seed, allow_mask=allow_r6_p6
    )
    log.info("bench_p6 vocal views built: orth R2=%.4f, rss=%.2f GiB", r2_v, _rss_gib())

    # 5-fold artist-grouped non_ascii linear probe AUC
    probe_aucs = {
        "622b_base": _compute_non_ascii_linear_probe_auc(X_base_concat[:, :512], non_ascii_mask.astype(np.int32), arts, seed=seed),
        "vocal_raw": _compute_non_ascii_linear_probe_auc(v_views["vocal_raw"]["emb"][:, :256], non_ascii_mask.astype(np.int32), arts, seed=seed),
        "vocal_orth": _compute_non_ascii_linear_probe_auc(v_views["vocal_orth"]["emb"][:, :256], non_ascii_mask.astype(np.int32), arts, seed=seed),
        "622b_plus_vocal": _compute_non_ascii_linear_probe_auc(
            np.concatenate([X_base_concat[:, :256], v_views["vocal_raw"]["emb"][:, :256]], axis=1),
            non_ascii_mask.astype(np.int32), arts, seed=seed,
        ),
        "noise_mutant": _compute_non_ascii_linear_probe_auc(v_views["noise_vocal"]["emb"][:, :128], non_ascii_mask.astype(np.int32), arts, seed=seed),
    }
    log.info("bench_p6 non_ascii 5-fold probe AUCs: %s", {k: round(v, 4) for k, v in probe_aucs.items()})

    loo_cache: dict[tuple[str, int, bytes], np.ndarray] = {}
    loo_rhub_cache: dict[tuple[str, int, bytes], np.ndarray] = {}

    def _score_pa(specs: list[UnifiedViewSpec]) -> dict[str, np.ndarray]:
        u = EigenRhythmUnifiedV3(specs, cfg_p6, device=device, precomputed_loo_cache=loo_cache, precomputed_loo_rhub_cache=loo_rhub_cache)
        return {
            "val": combine_track_and_artist_coherence(*u.score_components(val_c_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True).astype(np.float32),
            "cold": combine_track_and_artist_coherence(*u.score_components(c_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True).astype(np.float32),
            "r6": combine_track_and_artist_coherence(*u.score_components(r_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True).astype(np.float32),
        }

    def _val_ndcg(sc: np.ndarray) -> float:
        return float(np.mean([
            extended_rank_metrics(fast_rank_subset_artist_capped(sc[i], val_pools[i], arts, top_k=20, max_per_artist=2), val_targets[i])["ndcg@20"]
            for i in range(len(val_users))
        ]))

    def _eval_p6(name: str, sc_d: dict[str, np.ndarray], enforce_depth: bool = False) -> dict[str, Any]:
        pl = CallableRankerPlugin(name, lambda c: c["base_scores"])
        ctx = {
            "arts": arts,
            "eval_users": eval_users,
            "plays_p6": plays_p6,
            "lt_mask": lt_mask,
            "neutral_emb": neutral,
            "track_dom_genre": track_dom_genre,
            "held_r6": held_r6_arr,
            "base_scores": sc_d["cold"],
            "r6_eval_ctx": {"base_scores": sc_d["r6"]},
        }
        res_c2 = eval_bench_p6(pl, ctx, cap=2, n_boot=n_boot, enforce_depth_gate=enforce_depth)
        bits = compute_disjoint_bits_per_play(sc_d["val"], val_pools, val_targets, sc_d["cold"], test_pools, test_targets, pop_prior=pop_p6)
        cold_m = float(res_c2["cold_ndcg@20"]["mean"]) if isinstance(res_c2["cold_ndcg@20"], dict) else float(res_c2["cold_ndcg@20"])
        r6_m = float(res_c2["r6_ndcg@20"]["mean"]) if isinstance(res_c2["r6_ndcg@20"], dict) else float(res_c2["r6_ndcg@20"])
        auc_m = float(res_c2["roc_auc"]["mean"]) if isinstance(res_c2["roc_auc"], dict) else float(res_c2["roc_auc"])
        return {
            "val_ndcg@20": _val_ndcg(sc_d["val"]),
            "cold_cap2": cold_m,
            "r6_cap2": r6_m,
            "roc_auc": auc_m,
            "bpp": float(bits["bits_per_play"]),
            "non_ascii": _compute_cohort_metrics(sc_d["cold"], test_pools, test_targets, non_ascii_mask),
            "low_vocal_fp": _compute_low_vocal_fp_rate(sc_d["cold"], test_pools, test_targets, low_vocal_mask),
        }

    # --- 1. Pure-Audio (0%-CF) ---
    pa_base_specs = _make_pure_audio_rich_specs(views, clap2_l_weight=0.10)
    sc_pa_base = _score_pa(pa_base_specs)
    pa_results: dict[str, Any] = {"622b_PA_base": _eval_p6("622b_PA_base", sc_pa_base)}
    log.info(
        "bench_p6 PA base: cold=%.5f r6=%.5f auc=%.5f bpp=%.4f low_voc_fp=%.4f",
        pa_results["622b_PA_base"]["cold_cap2"], pa_results["622b_PA_base"]["r6_cap2"],
        pa_results["622b_PA_base"]["roc_auc"], pa_results["622b_PA_base"]["bpp"],
        pa_results["622b_PA_base"]["low_vocal_fp"]["low_vocal_fp_rate"],
    )

    sc_solo_orth_p6 = _score_pa([UnifiedViewSpec("vocal_orth", v_views["vocal_orth"]["emb"], v_views["vocal_orth"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0)])
    sc_solo_orth_p6_r6 = _score_pa([UnifiedViewSpec("vocal_orth_r6", v_views_r6["vocal_orth"]["emb"], v_views_r6["vocal_orth"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0)])
    sc_solo_orth_p6["r6"] = sc_solo_orth_p6_r6["r6"]

    for label, vk, wv in [
        ("native_vocal_orth_ungated_w015", "vocal_orth", 0.15),
        ("native_vocal_orth_gated_sqrt_w015", "vocal_orth_gated_sqrt", 0.15),
        ("native_vocal_orth_gated_p1_w015", "vocal_orth_gated_p1", 0.15),
        ("native_vocal_orth_gated_sq_w015", "vocal_orth_gated_sq", 0.15),
        ("native_noise_vocal_w015", "noise_vocal", 0.15),
    ]:
        gate_vec = v_views[vk].get("gate")
        if gate_vec is not None:
            sc_n = {
                sk: blend_base_with_vocal_view(sc_pa_base[sk], sc_solo_orth_p6[sk], wv, gate=gate_vec)
                for sk in ("val", "cold", "r6")
            }
        else:
            sp_n = _add_native_vocal_spec(pa_base_specs, vk, v_views[vk]["emb"], v_views[vk]["rhub"], wv, audio_only_rescale=False)
            sc_n = _score_pa(sp_n)
            sp_nr = _add_native_vocal_spec(pa_base_specs, vk, v_views_r6[vk]["emb"], v_views_r6[vk]["rhub"], wv, audio_only_rescale=False)
            sc_n["r6"] = _score_pa(sp_nr)["r6"]
        r_n = _eval_p6(label, sc_n)
        pa_results[label] = r_n
        log.info(
            "bench_p6 PA %s: cold=%.5f (%+.5f) r6=%.5f auc=%.5f bpp=%.4f non_ascii_ndcg=%.5f low_voc_fp=%.4f",
            label, r_n["cold_cap2"], r_n["cold_cap2"] - pa_results["622b_PA_base"]["cold_cap2"],
            r_n["r6_cap2"], r_n["roc_auc"], r_n["bpp"],
            r_n["non_ascii"]["ndcg@20"], r_n["low_vocal_fp"]["low_vocal_fp_rate"],
        )

    sc_solo_noise = _score_pa([UnifiedViewSpec("noise_vocal", v_views["noise_vocal"]["emb"], v_views["noise_vocal"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0)])
    pa_results["solo_noise_vocal"] = _eval_p6("solo_noise_vocal", sc_solo_noise)

    gate_candidates = [
        ("vocal_orth_gated_sqrt", pa_results["native_vocal_orth_gated_sqrt_w015"]["val_ndcg@20"]),
        ("vocal_orth_gated_p1", pa_results["native_vocal_orth_gated_p1_w015"]["val_ndcg@20"]),
        ("vocal_orth_gated_sq", pa_results["native_vocal_orth_gated_sq_w015"]["val_ndcg@20"]),
    ]
    best_gate_key = max(gate_candidates, key=lambda kv: kv[1])[0]
    log.info("bench_p6 val-selected best vocal-gated embedding: %s", best_gate_key)

    # --- 2. Load cached #622b inductive CF bundle ---
    cf_npz_p = cf_cache_dir / f"p6_ind_cf_wave2_s{seed}_c2l_cfenc.npz"
    assert cf_npz_p.exists(), f"Missing cached #622b p6 CF bundle: {cf_npz_p}"
    with np.load(cf_npz_p, allow_pickle=False) as dcf:
        cf_bundle = {k: np.asarray(dcf[k], dtype=np.float32) for k in (
            "cf_main_s", "r_cf_main_s", "cf_main_m", "r_cf_main_m",
            "cf_r6_s", "r_cf_r6_s", "cf_r6_m", "r_cf_r6_m",
            "cf_oof_s", "r_cf_oof_s", "cf_oof_m", "r_cf_oof_m",
        )}

    base_audio_keys = ("mu_s", "mu_m", "mert_s", "clap2_s", "clap2_l_s", "cf_enc_s")
    prec_m = {k: fit_debiased_taste_precision(views[k], train_w2_npz, max_users=25000, seed=seed) for k in base_audio_keys}
    prec_m["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_main_s"], train_w2_npz, max_users=25000, seed=seed)
    prec_m["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_main_m"], train_w2_npz, max_users=25000, seed=seed)
    prec_r = {k: fit_debiased_taste_precision(views[k], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10) for k in base_audio_keys}
    prec_r["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_r6_s"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10)
    prec_r["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_r6_m"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10)
    prec_oof = {**prec_r}
    prec_oof["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_oof_s"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 20)
    prec_oof["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_oof_m"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 20)

    bg_m = {k: compute_exposure_background_gram(views[k], pop_p6, eta=0.45) for k in base_audio_keys}
    bg_m["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_main_s"], pop_p6, eta=0.45)
    bg_m["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_main_m"], pop_p6, eta=0.45)
    bg_r = {k: compute_exposure_background_gram(views[k], pop_p6, eta=0.45, allow_mask=allow_r6) for k in base_audio_keys}
    bg_r["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_r6_s"], pop_p6, eta=0.45, allow_mask=allow_r6)
    bg_r["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_r6_m"], pop_p6, eta=0.45, allow_mask=allow_r6)
    bg_oof = {**bg_r}
    bg_oof["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_oof_s"], pop_p6, eta=0.45, allow_mask=allow_r6)
    bg_oof["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_oof_m"], pop_p6, eta=0.45, allow_mask=allow_r6)

    maxsim_alpha = 0.10
    specs_m_base = make_stage1_specs_with_optional_heads(
        cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"],
        views, prec_m, bg_m, clap2_l_weight=0.10, cf_enc_weight=0.12,
    )
    specs_r_base = make_stage1_specs_with_optional_heads(
        cf_bundle["cf_r6_s"], cf_bundle["r_cf_r6_s"], cf_bundle["cf_r6_m"], cf_bundle["r_cf_r6_m"],
        views, prec_r, bg_r, clap2_l_weight=0.10, cf_enc_weight=0.12,
    )
    u_m_base = EigenRhythmUnifiedV3(specs_m_base, cfg_p6, device=device, precomputed_loo_cache=dict(loo_cache), precomputed_loo_rhub_cache=dict(loo_rhub_cache))
    u_r_base = EigenRhythmUnifiedV3(specs_r_base, cfg_p6, device=device, precomputed_loo_cache=dict(loo_cache), precomputed_loo_rhub_cache=dict(loo_rhub_cache))

    s1_vc_tr, s1_vc_ar, w_s1_vc = u_m_base.score_components(val_c_items, arts, compute_artist_coherence=True, return_W_dict=True)
    s1_vr_tr, s1_vr_ar, w_s1_vr = u_r_base.score_components(val_r_items, arts, compute_artist_coherence=True, return_W_dict=True)
    s1_c_tr, s1_c_ar, w_s1_c = u_m_base.score_components(c_items, arts, compute_artist_coherence=True, return_W_dict=True)
    s1_r_tr, s1_r_ar, w_s1_r = u_r_base.score_components(r_items, arts, compute_artist_coherence=True, return_W_dict=True)

    s1_base = {
        "val": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_vc_tr, s1_vc_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, val_c_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_p6, include_clap2_l=True, device=device),
        "val_r6": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_vr_tr, s1_vr_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, val_r_items, arts, precs=prec_r, bg_grams=bg_r, v3_cfg=cfg_p6, include_clap2_l=True, device=device),
        "cold": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_c_tr, s1_c_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, c_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_p6, include_clap2_l=True, device=device),
        "r6": (1.0 - maxsim_alpha) * zscore_rows(combine_track_and_artist_coherence(s1_r_tr, s1_r_ar, arts, beta=0.35, tau=2.0, variance_preserve=True))
        + maxsim_alpha * score_3chunk_maxsim_stage1(views, r_items, arts, precs=prec_r, bg_grams=bg_r, v3_cfg=cfg_p6, include_clap2_l=True, device=device),
    }
    s1_results: dict[str, Any] = {"622b_S1_base": _eval_p6("622b_S1_base", s1_base, enforce_depth=True)}
    log.info(
        "bench_p6 S1 base: cold=%.5f r6=%.5f auc=%.5f bpp=%.4f low_voc_fp=%.4f",
        s1_results["622b_S1_base"]["cold_cap2"], s1_results["622b_S1_base"]["r6_cap2"],
        s1_results["622b_S1_base"]["roc_auc"], s1_results["622b_S1_base"]["bpp"],
        s1_results["622b_S1_base"]["low_vocal_fp"]["low_vocal_fp_rate"],
    )

    # Pre-build base Stage-2 training/val/eval tensors ONCE
    top_k = 500
    tr_users_all, tr_ids_all = sample_disjoint_external_users(
        train_w2_npz, arts, n_users=6000, exclude_local_user_ids=val_local_set, seed=seed + 2027
    )
    assert set(train_orig_ids[tr_ids_all].tolist()).isdisjoint(set(eval_orig_ids.tolist()))
    assert set(train_orig_ids[tr_ids_all].tolist()).isdisjoint(set(val_orig_ids.tolist()))
    n_half = len(tr_users_all) // 2
    tr_users_r, _ = sample_disjoint_external_users(
        train_w2_npz, arts, n_users=4500, exclude_local_user_ids=val_local_set, exclude_track_ids=held_r6_set, seed=seed + 3037
    )

    views_main = {**views, "cf_s": cf_bundle["cf_main_s"], "r_cf_s": cf_bundle["r_cf_main_s"], "cf_m": cf_bundle["cf_main_m"], "r_cf_m": cf_bundle["r_cf_main_m"]}
    views_r6 = {**views, "cf_s": cf_bundle["cf_r6_s"], "r_cf_s": cf_bundle["r_cf_r6_s"], "cf_m": cf_bundle["cf_r6_m"], "r_cf_m": cf_bundle["r_cf_r6_m"]}
    views_oof = {**views, "cf_s": cf_bundle["cf_oof_s"], "r_cf_s": cf_bundle["r_cf_oof_s"], "cf_m": cf_bundle["cf_oof_m"], "r_cf_m": cf_bundle["r_cf_oof_m"]}
    aux_main = _compute_stage2_catalog_aux(views_main, arts, device=device)
    aux_r6 = _compute_stage2_catalog_aux(views_r6, arts, audio_aux=aux_main, device=device)
    aux_oof = _compute_stage2_catalog_aux(views_oof, arts, audio_aux=aux_main, device=device)

    X_tr1, Y_tr1, C_tr1, A_tr1, PA_tr1, it_tr1 = _build_p6_stage2_chunked_clean(
        tr_users_all[:n_half], views_oof, prec_oof, bg_oof, arts, cfg_p6, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, exclude_track_ids=held_r6_set, device=device, catalog_aux=aux_oof, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )
    X_tr2, Y_tr2, C_tr2, A_tr2, PA_tr2, it_tr2 = _build_p6_stage2_chunked_clean(
        tr_users_all[n_half:], views_main, prec_m, bg_m, arts, cfg_p6, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, device=device, catalog_aux=aux_main, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )
    X_tr_c_base = np.concatenate([X_tr1, X_tr2], axis=0)
    Y_tr_c_base = np.concatenate([Y_tr1, Y_tr2], axis=0)
    C_tr_c_base = np.concatenate([C_tr1, C_tr2], axis=0)
    A_tr_c_base = np.concatenate([A_tr1, A_tr2], axis=0)
    PA_tr_c_base = np.concatenate([PA_tr1, PA_tr2], axis=0)
    it_tr_c_base = it_tr1 + it_tr2
    del X_tr1, Y_tr1, C_tr1, A_tr1, PA_tr1, X_tr2, Y_tr2, C_tr2, A_tr2, PA_tr2
    gc.collect()

    X_tr_r_base, Y_tr_r_base, C_tr_r_base, A_tr_r_base, PA_tr_r_base, it_tr_r_base = _build_p6_stage2_chunked_clean(
        tr_users_r, views_oof, prec_oof, bg_oof, arts, cfg_p6, top_k=top_k, maxsim_alpha=maxsim_alpha, clap2_l_weight=0.10, cf_enc_weight=0.12, exclude_track_ids=held_r6_set, device=device, catalog_aux=aux_oof, audio_loo_cache=loo_cache, audio_loo_rhub_cache=loo_rhub_cache
    )

    def _cands(u_list: list[dict[str, Any]], sc: np.ndarray, sr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cc, rc = [], []
        for ui, u in enumerate(u_list):
            seen = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
            cc.append(fast_rank_subset(sc[ui], np.where(~np.isin(arts, seen))[0], top_k=top_k))
            rc.append(fast_rank_subset(sr[ui], held_r6_arr, top_k=top_k))
        return np.asarray(cc, dtype=np.int64), np.asarray(rc, dtype=np.int64)

    v_cc, v_rc = _cands(val_users, s1_base["val"], s1_base["val_r6"])
    e_cc, e_rc = _cands(eval_users, s1_base["cold"], s1_base["r6"])

    def _pick_w5(wd: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
        p5 = {k: wd[k] for k in ("cf_s", "cf_m", "mu_s", "mert_s", "clap2_s") if k in wd}
        return p5 if len(p5) == 5 else None

    X_vc_base, A_vc_base, _ = _build_eval_stage2_feats(val_c_items, v_cc, s1_base["val"], views_main, prec_m, bg_m, arts, cfg_p6, device=device, precomputed_W=_pick_w5(w_s1_vc), catalog_aux=aux_main)
    X_vr_base, A_vr_base, _ = _build_eval_stage2_feats(val_r_items, v_rc, s1_base["val_r6"], views_r6, prec_r, bg_r, arts, cfg_p6, device=device, precomputed_W=_pick_w5(w_s1_vr), catalog_aux=aux_r6)
    X_ec_base, A_ec_base, _ = _build_eval_stage2_feats(c_items, e_cc, s1_base["cold"], views_main, prec_m, bg_m, arts, cfg_p6, device=device, precomputed_W=_pick_w5(w_s1_c), catalog_aux=aux_main)
    X_er_base, A_er_base, _ = _build_eval_stage2_feats(r_items, e_rc, s1_base["r6"], views_r6, prec_r, bg_r, arts, cfg_p6, device=device, precomputed_W=_pick_w5(w_s1_r), catalog_aux=aux_r6)

    y_vc = np.zeros((len(val_users), top_k), dtype=np.float32)
    y_vr = np.zeros((len(val_users), top_k), dtype=np.float32)
    for ui, u in enumerate(val_users):
        y_vc[ui] = np.isin(v_cc[ui], list(u["c_test_tracks"])).astype(np.float32)
        y_vr[ui] = np.isin(v_rc[ui], list(u["r6_test_tracks"])).astype(np.float32)

    embs_c_pfn = {"cf": cf_bundle["cf_main_s"], "mu": views["mu_s"], "c2": views["clap2_s"], "mert": views["mert_s"]}
    embs_r_pfn = {"cf": cf_bundle["cf_r6_s"], "mu": views["mu_s"], "c2": views["clap2_s"], "mert": views["mert_s"]}
    embs_oof_pfn = {"cf": cf_bundle["cf_oof_s"], "mu": views["mu_s"], "c2": views["clap2_s"], "mert": views["mert_s"]}

    def _make_pfn_extra(items: list[tuple[np.ndarray, np.ndarray]], cands: np.ndarray, embs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        hi, hw, hm = _pack_user_histories(items, max_len=32)
        ps = build_pair_sims_coord_free(cands, hi, hw, hm, embs, device=device)
        return {"pair_sims": ps, "u_hist_mask": hm}

    ex_tr_c = _make_pfn_extra(it_tr_c_base, C_tr_c_base, embs_c_pfn)
    ex_vc = _make_pfn_extra(val_c_items, v_cc, embs_c_pfn)
    ex_ec = _make_pfn_extra(c_items, e_cc, embs_c_pfn)
    ex_tr_r = _make_pfn_extra(it_tr_r_base, C_tr_r_base, embs_oof_pfn)
    ex_vr = _make_pfn_extra(val_r_items, v_rc, embs_r_pfn)
    ex_er = _make_pfn_extra(r_items, e_rc, embs_r_pfn)

    g_clip = np.clip(voc_act, 0.0, 1.0).astype(np.float32)
    s2_results: dict[str, Any] = {}

    for reg_tag, vk in [
        ("vocal_orth_ungated", "vocal_orth"),
        (f"vocal_orth_gated_{best_gate_key.split('_')[-1]}", best_gate_key),
        ("noise_mutant", "noise_vocal"),
    ]:
        log.info("=== bench_p6 S1 + Stage-2 W2A regime: %s (%s) ===", reg_tag, vk)
        emb_v = v_views[vk]["emb"]
        rhub_v = v_views[vk]["rhub"]
        emb_vr = v_views_r6[vk]["emb"]
        rhub_vr = v_views_r6[vk]["rhub"]
        gate_v = v_views[vk].get("gate")
        pm_v = fit_debiased_taste_precision(emb_v, train_w2_npz, max_users=25000, seed=seed)
        pr_v = fit_debiased_taste_precision(emb_vr, train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10)
        bm_v = compute_exposure_background_gram(emb_v, pop_p6, eta=0.45)
        br_v = compute_exposure_background_gram(emb_vr, pop_p6, eta=0.45, allow_mask=allow_r6)

        um_v = EigenRhythmUnifiedV3(
            [UnifiedViewSpec(vk, emb_v, rhub_v, w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm_v, bg_gram=bm_v)],
            cfg_p6, device=device,
        )
        ur_v = EigenRhythmUnifiedV3(
            [UnifiedViewSpec(vk, emb_vr, rhub_vr, w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pr_v, bg_gram=br_v)],
            cfg_p6, device=device,
        )

        def _sc_v(u_obj: EigenRhythmUnifiedV3, items_l: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
            raw_s = combine_track_and_artist_coherence(
                *u_obj.score_components(items_l, arts, compute_artist_coherence=True),
                arts,
                beta=0.35,
                tau=2.0,
                variance_preserve=True,
            )
            if gate_v is not None:
                return apply_vocal_score_gate(raw_s, gate_v)
            return zscore_rows(raw_s).astype(np.float32)

        def _sc_v_chunked(u_obj: EigenRhythmUnifiedV3, items_l: list[tuple[np.ndarray, np.ndarray]], chunk: int = 800) -> np.ndarray:
            return np.concatenate([_sc_v(u_obj, items_l[i0 : i0 + chunk]) for i0 in range(0, len(items_l), chunk)], axis=0)

        sv_vc = _sc_v(um_v, val_c_items)
        sv_vr = _sc_v(ur_v, val_r_items)
        sv_ec = _sc_v(um_v, c_items)
        sv_er = _sc_v(ur_v, r_items)

        best_wv, best_vn = 0.0, -1.0
        for wv in [0.0, 0.04, 0.07, 0.10, 0.14, 0.18]:
            vn = _val_ndcg((1.0 - wv) * s1_base["val"] + wv * sv_vc)
            if vn > best_vn:
                best_vn, best_wv = vn, wv

        s1_new = {
            "val": ((1.0 - best_wv) * s1_base["val"] + best_wv * sv_vc).astype(np.float32),
            "val_r6": ((1.0 - best_wv) * s1_base["val_r6"] + best_wv * sv_vr).astype(np.float32),
            "cold": ((1.0 - best_wv) * s1_base["cold"] + best_wv * sv_ec).astype(np.float32),
            "r6": ((1.0 - best_wv) * s1_base["r6"] + best_wv * sv_er).astype(np.float32),
        }
        r_s1 = _eval_p6(f"622b_S1_{reg_tag}", s1_new, enforce_depth=True)
        r_s1["val_tuned_w_vocal"] = best_wv
        s1_results[f"622b_S1_{reg_tag}"] = r_s1
        log.info(
            "bench_p6 S1 %s (w=%.2f): cold=%.5f (%+.5f) r6=%.5f auc=%.5f bpp=%.4f low_voc_fp=%.4f",
            reg_tag, best_wv, r_s1["cold_cap2"], r_s1["cold_cap2"] - s1_results["622b_S1_base"]["cold_cap2"],
            r_s1["r6_cap2"], r_s1["roc_auc"], r_s1["bpp"], r_s1["low_vocal_fp"]["low_vocal_fp_rate"],
        )

        sv_tr_c = _sc_v_chunked(um_v, it_tr_c_base)
        sv_tr_r = _sc_v_chunked(ur_v, it_tr_r_base)

        g_use_p6 = (
            np.random.default_rng(seed + 4242).uniform(0.0, 1.0, size=g_clip.shape).astype(np.float32)
            if reg_tag == "noise_mutant"
            else g_clip
        )
        X_tr_c = _append_vocal_stage2_features(X_tr_c_base, C_tr_c_base, sv_tr_c, it_tr_c_base, g_use_p6)
        X_tr_r = _append_vocal_stage2_features(X_tr_r_base, C_tr_r_base, sv_tr_r, it_tr_r_base, g_use_p6)
        X_vc = _append_vocal_stage2_features(X_vc_base, v_cc, sv_vc, val_c_items, g_use_p6)
        X_vr = _append_vocal_stage2_features(X_vr_base, v_rc, sv_vr, val_r_items, g_use_p6)
        X_ec = _append_vocal_stage2_features(X_ec_base, e_cc, sv_ec, c_items, g_use_p6)
        X_er = _append_vocal_stage2_features(X_er_base, e_rc, sv_er, r_items, g_use_p6)

        drop_cols = _strip_depth_correlated_cols(X_tr_c, C_tr_c_base, arts, (X_tr_r, X_vc, X_vr, X_ec, X_er), max_abs_corr=0.25)
        f_dim = int(X_tr_c.shape[-1])

        strm_c, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=True),
            X_tr_c, Y_tr_c_base, A_tr_c_base, pure_aud_tr=PA_tr_c_base, X_val=X_vc, y_val=y_vc, cand_arts_val=A_vc_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed, device=device,
        )
        whale_c, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_tr_c, Y_tr_c_base, A_tr_c_base, pure_aud_tr=PA_tr_c_base, X_val=X_vc, y_val=y_vc, cand_arts_val=A_vc_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 1, device=device,
        )
        pfn_c, _ = train_stage2_ranker(
            MiniTastePFNRanker(f_dim, pair_dim=5, d_model=32, n_heads=4, hidden_dim=64, dropout=0.20),
            X_tr_c, Y_tr_c_base, A_tr_c_base, pure_aud_tr=PA_tr_c_base, extra_tr=ex_tr_c,
            X_val=X_vc, y_val=y_vc, cand_arts_val=A_vc_base, extra_val=ex_vc,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 2, device=device,
        )
        X_gate_c = X_tr_c[:32].copy()
        A_gate_c = A_tr_c_base[:32].copy()

        strm_r, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=True),
            X_tr_r, Y_tr_r_base, A_tr_r_base, pure_aud_tr=PA_tr_r_base, X_val=X_vr, y_val=y_vr, cand_arts_val=A_vr_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 10, device=device,
        )
        whale_r, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_tr_r, Y_tr_r_base, A_tr_r_base, pure_aud_tr=PA_tr_r_base, X_val=X_vr, y_val=y_vr, cand_arts_val=A_vr_base,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 11, device=device,
        )
        pfn_r, _ = train_stage2_ranker(
            MiniTastePFNRanker(f_dim, pair_dim=5, d_model=32, n_heads=4, hidden_dim=64, dropout=0.20),
            X_tr_r, Y_tr_r_base, A_tr_r_base, pure_aud_tr=PA_tr_r_base, extra_tr=ex_tr_r,
            X_val=X_vr, y_val=y_vr, cand_arts_val=A_vr_base, extra_val=ex_vr,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 12, device=device,
        )

        vc_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_c, X_vc, cand_arts=A_vc_base, device=device),
            "mini_whale": predict_stage2_ranker(whale_c, X_vc, cand_arts=A_vc_base, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_c, X_vc, cand_arts=A_vc_base, extra=ex_vc, device=device),
        }
        vr_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_r, X_vr, cand_arts=A_vr_base, device=device),
            "mini_whale": predict_stage2_ranker(whale_r, X_vr, cand_arts=A_vr_base, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_r, X_vr, cand_arts=A_vr_base, extra=ex_vr, device=device),
        }
        ec_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_c, X_ec, cand_arts=A_ec_base, device=device),
            "mini_whale": predict_stage2_ranker(whale_c, X_ec, cand_arts=A_ec_base, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_c, X_ec, cand_arts=A_ec_base, extra=ex_ec, device=device),
        }
        er_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_r, X_er, cand_arts=A_er_base, device=device),
            "mini_whale": predict_stage2_ranker(whale_r, X_er, cand_arts=A_er_base, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_r, X_er, cand_arts=A_er_base, extra=ex_er, device=device),
        }

        val_w_c, vc_ens, _ = _grid_search_ensemble_weights(vc_preds, y_vc, A_vc_base, cap=2)
        val_w_r, vr_ens, _ = _grid_search_ensemble_weights(vr_preds, y_vr, A_vr_base, cap=2)
        ec_ens = sum(val_w_c[k] * zscore_rows(ec_preds[k]) for k in val_w_c).astype(np.float32)
        er_ens = sum(val_w_r[k] * zscore_rows(er_preds[k]) for k in val_w_r).astype(np.float32)

        alpha_c, _ = _tune_splice_alpha_internal(s1_new["val"], [v_cc[i] for i in range(len(v_cc))], vc_ens, val_users, arts, is_r6=False)
        alpha_r, _ = _tune_splice_alpha_internal(s1_new["val_r6"], [v_rc[i] for i in range(len(v_rc))], vr_ens, val_users, arts, is_r6=True, held_r6_indices=held_r6_arr)

        s2_sc = {
            "val": splice_top_k_scores(s1_new["val"], [v_cc[i] for i in range(len(v_cc))], vc_ens, alpha=alpha_c),
            "cold": splice_top_k_scores(s1_new["cold"], [e_cc[i] for i in range(len(e_cc))], ec_ens, alpha=alpha_c),
            "r6": splice_top_k_scores(s1_new["r6"], [e_rc[i] for i in range(len(e_rc))], er_ens, alpha=alpha_r),
        }
        r_s2 = _eval_p6(f"622b_S2w2_{reg_tag}", s2_sc, enforce_depth=True)

        # Hard gates 1, 2, 3, 4
        dev_g = next(strm_c.parameters()).device
        strm_c.train()
        strm_c.zero_grad(set_to_none=True)
        gp = torch.Generator(device="cpu").manual_seed(seed + 55)
        og = strm_c(torch.from_numpy(X_gate_c).to(dev_g), cand_arts=torch.from_numpy(A_gate_c).to(dev_g))
        (og * torch.randn(og.shape, generator=gp).to(dev_g)).mean().backward()

        rng_null = np.random.default_rng(seed + 777)
        null_ndcgs = []
        for _ in range(3):
            perm = rng_null.permutation(len(eval_users))
            sn = s2_sc["cold"][perm]
            null_ndcgs.append(float(np.mean([
                extended_rank_metrics(fast_rank_subset_artist_capped(sn[i], test_pools[i], arts, top_k=20, max_per_artist=2), test_targets[i])["ndcg@20"]
                for i in range(len(eval_users))
            ])))
        held_mask_r6 = np.zeros(n_tracks, dtype=bool)
        held_mask_r6[held_r6_arr] = True

        def _fit_r6_gate(emb_in: np.ndarray) -> np.ndarray:
            # Audit #5 P0-3: Audit the vocal orthogonalization pipeline directly on ~held_mask_r6
            voc_o, _ = _orthogonalize_residual(
                emb_in, X_base_concat, ridge_lam=100.0, allow_mask=~held_mask_r6
            )
            return voc_o

        p6_placebo = (
            float(s2_results["622b_S2w2_base"]["cold_cap2"])
            if "622b_S2w2_base" in s2_results
            else float(s1_results["622b_S1_base"]["cold_cap2"])
        )
        gates = run_hard_gates(
            zero_leakage={"fit_fn": _fit_r6_gate, "clean_data": v_views["vocal_raw"]["emb"], "held_mask": held_mask_r6},
            depth_variance={"scores": s2_sc["cold"], "track_artist_id": arts, "unseen_masks": test_pools, "max_ratio": 1.05},
            placebo_and_null={
                "candidate_score": float(r_s2["cold_cap2"]),
                "baseline_score": float(np.mean(null_ndcgs)),
                "placebo_score": p6_placebo,
                "null_scores": null_ndcgs,
            },
            neural_health={"model": strm_c, "max_dead_grad_frac": 0.05},
            require_all=True,
        )
        strm_c.eval()

        r_s2["val_weights_cold"] = val_w_c
        r_s2["val_weights_r6"] = val_w_r
        r_s2["alpha_c"] = float(alpha_c)
        r_s2["alpha_r"] = float(alpha_r)
        r_s2["dropped_depth_cols"] = drop_cols
        r_s2["feature_dim"] = f_dim
        r_s2["hard_gates"] = gates
        s2_results[f"622b_S2w2_{reg_tag}"] = r_s2
        log.info(
            "bench_p6 S2w2 %s: cold=%.5f r6=%.5f auc=%.5f bpp=%.4f non_ascii_ndcg=%.5f low_voc_fp=%.4f gates_ok=%s",
            reg_tag, r_s2["cold_cap2"], r_s2["r6_cap2"], r_s2["roc_auc"],
            r_s2["bpp"], r_s2["non_ascii"]["ndcg@20"], r_s2["low_vocal_fp"]["low_vocal_fp_rate"],
            gates.get("passed", False),
        )
        del X_tr_c, X_tr_r, X_vc, X_vr, X_ec, X_er
        gc.collect()

    out = {
        "suite": "bench_p6",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transductive_z_tgt_used": False,
        "final_test_touched": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rss_peak_gib": round(_rss_gib(), 3),
        "vocal_orth_r2": r2_v,
        "vocal_health": v_health,
        "best_val_gate_key": best_gate_key,
        "non_ascii_probe_auc": probe_aucs,
        "pure_audio": pa_results,
        "stage1_inductive": s1_results,
        "stage2_w2a": s2_results,
    }
    _atomic_write_json(out_dir / "bench_p6_stage2_w2a_results.json", out)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bet 1.2 Follow-up: Vocal-Activity Gating + Stage-2 W2A Eval")
    p.add_argument("--suite", required=True, choices=("ug1k", "bench_p6"))
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--ug1k-emb-npz", default=str(DEFAULT_622B_UG1K_NPZ))
    p.add_argument("--p6-emb-npz", default=str(DEFAULT_622B_P6_NPZ))
    p.add_argument("--cf-cache-dir", default=str(DEFAULT_622B_CF_CACHE_DIR))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n-boot", type=int, default=200)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.device.startswith("cuda") and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    data_root = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.suite == "ug1k":
        run_ug1k(
            data_root,
            Path(args.ug1k_emb_npz),
            Path(args.cf_cache_dir),
            out_dir / "ug1k_v_vocal_lyric.npz",
            out_dir,
            device=args.device,
            seed=args.seed,
            n_boot=args.n_boot,
        )
    else:
        run_bench_p6(
            data_root,
            Path(args.p6_emb_npz),
            Path(args.cf_cache_dir),
            out_dir / "bench_p6_v_vocal_lyric.npz",
            out_dir,
            device=args.device,
            seed=args.seed,
            n_boot=args.n_boot,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
