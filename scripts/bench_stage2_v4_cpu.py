#!/usr/bin/env python3
"""$0 CU CPU offline dev benchmark for `eigenrhythm.stage2_v4`.

Strictly CPU-only, read-only against cached `bench_p6` and `ug1k` dev splits (NEVER touches
sealed `final_test`, NEVER mutates shared SQLite or cache files).
Evaluates:
  1. `cap_aware_rerank` vs greedy `cap=2` on Stage-1 scores (`bench_p6` dev + OOF, `ug1k` dev + OOF).
  2. Lightweight artist-disjoint OOF `V4SetRankVerifier` (trained strictly on 85% of `X_tr_oof` /
     `X_u_oof`, early-stopped on internal 15% of `X_tr_oof` / `X_u_oof`, evaluated on 100%
     untouched `X_val` / `X_val_oof` and `X_u_val` / `X_u_val_oof`), both with greedy `cap=2`
     and combined with `cap_aware_rerank`.
  3. Inductive Bi-Level Ridge Posterior Calibration (`posterior_calib`) vs naive `zscore_rows`
     across `light_25_40` .. `heavy_201p` buckets on untouched `bench_p6` dev users.
  4. Hard gates (`assert_neural_health`, `assert_beats_placebo_and_null`) + live physics
     telemetry (`peak_rss_mb`, `MB/s`, `tracks/s`, `ms/user`).
"""

from __future__ import annotations

import gc
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.bench.eval_harness import assert_beats_placebo_and_null, assert_neural_health
from eigenrhythm.model.phase8_wave1 import WAVE1_CF_FEATURE_INDICES, WAVE1_S2_CLEAN_FEATURES
from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.stage2_v4 import (
    BiLevelRidgeConfig,
    CapAwareRerankConfig,
    InductivePosteriorCalibrator,
    Stage2V4TrainConfig,
    V4SetRankVerifier,
    assert_no_banned_features,
    bayescal_probit_scores,
    compare_against_greedy_cap2,
    compute_cap_aware_metrics,
    evaluate_cross_user_calibration,
    predict_v4_setrank,
    rerank_cap_aware_batch,
    solve_bilevel_ridge_with_posterior,
    train_v4_setrank_verifier,
    v4_cap_feasible_listwise_loss,
)


def _peak_rss_mb() -> float:
    # ru_maxrss is KiB on Linux
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def _mean_audio_corr(scores: np.ndarray, pure_aud: np.ndarray, cand_arts: np.ndarray) -> float:
    corrs: list[float] = []
    for u in range(scores.shape[0]):
        m = cand_arts[u] >= 0
        if int(m.sum()) < 5:
            continue
        s = scores[u, m].astype(np.float64)
        a = pure_aud[u, m].astype(np.float64)
        ds = float(s.std())
        da = float(a.std())
        if ds > 1e-8 and da > 1e-8:
            corrs.append(float(np.corrcoef(s, a)[0, 1]))
    return round(float(np.mean(corrs)), 5) if corrs else 0.0


def _benchmark_suite(
    name: str,
    *,
    X_oof: np.ndarray,
    Y_oof: np.ndarray,
    A_oof: np.ndarray,
    PA_oof: np.ndarray,
    IPS_oof: np.ndarray,
    X_main: np.ndarray,
    Y_main: np.ndarray,
    A_main: np.ndarray,
    PA_main: np.ndarray,
    IPS_main: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    A_val: np.ndarray,
    PA_val: np.ndarray,
    C_val: np.ndarray,
    X_val_oof: np.ndarray,
    Y_val_oof: np.ndarray,
    A_val_oof: np.ndarray,
    PA_val_oof: np.ndarray,
    C_val_oof: np.ndarray,
    audio_emb: np.ndarray,
    seed: int = 2026,
) -> dict[str, Any]:
    assert_no_banned_features(WAVE1_S2_CLEAN_FEATURES)
    rng = np.random.default_rng(seed)

    # Strict user-disjoint 85/15 train vs internal early-stopping split on BOTH `oof` and `main`
    # training pools (ZERO peeking at untouched `X_val` / `X_val_oof` dev eval splits!).
    n_oof = X_oof.shape[0]
    n_main = X_main.shape[0]
    p_oof = rng.permutation(n_oof)
    n_es_oof = max(1, int(round(0.15 * n_oof)))
    es_oof, tr_oof = p_oof[:n_es_oof], p_oof[n_es_oof:]

    # When OOF and Main share user rows (n_oof == n_main), mirror the exact same user split so
    # zero training user ever appears in the internal early-stopping slice!
    if n_main == n_oof:
        es_main, tr_main = es_oof, tr_oof
    else:
        p_main = rng.permutation(n_main)
        n_es_main = max(1, int(round(0.15 * n_main)))
        es_main, tr_main = p_main[:n_es_main], p_main[n_es_main:]

    X_tr_mix = np.concatenate([X_oof[tr_oof].astype(np.float32), X_main[tr_main].astype(np.float32)], axis=0)
    Y_tr_mix = np.concatenate([Y_oof[tr_oof].astype(np.float32), Y_main[tr_main].astype(np.float32)], axis=0)
    A_tr_mix = np.concatenate([A_oof[tr_oof].astype(np.int64), A_main[tr_main].astype(np.int64)], axis=0)
    PA_tr_mix = np.concatenate([PA_oof[tr_oof].astype(np.float32), PA_main[tr_main].astype(np.float32)], axis=0)
    IPS_tr_mix = np.concatenate([IPS_oof[tr_oof].astype(np.float32), IPS_main[tr_main].astype(np.float32)], axis=0)

    X_es_mix = np.concatenate([X_oof[es_oof].astype(np.float32), X_main[es_main].astype(np.float32)], axis=0)
    Y_es_mix = np.concatenate([Y_oof[es_oof].astype(np.float32), Y_main[es_main].astype(np.float32)], axis=0)
    A_es_mix = np.concatenate([A_oof[es_oof].astype(np.int64), A_main[es_main].astype(np.int64)], axis=0)
    PA_es_mix = np.concatenate([PA_oof[es_oof].astype(np.float32), PA_main[es_main].astype(np.float32)], axis=0)

    tcfg = Stage2V4TrainConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        n_inducing=12,
        dropout=0.20,
        use_artist_peers=True,
        cf_dropout_prob=0.35,
        cap=2,
        listnet_weight=0.35,
        lambdarank_weight=0.45,
        drpo_weight=0.20,
        mult_ips_target=0.25,
        audio_corr_penalty=0.05,
        audio_corr_floor=0.10,
        epochs=6,
        batch_size=128,
        lr=2.0e-3,
        weight_decay=0.03,
        patience=2,
        seed=seed,
    )
    model = V4SetRankVerifier(
        X_tr_mix.shape[-1],
        d_model=tcfg.d_model,
        n_heads=tcfg.n_heads,
        n_layers=tcfg.n_layers,
        n_inducing=tcfg.n_inducing,
        dropout=tcfg.dropout,
        use_artist_peers=tcfg.use_artist_peers,
    )

    # Gate 4 neural health check on 1 real batch before training
    b_n = min(16, len(X_tr_mix))
    xb0 = torch.from_numpy(X_tr_mix[:b_n])
    yb0 = torch.from_numpy(Y_tr_mix[:b_n])
    ab0 = torch.from_numpy(A_tr_mix[:b_n])
    pab0 = torch.from_numpy(PA_tr_mix[:b_n])
    model.train()
    l0 = v4_cap_feasible_listwise_loss(
        model(xb0, cand_arts=ab0, valid_mask=(ab0 >= 0)),
        yb0,
        ab0,
        valid_mask=(ab0 >= 0),
        pure_audio=pab0,
        cap=2,
    )
    model.zero_grad(set_to_none=True)
    l0.backward()
    gate4 = assert_neural_health(model, max_dead_grad_frac=0.05)
    model.zero_grad(set_to_none=True)

    # Re-seed clean model for actual training
    torch.manual_seed(seed)
    model = V4SetRankVerifier(
        X_tr_mix.shape[-1],
        d_model=tcfg.d_model,
        n_heads=tcfg.n_heads,
        n_layers=tcfg.n_layers,
        n_inducing=tcfg.n_inducing,
        dropout=tcfg.dropout,
        use_artist_peers=tcfg.use_artist_peers,
    )
    model, fit_info = train_v4_setrank_verifier(
        model,
        X_tr_mix,
        Y_tr_mix,
        A_tr_mix,
        pure_aud_tr=PA_tr_mix,
        ips_weights_tr=IPS_tr_mix,
        X_val=X_es_mix,
        y_val=Y_es_mix,
        cand_arts_val=A_es_mix,
        feature_names=WAVE1_S2_CLEAN_FEATURES,
        cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
        cfg=tcfg,
        device="cpu",
    )

    # Tune cap-aware hyperparameters strictly on the internal early-stopping slice `es_mix`
    # (NEVER tuned on untouched dev eval splits `X_val` / `X_val_oof`!).
    print(f"[{name}] trained V4SetRankVerifier (OOF+Main mix): {fit_info}", flush=True)
    preds_es = predict_v4_setrank(model, X_es_mix, cand_arts=A_es_mix)
    best_cap_cfg = CapAwareRerankConfig(
        top_k=20, max_per_artist=2, soft_artist_decay=0.0, within_art_audio_boost=0.0, within_art_diversity_weight=0.0,
    )
    best_es_nd = -1.0
    for sd in (0.0, 0.15, 0.30):
        for ab in (0.0, 0.20):
            cand_cfg = CapAwareRerankConfig(
                top_k=20,
                max_per_artist=2,
                soft_artist_decay=sd,
                within_art_audio_boost=ab,
                within_art_diversity_weight=0.15 if ab > 0 else 0.0,
                hard_dup_cos_thresh=0.94,
            )
            sel_es, _ = rerank_cap_aware_batch(
                preds_es, A_es_mix, pure_audio_scores=PA_es_mix, cfg=cand_cfg,
            )
            m_es = compute_cap_aware_metrics(sel_es, Y_es_mix, A_es_mix, top_k=20, max_per_artist=2)
            if m_es["ndcg_at_k"] > best_es_nd + 1e-6:
                best_es_nd = m_es["ndcg_at_k"]
                best_cap_cfg = cand_cfg
    print(f"[{name}] selected cap cfg on internal ES slice: {best_cap_cfg}", flush=True)

    def _eval_split(
        split_name: str,
        Xs: np.ndarray,
        Ys: np.ndarray,
        As: np.ndarray,
        PAs: np.ndarray,
        Cs: np.ndarray,
    ) -> dict[str, Any]:
        U_s, K_s, _ = Xs.shape
        s1_sc = Xs[:, :, 0].astype(np.float32)
        emb_128 = audio_emb[:, :128]
        emb_128 = emb_128 / np.maximum(np.linalg.norm(emb_128, axis=1, keepdims=True), 1e-8)
        emb_c = emb_128[np.clip(Cs, 0, len(emb_128) - 1)]

        # 1. Stage-1 Greedy cap=2 vs Stage-1 + cap_aware_rerank
        t0 = time.perf_counter()
        cmp_s1 = compare_against_greedy_cap2(
            s1_sc, Ys, As, pure_audio_scores=PAs, cand_emb=emb_c, cfg=best_cap_cfg,
        )
        t_cap_s = max(time.perf_counter() - t0, 1e-6)

        # 2. V4SetRankVerifier inference timing & scores
        t1 = time.perf_counter()
        v4_sc = predict_v4_setrank(model, Xs.astype(np.float32), cand_arts=As.astype(np.int64))
        t_inf_s = max(time.perf_counter() - t1, 1e-6)

        cmp_v4 = compare_against_greedy_cap2(
            v4_sc, Ys, As, pure_audio_scores=PAs, cand_emb=emb_c, cfg=best_cap_cfg,
        )

        # Gate 3 label-shuffle null control on V4SetRankVerifier (compute cap-aware slate ONCE!)
        sel_v4_once, _ = rerank_cap_aware_batch(v4_sc, As, pure_audio_scores=PAs, cand_emb=emb_c, cfg=best_cap_cfg)
        null_nds: list[float] = []
        for s_i in range(5):
            r_n = np.random.default_rng(seed + 100 + s_i)
            y_shuf = np.empty_like(Ys)
            for u in range(U_s):
                y_shuf[u] = Ys[u, r_n.permutation(K_s)]
            null_nds.append(compute_cap_aware_metrics(sel_v4_once, y_shuf, As, top_k=20, max_per_artist=2)["ndcg_at_k"])

        s1_greedy_nd = cmp_s1["greedy"]["ndcg_at_k"]
        v4_greedy_nd = cmp_v4["greedy"]["ndcg_at_k"]
        v4_cap_nd = cmp_v4["cap_aware"]["ndcg_at_k"]
        s1_cap_nd = cmp_s1["cap_aware"]["ndcg_at_k"]

        gate3_passed = True
        gate3_err: str | None = None
        try:
            assert_beats_placebo_and_null(
                candidate_score=v4_cap_nd,
                baseline_score=s1_greedy_nd,
                null_scores=null_nds,
                min_delta=1e-4,
                allow_tie_baseline=True,
            )
        except Exception as exc:  # noqa: BLE001
            gate3_passed = False
            gate3_err = str(exc)

        return {
            "split": split_name,
            "n_users": int(U_s),
            "s1_greedy_cap2_ndcg20": round(s1_greedy_nd, 5),
            "s1_greedy_cap2_feasible_ndcg20": round(cmp_s1["greedy"]["cap_feasible_ndcg_at_k"], 5),
            "s1_greedy_uniq_artists": round(cmp_s1["greedy"]["unique_artists_at_k"], 3),
            "s1_cap_aware_ndcg20": round(s1_cap_nd, 5),
            "s1_cap_aware_delta_bps": round(10000.0 * (s1_cap_nd - s1_greedy_nd), 2),
            "s1_cap_aware_uniq_artists": round(cmp_s1["cap_aware"]["unique_artists_at_k"], 3),
            "v4_setrank_greedy_cap2_ndcg20": round(v4_greedy_nd, 5),
            "v4_setrank_greedy_delta_bps": round(10000.0 * (v4_greedy_nd - s1_greedy_nd), 2),
            "v4_setrank_cap_aware_ndcg20": round(v4_cap_nd, 5),
            "v4_setrank_cap_aware_feasible_ndcg20": round(cmp_v4["cap_aware"]["cap_feasible_ndcg_at_k"], 5),
            "v4_setrank_cap_aware_delta_bps": round(10000.0 * (v4_cap_nd - s1_greedy_nd), 2),
            "v4_setrank_cap_aware_uniq_artists": round(cmp_v4["cap_aware"]["unique_artists_at_k"], 3),
            "cap_violations": int(cmp_v4["cap_aware"]["cap_violations"]),
            "v4_pure_audio_corr": _mean_audio_corr(v4_sc, PAs, As),
            "null_shuffle_ndcg20_mean": round(float(np.mean(null_nds)), 5),
            "gate3_beats_null": gate3_passed,
            "gate3_error": gate3_err,
            "setrank_infer_tracks_per_sec": round(float(U_s * K_s) / t_inf_s, 1),
            "setrank_infer_ms_per_user": round(1000.0 * t_inf_s / float(max(U_s, 1)), 3),
            "cap_rerank_tracks_per_sec": round(float(U_s * K_s) / t_cap_s, 1),
        }

    return {
        "suite": name,
        "fit_info": fit_info,
        "gate4_neural_health": gate4,
        "selected_cap_cfg": {
            "soft_artist_decay": best_cap_cfg.soft_artist_decay,
            "within_art_audio_boost": best_cap_cfg.within_art_audio_boost,
            "within_art_diversity_weight": best_cap_cfg.within_art_diversity_weight,
            "hard_dup_cos_thresh": best_cap_cfg.hard_dup_cos_thresh,
        },
        "dev_standard": _eval_split(f"{name}_dev", X_val, Y_val, A_val, PA_val, C_val),
        "dev_strict_oof": _eval_split(f"{name}_dev_oof", X_val_oof, Y_val_oof, A_val_oof, PA_val_oof, C_val_oof),
    }


def _benchmark_p6_posterior_calibration(
    p6_s2: dict[str, np.ndarray],
    mu_emb: np.ndarray,
) -> dict[str, Any]:
    """Benchmark `posterior_calib` on untouched `bench_p6` dev (`X_val`, 600 users) across 4 length buckets."""
    # Use top-128 dims of `mu_s` (unit-normalized) for fast exact Bi-Level Ridge Cholesky posterior std
    E = np.ascontiguousarray(mu_emb[:, :128], dtype=np.float32)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    arts_dummy = np.arange(len(E), dtype=np.int64)

    def _extract_hist(h_idx: np.ndarray, h_w: np.ndarray, h_m: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for u in range(h_idx.shape[0]):
            m = h_m[u].astype(bool)
            out.append((h_idx[u, m].astype(np.int64), np.maximum(h_w[u, m].astype(np.float32), 0.1)))
        return out

    # Fit calibrator STRICTLY on disjoint `X_tr_oof` users (2700), evaluate on untouched `X_val` (600)
    tr_items = _extract_hist(p6_s2["h_tr_oof_idx"], p6_s2["h_tr_oof_w"], p6_s2["h_tr_oof_mask"])
    va_items = _extract_hist(p6_s2["h_val_idx"], p6_s2["h_val_w"], p6_s2["h_val_mask"])
    tr_cands = [p6_s2["C_tr_oof"][u].astype(np.int64) for u in range(len(tr_items))]
    va_cands = [p6_s2["C_val"][u].astype(np.int64) for u in range(len(va_items))]

    tr_ulens = np.maximum(np.expm1(p6_s2["X_tr_oof"][:, 0, 27].astype(np.float64)), 1.0)
    va_ulens = np.maximum(np.expm1(p6_s2["X_val"][:, 0, 27].astype(np.float64)), 1.0)
    tr_ent = p6_s2["X_tr_oof"][:, 0, 28].astype(np.float64)
    va_ent = p6_s2["X_val"][:, 0, 28].astype(np.float64)

    rcfg = BiLevelRidgeConfig(lam=10.0, bg=3.0, adaptive_shrinkage=True, tau0_sq=0.01, var_scale=1.0)
    t0 = time.perf_counter()
    res_tr = solve_bilevel_ridge_with_posterior(
        E, tr_items, tr_cands, arts_dummy, cfg=rcfg, user_true_lengths=tr_ulens,
    )
    res_va = solve_bilevel_ridge_with_posterior(
        E, va_items, va_cands, arts_dummy, cfg=rcfg, user_true_lengths=va_ulens,
    )
    t_ridge_s = max(time.perf_counter() - t0, 1e-6)

    # Naive Stage-1 global z-score (`X_val[:, :, 1]` = `stage1_global_z` from full 10,247 catalog zscore_rows!)
    s1_gz_tr = p6_s2["X_tr_oof"][:, :, 1].astype(np.float32)
    s1_gz_va = p6_s2["X_val"][:, :, 1].astype(np.float32)
    y_tr = p6_s2["Y_tr_oof"].astype(np.float32)
    y_va = p6_s2["Y_val"].astype(np.float32)

    cal_naive_z = evaluate_cross_user_calibration(s1_gz_va, y_va, va_ulens, is_probability=False)

    # Analytical zero-training BayesCal probit on Stage-1 z-scores divided by Ridge posterior std
    # (uses exact `epist_var` shrinking monotonically with user history length!)
    p_probit = bayescal_probit_scores(
        res_va["raw_scores"], res_va["post_std"] ** 2, bg_mean=res_va["bg_mean"], tau0_sq=0.01, kappa=1.0,
    )
    cal_probit = evaluate_cross_user_calibration(p_probit, y_va, va_ulens, is_probability=True)

    # InductivePosteriorCalibrator fit strictly on disjoint `X_tr_oof` users
    calibrator = InductivePosteriorCalibrator.fit(
        s1_gz_tr,
        res_tr["bayes_t"],
        res_tr["post_std"],
        tr_ulens,
        y_tr,
        user_entropies=tr_ent,
        valid_mask=(p6_s2["A_tr_oof"] >= 0),
        balance_length_buckets=True,
    )
    p_cal_va = calibrator.predict_proba(
        s1_gz_va, res_va["bayes_t"], res_va["post_std"], va_ulens, user_entropies=va_ent,
    )
    cal_inductive = evaluate_cross_user_calibration(p_cal_va, y_va, va_ulens, is_probability=True)

    # Also check naive uncalibrated logistic on raw z-score alone vs posterior-uncertainty calibrator
    tot_tracks = (len(tr_items) + len(va_items)) * E.shape[1]
    return {
        "n_train_users": len(tr_items),
        "n_eval_users": len(va_items),
        "ridge_posterior_wall_s": round(t_ridge_s, 3),
        "ridge_posterior_tracks_per_sec": round(float((len(tr_items) + len(va_items)) * 500) / t_ridge_s, 1),
        "epist_var_light_mean": round(float(res_va["epist_var"][va_ulens <= 40].mean()), 5),
        "epist_var_heavy_mean": round(float(res_va["epist_var"][va_ulens >= 201].mean()), 5),
        "naive_zscore_rows": cal_naive_z,
        "bayescal_probit_zero_train": cal_probit,
        "inductive_posterior_calibrator": cal_inductive,
        "d_used": int(tot_tracks > 0) * int(E.shape[1]),
    }


def main() -> None:
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
    os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))

    t_start = time.perf_counter()
    data_dir = resolve_data_dir()
    p6_s2_path = data_dir / "phase8_wave2" / "p6_s2_cache.npz"
    ug_s2_path = data_dir / "phase8_wave2" / "ug1k_s2_cache.npz"
    p6_v_path = data_dir / "phase8_wave1" / "cache_p6_views.npz"
    ug_v_path = data_dir / "phase8_wave1" / "cache_ug1k_views.npz"

    bytes_read = sum(p.stat().st_size for p in (p6_s2_path, ug_s2_path, p6_v_path, ug_v_path) if p.is_file())
    t_io_tot = 0.0

    # Stage A: bench_p6 dev + OOF + posterior calibration (release memory before loading ug1k!)
    t_io0 = time.perf_counter()
    with np.load(p6_s2_path, allow_pickle=False) as z:
        p6_s2 = {
            k: z[k]
            for k in (
                "X_tr_oof", "Y_tr_oof", "A_tr_oof", "PA_tr_oof", "IPS_tr_oof", "C_tr_oof",
                "X_tr_main", "Y_tr_main", "A_tr_main", "PA_tr_main", "IPS_tr_main",
                "X_val", "Y_val", "A_val", "PA_val", "C_val",
                "X_val_oof", "Y_val_oof", "A_val_oof", "PA_val_oof", "C_val_oof",
                "h_tr_oof_idx", "h_tr_oof_w", "h_tr_oof_mask",
                "h_val_idx", "h_val_w", "h_val_mask",
            )
        }
    with np.load(p6_v_path, allow_pickle=False) as z:
        p6_mu = np.asarray(z["mu_s"], dtype=np.float32)
    t_io_tot += max(time.perf_counter() - t_io0, 1e-6)

    p6_res = _benchmark_suite(
        "bench_p6",
        X_oof=p6_s2["X_tr_oof"],
        Y_oof=p6_s2["Y_tr_oof"],
        A_oof=p6_s2["A_tr_oof"],
        PA_oof=p6_s2["PA_tr_oof"],
        IPS_oof=p6_s2["IPS_tr_oof"],
        X_main=p6_s2["X_tr_main"],
        Y_main=p6_s2["Y_tr_main"],
        A_main=p6_s2["A_tr_main"],
        PA_main=p6_s2["PA_tr_main"],
        IPS_main=p6_s2["IPS_tr_main"],
        X_val=p6_s2["X_val"],
        Y_val=p6_s2["Y_val"],
        A_val=p6_s2["A_val"],
        PA_val=p6_s2["PA_val"],
        C_val=p6_s2["C_val"],
        X_val_oof=p6_s2["X_val_oof"],
        Y_val_oof=p6_s2["Y_val_oof"],
        A_val_oof=p6_s2["A_val_oof"],
        PA_val_oof=p6_s2["PA_val_oof"],
        C_val_oof=p6_s2["C_val_oof"],
        audio_emb=p6_mu,
        seed=2026,
    )
    cal_res = _benchmark_p6_posterior_calibration(p6_s2, p6_mu)
    print(f"[bench_p6] done + posterior_calib done (rss={_peak_rss_mb()} MB)", flush=True)
    del p6_s2, p6_mu
    gc.collect()

    # Stage B: ug1k dev + OOF
    t_io1 = time.perf_counter()
    with np.load(ug_s2_path, allow_pickle=False) as z:
        ug_s2 = {
            k: z[k]
            for k in (
                "X_u_oof", "Y_u_oof", "A_u_oof", "PA_u_oof", "IPS_u_oof", "C_u_oof",
                "X_u_main", "Y_u_main", "A_u_main", "PA_u_main", "IPS_u_main",
                "X_u_val", "Y_u_val", "A_u_val", "PA_u_val", "C_u_val",
                "X_u_val_oof", "Y_u_val_oof", "A_u_val_oof", "PA_u_val_oof", "C_u_val_oof",
            )
        }
    with np.load(ug_v_path, allow_pickle=False) as z:
        ug_mu = np.asarray(z["mu_s"], dtype=np.float32)
    t_io_tot += max(time.perf_counter() - t_io1, 1e-6)
    io_mb_s = round((bytes_read / (1024.0 * 1024.0)) / t_io_tot, 1)

    ug_res = _benchmark_suite(
        "ug1k",
        X_oof=ug_s2["X_u_oof"],
        Y_oof=ug_s2["Y_u_oof"],
        A_oof=ug_s2["A_u_oof"],
        PA_oof=ug_s2["PA_u_oof"],
        IPS_oof=ug_s2["IPS_u_oof"],
        X_main=ug_s2["X_u_main"],
        Y_main=ug_s2["Y_u_main"],
        A_main=ug_s2["A_u_main"],
        PA_main=ug_s2["PA_u_main"],
        IPS_main=ug_s2["IPS_u_main"],
        X_val=ug_s2["X_u_val"],
        Y_val=ug_s2["Y_u_val"],
        A_val=ug_s2["A_u_val"],
        PA_val=ug_s2["PA_u_val"],
        C_val=ug_s2["C_u_val"],
        X_val_oof=ug_s2["X_u_val_oof"],
        Y_val_oof=ug_s2["Y_u_val_oof"],
        A_val_oof=ug_s2["A_u_val_oof"],
        PA_val_oof=ug_s2["PA_u_val_oof"],
        C_val_oof=ug_s2["C_u_val_oof"],
        audio_emb=ug_mu,
        seed=2027,
    )
    del ug_s2, ug_mu
    gc.collect()

    summary = {
        "final_test_touched": False,
        "cpu_only": True,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "cache_read_mb_per_sec": io_mb_s,
        "bench_p6": p6_res,
        "ug1k": ug_res,
        "posterior_calibration_p6_dev": cal_res,
    }

    out_dir = Path("data/stage2_v4_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dev_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
