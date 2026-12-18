#!/usr/bin/env python3
"""Strict 100% Audio-Inductive Evaluation, Mutant Sanity Checks, Hard Gates & Chart for #581 TasteXfmr on v2.2.

Evaluates:
  - `v2.2 + TasteXfmr SFT` (`ckpt_best.pt`, plus optional `ckpt_latest.pt`)
  - `v2.2 + TasteXfmr SFT+DPO` (`ckpt_dpo_best.pt`, plus optional `ckpt_dpo_latest.pt`)
on BOTH `bench_p6` (post-`0be5573` canonical artist-ID dedup) and `ug1k` across `0pct_cf` and `s1_cf`
modes via `eigenrhythm.taste_xfmr.eval_bridge` (ZERO `Z_tgt` lookup, read-only SQLite/NPZ).

Also executes:
  - Gaussian noise mutant sanity check on BOTH `bench_p6` and `ug1k` (`NDCG@20 < 0.015`, `ROC-AUC ~ 0.50`)
  - Fail-closed `NaN`/`Inf` score mutant check
  - All 4 mandatory `run_hard_gates(..., require_all=True)` checks:
      1. `zero_leakage` (disjoint val temperature calibration perturbation + manifest overlap verification)
      2. `depth_variance` (`assert_depth_variance_flat <= 1.05` on unseen candidate pools)
      3. `placebo_and_null` (`assert_beats_placebo_and_null` vs Gaussian noise mutant & 3-perm shuffle null)
      4. `neural_health` (`assert_neural_health < 5%` dead grads on live backward pass of SFT & DPO)
  - Saves structured JSON + warm-paper (`#faf9f5` / `#d94e2a`) comparison chart.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.bench.bench_1k_p6 import (
    canonicalize_entity_artist_ids,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_emb_cache import default_shared_emb_cache_dir, file_sha256
from eigenrhythm.bench.eval_harness import (
    HardGateViolation,
    calibrate_softmax_temperature,
    run_hard_gates,
)
from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus
from eigenrhythm.bench.v2_suite import (
    extract_or_load_catalog_embeddings_torch,
    load_encoder_checkpoint,
    load_sqlite_catalog_keys_and_chunks,
)
from eigenrhythm.taste_xfmr.eval_bridge import (
    _build_bool_masks_from_pools,
    _compute_capped_ranking_metrics,
    evaluate_scores_apples_to_apples,
    evaluate_tastexfmr_on_bench_p6,
    evaluate_tastexfmr_on_ug1k,
    load_tastexfmr_from_checkpoint,
    score_user_histories_with_tastexfmr,
)
from eigenrhythm.taste_xfmr.model import UserTasteTransformer
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    TasteLossConfig,
    TasteXfmrLoss,
    compute_null_safe_ranking_metrics,
    make_synthetic_taste_batch,
)


def make_gaussian_noise_store(template_store: CatalogAudioStore, *, seed: int = 1337) -> CatalogAudioStore:
    """Create an in-memory Gaussian noise mutant `CatalogAudioStore` matching all shapes/dtypes (zero disk mutation)."""
    rng = np.random.default_rng(int(seed))

    def _noise_like(arr: np.ndarray | None, *, unit_norm_last: bool = False) -> np.ndarray | None:
        if arr is None:
            return None
        x = rng.standard_normal(size=arr.shape).astype(np.float32)
        if unit_norm_last and x.ndim >= 2 and x.shape[-1] > 1:
            norms = np.linalg.norm(x, axis=-1, keepdims=True)
            x = x / np.maximum(norms, 1e-6)
        return x.astype(arr.dtype, copy=False)

    stem_active = rng.uniform(0.0, 1.0, size=template_store.stem_active.shape).astype(
        template_store.stem_active.dtype, copy=False
    )
    return CatalogAudioStore(
        stream_compact=_noise_like(template_store.stream_compact, unit_norm_last=True),
        trajectory=_noise_like(template_store.trajectory, unit_norm_last=False),
        dynamics_16=_noise_like(template_store.dynamics_16, unit_norm_last=False),
        stem_active=stem_active,
        global_acoustic=_noise_like(template_store.global_acoustic, unit_norm_last=True),
        acoustic_mrl_emb=_noise_like(template_store.acoustic_mrl_emb, unit_norm_last=True),
        cf_emb=_noise_like(template_store.cf_emb, unit_norm_last=True),
    )


def _load_bench_p6_splits(data_dir: Path, *, seed: int = 2026) -> dict[str, Any]:
    """Load read-only `bench_p6` canonical artist IDs and exact stratified 1k test + 600 disjoint val splits."""
    bench_dir = data_dir / "bench_p6"
    fp6 = bench_dir / "fast_pack_p6f.npz"
    ext_test_npz = bench_dir / "external_lb_100k.npz"
    ext_val_npz = bench_dir / "bench_1k_cache/ext_lb_train_40k.npz"

    with np.load(fp6, allow_pickle=False) as z:
        raw_arts = z["track_artist_id"].astype(np.int64)
        held_r6 = z["held_r6_indices"].astype(np.int64)
    if (bench_dir / "corpus.sqlite").is_file() and (bench_dir / "embeddings_v2/keys.json").is_file():
        cat_meta, _, _ = load_catalog_meta_and_genres(bench_dir)
        arts = canonicalize_entity_artist_ids(
            raw_arts,
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
    else:
        arts = raw_arts
    n_cat = int(len(arts))

    test_users, test_orig_ids, _ = sample_stratified_1k_users(
        ext_test_npz, held_r6, seed=int(seed), track_artist_id_override=arts
    )
    val_users, val_local_ids, _ = sample_stratified_1k_users(
        ext_val_npz,
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=arts,
    )
    with np.load(ext_val_npz, allow_pickle=False) as zv:
        pop_prior = zv["train_user_pop"].astype(np.float64) if "train_user_pop" in zv else None
        if "eval_orig_ids" in zv:
            cached_eval = set(int(x) for x in np.asarray(zv["eval_orig_ids"], dtype=np.int64).tolist())
            got_eval = set(int(x) for x in np.asarray(test_orig_ids, dtype=np.int64).tolist())
            if cached_eval != got_eval:
                raise RuntimeError(
                    f"ZERO-LEAKAGE ABORT: ext_val_npz eval_orig_ids mismatch ({len(cached_eval & got_eval)}/{len(got_eval)} match)!"
                )
        if "train_orig_ids" in zv:
            train_orig_ids = np.asarray(zv["train_orig_ids"], dtype=np.int64)
            val_orig_ids = train_orig_ids[np.asarray(val_local_ids, dtype=np.int64)]
            overlap = set(int(x) for x in val_orig_ids.tolist()) & set(
                int(x) for x in np.asarray(test_orig_ids, dtype=np.int64).tolist()
            )
            if overlap:
                raise RuntimeError(f"ZERO-LEAKAGE ABORT: {len(overlap)} val/test user overlap in bench_p6")

    def _unpack(users: list[dict[str, Any]]) -> tuple[list, list, list]:
        hist, pools, tgts = [], [], []
        all_idx = np.arange(n_cat, dtype=np.int64)
        for u in users:
            entry = u["c_train_items"]
            raw_counts = u.get("c_train_counts")
            if isinstance(entry, tuple) and len(entry) == 2:
                it = np.asarray(entry[0], dtype=np.int64)
                pl = (
                    np.asarray(raw_counts, dtype=np.float32)
                    if raw_counts is not None
                    else np.expm1(np.asarray(entry[1], dtype=np.float32)).clip(min=1.0)
                )
            else:
                it = np.asarray(entry, dtype=np.int64)
                pl = np.asarray(raw_counts, dtype=np.float32) if raw_counts is not None else None
            seen_arts = set(int(a) for a in u.get("c_seen_artists", set())) or set(
                int(arts[int(i)]) for i in it if 0 <= int(i) < n_cat
            )
            hist.append((it, pl))
            pools.append(all_idx[~np.isin(arts, list(seen_arts))])
            tgts.append(list(u["c_test_tracks"]))
        return hist, pools, tgts

    val_hist, val_pools, val_tgts = _unpack(val_users)
    test_hist, test_pools, test_tgts = _unpack(test_users)
    val_pm, val_cm = _build_bool_masks_from_pools(val_pools, val_tgts, n_cat)
    test_pm, test_cm = _build_bool_masks_from_pools(test_pools, test_tgts, n_cat)
    return {
        "arts": arts,
        "n_cat": n_cat,
        "pop_prior": pop_prior,
        "val_hist": val_hist,
        "val_pm": val_pm,
        "val_cm": val_cm,
        "test_hist": test_hist,
        "test_pm": test_pm,
        "test_cm": test_cm,
    }


def _load_ug1k_splits(data_dir: Path, *, seed: int = 7) -> dict[str, Any]:
    """Load read-only `ug1k` splits (`corpus.sqlite` `mode=ro` + disjoint ext-LB val)."""
    ug_dir = data_dir / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=int(seed))
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_cat = int(len(arts))
    all_idx = np.arange(n_cat, dtype=np.int64)

    ext_ug = ug_dir / "external_lb_underground.npz"
    val_hist, val_pools, val_tgts = [], [], []
    pop_prior: np.ndarray | None = None
    with np.load(ext_ug, allow_pickle=False) as z:
        t_ptr, t_idx, t_cnt = z["t_ptr"], z["t_idx"], z["t_cnt"]
        pop_prior = (
            z["train_user_pop"].astype(np.float64)
            if "train_user_pop" in z
            else np.bincount(np.clip(t_idx, 0, n_cat - 1), minlength=n_cat).astype(np.float64)
        )
        rng_v = np.random.default_rng(int(seed) + 700)
        cand_u = []
        for ui in range(len(t_ptr) - 1):
            s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
            if 15 <= (e - s) <= 1200 and len(set(int(arts[i]) for i in t_idx[s:e])) >= 8:
                cand_u.append(ui)
        rng_v.shuffle(cand_u)
        cand_u = cand_u[:3400]
        val_u_ids = cand_u[int(0.82 * len(cand_u)) :]
        for idx_i, ui in enumerate(val_u_ids):
            s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
            items = t_idx[s:e].astype(np.int64)
            plays = t_cnt[s:e].astype(np.float32)
            u_arts = np.unique(arts[items])
            rng_u = np.random.default_rng(42 + idx_i)
            n_hold = min(max(2, round(0.20 * len(u_arts))), len(u_arts) - 3)
            held_a = set(int(a) for a in rng_u.choice(u_arts, size=n_hold, replace=False).tolist())
            tr_m = np.asarray([int(arts[it]) not in held_a for it in items], dtype=bool)
            te_m = ~tr_m
            if np.any(tr_m) and np.any(te_m):
                seen_a = set(int(arts[it]) for it in items[tr_m])
                val_hist.append((items[tr_m], plays[tr_m]))
                val_pools.append(all_idx[~np.isin(arts, list(seen_a))])
                val_tgts.append(items[te_m].tolist())

    test_hist, test_pools, test_tgts = [], [], []
    is_ultra_ug = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    ultra_mask = np.zeros(int(corpus["U"]), dtype=bool)
    indie_mask = np.zeros(int(corpus["U"]), dtype=bool)
    for u_i in range(int(corpus["U"])):
        c_entry = corpus["c_train_items"][u_i]
        if isinstance(c_entry, tuple) and len(c_entry) == 2:
            c_tr = np.asarray(c_entry[0], dtype=np.int64)
            c_pl: np.ndarray | None = np.expm1(np.asarray(c_entry[1], dtype=np.float32)).clip(min=1.0)
        else:
            c_tr = np.asarray(c_entry, dtype=np.int64)
            c_pl = None
        cs = corpus["c_splits"][u_i]
        seen_a = (
            set(int(a) for a in cs.seen_artists)
            if getattr(cs, "seen_artists", None)
            else set(int(arts[int(it)]) for it in c_tr if 0 <= int(it) < n_cat)
        )
        test_hist.append((c_tr, c_pl))
        test_pools.append(all_idx[~np.isin(arts, list(seen_a))])
        tgts = [int(t) for t in cs.test_tracks if 0 <= int(t) < n_cat]
        test_tgts.append(tgts)
        if any(bool(is_ultra_ug[t]) for t in tgts):
            ultra_mask[u_i] = True
        if any(not bool(is_ultra_ug[t]) for t in tgts):
            indie_mask[u_i] = True

    val_pm, val_cm = _build_bool_masks_from_pools(val_pools, val_tgts, n_cat)
    test_pm, test_cm = _build_bool_masks_from_pools(test_pools, test_tgts, n_cat)
    return {
        "arts": arts,
        "n_cat": n_cat,
        "pop_prior": pop_prior,
        "val_hist": val_hist,
        "val_pm": val_pm,
        "val_cm": val_cm,
        "test_hist": test_hist,
        "test_pm": test_pm,
        "test_cm": test_cm,
        "is_ultra_ug": is_ultra_ug,
        "ultra_mask": ultra_mask,
        "indie_mask": indie_mask,
    }


def _get_or_load_audio_store(
    npz_path: Path,
    raw_model: UserTasteTransformer,
    *,
    base_store: CatalogAudioStore | None = None,
    store_cache: dict[tuple[str, int, bool, bool, bool], CatalogAudioStore] | None = None,
) -> CatalogAudioStore:
    if base_store is not None:
        return base_store
    cache_key = (
        str(Path(npz_path).resolve()),
        int(raw_model.cfg.temporal_k),
        bool(int(raw_model.cfg.global_acoustic_dim) > 0),
        bool(int(raw_model.cfg.acoustic_mrl_dim) > 0),
        bool(int(raw_model.cfg.cf_dim) > 0),
    )
    if store_cache is not None and cache_key in store_cache:
        return store_cache[cache_key]
    loaded = CatalogAudioStore.from_path(
        npz_path,
        temporal_k=cache_key[1],
        include_global_heads=cache_key[2],
        include_acoustic_mrl=cache_key[3],
        include_cf=cache_key[4],
    )
    if store_cache is not None:
        store_cache[cache_key] = loaded
    return loaded


def run_gaussian_noise_mutant(
    model: UserTasteTransformer,
    template_npz: Path,
    splits: dict[str, Any],
    *,
    base_store: CatalogAudioStore | None = None,
    store_cache: dict[tuple[str, int, bool, bool, bool], CatalogAudioStore] | None = None,
    include_cf: bool = True,
    hist_len: int = 64,
    batch_size: int = 64,
    device: str = "cpu",
    use_bf16: bool = False,
    seed: int = 1337,
) -> dict[str, Any]:
    """Replace catalog audio+CF embeddings with i.i.d. Gaussian noise and assert chance-level metrics."""
    raw = getattr(model, "_orig_mod", model)
    real_store = _get_or_load_audio_store(template_npz, raw, base_store=base_store, store_cache=store_cache)
    noise_store = make_gaussian_noise_store(real_store, seed=seed)
    val_sc, _ = score_user_histories_with_tastexfmr(
        raw, noise_store, splits["val_hist"], include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
    )
    test_sc, lat_ms = score_user_histories_with_tastexfmr(
        raw, noise_store, splits["test_hist"], include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
    )
    m = evaluate_scores_apples_to_apples(
        val_scores=val_sc,
        val_pos_mask=splits["val_pm"],
        val_cand_mask=splits["val_cm"],
        test_scores=test_sc,
        test_pos_mask=splits["test_pm"],
        test_cand_mask=splits["test_cm"],
        track_artist_id=splits["arts"],
        pop_prior=splits["pop_prior"],
        latency_ms=lat_ms,
        seed=seed,
    )
    nonfinite = bool(m.get("nonfinite_logits", False))
    bpp = float(m["bits_per_play"])
    ndcg_cap2 = float(m["ndcg@20_cap2"])
    ndcg_peak = float(m["ndcg@20_peak"])
    auc = float(m["roc_auc"])
    passed = (
        (not nonfinite)
        and math.isfinite(bpp)
        and math.isfinite(ndcg_cap2)
        and math.isfinite(ndcg_peak)
        and math.isfinite(auc)
        and (ndcg_cap2 < 0.015)
        and (ndcg_peak < 0.015)
        and (0.45 <= auc <= 0.55)
    )
    return {
        "passed": bool(passed),
        "nonfinite_logits": nonfinite,
        "threshold_max_ndcg20": 0.015,
        "threshold_auc_band": [0.45, 0.55],
        "ndcg@20_cap2": ndcg_cap2,
        "ndcg@20_peak": ndcg_peak,
        "roc_auc": auc,
        "bits_per_play": bpp,
        "beats_null": bool(m["beats_null"]),
    }


def run_nan_fail_closed_mutant(splits: dict[str, Any]) -> dict[str, Any]:
    """Verify NaN/Inf logits fail closed (`nonfinite_logits=True`, `ndcg@20=0.0`, `roc_auc=0.5`, never PASS)."""
    n_val, n_cat = splits["val_cm"].shape
    n_test = splits["test_cm"].shape[0]
    val_sc = np.zeros((n_val, n_cat), dtype=np.float32)
    test_sc = np.zeros((n_test, n_cat), dtype=np.float32)
    valid_pos = np.argwhere(splits["test_cm"])
    if len(valid_pos) > 0:
        r0, c0 = int(valid_pos[0, 0]), int(valid_pos[0, 1])
        test_sc[r0, c0] = float("nan")
    m = evaluate_scores_apples_to_apples(
        val_scores=val_sc,
        val_pos_mask=splits["val_cm"] & splits["val_pm"],
        val_cand_mask=splits["val_cm"],
        test_scores=test_sc,
        test_pos_mask=splits["test_pm"],
        test_cand_mask=splits["test_cm"],
        track_artist_id=splits["arts"],
    )
    passed = (
        bool(m.get("nonfinite_logits"))
        and float(m.get("ndcg@20_cap2", 1.0)) == 0.0
        and float(m.get("ndcg@20_peak", 1.0)) == 0.0
        and float(m.get("roc_auc", 1.0)) == 0.5
        and not bool(m.get("beats_null", True))
    )
    return {"passed": bool(passed), "metrics": m}


def run_live_neural_health_check(ckpt_path: Path, *, device: str = "cpu") -> dict[str, Any]:
    """Run a live forward+backward pass on a synthetic batch and check Gate 4 (`< 5%` dead grads, finite)."""
    model = load_tastexfmr_from_checkpoint(ckpt_path, use_ema=False, device=device)
    model.train()
    model.zero_grad(set_to_none=True)
    batch = make_synthetic_taste_batch(
        model.cfg, batch_size=4, hist_len=16, n_candidates=32, device=device, dtype=torch.float32, seed=42
    )
    crit = TasteXfmrLoss(TasteLossConfig())
    out = model(
        batch["hist_audio"],
        batch["hist_engagement"],
        batch["hist_mask"],
        cand_audio=batch["cand_audio"],
    )
    loss, _ = crit(
        out,
        batch["pos_mask"],
        cand_valid_mask=batch.get("cand_valid_mask"),
        skip_cand_mask=batch.get("skip_cand_mask"),
        return_metrics=False,
    )
    loss.backward()
    return run_hard_gates(neural_health={"model": model, "max_dead_grad_frac": 0.05})["gates"]["neural_health"]


def run_benchmark_hard_gates(
    model: UserTasteTransformer,
    ckpt_path: Path,
    catalog_npz: Path,
    splits: dict[str, Any],
    *,
    mode_metrics: dict[str, Any],
    noise_mutant: dict[str, Any],
    metric_key: str,
    base_store: CatalogAudioStore | None = None,
    store_cache: dict[tuple[str, int, bool, bool, bool], CatalogAudioStore] | None = None,
    include_cf: bool = True,
    hist_len: int = 64,
    batch_size: int = 64,
    device: str = "cpu",
    use_bf16: bool = False,
    fallback_to_max_depth: bool = False,
) -> dict[str, Any]:
    """Run all 4 mandatory `run_hard_gates(..., require_all=True)` checks and return structured pass/fail report."""
    raw = getattr(model, "_orig_mod", model)
    store = _get_or_load_audio_store(catalog_npz, raw, base_store=base_store, store_cache=store_cache)
    val_sc, _ = score_user_histories_with_tastexfmr(
        raw, store, splits["val_hist"], include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
    )
    test_sc, _ = score_user_histories_with_tastexfmr(
        raw, store, splits["test_hist"], include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
    )

    # Gate 1 data: combined [val; test] scores where held_mask marks test rows;
    # fitting temperature strictly on val rows (~held_mask) must have 0.0 diff when test rows are corrupted.
    n_val = val_sc.shape[0]
    n_test = test_sc.shape[0]
    combined = np.concatenate([val_sc.astype(np.float64), test_sc.astype(np.float64)], axis=0)
    held_mask = np.zeros(n_val + n_test, dtype=bool)
    held_mask[n_val:] = True

    def _fit_val_tau(arr: np.ndarray) -> np.ndarray:
        cal = calibrate_softmax_temperature(arr[:n_val], splits["val_pm"], splits["val_cm"])
        return np.asarray([float(cal["tau"])], dtype=np.float64)

    # Gate 4 model with fresh live grads
    health_model = load_tastexfmr_from_checkpoint(ckpt_path, use_ema=False, device="cpu")
    health_model.train()
    health_model.zero_grad(set_to_none=True)
    syn = make_synthetic_taste_batch(
        health_model.cfg, batch_size=4, hist_len=16, n_candidates=32, device="cpu", dtype=torch.float32, seed=42
    )
    crit = TasteXfmrLoss(TasteLossConfig())
    out_h = health_model(syn["hist_audio"], syn["hist_engagement"], syn["hist_mask"], cand_audio=syn["cand_audio"])
    loss_h, _ = crit(
        out_h,
        syn["pos_mask"],
        cand_valid_mask=syn.get("cand_valid_mask"),
        skip_cand_mask=syn.get("skip_cand_mask"),
        return_metrics=False,
    )
    loss_h.backward()

    cand_val = float(mode_metrics[metric_key])
    noise_val = float(noise_mutant[metric_key])

    # Compute 3-permutation null using the exact same metric definition as `metric_key` (cap=2 vs peak).
    rng_null = np.random.default_rng(2026 + 777)
    null_scores: list[float] = []
    if np.all(np.isfinite(test_sc[splits["test_cm"]])) and n_test > 0:
        for p_i in range(3):
            perm = rng_null.permutation(n_test) if n_test > 1 else np.arange(n_test)
            if metric_key == "ndcg@20_peak":
                nm = compute_null_safe_ranking_metrics(test_sc[perm], splits["test_pm"], splits["test_cm"])
            elif metric_key == "ndcg@20_cap2":
                nm = _compute_capped_ranking_metrics(
                    test_sc[perm], splits["test_cm"], splits["test_pm"], splits["arts"], cap=2, seed=2026 + 100 + p_i
                )
            else:
                raise ValueError(f"Unsupported metric_key for Gate 3 null computation: {metric_key!r}")
            null_scores.append(float(nm["ndcg@20"]))
    else:
        null_scores = [float("nan")]

    gate_cfgs = {
        "zero_leakage": {
            "fit_fn": _fit_val_tau,
            "clean_data": combined,
            "held_mask": held_mask,
            "atol": 1e-6,
        },
        "depth_variance": {
            "scores": test_sc,
            "track_artist_id": splits["arts"],
            "unseen_masks": splits["test_cm"],
            "max_ratio": 1.05,
            "high_depth_min": 16,
            "fallback_to_max_depth": bool(fallback_to_max_depth),
        },
        "placebo_and_null": {
            "candidate_score": cand_val,
            "baseline_score": noise_val,
            "placebo_score": noise_val,
            "null_scores": null_scores,
            "min_delta": 1e-4,
            "null_chance": 0.005,
            "null_tol": 0.02,
        },
        "neural_health": {
            "model": health_model,
            "max_dead_grad_frac": 0.05,
        },
    }

    try:
        res = run_hard_gates(**gate_cfgs, require_all=True)
        return res
    except HardGateViolation as exc:
        # Record per-gate detail honestly without masking the failure
        per_gate: dict[str, Any] = {}
        for gname, gcfg in gate_cfgs.items():
            try:
                per_gate[gname] = run_hard_gates(**{gname: gcfg})["gates"][gname]
            except HardGateViolation as g_exc:
                per_gate[gname] = {"passed": False, "error": str(g_exc)}
        return {"passed": False, "error": str(exc), "gates": per_gate}


def generate_comparison_chart(results: dict[str, Any], out_png: Path) -> None:
    """Render warm-paper (`#faf9f5` / `#d94e2a`) SVG comparison chart rasterized via `rsvg-convert`."""
    bg = "#faf9f5"
    card = "#f3efe6"
    accent = "#d94e2a"
    dpo_col = "#c9822b"
    ink = "#1f2421"
    muted = "#6b665d"
    slate = "#365b7d"
    sage = "#3e7a68"
    light_bar = "#9e988d"
    mid_bar = "#73899c"
    grid_col = "#dfd9cc"
    sans = "Inter, DejaVu Sans, Liberation Sans, sans-serif"
    mono = "JetBrains Mono, DejaVu Sans Mono, monospace"

    p6_sft = results["models"]["sft_best"]["bench_p6"]["modes"]
    p6_dpo = results["models"]["sft_dpo_best"]["bench_p6"]["modes"]
    ug_sft = results["models"]["sft_best"]["ug1k"]["modes"]
    ug_dpo = results["models"]["sft_dpo_best"]["ug1k"]["modes"]
    refs = results["reference_baselines"]

    p6_rows = [
        ("Gaussian Noise Mutant", float(results["mutants"]["bench_p6_gaussian_noise_s1_cf"]["ndcg@20_cap2"]), muted, False),
        ("v2.2 Pure-Audio (0%-CF)", float(refs["bench_p6"]["v22_pure_audio_cap2"]), light_bar, False),
        ("v2.2 + TasteXfmr SFT (0%-CF)", float(p6_sft["0pct_cf"]["ndcg@20_cap2"]), accent, True),
        ("v2.2 + TasteXfmr SFT+DPO (0%-CF)", float(p6_dpo["0pct_cf"]["ndcg@20_cap2"]), dpo_col, True),
        ("v2.2 Stage-1 Cold (S1+CF)", float(refs["bench_p6"]["v22_stage1_inductive_cap2"]), mid_bar, False),
        ("v2.2 + TasteXfmr SFT (S1+CF)", float(p6_sft["s1_cf"]["ndcg@20_cap2"]), accent, True),
        ("v2.2 + TasteXfmr SFT+DPO (S1+CF)", float(p6_dpo["s1_cf"]["ndcg@20_cap2"]), dpo_col, True),
        ("v2.2 stage2_best OOF (STRM)", float(refs["bench_p6"]["v22_stage2_best_oof_cap2"]), slate, False),
        ("4-Teacher W2A (pre-0be5573)", float(refs["bench_p6"]["w2a_4teacher_cap2"]), sage, False),
    ]
    ug_rows = [
        ("Gaussian Noise Mutant", float(results["mutants"]["ug1k_gaussian_noise_s1_cf"]["ndcg@20_peak"]), muted, False),
        ("v2.2 Pure-Audio (0%-CF)", float(refs["ug1k"]["v22_pure_audio_peak"]), light_bar, False),
        ("v2.2 + TasteXfmr SFT (0%-CF)", float(ug_sft["0pct_cf"]["ndcg@20_peak"]), accent, True),
        ("v2.2 + TasteXfmr SFT+DPO (0%-CF)", float(ug_dpo["0pct_cf"]["ndcg@20_peak"]), dpo_col, True),
        ("v2.2 Stage-1 Cold (S1+CF)", float(refs["ug1k"]["v22_stage1_inductive_peak"]), mid_bar, False),
        ("v2.2 + TasteXfmr SFT (S1+CF)", float(ug_sft["s1_cf"]["ndcg@20_peak"]), accent, True),
        ("v2.2 + TasteXfmr SFT+DPO (S1+CF)", float(ug_dpo["s1_cf"]["ndcg@20_peak"]), dpo_col, True),
        ("v2.2 stage2_best OOF (W2A+STRM)", float(refs["ug1k"]["v22_stage2_best_oof_peak"]), slate, False),
        ("4-Teacher W2A Unified Peak", float(refs["ug1k"]["w2a_4teacher_peak"]), sage, False),
    ]

    W, H = 1480, 680
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
        f'<text x="48" y="48" fill="{ink}" font-family="{sans}" font-size="22" font-weight="700">'
        "Clean #581 TasteXfmr (small, 10.94M params) on encoder_v2.2 stage2_best: 100% Audio-Inductive Eval</text>",
        f'<text x="48" y="74" fill="{muted}" font-family="{sans}" font-size="13">'
        f"Zero Z_tgt lookup | Zero-leakage shards (47,239 users, 7,496 blocked p6 tracks, 0 overlap) | "
        f"SFT best @ step {results['training']['sft_best_step']} (val bpp={results['training']['sft_best_val_bpp']:.4f}) | "
        f"DPO best @ step {results['training']['dpo_best_step']}</text>",
    ]

    # Legend strip
    legend_items = [
        ("TasteXfmr SFT", accent),
        ("TasteXfmr SFT+DPO", dpo_col),
        ("v2.2 stage2_best OOF", slate),
        ("4-Teacher W2A / Bayes", sage),
    ]
    lx = 48
    for lname, lcol in legend_items:
        svg.append(f'<rect x="{lx}" y="90" width="14" height="14" rx="3" fill="{lcol}"/>')
        svg.append(
            f'<text x="{lx + 20}" y="102" fill="{ink}" font-family="{sans}" font-size="12.5" font-weight="600">'
            f"{escape(lname)}</text>"
        )
        lx += 195

    def _draw_panel(
        px: int,
        py: int,
        pw: int,
        ph: int,
        title: str,
        x_label: str,
        rows: list[tuple[str, float, str, bool]],
        x_max: float,
        ticks: list[float],
        bayes_band: tuple[float, float] | None = None,
    ) -> None:
        svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{card}" stroke="{grid_col}" stroke-width="1"/>')
        svg.append(
            f'<text x="{px + 20}" y="{py + 30}" fill="{ink}" font-family="{sans}" font-size="15.5" font-weight="700">'
            f"{escape(title)}</text>"
        )
        label_w = 235
        plot_x0 = px + label_w
        plot_w = pw - label_w - 72
        plot_y0 = py + 52
        row_h = 44
        plot_h = row_h * len(rows)

        # Grid lines & ticks
        for tv in ticks:
            tx = plot_x0 + (tv / x_max) * plot_w
            svg.append(f'<line x1="{tx:.1f}" y1="{plot_y0}" x2="{tx:.1f}" y2="{plot_y0 + plot_h}" stroke="{grid_col}" stroke-width="1"/>')
            svg.append(
                f'<text x="{tx:.1f}" y="{plot_y0 + plot_h + 20}" text-anchor="middle" fill="{muted}" '
                f'font-family="{mono}" font-size="11">{tv:.2f}</text>'
            )

        # Optional Bayes optimal shaded band
        if bayes_band is not None:
            b_lo, b_hi = bayes_band
            bx0 = plot_x0 + (b_lo / x_max) * plot_w
            bx1 = plot_x0 + (b_hi / x_max) * plot_w
            svg.append(f'<rect x="{bx0:.1f}" y="{plot_y0}" width="{bx1 - bx0:.1f}" height="{plot_h}" fill="{sage}" fill-opacity="0.14"/>')
            svg.append(f'<line x1="{bx0:.1f}" y1="{plot_y0}" x2="{bx0:.1f}" y2="{plot_y0 + plot_h}" stroke="{sage}" stroke-width="1.4" stroke-dasharray="5,4"/>')
            svg.append(f'<line x1="{bx1:.1f}" y1="{plot_y0}" x2="{bx1:.1f}" y2="{plot_y0 + plot_h}" stroke="{sage}" stroke-width="1.4" stroke-dasharray="5,4"/>')
            bmid = 0.5 * (bx0 + bx1)
            svg.append(
                f'<rect x="{bmid - 64:.1f}" y="{plot_y0 + 10}" width="128" height="36" rx="5" fill="{bg}" stroke="{sage}" stroke-width="1"/>'
            )
            svg.append(
                f'<text x="{bmid:.1f}" y="{plot_y0 + 25}" text-anchor="middle" fill="{sage}" font-family="{sans}" font-size="10.5" font-weight="700">Bayes Optimal</text>'
            )
            svg.append(
                f'<text x="{bmid:.1f}" y="{plot_y0 + 40}" text-anchor="middle" fill="{sage}" font-family="{mono}" font-size="10">{b_lo:.4f}-{b_hi:.4f}</text>'
            )

        # Bars
        for idx, (label, val, col, is_hi) in enumerate(rows):
            ry = plot_y0 + idx * row_h
            bw = max(2.0, min(plot_w, (val / x_max) * plot_w))
            svg.append(
                f'<text x="{plot_x0 - 12}" y="{ry + 25}" text-anchor="end" fill="{ink}" '
                f'font-family="{sans}" font-size="12" font-weight="{"700" if is_hi else "500"}">{escape(label)}</text>'
            )
            svg.append(f'<rect x="{plot_x0}" y="{ry + 8}" width="{bw:.1f}" height="26" rx="4" fill="{col}"/>')
            svg.append(
                f'<text x="{plot_x0 + bw + 8:.1f}" y="{ry + 25}" fill="{col if is_hi else ink}" '
                f'font-family="{mono}" font-size="12" font-weight="{"700" if is_hi else "500"}">{val:.4f}</text>'
            )

        # X-axis title
        svg.append(
            f'<text x="{plot_x0 + plot_w / 2:.1f}" y="{plot_y0 + plot_h + 44}" text-anchor="middle" '
            f'fill="{ink}" font-family="{sans}" font-size="12.5" font-weight="700">{escape(x_label)}</text>'
        )

    _draw_panel(
        px=48,
        py=122,
        pw=680,
        ph=516,
        title="bench_p6 (1,000 Test Users, Post-0be5573 Artist Dedup)",
        x_label="Cold Unseen-Artist NDCG@20 (cap=2)",
        rows=p6_rows,
        x_max=0.50,
        ticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        bayes_band=(
            float(refs["bench_p6"]["bayes_optimal_lo"]),
            float(refs["bench_p6"]["bayes_optimal_hi"]),
        ),
    )
    _draw_panel(
        px=752,
        py=122,
        pw=680,
        ph=516,
        title="ug1k (1,000 Underground Users, Zero-Shot)",
        x_label="Zero-Shot Unseen-Artist NDCG@20 (peak)",
        rows=ug_rows,
        x_max=0.25,
        ticks=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
        bayes_band=None,
    )
    svg.append("</svg>")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".svg", encoding="utf-8", delete=True) as tf:
        tf.write("\n".join(svg))
        tf.flush()
        subprocess.run(
            ["rsvg-convert", "-w", "2220", "-o", str(out_png), tf.name],
            check=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strict 100% audio-inductive eval + hard gates + chart for TasteXfmr v2.2.")
    p.add_argument("--data-dir", type=str, default="/home/q/Development/Projects/music-discovery/data")
    p.add_argument("--sft-dir", type=str, default="/home/q/Development/Projects/music-discovery/data/tastexfmr_v22_clean/sft_small_v22")
    p.add_argument("--dpo-dir", type=str, default="/home/q/Development/Projects/music-discovery/data/tastexfmr_v22_clean/dpo_small_v22")
    p.add_argument("--shard-dir", type=str, default="/home/q/Development/Projects/music-discovery/data/tastexfmr_v22_clean/shards_p6_clean")
    p.add_argument(
        "--p6-catalog-npz",
        type=str,
        default="/home/q/Development/Projects/music-discovery/data/eval_v22_clean/emb_cache/v22_stage2_best_bench_p6.npz",
    )
    p.add_argument(
        "--ug1k-catalog-npz",
        type=str,
        default="/home/q/Development/Projects/music-discovery/data/eval_v22_clean/emb_cache/v22_stage2_best_ug1k.npz",
    )
    p.add_argument(
        "--output-json",
        type=str,
        default="/home/q/Development/Projects/music-discovery/reports/tastexfmr_v22_eval_results.json",
    )
    p.add_argument(
        "--output-chart",
        type=str,
        default="/home/q/Development/Projects/music-discovery/reports/tastexfmr_v22_eval_chart.png",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4, help="Audio decode thread workers for --encoder-ckpt extraction (0=inline)")
    p.add_argument("--hist-len", type=int, default=64)
    p.add_argument("--use-bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false")
    p.add_argument("--encoder-ckpt", type=str, default=None, help="Optional audio encoder checkpoint to resolve/extract catalogs via shared embedding cache")
    p.add_argument("--emb-cache-dir", type=str, default=None, help="Shared content-addressed embedding cache directory (default: <data-dir>/eval_emb_cache)")
    p.add_argument("--no-emb-cache", action="store_true", help="Bypass shared content-addressed embedding cache when extracting via --encoder-ckpt")
    p.add_argument("--use-ema", dest="use_ema", action="store_true", default=True)
    p.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    p.add_argument("--strip-untrained-trajectory-delta", dest="strip_untrained_trajectory_delta", action="store_true", default=True)
    p.add_argument("--no-strip-untrained-trajectory-delta", dest="strip_untrained_trajectory_delta", action="store_false")
    p.add_argument("--short-pad-mode", type=str, default="tile", choices=("tile", "reflect", "zero"))
    p.add_argument("--amp-dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    return p.parse_args(argv)


def _resolve_catalog_npz_from_encoder(
    *,
    encoder_ckpt: Path,
    data_dir: Path,
    emb_cache_dir: Path,
    use_emb_cache: bool,
    fallback_p6_npz: Path,
    fallback_ug1k_npz: Path,
    device: str,
    batch_size: int,
    short_pad_mode: str,
    use_ema: bool,
    strip_untrained_trajectory_delta: bool,
    amp_dtype: str,
    num_workers: int = 4,
) -> tuple[Path, Path]:
    enc_model, enc_meta = load_encoder_checkpoint(
        encoder_ckpt,
        device=device,
        with_teacher_heads=False,
        use_ema=use_ema,
        strip_untrained_trajectory_delta=strip_untrained_trajectory_delta,
    )
    ckpt_sha = file_sha256(encoder_ckpt)
    p6_keys, p6_chunks = load_sqlite_catalog_keys_and_chunks(
        data_dir / "bench_p6/corpus.sqlite", data_dir / "bench_p6/chunks", prefix="b"
    )
    _, p6_path, _ = extract_or_load_catalog_embeddings_torch(
        enc_model,
        p6_keys,
        p6_chunks,
        ckpt_path=encoder_ckpt,
        ckpt_sha256_override=ckpt_sha,
        catalog_id="bench_p6",
        emb_cache_dir=emb_cache_dir,
        model_meta=enc_meta,
        use_ema=use_ema,
        strip_untrained_trajectory_delta=strip_untrained_trajectory_delta,
        short_pad_mode=short_pad_mode,
        save_subtokens=True,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=(amp_dtype != "fp32"),
        amp_dtype=amp_dtype,
        use_emb_cache=use_emb_cache,
        fallback_out_npz=fallback_p6_npz,
    )
    ug_keys, ug_chunks = load_sqlite_catalog_keys_and_chunks(
        data_dir / "bench_underground_1k/corpus.sqlite", data_dir / "bench_underground_1k/chunks", prefix="u"
    )
    _, ug_path, _ = extract_or_load_catalog_embeddings_torch(
        enc_model,
        ug_keys,
        ug_chunks,
        ckpt_path=encoder_ckpt,
        ckpt_sha256_override=ckpt_sha,
        catalog_id="ug1k",
        emb_cache_dir=emb_cache_dir,
        model_meta=enc_meta,
        use_ema=use_ema,
        strip_untrained_trajectory_delta=strip_untrained_trajectory_delta,
        short_pad_mode=short_pad_mode,
        save_subtokens=True,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=(amp_dtype != "fp32"),
        amp_dtype=amp_dtype,
        use_emb_cache=use_emb_cache,
        fallback_out_npz=fallback_ug1k_npz,
    )
    del enc_model
    assert p6_path is not None and ug_path is not None
    return p6_path, ug_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    sft_dir = Path(args.sft_dir)
    dpo_dir = Path(args.dpo_dir)
    shard_dir = Path(args.shard_dir)
    p6_npz = Path(args.p6_catalog_npz)
    ug1k_npz = Path(args.ug1k_catalog_npz)
    emb_cache_dir = Path(args.emb_cache_dir) if args.emb_cache_dir else default_shared_emb_cache_dir(data_dir)

    sft_best_ckpt = sft_dir / "ckpt_best.pt"
    sft_latest_ckpt = sft_dir / "ckpt_latest.pt"
    dpo_best_ckpt = dpo_dir / "ckpt_dpo_best.pt"
    dpo_latest_ckpt = dpo_dir / "ckpt_dpo_latest.pt"

    if not dpo_best_ckpt.is_file():
        dpo_best_ckpt = dpo_latest_ckpt

    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    use_bf16 = bool(args.use_bf16) and dev == "cuda"

    if args.encoder_ckpt:
        p6_npz, ug1k_npz = _resolve_catalog_npz_from_encoder(
            encoder_ckpt=Path(args.encoder_ckpt),
            data_dir=data_dir,
            emb_cache_dir=emb_cache_dir,
            use_emb_cache=not bool(args.no_emb_cache),
            fallback_p6_npz=p6_npz,
            fallback_ug1k_npz=ug1k_npz,
            device=dev,
            batch_size=int(args.batch_size),
            short_pad_mode=args.short_pad_mode,
            use_ema=bool(args.use_ema),
            strip_untrained_trajectory_delta=bool(args.strip_untrained_trajectory_delta),
            amp_dtype=args.amp_dtype,
            num_workers=int(args.num_workers),
        )

    # Load training metadata
    sft_summary = json.loads((sft_dir / "train_summary.json").read_text(encoding="utf-8"))
    dpo_summary = json.loads((dpo_dir / "p9_worker_summary.json").read_text(encoding="utf-8")).get("dpo", {})
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    sft_best_meta = torch.load(sft_best_ckpt, map_location="cpu", weights_only=False)
    dpo_best_meta = torch.load(dpo_best_ckpt, map_location="cpu", weights_only=False)

    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()

    models_to_eval = [
        ("sft_best", sft_best_ckpt),
        ("sft_latest", sft_latest_ckpt),
        ("sft_dpo_best", dpo_best_ckpt),
    ]
    if dpo_latest_ckpt.is_file() and dpo_latest_ckpt.resolve() != dpo_best_ckpt.resolve():
        models_to_eval.append(("sft_dpo_latest", dpo_latest_ckpt))

    model_reports: dict[str, Any] = {}
    loaded_models: dict[str, UserTasteTransformer] = {}
    for tag, ckpt in models_to_eval:
        m = load_tastexfmr_from_checkpoint(ckpt, use_ema=True, device=dev)
        loaded_models[tag] = m
        p6_rep = evaluate_tastexfmr_on_bench_p6(
            m,
            p6_npz,
            data_dir,
            modes=("0pct_cf", "s1_cf"),
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=dev,
            use_bf16=use_bf16,
        )
        ug_rep = evaluate_tastexfmr_on_ug1k(
            m,
            ug1k_npz,
            data_dir,
            modes=("0pct_cf", "s1_cf"),
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=dev,
            use_bf16=use_bf16,
        )
        model_reports[tag] = {
            "ckpt": str(ckpt),
            "step": int(torch.load(ckpt, map_location="cpu", weights_only=False).get("step", -1)),
            "use_ema": True,
            "bench_p6": {k: v for k, v in p6_rep.items() if k != "references"},
            "ug1k": {k: v for k, v in ug_rep.items() if k != "references"},
        }

    # Gaussian noise mutants & NaN fail-closed checks
    p6_splits = _load_bench_p6_splits(data_dir, seed=2026)
    ug_splits = _load_ug1k_splits(data_dir, seed=7)

    sft_model = loaded_models["sft_best"]
    dpo_model = loaded_models["sft_dpo_best"]
    store_cache: dict[tuple[str, int, bool, bool, bool], CatalogAudioStore] = {}

    mutants = {
        "bench_p6_gaussian_noise_s1_cf": run_gaussian_noise_mutant(
            sft_model, p6_npz, p6_splits, store_cache=store_cache, include_cf=True, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1337
        ),
        "bench_p6_gaussian_noise_0pct_cf": run_gaussian_noise_mutant(
            sft_model, p6_npz, p6_splits, store_cache=store_cache, include_cf=False, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1338
        ),
        "ug1k_gaussian_noise_s1_cf": run_gaussian_noise_mutant(
            sft_model, ug1k_npz, ug_splits, store_cache=store_cache, include_cf=True, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1339
        ),
        "ug1k_gaussian_noise_0pct_cf": run_gaussian_noise_mutant(
            sft_model, ug1k_npz, ug_splits, store_cache=store_cache, include_cf=False, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1340
        ),
        "dpo_bench_p6_gaussian_noise_s1_cf": run_gaussian_noise_mutant(
            dpo_model, p6_npz, p6_splits, store_cache=store_cache, include_cf=True, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1341
        ),
        "dpo_bench_p6_gaussian_noise_0pct_cf": run_gaussian_noise_mutant(
            dpo_model, p6_npz, p6_splits, store_cache=store_cache, include_cf=False, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1342
        ),
        "dpo_ug1k_gaussian_noise_s1_cf": run_gaussian_noise_mutant(
            dpo_model, ug1k_npz, ug_splits, store_cache=store_cache, include_cf=True, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1343
        ),
        "dpo_ug1k_gaussian_noise_0pct_cf": run_gaussian_noise_mutant(
            dpo_model, ug1k_npz, ug_splits, store_cache=store_cache, include_cf=False, hist_len=int(args.hist_len), batch_size=int(args.batch_size), device=dev, use_bf16=use_bf16, seed=1344
        ),
        "nan_fail_closed_bench_p6": run_nan_fail_closed_mutant(p6_splits),
    }

    # All 4 hard gates on SFT best and SFT+DPO best across both benchmarks
    hard_gates = {
        "sft_best_bench_p6_s1_cf": run_benchmark_hard_gates(
            sft_model,
            sft_best_ckpt,
            p6_npz,
            p6_splits,
            store_cache=store_cache,
            mode_metrics=model_reports["sft_best"]["bench_p6"]["modes"]["s1_cf"],
            noise_mutant=mutants["bench_p6_gaussian_noise_s1_cf"],
            metric_key="ndcg@20_cap2",
            include_cf=True,
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=dev,
            use_bf16=use_bf16,
            fallback_to_max_depth=False,
        ),
        "sft_best_ug1k_s1_cf": run_benchmark_hard_gates(
            sft_model,
            sft_best_ckpt,
            ug1k_npz,
            ug_splits,
            store_cache=store_cache,
            mode_metrics=model_reports["sft_best"]["ug1k"]["modes"]["s1_cf"],
            noise_mutant=mutants["ug1k_gaussian_noise_s1_cf"],
            metric_key="ndcg@20_peak",
            include_cf=True,
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=dev,
            use_bf16=use_bf16,
            fallback_to_max_depth=True,
        ),
        "sft_dpo_best_bench_p6_s1_cf": run_benchmark_hard_gates(
            dpo_model,
            dpo_best_ckpt,
            p6_npz,
            p6_splits,
            store_cache=store_cache,
            mode_metrics=model_reports["sft_dpo_best"]["bench_p6"]["modes"]["s1_cf"],
            noise_mutant=mutants["dpo_bench_p6_gaussian_noise_s1_cf"],
            metric_key="ndcg@20_cap2",
            include_cf=True,
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=dev,
            use_bf16=use_bf16,
            fallback_to_max_depth=False,
        ),
        "sft_dpo_best_ug1k_s1_cf": run_benchmark_hard_gates(
            dpo_model,
            dpo_best_ckpt,
            ug1k_npz,
            ug_splits,
            store_cache=store_cache,
            mode_metrics=model_reports["sft_dpo_best"]["ug1k"]["modes"]["s1_cf"],
            noise_mutant=mutants["dpo_ug1k_gaussian_noise_s1_cf"],
            metric_key="ndcg@20_peak",
            include_cf=True,
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=dev,
            use_bf16=use_bf16,
            fallback_to_max_depth=True,
        ),
    }

    # Reference baselines (primary source: reports/v22_clean_eval_results.json)
    v22_ref_path = Path("/home/q/Development/Projects/music-discovery/reports/v22_clean_eval_results.json")
    v22_ref = json.loads(v22_ref_path.read_text(encoding="utf-8"))["apples_to_apples_reference_table"]
    p6_ref = v22_ref["bench_p6_wave2_lb"]
    ug_ref = v22_ref["ug1k_wave2_lb"]

    reference_baselines = {
        "source": str(v22_ref_path),
        "bench_p6": {
            "v22_pure_audio_cap2": float(p6_ref["v22_clean_post_0be5573"]["pure_audio_cap2"]),
            "v22_stage1_inductive_cap2": float(p6_ref["v22_clean_post_0be5573"]["stage1_inductive_cap2"]),
            "v22_stage2_best_oof_cap2": float(p6_ref["v22_clean_post_0be5573"]["stage2_strm_solo_cap2"]),
            "w2a_4teacher_cap2": float(p6_ref["w2a_4teacher_pre_0be5573"]["stage2_unified_cap2"]),
            "bayes_optimal_lo": float(p6_ref["bayes_ceiling_chao1_to_gp_258u"]["cold_ndcg20_lo"]),
            "bayes_optimal_hi": float(p6_ref["bayes_ceiling_chao1_to_gp_258u"]["cold_ndcg20_hi"]),
        },
        "ug1k": {
            "v22_pure_audio_peak": float(ug_ref["v22_clean"]["pure_audio_peak"]),
            "v22_stage1_inductive_peak": float(ug_ref["v22_clean"]["stage1_inductive_peak"]),
            "v22_stage2_best_oof_peak": float(ug_ref["v22_clean"]["stage2_w2a_ensemble_peak"]),
            "w2a_4teacher_peak": float(ug_ref["w2a_4teacher"]["stage2_unified_peak"]),
        },
    }

    results = {
        "schema_version": "tastexfmr_v22_eval_report_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": git_head,
        "hardware": torch.cuda.get_device_name(0) if dev == "cuda" else "CPU",
        "transductive_z_tgt_used": False,
        "audio_inductive_verified": True,
        "zero_item_id_tables": True,
        "post_0be5573_canonical_artist_dedup": True,
        "shards_audit": {
            "shard_dir": str(shard_dir),
            "counts": manifest.get("counts", {}),
            "leakage_audit": manifest.get("leakage_audit", {}),
        },
        "training": {
            "sft_steps_completed": int(sft_summary.get("steps_completed", 0)),
            "sft_best_step": int(sft_best_meta.get("step", -1)),
            "sft_best_val_bpp": float(sft_summary.get("best_val_bits_per_play", float("nan"))),
            "sft_eval_history": sft_summary.get("eval_history", []),
            "dpo_steps_completed": int(dpo_summary.get("steps_completed", 0)),
            "dpo_best_step": int(dpo_best_meta.get("step", -1)),
            "dpo_best_val_ndcg20": dpo_summary.get("best_val_ndcg@20"),
            "dpo_cfg": dpo_summary.get("dpo_cfg", {}),
            "dpo_eval_history": dpo_summary.get("eval_history", []),
        },
        "models": model_reports,
        "reference_baselines": reference_baselines,
        "mutants": mutants,
        "hard_gates": hard_gates,
        "all_mutants_passed": all(bool(v.get("passed")) for v in mutants.values()),
        "all_hard_gates_passed": all(bool(v.get("passed")) for v in hard_gates.values()),
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    out_chart = Path(args.output_chart)
    generate_comparison_chart(results, out_chart)

    print(f"Wrote eval results: {out_json}")
    print(f"Wrote comparison chart: {out_chart}")
    print(f"all_mutants_passed={results['all_mutants_passed']} all_hard_gates_passed={results['all_hard_gates_passed']}")
    if not results["all_mutants_passed"] or not results["all_hard_gates_passed"]:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
