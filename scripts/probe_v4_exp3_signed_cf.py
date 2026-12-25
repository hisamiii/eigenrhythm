#!/usr/bin/env python3
"""$0 CU CPU Falsification Probe for V4 Experiment 3 (Signed-CF B^- + 2-Hop Bandpass + Whitening/P_eb).

Runs 100% on CPU (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`, `?mode=ro` SQLite,
ZERO access to sealed `final_test`, low peak RSS <= 4 GiB << 12 GiB cap) against existing on-disk
`40k` LB `RDLAE` / `#622b` / `#714` eval artifacts.

Exploits exact linear additivity of `EigenRhythmUnifiedV3.score_components` to precompute the
unchanged 6 audio views (`mu_s, mu_m, mert_s, clap2_s, clap2_l_s, cf_enc_s`) ONCE per
`(prec_mode, eb_prec_power)` in the outer loop (keeping only 1 audio-component tuple resident in
RAM at a time, verified via runtime parity assertion `max_abs_diff < 1e-4` against full 8-view
scoring).

Measures exact before-vs-after deltas on:
  (a) strict 5-fold 0-play-artist NDCG@20 (`bench_p6`),
  (b) `bench_p6` + `ug1k` global `ROC-AUC`, `cold_ndcg@20`, `uug_ndcg@20`, `long_tail_ndcg@20`,
      and `coverage@20`, across `cf_whiten_eps_ratio in (0.005, 0.02, 0.03, 0.05)` and
      `eb_prec_power in (1.0, 0.5)` (evaluated on BOTH raw `P_eb` `cond ~ 65 -> 8.1` AND debiased `P_eb`),
  (c) signed `B_ij < 0` + 2-hop bandpass (`alpha = 0.25`) impact,
  (d) honest PASS/FAIL verdict against every Exp 3 falsification gate (`>= +35 bps` 5-fold 0-play,
      `>= +120 bps` ROC-AUC recovery, `>= +15%` Long-Tail without hurting top-20 `ug1k`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

# Enforce CPU-only execution before any backend init
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

from eigenrhythm.bench.bench_1k_p6 import (
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    assert_depth_variance_flat,
    eval_bench_p6,
    eval_strict_5fold,
)
from eigenrhythm.bench.external_lb_cf import (
    _extract_symmetric_topk_pairs,
    _positive_symmetric_spectral_embedding,
    apply_bandpass_2hop_augmentation,
    compute_exposure_background_gram,
    compute_external_rdlae_fease_matrix,
    fit_debiased_taste_precision,
    fit_external_taste_precision,
)
from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids, load_fast_pack
from eigenrhythm.bench.phase6g import make_p6g_v3_config
from eigenrhythm.bench.phase7_eval import _l2_norm
from eigenrhythm.bench.underground_1k.evaluate import evaluate_ug1k_model, load_ug1k_corpus
from eigenrhythm.bench.v2_inductive_eval import (
    build_rich_encoder_views,
    fit_whiten_allow_only,
    get_cf_projector_audio_inputs,
    make_stage1_specs_with_optional_heads,
    run_random_noise_inductive_mutant_p6,
    sample_ug1k_ext_users,
)
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    train_attentive_stats_cf_projector,
)
from eigenrhythm.model.whitening import precision_condition_number


DEFAULT_MAIN_REPO = Path("/home/q/Development/Projects/music-discovery")
DEFAULT_P6_EMB_622B = (
    DEFAULT_MAIN_REPO
    / "outputs/step2_gradcache_cotrain_v2/eval_emb_cache"
    / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz"
)
DEFAULT_UG1K_EMB_622B = (
    DEFAULT_MAIN_REPO
    / "outputs/step2_gradcache_cotrain_v2/eval_emb_cache"
    / "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz"
)
DEFAULT_P6_VIEWS_CACHE = DEFAULT_MAIN_REPO / "outputs/p01_whitening_reeval/.cache_p6_views_p01.npz"
DEFAULT_UG1K_VIEWS_CACHE = DEFAULT_MAIN_REPO / "outputs/p01_whitening_reeval/.cache_ug1k_views_p01.npz"

# Only keys required for Stage-1 scoring + AttentiveStatsCFProjector (drops 600MB-1GB unused 3-chunk/K-token tensors!)
STAGE1_VIEW_KEYS: frozenset[str] = frozenset({
    "mu_s", "r_mu_s", "mu_m", "r_mu_m", "mu_st", "r_mu_st",
    "mert_s", "r_mert_s", "mert_m", "r_mert_m", "mert_std", "r_mert_std",
    "clap2_s", "r_clap2_s", "clap2_m", "r_clap2_m", "clap2_st", "r_clap2_st",
    "omar_w", "r_omar_w", "omar_k_st", "r_omar_k_st",
    "stems_w", "r_stems_w", "dyn_stem_traj_w",
    "acoustic_mrl_w", "r_acoustic_mrl_w",
    "clap2_l_s", "r_clap2_l_s",
    "cf_enc_s", "r_cf_enc_s",
})


def _rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _log(msg: str) -> None:
    print(f"[v4-exp3-probe rss={_rss_gib():.2f}GiB] {msg}", flush=True)


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def _spec_weight_sum(specs: list[UnifiedViewSpec]) -> float:
    return float(sum(float(sp.w_ridge) + float(sp.w_local) + float(sp.w_csls) for sp in specs))


def _score_with_cached_audio(
    cf_specs: list[UnifiedViewSpec],
    audio_tr: np.ndarray,
    audio_ar: np.ndarray,
    w_audio: float,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    arts: np.ndarray,
    cfg_v3: Any,
) -> np.ndarray:
    """Exact linear combination of freshly scored `(cf_s, cf_m)` + precomputed audio views."""
    u_cf = EigenRhythmUnifiedV3(cf_specs, cfg_v3, device="cpu")
    cf_tr, cf_ar = u_cf.score_components(user_items, arts, compute_artist_coherence=True)
    assert cf_ar is not None
    w_cf = _spec_weight_sum(cf_specs)
    w_tot = w_cf + float(w_audio)
    tr_mix = ((w_cf * cf_tr + float(w_audio) * audio_tr) / w_tot).astype(np.float32)
    ar_mix = ((w_cf * cf_ar + float(w_audio) * audio_ar) / w_tot).astype(np.float32)
    return combine_track_and_artist_coherence(tr_mix, ar_mix, arts, beta=0.35, tau=2.0, variance_preserve=True)


def _load_or_build_views(
    views_cache: Path,
    emb_npz: Path,
    raw_loudness: np.ndarray,
    *,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    if views_cache.exists():
        _log(f"loading cached P0-1 #622b Stage-1 views from {views_cache}")
        with np.load(views_cache, allow_pickle=False) as d:
            return {k: np.asarray(d[k], dtype=np.float32) for k in d.files if k in STAGE1_VIEW_KEYS}
    _log(f"building P0-1 #622b views from {emb_npz}")
    views, _, _ = build_rich_encoder_views(
        emb_npz,
        raw_loudness=raw_loudness,
        include_cf_enc=True,
        use_trajectory=True,
        device="cpu",
        seed=seed,
    )
    return {k: v for k, v in views.items() if k in STAGE1_VIEW_KEYS}


def _build_shared_graph_artifacts(
    ext_npz: Path,
    *,
    exclude_track_ids: set[int] | None,
    exclude_artist_ids: set[int] | None,
    exclude_user_ids: set[int] | None,
    track_artist_id_override: np.ndarray | None = None,
    woodbury_rank: int = 0,
    top_k_per_track: int = 35,
    neg_top_k_per_track: int = 16,
    bandpass_alpha: float = 0.25,
    svd_dim: int = 384,
    seed: int = 7,
) -> dict[str, Any]:
    """Compute `B_signed` ONCE (with in-place peak-RAM hygiene) and derive 1-hop, 2-hop bandpass, and `B^-` edges."""
    t0 = time.perf_counter()
    B_mat, allow_track, track_artist_id, meta = compute_external_rdlae_fease_matrix(
        ext_npz,
        exclude_track_ids=exclude_track_ids,
        exclude_artist_ids=exclude_artist_ids,
        exclude_user_ids=exclude_user_ids,
        track_artist_id_override=track_artist_id_override,
        ease_l2=25.0,
        prop_alpha=0.65,
        rdlae_xi=0.45,
        woodbury_rank=woodbury_rank,
        seed=seed,
    )
    B_signed = (0.5 * (B_mat + B_mat.T)).astype(np.float32)
    del B_mat
    gc.collect()
    B_signed[track_artist_id[:, None] == track_artist_id[None, :]] = 0.0
    if not allow_track.all():
        B_signed[~allow_track, :] = 0.0
        B_signed[:, ~allow_track] = 0.0
    np.fill_diagonal(B_signed, 0.0)

    # 1. Negative conditional edges (B_ij < 0)
    B_neg = np.maximum(-B_signed, 0.0)
    neg_pairs, neg_weights = _extract_symmetric_topk_pairs(
        B_neg, allow_track, int(neg_top_k_per_track), threshold=1e-4
    )
    del B_neg
    gc.collect()

    # 2. 1-hop positive graph in-place (avoids extra 1.2 GB allocation on ug1k!)
    np.maximum(B_signed, 0.0, out=B_signed)
    B_pos1 = B_signed
    pairs_1h, weights_1h = _extract_symmetric_topk_pairs(
        B_pos1, allow_track, int(top_k_per_track), threshold=1e-4
    )
    svd_mask_1h = (B_pos1.sum(axis=1) > 1e-3) & allow_track
    svd_1h = _positive_symmetric_spectral_embedding(
        B_pos1, svd_dim=svd_dim, mask=svd_mask_1h, seed=seed, device="cpu"
    )

    # 3. 2-hop hub-normalized bandpass positive graph
    B_pos2 = apply_bandpass_2hop_augmentation(
        B_pos1,
        alpha=float(bandpass_alpha),
        allow_track=allow_track,
        track_artist_id=track_artist_id,
    )
    del B_pos1, B_signed
    gc.collect()
    pairs_2h, weights_2h = _extract_symmetric_topk_pairs(
        B_pos2, allow_track, int(top_k_per_track), threshold=1e-4
    )
    svd_mask_2h = (B_pos2.sum(axis=1) > 1e-3) & allow_track
    svd_2h = _positive_symmetric_spectral_embedding(
        B_pos2, svd_dim=svd_dim, mask=svd_mask_2h, seed=seed, device="cpu"
    )
    del B_pos2
    gc.collect()

    excl_t = set(int(x) for x in (exclude_track_ids or ()))
    excl_a = set(int(x) for x in (exclude_artist_ids or ()))
    for label, p_arr in (("pairs_1h", pairs_1h), ("pairs_2h", pairs_2h), ("neg_pairs", neg_pairs)):
        if len(p_arr) == 0:
            continue
        flat = p_arr.ravel()
        if excl_t:
            assert set(int(x) for x in flat).isdisjoint(excl_t), f"LEAKAGE in {label} (tracks)"
        if excl_a:
            assert set(int(track_artist_id[x]) for x in flat).isdisjoint(excl_a), f"LEAKAGE in {label} (artists)"
        assert np.all(track_artist_id[p_arr[:, 0]] != track_artist_id[p_arr[:, 1]]), f"same-artist in {label}"

    dt = time.perf_counter() - t0
    _log(
        f"shared RDLAE built in {dt:.1f}s (N={len(track_artist_id)}, "
        f"pos1={len(pairs_1h)}, pos2={len(pairs_2h)}, neg={len(neg_pairs)})"
    )
    return {
        "pairs_1h": pairs_1h,
        "weights_1h": weights_1h,
        "svd_1h": svd_1h,
        "svd_mask_1h": svd_mask_1h,
        "pairs_2h": pairs_2h,
        "weights_2h": weights_2h,
        "svd_2h": svd_2h,
        "svd_mask_2h": svd_mask_2h,
        "neg_pairs": neg_pairs,
        "neg_weights": neg_weights,
        "allow_track": allow_track,
        "meta": meta,
        "build_s": round(dt, 2),
    }


def _train_or_load_raw_projector(
    cache_file: Path,
    cf_inputs: list[np.ndarray],
    anchor_idx: tuple[int, ...],
    arts: np.ndarray,
    pairs: np.ndarray,
    weights: np.ndarray,
    svd_target: np.ndarray,
    svd_mask: np.ndarray,
    *,
    neg_pairs: np.ndarray | None = None,
    neg_weights: np.ndarray | None = None,
    neg_pair_weight: float = 0.0,
    proj_dim: int = 512,
    steps: int = 500,
    batch_size: int = 256,
    neg_batch_size: int = 128,
    seed: int = 7,
    return_model: bool = False,
) -> tuple[np.ndarray, Any | None, float]:
    if cache_file.exists() and not return_model:
        with np.load(cache_file, allow_pickle=False) as d:
            arr = np.asarray(d["cf_raw"], dtype=np.float32)
            if arr.shape == (len(arts), proj_dim):
                _log(f"reused cached raw projector {cache_file.name}")
                return arr, None, 0.0
    t0 = time.perf_counter()
    model, cf_raw = train_attentive_stats_cf_projector(
        cf_inputs,
        pairs,
        weights,
        arts,
        anchor_indices=anchor_idx,
        svd_target=svd_target,
        svd_mask=svd_mask,
        neg_pairs=neg_pairs,
        neg_weights=neg_weights,
        neg_pair_weight=float(neg_pair_weight),
        proj_dim=proj_dim,
        steps=steps,
        batch_size=batch_size,
        neg_batch_size=neg_batch_size,
        lr=1.5e-3,
        geo_weight=0.25,
        svd_weight=0.40,
        noise_std=0.12,
        device="cpu",
        seed=seed,
    )
    dt = time.perf_counter() - t0
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, cf_raw=cf_raw.astype(np.float32))
    _log(f"trained {cache_file.name} ({steps} steps, bs={batch_size}, neg_w={neg_pair_weight}) in {dt:.1f}s")
    return cf_raw, (model if return_model else None), dt


def _fit_precision_fn(
    emb: np.ndarray,
    ext_npz: Path,
    *,
    prec_mode: str,
    eb_prec_power: float,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    exclude_user_ids: set[int] | None = None,
    seed: int = 7,
) -> np.ndarray:
    if prec_mode == "raw_peb":
        return fit_external_taste_precision(
            emb,
            ext_npz,
            exclude_track_ids=exclude_track_ids,
            exclude_artist_ids=exclude_artist_ids,
            exclude_user_ids=exclude_user_ids,
            max_users=25000,
            eb_prec_power=float(eb_prec_power),
            seed=seed,
        )
    if prec_mode == "debiased_peb":
        return fit_debiased_taste_precision(
            emb,
            ext_npz,
            exclude_track_ids=exclude_track_ids,
            exclude_artist_ids=exclude_artist_ids,
            exclude_user_ids=exclude_user_ids,
            max_users=25000,
            eb_prec_power=float(eb_prec_power),
            seed=seed,
        )
    raise ValueError(f"Unknown prec_mode={prec_mode!r}")


def _precompute_audio_components(
    views: dict[str, np.ndarray],
    precs: dict[str, np.ndarray],
    bg_grams: dict[str, np.ndarray],
    user_items_list: list[list[tuple[np.ndarray, np.ndarray]]],
    arts: np.ndarray,
    cfg_v3: Any,
    audio_loo_cache: dict[tuple[str, int, bytes], np.ndarray],
    audio_loo_rhub_cache: dict[tuple[str, int, bytes], np.ndarray],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Precompute `(tr, ar)` for the 6 audio views ONCE using exact `make_stage1_specs_with_optional_heads` weights."""
    n_tracks = len(arts)
    dummy_cf = np.zeros((n_tracks, 4), dtype=np.float32)
    dummy_r = np.zeros(n_tracks, dtype=np.float32)
    full_specs = make_stage1_specs_with_optional_heads(
        dummy_cf, dummy_r, dummy_cf, dummy_r,
        views, precs, bg_grams, clap2_l_weight=0.10, cf_enc_weight=0.12,
    )
    au_specs = [sp for sp in full_specs if sp.name not in ("cf_s", "cf_m")]
    w_au = _spec_weight_sum(au_specs)
    u_au = EigenRhythmUnifiedV3(
        au_specs, cfg_v3, device="cpu",
        precomputed_loo_cache=audio_loo_cache,
        precomputed_loo_rhub_cache=audio_loo_rhub_cache,
    )
    comps: list[tuple[np.ndarray, np.ndarray]] = []
    for u_items in user_items_list:
        tr, ar = u_au.score_components(u_items, arts, compute_artist_coherence=True)
        assert ar is not None
        comps.append((tr, ar))
    return comps, w_au


def _make_cf_only_specs(
    cf_s: np.ndarray,
    r_cf_s: np.ndarray,
    cf_m: np.ndarray,
    r_cf_m: np.ndarray,
    views: dict[str, np.ndarray],
    prec_cf: dict[str, np.ndarray],
    bg_cf: dict[str, np.ndarray],
) -> list[UnifiedViewSpec]:
    full = make_stage1_specs_with_optional_heads(
        cf_s, r_cf_s, cf_m, r_cf_m,
        views, prec_cf, bg_cf, clap2_l_weight=0.10, cf_enc_weight=0.12,
    )
    return [sp for sp in full if sp.name in ("cf_s", "cf_m")]


def _eval_p6_config(
    label: str,
    cf_raw: np.ndarray,
    views: dict[str, np.ndarray],
    arts: np.ndarray,
    eval_users: list[dict[str, Any]],
    c_train_items: list[tuple[np.ndarray, np.ndarray]],
    r6_train_items: list[tuple[np.ndarray, np.ndarray]],
    held_r6: np.ndarray,
    held_r6_set: set[int],
    allow_r6: np.ndarray,
    train_w2_npz: Path,
    val_local_set: set[int],
    pop_p6: np.ndarray,
    plays_p6: np.ndarray,
    lt_mask: np.ndarray,
    neutral: np.ndarray,
    track_dom_genre: np.ndarray,
    cfg_v3: Any,
    au_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
    *,
    cf_eps: float,
    prec_mode: str,
    eb_prec_power: float,
    proj_dim: int = 512,
    seed: int = 7,
    verify_parity_precs: dict[str, np.ndarray] | None = None,
    verify_parity_bg: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cf_eps_m = max(0.04, float(cf_eps))
    cf_main_s, _ = fit_whiten_allow_only(cf_raw, k=proj_dim, eps_ratio=float(cf_eps), power=0.50, seed=seed)
    cf_main_m, _ = fit_whiten_allow_only(cf_raw, k=proj_dim, eps_ratio=cf_eps_m, power=0.50, seed=seed + 1)
    r_cf_main_s = compute_csls_hubness(cf_main_s, 20, device="cpu")
    r_cf_main_m = compute_csls_hubness(cf_main_m, 20, device="cpu")

    cf_r6_s, _ = fit_whiten_allow_only(cf_raw, allow_mask=allow_r6, k=proj_dim, eps_ratio=float(cf_eps), power=0.50, seed=seed + 10)
    cf_r6_m, _ = fit_whiten_allow_only(cf_raw, allow_mask=allow_r6, k=proj_dim, eps_ratio=cf_eps_m, power=0.50, seed=seed + 11)
    r_cf_r6_s = compute_csls_hubness(cf_r6_s, 20, device="cpu", ref_mask=allow_r6)
    r_cf_r6_m = compute_csls_hubness(cf_r6_m, 20, device="cpu", ref_mask=allow_r6)

    prec_m_cf = {
        "cf_s": _fit_precision_fn(cf_main_s, train_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_user_ids=val_local_set, seed=seed),
        "cf_m": _fit_precision_fn(cf_main_m, train_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_user_ids=val_local_set, seed=seed),
    }
    cond_cf_s = precision_condition_number(prec_m_cf["cf_s"])
    cond_cf_m = precision_condition_number(prec_m_cf["cf_m"])

    prec_r_cf = {
        "cf_s": _fit_precision_fn(cf_r6_s, train_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_track_ids=held_r6_set, exclude_user_ids=val_local_set, seed=seed + 10),
        "cf_m": _fit_precision_fn(cf_r6_m, train_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_track_ids=held_r6_set, exclude_user_ids=val_local_set, seed=seed + 10),
    }
    bg_m_cf = {
        "cf_s": compute_exposure_background_gram(cf_main_s, pop_p6, eta=0.45),
        "cf_m": compute_exposure_background_gram(cf_main_m, pop_p6, eta=0.45),
    }
    bg_r_cf = {
        "cf_s": compute_exposure_background_gram(cf_r6_s, pop_p6, eta=0.45, allow_mask=allow_r6),
        "cf_m": compute_exposure_background_gram(cf_r6_m, pop_p6, eta=0.45, allow_mask=allow_r6),
    }

    cf_specs_m = _make_cf_only_specs(cf_main_s, r_cf_main_s, cf_main_m, r_cf_main_m, views, prec_m_cf, bg_m_cf)
    cf_specs_r = _make_cf_only_specs(cf_r6_s, r_cf_r6_s, cf_r6_m, r_cf_r6_m, views, prec_r_cf, bg_r_cf)
    au_c_tr, au_c_ar, au_r_tr, au_r_ar, w_au = au_tuple

    s_c = _score_with_cached_audio(cf_specs_m, au_c_tr, au_c_ar, w_au, c_train_items, arts, cfg_v3)
    s_r = _score_with_cached_audio(cf_specs_r, au_r_tr, au_r_ar, w_au, r6_train_items, arts, cfg_v3)

    if verify_parity_precs is not None and verify_parity_bg is not None:
        full_p = {**verify_parity_precs, **prec_m_cf}
        full_bg = {**verify_parity_bg, **bg_m_cf}
        full_specs = make_stage1_specs_with_optional_heads(
            cf_main_s, r_cf_main_s, cf_main_m, r_cf_main_m,
            views, full_p, full_bg, clap2_l_weight=0.10, cf_enc_weight=0.12,
        )
        u_ref = EigenRhythmUnifiedV3(full_specs, cfg_v3, device="cpu")
        s_ref = combine_track_and_artist_coherence(
            *u_ref.score_components(c_train_items[:16], arts, compute_artist_coherence=True),
            arts, beta=0.35, tau=2.0, variance_preserve=True,
        )
        diff = float(np.max(np.abs(s_c[:16] - s_ref)))
        assert diff < 1e-4, f"Cached-audio parity violation: max_abs_diff={diff:.3e}"
        _log(f"verified cached-audio exact parity vs full 8-view: max_abs_diff={diff:.2e}")

    ctx = {
        "arts": arts, "eval_users": eval_users, "plays_p6": plays_p6, "lt_mask": lt_mask,
        "neutral_emb": neutral, "track_dom_genre": track_dom_genre, "held_r6": held_r6,
        "base_scores": s_c, "r6_eval_ctx": {"base_scores": s_r},
    }
    pl = CallableRankerPlugin(label, lambda c: c["base_scores"])
    res_cap2 = eval_bench_p6(pl, ctx, cap=2, n_boot=20, enforce_depth_gate=True)
    res_peak = eval_bench_p6(pl, ctx, cap=None, n_boot=20, enforce_depth_gate=True)
    dt = time.perf_counter() - t0
    out = {
        "label": label,
        "cf_whiten_eps_ratio": float(cf_eps),
        "cf_whiten_eps_ratio_m": float(cf_eps_m),
        "prec_mode": prec_mode,
        "eb_prec_power": float(eb_prec_power),
        "cond_peb_cf_s": round(cond_cf_s, 3),
        "cond_peb_cf_m": round(cond_cf_m, 3),
        "cold_ndcg20_cap2": round(float(res_cap2["cold_ndcg@20"]["mean"]), 5),
        "cold_ndcg20_peak": round(float(res_peak["cold_ndcg@20"]["mean"]), 5),
        "roc_auc": round(float(res_cap2["roc_auc"]), 5),
        "long_tail_ndcg20_cap2": round(float(res_cap2["long_tail_ndcg@20"]), 5),
        "long_tail_ndcg20_peak": round(float(res_peak["long_tail_ndcg@20"]), 5),
        "coverage20_cap2": round(float(res_cap2["coverage@20"]), 5),
        "coverage20_peak": round(float(res_peak["coverage@20"]), 5),
        "sticky_ndcg20_cap2": round(float(res_cap2["sticky_ndcg@20"]), 5),
        "ips_cold_ndcg20_cap2": round(float(res_cap2["ips_cold_ndcg@20"]), 5),
        "r6_ndcg20_cap2": round(float(res_cap2["r6_ndcg@20"]), 5),
        "depth_gate_passed": bool(res_cap2["depth_gate"]["passed"]),
        "depth_gate_ratio": float(res_cap2["depth_gate"]["ratio"]),
        "elapsed_s": round(dt, 2),
    }
    _log(
        f"p6[{label}] eps={cf_eps} {prec_mode} p={eb_prec_power} cond={cond_cf_s:.1f} | "
        f"cap2={out['cold_ndcg20_cap2']:.5f} peak={out['cold_ndcg20_peak']:.5f} "
        f"auc={out['roc_auc']:.5f} lt={out['long_tail_ndcg20_cap2']:.5f} cov={out['coverage20_cap2']:.4f} ({dt:.1f}s)"
    )
    return out


def _eval_p6_5fold_config(
    label: str,
    fold_raws: list[np.ndarray],
    fold_meta: list[dict[str, Any]],
    views: dict[str, np.ndarray],
    arts: np.ndarray,
    train_w2_npz: Path,
    val_local_set: set[int],
    pop_p6: np.ndarray,
    plays_p6: np.ndarray,
    cfg_v3: Any,
    fold_audio_comps: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    cf_eps: float,
    prec_mode: str,
    eb_prec_power: float,
    proj_dim: int = 512,
    seed: int = 7,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cf_eps_m = max(0.04, float(cf_eps))
    folds_5f: list[dict[str, Any]] = []
    for fi, (cf_f_raw, fm, (au_tr, au_ar, w_au)) in enumerate(zip(fold_raws, fold_meta, fold_audio_comps)):
        held_a = fm["held_a"]
        f_allow = fm["f_allow"]
        f_excl_t = fm["f_excl_tracks"]
        cf_fs, _ = fit_whiten_allow_only(cf_f_raw, allow_mask=f_allow, k=proj_dim, eps_ratio=float(cf_eps), power=0.50, seed=seed + 100 + fi)
        cf_fm, _ = fit_whiten_allow_only(cf_f_raw, allow_mask=f_allow, k=proj_dim, eps_ratio=cf_eps_m, power=0.50, seed=seed + 200 + fi)
        r_cf_fs = compute_csls_hubness(cf_fs, 20, device="cpu", ref_mask=f_allow)
        r_cf_fm = compute_csls_hubness(cf_fm, 20, device="cpu", ref_mask=f_allow)

        prec_cf = {
            "cf_s": _fit_precision_fn(
                cf_fs, train_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power,
                exclude_track_ids=f_excl_t, exclude_artist_ids=held_a, exclude_user_ids=val_local_set, seed=seed + 300 + fi,
            ),
            "cf_m": _fit_precision_fn(
                cf_fm, train_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power,
                exclude_track_ids=f_excl_t, exclude_artist_ids=held_a, exclude_user_ids=val_local_set, seed=seed + 300 + fi,
            ),
        }
        bg_cf = {
            "cf_s": compute_exposure_background_gram(cf_fs, pop_p6, eta=0.45, allow_mask=f_allow),
            "cf_m": compute_exposure_background_gram(cf_fm, pop_p6, eta=0.45, allow_mask=f_allow),
        }
        cf_specs = _make_cf_only_specs(cf_fs, r_cf_fs, cf_fm, r_cf_fm, views, prec_cf, bg_cf)
        sc_f = _score_with_cached_audio(cf_specs, au_tr, au_ar, w_au, fm["f_items"], arts, cfg_v3)
        folds_5f.append({"base_scores": sc_f, "pools": fm["f_pools"], "tgts": fm["f_tgts"], "sticky": fm["f_sticky"]})

    pl_5f = CallableRankerPlugin(label, lambda c: c["base_scores"])
    f5_ctx = {"arts": arts, "plays": plays_p6, "folds": folds_5f}
    res_cap2 = eval_strict_5fold(pl_5f, f5_ctx, cap=2)
    res_peak = eval_strict_5fold(pl_5f, f5_ctx, cap=None)
    dt = time.perf_counter() - t0
    out = {
        "label": label,
        "cf_whiten_eps_ratio": float(cf_eps),
        "prec_mode": prec_mode,
        "eb_prec_power": float(eb_prec_power),
        "cold_ndcg20_cap2": float(res_cap2["cold_ndcg@20"]),
        "cold_ndcg20_peak": float(res_peak["cold_ndcg@20"]),
        "sticky_ndcg20_cap2": float(res_cap2["sticky_ndcg@20"]),
        "ips_ndcg20_cap2": float(res_cap2["ips_ndcg@20"]),
        "hit20_cap2": float(res_cap2["hit@20"]),
        "n_evals": int(res_cap2["n_evals"]),
        "elapsed_s": round(dt, 2),
    }
    _log(
        f"5fold[{label}] eps={cf_eps} {prec_mode} p={eb_prec_power} | "
        f"cap2={out['cold_ndcg20_cap2']:.5f} peak={out['cold_ndcg20_peak']:.5f} "
        f"sticky={out['sticky_ndcg20_cap2']:.5f} ({dt:.1f}s)"
    )
    return out


def _eval_ug1k_config(
    label: str,
    cf_raw: np.ndarray,
    views: dict[str, np.ndarray],
    corpus: dict[str, Any],
    arts: np.ndarray,
    neutral: np.ndarray,
    held_r6_ug: set[int],
    allow_r6: np.ndarray,
    ext_w2_npz: Path,
    ug_val_user_ids: set[int],
    pop_ug: np.ndarray,
    cfg_ug: Any,
    au_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
    unseen_pools: list[np.ndarray],
    *,
    cf_eps: float,
    prec_mode: str,
    eb_prec_power: float,
    proj_dim: int = 512,
    seed: int = 7,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cf_eps_m = max(0.04, float(cf_eps))
    cf_main_s, _ = fit_whiten_allow_only(cf_raw, k=proj_dim, eps_ratio=float(cf_eps), power=0.50, seed=seed)
    cf_main_m, _ = fit_whiten_allow_only(cf_raw, k=proj_dim, eps_ratio=cf_eps_m, power=0.50, seed=seed + 1)
    r_cf_main_s = compute_csls_hubness(cf_main_s, 20, device="cpu")
    r_cf_main_m = compute_csls_hubness(cf_main_m, 20, device="cpu")

    cf_r6_s, _ = fit_whiten_allow_only(cf_raw, allow_mask=allow_r6, k=proj_dim, eps_ratio=float(cf_eps), power=0.50, seed=seed + 10)
    cf_r6_m, _ = fit_whiten_allow_only(cf_raw, allow_mask=allow_r6, k=proj_dim, eps_ratio=cf_eps_m, power=0.50, seed=seed + 11)
    r_cf_r6_s = compute_csls_hubness(cf_r6_s, 20, device="cpu", ref_mask=allow_r6)
    r_cf_r6_m = compute_csls_hubness(cf_r6_m, 20, device="cpu", ref_mask=allow_r6)

    prec_m_cf = {
        "cf_s": _fit_precision_fn(cf_main_s, ext_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_user_ids=ug_val_user_ids, seed=seed),
        "cf_m": _fit_precision_fn(cf_main_m, ext_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_user_ids=ug_val_user_ids, seed=seed),
    }
    cond_cf_s = precision_condition_number(prec_m_cf["cf_s"])

    prec_r_cf = {
        "cf_s": _fit_precision_fn(cf_r6_s, ext_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, seed=seed + 10),
        "cf_m": _fit_precision_fn(cf_r6_m, ext_w2_npz, prec_mode=prec_mode, eb_prec_power=eb_prec_power, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, seed=seed + 10),
    }
    bg_m_cf = {
        "cf_s": compute_exposure_background_gram(cf_main_s, pop_ug, eta=0.45),
        "cf_m": compute_exposure_background_gram(cf_main_m, pop_ug, eta=0.45),
    }
    bg_r_cf = {
        "cf_s": compute_exposure_background_gram(cf_r6_s, pop_ug, eta=0.45, allow_mask=allow_r6),
        "cf_m": compute_exposure_background_gram(cf_r6_m, pop_ug, eta=0.45, allow_mask=allow_r6),
    }

    cf_specs_m = _make_cf_only_specs(cf_main_s, r_cf_main_s, cf_main_m, r_cf_main_m, views, prec_m_cf, bg_m_cf)
    cf_specs_r = _make_cf_only_specs(cf_r6_s, r_cf_r6_s, cf_r6_m, r_cf_r6_m, views, prec_r_cf, bg_r_cf)
    au_t_tr, au_t_ar, au_c_tr, au_c_ar, au_r_tr, au_r_ar, w_au = au_tuple

    t_items, c_items, r_items = corpus["t_train_items"], corpus["c_train_items"], corpus["r6_train_items"]
    s_t = _score_with_cached_audio(cf_specs_m, au_t_tr, au_t_ar, w_au, t_items, arts, cfg_ug)
    s_c = _score_with_cached_audio(cf_specs_m, au_c_tr, au_c_ar, w_au, c_items, arts, cfg_ug)
    s_r = _score_with_cached_audio(cf_specs_r, au_r_tr, au_r_ar, w_au, r_items, arts, cfg_ug)

    depth_gate = assert_depth_variance_flat(s_c, arts, unseen_masks=unseen_pools, fallback_to_max_depth=True)
    res, _, per_tier, _ = evaluate_ug1k_model(corpus, neutral, temporal_scores=s_t, cold_scores=s_c, r6_scores=s_r, max_per_artist=None, n_boot=20)
    cd = res["cold_unseen_artist"]
    dt = time.perf_counter() - t0
    out = {
        "label": label,
        "cf_whiten_eps_ratio": float(cf_eps),
        "cf_whiten_eps_ratio_m": float(cf_eps_m),
        "prec_mode": prec_mode,
        "eb_prec_power": float(eb_prec_power),
        "cond_peb_cf_s": round(cond_cf_s, 3),
        "cold_ndcg20": round(float(cd["ndcg@20"]["mean"]), 5),
        "uug_ndcg20": round(float(per_tier["ultra_underground"]["cold_ndcg@20"]["mean"]), 5),
        "indie_ndcg20": round(float(per_tier["indie_underground"]["cold_ndcg@20"]["mean"]), 5),
        "roc_auc": round(float(cd["roc_auc"]["mean"]), 5),
        "long_tail_ndcg20": round(float(cd["long_tail_ndcg@20"]["mean"]), 5),
        "ips_cold_ndcg20": round(float(cd["ips_cold_ndcg@20"]["mean"]), 5),
        "coverage20": round(float(cd["catalog_coverage@20"]), 5),
        "r6_ndcg20": round(float(res["zero_play_cold_start"]["ndcg@20"]["mean"]), 5),
        "depth_gate_passed": bool(depth_gate["passed"]),
        "depth_gate_ratio": float(depth_gate["ratio"]),
        "elapsed_s": round(dt, 2),
    }
    _log(
        f"ug1k[{label}] eps={cf_eps} {prec_mode} p={eb_prec_power} cond={cond_cf_s:.1f} | "
        f"cold={out['cold_ndcg20']:.5f} uug={out['uug_ndcg20']:.5f} "
        f"auc={out['roc_auc']:.5f} lt={out['long_tail_ndcg20']:.5f} cov={out['coverage20']:.4f} ({dt:.1f}s)"
    )
    return out


def _index_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["label"]: r for r in rows if isinstance(r, dict) and "label" in r}


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.set_num_threads(int(args.threads))
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_dir = out_dir / "raw_cf_cache"
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "exp3_probe_results.json"

    eps_grid = [float(x) for x in args.eps_grid.split(",")]
    seed = int(args.seed)
    proj_dim = 512
    base_audio_keys = ("mu_s", "mu_m", "mert_s", "clap2_s", "clap2_l_s", "cf_enc_s")
    variant_specs = [
        ("legacy_1hop", "pairs_1h", "weights_1h", "svd_1h", "svd_mask_1h", 0.0),
        ("bandpass_2hop", "pairs_2h", "weights_2h", "svd_2h", "svd_mask_2h", 0.0),
        ("signed_neg", "pairs_1h", "weights_1h", "svd_1h", "svd_mask_1h", float(args.neg_pair_weight)),
        ("signed_bandpass", "pairs_2h", "weights_2h", "svd_2h", "svd_mask_2h", float(args.neg_pair_weight)),
    ]

    if args.resume and out_json.exists():
        results: dict[str, Any] = json.loads(out_json.read_text())
        _log(f"resuming from existing {out_json}")
    else:
        results = {}
    results["config"] = {
        "data_root": str(data_root),
        "out_dir": str(out_dir),
        "threads": int(args.threads),
        "proj_steps": int(args.proj_steps),
        "oof_steps": int(args.oof_steps),
        "batch_size": int(args.batch_size),
        "neg_batch_size": int(args.neg_batch_size),
        "neg_pair_weight": float(args.neg_pair_weight),
        "bandpass_alpha": float(args.bandpass_alpha),
        "eps_grid": eps_grid,
        "seed": seed,
        "final_test_touched": False,
        "sqlite_mode": "ro",
        "device": "cpu",
    }
    results.setdefault("bench_p6", {})
    results.setdefault("strict_5fold_p6", {})
    results.setdefault("ug1k", {})

    # Expected config schedules per (prec_mode, eb_prec_power) combo
    def _combo_targets(pm_mode: str, p_pow: float) -> list[tuple[str, float]]:
        items: list[tuple[str, float]] = [("legacy_1hop", eps_v) for eps_v in eps_grid]
        target_eps = 0.005 if p_pow == 1.0 else 0.03
        for vname in ("bandpass_2hop", "signed_neg", "signed_bandpass"):
            items.append((vname, target_eps))
        return items

    p6_done = _index_rows(results["bench_p6"].get("eps_peb_sweep", []))
    p6_done.update(_index_rows(results["bench_p6"].get("graph_ablation", [])))
    f5_done = _index_rows(results["strict_5fold_p6"].get("eps_peb_sweep", []))
    f5_done.update(_index_rows(results["strict_5fold_p6"].get("graph_ablation", [])))
    ug_done = _index_rows(results["ug1k"].get("eps_peb_sweep", []))
    ug_done.update(_index_rows(results["ug1k"].get("graph_ablation", [])))

    all_p6_labels = {
        f"{vn}_{pm}_p{pp:g}_eps{ev:g}"
        for pm in ("raw_peb", "debiased_peb")
        for pp in (1.0, 0.5)
        for vn, ev in _combo_targets(pm, pp)
    }
    need_p6_main = (not all_p6_labels.issubset(p6_done.keys())) or (
        (not args.skip_mutant) and ("random_noise_mutant" not in results["bench_p6"])
    )
    need_p6_5fold = not all_p6_labels.issubset(f5_done.keys())

    # =========================================================================
    # SUITES 1 & 2: bench_p6 + Strict 5-Fold 0-Play-Artist (loaded only if needed)
    # =========================================================================
    n_p6_tracks = 10247
    if need_p6_main or need_p6_5fold:
        bdir = data_root / "bench_p6"
        pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
        cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bdir)
        arts_p6 = canonicalize_entity_artist_ids(
            np.asarray(pack.track_artist_id, dtype=np.int64),
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
            deezer_artist_ids=[m.get("deezer_artist_id") for m in cat_meta],
        )
        n_p6_tracks = len(arts_p6)
        held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
        held_r6_set = {int(x) for x in held_r6}
        allow_r6 = np.ones(n_p6_tracks, dtype=bool)
        allow_r6[held_r6] = False
        mix_db_p6 = pack.dynamics[:, 8]

        eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
            bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts_p6
        )
        train_w2_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
        with np.load(train_w2_npz, allow_pickle=False) as d:
            train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
            t_ptr_p6 = np.asarray(d["t_ptr"], dtype=np.int64)
            t_idx_p6 = np.asarray(d["t_idx"], dtype=np.int64)
            t_cnt_p6 = np.asarray(d["t_cnt"], dtype=np.float64)
            train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
        assert train_meta["zero_overlap_verified"] is True
        assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

        _, val_local_ids, _ = sample_stratified_1k_users(
            train_w2_npz, held_r6, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100,
            seed=9001, track_artist_id_override=arts_p6,
        )
        val_local_set = {int(x) for x in val_local_ids}
        assert set(train_orig_ids[val_local_ids].tolist()).isdisjoint(set(eval_orig_ids.tolist()))

        u_tot_p6 = len(t_ptr_p6) - 1
        u_keep_p6 = np.ones(u_tot_p6, dtype=bool)
        u_keep_p6[np.fromiter((u for u in val_local_set if 0 <= u < u_tot_p6), dtype=np.int64)] = False
        ev_keep_p6 = np.repeat(u_keep_p6, np.diff(t_ptr_p6))
        pop_p6 = np.bincount(t_idx_p6[ev_keep_p6], minlength=n_p6_tracks).astype(np.float64)
        plays_p6 = np.bincount(t_idx_p6[ev_keep_p6], weights=t_cnt_p6[ev_keep_p6], minlength=n_p6_tracks).astype(np.float64)
        lt_mask_p6 = pop_p6 <= float(np.median(pop_p6[pop_p6 > 0]))

        with np.load(data_root / "phase8_wave1" / "cache_p6_views.npz", allow_pickle=False) as vp6:
            neutral_p6 = _l2_norm(np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1))

        views_p6 = _load_or_build_views(Path(args.p6_views_cache), Path(args.p6_emb_npz), mix_db_p6, seed=seed)
        cf_inputs_p6, _, anc_p6 = get_cf_projector_audio_inputs(views_p6, include_clap2_l=True, include_cf_enc=True)
        c_train_items = [u["c_train_items"] for u in eval_users]
        r6_train_items = [u["r6_train_items"] for u in eval_users]
        cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

        bg_m_p6_base = {k: compute_exposure_background_gram(views_p6[k], pop_p6, eta=0.45) for k in base_audio_keys}
        bg_r_p6_base = {k: compute_exposure_background_gram(views_p6[k], pop_p6, eta=0.45, allow_mask=allow_r6) for k in base_audio_keys}
        audio_loo_p6: dict[tuple[str, int, bytes], np.ndarray] = {}
        audio_loo_rhub_p6: dict[tuple[str, int, bytes], np.ndarray] = {}

        if need_p6_main:
            p6_cache_files = {
                vname: raw_cache_dir / f"p6_main_{vname}_canon_st{args.proj_steps}_bs{args.batch_size}.npz"
                for vname, *_ in variant_specs
            }
            need_m = (not args.skip_mutant) and ("random_noise_mutant" not in results["bench_p6"])
            g_p6 = None
            if (not all(p.exists() for p in p6_cache_files.values())) or need_m:
                g_p6 = _build_shared_graph_artifacts(
                    train_w2_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=None,
                    exclude_user_ids=val_local_set, track_artist_id_override=arts_p6,
                    woodbury_rank=int(args.p6_woodbury_rank), bandpass_alpha=float(args.bandpass_alpha), seed=seed,
                )
                results["bench_p6"]["graph_stats"] = {
                    "n_pairs_1hop": int(len(g_p6["pairs_1h"])),
                    "n_pairs_2hop": int(len(g_p6["pairs_2h"])),
                    "n_neg_pairs": int(len(g_p6["neg_pairs"])),
                    "build_s": g_p6["build_s"],
                }

            p6_raw_by_var: dict[str, np.ndarray] = {}
            p6_model_full = None
            for vname, pk, wk, sk, mk, nw in variant_specs:
                want_m = (vname == "signed_bandpass") and need_m
                if p6_cache_files[vname].exists() and not want_m:
                    with np.load(p6_cache_files[vname], allow_pickle=False) as dc:
                        p6_raw_by_var[vname] = np.asarray(dc["cf_raw"], dtype=np.float32)
                    _log(f"reused cached raw projector {p6_cache_files[vname].name}")
                    continue
                assert g_p6 is not None
                cf_raw, model_v, _ = _train_or_load_raw_projector(
                    p6_cache_files[vname], cf_inputs_p6, anc_p6, arts_p6,
                    g_p6[pk], g_p6[wk], g_p6[sk], g_p6[mk],
                    neg_pairs=g_p6["neg_pairs"] if nw > 0.0 else None,
                    neg_weights=g_p6["neg_weights"] if nw > 0.0 else None,
                    neg_pair_weight=nw, proj_dim=proj_dim, steps=int(args.proj_steps),
                    batch_size=int(args.batch_size), neg_batch_size=int(args.neg_batch_size),
                    seed=seed, return_model=want_m,
                )
                p6_raw_by_var[vname] = cf_raw
                if want_m:
                    p6_model_full = model_v
            del g_p6
            gc.collect()

            first_parity = False
            for pm_mode in ("raw_peb", "debiased_peb"):
                for p_pow in (1.0, 0.5):
                    targets = _combo_targets(pm_mode, p_pow)
                    todo = [(vn, ev) for vn, ev in targets if f"{vn}_{pm_mode}_p{p_pow:g}_eps{ev:g}" not in p6_done]
                    if not todo:
                        continue
                    pm_main = {k: _fit_precision_fn(views_p6[k], train_w2_npz, prec_mode=pm_mode, eb_prec_power=p_pow, exclude_user_ids=val_local_set, seed=seed) for k in base_audio_keys}
                    pm_r6 = {k: _fit_precision_fn(views_p6[k], train_w2_npz, prec_mode=pm_mode, eb_prec_power=p_pow, exclude_track_ids=held_r6_set, exclude_user_ids=val_local_set, seed=seed + 10) for k in base_audio_keys}
                    (c_comp,), w_au = _precompute_audio_components(views_p6, pm_main, bg_m_p6_base, [c_train_items], arts_p6, cfg_v3, audio_loo_p6, audio_loo_rhub_p6)
                    (r_comp,), _ = _precompute_audio_components(views_p6, pm_r6, bg_r_p6_base, [r6_train_items], arts_p6, cfg_v3, audio_loo_p6, audio_loo_rhub_p6)
                    au_tuple = (c_comp[0], c_comp[1], r_comp[0], r_comp[1], w_au)
                    for vn, ev in todo:
                        lbl = f"{vn}_{pm_mode}_p{p_pow:g}_eps{ev:g}"
                        row = _eval_p6_config(
                            lbl, p6_raw_by_var[vn], views_p6, arts_p6, eval_users, c_train_items, r6_train_items,
                            held_r6, held_r6_set, allow_r6, train_w2_npz, val_local_set, pop_p6, plays_p6,
                            lt_mask_p6, neutral_p6, track_dom_genre, cfg_v3, au_tuple,
                            cf_eps=ev, prec_mode=pm_mode, eb_prec_power=p_pow, proj_dim=proj_dim, seed=seed,
                            verify_parity_precs=pm_main if not first_parity else None,
                            verify_parity_bg=bg_m_p6_base if not first_parity else None,
                        )
                        first_parity = True
                        p6_done[lbl] = row
                        results["bench_p6"]["eps_peb_sweep"] = [
                            p6_done[f"legacy_1hop_{pm}_p{pp:g}_eps{e:g}"]
                            for pm in ("raw_peb", "debiased_peb") for pp in (1.0, 0.5) for e in eps_grid
                            if f"legacy_1hop_{pm}_p{pp:g}_eps{e:g}" in p6_done
                        ]
                        results["bench_p6"]["graph_ablation"] = [
                            p6_done[f"{v}_{pm}_p{pp:g}_eps{e:g}"]
                            for v in ("legacy_1hop", "bandpass_2hop", "signed_neg", "signed_bandpass")
                            for pm, e, pp in (("raw_peb", 0.005, 1.0), ("raw_peb", 0.03, 0.5), ("debiased_peb", 0.005, 1.0), ("debiased_peb", 0.03, 0.5))
                            if f"{v}_{pm}_p{pp:g}_eps{e:g}" in p6_done
                        ]
                        _save_json_atomic(out_json, results)
                    del pm_main, pm_r6, c_comp, r_comp, au_tuple
                    gc.collect()

            if p6_model_full is not None:
                _, w_ms = fit_whiten_allow_only(p6_raw_by_var["signed_bandpass"], k=proj_dim, eps_ratio=0.03, power=0.50, seed=seed)
                _, w_mm = fit_whiten_allow_only(p6_raw_by_var["signed_bandpass"], k=proj_dim, eps_ratio=0.04, power=0.50, seed=seed + 1)
                pm_mut = {k: _fit_precision_fn(views_p6[k], train_w2_npz, prec_mode="debiased_peb", eb_prec_power=0.5, exclude_user_ids=val_local_set, seed=seed) for k in base_audio_keys}
                p6_ctx_base = {"arts": arts_p6, "eval_users": eval_users, "plays_p6": plays_p6, "lt_mask": lt_mask_p6, "neutral_emb": neutral_p6, "track_dom_genre": track_dom_genre, "held_r6": held_r6}
                mut_res = run_random_noise_inductive_mutant_p6(
                    p6_model_full, w_ms, w_mm, cf_inputs_p6, views_p6, pm_mut, bg_m_p6_base,
                    cfg_v3, arts_p6, eval_users, p6_ctx_base, maxsim_alpha=0.0,
                    clap2_l_weight=0.10, cf_enc_weight=0.12, device="cpu", seed=seed + 1330,
                )
                results["bench_p6"]["random_noise_mutant"] = mut_res
                _save_json_atomic(out_json, results)
                assert mut_res["passed"], f"Random-noise mutant FAILED: {mut_res}"
                del p6_model_full, pm_mut
            del p6_raw_by_var
            gc.collect()
        else:
            _log("reusing completed bench_p6 results from checkpoint JSON")

        if need_p6_5fold:
            uniq_arts = np.unique(arts_p6)
            perm_arts = np.random.default_rng(2026).permutation(uniq_arts)
            art_fold = {int(a): int(i % 5) for i, a in enumerate(perm_arts)}
            track_fold = np.array([art_fold[int(a)] for a in arts_p6], dtype=np.int64)

            fold_meta: list[dict[str, Any]] = []
            fold_raws_by_var: dict[str, list[np.ndarray]] = {v[0]: [] for v in variant_specs}
            for fi in range(5):
                held_a = {a for a, ff in art_fold.items() if ff == fi}
                f_mask = track_fold == fi
                f_allow = (~f_mask) & allow_r6
                f_excl_tracks = held_r6_set | {int(x) for x in np.flatnonzero(f_mask)}
                f_items, f_pools, f_tgts, f_sticky = [], [], [], []
                for u in eval_users:
                    tg_f = {t for t in u["c_test_tracks"] if int(arts_p6[t]) in held_a}
                    if not tg_f:
                        continue
                    seen = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
                    pool_full = np.where(~np.isin(arts_p6, seen))[0]
                    tr_idx, tr_w = u["c_train_items"]
                    keep_tr = ~np.isin(arts_p6[tr_idx], list(held_a))
                    if int(keep_tr.sum()) < 3:
                        continue
                    f_items.append((tr_idx[keep_tr], tr_w[keep_tr]))
                    f_pools.append(pool_full)
                    f_tgts.append(tg_f)
                    f_sticky.append({t for t in u.get("c_sticky_test_tracks", set()) if t in tg_f})
                bg_audio = {k: compute_exposure_background_gram(views_p6[k], pop_p6, eta=0.45, allow_mask=f_allow) for k in base_audio_keys}
                fold_meta.append({"held_a": held_a, "f_allow": f_allow, "f_excl_tracks": f_excl_tracks, "f_items": f_items, "f_pools": f_pools, "f_tgts": f_tgts, "f_sticky": f_sticky, "bg_audio": bg_audio})

                f_files = {vname: raw_cache_dir / f"p6_fold{fi}_{vname}_canon_st{args.oof_steps}_bs{args.batch_size}.npz" for vname, *_ in variant_specs}
                g_f = None
                if not all(p.exists() for p in f_files.values()):
                    g_f = _build_shared_graph_artifacts(
                        train_w2_npz, exclude_track_ids=held_r6_set, exclude_artist_ids=held_a,
                        exclude_user_ids=val_local_set, track_artist_id_override=arts_p6,
                        woodbury_rank=int(args.p6_woodbury_rank), bandpass_alpha=float(args.bandpass_alpha),
                        seed=seed + 100 + fi,
                    )
                for vname, pk, wk, sk, mk, nw in variant_specs:
                    if f_files[vname].exists():
                        with np.load(f_files[vname], allow_pickle=False) as dc:
                            fold_raws_by_var[vname].append(np.asarray(dc["cf_raw"], dtype=np.float32))
                        _log(f"reused cached fold projector {f_files[vname].name}")
                        continue
                    assert g_f is not None
                    cf_f_raw, _, _ = _train_or_load_raw_projector(
                        f_files[vname], cf_inputs_p6, anc_p6, arts_p6,
                        g_f[pk], g_f[wk], g_f[sk], g_f[mk],
                        neg_pairs=g_f["neg_pairs"] if nw > 0.0 else None,
                        neg_weights=g_f["neg_weights"] if nw > 0.0 else None,
                        neg_pair_weight=nw, proj_dim=proj_dim, steps=int(args.oof_steps),
                        batch_size=int(args.batch_size), neg_batch_size=int(args.neg_batch_size),
                        seed=seed + 100 + fi,
                    )
                    fold_raws_by_var[vname].append(cf_f_raw)
                del g_f
                gc.collect()

            # Outer-loop over (prec_mode, eb_prec_power) so only 1 combo's 5-fold audio comps sit in RAM!
            for pm_mode in ("raw_peb", "debiased_peb"):
                for p_pow in (1.0, 0.5):
                    targets = _combo_targets(pm_mode, p_pow)
                    todo = [(vn, ev) for vn, ev in targets if f"{vn}_{pm_mode}_p{p_pow:g}_eps{ev:g}" not in f5_done]
                    if not todo:
                        continue
                    fold_au_comps: list[tuple[np.ndarray, np.ndarray, float]] = []
                    for fi, fm in enumerate(fold_meta):
                        pm_f = {
                            k: _fit_precision_fn(
                                views_p6[k], train_w2_npz, prec_mode=pm_mode, eb_prec_power=p_pow,
                                exclude_track_ids=fm["f_excl_tracks"], exclude_artist_ids=fm["held_a"],
                                exclude_user_ids=val_local_set, seed=seed + 300 + fi,
                            )
                            for k in base_audio_keys
                        }
                        (f_comp,), w_au = _precompute_audio_components(views_p6, pm_f, fm["bg_audio"], [fm["f_items"]], arts_p6, cfg_v3, audio_loo_p6, audio_loo_rhub_p6)
                        fold_au_comps.append((f_comp[0], f_comp[1], w_au))
                    for vn, ev in todo:
                        lbl = f"{vn}_{pm_mode}_p{p_pow:g}_eps{ev:g}"
                        row = _eval_p6_5fold_config(
                            lbl, fold_raws_by_var[vn], fold_meta, views_p6, arts_p6,
                            train_w2_npz, val_local_set, pop_p6, plays_p6, cfg_v3, fold_au_comps,
                            cf_eps=ev, prec_mode=pm_mode, eb_prec_power=p_pow, proj_dim=proj_dim, seed=seed,
                        )
                        f5_done[lbl] = row
                        results["strict_5fold_p6"]["eps_peb_sweep"] = [
                            f5_done[f"legacy_1hop_{pm}_p{pp:g}_eps{e:g}"]
                            for pm in ("raw_peb", "debiased_peb") for pp in (1.0, 0.5) for e in eps_grid
                            if f"legacy_1hop_{pm}_p{pp:g}_eps{e:g}" in f5_done
                        ]
                        results["strict_5fold_p6"]["graph_ablation"] = [
                            f5_done[f"{v}_{pm}_p{pp:g}_eps{e:g}"]
                            for v in ("legacy_1hop", "bandpass_2hop", "signed_neg", "signed_bandpass")
                            for pm, e, pp in (("raw_peb", 0.005, 1.0), ("raw_peb", 0.03, 0.5), ("debiased_peb", 0.005, 1.0), ("debiased_peb", 0.03, 0.5))
                            if f"{v}_{pm}_p{pp:g}_eps{e:g}" in f5_done
                        ]
                        _save_json_atomic(out_json, results)
                    del fold_au_comps
                    gc.collect()
            del fold_raws_by_var, fold_meta
        del views_p6, cf_inputs_p6, audio_loo_p6, audio_loo_rhub_p6, bg_m_p6_base, bg_r_p6_base
        gc.collect()

    # =========================================================================
    # SUITE 3: ug1k (17,303 tracks, 1,000 underground users)
    # =========================================================================
    n_ug_tracks = 17303
    need_ug1k = not all_p6_labels.issubset(ug_done.keys())
    if need_ug1k:
        ug_dir = data_root / "bench_underground_1k"
        corpus_ug = load_ug1k_corpus(ug_dir, r6_seed=seed)
        arts_ug = np.asarray(corpus_ug["track_artist_id"], dtype=np.int64)
        n_ug_tracks = len(arts_ug)
        held_r6_ug = {int(x) for x in corpus_ug["held_r6_set"]}
        allow_r6_ug = np.ones(n_ug_tracks, dtype=bool)
        allow_r6_ug[list(held_r6_ug)] = False

        with np.load(data_root / "phase8_wave1" / "cache_ug1k_views.npz", allow_pickle=False) as vug:
            neutral_ug = np.asarray(vug["neutral_emb"], dtype=np.float32)
        dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
        mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

        ext_ug_npz = ug_dir / "external_lb_underground.npz"
        with np.load(ext_ug_npz, allow_pickle=False) as du:
            t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
            meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
            assert int(meta_u["overlap_with_bench_users"]) == 0
        _, ug_val_u = sample_ug1k_ext_users(t_ptr_u, t_idx_u, t_cnt_u, arts_ug, exclude_track_ids=None, max_users=3400, sample_seed=seed + 700)
        _, ug_val_u_r = sample_ug1k_ext_users(t_ptr_u, t_idx_u, t_cnt_u, arts_ug, exclude_track_ids=held_r6_ug, max_users=3400, sample_seed=seed + 1700)
        ug_val_user_ids = {int(u["user_idx"]) for u in ug_val_u} | {int(u["user_idx"]) for u in ug_val_u_r}
        u_tot_ug = len(t_ptr_u) - 1
        u_keep_ug = np.ones(u_tot_ug, dtype=bool)
        u_keep_ug[np.fromiter((u for u in ug_val_user_ids if 0 <= u < u_tot_ug), dtype=np.int64)] = False
        ev_keep_ug = np.repeat(u_keep_ug, np.diff(t_ptr_u))
        pop_ug = np.bincount(t_idx_u[ev_keep_ug].astype(np.int64), minlength=n_ug_tracks).astype(np.float64) + 1e-6

        views_ug = _load_or_build_views(Path(args.ug1k_views_cache), Path(args.ug1k_emb_npz), mix_db_ug, seed=seed)
        cf_inputs_ug, _, anc_ug = get_cf_projector_audio_inputs(views_ug, include_clap2_l=True, include_cf_enc=True)
        cfg_ug = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

        unseen_pools_ug = [
            np.where(~np.isin(arts_ug, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
            for sp in corpus_ug["c_splits"]
        ]
        bg_m_ug_base = {k: compute_exposure_background_gram(views_ug[k], pop_ug, eta=0.45) for k in base_audio_keys}
        bg_r_ug_base = {k: compute_exposure_background_gram(views_ug[k], pop_ug, eta=0.45, allow_mask=allow_r6_ug) for k in base_audio_keys}
        audio_loo_ug: dict[tuple[str, int, bytes], np.ndarray] = {}
        audio_loo_rhub_ug: dict[tuple[str, int, bytes], np.ndarray] = {}

        ug_cache_files = {
            vname: raw_cache_dir / f"ug1k_main_{vname}_canon_st{args.proj_steps}_bs{args.batch_size}.npz"
            for vname, *_ in variant_specs
        }
        g_ug = None
        if not all(p.exists() for p in ug_cache_files.values()):
            g_ug = _build_shared_graph_artifacts(
                ext_ug_npz, exclude_track_ids=held_r6_ug, exclude_artist_ids=None,
                exclude_user_ids=ug_val_user_ids, track_artist_id_override=arts_ug,
                woodbury_rank=384, bandpass_alpha=float(args.bandpass_alpha), seed=seed,
            )
            results["ug1k"]["graph_stats"] = {
                "n_pairs_1hop": int(len(g_ug["pairs_1h"])),
                "n_pairs_2hop": int(len(g_ug["pairs_2h"])),
                "n_neg_pairs": int(len(g_ug["neg_pairs"])),
                "build_s": g_ug["build_s"],
            }
            _save_json_atomic(out_json, results)

        ug_raw_by_var: dict[str, np.ndarray] = {}
        for vname, pk, wk, sk, mk, nw in variant_specs:
            if ug_cache_files[vname].exists():
                with np.load(ug_cache_files[vname], allow_pickle=False) as dc:
                    ug_raw_by_var[vname] = np.asarray(dc["cf_raw"], dtype=np.float32)
                _log(f"reused cached raw projector {ug_cache_files[vname].name}")
                continue
            assert g_ug is not None
            cf_raw, _, _ = _train_or_load_raw_projector(
                ug_cache_files[vname], cf_inputs_ug, anc_ug, arts_ug,
                g_ug[pk], g_ug[wk], g_ug[sk], g_ug[mk],
                neg_pairs=g_ug["neg_pairs"] if nw > 0.0 else None,
                neg_weights=g_ug["neg_weights"] if nw > 0.0 else None,
                neg_pair_weight=nw, proj_dim=proj_dim, steps=int(args.proj_steps),
                batch_size=int(args.batch_size), neg_batch_size=int(args.neg_batch_size),
                seed=seed,
            )
            ug_raw_by_var[vname] = cf_raw
        del g_ug, cf_inputs_ug
        gc.collect()

        # Outer-loop over (prec_mode, eb_prec_power) so only 1 combo's audio score tuple sits in RAM!
        t_items, c_items, r_items = corpus_ug["t_train_items"], corpus_ug["c_train_items"], corpus_ug["r6_train_items"]
        for pm_mode in ("raw_peb", "debiased_peb"):
            for p_pow in (1.0, 0.5):
                targets = _combo_targets(pm_mode, p_pow)
                todo = [(vn, ev) for vn, ev in targets if f"{vn}_{pm_mode}_p{p_pow:g}_eps{ev:g}" not in ug_done]
                if not todo:
                    continue
                pm_main = {k: _fit_precision_fn(views_ug[k], ext_ug_npz, prec_mode=pm_mode, eb_prec_power=p_pow, exclude_user_ids=ug_val_user_ids, seed=seed) for k in base_audio_keys}
                pm_r6 = {k: _fit_precision_fn(views_ug[k], ext_ug_npz, prec_mode=pm_mode, eb_prec_power=p_pow, exclude_track_ids=held_r6_ug, exclude_user_ids=ug_val_user_ids, seed=seed + 10) for k in base_audio_keys}
                (t_comp, c_comp), w_au = _precompute_audio_components(views_ug, pm_main, bg_m_ug_base, [t_items, c_items], arts_ug, cfg_ug, audio_loo_ug, audio_loo_rhub_ug)
                (r_comp,), _ = _precompute_audio_components(views_ug, pm_r6, bg_r_ug_base, [r_items], arts_ug, cfg_ug, audio_loo_ug, audio_loo_rhub_ug)
                au_tuple = (t_comp[0], t_comp[1], c_comp[0], c_comp[1], r_comp[0], r_comp[1], w_au)
                for vn, ev in todo:
                    lbl = f"{vn}_{pm_mode}_p{p_pow:g}_eps{ev:g}"
                    row = _eval_ug1k_config(
                        lbl, ug_raw_by_var[vn], views_ug, corpus_ug, arts_ug, neutral_ug,
                        held_r6_ug, allow_r6_ug, ext_ug_npz, ug_val_user_ids, pop_ug, cfg_ug,
                        au_tuple, unseen_pools_ug, cf_eps=ev, prec_mode=pm_mode, eb_prec_power=p_pow,
                        proj_dim=proj_dim, seed=seed,
                    )
                    ug_done[lbl] = row
                    results["ug1k"]["eps_peb_sweep"] = [
                        ug_done[f"legacy_1hop_{pm}_p{pp:g}_eps{e:g}"]
                        for pm in ("raw_peb", "debiased_peb") for pp in (1.0, 0.5) for e in eps_grid
                        if f"legacy_1hop_{pm}_p{pp:g}_eps{e:g}" in ug_done
                    ]
                    results["ug1k"]["graph_ablation"] = [
                        ug_done[f"{v}_{pm}_p{pp:g}_eps{e:g}"]
                        for v in ("legacy_1hop", "bandpass_2hop", "signed_neg", "signed_bandpass")
                        for pm, e, pp in (("raw_peb", 0.005, 1.0), ("raw_peb", 0.03, 0.5), ("debiased_peb", 0.005, 1.0), ("debiased_peb", 0.03, 0.5))
                        if f"{v}_{pm}_p{pp:g}_eps{e:g}" in ug_done
                    ]
                    _save_json_atomic(out_json, results)
                del pm_main, pm_r6, t_comp, c_comp, r_comp, au_tuple
                gc.collect()
        del views_ug, ug_raw_by_var, audio_loo_ug, audio_loo_rhub_ug
        gc.collect()

    # =========================================================================
    # FALSIFICATION GATE VERDICT (Honest PASS / FAIL against BOTH baselines!)
    # =========================================================================
    gates: dict[str, Any] = {}
    for pm_mode in ("raw_peb", "debiased_peb"):
        base_lbl = f"legacy_1hop_{pm_mode}_p1_eps0.005"
        cand_lbl = f"signed_bandpass_{pm_mode}_p0.5_eps0.03"
        p6_b, p6_c = p6_done[base_lbl], p6_done[cand_lbl]
        f5_b, f5_c = f5_done[base_lbl], f5_done[cand_lbl]
        ug_b, ug_c = ug_done[base_lbl], ug_done[cand_lbl]

        d_5f_bps = (f5_c["cold_ndcg20_cap2"] - f5_b["cold_ndcg20_cap2"]) * 10_000.0
        d_p6_auc_bps = (p6_c["roc_auc"] - p6_b["roc_auc"]) * 10_000.0
        d_ug_auc_bps = (ug_c["roc_auc"] - ug_b["roc_auc"]) * 10_000.0
        d_p6_lt_pct = 100.0 * (p6_c["long_tail_ndcg20_cap2"] - p6_b["long_tail_ndcg20_cap2"]) / max(p6_b["long_tail_ndcg20_cap2"], 1e-8)
        d_ug_lt_pct = 100.0 * (ug_c["long_tail_ndcg20"] - ug_b["long_tail_ndcg20"]) / max(ug_b["long_tail_ndcg20"], 1e-8)
        d_ug_cold_bps = (ug_c["cold_ndcg20"] - ug_b["cold_ndcg20"]) * 10_000.0

        # Also track best individual sub-components honestly (e.g., eps=0.05 alone, bandpass alone, signed_neg alone)
        eps05_lbl = f"legacy_1hop_{pm_mode}_p1_eps0.05"
        bp_lbl = f"bandpass_2hop_{pm_mode}_p1_eps0.005"
        sn_lbl = f"signed_neg_{pm_mode}_p1_eps0.005"
        peb05_lbl = f"legacy_1hop_{pm_mode}_p0.5_eps0.005"

        gates[pm_mode] = {
            "baseline_label": base_lbl,
            "candidate_label": cand_lbl,
            "strict_5fold_delta_bps": round(d_5f_bps, 2),
            "strict_5fold_gate_pass": bool(d_5f_bps >= 35.0),
            "p6_roc_auc_delta_bps": round(d_p6_auc_bps, 2),
            "ug1k_roc_auc_delta_bps": round(d_ug_auc_bps, 2),
            "roc_auc_gate_pass_p6": bool(d_p6_auc_bps >= 120.0),
            "roc_auc_gate_pass_ug1k": bool(d_ug_auc_bps >= 120.0),
            "p6_long_tail_rel_pct": round(d_p6_lt_pct, 2),
            "ug1k_long_tail_rel_pct": round(d_ug_lt_pct, 2),
            "ug1k_cold_ndcg20_delta_bps": round(d_ug_cold_bps, 2),
            "long_tail_gate_pass": bool(d_p6_lt_pct >= 15.0 and d_ug_cold_bps >= -5.0),
            "cond_peb_cf_s_before": p6_b["cond_peb_cf_s"],
            "cond_peb_cf_s_after": p6_c["cond_peb_cf_s"],
            "subcomponent_deltas": {
                "cf_eps_0.005_to_0.05": {
                    "p6_auc_bps": round((p6_done[eps05_lbl]["roc_auc"] - p6_b["roc_auc"]) * 10_000.0, 2),
                    "ug1k_auc_bps": round((ug_done[eps05_lbl]["roc_auc"] - ug_b["roc_auc"]) * 10_000.0, 2),
                    "p6_cap2_bps": round((p6_done[eps05_lbl]["cold_ndcg20_cap2"] - p6_b["cold_ndcg20_cap2"]) * 10_000.0, 2),
                    "ug1k_cold_bps": round((ug_done[eps05_lbl]["cold_ndcg20"] - ug_b["cold_ndcg20"]) * 10_000.0, 2),
                    "f5_cap2_bps": round((f5_done[eps05_lbl]["cold_ndcg20_cap2"] - f5_b["cold_ndcg20_cap2"]) * 10_000.0, 2),
                },
                "eb_prec_power_0.5_alone": {
                    "p6_auc_bps": round((p6_done[peb05_lbl]["roc_auc"] - p6_b["roc_auc"]) * 10_000.0, 2),
                    "ug1k_auc_bps": round((ug_done[peb05_lbl]["roc_auc"] - ug_b["roc_auc"]) * 10_000.0, 2),
                    "p6_cov_pp": round((p6_done[peb05_lbl]["coverage20_cap2"] - p6_b["coverage20_cap2"]) * 100.0, 2),
                    "ug1k_cov_pp": round((ug_done[peb05_lbl]["coverage20"] - ug_b["coverage20"]) * 100.0, 2),
                    "f5_cap2_bps": round((f5_done[peb05_lbl]["cold_ndcg20_cap2"] - f5_b["cold_ndcg20_cap2"]) * 10_000.0, 2),
                },
                "bandpass_2hop_alone": {
                    "p6_cap2_bps": round((p6_done[bp_lbl]["cold_ndcg20_cap2"] - p6_b["cold_ndcg20_cap2"]) * 10_000.0, 2),
                    "p6_lt_pct": round(100.0 * (p6_done[bp_lbl]["long_tail_ndcg20_cap2"] - p6_b["long_tail_ndcg20_cap2"]) / max(p6_b["long_tail_ndcg20_cap2"], 1e-8), 2),
                    "ug1k_cold_bps": round((ug_done[bp_lbl]["cold_ndcg20"] - ug_b["cold_ndcg20"]) * 10_000.0, 2),
                    "ug1k_uug_bps": round((ug_done[bp_lbl]["uug_ndcg20"] - ug_b["uug_ndcg20"]) * 10_000.0, 2),
                    "f5_cap2_bps": round((f5_done[bp_lbl]["cold_ndcg20_cap2"] - f5_b["cold_ndcg20_cap2"]) * 10_000.0, 2),
                },
                "signed_neg_alone": {
                    "p6_cap2_bps": round((p6_done[sn_lbl]["cold_ndcg20_cap2"] - p6_b["cold_ndcg20_cap2"]) * 10_000.0, 2),
                    "p6_lt_pct": round(100.0 * (p6_done[sn_lbl]["long_tail_ndcg20_cap2"] - p6_b["long_tail_ndcg20_cap2"]) / max(p6_b["long_tail_ndcg20_cap2"], 1e-8), 2),
                    "ug1k_cold_bps": round((ug_done[sn_lbl]["cold_ndcg20"] - ug_b["cold_ndcg20"]) * 10_000.0, 2),
                    "ug1k_uug_bps": round((ug_done[sn_lbl]["uug_ndcg20"] - ug_b["uug_ndcg20"]) * 10_000.0, 2),
                    "f5_cap2_bps": round((f5_done[sn_lbl]["cold_ndcg20_cap2"] - f5_b["cold_ndcg20_cap2"]) * 10_000.0, 2),
                },
            },
        }

    results["falsification_gates"] = gates
    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    results["peak_rss_gib"] = round(_rss_gib(), 3)
    results["throughput_tracks_per_s"] = round((n_p6_tracks * 6 + n_ug_tracks) / max(results["total_elapsed_s"], 1e-3), 1)

    _save_json_atomic(out_json, results)
    _log(f"DONE in {results['total_elapsed_s']:.1f}s | peak_rss={results['peak_rss_gib']:.2f} GiB | wrote {out_json}")
    print(json.dumps({"falsification_gates": gates, "peak_rss_gib": results["peak_rss_gib"], "total_elapsed_s": results["total_elapsed_s"]}, indent=2), flush=True)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="$0 CU CPU falsification probe for V4 Experiment 3")
    ap.add_argument("--data-root", default=str(DEFAULT_MAIN_REPO / "data"))
    ap.add_argument("--out-dir", default="data/v4_exp3_probe")
    ap.add_argument("--p6-emb-npz", default=str(DEFAULT_P6_EMB_622B))
    ap.add_argument("--ug1k-emb-npz", default=str(DEFAULT_UG1K_EMB_622B))
    ap.add_argument("--p6-views-cache", default=str(DEFAULT_P6_VIEWS_CACHE))
    ap.add_argument("--ug1k-views-cache", default=str(DEFAULT_UG1K_VIEWS_CACHE))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--proj-steps", type=int, default=500)
    ap.add_argument("--oof-steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--neg-batch-size", type=int, default=128)
    ap.add_argument("--neg-pair-weight", type=float, default=0.20)
    ap.add_argument("--bandpass-alpha", type=float, default=0.25)
    ap.add_argument("--p6-woodbury-rank", type=int, default=0)
    ap.add_argument("--eps-grid", default="0.005,0.02,0.03,0.05")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", action="store_true", help="Resume from existing exp3_probe_results.json checkpoint")
    ap.add_argument("--skip-mutant", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_probe(args)


if __name__ == "__main__":
    main()
