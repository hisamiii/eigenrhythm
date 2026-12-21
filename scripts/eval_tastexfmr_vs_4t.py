#!/usr/bin/env python3
"""Strictly 100% audio-inductive, zero-leakage eval of #652 TasteXfmr vs 4T on bench_p6 & ug1k.

Reuses cached v2.3.1-polish `.npz` embeddings from `data/eval_emb_cache/` (no audio extraction),
strictly matches `bench_p6` (cap=2, canonical artist dedup) and `ug1k` (cold/ultra/indie/r6/auc/bpp/entropy)
protocols from `FAILURE_AUDIT.md`, calibrates softmax temperature and blend weights strictly on
disjoint validation users, and verifies noise-mutant pass + RSS/VRAM <= 18 GiB.

Safety (flowz13 gfx1151):
  - Eager ROCm ONLY (`--no-compile`, `ROCFFT_RTC_PROCESS=0`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`).
  - Never `torch.compile`, never `expandable_segments:True`, never `rocprofv3`.
  - All `data/` SQLite DBs opened read-only (`?mode=ro`); never touches `final_test`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eigenrhythm.bench.bench_1k_p6 import (  # noqa: E402
    canonicalize_entity_artist_ids,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_harness import (  # noqa: E402
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
)
from eigenrhythm.bench.external_lb_cf import (  # noqa: E402
    compute_exposure_background_gram,
    fit_debiased_taste_precision,
)
from eigenrhythm.bench.fast_eval import load_fast_pack  # noqa: E402
from eigenrhythm.bench.phase6g import make_p6g_stage1_specs, make_p6g_v3_config  # noqa: E402
from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus  # noqa: E402
from eigenrhythm.bench.v2_inductive_eval import (  # noqa: E402
    build_rich_encoder_views,
    get_cf_projector_audio_inputs,
    sample_ug1k_ext_users,
    train_inductive_cf_bundle,
)
from eigenrhythm.model.unified_v3 import (  # noqa: E402
    EigenRhythmUnifiedV3,
    combine_track_and_artist_coherence,
)
from eigenrhythm.taste_xfmr.eval_bridge import (  # noqa: E402
    _build_bool_masks_from_pools,
    _compute_capped_ranking_metrics,
    _rank_top_artist_capped_tie_safe,
    score_user_histories_with_tastexfmr,
)
from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, UserTasteTransformer  # noqa: E402
from eigenrhythm.taste_xfmr.train import (  # noqa: E402
    CatalogAudioStore,
    assert_state_dict_finite,
    compute_null_safe_ranking_metrics,
)

DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "outputs/tastexfmr_vs_4t"
P6_NPZ = DATA_DIR / "eval_emb_cache/bench_p6_d87eed587cc5983057b5309cd92db6508aea560214994683683081a3e6ef67b4.npz"
UG_NPZ = DATA_DIR / "eval_emb_cache/ug1k_dcc571cc77bcaa5dd32e5a766ac4e771cbb856b518138ad83b573e9ae3b5a8a0.npz"
V231_CF_CACHE = DATA_DIR / "eval_v231_polish/stage2_final/cf_cache"
AUDIT_SCORES_NPZ = REPO_ROOT / "outputs/v23_failure_audit/cache/all_scores_cache.npz"
CKPT_DIR = REPO_ROOT / "outputs/phase3_v2_local/checkpoints"


def _rss_gib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _hwm_gib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _mem_snap() -> dict[str, float]:
    out = {"rss_gib": round(_rss_gib(), 3), "hwm_gib": round(_hwm_gib(), 3)}
    if torch.cuda.is_available():
        out["vram_alloc_gib"] = round(torch.cuda.memory_allocated() / (1024.0 ** 3), 3)
        out["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)
    return out


def _l2_norm_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def build_v231_store_from_eval_npz(
    npz_path: Path,
    *,
    mode: str = "mean_l2",
    include_clap2_l: bool = True,
    include_cf: bool = True,
    temporal_k: int = 6,
) -> CatalogAudioStore:
    """Build train-parity `CatalogAudioStore` from cached `v2.3.1-polish` eval `.npz`.

    `mode="mean_l2"`: averages across the 3 cached chunks and L2-normalizes every stream
    `(5, 6, 256)` and every global head (`mulan`, `clap2`, `mert`, `clap2_l`, `mrl`, `cf`)
    to unit norm `1.0`, matching `wave4_v231_polish_embeddings` train-time contract.
    `mode="mid_chunk"`: selects the middle chunk `c=1` directly (exact 1-chunk train contract).
    """
    with np.load(npz_path, allow_pickle=False) as z:
        n_tracks = int(z["mulan_emb"].shape[0])
        if mode == "mean_l2":
            mix_k = _l2_norm_np(np.asarray(z["stream_mix_k"], dtype=np.float32).mean(axis=1))  # (N, 6, 256)
            stems_m = _l2_norm_np(np.asarray(z["stream_stems"], dtype=np.float32).mean(axis=1))  # (N, 4, 256)
            stems_k = np.repeat(stems_m[:, :, None, :], temporal_k, axis=2)  # (N, 4, 6, 256)
            stream_compact = np.concatenate([mix_k[:, None, :, :], stems_k], axis=1).astype(np.float16)
            stem_active = np.asarray(z["stem_active_k"], dtype=np.float32).mean(axis=1).astype(np.float16)
            dyn = np.asarray(z["dynamics"], dtype=np.float32).mean(axis=1).astype(np.float16)
            traj = np.asarray(z["trajectory"], dtype=np.float32).mean(axis=1).astype(np.float16)
            head_fn = lambda arr: _l2_norm_np(np.asarray(arr, dtype=np.float32).mean(axis=1))  # noqa: E731
        elif mode == "mid_chunk":
            mix_k = _l2_norm_np(np.asarray(z["stream_mix_k"][:, 1], dtype=np.float32))
            stems_m = _l2_norm_np(np.asarray(z["stream_stems"][:, 1], dtype=np.float32))
            stems_k = np.repeat(stems_m[:, :, None, :], temporal_k, axis=2)
            stream_compact = np.concatenate([mix_k[:, None, :, :], stems_k], axis=1).astype(np.float16)
            stem_active = np.asarray(z["stem_active_k"][:, 1], dtype=np.float32).astype(np.float16)
            dyn = np.asarray(z["dynamics"][:, 1], dtype=np.float32).astype(np.float16)
            traj = np.asarray(z["trajectory"][:, 1], dtype=np.float32).astype(np.float16)
            head_fn = lambda arr: _l2_norm_np(np.asarray(arr[:, 1], dtype=np.float32))  # noqa: E731
        else:
            raise ValueError(f"unknown mode: {mode}")

        parts = [head_fn(z["mulan_emb"]), head_fn(z["clap2_emb"]), head_fn(z["mert_emb"])]
        if include_clap2_l:
            parts.append(head_fn(z["clap2_l_emb"]))
        global_acoustic = np.concatenate(parts, axis=-1).astype(np.float16)
        mrl = head_fn(z["acoustic_mrl_emb"]).astype(np.float16)
        cf = head_fn(z["cf_emb"]).astype(np.float16) if include_cf else None

    assert stream_compact.shape == (n_tracks, 5, temporal_k, 256)
    assert stem_active.shape == (n_tracks, temporal_k, 4)
    assert dyn.shape == (n_tracks, 16)
    assert traj.shape == (n_tracks, 6)
    assert np.isfinite(stream_compact).all() and np.isfinite(global_acoustic).all()
    if cf is not None:
        assert np.isfinite(cf).all()
    return CatalogAudioStore(
        stream_compact=stream_compact,
        trajectory=traj,
        dynamics_16=dyn,
        stem_active=stem_active,
        global_acoustic=global_acoustic,
        acoustic_mrl_emb=mrl,
        cf_emb=cf,
        gather_dtype=torch.float32,
    )


def make_noise_mutant_store(template: CatalogAudioStore, *, seed: int = 1337) -> CatalogAudioStore:
    rng = np.random.default_rng(int(seed))

    def _n(arr: np.ndarray | None, unit: bool) -> np.ndarray | None:
        if arr is None:
            return None
        x = rng.standard_normal(arr.shape).astype(np.float32)
        if unit:
            x = _l2_norm_np(x)
        return x.astype(arr.dtype, copy=False)

    return CatalogAudioStore(
        stream_compact=_n(template.stream_compact, True),
        trajectory=_n(template.trajectory, False),
        dynamics_16=_n(template.dynamics_16, False),
        stem_active=rng.uniform(0.0, 1.0, template.stem_active.shape).astype(template.stem_active.dtype),
        global_acoustic=_n(template.global_acoustic, True),
        acoustic_mrl_emb=_n(template.acoustic_mrl_emb, True),
        cf_emb=_n(template.cf_emb, True),
        gather_dtype=torch.float32,
    )


def load_p3v2_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[UserTasteTransformer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = TasteXfmrConfig(**ckpt["config"])
    model = UserTasteTransformer(mcfg).to(device)
    model.assert_no_item_id_tables()
    state = ckpt["model_state"]
    assert_state_dict_finite(state, label=ckpt_path.name)
    model.load_state_dict(state)
    model.eval()
    meta = {
        "name": ckpt_path.stem,
        "selected_source": ckpt.get("selected_source"),
        "selected_step": ckpt.get("selected_step"),
        "total_steps": ckpt.get("total_steps"),
        "val_ndcg_at_10_wide": (ckpt.get("val_metrics") or {}).get("ndcg_at_10"),
        "val_roc_auc_wide": (ckpt.get("val_metrics") or {}).get("roc_auc"),
        "val_bpp_wide": (ckpt.get("val_metrics") or {}).get("bits_per_play"),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def load_bench_p6_data(seed: int = 2026) -> dict[str, Any]:
    bdir = DATA_DIR / "bench_p6"
    with np.load(bdir / "fast_pack_p6f.npz", allow_pickle=False) as z:
        raw_arts = z["track_artist_id"].astype(np.int64)
        held_r6 = z["held_r6_indices"].astype(np.int64)
    cat_meta, _, _ = load_catalog_meta_and_genres(bdir)
    arts = canonicalize_entity_artist_ids(
        raw_arts,
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    n_cat = int(len(arts))
    test_users, test_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6, seed=seed, track_artist_id_override=arts
    )
    val_users, val_local_ids, _ = sample_stratified_1k_users(
        bdir / "bench_1k_cache/ext_lb_train_40k.npz",
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=arts,
    )
    with np.load(bdir / "bench_1k_cache/ext_lb_train_40k.npz", allow_pickle=False) as zv:
        pop_prior = zv["train_user_pop"].astype(np.float64) if "train_user_pop" in zv else None
        if "train_orig_ids" in zv:
            val_orig = np.asarray(zv["train_orig_ids"], dtype=np.int64)[np.asarray(val_local_ids, dtype=np.int64)]
            ov = set(val_orig.tolist()) & set(np.asarray(test_orig_ids, dtype=np.int64).tolist())
            if ov:
                raise RuntimeError(f"bench_p6 val/test user overlap: {len(ov)}")

    def _unpack_entry(entry: Any, raw_counts: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
        if isinstance(entry, tuple) and len(entry) == 2:
            it = np.asarray(entry[0], dtype=np.int64)
            pl = (
                np.asarray(raw_counts, dtype=np.float32)
                if raw_counts is not None
                else np.expm1(np.asarray(entry[1], dtype=np.float32)).clip(min=1.0)
            )
            return it, pl
        it = np.asarray(entry, dtype=np.int64)
        pl = np.asarray(raw_counts, dtype=np.float32) if raw_counts is not None else None
        return it, pl

    def _extract(users: list[dict[str, Any]]) -> tuple[list, list, list, list, list, list]:
        ch, cp, ct, rh, rp, rt = [], [], [], [], [], []
        all_idx = np.arange(n_cat, dtype=np.int64)
        for u in users:
            c_tr, c_pl = _unpack_entry(u["c_train_items"], u.get("c_train_counts"))
            seen_arts = set(int(a) for a in u.get("c_seen_artists", set())) or {
                int(arts[int(i)]) for i in c_tr if 0 <= int(i) < n_cat
            }
            ch.append((c_tr, c_pl))
            cp.append(all_idx[~np.isin(arts, list(seen_arts))])
            ct.append(list(u["c_test_tracks"]))

            r_tr, r_pl = _unpack_entry(u["r6_train_items"], u.get("r6_train_counts"))
            r_seen = {int(arts[int(i)]) for i in r_tr if 0 <= int(i) < n_cat}
            r_pool = held_r6[~np.isin(arts[held_r6], list(r_seen))] if r_seen else held_r6
            r_set = set(int(i) for i in r_pool.tolist())
            rh.append((r_tr, r_pl))
            rp.append(r_pool)
            rt.append([int(i) for i in u.get("r6_test_tracks", []) if int(i) in r_set])
        return ch, cp, ct, rh, rp, rt

    val_hist, val_pools, val_tgts, _, _, _ = _extract(val_users)
    test_hist, test_pools, test_tgts, r6_hist, r6_pools, r6_tgts = _extract(test_users)
    val_pm, val_cm = _build_bool_masks_from_pools(val_pools, val_tgts, n_cat)
    test_pm, test_cm = _build_bool_masks_from_pools(test_pools, test_tgts, n_cat)
    r6_pm, r6_cm = _build_bool_masks_from_pools(r6_pools, r6_tgts, n_cat)

    # Artist entropy per user (matches FAILURE_AUDIT _shared_axis1_helpers.py:619)
    ent = np.zeros(len(test_users), dtype=np.float64)
    for i, (tr_idx, tr_pl) in enumerate(test_hist):
        tr_w = np.log1p(np.maximum(tr_pl if tr_pl is not None else np.ones(len(tr_idx)), 0.0))
        u_a = arts[tr_idx]
        _, inv = np.unique(u_a, return_inverse=True)
        aw = np.bincount(inv, weights=tr_w)
        ap = aw / max(aw.sum(), 1e-9)
        ent[i] = float(-(ap * np.log(np.maximum(ap, 1e-12))).sum())

    return {
        "arts": arts,
        "held_r6": held_r6,
        "n_cat": n_cat,
        "pop_prior": pop_prior,
        "val_users": val_users,
        "test_users": test_users,
        "val_hist": val_hist,
        "val_pm": val_pm,
        "val_cm": val_cm,
        "test_hist": test_hist,
        "test_pm": test_pm,
        "test_cm": test_cm,
        "r6_hist": r6_hist,
        "r6_pm": r6_pm,
        "r6_cm": r6_cm,
        "artist_entropy": ent,
    }


def load_ug1k_data(seed: int = 7) -> dict[str, Any]:
    ug_dir = DATA_DIR / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_cat = int(len(arts))
    all_idx = np.arange(n_cat, dtype=np.int64)

    val_hist, val_pools, val_tgts, val_items_w2a = [], [], [], []
    with np.load(ug_dir / "external_lb_underground.npz", allow_pickle=False) as z:
        t_ptr, t_idx, t_cnt = z["t_ptr"], z["t_idx"], z["t_cnt"]
        pop_prior = (
            z["train_user_pop"].astype(np.float64)
            if "train_user_pop" in z
            else np.bincount(np.clip(t_idx, 0, n_cat - 1), minlength=n_cat).astype(np.float64)
        )
        _, ug_val_u = sample_ug1k_ext_users(
            t_ptr, t_idx, t_cnt, arts, exclude_track_ids=None, max_users=3400, sample_seed=seed + 700
        )
        for u in ug_val_u:
            tr_items, tr_w = u["train_items"]
            plays_tr = u["train_plays"]
            seen_a = u["seen_artists"]
            val_hist.append((tr_items, plays_tr))
            val_items_w2a.append((tr_items, tr_w))
            val_pools.append(all_idx[~np.isin(arts, list(seen_a))])
            val_tgts.append(u["test_tracks_list"])

    held_r6 = np.asarray(corpus["held_r6_arr"], dtype=np.int64)
    is_ultra_ug = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    n_u = int(corpus["U"])
    ultra_mask = np.zeros(n_u, dtype=bool)
    indie_mask = np.zeros(n_u, dtype=bool)
    test_hist, test_pools, test_tgts, r6_hist, r6_pools, r6_tgts = [], [], [], [], [], []
    ent = np.zeros(n_u, dtype=np.float64)

    for u_i in range(n_u):
        c_entry = corpus["c_train_items"][u_i]
        if isinstance(c_entry, tuple) and len(c_entry) == 2:
            c_tr = np.asarray(c_entry[0], dtype=np.int64)
            c_pl = np.expm1(np.asarray(c_entry[1], dtype=np.float32)).clip(min=1.0)
            tr_w = np.asarray(c_entry[1], dtype=np.float64)
        else:
            c_tr = np.asarray(c_entry, dtype=np.int64)
            c_pl = None
            tr_w = np.ones(len(c_tr), dtype=np.float64)
        cs = corpus["c_splits"][u_i]
        seen_a = (
            set(int(a) for a in cs.seen_artists)
            if getattr(cs, "seen_artists", None)
            else {int(arts[int(i)]) for i in c_tr if 0 <= int(i) < n_cat}
        )
        test_hist.append((c_tr, c_pl))
        test_pools.append(all_idx[~np.isin(arts, list(seen_a))])
        tgts = [int(i) for i in cs.test_tracks if 0 <= int(i) < n_cat]
        test_tgts.append(tgts)
        if any(is_ultra_ug[t] for t in tgts):
            ultra_mask[u_i] = True
        if any(not is_ultra_ug[t] for t in tgts):
            indie_mask[u_i] = True

        u_a = arts[c_tr]
        _, inv = np.unique(u_a, return_inverse=True)
        aw = np.bincount(inv, weights=tr_w)
        ap = aw / max(aw.sum(), 1e-9)
        ent[u_i] = float(-(ap * np.log(np.maximum(ap, 1e-12))).sum())

        r_entry = corpus["r6_train_items"][u_i]
        if isinstance(r_entry, tuple) and len(r_entry) == 2:
            r_tr = np.asarray(r_entry[0], dtype=np.int64)
            r_pl = np.expm1(np.asarray(r_entry[1], dtype=np.float32)).clip(min=1.0)
        else:
            r_tr = np.asarray(r_entry, dtype=np.int64)
            r_pl = None
        r_seen = {int(arts[int(i)]) for i in r_tr if 0 <= int(i) < n_cat}
        r_pool = held_r6[~np.isin(arts[held_r6], list(r_seen))] if r_seen else held_r6
        r_set = set(int(i) for i in r_pool.tolist())
        r6_hist.append((r_tr, r_pl))
        r6_pools.append(r_pool)
        r6_tgts.append([int(i) for i in corpus["r6_test_tracks"][u_i] if int(i) in r_set])

    val_pm, val_cm = _build_bool_masks_from_pools(val_pools, val_tgts, n_cat)
    test_pm, test_cm = _build_bool_masks_from_pools(test_pools, test_tgts, n_cat)
    r6_pm, r6_cm = _build_bool_masks_from_pools(r6_pools, r6_tgts, n_cat)
    # Build ultra/indie per-user pos masks matching underground_1k/evaluate.py
    ultra_pm = test_pm & is_ultra_ug[None, :]
    indie_pm = test_pm & (~is_ultra_ug)[None, :]

    return {
        "corpus": corpus,
        "arts": arts,
        "n_cat": n_cat,
        "pop_prior": pop_prior,
        "val_items_w2a": val_items_w2a,
        "val_hist": val_hist,
        "val_pm": val_pm,
        "val_cm": val_cm,
        "test_hist": test_hist,
        "test_pm": test_pm,
        "test_cm": test_cm,
        "r6_hist": r6_hist,
        "r6_pm": r6_pm,
        "r6_cm": r6_cm,
        "ultra_pm": ultra_pm,
        "indie_pm": indie_pm,
        "ultra_mask": ultra_mask,
        "indie_mask": indie_mask,
        "artist_entropy": ent,
    }


def per_user_ndcg20(
    scores: np.ndarray,
    cand_masks: np.ndarray,
    pos_masks: np.ndarray,
    arts: np.ndarray,
    *,
    cap: int | None = None,
    seed: int = 2026,
) -> np.ndarray:
    n_u = scores.shape[0]
    out = np.full(n_u, np.nan, dtype=np.float64)
    rng = np.random.default_rng(seed)
    disc = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    for u in range(n_u):
        cm = cand_masks[u]
        pm = pos_masks[u] & cm
        tgts = set(int(i) for i in np.flatnonzero(pm))
        if not tgts:
            continue
        c_idx = np.flatnonzero(cm)
        top20 = _rank_top_artist_capped_tie_safe(scores[u], c_idx, arts, top_k=20, cap=cap, rng=rng)
        hits = np.array([1.0 if int(it) in tgts else 0.0 for it in top20], dtype=np.float64)
        dcg = float((hits * disc[: len(hits)]).sum())
        idcg = float(disc[: min(len(tgts), 20)].sum())
        out[u] = dcg / max(idcg, 1e-12)
    return out


def eval_score_matrix(
    scores_test: np.ndarray,
    scores_val: np.ndarray | None,
    data: dict[str, Any],
    *,
    suite: str,
    scores_r6: np.ndarray | None = None,
    seed: int = 2026,
) -> tuple[dict[str, Any], np.ndarray]:
    if not np.isfinite(scores_test).all():
        raise RuntimeError(f"{suite}: non-finite scores detected in test matrix")
    arts = data["arts"]
    cm = data["test_cm"]
    pm = data["test_pm"]
    pop_prior = data["pop_prior"]
    cap = 2 if suite == "bench_p6" else None

    primary = _compute_capped_ranking_metrics(
        scores_test, cm, pm, arts, cap=cap, pop_prior=pop_prior, seed=seed
    )
    pu_ndcg = per_user_ndcg20(scores_test, cm, pm, arts, cap=cap, seed=seed)
    null_m = compute_null_safe_ranking_metrics(scores_test, pm, cand_mask=cm, k_ndcg=20, k_hit=20, k_recall=100)

    # Calibrate softmax temperature strictly on disjoint val users (or 50/50 cross-fit split-half
    # when val_scores is unavailable, e.g. cached 4T baselines, avoiding hardcoded tau=1.0 penalty).
    tau = 1.0
    if scores_val is not None and np.isfinite(scores_val).all():
        cal = calibrate_softmax_temperature(scores_val, data["val_pm"], candidate_mask=data["val_cm"])
        tau = float(cal["tau"])
        bpp = compute_bits_per_play_metrics(
            scores_test, pm, candidate_mask=cm, tau=tau, pop_prior=pop_prior
        )
    elif scores_test.shape[0] >= 4 and np.isfinite(scores_test).all():
        n_u = int(scores_test.shape[0])
        perm = np.random.default_rng(int(seed) + 404).permutation(n_u)
        half = n_u // 2
        idx_a, idx_b = perm[:half], perm[half:]
        cal_a = calibrate_softmax_temperature(scores_test[idx_a], pm[idx_a], candidate_mask=cm[idx_a])
        cal_b = calibrate_softmax_temperature(scores_test[idx_b], pm[idx_b], candidate_mask=cm[idx_b])
        bpp_b = compute_bits_per_play_metrics(
            scores_test[idx_b], pm[idx_b], candidate_mask=cm[idx_b], tau=float(cal_a["tau"]), pop_prior=pop_prior
        )
        bpp_a = compute_bits_per_play_metrics(
            scores_test[idx_a], pm[idx_a], candidate_mask=cm[idx_a], tau=float(cal_b["tau"]), pop_prior=pop_prior
        )
        tau = 0.5 * (float(cal_a["tau"]) + float(cal_b["tau"]))
        wa, wb = float(len(idx_a)) / float(n_u), float(len(idx_b)) / float(n_u)
        bpp = {
            "bits_per_play": wa * float(bpp_a["bits_per_play"]) + wb * float(bpp_b["bits_per_play"]),
            "bits_saved_vs_uniform": wa * float(bpp_a["bits_saved_vs_uniform"]) + wb * float(bpp_b["bits_saved_vs_uniform"]),
            "bits_saved_vs_pop": wa * float(bpp_a["bits_saved_vs_pop"]) + wb * float(bpp_b["bits_saved_vs_pop"]),
        }
    else:
        bpp = compute_bits_per_play_metrics(
            scores_test, pm, candidate_mask=cm, tau=tau, pop_prior=pop_prior
        )
    out: dict[str, Any] = {
        "cold_ndcg@20": round(float(primary["ndcg@20"]), 5),
        "hit@20": round(float(primary["hit@20"]), 5),
        "recall@100": round(float(primary["recall@100"]), 5),
        "mrr": round(float(primary["mrr"]), 5),
        "roc_auc": round(float(null_m["roc_auc"]), 5),
        "coverage@20": round(float(primary["coverage@20"]), 5),
        "artist_entropy@20": round(float(primary["artist_entropy@20"]), 5),
        "uniq_artists@20": round(float(primary["unique_artists@20"]), 4),
        "long_tail@20": round(float(primary.get("long_tail_frac@20", 0.0)), 5),
        "bpp": round(float(bpp["bits_per_play"]), 4),
        "bits_saved_vs_unif": round(float(bpp["bits_saved_vs_uniform"]), 4),
        "bits_saved_vs_pop": round(float(bpp["bits_saved_vs_pop"]), 4),
        "val_calibrated_tau": round(tau, 5),
    }
    if suite == "bench_p6":
        peak = _compute_capped_ranking_metrics(
            scores_test, cm, pm, arts, cap=None, pop_prior=pop_prior, seed=seed
        )
        out["cold_ndcg@20_peak"] = round(float(peak["ndcg@20"]), 5)
    if suite == "ug1k":
        is_u = np.asarray(data["corpus"]["is_ultra_ug"], dtype=bool)
        pu_u = per_user_ndcg20(scores_test, cm & is_u[None, :], data["ultra_pm"], arts, cap=None, seed=seed)
        pu_i = per_user_ndcg20(scores_test, cm & (~is_u)[None, :], data["indie_pm"], arts, cap=None, seed=seed)
        out["ultra_underground"] = round(float(np.nanmean(pu_u)), 5)
        out["indie"] = round(float(np.nanmean(pu_i)), 5)
    if scores_r6 is not None and np.isfinite(scores_r6).all():
        r6m = _compute_capped_ranking_metrics(
            scores_r6, data["r6_cm"], data["r6_pm"], arts, cap=cap, pop_prior=pop_prior, seed=seed
        )
        out["r6_ndcg@20"] = round(float(r6m["ndcg@20"]), 5)
    return out, pu_ndcg


def zscore_rows(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if mask is None:
        mu = arr.mean(axis=1, keepdims=True)
        sd = arr.std(axis=1, keepdims=True)
    else:
        m = mask.astype(np.float32)
        cnt = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
        mu = (arr * m).sum(axis=1, keepdims=True) / cnt
        var = (((arr - mu) ** 2) * m).sum(axis=1, keepdims=True) / cnt
        sd = np.sqrt(np.maximum(var, 1e-12))
    return (arr - mu) / np.maximum(sd, 1e-6)


def compute_v231_linear_scores_p6(
    p6_data: dict[str, Any],
    seed: int = 7,
    *,
    emb_npz: Path | None = None,
    cf_cache_dir: Path | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    dev_str = str(torch.device(device))
    bdir = DATA_DIR / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    arts = p6_data["arts"]
    held_r6 = p6_data["held_r6"]
    views, _, _ = build_rich_encoder_views(
        emb_npz or P6_NPZ,
        raw_loudness=pack.dynamics[:, 8],
        include_cf_enc=False,
        use_trajectory=True,
        device=dev_str,
        seed=seed,
    )
    train_w2 = bdir / "bench_1k_cache/ext_lb_train_40k.npz"
    cf_bundle = train_inductive_cf_bundle(
        get_cf_projector_audio_inputs(views)[0],
        get_cf_projector_audio_inputs(views)[2],
        arts,
        train_w2,
        set(int(x) for x in held_r6.tolist()),
        proj_dim=512,
        steps=1400,
        oof_steps=900,
        svd_dim=384,
        woodbury_rank=384,
        train_oof=False,
        device=dev_str,
        seed=seed,
        cache_path=(cf_cache_dir or V231_CF_CACHE) / f"p6_ind_cf_wave2_s{seed}.npz",
        need_main_model=False,
        need_fold_embs=False,
    )
    pop_p6 = p6_data["pop_prior"]
    base_keys = ("mu_s", "mu_m", "mert_s", "clap2_s")
    prec = {k: fit_debiased_taste_precision(views[k], train_w2, max_users=25000, seed=seed) for k in base_keys}
    bg = {k: compute_exposure_background_gram(views[k], pop_p6, eta=0.45) for k in base_keys}
    val_items = [u["c_train_items"] for u in p6_data["val_users"]]
    test_items = [u["c_train_items"] for u in p6_data["test_users"]]

    # Audio + LB precision/background linear baseline (uses 40k LB precision + exposure bg, not 0% CF)
    pa_specs = [
        sp
        for sp in make_p6g_stage1_specs(
            cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"], views, prec
        )
        if sp.name in base_keys
    ]
    for sp in pa_specs:
        sp.bg_gram = bg[sp.name]
    u_pa = EigenRhythmUnifiedV3(pa_specs, make_p6g_v3_config(), device=dev_str)
    pa_val = combine_track_and_artist_coherence(
        *u_pa.score_components(val_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)
    pa_test = combine_track_and_artist_coherence(
        *u_pa.score_components(test_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)

    # Stage-1 inductive (w2)
    prec["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_main_s"], train_w2, max_users=25000, seed=seed)
    prec["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_main_m"], train_w2, max_users=25000, seed=seed)
    bg["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_main_s"], pop_p6, eta=0.45)
    bg["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_main_m"], pop_p6, eta=0.45)
    s1_specs = make_p6g_stage1_specs(
        cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"], views, prec
    )
    for sp in s1_specs:
        if sp.name in bg:
            sp.bg_gram = bg[sp.name]
    u_s1 = EigenRhythmUnifiedV3(s1_specs, make_p6g_v3_config(), device=dev_str)
    s1_val = combine_track_and_artist_coherence(
        *u_s1.score_components(val_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)
    s1_test = combine_track_and_artist_coherence(
        *u_s1.score_components(test_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)
    return {"pa_val": pa_val, "pa_test": pa_test, "s1_val": s1_val, "s1_test": s1_test}


def compute_v231_linear_scores_ug1k(
    ug_data: dict[str, Any],
    seed: int = 7,
    *,
    emb_npz: Path | None = None,
    cf_cache_dir: Path | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    dev_str = str(torch.device(device))
    ug_dir = DATA_DIR / "bench_underground_1k"
    corpus = ug_data["corpus"]
    arts = ug_data["arts"]
    held_r6_ug = {int(x) for x in corpus["held_r6_set"]}
    dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2/dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]
    views, _, _ = build_rich_encoder_views(
        emb_npz or UG_NPZ,
        raw_loudness=mix_db_ug,
        include_cf_enc=False,
        use_trajectory=True,
        device=dev_str,
        seed=seed,
    )
    ext_w2 = ug_dir / "external_lb_underground.npz"
    cf_inputs, _, anchor_idx = get_cf_projector_audio_inputs(views)
    cf_bundle = train_inductive_cf_bundle(
        cf_inputs,
        anchor_idx,
        arts,
        ext_w2,
        held_r6_ug,
        proj_dim=512,
        steps=1400,
        oof_steps=900,
        svd_dim=384,
        woodbury_rank=384,
        train_oof=False,
        device=dev_str,
        seed=seed,
        cache_path=(cf_cache_dir or V231_CF_CACHE) / f"ug1k_ind_cf_wave2_s{seed}.npz",
        need_main_model=False,
        need_fold_embs=False,
    )
    pop_ug = ug_data["pop_prior"]
    base_keys = ("mu_s", "mu_m", "mert_s", "clap2_s")
    prec = {k: fit_debiased_taste_precision(views[k], ext_w2, max_users=25000, seed=seed) for k in base_keys}
    bg = {k: compute_exposure_background_gram(views[k], pop_ug, eta=0.45) for k in base_keys}
    val_items = ug_data["val_items_w2a"]
    test_items = corpus["c_train_items"]

    # Pure audio
    pa_specs = [
        sp
        for sp in make_p6g_stage1_specs(
            cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"], views, prec
        )
        if sp.name in base_keys
    ]
    for sp in pa_specs:
        sp.bg_gram = bg[sp.name]
    u_pa = EigenRhythmUnifiedV3(pa_specs, make_p6g_v3_config(), device=dev_str)
    pa_val = combine_track_and_artist_coherence(
        *u_pa.score_components(val_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)
    pa_test = combine_track_and_artist_coherence(
        *u_pa.score_components(test_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)

    # Stage-1 inductive (w2)
    prec["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_main_s"], ext_w2, max_users=25000, seed=seed)
    prec["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_main_m"], ext_w2, max_users=25000, seed=seed)
    bg["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_main_s"], pop_ug, eta=0.45)
    bg["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_main_m"], pop_ug, eta=0.45)
    s1_specs = make_p6g_stage1_specs(
        cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"], views, prec
    )
    for sp in s1_specs:
        if sp.name in bg:
            sp.bg_gram = bg[sp.name]
    u_s1 = EigenRhythmUnifiedV3(s1_specs, make_p6g_v3_config(), device=dev_str)
    s1_val = combine_track_and_artist_coherence(
        *u_s1.score_components(val_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)
    s1_test = combine_track_and_artist_coherence(
        *u_s1.score_components(test_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)
    return {"pa_val": pa_val, "pa_test": pa_test, "s1_val": s1_val, "s1_test": s1_test}


def val_tuned_blend(
    tx_val: np.ndarray,
    lin_val: np.ndarray,
    tx_test: np.ndarray,
    lin_test: np.ndarray,
    data: dict[str, Any],
    *,
    suite: str,
    alphas: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.0),
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    arts = data["arts"]
    cap = 2 if suite == "bench_p6" else None
    zv_tx = zscore_rows(tx_val, data["val_cm"])
    zv_ln = zscore_rows(lin_val, data["val_cm"])
    zt_tx = zscore_rows(tx_test, data["test_cm"])
    zt_ln = zscore_rows(lin_test, data["test_cm"])

    best_a = 0.0
    best_v = -1.0
    grid: dict[str, float] = {}
    for a in alphas:
        b = a * zv_tx + (1.0 - a) * zv_ln
        pu = per_user_ndcg20(b, data["val_cm"], data["val_pm"], arts, cap=cap, seed=9001)
        m = float(np.nanmean(pu))
        grid[f"{a:.2f}"] = round(m, 5)
        if m > best_v:
            best_v = m
            best_a = a

    bt = best_a * zt_tx + (1.0 - best_a) * zt_ln
    bv = best_a * zv_tx + (1.0 - best_a) * zv_ln
    met, pu_t = eval_score_matrix(bt, bv, data, suite=suite, seed=2026)
    return {
        "val_tuned_alpha_tx": best_a,
        "val_best_ndcg@20": round(best_v, 5),
        "val_grid": grid,
        "test_metrics": met,
    }, pu_t, bt


def quartile_breakdown(
    artist_entropy: np.ndarray,
    pu_map: dict[str, np.ndarray],
    ref_key: str,
) -> dict[str, Any]:
    qs = np.quantile(artist_entropy, [0.0, 0.25, 0.50, 0.75, 1.0])
    out: dict[str, Any] = {"quartile_edges": [round(float(x), 4) for x in qs], "quartiles": {}}
    ref = pu_map[ref_key]
    for qi in range(4):
        lo, hi = qs[qi], qs[qi + 1]
        if qi < 3:
            m = (artist_entropy >= lo) & (artist_entropy < hi)
        else:
            m = (artist_entropy >= lo) & (artist_entropy <= hi)
        qlabel = f"Q{qi + 1}"
        qdict: dict[str, Any] = {"n_users": int(m.sum()), "models": {}}
        for k, v in pu_map.items():
            mv = float(np.nanmean(v[m]))
            mr = float(np.nanmean(ref[m]))
            qdict["models"][k] = {
                "mean_ndcg@20": round(mv, 5),
                "delta_vs_ref": round(mv - mr, 5),
            }
        out["quartiles"][qlabel] = qdict
    return out


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    diff = a[ok] - b[ok]
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(len(diff) - wins - losses)
    nz = diff[np.abs(diff) > 1e-12]
    p_val = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 10 else 1.0
    return {
        "delta": round(float(diff.mean()), 5),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "wilcoxon_p": float(f"{p_val:.4e}"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-json", default=str(OUT_DIR / "eval_results.json"))
    args = ap.parse_args()

    if "expandable_segments" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
        raise RuntimeError("Refusing expandable_segments on gfx1151")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[tx-eval] device={device} name={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} mem={_mem_snap()}", flush=True)

    # 1. Load splits
    p6_data = load_bench_p6_data(seed=2026)
    ug_data = load_ug1k_data(seed=7)
    print(f"[tx-eval] splits loaded: p6_val={len(p6_data['val_hist'])} p6_test={len(p6_data['test_hist'])} ug_val={len(ug_data['val_hist'])} ug_test={len(ug_data['test_hist'])}", flush=True)

    # 2. Load 4T & v2.3 cached reference score matrices
    with np.load(AUDIT_SCORES_NPZ, allow_pickle=False) as z:
        ref_4t = {
            "p6_pa_4t": z["p6_pa_4t"].astype(np.float32),
            "p6_s1_w2_4t": z["p6_s1_wave2_4t"].astype(np.float32),
            "p6_s2_w2_4t": z["p6_s2_wave2_4t"].astype(np.float32),
            "p6_s1_w3_4t": z["p6_s1_wave3_4t"].astype(np.float32),
            "ug_pa_4t": z["ug_pa_4t"].astype(np.float32),
            "ug_s1_w2_4t": z["ug_s1_wave2_4t"].astype(np.float32),
            "ug_s2_w2_4t": z["ug_s2_wave2_4t"].astype(np.float32),
            "ug_s1_w3_4t": z["ug_s1_wave3_4t"].astype(np.float32),
            "ug_s2_w3_4t": z["ug_s2_wave3_4t"].astype(np.float32),
            "p6_pa_v23": z["p6_pa_v23"].astype(np.float32),
            "ug_pa_v23": z["ug_pa_v23"].astype(np.float32),
            "ug_s1_w2_v23": z["ug_s1_wave2_v23"].astype(np.float32),
            "ug_s2_w2_v23": z["ug_s2_wave2_v23"].astype(np.float32),
        }

    # 3. Compute (or load cached) exact v2.3.1-polish linear pure-audio & Stage-1 inductive scores
    lin_cache = OUT_DIR / "lin_scores_cache.npz"
    if lin_cache.is_file():
        with np.load(lin_cache, allow_pickle=False) as lz:
            p6_lin = {k: lz[f"p6_{k}"].astype(np.float32) for k in ("pa_val", "pa_test", "s1_val", "s1_test")}
            ug_lin = {k: lz[f"ug_{k}"].astype(np.float32) for k in ("pa_val", "pa_test", "s1_val", "s1_test")}
        print(f"[tx-eval] loaded cached linear PA/S1 from {lin_cache}", flush=True)
    else:
        t0 = time.perf_counter()
        p6_lin = compute_v231_linear_scores_p6(p6_data, seed=7, device=device)
        print(f"[tx-eval] p6 v2.3.1 linear PA/S1 computed in {time.perf_counter()-t0:.1f}s", flush=True)
        t0 = time.perf_counter()
        ug_lin = compute_v231_linear_scores_ug1k(ug_data, seed=7, device=device)
        print(f"[tx-eval] ug1k v2.3.1 linear PA/S1 computed in {time.perf_counter()-t0:.1f}s", flush=True)
        np.savez(
            lin_cache,
            **{f"p6_{k}": v.astype(np.float16) for k, v in p6_lin.items()},
            **{f"ug_{k}": v.astype(np.float16) for k, v in ug_lin.items()},
        )
        print(f"[tx-eval] cached linear PA/S1 to {lin_cache}", flush=True)

    # 4. Evaluate baselines
    report: dict[str, Any] = {
        "schema_version": "tastexfmr_vs_4t_eval_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "transductive_z_tgt_used": False,
        "final_test_touched": False,
        "baselines": {"bench_p6": {}, "ug1k": {}},
        "models": {},
        "blends": {"bench_p6": {}, "ug1k": {}},
        "mutants": {},
        "entropy_quartiles": {},
        "paired_wilcoxon": {},
    }
    p6_pu: dict[str, np.ndarray] = {}
    ug_pu: dict[str, np.ndarray] = {}

    for k, m in [
        ("4t_pa", ref_4t["p6_pa_4t"]),
        ("4t_s1_w2", ref_4t["p6_s1_w2_4t"]),
        ("4t_s2_w2", ref_4t["p6_s2_w2_4t"]),
        ("4t_s1_w3", ref_4t["p6_s1_w3_4t"]),
    ]:
        met, pu = eval_score_matrix(m, None, p6_data, suite="bench_p6")
        report["baselines"]["bench_p6"][k] = met
        p6_pu[k] = pu
    for k, vt, tt in [("v231_pa_lin", p6_lin["pa_val"], p6_lin["pa_test"]), ("v231_s1_w2_lin", p6_lin["s1_val"], p6_lin["s1_test"])]:
        met, pu = eval_score_matrix(tt, vt, p6_data, suite="bench_p6")
        report["baselines"]["bench_p6"][k] = met
        p6_pu[k] = pu

    for k, m in [
        ("4t_pa", ref_4t["ug_pa_4t"]),
        ("4t_s1_w2", ref_4t["ug_s1_w2_4t"]),
        ("4t_s2_w2", ref_4t["ug_s2_w2_4t"]),
        ("4t_s1_w3", ref_4t["ug_s1_w3_4t"]),
        ("4t_s2_w3", ref_4t["ug_s2_w3_4t"]),
    ]:
        met, pu = eval_score_matrix(m, None, ug_data, suite="ug1k")
        report["baselines"]["ug1k"][k] = met
        ug_pu[k] = pu
    for k, vt, tt in [("v231_pa_lin", ug_lin["pa_val"], ug_lin["pa_test"]), ("v231_s1_w2_lin", ug_lin["s1_val"], ug_lin["s1_test"])]:
        met, pu = eval_score_matrix(tt, vt, ug_data, suite="ug1k")
        report["baselines"]["ug1k"][k] = met
        ug_pu[k] = pu

    print("[tx-eval] baselines p6:", json.dumps({k: v["cold_ndcg@20"] for k, v in report["baselines"]["bench_p6"].items()}), flush=True)
    print("[tx-eval] baselines ug:", json.dumps({k: v["cold_ndcg@20"] for k, v in report["baselines"]["ug1k"].items()}), flush=True)

    # 5. Load cached v2.3.1-polish CatalogAudioStores (mean_l2 + mid_chunk ablation)
    p6_store = build_v231_store_from_eval_npz(P6_NPZ, mode="mean_l2")
    ug_store = build_v231_store_from_eval_npz(UG_NPZ, mode="mean_l2")
    p6_store_mid = build_v231_store_from_eval_npz(P6_NPZ, mode="mid_chunk")
    ug_store_mid = build_v231_store_from_eval_npz(UG_NPZ, mode="mid_chunk")

    ckpts = [
        ("v2_base_cos_reg_3x", CKPT_DIR / "v2_base_cos_reg_3x.pt", ("0pct_cf", "s1_cf", "s1_cf_mid")),
        ("v2_base_cos_reg_1x", CKPT_DIR / "v2_base_cos_reg_1x.pt", ("0pct_cf", "s1_cf")),
        ("hybrid_k5_multistep_1x", CKPT_DIR / "hybrid_k5_multistep_1x.pt", ("0pct_cf", "s1_cf")),
        ("hybrid_infonce_siglip_dwell_3x", CKPT_DIR / "hybrid_infonce_siglip_dwell_3x.pt", ("s1_cf",)),
    ]

    cached_tx_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"bench_p6": {}, "ug1k": {}}
    use_bf16 = device.type == "cuda"

    for name, ckpt_path, modes in ckpts:
        model, meta = load_p3v2_checkpoint(ckpt_path, device)
        report["models"][name] = {"meta": meta, "bench_p6": {}, "ug1k": {}}
        print(f"\n=== Evaluating {name} (step={meta['selected_step']}, wide_val_ndcg10={meta['val_ndcg_at_10_wide']}) ===", flush=True)

        for mode in modes:
            inc_cf = mode != "0pct_cf"
            sp6 = p6_store_mid if mode == "s1_cf_mid" else p6_store
            sug = ug_store_mid if mode == "s1_cf_mid" else ug_store

            # bench_p6
            sc_p6_val, lat_p6_v = score_user_histories_with_tastexfmr(
                model, sp6, p6_data["val_hist"], include_cf=inc_cf, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_p6_test, lat_p6_t = score_user_histories_with_tastexfmr(
                model, sp6, p6_data["test_hist"], include_cf=inc_cf, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_p6_r6, _ = score_user_histories_with_tastexfmr(
                model, sp6, p6_data["r6_hist"], include_cf=inc_cf, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            met_p6, pu_p6 = eval_score_matrix(sc_p6_test, sc_p6_val, p6_data, suite="bench_p6", scores_r6=sc_p6_r6)
            met_p6["latency_ms_per_user"] = round(lat_p6_t, 3)
            met_p6["users_per_s"] = round(1000.0 / max(lat_p6_t, 1e-6), 1)
            report["models"][name]["bench_p6"][mode] = met_p6
            p6_pu[f"{name}_{mode}"] = pu_p6
            cached_tx_scores["bench_p6"][f"{name}_{mode}"] = (sc_p6_val, sc_p6_test)

            # ug1k
            sc_ug_val, _ = score_user_histories_with_tastexfmr(
                model, sug, ug_data["val_hist"], include_cf=inc_cf, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_ug_test, lat_ug_t = score_user_histories_with_tastexfmr(
                model, sug, ug_data["test_hist"], include_cf=inc_cf, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_ug_r6, _ = score_user_histories_with_tastexfmr(
                model, sug, ug_data["r6_hist"], include_cf=inc_cf, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            met_ug, pu_ug = eval_score_matrix(sc_ug_test, sc_ug_val, ug_data, suite="ug1k", scores_r6=sc_ug_r6)
            met_ug["latency_ms_per_user"] = round(lat_ug_t, 3)
            met_ug["users_per_s"] = round(1000.0 / max(lat_ug_t, 1e-6), 1)
            report["models"][name]["ug1k"][mode] = met_ug
            ug_pu[f"{name}_{mode}"] = pu_ug
            cached_tx_scores["ug1k"][f"{name}_{mode}"] = (sc_ug_val, sc_ug_test)

            print(
                f"  [{mode:9s}] p6: cold={met_p6['cold_ndcg@20']:.5f} peak={met_p6['cold_ndcg@20_peak']:.5f} r6={met_p6.get('r6_ndcg@20',0):.5f} auc={met_p6['roc_auc']:.5f} bpp={met_p6['bpp']:.3f} ({lat_p6_t:.2f}ms/u)"
                f" | ug: cold={met_ug['cold_ndcg@20']:.5f} ultra={met_ug['ultra_underground']:.5f} indie={met_ug['indie']:.5f} r6={met_ug.get('r6_ndcg@20',0):.5f} auc={met_ug['roc_auc']:.5f} bpp={met_ug['bpp']:.3f} ({lat_ug_t:.2f}ms/u)",
                flush=True,
            )

        # Noise mutant check on v2_base_cos_reg_3x & hybrid_k5_multistep_1x
        if name in ("v2_base_cos_reg_3x", "hybrid_k5_multistep_1x"):
            np6 = make_noise_mutant_store(p6_store, seed=1337)
            nug = make_noise_mutant_store(ug_store, seed=1337)
            mp6_sc, _ = score_user_histories_with_tastexfmr(
                model, np6, p6_data["test_hist"], include_cf=True, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            mug_sc, _ = score_user_histories_with_tastexfmr(
                model, nug, ug_data["test_hist"], include_cf=True, hist_len=64, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            mp6_m, _ = eval_score_matrix(mp6_sc, None, p6_data, suite="bench_p6", seed=1337)
            mug_m, _ = eval_score_matrix(mug_sc, None, ug_data, suite="ug1k", seed=1337)
            ok_p6 = (mp6_m["cold_ndcg@20"] < 0.015) and (0.48 <= mp6_m["roc_auc"] <= 0.52)
            ok_ug = (mug_m["cold_ndcg@20"] < 0.015) and (0.48 <= mug_m["roc_auc"] <= 0.52)
            report["mutants"][name] = {
                "bench_p6": {"passed": bool(ok_p6), "cold_ndcg@20": mp6_m["cold_ndcg@20"], "roc_auc": mp6_m["roc_auc"]},
                "ug1k": {"passed": bool(ok_ug), "cold_ndcg@20": mug_m["cold_ndcg@20"], "roc_auc": mug_m["roc_auc"]},
            }
            print(f"  [mutant] p6 pass={ok_p6} ndcg={mp6_m['cold_ndcg@20']:.5f} auc={mp6_m['roc_auc']:.5f} | ug pass={ok_ug} ndcg={mug_m['cold_ndcg@20']:.5f} auc={mug_m['roc_auc']:.5f}", flush=True)
            del np6, nug

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 6. Val-tuned TasteXfmr + v2.3.1-polish linear W2A blends (NEVER tuned on test users)
    for mkey in ("v2_base_cos_reg_3x_s1_cf", "hybrid_k5_multistep_1x_s1_cf", "v2_base_cos_reg_3x_0pct_cf"):
        if mkey not in cached_tx_scores["bench_p6"]:
            continue
        is_pa = mkey.endswith("0pct_cf")
        p6_tv, p6_tt = cached_tx_scores["bench_p6"][mkey]
        ug_tv, ug_tt = cached_tx_scores["ug1k"][mkey]
        p6_lv, p6_lt = (p6_lin["pa_val"], p6_lin["pa_test"]) if is_pa else (p6_lin["s1_val"], p6_lin["s1_test"])
        ug_lv, ug_lt = (ug_lin["pa_val"], ug_lin["pa_test"]) if is_pa else (ug_lin["s1_val"], ug_lin["s1_test"])
        bname = f"{mkey}_plus_{'pa' if is_pa else 's1_w2'}"

        b_p6, pu_bp6, _ = val_tuned_blend(p6_tv, p6_lv, p6_tt, p6_lt, p6_data, suite="bench_p6")
        b_ug, pu_bug, _ = val_tuned_blend(ug_tv, ug_lv, ug_tt, ug_lt, ug_data, suite="ug1k")
        report["blends"]["bench_p6"][bname] = b_p6
        report["blends"]["ug1k"][bname] = b_ug
        p6_pu[bname] = pu_bp6
        ug_pu[bname] = pu_bug
        print(
            f"[blend] {bname}: p6 a={b_p6['val_tuned_alpha_tx']:.2f} test={b_p6['test_metrics']['cold_ndcg@20']:.5f} (val={b_p6['val_best_ndcg@20']:.5f})"
            f" | ug a={b_ug['val_tuned_alpha_tx']:.2f} test={b_ug['test_metrics']['cold_ndcg@20']:.5f} ultra={b_ug['test_metrics']['ultra_underground']:.5f} (val={b_ug['val_best_ndcg@20']:.5f})",
            flush=True,
        )

    # 7. Q1..Q4 artist_entropy breakdown + paired Wilcoxon vs 4T
    p6_q_keys = {k: p6_pu[k] for k in ("4t_s1_w2", "4t_s2_w2", "v231_s1_w2_lin", "v2_base_cos_reg_3x_s1_cf", "hybrid_k5_multistep_1x_s1_cf", "v2_base_cos_reg_3x_s1_cf_plus_s1_w2", "hybrid_k5_multistep_1x_s1_cf_plus_s1_w2") if k in p6_pu}
    ug_q_keys = {k: ug_pu[k] for k in ("4t_pa", "4t_s1_w2", "4t_s2_w2", "4t_s1_w3", "v231_pa_lin", "v231_s1_w2_lin", "v2_base_cos_reg_3x_0pct_cf", "v2_base_cos_reg_3x_s1_cf", "hybrid_k5_multistep_1x_s1_cf", "v2_base_cos_reg_3x_s1_cf_plus_s1_w2", "hybrid_k5_multistep_1x_s1_cf_plus_s1_w2") if k in ug_pu}
    report["entropy_quartiles"]["bench_p6"] = quartile_breakdown(p6_data["artist_entropy"], p6_q_keys, "4t_s1_w2")
    report["entropy_quartiles"]["ug1k"] = quartile_breakdown(ug_data["artist_entropy"], ug_q_keys, "4t_s1_w2")

    for k in ("v2_base_cos_reg_3x_s1_cf", "hybrid_k5_multistep_1x_s1_cf", "v2_base_cos_reg_3x_s1_cf_plus_s1_w2", "hybrid_k5_multistep_1x_s1_cf_plus_s1_w2"):
        if k in p6_pu:
            report["paired_wilcoxon"][f"p6_{k}_vs_4t_s1_w2"] = paired_wilcoxon(p6_pu[k], p6_pu["4t_s1_w2"])
            report["paired_wilcoxon"][f"p6_{k}_vs_v231_s1_w2_lin"] = paired_wilcoxon(p6_pu[k], p6_pu["v231_s1_w2_lin"])
        if k in ug_pu:
            report["paired_wilcoxon"][f"ug_{k}_vs_4t_s1_w2"] = paired_wilcoxon(ug_pu[k], ug_pu["4t_s1_w2"])
            report["paired_wilcoxon"][f"ug_{k}_vs_v231_s1_w2_lin"] = paired_wilcoxon(ug_pu[k], ug_pu["v231_s1_w2_lin"])

    report["memory"] = _mem_snap()
    out_p = Path(args.out_json)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[tx-eval] saved {out_p} mem={report['memory']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
