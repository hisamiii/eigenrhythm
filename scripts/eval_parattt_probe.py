#!/usr/bin/env python3
"""Early-signal CPU-only ParaTTT zero-pretraining probe on real v2.3.1-polish val caches.

Strict invariants:
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).
  - ZERO `final_test` contact:
      * `bench_p6_val`: samples strictly from `ext_lb_train_40k.npz` (`seed=9001`, disjoint from
        `external_lb_100k.npz` test users; never opens `external_lb_100k.npz`).
      * `ug1k_val`: samples strictly from the last 18% of `external_lb_underground.npz` (`seed=7+700`;
        never reads `ug1k` test splits).
  - Strictly read-only (`?mode=ro` SQLite where metadata is read).
  - Strictly `0pct_cf`: `cf_emb` is NEVER loaded or passed to any model.
  - Stratified `cal` / `eval` split within the val users: hyperparameters / blend weights are
    chosen strictly on `cal` and reported honestly on disjoint `eval`.
  - Streaming stdout (`flush=True`).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

from eigenrhythm.bench.bench_1k_p6 import (
    canonicalize_entity_artist_ids,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.model.heads_v2 import score_closed_form_ridge
from eigenrhythm.taste_xfmr.eval_bridge import evaluate_scores_apples_to_apples
from eigenrhythm.taste_xfmr.parattt import ParaTTTAdapterConfig, ParaTTTTasteAdapter
from eigenrhythm.taste_xfmr.train import compute_null_safe_ranking_metrics

ALL_AUDIO_VIEWS = ("stream_mix", "mert_emb", "mulan_emb", "clap2_l_emb")
DEFAULT_P6_CACHE = "bench_p6_d87eed587cc5983057b5309cd92db6508aea560214994683683081a3e6ef67b4.npz"
DEFAULT_UG1K_CACHE = "ug1k_dcc571cc77bcaa5dd32e5a766ac4e771cbb856b518138ad83b573e9ae3b5a8a0.npz"


def _l2_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def _order_history_deterministic(items: np.ndarray, plays: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Match eval_bridge.py ordering: ascending play count with deterministic hash tie-break."""
    u_it = items.astype(np.uint64)
    tie = (
        u_it * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
    ) ^ (u_it >> np.uint64(17))
    order = np.lexsort((tie, plays))
    if len(order) > max_len:
        order = order[-max_len:]
    return items[order], plays[order]


def load_multiview_audio_0pct_cf(
    npz_path: Path,
    *,
    pca_dim: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Load strictly 0%-CF multi-view audio features from v2.3.1-polish embedding cache."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Cache NPZ not found: {npz_path}")
    views: list[np.ndarray] = []
    view_map: dict[str, np.ndarray] = {}
    used_keys: list[str] = []
    with np.load(npz_path, allow_pickle=False) as z:
        for key in ALL_AUDIO_VIEWS:
            if key not in z.files:
                continue
            arr = z[key].astype(np.float32)
            # Average over the 3 audio chunks if (N, 3, D)
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite values in cache field {key} of {npz_path.name}")
            vn = _l2_norm(arr)
            views.append(vn)
            view_map[key] = vn
            used_keys.append(key)
        assert "cf_emb" not in used_keys, "0%-CF invariant violated!"
        if not views:
            raise RuntimeError(f"No audio views found in {npz_path}")
        cat = _l2_norm(np.concatenate(views, axis=1).astype(np.float32))

    # Compact unlabeled audio-only projection via pca_lowrank (zero user labels touched).
    full_dim = int(cat.shape[1])
    if pca_dim > 0 and pca_dim < full_dim:
        torch.manual_seed(seed)
        cat_t = torch.from_numpy(cat)
        mu = cat_t.mean(dim=0, keepdim=True)
        _, _, v_mat = torch.pca_lowrank(cat_t - mu, q=pca_dim, center=False, niter=4)
        proj = _l2_norm(((cat_t - mu) @ v_mat[:, :pca_dim]).numpy()).astype(np.float32)
    else:
        proj = cat
    meta = {
        "npz": npz_path.name,
        "used_keys": used_keys,
        "n_tracks": int(cat.shape[0]),
        "full_dim": full_dim,
        "parattt_dim": int(proj.shape[1]),
        "cf_used": False,
    }
    return proj, cat, view_map, meta


def load_bench_p6_val_only(
    data_dir: Path,
    *,
    max_users: int,
    seed: int = 9001,
) -> dict[str, Any]:
    """Load disjoint bench_p6_val users ONLY (zero contact with external_lb_100k.npz)."""
    bench_dir = data_dir / "bench_p6"
    ext_val_npz = bench_dir / "bench_1k_cache/ext_lb_train_40k.npz"
    fp6 = bench_dir / "fast_pack_p6f.npz"
    with np.load(fp6, allow_pickle=False) as z:
        raw_arts = z["track_artist_id"].astype(np.int64)
        held_r6 = z["held_r6_indices"].astype(np.int64)
    with np.load(ext_val_npz, allow_pickle=False) as zv:
        pop_prior = zv["train_user_pop"].astype(np.float64) if "train_user_pop" in zv else None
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
    val_users, _, _ = sample_stratified_1k_users(
        ext_val_npz,
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=seed,
        track_artist_id_override=arts,
    )
    # Stratified subsample across length buckets before slicing to max_users
    if len(val_users) > max_users:
        idx = np.linspace(0, len(val_users) - 1, max_users, dtype=int)
        val_users = [val_users[int(i)] for i in idx]

    def _unpack(entry: Any, raw_counts: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(entry, tuple) and len(entry) == 2:
            it = np.asarray(entry[0], dtype=np.int64)
            pl = (
                np.asarray(raw_counts, dtype=np.float32)
                if raw_counts is not None
                else np.expm1(np.asarray(entry[1], dtype=np.float32)).clip(min=1.0)
            )
        else:
            it = np.asarray(entry, dtype=np.int64)
            pl = np.asarray(raw_counts, dtype=np.float32) if raw_counts is not None else np.ones(len(it), dtype=np.float32)
        ok = (it >= 0) & (it < n_cat)
        return it[ok], pl[ok]

    histories: list[tuple[np.ndarray, np.ndarray]] = []
    cand_mask = np.zeros((len(val_users), n_cat), dtype=bool)
    pos_mask = np.zeros((len(val_users), n_cat), dtype=bool)
    r6_histories: list[tuple[np.ndarray, np.ndarray]] = []
    r6_cand_mask = np.zeros((len(val_users), n_cat), dtype=bool)
    r6_pos_mask = np.zeros((len(val_users), n_cat), dtype=bool)
    all_idx = np.arange(n_cat, dtype=np.int64)
    for ui, u in enumerate(val_users):
        it, pl = _unpack(u["c_train_items"], u.get("c_train_counts"))
        seen_a = set(int(a) for a in u.get("c_seen_artists", set())) or set(int(arts[i]) for i in it)
        pool = all_idx[~np.isin(arts, list(seen_a))]
        cand_mask[ui, pool] = True
        tgts = np.asarray(list(u["c_test_tracks"]), dtype=np.int64)
        tgts = tgts[(tgts >= 0) & (tgts < n_cat)]
        pos_mask[ui, tgts] = True
        histories.append((it, pl))

        r6_it, r6_pl = _unpack(u["r6_train_items"], u.get("r6_train_counts"))
        r6_seen_a = {int(arts[int(i)]) for i in r6_it}
        r6_pool = held_r6[~np.isin(arts[held_r6], list(r6_seen_a))] if r6_seen_a else held_r6
        r6_cand_mask[ui, r6_pool] = True
        r6_tgts = np.asarray(list(u.get("r6_test_tracks", [])), dtype=np.int64)
        r6_tgts = r6_tgts[(r6_tgts >= 0) & (r6_tgts < n_cat)]
        r6_pos_mask[ui, r6_tgts] = True
        r6_histories.append((r6_it, r6_pl))
    pos_mask &= cand_mask
    r6_pos_mask &= r6_cand_mask
    return {
        "histories": histories,
        "pos_mask": pos_mask,
        "cand_mask": cand_mask,
        "r6_histories": r6_histories,
        "r6_pos_mask": r6_pos_mask,
        "r6_cand_mask": r6_cand_mask,
        "arts": arts,
        "pop_prior": pop_prior,
    }


def load_ug1k_val_only(
    data_dir: Path,
    *,
    max_users: int,
    seed: int = 7,
) -> dict[str, Any]:
    """Load disjoint ug1k_val users ONLY from external_lb_underground.npz last 18%."""
    ext_ug = data_dir / "bench_underground_1k/external_lb_underground.npz"
    with np.load(ext_ug, allow_pickle=False) as z:
        t_ptr = z["t_ptr"]
        t_idx = z["t_idx"]
        t_cnt = z["t_cnt"]
        arts = z["track_artist_id"].astype(np.int64)
        n_cat = int(len(arts))
        pop_prior = (
            z["train_user_pop"].astype(np.float64)
            if "train_user_pop" in z
            else np.bincount(np.clip(t_idx, 0, n_cat - 1), minlength=n_cat).astype(np.float64)
        )
    rng_v = np.random.default_rng(int(seed) + 700)
    cand_u: list[int] = []
    for ui in range(len(t_ptr) - 1):
        s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
        if 15 <= (e - s) <= 1200 and len(set(int(arts[i]) for i in t_idx[s:e])) >= 8:
            cand_u.append(ui)
    rng_v.shuffle(cand_u)
    cand_u = cand_u[:3400]
    val_u_ids = cand_u[int(0.82 * len(cand_u)) :]
    # Sort val users by history length before stratified linspace subsampling
    val_u_ids = sorted(val_u_ids, key=lambda ui: int(t_ptr[ui + 1]) - int(t_ptr[ui]))
    if len(val_u_ids) > max_users:
        idx = np.linspace(0, len(val_u_ids) - 1, max_users, dtype=int)
        val_u_ids = [val_u_ids[int(i)] for i in idx]

    histories: list[tuple[np.ndarray, np.ndarray]] = []
    cand_mask = np.zeros((len(val_u_ids), n_cat), dtype=bool)
    pos_mask = np.zeros((len(val_u_ids), n_cat), dtype=bool)
    all_idx = np.arange(n_cat, dtype=np.int64)
    for row_i, ui in enumerate(val_u_ids):
        s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
        items = t_idx[s:e].astype(np.int64)
        plays = t_cnt[s:e].astype(np.float32)
        u_arts = np.unique(arts[items])
        rng_u = np.random.default_rng(42 + row_i)
        n_hold = min(max(2, round(0.20 * len(u_arts))), len(u_arts) - 3)
        held_a = set(int(a) for a in rng_u.choice(u_arts, size=n_hold, replace=False).tolist())
        tr_m = np.asarray([int(arts[it]) not in held_a for it in items], dtype=bool)
        te_m = ~tr_m
        tr_it, tr_pl = items[tr_m], plays[tr_m]
        te_it = items[te_m]
        seen_a = set(int(arts[it]) for it in tr_it)
        cand_mask[row_i, all_idx[~np.isin(arts, list(seen_a))]] = True
        pos_mask[row_i, te_it] = True
        histories.append((tr_it, tr_pl))
    pos_mask &= cand_mask
    return {
        "histories": histories,
        "pos_mask": pos_mask,
        "cand_mask": cand_mask,
        "r6_histories": None,
        "r6_pos_mask": None,
        "r6_cand_mask": None,
        "arts": arts,
        "pop_prior": pop_prior,
    }


def _stratified_cal_eval_split(histories: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic length-stratified alternating 50/50 cal/eval split."""
    lens = np.asarray([len(h[0]) for h in histories], dtype=np.int64)
    order = np.argsort(lens, kind="stable")
    cal_idx = np.sort(order[0::2])
    eval_idx = np.sort(order[1::2])
    return cal_idx, eval_idx


def _zscore_rows(sc: np.ndarray, cand_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(sc, dtype=np.float32)
    for i in range(sc.shape[0]):
        v = sc[i, cand_mask[i]]
        if v.size == 0:
            continue
        mu = float(v.mean())
        sd = float(v.std()) + 1e-6
        out[i] = (sc[i] - mu) / sd
    return out


def _score_centroid_baseline(emb: np.ndarray, histories: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    out = np.zeros((len(histories), emb.shape[0]), dtype=np.float32)
    for i, (it, pl) in enumerate(histories):
        if len(it) == 0:
            continue
        w = np.log1p(np.clip(pl, 0.0, 1e4)).astype(np.float32)
        w = w / (w.sum() + 1e-8)
        uvec = _l2_norm((emb[it] * w[:, None]).sum(axis=0))
        out[i] = emb @ uvec
    return out


def _score_parattt_adapter(
    emb_low: np.ndarray,
    histories: list[tuple[np.ndarray, np.ndarray]],
    *,
    hist_len: int = 128,
    n_iters: int = 3,
    eta_hidden: float = 0.08,
    eta_readout: float = 0.25,
    alpha_base: float = 0.96,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (raw_v_pred_scores, shrunk_scores, ms_per_user) from ParaTTTTasteAdapter."""
    d_in = int(emb_low.shape[1])
    cfg = ParaTTTAdapterConfig(
        d_in=d_in,
        d_hidden=d_in,
        n_iters=n_iters,
        damping=0.8,
        chunk_size=64,
        alpha_base=alpha_base,
        eta_hidden=eta_hidden,
        eta_readout=eta_readout,
        context_ema=0.35,
        prior_strength=8.0,
        residual_blend=0.35,
        centered=True,
        hidden_delta_rule=True,
        query_tail_k=8,
        query_decay=0.85,
    )
    adapter = ParaTTTTasteAdapter(cfg)
    adapter.eval()

    n_u = len(histories)
    n_cat = emb_low.shape[0]
    raw_scores = np.zeros((n_u, n_cat), dtype=np.float32)
    shrunk_scores = np.zeros((n_u, n_cat), dtype=np.float32)
    emb_t = torch.from_numpy(emb_low).float()
    c_n = F.normalize(emb_t, p=2, dim=-1, eps=1e-6)

    t0 = time.perf_counter()
    with torch.no_grad():
        for i, (it, pl) in enumerate(histories):
            if len(it) == 0:
                continue
            ord_it, ord_pl = _order_history_deterministic(it, pl, hist_len)
            prefix = emb_t[torch.from_numpy(ord_it)]
            plays = torch.from_numpy(ord_pl).float()
            prof = adapter.adapt_user_profile(prefix, plays=plays)
            vp = prof["v_pred"].squeeze(0)
            uv = prof["user_vec"].squeeze(0)
            raw_scores[i] = torch.matmul(c_n, vp).numpy()
            shrunk_scores[i] = torch.matmul(c_n, uv).numpy()
            if (i + 1) % 20 == 0 or (i + 1) == n_u:
                print(f"    parattt progress: {i + 1}/{n_u} users", flush=True)
    ms_per_u = (time.perf_counter() - t0) * 1000.0 / max(1, n_u)
    return raw_scores, shrunk_scores, ms_per_u


def _fmt_metrics(m: dict[str, Any]) -> str:
    r6_s = f" r6_cap2={m['r6_ndcg@20_cap2']:.4f}" if "r6_ndcg@20_cap2" in m else ""
    bpp_s = f" bpp={m['bits_per_play']:.2f}" if np.isfinite(m.get("bits_per_play", float("nan"))) else ""
    return (
        f"cap2={m['ndcg@20_cap2']:.4f} ndcg@20={m['ndcg@20_peak']:.4f} "
        f"auc={m['roc_auc']:.4f}{bpp_s}{r6_s} null_ok={m['beats_null']}"
    )


def _score_aspect_ridge_4view(
    view_map: dict[str, np.ndarray],
    ord_histories: list[tuple[np.ndarray, np.ndarray]],
    cand_mask: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    ridge_inputs = [(it, np.log1p(np.clip(pl, 0.0, 1e4)).astype(np.float32)) for it, pl in ord_histories]
    aspect_parts = []
    used_aspects = []
    for vk in ALL_AUDIO_VIEWS:
        if vk in view_map:
            sc_v = score_closed_form_ridge(view_map[vk], ridge_inputs, lam=10.0, bg_weight=3.0)
            aspect_parts.append(_zscore_rows(sc_v, cand_mask))
            used_aspects.append(vk)
    if not aspect_parts:
        raise RuntimeError("No audio views available for A_aspect_ridge")
    return np.mean(aspect_parts, axis=0).astype(np.float32), used_aspects


def run_suite(
    name: str,
    npz_path: Path,
    split: dict[str, Any],
    *,
    pca_dim: int,
    hist_len: int,
    n_iters: int,
) -> dict[str, Any]:
    histories = split["histories"]
    pos_mask = split["pos_mask"]
    cand_mask = split["cand_mask"]
    r6_histories = split["r6_histories"]
    r6_pos_mask = split["r6_pos_mask"]
    r6_cand_mask = split["r6_cand_mask"]
    arts = split["arts"]
    pop_prior = split["pop_prior"]

    print(f"\n=== [{name}] loading 0%-CF audio cache: {npz_path.name} ===", flush=True)
    emb_low, emb_full, view_map, meta = load_multiview_audio_0pct_cf(npz_path, pca_dim=pca_dim, seed=42)
    print(f"[{name}] views={meta['used_keys']} full_dim={meta['full_dim']} parattt_dim={meta['parattt_dim']} n_tracks={meta['n_tracks']} n_users={len(histories)} hist_len={hist_len}", flush=True)

    # Identical deterministic ordering & hist_len truncation across ALL methods (parity invariant)
    ord_histories = [
        _order_history_deterministic(it, pl, hist_len) if len(it) > 0 else (it, pl)
        for it, pl in histories
    ]
    ord_r6 = (
        [_order_history_deterministic(it, pl, hist_len) if len(it) > 0 else (it, pl) for it, pl in r6_histories]
        if r6_histories is not None
        else None
    )

    cal_idx, eval_idx = _stratified_cal_eval_split(ord_histories)
    assert len(set(cal_idx.tolist()) & set(eval_idx.tolist())) == 0, "cal/eval overlap detected!"
    cal_lens = [len(ord_histories[int(i)][0]) for i in cal_idx]
    eval_lens = [len(ord_histories[int(i)][0]) for i in eval_idx]
    print(
        f"[{name}] split: cal={len(cal_idx)} (len {min(cal_lens)}..{max(cal_lens)}) "
        f"eval={len(eval_idx)} (len {min(eval_lens)}..{max(eval_lens)}) (zero final_test contact)",
        flush=True,
    )

    # 1. Baseline centroids on identical truncated histories (128-d same-space & full 4-view 2240-d)
    t0 = time.perf_counter()
    sc_cent_low = _score_centroid_baseline(emb_low, ord_histories)
    sc_cent = _score_centroid_baseline(emb_full, ord_histories)
    r6_cent_low = _score_centroid_baseline(emb_low, ord_r6) if ord_r6 is not None else None
    r6_cent = _score_centroid_baseline(emb_full, ord_r6) if ord_r6 is not None else None
    print(f"[{name}] centroids computed in {(time.perf_counter()-t0)*1000:.1f}ms", flush=True)

    # 2. A_aspect_ridge on exact same 4 views AND identical truncated histories
    t0 = time.perf_counter()
    sc_ridge, used_aspects = _score_aspect_ridge_4view(view_map, ord_histories, cand_mask)
    r6_ridge = _score_aspect_ridge_4view(view_map, ord_r6, r6_cand_mask)[0] if (ord_r6 is not None and r6_cand_mask is not None) else None
    assert tuple(used_aspects) == tuple(meta["used_keys"]), f"View mismatch: {used_aspects} vs {meta['used_keys']}"
    print(f"[{name}] A_aspect_ridge ({used_aspects}) computed in {(time.perf_counter()-t0)*1000:.1f}ms", flush=True)

    # 3. ParaTTT zero-pretraining causal adapter on exact same 4-view projection & truncated histories
    sc_pt_raw, sc_pt_shrunk, ms_per_u = _score_parattt_adapter(
        emb_low, ord_histories, hist_len=hist_len, n_iters=n_iters
    )
    r6_pt_raw = r6_pt_shrunk = None
    if ord_r6 is not None:
        r6_pt_raw, r6_pt_shrunk, _ = _score_parattt_adapter(
            emb_low, ord_r6, hist_len=hist_len, n_iters=n_iters
        )
    print(f"[{name}] ParaTTT(n_iters={n_iters}) computed: {ms_per_u:.2f} ms/user", flush=True)

    # 4. Null sanity mutant (Gaussian noise scores)
    rng = np.random.default_rng(123)
    sc_null = rng.standard_normal(sc_cent.shape).astype(np.float32)
    r6_null = rng.standard_normal(sc_cent.shape).astype(np.float32) if ord_r6 is not None else None

    # Calibrate ParaTTT + A_aspect_ridge blend strictly on `cal` split!
    z_pt = _zscore_rows(sc_pt_raw, cand_mask)
    z_ri = _zscore_rows(sc_ridge, cand_mask)
    best_w = 0.0
    best_cal_ndcg = -1.0
    for w in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        blend_cal = (1.0 - w) * z_ri[cal_idx] + w * z_pt[cal_idx]
        mc = compute_null_safe_ranking_metrics(blend_cal, pos_mask[cal_idx], cand_mask[cal_idx])
        if mc["ndcg@20"] > best_cal_ndcg:
            best_cal_ndcg = float(mc["ndcg@20"])
            best_w = w
    sc_blend = (1.0 - best_w) * z_ri + best_w * z_pt
    r6_blend = (
        (1.0 - best_w) * _zscore_rows(r6_ridge, r6_cand_mask) + best_w * _zscore_rows(r6_pt_raw, r6_cand_mask)
        if (r6_ridge is not None and r6_pt_raw is not None and r6_cand_mask is not None)
        else None
    )

    # Also evaluate pure ParaTTT + centroid blend (calibrated on cal)
    z_ce = _zscore_rows(sc_cent, cand_mask)
    best_wc = 0.0
    best_cal_c = -1.0
    for w in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.0):
        bc = (1.0 - w) * z_ce[cal_idx] + w * z_pt[cal_idx]
        mc = compute_null_safe_ranking_metrics(bc, pos_mask[cal_idx], cand_mask[cal_idx])
        if mc["ndcg@20"] > best_cal_c:
            best_cal_c = float(mc["ndcg@20"])
            best_wc = w
    sc_pt_cent = (1.0 - best_wc) * z_ce + best_wc * z_pt
    r6_pt_cent = (
        (1.0 - best_wc) * _zscore_rows(r6_cent, r6_cand_mask) + best_wc * _zscore_rows(r6_pt_raw, r6_cand_mask)
        if (r6_cent is not None and r6_pt_raw is not None and r6_cand_mask is not None)
        else None
    )

    eval_hist_items = [ord_histories[int(i)][0] for i in eval_idx]
    results = {}
    for label, sc, r6_sc in (
        ("null_gaussian", sc_null, r6_null),
        ("baseline_centroid_128d", sc_cent_low, r6_cent_low),
        ("baseline_centroid_full", sc_cent, r6_cent),
        ("A_aspect_ridge", sc_ridge, r6_ridge),
        ("parattt_raw", sc_pt_raw, r6_pt_raw),
        ("parattt_shrunk", sc_pt_shrunk, r6_pt_shrunk),
        (f"parattt+centroid(w={best_wc:.2f})", sc_pt_cent, r6_pt_cent),
        (f"parattt+ridge(w={best_w:.2f})", sc_blend, r6_blend),
    ):
        me = evaluate_scores_apples_to_apples(
            val_scores=sc[cal_idx],
            val_pos_mask=pos_mask[cal_idx],
            val_cand_mask=cand_mask[cal_idx],
            test_scores=sc[eval_idx],
            test_pos_mask=pos_mask[eval_idx],
            test_cand_mask=cand_mask[eval_idx],
            track_artist_id=arts,
            pop_prior=pop_prior,
            r6_scores=r6_sc[eval_idx] if r6_sc is not None else None,
            r6_pos_mask=r6_pos_mask[eval_idx] if (r6_sc is not None and r6_pos_mask is not None) else None,
            r6_cand_mask=r6_cand_mask[eval_idx] if (r6_sc is not None and r6_cand_mask is not None) else None,
            test_hist_items=eval_hist_items,
            latency_ms=ms_per_u if "parattt" in label else None,
            seed=2026,
        )
        assert not me["nonfinite_logits"], f"Non-finite logits for {name}/{label}!"
        results[label] = me
        print(f"  [{name} eval] {label:28s} | {_fmt_metrics(me)}", flush=True)

    return {
        "meta": meta,
        "used_aspects": used_aspects,
        "ms_per_user": ms_per_u,
        "best_w_ridge": best_w,
        "best_w_centroid": best_wc,
        "eval_metrics": results,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CPU-only early ParaTTT probe on real v2.3.1-polish val caches")
    p.add_argument("--data-dir", default="/home/q/Development/Projects/music-discovery/data")
    p.add_argument("--max-users", type=int, default=60)
    p.add_argument("--modes", default="0pct_cf")
    p.add_argument("--device", default="cpu", choices=("cpu",))
    p.add_argument("--pca-dim", type=int, default=128)
    p.add_argument("--hist-len", type=int, default=128)
    p.add_argument("--n-iters", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args(argv)
    torch.set_num_threads(max(1, int(args.threads)))

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if modes != ["0pct_cf"]:
        raise ValueError(f"Only 0pct_cf mode is allowed in this probe, got {modes}")

    data_dir = Path(args.data_dir)
    emb_dir = data_dir / "eval_emb_cache"
    p6_npz = emb_dir / DEFAULT_P6_CACHE
    ug_npz = emb_dir / DEFAULT_UG1K_CACHE

    print(f"[parattt_probe] device={args.device} max_users={args.max_users} modes={modes} pca_dim={args.pca_dim} n_iters={args.n_iters}", flush=True)

    p6_split = load_bench_p6_val_only(data_dir, max_users=args.max_users)
    run_suite("bench_p6_val", p6_npz, p6_split, pca_dim=args.pca_dim, hist_len=args.hist_len, n_iters=args.n_iters)

    ug_split = load_ug1k_val_only(data_dir, max_users=args.max_users)
    run_suite("ug1k_val", ug_npz, ug_split, pca_dim=args.pca_dim, hist_len=args.hist_len, n_iters=args.n_iters)
    return 0


if __name__ == "__main__":
    sys.exit(main())
