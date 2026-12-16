"""Leakage-free personal `library.db` v2 evaluator (`personal_library_v2`).

Fixes Wave-2 Audit Finding #14 cleanly in a standalone module (without colliding with
sibling workers editing `bench/v2_suite.py`):
  1. **Contrastive / negative-sampled ridge** (`solve_contrastive_personal_ridge`):
     replaces positive-only ridge (`y = 1` over played items with zero negative contrast,
     which collapsed `chrono_new_vs_skip_auc` to `0.392`) with balanced discriminative
     ridge contrasting positive plays (`y = +1`) against training-side unplayed / skipped
     tracks (`y = -1`).
  2. **Inductive (non-transductive) PCA whitening** (`fit_transform_inductive_whitener`,
     `build_inductive_personal_joint`): fits PCA whiteners strictly on the training mask
     (`~held_art_mask` for unseen-artist eval; pre-cutoff-safe tracks for chronological
     eval) and transforms held-out tracks using the frozen train whitener.
  3. **Repeat-free, regime-matched `tau` calibration** (`calibrate_unseen_chrono_tau`,
     `calibrate_disjoint_artist_val_tau`): never leaks in-sample repeat plays (`t < cutoff`
     tracks played again `>= cutoff`) into `tau` calibration, and calibrates unseen-artist
     `tau` on a disjoint training-artist validation fold of the exact same scoring regime.
  4. **Empty-artist guard**: assigns unique synthetic artist IDs to tracks with empty
     artist metadata so unrelated unknown-artist tracks never collapse into one mega-artist.

Strictly read-only on `data/library.db` (`mode=ro`, verified by pre/post stat check).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
    eval_personal_library_ro,
    load_personal_readonly_context,
)
from eigenrhythm.bench.personal_p6f import build_universe_readonly
from eigenrhythm.bench.phase7_eval import _l2_norm
from eigenrhythm.model.data import load_store
from eigenrhythm.model.eval import _hash_holdout
from eigenrhythm.model.whitening import PCAWhitener


def _safe_artist_key(key: str, artist: str | None) -> str:
    """Prevent empty/missing artist strings from collapsing into one mega-artist."""
    s = (artist or "").strip()
    return s if s else f"__unknown_artist_{key}"


def fit_transform_inductive_whitener(
    raw_emb: np.ndarray,
    fit_mask: np.ndarray,
    *,
    k: int,
    eps_ratio: float = 0.01,
    power: float = 0.50,
    drop_pc1: bool = False,
    seed: int = 7,
) -> np.ndarray:
    """Fit `PCAWhitener` strictly on `raw_emb[fit_mask]` and inductively transform all rows."""
    arr = np.asarray(raw_emb, dtype=np.float64)
    arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    mask = np.asarray(fit_mask, dtype=bool)
    if mask.shape != (arr.shape[0],):
        raise ValueError(f"fit_mask shape {mask.shape} != ({arr.shape[0]},)")
    n_fit = int(mask.sum())
    if n_fit < 3:
        raise ValueError(f"Need at least 3 training tracks to fit inductive PCA whitener, got {n_fit}")
    arr_fit = arr[mask]
    xc = arr_fit - arr_fit.mean(axis=0, keepdims=True)
    mean_eig = float(np.sum(xc * xc) / max((n_fit - 1) * arr_fit.shape[1], 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    k_eff = max(1, min(int(k), arr_fit.shape[1] - (1 if drop_pc1 else 0), n_fit - 2))
    wh = PCAWhitener.fit(arr_fit, k=k_eff, lam=lam, power=power, drop_pc1=drop_pc1, seed=seed)
    return wh.transform(arr, l2_norm=True).astype(np.float32, copy=False)


def build_inductive_personal_joint(
    mu_raw: np.ndarray,
    c2_raw: np.ndarray,
    mx_raw: np.ndarray,
    cf_raw: np.ndarray | None,
    fit_mask: np.ndarray,
    *,
    seed: int = 7,
) -> np.ndarray:
    """Build multi-view personal embeddings with all whiteners fit strictly on `fit_mask`."""
    mu_e = fit_transform_inductive_whitener(
        mu_raw, fit_mask, k=min(256, mu_raw.shape[1]), eps_ratio=0.01, seed=seed
    )
    c2_e = fit_transform_inductive_whitener(
        c2_raw, fit_mask, k=min(256, c2_raw.shape[1]), eps_ratio=0.01, seed=seed + 1
    )
    mx_e = fit_transform_inductive_whitener(
        mx_raw, fit_mask, k=min(256, mx_raw.shape[1]), eps_ratio=0.01, seed=seed + 2
    )
    if cf_raw is not None:
        cf_e = _l2_norm(cf_raw)
        return _l2_norm(np.concatenate([0.50 * cf_e, 0.25 * mu_e, 0.15 * c2_e, 0.10 * mx_e], axis=1))
    return _l2_norm(np.concatenate([0.45 * mu_e, 0.35 * c2_e, 0.20 * mx_e], axis=1))


def solve_contrastive_personal_ridge(
    emb: np.ndarray,
    ev_i: np.ndarray,
    ev_t: np.ndarray,
    *,
    train_pool_mask: np.ndarray,
    skip_i: np.ndarray | None = None,
    lam: float = 8.0,
    bg_scale: float = 1.0,
    skip_weight: float = 2.0,
    decay_tau_sec: float = 365.0 * 86400.0 * 2.0,
) -> np.ndarray:
    """Balanced contrastive ridge (`y=+1` positives vs `y=-1` training unplayed/skipped negatives).

    Eliminates positive-only ridge collapse: common hub/mean offsets shared by positives and
    negatives cancel exactly when `bg_scale=1.0`, and the Gram matrix incorporates both positive
    and negative covariance strictly within `train_pool_mask` (zero test/held-out leakage).
    """
    n_items, d = emb.shape
    pool_m = np.asarray(train_pool_mask, dtype=bool)
    if pool_m.shape != (n_items,):
        raise ValueError(f"train_pool_mask shape {pool_m.shape} != ({n_items},)")

    ev_idx = np.asarray(ev_i, dtype=np.int64)
    ev_ts = np.asarray(ev_t, dtype=np.float64)
    if ev_idx.size > 0:
        keep_ev = (ev_idx >= 0) & (ev_idx < n_items) & pool_m[np.clip(ev_idx, 0, max(n_items - 1, 0))]
        ev_idx = ev_idx[keep_ev]
        ev_ts = ev_ts[keep_ev]
    if ev_idx.size == 0:
        return np.zeros(n_items, dtype=np.float32)

    t_max = float(ev_ts.max())
    w_ev = np.exp(-(t_max - ev_ts) / max(float(decay_tau_sec), 1.0)).astype(np.float64)
    uniq_pos, inv = np.unique(ev_idx, return_inverse=True)
    w_pos = np.bincount(inv, weights=w_ev).astype(np.float64)
    total_pos_w = float(w_pos.sum())
    if total_pos_w <= 0.0:
        return np.zeros(n_items, dtype=np.float32)

    e64 = np.asarray(emb, dtype=np.float64)
    x_pos = e64[uniq_pos]
    gram = (x_pos.T * w_pos) @ x_pos + float(lam) * np.eye(d, dtype=np.float64)
    rhs = (x_pos.T * w_pos).sum(axis=1)

    # Build strictly training-side negative pool: unplayed tracks + explicit pre-cutoff skips in pool_m
    pos_mask = np.zeros(n_items, dtype=bool)
    pos_mask[uniq_pos] = True
    neg_mask = pool_m & (~pos_mask)

    skip_mask = np.zeros(n_items, dtype=bool)
    if skip_i is not None:
        sk_arr = np.asarray(skip_i, dtype=np.int64)
        sk_arr = sk_arr[(sk_arr >= 0) & (sk_arr < n_items)]
        if sk_arr.size > 0:
            skip_mask[sk_arr] = True
            skip_mask &= pool_m & (~pos_mask)
            neg_mask |= skip_mask

    neg_idx = np.flatnonzero(neg_mask)
    if neg_idx.size > 0 and float(bg_scale) > 0.0:
        raw_neg_w = np.where(skip_mask[neg_idx], float(skip_weight), 1.0).astype(np.float64)
        w_neg = raw_neg_w * (float(bg_scale) * total_pos_w / float(raw_neg_w.sum()))
        x_neg = e64[neg_idx]
        gram = gram + (x_neg.T * w_neg) @ x_neg
        rhs = rhs - (x_neg.T * w_neg).sum(axis=1)

    coef = np.linalg.solve(gram, rhs)
    return (e64 @ coef).astype(np.float32)


def calibrate_unseen_chrono_tau(
    s_chrono: np.ndarray,
    plays_by_key: Mapping[str, Sequence[float]],
    keys: Sequence[str],
    cutoff: int,
    *,
    local_mask: np.ndarray,
    held_art_mask: np.ndarray,
) -> dict[str, Any] | None:
    """Calibrate `tau` strictly on UNSEEN post-cutoff plays (zero repeat-play leakage)."""
    pre_played = np.array(
        [any(float(t) < float(cutoff) for t in plays_by_key.get(k, ())) for k in keys],
        dtype=bool,
    )
    post_played = np.array(
        [any(float(t) >= float(cutoff) for t in plays_by_key.get(k, ())) for k in keys],
        dtype=bool,
    )
    val_cand = np.asarray(local_mask, dtype=bool) & (~np.asarray(held_art_mask, dtype=bool)) & (~pre_played)
    val_pos = val_cand & post_played
    if int(val_pos.sum()) == 0 or int(val_cand.sum()) <= int(val_pos.sum()):
        return None
    cal = calibrate_softmax_temperature(
        s_chrono[val_cand][None, :],
        val_pos[val_cand][None, :],
        np.ones((1, int(val_cand.sum())), dtype=bool),
    )
    cal["n_val_unseen_pos"] = int(val_pos.sum())
    cal["n_val_unseen_cand"] = int(val_cand.sum())
    return cal


def calibrate_disjoint_artist_val_tau(
    mu_raw: np.ndarray,
    c2_raw: np.ndarray,
    mx_raw: np.ndarray,
    cf_raw: np.ndarray | None,
    *,
    keys: Sequence[str],
    art_of: Mapping[str, str],
    plays_by_key: Mapping[str, Sequence[float]],
    local_mask: np.ndarray,
    held_art_mask: np.ndarray,
    lam: float = 8.0,
    bg_scale: float = 1.0,
    seed: int = 7,
) -> dict[str, Any] | None:
    """Calibrate `tau` on a disjoint training-artist validation fold matching `s_artist`'s regime."""
    train_local_mask = np.asarray(local_mask, dtype=bool) & (~np.asarray(held_art_mask, dtype=bool))
    train_arts = sorted({art_of[k] for k, m in zip(keys, train_local_mask) if m})
    if len(train_arts) < 4:
        return None

    val_arts = {a for a in train_arts if _hash_holdout(f"personal_val_tau::{a}")}
    if not val_arts or len(val_arts) == len(train_arts):
        rng = np.random.default_rng(int(seed) + 901)
        perm = rng.permutation(len(train_arts))
        n_val_a = max(1, len(train_arts) // 5)
        val_arts = {train_arts[int(i)] for i in perm[:n_val_a]}

    val_art_mask = np.array([art_of[k] in val_arts for k in keys], dtype=bool) & train_local_mask
    subtrain_fit_mask = (~np.asarray(held_art_mask, dtype=bool)) & (~val_art_mask)
    val_pos_mask = np.array([len(plays_by_key.get(k, ())) > 0 for k in keys], dtype=bool) & val_art_mask
    if int(subtrain_fit_mask.sum()) < 3 or int(val_pos_mask.sum()) == 0 or int(val_art_mask.sum()) <= int(val_pos_mask.sum()):
        return None

    sub_idxs: list[int] = []
    sub_ts: list[float] = []
    for i, k in enumerate(keys):
        if not (train_local_mask[i] and not val_art_mask[i]):
            continue
        for t in plays_by_key.get(k, ()):
            sub_idxs.append(i)
            sub_ts.append(float(t))
    if not sub_idxs:
        return None

    joint_sub = build_inductive_personal_joint(
        mu_raw, c2_raw, mx_raw, cf_raw, subtrain_fit_mask, seed=seed + 31
    )
    s_val_artist = solve_contrastive_personal_ridge(
        joint_sub,
        np.asarray(sub_idxs, dtype=np.int64),
        np.asarray(sub_ts, dtype=np.float64),
        train_pool_mask=subtrain_fit_mask,
        lam=lam,
        bg_scale=bg_scale,
    )
    cal = calibrate_softmax_temperature(
        s_val_artist[val_art_mask][None, :],
        val_pos_mask[val_art_mask][None, :],
        np.ones((1, int(val_art_mask.sum())), dtype=bool),
    )
    cal["n_val_artists"] = len(val_arts)
    cal["n_val_pos"] = int(val_pos_mask.sum())
    cal["n_val_cand"] = int(val_art_mask.sum())
    return cal


def score_personal_chrono_zero_leak(
    mu_raw: np.ndarray,
    c2_raw: np.ndarray,
    mx_raw: np.ndarray,
    cf_raw: np.ndarray | None,
    *,
    keys: Sequence[str],
    plays_by_key: Mapping[str, Sequence[float]],
    quodlibet_by_key: Mapping[str, Mapping[str, Any]] | None,
    local_mask: np.ndarray,
    cutoff: int,
    lam: float = 8.0,
    bg_scale: float = 1.0,
    seed: int = 7,
) -> np.ndarray:
    """Score chronological personal split using strictly pre-cutoff (`< cutoff`) information only.

    Never peeks at `t >= cutoff` plays or post-cutoff skips:
      - Inductive whitener is fit strictly on pre-cutoff active tracks (`< cutoff`).
      - Contrastive ridge uses `train_pool_mask=local_mask` so post-cutoff test positives and
        post-cutoff test skips are treated identically as unlabeled background.
    """
    n_items = len(keys)
    local_m = np.asarray(local_mask, dtype=bool)
    ch_idxs: list[int] = []
    ch_ts: list[float] = []
    ch_skip_list: list[int] = []
    pre_cutoff_mask = np.zeros(n_items, dtype=bool)

    for i, k in enumerate(keys):
        if not local_m[i]:
            continue
        for t in plays_by_key.get(k, ()):
            if float(t) < float(cutoff):
                ch_idxs.append(i)
                ch_ts.append(float(t))
                pre_cutoff_mask[i] = True
        if quodlibet_by_key is not None:
            q = quodlibet_by_key.get(k)
            if q:
                last_act = max(int(q.get("last_played", 0)), int(q.get("last_started", 0)))
                if 0 < last_act < int(cutoff):
                    pre_cutoff_mask[i] = True
                    if int(q.get("skip_count", 0)) >= 1 and int(q.get("play_count", 0)) == 0:
                        ch_skip_list.append(i)

    ch_ev_i = np.asarray(ch_idxs, dtype=np.int64)
    ch_ev_t = np.asarray(ch_ts, dtype=np.float64)
    ch_skip_i = np.asarray(ch_skip_list, dtype=np.int64) if ch_skip_list else None
    chrono_whitener_mask = pre_cutoff_mask if int(pre_cutoff_mask.sum()) >= 3 else local_m

    joint_chrono = build_inductive_personal_joint(
        mu_raw, c2_raw, mx_raw, cf_raw, chrono_whitener_mask, seed=seed
    )
    return solve_contrastive_personal_ridge(
        joint_chrono,
        ch_ev_i,
        ch_ev_t,
        train_pool_mask=local_m,
        skip_i=ch_skip_i,
        lam=lam,
        bg_scale=bg_scale,
    )


def evaluate_personal_library_v2(
    data_root: Path,
    *,
    personal_emb_npz: Path,
    seed: int = 7,
    lam: float = 8.0,
    bg_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate personal `library.db` strictly read-only (`mode=ro`) with zero leakage."""
    db_path = data_root / "library.db"
    stat_before = (db_path.stat().st_size, db_path.stat().st_mtime_ns)

    p_ctx = load_personal_readonly_context(data_root)
    store = load_store(data_root / "embeddings")
    uni = build_universe_readonly(db_path, store)
    p_k2i = {k: i for i, k in enumerate(store.keys)}
    n_items = len(store.keys)
    cutoff = int(p_ctx["cutoff"])

    raw_art_of = dict(zip(uni.keys, uni.artist))
    art_of = {k: _safe_artist_key(k, raw_art_of.get(k, "")) for k in store.keys}
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0 and k in p_k2i]
    held_arts = {a for a in sorted({art_of[k] for k in local}) if _hash_holdout(a)}

    local_mask = np.zeros(n_items, dtype=bool)
    for k in local:
        local_mask[p_k2i[k]] = True
    held_art_mask = np.array([art_of[k] in held_arts for k in store.keys], dtype=bool) & local_mask
    held_pos_mask = np.array(
        [(art_of[k] in held_arts) and (len(uni.plays.get(k, [])) > 0) for k in store.keys],
        dtype=bool,
    ) & local_mask

    def _build_ev(for_artist: bool) -> tuple[np.ndarray, np.ndarray]:
        idxs: list[int] = []
        ts_l: list[float] = []
        for k in local:
            if for_artist and art_of[k] in held_arts:
                continue
            i = p_k2i[k]
            for t in uni.plays.get(k, []):
                if not for_artist and t >= cutoff:
                    continue
                idxs.append(i)
                ts_l.append(float(t))
        return np.asarray(idxs, dtype=np.int64), np.asarray(ts_l, dtype=np.float64)

    ar_ev_i, ar_ev_t = _build_ev(for_artist=True)

    # Extract explicit non-held-out artist skips from uni.quodlibet for the unseen-artist split.
    ar_skip_list: list[int] = []
    ql_map = getattr(uni, "quodlibet", None)
    if isinstance(ql_map, Mapping):
        for k in local:
            i = p_k2i[k]
            q = ql_map.get(k)
            if not q:
                continue
            sk_cnt = int(q.get("skip_count", 0))
            pl_cnt = int(q.get("play_count", 0))
            if art_of[k] not in held_arts and sk_cnt >= 1 and pl_cnt == 0:
                ar_skip_list.append(i)
    ar_skip_i = np.asarray(ar_skip_list, dtype=np.int64) if ar_skip_list else None

    with np.load(personal_emb_npz, allow_pickle=False) as d:
        keys_np = [str(k) for k in d["keys"]]
        has_cf = "cf_emb" in d.files
        cf_raw_all = _l2_norm(np.asarray(d["cf_emb"], dtype=np.float32).mean(axis=1)) if has_cf else None
        mu_raw_all = _l2_norm(np.asarray(d["mulan_emb"], dtype=np.float32).mean(axis=1))
        c2_raw_all = _l2_norm(np.asarray(d["clap2_emb"], dtype=np.float32).mean(axis=1))
        mx_raw_all = _l2_norm(np.asarray(d["stream_mix"], dtype=np.float32).mean(axis=1))

    idx_map = {k: i for i, k in enumerate(keys_np)}
    order = np.array([idx_map[k] for k in store.keys], dtype=np.int64)
    mu_ord = mu_raw_all[order]
    c2_ord = c2_raw_all[order]
    mx_ord = mx_raw_all[order]
    cf_ord = cf_raw_all[order] if cf_raw_all is not None else None

    # Strictly inductive, zero-future-leakage scoring:
    # - chrono split uses strictly pre-cutoff (< cutoff) activity for whitening and treats all
    #   post-cutoff tracks symmetrically inside train_pool_mask=local_mask.
    # - artist split fits strictly on ~held_art_mask (never touching held-out artist tracks).
    s_chrono = score_personal_chrono_zero_leak(
        mu_ord,
        c2_ord,
        mx_ord,
        cf_ord,
        keys=store.keys,
        plays_by_key=uni.plays,
        quodlibet_by_key=ql_map if isinstance(ql_map, Mapping) else None,
        local_mask=local_mask,
        cutoff=cutoff,
        lam=lam,
        bg_scale=bg_scale,
        seed=seed,
    )
    artist_fit_mask = ~held_art_mask
    joint_artist = build_inductive_personal_joint(
        mu_ord, c2_ord, mx_ord, cf_ord, artist_fit_mask, seed=seed + 10
    )
    s_artist = solve_contrastive_personal_ridge(
        joint_artist,
        ar_ev_i,
        ar_ev_t,
        train_pool_mask=local_mask & artist_fit_mask,
        skip_i=ar_skip_i,
        lam=lam,
        bg_scale=bg_scale,
    )

    pl_pers = CallableRankerPlugin("personal_ro", lambda c: c["scores"])
    res_ch = eval_personal_library_ro(pl_pers, {**p_ctx, "scores": s_chrono})
    res_ar = eval_personal_library_ro(pl_pers, {**p_ctx, "scores": s_artist})
    res_pers = {
        "model": "personal_ro",
        "benchmark": "personal_library_ro",
        "chrono_new_vs_skip_auc": res_ch.get("chrono_new_vs_skip_auc"),
        "artist_local_ndcg@20": res_ar.get("artist_local_ndcg@20"),
        "artist_local_auc": res_ar.get("artist_local_auc"),
        "artist_sticky_auc": res_ar.get("artist_sticky_auc"),
        "latency_ms": res_ar.get("latency_ms"),
    }

    # Disjoint-val calibrated bits_per_play:
    # Prefer regime-matched disjoint training-artist validation fold; fallback to strictly unseen
    # post-cutoff chrono validation (never leaking in-sample repeat plays).
    bits_personal: dict[str, Any] | None = None
    if int(held_pos_mask.sum()) > 0:
        cal_art = calibrate_disjoint_artist_val_tau(
            mu_ord,
            c2_ord,
            mx_ord,
            cf_ord,
            keys=store.keys,
            art_of=art_of,
            plays_by_key=uni.plays,
            local_mask=local_mask,
            held_art_mask=held_art_mask,
            lam=lam,
            bg_scale=bg_scale,
            seed=seed,
        )
        if cal_art is not None:
            tau_source = "disjoint_artist_val"
            cal = cal_art
        else:
            cal = calibrate_unseen_chrono_tau(
                s_chrono,
                uni.plays,
                store.keys,
                cutoff,
                local_mask=local_mask,
                held_art_mask=held_art_mask,
            )
            tau_source = "disjoint_chrono_unseen_val"
        if cal is not None:
            bits_personal = compute_bits_per_play_metrics(
                s_artist[None, :],
                held_pos_mask[None, :],
                held_art_mask[None, :],
                tau=float(cal["tau"]),
            )
            bits_personal["tau_source"] = tau_source
            bits_personal["val_calibration"] = cal

    stat_after = (db_path.stat().st_size, db_path.stat().st_mtime_ns)
    if stat_before != stat_after:
        raise RuntimeError("library.db was modified during strictly read-only evaluation!")

    return {
        "readonly_verified": True,
        "inductive_whitening": True,
        "contrastive_ridge": True,
        "n_items": n_items,
        "metrics": res_pers,
        "bits_unseen_artist": bits_personal,
    }


__all__ = [
    "build_inductive_personal_joint",
    "calibrate_disjoint_artist_val_tau",
    "calibrate_unseen_chrono_tau",
    "evaluate_personal_library_v2",
    "fit_transform_inductive_whitener",
    "score_personal_chrono_zero_leak",
    "solve_contrastive_personal_ridge",
]
