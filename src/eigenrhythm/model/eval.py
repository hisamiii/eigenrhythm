"""strict chronological + unseen-artist holdout evaluation, written to docs/EVAL.md.

protocols (all pools are homogeneous in audio source, so no model can win by telling a 30 s preview
from a local file):
  chrono/all        cutoff at the most recent ~30% of matched local plays. train on plays before it.
                    rank every local track; relevance = log2(1 + plays after the cutoff).
  chrono/new        same, but only local tracks with ZERO plays before the cutoff: pure discovery.
  chrono/sticky     previews of songs first heard on YTM after the cutoff: does the score predict which
                    new songs became repeats (>= 2 plays) vs one-offs? (AUC)
  artist/local      20% of artists held out entirely (all their tracks and previews removed from
                    training, all time). rank the held-out artists' local tracks; relevance = log2(1+plays).
  artist/sticky     held-out artists' previews: repeat vs one-off (AUC).

methods:
  actr-recency      no audio: train-window ACT-R activation (only meaningful for chrono/all)
  mean-cosine       frozen features, cosine to the ACT-R-weighted centroid of played items
  mil               multi-depth perceiver MIL, plain bradley-terry, random negatives
  full              + ACT-R-weighted BT, in-album hard negatives, session InfoNCE, ACT-R head, artist GRL
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.config import Config
from eigenrhythm.model.data import build_universe, load_store, make_labels
from eigenrhythm.model.train import VARIANTS, Feats, ensemble_scores, train_ensemble

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- metrics


def _rank_desc_tiebreak(scores: np.ndarray, seed: int = 0) -> np.ndarray:
    """Descending argsort with deterministic seeded tie-breaking for equal scores (RANK-02)."""
    sc = np.asarray(scores, dtype=np.float64)
    n = len(sc)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(n), -sc))


def ndcg_at_k(scores: np.ndarray, gains: np.ndarray, k: int = 20, *, seed: int = 0) -> float:
    if gains.sum() <= 0:
        return float("nan")
    order = _rank_desc_tiebreak(scores, seed=seed)[:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (gains[order] * disc[: len(order)]).sum()
    ideal = np.sort(gains)[::-1][:k]
    return float(dcg / (ideal * disc[: len(ideal)]).sum())


def recall_at_k(scores: np.ndarray, rel: np.ndarray, k: int = 50, *, seed: int = 0) -> float:
    if rel.sum() == 0:
        return float("nan")
    top = _rank_desc_tiebreak(scores, seed=seed)[:k]
    return float(rel[top].sum() / rel.sum())


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.empty(len(scores))
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def bootstrap_ci(fn, scores, target, n=300, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(scores), len(scores))
        v = fn(scores[idx], target[idx])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def metrics(scores: np.ndarray, gains: np.ndarray) -> dict:
    rel = gains > 0
    return {"ndcg@20": ndcg_at_k(scores, gains, 20), "recall@50": recall_at_k(scores, rel, 50),
            "auc": roc_auc(scores, rel), "auc_ci": bootstrap_ci(roc_auc, scores, rel),
            "ndcg_ci": bootstrap_ci(lambda s, g: ndcg_at_k(s, g, 20), scores, gains),
            "n": int(len(scores)), "n_pos": int(rel.sum())}


# ---------------------------------------------------------------- baselines


def frozen_vectors(store, keys, ref_keys=None) -> np.ndarray:
    rows = store.rows(keys)
    om = store.omar[rows].astype(np.float32).mean(axis=(1, 2))       # mean over sections + depth groups
    mu = store.mulan[rows].astype(np.float32).mean(axis=1)
    if ref_keys is not None:
        r_om = store.omar[store.rows(ref_keys)].astype(np.float32).mean(axis=(1, 2))
        om_mean, om_std = r_om.mean(0), r_om.std(0) + 1e-6
    else:
        om_mean, om_std = om.mean(0), om.std(0) + 1e-6
    om = (om - om_mean) / om_std
    v = np.concatenate([om / (np.linalg.norm(om, axis=1, keepdims=True) + 1e-8),
                        mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8)], axis=1)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


def mean_cosine_scores(store, lab, pool_keys) -> np.ndarray:
    played = np.isfinite(lab.actr)
    keys = [k for k, p in zip(lab.train_keys, played) if p]
    w = np.exp(lab.actr[played])  # = sum_k (t - t_k)^-d, the ACT-R strength
    allk = keys + list(pool_keys)
    V = frozen_vectors(store, allk, ref_keys=lab.train_keys)  # fit standardisation strictly on train set
    c = (V[: len(keys)] * (w / w.sum())[:, None]).sum(0)
    c /= (np.linalg.norm(c) + 1e-8)
    return V[len(keys):] @ c


# ---------------------------------------------------------------- protocol


def _hash_holdout(artist: str, mod: int = 5) -> bool:
    return int(hashlib.md5(artist.encode()).hexdigest(), 16) % mod == 0


def _load_optional_dora_store(cfg: Config, base_store, override: str | Path | None, default_subdir: str):
    p = Path(cfg.resolve(str(override))) if override else (cfg.path("paths.data_dir") / default_subdir)
    if p.exists() and any(p.glob("*.npz")):
        cand = load_store(p)
        if len(cand) >= len(base_store) - 5 and all(cand.has(k) for k in base_store.keys):
            log.info("loaded leak-free DoRA eval store from %s (%d items)", p, len(cand))
            return cand, str(p)
    return None, None


def pr_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-grouped Average Precision (matches sklearn.metrics.average_precision_score, RANK-02)."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    pos = int(labels.sum())
    if pos == 0 or pos == len(labels):
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s_desc = scores[order]
    y_desc = labels[order].astype(np.float64)
    distinct = np.flatnonzero(s_desc[1:] != s_desc[:-1])
    thresh_idx = np.r_[distinct, len(y_desc) - 1]
    tps = np.cumsum(y_desc)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    prec = tps / np.maximum(tps + fps, 1e-12)
    rec = tps / float(pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def veto_metrics(scores: np.ndarray, is_play: np.ndarray, k: int = 20, *, seed: int = 0) -> dict:
    """Evaluate skip-vs-play separation: higher `scores` = play, lower = skip."""
    is_play = np.asarray(is_play, dtype=bool)
    is_skip = ~is_play
    n_skip = int(is_skip.sum())
    n_play = int(is_play.sum())
    if n_skip == 0 or n_play == 0:
        return {"auc": float("nan"), "pr_auc": float("nan"), "skip_supp@20": float("nan"),
                "n": int(len(scores)), "n_play": n_play, "n_skip": n_skip}
    top_k = _rank_desc_tiebreak(scores, seed=seed)[: min(k, len(scores))]
    skips_in_top = int(is_skip[top_k].sum())
    supp = 1.0 - (skips_in_top / max(1, min(k, n_skip)))
    return {
        "auc": roc_auc(scores, is_play),
        "auc_ci": bootstrap_ci(roc_auc, scores, is_play),
        "pr_auc": pr_auc(-scores, is_skip),  # PR-AUC for detecting real skips
        "skip_supp@20": float(supp),
        "n": int(len(scores)),
        "n_play": n_play,
        "n_skip": n_skip,
    }


def _ft_variant(
    store,
    keys: list[str],
    variant,
    cf_map: dict[str, np.ndarray] | None = None,
    acarec_map: dict[str, tuple[np.ndarray, bool]] | None = None,
) -> tuple[Feats, dict]:
    use_temp = bool(variant.use_temporal and store.has_v2)
    use_stems = bool(variant.use_stems and store.has_v2)
    cf_t = None
    if variant.use_cf_projector and cf_map is not None:
        cf_t = torch.from_numpy(np.stack([cf_map[k] for k in keys]).astype(np.float32))
    ac_t = None
    acm_t = None
    if variant.use_acarec and acarec_map is not None and keys:
        dim = int(next(iter(acarec_map.values()))[0].shape[0])
        ac_arr = np.zeros((len(keys), dim), dtype=np.float32)
        acm_arr = np.zeros(len(keys), dtype=bool)
        for i, k in enumerate(keys):
            v = acarec_map.get(k)
            if v is not None:
                ac_arr[i] = v[0]
                acm_arr[i] = bool(v[1])
        ac_t = torch.from_numpy(ac_arr)
        acm_t = torch.from_numpy(acm_arr)
    f = Feats(
        store, keys, use_temporal=use_temp, use_stems=use_stems,
        cf_emb=cf_t, artist_cf_emb=ac_t, artist_cf_mask=acm_t,
    )
    kw = {
        "omar_stems": f.omar_stems,
        "stem_active": f.stem_active,
        "dynamics": f.dynamics,
        "cf_emb": f.cf_emb,
        "artist_cf_emb": f.artist_cf_emb,
        "artist_cf_mask": f.artist_cf_mask,
    }
    return f, kw


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-6) if len(x) > 1 else x


def _sticky_score_from_out(out: dict[str, np.ndarray], variant) -> np.ndarray:
    if variant.use_ple_heads and "h_sticky" in out and len(out["h_sticky"]) == len(out["mean"]):
        return 0.25 * _zscore(out["h_sticky"]) + 0.75 * _zscore(out["mean"])
    return out["mean"]


def _veto_score_from_out(out: dict[str, np.ndarray], variant) -> np.ndarray:
    if variant.use_ple_heads and "h_surv" in out and len(out["h_surv"]) == len(out["mean"]):
        return 0.35 * _zscore(out["h_surv"]) + 0.65 * _zscore(out["mean"])
    return out["mean"]


def cf_proj_cosine_scores(
    cf_map: dict[str, np.ndarray],
    lab,
    pool_keys: list[str],
    *,
    store=None,
    dual_weight: float = 0.0,
) -> np.ndarray:
    """Zero-head cosine in pure audio+stem CF-projected space (or dual-space [frozen, cf] when dual_weight > 0)."""
    played_mask = np.isfinite(lab.actr) & np.array([k in cf_map for k in lab.train_keys], dtype=bool)
    keys = [k for k, m in zip(lab.train_keys, played_mask) if m]
    if not keys or not pool_keys:
        return np.zeros(len(pool_keys), dtype=np.float32)
    w = np.exp(lab.actr[played_mask])
    V_tr = np.stack([cf_map[k] for k in keys]).astype(np.float32)
    V_tr /= (np.linalg.norm(V_tr, axis=1, keepdims=True) + 1e-8)
    V_p = np.stack([cf_map[k] for k in pool_keys]).astype(np.float32)
    V_p /= (np.linalg.norm(V_p, axis=1, keepdims=True) + 1e-8)
    if store is not None and dual_weight > 0.0:
        allk = keys + list(pool_keys)
        F_all = frozen_vectors(store, allk, ref_keys=lab.train_keys)
        F_tr, F_p = F_all[: len(keys)], F_all[len(keys):]
        V_tr = np.concatenate([F_tr, dual_weight * V_tr], axis=1)
        V_tr /= (np.linalg.norm(V_tr, axis=1, keepdims=True) + 1e-8)
        V_p = np.concatenate([F_p, dual_weight * V_p], axis=1)
        V_p /= (np.linalg.norm(V_p, axis=1, keepdims=True) + 1e-8)
    c = (V_tr * (w / (w.sum() + 1e-12))[:, None]).sum(0)
    c /= (np.linalg.norm(c) + 1e-8)
    return V_p @ c


def run_eval(cfg: Config, out: str = "docs/EVAL.md", variants: list[str] | None = None,
             epochs: int | None = None, dora_emb_dir: str | Path | None = None,
             dora_chrono_dir: str | Path | None = None,
             dora_artist_dir: str | Path | None = None,
             eval_session: bool = True) -> dict:
    t0 = time.time()
    from eigenrhythm.device import device_info, resolve_device
    dev = resolve_device(cfg.get("model.device", "auto"))
    log.info("eval compute device: %s", device_info(cfg.get("model.device", "auto")))
    torch.set_num_threads(max(1, torch.get_num_threads()))
    variants = variants or cfg.get("eval.variants", ["mil", "p1-full", "p2-clean", "p2-graded",
                                                     "p2-residual", "p2", "p3-preview-aug", "p3"])
    epochs = epochs or cfg.get("eval.epochs")
    store = load_store(cfg.path("paths.embeddings_dir"))
    dora_chrono_store, dora_chrono_p = _load_optional_dora_store(
        cfg, store, dora_chrono_dir or dora_emb_dir, "embeddings_dora_chrono"
    )
    dora_artist_store, dora_artist_p = _load_optional_dora_store(
        cfg, store, dora_artist_dir or dora_emb_dir, "embeddings_dora_artist"
    )
    if dora_chrono_store is None and dora_artist_store is None and dora_emb_dir is None:
        fallback_store, fallback_p = _load_optional_dora_store(cfg, store, None, "embeddings_dora_eval")
        dora_chrono_store, dora_chrono_p = fallback_store, fallback_p
        dora_artist_store, dora_artist_p = fallback_store, fallback_p
    uni = build_universe(cfg, store)
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0]
    prev = [k for k, s in zip(uni.keys, uni.source) if s == 1]
    art_of = dict(zip(uni.keys, uni.artist))
    local_ts = sorted(t for k in local for t in uni.plays.get(k, []))
    frac = float(cfg.get("eval.test_fraction", 0.3))
    cutoff = int(local_ts[int(len(local_ts) * (1 - frac))])
    end = max(t for t, _ in uni.all_plays) + 1
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).date().isoformat()  # noqa: E731
    report: dict = {"cutoff": iso(cutoff), "end": iso(end), "store_items": len(store), "local_items": len(local),
                    "preview_items": len(prev), "has_v2": bool(store.has_v2), "protocols": {}}

    def counts(k, lo, hi):
        return sum(1 for t in uni.plays.get(k, []) if lo <= t < hi)

    need_cf = any((VARIANTS[v].use_cf_projector or VARIANTS[v].use_acarec) for v in variants if v in VARIANTS)

    # ------------------------------------------------ chronological
    lab = make_labels(cfg, uni, cutoff, include_feedback=False)
    tr_counts = {k: counts(k, 0, cutoff) for k in local}
    te_counts = {k: counts(k, cutoff, end) for k in uni.keys}
    ql_plays_map = dict(zip(lab.train_keys, lab.ql_plays.tolist()))
    ql_skips_map = dict(zip(lab.train_keys, lab.ql_skips.tolist()))
    pools = {
        "chrono/all": (local, np.array([np.log2(1 + te_counts[k]) for k in local])),
        # PERS-01: exclude any track with pre-cutoff YTM/Last.fm OR Quod Libet plays/skips!
        "chrono/new": (
            [k for k in local if tr_counts[k] == 0 and ql_plays_map.get(k, 0) == 0 and ql_skips_map.get(k, 0) == 0],
            None,
        ),
    }
    pools["chrono/new"] = (pools["chrono/new"][0], np.array([np.log2(1 + te_counts[k]) for k in pools["chrono/new"][0]]))
    sticky = [k for k in prev if uni.plays.get(k) and uni.plays[k][0] >= cutoff]
    sticky_lab = np.array([te_counts[k] >= 2 for k in sticky])

    # Dedicated leak-free veto/skip-vs-play benchmark (tracks with post-cutoff Quod Libet skips vs plays!)
    veto_keys: list[str] = []
    veto_is_play: list[bool] = []
    liked_artists_with_skips: set[str] = set()
    art_has_play: set[str] = set()
    art_has_skip: set[str] = set()
    for k in local:
        # PERS-01: strictly exclude any track that already appeared in pre-cutoff training plays or QL stats!
        if tr_counts.get(k, 0) > 0 or ql_plays_map.get(k, 0) > 0 or ql_skips_map.get(k, 0) > 0:
            continue
        q = uni.quodlibet.get(k)
        if not q:
            continue
        last_ev = max(q["last_played"], q["last_started"])
        # Strictly exclude any QL row that entered pre-cutoff training
        if 0 < last_ev < cutoff:
            continue
        p_cnt = int(q["play_count"]) + int(te_counts.get(k, 0))
        s_cnt = int(q["skip_count"])
        tot = p_cnt + s_cnt
        if s_cnt >= 1 and ((p_cnt == 0) or (s_cnt >= 2 and s_cnt / max(tot, 1) > 0.55)):
            veto_keys.append(k)
            veto_is_play.append(False)
            art_has_skip.add(art_of[k])
        elif p_cnt >= 2 and s_cnt == 0:
            veto_keys.append(k)
            veto_is_play.append(True)
            art_has_play.add(art_of[k])
    liked_artists_with_skips = art_has_play & art_has_skip
    veto_in_art_idx = [i for i, k in enumerate(veto_keys) if art_of[k] in liked_artists_with_skips]
    veto_is_play_arr = np.array(veto_is_play, dtype=bool)

    report["chrono_train"] = {"train_items": len(lab.train_keys), "played": int(np.isfinite(lab.actr).sum()),
                              "ql_played_before_cutoff": int((lab.ql_plays > 0).sum()),
                              "ql_skip_neg_before_cutoff": int((lab.skip_penalty > 0).sum()),
                              "hard_negatives": int(lab.hard_neg.sum()), "hn_pairs": len(lab.hn_pairs),
                              "session_pairs": len(lab.session_pairs)}
    act_map = dict(zip(lab.train_keys, lab.actr))
    res = {p: {} for p in list(pools) + ["chrono/sticky", "veto/skip-vs-play", "veto/within-liked-artists"]}
    # actr recency
    s = np.array([act_map.get(k, -np.inf) for k in local])
    s = np.where(np.isfinite(s), s, -1e9) + 1e-9 * np.random.default_rng(0).standard_normal(len(s))
    res["chrono/all"]["actr-recency"] = metrics(s, pools["chrono/all"][1])
    # mean cosine
    for p, (keys, gains) in pools.items():
        res[p]["mean-cosine"] = metrics(mean_cosine_scores(store, lab, keys), gains)
    res["chrono/sticky"]["mean-cosine"] = _sticky(mean_cosine_scores(store, lab, sticky), sticky_lab)
    if veto_keys:
        mc_v = mean_cosine_scores(store, lab, veto_keys)
        res["veto/skip-vs-play"]["mean-cosine"] = veto_metrics(mc_v, veto_is_play_arr)
        if veto_in_art_idx:
            res["veto/within-liked-artists"]["mean-cosine"] = veto_metrics(
                mc_v[veto_in_art_idx], veto_is_play_arr[veto_in_art_idx]
            )

    # Optional leak-free Global CF-to-Audio+Stem Taste Projector + ACARec for chrono split
    cf_chrono_map: dict[str, np.ndarray] | None = None
    ac_chrono_map: dict[str, tuple[np.ndarray, bool]] | None = None
    proj_c = None
    if need_cf:
        from eigenrhythm.model.taste_projector import (
            build_acarec_artist_embeddings,
            project_store,
            train_taste_projector,
        )
        # Strictly exclude ONLY post-cutoff personal history previews (zero future leakage);
        # all public catalog candidates (deep_cut/outside) + local tracks participate in global CF graph.
        post_cutoff_hist = {k for k in prev if k not in set(lab.train_keys)}
        allowed_c = {k for k in store.keys if k not in post_cutoff_hist}
        proj_c, proj_c_info = train_taste_projector(
            cfg.path("paths.db"), store, allowed_keys=allowed_c, device=dev, use_stems=store.has_v2
        )
        report["cf_projector_chrono"] = proj_c_info
        if proj_c is not None:
            all_eval_k = sorted(set(lab.train_keys) | set(local) | set(sticky) | set(veto_keys))
            proj_vecs = project_store(proj_c, store, all_eval_k, device=dev)
            cf_chrono_map = {k: proj_vecs[i] for i, k in enumerate(all_eval_k)}
            ac_arr, ac_msk = build_acarec_artist_embeddings(
                cfg.path("paths.db"), all_eval_k, cf_chrono_map, allowed_catalog_keys=allowed_c
            )
            ac_chrono_map = {k: (ac_arr[i], bool(ac_msk[i])) for i, k in enumerate(all_eval_k)}
            for p, (keys, gains) in pools.items():
                res[p]["cf-proj-cosine"] = metrics(
                    cf_proj_cosine_scores(cf_chrono_map, lab, keys, store=store, dual_weight=0.55), gains
                )
            res["chrono/sticky"]["cf-proj-cosine"] = _sticky(
                cf_proj_cosine_scores(cf_chrono_map, lab, sticky, store=store, dual_weight=0.55), sticky_lab
            )
            if veto_keys:
                cf_v = cf_proj_cosine_scores(cf_chrono_map, lab, veto_keys, store=store, dual_weight=0.55)
                res["veto/skip-vs-play"]["cf-proj-cosine"] = veto_metrics(cf_v, veto_is_play_arr)
                if veto_in_art_idx:
                    res["veto/within-liked-artists"]["cf-proj-cosine"] = veto_metrics(
                        cf_v[veto_in_art_idx], veto_is_play_arr[veto_in_art_idx]
                    )
            log.info("chrono cf-proj-cosine: all ndcg %.3f auc %.3f | new ndcg %.3f auc %.3f | sticky auc %.3f",
                     res["chrono/all"]["cf-proj-cosine"]["ndcg@20"], res["chrono/all"]["cf-proj-cosine"]["auc"],
                     res["chrono/new"]["cf-proj-cosine"]["ndcg@20"], res["chrono/new"]["cf-proj-cosine"]["auc"],
                     res["chrono/sticky"]["cf-proj-cosine"]["auc"])

    # Homogeneous PU-safe filtering runs inside train_member (no cross-codec outside injection into local FLACs!)
    lab_pu = lab
    if cf_chrono_map is not None and proj_c is not None:
        miss_pu = [k for k in lab_pu.train_keys if k not in cf_chrono_map]
        if miss_pu:
            mv = project_store(proj_c, store, miss_pu, device=dev)
            for ii, mk in enumerate(miss_pu):
                cf_chrono_map[mk] = mv[ii]
            ac_m_arr, ac_m_msk = build_acarec_artist_embeddings(
                cfg.path("paths.db"), miss_pu, cf_chrono_map, allowed_catalog_keys=allowed_c
            )
            for ii, mk in enumerate(miss_pu):
                ac_chrono_map[mk] = (ac_m_arr[ii], bool(ac_m_msk[ii]))

    best_chrono_ens = None
    best_chrono_var = None
    best_chrono_ndcg = -1.0
    for v in variants:
        var = VARIANTS[v]
        if (var.use_cf_projector or var.use_acarec) and cf_chrono_map is None:
            continue
        cur_lab = lab_pu if var.pu_debias else lab
        feats_v, _ = _ft_variant(store, cur_lab.train_keys, var, cf_chrono_map, ac_chrono_map)
        ens = train_ensemble(cfg, feats_v, cur_lab, var, epochs=epochs)
        for p, (keys, gains) in pools.items():
            fp, pkw = _ft_variant(store, keys, var, cf_chrono_map, ac_chrono_map)
            sc = ensemble_scores(ens, fp.omar, fp.mulan, device=dev, **pkw)["mean"]
            res[p][v] = metrics(sc, gains)
        fst, skw = _ft_variant(store, sticky, var, cf_chrono_map, ac_chrono_map)
        st_out = ensemble_scores(ens, fst.omar, fst.mulan, device=dev, **skw)
        res["chrono/sticky"][v] = _sticky(_sticky_score_from_out(st_out, var), sticky_lab)
        if veto_keys:
            fv, vkw = _ft_variant(store, veto_keys, var, cf_chrono_map, ac_chrono_map)
            v_out = ensemble_scores(ens, fv.omar, fv.mulan, device=dev, **vkw)
            v_sc = _veto_score_from_out(v_out, var)
            res["veto/skip-vs-play"][v] = veto_metrics(v_sc, veto_is_play_arr)
            if veto_in_art_idx:
                res["veto/within-liked-artists"][v] = veto_metrics(
                    v_sc[veto_in_art_idx], veto_is_play_arr[veto_in_art_idx]
                )
        log.info("chrono %s: all ndcg %.3f auc %.3f | new ndcg %.3f auc %.3f | sticky auc %.3f", v,
                 res["chrono/all"][v]["ndcg@20"], res["chrono/all"][v]["auc"], res["chrono/new"][v]["ndcg@20"],
                 res["chrono/new"][v]["auc"], res["chrono/sticky"][v]["auc"])
        comb_sel = res["chrono/new"][v]["ndcg@20"] + 0.5 * res["chrono/all"][v]["ndcg@20"]
        if comb_sel > best_chrono_ndcg:
            best_chrono_ndcg = comb_sel
            best_chrono_ens = ens
            best_chrono_var = var
        del feats_v, fp, fst
        if veto_keys:
            del fv
        gc.collect()

    # Chronological next-session / cross-artist session eval (Tier A: Tiny HSTU vs zero-param exp_centroid)
    if eval_session and best_chrono_ens is not None and best_chrono_var is not None:
        from eigenrhythm.model.session import (
            build_chronological_sequences,
            eval_next_session,
            train_session_encoder,
        )
        all_uni_k = list(uni.keys)
        k2i = {k: i for i, k in enumerate(all_uni_k)}
        cf_map_sess = None
        ac_map_sess = None
        if (best_chrono_var.use_cf_projector or best_chrono_var.use_acarec) and cf_chrono_map is not None:
            miss_k = [k for k in all_uni_k if k not in cf_chrono_map]
            if miss_k and proj_c is not None:
                mv = project_store(proj_c, store, miss_k, device=dev)
                for ii, mk in enumerate(miss_k):
                    cf_chrono_map[mk] = mv[ii]
            cf_map_sess = cf_chrono_map
            ac_map_sess = ac_chrono_map
        fu, ukw = _ft_variant(store, all_uni_k, best_chrono_var, cf_map_sess, ac_map_sess)
        sc_u = ensemble_scores(best_chrono_ens, fu.omar, fu.mulan, device=dev, **ukw)
        del fu, ukw
        gc.collect()
        froz_u = frozen_vectors(store, all_uni_k, ref_keys=lab.train_keys)
        # RANK-02: project full [omar, mulan] frozen vectors via PCA instead of slicing raw [:256]
        if len(froz_u) >= 8 and froz_u.shape[1] > 256:
            from eigenrhythm.model.whitening import PCAWhitener
            k_proj = min(256, len(froz_u) - 1, froz_u.shape[1])
            froz_proj = PCAWhitener.fit(froz_u, k=k_proj, lam=1e-3, seed=7).transform(froz_u, l2_norm=True)
        else:
            froz_proj = froz_u
        item_vecs = np.concatenate([sc_u["emb"], 0.5 * froz_proj], axis=1).astype(np.float32)
        gap_s = int(cfg.get("listening.session_gap_minutes", 30)) * 60
        tr_seq, te_seq = build_chronological_sequences(uni, k2i, cutoff=cutoff, session_gap_s=gap_s)
        sess_m, sess_train_info = train_session_encoder(item_vecs, tr_seq, device=dev)
        if sess_m is not None and te_seq:
            local_mask = np.array([k.startswith("track:") for k in all_uni_k], dtype=bool)
            sess_cross = eval_next_session(
                sess_m, item_vecs, sc_u["mean"], te_seq,
                pool_mask=local_mask, artist_of_idx=list(uni.artist),
                cross_artist_only=True, blend_alpha=0.50, in_session_only=True,
                exclude_self_repeat=True, k=20, device=dev,
            )
            sess_in = eval_next_session(
                sess_m, item_vecs, sc_u["mean"], te_seq,
                pool_mask=local_mask, artist_of_idx=list(uni.artist),
                cross_artist_only=False, blend_alpha=0.50, in_session_only=True,
                exclude_self_repeat=True, k=20, device=dev,
            )
            report["next_session"] = {
                "base_variant": best_chrono_var.name,
                "train": sess_train_info,
                "cross_artist": sess_cross,
                "in_session": sess_in,
            }
            log.info("session/next-cross-artist (%s): %s", best_chrono_var.name, json.dumps(sess_cross))

    dora_variants: list[str] = []
    if dora_chrono_store is not None:
        for p, (keys, gains) in pools.items():
            res[p]["dora-mean-cosine"] = metrics(mean_cosine_scores(dora_chrono_store, lab, keys), gains)
        res["chrono/sticky"]["dora-mean-cosine"] = _sticky(mean_cosine_scores(dora_chrono_store, lab, sticky), sticky_lab)
        dora_feats = Feats(dora_chrono_store, lab.train_keys)
        for base_v, label_v in (("p2", "dora-p2"), ("p3", "dora-p3")):
            if base_v in VARIANTS:
                ens_d = train_ensemble(cfg, dora_feats, lab, VARIANTS[base_v], epochs=epochs)
                for p, (keys, gains) in pools.items():
                    sc = ensemble_scores(ens_d, *_ft(dora_chrono_store, keys))["mean"]
                    res[p][label_v] = metrics(sc, gains)
                res["chrono/sticky"][label_v] = _sticky(ensemble_scores(ens_d, *_ft(dora_chrono_store, sticky))["mean"], sticky_lab)
                dora_variants.append(label_v)
    report["protocols"].update(res)

    # ------------------------------------------------ unseen artists
    played_artists = sorted({art_of[k] for k in local})
    held = {a for a in played_artists if _hash_holdout(a)}
    lab_a = make_labels(cfg, uni, end, exclude_artists=held, include_feedback=False)
    pool = [k for k in local if art_of[k] in held]
    gains = np.array([np.log2(1 + len(uni.plays.get(k, []))) for k in pool])
    st = [k for k in prev if art_of[k] in held and uni.plays.get(k)]
    st_lab = np.array([len(uni.plays[k]) >= 2 for k in st])
    ra = {"artist/local": {}, "artist/sticky": {}}
    ra["artist/local"]["mean-cosine"] = metrics(mean_cosine_scores(store, lab_a, pool), gains)
    ra["artist/sticky"]["mean-cosine"] = _sticky(mean_cosine_scores(store, lab_a, st), st_lab)

    # CRITICAL LEAK-FREE ISOLATION: exclude ALL held-out artists from CF projector AND mask ACARec to 0!
    cf_artist_map: dict[str, np.ndarray] | None = None
    ac_artist_map: dict[str, tuple[np.ndarray, bool]] | None = None
    if need_cf:
        from eigenrhythm.model.taste_projector import (
            build_acarec_artist_embeddings,
            project_store,
            train_taste_projector,
        )
        proj_a, proj_a_info = train_taste_projector(
            cfg.path("paths.db"), store, exclude_artists=held, device=dev, use_stems=store.has_v2
        )
        report["cf_projector_artist"] = {**proj_a_info, "n_held_artists_excluded": len(held)}
        if proj_a is not None:
            all_a_k = sorted(set(lab_a.train_keys) | set(pool) | set(st))
            # Held-out artists are scored PURELY from audio + stems (zero CF edges, ACARec masked to 0!)
            proj_vecs_a = project_store(proj_a, store, all_a_k, device=dev)
            cf_artist_map = {k: proj_vecs_a[i] for i, k in enumerate(all_a_k)}
            ac_a_arr, ac_a_msk = build_acarec_artist_embeddings(
                cfg.path("paths.db"), all_a_k, cf_artist_map, exclude_artists=held
            )
            ac_artist_map = {k: (ac_a_arr[i], bool(ac_a_msk[i])) for i, k in enumerate(all_a_k)}
            ra["artist/local"]["cf-proj-cosine"] = metrics(
                cf_proj_cosine_scores(cf_artist_map, lab_a, pool, store=store, dual_weight=0.55), gains
            )
            ra["artist/sticky"]["cf-proj-cosine"] = _sticky(
                cf_proj_cosine_scores(cf_artist_map, lab_a, st, store=store, dual_weight=0.55), st_lab
            )
            log.info("artist cf-proj-cosine (audio-only cold-start): ndcg %.3f auc %.3f sticky %.3f",
                     ra["artist/local"]["cf-proj-cosine"]["ndcg@20"], ra["artist/local"]["cf-proj-cosine"]["auc"],
                     ra["artist/sticky"]["cf-proj-cosine"]["auc"])

    lab_a_pu = lab_a
    if cf_artist_map is not None and proj_a is not None:
        miss_a = [k for k in lab_a_pu.train_keys if k not in cf_artist_map]
        if miss_a:
            mv = project_store(proj_a, store, miss_a, device=dev)
            for ii, mk in enumerate(miss_a):
                cf_artist_map[mk] = mv[ii]
            ac_m_arr, ac_m_msk = build_acarec_artist_embeddings(
                cfg.path("paths.db"), miss_a, cf_artist_map, exclude_artists=held
            )
            for ii, mk in enumerate(miss_a):
                ac_artist_map[mk] = (ac_m_arr[ii], bool(ac_m_msk[ii]))

    for v in variants:
        var = VARIANTS[v]
        if (var.use_cf_projector or var.use_acarec) and cf_artist_map is None:
            continue
        cur_lab_a = lab_a_pu if var.pu_debias else lab_a
        feats_a, _ = _ft_variant(store, cur_lab_a.train_keys, var, cf_artist_map, ac_artist_map)
        ens = train_ensemble(cfg, feats_a, cur_lab_a, var, epochs=epochs)
        fp, pkw = _ft_variant(store, pool, var, cf_artist_map, ac_artist_map)
        fst, skw = _ft_variant(store, st, var, cf_artist_map, ac_artist_map)
        ra["artist/local"][v] = metrics(ensemble_scores(ens, fp.omar, fp.mulan, device=dev, **pkw)["mean"], gains)
        st_out_a = ensemble_scores(ens, fst.omar, fst.mulan, device=dev, **skw)
        ra["artist/sticky"][v] = _sticky(_sticky_score_from_out(st_out_a, var), st_lab)
        log.info("artist %s: ndcg %.3f auc %.3f sticky %.3f", v, ra["artist/local"][v]["ndcg@20"],
                 ra["artist/local"][v]["auc"], ra["artist/sticky"][v]["auc"])
        del feats_a, fp, fst
        gc.collect()
    if dora_artist_store is not None:
        ra["artist/local"]["dora-mean-cosine"] = metrics(mean_cosine_scores(dora_artist_store, lab_a, pool), gains)
        ra["artist/sticky"]["dora-mean-cosine"] = _sticky(mean_cosine_scores(dora_artist_store, lab_a, st), st_lab)
        dora_feats_a = Feats(dora_artist_store, lab_a.train_keys)
        for base_v, label_v in (("p2", "dora-p2"), ("p3", "dora-p3")):
            if base_v in VARIANTS:
                ens_d = train_ensemble(cfg, dora_feats_a, lab_a, VARIANTS[base_v], epochs=epochs)
                ra["artist/local"][label_v] = metrics(ensemble_scores(ens_d, *_ft(dora_artist_store, pool))["mean"], gains)
                ra["artist/sticky"][label_v] = _sticky(ensemble_scores(ens_d, *_ft(dora_artist_store, st))["mean"], st_lab)
                if label_v not in dora_variants:
                    dora_variants.append(label_v)
    report["protocols"].update(ra)
    report["artist_holdout"] = {"held_artists": len(held), "artists_total": len(played_artists),
                                "held_local_tracks": len(pool), "held_previews": len(st),
                                "train_items": len(lab_a.train_keys),
                                "ql_played_train": int((lab_a.ql_plays > 0).sum()),
                                "ql_skip_neg_train": int((lab_a.skip_penalty > 0).sum())}
    report["seconds"] = round(time.time() - t0)
    has_dora = (dora_chrono_store is not None) or (dora_artist_store is not None)
    cf_prefix = ["cf-proj-cosine"] if (cf_chrono_map is not None or cf_artist_map is not None) else []
    report["variants"] = cf_prefix + list(variants) + (["dora-mean-cosine"] + dora_variants if has_dora else [])
    report["dora_chrono_dir"] = dora_chrono_p
    report["dora_artist_dir"] = dora_artist_p
    Path(cfg.resolve("data/eval_results.json")).write_text(json.dumps(report, indent=2, default=float))
    write_markdown(cfg, report, out)
    return {"cutoff": report["cutoff"], "seconds": report["seconds"],
            "next_session": report.get("next_session"),
            "summary": {p: {m: {k: round(v[k], 4) for k in ("ndcg@20", "recall@50", "auc") if k in v and v[k] is not None}
                            for m, v in r.items()} for p, r in report["protocols"].items()}}


def _ft(store, keys):
    f = Feats(store, keys)
    return f.omar, f.mulan


def _sticky(scores, labels) -> dict:
    return {"auc": roc_auc(scores, labels), "auc_ci": bootstrap_ci(roc_auc, scores, labels),
            "n": int(len(scores)), "n_pos": int(labels.sum())}


def _fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_markdown(cfg: Config, rep: dict, out: str) -> None:
    P = rep["protocols"]
    methods = ["actr-recency", "mean-cosine"] + rep["variants"]
    names = {"actr-recency": "ACT-R recency only (no audio)",
             "mean-cosine": "(1) frozen mean-cosine baseline",
             "mil": "(2) phase 1 perceiver MIL (plain BT)",
             "p1-full": "(3) phase 1 baseline (d9b5489: hardneg + InfoNCE + GRL)",
             "p2-clean": "(4) phase 2 step A: drop hardneg + InfoNCE + GRL",
             "p2-graded": "(5) phase 2 step B: + graded repeat-intensity & skip-ratio",
             "p2-residual": "(6) phase 2 step C: + residual frozen-proto anchor & reg",
             "p2": "(7) phase 2 full: + multi-aspect section floor pooling",
             "p3-preview-aug": "(8) phase 3 step A: frozen + 30s-preview domain-gap aug",
             "p3": "(9) phase 3 full (frozen): + preview aug + gated residual anchor",
             "cf-proj-cosine": "(P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only)",
             "p5-pu-ple": "(P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads",
             "p5-cf-acarec": "(P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop)",
             "p5-stem-temporal": "(P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF)",
             "p5-maxsim-cf": "(P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF",
             "p5-perceiver-v2": "(P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec",
             "p5-maxsim-v2": "(P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec",
             "dora-mean-cosine": "(10) DoRA OMAR-RQ mean-cosine (leak-free zero-head)",
             "dora-p2": "(11) DoRA OMAR-RQ + phase 2 head",
             "dora-p3": "(12) DoRA OMAR-RQ + phase 3 head (preview aug + gated anchor)",
             "full": "phase 5 production winner (Signed MaxSim + 4-stem + K=6 temporal)",
             "full-no-hardneg": "full minus in-album hard negatives",
             "full-no-infonce": "full minus session InfoNCE",
             "full-no-grl": "full minus artist GRL",
             "full-no-actr": "full minus ACT-R (weights + head)"}
    L = ["# evaluation", "", f"generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by `mdisc eval` "
         f"({rep['seconds']} s on cpu). raw numbers: `data/eval_results.json`.", "",
         "## data", "",
         f"- embedded items: {rep['store_items']} ({rep['local_items']} local tracks, "
         f"{rep['preview_items']} previews of songs played on youtube music but not on disk)",
         f"- chronological cutoff: **{rep['cutoff']}** (train on everything before, test on {rep['cutoff']} .. "
         f"{rep['end']})",
         f"- chrono training set: {rep['chrono_train']['train_items']} items, {rep['chrono_train']['played']} with YTM plays, "
         f"{rep['chrono_train'].get('ql_played_before_cutoff', 0)} Quod Libet pre-cutoff played, "
         f"{rep['chrono_train'].get('ql_skip_neg_before_cutoff', 0)} Quod Libet pre-cutoff skip negatives, "
         f"{rep['chrono_train']['hard_negatives']} in-album hard negatives ({rep['chrono_train']['hn_pairs']} pairs), "
         f"{rep['chrono_train']['session_pairs']} session co-listen pairs",
         f"- unseen-artist holdout: {rep['artist_holdout']['held_artists']} of {rep['artist_holdout']['artists_total']} "
         f"library artists removed from training entirely ({rep['artist_holdout']['held_local_tracks']} local tracks, "
         f"{rep['artist_holdout']['held_previews']} previews; train set has "
         f"{rep['artist_holdout'].get('ql_played_train', 0)} Quod Libet played and "
         f"{rep['artist_holdout'].get('ql_skip_neg_train', 0)} Quod Libet skip negatives)", "",
         "every model row is a 5-member deep ensemble (mean of member z-scores). 95% bootstrap intervals in brackets.",
         ""]
    for p, title in [("chrono/all", "chronological, all local tracks (re-listening + discovery)"),
                     ("chrono/new", "chronological, never-played-before local tracks (pure discovery)"),
                     ("artist/local", "unseen artists, local tracks (cross-artist generalisation)")]:
        r = P[p]
        any_ = next(iter(r.values()))
        L += [f"## {title}", "", f"pool {any_['n']} tracks, {any_['n_pos']} relevant.", "",
              "| method | NDCG@20 | Recall@50 | ROC-AUC |", "|---|---|---|---|"]
        for m in methods:
            if m in r:
                v = r[m]
                L.append(f"| {names.get(m, m)} | {_fmt(v['ndcg@20'])} [{_fmt(v['ndcg_ci'][0], 2)}, {_fmt(v['ndcg_ci'][1], 2)}] "
                         f"| {_fmt(v['recall@50'])} | {_fmt(v['auc'])} [{_fmt(v['auc_ci'][0], 2)}, {_fmt(v['auc_ci'][1], 2)}] |")
        L.append("")
    for p, title in [("chrono/sticky", "chronological stickiness: which newly heard songs became repeats"),
                     ("artist/sticky", "unseen-artist stickiness")]:
        r = P[p]
        any_ = next(iter(r.values()))
        L += [f"## {title}", "", f"{any_['n']} previews, {any_['n_pos']} repeats (>= 2 plays).", "",
              "| method | ROC-AUC |", "|---|---|"]
        for m in methods:
            if m in r:
                v = r[m]
                L.append(f"| {names.get(m, m)} | {_fmt(v['auc'])} [{_fmt(v['auc_ci'][0], 2)}, {_fmt(v['auc_ci'][1], 2)}] |")
        L.append("")
    for vp, vtitle in [("veto/skip-vs-play", "explicit skip veto: real skips vs completed plays (all artists)"),
                       ("veto/within-liked-artists", "explicit skip veto: real skips vs completed plays (within liked artists)")]:
        vr = P.get(vp)
        if vr:
            any_v = next(iter(vr.values()))
            L += [f"## {vtitle}", "",
                  f"pool {any_v['n']} tracks ({any_v['n_play']} completed plays, {any_v['n_skip']} verified skips; 100% excluded from chrono training).", "",
                  "| method | Play-vs-Skip ROC-AUC | Skip PR-AUC | Skip-Suppression@20 |", "|---|---|---|---|"]
            for m in methods:
                if m in vr:
                    v = vr[m]
                    ci = v.get("auc_ci", (float("nan"), float("nan")))
                    L.append(f"| {names.get(m, m)} | {_fmt(v['auc'])} [{_fmt(ci[0], 2)}, {_fmt(ci[1], 2)}] "
                             f"| {_fmt(v['pr_auc'])} | {_fmt(v['skip_supp@20'])} |")
            L.append("")
    ns = rep.get("next_session")
    if ns:
        for skey, stitle in (("cross_artist", "session/next-cross-artist (Tier A: tiny HSTU vs zero-param exp-decay centroid, strictly different artist)"),
                             ("in_session", "chronological in-session next-track (all non-repeat transitions)")):
            ins = ns.get(skey, {})
            if ins.get("n_eval", 0) <= 0:
                continue
            k = ins.get("k", 20)
            L += [
                f"## {stitle}",
                "",
                f"base static ranker: `{ns.get('base_variant')}`. strictly `< {rep['cutoff']}` train "
                f"({ns.get('train', {}).get('n_train', 0)} transitions), `>= {rep['cutoff']}` test "
                f"({ins['n_eval']} transitions over {ins['pool_size']} local tracks).",
                "",
                f"| method | Hit@{k} | NDCG@{k} | MRR |",
                "|---|---|---|---|",
            ]
            for key_m, label_m in (("static", "static global ranker"),
                                   ("exp_centroid", "zero-param exp-decay session centroid + skip-subtraction"),
                                   ("exp_blended", "static + exp-decay centroid blended"),
                                   ("session", "tiny HSTU causal session transformer only (d=128)"),
                                   ("blended", f"static + tiny HSTU blended (alpha={ins.get('blend_alpha', 0.50)})")):
                if key_m in ins:
                    row = ins[key_m]
                    L.append(f"| {label_m} | {_fmt(row.get(f'hit@{k}'))} | {_fmt(row.get(f'ndcg@{k}'))} | {_fmt(row.get('mrr'))} |")
            L.append("")
    L += ["## protocol notes", "",
          "- labels come only from real listening (youtube music watch history, last.fm when configured). "
          "takeout playlists are never read. owning a file is not a positive.",
          "- every pool is homogeneous in audio source (only local files, or only previews), so a model cannot "
          "score well by recognising preview audio.",
          "- preview items enter training only once played before the cutoff (their existence implies a play).",
          "- Quod Libet cumulative counts enter chronological training ONLY when `max(last_played, last_started) < cutoff` "
          "(zero post-cutoff leakage); ratings carry no timestamp and are excluded from all offline evals.",
          "- ACT-R uses an active-listening clock (gaps capped at 12 h) so export dropouts do not erase memory.",
          "- `actr-recency` is a strong non-audio reference for re-listening; audio models are what matter for "
          "`new`, `sticky` and unseen-artist rows, which is where recommendations of unheard music live.", ""]
    Path(cfg.resolve(out)).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.resolve(out)).write_text("\n".join(L))
