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


def ndcg_at_k(scores: np.ndarray, gains: np.ndarray, k: int = 20) -> float:
    if gains.sum() <= 0:
        return float("nan")
    order = np.argsort(-scores)[:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (gains[order] * disc[: len(order)]).sum()
    ideal = np.sort(gains)[::-1][:k]
    return float(dcg / (ideal * disc[: len(ideal)]).sum())


def recall_at_k(scores: np.ndarray, rel: np.ndarray, k: int = 50) -> float:
    if rel.sum() == 0:
        return float("nan")
    top = np.argsort(-scores)[:k]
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


def run_eval(cfg: Config, out: str = "docs/EVAL.md", variants: list[str] | None = None,
             epochs: int | None = None, dora_emb_dir: str | Path | None = None,
             dora_chrono_dir: str | Path | None = None,
             dora_artist_dir: str | Path | None = None) -> dict:
    t0 = time.time()
    from eigenrhythm.device import device_info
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
                    "preview_items": len(prev), "protocols": {}}

    def counts(k, lo, hi):
        return sum(1 for t in uni.plays.get(k, []) if lo <= t < hi)

    # ------------------------------------------------ chronological
    lab = make_labels(cfg, uni, cutoff, include_feedback=False)
    feats = Feats(store, lab.train_keys)
    tr_counts = {k: counts(k, 0, cutoff) for k in local}
    te_counts = {k: counts(k, cutoff, end) for k in uni.keys}
    pools = {
        "chrono/all": (local, np.array([np.log2(1 + te_counts[k]) for k in local])),
        "chrono/new": ([k for k in local if tr_counts[k] == 0], None),
    }
    pools["chrono/new"] = (pools["chrono/new"][0], np.array([np.log2(1 + te_counts[k]) for k in pools["chrono/new"][0]]))
    sticky = [k for k in prev if uni.plays.get(k) and uni.plays[k][0] >= cutoff]
    sticky_lab = np.array([te_counts[k] >= 2 for k in sticky])
    report["chrono_train"] = {"train_items": len(lab.train_keys), "played": int(np.isfinite(lab.actr).sum()),
                              "ql_played_before_cutoff": int((lab.ql_plays > 0).sum()),
                              "ql_skip_neg_before_cutoff": int((lab.skip_penalty > 0).sum()),
                              "hard_negatives": int(lab.hard_neg.sum()), "hn_pairs": len(lab.hn_pairs),
                              "session_pairs": len(lab.session_pairs)}
    act_map = dict(zip(lab.train_keys, lab.actr))
    res = {p: {} for p in list(pools) + ["chrono/sticky"]}
    # actr recency
    s = np.array([act_map.get(k, -np.inf) for k in local])
    s = np.where(np.isfinite(s), s, -1e9) + 1e-9 * np.random.default_rng(0).standard_normal(len(s))
    res["chrono/all"]["actr-recency"] = metrics(s, pools["chrono/all"][1])
    # mean cosine
    for p, (keys, gains) in pools.items():
        res[p]["mean-cosine"] = metrics(mean_cosine_scores(store, lab, keys), gains)
    res["chrono/sticky"]["mean-cosine"] = _sticky(mean_cosine_scores(store, lab, sticky), sticky_lab)
    for v in variants:
        ens = train_ensemble(cfg, feats, lab, VARIANTS[v], epochs=epochs)
        for p, (keys, gains) in pools.items():
            sc = ensemble_scores(ens, *_ft(store, keys))["mean"]
            res[p][v] = metrics(sc, gains)
        res["chrono/sticky"][v] = _sticky(ensemble_scores(ens, *_ft(store, sticky))["mean"], sticky_lab)
        log.info("chrono %s: all ndcg %.3f auc %.3f | new ndcg %.3f auc %.3f | sticky auc %.3f", v,
                 res["chrono/all"][v]["ndcg@20"], res["chrono/all"][v]["auc"], res["chrono/new"][v]["ndcg@20"],
                 res["chrono/new"][v]["auc"], res["chrono/sticky"][v]["auc"])
    dora_variants: list[str] = []
    if dora_chrono_store is not None:
        # leak-free chrono head-to-head on identical pre-cutoff split & labels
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
                log.info("chrono %s: all ndcg %.3f auc %.3f | new ndcg %.3f auc %.3f | sticky auc %.3f", label_v,
                         res["chrono/all"][label_v]["ndcg@20"], res["chrono/all"][label_v]["auc"],
                         res["chrono/new"][label_v]["ndcg@20"], res["chrono/new"][label_v]["auc"],
                         res["chrono/sticky"][label_v]["auc"])
    report["protocols"].update(res)

    # ------------------------------------------------ unseen artists
    played_artists = sorted({art_of[k] for k in local})
    held = {a for a in played_artists if _hash_holdout(a)}
    lab_a = make_labels(cfg, uni, end, exclude_artists=held, include_feedback=False)
    feats_a = Feats(store, lab_a.train_keys)
    pool = [k for k in local if art_of[k] in held]
    gains = np.array([np.log2(1 + len(uni.plays.get(k, []))) for k in pool])
    st = [k for k in prev if art_of[k] in held and uni.plays.get(k)]
    st_lab = np.array([len(uni.plays[k]) >= 2 for k in st])
    ra = {"artist/local": {}, "artist/sticky": {}}
    ra["artist/local"]["mean-cosine"] = metrics(mean_cosine_scores(store, lab_a, pool), gains)
    ra["artist/sticky"]["mean-cosine"] = _sticky(mean_cosine_scores(store, lab_a, st), st_lab)
    for v in variants:
        ens = train_ensemble(cfg, feats_a, lab_a, VARIANTS[v], epochs=epochs)
        ra["artist/local"][v] = metrics(ensemble_scores(ens, *_ft(store, pool))["mean"], gains)
        ra["artist/sticky"][v] = _sticky(ensemble_scores(ens, *_ft(store, st))["mean"], st_lab)
        log.info("artist %s: ndcg %.3f auc %.3f sticky %.3f", v, ra["artist/local"][v]["ndcg@20"],
                 ra["artist/local"][v]["auc"], ra["artist/sticky"][v]["auc"])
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
                log.info("artist %s: ndcg %.3f auc %.3f sticky %.3f", label_v, ra["artist/local"][label_v]["ndcg@20"],
                         ra["artist/local"][label_v]["auc"], ra["artist/sticky"][label_v]["auc"])
    report["protocols"].update(ra)
    report["artist_holdout"] = {"held_artists": len(held), "artists_total": len(played_artists),
                                "held_local_tracks": len(pool), "held_previews": len(st),
                                "train_items": len(lab_a.train_keys),
                                "ql_played_train": int((lab_a.ql_plays > 0).sum()),
                                "ql_skip_neg_train": int((lab_a.skip_penalty > 0).sum())}
    report["seconds"] = round(time.time() - t0)
    has_dora = (dora_chrono_store is not None) or (dora_artist_store is not None)
    report["variants"] = list(variants) + (["dora-mean-cosine"] + dora_variants if has_dora else [])
    report["dora_chrono_dir"] = dora_chrono_p
    report["dora_artist_dir"] = dora_artist_p
    Path(cfg.resolve("data/eval_results.json")).write_text(json.dumps(report, indent=2, default=float))
    write_markdown(cfg, report, out)
    return {"cutoff": report["cutoff"], "seconds": report["seconds"],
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
             "dora-mean-cosine": "(10) DoRA OMAR-RQ mean-cosine (leak-free zero-head)",
             "dora-p2": "(11) DoRA OMAR-RQ + phase 2 head",
             "dora-p3": "(12) DoRA OMAR-RQ + phase 3 head (preview aug + gated anchor)",
             "full": "phase 3 full",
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
