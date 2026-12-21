"""Fast Local Discovery Iteration Pack (~30 MB `fast_pack.npz`) & True-Discovery Metrics.

Provides sub-15-second local CPU evaluation across all 258 Phase 6 benchmark users on:
  - Regime 1: `overall_chrono` (NDCG@20, Recall@50)
  - Regime 2: `chrono_new` (NDCG@20, Recall@50)
  - Regime 3: `cold_unseen_artist` (NDCG@20, Recall@50, ROC-AUC)
  - Regime 3b (NEW): `cold_sticky_adoption` — unseen-artist held-out tracks replayed `>= 3` times
                     in ListenBrainz (NDCG@20, ROC-AUC)
  - Regime 3c (NEW): `cold_ips_debiased` — inverse-propensity popularity-debiased `cold_unseen_artist`
                     NDCG@20 weighting each test hit by `1 / sqrt(global_train_plays + 1)`
  - Regime 5: `long_tail_ndcg@20`
  - Regime 6: `zero_play_cold_start` (NDCG@20, Recall@50, ROC-AUC)

Strictly READ-ONLY on shared Phase 6 artifacts (`corpus.sqlite`, `embeddings_v2/*`,
`results.json`, `results_p6b.json`, `results_p6c.json`). Writes ONLY `fast_pack.npz`.

CLI usage:
    nice -n 10 .venv/bin/python -m eigenrhythm.bench.fast_eval --build
    nice -n 10 .venv/bin/python -m eigenrhythm.bench.fast_eval --scorer head_a_audio
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eigenrhythm.textnorm import MUSICBRAINZ_SPA_MBIDS

from eigenrhythm.bench.dynamicity import compute_dynamicity_features
from eigenrhythm.bench.eval_p6b import load_p6b_corpus_readonly, rank_subset_tiebreak
from eigenrhythm.bench.eval_suite import (
    bootstrap_ci,
    fast_roc_auc,
    make_cold_artist_split,
    make_temporal_split,
    rank_metrics_from_top,
    roc_auc_from_sorted_desc,
)
from eigenrhythm.bench.frontier_apis import make_zero_play_holdout
from eigenrhythm.bench.phase6c import make_stratified_user_folds
from eigenrhythm.model.heads_v2 import (
    compute_csls_hubness,
    score_concave_dynamicity_ridge,
    score_multiview_ridge_kernel,
    train_score_lean_maxsim_v2,
    zscore_rows,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# True-Discovery Metrics (Sticky Adoption & IPS Popularity-Debiased NDCG@20)
# ---------------------------------------------------------------------------


def ips_debiased_ndcg_at_k(
    top_indices: np.ndarray,
    positive_set: set[int],
    global_train_plays: np.ndarray,
    *,
    k: int = 20,
) -> float:
    """IPS popularity-debiased NDCG@k weighting each positive hit `i` by `1 / sqrt(plays[i] + 1)`."""
    if not positive_set:
        return 0.0
    pos_w = {int(i): 1.0 / math.sqrt(float(global_train_plays[int(i)]) + 1.0) for i in positive_set}
    dcg = 0.0
    for rank, idx in enumerate(top_indices[:k], start=1):
        w = pos_w.get(int(idx))
        if w is not None:
            dcg += w / math.log2(rank + 1.0)
    ideal_w = sorted(pos_w.values(), reverse=True)[:k]
    idcg = sum(w / math.log2(rank + 1.0) for rank, w in enumerate(ideal_w, start=1))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def fast_rank_subset(scores: np.ndarray, candidate_indices: np.ndarray, top_k: int = 100) -> np.ndarray:
    """Fast O(M + k log k) top-k ranking over `candidate_indices` with deterministic stable tie-breaking."""
    n = len(candidate_indices)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(int(top_k), n)
    sc = scores[candidate_indices]
    if k < n:
        part = np.argpartition(-sc, k - 1)[:k]
        part_sc = sc[part]
        thresh = part_sc.min()
        if int(np.count_nonzero(sc >= thresh)) > k:
            gt_pos = np.flatnonzero(sc > thresh)
            gt_sorted = gt_pos[np.argsort(-sc[gt_pos], kind="mergesort")] if len(gt_pos) > 0 else gt_pos
            eq_pos = np.flatnonzero(sc == thresh)[: k - len(gt_sorted)]
            sub_order = np.concatenate([gt_sorted, eq_pos])
        else:
            local_ord = np.argsort(-part_sc, kind="mergesort")
            sorted_sc = part_sc[local_ord]
            if k > 1 and np.any(sorted_sc[1:] == sorted_sc[:-1]):
                sub_order = part[np.lexsort((part, -part_sc))]
            else:
                sub_order = part[local_ord]
    else:
        sub_order = np.argsort(-sc, kind="mergesort")
    return candidate_indices[sub_order]


def fast_rank_subset_artist_capped(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    top_k: int = 100,
    max_per_artist: int | None = None,
    tiebreak_zeros: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Top-k ranking with optional greedy per-artist cap (`max_per_artist` tracks per artist).

    When `tiebreak_zeros=True`, tied scores (including flat-zero tails on sparse commercial APIs
    or Regime 6 baselines) are broken randomly via `seed` before applying the artist cap
    (prevents `RANK-01` index-order bias).
    """
    n = len(candidate_indices)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if max_per_artist is None or max_per_artist <= 0:
        if tiebreak_zeros:
            return rank_subset_tiebreak(scores, candidate_indices, top_k=top_k, seed=seed)
        return fast_rank_subset(scores, candidate_indices, top_k=top_k)
    k = min(int(top_k), n)
    cap = int(max_per_artist)
    if tiebreak_zeros:
        full = rank_subset_tiebreak(scores, candidate_indices, top_k=n, seed=seed)
        chosen: list[int] = []
        counts: dict[int, int] = {}
        for idx in full:
            aid = int(track_artist_id[int(idx)])
            c = counts.get(aid, 0)
            if c < cap:
                chosen.append(int(idx))
                counts[aid] = c + 1
                if len(chosen) >= k:
                    break
        return np.asarray(chosen, dtype=np.int64)
    # Fast path: inspect top pool first; fall back to full sort only if needed
    pool_k = min(n, max(k * 8, 400))
    pool = fast_rank_subset(scores, candidate_indices, top_k=pool_k)
    chosen = []
    counts = {}
    for idx in pool:
        aid = int(track_artist_id[int(idx)])
        c = counts.get(aid, 0)
        if c < cap:
            chosen.append(int(idx))
            counts[aid] = c + 1
            if len(chosen) >= k:
                return np.asarray(chosen, dtype=np.int64)
    if pool_k < n:
        full = fast_rank_subset(scores, candidate_indices, top_k=n)
        chosen = []
        counts = {}
        for idx in full:
            aid = int(track_artist_id[int(idx)])
            c = counts.get(aid, 0)
            if c < cap:
                chosen.append(int(idx))
                counts[aid] = c + 1
                if len(chosen) >= k:
                    break
    return np.asarray(chosen, dtype=np.int64)


def compute_top_k_diversity(
    top_indices: np.ndarray,
    track_artist_id: np.ndarray,
    diversity_emb: np.ndarray,
    *,
    k: int = 20,
) -> tuple[float, float]:
    """Compute `(unique_artists@k, ILD@k)` on `top_indices[:k]` using unit-norm `diversity_emb`."""
    sl = top_indices[:k]
    m = len(sl)
    if m == 0:
        return 0.0, 0.0
    uniq_art = float(len({int(track_artist_id[int(i)]) for i in sl}))
    if m < 2:
        return uniq_art, 0.0
    E = np.asarray(diversity_emb[sl], dtype=np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E = E / np.maximum(norms, 1e-8)
    sim = E @ E.T
    triu = sim[np.triu_indices(m, k=1)]
    ild = float(np.mean(1.0 - np.clip(triu, -1.0, 1.0)))
    return uniq_art, ild


def canonicalize_entity_artist_ids(
    arts: np.ndarray,
    *,
    artist_mbids: list[str | None] | None = None,
    deezer_track_ids: list[int | None] | None = None,
    deezer_artist_ids: list[int | None] | None = None,
) -> np.ndarray:
    """Merge fragmented artist IDs that share a non-SPA `artist_mbid`, `deezer_artist_id`, or `deezer_track_id`."""
    base = np.asarray(arts, dtype=np.int64)
    n = len(base)
    if n == 0 or (artist_mbids is None and deezer_track_ids is None and deezer_artist_ids is None):
        return base.copy()

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_by_art: dict[int, int] = {}
    for i, a in enumerate(base.tolist()):
        if a < 0:
            # Never merge negative sentinel artist IDs across unrelated rows.
            continue
        prev = first_by_art.get(a)
        if prev is None:
            first_by_art[a] = i
        else:
            _union(prev, i)

    if artist_mbids is not None:
        first_by_mbid: dict[str, int] = {}
        for i, mb in enumerate(artist_mbids):
            if not mb:
                continue
            key = str(mb).strip().lower()
            if not key or key in MUSICBRAINZ_SPA_MBIDS:
                continue
            prev = first_by_mbid.get(key)
            if prev is None:
                first_by_mbid[key] = i
            else:
                _union(prev, i)

    if deezer_artist_ids is not None:
        first_by_daid: dict[int, int] = {}
        for i, da in enumerate(deezer_artist_ids):
            if da is None:
                continue
            try:
                key_da = int(da)
            except (TypeError, ValueError):
                continue
            if key_da <= 0:
                continue
            prev = first_by_daid.get(key_da)
            if prev is None:
                first_by_daid[key_da] = i
            else:
                _union(prev, i)

    if deezer_track_ids is not None:
        first_by_dtid: dict[int, int] = {}
        for i, dt in enumerate(deezer_track_ids):
            if dt is None:
                continue
            try:
                key_i = int(dt)
            except (TypeError, ValueError):
                continue
            if key_i <= 0:
                continue
            prev = first_by_dtid.get(key_i)
            if prev is None:
                first_by_dtid[key_i] = i
            else:
                _union(prev, i)

    root_has_nonneg: set[int] = set()
    root_size: dict[int, int] = {}
    for i in range(n):
        r = _find(i)
        root_size[r] = root_size.get(r, 0) + 1
        if int(base[i]) >= 0:
            root_has_nonneg.add(r)

    root_to_id: dict[int, int] = {}
    out = np.empty(n, dtype=np.int64)
    next_neg = -1
    for i in range(n):
        r = _find(i)
        if int(base[i]) < 0 and r not in root_has_nonneg and root_size[r] == 1:
            out[i] = next_neg
            next_neg -= 1
            continue
        cid = root_to_id.get(r)
        if cid is None:
            cid = len(root_to_id)
            root_to_id[r] = cid
        out[i] = cid
    return out


def _pack_csr(lists: list[np.ndarray], dtype) -> tuple[np.ndarray, np.ndarray]:
    ptrs = np.zeros(len(lists) + 1, dtype=np.int64)
    for i, arr in enumerate(lists):
        ptrs[i + 1] = ptrs[i] + len(arr)
    flat = np.concatenate([np.asarray(a, dtype=dtype) for a in lists]) if ptrs[-1] > 0 else np.zeros(0, dtype=dtype)
    return ptrs, flat


def _unpack_csr(ptrs: np.ndarray, flat: np.ndarray) -> list[np.ndarray]:
    return [flat[int(ptrs[i]) : int(ptrs[i + 1])] for i in range(len(ptrs) - 1)]


@dataclass
class FastEvalPack:
    """In-memory fast local evaluation pack loaded in <0.5s from `fast_pack.npz`."""

    N: int
    U: int
    mu_sharp: np.ndarray          # (N, 384) float32
    mu_mid: np.ndarray            # (N, 384) float32
    mu_smooth: np.ndarray         # (N, 384) float32
    omar_w: np.ndarray            # (N, 256) float32 (drop_pc1=True loudness-clean!)
    stems_w: np.ndarray           # (N, 256) float32 (drop_pc1=True per stem!)
    dynamicity_v2: np.ndarray     # (N, 13) float32
    dynamics: np.ndarray          # (N, 16) float32 (raw mean, col 0..3 = stem_db, col 8 = mix_db)
    dynamics_w: np.ndarray        # (N, 16) float32
    r_sharp: np.ndarray           # (N,) float32
    r_mid: np.ndarray             # (N,) float32
    r_smooth: np.ndarray          # (N,) float32
    r_omar: np.ndarray            # (N,) float32
    r_stems: np.ndarray           # (N,) float32
    track_artist_id: np.ndarray   # (N,) int64
    train_user_pop: np.ndarray    # (N,) int64
    global_train_plays: np.ndarray  # (N,) int64
    long_tail_mask: np.ndarray    # (N,) bool
    held_r6_indices: np.ndarray   # (N_r6,) int64
    user_genres: list[str]
    user_folds: np.ndarray        # (U,) int64
    # Per-user splits
    t_train_items: list[tuple[np.ndarray, np.ndarray]]         # (idxs, log1p_counts)
    t_train_rec: list[np.ndarray]
    t_overall_test: list[set[int]]
    t_new_test: list[set[int]]
    t_train_set: list[set[int]]
    c_train_items: list[tuple[np.ndarray, np.ndarray]]         # (idxs, log1p_counts)
    c_train_rec: list[np.ndarray]
    c_seen_artists: list[set[int]]
    c_test_tracks: list[set[int]]
    c_sticky_test_tracks: list[set[int]]                       # held-out unseen-artist tracks with plays >= 3!
    r6_train_items: list[tuple[np.ndarray, np.ndarray]]        # (idxs, log1p_counts)
    r6_test_tracks: list[set[int]]
    reference_scoreboards: dict


def load_fast_pack(pack_path: str | Path) -> FastEvalPack:
    """Load pre-packed `fast_pack.npz` in <0.5s on CPU."""
    p = Path(pack_path)
    with np.load(p, allow_pickle=False) as d:
        mu_sharp = np.asarray(d["mu_sharp"], dtype=np.float32)
        mu_mid = np.asarray(d["mu_mid"], dtype=np.float32)
        mu_smooth = np.asarray(d["mu_smooth"], dtype=np.float32)
        omar_w = np.asarray(d["omar_w"], dtype=np.float32)
        stems_w = np.asarray(d["stems_w"], dtype=np.float32)
        dynamicity_v2 = np.asarray(d["dynamicity_v2"], dtype=np.float32)
        dynamics = np.asarray(d["dynamics"], dtype=np.float32)
        dynamics_w = np.asarray(d["dynamics_w"], dtype=np.float32)
        r_sharp = np.asarray(d["r_sharp"], dtype=np.float32)
        r_mid = np.asarray(d["r_mid"], dtype=np.float32)
        r_smooth = np.asarray(d["r_smooth"], dtype=np.float32)
        r_omar = np.asarray(d["r_omar"], dtype=np.float32)
        r_stems = np.asarray(d["r_stems"], dtype=np.float32)
        track_artist_id = np.asarray(d["track_artist_id"], dtype=np.int64)
        train_user_pop = np.asarray(d["train_user_pop"], dtype=np.int64)
        global_train_plays = np.asarray(d["global_train_plays"], dtype=np.int64)
        long_tail_mask = np.asarray(d["long_tail_mask"], dtype=bool)
        held_r6_indices = np.asarray(d["held_r6_indices"], dtype=np.int64)
        user_folds = np.asarray(d["user_folds"], dtype=np.int64)

        t_tr_idx = _unpack_csr(d["t_tr_ptr"], d["t_tr_idx"])
        t_tr_w = _unpack_csr(d["t_tr_ptr"], d["t_tr_w"])
        t_tr_rec = _unpack_csr(d["t_tr_ptr"], d["t_tr_rec"])
        t_ov_te = [set(int(x) for x in arr) for arr in _unpack_csr(d["t_ov_ptr"], d["t_ov_idx"])]
        t_nw_te = [set(int(x) for x in arr) for arr in _unpack_csr(d["t_nw_ptr"], d["t_nw_idx"])]

        c_tr_idx = _unpack_csr(d["c_tr_ptr"], d["c_tr_idx"])
        c_tr_w = _unpack_csr(d["c_tr_ptr"], d["c_tr_w"])
        c_tr_rec = _unpack_csr(d["c_tr_ptr"], d["c_tr_rec"])
        c_seen = [set(int(x) for x in arr) for arr in _unpack_csr(d["c_sa_ptr"], d["c_sa_id"])]
        c_te_idx = _unpack_csr(d["c_te_ptr"], d["c_te_idx"])
        c_te_plays = _unpack_csr(d["c_te_ptr"], d["c_te_plays"])

        r6_tr_idx = _unpack_csr(d["r6_tr_ptr"], d["r6_tr_idx"])
        r6_tr_w = _unpack_csr(d["r6_tr_ptr"], d["r6_tr_w"])
        r6_te = [set(int(x) for x in arr) for arr in _unpack_csr(d["r6_te_ptr"], d["r6_te_idx"])]

        meta_json = json.loads(bytes(d["meta_json"]).decode("utf-8"))

    t_train_items = [(a.astype(np.int64), w.astype(np.float32)) for a, w in zip(t_tr_idx, t_tr_w)]
    t_train_set = [set(int(x) for x in a) for a in t_tr_idx]
    c_train_items = [(a.astype(np.int64), w.astype(np.float32)) for a, w in zip(c_tr_idx, c_tr_w)]
    c_test_tracks = [set(int(x) for x in a) for a in c_te_idx]
    c_sticky_test_tracks = [
        {int(x) for x, pl in zip(a, p_arr) if int(pl) >= 3}
        for a, p_arr in zip(c_te_idx, c_te_plays)
    ]
    r6_train_items = [(a.astype(np.int64), w.astype(np.float32)) for a, w in zip(r6_tr_idx, r6_tr_w)]

    return FastEvalPack(
        N=int(mu_sharp.shape[0]),
        U=len(t_train_items),
        mu_sharp=mu_sharp,
        mu_mid=mu_mid,
        mu_smooth=mu_smooth,
        omar_w=omar_w,
        stems_w=stems_w,
        dynamicity_v2=dynamicity_v2,
        dynamics=dynamics,
        dynamics_w=dynamics_w,
        r_sharp=r_sharp,
        r_mid=r_mid,
        r_smooth=r_smooth,
        r_omar=r_omar,
        r_stems=r_stems,
        track_artist_id=track_artist_id,
        train_user_pop=train_user_pop,
        global_train_plays=global_train_plays,
        long_tail_mask=long_tail_mask,
        held_r6_indices=held_r6_indices,
        user_genres=list(meta_json["user_genres"]),
        user_folds=user_folds,
        t_train_items=t_train_items,
        t_train_rec=[r.astype(np.float32) for r in t_tr_rec],
        t_overall_test=t_ov_te,
        t_new_test=t_nw_te,
        t_train_set=t_train_set,
        c_train_items=c_train_items,
        c_train_rec=[r.astype(np.float32) for r in c_tr_rec],
        c_seen_artists=c_seen,
        c_test_tracks=c_test_tracks,
        c_sticky_test_tracks=c_sticky_test_tracks,
        r6_train_items=r6_train_items,
        r6_test_tracks=r6_te,
        reference_scoreboards=dict(meta_json.get("reference_scoreboards", {})),
    )


def evaluate_scores(
    pack: FastEvalPack,
    *,
    temporal_scores: np.ndarray | None = None,
    cold_scores: np.ndarray | None = None,
    r6_scores: np.ndarray | None = None,
    diversity_emb: np.ndarray | None = None,
    max_per_artist: int | None = None,
    tiebreak_zeros: bool = True,
    n_boot: int = 500,
    seed: int = 7,
) -> dict:
    """Evaluate `(U, N)` score matrices across all regimes + true-discovery + diversity metrics in ~1-2s on CPU."""
    t0 = time.time()
    N, U = pack.N, pack.U
    all_idx = np.arange(N, dtype=np.int64)
    arts = pack.track_artist_id
    div_emb = pack.mu_mid if diversity_emb is None else np.asarray(diversity_emb, dtype=np.float32)
    out: dict = {}

    if temporal_scores is not None:
        ov_nd, ov_rc = [], []
        nw_nd, nw_rc = [], []
        lt_nd = []
        ua_nw, ild_nw = [], []
        for ui in range(U):
            sc = temporal_scores[ui]
            if pack.t_overall_test[ui]:
                top_ov = (
                    rank_subset_tiebreak(sc, all_idx, top_k=50, seed=seed + ui * 17)
                    if tiebreak_zeros
                    else fast_rank_subset(sc, all_idx, top_k=50)
                )
                rm = rank_metrics_from_top(top_ov, pack.t_overall_test[ui], k_ndcg=20, k_rec=50)
                ov_nd.append(rm["ndcg"])
                ov_rc.append(rm["recall"])
            unheard = np.ones(N, dtype=bool)
            if pack.t_train_set[ui]:
                unheard[list(pack.t_train_set[ui])] = False
            uh_idx = np.where(unheard)[0]
            top_nw = fast_rank_subset_artist_capped(
                sc, uh_idx, arts, top_k=50, max_per_artist=max_per_artist,
                tiebreak_zeros=tiebreak_zeros, seed=seed + ui * 19,
            )
            ua_v, ild_v = compute_top_k_diversity(top_nw, arts, div_emb, k=20)
            ua_nw.append(ua_v)
            ild_nw.append(ild_v)
            if pack.t_new_test[ui]:
                rm_n = rank_metrics_from_top(top_nw, pack.t_new_test[ui], k_ndcg=20, k_rec=50)
                nw_nd.append(rm_n["ndcg"])
                nw_rc.append(rm_n["recall"])
                lt_tgts = {ti for ti in pack.t_new_test[ui] if pack.long_tail_mask[ti]}
                if lt_tgts:
                    lt_uh = uh_idx[pack.long_tail_mask[uh_idx]]
                    top_lt = fast_rank_subset_artist_capped(
                        sc, lt_uh, arts, top_k=20, max_per_artist=max_per_artist,
                        tiebreak_zeros=tiebreak_zeros, seed=seed + ui * 23,
                    )
                    rm_lt = rank_metrics_from_top(top_lt, lt_tgts, k_ndcg=20, k_rec=20)
                    lt_nd.append(rm_lt["ndcg"])
        out["overall_chrono"] = {
            "ndcg@20": bootstrap_ci(ov_nd, n_boot=n_boot, seed=seed),
            "recall@50": bootstrap_ci(ov_rc, n_boot=n_boot, seed=seed),
        }
        out["chrono_new"] = {
            "ndcg@20": bootstrap_ci(nw_nd, n_boot=n_boot, seed=seed),
            "recall@50": bootstrap_ci(nw_rc, n_boot=n_boot, seed=seed),
        }
        out["long_tail"] = {
            "long_tail_ndcg@20": bootstrap_ci(lt_nd, n_boot=n_boot, seed=seed),
            "unique_artists@20": bootstrap_ci(ua_nw, n_boot=n_boot, seed=seed),
            "ild@20": bootstrap_ci(ild_nw, n_boot=n_boot, seed=seed),
        }
        out["diversity"] = {
            "unique_artists@20": out["long_tail"]["unique_artists@20"],
            "ild@20": out["long_tail"]["ild@20"],
        }

    if cold_scores is not None:
        c_nd, c_rc, c_auc = [], [], []
        st_nd, st_auc = [], []
        ips_nd = []
        ua_cd, ild_cd = [], []
        has_neg_art = bool(N > 0 and int(arts.min()) < 0)
        n_art_max = max(int(arts.max()), 0) + 1 if N > 0 else 0
        seen_art_mask = np.zeros(n_art_max, dtype=bool)
        pos_full = np.zeros(N, dtype=bool)
        for ui in range(U):
            tgts = pack.c_test_tracks[ui]
            if not tgts:
                continue
            sc = cold_scores[ui]
            seen_a = pack.c_seen_artists[ui]
            if seen_a:
                seen_arr = np.fromiter(seen_a, dtype=np.int64, count=len(seen_a))
                if has_neg_art:
                    cand_c = np.flatnonzero(~np.isin(arts, seen_arr))
                else:
                    valid_seen = seen_arr[(seen_arr >= 0) & (seen_arr < n_art_max)]
                    if len(valid_seen) > 0:
                        seen_art_mask[valid_seen] = True
                        cand_c = np.flatnonzero(~seen_art_mask[arts])
                        seen_art_mask[valid_seen] = False
                    else:
                        cand_c = all_idx
            else:
                cand_c = all_idx
            top_c = fast_rank_subset_artist_capped(
                sc, cand_c, arts, top_k=50, max_per_artist=max_per_artist,
                tiebreak_zeros=tiebreak_zeros, seed=seed + ui * 29,
            )
            rm_c = rank_metrics_from_top(top_c, tgts, k_ndcg=20, k_rec=50)
            tgt_arr = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
            pos_full[tgt_arr] = True
            pos_m = pos_full[cand_c]
            pos_full[tgt_arr] = False

            cand_sc = np.asarray(sc[cand_c], dtype=np.float64)
            if cand_sc.size > 0 and not np.all(np.isfinite(cand_sc)):
                raise ValueError(f"evaluate_scores received non-finite cold_scores for user {ui}")
            ord_c = np.argsort(-cand_sc, kind="quicksort")
            s_desc = cand_sc[ord_c]
            dist_c = np.flatnonzero(s_desc[1:] != s_desc[:-1])
            auc_c = roc_auc_from_sorted_desc(s_desc, pos_m[ord_c], distinct_desc=dist_c)
            c_nd.append(rm_c["ndcg"])
            c_rc.append(rm_c["recall"])
            c_auc.append(auc_c)
            ua_c, ild_c = compute_top_k_diversity(top_c, arts, div_emb, k=20)
            ua_cd.append(ua_c)
            ild_cd.append(ild_c)

            # True-Discovery Metric 1: IPS Popularity-Debiased cold_unseen_artist NDCG@20
            ips_nd.append(ips_debiased_ndcg_at_k(top_c, tgts, pack.global_train_plays, k=20))

            # True-Discovery Metric 2: Unseen-Artist Sticky Adoption (plays >= 3) NDCG@20 & ROC-AUC
            sticky_tgts = pack.c_sticky_test_tracks[ui]
            if sticky_tgts:
                rm_st = rank_metrics_from_top(top_c, sticky_tgts, k_ndcg=20, k_rec=50)
                st_arr = np.fromiter(sticky_tgts, dtype=np.int64, count=len(sticky_tgts))
                pos_full[st_arr] = True
                st_sorted = pos_full[cand_c][ord_c]
                pos_full[st_arr] = False
                st_nd.append(rm_st["ndcg"])
                st_auc.append(roc_auc_from_sorted_desc(s_desc, st_sorted, distinct_desc=dist_c))

        out["cold_unseen_artist"] = {
            "ndcg@20": bootstrap_ci(c_nd, n_boot=n_boot, seed=seed),
            "recall@50": bootstrap_ci(c_rc, n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(c_auc, n_boot=n_boot, seed=seed),
        }
        out["cold_sticky_adoption_p3"] = {
            "ndcg@20": bootstrap_ci(st_nd, n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(st_auc, n_boot=n_boot, seed=seed),
            "n_users": len(st_nd),
        }
        out["cold_ips_debiased"] = {
            "ips_ndcg@20": bootstrap_ci(ips_nd, n_boot=n_boot, seed=seed),
        }
        out["cold_diversity"] = {
            "unique_artists@20": bootstrap_ci(ua_cd, n_boot=n_boot, seed=seed),
            "ild@20": bootstrap_ci(ild_cd, n_boot=n_boot, seed=seed),
        }

    if r6_scores is not None:
        r6_nd, r6_rc, r6_auc = [], [], []
        held = pack.held_r6_indices
        for ui in range(U):
            tgts = pack.r6_test_tracks[ui]
            if not tgts:
                continue
            sc = r6_scores[ui]
            if max_per_artist is not None and max_per_artist > 0:
                top_r6 = fast_rank_subset_artist_capped(
                    sc, held, arts, top_k=50, max_per_artist=max_per_artist,
                    tiebreak_zeros=True, seed=seed + ui * 31,
                )
            else:
                top_r6 = rank_subset_tiebreak(sc, held, top_k=50, seed=seed + ui * 31)
            rm = rank_metrics_from_top(top_r6, tgts, k_ndcg=20, k_rec=50)
            tgt_arr = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
            pos_m = np.isin(held, tgt_arr)
            r6_nd.append(rm["ndcg"])
            r6_rc.append(rm["recall"])
            r6_auc.append(fast_roc_auc(sc[held], pos_m))
        out["zero_play_cold_start"] = {
            "ndcg@20": bootstrap_ci(r6_nd, n_boot=n_boot, seed=seed),
            "recall@50": bootstrap_ci(r6_rc, n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(r6_auc, n_boot=n_boot, seed=seed),
        }

    out["eval_seconds"] = round(time.time() - t0, 3)
    return out


# ---------------------------------------------------------------------------
# Built-in Fast Candidate Scorers (all run in <15s on CPU!)
# ---------------------------------------------------------------------------


def _score_centroid(emb: np.ndarray, user_items: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    U = len(user_items)
    D = emb.shape[1]
    C = np.zeros((U, D), dtype=np.float32)
    for ui, (idxs, w) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        c = (emb[idxs] * w[:, None]).sum(axis=0)
        C[ui] = c / (np.linalg.norm(c) + 1e-8)
    return (C @ emb.T).astype(np.float32)


def run_builtin_scorer(pack: FastEvalPack, name: str) -> dict[str, np.ndarray]:
    """Run a fast built-in scorer on `pack`, returning `{temporal, cold, r6}` score matrices."""
    if name == "whitened_mulan_centroid":
        return {
            "temporal": _score_centroid(pack.mu_mid, pack.t_train_items),
            "cold": _score_centroid(pack.mu_mid, pack.c_train_items),
            "r6": _score_centroid(pack.mu_mid, pack.r6_train_items),
        }
    if name == "head_a_audio":
        spec = [
            ("mu_sharp", pack.mu_sharp, pack.r_sharp, 0.30, 0.35),
            ("mu_smooth", pack.mu_smooth, pack.r_smooth, 0.25, 0.00),
            ("omar_w", pack.omar_w, pack.r_omar, 0.00, 0.05),
            ("stems_w", pack.stems_w, pack.r_stems, 0.00, 0.05),
        ]
        return {
            "temporal": score_multiview_ridge_kernel(spec, pack.t_train_items),
            "cold": score_multiview_ridge_kernel(spec, pack.c_train_items),
            "r6": score_multiview_ridge_kernel(spec, pack.r6_train_items),
        }
    if name == "head_a_audio_dyn":
        base = run_builtin_scorer(pack, "head_a_audio")
        return {
            "temporal": zscore_rows(base["temporal"]) + 0.15 * score_concave_dynamicity_ridge(pack.dynamicity_v2, pack.t_train_items, max_bonus=0.20),
            "cold": zscore_rows(base["cold"]) + 0.15 * score_concave_dynamicity_ridge(pack.dynamicity_v2, pack.c_train_items, max_bonus=0.20),
            "r6": zscore_rows(base["r6"]) + 0.15 * score_concave_dynamicity_ridge(pack.dynamicity_v2, pack.r6_train_items, max_bonus=0.20),
        }
    if name == "unified_v3_audio":
        from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedV3Config, UnifiedViewSpec

        specs = [
            UnifiedViewSpec("mu_sharp", pack.mu_sharp, pack.r_sharp, w_ridge=0.28, w_local=0.16, w_csls=0.18),
            UnifiedViewSpec("mu_mid", pack.mu_mid, pack.r_mid, w_ridge=0.14, w_local=0.06, w_csls=0.06),
            UnifiedViewSpec("mu_smooth", pack.mu_smooth, pack.r_smooth, w_ridge=0.06),
            UnifiedViewSpec("omar_w", pack.omar_w, pack.r_omar, w_csls=0.03),
            UnifiedViewSpec("stems_w", pack.stems_w, pack.r_stems, w_csls=0.03),
        ]
        u_t = EigenRhythmUnifiedV3(specs, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45))
        u_r = EigenRhythmUnifiedV3(specs, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0))
        return {
            "temporal": u_t.score(pack.t_train_items, pack.track_artist_id, user_recs=pack.t_train_rec),
            "cold": u_t.score(pack.c_train_items, pack.track_artist_id, user_recs=pack.c_train_rec),
            "r6": u_r.score(pack.r6_train_items, pack.track_artist_id),
        }
    raise ValueError(f"Unknown built-in scorer {name!r}")


def evaluate_candidate_scorer(
    pack: FastEvalPack,
    scorer: str | Callable[[FastEvalPack], dict[str, np.ndarray]],
    *,
    n_boot: int = 500,
    seed: int = 7,
) -> dict:
    """Time and evaluate a candidate scorer end-to-end across all 258 users on `pack`."""
    t0 = time.time()
    mats = run_builtin_scorer(pack, scorer) if isinstance(scorer, str) else scorer(pack)
    score_s = time.time() - t0
    res = evaluate_scores(
        pack,
        temporal_scores=mats.get("temporal"),
        cold_scores=mats.get("cold"),
        r6_scores=mats.get("r6"),
        n_boot=n_boot,
        seed=seed,
    )
    res["score_seconds"] = round(score_s, 3)
    res["total_seconds"] = round(time.time() - t0, 3)
    return res


# ---------------------------------------------------------------------------
# Pack Builder (`data/bench_p6/fast_pack.npz`, ~30 MB)
# ---------------------------------------------------------------------------


def _pack_events(events: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not events:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    ct: dict[int, int] = {}
    last_ts: dict[int, int] = {}
    t_max = max(ts for ts, _ in events)
    t_min = min(ts for ts, _ in events)
    span = max(float(t_max - t_min), 1.0)
    for ts, idx in events:
        ct[idx] = ct.get(idx, 0) + 1
        last_ts[idx] = ts
    idxs = np.array(sorted(ct.keys()), dtype=np.int32)
    w = np.array([math.log1p(ct[int(i)]) for i in idxs], dtype=np.float32)
    rec = np.array([(last_ts[int(i)] - t_min) / span for i in idxs], dtype=np.float32)
    return idxs, w, rec


def _compute_cached_true_discovery_baselines(
    bench_dir: Path,
    pack: FastEvalPack,
    data: dict,
    c_splits: list,
    *,
    seed: int = 7,
) -> dict[str, dict]:
    """Compute true-discovery metrics (sticky plays>=3 & IPS cold NDCG@20) for Phase 6b/6c baselines."""
    from eigenrhythm.bench.api_cache import map_deezer_scores, map_lb_cf_scores
    from eigenrhythm.bench.frontier_apis import (
        CatalogMatcher,
        map_tidal_scores,
        map_ytm_plus_related_scores,
        map_ytm_scores,
    )

    U, N = pack.U, pack.N
    cat_meta = data["catalog"]
    u2f = [int(x) for x in pack.user_folds]
    folds = [[] for _ in range(5)]
    for ui, fi in enumerate(u2f):
        folds[fi].append(ui)

    cold_mats: dict[str, np.ndarray] = {}

    # 1. Popularity baseline (strictly from temporal train plays)
    pop_vec = pack.train_user_pop.astype(np.float32) + 0.01 * pack.global_train_plays.astype(np.float32)
    cold_mats["popularity"] = np.broadcast_to(pop_vec[None, :], (U, N)).copy()

    # 2. Phase 6b / 6c whitened MuQ-MuLan centroid
    cold_mats["p6b_frozen_muq_mulan_pca_whitened"] = _score_centroid(pack.mu_mid, pack.c_train_items)

    # 3. Phase 6c Head A (pure audio) & Head B (pure audio)
    head_a_audio_spec = [
        ("mu_sharp", pack.mu_sharp, pack.r_sharp, 0.30, 0.35),
        ("mu_smooth", pack.mu_smooth, pack.r_smooth, 0.25, 0.00),
        ("omar_w", pack.omar_w, pack.r_omar, 0.00, 0.05),
        ("stems_w", pack.stems_w, pack.r_stems, 0.00, 0.05),
    ]
    cold_mats["p6c_head_a_ridge_audio"] = score_multiview_ridge_kernel(head_a_audio_spec, pack.c_train_items)
    cold_mats["p6c_head_b_maxsim_v2_audio"] = train_score_lean_maxsim_v2(
        [[pack.mu_sharp, pack.mu_smooth]] * 5,
        [pack.r_mid] * 5,
        u2f,
        pack.c_train_items,
        pack.track_artist_id,
        hard_neg_mode="mixed",
        seed=seed + 1000,
    )

    # 4. Phase 6c +CF models (using strictly read-only p6c_cf_folds.npz when present)
    cf_p = bench_dir / "p6c_cf_folds.npz"
    if cf_p.exists():
        with np.load(cf_p) as d_cf:
            cf_c_folds = [np.asarray(d_cf[f"cf_c_{fi}"], dtype=np.float32) for fi in range(5)]
            r_cf_c_folds = [np.asarray(d_cf[f"r_cf_c_{fi}"], dtype=np.float32) for fi in range(5)]

        ha_cf = np.zeros((U, N), dtype=np.float32)
        for fi, f_users in enumerate(folds):
            sub_items = [pack.c_train_items[ui] for ui in f_users]
            spec_f = [
                ("mu_sharp", pack.mu_sharp, pack.r_sharp, 0.20, 0.22),
                ("mu_smooth", pack.mu_smooth, pack.r_smooth, 0.16, 0.00),
                ("cf", cf_c_folds[fi], r_cf_c_folds[fi], 0.20, 0.16),
                ("omar_w", pack.omar_w, pack.r_omar, 0.00, 0.03),
                ("stems_w", pack.stems_w, pack.r_stems, 0.00, 0.03),
            ]
            sub_sc = score_multiview_ridge_kernel(spec_f, sub_items)
            for k_i, ui in enumerate(f_users):
                ha_cf[ui] = sub_sc[k_i]
        cold_mats["p6c_head_a_ridge_cf"] = ha_cf

        hb_cf = train_score_lean_maxsim_v2(
            [[pack.mu_sharp, pack.mu_smooth, cf_c_folds[fi]] for fi in range(5)],
            [pack.r_mid] * 5,
            u2f,
            pack.c_train_items,
            pack.track_artist_id,
            hard_neg_mode="mixed",
            seed=seed + 1000,
        )
        cold_mats["p6c_head_b_maxsim_v2_cf"] = hb_cf
        cold_mats["p6c_head_ab_fusion_cf"] = 0.50 * zscore_rows(ha_cf) + 0.50 * zscore_rows(hb_cf)
        dyn_c = score_concave_dynamicity_ridge(pack.dynamicity_v2, pack.c_train_items, lam=8.0, max_bonus=0.20)
        cold_mats["p6c_head_a_cf_+fixed_dyn"] = zscore_rows(ha_cf) + 0.15 * dyn_c

    # 5. Cached Phase 6/6b Frontier API baselines (strictly read-only from api_cache/)
    def _dicts_to_mat(rows: list[dict[int, float]]) -> np.ndarray:
        mat = np.zeros((U, N), dtype=np.float32)
        for ui, d_row in enumerate(rows):
            for idx, val in d_row.items():
                mat[ui, int(idx)] = float(val)
        return mat

    c_weights_list = [
        {int(i): float(w) for i, w in zip(idxs, ws)} for idxs, ws in pack.c_train_items
    ]
    if data.get("lb_art_cache") or data.get("lb_rec_cache"):
        cold_mats["listenbrainz_cf_api"] = _dicts_to_mat([
            map_lb_cf_scores(cw, cat_meta, data["lb_art_cache"], data["lb_rec_cache"]) for cw in c_weights_list
        ])
    if data.get("dz_cache"):
        cold_mats["deezer_radio_api"] = _dicts_to_mat([
            map_deezer_scores(cw, cat_meta, data["dz_cache"]) for cw in c_weights_list
        ])
    matcher = CatalogMatcher(cat_meta)
    if data.get("ytm_cache"):
        cold_mats["ytm_radio_api"] = _dicts_to_mat([
            map_ytm_scores(cw, cat_meta, data["ytm_cache"], matcher=matcher)
            for cw in c_weights_list
        ])
        cold_mats["ytm_radio_plus_related_api"] = _dicts_to_mat([
            map_ytm_plus_related_scores(cw, cat_meta, data["ytm_cache"], matcher=matcher)
            for cw in c_weights_list
        ])
    if data.get("tidal_cache"):
        cold_mats["tidal_v2_api"] = _dicts_to_mat([
            map_tidal_scores(cw, cat_meta, data["tidal_cache"], matcher=matcher) for cw in c_weights_list
        ])

    summary: dict[str, dict] = {}
    for mname, mat in cold_mats.items():
        ev = evaluate_scores(pack, cold_scores=mat, tiebreak_zeros=True, n_boot=300, seed=seed)
        summary[mname] = {
            "cold_ndcg@20": ev["cold_unseen_artist"]["ndcg@20"]["mean"],
            "cold_roc_auc": ev["cold_unseen_artist"]["roc_auc"]["mean"],
            "sticky_p3_ndcg@20": ev["cold_sticky_adoption_p3"]["ndcg@20"]["mean"],
            "sticky_p3_roc_auc": ev["cold_sticky_adoption_p3"]["roc_auc"]["mean"],
            "sticky_p3_n_users": ev["cold_sticky_adoption_p3"]["n_users"],
            "ips_cold_ndcg@20": ev["cold_ips_debiased"]["ips_ndcg@20"]["mean"],
        }
    return summary


def build_fast_pack(
    bench_dir: str | Path,
    out_path: str | Path | None = None,
    *,
    seed: int = 7,
    compute_true_discovery_baselines: bool = True,
) -> Path:
    """Build ~30 MB pre-packed `fast_pack.npz` strictly read-only from `bench_dir`."""
    t0 = time.time()
    import torch

    torch.set_num_threads(max(1, min(12, (os.cpu_count() or 8) // 2)))
    bdir = Path(bench_dir)
    out_p = Path(out_path) if out_path is not None else (bdir / "fast_pack.npz")

    data = load_p6b_corpus_readonly(bdir)
    N: int = data["N"]
    users = data["users"]
    U = len(users)
    cat_meta = data.get("catalog") or []
    track_artist_id: np.ndarray = (
        canonicalize_entity_artist_ids(
            data["track_artist_id"],
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
        if len(cat_meta) == N
        else np.asarray(data["track_artist_id"], dtype=np.int64)
    )
    v2_dir = bdir / "embeddings_v2"

    # 1. Load or compute whitened MuQ-MuLan views (384-d) & loudness-clean drop_pc1=True OMAR/stems (256-d)
    p6c_v_p = bdir / "p6c_whitened_views.npz"
    if p6c_v_p.exists():
        with np.load(p6c_v_p) as wv:
            mu_sharp = np.asarray(wv["mu_sharp"], dtype=np.float32)
            mu_mid = np.asarray(wv["mu_mid"], dtype=np.float32)
            mu_smooth = np.asarray(wv["mu_smooth"], dtype=np.float32)
            dynamicity_v2 = np.asarray(wv["dynamicity_v2"], dtype=np.float32)
            dynamics_w = np.asarray(wv["dynamics_w"], dtype=np.float32)
            r_sharp = np.asarray(wv["r_sharp"], dtype=np.float32)
            r_mid = np.asarray(wv["r_mid"], dtype=np.float32)
            r_smooth = np.asarray(wv["r_smooth"], dtype=np.float32)
    else:
        mulan_raw = np.asarray(np.load(v2_dir / "mulan.npy", mmap_mode="r"), dtype=np.float32)
        mu_mean = mulan_raw.mean(axis=1)
        mu_sharp = PCAWhitener.fit(mu_mean, k=384, lam=5e-5, seed=seed).transform(mu_mean, l2_norm=True)
        mu_mid = PCAWhitener.fit(mu_mean, k=384, lam=5e-4, seed=seed).transform(mu_mean, l2_norm=True)
        mu_smooth = PCAWhitener.fit(mu_mean, k=384, lam=3e-3, seed=seed).transform(mu_mean, l2_norm=True)
        r_sharp = compute_csls_hubness(mu_sharp, 20)
        r_mid = compute_csls_hubness(mu_mid, 20)
        r_smooth = compute_csls_hubness(mu_smooth, 20)
        dyn_mm = np.load(v2_dir / "dynamics.npy", mmap_mode="r")
        dyn_raw_m = np.asarray(dyn_mm, dtype=np.float32).mean(axis=1)
        dynamics_w = np.clip(
            (dyn_raw_m - dyn_raw_m.mean(0, keepdims=True)) / (dyn_raw_m.std(0, keepdims=True) + 1e-6), -4.0, 4.0
        ).astype(np.float32)
        dynamicity_v2 = compute_dynamicity_features(
            np.load(v2_dir / "omar_temporal.npy", mmap_mode="r"),
            np.load(v2_dir / "omar_stems.npy", mmap_mode="r"),
            np.load(v2_dir / "stem_active.npy", mmap_mode="r"),
            dyn_mm,
            mulan=mulan_raw,
            whiten_omar=True,
            bounded_transform=True,
            seed=seed,
        )

    # Always compute loudness-clean drop_pc1=True 256-d whitened OMAR-RQ & 256-d whitened 4-stems
    # (Phase 6d Audit #15: eliminates residual r=0.62 mix_db correlation on PC1!)
    omar_raw = np.asarray(np.load(v2_dir / "omar.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2))
    omar_w = PCAWhitener.fit(omar_raw, k=256, lam=0.05, drop_pc1=True, seed=seed).transform(omar_raw, l2_norm=True)
    r_omar = compute_csls_hubness(omar_w, 20)

    stems_raw = np.load(v2_dir / "omar_stems.npy", mmap_mode="r")
    act_raw = np.asarray(np.load(v2_dir / "stem_active.npy", mmap_mode="r"), dtype=bool)
    st_parts = []
    for s in range(stems_raw.shape[2]):
        a_s = act_raw[:, :, s : s + 1]
        st_s = np.asarray(stems_raw[:, :, s, :, :], dtype=np.float32).mean(axis=2)
        pooled_s = (st_s * a_s).sum(axis=1) / np.maximum(a_s.sum(axis=1), 1.0)
        pres = a_s.sum(axis=1)[:, 0] > 0
        W_s = np.zeros((N, 64), dtype=np.float32)
        if pres.sum() >= 16:
            W_s[pres] = PCAWhitener.fit(pooled_s[pres], k=64, lam=0.01, drop_pc1=True, seed=seed + 20 + s).transform(
                pooled_s[pres], l2_norm=True
            )
        st_parts.append(W_s)
    stems_w = np.concatenate(st_parts, axis=1)
    stems_w /= np.linalg.norm(stems_w, axis=1, keepdims=True) + 1e-8
    stems_w = stems_w.astype(np.float32)
    r_stems = compute_csls_hubness(stems_w, 20)

    dynamics_mean = np.asarray(np.load(v2_dir / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)

    # 2. Exact splits: temporal, cold_unseen_artist (with exact test play counts!), and zero_play_cold_start
    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + i) for i, u in enumerate(users)]
    held_r6_set = make_zero_play_holdout(
        N, holdout_frac=0.20, seed=seed, track_artist_id=track_artist_id
    )
    held_r6_artists = {int(track_artist_id[i]) for i in held_r6_set if 0 <= i < N}
    held_r6_arr = np.array(sorted(held_r6_set), dtype=np.int32)

    folds = make_stratified_user_folds(users, n_folds=5, seed=seed)
    user_folds = np.zeros(U, dtype=np.int32)
    for fi, f_users in enumerate(folds):
        for ui in f_users:
            user_folds[ui] = fi

    t_tr_idxs, t_tr_ws, t_tr_recs = [], [], []
    t_ov_lists, t_nw_lists = [], []
    c_tr_idxs, c_tr_ws, c_tr_recs = [], [], []
    c_sa_lists, c_te_idxs, c_te_plays_list = [], [], []
    r6_tr_idxs, r6_tr_ws, r6_te_lists = [], [], []

    train_user_pop = np.zeros(N, dtype=np.int32)
    global_train_plays = np.zeros(N, dtype=np.int32)
    train_play_w = np.zeros(N, dtype=np.float32)

    for ui, u in enumerate(users):
        tsp = t_splits[ui]
        csp = c_splits[ui]
        ti, tw, tr = _pack_events(tsp.train_events)
        t_tr_idxs.append(ti)
        t_tr_ws.append(tw)
        t_tr_recs.append(tr)
        # Exclude cold-held artists before aggregating global popularity / IPS counts
        cold_safe_ev = [
            (ts, idx) for ts, idx in tsp.train_events
            if int(track_artist_id[int(idx)]) in csp.seen_artists
        ]
        cs_i, cs_w, _ = _pack_events(cold_safe_ev)
        if len(cs_i) > 0:
            train_user_pop[cs_i] += 1
            train_play_w[cs_i] += cs_w
        for _, idx in cold_safe_ev:
            global_train_plays[int(idx)] += 1
        t_ov_lists.append(np.array(sorted(tsp.overall_test_tracks), dtype=np.int32))
        t_nw_lists.append(np.array(sorted(tsp.new_test_tracks), dtype=np.int32))

        ci, cw, cr = _pack_events(csp.train_events)
        c_tr_idxs.append(ci)
        c_tr_ws.append(cw)
        c_tr_recs.append(cr)
        c_sa_lists.append(np.array(sorted(csp.seen_artists), dtype=np.int32))
        # Exact held-out unseen-artist play counts per user for sticky adoption (plays >= 3)!
        te_cnt = Counter(int(idx) for _, idx in u.listens if int(idx) in csp.test_tracks)
        te_sorted = sorted(te_cnt.keys())
        c_te_idxs.append(np.array(te_sorted, dtype=np.int32))
        c_te_plays_list.append(np.array([te_cnt[i] for i in te_sorted], dtype=np.int32))

        r6_te_set = sorted({idx for _, idx in u.listens if idx in held_r6_set})
        r6_te_arts = {int(track_artist_id[idx]) for idx in r6_te_set} | held_r6_artists
        # Strip both held R6 tracks AND any same-artist siblings so zero seen-artist CF/LOO leaks occur
        r6_tr_ev = [
            (ts, idx)
            for ts, idx in u.listens
            if idx not in held_r6_set and int(track_artist_id[idx]) not in r6_te_arts
        ]
        ri, rw, _ = _pack_events(r6_tr_ev)
        r6_tr_idxs.append(ri)
        r6_tr_ws.append(rw)
        r6_te_lists.append(np.array(r6_te_set, dtype=np.int32))

    pop_score = train_user_pop.astype(np.float32) + 0.01 * train_play_w
    long_tail_mask = pop_score <= float(np.median(pop_score))

    # 3. Cached reference scoreboards from results.json, results_p6b.json, results_p6c.json
    ref_scoreboards: dict = {}
    for key, fname in (("phase6", "results.json"), ("phase6b", "results_p6b.json"), ("phase6c", "results_p6c.json")):
        rp = bdir / fname
        if rp.exists():
            raw = json.loads(rp.read_text())
            ref_scoreboards[key] = {
                "models": raw.get("models", {}),
                "zero_play_cold_start": raw.get("zero_play_cold_start", {}),
            }

    # Build CSR arrays
    t_tr_ptr, t_tr_idx_f = _pack_csr(t_tr_idxs, np.int32)
    _, t_tr_w_f = _pack_csr(t_tr_ws, np.float32)
    _, t_tr_rec_f = _pack_csr(t_tr_recs, np.float32)
    t_ov_ptr, t_ov_idx_f = _pack_csr(t_ov_lists, np.int32)
    t_nw_ptr, t_nw_idx_f = _pack_csr(t_nw_lists, np.int32)

    c_tr_ptr, c_tr_idx_f = _pack_csr(c_tr_idxs, np.int32)
    _, c_tr_w_f = _pack_csr(c_tr_ws, np.float32)
    _, c_tr_rec_f = _pack_csr(c_tr_recs, np.float32)
    c_sa_ptr, c_sa_id_f = _pack_csr(c_sa_lists, np.int32)
    c_te_ptr, c_te_idx_f = _pack_csr(c_te_idxs, np.int32)
    _, c_te_plays_f = _pack_csr(c_te_plays_list, np.int32)

    r6_tr_ptr, r6_tr_idx_f = _pack_csr(r6_tr_idxs, np.int32)
    _, r6_tr_w_f = _pack_csr(r6_tr_ws, np.float32)
    r6_te_ptr, r6_te_idx_f = _pack_csr(r6_te_lists, np.int32)

    # Assemble in-memory pack first so we can compute true-discovery baseline scores cleanly
    meta_payload = {
        "user_genres": [u.genre_bucket for u in users],
        "reference_scoreboards": ref_scoreboards,
    }
    tmp_pack = FastEvalPack(
        N=N,
        U=U,
        mu_sharp=mu_sharp,
        mu_mid=mu_mid,
        mu_smooth=mu_smooth,
        omar_w=omar_w,
        stems_w=stems_w,
        dynamicity_v2=dynamicity_v2,
        dynamics=dynamics_mean,
        dynamics_w=dynamics_w,
        r_sharp=r_sharp,
        r_mid=r_mid,
        r_smooth=r_smooth,
        r_omar=r_omar,
        r_stems=r_stems,
        track_artist_id=track_artist_id.astype(np.int64),
        train_user_pop=train_user_pop.astype(np.int64),
        global_train_plays=global_train_plays.astype(np.int64),
        long_tail_mask=long_tail_mask,
        held_r6_indices=held_r6_arr.astype(np.int64),
        user_genres=[u.genre_bucket for u in users],
        user_folds=user_folds.astype(np.int64),
        t_train_items=[(a.astype(np.int64), w) for a, w in zip(t_tr_idxs, t_tr_ws)],
        t_train_rec=t_tr_recs,
        t_overall_test=[set(int(x) for x in a) for a in t_ov_lists],
        t_new_test=[set(int(x) for x in a) for a in t_nw_lists],
        t_train_set=[set(int(x) for x in a) for a in t_tr_idxs],
        c_train_items=[(a.astype(np.int64), w) for a, w in zip(c_tr_idxs, c_tr_ws)],
        c_train_rec=c_tr_recs,
        c_seen_artists=[set(int(x) for x in a) for a in c_sa_lists],
        c_test_tracks=[set(int(x) for x in a) for a in c_te_idxs],
        c_sticky_test_tracks=[
            {int(x) for x, pl in zip(a, pl_a) if int(pl) >= 3}
            for a, pl_a in zip(c_te_idxs, c_te_plays_list)
        ],
        r6_train_items=[(a.astype(np.int64), w) for a, w in zip(r6_tr_idxs, r6_tr_ws)],
        r6_test_tracks=[set(int(x) for x in a) for a in r6_te_lists],
        reference_scoreboards=ref_scoreboards,
    )

    if compute_true_discovery_baselines:
        log.info("computing true-discovery baselines (sticky plays>=3 & IPS cold NDCG@20)...")
        ref_scoreboards["true_discovery_baselines"] = _compute_cached_true_discovery_baselines(
            bdir, tmp_pack, data, c_splits, seed=seed
        )
        meta_payload["reference_scoreboards"] = ref_scoreboards

    meta_bytes = np.frombuffer(json.dumps(meta_payload).encode("utf-8"), dtype=np.uint8)

    # Atomic write using fp16 dense views (~32-35 MB total, instant <0.5s load!)
    tmp_p = out_p.with_name(f".tmp_{out_p.name}")
    np.savez_compressed(
        tmp_p,
        mu_sharp=mu_sharp.astype(np.float16),
        mu_mid=mu_mid.astype(np.float16),
        mu_smooth=mu_smooth.astype(np.float16),
        omar_w=omar_w.astype(np.float16),
        stems_w=stems_w.astype(np.float16),
        dynamicity_v2=dynamicity_v2.astype(np.float16),
        dynamics=dynamics_mean.astype(np.float16),
        dynamics_w=dynamics_w.astype(np.float16),
        r_sharp=r_sharp.astype(np.float32),
        r_mid=r_mid.astype(np.float32),
        r_smooth=r_smooth.astype(np.float32),
        r_omar=r_omar.astype(np.float32),
        r_stems=r_stems.astype(np.float32),
        track_artist_id=track_artist_id.astype(np.int32),
        train_user_pop=train_user_pop,
        global_train_plays=global_train_plays,
        long_tail_mask=long_tail_mask,
        held_r6_indices=held_r6_arr,
        user_folds=user_folds,
        t_tr_ptr=t_tr_ptr,
        t_tr_idx=t_tr_idx_f,
        t_tr_w=t_tr_w_f,
        t_tr_rec=t_tr_rec_f,
        t_ov_ptr=t_ov_ptr,
        t_ov_idx=t_ov_idx_f,
        t_nw_ptr=t_nw_ptr,
        t_nw_idx=t_nw_idx_f,
        c_tr_ptr=c_tr_ptr,
        c_tr_idx=c_tr_idx_f,
        c_tr_w=c_tr_w_f,
        c_tr_rec=c_tr_rec_f,
        c_sa_ptr=c_sa_ptr,
        c_sa_id=c_sa_id_f,
        c_te_ptr=c_te_ptr,
        c_te_idx=c_te_idx_f,
        c_te_plays=c_te_plays_f,
        r6_tr_ptr=r6_tr_ptr,
        r6_tr_idx=r6_tr_idx_f,
        r6_tr_w=r6_tr_w_f,
        r6_te_ptr=r6_te_ptr,
        r6_te_idx=r6_te_idx_f,
        meta_json=meta_bytes,
    )
    os.replace(tmp_p, out_p)
    size_mb = out_p.stat().st_size / (1024.0 ** 2)
    log.info("built %s (%.1f MB) in %.1fs", out_p, size_mb, time.time() - t0)
    return out_p


def format_true_discovery_table(baselines: dict[str, dict]) -> str:
    """Format compact markdown scoreboard of true-discovery baselines."""
    lines = [
        "| Model | Cold NDCG@20 | Cold AUC | Sticky (>=3) NDCG@20 | Sticky (>=3) AUC | IPS Cold NDCG@20 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ranked = sorted(baselines.items(), key=lambda kv: kv[1].get("ips_cold_ndcg@20", 0.0), reverse=True)
    for name, m in ranked:
        lines.append(
            f"| `{name}` | {m['cold_ndcg@20']:.4f} | {m['cold_roc_auc']:.4f} | "
            f"{m['sticky_p3_ndcg@20']:.4f} | {m['sticky_p3_roc_auc']:.4f} | {m['ips_cold_ndcg@20']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Fast local 258-user discovery pack & evaluator")
    ap.add_argument("--bench-dir", default="/home/q/Development/Projects/music-discovery/data/bench_p6")
    ap.add_argument("--pack", default=None, help="Path to fast_pack.npz (default: <bench-dir>/fast_pack.npz)")
    ap.add_argument("--build", action="store_true", help="Build/rebuild fast_pack.npz")
    ap.add_argument(
        "--scorer",
        default="head_a_audio",
        choices=("whitened_mulan_centroid", "head_a_audio", "head_a_audio_dyn", "unified_v3_audio"),
        help="Built-in candidate scorer to benchmark",
    )
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    bdir = Path(args.bench_dir)
    pack_p = Path(args.pack) if args.pack else (bdir / "fast_pack.npz")
    if args.build or not pack_p.exists():
        build_fast_pack(bdir, pack_p, seed=args.seed)

    t_load = time.time()
    pack = load_fast_pack(pack_p)
    load_s = time.time() - t_load
    res = evaluate_candidate_scorer(pack, args.scorer, seed=args.seed)
    size_mb = pack_p.stat().st_size / (1024.0 ** 2)

    print(f"fast_pack={pack_p} ({size_mb:.1f} MB) loaded in {load_s:.2f}s | U={pack.U} N={pack.N}")
    print(f"scorer={args.scorer} scored in {res['score_seconds']:.2f}s, eval in {res['eval_seconds']:.2f}s (total {res['total_seconds']:.2f}s)")
    print(f"  overall_chrono NDCG@20   = {res['overall_chrono']['ndcg@20']['mean']:.4f}")
    print(f"  chrono_new NDCG@20       = {res['chrono_new']['ndcg@20']['mean']:.4f}")
    print(f"  cold_unseen NDCG@20/AUC  = {res['cold_unseen_artist']['ndcg@20']['mean']:.4f} / {res['cold_unseen_artist']['roc_auc']['mean']:.4f}")
    print(
        f"  sticky (>=3) NDCG@20/AUC = {res['cold_sticky_adoption_p3']['ndcg@20']['mean']:.4f} / "
        f"{res['cold_sticky_adoption_p3']['roc_auc']['mean']:.4f} (n={res['cold_sticky_adoption_p3']['n_users']})"
    )
    print(f"  IPS cold NDCG@20         = {res['cold_ips_debiased']['ips_ndcg@20']['mean']:.4f}")
    print(f"  zero_play R6 NDCG@20/AUC = {res['zero_play_cold_start']['ndcg@20']['mean']:.4f} / {res['zero_play_cold_start']['roc_auc']['mean']:.4f}")
    if "diversity" in res:
        print(
            f"  diversity (new)          = unique_artists@20={res['diversity']['unique_artists@20']['mean']:.2f}, "
            f"ILD@20={res['diversity']['ild@20']['mean']:.4f}"
        )
    if "cold_diversity" in res:
        print(
            f"  diversity (cold)         = unique_artists@20={res['cold_diversity']['unique_artists@20']['mean']:.2f}, "
            f"ILD@20={res['cold_diversity']['ild@20']['mean']:.4f}"
        )
    td = pack.reference_scoreboards.get("true_discovery_baselines")
    if td:
        print("\nTrue-Discovery Baselines (cached in fast_pack.npz):")
        print(format_true_discovery_table(td))


if __name__ == "__main__":
    main()
