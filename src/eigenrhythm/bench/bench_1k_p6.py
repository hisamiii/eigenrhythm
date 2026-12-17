"""1,000-User Zero-Leakage Stress Test & Deep Failure-Mode Dissection on `bench_p6` (10,247 Tracks).

Evaluates the full Phase 6f + CLAP2-L stack vs baselines (`Popularity`, `EASE^R`,
`Hybrid Audio-EASE^R`, `Pure Audio`, `Phase 6e`, `YTM Radio`, `Tidal v2`, `Deezer Radio`)
on 1,000 stratified held-out ListenBrainz users (`>= 25` tracks, `>= 12` unique artists) drawn
from `external_lb_100k.npz` (strictly disjoint from the original 939 corpus users).

CRITICAL ZERO-LEAKAGE PROTOCOL:
  1. All 1,000 held-out eval users are stripped from `external_lb_100k.npz` BEFORE refitting:
       - `Propensity-Weighted RDLAE` & `EASE^R` (40,956 train users)
       - `AttentiveStatsCFProjector` (`MuQ-MuLan + CLAP2-L + MERT-v1-330M + OMAR-RQ + 4-stems`)
       - `Phase 6e` `EASE^R`-precision `AttentiveStatsCFProjector`
       - `LedoitWolf EB-Ridge` taste precision matrices
       - `ListNetRerankerMLP` (`1-track` and `+artist`)
       - `Popularity` and `Hybrid Audio-EASE^R`
  2. Strict Regime 6 (`2,049` held-out 0-play tracks) additionally strips ALL 2,049 tracks BEFORE
     refitting every CF matrix, projector, precision matrix, and reranker.
  3. Existing `results_p6*.json`, `fast_pack_p6*.npz`, and `api_cache/*` are strictly READ-ONLY.
     New outputs go exclusively to `results_1k_p6.json`, `bench_1k_cache/`, and repo docs/charts.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse
from scipy.stats import spearmanr

from eigenrhythm.bench.api_cache import map_deezer_scores
from eigenrhythm.bench.corpus import DZ_BASE, PoliteClient
from eigenrhythm.bench.eval_p6b import rank_subset_tiebreak
from eigenrhythm.bench.eval_suite import (
    average_precision_from_sorted_desc,
    bootstrap_ci,
    fit_catalog_taste_clusters,
    rank_metrics_from_top,
    roc_auc_from_sorted_desc,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_ease_cf_pairs_and_svd,
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    canonicalize_entity_artist_ids,
    compute_top_k_diversity,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_apis import (
    DEFAULT_TIDAL_ENV,
    CatalogMatcher,
    TidalV2Client,
    _extract_ytm_radio_entry,
    _score_ytm_candidate,
    load_tidal_credentials,
    map_tidal_scores,
    map_ytm_plus_related_scores,
    map_ytm_scores,
)
from eigenrhythm.bench.frontier_models import (
    HybridAudioEASER,
    HybridAudioEASERConfig,
    pca_whiten_embeddings,
)
from eigenrhythm.bench.phase6e import build_multiteacher_audio_views
from eigenrhythm.bench.phase6f_probes import (
    _train_reranker_pair_ext,
    build_clap2_extra_rerank_features,
    whiten_clap2_views,
)
from eigenrhythm.device import configure_cpu_threads
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.reranker_v1 import (
    build_top_k_rerank_features,
    fast_ridge_weights_for_view,
    predict_listnet_reranker,
    splice_top_k_scores,
)
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    train_attentive_stats_cf_projector,
    tune_artist_coherence_beta_internal,
)
from eigenrhythm.textnorm import norm_artist, version_tokens

log = logging.getLogger(__name__)

MACRO_GENRES: tuple[str, ...] = (
    "electronic",
    "hiphop_rnb",
    "jazz_classical_world",
    "metal_punk",
    "pop",
    "rock_indie",
)

# Catppuccin Mocha palette for dark-mode failure audit chart
MOCHA = {
    "base": "#1e1e2e",
    "mantle": "#181825",
    "crust": "#11111b",
    "surface0": "#313244",
    "surface1": "#45475a",
    "surface2": "#585b70",
    "overlay0": "#6c7086",
    "overlay1": "#7f849c",
    "subtext0": "#a6adc8",
    "subtext1": "#bac2de",
    "text": "#cdd6f4",
    "blue": "#89b4fa",
    "sapphire": "#74c7ec",
    "sky": "#89dceb",
    "teal": "#94e2d5",
    "green": "#a6e3a1",
    "yellow": "#f9e2af",
    "peach": "#fab387",
    "maroon": "#eba0ac",
    "red": "#f38ba8",
    "mauve": "#cba6f7",
    "pink": "#f5c2e7",
}


# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage 1,000-User Stratified Split & Filtered Train Matrix
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def sample_stratified_1k_users(
    ext_npz_path: str | Path,
    held_r6_indices: np.ndarray,
    *,
    n_light: int = 334,
    n_medium: int = 333,
    n_heavy_mid: int = 167,
    n_heavy_super: int = 166,
    min_tracks: int = 25,
    min_artists: int = 12,
    seed: int = 2026,
    track_artist_id_override: np.ndarray | None = None,
) -> tuple[list[dict], np.ndarray, dict]:
    """Sample 1,000 stratified held-out users from `external_lb_100k.npz` with 80/20 unseen-artist & R6 splits.

    Activity buckets:
      - `light_25_40`:  25 <= tracks <= 40   (334 users)
      - `med_41_90`:    41 <= tracks <= 90   (333 users)
      - `heavy_91_200`: 91 <= tracks <= 200  (167 users)
      - `heavy_201p`:   tracks >= 201        (166 users)
    Total = 1,000 users (334 light, 333 medium, 333 heavy).
    """
    with np.load(ext_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        # Keep user eligibility & rng.permutation strictly keyed on raw track_artist_id so the
        # 1,000 eval_orig_ids stay 100% aligned with frozen p6 caches & Wave-3 blocklists even
        # when canonical entity artist IDs are supplied post-sampling.
        raw_arts = (
            np.asarray(d["raw_track_artist_id"], dtype=np.int64)
            if "raw_track_artist_id" in d.files
            else np.asarray(d["track_artist_id"], dtype=np.int64)
        )
        arts = (
            np.asarray(track_artist_id_override, dtype=np.int64)
            if track_artist_id_override is not None
            else np.asarray(d["track_artist_id"], dtype=np.int64)
        )
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))

    held_r6_set = {int(x) for x in held_r6_indices}
    held_r6_artists = {int(arts[x]) for x in held_r6_set if 0 <= x < len(arts)}
    U_ext = len(t_ptr) - 1
    rng = np.random.default_rng(seed)

    buckets: dict[str, list[int]] = {
        "light_25_40": [],
        "med_41_90": [],
        "heavy_91_200": [],
        "heavy_201p": [],
    }
    for u in range(U_ext):
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        L = p1 - p0
        if L < min_tracks:
            continue
        idxs = t_idx[p0:p1]
        uniq_a_raw = np.unique(raw_arts[idxs])
        if len(uniq_a_raw) < min_artists:
            continue
        if L <= 40:
            buckets["light_25_40"].append(u)
        elif L <= 90:
            buckets["med_41_90"].append(u)
        elif L <= 200:
            buckets["heavy_91_200"].append(u)
        else:
            buckets["heavy_201p"].append(u)

    targets = [
        ("light_25_40", n_light),
        ("med_41_90", n_medium),
        ("heavy_91_200", n_heavy_mid),
        ("heavy_201p", n_heavy_super),
    ]

    eval_users: list[dict] = []
    chosen_orig_ids: list[int] = []

    for bname, want_n in targets:
        cand = np.asarray(buckets[bname], dtype=np.int64)
        if len(cand) < want_n:
            raise ValueError(f"Bucket {bname} only has {len(cand)} eligible users (< {want_n})")
        perm = rng.permutation(cand)
        picked = 0
        for u in perm:
            u_int = int(u)
            p0, p1 = int(t_ptr[u_int]), int(t_ptr[u_int + 1])
            idxs = t_idx[p0:p1].astype(np.int64)
            cnts = t_cnt[p0:p1].astype(np.float32)
            u_raw_arts = raw_arts[idxs]
            uniq_raw_a = np.unique(u_raw_arts)

            # Deterministic 80/20 unseen-artist split keyed on raw artist IDs so user selection
            # and c_train_items stay 100% invariant to post-sampling artist canonicalization.
            u_rng = np.random.default_rng(42 + len(eval_users))
            n_hold = max(2, round(0.20 * len(uniq_raw_a)))
            n_hold = min(n_hold, len(uniq_raw_a) - 3)
            hold_raw_a = {int(a) for a in u_rng.choice(uniq_raw_a, size=n_hold, replace=False)}
            is_hold_raw = np.array([int(a) in hold_raw_a for a in u_raw_arts], dtype=bool)
            if int(is_hold_raw.sum()) < 2 or int((~is_hold_raw).sum()) < 10:
                continue

            c_tr_idx = idxs[~is_hold_raw]
            c_tr_cnt = cnts[~is_hold_raw]
            c_tr_w = np.log1p(c_tr_cnt).astype(np.float32)

            # Apply canonicalized artist IDs strictly POST-SAMPLING for unseen-artist disjointness
            # (drop any held track whose canonical artist also appears in c_train_items).
            seen_a = {int(a) for a in arts[c_tr_idx]}
            is_hold = is_hold_raw & np.array([int(arts[t]) not in seen_a for t in idxs], dtype=bool)
            c_te_idx = idxs[is_hold]
            c_te_cnt = cnts[is_hold]
            hold_a = {int(a) for a in arts[c_te_idx]}
            uniq_a = np.unique(arts[idxs])
            assert seen_a.isdisjoint(hold_a), "cold unseen-artist leakage detected!"

            # Strict Regime 6 0-play holdout split: strip held R6 tracks AND all seen-artist siblings!
            in_r6 = np.array([int(t) in held_r6_set for t in idxs], dtype=bool)
            r6_te_set = {int(t) for t in idxs[in_r6]}
            r6_te_arts = {int(arts[t]) for t in r6_te_set} | held_r6_artists
            in_r6_or_sibling = in_r6 | np.array([int(arts[t]) in r6_te_arts for t in idxs], dtype=bool)
            r6_tr_idx = idxs[~in_r6_or_sibling]
            r6_tr_w = np.log1p(cnts[~in_r6_or_sibling]).astype(np.float32)

            eval_users.append({
                "eval_uid": len(eval_users),
                "orig_ext_uid": u_int,
                "activity_bucket": bname,
                "n_total_tracks": len(idxs),
                "n_total_artists": len(uniq_a),
                "total_plays": float(cnts.sum()),
                "c_train_items": (c_tr_idx, c_tr_w),
                "c_train_counts": c_tr_cnt,
                "c_seen_artists": seen_a,
                "c_held_artists": hold_a,
                "c_test_tracks": {int(t) for t in c_te_idx},
                "c_test_plays": {int(t): float(c) for t, c in zip(c_te_idx, c_te_cnt)},
                "c_sticky_test_tracks": {int(t) for t, c in zip(c_te_idx, c_te_cnt) if float(c) >= 3.0},
                "r6_train_items": (r6_tr_idx, r6_tr_w),
                "r6_test_tracks": r6_te_set,
            })
            chosen_orig_ids.append(u_int)
            picked += 1
            if picked >= want_n:
                break
        if picked < want_n:
            raise RuntimeError(f"Could only sample {picked}/{want_n} valid splits for bucket {bname}")

    eval_ids_arr = np.asarray(chosen_orig_ids, dtype=np.int64)
    assert len(eval_ids_arr) == len(set(eval_ids_arr.tolist())), "duplicate eval user sampled!"
    summary = {
        "n_total_ext_track_users": int(U_ext),
        "excluded_corpus_users_upstream": int(meta.get("excluded_corpus_users", 0)),
        "eligible_pool_counts": {k: len(v) for k, v in buckets.items()},
        "sampled_counts": {k: sum(1 for u in eval_users if u["activity_bucket"] == k) for k in buckets},
        "n_eval_users": len(eval_users),
        "n_with_sticky_p3": sum(1 for u in eval_users if len(u["c_sticky_test_tracks"]) > 0),
        "n_with_r6_targets": sum(1 for u in eval_users if len(u["r6_test_tracks"]) > 0),
    }
    return eval_users, eval_ids_arr, summary


def write_filtered_external_train_npz(
    ext_npz_path: str | Path,
    eval_orig_ids: np.ndarray,
    out_npz_path: str | Path,
    *,
    track_artist_id_override: np.ndarray | None = None,
) -> dict:
    """Strip ALL `eval_orig_ids` rows AND bit-identical mirror accounts from `external_lb_100k.npz`."""
    import hashlib

    with np.load(ext_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        raw_arts = (
            np.asarray(d["raw_track_artist_id"], dtype=np.int64)
            if "raw_track_artist_id" in d.files
            else np.asarray(d["track_artist_id"], dtype=np.int64)
        )
        arts = (
            np.asarray(track_artist_id_override, dtype=np.int64)
            if track_artist_id_override is not None
            else np.asarray(d["track_artist_id"], dtype=np.int64)
        )
        orig_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))

    U_ext = len(t_ptr) - 1
    eval_set = {int(x) for x in eval_orig_ids}

    def _user_fingerprint(u: int) -> bytes:
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        if p1 <= p0:
            return b""
        idx_u = t_idx[p0:p1]
        cnt_u = t_cnt[p0:p1]
        order = np.argsort(idx_u, kind="mergesort")
        h = hashlib.blake2b(digest_size=16)
        h.update(np.ascontiguousarray(idx_u[order], dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(cnt_u[order], dtype=np.int32).tobytes())
        return h.digest()

    eval_fps = {fp for u in eval_set if (fp := _user_fingerprint(u))}

    keep_mask = np.ones(U_ext, dtype=bool)
    keep_mask[list(eval_set)] = False
    mirror_ids: list[int] = []
    for u in range(U_ext):
        if not keep_mask[u]:
            continue
        fp = _user_fingerprint(u)
        if fp and fp in eval_fps:
            keep_mask[u] = False
            mirror_ids.append(u)
    train_orig_ids = np.where(keep_mask)[0].astype(np.int64)

    # Hard zero-leakage assertion
    assert set(train_orig_ids.tolist()).isdisjoint(eval_set), "LEAKAGE: eval user present in train_orig_ids!"
    assert len(train_orig_ids) + len(eval_set) + len(mirror_ids) == U_ext, "User partition mismatch!"

    # Build filtered CSR arrays cleanly
    new_ptrs = np.zeros(len(train_orig_ids) + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    cnt_chunks: list[np.ndarray] = []
    for i, u in enumerate(train_orig_ids):
        p0, p1 = int(t_ptr[u]), int(t_ptr[u + 1])
        idx_chunks.append(t_idx[p0:p1])
        cnt_chunks.append(t_cnt[p0:p1])
        new_ptrs[i + 1] = new_ptrs[i] + (p1 - p0)

    new_idx = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32)
    new_cnt = np.concatenate(cnt_chunks) if cnt_chunks else np.zeros(0, dtype=np.int32)

    N = len(arts)
    train_user_pop = np.zeros(N, dtype=np.int64)
    train_play_sum = np.zeros(N, dtype=np.float64)
    np.add.at(train_user_pop, new_idx, 1)
    np.add.at(train_play_sum, new_idx, new_cnt.astype(np.float64))

    meta = {
        "source_ext_npz": str(Path(ext_npz_path).name),
        "excluded_corpus_users": int(orig_meta.get("excluded_corpus_users", 0)),
        "excluded_eval_1k_users": len(eval_set),
        "excluded_mirror_accounts": len(mirror_ids),
        "n_train_track_users": len(train_orig_ids),
        "n_train_interactions": len(new_idx),
        "zero_overlap_verified": True,
    }

    out_p = Path(out_npz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".tmp_{out_p.name}")
    np.savez_compressed(
        tmp_p,
        t_ptr=new_ptrs,
        t_idx=new_idx,
        t_cnt=new_cnt,
        track_artist_id=arts.astype(np.int32),
        raw_track_artist_id=raw_arts.astype(np.int32),
        train_orig_ids=train_orig_ids,
        eval_orig_ids=np.asarray(sorted(eval_set), dtype=np.int64),
        train_user_pop=train_user_pop,
        train_play_sum=train_play_sum,
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    os.replace(tmp_p, out_p)
    return {
        **meta,
        "train_user_pop": train_user_pop,
        "train_play_sum": train_play_sum,
    }


_PROJECTOR_CACHE_KEYS: tuple[str, ...] = (
    "cf_c2_main_s",
    "cf_c2_main_m",
    "cf_c2_r6_s",
    "cf_c2_r6_m",
    "cf_p6e_main_s",
    "cf_p6e_main_m",
    "cf_p6e_r6_s",
    "cf_p6e_r6_m",
)


def compute_projector_cache_fingerprint(
    eval_orig_ids: np.ndarray,
    val_user_ids: np.ndarray,
    arts: np.ndarray,
    held_r6_indices: np.ndarray,
) -> str:
    """Deterministic SHA-256 fingerprint binding cached CF projectors to split IDs & canonical artist IDs."""
    import hashlib

    h = hashlib.sha256()
    for name, arr in (
        ("eval_orig_ids", np.sort(np.asarray(eval_orig_ids, dtype=np.int64))),
        ("val_user_ids", np.sort(np.asarray(val_user_ids, dtype=np.int64))),
        ("arts", np.asarray(arts, dtype=np.int64)),
        ("held_r6", np.sort(np.asarray(held_r6_indices, dtype=np.int64))),
    ):
        h.update(name.encode("utf-8"))
        h.update(np.ascontiguousarray(arr, dtype=np.int64).tobytes())
    return h.hexdigest()


def load_validated_projector_cache(
    proj_cache_p: str | Path,
    *,
    expected_fp: str,
    expected_eval_orig_ids: np.ndarray,
    expected_val_user_ids: np.ndarray,
) -> dict[str, np.ndarray] | None:
    """Load `projectors_1k_val_disjoint.npz` ONLY if its split/artist fingerprint & orig IDs match exactly."""
    p = Path(proj_cache_p)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as d:
        if any(k not in d.files for k in _PROJECTOR_CACHE_KEYS):
            log.warning("Projector cache %s missing required arrays; refitting", p.name)
            return None
        if "split_artist_fp" not in d.files or "eval_orig_ids" not in d.files or "val_user_ids" not in d.files:
            log.warning("Projector cache %s lacks split_artist_fp/orig_ids provenance; refitting", p.name)
            return None
        got_fp = bytes(np.asarray(d["split_artist_fp"], dtype=np.uint8).tobytes()).decode("utf-8", errors="ignore")
        if got_fp != expected_fp:
            log.warning(
                "Projector cache %s fingerprint mismatch (cached=%s != expected=%s); refitting",
                p.name,
                got_fp[:12],
                expected_fp[:12],
            )
            return None
        if not np.array_equal(
            np.sort(np.asarray(d["eval_orig_ids"], dtype=np.int64)),
            np.sort(np.asarray(expected_eval_orig_ids, dtype=np.int64)),
        ):
            log.warning("Projector cache %s eval_orig_ids mismatch; refitting", p.name)
            return None
        if not np.array_equal(
            np.sort(np.asarray(d["val_user_ids"], dtype=np.int64)),
            np.sort(np.asarray(expected_val_user_ids, dtype=np.int64)),
        ):
            log.warning("Projector cache %s val_user_ids mismatch; refitting", p.name)
            return None
        return {k: np.asarray(d[k], dtype=np.float32) for k in _PROJECTOR_CACHE_KEYS}


def load_catalog_meta_and_genres(bench_dir: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Load catalog metadata + IDF-normalized 6-macro-genre soft profiles strictly from corpus.sqlite."""
    v2_dir = bench_dir / "embeddings_v2"
    keys = json.loads((v2_dir / "keys.json").read_text())
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    N = len(keys)

    db_uri = f"file:{(bench_dir / 'corpus.sqlite').resolve()}?mode=ro"
    con = sqlite3.connect(db_uri, uri=True)
    con.row_factory = sqlite3.Row

    cat_meta: list[dict] = [None] * N  # type: ignore[list-item]
    for r in con.execute("SELECT * FROM catalog_tracks WHERE chunk_status='ok'"):
        idx = tid_to_idx.get(int(r["track_id"]))
        if idx is not None:
            cat_meta[idx] = dict(r)
    assert all(m is not None for m in cat_meta), "catalog metadata mismatch with keys.json"

    g_to_id = {g: i for i, g in enumerate(MACRO_GENRES)}
    user_g: dict[str, int] = {}
    genre_user_totals = np.zeros(len(MACRO_GENRES), dtype=np.float64)
    for r in con.execute("SELECT user_name, genre_bucket FROM users"):
        gb = r["genre_bucket"]
        if gb in g_to_id:
            gid = g_to_id[gb]
            user_g[r["user_name"]] = gid
            genre_user_totals[gid] += 1.0

    # Count distinct corpus users per (track, genre) so heavy replayers don't skew genre labels
    raw_votes = np.zeros((N, len(MACRO_GENRES)), dtype=np.float64)
    for r in con.execute("SELECT DISTINCT user_name, track_id FROM user_listens"):
        idx = tid_to_idx.get(int(r["track_id"]))
        gid = user_g.get(r["user_name"])
        if idx is not None and gid is not None:
            raw_votes[idx, gid] += 1.0
    con.close()

    # Normalize by corpus genre user count (removes uneven corpus sampling across the 6 buckets)
    inv_prior = 1.0 / np.maximum(genre_user_totals, 1.0)
    adj_votes = raw_votes * inv_prior[None, :]
    row_sum = adj_votes.sum(axis=1, keepdims=True)
    track_genre_probs = np.where(
        row_sum > 0,
        adj_votes / np.maximum(row_sum, 1e-12),
        1.0 / len(MACRO_GENRES),
    ).astype(np.float32)
    track_dom_genre = np.argmax(track_genre_probs, axis=1).astype(np.int64)
    return cat_meta, track_genre_probs, track_dom_genre


# ---------------------------------------------------------------------------
# 2. Exact Full Metric Suite (NDCG, ROC-AUC, PR-AUC, MRR, Hit@K, Recall@K,
#    Sticky, IPS, Long-Tail, R6, Diversity, Calibration KL, Coverage, Gini)
# ---------------------------------------------------------------------------


def average_precision_exact(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """Exact PR-AUC (Average Precision) handling ties analytically (matches sklearn to <=1e-12)."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.size > 0 and not np.all(np.isfinite(sc)):
        raise ValueError("average_precision_exact received non-finite scores (NaN/Inf)")
    pm = np.asarray(pos_mask, dtype=bool)
    n_pos = int(pm.sum())
    if n_pos == 0 or n_pos == len(pm):
        return 0.0
    order = np.argsort(-sc, kind="quicksort")
    return average_precision_from_sorted_desc(sc[order], pm[order])


def gini_coefficient(counts: np.ndarray) -> float:
    """Exact Gini coefficient over non-negative track recommendation counts (0=uniform, 1=max)."""
    x = np.asarray(counts, dtype=np.float64)
    if x.size == 0 or float(x.sum()) <= 0.0:
        return 0.0
    x_sorted = np.sort(np.maximum(x, 0.0))
    n = x_sorted.size
    cum = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(cum * x_sorted)) / (n * np.sum(x_sorted)) - (n + 1.0) / n)


def _calibration_kl(p_user: np.ndarray, q_rec: np.ndarray, alpha: float = 0.01) -> float:
    p = np.asarray(p_user, dtype=np.float64)
    q = np.asarray(q_rec, dtype=np.float64)
    q_tilde = (1.0 - alpha) * q + alpha * p
    m = p > 1e-12
    if not m.any():
        return 0.0
    return float(np.sum(p[m] * np.log(p[m] / np.maximum(q_tilde[m], 1e-12))))


def evaluate_model_1k(
    eval_users: list[dict],
    cold_scores: np.ndarray,
    r6_scores: np.ndarray | None,
    *,
    track_artist_id: np.ndarray,
    neutral_emb: np.ndarray,
    train_user_pop: np.ndarray,
    train_play_sum: np.ndarray,
    n_train_users: int,
    long_tail_mask: np.ndarray,
    held_r6_indices: np.ndarray,
    cluster_ids: np.ndarray,
    user_cluster_dists: list[np.ndarray],
    track_genre_probs: np.ndarray,
    user_genre_dists: list[np.ndarray],
    max_per_artist: int | None = None,
    tiebreak_zeros: bool = False,
    subset_indices: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 7,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Compute the full 1,000-user metric suite + 95% bootstrap CIs + per-user arrays."""
    N = len(track_artist_id)
    arts = track_artist_id
    u_indices = np.arange(len(eval_users), dtype=np.int64) if subset_indices is None else np.asarray(subset_indices, dtype=np.int64)
    M_u = len(u_indices)

    # Per-user arrays aligned to `u_indices`
    pu: dict[str, np.ndarray] = {
        "ndcg@20": np.zeros(M_u, dtype=np.float64),
        "roc_auc": np.zeros(M_u, dtype=np.float64),
        "pr_auc": np.zeros(M_u, dtype=np.float64),
        "mrr": np.zeros(M_u, dtype=np.float64),
        "hit@5": np.zeros(M_u, dtype=np.float64),
        "hit@10": np.zeros(M_u, dtype=np.float64),
        "hit@20": np.zeros(M_u, dtype=np.float64),
        "recall@20": np.zeros(M_u, dtype=np.float64),
        "recall@50": np.zeros(M_u, dtype=np.float64),
        "recall@100": np.zeros(M_u, dtype=np.float64),
        "ips_cold_ndcg@20": np.zeros(M_u, dtype=np.float64),
        "unique_artists@20": np.zeros(M_u, dtype=np.float64),
        "ild@20": np.zeros(M_u, dtype=np.float64),
        "novelty@20": np.zeros(M_u, dtype=np.float64),
        "genre_kl@20": np.zeros(M_u, dtype=np.float64),
        "cluster_kl@20": np.zeros(M_u, dtype=np.float64),
        "sticky_ndcg@20": np.full(M_u, np.nan, dtype=np.float64),
        "sticky_roc_auc": np.full(M_u, np.nan, dtype=np.float64),
        "sticky_pr_auc": np.full(M_u, np.nan, dtype=np.float64),
        "long_tail_ndcg@20": np.full(M_u, np.nan, dtype=np.float64),
        "r6_ndcg@20": np.full(M_u, np.nan, dtype=np.float64),
        "r6_roc_auc": np.full(M_u, np.nan, dtype=np.float64),
        "r6_pr_auc": np.full(M_u, np.nan, dtype=np.float64),
        "r6_recall@50": np.full(M_u, np.nan, dtype=np.float64),
    }

    top20_counts = np.zeros(N, dtype=np.int64)
    n_clusters = int(cluster_ids.max()) + 1
    has_neg_art = bool(N > 0 and int(arts.min()) < 0)
    n_art_max = max(int(arts.max()), 0) + 1 if N > 0 else 0
    seen_art_mask = np.zeros(n_art_max, dtype=bool)
    pos_full = np.zeros(N, dtype=bool)
    st_full = np.zeros(N, dtype=bool)
    r6_full = np.zeros(N, dtype=bool)
    neg_log2_pop = -np.log2((train_user_pop.astype(np.float64) + 1.0) / (float(n_train_users) + 1.0))

    for pos_i, ui in enumerate(u_indices):
        ui_int = int(ui)
        u = eval_users[ui_int]
        tgts = u["c_test_tracks"]
        sc = cold_scores[ui_int]
        seen_arr = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
        if len(seen_arr) > 0:
            if has_neg_art:
                cand = np.flatnonzero(~np.isin(arts, seen_arr))
            else:
                valid_seen = seen_arr[(seen_arr >= 0) & (seen_arr < n_art_max)]
                if len(valid_seen) > 0:
                    seen_art_mask[valid_seen] = True
                    cand = np.flatnonzero(~seen_art_mask[arts])
                    seen_art_mask[valid_seen] = False
                else:
                    cand = np.arange(N, dtype=np.int64)
        else:
            cand = np.arange(N, dtype=np.int64)

        if max_per_artist is not None and max_per_artist > 0:
            top100 = fast_rank_subset_artist_capped(
                sc,
                cand,
                arts,
                top_k=100,
                max_per_artist=max_per_artist,
                tiebreak_zeros=tiebreak_zeros,
                seed=seed + ui_int * 31,
            )
        elif tiebreak_zeros:
            top100 = rank_subset_tiebreak(sc, cand, top_k=100, seed=seed + ui_int * 31)
        else:
            top100 = fast_rank_subset(sc, cand, top_k=100)

        top20 = top100[:20]
        np.add.at(top20_counts, top20, 1)

        rm = rank_metrics_from_top(top100, tgts, k_ndcg=20, k_rec=50)
        tgt_arr = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
        pos_full[tgt_arr] = True
        pos_m = pos_full[cand]
        pos_full[tgt_arr] = False

        # Single descending sort of `cand_sc` shared across cold ROC/PR-AUC & sticky ROC/PR-AUC!
        cand_sc = np.asarray(sc[cand], dtype=np.float64)
        if cand_sc.size > 0 and not np.all(np.isfinite(cand_sc)):
            raise ValueError(f"evaluate_model_1k received non-finite cold_scores for user {ui_int}")
        ord_c = np.argsort(-cand_sc, kind="quicksort")
        s_desc = cand_sc[ord_c]
        dist_c = np.flatnonzero(s_desc[1:] != s_desc[:-1])
        pos_sorted = pos_m[ord_c]

        pu["ndcg@20"][pos_i] = rm["ndcg"]
        pu["mrr"][pos_i] = rm["mrr"]
        pu["roc_auc"][pos_i] = roc_auc_from_sorted_desc(s_desc, pos_sorted, distinct_desc=dist_c)
        pu["pr_auc"][pos_i] = average_precision_from_sorted_desc(s_desc, pos_sorted, distinct_desc=dist_c)
        pu["hit@5"][pos_i] = 1.0 if any(int(x) in tgts for x in top100[:5]) else 0.0
        pu["hit@10"][pos_i] = 1.0 if any(int(x) in tgts for x in top100[:10]) else 0.0
        pu["hit@20"][pos_i] = 1.0 if any(int(x) in tgts for x in top20) else 0.0
        pu["recall@20"][pos_i] = sum(1 for x in top20 if int(x) in tgts) / len(tgts)
        pu["recall@50"][pos_i] = rm["recall"]
        pu["recall@100"][pos_i] = sum(1 for x in top100 if int(x) in tgts) / len(tgts)

        # IPS Cold (uses strictly 40,956 train users' play sums!)
        pu["ips_cold_ndcg@20"][pos_i] = ips_debiased_ndcg_at_k(top100, tgts, train_play_sum, k=20)

        # Diversity, Novelty, Genre & Cluster Calibration KL@20
        ua, ild = compute_top_k_diversity(top20, arts, neutral_emb, k=20)
        pu["unique_artists@20"][pos_i] = ua
        pu["ild@20"][pos_i] = ild
        pu["novelty@20"][pos_i] = float(np.mean(neg_log2_pop[top20]))

        q_gen = track_genre_probs[top20].mean(axis=0).astype(np.float64)
        q_gen /= max(q_gen.sum(), 1e-12)
        pu["genre_kl@20"][pos_i] = _calibration_kl(user_genre_dists[ui_int], q_gen)

        q_cl = np.bincount(cluster_ids[top20], minlength=n_clusters).astype(np.float64)
        q_cl /= max(len(top20), 1)
        pu["cluster_kl@20"][pos_i] = _calibration_kl(user_cluster_dists[ui_int], q_cl)

        # Sticky (>= 3 plays) — reuses `s_desc`, `ord_c`, `dist_c` with zero extra sorts!
        st_tgts = u["c_sticky_test_tracks"]
        if st_tgts:
            rm_st = rank_metrics_from_top(top100, st_tgts, k_ndcg=20, k_rec=50)
            st_arr = np.fromiter(st_tgts, dtype=np.int64, count=len(st_tgts))
            st_full[st_arr] = True
            st_sorted = st_full[cand][ord_c]
            st_full[st_arr] = False
            pu["sticky_ndcg@20"][pos_i] = rm_st["ndcg"]
            pu["sticky_roc_auc"][pos_i] = roc_auc_from_sorted_desc(s_desc, st_sorted, distinct_desc=dist_c)
            pu["sticky_pr_auc"][pos_i] = average_precision_from_sorted_desc(s_desc, st_sorted, distinct_desc=dist_c)

        # Long-Tail unseen-artist discovery
        lt_tgts = {t for t in tgts if long_tail_mask[t]}
        if lt_tgts:
            lt_cand = cand[long_tail_mask[cand]]
            if max_per_artist is not None and max_per_artist > 0:
                top_lt = fast_rank_subset_artist_capped(
                    sc,
                    lt_cand,
                    arts,
                    top_k=20,
                    max_per_artist=max_per_artist,
                    tiebreak_zeros=tiebreak_zeros,
                    seed=seed + ui_int * 37,
                )
            elif tiebreak_zeros:
                top_lt = rank_subset_tiebreak(sc, lt_cand, top_k=20, seed=seed + ui_int * 37)
            else:
                top_lt = fast_rank_subset(sc, lt_cand, top_k=20)
            pu["long_tail_ndcg@20"][pos_i] = rank_metrics_from_top(top_lt, lt_tgts, k_ndcg=20, k_rec=20)["ndcg"]

        # Strict 0-Play Regime 6 — single sort shared across R6 ROC-AUC & PR-AUC!
        if r6_scores is not None and u["r6_test_tracks"]:
            r6_tgts = u["r6_test_tracks"]
            sc_r = r6_scores[ui_int]
            if max_per_artist is not None and max_per_artist > 0:
                top_r = fast_rank_subset_artist_capped(
                    sc_r,
                    held_r6_indices,
                    arts,
                    top_k=50,
                    max_per_artist=max_per_artist,
                    tiebreak_zeros=True,
                    seed=seed + ui_int * 43,
                )
            else:
                top_r = rank_subset_tiebreak(sc_r, held_r6_indices, top_k=50, seed=seed + ui_int * 43)
            rm_r = rank_metrics_from_top(top_r, r6_tgts, k_ndcg=20, k_rec=50)
            r6_arr = np.fromiter(r6_tgts, dtype=np.int64, count=len(r6_tgts))
            r6_full[r6_arr] = True
            r6_pos = r6_full[held_r6_indices]
            r6_full[r6_arr] = False
            r6_sc = np.asarray(sc_r[held_r6_indices], dtype=np.float64)
            if r6_sc.size > 0 and not np.all(np.isfinite(r6_sc)):
                raise ValueError(f"evaluate_model_1k received non-finite r6_scores for user {ui_int}")
            ord_r = np.argsort(-r6_sc, kind="quicksort")
            sr_desc = r6_sc[ord_r]
            dist_r = np.flatnonzero(sr_desc[1:] != sr_desc[:-1])
            r6_sorted = r6_pos[ord_r]
            pu["r6_ndcg@20"][pos_i] = rm_r["ndcg"]
            pu["r6_recall@50"][pos_i] = rm_r["recall"]
            pu["r6_roc_auc"][pos_i] = roc_auc_from_sorted_desc(sr_desc, r6_sorted, distinct_desc=dist_r)
            pu["r6_pr_auc"][pos_i] = average_precision_from_sorted_desc(sr_desc, r6_sorted, distinct_desc=dist_r)

    covered_tracks = int((top20_counts > 0).sum())
    summary = {
        "n_users": int(M_u),
        "max_per_artist": max_per_artist,
        "cold_unseen_artist": {
            k: bootstrap_ci(pu[k], n_boot=n_boot, seed=seed)
            for k in (
                "ndcg@20", "roc_auc", "pr_auc", "mrr",
                "hit@5", "hit@10", "hit@20",
                "recall@20", "recall@50", "recall@100",
            )
        },
        "sticky_p3": {
            "ndcg@20": bootstrap_ci(pu["sticky_ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(pu["sticky_roc_auc"], n_boot=n_boot, seed=seed),
            "pr_auc": bootstrap_ci(pu["sticky_pr_auc"], n_boot=n_boot, seed=seed),
        },
        "ips_cold": {
            "ndcg@20": bootstrap_ci(pu["ips_cold_ndcg@20"], n_boot=n_boot, seed=seed),
        },
        "long_tail": {
            "ndcg@20": bootstrap_ci(pu["long_tail_ndcg@20"], n_boot=n_boot, seed=seed),
        },
        "diversity_and_catalog": {
            "unique_artists@20": bootstrap_ci(pu["unique_artists@20"], n_boot=n_boot, seed=seed),
            "ild@20": bootstrap_ci(pu["ild@20"], n_boot=n_boot, seed=seed),
            "novelty@20": bootstrap_ci(pu["novelty@20"], n_boot=n_boot, seed=seed),
            "genre_calibration_kl@20": bootstrap_ci(pu["genre_kl@20"], n_boot=n_boot, seed=seed),
            "cluster_calibration_kl@20": bootstrap_ci(pu["cluster_kl@20"], n_boot=n_boot, seed=seed),
            "catalog_coverage@20_pct": round(100.0 * covered_tracks / float(N), 3),
            "catalog_coverage@20_tracks": covered_tracks,
            "catalog_total_tracks": int(N),
            "gini@20": round(gini_coefficient(top20_counts), 5),
        },
    }
    if r6_scores is not None:
        summary["zero_play_r6"] = {
            "ndcg@20": bootstrap_ci(pu["r6_ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(pu["r6_roc_auc"], n_boot=n_boot, seed=seed),
            "pr_auc": bootstrap_ci(pu["r6_pr_auc"], n_boot=n_boot, seed=seed),
            "recall@50": bootstrap_ci(pu["r6_recall@50"], n_boot=n_boot, seed=seed),
        }
    return summary, pu


def _build_1k_summary_from_pu(
    pu: dict[str, np.ndarray],
    top20_counts: np.ndarray,
    *,
    M_u: int,
    N: int,
    max_per_artist: int | None,
    has_r6: bool,
    n_boot: int,
    seed: int,
) -> dict:
    covered_tracks = int((top20_counts > 0).sum())
    summary = {
        "n_users": int(M_u),
        "max_per_artist": max_per_artist,
        "cold_unseen_artist": {
            k: bootstrap_ci(pu[k], n_boot=n_boot, seed=seed)
            for k in (
                "ndcg@20", "roc_auc", "pr_auc", "mrr",
                "hit@5", "hit@10", "hit@20",
                "recall@20", "recall@50", "recall@100",
            )
        },
        "sticky_p3": {
            "ndcg@20": bootstrap_ci(pu["sticky_ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(pu["sticky_roc_auc"], n_boot=n_boot, seed=seed),
            "pr_auc": bootstrap_ci(pu["sticky_pr_auc"], n_boot=n_boot, seed=seed),
        },
        "ips_cold": {
            "ndcg@20": bootstrap_ci(pu["ips_cold_ndcg@20"], n_boot=n_boot, seed=seed),
        },
        "long_tail": {
            "ndcg@20": bootstrap_ci(pu["long_tail_ndcg@20"], n_boot=n_boot, seed=seed),
        },
        "diversity_and_catalog": {
            "unique_artists@20": bootstrap_ci(pu["unique_artists@20"], n_boot=n_boot, seed=seed),
            "ild@20": bootstrap_ci(pu["ild@20"], n_boot=n_boot, seed=seed),
            "novelty@20": bootstrap_ci(pu["novelty@20"], n_boot=n_boot, seed=seed),
            "genre_calibration_kl@20": bootstrap_ci(pu["genre_kl@20"], n_boot=n_boot, seed=seed),
            "cluster_calibration_kl@20": bootstrap_ci(pu["cluster_kl@20"], n_boot=n_boot, seed=seed),
            "catalog_coverage@20_pct": round(100.0 * covered_tracks / float(N), 3),
            "catalog_coverage@20_tracks": covered_tracks,
            "catalog_total_tracks": int(N),
            "gini@20": round(gini_coefficient(top20_counts), 5),
        },
    }
    if has_r6:
        summary["zero_play_r6"] = {
            "ndcg@20": bootstrap_ci(pu["r6_ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(pu["r6_roc_auc"], n_boot=n_boot, seed=seed),
            "pr_auc": bootstrap_ci(pu["r6_pr_auc"], n_boot=n_boot, seed=seed),
            "recall@50": bootstrap_ci(pu["r6_recall@50"], n_boot=n_boot, seed=seed),
        }
    return summary


def evaluate_model_1k_multi_cap(
    eval_users: list[dict],
    cold_scores: np.ndarray,
    r6_scores: np.ndarray | None,
    *,
    max_per_artist_list: list[int | None] | tuple[int | None, ...],
    track_artist_id: np.ndarray,
    neutral_emb: np.ndarray,
    train_user_pop: np.ndarray,
    train_play_sum: np.ndarray,
    n_train_users: int,
    long_tail_mask: np.ndarray,
    held_r6_indices: np.ndarray,
    cluster_ids: np.ndarray,
    user_cluster_dists: list[np.ndarray],
    track_genre_probs: np.ndarray,
    user_genre_dists: list[np.ndarray],
    tiebreak_zeros: bool = False,
    subset_indices: np.ndarray | None = None,
    extra_subset_indices: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 7,
) -> tuple[dict[int | None, tuple[dict, dict[str, np.ndarray]]], dict[int | None, tuple[dict, dict[str, np.ndarray]]]]:
    """Single-sort multi-cap `evaluate_model_1k` with optional zero-extra-sort subset summary.

    Shares ONE descending sort per user across all `max_per_artist` caps (and derives
    `extra_subset_indices`, e.g., the 300-user commercial subset, in the same pass) with
    `<= 1e-6` parity against calling `evaluate_model_1k` separately per cap/subset.
    """
    from eigenrhythm.bench.eval_fast_scoring import capped_top_k_from_sorted

    N = len(track_artist_id)
    arts = track_artist_id
    u_indices = np.arange(len(eval_users), dtype=np.int64) if subset_indices is None else np.asarray(subset_indices, dtype=np.int64)
    M_u = len(u_indices)
    caps = list(dict.fromkeys(max_per_artist_list))

    def _new_pu(m_len: int) -> dict[str, np.ndarray]:
        return {
            "ndcg@20": np.zeros(m_len, dtype=np.float64),
            "roc_auc": np.zeros(m_len, dtype=np.float64),
            "pr_auc": np.zeros(m_len, dtype=np.float64),
            "mrr": np.zeros(m_len, dtype=np.float64),
            "hit@5": np.zeros(m_len, dtype=np.float64),
            "hit@10": np.zeros(m_len, dtype=np.float64),
            "hit@20": np.zeros(m_len, dtype=np.float64),
            "recall@20": np.zeros(m_len, dtype=np.float64),
            "recall@50": np.zeros(m_len, dtype=np.float64),
            "recall@100": np.zeros(m_len, dtype=np.float64),
            "ips_cold_ndcg@20": np.zeros(m_len, dtype=np.float64),
            "unique_artists@20": np.zeros(m_len, dtype=np.float64),
            "ild@20": np.zeros(m_len, dtype=np.float64),
            "novelty@20": np.zeros(m_len, dtype=np.float64),
            "genre_kl@20": np.zeros(m_len, dtype=np.float64),
            "cluster_kl@20": np.zeros(m_len, dtype=np.float64),
            "sticky_ndcg@20": np.full(m_len, np.nan, dtype=np.float64),
            "sticky_roc_auc": np.full(m_len, np.nan, dtype=np.float64),
            "sticky_pr_auc": np.full(m_len, np.nan, dtype=np.float64),
            "long_tail_ndcg@20": np.full(m_len, np.nan, dtype=np.float64),
            "r6_ndcg@20": np.full(m_len, np.nan, dtype=np.float64),
            "r6_roc_auc": np.full(m_len, np.nan, dtype=np.float64),
            "r6_pr_auc": np.full(m_len, np.nan, dtype=np.float64),
            "r6_recall@50": np.full(m_len, np.nan, dtype=np.float64),
        }

    pu_by_cap = {cap: _new_pu(M_u) for cap in caps}
    top20_by_cap = {cap: np.zeros(N, dtype=np.int64) for cap in caps}

    extra_pos_map: dict[int, int] = {}
    pu_extra_by_cap: dict[int | None, dict[str, np.ndarray]] | None = None
    top20_extra_by_cap: dict[int | None, np.ndarray] | None = None
    if extra_subset_indices is not None:
        ext_idx = np.asarray(extra_subset_indices, dtype=np.int64)
        extra_pos_map = {int(ui): pos for pos, ui in enumerate(ext_idx)}
        pu_extra_by_cap = {cap: _new_pu(len(ext_idx)) for cap in caps}
        top20_extra_by_cap = {cap: np.zeros(N, dtype=np.int64) for cap in caps}

    n_clusters = int(cluster_ids.max()) + 1
    has_neg_art = bool(N > 0 and int(arts.min()) < 0)
    n_art_max = max(int(arts.max()), 0) + 1 if N > 0 else 0
    seen_art_mask = np.zeros(n_art_max, dtype=bool)
    pos_full = np.zeros(N, dtype=bool)
    st_full = np.zeros(N, dtype=bool)
    r6_full = np.zeros(N, dtype=bool)
    neg_log2_pop = -np.log2((train_user_pop.astype(np.float64) + 1.0) / (float(n_train_users) + 1.0))

    for pos_i, ui in enumerate(u_indices):
        ui_int = int(ui)
        ext_pos = extra_pos_map.get(ui_int)
        u = eval_users[ui_int]
        tgts = u["c_test_tracks"]
        sc = cold_scores[ui_int]
        seen_arr = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
        if len(seen_arr) > 0:
            if has_neg_art:
                cand = np.flatnonzero(~np.isin(arts, seen_arr))
            else:
                valid_seen = seen_arr[(seen_arr >= 0) & (seen_arr < n_art_max)]
                if len(valid_seen) > 0:
                    seen_art_mask[valid_seen] = True
                    cand = np.flatnonzero(~seen_art_mask[arts])
                    seen_art_mask[valid_seen] = False
                else:
                    cand = np.arange(N, dtype=np.int64)
        else:
            cand = np.arange(N, dtype=np.int64)

        tgt_arr = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
        pos_full[tgt_arr] = True
        pos_m = pos_full[cand]
        pos_full[tgt_arr] = False

        cand_sc = np.asarray(sc[cand], dtype=np.float64)
        if cand_sc.size > 0 and not np.all(np.isfinite(cand_sc)):
            raise ValueError(f"evaluate_model_1k_multi_cap received non-finite cold_scores for user {ui_int}")
        ord_c = np.argsort(-cand_sc, kind="mergesort")
        s_desc = cand_sc[ord_c]
        dist_c = np.flatnonzero(s_desc[1:] != s_desc[:-1])
        sorted_cand = cand[ord_c]
        pos_sorted = pos_m[ord_c]

        auc_c = roc_auc_from_sorted_desc(s_desc, pos_sorted, distinct_desc=dist_c)
        pr_c = average_precision_from_sorted_desc(s_desc, pos_sorted, distinct_desc=dist_c)

        st_tgts = u["c_sticky_test_tracks"]
        if st_tgts:
            st_arr = np.fromiter(st_tgts, dtype=np.int64, count=len(st_tgts))
            st_full[st_arr] = True
            st_sorted = st_full[cand][ord_c]
            st_full[st_arr] = False
            st_auc = roc_auc_from_sorted_desc(s_desc, st_sorted, distinct_desc=dist_c)
            st_pr = average_precision_from_sorted_desc(s_desc, st_sorted, distinct_desc=dist_c)
        else:
            st_auc = np.nan
            st_pr = np.nan

        lt_tgts = {t for t in tgts if long_tail_mask[t]}
        sorted_lt = sorted_cand[long_tail_mask[sorted_cand]] if lt_tgts else None
        lt_cand = cand[long_tail_mask[cand]] if (lt_tgts and tiebreak_zeros) else None

        # Precompute R6 single sort + tiebreak once per user across all caps
        has_r6_u = r6_scores is not None and bool(u["r6_test_tracks"])
        if has_r6_u:
            r6_tgts = u["r6_test_tracks"]
            sc_r = r6_scores[ui_int]
            r6_arr = np.fromiter(r6_tgts, dtype=np.int64, count=len(r6_tgts))
            r6_full[r6_arr] = True
            r6_pos = r6_full[held_r6_indices]
            r6_full[r6_arr] = False
            r6_sc = np.asarray(sc_r[held_r6_indices], dtype=np.float64)
            if r6_sc.size > 0 and not np.all(np.isfinite(r6_sc)):
                raise ValueError(f"evaluate_model_1k_multi_cap received non-finite r6_scores for user {ui_int}")
            ord_r = np.argsort(-r6_sc, kind="quicksort")
            sr_desc = r6_sc[ord_r]
            dist_r = np.flatnonzero(sr_desc[1:] != sr_desc[:-1])
            r6_sorted = r6_pos[ord_r]
            r6_auc = roc_auc_from_sorted_desc(sr_desc, r6_sorted, distinct_desc=dist_r)
            r6_pr = average_precision_from_sorted_desc(sr_desc, r6_sorted, distinct_desc=dist_r)
            r6_full_tb = rank_subset_tiebreak(sc_r, held_r6_indices, top_k=len(held_r6_indices), seed=seed + ui_int * 43)
        else:
            r6_tgts = set()
            r6_auc = np.nan
            r6_pr = np.nan
            r6_full_tb = None

        for cap in caps:
            if tiebreak_zeros:
                if cap is not None and cap > 0:
                    top100 = fast_rank_subset_artist_capped(
                        sc, cand, arts, top_k=100, max_per_artist=cap, tiebreak_zeros=True, seed=seed + ui_int * 31
                    )
                else:
                    top100 = rank_subset_tiebreak(sc, cand, top_k=100, seed=seed + ui_int * 31)
            else:
                top100 = capped_top_k_from_sorted(sorted_cand, arts, top_k=100, max_per_artist=cap)

            top20 = top100[:20]
            rm = rank_metrics_from_top(top100, tgts, k_ndcg=20, k_rec=50)
            h5 = 1.0 if any(int(x) in tgts for x in top100[:5]) else 0.0
            h10 = 1.0 if any(int(x) in tgts for x in top100[:10]) else 0.0
            h20 = 1.0 if any(int(x) in tgts for x in top20) else 0.0
            r20 = sum(1 for x in top20 if int(x) in tgts) / len(tgts)
            r100 = sum(1 for x in top100 if int(x) in tgts) / len(tgts)
            ips_v = ips_debiased_ndcg_at_k(top100, tgts, train_play_sum, k=20)
            ua, ild = compute_top_k_diversity(top20, arts, neutral_emb, k=20)
            nov_v = float(np.mean(neg_log2_pop[top20]))
            q_gen = track_genre_probs[top20].mean(axis=0).astype(np.float64)
            q_gen /= max(q_gen.sum(), 1e-12)
            gkl = _calibration_kl(user_genre_dists[ui_int], q_gen)
            q_cl = np.bincount(cluster_ids[top20], minlength=n_clusters).astype(np.float64)
            q_cl /= max(len(top20), 1)
            ckl = _calibration_kl(user_cluster_dists[ui_int], q_cl)

            st_ndcg = rank_metrics_from_top(top100, st_tgts, k_ndcg=20, k_rec=50)["ndcg"] if st_tgts else np.nan
            if lt_tgts:
                if tiebreak_zeros:
                    assert lt_cand is not None
                    if cap is not None and cap > 0:
                        top_lt = fast_rank_subset_artist_capped(
                            sc, lt_cand, arts, top_k=20, max_per_artist=cap, tiebreak_zeros=True, seed=seed + ui_int * 37
                        )
                    else:
                        top_lt = rank_subset_tiebreak(sc, lt_cand, top_k=20, seed=seed + ui_int * 37)
                else:
                    assert sorted_lt is not None
                    top_lt = capped_top_k_from_sorted(sorted_lt, arts, top_k=20, max_per_artist=cap)
                lt_ndcg = rank_metrics_from_top(top_lt, lt_tgts, k_ndcg=20, k_rec=20)["ndcg"]
            else:
                lt_ndcg = np.nan

            if has_r6_u:
                assert r6_full_tb is not None
                top_r = capped_top_k_from_sorted(r6_full_tb, arts, top_k=50, max_per_artist=cap)
                rm_r = rank_metrics_from_top(top_r, r6_tgts, k_ndcg=20, k_rec=50)
                r6_ndcg_v = rm_r["ndcg"]
                r6_rec_v = rm_r["recall"]
            else:
                r6_ndcg_v = np.nan
                r6_rec_v = np.nan

            slots: list[tuple[dict[str, np.ndarray], np.ndarray, int]] = [(pu_by_cap[cap], top20_by_cap[cap], pos_i)]
            if pu_extra_by_cap is not None and top20_extra_by_cap is not None and ext_pos is not None:
                slots.append((pu_extra_by_cap[cap], top20_extra_by_cap[cap], ext_pos))

            for pu_t, t20_t, slot_i in slots:
                np.add.at(t20_t, top20, 1)
                pu_t["ndcg@20"][slot_i] = rm["ndcg"]
                pu_t["mrr"][slot_i] = rm["mrr"]
                pu_t["roc_auc"][slot_i] = auc_c
                pu_t["pr_auc"][slot_i] = pr_c
                pu_t["hit@5"][slot_i] = h5
                pu_t["hit@10"][slot_i] = h10
                pu_t["hit@20"][slot_i] = h20
                pu_t["recall@20"][slot_i] = r20
                pu_t["recall@50"][slot_i] = rm["recall"]
                pu_t["recall@100"][slot_i] = r100
                pu_t["ips_cold_ndcg@20"][slot_i] = ips_v
                pu_t["unique_artists@20"][slot_i] = ua
                pu_t["ild@20"][slot_i] = ild
                pu_t["novelty@20"][slot_i] = nov_v
                pu_t["genre_kl@20"][slot_i] = gkl
                pu_t["cluster_kl@20"][slot_i] = ckl
                if st_tgts:
                    pu_t["sticky_ndcg@20"][slot_i] = st_ndcg
                    pu_t["sticky_roc_auc"][slot_i] = st_auc
                    pu_t["sticky_pr_auc"][slot_i] = st_pr
                if lt_tgts:
                    pu_t["long_tail_ndcg@20"][slot_i] = lt_ndcg
                if has_r6_u:
                    pu_t["r6_ndcg@20"][slot_i] = r6_ndcg_v
                    pu_t["r6_recall@50"][slot_i] = r6_rec_v
                    pu_t["r6_roc_auc"][slot_i] = r6_auc
                    pu_t["r6_pr_auc"][slot_i] = r6_pr

    main_res = {
        cap: (
            _build_1k_summary_from_pu(
                pu_by_cap[cap], top20_by_cap[cap], M_u=M_u, N=N, max_per_artist=cap,
                has_r6=(r6_scores is not None), n_boot=n_boot, seed=seed,
            ),
            pu_by_cap[cap],
        )
        for cap in caps
    }
    extra_res = (
        {
            cap: (
                _build_1k_summary_from_pu(
                    pu_extra_by_cap[cap], top20_extra_by_cap[cap],
                    M_u=len(extra_subset_indices), N=N, max_per_artist=cap,
                    has_r6=(r6_scores is not None), n_boot=n_boot, seed=seed,
                ),
                pu_extra_by_cap[cap],
            )
            for cap in caps
        }
        if (pu_extra_by_cap is not None and top20_extra_by_cap is not None and extra_subset_indices is not None)
        else {}
    )
    return main_res, extra_res


def compute_win_rates(
    pu_a: dict[str, np.ndarray],
    pu_b: dict[str, np.ndarray],
    *,
    subset_indices: np.ndarray | None = None,
    eps: float = 1e-12,
    n_boot: int = 1000,
    seed: int = 7,
) -> dict:
    """Compute exact per-user win / tie / loss rates & paired bootstrap delta CI (A vs B)."""
    out: dict[str, dict] = {}
    for metric in ("ndcg@20", "roc_auc", "pr_auc", "ips_cold_ndcg@20", "sticky_ndcg@20"):
        va = pu_a[metric]
        vb = pu_b[metric]
        if subset_indices is not None:
            va = va[subset_indices]
            vb = vb[subset_indices]
        ok = np.isfinite(va) & np.isfinite(vb)
        va = va[ok]
        vb = vb[ok]
        n = len(va)
        if n == 0:
            continue
        diff = va - vb
        wins = int((diff > eps).sum())
        losses = int((diff < -eps).sum())
        ties = int(n - wins - losses)
        non_ties = max(wins + losses, 1)
        out[metric] = {
            "n": n,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "win_rate_all_pct": round(100.0 * wins / n, 2),
            "win_rate_nontie_pct": round(100.0 * wins / non_ties, 2),
            "loss_rate_all_pct": round(100.0 * losses / n, 2),
            "mean_delta": bootstrap_ci(diff, n_boot=n_boot, seed=seed),
        }
    return out


# ---------------------------------------------------------------------------
# 3. Leak-Free EASE^R & Hybrid Audio-EASE^R Fit on 40,956 Train Users
# ---------------------------------------------------------------------------


def fit_external_easer_B(
    train_npz_path: str | Path,
    *,
    exclude_track_ids: set[int] | None = None,
    l2_reg: float = 500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit closed-form EASE^R matrix B strictly on the 40,956 leak-free train users."""
    with np.load(train_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        N = len(d["track_artist_id"])

    allow = np.ones(N, dtype=bool)
    if exclude_track_ids:
        allow[[int(x) for x in exclude_track_ids]] = False

    U_t = len(t_ptr) - 1
    keep = allow[t_idx]
    row = np.repeat(np.arange(U_t, dtype=np.int32), np.diff(t_ptr))[keep]
    col = t_idx[keep]
    val = np.log1p(t_cnt[keep].astype(np.float32))
    X = sparse.csr_matrix((val, (row, col)), shape=(U_t, N), dtype=np.float32)

    warm_mask = (np.asarray(X.getnnz(axis=0)) > 0) & allow
    G = (X.T @ X).toarray().astype(np.float32)
    if not allow.all():
        G[~allow, :] = 0.0
        G[:, ~allow] = 0.0

    Gt = torch.from_numpy(G)
    diag = torch.arange(N)
    Gt[diag, diag] += float(l2_reg)
    L = torch.linalg.cholesky(Gt)
    P = torch.cholesky_inverse(L)
    B = (-P / P.diagonal().clamp(min=1e-6).unsqueeze(0)).numpy().astype(np.float32)
    np.fill_diagonal(B, 0.0)
    if not allow.all():
        B[~allow, :] = 0.0
        B[:, ~allow] = 0.0
    del G, Gt, L, P
    return B, warm_mask


def tune_external_easer_l2(
    train_npz_path: str | Path,
    val_users: list[dict],
    track_artist_id: np.ndarray,
    *,
    grid: tuple[float, ...] = (150.0, 500.0, 1500.0, 3000.0),
    exclude_user_indices: set[int] | None = None,
) -> tuple[float, dict[str, float]]:
    """Tune EASE^R L2 strictly on internal validation users excluded from G_base (EVL-02)."""
    with np.load(train_npz_path, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        N = len(d["track_artist_id"])

    U_t = len(t_ptr) - 1
    excl_u = set(int(x) for x in (exclude_user_indices or ()))
    for u in val_users:
        if "user_idx" in u:
            excl_u.add(int(u["user_idx"]))
    row = np.repeat(np.arange(U_t, dtype=np.int32), np.diff(t_ptr))
    if excl_u:
        keep_u = np.ones(U_t, dtype=bool)
        for uid in excl_u:
            if 0 <= uid < U_t:
                keep_u[uid] = False
        keep_e = keep_u[row]
        X = sparse.csr_matrix(
            (np.log1p(t_cnt[keep_e].astype(np.float32)), (row[keep_e], t_idx[keep_e])),
            shape=(U_t, N),
            dtype=np.float32,
        )
    else:
        X = sparse.csr_matrix((np.log1p(t_cnt.astype(np.float32)), (row, t_idx)), shape=(U_t, N), dtype=np.float32)
    G_base = (X.T @ X).toarray().astype(np.float32)

    X_val = np.zeros((len(val_users), N), dtype=np.float32)
    for ui, u in enumerate(val_users):
        idxs, w = u["train_items"]
        X_val[ui, idxs] = w

    best_l2 = grid[0]
    best_nd = -1.0
    res: dict[str, float] = {}
    diag = torch.arange(N)
    for lam in grid:
        Gt = torch.from_numpy(G_base.copy())
        Gt[diag, diag] += float(lam)
        L = torch.linalg.cholesky(Gt)
        P = torch.cholesky_inverse(L)
        B = (-P / P.diagonal().clamp(min=1e-6).unsqueeze(0)).numpy().astype(np.float32)
        np.fill_diagonal(B, 0.0)
        sc_mat = X_val @ B
        nds = []
        for ui, u in enumerate(val_users):
            seen_arr = np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))
            cand = np.where(~np.isin(track_artist_id, seen_arr))[0]
            top20 = fast_rank_subset(sc_mat[ui], cand, top_k=20)
            nds.append(rank_metrics_from_top(top20, u["test_tracks"], k_ndcg=20, k_rec=20)["ndcg"])
        mean_nd = float(np.mean(nds)) if nds else 0.0
        res[str(int(lam))] = round(mean_nd, 5)
        if mean_nd > best_nd:
            best_nd = mean_nd
            best_l2 = lam
        del Gt, L, P, B
    return best_l2, res


# ---------------------------------------------------------------------------
# 4. Commercial API Cache Overlay for Stratified 300-User Subset
# ---------------------------------------------------------------------------


def select_stratified_commercial_subset(eval_users: list[dict], *, n_per_tier: int = 100) -> np.ndarray:
    """Select deterministic 300-user stratified subset (100 light, 100 medium, 100 heavy)."""
    light = [u["eval_uid"] for u in eval_users if u["activity_bucket"] == "light_25_40"][:n_per_tier]
    med = [u["eval_uid"] for u in eval_users if u["activity_bucket"] == "med_41_90"][:n_per_tier]
    h_mid = [u["eval_uid"] for u in eval_users if u["activity_bucket"] == "heavy_91_200"][: n_per_tier // 2]
    h_sup = [u["eval_uid"] for u in eval_users if u["activity_bucket"] == "heavy_201p"][: n_per_tier - len(h_mid)]
    sub = np.asarray(sorted(light + med + h_mid + h_sup), dtype=np.int64)
    assert len(sub) == 3 * n_per_tier
    return sub


def supplement_commercial_caches_for_subset(
    bench_dir: Path,
    cache_dir: Path,
    eval_users: list[dict],
    subset_indices: np.ndarray | None,
    cat_meta: list[dict],
    *,
    top_k_seeds: int = 5,
    include_r6_seeds: bool = False,
    max_wall_seconds: float = 240.0,
    fetch_missing: bool = True,
    checkpoint_every: int = 50,
) -> tuple[dict, dict, dict, dict]:
    """Load read-only `api_cache/*` and optionally fetch missing top-K seeds into `cache_dir`.

    Strictly READ-ONLY on `bench_dir/api_cache/*` and `corpus.sqlite`; writes atomically ONLY
    to `cache_dir/api_overlay_ytm.json` and `cache_dir/api_overlay_tidal.json`.
    """
    dz_cache = json.loads((bench_dir / "api_cache" / "deezer_artist_recs.json").read_text())
    ytm_base = json.loads((bench_dir / "api_cache" / "ytm_radio_cache.json").read_text())
    tidal_base = json.loads((bench_dir / "api_cache" / "tidal_v2_cache.json").read_text())

    ytm_ov_p = cache_dir / "api_overlay_ytm.json"
    td_ov_p = cache_dir / "api_overlay_tidal.json"
    ytm_ov: dict[str, Any] = json.loads(ytm_ov_p.read_text()) if ytm_ov_p.exists() else {"tracks": {}, "related_artists": {}}
    td_ov: dict[str, Any] = (
        json.loads(td_ov_p.read_text())
        if td_ov_p.exists()
        else {"isrc_by_track_id": {}, "track_by_track_id": {}, "similar_tracks": {}, "similar_artists": {}}
    )

    # Merge base + overlay in memory (NEVER mutates `api_cache/`!)
    ytm_merged: dict[str, Any] = {k: v for k, v in ytm_base.items() if k != "related_artists"}
    ytm_merged.update(ytm_ov.get("tracks", {}))
    ytm_rel: dict[str, Any] = dict(ytm_base.get("related_artists") or {})
    ytm_rel.update(ytm_ov.get("related_artists", {}))
    ytm_merged["related_artists"] = ytm_rel

    td_merged: dict[str, dict] = {
        "isrc_by_track_id": {**(tidal_base.get("isrc_by_track_id") or {}), **(td_ov.get("isrc_by_track_id") or {})},
        "track_by_track_id": {**(tidal_base.get("track_by_track_id") or {}), **(td_ov.get("track_by_track_id") or {})},
        "similar_tracks": {**(tidal_base.get("similar_tracks") or {}), **(td_ov.get("similar_tracks") or {})},
        "similar_artists": {**(tidal_base.get("similar_artists") or {}), **(td_ov.get("similar_artists") or {})},
    }

    u_indices = np.arange(len(eval_users), dtype=np.int64) if subset_indices is None else np.asarray(subset_indices, dtype=np.int64)

    # Collect unique top-K seed tracks & artists across selected users' cold (and optionally R6) training splits
    seed_t_idxs: set[int] = set()
    seed_art_map: dict[str, str] = {}
    for ui in u_indices:
        u = eval_users[int(ui)]
        idxs, cnts = u["c_train_items"][0], u["c_train_counts"]
        order = np.argsort(-cnts)
        for ti in idxs[order[:top_k_seeds]]:
            ti_i = int(ti)
            seed_t_idxs.add(ti_i)
            seed_art_map.setdefault(cat_meta[ti_i]["norm_artist"], cat_meta[ti_i]["artist"])
        if include_r6_seeds:
            r_idxs, r_w = u["r6_train_items"]
            r_order = np.argsort(-r_w)
            for ti in r_idxs[r_order[:top_k_seeds]]:
                ti_i = int(ti)
                seed_t_idxs.add(ti_i)
                seed_art_map.setdefault(cat_meta[ti_i]["norm_artist"], cat_meta[ti_i]["artist"])

    miss_ytm_tr = [cat_meta[i] for i in sorted(seed_t_idxs) if str(cat_meta[i]["track_id"]) not in ytm_merged]
    miss_ytm_art = [(na, raw) for na, raw in sorted(seed_art_map.items()) if na not in ytm_rel]
    miss_td_tr = [cat_meta[i] for i in sorted(seed_t_idxs) if str(cat_meta[i]["track_id"]) not in td_merged["track_by_track_id"]]
    miss_td_st_pre = sorted({
        td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_track_id"]
        for i in seed_t_idxs
        if (td_merged["track_by_track_id"].get(str(cat_meta[i]["track_id"])) or {}).get("tidal_track_id")
        and td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_track_id"] not in td_merged["similar_tracks"]
    })
    miss_td_sa_pre = sorted({
        td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_artist_ids"][0]
        for i in seed_t_idxs
        if (td_merged["track_by_track_id"].get(str(cat_meta[i]["track_id"])) or {}).get("tidal_artist_ids")
        and td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_artist_ids"][0] not in td_merged["similar_artists"]
    })

    log.info(
        "Commercial API %d-user top-%d seeds (%d unique tracks, %d unique artists, include_r6=%s): "
        "missing YTM tracks=%d, YTM rel_art=%d, Tidal tracks=%d, Tidal sim_tracks=%d, Tidal sim_artists=%d",
        len(u_indices), top_k_seeds, len(seed_t_idxs), len(seed_art_map), include_r6_seeds,
        len(miss_ytm_tr), len(miss_ytm_art), len(miss_td_tr), len(miss_td_st_pre), len(miss_td_sa_pre),
    )

    t0 = time.monotonic()
    deadline = t0 + float(max_wall_seconds)

    if fetch_missing and (miss_ytm_tr or miss_ytm_art or miss_td_tr or miss_td_st_pre or miss_td_sa_pre):
        def _fetch_ytm_worker() -> None:
            import requests
            from rapidfuzz import fuzz
            from ytmusicapi import YTMusic

            rate_lock = threading.Lock()
            last_ts = [0.0]
            tls = threading.local()

            def _pace() -> None:
                with rate_lock:
                    now = time.monotonic()
                    w = 0.14 - (now - last_ts[0])
                    if w > 0:
                        time.sleep(w)
                    last_ts[0] = time.monotonic()

            def _get_ytm() -> YTMusic:
                y = getattr(tls, "ytm", None)
                if y is None:
                    sess = requests.Session()
                    orig_req = sess.request

                    def _req(method, url, **kwargs):
                        kwargs.setdefault("timeout", 20.0)
                        return orig_req(method, url, **kwargs)

                    sess.request = _req  # type: ignore[method-assign]
                    y = YTMusic(requests_session=sess)
                    tls.ytm = y
                return y

            def _do_track(m: dict) -> tuple[str, dict] | None:
                if time.monotonic() >= deadline:
                    return None
                tid_s = str(m["track_id"])
                ytm = _get_ytm()
                want_a, want_t, want_vt = m["norm_artist"], m["norm_title"], version_tokens(m["title"])
                best_c, best_sc = None, -1.0
                search_ok = False
                for att in range(4):
                    try:
                        _pace()
                        for cand in (ytm.search(f"{m['artist']} {m['title']}", filter="songs", limit=8) or []):
                            if not cand.get("videoId"):
                                continue
                            sc = _score_ytm_candidate(cand, want_a, want_t, want_vt)
                            if sc > best_sc:
                                best_sc, best_c = sc, cand
                        search_ok = True
                        break
                    except Exception as e:  # noqa: BLE001
                        log.debug("ytm search retry %d %s: %s", att + 1, tid_s, e)
                        time.sleep(min(12.0, 1.0 * (2**att)))
                if not search_ok:
                    return None
                if best_c is None or best_sc < 62.0:
                    return tid_s, {"seed_video_id": None, "match_score": round(max(best_sc, 0.0), 2), "status": "not_found", "radio": []}
                vid = best_c["videoId"]
                radio_out: list[dict] = []
                radio_ok = False
                for att in range(4):
                    try:
                        _pace()
                        wp = ytm.get_watch_playlist(videoId=vid, radio=True, limit=30) or {}
                        rank = 0
                        for tr in wp.get("tracks") or []:
                            if (tr.get("videoId") or "") == vid:
                                continue
                            ent = _extract_ytm_radio_entry(tr, rank)
                            if ent["norm_artist"] and ent["norm_title"]:
                                radio_out.append(ent)
                                rank += 1
                        radio_ok = True
                        break
                    except Exception as e:  # noqa: BLE001
                        log.debug("ytm radio retry %d %s: %s", att + 1, tid_s, e)
                        time.sleep(min(12.0, 1.2 * (2**att)))
                if not radio_ok:
                    return None
                return tid_s, {"seed_video_id": vid, "match_score": round(best_sc, 2), "status": "ok" if radio_out else "empty_radio", "radio": radio_out}

            def _do_artist(na: str, raw: str) -> tuple[str, dict] | None:
                if time.monotonic() >= deadline:
                    return None
                ytm = _get_ytm()
                best_cand, best_sc = None, -1.0
                search_ok = False
                for att in range(4):
                    try:
                        _pace()
                        res = ytm.search(raw, filter="artists", limit=5) or []
                        for c in res:
                            bid_c = c.get("browseId")
                            cname = c.get("artist") or ""
                            cna = norm_artist(cname)
                            if not bid_c or not cna:
                                continue
                            sc = float(fuzz.token_sort_ratio(na, cna))
                            if sc > best_sc:
                                best_sc, best_cand = sc, c
                        search_ok = True
                        break
                    except Exception as e:  # noqa: BLE001
                        log.debug("ytm artist search retry %d %s: %s", att + 1, na, e)
                        time.sleep(min(12.0, 1.0 * (2**att)))
                if not search_ok:
                    return None
                if best_cand is None or best_sc < 72.0:
                    return na, {"browse_id": None, "match_score": round(max(best_sc, 0.0), 2), "status": "not_found", "related": []}
                bid = str(best_cand["browseId"])
                rel_out: list[dict] = []
                art_ok = False
                for att in range(4):
                    try:
                        _pace()
                        info = ytm.get_artist(bid) or {}
                        rel_sec = (info.get("related") or {}).get("results") or []
                        for rk, item in enumerate(rel_sec):
                            r_nm = item.get("title") or item.get("artist") or ""
                            r_na = norm_artist(r_nm)
                            if r_na:
                                rel_out.append({"artist": r_nm, "norm_artist": r_na, "rank_idx": rk})
                        art_ok = True
                        break
                    except Exception as e:  # noqa: BLE001
                        log.debug("ytm get_artist retry %d %s: %s", att + 1, na, e)
                        time.sleep(min(12.0, 1.2 * (2**att)))
                if not art_ok:
                    return None
                return na, {"browse_id": bid, "match_score": round(best_sc, 2), "status": "ok" if rel_out else "empty_related", "related": rel_out}

            if miss_ytm_tr and time.monotonic() < deadline:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = [ex.submit(_do_track, m) for m in miss_ytm_tr]
                    done = 0
                    for fut in as_completed(futs):
                        res = fut.result()
                        if res is not None:
                            k, v = res
                            ytm_ov["tracks"][k] = v
                            ytm_merged[k] = v
                            done += 1
                            if done % checkpoint_every == 0:
                                _atomic_write_json(ytm_ov_p, ytm_ov)
                                log.info("  YTM overlay tracks: %d/%d", done, len(miss_ytm_tr))
                _atomic_write_json(ytm_ov_p, ytm_ov)
                log.info("  YTM overlay tracks finished: %d/%d", done, len(miss_ytm_tr))

            if miss_ytm_art and time.monotonic() < deadline:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = [ex.submit(_do_artist, na, raw) for na, raw in miss_ytm_art]
                    done_a = 0
                    for fut in as_completed(futs):
                        res = fut.result()
                        if res is not None:
                            k, v = res
                            ytm_ov["related_artists"][k] = v
                            ytm_rel[k] = v
                            done_a += 1
                            if done_a % checkpoint_every == 0:
                                _atomic_write_json(ytm_ov_p, ytm_ov)
                                log.info("  YTM overlay related_artists: %d/%d", done_a, len(miss_ytm_art))
                _atomic_write_json(ytm_ov_p, ytm_ov)
                log.info("  YTM overlay related_artists finished: %d/%d", done_a, len(miss_ytm_art))

        def _fetch_tidal_worker() -> None:
            # 1. Deezer ISRCs for missing Tidal tracks
            todo_isrc = [m for m in miss_td_tr if str(m["track_id"]) not in td_merged["isrc_by_track_id"]]
            if todo_isrc and time.monotonic() < deadline:
                dz = PoliteClient(min_interval=0.115, timeout=20.0)
                try:
                    def _get_isrc(m: dict) -> tuple[str, str] | None:
                        if time.monotonic() >= deadline:
                            return None
                        tid_s = str(m["track_id"])
                        dtid = int(m.get("deezer_track_id") or 0)
                        if dtid <= 0:
                            return tid_s, ""
                        d = dz.get_json(f"{DZ_BASE}/track/{dtid}")
                        if d is None:
                            return None
                        return tid_s, (d.get("isrc") or "").strip().upper()

                    with ThreadPoolExecutor(max_workers=6) as ex:
                        done_i = 0
                        for fut in as_completed([ex.submit(_get_isrc, m) for m in todo_isrc]):
                            res = fut.result()
                            if res is not None:
                                k, v = res
                                td_ov["isrc_by_track_id"][k] = v
                                td_merged["isrc_by_track_id"][k] = v
                                done_i += 1
                                if done_i % (checkpoint_every * 2) == 0:
                                    _atomic_write_json(td_ov_p, td_ov)
                                    log.info("  Tidal overlay Deezer ISRCs: %d/%d", done_i, len(todo_isrc))
                finally:
                    dz.close()
                _atomic_write_json(td_ov_p, td_ov)
                log.info("  Tidal overlay Deezer ISRCs finished: %d/%d", done_i, len(todo_isrc))

            if time.monotonic() >= deadline:
                return
            try:
                cid, csec = load_tidal_credentials(DEFAULT_TIDAL_ENV)
            except Exception as e:  # noqa: BLE001
                log.warning("Skipping Tidal live overlay fetch (credentials unavailable): %s", e)
                return

            tidal = TidalV2Client(cid, csec, min_interval=0.16, timeout=20.0)
            try:
                # 2. Batch ISRC lookup (20/req)
                todo_lkp: list[tuple[str, str]] = []
                for m in miss_td_tr:
                    tid_s = str(m["track_id"])
                    if tid_s in td_merged["track_by_track_id"]:
                        continue
                    if tid_s not in td_merged["isrc_by_track_id"]:
                        continue
                    isrc = td_merged["isrc_by_track_id"].get(tid_s, "")
                    if isrc:
                        todo_lkp.append((tid_s, isrc))
                    else:
                        ent = {"tidal_track_id": None, "tidal_artist_ids": [], "isrc": ""}
                        td_ov["track_by_track_id"][tid_s] = ent
                        td_merged["track_by_track_id"][tid_s] = ent
                for b0 in range(0, len(todo_lkp), 20):
                    if time.monotonic() >= deadline:
                        break
                    batch = todo_lkp[b0 : b0 + 20]
                    found = tidal.lookup_tracks_by_isrcs(sorted({isrc for _, isrc in batch}))
                    for tid_s, isrc in batch:
                        hit = found.get(isrc)
                        ent = (
                            {"tidal_track_id": hit["tidal_track_id"], "tidal_artist_ids": hit["tidal_artist_ids"], "isrc": isrc}
                            if hit
                            else {"tidal_track_id": None, "tidal_artist_ids": [], "isrc": isrc}
                        )
                        td_ov["track_by_track_id"][tid_s] = ent
                        td_merged["track_by_track_id"][tid_s] = ent
                    if ((b0 // 20) + 1) % 15 == 0:
                        _atomic_write_json(td_ov_p, td_ov)
                        log.info("  Tidal overlay batch ISRC: %d/%d", min(b0 + 20, len(todo_lkp)), len(todo_lkp))
                _atomic_write_json(td_ov_p, td_ov)
                if todo_lkp:
                    log.info("  Tidal overlay batch ISRC finished: %d", len(todo_lkp))

                # 3. Similar tracks & artists for ALL matched Tidal seed IDs missing from cache
                need_tids = sorted({
                    td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_track_id"]
                    for i in seed_t_idxs
                    if (td_merged["track_by_track_id"].get(str(cat_meta[i]["track_id"])) or {}).get("tidal_track_id")
                })
                todo_st = [t for t in need_tids if t not in td_merged["similar_tracks"]]

                def _td_sim_tracks(tid_val: str) -> list[dict] | None:
                    if time.monotonic() >= deadline:
                        return None
                    return tidal.get_similar_tracks(tid_val)

                def _td_sim_artists(aid_val: str) -> list[dict] | None:
                    if time.monotonic() >= deadline:
                        return None
                    return tidal.get_similar_artists(aid_val)

                if todo_st and time.monotonic() < deadline:
                    with ThreadPoolExecutor(max_workers=4) as ex:
                        futs = {ex.submit(_td_sim_tracks, t): t for t in todo_st}
                        done_st = 0
                        for fut in as_completed(futs):
                            t = futs[fut]
                            try:
                                val = fut.result()
                            except Exception as e:  # noqa: BLE001
                                log.debug("tidal similar_tracks err %s: %s", t, e)
                                continue
                            if val is not None:
                                td_ov["similar_tracks"][t] = val
                                td_merged["similar_tracks"][t] = val
                                done_st += 1
                                if done_st % checkpoint_every == 0:
                                    _atomic_write_json(td_ov_p, td_ov)
                                    log.info("  Tidal overlay similarTracks: %d/%d", done_st, len(todo_st))
                    _atomic_write_json(td_ov_p, td_ov)
                    log.info("  Tidal overlay similarTracks finished: %d/%d", done_st, len(todo_st))

                need_aids = sorted({
                    td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_artist_ids"][0]
                    for i in seed_t_idxs
                    if (td_merged["track_by_track_id"].get(str(cat_meta[i]["track_id"])) or {}).get("tidal_artist_ids")
                })
                todo_sa = [a for a in need_aids if a not in td_merged["similar_artists"]]
                if todo_sa and time.monotonic() < deadline:
                    with ThreadPoolExecutor(max_workers=4) as ex:
                        futs = {ex.submit(_td_sim_artists, a): a for a in todo_sa}
                        done_sa = 0
                        for fut in as_completed(futs):
                            a = futs[fut]
                            try:
                                val = fut.result()
                            except Exception as e:  # noqa: BLE001
                                log.debug("tidal similar_artists err %s: %s", a, e)
                                continue
                            if val is not None:
                                td_ov["similar_artists"][a] = val
                                td_merged["similar_artists"][a] = val
                                done_sa += 1
                                if done_sa % checkpoint_every == 0:
                                    _atomic_write_json(td_ov_p, td_ov)
                                    log.info("  Tidal overlay similarArtists: %d/%d", done_sa, len(todo_sa))
                    _atomic_write_json(td_ov_p, td_ov)
                    log.info("  Tidal overlay similarArtists finished: %d/%d", done_sa, len(todo_sa))
            finally:
                tidal.close()

        th_y = threading.Thread(target=_fetch_ytm_worker, daemon=True)
        th_t = threading.Thread(target=_fetch_tidal_worker, daemon=True)
        th_y.start()
        th_t.start()
        th_y.join()
        th_t.join()

    # Compute exact coverage stats after overlay
    ytm_sub_hit = sum(1 for i in seed_t_idxs if str(cat_meta[i]["track_id"]) in ytm_merged)
    ytm_art_hit = sum(1 for na in seed_art_map if na in ytm_rel)
    td_sub_hit = sum(1 for i in seed_t_idxs if str(cat_meta[i]["track_id"]) in td_merged["track_by_track_id"])
    td_matched_tids = sorted({
        td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_track_id"]
        for i in seed_t_idxs
        if (td_merged["track_by_track_id"].get(str(cat_meta[i]["track_id"])) or {}).get("tidal_track_id")
    })
    td_matched_aids = sorted({
        td_merged["track_by_track_id"][str(cat_meta[i]["track_id"])]["tidal_artist_ids"][0]
        for i in seed_t_idxs
        if (td_merged["track_by_track_id"].get(str(cat_meta[i]["track_id"])) or {}).get("tidal_artist_ids")
    })
    td_st_hit = sum(1 for t in td_matched_tids if t in td_merged["similar_tracks"])
    td_sa_hit = sum(1 for a in td_matched_aids if a in td_merged["similar_artists"])
    dz_all_hit = sum(1 for m in cat_meta if str(m.get("deezer_artist_id") or 0) in dz_cache)
    cov_stats = {
        "subset_n_users": len(u_indices),
        "subset_top_k_seeds": int(top_k_seeds),
        "include_r6_seeds": bool(include_r6_seeds),
        "subset_unique_seed_tracks": len(seed_t_idxs),
        "subset_unique_seed_artists": len(seed_art_map),
        "ytm_subset_seed_track_coverage_pct": round(100.0 * ytm_sub_hit / max(len(seed_t_idxs), 1), 2),
        "ytm_subset_seed_artist_coverage_pct": round(100.0 * ytm_art_hit / max(len(seed_art_map), 1), 2),
        "tidal_subset_seed_track_coverage_pct": round(100.0 * td_sub_hit / max(len(seed_t_idxs), 1), 2),
        "tidal_subset_similar_tracks_coverage_pct": round(100.0 * td_st_hit / max(len(td_matched_tids), 1), 2),
        "tidal_subset_similar_artists_coverage_pct": round(100.0 * td_sa_hit / max(len(td_matched_aids), 1), 2),
        "deezer_catalog_track_artist_coverage_pct": round(100.0 * dz_all_hit / max(len(cat_meta), 1), 2),
        "overlay_wall_seconds": round(time.monotonic() - t0, 1),
    }
    log.info("Commercial API cache coverage ready: %s", json.dumps(cov_stats))
    return dz_cache, ytm_merged, td_merged, cov_stats


# ---------------------------------------------------------------------------
# 5. Deep Failure-Mode Dissection, User-Modeling Probes & Stage-1/2 Headroom
# ---------------------------------------------------------------------------


def score_multicluster_maxsim(
    emb: np.ndarray,
    hubness: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    k_clusters: int = 3,
    csls_alpha: float = 0.22,
    seed: int = 7,
) -> np.ndarray:
    """Multi-modal user modeling via per-user weighted spherical k-means (max-over-cluster cosine)."""
    E = np.asarray(emb, dtype=np.float32)
    r = np.asarray(hubness, dtype=np.float32)
    U = len(user_items)
    N = E.shape[0]
    out = np.zeros((U, N), dtype=np.float32)
    rng = np.random.default_rng(seed)

    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        Xp = E[idxs]  # (L, D), unit-norm
        w = np.asarray(y, dtype=np.float32)
        w = w / (w.sum() + 1e-8)
        K = min(int(k_clusters), max(1, L // 4))
        if K <= 1:
            c = (Xp * w[:, None]).sum(axis=0)
            c /= np.linalg.norm(c) + 1e-8
            out[ui] = (E @ c - csls_alpha * r).astype(np.float32)
            continue

        # Deterministic farthest-point init starting from highest-weight track
        first = int(np.argmax(w))
        centers = [Xp[first].copy()]
        for _ in range(1, K):
            sims = np.max(Xp @ np.stack(centers).T, axis=1)
            nxt = int(np.argmin(sims))
            centers.append(Xp[nxt].copy())
        C = np.stack(centers)  # (K, D)

        for _ in range(8):
            assign = np.argmax(Xp @ C.T, axis=1)
            new_c = []
            for k in range(K):
                m = assign == k
                if m.any():
                    ck = (Xp[m] * w[m, None]).sum(axis=0)
                    ck /= np.linalg.norm(ck) + 1e-8
                    new_c.append(ck)
                else:
                    new_c.append(Xp[int(rng.integers(0, L))])
            C = np.stack(new_c)

        # Cluster weight bonus (gentle log-share so tiny outlier clusters don't dominate)
        assign = np.argmax(Xp @ C.T, axis=1)
        c_mass = np.array([float(w[assign == k].sum()) for k in range(K)], dtype=np.float32)
        c_bonus = 0.08 * np.log(np.maximum(c_mass, 1e-3) + 0.10)  # gentle preference for major facets
        sims_all = E @ C.T + c_bonus[None, :]  # (N, K)
        # Soft-max (logsumexp) + max blend over user taste facets
        s_max = sims_all.max(axis=1)
        out[ui] = (s_max - csls_alpha * r).astype(np.float32)
    return zscore_rows(out)


def score_local_knn_probe(
    emb: np.ndarray,
    hubness: np.ndarray,
    user_items: list[tuple[np.ndarray, np.ndarray]],
    *,
    k: int = 10,
    csls_alpha: float = 0.22,
) -> np.ndarray:
    """Pure local non-linear top-k MaxSim/kNN scorer in a single embedding space."""
    E = np.asarray(emb, dtype=np.float32)
    r = np.asarray(hubness, dtype=np.float32)
    U = len(user_items)
    N = E.shape[0]
    out = np.zeros((U, N), dtype=np.float32)
    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        w = np.asarray(y, dtype=np.float32)
        w /= w.sum() + 1e-8
        sim = E @ E[idxs].T - csls_alpha * r[:, None]
        kk = min(int(k), L)
        if kk >= L:
            out[ui] = (sim @ w).astype(np.float32)
        else:
            part = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
            vals = np.take_along_axis(sim, part, axis=1)
            tw = w[part]
            tw /= tw.sum(axis=1, keepdims=True) + 1e-8
            out[ui] = (vals * tw).sum(axis=1).astype(np.float32)
    return zscore_rows(out)


def compute_stage1_stage2_headroom(
    eval_users: list[dict],
    stage1_1t_scores: np.ndarray,
    stage1_coh_scores: np.ndarray,
    stage2_1t_scores: np.ndarray,
    stage2_flag_scores: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    ks: tuple[int, ...] = (20, 50, 100, 200, 500, 1000),
    oracle_ks: tuple[int, ...] = (50, 100, 200, 500),
    n_boot: int = 1000,
    seed: int = 7,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Decompose total ranking headroom into Stage-1 Retrieval Miss vs Stage-2 Reranking Gap vs Artist Cap."""
    arts = track_artist_id
    U = len(eval_users)
    max_k = max(ks)

    def _oracle_ndcg_at_20(retrieved: np.ndarray, tgts: set[int], max_per_artist: int | None = None) -> float:
        hits = [int(t) for t in retrieved if int(t) in tgts]
        if not hits:
            return 0.0
        if max_per_artist is not None and max_per_artist > 0:
            by_art: dict[int, int] = {}
            capped = 0
            for t in hits:
                a = int(arts[t])
                if by_art.get(a, 0) < max_per_artist:
                    by_art[a] = by_art.get(a, 0) + 1
                    capped += 1
            n_hit = min(20, capped)
        else:
            n_hit = min(20, len(hits))
        dcg = sum(1.0 / math.log2(r + 2.0) for r in range(n_hit))
        idcg = sum(1.0 / math.log2(r + 2.0) for r in range(min(20, len(tgts))))
        return float(dcg / max(idcg, 1e-8))

    out_modes: dict[str, dict] = {}
    pu_stage1_coh_r200 = np.zeros(U, dtype=np.float64)
    pu_oracle200_unc = np.zeros(U, dtype=np.float64)
    pu_oracle200_cap2 = np.zeros(U, dtype=np.float64)

    for label, s1_mat, s2_mat in (
        ("1track", stage1_1t_scores, stage2_1t_scores),
        ("flagship_art_coh", stage1_coh_scores, stage2_flag_scores),
    ):
        rec_k = {k: np.zeros(U, dtype=np.float64) for k in ks}
        hit_k = {k: np.zeros(U, dtype=np.float64) for k in ks}
        or_unc = {k: np.zeros(U, dtype=np.float64) for k in oracle_ks}
        or_cap2 = {k: np.zeros(U, dtype=np.float64) for k in oracle_ks}
        or_full_cap2 = np.zeros(U, dtype=np.float64)
        s1_nd_unc = np.zeros(U, dtype=np.float64)
        s1_nd_cap2 = np.zeros(U, dtype=np.float64)
        s2_nd_unc = np.zeros(U, dtype=np.float64)
        s2_nd_cap2 = np.zeros(U, dtype=np.float64)

        for ui, u in enumerate(eval_users):
            tgts = u["c_test_tracks"]
            seen_arr = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
            cand = np.where(~np.isin(arts, seen_arr))[0]

            top_s1 = fast_rank_subset(s1_mat[ui], cand, top_k=max_k)
            top_s1_cap2 = fast_rank_subset_artist_capped(s1_mat[ui], cand, arts, top_k=20, max_per_artist=2)
            top_s2_unc = fast_rank_subset(s2_mat[ui], cand, top_k=20)
            top_s2_cap2 = fast_rank_subset_artist_capped(s2_mat[ui], cand, arts, top_k=20, max_per_artist=2)

            s1_nd_unc[ui] = rank_metrics_from_top(top_s1[:20], tgts, k_ndcg=20, k_rec=20)["ndcg"]
            s1_nd_cap2[ui] = rank_metrics_from_top(top_s1_cap2, tgts, k_ndcg=20, k_rec=20)["ndcg"]
            s2_nd_unc[ui] = rank_metrics_from_top(top_s2_unc, tgts, k_ndcg=20, k_rec=20)["ndcg"]
            s2_nd_cap2[ui] = rank_metrics_from_top(top_s2_cap2, tgts, k_ndcg=20, k_rec=20)["ndcg"]

            for k in ks:
                sl = top_s1[:k]
                h = sum(1 for x in sl if int(x) in tgts)
                rec_k[k][ui] = h / len(tgts)
                hit_k[k][ui] = 1.0 if h > 0 else 0.0
            for k in oracle_ks:
                or_unc[k][ui] = _oracle_ndcg_at_20(top_s1[:k], tgts, max_per_artist=None)
                or_cap2[k][ui] = _oracle_ndcg_at_20(top_s1[:k], tgts, max_per_artist=2)
            or_full_cap2[ui] = _oracle_ndcg_at_20(
                np.fromiter(tgts, dtype=np.int64, count=len(tgts)), tgts, max_per_artist=2
            )

        if label == "flagship_art_coh":
            pu_stage1_coh_r200 = rec_k[200].copy()
            pu_oracle200_unc = or_unc[200].copy()
            pu_oracle200_cap2 = or_cap2[200].copy()

        m_s1_unc = float(s1_nd_unc.mean())
        m_s2_unc = float(s2_nd_unc.mean())
        m_s2_cap2 = float(s2_nd_cap2.mean())
        m_or200_unc = float(or_unc[200].mean())
        m_or200_cap2 = float(or_cap2[200].mean())
        m_full_cap2 = float(or_full_cap2.mean())

        out_modes[label] = {
            "stage1_recall_at_k": {f"recall@{k}": bootstrap_ci(rec_k[k], n_boot=n_boot, seed=seed) for k in ks},
            "stage1_hit_at_k": {f"hit@{k}": bootstrap_ci(hit_k[k], n_boot=n_boot, seed=seed) for k in ks},
            "oracle_ndcg20_unconstrained": {f"top{k}": bootstrap_ci(or_unc[k], n_boot=n_boot, seed=seed) for k in oracle_ks},
            "oracle_ndcg20_cap2": {f"top{k}": bootstrap_ci(or_cap2[k], n_boot=n_boot, seed=seed) for k in oracle_ks},
            "decomposition_unconstrained": {
                "stage1_ndcg@20": round(m_s1_unc, 5),
                "stage2_ndcg@20": round(m_s2_unc, 5),
                "stage2_realized_lift": round(m_s2_unc - m_s1_unc, 5),
                "oracle_top200_ndcg@20": round(m_or200_unc, 5),
                "stage2_reranking_gap_top200": round(m_or200_unc - m_s2_unc, 5),
                "stage1_retrieval_miss_top200": round(1.0 - m_or200_unc, 5),
                "stage2_capture_of_top200_oracle_pct": round(100.0 * m_s2_unc / max(m_or200_unc, 1e-8), 2),
            },
            "decomposition_cap2": {
                "stage1_cap2_ndcg@20": round(float(s1_nd_cap2.mean()), 5),
                "stage2_cap2_ndcg@20": round(m_s2_cap2, 5),
                "artist_cap2_cost_vs_peak": round(m_s2_unc - m_s2_cap2, 5),
                "oracle_full_cap2_ndcg@20": round(m_full_cap2, 5),
                "artist_cap2_ceiling_cost": round(1.0 - m_full_cap2, 5),
                "oracle_top200_cap2_ndcg@20": round(m_or200_cap2, 5),
                "stage2_cap2_reranking_gap_top200": round(m_or200_cap2 - m_s2_cap2, 5),
                "stage1_cap2_retrieval_miss_top200": round(max(0.0, m_full_cap2 - m_or200_cap2), 5),
                "stage2_cap2_capture_of_top200_oracle_pct": round(100.0 * m_s2_cap2 / max(m_or200_cap2, 1e-8), 2),
            },
        }

    return out_modes, {
        "stage1_coh_recall@200": pu_stage1_coh_r200,
        "oracle_top200_unc": pu_oracle200_unc,
        "oracle_top200_cap2": pu_oracle200_cap2,
    }


def compute_user_traits(
    eval_users: list[dict],
    mu_s: np.ndarray,
    train_user_pop: np.ndarray,
    track_artist_id: np.ndarray,
    track_genre_probs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute per-user diagnostic traits strictly from user histories + held-out test metadata."""
    U = len(eval_users)
    log_pop = np.log1p(train_user_pop.astype(np.float64))

    # Mean artist popularity (mean log_pop across catalog tracks of each artist)
    n_art = int(track_artist_id.max()) + 1
    art_pop_sum = np.zeros(n_art, dtype=np.float64)
    art_cnt = np.zeros(n_art, dtype=np.float64)
    np.add.at(art_pop_sum, track_artist_id, log_pop)
    np.add.at(art_cnt, track_artist_id, 1.0)
    art_mean_log_pop = art_pop_sum / np.maximum(art_cnt, 1.0)

    hist_len = np.zeros(U, dtype=np.float64)
    n_train_tracks = np.zeros(U, dtype=np.float64)
    n_train_artists = np.zeros(U, dtype=np.float64)
    n_test_tracks = np.zeros(U, dtype=np.float64)
    n_test_artists = np.zeros(U, dtype=np.float64)
    audio_dispersion = np.zeros(U, dtype=np.float64)
    genre_entropy = np.zeros(U, dtype=np.float64)
    mean_train_log_pop = np.zeros(U, dtype=np.float64)
    mean_test_log_pop = np.zeros(U, dtype=np.float64)
    mean_test_art_pop = np.zeros(U, dtype=np.float64)
    train_test_audio_cos = np.zeros(U, dtype=np.float64)
    dom_genre_id = np.zeros(U, dtype=np.int64)
    top_artist_share = np.zeros(U, dtype=np.float64)

    for ui, u in enumerate(eval_users):
        tr_idx, tr_w = u["c_train_items"]
        te_idx = np.fromiter(u["c_test_tracks"], dtype=np.int64, count=len(u["c_test_tracks"]))
        hist_len[ui] = float(u["n_total_tracks"])
        n_train_tracks[ui] = float(len(tr_idx))
        n_train_artists[ui] = float(len(u["c_seen_artists"]))
        n_test_tracks[ui] = float(len(te_idx))
        n_test_artists[ui] = float(len(u["c_held_artists"]))

        # Audio dispersion = 1 - mean cosine to user's training centroid in mu_s
        Xp = mu_s[tr_idx]
        c = Xp.mean(axis=0)
        c /= np.linalg.norm(c) + 1e-8
        audio_dispersion[ui] = float(1.0 - np.mean(Xp @ c))

        # Train-to-test audio cosine (measures taste shift / held-out artist surprise!)
        Xte = mu_s[te_idx]
        train_test_audio_cos[ui] = float(np.mean(Xte @ c))

        # Macro-genre Shannon entropy & dominant genre
        w_n = tr_w / (tr_w.sum() + 1e-8)
        g_dist = (track_genre_probs[tr_idx] * w_n[:, None]).sum(axis=0).astype(np.float64)
        g_dist /= max(g_dist.sum(), 1e-12)
        dom_genre_id[ui] = int(np.argmax(g_dist))
        gm = g_dist > 1e-12
        genre_entropy[ui] = float(-np.sum(g_dist[gm] * np.log2(g_dist[gm])))

        # Popularity & undergroundness
        mean_train_log_pop[ui] = float(np.mean(log_pop[tr_idx]))
        mean_test_log_pop[ui] = float(np.mean(log_pop[te_idx]))
        mean_test_art_pop[ui] = float(np.mean(art_mean_log_pop[track_artist_id[te_idx]]))

        # Artist concentration
        ac = Counter(int(a) for a in track_artist_id[tr_idx])
        top_artist_share[ui] = float(max(ac.values()) / max(len(tr_idx), 1))

    return {
        "hist_len": hist_len,
        "n_train_tracks": n_train_tracks,
        "n_train_artists": n_train_artists,
        "n_test_tracks": n_test_tracks,
        "n_test_artists": n_test_artists,
        "audio_dispersion": audio_dispersion,
        "genre_entropy": genre_entropy,
        "mean_train_log_pop": mean_train_log_pop,
        "mean_test_log_pop": mean_test_log_pop,
        "mean_test_art_pop": mean_test_art_pop,
        "train_test_audio_cos": train_test_audio_cos,
        "dom_genre_id": dom_genre_id,
        "top_artist_share": top_artist_share,
    }


def _slice_summary(
    mask: np.ndarray,
    per_user_by_model: dict[str, dict[str, np.ndarray]],
    headroom_pu: dict[str, np.ndarray],
    model_keys: list[str],
) -> dict:
    idx = np.where(mask)[0]
    row: dict[str, Any] = {"n_users": len(idx)}
    for mk in model_keys:
        if mk not in per_user_by_model:
            continue
        pu = per_user_by_model[mk]
        entry = {}
        for m in ("ndcg@20", "roc_auc", "pr_auc", "ips_cold_ndcg@20", "sticky_ndcg@20", "recall@20", "recall@50"):
            vals = pu[m][idx]
            vals = vals[np.isfinite(vals)]
            entry[m] = round(float(vals.mean()), 5) if len(vals) else 0.0
        row[mk] = entry
    row["stage1_coh_recall@200"] = round(float(headroom_pu["stage1_coh_recall@200"][idx].mean()), 5)
    row["oracle_top200_cap2"] = round(float(headroom_pu["oracle_top200_cap2"][idx].mean()), 5)
    row["oracle_top200_unc"] = round(float(headroom_pu["oracle_top200_unc"][idx].mean()), 5)
    return row


def run_failure_mode_dissection(
    eval_users: list[dict],
    traits: dict[str, np.ndarray],
    per_user_by_model: dict[str, dict[str, np.ndarray]],
    headroom_pu: dict[str, np.ndarray],
) -> dict:
    """Run all 6 deep failure-mode dissections across all 1,000 users."""
    model_keys = [
        "popularity", "ease_r", "hybrid_audio_easer", "pure_audio",
        "p6e_1track", "p6e_art_coh",
        "p6f_clap2_1track_rr", "p6f_clap2_flagship_cap2", "p6f_clap2_maxdiv_cap1", "p6f_clap2_peak",
        "probe_linear_eb_ridge", "probe_local_knn10", "probe_multicluster_k3", "probe_v3_plus_multicluster",
        "deezer_radio", "ytm_radio_plus_related", "tidal_v2",
    ]

    # 1. History length buckets
    hl = traits["hist_len"]
    by_history_length = {
        "25-40": _slice_summary((hl >= 25) & (hl <= 40), per_user_by_model, headroom_pu, model_keys),
        "41-90": _slice_summary((hl >= 41) & (hl <= 90), per_user_by_model, headroom_pu, model_keys),
        "91-200": _slice_summary((hl >= 91) & (hl <= 200), per_user_by_model, headroom_pu, model_keys),
        "201+": _slice_summary(hl >= 201, per_user_by_model, headroom_pu, model_keys),
    }

    # 2. Taste dispersion / eclecticism quartiles (primary: audio_dispersion; also genre_entropy)
    def _quartile_slices(arr: np.ndarray, names: tuple[str, str, str, str]) -> dict:
        qs = np.quantile(arr, [0.25, 0.50, 0.75])
        masks = [
            arr <= qs[0],
            (arr > qs[0]) & (arr <= qs[1]),
            (arr > qs[1]) & (arr <= qs[2]),
            arr > qs[2],
        ]
        out = {"thresholds": [round(float(x), 4) for x in qs]}
        for nm, m in zip(names, masks):
            out[nm] = {
                "trait_mean": round(float(arr[m].mean()), 4),
                **_slice_summary(m, per_user_by_model, headroom_pu, model_keys),
            }
        return out

    by_audio_dispersion = _quartile_slices(
        traits["audio_dispersion"],
        ("Q1_narrow", "Q2_moderate", "Q3_broad", "Q4_hyper_eclectic"),
    )
    by_genre_entropy = _quartile_slices(
        traits["genre_entropy"],
        ("Q1_mono_genre", "Q2_low_ent", "Q3_multi_genre", "Q4_hyper_eclectic"),
    )

    # 3. Undergroundness / mean track popularity quartiles
    by_popularity_tier = _quartile_slices(
        traits["mean_train_log_pop"],
        ("Q1_most_obscure", "Q2_niche", "Q3_popular", "Q4_mainstream"),
    )

    # 4. Dominant macro-genre
    by_macro_genre = {}
    for gid, gname in enumerate(MACRO_GENRES):
        m = traits["dom_genre_id"] == gid
        if m.any():
            by_macro_genre[gname] = {
                "mean_hist_len": round(float(traits["hist_len"][m].mean()), 1),
                "mean_train_log_pop": round(float(traits["mean_train_log_pop"][m].mean()), 3),
                "mean_audio_dispersion": round(float(traits["audio_dispersion"][m].mean()), 4),
                **_slice_summary(m, per_user_by_model, headroom_pu, model_keys),
            }

    # 5. Bottom-decile (worst 100 users) autopsy for Flagship cap=2 (by Cold NDCG@20 and Cold ROC-AUC)
    def _autopsy(score_vec: np.ndarray, label: str) -> dict:
        order = np.argsort(score_vec, kind="mergesort")
        worst100 = order[:100]
        mid800 = order[100:900]
        best100 = order[900:]

        trait_compare = {}
        for tname in (
            "hist_len", "n_train_artists", "n_test_tracks", "n_test_artists",
            "audio_dispersion", "genre_entropy", "mean_train_log_pop",
            "mean_test_log_pop", "mean_test_art_pop", "train_test_audio_cos", "top_artist_share",
        ):
            v = traits[tname]
            rho, pval = spearmanr(v, score_vec)
            trait_compare[tname] = {
                "worst100_mean": round(float(v[worst100].mean()), 4),
                "mid800_mean": round(float(v[mid800].mean()), 4),
                "best100_mean": round(float(v[best100].mean()), 4),
                "spearman_rho": round(float(rho), 4),
                "spearman_p": float(f"{pval:.3e}"),
            }

        genre_mix_worst = Counter(MACRO_GENRES[int(traits["dom_genre_id"][i])] for i in worst100)
        genre_mix_all = Counter(MACRO_GENRES[int(traits["dom_genre_id"][i])] for i in range(len(score_vec)))
        genre_overrep = {
            g: {
                "worst100_pct": round(100.0 * genre_mix_worst[g] / 100.0, 1),
                "all1000_pct": round(100.0 * genre_mix_all[g] / len(score_vec), 1),
                "ratio": round((genre_mix_worst[g] / 100.0) / max(genre_mix_all[g] / len(score_vec), 1e-6), 2),
            }
            for g in MACRO_GENRES
        }

        # Check whether alternative models rescue the worst-100 users
        rescue = {}
        flag_v = per_user_by_model["p6f_clap2_flagship_cap2"][label][worst100]
        for mk in ("pure_audio", "ease_r", "probe_local_knn10", "probe_multicluster_k3", "p6f_clap2_peak", "tidal_v2", "deezer_radio"):
            if mk not in per_user_by_model:
                continue
            alt_v = per_user_by_model[mk][label][worst100]
            rescue[mk] = {
                "worst100_mean": round(float(alt_v.mean()), 5),
                "flagship_worst100_mean": round(float(flag_v.mean()), 5),
                "pct_users_alt_beats_flagship": round(100.0 * float((alt_v > flag_v + 1e-12).mean()), 1),
            }

        return {
            "metric": label,
            "worst100_mean": round(float(score_vec[worst100].mean()), 5),
            "worst100_max": round(float(score_vec[worst100].max()), 5),
            "n_exact_zero_in_all1k": int((score_vec <= 1e-12).sum()),
            "mid800_mean": round(float(score_vec[mid800].mean()), 5),
            "best100_mean": round(float(score_vec[best100].mean()), 5),
            "stage1_recall200_worst100": round(float(headroom_pu["stage1_coh_recall@200"][worst100].mean()), 5),
            "stage1_recall200_best100": round(float(headroom_pu["stage1_coh_recall@200"][best100].mean()), 5),
            "trait_comparison": trait_compare,
            "genre_overrepresentation": genre_overrep,
            "alternative_model_rescue": rescue,
        }

    bottom_decile_autopsy = {
        "by_cold_ndcg20": _autopsy(per_user_by_model["p6f_clap2_flagship_cap2"]["ndcg@20"], "ndcg@20"),
        "by_cold_roc_auc": _autopsy(per_user_by_model["p6f_clap2_flagship_cap2"]["roc_auc"], "roc_auc"),
    }

    return {
        "by_history_length": by_history_length,
        "by_audio_dispersion_quartiles": by_audio_dispersion,
        "by_genre_entropy_quartiles": by_genre_entropy,
        "by_popularity_quartiles": by_popularity_tier,
        "by_macro_genre": by_macro_genre,
        "bottom_decile_autopsy": bottom_decile_autopsy,
    }


# ---------------------------------------------------------------------------
# 6. Catppuccin Mocha Dark-Mode 2x3 Failure-Audit Chart
# ---------------------------------------------------------------------------


def make_failure_audit_chart(results: dict, out_png: str | Path) -> Path:
    """Render 2x3 Catppuccin Mocha dark-mode chart (`docs/charts/bench_1k_failure_audit.png`)."""
    W, H = 1680, 1080
    FONT = "Inter, 'DejaVu Sans', 'Liberation Sans', sans-serif"
    MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"

    dis = results["failure_mode_dissection"]
    hdr = results["stage1_vs_stage2_headroom"]["flagship_art_coh"]
    models_1k = results["models_1k"]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{MOCHA["base"]}"/>',
        f'<rect x="0" y="0" width="{W}" height="96" fill="{MOCHA["mantle"]}"/>',
        f'<line x1="0" y1="96" x2="{W}" y2="96" stroke="{MOCHA["surface0"]}" stroke-width="1.5"/>',
        (f'<text x="36" y="44" fill="{MOCHA["text"]}" font-family="{FONT}" font-size="23.5" font-weight="700">'
        f'EigenRhythm 1,000-User Stress Test &amp; Deep Failure-Mode Audit (bench_p6)</text>'),
        (f'<text x="36" y="74" fill="{MOCHA["subtext0"]}" font-family="{FONT}" font-size="13.5">'
        f'Strict Zero-Leakage 1,000 Held-Out External ListenBrainz Users (Refit on 40,956 Train Users, 10,247 Tracks, Audio-Only Inference)</text>'),
    ]

    # Top-right headline badge
    flag_nd = models_1k["p6f_clap2_flagship_cap2"]["cold_unseen_artist"]["ndcg@20"]["mean"]
    peak_nd = models_1k["p6f_clap2_peak"]["cold_unseen_artist"]["ndcg@20"]["mean"]
    flag_auc = models_1k["p6f_clap2_flagship_cap2"]["cold_unseen_artist"]["roc_auc"]["mean"]
    svg.append(
        f'<rect x="1178" y="22" width="466" height="52" rx="10" fill="{MOCHA["surface0"]}" stroke="{MOCHA["blue"]}" stroke-width="1.5"/>'
        f'<text x="1196" y="44" fill="{MOCHA["blue"]}" font-family="{MONO}" font-size="13" font-weight="700">'
        f'Flagship cap=2: {flag_nd:.4f} NDCG@20 | {flag_auc:.4f} AUC</text>'
        f'<text x="1196" y="64" fill="{MOCHA["green"]}" font-family="{MONO}" font-size="12.5" font-weight="600">'
        f'Peak (cap=None): {peak_nd:.4f} NDCG@20 | Oracle@200: {hdr["decomposition_unconstrained"]["oracle_top200_ndcg@20"]:.4f}</text>'
    )

    pad_x, gap_x, gap_y = 32.0, 22.0, 22.0
    card_w = (W - 2 * pad_x - 2 * gap_x) / 3.0
    card_h = 460.0
    top_y = 118.0

    def _card(col: int, row: int, title: str, subtitle: str, border: str = MOCHA["surface0"]) -> tuple[float, float]:
        cx = pad_x + col * (card_w + gap_x)
        cy = top_y + row * (card_h + gap_y)
        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="14" fill="{MOCHA["mantle"]}" stroke="{border}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{cx + 18:.1f}" y="{cy + 30:.1f}" fill="{MOCHA["text"]}" '
            f'font-family="{FONT}" font-size="15.5" font-weight="700">{escape(title)}</text>'
        )
        svg.append(
            f'<text x="{cx + 18:.1f}" y="{cy + 49:.1f}" fill="{MOCHA["subtext0"]}" '
            f'font-family="{FONT}" font-size="11.5">{escape(subtitle)}</text>'
        )
        return cx, cy

    def _grouped_bars(
        cx: float,
        cy: float,
        groups: list[tuple[str, list[tuple[str, float, str]]]],
        *,
        y_max: float,
        legend: list[tuple[str, str]],
    ) -> None:
        # Legend strip at top of plot
        lx = cx + 18.0
        ly = cy + 68.0
        for lname, lcol in legend:
            svg.append(f'<rect x="{lx:.1f}" y="{ly - 9:.1f}" width="10" height="10" rx="2" fill="{lcol}"/>')
            svg.append(f'<text x="{lx + 14:.1f}" y="{ly:.1f}" fill="{MOCHA["subtext1"]}" font-family="{FONT}" font-size="11">{escape(lname)}</text>')
            lx += max(82.0, len(lname) * 6.4 + 26.0)

        px0, px1 = cx + 52.0, cx + card_w - 18.0
        py0, py1 = cy + 86.0, cy + card_h - 46.0
        pw, ph = px1 - px0, py1 - py0

        for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
            yv = y_max * frac
            yy = py1 - frac * ph
            svg.append(f'<line x1="{px0:.1f}" y1="{yy:.1f}" x2="{px1:.1f}" y2="{yy:.1f}" stroke="{MOCHA["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>')
            svg.append(f'<text x="{px0 - 6:.1f}" y="{yy + 4:.1f}" text-anchor="end" fill="{MOCHA["overlay1"]}" font-family="{MONO}" font-size="10.5">{yv:.2f}</text>')

        ng = len(groups)
        gw = pw / max(ng, 1)
        for gi, (glabel, bars) in enumerate(groups):
            gx = px0 + gi * gw
            nb = len(bars)
            pad_g = gw * 0.14
            bw = (gw - 2 * pad_g) / max(nb, 1) - 3.0
            for bi, (_, val, col) in enumerate(bars):
                bx = gx + pad_g + bi * (bw + 3.0)
                bh = max(2.0, min(val / max(y_max, 1e-6), 1.0) * ph)
                by = py1 - bh
                svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.93"/>')
                if nb <= 3:
                    svg.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="{col}" font-family="{MONO}" font-size="9.5" font-weight="600">{val:.3f}</text>')
            svg.append(f'<text x="{gx + gw / 2:.1f}" y="{py1 + 18:.1f}" text-anchor="middle" fill="{MOCHA["subtext1"]}" font-family="{FONT}" font-size="11" font-weight="600">{escape(glabel)}</text>')

    # Panel 1: User History Length
    cx, cy = _card(0, 0, "1. History Length Buckets (Cold NDCG@20)", "Light (25-40) -> Super-Heavy (201+): does Ridge underfit?")
    hl_d = dis["by_history_length"]
    hl_groups = []
    for bk in ("25-40", "41-90", "91-200", "201+"):
        hl_groups.append((bk, [
            ("Pure Audio", hl_d[bk]["pure_audio"]["ndcg@20"], MOCHA["teal"]),
            ("Flagship cap=2", hl_d[bk]["p6f_clap2_flagship_cap2"]["ndcg@20"], MOCHA["blue"]),
            ("Peak", hl_d[bk]["p6f_clap2_peak"]["ndcg@20"], MOCHA["green"]),
        ]))
    hl_max = max(v for _, bs in hl_groups for _, v, _ in bs) * 1.18
    _grouped_bars(cx, cy, hl_groups, y_max=max(0.20, math.ceil(hl_max * 20) / 20), legend=[("Pure Audio", MOCHA["teal"]), ("Flagship cap=2", MOCHA["blue"]), ("Peak", MOCHA["green"])])

    # Panel 2: Genre Entropy / Eclecticism Quartiles (Linear Ridge vs Local kNN vs Multi-Cluster vs Flagship)
    cx, cy = _card(1, 0, "2. Genre Entropy Quartiles (Q1 -> Q4 Eclectic)", "Linear EB-Ridge beats Local kNN & Multi-Cluster at all entropies")
    ed = dis["by_genre_entropy_quartiles"]
    e_groups = []
    for qk, qlbl in (("Q1_mono_genre", "Q1 Mono"), ("Q2_low_ent", "Q2 Low"), ("Q3_multi_genre", "Q3 Multi"), ("Q4_hyper_eclectic", "Q4 Eclectic")):
        e_groups.append((qlbl, [
            ("EB-Ridge", ed[qk]["probe_linear_eb_ridge"]["ndcg@20"], MOCHA["peach"]),
            ("Local kNN", ed[qk]["probe_local_knn10"]["ndcg@20"], MOCHA["mauve"]),
            ("Multi-Clust", ed[qk]["probe_multicluster_k3"]["ndcg@20"], MOCHA["yellow"]),
            ("Flagship", ed[qk]["p6f_clap2_flagship_cap2"]["ndcg@20"], MOCHA["blue"]),
        ]))
    e_max = max(v for _, bs in e_groups for _, v, _ in bs) * 1.20
    _grouped_bars(cx, cy, e_groups, y_max=max(0.20, math.ceil(e_max * 20) / 20), legend=[("Linear Ridge", MOCHA["peach"]), ("Local kNN", MOCHA["mauve"]), ("Multi-Clust", MOCHA["yellow"]), ("Flagship", MOCHA["blue"])])

    # Panel 3: Undergroundness / Mean Track Popularity Quartiles
    cx, cy = _card(2, 0, "3. User Undergroundness (Q1 Obscure -> Q4 Pop)", "Cold NDCG@20 by user mean log-popularity tier")
    pd_q = dis["by_popularity_quartiles"]
    p_groups = []
    for qk, qlbl in (("Q1_most_obscure", "Q1 Obscure"), ("Q2_niche", "Q2 Niche"), ("Q3_popular", "Q3 Pop"), ("Q4_mainstream", "Q4 Main")):
        p_groups.append((qlbl, [
            ("Pure Audio", pd_q[qk]["pure_audio"]["ndcg@20"], MOCHA["teal"]),
            ("EASE^R (40k)", pd_q[qk]["ease_r"]["ndcg@20"], MOCHA["peach"]),
            ("Flagship cap=2", pd_q[qk]["p6f_clap2_flagship_cap2"]["ndcg@20"], MOCHA["blue"]),
        ]))
    p_max = max(v for _, bs in p_groups for _, v, _ in bs) * 1.18
    _grouped_bars(cx, cy, p_groups, y_max=max(0.20, math.ceil(p_max * 20) / 20), legend=[("Pure Audio", MOCHA["teal"]), ("EASE^R (40k)", MOCHA["peach"]), ("Flagship cap=2", MOCHA["blue"])])

    # Panel 4: Dominant Macro-Genre (Horizontal grouped bars)
    cx, cy = _card(0, 1, "4. Performance by Dominant Macro-Genre", "Cold NDCG@20 across all 6 catalog macro-genres")
    gd = dis["by_macro_genre"]
    g_order = sorted(gd.keys(), key=lambda g: gd[g]["p6f_clap2_flagship_cap2"]["ndcg@20"])
    g_short = {
        "electronic": "Electronic",
        "hiphop_rnb": "Hip-Hop/R&B",
        "jazz_classical_world": "Jazz/Class/Wld",
        "metal_punk": "Metal/Punk",
        "pop": "Pop",
        "rock_indie": "Rock/Indie",
    }
    px0, px1 = cx + 114.0, cx + card_w - 58.0
    py0, py1 = cy + 84.0, cy + card_h - 32.0
    pw, ph = px1 - px0, py1 - py0
    g_xmax = max(
        max(gd[g]["p6f_clap2_flagship_cap2"]["ndcg@20"], gd[g]["pure_audio"]["ndcg@20"], gd[g]["ease_r"]["ndcg@20"])
        for g in g_order
    ) * 1.18
    g_xmax = max(0.20, math.ceil(g_xmax * 20) / 20)

    # Legend
    lx = cx + 18.0
    for lname, lcol in [("Flagship cap=2", MOCHA["blue"]), ("Pure Audio", MOCHA["teal"]), ("EASE^R (40k)", MOCHA["peach"])]:
        svg.append(f'<rect x="{lx:.1f}" y="{cy + 60:.1f}" width="10" height="10" rx="2" fill="{lcol}"/>')
        svg.append(f'<text x="{lx + 14:.1f}" y="{cy + 69:.1f}" fill="{MOCHA["subtext1"]}" font-family="{FONT}" font-size="11">{lname}</text>')
        lx += 116.0

    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        tx = px0 + frac * pw
        svg.append(f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" stroke="{MOCHA["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>')
        svg.append(f'<text x="{tx:.1f}" y="{py1 + 16:.1f}" text-anchor="middle" fill="{MOCHA["overlay1"]}" font-family="{MONO}" font-size="10.5">{g_xmax * frac:.2f}</text>')

    slot = ph / max(len(g_order), 1)
    for gi, g in enumerate(g_order):
        gy = py0 + gi * slot
        n_g = gd[g]["n_users"]
        svg.append(f'<text x="{px0 - 8:.1f}" y="{gy + slot * 0.45:.1f}" text-anchor="end" fill="{MOCHA["text"]}" font-family="{FONT}" font-size="11.5" font-weight="600">{escape(g_short[g])}</text>')
        svg.append(f'<text x="{px0 - 8:.1f}" y="{gy + slot * 0.76:.1f}" text-anchor="end" fill="{MOCHA["overlay1"]}" font-family="{MONO}" font-size="10">n={n_g}</text>')
        vals = [
            (gd[g]["p6f_clap2_flagship_cap2"]["ndcg@20"], MOCHA["blue"], True),
            (gd[g]["pure_audio"]["ndcg@20"], MOCHA["teal"], False),
            (gd[g]["ease_r"]["ndcg@20"], MOCHA["peach"], False),
        ]
        bh = max(7.0, (slot - 14.0) / 3.0)
        for bi, (val, col, show_v) in enumerate(vals):
            by = gy + 4.0 + bi * (bh + 2.0)
            bw = max(2.0, (val / g_xmax) * pw)
            svg.append(f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.92"/>')
            if show_v:
                svg.append(f'<text x="{px0 + bw + 5:.1f}" y="{by + bh - 1:.1f}" fill="{col}" font-family="{MONO}" font-size="10.5" font-weight="700">{val:.3f}</text>')

    # Panel 5: Stage-1 Recall@K + Stage-1 vs Stage-2 Headroom Waterfall
    cx, cy = _card(1, 1, "5. Stage-1 Retrieval vs Stage-2 Reranking Headroom", "Where is the remaining NDCG@20 ceiling?", border=MOCHA["blue"])
    dec_u = hdr["decomposition_unconstrained"]
    dec_c = hdr["decomposition_cap2"]

    # Top half: Stage-1 Recall@K curve
    rx0, rx1 = cx + 52.0, cx + card_w - 24.0
    ry0, ry1 = cy + 74.0, cy + 230.0
    rw, rh = rx1 - rx0, ry1 - ry0
    ks_plot = [20, 50, 100, 200, 500, 1000]
    rvals = [hdr["stage1_recall_at_k"][f"recall@{k}"]["mean"] for k in ks_plot]
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = ry1 - frac * rh
        svg.append(f'<line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx1:.1f}" y2="{yy:.1f}" stroke="{MOCHA["surface0"]}" stroke-width="1" stroke-dasharray="3,4"/>')
        svg.append(f'<text x="{rx0 - 6:.1f}" y="{yy + 4:.1f}" text-anchor="end" fill="{MOCHA["overlay1"]}" font-family="{MONO}" font-size="10">{frac:.2f}</text>')
    pts = []
    for i, (k, rv) in enumerate(zip(ks_plot, rvals)):
        px = rx0 + (i / (len(ks_plot) - 1)) * rw
        py = ry1 - rv * rh
        pts.append((px, py, k, rv))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
    svg.append(f'<polyline points="{poly}" fill="none" stroke="{MOCHA["sky"]}" stroke-width="3"/>')
    for px, py, k, rv in pts:
        col = MOCHA["yellow"] if k == 200 else MOCHA["sky"]
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{5.5 if k == 200 else 4.0}" fill="{col}"/>')
        svg.append(f'<text x="{px:.1f}" y="{py - 9:.1f}" text-anchor="middle" fill="{col}" font-family="{MONO}" font-size="10.5" font-weight="700">{rv:.3f}</text>')
        svg.append(f'<text x="{px:.1f}" y="{ry1 + 15:.1f}" text-anchor="middle" fill="{MOCHA["subtext1"]}" font-family="{MONO}" font-size="10">@{k}</text>')
    svg.append(f'<text x="{rx0:.1f}" y="{ry0 - 6:.1f}" fill="{MOCHA["sky"]}" font-family="{FONT}" font-size="11" font-weight="600">Stage-1 Recall@K (Top-200 highlighted)</text>')

    # Bottom half: Stacked Headroom Bar (Current -> Stage-2 Gap -> Stage-1 Miss)
    by_base = cy + 278.0
    bar_x0, bar_w = cx + 22.0, card_w - 44.0
    for row_i, (lbl, cur_v, or_v, cur_col) in enumerate([
        ("Peak (cap=None)", dec_u["stage2_ndcg@20"], dec_u["oracle_top200_ndcg@20"], MOCHA["green"]),
        ("Flagship (cap=2)", dec_c["stage2_cap2_ndcg@20"], dec_c["oracle_top200_cap2_ndcg@20"], MOCHA["blue"]),
    ]):
        ry = by_base + row_i * 78.0
        s2_gap = max(or_v - cur_v, 0.0)
        s1_miss = max(1.0 - or_v, 0.0)
        w1 = cur_v * bar_w
        w2 = s2_gap * bar_w
        w3 = s1_miss * bar_w
        svg.append(f'<text x="{bar_x0:.1f}" y="{ry:.1f}" fill="{MOCHA["text"]}" font-family="{FONT}" font-size="12" font-weight="600">{lbl}: Achieved {cur_v:.4f} / Oracle@200 {or_v:.4f} ({100*cur_v/max(or_v,1e-8):.1f}%)</text>')
        svg.append(f'<rect x="{bar_x0:.1f}" y="{ry + 8:.1f}" width="{w1:.1f}" height="24" rx="4" fill="{cur_col}"/>')
        svg.append(f'<rect x="{bar_x0 + w1:.1f}" y="{ry + 8:.1f}" width="{w2:.1f}" height="24" fill="{MOCHA["yellow"]}" opacity="0.85"/>')
        svg.append(f'<rect x="{bar_x0 + w1 + w2:.1f}" y="{ry + 8:.1f}" width="{w3:.1f}" height="24" rx="4" fill="{MOCHA["surface1"]}"/>')
        svg.append(f'<text x="{bar_x0:.1f}" y="{ry + 48:.1f}" fill="{MOCHA["subtext0"]}" font-family="{MONO}" font-size="10.5">Stage-2 Rerank Gap: +{s2_gap:.4f}  |  Stage-1 Retrieval Miss: {s1_miss:.4f}</text>')

    # Panel 6: Bottom-Decile Autopsy & Per-User Win Rates
    cx, cy = _card(2, 1, "6. Worst-100 Autopsy & Per-User Win Rates", "Top predictors of failure (Spearman rho) & head-to-head wins", border=MOCHA["red"])
    aut = dis["bottom_decile_autopsy"]["by_cold_ndcg20"]
    tc = aut["trait_comparison"]
    sorted_traits = sorted(tc.items(), key=lambda kv: abs(kv[1]["spearman_rho"]), reverse=True)[:5]
    t_labels = {
        "train_test_audio_cos": "Train-Test Audio Cos",
        "mean_test_log_pop": "Test Track Popularity",
        "mean_test_art_pop": "Test Artist Popularity",
        "mean_train_log_pop": "User Popularity Tier",
        "audio_dispersion": "Audio Taste Dispersion",
        "genre_entropy": "Genre Entropy",
        "hist_len": "History Length",
        "n_test_tracks": "Held-Out Test Count",
        "n_test_artists": "Held-Out Artist Count",
        "n_train_artists": "Train Artist Count",
        "top_artist_share": "Top Artist Share",
    }
    svg.append(f'<text x="{cx + 18:.1f}" y="{cy + 74:.1f}" fill="{MOCHA["red"]}" font-family="{FONT}" font-size="12" font-weight="700">Strongest Predictors of Cold NDCG@20 (n=1,000)</text>')
    for i, (tk, tv) in enumerate(sorted_traits):
        ry = cy + 86.0 + i * 33.0
        rho = tv["spearman_rho"]
        col = MOCHA["green"] if rho > 0 else MOCHA["red"]
        svg.append(f'<rect x="{cx + 18:.1f}" y="{ry:.1f}" width="{card_w - 36:.1f}" height="27" rx="6" fill="{MOCHA["surface0"]}" opacity="0.6"/>')
        svg.append(f'<text x="{cx + 28:.1f}" y="{ry + 18:.1f}" fill="{MOCHA["text"]}" font-family="{FONT}" font-size="11.5">{escape(t_labels.get(tk, tk))}</text>')
        svg.append(f'<text x="{cx + card_w - 115:.1f}" y="{ry + 18:.1f}" text-anchor="end" fill="{MOCHA["subtext0"]}" font-family="{MONO}" font-size="10.5">w100={tv["worst100_mean"]:.2f} vs b100={tv["best100_mean"]:.2f}</text>')
        svg.append(f'<text x="{cx + card_w - 26:.1f}" y="{ry + 18:.1f}" text-anchor="end" fill="{col}" font-family="{MONO}" font-size="12" font-weight="700">{rho:+.3f}</text>')

    # Bottom section of Panel 6: Per-User Win Rates (Flagship cap=2)
    wr_all = results["win_rates_flagship_cap2"]
    wr_300 = results["win_rates_flagship_cap2_300_commercial"]
    svg.append(f'<text x="{cx + 18:.1f}" y="{cy + 270:.1f}" fill="{MOCHA["green"]}" font-family="{FONT}" font-size="12" font-weight="700">Per-User Win Rate: Flagship (cap=2) Cold NDCG@20 / AUC</text>')
    wr_rows = [
        ("vs Tidal v2 (300-user full-seed)", wr_300.get("tidal_v2", {})),
        ("vs YTM Radio+Rel (300-user)", wr_300.get("ytm_radio_plus_related", {})),
        ("vs Deezer Radio (1,000 users)", wr_all.get("deezer_radio", {})),
        ("vs Pure Audio (1,000 users)", wr_all.get("pure_audio", {})),
        ("vs Phase 6e +Art (1,000 users)", wr_all.get("p6e_art_coh", {})),
    ]
    for i, (lbl, wd) in enumerate(wr_rows):
        ry = cy + 282.0 + i * 32.0
        nd_wr = (wd.get("ndcg@20") or {}).get("win_rate_nontie_pct", 0.0)
        auc_wr = (wd.get("roc_auc") or {}).get("win_rate_all_pct", 0.0)
        svg.append(f'<rect x="{cx + 18:.1f}" y="{ry:.1f}" width="{card_w - 36:.1f}" height="26" rx="6" fill="{MOCHA["surface0"]}" opacity="0.5"/>')
        svg.append(f'<text x="{cx + 28:.1f}" y="{ry + 17:.1f}" fill="{MOCHA["subtext1"]}" font-family="{FONT}" font-size="11.5">{escape(lbl)}</text>')
        svg.append(f'<text x="{cx + card_w - 26:.1f}" y="{ry + 17:.1f}" text-anchor="end" fill="{MOCHA["green"]}" font-family="{MONO}" font-size="11.5" font-weight="700">NDCG {nd_wr:.1f}% | AUC {auc_wr:.1f}%</text>')

    svg.append("</svg>")
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = out_p.with_suffix(".tmp.svg")
    tmp_svg.write_text("\n".join(svg), encoding="utf-8")
    try:
        subprocess.run(["rsvg-convert", "-w", "2400", "-o", str(out_p), str(tmp_svg)], check=True)
    finally:
        tmp_svg.unlink(missing_ok=True)
    return out_p


# ---------------------------------------------------------------------------
# 7. End-to-End 1,000-User Benchmark Runner
# ---------------------------------------------------------------------------


def run_bench_1k_p6(
    bench_dir: Path,
    *,
    seed: int = 7,
    fetch_commercial_missing: bool = True,
    commercial_budget_s: float = 240.0,
    chart_out_path: Path | None = None,
) -> dict:
    """Run full 1,000-user zero-leakage stress test + failure dissection -> `results_1k_p6.json`."""
    t_start = time.time()
    configure_cpu_threads(torch_threads=8, blas_threads=16)

    cache_dir = bench_dir / "bench_1k_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ext_npz = bench_dir / "external_lb_100k.npz"
    if not ext_npz.exists():
        raise FileNotFoundError(f"Missing {ext_npz}")

    pack_ref = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    held_r6_indices = np.asarray(pack_ref.held_r6_indices, dtype=np.int64)
    cat_meta, track_genre_probs, _track_dom_genre = load_catalog_meta_and_genres(bench_dir)
    arts = canonicalize_entity_artist_ids(
        np.asarray(pack_ref.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    held_r6_set = {int(x) for x in held_r6_indices}
    N = pack_ref.N
    mix_db = pack_ref.dynamics[:, 8]

    log.info("=== STEP 1: Strict Zero-Leakage 1,000-User Split & Filtered 40,956-User Train Set ===")
    eval_users, eval_orig_ids, split_summary = sample_stratified_1k_users(
        ext_npz, held_r6_indices, seed=2026, track_artist_id_override=arts
    )
    train_npz = cache_dir / "ext_lb_train_40k.npz"
    train_meta = write_filtered_external_train_npz(
        ext_npz, eval_orig_ids, train_npz, track_artist_id_override=arts
    )
    train_user_pop = train_meta["train_user_pop"]
    train_play_sum = train_meta["train_play_sum"]
    n_train_users = int(train_meta["n_train_track_users"])
    assert train_meta["zero_overlap_verified"] and len(eval_users) == 1000
    log.info("Split verified: %s | train_users=%d (0 overlap!)", json.dumps(split_summary), n_train_users)

    # Long-tail mask strictly from the 40,956 train users
    pop_score_tr = train_user_pop.astype(np.float64) + 0.01 * np.log1p(train_play_sum)
    long_tail_mask = pop_score_tr <= float(np.median(pop_score_tr))

    # Neutral diversity embeddings and 16 taste clusters
    neutral_emb = np.asarray(pack_ref.mu_mid, dtype=np.float32)
    neutral_emb = neutral_emb / (np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8)
    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)

    user_cluster_dists: list[np.ndarray] = []
    user_genre_dists: list[np.ndarray] = []
    for u in eval_users:
        idxs, w = u["c_train_items"]
        p_cl = np.zeros(K_CLUSTERS, dtype=np.float64)
        for ti, wi in zip(idxs, w):
            p_cl[int(cluster_ids[int(ti)])] += float(wi)
        p_cl /= max(p_cl.sum(), 1e-12)
        user_cluster_dists.append(p_cl)

        w_n = w / (w.sum() + 1e-8)
        p_gn = (track_genre_probs[idxs] * w_n[:, None]).sum(axis=0).astype(np.float64)
        p_gn /= max(p_gn.sum(), 1e-12)
        user_genre_dists.append(p_gn)

    # 2. Build whitened multi-teacher audio views + CLAP2-L
    log.info("=== STEP 2: Building Whitened Multi-Teacher Audio Views + CLAP2-L ===")
    views, _ = build_multiteacher_audio_views(bench_dir, pack_ref, seed=seed)
    clap2_3 = np.asarray(np.load(bench_dir / "embeddings_v2" / "clap2_l.npy", mmap_mode="r"), dtype=np.float32)
    clap2_views, clap2_health = whiten_clap2_views(clap2_3, mix_db, seed=seed)
    views.update(clap2_views)

    # Carve out 300 internal validation users BEFORE fitting CF projectors / EB precisions so `beta` tuning is strictly out-of-sample!
    val_users_int = sample_external_unseen_artist_users(train_npz, arts, n_users=300, seed=seed + 777)
    val_user_ids = np.array(sorted({int(u["user_idx"]) for u in val_users_int}), dtype=np.int64)
    train_fit_npz = cache_dir / "ext_lb_train_fit_no_val.npz"
    write_filtered_external_train_npz(
        train_npz, val_user_ids, train_fit_npz, track_artist_id_override=arts
    )
    val_items = [u["train_items"] for u in val_users_int]
    val_tgts = [u["test_tracks"] for u in val_users_int]
    val_seen_arts = [u["seen_artists"] for u in val_users_int]
    # Expand seen artist IDs -> seen TRACK indices (never pass artist IDs into a length-N track mask!)
    val_seen_tracks = [
        set(np.where(np.isin(arts, list(sa)))[0].tolist()) | {int(x) for x in items[0]}
        for items, sa in zip(val_items, val_seen_arts)
    ]

    # 3. Refit ALL CF Projectors strictly on `ext_lb_train_fit_no_val.npz` (disjoint from BOTH 1k eval AND 300 internal val users!)
    log.info("=== STEP 3: Refitting Zero-Leakage CF Projectors (p6f+CLAP2-L & p6e) on Train-Fit Users (Val Excluded) ===")
    proj_cache_p = cache_dir / "projectors_1k_val_disjoint.npz"
    expected_proj_fp = compute_projector_cache_fingerprint(eval_orig_ids, val_user_ids, arts, held_r6_indices)
    cached_proj = load_validated_projector_cache(
        proj_cache_p,
        expected_fp=expected_proj_fp,
        expected_eval_orig_ids=eval_orig_ids,
        expected_val_user_ids=val_user_ids,
    )
    if cached_proj is not None:
        log.info("Loading verified zero-leakage projectors from %s (fp=%s)", proj_cache_p.name, expected_proj_fp[:12])
        cf_c2_main_s = cached_proj["cf_c2_main_s"]
        cf_c2_main_m = cached_proj["cf_c2_main_m"]
        cf_c2_r6_s = cached_proj["cf_c2_r6_s"]
        cf_c2_r6_m = cached_proj["cf_c2_r6_m"]
        cf_p6e_main_s = cached_proj["cf_p6e_main_s"]
        cf_p6e_main_m = cached_proj["cf_p6e_main_m"]
        cf_p6e_r6_s = cached_proj["cf_p6e_r6_s"]
        cf_p6e_r6_m = cached_proj["cf_p6e_r6_m"]
    else:
        cf_inputs_c2 = [
            views["mu_s"], views["mu_m"], views["mu_st"],
            views["mert_s"], views["mert_m"], views["mert_std"],
            views["clap2_s"], views["clap2_m"], views["clap2_st"],
            views["omar_w"], views["stems_w"], pack_ref.dynamics_w,
        ]
        anchor_c2 = (0, 1, 3, 6)

        ext_rdlae_m = build_external_rdlae_fease_cf_pairs_and_svd(
            train_fit_npz, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=384, seed=seed
        )
        _, raw = train_attentive_stats_cf_projector(
            cf_inputs_c2, ext_rdlae_m["pairs"], ext_rdlae_m["weights"], arts,
            anchor_indices=anchor_c2, svd_target=ext_rdlae_m["svd_target"], svd_mask=ext_rdlae_m["svd_mask"],
            proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed,
        )
        cf_c2_main_s = pca_whiten_embeddings(raw, eps_ratio=0.005, power=0.5)
        cf_c2_main_m = pca_whiten_embeddings(raw, eps_ratio=0.04, power=0.5)
        assert check_embedding_health(cf_c2_main_s, raw_loudness=mix_db, seed=seed)["ok"]

        r6_held_artists = {int(arts[t]) for t in held_r6_set if 0 <= t < N}
        r6_cf_exclude_tracks = {i for i in range(N) if int(arts[i]) in r6_held_artists} | held_r6_set

        ext_rdlae_r6 = build_external_rdlae_fease_cf_pairs_and_svd(
            train_fit_npz, exclude_track_ids=r6_cf_exclude_tracks, exclude_artist_ids=r6_held_artists,
            ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
            top_k_per_track=35, svd_dim=384, seed=seed + 10,
        )
        _, raw_r6 = train_attentive_stats_cf_projector(
            cf_inputs_c2, ext_rdlae_r6["pairs"], ext_rdlae_r6["weights"], arts,
            anchor_indices=anchor_c2, svd_target=ext_rdlae_r6["svd_target"], svd_mask=ext_rdlae_r6["svd_mask"],
            proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed + 10,
        )
        cf_c2_r6_s = pca_whiten_embeddings(raw_r6, eps_ratio=0.005, power=0.5)
        cf_c2_r6_m = pca_whiten_embeddings(raw_r6, eps_ratio=0.04, power=0.5)
        assert check_embedding_health(cf_c2_r6_s, raw_loudness=mix_db, seed=seed + 10)["ok"]

        # Phase 6e baseline projector (vanilla external EASE^R pairs + CLAP-free inputs)
        cf_inputs_p6e = [
            views["mu_s"], views["mu_m"], views["mu_st"],
            views["mert_s"], views["mert_m"], views["mert_std"],
            views["omar_w"], views["stems_w"], pack_ref.dynamics_w,
        ]
        anchor_p6e = (0, 1, 3)

        ext_ease_m = build_external_ease_cf_pairs_and_svd(train_fit_npz, ease_l2=25.0, top_k_per_track=35, svd_dim=384, seed=seed)
        _, raw_e = train_attentive_stats_cf_projector(
            cf_inputs_p6e, ext_ease_m["pairs"], ext_ease_m["weights"], arts,
            anchor_indices=anchor_p6e, svd_target=ext_ease_m["svd_target"], svd_mask=ext_ease_m["svd_mask"],
            proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed,
        )
        cf_p6e_main_s = pca_whiten_embeddings(raw_e, eps_ratio=0.005, power=0.5)
        cf_p6e_main_m = pca_whiten_embeddings(raw_e, eps_ratio=0.04, power=0.5)

        ext_ease_r6 = build_external_ease_cf_pairs_and_svd(
            train_fit_npz, exclude_track_ids=r6_cf_exclude_tracks, ease_l2=25.0, top_k_per_track=35, svd_dim=384, seed=seed + 10
        )
        _, raw_e_r6 = train_attentive_stats_cf_projector(
            cf_inputs_p6e, ext_ease_r6["pairs"], ext_ease_r6["weights"], arts,
            anchor_indices=anchor_p6e, svd_target=ext_ease_r6["svd_target"], svd_mask=ext_ease_r6["svd_mask"],
            proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed + 10,
        )
        cf_p6e_r6_s = pca_whiten_embeddings(raw_e_r6, eps_ratio=0.005, power=0.5)
        cf_p6e_r6_m = pca_whiten_embeddings(raw_e_r6, eps_ratio=0.04, power=0.5)

        tmp_p = proj_cache_p.with_name(f".tmp_{proj_cache_p.name}")
        np.savez_compressed(
            tmp_p,
            cf_c2_main_s=cf_c2_main_s.astype(np.float16),
            cf_c2_main_m=cf_c2_main_m.astype(np.float16),
            cf_c2_r6_s=cf_c2_r6_s.astype(np.float16),
            cf_c2_r6_m=cf_c2_r6_m.astype(np.float16),
            cf_p6e_main_s=cf_p6e_main_s.astype(np.float16),
            cf_p6e_main_m=cf_p6e_main_m.astype(np.float16),
            cf_p6e_r6_s=cf_p6e_r6_s.astype(np.float16),
            cf_p6e_r6_m=cf_p6e_r6_m.astype(np.float16),
            eval_orig_ids=np.asarray(eval_orig_ids, dtype=np.int64),
            val_user_ids=np.asarray(val_user_ids, dtype=np.int64),
            split_artist_fp=np.frombuffer(expected_proj_fp.encode("utf-8"), dtype=np.uint8),
        )
        os.replace(tmp_p, proj_cache_p)

    r_cf_c2_m_s = compute_csls_hubness(cf_c2_main_s, 20)
    r_cf_c2_m_m = compute_csls_hubness(cf_c2_main_m, 20)
    r_cf_c2_r_s = compute_csls_hubness(cf_c2_r6_s, 20)
    r_cf_c2_r_m = compute_csls_hubness(cf_c2_r6_m, 20)
    r_cf_p6e_m_s = compute_csls_hubness(cf_p6e_main_s, 20)
    r_cf_p6e_m_m = compute_csls_hubness(cf_p6e_main_m, 20)
    r_cf_p6e_r_s = compute_csls_hubness(cf_p6e_r6_s, 20)
    r_cf_p6e_r_m = compute_csls_hubness(cf_p6e_r6_m, 20)

    # 4. Fit EB-Ridge precisions strictly on `train_fit_npz` (val users excluded!)
    log.info("=== STEP 4: Refitting EB-Ridge Precisions, Out-of-Sample Val Tuning & ListNetRerankerMLP ===")

    r6_held_artists_all = {int(arts[t]) for t in held_r6_set if 0 <= t < N}
    r6_exclude_all = {i for i in range(N) if int(arts[i]) in r6_held_artists_all} | held_r6_set

    precs_main = {
        "cf_s": fit_external_taste_precision(cf_c2_main_s, train_fit_npz, max_users=25000, seed=seed),
        "cf_m": fit_external_taste_precision(cf_c2_main_m, train_fit_npz, max_users=25000, seed=seed),
        "mu_s": fit_external_taste_precision(views["mu_s"], train_fit_npz, max_users=25000, seed=seed),
        "mu_m": fit_external_taste_precision(views["mu_m"], train_fit_npz, max_users=25000, seed=seed),
        "mert_s": fit_external_taste_precision(views["mert_s"], train_fit_npz, max_users=25000, seed=seed),
        "clap2_s": fit_external_taste_precision(views["clap2_s"], train_fit_npz, max_users=25000, seed=seed),
    }
    precs_r6 = {
        "cf_s": fit_external_taste_precision(cf_c2_r6_s, train_fit_npz, exclude_track_ids=r6_exclude_all, max_users=25000, seed=seed + 10),
        "cf_m": fit_external_taste_precision(cf_c2_r6_m, train_fit_npz, exclude_track_ids=r6_exclude_all, max_users=25000, seed=seed + 10),
        "mu_s": fit_external_taste_precision(views["mu_s"], train_fit_npz, exclude_track_ids=r6_exclude_all, max_users=25000, seed=seed + 10),
        "mu_m": fit_external_taste_precision(views["mu_m"], train_fit_npz, exclude_track_ids=r6_exclude_all, max_users=25000, seed=seed + 10),
        "mert_s": fit_external_taste_precision(views["mert_s"], train_fit_npz, exclude_track_ids=r6_exclude_all, max_users=25000, seed=seed + 10),
        "clap2_s": fit_external_taste_precision(views["clap2_s"], train_fit_npz, exclude_track_ids=r6_exclude_all, max_users=25000, seed=seed + 10),
    }

    EB_MIX = 0.50
    K_TOP = 200
    c_train_items = [u["c_train_items"] for u in eval_users]
    r6_train_items = [u["r6_train_items"] for u in eval_users]
    U_eval = len(eval_users)

    # --- 5. Score all baselines & EigenRhythm models on all 1,000 eval users ---
    log.info("=== STEP 5: Scoring All Baselines & EigenRhythm Models Across 1,000 Eval Users ===")
    scores_cold: dict[str, np.ndarray] = {}
    scores_r6: dict[str, np.ndarray | None] = {}

    # 5a. Popularity
    pop_vec = pop_score_tr.astype(np.float32)
    scores_cold["popularity"] = np.broadcast_to(pop_vec[None, :], (U_eval, N)).copy()
    pop_r6 = pop_vec.copy()
    if r6_exclude_all:
        pop_r6[sorted(r6_exclude_all)] = 0.0
    scores_r6["popularity"] = np.broadcast_to(pop_r6[None, :], (U_eval, N)).copy()

    # 5b. EASE^R & Hybrid Audio-EASE^R (fit strictly on 40,956 train users!)
    best_easer_l2, easer_l2_grid = tune_external_easer_l2(train_npz, val_users_int, arts)
    log.info("Tuned EASE^R L2 on 40k train users: %.1f (%s)", best_easer_l2, easer_l2_grid)
    B_main, _ = fit_external_easer_B(train_npz, l2_reg=best_easer_l2)
    B_r6, _ = fit_external_easer_B(train_npz, exclude_track_ids=r6_exclude_all, l2_reg=best_easer_l2)

    X_eval_c = np.zeros((U_eval, N), dtype=np.float32)
    X_eval_r6 = np.zeros((U_eval, N), dtype=np.float32)
    for ui in range(U_eval):
        idxs, w = c_train_items[ui]
        X_eval_c[ui, idxs] = w
        r_idxs, r_w = r6_train_items[ui]
        X_eval_r6[ui, r_idxs] = r_w

    easer_c = (X_eval_c @ B_main).astype(np.float32)
    easer_r6 = (X_eval_r6 @ B_r6).astype(np.float32)
    assert np.allclose(easer_r6[:, held_r6_indices], 0.0, atol=1e-6), "EASE^R R6 leakage!"
    scores_cold["ease_r"] = easer_c
    scores_r6["ease_r"] = easer_r6
    del B_main, B_r6

    train_warm_main = pop_score_tr > 0
    train_warm_r6 = train_warm_main.copy()
    if r6_exclude_all:
        train_warm_r6[list(r6_exclude_all)] = False
    hyb_cfg = HybridAudioEASERConfig(easer_l2=best_easer_l2)
    scores_cold["hybrid_audio_easer"] = HybridAudioEASER(hyb_cfg).fit_predict(
        X_eval_c, views["mu_s"], precomputed_cf_scores=easer_c, train_warm_mask=train_warm_main
    )
    scores_r6["hybrid_audio_easer"] = HybridAudioEASER(hyb_cfg).fit_predict(
        X_eval_r6, views["mu_s"], precomputed_cf_scores=easer_r6, train_warm_mask=train_warm_r6
    )

    # 5c. Pure Audio (MuLan+MERT+CLAP2-L+OMAR+stems, ZERO CF anywhere!)
    def _pure_audio_specs():
        return [
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.30, w_local=0.15, w_csls=0.12),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.07),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.11, w_local=0.06),
            UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.09, w_local=0.05),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.025),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.025),
        ]

    u_pa = EigenRhythmUnifiedV3(_pure_audio_specs(), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=0.0))
    scores_cold["pure_audio"] = u_pa.score(c_train_items, arts)
    scores_r6["pure_audio"] = u_pa.score(r6_train_items, arts)

    # 5d. Phase 6e (1-track & +art_coh)
    def _p6e_specs(cfs, rcfs, cfm, rcfm):
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.17, w_csls=0.17),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.09, w_local=0.04, w_csls=0.04),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.09, w_local=0.04, w_csls=0.04),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.03, w_local=0.02),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.01),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.01),
        ]

    u_p6e_m = EigenRhythmUnifiedV3(_p6e_specs(cf_p6e_main_s, r_cf_p6e_m_s, cf_p6e_main_m, r_cf_p6e_m_m), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=0.0))
    u_p6e_r = EigenRhythmUnifiedV3(_p6e_specs(cf_p6e_r6_s, r_cf_p6e_r_s, cf_p6e_r6_m, r_cf_p6e_r_m), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=0.0))
    p6e_1t_c, p6e_art_c = u_p6e_m.score_components(c_train_items, arts, compute_artist_coherence=True)
    p6e_1t_r, p6e_art_r = u_p6e_r.score_components(r6_train_items, arts, compute_artist_coherence=True)
    vt_e, va_e = u_p6e_m.score_components(val_items, arts, compute_artist_coherence=True)
    beta_p6e, _ = tune_artist_coherence_beta_internal(vt_e, va_e, val_tgts, val_seen_tracks, beta_grid=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55))
    scores_cold["p6e_1track"] = p6e_1t_c
    scores_r6["p6e_1track"] = p6e_1t_r
    scores_cold["p6e_art_coh"] = zscore_rows(p6e_1t_c) + beta_p6e * zscore_rows(p6e_art_c)
    scores_r6["p6e_art_coh"] = zscore_rows(p6e_1t_r) + beta_p6e * zscore_rows(p6e_art_r)

    # 5e. Phase 6f + CLAP2-L Stage-1 (1-track & +art_coh) + Stage-2 Reranker (1-track, Flagship cap=2, Max-Div cap=1, Peak)
    def _c2_specs(cfs, rcfs, cfm, rcfm, pm):
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.16, w_csls=0.16, eb_prec=pm.get("cf_s")),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.08, w_local=0.04, w_csls=0.04, eb_prec=pm.get("cf_m")),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.08, w_local=0.04, w_csls=0.03, eb_prec=pm.get("mu_s")),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03, eb_prec=pm.get("mu_m")),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.04, w_local=0.02, eb_prec=pm.get("mert_s")),
            UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.03, w_local=0.02, eb_prec=pm.get("clap2_s")),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.005),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.005),
        ]

    u_c2_m = EigenRhythmUnifiedV3(_c2_specs(cf_c2_main_s, r_cf_c2_m_s, cf_c2_main_m, r_cf_c2_m_m, precs_main), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX))
    u_c2_r = EigenRhythmUnifiedV3(_c2_specs(cf_c2_r6_s, r_cf_c2_r_s, cf_c2_r6_m, r_cf_c2_r_m, precs_r6), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX))
    c2_s1_1t_c, c2_art_c = u_c2_m.score_components(c_train_items, arts, compute_artist_coherence=True)
    c2_s1_1t_r, c2_art_r = u_c2_r.score_components(r6_train_items, arts, compute_artist_coherence=True)
    vt_c2, va_c2 = u_c2_m.score_components(val_items, arts, compute_artist_coherence=True)
    beta_c2, _ = tune_artist_coherence_beta_internal(vt_c2, va_c2, val_tgts, val_seen_tracks, beta_grid=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55))
    c2_s1_coh_c = zscore_rows(c2_s1_1t_c) + beta_c2 * zscore_rows(c2_art_c)
    c2_s1_coh_r = zscore_rows(c2_s1_1t_r) + beta_c2 * zscore_rows(c2_art_r)
    log.info("Internal val tuned artist-coherence betas: p6e=%.2f, p6f+CLAP2=%.2f", beta_p6e, beta_c2)

    v_dict_m = {
        "cf_s": cf_c2_main_s, "r_cf_s": r_cf_c2_m_s,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
    }
    v_dict_r = {**v_dict_m, "cf_s": cf_c2_r6_s, "r_cf_s": r_cf_c2_r_s}

    mlp_1m, mlp_am, n_rr_m = _train_reranker_pair_ext(
        train_npz, v_dict_m, arts, precs=precs_main, eb_mix=EB_MIX,
        clap2_views=(views["clap2_s"], views["r_clap2_s"], precs_main["clap2_s"]),
        n_users=3500, top_k=K_TOP, seed=seed,
    )
    mlp_1r, mlp_ar, n_rr_r = _train_reranker_pair_ext(
        train_npz, v_dict_r, arts, precs=precs_r6, eb_mix=EB_MIX,
        clap2_views=(views["clap2_s"], views["r_clap2_s"], precs_r6["clap2_s"]),
        exclude_track_ids=r6_exclude_all, n_users=3000, top_k=K_TOP, seed=seed + 10,
    )
    log.info("Trained zero-leakage ListNetRerankerMLP on %d main / %d R6 train users", n_rr_m, n_rr_r)

    def _build_eval_cands(bc: np.ndarray, br: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        cc, rc = [], []
        for ui, u in enumerate(eval_users):
            seen_arr = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
            cc.append(fast_rank_subset(bc[ui], np.where(~np.isin(arts, seen_arr))[0], top_k=K_TOP))
            rc.append(fast_rank_subset(br[ui], held_r6_indices, top_k=K_TOP))
        return cc, rc

    def _cat_rr(u_items, cands, base_sc, vd, pm, *, include_art: bool) -> np.ndarray:
        Xb, _ = build_top_k_rerank_features(
            u_items, cands, base_sc, vd, arts, precs=pm, eb_mix=EB_MIX, include_artist_features=include_art
        )
        Xc, _ = build_clap2_extra_rerank_features(
            u_items, cands, views["clap2_s"], views["r_clap2_s"], vd["mu_s"], arts,
            clap2_prec=pm.get("clap2_s"), eb_mix=EB_MIX, include_artist_features=include_art,
        )
        return np.concatenate([Xb, Xc], axis=2)

    cc_1, rc_1 = _build_eval_cands(c2_s1_1t_c, c2_s1_1t_r)
    c2_rr1_c = splice_top_k_scores(c2_s1_1t_c, cc_1, predict_listnet_reranker(mlp_1m, _cat_rr(c_train_items, cc_1, c2_s1_1t_c, v_dict_m, precs_main, include_art=False)), alpha=0.55)
    c2_rr1_r = splice_top_k_scores(c2_s1_1t_r, rc_1, predict_listnet_reranker(mlp_1r, _cat_rr(r6_train_items, rc_1, c2_s1_1t_r, v_dict_r, precs_r6, include_art=False)), alpha=0.25)

    cc_a, rc_a = _build_eval_cands(c2_s1_coh_c, c2_s1_coh_r)
    c2_rra_c = splice_top_k_scores(c2_s1_coh_c, cc_a, predict_listnet_reranker(mlp_am, _cat_rr(c_train_items, cc_a, c2_s1_coh_c, v_dict_m, precs_main, include_art=True)), alpha=0.75)
    c2_rra_r = splice_top_k_scores(c2_s1_coh_r, rc_a, predict_listnet_reranker(mlp_ar, _cat_rr(r6_train_items, rc_a, c2_s1_coh_r, v_dict_r, precs_r6, include_art=True)), alpha=0.45)

    scores_cold["p6f_clap2_stage1_1track"] = c2_s1_1t_c
    scores_r6["p6f_clap2_stage1_1track"] = c2_s1_1t_r
    scores_cold["p6f_clap2_1track_rr"] = c2_rr1_c
    scores_r6["p6f_clap2_1track_rr"] = c2_rr1_r
    scores_cold["p6f_clap2_flagship_cap2"] = c2_rra_c
    scores_r6["p6f_clap2_flagship_cap2"] = c2_rra_r
    scores_cold["p6f_clap2_maxdiv_cap1"] = c2_rra_c
    scores_r6["p6f_clap2_maxdiv_cap1"] = c2_rra_r
    scores_cold["p6f_clap2_peak"] = c2_rra_c
    scores_r6["p6f_clap2_peak"] = c2_rra_r

    # 5f. Diagnostic User-Modeling Probes (Single Linear EB-Ridge vs Local kNN vs Multi-Cluster K=3)
    log.info("=== STEP 6: Running Eclectic User-Modeling Diagnostic Probes (Linear Ridge vs Local kNN vs Multi-Cluster) ===")
    W_cf = fast_ridge_weights_for_view(cf_c2_main_s, c_train_items, arts, prec_mat=precs_main["cf_s"], eb_mix=EB_MIX)
    W_mu = fast_ridge_weights_for_view(views["mu_s"], c_train_items, arts, prec_mat=precs_main["mu_s"], eb_mix=EB_MIX)
    W_c2 = fast_ridge_weights_for_view(views["clap2_s"], c_train_items, arts, prec_mat=precs_main["clap2_s"], eb_mix=EB_MIX)
    probe_ridge = (0.65 * zscore_rows(W_cf @ cf_c2_main_s.T) + 0.20 * zscore_rows(W_mu @ views["mu_s"].T) + 0.15 * zscore_rows(W_c2 @ views["clap2_s"].T)).astype(np.float32)
    probe_knn10 = (0.65 * score_local_knn_probe(cf_c2_main_s, r_cf_c2_m_s, c_train_items, k=10) + 0.20 * score_local_knn_probe(views["mu_s"], views["r_mu_s"], c_train_items, k=10) + 0.15 * score_local_knn_probe(views["clap2_s"], views["r_clap2_s"], c_train_items, k=10)).astype(np.float32)
    probe_mc3 = (0.65 * score_multicluster_maxsim(cf_c2_main_s, r_cf_c2_m_s, c_train_items, k_clusters=3, seed=seed) + 0.20 * score_multicluster_maxsim(views["mu_s"], views["r_mu_s"], c_train_items, k_clusters=3, seed=seed) + 0.15 * score_multicluster_maxsim(views["clap2_s"], views["r_clap2_s"], c_train_items, k_clusters=3, seed=seed)).astype(np.float32)
    probe_v3_mc = (zscore_rows(c2_s1_coh_c) + 0.22 * zscore_rows(probe_mc3)).astype(np.float32)

    scores_cold["probe_linear_eb_ridge"] = probe_ridge
    scores_r6["probe_linear_eb_ridge"] = None
    scores_cold["probe_local_knn10"] = probe_knn10
    scores_r6["probe_local_knn10"] = None
    scores_cold["probe_multicluster_k3"] = probe_mc3
    scores_r6["probe_multicluster_k3"] = None
    scores_cold["probe_v3_plus_multicluster"] = probe_v3_mc
    scores_r6["probe_v3_plus_multicluster"] = None

    # 5g. Commercial APIs (Deezer 100% across 1,000 users; YTM & Tidal full top-5 coverage on 300-user subset + overlay on all 1k)
    log.info("=== STEP 7: Commercial API Evaluation (Deezer Radio, YTM Radio/+Related, Tidal v2) ===")
    sub300_idx = select_stratified_commercial_subset(eval_users, n_per_tier=100)
    dz_cache, ytm_cache, tidal_cache, api_cov_stats = supplement_commercial_caches_for_subset(
        bench_dir, cache_dir, eval_users, sub300_idx, cat_meta,
        top_k_seeds=5, max_wall_seconds=commercial_budget_s, fetch_missing=fetch_commercial_missing,
    )
    ytm_matcher = CatalogMatcher(cat_meta)
    tidal_matcher = CatalogMatcher(cat_meta, isrc_by_track_id=tidal_cache.get("isrc_by_track_id") or {})

    dz_c = np.zeros((U_eval, N), dtype=np.float32)
    dz_r = np.zeros((U_eval, N), dtype=np.float32)
    ytm_c = np.zeros((U_eval, N), dtype=np.float32)
    ytm_r = np.zeros((U_eval, N), dtype=np.float32)
    ytm_rel_c = np.zeros((U_eval, N), dtype=np.float32)
    ytm_rel_r = np.zeros((U_eval, N), dtype=np.float32)
    td_c = np.zeros((U_eval, N), dtype=np.float32)
    td_r = np.zeros((U_eval, N), dtype=np.float32)

    for ui, u in enumerate(eval_users):
        wt_c = {int(i): float(w) for i, w in zip(*u["c_train_items"])}
        wt_r = {int(i): float(w) for i, w in zip(*u["r6_train_items"])}
        for ti, s in map_deezer_scores(wt_c, cat_meta, dz_cache).items():
            dz_c[ui, ti] = s
        for ti, s in map_deezer_scores(wt_r, cat_meta, dz_cache).items():
            dz_r[ui, ti] = s
        for ti, s in map_ytm_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_c[ui, ti] = s
        for ti, s in map_ytm_scores(wt_r, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_r[ui, ti] = s
        for ti, s in map_ytm_plus_related_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_rel_c[ui, ti] = s
        for ti, s in map_ytm_plus_related_scores(wt_r, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            ytm_rel_r[ui, ti] = s
        for ti, s in map_tidal_scores(wt_c, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            td_c[ui, ti] = s
        for ti, s in map_tidal_scores(wt_r, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            td_r[ui, ti] = s

    scores_cold["deezer_radio"] = dz_c
    scores_r6["deezer_radio"] = dz_r
    scores_cold["ytm_radio"] = ytm_c
    scores_r6["ytm_radio"] = ytm_r
    scores_cold["ytm_radio_plus_related"] = ytm_rel_c
    scores_r6["ytm_radio_plus_related"] = ytm_rel_r
    scores_cold["tidal_v2"] = td_c
    scores_r6["tidal_v2"] = td_r

    # --- 6. Evaluate Full Metric Suite across all 1,000 users & 300-user Commercial Subset ---
    log.info("=== STEP 8: Computing Full 1,000-User Metrics + 95% Bootstrap CIs ===")
    model_specs: list[tuple[str, int | None, bool]] = [
        ("popularity", None, True),
        ("ease_r", None, True),
        ("hybrid_audio_easer", None, False),
        ("pure_audio", None, False),
        ("p6e_1track", None, False),
        ("p6e_art_coh", None, False),
        ("p6f_clap2_stage1_1track", None, False),
        ("p6f_clap2_1track_rr", None, False),
        ("p6f_clap2_flagship_cap2", 2, False),
        ("p6f_clap2_maxdiv_cap1", 1, False),
        ("p6f_clap2_peak", None, False),
        ("deezer_radio", None, True),
        ("ytm_radio", None, True),
        ("ytm_radio_plus_related", None, True),
        ("tidal_v2", None, True),
        ("probe_linear_eb_ridge", None, False),
        ("probe_local_knn10", None, False),
        ("probe_multicluster_k3", None, False),
        ("probe_v3_plus_multicluster", 2, False),
    ]

    models_1k: dict[str, dict] = {}
    per_user_1k: dict[str, dict[str, np.ndarray]] = {}
    for mname, cap, tb in model_specs:
        summary, pu = evaluate_model_1k(
            eval_users,
            scores_cold[mname],
            scores_r6[mname],
            track_artist_id=arts,
            neutral_emb=neutral_emb,
            train_user_pop=train_user_pop,
            train_play_sum=train_play_sum,
            n_train_users=n_train_users,
            long_tail_mask=long_tail_mask,
            held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids,
            user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs,
            user_genre_dists=user_genre_dists,
            max_per_artist=cap,
            tiebreak_zeros=tb,
            n_boot=1000,
            seed=seed,
        )
        models_1k[mname] = summary
        per_user_1k[mname] = pu
        cd = summary["cold_unseen_artist"]
        div = summary["diversity_and_catalog"]
        r6_v = summary.get("zero_play_r6", {}).get("ndcg@20", {}).get("mean", 0.0)
        log.info(
            "  %-28s | cold=%.4f auc=%.4f ap=%.4f mrr=%.4f | h20=%.3f r50=%.4f | stk=%.4f ips=%.4f lt=%.4f r6=%.4f | ua=%.2f ild=%.4f cov=%.1f%% gini=%.3f",
            mname, cd["ndcg@20"]["mean"], cd["roc_auc"]["mean"], cd["pr_auc"]["mean"], cd["mrr"]["mean"],
            cd["hit@20"]["mean"], cd["recall@50"]["mean"],
            summary["sticky_p3"]["ndcg@20"]["mean"], summary["ips_cold"]["ndcg@20"]["mean"],
            summary["long_tail"]["ndcg@20"]["mean"], r6_v,
            div["unique_artists@20"]["mean"], div["ild@20"]["mean"],
            div["catalog_coverage@20_pct"], div["gini@20"],
        )

    # 300-user full-seed commercial subset table
    models_300_comm: dict[str, dict] = {}
    for mname, cap, tb in (
        ("deezer_radio", None, True),
        ("ytm_radio", None, True),
        ("ytm_radio_plus_related", None, True),
        ("tidal_v2", None, True),
        ("pure_audio", None, False),
        ("ease_r", None, True),
        ("p6e_art_coh", None, False),
        ("p6f_clap2_1track_rr", None, False),
        ("p6f_clap2_flagship_cap2", 2, False),
        ("p6f_clap2_maxdiv_cap1", 1, False),
        ("p6f_clap2_peak", None, False),
    ):
        s300, _ = evaluate_model_1k(
            eval_users,
            scores_cold[mname],
            scores_r6[mname],
            track_artist_id=arts,
            neutral_emb=neutral_emb,
            train_user_pop=train_user_pop,
            train_play_sum=train_play_sum,
            n_train_users=n_train_users,
            long_tail_mask=long_tail_mask,
            held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids,
            user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs,
            user_genre_dists=user_genre_dists,
            max_per_artist=cap,
            tiebreak_zeros=tb,
            subset_indices=sub300_idx,
            n_boot=1000,
            seed=seed,
        )
        models_300_comm[mname] = s300

    # Per-user win rates
    competitors = ["tidal_v2", "ytm_radio", "ytm_radio_plus_related", "deezer_radio", "pure_audio", "p6e_1track", "p6e_art_coh", "ease_r", "hybrid_audio_easer"]
    win_flag_1k = {c: compute_win_rates(per_user_1k["p6f_clap2_flagship_cap2"], per_user_1k[c], seed=seed) for c in competitors}
    win_peak_1k = {c: compute_win_rates(per_user_1k["p6f_clap2_peak"], per_user_1k[c], seed=seed) for c in competitors}
    win_flag_300 = {c: compute_win_rates(per_user_1k["p6f_clap2_flagship_cap2"], per_user_1k[c], subset_indices=sub300_idx, seed=seed) for c in competitors}
    win_peak_300 = {c: compute_win_rates(per_user_1k["p6f_clap2_peak"], per_user_1k[c], subset_indices=sub300_idx, seed=seed) for c in competitors}

    # --- 7. Stage-1 vs Stage-2 Headroom + Multi-Cluster Stage-1 Recall Probe + 6-Axis Failure Dissection ---
    log.info("=== STEP 9: Stage-1 vs Stage-2 Headroom & 6-Axis Failure-Mode Dissection ===")
    headroom, headroom_pu = compute_stage1_stage2_headroom(
        eval_users, c2_s1_1t_c, c2_s1_coh_c, c2_rr1_c, c2_rra_c, arts, n_boot=1000, seed=seed
    )
    # Also measure Stage-1 Recall@200 of `probe_v3_plus_multicluster` vs `c2_s1_coh_c`
    mc_r200_vals = []
    for ui, u in enumerate(eval_users):
        seen_arr = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
        cand = np.where(~np.isin(arts, seen_arr))[0]
        top200_mc = fast_rank_subset(probe_v3_mc[ui], cand, top_k=200)
        mc_r200_vals.append(sum(1 for x in top200_mc if int(x) in u["c_test_tracks"]) / len(u["c_test_tracks"]))
    headroom["multicluster_stage1_probe"] = {
        "stage1_coh_recall@200": headroom["flagship_art_coh"]["stage1_recall_at_k"]["recall@200"],
        "stage1_coh_plus_multicluster_recall@200": bootstrap_ci(mc_r200_vals, n_boot=1000, seed=seed),
    }

    traits = compute_user_traits(eval_users, views["mu_s"], train_user_pop, arts, track_genre_probs)
    dissection = run_failure_mode_dissection(eval_users, traits, per_user_1k, headroom_pu)

    results = {
        "protocol": {
            "catalog_tracks": int(N),
            "n_eval_users": int(U_eval),
            "n_train_users": int(n_train_users),
            "excluded_corpus_users_upstream": int(split_summary["excluded_corpus_users_upstream"]),
            "zero_user_overlap_verified": True,
            "strict_r6_heldout_tracks": len(held_r6_indices),
            "split_summary": split_summary,
            "tuning": {
                "easer_best_l2": best_easer_l2,
                "easer_l2_grid": easer_l2_grid,
                "p6e_art_coh_beta": beta_p6e,
                "p6f_clap2_art_coh_beta": beta_c2,
                "reranker_train_users_main": n_rr_m,
                "reranker_train_users_r6": n_rr_r,
            },
            "commercial_api_coverage": api_cov_stats,
            "clap2_health": clap2_health,
            "wall_seconds": round(time.time() - t_start, 1),
        },
        "models_1k": models_1k,
        "models_300_commercial_subset": models_300_comm,
        "win_rates_flagship_cap2": win_flag_1k,
        "win_rates_peak": win_peak_1k,
        "win_rates_flagship_cap2_300_commercial": win_flag_300,
        "win_rates_peak_300_commercial": win_peak_300,
        "stage1_vs_stage2_headroom": headroom,
        "failure_mode_dissection": dissection,
    }

    out_json = bench_dir / "results_1k_p6.json"
    _atomic_write_json(out_json, results)
    log.info("Wrote %s (wall=%.1fs)", out_json, results["protocol"]["wall_seconds"])

    if chart_out_path is not None:
        make_failure_audit_chart(results, chart_out_path)
        log.info("Rendered failure-audit chart -> %s", chart_out_path)

    return results


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="1,000-user zero-leakage stress test & failure dissection on bench_p6")
    ap.add_argument("--bench-dir", default="/home/q/Development/Projects/music-discovery/data/bench_p6")
    ap.add_argument("--chart-out", default="docs/charts/bench_1k_failure_audit.png")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-fetch-commercial", action="store_true")
    ap.add_argument("--commercial-budget-s", type=float, default=240.0)
    args = ap.parse_args()

    run_bench_1k_p6(
        Path(args.bench_dir),
        seed=args.seed,
        fetch_commercial_missing=not args.no_fetch_commercial,
        commercial_budget_s=args.commercial_budget_s,
        chart_out_path=Path(args.chart_out) if args.chart_out else None,
    )


if __name__ == "__main__":
    main()
