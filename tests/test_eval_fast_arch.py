"""Parity, cache-invalidation, fail-closed mutant, and real-data smoke tests for `#611` eval fast architecture."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.bench_1k_p6 import (
    evaluate_model_1k,
    evaluate_model_1k_multi_cap,
)
from eigenrhythm.bench.eval_emb_cache import (
    BaselineCacheError,
    BaselineScoreCache,
    EmbeddingCacheError,
    SharedEmbeddingStore,
    compute_embedding_cache_key,
    file_sha256,
    files_manifest_sha256,
    track_list_sha256,
)
from eigenrhythm.bench.eval_fast_scoring import (
    batched_ease_score,
    batched_full_radio_grid_search,
    batched_top_k_indices,
    batched_tune_beta_shrunk,
    batched_tune_splice_alpha,
)
from eigenrhythm.bench.eval_suite import (
    UserData,
    bootstrap_ci,
    fast_roc_auc,
    make_cold_artist_split,
    make_temporal_split,
    rank_metrics_from_top,
)
from eigenrhythm.bench.eval_p6b import rank_subset_tiebreak
from eigenrhythm.bench.fast_eval import (
    compute_top_k_diversity,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k,
)
from eigenrhythm.bench.phase6g import _tune_splice_alpha_internal
from eigenrhythm.bench.underground_1k import MACRO_GENRES
from eigenrhythm.bench.underground_1k.evaluate import (
    combine_track_and_artist_coherence,
    compute_gini,
    compute_novelty_at_k,
    evaluate_ug1k_model,
    evaluate_ug1k_model_multi_cap,
    extended_rank_metrics,
    fast_pr_auc,
    genre_calibration_kl,
    tune_beta_shrunk_internal,
)
from eigenrhythm.bench.v2_suite import (
    _finalize_amp_outputs_fp32,
    _resolve_amp_autocast_dtype,
    extract_catalog_embeddings_torch,
    extract_or_load_catalog_embeddings_torch,
    load_sqlite_catalog_keys_and_chunks,
    resolve_effective_amp_precision,
)
from eigenrhythm.model.reranker_v1 import splice_top_k_scores

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_ROOT = Path("/home/q/Development/Projects/music-discovery/data")


def _load_script_module(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_ug1k_corpus(*, n_tracks: int = 360, n_artists: int = 90, n_users: int = 32, seed: int = 19) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    arts = np.arange(n_tracks, dtype=np.int64) % n_artists
    rng.shuffle(arts)
    track_genre_id = rng.integers(0, len(MACRO_GENRES), size=n_tracks, dtype=np.int64)
    is_ultra_ug = rng.random(n_tracks) < 0.45
    long_tail_mask = rng.random(n_tracks) < 0.50
    held_r6_artists = set(range(n_artists - 15, n_artists))
    held_r6_arr = np.flatnonzero(np.isin(arts, list(held_r6_artists))).astype(np.int64)
    held_r6_set = {int(x) for x in held_r6_arr}

    users = []
    t_splits = []
    c_splits = []
    c_sticky = []
    r6_test = []
    r6_seen_artists = []
    user_genre_dists = []
    c_user_genre_dists = []

    for ui in range(n_users):
        # Sample 30-50 events across tracks
        n_ev = int(rng.integers(32, 48))
        chosen_tracks = rng.choice(n_tracks, size=n_ev, replace=True)
        events = [(int(1_700_000_000 + ei * 600), int(t)) for ei, t in enumerate(chosen_tracks)]
        u = UserData(
            user_name=f"u_{ui}",
            genre_bucket=MACRO_GENRES[ui % len(MACRO_GENRES)],
            listens=events,
        )
        users.append(u)
        tsp = make_temporal_split(u.listens)
        csp = make_cold_artist_split(u.listens, arts, seed=seed + ui)
        t_splits.append(tsp)
        c_splits.append(csp)
        # Mark half of cold test tracks as sticky
        st = {t for idx_t, t in enumerate(sorted(csp.test_tracks)) if idx_t % 2 == 0}
        c_sticky.append(st)
        # R6 test tracks from held_r6_arr
        u_r6 = {int(x) for x in rng.choice(held_r6_arr, size=min(4, len(held_r6_arr)), replace=False)}
        r6_test.append(u_r6)
        r6_seen_artists.append({int(arts[t]) for t in csp.seen_artists if t < n_tracks} & set(range(n_artists - 15)))
        gd = np.full(len(MACRO_GENRES), 1.0 / len(MACRO_GENRES), dtype=np.float64)
        user_genre_dists.append(gd)
        c_user_genre_dists.append(gd)

    neutral = rng.standard_normal((n_tracks, 32)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8

    corpus = {
        "N": n_tracks,
        "A": n_artists,
        "U": n_users,
        "track_artist_id": arts,
        "track_genre_id": track_genre_id,
        "is_ultra_ug": is_ultra_ug,
        "users": users,
        "api_indices": list(range(0, n_users, 2)),
        "t_splits": t_splits,
        "c_splits": c_splits,
        "held_r6_set": held_r6_set,
        "held_r6_artists": held_r6_artists,
        "held_r6_arr": held_r6_arr,
        "c_sticky_test_tracks": c_sticky,
        "r6_test_tracks": r6_test,
        "r6_seen_artists": r6_seen_artists,
        "train_user_pop": rng.integers(1, 20, size=n_tracks).astype(np.float64),
        "global_train_plays": rng.integers(1, 50, size=n_tracks).astype(np.float64),
        "ext_track_plays": rng.integers(1, 100, size=n_tracks).astype(np.float64),
        "long_tail_mask": long_tail_mask,
        "user_genre_dists": user_genre_dists,
        "c_user_genre_dists": c_user_genre_dists,
    }
    return corpus, neutral


def _reference_evaluate_ug1k_model(
    corpus: dict,
    neutral_emb: np.ndarray,
    *,
    temporal_scores: np.ndarray,
    cold_scores: np.ndarray,
    r6_scores: np.ndarray | None,
    user_indices: list[int] | None = None,
    max_per_artist: int | None = None,
    is_sparse_api: bool = False,
    n_boot: int = 50,
    seed: int = 7,
) -> tuple[dict, dict, dict, np.ndarray]:
    """Exact pre-optimization reference loop for `evaluate_ug1k_model` (uses `np.isin` + separate sorts)."""
    N = corpus["N"]
    arts = corpus["track_artist_id"]
    track_genre_id = corpus["track_genre_id"]
    is_ultra = corpus["is_ultra_ug"]
    users = corpus["users"]
    u_idxs = user_indices if user_indices is not None else list(range(corpus["U"]))
    U_eval = len(u_idxs)
    n_genres = len(MACRO_GENRES)
    held_r6 = corpus["held_r6_arr"]

    m_cold = {k: [] for k in (
        "ndcg@20", "roc_auc", "pr_auc", "mrr",
        "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100",
        "ips_cold_ndcg@20", "long_tail_ndcg@20",
        "unique_artists@20", "ild@20", "novelty@20", "genre_calibration_kl@20",
    )}
    m_sticky = {"ndcg@20": [], "roc_auc": []}
    m_new = {k: [] for k in (
        "ndcg@20", "mrr", "hit@20", "recall@50", "long_tail_ndcg@20",
        "unique_artists@20", "ild@20", "novelty@20", "genre_calibration_kl@20",
    )}
    m_r6 = {k: [] for k in ("ndcg@20", "roc_auc", "pr_auc", "mrr", "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100")}
    per_genre = {
        g: {"cold_ndcg@20": [], "cold_roc_auc": [], "cold_pr_auc": [], "cold_hit@20": [], "cold_recall@50": [], "ips_cold_ndcg@20": [], "r6_ndcg@20": []}
        for g in MACRO_GENRES
    }
    per_tier = {
        "ultra_underground": {"cold_ndcg@20": [], "cold_roc_auc": [], "cold_hit@20": [], "cold_recall@50": []},
        "indie_underground": {"cold_ndcg@20": [], "cold_roc_auc": [], "cold_hit@20": [], "cold_recall@50": []},
    }
    cold_exposure = np.zeros(N, dtype=np.int64)
    new_exposure = np.zeros(N, dtype=np.int64)
    per_user_cold_ndcg = np.zeros(U_eval, dtype=np.float64)

    for loc_i, ui in enumerate(u_idxs):
        u = users[ui]
        g = u.genre_bucket
        sc_t = temporal_scores[loc_i if len(temporal_scores) == U_eval else ui]
        sc_c = cold_scores[loc_i if len(cold_scores) == U_eval else ui]
        tsp = corpus["t_splits"][ui]
        uh_mask = np.ones(N, dtype=bool)
        if tsp.train_tracks:
            uh_mask[list(tsp.train_tracks)] = False
        uh_idx = np.where(uh_mask)[0]
        top_nw = (
            rank_subset_tiebreak(sc_t, uh_idx, top_k=100, seed=seed + ui * 17)
            if is_sparse_api
            else fast_rank_subset_artist_capped(sc_t, uh_idx, arts, top_k=100, max_per_artist=max_per_artist)
        )
        if len(top_nw) > 0:
            np.add.at(new_exposure, top_nw[:20], 1)
        if tsp.new_test_tracks:
            rm_n = extended_rank_metrics(top_nw, tsp.new_test_tracks)
            for k in ("ndcg@20", "mrr", "hit@20", "recall@50"):
                m_new[k].append(rm_n[k])
            lt_tgts = {ti for ti in tsp.new_test_tracks if corpus["long_tail_mask"][ti]}
            if lt_tgts:
                lt_uh = uh_idx[corpus["long_tail_mask"][uh_idx]]
                top_lt = (
                    rank_subset_tiebreak(sc_t, lt_uh, top_k=50, seed=seed + ui * 19)
                    if is_sparse_api
                    else fast_rank_subset_artist_capped(sc_t, lt_uh, arts, top_k=50, max_per_artist=max_per_artist)
                )
                m_new["long_tail_ndcg@20"].append(extended_rank_metrics(top_lt, lt_tgts)["ndcg@20"])
        nw_ua, nw_ild = compute_top_k_diversity(top_nw, arts, neutral_emb, k=20)
        m_new["unique_artists@20"].append(nw_ua)
        m_new["ild@20"].append(nw_ild)
        m_new["novelty@20"].append(compute_novelty_at_k(top_nw[:20], corpus["train_user_pop"], corpus["U"]))
        m_new["genre_calibration_kl@20"].append(
            genre_calibration_kl(top_nw[:20], track_genre_id, corpus["user_genre_dists"][ui], n_genres)
        )

        csp = corpus["c_splits"][ui]
        tgts_c = csp.test_tracks
        if tgts_c:
            seen_arr = np.fromiter(csp.seen_artists, dtype=np.int64, count=len(csp.seen_artists))
            cand_c = np.where(~np.isin(arts, seen_arr))[0]
            top_c = (
                rank_subset_tiebreak(sc_c, cand_c, top_k=100, seed=seed + ui * 23)
                if is_sparse_api
                else fast_rank_subset_artist_capped(sc_c, cand_c, arts, top_k=100, max_per_artist=max_per_artist)
            )
            if len(top_c) > 0:
                np.add.at(cold_exposure, top_c[:20], 1)
            rm_c = extended_rank_metrics(top_c, tgts_c)
            tgt_arr = np.fromiter(tgts_c, dtype=np.int64, count=len(tgts_c))
            pos_mask_c = np.isin(cand_c, tgt_arr)
            auc_c = fast_roc_auc(sc_c[cand_c], pos_mask_c)
            pr_c = fast_pr_auc(sc_c[cand_c], pos_mask_c)
            ips_plays = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]
            ips_c = ips_debiased_ndcg_at_k(top_c, tgts_c, ips_plays, k=20)
            per_user_cold_ndcg[loc_i] = rm_c["ndcg@20"]
            for k in ("ndcg@20", "mrr", "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100"):
                m_cold[k].append(rm_c[k])
            m_cold["roc_auc"].append(auc_c)
            m_cold["pr_auc"].append(pr_c)
            m_cold["ips_cold_ndcg@20"].append(ips_c)
            c_ua, c_ild = compute_top_k_diversity(top_c, arts, neutral_emb, k=20)
            m_cold["unique_artists@20"].append(c_ua)
            m_cold["ild@20"].append(c_ild)
            m_cold["novelty@20"].append(compute_novelty_at_k(top_c[:20], corpus["train_user_pop"], corpus["U"]))
            m_cold["genre_calibration_kl@20"].append(
                genre_calibration_kl(top_c[:20], track_genre_id, corpus.get("c_user_genre_dists", corpus["user_genre_dists"])[ui], n_genres)
            )
            lt_c = {ti for ti in tgts_c if corpus["long_tail_mask"][ti]}
            if lt_c:
                cand_lt = cand_c[corpus["long_tail_mask"][cand_c]]
                top_lt_c = (
                    rank_subset_tiebreak(sc_c, cand_lt, top_k=50, seed=seed + ui * 29)
                    if is_sparse_api
                    else fast_rank_subset_artist_capped(sc_c, cand_lt, arts, top_k=50, max_per_artist=max_per_artist)
                )
                m_cold["long_tail_ndcg@20"].append(extended_rank_metrics(top_lt_c, lt_c)["ndcg@20"])
            st_tgts = corpus["c_sticky_test_tracks"][ui]
            if st_tgts:
                rm_st = extended_rank_metrics(top_c, st_tgts)
                st_arr = np.fromiter(st_tgts, dtype=np.int64, count=len(st_tgts))
                m_sticky["ndcg@20"].append(rm_st["ndcg@20"])
                m_sticky["roc_auc"].append(fast_roc_auc(sc_c[cand_c], np.isin(cand_c, st_arr)))
            per_genre[g]["cold_ndcg@20"].append(rm_c["ndcg@20"])
            per_genre[g]["cold_roc_auc"].append(auc_c)
            per_genre[g]["cold_pr_auc"].append(pr_c)
            per_genre[g]["cold_hit@20"].append(rm_c["hit@20"])
            per_genre[g]["cold_recall@50"].append(rm_c["recall@50"])
            per_genre[g]["ips_cold_ndcg@20"].append(ips_c)
            for tier_name, tier_mask in (("ultra_underground", is_ultra), ("indie_underground", ~is_ultra)):
                t_tgts = {ti for ti in tgts_c if tier_mask[ti]}
                if t_tgts:
                    cand_t = cand_c[tier_mask[cand_c]]
                    if len(cand_t) > len(t_tgts):
                        top_tier = (
                            rank_subset_tiebreak(sc_c, cand_t, top_k=50, seed=seed + ui * 37)
                            if is_sparse_api
                            else fast_rank_subset_artist_capped(sc_c, cand_t, arts, top_k=50, max_per_artist=max_per_artist)
                        )
                        rm_t = extended_rank_metrics(top_tier, t_tgts)
                        ta = np.fromiter(t_tgts, dtype=np.int64, count=len(t_tgts))
                        per_tier[tier_name]["cold_ndcg@20"].append(rm_t["ndcg@20"])
                        per_tier[tier_name]["cold_roc_auc"].append(fast_roc_auc(sc_c[cand_t], np.isin(cand_t, ta)))
                        per_tier[tier_name]["cold_hit@20"].append(rm_t["hit@20"])
                        per_tier[tier_name]["cold_recall@50"].append(rm_t["recall@50"])
        if r6_scores is not None and corpus["r6_test_tracks"][ui]:
            sc_r = r6_scores[loc_i if len(r6_scores) == U_eval else ui]
            r6_seen = corpus["r6_seen_artists"][ui]
            if r6_seen:
                seen_r6_arr = np.fromiter(r6_seen, dtype=np.int64, count=len(r6_seen))
                r6_pool = held_r6[~np.isin(arts[held_r6], seen_r6_arr)]
            else:
                r6_pool = held_r6
            top_r = (
                rank_subset_tiebreak(sc_r, r6_pool, top_k=100, seed=seed + ui * 31)
                if (is_sparse_api or max_per_artist is None)
                else fast_rank_subset_artist_capped(sc_r, r6_pool, arts, top_k=100, max_per_artist=max_per_artist)
            )
            rm_r = extended_rank_metrics(top_r, corpus["r6_test_tracks"][ui])
            tr_arr = np.fromiter(corpus["r6_test_tracks"][ui], dtype=np.int64, count=len(corpus["r6_test_tracks"][ui]))
            pm_r = np.isin(r6_pool, tr_arr)
            for k in ("ndcg@20", "mrr", "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100"):
                m_r6[k].append(rm_r[k])
            m_r6["roc_auc"].append(fast_roc_auc(sc_r[r6_pool], pm_r))
            m_r6["pr_auc"].append(fast_pr_auc(sc_r[r6_pool], pm_r))
            per_genre[g]["r6_ndcg@20"].append(rm_r["ndcg@20"])

    res = {
        "n_users": U_eval,
        "max_per_artist": max_per_artist,
        "cold_unseen_artist": {
            **{k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_cold.items()},
            "catalog_coverage@20": round(float(np.mean(cold_exposure > 0)), 5),
            "gini@20": round(compute_gini(cold_exposure), 5),
        },
        "cold_sticky_adoption_p3": {
            "ndcg@20": bootstrap_ci(m_sticky["ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(m_sticky["roc_auc"], n_boot=n_boot, seed=seed),
            "n_users": len(m_sticky["ndcg@20"]),
        },
        "chrono_new": {
            **{k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_new.items()},
            "catalog_coverage@20": round(float(np.mean(new_exposure > 0)), 5),
            "gini@20": round(compute_gini(new_exposure), 5),
        },
    }
    if r6_scores is not None:
        res["zero_play_cold_start"] = {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_r6.items()}
    per_g_out = {g: {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in vals.items() if v} for g, vals in per_genre.items()}
    per_t_out = {t: {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in vals.items() if v} for t, vals in per_tier.items()}
    return res, per_g_out, per_t_out, per_user_cold_ndcg


def _assert_nested_metrics_close(a, b, *, atol: float = 1e-6, path: str = "root") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict), f"{path}: type mismatch"
        assert set(a.keys()) == set(b.keys()), f"{path}: key mismatch {set(a.keys()) ^ set(b.keys())}"
        for k in a:
            _assert_nested_metrics_close(a[k], b[k], atol=atol, path=f"{path}.{k}")
    elif isinstance(a, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return
        assert abs(float(a) - float(b)) <= atol, f"{path}: {a} vs {b} (diff={abs(float(a) - float(b))})"
    elif isinstance(a, np.ndarray):
        np.testing.assert_allclose(a, b, atol=atol, rtol=0.0, equal_nan=True)
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


# ---------------------------------------------------------------------------
# 1. Shared Content-Addressed Embedding Cache Tests & Mutants
# ---------------------------------------------------------------------------


def test_embedding_cache_hit_miss_and_key_invalidation_mutants(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"checkpoint-bytes-v1")
    keys = [f"track:{i}" for i in range(8)]
    chunk_paths = [[tmp_path / f"u{i:06d}_{c}.opus" for c in range(3)] for i in range(8)]
    t_sha = track_list_sha256(keys, chunk_paths)
    base_kwargs = dict(
        ckpt_sha256=file_sha256(ckpt),
        catalog_id="ug1k",
        catalog_track_list_sha256=t_sha,
        arch_preset="encoder_v2:v2.2",
        head_set=("cf_emb", "mulan_emb", "stream_mix"),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        storage_dtype="float16",
    )
    base_key, _ = compute_embedding_cache_key(**base_kwargs)

    # Every single mutant parameter flip MUST invalidate the cache key!
    mutants = [
        {"use_ema": False},
        {"short_pad_mode": "reflect"},
        {"short_pad_mode": "zero"},
        {"strip_untrained_trajectory": False},
        {"arch_preset": "encoder_v2:v2.1"},
        {"head_set": ("cf_emb", "mulan_emb")},
        {"catalog_id": "bench_p6"},
        {"catalog_track_list_sha256": track_list_sha256(list(reversed(keys)), list(reversed(chunk_paths)))},
        {"storage_dtype": "float32"},
        {"amp_dtype": "bf16"},
        {"amp_dtype": "fp16"},
        {"cache_schema_version": "eval_emb_cache_v999"},
    ]
    for mut in mutants:
        mk, _ = compute_embedding_cache_key(**{**base_kwargs, **mut})
        assert mk != base_key, f"Mutant {mut} failed to invalidate cache key!"

    # Mutating a single byte of checkpoint file MUST change ckpt_sha256 & miss cache!
    store = SharedEmbeddingStore(tmp_path / "shared_emb_cache")
    rng = np.random.default_rng(7)
    calls = {"n": 0}

    def _fake_extract() -> dict[str, np.ndarray]:
        calls["n"] += 1
        return {
            "keys": np.asarray(keys),
            "cf_emb": rng.standard_normal((8, 3, 16)).astype(np.float32),
            "mulan_emb": rng.standard_normal((8, 3, 16)).astype(np.float32),
            "stream_mix": rng.standard_normal((8, 3, 16)).astype(np.float32),
        }

    p1, path1, hit1 = store.get_or_extract(
        ckpt_sha256=file_sha256(ckpt),
        catalog_id="ug1k",
        keys=keys,
        chunk_paths=chunk_paths,
        arch_preset="encoder_v2:v2.2",
        head_set=("cf_emb", "mulan_emb", "stream_mix"),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        extract_fn=_fake_extract,
        storage_dtype="float32",
    )
    assert not hit1 and calls["n"] == 1 and path1 is not None and path1.exists()

    # Exact second call MUST hit cache with 0.0 diff and zero extra extraction!
    p2, path2, hit2 = store.get_or_extract(
        ckpt_sha256=file_sha256(ckpt),
        catalog_id="ug1k",
        keys=keys,
        chunk_paths=chunk_paths,
        arch_preset="encoder_v2:v2.2",
        head_set=("cf_emb", "mulan_emb", "stream_mix"),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        extract_fn=_fake_extract,
        storage_dtype="float32",
    )
    assert hit2 and calls["n"] == 1 and path2 == path1
    for k in ("cf_emb", "mulan_emb", "stream_mix"):
        np.testing.assert_allclose(p1[k], p2[k], atol=0.0, rtol=0.0)

    # Flipping use_ema MUST miss cache!
    _, path3, hit3 = store.get_or_extract(
        ckpt_sha256=file_sha256(ckpt),
        catalog_id="ug1k",
        keys=keys,
        chunk_paths=chunk_paths,
        arch_preset="encoder_v2:v2.2",
        head_set=("cf_emb", "mulan_emb", "stream_mix"),
        short_pad_mode="tile",
        use_ema=False,
        strip_untrained_trajectory=True,
        extract_fn=_fake_extract,
        storage_dtype="float32",
    )
    assert not hit3 and calls["n"] == 2 and path3 != path1

    # Mutating 1 byte of checkpoint MUST miss cache!
    ckpt.write_bytes(b"checkpoint-bytes-v2")
    _, path4, hit4 = store.get_or_extract(
        ckpt_sha256=file_sha256(ckpt),
        catalog_id="ug1k",
        keys=keys,
        chunk_paths=chunk_paths,
        arch_preset="encoder_v2:v2.2",
        head_set=("cf_emb", "mulan_emb", "stream_mix"),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        extract_fn=_fake_extract,
        storage_dtype="float32",
    )
    assert not hit4 and calls["n"] == 3 and path4 != path1

    # Escape hatch `enabled=False` (`--no-emb-cache`) MUST bypass cache!
    _, _, hit5 = store.get_or_extract(
        ckpt_sha256=file_sha256(ckpt),
        catalog_id="ug1k",
        keys=keys,
        chunk_paths=chunk_paths,
        arch_preset="encoder_v2:v2.2",
        head_set=("cf_emb", "mulan_emb", "stream_mix"),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        extract_fn=_fake_extract,
        storage_dtype="float32",
        enabled=False,
    )
    assert not hit5 and calls["n"] == 4


def test_embedding_cache_corrupt_and_nan_fail_closed_mutants(tmp_path: Path) -> None:
    store = SharedEmbeddingStore(tmp_path / "cache")
    keys = [f"track:{i}" for i in range(6)]
    t_sha = track_list_sha256(keys)
    cache_key, comps = compute_embedding_cache_key(
        ckpt_sha256="a" * 64,
        catalog_id="ug1k",
        catalog_track_list_sha256=t_sha,
        arch_preset="encoder_v2",
        head_set=("cf_emb",),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        storage_dtype="float32",
    )

    # 1. NaN on SAVE must fail closed and not write any partial file
    bad_nan = {"keys": np.asarray(keys), "cf_emb": np.zeros((6, 3, 8), dtype=np.float32)}
    bad_nan["cf_emb"][2, 1, 3] = np.nan
    with pytest.raises(EmbeddingCacheError, match="Non-finite"):
        store.save(cache_key, comps, bad_nan, expected_keys=keys, storage_dtype="float32")
    npz_p, meta_p = store.entry_paths(cache_key, catalog_id="ug1k")
    assert not npz_p.exists() and not meta_p.exists()

    # 2. Float16 overflow to Inf on SAVE must fail closed
    bad_of = {"keys": np.asarray(keys), "cf_emb": np.full((6, 3, 8), 1e6, dtype=np.float32)}
    with pytest.raises(EmbeddingCacheError, match="non-finite"):
        store.save(cache_key, comps, bad_of, expected_keys=keys, storage_dtype="float16")

    # 3. Wrong track order on SAVE must fail closed
    bad_ord = {"keys": np.asarray(list(reversed(keys))), "cf_emb": np.zeros((6, 3, 8), dtype=np.float32)}
    with pytest.raises(EmbeddingCacheError, match="Track order"):
        store.save(cache_key, comps, bad_ord, expected_keys=keys, storage_dtype="float32")

    # 4. Save clean entry, then poison .npz bytes -> SHA-256 mismatch fail closed
    clean = {"keys": np.asarray(keys), "cf_emb": np.ones((6, 3, 8), dtype=np.float32)}
    store.save(cache_key, comps, clean, expected_keys=keys, storage_dtype="float32")
    orig_bytes = npz_p.read_bytes()
    npz_p.write_bytes(orig_bytes[:-16] + b"CORRUPTED_TAIL!!")
    with pytest.raises(EmbeddingCacheError, match="SHA-256 mismatch"):
        store.load(cache_key, comps, expected_keys=keys)

    # 5. Even if an attacker updates npz_sha256 after injecting NaN into NPZ, load MUST fail closed!
    poison = {"keys": np.asarray(keys), "cf_emb": np.ones((6, 3, 8), dtype=np.float32)}
    poison["cf_emb"][0, 0, 0] = np.inf
    with npz_p.open("wb") as f:
        np.savez(f, **poison)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["npz_sha256"] = file_sha256(npz_p)
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(EmbeddingCacheError, match="Non-finite"):
        store.load(cache_key, comps, expected_keys=keys)

    # 6. Missing JSON sidecar -> fail closed
    meta_p.unlink()
    with pytest.raises(EmbeddingCacheError, match="Incomplete/corrupt"):
        store.load(cache_key, comps, expected_keys=keys)


def test_amp_dtype_resolution_preserves_cpu_fp32() -> None:
    assert _resolve_amp_autocast_dtype("cpu", "bf16") == (None, None)
    assert _resolve_amp_autocast_dtype("cpu", "fp16") == (None, None)
    assert _resolve_amp_autocast_dtype("xla:0", "bf16") == ("xla", torch.bfloat16)
    assert _resolve_amp_autocast_dtype("cuda", "fp32") == (None, None)


def test_cli_scripts_expose_shared_emb_cache_flags() -> None:
    m_ind = _load_script_module("scripts/eval_v2_inductive.py", "_test_eval_v2_inductive")
    a_ind = m_ind.parse_args(["--out-dir", "/tmp/x", "--emb-cache-dir", "/tmp/c", "--no-emb-cache", "--amp-dtype", "bf16"])
    assert a_ind.emb_cache_dir == "/tmp/c" and a_ind.no_emb_cache is True and a_ind.amp_dtype == "bf16"

    m_v2 = _load_script_module("scripts/eval_encoder_v2_suite.py", "_test_eval_encoder_v2_suite")
    a_v2 = m_v2.parse_args(["--out-dir", "/tmp/x", "--emb-cache-dir", "/tmp/c", "--no-emb-cache"])
    assert a_v2.emb_cache_dir == "/tmp/c" and a_v2.no_emb_cache is True

    m_tx = _load_script_module("scripts/eval_tastexfmr_v22_suite.py", "_test_eval_tastexfmr_v22_suite")
    a_tx = m_tx.parse_args(["--emb-cache-dir", "/tmp/c", "--no-emb-cache", "--encoder-ckpt", "/tmp/e.pt"])
    assert a_tx.emb_cache_dir == "/tmp/c" and a_tx.no_emb_cache is True and a_tx.encoder_ckpt == "/tmp/e.pt"


# ---------------------------------------------------------------------------
# 2. Underground-1K Vectorized Scoring & Multi-Cap Parity (<= 1e-6) + Mutants
# ---------------------------------------------------------------------------


def test_batched_ease_score_parity_and_speed() -> None:
    rng = np.random.default_rng(42)
    N, U = 800, 96
    # Realistic EASE^R weight scale (small off-diagonal entries, zero diagonal)
    B = (rng.standard_normal((N, N)) * 0.02).astype(np.float32)
    np.fill_diagonal(B, 0.0)
    items = [
        (rng.choice(N, size=int(rng.integers(5, 35)), replace=False).astype(np.int64),
         rng.uniform(0.5, 4.0, size=1).astype(np.float32))
        for _ in range(U)
    ]
    items = [(idxs, rng.uniform(0.5, 4.0, size=len(idxs)).astype(np.float32)) for idxs, _ in items]

    ref = np.zeros((U, N), dtype=np.float32)
    for ui, (idxs, w) in enumerate(items):
        if len(idxs) > 0:
            ref[ui] = (w.astype(np.float32) @ B[idxs]).astype(np.float32)

    fast = batched_ease_score(B, items, n_tracks=N, batch_users=32, device="cpu")
    max_diff = float(np.max(np.abs(ref - fast)))
    assert max_diff <= 1e-6, f"batched_ease_score drift {max_diff} > 1e-6"


def test_ug1k_tune_beta_shrunk_parity_and_nan_fail_closed() -> None:
    rng = np.random.default_rng(11)
    U, N, A = 40, 400, 80
    arts = np.arange(N, dtype=np.int64) % A
    tr = rng.standard_normal((U, N)).astype(np.float32)
    ar = rng.standard_normal((U, N)).astype(np.float32)
    val_seen = [set(rng.choice(N, size=15, replace=False).tolist()) for _ in range(U)]
    val_tgts = [set(rng.choice(list(set(range(N)) - val_seen[ui]), size=4, replace=False).tolist()) for ui in range(U)]
    beta_grid = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55)

    # Exact reference loop
    ref_scores: dict[float, float] = {}
    ref_best_b, ref_best_v = 0.0, -1.0
    for b in beta_grid:
        comb = combine_track_and_artist_coherence(tr, ar, arts, beta=b, tau=2.0)
        nds = []
        for ui in range(U):
            uh = np.ones(N, dtype=bool)
            uh[list(val_seen[ui])] = False
            top = fast_rank_subset(comb[ui], np.where(uh)[0], top_k=20)
            nds.append(extended_rank_metrics(top, val_tgts[ui])["ndcg@20"])
        vm = float(np.mean(nds))
        ref_scores[float(b)] = round(vm, 5)
        if vm > ref_best_v:
            ref_best_v = vm
            ref_best_b = float(b)

    fast_b, fast_scores = tune_beta_shrunk_internal(tr, ar, arts, val_tgts, val_seen, beta_grid=beta_grid, tau=2.0)
    assert fast_b == ref_best_b
    for b in beta_grid:
        assert abs(fast_scores[b] - ref_scores[b]) <= 1e-6

    # NaN mutant MUST fail closed!
    tr_nan = tr.copy()
    tr_nan[3, 7] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        batched_tune_beta_shrunk(tr_nan, ar, arts, val_tgts, val_seen)


@pytest.mark.parametrize("is_sparse", [False, True])
def test_ug1k_evaluate_multi_cap_parity_and_mutants(is_sparse: bool) -> None:
    corpus, neutral = _make_synthetic_ug1k_corpus(n_tracks=360, n_artists=90, n_users=28, seed=23)
    rng = np.random.default_rng(101)
    U, N = corpus["U"], corpus["N"]
    sc_t = rng.standard_normal((U, N)).astype(np.float32)
    sc_c = rng.standard_normal((U, N)).astype(np.float32)
    sc_r = rng.standard_normal((U, N)).astype(np.float32)
    if is_sparse:
        sc_t[rng.random((U, N)) < 0.85] = 0.0
        sc_c[rng.random((U, N)) < 0.85] = 0.0
        sc_r[rng.random((U, N)) < 0.85] = 0.0

    caps = [2, 1, None]
    main_fast, sub_fast = evaluate_ug1k_model_multi_cap(
        corpus,
        neutral,
        temporal_scores=sc_t,
        cold_scores=sc_c,
        r6_scores=sc_r,
        max_per_artist_list=caps,
        subset_indices=corpus["api_indices"],
        is_sparse_api=is_sparse,
        n_boot=50,
        seed=7,
    )

    for cap in caps:
        ref_main = _reference_evaluate_ug1k_model(
            corpus, neutral, temporal_scores=sc_t, cold_scores=sc_c, r6_scores=sc_r,
            max_per_artist=cap, is_sparse_api=is_sparse, n_boot=50, seed=7,
        )
        _assert_nested_metrics_close(main_fast[cap][0], ref_main[0], atol=1e-6, path=f"ug1k.main.cap{cap}")
        _assert_nested_metrics_close(main_fast[cap][1], ref_main[1], atol=1e-6, path=f"ug1k.pg.cap{cap}")
        _assert_nested_metrics_close(main_fast[cap][2], ref_main[2], atol=1e-6, path=f"ug1k.pt.cap{cap}")
        np.testing.assert_allclose(main_fast[cap][3], ref_main[3], atol=1e-6, rtol=0.0)

        ref_sub = _reference_evaluate_ug1k_model(
            corpus, neutral, temporal_scores=sc_t, cold_scores=sc_c, r6_scores=sc_r,
            user_indices=corpus["api_indices"], max_per_artist=cap, is_sparse_api=is_sparse, n_boot=50, seed=7,
        )
        _assert_nested_metrics_close(sub_fast[cap][0], ref_sub[0], atol=1e-6, path=f"ug1k.sub.cap{cap}")
        np.testing.assert_allclose(sub_fast[cap][3], ref_sub[3], atol=1e-6, rtol=0.0)

    # Gaussian noise sanity check (AUC ~ 0.50 on random noise)
    if not is_sparse:
        auc_mean = float(main_fast[2][0]["cold_unseen_artist"]["roc_auc"]["mean"])
        assert 0.40 <= auc_mean <= 0.60, f"Unexpected noise AUC: {auc_mean}"

    # NaN fail-closed mutant
    sc_bad = sc_c.copy()
    sc_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_ug1k_model(
            corpus, neutral, temporal_scores=sc_t, cold_scores=sc_bad, r6_scores=sc_r,
            max_per_artist=2, is_sparse_api=is_sparse, n_boot=20, seed=7,
        )


# ---------------------------------------------------------------------------
# 3. Phase 6g & Bench-1K Vectorized Scoring & Multi-Cap Parity (<= 1e-6)
# ---------------------------------------------------------------------------


def test_phase6g_tune_splice_alpha_and_full_radio_parity() -> None:
    rng = np.random.default_rng(31)
    U, N, A, K = 36, 700, 120, 80
    arts = np.arange(N, dtype=np.int64) % A
    rng.shuffle(arts)
    held_r6 = np.arange(0, 120, dtype=np.int64)
    base_sc = rng.standard_normal((U, N)).astype(np.float32)
    val_cands = [rng.choice(N, size=K, replace=False).astype(np.int64) for _ in range(U)]
    val_preds = rng.standard_normal((U, K)).astype(np.float32)
    val_users = []
    for _ in range(U):
        seen_a = set(rng.choice(A, size=15, replace=False).tolist())
        unseen_tracks = np.flatnonzero(~np.isin(arts, list(seen_a)))
        c_tgts = set(rng.choice(unseen_tracks, size=6, replace=False).tolist())
        r6_tgts = set(rng.choice(held_r6, size=4, replace=False).tolist())
        val_users.append({"c_seen_artists": seen_a, "c_test_tracks": c_tgts, "r6_test_tracks": r6_tgts})

    alpha_grid = (0.35, 0.50, 0.65, 0.80, 0.90, 1.00)
    for is_r6, cap in ((False, 2), (False, None), (True, 2), (True, None)):
        # Reference full-matrix splice loop
        ref_best_a, ref_best_obj = alpha_grid[0], -1.0
        ref_res = {}
        for a in alpha_grid:
            sp = splice_top_k_scores(base_sc, val_cands, val_preds, alpha=a)
            nd_u, nd_c = [], []
            for ui, u in enumerate(val_users):
                if is_r6:
                    tgts, cand = u["r6_test_tracks"], held_r6
                else:
                    tgts = u["c_test_tracks"]
                    cand = np.flatnonzero(~np.isin(arts, list(u["c_seen_artists"])))
                nd_u.append(rank_metrics_from_top(fast_rank_subset(sp[ui], cand, top_k=20), tgts, k_ndcg=20, k_rec=20)["ndcg"])
                if cap is not None:
                    nd_c.append(rank_metrics_from_top(fast_rank_subset_artist_capped(sp[ui], cand, arts, top_k=20, max_per_artist=cap), tgts, k_ndcg=20, k_rec=20)["ndcg"])
            mu = float(np.mean(nd_u))
            mc = float(np.mean(nd_c)) if nd_c else mu
            obj = 0.5 * mu + 0.5 * mc
            ref_res[f"{a:.2f}"] = round(obj, 5)
            if obj > ref_best_obj:
                ref_best_obj, ref_best_a = obj, float(a)

        fast_a, fast_res = _tune_splice_alpha_internal(
            base_sc, val_cands, val_preds, val_users, arts,
            is_r6=is_r6, held_r6_indices=held_r6 if is_r6 else None, max_per_artist=cap, alpha_grid=alpha_grid,
        )
        assert fast_a == ref_best_a
        for k_a in ref_res:
            assert abs(fast_res[k_a] - ref_res[k_a]) <= 1e-6, f"splice alpha {k_a}: {fast_res[k_a]} vs {ref_res[k_a]}"

    # Full-radio grid search parity
    ka_sc = rng.uniform(0.0, 2.0, size=(U, N)).astype(np.float32)
    kt_sc = rng.uniform(0.0, 2.0, size=(U, N)).astype(np.float32)
    ov_tgts = [set(rng.choice(N, size=5, replace=False).tolist()) for _ in range(U)]
    all_idx = np.arange(N, dtype=np.int64)
    ref_ka, ref_kt, ref_ov = 0.50, 3.50, -1.0
    for ka_g in (0.25, 0.50, 0.75):
        for kt_g in (2.0, 3.0, 3.5, 4.5):
            sc_v = base_sc + ka_g * ka_sc + kt_g * kt_sc
            mv = float(np.mean([rank_metrics_from_top(fast_rank_subset(sc_v[ui], all_idx, top_k=20), ov_tgts[ui], k_ndcg=20, k_rec=20)["ndcg"] for ui in range(U)]))
            if mv > ref_ov:
                ref_ov, ref_ka, ref_kt = mv, ka_g, kt_g
    fast_ka, fast_kt, fast_ov = batched_full_radio_grid_search(base_sc, ka_sc, kt_sc, ov_tgts)
    assert fast_ka == ref_ka and fast_kt == ref_kt and abs(fast_ov - ref_ov) <= 1e-6

    # NaN fail-closed mutant on batched_tune_splice_alpha
    bad_preds = val_preds.copy()
    bad_preds[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        batched_tune_splice_alpha(base_sc, val_cands, bad_preds, val_users, arts)


def test_evaluate_model_1k_multi_cap_parity_and_nan_mutant() -> None:
    rng = np.random.default_rng(77)
    U, N, A = 30, 500, 100
    arts = np.arange(N, dtype=np.int64) % A
    rng.shuffle(arts)
    held_r6 = np.arange(0, 80, dtype=np.int64)
    long_tail = rng.random(N) < 0.4
    eval_users = []
    for _ in range(U):
        seen_a = set(rng.choice(A, size=12, replace=False).tolist())
        unseen = np.flatnonzero(~np.isin(arts, list(seen_a)))
        tgts = set(rng.choice(unseen, size=8, replace=False).tolist())
        sticky = set(list(tgts)[:3])
        r6_tgts = set(rng.choice(held_r6, size=4, replace=False).tolist())
        eval_users.append({
            "c_seen_artists": seen_a,
            "c_test_tracks": tgts,
            "c_sticky_test_tracks": sticky,
            "r6_test_tracks": r6_tgts,
        })
    sc_c = rng.standard_normal((U, N)).astype(np.float32)
    sc_r = rng.standard_normal((U, N)).astype(np.float32)
    neutral = rng.standard_normal((N, 16)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8
    cluster_ids = np.arange(N, dtype=np.int64) % 8
    u_cd = [np.full(8, 1.0 / 8.0, dtype=np.float64) for _ in range(U)]
    t_gp = np.full((N, 6), 1.0 / 6.0, dtype=np.float64)
    u_gd = [np.full(6, 1.0 / 6.0, dtype=np.float64) for _ in range(U)]
    pop = rng.integers(1, 30, size=N).astype(np.float64)
    plays = rng.integers(1, 80, size=N).astype(np.float64)
    sub_idx = np.arange(0, U, 2, dtype=np.int64)

    caps = [2, 1, None]
    main_mc, sub_mc = evaluate_model_1k_multi_cap(
        eval_users, sc_c, sc_r,
        max_per_artist_list=caps,
        track_artist_id=arts, neutral_emb=neutral,
        train_user_pop=pop, train_play_sum=plays, n_train_users=500,
        long_tail_mask=long_tail, held_r6_indices=held_r6,
        cluster_ids=cluster_ids, user_cluster_dists=u_cd,
        track_genre_probs=t_gp, user_genre_dists=u_gd,
        extra_subset_indices=sub_idx, n_boot=50, seed=7,
    )

    for cap in caps:
        ref_sum, ref_pu = evaluate_model_1k(
            eval_users, sc_c, sc_r,
            track_artist_id=arts, neutral_emb=neutral,
            train_user_pop=pop, train_play_sum=plays, n_train_users=500,
            long_tail_mask=long_tail, held_r6_indices=held_r6,
            cluster_ids=cluster_ids, user_cluster_dists=u_cd,
            track_genre_probs=t_gp, user_genre_dists=u_gd,
            max_per_artist=cap, n_boot=50, seed=7,
        )
        _assert_nested_metrics_close(main_mc[cap][0], ref_sum, atol=1e-6, path=f"1k.main.cap{cap}")
        _assert_nested_metrics_close(main_mc[cap][1], ref_pu, atol=1e-6, path=f"1k.pu.cap{cap}")

        ref_sub_sum, ref_sub_pu = evaluate_model_1k(
            eval_users, sc_c, sc_r,
            track_artist_id=arts, neutral_emb=neutral,
            train_user_pop=pop, train_play_sum=plays, n_train_users=500,
            long_tail_mask=long_tail, held_r6_indices=held_r6,
            cluster_ids=cluster_ids, user_cluster_dists=u_cd,
            track_genre_probs=t_gp, user_genre_dists=u_gd,
            max_per_artist=cap, subset_indices=sub_idx, n_boot=50, seed=7,
        )
        _assert_nested_metrics_close(sub_mc[cap][0], ref_sub_sum, atol=1e-6, path=f"1k.sub.cap{cap}")
        _assert_nested_metrics_close(sub_mc[cap][1], ref_sub_pu, atol=1e-6, path=f"1k.sub_pu.cap{cap}")

    # NaN fail-closed mutant
    sc_nan = sc_c.copy()
    sc_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_model_1k_multi_cap(
            eval_users, sc_nan, sc_r,
            max_per_artist_list=[2],
            track_artist_id=arts, neutral_emb=neutral,
            train_user_pop=pop, train_play_sum=plays, n_train_users=500,
            long_tail_mask=long_tail, held_r6_indices=held_r6,
            cluster_ids=cluster_ids, user_cluster_dists=u_cd,
            track_genre_probs=t_gp, user_genre_dists=u_gd,
            n_boot=20, seed=7,
        )


# ---------------------------------------------------------------------------
# 4. Content-Addressed Immutable Baseline Cache Tests & Mutants
# ---------------------------------------------------------------------------


def test_baseline_score_cache_invalidation_and_fail_closed(tmp_path: Path) -> None:
    db_art = tmp_path / "corpus.sqlite"
    db_art.write_bytes(b"sqlite-payload-v1")
    cache = BaselineScoreCache(tmp_path / "bcache", enabled=True)
    dig1 = files_manifest_sha256([db_art])
    arrs = {"ease_c": np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(8, 8)}

    assert cache.load(artifact_name="ease_r", input_digests=dig1, code_schema_hash="v1", params={"seed": 7}) is None
    saved_p = cache.save(artifact_name="ease_r", input_digests=dig1, code_schema_hash="v1", arrays=arrs, params={"seed": 7}, extra_meta={"beta": 0.25})
    assert saved_p is not None and saved_p.exists()

    hit = cache.load(artifact_name="ease_r", input_digests=dig1, code_schema_hash="v1", params={"seed": 7})
    assert hit is not None
    loaded_arrs, extra = hit
    np.testing.assert_allclose(loaded_arrs["ease_c"], arrs["ease_c"], atol=0.0, rtol=0.0)
    assert extra["beta"] == 0.25

    # Changing code_schema_hash or DB artifact bytes MUST miss!
    assert cache.load(artifact_name="ease_r", input_digests=dig1, code_schema_hash="v2", params={"seed": 7}) is None
    db_art.write_bytes(b"sqlite-payload-v2")
    dig2 = files_manifest_sha256([db_art])
    assert cache.load(artifact_name="ease_r", input_digests=dig2, code_schema_hash="v1", params={"seed": 7}) is None

    # `--no-baseline-cache` (`enabled=False`) MUST bypass cache
    disabled = BaselineScoreCache(tmp_path / "bcache", enabled=False)
    assert disabled.load(artifact_name="ease_r", input_digests=dig1, code_schema_hash="v1", params={"seed": 7}) is None

    # NaN on save MUST fail closed
    bad = {"ease_c": np.array([[np.nan, 0.0]], dtype=np.float32)}
    with pytest.raises(BaselineCacheError, match="Non-finite"):
        cache.save(artifact_name="ease_r_bad", input_digests=dig1, code_schema_hash="v1", arrays=bad)

    # Corrupt NPZ on load MUST fail closed
    saved_p.write_bytes(b"not-a-valid-npz")
    with pytest.raises(BaselineCacheError, match="SHA-256 mismatch"):
        cache.load(artifact_name="ease_r", input_digests=dig1, code_schema_hash="v1", params={"seed": 7})


# ---------------------------------------------------------------------------
# 5. Real-Data Read-Only (`?mode=ro`) Smoke Test (when local data/ exists)
# ---------------------------------------------------------------------------


def test_real_data_readonly_sqlite_and_v2_suite_cache_smoke(tmp_path: Path) -> None:
    ug_sqlite = REAL_DATA_ROOT / "bench_underground_1k" / "corpus.sqlite"
    ug_chunks = REAL_DATA_ROOT / "bench_underground_1k" / "chunks"
    if not ug_sqlite.is_file() or not ug_chunks.is_dir():
        pytest.skip("Local read-only bench_underground_1k corpus not present")

    # Verify `?mode=ro` read does not mutate SQLite mtime/size
    st_before = ug_sqlite.stat()
    keys, chunk_paths = load_sqlite_catalog_keys_and_chunks(ug_sqlite, ug_chunks, prefix="u")
    st_after = ug_sqlite.stat()
    assert st_before.st_size == st_after.st_size
    assert len(keys) > 1000
    assert len(chunk_paths) == len(keys)
    assert all(len(cp) == 3 for cp in chunk_paths[:8])

    # Tiny real-audio 2-track slice through `extract_or_load_catalog_embeddings_torch` with a lightweight mock model
    from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, EncoderV1Config

    sub_keys = keys[:2]
    sub_chunks = chunk_paths[:2]
    assert all(p.is_file() for row in sub_chunks for p in row)

    cfg = EncoderV1Config.nano(with_teacher_heads=False)
    model = EigenRhythmEncoderV1(cfg).eval()
    fake_ckpt = tmp_path / "nano_smoke.pt"
    fake_ckpt.write_bytes(b"nano-smoke-ckpt-v1")

    emb_dir = tmp_path / "shared_emb_cache"
    p1, npz1, hit1 = extract_or_load_catalog_embeddings_torch(
        model,
        sub_keys,
        sub_chunks,
        ckpt_path=fake_ckpt,
        catalog_id="ug1k_smoke2",
        emb_cache_dir=emb_dir,
        use_ema=True,
        strip_untrained_trajectory_delta=True,
        short_pad_mode="tile",
        save_subtokens=True,
        storage_dtype="float32",
        device="cpu",
        batch_size=3,
        num_workers=1,
    )
    assert not hit1 and npz1 is not None and npz1.exists()

    p2, npz2, hit2 = extract_or_load_catalog_embeddings_torch(
        model,
        sub_keys,
        sub_chunks,
        ckpt_path=fake_ckpt,
        catalog_id="ug1k_smoke2",
        emb_cache_dir=emb_dir,
        use_ema=True,
        strip_untrained_trajectory_delta=True,
        short_pad_mode="tile",
        save_subtokens=True,
        storage_dtype="float32",
        device="cpu",
        batch_size=3,
        num_workers=1,
    )
    assert hit2 and npz2 == npz1
    for head in ("cf_emb", "clap2_emb", "mulan_emb", "stream_mix", "dynamics"):
        np.testing.assert_allclose(p1[head], p2[head], atol=0.0, rtol=0.0)
        assert np.isfinite(p2[head]).all()


# ---------------------------------------------------------------------------
# 6. Round-1 Adversarial Gate Regression Tests (all 7 fixes)
# ---------------------------------------------------------------------------


def test_emb_cache_amp_dtype_and_chunk_dir_invalidation(tmp_path: Path) -> None:
    keys = [f"track:{i}" for i in range(4)]
    dir_a = tmp_path / "chunks_a"
    dir_b = tmp_path / "chunks_b"
    dir_a.mkdir()
    dir_b.mkdir()
    chunks_a = [[dir_a / f"u{i:06d}_{c}.opus" for c in range(2)] for i in range(4)]
    chunks_b = [[dir_b / f"u{i:06d}_{c}.opus" for c in range(2)] for i in range(4)]
    for row in chunks_a:
        for p in row:
            p.write_bytes(b"audio-A")
    for row in chunks_b:
        for p in row:
            p.write_bytes(b"audio-B-different-content")

    # Different chunk dirs with identical basenames MUST produce distinct digests.
    sha_a = track_list_sha256(keys, chunks_a)
    sha_b = track_list_sha256(keys, chunks_b)
    assert sha_a != sha_b

    # In-place overwrite of identical byte length MUST also change the digest.
    chunks_a[0][0].write_bytes(b"audio-X")
    sha_a_mut = track_list_sha256(keys, chunks_a)
    assert sha_a_mut != sha_a

    # Effective precision (`amp_dtype`) MUST be part of the cache key so fp32/bf16/fp16 never collide.
    common = dict(
        ckpt_sha256="c" * 64,
        catalog_id="bench_p6",
        catalog_track_list_sha256=sha_a_mut,
        arch_preset="encoder_v2:d=64",
        head_set=("cf_emb", "mulan_emb"),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        storage_dtype="float32",
    )
    k_fp32, _ = compute_embedding_cache_key(**common, amp_dtype="fp32")
    k_bf16, _ = compute_embedding_cache_key(**common, amp_dtype="bf16")
    k_fp16, _ = compute_embedding_cache_key(**common, amp_dtype="fp16")
    assert len({k_fp32, k_bf16, k_fp16}) == 3

    # Effective precision resolver keeps CPU strictly fp32 while distinguishing XLA bf16/fp16/off.
    assert resolve_effective_amp_precision("cpu", "bf16", use_amp=True) == "fp32"
    assert resolve_effective_amp_precision("xla", "bf16", use_amp=True) == "bf16"
    assert resolve_effective_amp_precision("xla", "fp16", use_amp=True) == "fp16"
    assert resolve_effective_amp_precision("xla", "bf16", use_amp=False) == "fp32"

    # SharedEmbeddingStore.get_or_extract MUST miss when amp_dtype flips.
    store = SharedEmbeddingStore(tmp_path / "emb_amp_store")
    calls = {"n": 0}

    def _fake_extract() -> dict[str, np.ndarray]:
        calls["n"] += 1
        return {"keys": np.asarray(keys), "cf_emb": np.full((4, 2, 4), float(calls["n"]), dtype=np.float32)}

    _, p_fp32, hit_fp32 = store.get_or_extract(
        ckpt_sha256="c" * 64,
        catalog_id="bench_p6",
        keys=keys,
        chunk_paths=chunks_a,
        arch_preset="encoder_v2:d=64",
        head_set=("cf_emb",),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        extract_fn=_fake_extract,
        storage_dtype="float32",
        amp_dtype="fp32",
    )
    _, p_bf16, hit_bf16 = store.get_or_extract(
        ckpt_sha256="c" * 64,
        catalog_id="bench_p6",
        keys=keys,
        chunk_paths=chunks_a,
        arch_preset="encoder_v2:d=64",
        head_set=("cf_emb",),
        short_pad_mode="tile",
        use_ema=True,
        strip_untrained_trajectory=True,
        extract_fn=_fake_extract,
        storage_dtype="float32",
        amp_dtype="bf16",
    )
    assert not hit_fp32 and not hit_bf16
    assert p_fp32 != p_bf16
    assert calls["n"] == 2


def test_phase6g_no_legacy_prec_cache_poisoning_and_p258_inputs() -> None:
    p6g_src = (REPO_ROOT / "src/eigenrhythm/bench/phase6g.py").read_text(encoding="utf-8")
    # Legacy unkeyed `precs_1k_train40k*.npz` fallback MUST NOT read or write in phase6g.py.
    assert "precs_1k_train40k.npz" not in p6g_src
    assert "precs_1k_train40k_r6.npz" not in p6g_src
    # `p258_inputs` MUST hash `fast_pack_p6f.npz` because r_cf_s / r_cf_m depend on `held_r6_set`.
    idx = p6g_src.index("p258_inputs =")
    snippet = p6g_src[idx : idx + 260]
    assert "fast_pack_p6f.npz" in snippet


def test_batched_tune_splice_alpha_adversarial_edge_cases() -> None:
    rng = np.random.default_rng(123)
    alpha_grid = (0.35, 0.50, 0.65, 0.80, 0.90, 1.00)

    def _ref_tune(
        base_sc: np.ndarray,
        val_cands: list[np.ndarray],
        val_preds: np.ndarray,
        val_users: list[dict],
        arts: np.ndarray,
        *,
        is_r6: bool,
        held_r6: np.ndarray | None,
        cap: int | None,
    ) -> tuple[float, dict[str, float]]:
        best_a, best_obj, res = alpha_grid[0], -1.0, {}
        for a in alpha_grid:
            sp = splice_top_k_scores(base_sc, val_cands, val_preds, alpha=a)
            nd_u, nd_c = [], []
            for ui, u in enumerate(val_users):
                if is_r6:
                    tgts = u["r6_test_tracks"]
                    if not tgts:
                        continue
                    assert held_r6 is not None
                    cand = np.asarray(held_r6, dtype=np.int64)
                else:
                    tgts = u["c_test_tracks"]
                    seen = u["c_seen_artists"]
                    cand = np.flatnonzero(~np.isin(arts, list(seen))) if seen else np.arange(len(arts), dtype=np.int64)
                nd_u.append(rank_metrics_from_top(fast_rank_subset(sp[ui], cand, top_k=20), tgts, k_ndcg=20, k_rec=20)["ndcg"])
                if cap is not None:
                    nd_c.append(rank_metrics_from_top(fast_rank_subset_artist_capped(sp[ui], cand, arts, top_k=20, max_per_artist=cap), tgts, k_ndcg=20, k_rec=20)["ndcg"])
            mu = float(np.mean(nd_u)) if nd_u else 0.0
            mc = float(np.mean(nd_c)) if nd_c else mu
            obj = 0.5 * mu + 0.5 * mc
            res[f"{a:.2f}"] = round(obj, 5)
            if obj > best_obj:
                best_obj, best_a = obj, float(a)
        return best_a, res

    # Case A: Disjoint vc (`len(inside_cand) == 0`) must never crash.
    U, N = 4, 100
    arts = np.arange(N, dtype=np.int64) % 20
    held_r6 = np.arange(50, 90, dtype=np.int64)
    base_sc = rng.standard_normal((U, N)).astype(np.float32)
    vc_disjoint = [np.arange(0, 10, dtype=np.int64) for _ in range(U)]
    vp_disjoint = rng.standard_normal((U, 10)).astype(np.float32)
    vu = [{"c_seen_artists": set(), "c_test_tracks": {55, 60}, "r6_test_tracks": {55, 60}} for _ in range(U)]
    ra, rr = _ref_tune(base_sc, vc_disjoint, vp_disjoint, vu, arts, is_r6=True, held_r6=held_r6, cap=2)
    fa, fr = batched_tune_splice_alpha(base_sc, vc_disjoint, vp_disjoint, vu, arts, is_r6=True, held_r6_indices=held_r6, max_per_artist=2)
    assert fa == ra and fr == rr

    # Case B: Unsorted `held_r6_indices` must have 0.0 drift.
    held_unsorted = np.array([80, 10, 55, 2, 70, 33, 91, 15, 60, 44, 21, 77, 88, 99, 5, 18, 29, 41, 63, 72, 84, 95, 12, 24, 36], dtype=np.int64)
    vc_b = [held_unsorted[:12].copy() for _ in range(U)]
    vp_b = rng.standard_normal((U, 12)).astype(np.float32)
    vu_b = [{"c_seen_artists": set(), "c_test_tracks": {80, 10, 55}, "r6_test_tracks": {80, 10, 55}} for _ in range(U)]
    ra, rr = _ref_tune(base_sc, vc_b, vp_b, vu_b, arts, is_r6=True, held_r6=held_unsorted, cap=2)
    fa, fr = batched_tune_splice_alpha(base_sc, vc_b, vp_b, vu_b, arts, is_r6=True, held_r6_indices=held_unsorted, max_per_artist=2)
    assert fa == ra and max(abs(rr[k] - fr[k]) for k in rr) <= 1e-6

    # Case C: Prolific artist (> 420 tracks) with `max_per_artist=1` (non-empty and empty vc).
    N_c = 600
    arts_c = np.zeros(N_c, dtype=np.int64)
    arts_c[500:] = np.arange(1, 101, dtype=np.int64)
    base_c = np.zeros((2, N_c), dtype=np.float32)
    base_c[:, :500] = np.linspace(10.0, 2.0, 500, dtype=np.float32)
    base_c[:, 500:] = np.linspace(1.0, 0.1, 100, dtype=np.float32)
    vu_c = [{"c_seen_artists": set(), "c_test_tracks": {500, 501, 502, 503, 504}, "r6_test_tracks": {500, 501}} for _ in range(2)]
    for vc_c, vp_c in (
        ([np.arange(0, 20, dtype=np.int64) for _ in range(2)], rng.standard_normal((2, 20)).astype(np.float32)),
        ([np.zeros(0, dtype=np.int64) for _ in range(2)], np.zeros((2, 0), dtype=np.float32)),
    ):
        ra, rr = _ref_tune(base_c, vc_c, vp_c, vu_c, arts_c, is_r6=False, held_r6=None, cap=1)
        fa, fr = batched_tune_splice_alpha(base_c, vc_c, vp_c, vu_c, arts_c, is_r6=False, max_per_artist=1)
        assert fa == ra and max(abs(rr[k] - fr[k]) for k in rr) <= 1e-6


def test_v2_suite_rocm_safe_prefetch_and_bf16_fp32_head_norm(tmp_path: Path) -> None:
    import soundfile as sf
    from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, EncoderV1Config
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    # 1. No DataLoader fork in v2_suite.py!
    v2_src = (REPO_ROOT / "src/eigenrhythm/bench/v2_suite.py").read_text(encoding="utf-8")
    assert "DataLoader(" not in v2_src

    # 2. `_finalize_amp_outputs_fp32` eliminates bf16 unit-norm error (< 1e-6) in float32.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        feats = torch.randn(2, 240, 200, dtype=torch.float32)
        aux = torch.randn(2, 200, 4, dtype=torch.float32)
        models = [
            EigenRhythmEncoderV1(EncoderV1Config.nano(with_teacher_heads=False)).eval(),
            EncoderV2Base(
                EncoderV2BaseConfig(
                    d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, n_early_layers=1,
                    compact_dim=32, mulan_dim=32, clap2_dim=32, mert_dim=32, cf_dim=32,
                    with_teacher_heads=False, with_acoustic_mrl_head=True, acoustic_mrl_dim=32,
                )
            ).eval(),
        ]
        for model in models:
            with torch.no_grad():
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    out_bf16 = model.forward_features(feats, aux, return_teacher=False)
                fixed = _finalize_amp_outputs_fp32(out_bf16)
            for k in ("mulan_emb", "clap2_emb", "mert_emb", "cf_emb", "acoustic_mrl_emb", "stream_compact"):
                if k not in fixed:
                    continue
                assert fixed[k].dtype == torch.float32
                norm_err = float((fixed[k].norm(dim=-1) - 1.0).abs().max().item())
                assert norm_err < 1e-6, f"Head {k} norm_err={norm_err:.2e} after fp32 finalize"

    # 3. `num_workers=0` (inline) vs `num_workers=2` (bounded thread prefetch) match bit-for-bit.
    rng = np.random.default_rng(11)
    wav_chunks = []
    for i in range(3):
        p = tmp_path / f"t{i:02d}_0.wav"
        sf.write(str(p), (rng.standard_normal((24000, 2)) * 0.1).astype(np.float32), 24000)
        wav_chunks.append([p])
    m = models[0]
    p_w0 = extract_catalog_embeddings_torch(
        m, ["t0", "t1", "t2"], wav_chunks, device="cpu", batch_size=2, num_workers=0, storage_dtype="float32"
    )
    p_w2 = extract_catalog_embeddings_torch(
        m, ["t0", "t1", "t2"], wav_chunks, device="cpu", batch_size=2, num_workers=2, storage_dtype="float32"
    )
    for k in ("cf_emb", "mulan_emb", "clap2_emb", "stream_mix", "dynamics"):
        np.testing.assert_allclose(p_w0[k], p_w2[k], atol=0.0, rtol=0.0)

    # 4. `--num-workers` CLI flag wired cleanly across all 3 eval scripts.
    mod_ind = _load_script_module("scripts/eval_v2_inductive.py", "_test_eval_v2_ind_nw")
    assert mod_ind.parse_args(["--out-dir", "/tmp/o", "--num-workers", "0"]).num_workers == 0
    mod_suite = _load_script_module("scripts/eval_encoder_v2_suite.py", "_test_eval_v2_suite_nw")
    assert mod_suite.parse_args(["--out-dir", "/tmp/o", "--num-workers", "2"]).num_workers == 2
    mod_tx = _load_script_module("scripts/eval_tastexfmr_v22_suite.py", "_test_eval_tx_nw")
    assert mod_tx.parse_args(["--num-workers", "0"]).num_workers == 0


def test_ug1k_temporal_scores_nan_inf_fail_closed() -> None:
    corpus, neutral = _make_synthetic_ug1k_corpus(n_tracks=120, n_artists=30, n_users=8, seed=41)
    rng = np.random.default_rng(42)
    U, N = corpus["U"], corpus["N"]
    sc_t = rng.standard_normal((U, N)).astype(np.float32)
    sc_c = rng.standard_normal((U, N)).astype(np.float32)
    sc_r = rng.standard_normal((U, N)).astype(np.float32)

    for bad_val in (np.nan, np.inf, -np.inf):
        bad_t = sc_t.copy()
        bad_t[1, 3] = bad_val
        with pytest.raises(ValueError, match="temporal_scores"):
            evaluate_ug1k_model(corpus, neutral, temporal_scores=bad_t, cold_scores=sc_c, r6_scores=sc_r, max_per_artist=2, n_boot=10)

        bad_r = sc_r.copy()
        bad_r[1, 3] = bad_val
        with pytest.raises(ValueError, match="r6_scores"):
            evaluate_ug1k_model(corpus, neutral, temporal_scores=sc_t, cold_scores=sc_c, r6_scores=bad_r, max_per_artist=2, n_boot=10)


def test_batched_top_k_and_tune_beta_exact_ties_parity() -> None:
    # 1. 30-way exact tie at k=20 matches `np.argsort(..., kind="mergesort")[:, :20]` bit-for-bit.
    sc_tie = np.zeros((4, 100), dtype=np.float32)
    sc_tie[:, :30] = 1.0
    top_fast = batched_top_k_indices(sc_tie, top_k=20, device="cpu")
    top_stable = np.argsort(-sc_tie, axis=1, kind="mergesort")[:, :20]
    assert np.array_equal(top_fast, top_stable)

    cand = np.arange(100, dtype=np.int64)
    assert np.array_equal(fast_rank_subset(sc_tie[0], cand, top_k=20), top_stable[0])

    # 2. `batched_tune_beta_shrunk` with 35-way exact tie spanning k=20 matches reference with 0.0 drift.
    U_t, N_t = 12, 300
    arts_t = np.arange(N_t, dtype=np.int64) % 40
    tr_tie = np.full((U_t, N_t), -0.5, dtype=np.float32)
    ar_tie = np.full((U_t, N_t), -0.5, dtype=np.float32)
    for ui in range(U_t):
        tr_tie[ui, 10:45] = 1.0
        ar_tie[ui, 20:55] = 0.25
    val_seen_t = [{0, 1, 2} for _ in range(U_t)]
    val_tgts_t = [{12, 25, 35, 42} for _ in range(U_t)]
    beta_grid = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55)

    ref_scores = {}
    ref_best_b, ref_best_v = 0.0, -1.0
    for b in beta_grid:
        comb = combine_track_and_artist_coherence(tr_tie, ar_tie, arts_t, beta=b, tau=2.0)
        nds = []
        for ui in range(U_t):
            uh = np.ones(N_t, dtype=bool)
            uh[list(val_seen_t[ui])] = False
            cand_u = np.where(uh)[0]
            top = cand_u[np.argsort(-comb[ui, cand_u], kind="mergesort")[:20]]
            nds.append(extended_rank_metrics(top, val_tgts_t[ui])["ndcg@20"])
        vm = float(np.mean(nds))
        ref_scores[float(b)] = round(vm, 5)
        if vm > ref_best_v:
            ref_best_v, ref_best_b = vm, float(b)

    fast_b, fast_scores = batched_tune_beta_shrunk(tr_tie, ar_tie, arts_t, val_tgts_t, val_seen_t, beta_grid=beta_grid, tau=2.0)
    assert fast_b == ref_best_b
    for b in beta_grid:
        assert abs(fast_scores[float(b)] - ref_scores[float(b)]) <= 1e-6


def test_baseline_cache_tuple_params_roundtrip(tmp_path: Path) -> None:
    cache = BaselineScoreCache(tmp_path / "bcache_tuples", enabled=True)
    arrs = {"scores": np.arange(16, dtype=np.float32).reshape(4, 4)}
    params_tuple = {"caps": (1, 2, None), "nested": {"pair": (3, 4)}}
    params_list = {"caps": [1, 2, None], "nested": {"pair": [3, 4]}}

    cache.save(
        artifact_name="tuple_roundtrip",
        input_digests={"a": "111"},
        code_schema_hash="v1",
        arrays=arrs,
        params=params_tuple,
    )
    hit_tuple = cache.load(
        artifact_name="tuple_roundtrip",
        input_digests={"a": "111"},
        code_schema_hash="v1",
        params=params_tuple,
    )
    hit_list = cache.load(
        artifact_name="tuple_roundtrip",
        input_digests={"a": "111"},
        code_schema_hash="v1",
        params=params_list,
    )
    assert hit_tuple is not None and hit_list is not None
    np.testing.assert_allclose(hit_tuple[0]["scores"], arrs["scores"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(hit_list[0]["scores"], arrs["scores"], atol=0.0, rtol=0.0)
