"""Unit tests for Phase 7b wide-genre underground 1,000-user benchmark (`bench_underground_1k`)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from eigenrhythm.bench.external_lb_cf import build_external_rdlae_fease_cf_pairs_and_svd
from eigenrhythm.bench.extract_teachers_p6f_probes import validate_accel_order
from eigenrhythm.bench.underground_1k import MACRO_GENRES
from eigenrhythm.bench.underground_1k.charts import build_underground_1k_chart_svg
from eigenrhythm.bench.underground_1k.commercial_apis import collect_seeds_from_train_items
from eigenrhythm.bench.underground_1k.corpus import enforce_genre_balance_and_size, init_ug1k_db
from eigenrhythm.bench.underground_1k.evaluate import (
    combine_track_and_artist_coherence,
    compute_gini,
    compute_win_rate,
    extended_rank_metrics,
    fast_pr_auc,
    genre_calibration_kl,
)
from eigenrhythm.bench.underground_1k.genres import (
    MAINSTREAM_DENYLIST,
    classify_api_genre_string,
    classify_tags_to_macro_genre,
)


def test_macro_genre_taxonomy_and_mainstream_denylist():
    assert len(MACRO_GENRES) == 6
    assert classify_tags_to_macro_genre([("shoegaze", 5), ("dream pop", 3)]) == "indie_shoegaze_postpunk"
    assert classify_tags_to_macro_genre([("boom bap", 4), ("underground hip hop", 6)]) == "hiphop_rap"
    assert classify_tags_to_macro_genre([("black metal", 8), ("crust punk", 2)]) == "metal_punk_hardcore"
    assert classify_tags_to_macro_genre([("breakcore", 7), ("idm", 4)]) == "electronic_idm_dnb"
    assert classify_tags_to_macro_genre([("free jazz", 5), ("dark ambient", 3)]) == "jazz_ambient_exp"
    assert classify_tags_to_macro_genre([("psychedelic folk", 5), ("afrobeat", 4)]) == "folk_psych_world"
    assert classify_tags_to_macro_genre([]) is None
    assert classify_api_genre_string("Alternative") == "indie_shoegaze_postpunk"
    assert classify_api_genre_string("Hip-Hop/Rap") == "hiphop_rap"
    assert "taylor swift" in MAINSTREAM_DENYLIST
    assert "radiohead" in MAINSTREAM_DENYLIST


def test_strict_no_l4_t4_accelerator_guard():
    plan = validate_accel_order(("H100", "G4", "A100", "V6E1"))
    assert plan == [("gpu", "H100"), ("gpu", "G4"), ("gpu", "A100"), ("tpu", "V6E1")]
    for bad in ("L4", "T4", "CPU"):
        with pytest.raises(ValueError):
            validate_accel_order(("H100", bad))


def test_genre_balance_pruning_enforces_25pct_ceiling(tmp_path):
    db_path = tmp_path / "corpus.sqlite"
    con = init_ug1k_db(db_path)
    # Seed 6 genres where one genre has 100 tracks and the other 5 have 20 each (total 200 -> 50% skew)
    rows = []
    tid = 1
    for gi, g in enumerate(MACRO_GENRES):
        n = 100 if gi == 0 else 20
        for j in range(n):
            rows.append(
                (
                    f"art_{g}_{j}", f"tr_{j}", f"Art {g} {j}", f"Track {j}", "", "",
                    g, "ultra_underground" if j % 2 == 0 else "indie_underground",
                    25, 10 - (j % 5), 20, "deezer", tid, tid, 5000, 1000, 0, "", "", "resolved", "ok",
                )
            )
            tid += 1
    with con:
        con.executemany(
            """
            INSERT INTO catalog_tracks
            (norm_artist, norm_title, artist, title, recording_mbid, artist_mbid,
             macro_genre, pop_tier, lb_artist_listeners, lb_track_listeners, lb_track_plays,
             audio_source, deezer_track_id, deezer_artist_id, deezer_nb_fan, deezer_rank,
             itunes_track_id, soundcloud_url, preview_url, resolve_status, chunk_status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
    con.close()

    stats = enforce_genre_balance_and_size(tmp_path, max_total_tracks=20000, max_genre_share=0.24)
    assert stats["max_genre_share"] <= 0.25
    assert stats["max_lb_artist_listeners_15d"] <= 250
    assert stats["max_deezer_nb_fan"] < 100_000
    assert stats["n_tracks"] < 200


def test_extended_metrics_pr_auc_gini_calibration_win_rate():
    # Perfect ranking of 2 positives at positions 0 and 1
    scores = np.array([0.9, 0.8, 0.2, 0.1, 0.05], dtype=np.float32)
    pos = np.array([True, True, False, False, False])
    assert fast_pr_auc(scores, pos) == pytest.approx(1.0)

    rm = extended_rank_metrics(np.array([5, 2, 9, 1, 7]), {2, 7})
    assert rm["hit@5"] == 1.0
    assert rm["mrr"] == pytest.approx(0.5)
    assert rm["recall@20"] == pytest.approx(1.0)
    assert rm["ndcg@20"] > 0.6

    # Uniform counts -> Gini = 0.0; concentrated -> high Gini
    assert compute_gini(np.ones(100)) == pytest.approx(0.0, abs=1e-6)
    skew = np.zeros(100)
    skew[0] = 100.0
    assert compute_gini(skew) > 0.95

    # Perfect genre match -> KL near 0
    gids = np.array([0, 0, 1, 1], dtype=np.int64)
    u_dist = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    assert genre_calibration_kl(np.array([0, 1, 2, 3]), gids, u_dist, 6) == pytest.approx(0.0, abs=1e-6)

    wr = compute_win_rate(np.array([0.2, 0.3, 0.1, 0.0]), np.array([0.1, 0.1, 0.2, 0.0]), n_boot=50, seed=7)
    assert wr["win_pct"] == 50.0
    assert wr["tie_pct"] == 25.0
    assert wr["loss_pct"] == 25.0
    assert wr["non_tie_win_pct"] == pytest.approx(66.67, abs=0.05)


def test_fast_pr_auc_tie_grouped_exact_sklearn_parity():
    # Flat-zero ties (sparse APIs / R6) must NOT inflate by index position (UG1K-02)!
    n = 3460
    zeros = np.zeros(n, dtype=np.float32)
    early_pos = np.zeros(n, dtype=bool)
    early_pos[:5] = True
    late_pos = np.zeros(n, dtype=bool)
    late_pos[-5:] = True
    expected = 5.0 / n
    assert fast_pr_auc(zeros, early_pos) == pytest.approx(expected, rel=1e-6)
    assert fast_pr_auc(zeros, late_pos) == pytest.approx(expected, rel=1e-6)
    assert fast_pr_auc(zeros, early_pos) == pytest.approx(average_precision_score(early_pos, zeros), rel=1e-6)

    # Mixed partial ties + distinct scores must match sklearn average_precision_score identically
    sc = np.array([0.9, 0.5, 0.5, 0.5, 0.2, 0.0, 0.0, 0.0], dtype=np.float32)
    pm = np.array([False, True, False, True, False, True, False, False])
    assert fast_pr_auc(sc, pm) == pytest.approx(average_precision_score(pm, sc), rel=1e-6)


def test_artist_coherence_tau_shrinkage_zero_bias_on_singleton_artists():
    # Artists: artist 0 has 1 track (idx 0), artist 1 has 2 tracks (idx 1, 2), artist 2 has 2 tracks (idx 3, 4)
    arts = np.array([0, 1, 1, 2, 2], dtype=np.int64)
    tr_sc = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32)
    ar_sc = np.array([[0.0, 10.0, 10.0, 20.0, 20.0]], dtype=np.float32)
    comb = combine_track_and_artist_coherence(tr_sc, ar_sc, arts, beta=0.5, tau=2.0)
    base_z = (tr_sc - tr_sc.mean()) / (tr_sc.std() + 1e-6)
    # Singleton artist 0 (idx 0) must receive strictly ZERO shift from artist coherence!
    assert comb[0, 0] == pytest.approx(base_z[0, 0], abs=1e-6)
    # Multi-track artist 2 (higher ar_sc) must get boosted relative to artist 1 (lower ar_sc)
    assert (comb[0, 3] - base_z[0, 3]) > (comb[0, 1] - base_z[0, 1])


def test_collect_seeds_from_train_items_matches_exact_splits():
    cat = [{"track_id": i + 1, "deezer_artist_id": 100 + i} for i in range(10)]
    t_it = [(np.array([0, 1, 2]), np.array([5.0, 3.0, 1.0]))]
    c_it = [(np.array([4, 5]), np.array([2.0, 8.0]))]
    r6_it = [(np.array([7]), np.array([4.0]))]
    seeds, dz_aids = collect_seeds_from_train_items(cat, t_it, c_it, r6_it, top_k_per_user=2)
    assert seeds == [0, 1, 4, 5, 7]
    assert dz_aids == [100, 101, 104, 105, 107]


def test_chart_svg_builder_renders_clean_svg():
    dummy_m = {
        "cold_unseen_artist": {
            "ndcg@20": {"mean": 0.08, "ci_lo": 0.075, "ci_hi": 0.085},
            "roc_auc": {"mean": 0.85, "ci_lo": 0.84, "ci_hi": 0.86},
            "hit@20": {"mean": 0.35, "ci_lo": 0.32, "ci_hi": 0.38},
        },
        "zero_play_cold_start": {"ndcg@20": {"mean": 0.15, "ci_lo": 0.14, "ci_hi": 0.16}},
    }
    res = {
        "n_tracks": 18000,
        "n_unique_artists": 10500,
        "n_users": 1000,
        "n_api_eval_users": 1000,
        "strict_5fold_0play_artist_audit": {"ndcg@20": {"mean": 0.075}, "roc_auc": {"mean": 0.84}},
        "models_1000_users": {
            "popularity_ext_lb": dummy_m,
            "deezer_radio_api": dummy_m,
            "ytm_radio_api": dummy_m,
            "tidal_v2_api": dummy_m,
            "ease_r_ext_lb": dummy_m,
            "pure_audio_1track": dummy_m,
            "eigenrhythm_maxdiv_cap1": dummy_m,
            "eigenrhythm_peak_capNone": dummy_m,
        },
        "per_genre_1000_users": {
            "ease_r_ext_lb": {g: {"cold_ndcg@20": {"mean": 0.05}} for g in MACRO_GENRES},
            "eigenrhythm_maxdiv_cap1": {g: {"cold_ndcg@20": {"mean": 0.07}} for g in MACRO_GENRES},
            "eigenrhythm_peak_capNone": {g: {"cold_ndcg@20": {"mean": 0.08}} for g in MACRO_GENRES},
        },
        "per_popularity_tier_1000_users": {
            k: {"ultra_underground": {"cold_ndcg@20": {"mean": 0.09}}}
            for k in (
                "deezer_radio_api", "ytm_radio_api", "tidal_v2_api",
                "ease_r_ext_lb", "pure_audio_1track",
                "eigenrhythm_maxdiv_cap1", "eigenrhythm_peak_capNone",
            )
        },
    }
    svg = build_underground_1k_chart_svg(res)
    assert svg.startswith("<svg ")
    assert "</svg>" in svg
    assert "#faf9f5" in svg
    assert "#d94e2a" in svg
    assert "EigenRhythm (cap=1)" in svg


def test_external_rdlae_symmetric_union_no_late_index_starvation(tmp_path):
    """UG1K-08 / RET-01: late-indexed niche tracks linked to low-index hubs must retain pairs."""
    import json

    n_tracks = 120
    n_hubs = 20
    # Hub tracks sit at indices 0..19; niche tracks sit at indices 20..119.
    # Each niche track co-occurs with 2 hubs so hubs' top-5 lists fill up with other hubs,
    # whereas each niche track's top-5 points back to its hubs (`j < i`).
    t_ptr = [0]
    t_idx: list[int] = []
    t_cnt: list[int] = []
    # Dense hub-hub co-occurrences so every hub's top-5 neighbors are hubs 0..19
    for _ in range(30):
        for h1 in range(n_hubs):
            t_idx.append(h1)
            t_cnt.append(5)
        t_ptr.append(len(t_idx))
    # Sparse hub-niche co-occurrences
    for niche in range(n_hubs, n_tracks):
        h_a = niche % n_hubs
        h_b = (niche + 1) % n_hubs
        for _ in range(3):
            t_idx.extend([h_a, h_b, niche])
            t_cnt.extend([2, 2, 2])
            t_ptr.append(len(t_idx))

    npz_path = tmp_path / "ext_synth.npz"
    meta_bytes = np.frombuffer(json.dumps({"overlap_with_bench_users": 0}).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(
        npz_path,
        t_ptr=np.array(t_ptr, dtype=np.int64),
        t_idx=np.array(t_idx, dtype=np.int32),
        t_cnt=np.array(t_cnt, dtype=np.int32),
        track_artist_id=np.arange(n_tracks, dtype=np.int64),
        meta_json=meta_bytes,
    )

    out = build_external_rdlae_fease_cf_pairs_and_svd(
        npz_path, ease_l2=5.0, prop_alpha=0.5, rdlae_xi=0.2,
        woodbury_rank=0, top_k_per_track=5, svd_dim=16, seed=42,
    )
    pairs = out["pairs"]
    assert len(pairs) > 0
    # Every edge is canonicalized (a < b) and deduplicated
    assert np.all(pairs[:, 0] < pairs[:, 1])
    assert len({(int(a), int(b)) for a, b in pairs}) == len(pairs)
    # Late-indexed niche tracks (indices 100..119) MUST have non-zero degree (0% starvation!)
    deg = np.bincount(pairs.ravel(), minlength=n_tracks)
    assert np.all(deg[100:] > 0), f"late-index starvation detected: {deg[100:]}"

