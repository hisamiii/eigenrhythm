"""CPU unit tests for Phase 7c (#545) Needle-in-a-Haystack benchmark."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from eigenrhythm.bench.eval_harness import HardGateViolation
from eigenrhythm.bench.needle_100k import (
    TrackRecord,
    _decode_opus_bytes_to_chunks,
    assemble_embedding_pool,
    assert_finite_embeddings,
    assert_needle_zero_leakage,
    build_haystack_views,
    compute_csls_hubness_fast,
    compute_haystack_bits_per_play,
    compute_needle_metrics,
    evaluate_model_needle_scaling,
    extract_tar_shards_embeddings_torch,
    filter_clean_distractors,
    load_blocklist_sets,
    load_source_embeddings,
    score_two_stage_mrl64_rerank,
)
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE


def test_gate1_zero_leakage_catches_artist_nfkd_primary_mbid_and_dup(tmp_path: Path) -> None:
    base = [
        TrackRecord("bench_p6", "track:1", "Beyoncé", "Halo", artist_mbid="ambid-1", recording_mbid="rmbid-1"),
        TrackRecord("bench_p6", "track:2", "The Radiohead", "Creep", artist_mbid="ambid-2", recording_mbid="rmbid-2"),
    ]
    bl_path = tmp_path / "wave3_blocklist.json"
    bl_path.write_text(
        json.dumps(
            {
                "p6_held_r6_artists": ["Blocked Band"],
                "ug1k_catalog_artists": ["UG Only Artist"],
            }
        ),
        encoding="utf-8",
    )

    # Scoped blocklist for bench_p6 keeps ug1k-only artists while blocking p6_held_r6_artists
    bl_p6 = load_blocklist_sets([bl_path], target_benchmark="bench_p6")
    candidates = [
        TrackRecord("ug1k", "track:10", "Beyonce feat. Jay-Z", "Other Song"),  # NFKD + primary leak
        TrackRecord("ug1k", "track:11", "Radiohead", "Paranoid Android"),  # "The " prefix leak
        TrackRecord("personal", "track:12", "Blocked Band", "Song X"),  # blocklist leak
        TrackRecord("personal", "track:13", "Totally Clean", "Unique", artist_mbid="ambid-1"),  # MBID leak
        TrackRecord("ug1k", "track:14", "UG Only Artist", "Clean Track"),  # clean for bench_p6!
        TrackRecord("personal", "track:15", "UG Only Artist", "Clean Track"),  # duplicate track!
        TrackRecord("mtt", "clip:99", "Another Clean Artist", "Breeze"),  # clean!
    ]

    kept, audit = filter_clean_distractors(base, candidates, blocklist=bl_p6)
    assert kept == [4, 6]
    assert audit["dropped_artist_leak"] == 3
    assert audit["dropped_mbid_leak"] == 1
    assert audit["dropped_duplicate_track"] == 1

    accepted = [candidates[i] for i in kept]
    gate = assert_needle_zero_leakage(base, accepted, blocklist=bl_p6)
    assert gate["passed"] is True
    assert gate["base_artist_leaks"] == 0
    assert gate["blocklist_artist_leaks"] == 0
    assert gate["duplicate_distractor_tracks"] == 0

    # Injecting a leaking distractor MUST trigger HardGateViolation
    with pytest.raises(HardGateViolation):
        assert_needle_zero_leakage(base, accepted + [candidates[0]], blocklist=bl_p6)


def test_gate2_finite_embeddings_rejects_nan_and_inf() -> None:
    good = {"a": np.ones((4, 8), dtype=np.float32), "b": None}
    rep = assert_finite_embeddings(good, label="ok")
    assert rep["passed"] is True

    bad_nan = {"a": np.array([[1.0, np.nan]], dtype=np.float32)}
    with pytest.raises(HardGateViolation):
        assert_finite_embeddings(bad_nan, label="nan")

    bad_inf = {"a": np.array([[1.0, np.inf]], dtype=np.float16)}
    with pytest.raises(HardGateViolation):
        assert_finite_embeddings(bad_inf, label="inf")


def test_compute_needle_metrics_matches_exact_argsort() -> None:
    rng = np.random.default_rng(123)
    scores = rng.standard_normal((12, 200)).astype(np.float32)
    # Introduce exact ties to verify tie-breaking parity with stable argsort
    scores[0, 5] = scores[0, 10]
    seen = [np.array([0, 1, 2], dtype=np.int64) for _ in range(12)]
    targets = [{5, 10, 42} if u != 3 else set() for u in range(12)]  # include an empty-target user

    res = compute_needle_metrics(scores, seen, targets)
    assert res["n_users"] == 11

    # Reference computation via full stable argsort
    discounts = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    ref_ndcg, ref_hit, ref_rec20, ref_rec50, ref_rec100, ref_mrr, ref_best = [], [], [], [], [], [], []
    for u in range(12):
        if not targets[u]:
            continue
        row = scores[u].astype(np.float64).copy()
        row[seen[u]] = -np.inf
        order = np.argsort(-row, kind="mergesort")
        rank_map = {int(item): r + 1 for r, item in enumerate(order)}
        ranks = np.array([rank_map[t] for t in sorted(targets[u])], dtype=np.int64)
        min_r = int(ranks.min())
        ref_best.append(min_r)
        ref_mrr.append(1.0 / min_r)
        ref_hit.append(1.0 if min_r <= 20 else 0.0)
        in20 = ranks[ranks <= 20]
        ref_rec20.append(in20.size / ranks.size)
        ref_rec50.append(np.sum(ranks <= 50) / ranks.size)
        ref_rec100.append(np.sum(ranks <= 100) / ranks.size)
        dcg = float(np.sum(discounts[in20 - 1])) if in20.size else 0.0
        idcg = float(np.sum(discounts[: min(ranks.size, 20)]))
        ref_ndcg.append(dcg / idcg)

    assert np.isclose(res["ndcg_20"], np.mean(ref_ndcg), atol=1e-12)
    assert np.isclose(res["hit_20"], np.mean(ref_hit), atol=1e-12)
    assert np.isclose(res["recall_20"], np.mean(ref_rec20), atol=1e-12)
    assert np.isclose(res["recall_50"], np.mean(ref_rec50), atol=1e-12)
    assert np.isclose(res["recall_100"], np.mean(ref_rec100), atol=1e-12)
    assert np.isclose(res["mrr"], np.mean(ref_mrr), atol=1e-12)
    assert np.isclose(res["median_best_needle_rank"], np.median(ref_best), atol=1e-12)


def test_two_stage_mrl64_rerank_preserves_top_k_fine_order_and_excludes_seen() -> None:
    rng = np.random.default_rng(7)
    coarse = rng.standard_normal((5, 80)).astype(np.float32)
    fine = rng.standard_normal((5, 80)).astype(np.float32)
    seen = [np.array([0, 1, 2, 3], dtype=np.int64) for _ in range(5)]
    # Force seen items to have huge coarse scores to confirm they are masked
    for u in range(5):
        coarse[u, seen[u]] = 999.0

    comb, topk = score_two_stage_mrl64_rerank(coarse, fine, seen, coarse_k=15)
    assert comb.shape == (5, 80)
    assert topk.shape == (5, 15)
    for u in range(5):
        assert set(topk[u].tolist()).isdisjoint(set(seen[u].tolist()))
        # Top-15 order of combined (excluding seen) MUST match fine order on topk[u]
        row = comb[u].copy()
        row[seen[u]] = -np.inf
        top15_comb = np.argsort(-row)[:15]
        expected_top15 = topk[u][np.argsort(-fine[u, topk[u]])]
        assert np.array_equal(top15_comb, expected_top15)


def test_end_to_end_synthetic_needle_scaling_v2_vs_v1_and_bits_per_play() -> None:
    """Synthetic clustered catalog verifies v2 & v1 paths, scaling, latency, bits_per_play, and hard gates."""
    rng = np.random.default_rng(42)
    n_base = 80
    n_total = 160
    n_clusters = 8
    cluster_ids = np.arange(n_total) % n_clusters

    def _make_clustered(dim: int, noise: float = 0.25) -> np.ndarray:
        centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        x = centers[cluster_ids] + noise * rng.standard_normal((n_total, dim)).astype(np.float32)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        return x

    pool_v2 = {
        "mulan_emb": _make_clustered(512, 0.35),
        "clap2_emb": _make_clustered(512, 0.35),
        "stream_mix": _make_clustered(256, 0.40),
        "stream_stems": _make_clustered(1024, 0.45),
        "mert_emb": _make_clustered(512, 0.35),
        "cf_d256": _make_clustered(256, 0.20),
    }
    pool_v2["cf_d64"] = pool_v2["cf_d256"][:, :64] / np.maximum(
        np.linalg.norm(pool_v2["cf_d256"][:, :64], axis=1, keepdims=True), 1e-8
    )

    # v1 lacks mert_emb (synthesizes mert_s from omar_w + stems_w)
    pool_v1 = {k: v for k, v in pool_v2.items() if k != "mert_emb"}
    pool_v1["mert_emb"] = None

    # Interleave 1-track artists (depth=0) and 4-track artists (depth=3) independently of cluster/index
    base_arts = np.concatenate([np.arange(40, dtype=np.int64), 40 + (np.arange(40, dtype=np.int64) // 4)])
    base_arts = base_arts[rng.permutation(n_base)]

    def _make_users(n_users: int, seed_offset: int):
        u_rng = np.random.default_rng(seed_offset)
        train_items, seen_base, targets = [], [], []
        for u in range(n_users):
            c = u % n_clusters
            c_tracks = np.where((np.arange(n_base) % n_clusters) == c)[0]
            tr = c_tracks[:5]
            te = c_tracks[5:8]
            w = np.ones(tr.size, dtype=np.float32)
            # Seen artists are artists of training tracks
            seen_a = set(base_arts[tr].tolist())
            seen_idx = np.where(np.isin(base_arts, list(seen_a)))[0]
            te_clean = [int(t) for t in te if int(t) not in set(seen_idx.tolist())]
            if not te_clean:
                te_clean = [int(c_tracks[-1])]
            train_items.append((tr.astype(np.int64), w))
            seen_base.append(seen_idx.astype(np.int64))
            targets.append(set(te_clean))
        assert u_rng is not None
        return train_items, seen_base, targets

    te_tr, te_seen, te_tgt = _make_users(24, 100)
    va_tr, va_seen, va_tgt = _make_users(16, 200)

    res_v2 = evaluate_model_needle_scaling(
        model_label="encoder_v2_base",
        raw_pool=pool_v2,
        base_arts=base_arts,
        test_train_items=te_tr,
        test_seen_base=te_seen,
        test_targets=te_tgt,
        val_train_items=va_tr,
        val_seen_base=va_seen,
        val_targets=va_tgt,
        scales=[80, 160],
        coarse_k_list=[20, 40],
        device="cpu",
        seed=7,
        n_latency_users=10,
    )
    res_v1 = evaluate_model_needle_scaling(
        model_label="encoder_v1_base_v12",
        raw_pool=pool_v1,
        base_arts=base_arts,
        test_train_items=te_tr,
        test_seen_base=te_seen,
        test_targets=te_tgt,
        val_train_items=va_tr,
        val_seen_base=va_seen,
        val_targets=va_tgt,
        scales=[80, 160],
        coarse_k_list=[20, 40],
        device="cpu",
        seed=7,
        n_latency_users=10,
    )

    assert res_v2["has_mert_head"] is True
    assert res_v1["has_mert_head"] is False
    for res in (res_v2, res_v1):
        assert res["scales"] == [80, 160]
        r80 = res["results_by_scale"]["80"]["regimes"]
        r160 = res["results_by_scale"]["160"]["regimes"]
        assert r80["fused_s1_cf_d256"]["ndcg_20"] > 0.5
        assert r160["fused_s1_cf_d256"]["ndcg_20"] > r160["random_null"]["ndcg_20"]
        assert r160["fused_s1_cf_d256"]["bits_saved_vs_uniform"] > 0.5
        assert r160["fused_s1_cf_d256"]["tau_source"] == "disjoint_val"
        assert "mrl64_to_fused_k40" in r160
        assert "coarse_recall_at_k" in r160["mrl64_to_fused_k40"]
        lat = res["results_by_scale"]["160"]["latency_cpu"]
        assert lat["bruteforce_fused_s1_cf"]["mean_ms"] > 0.0
        assert lat["mrl64_to_fused_k40"]["speedup_vs_bruteforce_fused"] > 0.0


def test_source_npz_loader_and_assemble_pool(tmp_path: Path) -> None:
    p1 = tmp_path / "base.npz"
    p2 = tmp_path / "mtt_1chunk.npz"
    rng = np.random.default_rng(11)
    np.savez(
        p1,
        keys=np.array(["track:1", "track:2"]),
        mulan_emb=rng.standard_normal((2, 3, 512)).astype(np.float16),
        clap2_emb=rng.standard_normal((2, 3, 512)).astype(np.float16),
        stream_mix=rng.standard_normal((2, 3, 256)).astype(np.float16),
        stream_stems=rng.standard_normal((2, 3, 4, 256)).astype(np.float16),
        cf_emb=rng.standard_normal((2, 3, 256)).astype(np.float16),
    )
    np.savez(
        p2,
        clip_ids=np.array(["10", "11", "12"]),
        mulan_emb=rng.standard_normal((3, 512)).astype(np.float16),
        clap2_emb=rng.standard_normal((3, 512)).astype(np.float16),
        stream_mix=rng.standard_normal((3, 256)).astype(np.float16),
        stream_stems=rng.standard_normal((3, 1024)).astype(np.float16),
        cf_emb=rng.standard_normal((3, 256)).astype(np.float16),
    )
    b = load_source_embeddings(p1)
    d = load_source_embeddings(p2)
    pool = assemble_embedding_pool(b, [(d, [0, 2])], max_total_tracks=4)
    assert pool["cf_d64"].shape == (4, 64)
    assert pool["cf_d256"].shape == (4, 256)
    assert pool["stream_stems"].shape == (4, 1024)
    assert pool["mert_emb"] is None


def test_tar_shard_decode_and_extraction_finite_guard(tmp_path: Path) -> None:
    # Write a 12s stereo WAV inside a tar shard (soundfile reads WAV bytes identically to OPUS)
    wav = 0.1 * np.sin(np.linspace(0, 100.0, int(SAMPLE_RATE * 12), dtype=np.float32))
    stereo = np.stack([wav, wav], axis=1)
    wav_path = tmp_path / "clip0.wav"
    sf.write(wav_path, stereo, SAMPLE_RATE)

    chunks = _decode_opus_bytes_to_chunks(wav_path.read_bytes(), n_chunks=3)
    assert chunks.shape == (3, 2, CHUNK_SAMPLES)
    assert np.isfinite(chunks).all()

    tar_path = tmp_path / "shard_000.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(wav_path, arcname="clip0.wav")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"track_id": "t:0", "shard": "shard_000.tar", "arcname": "clip0.wav"}) + "\n")

    class _DummyEncoder(torch.nn.Module):
        def __init__(self, emit_nan: bool = False):
            super().__init__()
            self.mert_head = torch.nn.Identity()
            self.emit_nan = emit_nan

        def forward_features(self, feats: torch.Tensor, aux: torch.Tensor, return_teacher: bool = False):
            b = feats.shape[0]
            val = float("nan") if self.emit_nan else 0.25
            return {
                "cf_emb": torch.full((b, 256), val, dtype=torch.float32),
                "clap2_emb": torch.full((b, 512), 0.1, dtype=torch.float32),
                "mulan_emb": torch.full((b, 512), 0.1, dtype=torch.float32),
                "mert_emb": torch.full((b, 512), 0.1, dtype=torch.float32),
                "stream_compact": torch.full((b, 5, 4, 256), 0.1, dtype=torch.float32),
                "stem_active": torch.full((b, 10, 4), 0.5, dtype=torch.float32),
                "dynamics_16": torch.full((b, 16), -14.0, dtype=torch.float32),
                "trajectory": torch.full((b, 6), 0.0, dtype=torch.float32),
            }

    out_npz = tmp_path / "out.npz"
    info = extract_tar_shards_embeddings_torch(
        _DummyEncoder(emit_nan=False),
        [tar_path],
        manifest,
        out_npz=out_npz,
        device="cpu",
        batch_size=3,
        n_chunks=3,
        num_workers=1,
        use_amp=False,
    )
    assert info["n_tracks"] == 1
    assert out_npz.exists()
    loaded = load_source_embeddings(out_npz)
    assert loaded["keys"] == ["t:0"]
    assert loaded["mert_emb"].shape == (1, 512)

    with pytest.raises(RuntimeError, match="Non-finite output"):
        extract_tar_shards_embeddings_torch(
            _DummyEncoder(emit_nan=True),
            [tar_path],
            manifest,
            out_npz=tmp_path / "bad.npz",
            device="cpu",
            batch_size=3,
            n_chunks=3,
            num_workers=1,
            use_amp=False,
        )


def test_csls_and_bits_per_play_sanity() -> None:
    rng = np.random.default_rng(9)
    x = rng.standard_normal((50, 32)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    r = compute_csls_hubness_fast(x, k=10, chunk_size=16, device="cpu")
    assert r.shape == (50,)
    assert np.isfinite(r).all()

    scores = rng.standard_normal((10, 50)).astype(np.float32)
    seen = [np.array([0, 1], dtype=np.int64) for _ in range(10)]
    tgts = [{2, 3} for _ in range(10)]
    scores[:, 2] += 5.0
    scores[:, 3] += 5.0
    bpp = compute_haystack_bits_per_play(scores, seen, tgts, scores, seen, tgts)
    assert bpp["tau_source"] == "disjoint_val"
    assert bpp["bits_saved_vs_uniform"] > 1.0
    assert build_haystack_views(
        {
            "mulan_emb": rng.standard_normal((40, 64)).astype(np.float32),
            "clap2_emb": rng.standard_normal((40, 64)).astype(np.float32),
            "stream_mix": rng.standard_normal((40, 32)).astype(np.float32),
            "stream_stems": rng.standard_normal((40, 64)).astype(np.float32),
            "cf_d64": rng.standard_normal((40, 64)).astype(np.float32),
            "cf_d256": rng.standard_normal((40, 64)).astype(np.float32),
            "mert_emb": None,
        },
        n_items=40,
    )["mert_s"].shape[0] == 40


def test_needle_metrics_seeded_random_tie_breaking_eliminates_index_bias() -> None:
    """Audit #11 (Wave-2 probe 3D): constant scorer must not get index-order rank inflation for [0, n_base)."""
    n_base = 500
    n_total = 5000
    n_users = 200
    rng = np.random.default_rng(77)
    seen = [np.empty(0, dtype=np.int64) for _ in range(n_users)]
    # All needles sit strictly in base catalog prefix [0, n_base) ahead of distractors [n_base, n_total)
    targets = [set(rng.choice(n_base, size=5, replace=False).tolist()) for _ in range(n_users)]

    zero_scores = np.zeros((n_users, n_total), dtype=np.float32)
    rand_scores = rng.standard_normal((n_users, n_total)).astype(np.float32)

    m_zero_a = compute_needle_metrics(zero_scores, seen, targets, seed=42)
    m_zero_b = compute_needle_metrics(zero_scores, seen, targets, seed=42)
    m_zero_c = compute_needle_metrics(zero_scores, seen, targets, seed=99)
    m_rand = compute_needle_metrics(rand_scores, seen, targets, seed=42)

    # Deterministic for identical seed, distinct for different seed
    assert m_zero_a["median_best_needle_rank"] == m_zero_b["median_best_needle_rank"]
    assert m_zero_a["mean_best_needle_rank"] != m_zero_c["mean_best_needle_rank"]

    # Expected median best rank of 5 uniform draws from 5000 is ~645 (old index-order bug gave ~65!).
    assert m_zero_a["median_best_needle_rank"] > 350.0
    assert abs(m_zero_a["median_best_needle_rank"] - m_rand["median_best_needle_rank"]) < 300.0
    # Expected median all-needle rank is ~2500 (old bug gave ~250!)
    assert 2000.0 < m_zero_a["median_all_needle_rank"] < 3000.0


def test_empty_artist_distractors_fail_closed_in_filter_and_gate1() -> None:
    """Audit #11: empty/whitespace artist distractors must be dropped and rejected by Gate 1."""
    base = [TrackRecord("bench_p6", "track:1", "Radiohead", "Creep")]
    candidates = [
        TrackRecord("mtt", "clip:1", "", "Unknown Track"),
        TrackRecord("mtt", "clip:2", "   ", "Blank Artist"),
        TrackRecord("mtt", "clip:3", "Boards of Canada", "Roygbiv"),
    ]
    kept, audit = filter_clean_distractors(base, candidates)
    assert kept == [2]
    assert audit["dropped_empty_artist"] == 2

    # Direct Gate 1 check must fail closed on empty-artist distractor
    with pytest.raises(HardGateViolation):
        assert_needle_zero_leakage(base, [candidates[0]])
    with pytest.raises(HardGateViolation):
        assert_needle_zero_leakage(base, [candidates[1]])


def test_inductive_haystack_views_and_queries_invariant_to_distractors() -> None:
    """Audit #11: fitting PCA, CSLS, and c_bg strictly on fit_n/bg_n eliminates transductive distractor leakage."""
    from eigenrhythm.bench.needle_100k import solve_user_queries

    rng = np.random.default_rng(101)
    n_base = 50
    n_total = 120
    pool = {
        "mulan_emb": rng.standard_normal((n_total, 64)).astype(np.float32),
        "clap2_emb": rng.standard_normal((n_total, 64)).astype(np.float32),
        "stream_mix": rng.standard_normal((n_total, 32)).astype(np.float32),
        "stream_stems": rng.standard_normal((n_total, 64)).astype(np.float32),
        "mert_emb": rng.standard_normal((n_total, 64)).astype(np.float32),
        "cf_d64": rng.standard_normal((n_total, 64)).astype(np.float32),
        "cf_d256": rng.standard_normal((n_total, 64)).astype(np.float32),
    }
    # Inject a strongly skewed distractor distribution in [n_base:n_total)
    for k in pool:
        pool[k][n_base:] = pool[k][n_base:] * 0.1 + 10.0

    v_base = build_haystack_views(pool, n_items=n_base, fit_n=n_base, seed=7)
    v_full = build_haystack_views(pool, n_items=n_total, fit_n=n_base, seed=7)

    for key in ("mu_s", "r_mu_s", "clap2_s", "r_clap2_s", "omar_w", "r_omar_w", "stems_w", "r_stems_w", "mert_s", "r_mert_s", "cf_d64", "r_cf_d64", "cf_d256", "r_cf_d256"):
        assert np.allclose(v_full[key][:n_base], v_base[key], atol=1e-5), f"transductive leak in {key}"

    users = [
        (np.array([0, 5, 10, 15], dtype=np.int64), np.ones(4, dtype=np.float32)),
        (np.array([2, 8, 20, 35], dtype=np.int64), np.array([1.0, 2.0, 1.5, 0.5], dtype=np.float32)),
    ]
    wr_b, qc_b = solve_user_queries(v_base["mu_s"], users, bg_n=n_base)
    wr_f, qc_f = solve_user_queries(v_full["mu_s"], users, bg_n=n_base)
    assert np.allclose(wr_f, wr_b, atol=1e-5)
    assert np.allclose(qc_f, qc_b, atol=1e-5)
