"""Deterministic CPU regression & adversarial mutant tests for Adversarial Audit #4 (P0-1..P0-7 & P1-1..P1-9)."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def _load_script_module(rel_path: str, mod_name: str):
    root = Path(__file__).resolve().parents[1]
    p = root / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# P0-1: Procrustes-aligned OOF basis (no unaligned 5-fold Frankenstein matrix)
# ---------------------------------------------------------------------------


def test_p0_1_align_oof_fold_procrustes_recovers_cross_fold_geometry_zero_leakage():
    from eigenrhythm.bench.v2_inductive_eval import _fit_oof_aligned_folds, align_oof_fold_procrustes

    rng = np.random.default_rng(2026)
    n, d = 250, 32
    base = rng.standard_normal((n, d)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True) + 1e-8

    # Random orthogonal rotation simulating an independent fold-1 random-init projector + whitener
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    rot = q.astype(np.float32)
    fold0 = base.copy()
    fold1 = base @ rot

    fold0_mask = np.zeros(n, dtype=bool)
    fold0_mask[:50] = True
    fold1_mask = np.zeros(n, dtype=bool)
    fold1_mask[50:100] = True
    fold0_allow = ~fold0_mask
    fold1_allow = ~fold1_mask

    # Unaligned Frankenstein stitch destroys cross-fold inner products
    unaligned = np.zeros_like(base)
    unaligned[fold0_mask] = fold0[fold0_mask]
    unaligned[fold1_mask] = fold1[fold1_mask]
    true_cross = (base[fold0_mask] @ base[fold1_mask].T).ravel()
    unaligned_cross = (unaligned[fold0_mask] @ unaligned[fold1_mask].T).ravel()
    assert abs(float(np.corrcoef(true_cross, unaligned_cross)[0, 1])) < 0.35

    # Procrustes fit strictly on fold0_allow & fold1_allow recovers cross-fold geometry cleanly
    cf_oof_s = np.zeros_like(base)
    cf_oof_m = np.zeros_like(base)
    ref_state: dict[str, np.ndarray] = {}
    _fit_oof_aligned_folds(cf_oof_s, cf_oof_m, fold0, fold0, fold0_mask, fold0_allow, ref_state)
    f1_al, _ = _fit_oof_aligned_folds(cf_oof_s, cf_oof_m, fold1, fold1, fold1_mask, fold1_allow, ref_state)

    aligned_cross = (cf_oof_s[fold0_mask] @ cf_oof_s[fold1_mask].T).ravel()
    assert float(np.corrcoef(true_cross, aligned_cross)[0, 1]) > 0.999

    # Orthogonal isometry: within-fold inner products are preserved identically
    within_orig = fold1[fold1_mask] @ fold1[fold1_mask].T
    within_al = f1_al[fold1_mask] @ f1_al[fold1_mask].T
    assert float(np.max(np.abs(within_orig - within_al))) < 1e-4

    # Zero-leakage check: corrupting held-out fold1_mask rows in fold0/fold1 must NOT affect R
    fold1_pert = fold1.copy()
    fold1_pert[fold1_mask] = rng.standard_normal((int(fold1_mask.sum()), d)).astype(np.float32)
    f1_al_clean = align_oof_fold_procrustes(fold1, fold0, fold0_allow & fold1_allow)
    f1_al_pert = align_oof_fold_procrustes(fold1_pert, fold0, fold0_allow & fold1_allow)
    # Non-perturbed rows must be bit-identical (R was fit strictly on fit_mask)
    assert float(np.max(np.abs(f1_al_clean[~fold1_mask] - f1_al_pert[~fold1_mask]))) < 1e-6


# ---------------------------------------------------------------------------
# P0-2: No double logit_scale multiplication (d(logits)/d(cos) == logit_scale)
# ---------------------------------------------------------------------------


def test_p0_2_maxsim_no_double_logit_scale_and_clamp_50():
    from eigenrhythm.taste_xfmr.model import MaxSimScoringHead, TasteXfmrConfig

    cfg = TasteXfmrConfig.tiny(init_logit_scale=8.0)
    head = MaxSimScoringHead(cfg)

    # Unit query & candidate section vectors with known cosine similarity
    d_sec = int(cfg.d_section)
    q = torch.zeros(1, 1, d_sec, dtype=torch.float32)
    q[0, 0, 0] = 1.0
    w = torch.ones(1, 1, dtype=torch.float32)
    c_pos = torch.zeros(1, 2, d_sec, dtype=torch.float32)
    c_pos[0, :, 0] = 1.0  # cos = 1.0
    c_half = torch.zeros(1, 2, d_sec, dtype=torch.float32)
    c_half[0, :, 0] = 0.5
    c_half[0, :, 1] = float(np.sqrt(0.75))  # cos = 0.5
    c = torch.cat([c_pos, c_half], dim=0)

    scores, _, _ = head.score_sections(q, w, c)
    # d(score)/d(cos) must equal logit_scale = 8.0, NOT logit_scale^2 = 64.0
    slope = float((scores[0, 0] - scores[0, 1]).item() / (1.0 - 0.5))
    assert abs(slope - 8.0) < 1e-4

    # Verify train_tastexfmr_causal22k.py does not multiply scores_on/scores_off by logit_scale again
    src = (Path(__file__).resolve().parents[1] / "scripts/train_tastexfmr_causal22k.py").read_text(encoding="utf-8")
    assert "scores_on.float() * logit_scale" not in src
    assert "scores_off.float() * logit_scale" not in src
    assert "clamp(1.0, 50.0)" in src


# ---------------------------------------------------------------------------
# P0-3: ug1k unconditional deterministic random tie-breaking (constant-zero mutant)
# ---------------------------------------------------------------------------


def test_p0_3_ug1k_constant_zero_mutant_collapses_to_chance():
    from eigenrhythm.bench.underground_1k.evaluate import MACRO_GENRES, evaluate_ug1k_model

    rng = np.random.default_rng(42)
    n_tracks = 1200
    u_cnt = 40
    # Tracks indexed in descending popularity order (low indices = popular targets!)
    arts = np.arange(n_tracks, dtype=np.int64) // 2
    held_r6_arr = np.arange(0, 240, dtype=np.int64)
    held_r6_set = set(held_r6_arr.tolist())
    is_ultra = np.arange(n_tracks) >= 600
    track_genre_id = np.zeros(n_tracks, dtype=np.int64)
    train_user_pop = np.linspace(100.0, 1.0, n_tracks, dtype=np.float64)
    neutral_emb = rng.standard_normal((n_tracks, 16)).astype(np.float32)
    neutral_emb /= np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8

    t_splits, c_splits, c_sticky, r6_tests = [], [], [], []
    # Bias positives heavily into the top-20 lowest indices so index-order tie-breaking would inflate NDCG!
    for ui in range(u_cnt):
        tr = np.arange(300 + ui * 5, 300 + ui * 5 + 5, dtype=np.int64)
        seen_a = set(arts[tr].tolist())
        cold_tgts = {int(ui % 15), int((ui + 1) % 15)}  # strictly in indices 0..14!
        r6_tgts = {int(ui % 15), int((ui + 2) % 15)}
        t_splits.append(SimpleNamespace(train_tracks=set(tr.tolist()), new_test_tracks=cold_tgts))
        c_splits.append(SimpleNamespace(seen_artists=seen_a, test_tracks=cold_tgts))
        c_sticky.append(set())
        r6_tests.append(r6_tgts)

    g0 = MACRO_GENRES[0]
    n_g = len(MACRO_GENRES)
    corpus = {
        "N": n_tracks,
        "U": u_cnt,
        "track_artist_id": arts,
        "held_r6_arr": held_r6_arr,
        "held_r6_set": held_r6_set,
        "is_ultra_ug": is_ultra,
        "long_tail_mask": np.ones(n_tracks, dtype=bool),
        "users": [SimpleNamespace(genre_bucket=g0, user_id=ui) for ui in range(u_cnt)],
        "r6_train_items": [np.arange(300 + ui * 5, 300 + ui * 5 + 5, dtype=np.int64) for ui in range(u_cnt)],
        "track_genre_id": track_genre_id,
        "n_genres": n_g,
        "user_genres": [g0] * u_cnt,
        "user_genre_dists": np.full((u_cnt, n_g), 1.0 / n_g, dtype=np.float64),
        "train_user_pop": train_user_pop,
        "train_play_sum": train_user_pop.copy(),
        "ext_track_plays": train_user_pop.copy(),
        "global_train_plays": train_user_pop.copy(),
        "t_splits": t_splits,
        "c_splits": c_splits,
        "c_sticky_test_tracks": c_sticky,
        "r6_seen_artists": [c.seen_artists for c in c_splits],
        "r6_test_tracks": r6_tests,
    }
    zeros = np.zeros((u_cnt, n_tracks), dtype=np.float32)
    # Without random tie-breaking, cold_ndcg@20 and r6_ndcg@20 would be ~0.25-0.45!
    # With unconditional random tie-breaking, both must collapse near chance.
    for cap in (2, None):
        res, _, _, _ = evaluate_ug1k_model(
            corpus,
            neutral_emb,
            temporal_scores=zeros,
            cold_scores=zeros,
            r6_scores=zeros,
            max_per_artist=cap,
            is_sparse_api=False,
            n_boot=20,
            seed=7,
        )
        assert float(res["cold_unseen_artist"]["ndcg@20"]["mean"]) < 0.015
        assert float(res["zero_play_cold_start"]["ndcg@20"]["mean"]) < 0.035


# ---------------------------------------------------------------------------
# P0-4: Gate 2 (assert_depth_variance_flat) rejects depth mean-shift cheating
# ---------------------------------------------------------------------------


def test_p0_4_gate2_rejects_depth_mean_shift_mutants():
    from eigenrhythm.bench.eval_harness import HardGateViolation, assert_depth_variance_flat, compute_artist_other_counts

    rng = np.random.default_rng(7)
    # 200 singleton artists (d==0) + 10 deep artists with 25 tracks each (d==24 >= 16)
    arts = np.concatenate([
        np.arange(200, dtype=np.int64),
        np.repeat(np.arange(200, 210, dtype=np.int64), 25),
    ])
    n_other = compute_artist_other_counts(arts)
    noise = rng.standard_normal((40, len(arts))).astype(np.float64)

    # Clean Gaussian noise must PASS
    rep = assert_depth_variance_flat(noise, arts, max_ratio=1.05)
    assert rep["passed"] is True
    assert rep["mean_shift"] < 0.20

    # Cheat Mutant A: +5.0 * (d >= 16) preserves std identically (ratio ~ 1.0) but MUST FAIL!
    cheat_a = noise + 5.0 * (n_other >= 16)[None, :]
    with pytest.raises(HardGateViolation, match="mean-shift"):
        assert_depth_variance_flat(cheat_a, arts, max_ratio=1.05)

    # Cheat Mutant B: +0.5 * log1p(n_other) MUST FAIL!
    cheat_b = noise + 0.5 * np.log1p(n_other)[None, :]
    with pytest.raises(HardGateViolation, match="mean-shift"):
        assert_depth_variance_flat(cheat_b, arts, max_ratio=1.05)


# ---------------------------------------------------------------------------
# P0-5: MusicBrainz SPA MBID filtering, negative sentinel preservation, deezer_artist_id union
# ---------------------------------------------------------------------------


def test_p0_5_spa_mbids_negative_sentinels_and_deezer_artist_id():
    from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids
    from eigenrhythm.taste_xfmr.data_packer import ZeroLeakageBlocklist
    from eigenrhythm.textnorm import MUSICBRAINZ_SPA_MBIDS

    assert len(MUSICBRAINZ_SPA_MBIDS) == 4
    spa_unknown = "125ec42a-7229-4250-afc5-e057484327fe"
    spa_va = "89ad4ac3-39f7-470e-963a-56509c546377"

    # 1. SPA MBIDs must NEVER merge unrelated artists
    arts = np.array([10, 20, 30, 40], dtype=np.int64)
    out = canonicalize_entity_artist_ids(
        arts,
        artist_mbids=[spa_unknown, spa_unknown, spa_va, spa_va],
    )
    assert len(set(out.tolist())) == 4

    # 2. Negative sentinel artist IDs (< 0) stay unmerged negative singletons
    out_neg = canonicalize_entity_artist_ids(
        np.array([-1, -1, 10], dtype=np.int64),
        artist_mbids=[None, None, None],
    )
    assert out_neg[0] < 0 and out_neg[1] < 0 and out_neg[0] != out_neg[1]
    assert out_neg[2] >= 0

    # 3. deezer_artist_ids unions fragmented artist IDs
    out_dz = canonicalize_entity_artist_ids(
        np.array([10, 20, 30], dtype=np.int64),
        deezer_artist_ids=[99999, 99999, 88888],
    )
    assert out_dz[0] == out_dz[1] and out_dz[0] != out_dz[2]

    # 4. ZeroLeakageBlocklist must ignore SPA MBIDs
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_track(artist="Some Blocked Artist", title="Blocked Song", art_mbid=spa_unknown)
    blocked, reason = bl.is_track_blocked(
        artist="Completely Unrelated Artist",
        title="Other Song",
        art_mbid=spa_unknown,
    )
    assert blocked is False and reason == ""


def test_p0_5_readonly_real_p6_sqlite_spa_smoke():
    """Fast read-only (?mode=ro) smoke check against real bench_p6/corpus.sqlite when present."""
    from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids

    db_path = Path("/home/q/Development/Projects/music-discovery/data/bench_p6/corpus.sqlite")
    if not db_path.is_file():
        pytest.skip("local bench_p6/corpus.sqlite not present")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT norm_artist, artist_mbid, deezer_track_id, deezer_artist_id "
            "FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id LIMIT 500"
        ).fetchall()
    finally:
        con.close()
    assert len(rows) > 0
    art_map: dict[str, int] = {}
    arts = np.array([art_map.setdefault(str(r[0] or ""), len(art_map)) for r in rows], dtype=np.int64)
    out = canonicalize_entity_artist_ids(
        arts,
        artist_mbids=[r[1] for r in rows],
        deezer_track_ids=[r[2] for r in rows],
        deezer_artist_ids=[r[3] for r in rows],
    )
    assert len(out) == len(rows)


# ---------------------------------------------------------------------------
# P0-6: RawAudioSectionTokenizer packed 2496-d aspect slicing + fail-closed
# ---------------------------------------------------------------------------


def test_p0_6_raw_audio_section_tokenizer_2496_sentinel_blocks():
    from eigenrhythm.taste_xfmr.model import RawAudioSectionTokenizer, TasteXfmrConfig, TrackAudioFeatures

    cfg = TasteXfmrConfig.wave0_aspect6(
        "tiny",
        global_acoustic_dim=2496,
        clap2_l_dim=0,
        cf_dim=0,
    )
    tok = RawAudioSectionTokenizer(cfg)
    assert tok.aspect_in_dims[:4] == (512, 512, 960, 512)

    # Sentinel block probe: mulan=1, clap2=2, mert=3, clap2_l=4
    g = torch.cat([
        torch.full((2, 512), 1.0),
        torch.full((2, 512), 2.0),
        torch.full((2, 512), 3.0),
        torch.full((2, 960), 4.0),
    ], dim=-1)
    audio = TrackAudioFeatures(
        stream_compact=torch.zeros(2, cfg.n_streams, cfg.temporal_k, cfg.compact_dim),
        trajectory=torch.zeros(2, cfg.trajectory_dim),
        dynamics_16=torch.zeros(2, cfg.dynamics_dim),
        stem_active=torch.zeros(2, cfg.temporal_k, cfg.n_stems_gate),
        global_acoustic=g,
    )
    # Hook aspect_projs[0..3] inputs to verify exact modality boundaries
    seen: list[torch.Tensor] = []
    handles = [
        tok.aspect_projs[i].register_forward_pre_hook(lambda _m, inp: seen.append(inp[0].detach().clone()))
        for i in range(4)
    ]
    try:
        out = tok(audio, return_aspects=True)
    finally:
        for h in handles:
            h.remove()
    aspect_tok = out[3]
    assert aspect_tok.shape == (2, cfg.temporal_k, 6, cfg.d_aspect)
    # aspect order: [0]=mulan(1.0), [1]=clap2(2.0), [2]=clap2_l(4.0), [3]=mert(3.0)
    assert torch.allclose(seen[0], torch.full_like(seen[0], 1.0))
    assert torch.allclose(seen[1], torch.full_like(seen[1], 2.0))
    assert torch.allclose(seen[2], torch.full_like(seen[2], 4.0))
    assert torch.allclose(seen[3], torch.full_like(seen[3], 3.0))

    # Ambiguous global_acoustic_dim=2496 with non-zero clap2_l_dim must fail closed
    cfg_bad = TasteXfmrConfig.wave0_aspect6("tiny", global_acoustic_dim=2496, clap2_l_dim=960, cf_dim=0)
    with pytest.raises(ValueError, match="Ambiguous Wave-0"):
        RawAudioSectionTokenizer(cfg_bad)


# ---------------------------------------------------------------------------
# P0-7: pack_lb_causal22k Deezer ID parsing & split_artists/MBID union-find
# ---------------------------------------------------------------------------


def test_p0_7_load_catalog_meta_parses_wave4_and_union_find_collabs(tmp_path: Path):
    pack_mod = _load_script_module("scripts/pack_lb_causal22k.py", "pack_lb_causal22k_test")
    from eigenrhythm.taste_xfmr.data_packer import CatalogManifestIndex, CatalogTrackMeta

    w4_dir = tmp_path / "wave4_expansion"
    w4_dir.mkdir(parents=True)
    (w4_dir / "wave4_manifest.jsonl").write_text(
        json.dumps({
            "stem": "dz_12345678",
            "track_id": "deezer:12345678",
            "artist_raw": "Artist Alpha feat. Artist Beta",
            "title_raw": "Some Song",
            "artist_mbid": "125ec42a-7229-4250-afc5-e057484327fe",  # SPA should be stripped!
        }) + "\n",
        encoding="utf-8",
    )
    meta = pack_mod._load_catalog_meta_by_idx(tmp_path, ["dz_12345678"])
    assert 0 in meta
    assert meta[0]["deezer_track_id"] == "12345678"
    assert meta[0]["art_norm"] == "artist alpha"
    assert meta[0]["artist_mbid"] == ""  # SPA stripped

    # CatalogManifestIndex unions collaborations & non-SPA artist_mbid
    cidx = CatalogManifestIndex([
        CatalogTrackMeta(idx=0, track_id="t0", artist="Artist Alpha", title="Song 1", art_mbid="aaaa1111-1111-1111-1111-111111111111"),
        CatalogTrackMeta(idx=1, track_id="t1", artist="Artist Alpha feat. Artist Beta", title="Song 2", art_mbid=""),
        CatalogTrackMeta(idx=2, track_id="t2", artist="Alpha Alias", title="Song 3", art_mbid="aaaa1111-1111-1111-1111-111111111111"),
        CatalogTrackMeta(idx=3, track_id="t3", artist="Unrelated Gamma", title="Song 4", art_mbid="125ec42a-7229-4250-afc5-e057484327fe"),
        CatalogTrackMeta(idx=4, track_id="t4", artist="Unrelated Delta", title="Song 5", art_mbid="125ec42a-7229-4250-afc5-e057484327fe"),
    ])
    assert cidx.artist_ids[0] == cidx.artist_ids[1] == cidx.artist_ids[2]
    assert cidx.artist_ids[3] != cidx.artist_ids[4]
    assert cidx.artist_ids[3] != cidx.artist_ids[0]


# ---------------------------------------------------------------------------
# P1-2: Stage-2 wires clap2_l_s & cf_enc_s, drops dead/dup cols, imputes singleton LOO
# ---------------------------------------------------------------------------


def test_p1_2_stage2_features_wire_new_heads_and_impute_singleton_loo():
    from eigenrhythm.model.phase8_wave1 import (
        WAVE1_CF_FEATURE_INDICES,
        WAVE1_S2_CLEAN_FEATURES,
        build_wave1_stage2_features,
    )

    assert WAVE1_S2_CLEAN_FEATURES[25] == "clap2_l_s_ridge_z"
    assert WAVE1_S2_CLEAN_FEATURES[26] == "cf_enc_s_ridge_z"
    assert 25 not in WAVE1_CF_FEATURE_INDICES
    assert 26 in WAVE1_CF_FEATURE_INDICES

    rng = np.random.default_rng(123)
    n, d = 60, 16

    def _unit():
        x = rng.standard_normal((n, d)).astype(np.float32)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    # First 30 tracks are singleton artists (1 track each), next 30 are 6 artists x 5 tracks
    arts = np.concatenate([np.arange(30, dtype=np.int64), np.repeat(np.arange(30, 36, dtype=np.int64), 5)])
    views = {
        "cf_s": _unit(), "cf_m": _unit(), "mu_s": _unit(), "mert_s": _unit(),
        "clap2_s": _unit(), "clap2_l_s": _unit(), "cf_enc_s": _unit(),
        "omar_w": _unit(), "stems_w": _unit(),
        "r_cf_s": np.zeros(n, dtype=np.float32), "r_mu_s": np.zeros(n, dtype=np.float32),
        "r_mert_s": np.zeros(n, dtype=np.float32), "r_clap2_s": np.zeros(n, dtype=np.float32),
        "r_omar_w": np.zeros(n, dtype=np.float32), "r_stems_w": np.zeros(n, dtype=np.float32),
    }
    user_items = [(np.arange(5, dtype=np.int64), np.ones(5, dtype=np.float32)) for _ in range(3)]
    cands = [np.arange(5, 45, dtype=np.int64) for _ in range(3)]
    s1 = rng.standard_normal((3, n)).astype(np.float32)
    feats, _, _, names = build_wave1_stage2_features(
        user_items, cands, s1, views, arts,
        atyp_clap2=np.zeros(n, dtype=np.float32),
        atyp_mulan=np.zeros(n, dtype=np.float32),
    )
    assert feats.shape == (3, 40, len(names))
    # Col 25 (clap2_l_s) is active (non-zero), col 26 (cf_enc_s) is distinct from col 3 (cf_s_ridge_z)
    assert float(np.max(np.abs(feats[:, :, 25]))) > 0.5
    assert float(np.max(np.abs(feats[:, :, 26] - feats[:, :, 3]))) > 0.5
    # Singleton LOO features (cols 34..37) are non-zero for singleton candidates (indices 5..29 -> pos 0..24)
    assert float(np.std(feats[0, :25, 34])) > 0.1


# ---------------------------------------------------------------------------
# P1-3: final_branch_gate init, scalar RMSNorm balance, fit_catalog_mean
# ---------------------------------------------------------------------------


def test_p1_3_branch_gate_scalar_rms_balance_and_catalog_mean():
    from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, TrackAudioFeatures, UserTasteTransformer

    cfg = TasteXfmrConfig.with_v22_heads("tiny", use_final_block_branch=True, cf_dim=0, global_acoustic_dim=0)
    model = UserTasteTransformer(cfg)
    assert model.final_branch_gate is not None
    assert float(model.final_branch_gate.bias[0].item()) == 0.0
    assert abs(float(model.final_branch_gate.bias[1].item()) - (-1.5)) < 1e-5
    probs = torch.softmax(model.final_branch_gate.bias, dim=0)
    assert float(probs[1].item()) > 0.15  # not dead 0.0025!

    # Scalar RMS balance: stem_active=1.0, dynamics=1.0 should NOT dominate sec_in_norm energy
    n = 4
    sc = torch.randn(n, cfg.n_streams, cfg.temporal_k, cfg.compact_dim)
    sc = sc / (sc.norm(dim=-1, keepdim=True) + 1e-6)
    audio = TrackAudioFeatures(
        stream_compact=sc,
        trajectory=torch.ones(n, cfg.trajectory_dim),
        dynamics_16=torch.ones(n, cfg.dynamics_dim),
        stem_active=torch.ones(n, cfg.temporal_k, cfg.n_stems_gate),
    )
    _, _, _, parts, _, _, _, _ = model.audio_tokenizer._prepare_inputs(audio)
    # parts[0] = sec_streams, parts[1..4] = balanced scalars
    e_streams = float(parts[0].pow(2).sum().item())
    e_scalars = float(sum(p.pow(2).sum().item() for p in parts[1:5]))
    assert e_scalars / (e_streams + e_scalars) < 0.05

    # fit_catalog_mean populates non-zero catalog_mean
    assert float(model.catalog_mean.norm().item()) == 0.0
    model.fit_catalog_mean(audio, batch_size=2)
    assert float(model.catalog_mean.norm().item()) > 0.5


# ---------------------------------------------------------------------------
# P1-4: TTT centering, z-scored aspect ridge, SNR-damped Adam
# ---------------------------------------------------------------------------


def test_p1_4_ttt_centering_zscore_aspect_and_snr_damped_adam(tmp_path: Path):
    from eigenrhythm.taste_xfmr.ttt_adapter import (
        MultiViewTrackBank,
        TTTAdapterConfig,
        fit_ttt_aspect_weights,
        fit_ttt_lowrank_adapter,
    )

    rng = np.random.default_rng(7)
    n, d = 64, 16
    # Collapsed anisotropic view (high mean offset + small signal) vs isotropic noise view
    mean_dir = np.ones((1, d), dtype=np.float32)
    sig = rng.standard_normal((n, d)).astype(np.float32) * 0.05
    collapsed = mean_dir + sig
    npz_p = tmp_path / "emb.npz"
    np.savez(npz_p, mert_emb=collapsed, mulan_emb=rng.standard_normal((n, d)).astype(np.float32))

    bank_raw = MultiViewTrackBank.from_eval_emb_npz(npz_p, include_cf=False, center_views=False)
    bank_ctr = MultiViewTrackBank.from_eval_emb_npz(npz_p, include_cf=False, center_views=True)
    # Centering eliminates the cone collapse (mean pairwise cosine drops from >0.95 to ~0.0)
    raw_cos = float((bank_raw.views["mert"] @ bank_raw.views["mert"].T).mean().item())
    ctr_cos = float((bank_ctr.views["mert"] @ bank_ctr.views["mert"].T).mean().item())
    assert raw_cos > 0.90 and abs(ctr_cos) < 0.15

    # Standardized A_aspect_ridge still allocates meaningful weight to a low-spread high-SNR view
    prefix = list(range(12))
    st = fit_ttt_aspect_weights(bank_ctr, prefix, cfg=TTTAdapterConfig(aspect_solver="ridge"))
    assert torch.isfinite(st.weights).all() and abs(float(st.weights.sum().item()) - 1.0) < 1e-5

    # SNR-damped Adam does not blow up near-zero noise coordinates
    lr_st = fit_ttt_lowrank_adapter(
        bank_ctr, prefix, cfg=TTTAdapterConfig(lowrank_solver="adam", lowrank_steps=3, lowrank_lr=0.15)
    )
    assert torch.isfinite(lr_st.diag_delta).all() and float(lr_st.diag_delta.abs().max().item()) <= 0.25


# ---------------------------------------------------------------------------
# P1-5 & P1-6: Deezer preview dedupe & eval_bench_p6 r6_seen_artists filtering
# ---------------------------------------------------------------------------


def test_p1_5_and_p1_6_deezer_dedupe_and_r6_seen_filter():
    from eigenrhythm.bench.eval_harness import CallableRankerPlugin, eval_bench_p6
    from eigenrhythm.bench.eval_p6b import rank_subset_tiebreak

    # P1-5: Duplicate deezer_track_id previews never occupy two Top-K slots
    scores = np.array([10.0, 10.0, 9.0, 8.0], dtype=np.float32)
    cands = np.array([0, 1, 2, 3], dtype=np.int64)
    dz_ids = [555, 555, 666, 777]
    top = rank_subset_tiebreak(scores, cands, top_k=3, seed=7, deezer_track_ids=dz_ids)
    assert len(top) == 3
    assert len({dz_ids[i] for i in top.tolist()}) == 3

    # P1-6: eval_bench_p6 filters r6_seen_artists out of held_r6
    arts = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    held_r6 = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    # Track 1 belongs to artist 0 (seen in r6_train_items); giving track 1 huge score must NOT push target 2 down!
    sc_r6 = np.array([[0.0, 100.0, 5.0, 1.0, 0.5, 0.1]], dtype=np.float32)
    sc_cold = np.array([[0.0, 0.0, 5.0, 1.0, 0.5, 0.1]], dtype=np.float32)
    u = {
        "c_train_items": (np.array([0]), np.array([1.0])),
        "c_seen_artists": {0},
        "c_test_tracks": {2},
        "r6_train_items": (np.array([0]), np.array([1.0])),
        "r6_test_tracks": {2},
        "activity_bucket": "light",
    }
    ctx = {
        "arts": arts,
        "eval_users": [u],
        "plays_p6": np.ones(6, dtype=np.float64),
        "lt_mask": np.ones(6, dtype=bool),
        "neutral_emb": np.eye(6, dtype=np.float32),
        "track_dom_genre": np.zeros(6, dtype=np.int64),
        "held_r6": held_r6,
        "base_scores": sc_cold,
        "r6_eval_ctx": {"base_scores": sc_r6},
    }
    pl = CallableRankerPlugin("test_r6", lambda c: c["base_scores"])
    res = eval_bench_p6(pl, ctx, cap=2, n_boot=10, enforce_depth_gate=False)
    # Because track 1 (artist 0) was filtered from held_r6, track 2 is ranked #1 -> r6_ndcg@20 == 1.0!
    assert abs(float(res["r6_ndcg@20"]) - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# P1-7: build_shards_4096_v2 & data_packer edge cases
# ---------------------------------------------------------------------------


def test_p1_7_shards_v2_skip_gating_short_tracks_and_data_packer_guards(tmp_path: Path):
    v2_mod = _load_script_module("scripts/build_shards_4096_v2.py", "build_shards_4096_v2_test")
    from eigenrhythm.taste_xfmr.data_packer import (
        InteractionEvent,
        PackerConfig,
        UserSequenceRecord,
        ZeroLeakageBlocklist,
        ZeroLeakagePackError,
        _assign_user_split,
        _flush_shard,
        _new_shard_buffer,
        iter_listenbrainz_jsonl,
        pack_user_sequences,
    )

    # 1. Skipped plays must NOT promote track to repeat2/sticky3+
    items = np.array([10, 10, 10], dtype=np.int64)
    arts = np.array([1, 1, 1], dtype=np.int64)
    # Event 0 -> 1 after 15s (skip!), Event 1 -> 2 after 15s (skip!), Event 2 is final play
    ts = np.array([1_700_000_000, 1_700_000_015, 1_700_000_030], dtype=np.int64)
    sig = v2_mod.compute_user_signals_v2(items, arts, ts)
    assert sig["is_skip_proxy"].tolist() == [1, 1, 0]
    # Because events 0 and 1 were skipped, event 2 has 0 prior non-skip plays -> plays_so_far_track[2] == 1!
    assert int(sig["plays_so_far_track"][2]) == 1

    # 2. Short 35s track played 36s is NOT a skip (durs > 0 guard, not durs > 60!)
    durs = np.full(20, 35.0, dtype=np.float32)
    sig_short = v2_mod.compute_user_signals_v2(
        np.array([1, 2], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
        np.array([1000, 1036], dtype=np.int64),
        track_durations=durs,
    )
    assert int(sig_short["is_skip_proxy"][0]) == 0

    # 3. listened_ms=0 must produce completion_ratio=0.0 (not None!) + artist_mbids[1:] preserved
    lb_p = tmp_path / "lb.jsonl"
    lb_p.write_text(
        json.dumps({
            "user_name": "u_test",
            "listened_at": 1700000000,
            "track_metadata": {
                "artist_name": "Main Artist",
                "track_name": "Track Zero",
                "additional_info": {
                    "recording_mbid": "rec-1",
                    "duration_ms": 200000,
                    "listened_ms": 0,
                    "artist_mbids": ["mbid-main", "mbid-featured-blocked"],
                },
            },
        }) + "\n",
        encoding="utf-8",
    )
    recs = list(iter_listenbrainz_jsonl(lb_p, rec_mbid_lookup={"rec-1": 0}))
    assert len(recs) == 1
    ev0 = recs[0].events[0]
    assert ev0.completion_ratio == 0.0
    assert "mbid-featured-blocked" in ev0.extra_art_mbids

    # 4. NaN timestamp fails closed with ZeroLeakagePackError
    bl = ZeroLeakageBlocklist()
    nan_rec = UserSequenceRecord(
        user_key="u_nan",
        source_name="lb",
        catalog="c",
        events=[
            InteractionEvent(item_idx=0, timestamp=1000.0),
            InteractionEvent(item_idx=1, timestamp=float("nan")),
            InteractionEvent(item_idx=2, timestamp=500.0),
            InteractionEvent(item_idx=3, timestamp=1200.0),
        ],
        has_real_timestamps=True,
    )
    with pytest.raises(ZeroLeakagePackError, match="Non-finite timestamp"):
        pack_user_sequences([nan_rec], tmp_path / "out_nan", blocklist=bl, cfg=PackerConfig(min_history_len=3))

    # 5. _assign_user_split is invariant to source_name
    for u_i in range(20):
        uk = f"user_{u_i}"
        assert _assign_user_split(2026, "lb", uk, 0.1, 0.1) == _assign_user_split(2026, "lastfm", uk, 0.1, 0.1)

    # 6. _flush_shard preserves hist_play_count=70000 without float16 inf overflow
    buf = _new_shard_buffer()
    buf["user_ptr"].append(1)
    buf["target_ptr"].append(1)
    buf["user_split"].append(0)
    buf["user_source"].append(0)
    buf["user_catalog"].append(0)
    buf["user_has_real_ts"].append(1)
    buf["hist_item_idx"].append(0)
    buf["hist_completion"].append(1.0)
    buf["hist_play_count"].append(70000.0)
    buf["hist_recency_sec"].append(0.0)
    buf["hist_delta_prev_sec"].append(0.0)
    buf["hist_session_boundary"].append(1)
    buf["hist_is_synthetic_skip"].append(0)
    buf["target_item_idx"].append(1)
    buf["target_completion"].append(1.0)
    sdir = tmp_path / "shard_0"
    _flush_shard(sdir, buf)
    pc_arr = np.load(sdir / "hist_play_count.npy")
    assert np.isfinite(pc_arr).all() and float(pc_arr[0]) == 70000.0


# ---------------------------------------------------------------------------
# P1-8: TasteXfmrLoss hard-neg InfoNCE uses unshifted logits (not adj_logits)
# ---------------------------------------------------------------------------


def test_p1_8_tastexfmr_loss_hard_neg_uses_unshifted_logits():
    from eigenrhythm.taste_xfmr.train import TasteLossConfig, TasteXfmrLoss

    loss_fn = TasteXfmrLoss(
        TasteLossConfig(w_listwise=0.0, w_hard_neg=1.0, w_skip_veto=0.0, hard_neg_k=2)
    )
    logits = torch.tensor([[2.0, 1.5, 0.1, 0.0]], dtype=torch.float32, requires_grad=True)
    pos_mask = torch.tensor([[True, False, False, False]])
    outputs = {
        "logits": logits,
        "raw_scores": logits,
        "veto_penalty": torch.zeros_like(logits),
        "has_skips": torch.tensor([False]),
    }
    log_q_zero = torch.zeros_like(logits)
    log_q_shift = torch.tensor([[0.0, 0.0, -7.07, -7.07]], dtype=torch.float32)

    l_zero, _ = loss_fn(outputs, pos_mask, log_q_correction=log_q_zero, return_metrics=False)
    l_shift, _ = loss_fn(outputs, pos_mask, log_q_correction=log_q_shift, return_metrics=False)
    # Hard-neg InfoNCE must be 100% invariant to log_q_correction!
    assert abs(float(l_zero.item()) - float(l_shift.item())) < 1e-6


# ---------------------------------------------------------------------------
# P1-9: Audio DSP (quality, center_decode, chunks, hygiene) & textnorm
# ---------------------------------------------------------------------------


def test_p1_9_audio_dsp_and_textnorm_mutants():
    from eigenrhythm.audio.center_decode import _fast_resample_2d
    from eigenrhythm.audio.chunks import choose_sections
    from eigenrhythm.audio.hygiene import compute_compact_fingerprint
    from eigenrhythm.audio.quality import analyse_spectrum, spectrum_db
    from eigenrhythm.textnorm import norm_artist, split_artists

    # 1. quality.analyse_spectrum: 14 kHz brickwall low-passed noise @ 44.1 kHz (no Nyquist spike!)
    rng = np.random.default_rng(7)
    sr = 44_100
    white = rng.standard_normal(sr * 3).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(len(white), 1.0 / sr)
    spec[freqs > 14_000.0] = 0.0
    lp = np.fft.irfft(spec, len(white)).astype(np.float32)
    f, S = spectrum_db(lp, sr)
    cutoff, _, _, _ = analyse_spectrum(f, S)
    assert cutoff < 15_500.0, f"Nyquist zero-padding spike inflated cutoff to {cutoff:.1f} Hz"

    # 2. center_decode._fast_resample_2d: 18 kHz sine 44.1 kHz -> 24 kHz has near-zero aliasing
    t = np.arange(44_100, dtype=np.float32) / 44_100.0
    sine_18k = np.sin(2.0 * np.pi * 18_000.0 * t).astype(np.float32)
    pcm_in = np.stack([sine_18k, sine_18k], axis=1)
    pcm_out = _fast_resample_2d(pcm_in, 44_100, 24_000)
    aliased_rms = float(np.sqrt(np.mean(pcm_out[2000:-2000] ** 2)))
    assert aliased_rms < 0.02, f"Aliasing RMS too high: {aliased_rms:.4f}"

    # 3. chunks.choose_sections: single NaN sample must fail closed (ValueError)
    y60 = rng.standard_normal(24_000 * 60).astype(np.float32) * 0.1
    y60[12345] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        choose_sections(y60, 24_000, 10.0)

    # 4. hygiene.compute_audio_fingerprint: temporal vocal band (3.5 kHz) change must affect fingerprint
    sr_fp = 24_000
    t_fp = np.arange(sr_fp * 6, dtype=np.float32) / sr_fp
    base_sig = 0.2 * np.sin(2.0 * np.pi * 440.0 * t_fp)
    mod_sig = base_sig.copy()
    # Inject strong 3.5 kHz vocal presence ONLY in the last third
    mod_sig[sr_fp * 4 :] += 0.5 * np.sin(2.0 * np.pi * 3500.0 * t_fp[sr_fp * 4 :])
    fp_a = compute_compact_fingerprint(base_sig, sr_fp)
    fp_b = compute_compact_fingerprint(mod_sig, sr_fp)
    assert fp_a != fp_b

    # 5. textnorm fixes
    assert split_artists("X Japan") == ["x japan"]
    assert split_artists("Drake & The Weeknd") == ["drake", "weeknd"]
    assert norm_artist("BICIØ") == "bicio"
    assert norm_artist("Lars Strøm") == "lars strom"
    assert norm_artist("Łïnx Łïnüx") == "linx linux"


# ---------------------------------------------------------------------------
# Audit #4 Gate Blockers: use_crucible_head factory kwarg & catalog_mean EMA/best_state sync
# ---------------------------------------------------------------------------


def test_audit4_gate_blocker_1_use_crucible_head_factories_and_builder():
    from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, UserTasteTransformer

    mod = _load_script_module("scripts/train_tastexfmr_causal22k.py", "train_causal22k_gate1")

    for w0 in (False, True):
        mcfg = mod.build_causal22k_model_config(
            preset="tiny",
            wave0_aspect6=w0,
            cf_dim=32,
            cf_dropout_prob=0.25,
            global_acoustic_dim=2496 if w0 else 1536,
            acoustic_mrl_dim=64,
            dropout=0.1,
            use_parattt_hybrid=False,
            use_final_block_branch=False,
            use_crucible_head=False,
        )
        assert mcfg.use_crucible_head is False
        m = UserTasteTransformer(mcfg)
        assert m.crucible_head is None

    # Legacy default preserves crucible_head is not None
    mcfg_legacy = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dim=32)
    assert mcfg_legacy.use_crucible_head is True
    assert UserTasteTransformer(mcfg_legacy).crucible_head is not None


def test_audit4_gate_blocker_2_catalog_mean_synced_to_ema_and_best_and_final_state():
    from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, TrackAudioFeatures, UserTasteTransformer

    mod = _load_script_module("scripts/train_tastexfmr_causal22k.py", "train_causal22k_gate2")
    torch.manual_seed(13)
    mcfg = TasteXfmrConfig.tiny(
        cf_dim=0,
        use_catalog_mean_center=True,
        use_crucible_head=False,
    )
    model = UserTasteTransformer(mcfg)
    ema = mod.ModelEMA(model, decay=0.99)
    best_state = ema.cpu_state_dict(model)
    assert torch.all(best_state["catalog_mean"] == 0.0)

    B = 8
    cat_audio = TrackAudioFeatures(
        stream_compact=torch.randn(B, mcfg.n_streams, mcfg.temporal_k, mcfg.compact_dim),
        trajectory=torch.randn(B, mcfg.trajectory_dim),
        dynamics_16=torch.randn(B, mcfg.dynamics_dim),
        stem_active=torch.ones(B, mcfg.temporal_k, mcfg.n_stems_gate),
    )
    ema.apply_to(model)
    fitted = mod.fit_and_sync_catalog_mean(model, ema, cat_audio, best_state=best_state, batch_size=4)
    assert fitted is not None
    expected = model.catalog_mean.detach().cpu().clone()
    final_state = ema.cpu_state_dict(model)
    ema.restore(model)

    assert float(expected.abs().max().item()) > 1e-4
    assert torch.allclose(final_state["catalog_mean"], expected, atol=1e-6)
    assert torch.allclose(best_state["catalog_mean"], expected, atol=1e-6)
    assert torch.allclose(ema.shadow["catalog_mean"].cpu(), expected, atol=1e-6)

