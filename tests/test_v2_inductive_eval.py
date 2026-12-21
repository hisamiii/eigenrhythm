"""CPU unit & invariant tests for `eigenrhythm.bench.v2_inductive_eval` and `scripts/eval_v2_inductive.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.eval_suite import (
    UserData,
    make_cold_artist_split,
    make_temporal_split,
)
from eigenrhythm.bench.phase6g import make_p6g_v3_config
from eigenrhythm.bench.underground_1k.evaluate import MACRO_GENRES
from eigenrhythm.bench.v2_inductive_eval import (
    _fit_fold_inductive_precisions_and_bg,
    _strip_depth_correlated_cols,
    build_lb_rdlae_pairs_and_svd,
    build_rich_encoder_views,
    fit_whiten_allow_only,
    get_cf_projector_audio_inputs,
    make_stage1_specs_with_optional_heads,
    run_random_noise_inductive_mutant_ug1k,
    sample_ug1k_ext_users,
    score_3chunk_maxsim_stage1,
    train_inductive_cf_bundle,
)
from eigenrhythm.model.unified_v3 import train_attentive_stats_cf_projector


def test_fit_whiten_allow_only_zero_leakage() -> None:
    """Held-out rows (allow_mask=False) must have zero effect on whitener parameters or allowed outputs."""
    rng = np.random.default_rng(7)
    X_clean = rng.standard_normal((80, 24)).astype(np.float32)
    allow = np.ones(80, dtype=bool)
    allow[60:] = False

    X_mut = X_clean.copy()
    X_mut[60:] = 999.0 * rng.standard_normal((20, 24)).astype(np.float32)

    W_clean, wh_clean = fit_whiten_allow_only(X_clean, allow_mask=allow, k=16, eps_ratio=0.02, seed=7)
    W_mut, wh_mut = fit_whiten_allow_only(X_mut, allow_mask=allow, k=16, eps_ratio=0.02, seed=7)

    assert np.allclose(W_clean[allow], W_mut[allow], atol=1e-6)
    assert np.allclose(wh_clean.mean, wh_mut.mean, atol=1e-6)
    assert np.allclose(np.linalg.norm(W_clean, axis=1), 1.0, atol=1e-5)


def test_build_rich_encoder_views_and_cf_inputs_contract(tmp_path: Path) -> None:
    """build_rich_encoder_views produces finite unit-norm views and exposes trajectory toggle."""
    rng = np.random.default_rng(11)
    n_tracks, n_chunks, k_sub = 96, 3, 6
    npz_path = tmp_path / "synth_v21.npz"
    np.savez(
        npz_path,
        mulan_emb=rng.standard_normal((n_tracks, n_chunks, 32)).astype(np.float32),
        clap2_emb=rng.standard_normal((n_tracks, n_chunks, 32)).astype(np.float32),
        mert_emb=rng.standard_normal((n_tracks, n_chunks, 32)).astype(np.float32),
        stream_mix=rng.standard_normal((n_tracks, n_chunks, 24)).astype(np.float32),
        stream_stems=rng.standard_normal((n_tracks, n_chunks, 4, 16)).astype(np.float32),
        stream_mix_k=rng.standard_normal((n_tracks, n_chunks, k_sub, 24)).astype(np.float32),
        stream_stems_k_std=np.abs(rng.standard_normal((n_tracks, n_chunks, 16))).astype(np.float32),
        stem_active_k=rng.uniform(0.0, 1.0, size=(n_tracks, n_chunks, k_sub, 4)).astype(np.float32),
        dynamics=rng.standard_normal((n_tracks, n_chunks, 9)).astype(np.float32),
        stem_active=rng.uniform(0.0, 1.0, size=(n_tracks, n_chunks, 4)).astype(np.float32),
        trajectory=rng.standard_normal((n_tracks, n_chunks, 6)).astype(np.float32),
    )
    raw_loud = rng.standard_normal(n_tracks).astype(np.float32)

    views_trj, health_trj, _ = build_rich_encoder_views(npz_path, raw_loudness=raw_loud, use_trajectory=True, seed=7)
    views_no, _, _ = build_rich_encoder_views(npz_path, raw_loudness=raw_loud, use_trajectory=False, seed=7)

    assert health_trj["has_k_subtokens"] is True
    for key in ("mu_s", "mu_m", "clap2_s", "mert_s", "omar_w", "stems_w", "dyn_stem_traj_w"):
        assert key in views_trj
        assert np.isfinite(views_trj[key]).all()
        assert np.allclose(np.linalg.norm(views_trj[key], axis=1), 1.0, atol=1e-4)

    # Trajectory toggle adds trajectory dims to dyn_stem_traj_w without affecting pure acoustic views
    assert views_trj["dyn_stem_traj_w"].shape[1] > views_no["dyn_stem_traj_w"].shape[1]
    assert np.allclose(views_trj["mu_s"], views_no["mu_s"])

    cf_inputs, cf_names, anchor_idx = get_cf_projector_audio_inputs(views_trj)
    assert len(cf_inputs) == len(cf_names) >= 10
    assert len(anchor_idx) >= 3
    for arr in cf_inputs:
        assert arr.shape[0] == n_tracks
        assert np.isfinite(arr).all()


def test_strip_depth_correlated_cols_zeros_only_depth_leaking_features() -> None:
    """_strip_depth_correlated_cols zeroes features correlated with artist catalog depth."""
    rng = np.random.default_rng(13)
    # Artists 0..4 have depths 1, 2, 4, 8, 16 (total 31 tracks)
    arts = np.concatenate([np.full(d, a, dtype=np.int64) for a, d in enumerate((1, 2, 4, 8, 16))])
    depth = np.bincount(arts)[arts].astype(np.float32)

    u_cnt, k_cand, f_dim = 6, 12, 4
    cands = rng.integers(0, len(arts), size=(u_cnt, k_cand), dtype=np.int64)
    X_tr = rng.standard_normal((u_cnt, k_cand, f_dim)).astype(np.float32)
    X_ev = rng.standard_normal((u_cnt, k_cand, f_dim)).astype(np.float32)
    # Column 1 leaks artist depth strongly; columns 0, 2, 3 are clean noise
    X_tr[:, :, 1] = depth[cands] + 0.05 * rng.standard_normal((u_cnt, k_cand)).astype(np.float32)
    X_ev[:, :, 1] = depth[cands]
    X_tr_col0_orig = X_tr[:, :, 0].copy()

    dropped = _strip_depth_correlated_cols(X_tr, cands, arts, (X_ev,), max_abs_corr=0.25)
    assert 1 in dropped
    assert np.all(X_tr[:, :, 1] == 0.0)
    assert np.all(X_ev[:, :, 1] == 0.0)
    assert np.allclose(X_tr[:, :, 0], X_tr_col0_orig)


def test_train_inductive_cf_bundle_cache_reuse_no_training(tmp_path: Path) -> None:
    """When cache_path exists and need_main_model=False, train_inductive_cf_bundle reuses cached arrays."""
    rng = np.random.default_rng(17)
    n_tracks, proj_dim = 40, 16
    arts = np.repeat(np.arange(10, dtype=np.int64), 4)
    cache_p = tmp_path / "cf_cache.npz"

    def _u(shape: tuple[int, ...]) -> np.ndarray:
        a = rng.standard_normal(shape).astype(np.float32)
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        return a

    np.savez(
        cache_p,
        cf_main_s=_u((n_tracks, proj_dim)).astype(np.float16),
        cf_main_m=_u((n_tracks, proj_dim)).astype(np.float16),
        r_cf_main_s=np.full(n_tracks, 0.3, dtype=np.float32),
        r_cf_main_m=np.full(n_tracks, 0.4, dtype=np.float32),
        cf_r6_s=_u((n_tracks, proj_dim)).astype(np.float16),
        cf_r6_m=_u((n_tracks, proj_dim)).astype(np.float16),
        r_cf_r6_s=np.full(n_tracks, 0.3, dtype=np.float32),
        r_cf_r6_m=np.full(n_tracks, 0.4, dtype=np.float32),
        cf_oof_s=_u((n_tracks, proj_dim)).astype(np.float16),
        cf_oof_m=_u((n_tracks, proj_dim)).astype(np.float16),
        r_cf_oof_s=np.full(n_tracks, 0.25, dtype=np.float32),
        r_cf_oof_m=np.full(n_tracks, 0.35, dtype=np.float32),
        n_pairs_main=np.int64(1234),
        n_svd_main=np.int64(38),
        n_pairs_r6=np.int64(987),
        n_svd_r6=np.int64(30),
    )

    bundle = train_inductive_cf_bundle(
        cf_inputs=[_u((n_tracks, 16))],
        anchor_indices=(0,),
        arts=arts,
        ext_npz=tmp_path / "nonexistent_not_read.npz",
        held_r6_set={0, 1, 2, 3},
        proj_dim=proj_dim,
        train_oof=True,
        device="cpu",
        seed=7,
        cache_path=cache_p,
        reuse_cache=True,
        need_main_model=False,
        need_fold_embs=False,
    )
    assert bundle["model_main"] is None
    assert bundle["cf_main_s"].shape == (n_tracks, proj_dim)
    assert bundle["cf_oof_s"].shape == (n_tracks, proj_dim)
    assert bundle["n_pairs_main"] == 1234
    assert np.allclose(np.linalg.norm(bundle["cf_r6_s"], axis=1), 1.0, atol=1e-4)


def test_run_random_noise_inductive_mutant_ug1k_contract() -> None:
    """run_random_noise_inductive_mutant_ug1k executes end-to-end on synthetic ug1k corpus and returns required keys."""
    rng = np.random.default_rng(23)
    n_arts, n_per_art = 60, 4
    n_tracks = n_arts * n_per_art
    d = 16
    arts = np.repeat(np.arange(n_arts, dtype=np.int64), n_per_art)

    def _u(shape: tuple[int, ...]) -> np.ndarray:
        a = rng.standard_normal(shape).astype(np.float32)
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        return a

    v0, v1 = _u((n_tracks, d)), _u((n_tracks, d))
    pairs = np.array([[i, (i + 7) % n_tracks] for i in range(n_tracks) if arts[i] != arts[(i + 7) % n_tracks]], dtype=np.int64)
    weights = np.ones(len(pairs), dtype=np.float32)
    model_main, cf_raw = train_attentive_stats_cf_projector(
        [v0, v1], pairs, weights, arts, anchor_indices=(0, 1), proj_dim=16, steps=20, batch_size=64, device="cpu", seed=7
    )
    _, w_s = fit_whiten_allow_only(cf_raw, k=16, eps_ratio=0.02, seed=7)
    _, w_m = fit_whiten_allow_only(cf_raw, k=16, eps_ratio=0.05, seed=8)

    views_clean = {
        "mu_s": v0, "mu_m": v1, "mert_s": _u((n_tracks, d)), "clap2_s": _u((n_tracks, d)),
        "omar_w": _u((n_tracks, d)), "stems_w": _u((n_tracks, d)),
        "mu3_w": _u((n_tracks, 3, d)), "c23_w": _u((n_tracks, 3, d)), "me3_w": _u((n_tracks, 3, d)),
    }

    held_r6_arr = np.arange(0, 40, dtype=np.int64)
    held_r6_set = set(held_r6_arr.tolist())
    n_genres = len(MACRO_GENRES)
    track_genre_id = np.arange(n_tracks, dtype=np.int64) % n_genres
    is_ultra_ug = (np.arange(n_tracks) % 2) == 0

    users, t_splits, c_splits = [], [], []
    t_items, c_items, r_items = [], [], []
    c_sticky_test, r6_test, r6_seen = [], [], []
    user_genre_dists = []
    for u_i in range(25):
        u_arts = [(u_i * 2 + k) % 45 + 10 for k in range(5)]
        evs = []
        ts = 1000
        for a in u_arts:
            for tid in np.where(arts == a)[0][:3]:
                evs.append((ts, int(tid)))
                ts += 10
        r6_tid = int(held_r6_arr[(u_i * 2) % len(held_r6_arr)])
        evs.append((ts, r6_tid))
        users.append(UserData(user_name=f"u{u_i}", genre_bucket=MACRO_GENRES[u_i % n_genres], listens=evs))
        ts_sp = make_temporal_split(evs, train_frac=0.80)
        cs_sp = make_cold_artist_split(evs, arts, holdout_frac=0.20, seed=42 + u_i)
        t_splits.append(ts_sp)
        c_splits.append(cs_sp)

        t_tr = np.array(sorted(ts_sp.train_tracks), dtype=np.int64)
        c_tr = np.array(sorted({idx for _, idx in cs_sp.train_events}), dtype=np.int64)
        r_tr = np.array([idx for _, idx in evs if idx not in held_r6_set], dtype=np.int64)
        t_items.append((t_tr, np.ones(len(t_tr), dtype=np.float32)))
        c_items.append((c_tr, np.ones(len(c_tr), dtype=np.float32)))
        r_items.append((r_tr, np.ones(len(r_tr), dtype=np.float32)))
        c_sticky_test.append(set(cs_sp.test_tracks))
        r6_test.append({r6_tid})
        r6_seen.append({int(arts[idx]) for idx in r_tr})
        gd = np.full(n_genres, 1.0 / n_genres, dtype=np.float64)
        user_genre_dists.append(gd)

    corpus = {
        "N": n_tracks,
        "A": n_arts,
        "U": len(users),
        "track_artist_id": arts,
        "track_genre_id": track_genre_id,
        "is_ultra_ug": is_ultra_ug,
        "users": users,
        "t_splits": t_splits,
        "c_splits": c_splits,
        "held_r6_arr": held_r6_arr,
        "held_r6_set": held_r6_set,
        "t_train_items": t_items,
        "c_train_items": c_items,
        "r6_train_items": r_items,
        "c_sticky_test_tracks": c_sticky_test,
        "r6_test_tracks": r6_test,
        "r6_seen_artists": r6_seen,
        "train_user_pop": np.ones(n_tracks, dtype=np.int64),
        "global_train_plays": np.ones(n_tracks, dtype=np.float64),
        "ext_track_plays": np.ones(n_tracks, dtype=np.float64),
        "long_tail_mask": (np.arange(n_tracks) % 2) == 0,
        "user_genre_dists": user_genre_dists,
    }
    neutral = _u((n_tracks, d))
    res = run_random_noise_inductive_mutant_ug1k(
        model_main,
        w_s,
        w_m,
        [v0, v1],
        views_clean,
        {},
        {},
        make_p6g_v3_config(artist_coherence_beta=0.35, artist_coherence_tau=2.0),
        arts,
        corpus,
        neutral,
        device="cpu",
        seed=1337,
    )
    for k in ("passed", "cold_ndcg20", "ultra_underground_ndcg20", "indie_underground_ndcg20", "r6_ndcg20", "roc_auc", "threshold_max_ndcg20"):
        assert k in res
    assert res["threshold_max_ndcg20"] == pytest.approx(0.015)
    assert 0.0 <= res["roc_auc"] <= 1.0


def test_eval_v2_inductive_cli_defaults() -> None:
    """scripts/eval_v2_inductive.py defaults match the audited zero-retraining inductive protocol."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_v2_inductive.py"
    spec = importlib.util.spec_from_file_location("eval_v2_inductive_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args(["--out-dir", "/tmp/out_test"])
    assert args.use_ema is True
    assert args.strip_untrained_trajectory_delta is True
    assert args.short_pad_mode == "tile"
    assert args.lb_regimes == "wave2,wave3"
    assert args.suites == "bench_p6,ug1k"
    assert args.no_noise_mutant is False
    assert args.no_stage2 is False


def test_fit_fold_inductive_precisions_and_bg_excludes_held_artists_and_matches_basis(tmp_path: Path) -> None:
    """Blocker 3: per-fold precision & bg Gram exclude held artists and match the fold's CF basis."""
    rng = np.random.default_rng(31)
    n_arts, n_per_art, d = 15, 4, 12
    n_tracks = n_arts * n_per_art
    arts = np.repeat(np.arange(n_arts, dtype=np.int64), n_per_art)
    held_a = {0, 1, 2}
    held_mask = np.isin(arts, list(held_a))

    # Build synthetic external user-item CSR npz with 80 users
    ptr = [0]
    idxs, cnts = [], []
    for _ in range(80):
        k = int(rng.integers(6, 12))
        chosen = rng.choice(n_tracks, size=k, replace=False)
        idxs.extend(chosen.tolist())
        cnts.extend(rng.integers(1, 6, size=k).tolist())
        ptr.append(len(idxs))
    ext_npz = tmp_path / "ext_fold_test.npz"
    np.savez(
        ext_npz,
        t_ptr=np.array(ptr, dtype=np.int64),
        t_idx=np.array(idxs, dtype=np.int32),
        t_cnt=np.array(cnts, dtype=np.int32),
        track_artist_id=arts,
    )

    def _u() -> np.ndarray:
        a = rng.standard_normal((n_tracks, d)).astype(np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        return a

    views_clean = {k: _u() for k in ("mu_s", "mu_m", "mert_s", "clap2_s")}
    fe_clean = {"cf_s": _u(), "cf_m": _u()}
    pop = np.bincount(np.array(idxs, dtype=np.int64), minlength=n_tracks).astype(np.float64) + 1e-6

    prec_a, bg_a = _fit_fold_inductive_precisions_and_bg(
        views_clean, fe_clean, arts, ext_npz, pop, held_a=held_a, held_r6_set=set(), seed=7
    )

    # 1. Corrupt all held-artist embeddings -> prec_f & bg_f must be bit-identical (zero leakage!)
    views_mut = {k: v.copy() for k, v in views_clean.items()}
    fe_mut = {k: v.copy() for k, v in fe_clean.items()}
    for k in views_mut:
        views_mut[k][held_mask] = 999.0 * rng.standard_normal((int(held_mask.sum()), d)).astype(np.float32)
    for k in fe_mut:
        fe_mut[k][held_mask] = 999.0 * rng.standard_normal((int(held_mask.sum()), d)).astype(np.float32)
    prec_b, bg_b = _fit_fold_inductive_precisions_and_bg(
        views_mut, fe_mut, arts, ext_npz, pop, held_a=held_a, held_r6_set=set(), seed=7
    )
    for k in ("mu_s", "mu_m", "mert_s", "clap2_s", "cf_s", "cf_m"):
        assert np.allclose(prec_a[k], prec_b[k], atol=1e-6), f"Held artist leaked into prec_f[{k}]"
        assert np.allclose(bg_a[k], bg_b[k], atol=1e-6), f"Held artist leaked into bg_f[{k}]"

    # 2. Rotate fe['cf_s'] by an orthogonal matrix Q -> prec_f['cf_s'] must rotate covariantly (Q^T P Q)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Q = Q.astype(np.float32)
    fe_rot = {"cf_s": (fe_clean["cf_s"] @ Q).astype(np.float32), "cf_m": fe_clean["cf_m"]}
    prec_rot, _ = _fit_fold_inductive_precisions_and_bg(
        views_clean, fe_rot, arts, ext_npz, pop, held_a=held_a, held_r6_set=set(), seed=7
    )
    # Check covariance-basis match on a fresh held-artist query dot product: (x Q)^T P_rot (y Q) == x^T P y
    expected_prec_rot = Q.T @ prec_a["cf_s"] @ Q
    assert np.allclose(prec_rot["cf_s"], expected_prec_rot, atol=1e-3)


def test_wave3_rdlae_formula_and_r6_artist_graph_guard(tmp_path: Path) -> None:
    """Blocker 4: Wave-3 RDLAE uses dual-feasible max(lam, (1-xi)/P_jj) and excludes all excl_t artist owners."""
    rng = np.random.default_rng(41)
    n_arts, n_per_art = 10, 2
    n_tracks = n_arts * n_per_art  # Artist 0 owns tracks 0 and 1
    arts = np.repeat(np.arange(n_arts, dtype=np.int64), n_per_art)

    # Synthetic Wave-3 multi-source track interactions (2 clusters: artists 0..4 and 5..9)
    t_ptr = [0]
    t_idx, t_cnt, t_src = [], [], []
    for u_i in range(60):
        c = 0 if u_i < 30 else 1
        pool = np.arange(c * 10, (c + 1) * 10)
        k = int(rng.integers(4, 7))
        chosen = rng.choice(pool, size=k, replace=False)
        t_idx.extend(chosen.tolist())
        t_cnt.extend(rng.integers(1, 5, size=k).tolist())
        t_ptr.append(len(t_idx))
        t_src.append(0)

    def _write_w3_npz(path: Path, a_rows: list[list[tuple[int, int]]]) -> None:
        a_ptr = [0]
        a_idx, a_cnt, a_src = [], [], []
        for row in a_rows:
            for aid, cnt in row:
                a_idx.append(aid)
                a_cnt.append(cnt)
            a_ptr.append(len(a_idx))
            a_src.append(0)
        np.savez(
            path,
            t_ptr=np.array(t_ptr, dtype=np.int64),
            t_idx=np.array(t_idx, dtype=np.int32),
            t_cnt=np.array(t_cnt, dtype=np.int32),
            t_source_id=np.array(t_src, dtype=np.int16),
            track_artist_id=arts,
            a_ptr=np.array(a_ptr, dtype=np.int64),
            a_idx=np.array(a_idx, dtype=np.int32),
            a_cnt=np.array(a_cnt, dtype=np.int32),
            a_source_id=np.array(a_src, dtype=np.int16),
            meta_json=np.frombuffer(json.dumps({"format": "wave3_test"}).encode("utf-8"), dtype=np.uint8),
        )

    # 1. Verify exact dual-feasible RDLAE formula against analytical torch reference (use_artist_graph=False)
    base_a_rows = [[(a, 2) for a in (0, 1, 2, 3)] for _ in range(25)] + [[(a, 2) for a in (5, 6, 7, 8)] for _ in range(25)]
    p_a = tmp_path / "w3_a.npz"
    _write_w3_npz(p_a, base_a_rows)

    lam, xi = 5.0, 0.45
    res_rdlae = build_lb_rdlae_pairs_and_svd(
        p_a, ease_l2=lam, prop_alpha=0.0, rdlae_xi=xi, top_k_per_track=15, svd_dim=8, use_artist_graph=False, seed=7
    )
    res_ease = build_lb_rdlae_pairs_and_svd(
        p_a, ease_l2=lam, prop_alpha=0.0, rdlae_xi=0.0, top_k_per_track=15, svd_dim=8, use_artist_graph=False, seed=7
    )
    # Build exact reference Gram from the same CSR
    from scipy import sparse

    u_tot = len(t_ptr) - 1
    row = np.repeat(np.arange(u_tot, dtype=np.int32), np.diff(t_ptr))
    X = sparse.csr_matrix((np.log1p(np.array(t_cnt, dtype=np.float32)), (row, np.array(t_idx, dtype=np.int32))), shape=(u_tot, n_tracks))
    X_n = sparse.diags(1.0 / np.sqrt(np.maximum(np.diff(X.indptr), 1).astype(np.float32))) @ X
    G = (X_n.T @ X_n).toarray().astype(np.float32)
    P = torch.cholesky_inverse(torch.linalg.cholesky(torch.from_numpy(G) + lam * torch.eye(n_tracks)))
    p_diag = P.diagonal().clamp(min=1e-6)
    s_diag = torch.clamp((1.0 - xi) / p_diag, min=lam)
    B_ref = (-P * s_diag.unsqueeze(0)).numpy().astype(np.float32)
    np.fill_diagonal(B_ref, 0.0)
    B_sym_ref = np.maximum(0.5 * (B_ref + B_ref.T), 0.0)
    B_sym_ref[arts[:, None] == arts[None, :]] = 0.0

    # Every returned pair weight must match exact dual-feasible B_sym_ref (and differ from naive (1-xi)*B_ease)
    w_rdlae = {(int(a), int(b)): float(w) for (a, b), w in zip(res_rdlae["pairs"], res_rdlae["weights"])}
    w_ease = {(int(a), int(b)): float(w) for (a, b), w in zip(res_ease["pairs"], res_ease["weights"])}
    assert len(w_rdlae) > 0
    for (i, j), w in w_rdlae.items():
        assert abs(w - float(B_sym_ref[i, j])) < 1e-4, f"Mismatch on ({i},{j}): got {w}, ref {B_sym_ref[i, j]}"
    # On sparse tracks where (1-xi)/P_jj < lam, s_diag clamps at lam, so ratio != (1-xi)
    ratios = [w_rdlae[k] / w_ease[k] for k in w_rdlae if k in w_ease and w_ease[k] > 1e-4]
    assert max(abs(r - (1.0 - xi)) for r in ratios) > 0.05, "RDLAE did not apply dual-feasible lam clamp!"

    # 2. Artist-graph R6 guard: excluding track 0 (artist 0) MUST exclude artist 0 from a_allow even though sibling track 1 is allowed!
    p_g1 = tmp_path / "w3_g1.npz"
    p_g3 = tmp_path / "w3_g3.npz"
    rows_g1 = [[(0, 5), (1, 2), (2, 2)] for _ in range(20)] + [[(5, 2), (6, 2), (7, 2)] for _ in range(20)]
    rows_g3 = [[(0, 50000), (1, 2), (2, 2)] for _ in range(20)] + [[(5, 2), (6, 2), (7, 2)] for _ in range(20)]
    _write_w3_npz(p_g1, rows_g1)
    _write_w3_npz(p_g3, rows_g3)

    out_g1 = build_lb_rdlae_pairs_and_svd(
        p_g1, exclude_track_ids={0}, ease_l2=lam, prop_alpha=0.0, rdlae_xi=xi, top_k_per_track=15, svd_dim=8, use_artist_graph=True, artist_graph_weight=0.5, seed=7
    )
    out_g3 = build_lb_rdlae_pairs_and_svd(
        p_g3, exclude_track_ids={0}, ease_l2=lam, prop_alpha=0.0, rdlae_xi=xi, top_k_per_track=15, svd_dim=8, use_artist_graph=True, artist_graph_weight=0.5, seed=7
    )
    assert np.array_equal(out_g1["pairs"], out_g3["pairs"])
    assert np.allclose(out_g1["weights"], out_g3["weights"], atol=1e-6)


def test_clap2_l_and_cf_enc_view_wiring_and_backward_compat_fallback(tmp_path: Path) -> None:
    """clap2_l_emb & native cf_emb wire cleanly into Stage-1/CF inputs, Pure-Audio never leaks CF, legacy .npz falls back."""
    from eigenrhythm.bench.phase6g import make_p6g_stage1_specs
    from eigenrhythm.bench.v2_inductive_eval import _make_pure_audio_rich_specs

    rng = np.random.default_rng(77)
    n_tracks, n_chunks = 64, 3
    base_data = {
        "mulan_emb": rng.standard_normal((n_tracks, n_chunks, 24)).astype(np.float32),
        "clap2_emb": rng.standard_normal((n_tracks, n_chunks, 24)).astype(np.float32),
        "mert_emb": rng.standard_normal((n_tracks, n_chunks, 24)).astype(np.float32),
        "stream_mix": rng.standard_normal((n_tracks, n_chunks, 16)).astype(np.float32),
        "stream_stems": rng.standard_normal((n_tracks, n_chunks, 4, 16)).astype(np.float32),
        "dynamics": rng.standard_normal((n_tracks, n_chunks, 9)).astype(np.float32),
        "stem_active": rng.uniform(0.0, 1.0, size=(n_tracks, n_chunks, 4)).astype(np.float32),
    }
    npz_full = tmp_path / "full.npz"
    npz_legacy = tmp_path / "legacy.npz"
    np.savez(
        npz_full,
        **base_data,
        clap2_l_emb=rng.standard_normal((n_tracks, n_chunks, 32)).astype(np.float32),
        cf_emb=rng.standard_normal((n_tracks, n_chunks, 24)).astype(np.float32),
    )
    np.savez(npz_legacy, **base_data)
    loud = rng.standard_normal(n_tracks).astype(np.float32)

    views_f, _, w_f = build_rich_encoder_views(npz_full, raw_loudness=loud, include_cf_enc=True, seed=7)
    for k in ("clap2_l_s", "r_clap2_l_s", "clap2_l3_w", "cf_enc_s", "r_cf_enc_s"):
        assert k in views_f
        assert np.isfinite(views_f[k]).all()
    assert "cf_enc_s" in w_f and "clap2_l_s" in w_f
    assert np.allclose(np.linalg.norm(views_f["clap2_l_s"], axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(views_f["cf_enc_s"], axis=1), 1.0, atol=1e-4)

    # CF projector input gating & anchor index preservation
    _, names_def, anc_def = get_cf_projector_audio_inputs(views_f)
    _, names_both, anc_both = get_cf_projector_audio_inputs(views_f, include_clap2_l=True, include_cf_enc=True)
    assert "clap2_l_s" not in names_def and "cf_enc_s" not in names_def
    assert names_both[-2:] == ["clap2_l_s", "cf_enc_s"]
    assert anc_def == anc_both == (0, 1, 3, 6)

    # Stage-1 specs weight normalization & validation
    def _u(d: int) -> np.ndarray:
        a = rng.standard_normal((n_tracks, d)).astype(np.float32)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    cf_s, cf_m = _u(16), _u(16)
    r_cf = np.zeros(n_tracks, dtype=np.float32)
    base_specs = make_p6g_stage1_specs(cf_s, r_cf, cf_m, r_cf, views_f, {})
    opt_off = make_stage1_specs_with_optional_heads(cf_s, r_cf, cf_m, r_cf, views_f, {}, clap2_l_weight=0.0, cf_enc_weight=0.0)
    assert [s.name for s in opt_off] == [s.name for s in base_specs]
    assert np.allclose([s.w_ridge for s in opt_off], [s.w_ridge for s in base_specs])

    opt_on = make_stage1_specs_with_optional_heads(cf_s, r_cf, cf_m, r_cf, views_f, {}, clap2_l_weight=0.10, cf_enc_weight=0.12)
    assert [s.name for s in opt_on][-2:] == ["clap2_l_s", "cf_enc_s"]
    assert abs(sum(s.w_ridge for s in opt_on) - 0.88) < 1e-6
    assert abs(sum(s.w_csls for s in opt_on) - 0.12) < 1e-6
    with pytest.raises(ValueError):
        make_stage1_specs_with_optional_heads(cf_s, r_cf, cf_m, r_cf, views_f, {}, clap2_l_weight=0.60, cf_enc_weight=0.50)

    # Pure-Audio gets clap2_l_s when enabled, NEVER cf_enc_s
    pa_specs = _make_pure_audio_rich_specs(views_f, clap2_l_weight=0.12)
    pa_names = [s.name for s in pa_specs]
    assert "clap2_l_s" in pa_names
    assert "cf_enc_s" not in pa_names
    assert abs(sum(s.w_ridge for s in pa_specs) - 0.88) < 1e-6
    assert abs(sum(s.w_csls for s in pa_specs) - 0.12) < 1e-6

    # 3-chunk MaxSim with clap2_l3_w returns finite scores
    arts = np.repeat(np.arange(16, dtype=np.int64), 4)
    u_items = [(np.arange(4, dtype=np.int64), np.ones(4, dtype=np.float32))]
    ms_c2l = score_3chunk_maxsim_stage1(views_f, u_items, arts, include_clap2_l=True)
    assert ms_c2l.shape == (1, n_tracks) and np.isfinite(ms_c2l).all()

    # Legacy .npz backward-compat fallback
    views_l, _, _ = build_rich_encoder_views(npz_legacy, raw_loudness=loud, include_cf_enc=True, seed=7)
    assert "clap2_l_s" not in views_l and "cf_enc_s" not in views_l
    _, names_l, _ = get_cf_projector_audio_inputs(views_l, include_clap2_l=True, include_cf_enc=True)
    assert "clap2_l_s" not in names_l and "cf_enc_s" not in names_l
    opt_l = make_stage1_specs_with_optional_heads(cf_s, r_cf, cf_m, r_cf, views_l, {}, clap2_l_weight=0.10, cf_enc_weight=0.12)
    assert [s.name for s in opt_l] == [s.name for s in base_specs]


def test_ug1k_ext_users_alignment_matches_eval_tastexfmr_and_real_ro() -> None:
    """sample_ug1k_ext_users matches eval_tastexfmr_vs_4t.py val sampling bit-for-bit (and passes real-data RO smoke)."""
    rng = np.random.default_rng(19)
    n_tracks = 120
    n_users = 80
    arts = np.repeat(np.arange(30, dtype=np.int64), 4)
    ptr = [0]
    idxs, cnts = [], []
    for _ in range(n_users):
        k = int(rng.integers(18, 32))
        chosen = rng.choice(n_tracks, size=k, replace=False)
        idxs.append(chosen)
        cnts.append(rng.integers(1, 10, size=k).astype(np.float32))
        ptr.append(ptr[-1] + k)
    t_ptr = np.asarray(ptr, dtype=np.int64)
    t_idx = np.concatenate(idxs).astype(np.int64)
    t_cnt = np.concatenate(cnts).astype(np.float32)

    tr_u, val_u = sample_ug1k_ext_users(t_ptr, t_idx, t_cnt, arts, max_users=50, sample_seed=707)
    assert len(tr_u) > 0 and len(val_u) > 0

    # Independent legacy eval_tastexfmr_vs_4t.py loop
    rng_v = np.random.default_rng(707)
    cand_u = [
        ui for ui in range(len(t_ptr) - 1)
        if 15 <= (int(t_ptr[ui + 1]) - int(t_ptr[ui])) <= 1200
        and len(set(int(arts[i]) for i in t_idx[int(t_ptr[ui]) : int(t_ptr[ui + 1])])) >= 8
    ]
    rng_v.shuffle(cand_u)
    cand_u = cand_u[:50]
    val_ids = cand_u[int(0.82 * len(cand_u)) :]
    assert [u["user_idx"] for u in val_u] == val_ids
    for idx_i, ui in enumerate(val_ids):
        s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
        items = t_idx[s:e]
        u_arts = np.unique(arts[items])
        rng_u = np.random.default_rng(42 + idx_i)
        n_hold = min(max(2, round(0.20 * len(u_arts))), len(u_arts) - 3)
        held_a = set(int(a) for a in rng_u.choice(u_arts, size=n_hold, replace=False).tolist())
        exp_te = items[[int(arts[it]) in held_a for it in items]].tolist()
        assert val_u[idx_i]["test_tracks_list"] == exp_te

    # Read-only real-data smoke check when local ug1k cache is present
    ug_npz = Path("data/bench_underground_1k/external_lb_underground.npz")
    ug_sqlite = Path("data/bench_underground_1k/corpus.sqlite")
    if ug_npz.is_file() and ug_sqlite.is_file():
        from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus

        corpus = load_ug1k_corpus(Path("data/bench_underground_1k"), r6_seed=7)
        real_arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
        with np.load(ug_npz, allow_pickle=False) as z:
            r_tr, r_val = sample_ug1k_ext_users(
                z["t_ptr"], z["t_idx"], z["t_cnt"], real_arts, max_users=3400, sample_seed=707
            )
        assert len(r_val) == 612
        assert len({u["user_idx"] for u in r_tr}.intersection({u["user_idx"] for u in r_val})) == 0


def test_eval_v2_inductive_optional_head_flags() -> None:
    """scripts/eval_v2_inductive.py defaults optional heads off and parses explicit ablation flags."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_v2_inductive.py"
    spec = importlib.util.spec_from_file_location("eval_v2_inductive", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args_def = mod.parse_args(["--out-dir", "/tmp/x"])
    assert args_def.include_clap2_l is False
    assert args_def.include_cf_enc is False

    args_on = mod.parse_args([
        "--out-dir", "/tmp/x",
        "--include-clap2-l",
        "--include-cf-enc",
        "--clap2-l-weight", "0.08",
        "--cf-enc-weight", "0.14",
    ])
    assert args_on.include_clap2_l is True
    assert args_on.include_cf_enc is True
    assert abs(args_on.clap2_l_weight - 0.08) < 1e-9
    assert abs(args_on.cf_enc_weight - 0.14) < 1e-9


def test_gpu_cpu_parity_and_multichunk_batching_invariants() -> None:
    """Accelerated kernels match CPU reference strictly (scores <= 1e-4, metrics <= 1e-5) and stay finite."""
    from eigenrhythm.bench.external_lb_cf import _extract_symmetric_topk_pairs
    from eigenrhythm.bench.v2_inductive_eval import (
        _compute_stage2_catalog_aux,
        compute_stage2_multichunk_extra_features,
        score_3chunk_maxsim_stage1,
    )
    from eigenrhythm.model.heads_v2 import compute_csls_hubness
    from eigenrhythm.model.phase8_wave2 import MiniTastePFNRanker
    from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedViewSpec, solve_eb_ridge_weights_fast

    rng = np.random.default_rng(101)
    n_tracks, d = 1280, 64
    arts = np.repeat(np.arange(160, dtype=np.int64), 8)

    def _u(shape: tuple[int, ...]) -> np.ndarray:
        a = rng.standard_normal(shape).astype(np.float32)
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        return a

    # 1. Vectorized _extract_symmetric_topk_pairs matches exact per-row dict reference
    M = rng.standard_normal((120, 120)).astype(np.float32)
    B_sym = np.maximum(0.5 * (M + M.T), 0.0)
    np.fill_diagonal(B_sym, 0.0)
    allow = np.ones(120, dtype=bool)
    allow[100:] = False
    B_sym[~allow, :] = 0.0
    B_sym[:, ~allow] = 0.0
    pairs_vec, w_vec = _extract_symmetric_topk_pairs(B_sym, allow, top_k_per_track=12, threshold=1e-4)
    edge_ref: dict[tuple[int, int], float] = {}
    for i in range(120):
        if not allow[i]:
            continue
        row = B_sym[i]
        nz = np.where(row > 1e-4)[0]
        if len(nz) == 0:
            continue
        k = min(12, len(nz))
        tk = nz[np.argpartition(-row[nz], k - 1)[:k]] if len(nz) > k else nz
        for j in tk:
            jj = int(j)
            if i == jj:
                continue
            a, b = (i, jj) if i < jj else (jj, i)
            edge_ref[(a, b)] = max(edge_ref.get((a, b), 0.0), float(row[jj]))
    se = sorted(edge_ref.items())
    p_ref = np.array([e[0] for e in se], dtype=np.int64)
    w_ref = np.array([e[1] for e in se], dtype=np.float32)
    assert np.array_equal(pairs_vec, p_ref)
    assert np.allclose(w_vec, w_ref, atol=1e-6)
    # Zero leakage: disallowed tracks never appear
    assert np.all(allow[pairs_vec.ravel()])

    # 2. Batched compute_stage2_multichunk_extra_features matches naive per-user einsum reference (CPU & GPU if present)
    n_s, n_u, k_cand = 200, 12, 30
    views_mc = {
        "mu3_w": _u((n_s, 3, 24)),
        "c23_w": _u((n_s, 3, 24)),
        "me3_w": _u((n_s, 3, 24)),
        "omar_k_tokens": _u((n_s, 6, 16)),
        "dyn_stem_traj_w": _u((n_s, 20)),
    }
    h_lens = [0, 1, 3, 5, 6, 10, 12, 24, 30, 2, 7, 15]
    u_items_mc = [
        (rng.choice(n_s, size=L, replace=False), rng.uniform(0.5, 4.0, size=L).astype(np.float32))
        for L in h_lens
    ]
    cands_mc = np.array([rng.choice(n_s, size=k_cand, replace=False) for _ in range(n_u)], dtype=np.int64)
    ref_mc = np.zeros((n_u, k_cand, 5), dtype=np.float32)
    for ui, (tr_i, tr_w) in enumerate(u_items_mc):
        if len(tr_i) == 0:
            continue
        if len(tr_i) > 24:
            ord_h = np.argsort(-tr_w)[:24]
            tr_i, tr_w = tr_i[ord_h], tr_w[ord_h]
        ht = torch.from_numpy(tr_i.astype(np.int64))
        hw = torch.from_numpy(tr_w.astype(np.float32))
        hw = hw / hw.sum().clamp(min=1e-6)
        ct = torch.from_numpy(cands_mc[ui])
        cols = []
        for k_v in ("mu3_w", "c23_w", "me3_w", "omar_k_tokens"):
            E_t = torch.from_numpy(views_mc[k_v])
            sim = torch.einsum("kcd,lhd->kclh", E_t[ct], E_t[ht]).amax(dim=(1, 3))
            if sim.shape[1] > 5:
                tv, ti = torch.topk(sim, k=5, dim=1)
                tw = hw[ti]
                cols.append((tv * tw).sum(dim=1) / tw.sum(dim=1).clamp(min=1e-6))
            else:
                cols.append((sim * hw.unsqueeze(0)).sum(dim=1) / hw.sum().clamp(min=1e-6))
        dt = torch.from_numpy(views_mc["dyn_stem_traj_w"])
        ud = torch.nn.functional.normalize((dt[ht] * hw.unsqueeze(1)).sum(dim=0, keepdim=True), dim=-1)
        cols.append((dt[ct] * ud).sum(dim=-1))
        row = torch.stack(cols, dim=-1)
        row = (row - row.mean(dim=0, keepdim=True)) / (row.std(dim=0, keepdim=True) + 1e-6)
        ref_mc[ui] = row.numpy()

    got_cpu = compute_stage2_multichunk_extra_features(u_items_mc, cands_mc, views_mc, device="cpu")
    assert np.isfinite(got_cpu).all()
    assert float(np.max(np.abs(got_cpu - ref_mc))) <= 1e-5

    # 3. _TallSkinnyLinearFn / MiniTastePFNRanker GPU parity + finite gradients (when CUDA/ROCm available)
    if torch.cuda.is_available():
        E = _u((n_tracks, d))
        E3 = _u((n_tracks, 3, d))
        P = np.eye(d, dtype=np.float32) + 0.02 * rng.standard_normal((d, d)).astype(np.float32)
        P = 0.5 * (P + P.T)
        G = 0.5 * ((E.T @ E) / n_tracks + ((E.T @ E) / n_tracks).T)
        u_items = [
            (rng.choice(n_tracks, size=int(rng.integers(12, 48)), replace=False), rng.uniform(0.5, 4.0, size=48).astype(np.float32))
            for _ in range(48)
        ]
        u_items = [(idx, w[: len(idx)]) for idx, w in u_items]
        cfg = make_p6g_v3_config(artist_coherence_beta=0.35, artist_coherence_tau=2.0)

        r_cpu = compute_csls_hubness(E, 20, device="cpu")
        r_gpu = compute_csls_hubness(E, 20, device="cuda")
        assert np.isfinite(r_gpu).all()
        assert float(np.max(np.abs(r_cpu - r_gpu))) <= 1e-5

        W_cpu = solve_eb_ridge_weights_fast(E, u_items, arts, prec_mat=P, bg_gram=G, v3_cfg=cfg, device="cpu")
        W_gpu = solve_eb_ridge_weights_fast(E, u_items, arts, prec_mat=P, bg_gram=G, v3_cfg=cfg, device="cuda")
        assert np.isfinite(W_gpu).all()
        assert float(np.max(np.abs(W_cpu - W_gpu))) <= 1e-4

        spec = UnifiedViewSpec("cf_s", E, r_cpu, w_ridge=0.7, w_csls=0.3, ridge_lam=10.0, ridge_bg=3.0, eb_prec=P, bg_gram=G)
        u_cpu = EigenRhythmUnifiedV3([spec], cfg, device="cpu")
        u_gpu = EigenRhythmUnifiedV3([spec], cfg, device="cuda")
        tr_c, ar_c, wd_c = u_cpu.score_components(u_items, arts, compute_artist_coherence=True, return_W_dict=True)
        tr_g, ar_g, wd_g = u_gpu.score_components(u_items, arts, compute_artist_coherence=True, return_W_dict=True)
        assert ar_c is not None and ar_g is not None
        assert float(np.max(np.abs(tr_c - tr_g))) <= 1e-4
        assert float(np.max(np.abs(ar_c - ar_g))) <= 1e-4
        assert float(np.max(np.abs(wd_c["cf_s"] - wd_g["cf_s"]))) <= 1e-4

        v_ms = {"mu_s": E, "clap2_s": E, "mert_s": E, "mu3_w": E3, "c23_w": E3, "me3_w": E3}
        ms_c = score_3chunk_maxsim_stage1(v_ms, u_items, arts, precs={"mu_s": P, "clap2_s": P, "mert_s": P}, v3_cfg=cfg, device="cpu")
        ms_g = score_3chunk_maxsim_stage1(v_ms, u_items, arts, precs={"mu_s": P, "clap2_s": P, "mert_s": P}, v3_cfg=cfg, device="cuda")
        assert float(np.max(np.abs(ms_c - ms_g))) <= 1e-4

        got_gpu = compute_stage2_multichunk_extra_features(u_items_mc, cands_mc, views_mc, device="cuda")
        assert float(np.max(np.abs(got_gpu - ref_mc))) <= 1e-4

        aux_c = _compute_stage2_catalog_aux({"cf_s": E, "mu_s": E, "mert_s": E, "clap2_s": E}, arts, device="cpu")
        aux_g = _compute_stage2_catalog_aux({"cf_s": E, "mu_s": E, "mert_s": E, "clap2_s": E}, arts, device="cuda")
        assert float(np.max(np.abs(aux_c["cat_kde_cf"] - aux_g["cat_kde_cf"]))) <= 1e-4

        # Check NDCG@20 parity on CPU vs GPU scores (<= 1e-5)
        from eigenrhythm.model.phase8_wave2 import _eval_val_ndcg20_fast

        c_sub = np.array([rng.choice(n_tracks, size=100, replace=False) for _ in range(len(u_items))], dtype=np.int64)
        y_sub = (rng.random((len(u_items), 100)) < 0.05).astype(np.float32)
        sc_c_sub = np.take_along_axis(tr_c, c_sub, axis=1)
        sc_g_sub = np.take_along_axis(tr_g, c_sub, axis=1)
        nd_c = _eval_val_ndcg20_fast(sc_c_sub, y_sub, arts[c_sub], max_per_artist=2)
        nd_g = _eval_val_ndcg20_fast(sc_g_sub, y_sub, arts[c_sub], max_per_artist=2)
        assert abs(nd_c - nd_g) <= 1e-5

        # Tall-skinny linear exact fwd + bwd parity (triggers chunked bmm path at M >= 65536)
        torch.manual_seed(7)
        m_c = MiniTastePFNRanker(16, pair_dim=5, d_model=32, n_heads=4, hidden_dim=32, dropout=0.0).eval()
        m_g = MiniTastePFNRanker(16, pair_dim=5, d_model=32, n_heads=4, hidden_dim=32, dropout=0.0).eval()
        m_g.load_state_dict(m_c.state_dict())
        m_g = m_g.to("cuda")
        x_t = torch.randn(8, 512, 16)
        ps_t = torch.randn(8, 512, 16, 5, dtype=torch.float16)  # M = 8*512*16 = 65536
        hm_t = torch.ones(8, 16, dtype=torch.bool)
        g_out = torch.randn(8, 512)
        o_c = m_c(x_t, pair_sims=ps_t, u_hist_mask=hm_t)
        (o_c * g_out).sum().backward()
        o_g = m_g(x_t.to("cuda"), pair_sims=ps_t.to("cuda"), u_hist_mask=hm_t.to("cuda"))
        (o_g * g_out.to("cuda")).sum().backward()
        assert float((o_c - o_g.cpu()).abs().max().item()) <= 1e-4
        for (pn, pc), (_, pg) in zip(m_c.named_parameters(), m_g.named_parameters()):
            assert pc.grad is not None and pg.grad is not None
            assert torch.isfinite(pg.grad).all(), f"Non-finite grad in {pn}"
            assert float((pc.grad - pg.grad.cpu()).abs().max().item()) <= 1e-2, f"Grad mismatch in {pn}"


def test_gpu_csls_and_ridge_fail_closed_and_audio_cache_isolation() -> None:
    """Mutant check: NaN/Inf embeddings never produce silent PASS, and audio LOO cache never mixes CF folds."""
    from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedViewSpec

    rng = np.random.default_rng(77)
    n_tracks, d = 64, 16
    arts = np.repeat(np.arange(16, dtype=np.int64), 4)
    E = rng.standard_normal((n_tracks, d)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    # NaN in embeddings must propagate NaN (never silently turn into finite zero/1.0)
    E_nan = E.copy()
    E_nan[0, 0] = np.nan
    from eigenrhythm.model.heads_v2 import compute_csls_hubness

    r_nan = compute_csls_hubness(E_nan, 10, device="cpu")
    assert not np.isfinite(r_nan).all()

    # Audio-only cache copied per instance must NOT receive cf_s writes from fold 0 into fold 1
    shared_audio: dict[tuple[str, int, bytes], np.ndarray] = {}
    cf0 = E.copy()
    cf1 = rng.standard_normal((n_tracks, d)).astype(np.float32)
    cf1 /= np.linalg.norm(cf1, axis=1, keepdims=True)
    u_a = EigenRhythmUnifiedV3(
        [UnifiedViewSpec("mu_s", E, w_ridge=1.0)],
        make_p6g_v3_config(artist_coherence_beta=0.35, artist_coherence_tau=2.0),
        precomputed_loo_cache=shared_audio,
    )
    u_items = [(np.array([0, 4, 8]), np.array([1.0, 2.0, 1.5], dtype=np.float32))]
    u_a.score_components(u_items, arts, compute_artist_coherence=True)
    assert any(k[0] == "mu_s" for k in shared_audio)
    assert not any(k[0] == "cf_s" for k in shared_audio)

    u_f0 = EigenRhythmUnifiedV3(
        [UnifiedViewSpec("cf_s", cf0, w_ridge=1.0), UnifiedViewSpec("mu_s", E, w_ridge=1.0)],
        make_p6g_v3_config(artist_coherence_beta=0.35, artist_coherence_tau=2.0),
        precomputed_loo_cache=dict(shared_audio),
    )
    u_f1 = EigenRhythmUnifiedV3(
        [UnifiedViewSpec("cf_s", cf1, w_ridge=1.0), UnifiedViewSpec("mu_s", E, w_ridge=1.0)],
        make_p6g_v3_config(artist_coherence_beta=0.35, artist_coherence_tau=2.0),
        precomputed_loo_cache=dict(shared_audio),
    )
    _, ar0 = u_f0.score_components(u_items, arts, compute_artist_coherence=True)
    _, ar1 = u_f1.score_components(u_items, arts, compute_artist_coherence=True)
    assert ar0 is not None and ar1 is not None
    assert not np.allclose(ar0, ar1), "Fold 0 cf_s LOO leaked into Fold 1!"
    assert not any(k[0] == "cf_s" for k in shared_audio)
