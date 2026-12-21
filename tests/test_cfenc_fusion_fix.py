from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
from eigenrhythm.bench.phase6g import make_p6g_stage1_specs, make_p6g_v3_config
from eigenrhythm.bench.phase7_eval import _l2_norm
from eigenrhythm.bench.v2_inductive_eval import (
    _make_pure_audio_rich_specs,
    build_rich_encoder_views,
    fit_stage1_optional_head_weights_cv,
    get_cf_projector_audio_inputs,
    make_stage1_specs_with_optional_heads,
)
from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, combine_track_and_artist_coherence


def _make_synth_views(n: int = 80, seed: int = 7) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dims = {
        "mu_s": 32,
        "mu_m": 32,
        "mu_st": 32,
        "mert_s": 32,
        "mert_m": 32,
        "mert_std": 32,
        "clap2_s": 32,
        "clap2_m": 32,
        "clap2_st": 32,
        "omar_w": 24,
        "omar_k_st": 24,
        "stems_w": 24,
        "dyn_stem_traj_w": 16,
        "acoustic_mrl_w": 24,
        "clap2_l_s": 32,
        "cf_enc_s": 32,
    }
    views: dict[str, np.ndarray] = {}
    for k, d in dims.items():
        x = _l2_norm(rng.standard_normal((n, d)).astype(np.float32), axis=-1)
        views[k] = x
        views[f"r_{k}"] = rng.standard_normal(n).astype(np.float32) * 0.05
    cf_s = _l2_norm(rng.standard_normal((n, 32)).astype(np.float32), axis=-1)
    r_cf_s = rng.standard_normal(n).astype(np.float32) * 0.05
    cf_m = _l2_norm(rng.standard_normal((n, 32)).astype(np.float32), axis=-1)
    r_cf_m = rng.standard_normal(n).astype(np.float32) * 0.05
    return views, cf_s, r_cf_s, cf_m, r_cf_m


def test_projector_inputs_default_backward_compat() -> None:
    views, *_ = _make_synth_views()
    mats0, names0, anchor0 = get_cf_projector_audio_inputs(views)
    assert "clap2_l_s" not in names0
    assert "cf_enc_s" not in names0
    assert len(mats0) == len(names0)
    assert anchor0 == (0, 1, 3, 6)

    mats1, names1, anchor1 = get_cf_projector_audio_inputs(views, include_clap2_l=True, include_cf_enc=True)
    assert names1[-2:] == ["clap2_l_s", "cf_enc_s"]
    assert len(mats1) == len(names0) + 2
    assert anchor1 == (0, 1, 3, 6)


def test_stage1_specs_zero_weights_match_legacy() -> None:
    views, cf_s, r_cf_s, cf_m, r_cf_m = _make_synth_views()
    base = make_p6g_stage1_specs(cf_s, r_cf_s, cf_m, r_cf_m, views, {})
    wrapped = make_stage1_specs_with_optional_heads(
        cf_s, r_cf_s, cf_m, r_cf_m, views, {}, clap2_l_weight=0.0, cf_enc_weight=0.0
    )
    assert [(s.name, s.w_ridge, s.w_csls) for s in wrapped] == [(s.name, s.w_ridge, s.w_csls) for s in base]


def test_stage1_audio_only_preserves_cf_budget_and_normalization() -> None:
    views, cf_s, r_cf_s, cf_m, r_cf_m = _make_synth_views()
    base = {s.name: s for s in make_p6g_stage1_specs(cf_s, r_cf_s, cf_m, r_cf_m, views, {})}

    specs = make_stage1_specs_with_optional_heads(
        cf_s, r_cf_s, cf_m, r_cf_m, views, {},
        clap2_l_weight=0.10,
        cf_enc_weight=0.12,
        pool_mode="audio_only",
        clap2_l_ridge_lam=3.0,
        clap2_l_ridge_bg=1.0,
        cf_enc_ridge_lam=1.0,
        cf_enc_ridge_bg=10.0,
    )
    by_name = {s.name: s for s in specs}

    # CF projector weights must be 100% untouched.
    for cf_k in ("cf_s", "cf_m"):
        assert by_name[cf_k].w_ridge == pytest.approx(base[cf_k].w_ridge, abs=1e-12)
        assert by_name[cf_k].w_csls == pytest.approx(base[cf_k].w_csls, abs=1e-12)

    # Total weights stay normalized to rw=0.88, cw=0.12.
    assert sum(s.w_ridge for s in specs) == pytest.approx(0.88, abs=1e-10)
    assert sum(s.w_csls for s in specs) == pytest.approx(0.12, abs=1e-10)

    # Per-head ridge_lam / ridge_bg applied accurately.
    assert by_name["clap2_l_s"].ridge_lam == 3.0
    assert by_name["clap2_l_s"].ridge_bg == 1.0
    assert by_name["cf_enc_s"].ridge_lam == 1.0
    assert by_name["cf_enc_s"].ridge_bg == 10.0

    # Legacy global mode reproduces the exact 1 - 0.22 = 0.78 CF-dilution behavior.
    glob = {
        s.name: s
        for s in make_stage1_specs_with_optional_heads(
            cf_s, r_cf_s, cf_m, r_cf_m, views, {},
            clap2_l_weight=0.10, cf_enc_weight=0.12, pool_mode="global",
        )
    }
    assert glob["cf_s"].w_ridge == pytest.approx(base["cf_s"].w_ridge * 0.78, abs=1e-12)
    assert glob["cf_m"].w_ridge == pytest.approx(base["cf_m"].w_ridge * 0.78, abs=1e-12)


def test_stage1_specs_adversarial_fail_closed_guards() -> None:
    views, cf_s, r_cf_s, cf_m, r_cf_m = _make_synth_views()

    with pytest.raises(ValueError, match="pool_mode"):
        make_stage1_specs_with_optional_heads(cf_s, r_cf_s, cf_m, r_cf_m, views, {}, pool_mode="bogus")

    for bad_w in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and >= 0.0"):
            make_stage1_specs_with_optional_heads(cf_s, r_cf_s, cf_m, r_cf_m, views, {}, cf_enc_weight=bad_w)

    # audio_only pool is min(0.32, 0.25) = 0.25 -> 0.26 must fail closed instead of negative audio weights.
    with pytest.raises(ValueError, match="exceeds audio pool budget"):
        make_stage1_specs_with_optional_heads(
            cf_s, r_cf_s, cf_m, r_cf_m, views, {},
            clap2_l_weight=0.14, cf_enc_weight=0.12, pool_mode="audio_only",
        )

    # NaN / Inf inside optional view must fail closed.
    bad_views = dict(views)
    bad_cf = views["cf_enc_s"].copy()
    bad_cf[0, 0] = np.nan
    bad_views["cf_enc_s"] = bad_cf
    with pytest.raises(ValueError, match="Non-finite"):
        make_stage1_specs_with_optional_heads(
            cf_s, r_cf_s, cf_m, r_cf_m, bad_views, {}, cf_enc_weight=0.10, pool_mode="audio_only"
        )

    # Pure-audio specs must NEVER include cf_enc_s even when present.
    pa = _make_pure_audio_rich_specs(views, clap2_l_weight=0.20)
    pa_names = {s.name for s in pa}
    assert "clap2_l_s" in pa_names
    assert "cf_enc_s" not in pa_names
    assert sum(s.w_ridge for s in pa) == pytest.approx(0.88, abs=1e-10)
    assert sum(s.w_csls for s in pa) == pytest.approx(0.12, abs=1e-10)


def test_random_noise_audio_mutant_hits_chance() -> None:
    rng = np.random.default_rng(123)
    n_tracks, n_users = 2000, 60
    views, cf_s, r_cf_s, cf_m, r_cf_m = _make_synth_views(n=n_tracks, seed=99)
    arts = np.arange(n_tracks, dtype=np.int64)
    specs = make_stage1_specs_with_optional_heads(
        cf_s, r_cf_s, cf_m, r_cf_m, views, {},
        clap2_l_weight=0.10, cf_enc_weight=0.12, pool_mode="audio_only",
    )
    cfg = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)
    u_v3 = EigenRhythmUnifiedV3(specs, cfg)
    items = [(rng.choice(n_tracks, size=12, replace=False), np.ones(12, dtype=np.float32)) for _ in range(n_users)]
    sc = combine_track_and_artist_coherence(
        *u_v3.score_components(items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    assert np.all(np.isfinite(sc))
    ndcgs = []
    pos_scores, neg_scores = [], []
    idcg = sum(1.0 / np.log2(r + 2.0) for r in range(5))
    for i in range(n_users):
        seen = set(int(x) for x in items[i][0])
        pool = np.array([t for t in range(n_tracks) if t not in seen], dtype=np.int64)
        tgt_arr = rng.choice(pool, size=5, replace=False)
        tgt = set(int(x) for x in tgt_arr)
        top = fast_rank_subset_artist_capped(sc[i], pool, arts, top_k=20, max_per_artist=2)
        dcg = sum(1.0 / np.log2(r + 2.0) for r, tid in enumerate(top) if int(tid) in tgt)
        ndcgs.append(dcg / idcg)
        pos_scores.extend(sc[i, tgt_arr].tolist())
        neg_scores.extend(sc[i, rng.choice(pool, size=20, replace=False)].tolist())
    assert float(np.mean(ndcgs)) < 0.015
    pos_a = np.asarray(pos_scores)[:, None]
    neg_a = np.asarray(neg_scores)[None, :]
    auc = float((pos_a > neg_a).mean() + 0.5 * (pos_a == neg_a).mean())
    assert 0.45 <= auc <= 0.55


def test_cv_selector_disjointness_nan_and_signal_recovery() -> None:
    rng = np.random.default_rng(7)
    n_users, n_tracks = 50, 120
    arts = np.arange(n_tracks, dtype=np.int64)
    pools = [np.arange(n_tracks, dtype=np.int64) for _ in range(n_users)]
    targets = [{int(i % n_tracks), int((i + 1) % n_tracks)} for i in range(n_users)]

    # Base CF and audio carry moderate true signal; informative head boosts it further; noise head is anti-signal/high-var noise.
    base_cf_t = rng.standard_normal((n_users, n_tracks)).astype(np.float32) * 0.5
    base_au_t = rng.standard_normal((n_users, n_tracks)).astype(np.float32) * 0.5
    good_t = rng.standard_normal((n_users, n_tracks)).astype(np.float32) * 0.2
    for i, tg in enumerate(targets):
        for t in tg:
            base_cf_t[i, t] += 1.0
            base_au_t[i, t] += 1.0
            good_t[i, t] += 4.0
    base_cf_a = base_cf_t.copy()
    base_au_a = base_au_t.copy()
    noise_t = rng.standard_normal((n_users, n_tracks)).astype(np.float32) * 3.0

    # Leakage assertion must fail closed.
    with pytest.raises(ValueError, match="LEAKAGE"):
        fit_stage1_optional_head_weights_cv(
            base_cf_t, base_cf_a, base_au_t, base_au_a,
            {"good": (good_t, good_t)}, pools, targets, arts,
            val_user_ids=[0, 1, 2], excluded_user_ids=[2, 3, 4],
        )

    # NaN in optional view must fail closed.
    nan_t = good_t.copy()
    nan_t[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        fit_stage1_optional_head_weights_cv(
            base_cf_t, base_cf_a, base_au_t, base_au_a,
            {"good": (nan_t, good_t)}, pools, targets, arts,
        )

    res = fit_stage1_optional_head_weights_cv(
        base_cf_t, base_cf_a, base_au_t, base_au_a,
        {"good": (good_t, good_t), "noise": (noise_t, noise_t)},
        pools, targets, arts,
        weight_grid=(0.0, 0.08, 0.14),
        pool_mode="audio_only",
        n_folds=5,
        val_user_ids=list(range(n_users)),
        excluded_user_ids=list(range(1000, 1050)),
        seed=42,
    )
    assert res["selected_weights"]["good"] > 0.0
    assert res["selected_weights"]["noise"] == 0.0
    assert res["oof_ndcg_at_k"] > 0.5


def test_real_622v1_cache_smoke_ro() -> None:
    emb_dir = Path("/home/q/Development/Projects/music-discovery/outputs/step2_gradcache_cotrain_v1/eval_emb_cache")
    matches = sorted(emb_dir.glob("bench_p6_*.npz")) if emb_dir.exists() else []
    if not matches:
        pytest.skip("real #622 v1 bench_p6 emb cache not present")
    views, health, whiteners = build_rich_encoder_views(
        matches[0], include_cf_enc=True, clap2_l_eps=0.05, cf_enc_eps=0.01, seed=7
    )
    assert "cf_enc_s" in views and "clap2_l_s" in views
    assert "cf_enc_s" in whiteners and "clap2_l_s" in whiteners
    assert np.all(np.isfinite(views["cf_enc_s"])) and np.all(np.isfinite(views["clap2_l_s"]))
    assert health["whitened"]["cf_enc_s"]["ok"]
    assert health["whitened"]["clap2_l_s"]["ok"]

    dummy_cf = views["cf_enc_s"]
    dummy_r = views["r_cf_enc_s"]
    specs = make_stage1_specs_with_optional_heads(
        dummy_cf, dummy_r, dummy_cf, dummy_r, views, {},
        clap2_l_weight=0.10, cf_enc_weight=0.12, pool_mode="audio_only",
    )
    by_name = {s.name: s for s in specs}
    assert by_name["cf_s"].w_ridge == pytest.approx(0.58 * 0.88, abs=1e-12)
    assert by_name["cf_m"].w_ridge == pytest.approx(0.10 * 0.88, abs=1e-12)
    assert sum(s.w_ridge for s in specs) == pytest.approx(0.88, abs=1e-10)
    assert sum(s.w_csls for s in specs) == pytest.approx(0.12, abs=1e-10)
