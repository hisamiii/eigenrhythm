"""Unit tests for Wave 3 unified eval runner, mech-interp suite, and Chinchilla scaling-grid harness (#578)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.mech_interp import (
    TopKSparseAutoencoder,
    ablate_trunk_segments_live,
    compute_layerwise_cka_matrix,
    extract_trunk_layer_representations,
    linear_cka,
    make_disjoint_artist_split,
    run_causal_head_and_segment_ablation,
    run_layerwise_probes,
    train_topk_sae_and_audit_shortcuts,
)
from eigenrhythm.bench.v2_suite import (
    MPD_REGIME_LB_CF_TRANSFER,
    MPD_REGIME_LB_CF_TRANSFER_EXT_POP,
    MPD_REGIME_PURE_AUDIO_0PCT_CF,
    compute_disjoint_bits_per_play,
    extract_catalog_embeddings_torch,
    render_v2_suite_markdown,
    verify_stage1_vs_stage2_non_forgetting,
)
from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, EncoderV1Config
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_scaling_grid_colab import (  # noqa: E402
    MAX_ABS_LOG_ND_CORR,
    MODEL_SCALE_PRESETS,
    ScalingGridConfig,
    _build_worker_batch_script,
    build_scaling_grid_plan,
    fit_scaling_grid_measurements,
    run_scaling_grid_colab,
    validate_scaling_grid_identifiability,
)
from scripts.w3_train_worker import (  # noqa: E402
    TrainV2Config,
    build_model_from_train_cfg,
    parse_args as parse_w3_train_args,
    subsample_stage1_train_indices,
)


def _tiny_v2_cfg() -> EncoderV2BaseConfig:
    return EncoderV2BaseConfig(
        tier="base",
        d_model=48,
        n_early_layers=1,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=96,
        early_ffn_dim=96,
        readout_heads=4,
        stem_c2d=8,
        stem_c_aux=16,
        compact_dim=16,
        mulan_dim=32,
        clap2_dim=32,
        mert_dim=32,
        cf_dim=32,
        cf_adapter_layers=1,
        cf_adapter_rank=8,
        drop_ratio=0.0,
        with_teacher_heads=False,
    )


def _tiny_v1_cfg() -> EncoderV1Config:
    return EncoderV1Config(
        tier="nano",
        d_model=48,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=96,
        stem_c2d=8,
        stem_c_aux=16,
        compact_dim=16,
        mulan_dim=32,
        clap2_dim=32,
        cf_dim=32,
        with_teacher_heads=False,
    )


# ---------------------------------------------------------------------------
# 1. Top-k SAE Sparsity, Dead-Latent & Shortcut-Correlation Invariants
# ---------------------------------------------------------------------------


def test_topk_sae_sparsity_recon_and_shortcut_detection() -> None:
    rng = np.random.default_rng(7)
    n_samples, d_in = 600, 32
    # Construct structured embeddings driven by 8 latent factors, including an injected shortcut factor.
    factors = rng.standard_normal((n_samples, 8)).astype(np.float32)
    basis = rng.standard_normal((8, d_in)).astype(np.float32)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    emb = factors @ basis + 0.05 * rng.standard_normal((n_samples, d_in)).astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

    # Injected popularity shortcut (strongly aligned with factor 0) + independent noise target
    pop_shortcut = 2.5 * factors[:, 0] + 0.1 * rng.standard_normal(n_samples)
    loud_shortcut = -1.8 * factors[:, 1] + 0.15 * rng.standard_normal(n_samples)
    pure_noise = rng.standard_normal(n_samples)

    arts = np.arange(n_samples, dtype=np.int64) // 3
    tr_m, ev_m = make_disjoint_artist_split(arts, eval_frac=0.25, seed=7)

    res = train_topk_sae_and_audit_shortcuts(
        emb,
        targets={
            "popularity": pop_shortcut,
            "loudness_mix_db": loud_shortcut,
            "noise_control": pure_noise,
        },
        train_mask=tr_m,
        eval_mask=ev_m,
        n_latents=128,
        k=8,
        epochs=50,
        batch_size=64,
        lr=5e-3,
        device="cpu",
        seed=7,
    )

    assert res["recon_r2"] > 0.70, f"Expected strong SAE reconstruction R^2, got {res['recon_r2']}"
    assert res["recon_cosine_sim"] > 0.85
    assert 0.0 < res["l0_mean"] <= 8.0 + 1e-6
    assert 0.0 <= res["dead_latent_frac"] < 0.90

    pop_audit = res["shortcut_audit"]["popularity"]
    loud_audit = res["shortcut_audit"]["loudness_mix_db"]
    noise_audit = res["shortcut_audit"]["noise_control"]
    assert pop_audit["max_abs_r"] > 0.45
    assert pop_audit["sae_linear_probe_max_r2"] > 0.60
    assert loud_audit["sae_linear_probe_max_r2"] > 0.60
    assert noise_audit["sae_linear_probe_max_r2"] < 0.25


def test_topk_sae_rejects_overlapping_train_eval_masks() -> None:
    rng = np.random.default_rng(11)
    emb = rng.standard_normal((40, 16)).astype(np.float32)
    mask = np.ones(40, dtype=bool)
    with pytest.raises(ValueError, match="disjoint"):
        train_topk_sae_and_audit_shortcuts(emb, {"pop": rng.standard_normal(40)}, train_mask=mask, eval_mask=mask, n_latents=32, k=4, epochs=2)


def test_topk_sae_module_enforces_unit_norm_decoder_and_exact_topk() -> None:
    sae = TopKSparseAutoencoder(d_in=16, n_latents=64, k=6)
    col_norms = sae.decoder.weight.norm(dim=0)
    assert torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5)
    x = torch.randn(10, 16)
    recon, lat, _ = sae(x)
    assert recon.shape == x.shape
    assert lat.shape == (10, 64)
    assert int((lat > 0).sum(dim=1).max().item()) <= 6


# ---------------------------------------------------------------------------
# 2. Linear CKA Symmetry / Identity / Orthogonal Invariance & Trunk Extraction
# ---------------------------------------------------------------------------


def test_linear_cka_symmetry_identity_and_invariances() -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((120, 32))
    Y = rng.standard_normal((120, 48))

    assert linear_cka(X, X) == pytest.approx(1.0, abs=1e-9)
    c_xy = linear_cka(X, Y)
    c_yx = linear_cka(Y, X)
    assert 0.0 <= c_xy <= 1.0
    assert c_xy == pytest.approx(c_yx, abs=1e-9)

    # Orthogonal rotation invariance
    Q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    assert linear_cka(X, X @ Q) == pytest.approx(1.0, abs=1e-7)
    # Isotropic scaling invariance (including 1e-5 fourth-power underflow guard in both D<=N and D>N regimes)
    assert linear_cka(X, 9.25 * X) == pytest.approx(1.0, abs=1e-9)
    assert linear_cka(1e-5 * X, 1e-5 * X) == pytest.approx(1.0, abs=1e-9)
    assert linear_cka(1e-5 * X, 1e-5 * Y) == pytest.approx(c_xy, abs=1e-9)

    X_wide = rng.standard_normal((24, 96))
    Y_wide = rng.standard_normal((24, 128))
    c_wide = linear_cka(X_wide, Y_wide)
    assert linear_cka(1e-5 * X_wide, 1e-5 * X_wide) == pytest.approx(1.0, abs=1e-9)
    assert linear_cka(1e-5 * X_wide, 1e-5 * Y_wide) == pytest.approx(c_wide, abs=1e-9)

    # Translation / centering invariance (kills `cka_omit_centering` mutant on both D<=N and D>N paths)
    huge_offset_x = np.full((1, 32), 1e4, dtype=np.float64)
    huge_offset_y = np.full((1, 48), -5e3, dtype=np.float64)
    assert linear_cka(X + huge_offset_x, Y + huge_offset_y) == pytest.approx(c_xy, abs=1e-7)
    assert linear_cka(X_wide + 1e4, Y_wide - 5e3) == pytest.approx(c_wide, abs=1e-7)

    # Zero / constant representation cleanly returns 0.0
    assert linear_cka(np.zeros_like(X), X) == 0.0
    assert linear_cka(np.ones_like(X) * 3.14, Y) == 0.0

    # Layer-wise CKA matrix properties
    reps = [X, X @ Q + 0.15 * rng.standard_normal((120, 32)), Y]
    cka_mat = compute_layerwise_cka_matrix(reps, other_layer_reps=reps)
    mat = np.asarray(cka_mat["self_cka_matrix"])
    assert mat.shape == (3, 3)
    assert np.allclose(mat, mat.T, atol=1e-6)
    assert np.allclose(np.diag(mat), 1.0, atol=1e-6)
    assert np.allclose(cka_mat["cross_cka_diag"], 1.0, atol=1e-6)


def test_trunk_layer_extraction_and_probes_v1_and_v2() -> None:
    rng = np.random.default_rng(7)
    feats = rng.standard_normal((24, 240, 144)).astype(np.float32) * 0.1
    aux = rng.standard_normal((24, 144, 4)).astype(np.float32) * 0.1

    m2 = EncoderV2Base(_tiny_v2_cfg())
    names2, reps2 = extract_trunk_layer_representations(m2, feats, device="cpu", batch_size=8)
    assert len(names2) == 1 + 1 + 2  # stem + 1 early + 2 upper
    assert all(r.shape == (24, 48) for r in reps2)

    drift = ablate_trunk_segments_live(m2, feats[:8], aux[:8], k_segments=4, mode="mean", device="cpu", batch_size=4)
    assert len(drift["cosine_drift_by_window"]) == 4
    assert all(v >= 0.0 for v in drift["cosine_drift_by_window"]["window_0"].values())

    m1 = EigenRhythmEncoderV1(_tiny_v1_cfg())
    names1, reps1 = extract_trunk_layer_representations(m1, feats, device="cpu", batch_size=8)
    assert len(names1) == 1 + 2  # stem + 2 conformer layers
    assert all(r.shape == (24, 48) for r in reps1)

    tr_m = np.zeros(24, dtype=bool)
    tr_m[:18] = True
    ev_m = ~tr_m
    y_reg = reps2[-1] @ rng.standard_normal(48)
    y_cls = (y_reg > np.median(y_reg)).astype(np.float32)
    probes = run_layerwise_probes(
        reps2,
        names2,
        train_mask=tr_m,
        eval_mask=ev_m,
        regression_targets={"synth": y_reg},
        classification_targets={"synth_bin": y_cls},
        lam=1.0,
    )
    assert probes["regression"]["synth"]["peak_layer"] in names2
    assert probes["classification"]["synth_bin"]["peak_roc_auc"] >= 0.5


# ---------------------------------------------------------------------------
# 3. Causal Head & Temporal Segment Ablation Delta Sensitivity
# ---------------------------------------------------------------------------


def test_causal_head_and_segment_ablation_sensitivity() -> None:
    rng = np.random.default_rng(123)
    n_tracks = 180
    n_artists = 60
    arts = np.repeat(np.arange(n_artists, dtype=np.int64), n_tracks // n_artists)
    d = 24

    # 10 distinct taste clusters (6 artists each: 2 seen + 4 unseen targets)
    n_clusters = 10
    centers = rng.standard_normal((n_clusters, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    art_cluster = np.arange(n_artists) % n_clusters
    trk_cluster = art_cluster[arts]

    # Informative head (`cf_emb`) carries strong cluster signal concentrated in mid_chunk_1
    cf_chunks = np.zeros((n_tracks, 3, d), dtype=np.float32)
    cf_chunks[:, 0, :] = 0.25 * centers[trk_cluster] + 0.55 * rng.standard_normal((n_tracks, d))
    cf_chunks[:, 1, :] = 2.00 * centers[trk_cluster] + 0.15 * rng.standard_normal((n_tracks, d))
    cf_chunks[:, 2, :] = 0.25 * centers[trk_cluster] + 0.55 * rng.standard_normal((n_tracks, d))
    cf_chunks /= np.maximum(np.linalg.norm(cf_chunks, axis=-1, keepdims=True), 1e-8)

    # Weak secondary head (`mulan_emb`) + pure noise head (`stream_mix`)
    mu_chunks = 0.20 * centers[trk_cluster][:, None, :] + 0.80 * rng.standard_normal((n_tracks, 3, d)).astype(np.float32)
    mu_chunks /= np.maximum(np.linalg.norm(mu_chunks, axis=-1, keepdims=True), 1e-8)
    noise_chunks = rng.standard_normal((n_tracks, 3, d)).astype(np.float32)
    noise_chunks /= np.maximum(np.linalg.norm(noise_chunks, axis=-1, keepdims=True), 1e-8)

    head_arrays = {"cf_emb": cf_chunks, "mulan_emb": mu_chunks, "stream_mix": noise_chunks}

    def _make_users(n_u: int, seed_u: int):
        r = np.random.default_rng(seed_u)
        train_items, pools, targets = [], [], []
        for ui in range(n_u):
            cl = ui % n_clusters
            cl_arts = np.where(art_cluster == cl)[0]
            r.shuffle(cl_arts)
            seen_a = set(int(a) for a in cl_arts[:2])
            tgt_a = set(int(a) for a in cl_arts[2:])
            tr_idx = np.where(np.isin(arts, list(seen_a)))[0]
            te_idx = set(int(i) for i in np.where(np.isin(arts, list(tgt_a)))[0])
            pool = np.where(~np.isin(arts, list(seen_a)))[0]
            train_items.append((tr_idx, np.ones(len(tr_idx), dtype=np.float32)))
            pools.append(pool)
            targets.append(te_idx)
        return train_items, pools, targets

    te_items, te_pools, te_tgts = _make_users(30, 501)
    va_items, va_pools, va_tgts = _make_users(24, 601)
    pop_prior = np.ones(n_tracks, dtype=np.float64)

    res = run_causal_head_and_segment_ablation(
        head_arrays,
        arts,
        te_items,
        te_pools,
        te_tgts,
        va_items,
        va_pools,
        va_tgts,
        pop_prior=pop_prior,
        head_weights={"cf_emb": 0.65, "mulan_emb": 0.20, "stream_mix": 0.15},
        cap=2,
        modes=("zero", "mean"),
        seed=7,
    )

    assert res["baseline"]["cold_ndcg@20"] > 0.50
    for mode in ("zero", "mean"):
        cf_ab = res["head_ablation"][mode]["cf_emb"]
        ns_ab = res["head_ablation"][mode]["stream_mix"]
        # Ablating informative cf_emb must hurt NDCG@20 and worsen bits_per_play much more than noise head
        assert cf_ab["delta_cold_ndcg@20"] < -0.10
        assert cf_ab["delta_bits_per_play_fixed_tau"] > 0.05
        assert cf_ab["delta_cold_ndcg@20"] < ns_ab["delta_cold_ndcg@20"]

        # Ablating informative mid_chunk_1 must hurt more than early_chunk_0
        mid_ab = res["temporal_segment_ablation"][mode]["mid_chunk_1"]
        early_ab = res["temporal_segment_ablation"][mode]["early_chunk_0"]
        assert mid_ab["delta_cold_ndcg@20"] < early_ab["delta_cold_ndcg@20"]


# ---------------------------------------------------------------------------
# 4. Chinchilla Scaling-Grid Identifiability & Zero-Colab `--dry-run`
# ---------------------------------------------------------------------------


def test_scaling_grid_identifiability_and_dry_run_zero_colab() -> None:
    # Full 3x4 factorial grid must be strictly identifiable (|corr(log N, log D)| == 0.0 < 0.85)
    gcfg = ScalingGridConfig(n_parallel_gpus=3, total_teacher_samples=100_000, seed=7)

    def _forbidden_colab(*_args, **_kwargs):
        raise AssertionError("Colab CLI must NEVER be called in --dry-run!")

    plan = run_scaling_grid_colab(
        gcfg,
        dry_run=True,
        verify_chinchilla_smoke=True,
        colab_fn=_forbidden_colab,
        exec_fn=_forbidden_colab,
    )
    assert plan["dry_run"] is True
    assert plan["round1_has_l4"] is False
    assert plan["stop_on_exception"] is False
    assert plan["identifiability"]["identifiable"] is True
    assert MAX_ABS_LOG_ND_CORR == pytest.approx(0.70)
    assert plan["identifiability"]["abs_log_nd_corr"] < 0.70
    assert plan["identifiability"]["dof"] == 7
    assert len(plan["cells"]) == 12
    assert len(plan["worker_assignments"]) == 3

    # Verify worker batch script passes explicit (N, D) flags for every cell
    script_txt = _build_worker_batch_script("w0", plan["cells"], gcfg)
    for cell in plan["cells"]:
        assert f'--model-preset "{cell["model_tier"]}"' in script_txt
        assert f'--data-fraction {float(cell["data_fraction"])}' in script_txt
        assert f'--max-train-tracks {int(cell["d_samples"])}' in script_txt

    # Verify parameter tiers match 25M / 125M / 250M+
    pc = plan["tier_param_counts"]
    assert 20_000_000 <= pc["25m"]["serving"] <= 35_000_000
    assert 115_000_000 <= pc["125m"]["serving"] <= 135_000_000
    assert pc["250m"]["serving"] >= 250_000_000

    # Synthetic Chinchilla recovery check
    ch_fit = plan["chinchilla_smoke_fit"]["chinchilla_fit"]
    assert ch_fit["identifiable"] is True
    assert abs(ch_fit["L_inf"] - 8.20) < 0.15

    # Reject moderately collinear (N, D) design with |corr| ~= 0.753 (>= 0.70 cap, < old 0.85 cap)
    n_mod = [25e6, 25e6, 125e6, 125e6, 250e6, 250e6]
    d_mod = [10e3, 28e3, 25e3, 52e3, 38e3, 100e3]
    actual_corr = abs(float(np.corrcoef(np.log(n_mod), np.log(d_mod))[0, 1]))
    assert 0.74 <= actual_corr <= 0.77, f"Expected |corr| ~= 0.753, got {actual_corr:.4f}"
    with pytest.raises(ValueError, match="identifiability"):
        validate_scaling_grid_identifiability(n_mod, d_mod)

    # Reject collinear (N, D) design (|corr| == 1.0 >= 0.70)
    with pytest.raises(ValueError, match="identifiability"):
        validate_scaling_grid_identifiability(
            [25e6, 50e6, 100e6, 125e6, 200e6, 250e6],
            [10e3, 20e3, 40e3, 50e3, 80e3, 100e3],
        )

    # Reject underdetermined grid (< 6 unique points)
    with pytest.raises(ValueError, match="identifiability"):
        validate_scaling_grid_identifiability(
            [25e6, 25e6, 125e6, 125e6],
            [10e3, 50e3, 10e3, 50e3],
        )

    # Verify direct fit_scaling_grid_measurements rejects collinear data
    with pytest.raises(ValueError, match="identifiability"):
        fit_scaling_grid_measurements(
            [(25e6, 10e3, 11.5), (50e6, 20e3, 10.8), (100e6, 40e3, 10.2), (125e6, 50e3, 10.0), (200e6, 80e3, 9.7), (250e6, 100e3, 9.5)]
        )

    # Ensure build_scaling_grid_plan balances across all 3 workers
    p_direct = build_scaling_grid_plan(gcfg)
    assert sum(w["n_cells"] for w in p_direct["worker_assignments"].values()) == 12


def test_w3_train_worker_scaling_presets_and_deterministic_subsampling() -> None:
    expected_serving = {
        "25m": 24_846_210,
        "125m": 125_025_302,
        "250m": 283_956_658,
    }
    for tier, exp_n in expected_serving.items():
        # Verify both --model-preset and --scaling-preset CLI aliases parse cleanly
        args_a = parse_w3_train_args(["--model-preset", tier, "--data-fraction", "0.25", "--max-train-tracks", "500"])
        args_b = parse_w3_train_args(["--scaling-preset", tier, "--data-fraction", "0.25", "--max-train-tracks", "500"])
        assert args_a.model_preset == tier
        assert args_b.model_preset == tier
        assert args_a.data_fraction == pytest.approx(0.25)
        assert args_a.max_train_tracks == 500

        m = build_model_from_train_cfg(TrainV2Config(model_preset=tier, use_qk_norm=True, drop_ratio=0.60))
        assert m.count_parameters()["serving"] == exp_n
        # Must match run_scaling_grid_colab.MODEL_SCALE_PRESETS bit-for-bit
        preset_cfg = MODEL_SCALE_PRESETS[tier].to_encoder_config(use_qk_norm=True, drop_ratio=0.60, with_teacher_heads=True)
        assert m.cfg.to_dict() == preset_cfg.to_dict()

    # Deterministic nested subsampling over Stage-1 train indices
    full_idx = list(range(1000))
    s12 = subsample_stage1_train_indices(full_idx, data_fraction=0.125, seed=7)
    s25 = subsample_stage1_train_indices(full_idx, data_fraction=0.25, seed=7)
    s50 = subsample_stage1_train_indices(full_idx, data_fraction=0.50, seed=7)
    s25_repeat = subsample_stage1_train_indices(full_idx, data_fraction=0.25, seed=7)
    assert len(s12) == 125
    assert len(s25) == 250
    assert len(s50) == 500
    assert s25 == s25_repeat
    assert set(s12).issubset(set(s25))
    assert set(s25).issubset(set(s50))

    # max_train_tracks caps below data_fraction cleanly
    s_cap = subsample_stage1_train_indices(full_idx, data_fraction=0.50, max_train_tracks=100, seed=7)
    assert len(s_cap) == 100
    assert set(s_cap).issubset(set(s12))

    with pytest.raises(ValueError, match="data_fraction"):
        subsample_stage1_train_indices(full_idx, data_fraction=0.0, seed=7)
    with pytest.raises(ValueError, match="max_train_tracks"):
        subsample_stage1_train_indices(full_idx, data_fraction=1.0, max_train_tracks=0, seed=7)


# ---------------------------------------------------------------------------
# 5. Unified Eval Suite: Non-Forgetting, Disjoint Bits-Per-Play & MPD Labels
# ---------------------------------------------------------------------------


def test_stage1_vs_stage2_non_forgetting_strict_check() -> None:
    torch.manual_seed(7)
    m_s1 = EncoderV2Base(_tiny_v2_cfg())
    m_s2 = copy.deepcopy(m_s1)
    m_s2.enter_stage2_frozen_trunk()

    # Mutate ONLY Stage-2 CF branch parameters (simulating Stage-2 optimization)
    with torch.no_grad():
        for p in m_s2.cf_branch.parameters():
            p.add_(0.05)

    rep = verify_stage1_vs_stage2_non_forgetting(m_s1, m_s2, strict=True, device="cpu", seed=7)
    assert rep["exact_zero_non_forgetting"] is True
    assert rep["max_acoustic_abs_diff"] == 0.0
    assert rep["cf_emb_max_abs_diff"] > 0.0
    assert "mert_emb" in rep["checked_heads"]

    # Mutating an acoustic head MUST trigger AssertionError under strict=True
    m_bad = copy.deepcopy(m_s2)
    with torch.no_grad():
        next(m_bad.mulan_head.parameters()).add_(1e-3)
    with pytest.raises(AssertionError, match="non-forgetting"):
        verify_stage1_vs_stage2_non_forgetting(m_s1, m_bad, strict=True, device="cpu", seed=7)

    # Disjoint acoustic head keys MUST raise ValueError (never vacuously pass with empty per_head_diff)
    class _EmptyHeadModel(torch.nn.Module):
        def __init__(self, ref: torch.nn.Module) -> None:
            super().__init__()
            self.frontend = ref.frontend
            self._p = torch.nn.Parameter(torch.zeros(1))

        def forward_features(self, feats: torch.Tensor, aux: torch.Tensor, return_teacher: bool = False):
            return {"cf_emb": torch.zeros((feats.shape[0], 32))}

    with pytest.raises(ValueError, match="zero shared acoustic heads"):
        verify_stage1_vs_stage2_non_forgetting(m_s1, _EmptyHeadModel(m_s1), strict=True, device="cpu", seed=7)


def test_disjoint_bits_per_play_and_mpd_cf_regime_labeling() -> None:
    rng = np.random.default_rng(7)
    n_u, n_items = 40, 200
    val_scores = rng.standard_normal((n_u, n_items)).astype(np.float32)
    test_scores = rng.standard_normal((n_u, n_items)).astype(np.float32)
    val_pools = [np.arange(n_items, dtype=np.int64) for _ in range(n_u)]
    test_pools = [np.arange(n_items, dtype=np.int64) for _ in range(n_u)]
    val_targets = [{int(i) for i in np.argsort(-val_scores[u])[:5]} for u in range(n_u)]
    test_targets = [{int(i) for i in np.argsort(-test_scores[u])[:5]} for u in range(n_u)]
    pop_prior = np.linspace(1.0, 5.0, n_items)

    m_good = compute_disjoint_bits_per_play(
        val_scores, val_pools, val_targets, test_scores, test_pools, test_targets, pop_prior=pop_prior
    )
    m_rand = compute_disjoint_bits_per_play(
        val_scores, val_pools, val_targets, rng.standard_normal((n_u, n_items)), test_pools, test_targets, pop_prior=pop_prior
    )
    assert m_good["tau_source"] == "disjoint_val"
    assert m_good["bits_per_play"] < m_rand["bits_per_play"]
    assert m_good["bits_saved_vs_uniform"] > 1.0
    assert m_good["bits_saved_vs_pop"] is not None and math.isfinite(m_good["bits_saved_vs_pop"])

    # Disjoint-val tau invariance test (kills `eval_leakage_tau_on_test` mutant):
    # Perturbing test_scores or test_targets MUST leave calibrated tau bit-for-bit identical,
    # whereas rescaling val_scores MUST move tau.
    m_test_scaled = compute_disjoint_bits_per_play(
        val_scores, val_pools, val_targets, 10.0 * test_scores, test_pools, test_targets, pop_prior=pop_prior
    )
    m_test_flipped = compute_disjoint_bits_per_play(
        val_scores, val_pools, val_targets, -5.0 * test_scores, test_pools, test_targets, pop_prior=pop_prior
    )
    assert m_test_scaled["tau"] == pytest.approx(m_good["tau"], rel=0.0, abs=0.0)
    assert m_test_flipped["tau"] == pytest.approx(m_good["tau"], rel=0.0, abs=0.0)
    assert m_rand["tau"] == pytest.approx(m_good["tau"], rel=0.0, abs=0.0)

    m_val_scaled = compute_disjoint_bits_per_play(
        10.0 * val_scores, val_pools, val_targets, test_scores, test_pools, test_targets, pop_prior=pop_prior
    )
    assert m_val_scaled["tau"] != pytest.approx(m_good["tau"], rel=0.05)

    # Verify Spotify MPD regime labels remain strictly separated in markdown reports
    fake_report = {
        "model_name": "test_encoder",
        "timestamp_utc": "2026-12-14T00:00:00Z",
        "family": "encoder_v2",
        "non_forgetting": {
            "exact_zero_non_forgetting": True,
            "max_acoustic_abs_diff": 0.0,
            "cf_emb_max_abs_diff": 0.123,
        },
        "spotify_mpd": {
            "regimes": {
                "pure_audio_0pct_cf": {
                    "cf_regime": MPD_REGIME_PURE_AUDIO_0PCT_CF,
                    "stage2_strm_cap2": {"cold_ndcg@20": {"mean": 0.055}, "roc_auc": 0.78},
                    "stage2_bits": {"bits_per_play": 11.2, "bits_saved_vs_uniform": 1.1, "bits_saved_vs_pop": 0.4, "tau": 0.5},
                },
                "cross_platform_lb_cf_transfer": {
                    "cf_regime": MPD_REGIME_LB_CF_TRANSFER,
                    "stage2_strm_cap2": {"cold_ndcg@20": {"mean": 0.091}, "roc_auc": 0.84},
                    "stage2_bits": {"bits_per_play": 10.6, "bits_saved_vs_uniform": 1.7, "bits_saved_vs_pop": 1.0, "tau": 0.45},
                },
                "cross_platform_lb_cf_transfer_plus_ext_pop": {
                    "cf_regime": MPD_REGIME_LB_CF_TRANSFER_EXT_POP,
                    "stage2_strm_cap2": {"cold_ndcg@20": {"mean": 0.165}, "roc_auc": 0.86},
                    "stage2_bits": {"bits_per_play": 9.9, "bits_saved_vs_uniform": 2.4, "bits_saved_vs_pop": 1.7, "tau": 0.42},
                },
            }
        },
    }
    md = render_v2_suite_markdown(fake_report)
    assert MPD_REGIME_PURE_AUDIO_0PCT_CF in md
    assert MPD_REGIME_LB_CF_TRANSFER in md
    assert MPD_REGIME_LB_CF_TRANSFER_EXT_POP in md
    assert "exact_zero=True" in md


def test_scaling_grid_colab_foreground_keepalive_and_warm_vm_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify run_scaling_grid_colab foreground --timeout 0 keepalive, <=60s heartbeat, & warm-VM retention."""
    import io
    import subprocess

    from eigenrhythm.config import Config
    import scripts.run_scaling_grid_colab as scaling_colab

    assert scaling_colab.DEFAULT_SNIPE_GPUS == ("G4", "A100:HM", "A100", "H100", "H100:HM")
    assert all(not g.startswith("L4") and not g.startswith("T4") for g in scaling_colab.DEFAULT_SNIPE_GPUS)

    # Dry-run exposes foreground_timeout_0 execution mode & rejects >60s heartbeat
    gcfg = ScalingGridConfig(n_parallel_gpus=1, total_teacher_samples=100_000, seed=7, heartbeat_interval_s=30.0)
    plan = run_scaling_grid_colab(gcfg, dry_run=True)
    assert plan["execution_mode"] == "foreground_timeout_0"
    assert plan["heartbeat_interval_s"] == 30.0
    assert plan["stop_on_exception"] is False
    assert "H100:HM" in plan["snipe_schedule"][0]

    for bad_hb in (0.0, -1.0, 61.0, 120.0):
        with pytest.raises(ValueError, match="heartbeat_interval_s"):
            run_scaling_grid_colab(ScalingGridConfig(heartbeat_interval_s=bad_hb), dry_run=True)

    # Foreground code: NO nohup, NO start_new_session, <=60s flushed heartbeats
    fg_code = scaling_colab._build_foreground_exec_code("eigenrhythm-w3-scale-w0", heartbeat_s=30.0)
    assert "nohup" not in fg_code
    assert "start_new_session" not in fg_code
    assert "launch_eigenrhythm-w3-scale-w0.sh" in fg_code
    assert "scaling_eigenrhythm-w3-scale-w0_status" in fg_code
    assert "HEARTBEAT::" in fg_code and "LOG::" in fg_code and "STATUS::" in fg_code and "flush=True" in fg_code

    # Worker batch script passes bash -n and checks free disk before running cells
    batch_sh = _build_worker_batch_script("eigenrhythm-w3-scale-w0", plan["cells"][:1], gcfg)
    sh_p = tmp_path / "launch_scale.sh"
    sh_p.write_text(batch_sh, encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(sh_p)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    assert 'df -h "/content"' in batch_sh

    parsed = scaling_colab.parse_args(["--dry-run", "--heartbeat-s", "45"])
    assert parsed.dry_run is True and parsed.heartbeat_s == 45.0

    # Mocked non-dry-run: exact foreground `colab exec -s <worker> --timeout 0`
    cfg = Config(raw={}, root=tmp_path)
    captured_cmds: list[list[str]] = []
    stop_calls: list[str] = []

    class _FakeScalePopen:
        def __init__(self, cmd, **_kw):
            captured_cmds.append(list(cmd))
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("FG_STARTED pid=55\nHEARTBEAT::alive pid=55 elapsed=30s\nSTATUS::OK\n")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakeScalePopen)
    res = run_scaling_grid_colab(
        gcfg,
        cfg=cfg,
        dry_run=False,
        colab_fn=lambda *_a, **_kw: "ok",
        exec_fn=lambda _c, _s, _code, timeout=180: "PAYLOAD_OK True True",
        foreground_exec_fn=lambda c, s, code: scaling_colab._colab_exec_foreground_stream(c, s, code, log_prefix=s),
        balance_fn=lambda _c: (1000.0, 1),
        stop_fn=lambda _c, s: (stop_calls.append(s) or ("stopped", 0.0, 0)),
        sleep_fn=lambda _s: None,
    )
    assert captured_cmds == [["colab", "exec", "-s", "eigenrhythm-w3-scale-w0", "--timeout", "0"]]
    assert res["dispatched_workers"]["eigenrhythm-w3-scale-w0"]["completed_cleanly"] is True
    assert stop_calls == []

    # Warm-VM retention on failure even when stop_on_done=True
    stop_on_err: list[str] = []
    gcfg_stop = ScalingGridConfig(n_parallel_gpus=1, stop_on_done=True, total_teacher_samples=100_000, seed=7)
    with pytest.raises(RuntimeError, match="VM kept warm"):
        run_scaling_grid_colab(
            gcfg_stop,
            cfg=cfg,
            dry_run=False,
            colab_fn=lambda *_a, **_kw: "ok",
            exec_fn=lambda _c, _s, code, timeout=180: "STATUS::FAILED: rc=2" if "STATUS::" in code else "PAYLOAD_OK",
            balance_fn=lambda _c: (1000.0, 1),
            stop_fn=lambda _c, s: (stop_on_err.append(s) or ("stopped", 0.0, 0)),
            sleep_fn=lambda _s: None,
        )
    assert stop_on_err == []


def test_scaling_grid_reuse_session_and_shared_cache_dir(tmp_path: Path) -> None:
    """Verify warm session reuse, shared frontend_mmap cache flags, and auto cache reuse."""
    from scripts.w3_train_worker import _select_audio_cache_mode

    gcfg = ScalingGridConfig(
        reuse_sessions=("eigenrhythm-t1",),
        shared_cache_dir="/content/w3_train_work",
        ckpt_every_steps=0,
        min_mfu_pct=5.0,
        cell_filter=("scale_25m_d0125",),
        total_teacher_samples=108_088,
        seed=7,
    )
    plan = run_scaling_grid_colab(gcfg, dry_run=True)
    assert list(plan["worker_assignments"].keys()) == ["eigenrhythm-t1"]
    assert plan["worker_assignments"]["eigenrhythm-t1"]["cells"] == ["scale_25m_d0125"]

    batch_sh = _build_worker_batch_script("eigenrhythm-t1", [c for c in plan["cells"] if c["cell_id"] == "scale_25m_d0125"], gcfg)
    assert '--shared-cache-dir "/content/w3_train_work"' in batch_sh
    assert "--audio-cache-mode frontend_mmap" in batch_sh
    assert "--ckpt-every-steps 0" in batch_sh
    assert "--skip-push-stage1-ckpt" in batch_sh
    assert "python3 -u " in batch_sh

    # Existing complete frontend_mmap dir is selected even when requested_mode="auto"
    fe_dir = tmp_path / "s1_frontend_mmap"
    fe_dir.mkdir()
    (fe_dir / "frontend_meta.json").write_text("{}", encoding="utf-8")
    (fe_dir / "frontend_feats_fp16.bin").write_bytes(b"\x00")
    (fe_dir / "frontend_aux_fp16.bin").write_bytes(b"\x00")
    assert _select_audio_cache_mode("auto", n_tracks=108_088, n_samples=360_000, cache_dir=fe_dir, min_auto_frontend_gb=999999.0) == "frontend_mmap"


def test_extract_catalog_embeddings_torch_rejects_non_finite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify extract_catalog_embeddings_torch never writes NaN/Inf to .npz on any path."""
    import contextlib
    import soundfile as sf

    # Create 2 tiny valid stereo 24 kHz WAV chunks on disk (CPU-only, 0 GPU usage)
    wav_paths: list[list[Path]] = []
    sr = 24000
    sig = np.zeros((sr // 10, 2), dtype=np.float32)
    for i in range(2):
        p = tmp_path / f"chunk_{i}.wav"
        sf.write(str(p), sig, sr)
        wav_paths.append([p])

    class _MockExtractModel(EncoderV2Base):
        def __init__(
            self,
            *,
            inject_plan: list[tuple[str, int, float] | None],
            noop_to: bool = False,
        ) -> None:
            super().__init__(_tiny_v2_cfg())
            self._inject_plan = list(inject_plan)
            self._noop_to = noop_to
            self.forward_calls = 0

        def to(self, *args, **kwargs):
            if self._noop_to:
                return self
            return super().to(*args, **kwargs)

        def frontend(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b = int(wav.shape[0])
            return (
                torch.zeros((b, 240, 8), dtype=torch.float32),
                torch.zeros((b, 8, 4), dtype=torch.float32),
            )

        def forward_features(
            self, feats: torch.Tensor, aux: torch.Tensor, return_teacher: bool = False
        ) -> dict[str, torch.Tensor]:
            call_idx = self.forward_calls
            self.forward_calls += 1
            b = int(feats.shape[0])
            out: dict[str, torch.Tensor] = {
                "cf_emb": torch.full((b, int(self.cfg.cf_dim)), 0.25, dtype=torch.float32),
                "clap2_emb": torch.full((b, int(self.cfg.clap2_dim)), 0.25, dtype=torch.float32),
                "mulan_emb": torch.full((b, int(self.cfg.mulan_dim)), 0.25, dtype=torch.float32),
                "mert_emb": torch.full((b, int(self.cfg.mert_dim)), 0.25, dtype=torch.float32),
                "stream_compact": torch.full((b, 5, 4, int(self.cfg.compact_dim)), 0.25, dtype=torch.float32),
                "stem_active": torch.full((b, 4, 4), 0.5, dtype=torch.float32),
                "dynamics_16": torch.full((b, int(self.cfg.dynamics_dim)), 0.1, dtype=torch.float32),
                "trajectory": torch.full((b, int(self.cfg.trajectory_dim)), 0.1, dtype=torch.float32),
            }
            spec = self._inject_plan[min(call_idx, len(self._inject_plan) - 1)]
            if spec is not None:
                head_key, row_idx, val = spec
                out[head_key][row_idx] = val
            return out

    # 1. Clean finite CPU extraction writes a valid finite .npz
    ok_npz = tmp_path / "ok_cpu.npz"
    payload = extract_catalog_embeddings_torch(
        _MockExtractModel(inject_plan=[None]),
        ["trk_ok_0", "trk_ok_1"],
        wav_paths,
        out_npz=ok_npz,
        device="cpu",
        batch_size=2,
        num_workers=1,
        use_amp=False,
    )
    assert ok_npz.exists()
    with np.load(ok_npz, allow_pickle=False) as d:
        for k in ("cf_emb", "clap2_emb", "mulan_emb", "mert_emb", "stream_mix", "stream_stems", "stem_active", "dynamics", "trajectory"):
            assert np.isfinite(d[k]).all()
            assert np.isfinite(payload[k]).all()

    # 2. CPU path (use_amp=False): NaN in cf_emb raises RuntimeError with head + track ID and skips .npz write
    nan_npz = tmp_path / "bad_nan.npz"
    with pytest.raises(RuntimeError, match=r"cf_emb.*trk_bad_nan"):
        extract_catalog_embeddings_torch(
            _MockExtractModel(inject_plan=[("cf_emb", 1, float("nan"))]),
            ["trk_good", "trk_bad_nan"],
            wav_paths,
            out_npz=nan_npz,
            device="cpu",
            batch_size=2,
            num_workers=1,
            use_amp=False,
        )
    assert not nan_npz.exists()

    # 3. CPU path (use_amp=True): Inf in mulan_emb raises RuntimeError with head + track ID and skips .npz write
    inf_npz = tmp_path / "bad_inf.npz"
    with pytest.raises(RuntimeError, match=r"mulan_emb.*trk_bad_inf"):
        extract_catalog_embeddings_torch(
            _MockExtractModel(inject_plan=[("mulan_emb", 0, float("inf"))]),
            ["trk_bad_inf", "trk_good"],
            wav_paths,
            out_npz=inf_npz,
            device="cpu",
            batch_size=2,
            num_workers=1,
            use_amp=True,
        )
    assert not inf_npz.exists()

    # 4. Float16 cast overflow (finite fp32 value 1e5 > 65504 -> inf in float16) raises RuntimeError before .npz write
    ovf_npz = tmp_path / "bad_f16_ovf.npz"
    with pytest.raises(RuntimeError, match=r"dynamics.*trk_bad_f16"):
        extract_catalog_embeddings_torch(
            _MockExtractModel(inject_plan=[("dynamics_16", 1, 1e5)]),
            ["trk_good", "trk_bad_f16"],
            wav_paths,
            out_npz=ovf_npz,
            device="cpu",
            batch_size=2,
            num_workers=1,
            use_amp=False,
        )
    assert not ovf_npz.exists()

    # 5. Simulated CUDA AMP fp16 -> fp32 fallback paths (CPU-only, zero GPU usage)
    orig_from_numpy = torch.from_numpy

    class _CpuToProxy:
        def __init__(self, arr: np.ndarray) -> None:
            self._t = orig_from_numpy(arr)

        def to(self, *_args, dtype: torch.dtype | None = None, **_kwargs) -> torch.Tensor:
            return self._t.to(dtype=dtype) if dtype is not None else self._t

    with monkeypatch.context() as mp:
        mp.setattr(torch, "from_numpy", lambda arr: _CpuToProxy(arr))
        mp.setattr(torch.amp, "autocast", lambda **_kw: contextlib.nullcontext())

        # 5a. fp16 autocast produces NaN, fp32 retry recovers -> succeeds cleanly
        retry_ok_npz = tmp_path / "cuda_retry_ok.npz"
        m_recover = _MockExtractModel(
            inject_plan=[("cf_emb", 0, float("nan")), None],
            noop_to=True,
        )
        extract_catalog_embeddings_torch(
            m_recover,
            ["trk_rec_0", "trk_rec_1"],
            wav_paths,
            out_npz=retry_ok_npz,
            device="cuda",
            batch_size=2,
            num_workers=1,
            use_amp=True,
        )
        assert m_recover.forward_calls == 2
        assert retry_ok_npz.exists()

        # 5b. fp16 autocast produces NaN AND fp32 retry STILL returns NaN -> RuntimeError, no .npz written
        retry_fail_npz = tmp_path / "cuda_retry_fail.npz"
        m_still_nan = _MockExtractModel(
            inject_plan=[("mert_emb", 1, float("nan")), ("mert_emb", 1, float("nan"))],
            noop_to=True,
        )
        with pytest.raises(RuntimeError, match=r"mert_emb.*trk_retry_nan"):
            extract_catalog_embeddings_torch(
                m_still_nan,
                ["trk_ok", "trk_retry_nan"],
                wav_paths,
                out_npz=retry_fail_npz,
                device="cuda",
                batch_size=2,
                num_workers=1,
                use_amp=True,
            )
        assert m_still_nan.forward_calls == 2
        assert not retry_fail_npz.exists()

        # 5c. CUDA use_amp=False returns -Inf -> RuntimeError without retry, no .npz written
        noamp_fail_npz = tmp_path / "cuda_noamp_fail.npz"
        m_noamp_inf = _MockExtractModel(
            inject_plan=[("clap2_emb", 0, float("-inf"))],
            noop_to=True,
        )
        with pytest.raises(RuntimeError, match=r"clap2_emb.*trk_noamp_inf"):
            extract_catalog_embeddings_torch(
                m_noamp_inf,
                ["trk_noamp_inf", "trk_ok"],
                wav_paths,
                out_npz=noamp_fail_npz,
                device="cuda",
                batch_size=2,
                num_workers=1,
                use_amp=False,
            )
        assert m_noamp_inf.forward_calls == 1
        assert not noamp_fail_npz.exists()

