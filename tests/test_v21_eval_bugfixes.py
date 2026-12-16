"""CPU unit & invariant tests for `encoder_v2` eval bugfixes (Fixes 1-5) and Wave-2 audit (`d1a72697`) bugs 1-4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from eigenrhythm.bench.eval_harness import HardGateViolation
from eigenrhythm.bench.phase6g import (
    _build_setrank_dataset_chunked,
    _tune_splice_alpha_internal,
    make_p6g_v3_config,
)
from eigenrhythm.bench.v2_inductive_eval import fit_whiten_allow_only
from eigenrhythm.bench.v2_suite import (
    _decode_chunk_to_stft,
    _decode_chunk_to_wav,
    _pad_short_waveform,
    check_encoder_neural_health,
    load_encoder_checkpoint,
)
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.phase8_wave1 import WAVE1_CF_FEATURE_INDICES, WAVE1_S2_CLEAN_FEATURES
from eigenrhythm.model.phase8_wave2 import (
    STRMStage2Ranker,
    fast_cap_feasible_lambdarank_loss,
    infer_cf_feature_indices,
    train_stage2_ranker,
)
from eigenrhythm.model.setrank_v2 import SETRANK_ARTIST_FEATURES, SETRANK_SINGLE_TRACK_FEATURES
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    train_attentive_stats_cf_projector,
)


def _tiny_v2_cfg(*, with_teacher_heads: bool = False) -> EncoderV2BaseConfig:
    return EncoderV2BaseConfig(
        tier="base",
        backbone_type="hybrid_diffv2_drop60_qknorm",
        d_model=48,
        n_early_layers=1,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=96,
        early_ffn_dim=96,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=4,
        compact_dim=16,
        mulan_dim=32,
        clap2_dim=32,
        mert_dim=32,
        cf_dim=32,
        cf_adapter_layers=1,
        cf_adapter_rank=8,
        drop_ratio=0.0,
        with_teacher_heads=with_teacher_heads,
    )


# ---------------------------------------------------------------------------
# Fix 1: 10s -> 15s Non-Zero-Pad Short Chunk Extension
# ---------------------------------------------------------------------------


def test_short_waveform_10s_to_15s_reflect_and_tile_no_dead_silence(tmp_path: Path) -> None:
    """Fix 1: 10s chunks extended to 15s via reflect or tile must not inject 5.0s dead silence."""
    t_10s = 10 * SAMPLE_RATE  # 240,000 samples (< CHUNK_SAMPLES = 360,000)
    t_grid = np.linspace(0.0, 10.0, t_10s, endpoint=False, dtype=np.float32)
    sig_l = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_grid)
    sig_r = 0.25 * np.cos(2.0 * np.pi * 330.0 * t_grid)
    wav_10s = np.stack([sig_l, sig_r], axis=0)

    p_wav = tmp_path / "chunk_10s.wav"
    sf.write(str(p_wav), wav_10s.T, SAMPLE_RATE)

    w_zero = _decode_chunk_to_wav(p_wav, short_pad_mode="zero")
    w_ref = _decode_chunk_to_wav(p_wav, short_pad_mode="reflect")
    w_tile = _decode_chunk_to_wav(p_wav, short_pad_mode="tile")

    assert w_zero.shape == (2, CHUNK_SAMPLES)
    assert w_ref.shape == (2, CHUNK_SAMPLES)
    assert w_tile.shape == (2, CHUNK_SAMPLES)

    # Zero mode has 5.0s dead silence tail; reflect and tile preserve full acoustic RMS energy
    rms_head = float(np.sqrt(np.mean(w_ref[:, :t_10s] ** 2)))
    assert float(np.sqrt(np.mean(w_zero[:, t_10s:] ** 2))) == 0.0
    assert float(np.sqrt(np.mean(w_ref[:, t_10s:] ** 2))) > 0.85 * rms_head
    assert float(np.sqrt(np.mean(w_tile[:, t_10s:] ** 2))) > 0.85 * rms_head

    # Reflect is C0-continuous at the 10s seam (mirrors sample t_10s - 2)
    assert np.allclose(w_ref[:, t_10s], w_ref[:, t_10s - 2], atol=1e-5)
    # Tile wraps periodically from sample 0
    assert np.allclose(w_tile[:, t_10s : t_10s + 100], w_tile[:, :100], atol=1e-5)

    # Edge cases: very short (need > T) and T == 1
    tiny = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float32)
    assert _pad_short_waveform(tiny, 20, short_pad_mode="reflect").shape == (2, 20)
    assert _pad_short_waveform(tiny[:, :1], 20, short_pad_mode="reflect").shape == (2, 20)


# ---------------------------------------------------------------------------
# Fix 2: use_ema=True Checkpoint Loading
# ---------------------------------------------------------------------------


def test_load_encoder_checkpoint_use_ema_default_and_override(tmp_path: Path) -> None:
    """Fix 2: load_encoder_checkpoint defaults to use_ema=True when ema_state exists, with clean override."""
    cfg = _tiny_v2_cfg(with_teacher_heads=False)
    m = EncoderV2Base(cfg).eval()
    raw_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    ema_shadow = {
        k: (v + 0.05 if v.is_floating_point() else v.clone())
        for k, v in raw_state.items()
    }
    ckpt_p = tmp_path / "stage1_ema.pt"
    torch.save(
        {
            "schema_version": "encoder_v2_ckpt_v1",
            "cfg": cfg.to_dict(),
            "model_state": raw_state,
            "ema_state": {"decay": 0.999, "num_updates": 100, "shadow": ema_shadow},
            "stage": "stage1",
            "step": 100,
        },
        ckpt_p,
    )

    m_ema, meta_ema = load_encoder_checkpoint(ckpt_p, device="cpu", with_teacher_heads=False)
    assert meta_ema["loaded_from_ema"] is True
    assert meta_ema["ema_available"] is True
    assert meta_ema["ema_max_diff_vs_model_state"] >= 0.049

    m_raw, meta_raw = load_encoder_checkpoint(ckpt_p, device="cpu", with_teacher_heads=False, use_ema=False)
    assert meta_raw["loaded_from_ema"] is False
    diff = float((m_ema.mulan_head[1].weight - m_raw.mulan_head[1].weight).abs().max().item())
    assert abs(diff - 0.05) < 1e-4


# ---------------------------------------------------------------------------
# Fix 3: Strip Untrained trajectory_delta Noise
# ---------------------------------------------------------------------------


def test_strip_untrained_trajectory_delta_guard(tmp_path: Path) -> None:
    """Fix 3: Untrained trajectory_delta is auto-detected & stripped while trained head stays active."""
    cfg = _tiny_v2_cfg(with_teacher_heads=False)
    m = EncoderV2Base(cfg).eval()
    assert m.is_trajectory_delta_untrained() is True

    g = torch.Generator().manual_seed(7)
    feats = torch.randn(2, 240, 64, generator=g)
    aux = torch.randn(2, 64, 4, generator=g)

    with torch.no_grad():
        m.set_trajectory_delta_enabled(True)
        out_with = m.forward_features(feats, aux, return_teacher=False)["trajectory"]
        m.set_trajectory_delta_enabled(False)
        out_stripped_a = m.forward_features(feats, aux, return_teacher=False)["trajectory"]
        # Perturb trajectory_delta weights: stripped output must be bit-identical
        m.trajectory_delta[3].weight.fill_(0.5)
        out_stripped_b = m.forward_features(feats, aux, return_teacher=False)["trajectory"]
        assert float((out_stripped_a - out_stripped_b).abs().max().item()) == 0.0
        m.set_trajectory_delta_enabled(True)
        out_perturbed = m.forward_features(feats, aux, return_teacher=False)["trajectory"]
        assert float((out_perturbed - out_with).abs().max().item()) > 1e-3

    # When RMSNorm weight moves away from 1.0 (trained), auto-strip must keep it enabled
    with torch.no_grad():
        m.trajectory_delta[0].weight.add_(0.05)
    assert m.is_trajectory_delta_untrained() is False
    ckpt_p = tmp_path / "trained_traj.pt"
    torch.save(
        {
            "schema_version": "encoder_v2_ckpt_v1",
            "cfg": cfg.to_dict(),
            "model_state": m.state_dict(),
            "stage": "stage1",
            "step": 10,
        },
        ckpt_p,
    )
    m_loaded, meta = load_encoder_checkpoint(ckpt_p, device="cpu", strip_untrained_trajectory_delta=True)
    assert meta["trajectory_delta_untrained"] is False
    assert meta["trajectory_delta_stripped"] is False
    assert m_loaded.trajectory_delta_enabled is True


# ---------------------------------------------------------------------------
# Fix 4: Fixed Non-Constant Neural Health Gate 4
# ---------------------------------------------------------------------------


def test_fixed_neural_health_gate_detects_live_and_dead_normalized_heads() -> None:
    """Fix 4: Non-constant random-unit-dot Gate 4 produces live grads on L2-normed heads & catches dead heads."""
    m = EncoderV2Base(_tiny_v2_cfg(with_teacher_heads=False))
    m.set_trajectory_delta_enabled(False)  # Intentionally stripped untrained head must be ignored cleanly
    rep = check_encoder_neural_health(m, device="cpu", seed=7, max_dead_grad_frac=0.05)
    assert rep["passed"] is True
    assert rep["probe_type"] == "random_unit_dot_nonconstant"
    for head_key in ("cf_branch", "mulan_head", "clap2_head", "mert_head", "stream_projs"):
        assert rep["head_grad_norms"][head_key] > 1e-4, f"Expected live gradient on {head_key}: {rep['head_grad_norms']}"

    # Now kill gradients through a large normalized head (mulan_head + clap2_head + mert_head) by zeroing its output linear weights -> Gate 4 MUST fail!
    m_dead = EncoderV2Base(_tiny_v2_cfg(with_teacher_heads=False))
    m_dead.enter_stage2_frozen_trunk()
    with torch.no_grad():
        for mod in m_dead.cf_branch.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.zero_()
                if mod.bias is not None:
                    mod.bias.zero_()
    with pytest.raises(HardGateViolation):
        check_encoder_neural_health(m_dead, device="cpu", seed=7, max_dead_grad_frac=0.05)


# ---------------------------------------------------------------------------
# Fix 5: Random-Noise-Audio Inductive Mutant Check (Zero Transductive Z_tgt)
# ---------------------------------------------------------------------------


def test_random_noise_audio_mutant_collapses_inductive_stage1() -> None:
    """Fix 5: Replacing audio with Gaussian noise must collapse 100% audio-inductive Stage-1 NDCG@20 to chance."""
    rng = np.random.default_rng(42)
    n_clusters, n_arts_per_c, n_tr_per_art = 6, 5, 4
    n_arts = n_clusters * n_arts_per_c
    n_tracks = n_arts * n_tr_per_art  # 120 tracks
    d = 32
    arts = np.repeat(np.arange(n_arts, dtype=np.int64), n_tr_per_art)
    clusters = arts // n_arts_per_c

    # Clean audio views carry strong cluster signal (2 views)
    c_vecs = rng.standard_normal((n_clusters, d)).astype(np.float32)
    c_vecs /= np.linalg.norm(c_vecs, axis=1, keepdims=True)
    v0 = c_vecs[clusters] + 0.25 * rng.standard_normal((n_tracks, d)).astype(np.float32)
    v0 /= np.linalg.norm(v0, axis=1, keepdims=True)
    v1 = c_vecs[clusters] + 0.25 * rng.standard_normal((n_tracks, d)).astype(np.float32)
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True)

    # Cross-artist same-cluster CF pairs
    pairs_l = []
    for i in range(n_tracks):
        for j in range(i + 1, n_tracks):
            if clusters[i] == clusters[j] and arts[i] != arts[j]:
                pairs_l.append((i, j))
    pairs = np.array(pairs_l, dtype=np.int64)
    weights = np.ones(len(pairs), dtype=np.float32)

    model, cf_clean_raw = train_attentive_stats_cf_projector(
        [v0, v1], pairs, weights, arts,
        anchor_indices=(0, 1), proj_dim=32, steps=120, batch_size=64, device="cpu", seed=7,
    )
    cf_clean, w_cf = fit_whiten_allow_only(cf_clean_raw, k=8, eps_ratio=0.05, seed=7)

    # Replace audio with Gaussian noise at eval (strictly audio-inductive inference, ZERO Z_tgt!)
    n0 = rng.standard_normal((n_tracks, d)).astype(np.float32)
    n0 /= np.linalg.norm(n0, axis=1, keepdims=True)
    n1 = rng.standard_normal((n_tracks, d)).astype(np.float32)
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
    with torch.no_grad():
        cf_noise_raw = model([torch.from_numpy(n0), torch.from_numpy(n1)], noise_std=0.0).numpy().astype(np.float32)
    cf_noise = w_cf.transform(cf_noise_raw, l2_norm=True).astype(np.float32)

    # Evaluate unseen-artist recall@10 across 30 synthetic users (each user likes 1 cluster)
    def _eval_recall10(emb: np.ndarray) -> float:
        r_emb = compute_csls_hubness(emb, 10)
        u_mod = EigenRhythmUnifiedV3(
            [UnifiedViewSpec("cf", emb, r_emb, w_ridge=0.88, w_csls=0.12, ridge_lam=5.0, ridge_bg=2.0)],
            make_p6g_v3_config(artist_coherence_beta=0.0),
        )
        u_items, pools, tgts = [], [], []
        for c_id in range(n_clusters):
            c_arts = [c_id * n_arts_per_c + k for k in range(n_arts_per_c)]
            tr_a = set(c_arts[:2])
            te_a = set(c_arts[2:])
            tr_idx = np.where(np.isin(arts, list(tr_a)))[0]
            te_set = set(np.where(np.isin(arts, list(te_a)))[0].tolist())
            pool = np.where(~np.isin(arts, list(tr_a)))[0]
            u_items.append((tr_idx, np.ones(len(tr_idx), dtype=np.float32)))
            pools.append(pool)
            tgts.append(te_set)
        sc = u_mod.score(u_items, arts)
        recs = []
        for ui in range(len(u_items)):
            p = pools[ui]
            top10 = p[np.argsort(-sc[ui, p])[:10]]
            recs.append(len(set(top10.tolist()) & tgts[ui]) / 10.0)
        return float(np.mean(recs))

    clean_r10 = _eval_recall10(cf_clean)
    noise_r10 = _eval_recall10(cf_noise)
    assert clean_r10 > 0.70, f"Expected strong clean inductive recall@10, got {clean_r10:.4f}"
    assert noise_r10 < 0.25, f"Random-noise mutant did not collapse: noise_r10={noise_r10:.4f}"


# ---------------------------------------------------------------------------
# Wave-2 Forensics Audit (`d1a72697`) Bugs 1-4 Unit Tests
# ---------------------------------------------------------------------------


def test_audit_bug1_setrank_dataset_returns_track_indices_not_artist_ids() -> None:
    """Audit d1a72697 Bug 1: _build_setrank_dataset_chunked(return_track_indices=True) separates A_all and C_all."""
    rng = np.random.default_rng(7)
    n_tracks, n_artists, d = 60, 12, 16
    arts = (np.arange(n_tracks, dtype=np.int64) % n_artists)
    views_rr: dict[str, np.ndarray] = {}
    for vn in ("cf_s", "cf_m", "mu_s", "mert_s", "clap2_s", "omar_w", "stems_w"):
        e = rng.standard_normal((n_tracks, d)).astype(np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        views_rr[vn] = e
    for vn, rk in (("cf_s", "r_cf_s"), ("mu_s", "r_mu_s"), ("mert_s", "r_mert_s"), ("clap2_s", "r_clap2_s"), ("omar_w", "r_omar"), ("stems_w", "r_stems")):
        views_rr[rk] = compute_csls_hubness(views_rr[vn], 10)
    users = [
        {
            "train_items": (np.array([0, 1, 2], dtype=np.int64), np.array([2.0, 1.0, 1.5], dtype=np.float32)),
            "seen_artists": {int(arts[0]), int(arts[1]), int(arts[2])},
            "test_plays": {25: 3.0, 40: 1.0},
        }
        for _ in range(4)
    ]
    X, Y, A, C = _build_setrank_dataset_chunked(
        users, views_rr, {}, arts, make_p6g_v3_config(), top_k=20, chunk_size=4, return_track_indices=True
    )
    assert X.shape == (4, 20, 47)
    assert Y.shape == (4, 20)
    assert A.shape == (4, 20) and C.shape == (4, 20)
    valid = C >= 0
    assert valid.all()
    assert np.array_equal(A[valid], arts[C[valid]])
    # Track indices span > n_artists, proving C is track IDs rather than artist IDs!
    assert int(C.max()) >= n_artists


def test_audit_bug2_cap_feasible_lambdarank_no_capped_pos3_gradient_inversion() -> None:
    """Audit d1a72697 Bug 2: Capped-out 3rd+ same-artist positive must NOT get amplified upward gradient."""
    # Case A: 3 equal positives of artist 0 ranked at positions 0, 1, 2; negatives at 3..9
    logits = torch.tensor([[2.0, 1.5, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1]], requires_grad=True)
    y = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    arts = torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5, 6, 7]])

    loss = fast_cap_feasible_lambdarank_loss(logits, y, arts, cap=2)
    loss.backward()
    g = logits.grad[0].detach().numpy()
    assert abs(g[2]) <= abs(g[1]) + 1e-6, f"Capped pos3 got stronger grad than pos2: g={g[:4]}"
    assert g[2] >= -1e-6, f"Capped equal pos3 should not get upward push fighting cap=2: g[2]={g[2]}"

    # Case B: Capped pos3 ranked BELOW a negative (the exact inversion regime where delta_d was 1.0!)
    logits_b = torch.tensor([[2.0, 1.5, 0.2, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]], requires_grad=True)
    loss_b = fast_cap_feasible_lambdarank_loss(logits_b, y, arts, cap=2)
    loss_b.backward()
    gb = logits_b.grad[0].detach().numpy()
    assert abs(gb[2]) <= abs(gb[1]) + 1e-6, f"Capped pos3 below neg got inverted upward grad: gb={gb[:5]}"

    # Case C: Capped pos3 has HIGHER relevance (3.0) than pos2 (1.0) of the SAME artist -> must still get upward push!
    logits_c = torch.tensor([[2.0, 1.5, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1]], requires_grad=True)
    y_c = torch.tensor([[1.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    loss_c = fast_cap_feasible_lambdarank_loss(logits_c, y_c, arts, cap=2)
    loss_c.backward()
    gc_arr = logits_c.grad[0].detach().numpy()
    assert gc_arr[2] < -1e-4, f"Higher-relevance same-artist track must still get upward gradient: {gc_arr[2]}"


def test_audit_bug3_dynamic_cf_feature_indices_wave1_and_setrank() -> None:
    """Audit d1a72697 Bug 3: infer_cf_feature_indices aligns Wave-1 (43-d) and SetRank (47-d) by name."""
    assert infer_cf_feature_indices(WAVE1_S2_CLEAN_FEATURES) == WAVE1_CF_FEATURE_INDICES

    sr_names = SETRANK_SINGLE_TRACK_FEATURES + SETRANK_ARTIST_FEATURES
    sr_idx = infer_cf_feature_indices(sr_names)
    sr_masked = {sr_names[i] for i in sr_idx}

    # Must mask ALL SetRank CF features & proxies
    for must_mask in (
        "stage1_rank_pct", "stage1_gap_top1", "cf_s_ridge_z", "cf_m_ridge_z", "ridge_view_std",
        "cf_knn5_z", "cf_knn15_z", "cf_csls15_z", "kde_cf_015_z", "sticky_maxsim_cf_z",
        "r_hub_cf_z", "cf_ridge_pct", "kde_cf_pct", "sticky_cf_pct",
        "gate_ent_cf", "gate_len_cf", "loo_cf_ridge_z", "loo_cf_knn15_z",
        "art_coh_cf", "art_within_rank", "art_score_vs_best",
    ):
        assert must_mask in sr_masked, f"Missed SetRank CF feature {must_mask}"

    # Must NOT touch pure-audio features (specifically r_hub_mu_z and gate_ent_clap2)
    for must_keep in ("r_hub_mu_z", "gate_ent_clap2", "mu_s_ridge_z", "clap2_s_ridge_z", "mert_s_ridge_z"):
        assert must_keep not in sr_masked, f"Pure-audio feature {must_keep} erroneously masked by CF dropout!"


def test_audit_bug4_r6_alpha_guard_xval_none_and_strm_padding_mask() -> None:
    """Audit d1a72697 Bug 4: r6 alpha fails loudly without held_r6, X_val=None updates weights, STRM masks cand_arts<0."""
    # 4a: _tune_splice_alpha_internal(is_r6=True, held_r6_indices=None) must raise ValueError
    with pytest.raises(ValueError, match="held_r6_indices"):
        _tune_splice_alpha_internal(
            np.zeros((2, 10), dtype=np.float32),
            [np.arange(5), np.arange(5)],
            np.zeros((2, 5), dtype=np.float32),
            [{"r6_test_tracks": {1}}, {"r6_test_tracks": {2}}],
            np.arange(10, dtype=np.int64),
            is_r6=True,
            held_r6_indices=None,
        )

    # 4b: train_stage2_ranker(X_val=None) must NOT revert to epoch-0 weights
    rng = np.random.default_rng(7)
    X = rng.standard_normal((8, 16, 12)).astype(np.float32)
    Y = np.zeros((8, 16), dtype=np.float32)
    Y[:, :2] = 1.0
    A = np.tile(np.arange(16, dtype=np.int64), (8, 1))
    m = STRMStage2Ranker(12, d_model=16, n_steps=2, use_set_context=True)
    init_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    m_tr, _ = train_stage2_ranker(m, X, Y, A, X_val=None, y_val=None, epochs=3, batch_size=4, lr=1e-2, seed=7, device="cpu")
    max_delta = max(float((m_tr.state_dict()[k] - init_state[k]).abs().max().item()) for k in init_state)
    assert max_delta > 1e-4, f"train_stage2_ranker(X_val=None) reverted to epoch-0 weights (max_delta={max_delta})"

    # 4c: STRMStage2Ranker masks cand_arts < 0 padded slots in global context softmax
    torch.manual_seed(7)
    strm = STRMStage2Ranker(8, d_model=16, n_steps=2, use_set_context=True).eval()
    x1 = torch.randn(2, 10, 8)
    x2 = x1.clone()
    x2[:, 7:, :] = 1e3  # Extreme garbage in padded slots 7..9
    arts_pad = torch.tensor([[0, 1, 2, 3, 4, 5, 6, -1, -1, -1], [0, 0, 1, 2, 3, 4, 5, -1, -1, -1]])
    with torch.no_grad():
        o1 = strm(x1, cand_arts=arts_pad)[:, :7]
        o2 = strm(x2, cand_arts=arts_pad)[:, :7]
    assert float((o1 - o2).abs().max().item()) < 1e-5, "Padded cand_arts < 0 leaked into STRM global context!"


# ---------------------------------------------------------------------------
# Adversarial Gate 3d843e45 Regression Tests (Blockers 1 & 2)
# ---------------------------------------------------------------------------


def test_trajectory_delta_unified_onto_cfg_and_v22_zero_init() -> None:
    """Blocker 1: trajectory_delta controls unify onto self.cfg.use_trajectory_delta for v2.1 and v2.2."""
    cfg_v21 = _tiny_v2_cfg(with_teacher_heads=False)
    m21 = EncoderV2Base(cfg_v21).eval()
    assert not hasattr(m21, "_use_trajectory_delta"), "Split _use_trajectory_delta flag must be removed"
    assert m21.cfg.use_trajectory_delta is True
    assert m21.trajectory_delta_enabled is True
    assert m21.is_trajectory_delta_untrained() is True

    m21.set_trajectory_delta_enabled(False)
    assert m21.cfg.use_trajectory_delta is False
    assert m21.trajectory_delta_enabled is False

    m21.set_trajectory_delta_enabled(True)
    assert m21.cfg.use_trajectory_delta is True
    m21.disable_trajectory_delta()
    assert m21.cfg.use_trajectory_delta is False
    assert m21.trajectory_delta_enabled is False
    assert float(m21.trajectory_delta[-1].weight.abs().max().item()) == 0.0

    # v2.2-style config (use_trajectory_delta=False -> zero-init output projection)
    cfg_v22 = _tiny_v2_cfg(with_teacher_heads=False)
    cfg_v22.use_trajectory_delta = False
    m22 = EncoderV2Base(cfg_v22).eval()
    assert m22.trajectory_delta_enabled is False
    assert m22.is_trajectory_delta_untrained() is True
    assert float(m22.trajectory_delta[-1].weight.abs().max().item()) == 0.0
    # Even if re-enabled with zero-init out_lin, is_trajectory_delta_untrained() still detects untrained head
    m22.set_trajectory_delta_enabled(True)
    assert m22.is_trajectory_delta_untrained() is True


def test_decode_chunk_to_stft_preserves_short_pad_and_contiguous_bands(tmp_path: Path) -> None:
    """Blocker 1: _decode_chunk_to_stft preserves both short_pad_mode and contiguous_energy_bands."""
    t_10s = 10 * SAMPLE_RATE
    t_grid = np.linspace(0.0, 10.0, t_10s, endpoint=False, dtype=np.float32)
    wav_10s = np.stack(
        [0.25 * np.sin(2.0 * np.pi * 220.0 * t_grid), 0.25 * np.cos(2.0 * np.pi * 660.0 * t_grid)],
        axis=0,
    )
    p_wav = tmp_path / "chunk_10s_stft.wav"
    sf.write(str(p_wav), wav_10s.T, SAMPLE_RATE)

    fe_tile_legacy, au_tile = _decode_chunk_to_stft(p_wav, short_pad_mode="tile", contiguous_energy_bands=False)
    fe_tile_contig, _ = _decode_chunk_to_stft(p_wav, short_pad_mode="tile", contiguous_energy_bands=True)
    fe_zero_legacy, au_zero = _decode_chunk_to_stft(p_wav, short_pad_mode="zero", contiguous_energy_bands=False)

    assert fe_tile_legacy.shape == fe_tile_contig.shape == fe_zero_legacy.shape
    assert fe_tile_legacy.shape[0] == 240 and au_tile.shape[1] == 4
    assert np.isfinite(fe_tile_legacy).all() and np.isfinite(fe_tile_contig).all()
    # Both knobs genuinely affect the extracted STFT features
    assert float(np.abs(fe_tile_legacy - fe_tile_contig).max()) > 1e-3
    assert float(np.abs(au_tile - au_zero).max()) > 1e-3


def test_phase8_wave2_audio_corr_penalty_identity_finite_and_penalizes_neg_corr() -> None:
    """Blocker 2 (wave-3 #10): audio_corr_penalty has finite grads at exact identity and penalizes negative corr."""

    class _TwoDirRanker(torch.nn.Module):
        def __init__(self, w0: float, w1: float) -> None:
            super().__init__()
            self.w0 = torch.nn.Parameter(torch.tensor(float(w0), dtype=torch.float32))
            self.w1 = torch.nn.Parameter(torch.tensor(float(w1), dtype=torch.float32))

        def forward(self, x: torch.Tensor, cand_arts: torch.Tensor | None = None, extra=None) -> torch.Tensor:
            del cand_arts, extra
            return self.w0 * x[:, :, 0] + self.w1 * x[:, :, 1]

    rng = np.random.default_rng(19)
    U, K, F_dim = 8, 16, 4
    X = rng.standard_normal((U, K, F_dim)).astype(np.float32)
    # Exact identity regime: xb[:, :, 0] == pure_aud_tr (previously caused sqrt(0) NaN gradient!)
    PA = X[:, :, 0].copy()
    Y = np.zeros((U, K), dtype=np.float32)
    Y[:, :2] = 1.0
    A = np.tile(np.arange(K, dtype=np.int64), (U, 1))

    # 1. Exact identity (w0=1.0, w1=0.0 => logits == xb0 == PA, corr=+1.0 > 0.05): finite grads & zero corr penalty
    m_id_pen, _ = train_stage2_ranker(
        _TwoDirRanker(1.0, 0.0), X, Y, A, pure_aud_tr=PA,
        cf_dropout_prob=0.0, audio_corr_penalty=5.0, audio_corr_floor=0.05,
        epochs=1, batch_size=U, lr=1e-2, weight_decay=0.0, seed=7, device="cpu",
    )
    m_id_no, _ = train_stage2_ranker(
        _TwoDirRanker(1.0, 0.0), X, Y, A, pure_aud_tr=PA,
        cf_dropout_prob=0.0, audio_corr_penalty=0.0, audio_corr_floor=0.05,
        epochs=1, batch_size=U, lr=1e-2, weight_decay=0.0, seed=7, device="cpu",
    )
    w0_id_pen, w1_id_pen = float(m_id_pen.w0.item()), float(m_id_pen.w1.item())
    w0_id_no, w1_id_no = float(m_id_no.w0.item()), float(m_id_no.w1.item())
    assert np.isfinite(w0_id_pen) and np.isfinite(w1_id_pen)
    assert abs(w0_id_pen - w0_id_no) < 1e-6 and abs(w1_id_pen - w1_id_no) < 1e-6

    # 2. Anti-audio targets (positives at lowest PA): penalty=0 pushes w0 negative, while audio_corr_penalty=5.0 pushes w0 strictly higher!
    Y_anti = np.zeros((U, K), dtype=np.float32)
    for ui in range(U):
        Y_anti[ui, np.argsort(PA[ui])[:2]] = 1.0
    m_neg_pen, _ = train_stage2_ranker(
        _TwoDirRanker(-0.5, 1.0), X, Y_anti, A, pure_aud_tr=PA,
        cf_dropout_prob=0.0, audio_corr_penalty=5.0, audio_corr_floor=0.05,
        epochs=3, batch_size=U, lr=5e-2, weight_decay=0.0, seed=7, device="cpu",
    )
    m_neg_no, _ = train_stage2_ranker(
        _TwoDirRanker(-0.5, 1.0), X, Y_anti, A, pure_aud_tr=PA,
        cf_dropout_prob=0.0, audio_corr_penalty=0.0, audio_corr_floor=0.05,
        epochs=3, batch_size=U, lr=5e-2, weight_decay=0.0, seed=7, device="cpu",
    )
    w0_neg_pen = float(m_neg_pen.w0.item())
    w0_neg_no = float(m_neg_no.w0.item())
    assert np.isfinite(w0_neg_pen)
    assert w0_neg_pen > w0_neg_no + 1e-2, f"Negative audio corr was not penalized upward: pen={w0_neg_pen} vs no={w0_neg_no}"
