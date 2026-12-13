"""Unit & mechanical bug-gate invariant tests for Phase 8 Wave 1 fixes + Wave 2A architectures."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.external_lb_cf import build_external_rdlae_fease_cf_pairs_and_svd
from eigenrhythm.model.phase8_wave1 import (
    WAVE1_CF_FEATURE_INDICES,
    WAVE1_S2_CLEAN_FEATURES,
    XViewRankFuser,
    decoupled_within_artist_pick,
    entmax15_fenchel_young_loss,
)
from eigenrhythm.model.phase8_wave2 import (
    DealRank16x32Ranker,
    GemiRecDictionary,
    MiniTastePFNRanker,
    MiniWHALERanker,
    MoiraiQuantileGloP,
    PolyNSDSheafDiffusion,
    ReliabilityGaussianPoEGater,
    SimFSQEngramCFResidual,
    Stage2MemoryRanker,
    STRMStage2Ranker,
    Taste2LoRAStage2Ranker,
    UltraMemV2ResMemCFResidual,
    anchor_qe_prf_score,
    compute_kra_event_weights,
    condorcet_nash_select,
    fast_cap_feasible_lambdarank_loss,
    moirai_pinball_aux_loss,
    score_multi_hypothesis_lse,
    solve_kra_temporal_ridge,
    train_meanflow_diffcold,
    train_stage2_ranker,
)
from eigenrhythm.model.unified_v3 import combine_track_and_artist_coherence


def test_w1_bug1_cf_dropout_masks_all_cf_proxies() -> None:
    """W1-BUG-1: WAVE1_CF_FEATURE_INDICES must mask post_t_stat_z, stage1_gap_top1, post_sigma_z, etc."""
    masked = {WAVE1_S2_CLEAN_FEATURES[i] for i in WAVE1_CF_FEATURE_INDICES}
    for req in ("post_t_stat_z", "stage1_gap_top1", "post_sigma_z", "ridge_view_std", "within_art_rank_inv"):
        assert req in masked, f"Missing CF proxy {req} in WAVE1_CF_FEATURE_INDICES"


def test_w1_bug1_cf_dropout_masks_pair_sims_cf_channel() -> None:
    """#568 fix: cf_dropout_prob=1.0 must zero pair_sims[..., 0] (CF cosine) while preserving audio channels."""
    seen_cf_max = []
    seen_aud_min = []

    class _SpyPFN(torch.nn.Module):
        accepts_extra_kwargs = True

        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Linear(43, 1)

        def forward(
            self,
            x: torch.Tensor,
            cand_arts: torch.Tensor | None = None,
            pair_sims: torch.Tensor | None = None,
            u_hist_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self.training and pair_sims is not None:
                seen_cf_max.append(float(pair_sims[..., 0].abs().max().item()))
                seen_aud_min.append(float(pair_sims[..., 1:].abs().max().item()))
            return self.w(x).squeeze(-1)

    rng = np.random.default_rng(11)
    B, K, L_h = 8, 24, 6
    X = rng.standard_normal((B, K, 43)).astype(np.float32)
    Y = np.zeros((B, K), dtype=np.float32)
    Y[:, :2] = 1.0
    A = np.tile(np.arange(K, dtype=np.int64), (B, 1))
    PA = rng.standard_normal((B, K)).astype(np.float32)
    ps = np.ones((B, K, L_h, 5), dtype=np.float32) * 0.75
    hm = np.ones((B, L_h), dtype=bool)
    train_stage2_ranker(
        _SpyPFN(),
        X, Y, A, pure_aud_tr=PA,
        extra_tr={"pair_sims": ps, "u_hist_mask": hm},
        cf_dropout_prob=1.0, epochs=1, batch_size=8, seed=11, device="cpu",
    )
    assert seen_cf_max and max(seen_cf_max) == 0.0, f"CF channel leaked through pair_sims: {seen_cf_max}"
    assert seen_aud_min and min(seen_aud_min) > 0.5, f"Audio channels should remain intact: {seen_aud_min}"


def test_w1_bug2_depth_conditioned_variance_preserve() -> None:
    """W1-BUG-2: Depth-1 and Depth-16+ artists must share matched std after variance_preserve LOO."""
    rng = np.random.default_rng(7)
    # Construct catalog with 100 depth-1 artists, 100 depth-2 artists, and 10 depth-20 artists
    arts = np.concatenate([
        np.arange(100),
        np.repeat(np.arange(100, 200), 2),
        np.repeat(np.arange(200, 210), 20),
    ]).astype(np.int64)
    N = len(arts)
    U = 40
    tr = rng.standard_normal((U, N)).astype(np.float32)
    # Simulate 2.3x depth std inflation in raw ar_scores on depth-20 artists!
    ar = rng.standard_normal((U, N)).astype(np.float32)
    ar[:, arts >= 200] *= 2.3
    ar[:, arts < 100] *= 0.5
    comb = combine_track_and_artist_coherence(tr, ar, arts, beta=0.45, tau=0.0, variance_preserve=True)
    sd_d1 = float(comb[:, arts < 100].std())
    sd_d20 = float(comb[:, arts >= 200].std())
    assert abs(sd_d20 / max(sd_d1, 1e-6) - 1.0) < 0.12, f"Depth std inflation remained: d1={sd_d1:.3f}, d20={sd_d20:.3f}"


def test_w1_bug3_fease_c0_zero_zero_leakage(tmp_path: Path) -> None:
    """W1-BUG-3: FEASE with l3ae_support_c0=0.0 must zero F_np[~allow_track] (0.0 diff on held audio)."""
    rng = np.random.default_rng(7)
    n_tracks, n_artists, n_users = 80, 20, 120
    arts = np.arange(n_tracks, dtype=np.int32) % n_artists
    excl_a = {0, 5, 11}
    held_m = np.isin(arts, list(excl_a))
    t_ptr, t_idx, t_cnt = [0], [], []
    a_ptr, a_idx, a_cnt = [0], [], []
    for u in range(n_users):
        picks = np.sort(rng.choice(n_tracks, size=10, replace=False))
        cnts = rng.integers(1, 5, size=10)
        t_idx.extend(picks.tolist())
        t_cnt.extend(cnts.tolist())
        t_ptr.append(len(t_idx))
        ua = np.unique(arts[picks])
        a_idx.extend(ua.tolist())
        a_cnt.extend(np.ones(len(ua), dtype=int).tolist())
        a_ptr.append(len(a_idx))
    p_npz = tmp_path / "ext.npz"
    np.savez(
        p_npz,
        t_ptr=np.array(t_ptr, dtype=np.int64), t_idx=np.array(t_idx, dtype=np.int32), t_cnt=np.array(t_cnt, dtype=np.int32),
        a_ptr=np.array(a_ptr, dtype=np.int64), a_idx=np.array(a_idx, dtype=np.int32), a_cnt=np.array(a_cnt, dtype=np.int32),
        track_artist_id=arts, meta_json=np.frombuffer(json.dumps({"n_tracks": n_tracks}).encode("utf-8"), dtype=np.uint8),
    )
    aud = rng.standard_normal((n_tracks, 32)).astype(np.float32)
    aud /= np.linalg.norm(aud, axis=1, keepdims=True)
    aud_c = aud.copy()
    aud_c[held_m] = -aud_c[held_m] * 5.0 + 3.0
    o1 = build_external_rdlae_fease_cf_pairs_and_svd(
        p_npz, audio_side_features=aud, exclude_artist_ids=excl_a,
        ease_l2=10.0, deql_b=0.25, fease_gamma=0.25, l3ae_support_c0=0.0,
        use_artist_graph=False, woodbury_rank=16, top_k_per_track=10, svd_dim=16, seed=7,
    )
    o2 = build_external_rdlae_fease_cf_pairs_and_svd(
        p_npz, audio_side_features=aud_c, exclude_artist_ids=excl_a,
        ease_l2=10.0, deql_b=0.25, fease_gamma=0.25, l3ae_support_c0=0.0,
        use_artist_graph=False, woodbury_rank=16, top_k_per_track=10, svd_dim=16, seed=7,
    )
    assert float(np.max(np.abs(o1["svd_target"] - o2["svd_target"]))) < 1e-5


def test_w1_fk1_entmax15_fenchel_young_live_gradients() -> None:
    """W1-FK-1: Fenchel-Young 1.5-Entmax loss must have live gradients even for hard/zero-prob positives."""
    torch.manual_seed(7)
    B = 256
    za = torch.nn.functional.normalize(torch.randn(B, 128), dim=-1)
    zb = torch.nn.functional.normalize(0.05 * za + math.sqrt(1.0 - 0.0025) * torch.randn(B, 128), dim=-1)
    sim = (za @ zb.T) * 14.0
    sim.requires_grad_(True)
    loss = entmax15_fenchel_young_loss(sim, torch.arange(B))
    loss.backward()
    zero_grad_frac = float((sim.grad.diagonal() == 0.0).float().mean().item())
    assert zero_grad_frac < 0.01, f"Fenchel-Young had dead gradients: {zero_grad_frac:.3f}"


def test_w1_fk2_xviewrank_unbiased_under_null() -> None:
    """W1-FK-2: Unbiased XViewRank overlap bonuses must stay near 0.0 under random null targets."""
    rng = np.random.default_rng(7)
    U, N = 80, 600
    views = [rng.standard_normal((U, N)).astype(np.float32) for _ in range(4)]
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    null_tgts = [set(rng.choice(N, size=5, replace=False).tolist()) for _ in range(U)]
    fuser = XViewRankFuser.fit(views, null_tgts, pools, k_overlap=100, k_sample=150, l2_reg=50.0, bonus_shrink=50.0)
    assert abs(float(np.mean(fuser.overlap_bonus[1:]))) < 0.05


def test_w1_bug6_within_artist_two_track_no_degeneracy() -> None:
    """W1-BUG-6: Global-pool z-scoring must let strong audio advantage win on 2-track artists for w<0.5."""
    disc = np.array([10.0, 9.99, 5.0, 4.0], dtype=np.float32)
    pure_aud = np.array([-5.0, +5.0, 0.0, 0.0], dtype=np.float32)
    arts = np.array([0, 0, 1, 2], dtype=np.int64)
    picked = decoupled_within_artist_pick(disc, pure_aud, np.arange(4), arts, top_k=2, max_per_artist=1, w_within_audio=0.35)
    assert int(picked[0]) == 1


def test_reliability_poe_soft_renorm_and_complete_broken_q() -> None:
    """Soft PoE gating must smoothly re-normalize to 1 with zero hard zeroing and shuffle all signals in Broken-Q."""
    rng = np.random.default_rng(7)
    U, N, V = 16, 40, 4
    views = [rng.normal(size=(U, N)).astype(np.float32) for _ in range(V)]
    u_ctx = rng.normal(size=(U, 5)).astype(np.float32)
    i_ctx = rng.normal(size=(N, 6)).astype(np.float32)

    gater = ReliabilityGaussianPoEGater(V, 5, 6, hidden_dim=16)
    vs_t = torch.from_numpy(np.stack(views, axis=-1))
    w = gater.compute_weights(vs_t, torch.from_numpy(u_ctx), torch.from_numpy(i_ctx))
    assert w.shape == (U, N, V)
    assert torch.all(w > 0.0), "Soft PoE must never hard-zero views"
    assert torch.allclose(w.sum(dim=-1), torch.ones(U, N), atol=1e-5)

    sc_clean, stats = gater.score_full_catalog(views, u_ctx, i_ctx, shuffle_reliability=False)
    sc_bq, _ = gater.score_full_catalog(views, u_ctx, i_ctx, shuffle_reliability=True, seed=13)
    assert sc_clean.shape == (U, N) and sc_bq.shape == (U, N)
    assert abs(sum(stats["mean_weights"]) - 1.0) < 1e-3


def test_polynsd_chebyshev_sheaf_symmetry_and_shape() -> None:
    rng = np.random.default_rng(11)
    N, D = 60, 32
    embs = []
    for _ in range(4):
        E = rng.normal(size=(N, D)).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
        embs.append(E)
    sheaf = PolyNSDSheafDiffusion.build_from_views(embs, k_nn=8, mutual=True, use_dbsn=True, seed=11)
    P = sheaf.P_combined
    assert P.shape == (N, N)
    diff_sym = np.abs((P - P.T).data).max() if (P - P.T).nnz > 0 else 0.0
    assert diff_sym < 1e-5
    S = rng.normal(size=(10, N)).astype(np.float32)
    S_diff = sheaf.diffuse_scores(S)
    assert S_diff.shape == (10, N) and np.isfinite(S_diff).all()


def test_w2a_fk1_engram_slot_utilization_and_ultramem() -> None:
    """W2A-FK-1: SimFSQEngramCFResidual must achieve >85% active slot utilization on unit-norm 448-d audio."""
    torch.manual_seed(7)
    x_unit = torch.nn.functional.normalize(torch.randn(8000, 448), dim=-1)
    eng = SimFSQEngramCFResidual(448, 64, n_slots=1024, n_heads=4, seed=7)
    util = eng.measure_slot_utilization(x_unit)
    assert util > 0.85, f"SimFSQ codebook collapse: only {100.0 * util:.1f}% active slots!"
    r_e, aux_e = eng(x_unit[:16])
    um = UltraMemV2ResMemCFResidual(448, 64, grid_m=16, key_dim=16, val_dim=16, top_k=4)
    r_u, aux_u = um(x_unit[:16])
    assert r_e.shape == (16, 64) and r_u.shape == (16, 64)
    assert torch.isfinite(aux_e) and torch.isfinite(aux_u)

    xb = torch.randn(4, 30, 16)
    for mode in ("engram", "ultramem_resmem"):
        m = Stage2MemoryRanker(16, mode=mode, n_slots=64, hidden_dim=16, seed=7)
        logits, aux = m(xb)
        assert logits.shape == (4, 30) and torch.isfinite(logits).all()


def test_a11_strm_a09_lora_a10_pfn_whale_a50_dealrank_moirai() -> None:
    torch.manual_seed(7)
    B, K, F_dim = 4, 24, 16  # Note K < 32 tests DealRank small-K guard (`W2A-BUG-4`)!
    x = torch.randn(B, K, F_dim)
    arts = torch.randint(0, 10, (B, K))
    y = torch.zeros(B, K)
    y[:, :3] = torch.tensor([3.0, 1.0, 1.0])

    strm = STRMStage2Ranker(F_dim, d_model=16, n_steps=3, use_set_context=True)
    out_s = strm(x, cand_arts=arts)
    assert out_s.shape == (B, K) and torch.isfinite(out_s).all()

    hs = torch.randn(B, 10, 8)
    hm = torch.ones(B, 10, dtype=torch.bool)
    lora = Taste2LoRAStage2Ranker(F_dim, hist_feat_dim=8, hidden_dim=16, lora_rank=4, n_slots=2)
    out_l, aux_l = lora(x, u_hist_stats=hs, u_hist_mask=hm)
    assert out_l.shape == (B, K) and aux_l.item() >= 0.0

    ps = torch.randn(B, K, 10, 5)
    pfn = MiniTastePFNRanker(F_dim, pair_dim=5, d_model=16, n_heads=4, hidden_dim=16)
    assert pfn(x, pair_sims=ps, u_hist_mask=hm).shape == (B, K)
    whale = MiniWHALERanker(F_dim, d_emb=16, n_fm=8)
    assert whale(x).shape == (B, K)

    dr = DealRank16x32Ranker(F_dim, d_model=16, n_heads=4, n_buckets=4, bucket_size=12)
    assert dr(x).shape == (B, K) and torch.isfinite(dr(x)).all()

    mq = MoiraiQuantileGloP(F_dim, hidden_dim=16, upside_c=0.1, downside_d=0.1)
    qs = mq.predict_quantiles(x)
    assert qs.shape == (B, K, 5)
    assert torch.all(qs[:, :, 1:] >= qs[:, :, :-1] - 1e-5)
    loss_p = moirai_pinball_aux_loss(mq, x, y, mq(x), arts >= 0)
    assert torch.isfinite(loss_p)

    loss_lr = fast_cap_feasible_lambdarank_loss(out_s, y, arts, valid_mask=arts >= 0, cap=2)
    assert torch.isfinite(loss_lr) and loss_lr.item() > 0.0

    _, info = train_stage2_ranker(
        STRMStage2Ranker(F_dim, d_model=16, n_steps=2),
        x.numpy(), y.numpy(), arts.numpy(),
        X_val=x.numpy(), y_val=y.numpy(), cand_arts_val=arts.numpy(),
        cf_dropout_prob=0.2, epochs=2, batch_size=2, device="cpu",
    )
    assert info["n_train_users"] == B


def test_w2a_fk2_diffcold_flow_diversity() -> None:
    """W2A-FK-2: Flow-matching DiffCold M=4 hypotheses must remain multimodal (pairwise cos < 0.70)."""
    rng = np.random.default_rng(19)
    N, Dc, Dt = 96, 24, 32
    cond = rng.normal(size=(N, Dc)).astype(np.float32)
    # Bimodal target: same condition maps to +/- random scene mode
    base_dir = rng.normal(size=(N, Dt)).astype(np.float32)
    mode_dir = rng.normal(size=(N, Dt)).astype(np.float32)
    tgt = base_dir + rng.choice([-1.0, 1.0], size=(N, 1)).astype(np.float32) * mode_dir
    tgt /= np.linalg.norm(tgt, axis=1, keepdims=True) + 1e-8

    mf, _ = train_meanflow_diffcold(cond, tgt, hidden_dim=48, epochs=12, batch_size=32, noise_scale=0.85, device="cpu")
    hyps = mf.sample_hypotheses(cond, n_hyp=4, n_ode_steps=4, noise_scale=0.85, device="cpu")
    assert hyps.shape == (N, 4, Dt)
    pw = [float(np.mean(np.sum(hyps[:, i] * hyps[:, j], axis=1))) for i in range(4) for j in range(i + 1, 4)]
    assert float(np.mean(pw)) < 0.70, f"DiffCold mode collapse: pairwise cos = {np.mean(pw):.4f}"
    W_u = rng.normal(size=(5, Dt)).astype(np.float32)
    sc = score_multi_hypothesis_lse(W_u, hyps, tau=0.15)
    assert sc.shape == (5, N) and np.isfinite(sc).all()


def test_w2a_bug2_kra_half_life_active_and_non_collapse() -> None:
    """W2A-BUG-2: KRA half_life_days must stay active (not wiped out by shift_pen) and preserve eff_n."""
    rng = np.random.default_rng(23)
    N, D = 200, 24
    E = rng.normal(size=(N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    arts = np.arange(N, dtype=np.int64) % 20
    W_u = rng.normal(size=(4, D)).astype(np.float32)
    seen = [np.zeros(N, dtype=bool) for _ in range(4)]
    pop = rng.integers(1, 100, size=N).astype(np.float64)

    W_prf, alphas = anchor_qe_prf_score(E, W_u, seen, pop, top_m=8, alpha_max=0.25)
    assert W_prf.shape == (4, D) and np.all((alphas >= 0.0) & (alphas <= 0.25 + 1e-6))

    sel = condorcet_nash_select(rng.normal(size=N), rng.normal(size=N), rng.normal(size=N), np.arange(N), E, arts, user_history_emb=E[:12], top_k=10, max_per_artist=2)
    assert len(sel) == 10 and np.unique(arts[sel], return_counts=True)[1].max() <= 2

    # Check KRA on 1000 coherent-regime events over 365 days: hl=14d vs hl=1000000d must produce genuinely different eff_n!
    base_v = E[0].copy()
    E_coh = (0.75 * base_v[None, :] + 0.25 * E).astype(np.float32)
    E_coh /= np.linalg.norm(E_coh, axis=1, keepdims=True) + 1e-8
    idxs = rng.integers(0, N, size=1000)
    ts = np.linspace(0.0, 365.0 * 86400.0, 1000)
    _, _, en_short = compute_kra_event_weights(E_coh, idxs, ts, half_life_days=14.0, shift_forget_gamma=1.0, static_floor=0.05)
    _, _, en_long = compute_kra_event_weights(E_coh, idxs, ts, half_life_days=1e6, shift_forget_gamma=1.0, static_floor=0.05)
    assert en_long > en_short * 2.0, f"half_life_days wiped out: short={en_short:.1f}, long={en_long:.1f}"
    assert en_short > 50.0, f"KRA eff_n collapsed too aggressively: {en_short:.1f}"

    # Regime shift test: recent shifted plays beat stale plays
    v_old = np.zeros(D, dtype=np.float32); v_old[0] = 1.0
    v_new = np.zeros(D, dtype=np.float32); v_new[1] = 1.0
    E_kra = np.vstack([np.tile(v_old, (40, 1)), np.tile(v_new, (20, 1))])
    E_kra += rng.normal(scale=0.05, size=E_kra.shape).astype(np.float32)
    E_kra /= np.linalg.norm(E_kra, axis=1, keepdims=True) + 1e-8
    ts_s = np.concatenate([np.arange(40) * 86400.0, (120.0 + np.arange(20)) * 86400.0])
    w_kra = solve_kra_temporal_ridge(E_kra, np.arange(60), ts_s, half_life_days=14.0, shift_forget_gamma=1.5, static_floor=0.10, cutoff_ts=141.0 * 86400.0)
    assert float(np.dot(w_kra, v_new)) > float(np.dot(w_kra, v_old))

    gd = GemiRecDictionary.fit(E, n_clusters=8, seed=7)
    sc_g = gd.score_secondary_modes(E, [(np.arange(15), np.ones(15, dtype=np.float32))], min_plays=2, coh_thresh=0.1)
    assert sc_g.shape == (1, N) and np.isfinite(sc_g).all()
