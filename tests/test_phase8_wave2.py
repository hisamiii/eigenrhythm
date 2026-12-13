"""Unit & mechanical bug-gate invariant tests for promoted Phase 8 Wave 2A winners."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.external_lb_cf import build_external_rdlae_fease_cf_pairs_and_svd
from eigenrhythm.model.phase8_wave1 import (
    WAVE1_CF_FEATURE_INDICES,
    WAVE1_S2_CLEAN_FEATURES,
)
from eigenrhythm.model.phase8_wave2 import (
    DealRank16x32Ranker,
    MiniTastePFNRanker,
    MiniWHALERanker,
    STRMStage2Ranker,
    build_pair_sims_coord_free,
    compute_kra_event_weights,
    fast_cap_feasible_lambdarank_loss,
    solve_kra_temporal_ridge,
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
    arts = np.concatenate([
        np.arange(100),
        np.repeat(np.arange(100, 200), 2),
        np.repeat(np.arange(200, 210), 20),
    ]).astype(np.int64)
    N = len(arts)
    U = 40
    tr = rng.standard_normal((U, N)).astype(np.float32)
    ar = rng.standard_normal((U, N)).astype(np.float32)
    ar[:, arts >= 200] *= 2.3
    ar[:, arts < 100] *= 0.5
    comb = combine_track_and_artist_coherence(tr, ar, arts, beta=0.45, tau=0.0, variance_preserve=True)
    sd_d1 = float(comb[:, arts < 100].std())
    sd_d20 = float(comb[:, arts >= 200].std())
    assert abs(sd_d20 / max(sd_d1, 1e-6) - 1.0) < 0.12


def test_w1_bug3_fease_c0_zero_zero_leakage(tmp_path: Path) -> None:
    """W1-BUG-3: FEASE with l3ae_support_c0=0.0 must zero F_np[~allow_track] (0.0 diff on held audio)."""
    rng = np.random.default_rng(7)
    n_tracks, n_artists, n_users = 80, 20, 120
    arts = np.arange(n_tracks, dtype=np.int32) % n_artists
    excl_a = {0, 5, 11}
    held_m = np.isin(arts, list(excl_a))
    t_ptr, t_idx, t_cnt = [0], [], []
    a_ptr, a_idx, a_cnt = [0], [], []
    for _ in range(n_users):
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


def test_promoted_wave2a_stage2_winners_strm_pfn_whale_dealrank() -> None:
    torch.manual_seed(7)
    B, K, F_dim = 4, 24, 16  # K < 32 tests DealRank small-K guard (`W2A-BUG-4`)
    x = torch.randn(B, K, F_dim)
    arts = torch.randint(0, 10, (B, K))
    y = torch.zeros(B, K)
    y[:, :3] = torch.tensor([3.0, 1.0, 1.0])

    strm_set = STRMStage2Ranker(F_dim, d_model=16, n_steps=2, use_set_context=True)
    out_s = strm_set(x, cand_arts=arts)
    assert out_s.shape == (B, K) and torch.isfinite(out_s).all()

    strm_pt = STRMStage2Ranker(F_dim, d_model=16, n_steps=2, use_set_context=False)
    assert strm_pt(x).shape == (B, K)

    # Coordinate-free pair_sims builder + MiniTastePFNRanker
    rng = np.random.default_rng(7)
    N = 64
    embs = {k: rng.standard_normal((N, 16)).astype(np.float32) for k in ("cf", "mu", "c2", "mert")}
    cands = np.tile(np.arange(K, dtype=np.int64), (B, 1))
    h_idx = np.tile(np.arange(10, dtype=np.int32), (B, 1))
    h_w = np.ones((B, 10), dtype=np.float32)
    h_mask = np.ones((B, 10), dtype=bool)
    ps = build_pair_sims_coord_free(cands, h_idx, h_w, h_mask, embs, device="cpu")
    assert ps.shape == (B, K, 10, 5)
    pfn = MiniTastePFNRanker(F_dim, pair_dim=5, d_model=16, n_heads=4, hidden_dim=16)
    assert pfn(x, pair_sims=torch.from_numpy(ps), u_hist_mask=torch.from_numpy(h_mask)).shape == (B, K)

    whale = MiniWHALERanker(F_dim, d_emb=16, n_fm=8)
    assert whale(x).shape == (B, K)

    dr = DealRank16x32Ranker(F_dim, d_model=16, n_heads=4, n_buckets=4, bucket_size=12)
    assert dr(x).shape == (B, K) and torch.isfinite(dr(x)).all()

    loss_lr = fast_cap_feasible_lambdarank_loss(out_s, y, arts, valid_mask=arts >= 0, cap=2)
    assert torch.isfinite(loss_lr) and loss_lr.item() > 0.0

    _, info = train_stage2_ranker(
        STRMStage2Ranker(F_dim, d_model=16, n_steps=2),
        x.numpy(), y.numpy(), arts.numpy(),
        X_val=x.numpy(), y_val=y.numpy(), cand_arts_val=arts.numpy(),
        cf_dropout_prob=0.2, epochs=2, batch_size=2, device="cpu",
    )
    assert info["n_train_users"] == B


def test_w2a_bug2_kra_temporal_drift_active_and_non_collapse() -> None:
    """W2A-BUG-2: KRA half_life_days stays active and recent shifted regime beats stale plays."""
    rng = np.random.default_rng(23)
    N, D = 200, 24
    E = rng.normal(size=(N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8

    base_v = E[0].copy()
    E_coh = (0.75 * base_v[None, :] + 0.25 * E).astype(np.float32)
    E_coh /= np.linalg.norm(E_coh, axis=1, keepdims=True) + 1e-8
    idxs = rng.integers(0, N, size=1000)
    ts = np.linspace(0.0, 365.0 * 86400.0, 1000)
    _, _, en_short = compute_kra_event_weights(E_coh, idxs, ts, half_life_days=14.0, shift_forget_gamma=1.0, static_floor=0.05)
    _, _, en_long = compute_kra_event_weights(E_coh, idxs, ts, half_life_days=1e6, shift_forget_gamma=1.0, static_floor=0.05)
    assert en_long > en_short * 2.0
    assert en_short > 50.0

    v_old = np.zeros(D, dtype=np.float32)
    v_old[0] = 1.0
    v_new = np.zeros(D, dtype=np.float32)
    v_new[1] = 1.0
    E_kra = np.vstack([np.tile(v_old, (40, 1)), np.tile(v_new, (20, 1))])
    E_kra += rng.normal(scale=0.05, size=E_kra.shape).astype(np.float32)
    E_kra /= np.linalg.norm(E_kra, axis=1, keepdims=True) + 1e-8
    ts_s = np.concatenate([np.arange(40) * 86400.0, (120.0 + np.arange(20)) * 86400.0])
    w_kra = solve_kra_temporal_ridge(E_kra, np.arange(60), ts_s, half_life_days=14.0, shift_forget_gamma=1.5, static_floor=0.10, cutoff_ts=141.0 * 86400.0)
    assert float(np.dot(w_kra, v_new)) > float(np.dot(w_kra, v_old))
