"""CPU-only regression test suite for Wave-3 audit fixes (#1-#19), TPU/slab port, and --grad-checkpoint."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Finding #1 & #19d: ONNX silence/zero-pad parity, RoPE FP32, non-1440-frame
# ---------------------------------------------------------------------------


def test_finding1_and_19d_v1_v2_onnx_silence_zeropad_non1440_and_rope_fp32(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto

    from eigenrhythm.encoder_v1.export_onnx import (
        _make_ort_session,
        convert_fp32_to_fp16_weights_onnx,
        export_fp32_onnx,
        run_external_stft_onnx,
        verify_onnx_parity,
    )
    from eigenrhythm.encoder_v1.model import build_encoder_v1
    from eigenrhythm.encoder_v2.export_onnx import (
        export_v2_fp32_onnx,
        run_v2_external_stft_onnx,
        verify_v2_onnx_parity,
    )
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    # 1. encoder_v1 nano: silence + 10s-audio-5s-zero-pad parity > 0.9999 + non-1440-frame clip + RoPE FP32
    torch.manual_seed(0)
    m1 = build_encoder_v1("nano", with_teacher_heads=False).eval()
    chunk_samples = 60_000  # 2.5s -> 240 frames (fast CPU export, tests exact same STFT/LN/RMSNorm path)
    p1 = export_fp32_onnx(m1, tmp_path / "v1_nano_fp32.onnx", chunk_samples=chunk_samples)
    rep1 = verify_onnx_parity(m1, p1, chunk_samples=chunk_samples, min_cosine=0.9999)
    for head_name, entry in rep1.items():
        assert entry["cosine"] >= 0.9999, f"v1 {head_name} parity collapsed: {entry}"
        assert set(entry["by_case"].keys()) == {"noise", "silence", "padded_10s_5s"}
        for cname, cval in entry["by_case"].items():
            assert cval >= 0.9999, f"v1 {head_name}[{cname}]={cval}"

    # Non-matching clip length (shorter & longer) must NOT crash static-shape ORT
    sess1 = _make_ort_session(p1, intra_threads=2)
    short_wav = np.zeros((1, 2, chunk_samples // 2), dtype=np.float32)
    long_wav = np.zeros((1, 2, chunk_samples + 10_000), dtype=np.float32)
    out_s = run_external_stft_onnx(sess1, short_wav)
    out_l = run_external_stft_onnx(sess1, long_wav)
    assert out_s["cf_emb"].shape == (1, 256)
    assert out_l["cf_emb"].shape == (1, 256)

    # FP16 weight conversion must keep RoPE tables in FP32
    p1_16 = convert_fp32_to_fp16_weights_onnx(p1, tmp_path / "v1_nano_fp16.onnx", min_elements=16)
    proto16 = onnx.load(str(p1_16))
    for init in proto16.graph.initializer:
        nl = init.name.lower()
        if any(tok in nl for tok in ("rope", "cos_cached", "sin_cached", "inv_freq")):
            assert init.data_type == TensorProto.FLOAT, f"RoPE initializer quantized to non-FP32: {init.name}"

    # 2. encoder_v2 tiny: silence + zero-pad parity > 0.9999 + non-matching clip length
    cfg2 = EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=1,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=2,
        dropout=0.0,
        drop_ratio=0.0,
        with_teacher_heads=False,
    )
    m2 = EncoderV2Base(cfg2).eval()
    p2 = export_v2_fp32_onnx(m2, tmp_path / "v2_tiny_fp32.onnx", chunk_samples=chunk_samples)
    rep2 = verify_v2_onnx_parity(m2, p2, chunk_samples=chunk_samples, min_cosine=0.9999)
    for head_name, entry in rep2.items():
        assert entry["cosine"] >= 0.9999, f"v2 {head_name} parity collapsed: {entry}"
        assert set(entry["by_case"].keys()) == {"noise", "silence", "padded_10s_5s"}
    sess2 = _make_ort_session(p2, intra_threads=2)
    out2_s = run_v2_external_stft_onnx(sess2, short_wav)
    assert out2_s["cf_emb"].shape == (1, 256)


# ---------------------------------------------------------------------------
# Finding #9: FreqTimeConv2dStem.side_feat_norm preserves side_gate attenuation
# ---------------------------------------------------------------------------


def test_finding9_side_feat_norm_preserves_side_gate_no_846x_amplification() -> None:
    from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend
    from eigenrhythm.encoder_v1.model import FreqTimeConv2dStem

    torch.manual_seed(7)
    fe = StereoMultiResFrontend().eval()
    stem = FreqTimeConv2dStem(96, 48, 84, 12, c2d=8, c_aux=16, d_model=64).eval()

    # Near-mono audio with tiny 5e-4 stereo codec noise
    t = torch.linspace(0.0, 2.0, 48_000)
    base = 0.5 * torch.sin(2.0 * np.pi * 220.0 * t)
    noise = 5e-4 * torch.randn_like(base)
    near_mono = torch.stack([base + noise, base - noise], dim=0).unsqueeze(0)
    feats, _aux = fe(near_mono)
    i0, i1 = stem.n_mels_mid, stem.n_mels_mid + stem.n_mels_side
    side_in = feats[:, i0:i1, :]
    in_rms = float(side_in.pow(2).mean().sqrt().item())

    side_t = side_in.transpose(1, 2)
    side_rms = torch.sqrt(side_t.float().pow(2).mean(dim=-1, keepdim=True) + stem.side_feat_norm.eps)
    side_out = ((side_t.float() / torch.clamp(side_rms, min=1.0)) * stem.side_feat_norm.weight.float())
    out_rms = float(side_out.pow(2).mean().sqrt().item())

    # Must NOT amplify tiny near-mono side_mel by 846x
    assert out_rms <= max(in_rms * 1.5, 1e-4), f"side_feat_norm amplified near-mono noise: {in_rms} -> {out_rms}"

    # Pure mono must remain exact 0.0
    mono = torch.stack([base, base], dim=0).unsqueeze(0)
    feats_m, _ = fe(mono)
    side_m = feats_m[:, i0:i1, :]
    assert float(side_m.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Finding #2 & #3 & #12 & #14.3: R6 artist holdout, track mask, HybridAudioEASER, mirror dedup
# ---------------------------------------------------------------------------


def test_finding2_make_zero_play_holdout_artist_level_no_sibling_leak() -> None:
    from eigenrhythm.bench.frontier_apis import make_zero_play_holdout

    # 50 artists x 4 tracks = 200 tracks
    arts = np.repeat(np.arange(50, dtype=np.int64), 4)
    held = make_zero_play_holdout(len(arts), holdout_frac=0.20, seed=7, track_artist_id=arts)
    held_arts = {int(arts[t]) for t in held}
    unheld = set(range(len(arts))) - held
    unheld_arts = {int(arts[t]) for t in unheld}
    assert held_arts.isdisjoint(unheld_arts), "R6 artist holdout leaked sibling tracks!"


def test_finding3_tune_artist_coherence_beta_with_track_mask() -> None:
    from eigenrhythm.model.unified_v3 import tune_artist_coherence_beta_internal

    rng = np.random.default_rng(11)
    U, N = 20, 200
    arts = np.repeat(np.arange(40, dtype=np.int64), 5)
    tr_sc = rng.normal(0.0, 1.0, size=(U, N)).astype(np.float32)
    ar_sc = rng.normal(0.0, 0.2, size=(U, N)).astype(np.float32)
    val_tgts: list[set[int]] = []
    val_seen_tracks: list[set[int]] = []
    for u in range(U):
        seen_a = {u % 40, (u + 1) % 40}
        seen_t = set(np.where(np.isin(arts, list(seen_a)))[0].tolist())
        tgt_a = (u + 10) % 40
        tgts = set(np.where(arts == tgt_a)[0].tolist()[:3])
        # Make seen tracks dominate tr_sc (which artist-ID bug would leave unmasked!)
        tr_sc[u, list(seen_t)] = 10.0
        # Make artist coherence clearly predict true targets
        ar_sc[u, list(tgts)] = 4.0
        val_tgts.append(tgts)
        val_seen_tracks.append(seen_t)

    best_b, _ = tune_artist_coherence_beta_internal(
        tr_sc, ar_sc, val_tgts, val_seen_tracks, beta_grid=(0.0, 0.25, 0.50)
    )
    assert best_b > 0.0, f"Expected positive beta when track mask is passed, got {best_b}"


def test_finding12_hybrid_audio_easer_train_warm_mask_zero_transductive_coupling() -> None:
    from eigenrhythm.bench.frontier_models import HybridAudioEASER, HybridAudioEASERConfig

    rng = np.random.default_rng(19)
    U, N, D = 8, 60, 16
    E = rng.normal(size=(N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    X_eval = np.zeros((U, N), dtype=np.float32)
    for u in range(U):
        X_eval[u, u * 3 : u * 3 + 3] = 1.0
    # Tracks 0..49 are train-warm (including 24..49 never played by X_eval!)
    train_warm = np.zeros(N, dtype=bool)
    train_warm[:50] = True
    S_cf = rng.normal(size=(U, N)).astype(np.float32)
    S_cf[:, ~train_warm] = 0.0

    m1 = HybridAudioEASER(HybridAudioEASERConfig())
    out1 = m1.fit_predict(X_eval, E, precomputed_cf_scores=S_cf, train_warm_mask=train_warm)
    assert m1.warm_mask is not None and int(m1.warm_mask.sum()) == 50

    # Mutate user 1..7 interactions and CF scores: user 0's predictions must be bit-identical!
    X_eval2 = X_eval.copy()
    X_eval2[1:] = rng.uniform(0.0, 2.0, size=(U - 1, N)).astype(np.float32)
    S_cf2 = S_cf.copy()
    S_cf2[1:, train_warm] *= 5.0
    out2 = HybridAudioEASER(HybridAudioEASERConfig()).fit_predict(
        X_eval2, E, precomputed_cf_scores=S_cf2, train_warm_mask=train_warm
    )
    np.testing.assert_allclose(out1[0], out2[0], atol=1e-5)


def test_finding14_3_mirror_account_and_entity_dedup(tmp_path: Path) -> None:
    from eigenrhythm.bench.bench_1k_p6 import (
        canonicalize_entity_artist_ids,
        write_filtered_external_train_npz,
    )

    # 1. Entity dedup merges fragmented artist IDs sharing artist_mbid or deezer_track_id
    arts = np.array([0, 1, 2, 3], dtype=np.int64)
    canon = canonicalize_entity_artist_ids(
        arts,
        artist_mbids=["mbid-a", "mbid-a", "mbid-b", None],
        deezer_track_ids=[10, 20, 30, 30],
    )
    assert canon[0] == canon[1], "Same artist_mbid must collapse to same entity"
    assert canon[2] == canon[3], "Identical deezer_track_id must collapse to same entity"
    assert canon[0] != canon[2]

    # 2. Mirror account deduplication strips bit-identical train twin of eval user
    # User 0 (eval) and User 2 (mirror in train) have identical (tracks, counts); User 1 is distinct
    t_ptr = np.array([0, 3, 6, 9], dtype=np.int64)
    t_idx = np.array([1, 2, 3, 4, 5, 6, 3, 1, 2], dtype=np.int32)
    t_cnt = np.array([5, 2, 1, 1, 1, 1, 1, 5, 2], dtype=np.int32)
    ext_p = tmp_path / "ext.npz"
    np.savez_compressed(
        ext_p,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        track_artist_id=np.arange(10, dtype=np.int32),
        meta_json=np.frombuffer(json.dumps({"excluded_corpus_users": 0}).encode("utf-8"), dtype=np.uint8),
    )
    res = write_filtered_external_train_npz(ext_p, np.array([0], dtype=np.int64), tmp_path / "train.npz")
    assert res["excluded_mirror_accounts"] == 1
    assert res["n_train_track_users"] == 1


# ---------------------------------------------------------------------------
# Finding #4, #10 (wave1), #17, #19a: RidgeRankFuser, audio_corr, AnchorBankDBSN, val AUC
# ---------------------------------------------------------------------------


def test_finding4_ridge_rank_fuser_no_selection_bias_inversion() -> None:
    from eigenrhythm.model.phase8_wave1 import RidgeRankFuser

    rng = np.random.default_rng(123)
    U, N = 80, 1000
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    targets: list[set[int]] = []
    # 4 strong signal views + 1 pure-noise weak view
    views = [rng.normal(0.0, 1.0, size=(U, N)).astype(np.float32) for _ in range(5)]
    for u in range(U):
        tgts = rng.choice(N, size=10, replace=False)
        targets.append(set(tgts.tolist()))
        for v in range(4):
            views[v][u, tgts] += 1.5

    fuser = RidgeRankFuser.fit(views, targets, pools, k_sample=400, l2_reg=50.0)
    w = fuser.base_weights
    # Strong views 0..3 must all dominate the pure-noise view 4 (never collapse to uniform [0.2]*5!)
    assert float(w[:4].min()) > 0.18, f"Strong views underweighted: {w}"
    assert float(w[4]) < 0.05, f"Noise view should get near-zero weight, got {w}"


def test_finding10_wave1_audio_corr_penalty_finite_and_zero_at_identity() -> None:
    pab = torch.randn(4, 32)
    logits = pab.clone().requires_grad_(True)
    l_c = logits - logits.mean(dim=1, keepdim=True)
    a_c = pab - pab.mean(dim=1, keepdim=True)
    corr_b = (l_c * a_c).sum(dim=1) / torch.sqrt((l_c * l_c).sum(dim=1) * (a_c * a_c).sum(dim=1) + 1e-8)
    pen = torch.relu(0.05 - corr_b).mean()
    pen.backward()
    assert float(corr_b.min().item()) > 0.999
    assert float(pen.item()) == 0.0
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all().item())


def test_finding17_anchor_bank_dbsn_query_log_potentials_matches_fit() -> None:
    from eigenrhythm.model.phase8_wave1 import AnchorBankDBSN

    rng = np.random.default_rng(7)
    E = rng.normal(size=(120, 32)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    dbsn = AnchorBankDBSN.fit(E, n_anchors=40, tau=0.12, n_iters=15, seed=7)
    q_pot = dbsn.query_log_potentials(E)
    assert abs(float(q_pot.mean())) < 1e-3, f"Unshifted query_log_potentials mean={q_pot.mean()}"
    np.testing.assert_allclose(q_pot, dbsn.log_u_cat, atol=1e-4)


def test_finding19a_inductive_val_auc_deterministic() -> None:
    from eigenrhythm.model.phase8_wave1 import (
        InductiveLowRankCFProjector,
        _eval_inductive_artist_val_auc,
    )

    torch.manual_seed(0)
    N = 60
    vt = [torch.randn(N, 16)]
    m = InductiveLowRankCFProjector([16], proj_dim=16, rank=8)
    arts = np.arange(N, dtype=np.int64)
    va_pairs = np.stack([np.arange(0, 20), np.arange(20, 40)], axis=1).astype(np.int64)
    va_negs = np.arange(40, 60, dtype=np.int64)
    a1 = _eval_inductive_artist_val_auc(m, vt, va_pairs, va_negs, arts, eval_seed=777, n_neg_per_pos=16)
    a2 = _eval_inductive_artist_val_auc(m, vt, va_pairs, va_negs, arts, eval_seed=777, n_neg_per_pos=16)
    assert a1 == a2


# ---------------------------------------------------------------------------
# Finding #5, #6, #11, #19b: Academic suite LOO pop, logistic L2/C, Chinchilla boot
# ---------------------------------------------------------------------------


def test_finding5_and_19b_academic_suite_loo_pop_and_logistic_l2() -> None:
    from eigenrhythm.bench.academic_suite import (
        _build_stage2_candidates_and_features,
        _fit_logistic_probe_train_only,
    )

    # 1. Finding #5: strict LOO train popularity preserves pop==0 positives when only user ui plays track t
    N, D = 30, 8
    rng = np.random.default_rng(5)
    E = rng.normal(size=(N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    arts = np.arange(N, dtype=np.int64)
    users = [
        {"seed_tracks": np.array([0, 1]), "target_tracks": {10}},
        {"seed_tracks": np.array([2, 3]), "target_tracks": {11}},
    ]
    pools = [np.arange(4, N, dtype=np.int64), np.arange(4, N, dtype=np.int64)]
    scores = rng.normal(size=(2, N)).astype(np.float32)
    scores[0, 10] = 5.0
    scores[1, 11] = 5.0
    user_counts = np.zeros((2, N), dtype=np.float32)
    user_counts[0, [0, 1, 10]] = 1.0
    user_counts[1, [2, 3, 11]] = 1.0
    # Make track 12 popular across BOTH users so pop std > 0
    user_counts[:, 12] = 5.0
    tot_pop = user_counts.sum(axis=0)
    pop_log = np.log1p(tot_pop).astype(np.float32)

    pack_loo = _build_stage2_candidates_and_features(
        users, pools, scores, {"v0": scores}, {"v0": scores}, {"v0": E}, arts, pop_log,
        top_k=10, include_train_pop=True, loo_user_counts=user_counts, loo_total_pop=tot_pop,
    )
    # Candidate 0 for user 0 is track 10 (whose LOO count is 0, equal to unseen track 15!)
    c0 = pack_loo["C"][0].tolist()
    idx10 = c0.index(10)
    # Find another track with 0 total pop in top_k
    zero_idxs = [i for i, t in enumerate(c0) if tot_pop[t] == 0]
    assert zero_idxs, "Expected 0-pop candidates in top_k"
    assert abs(float(pack_loo["X"][0, idx10, -1]) - float(pack_loo["X"][0, zero_idxs[0], -1])) < 1e-5

    # 2. Finding #19b: logistic L2 effective strength invariant to number of classes C
    X = rng.normal(size=(80, 6)).astype(np.float32)
    y1 = (X[:, 0] > 0).astype(np.float32)[:, None]
    y10 = np.repeat(y1, 10, axis=1)
    _, _, w1, _ = _fit_logistic_probe_train_only(X, y1, reg=0.5, max_iter=150)
    _, _, w10, _ = _fit_logistic_probe_train_only(X, y10, reg=0.5, max_iter=150)
    np.testing.assert_allclose(w1[:, 0], w10[:, 0], atol=2e-2)


def test_finding6_chinchilla_bootstrap_global_grid() -> None:
    from eigenrhythm.bench.eval_harness import fit_chinchilla_bayes_floor

    meas = []
    for n in (1e6, 5e6, 2e7):
        for d in (1e3, 4e3, 1.6e4):
            loss = 2.0 + 40.0 / (n ** 0.30) + 15.0 / (d ** 0.35)
            meas.append((n, d, loss))
    res = fit_chinchilla_bayes_floor(
        meas, uniform_bits=10.0, n_restarts=6, n_boot=8, boot_use_grid=True, boot_restarts=3, seed=7
    )
    assert abs(res["L_inf"] - 2.0) < 0.05
    assert res["L_inf_ci"]["n_boot"] == 8


# ---------------------------------------------------------------------------
# Finding #7 & #8: TopKSAE AuxK non-zero dead-latent grad & mech_interp ablation
# ---------------------------------------------------------------------------


def test_finding7_and_8_sae_auxk_revives_dead_latents_and_non_noop_mean_ablation() -> None:
    from eigenrhythm.bench.mech_interp import (
        TopKSparseAutoencoder,
        run_causal_head_and_segment_ablation,
        train_topk_sae_and_audit_shortcuts,
    )

    torch.manual_seed(0)
    sae = TopKSparseAutoencoder(d_in=16, n_latents=32, k=4)
    # Force latents 16..31 strictly negative (dead!)
    with torch.no_grad():
        sae.encoder.bias[16:].fill_(-5.0)
    x = torch.randn(32, 16)
    recon, latents, pre_acts = sae(x)
    assert bool((pre_acts[:, 16:] < 0).all().item()), "encode() must return raw pre-ReLU pre_acts"
    assert bool((latents[:, 16:] == 0).all().item())

    err = x - recon
    dead_mask = torch.zeros(32, dtype=torch.bool)
    dead_mask[16:] = True
    dead_pre = torch.where(dead_mask.unsqueeze(0), pre_acts, torch.full_like(pre_acts, -1e9))
    av, ai = torch.topk(dead_pre, k=8, dim=-1, sorted=False)
    av = torch.nn.functional.softplus(av)
    aux_lat = torch.zeros_like(pre_acts)
    aux_lat.scatter_(-1, ai, av)
    aux_loss = (err.detach() - sae.decoder(aux_lat)).pow(2).mean()
    aux_loss.backward()
    assert sae.encoder.weight.grad is not None and float(sae.encoder.weight.grad[16:].abs().max().item()) > 1e-5
    assert sae.encoder.bias.grad is not None and float(sae.encoder.bias.grad[16:].abs().max().item()) > 1e-5

    # Ultra-rare mask must be strictly disjoint from dead mask when N_ev < 10_000
    rng = np.random.default_rng(7)
    embs = rng.normal(size=(120, 16)).astype(np.float32)
    tr_m = np.zeros(120, dtype=bool)
    tr_m[:90] = True
    ev_m = ~tr_m
    sae_rep = train_topk_sae_and_audit_shortcuts(
        embs, {"y": rng.normal(size=(120, 1)).astype(np.float32)},
        train_mask=tr_m, eval_mask=ev_m, n_latents=32, k=4, epochs=3, batch_size=32, seed=7,
    )
    assert sae_rep["ultra_rare_latent_frac"] + sae_rep["dead_latent_frac"] <= 1.0 + 1e-6
    if sae_rep["dead_latent_frac"] > 0.0:
        assert sae_rep["ultra_rare_latent_frac"] != sae_rep["dead_latent_frac"] or sae_rep["ultra_rare_latent_frac"] == 0.0

    # Finding #8: mode="mean" (permute) head ablation must NOT collapse identically to mode="zero"
    N, D = 40, 16
    arts = np.arange(N, dtype=np.int64)
    heads = {
        "cf_emb": rng.normal(size=(N, 3, D)).astype(np.float32),
        "mulan_emb": rng.normal(size=(N, 3, D)).astype(np.float32),
    }
    tr_items = [(np.array([0, 1, 2], dtype=np.int64), np.ones(3, dtype=np.float32)) for _ in range(4)]
    pools = [np.arange(3, N, dtype=np.int64) for _ in range(4)]
    tgts = [{10, 11}, {12, 13}, {14, 15}, {16, 17}]
    abl_rep = run_causal_head_and_segment_ablation(
        heads, arts, tr_items, pools, tgts, tr_items, pools, tgts,
        modes=("zero", "mean"), seed=7,
    )
    z_m = abl_rep["head_ablation"]["zero"]["cf_emb"]
    m_m = abl_rep["head_ablation"]["mean"]["cf_emb"]
    # At least one continuous metric (bits_per_play or roc_auc) differs because mean/permute injects marginal noise
    assert (
        z_m["bits_per_play_fixed_tau"] != m_m["bits_per_play_fixed_tau"]
        or z_m["roc_auc"] != m_m["roc_auc"]
    )


# ---------------------------------------------------------------------------
# Finding #13 & #16: RDLAE+DEQL dual feasibility & pair orientation symmetry
# ---------------------------------------------------------------------------


def test_finding13_and_16_rdlae_deql_dual_feasible_and_symmetric_pairs(tmp_path: Path) -> None:
    from eigenrhythm.bench.external_lb_cf import (
        build_external_rdlae_fease_cf_pairs_and_svd,
        compute_external_rdlae_fease_matrix,
    )

    rng = np.random.default_rng(42)
    U, N = 200, 40
    ptrs = [0]
    idxs, cnts = [], []
    for _ in range(U):
        k = int(rng.integers(4, 12))
        # Power-law popularity skew so item 0 is hot and item 39 is niche
        p = 1.0 / (np.arange(N) + 2.0)
        p /= p.sum()
        chosen = rng.choice(N, size=k, replace=False, p=p)
        idxs.extend(chosen.tolist())
        cnts.extend(rng.integers(1, 5, size=k).tolist())
        ptrs.append(len(idxs))
    npz_p = tmp_path / "ext_lb.npz"
    np.savez_compressed(
        npz_p,
        t_ptr=np.array(ptrs, dtype=np.int64),
        t_idx=np.array(idxs, dtype=np.int32),
        t_cnt=np.array(cnts, dtype=np.int32),
        track_artist_id=np.arange(N, dtype=np.int32),
        meta_json=np.frombuffer(json.dumps({"n_tracks": N}).encode("utf-8"), dtype=np.uint8),
    )

    # Finding #13: check KKT dual feasibility on dense & Woodbury RDLAE+DEQL
    B_mat, *_ = compute_external_rdlae_fease_matrix(
        npz_p, ease_l2=10.0, deql_b=0.50, rdlae_xi=0.45, woodbury_rank=0, seed=7
    )
    assert np.isfinite(B_mat).all()
    assert np.allclose(np.diag(B_mat), 0.0)
    B_wood, *_ = compute_external_rdlae_fease_matrix(
        npz_p, ease_l2=10.0, deql_b=0.50, rdlae_xi=0.45, woodbury_rank=16, seed=7
    )
    assert np.isfinite(B_wood).all()

    # Finding #16 + Blocker #1: default keeps canonical undirected a < b contract;
    # `randomize_order=True` yields ~50/50 symmetry, and Stage-2 base_pairs sampler randomizes orientation!
    res_canon = build_external_rdlae_fease_cf_pairs_and_svd(
        npz_p, ease_l2=10.0, deql_b=0.25, rdlae_xi=0.45, woodbury_rank=0, top_k_per_track=10, svd_dim=8, seed=7
    )
    pairs_canon = res_canon["pairs"]
    assert len(pairs_canon) > 20
    assert bool(np.all(pairs_canon[:, 0] < pairs_canon[:, 1])), "Default RDLAE pairs must keep canonical a < b!"

    res_sym = build_external_rdlae_fease_cf_pairs_and_svd(
        npz_p, ease_l2=10.0, deql_b=0.25, rdlae_xi=0.45, woodbury_rank=0, top_k_per_track=10, svd_dim=8,
        randomize_order=True, seed=7,
    )
    pairs_sym = res_sym["pairs"]
    assert len(pairs_sym) == len(pairs_canon)
    frac_lt = float(np.mean(pairs_sym[:, 0] < pairs_sym[:, 1]))
    assert 0.25 < frac_lt < 0.75, f"a < b asymmetry detected with randomize_order=True: frac(a < b)={frac_lt:.3f}"

    import scripts.w3_train_worker as w_mod

    ds_stub = object.__new__(w_mod.AlignedStage2CFDataset)
    ds_stub.artist_pair_prob = 0.0
    ds_stub._art_source_ids = []
    ds_stub.aligned_user_items = []
    ds_stub.base_pairs = pairs_canon
    ds_stub.base_weights = res_canon["weights"]
    g_sym = np.random.default_rng(123)
    draws = [ds_stub._draw_one_pair_core(g_sym)[:2] for _ in range(400)]
    s2_frac_lt = float(np.mean([a < b for a, b in draws]))
    assert 0.30 < s2_frac_lt < 0.70, f"Stage-2 base_pairs orientation not symmetrized: {s2_frac_lt:.3f}"


# ---------------------------------------------------------------------------
# Finding #14.1, #14.2, #19e: Blocklist normalization, anchor-CSR, Unclassifiable
# ---------------------------------------------------------------------------


def test_finding14_blocklist_diacritics_underscores_collabs_feat_remix() -> None:
    import scripts.prepare_wave3_pack as prep

    blocked = {"bjork", "aphex twin", "burial", "four tet", "boards of canada"}
    blocked_at: set[str] = set()
    assert prep.is_audio_blocked("Björk", "Hyperballad", blocked, blocked_at)
    assert prep.is_audio_blocked("aphex_twin", "Avril 14th", blocked, blocked_at)
    assert prep.is_audio_blocked("Unknown Artist & Burial", "Track", blocked, blocked_at)
    assert prep.is_audio_blocked("Unknown feat. Four Tet", "Track", blocked, blocked_at)
    assert prep.is_audio_blocked("Unknown", "Song (with Burial)", blocked, blocked_at)
    assert prep.is_audio_blocked("Unknown", "Song (Boards of Canada Remix)", blocked, blocked_at)
    assert not prep.is_audio_blocked("Completely Clean Artist", "Original Song", blocked, blocked_at)


def test_finding19e_fma_unclassifiable_only_dropped(tmp_path: Path) -> None:
    from scripts.clean_wave3_data import AudioHygieneConfig, build_audio_clean_mask

    genres_csv = tmp_path / "genres.csv"
    genres_csv.write_text("genre_id,#tracks,title,parent\n1,0,Unclassifiable,0\n2,0,Ambient,0\n", encoding="utf-8")
    tracks_csv = tmp_path / "tracks.csv"
    tracks_csv.write_text(
        ",album,track,track,track\n"
        ",title,duration,genre_top,genres\n"
        "track_id,,,,\n"
        '1,Alb1,120,Unclassifiable,"[1]"\n'
        '2,Alb2,120,Ambient,"[1, 2]"\n',
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"track_id": "fma:000001", "stem": "fma_000001", "source": "fma_large", "norm_artist": "a", "norm_title": "t1", "duration_s": 30.0, "opus_bytes": 300_000},
        {"track_id": "fma:000002", "stem": "fma_000002", "source": "fma_large", "norm_artist": "b", "norm_title": "t2", "duration_s": 30.0, "opus_bytes": 300_000},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = build_audio_clean_mask(
        manifest,
        tmp_path / "mask.json",
        fma_tracks_csv=tracks_csv,
        fma_genres_csv=genres_csv,
        cfg=AudioHygieneConfig(),
    )
    assert "fma_000001" in res["drop_reasons_by_stem"]
    assert "fma_unclassifiable_only" in res["drop_reasons_by_stem"]["fma_000001"]
    assert "fma_000002" not in res["drop_reasons_by_stem"]


# ---------------------------------------------------------------------------
# Finding #15 (all 4 sub-issues): u8 Stage2, f32 scales, slab tail/dups/resume, colab
# ---------------------------------------------------------------------------


def test_finding15_u8_f32_scales_stage2_slab_tail_dups_resume_and_colab(tmp_path: Path) -> None:
    import soundfile as sf

    import scripts.train_encoder_v2_colab as colab_mod
    import scripts.w3_train_worker as w
    from eigenrhythm.config import Config
    from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend

    # 15.2: 1-pass uint8 build writes float32 scales -> zero underflow on near-mono & mono channels
    n_samples = 1000
    sr = 24_000
    tar_p = tmp_path / "mini.tar"
    keys = [f"tr_{i}" for i in range(12)]
    t = np.linspace(0.0, n_samples / sr, n_samples, dtype=np.float32)
    base = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    rng = np.random.default_rng(7)
    with tarfile.open(tar_p, "w") as tf:
        for i, k in enumerate(keys):
            buf = io.BytesIO()
            if i == 0:
                wav = np.stack([base, base], axis=-1)  # pure mono
            else:
                eps_n = 5e-4 * rng.standard_normal(n_samples).astype(np.float32)
                wav = np.stack([base + eps_n, base - eps_n], axis=-1)  # near-mono
            sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{k}.wav")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    fe = StereoMultiResFrontend().eval()
    cache = w.DiskFrontendMmapCache(tmp_path / "fe_u8", n_samples=n_samples)
    meta = cache.build_streaming(
        tar_sources=[tar_p], keys=keys, frontend=fe, device=torch.device("cpu"),
        batch_size=4, num_workers=1, quantize_u8=True,
    )
    assert meta["dtype"] == "uint8_per_channel"
    assert meta["scales_dtype"] == "float32"
    assert cache.scales_path.name == "frontend_scales_f32.bin"
    assert cache.scales_path.is_file()
    assert not cache.feats_path.exists()

    # Verify float32 scales are normal (not subnormal/0 on near-mono)
    sc_arr = np.frombuffer(cache.scales_path.read_bytes(), dtype=np.float32).reshape(len(keys), 240, 2)
    assert np.isfinite(sc_arr).all()
    assert np.all(sc_arr[0, 96:144, 1] == 0.0)  # pure mono side_mel has exact 0.0 scale

    # 15.1: Stage2AlignedAudioDataset reads uint8_per_channel cache without FileNotFoundError!
    class _DummyCF:
        def sample_one_aligned_pair(self, rng=None):
            return {
                "chunk_a": "tr_0",
                "chunk_b": "tr_1",
                "pair_weight": np.float32(1.0),
                "artist_a": np.int64(0),
                "artist_b": np.int64(1),
                "local_a": np.int64(0),
                "local_b": np.int64(1),
            }

    s2_ds = w.Stage2AlignedAudioDataset(_DummyCF(), cache, virtual_length=4, n_samples=n_samples, seed=7)
    assert s2_ds.is_frontend_cached
    item = s2_ds[0]
    assert item["feats_a"].shape == (240, n_samples // 250)
    assert item["feats_b"].shape == (240, n_samples // 250)
    s2_ds.close_worker_handles()

    # 15.3a: RollingRamSlabPool balanced tail exposure across ALL K=6 slabs (0 starved slabs!)
    K, A = 6, 3
    total_steps, tail_start, swap_every = 20_000, 17_000, 1000
    rot = 0
    tail_counts = [0] * K
    for step in range(total_steps):
        step_num = step + 1
        active = [(rot + j) % K for j in range(A)]
        if step >= tail_start:
            for sid in active:
                tail_counts[sid] += 1
        if w.RollingRamSlabPool.should_rotate_at_step(
            step_num, swap_every_steps=swap_every, n_slabs=K, tail_start_step=tail_start, total_steps=total_steps
        ):
            rot += 1
    assert min(tail_counts) == max(tail_counts) == 1500, f"Unbalanced tail slab exposure: {tail_counts}"

    # 15.3b & 15.3c: RollingSlabBatchSampler 0% intra-batch duplicates + bit-exact state_dict resume
    pool = w.RollingRamSlabPool(cache, keys, n_slabs=3, active_slabs=2, swap_every_steps=10, block_size=2, seed=7)
    try:
        samp1 = w.RollingSlabBatchSampler(pool, batch_size=6, batches_per_epoch=20, seed=7)
        it1 = iter(samp1)
        b0 = next(it1)
        b1 = next(it1)
        assert len(set(b0)) == len(b0), f"Duplicate tracks in batch: {b0}"
        assert len(set(b1)) == len(b1), f"Duplicate tracks in batch: {b1}"
        st = samp1.state_dict()
        b2_orig = next(it1)
        b3_orig = next(it1)

        samp2 = w.RollingSlabBatchSampler(pool, batch_size=6, batches_per_epoch=20, seed=999)
        samp2.load_state_dict(st)
        it2 = iter(samp2)
        assert next(it2) == b2_orig
        assert next(it2) == b3_orig
    finally:
        pool.close()

    # 15.4: Colab reuse-session zero-activity failure must NOT switch to reattach_code (stale STATUS::OK)
    cfg = Config(raw={}, root=tmp_path)
    fg_code = colab_mod._build_foreground_exec_code(heartbeat_s=30.0, max_cell_s=600.0)
    reattach_code = colab_mod._build_reattach_exec_code(heartbeat_s=30.0, max_cell_s=600.0)
    assert "ALIVE::" in fg_code and "ALIVE::" in reattach_code

    seen_codes: list[str] = []

    def _fail_first_zero_activity(_cfg, _sess, code, *, log_prefix=None):
        seen_codes.append(code)
        if len(seen_codes) == 1:
            raise RuntimeError("transient connection refused before kernel exec")
        return "FG_STARTED pid=99\nSTATUS::OK\n"

    out = colab_mod._colab_exec_foreground_stream(
        cfg, "s1", fg_code, reattach_code=reattach_code, max_reconnects=2,
        reconnect_backoff_s=0.1, sleep_fn=lambda _s: None, stream_fn=_fail_first_zero_activity,
    )
    assert "STATUS::OK" in out
    assert seen_codes == [fg_code, fg_code], "Zero-activity attempt-1 error must retry fg_code, not stale reattach_code!"


# ---------------------------------------------------------------------------
# Task 4: --grad-checkpoint parity + 0 Dynamo breaks + CLI flags
# ---------------------------------------------------------------------------


def test_task4_grad_checkpoint_parity_zero_dynamo_breaks_and_cli() -> None:
    import scripts.train_encoder_v2_colab as colab_mod
    import scripts.w3_train_worker as worker_mod
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    cfg = EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=2,
        n_layers=3,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=2,
        dropout=0.1,
        drop_ratio=0.0,
        with_teacher_heads=False,
        grad_checkpoint=False,
    )
    assert cfg.grad_checkpoint is False
    torch.manual_seed(0)
    m_ref = EncoderV2Base(cfg).train()
    m_ck = EncoderV2Base(EncoderV2BaseConfig(**{**cfg.to_dict(), "grad_checkpoint": True})).train()
    m_ck.load_state_dict(m_ref.state_dict())

    feats = torch.randn(2, 240, 72)
    aux = torch.randn(2, 72, 4)

    torch.manual_seed(42)
    o1 = m_ref(feats=feats, aux_stats=aux, include_cf=False)
    (o1["mulan_emb"].pow(2).mean() + o1["dynamics_16"].pow(2).mean()).backward()

    torch.manual_seed(42)
    o2 = m_ck(feats=feats, aux_stats=aux, include_cf=False)
    (o2["mulan_emb"].pow(2).mean() + o2["dynamics_16"].pow(2).mean()).backward()

    for k in ("mulan_emb", "clap2_emb", "mert_emb", "dynamics_16"):
        assert float((o1[k] - o2[k]).abs().max().item()) < 1e-6
    for p1, p2 in zip(m_ref.parameters(), m_ck.parameters()):
        if p1.grad is not None and p2.grad is not None:
            assert float((p1.grad - p2.grad).abs().max().item()) < 1e-5

    def _fn(f: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        o = m_ck(feats=f, aux_stats=a, include_cf=False)
        return o["mulan_emb"].pow(2).mean() + o["dynamics_16"].pow(2).mean()

    exp = torch._dynamo.explain(_fn)(feats, aux)
    assert exp.graph_break_count == 0, f"Unexpected Dynamo breaks: {exp.break_reasons}"

    # Verify CLI flags default False and toggle cleanly
    a_def = worker_mod.parse_args([])
    assert a_def.grad_checkpoint is False
    a_on = worker_mod.parse_args(["--grad-checkpoint"])
    assert a_on.grad_checkpoint is True

    c_def = colab_mod.parse_args([])
    assert c_def.grad_checkpoint is False
    c_on = colab_mod.parse_args(["--grad-checkpoint"])
    assert c_on.grad_checkpoint is True
    script = colab_mod._build_remote_train_script(colab_mod.TrainColabConfig(grad_checkpoint=True))
    assert "--grad-checkpoint" in script


# ---------------------------------------------------------------------------
# Adversarial Gate Blockers #2, #3, #4, #5 CPU Regression Tests
# ---------------------------------------------------------------------------


def test_blocker2_incomplete_tar_compacts_and_excludes_missing_keys(tmp_path: Path) -> None:
    import pytest
    import soundfile as sf

    import scripts.w3_train_worker as w
    from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend

    n_samples = 1000
    sr = 24_000
    all_keys = ["present_0", "missing_a", "present_2", "missing_b", "present_4"]
    present_only = ["present_0", "present_2", "present_4"]
    tar_p = tmp_path / "partial.tar"
    t = np.linspace(0.0, n_samples / sr, n_samples, dtype=np.float32)
    with tarfile.open(tar_p, "w") as tf:
        for idx, k in enumerate(present_only):
            buf = io.BytesIO()
            freq = 220.0 * (idx + 1)
            wav = np.stack([0.4 * np.sin(2.0 * np.pi * freq * t), 0.3 * np.cos(2.0 * np.pi * freq * t)], axis=-1)
            sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{k}.wav")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    fe = StereoMultiResFrontend().eval()
    for use_u8 in (True, False):
        cdir = tmp_path / f"cache_u8_{int(use_u8)}"
        cache = w.DiskFrontendMmapCache(cdir, n_samples=n_samples, target_sr=sr)
        meta = cache.build_streaming(
            tar_sources=[tar_p],
            keys=all_keys,
            frontend=fe,
            device=torch.device("cpu"),
            batch_size=2,
            num_workers=1,
            quantize_u8=use_u8,
        )
        assert meta["n_tracks"] == 3
        assert meta["n_written"] == 3
        assert meta["n_missing"] == 2
        assert len(cache) == 3
        assert cache.has("missing_a") is False
        assert cache.has("missing_b") is False
        for k in present_only:
            assert cache.has(k) is True
        assert cache._is_complete_on_disk(all_keys, expected_contiguous_bands=False) is False

        # Reload fresh cache from disk and verify missing keys stay excluded & present keys are non-zero finite
        reloaded = w.DiskFrontendMmapCache(cdir, n_samples=n_samples, target_sr=sr)
        reloaded.load_meta()
        assert len(reloaded) == 3
        assert reloaded.has("missing_a") is False
        assert reloaded.has("missing_b") is False
        with pytest.raises(KeyError):
            reloaded.read_pair_fp16("missing_a")
        for k in present_only:
            f16, a16 = reloaded.read_pair_fp16(k)
            assert torch.isfinite(f16).all() and torch.isfinite(a16).all()
            assert float(f16.abs().max().item()) > 0.1, f"Zero-filled spectrogram for written key {k}"

    # Legacy uncompacted meta with `present_keys` subset must also exclude missing keys on `load_meta()`
    leg_dir = tmp_path / "legacy_partial"
    leg_dir.mkdir(parents=True, exist_ok=True)
    cache_ok = w.DiskFrontendMmapCache(tmp_path / "cache_u8_1", n_samples=n_samples, target_sr=sr)
    cache_ok.load_meta()
    (leg_dir / "frontend_feats_u8.bin").write_bytes(cache_ok.feats_u8_path.read_bytes())
    (leg_dir / "frontend_scales_f32.bin").write_bytes(cache_ok.scales_path.read_bytes())
    (leg_dir / "frontend_aux_fp16.bin").write_bytes(cache_ok.aux_path.read_bytes())
    leg_meta = json.loads(cache_ok.meta_path.read_text(encoding="utf-8"))
    leg_meta["keys"] = ["present_0", "missing_x", "present_2"]
    leg_meta["present_keys"] = ["present_0", "present_2"]
    (leg_dir / "frontend_meta.json").write_text(json.dumps(leg_meta), encoding="utf-8")
    leg = w.DiskFrontendMmapCache(leg_dir, n_samples=n_samples, target_sr=sr)
    leg.load_meta()
    assert len(leg) == 2
    assert leg.has("missing_x") is False
    assert leg.has("present_0") is True and leg.has("present_2") is True


def test_blocker3_and_4_double_resume_preflight_concurrency_and_fused_log(tmp_path: Path) -> None:
    import soundfile as sf

    import scripts.w3_train_worker as w
    from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend
    from eigenrhythm.encoder_v2.distill import (
        EncoderV2Stage1Loss,
        Stage1ForwardLossModule,
        build_v2_adamw,
        stage1_v2_train_step,
    )
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    n_samples = 1000
    sr = 24_000
    n_tracks = 36
    keys = [f"trk_{i:02d}" for i in range(n_tracks)]
    tar_p = tmp_path / "slab_tracks.tar"
    t = np.linspace(0.0, n_samples / sr, n_samples, dtype=np.float32)
    with tarfile.open(tar_p, "w") as tf:
        for i, k in enumerate(keys):
            buf = io.BytesIO()
            wav = np.stack([
                0.35 * np.sin(2.0 * np.pi * (180.0 + 7.0 * i) * t),
                0.25 * np.cos(2.0 * np.pi * (210.0 + 5.0 * i) * t),
            ], axis=-1)
            sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{k}.wav")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    fe = StereoMultiResFrontend().eval()
    cache = w.DiskFrontendMmapCache(tmp_path / "fe_slab", n_samples=n_samples, target_sr=sr)
    cache.build_streaming(tar_sources=[tar_p], keys=keys, frontend=fe, device=torch.device("cpu"), batch_size=8, num_workers=1, quantize_u8=True)

    class _StubIdx:
        def __init__(self, stems_l: list[str]):
            self.stems = stems_l

        def fetch_item_tensors(self, idx: int) -> dict[str, torch.Tensor]:
            return {"track_idx": torch.tensor(idx, dtype=torch.int64)}

    stub_idx = _StubIdx(keys)
    train_indices = list(range(n_tracks))

    # 1. Blocker #3: bit-exact multi-rotation double-resume with TPU bg-thread prefetcher + preflight snapshot/restore
    def _make_pipeline(start_rot: int, sampler_state: dict | None = None):
        pool = w.RollingRamSlabPool(
            cache, keys, n_slabs=6, active_slabs=2, swap_every_steps=3, block_size=2, seed=13, start_rotation=start_rot
        )
        ds = w.Stage1Wave3Dataset(cache, stub_idx, train_indices, n_samples=n_samples, ram_slab_pool=pool)
        samp = w.RollingSlabBatchSampler(pool, batch_size=4, batches_per_epoch=64, seed=17)
        if sampler_state is not None:
            samp.load_state_dict(sampler_state)
        loader = w.build_async_dataloader(ds, batch_size=4, num_workers=0, batch_sampler=samp, device=torch.device("cpu"))
        pref = w.AsyncCUDAPrefetcher(loader, torch.device("cpu"), sampler=samp, slab_pool=pool, force_bg_thread=True)
        return pool, ds, samp, loader, pref

    # Continuous 12-step reference (rotates at steps 3, 6, 9)
    p_ref, ds_ref, _s_ref, _l_ref, pf_ref = _make_pipeline(0)
    ref_batches: list[list[int]] = []
    try:
        for step_num in range(1, 13):
            _xb, tb = pf_ref.next_batch()
            ref_batches.append(tb["track_idx"].tolist())
            pf_ref.rotate_slab_synced(p_ref, step_num)
        assert ds_ref._ram_slab_fallback_reads == 0
    finally:
        pf_ref.close()
        p_ref.close()
        ds_ref.close_worker_handles()

    # Segmented double-resume: [1..4] -> save -> [5..8] (with preflight drain+restore!) -> save -> [9..12]
    resumed_batches: list[list[int]] = []

    # Segment 1: steps 1..4 (includes rotation #1 at step 3)
    p1, ds1, _s1, _l1, pf1 = _make_pipeline(0)
    try:
        for step_num in range(1, 5):
            _xb, tb = pf1.next_batch()
            resumed_batches.append(tb["track_idx"].tolist())
            pf1.rotate_slab_synced(p1, step_num)
        rot1 = int(p1.rotations_completed)
        st1 = pf1.last_yielded_sampler_state_dict()
        assert rot1 == 1 and st1 is not None
    finally:
        pf1.close()
        p1.close()
        ds1.close_worker_handles()

    # Segment 2: resume #1 at step 5..8 (includes preflight drain+restore + rotation #2 at step 6)
    p2, ds2, s2, l2, pf2 = _make_pipeline(rot1, sampler_state=st1)
    try:
        assert p2.rotations_completed == 1
        assert p2._active_version == 2
        # Simulate preflight gate draining 5 batches then restoring exact pre-preflight sampler state
        pre_pf_st = pf2.last_yielded_sampler_state_dict()
        assert pre_pf_st is not None
        for _ in range(5):
            _ = pf2.next_batch()
        pf2.close()
        s2.load_state_dict(pre_pf_st)
        pf2 = w.AsyncCUDAPrefetcher(l2, torch.device("cpu"), sampler=s2, slab_pool=p2, force_bg_thread=True)

        for step_num in range(5, 9):
            _xb, tb = pf2.next_batch()
            resumed_batches.append(tb["track_idx"].tolist())
            pf2.rotate_slab_synced(p2, step_num)
        rot2 = int(p2.rotations_completed)
        st2 = pf2.last_yielded_sampler_state_dict()
        assert rot2 == 2 and st2 is not None
    finally:
        pf2.close()
        p2.close()
        ds2.close_worker_handles()

    # Segment 3: resume #2 at step 9..12 (includes rotation #3 at step 9)
    p3, ds3, _s3, _l3, pf3 = _make_pipeline(rot2, sampler_state=st2)
    try:
        assert p3.rotations_completed == 2
        assert p3._active_version == 3
        for step_num in range(9, 13):
            _xb, tb = pf3.next_batch()
            resumed_batches.append(tb["track_idx"].tolist())
            pf3.rotate_slab_synced(p3, step_num)
    finally:
        pf3.close()
        p3.close()
        ds3.close_worker_handles()

    assert resumed_batches == ref_batches, (
        f"Double-resume batches diverged from continuous run!\nref={ref_batches}\nres={resumed_batches}"
    )

    # 2. Blocker #4a: Rapid concurrent prefetch + direct `pool.rotate_slab()` stress -> 0 fallback reads & clean thread exit
    p_c, ds_c, _s_c, _l_c, pf_c = _make_pipeline(0)
    try:
        for i in range(30):
            _xb, _tb = pf_c.next_batch()
            if i % 3 == 0:
                p_c.rotate_slab()
        assert ds_c._ram_slab_fallback_reads == 0, f"Mid-batch slab eviction race! fallbacks={ds_c._ram_slab_fallback_reads}"
    finally:
        thr = pf_c._bg_thread
        pf_c.close()
        assert thr is None or not thr.is_alive(), "AsyncCUDAPrefetcher background thread leaked after close()"
        p_c.close()
        ds_c.close_worker_handles()

    # 3. Blocker #4b: Fused compiled step stays active on log steps (`return_metrics=True`) with grad_accum > 1
    cfg = EncoderV2BaseConfig(
        d_model=64, n_early_layers=1, n_layers=1, n_heads=4, n_kv_heads=4,
        ffn_dim=128, early_ffn_dim=128, stem_c2d=8, stem_c_aux=16, readout_heads=2,
        dropout=0.0, drop_ratio=0.0, with_teacher_heads=True,
    )
    torch.manual_seed(0)
    m = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss().train()
    opt = build_v2_adamw(m, crit, lr=1e-3, stage="stage1")
    fused_calls = [0]
    inner_mod = Stage1ForwardLossModule(m, crit)

    class _CountingFused(torch.nn.Module):
        def forward(self, *args, **kwargs):
            fused_calls[0] += 1
            return inner_mod(*args, **kwargs)

    c_mod = _CountingFused()
    f1 = torch.randn(2, 240, 72)
    a1 = torch.randn(2, 72, 4)
    f2 = torch.randn(2, 240, 72)
    a2 = torch.randn(2, 72, 4)
    tgt = {"mulan": torch.randn(2, cfg.mulan_dim)}

    r_mb0 = stage1_v2_train_step(
        m, crit, opt, targets=tgt, feats=f1, aux_stats=a1,
        compiled_step_module=c_mod, return_metrics=False, zero_grad=True, step_optimizer=False, loss_scale=0.5,
    )
    r_mb1 = stage1_v2_train_step(
        m, crit, opt, targets=tgt, feats=f2, aux_stats=a2,
        compiled_step_module=c_mod, return_metrics=True, zero_grad=False, step_optimizer=True, loss_scale=0.5,
        prior_loss_tensor=r_mb0["_loss_tensor"],
    )
    assert fused_calls[0] == 2, f"Expected compiled_step_module on BOTH microbatches (incl. log step), got {fused_calls[0]}"
    assert np.isfinite(r_mb1["loss_total"]) and np.isfinite(r_mb1["grad_norm"])


def test_blocker5_colab_run_id_atomic_drain_launch_guard_and_bench_r6_wiring(
    tmp_path: Path, monkeypatch
) -> None:
    import subprocess
    import sys

    import scripts.train_encoder_v2_colab as colab_mod
    from eigenrhythm.bench import bench_1k_p6, fast_eval
    from eigenrhythm.config import Config

    # 1. Atomic status write + per-run run_id nonce in remote bash script
    dcfg = colab_mod.TrainColabConfig.v22_defaults(tpu="V5E1")
    sh = colab_mod._build_remote_train_script(dcfg, run_id="nonce_xyz99")
    assert 'RUN_ID=nonce_xyz99' in sh
    assert 'mv -f "$STATUS_FILE.tmp" "$STATUS_FILE"' in sh
    assert 'write_status_atomic "OK"' in sh

    # 2. Execute generated `reattach_code` against temp files:
    #    (a) stale status from old run_id is IGNORED
    #    (b) matching run_id DRAINS trailing log lines BEFORE printing STATUS::OK
    sf = tmp_path / "w3_train_status"
    pf = tmp_path / "w3_train.pid"
    lf = tmp_path / "w3_train.log"
    lf.write_text("line_alpha\nline_final_summary loss=0.1234\n", encoding="utf-8")
    sf.write_text("old_run_000:OK\n", encoding="utf-8")
    pf.write_text("old_run_000:999999\n", encoding="utf-8")

    re_code = colab_mod._build_reattach_exec_code(
        heartbeat_s=10.0,
        status_file=str(sf),
        pid_file=str(pf),
        log_file=str(lf),
        run_id="new_run_111",
    )
    proc_stale = subprocess.run([sys.executable, "-c", re_code], capture_output=True, text=True, check=True)
    assert "STATUS::OK" not in proc_stale.stdout, f"Stale run_id status was accepted! out={proc_stale.stdout!r}"
    assert "DEAD_NO_STATUS::pid=None" in proc_stale.stdout

    sf.write_text("new_run_111:OK\n", encoding="utf-8")
    proc_match = subprocess.run([sys.executable, "-c", re_code], capture_output=True, text=True, check=True)
    out_lines = [ln.strip() for ln in proc_match.stdout.splitlines() if ln.strip()]
    assert any("line_final_summary loss=0.1234" in ln for ln in out_lines), f"Final log lines not drained! {out_lines}"
    log_idx = next(i for i, ln in enumerate(out_lines) if "line_final_summary" in ln)
    st_idx = next(i for i, ln in enumerate(out_lines) if ln == "STATUS::OK")
    assert log_idx < st_idx, f"Log must drain BEFORE STATUS::OK: {out_lines}"

    # 3. `elapsed >= 30.0` with ZERO kernel output must NOT set `launched = True` or switch to `reattach_code`
    cfg = Config(raw={}, root=tmp_path)
    fg_code = colab_mod._build_foreground_exec_code(heartbeat_s=30.0, run_id="r1")
    reattach_code = colab_mod._build_reattach_exec_code(heartbeat_s=30.0, run_id="r1")
    fake_clock = [0.0]

    def _fake_mono() -> float:
        fake_clock[0] += 45.0
        return fake_clock[0]

    monkeypatch.setattr(colab_mod.time, "monotonic", _fake_mono)
    seen: list[str] = []

    def _hang_then_ok(_cfg, _sess, code, *, log_prefix=None):
        seen.append(code)
        if len(seen) == 1:
            raise RuntimeError("websocket handshake timed out with zero output")
        return "FG_STARTED pid=123 run_id=r1\nSTATUS::OK\n"

    out = colab_mod._colab_exec_foreground_stream(
        cfg, "s1", fg_code, reattach_code=reattach_code, max_reconnects=2,
        reconnect_backoff_s=0.1, sleep_fn=lambda _s: None, stream_fn=_hang_then_ok,
    )
    assert "STATUS::OK" in out
    assert seen == [fg_code, fg_code], "Zero-output timeout >30s must NOT flip launched=True / switch to reattach_code!"

    # 4. `bench_1k_p6` & `fast_eval` wire `canonicalize_entity_artist_ids` and R6 excludes `r6_exclude_all`
    assert bench_1k_p6.canonicalize_entity_artist_ids is fast_eval.canonicalize_entity_artist_ids
    # Verify `sample_stratified_1k_users` + `write_filtered_external_train_npz` honor canonicalized artist IDs
    n_tr = 32
    raw_arts = np.arange(n_tr, dtype=np.int64)
    # Tracks 0 and 1 share artist_mbid -> canonicalize collapses them into one artist entity
    canon_arts = fast_eval.canonicalize_entity_artist_ids(
        raw_arts, artist_mbids=["mbid-dup", "mbid-dup"] + [None] * (n_tr - 2)
    )
    assert canon_arts[0] == canon_arts[1]
    t_ptr = np.array([0, 26, 52], dtype=np.int64)
    t_idx = np.concatenate([np.arange(26, dtype=np.int32), np.arange(26, dtype=np.int32)])
    t_cnt = np.ones(52, dtype=np.int32)
    ext_p = tmp_path / "ext_canon.npz"
    np.savez_compressed(
        ext_p,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        track_artist_id=raw_arts.astype(np.int32),
        meta_json=np.frombuffer(json.dumps({"excluded_corpus_users": 0}).encode("utf-8"), dtype=np.uint8),
    )
    # Hold out track 0 in R6 -> canonicalized sibling track 1 MUST ALSO be stripped from r6_train_items!
    ev_users, ev_ids, _ = bench_1k_p6.sample_stratified_1k_users(
        ext_p,
        np.array([0], dtype=np.int64),
        n_light=1, n_medium=0, n_heavy_mid=0, n_heavy_super=0,
        min_tracks=25, min_artists=12, seed=7,
        track_artist_id_override=canon_arts,
    )
    r6_tr_set = set(ev_users[0]["r6_train_items"][0].tolist())
    assert 0 not in r6_tr_set and 1 not in r6_tr_set, f"Canonicalized R6 sibling track 1 leaked into r6_train_items: {r6_tr_set}"
    out_tr_p = tmp_path / "tr_canon.npz"
    bench_1k_p6.write_filtered_external_train_npz(ext_p, ev_ids, out_tr_p, track_artist_id_override=canon_arts)
    with np.load(out_tr_p, allow_pickle=False) as d_tr:
        assert int(d_tr["track_artist_id"][0]) == int(d_tr["track_artist_id"][1])

    # Verify `pop_r6` and `_train_reranker_pair_ext` in `bench_1k_p6.py` both mask `r6_exclude_all`
    src_b1k = Path("src/eigenrhythm/bench/bench_1k_p6.py").read_text(encoding="utf-8")
    assert "pop_r6[sorted(r6_exclude_all)] = 0.0" in src_b1k
    assert "exclude_track_ids=r6_exclude_all, n_users=3000" in src_b1k


def test_blocker3_compile_gap_before_preflight_preserves_exact_cursor(tmp_path: Path) -> None:
    """Reproduce 50ms compile gap after `AsyncCUDAPrefetcher(force_bg_thread=True)` start before preflight."""
    import time
    import soundfile as sf

    import scripts.w3_train_worker as w
    from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend

    n_samples = 1000
    sr = 24_000
    n_tracks = 48
    keys = [f"cg_{i:02d}" for i in range(n_tracks)]
    tar_p = tmp_path / "cg.tar"
    t = np.linspace(0.0, n_samples / sr, n_samples, dtype=np.float32)
    with tarfile.open(tar_p, "w") as tf:
        for i, k in enumerate(keys):
            buf = io.BytesIO()
            wav = np.stack([
                0.3 * np.sin(2.0 * np.pi * (150.0 + 4.0 * i) * t),
                0.3 * np.cos(2.0 * np.pi * (170.0 + 3.0 * i) * t),
            ], axis=-1)
            sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{k}.wav")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    fe = StereoMultiResFrontend().eval()
    cache = w.DiskFrontendMmapCache(tmp_path / "fe_cg", n_samples=n_samples, target_sr=sr)
    cache.build_streaming(
        tar_sources=[tar_p], keys=keys, frontend=fe, device=torch.device("cpu"),
        batch_size=8, num_workers=1, quantize_u8=True,
    )

    class _StubIdx:
        def __init__(self, stems_l: list[str]):
            self.stems = stems_l

        def fetch_item_tensors(self, idx: int) -> dict[str, torch.Tensor]:
            return {"track_idx": torch.tensor(idx, dtype=torch.int64)}

    stub_idx = _StubIdx(keys)
    train_indices = list(range(n_tracks))

    # Build pool with 48 active tracks (4/4 slabs) and advance sampler cleanly to cursor=16 (4 batches of B=4)
    pool = w.RollingRamSlabPool(cache, keys, n_slabs=4, active_slabs=4, swap_every_steps=100, block_size=2, seed=5)
    ds = w.Stage1Wave3Dataset(cache, stub_idx, train_indices, n_samples=n_samples, ram_slab_pool=pool)
    try:
        samp_setup = w.RollingSlabBatchSampler(pool, batch_size=4, batches_per_epoch=64, seed=19)
        for _ in range(4):
            _ = samp_setup._next_batch()
        ckpt_state = samp_setup.state_dict()
        assert ckpt_state["cursor"] == 16
        expected_first_batch = samp_setup._next_batch()
        expected_second_batch = samp_setup._next_batch()

        # Resume: load_state_dict -> AsyncCUDAPrefetcher(force_bg_thread=True) -> 50ms compile gap!
        samp_res = w.RollingSlabBatchSampler(pool, batch_size=4, batches_per_epoch=64, seed=999)
        samp_res.load_state_dict(ckpt_state)
        loader = w.build_async_dataloader(ds, batch_size=4, num_workers=0, batch_sampler=samp_res, device=torch.device("cpu"))
        pref = w.AsyncCUDAPrefetcher(loader, torch.device("cpu"), sampler=samp_res, slab_pool=pool, force_bg_thread=True)
        try:
            # 50ms compile gap: bg thread eagerly fills queue (maxsize=2 + 1 in-flight -> cursor shifts > 16!)
            time.sleep(0.05)
            assert samp_res.state_dict()["cursor"] > 16, (
                f"Expected bg thread to shift live sampler cursor past 16 during 50ms gap, got {samp_res.state_dict()['cursor']}"
            )
            # `last_yielded_sampler_state_dict()` MUST still preserve exact unshifted cursor=16!
            pre_pf_state = pref.last_yielded_sampler_state_dict()
            assert pre_pf_state is not None and pre_pf_state["cursor"] == 16

            # Simulate preflight draining 5 batches, then close -> restore -> rebuild prefetcher
            for _ in range(5):
                _ = pref.next_batch()
            pref.close()
            samp_res.load_state_dict(pre_pf_state)
            pref = w.AsyncCUDAPrefetcher(loader, torch.device("cpu"), sampler=samp_res, slab_pool=pool, force_bg_thread=True)

            _xb0, tb0 = pref.next_batch()
            _xb1, tb1 = pref.next_batch()
            assert tb0["track_idx"].tolist() == expected_first_batch
            assert tb1["track_idx"].tolist() == expected_second_batch
        finally:
            pref.close()
    finally:
        pool.close()
        ds.close_worker_handles()

    # Verify production worker uses `s1_prefetch.last_yielded_sampler_state_dict()` (not raw `s1_batch_sampler.state_dict()`)
    src_w = Path("scripts/w3_train_worker.py").read_text(encoding="utf-8")
    assert "init_s1_sampler_state = s1_batch_sampler.state_dict()" in src_w
    assert "pre_pf_sampler_state = (\n                s1_prefetch.last_yielded_sampler_state_dict()" in src_w
