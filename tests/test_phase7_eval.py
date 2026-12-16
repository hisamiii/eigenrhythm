"""Unit tests for Phase 7 evaluation, editorial chart, and all ML silent-bug audit (#554) fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

from eigenrhythm.bench.bench_1k_p6 import (
    compute_win_rates,
    evaluate_model_1k,
    select_stratified_commercial_subset,
)
from eigenrhythm.bench.eval_suite import fast_roc_auc, rank_metrics_from_top
from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped, ips_debiased_ndcg_at_k
from eigenrhythm.bench.phase7_eval import (
    _decode_and_stft_track,
    audit_catalog_mbid_and_nfkd_overlap,
    build_encoder_v1_views,
    load_v12_checkpoint,
    make_phase7_editorial_chart,
    normalize_artist_nfkd,
)
from eigenrhythm.encoder_v1.augs import DomainAugConfig
from eigenrhythm.encoder_v1.datasets import AudioTrackRecord, ShardedTarDistillDataset, pack_audio_teacher_shards
from eigenrhythm.encoder_v1.distill import AMRadioMultiTeacherLoss, Stage2SigLIPTasteLoss
from eigenrhythm.encoder_v1.export_onnx import export_fp32_onnx, quantize_dynamic_int8_onnx, verify_onnx_parity
from eigenrhythm.encoder_v1.frontend import SAMPLE_RATE, StereoMultiResFrontend, extract_stft_features_numpy
from eigenrhythm.encoder_v1.model import (
    AttentiveStatsPool,
    EigenRhythmEncoderV1,
    EncoderV1Config,
    FreqTimeConv2dStem,
    RMSNorm,
    TeacherDistillProjector,
)
from eigenrhythm.encoder_v1.train_colab import (
    ColabTrainConfig,
    build_adamw_param_groups,
    generate_remote_train_script,
)
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.whitening import zca_whiten_drop_pc1


def test_p7_03_mono_vs_stereo_frontend_parity():
    """P7-03: Independent per-block norm + mono zero-gate preserves mid_mel & cqt_log (cos > 0.9999, std ~ 1.0x)."""
    fe = StereoMultiResFrontend().eval()
    t = torch.arange(SAMPLE_RATE * 2, dtype=torch.float32) / SAMPLE_RATE
    # Construct wide stereo signal and its exact mono fold-down (identical Mid, zero Side)
    mid_sig = 0.25 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.15 * torch.sin(2.0 * math.pi * 880.0 * t)
    side_sig = 0.18 * torch.cos(2.0 * math.pi * 550.0 * t)
    stereo = torch.stack([mid_sig + side_sig, mid_sig - side_sig], dim=0).unsqueeze(0)  # (1, 2, T)
    mono = torch.stack([mid_sig, mid_sig], dim=0).unsqueeze(0)  # (1, 2, T)

    with torch.no_grad():
        f_st, _ = fe(stereo)
        f_mo, _ = fe(mono)
    np_st, _ = extract_stft_features_numpy(stereo.numpy())
    np_mo, _ = extract_stft_features_numpy(mono.numpy())

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af = a.reshape(-1).astype(np.float64)
        bf = b.reshape(-1).astype(np.float64)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # mid_mel [0:96] and cqt_log [144:228] must be bit-consistent between stereo and mono-folded audio!
    for sl in (slice(0, 96), slice(144, 228)):
        st_blk = f_st[:, sl, :].numpy()
        mo_blk = f_mo[:, sl, :].numpy()
        assert _cos(st_blk, mo_blk) > 0.9999
        ratio = float(mo_blk.std() / max(st_blk.std(), 1e-8))
        assert 0.99 <= ratio <= 1.01, f"std collapse detected: ratio={ratio:.4f}"
        # NumPy PocketFFT must match PyTorch on both stereo and mono
        assert _cos(st_blk, np_st[:, sl, :]) > 0.99999
        assert _cos(mo_blk, np_mo[:, sl, :]) > 0.99999

    # Mono side_mel [96:144] must be cleanly zero-gated (not -1.865!) while stereo side_mel is active
    assert float(np.max(np.abs(f_mo[:, 96:144, :].numpy()))) < 1e-5
    assert float(np.max(np.abs(np_mo[:, 96:144, :]))) < 1e-5
    assert float(f_st[:, 96:144, :].std()) > 0.5


def test_p7_01_teacher_target_zca_whitening_isotropy():
    """P7-01: ZCA whitening (`drop_pc1=True, power=0.50`) eliminates >0.98 constant-mean collapse to |rand_cos| < 0.15."""
    rng = np.random.default_rng(7)
    N, D = 512, 128
    # Simulate raw omar_stems/mert: huge constant bias + loudness PC1 -> rand_cos > 0.98
    bias = rng.standard_normal((1, D)) * 10.0
    loud = rng.standard_normal((N, 1))
    pc1_dir = rng.standard_normal((1, D))
    raw = bias + 3.0 * loud * pc1_dir + 0.25 * rng.standard_normal((N, D))
    raw_rep = check_embedding_health(raw, raw_loudness=loud.ravel(), seed=7)
    assert raw_rep["mean_pair_cosine"] > 0.90

    white, _ = zca_whiten_drop_pc1(raw, eps_ratio=0.005, power=0.50, drop_pc1=True, seed=7)
    w_rep = check_embedding_health(white, raw_loudness=loud.ravel(), max_anisotropy=0.15, seed=7)
    assert w_rep["ok"] is True
    assert abs(w_rep["mean_pair_cosine"]) < 0.15
    assert w_rep["pc1_var_ratio"] < 0.10


def test_p7_02_and_p7_12_stage2_positive_weight_sign_and_collision_masking():
    """P7-02 & P7-12: Low pair_weights (<0.50) must still push positives toward POSITIVE logits + mask node collisions."""
    crit = Stage2SigLIPTasteLoss(init_scale=10.0, init_bias=-1.0)
    # Construct orthogonal pairs so positive logits start at -1.0 (negative); weights ALL < 0.50!
    za = torch.eye(4, 16, requires_grad=True)
    zb = torch.zeros(4, 16)
    zb[:, 4:8] = torch.eye(4)
    pw = torch.tensor([0.20, 0.25, 0.35, 0.45])

    loss = crit.siglip_loss(za, zb, pair_weights=pw)
    loss.backward()
    # Gradient w.r.t. za along zb's direction MUST be negative (pulling za TOWARD zb -> increasing positive cosine!)
    grad_along_pos = (za.grad * zb).sum(dim=-1)
    assert (grad_along_pos < 0.0).all(), f"Expected negative gradient pulling positives together, got {grad_along_pos}"

    # P7-12: Same-anchor / same-target off-diagonal collisions must be masked when idx_a / idx_b are passed
    za2 = torch.randn(4, 16)
    zb2 = torch.randn(4, 16)
    idx_a = torch.tensor([10, 10, 20, 30])  # rows 0 & 1 share anchor 10
    idx_b = torch.tensor([100, 101, 102, 102])  # rows 2 & 3 share target 102
    l_unmasked = crit.siglip_loss(za2, zb2)
    l_masked = crit.siglip_loss(za2, zb2, idx_a=idx_a, idx_b=idx_b)
    assert not torch.allclose(l_unmasked, l_masked)


def test_p7_09_and_p7_10_has_stems_logvar_zero_grad_and_projector_rms():
    """P7-09: has_stems=False batches give exact 0 gradient to stem log_vars. P7-10: group_projs uses RMSNorm."""
    proj = TeacherDistillProjector(compact_dim=64, n_streams=5, n_groups=3, teacher_dim=128)
    for gp in proj.group_projs:
        assert any(isinstance(m, RMSNorm) for m in gp.modules())

    cfg = EncoderV1Config(
        tier="tiny_test", d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_dim=96, conv_kernel=7, stem_c2d=8, stem_c_aux=16, dropout=0.0, with_teacher_heads=True,
    )
    model = EigenRhythmEncoderV1(cfg)
    crit = AMRadioMultiTeacherLoss(use_uncertainty_weighting=True)
    audio = torch.randn(2, 2, SAMPLE_RATE)
    targets = {
        "omar_mix": torch.randn(2, 6, 3, 1024),
        "omar_stems": torch.zeros(2, 4, 3, 1024),
        "stem_active": torch.zeros(2, 4),
        "has_stems": torch.tensor([False, False]),
        "mulan": torch.randn(2, 512),
        "clap2": torch.randn(2, 512),
        "mert": torch.randn(2, 3, 1024),
        "dynamics": torch.randn(2, 16),
    }
    out = model(audio, return_teacher=True)
    loss, met = crit(out, targets)
    loss.backward()
    assert met["weight_stem_omar"] == 0.0 and met["weight_stem_gate"] == 0.0
    assert crit.log_vars["stem_omar"].grad is None or float(crit.log_vars["stem_omar"].grad.abs().item()) == 0.0
    assert crit.log_vars["stem_gate"].grad is None or float(crit.log_vars["stem_gate"].grad.abs().item()) == 0.0


def test_p7_04_to_p7_07_train_colab_sharding_param_groups_and_stage1_augs(tmp_path: Path):
    """Verify P7-04 (Stage 2 pairs), P7-05 (worker sharding), P7-06 (no-decay groups/resume/WSD), P7-07 (stage1 augs)."""
    # P7-07 stage1_safe augs
    a_cfg = DomainAugConfig.stage1_safe()
    assert a_cfg.p_time_shift == 0.0 and a_cfg.p_loudness == 0.0 and a_cfg.p_mono_fold == 0.50

    # P7-06 weight decay excludes norms, biases, logits, log_vars
    cfg = EncoderV1Config(
        tier="tiny_test", d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_dim=96, conv_kernel=7, stem_c2d=8, stem_c_aux=16, dropout=0.0, with_teacher_heads=True,
    )
    model = EigenRhythmEncoderV1(cfg)
    crit = AMRadioMultiTeacherLoss(use_uncertainty_weighting=True)
    pgs = build_adamw_param_groups(model, crit, lr=3e-4, weight_decay=0.05)
    decay_ids = {id(p) for g in pgs if g["weight_decay"] > 0 for p in g["params"]}
    for lv in crit.log_vars.values():
        assert id(lv) not in decay_ids
    assert id(model.layer_w_cf.logits) not in decay_ids
    assert id(model.head_norms["cf"].weight) not in decay_ids

    # P7-04 & P7-06 generated Stage 2 script uses real CF pairs + full resume + GradScaler + opt_step WSD
    s2_src = generate_remote_train_script(ColabTrainConfig(stage="stage2", tier="nano", session="eigenrhythm-p7"))
    compile(s2_src, "<s2_worker>", "exec")
    assert "Stage2CFPairAudioDataset" in s2_src
    assert "GradScaler" in s2_src
    assert "opt_step" in s2_src
    assert '"optimizer"' in s2_src and '"scheduler"' in s2_src and '"criterion"' in s2_src

    # P7-05 ShardedTarDistillDataset sharding across num_workers=2 produces zero duplicates
    recs = []
    for i in range(4):
        p = tmp_path / f"w{i}.wav"
        sf.write(p, np.zeros((SAMPLE_RATE, 2), dtype=np.float32), SAMPLE_RATE)
        recs.append(AudioTrackRecord(f"t_{i}", str(p), "test"))
    shards = pack_audio_teacher_shards(recs, tmp_path / "shards", items_per_shard=2)
    assert len(shards) == 2
    ds = ShardedTarDistillDataset(shards, chunk_samples=SAMPLE_RATE, shuffle_shards=True, shuffle_buffer=4, seed=7)
    seen = [it["track_id"] for it in ds]
    assert sorted(seen) == ["t_0", "t_1", "t_2", "t_3"]


def test_p7_08_eval_api_dry_run_and_resample_fallback(tmp_path: Path):
    """P7-08 dry-run: exercise every single evaluation API signature + scipy resample fallback with zero crashes."""
    # 1. Resample fallback (44.1 kHz -> 24 kHz without torchaudio!)
    wav_44k = tmp_path / "t44k.wav"
    t = np.arange(44100, dtype=np.float32) / 44100.0
    sf.write(wav_44k, np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1), 44100)
    feats, aux = _decode_and_stft_track([str(wav_44k)])
    assert feats.shape == (1, 240, 1440) and aux.shape == (1, 1440, 4)
    assert float(np.abs(feats).sum()) > 10.0  # must NOT silently zero-out on 44.1 kHz audio!

    # 2. Synthetic 1k-style eval dry-run exercising evaluate_model_1k, select_stratified_commercial_subset, compute_win_rates
    rng = np.random.default_rng(7)
    N, U = 80, 12
    arts = np.arange(N, dtype=np.int64) // 2
    held_r6 = np.arange(60, 80, dtype=np.int64)
    neutral = rng.standard_normal((N, 16)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True)
    cluster_ids = np.arange(N, dtype=np.int64) % 4
    genre_probs = np.full((N, 6), 1.0 / 6.0, dtype=np.float64)
    pop = rng.integers(1, 50, size=N)
    plays = pop.astype(np.float64) * 3.0
    lt_mask = pop <= np.median(pop)

    buckets = ["light_25_40"] * 4 + ["med_41_90"] * 4 + ["heavy_91_200"] * 2 + ["heavy_201p"] * 2
    eval_users = []
    u_cl, u_gn = [], []
    for ui in range(U):
        tr = np.arange(0, 10, dtype=np.int64)
        te = {20 + ui, 22 + ui}
        eval_users.append({
            "eval_uid": ui,
            "activity_bucket": buckets[ui],
            "bucket": buckets[ui],
            "c_train_items": (tr, np.ones(len(tr), dtype=np.float32)),
            "c_seen_artists": set(int(arts[x]) for x in tr),
            "c_test_tracks": te,
            "c_sticky_test_tracks": te,
            "c_test_plays": {k: 4.0 for k in te},
            "r6_train_items": (tr, np.ones(len(tr), dtype=np.float32)),
            "r6_test_tracks": {60 + ui},
        })
        u_cl.append(np.full(4, 0.25))
        u_gn.append(np.full(6, 1.0 / 6.0))

    sc_a = rng.standard_normal((U, N)).astype(np.float32)
    sc_b = rng.standard_normal((U, N)).astype(np.float32)
    s_a, pu_a = evaluate_model_1k(
        eval_users, sc_a, sc_a, track_artist_id=arts, neutral_emb=neutral,
        train_user_pop=pop, train_play_sum=plays, n_train_users=100, long_tail_mask=lt_mask,
        held_r6_indices=held_r6, cluster_ids=cluster_ids, user_cluster_dists=u_cl,
        track_genre_probs=genre_probs, user_genre_dists=u_gn, max_per_artist=2, n_boot=50, seed=7,
    )
    _, pu_b = evaluate_model_1k(
        eval_users, sc_b, sc_b, track_artist_id=arts, neutral_emb=neutral,
        train_user_pop=pop, train_play_sum=plays, n_train_users=100, long_tail_mask=lt_mask,
        held_r6_indices=held_r6, cluster_ids=cluster_ids, user_cluster_dists=u_cl,
        track_genre_probs=genre_probs, user_genre_dists=u_gn, max_per_artist=None, n_boot=50, seed=7,
    )
    assert "cold_unseen_artist" in s_a
    sub = select_stratified_commercial_subset(eval_users, n_per_tier=2)
    assert len(sub) == 6
    wr = compute_win_rates(pu_a, pu_b, subset_indices=sub, n_boot=50, seed=7)
    assert "ndcg@20" in wr and "roc_auc" in wr

    # 3. Direct ug1k helper signatures (fast_rank_subset_artist_capped, rank_metrics_from_top, fast_roc_auc, ips_debiased_ndcg_at_k)
    cands = np.arange(10, 60, dtype=np.int64)
    top20 = fast_rank_subset_artist_capped(sc_a[0], cands, arts, top_k=20, max_per_artist=2)
    rm = rank_metrics_from_top(top20, {20, 22}, k_ndcg=20, k_rec=20)
    assert "ndcg" in rm
    ips_v = ips_debiased_ndcg_at_k(top20, {20, 22}, pop, k=20)
    assert 0.0 <= ips_v <= 1.0
    auc_v = fast_roc_auc(sc_a[0, cands], np.isin(cands, [20, 22]))
    assert 0.0 <= auc_v <= 1.0


def test_load_v12_checkpoint_and_build_views(tmp_path: Path):
    cfg = EncoderV1Config(
        tier="tiny_test", d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_dim=96, conv_kernel=7, stem_c2d=8, stem_c_aux=16, dropout=0.0, with_teacher_heads=False,
    )
    m = EigenRhythmEncoderV1(cfg).eval()
    ck = tmp_path / "tiny_v12.pt"
    torch.save({"step": 100, "tier": "tiny_test", "cfg": cfg.to_dict(), "model": m.state_dict()}, ck)
    loaded, st = load_v12_checkpoint(ck)
    assert st["step"] == 100 and loaded.cfg.arch_version == "v1.2"

    rng = np.random.default_rng(13)
    N = 96
    emb_p = tmp_path / "emb.npz"
    np.savez(
        emb_p,
        keys=np.array([f"track:{i}" for i in range(N)]),
        cf_emb=rng.standard_normal((N, 3, 256)).astype(np.float16),
        clap2_emb=rng.standard_normal((N, 3, 512)).astype(np.float16),
        mulan_emb=rng.standard_normal((N, 3, 512)).astype(np.float16),
        stream_mix=rng.standard_normal((N, 3, 256)).astype(np.float16),
        stream_stems=rng.standard_normal((N, 3, 4, 256)).astype(np.float16),
        stem_active=np.ones((N, 3, 4), dtype=np.float16),
        dynamics=rng.standard_normal((N, 3, 16)).astype(np.float16),
        trajectory=rng.standard_normal((N, 3, 6)).astype(np.float16),
    )
    v64, h64 = build_encoder_v1_views(emb_p, mrl_dim=64, seed=7)
    v256, h256 = build_encoder_v1_views(emb_p, mrl_dim=256, seed=7)
    assert v64["cf_s"].shape == (N, 64) and v256["cf_s"].shape == (N, 256)
    assert h64["cf_emb_d64"]["ok"] is True and h256["cf_emb_d256"]["ok"] is True


def test_make_phase7_editorial_chart_smoke(tmp_path: Path):
    res_p7 = {
        "onnx_base": {"int8": {"size_mb": 113.51, "bench_optimal_threads": {"chunk_15s_median_ms": 81.87}}},
        "rocm_latency": {"batch8_bf16_ms_per_track": 32.33},
        "bench_p6": {
            "flagship_cap2": {"cold_ndcg@20": {"mean": 0.1100}},
            "peak": {"cold_ndcg@20": {"mean": 0.1312}},
        },
        "bench_underground_1k": {
            "zero_shot_stage1": {"cold_ndcg@20": 0.1193, "ultra_underground_ndcg@20": 0.0698},
            "ext_lb_stage2_strm": {"cold_ndcg@20": 0.1496, "ultra_underground_ndcg@20": 0.0756},
        },
        "academic_suite": {
            "magnatagatune_official_12_1_3": {
                "encoder_v1_base_concat": {
                    "test_macro_roc_auc": {"mean": 0.9127},
                    "unseen_artist_test": {"macro_roc_auc": {"mean": 0.9100}},
                }
            },
            "spotify_mpd_standalone": {
                "base_s1_pure_audio": {"stage2_strm_peak": {"cold_ndcg@20": {"mean": 0.0538}}},
                "base_s2_cross_platform_lb_cf": {
                    "stage2_strm_cap2": {"cold_ndcg@20": {"mean": 0.0870}},
                    "stage2_strm_peak": {"cold_ndcg@20": {"mean": 0.0935}},
                },
                "base_s2_cross_platform_lb_cf_plus_ext_pop": {
                    "stage2_strm_cap2": {"cold_ndcg@20": {"mean": 0.1648}},
                    "stage2_strm_peak": {"cold_ndcg@20": {"mean": 0.1719}},
                },
            },
        },
    }
    out_png = make_phase7_editorial_chart(res_p7, tmp_path / "p7_chart.png")
    assert out_png.exists() and out_png.stat().st_size > 10_000


def test_fm10_siglip2_per_prefix_scale_bias_and_fm1_hard_neg():
    """FM-10 & FM-1 fix: per-MRL-prefix (scale_d, bias_d), normalized SigLIP 2 / B, and hard-neg upweighting."""
    torch.manual_seed(11)
    crit = Stage2SigLIPTasteLoss(init_scale=10.0, init_bias=-4.0, hard_neg_weight=3.0)
    assert set(crit.logit_scale_by_dim.keys()) == {"64", "128", "256"}
    assert set(crit.logit_bias_by_dim.keys()) == {"64", "128", "256"}

    # 1. Per-prefix independent gradients & positive grad sign on w=0.20 < 0.50
    B = 32
    za = F.normalize(torch.randn(B, 256), dim=-1).requires_grad_(True)
    zb = F.normalize(torch.randn(B, 256), dim=-1).requires_grad_(True)
    pw = torch.full((B,), 0.20)
    loss, met = crit.mrl_siglip_loss(za, zb, pair_weights=pw)
    loss.backward()
    for d in ("64", "128", "256"):
        assert crit.logit_scale_by_dim[d].grad is not None and float(crit.logit_scale_by_dim[d].grad.abs()) > 0.0
        assert crit.logit_bias_by_dim[d].grad is not None and float(crit.logit_bias_by_dim[d].grad.abs()) > 0.0
    # Positive pairs must be pulled together (dL/d(za_i) . zb_i < 0) even with pw=0.20!
    assert float((za.grad * zb.detach()).sum(dim=-1).mean()) < -1e-4

    # 2. Normalized SigLIP 2 optimal bias for zero-similarity batch is ~ -log(B - 1), NOT shifted by +log(B)!
    # Evaluate loss at bias = -log(B-1) vs bias = +2.0 (where old split-mean shifted optimum)
    za_z = torch.zeros(B, 64)
    zb_z = torch.zeros(B, 64)
    with torch.no_grad():
        crit.logit_bias_by_dim["64"].fill_(-float(np.log(B - 1)))
        l_cal = float(crit.siglip_loss(za_z, zb_z, dim_key="64"))
        crit.logit_bias_by_dim["64"].fill_(2.0)
        l_bad = float(crit.siglip_loss(za_z, zb_z, dim_key="64"))
    assert l_cal < l_bad * 0.25, f"Normalized SigLIP 2 must prefer calibrated bias=-log(B-1): {l_cal} vs {l_bad}"

    # 3. FM-1 explicit hard-negative RDLAE edge strictly increases repulsion gradient on (0, 1)
    crit2 = Stage2SigLIPTasteLoss(init_scale=10.0, init_bias=-3.0, hard_neg_weight=3.5)
    a1 = F.normalize(torch.randn(8, 64), dim=-1)
    b1 = F.normalize(torch.randn(8, 64), dim=-1)
    a_base = a1.clone().detach().requires_grad_(True)
    crit2.siglip_loss(a_base, b1, dim_key="64").backward()
    g_base = float((a_base.grad[0] * b1[1]).sum())

    neg_m = torch.zeros((8, 8))
    neg_m[0, 1] = 1.0
    a_hn = a1.clone().detach().requires_grad_(True)
    crit2.siglip_loss(a_hn, b1, neg_weight_matrix=neg_m, dim_key="64").backward()
    g_hn = float((a_hn.grad[0] * b1[1]).sum())
    assert g_hn > g_base + 1e-4, f"Hard-neg edge must increase repulsion grad: base={g_base} vs hn={g_hn}"


def test_v12_01_rmsnorm_and_pool_fp16_no_silent_zero_collapse():
    """V12-01 fix: fp16 |x|=300 must NOT overflow x^2->inf->rsqrt(inf)=0 silently zeroing the token."""
    rn = RMSNorm(768).half()
    x = torch.randn(2, 16, 768, dtype=torch.float16) * 0.5
    x[0, 3, 7] = torch.tensor(300.0, dtype=torch.float16)  # 300^2 = 90000 > fp16 max 65504!
    y = rn(x)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()
    assert float(y[0, 3].abs().max()) > 0.5, f"Token silently zeroed under fp16 RMSNorm: max={y[0, 3].abs().max()}"

    pool = AttentiveStatsPool(128).half()
    xp = torch.randn(2, 32, 128, dtype=torch.float16) * 0.5
    xp[0, 5, 11] = torch.tensor(300.0, dtype=torch.float16)
    yp = pool(xp)
    assert yp.dtype == torch.float16 and torch.isfinite(yp).all()
    assert float(yp[0].abs().max()) > 0.1


def test_v12_02_conv2d_stem_mono_vs_stereo_invariance():
    """V12-02 fix: independent per-stream RMSNorms prevent mono side_mel=0 from shifting mid/cqt by 1.119x."""
    stem = FreqTimeConv2dStem(96, 48, 84, 12, c2d=16, c_aux=32, d_model=128).eval()
    torch.manual_seed(5)
    x_st = torch.randn(1, 240, 120)
    x_mo = x_st.clone()
    x_mo[:, 96:144, :] = 0.0  # mono side_mel = 0
    with torch.no_grad():
        mid_st = stem.mid_feat_norm(x_st[:, :96, :].transpose(1, 2))
        mid_mo = stem.mid_feat_norm(x_mo[:, :96, :].transpose(1, 2))
        cqt_st = stem.cqt_feat_norm(x_st[:, 144:228, :].transpose(1, 2))
        cqt_mo = stem.cqt_feat_norm(x_mo[:, 144:228, :].transpose(1, 2))
    assert torch.allclose(mid_st, mid_mo, atol=1e-7)
    assert torch.allclose(cqt_st, cqt_mo, atol=1e-7)


def test_v12_03_int8_per_channel_outlier_resilience(tmp_path: Path):
    """V12-03 fix: per_channel=True QInt8 preserves >=0.995 cosine even with 15x SwiGLU channel outliers."""
    torch.manual_seed(17)
    cfg = EncoderV1Config(
        tier="tiny_test", d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_dim=96, conv_kernel=7, stem_c2d=8, stem_c_aux=16, dropout=0.0, with_teacher_heads=False,
    )
    m = EigenRhythmEncoderV1(cfg).eval()
    with torch.no_grad():
        for blk in m.layers:
            blk.ff1.w12.weight[:4] *= 15.0
            blk.ff2.w12.weight[:4] *= 15.0
    fp32_p = tmp_path / "t_fp32.onnx"
    int8_p = tmp_path / "t_int8.onnx"
    export_fp32_onnx(m, fp32_p)
    quantize_dynamic_int8_onnx(fp32_p, int8_p, per_channel=True)
    rep = verify_onnx_parity(m, int8_p, min_cosine=0.995)
    assert min(v["cosine"] for v in rep.values()) >= 0.995


def test_ug1k_04_10s_48khz_reflect_pad_no_digital_silence(tmp_path: Path):
    """UG1K-04 fix: 48 kHz 10.0s ug1k audio resamples via scipy and reflect-pads with ZERO digital-silence cliff."""
    wav_48k_10s = tmp_path / "ug_10s_48k.wav"
    t = np.arange(48000 * 10, dtype=np.float32) / 48000.0
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.1 * np.sin(2.0 * np.pi * 880.0 * t)
    sf.write(wav_48k_10s, sig, 48000)
    feats, aux = _decode_and_stft_track([str(wav_48k_10s)])
    assert feats.shape == (1, 240, 1440) and aux.shape == (1, 1440, 4)
    # Final 5s (frames 960..1440) must NOT collapse into digital silence (-13.82 log_rms)!
    rms_first = float(aux[0, :960, 0].mean())
    rms_last = float(aux[0, 960:, 0].mean())
    assert abs(rms_first - rms_last) < 0.5, f"10s->15s tail collapsed to silence: first={rms_first:.2f} vs last={rms_last:.2f}"
    # Missing file must raise loudly instead of silently returning all-zero audio!
    with pytest.raises((RuntimeError, OSError, ValueError)):
        _decode_and_stft_track([str(tmp_path / "does_not_exist.opus")])


def test_p7_13_p7_14_p7_15_and_serv02_round3_fixes(tmp_path: Path):
    """Verify all Round 3 audit fixes: P7-13 (CF proj sig/unpack), P7-14 (mean-norm pw + train_colab wiring), P7-15 (bf16 autocast matmul fp32), SERV-02 (compat dynamics + clap2)."""
    from eigenrhythm.encoder_v1.compat import EncoderV1Store, to_signed_maxsim_inputs
    from eigenrhythm.encoder_v1.distill import relational_affinity_loss
    from eigenrhythm.model.unified_v3 import train_attentive_stats_cf_projector

    # 1. P7-13: exact signature (proj_dim, steps) + (model, emb) unpack on 5 audio views!
    rng = np.random.default_rng(19)
    N = 40
    views5 = [rng.standard_normal((N, d)).astype(np.float32) for d in (64, 64, 48, 32, 32)]
    arts = np.arange(N, dtype=np.int64) // 2
    pairs = np.array([[i, (i + 3) % N] for i in range(N) if arts[i] != arts[(i + 3) % N]], dtype=np.int64)
    w = np.ones(len(pairs), dtype=np.float32)
    svd_t = rng.standard_normal((N, 32)).astype(np.float32)
    svd_m = np.ones(N, dtype=bool)
    proj_m, cf_emb = train_attentive_stats_cf_projector(
        views5, pairs, w, arts, anchor_indices=(0, 1),
        svd_target=svd_t, svd_mask=svd_m, proj_dim=64, steps=5, batch_size=16, seed=7,
    )
    assert isinstance(cf_emb, np.ndarray) and cf_emb.shape == (N, 64)
    assert hasattr(proj_m, "forward")

    # 2. P7-14: mean-normalized pair_weights preserves invariance to global scale (0.41 vs 1.0) + train_colab wiring
    torch.manual_seed(23)
    crit = Stage2SigLIPTasteLoss(init_scale=10.0, init_bias=-4.0)
    za = F.normalize(torch.randn(16, 64), dim=-1)
    zb = F.normalize(torch.randn(16, 64), dim=-1)
    l_low = float(crit.siglip_loss(za, zb, pair_weights=torch.full((16,), 0.41), dim_key="64"))
    l_one = float(crit.siglip_loss(za, zb, pair_weights=torch.ones(16), dim_key="64"))
    assert abs(l_low - l_one) < 1e-6, f"P7-14 unnormalized pair_weights bias shift: {l_low} vs {l_one}"

    s2_src = generate_remote_train_script(ColabTrainConfig(stage="stage2", tier="nano", max_steps=10))
    for tok in ("idx_a=idx_a", "idx_b=idx_b", "neg_weight_matrix=neg_w_mat", "svd_target_a=svd_a"):
        assert tok in s2_src, f"P7-14 missing {tok} in train_colab.py Stage 2 script!"

    # 3. P7-15: relational_affinity_loss & siglip_loss stay exact fp32 inside bf16 autocast!
    za2 = F.normalize(torch.randn(16, 256), dim=-1)
    zb2 = F.normalize(torch.randn(16, 256), dim=-1)
    l_rel_fp32 = float(relational_affinity_loss(za2, zb2))
    l_sig_fp32 = float(crit.siglip_loss(za2, zb2, dim_key="256"))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        l_rel_bf16 = float(relational_affinity_loss(za2, zb2))
        l_sig_bf16 = float(crit.siglip_loss(za2, zb2, dim_key="256"))
    assert abs(l_rel_bf16 - l_rel_fp32) < 1e-6, f"P7-15 rel bf16 downcast error: {abs(l_rel_bf16 - l_rel_fp32)}"
    assert abs(l_sig_bf16 - l_sig_fp32) < 1e-6, f"P7-15 siglip bf16 downcast error: {abs(l_sig_bf16 - l_sig_fp32)}"

    # 4. SERV-02: compat.py never overwrites dynamics[..., 4:8] and persists clap2_emb!
    B, S, K = 2, 1, 6
    sc = torch.randn(B, S, 5, K, 256)
    sa = torch.full((B, S, K, 4), 0.95)  # high stem_active prob (~0.95)
    mu = torch.randn(B, S, 512)
    c2 = torch.randn(B, S, 512)
    cf = torch.randn(B, 256)
    dyn = torch.zeros(B, S, 16)
    dyn[..., 4:8] = torch.tensor([0.40, 0.30, 0.25, 0.05])  # true stem_energy_ratio (vocal=0.05 < 0.10!)
    traj = torch.zeros(B, S, 6)
    sm = to_signed_maxsim_inputs(sc, sa, mu, cf, dyn)
    assert torch.allclose(sm["raw_dynamics"][..., 4:8], dyn[..., 4:8], atol=1e-6), "SERV-02 dynamics[..., 4:8] overwritten!"

    store = EncoderV1Store.from_float_arrays(
        ["t:0", "t:1"], sc.numpy(), sa.numpy(), mu.numpy(), cf.numpy(), dyn.numpy(), traj.numpy(), clap2_emb=c2.numpy()
    )
    store_dir = tmp_path / "v12_store"
    store.save(store_dir)
    loaded = EncoderV1Store.load(store_dir)
    assert loaded.clap2_emb is not None and loaded.clap2_emb.shape == (B, S, 512)
    v2 = loaded.get_v2_arrays(["t:0", "t:1"], fields=("dynamics", "clap2_l"))
    assert np.allclose(v2["dynamics"][..., 4:8], dyn.numpy()[..., 4:8], atol=1e-2)
    assert "clap2_l" in v2 and v2["clap2_l"].shape == (B, S, 512)


def test_p7_16_and_p7_17_isolated_colab_import_collate_and_svd_mask(tmp_path: Path):
    """Round 4 fixes: isolated encoder_v1-only Colab import, partial-SVD DataLoader collate, sparse neg_edges, and P7-17 SVD mask."""
    import shutil
    import subprocess
    import sys

    from torch.utils.data import DataLoader

    from eigenrhythm.encoder_v1.datasets import CFPairRecord, Stage2CFPairAudioDataset

    # 1. P7-16 #1/#2/#4: Verify generated Stage-2 script imports numpy, uses sparse neg_edges (no dense NxN), and
    #    imports cleanly from an ISOLATED directory containing ONLY `encoder_v1/*.py` (zero other eigenrhythm modules!)
    s2_src = generate_remote_train_script(ColabTrainConfig(stage="stage2", tier="nano", max_steps=5))
    assert "import numpy as np" in s2_src
    assert "neg_lut = torch.zeros((n_keys, n_keys)" not in s2_src
    assert "from eigenrhythm.encoder_v1.distill import (" in s2_src and "build_adamw_param_groups" in s2_src
    assert "from eigenrhythm.encoder_v1.train_colab import" not in s2_src

    iso_root = tmp_path / "iso_colab"
    iso_pkg = iso_root / "eigenrhythm" / "encoder_v1"
    iso_pkg.mkdir(parents=True)
    (iso_root / "eigenrhythm" / "__init__.py").write_text("")
    src_pkg = Path(__file__).resolve().parents[1] / "src" / "eigenrhythm" / "encoder_v1"
    for pyf in src_pkg.glob("*.py"):
        shutil.copy2(pyf, iso_pkg / pyf.name)

    cmd = [
        sys.executable,
        "-c",
        (
            f"import sys; sys.path = [{str(iso_root)!r}] + [p for p in sys.path if not p.endswith('/src') and 'seimei' not in p]; "
            "import eigenrhythm, eigenrhythm.encoder_v1 as ev1; "
            f"assert str(ev1.__file__).startswith({str(iso_root)!r}), ev1.__file__; "
            "from eigenrhythm.encoder_v1.augs import DomainAugConfig; "
            "from eigenrhythm.encoder_v1.datasets import Stage2CFPairAudioDataset; "
            "from eigenrhythm.encoder_v1.distill import build_adamw_param_groups, Stage2SigLIPTasteLoss; "
            "from eigenrhythm.encoder_v1.model import build_encoder_v1; "
            "print('ISOLATED_IMPORT_OK')"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "ISOLATED_IMPORT_OK" in res.stdout, f"Isolated Colab import failed:\n{res.stderr}"

    # 2. P7-16 #3: Partial svd_by_key DataLoader collate MUST NOT crash with KeyError('svd_a')
    wavs = {}
    for k in ("t0", "t1", "t2", "t3"):
        wp = tmp_path / f"{k}.wav"
        sf.write(wp, np.zeros((24000, 2), dtype=np.float32), 24000)
        wavs[k] = str(wp)
    recs = [
        CFPairRecord("t0", "t1", 0.9, 0, 1),  # both have SVD
        CFPairRecord("t2", "t3", 0.7, 2, 3),  # neither has SVD
        CFPairRecord("t0", "t3", 0.5, 0, 3),  # mixed!
    ]
    svd_partial = {"t0": np.ones(64, dtype=np.float32), "t1": np.ones(64, dtype=np.float32)}
    ds = Stage2CFPairAudioDataset(recs, wavs, svd_by_key=svd_partial, chunk_samples=24000)
    batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
    assert batch["svd_a"].shape == (3, 64) and batch["svd_b"].shape == (3, 64)
    assert batch["has_svd_a"].tolist() == [True, False, True]
    assert batch["has_svd_b"].tolist() == [True, False, False]

    # 3. P7-17: Zero-norm SVD targets must be masked out and NOT dilute l_svd!
    crit = Stage2SigLIPTasteLoss(svd_weight=1.0, anchor_weight=0.0)
    pred = F.normalize(torch.randn(4, 64), dim=-1)
    tgt_all = pred.clone()
    tgt_half = pred.clone()
    tgt_half[2:] = 0.0  # missing SVD rows!
    oa = {"cf_emb": F.normalize(torch.randn(2, 256), dim=-1), "cf_svd": pred[:2]}
    ob = {"cf_emb": F.normalize(torch.randn(2, 256), dim=-1), "cf_svd": pred[2:]}
    _, m_all = crit(oa, ob, svd_target_a=tgt_all[:2], svd_target_b=tgt_all[2:])
    _, m_half = crit(oa, ob, svd_target_a=tgt_half[:2], svd_target_b=tgt_half[2:])
    assert m_all["loss_svd"] < 1e-5 and m_half["loss_svd"] < 1e-5, f"P7-17 zero-norm SVD leaked into loss: {m_half}"


def test_wave1_a06_a27_cradiov4_dinov3_dispersive_cwd_and_falcon():
    """Wave-1 TIER-1 upgrades (A06 + A27): C-RADIOv4 disp norm, DINOv3 Gram anchor, Dispersive Loss, CWD, and FALCON."""
    from eigenrhythm.encoder_v1.distill import (
        apply_cautious_weight_decay,
        dinov3_gram_anchor_loss,
        dispersive_loss,
    )

    torch.manual_seed(31)
    # 1. C-RADIOv4 running angular-dispersion norm updates disp_ema buffers cleanly on narrow vs wide cones
    crit1 = AMRadioMultiTeacherLoss(use_angular_dispersion_norm=True, disp_momentum=0.5, dispersive_weight=0.05)
    crit1.train()
    B = 8
    narrow_base = F.normalize(torch.ones(1, 512) + 0.05 * torch.randn(B, 512), dim=-1)  # tight cone (~0.98 cos)
    wide_base = F.normalize(torch.randn(B, 512), dim=-1)                                # isotropic (~0.0 cos)
    d_narrow = float(crit1._angular_disp_scale("clap2", narrow_base))
    d_wide = float(crit1._angular_disp_scale("mulan", wide_base))
    assert d_narrow < d_wide, f"C-RADIOv4 must assign smaller dispersion scale to narrow cone: {d_narrow} vs {d_wide}"

    # 2. DINOv3 Gram anchor is rotation-invariant & penalizes intra-track geometry distortion
    s_a = F.normalize(torch.randn(4, 5, 6, 32), dim=-1)
    q_orth, _ = torch.linalg.qr(torch.randn(32, 32))
    s_rot = s_a @ q_orth
    assert float(dinov3_gram_anchor_loss(s_rot, s_a)) < 1e-6, "DINOv3 Gram anchor must be rotation-invariant!"
    assert float(dinov3_gram_anchor_loss(F.normalize(torch.randn_like(s_a), dim=-1), s_a)) > 0.05

    # 3. Kaiming He Dispersive Loss penalizes collapsed cones much harder than uniform embeddings
    z_col = F.normalize(torch.ones(16, 64) + 0.01 * torch.randn(16, 64), dim=-1)
    z_uni = F.normalize(torch.randn(16, 64), dim=-1)
    assert float(dispersive_loss(z_col)) > float(dispersive_loss(z_uni)) + 1.0

    # 4. Cautious Weight Decay (2510.12402) decays ONLY entries where grad * param > 0
    p = torch.nn.Parameter(torch.tensor([2.0, -2.0, 2.0, -2.0]))
    p.grad = torch.tensor([1.0, 1.0, -1.0, -1.0])  # grad*p = [+2, -2, -2, +2] -> only idx 0 & 3 decay!
    opt = torch.optim.AdamW([{"params": [p], "lr": 0.1, "weight_decay": 0.0, "cwd_weight_decay": 0.5}])
    apply_cautious_weight_decay(opt)
    assert float(p.data[0]) < 2.0 and float(p.data[3]) > -2.0  # decayed toward 0
    assert abs(float(p.data[1]) - (-2.0)) < 1e-6 and abs(float(p.data[2]) - 2.0) < 1e-6  # untouched!

    # 5. FALCON (A27) downweights unlabeled high-audio-sim off-diagonal negatives while preserving explicit B_ij < 0 hard negs!
    # Use orthonormal basis rows so (a.grad[0] * zb[1]).sum() isolates ONLY the (0, 1) negative pair with strictly positive sign!
    crit2 = Stage2SigLIPTasteLoss(init_scale=10.0, init_bias=-3.0, hard_neg_weight=2.5, falcon_thresh=0.55, falcon_alpha=0.80)
    za = torch.eye(8, 64, dtype=torch.float32)
    zb = torch.eye(8, 64, dtype=torch.float32)
    asim = torch.zeros((8, 8))
    asim[0, 1] = 0.95  # very high acoustic similarity on off-diagonal (0, 1)

    a_no_f = za.clone().detach().requires_grad_(True)
    crit2.siglip_loss(a_no_f, zb, dim_key="64").backward()
    g_base = float((a_no_f.grad[0] * zb[1]).sum())
    assert g_base > 0.0, f"Off-diagonal negative repulsion gradient must be strictly positive, got {g_base}"

    # Unlabeled acoustic twin -> FALCON strictly reduces positive repulsion magnitude!
    a_fal = za.clone().detach().requires_grad_(True)
    crit2.siglip_loss(a_fal, zb, audio_sim_matrix=asim, dim_key="64").backward()
    g_fal = float((a_fal.grad[0] * zb[1]).sum())
    assert g_fal > 0.0, f"FALCON gradient must keep positive repulsion sign, got {g_fal}"
    assert abs(g_fal) < abs(g_base) * 0.5, f"FALCON must downweight unlabeled acoustic twin repulsion: base={g_base} vs fal={g_fal}"

    # Negative control: disabling FALCON (falcon_alpha=0.0) must fail the downweighting check!
    crit_no_fal = Stage2SigLIPTasteLoss(init_scale=10.0, init_bias=-3.0, hard_neg_weight=2.5, falcon_thresh=0.55, falcon_alpha=0.0)
    a_fal_off = za.clone().detach().requires_grad_(True)
    crit_no_fal.siglip_loss(a_fal_off, zb, audio_sim_matrix=asim, dim_key="64").backward()
    g_fal_off = float((a_fal_off.grad[0] * zb[1]).sum())
    assert abs(g_fal_off - g_base) < 1e-6 and not (abs(g_fal_off) < abs(g_base) * 0.5)

    # Explicit B_ij < 0 hard negative -> MUST NOT be downweighted by FALCON (keeps full 2.5x hard_neg_weight repulsion!)
    neg_m = torch.zeros((8, 8))
    neg_m[0, 1] = 1.0
    a_hn = za.clone().detach().requires_grad_(True)
    crit2.siglip_loss(a_hn, zb, neg_weight_matrix=neg_m, audio_sim_matrix=asim, dim_key="64").backward()
    g_hn = float((a_hn.grad[0] * zb[1]).sum())
    assert g_hn > 0.0, f"Hard-negative gradient must be strictly positive, got {g_hn}"
    assert abs(g_hn) > abs(g_base) * 1.5, f"Explicit B_ij < 0 hard negative must bypass FALCON: base={g_base} vs hn={g_hn}"
    assert g_hn == pytest.approx(2.5 * g_base, rel=1e-4)

    # Negative control: disabling neg_weight_matrix must fail the hard-negative boost check!
    a_hn_off = za.clone().detach().requires_grad_(True)
    crit2.siglip_loss(a_hn_off, zb, neg_weight_matrix=None, audio_sim_matrix=asim, dim_key="64").backward()
    g_hn_off = float((a_hn_off.grad[0] * zb[1]).sum())
    assert g_hn_off == pytest.approx(g_fal, rel=1e-5) and not (abs(g_hn_off) > abs(g_base) * 1.5)


def test_mbid_and_nfkd_dedup_catches_diacritic_and_romanization_aliases():
    """Verify primary-source MBID + NFKD diacritic dedup catches exact recording, artist MBID, and diacritic aliases."""
    assert normalize_artist_nfkd("Sisqó") == normalize_artist_nfkd("Sisqo") == "sisqo"
    assert normalize_artist_nfkd("Som Imaginário") == normalize_artist_nfkd("Som Imaginario") == "som imaginario"
    assert normalize_artist_nfkd("José Larralde") == normalize_artist_nfkd("Jose Larralde") == "jose larralde"

    train_recs = [
        {"track_id": 6600, "artist": "UK", "norm_artist": "uk", "title": "In The Dead Of Night", "recording_mbid": "rec-uk-1", "artist_mbid": "art-uk"},
        {"track_id": 101, "artist": "Hideki Naganuma", "norm_artist": "hideki naganuma", "title": "A", "recording_mbid": "rec-hn-1", "artist_mbid": "art-hn"},
        {"track_id": 102, "artist": "Sisqo", "norm_artist": "sisqo", "title": "B", "recording_mbid": "rec-sq-1", "artist_mbid": "art-sq"},
    ]
    eval_recs = [
        {"track_id": 18272, "artist": "U.K.", "norm_artist": "u.k.", "title": "In The Dead Of Night", "recording_mbid": "rec-uk-1", "artist_mbid": "art-uk", "pop_tier": "indie_underground"},
        {"track_id": 201, "artist": "長沼英樹", "norm_artist": "長沼英樹", "title": "C", "recording_mbid": "rec-hn-2", "artist_mbid": "art-hn", "pop_tier": "ultra_underground"},
        {"track_id": 202, "artist": "Sisqó", "norm_artist": "sisqó", "title": "D", "recording_mbid": "rec-sq-2", "artist_mbid": "", "pop_tier": "ultra_underground"},
        {"track_id": 203, "artist": "Unique Artist", "norm_artist": "unique artist", "title": "E", "recording_mbid": "rec-u-1", "artist_mbid": "art-u", "pop_tier": "ultra_underground"},
    ]
    rep = audit_catalog_mbid_and_nfkd_overlap(train_recs, eval_recs)
    assert len(rep["exact_norm_artist_overlaps"]) == 0  # string-only exact norm_artist misses all 3!
    assert len(rep["recording_mbid_overlaps"]) == 1
    assert rep["artist_mbid_overlap_count"] == 2
    assert rep["artist_mbid_overlap_track_count"] == 2
    assert rep["artist_mbid_overlap_ultra_track_count"] == 1
    assert len(rep["nfkd_artist_overlaps"]) == 1 and rep["nfkd_artist_overlaps"][0][0] == "sisqo"


@pytest.mark.skipif(
    not Path("/home/q/Development/Projects/music-discovery/data/phase7_v12/local_pack/stage2_cf_targets.npz").exists(),
    reason="local_pack not built yet",
)
def test_local_pack_zero_leakage_and_whitened_stems():
    """Verify live local_pack has 0% R6/1k/ug1k overlap, RET-01 full late-index degree, FM-1 neg pairs, FM-4 dedup, and P7-01 stems."""
    import json
    import sqlite3

    p = Path("/home/q/Development/Projects/music-discovery/data/phase7_v12/local_pack")
    with np.load("/home/q/Development/Projects/music-discovery/data/bench_p6/fast_pack_p6f.npz", allow_pickle=False) as fp:
        r6 = set(int(x) for x in fp["held_r6_indices"].tolist())
    with np.load(p / "stage2_cf_targets.npz", allow_pickle=False) as d:
        orig = d["orig_train_indices"]
        pairs = d["pairs"]
        n_rdlae = int(d["n_rdlae_pairs"])
        neg_pairs = d["neg_pairs"]
        assert set(int(x) for x in orig.tolist()).isdisjoint(r6), "R6 track leaked into local_pack!"
        # DATA-02: verify exact norm_artist disjointness AND audit primary-source MBID + NFKD overlap with ug1k (17,303)
        bl = json.loads((p / "dedup_blocklist.json").read_text())
        ug_arts = set(bl["ug1k_artists"])
        keys_p6 = json.loads(Path("/home/q/Development/Projects/music-discovery/data/bench_p6/embeddings_v2/keys.json").read_text())
        train_tids_p6 = {int(keys_p6[int(o)].split(":")[1]) for o in orig.tolist()}
        con = sqlite3.connect("file:/home/q/Development/Projects/music-discovery/data/bench_p6/corpus.sqlite?mode=ro", uri=True)
        p6_rows = con.execute("SELECT track_id, artist, title, norm_artist, recording_mbid, artist_mbid FROM catalog_tracks").fetchall()
        con.close()
        train_recs = [
            {"track_id": int(tid), "artist": a, "title": t, "norm_artist": na, "recording_mbid": rmb, "artist_mbid": amb}
            for tid, a, t, na, rmb, amb in p6_rows
            if int(tid) in train_tids_p6
        ]
        train_arts = {(r["norm_artist"] or "").strip().lower() for r in train_recs}
        assert train_arts.isdisjoint(ug_arts), f"DATA-02 ug1k exact norm_artist overlap in local_pack: {len(train_arts & ug_arts)}"

        ug_emb_p = Path("/home/q/Development/Projects/music-discovery/data/phase7_v12/emb_ug1k_base_s2_rocm.npz")
        ug_db_p = Path("/home/q/Development/Projects/music-discovery/data/bench_underground_1k/corpus.sqlite")
        if ug_emb_p.exists() and ug_db_p.exists():
            with np.load(ug_emb_p, allow_pickle=False) as du:
                ug_eval_tids = {int(k.split(":")[1]) for k in du["keys"].tolist()}
            con_u = sqlite3.connect(f"file:{ug_db_p}?mode=ro", uri=True)
            ug_rows = con_u.execute("SELECT track_id, artist, title, norm_artist, recording_mbid, artist_mbid, pop_tier FROM catalog_tracks").fetchall()
            con_u.close()
            eval_recs = [
                {"track_id": int(tid), "artist": a, "title": t, "norm_artist": na, "recording_mbid": rmb, "artist_mbid": amb, "pop_tier": pt}
                for tid, a, t, na, rmb, amb, pt in ug_rows
                if int(tid) in ug_eval_tids
            ]
            mbid_rep = audit_catalog_mbid_and_nfkd_overlap(train_recs, eval_recs)
            # Audited frozen v1.2 local_pack residual MBID/NFKD alias overlap (disclosed in BENCHMARK_PHASE7_V1.md: 0.11%)
            assert len(mbid_rep["recording_mbid_overlaps"]) <= 1
            assert mbid_rep["artist_mbid_overlap_count"] <= 15
            assert mbid_rep["artist_mbid_overlap_track_count"] <= 19
            assert mbid_rep["artist_mbid_overlap_ultra_track_count"] <= 5
            assert len(mbid_rep["nfkd_artist_overlaps"]) <= 3
        # RET-01: late-index decile retains full top_k=45 symmetric degree (vs old 3.1 / 22.17x collapse!)
        rdlae_p = pairs[:n_rdlae]
        deg = np.bincount(rdlae_p.ravel(), minlength=len(orig))
        d9 = float(deg[9 * len(orig) // 10 :].mean())
        assert d9 >= 44.0, f"RET-01 late-index starvation still present: d9={d9:.1f} < 44"
        # FM-1: signed negative RDLAE edges present and strictly cross-artist / zero-R6
        assert len(neg_pairs) > 50_000, f"Expected >50k FM-1 signed negative RDLAE pairs, got {len(neg_pairs)}"
        art = d["track_artist_id"]
        assert np.all(art[neg_pairs[:, 0]] != art[neg_pairs[:, 1]])
        # FM-4: verify ZERO exact-duplicate deezer_track_id or collab pairs survive in positive CF pairs
        dup_pairs = d["dup_or_collab_pairs"]
        assert len(dup_pairs) > 0
        dup_set = {(int(min(a, b)), int(max(a, b))) for a, b in dup_pairs.tolist()}
        for a, b in pairs[:20000].tolist():
            lo, hi = (a, b) if a < b else (b, a)
            assert (lo, hi) not in dup_set, f"FM-4 dup/collab pair ({lo}, {hi}) leaked into positive CF pairs!"

    # Verify P7-01 whitened stems exist and have |rand_cos| < 0.15
    assert (p / "bench_omar_stems_w.npy").exists()
    assert not (p / "bench_omar_stems.npy").exists()
    st_w = np.load(p / "bench_omar_stems_w.npy", mmap_mode="r")
    with np.load(p / "bench_teachers_core.npz", allow_pickle=False) as tc:
        sact = tc["stem_active"].reshape(-1, 4)
    st_flat = st_w.reshape(-1, 4, 3, 1024)
    for si in range(4):
        vals = np.asarray(st_flat[sact[:, si], si, 1, :], dtype=np.float32)
        rep = check_embedding_health(vals[:2048], max_anisotropy=0.15, seed=7)
        assert abs(rep["mean_pair_cosine"]) < 0.15, f"Stem {si} failed isotropy: {rep}"


def test_phase7_eval_setrank_r6_caller_uses_track_indices_and_held_r6() -> None:
    """Blocker 5: phase7_eval passes return_track_indices=True and held_r6_indices to R6 SetRank/alpha tuning."""
    import inspect

    from eigenrhythm.bench import phase7_eval
    from eigenrhythm.bench.phase6g import (
        _build_setrank_dataset_chunked,
        _tune_splice_alpha_internal,
        make_p6g_v3_config,
    )
    from eigenrhythm.model.heads_v2 import compute_csls_hubness

    src = inspect.getsource(phase7_eval.run_bench_p6_suite)
    assert "return_track_indices=True" in src
    assert "is_r6=True, held_r6_indices=held_r6" in src

    # Exercise the exact SetRank R6 dataset + alpha-tuning path end-to-end on synthetic CPU data
    rng = np.random.default_rng(53)
    n_tracks, n_arts, d = 60, 12, 16
    arts = np.arange(n_tracks, dtype=np.int64) % n_arts
    held_r6 = np.arange(0, 15, dtype=np.int64)
    held_r6_set = set(held_r6.tolist())
    views_rr: dict[str, np.ndarray] = {}
    for vn in ("cf_s", "cf_m", "mu_s", "mert_s", "clap2_s", "omar_w", "stems_w"):
        e = rng.standard_normal((n_tracks, d)).astype(np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        views_rr[vn] = e
    for vn, rk in (
        ("cf_s", "r_cf_s"),
        ("mu_s", "r_mu_s"),
        ("mert_s", "r_mert_s"),
        ("clap2_s", "r_clap2_s"),
        ("omar_w", "r_omar"),
        ("stems_w", "r_stems"),
    ):
        views_rr[rk] = compute_csls_hubness(views_rr[vn], 10)

    tr_users = [
        {
            "train_items": (np.array([15, 16, 17], dtype=np.int64), np.array([1.5, 1.0, 2.0], dtype=np.float32)),
            "seen_artists": {int(arts[15]), int(arts[16]), int(arts[17])},
            "test_plays": {30: 2.0, 45: 1.0},
        }
        for _ in range(4)
    ]
    X_tr, Y_tr, A_tr, C_tr = _build_setrank_dataset_chunked(
        tr_users, views_rr, {}, arts, make_p6g_v3_config(), top_k=15, exclude_track_ids=held_r6_set, chunk_size=4, return_track_indices=True
    )
    assert X_tr.shape == (4, 15, 47) and Y_tr.shape == (4, 15)
    assert np.array_equal(A_tr, arts[C_tr])
    assert int(C_tr.max()) >= n_arts

    val_users = [
        {"r6_test_tracks": {int(held_r6[ui % len(held_r6)])}, "c_seen_artists": {0, 1}}
        for ui in range(4)
    ]
    base_r = rng.standard_normal((4, n_tracks)).astype(np.float32)
    cands_r = [held_r6.copy() for _ in range(4)]
    preds_r = rng.standard_normal((4, len(held_r6))).astype(np.float32)
    alpha_r, grid_r = _tune_splice_alpha_internal(
        base_r, cands_r, preds_r, val_users, arts, is_r6=True, held_r6_indices=held_r6
    )
    assert 0.0 <= alpha_r <= 1.0
    assert isinstance(grid_r, dict) and len(grid_r) > 0
    assert all(np.isfinite(v) for v in grid_r.values())
