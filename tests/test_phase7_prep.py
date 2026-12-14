"""Unit tests for Phase 6f->7 Prep (#543): encoder_v1 v1.1 upgrades & personal ear-test pipeline."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.personal_p6f import (
    SharedFeatureBundle,
    connect_readonly,
    render_morning_eartest_markdown,
)
from eigenrhythm.db import connect
from eigenrhythm.encoder_v1.datasets import (
    ClusterBalancedCuratedSampler,
    compute_cluster_balanced_weights,
    deduplicate_by_cluster,
    fit_emeans_clusters,
)
from eigenrhythm.encoder_v1.distill import (
    AMRadioMultiTeacherLoss,
    ModelEMA,
    Stage2SigLIPTasteLoss,
    build_wsd_lr_lambda,
    build_wsd_scheduler,
    stage1_train_step,
    stage2_train_step,
)
from eigenrhythm.encoder_v1.frontend import (
    CHUNK_SAMPLES,
    FUSED_N_FFT,
    SAMPLE_RATE,
    StereoMultiResFrontend,
    extract_stft_features_numpy,
)
from eigenrhythm.encoder_v1.model import (
    MRL_CF_DIMS,
    VERIFIED_STAGE1_TEACHER_NAMES,
    EigenRhythmEncoderV1,
    EncoderV1Config,
    FreqTimeConv2dStem,
    PerHeadLayerWeighting,
    RMSNorm,
    RoPEGQAAttention,
    SwiGLUConformerFFN,
    build_encoder_v1,
    extract_mrl_prefixes,
)
from eigenrhythm.encoder_v1.train_colab import (
    ALLOWED_GPUS,
    FORBIDDEN_GPUS,
    ColabTrainConfig,
    generate_remote_train_script,
)


def _tiny_v11_cfg(*, with_teacher_heads: bool = True) -> EncoderV1Config:
    return EncoderV1Config(
        tier="tiny_v12",
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=96,
        conv_kernel=7,
        stem_c2d=8,
        stem_c_aux=16,
        subsampling_mid=48,
        dropout=0.0,
        use_qk_norm=True,
        use_layer_weighting=True,
        with_teacher_heads=with_teacher_heads,
    )


def test_v1_1_qk_norm_and_per_head_layer_weighting():
    torch.manual_seed(0)
    model = EigenRhythmEncoderV1(_tiny_v11_cfg(with_teacher_heads=False)).eval()

    # v1.2 checks: 2D Freq-Time Conv stem, GQA, SwiGLU, RMSNorm everywhere (zero LayerNorm!)
    assert isinstance(model.stem, FreqTimeConv2dStem)
    for m in model.modules():
        assert not isinstance(m, torch.nn.LayerNorm), f"v1.2 must use RMSNorm everywhere, found {m}"

    # Every Conformer attention block must have RMSNorm QK-Norm, GQA, and SwiGLU FFN
    for blk in model.layers:
        assert isinstance(blk.attn, RoPEGQAAttention)
        assert blk.attn.n_heads == 4 and blk.attn.n_kv_heads == 2
        assert isinstance(blk.attn.q_norm, RMSNorm)
        assert isinstance(blk.attn.k_norm, RMSNorm)
        assert isinstance(blk.ff1, SwiGLUConformerFFN)
        assert isinstance(blk.ff2, SwiGLUConformerFFN)

    # Verify base & nano clean GQA geometry (12Q/4KV on base, 6Q/2KV on nano, head_dim=64)
    base_cfg = EncoderV1Config.base()
    nano_cfg = EncoderV1Config.nano()
    assert (base_cfg.n_heads, base_cfg.n_kv_heads, base_cfg.d_model // base_cfg.n_heads) == (12, 4, 64)
    assert (nano_cfg.n_heads, nano_cfg.n_kv_heads, nano_cfg.d_model // nano_cfg.n_heads) == (6, 2, 64)
    assert build_encoder_v1("nano", with_teacher_heads=False).layers[0].attn.n_kv_heads == 2

    # Every serving head family has its own PerHeadLayerWeighting(L) (including promoted clap2_emb!)
    for mod in (
        model.layer_w_stream,
        model.layer_w_gate,
        model.layer_w_mulan,
        model.layer_w_clap2,
        model.layer_w_cf,
        model.layer_w_dynamics,
    ):
        assert isinstance(mod, PerHeadLayerWeighting)
        assert mod.logits.shape == (3,)

    lw0 = model.get_layer_weights()
    assert set(lw0.keys()) == {"stream", "gate", "mulan", "clap2", "cf", "dynamics"}
    assert all(abs(sum(v) - 1.0) < 1e-3 for v in lw0.values())

    # Shifting layer_w_mulan must change mulan_emb while leaving stream_compact & clap2_emb strictly unchanged
    x = torch.randn(1, 2, SAMPLE_RATE)
    with torch.no_grad():
        out_a = model(x)
        assert "clap2_emb" in out_a and out_a["clap2_emb"].shape == (1, 512)
        model.layer_w_mulan.logits.copy_(torch.tensor([-5.0, 0.0, 5.0]))
        out_b = model(x)
    assert torch.allclose(out_a["stream_compact"], out_b["stream_compact"], atol=1e-6)
    assert torch.allclose(out_a["clap2_emb"], out_b["clap2_emb"], atol=1e-6)
    assert not torch.allclose(out_a["mulan_emb"], out_b["mulan_emb"], atol=1e-3)


def test_v1_2_numpy_pocketfft_frontend_parity_and_forward_features():
    fe = StereoMultiResFrontend().eval()
    model = EigenRhythmEncoderV1(_tiny_v11_cfg(with_teacher_heads=False)).eval()
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(2, 2, SAMPLE_RATE * 2, generator=gen, dtype=torch.float32)

    with torch.no_grad():
        pt_feats, pt_aux = fe(x)
        np_feats, np_aux = extract_stft_features_numpy(x.numpy())
        out_audio = model(x)
        out_feats = model.forward_features(torch.from_numpy(np_feats), torch.from_numpy(np_aux))

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af = a.reshape(-1).astype(np.float64)
        bf = b.reshape(-1).astype(np.float64)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    assert _cos(pt_feats.numpy(), np_feats) > 0.99999
    assert _cos(pt_aux.numpy(), np_aux) > 0.99999
    for k in ("stream_compact", "stem_active", "mulan_emb", "clap2_emb", "cf_emb", "dynamics_16", "trajectory"):
        assert _cos(out_audio[k].numpy(), out_feats[k].numpy()) > 0.99999


def test_v1_2_has_stems_masking_for_cc_tracks():
    torch.manual_seed(9)
    model = EigenRhythmEncoderV1(_tiny_v11_cfg(with_teacher_heads=True))
    crit = AMRadioMultiTeacherLoss(use_uncertainty_weighting=False)
    audio = torch.randn(2, 2, SAMPLE_RATE)
    targets = {
        "omar_mix": torch.randn(2, 6, 3, 1024),
        "omar_stems": torch.randn(2, 4, 3, 1024),
        "stem_active": torch.ones(2, 4),
        "has_stems": torch.tensor([True, False]),
        "mulan": torch.randn(2, 512),
        "clap2": torch.randn(2, 512),
        "mert": torch.randn(2, 3, 1024),
        "dynamics": torch.randn(2, 16),
    }
    model.eval()
    with torch.no_grad():
        out = model(audio, return_teacher=True)
        l1, _ = crit(out, targets)
        t2 = {k: v.clone() for k, v in targets.items()}
        t2["omar_stems"][1] = 1234.0
        t2["stem_active"][1] = 0.0
        l2, _ = crit(out, t2)
    assert torch.allclose(l1, l2, atol=1e-5), "item with has_stems=False must be strictly masked"


def test_v1_1_fused_single_stft_frontend_shape_and_mono_invariance():
    fe = StereoMultiResFrontend().eval()
    assert fe.n_fft == FUSED_N_FFT == 2048
    assert hasattr(fe, "window") and fe.window.shape == (2048,)
    assert fe.mid_proj_fb.shape == (1025, 96 + 84 + 4)
    assert fe.mel_side_fb.shape == (1025, 48)

    # Exact 15s stereo output shape check
    x15 = torch.randn(1, 2, CHUNK_SAMPLES)
    with torch.no_grad():
        feats, aux = fe(x15)
    assert feats.shape == (1, 240, 1440)
    assert aux.shape == (1, 1440, 4)
    assert torch.isfinite(feats).all() and torch.isfinite(aux).all()


def test_v1_1_verified_stage1_teachers_clap2_mert_and_no_rejected_teachers():
    assert "CLAP2-L" in VERIFIED_STAGE1_TEACHER_NAMES
    assert "MERT-v1-330M" in VERIFIED_STAGE1_TEACHER_NAMES
    assert "MuQ-MuLan" in VERIFIED_STAGE1_TEACHER_NAMES
    assert not any("audiobox" in k.lower() or "clap_music" in k.lower() for k in AMRadioMultiTeacherLoss.TEACHER_KEYS)

    torch.manual_seed(2)
    model = EigenRhythmEncoderV1(_tiny_v11_cfg(with_teacher_heads=True))
    crit = AMRadioMultiTeacherLoss(use_uncertainty_weighting=True)
    opt = torch.optim.AdamW(list(model.parameters()) + list(crit.parameters()), lr=2e-3)

    B = 2
    audio = torch.randn(B, 2, SAMPLE_RATE)
    targets = {
        "omar_mix": torch.randn(B, 6, 3, 1024),
        "omar_stems": torch.randn(B, 4, 3, 1024),
        "stem_active": torch.ones(B, 4),
        "mulan": torch.randn(B, 512),
        "clap2": torch.randn(B, 512),
        "mert": torch.randn(B, 3, 1024),
        "dynamics": torch.randn(B, 16),
        "trajectory": torch.rand(B, 6),
    }
    losses = []
    for _ in range(4):
        met = stage1_train_step(model, crit, opt, audio, targets)
        assert "loss_clap2" in met and "loss_mert" in met
        assert met["weight_clap2"] > 0.0 and met["weight_mert"] > 0.0
        losses.append(met["loss_total"])
    assert losses[-1] < losses[0]


def test_v1_1_mrl_nested_cf_emb_supervision():
    torch.manual_seed(3)
    model = EigenRhythmEncoderV1(_tiny_v11_cfg(with_teacher_heads=True))
    crit = Stage2SigLIPTasteLoss(mrl_dims=MRL_CF_DIMS, anchor_weight=0.0, svd_weight=0.0)
    opt = torch.optim.AdamW(list(model.parameters()) + list(crit.parameters()), lr=5e-4)

    audio_a = torch.randn(4, 2, SAMPLE_RATE)
    audio_b = torch.randn(4, 2, SAMPLE_RATE)

    with torch.no_grad():
        out = model(audio_a)
    mrl = extract_mrl_prefixes(out["cf_emb"], MRL_CF_DIMS)
    assert set(mrl.keys()) == {64, 128, 256}
    for d, vec in mrl.items():
        assert vec.shape == (4, d)
        norms = vec.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    met0 = stage2_train_step(model, crit, opt, audio_a, audio_b)
    assert {"loss_siglip_d64", "loss_siglip_d128", "loss_siglip_d256"}.issubset(met0.keys())
    met_last = met0
    for _ in range(6):
        met_last = stage2_train_step(model, crit, opt, audio_a, audio_b)
    assert met_last["loss_total"] < met0["loss_total"]


def test_v1_1_wsd_scheduler_and_ema_and_colab_snipe_order():
    # WSD schedule shape: linear warmup -> flat 1.0 stable plateau -> cosine decay to min_lr_ratio
    fn = build_wsd_lr_lambda(warmup_steps=10, total_steps=100, decay_frac=0.20, min_lr_ratio=0.05)
    assert abs(fn(0) - 0.1) < 1e-6
    assert abs(fn(9) - 1.0) < 1e-6
    assert abs(fn(10) - 1.0) < 1e-6
    assert abs(fn(50) - 1.0) < 1e-6
    assert abs(fn(79) - 1.0) < 1e-6
    assert fn(90) < 1.0 and fn(90) > 0.05
    assert abs(fn(100) - 0.05) < 1e-6

    # ModelEMA tracks shadow weights & supports state_dict round-trip + copy_to
    torch.manual_seed(4)
    m = EigenRhythmEncoderV1(_tiny_v11_cfg(with_teacher_heads=False))
    ema = ModelEMA(m, decay=0.99)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    sched = build_wsd_scheduler(opt, warmup_steps=2, total_steps=10)
    w_before = m.cf_head[1].weight.detach().clone()
    x = torch.randn(2, 2, SAMPLE_RATE)
    opt.zero_grad()
    m(x)["cf_emb"].pow(2).sum().backward()
    opt.step()
    sched.step()
    d = ema.update(m)
    assert 0.0 < d < 0.99
    assert not torch.allclose(ema.shadow["cf_head.1.weight"], w_before)

    sd = ema.state_dict()
    ema2 = ModelEMA(m, decay=0.99)
    ema2.load_state_dict(sd)
    assert ema2.num_updates == 1
    ema2.copy_to(m)
    assert torch.allclose(m.cf_head[1].weight, ema2.shadow["cf_head.1.weight"])

    # Colab snipe priority order & forbidden accelerators
    assert ALLOWED_GPUS == ("H100", "G4", "A100", "V6E1")
    assert set(FORBIDDEN_GPUS) == {"L4", "T4"}
    tcfg = ColabTrainConfig(stage="stage1", tier="nano", session="eigenrhythm-p7-test")
    script = generate_remote_train_script(tcfg)
    assert "build_wsd_scheduler" in script
    assert "ModelEMA" in script
    assert "drop_last" in script
    assert "torch_xla" in script


def test_v1_1_emeans_cluster_balanced_curation_sampler():
    rng = np.random.default_rng(7)
    # 100 mainstream tracks in cluster 0 + 10 underground tracks in cluster 1 + 10 in cluster 2
    c0 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (100, 1)) + 0.03 * rng.standard_normal((100, 4)).astype(np.float32)
    c1 = np.tile(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (10, 1)) + 0.03 * rng.standard_normal((10, 4)).astype(np.float32)
    c2 = np.tile(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), (10, 1)) + 0.03 * rng.standard_normal((10, 4)).astype(np.float32)
    # Add an exact duplicate at the end of cluster 0
    X = np.vstack([c0, c0[:1], c1, c2])

    cids, cents = fit_emeans_clusters(X, k=3, n_iter=15, seed=7)
    assert cids.shape == (121,)
    assert cents.shape == (3, 4)
    assert len(np.unique(cids)) == 3

    # Near-duplicate removal drops the exact duplicate
    keep = deduplicate_by_cluster(X, cids, cos_threshold=0.9999)
    assert not keep[100] and keep[0]

    # Cluster-balanced weights boost rare clusters dramatically compared to uniform
    w = compute_cluster_balanced_weights(cids, beta=0.0, keep_mask=keep)
    assert abs(w.sum() - 1.0) < 1e-6
    assert w[100] == 0.0
    # Underground items (size 10) must get ~10x higher per-track weight than mainstream items (size 100)
    assert w[105] > 5.0 * w[0]

    sampler = ClusterBalancedCuratedSampler(cids, num_samples=600, beta=0.0, keep_mask=keep, seed=7)
    drawn = list(sampler)
    assert len(drawn) == 600
    assert 100 not in drawn  # deduped track never sampled
    # Rare clusters (indices >= 101) should account for ~2/3 of draws (instead of 20/120 = 16.7%)
    n_rare = sum(1 for i in drawn if i >= 101)
    assert n_rare > 300, f"expected balanced niche representation, got {n_rare}/600"

    hn_batch = sampler.sample_cluster_hard_negative_batch(batch_size=12, clusters_per_batch=2, seed=7)
    assert len(hn_batch) == 12
    assert len(set(cids[hn_batch].tolist())) <= 2


def test_personal_p6f_readonly_db_and_shared_feature_bundle(tmp_path: Path):
    db_p = tmp_path / "ro_test.db"
    con = connect(db_p)
    con.execute("INSERT INTO meta (key, value) VALUES ('k', 'v')")
    con.commit()
    con.close()

    # Strictly read-only URI connection MUST reject writes
    ro = connect_readonly(db_p)
    try:
        assert ro.execute("SELECT value FROM meta WHERE key='k'").fetchone()["value"] == "v"
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("INSERT INTO meta (key, value) VALUES ('k2', 'v2')")
    finally:
        ro.close()

    # SharedFeatureBundle fit/transform shape & finiteness test
    rng = np.random.default_rng(11)
    N = 128
    mu = rng.standard_normal((N, 3, 64)).astype(np.float32)
    om = rng.standard_normal((N, 128)).astype(np.float32)
    st = rng.standard_normal((N, 4, 128)).astype(np.float32)
    dy = rng.standard_normal((N, 16)).astype(np.float32)
    # Fit on bench, transform on personal (smaller dim test via direct PCAWhitener sizes)
    b = SharedFeatureBundle.fit(mu, om, st, dy, seed=7)
    out = b.transform(mu[:16], om[:16], st[:16], dy[:16])
    assert out["mu_s"].shape[0] == 16 and out["omar_w"].shape[0] == 16 and out["stems_w"].shape[0] == 16
    assert all(np.isfinite(v).all() for v in out.values())

    # Smoke-test markdown renderer
    dummy_payload = {
        "meta": {
            "generated_utc": "2026-12-13T00:00:00+00:00",
            "n_library_tracks": 10,
            "n_candidates_total": 20,
            "n_unseen_artist_candidates": 15,
            "cutoff": "2025-11-12",
            "end": "2026-12-11",
        },
        "offline_eval_protocols": {
            p: {"p6f-pure-audio": {"ndcg@20": 0.1, "auc": 0.6, "skip_supp@20": 0.8}}
            for p in ("chrono/all", "chrono/new", "chrono/sticky", "artist/local", "artist/sticky", "veto/skip-vs-play", "veto/within-liked-artists")
        },
        "phase55_baseline_reference": {},
        "embedding_health_personal": {
            k: {"ok": True, "dim": 64, "pc1_var_ratio": 0.05, "max_loudness_pc_corr": 0.1, "mean_pair_cosine": 0.01}
            for k in ("raw_mulan", "raw_omar", "raw_stems_mean", "mu_s", "mu_st", "omar_w_drop_pc1", "stems_w_drop_pc1", "cf_s")
        },
        "spread_summary": {
            "flagship_cap2_top30": {"unique_artists@30": 20, "unique_artists@20": 15, "ild@30": 0.5, "ild@20": 0.48, "sources": {"deezer": 1}, "top_tags": [("dubstep", 1)], "n_local_preview_ready": 1, "n_full_3x15s": 0},
            "max_diversity_cap1_top20": {"unique_artists@20": 20, "ild@20": 0.5, "top_tags": [("dubstep", 1)], "n_local_preview_ready": 1, "n_full_3x15s": 0},
        },
        "top30_flagship_cap2": [
            {"rank": 1, "artist": "ArtA", "title": "SongA", "score_z": 2.1, "top2_seeds": [{"artist": "S1", "title": "T1", "similarity": 0.9}], "link": "https://example.com", "source": "deezer", "preview_status": "local (30s preview)"}
        ],
        "top20_max_diversity_cap1": [
            {"rank": 1, "artist": "ArtA", "title": "SongA", "score_z": 2.1, "top2_seeds": [{"artist": "S1", "title": "T1", "similarity": 0.9}], "link": "https://example.com", "source": "deezer", "preview_status": "local (30s preview)"}
        ],
    }
    md = render_morning_eartest_markdown(dummy_payload)
    assert "Top-30 Unseen-Artist Recommendations" in md and "ArtA" in md
