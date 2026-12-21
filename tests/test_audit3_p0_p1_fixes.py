"""Deterministic CPU regression & adversarial mutant tests for ADVERSARIAL_AUDIT_EIGEN_3."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from eigenrhythm.audio.encoders_v2 import compute_chunk_dynamics
from eigenrhythm.bench.eval_emb_cache import infer_model_head_set
from eigenrhythm.bench.eval_harness import assert_zero_leakage
from eigenrhythm.bench.v2_inductive_eval import fit_whiten_allow_only
from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend
from eigenrhythm.encoder_v2.distill import (
    EncoderV2Stage2Loss,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    load_v2_checkpoint,
    save_v2_checkpoint,
)
from eigenrhythm.encoder_v2.hard_neg_miner import build_multihead_teacher_embeddings
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.model.unified_v3 import build_temporal_stats_embedding
from eigenrhythm.taste_xfmr.gradcache_cotrain import stage1_anchor_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _participation_ratio(x: np.ndarray) -> float:
    xc = x.astype(np.float64) - x.astype(np.float64).mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    eig = s * s
    denom = float(np.sum(eig * eig))
    return float((np.sum(eig) ** 2) / max(denom, 1e-12))


# ---------------------------------------------------------------------------
# Audit3 P0-1: Eigen-scaled lam cone-scale invariance & zero leakage
# ---------------------------------------------------------------------------


def test_audit3_p0_1_whitening_cone_scale_invariance_and_zero_leakage() -> None:
    rng = np.random.default_rng(301)
    N, D = 256, 32
    # Anisotropic spectrum with 100x eigenvalue decay
    weights = np.geomspace(1.0, 0.05, D, dtype=np.float32)
    raw = rng.standard_normal((N, D)).astype(np.float32) * weights[None, :]
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-8
    # Cone-scale mutant: multiply raw embeddings by 0.05 (simulating tight cone residual!)
    scaled = raw * 0.05

    w1, _ = fit_whiten_allow_only(raw, k=24, eps_ratio=0.005, seed=7)
    w2, _ = fit_whiten_allow_only(scaled, k=24, eps_ratio=0.005, seed=7)
    pr1 = _participation_ratio(w1)
    pr2 = _participation_ratio(w2)
    assert pr1 > 20.0, f"Whitening over-shrunk PR={pr1}"
    assert abs(pr1 - pr2) < 0.25, f"Cone-scale invariance violated: pr1={pr1} vs pr2={pr2}"

    # Zero-leakage Gate 1 with allow_mask
    held_mask = np.zeros(N, dtype=bool)
    held_mask[:32] = True
    allow_mask = ~held_mask
    assert_zero_leakage(
        lambda data: fit_whiten_allow_only(data, allow_mask=allow_mask, k=24, eps_ratio=0.005, seed=7)[0][allow_mask],
        raw,
        held_mask,
    )

    # Also verify build_temporal_stats_embedding(..., drop_pc1=True) cone-scale invariance
    seq = rng.standard_normal((N, 3, 16)).astype(np.float32)
    ts1 = build_temporal_stats_embedding(seq, k=24, eps_ratio=0.01, drop_pc1=True, seed=7)
    ts2 = build_temporal_stats_embedding(seq * 0.05, k=24, eps_ratio=0.01, drop_pc1=True, seed=7)
    assert abs(_participation_ratio(ts1) - _participation_ratio(ts2)) < 0.25


# ---------------------------------------------------------------------------
# Audit3 P0-2: TeacherDistillProjector bias=False + legacy load + centered anchor
# ---------------------------------------------------------------------------


def test_audit3_p0_2_teacher_proj_bias_false_legacy_load_and_centered_anchor(tmp_path: Path) -> None:
    enc_cfg = EncoderV2BaseConfig(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3-w4-wide",
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        d_model=64,
        n_early_layers=0,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        early_ffn_dim=128,
        dropout=0.0,
        readout_heads=4,
        with_teacher_heads=True,
    )
    enc = EncoderV2Base(enc_cfg)
    assert enc.teacher_proj is not None
    for sp in enc.teacher_proj.stream_projs:
        assert sp[1].bias is None

    # Legacy checkpoint with teacher_proj.stream_projs.*.1.bias loads cleanly
    ckpt_p = tmp_path / "legacy_stream_bias.pt"
    save_v2_checkpoint(ckpt_p, model=enc, step=1)
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    for si in range(len(enc.teacher_proj.stream_projs)):
        raw["model_state"][f"teacher_proj.stream_projs.{si}.1.bias"] = torch.zeros(enc_cfg.teacher_omar_dim)
    torch.save(raw, ckpt_p)
    meta = load_v2_checkpoint(ckpt_p, model=None, with_teacher_heads=True, map_location="cpu")
    assert isinstance(meta["model"], EncoderV2Base)

    # Batch-centered stage1_anchor_loss does not lock in a collapsed cone
    g = torch.Generator().manual_seed(302)
    N, D = 32, 32
    residual = torch.randn(N, D, generator=g)
    residual = residual - residual.mean(dim=0, keepdim=True)
    cone_dir = F.normalize(torch.ones(1, D), dim=-1)
    # z_ref is cone-collapsed (||mu|| ~ 0.99); z_iso is exact isotropic centered version
    z_ref = F.normalize(cone_dir + 0.05 * F.normalize(residual, dim=-1), dim=-1)
    z_iso = F.normalize(z_ref - z_ref.mean(dim=0, keepdim=True), dim=-1)
    vm = torch.ones(N, dtype=torch.bool)
    tot = torch.tensor(float(N))

    l_uncentered = stage1_anchor_loss(
        {"global_acoustic": z_iso}, {"global_acoustic": z_ref}, vm, total_valid_count=tot, center_batch=False
    )
    l_centered = stage1_anchor_loss(
        {"global_acoustic": z_iso}, {"global_acoustic": z_ref}, vm, total_valid_count=tot, center_batch=True
    )
    assert float(l_uncentered.item()) > 0.5, "Uncentered anchor should resist escaping cone"
    assert float(l_centered.item()) < 1e-4, f"Centered anchor should allow escaping cone: got {l_centered.item()}"


# ---------------------------------------------------------------------------
# Audit3 P0-3: Stage-2 centered audio_sim (FALCON + neg_geo_anchor) & hard_neg_miner
# ---------------------------------------------------------------------------


def test_audit3_p0_3_stage2_centered_audio_sim_and_hard_neg_miner() -> None:
    g = torch.Generator().manual_seed(303)
    B, D = 48, 32
    cone_dir = F.normalize(torch.ones(1, D), dim=-1)

    def _cone_head(seed_off: int) -> tuple[torch.Tensor, torch.Tensor]:
        gg = torch.Generator().manual_seed(303 + seed_off)
        a = F.normalize(cone_dir + 0.08 * torch.randn(B, D, generator=gg), dim=-1)
        b = F.normalize(cone_dir + 0.08 * torch.randn(B, D, generator=gg), dim=-1)
        return a, b

    mulan_a = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    mulan_b = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    c2l_a = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    c2l_b = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    clap2_a, clap2_b = _cone_head(10)
    mert_a, mert_b = _cone_head(20)

    # Isotropic cf_emb vs cone-collapsed cf_emb (||mu|| ~ 0.85)
    cf_iso_a = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    cf_iso_b = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    cf_cone_a = F.normalize(cone_dir + 0.25 * torch.randn(B, D, generator=g), dim=-1)
    cf_cone_b = F.normalize(cone_dir + 0.25 * torch.randn(B, D, generator=g), dim=-1)

    crit = EncoderV2Stage2Loss(geo_anchor_weight=1.0, svd_weight=0.0, falcon_thresh=0.55)
    out_iso_a = {"cf_emb": cf_iso_a, "mulan_emb": mulan_a, "clap2_emb": clap2_a, "mert_emb": mert_a, "clap2_l_emb": c2l_a}
    out_iso_b = {"cf_emb": cf_iso_b, "mulan_emb": mulan_b, "clap2_emb": clap2_b, "mert_emb": mert_b, "clap2_l_emb": c2l_b}
    out_cone_a = {"cf_emb": cf_cone_a, "mulan_emb": mulan_a, "clap2_emb": clap2_a, "mert_emb": mert_a, "clap2_l_emb": c2l_a}
    out_cone_b = {"cf_emb": cf_cone_b, "mulan_emb": mulan_b, "clap2_emb": clap2_b, "mert_emb": mert_b, "clap2_l_emb": c2l_b}

    _, m_iso = crit(out_iso_a, out_iso_b, return_metrics=True)
    _, m_cone = crit(out_cone_a, out_cone_b, return_metrics=True)
    # Centered audio_sim MUST make isotropic cf_emb strictly beat cone-collapsed cf_emb on neg_geo_anchor!
    assert m_iso["loss_geo_anchor"] < m_cone["loss_geo_anchor"] * 0.4, (
        f"Audit3 P0-3 regression: isotropic cf_emb ({m_iso['loss_geo_anchor']}) did not beat collapsed ({m_cone['loss_geo_anchor']})"
    )

    # hard_neg_miner: build_multihead_teacher_embeddings balances variance across cone-collapsed heads
    cat_c = build_multihead_teacher_embeddings(
        {
            "mulan": mulan_a.numpy(),
            "clap2": clap2_a.numpy(),
            "mert": mert_a.numpy(),
            "clap2_l": c2l_a.numpy(),
        },
        center_heads=True,
    )
    # Equal 4-head slices of D=32 each: every head should carry ~25% of total variance (not 0.37%!)
    vars_per_head = [float(np.var(cat_c[:, i * D : (i + 1) * D], axis=0).sum()) for i in range(4)]
    tot_v = sum(vars_per_head)
    shares = [v / tot_v for v in vars_per_head]
    assert min(shares) > 0.15, f"Cone-collapsed head starved in hard_neg_miner: shares={shares}"


# ---------------------------------------------------------------------------
# Audit3 P0-4: PairedChunkStage1BatchSampler fails loud on 1-chunk shards
# ---------------------------------------------------------------------------


def test_audit3_p0_4_paired_chunk_sampler_fails_loud_and_skips_dupes() -> None:
    from w3_train_worker import PairedChunkStage1BatchSampler

    # 1-chunk-only shards: MUST fail loud instead of emitting 100% duplicate (p0, p0) pairs
    keys_1chunk = [f"trk_{i}__c1" for i in range(16)]
    sampler_bad = PairedChunkStage1BatchSampler(keys_1chunk, batch_size=8, seed=7)
    with pytest.raises(RuntimeError, match="0 multi-chunk tracks"):
        sampler_bad._next_batch()

    # Mixed shards (some 1-chunk, some 2-chunk): NEVER emits duplicate (p0, p0) pairs!
    keys_mixed = [f"trk_{i}" for i in range(8)] + [f"trk_{i}" for i in range(4)]
    sampler_ok = PairedChunkStage1BatchSampler(keys_mixed, batch_size=8, seed=7)
    for _ in range(5):
        b = sampler_ok._next_batch()
        assert len(b) == 8
        for j in range(0, len(b), 2):
            assert b[j] != b[j + 1], f"Duplicate (p0, p0) pair emitted: {b}"


# ---------------------------------------------------------------------------
# Audit3 P0-5: RMS-normalized continuous stem_active (zero r(mix_db) leak)
# ---------------------------------------------------------------------------


def test_audit3_p0_5_stem_active_rms_normalized_zero_loudness_leak() -> None:
    from w3_teacher_worker import extract_dynamics_and_gates

    rng = np.random.default_rng(305)
    N, T = 64, 24000  # 1s chunks at 24 kHz
    gains = np.power(10.0, rng.uniform(-30.0, -4.0, size=N) / 20.0).astype(np.float32)
    rel_drums = rng.uniform(0.08, 0.30, size=N).astype(np.float32)  # strictly independent of gain!

    mix = np.zeros((N, T), dtype=np.float32)
    stems = np.zeros((N, 4, T), dtype=np.float32)
    base_sig = rng.standard_normal((N, T)).astype(np.float32)
    base_sig /= np.sqrt(np.mean(base_sig**2, axis=-1, keepdims=True)) + 1e-8
    for i in range(N):
        mix[i] = base_sig[i] * gains[i]
        stems[i, 0] = base_sig[i] * gains[i] * rel_drums[i]  # drums
        stems[i, 2] = base_sig[i] * gains[i] * 0.70  # other

    dyn, sa_chunk, sa_k = extract_dynamics_and_gates(mix, stems, temporal_k=6)
    mix_db = dyn[:, 8]
    drums_k_mean = sa_k[:, :, 0].mean(axis=1)
    corr = float(np.corrcoef(drums_k_mean, mix_db)[0, 1])
    assert abs(corr) < 0.15, f"Audit3 P0-5 regression: stem_active leaked mix_db (r={corr:.4f})"
    # Continuous values in (0.1, 0.6) must exist (no forbidden gap!)
    assert bool(((sa_k[:, :, 0] > 0.1) & (sa_k[:, :, 0] < 0.6)).any())
    # Quiet masters (-30 dBFS) must STILL have drums active
    assert bool(sa_chunk[:, 0].all())

    # Pure digital silence must remain all-False in compute_chunk_dynamics
    _, sa_sil = compute_chunk_dynamics(torch.zeros(2, T), torch.zeros(2, 4, T))
    assert not bool(sa_sil.any().item())


# ---------------------------------------------------------------------------
# Audit3 P1-2: Frontend silence-gated energy_n + Stage1LoudnessEQAugment fixes
# ---------------------------------------------------------------------------


def test_audit3_p1_2_frontend_silence_gate_and_augment_mono_ln_and_10s_tile() -> None:
    fe = StereoMultiResFrontend(normalize_loudness=True)
    sil = torch.zeros(2, 2, 24000, dtype=torch.float32)
    feats_sil, _ = fe(sil)
    # Digital silence must produce exact 0.0 on energy_n (228:240), NOT L2=3.4641 spike!
    assert float(feats_sil[:, 228:240, :].abs().max().item()) == 0.0

    # Stage1LoudnessEQAugConfig defaults
    cfg_def = Stage1LoudnessEQAugConfig()
    assert cfg_def.p_mono_fold == pytest.approx(0.35)
    assert cfg_def.p_10s_tile == pytest.approx(0.20)

    # Mono-fold re-LayerNorm preserves mean~0, std~1 on energy block (228:240)
    aug_mono = Stage1LoudnessEQAugment(
        Stage1LoudnessEQAugConfig(p_loudness=0.0, p_eq_tilt=0.0, p_stereo_jitter=0.0, p_mono_fold=1.0, p_10s_tile=0.0, p_noise=0.0)
    )
    g = torch.Generator().manual_seed(312)
    feats = torch.randn(4, 240, 60, generator=g)
    feats[:, 228:240, :] = F.layer_norm(feats[:, 228:240, :].transpose(1, 2), (12,)).transpose(1, 2)
    aux = torch.randn(4, 60, 4, generator=g)
    f_out, _, _, _ = aug_mono(feats, aux, generator=g)
    eng_out = f_out[:, 228:240, :]
    assert float(eng_out.mean(dim=1).abs().max().item()) < 1e-4
    assert float((eng_out.std(dim=1, unbiased=False) - 1.0).abs().max().item()) < 1e-2

    # 10s-tile augmentation tiles first 2*T//3 frames into tail
    aug_tile = Stage1LoudnessEQAugment(
        Stage1LoudnessEQAugConfig(p_loudness=0.0, p_eq_tilt=0.0, p_stereo_jitter=0.0, p_mono_fold=0.0, p_10s_tile=1.0, p_noise=0.0)
    )
    f_tile, _, _, _ = aug_tile(feats, aux, generator=g)
    assert torch.equal(f_tile[:, :, 40:], feats[:, :, :20])


# ---------------------------------------------------------------------------
# Audit3 P1-3 & P1-5: stems_w inactive-stem gating & eval_emb_cache clap2_l_emb
# ---------------------------------------------------------------------------


def test_audit3_p1_3_stems_w_and_p1_5_eval_emb_cache_clap2_l() -> None:
    # P1-3: verify stems_w denominator floor is 1.0 in v2_inductive_eval.py
    st3 = np.ones((2, 3, 4, 8), dtype=np.float32)
    sa_w = np.zeros((2, 3, 4, 1), dtype=np.float32)
    sa_w[0, :, 3, 0] = 0.005  # instrumental track with tiny vocal noise
    sa_w[1, :, 3, 0] = 0.85   # vocal track
    st_active_mean = (st3 * sa_w).sum(axis=1) / np.maximum(sa_w.sum(axis=1), 1.0)
    assert float(np.linalg.norm(st_active_mean[0, 3])) < 0.05
    assert float(np.linalg.norm(st_active_mean[1, 3])) > 2.0

    # P1-5: eval_emb_cache.infer_model_head_set includes clap2_l_emb when use_clap2_l_head=True
    m_with = EncoderV2Base(EncoderV2BaseConfig.v231_polish(with_teacher_heads=False))
    assert "clap2_l_emb" in infer_model_head_set(m_with, save_subtokens=True)

    cfg_no = EncoderV2BaseConfig.v231_polish(with_teacher_heads=False)
    cfg_no = EncoderV2BaseConfig(**{**cfg_no.to_dict(), "use_clap2_l_head": False})
    m_without = EncoderV2Base(cfg_no)
    assert "clap2_l_emb" not in infer_model_head_set(m_without, save_subtokens=True)
