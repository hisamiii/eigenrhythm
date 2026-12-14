"""Fast (<5s) automated ML signal-health & regression guardrail test suite (Phase 6d).

Guards against silent ML failures regressing across:
  1. Unsupervised whitening (`PCAWhitener` on synthetic loudness/cone pathologies + real `data/bench_p6/embeddings_v2/`).
  2. Noise-SNR calibration (`session.py`, `heads_v2.WhitenedCFProjector`, `taste_projector.GlobalTasteProjector`).
  3. Auxiliary-head `|z|=4` outlier boundedness & sweet-spot concavity (`ConcaveDynamicityHead`, `heads_v2`).
  4. Silent-stem veto gating invariance (`SignedMaxSimMember`, `TasteMember`, `GlobalTasteProjector`).
  5. `EigenRhythmEncoderV1` loudness invariance (semantic/stem heads invariant, `dynamics_16` loudness-aware)
     + Stage 1 `AMRadioMultiTeacherLoss` teacher-weighting & relational-target safeguards.
  6. Bandcamp artist-tag cleanup (`Discography of usao` -> `usao`) in `harvest/underground.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eigenrhythm.encoder_v1.distill import AMRadioMultiTeacherLoss
from eigenrhythm.encoder_v1.frontend import SAMPLE_RATE
from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, EncoderV1Config
from eigenrhythm.harvest.underground import _clean_page_artist, enumerate_ytdlp_page
from eigenrhythm.model.diagnostics import (
    check_auxiliary_bounds,
    check_embedding_health,
    check_noise_snr,
)
from eigenrhythm.model.heads_v2 import (
    LeanSignedMaxSimV2,
    WhitenedCFProjector,
    score_concave_dynamicity_ridge,
)
from eigenrhythm.model.perceiver import TasteMember
from eigenrhythm.model.signed_maxsim import ConcaveDynamicityHead, SignedMaxSimMember
from eigenrhythm.model.taste_projector import GlobalTasteProjector
from eigenrhythm.model.whitening import PCAWhitener

BENCH_V2_DIR = Path(__file__).resolve().parents[1] / "data" / "bench_p6" / "embeddings_v2"


# ---------------------------------------------------------------------------
# 1. Whitening Health Gate (Synthetic Pathologies + Real bench_p6 embeddings_v2)
# ---------------------------------------------------------------------------


def test_whitening_fixes_loudness_pc1_and_cone_anisotropy():
    rng = np.random.default_rng(7)
    N, D = 600, 64

    # Synthetic loudness-poisoned OMAR-like space: 85%+ variance along raw mix_db
    mix_db = rng.normal(-12.0, 4.0, size=N).astype(np.float32)
    loud_dir = rng.normal(size=(1, D)).astype(np.float32)
    loud_dir /= np.linalg.norm(loud_dir)
    raw_omar = (
        mix_db[:, None] * 6.0 * loud_dir
        + rng.normal(0.0, 1.0, size=(N, D)).astype(np.float32)
    )

    rep_raw_omar = check_embedding_health(raw_omar, raw_loudness=mix_db)
    assert not rep_raw_omar["ok"]
    assert rep_raw_omar["pc1_var_ratio"] > 0.70
    assert rep_raw_omar["max_loudness_pc_corr"] > 0.90

    w_omar = PCAWhitener.fit(raw_omar, k=48, lam=1e-2, seed=7).transform(raw_omar, l2_norm=True)
    rep_w_omar = check_embedding_health(w_omar, raw_loudness=mix_db)
    assert rep_w_omar["ok"], f"whitened OMAR failed health gate: {rep_w_omar['failures']}"
    assert rep_w_omar["pc1_var_ratio"] <= 0.25
    assert rep_w_omar["max_loudness_pc_corr"] <= 0.50
    assert abs(rep_w_omar["mean_pair_cosine"]) <= 0.25

    # Synthetic narrow-cone MuQ-MuLan-like space: mean pairwise cosine ~ 0.65
    cone_dir = rng.normal(size=(1, D)).astype(np.float32)
    cone_dir /= np.linalg.norm(cone_dir)
    raw_mulan = 1.6 * cone_dir + 0.12 * rng.normal(size=(N, D)).astype(np.float32)
    raw_mulan /= np.linalg.norm(raw_mulan, axis=1, keepdims=True)

    rep_raw_mu = check_embedding_health(raw_mulan)
    assert not rep_raw_mu["ok"]
    assert rep_raw_mu["mean_pair_cosine"] > 0.45

    w_mu = PCAWhitener.fit(raw_mulan, k=48, lam=1e-4, seed=7).transform(raw_mulan, l2_norm=True)
    rep_w_mu = check_embedding_health(w_mu)
    assert rep_w_mu["ok"], f"whitened MuLan failed health gate: {rep_w_mu['failures']}"


@pytest.mark.skipif(
    not (BENCH_V2_DIR / "mulan.npy").exists()
    or not (BENCH_V2_DIR / "omar.npy").exists()
    or not (BENCH_V2_DIR / "dynamics.npy").exists(),
    reason="local data/bench_p6/embeddings_v2/ not present",
)
def test_real_bench_p6_embeddings_v2_health_gate():
    rng = np.random.default_rng(7)
    mulan_mm = np.load(BENCH_V2_DIR / "mulan.npy", mmap_mode="r")
    omar_mm = np.load(BENCH_V2_DIR / "omar.npy", mmap_mode="r")
    dyn_mm = np.load(BENCH_V2_DIR / "dynamics.npy", mmap_mode="r")

    N = mulan_mm.shape[0]
    sel = np.sort(rng.choice(N, size=min(2048, N), replace=False))
    mulan_raw = np.asarray(mulan_mm[sel], dtype=np.float32).mean(axis=1)        # (M, 512)
    omar_raw = np.asarray(omar_mm[sel], dtype=np.float32).mean(axis=(1, 2))     # (M, 1024)
    mix_db = np.asarray(dyn_mm[sel], dtype=np.float32).mean(axis=1)[:, 8]       # (M,) col 8 = mix_db

    # Raw embeddings MUST fail the health gate (proves the diagnostic catches real production bugs!)
    raw_mu_rep = check_embedding_health(mulan_raw, raw_loudness=mix_db)
    raw_om_rep = check_embedding_health(omar_raw, raw_loudness=mix_db)
    assert not raw_mu_rep["ok"], f"raw MuQ-MuLan unexpectedly passed: {raw_mu_rep}"
    assert not raw_om_rep["ok"], f"raw OMAR-RQ unexpectedly passed: {raw_om_rep}"
    assert raw_om_rep["pc1_var_ratio"] > 0.50

    # Whitened MuQ-MuLan and whitened OMAR-RQ (drop_pc1=True removes the 84.5%-loudness PC1) MUST pass every gate!
    mu_w = PCAWhitener.fit(mulan_raw, k=384, lam=5e-4, seed=7).transform(mulan_raw, l2_norm=True)
    om_w = PCAWhitener.fit(omar_raw, k=256, lam=0.05, drop_pc1=True, seed=7).transform(omar_raw, l2_norm=True)

    mu_w_rep = check_embedding_health(mu_w, raw_loudness=mix_db)
    om_w_rep = check_embedding_health(om_w, raw_loudness=mix_db)
    assert mu_w_rep["ok"], f"whitened MuQ-MuLan failed health gate: {mu_w_rep['failures']}"
    assert om_w_rep["ok"], f"whitened OMAR-RQ failed health gate: {om_w_rep['failures']}"


# ---------------------------------------------------------------------------
# 2. Noise-SNR Guardrails
# ---------------------------------------------------------------------------


def test_noise_snr_guardrail_catches_raw_bugs_and_passes_calibrated_modules():
    rng = np.random.default_rng(11)

    # Unit-norm 512-d MuQ-MuLan has per-coordinate std = 1/sqrt(512) ~ 0.0442
    unit_512 = rng.normal(size=(256, 512)).astype(np.float32)
    unit_512 /= np.linalg.norm(unit_512, axis=1, keepdims=True)
    # Old Phase 6 bug: 0.04 raw noise on unit-norm 512-d -> SNR 0.90 -> MUST FAIL!
    assert not check_noise_snr(unit_512, noise_std=0.04, max_ratio=0.25)["ok"]

    # Unit-norm 384-d WhitenedCFProjector input: old raw 0.035 noise -> SNR 0.69 -> MUST FAIL!
    unit_384 = rng.normal(size=(256, 384)).astype(np.float32)
    unit_384 /= np.linalg.norm(unit_384, axis=1, keepdims=True)
    assert not check_noise_snr(unit_384, noise_std=0.035, max_ratio=0.25)["ok"]

    # Fixed session.py calibrated jitter: 0.12 / sqrt(D) -> PASSES for all D!
    for D in (192, 256, 384, 512, 1024):
        u = rng.normal(size=(128, D)).astype(np.float32)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        rep = check_noise_snr(u, noise_std=0.12 / math.sqrt(D), max_ratio=0.25)
        assert rep["ok"], f"calibrated session jitter failed for D={D}: {rep}"

    # Fixed WhitenedCFProjector: relative noise_std=0.12 scaled by tensor std -> PASSES & finite!
    eff_std = 0.12 * float(np.std(unit_384))
    assert check_noise_snr(unit_384, noise_std=eff_std, max_ratio=0.25)["ok"]
    proj = WhitenedCFProjector(mu_dim=32, om_dim=32, st_dim=32, dyn_dim=16, proj_dim=32).train()
    u32 = torch.nn.functional.normalize(torch.randn(8, 32), dim=-1)
    dn16 = torch.randn(8, 16)
    z_clean = proj.eval()(u32, u32, u32, u32, dn16, noise_std=0.0)
    z_noisy = proj.train()(u32, u32, u32, u32, dn16, noise_std=0.12)
    assert torch.isfinite(z_noisy).all()
    assert (z_clean * z_noisy).sum(dim=-1).mean().item() > 0.75

    # GlobalTasteProjector: adds noise_std=0.04 strictly AFTER standardization (std=1.0 -> ratio=0.04)
    std_1 = rng.normal(size=(128, 32)).astype(np.float32)
    assert check_noise_snr(std_1, noise_std=0.04, max_ratio=0.25)["ok"]
    gtp = GlobalTasteProjector(omar_dim=24, n_groups=3, mulan_dim=16, use_stems=False, proj_dim=16, hidden_dim=32)
    z_gtp = gtp.train()(torch.randn(4, 3, 3, 24), torch.randn(4, 3, 16), noise_std=0.04)
    assert torch.isfinite(z_gtp).all()


# ---------------------------------------------------------------------------
# 3. Auxiliary-Head Outlier Boundedness & Concavity (|z|=4)
# ---------------------------------------------------------------------------


def test_auxiliary_bounds_catches_u_shape_and_passes_concave_heads():
    # Old Phase 6 bug: unconstrained z^2 - 1 U-shape explodes to +15 at |z|=4 -> MUST FAIL!
    bad_head = lambda z: (z.pow(2) - 1.0).sum(dim=-1)
    rep_bad = check_auxiliary_bounds(bad_head, dim=6, z_extreme=4.0, max_abs=1.5)
    assert not rep_bad["ok"]
    assert rep_bad["max_abs_val"] > 10.0

    # Fixed ConcaveDynamicityHead with trained non-zero weights & curvature -> MUST PASS!
    head = ConcaveDynamicityHead(dim=13, max_bonus=0.5)
    with torch.no_grad():
        head.weight.copy_(torch.linspace(-0.3, 0.3, 13).unsqueeze(0))
        head.mu.copy_(torch.linspace(-0.5, 0.5, 13))
        head.raw_alpha.fill_(0.8)
        head.quad_gate.fill_(1.0)
    rep_good = check_auxiliary_bounds(head, dim=13, z_extreme=4.0, max_abs=1.5)
    assert rep_good["ok"], f"ConcaveDynamicityHead failed bounds/concavity gate: {rep_good['failures']}"
    assert rep_good["max_abs_val"] <= 0.5 + 1e-5

    # LeanSignedMaxSimV2 with ConcaveDynamicityHead stays strictly finite & bounded at |z|=4
    D = 16
    p0 = torch.nn.functional.normalize(torch.randn(4, D), dim=-1)
    g0 = torch.nn.functional.normalize(torch.randn(D), dim=-1)
    ms2 = LeanSignedMaxSimV2([p0], [g0], use_veto=True, dynamicity_dim=13).eval()
    with torch.no_grad():
        ms2.dyn_head.quad_gate.fill_(1.0)
        ms2.dyn_head.raw_alpha.fill_(0.5)
    rep_ms2_dyn = check_auxiliary_bounds(ms2.dyn_head, dim=13, z_extreme=4.0, max_abs=1.5)
    assert rep_ms2_dyn["ok"], f"LeanSignedMaxSimV2 dyn_head failed: {rep_ms2_dyn['failures']}"

    # score_concave_dynamicity_ridge stays strictly bounded in [-max_bonus, +max_bonus] even on extreme outliers
    rng = np.random.default_rng(3)
    dyn_v2 = np.tanh(rng.normal(size=(60, 13)).astype(np.float32) / 2.0)
    dyn_v2[0] = 0.999
    dyn_v2[1] = -0.999
    sc = score_concave_dynamicity_ridge(dyn_v2, [(np.arange(10, 30), np.ones(20, dtype=np.float32))], max_bonus=0.25)
    assert np.isfinite(sc).all() and float(np.abs(sc).max()) <= 0.25 + 1e-5


# ---------------------------------------------------------------------------
# 4. Silent-Stem Veto Gating Invariance & Zero NaN/Inf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [SignedMaxSimMember, TasteMember])
def test_silent_stem_veto_gating_exact_invariance(cls):
    torch.manual_seed(9)
    B, S, G, C, M = 3, 3, 3, 24, 16
    model = cls(
        omar_dim=C,
        n_groups=G,
        mulan_dim=M,
        dim=32,
        prototypes=4,
        n_artists=3,
        dropout=0.0,
        use_stems=True,
        n_stems=4,
        dynamics_dim=16,
        use_veto=True,
        n_neg_protos=4,
        use_ple_heads=True,
    ).eval()

    # Force neg_thresh low so any false 0.0 silent-stem floor would immediately trigger veto!
    with torch.no_grad():
        model.neg_thresh.fill_(-0.25)

    omar = torch.randn(B, S, G, C)
    mulan = torch.randn(B, S, M)
    stems_a = torch.randn(B, S, 4, G, C)
    stems_b = stems_a.clone()
    # Inject massive adversarial garbage into SILENT vocal slot (index 3)
    stems_b[:, :, 3] = 500.0 * torch.randn(B, S, G, C)
    stem_active = torch.ones(B, S, 4, dtype=torch.bool)
    stem_active[:, :, 3] = False  # vocals silent across all sections
    raw_dyn = torch.zeros(B, S, 16)
    raw_dyn[:, :, 4:7] = 0.33     # active drums/bass/other
    raw_dyn[:, :, 7] = 0.0        # silent vocals energy share

    with torch.no_grad():
        out_a = model(omar, mulan, omar_stems=stems_a, stem_active=stem_active, dynamics=raw_dyn, raw_dynamics=raw_dyn)
        out_b = model(omar, mulan, omar_stems=stems_b, stem_active=stem_active, dynamics=raw_dyn, raw_dynamics=raw_dyn)

    for k in ("score", "max_veto", "h_surv", "h_sticky", "emb"):
        assert torch.isfinite(out_a[k]).all() and torch.isfinite(out_b[k]).all()
        assert torch.allclose(out_a[k], out_b[k], atol=1e-5), f"{cls.__name__}.{k} leaked silent vocal stem!"


def test_global_taste_projector_silent_stem_invariance():
    torch.manual_seed(4)
    proj = GlobalTasteProjector(omar_dim=16, n_groups=3, mulan_dim=12, n_stems=4, dynamics_dim=16, proj_dim=16, hidden_dim=32, dropout=0.0).eval()
    om = torch.randn(2, 3, 3, 16)
    mu = torch.randn(2, 3, 12)
    st_a = torch.randn(2, 3, 4, 3, 16)
    st_b = st_a.clone()
    st_b[:, :, 3] = 999.0  # garbage in silent vocals
    act = torch.ones(2, 3, 4, dtype=torch.bool)
    act[:, :, 3] = False
    dn = torch.randn(2, 3, 16)
    with torch.no_grad():
        za = proj(om, mu, st_a, act, dn)
        zb = proj(om, mu, st_b, act, dn)
    assert torch.isfinite(za).all() and torch.isfinite(zb).all()
    assert torch.allclose(za, zb, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. EigenRhythmEncoderV1 Loudness Invariance & Stage 1 Teacher Safeguards
# ---------------------------------------------------------------------------


def test_encoder_v1_loudness_invariance_and_stage1_teacher_guardrails():
    torch.manual_seed(13)
    cfg = EncoderV1Config(
        tier="tiny_guard",
        d_model=48,
        n_layers=2,
        n_heads=4,
        ffn_dim=96,
        conv_kernel=7,
        subsampling_mid=32,
        dropout=0.0,
        with_teacher_heads=True,
    )
    enc = EigenRhythmEncoderV1(cfg).eval()

    t = torch.arange(SAMPLE_RATE, dtype=torch.float32) / SAMPLE_RATE
    base_wav = torch.stack(
        [
            0.15 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.08 * torch.sin(2.0 * math.pi * 880.0 * t),
            0.15 * torch.cos(2.0 * math.pi * 330.0 * t) + 0.06 * torch.sin(2.0 * math.pi * 1320.0 * t),
        ],
        dim=0,
    ).unsqueeze(0)
    quiet_wav = base_wav * 0.25   # -12 dB
    loud_wav = base_wav * 2.0     # +6 dB
    silent_wav = torch.zeros_like(base_wav)

    with torch.no_grad():
        o_q = enc(quiet_wav, return_teacher=False)
        o_l = enc(loud_wav, return_teacher=False)
        o_s = enc(silent_wav, return_teacher=False)

    # Zero NaN/Inf even on pure silence!
    for out in (o_q, o_l, o_s):
        assert all(torch.isfinite(v).all() for v in out.values())

    # Semantic, stem, CF, and stem_active heads MUST be strictly loudness-invariant across 18 dB gain shift!
    cos_stream = float((o_q["stream_compact"] * o_l["stream_compact"]).sum(dim=-1).mean().item())
    cos_mulan = float((o_q["mulan_emb"] * o_l["mulan_emb"]).sum(dim=-1).mean().item())
    cos_cf = float((o_q["cf_emb"] * o_l["cf_emb"]).sum(dim=-1).mean().item())
    gate_diff = float((o_q["stem_active"] - o_l["stem_active"]).abs().max().item())
    assert cos_stream > 0.999, f"stream_compact not loudness-invariant: cos={cos_stream}"
    assert cos_mulan > 0.999, f"mulan_emb not loudness-invariant: cos={cos_mulan}"
    assert cos_cf > 0.999, f"cf_emb not loudness-invariant: cos={cos_cf}"
    assert gate_diff < 1e-3, f"stem_active leaked raw loudness: max_diff={gate_diff}"

    # Meanwhile, dynamics_16 MUST remain sensitive to raw mastering loudness (dedicated loudness scalar preserved)!
    dyn_diff = float((o_q["dynamics_16"] - o_l["dynamics_16"]).abs().max().item())
    assert dyn_diff > 1e-3, "dynamics_16 lost raw mastering loudness sensitivity"

    # Stage 1 AMRadioMultiTeacherLoss safeguards:
    # 1. Prior weights prioritize mulan & compact_rel over mix_omar & stem_omar
    crit = AMRadioMultiTeacherLoss(use_uncertainty_weighting=True)
    assert crit.teacher_weights["mulan"] > crit.teacher_weights["mix_omar"] * 3.0
    assert crit.teacher_weights["compact_rel"] > crit.teacher_weights["mix_omar"] * 2.0
    # 2. Even under extreme adversarial log_vars, mix_omar can NEVER outweigh mulan by >5x!
    with torch.no_grad():
        crit.log_vars["mix_omar"].fill_(-10.0)
        crit.log_vars["mulan"].fill_(+10.0)
        out_t = enc(torch.randn(4, 2, SAMPLE_RATE), return_teacher=True)
        tgts = {
            "omar_mix": torch.randn(4, 6, 3, 1024),
            "omar_stems": torch.randn(4, 4, 3, 1024),
            "stem_active": torch.ones(4, 4),
            "mulan": torch.randn(4, 512),
            "dynamics": torch.randn(4, 16),
        }
        loss, met = crit(out_t, tgts)
    assert torch.isfinite(loss)
    assert met["weight_mix_omar"] / max(met["weight_mulan"], 1e-8) < 2.0


# ---------------------------------------------------------------------------
# 6. Bandcamp Artist-Tag Parsing Regression Guardrail (harvest/underground.py)
# ---------------------------------------------------------------------------


def test_bandcamp_discography_artist_tag_cleanup():
    assert _clean_page_artist("Discography of usao") == "usao"
    assert _clean_page_artist("discography of Camellia") == "Camellia"
    assert _clean_page_artist("Music | Lapix") == "Lapix"
    assert _clean_page_artist("t+pazolite | Bandcamp") == "t+pazolite"

    payload = {
        "title": "Discography of usao",
        "entries": [
            {
                "url": "https://usao926.bandcamp.com/track/big-daddy",
                "title": "Big Daddy",
                "duration": 210,
            }
        ],
    }

    def fake_runner(cmd, capture_output, text, timeout):
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    entries, reason = enumerate_ytdlp_page("https://usao926.bandcamp.com/music", runner=fake_runner)
    assert reason is None
    assert len(entries) == 1
    assert entries[0]["artist"] == "usao"
    assert entries[0]["title"] == "Big Daddy"
