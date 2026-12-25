"""Regression & adversarial mutant tests for V3 step-0 aspect, in-context Ridge, and loss fixes.

Covers all 3 code-verified defects from docs/V4_FRONTIER_RESEARCH.md:
  1. AspectTapAdapterBank step-0 unsquashed_v2 layout + train-only centered interleaved SVD init.
  2. AudioHSTUColBERT differentiable BiLevel-CatRidge: (bg*L)*G_all, length-adaptive lam(L),
     sticky/recency/negative skip terms, SNR-preserving sol_r, XLA PCG & bf16 finite grads.
  3. AudioHSTULoss per-positive hard-negative contrast (replacing scalar p_mean_hn) +
     static-shape XLA-safe same-artist false-negative masking.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.audio_hstu import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_ONE_AND_DONE,
    ENGAGEMENT_TIER_SKIP,
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
    compute_catalog_bg_gram,
)
from eigenrhythm.audio_hstu.model import solve_spd_ridge  # noqa: E402
from eigenrhythm.bench.underground_1k.evaluate import fast_roc_auc  # noqa: E402
from eigenrhythm.encoder_v3 import (  # noqa: E402
    ASPECT_NAMES_8,
    TASTE_DIRECT_ASPECT_INDEX,
    EncoderV3ChunkAggNet,
    EncoderV3Config,
)
from eigenrhythm.model.unified_v3 import (  # noqa: E402
    UnifiedV3Config,
    _solve_direct_ridge_one,
    compute_adaptive_eb_params,
)


def _make_eng(
    B: int,
    L: int,
    *,
    tier_val: int = ENGAGEMENT_TIER_EXPLORATORY,
    is_skip_proxy: torch.Tensor | None = None,
) -> GradedEngagement:
    return GradedEngagement(
        tier=torch.full((B, L), int(tier_val), dtype=torch.long),
        delta_prev_sec=torch.full((B, L), 180.0, dtype=torch.float32),
        session_id=torch.zeros((B, L), dtype=torch.long),
        play_count=torch.full((B, L), 2.0, dtype=torch.float32),
        completion_ratio=torch.ones((B, L), dtype=torch.float32),
        is_skip_proxy=is_skip_proxy,
    )


# ---------------------------------------------------------------------------
# 1. AspectTapAdapterBank Step-0 Unsquashed Layout & Train-Only SVD Init
# ---------------------------------------------------------------------------


def test_step0_unsquashed_v2_complementary_orthogonal_partition_and_legacy_compat() -> None:
    """Verify unsquashed_v2 eliminates 1472->256 squash, has disjoint orthonormal partitions, and keeps legacy_v1 compat."""
    torch.manual_seed(101)
    # Use small trunk + realistic head dims >= 2 * d_aspect so paired partitions are active
    cfg = EncoderV3Config.tiny(
        d_aspect=16,
        mulan_dim=32,
        clap2_l_dim=48,
        clap2_dim=32,
        mert_dim=32,
        acoustic_mrl_dim=16,
        cf_dim=32,
    )
    assert cfg.aspect_seed_layout == "unsquashed_v2"
    enc = EncoderV3ChunkAggNet(cfg).eval()

    # 1. Verify paired mulan slots (v_semantic_mood=6, v_vocal_lyric=2) are exact disjoint orthonormal halves
    w_mu_a = enc.aspect_bank.adapters["v_semantic_mood"].seed_proj.weight.detach().float()
    w_mu_b = enc.aspect_bank.adapters["v_vocal_lyric"].seed_proj.weight.detach().float()
    assert tuple(w_mu_a.shape) == (16, 32)
    assert tuple(w_mu_b.shape) == (16, 32)
    assert float((w_mu_a @ w_mu_b.T).abs().max().item()) < 1e-5, "mulan halves must be strictly orthogonal!"
    assert float((w_mu_a @ w_mu_a.T - torch.eye(16)).abs().max().item()) < 1e-5
    assert float((w_mu_b @ w_mu_b.T - torch.eye(16)).abs().max().item()) < 1e-5

    # 2. Verify paired clap2_l slots (v_timbre_inst=0, v_production_era=4) are exact disjoint orthonormal halves
    w_c2l_a = enc.aspect_bank.adapters["v_timbre_inst"].seed_proj.weight.detach().float()
    w_c2l_b = enc.aspect_bank.adapters["v_production_era"].seed_proj.weight.detach().float()
    assert tuple(w_c2l_a.shape) == (16, 48)
    assert tuple(w_c2l_b.shape) == (16, 48)
    assert float((w_c2l_a @ w_c2l_b.T).abs().max().item()) < 1e-5, "clap2_l halves must be strictly orthogonal!"
    assert float((w_c2l_a @ w_c2l_a.T - torch.eye(16)).abs().max().item()) < 1e-5

    # 3. Verify v_section_arc is exact identity when acoustic_mrl_dim == d_aspect, and v_taste_direct is identity_seed
    w_arc = enc.aspect_bank.adapters["v_section_arc"].seed_proj.weight.detach().float()
    assert torch.allclose(w_arc, torch.eye(16), atol=1e-6)
    assert enc.aspect_bank.adapters["v_taste_direct"].seed_proj is None

    # 4. Verify live finite gradients across all 8 adapters under bf16 autocast and pure_audio_only exact zeroing
    enc.train()
    wf = torch.randn(2, 2, 240, 36)
    wa = torch.randn(2, 2, 36, 4)
    wm = torch.ones(2, 2, dtype=torch.bool)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = enc.forward_windows(wf, wa, wm, include_cf=True)
        loss = out["aspects"].float().pow(2).sum() + out["arc_tokens"].float().pow(2).sum()
    loss.backward()
    for aname in ASPECT_NAMES_8:
        ad = enc.aspect_bank.adapters[aname]
        assert ad.res_gate.grad is not None and torch.isfinite(ad.res_gate.grad).all()
        assert float(ad.res_gate.grad.abs().max().item()) > 0.0, f"Dead res_gate grad on {aname}"
        if ad.seed_proj is not None:
            assert ad.seed_proj.weight.grad is not None and torch.isfinite(ad.seed_proj.weight.grad).all()

    enc.eval()
    with torch.no_grad():
        out_pa = enc.forward_windows(wf, wa, wm, include_cf=False, zero_taste_direct=True)
        assert float(out_pa["aspects"][:, TASTE_DIRECT_ASPECT_INDEX].abs().max().item()) == 0.0

    # 5. Backward compatibility: pre-fix config dict without aspect_seed_layout defaults to legacy_v1 and loads strict=True
    legacy_dict = EncoderV3Config.tiny().to_dict()
    legacy_dict.pop("aspect_seed_layout")
    leg_cfg = EncoderV3Config.from_dict(legacy_dict)
    assert leg_cfg.aspect_seed_layout == "legacy_v1"
    enc_leg_src = EncoderV3ChunkAggNet(leg_cfg).eval()
    enc_leg_dst = EncoderV3ChunkAggNet(EncoderV3Config.from_dict(legacy_dict)).eval()
    enc_leg_dst.load_state_dict(enc_leg_src.state_dict(), strict=True)


def test_step0_svd_seed_init_zero_leakage_and_fail_closed_mutants() -> None:
    """Verify fit_aspect_seed_projections_svd is zero-leakage (fit_mask strictly respected) and fails closed on NaN/Inf."""
    rng = np.random.default_rng(202)
    N = 96
    cfg = EncoderV3Config.tiny(
        d_aspect=16,
        mulan_dim=32,
        clap2_l_dim=48,
        clap2_dim=32,
        mert_dim=32,
        acoustic_mrl_dim=16,
        cf_dim=32,
    )
    heads_clean = {
        "mulan_emb": rng.standard_normal((N, 32)).astype(np.float32) + 2.0,  # cone mean != 0
        "clap2_l_emb": rng.standard_normal((N, 48)).astype(np.float32) - 1.5,
        "clap2_emb": rng.standard_normal((N, 32)).astype(np.float32) + 1.0,
        "mert_emb": rng.standard_normal((N, 32)).astype(np.float32) + 3.0,
        "acoustic_mrl_emb": rng.standard_normal((N, 16)).astype(np.float32),
    }
    fit_mask = np.zeros(N, dtype=bool)
    fit_mask[:64] = True

    # Mutant A: poison held-out rows (fit_mask == False) with 1e6 + NaN -> installed weights MUST be bit-identical!
    heads_poison_heldout = {k: v.copy() for k, v in heads_clean.items()}
    for k in heads_poison_heldout:
        heads_poison_heldout[k][64:] = 1e6
        heads_poison_heldout[k][80, 0] = np.nan

    enc_a = EncoderV3ChunkAggNet(cfg).eval()
    enc_b = EncoderV3ChunkAggNet(cfg).eval()
    info_a = enc_a.fit_aspect_seed_projections_svd(heads_clean, fit_mask=fit_mask, whiten_eps=None)
    info_b = enc_b.fit_aspect_seed_projections_svd(heads_poison_heldout, fit_mask=fit_mask, whiten_eps=None)
    assert info_a["n_fit"] == 64 and info_b["n_fit"] == 64

    for aname in info_a["fitted_aspects"]:
        ad_a = enc_a.aspect_bank.adapters[aname]
        ad_b = enc_b.aspect_bank.adapters[aname]
        assert torch.equal(ad_a.seed_proj.weight, ad_b.seed_proj.weight), f"Held-out leakage in {aname} weight!"
        assert torch.equal(ad_a.seed_mu, ad_b.seed_mu), f"Held-out leakage in {aname} seed_mu!"
        # Cone mean must be captured in seed_mu (non-zero for shifted heads)
        if aname != "v_section_arc":
            assert float(ad_a.seed_mu.abs().mean().item()) > 0.05

    # Verify paired SVD halves remain mutually orthogonal
    w6 = enc_a.aspect_bank.adapters["v_semantic_mood"].seed_proj.weight.detach().float()
    w2 = enc_a.aspect_bank.adapters["v_vocal_lyric"].seed_proj.weight.detach().float()
    assert float((w6 @ w2.T).abs().max().item()) < 1e-5

    # Mutant B: NaN inside fit_mask == True MUST fail closed
    heads_nan_fit = {k: v.copy() for k, v in heads_clean.items()}
    heads_nan_fit["mulan_emb"][0, 0] = np.nan
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        enc_a.fit_aspect_seed_projections_svd(heads_nan_fit, fit_mask=fit_mask)

    # Mutant C: Inf inside fit_mask == True MUST fail closed
    heads_inf_fit = {k: v.copy() for k, v in heads_clean.items()}
    heads_inf_fit["clap2_l_emb"][1, 3] = np.inf
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        enc_a.fit_aspect_seed_projections_svd(heads_inf_fit, fit_mask=fit_mask)

    # Mutant D: < 2 fit rows MUST fail closed
    tiny_mask = np.zeros(N, dtype=bool)
    tiny_mask[0] = True
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        enc_a.fit_aspect_seed_projections_svd(heads_clean, fit_mask=tiny_mask)

    # Mutant E: non-positive whiten_eps MUST fail closed
    with pytest.raises(ValueError):
        enc_a.fit_aspect_seed_projections_svd(heads_clean, fit_mask=fit_mask, whiten_eps=0.0)


def test_step0_real_data_ro_smoke_probe_participation_ratio() -> None:
    """Real-data read-only smoke probe on a 256-track slice of cached #622b bench_p6 npz (when present on disk)."""
    npz_candidates = [
        _REPO_ROOT
        / "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
        / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz",
        Path("/home/q/Development/Projects/music-discovery/outputs/step2_gradcache_cotrain_v2/eval_emb_cache/")
        / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz",
    ]
    npz_path = next((p for p in npz_candidates if p.is_file()), None)
    if npz_path is None:
        pytest.skip("Real #622b cached eval npz not present on this host")

    n_slice = 1024
    with np.load(npz_path, allow_pickle=False) as z:
        heads = {
            k: np.asarray(z[k][:n_slice], dtype=np.float32).mean(axis=1)
            for k in ("mulan_emb", "clap2_l_emb", "clap2_emb", "mert_emb", "acoustic_mrl_emb")
        }
    fit_mask = np.zeros(n_slice, dtype=bool)
    fit_mask[:768] = True

    # Build lightweight aspect bank with exact production head dims (d_model=64 so CPU smoke is <1s!)
    cfg = EncoderV3Config.tiny(
        d_aspect=256,
        mulan_dim=512,
        clap2_l_dim=960,
        clap2_dim=512,
        mert_dim=512,
        acoustic_mrl_dim=256,
        cf_dim=512,
    )
    from eigenrhythm.encoder_v3.model import AspectTapAdapterBank

    bank = AspectTapAdapterBank(cfg, n_total_layers=4).eval()
    info = bank.fit_seed_projections_svd(heads, fit_mask=fit_mask, whiten_eps=0.005)
    assert len(info["fitted_aspects"]) == 7

    # Check projected held-out slice [768:] on v_semantic_mood (mulan) & v_timbre_inst (clap2_l) has high PR & finite unit norm
    for aname, hkey in (("v_semantic_mood", "mulan_emb"), ("v_timbre_inst", "clap2_l_emb")):
        ad = bank.adapters[aname]
        x = F.normalize(torch.from_numpy(heads[hkey][768:]), dim=-1)
        y = F.normalize(ad.seed_proj(x - ad.seed_mu), dim=-1).detach().numpy()
        assert np.all(np.isfinite(y))
        yc = y - y.mean(axis=0, keepdims=True)
        cov = (yc.T @ yc) / max(yc.shape[0] - 1, 1)
        eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        pr = float((eig.sum() ** 2) / max(float((eig * eig).sum()), 1e-18))
        assert pr > 80.0, f"Low participation ratio on real-data {aname}: PR={pr:.2f}"
        # Verify cone mean collapsed cleanly (mean norm << legacy raw cone norm ~0.85+)
        mean_norm = float(np.linalg.norm(y.mean(axis=0)))
        assert mean_norm < 0.25, f"Cone collapse on real-data {aname}: ||mu||={mean_norm:.4f}"


# ---------------------------------------------------------------------------
# 2. AudioHSTUColBERT Differentiable BiLevel-CatRidge
# ---------------------------------------------------------------------------


def test_colbert_ridge_exact_parity_with_unified_v3_and_adaptive_lam_and_neg_terms() -> None:
    """Verify AudioHSTUColBERT BiLevel-CatRidge matches unified_v3.py:760 (G_all + lam(L) + neg skip) to <1e-5."""
    torch.manual_seed(303)
    N, M, Da = 48, 8, 16
    cat_asp = F.normalize(torch.randn(N, M, Da), dim=-1)
    G_all, has_sig = compute_catalog_bg_gram(cat_asp)
    assert bool(has_sig.all().item())

    cfg = AudioHSTUConfig.tiny(
        d_aspect=Da,
        in_context_ridge_enabled=True,
        in_context_ridge_lam=10.0,
        in_context_ridge_dedup_alpha=0.0,  # isolate exact unified_v3 algebra without audio dedup
        in_context_ridge_bg=3.0,
        in_context_ridge_adaptive_lam=True,
        in_context_ridge_lam_light=20.0,
        in_context_ridge_lam_heavy=6.0,
        in_context_ridge_lam_ref_len=60.0,
        in_context_ridge_sticky_boost=0.0,
        in_context_ridge_rec_boost=0.0,
        in_context_ridge_neg_enabled=True,
        in_context_ridge_neg_alpha=0.50,
        in_context_ridge_neg_target=0.50,
        in_context_ridge_preserve_snr=True,
    )
    model = AudioHSTUColBERT(cfg).eval()
    model.set_catalog_bg_gram(G_all)

    # Nominal base lambda must remain exact 10.0 (backward-compatible with Killer #1 contract)
    assert torch.allclose(F.softplus(model.raw_ridge_lam.detach()) + 1.0, torch.full((M,), 10.0), atol=1e-5)

    # Build B=2 users: user 0 has L=6 slow items + 2 Tier -2 skips; user 1 has L=20 slow items + 0 skips
    B, L_fast, L_slow = 2, 8, 20
    h_idx = torch.zeros((B, L_fast), dtype=torch.long)
    h_idx[0, :4] = torch.tensor([0, 1, 2, 3])
    h_idx[1, :4] = torch.tensor([4, 5, 6, 7])
    hm = torch.zeros((B, L_fast), dtype=torch.bool)
    hm[:, :4] = True
    tier = torch.full((B, L_fast), ENGAGEMENT_TIER_EXPLORATORY, dtype=torch.long)
    tier[0, 2] = ENGAGEMENT_TIER_SKIP
    tier[0, 3] = ENGAGEMENT_TIER_SKIP
    eng = GradedEngagement(
        tier=tier,
        delta_prev_sec=torch.full((B, L_fast), 120.0),
        session_id=torch.zeros((B, L_fast), dtype=torch.long),
        play_count=torch.ones((B, L_fast)),
        completion_ratio=torch.ones((B, L_fast)),
    )

    s_idx = torch.zeros((B, L_slow), dtype=torch.long)
    s_idx[0, :6] = torch.tensor([10, 11, 12, 13, 14, 15])
    s_idx[1, :20] = torch.arange(20, 40)
    s_vm = torch.zeros((B, L_slow), dtype=torch.bool)
    s_vm[0, :6] = True
    s_vm[1, :20] = True
    s_plays = torch.zeros((B, L_slow), dtype=torch.float32)
    s_plays[0, :6] = torch.tensor([1.0, 2.0, 5.0, 1.0, 3.0, 2.0])
    s_plays[1, :20] = torch.linspace(1.0, 8.0, 20)
    slow_in = SlowMemoryInput(
        aspects=cat_asp[s_idx],
        play_count=s_plays,
        sticky_flag=(s_plays >= 3.0).float(),
        valid_mask=s_vm,
    )
    hist_feat = TrackV3Features(
        aspects=cat_asp[h_idx],
        arc_tokens=torch.zeros(B, L_fast, 4, Da),
        dynamics_16=torch.zeros(B, L_fast, 16),
    )

    with torch.no_grad():
        us = model.encode_user_state(hist_feat, eng, hm, slow_memory=slow_in)
    q_base = us["q_base_cent"].float()  # (B, M, Da)

    # Compare directly against unified_v3._solve_direct_ridge_one per user and aspect
    v3_cfg = UnifiedV3Config(
        adaptive_shrinkage=True,
        lam_light=20.0,
        lam_heavy=6.0,
        lam_ref_len=60.0,
        neg_ridge_alpha=0.50,
        neg_ridge_target=0.50,
    )
    I_np = np.eye(Da, dtype=np.float32)
    for ui, L_u in ((0, 6), (1, 20)):
        idxs = s_idx[ui, :L_u].numpy()
        w_raw = np.log1p(s_plays[ui, :L_u].numpy()).astype(np.float64)
        wr = (w_raw / (w_raw.mean() + 1e-8)).astype(np.float32)
        lam_eff, _, _ = compute_adaptive_eb_params(L_u, 10.0, v3_cfg)
        neg_idxs = np.array([2, 3], dtype=np.int64) if ui == 0 else None
        neg_w = np.array([1.0, 1.0], dtype=np.float32) if ui == 0 else None

        sol_ref = np.zeros((M, Da), dtype=np.float32)
        for a in range(M):
            sol_ref[a] = _solve_direct_ridge_one(
                cat_asp[:, a, :].numpy(),
                G_all[a].numpy(),
                I_np,
                None,
                idxs,
                wr,
                lam_eff,
                0.0,
                3.0,
                neg_idxs=neg_idxs,
                neg_w=neg_w,
                neg_alpha=0.50,
                neg_target=0.50,
            )
        rms_ref = float(np.sqrt(np.mean(np.sum(sol_ref * sol_ref, axis=-1)) + 1e-12))
        sol_ref_rms = sol_ref / rms_ref
        max_diff = float(np.max(np.abs(q_base[ui].numpy() - sol_ref_rms)))
        assert max_diff < 1e-4, f"User {ui} BiLevel-CatRidge mismatch vs unified_v3: max_diff={max_diff:.3e}"


def test_colbert_ridge_preserves_per_aspect_snr_recency_sticky_neg_causality_and_xla_pcg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SNR preservation (no blind L2 norm), recency/sticky/neg effects, P0-6/causality, and XLA PCG grads."""
    torch.manual_seed(404)
    B, L, S, C, M, Da = 2, 6, 8, 12, 8, 16
    cfg = AudioHSTUConfig.tiny(d_aspect=Da)
    model = AudioHSTUColBERT(cfg).eval()

    # 1. SNR preservation: aspect 0 has coherent identical history vector, aspect 1 has cancelling +/- pairs
    u0 = F.normalize(torch.randn(Da), dim=-1)
    slow_asp = F.normalize(torch.randn(B, S, M, Da), dim=-1)
    slow_asp[:, :, 0, :] = u0.view(1, 1, Da)
    half = S // 2
    pair_v = F.normalize(torch.randn(B, half, Da), dim=-1)
    slow_asp[:, :half, 1, :] = pair_v
    slow_asp[:, half:, 1, :] = -pair_v

    slow_in = SlowMemoryInput(
        aspects=slow_asp,
        play_count=torch.full((B, S), 2.0),
        sticky_flag=torch.zeros((B, S)),
        valid_mask=torch.ones((B, S), dtype=torch.bool),
        recency=torch.full((B, S), 0.5),
    )
    hist_feat = TrackV3Features(
        aspects=F.normalize(torch.randn(B, L, M, Da), dim=-1),
        arc_tokens=F.normalize(torch.randn(B, L, 4, Da), dim=-1),
        dynamics_16=torch.zeros(B, L, 16),
    )
    eng = _make_eng(B, L, tier_val=ENGAGEMENT_TIER_EXPLORATORY)
    hm = torch.ones((B, L), dtype=torch.bool)

    with torch.no_grad():
        us_snr = model.encode_user_state(hist_feat, eng, hm, slow_memory=slow_in)
    n_a0 = float(us_snr["q_base_cent"][0, 0].norm().item())
    n_a1 = float(us_snr["q_base_cent"][0, 1].norm().item())
    assert n_a0 > 5.0 * max(n_a1, 1e-6), f"SNR not preserved: ||a0||={n_a0:.4f}, ||a1||={n_a1:.4f}"

    # 2. Recency & sticky boosts shift q_base_cent strictly toward boosted item 0
    v_target = F.normalize(torch.randn(M, Da), dim=-1)
    v_other = F.normalize(torch.randn(M, Da), dim=-1)
    s_asp2 = v_other.view(1, 1, M, Da).expand(1, 4, M, Da).clone()
    s_asp2[0, 0] = v_target
    h1 = TrackV3Features(
        aspects=hist_feat.aspects[:1], arc_tokens=hist_feat.arc_tokens[:1], dynamics_16=hist_feat.dynamics_16[:1]
    )
    e1 = _make_eng(1, L)
    hm1 = hm[:1]
    with torch.no_grad():
        us_base = model.encode_user_state(
            h1, e1, hm1,
            slow_memory=SlowMemoryInput(
                aspects=s_asp2, play_count=torch.ones(1, 4), sticky_flag=torch.zeros(1, 4),
                valid_mask=torch.ones(1, 4, dtype=torch.bool), recency=torch.full((1, 4), 0.1),
            ),
        )
        us_rec = model.encode_user_state(
            h1, e1, hm1,
            slow_memory=SlowMemoryInput(
                aspects=s_asp2, play_count=torch.ones(1, 4), sticky_flag=torch.zeros(1, 4),
                valid_mask=torch.ones(1, 4, dtype=torch.bool), recency=torch.tensor([[1.0, 0.1, 0.1, 0.1]]),
            ),
        )
        us_stk = model.encode_user_state(
            h1, e1, hm1,
            slow_memory=SlowMemoryInput(
                aspects=s_asp2, play_count=torch.ones(1, 4), sticky_flag=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                valid_mask=torch.ones(1, 4, dtype=torch.bool), recency=torch.full((1, 4), 0.1),
            ),
        )
    sim_base = float((us_base["q_base_cent"][0] * v_target).sum().item())
    sim_rec = float((us_rec["q_base_cent"][0] * v_target).sum().item())
    sim_stk = float((us_stk["q_base_cent"][0] * v_target).sum().item())
    assert sim_rec > sim_base + 1e-3, f"Recency boost had no effect: {sim_rec} vs {sim_base}"
    assert sim_stk > sim_base + 1e-3, f"Sticky boost had no effect: {sim_stk} vs {sim_base}"

    # 3. Negative skip (Tier -2) repels skipped track; Tier -1 (OAD) and last-pos skip_proxy MUST NOT enter Ridge!
    v_skip = F.normalize(torch.randn(M, Da), dim=-1)
    h_skip = TrackV3Features(
        aspects=v_skip.view(1, 1, M, Da).expand(1, L, M, Da).clone(),
        arc_tokens=torch.zeros(1, L, 4, Da),
        dynamics_16=torch.zeros(1, L, 16),
    )
    sm_fixed = SlowMemoryInput(
        aspects=s_asp2, play_count=torch.ones(1, 4), sticky_flag=torch.zeros(1, 4),
        valid_mask=torch.ones(1, 4, dtype=torch.bool),
    )
    e_oad = _make_eng(1, L, tier_val=ENGAGEMENT_TIER_ONE_AND_DONE)
    e_last_sp = _make_eng(1, L, tier_val=ENGAGEMENT_TIER_EXPLORATORY, is_skip_proxy=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]))
    e_skip = _make_eng(1, L, tier_val=ENGAGEMENT_TIER_EXPLORATORY)
    e_skip.tier[0, 1] = ENGAGEMENT_TIER_SKIP
    with torch.no_grad():
        q_clean = model.encode_user_state(h_skip, e1, hm1, slow_memory=sm_fixed)["q_base_cent"]
        q_oad = model.encode_user_state(h_skip, e_oad, hm1, slow_memory=sm_fixed)["q_base_cent"]
        q_last_sp = model.encode_user_state(h_skip, e_last_sp, hm1, slow_memory=sm_fixed)["q_base_cent"]
        q_sk = model.encode_user_state(h_skip, e_skip, hm1, slow_memory=sm_fixed)["q_base_cent"]
    assert torch.allclose(q_clean, q_oad, atol=1e-6), "P0-6 violation: Tier -1 OAD leaked into negative Ridge!"
    assert torch.allclose(q_clean, q_last_sp, atol=1e-6), "Causality violation: last-pos is_skip_proxy leaked into Ridge!"
    assert float((q_sk[0] * v_skip).sum().item()) < float((q_clean[0] * v_skip).sum().item()) - 0.1

    # 4. XLA PCG path (no cholesky!) + live finite grads on ALL new Ridge parameters + EMA buffer update in train() only
    model.train()
    cand_feat = TrackV3Features(
        aspects=F.normalize(torch.randn(C, M, Da), dim=-1),
        arc_tokens=F.normalize(torch.randn(C, 4, Da), dim=-1),
        dynamics_16=torch.zeros(C, 16),
    )
    # Inject NaN in masked candidate slot -> must NOT poison catalog_bg_gram!
    cand_asp_nan = cand_feat.aspects.clone()
    cand_asp_nan[-1] = float("nan")
    cand_nan = TrackV3Features(aspects=cand_asp_nan, arc_tokens=cand_feat.arc_tokens, dynamics_16=cand_feat.dynamics_16)
    cm_pool = torch.ones(C, dtype=torch.bool)
    cm_pool[-1] = False

    eng_train = _make_eng(B, L, tier_val=ENGAGEMENT_TIER_EXPLORATORY)
    eng_train.tier[:, 0] = ENGAGEMENT_TIER_SKIP
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(hist_feat, eng_train, hm, cand_nan, slow_memory=slow_in, cand_mask=cm_pool)
        loss = out["logits"][:, :-1].float().pow(2).mean()
    loss.backward()
    assert bool(torch.isfinite(model.catalog_bg_gram).all().item())
    assert bool(model.catalog_bg_gram_initialized.all().item())
    for pname in (
        "raw_ridge_lam",
        "raw_ridge_bg",
        "raw_ridge_aspect_scale",
        "raw_ridge_neg_alpha",
        "raw_ridge_neg_target",
        "ridge_aspect_metric_log",
    ):
        p = getattr(model, pname)
        assert p is not None and p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {pname}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Dead grad on {pname}"

    # Verify eval() does NOT mutate catalog_bg_gram
    g_before = model.catalog_bg_gram.detach().clone()
    model.eval()
    with torch.no_grad():
        _ = model(hist_feat, eng_train, hm, cand_feat, slow_memory=slow_in)
    assert torch.equal(g_before, model.catalog_bg_gram), "eval() mutated catalog_bg_gram!"

    # Verify PCG solve on XLA mock device never calls cholesky and converges cleanly
    def _forbid_cholesky(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cholesky must never be called on XLA!")

    monkeypatch.setattr(torch.linalg, "cholesky", _forbid_cholesky)
    A_test = (
        torch.einsum("blai,blaj->baij", slow_asp, slow_asp)
        + (3.0 * S) * model.catalog_bg_gram.unsqueeze(0)
        + 15.0 * torch.eye(Da).view(1, 1, Da, Da)
    )
    b_test = slow_asp.sum(dim=1).unsqueeze(-1)
    st: dict[str, torch.Tensor] = {}
    sol_xla = solve_spd_ridge(A_test, b_test, device=SimpleNamespace(type="xla"), status_out=st)
    assert torch.isfinite(sol_xla).all() and bool(st["pcg_ok"].item())

    # Audit #2 B3 fail-closed mutant: diverged PCG NaN sentinel MUST propagate through SNR-preserving q_base_cent!
    import eigenrhythm.audio_hstu.model as hstu_mod

    monkeypatch.setattr(
        hstu_mod,
        "solve_spd_ridge",
        lambda A_r, rhs_r, **kw: torch.full_like(rhs_r, float("nan")),
    )
    with torch.no_grad():
        out_nan_pcg = model(hist_feat, eng_train, hm, cand_feat, slow_memory=slow_in)
    assert not bool(torch.isfinite(out_nan_pcg["q_base_cent"]).all().item()), "NaN PCG sentinel was silently zeroed!"
    assert not bool(torch.isfinite(out_nan_pcg["logits"]).all().item()), "NaN PCG sentinel failed to propagate to logits!"

    # 5. Legacy checkpoint backward compat (from_dict without new Ridge keys loads pre-fix state_dict strict=True)
    leg_d = AudioHSTUConfig.tiny(d_aspect=Da).to_dict()
    for k_new in (
        "in_context_ridge_bg",
        "in_context_ridge_adaptive_lam",
        "in_context_ridge_sticky_boost",
        "in_context_ridge_rec_boost",
        "in_context_ridge_neg_enabled",
        "in_context_ridge_preserve_snr",
    ):
        leg_d.pop(k_new, None)
    leg_cfg = AudioHSTUConfig.from_dict(leg_d)
    assert leg_cfg.in_context_ridge_bg == 0.0 and leg_cfg.in_context_ridge_preserve_snr is False
    m_leg = AudioHSTUColBERT(leg_cfg).eval()
    sd_old = {k: v for k, v in m_leg.state_dict().items() if not k.startswith("catalog_bg_gram")}
    m_leg2 = AudioHSTUColBERT(leg_cfg).eval()
    m_leg2.load_state_dict(sd_old, strict=True)


def test_colbert_ridge_gaussian_noise_mutant_auc_near_chance() -> None:
    """Adversarial mutant (AGENTS.md Guardrail #2): random Gaussian embeddings produce ROC-AUC ~ 0.50."""
    torch.manual_seed(505)
    N, U, M, Da = 256, 32, 8, 16
    cat_asp = F.normalize(torch.randn(N, M, Da), dim=-1)
    cat_arc = F.normalize(torch.randn(N, 4, Da), dim=-1)
    cat_dyn = torch.zeros(N, 16)
    cfg = AudioHSTUConfig.tiny(d_aspect=Da)
    model = AudioHSTUColBERT(cfg).eval()
    g_cat, _ = compute_catalog_bg_gram(cat_asp)
    model.set_catalog_bg_gram(g_cat)

    h_idx = torch.randint(0, N, (U, 12))
    s_idx = torch.randint(0, N, (U, 12))
    eng = _make_eng(U, 12)
    hm = torch.ones((U, 12), dtype=torch.bool)
    slow = SlowMemoryInput(
        aspects=cat_asp[s_idx],
        play_count=torch.ones(U, 12),
        sticky_flag=torch.zeros(U, 12),
        valid_mask=torch.ones(U, 12, dtype=torch.bool),
    )
    cand = TrackV3Features(aspects=cat_asp, arc_tokens=cat_arc, dynamics_16=cat_dyn)
    hist = TrackV3Features(aspects=cat_asp[h_idx], arc_tokens=cat_arc[h_idx], dynamics_16=cat_dyn[h_idx])
    with torch.no_grad():
        scores = model(hist, eng, hm, cand, slow_memory=slow, apply_csls=False)["logits"].numpy()
    assert np.all(np.isfinite(scores))
    rng = np.random.default_rng(505)
    aucs = []
    for u in range(U):
        pos = np.zeros(N, dtype=bool)
        pos[rng.choice(N, size=5, replace=False)] = True
        aucs.append(float(fast_roc_auc(scores[u], pos)))
    mean_auc = float(np.mean(aucs))
    assert 0.42 <= mean_auc <= 0.58, f"Gaussian noise mutant AUC deviated from chance: {mean_auc:.4f}"


# ---------------------------------------------------------------------------
# 3. AudioHSTULoss Per-Positive Hard-Negative Contrast & Same-Artist Masking
# ---------------------------------------------------------------------------


def test_hstu_loss_per_positive_hard_neg_fixes_p_mean_hn_bug_and_fails_closed_on_nan() -> None:
    """Verify per-positive hard-neg contrast differentiates easy vs hard multi-genre positives (unlike p_mean_hn)."""
    loss_fn = AudioHSTULoss(
        AudioHSTULossConfig(
            infonce_weight=0.0,
            proto_balance_weight=0.0,
            xuser_unif_weight=0.0,
            gate_entropy_weight=0.0,
            hard_neg_weight=1.0,
            hard_neg_k=4,
            oad_margin_weight=0.0,
            skip_veto_weight=0.0,
            label_smoothing=0.0,
        )
    )

    # 1. Single-positive exact equivalence with -log_softmax([s_p, h_1..h_4])[0]
    logits_1 = torch.tensor([[2.5, 1.0, 3.0, -0.5, 4.0, 0.2]], requires_grad=True)
    pm_1 = torch.tensor([[True, False, False, False, False, False]])
    out_1 = loss_fn(logits_1, pm_1)
    top4 = torch.tensor([4.0, 3.0, 1.0, 0.2])
    ref_1 = -F.log_softmax(torch.cat([logits_1[0, :1], top4]), dim=0)[0]
    assert torch.allclose(out_1.hard_neg, ref_1, atol=1e-6)

    # 2. Multi-positive: easy pos s0=+8.0 vs hard pos s1=-2.0 against hard negs around +3.0
    logits_2 = torch.tensor([[8.0, -2.0, 3.0, 3.1, 2.9, 3.05, -5.0]], requires_grad=True)
    pm_2 = torch.tensor([[True, True, False, False, False, False, False]])
    out_2 = loss_fn(logits_2, pm_2)
    out_2.total.backward()
    g = logits_2.grad[0]
    assert torch.isfinite(g).all()
    # Under old p_mean_hn, |g[0]| == |g[1]| identically! Under per-positive contrast, hard pos dominates >20x!
    assert abs(float(g[1].item())) > 20.0 * abs(float(g[0].item())), (
        f"Expected hard pos grad >> easy pos grad, got g_easy={g[0].item():.4e}, g_hard={g[1].item():.4e}"
    )
    # Strict Jensen gap vs old scalar p_mean_hn
    h4 = torch.tensor([3.0, 3.1, 2.9, 3.05])
    old_p_mean = -F.log_softmax(torch.cat([torch.tensor([3.0]), h4]), dim=0)[0]
    assert float(out_2.hard_neg.item()) > float(old_p_mean.item()) + 0.5

    # 3. Mutant: NaN in valid positive or hard-negative logit MUST propagate NaN (fail closed)
    logits_nan = logits_2.detach().clone()
    logits_nan[0, 1] = float("nan")
    out_nan = loss_fn(logits_nan, pm_2)
    assert not bool(torch.isfinite(out_nan.total).item()), "NaN logit must fail closed!"


def test_hstu_loss_same_artist_false_negative_masking_and_train_step_integration(tmp_path: Path) -> None:
    """Verify static-shape same-artist FN masking protects pos/oad/skip while zeroing FN grads, plus train_731 wiring."""
    import train_731_v6e1 as t731

    loss_fn = AudioHSTULoss(
        AudioHSTULossConfig(
            infonce_weight=1.0,
            hard_neg_weight=0.5,
            hard_neg_k=4,
            proto_balance_weight=0.0,
            xuser_unif_weight=0.0,
            gate_entropy_weight=0.0,
            oad_margin_weight=0.0,
            skip_veto_weight=0.25,
            label_smoothing=0.0,
            mask_same_artist_negatives=True,
        )
    )
    # Candidates:
    #   0: true positive (artist 7)
    #   1: same-pos-artist false negative (artist 7, high score +6.0) -> MUST be masked (grad == 0)
    #   2: seen-history-artist false negative (artist 42 in exclude_artist_ids, +6.0) -> MUST be masked (grad == 0)
    #   3: explicit Tier -2 skip neg (artist 7, skip_neg_mask=True) -> MUST NOT be masked (non-zero grad!)
    #   4, 5: genuine negatives (artists 99, 100) -> MUST have non-zero grad!
    logits = torch.tensor([[2.0, 6.0, 6.0, 1.5, 1.0, 0.5]], requires_grad=True)
    pm = torch.tensor([[True, False, False, False, False, False]])
    skip_m = torch.tensor([[False, False, False, True, False, False]])
    cand_arts = torch.tensor([7, 7, 42, 7, 99, 100], dtype=torch.long)
    excl_arts = torch.tensor([[42, -1, -1]], dtype=torch.long)

    out = loss_fn(
        logits,
        pm,
        skip_neg_mask=skip_m,
        cand_artist_ids=cand_arts,
        exclude_artist_ids=excl_arts,
    )
    out.total.backward()
    g = logits.grad[0]
    assert torch.isfinite(g).all()
    assert float(g[1].abs().item()) == 0.0, f"Same-positive-artist FN leaked grad: {g[1].item()}"
    assert float(g[2].abs().item()) == 0.0, f"Seen-history-artist FN leaked grad: {g[2].item()}"
    assert float(g[0].abs().item()) > 0.0, "Positive lost grad!"
    assert float(g[3].abs().item()) > 0.0, "Explicit skip neg was wrongly masked!"
    assert float(g[4].abs().item()) > 0.0 and float(g[5].abs().item()) > 0.0

    # End-to-end MegaTasteGraphSampler -> pack -> run_phase1_hstu_step wiring check (synthetic shards)
    shard_dir = tmp_path / "mega_step0"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_u, seq_len = 8, 24
    rng = np.random.default_rng(606)
    item_idx = rng.integers(0, 60, size=n_u * seq_len, dtype=np.int64)
    # Deterministic item -> artist mapping (3 tracks per artist)
    artist_id = item_idx // 3
    user_ptr = np.arange(0, (n_u + 1) * seq_len, seq_len, dtype=np.int64)
    user_split = np.zeros(n_u, dtype=np.int8)
    np.save(shard_dir / "user_ptr.npy", user_ptr)
    np.save(shard_dir / "user_split.npy", user_split)
    np.save(shard_dir / "item_idx.npy", item_idx)
    np.save(shard_dir / "artist_id.npy", artist_id)
    np.save(shard_dir / "delta_prev_sec.npy", np.full(n_u * seq_len, 120.0, dtype=np.float32))
    np.save(shard_dir / "session_boundary.npy", np.zeros(n_u * seq_len, dtype=np.int8))
    np.save(shard_dir / "causal_completion_v2.npy", np.ones(n_u * seq_len, dtype=np.float16))
    (shard_dir / "manifest.json").write_text(
        json.dumps({"zero_overlap_verified": True, "causal_signals_verified": True, "checks": {"final_test_touched": False}}),
        encoding="utf-8",
    )

    sampler = t731.MegaTasteGraphSampler(shard_dir, batch_size=4, l_fast=12, l_slow=12, k_causal=4, n_shared_negs=8, seed=606)
    assert sampler._item_artist_id is not None
    raw_b = sampler.sample_batch()
    assert "s_rec" in raw_b and "exclude_artist_ids" in raw_b
    assert bool((raw_b["s_rec"][raw_b["s_mask"]] > 0.0).all()) and bool((raw_b["s_rec"][raw_b["s_mask"]] <= 1.0).all())

    pk = t731.pack_mega_batch_to_static_u(raw_b, u_static=32, device="cpu", item_artist_table=sampler._item_artist_id)
    assert pk["cand_artist_ids_live"] is not None and pk["exclude_artist_ids"] is not None and pk["slow_recency"] is not None

    Da = 16
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=Da)).train()
    moco = t731.MoCoAspectQueue(queue_size=16, n_aspects=8, d_aspect=Da)
    store = t731.DeterministicHashAudioStore(d_aspect=Da, seed=606)
    feats = store.fetch_features(pk["unique_item_ids"], pk["unique_valid_mask_np"], device=torch.device("cpu"))
    res = t731.run_phase1_hstu_step(
        hstu=hstu,
        hstu_loss_fn=AudioHSTULoss(AudioHSTULossConfig(hard_neg_weight=0.25)),
        moco_queue=moco,
        bank_feats=feats,
        unique_valid_mask=pk["unique_valid_mask"],
        hist_local_idx=pk["hist_local_idx"],
        hist_mask=pk["hist_mask"],
        eng=pk["eng"],
        slow_local_idx=pk["slow_local_idx"],
        slow_plays=pk["slow_plays"],
        slow_sticky=pk["slow_sticky"],
        slow_recency=pk["slow_recency"],
        slow_mask=pk["slow_mask"],
        cand_local_idx=pk["cand_local_idx"],
        pos_mask_live=pk["pos_mask_live"],
        pos_weights_live=pk["pos_weights_live"],
        self_exclude_mask_live=pk["self_exclude_mask_live"],
        cand_artist_ids_live=pk["cand_artist_ids_live"],
        exclude_artist_ids=pk["exclude_artist_ids"],
        unique_item_ids=pk["unique_item_ids_t"],
        hist_item_ids_raw=pk["hist_item_ids_raw"],
        slow_item_ids_raw=pk["slow_item_ids_raw"],
        pos_item_ids_raw=pk["pos_item_ids_raw"],
        use_bf16=False,
    )
    assert math.isfinite(float(res["loss_total"].item()))
    assert bool((moco.artist_ids[moco.valid] >= 0).all().item()), "MoCo queue did not store artist_ids!"
    assert bool(hstu.catalog_bg_gram_initialized.all().item())
