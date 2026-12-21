"""Deterministic CPU regression & adversarial mutant tests for ADVERSARIAL_AUDIT_EIGEN_2 + #727 fixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.eval_harness import assert_zero_leakage
from eigenrhythm.encoder_v1.distill import dispersive_loss
from eigenrhythm.encoder_v2.backbone import compute_balanced_segment_quotas, sample_token_drop_indices
from eigenrhythm.encoder_v2.distill import load_v2_checkpoint, save_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.model.phase8_wave2 import (
    DealRank16x32Ranker,
    MiniTastePFNRanker,
    _eval_val_ndcg20_fast,
    build_pair_sims_coord_free,
)
from eigenrhythm.model.reranker_v1 import splice_top_k_scores, zscore_rows
from eigenrhythm.taste_xfmr.eval_bridge import encode_catalog_sections, score_user_histories_with_tastexfmr
from eigenrhythm.taste_xfmr.gradcache_cotrain import ANTI_CONE_HEAD_NAMES
from eigenrhythm.taste_xfmr.model import (
    CausalDiffV2Attention,
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    center_and_renorm_global_heads,
    fit_global_head_means,
)
from eigenrhythm.taste_xfmr.train import CatalogAudioStore, TasteLossConfig, TasteXfmrLoss


def _make_wave0_model_and_store(n_items: int = 16, seed: int = 7) -> tuple[UserTasteTransformer, CatalogAudioStore]:
    torch.manual_seed(seed)
    base_cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True)
    cfg = TasteXfmrConfig(
        **{
            **base_cfg.to_dict(),
            "dropout": 0.0,
            "cf_dropout_prob": 0.0,
            "global_acoustic_dim": 1536,
            "clap2_l_dim": 960,
            "n_aspects": 6,
            "d_aspect": 16,
            "n_pos_prototypes": 8,
            "use_max_prototype_routing": True,
        }
    )
    model = UserTasteTransformer(cfg).eval()
    g = torch.Generator().manual_seed(seed + 1)
    cat = TrackAudioFeatures(
        stream_compact=torch.randn(n_items, 5, 6, 256, generator=g) * 0.2,
        trajectory=torch.randn(n_items, 6, generator=g) * 0.2,
        dynamics_16=torch.randn(n_items, 16, generator=g) * 0.2,
        stem_active=torch.ones(n_items, 6, 4) * 0.8,
        global_acoustic=torch.randn(n_items, 1536, generator=g) * 0.2,
        acoustic_mrl_emb=torch.randn(n_items, 256, generator=g) * 0.2,
        clap2_l_emb=torch.randn(n_items, 960, generator=g) * 0.2,
        cf_emb=torch.randn(n_items, 256, generator=g) * 0.2,
    )
    store = CatalogAudioStore.from_track_audio_features(cat)
    return model, store


# ---------------------------------------------------------------------------
# Audit2 P0-1: eval_bridge preserves Wave-0 aspect_head + fail-closed guard
# ---------------------------------------------------------------------------


def test_audit2_p0_1_eval_bridge_preserves_wave0_aspect_head_and_fails_closed() -> None:
    model, store = _make_wave0_model_and_store(n_items=16, seed=11)
    assert model.aspect_head is not None

    # encode_catalog_sections returns (cand_sections, cand_aspects) for Wave-0
    enc_out = encode_catalog_sections(model, store, device="cpu")
    assert isinstance(enc_out, tuple) and len(enc_out) == 2
    cand_sec, cand_asp = enc_out
    assert cand_sec.shape[:2] == (16, 6)
    assert cand_asp.shape[:3] == (16, 6, 6)

    user_histories = [
        (np.array([0, 1, 2, 3], dtype=np.int64), np.array([1.0, 2.0, 1.0, 3.0], dtype=np.float32)),
        (np.array([4, 5, 6], dtype=np.int64), np.array([1.0, 1.0, 2.0], dtype=np.float32)),
    ]
    scores_base, _ = score_user_histories_with_tastexfmr(model, store, user_histories, hist_len=8, device="cpu")
    assert scores_base.shape == (2, 16)
    assert np.all(np.isfinite(scores_base))

    # Fail-closed guard: calling score_candidate_sections without cand_aspects on Wave-0 MUST fail!
    h_idx = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    ha = store.gather(h_idx)
    eng = ImplicitEngagement(
        completion_ratio=torch.ones(1, 4),
        play_count=torch.ones(1, 4),
        recency_sec=torch.zeros(1, 4),
        delta_prev_sec=torch.full((1, 4), 180.0),
        session_boundary=torch.zeros(1, 4),
    )
    us = model.encode_user_state(ha, eng, torch.ones(1, 4, dtype=torch.bool))
    with pytest.raises(AssertionError, match="cand_aspects"):
        model.score_candidate_sections(us, cand_sec, cand_aspects=None)

    # Adversarial mutant: corrupting aspect_head weights + blend=+20 MUST change eval_bridge scores!
    with torch.no_grad():
        model.aspect_head.aspect_query_proj.weight.mul_(1000.0)
        model.aspect_head.aspect_blend_logit.fill_(20.0)
    scores_mut, _ = score_user_histories_with_tastexfmr(model, store, user_histories, hist_len=8, device="cpu")
    diff = float(np.max(np.abs(scores_mut - scores_base)))
    assert diff > 0.05, f"Audit2 P0-1 regression: eval_bridge ignored aspect_head (diff={diff})"


# ---------------------------------------------------------------------------
# Audit2 P0-2 + #727: Global head centering, Stage-1 bias=False + legacy load
# ---------------------------------------------------------------------------


def test_audit2_p0_2_global_head_centering_stage1_bias_false_and_727_scope(tmp_path: Path) -> None:
    # #727: ANTI_CONE_HEAD_NAMES excludes clap2_emb & mert_emb (teacher-inherited cones)
    assert ANTI_CONE_HEAD_NAMES == ("mulan_emb", "clap2_l_emb", "cf_emb")

    # Zero-retrain train-only per-head centering turns cone-collapsed head (||mu|| ~ 0.99) isotropic
    rng = np.random.default_rng(21)
    N = 128
    head_dims = (32, 32, 32)
    base_dir = np.ones((1, 32), dtype=np.float32)
    base_dir /= np.linalg.norm(base_dir)
    h0 = rng.standard_normal((N, 32)).astype(np.float32)
    h1_cone = base_dir + 0.05 * rng.standard_normal((N, 32)).astype(np.float32)
    h2_cone = -base_dir + 0.05 * rng.standard_normal((N, 32)).astype(np.float32)
    g_raw = np.concatenate(
        [
            h0 / (np.linalg.norm(h0, axis=-1, keepdims=True) + 1e-8),
            h1_cone / (np.linalg.norm(h1_cone, axis=-1, keepdims=True) + 1e-8),
            h2_cone / (np.linalg.norm(h2_cone, axis=-1, keepdims=True) + 1e-8),
        ],
        axis=1,
    )
    assert float(np.linalg.norm(g_raw[:, 32:64].mean(axis=0))) > 0.95

    held_mask = np.zeros(N, dtype=bool)
    held_mask[:20] = True
    allow_mask = ~held_mask

    # Gate 1 zero-leakage: mutating held_mask rows changes allow_mask centered outputs by exact 0.0
    def _center_fn(arr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(arr)
        mu = fit_global_head_means(t, head_dims, allow_mask=allow_mask)
        return center_and_renorm_global_heads(t, mu, head_dims).numpy()[allow_mask]

    assert_zero_leakage(_center_fn, g_raw, held_mask)
    centered_allow = _center_fn(g_raw)
    assert float(np.linalg.norm(centered_allow[:, 32:64].mean(axis=0))) < 0.15
    assert float(np.linalg.norm(centered_allow[:, 64:96].mean(axis=0))) < 0.15

    # Stage-1 bias=False on mert_ep_alf_proj & clap2_mid_proj + backwards-compatible legacy load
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
    assert enc.mert_ep_alf_proj is not None and enc.clap2_mid_proj is not None
    assert enc.mert_ep_alf_proj[1].bias is None
    assert enc.clap2_mid_proj[1].bias is None

    # Save a synthetic legacy checkpoint with extra .1.bias keys and verify load_v2_checkpoint succeeds!
    ckpt_p = tmp_path / "legacy_teacher_bias.pt"
    save_v2_checkpoint(ckpt_p, model=enc, step=1)
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    raw["model_state"]["mert_ep_alf_proj.1.bias"] = torch.zeros(enc_cfg.teacher_mert_dim)
    raw["model_state"]["clap2_mid_proj.1.bias"] = torch.zeros(enc_cfg.teacher_clap2_mid_dim)
    torch.save(raw, ckpt_p)

    meta = load_v2_checkpoint(ckpt_p, model=None, with_teacher_heads=True, map_location="cpu")
    assert isinstance(meta["model"], EncoderV2Base)


# ---------------------------------------------------------------------------
# Audit2 P0-4: splice_top_k_scores exact empirical quantile matching
# ---------------------------------------------------------------------------


def test_audit2_p0_4_splice_top_k_scores_quantile_matched_zero_bpp_artifact() -> None:
    rng = np.random.default_rng(41)
    U, N, K = 16, 400, 64
    # Heavy right-tailed base scores (the exact regime that triggered -0.5659 bpp artifact!)
    base = np.exp(rng.standard_normal((U, N)) * 0.8).astype(np.float32)
    base_z = zscore_rows(base)
    cand_idxs = [np.argsort(-base_z[u])[:K] for u in range(U)]

    # Identity-order symmetric reranker scores
    id_rerank = np.tile(np.linspace(2.0, -2.0, K, dtype=np.float32), (U, 1))
    spliced_id = splice_top_k_scores(base, cand_idxs, id_rerank, alpha=1.0)
    assert float(np.max(np.abs(spliced_id - base_z))) < 1e-6, "Identity reranker mutated scores / bpp!"

    # alpha == 0.0 must be an exact identity even with random reranker scores
    rand_rerank = rng.standard_normal((U, K)).astype(np.float32)
    spliced_a0 = splice_top_k_scores(base, cand_idxs, rand_rerank, alpha=0.0)
    assert float(np.max(np.abs(spliced_a0 - base_z))) == 0.0

    # Non-identity reranker preserves exact marginal multiset of Top-K scores (zero distribution shift!)
    spliced_reord = splice_top_k_scores(base, cand_idxs, rand_rerank, alpha=0.8)
    for u in range(U):
        np.testing.assert_allclose(
            np.sort(spliced_reord[u, cand_idxs[u]]),
            np.sort(base_z[u, cand_idxs[u]]),
            atol=1e-6,
        )


# ---------------------------------------------------------------------------
# Audit2 P0-5: mxu_align_tokens=128 vs temporal_k=6 balanced quotas
# ---------------------------------------------------------------------------


def test_audit2_p0_5_mxu128_k6_balanced_quotas_zero_out_of_window() -> None:
    quotas = compute_balanced_segment_quotas(128, 6)
    assert quotas == (21, 21, 22, 22, 21, 21)
    assert sum(quotas) == 128

    g = torch.Generator().manual_seed(51)
    pos_ids = sample_token_drop_indices(
        batch_size=16, seq_len=240, drop_ratio=0.4667, n_segments=6, align_to=128, generator=g
    )
    assert pos_ids.shape == (16, 128)
    # Every token in segment slice s must belong strictly to window [40*s, 40*(s+1)) (0.0% out-of-window!)
    off = 0
    for s_idx, qs in enumerate(quotas):
        seg_pos = pos_ids[:, off : off + qs]
        assert bool(((seg_pos >= s_idx * 40) & (seg_pos < (s_idx + 1) * 40)).all().item())
        off += qs

    # End-to-end EncoderV2Base forward + backward under drop_ratio=0.4667, mxu_align_tokens=128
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
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        stratified_segment_drop=True,
        with_teacher_heads=False,
    )
    enc = EncoderV2Base(enc_cfg).train()
    feats = torch.randn(2, 240, 1440, dtype=torch.float32) * 0.1
    aux = torch.randn(2, 1440, 4, dtype=torch.float32) * 0.1
    out = enc.forward_features(feats, aux)
    assert out["stream_compact"].shape == (2, 5, 6, 256)
    assert out["stem_active"].shape == (2, 6, 4)
    assert torch.isfinite(out["stream_compact"]).all()
    (out["stream_compact"].sum() + out["stem_active"].sum()).backward()


# ---------------------------------------------------------------------------
# Audit2 P1-1 + #727: CausalDiffV2Attention cancellation, aspect diversity, LogQ neg-only
# ---------------------------------------------------------------------------


def test_audit2_p1_1_diffv2_cancellation_aspect_diversity_and_logq_neg_only() -> None:
    # 1. CausalDiffV2Attention exact common-mode cancellation under .train() with dropout=0.2
    attn = CausalDiffV2Attention(d_model=32, n_heads=4, n_kv_heads=2, dropout=0.2).train()
    attn.out_drop.p = 0.0  # isolate SDPA dropout cancellation
    with torch.no_grad():
        # Force q1 == q2, k1 == k2, lambda == 1.0 -> exact o1 - 1.0 * o2 == 0.0
        half_q = attn.q_proj.weight.shape[0] // 2
        attn.q_proj.weight[half_q:].copy_(attn.q_proj.weight[:half_q])
        half_k = attn.k_proj.weight.shape[0] // 2
        attn.k_proj.weight[half_k:].copy_(attn.k_proj.weight[:half_k])
        attn.lambda_proj.weight.zero_()
        attn.lambda_proj.bias.fill_(50.0)  # sigmoid(50) == 1.0
    x = torch.randn(2, 16, 32)
    cos = torch.ones(1, 1, 16, 4)
    sin = torch.zeros(1, 1, 16, 4)
    out = attn(x, cos, sin)
    assert float(out.abs().max().item()) < 1e-6, f"Dual-SDPA dropout broke cancellation: max={out.abs().max().item()}"

    # 2. Wave-0 user_aspect_queries diversity loss + #727 LogQ negative-only correction
    crit = TasteXfmrLoss(TasteLossConfig(w_query_diversity=1.0, w_hard_neg=0.0, w_skip_veto=0.0))
    B, C = 4, 8
    logits = torch.randn(B, C, requires_grad=True)
    pos_mask = torch.zeros(B, C, dtype=torch.bool)
    pos_mask[:, 0] = True
    # Collapsed identical prototypes across M_pos=4 for each of M_a=6 aspects
    q_asp = torch.nn.functional.normalize(torch.ones(B, 4, 6, 8), dim=-1).requires_grad_(True)
    outputs = {
        "logits": logits,
        "raw_scores": logits,
        "veto_penalty": torch.zeros_like(logits),
        "temperature": torch.tensor(1.0),
        "has_skips": torch.zeros(B, dtype=torch.bool),
        "user_aspect_queries": q_asp,
    }
    log_q_1 = torch.tensor([[0.0, 1.0, 2.0, 0.5, 1.5, 0.2, 0.3, 0.4]] * B)
    log_q_2 = log_q_1.clone()
    log_q_2[:, 0] = 9.5  # mutate ONLY positive slot!

    loss1, m1 = crit(outputs, pos_mask, log_q_correction=log_q_1, return_metrics=True)
    loss2, _ = crit(outputs, pos_mask, log_q_correction=log_q_2, return_metrics=True)
    assert m1["loss_query_div"] > 0.1, "Wave-0 user_aspect_queries got zero diversity penalty!"
    assert float((loss1 - loss2).abs().item()) == 0.0, "#727 regression: LogQ modified positive target logit!"


# ---------------------------------------------------------------------------
# Audit2 P1-2: dispersive_loss same_track_mask
# ---------------------------------------------------------------------------


def test_audit2_p1_2_dispersive_loss_same_track_mask() -> None:
    # Batch of 4 paired tracks (c0, c1): [0,1] are mates, [2,3] are mates
    z_base = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.99, 0.14, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.99, 0.14]]),
        dim=-1,
    )
    same_mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, False, False],
            [False, False, True, True],
            [False, False, True, True],
        ]
    )
    z_unmasked = z_base.clone().requires_grad_(True)
    z_masked = z_base.clone().requires_grad_(True)

    loss_unmasked = dispersive_loss(z_unmasked, temperature=0.5)
    loss_masked = dispersive_loss(z_masked, temperature=0.5, same_track_mask=same_mask)
    assert float(loss_unmasked.item()) > float(loss_masked.item()) + 0.5

    loss_unmasked.backward()
    loss_masked.backward()
    # Unmasked pushes track 0 away from its mate track 1 (negative dot product with mate!)
    repel_unmasked = float((z_unmasked.grad[0] * z_base[1]).sum().item())
    repel_masked = float((z_masked.grad[0] * z_base[1]).sum().item())
    assert repel_unmasked > 0.01
    assert abs(repel_masked) < 1e-5


# ---------------------------------------------------------------------------
# Audit2 P1-4: phase8_wave2 tie-break, MiniTastePFN mask, no double log1p, DealRank pad
# ---------------------------------------------------------------------------


def test_audit2_p1_4_phase8_wave2_fixes() -> None:
    # 1. _eval_val_ndcg20_fast: collapsed constant-zero ranker must NOT inherit Stage-1 NDCG!
    U, K = 50, 100
    y_val = np.zeros((U, K), dtype=np.float32)
    y_val[:, :5] = 1.0  # positives sit at indices 0..4 (Stage-1 top-5!)
    const_preds = np.zeros((U, K), dtype=np.float32)
    ndcg_const = _eval_val_ndcg20_fast(const_preds, y_val, seed=42)
    assert ndcg_const < 0.25, f"Collapsed constant ranker leaked Stage-1 order: ndcg={ndcg_const}"

    # 2. MiniTastePFNRanker: all-False u_hist_mask == exact 0.0 diff vs pair_sims=None
    pfn = MiniTastePFNRanker(in_dim=8, pair_dim=5, d_model=16, n_heads=2, hidden_dim=32, dropout=0.0).eval()
    x = torch.randn(2, 12, 8)
    ps = torch.randn(2, 12, 6, 5)
    all_false_mask = torch.zeros(2, 6, dtype=torch.bool)
    with torch.no_grad():
        o_none = pfn(x, pair_sims=None, u_hist_mask=None)
        o_empty = pfn(x, pair_sims=ps, u_hist_mask=all_false_mask)
    assert float((o_none - o_empty).abs().max().item()) == 0.0

    # 3. build_pair_sims_coord_free: no double log1p on h_w
    embs = {k: np.eye(8, dtype=np.float32) for k in ("cf", "mu", "c2", "mert")}
    cands = np.array([[0, 1, 2]], dtype=np.int64)
    h_idx = np.array([[3, 4]], dtype=np.int64)
    h_w = np.array([[2.5, 4.0]], dtype=np.float32)
    h_mask = np.array([[True, True]], dtype=bool)
    ps_out = build_pair_sims_coord_free(cands, h_idx, h_w, h_mask, embs, device="cpu")
    np.testing.assert_allclose(ps_out[0, 0, :, 4].astype(np.float32), h_w[0], atol=1e-2)

    # 4. DealRank16x32Ranker: mutating padded candidates (cand_arts < 0) gives exact 0.0 diff on valid logits
    deal = DealRank16x32Ranker(in_dim=8, d_model=16, n_heads=2, n_buckets=4, bucket_size=8, dropout=0.0).eval()
    x1 = torch.randn(2, 24, 8)
    x2 = x1.clone()
    cand_arts = torch.ones(2, 24, dtype=torch.long)
    cand_arts[:, 16:] = -1  # slots 16..23 are padded
    x2[:, 16:, :] += 50.0
    with torch.no_grad():
        d1 = deal(x1, cand_arts=cand_arts)[:, :16]
        d2 = deal(x2, cand_arts=cand_arts)[:, :16]
    assert float((d1 - d2).abs().max().item()) < 1e-6, f"DealRank leaked padded candidates: max={float((d1 - d2).abs().max().item())}"
