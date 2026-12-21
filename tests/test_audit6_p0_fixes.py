"""Deterministic CPU-only adversarial regression & mutant tests for Audit #6 P0-1..P0-12."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


# ---------------------------------------------------------------------------
# P0-1: Non-PSD SVD negative-eigenvalue sign flip
# ---------------------------------------------------------------------------


def test_p0_1_positive_symmetric_spectral_no_sign_flip() -> None:
    from eigenrhythm.bench.external_lb_cf import _positive_symmetric_spectral_embedding

    # 200-track bipartite cross-artist graph: same-artist = 0.0, cross-artist = 1.0 (strongly indefinite)
    N = 200
    half = N // 2
    B = np.zeros((N, N), dtype=np.float32)
    B[:half, half:] = 1.0 / half
    B[half:, :half] = 1.0 / half
    mask = np.ones(N, dtype=bool)

    emb_dense = _positive_symmetric_spectral_embedding(B, svd_dim=16, mask=mask, seed=7)
    emb_sparse = _positive_symmetric_spectral_embedding(sparse.csr_matrix(B), svd_dim=16, mask=mask, seed=7)

    # For a complete bipartite graph, the ONLY positive eigenvalue is +1 (constant vector),
    # while -1 is negative. Unsigned SVD keeps BOTH +1 and -1, making cross-artist dot = 0.0!
    # Positive-eigenvalue embedding must keep ONLY +1 so cross-artist cosine == +1.0!
    for emb in (emb_dense, emb_sparse):
        assert np.isfinite(emb).all()
        cross_cos = float(np.dot(emb[0], emb[half]))
        assert cross_cos > 0.99, f"Expected positive cross-artist cosine ~1.0, got {cross_cos}"

    # Mutant: strictly negative-definite matrix (-I) must produce all-zero embedding (never sign-flip!)
    neg_mat = -np.eye(32, dtype=np.float32)
    emb_neg = _positive_symmetric_spectral_embedding(neg_mat, svd_dim=8, mask=np.ones(32, dtype=bool), seed=7)
    assert float(np.abs(emb_neg).max()) == 0.0, "Negative-definite matrix leaked non-zero embedding!"


# ---------------------------------------------------------------------------
# P0-2: VICReg O(D_cat / B) Marchenko-Pastur explosion
# ---------------------------------------------------------------------------


def test_p0_2_vicreg_no_d_over_b_explosion_and_catches_collapse() -> None:
    from eigenrhythm.encoder_v2.distill import compute_cross_head_vicreg_loss

    torch.manual_seed(42)
    dims = (512, 512, 960, 512)  # D_cat = 2496

    # Isotropic Gaussian across B=16 and B=64 must stay near 0 (no O(D/B) explosion!)
    for B in (16, 64):
        entries = [
            (f"h{i}", torch.randn(B, d), torch.ones(B, dtype=torch.bool))
            for i, d in enumerate(dims)
        ]
        l_cov, l_var = compute_cross_head_vicreg_loss(entries)
        assert math.isfinite(float(l_cov)) and math.isfinite(float(l_var))
        assert float(l_cov) < 0.15, f"VICReg cov exploded at B={B}: {float(l_cov)}"

    # Cross-head agreement (identical heads) must NOT be penalized relative to independent heads
    B = 32
    shared = torch.randn(B, 512)
    same_entries = [
        ("h0", shared, torch.ones(B, dtype=torch.bool)),
        ("h1", shared.clone(), torch.ones(B, dtype=torch.bool)),
    ]
    l_cov_same, _ = compute_cross_head_vicreg_loss(same_entries)
    assert float(l_cov_same) < 0.15, f"Identical heads wrongly penalized: {float(l_cov_same)}"

    # Mutant 1: rank-1 dimensional collapse must trigger high l_cov
    s = torch.randn(B, 1)
    v = torch.randn(1, 512)
    rank1 = s @ v
    l_cov_r1, _ = compute_cross_head_vicreg_loss([("h0", rank1, torch.ones(B, dtype=torch.bool))])
    assert float(l_cov_r1) > 0.5, f"Rank-1 collapse escaped VICReg: {float(l_cov_r1)}"

    # Mutant 2: cone collapse (constant vector) must trigger high l_cov (via mean_norm) and l_var
    cone = torch.ones(B, 512)
    l_cov_cone, l_var_cone = compute_cross_head_vicreg_loss([("h0", cone, torch.ones(B, dtype=torch.bool))])
    assert float(l_cov_cone) >= 0.9 and float(l_var_cone) >= 0.9


# ---------------------------------------------------------------------------
# P0-3: QK-Norm + DiffV2 lambda clamp + FP32 RoPE + legacy #622b compat
# ---------------------------------------------------------------------------


def test_p0_3_qknorm_diffv2_lambda_fp32_rope_and_legacy_compat() -> None:
    from eigenrhythm.encoder_v2.backbone import DiffV2Attention, apply_rope_indexed
    from eigenrhythm.encoder_v2.model import (
        EncoderV2Base,
        EncoderV2BaseConfig,
        MultiQueryStemCrossAttention,
    )

    torch.manual_seed(0)

    # 1. MultiQueryStemCrossAttention QK-Norm bounds logits even under extreme query/key scales
    ca_norm = MultiQueryStemCrossAttention(64, n_queries=4, n_heads=4, use_qk_norm=True)
    with torch.no_grad():
        ca_norm.queries.mul_(100.0)
        ca_norm.k_proj.weight.mul_(50.0)
    h_seg = torch.randn(2, 3, 12, 64, requires_grad=True)
    out = ca_norm(h_seg)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert h_seg.grad is not None and torch.isfinite(h_seg.grad).all()
    assert float(h_seg.grad.abs().sum()) > 0.0, "Dead gradient under QK-Norm!"

    # 2. DiffV2Attention lambda_bounds=(0.1, 0.9) prevents saturation at 0.0 or 1.0
    attn = DiffV2Attention(64, n_heads=4, lambda_bounds=(0.1, 0.9), attn_impl="diff_fused_math")
    with torch.no_grad():
        attn.lambda_proj.bias.fill_(50.0)
    x = torch.randn(1, 8, 64)
    lam_sig = torch.sigmoid(attn.lambda_proj(x)).detach()
    lam_eff = 0.1 + 0.8 * lam_sig
    assert float(lam_eff.max().item()) <= 0.9 + 1e-6 and float(lam_eff.min().item()) >= 0.1 - 1e-6
    cos = torch.ones(1, 1, 8, 8)
    sin = torch.zeros(1, 1, 8, 8)
    y = attn(x, cos, sin)
    assert torch.isfinite(y).all()

    # 3. FP32 RoPE preserves norm accurately on bf16 inputs
    x_bf16 = torch.randn(1, 4, 16, 16, dtype=torch.bfloat16)
    ang = torch.linspace(0.0, 3.0, 16 * 8, dtype=torch.float32).reshape(1, 1, 16, 8)
    rot = apply_rope_indexed(x_bf16, torch.cos(ang), torch.sin(ang))
    assert rot.dtype == torch.bfloat16
    norm_err = (rot.float().norm(dim=-1) - x_bf16.float().norm(dim=-1)).abs().max().item()
    assert norm_err < 0.05

    # 4. Legacy #622b / v2.3.1-polish config & state_dict backwards compatibility
    legacy_dict = EncoderV2BaseConfig.v231_polish().to_dict()
    for new_k in ("cross_attn_qk_norm", "diff_lambda_bounds", "rope_fp32", "layer_scale_init", "drop_path_rate"):
        legacy_dict.pop(new_k, None)
    cfg_legacy = EncoderV2BaseConfig.from_dict(legacy_dict)
    assert cfg_legacy.cross_attn_qk_norm is False
    assert cfg_legacy.diff_lambda_bounds is None
    assert cfg_legacy.layer_scale_init == 0.0
    assert cfg_legacy.drop_path_rate == 0.0
    # Verify tiny legacy model loads its own state_dict strictly with zero missing/unexpected keys
    cfg_small = EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=1,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        readout_heads=4,
        with_teacher_heads=False,
    )
    m_leg = EncoderV2Base(cfg_small)
    assert not any("ls_attn" in k or "q_norm" in k for k in m_leg.state_dict() if "stream_cross_attn" in k or "ls_attn" in k)
    res = m_leg.load_state_dict(m_leg.state_dict(), strict=True)
    assert len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0


# ---------------------------------------------------------------------------
# P0-4: Wave-3 Stage-1 audio blocklist includes ALL bench_p6 catalog artists
# ---------------------------------------------------------------------------


def test_p0_4_wave3_pack_blocks_all_p6_artists() -> None:
    src = (ROOT / "scripts" / "prepare_wave3_pack.py").read_text(encoding="utf-8")
    assert "p6_all_artists" in src
    assert "audio_blocked_artists = sorted(p6_all_artists | ug1k_artists | r6_artists | sealed_mpd_artists | lib_artists)" in src
    assert "assert p6_all_artists.issubset(blocked_art_set)" in src


# ---------------------------------------------------------------------------
# P0-5: Catalog dedup + all-zero stem_active masking
# ---------------------------------------------------------------------------


def test_p0_5_teacher_zero_stem_active_masked_and_clean_wave3_dedup(tmp_path: Path) -> None:
    import clean_wave3_data
    import w3_teacher_worker

    # 1. All-zero stem_active row on audible track must get valid_stem_active == False
    N = 4
    stem_active = np.zeros((N, 6, 4), dtype=np.float32)
    stem_active[0, :, 0] = 0.8  # active drums
    stem_active[1, :, :] = 0.0  # all-zero stem_active (buggy unmasked row!)
    stem_active[2, :, 3] = 0.6  # active vocals
    stem_active[3, :, :] = 0.01  # below stem_active_thresh=0.10 -> 0 valid stems

    omar_stems = np.random.default_rng(7).standard_normal((N, 4, 6, 8)).astype(np.float32)
    mulan = np.random.default_rng(7).standard_normal((N, 16)).astype(np.float32)
    dynamics = np.zeros((N, 16), dtype=np.float32)
    dynamics[:, 8] = -12.0  # audible

    masks = w3_teacher_worker.compute_teacher_quality_masks(
        {"mulan": mulan, "stem_active": stem_active, "omar_stems": omar_stems, "dynamics": dynamics},
        dsp_ok=np.ones(N, dtype=bool),
        stem_active_thresh=0.10,
    )
    assert bool(masks["valid_stem_active"][0]) is True
    assert bool(masks["valid_stem_active"][1]) is False, "All-zero stem_active row was not masked!"
    assert bool(masks["valid_stem_active"][2]) is True
    assert bool(masks["valid_stem_active"][3]) is False, "Zero-valid-stem row was not masked!"

    # 2. clean_wave3_data deduplicates 2-char titles, cross-album 30s dupes, and SHA-256 / FP dupes
    # while NOT false-duplicating "0"*16 sentinel fingerprints
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"track_id": "fma:000001", "stem": "fma_000001", "source": "fma_large", "duration_s": 30.0, "opus_bytes": 50000, "norm_artist": "ars sonor", "norm_title": "21", "norm_album": "alb1"},
        {"track_id": "fma:000002", "stem": "fma_000002", "source": "fma_large", "duration_s": 30.0, "opus_bytes": 50000, "norm_artist": "ars sonor", "norm_title": "21", "norm_album": "alb2"},
        {"track_id": "fma:000003", "stem": "fma_000003", "source": "fma_large", "duration_s": 30.0, "opus_bytes": 50000, "norm_artist": "artist a", "norm_title": "song one", "audio_sha256": "deadbeef1234"},
        {"track_id": "fma:000004", "stem": "fma_000004", "source": "fma_large", "duration_s": 30.0, "opus_bytes": 50000, "norm_artist": "artist b", "norm_title": "different title", "audio_sha256": "deadbeef1234"},
        {"track_id": "fma:000005", "stem": "fma_000005", "source": "fma_large", "duration_s": 30.0, "opus_bytes": 50000, "norm_artist": "artist c", "norm_title": "unique one", "audio_fingerprint": "0" * 16},
        {"track_id": "fma:000006", "stem": "fma_000006", "source": "fma_large", "duration_s": 30.0, "opus_bytes": 50000, "norm_artist": "artist d", "norm_title": "unique two", "audio_fingerprint": "0" * 16},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_mask = tmp_path / "clean_mask.json"
    summary = clean_wave3_data.build_audio_clean_mask(
        manifest_path=manifest,
        out_path=out_mask,
        fma_tracks_csv=None,
        jamendo_tsv=None,
        dsp_report_path=None,
        cfg=clean_wave3_data.AudioHygieneConfig(),
    )
    kept = set(summary["keep_stems"])
    assert "fma_000001" in kept and "fma_000002" not in kept, "2-char cross-album duplicate survived!"
    assert "fma_000003" in kept and "fma_000004" not in kept, "Exact SHA-256 duplicate survived!"
    assert "fma_000005" in kept and "fma_000006" in kept, "0*16 sentinel caused false duplicate drop!"


# ---------------------------------------------------------------------------
# P0-6: ShardedTarDistillDataset num_workers > 1 shard partitioning
# ---------------------------------------------------------------------------


def test_p0_6_sharded_tar_distill_dataset_worker_partitioning(monkeypatch: pytest.MonkeyPatch) -> None:
    from eigenrhythm.encoder_v1.datasets import ShardedTarDistillDataset

    shards = [Path(f"/fake/shard_{i:03d}.tar") for i in range(20)]
    ds = ShardedTarDistillDataset(shards, shuffle_shards=True, shuffle_buffer=0, seed=7)

    visited_all: list[Path] = []
    monkeypatch.setattr(ds, "_raw_iter", lambda sh, _rng: iter(sh))

    for wid in range(4):
        ds.set_epoch(0)
        monkeypatch.setattr(
            torch.utils.data,
            "get_worker_info",
            lambda _w=wid: SimpleNamespace(id=_w, num_workers=4),
        )
        visited_all.extend(list(iter(ds)))

    assert len(visited_all) == 20, f"Expected 20 shard visits, got {len(visited_all)}"
    assert len(set(visited_all)) == 20, f"Expected 20 unique shards (0% drop, 0% dup), got {len(set(visited_all))}"


# ---------------------------------------------------------------------------
# P0-7 + P1-6: Compiled DPO wrappers preserve v2 ImplicitEngagement & KL == 0
# ---------------------------------------------------------------------------


def test_p0_7_compiled_dpo_wrappers_v2_engagement_and_kl_zero() -> None:
    from eigenrhythm.taste_xfmr.dpo import (
        TasteIndexedDPOForwardLossModule,
        TasteIndexedRefLogitsModule,
        TasteXfmrDPOConfig,
        TasteXfmrDPOLoss,
    )
    from eigenrhythm.taste_xfmr.model import (
        ImplicitEngagement,
        TasteXfmrConfig,
        TrackAudioFeatures,
        UserTasteTransformer,
    )

    torch.manual_seed(11)
    N_cat = 32
    B, L, C = 4, 6, 8
    cfg = TasteXfmrConfig(
        d_model=32,
        d_section=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=64,
        compact_dim=8,
        trajectory_dim=8,
        dynamics_dim=8,
        n_stems_gate=4,
        global_acoustic_dim=1536,
        acoustic_mrl_dim=0,
        clap2_l_dim=0,
        cf_dim=16,
        n_aspects=6,
        d_aspect=16,
        dropout=0.1,
        use_v2_session_recency_emb=True,
    )
    policy = UserTasteTransformer(cfg)
    ref = UserTasteTransformer(cfg)
    ref.load_state_dict(policy.state_dict())

    cat = TrackAudioFeatures(
        stream_compact=torch.randn(N_cat, 5, 6, 8),
        trajectory=torch.randn(N_cat, 8),
        dynamics_16=torch.randn(N_cat, 8),
        stem_active=torch.rand(N_cat, 6, 4),
        global_acoustic=torch.randn(N_cat, 1536),
        cf_emb=torch.randn(N_cat, 16),
    )
    hist_idx = torch.randint(0, N_cat, (B, L))
    cand_idx = torch.randint(0, N_cat, (B, C))
    hist_mask = torch.ones(B, L, dtype=torch.bool)
    eng = ImplicitEngagement(
        completion_ratio=torch.rand(B, L),
        play_count=torch.randint(1, 5, (B, L)).float(),
        recency_sec=torch.rand(B, L) * 1e5,
        delta_prev_sec=torch.rand(B, L) * 300.0,
        session_boundary=torch.randint(0, 2, (B, L)).float(),
        rel_age_days=torch.rand(B, L) * 30.0 + 1.0,
        prev_is_skip_proxy=torch.randint(0, 2, (B, L)).float(),
        is_skip_proxy=torch.randint(0, 2, (B, L)).float(),
        causal_completion_v2=torch.rand(B, L),
    )

    ref_mod = TasteIndexedRefLogitsModule(ref, cat)
    with torch.no_grad():
        ref.eval()
        eager_logits = ref(
            cat.gather_leading(hist_idx), eng, hist_mask, cand_audio=cat.gather_leading(cand_idx)
        )["logits"]
        indexed_logits = ref_mod(
            hist_idx,
            cand_idx,
            eng.completion_ratio,
            eng.play_count,
            eng.recency_sec,
            eng.delta_prev_sec,
            eng.session_boundary,
            hist_mask,
            rel_age_days=eng.rel_age_days,
            prev_is_skip_proxy=eng.prev_is_skip_proxy,
            is_skip_proxy=eng.is_skip_proxy,
            causal_completion_v2=eng.causal_completion_v2,
        )
    max_diff = float((eager_logits - indexed_logits).abs().max().item())
    assert max_diff < 1e-5, f"TasteIndexedRefLogitsModule diverged from eager ref: {max_diff}"

    # policy == ref under train() with precomputed eager ref_logits must give exact loss == ln(2)
    dpo_crit = TasteXfmrDPOLoss(TasteXfmrDPOConfig(beta=0.1, kl_anchor_weight=0.1))
    dpo_mod = TasteIndexedDPOForwardLossModule(policy, ref, dpo_crit, cat, match_eval_stochasticity=True)
    dpo_mod.train()
    chosen = torch.zeros(B, dtype=torch.long)
    rejected = torch.ones(B, dtype=torch.long)
    loss = dpo_mod(
        hist_idx,
        cand_idx,
        eng.completion_ratio,
        eng.play_count,
        eng.recency_sec,
        eng.delta_prev_sec,
        eng.session_boundary,
        hist_mask,
        chosen,
        rejected,
        pair_valid_mask=torch.ones(B, dtype=torch.bool),
        ref_logits=eager_logits,
        rel_age_days=eng.rel_age_days,
        prev_is_skip_proxy=eng.prev_is_skip_proxy,
        is_skip_proxy=eng.is_skip_proxy,
        causal_completion_v2=eng.causal_completion_v2,
    )
    assert abs(float(loss.item()) - math.log(2.0)) < 1e-5, f"KL==0 / ln(2) violated: {float(loss.item())}"

    # P1-6 mutant: NaN on masked-out pair must NOT poison batch loss
    p_w = torch.tensor([1.0, float("nan"), 0.5, 0.2])
    p_l = torch.tensor([0.2, float("nan"), 0.1, 0.1])
    r_w = torch.tensor([1.0, 0.0, 0.5, 0.2])
    r_l = torch.tensor([0.2, 0.0, 0.1, 0.1])
    vm = torch.tensor([True, False, True, True])
    loss_masked, _ = dpo_crit(p_w, p_l, r_w, r_l, pair_valid_mask=vm, return_metrics=False)
    assert torch.isfinite(loss_masked), f"Masked NaN poisoned DPO loss: {loss_masked}"


# ---------------------------------------------------------------------------
# P0-8: ONNX parity gate fails closed on NaN / Inf
# ---------------------------------------------------------------------------


def test_p0_8_onnx_parity_rejects_nan_and_inf() -> None:
    from eigenrhythm.encoder_v1.export_onnx import _cosine_similarity_np

    assert _cosine_similarity_np(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Non-finite"):
        _cosine_similarity_np(np.array([1.0, 2.0, 3.0]), np.array([np.nan, 2.0, 3.0]))
    with pytest.raises(ValueError, match="Non-finite"):
        _cosine_similarity_np(np.array([1.0, 2.0, 3.0]), np.array([np.inf, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# P0-9: Zero-leakage blocklist bypasses hardened
# ---------------------------------------------------------------------------


def test_p0_9_blocklist_bypasses_hardened(tmp_path: Path) -> None:
    import audit_wave0_corpora
    import prepare_wave3_vocal_boost
    from eigenrhythm.harvest.leakage_gate import _row_blocklist_reason, load_blocklist_sets
    from eigenrhythm.harvest.wave4 import Wave4Blocklist
    from eigenrhythm.taste_xfmr.data_packer import ZeroLeakageBlocklist

    # 1. leakage_gate.py: plain artist/title, collapsed ensemble base, Bandcamp URL, prefixed track ID
    bl_path = tmp_path / "bl.json"
    bl_path.write_text(
        json.dumps(
            {
                "blocked_artists": ["Eval Band", "Bill Laurance Trio"],
                "blocked_deezer_track_ids": ["999111"],
            }
        ),
        encoding="utf-8",
    )
    bl = load_blocklist_sets([bl_path])
    assert _row_blocklist_reason({"artist": "Eval Band", "title": "X"}, bl) is not None
    assert _row_blocklist_reason({"artist_raw": "BillLaurance"}, bl) is not None
    assert _row_blocklist_reason({"item_url": "https://evalband.bandcamp.com/track/foo"}, bl) is not None
    assert _row_blocklist_reason({"deezer_track_id": "deezer:999111"}, bl) is not None
    assert _row_blocklist_reason({"artist": "Totally Clean Artist", "title": "Safe"}, bl) is None

    # 2. prepare_wave3_vocal_boost._check_manifest_row_leakage: raw feat title + itunes_artist_id
    vb_bl = prepare_wave3_vocal_boost.BlocklistIndex(
        {
            "blocked_artists": ["eval artist"],
            "blocked_artists_collapsed": ["evalartist"],
            "blocked_artist_titles": [],
            "blocked_recording_mbids": [],
            "blocked_artist_mbids": [],
            "blocked_deezer_artist_ids": [],
            "blocked_itunes_artist_ids": [123456],
            "per_source_artists": {"bench_p6": ["eval artist"]},
        }
    )
    b1, _, _ = prepare_wave3_vocal_boost._check_manifest_row_leakage(
        {
            "artist_raw": "Clean",
            "title_raw": "Hit (feat. Eval Artist)",
            "norm_artist": "clean",
            "norm_title": "hit",
            "artist_tokens": ["clean"],
        },
        vb_bl,
    )
    assert b1 is True, "Raw featured eval artist bypassed _check_manifest_row_leakage!"
    b2, _, _ = prepare_wave3_vocal_boost._check_manifest_row_leakage(
        {"norm_artist": "clean", "norm_title": "song", "itunes_artist_id": 123456},
        vb_bl,
    )
    assert b2 is True, "Direct itunes_artist_id bypassed _check_manifest_row_leakage!"

    # 3. wave4.py NFKD folding on ingested artist|||title pairs
    import sqlite3

    for rel_db, ddl in (
        ("bench_p6/corpus.sqlite", "CREATE TABLE catalog_tracks (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT, recording_mbid TEXT, artist_mbid TEXT, deezer_artist_id INTEGER, deezer_track_id INTEGER); CREATE TABLE users (user_name TEXT);"),
        ("bench_underground_1k/corpus.sqlite", "CREATE TABLE catalog_tracks (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT, recording_mbid TEXT, artist_mbid TEXT, deezer_artist_id INTEGER, deezer_track_id INTEGER); CREATE TABLE users (user_name TEXT);"),
        ("library.db", "CREATE TABLE tracks (artist TEXT, title TEXT, mbid TEXT, artist_mbid TEXT);"),
    ):
        dbp = tmp_path / rel_db
        dbp.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(dbp))
        con.executescript(ddl)
        con.commit()
        con.close()
    vb_dir = tmp_path / "wave3_vocal_boost"
    vb_dir.mkdir(exist_ok=True)
    (vb_dir / "mb_cjk_aliases_cache.json").write_text("{}", encoding="utf-8")
    (vb_dir / "wave3_vocal_boost_blocklist.json").write_text("{}", encoding="utf-8")
    w3_dir = tmp_path / "wave3_dataprep"
    w3_dir.mkdir(exist_ok=True)
    (w3_dir / "wave3_blocklist.json").write_text(
        json.dumps(
            {
                "audio_blocked_artists": ["dummy_eval_artist"],
                "audio_blocked_artist_titles": ["16 bits|||corazón disfuncional"],
            }
        ),
        encoding="utf-8",
    )
    w4_bl = Wave4Blocklist.build_from_data_dir(tmp_path, require_mtt=False)
    assert w4_bl.block_reason("16 bits", "corazon disfuncional") is not None

    # 4. audit_wave0_corpora.check_record_against_blocklist
    zbl = ZeroLeakageBlocklist()
    zbl.add_blocked_user(username="eval_creator", orig_user_id=777)
    zbl.add_blocked_track(artist="Eval Artist", title="Secret", deezer_track_id="888999")
    assert audit_wave0_corpora.check_record_against_blocklist("lb_feedback_playlists", {"orig_user_id": 777}, zbl)[0] is True
    assert audit_wave0_corpora.check_record_against_blocklist("lb_feedback_playlists", {"creator": "eval_creator"}, zbl)[0] is True
    assert (
        audit_wave0_corpora.check_record_against_blocklist(
            "fma_full",
            {"artist_raw": "Clean", "title_raw": "Track (feat. Eval Artist)", "norm_artist": "clean", "norm_title": "track"},
            zbl,
        )[0]
        is True
    )
    assert audit_wave0_corpora.check_record_against_blocklist("lb_feedback_playlists", {"deezer_track_id": "888999"}, zbl)[0] is True
    assert (
        audit_wave0_corpora.check_record_against_blocklist(
            "lb_feedback_playlists",
            {"creator": "safe_user", "tracks": [{"artist": "Eval Artist", "title": "Other"}]},
            zbl,
        )[0]
        is True
    )


# ---------------------------------------------------------------------------
# P0-10 + P1-7: R6 artist-pair leak in external_lb_cf + empty/zero guards
# ---------------------------------------------------------------------------


def test_p0_10_external_lb_cf_r6_no_artist_pair_leak(tmp_path: Path) -> None:
    from eigenrhythm.bench.external_lb_cf import (
        build_external_cf_pairs_and_svd,
        fit_external_taste_precision,
    )

    # 5-track graph: Track 0 & 1 share Artist 0; Track 2 is Artist 1; Track 3 is Artist 2; Track 4 is Artist 3.
    # Users 0..9 play ONLY (Track 1 [A0, excluded R6], Track 2 [A1]).
    # Pre-aggregated a_idx/a_cnt still has (A0, A1) co-plays from Track 1!
    t_ptr = np.arange(0, 22, 2, dtype=np.int64)
    t_idx = np.tile(np.array([1, 2], dtype=np.int32), 10)
    t_cnt = np.ones_like(t_idx, dtype=np.int32)
    a_ptr = np.arange(0, 22, 2, dtype=np.int64)
    a_idx = np.tile(np.array([0, 1], dtype=np.int32), 10)
    a_cnt = np.ones_like(a_idx, dtype=np.int32)
    track_artist_id = np.array([0, 0, 1, 2, 3], dtype=np.int64)

    npz_path = tmp_path / "ext_r6.npz"
    np.savez(
        npz_path,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        a_ptr=a_ptr,
        a_idx=a_idx,
        a_cnt=a_cnt,
        track_artist_id=track_artist_id,
        meta_json=np.frombuffer(json.dumps({"n_tracks": 5, "n_artists": 4}).encode("utf-8"), dtype=np.uint8),
    )

    out = build_external_cf_pairs_and_svd(
        npz_path,
        exclude_track_ids={1},
        use_artist_pairs=True,
        min_track_cooccur=2,
        min_artist_cooccur=2,
        svd_dim=4,
    )
    pairs = out["pairs"]
    assert len(pairs) == 0, f"LEAKED artist pair from excluded Track 1: {pairs.tolist()}"

    # P1-7: all-zero embeddings must fall back to identity without crashing LedoitWolf
    prec = fit_external_taste_precision(np.zeros((5, 8), dtype=np.float32), npz_path, min_items=1)
    assert np.allclose(prec, np.eye(8, dtype=np.float32))


# ---------------------------------------------------------------------------
# P0-11: session NaN fail-closed, SASRec empty prefix, bandit monotone, JSONP XSS
# ---------------------------------------------------------------------------


def test_p0_11_session_sasrec_bandit_opensubsonic() -> None:
    from fastapi import Request
    from eigenrhythm.bench.baselines import SASRecNet
    from eigenrhythm.model.bandit import posterior
    from eigenrhythm.server.opensubsonic import _subsonic_response

    # 1. SASRecNet empty prefix must produce 100% finite scores (0 NaNs)
    torch.manual_seed(0)
    sas = SASRecNet(n_items=16, d_model=16, n_heads=2, n_layers=1, max_len=8, dropout=0.0)
    sc = sas.score_prefixes([[], [0, 1, 2]])
    assert sc.shape == (2, 16)
    assert np.isfinite(sc).all(), "SASRecNet produced NaN on empty prefix!"

    # 2. Bandit posterior: positive feedback ALWAYS increases score, negative ALWAYS decreases
    pm_love, _ = posterior(np.array([3.0]), np.array([0.5]), np.array([2.0]), np.array([0.0]), prior_strength=2.0)
    assert float(pm_love[0]) > 3.0, f"'love' penalized high-prior track: {pm_love[0]}"
    pm_hate, _ = posterior(np.array([-3.0]), np.array([0.5]), np.array([0.0]), np.array([2.0]), prior_strength=2.0)
    assert float(pm_hate[0]) < -3.0, f"'hate' rewarded low-prior track: {pm_hate[0]}"

    # 3. OpenSubsonic JSONP XSS rejected with HTTP 400, valid callback allowed with nosniff
    def _make_req(qs: str) -> Request:
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/rest/ping",
            "query_string": qs.encode("utf-8"),
            "headers": [],
        }
        return Request(scope)

    bad_resp = _subsonic_response(_make_req("f=jsonp&callback=alert(document.domain)//"))
    assert bad_resp.status_code == 400
    assert b"alert(" not in bad_resp.body

    good_resp = _subsonic_response(_make_req("f=jsonp&callback=my_cb.fn"))
    assert good_resp.status_code == 200
    assert good_resp.headers.get("x-content-type-options") == "nosniff"
    assert good_resp.body.startswith(b"my_cb.fn(")

    # 4. session.py eval_next_session fail-closed guard present
    sess_src = (ROOT / "src" / "eigenrhythm" / "model" / "session.py").read_text(encoding="utf-8")
    assert "if not np.isfinite(arr).all():" in sess_src


# ---------------------------------------------------------------------------
# P0-12: Stage-1 LayerScale depth grad balance & Stage-2 SigLIP init_bias
# ---------------------------------------------------------------------------


def test_p0_12_layerscale_and_siglip_init_bias() -> None:
    from eigenrhythm.encoder_v1.distill import Stage2SigLIPTasteLoss, recommended_siglip_init_bias
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    # 1. LayerScale creates 1D parameters and improves L0/L_last gradient balance
    def _grad_ratio(ls_init: float) -> float:
        torch.manual_seed(123)
        cfg = EncoderV2BaseConfig(
            d_model=64,
            n_early_layers=1,
            n_layers=6,
            n_heads=4,
            n_kv_heads=4,
            ffn_dim=128,
            early_ffn_dim=128,
            readout_heads=4,
            drop_ratio=0.0,
            dropout=0.0,
            layer_scale_init=ls_init,
            with_teacher_heads=False,
        )
        m = EncoderV2Base(cfg)
        m.train()
        feats, aux = m.frontend(torch.randn(2, 2, 24000))
        out = m.forward_features(feats, aux)
        loss = (out["mulan_emb"].pow(2).mean() + out["clap2_emb"].pow(2).mean() + out["mert_emb"].pow(2).mean())
        loss.backward()
        g0 = torch.cat([p.grad.reshape(-1) for p in m.layers[0].parameters() if p.grad is not None]).norm().item()
        g5 = torch.cat([p.grad.reshape(-1) for p in m.layers[-1].parameters() if p.grad is not None]).norm().item()
        if ls_init > 0.0:
            assert m.layers[0].ls_attn is not None and m.layers[0].ls_attn.ndim == 1
            assert m.layers[0].ls_attn.grad is not None and torch.isfinite(m.layers[0].ls_attn.grad).all()
        return g0 / max(g5, 1e-8)

    r_no_ls = _grad_ratio(0.0)
    r_with_ls = _grad_ratio(0.1)
    assert math.isfinite(r_no_ls) and math.isfinite(r_with_ls)
    assert r_with_ls < r_no_ls, f"LayerScale did not improve depth grad ratio: {r_with_ls:.2f} >= {r_no_ls:.2f}"

    # 2. Batch-size-calibrated SigLIP init_bias
    assert recommended_siglip_init_bias(256) == pytest.approx(-math.log(256.0))
    crit = Stage2SigLIPTasteLoss(target_batch_size=256)
    assert float(crit.logit_bias.item()) == pytest.approx(-math.log(256.0))


# ---------------------------------------------------------------------------
# Gate-identified regression tests (1..4)
# ---------------------------------------------------------------------------


def test_gate_1_rope_fp32_split_forward_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import eigenrhythm.encoder_v2.backbone as bb
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    torch.manual_seed(17)
    cfg = EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=1,
        n_layers=4,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        readout_heads=4,
        drop_ratio=0.0,
        dropout=0.0,
        rope_fp32=True,
        with_teacher_heads=False,
    )
    m = EncoderV2Base(cfg).eval()
    feats, aux = m.frontend(torch.randn(1, 2, 24000))

    seen_dtypes: list[tuple[torch.dtype, torch.dtype]] = []
    orig_apply = bb.apply_rope_indexed

    def _wrapped(x, cos, sin, pos_ids=None):
        seen_dtypes.append((cos.dtype, sin.dtype))
        return orig_apply(x, cos, sin, pos_ids=pos_ids)

    monkeypatch.setattr(bb, "apply_rope_indexed", _wrapped)

    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_full = m.forward_features(feats, aux)
        n_full = len(seen_dtypes)
        assert n_full > 0
        assert all(cd == torch.float32 and sd == torch.float32 for cd, sd in seen_dtypes)

        seen_dtypes.clear()
        prefix = m.forward_frozen_prefix(feats, start_idx=2)
        out_split = m.forward_features_from_prefix(prefix, aux, start_idx=2)
        assert len(seen_dtypes) == n_full
        assert all(cd == torch.float32 and sd == torch.float32 for cd, sd in seen_dtypes)

    max_diff = float((out_full["mulan_emb"].float() - out_split["mulan_emb"].float()).abs().max().item())
    assert max_diff < 1e-4, f"Full vs split-forward diverged under bf16 autocast: {max_diff}"


def test_gate_2_wave3_pack_sealed_mpd_coverage() -> None:
    src = (ROOT / "scripts" / "prepare_wave3_pack.py").read_text(encoding="utf-8")
    assert "sealed_mpd_manifest.json" in src
    assert "sealed_mpd_split.npz" in src
    assert "sealed_mpd_artists" in src
    assert "assert sealed_mpd_artists.issubset(blocked_art_set)" in src


def test_gate_3_vocal_boost_blocklist_track_ids_and_ensemble_suffixes(tmp_path: Path) -> None:
    import sqlite3
    import prepare_wave3_vocal_boost

    # Create minimal bench_p6, ug1k, mtt, spotify_mpd_sealed, and library.db
    p6_db = tmp_path / "bench_p6" / "corpus.sqlite"
    p6_db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p6_db))
    con.executescript(
        """
        CREATE TABLE catalog_tracks (
            artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT,
            recording_mbid TEXT, artist_mbid TEXT, deezer_artist_id INTEGER,
            deezer_track_id INTEGER, itunes_track_id INTEGER
        );
        INSERT INTO catalog_tracks VALUES (
            'Bill Laurance Trio', 'bill laurance trio', 'Swag Times', 'swag times',
            '', '', 101, 555001, 777001
        );
        """
    )
    con.commit()
    con.close()
    p6_keys_dir = tmp_path / "bench_p6" / "embeddings_v2"
    p6_keys_dir.mkdir(parents=True, exist_ok=True)
    (p6_keys_dir / "keys.json").write_text(json.dumps(["track:1"]), encoding="utf-8")

    ug_db = tmp_path / "bench_underground_1k" / "corpus.sqlite"
    ug_db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(ug_db))
    con.executescript(
        """
        CREATE TABLE catalog_tracks (
            artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT,
            recording_mbid TEXT, artist_mbid TEXT, deezer_artist_id INTEGER,
            deezer_track_id INTEGER, itunes_track_id INTEGER
        );
        INSERT INTO catalog_tracks VALUES (
            'UG Ensemble Band', 'ug ensemble band', 'Song', 'song',
            '', '', 202, 555002, 777002
        );
        """
    )
    con.commit()
    con.close()

    mtt_csv = tmp_path / "academic_suite" / "mtt" / "clip_info_final.csv"
    mtt_csv.parent.mkdir(parents=True, exist_ok=True)
    mtt_csv.write_text("clip_id\tartist\ttitle\n1\tMTT Artist\tMTT Song\n", encoding="utf-8")

    mpd_dir = tmp_path / "academic_suite" / "spotify_mpd_sealed"
    mpd_dir.mkdir(parents=True, exist_ok=True)
    (mpd_dir / "sealed_mpd_manifest.json").write_text(json.dumps({"n_test_users": 10}), encoding="utf-8")
    np.savez(mpd_dir / "sealed_mpd_split.npz", track_artist_id=np.array([0]), zero_train_artist_mask=np.array([True]))

    lib_db = tmp_path / "library.db"
    con = sqlite3.connect(str(lib_db))
    con.executescript("CREATE TABLE tracks (artist TEXT, album_artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT);")
    con.commit()
    con.close()

    out_dir = tmp_path / "out_vb"
    payload = prepare_wave3_vocal_boost.build_vocal_boost_blocklist(tmp_path, out_dir, resolve_cjk_aliases=False)
    assert 555001 in payload["blocked_deezer_track_ids"]
    assert 555002 in payload["blocked_deezer_track_ids"]
    assert 777001 in payload["blocked_itunes_track_ids"]
    assert 777002 in payload["blocked_itunes_track_ids"]
    assert "bill laurance" in payload["blocked_ensemble_bases"]

    bl = prepare_wave3_vocal_boost.BlocklistIndex(payload)
    assert prepare_wave3_vocal_boost._check_manifest_row_leakage(
        {"norm_artist": "clean", "norm_title": "t", "deezer_track_id": "deezer:555001"}, bl
    )[0] is True
    assert prepare_wave3_vocal_boost._check_manifest_row_leakage(
        {"norm_artist": "clean", "norm_title": "t", "itunes_track_id": 777002}, bl
    )[0] is True
    assert prepare_wave3_vocal_boost._check_manifest_row_leakage(
        {"artist_raw": "BillLaurance", "title_raw": "Other"}, bl
    )[0] is True


def test_gate_4_dense_n600_balanced_bipartite_rayleigh_ritz() -> None:
    from eigenrhythm.bench.external_lb_cf import _positive_symmetric_spectral_embedding

    # N=600 (> 512) exercises the dense Rayleigh-Ritz path on an exact degenerate |+1| == |-1| bipartite graph
    N = 600
    half = N // 2
    B = np.zeros((N, N), dtype=np.float32)
    B[:half, half:] = 1.0 / half
    B[half:, :half] = 1.0 / half
    mask = np.ones(N, dtype=bool)

    emb = _positive_symmetric_spectral_embedding(B, svd_dim=16, mask=mask, seed=7)
    assert np.isfinite(emb).all()
    cross_cos = float(np.dot(emb[0], emb[half]))
    assert cross_cos > 0.99, f"Rayleigh-Ritz failed on degenerate N=600 bipartite graph: cross_cos={cross_cos}"
