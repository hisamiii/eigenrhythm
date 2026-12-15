"""Unit and ML-invariant tests for Phase 9 (`#581`) User-Taste Transformer.

Covers:
  - Exact parameter counts (~10M `base`, ~40-50M `large`) and `bf16` stability.
  - Zero item-ID lookup tables & exact cold-start catalog permutation invariance.
  - Strict causal history masking (forward perturbation + backward gradient zero-leakage).
  - Multi-token song-section `MaxSim` monotonicity, best-section localization & non-collapse.
  - Explicit token-level negative skip-veto polarity (`veto <= 0`), exact zero when no skips,
    and monotonic score penalty on skip-matching candidates.
  - End-to-end audio-to-taste fine-tuning hook (`AudioToTasteBridge`, top-N layer unfreezing).
  - Multi-objective `TasteXfmrLoss`, Gate 4 neural health (`< 5%` dead grads), `eval_harness.py`
    disjoint-val calibrated `bits_per_play` / `bits_saved_vs_pop`, and 30s preflight gate.
  - Zero-leakage sequence packer (`ZeroLeakageBlocklist`, causal `next_item` / `next_session`,
    real & tagged synthetic skips, `LFM-2b`/`MPD`/`ListenBrainz` streaming hooks, memmap reader).
  - Colab orchestrator `--dry-run` (0 CU), round-1 L4/T4 rejection, `stop_on_exception=False`,
    and `bash -n` remote launch script syntax safety.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.bench.academic_suite import DISJOINT_MPD_SLICES_100
from eigenrhythm.bench.eval_harness import assert_neural_health
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.taste_xfmr.data_packer import (
    InteractionEvent,
    MemmapSequenceShardReader,
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    assert_chronological_section_contract,
    collapse_artist_text,
    inventory_local_user_datasets,
    iter_lfm2b_tsv,
    iter_listenbrainz_jsonl,
    iter_spotify_mpd_slices,
    iter_wave3_surgical_csr,
    normalize_artist,
    normalize_title,
    pack_user_sequences,
)
from eigenrhythm.taste_xfmr.model import (
    AudioToTasteBridge,
    CrucibleSessionScoringHead,
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    build_heard_section_mask,
    compute_causal_session_geometry,
    configure_end_to_end_finetuning,
)
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    TasteModelEMA,
    TastePreflightConfig,
    TastePreflightError,
    TasteTrainConfig,
    TasteXfmrLoss,
    TasteXfmrRankerPlugin,
    build_cosine_warmup_scheduler,
    build_taste_dataloaders,
    evaluate_taste_xfmr_bits,
    load_taste_checkpoint,
    make_synthetic_taste_batch,
    run_single_train_step,
    run_taste_preflight_gate,
    save_catalog_audio_npz,
    train_taste_xfmr,
)
from scripts.extract_w3_teachers_colab import DEFAULT_SNIPE_GPUS
from scripts.train_taste_xfmr_colab import (
    TasteColabConfig,
    build_remote_taste_launch_script,
    run_taste_train_colab,
)


def _make_random_audio(
    lead_shape: tuple[int, ...],
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> TrackAudioFeatures:
    g = torch.Generator().manual_seed(seed)
    sc = F.normalize(torch.randn(*lead_shape, 5, 6, 256, generator=g), dim=-1).to(dtype)
    traj = (torch.randn(*lead_shape, 6, generator=g) * 0.5).to(dtype)
    dyn = (torch.randn(*lead_shape, 16, generator=g) * 0.5).to(dtype)
    sa = torch.rand(*lead_shape, 6, 4, generator=g).to(dtype)
    return TrackAudioFeatures(stream_compact=sc, trajectory=traj, dynamics_16=dyn, stem_active=sa)


def _make_engagement(
    B: int,
    T: int,
    *,
    completion: torch.Tensor | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> ImplicitEngagement:
    g = torch.Generator().manual_seed(seed)
    comp = (
        completion.to(dtype)
        if completion is not None
        else torch.rand(B, T, generator=g).clamp(0.4, 1.0).to(dtype)
    )
    sess = torch.zeros(B, T, dtype=dtype)
    sess[:, 0] = 1.0
    if T > 2:
        sess[:, T // 2] = 1.0
    return ImplicitEngagement(
        completion_ratio=comp,
        play_count=(1.0 + 3.0 * torch.rand(B, T, generator=g)).to(dtype),
        recency_sec=torch.linspace(7200.0, 60.0, T).unsqueeze(0).expand(B, T).to(dtype),
        delta_prev_sec=(30.0 + 300.0 * torch.rand(B, T, generator=g)).to(dtype),
        session_boundary=sess,
    )


# ---------------------------------------------------------------------------
# 1. Parameter Counts, Pure BF16 & Zero Item-ID Cold-Start Invariance
# ---------------------------------------------------------------------------


def test_exact_param_counts_base_and_large_and_zero_embeddings() -> None:
    assert TasteXfmrConfig() == TasteXfmrConfig.base()
    m_default = UserTasteTransformer()
    m_base = UserTasteTransformer(TasteXfmrConfig.base())
    m_large = UserTasteTransformer(TasteXfmrConfig.large())
    assert m_default.param_count() == m_base.param_count()

    m_base.assert_no_item_id_tables()
    m_large.assert_no_item_id_tables()
    assert not any(isinstance(mod, nn.Embedding) for mod in m_base.modules())
    assert not any(isinstance(mod, nn.Embedding) for mod in m_large.modules())

    n_base = m_base.param_count()
    n_large = m_large.param_count()
    assert 9_500_000 <= n_base <= 11_000_000, f"base params out of ~10M window: {n_base:,}"
    assert 40_000_000 <= n_large <= 50_000_000, f"large params out of 40-50M window: {n_large:,}"


def test_pure_bf16_forward_backward_finite() -> None:
    torch.manual_seed(11)
    model = UserTasteTransformer(TasteXfmrConfig.tiny()).to(dtype=torch.bfloat16)
    batch = make_synthetic_taste_batch(
        model.cfg, batch_size=3, hist_len=6, n_candidates=5, dtype=torch.bfloat16, seed=11
    )
    out = model(
        batch["hist_audio"],
        batch["hist_engagement"],
        batch["hist_mask"],
        cand_audio=batch["cand_audio"],
    )
    assert out["logits"].dtype == torch.bfloat16
    assert torch.all(torch.isfinite(out["logits"]))
    crit = TasteXfmrLoss()
    loss, metrics = crit(out, batch["pos_mask"], skip_cand_mask=batch["skip_cand_mask"])
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite bf16 grad in {name}"
    assert metrics["bits_per_play_train"] > 0.0


def test_cold_start_catalog_permutation_invariance() -> None:
    """Zero item-ID tables => permuting candidate track ordering/IDs yields identical scores."""
    torch.manual_seed(3)
    model = UserTasteTransformer(TasteXfmrConfig.tiny()).eval()
    B, T, C = 3, 6, 9
    ha = _make_random_audio((B, T), seed=1)
    he = _make_engagement(B, T, seed=2)
    hm = torch.ones(B, T, dtype=torch.bool)
    cat = _make_random_audio((C,), seed=3)

    perm = torch.tensor([4, 0, 7, 2, 8, 1, 6, 3, 5], dtype=torch.long)
    cat_perm = cat.gather_leading(perm)

    with torch.no_grad():
        s_orig = model(ha, he, hm, cand_audio=cat)["logits"]
        s_perm = model(ha, he, hm, cand_audio=cat_perm)["logits"]

    max_diff = float((s_orig[:, perm] - s_perm).abs().max().item())
    assert max_diff <= 1e-5, f"Cold-start permutation invariance violated: max_diff={max_diff:.3e}"


# ---------------------------------------------------------------------------
# 2. Strict Causal History Masking (Forward & Backward Zero Leakage)
# ---------------------------------------------------------------------------


def test_causal_history_masking_no_future_leakage() -> None:
    """Perturbing future history items `t >= cut` must produce exact 0.0 diff on `0..cut-1`."""
    torch.manual_seed(7)
    model = UserTasteTransformer(TasteXfmrConfig.tiny(dropout=0.0)).eval()
    B, T, cut = 2, 8, 4

    ha1 = _make_random_audio((B, T), seed=10)
    he1 = _make_engagement(B, T, seed=11)
    hm = torch.ones(B, T, dtype=torch.bool)

    # Corrupt everything at t >= cut
    ha2 = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone(),
        trajectory=ha1.trajectory.clone(),
        dynamics_16=ha1.dynamics_16.clone(),
        stem_active=ha1.stem_active.clone(),
    )
    ha2.stream_compact[:, cut:] = -7.0 * ha2.stream_compact[:, cut:] + 2.5
    ha2.trajectory[:, cut:] = 9.0
    ha2.dynamics_16[:, cut:] = -4.0
    ha2.stem_active[:, cut:] = 1.0 - ha2.stem_active[:, cut:]

    he2 = ImplicitEngagement(
        completion_ratio=he1.completion_ratio.clone(),
        play_count=he1.play_count.clone(),
        recency_sec=he1.recency_sec.clone(),
        delta_prev_sec=he1.delta_prev_sec.clone(),
        session_boundary=he1.session_boundary.clone(),
    )
    he2.completion_ratio[:, cut:] = 0.05
    he2.play_count[:, cut:] = 99.0
    he2.session_boundary[:, cut:] = 1.0

    with torch.no_grad():
        ctx1 = model.encode_history_causal(ha1, he1, hm)["hist_ctx"]
        ctx2 = model.encode_history_causal(ha2, he2, hm)["hist_ctx"]
        prefix_diff = float((ctx1[:, :cut] - ctx2[:, :cut]).abs().max().item())
        assert prefix_diff == 0.0, f"Future leaked into causal history prefix: diff={prefix_diff:.3e}"

        # Prefix-truncated user-state scoring must be bit-identical
        cat = _make_random_audio((5,), seed=12)
        sc1 = model(ha1, he1, hm, cand_audio=cat, prefix_len=cut)["logits"]
        sc2 = model(ha2, he2, hm, cand_audio=cat, prefix_len=cut)["logits"]
        assert float((sc1 - sc2).abs().max().item()) == 0.0

    # Backward gradient test: loss on hist_ctx[:, cut - 1] must send exact 0.0 grad to future [:, cut:]
    ha_g = _make_random_audio((B, T), seed=13)
    ha_g.stream_compact.requires_grad_(True)
    ctx_g = model.encode_history_causal(ha_g, he1, hm)["hist_ctx"]
    ctx_g[:, cut - 1].sum().backward()
    assert ha_g.stream_compact.grad is not None
    future_grad = float(ha_g.stream_compact.grad[:, cut:].abs().max().item())
    past_grad = float(ha_g.stream_compact.grad[:, :cut].abs().max().item())
    assert future_grad == 0.0, f"Future history received non-zero gradient: {future_grad:.3e}"
    assert past_grad > 0.0


# ---------------------------------------------------------------------------
# 3. Multi-Token Song-Section MaxSim Monotonicity & Non-Collapse
# ---------------------------------------------------------------------------


def test_maxsim_monotonicity_and_section_non_collapse() -> None:
    """Matching ONE killer chorus/drop section must strictly raise score & resist other-section noise."""
    torch.manual_seed(19)
    cfg = TasteXfmrConfig.tiny(maxsim_temp=0.0)
    model = UserTasteTransformer(cfg).eval()
    B, M, K, Ds = 2, cfg.n_pos_queries, cfg.temporal_k, cfg.d_section

    # Construct orthogonal unit basis for user taste queries and unrelated distractor sections
    eye = torch.eye(Ds)
    q_pos = eye[:M].unsqueeze(0).expand(B, M, Ds).contiguous()  # orthogonal queries 0..M-1
    q_w = torch.full((B, M), 1.0 / M)

    # Candidate 0: all K sections orthogonal to queries (sim = 0)
    # Candidate 1: section k=3 aligns partially (0.5) with query 0; other sections orthogonal
    # Candidate 2: section k=3 aligns strongly (0.95) with query 0; other sections NEGATIVE (-0.8)
    cand_sec = torch.zeros(B, 3, K, Ds)
    distractor = eye[M + 1]
    for c in range(3):
        for k in range(K):
            cand_sec[:, c, k, :] = distractor

    # Partial alignment at section 3
    v_med = F.normalize(0.5 * eye[0] + 0.866 * eye[M + 2], dim=-1)
    cand_sec[:, 1, 3, :] = v_med

    # Strong alignment at section 3, while sections != 3 oppose query 0 (proves MaxSim does not collapse to mean!)
    v_hi = F.normalize(0.95 * eye[0] + 0.312 * eye[M + 2], dim=-1)
    for k in range(K):
        cand_sec[:, 2, k, :] = -eye[0]
    cand_sec[:, 2, 3, :] = v_hi

    with torch.no_grad():
        scores, max_sim, best_idx = model.maxsim_head.score_sections(q_pos, q_w, cand_sec)

    # Monotonicity: strong single-section match > partial match > orthogonal
    assert torch.all(scores[:, 2] > scores[:, 1])
    assert torch.all(scores[:, 1] > scores[:, 0])
    # Exact localization of matching section k=3 for query 0
    assert torch.all(best_idx[:, 1, 0] == 3)
    assert torch.all(best_idx[:, 2, 0] == 3)
    # Non-collapse: despite 5 opposing sections (-1.0), query 0's MaxSim on cand 2 stays ~ +0.95!
    assert float(max_sim[0, 2, 0].item()) > 0.90


# ---------------------------------------------------------------------------
# 4. Explicit Token-Level Skip-Veto Polarity, Zero-Skip Invariant & Monotonicity
# ---------------------------------------------------------------------------


def test_skip_veto_polarity_zero_when_no_skips_and_lowers_skip_matching_candidate() -> None:
    torch.manual_seed(23)
    cfg = TasteXfmrConfig.tiny()
    model = UserTasteTransformer(cfg).eval()
    B, T, C = 2, 6, 4

    ha = _make_random_audio((B, T), seed=20)
    # User 0 has 2 skips (< 0.30); User 1 has ZERO skips (all >= 0.70)
    comp = torch.tensor(
        [
            [0.05, 0.90, 0.12, 0.85, 0.95, 0.80],
            [0.85, 0.90, 0.75, 0.88, 0.92, 0.80],
        ],
        dtype=torch.float32,
    )
    he = _make_engagement(B, T, completion=comp, seed=21)
    hm = torch.ones(B, T, dtype=torch.bool)
    ca = _make_random_audio((B, C), seed=22)

    with torch.no_grad():
        ustate = model.encode_user_state(ha, he, hm)
        assert bool(ustate["has_skips"][0].item()) is True
        assert bool(ustate["has_skips"][1].item()) is False

        out = model.score_candidate_sections(ustate, model.encode_candidates(ca))
        veto = out["veto_penalty"]
        # Always <= 0 and bounded >= -max_veto_penalty
        assert torch.all(veto <= 0.0)
        assert torch.all(veto >= -cfg.max_veto_penalty - 1e-5)
        # Exact 0.0 when user has zero skips
        assert torch.all(veto[1] == 0.0)

        # Now test strict veto monotonicity directly on user 0's negative skip prototypes:
        # Candidate A matches user 0's first skip prototype on section 2; Candidate B is orthogonal.
        neg_q0 = ustate["user_neg_queries"][0, 0]  # unit vector (Ds,)
        # Find an orthogonal unit vector
        ortho = torch.randn_like(neg_q0)
        ortho = F.normalize(ortho - torch.dot(ortho, neg_q0) * neg_q0, dim=-1)

        K, Ds = cfg.temporal_k, cfg.d_section
        c_sec = ortho.view(1, 1, 1, Ds).expand(B, 2, K, Ds).clone()
        # Inject hated acoustic element into Candidate 0, section 2
        c_sec[0, 0, 2, :] = neg_q0

        veto_pair, neg_match = model.skip_veto_head.compute_veto(
            ustate["user_neg_queries"],
            ustate["user_neg_weights"],
            ustate["has_skips"],
            c_sec,
        )
        # Skip-matching candidate (idx 0) gets strictly more negative penalty than clean candidate (idx 1)
        assert float(neg_match[0, 0]) > float(neg_match[0, 1]) + 0.5
        assert float(veto_pair[0, 0]) < float(veto_pair[0, 1]) < 0.0
        # User 1 (no skips) still gets exact 0.0 on both
        assert torch.all(veto_pair[1] == 0.0)


def test_causal_heard_section_mask_zero_unheard_leakage_and_grad_contract() -> None:
    """Adversarial causal heard-section contract for RawAudioSectionTokenizer + SkipVetoHead.

    Scope contract:
      - Section-indexed history features (`stream_compact[..., k, :]`, `stem_active[..., k, :]`)
        for unheard sections `k >= n_heard = ceil(clamp(completion_ratio, 0, 1) * K).clamp(1, K)`
        must have exact `0.0` forward diff and exact `0.0` backward gradient on `hist_ctx`,
        `user_pos_queries`, `user_neg_queries`, and `veto_penalty`.
      - Track-level global summaries (`dynamics_16`, `trajectory`, optional `global_acoustic`) are
        clip-level descriptors (not section-indexed) and remain outside per-section masking.
      - Candidates always use `section_valid_mask=None` (all `K` sections active).
    """
    torch.manual_seed(29)
    cfg = TasteXfmrConfig.tiny(dropout=0.0, causal_heard_section_mask=True)
    assert cfg.causal_heard_section_mask is True
    model = UserTasteTransformer(cfg).eval()
    B, T, C, K = 2, 4, 5, cfg.temporal_k
    assert K == 6

    # Direct helper checks (including OOD bounds and k=0 floor at 0.0)
    probe_comp = torch.tensor([[-0.1, 0.0, 0.10, 0.25, 0.50, 1.0, 1.5]], dtype=torch.float32)
    m = build_heard_section_mask(probe_comp, K)
    assert m.shape == (1, 7, K) and m.dtype == torch.bool
    expected_n = [1, 1, 1, 2, 3, 6, 6]
    for idx, n_h in enumerate(expected_n):
        assert int(m[0, idx].sum().item()) == n_h
        assert bool(m[0, idx, :n_h].all().item()) is True
        if n_h < K:
            assert bool(m[0, idx, n_h:].any().item()) is False
    with pytest.raises(ValueError, match="temporal_k"):
        build_heard_section_mask(probe_comp, 0)

    # Event t=1 is skipped at 0.10 -> n_heard=1 (unheard k=1..5);
    # Event t=2 is skipped at 0.25 -> n_heard=2 (unheard k=2..5);
    # Event t=3 is partial non-skip at 0.45 -> n_heard=3 (unheard k=3..5).
    comp = torch.tensor(
        [
            [0.95, 0.10, 0.25, 0.45],
            [0.90, 0.15, 0.00, 0.85],
        ],
        dtype=torch.float32,
    )
    ha1 = _make_random_audio((B, T), seed=101)
    he = _make_engagement(B, T, completion=comp, seed=102)
    hm = torch.ones(B, T, dtype=torch.bool)
    ca = _make_random_audio((B, C), seed=103)

    # 1. Perturb ONLY unheard sections k >= n_heard on skipped & partial history events
    ha_unheard = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone(),
        trajectory=ha1.trajectory.clone(),
        dynamics_16=ha1.dynamics_16.clone(),
        stem_active=ha1.stem_active.clone(),
    )
    # User 0: t=1 (n_heard=1 -> perturb 1:), t=2 (n_heard=2 -> perturb 2:), t=3 (n_heard=3 -> perturb 3:)
    ha_unheard.stream_compact[0, 1, :, 1:, :] = -9.0 * ha_unheard.stream_compact[0, 1, :, 1:, :] + 3.5
    ha_unheard.stem_active[0, 1, 1:, :] = 1.0 - ha_unheard.stem_active[0, 1, 1:, :]
    ha_unheard.stream_compact[0, 2, :, 2:, :] = 5.0 * ha_unheard.stream_compact[0, 2, :, 2:, :] - 2.0
    ha_unheard.stem_active[0, 2, 2:, :] = 1.0 - ha_unheard.stem_active[0, 2, 2:, :]
    ha_unheard.stream_compact[0, 3, :, 3:, :] = -4.0 * ha_unheard.stream_compact[0, 3, :, 3:, :] + 1.2
    ha_unheard.stem_active[0, 3, 3:, :] = 1.0 - ha_unheard.stem_active[0, 3, 3:, :]
    # User 1: t=1 (0.15 -> n_heard=1), t=2 (0.00 -> n_heard=1)
    ha_unheard.stream_compact[1, 1, :, 1:, :] = 7.0 * ha_unheard.stream_compact[1, 1, :, 1:, :] - 1.5
    ha_unheard.stem_active[1, 1, 1:, :] = 1.0 - ha_unheard.stem_active[1, 1, 1:, :]
    ha_unheard.stream_compact[1, 2, :, 1:, :] = -6.0 * ha_unheard.stream_compact[1, 2, :, 1:, :] + 2.0
    ha_unheard.stem_active[1, 2, 1:, :] = 1.0 - ha_unheard.stem_active[1, 2, 1:, :]

    with torch.no_grad():
        out1 = model(ha1, he, hm, cand_audio=ca)
        out_unheard = model(ha_unheard, he, hm, cand_audio=ca)

    for key in ("hist_ctx", "user_pos_queries", "user_neg_queries", "veto_penalty", "logits"):
        diff = float((out1[key] - out_unheard[key]).abs().max().item())
        assert diff == 0.0, f"Unheard sections leaked into {key}: max_abs_diff={diff:.3e}"

    # Direct SkipVetoHead isolation check (fixed hist_ctx, perturbed unheard hist_sec_hidden)
    with torch.no_grad():
        enc1 = model.encode_history_causal(ha1, he, hm)
        sec_h_pert = enc1["hist_sec_hidden"].clone()
        sec_h_pert[0, 1, 1:, :] = -8.0 * sec_h_pert[0, 1, 1:, :] + 4.0
        sec_h_pert[0, 2, 2:, :] = 6.0 * sec_h_pert[0, 2, 2:, :] - 3.0
        neg_q1, _, _ = model.skip_veto_head.encode_skip_prototypes(
            enc1["hist_ctx"], enc1["hist_sec_hidden"], comp, hm
        )
        neg_q2, _, _ = model.skip_veto_head.encode_skip_prototypes(
            enc1["hist_ctx"], sec_h_pert, comp, hm
        )
        assert float((neg_q1 - neg_q2).abs().max().item()) == 0.0

    # 2. Perturbing HEARD section k < n_heard must produce max_abs_diff > 1e-4 & nonzero gradient
    ha_heard = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone(),
        trajectory=ha1.trajectory.clone(),
        dynamics_16=ha1.dynamics_16.clone(),
        stem_active=ha1.stem_active.clone(),
    )
    ha_heard.stream_compact[0, 1, :, 0, :] = -5.0 * ha_heard.stream_compact[0, 1, :, 0, :] + 2.0
    ha_heard.stem_active[0, 1, 0, :] = 1.0 - ha_heard.stem_active[0, 1, 0, :]
    with torch.no_grad():
        out_heard = model(ha_heard, he, hm, cand_audio=ca)
    for key in ("hist_ctx", "user_pos_queries", "user_neg_queries", "veto_penalty"):
        diff = float((out1[key] - out_heard[key]).abs().max().item())
        assert diff > 1e-4, f"Heard section perturbation had negligible effect on {key}: {diff:.3e}"

    # Backward gradient contract: unheard k >= n_heard gets exact 0.0 grad; heard k < n_heard gets > 0 grad
    ha_grad = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone().detach().requires_grad_(True),
        trajectory=ha1.trajectory.clone().detach(),
        dynamics_16=ha1.dynamics_16.clone().detach(),
        stem_active=ha1.stem_active.clone().detach().requires_grad_(True),
    )
    out_g = model(ha_grad, he, hm, cand_audio=ca)
    loss_g = (
        out_g["hist_ctx"].sum()
        + out_g["user_pos_queries"].sum()
        + out_g["user_neg_queries"].sum()
        + out_g["veto_penalty"].sum()
    )
    loss_g.backward()
    assert ha_grad.stream_compact.grad is not None and ha_grad.stem_active.grad is not None
    # User 0, event t=1 (comp=0.10 -> n_heard=1): k=1..5 must have exact 0.0 grad, k=0 must have > 0 grad
    assert float(ha_grad.stream_compact.grad[0, 1, :, 1:, :].abs().max().item()) == 0.0
    assert float(ha_grad.stem_active.grad[0, 1, 1:, :].abs().max().item()) == 0.0
    assert float(ha_grad.stream_compact.grad[0, 1, :, 0, :].abs().max().item()) > 0.0
    assert float(ha_grad.stem_active.grad[0, 1, 0, :].abs().max().item()) > 0.0
    # User 0, event t=2 (comp=0.25 -> n_heard=2): k=2..5 must have exact 0.0 grad, k=0..1 must have > 0 grad
    assert float(ha_grad.stream_compact.grad[0, 2, :, 2:, :].abs().max().item()) == 0.0
    assert float(ha_grad.stem_active.grad[0, 2, 2:, :].abs().max().item()) == 0.0
    assert float(ha_grad.stream_compact.grad[0, 2, :, :2, :].abs().max().item()) > 0.0


def test_causal_heard_section_mask_ood_completion_and_legacy_disable() -> None:
    """Verify OOD completion_ratio (`-0.1`, `0.0`, `1.5`) stays finite (fp32 + bf16) and `False` keeps legacy path."""
    torch.manual_seed(37)
    B, T, C = 2, 4, 4
    ood_comp = torch.tensor(
        [
            [-0.1, 0.0, 1.5, 0.10],
            [0.0, -0.1, 0.0, 1.5],
        ],
        dtype=torch.float32,
    )
    hm = torch.ones(B, T, dtype=torch.bool)

    for dtype in (torch.float32, torch.bfloat16):
        model = UserTasteTransformer(TasteXfmrConfig.tiny(dropout=0.0, causal_heard_section_mask=True)).to(dtype=dtype)
        ha = _make_random_audio((B, T), seed=111, dtype=dtype)
        he = _make_engagement(B, T, completion=ood_comp, seed=112, dtype=dtype)
        ca = _make_random_audio((B, C), seed=113, dtype=dtype)
        out = model(ha, he, hm, cand_audio=ca)
        for key in ("hist_ctx", "user_pos_queries", "user_neg_queries", "veto_penalty", "logits"):
            assert torch.all(torch.isfinite(out[key])), f"Non-finite {key} in {dtype} for OOD completion_ratio"
        assert torch.all(out["veto_penalty"] <= 0.0)
        assert bool(out["has_skips"].all().item()) is True
        out["logits"].sum().backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad in {name} ({dtype})"

    # Legacy mode (`causal_heard_section_mask=False`): explicitly preserves full-K pooling & full-K skip KV
    # (e.g. for non-chronological single-chunk preview embeddings), and proves unmasked path WOULD leak.
    torch.manual_seed(38)
    m_legacy = UserTasteTransformer(TasteXfmrConfig.tiny(dropout=0.0, causal_heard_section_mask=False)).eval()
    ha_a = _make_random_audio((1, T), seed=120)
    ha_b = TrackAudioFeatures(
        stream_compact=ha_a.stream_compact.clone(),
        trajectory=ha_a.trajectory.clone(),
        dynamics_16=ha_a.dynamics_16.clone(),
        stem_active=ha_a.stem_active.clone(),
    )
    ha_b.stream_compact[0, 1, :, 1:, :] = -6.0 * ha_b.stream_compact[0, 1, :, 1:, :] + 2.5
    ha_b.stem_active[0, 1, 1:, :] = 1.0 - ha_b.stem_active[0, 1, 1:, :]
    comp_leg = torch.tensor([[0.90, 0.10, 0.85, 0.92]], dtype=torch.float32)
    he_leg = _make_engagement(1, T, completion=comp_leg, seed=121)
    hm_leg = torch.ones(1, T, dtype=torch.bool)
    ca_leg = _make_random_audio((1, C), seed=122)

    with torch.no_grad():
        out_leg_a = m_legacy(ha_a, he_leg, hm_leg, cand_audio=ca_leg)
        out_leg_b = m_legacy(ha_b, he_leg, hm_leg, cand_audio=ca_leg)
        # In legacy unmasked mode, perturbing k=1..5 changes both hist_ctx and user_neg_queries
        assert float((out_leg_a["hist_ctx"] - out_leg_b["hist_ctx"]).abs().max().item()) > 0.1
        assert float((out_leg_a["user_neg_queries"] - out_leg_b["user_neg_queries"]).abs().max().item()) > 0.05
        # Verify RawAudioSectionTokenizer matches unmasked legacy call bit-for-bit
        _, _, tok_none = m_legacy.audio_tokenizer(ha_a, section_valid_mask=None)
        _, _, tok_default = m_legacy.audio_tokenizer(ha_a)
        assert float((tok_none - tok_default).abs().max().item()) == 0.0

    # Section contract assertion in data_packer.py
    assert_chronological_section_contract("full_track_chronological", temporal_k=6, causal_heard_section_mask=True)
    assert_chronological_section_contract("single_chunk_preview", temporal_k=6, causal_heard_section_mask=False)
    with pytest.raises(ValueError, match="full_track_chronological"):
        assert_chronological_section_contract("single_chunk_preview", temporal_k=6, causal_heard_section_mask=True)
    with pytest.raises(ValueError, match="section_span_mode"):
        PackerConfig(section_span_mode="invalid_mode")


def test_causal_heard_section_mask_nan_inf_completion_finite_forward_and_grads() -> None:
    """Verify `completion_ratio = NaN / ±inf` yields `k==0` mask, finite outputs, and finite `skip_kv_fuse` grads."""
    K = 6
    special_comp = torch.tensor([[float("nan"), float("-inf"), float("inf")]], dtype=torch.float32)
    mask = build_heard_section_mask(special_comp, K)
    assert mask.shape == (1, 3, K) and mask.dtype == torch.bool
    expected_k0 = torch.tensor([True, False, False, False, False, False], dtype=torch.bool)
    expected_all = torch.ones(K, dtype=torch.bool)
    assert torch.equal(mask[0, 0], expected_k0), f"NaN must map to k==0 only, got {mask[0, 0]}"
    assert torch.equal(mask[0, 1], expected_k0), f"-inf must map to k==0 only, got {mask[0, 1]}"
    assert torch.equal(mask[0, 2], expected_all), f"+inf must map to all K sections, got {mask[0, 2]}"

    B, T, C = 2, 4, 4
    nan_comp = torch.tensor(
        [
            [0.85, float("nan"), 0.12, float("inf")],
            [float("nan"), float("-inf"), 0.90, 0.20],
        ],
        dtype=torch.float32,
    )
    hm = torch.ones(B, T, dtype=torch.bool)

    for causal_mask in (True, False):
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(43)
            model = UserTasteTransformer(
                TasteXfmrConfig.tiny(dropout=0.0, causal_heard_section_mask=causal_mask)
            ).to(dtype=dtype)
            ha = _make_random_audio((B, T), seed=131, dtype=dtype)
            he = _make_engagement(B, T, completion=nan_comp, seed=132, dtype=dtype)
            ca = _make_random_audio((B, C), seed=133, dtype=dtype)

            out = model(ha, he, hm, cand_audio=ca)
            for key in ("hist_ctx", "user_pos_queries", "user_neg_queries", "veto_penalty", "logits"):
                assert torch.all(torch.isfinite(out[key])), (
                    f"Non-finite {key} for NaN completion_ratio (causal={causal_mask}, dtype={dtype})"
                )
            assert torch.all(out["veto_penalty"] <= 0.0)

            loss = out["logits"].sum() + out["veto_penalty"].sum()
            loss.backward()

            # Explicitly verify skip_kv_fuse receives finite non-None grads (zero NaN poisoning)
            skip_fuse_checked = 0
            for name, p in model.skip_veto_head.skip_kv_fuse.named_parameters():
                assert p.grad is not None, f"Missing grad in skip_kv_fuse.{name}"
                assert torch.all(torch.isfinite(p.grad)), (
                    f"Non-finite grad in skip_kv_fuse.{name} (causal={causal_mask}, dtype={dtype})"
                )
                skip_fuse_checked += 1
            assert skip_fuse_checked > 0

            for name, p in model.named_parameters():
                if p.grad is not None:
                    assert torch.all(torch.isfinite(p.grad)), (
                        f"Non-finite grad in {name} (causal={causal_mask}, dtype={dtype})"
                    )

    # Confirm NaN event in causal mode strictly isolates unheard sections k=1..5 (exact 0.0 diff)
    torch.manual_seed(44)
    model_c = UserTasteTransformer(TasteXfmrConfig.tiny(dropout=0.0, causal_heard_section_mask=True)).eval()
    ha1 = _make_random_audio((B, T), seed=141)
    ha2 = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone(),
        trajectory=ha1.trajectory.clone(),
        dynamics_16=ha1.dynamics_16.clone(),
        stem_active=ha1.stem_active.clone(),
    )
    ha2.stream_compact[0, 1, :, 1:, :] = -7.0 * ha2.stream_compact[0, 1, :, 1:, :] + 3.0
    ha2.stem_active[0, 1, 1:, :] = 1.0 - ha2.stem_active[0, 1, 1:, :]
    he_nan = _make_engagement(B, T, completion=nan_comp, seed=142)
    ca_nan = _make_random_audio((B, C), seed=143)
    with torch.no_grad():
        o1 = model_c(ha1, he_nan, hm, cand_audio=ca_nan)
        o2 = model_c(ha2, he_nan, hm, cand_audio=ca_nan)
    for key in ("hist_ctx", "user_pos_queries", "user_neg_queries", "veto_penalty", "logits"):
        assert float((o1[key] - o2[key]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. End-to-End Audio-to-Taste Fine-Tuning Hook (Real `EncoderV2Base`)
# ---------------------------------------------------------------------------


def test_end_to_end_audio_to_taste_finetuning_hook_real_encoder_v2_base() -> None:
    """Verify top-N unfreezing + readout head gradients against a real tiny `EncoderV2Base`."""
    torch.manual_seed(31)
    ecfg = EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=1,
        n_layers=3,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        readout_heads=4,
        drop_ratio=0.0,
        with_teacher_heads=False,
    )
    enc = EncoderV2Base(ecfg)
    taste = UserTasteTransformer(TasteXfmrConfig.tiny())

    # Fail-closed AttributeError if expected EncoderV2Base modules are missing
    with pytest.raises(AttributeError):
        configure_end_to_end_finetuning(nn.Sequential(nn.Linear(4, 4)), unfreeze_top_n=1)

    class _MissingReadoutEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])

    with pytest.raises(AttributeError, match="stream_cross_attn"):
        configure_end_to_end_finetuning(_MissingReadoutEnc(), unfreeze_top_n=1)

    # Case 1: unfreeze_top_n=0 freezes 100% of real EncoderV2Base params
    rep0 = configure_end_to_end_finetuning(enc, unfreeze_top_n=0)
    assert rep0["trainable_audio_params"] == 0
    assert all(not p.requires_grad for p in enc.parameters())

    # Case 2: unfreeze_top_n=2 unfreezes ONLY layers[1], layers[2] + exact EncoderV2Base readout modules
    bridge = AudioToTasteBridge(enc, taste, unfreeze_top_n=2, unfreeze_readout_heads=True)
    assert bridge.finetune_report["trainable_audio_params"] > 0
    expected_unfrozen = {
        "layers[1]",
        "layers[2]",
        "stream_cross_attn",
        "stream_projs",
        "gate_cross_attn",
        "stem_id_emb",
        "stem_gate_head",
        "pool_dynamics",
        "dynamics_head",
        "trajectory_delta",
        "head_norms[stream]",
        "head_norms[gate]",
        "head_norms[dynamics]",
        "layer_weights[stream]",
        "layer_weights[gate]",
        "layer_weights[dynamics]",
    }
    assert expected_unfrozen.issubset(set(bridge.finetune_report["unfrozen_modules"]))
    assert all(not p.requires_grad for p in enc.stem.parameters())
    assert all(not p.requires_grad for p in enc.early_layers.parameters())
    assert all(not p.requires_grad for p in enc.layers[0].parameters())
    assert all(not p.requires_grad for p in enc.cf_branch.parameters())
    assert all(p.requires_grad for p in enc.layers[1].parameters())
    assert all(p.requires_grad for p in enc.layers[2].parameters())
    assert enc.stem_id_emb.requires_grad is True

    # Real backward pass (T_frames=72 => 12 tokens => W=2 tokens per K=6 segment so attention Q/K get grads!)
    B, T, C = 1, 2, 2
    hf = torch.randn(B, T, 240, 72)
    ha = torch.randn(B, T, 72, 4)
    cf = torch.randn(B, C, 240, 72)
    ca = torch.randn(B, C, 72, 4)
    he = _make_engagement(B, T, completion=torch.tensor([[0.08, 0.92]]), seed=32)
    hm = torch.ones(B, T, dtype=torch.bool)
    out = bridge(hf, ha, he, hm, cf, ca)
    out["logits"].sum().backward()

    # 100% of unfrozen params must receive finite non-zero gradients; 100% of frozen params must stay grad=None
    for name, p in enc.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Unfrozen EncoderV2Base param missing grad: {name}"
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad in {name}"
            assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad in unfrozen param: {name}"
        else:
            assert p.grad is None, f"Frozen EncoderV2Base param received grad: {name}"


# ---------------------------------------------------------------------------
# 6. Losses, Gate 4 Neural Health, Eval Harness Bits-per-Play & 30s Preflight
# ---------------------------------------------------------------------------


def test_loss_neural_health_and_eval_harness_bits_per_play() -> None:
    torch.manual_seed(41)
    model = UserTasteTransformer(TasteXfmrConfig.tiny())
    crit = TasteXfmrLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = make_synthetic_taste_batch(model.cfg, batch_size=6, hist_len=8, n_candidates=10, seed=41)

    metrics = run_single_train_step(model, crit, opt, batch, use_bf16=False)
    assert metrics["loss_total"] > 0.0
    assert metrics["loss_skip_veto"] >= 0.0

    # Gate 4: < 5% dead gradients
    nh = assert_neural_health(model, max_dead_grad_frac=0.05)
    assert nh["passed"] is True
    assert nh["dead_elem_frac"] < 0.05
    assert nh["unconnected_tensor_frac"] == 0.0

    # Eval harness disjoint-val calibration + held-out bits_per_play / bits_saved_vs_pop
    plugin = TasteXfmrRankerPlugin("taste_xfmr_tiny", model, device="cpu", batch_size=4)
    val_b = make_synthetic_taste_batch(model.cfg, batch_size=8, hist_len=6, n_candidates=12, seed=42)
    test_b = make_synthetic_taste_batch(model.cfg, batch_size=8, hist_len=6, n_candidates=12, seed=43)
    val_ctx = {
        "hist_audio": val_b["hist_audio"],
        "hist_engagement": val_b["hist_engagement"],
        "hist_mask": val_b["hist_mask"],
        "cand_audio": val_b["cand_audio"],
        "pos_mask": val_b["pos_mask"].numpy(),
    }
    test_ctx = {
        "hist_audio": test_b["hist_audio"],
        "hist_engagement": test_b["hist_engagement"],
        "hist_mask": test_b["hist_mask"],
        "cand_audio": test_b["cand_audio"],
        "pos_mask": test_b["pos_mask"].numpy(),
    }
    pop_prior = np.linspace(1.0, 5.0, 12, dtype=np.float64)
    res = evaluate_taste_xfmr_bits(plugin, val_ctx, test_ctx, pop_prior=pop_prior)
    assert res["val_calibration"]["tau"] > 0.0
    assert res["test_bits"]["bits_per_play"] > 0.0
    assert np.isfinite(res["test_bits"]["bits_saved_vs_pop"])
    assert plugin.latency_ms(test_ctx) > 0.0


def test_preflight_gate_passes_restores_weights_and_fails_closed_on_leakage(tmp_path: Path) -> None:
    torch.manual_seed(51)
    model = UserTasteTransformer(TasteXfmrConfig.tiny())
    crit = TasteXfmrLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = build_cosine_warmup_scheduler(opt, warmup_steps=2, total_steps=10)
    batch = make_synthetic_taste_batch(model.cfg, batch_size=4, hist_len=6, n_candidates=8, seed=51)

    init_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    good_man = tmp_path / "good_manifest.json"
    good_man.write_text(
        json.dumps({"leakage_audit": {"zero_overlap_verified": True, "overlap_eval_users": 0, "overlap_eval_tracks": 0}}),
        encoding="utf-8",
    )

    rep = run_taste_preflight_gate(
        model=model,
        criterion=crit,
        optimizer=opt,
        scheduler=sched,
        step_fn=lambda: run_single_train_step(model, crit, opt, batch, use_bf16=False, scheduler=sched),
        batch_size=4,
        hist_len=6,
        n_candidates=8,
        gpu_name="CPU",
        preflight_cfg=TastePreflightConfig(
            preflight_seconds=0.1,
            min_measured_steps=2,
            warmup_steps=1,
            enforce_mfu_on_cpu=False,
        ),
        manifest_path=good_man,
        report_path=tmp_path / "preflight_report.json",
    )
    assert rep["passed"] is True
    assert rep["checkpoint_resume"]["max_param_diff"] == 0.0
    assert rep["checkpoint_resume"]["loss_diff"] <= 1e-4
    # Initial weights restored cleanly after preflight
    for k, v in model.state_dict().items():
        assert float((v - init_snap[k]).abs().max().item()) == 0.0

    # Corrupted leakage manifest must fail closed
    bad_man = tmp_path / "bad_manifest.json"
    bad_man.write_text(
        json.dumps({"leakage_audit": {"zero_overlap_verified": False, "overlap_eval_users": 3, "overlap_eval_tracks": 0}}),
        encoding="utf-8",
    )
    with pytest.raises(TastePreflightError, match="zero_leakage"):
        run_taste_preflight_gate(
            model=model,
            criterion=crit,
            optimizer=opt,
            scheduler=sched,
            step_fn=lambda: run_single_train_step(model, crit, opt, batch, use_bf16=False, scheduler=sched),
            batch_size=4,
            hist_len=6,
            n_candidates=8,
            gpu_name="CPU",
            preflight_cfg=TastePreflightConfig(
                preflight_seconds=0.1, min_measured_steps=1, warmup_steps=1, enforce_mfu_on_cpu=False
            ),
            manifest_path=bad_man,
        )


# ---------------------------------------------------------------------------
# 7. Zero-Leakage Sequence Packer & Multi-Source Streaming Hooks
# ---------------------------------------------------------------------------


def test_zero_leakage_packer_rejects_eval_users_and_tracks_and_preserves_causal_order(tmp_path: Path) -> None:
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_user(username="EvalUser_P6", orig_user_id=9999, mpd_pid=123456)
    bl.add_blocked_track(catalog="p6", track_idx=77, artist_id=555, artist="Heldout Artist", title="Secret Song", rec_mbid="deadbeef-mbid")

    def _ev(idx: int, ts: float, comp: float = 0.9, **kw) -> InteractionEvent:
        return InteractionEvent(item_idx=idx, play_count=2.0, timestamp=ts, completion_ratio=comp, **kw)

    records = [
        # Blocked by username (case/whitespace insensitive)
        UserSequenceRecord("  evaluser_p6 ", "listenbrainz_2026_clean", "p6", [_ev(i, i * 100.0) for i in range(6)], has_real_timestamps=True),
        # Blocked by orig_user_id
        UserSequenceRecord("clean_u_bad_orig", "listenbrainz_2026_clean", "p6", [_ev(i, i * 100.0) for i in range(6)], orig_user_id=9999, has_real_timestamps=True),
        # Blocked by MPD eval PID
        UserSequenceRecord("mpd_bad_pid", "spotify_mpd_full_stream", "p6", [_ev(i, i * 100.0) for i in range(6)], mpd_pid=123456),
        # Blocked by disjoint MPD eval slice
        UserSequenceRecord("mpd_bad_slice", "spotify_mpd_full_stream", "p6", [_ev(i, i * 100.0) for i in range(6)], mpd_pid=777, mpd_slice=DISJOINT_MPD_SLICES_100[0]),
        # Clean user whose history contains blocked track 77, blocked artist_id 555, blocked MBID, plus valid events
        # Timestamps given out of order on purpose to verify chronological causal sorting + next_session split!
        UserSequenceRecord(
            "clean_user_ok",
            "listenbrainz_full_stream",
            "p6",
            [
                _ev(10, 5000.0, comp=0.95),  # session 2 (gap 4600s >= 1800s) -> target!
                _ev(1, 100.0, comp=0.10),  # session 1 (real skip!)
                _ev(77, 150.0, comp=0.90),  # BLOCKED track_idx
                _ev(2, 200.0, comp=0.85),  # session 1
                _ev(99, 250.0, comp=0.90, artist_id=555),  # BLOCKED artist_id
                _ev(3, 300.0, comp=0.90),  # session 1
                _ev(88, 350.0, comp=0.90, rec_mbid="DEADBEEF-MBID"),  # BLOCKED rec_mbid
                _ev(4, 400.0, comp=0.92),  # session 1
                _ev(11, 5200.0, comp=0.98),  # session 2 -> target!
            ],
            has_real_timestamps=True,
        ),
    ]

    out_dir = tmp_path / "packed"
    man = pack_user_sequences(
        records,
        out_dir,
        blocklist=bl,
        cfg=PackerConfig(
            seed=7,
            shard_size_users=10,
            min_history_len=3,
            split_mode="next_session",
            session_gap_sec=1800.0,
            synthetic_skip_rate=0.0,
        ),
    )

    assert man["leakage_audit"]["zero_overlap_verified"] is True
    assert man["leakage_audit"]["overlap_eval_users"] == 0
    assert man["leakage_audit"]["overlap_eval_tracks"] == 0
    assert man["counts"]["total_users"] == 1
    assert man["section_contract"]["section_span_mode"] == "full_track_chronological"
    assert man["section_contract"]["temporal_k"] == 6
    assert man["section_contract"]["causal_heard_section_mask_valid"] is True
    assert man["counts"]["total_real_skips"] == 1
    assert man["counts"]["total_synthetic_skips"] == 0
    assert man["leakage_audit"]["rejected_users_by_reason"]["blocked_username"] == 1
    assert man["leakage_audit"]["rejected_users_by_reason"]["blocked_orig_user_id"] == 1
    assert man["leakage_audit"]["rejected_users_by_reason"]["blocked_mpd_pid"] == 1
    assert man["leakage_audit"]["rejected_users_by_reason"]["blocked_mpd_eval_slice"] == 1

    # Verify memmap readback & causal next_session split
    reader = MemmapSequenceShardReader(out_dir / "shards/shard_0000")
    assert len(reader) == 1
    u0 = reader.get_user(0)
    assert list(u0["hist_item_idx"]) == [1, 2, 3, 4]
    assert list(u0["target_item_idx"]) == [10, 11]
    assert float(u0["hist_completion"][0]) == pytest.approx(0.10, abs=1e-2)
    assert int(u0["hist_is_synthetic_skip"][0]) == 0
    assert 77 not in set(u0["hist_item_idx"]) | set(u0["target_item_idx"])
    assert 99 not in set(u0["hist_item_idx"]) | set(u0["target_item_idx"])
    assert 88 not in set(u0["hist_item_idx"]) | set(u0["target_item_idx"])


def test_streaming_1m_hooks_lfm2b_mpd_listenbrainz_and_synthetic_skips(tmp_path: Path) -> None:
    # 1. LFM-2b TSV hook
    tsv = tmp_path / "lfm2b.tsv"
    tsv.write_text(
        "user_id\ttrack_id\ttimestamp\tcompletion_ratio\n"
        "u1\tt0\t1000\t0.12\n"
        "u1\tt1\t1200\t0.95\n"
        "u1\tt2\t1400\t0.88\n"
        "u1\tt3\t1600\t0.91\n",
        encoding="utf-8",
    )
    lfm_recs = list(iter_lfm2b_tsv(tsv, track_lookup={"t0": 0, "t1": 1, "t2": 2, "t3": 3}))
    assert len(lfm_recs) == 1 and lfm_recs[0].has_real_timestamps is True

    # 2. Spotify MPD slice hook
    mpd_dir = tmp_path / "mpd"
    mpd_dir.mkdir()
    (mpd_dir / "mpd.slice.0-999.json").write_text(
        json.dumps(
            {
                "playlists": [
                    {
                        "pid": 42,
                        "tracks": [
                            {"track_uri": f"spotify:track:{i}", "artist_name": f"A{i}", "track_name": f"T{i}"}
                            for i in range(5)
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    mpd_recs = list(
        iter_spotify_mpd_slices(mpd_dir, track_lookup={f"spotify:track:{i}": i for i in range(5)})
    )
    assert len(mpd_recs) == 1 and mpd_recs[0].mpd_pid == 42

    # 3. ListenBrainz JSONL hook (real completion ratio from listened_ms / duration_ms)
    lb = tmp_path / "lb.jsonl"
    lb_rows = [
        {"user_name": "lb_user", "listened_at": 100 + i * 200, "track_metadata": {"additional_info": {"recording_mbid": f"m{i}", "duration_ms": 200000, "listened_ms": 20000 if i == 0 else 190000}}}
        for i in range(5)
    ]
    lb.write_text("\n".join(json.dumps(r) for r in lb_rows), encoding="utf-8")
    lb_recs = list(iter_listenbrainz_jsonl(lb, rec_mbid_lookup={f"m{i}": i for i in range(5)}))
    assert len(lb_recs) == 1
    assert lb_recs[0].events[0].completion_ratio == pytest.approx(0.10, abs=1e-4)

    # Pack all 3 streams with synthetic_skip_rate=0.25 and verify tagged synthetic skips
    man = pack_user_sequences(
        lfm_recs + mpd_recs + lb_recs,
        tmp_path / "multi_out",
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(seed=9, min_history_len=3, synthetic_skip_rate=0.25, n_catalog_items=100),
    )
    assert man["counts"]["total_users"] == 3
    assert man["counts"]["total_real_skips"] == 2
    assert man["counts"]["total_synthetic_skips"] >= 3


def test_hardened_artist_title_normalization_and_synthetic_skip_artist_blocking(tmp_path: Path) -> None:
    """Verify hardened diacritic/ligature/punctuation/the/collab/collapsed blocking & synth skip artist checks."""
    assert normalize_artist("The Weeknd") == "weeknd"
    assert normalize_artist("The Smashing Pumpkins") == "smashing pumpkins"
    assert normalize_artist("Tyler, The Creator") == "tyler the creator"
    assert normalize_artist("Beyoncé") == normalize_artist("Beyonce") == "beyonce"
    assert normalize_artist("Cœur de Pirate") == "coeur de pirate"
    assert normalize_artist("Weiß") == "weiss"
    assert collapse_artist_text(normalize_artist("AC/DC")) == collapse_artist_text(normalize_artist("ACDC")) == "acdc"
    assert normalize_title("Blinding Lights (2020 Remastered) [feat. Guest]") == "blinding lights"

    bl = ZeroLeakageBlocklist()
    for a in ("The Weeknd", "The Smashing Pumpkins", "Tyler, The Creator", "Beyoncé", "AC/DC", "Bob Marley"):
        bl.add_blocked_track(artist=a)

    for probe_a, probe_t in (
        ("The Weeknd", "Blinding Lights"),
        ("Weeknd", "Starboy"),
        ("The Smashing Pumpkins", "1979"),
        ("Smashing Pumpkins", "Tonight"),
        ("Tyler, The Creator", "EARFQUAKE"),
        ("Tyler The Creator", "Igor"),
        ("Beyonce", "Halo"),
        ("Beyoncé", "Halo"),
        ("AC/DC", "Back in Black"),
        ("ACDC", "Back in Black"),
        ("Bob Marley & The Wailers", "Three Little Birds"),
        ("Bob Marley and The Wailers", "Exodus"),
        ("Random Artist x The Weeknd", "Collab Track"),
        ("Random Artist", "Some Song (feat. Beyoncé)"),
    ):
        blocked, _ = bl.is_track_blocked(artist=probe_a, title=probe_t)
        assert blocked is True, f"Failed to block hardened variant: artist={probe_a!r}, title={probe_t!r}"

    # Verify synthetic skip sampling strictly enforces `blocked_artist_ids` even when track_idx is not blocked!
    bl_art = ZeroLeakageBlocklist()
    bl_art.add_blocked_track(catalog="p6", artist_id=99)
    # 20 items: items 10..19 belong to blocked artist_id=99; items 0..9 belong to clean artist_id=1
    track_artist_id = np.array([1] * 10 + [99] * 10, dtype=np.int64)
    recs = [
        UserSequenceRecord(
            f"u_{u}",
            "listenbrainz_2026_clean",
            "p6",
            [InteractionEvent(item_idx=i, play_count=2.0, artist_id=1) for i in range(4)],
        )
        for u in range(12)
    ]
    man = pack_user_sequences(
        recs,
        tmp_path / "synth_art_guard",
        blocklist=bl_art,
        cfg=PackerConfig(seed=13, min_history_len=3, synthetic_skip_rate=0.5, n_catalog_items=20),
        catalog_track_artist_ids={"p6": track_artist_id},
    )
    assert man["leakage_audit"]["zero_overlap_verified"] is True
    assert man["leakage_audit"]["overlap_breakdown"]["artist_ids"] == 0
    assert man["counts"]["total_synthetic_skips"] > 0
    rd = MemmapSequenceShardReader(tmp_path / "synth_art_guard/shards/shard_0000")
    all_packed = set(int(i) for i in rd.hist_item_idx) | set(int(i) for i in rd.target_item_idx)
    assert all_packed.isdisjoint(set(range(10, 20))), f"Synthetic skip leaked blocked artist tracks: {all_packed}"


def test_local_wave3_surgical_pack_smoke_zero_leakage(tmp_path: Path) -> None:
    """Bounded read-only audit on real bench_p6 held_r6 (2,049), ug1k (25,200), library.db, & surgical p6."""
    data_dir = resolve_data_dir()
    p6_npz = data_dir / "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
    if not p6_npz.is_file():
        pytest.skip("Local Wave 3 surgical p6 matrix not present")

    inv = inventory_local_user_datasets(data_dir)
    assert inv["trainable_interaction_matrices"]["wave3_p6_surgical"]["n_track_users"] > 100_000

    bl = ZeroLeakageBlocklist.from_data_dir(data_dir, block_p6_held_r6_tracks=True)
    assert len(bl.blocked_track_indices["p6"]) == 2049
    assert len(bl.blocked_mpd_pids) == 3000
    assert any("library.db" in s for s in bl.loaded_sources)
    assert bl.is_user_blocked("personal_library")[0] is True

    # Real read-only audit: 0 / 2,049 bench_p6 held_r6 bypasses via raw artist+title
    w3_bl = json.loads((data_dir / "wave3_dataprep/wave3_blocklist.json").read_text(encoding="utf-8"))
    r6_norm_set = set(w3_bl["p6_held_r6_artist_titles"])
    conn_p6 = sqlite3.connect(f"file:{data_dir / 'bench_p6/corpus.sqlite'}?mode=ro", uri=True)
    try:
        p6_checked = 0
        for art, tit, na, nt in conn_p6.execute("SELECT artist, title, norm_artist, norm_title FROM catalog_tracks"):
            if f"{na}|||{nt}" in r6_norm_set:
                p6_checked += 1
                assert bl.is_track_blocked(artist=art, title=tit)[0] is True, f"p6 held_r6 bypassed: {art} - {tit}"
        assert p6_checked == 2049
    finally:
        conn_p6.close()

    # Real read-only audit: 0 / 25,200 ug1k catalog bypasses via raw artist+title
    conn_ug = sqlite3.connect(f"file:{data_dir / 'bench_underground_1k/corpus.sqlite'}?mode=ro", uri=True)
    try:
        ug_checked = 0
        for art, tit in conn_ug.execute("SELECT artist, title FROM catalog_tracks"):
            ug_checked += 1
            assert bl.is_track_blocked(artist=art, title=tit)[0] is True, f"ug1k bypassed: {art} - {tit}"
        assert ug_checked == 25200
    finally:
        conn_ug.close()

    with np.load(p6_npz, allow_pickle=False) as z:
        p6_arts = z["track_artist_id"].copy()
    recs = iter_wave3_surgical_csr(p6_npz, catalog="p6", max_users=200, min_interactions=4)
    man = pack_user_sequences(
        recs,
        tmp_path / "p6_smoke",
        blocklist=bl,
        cfg=PackerConfig(seed=2026, min_history_len=3, max_history_len=64, synthetic_skip_rate=0.10, n_catalog_items=10_247),
        catalog_track_artist_ids={"p6": p6_arts},
    )
    assert man["leakage_audit"]["zero_overlap_verified"] is True
    assert man["leakage_audit"]["overlap_eval_users"] == 0
    assert man["leakage_audit"]["overlap_eval_tracks"] == 0
    assert all(v == 0 for v in man["leakage_audit"]["overlap_breakdown"].values())
    assert man["counts"]["total_users"] > 100


# ---------------------------------------------------------------------------
# 8. Real Packed-Shard DataLoader, Multi-Step Training, EMA & Checkpoint Resume
# ---------------------------------------------------------------------------


def test_end_to_end_shard_training_ema_eval_and_checkpoint_resume(tmp_path: Path) -> None:
    """Verify 2-step packed-shard training + EMA + disjoint-val bits_per_play + checkpoint save/reload."""
    torch.manual_seed(61)
    n_items = 24
    cat_audio = _make_random_audio((n_items,), seed=61)
    cat_npz = save_catalog_audio_npz(tmp_path / "shards/catalog_audio.npz", cat_audio)

    # Pack 24 synthetic users with real skips into zero-leakage memmap shards (train + val splits)
    recs: list[UserSequenceRecord] = []
    for u in range(24):
        evs = [
            InteractionEvent(
                item_idx=(u + k) % n_items,
                play_count=float(1 + (k % 3)),
                timestamp=float(1000 + k * 250),
                completion_ratio=0.08 if k == 0 else 0.92,
            )
            for k in range(6)
        ]
        recs.append(UserSequenceRecord(f"shard_u_{u}", "listenbrainz_full_stream", "syn", evs, has_real_timestamps=True))

    shard_dir = tmp_path / "shards"
    man = pack_user_sequences(
        recs,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(seed=61, min_history_len=3, max_history_len=8, val_user_frac=0.25, test_user_frac=0.0),
    )
    assert man["counts"]["train_users"] >= 8
    assert man["counts"]["val_users"] >= 2

    store = CatalogAudioStore.from_path(cat_npz)
    train_loader, val_loader, pop_prior, _ = build_taste_dataloaders(
        shard_dir,
        store,
        batch_size=4,
        hist_len=6,
        n_candidates=8,
        seed=61,
    )
    assert val_loader is not None
    assert pop_prior.shape == (n_items,)
    assert np.isclose(pop_prior.sum(), 1.0)

    work_dir = tmp_path / "train_out"
    model = UserTasteTransformer(TasteXfmrConfig.tiny())
    summary = train_taste_xfmr(
        model,
        train_loader,
        val_loader=val_loader,
        pop_prior=pop_prior,
        tcfg=TasteTrainConfig(
            preset="tiny",
            batch_size=4,
            hist_len=6,
            n_candidates=8,
            steps=2,
            warmup_steps=1,
            lr=1e-3,
            use_bf16=False,
            eval_every=2,
            ckpt_every=2,
            log_every=1,
            seed=61,
        ),
        preflight_cfg=TastePreflightConfig(
            preflight_seconds=0.05,
            min_measured_steps=1,
            warmup_steps=1,
            enforce_mfu_on_cpu=False,
        ),
        work_dir=work_dir,
        manifest_path=shard_dir / "manifest.json",
        device="cpu",
        run_preflight=True,
    )
    assert summary["steps_completed"] == 2
    assert summary["preflight"]["passed"] is True
    assert summary["final_loss"] is not None and np.isfinite(summary["final_loss"])
    assert summary["best_val_bits_per_play"] is not None and summary["best_val_bits_per_play"] > 0.0
    assert Path(summary["ckpt_latest"]).is_file()
    assert Path(summary["ckpt_best"]).is_file()
    assert (work_dir / "train_summary.json").is_file()

    # Reload checkpoint into fresh model + EMA and verify exact parameter restoration + step resume
    m_reload = UserTasteTransformer(TasteXfmrConfig.tiny())
    ema_reload = TasteModelEMA(m_reload)
    ck = load_taste_checkpoint(summary["ckpt_latest"], model=m_reload, ema=ema_reload, restore_rng=True)
    assert ck["step"] == 2
    assert ema_reload.num_updates == 2
    for k, v in model.state_dict().items():
        assert float((v - m_reload.state_dict()[k]).abs().max().item()) == 0.0

    # Resume for 1 additional step (step 2 -> step 3) cleanly
    summary_resumed = train_taste_xfmr(
        m_reload,
        train_loader,
        val_loader=val_loader,
        pop_prior=pop_prior,
        tcfg=TasteTrainConfig(
            preset="tiny",
            batch_size=4,
            hist_len=6,
            n_candidates=8,
            steps=3,
            warmup_steps=1,
            lr=1e-3,
            use_bf16=False,
            eval_every=3,
            ckpt_every=3,
            log_every=1,
            seed=61,
        ),
        work_dir=work_dir,
        manifest_path=shard_dir / "manifest.json",
        resume_from=summary["ckpt_latest"],
        device="cpu",
        run_preflight=False,
    )
    assert summary_resumed["start_step"] == 2
    assert summary_resumed["steps_completed"] == 3


# ---------------------------------------------------------------------------
# 9. Colab Orchestrator `--dry-run` (0 CU), HF Shard Sync & `bash -n` Safety
# ---------------------------------------------------------------------------


def test_colab_dry_run_snipe_rules_hf_shard_sync_and_bash_syntax(tmp_path: Path) -> None:
    calls: list[tuple] = []

    def _forbidden_colab(*args, **kwargs):
        calls.append(args)
        raise AssertionError("dry_run must NEVER invoke Colab CLI")

    for preset, lo, hi in (("base", 9_500_000, 11_000_000), ("large", 40_000_000, 50_000_000)):
        dcfg = TasteColabConfig(preset=preset)
        plan = run_taste_train_colab(dcfg, dry_run=True, colab_fn=_forbidden_colab)
        assert len(calls) == 0
        assert plan["dry_run"] is True
        assert plan["round1_has_l4"] is False
        assert plan["stop_on_exception"] is False
        assert plan["zero_item_id_tables"] is True
        assert lo <= plan["n_params"] <= hi
        assert plan["snipe_schedule"][0] == list(DEFAULT_SNIPE_GPUS)

        # Verify remote bash script syntax with `bash -n`, HF shard download wiring, and secret hygiene
        script_txt = build_remote_taste_launch_script(dcfg)
        assert "colab stop --all" not in script_txt
        assert "chmod 600" in script_txt
        assert "set -euo pipefail" in script_txt
        assert "snapshot_download" in script_txt
        assert dcfg.hf_shards_prefix in script_txt
        assert 'test -f "$SHARD_DIR/manifest.json"' in script_txt
        assert "--catalog-audio-path" in script_txt
        assert "--push-hf" in script_txt
        sh_path = tmp_path / f"launch_{preset}.sh"
        sh_path.write_text(script_txt, encoding="utf-8")
        res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"bash -n failed: {res.stderr}"

    # Round-1 L4 and T4 must be rejected fail-closed
    with pytest.raises(ValueError):
        run_taste_train_colab(TasteColabConfig(snipe_gpus=("L4", "A100")), dry_run=True)
    with pytest.raises(ValueError):
        run_taste_train_colab(TasteColabConfig(snipe_gpus=("T4",)), dry_run=True)


# ---------------------------------------------------------------------------
# 10. Phase 2 Crucible Session-Geometry Primitives (R1+R2+R3 0-CU Winners)
# ---------------------------------------------------------------------------


def test_crucible_z_step_and_causal_k4_islands_strict_zero_future_leakage() -> None:
    """Perturbing event `t` or `> t` causes exact `0.0` diff & `0.0` grad in `z_step(t)` and islands at step `t`."""
    torch.manual_seed(61)
    B, T, D, cut = 2, 8, 32, 4
    g = torch.Generator().manual_seed(61)
    x1 = F.normalize(torch.randn(B, T, D, generator=g), dim=-1)
    dt1 = 20.0 + 240.0 * torch.rand(B, T, generator=g)
    sb1 = torch.zeros(B, T)
    sb1[:, 0] = 1.0
    sb1[:, 5] = 1.0
    vm = torch.ones(B, T, dtype=torch.bool)

    # Perturb everything at t >= cut (keep sb1[:, cut] untouched when checking z_step[:, cut] boundary flag;
    # perturb sb at > cut for z_step, and ALSO verify islands[:, cut] is invariant even to sb[:, cut]).
    x2 = x1.clone()
    x2[:, cut:] = F.normalize(-5.0 * x2[:, cut:] + 3.0, dim=-1)
    dt2 = dt1.clone()
    dt2[:, cut:] = 9999.0
    sb2 = sb1.clone()
    sb2[:, cut + 1 :] = 1.0 - sb2[:, cut + 1 :]

    g1 = compute_causal_session_geometry(x1, dt1, sb1, vm, return_step_islands=True)
    g2 = compute_causal_session_geometry(x2, dt2, sb2, vm, return_step_islands=True)

    # Step `cut` and all earlier steps `0..cut` must have exact 0.0 diff in z_step and island prototypes
    assert float((g1["z_step"][:, : cut + 1] - g2["z_step"][:, : cut + 1]).abs().max().item()) == 0.0
    assert (
        float((g1["step_island_prototypes"][:, : cut + 1] - g2["step_island_prototypes"][:, : cut + 1]).abs().max().item())
        == 0.0
    )
    assert (
        float((g1["step_island_weights"][:, : cut + 1] - g2["step_island_weights"][:, : cut + 1]).abs().max().item())
        == 0.0
    )
    assert bool(torch.equal(g1["step_island_valid"][:, : cut + 1], g2["step_island_valid"][:, : cut + 1]))

    # Even flipping session_boundary at `cut` itself cannot leak into causal islands at `cut`
    sb3 = sb2.clone()
    sb3[:, cut] = 1.0
    g3 = compute_causal_session_geometry(x2, dt2, sb3, vm, return_step_islands=True)
    assert (
        float((g1["step_island_prototypes"][:, : cut + 1] - g3["step_island_prototypes"][:, : cut + 1]).abs().max().item())
        == 0.0
    )

    # Backward gradient zero-leakage: loss on z_step[:, cut] + islands[:, cut] sends exact 0.0 grad to t >= cut
    x_req = x1.clone().detach().requires_grad_(True)
    gg = compute_causal_session_geometry(x_req, dt1, sb1, vm, return_step_islands=True)
    (gg["z_step"][:, cut].sum() + gg["step_island_prototypes"][:, cut].sum()).backward()
    assert x_req.grad is not None
    assert float(x_req.grad[:, cut:].abs().max().item()) == 0.0
    assert float(x_req.grad[:, :cut].abs().max().item()) > 0.0

    # End-to-end model check: perturbing hist_audio/engagement at >= cut gives exact 0.0 diff at step `cut`
    cfg = TasteXfmrConfig.tiny(dropout=0.0)
    model = UserTasteTransformer(cfg).eval()
    ha1 = _make_random_audio((B, T), seed=62)
    he1 = _make_engagement(B, T, seed=63)
    he1.session_boundary[:, cut] = 0.0
    ha2 = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone(),
        trajectory=ha1.trajectory.clone(),
        dynamics_16=ha1.dynamics_16.clone(),
        stem_active=ha1.stem_active.clone(),
    )
    ha2.stream_compact[:, cut:] = -6.0 * ha2.stream_compact[:, cut:] + 1.5
    he2 = ImplicitEngagement(
        completion_ratio=he1.completion_ratio.clone(),
        play_count=he1.play_count.clone(),
        recency_sec=he1.recency_sec.clone(),
        delta_prev_sec=he1.delta_prev_sec.clone(),
        session_boundary=he1.session_boundary.clone(),
    )
    he2.delta_prev_sec[:, cut:] = 8888.0
    he2.completion_ratio[:, cut:] = 0.05
    he2.session_boundary[:, cut + 1 :] = 1.0

    with torch.no_grad():
        e1 = model.encode_history_causal(ha1, he1, vm, return_step_islands=True)
        e2 = model.encode_history_causal(ha2, he2, vm, return_step_islands=True)
        assert float((e1["z_step"][:, : cut + 1] - e2["z_step"][:, : cut + 1]).abs().max().item()) == 0.0
        assert (
            float((e1["step_island_prototypes"][:, : cut + 1] - e2["step_island_prototypes"][:, : cut + 1]).abs().max().item())
            == 0.0
        )

        # Right-padding invariance: masking trailing slots >= cut matches exact prefix_len=cut
        vm_pad = vm.clone()
        vm_pad[:, cut:] = False
        cat = _make_random_audio((5,), seed=64)
        out_pad = model(ha2, he2, vm_pad, cand_audio=cat)
        out_pfx = model(ha1, he1, vm, cand_audio=cat, prefix_len=cut)
        for key in ("z_step_final", "mu_sess_final", "island_prototypes", "logits"):
            assert float((out_pad[key] - out_pfx[key]).abs().max().item()) <= 1e-6


def test_crucible_smooth_monotone_tail_guard_extreme_r_fp32_and_bf16() -> None:
    """Guarantee `d logit / d p_long >= 0.05 > 0` across extreme `r in [-100, +100]` in `fp32` and `bf16`."""
    r_grid = torch.tensor(
        [-100.0, -50.0, -10.0, -2.0, -0.5, 0.0, 0.5, 2.0, 10.0, 50.0, 100.0],
        dtype=torch.float32,
    )
    z_step = torch.tensor([[0.6, 0.8, 0.4, 1.2], [-0.2, 0.5, -0.3, 3.0]], dtype=torch.float32)

    for dtype in (torch.float32, torch.bfloat16):
        cfg = TasteXfmrConfig.tiny()
        head = CrucibleSessionScoringHead(cfg).to(dtype=dtype)

        # Check default init AND adversarial extreme parameter regimes (huge w_or, very negative raw_w_p)
        for raw_wp_val, raw_wor_val in ((None, None), (-50.0, 50.0), (5.0, 25.0), (0.0, 10.0)):
            if raw_wp_val is not None:
                with torch.no_grad():
                    head.raw_w_p.fill_(raw_wp_val)
                    head.raw_w_or.fill_(raw_wor_val)

            p_long = torch.linspace(-3.0, 3.0, r_grid.numel(), dtype=dtype).unsqueeze(0).expand(2, -1).clone().requires_grad_(True)
            r_in = r_grid.to(dtype=dtype).unsqueeze(0).expand(2, -1)
            z_in = z_step.to(dtype=dtype)

            fused, slope_p = head.combine_long_and_session(p_long, r_in, z_in)
            assert fused.dtype == dtype
            assert torch.all(torch.isfinite(fused))
            assert torch.all(torch.isfinite(slope_p))
            assert float(slope_p.float().min().item()) >= 0.05 - 1e-6

            grad_p = torch.autograd.grad(fused.sum(), p_long)[0]
            assert torch.all(torch.isfinite(grad_p))
            min_dp = float(grad_p.float().min().item())
            assert min_dp >= 0.05 - 1e-6, f"Tail guard violated in {dtype} (raw_w_p={raw_wp_val}, raw_w_or={raw_wor_val}): min d/dp={min_dp}"

            # Direct finite-difference monotonicity check across r in [-100, +100]
            # (step=10.0 ensures delta >= 0.5 exceeds bf16 7-bit mantissa ULP=0.25 at |f|=50)
            with torch.no_grad():
                p_lo = torch.full((2, r_grid.numel()), -5.0, dtype=dtype)
                p_hi = torch.full((2, r_grid.numel()), 5.0, dtype=dtype)
                f_lo, _ = head.combine_long_and_session(p_lo, r_in, z_in)
                f_hi, _ = head.combine_long_and_session(p_hi, r_in, z_in)
                assert torch.all(f_hi > f_lo)


def test_crucible_dormant_masked_k4_islands_semantics() -> None:
    """Active session island is softly masked out (`1 - softmax(beta * <mu_sess, island_k>)`) to surface dormant islands."""
    D = 16
    eye = torch.eye(D, dtype=torch.float32)
    # 2 equal-occupancy orthogonal islands: k=0 (dormant e_0), k=1 (active session e_1)
    isl_c = torch.zeros(1, 4, D)
    isl_c[0, 0] = eye[0]
    isl_c[0, 1] = eye[1]
    isl_pi = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
    isl_val = torch.tensor([[True, True, False, False]])
    mu_sess = eye[1].unsqueeze(0)  # Active session aligns with Island 1

    # Candidate 0 matches dormant Island 0; Candidate 1 matches active Island 1; Candidate 2 orthogonal
    cand_vecs = torch.stack([eye[0], eye[1], eye[2]], dim=0)  # (3, D)

    head_masked = CrucibleSessionScoringHead(TasteXfmrConfig.tiny(island_dormant_mask=True))
    head_unmasked = CrucibleSessionScoringHead(TasteXfmrConfig.tiny(island_dormant_mask=False))

    with torch.no_grad():
        sc_m, p_m, dmask = head_masked.compute_dormant_island_score(cand_vecs, mu_sess, isl_c, isl_pi, isl_val)
        sc_u, p_u, _ = head_unmasked.compute_dormant_island_score(cand_vecs, mu_sess, isl_c, isl_pi, isl_val)

    # Dormant mask suppresses active Island 1 and keeps dormant Island 0 high
    assert float(dmask[0, 0].item()) > 0.90
    assert float(dmask[0, 1].item()) < 0.10
    # Dormant-matching candidate beats active-island candidate under dormant masking
    assert float(p_m[0, 0].item()) > float(p_m[0, 1].item()) + 0.05
    assert float(sc_m[0, 0].item()) > float(sc_m[0, 1].item())
    # Without dormant masking, equal-occupancy orthogonal islands score identically
    assert abs(float(p_u[0, 0].item()) - float(p_u[0, 1].item())) <= 1e-6


def test_crucible_ood_sanitization_nan_inf_zero_norm_single_track_and_session_reset() -> None:
    """Verify OOD `NaN`/`±inf` on `dt_prev`/`completion_ratio`, zero-norm vectors, `T=1`, and session boundary resets."""
    torch.manual_seed(71)

    # 1. Explicit session_boundary == 1.0 reset & zero-fill at t=0,1
    B, T, D = 1, 6, 16
    eye = torch.eye(D, dtype=torch.float32)
    vecs = torch.stack([eye[0], eye[1], eye[2], eye[3], eye[4], eye[5]], dim=0).unsqueeze(0)
    dt = torch.tensor([[float("nan"), 60.0, 120.0, float("inf"), float("-inf"), 90.0]], dtype=torch.float32)
    sb = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    vm = torch.ones(B, T, dtype=torch.bool)

    geom = compute_causal_session_geometry(vecs, dt, sb, vm, return_step_islands=True)
    z = geom["z_step"][0]  # (6, 4)
    assert torch.all(torch.isfinite(z))
    # t=0: exact zero-fill
    assert torch.all(z[0] == 0.0)
    # t=1: sess_len=1 -> c_x1_x2 == 0 and log_dt == 0
    assert float(z[1, 0].item()) == 0.0
    assert float(z[1, 3].item()) == 0.0
    # t=3: session_boundary == 1.0 -> exact session reset to [0, 0, 0, 0]
    assert torch.all(z[3] == 0.0)
    # t=4: first step after reset (sess_len=1) -> c_x1_x2 == 0 and log_dt == 0
    assert float(z[4, 0].item()) == 0.0
    assert float(z[4, 3].item()) == 0.0
    # t=5: sess_len=2 with sanitized dt[4] = -inf -> 0.0 -> log_dt == 0.0, finite!
    assert float(z[5, 3].item()) == 0.0

    # 2. Zero-norm vectors in compute_causal_session_geometry (finite forward + backward)
    zero_vecs = torch.zeros((2, 4, D), dtype=torch.float32, requires_grad=True)
    gz = compute_causal_session_geometry(
        zero_vecs,
        torch.tensor([[float("nan"), float("inf"), float("-inf"), -10.0]] * 2),
        torch.tensor([[1.0, float("nan"), float("inf"), float("-inf")]] * 2),
        torch.ones(2, 4, dtype=torch.bool),
    )
    for val in gz.values():
        if val.is_floating_point():
            assert torch.all(torch.isfinite(val))
    (gz["z_step"].sum() + gz["mu_sess_final"].sum() + gz["island_prototypes"].sum()).backward()
    assert zero_vecs.grad is not None and torch.all(torch.isfinite(zero_vecs.grad))

    # 3. Full model end-to-end OOD (NaN/±inf dt_prev & completion_ratio, zero-norm audio, T=1) in fp32 & bf16
    for dtype in (torch.float32, torch.bfloat16):
        cfg = TasteXfmrConfig.tiny(dropout=0.0)
        model = UserTasteTransformer(cfg).to(dtype=dtype)
        model.set_catalog_mean(torch.ones(cfg.d_section))

        # Case A: T=1 single-track session with NaN/±inf engagement
        ha_single = _make_random_audio((2, 1), seed=72, dtype=dtype)
        he_single = ImplicitEngagement(
            completion_ratio=torch.tensor([[float("nan")], [float("inf")]], dtype=dtype),
            play_count=torch.tensor([[float("-inf")], [float("nan")]], dtype=dtype),
            recency_sec=torch.tensor([[float("inf")], [float("-inf")]], dtype=dtype),
            delta_prev_sec=torch.tensor([[float("nan")], [float("inf")]], dtype=dtype),
            session_boundary=torch.tensor([[1.0], [float("nan")]], dtype=dtype),
        )
        hm_single = torch.ones(2, 1, dtype=torch.bool)
        ca = _make_random_audio((2, 4), seed=73, dtype=dtype)
        out_s = model(ha_single, he_single, hm_single, cand_audio=ca)
        assert torch.all(torch.isfinite(out_s["logits"]))
        assert torch.all(torch.isfinite(out_s["z_step"]))
        assert torch.all(out_s["island_scores"] == 0.0)  # Single island => no dormant islands
        out_s["logits"].float().sum().backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad)), f"Non-finite T=1 OOD grad in {name} ({dtype})"

        # Case B: Zero-norm audio + NaN/±inf dt_prev & completion_ratio on multi-step sequence
        model.zero_grad(set_to_none=True)
        ha_zero = TrackAudioFeatures(
            stream_compact=torch.zeros(2, 5, 5, 6, 256, dtype=dtype),
            trajectory=torch.zeros(2, 5, 6, dtype=dtype),
            dynamics_16=torch.zeros(2, 5, 16, dtype=dtype),
            stem_active=torch.zeros(2, 5, 6, 4, dtype=dtype),
        )
        he_ood = ImplicitEngagement(
            completion_ratio=torch.tensor(
                [[float("nan"), float("-inf"), float("inf"), -0.5, 2.5]] * 2, dtype=dtype
            ),
            play_count=torch.tensor([[1.0, float("nan"), float("inf"), -2.0, 3.0]] * 2, dtype=dtype),
            recency_sec=torch.tensor([[600.0, float("inf"), float("nan"), -5.0, 10.0]] * 2, dtype=dtype),
            delta_prev_sec=torch.tensor([[float("nan"), float("inf"), float("-inf"), -30.0, 120.0]] * 2, dtype=dtype),
            session_boundary=torch.tensor([[1.0, 0.0, 1.0, float("nan"), 0.0]] * 2, dtype=dtype),
        )
        hm_ood = torch.ones(2, 5, dtype=torch.bool)
        out_z = model(ha_zero, he_ood, hm_ood, cand_audio=ca)
        assert torch.all(torch.isfinite(out_z["logits"]))
        out_z["logits"].float().sum().backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad)), f"Non-finite zero-norm OOD grad in {name} ({dtype})"


def test_crucible_catmean_neg_only_sign_invariant_zero_effect_and_fit() -> None:
    """Verify `CatMean_neg_only`: non-trainable buffer, exact zero-effect when unset, strictly `<= 0` weight."""
    torch.manual_seed(81)
    cfg = TasteXfmrConfig.tiny(dropout=0.0)
    model = UserTasteTransformer(cfg).eval()
    assert model.crucible_head is not None

    # Registered non-trainable buffer, zero-initialized by default
    buffers = dict(model.named_buffers())
    params = dict(model.named_parameters())
    assert "catalog_mean" in buffers
    assert "catalog_mean" not in params
    assert model.catalog_mean is not None
    assert model.catalog_mean.requires_grad is False
    assert torch.all(model.catalog_mean == 0.0)

    # Strictly non-positive anti-hubness weight `-softplus(raw_w_hub) <= 0` for all parameter values
    for val in (-50.0, -10.0, -3.0, 0.0, 3.0, 10.0, 50.0):
        with torch.no_grad():
            model.crucible_head.raw_w_hub.fill_(val)
        w = float(model.crucible_head.hub_weight.item())
        assert w <= 0.0, f"hub_weight must be <= 0, got {w} at raw_w_hub={val}"

    # Exact zero-effect when catalog_mean is unset (even for large raw_w_hub)
    batch = make_synthetic_taste_batch(cfg, batch_size=2, hist_len=6, n_candidates=5, seed=82)
    with torch.no_grad():
        model.crucible_head.raw_w_hub.fill_(-3.0)
        out_a = model(batch["hist_audio"], batch["hist_engagement"], batch["hist_mask"], cand_audio=batch["cand_audio"])
        model.crucible_head.raw_w_hub.fill_(10.0)
        out_b = model(batch["hist_audio"], batch["hist_engagement"], batch["hist_mask"], cand_audio=batch["cand_audio"])
        assert torch.all(out_a["hub_penalty"] == 0.0)
        assert torch.all(out_b["hub_penalty"] == 0.0)
        assert float((out_a["logits"] - out_b["logits"]).abs().max().item()) == 0.0

    # Fit strictly on train catalog tracks; hubs get strictly negative penalty, orthogonal tracks get 0.0
    train_cat = _make_random_audio((16,), seed=83)
    fitted = model.fit_catalog_mean(train_cat, batch_size=8)
    assert abs(float(fitted.norm().item()) - 1.0) <= 1e-5

    # Construct a hub candidate aligned with catalog_mean and a peripheral orthogonal candidate
    hub_dir = model.catalog_mean.detach().clone()
    ortho = torch.randn_like(hub_dir)
    ortho = F.normalize(ortho - torch.dot(ortho, hub_dir) * hub_dir, dim=-1)
    K, Ds = cfg.temporal_k, cfg.d_section
    cand_sec = torch.stack([hub_dir.expand(K, Ds), ortho.expand(K, Ds)], dim=0)  # (2, K, Ds)
    with torch.no_grad():
        model.crucible_head.raw_w_hub.fill_(0.0)  # -softplus(0) = -ln(2) < 0
        ustate = model.encode_user_state(batch["hist_audio"], batch["hist_engagement"], batch["hist_mask"])
        scored = model.score_candidate_sections(ustate, cand_sec)
        assert torch.all(scored["hub_penalty"][:, 0] < -0.5)
        assert float(scored["hub_penalty"][:, 1].abs().max().item()) <= 1e-5

    # Resetting catalog_mean to None restores exact zero-effect
    model.set_catalog_mean(None)
    assert torch.all(model.catalog_mean == 0.0)


def test_crucible_fp32_bf16_zero_dead_params_and_exact_legacy_parity() -> None:
    """Verify 100% finite grads (0.0% dead params) in fp32 & bf16, and exact legacy parity when disabled."""
    # 1. Zero dead params in both fp32 and bf16 with all 4 Phase-2 primitives active
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(91)
        cfg = TasteXfmrConfig.tiny(dropout=0.0)
        model = UserTasteTransformer(cfg).to(dtype=dtype)
        # Populate catalog_mean on train-only synthetic tracks so raw_w_hub receives live gradient too
        model.fit_catalog_mean(_make_random_audio((12,), seed=92, dtype=dtype))

        batch = make_synthetic_taste_batch(cfg, batch_size=4, hist_len=8, n_candidates=8, dtype=dtype, seed=93)
        out = model(
            batch["hist_audio"],
            batch["hist_engagement"],
            batch["hist_mask"],
            cand_audio=batch["cand_audio"],
        )
        assert out["logits"].dtype == dtype
        assert torch.all(torch.isfinite(out["logits"]))
        crit = TasteXfmrLoss()
        loss, metrics = crit(out, batch["pos_mask"], skip_cand_mask=batch["skip_cand_mask"])
        assert torch.isfinite(loss)
        assert metrics["min_monotone_p_slope"] >= 0.05 - 1e-6
        loss.backward()

        nh = assert_neural_health(model, max_dead_grad_frac=0.01)
        assert nh["passed"] is True
        assert nh["unconnected_tensor_frac"] == 0.0
        if dtype == torch.float32:
            assert nh["dead_elem_frac"] == 0.0, f"Expected 0.0% dead params in fp32, got {nh}"
        else:
            assert nh["dead_elem_frac"] < 0.005, f"Unexpected bf16 dead grad frac: {nh}"

        # Every Phase-2 Crucible parameter must have exact 0.0% dead elements in both fp32 and bf16
        crucible_params = [
            (n, p)
            for n, p in model.named_parameters()
            if n.startswith("crucible_head.") or "step_coherence_" in n
        ]
        assert len(crucible_params) > 0
        for name, p in crucible_params:
            assert p.grad is not None, f"Crucible param {name} unconnected in {dtype}"
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad in {name} ({dtype})"
            assert int((p.grad == 0.0).sum().item()) == 0, f"Dead grad element in {name} ({dtype})"

    # 2. Exact legacy parity when all 4 Phase-2 config flags are disabled
    torch.manual_seed(95)
    legacy_cfg = TasteXfmrConfig.tiny(
        dropout=0.0,
        use_step_coherence=False,
        use_monotone_tail_guard=False,
        use_causal_taste_islands=False,
        use_catalog_mean_center=False,
    )
    m_leg = UserTasteTransformer(legacy_cfg).eval()
    assert m_leg.crucible_head is None
    assert m_leg.catalog_mean is None
    assert m_leg.engagement_tokenizer.step_coherence_mlp is None

    batch = make_synthetic_taste_batch(legacy_cfg, batch_size=3, hist_len=6, n_candidates=6, seed=96)
    with torch.no_grad():
        out_leg = m_leg(
            batch["hist_audio"],
            batch["hist_engagement"],
            batch["hist_mask"],
            cand_audio=batch["cand_audio"],
        )
        expected_raw = out_leg["pos_scores"] + out_leg["veto_penalty"]
        assert float((out_leg["raw_scores"] - expected_raw).abs().max().item()) == 0.0
        assert "island_scores" not in out_leg
        assert "hub_penalty" not in out_leg

    # Verify parameter overhead on base & large is tiny (<0.2%)
    base_leg = UserTasteTransformer(
        TasteXfmrConfig.base(
            use_step_coherence=False,
            use_monotone_tail_guard=False,
            use_causal_taste_islands=False,
            use_catalog_mean_center=False,
        )
    ).param_count()
    base_p2 = UserTasteTransformer(TasteXfmrConfig.base()).param_count()
    assert 0 < (base_p2 - base_leg) < 15_000

