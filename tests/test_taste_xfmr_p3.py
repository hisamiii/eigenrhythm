"""Phase 3 Prep (`#581`) CPU-only verification suite for `TasteXfmr`.

Covers:
  1. `small` / `base` / `medium` (10M-30M) presets + all 8 `encoder_v2.2` acoustic heads
     (including `acoustic_mrl_emb`) + `cf_emb` + `v2_suite` NPZ ingestion + `0%-CF` vs `S1+CF`.
  2. Zero-leakage user/track split including `mtt`, `bench_p6`, `ug1k`, `personal`, `sealed_mpd`.
  3. Zero (`0`) `torch._dynamo` graph breaks on compiled SFT & DPO steps + `aot_eager` fullgraph parity.
  4. Vectorized `_foreach_lerp_` EMA exact parity and unwrapped `_orig_mod` handling.
  5. Fail-closed NaN/Inf guards on checkpoints, training loop, and HF namespace isolation.
  6. Null-sanity validation metrics (collapsed constant & NaN/Inf models CANNOT score `1.0`).
  7. Phase 3b `TasteXfmrDPOLoss`: finite grads, exact KL anchor parity (`loss == ln(2)` when
     `policy == ref`), inverse-popularity novelty weight strict monotonicity, implicit skip detector
     (`dt < 0.4 * dur_prev`), and end-to-end SFT -> DPO smoke.
  8. Local apples-to-apples `eval_bridge.py` (`bench_p6` & `ug1k` metrics, `0%-CF` & `S1+CF`).
  9. `--dry-run` checks for `scripts/p9_tastexfmr_worker.py` & `scripts/train_taste_xfmr_colab.py`
     (0 GPU, 0 Colab calls, foreground `--timeout 0`, no L4 round-1, warm-VM preservation, `bash -n`).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from eigenrhythm.taste_xfmr import (
    DEFAULT_P9_HF_CKPT_PREFIX,
    CatalogAudioStore,
    InteractionEvent,
    PackerConfig,
    TasteDPOForwardLossModule,
    TasteForwardLossModule,
    TasteLossConfig,
    TasteModelEMA,
    TasteXfmrConfig,
    TasteXfmrDPOConfig,
    TasteXfmrDPOLoss,
    TasteXfmrLoss,
    TasteXfmrRankerPlugin,
    TrackAudioFeatures,
    UserSequenceRecord,
    UserTasteTransformer,
    ZeroLeakageBlocklist,
    call_taste_forward_loss_module,
    compute_inverse_pop_novelty_weights,
    compute_null_safe_ranking_metrics,
    evaluate_scores_apples_to_apples,
    format_comparison_markdown,
    is_implicit_skip,
    load_tastexfmr_from_checkpoint,
    maybe_compile_taste_module,
    mine_dpo_preference_indices,
    pack_user_sequences,
    save_catalog_audio_npz,
    save_taste_checkpoint,
    score_user_histories_with_tastexfmr,
    validate_p9_hf_ckpt_prefix,
)
from eigenrhythm.taste_xfmr.train import (
    PackedTasteSequenceDataset,
    collate_taste_batch,
    make_synthetic_taste_batch,
)
from scripts.p9_tastexfmr_worker import (
    P9WorkerConfig,
    build_p9_model_config,
    main as worker_main,
    run_dpo_post_training,
    run_p9_worker,
)
from scripts.train_taste_xfmr_colab import (
    TasteColabConfig,
    build_remote_taste_launch_script,
    run_taste_train_colab,
)


def _make_synthetic_v22_catalog(n_items: int = 40, seed: int = 0) -> TrackAudioFeatures:
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = 6
    return TrackAudioFeatures(
        stream_compact=F.normalize(torch.randn((n_items, 5, k, 256), generator=g), dim=-1),
        trajectory=torch.randn((n_items, k), generator=g) * 0.5,
        dynamics_16=torch.randn((n_items, 16), generator=g) * 0.5,
        stem_active=torch.rand((n_items, k, 4), generator=g),
        global_acoustic=F.normalize(torch.randn((n_items, 1536), generator=g), dim=-1),
        acoustic_mrl_emb=F.normalize(torch.randn((n_items, 256), generator=g), dim=-1),
        cf_emb=F.normalize(torch.randn((n_items, 256), generator=g), dim=-1),
    )


def _pack_tiny_shards(tmp_path: Path, *, n_users: int = 24, n_items: int = 40) -> tuple[Path, Path]:
    rng = np.random.default_rng(123)
    records = []
    for u in range(n_users):
        items = rng.choice(n_items, size=10, replace=False).tolist()
        evs = [
            InteractionEvent(
                item_idx=int(it),
                play_count=float(1 + (i % 4)),
                timestamp=float(1_700_000_000 + i * 300),
                completion_ratio=0.10 if i == 1 else 0.92,
            )
            for i, it in enumerate(items)
        ]
        records.append(UserSequenceRecord(user_key=f"p3_user_{u}", source_name="listenbrainz_2026_clean", catalog="p6", events=evs))

    shard_dir = tmp_path / "shards"
    pack_user_sequences(
        records,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            seed=7,
            min_history_len=3,
            max_history_len=16,
            n_targets=1,
            val_user_frac=0.25,
            test_user_frac=0.0,
            n_catalog_items=n_items,
        ),
    )
    cat_path = tmp_path / "catalog_v22.npz"
    save_catalog_audio_npz(cat_path, _make_synthetic_v22_catalog(n_items=n_items, seed=9))
    return shard_dir, cat_path


# ---------------------------------------------------------------------------
# 1. Presets (10M-30M), All 8 encoder_v2.2 Acoustic Heads + cf_emb + v2 NPZ
# ---------------------------------------------------------------------------


def test_presets_10m_to_30m_and_all_v22_heads_plus_cf_toggle(tmp_path: Path) -> None:
    for preset in ("small", "base", "medium"):
        cfg = TasteXfmrConfig.with_v22_heads(preset, include_cf=True, cf_dropout_prob=0.25)
        model = UserTasteTransformer(cfg)
        model.assert_no_item_id_tables()
        n_params = model.param_count()
        assert 10_000_000 <= n_params <= 30_000_000, f"{preset} n_params={n_params}"

    # Verify all 8 encoder_v2.2 acoustic heads + cf_emb ingestion & 0%-CF vs S1+CF delta
    tiny_cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.0)
    model = UserTasteTransformer(tiny_cfg).eval()
    v22_outputs = {
        "stream_compact": F.normalize(torch.randn(2, 4, 5, 6, 256), dim=-1),
        "stem_active": torch.rand(2, 4, 6, 4),
        "dynamics_16": torch.randn(2, 4, 16),
        "trajectory": torch.randn(2, 4, 6),
        "mulan_emb": F.normalize(torch.randn(2, 4, 512), dim=-1),
        "clap2_emb": F.normalize(torch.randn(2, 4, 512), dim=-1),
        "mert_emb": F.normalize(torch.randn(2, 4, 512), dim=-1),
        "acoustic_mrl_emb": F.normalize(torch.randn(2, 4, 256), dim=-1),
        "cf_emb": F.normalize(torch.randn(2, 4, 256), dim=-1),
    }
    taf_cf = TrackAudioFeatures.from_encoder_v2_outputs(
        v22_outputs, include_global_heads=True, include_acoustic_mrl=True, include_cf=True
    )
    taf_0cf = taf_cf.with_cf_zeroed()
    assert taf_cf.global_acoustic is not None and taf_cf.global_acoustic.shape[-1] == 1536
    assert taf_cf.acoustic_mrl_emb is not None and taf_cf.acoustic_mrl_emb.shape[-1] == 256
    assert taf_cf.cf_emb is not None and taf_0cf.cf_emb is None

    sec_cf = model.encode_candidates(taf_cf)
    sec_0cf = model.encode_candidates(taf_0cf)
    assert torch.isfinite(sec_cf).all() and torch.isfinite(sec_0cf).all()
    assert (sec_cf - sec_0cf).abs().max().item() > 1e-4

    # Verify v2_suite-format NPZ loading (N, C=3 chunks -> K=6 chronological sections)
    n = 12
    v2_npz = tmp_path / "v22_suite_catalog.npz"
    np.savez(
        v2_npz,
        keys=np.array([f"track:{i}" for i in range(n)]),
        stream_mix=np.random.randn(n, 3, 256).astype(np.float16),
        stream_stems=np.random.randn(n, 3, 4, 256).astype(np.float16),
        stem_active=np.random.rand(n, 3, 4).astype(np.float16),
        dynamics=np.random.randn(n, 3, 16).astype(np.float16),
        trajectory=np.random.randn(n, 3, 6).astype(np.float16),
        mulan_emb=np.random.randn(n, 3, 512).astype(np.float16),
        clap2_emb=np.random.randn(n, 3, 512).astype(np.float16),
        mert_emb=np.random.randn(n, 3, 512).astype(np.float16),
        acoustic_mrl_emb=np.random.randn(n, 3, 256).astype(np.float16),
        cf_emb=np.random.randn(n, 3, 256).astype(np.float16),
    )
    store = CatalogAudioStore.from_path(v2_npz, temporal_k=6)
    g_s1 = store.gather([0, 1, 2], include_cf=True)
    g_0cf = store.gather([0, 1, 2], include_cf=False)
    assert tuple(g_s1.stream_compact.shape) == (3, 5, 6, 256)
    assert tuple(g_s1.stem_active.shape) == (3, 6, 4)
    assert tuple(g_s1.global_acoustic.shape) == (3, 1536)
    assert tuple(g_s1.acoustic_mrl_emb.shape) == (3, 256)
    assert tuple(g_s1.cf_emb.shape) == (3, 256)
    assert g_0cf.cf_emb is None


# ---------------------------------------------------------------------------
# 2. Zero-Leakage User/Track Split Including MTT, bench_p6, ug1k, personal
# ---------------------------------------------------------------------------


def test_zero_leakage_blocklist_includes_mtt_and_disjoint_user_splits(tmp_path: Path) -> None:
    # Synthetic MTT clip_info_final.csv
    mtt_dir = tmp_path / "academic_suite/mtt"
    mtt_dir.mkdir(parents=True)
    (mtt_dir / "clip_info_final.csv").write_text(
        "clip_id\ttrack_number\ttitle\tartist\talbum\n"
        "1\t1\tNocturne Op 9\tMTT Test Artist\tAlbum\n",
        encoding="utf-8",
    )
    bl = ZeroLeakageBlocklist.from_data_dir(tmp_path, block_mtt_eval_tracks=True)
    blocked, reason = bl.is_track_blocked(artist="MTT Test Artist", title="Nocturne Op 9")
    assert blocked and "blocked_artist" in reason

    # User-disjoint train/val/test split verification
    records = []
    for u in range(40):
        evs = [
            InteractionEvent(item_idx=(u + i) % 30, play_count=2.0, timestamp=float(1000 + i * 60))
            for i in range(6)
        ]
        records.append(UserSequenceRecord(user_key=f"u_{u}", source_name="listenbrainz_2026_clean", catalog="p6", events=evs))
    # Add an explicit MTT-artist event that must be dropped
    records[0].events.append(
        InteractionEvent(item_idx=5, play_count=3.0, timestamp=2000.0, artist="MTT Test Artist", title="Nocturne Op 9")
    )
    out_dir = tmp_path / "packed"
    man = pack_user_sequences(
        records,
        out_dir,
        blocklist=bl,
        cfg=PackerConfig(seed=2026, val_user_frac=0.2, test_user_frac=0.2, n_catalog_items=30),
    )
    assert man["leakage_audit"]["zero_overlap_verified"] is True
    assert sum(man["leakage_audit"]["rejected_events_by_reason"].values()) == 1
    assert man["counts"]["train_users"] > 0 and man["counts"]["val_users"] > 0 and man["counts"]["test_users"] > 0


# ---------------------------------------------------------------------------
# 3. Zero (0) Dynamo Graph Breaks on Compiled SFT & DPO Steps
# ---------------------------------------------------------------------------


def test_zero_dynamo_graph_breaks_and_aot_eager_fullgraph_parity() -> None:
    torch.manual_seed(0)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.25)
    model = UserTasteTransformer(cfg)
    crit = TasteXfmrLoss(TasteLossConfig())
    step_mod = TasteForwardLossModule(model, crit)
    batch = make_synthetic_taste_batch(cfg, batch_size=4, hist_len=8, n_candidates=12, seed=0)
    batch["cand_valid_mask"] = torch.ones_like(batch["pos_mask"], dtype=torch.bool)

    ha, ca, eng = batch["hist_audio"], batch["cand_audio"], batch["hist_engagement"]
    exp = torch._dynamo.explain(step_mod)(
        ha.stream_compact,
        ha.trajectory,
        ha.dynamics_16,
        ha.stem_active,
        ca.stream_compact,
        ca.trajectory,
        ca.dynamics_16,
        ca.stem_active,
        eng.completion_ratio,
        eng.play_count,
        eng.recency_sec,
        eng.delta_prev_sec,
        eng.session_boundary,
        batch["hist_mask"],
        batch["pos_mask"],
        cand_valid_mask=batch["cand_valid_mask"],
        skip_cand_mask=batch["skip_cand_mask"],
        hist_global_acoustic=ha.global_acoustic,
        cand_global_acoustic=ca.global_acoustic,
        hist_acoustic_mrl_emb=ha.acoustic_mrl_emb,
        cand_acoustic_mrl_emb=ca.acoustic_mrl_emb,
        hist_cf_emb=ha.cf_emb,
        cand_cf_emb=ca.cf_emb,
    )
    assert exp.graph_break_count == 0, f"Expected 0 graph breaks, got {exp.graph_break_count}: {exp.break_reasons}"
    assert exp.graph_count == 1

    # Verify fullgraph=True forward+backward execution via aot_eager backend on CPU
    model.eval()
    cfg_nodrop = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.0)
    m_det = UserTasteTransformer(cfg_nodrop)
    sm_det = TasteForwardLossModule(m_det, TasteXfmrLoss(TasteLossConfig()))
    eager_loss = call_taste_forward_loss_module(sm_det, batch)
    compiled = maybe_compile_taste_module(sm_det, enable_compile=True, fullgraph=True, backend="aot_eager")
    comp_loss = call_taste_forward_loss_module(compiled, batch)
    assert torch.isfinite(comp_loss)
    assert abs(float(eager_loss.item()) - float(comp_loss.item())) <= 1e-4
    comp_loss.backward()
    grads_ok = [p.grad for p in m_det.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads_ok) > 0 and all(torch.isfinite(g).all() for g in grads_ok)

    # Also verify TasteXfmrDPOLoss(return_metrics=False) has 0 dynamo graph breaks
    dpo_loss = TasteXfmrDPOLoss(TasteXfmrDPOConfig())
    sw = torch.randn(4, requires_grad=True)
    sl = torch.randn(4, requires_grad=True)
    rw = torch.randn(4)
    rl = torch.randn(4)
    pop = torch.tensor([1e-4, 1e-3, 1e-2, 5e-2])
    vm = torch.ones(4, dtype=torch.bool)
    exp_dpo = torch._dynamo.explain(lambda a, b, c, d, p, m: dpo_loss(a, b, c, d, chosen_pop=p, pair_valid_mask=m, return_metrics=False)[0])(
        sw, sl, rw, rl, pop, vm
    )
    assert exp_dpo.graph_break_count == 0


# ---------------------------------------------------------------------------
# 4. Vectorized _foreach_lerp_ EMA Parity
# ---------------------------------------------------------------------------


def test_foreach_lerp_ema_exact_parity() -> None:
    torch.manual_seed(11)
    model = UserTasteTransformer(TasteXfmrConfig.tiny())
    ema = TasteModelEMA(model, decay=0.99)
    init_shadow = {k: v.clone() for k, v in ema.shadow.items()}

    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.25)

    ema.update(model)
    eff_decay = min(0.99, 2.0 / 11.0)
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            expected = init_shadow[k] * eff_decay + v.float() * (1.0 - eff_decay)
            assert torch.allclose(ema.shadow[k], expected, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Fail-Closed NaN/Inf Guard & HF Namespace Isolation
# ---------------------------------------------------------------------------


def test_fail_closed_nan_guard_blocks_checkpoint_and_hf_namespace_isolation(tmp_path: Path) -> None:
    model = UserTasteTransformer(TasteXfmrConfig.tiny())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ema = TasteModelEMA(model, decay=0.99)

    # Corrupt a weight with NaN -> save_taste_checkpoint MUST raise before writing file
    with torch.no_grad():
        next(model.parameters()).view(-1)[0] = float("nan")
    bad_ckpt = tmp_path / "should_not_exist.pt"
    with pytest.raises(RuntimeError, match="Fail-closed NaN/Inf guard"):
        save_taste_checkpoint(bad_ckpt, model=model, optimizer=opt, ema=ema, step=1)
    assert not bad_ckpt.exists()

    # Restore model finite, corrupt EMA shadow with Inf -> MUST also raise before writing
    model_ok = UserTasteTransformer(TasteXfmrConfig.tiny())
    ema_bad = TasteModelEMA(model_ok, decay=0.99)
    first_key = next(k for k, v in ema_bad.shadow.items() if v.is_floating_point())
    ema_bad.shadow[first_key].view(-1)[0] = float("inf")
    with pytest.raises(RuntimeError, match="Fail-closed NaN/Inf guard"):
        save_taste_checkpoint(bad_ckpt, model=model_ok, optimizer=opt, ema=ema_bad, step=2)
    assert not bad_ckpt.exists()

    # HF namespace isolation
    assert validate_p9_hf_ckpt_prefix(DEFAULT_P9_HF_CKPT_PREFIX) == "p9_tastexfmr_checkpoints"
    for forbidden in ("", "wave3_v2_checkpoints", "wave3_v22_checkpoints", "wave3_v22_checkpoints/sub", "wave3_pack"):
        with pytest.raises(ValueError):
            validate_p9_hf_ckpt_prefix(forbidden)


# ---------------------------------------------------------------------------
# 6. Null-Sanity Validation Metrics (Collapsed & NaN Models Cannot Score 1.0)
# ---------------------------------------------------------------------------


def test_null_sanity_val_metrics_prevent_collapsed_or_nan_inflation() -> None:
    n_u, c = 16, 128
    pos_mask = np.zeros((n_u, c), dtype=bool)
    pos_mask[:, 0] = True  # adversarial placement at index 0 (matches PackedTasteSequenceDataset)
    cand_mask = np.ones((n_u, c), dtype=bool)

    # 1. Collapsed all-zero scores MUST NOT score 1.0
    m_zero = compute_null_safe_ranking_metrics(np.zeros((n_u, c)), pos_mask, cand_mask)
    assert m_zero["nonfinite_logits"] is False
    assert abs(m_zero["roc_auc"] - 0.5) < 1e-12
    assert m_zero["ndcg@20"] < 0.15
    assert abs(m_zero["hit@20"] - (20.0 / c)) < 1e-6
    assert m_zero["mrr"] < 0.10

    # 2. Constant non-zero scores MUST yield identical random baseline
    m_const = compute_null_safe_ranking_metrics(np.full((n_u, c), 7.5), pos_mask, cand_mask)
    assert abs(m_const["roc_auc"] - 0.5) < 1e-12
    assert abs(m_const["ndcg@20"] - m_zero["ndcg@20"]) < 1e-12

    # 3. NaN / Inf logits MUST fail closed (0.0 ranking, 0.5 ROC-AUC, nonfinite_logits=True)
    sc_nan = np.zeros((n_u, c))
    sc_nan[0, 5] = np.nan
    m_nan = compute_null_safe_ranking_metrics(sc_nan, pos_mask, cand_mask)
    assert m_nan["nonfinite_logits"] is True
    assert m_nan["ndcg@20"] == 0.0 and m_nan["hit@20"] == 0.0 and m_nan["mrr"] == 0.0 and m_nan["roc_auc"] == 0.5

    # 4. Perfect untied ranking MUST score exact 1.0
    sc_perf = np.linspace(0.0, -10.0, c)[None, :].repeat(n_u, axis=0)
    m_perf = compute_null_safe_ranking_metrics(sc_perf, pos_mask, cand_mask)
    assert m_perf["nonfinite_logits"] is False
    assert abs(m_perf["ndcg@20"] - 1.0) < 1e-12
    assert abs(m_perf["hit@20"] - 1.0) < 1e-12
    assert abs(m_perf["mrr"] - 1.0) < 1e-12
    assert abs(m_perf["roc_auc"] - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 7. Phase 3b TasteXfmrDPOLoss: Finite Grads, KL Anchor Parity, Novelty Monotonicity
# ---------------------------------------------------------------------------


def test_dpo_loss_finite_grads_kl_anchor_parity_and_novelty_monotonicity() -> None:
    dpo_cfg = TasteXfmrDPOConfig(beta=0.1, kl_anchor_weight=0.25, novelty_alpha=0.5, normalize_novelty_weights=False)
    crit = TasteXfmrDPOLoss(dpo_cfg)

    # 1. Exact KL anchor parity: when policy == ref, kl == 0 and dpo loss == ln(2)
    ref_logits = torch.randn(6, 16)
    pol_logits = ref_logits.clone().detach().requires_grad_(True)
    ref_w, ref_l = ref_logits[:, 0], ref_logits[:, 1]
    pol_w, pol_l = pol_logits[:, 0], pol_logits[:, 1]
    loss_eq, m_eq = crit(
        pol_w,
        pol_l,
        ref_w,
        ref_l,
        policy_logits_full=pol_logits,
        ref_logits_full=ref_logits,
        return_metrics=True,
    )
    assert abs(m_eq["loss_kl"]) < 1e-7
    assert abs(m_eq["loss_dpo"] - math.log(2.0)) < 1e-6
    assert abs(float(loss_eq.item()) - math.log(2.0)) < 1e-6

    # 2. Finite gradients when policy diverges from ref
    pol_logits_2 = (ref_logits + 0.3 * torch.randn_like(ref_logits)).detach().requires_grad_(True)
    chosen_pop = torch.tensor([1e-5, 1e-4, 5e-4, 1e-3, 1e-2, 5e-2])
    loss_2, m_2 = crit(
        pol_logits_2[:, 0],
        pol_logits_2[:, 1],
        ref_w,
        ref_l,
        chosen_pop=chosen_pop,
        policy_logits_full=pol_logits_2,
        ref_logits_full=ref_logits,
        return_metrics=True,
    )
    assert torch.isfinite(loss_2) and m_2["loss_kl"] > 0.0
    loss_2.backward()
    assert pol_logits_2.grad is not None and torch.isfinite(pol_logits_2.grad).all()
    assert pol_logits_2.grad.abs().sum().item() > 0.0

    # 3. Inverse-popularity novelty weight strict monotonicity + NaN/negative sanitization
    pops = torch.tensor([1e-4, 5e-4, 1e-3, 5e-3, 1e-2], dtype=torch.float32)
    w = compute_inverse_pop_novelty_weights(pops, alpha=0.5, pop_ref=1e-3, min_weight=0.1, max_weight=10.0)
    assert torch.isfinite(w).all() and (w > 0).all()
    assert torch.all(w[:-1] > w[1:]), f"Expected strict monotone decreasing weights, got {w.tolist()}"
    w_ood = compute_inverse_pop_novelty_weights(torch.tensor([float("nan"), -1.0, float("inf")]))
    assert torch.isfinite(w_ood).all() and torch.allclose(w_ood, torch.ones_like(w_ood))

    # 4. Implicit skip rule: dt < 0.4 * dur_prev
    dt = np.array([10.0, 79.9, 80.0, 120.0, -5.0, np.nan])
    dur = np.array([200.0, 200.0, 200.0, 200.0, 200.0, 200.0])
    sk = is_implicit_skip(dt, dur, skip_dt_ratio=0.4)
    assert sk.tolist() == [True, True, False, False, False, False]

    # 5. Preference miner prioritizes implicit skip > high-pop trap > hard negative
    pos_m = torch.zeros(2, 5, dtype=torch.bool)
    pos_m[:, 0] = True
    skip_m = torch.zeros(2, 5, dtype=torch.bool)
    skip_m[0, 3] = True
    cand_pop = torch.tensor([[0.01, 0.02, 0.90, 0.05, 0.03], [0.01, 0.02, 0.95, 0.05, 0.03]])
    mined = mine_dpo_preference_indices(torch.zeros(2, 5), pos_m, skip_cand_mask=skip_m, cand_pop=cand_pop)
    assert int(mined["rejected_idx"][0].item()) == 3  # implicit skip prioritized on row 0
    assert int(mined["rejected_idx"][1].item()) == 2  # high-pop trap prioritized on row 1


def test_p9_worker_end_to_end_sft_and_dpo_smoke(tmp_path: Path) -> None:
    shard_dir, cat_path = _pack_tiny_shards(tmp_path, n_users=24, n_items=40)
    work_dir = tmp_path / "p9_work"
    wcfg = P9WorkerConfig(
        preset="tiny",
        v22_all_heads=True,
        cf_mode="s1_cf",
        shard_dir=str(shard_dir),
        catalog_audio_path=str(cat_path),
        work_dir=str(work_dir),
        batch_size=8,
        hist_len=8,
        n_candidates=12,
        steps=2,
        warmup_steps=1,
        use_bf16=False,
        use_compile=False,
        eval_every=2,
        ckpt_every=2,
        log_every=1,
        run_preflight=True,
        preflight_seconds=0.05,
        min_mfu_pct=0.0,
        push_hf=False,
        device="cpu",
        enable_dpo=True,
        dpo_steps=2,
        dpo_warmup_steps=1,
        dpo_eval_every=2,
    )
    res = run_p9_worker(wcfg, dry_run=False)
    assert res["sft"]["steps_completed"] == 2
    assert len(res["sft"]["eval_history"]) == 1
    ev = res["sft"]["eval_history"][0]
    for k in ("bits_per_play", "ndcg@20", "hit@20", "mrr", "roc_auc"):
        assert k in ev and math.isfinite(float(ev[k]))
    assert res["dpo"] is not None
    assert res["dpo"]["steps_completed"] == 2
    assert Path(res["dpo"]["ckpt_dpo_latest"]).is_file()


# ---------------------------------------------------------------------------
# 8. Local Apples-to-Apples Eval Bridge (`0%-CF` & `S1+CF`)
# ---------------------------------------------------------------------------


def test_eval_bridge_apples_to_apples_0pct_cf_and_s1_cf(tmp_path: Path) -> None:
    torch.manual_seed(21)
    n_cat = 32
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.0)
    model = UserTasteTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ema = TasteModelEMA(model, decay=0.99)
    ckpt_p = save_taste_checkpoint(tmp_path / "ckpt_best.pt", model=model, optimizer=opt, ema=ema, step=10)

    loaded = load_tastexfmr_from_checkpoint(ckpt_p, use_ema=True, device="cpu")
    store = CatalogAudioStore.from_track_audio_features(_make_synthetic_v22_catalog(n_items=n_cat, seed=5))

    rng = np.random.default_rng(7)
    val_hists = [(rng.choice(n_cat, size=5, replace=False).tolist(), [2.0] * 5) for _ in range(6)]
    test_hists = [(rng.choice(n_cat, size=5, replace=False).tolist(), [3.0] * 5) for _ in range(8)]

    val_cm = np.ones((6, n_cat), dtype=bool)
    val_pm = np.zeros((6, n_cat), dtype=bool)
    val_pm[np.arange(6), rng.integers(0, n_cat, size=6)] = True

    test_cm = np.ones((8, n_cat), dtype=bool)
    test_pm = np.zeros((8, n_cat), dtype=bool)
    test_pm[np.arange(8), rng.integers(0, n_cat, size=8)] = True

    arts = np.arange(n_cat, dtype=np.int64) // 2
    pop = np.linspace(1.0, 50.0, n_cat)

    mode_out = {}
    for mode, inc_cf in (("0pct_cf", False), ("s1_cf", True)):
        val_sc, _ = score_user_histories_with_tastexfmr(loaded, store, val_hists, include_cf=inc_cf, hist_len=8, batch_size=4)
        test_sc, lat_ms = score_user_histories_with_tastexfmr(loaded, store, test_hists, include_cf=inc_cf, hist_len=8, batch_size=4)
        assert val_sc.shape == (6, n_cat) and test_sc.shape == (8, n_cat)
        assert np.all(np.isfinite(test_sc)) and lat_ms >= 0.0
        mode_out[mode] = evaluate_scores_apples_to_apples(
            val_scores=val_sc,
            val_pos_mask=val_pm,
            val_cand_mask=val_cm,
            test_scores=test_sc,
            test_pos_mask=test_pm,
            test_cand_mask=test_cm,
            track_artist_id=arts,
            pop_prior=pop,
            ultra_user_mask=np.array([True, True, True, True, False, False, False, False]),
            indie_user_mask=np.array([False, False, False, False, True, True, True, True]),
            latency_ms=lat_ms,
        )
        for req_k in (
            "bits_per_play",
            "bits_saved_vs_uniform",
            "bits_saved_vs_pop",
            "ndcg@20_cap2",
            "ndcg@20_peak",
            "hit@20_cap2",
            "recall@100_cap2",
            "mrr_cap2",
            "roc_auc",
            "ultra_underground_ndcg@20_peak",
            "indie_underground_ndcg@20_peak",
        ):
            assert req_k in mode_out[mode] and math.isfinite(float(mode_out[mode][req_k]))

    # 0%-CF and S1+CF must produce distinct scores on a CF-enabled model
    md = format_comparison_markdown({"bench_p6": {"benchmark": "bench_p6", "modes": mode_out}})
    assert "TasteXfmr (0%-CF)" in md and "TasteXfmr (S1+CF)" in md


# ---------------------------------------------------------------------------
# 9. --dry-run Launcher & Worker Checks (0 GPU, 0 Colab, 0 HF, Foreground --timeout 0)
# ---------------------------------------------------------------------------


def test_worker_and_colab_launcher_dry_run_invariants(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Worker CLI --dry-run for small, base, medium (SFT default + --enable-dpo)
    for preset in ("small", "base", "medium"):
        rc = worker_main(["--preset", preset, "--dry-run"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["dry_run"] is True
        assert payload["enable_dpo"] is False
        assert payload["zero_item_id_tables"] is True
        assert payload["hf_ckpt_prefix"] == "p9_tastexfmr_checkpoints"
        assert 10_000_000 <= payload["n_params"] <= 30_000_000

    rc_dpo = worker_main(["--preset", "small", "--enable-dpo", "--cf-mode", "0pct_cf", "--dry-run"])
    assert rc_dpo == 0
    payload_dpo = json.loads(capsys.readouterr().out)
    assert payload_dpo["enable_dpo"] is True
    assert payload_dpo["dpo_cfg"]["skip_dt_ratio"] == pytest.approx(0.40)
    assert payload_dpo["model_cfg"]["cf_dim"] == 0

    # 2. Colab launcher --dry-run invariants (foreground --timeout 0, isolated HF prefix, no L4 round-1, bash -n)
    calls: list[tuple] = []

    def _forbid(*args, **kwargs):
        calls.append(args)
        raise AssertionError("dry_run must NEVER invoke Colab CLI")

    dcfg = TasteColabConfig(preset="small", enable_dpo=True)
    plan = run_taste_train_colab(dcfg, dry_run=True, colab_fn=_forbid)
    assert len(calls) == 0
    assert plan["execution_mode"] == "foreground_timeout_0"
    assert plan["heartbeat_interval_s"] <= 60.0
    assert plan["round1_has_l4"] is False
    assert plan["stop_on_exception"] is False
    assert plan["stop_on_done"] is False
    assert plan["hf_ckpt_prefix"] == "p9_tastexfmr_checkpoints"
    assert plan["enable_dpo"] is True

    script_txt = build_remote_taste_launch_script(dcfg)
    assert "p9_tastexfmr_worker.py" in script_txt
    assert "--use-compile" in script_txt
    assert "--enable-dpo" in script_txt
    assert "p9_tastexfmr_checkpoints" in script_txt
    assert "colab stop --all" not in script_txt
    sh_p = tmp_path / "launch_p9.sh"
    sh_p.write_text(script_txt, encoding="utf-8")
    chk = subprocess.run(["bash", "-n", str(sh_p)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"bash -n failed: {chk.stderr}"

    # 3. Fail-closed rejections: reserved HF prefix, round-1 L4, heartbeat > 60s
    with pytest.raises(ValueError):
        TasteColabConfig(hf_ckpt_prefix="wave3_v22_checkpoints")
    with pytest.raises(ValueError):
        run_taste_train_colab(TasteColabConfig(allow_l4_after_rounds=1), dry_run=True)
    with pytest.raises(ValueError):
        run_taste_train_colab(TasteColabConfig(heartbeat_interval_s=90.0), dry_run=True)

    # 4. Warm-VM preservation on remote worker exception (stop_fn MUST NOT be called)
    stop_calls: list[str] = []

    def _fake_stop(cfg_obj, sess: str):
        stop_calls.append(sess)
        return ("stopped", None, None)

    def _fake_colab(*args, **kwargs):
        return "ok"

    def _fake_exec(*args, **kwargs):
        return "TASTE_PAYLOAD_OK True True True True"

    def _failing_fg(cfg_obj, sess: str, code: str) -> str:
        return "STATUS::FAILED: rc=1"

    with pytest.raises(RuntimeError, match="VM kept warm"):
        run_taste_train_colab(
            TasteColabConfig(preset="tiny", reuse_session=True, stop_on_done=True),
            cfg={},  # type: ignore[arg-type]
            dry_run=False,
            colab_fn=_fake_colab,
            exec_fn=_fake_exec,
            foreground_exec_fn=_failing_fg,
            balance_fn=lambda _c: (100.0, 100),
            stop_fn=_fake_stop,
        )
    assert len(stop_calls) == 0


# ---------------------------------------------------------------------------
# 10. Adversarial Gate (`4ef6f871`) Regression Suite (3 Blocking + 3 Hardening)
# ---------------------------------------------------------------------------


def test_dpo_seen_track_exclusion_and_cand_pop_sanitization(tmp_path: Path) -> None:
    # A. PackedTasteSequenceDataset emits seen_cand_mask & hist_item_idx accurately
    n_items = 32
    records = []
    for u in range(12):
        # History uses tracks 0..5; target track 2 is SEEN, target track 20 is UNSEEN
        evs = [
            InteractionEvent(item_idx=i, play_count=2.0, timestamp=float(1_700_000_000 + i * 300), completion_ratio=0.95)
            for i in range(6)
        ] + [
            InteractionEvent(item_idx=2, play_count=1.0, timestamp=float(1_700_000_000 + 6 * 300), completion_ratio=0.95),
            InteractionEvent(item_idx=20, play_count=1.0, timestamp=float(1_700_000_000 + 7 * 300), completion_ratio=0.95),
        ]
        records.append(
            UserSequenceRecord(
                user_key=f"seen_u_{u}",
                source_name="listenbrainz_2026_clean",
                catalog="p6",
                events=evs,
                has_real_timestamps=True,
            )
        )

    shard_dir = tmp_path / "seen_shards"
    pack_user_sequences(
        records,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            seed=11,
            min_history_len=3,
            max_history_len=8,
            n_targets=2,
            val_user_frac=0.0,
            test_user_frac=0.0,
            n_catalog_items=n_items,
        ),
    )
    store = CatalogAudioStore.from_track_audio_features(_make_synthetic_v22_catalog(n_items=n_items, seed=3))
    ds = PackedTasteSequenceDataset(shard_dir, store, hist_len=8, n_candidates=12, seed=5)
    sample = ds[0]
    assert "hist_item_idx" in sample and "seen_cand_mask" in sample
    c_items = sample["cand_item_idx"].tolist()
    seen_mask = sample["seen_cand_mask"].tolist()
    assert 2 in c_items and 20 in c_items
    assert seen_mask[c_items.index(2)] is True
    assert seen_mask[c_items.index(20)] is False
    batched = collate_taste_batch([ds[0], ds[1]])
    assert tuple(batched["seen_cand_mask"].shape) == (2, 12)
    assert tuple(batched["hist_item_idx"].shape) == (2, 8)

    # B. mine_dpo_preference_indices strictly excludes seen tracks from chosen_idx
    ref_logits = torch.zeros(2, 5)
    pos_mask = torch.tensor(
        [
            [True, True, False, False, False],  # row 0: slot 0 seen & ultra-rare, slot 1 unseen & common
            [True, False, False, False, False],  # row 1: only positive is seen -> pair_valid MUST be False
        ],
        dtype=torch.bool,
    )
    seen_cand_mask = torch.tensor(
        [
            [True, False, False, False, False],
            [True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    cand_pop = torch.tensor(
        [
            [1e-6, 0.25, 0.05, 0.90, 0.02],
            [1e-6, 0.10, 0.05, 0.90, 0.02],
        ],
        dtype=torch.float32,
    )
    mined = mine_dpo_preference_indices(
        ref_logits,
        pos_mask,
        seen_cand_mask=seen_cand_mask,
        cand_pop=cand_pop,
    )
    assert int(mined["chosen_idx"][0].item()) == 1  # unseen slot 1 chosen instead of seen ultra-rare slot 0
    assert bool(mined["pair_valid_mask"][0].item()) is True
    assert bool(mined["pair_valid_mask"][1].item()) is False

    # Also works via hist_item_idx + cand_item_idx + hist_mask fallback
    mined_fb = mine_dpo_preference_indices(
        ref_logits,
        pos_mask,
        hist_item_idx=torch.tensor([[10, 11, 0], [10, 11, 0]]),
        hist_mask=torch.tensor([[True, True, False], [True, True, False]]),
        cand_item_idx=torch.tensor([[10, 20, 30, 40, 50], [10, 20, 30, 40, 50]]),
        cand_pop=cand_pop,
    )
    assert int(mined_fb["chosen_idx"][0].item()) == 1
    assert bool(mined_fb["pair_valid_mask"][1].item()) is False

    # C. TasteDPOForwardLossModule defense-in-depth masks out any row whose chosen_idx is seen
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.0)
    pol = UserTasteTransformer(cfg)
    ref = UserTasteTransformer(cfg)
    ref.load_state_dict(pol.state_dict())
    dpo_mod = TasteDPOForwardLossModule(pol, ref, TasteXfmrDPOLoss(TasteXfmrDPOConfig(kl_anchor_weight=0.0)))
    sb = make_synthetic_taste_batch(cfg, batch_size=2, hist_len=4, n_candidates=6, seed=9)
    all_seen = torch.ones((2, 6), dtype=torch.bool)
    loss_seen, m_seen = dpo_mod(
        sb["hist_audio"],
        sb["hist_engagement"],
        sb["hist_mask"],
        sb["cand_audio"],
        chosen_idx=torch.zeros(2, dtype=torch.long),
        rejected_idx=torch.ones(2, dtype=torch.long),
        seen_cand_mask=all_seen,
        return_metrics=True,
    )
    assert float(loss_seen.item()) == 0.0 and m_seen["loss_dpo"] == 0.0

    # D. cand_pop sanitization & valid-only quantile (padding / NaN / Inf never corrupt quantile or argmax)
    # Row 0: 4 valid slots [0.01 (pos), 0.02, 0.03, 0.90 (true pop trap)] + 6 padded slots (NaN, Inf, 0.0s)
    # Row 1: 2 unseen positives: slot 0 has NaN pop, slot 1 has finite 0.05 -> must choose finite slot 1
    # Row 2: all cand_pop NaN -> chosen_pop strictly finite, rejected falls back to highest ref logit negative
    ref_l = torch.tensor(
        [
            [0.0, 0.1, 0.5, 0.2, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            [0.0, 0.0, 0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    pm_q = torch.zeros((3, 10), dtype=torch.bool)
    pm_q[0, 0] = True
    pm_q[1, 0] = True
    pm_q[1, 1] = True
    pm_q[2, 0] = True
    vm_q = torch.zeros((3, 10), dtype=torch.bool)
    vm_q[:, :4] = True
    cp_q = torch.tensor(
        [
            [0.01, 0.02, 0.03, 0.90, float("nan"), float("inf"), 0.0, 0.0, 0.0, 0.0],
            [float("nan"), 0.05, 0.10, 0.80, float("nan"), -5.0, 0.0, 0.0, 0.0, 0.0],
            [float("nan")] * 10,
        ],
        dtype=torch.float32,
    )
    mined_q = mine_dpo_preference_indices(ref_l, pm_q, cand_valid_mask=vm_q, cand_pop=cp_q, pop_trap_quantile=0.85)
    assert int(mined_q["rejected_idx"][0].item()) == 3  # 0.90 pop trap beats logit-0.5 slot 2; padding/NaN ignored
    assert int(mined_q["chosen_idx"][1].item()) == 1  # finite 0.05 beats NaN slot 0
    assert int(mined_q["rejected_idx"][2].item()) == 2  # all-NaN pop falls back cleanly to hardest negative (logit 0.9)
    assert torch.isfinite(mined_q["chosen_pop"]).all()
    assert (mined_q["chosen_pop"] >= 0.0).all()
    assert float(mined_q["chosen_pop"][1].item()) == pytest.approx(0.05)


def test_ranker_plugin_v22_exact_parity_with_direct_model() -> None:
    torch.manual_seed(31)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.0)
    model = UserTasteTransformer(cfg).eval()
    batch = make_synthetic_taste_batch(cfg, batch_size=4, hist_len=6, n_candidates=10, seed=31)
    assert batch["hist_audio"].acoustic_mrl_emb is not None and batch["hist_audio"].cf_emb is not None
    assert batch["cand_audio"].acoustic_mrl_emb is not None and batch["cand_audio"].cf_emb is not None

    plugin = TasteXfmrRankerPlugin("tastexfmr_v22", model, device="cpu", batch_size=2)

    # 1. Per-user cand_audio mode must match direct model(...) bit-for-bit
    with torch.no_grad():
        direct_per_user = model(
            batch["hist_audio"], batch["hist_engagement"], batch["hist_mask"], cand_audio=batch["cand_audio"]
        )["logits"].numpy()
    plug_per_user = plugin.score(
        {
            "hist_audio": batch["hist_audio"],
            "hist_engagement": batch["hist_engagement"],
            "hist_mask": batch["hist_mask"],
            "cand_audio": batch["cand_audio"],
        }
    )
    assert np.allclose(plug_per_user, direct_per_user, atol=1e-6)

    # 2. Shared catalog_audio mode must match direct encode_candidates + forward bit-for-bit
    cat_audio = _make_synthetic_v22_catalog(n_items=12, seed=41)
    with torch.no_grad():
        direct_cat_sec = model.encode_candidates(cat_audio)
        direct_shared = model(
            batch["hist_audio"], batch["hist_engagement"], batch["hist_mask"], cand_sections=direct_cat_sec
        )["logits"].numpy()
    shared_ctx = {
        "hist_audio": batch["hist_audio"],
        "hist_engagement": batch["hist_engagement"],
        "hist_mask": batch["hist_mask"],
        "catalog_audio": cat_audio,
    }
    plug_shared = plugin.score(shared_ctx)
    assert np.allclose(plug_shared, direct_shared, atol=1e-6)

    # Confirm neither acoustic_mrl_emb nor cf_emb is silently zeroed by plugin
    ha_no_mrl = TrackAudioFeatures(
        stream_compact=batch["hist_audio"].stream_compact,
        trajectory=batch["hist_audio"].trajectory,
        dynamics_16=batch["hist_audio"].dynamics_16,
        stem_active=batch["hist_audio"].stem_active,
        global_acoustic=batch["hist_audio"].global_acoustic,
        acoustic_mrl_emb=None,
        cf_emb=batch["hist_audio"].cf_emb,
    )
    plug_no_mrl = plugin.score({**shared_ctx, "hist_audio": ha_no_mrl})
    plug_no_cf = plugin.score({**shared_ctx, "hist_audio": batch["hist_audio"].with_cf_zeroed()})
    assert float(np.max(np.abs(plug_shared - plug_no_mrl))) > 1e-4
    assert float(np.max(np.abs(plug_shared - plug_no_cf))) > 1e-4

    # 3. latency_ms runs cleanly with v2.2 heads in both modes
    assert plugin.latency_ms(shared_ctx) >= 0.0
    assert (
        plugin.latency_ms(
            {
                "hist_audio": batch["hist_audio"],
                "hist_engagement": batch["hist_engagement"],
                "hist_mask": batch["hist_mask"],
                "cand_audio": batch["cand_audio"],
            }
        )
        >= 0.0
    )


def test_dpo_module_train_keeps_ref_model_permanently_in_eval() -> None:
    torch.manual_seed(77)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.5)
    cfg.dropout = 0.5
    pol = UserTasteTransformer(cfg)
    ref = UserTasteTransformer(cfg)
    ref.load_state_dict(pol.state_dict())
    dpo_mod = TasteDPOForwardLossModule(pol, ref, TasteXfmrDPOLoss(TasteXfmrDPOConfig()))

    # Matched eval-mode stochasticity: both ref and policy stay in eval mode under dpo_mod.train(),
    # while policy parameters keep requires_grad=True and ref parameters stay frozen.
    dpo_mod.train()
    assert dpo_mod.policy_model.training is False
    assert dpo_mod.ref_model.training is False
    assert all(not m.training for m in dpo_mod.ref_model.modules())
    assert all(p.requires_grad for p in dpo_mod.policy_model.parameters())
    assert all(not p.requires_grad for p in dpo_mod.ref_model.parameters())

    dpo_mod.train(True)
    assert dpo_mod.ref_model.training is False
    assert dpo_mod.policy_model.training is False

    # Verify ref_model produces bit-for-bit identical logits across calls even while dpo_mod is in train mode
    batch = make_synthetic_taste_batch(cfg, batch_size=3, hist_len=6, n_candidates=8, seed=77)
    with torch.no_grad():
        r1 = dpo_mod.ref_model(
            batch["hist_audio"], batch["hist_engagement"], batch["hist_mask"], cand_audio=batch["cand_audio"]
        )["logits"]
        r2 = dpo_mod.ref_model(
            batch["hist_audio"], batch["hist_engagement"], batch["hist_mask"], cand_audio=batch["cand_audio"]
        )["logits"]
    assert torch.equal(r1, r2)

    # Audit #10: when policy == ref under train() mode (and even if policy_model.train() is called directly),
    # loss_kl == 0.0, dpo_policy_margin == dpo_ref_margin, and loss_dpo == ln(2) identically!
    chosen_idx = torch.zeros(3, dtype=torch.long)
    rejected_idx = torch.ones(3, dtype=torch.long)
    for force_pol_train in (False, True):
        if force_pol_train:
            pol.train()
        else:
            dpo_mod.train()
        loss_eq, m_eq = dpo_mod(
            batch["hist_audio"],
            batch["hist_engagement"],
            batch["hist_mask"],
            batch["cand_audio"],
            chosen_idx,
            rejected_idx,
            return_metrics=True,
        )
        # Under CPU autograd vs no_grad, kernel reduction order can differ by ~1-5 fp32 ULPs (~1e-7)
        # depending on OpenMP thread count (e.g. xdist threads=1 -> 1.056e-7 vs ~0.14 with dropout).
        assert abs(m_eq["loss_kl"]) < 1e-6, f"Expected loss_kl~0, got {m_eq['loss_kl']}"
        assert abs(m_eq["dpo_policy_margin"] - m_eq["dpo_ref_margin"]) < 1e-6
        assert abs(m_eq["loss_dpo"] - math.log(2.0)) < 1e-6
        assert abs(m_eq.get("loss_logit_scale_anchor", 0.0)) < 1e-7
        assert abs(float(loss_eq.item()) - math.log(2.0)) < 1e-6
    # Under matched no_grad dispatch, policy == ref yields exact 0.0 KL.
    with torch.no_grad():
        _, m_ng = dpo_mod(
            batch["hist_audio"],
            batch["hist_engagement"],
            batch["hist_mask"],
            batch["cand_audio"],
            chosen_idx,
            rejected_idx,
            return_metrics=True,
        )
    assert m_ng["loss_kl"] == 0.0, f"Expected exact 0.0 KL under no_grad, got {m_ng['loss_kl']}"
    # Verify live gradients still flow into policy_model parameters
    pol.zero_grad(set_to_none=True)
    loss_eq.backward()
    pol_grad_norm = sum(
        float(p.grad.abs().sum().item()) for p in pol.parameters() if p.grad is not None
    )
    assert math.isfinite(pol_grad_norm) and pol_grad_norm > 0.0
    assert all(p.grad is None for p in ref.parameters())


def test_validate_p9_hf_ckpt_prefix_rejects_path_traversal() -> None:
    assert validate_p9_hf_ckpt_prefix("p9_tastexfmr_checkpoints/run_01") == "p9_tastexfmr_checkpoints/run_01"
    for bad in (
        "p9_tastexfmr_checkpoints/../wave3_v2_checkpoints",
        "../wave3_v2_checkpoints",
        "..",
        ".",
        "p9_tastexfmr_checkpoints/./sub",
        "p9_tastexfmr_checkpoints//sub",
        r"p9_tastexfmr_checkpoints\..\wave3_v2_checkpoints",
    ):
        with pytest.raises(ValueError):
            validate_p9_hf_ckpt_prefix(bad)


def test_eval_bridge_r6_nonfinite_scores_fail_closed() -> None:
    n_u, n_cat = 6, 20
    rng = np.random.default_rng(19)
    val_sc = rng.standard_normal((n_u, n_cat))
    test_sc = rng.standard_normal((n_u, n_cat))
    pm = np.zeros((n_u, n_cat), dtype=bool)
    pm[:, 0] = True
    cm = np.ones((n_u, n_cat), dtype=bool)
    arts = np.arange(n_cat, dtype=np.int64) // 2

    # 1. NaN in r6_scores MUST fail closed -> 0.0 and nonfinite_r6_logits=True
    r6_nan = rng.standard_normal((n_u, n_cat))
    r6_nan[0, 3] = np.nan
    out_nan = evaluate_scores_apples_to_apples(
        val_scores=val_sc,
        val_pos_mask=pm,
        val_cand_mask=cm,
        test_scores=test_sc,
        test_pos_mask=pm,
        test_cand_mask=cm,
        track_artist_id=arts,
        r6_scores=r6_nan,
        r6_pos_mask=pm,
        r6_cand_mask=cm,
    )
    assert out_nan["nonfinite_r6_logits"] is True
    assert out_nan["r6_ndcg@20_cap2"] == 0.0
    assert out_nan["r6_ndcg@20_peak"] == 0.0

    # 2. Inf in r6_scores MUST also fail closed
    r6_inf = rng.standard_normal((n_u, n_cat))
    r6_inf[2, 1] = np.inf
    out_inf = evaluate_scores_apples_to_apples(
        val_scores=val_sc,
        val_pos_mask=pm,
        val_cand_mask=cm,
        test_scores=test_sc,
        test_pos_mask=pm,
        test_cand_mask=cm,
        track_artist_id=arts,
        r6_scores=r6_inf,
        r6_pos_mask=pm,
        r6_cand_mask=cm,
    )
    assert out_inf["nonfinite_r6_logits"] is True
    assert out_inf["r6_ndcg@20_cap2"] == 0.0
    assert out_inf["r6_ndcg@20_peak"] == 0.0

    # 3. Finite r6_scores passes with nonfinite_r6_logits=False
    r6_ok = np.linspace(0.0, -5.0, n_cat)[None, :].repeat(n_u, axis=0)
    out_ok = evaluate_scores_apples_to_apples(
        val_scores=val_sc,
        val_pos_mask=pm,
        val_cand_mask=cm,
        test_scores=test_sc,
        test_pos_mask=pm,
        test_cand_mask=cm,
        track_artist_id=arts,
        r6_scores=r6_ok,
        r6_pos_mask=pm,
        r6_cand_mask=cm,
    )
    assert out_ok["nonfinite_r6_logits"] is False
    assert out_ok["r6_ndcg@20_peak"] == pytest.approx(1.0)


def test_dpo_worker_periodic_finite_check_fails_fast_on_non_log_step(tmp_path: Path) -> None:
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.0)
    model = UserTasteTransformer(cfg)

    class _PoisonedStep2Loader:
        dataset = object()

        def __iter__(self):
            for step_i in range(1, 7):
                b = make_synthetic_taste_batch(cfg, batch_size=2, hist_len=4, n_candidates=6, seed=step_i)
                b["cand_valid_mask"] = torch.ones_like(b["pos_mask"], dtype=torch.bool)
                b["seen_cand_mask"] = torch.zeros_like(b["pos_mask"], dtype=torch.bool)
                if step_i == 2:
                    # Inject NaN on a NON-log step (log_every=50, nan_check_every=2)
                    b["hist_audio"].stream_compact = b["hist_audio"].stream_compact.clone()
                    b["hist_audio"].stream_compact[0, 0, 0, 0, 0] = float("nan")
                yield b

    wcfg = P9WorkerConfig(
        preset="tiny",
        v22_all_heads=True,
        cf_mode="s1_cf",
        work_dir=str(tmp_path / "dpo_nan_work"),
        use_bf16=False,
        use_compile=False,
        log_every=50,
        nan_check_every=2,
        dpo_steps=6,
        dpo_warmup_steps=1,
        dpo_eval_every=50,
        push_hf=False,
        device="cpu",
        enable_dpo=True,
    )
    with pytest.raises(RuntimeError, match=r"Fail-closed NaN/Inf guard triggered in Phase 3b DPO at step 3"):
        run_dpo_post_training(
            model,
            _PoisonedStep2Loader(),  # type: ignore[arg-type]
            val_loader=None,
            pop_prior=None,
            wcfg=wcfg,
            work_dir=tmp_path / "dpo_nan_work",
            device=torch.device("cpu"),
        )
    assert not (tmp_path / "dpo_nan_work/ckpt_dpo_latest.pt").exists()


def test_manifest_persists_blocked_tracks_and_dataset_excludes_them_from_neg_pool(tmp_path: Path) -> None:
    from eigenrhythm.taste_xfmr.data_packer import (
        InteractionEvent,
        PackerConfig,
        UserSequenceRecord,
        ZeroLeakageBlocklist,
        pack_user_sequences,
    )
    from eigenrhythm.taste_xfmr.train import CatalogAudioStore, PackedTasteSequenceDataset, build_taste_dataloaders

    bl = ZeroLeakageBlocklist(
        blocked_track_indices={"p6": {0, 1}},
        blocked_artist_ids={"p6": {99}},
    )
    # Track 2 belongs to blocked artist 99, tracks 3..11 are clean
    track_artist_id = np.asarray([10, 11, 99, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32)
    records = [
        UserSequenceRecord(
            user_key=f"clean_u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            events=[InteractionEvent(item_idx=3 + ((u + j) % 9), play_count=2.0) for j in range(6)],
        )
        for u in range(24)
    ]
    shard_dir = tmp_path / "shards"
    man = pack_user_sequences(
        records,
        shard_dir,
        blocklist=bl,
        cfg=PackerConfig(
            seed=7,
            min_history_len=3,
            n_targets=1,
            n_catalog_items=12,
            synthetic_skip_rate=0.1,
            val_user_frac=0.2,
            test_user_frac=0.0,
        ),
        catalog_track_artist_ids={"p6": track_artist_id},
    )
    assert man["leakage_audit"]["zero_overlap_verified"] is True
    assert set(man["blocked_catalog_track_indices"]) == {0, 1, 2}

    n_cat = 12
    store = CatalogAudioStore(
        stream_compact=np.zeros((n_cat, 5, 6, 256), dtype=np.float16),
        trajectory=np.zeros((n_cat, 6), dtype=np.float16),
        dynamics_16=np.zeros((n_cat, 16), dtype=np.float16),
        stem_active=np.ones((n_cat, 6, 4), dtype=np.float16),
    )
    ds = PackedTasteSequenceDataset(shard_dir, store, hist_len=8, n_candidates=6)
    assert set(ds.valid_neg_pool.tolist()) == set(range(3, 12))
    for i in range(len(ds)):
        item = ds[i]
        assert not (set(item["cand_item_idx"].tolist()) & {0, 1, 2})

    # Verify val_loader always pins num_workers=0 even when num_workers > 0
    tr_loader, val_loader, _, _ = build_taste_dataloaders(
        shard_dir, store, batch_size=4, hist_len=8, n_candidates=6, num_workers=2
    )
    assert tr_loader.num_workers == 2
    if val_loader is not None:
        assert val_loader.num_workers == 0


def test_manifest_blocked_tracks_scoped_strictly_to_active_catalog(tmp_path: Path) -> None:
    from eigenrhythm.taste_xfmr.data_packer import (
        InteractionEvent,
        PackerConfig,
        UserSequenceRecord,
        ZeroLeakageBlocklist,
        pack_user_sequences,
    )
    from eigenrhythm.taste_xfmr.train import CatalogAudioStore, PackedTasteSequenceDataset

    # Reproduces `--catalog p6 --block-ug1k-eval-tracks` where ug1k blocks all indices 0..11
    # while p6 only blocks {0, 1} (plus out-of-range index 99 which must be guarded).
    bl = ZeroLeakageBlocklist(
        blocked_track_indices={"p6": {0, 1, 99}, "ug1k": set(range(12))},
    )
    records_p6 = [
        UserSequenceRecord(
            user_key=f"p6_u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            events=[InteractionEvent(item_idx=2 + ((u + j) % 8), play_count=2.0) for j in range(5)],
        )
        for u in range(16)
    ]
    shard_dir_p6 = tmp_path / "shards_p6"
    man_p6 = pack_user_sequences(
        records_p6,
        shard_dir_p6,
        blocklist=bl,
        cfg=PackerConfig(
            seed=11,
            min_history_len=3,
            n_targets=1,
            n_catalog_items=10,
            val_user_frac=0.0,
            test_user_frac=0.0,
        ),
    )
    assert man_p6["active_catalogs"] == ["p6"]
    assert man_p6["blocked_catalog_track_indices"] == [0, 1]
    assert man_p6["blocked_catalog_track_indices_by_catalog"] == {"p6": [0, 1]}

    store_p6 = CatalogAudioStore(
        stream_compact=np.zeros((10, 5, 6, 256), dtype=np.float16),
        trajectory=np.zeros((10, 6), dtype=np.float16),
        dynamics_16=np.zeros((10, 16), dtype=np.float16),
        stem_active=np.ones((10, 6, 4), dtype=np.float16),
    )
    ds_p6 = PackedTasteSequenceDataset(shard_dir_p6, store_p6, hist_len=6, n_candidates=5)
    assert set(ds_p6.valid_neg_pool.tolist()) == set(range(2, 10))
    for i in range(len(ds_p6)):
        assert not (set(ds_p6[i]["cand_item_idx"].tolist()) & {0, 1})

    # Reproduces `--catalog ug1k` with default `--block-p6-held-r6=True`: p6 blocked indices must not leak into ug1k.
    bl_ug = ZeroLeakageBlocklist(
        blocked_track_indices={"p6": set(range(10)), "ug1k": {0}},
    )
    records_ug = [
        UserSequenceRecord(
            user_key=f"ug_u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="ug1k",
            events=[InteractionEvent(item_idx=1 + ((u + j) % 9), play_count=2.0) for j in range(5)],
        )
        for u in range(12)
    ]
    shard_dir_ug = tmp_path / "shards_ug"
    man_ug = pack_user_sequences(
        records_ug,
        shard_dir_ug,
        blocklist=bl_ug,
        cfg=PackerConfig(
            seed=13,
            min_history_len=3,
            n_targets=1,
            n_catalog_items=10,
            val_user_frac=0.0,
            test_user_frac=0.0,
        ),
    )
    assert man_ug["active_catalogs"] == ["ug1k"]
    assert man_ug["blocked_catalog_track_indices"] == [0]
    ds_ug = PackedTasteSequenceDataset(shard_dir_ug, store_p6, hist_len=6, n_candidates=5)
    assert set(ds_ug.valid_neg_pool.tolist()) == set(range(1, 10))


def test_rocm_8060s_peak_tflops_and_v21_no_mrl_worker_config() -> None:
    from eigenrhythm.taste_xfmr.train import get_gpu_peak_bf16_tflops

    assert get_gpu_peak_bf16_tflops("Radeon 8060S Graphics") == pytest.approx(59.4)
    wcfg = P9WorkerConfig(preset="small", v22_all_heads=True, acoustic_mrl_dim=0, cf_mode="s1_cf")
    mcfg = build_p9_model_config(wcfg)
    assert mcfg.global_acoustic_dim == 1536
    assert mcfg.acoustic_mrl_dim == 0
    assert mcfg.cf_dim == 256


def test_eval_bridge_novelty_diversity_diagnostics_and_top_play_truncation() -> None:
    from eigenrhythm.taste_xfmr.eval_bridge import score_user_histories_with_tastexfmr
    from eigenrhythm.taste_xfmr.train import CatalogAudioStore

    n_u, n_cat = 8, 30
    rng = np.random.default_rng(123)
    val_sc = rng.standard_normal((n_u, n_cat))
    test_sc = rng.standard_normal((n_u, n_cat))
    pm = np.zeros((n_u, n_cat), dtype=bool)
    pm[:, 0] = True
    cm = np.ones((n_u, n_cat), dtype=bool)
    arts = np.arange(n_cat, dtype=np.int64) // 2
    pop_prior = np.linspace(1.0, 100.0, n_cat)
    hist_items = [np.asarray([n_cat - 1], dtype=np.int64) for _ in range(n_u)]
    cm[:, n_cat - 1] = False

    out = evaluate_scores_apples_to_apples(
        val_scores=val_sc,
        val_pos_mask=pm,
        val_cand_mask=cm,
        test_scores=test_sc,
        test_pos_mask=pm,
        test_cand_mask=cm,
        track_artist_id=arts,
        pop_prior=pop_prior,
        test_hist_items=hist_items,
    )
    for key in (
        "unique_artists@20_cap2",
        "artist_entropy@20_cap2",
        "coverage@20_cap2",
        "novelty_self_info@20_cap2",
        "long_tail_frac@20_cap2",
        "repeat_rate@20_cap2",
        "unique_artists@20_peak",
        "coverage@20_peak",
    ):
        assert key in out and out[key] is not None
    assert out["repeat_rate@20_cap2"] == 0.0
    assert 0.0 < out["unique_artists@20_cap2"] <= 20.0
    assert 0.0 < out["coverage@20_cap2"] <= 1.0

    # Verify top-play truncation keeps high-play anchors even when sorted at low track indices
    cfg = TasteXfmrConfig.from_preset("tiny")
    model = UserTasteTransformer(cfg)
    store = CatalogAudioStore(
        stream_compact=rng.standard_normal((16, 5, 6, 256)).astype(np.float16),
        trajectory=np.zeros((16, 6), dtype=np.float16),
        dynamics_16=np.zeros((16, 16), dtype=np.float16),
        stem_active=np.ones((16, 6, 4), dtype=np.float16),
    )
    items_full = np.arange(12, dtype=np.int64)
    plays_full = np.array([100, 90, 80, 70, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    sc_full, _ = score_user_histories_with_tastexfmr(
        model, store, [(items_full, plays_full)], include_cf=False, hist_len=4, batch_size=1, device="cpu"
    )
    sc_top4, _ = score_user_histories_with_tastexfmr(
        model,
        store,
        [(np.array([3, 2, 1, 0], dtype=np.int64), np.array([70, 80, 90, 100], dtype=np.float32))],
        include_cf=False,
        hist_len=4,
        batch_size=1,
        device="cpu",
    )
    assert np.allclose(sc_full, sc_top4, atol=1e-5)


# ---------------------------------------------------------------------------
# 10. Wave-4 Audit Regression Suite (#3, #10, #11)
# ---------------------------------------------------------------------------


def test_audit4_no_decay_param_groups_and_single_ref_forward_and_dpo_grad_accum(tmp_path: Path) -> None:
    from eigenrhythm.taste_xfmr.train import build_taste_dataloaders, build_taste_optimizer_param_groups

    torch.manual_seed(101)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.25)
    model = UserTasteTransformer(cfg)
    groups = build_taste_optimizer_param_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    decay_grp = next(g for g in groups if g["weight_decay"] > 0.0)
    nodecay_grp = next(g for g in groups if g["weight_decay"] == 0.0)
    assert decay_grp["weight_decay"] == pytest.approx(0.05)
    assert all(p.ndim >= 2 for p in decay_grp["params"])
    assert all(p.ndim < 2 for p in nodecay_grp["params"])
    # Key 0D/1D scalars & norms must be in no_decay
    nodecay_ids = {id(p) for p in nodecay_grp["params"]}
    for p_check in (
        model.maxsim_head.log_logit_scale,
        model.log_temperature,
        model.pos_eng_bias_scale,
        model.skip_veto_head.raw_beta,
        model.skip_veto_head.margin,
        model.history_norm.weight,
    ):
        assert id(p_check) in nodecay_ids
    # Every trainable param accounted for exactly once
    all_grouped_ids = [id(p) for g in groups for p in g["params"]]
    all_trainable_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(all_grouped_ids) == len(set(all_grouped_ids)) == len(all_trainable_ids)

    # Single ref_model forward when precomputed ref_logits are passed to TasteDPOForwardLossModule
    ref = UserTasteTransformer(cfg)
    ref.load_state_dict(model.state_dict())
    ref_calls = [0]

    def _count_ref_forward(_mod, _inp, _out):
        ref_calls[0] += 1

    handle = ref.register_forward_hook(_count_ref_forward)
    try:
        dpo_mod = TasteDPOForwardLossModule(model, ref, TasteXfmrDPOLoss(TasteXfmrDPOConfig()))
        dpo_mod.train()
        sb = make_synthetic_taste_batch(cfg, batch_size=3, hist_len=6, n_candidates=8, seed=101)
        with torch.no_grad():
            pre_ref = ref(sb["hist_audio"], sb["hist_engagement"], sb["hist_mask"], cand_audio=sb["cand_audio"])[
                "logits"
            ]
        assert ref_calls[0] == 1
        loss_reused, m_reused = dpo_mod(
            sb["hist_audio"],
            sb["hist_engagement"],
            sb["hist_mask"],
            sb["cand_audio"],
            torch.zeros(3, dtype=torch.long),
            torch.ones(3, dtype=torch.long),
            ref_logits=pre_ref,
            return_metrics=True,
        )
        assert ref_calls[0] == 1, f"Expected 0 extra ref_model forwards when ref_logits provided, got {ref_calls[0]}"
        assert abs(m_reused["loss_kl"]) < 1e-7
        assert abs(float(loss_reused.item()) - math.log(2.0)) < 1e-6
    finally:
        handle.remove()

    # End-to-end run_dpo_post_training: grad_accum_steps=2, fresh catalog_mean, logit-scale drift clamp
    shard_dir, cat_path = _pack_tiny_shards(tmp_path, n_users=24, n_items=40)
    store = CatalogAudioStore.from_path(
        cat_path,
        temporal_k=6,
        include_global_heads=True,
        include_acoustic_mrl=True,
        include_cf=True,
    )
    train_loader, val_loader, pop_prior, _ = build_taste_dataloaders(
        shard_dir, store, batch_size=4, hist_len=8, n_candidates=10, seed=5
    )

    class _CountingLoader:
        def __init__(self, inner):
            self._inner = inner
            self.dataset = inner.dataset
            self.batches_fetched = 0

        def __iter__(self):
            for b in self._inner:
                self.batches_fetched += 1
                yield b

        def __len__(self):
            return len(self._inner)

    counting_loader = _CountingLoader(train_loader)
    pol = UserTasteTransformer(cfg)
    # Plant a deliberately stale sentinel catalog_mean that MUST be refreshed before DPO
    stale_mean = torch.full((cfg.d_section,), 9.0, dtype=torch.float32)
    pol.catalog_mean.copy_(stale_mean)
    ref_init_scale = float(pol.maxsim_head.log_logit_scale.detach().item())
    ref_init_temp = float(pol.log_temperature.detach().item())

    wcfg = P9WorkerConfig(
        preset="tiny",
        v22_all_heads=True,
        cf_mode="s1_cf",
        work_dir=str(tmp_path / "dpo_work"),
        batch_size=4,
        hist_len=8,
        n_candidates=10,
        grad_accum_steps=2,
        use_bf16=False,
        use_compile=False,
        log_every=1,
        dpo_steps=3,
        dpo_warmup_steps=1,
        dpo_lr=5e-2,  # aggressive lr to stress logit-scale clamp guard
        dpo_max_logit_scale_drift=0.15,
        dpo_eval_every=3,
        seed=5,
    )
    summary = run_dpo_post_training(
        pol,
        counting_loader,  # type: ignore[arg-type]
        val_loader=val_loader,
        pop_prior=pop_prior,
        wcfg=wcfg,
        work_dir=tmp_path / "dpo_work",
        device=torch.device("cpu"),
    )
    assert summary["steps_completed"] == 3
    # grad_accum_steps=2 * dpo_steps=3 => exactly 6 micro-batches consumed
    assert counting_loader.batches_fetched == 6
    # catalog_mean was refreshed away from stale sentinel (unit-normalized catalog mean)
    assert float((pol.catalog_mean - stale_mean).abs().max().item()) > 1.0
    assert abs(float(pol.catalog_mean.norm().item()) - 1.0) < 1e-4
    # Logit scale & temperature drift strictly bounded by dpo_max_logit_scale_drift
    assert abs(float(pol.maxsim_head.log_logit_scale.detach().item()) - ref_init_scale) <= 0.15 + 1e-5
    assert abs(float(pol.log_temperature.detach().item()) - ref_init_temp) <= 0.15 + 1e-5


def test_audit4_skip_veto_dead_grad_gate_on_count_only_vs_skip_batches(tmp_path: Path) -> None:
    from eigenrhythm.taste_xfmr.train import (
        TastePreflightConfig,
        TasteTrainConfig,
        batch_has_skip_supervision,
        build_taste_dataloaders,
        train_taste_xfmr,
    )

    # 1. Count-only shards (synthetic_skip_rate=0.0, completion_ratio=None => all comp >= 0.70, 0 skips)
    rng = np.random.default_rng(77)
    n_items = 32
    records = [
        UserSequenceRecord(
            user_key=f"count_only_u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            events=[
                InteractionEvent(item_idx=int(it), play_count=float(1 + (i % 5)), completion_ratio=None)
                for i, it in enumerate(rng.choice(n_items, size=8, replace=False).tolist())
            ],
            has_real_timestamps=False,
        )
        for u in range(20)
    ]
    shard_dir = tmp_path / "count_only_shards"
    man = pack_user_sequences(
        records,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            seed=7,
            min_history_len=3,
            max_history_len=16,
            n_targets=1,
            synthetic_skip_rate=0.0,
            val_user_frac=0.2,
            test_user_frac=0.0,
            n_catalog_items=n_items,
        ),
    )
    assert man["counts"]["total_real_skips"] == 0 and man["counts"]["total_synthetic_skips"] == 0
    cat_path = tmp_path / "cat.npz"
    save_catalog_audio_npz(cat_path, _make_synthetic_v22_catalog(n_items=n_items, seed=11))
    store = CatalogAudioStore.from_path(cat_path, temporal_k=6)
    train_loader, val_loader, pop_prior, _ = build_taste_dataloaders(
        shard_dir, store, batch_size=6, hist_len=8, n_candidates=10, seed=11
    )
    first_batch = next(iter(train_loader))
    assert batch_has_skip_supervision(first_batch, skip_threshold=0.30) is False

    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.25)
    model = UserTasteTransformer(cfg)
    sft_res = train_taste_xfmr(
        model,
        train_loader,
        val_loader=val_loader,
        pop_prior=pop_prior,
        tcfg=TasteTrainConfig(
            preset="tiny",
            batch_size=6,
            hist_len=8,
            n_candidates=10,
            steps=1,
            warmup_steps=1,
            use_bf16=False,
            use_compile=False,
            eval_every=1,
            ckpt_every=1,
            log_every=1,
        ),
        preflight_cfg=TastePreflightConfig(preflight_seconds=0.01, min_mfu_pct=0.0, min_measured_steps=1),
        work_dir=tmp_path / "sft_count_only",
        manifest_path=shard_dir / "manifest.json",
        device="cpu",
        run_preflight=True,
    )
    nh = sft_res["preflight"]["neural_health"]
    assert nh["passed"] is True
    assert nh["has_skip_supervision"] is False
    assert nh["ignored_skip_veto_param_count"] > 0

    # 2. When skips DO exist, SkipVetoHead stays 100% active with negative veto & live grads
    skip_batch = make_synthetic_taste_batch(cfg, batch_size=4, hist_len=8, n_candidates=10, seed=13)
    assert batch_has_skip_supervision(skip_batch, skip_threshold=0.30) is True
    model.zero_grad(set_to_none=True)
    out = model(
        skip_batch["hist_audio"],
        skip_batch["hist_engagement"],
        skip_batch["hist_mask"],
        cand_audio=skip_batch["cand_audio"],
    )
    assert bool(out["has_skips"].all().item()) is True
    assert float(out["veto_penalty"].min().item()) < 0.0
    loss_s, _ = TasteXfmrLoss(TasteLossConfig())(
        out, skip_batch["pos_mask"], skip_cand_mask=skip_batch["skip_cand_mask"]
    )
    loss_s.backward()
    skip_grads = [
        float(p.grad.abs().sum().item())
        for n, p in model.named_parameters()
        if n.startswith("skip_veto_head.") and p.grad is not None
    ]
    assert len(skip_grads) > 0 and sum(skip_grads) > 0.0


def test_audit4_eval_bridge_length64_consistency_and_canonical_artist_override(tmp_path: Path) -> None:
    import sqlite3

    from scipy.sparse import csr_matrix

    from eigenrhythm.taste_xfmr.eval_bridge import evaluate_tastexfmr_on_bench_p6

    rng = np.random.default_rng(2026)
    cfg = TasteXfmrConfig.from_preset("tiny")
    model = UserTasteTransformer(cfg).eval()
    n_cat = 80
    store = CatalogAudioStore(
        stream_compact=rng.standard_normal((n_cat, 5, 6, 256)).astype(np.float16),
        trajectory=np.zeros((n_cat, 6), dtype=np.float16),
        dynamics_16=np.zeros((n_cat, 16), dtype=np.float16),
        stem_active=np.ones((n_cat, 6, 4), dtype=np.float16),
    )

    # A. Length-64 ordering cliff fix: len <= 64 and len > 64 use identical playcount ordering,
    #    completely invariant to raw track_id permutation (including tied playcounts).
    items_64 = np.arange(64, dtype=np.int64)
    plays_64 = np.linspace(64.0, 1.0, 64, dtype=np.float32)  # descending in track_id order
    perm = rng.permutation(64)
    items_64_perm = items_64[perm]
    plays_64_perm = plays_64[perm]
    # Add a 65th low-play track (play=0.5 < min(plays_64)=1.0) so len=65 > hist_len=64
    items_65 = np.concatenate([items_64, np.array([70], dtype=np.int64)])
    plays_65 = np.concatenate([plays_64, np.array([0.5], dtype=np.float32)])

    sc_64, _ = score_user_histories_with_tastexfmr(
        model, store, [(items_64, plays_64)], include_cf=False, hist_len=64, batch_size=1, device="cpu"
    )
    sc_64_perm, _ = score_user_histories_with_tastexfmr(
        model, store, [(items_64_perm, plays_64_perm)], include_cf=False, hist_len=64, batch_size=1, device="cpu"
    )
    sc_65, _ = score_user_histories_with_tastexfmr(
        model, store, [(items_65, plays_65)], include_cf=False, hist_len=64, batch_size=1, device="cpu"
    )
    assert np.allclose(sc_64, sc_64_perm, atol=1e-5)
    assert np.allclose(sc_64, sc_65, atol=1e-5)

    # Tied playcounts are also invariant to raw track_id input order
    tied_items = np.array([5, 12, 23, 34, 45, 56], dtype=np.int64)
    tied_plays = np.ones(6, dtype=np.float32)
    sc_t1, _ = score_user_histories_with_tastexfmr(
        model, store, [(tied_items, tied_plays)], include_cf=False, hist_len=64, batch_size=1, device="cpu"
    )
    sc_t2, _ = score_user_histories_with_tastexfmr(
        model, store, [(tied_items[::-1], tied_plays)], include_cf=False, hist_len=64, batch_size=1, device="cpu"
    )
    assert np.allclose(sc_t1, sc_t2, atol=1e-5)

    # B. Audit #3: evaluate_tastexfmr_on_bench_p6 canonicalizes artist IDs and passes track_artist_id_override
    bench_dir = tmp_path / "bench_p6"
    (bench_dir / "embeddings_v2").mkdir(parents=True)
    (bench_dir / "bench_1k_cache").mkdir(parents=True)
    n_syn = 24
    # Raw artist IDs 0 and 1 are distinct, but share artist_mbid='mbid-merged' in corpus.sqlite
    raw_arts = np.arange(n_syn, dtype=np.int64)
    held_r6 = np.array([20, 21, 22, 23], dtype=np.int64)
    np.savez(bench_dir / "fast_pack_p6f.npz", track_artist_id=raw_arts, held_r6_indices=held_r6)
    (bench_dir / "embeddings_v2/keys.json").write_text(
        json.dumps([f"track:{i}" for i in range(n_syn)]), encoding="utf-8"
    )
    con = sqlite3.connect(bench_dir / "corpus.sqlite")
    con.execute(
        "CREATE TABLE catalog_tracks (track_id INTEGER, artist TEXT, title TEXT, artist_mbid TEXT, "
        "deezer_track_id INTEGER, chunk_status TEXT)"
    )
    con.execute("CREATE TABLE users (user_name TEXT, genre_bucket TEXT)")
    con.execute("CREATE TABLE user_listens (user_name TEXT, track_id INTEGER, play_count INTEGER)")
    for i in range(n_syn):
        ambid = "mbid-merged" if i in (0, 1) else f"mbid-{i}"
        con.execute(
            "INSERT INTO catalog_tracks VALUES (?, ?, ?, ?, ?, 'ok')",
            (i, f"Artist {i}", f"Title {i}", ambid, 1000 + i),
        )
    con.commit()
    con.close()

    # Minimal external CSRs (test & val) + synthetic catalog audio npz
    mat = csr_matrix(np.ones((6, n_syn), dtype=np.float32))
    for p_npz in (bench_dir / "external_lb_100k.npz", bench_dir / "bench_1k_cache/ext_lb_train_40k.npz"):
        np.savez(
            p_npz,
            data=mat.data,
            indices=mat.indices,
            indptr=mat.indptr,
            shape=np.array(mat.shape, dtype=np.int64),
            track_artist_id=raw_arts,
            train_user_pop=np.ones(n_syn, dtype=np.float64),
        )
    cat_npz = tmp_path / "cat_syn.npz"
    save_catalog_audio_npz(cat_npz, _make_synthetic_v22_catalog(n_items=n_syn, seed=3))

    captured_overrides: list[np.ndarray | None] = []
    from eigenrhythm.bench import bench_1k_p6 as _b1k

    orig_sample = _b1k.sample_stratified_1k_users

    def _spy_sample(npz_path, held, **kwargs):
        override = kwargs.get("track_artist_id_override")
        captured_overrides.append(None if override is None else np.asarray(override, dtype=np.int64))
        fake_users = [
            {
                "c_train_items": (np.array([0, 2, 3], dtype=np.int64), np.log1p(np.array([5.0, 2.0, 1.0]))),
                "c_test_tracks": [4, 5],
                "r6_train_items": (np.array([0, 2, 3], dtype=np.int64), np.log1p(np.array([5.0, 2.0, 1.0]))),
                "r6_test_tracks": [20],
            }
            for _ in range(4)
        ]
        return fake_users, [0, 1, 2, 3], {}

    _b1k.sample_stratified_1k_users = _spy_sample
    try:
        m_v22 = UserTasteTransformer(TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.0))
        res_p6 = evaluate_tastexfmr_on_bench_p6(
            m_v22, cat_npz, tmp_path, modes=("0pct_cf",), hist_len=6, batch_size=2, device="cpu", max_test_users=4, max_val_users=4
        )
        assert res_p6["benchmark"] == "bench_p6"
    finally:
        _b1k.sample_stratified_1k_users = orig_sample

    assert len(captured_overrides) == 2  # test_users and val_users
    for ov in captured_overrides:
        assert ov is not None
        # Tracks 0 and 1 shared artist_mbid='mbid-merged' -> MUST have identical canonical artist ID
        assert int(ov[0]) == int(ov[1])
        assert int(ov[0]) != int(ov[2])


def test_audit4_dual_catalog_disjoint_ids_and_ug1k_metadata_blocking(tmp_path: Path) -> None:
    import sqlite3

    from scipy.sparse import csr_matrix

    from eigenrhythm.taste_xfmr.data_packer import CATALOG_NAME_TO_ID, MemmapSequenceShardReader
    from scripts.pack_taste_sequences import main as pack_cli_main

    # A. Dual-catalog pack persists explicit user_catalog.npy & fails closed when catalog_name is omitted
    bl = ZeroLeakageBlocklist(blocked_track_indices={"p6": {0}, "ug1k": {1}})
    recs = [
        UserSequenceRecord(
            user_key=f"p6_u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            events=[InteractionEvent(item_idx=1 + ((u + j) % 7), play_count=2.0) for j in range(5)],
        )
        for u in range(6)
    ] + [
        UserSequenceRecord(
            user_key=f"ug_u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="ug1k",
            events=[InteractionEvent(item_idx=2 + ((u + j) % 7), play_count=2.0) for j in range(5)],
        )
        for u in range(6)
    ]
    both_dir = tmp_path / "both_shards"
    man = pack_user_sequences(
        recs,
        both_dir,
        blocklist=bl,
        cfg=PackerConfig(
            seed=19,
            min_history_len=3,
            n_targets=1,
            val_user_frac=0.0,
            test_user_frac=0.0,
            n_catalog_items=10,
        ),
        catalog_track_artist_ids={
            "p6": np.arange(10, dtype=np.int64),
            "ug1k": np.arange(12, dtype=np.int64),
        },
    )
    assert man["multi_catalog"] is True
    assert man["active_catalogs"] == ["p6", "ug1k"]
    assert man["catalog_name_to_id"] == {"p6": CATALOG_NAME_TO_ID["p6"], "ug1k": CATALOG_NAME_TO_ID["ug1k"]}
    assert man["blocked_catalog_track_indices"] == []  # never flattened across colliding namespaces
    assert man["blocked_catalog_track_indices_by_catalog"] == {"p6": [0], "ug1k": [1]}
    assert man["counts"]["per_catalog_users"] == {"p6": 6, "ug1k": 6}

    rd = MemmapSequenceShardReader(both_dir / "shards" / man["shards"][0]["shard_name"])
    assert rd.user_catalog is not None
    cat_ids = [rd.get_user(i)["catalog_id"] for i in range(len(rd))]
    assert cat_ids.count(CATALOG_NAME_TO_ID["p6"]) == 6
    assert cat_ids.count(CATALOG_NAME_TO_ID["ug1k"]) == 6

    store_p6 = CatalogAudioStore(
        stream_compact=np.zeros((10, 5, 6, 256), dtype=np.float16),
        trajectory=np.zeros((10, 6), dtype=np.float16),
        dynamics_16=np.zeros((10, 16), dtype=np.float16),
        stem_active=np.ones((10, 6, 4), dtype=np.float16),
    )
    # Fail-closed when catalog_name is omitted on a multi-catalog manifest
    with pytest.raises(ValueError, match="Multi-catalog shard manifest"):
        PackedTasteSequenceDataset(both_dir, store_p6, hist_len=6, n_candidates=5)

    # Explicit catalog_name cleanly isolates users & per-catalog blocked track indices
    ds_p6 = PackedTasteSequenceDataset(both_dir, store_p6, hist_len=6, n_candidates=5, catalog_name="p6")
    ds_ug = PackedTasteSequenceDataset(both_dir, store_p6, hist_len=6, n_candidates=5, catalog_name="ug1k")
    assert len(ds_p6) == 6 and len(ds_ug) == 6
    assert 0 not in set(ds_p6.valid_neg_pool.tolist()) and 1 in set(ds_p6.valid_neg_pool.tolist())
    assert 1 not in set(ds_ug.valid_neg_pool.tolist()) and 0 in set(ds_ug.valid_neg_pool.tolist())

    # B. CLI `--catalog ug1k --catalog-emb-npz` enforces metadata blocking on ug1k tracks
    #    even when a realistic wave3_blocklist.json contains union audio_blocked_* (with ug1k's own metadata)
    syn_data = tmp_path / "syn_data"
    (syn_data / "wave3_hygiene").mkdir(parents=True)
    (syn_data / "wave3_dataprep").mkdir(parents=True)
    (syn_data / "bench_underground_1k").mkdir(parents=True)
    (syn_data / "bench_p6/embeddings_v2").mkdir(parents=True)
    (syn_data / "academic_suite/mtt").mkdir(parents=True)
    (syn_data / "academic_suite/mtt/clip_info_final.csv").write_text(
        "clip_id\ttrack_number\ttitle\tartist\talbum\n"
        "1\t1\tForbidden Track\tMTT Leaked Artist\tAlbum\n",
        encoding="utf-8",
    )
    # Foreign p6 held_r6 track at tid=3 (matched via p6 held_r6 MBID & artist)
    np.savez(
        syn_data / "bench_p6/fast_pack_p6f.npz",
        track_artist_id=np.array([10, 11], dtype=np.int64),
        held_r6_indices=np.array([0], dtype=np.int64),
    )
    (syn_data / "bench_p6/embeddings_v2/keys.json").write_text(
        json.dumps(["track:100", "track:101"]), encoding="utf-8"
    )
    p6_con = sqlite3.connect(syn_data / "bench_p6/corpus.sqlite")
    p6_con.execute("CREATE TABLE users (username TEXT)")
    p6_con.execute("INSERT INTO users VALUES ('p6_eval_user')")
    p6_con.execute(
        "CREATE TABLE catalog_tracks (track_id INTEGER, artist TEXT, title TEXT, recording_mbid TEXT, artist_mbid TEXT)"
    )
    p6_con.execute(
        "INSERT INTO catalog_tracks VALUES (100, 'P6 Heldout Artist', 'P6 Heldout Song', 'p6-r6-rec-mbid', 'p6-r6-art-mbid')"
    )
    p6_con.execute(
        "INSERT INTO catalog_tracks VALUES (101, 'P6 Clean Artist', 'P6 Clean Song', 'p6-clean-rec', 'p6-clean-art')"
    )
    p6_con.commit()
    p6_con.close()

    # Realistic wave3_blocklist.json where union audio_blocked_* includes ALL ug1k tracks' metadata
    (syn_data / "wave3_dataprep/wave3_blocklist.json").write_text(
        json.dumps(
            {
                "p6_corpus_usernames": ["p6_eval_user"],
                "ug1k_eval_1k_usernames": ["ug1k_eval_user"],
                "lb_blocked_usernames": [],
                "p6_eval_1k_orig_ids": [999],
                "p6_held_r6_artists": ["p6 heldout artist"],
                "p6_held_r6_artist_titles": ["p6 heldout artist|||p6 heldout song"],
                "ug1k_catalog_artists": [f"clean ug artist {i}" for i in range(8)],
                "ug1k_catalog_artist_titles": [f"clean ug artist {i}|||clean song {i}" for i in range(8)],
                "audio_blocked_artists": ["p6 heldout artist"] + [f"clean ug artist {i}" for i in range(8)],
                "audio_blocked_artist_titles": ["p6 heldout artist|||p6 heldout song"]
                + [f"clean ug artist {i}|||clean song {i}" for i in range(8)],
                "audio_blocked_rec_mbids": ["p6-r6-rec-mbid"] + [f"rec-{i}" for i in range(8)],
                "audio_blocked_art_mbids": ["p6-r6-art-mbid"] + [f"art-{i}" for i in range(8)],
            }
        ),
        encoding="utf-8",
    )

    ug_con = sqlite3.connect(syn_data / "bench_underground_1k/corpus.sqlite")
    ug_con.execute("CREATE TABLE users (username TEXT)")
    ug_con.execute("INSERT INTO users VALUES ('ug1k_eval_user')")
    ug_con.execute(
        "CREATE TABLE catalog_tracks (track_id INTEGER, artist TEXT, title TEXT, recording_mbid TEXT, "
        "artist_mbid TEXT, chunk_status TEXT)"
    )
    for tid in range(8):
        if tid == 2:
            art_name, tit_name, rmb, amb = "MTT Leaked Artist", "Forbidden Track", f"rec-{tid}", f"art-{tid}"
        elif tid == 3:
            art_name, tit_name, rmb, amb = "Different Name", "Different Song", "p6-r6-rec-mbid", f"art-{tid}"
        else:
            art_name, tit_name, rmb, amb = f"Clean UG Artist {tid}", f"Clean Song {tid}", f"rec-{tid}", f"art-{tid}"
        ug_con.execute(
            "INSERT INTO catalog_tracks VALUES (?, ?, ?, ?, ?, 'ok')",
            (tid, art_name, tit_name, rmb, amb),
        )
    ug_con.commit()
    ug_con.close()

    ug_emb_npz = tmp_path / "ug1k_emb.npz"
    np.savez(ug_emb_npz, keys=np.array([f"track:{i}" for i in range(8)]))
    ug_mat = csr_matrix(np.ones((6, 8), dtype=np.float32))
    np.savez(
        syn_data / "wave3_hygiene/external_lb_wave3_ug1k_clean_surgical.npz",
        t_ptr=ug_mat.indptr.astype(np.int64),
        t_idx=ug_mat.indices.astype(np.int32),
        t_cnt=ug_mat.data.astype(np.float32),
        track_artist_id=np.arange(8, dtype=np.int64),
    )

    ug_out = tmp_path / "ug1k_packed"
    rc = pack_cli_main(
        [
            "--data-dir",
            str(syn_data),
            "--output-dir",
            str(ug_out),
            "--catalog",
            "ug1k",
            "--catalog-emb-npz",
            str(ug_emb_npz),
            "--block-p6-held-r6",
            "--block-mtt-eval-tracks",
            "--min-history-len",
            "3",
            "--n-targets",
            "1",
        ]
    )
    assert rc == 0
    ug_man = json.loads((ug_out / "manifest.json").read_text(encoding="utf-8"))
    assert ug_man["leakage_audit"]["zero_overlap_verified"] is True
    # Must NOT wipe clean ug1k tracks (6/6 users packed, ONLY MTT idx 2 + foreign p6 held_r6 MBID idx 3 blocked)
    assert ug_man["counts"]["total_users"] == 6
    assert ug_man["blocked_catalog_track_indices_by_catalog"]["ug1k"] == [2, 3]
    # Track indices 2 and 3 must NOT appear in any packed history or target array
    rd_ug = MemmapSequenceShardReader(ug_out / "shards" / ug_man["shards"][0]["shard_name"])
    assert not ({2, 3} & set(np.asarray(rd_ug.hist_item_idx).tolist()))
    assert not ({2, 3} & set(np.asarray(rd_ug.target_item_idx).tolist()))


def test_audit4_cli_catalog_name_and_nan_skip_supervision_and_dry_run_no_decay(tmp_path: Path) -> None:
    from eigenrhythm.taste_xfmr.model import ImplicitEngagement
    from eigenrhythm.taste_xfmr.train import (
        batch_has_skip_supervision,
        main as train_cli_main,
        parse_args as train_parse_args,
    )
    from scripts.p9_tastexfmr_worker import parse_args as worker_parse_args

    # 1. Both CLIs expose --catalog-name (default None)
    assert worker_parse_args(["--dry-run"]).catalog_name is None
    assert worker_parse_args(["--catalog-name", "ug1k", "--dry-run"]).catalog_name == "ug1k"
    assert train_parse_args(["--dry-run"]).catalog_name is None
    assert train_parse_args(["--catalog-name", "p6", "--dry-run"]).catalog_name == "p6"

    # 2. NaN completion alignment: matches _sanitize_completion_ratio (NaN -> 0.0 < skip_threshold => True)
    nan_comp = torch.tensor([[0.90, float("nan"), 0.95]], dtype=torch.float32)
    eng = ImplicitEngagement(
        completion_ratio=nan_comp,
        play_count=torch.ones((1, 3)),
        recency_sec=torch.ones((1, 3)) * 100.0,
        delta_prev_sec=torch.ones((1, 3)) * 60.0,
        session_boundary=torch.zeros((1, 3)),
    )
    assert batch_has_skip_supervision({"hist_engagement": eng, "hist_mask": torch.ones((1, 3), dtype=torch.bool)}, 0.30) is True
    # Masked-out NaN slot does NOT trigger skip supervision
    assert (
        batch_has_skip_supervision(
            {"hist_engagement": eng, "hist_mask": torch.tensor([[True, False, True]], dtype=torch.bool)},
            0.30,
        )
        is False
    )

    # 3. train.py --dry-run uses no_decay param groups cleanly
    assert train_cli_main(["--preset", "tiny", "--dry-run"]) == 0

    # 4. End-to-end multi-catalog (`--catalog both`) training smoke via BOTH p9_tastexfmr_worker & train.py with --catalog-name
    n_items = 20
    recs = [
        UserSequenceRecord(
            user_key=f"both_p6_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            events=[InteractionEvent(item_idx=(u + j) % n_items, play_count=2.0) for j in range(6)],
        )
        for u in range(12)
    ] + [
        UserSequenceRecord(
            user_key=f"both_ug_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="ug1k",
            events=[InteractionEvent(item_idx=(u + j) % n_items, play_count=3.0) for j in range(6)],
        )
        for u in range(12)
    ]
    both_dir = tmp_path / "dual_shards"
    pack_user_sequences(
        recs,
        both_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            seed=23,
            min_history_len=3,
            n_targets=1,
            val_user_frac=0.25,
            test_user_frac=0.0,
            n_catalog_items=n_items,
        ),
    )
    cat_path = tmp_path / "cat_dual.npz"
    save_catalog_audio_npz(cat_path, _make_synthetic_v22_catalog(n_items=n_items, seed=23))

    # p9_tastexfmr_worker with catalog_name="ug1k" succeeds cleanly
    w_res = run_p9_worker(
        P9WorkerConfig(
            preset="tiny",
            v22_all_heads=True,
            cf_mode="s1_cf",
            shard_dir=str(both_dir),
            catalog_audio_path=str(cat_path),
            catalog_name="ug1k",
            work_dir=str(tmp_path / "w_ug1k"),
            batch_size=4,
            hist_len=6,
            n_candidates=8,
            steps=1,
            warmup_steps=1,
            use_bf16=False,
            use_compile=False,
            eval_every=1,
            ckpt_every=1,
            log_every=1,
            run_preflight=True,
            preflight_seconds=0.01,
            min_mfu_pct=0.0,
            device="cpu",
        ),
        dry_run=False,
    )
    assert w_res["sft"]["steps_completed"] == 1
    assert w_res["plan"]["catalog_name"] == "ug1k"

    # train.py CLI with --catalog-name p6 succeeds cleanly
    rc_tr = train_cli_main(
        [
            "--preset",
            "tiny",
            "--shard-dir",
            str(both_dir),
            "--catalog-audio-path",
            str(cat_path),
            "--catalog-name",
            "p6",
            "--work-dir",
            str(tmp_path / "tr_p6"),
            "--batch-size",
            "4",
            "--hist-len",
            "6",
            "--n-candidates",
            "8",
            "--steps",
            "1",
            "--warmup-steps",
            "1",
            "--eval-every",
            "1",
            "--ckpt-every",
            "1",
            "--preflight-seconds",
            "0.01",
            "--min-mfu-pct",
            "0.0",
            "--device",
            "cpu",
        ]
    )
    assert rc_tr == 0



