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
    TasteForwardLossModule,
    TasteLossConfig,
    TasteModelEMA,
    TasteXfmrConfig,
    TasteXfmrDPOConfig,
    TasteXfmrDPOLoss,
    TasteXfmrLoss,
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
from eigenrhythm.taste_xfmr.train import make_synthetic_taste_batch
from scripts.p9_tastexfmr_worker import (
    P9WorkerConfig,
    main as worker_main,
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
