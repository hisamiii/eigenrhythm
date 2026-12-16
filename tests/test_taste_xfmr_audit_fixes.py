"""Dedicated CPU regression tests for Wave-2/Wave-3 audit fixes across TasteXfmr, DPO, and EvalBridge."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eigenrhythm.taste_xfmr.data_packer import (
    InteractionEvent,
    MemmapSequenceShardReader,
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    pack_user_sequences,
)
from eigenrhythm.taste_xfmr.dpo import (
    TasteXfmrDPOConfig,
    TasteXfmrDPOLoss,
    mine_dpo_preference_indices,
)
from eigenrhythm.taste_xfmr.eval_bridge import evaluate_scores_apples_to_apples
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    compute_causal_session_geometry,
)
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    PackedTasteSequenceDataset,
    TasteTrainConfig,
    build_taste_dataloaders,
    train_taste_xfmr,
)


def _make_audio(
    lead: tuple[int, ...],
    *,
    seed: int = 0,
    temporal_k: int = 6,
    global_dim: int = 0,
    mrl_dim: int = 0,
    cf_dim: int = 0,
) -> TrackAudioFeatures:
    g = torch.Generator().manual_seed(seed)
    return TrackAudioFeatures(
        stream_compact=torch.randn(*lead, 5, temporal_k, 256, generator=g),
        trajectory=torch.randn(*lead, temporal_k, generator=g),
        dynamics_16=torch.randn(*lead, 16, generator=g),
        stem_active=torch.rand(*lead, temporal_k, 4, generator=g),
        global_acoustic=torch.randn(*lead, global_dim, generator=g) if global_dim > 0 else None,
        acoustic_mrl_emb=torch.randn(*lead, mrl_dim, generator=g) if mrl_dim > 0 else None,
        cf_emb=torch.randn(*lead, cf_dim, generator=g) if cf_dim > 0 else None,
    )


def test_synthetic_skips_never_appended_to_session_tail_and_stay_chronological(tmp_path: Path) -> None:
    """Audit #9: synthetic skips must be interleaved before the session tail with monotonic timestamps."""
    records = [
        UserSequenceRecord(
            user_key=f"u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            has_real_timestamps=True,
            events=[
                InteractionEvent(
                    item_idx=(u * 7 + j) % 50,
                    timestamp=1_700_000_000.0 + j * 300.0,
                    play_count=2.0,
                    completion_ratio=0.95,
                )
                for j in range(8)
            ],
        )
        for u in range(16)
    ]
    shard_dir = tmp_path / "shards_synth"
    man = pack_user_sequences(
        records,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            seed=19,
            min_history_len=3,
            max_history_len=32,
            n_targets=1,
            synthetic_skip_rate=0.5,
            n_catalog_items=100,
            val_user_frac=0.0,
            test_user_frac=0.0,
        ),
    )
    assert man["counts"]["total_synthetic_skips"] > 0

    rd = MemmapSequenceShardReader(shard_dir / "shards" / man["shards"][0]["shard_name"])
    saw_synth = 0
    for u_i in range(len(rd)):
        u = rd.get_user(u_i)
        synth_flags = u["hist_is_synthetic_skip"]
        assert synth_flags.size >= 4
        # Tail event of the final session must NEVER be a synthetic skip
        assert int(synth_flags[-1]) == 0
        if np.any(synth_flags == 1):
            saw_synth += 1
        # Recency must be monotonically non-increasing (chronological timestamps <= pred_ts)
        rec = u["hist_recency_sec"]
        assert np.all(np.diff(rec) <= 1e-4)
        # First event always starts a session; delta_prev[0] == 0
        assert int(u["hist_session_boundary"][0]) == 1
        assert float(u["hist_delta_prev_sec"][0]) == 0.0
    assert saw_synth > 0


def test_skip_items_excluded_from_mu_sess_final_while_skip_veto_sees_skips() -> None:
    """Audit #9 (Wave-2 probe 3G): skips must NOT corrupt mu_sess_final while SkipVetoHead still fires."""
    # Direct geometry probe: 3 liked tracks along dim 0 + 1 tail skip along dim 1
    vecs = torch.zeros((1, 4, 8), dtype=torch.float32)
    vecs[0, 0:3, 0] = 1.0
    vecs[0, 3, 1] = 1.0
    dt = torch.tensor([[0.0, 120.0, 120.0, 30.0]], dtype=torch.float32)
    sb = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    vm = torch.ones((1, 4), dtype=torch.bool)
    pos_mask = torch.tensor([[True, True, True, False]], dtype=torch.bool)

    geom = compute_causal_session_geometry(vecs, dt, sb, vm, positive_mask=pos_mask)
    mu_sess = geom["mu_sess_final"][0]
    assert abs(float(mu_sess[0].item()) - 1.0) < 1e-6
    assert abs(float(mu_sess[1].item())) < 1e-6
    assert abs(float(geom["mu_long_final"][0, 1].item())) < 1e-6
    # Island prototypes must not contain the skipped dim-1 direction
    assert float(geom["island_prototypes"][0, :, 1].abs().max().item()) < 1e-6

    # End-to-end UserTasteTransformer check: perturbing a skipped track's audio must NOT alter mu_sess_final
    # while SkipVetoHead must still register has_skips=True and emit non-zero veto penalty.
    cfg = TasteXfmrConfig.from_preset("tiny")
    model = UserTasteTransformer(cfg).eval()
    ha1 = _make_audio((1, 4), seed=11)
    ha2 = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone(),
        trajectory=ha1.trajectory.clone(),
        dynamics_16=ha1.dynamics_16.clone(),
        stem_active=ha1.stem_active.clone(),
    )
    # Wildly change the skipped item at t=3
    ha2.stream_compact[0, 3] = torch.randn_like(ha2.stream_compact[0, 3]) * 5.0
    eng = ImplicitEngagement(
        completion_ratio=torch.tensor([[0.95, 0.90, 0.85, 0.05]], dtype=torch.float32),
        play_count=torch.tensor([[2.0, 1.0, 3.0, 1.0]], dtype=torch.float32),
        recency_sec=torch.tensor([[600.0, 400.0, 200.0, 50.0]], dtype=torch.float32),
        delta_prev_sec=torch.tensor([[0.0, 200.0, 200.0, 150.0]], dtype=torch.float32),
        session_boundary=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
    )
    cand = _make_audio((1, 3), seed=22)
    with torch.no_grad():
        out1 = model(ha1, eng, vm, cand_audio=cand)
        out2 = model(ha2, eng, vm, cand_audio=cand)
    assert torch.allclose(out1["mu_sess_final"], out2["mu_sess_final"], atol=1e-6)
    assert torch.allclose(out1["mu_long_final"], out2["mu_long_final"], atol=1e-6)
    assert torch.allclose(out1["island_prototypes"], out2["island_prototypes"], atol=1e-6)
    assert bool(out1["has_skips"][0].item()) is True
    assert float(out1["veto_penalty"].abs().max().item()) > 0.0


def test_packed_dataset_excludes_hist_and_overflow_targets_and_emits_log_q(tmp_path: Path) -> None:
    """Audit #9: sampled negatives exclude all hist & tgt items; no fake positives; valid log_q_correction."""
    n_cat = 40
    # Each user has 6 hist items + 6 target items (C=12 -> max_pos=3, so 3 overflow targets!)
    records = [
        UserSequenceRecord(
            user_key=f"u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            events=[
                InteractionEvent(
                    item_idx=(u * 3 + j) % n_cat,
                    timestamp=1_700_000_000.0 + j * 100.0,
                    play_count=2.0,
                    completion_ratio=0.9,
                )
                for j in range(12)
            ],
        )
        for u in range(10)
    ]
    shard_dir = tmp_path / "shards_neg"
    pack_user_sequences(
        records,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            seed=7,
            min_history_len=4,
            max_history_len=16,
            n_targets=6,
            n_catalog_items=n_cat,
            val_user_frac=0.0,
            test_user_frac=0.0,
        ),
    )
    store = CatalogAudioStore(
        stream_compact=np.zeros((n_cat, 5, 6, 256), dtype=np.float16),
        trajectory=np.zeros((n_cat, 6), dtype=np.float16),
        dynamics_16=np.zeros((n_cat, 16), dtype=np.float16),
        stem_active=np.ones((n_cat, 6, 4), dtype=np.float16),
    )
    ds = PackedTasteSequenceDataset(shard_dir, store, hist_len=16, n_candidates=12, seed=42)
    assert len(ds) == 10

    for epoch in range(3):
        ds.set_epoch(epoch)
        for i in range(len(ds)):
            s_idx, u_idx = ds.index_map[i]
            raw_u = ds.readers[s_idx].get_user(u_idx)
            full_hist = set(int(x) for x in raw_u["hist_item_idx"].tolist())
            full_tgts = set(int(x) for x in raw_u["target_item_idx"].tolist())
            sample = ds[i]

            c_idx = sample["cand_item_idx"].numpy()
            pm = sample["pos_mask"].numpy()
            sm = sample["skip_cand_mask"].numpy()
            vm = sample["cand_valid_mask"].numpy()
            log_q = sample["log_q_correction"].numpy()

            neg_slots = vm & (~pm) & (~sm)
            sampled_negs = set(int(x) for x in c_idx[neg_slots].tolist())
            # Zero false negatives from either history OR overflow targets
            assert sampled_negs.isdisjoint(full_hist)
            assert sampled_negs.isdisjoint(full_tgts)
            # Sampled-softmax log_q_correction sanity
            assert np.all(np.isfinite(log_q))
            assert np.allclose(log_q[pm], 0.0)
            assert np.all(log_q[neg_slots] <= 0.0)
            k_neg = int(neg_slots.sum())
            m_elig = n_cat - len(full_hist | full_tgts)
            expected_lq = math.log(k_neg / max(k_neg, m_elig))
            assert np.allclose(log_q[neg_slots], expected_lq, atol=1e-5)

    # Verify empty/out-of-range target user is filtered out (never fabricates valid_neg_pool[0] as positive)
    small_store = CatalogAudioStore(
        stream_compact=np.zeros((2, 5, 6, 256), dtype=np.float16),
        trajectory=np.zeros((2, 6), dtype=np.float16),
        dynamics_16=np.zeros((2, 16), dtype=np.float16),
        stem_active=np.ones((2, 6, 4), dtype=np.float16),
    )
    ds_small = PackedTasteSequenceDataset(shard_dir, small_store, hist_len=16, n_candidates=4, seed=42)
    for i in range(len(ds_small)):
        s_idx, u_idx = ds_small.index_map[i]
        raw_tgts = [int(t) for t in ds_small.readers[s_idx].get_user(u_idx)["target_item_idx"].tolist() if 0 <= int(t) < 2]
        assert len(raw_tgts) > 0
        sample = ds_small[i]
        pos_items = sample["cand_item_idx"][sample["pos_mask"]].tolist()
        assert set(pos_items).issubset(set(raw_tgts))


def test_fit_catalog_mean_wired_in_train_taste_xfmr(tmp_path: Path) -> None:
    """Audit #9: train_taste_xfmr must fit non-zero catalog_mean from train catalog (not dead zero)."""
    n_cat = 32
    rng = np.random.default_rng(123)
    records = [
        UserSequenceRecord(
            user_key=f"u_{u}",
            source_name="listenbrainz_2026_clean",
            catalog="p6",
            events=[
                InteractionEvent(item_idx=int((u * 5 + j) % n_cat), play_count=2.0)
                for j in range(6)
            ],
        )
        for u in range(20)
    ]
    shard_dir = tmp_path / "shards_cm"
    pack_user_sequences(
        records,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            seed=11,
            min_history_len=3,
            n_targets=1,
            n_catalog_items=n_cat,
            val_user_frac=0.2,
            test_user_frac=0.0,
        ),
    )
    store = CatalogAudioStore(
        stream_compact=rng.standard_normal((n_cat, 5, 6, 256)).astype(np.float16),
        trajectory=rng.standard_normal((n_cat, 6)).astype(np.float16),
        dynamics_16=rng.standard_normal((n_cat, 16)).astype(np.float16),
        stem_active=rng.uniform(0.1, 1.0, size=(n_cat, 6, 4)).astype(np.float16),
    )
    train_loader, val_loader, pop_prior, _ = build_taste_dataloaders(
        shard_dir, store, batch_size=8, hist_len=8, n_candidates=8, seed=7
    )
    cfg = TasteXfmrConfig.from_preset("tiny", use_catalog_mean_center=True)
    model = UserTasteTransformer(cfg)
    assert float(model.catalog_mean.abs().max().item()) == 0.0

    summary = train_taste_xfmr(
        model,
        train_loader,
        val_loader=val_loader,
        pop_prior=pop_prior,
        tcfg=TasteTrainConfig(
            preset="tiny",
            batch_size=8,
            hist_len=8,
            n_candidates=8,
            steps=3,
            warmup_steps=1,
            eval_every=2,
            ckpt_every=3,
            log_every=1,
            use_bf16=False,
            use_compile=False,
        ),
        work_dir=tmp_path / "work",
        device="cpu",
        run_preflight=False,
    )
    cm_norm = float(model.catalog_mean.norm().item())
    assert math.isfinite(cm_norm) and abs(cm_norm - 1.0) < 1e-4
    ckpt = torch.load(summary["ckpt_latest"], map_location="cpu", weights_only=False)
    assert float(ckpt["model_state"]["catalog_mean"].norm().item()) > 0.99
    assert float(ckpt["ema_state"]["shadow"]["catalog_mean"].norm().item()) > 0.99


def test_per_user_cf_dropout_drops_entire_user_history_and_candidates_together() -> None:
    """Audit #9: CF dropout must be per-user (not independent per-track) across history & candidates."""
    torch.manual_seed(1234)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, cf_dropout_prob=0.5)
    model = UserTasteTransformer(cfg).train()
    B, T, C = 32, 16, 6
    ha = _make_audio((B, T), seed=1, global_dim=cfg.global_acoustic_dim, mrl_dim=cfg.acoustic_mrl_dim, cf_dim=cfg.cf_dim)
    ca = _make_audio((B, C), seed=2, global_dim=cfg.global_acoustic_dim, mrl_dim=cfg.acoustic_mrl_dim, cf_dim=cfg.cf_dim)
    eng = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.9),
        play_count=torch.ones((B, T)),
        recency_sec=torch.linspace(1000.0, 10.0, T).unsqueeze(0).expand(B, T),
        delta_prev_sec=torch.full((B, T), 60.0),
        session_boundary=torch.zeros((B, T)),
    )
    h_mask = torch.ones((B, T), dtype=torch.bool)

    # Same RNG seed -> identical dropout draw; perturb cf_emb on BOTH hist & cand to detect dropped users
    ha_alt = TrackAudioFeatures(
        stream_compact=ha.stream_compact,
        trajectory=ha.trajectory,
        dynamics_16=ha.dynamics_16,
        stem_active=ha.stem_active,
        global_acoustic=ha.global_acoustic,
        acoustic_mrl_emb=ha.acoustic_mrl_emb,
        cf_emb=ha.cf_emb * -3.0 + 2.0,
    )
    ca_alt = TrackAudioFeatures(
        stream_compact=ca.stream_compact,
        trajectory=ca.trajectory,
        dynamics_16=ca.dynamics_16,
        stem_active=ca.stem_active,
        global_acoustic=ca.global_acoustic,
        acoustic_mrl_emb=ca.acoustic_mrl_emb,
        cf_emb=ca.cf_emb * -3.0 + 2.0,
    )

    with torch.no_grad():
        torch.manual_seed(999)
        out1 = model(ha, eng, h_mask, cand_audio=ca)
        torch.manual_seed(999)
        out2 = model(ha_alt, eng, h_mask, cand_audio=ca_alt)

    # For each dropped user, BOTH hist and cand CF were zeroed -> logits must be IDENTICAL!
    per_user_diff = (out1["logits"] - out2["logits"]).abs().max(dim=-1).values
    n_fully_dropped = int((per_user_diff < 1e-6).sum().item())
    n_kept = int((per_user_diff > 1e-4).sum().item())
    # With p=0.5 and B=32, independent per-track dropout would give P(full drop) = 0.5^(16+6) < 1e-6 (0 users).
    # Per-user dropout gives ~16 fully dropped users and ~16 kept users.
    assert 6 <= n_fully_dropped <= 26, f"expected ~16 fully-dropped 0%-CF users, got {n_fully_dropped}"
    assert 6 <= n_kept <= 26, f"expected ~16 kept CF users, got {n_kept}"


def test_ug1k_blocklist_scopes_indices_to_chunk_status_ok_while_blocking_all_metadata(tmp_path: Path) -> None:
    """Audit #9: ug1k catalog_tracks index blocklist uses WHERE chunk_status='ok' while metadata blocks all."""
    ug_dir = tmp_path / "bench_underground_1k"
    ug_dir.mkdir(parents=True)
    db_path = ug_dir / "corpus.sqlite"
    con = sqlite3.connect(db_path)
    try:
        con.execute("CREATE TABLE users (username TEXT)")
        con.execute("INSERT INTO users VALUES ('eval_u1')")
        con.execute(
            "CREATE TABLE catalog_tracks ("
            "track_id INTEGER PRIMARY KEY, artist TEXT, title TEXT, "
            "recording_mbid TEXT, artist_mbid TEXT, chunk_status TEXT)"
        )
        rows = [
            (1, "Artist A", "Song 1", "rmb1", "amb1", "ok"),
            (2, "Artist B", "Song 2", "rmb2", "amb2", "failed"),
            (3, "Artist C", "Song 3", "rmb3", "amb3", "ok"),
            (4, "Artist D", "Song 4", "rmb4", "amb4", "pending"),
            (5, "Artist E", "Song 5", "rmb5", "amb5", "ok"),
        ]
        con.executemany("INSERT INTO catalog_tracks VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.commit()
    finally:
        con.close()

    bl = ZeroLeakageBlocklist.from_data_dir(tmp_path, block_ug1k_eval_tracks=True)
    # Exactly 3 ok rows -> positional catalog indices {0, 1, 2}, NOT 5!
    assert bl.blocked_track_indices["ug1k"] == {0, 1, 2}
    # All 5 rows' metadata remain blocked so zero artist+title bypass occurs
    for _, art, tit, _, _, _ in rows:
        assert bl.is_track_blocked(artist=art, title=tit)[0] is True


def test_dpo_uses_reverse_kl_not_forward_kl() -> None:
    """Audit #13: DPO KL anchor must be reverse KL(pi_theta || pi_ref), not mode-covering forward KL."""
    crit = TasteXfmrDPOLoss(TasteXfmrDPOConfig(beta=0.1, kl_anchor_weight=1.0))
    # Reference places ~99.98% mass on popularity trap at index 0; policy suppresses index 0 onto index 1.
    ref_logits = torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    pol_logits = torch.tensor([[-10.0, 5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    valid_mask = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)

    _, m_unmasked = crit(
        pol_logits[:, 1],
        pol_logits[:, 0],
        ref_logits[:, 1],
        ref_logits[:, 0],
        policy_logits_full=pol_logits,
        ref_logits_full=ref_logits,
        return_metrics=True,
    )
    log_p = F.log_softmax(pol_logits, dim=-1)
    log_r = F.log_softmax(ref_logits, dim=-1)
    expected_rev_kl = float((torch.softmax(pol_logits, dim=-1) * (log_p - log_r)).sum(dim=-1).mean().item())
    forward_kl = float((torch.softmax(ref_logits, dim=-1) * (log_r - log_p)).sum(dim=-1).mean().item())
    assert abs(m_unmasked["loss_kl"] - expected_rev_kl) < 1e-5
    assert m_unmasked["loss_kl"] < forward_kl - 5.0

    # Masked branch must also match exact reverse KL over valid candidates only
    _, m_masked = crit(
        pol_logits[:, 1],
        pol_logits[:, 0],
        ref_logits[:, 1],
        ref_logits[:, 0],
        policy_logits_full=pol_logits,
        ref_logits_full=ref_logits,
        cand_valid_mask=valid_mask,
        return_metrics=True,
    )
    p_m = pol_logits[:, :4]
    r_m = ref_logits[:, :4]
    expected_masked_rev_kl = float(
        (torch.softmax(p_m, dim=-1) * (F.log_softmax(p_m, dim=-1) - F.log_softmax(r_m, dim=-1))).sum(dim=-1).mean().item()
    )
    assert abs(m_masked["loss_kl"] - expected_masked_rev_kl) < 1e-5


def test_dpo_miner_wires_is_implicit_skip_and_eliminates_1000_priority_collision() -> None:
    """Audit #13: mine_dpo_preference_indices wires is_implicit_skip & uses scale-invariant tier selection."""
    # Row 0: candidate 3 is an implicit skip via dt=15s < 0.4 * 200s, even with extreme -9000 logit
    # while non-skip candidate 1 has +9000 logit (18,000 gap >> old +2000 offset).
    # Row 1: no skip; candidate 2 is a pop-trap with -9000 logit while non-trap candidate 1 has +9000 logit.
    ref_logits = torch.tensor(
        [
            [0.0, 9000.0, 5000.0, -9000.0],
            [0.0, 9000.0, -9000.0, 100.0],
        ],
        dtype=torch.float32,
    )
    pos_mask = torch.tensor(
        [
            [True, False, False, False],
            [True, False, False, False],
        ],
        dtype=torch.bool,
    )
    cand_pop = torch.tensor(
        [
            [0.01, 0.05, 0.99, 0.02],
            [0.01, 0.05, 0.99, 0.02],
        ],
        dtype=torch.float32,
    )
    cand_dt = torch.tensor(
        [
            [180.0, 180.0, 180.0, 15.0],
            [180.0, 180.0, 180.0, 180.0],
        ],
        dtype=torch.float32,
    )
    cand_dur = torch.full((2, 4), 200.0, dtype=torch.float32)

    mined = mine_dpo_preference_indices(
        ref_logits,
        pos_mask,
        cand_dt_sec=cand_dt,
        cand_dur_prev_sec=cand_dur,
        skip_dt_ratio=0.40,
        cand_pop=cand_pop,
        pop_trap_quantile=0.75,
    )
    assert mined["pair_valid_mask"].tolist() == [True, True]
    # Row 0 MUST choose implicit skip (index 3) despite -9000 vs +9000 logit gap
    assert int(mined["rejected_idx"][0].item()) == 3
    # Row 1 MUST choose pop-trap (index 2) despite -9000 vs +9000 logit gap
    assert int(mined["rejected_idx"][1].item()) == 2

    # History-level implicit skip detection propagates to matching candidate via hist_item_idx/cand_item_idx
    mined_hist = mine_dpo_preference_indices(
        torch.tensor([[0.0, 9000.0, -9000.0]], dtype=torch.float32),
        torch.tensor([[True, False, False]], dtype=torch.bool),
        hist_item_idx=torch.tensor([[10, 20]], dtype=torch.long),
        hist_mask=torch.tensor([[True, True]], dtype=torch.bool),
        hist_dt_sec=torch.tensor([[180.0, 10.0]], dtype=torch.float32),
        hist_dur_prev_sec=torch.tensor([[200.0, 200.0]], dtype=torch.float32),
        cand_item_idx=torch.tensor([[99, 11, 20]], dtype=torch.long),
        skip_dt_ratio=0.40,
    )
    assert int(mined_hist["rejected_idx"][0].item()) == 2


def test_eval_bridge_ultra_indie_tier_masks_candidates_and_targets() -> None:
    """Audit #15: ultra/indie metrics must restrict BOTH candidates and targets to the popularity tier."""
    # 6 items: items 0,1,2 are ultra; items 3,4,5 are indie.
    # For user 0, ultra positive is item 0 (score 1.0), ultra negatives are items 1,2 (scores 0.0, -1.0),
    # while indie negatives items 3,4,5 have HUGE scores (100.0)!
    # When candidates are properly masked to ultra items only, ultra_underground_ndcg@20_peak MUST be 1.0!
    scores = np.array(
        [
            [1.0, 0.0, -1.0, 100.0, 100.0, 100.0],
            [1.0, 0.0, -1.0, 100.0, 100.0, 100.0],
        ],
        dtype=np.float64,
    )
    pos_mask = np.array(
        [
            [True, False, False, False, False, False],
            [False, False, False, True, False, False],
        ],
        dtype=bool,
    )
    cand_mask = np.ones((2, 6), dtype=bool)
    arts = np.arange(6, dtype=np.int64)
    ultra_items = np.array([True, True, True, False, False, False], dtype=bool)

    res = evaluate_scores_apples_to_apples(
        val_scores=scores,
        val_pos_mask=pos_mask,
        val_cand_mask=cand_mask,
        test_scores=scores,
        test_pos_mask=pos_mask,
        test_cand_mask=cand_mask,
        track_artist_id=arts,
        ultra_item_mask=ultra_items,
    )
    # Item 0 is top-ranked within ultra candidates [0,1,2] despite indie items having score 100.0
    assert abs(res["ultra_underground_ndcg@20_peak"] - 1.0) < 1e-9
    # Item 3 ties with items 4,5 within indie candidates [3,4,5] -> valid finite score in (0, 1)
    assert 0.0 < res["indie_underground_ndcg@20_peak"] < 1.0
