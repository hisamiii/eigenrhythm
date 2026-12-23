"""Deterministic CPU regression & adversarial mutant tests for ADVERSARIAL_AUDIT_EIGEN_1 (P0-1..P0-9 + P1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from eigenrhythm.bench.eval_harness import HardGateViolation, assert_zero_leakage
from eigenrhythm.bench.external_lb_cf import (
    compute_external_rdlae_fease_matrix,
    fit_debiased_taste_precision,
)
from eigenrhythm.bench.v2_inductive_eval import _whiten_with_health_guard
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.encoder_v2.distill import (
    CompiledPostBackwardStep,
    apply_cautious_weight_decay_from_update,
    snapshot_cautious_wd_params,
)
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.phase8_wave1 import compute_whitened_atypicality
from eigenrhythm.model.unified_v3 import build_temporal_stats_embedding
from eigenrhythm.taste_xfmr.gradcache_cotrain import (
    ANTI_CONE_HEAD_NAMES,
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    _param_is_no_decay,
    compute_gradcache_aux_losses,
    pack_unique_track_batch,
    save_cotrain_checkpoints,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.train import CatalogAudioStore

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _make_tiny_frontend_store(n_items: int, n_frames: int = 144, seed: int = 7) -> Any:
    from eigenrhythm.taste_xfmr.gradcache_cotrain import InMemoryFrontendStore

    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(n_items, 240, n_frames, generator=g, dtype=torch.float32) * 0.25
    scales = torch.ones(n_items, 240, 2, dtype=torch.float32)
    aux = torch.randn(n_items, n_frames, 4, generator=g, dtype=torch.float32) * 0.1
    return InMemoryFrontendStore(feats, aux, scales)


def _make_tiny_encoder_and_taste(
    *,
    n_aspects: int = 0,
    n_pos_prototypes: int = 0,
    seed: int = 11,
) -> tuple[EncoderV2Base, UserTasteTransformer]:
    torch.manual_seed(seed)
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
        use_qk_norm=True,
        drop_ratio=0.0,
        mxu_align_tokens=0,
        attn_impl="sdpa",
        fused_layer_weighting=True,
        use_block_attnres=False,
        loop_upper_repeats=1,
        with_teacher_heads=False,
        with_acoustic_mrl_head=True,
        acoustic_mrl_dim=256,
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=64,
        cf_side_adapter_ffn_dim=128,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=2,
        isolate_dynamics_trunk=True,
        use_subln=True,
        contiguous_energy_bands=True,
        use_trajectory_delta=False,
        cf_per_group_norm=True,
        use_clap2_l_head=True,
        clap2_l_dim=960,
    )
    enc = EncoderV2Base(enc_cfg)
    t_cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True)
    t_cfg = TasteXfmrConfig(
        **{
            **t_cfg.to_dict(),
            "dropout": 0.0,
            "cf_dropout_prob": 0.0,
            "global_acoustic_dim": 1536 if n_aspects > 0 else 2496,
            "clap2_l_dim": 960 if n_aspects > 0 else 0,
            "n_aspects": n_aspects,
            "d_aspect": 16 if n_aspects > 0 else 0,
            "n_pos_prototypes": n_pos_prototypes,
            "use_max_prototype_routing": (n_aspects > 0),
            "causal_heard_section_mask": True,
        }
    )
    taste = UserTasteTransformer(t_cfg)
    return enc, taste


def _make_tiny_batch(
    *,
    B: int = 4,
    T: int = 8,
    C: int = 12,
    n_items: int = 40,
    with_causal: bool = False,
    seed: int = 19,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    h_idx = torch.from_numpy(rng.integers(0, n_items - 4, size=(B, T), dtype=np.int64))
    h_mask = torch.ones((B, T), dtype=torch.bool)
    cand_items = torch.arange(C, dtype=torch.long)
    pos_mask = torch.zeros((B, C), dtype=torch.bool)
    for b in range(B):
        pos_mask[b, b % C] = True
    eng = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.76, dtype=torch.float32),
        play_count=torch.ones((B, T), dtype=torch.float32),
        recency_sec=torch.zeros((B, T), dtype=torch.float32),
        delta_prev_sec=torch.full((B, T), 180.0, dtype=torch.float32),
        session_boundary=torch.zeros((B, T), dtype=torch.float32),
        completion_is_proxy=True,
    )
    batch: dict[str, Any] = {
        "hist_item_idx": h_idx,
        "cand_item_idx": cand_items,
        "cand_artist_id": torch.arange(C, dtype=torch.long) + 100,
        "target_artist_id": torch.arange(B, dtype=torch.long) + 100,
        "hist_engagement": eng,
        "hist_mask": h_mask,
        "pos_mask": pos_mask,
        "cand_valid_mask": torch.ones((B, C), dtype=torch.bool),
    }
    if with_causal:
        # Include a target at t = T - 1 whose item_idx is NOT in h_idx (tests P0-2 t=L-1 packing!)
        c_pos = torch.tensor([[1, 2, 3, T - 1]] * B, dtype=torch.long)
        c_item = torch.zeros((B, 4), dtype=torch.long)
        for b in range(B):
            c_item[b, 0] = h_idx[b, 2]
            c_item[b, 1] = h_idx[b, 3]
            c_item[b, 2] = h_idx[b, 4]
            c_item[b, 3] = n_items - 1 - (b % 3)  # strictly outside h_idx!
        batch["causal_pos"] = c_pos
        batch["causal_item_idx"] = c_item
        batch["causal_artist_id"] = torch.arange(B * 4, dtype=torch.long).reshape(B, 4) + 500
        batch["causal_valid_mask"] = torch.ones((B, 4), dtype=torch.bool)
        batch["causal_hist_mask"] = h_mask.clone()
    return batch


def _write_synthetic_causal22k_shards(
    shards_dir: Path,
    *,
    n_users: int = 24,
    n_catalog: int = 120,
    with_v2_plays: bool = False,
) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    user_ptr = [0]
    user_split = []
    item_idx = []
    completion = []
    delta_prev = []
    session_boundary = []
    artist_id = []
    timestamp = []
    plays_so_far = []
    for u in range(n_users):
        split = 0 if u < (n_users - 4) else 1
        user_split.append(split)
        L = 48
        ts = 1_700_000_000 + np.cumsum(rng.integers(60, 600, size=L))
        # Ensure train/val unseen artist disjointness
        if split == 0:
            items = rng.integers(0, n_catalog // 2, size=L, dtype=np.int64)
            arts = (items % 20).astype(np.int64)
        else:
            items = rng.integers(n_catalog // 2, n_catalog, size=L, dtype=np.int64)
            arts = (20 + (items % 20)).astype(np.int64)
            # Ensure last item's artist is distinct from earlier items so val_clean_entries is non-empty
            arts[-1] = 45 + (u % 4)
        seen_counts: dict[int, int] = {}
        for t in range(L):
            it = int(items[t])
            seen_counts[it] = seen_counts.get(it, 0) + 1
            plays_so_far.append(seen_counts[it])
        item_idx.extend(items.tolist())
        artist_id.extend(arts.tolist())
        timestamp.extend(ts.tolist())
        completion.extend([0.76] * L)
        delta_prev.extend([180.0] * L)
        session_boundary.extend([1.0] + [0.0] * (L - 1))
        user_ptr.append(len(item_idx))

    np.save(shards_dir / "user_ptr.npy", np.asarray(user_ptr, dtype=np.int64))
    np.save(shards_dir / "user_split.npy", np.asarray(user_split, dtype=np.int8))
    np.save(shards_dir / "item_idx.npy", np.asarray(item_idx, dtype=np.int32))
    np.save(shards_dir / "completion.npy", np.asarray(completion, dtype=np.float16))
    np.save(shards_dir / "delta_prev_sec.npy", np.asarray(delta_prev, dtype=np.float32))
    np.save(shards_dir / "session_boundary.npy", np.asarray(session_boundary, dtype=np.float32))
    np.save(shards_dir / "artist_id.npy", np.asarray(artist_id, dtype=np.int32))
    np.save(shards_dir / "timestamp.npy", np.asarray(timestamp, dtype=np.int64))
    if with_v2_plays:
        np.save(shards_dir / "plays_so_far_track.npy", np.asarray(plays_so_far, dtype=np.int32))
    manifest = {
        "schema_version": "lb_causal22k_csr_v1",
        "leakage_audit": {
            "zero_overlap_verified": True,
            "final_test_user_overlap_train": 0,
            "final_test_user_overlap_val": 0,
            "final_test_unseen_artist_overlap_all_kept": 0,
            "blocked_track_overlap_all_kept": 0,
        },
    }
    (shards_dir / "manifest.json").write_text(json.dumps(manifest))


# ---------------------------------------------------------------------------
# P0-1: Detached MoCo cone collapse + cf_emb in ANTI_CONE_HEAD_NAMES
# ---------------------------------------------------------------------------


def test_p0_1_moco_decoupled_encoder_zero_cone_pull_and_cf_anti_cone() -> None:
    assert "cf_emb" in ANTI_CONE_HEAD_NAMES

    # Verify cf_emb gets penalized by head_mean_norm_weight
    cfg = GradCacheCoTrainConfig(head_mean_norm_weight=0.50)
    g_cone = torch.Generator().manual_seed(9)
    z_aligned = (torch.ones((16, 16), dtype=torch.float32) + 0.1 * torch.randn(16, 16, generator=g_cone)).requires_grad_(True)
    vm = torch.ones((16,), dtype=torch.bool)
    out_aligned = compute_gradcache_aux_losses(
        {"cf_emb": z_aligned},
        vm,
        global_head_order=(),
        global_head_dims=(),
        cfg=cfg,
    )
    assert float(out_aligned["head_mean_norm"].item()) > 0.99
    out_aligned["weighted_total"].backward()
    assert z_aligned.grad is not None and float(z_aligned.grad.abs().max().item()) > 0.0

    # Verify AudioEncoder receives identical balanced live-only gradients with or without MoCo queue,
    # while TasteXfmr still receives MoCo-augmented gradients!
    fe = _make_tiny_frontend_store(n_items=40, seed=3)
    batch = _make_tiny_batch(B=4, T=6, C=10, n_items=40, seed=5)

    enc_live, taste_live = _make_tiny_encoder_and_taste(seed=101)
    enc_moco, taste_moco = _make_tiny_encoder_and_taste(seed=101)

    tr_live = GradCacheCoTrainer(
        enc_live,
        taste_live,
        fe,  # type: ignore[arg-type]
        GradCacheCoTrainConfig(u_static=36, micro_bs=12, moco_neg_k=0, anchor_weight=0.0, use_bf16=False, use_compile=False),
        device="cpu",
    )
    tr_moco = GradCacheCoTrainer(
        enc_moco,
        taste_moco,
        fe,  # type: ignore[arg-type]
        GradCacheCoTrainConfig(u_static=36, micro_bs=12, moco_neg_k=32, anchor_weight=0.0, use_bf16=False, use_compile=False),
        device="cpu",
    )
    # Seed MoCo queue with 20 distinct track IDs disjoint from live pool [0..9]
    with torch.no_grad():
        q_tids = torch.arange(15, 35, dtype=torch.long)
        q_aids = q_tids + 500
        uf, us, ua = fe.read_batch(q_tids)
        z_q = tr_moco.encoder_mb_mod(uf, us, ua)
        tr_moco._init_or_append_moco_queue(z_q, torch.arange(len(q_tids)), q_tids, q_aids)

    torch.manual_seed(777)
    tr_live.step(batch, step_optimizers=False, return_metrics=True)
    torch.manual_seed(777)
    tr_moco.step(batch, step_optimizers=False, return_metrics=True)

    enc_diffs = [
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(enc_live.parameters(), enc_moco.parameters(), strict=True)
        if p1.requires_grad and p1.grad is not None and p2.grad is not None
    ]
    assert enc_diffs and max(enc_diffs) < 1e-5, f"MoCo leaked unbalanced grad to AudioEncoder: max_diff={max(enc_diffs)}"

    # Mutant check: TasteXfmr MUST see the MoCo negatives (grads differ between Q=0 and Q=20!)
    taste_diffs = [
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(taste_live.parameters(), taste_moco.parameters(), strict=True)
        if p1.requires_grad and p1.grad is not None and p2.grad is not None
    ]
    assert max(taste_diffs) > 1e-4, "Mutant failed: TasteXfmr did not consume MoCo queue negatives!"


# ---------------------------------------------------------------------------
# P0-2: k_causal Wave-0 aspect_head routing, history masking, and t=L-1 packing
# ---------------------------------------------------------------------------


def test_p0_2_k_causal_routes_wave0_aspect_head_and_packs_last_target() -> None:
    fe = _make_tiny_frontend_store(n_items=40, seed=13)
    enc, taste = _make_tiny_encoder_and_taste(n_aspects=6, n_pos_prototypes=8, seed=22)
    batch = _make_tiny_batch(B=4, T=6, C=10, n_items=40, with_causal=True, seed=23)

    # Verify pack_unique_track_batch includes c_item (t = L - 1 target not in h_idx)
    packed = pack_unique_track_batch(
        batch["hist_item_idx"],
        batch["cand_item_idx"],
        u_static=40,
        n_catalog_items=40,
        hist_mask=batch["hist_mask"],
        cand_valid_mask=batch["cand_valid_mask"],
        extra_item_idx=batch["causal_item_idx"],
        extra_valid_mask=batch["causal_valid_mask"],
    )
    packed_set = set(packed.unique_track_ids[: packed.n_unique_cached].tolist())
    for tid in batch["causal_item_idx"][batch["causal_valid_mask"]].tolist():
        assert tid in packed_set, f"t=L-1 causal target {tid} was dropped from packed batch!"

    # Run k_causal loss strictly (zero out anchor loss weight by using _compute_multi_target_causal_loss directly)
    trainer = GradCacheCoTrainer(
        enc,
        taste,
        fe,  # type: ignore[arg-type]
        GradCacheCoTrainConfig(
            u_static=40,
            micro_bs=20,
            k_causal=4,
            causal_loss_weight=1.0,
            use_bf16=False,
            use_compile=False,
        ),
        device="cpu",
    )
    uf, us, ua = fe.read_batch(packed.unique_track_ids)
    with torch.no_grad():
        z_t = trainer.encoder_mb_mod(uf, us, ua)
    z_leaf = tuple(z.detach().requires_grad_(True) for z in z_t)
    taste.zero_grad(set_to_none=True)
    loss_c = trainer._compute_multi_target_causal_loss(
        z_leaf,
        packed,
        batch,
        {"hist_mask": batch["hist_mask"], "hist_engagement": batch["hist_engagement"]},
        batch["hist_item_idx"],
    )
    assert torch.isfinite(loss_c)
    loss_c.backward()
    assert taste.aspect_head is not None
    asp_grad = float(taste.aspect_head.aspect_query_proj.weight.grad.abs().max().item())
    gate_grad = float(taste.aspect_head.aspect_gate_head[1].weight.grad.abs().max().item())
    blend_grad = float(taste.aspect_head.aspect_blend_logit.grad.abs().max().item())
    assert asp_grad > 0.0, "P0-2 regression: aspect_head.aspect_query_proj got zero grad from k_causal!"
    assert gate_grad > 0.0, "P0-2 regression: aspect_head.aspect_gate_head got zero grad from k_causal!"
    assert blend_grad > 0.0, "P0-2 regression: aspect_head.aspect_blend_logit got zero grad from k_causal!"


# ---------------------------------------------------------------------------
# P0-3: freeze_encoder_steps=50 preflight force_unfrozen_encoder & MoCo no-pollute
# ---------------------------------------------------------------------------


def test_p0_3_preflight_force_unfrozen_and_moco_no_pollute() -> None:
    fe = _make_tiny_frontend_store(n_items=40, seed=31)
    enc, taste = _make_tiny_encoder_and_taste(seed=32)
    batch = _make_tiny_batch(B=4, T=6, C=10, n_items=40, seed=33)

    trainer = GradCacheCoTrainer(
        enc,
        taste,
        fe,  # type: ignore[arg-type]
        GradCacheCoTrainConfig(
            u_static=36,
            micro_bs=12,
            freeze_encoder_steps=50,
            moco_neg_k=32,
            anchor_weight=0.0,
            use_bf16=False,
            use_compile=False,
        ),
        device="cpu",
    )
    # Without force_unfrozen_encoder at global_step=0, encoder is frozen and MoCo is NOT polluted when step_optimizers=False
    m_frozen = trainer.step(batch, step_optimizers=False, return_metrics=True, force_unfrozen_encoder=False)
    assert m_frozen["encoder_frozen"] is True
    assert m_frozen["enc_grad_norm"] == 0.0
    assert trainer._moco_queue_valid is None

    # With force_unfrozen_encoder=True (preflight gate), Pass 3 executes and MoCo is STILL not polluted!
    m_preflight = trainer.step(batch, step_optimizers=False, return_metrics=True, force_unfrozen_encoder=True)
    assert m_preflight["encoder_frozen"] is False
    assert m_preflight["enc_grad_norm"] > 0.0
    assert trainer._moco_queue_valid is None

    # Executed u_eff FLOPs override scales FLOPs strictly below u_static
    f_full = trainer.estimate_step_flops_breakdown(batch_size=4, hist_len=6, n_candidates=10)["total_hw_flops"]
    f_eff = trainer.estimate_step_flops_breakdown(
        batch_size=4, hist_len=6, n_candidates=10, u_static_override=12
    )["total_hw_flops"]
    assert f_eff < f_full


# ---------------------------------------------------------------------------
# P0-4: MoCo intra-queue dedup keeps newest slot + no step-1 best lock-in
# ---------------------------------------------------------------------------


def test_p0_4_moco_dedup_keeps_newest_slot() -> None:
    fe = _make_tiny_frontend_store(n_items=40, seed=41)
    enc, taste = _make_tiny_encoder_and_taste(seed=42)
    batch = _make_tiny_batch(B=2, T=4, C=6, n_items=40, seed=43)

    trainer = GradCacheCoTrainer(
        enc,
        taste,
        fe,  # type: ignore[arg-type]
        GradCacheCoTrainConfig(u_static=24, micro_bs=12, moco_neg_k=16, anchor_weight=0.0, use_bf16=False, use_compile=False),
        device="cpu",
    )
    # Enqueue track IDs [20, 21, 22] with sentinel value 1.0, then re-enqueue [20, 21, 23] with sentinel value 7.0
    uf, us, ua = fe.read_batch(torch.arange(6))
    with torch.no_grad():
        z_old = tuple(torch.full_like(t, 1.0) for t in trainer.encoder_mb_mod(uf[:3], us[:3], ua[:3]))
        z_new = tuple(torch.full_like(t, 7.0) for t in trainer.encoder_mb_mod(uf[:3], us[:3], ua[:3]))
        trainer._init_or_append_moco_queue(z_old, torch.arange(3), torch.tensor([20, 21, 22]), torch.tensor([200, 201, 202]))
        trainer._init_or_append_moco_queue(z_new, torch.arange(3), torch.tensor([20, 21, 23]), torch.tensor([200, 201, 203]))

    live_cand = TrackAudioFeatures(
        stream_compact=torch.zeros(6, 5, 6, 256),
        trajectory=torch.zeros(6, 6),
        dynamics_16=torch.zeros(6, 16),
        stem_active=torch.zeros(6, 6, 4),
        global_acoustic=torch.zeros(6, 2496),
        acoustic_mrl_emb=torch.zeros(6, 256),
        cf_emb=torch.zeros(6, 256),
    )
    aug_audio, _, aug_vm, _, _ = trainer._build_moco_augmented_candidates(
        live_cand,
        batch,
        {"pos_mask": batch["pos_mask"], "cand_valid_mask": batch["cand_valid_mask"]},
        batch["hist_item_idx"],
        batch["cand_item_idx"],
    )
    # 6 live + 4 unique queue tracks {20, 21, 22, 23} (NOT 6 + 6!)
    assert aug_audio.stream_compact.shape[0] == 6 + 4
    assert aug_vm is not None and aug_vm.shape == (2, 10)
    # Queue tracks 20 and 21 must carry newest sentinel 7.0, while 22 carries 1.0 and 23 carries 7.0
    q_vals = sorted([round(float(aug_audio.dynamics_16[6 + i, 0].item()), 1) for i in range(4)])
    assert q_vals == [1.0, 7.0, 7.0, 7.0], f"Expected newest slots [1.0, 7.0, 7.0, 7.0], got {q_vals}"


# ---------------------------------------------------------------------------
# P0-5: completion proxy preserves sections k=4,5 + plays_so_far_track loaded
# ---------------------------------------------------------------------------


def test_p0_5_proxy_completion_preserves_sections_and_loads_plays_so_far(tmp_path: Path) -> None:
    _, taste = _make_tiny_encoder_and_taste(seed=51)
    taste.eval()
    B, T, K = 2, 4, 6
    g = torch.Generator().manual_seed(52)
    ha1 = TrackAudioFeatures(
        stream_compact=torch.randn(B, T, 5, K, 256, generator=g),
        trajectory=torch.randn(B, T, 6, generator=g),
        dynamics_16=torch.randn(B, T, 16, generator=g),
        stem_active=torch.ones(B, T, K, 4),
        global_acoustic=torch.randn(B, T, 2496, generator=g),
        acoustic_mrl_emb=torch.randn(B, T, 256, generator=g),
        cf_emb=torch.randn(B, T, 256, generator=g),
    )
    ha2 = TrackAudioFeatures(
        stream_compact=ha1.stream_compact.clone(),
        trajectory=ha1.trajectory.clone(),
        dynamics_16=ha1.dynamics_16.clone(),
        stem_active=ha1.stem_active.clone(),
        global_acoustic=ha1.global_acoustic.clone(),
        acoustic_mrl_emb=ha1.acoustic_mrl_emb.clone(),
        cf_emb=ha1.cf_emb.clone(),
    )
    # Perturb section k=5 strictly
    ha2.stream_compact[:, :, :, 5, :] += 5.0
    h_mask = torch.ones((B, T), dtype=torch.bool)

    # Proxy engagement tier (0.55): must NOT drop sections k=4, 5
    eng_proxy = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.55),
        play_count=torch.ones((B, T)),
        recency_sec=torch.zeros((B, T)),
        delta_prev_sec=torch.full((B, T), 180.0),
        session_boundary=torch.zeros((B, T)),
        completion_is_proxy=True,
    )
    with torch.no_grad():
        c1 = taste.encode_history_causal(ha1, eng_proxy, h_mask)["hist_ctx"]
        c2 = taste.encode_history_causal(ha2, eng_proxy, h_mask)["hist_ctx"]
    assert float((c1 - c2).abs().max().item()) > 1e-3, "P0-5 regression: section k=5 was dropped on proxy completion!"

    # Mutant: explicit skip MUST still mask unheard section k=5 -- but only via the
    # SHIFTED field. prev_is_skip_proxy[t] == is_skip_proxy[t-1] (gap ts[t]-ts[t-1])
    # is observed at t; unshifted is_skip_proxy[t] encodes ts[t+1]-ts[t] (next-event
    # timing) and must never gate heard sections (skip-proxy causality fix).
    eng_skip = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.15),
        play_count=torch.ones((B, T)),
        recency_sec=torch.zeros((B, T)),
        delta_prev_sec=torch.full((B, T), 180.0),
        session_boundary=torch.zeros((B, T)),
        prev_is_skip_proxy=torch.ones((B, T)),
        is_skip_proxy=torch.ones((B, T)),  # ignored by the model (unshifted)
        completion_is_proxy=True,
    )
    with torch.no_grad():
        s1 = taste.encode_history_causal(ha1, eng_skip, h_mask)["hist_ctx"]
        s2 = taste.encode_history_causal(ha2, eng_skip, h_mask)["hist_ctx"]
    # Shifted skip at every position masks unheard section k=5 everywhere: prev[t]
    # is observed in-history information at every t, so no last-valid carve-out
    # remains (the old unshifted path masked the last valid position instead).
    assert float((s1 - s2).abs().max().item()) == 0.0

    # Control: unshifted is_skip_proxy alone (prev=None) must NOT mask anything --
    # the proxy-tier default keeps all K sections (fail-safe, zero future dependence).
    eng_is_only = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.15),
        play_count=torch.ones((B, T)),
        recency_sec=torch.zeros((B, T)),
        delta_prev_sec=torch.full((B, T), 180.0),
        session_boundary=torch.zeros((B, T)),
        is_skip_proxy=torch.ones((B, T)),
        completion_is_proxy=True,
    )
    with torch.no_grad():
        u1 = taste.encode_history_causal(ha1, eng_is_only, h_mask)["hist_ctx"]
        u2 = taste.encode_history_causal(ha2, eng_is_only, h_mask)["hist_ctx"]
    assert float((u1 - u2).abs().max().item()) > 1e-3, (
        "unshifted is_skip_proxy must not gate heard sections (causality regression)"
    )

    # Verify Causal22kDataset loads plays_so_far_track.npy into h_play
    from train_tastexfmr_causal22k import Causal22kDataset

    _write_synthetic_causal22k_shards(tmp_path / "shards_v2_plays", n_users=24, n_catalog=120, with_v2_plays=True)
    ds = Causal22kDataset(tmp_path / "shards_v2_plays", n_catalog=120, hist_len=32, max_val_users=0, seed=7)
    assert ds.plays_so_far_track is not None
    b = ds.sample_batch_np(np.random.default_rng(7), batch_size=8, k_causal=4, n_extra_negs=0)
    assert float(b["h_play"].max()) > 1.0, "P0-5 regression: plays_so_far_track.npy not loaded into h_play!"


# ---------------------------------------------------------------------------
# P0-6: h_rec future-timestamp leakage fixed in causal22k & CSR sampler
# ---------------------------------------------------------------------------


def test_p0_6_h_rec_zeroed_in_causal_and_reanchored_in_csr_sampler(tmp_path: Path) -> None:
    from train_gradcache_cotrain import Causal22kCSRBatchSampler
    from train_tastexfmr_causal22k import Causal22kDataset, _check_causal_prefix_leakage

    _write_synthetic_causal22k_shards(tmp_path / "shards_v1", n_users=24, n_catalog=120, with_v2_plays=False)
    ds = Causal22kDataset(tmp_path / "shards_v1", n_catalog=120, hist_len=40, max_val_users=0, seed=9, load_v2_signals=False)
    _, taste = _make_tiny_encoder_and_taste(seed=61)
    taste.eval()

    g = torch.Generator().manual_seed(62)
    cat = TrackAudioFeatures(
        stream_compact=torch.randn(120, 5, 6, 256, generator=g),
        trajectory=torch.randn(120, 6, generator=g),
        dynamics_16=torch.randn(120, 16, generator=g),
        stem_active=torch.ones(120, 6, 4),
        global_acoustic=torch.randn(120, 2496, generator=g),
        acoustic_mrl_emb=torch.randn(120, 256, generator=g),
        cf_emb=torch.randn(120, 256, generator=g),
    )
    # Must pass with exact 0.0 diff even under future timestamp perturbation!
    diff = _check_causal_prefix_leakage(taste, cat, ds, torch.device("cpu"))
    assert diff == 0.0

    # Mutant check: feeding raw future-anchored h_rec directly into encode_history_causal DOES leak!
    b = ds.sample_batch_np(np.random.default_rng(77), 4, k_causal=4, balanced_users=False, n_extra_negs=0)
    h_idx = torch.from_numpy(b["h_idx"])
    h_mask = torch.from_numpy(b["h_mask"])
    ha = TrackAudioFeatures(
        stream_compact=cat.stream_compact[h_idx],
        trajectory=cat.trajectory[h_idx],
        dynamics_16=cat.dynamics_16[h_idx],
        stem_active=cat.stem_active[h_idx],
        global_acoustic=cat.global_acoustic[h_idx],
        acoustic_mrl_emb=cat.acoustic_mrl_emb[h_idx],
        cf_emb=cat.cf_emb[h_idx],
    )
    eng_raw1 = ImplicitEngagement(
        completion_ratio=torch.from_numpy(b["h_comp"]),
        play_count=torch.from_numpy(b["h_play"]),
        recency_sec=torch.from_numpy(b["h_rec"]),
        delta_prev_sec=torch.from_numpy(b["h_dp"]),
        session_boundary=torch.from_numpy(b["h_sb"]),
        completion_is_proxy=True,
    )
    eng_raw2 = ImplicitEngagement(
        completion_ratio=eng_raw1.completion_ratio,
        play_count=eng_raw1.play_count,
        recency_sec=eng_raw1.recency_sec + 86400.0 * 30.0,
        delta_prev_sec=eng_raw1.delta_prev_sec,
        session_boundary=eng_raw1.session_boundary,
        completion_is_proxy=True,
    )
    with torch.no_grad():
        r1 = taste.encode_history_causal(ha, eng_raw1, h_mask)["hist_ctx"][:, :16]
        r2 = taste.encode_history_causal(ha, eng_raw2, h_mask)["hist_ctx"][:, :16]
    assert float((r1 - r2).abs().max().item()) > 1e-4

    # Verify non-v2 Causal22kCSRBatchSampler re-anchors h_rec to last_v <= plen - 1
    sampler = Causal22kCSRBatchSampler(
        tmp_path / "shards_v1",
        n_catalog_items=120,
        hist_len=40,
        batch_size=4,
        n_candidates=12,
        k_causal=4,
        shared_cand_pool=True,
        n_shared_negs=8,
        use_shards_v2=False,
        seed=11,
    )
    sb = sampler.next_batch()
    h_rec_s = sb["hist_engagement"].recency_sec.numpy()
    h_mask_s = sb["hist_mask"].numpy()
    for row_i in range(4):
        v_idx = np.flatnonzero(h_mask_s[row_i])
        assert v_idx.size > 0
        # Last valid visible position must have recency == 0.0 (re-anchored to last_v, NOT future window end!)
        assert h_rec_s[row_i, int(v_idx[-1])] == 0.0


# ---------------------------------------------------------------------------
# P0-7: Transductive whitening & CSLS hubness Gate 1 zero-leakage
# ---------------------------------------------------------------------------


def test_p0_7_allow_mask_zero_leakage_gate1() -> None:
    rng = np.random.default_rng(71)
    N, D = 80, 24
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8
    X3 = rng.standard_normal((N, 3, D)).astype(np.float32)
    held_mask = np.zeros(N, dtype=bool)
    held_mask[:16] = True
    allow_mask = ~held_mask

    # 1. _whiten_with_health_guard with allow_mask PASSES official Gate 1
    assert_zero_leakage(
        lambda data: _whiten_with_health_guard(data, raw_loudness=None, k=16, eps_ratio=0.01, allow_mask=allow_mask, seed=7)[0][allow_mask],
        X,
        held_mask,
    )
    # Mutant: allow_mask=None MUST FAIL Gate 1
    with pytest.raises(HardGateViolation):
        assert_zero_leakage(
            lambda data: _whiten_with_health_guard(data, raw_loudness=None, k=16, eps_ratio=0.01, allow_mask=None, seed=7)[0][allow_mask],
            X,
            held_mask,
        )

    # 2. build_temporal_stats_embedding with allow_mask PASSES official Gate 1
    assert_zero_leakage(
        lambda data: build_temporal_stats_embedding(data, k=16, eps_ratio=0.01, allow_mask=allow_mask, seed=7)[allow_mask],
        X3,
        held_mask,
    )

    # 3. compute_whitened_atypicality with allow_mask PASSES official Gate 1
    assert_zero_leakage(
        lambda data: compute_whitened_atypicality(data, k=16, eps_ratio=0.01, allow_mask=allow_mask, seed=7)[0][allow_mask],
        X,
        held_mask,
    )

    # 4. compute_csls_hubness with ref_mask PASSES official Gate 1
    assert_zero_leakage(
        lambda data: compute_csls_hubness(data, k=10, ref_mask=allow_mask)[allow_mask],
        X,
        held_mask,
    )
    # Mutant: ref_mask=None MUST FAIL Gate 1
    with pytest.raises(HardGateViolation):
        assert_zero_leakage(
            lambda data: compute_csls_hubness(data, k=10, ref_mask=None)[allow_mask],
            X,
            held_mask,
        )


# ---------------------------------------------------------------------------
# P0-8: ug_val_u user exclusion eliminates in-sample precision & RDLAE leak
# ---------------------------------------------------------------------------


def test_p0_8_exclude_user_ids_eliminates_val_precision_and_rdlae_leak(tmp_path: Path) -> None:
    rng = np.random.default_rng(81)
    n_users, n_tracks, dim = 80, 40, 12
    arts = np.arange(n_tracks, dtype=np.int64) % 15
    emb = rng.standard_normal((n_tracks, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8

    val_user_ids = {0, 1, 2, 3, 4, 5, 6, 7}

    def _write_ext_npz(path: Path, mutate_val_users: bool) -> None:
        t_ptr = [0]
        t_idx = []
        t_cnt = []
        r = np.random.default_rng(82)
        for u in range(n_users):
            items = r.choice(n_tracks, size=10, replace=False)
            cnts = r.integers(1, 10, size=10)
            if mutate_val_users and u in val_user_ids:
                items = np.arange(10, dtype=np.int32)
                cnts = np.full(10, 500, dtype=np.int32)
            t_idx.extend(items.tolist())
            t_cnt.extend(cnts.tolist())
            t_ptr.append(len(t_idx))
        np.savez(
            path,
            t_ptr=np.asarray(t_ptr, dtype=np.int64),
            t_idx=np.asarray(t_idx, dtype=np.int32),
            t_cnt=np.asarray(t_cnt, dtype=np.int32),
            track_artist_id=arts,
            meta_json=np.frombuffer(json.dumps({"overlap_with_bench_users": 0}).encode("utf-8"), dtype=np.uint8),
        )

    p_clean = tmp_path / "ext_clean.npz"
    p_mut = tmp_path / "ext_mut.npz"
    _write_ext_npz(p_clean, mutate_val_users=False)
    _write_ext_npz(p_mut, mutate_val_users=True)

    # With exclude_user_ids=val_user_ids: exact 0.0 difference on BOTH precision and RDLAE!
    prec_c = fit_debiased_taste_precision(emb, p_clean, exclude_user_ids=val_user_ids, seed=7)
    prec_m = fit_debiased_taste_precision(emb, p_mut, exclude_user_ids=val_user_ids, seed=7)
    assert float(np.max(np.abs(prec_c - prec_m))) == 0.0

    B_c, _, _, _ = compute_external_rdlae_fease_matrix(p_clean, exclude_user_ids=val_user_ids, seed=7)
    B_m, _, _, _ = compute_external_rdlae_fease_matrix(p_mut, exclude_user_ids=val_user_ids, seed=7)
    assert float(np.max(np.abs(B_c - B_m))) == 0.0

    # Mutant: with exclude_user_ids=None, mutating val users leaks into BOTH!
    prec_leak_c = fit_debiased_taste_precision(emb, p_clean, exclude_user_ids=None, seed=7)
    prec_leak_m = fit_debiased_taste_precision(emb, p_mut, exclude_user_ids=None, seed=7)
    assert float(np.max(np.abs(prec_leak_c - prec_leak_m))) > 1e-4

    B_leak_c, _, _, _ = compute_external_rdlae_fease_matrix(p_clean, exclude_user_ids=None, seed=7)
    B_leak_m, _, _, _ = compute_external_rdlae_fease_matrix(p_mut, exclude_user_ids=None, seed=7)
    assert float(np.max(np.abs(B_leak_c - B_leak_m))) > 1e-4


# ---------------------------------------------------------------------------
# P0-9: bet12 RMS normalization, vocal_orth health guard, and script contracts
# ---------------------------------------------------------------------------


def test_p0_9_bet12_rms_norm_vocal_orth_health_and_script_guards() -> None:
    from eval_bet12_stage2_w2a import rms_normalize_waveform

    rng = np.random.default_rng(91)
    wav = rng.standard_normal(16000).astype(np.float32) * 0.2
    w_quiet = rms_normalize_waveform(wav * 0.05, target_rms=0.1)
    w_loud = rms_normalize_waveform(wav * 8.0, target_rms=0.1)
    assert float(np.max(np.abs(w_quiet - w_loud))) < 1e-4
    assert abs(float(np.sqrt(np.mean(w_quiet * w_quiet))) - 0.1) < 1e-3
    assert np.all(rms_normalize_waveform(np.zeros(100, dtype=np.float32)) == 0.0)

    # Loudness-contaminated vocal_orth fails without fallback and PASSES with allow_drop_pc1_fallback=True
    N, D = 256, 32
    mix_db = rng.standard_normal(N).astype(np.float32)
    voc_raw = rng.standard_normal((N, D)).astype(np.float32) * 0.2
    loud_dir = np.zeros(D, dtype=np.float32)
    loud_dir[0] = 1.0
    voc_raw += 3.0 * mix_db[:, None] * loud_dir[None, :]
    _, _, rep_fail = _whiten_with_health_guard(voc_raw, raw_loudness=mix_db, k=24, eps_ratio=0.01, allow_drop_pc1_fallback=False, seed=7)
    _, _, rep_pass = _whiten_with_health_guard(voc_raw, raw_loudness=mix_db, k=24, eps_ratio=0.01, allow_drop_pc1_fallback=True, seed=7)
    assert rep_fail["ok"] is False
    assert rep_pass["ok"] is True
    assert rep_pass["max_loudness_pc_corr"] < 0.25

    # Verify P0-9 script invariants in eval_bet12_stage2_w2a.py
    src_text = (REPO_ROOT / "scripts" / "eval_bet12_stage2_w2a.py").read_text()
    assert 'gates.get("all_passed"' not in src_text
    assert 'sc_d.get("r6", sc_d["cold"])' not in src_text
    assert 'assert h_voc_o["ok"]' in src_text


# ---------------------------------------------------------------------------
# P1: --resume-from, O(1) epoch slicing + mmap, cautious WD, CatalogAudioStore clap2_l
# ---------------------------------------------------------------------------


def test_p1_resume_state_roundtrip_and_moco_queue(tmp_path: Path) -> None:
    from train_gradcache_cotrain import restore_cotrain_resume_state

    fe = _make_tiny_frontend_store(n_items=40, seed=101)
    enc1, taste1 = _make_tiny_encoder_and_taste(seed=102)
    batch = _make_tiny_batch(B=4, T=6, C=10, n_items=40, seed=103)
    cfg = GradCacheCoTrainConfig(u_static=36, micro_bs=12, moco_neg_k=24, anchor_weight=0.0, use_bf16=False, use_compile=False)
    tr1 = GradCacheCoTrainer(enc1, taste1, fe, cfg, device="cpu")  # type: ignore[arg-type]
    tr1.step(batch, step_optimizers=True, return_metrics=True)
    tr1.step(batch, step_optimizers=True, return_metrics=True)
    assert tr1.global_step == 2
    moco1 = tr1.get_moco_queue_state()
    assert moco1 is not None and bool(moco1["valid"].any().item())

    ckpt_dir = tmp_path / "ckpt"
    save_cotrain_checkpoints(
        ckpt_dir,
        audio_encoder=tr1.audio_encoder,
        taste_model=tr1.taste_model,
        enc_optimizer=tr1.enc_optimizer,
        taste_optimizer=tr1.taste_optimizer,
        enc_scheduler=tr1.enc_scheduler,
        taste_scheduler=tr1.taste_scheduler,
        enc_ema=tr1.enc_ema,
        taste_ema=tr1.taste_ema,
        step=tr1.global_step,
        tag="latest",
        extra={"moco_queue_state": moco1},
    )

    enc2, taste2 = _make_tiny_encoder_and_taste(seed=999)
    tr2 = GradCacheCoTrainer(enc2, taste2, fe, cfg, device="cpu")  # type: ignore[arg-type]
    resumed_step = restore_cotrain_resume_state(tr2, ckpt_dir)
    assert resumed_step == 2
    assert tr2.global_step == 2
    for p1, p2 in zip(tr1.audio_encoder.parameters(), tr2.audio_encoder.parameters(), strict=True):
        assert torch.equal(p1, p2)
    moco2 = tr2.get_moco_queue_state()
    assert moco2 is not None
    assert torch.equal(moco1["track_ids"], moco2["track_ids"])
    assert torch.equal(moco1["valid"], moco2["valid"])
    assert torch.equal(moco1["ptr"], moco2["ptr"])


def test_p1_causal22k_mmap_and_epoch_shuffled_coverage(tmp_path: Path) -> None:
    from train_tastexfmr_causal22k import Causal22kDataset

    _write_synthetic_causal22k_shards(tmp_path / "shards_epoch", n_users=24, n_catalog=120)
    ds = Causal22kDataset(tmp_path / "shards_epoch", n_catalog=120, hist_len=32, max_val_users=0, seed=7)
    assert isinstance(ds.item_idx, np.memmap)
    assert isinstance(ds.timestamp, np.memmap)
    assert len(ds.train_users) == 20

    rng = np.random.default_rng(7)
    for balanced in (True, False):
        seen: list[int] = []
        for _ in range(5):  # 5 * 4 == 20 == 1 full epoch
            u_batch = ds._next_epoch_users(rng, batch_size=4, balanced_users=balanced)
            seen.extend(u_batch.tolist())
        assert len(seen) == 20
        assert set(seen) == set(ds.train_users.tolist()), f"Epoch coverage < 100% for balanced={balanced}"


def test_p1_optimizer_no_decay_strict_cwd_and_compiled_post_backward() -> None:
    # 1. acoustic_cf_res_gate must be no-decay
    assert _param_is_no_decay("cf_branch.acoustic_cf_res_gate", torch.nn.Parameter(torch.zeros(1, 32))) is True

    # 2. Strict > 0 cautious WD: exact 0.0 decay on zero-grad parameter, > 0 on aligned, 0 on opposing
    p_zero = torch.nn.Parameter(torch.tensor([2.0, -3.0], dtype=torch.float32))
    p_align = torch.nn.Parameter(torch.tensor([2.0, -3.0], dtype=torch.float32))
    p_oppose = torch.nn.Parameter(torch.tensor([2.0, -3.0], dtype=torch.float32))
    opt = torch.optim.SGD([{"params": [p_zero, p_align, p_oppose], "lr": 0.1, "weight_decay": 0.0, "cwd_weight_decay": 0.5}])
    p_zero.grad = torch.zeros_like(p_zero)
    p_align.grad = torch.tensor([1.0, -1.0])  # update * p > 0
    p_oppose.grad = torch.tensor([-1.0, 1.0])  # update * p < 0

    snap = snapshot_cautious_wd_params(opt)
    opt.step()
    p_align_after_sgd = p_align.detach().clone()
    p_oppose_after_sgd = p_oppose.detach().clone()
    apply_cautious_weight_decay_from_update(opt, snap)

    assert torch.equal(p_zero.detach(), torch.tensor([2.0, -3.0])), "Zero-grad param wrongly decayed!"
    assert torch.allclose(p_align.detach(), p_align_after_sgd - 0.1 * 0.5 * torch.tensor([2.0, -3.0]), atol=1e-6)
    assert torch.equal(p_oppose.detach(), p_oppose_after_sgd), "Opposing-grad param wrongly decayed!"

    # 3. CompiledPostBackwardStep must apply cautious WD (not drop cwd_weight_decay to 0.0)
    mod_a = torch.nn.Linear(4, 4, bias=False)
    mod_b = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        mod_a.weight.fill_(1.0)
        mod_b.weight.fill_(1.0)
    opt_a = torch.optim.AdamW([{"params": [mod_a.weight], "lr": 0.05, "weight_decay": 0.0, "cwd_weight_decay": 0.2}])
    opt_b = torch.optim.AdamW([{"params": [mod_b.weight], "lr": 0.05, "weight_decay": 0.0, "cwd_weight_decay": 0.0}])

    g_fixed = torch.tensor([[1.0, -1.0, 0.0, 2.0]] * 4, dtype=torch.float32)
    mod_a.weight.grad = g_fixed.clone()
    mod_b.weight.grad = g_fixed.clone()

    step_a = CompiledPostBackwardStep(opt_a, mod_a, ema=None, grad_clip=0.0)
    step_b = CompiledPostBackwardStep(opt_b, mod_b, ema=None, grad_clip=0.0)
    assert step_a._init_from_param_list(None)
    assert step_b._init_from_param_list(None)
    step_a.accumulate_microbatch([g_fixed.clone()], torch.tensor(1.0), is_first=True)
    step_a.step_from_bufs()
    step_b.accumulate_microbatch([g_fixed.clone()], torch.tensor(1.0), is_first=True)
    step_b.step_from_bufs()

    diff = (mod_b.weight.detach() - mod_a.weight.detach())
    # Column 0 & 3 (grad > 0, weight > 0 -> aligned): must receive CWD shrinkage
    assert float(diff[:, 0].min().item()) > 1e-4
    assert float(diff[:, 3].min().item()) > 1e-4
    # Column 1 (opposing) and Column 2 (zero grad): exact 0.0 CWD difference!
    assert float(diff[:, 1].abs().max().item()) == 0.0
    assert float(diff[:, 2].abs().max().item()) == 0.0


def test_p1_catalog_audio_store_clap2_l_emb(tmp_path: Path) -> None:
    N = 10
    d = tmp_path / "cat_dir"
    d.mkdir()
    np.save(d / "stream_compact.npy", np.zeros((N, 5, 6, 16), dtype=np.float16))
    np.save(d / "trajectory.npy", np.zeros((N, 6), dtype=np.float16))
    np.save(d / "dynamics_16.npy", np.zeros((N, 16), dtype=np.float16))
    np.save(d / "stem_active.npy", np.ones((N, 6, 4), dtype=np.float16))
    np.save(d / "global_acoustic.npy", np.ones((N, 48), dtype=np.float16))
    c2l_arr = np.arange(N * 16, dtype=np.float32).reshape(N, 16).astype(np.float16)
    np.save(d / "clap2_l_emb.npy", c2l_arr)

    store = CatalogAudioStore.from_path(d)
    assert store.clap2_l_emb is not None
    gathered = store.gather(np.array([2, 5], dtype=np.int64))
    assert gathered.clap2_l_emb is not None
    assert gathered.clap2_l_emb.shape == (2, 16)
    assert torch.allclose(gathered.clap2_l_emb[0], torch.from_numpy(c2l_arr[2].astype(np.float32)))
    tbl = store.to_device_table("cpu")
    assert tbl.clap2_l_emb is not None and tbl.clap2_l_emb.shape == (N, 16)
