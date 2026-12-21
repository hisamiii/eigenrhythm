"""CPU-only verification suite for true-FLOPs & MFU optimizations + 2 carry-over bugfixes.

Covers every deliverable and adversarial mutant:
  1. `GRADCACHE_COTRAIN_PRESETS["622b"]` defaults `clap2_l_pair_k=128` (+ CLI propagation).
  2. `estimate_gradcache_peak_vram_gib` uses `seq_len=240` instead of `n_frames=1440`
     (no `151.8 GiB` inflation; realistic `<40 GiB` for `#622b` A100 config).
  3. Rank 1: 1D shared candidate pool + detached MoCo ring buffer + `k_causal=16`
     with ZERO artist/future leakage, ZERO extra audio encoder FLOPs, and mutant checks.
  4. Rank 3: deterministic contiguous center sub-crop curriculum (`T=128 -> T=240`)
     preserving `can_cache_frozen_prefix` determinism + smooth reallocation across transition.
  5. Rank 4: dynamic CUDA `U` bucketing (`round_u_to_micro_bs` / `resolve_effective_u_cap`
     with automatic static fallback on XLA/TPU/ROCm) + ROCm `gfx1151` `torch.compile` guard.
  6. Rank 5: `HardNegativeTable` injection into `Causal22kCSRBatchSampler` shared pool
     (with same-artist mutant rejection) + Cautious Weight Decay exact sign verification
     (`update * param >= 0`, including AdamW momentum-opposes-grad mutant) in both
     GradCache and `encoder_v2/distill.py`.
  7. Carry-over fix: `scripts/eval_causal22k_vs_4t.py` plumbs `device` into
     `compute_v231_linear_scores_*` with exact CPU numerical parity check.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from eigenrhythm.encoder_v2.distill import (
    apply_cautious_weight_decay_from_update,
    build_v2_adamw,
    convert_param_groups_to_cautious_wd,
    snapshot_cautious_wd_params,
)
from eigenrhythm.encoder_v2.hard_neg_miner import HardNegativeTable
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedV3Config, UnifiedViewSpec
from eigenrhythm.taste_xfmr.gradcache_cotrain import (
    GRADCACHE_COTRAIN_PRESETS,
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    InMemoryFrontendStore,
    can_cache_frozen_prefix,
    compute_active_subcrop_range,
    estimate_gradcache_peak_vram_gib,
    pack_unique_track_batch,
    resolve_effective_u_cap,
    round_u_to_micro_bs,
    should_allow_torch_compile,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    UserTasteTransformer,
)
from scripts.train_gradcache_cotrain import Causal22kCSRBatchSampler, parse_args

_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


# ---------------------------------------------------------------------------
# Tiny deterministic helpers (CPU-only)
# ---------------------------------------------------------------------------


def _tiny_encoder(*, seed: int = 11, n_layers: int = 4, d_model: int = 64, n_heads: int = 4) -> EncoderV2Base:
    torch.manual_seed(seed)
    cfg = EncoderV2BaseConfig(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3-w4-wide",
        stem_type="mxu_patch",
        stem_ffn_dim=d_model * 2,
        d_model=d_model,
        n_early_layers=0,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=max(1, n_heads // 2),
        ffn_dim=d_model * 2,
        early_ffn_dim=d_model * 2,
        dropout=0.0,
        readout_heads=n_heads,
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
        cf_side_adapter_dim=d_model,
        cf_side_adapter_ffn_dim=d_model * 2,
        cf_side_adapter_fusion_dim=d_model,
        cf_side_temporal_stride=2,
        isolate_dynamics_trunk=True,
        use_subln=True,
        contiguous_energy_bands=True,
        use_trajectory_delta=False,
        cf_per_group_norm=True,
    )
    return EncoderV2Base(cfg)


def _tiny_taste(*, seed: int = 22, include_cf: bool = True) -> UserTasteTransformer:
    torch.manual_seed(seed)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=include_cf)
    cfg.dropout = 0.0
    cfg.cf_dropout_prob = 0.0
    return UserTasteTransformer(cfg)


def _make_frontend(n_tracks: int, *, n_frames: int = 48, seed: int = 33) -> InMemoryFrontendStore:
    g = torch.Generator().manual_seed(seed)
    feats_u8 = torch.randint(0, 256, (n_tracks, 240, n_frames), generator=g, dtype=torch.uint8)
    lo = torch.randn((n_tracks, 240, 1), generator=g, dtype=torch.float32) * 0.1
    sc = (torch.rand((n_tracks, 240, 1), generator=g, dtype=torch.float32) * 0.05) + 0.005
    lo_sc = torch.cat([lo, sc], dim=-1)
    aux = torch.randn((n_tracks, n_frames, 4), generator=g, dtype=torch.float32) * 0.2
    return InMemoryFrontendStore(feats_u8, aux, lo_sc=lo_sc)


def _make_synthetic_causal22k_shard(
    shard_dir: Path,
    *,
    n_items: int = 120,
    n_artists: int = 40,
    n_train_users: int = 8,
    seq_len: int = 24,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Create minimal valid `lb_causal22k_csr_v1` shard directory on disk."""
    rng = np.random.default_rng(seed)
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Deterministic item -> artist mapping (multiple items per artist to test scrubbing)
    item_to_art = np.arange(n_items, dtype=np.int64) % n_artists

    u_ptr = [0]
    items_all: list[int] = []
    arts_all: list[int] = []
    comp_all: list[float] = []
    dp_all: list[float] = []
    sb_all: list[float] = []
    ts_all: list[float] = []
    for u in range(n_train_users):
        # Ensure rich artist diversity with a few intentional artist repeats in each history
        seq = rng.choice(n_items, size=seq_len, replace=False)
        # Inject one deliberate repeated artist from position 1 into position 10
        same_art_items = np.flatnonzero(item_to_art == item_to_art[seq[1]])
        if same_art_items.size > 1:
            alt = int(same_art_items[same_art_items != seq[1]][0])
            seq[10] = alt
        for t, it in enumerate(seq.tolist()):
            items_all.append(int(it))
            arts_all.append(int(item_to_art[it]))
            comp_all.append(0.95 if t % 5 != 0 else 0.15)
            dp_all.append(180.0 if t > 0 else 0.0)
            sb_all.append(1.0 if t % 8 == 0 else 0.0)
            ts_all.append(float(1000 + t * 180 + u * 100000))
        u_ptr.append(len(items_all))

    np.save(shard_dir / "user_ptr.npy", np.asarray(u_ptr, dtype=np.int64))
    np.save(shard_dir / "user_split.npy", np.zeros((n_train_users,), dtype=np.int8))
    np.save(shard_dir / "item_idx.npy", np.asarray(items_all, dtype=np.int32))
    np.save(shard_dir / "artist_id.npy", np.asarray(arts_all, dtype=np.int32))
    np.save(shard_dir / "completion.npy", np.asarray(comp_all, dtype=np.float32))
    np.save(shard_dir / "delta_prev_sec.npy", np.asarray(dp_all, dtype=np.float32))
    np.save(shard_dir / "session_boundary.npy", np.asarray(sb_all, dtype=np.float32))
    np.save(shard_dir / "timestamp.npy", np.asarray(ts_all, dtype=np.int64))
    manifest = {
        "schema_version": "lb_causal22k_csr_v1",
        "n_catalog_items": int(n_items),
        "n_train_users": int(n_train_users),
        "n_val_users": 0,
        "leakage_audit": {
            "zero_overlap_verified": True,
            "final_test_user_overlap_train": 0,
            "final_test_unseen_artist_overlap_all_kept": 0,
            "blocked_track_overlap_all_kept": 0,
        },
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return item_to_art, np.asarray(u_ptr, dtype=np.int64)


# ---------------------------------------------------------------------------
# Deliverable 1: 622b preset clap2_l_pair_k + VRAM estimator seq_len fix
# ---------------------------------------------------------------------------


def test_622b_preset_defaults_clap2_l_pair_k_128() -> None:
    assert GRADCACHE_COTRAIN_PRESETS["622b"]["clap2_l_pair_k"] == 128
    # Verify CLI two-pass preset resolution propagates clap2_l_pair_k=128
    args = parse_args([
        "--preset", "622b",
        "--frontend-cache-dir", "/tmp/fe",
        "--shard-dir", "/tmp/sh",
        "--encoder-ckpt", "/tmp/e.pt",
        "--tastexfmr-ckpt", "/tmp/t.pt",
        "--output-dir", "/tmp/out",
    ])
    assert args.clap2_l_pair_k == 128
    # Explicit CLI override still wins
    args_ov = parse_args([
        "--preset", "622b",
        "--clap2-l-pair-k", "256",
        "--frontend-cache-dir", "/tmp/fe",
        "--shard-dir", "/tmp/sh",
        "--encoder-ckpt", "/tmp/e.pt",
        "--tastexfmr-ckpt", "/tmp/t.pt",
        "--output-dir", "/tmp/out",
    ])
    assert args_ov.clap2_l_pair_k == 256


def test_estimate_gradcache_peak_vram_gib_uses_seq_len_not_n_frames() -> None:
    enc = _tiny_encoder(n_layers=12, d_model=64, n_heads=4)
    taste = _tiny_taste()
    v_240 = estimate_gradcache_peak_vram_gib(
        enc, taste, u_static=1920, micro_bs=64, batch_size=16, hist_len=128, n_candidates=64,
        n_frames=240, seq_len=240, cache_frozen_prefix=True,
    )
    v_1440_explicit = estimate_gradcache_peak_vram_gib(
        enc, taste, u_static=1920, micro_bs=64, batch_size=16, hist_len=128, n_candidates=64,
        n_frames=1440, seq_len=240, cache_frozen_prefix=True,
    )
    v_1440_auto = estimate_gradcache_peak_vram_gib(
        enc, taste, u_static=1920, micro_bs=64, batch_size=16, hist_len=128, n_candidates=64,
        n_frames=1440, seq_len=None, cache_frozen_prefix=True,
    )
    # Must match exactly (not 36x inflated attention activations!)
    assert v_1440_explicit["enc_pass3_act_gib"] == pytest.approx(v_240["enc_pass3_act_gib"], abs=1e-6)
    assert v_1440_auto["enc_pass3_act_gib"] == pytest.approx(v_240["enc_pass3_act_gib"], abs=1e-6)
    assert v_1440_explicit["frozen_prefix_cache_gib"] == pytest.approx(v_240["frozen_prefix_cache_gib"], abs=1e-6)
    assert v_1440_explicit["enc_pass3_act_gib"] < 5.0
    assert v_1440_explicit["est_peak_vram_gib"] < 30.0


# ---------------------------------------------------------------------------
# Deliverable 2: Shared 1D candidate pool + MoCo ring buffer + k_causal=16
# ---------------------------------------------------------------------------


def test_shared_cand_pool_and_k_causal_zero_leakage(tmp_path: Path) -> None:
    n_items, n_artists = 120, 40
    item_to_art, _ = _make_synthetic_causal22k_shard(
        tmp_path / "csr", n_items=n_items, n_artists=n_artists, n_train_users=6, seq_len=24, seed=19
    )
    sampler = Causal22kCSRBatchSampler(
        tmp_path / "csr",
        n_catalog_items=n_items,
        batch_size=4,
        hist_len=24,
        n_candidates=16,
        min_pos=3,
        seed=19,
        shared_cand_pool=True,
        n_shared_negs=20,
        k_causal=16,
    )
    batch = sampler.next_batch()
    B = 4
    C_pool = B + 20
    assert batch["cand_item_idx"].shape == (C_pool,)
    assert batch["pos_mask"].shape == (B, C_pool)
    assert batch["cand_valid_mask"].shape == (B, C_pool)
    assert batch["causal_pos"].shape == (B, 16)
    assert batch["causal_item_idx"].shape == (B, 16)
    assert batch["causal_valid_mask"].any()

    cand_np = batch["cand_item_idx"].numpy()
    h_np = batch["hist_item_idx"].numpy()
    hm_np = batch["hist_mask"].numpy()
    hm_full_np = batch["causal_hist_mask"].numpy()
    pm_np = batch["pos_mask"].numpy()
    vm_np = batch["cand_valid_mask"].numpy()
    t_art_np = batch["target_artist_id"].numpy()

    for b in range(B):
        assert int(pm_np[b].sum()) == 1 and bool(pm_np[b, b])
        assert bool(vm_np[b, b])
        p_it = int(cand_np[b])
        p_ar = int(t_art_np[b])
        vis_h = set(int(x) for x in h_np[b, hm_np[b]].tolist())
        # Zero artist/item/history leakage on shared negative pool
        for j in range(C_pool):
            if j == b or not vm_np[b, j]:
                continue
            cj = int(cand_np[j])
            assert cj != p_it, "duplicate positive left unmasked as negative"
            assert int(item_to_art[cj]) != p_ar, "same-artist candidate leaked into valid negatives"
            assert cj not in vis_h, "history track leaked into valid negatives"

        # Zero extra FLOPs & zero future/artist leakage on k_causal=16 targets
        vis_full = set(int(x) for x in h_np[b, hm_full_np[b]].tolist())
        for k_i in range(16):
            if not bool(batch["causal_valid_mask"][b, k_i]):
                continue
            t_prev = int(batch["causal_pos"][b, k_i])
            c_it = int(batch["causal_item_idx"][b, k_i])
            c_ar = int(batch["causal_artist_id"][b, k_i])
            assert c_it in vis_full, "causal target must already be in hist_item_idx (0 extra encoder FLOPs)"
            # Strictly unseen artist in prefix 0..t_prev
            prefix_arts = {int(item_to_art[int(x)]) for x in h_np[b, : t_prev + 1].tolist()}
            assert c_ar not in prefix_arts, f"causal artist {c_ar} leaked in history prefix <= {t_prev}"
            assert c_it not in set(int(x) for x in h_np[b, : t_prev + 1].tolist())


def test_pack_1d_shared_candidates_and_gradcache_moco_k_causal_step(tmp_path: Path) -> None:
    n_items = 120
    _make_synthetic_causal22k_shard(
        tmp_path / "csr", n_items=n_items, n_artists=40, n_train_users=6, seq_len=24, seed=41
    )
    sampler = Causal22kCSRBatchSampler(
        tmp_path / "csr",
        n_catalog_items=n_items,
        batch_size=4,
        hist_len=24,
        min_pos=3,
        seed=41,
        shared_cand_pool=True,
        n_shared_negs=12,
        k_causal=16,
    )
    b1 = sampler.next_batch()
    b2 = sampler.next_batch()

    packed = pack_unique_track_batch(
        b1["hist_item_idx"], b1["cand_item_idx"], u_static=128, n_catalog_items=n_items,
        hist_mask=b1["hist_mask"], cand_valid_mask=b1["cand_valid_mask"], pos_mask=b1["pos_mask"],
    )
    assert packed.cand_local_idx.ndim == 1 and packed.cand_local_idx.shape == b1["cand_item_idx"].shape

    enc = _tiny_encoder(n_layers=4)
    taste = _tiny_taste()
    fe = _make_frontend(n_items, n_frames=48)
    cfg = GradCacheCoTrainConfig(
        u_static=128, micro_bs=16, encoder_unfreeze_blocks=2, anchor_weight=0.0,
        use_bf16=False, shared_cand_pool=True, k_causal=16, moco_neg_k=16, total_steps=10,
    )
    trainer = GradCacheCoTrainer(enc, taste, fe, cfg, device="cpu", use_ema=False)

    m1 = trainer.step(b1, step_optimizers=True, return_metrics=True)
    assert np.isfinite(m1["loss_taste"]) and np.isfinite(m1["loss_causal"])
    assert m1["loss_causal"] > 0.0
    assert m1["enc_grad_norm"] > 0.0 and m1["taste_grad_norm"] > 0.0
    assert trainer._moco_queue_valid is not None and int(trainer._moco_queue_valid.sum()) == 16
    for q_t in trainer._moco_queue_feats.values():  # type: ignore[union-attr]
        assert not q_t.requires_grad, "MoCo queue tensors must stay detached"

    # Step 2 consumes detached MoCo ring buffer with same-artist / history scrubbing
    m2 = trainer.step(b2, step_optimizers=True, return_metrics=True)
    assert np.isfinite(m2["loss_total"]) and m2["enc_grad_norm"] > 0.0

    # Adversarial mutant: inject a known same-artist track and a history track into MoCo queue
    assert trainer._moco_queue_track_ids is not None and trainer._moco_queue_artist_ids is not None
    t_ar0 = int(b2["target_artist_id"][0])
    h_trk0 = int(b2["hist_item_idx"][0, 0])
    trainer._moco_queue_track_ids[0] = 9999  # unseen id, same artist as user 0
    trainer._moco_queue_artist_ids[0] = t_ar0
    trainer._moco_queue_track_ids[1] = h_trk0  # track in user 0 history
    trainer._moco_queue_artist_ids[1] = 8888
    C_pool = int(b2["cand_item_idx"].shape[0])
    table_dummy = {
        k: z.detach() for k, z in trainer._moco_queue_feats.items()  # type: ignore[union-attr]
    }
    from eigenrhythm.taste_xfmr.gradcache_cotrain import _table_tuple_to_track_audio_features
    live_c = _table_tuple_to_track_audio_features(
        tuple(table_dummy[k][:C_pool] for k in trainer.active_fields), trainer.active_fields
    )
    _, _, aug_vm, _, _ = trainer._build_moco_augmented_candidates(
        live_c, b2,
        {"pos_mask": b2["pos_mask"], "cand_valid_mask": b2["cand_valid_mask"]},
        b2["hist_item_idx"], b2["cand_item_idx"],
    )
    assert aug_vm is not None
    assert not bool(aug_vm[0, C_pool + 0]), "same-artist MoCo entry must be scrubbed"
    assert not bool(aug_vm[0, C_pool + 1]), "in-history MoCo entry must be scrubbed"


def test_encode_history_causal_no_future_leakage_mutant() -> None:
    taste = _tiny_taste()
    taste.eval()
    B, T = 2, 12
    g = torch.Generator().manual_seed(99)
    from eigenrhythm.taste_xfmr.model import TrackAudioFeatures

    def _rand_taf(shape_bt: tuple[int, int]) -> TrackAudioFeatures:
        return TrackAudioFeatures(
            stream_compact=torch.randn((*shape_bt, taste.cfg.n_streams, taste.cfg.temporal_k, taste.cfg.compact_dim), generator=g),
            trajectory=torch.randn((*shape_bt, taste.cfg.trajectory_dim), generator=g),
            dynamics_16=torch.randn((*shape_bt, taste.cfg.dynamics_dim), generator=g),
            stem_active=torch.ones((*shape_bt, taste.cfg.temporal_k, taste.cfg.n_stems_gate)),
            global_acoustic=torch.randn((*shape_bt, taste.cfg.global_acoustic_dim), generator=g),
            acoustic_mrl_emb=torch.randn((*shape_bt, taste.cfg.acoustic_mrl_dim), generator=g),
            cf_emb=torch.randn((*shape_bt, taste.cfg.cf_dim), generator=g),
        )

    h1 = _rand_taf((B, T))
    h2 = TrackAudioFeatures(
        stream_compact=h1.stream_compact.clone(),
        trajectory=h1.trajectory.clone(),
        dynamics_16=h1.dynamics_16.clone(),
        stem_active=h1.stem_active.clone(),
        global_acoustic=h1.global_acoustic.clone(),
        acoustic_mrl_emb=h1.acoustic_mrl_emb.clone(),
        cf_emb=h1.cf_emb.clone(),
    )
    # Mutate strictly future positions t >= 6
    h2.stream_compact[:, 6:] = h2.stream_compact[:, 6:] + 50.0
    h2.global_acoustic[:, 6:] = h2.global_acoustic[:, 6:] - 50.0
    eng = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.9),
        play_count=torch.ones((B, T)),
        recency_sec=torch.zeros((B, T)),
        delta_prev_sec=torch.full((B, T), 120.0),
        session_boundary=torch.zeros((B, T)),
    )
    mask = torch.ones((B, T), dtype=torch.bool)
    with torch.no_grad():
        c1 = taste.encode_history_causal(h1, eng, mask)["hist_ctx"]
        c2 = taste.encode_history_causal(h2, eng, mask)["hist_ctx"]
    assert torch.allclose(c1[:, :6], c2[:, :6], atol=1e-5)
    assert not torch.allclose(c1[:, 6:], c2[:, 6:], atol=1e-2)


# ---------------------------------------------------------------------------
# Deliverable 3: Sub-crop curriculum, dynamic CUDA U bucketing, ROCm guard
# ---------------------------------------------------------------------------


def test_subcrop_curriculum_deterministic_and_transitions_cleanly() -> None:
    r0 = compute_active_subcrop_range(1440, subcrop_t=128, subcrop_frac=0.75, step=0, total_steps=100)
    r74 = compute_active_subcrop_range(1440, subcrop_t=128, subcrop_frac=0.75, step=74, total_steps=100)
    r75 = compute_active_subcrop_range(1440, subcrop_t=128, subcrop_frac=0.75, step=75, total_steps=100)
    assert r0 == (336, 1104) and r74 == (336, 1104)
    assert (r0[1] - r0[0]) == 128 * 6
    assert r75 is None  # clean cooldown transition to full T=240

    # End-to-end GradCache transition with frozen-prefix caching enabled
    enc = _tiny_encoder(n_layers=4)
    taste = _tiny_taste()
    fe = _make_frontend(48, n_frames=96)
    cfg = GradCacheCoTrainConfig(
        u_static=32, micro_bs=16, encoder_unfreeze_blocks=2, anchor_weight=0.0,
        use_bf16=False, cache_frozen_prefix="on", subcrop_t=8, subcrop_frac=0.5, total_steps=2,
    )
    trainer = GradCacheCoTrainer(enc, taste, fe, cfg, device="cpu", use_ema=False)
    ok, _, reason = can_cache_frozen_prefix(trainer.audio_encoder, cfg)
    assert ok, reason
    batch = {
        "hist_item_idx": torch.arange(16, dtype=torch.long).view(2, 8),
        "cand_item_idx": torch.arange(16, 32, dtype=torch.long).view(2, 8),
        "hist_engagement": ImplicitEngagement(
            completion_ratio=torch.full((2, 8), 0.9),
            play_count=torch.ones((2, 8)),
            recency_sec=torch.zeros((2, 8)),
            delta_prev_sec=torch.full((2, 8), 60.0),
            session_boundary=torch.zeros((2, 8)),
        ),
        "hist_mask": torch.ones((2, 8), dtype=torch.bool),
        "pos_mask": torch.eye(2, 8, dtype=torch.bool),
    }
    m0 = trainer.step(batch, step_optimizers=True, return_metrics=True)
    m1 = trainer.step(batch, step_optimizers=True, return_metrics=True)
    assert m0["subcrop_frames"] == 8 * 6 == 48
    assert m1["subcrop_frames"] == 96
    assert np.isfinite(m0["loss_total"]) and np.isfinite(m1["loss_total"])


def test_dynamic_u_bucket_and_rocm_compile_guard() -> None:
    assert round_u_to_micro_bs(1, micro_bs=64, u_max=1920) == 64
    assert round_u_to_micro_bs(64, micro_bs=64, u_max=1920) == 64
    assert round_u_to_micro_bs(65, micro_bs=64, u_max=1920) == 128
    assert round_u_to_micro_bs(1434, micro_bs=64, u_max=1920) == 1472
    assert round_u_to_micro_bs(2500, micro_bs=64, u_max=1920) == 1920

    # CPU always stays static u_static
    assert resolve_effective_u_cap(500, u_static=1920, micro_bs=64, dynamic_u_bucket=True, device=torch.device("cpu")) == 1920

    # ROCm/HIP strictly disables both torch.compile and dynamic_u_bucket
    with patch.object(torch.version, "hip", "6.2.0"):
        assert not should_allow_torch_compile(True, torch.device("cuda"))
        assert not should_allow_torch_compile(True, torch.device("cpu"))
        assert resolve_effective_u_cap(500, u_static=1920, micro_bs=64, dynamic_u_bucket=True, device=torch.device("cuda")) == 1920

    # Mocked NVIDIA CUDA (hip=None) enables dynamic rounding
    with patch.object(torch.version, "hip", None):
        assert resolve_effective_u_cap(1434, u_static=1920, micro_bs=64, dynamic_u_bucket=True, device=torch.device("cuda")) == 1472


# ---------------------------------------------------------------------------
# Deliverable 4: HardNegativeTable injection + Cautious Weight Decay sign check
# ---------------------------------------------------------------------------


def test_hard_neg_table_injection_and_same_artist_rejection(tmp_path: Path) -> None:
    n_items, n_artists = 120, 40
    item_to_art, _ = _make_synthetic_causal22k_shard(
        tmp_path / "csr", n_items=n_items, n_artists=n_artists, n_train_users=6, seq_len=24, seed=55
    )
    # Build HardNegativeTable: col 0 = same-artist mutant, col 1 = genuine cross-artist hard neg
    indices = np.zeros((n_items, 2), dtype=np.int64)
    cosines = np.full((n_items, 2), 0.9, dtype=np.float32)
    valid = np.ones((n_items, 2), dtype=bool)
    for i in range(n_items):
        same_art = np.flatnonzero((item_to_art == item_to_art[i]) & (np.arange(n_items) != i))
        diff_art = np.flatnonzero(item_to_art != item_to_art[i])
        indices[i, 0] = int(same_art[0])
        indices[i, 1] = int(diff_art[i % diff_art.size])
    hn_table = HardNegativeTable(indices=indices, cosines=cosines, valid=valid)

    # Verify fail-closed rejection of unknown-artist hard negs when full artist table is absent
    sampler_no_art = Causal22kCSRBatchSampler(
        tmp_path / "csr",
        n_catalog_items=n_items,
        batch_size=4,
        hist_len=24,
        min_pos=3,
        seed=55,
        shared_cand_pool=True,
        n_shared_negs=16,
        hard_neg_table=hn_table,
        hard_neg_k=4,
    )
    b_no_art = sampler_no_art.next_batch()
    for b in range(4):
        for j in range(b_no_art["cand_item_idx"].shape[0]):
            if j != b and bool(b_no_art["cand_valid_mask"][b, j]):
                cj = int(b_no_art["cand_item_idx"][j])
                assert int(sampler_no_art._item_to_art[cj]) != int(b_no_art["target_artist_id"][b])
                assert int(sampler_no_art._item_to_art[cj]) >= 0, "unknown-artist hard neg must be rejected fail-closed"

    sampler = Causal22kCSRBatchSampler(
        tmp_path / "csr",
        n_catalog_items=n_items,
        batch_size=4,
        hist_len=24,
        min_pos=3,
        seed=55,
        shared_cand_pool=True,
        n_shared_negs=16,
        hard_neg_table=hn_table,
        hard_neg_k=4,
        item_artist_ids=item_to_art,
    )
    batch = sampler.next_batch()
    cand_np = batch["cand_item_idx"].numpy()
    vm_np = batch["cand_valid_mask"].numpy()
    t_art_np = batch["target_artist_id"].numpy()
    # Every valid negative must be strictly cross-artist (mutant col 0 rejected/scrubbed!)
    for b in range(4):
        for j in range(cand_np.shape[0]):
            if j != b and vm_np[b, j]:
                assert int(item_to_art[int(cand_np[j])]) != int(t_art_np[b])
    # Confirm at least one injected hard cross-artist negative landed in pool
    cross_hn = {int(indices[int(cand_np[b]), 1]) for b in range(4)}
    assert len(cross_hn.intersection(set(int(x) for x in cand_np[4:].tolist()))) >= 1


def test_cautious_wd_exact_sign_and_momentum_mutant() -> None:
    # Direct update = (p_before - p_after) / lr sign verification across all 5 cases:
    # p_before = [+2, +2, -2, -2, +2], p_after = [+1.9, +2.1, -1.9, -2.1, +2.0], lr=0.1, wd=0.5
    # update   = [+1, -1, -1, +1,  0] => update*p = [+2, -2, +2, -2, 0]
    # mask (>= 0) = [True, False, True, False, True]
    p_before = torch.tensor([2.0, 2.0, -2.0, -2.0, 2.0])
    p = torch.nn.Parameter(torch.tensor([1.9, 2.1, -1.9, -2.1, 2.0]))
    opt = torch.optim.SGD([{"params": [p], "lr": 0.1, "weight_decay": 0.0, "cwd_weight_decay": 0.5}])
    apply_cautious_weight_decay_from_update(opt, {id(p): p_before})
    expected = torch.tensor([1.8, 2.1, -1.8, -2.1, 1.9])
    assert torch.allclose(p.data, expected, atol=1e-6)

    # AdamW momentum-opposes-grad mutant: momentum dominates so actual update is POSITIVE while raw grad is NEGATIVE.
    p_m = torch.nn.Parameter(torch.tensor([2.0]))
    opt_m = torch.optim.AdamW([{"params": [p_m], "lr": 0.1, "weight_decay": 0.05}], betas=(0.9, 0.999))
    convert_param_groups_to_cautious_wd(opt_m.param_groups)
    assert opt_m.param_groups[0]["weight_decay"] == 0.0
    assert opt_m.param_groups[0]["cwd_weight_decay"] == 0.05
    # Step 1-5 build strong positive gradient momentum
    for _ in range(5):
        p_m.grad = torch.tensor([10.0])
        opt_m.step()
    # Now flip raw grad negative: momentum stays positive so actual update u > 0 and p_before > 0 => MUST decay!
    p_m.data.fill_(2.0)
    p_m.grad = torch.tensor([-0.5])
    snap = snapshot_cautious_wd_params(opt_m)
    p_prev = p_m.detach().clone()
    opt_m.step()
    p_no_wd = p_m.detach().clone()
    assert float(p_prev - p_no_wd) > 0.0, "momentum must keep actual AdamW update positive"
    apply_cautious_weight_decay_from_update(opt_m, snap)
    assert float(p_m.data) == pytest.approx(float(p_no_wd) - 0.1 * 0.05 * float(p_prev), abs=1e-6)

    # build_v2_adamw(cautious=True) moves weight_decay -> cwd_weight_decay cleanly
    enc = _tiny_encoder(n_layers=2)
    opt_v2 = build_v2_adamw(enc, None, lr=1e-4, weight_decay=0.05, stage="stage1", cautious=True)
    for g in opt_v2.param_groups:
        assert g["weight_decay"] == 0.0
        if "decay" in g.get("group_name", "") and "no_decay" not in g.get("group_name", ""):
            assert g["cwd_weight_decay"] == pytest.approx(0.05)
    assert any(g["cwd_weight_decay"] > 0.0 for g in opt_v2.param_groups)


# ---------------------------------------------------------------------------
# Deliverable 5: eval_causal22k_vs_4t.py device plumbing + parity
# ---------------------------------------------------------------------------


def test_eval_causal22k_vs_4t_plumbs_device_and_scores_parity() -> None:
    ec_path = Path(_SCRIPTS_DIR) / "eval_causal22k_vs_4t.py"
    tree = ast.parse(ec_path.read_text(encoding="utf-8"))
    found_calls: dict[str, bool] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("compute_v231_linear_scores_p6", "compute_v231_linear_scores_ug1k"):
                found_calls[node.func.id] = any(kw.arg == "device" for kw in node.keywords)
    assert found_calls == {
        "compute_v231_linear_scores_p6": True,
        "compute_v231_linear_scores_ug1k": True,
    }

    # Verify EigenRhythmUnifiedV3 score parity (cpu explicit vs default None)
    rng = np.random.default_rng(123)
    n_items, d = 64, 16
    emb = rng.standard_normal((n_items, d)).astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
    arts = np.arange(n_items, dtype=np.int64) % 16
    users = [
        (rng.choice(n_items, size=6, replace=False), np.ones((6,), dtype=np.float32))
        for _ in range(5)
    ]
    specs = [UnifiedViewSpec(name="mu_s", emb=emb, w_ridge=1.0)]
    u_def = EigenRhythmUnifiedV3(specs, UnifiedV3Config(), device=None)
    u_cpu = EigenRhythmUnifiedV3(specs, UnifiedV3Config(), device="cpu")
    s_def = u_def.score_components(users, arts, compute_artist_coherence=True)
    s_cpu = u_cpu.score_components(users, arts, compute_artist_coherence=True)
    for a, b in zip(s_def, s_cpu, strict=True):
        if a is not None and b is not None:
            assert np.all(np.isfinite(b))
            assert np.max(np.abs(a - b)) < 1e-6

    # Confirm eval_tastexfmr_vs_4t.compute_v231_linear_scores_* expose device kwarg
    import inspect
    import eval_tastexfmr_vs_4t as et  # type: ignore[import-not-found]
    for fn_name in ("compute_v231_linear_scores_p6", "compute_v231_linear_scores_ug1k"):
        sig = inspect.signature(getattr(et, fn_name))
        assert "device" in sig.parameters

    # Confirm eval_tastexfmr_vs_4t.py call sites ALSO pass device=device (minor fix)
    et_path = Path(_SCRIPTS_DIR) / "eval_tastexfmr_vs_4t.py"
    et_tree = ast.parse(et_path.read_text(encoding="utf-8"))
    et_calls: dict[str, bool] = {}
    for node in ast.walk(et_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("compute_v231_linear_scores_p6", "compute_v231_linear_scores_ug1k"):
                et_calls[node.func.id] = any(kw.arg == "device" for kw in node.keywords)
    assert et_calls == {
        "compute_v231_linear_scores_p6": True,
        "compute_v231_linear_scores_ug1k": True,
    }


# ---------------------------------------------------------------------------
# Gate regression tests (all 4 blockers + 3 minors from eigenrhythm-flop-gate)
# ---------------------------------------------------------------------------


def test_k_causal_pad_track0_invariance_and_overflow_blend(tmp_path: Path) -> None:
    """Blocker 1 regression: valid causal history tracks MUST NOT remap to pad_track_id=0."""
    from eigenrhythm.taste_xfmr.gradcache_cotrain import resolve_pack_hist_mask
    from eigenrhythm.taste_xfmr.train import CatalogAudioStore

    n_items = 120
    _make_synthetic_causal22k_shard(
        tmp_path / "csr", n_items=n_items, n_artists=40, n_train_users=6, seq_len=24, seed=71
    )
    sampler = Causal22kCSRBatchSampler(
        tmp_path / "csr",
        n_catalog_items=n_items,
        batch_size=4,
        hist_len=24,
        min_pos=3,
        seed=71,
        shared_cand_pool=True,
        n_shared_negs=12,
        k_causal=16,
    )
    batch = sampler.next_batch()
    # Remap every track ID +1 (into 1..n_items) so track 0 (pad_track_id=0) is strictly unused everywhere!
    n_cat = n_items + 1
    batch["hist_item_idx"] = batch["hist_item_idx"] + 1
    batch["cand_item_idx"] = batch["cand_item_idx"] + 1
    batch["causal_item_idx"] = batch["causal_item_idx"] + 1
    assert not bool((batch["hist_item_idx"] == 0).any())
    assert not bool((batch["cand_item_idx"] == 0).any())
    assert not bool((batch["causal_item_idx"] == 0).any())

    pack_hm = resolve_pack_hist_mask(batch)
    assert pack_hm is not None
    packed = pack_unique_track_batch(
        batch["hist_item_idx"], batch["cand_item_idx"],
        u_static=128, n_catalog_items=n_cat,
        hist_mask=pack_hm, cand_valid_mask=batch["cand_valid_mask"], pos_mask=batch["pos_mask"],
    )
    # No valid causal_hist_mask slot may ever point to pad_slot!
    c_hm = batch["causal_hist_mask"]
    pad_slot = int(packed.unique_track_ids.shape[0]) - 1
    if packed.n_unique_cached < int(packed.unique_track_ids.shape[0]):
        assert not bool((packed.hist_local_idx[c_hm] == pad_slot).any())

    # Wildly perturb unused track 0 and assert loss_causal changes by EXACT 0.0
    fe_a = _make_frontend(n_cat, n_frames=48, seed=72)
    fe_b = InMemoryFrontendStore(fe_a.feats.clone(), fe_a.aux_stats.clone(), lo_sc=fe_a.lo_sc.clone())
    fe_b.feats[0] = (255 - fe_b.feats[0])
    fe_b.aux_stats[0] = fe_b.aux_stats[0] + 100.0
    fe_b.lo_sc[0, :, 0] = fe_b.lo_sc[0, :, 0] - 50.0

    enc_a = _tiny_encoder(n_layers=4, seed=73)
    enc_b = _tiny_encoder(n_layers=4, seed=73)
    taste_a = _tiny_taste(seed=74)
    taste_b = _tiny_taste(seed=74)
    cfg = GradCacheCoTrainConfig(
        u_static=128, micro_bs=16, encoder_unfreeze_blocks=2, anchor_weight=0.0,
        use_bf16=False, shared_cand_pool=True, k_causal=16, total_steps=4,
    )
    tr_a = GradCacheCoTrainer(enc_a, taste_a, fe_a, cfg, device="cpu", use_ema=False)
    tr_b = GradCacheCoTrainer(enc_b, taste_b, fe_b, cfg, device="cpu", use_ema=False)
    ma = tr_a.step(batch, step_optimizers=False, return_metrics=True)
    mb = tr_b.step(batch, step_optimizers=False, return_metrics=True)
    assert ma["loss_causal"] > 0.0
    assert abs(ma["loss_causal"] - mb["loss_causal"]) == 0.0, (
        f"Unused track 0 perturbed loss_causal: {ma['loss_causal']} vs {mb['loss_causal']}"
    )

    # Overflow blending path in _compute_multi_target_causal_loss (u_static smaller than active unique tracks)
    tcfg = taste_a.cfg
    g = torch.Generator().manual_seed(75)
    frozen = CatalogAudioStore(
        stream_compact=torch.randn((n_cat, tcfg.n_streams, tcfg.temporal_k, tcfg.compact_dim), generator=g),
        trajectory=torch.randn((n_cat, tcfg.trajectory_dim), generator=g),
        dynamics_16=torch.randn((n_cat, tcfg.dynamics_dim), generator=g),
        stem_active=torch.ones((n_cat, tcfg.temporal_k, tcfg.n_stems_gate)),
        global_acoustic=torch.randn((n_cat, tcfg.global_acoustic_dim), generator=g),
        acoustic_mrl_emb=torch.randn((n_cat, tcfg.acoustic_mrl_dim), generator=g),
        cf_emb=torch.randn((n_cat, tcfg.cf_dim), generator=g),
    )
    cfg_ov = GradCacheCoTrainConfig(
        u_static=16, micro_bs=16, encoder_unfreeze_blocks=2, anchor_weight=0.0,
        use_bf16=False, shared_cand_pool=True, k_causal=16, overflow_policy="fallback_frozen", total_steps=4,
    )
    tr_ov = GradCacheCoTrainer(
        _tiny_encoder(n_layers=4, seed=76), _tiny_taste(seed=77), fe_a, cfg_ov,
        frozen_catalog_store=frozen, device="cpu", use_ema=False,
    )
    m_ov = tr_ov.step(batch, step_optimizers=False, return_metrics=True)
    assert m_ov["has_overflow"] is True
    assert np.isfinite(m_ov["loss_causal"]) and np.isfinite(m_ov["loss_taste"])


def test_moco_enqueues_on_deferred_fast_steps_and_blocks_nan(tmp_path: Path) -> None:
    """Blocker 2 regression: deferred fast steps (check_finite=False, return_metrics=False) fill MoCo queue."""
    n_items = 120
    _make_synthetic_causal22k_shard(
        tmp_path / "csr", n_items=n_items, n_artists=40, n_train_users=6, seq_len=24, seed=81
    )
    sampler = Causal22kCSRBatchSampler(
        tmp_path / "csr",
        n_catalog_items=n_items,
        batch_size=4,
        hist_len=24,
        min_pos=3,
        seed=81,
        shared_cand_pool=True,
        n_shared_negs=8,
        k_causal=1,
    )
    enc = _tiny_encoder(n_layers=4, seed=82)
    taste = _tiny_taste(seed=83)
    fe = _make_frontend(n_items, n_frames=48, seed=84)
    cfg = GradCacheCoTrainConfig(
        u_static=128, micro_bs=16, encoder_unfreeze_blocks=2, anchor_weight=0.0,
        use_bf16=False, shared_cand_pool=True, moco_neg_k=32, nan_guard_before_step=True, total_steps=10,
    )
    trainer = GradCacheCoTrainer(enc, taste, fe, cfg, device="cpu", use_ema=False)
    for st in range(1, 6):
        b = sampler.next_batch()
        out = trainer.step(b, step_optimizers=True, return_metrics=False, check_finite=False)
        assert "_finite_ok_tensor" in out
        assert trainer._moco_queue_valid is not None
        got = int(trainer._moco_queue_valid.sum().item())
        assert got == min(st * 12, 32), f"step {st}: expected {min(st * 12, 32)} valid MoCo entries, got {got}"

    # Verify all four queue tensors + ring pointer live on trainer.device and stay
    # byte-identical when finite_ok_t=False right across the ring-buffer wrap boundary (ptr=28, n_new=12 -> 8)
    assert trainer._moco_queue_feats is not None
    assert trainer._moco_queue_valid is not None
    assert trainer._moco_queue_track_ids is not None
    assert trainer._moco_queue_artist_ids is not None
    assert trainer._moco_queue_ptr is not None
    assert trainer._moco_queue_track_ids.device == trainer.device
    assert trainer._moco_queue_artist_ids.device == trainer.device
    assert trainer._moco_queue_valid.device == trainer.device
    assert trainer._moco_queue_ptr.device == trainer.device
    assert int(trainer._moco_queue_ptr.item()) == (5 * 12) % 32 == 28

    prev_feats = {k: v.clone() for k, v in trainer._moco_queue_feats.items()}
    prev_valid = trainer._moco_queue_valid.clone()
    prev_tids = trainer._moco_queue_track_ids.clone()
    prev_aids = trainer._moco_queue_artist_ids.clone()
    prev_ptr = trainer._moco_queue_ptr.clone()

    z_nan = tuple(torch.full_like(v[:12], float("nan")) for v in prev_feats.values())
    bad_tids = torch.arange(9000, 9012, dtype=torch.long)
    bad_aids = torch.arange(8000, 8012, dtype=torch.long)
    trainer._init_or_append_moco_queue(
        z_nan,
        torch.arange(12, dtype=torch.long),
        bad_tids,
        bad_aids,
        finite_ok_t=torch.tensor(False),
    )
    for k, prev_v in prev_feats.items():
        assert torch.all(torch.isfinite(trainer._moco_queue_feats[k]))
        assert torch.equal(trainer._moco_queue_feats[k], prev_v)
    assert torch.equal(trainer._moco_queue_valid, prev_valid)
    assert torch.equal(trainer._moco_queue_track_ids, prev_tids)
    assert torch.equal(trainer._moco_queue_artist_ids, prev_aids)
    assert torch.equal(trainer._moco_queue_ptr, prev_ptr)

    # Now enqueue valid entries wrapping across ptr=28 -> 8 and confirm positive-artist scrub works post-wrap
    b_check = sampler.next_batch()
    pos_ar0 = int(b_check["target_artist_id"][0])
    good_tids = torch.arange(5000, 5012, dtype=torch.long)
    good_aids = torch.full((12,), 7777, dtype=torch.long)
    good_aids[6] = pos_ar0  # lands at wrapped slot (28 + 6) % 32 == 2
    z_ok = tuple(torch.zeros_like(v[:12]) for v in prev_feats.values())
    trainer._init_or_append_moco_queue(
        z_ok,
        torch.arange(12, dtype=torch.long),
        good_tids,
        good_aids,
        finite_ok_t=torch.tensor(True),
    )
    assert int(trainer._moco_queue_ptr.item()) == (28 + 12) % 32 == 8
    assert int(trainer._moco_queue_track_ids[2].item()) == 5006
    assert int(trainer._moco_queue_artist_ids[2].item()) == pos_ar0
    assert not bool(torch.isin(trainer._moco_queue_track_ids, bad_tids).any().item())
    assert not bool(torch.isin(trainer._moco_queue_artist_ids, bad_aids).any().item())

    from eigenrhythm.taste_xfmr.gradcache_cotrain import _table_tuple_to_track_audio_features
    C_live = int(b_check["cand_item_idx"].shape[0])
    live_c = _table_tuple_to_track_audio_features(
        tuple(trainer._moco_queue_feats[k][:C_live] for k in trainer.active_fields), trainer.active_fields
    )
    _, _, aug_vm, _, _ = trainer._build_moco_augmented_candidates(
        live_c, b_check,
        {"pos_mask": b_check["pos_mask"], "cand_valid_mask": b_check["cand_valid_mask"]},
        b_check["hist_item_idx"], b_check["cand_item_idx"],
    )
    assert aug_vm is not None
    assert not bool(aug_vm[0, C_live + 2]), "wrapped MoCo entry matching positive artist must be scrubbed"

    # Also verify a non-finite step on a brand-new empty queue leaves all four tensors untouched
    trainer_empty = GradCacheCoTrainer(
        _tiny_encoder(n_layers=4, seed=85), _tiny_taste(seed=86), fe, cfg, device="cpu", use_ema=False
    )
    trainer_empty._init_or_append_moco_queue(
        z_nan,
        torch.arange(12, dtype=torch.long),
        bad_tids,
        bad_aids,
        finite_ok_t=torch.tensor(False),
    )
    assert trainer_empty._moco_queue_valid is not None
    assert trainer_empty._moco_queue_track_ids is not None
    assert trainer_empty._moco_queue_artist_ids is not None
    assert trainer_empty._moco_queue_ptr is not None
    assert int(trainer_empty._moco_queue_valid.sum().item()) == 0
    assert torch.all(trainer_empty._moco_queue_track_ids == -1)
    assert torch.all(trainer_empty._moco_queue_artist_ids == -1)
    assert int(trainer_empty._moco_queue_ptr.item()) == 0


def test_moco_log_q_skip_mask_nondiag_pos_and_live_dup_scrub(tmp_path: Path) -> None:
    """Blocker 3 regression: log_q_correction, skip_cand_mask, non-diagonal pos_mask, and live-pool dedup."""
    n_items = 120
    _make_synthetic_causal22k_shard(
        tmp_path / "csr", n_items=n_items, n_artists=40, n_train_users=6, seq_len=24, seed=91
    )
    sampler = Causal22kCSRBatchSampler(
        tmp_path / "csr",
        n_catalog_items=n_items,
        batch_size=4,
        hist_len=24,
        min_pos=3,
        seed=91,
        shared_cand_pool=True,
        n_shared_negs=8,
        k_causal=1,
    )
    b1 = sampler.next_batch()
    b2 = sampler.next_batch()
    B = 4
    C_live = int(b2["cand_item_idx"].shape[0])
    # Non-diagonal pos_mask: user b's positive sits at column (b + 1) % B
    nondiag_pm = torch.zeros((B, C_live), dtype=torch.bool)
    for b in range(B):
        nondiag_pm[b, (b + 1) % B] = True
    b2["pos_mask"] = nondiag_pm
    b2["cand_valid_mask"] = torch.ones((B, C_live), dtype=torch.bool)
    b2["log_q_correction"] = torch.full((B, C_live), -0.5, dtype=torch.float32)
    b2["skip_cand_mask"] = torch.zeros((B, C_live), dtype=torch.bool)
    b2["skip_cand_mask"][0, C_live - 1] = True

    enc = _tiny_encoder(n_layers=4, seed=92)
    taste = _tiny_taste(seed=93)
    fe = _make_frontend(n_items, n_frames=48, seed=94)
    cfg = GradCacheCoTrainConfig(
        u_static=128, micro_bs=16, encoder_unfreeze_blocks=2, anchor_weight=0.0,
        use_bf16=False, shared_cand_pool=True, moco_neg_k=16, total_steps=5,
    )
    trainer = GradCacheCoTrainer(enc, taste, fe, cfg, device="cpu", use_ema=False)
    trainer.step(b1, step_optimizers=True, return_metrics=True)

    # Inject a non-diagonal positive track AND a live-pool duplicate negative into the MoCo queue
    assert trainer._moco_queue_track_ids is not None and trainer._moco_queue_artist_ids is not None
    nondiag_pos_tid = int(b2["cand_item_idx"][1])  # user 0's non-diagonal positive
    live_dup_neg_tid = int(b2["cand_item_idx"][C_live - 1])
    trainer._moco_queue_track_ids[0] = nondiag_pos_tid
    trainer._moco_queue_artist_ids[0] = 7777
    trainer._moco_queue_track_ids[1] = live_dup_neg_tid
    trainer._moco_queue_artist_ids[1] = 6666

    m2 = trainer.step(b2, step_optimizers=True, return_metrics=True)
    assert np.isfinite(m2["loss_total"]) and m2["enc_grad_norm"] > 0.0

    # Directly verify scrubbing + padding shapes on _build_moco_augmented_candidates
    from eigenrhythm.taste_xfmr.gradcache_cotrain import _table_tuple_to_track_audio_features
    assert trainer._moco_queue_feats is not None
    trainer._moco_queue_track_ids[0] = nondiag_pos_tid
    trainer._moco_queue_track_ids[1] = live_dup_neg_tid
    live_c = _table_tuple_to_track_audio_features(
        tuple(trainer._moco_queue_feats[k][:C_live] for k in trainer.active_fields), trainer.active_fields
    )
    _, aug_pm, aug_vm, aug_lq, aug_sk = trainer._build_moco_augmented_candidates(
        live_c, b2,
        {
            "pos_mask": b2["pos_mask"],
            "cand_valid_mask": b2["cand_valid_mask"],
            "log_q_correction": b2["log_q_correction"],
            "skip_cand_mask": b2["skip_cand_mask"],
        },
        b2["hist_item_idx"], b2["cand_item_idx"],
    )
    Q = int(trainer._moco_queue_valid.sum().item())  # type: ignore[union-attr]
    assert aug_pm.shape == (B, C_live + Q)
    assert aug_vm is not None and aug_vm.shape == (B, C_live + Q)
    assert aug_lq is not None and aug_lq.shape == (B, C_live + Q)
    assert aug_sk is not None and aug_sk.shape == (B, C_live + Q)
    assert not bool(aug_vm[0, C_live + 0]), "non-diagonal positive track in MoCo queue must be scrubbed"
    assert not bool(aug_vm[0, C_live + 1]), "live-pool duplicate track in MoCo queue must be scrubbed"


def test_dynamic_u_bucket_disables_taste_step_compile_and_minors(tmp_path: Path) -> None:
    """Blocker 4 + Minors 2 & 3: dynamic_u_bucket keeps taste_step_mod eager; distill CWD steps; k_causal CF dropout."""
    from eigenrhythm.encoder_v2.distill import _step_optimizer_skip_zero_lr_groups

    # Blocker 4: dynamic_u_bucket=True disables taste_step_mod compile (even if use_compile=True)
    enc = _tiny_encoder(n_layers=4, seed=101)
    taste = _tiny_taste(seed=102)
    fe = _make_frontend(48, n_frames=48, seed=103)
    cfg = GradCacheCoTrainConfig(
        u_static=32, micro_bs=16, use_compile=True, dynamic_u_bucket=True,
        use_bf16=False, anchor_weight=0.0, total_steps=2,
    )
    with patch("eigenrhythm.taste_xfmr.gradcache_cotrain.should_allow_torch_compile", return_value=True):
        tr = GradCacheCoTrainer(enc, taste, fe, cfg, device="cpu", use_ema=False)
    assert tr.taste_compile_enabled is False

    # Minor 2: distill.py _step_optimizer_skip_zero_lr_groups actually applies CWD (not silent wd=0 no-op!)
    p = torch.nn.Parameter(torch.tensor([2.0, -2.0]))
    opt = torch.optim.SGD([{"params": [p], "lr": 0.1, "weight_decay": 0.0, "cwd_weight_decay": 0.5}])
    p.grad = torch.tensor([1.0, 1.0])  # update*p = [+2, -2] => idx 0 decays, idx 1 untouched
    _step_optimizer_skip_zero_lr_groups(opt)
    assert torch.allclose(p.data, torch.tensor([1.8, -2.1]), atol=1e-6)

    # Minor 3: k_causal with cf_dropout_prob=0.5 under train() exercises both CF-on and CF-off branches
    n_items = 120
    _make_synthetic_causal22k_shard(
        tmp_path / "csr", n_items=n_items, n_artists=40, n_train_users=6, seq_len=24, seed=105
    )
    sampler = Causal22kCSRBatchSampler(
        tmp_path / "csr", n_catalog_items=n_items, batch_size=6, hist_len=24,
        min_pos=3, seed=105, shared_cand_pool=True, n_shared_negs=10, k_causal=16,
    )
    batch = sampler.next_batch()
    taste_cf = _tiny_taste(seed=106, include_cf=True)
    taste_cf.cfg.cf_dropout_prob = 0.5
    cfg_cf = GradCacheCoTrainConfig(
        u_static=128, micro_bs=16, encoder_unfreeze_blocks=2, anchor_weight=0.0,
        use_bf16=False, shared_cand_pool=True, k_causal=16, total_steps=4,
    )
    tr_cf = GradCacheCoTrainer(_tiny_encoder(n_layers=4, seed=107), taste_cf, _make_frontend(n_items, n_frames=48), cfg_cf, device="cpu", use_ema=False)
    m_cf = tr_cf.step(batch, step_optimizers=False, return_metrics=True)
    assert np.isfinite(m_cf["loss_causal"]) and m_cf["loss_causal"] > 0.0
    assert m_cf["taste_grad_norm"] > 0.0 and m_cf["enc_grad_norm"] > 0.0
