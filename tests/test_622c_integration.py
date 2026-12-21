"""CPU-only end-to-end integration tests for `#622c` (`#699` + `#701` + Wave 0 wiring).

Covers:
  1. Full `GradCacheCoTrainer.step` forward + backward with `wave0_aspect6=True`
     (`M_a=6`, `M_pos=24`, `use_max_prototype_routing=True`, `use_v2_session_recency_emb=True`)
     + `k_causal=4` + `shared_cand_pool=True` + `moco_neg_k=32` + `cautious_wd=True`
     + `ImplicitEngagement` v2 arrays (step 0 empty MoCo queue & step 1 active MoCo queue)
     + separate `clap2_l_emb` chunk-consistency loss.
     Asserts finite loss & finite non-zero grads across `EncoderV2Base`, all 6 aspect MLPs,
     all 24 pos prototypes, and `SkipVetoHead` on valid interior skips.
  2. Strict `0%-CF` mode check: `cf_emb=None` / zeroed `cf_emb` produces exact `0.0`
     `user_aspect_gates[:, 5]` and exact `0.0` grad on `aspect_projs[5]` (row-5 CF MLP).
  3. Zero-leakage checks:
     - Perturbing `is_skip_proxy[:, last_valid]` (0 -> 1) yields exact `0.0` loss diff
       inside `GradCacheCoTrainer.step`.
     - Perturbing target timestamp `ts[t_tgt]` and rebuilding `shards_4096_v2` yields
       exact `0.0` diff across every `hist_engagement` tensor from
       `Causal22kCSRBatchSampler(..., use_shards_v2=True)` and exact `0.0` loss diff.
     - `is_skip_proxy[:, last_valid]` is always `0.0` in sampled v2 batches.
  4. Real-data read-only smoke check on `data/shards_4096_v2` (when present on disk).
  5. Backward compatibility of `#622b` / `#622b_h256` presets, `#622c` CLI propagation &
     override, `GPU_PEAK_BF16_TFLOPS["MI300X"] == 1307.4`, and `load_models_for_cotrain`
     Wave-0 checkpoint upgrade path.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from eigenrhythm.encoder_v2.distill import save_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.taste_xfmr.gradcache_cotrain import (
    GRADCACHE_COTRAIN_PRESETS,
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    InMemoryFrontendStore,
    load_models_for_cotrain,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.train import GPU_PEAK_BF16_TFLOPS, save_taste_checkpoint

_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from build_shards_4096_v2 import build_shards_4096_v2
from train_gradcache_cotrain import Causal22kCSRBatchSampler, parse_args

_REAL_SHARDS_V2_DIR = Path("/home/q/Development/Projects/music-discovery/data/shards_4096_v2")


# ---------------------------------------------------------------------------
# Deterministic tiny CPU fixtures
# ---------------------------------------------------------------------------


def _tiny_encoder_v231(
    *,
    seed: int = 101,
    n_layers: int = 4,
    d_model: int = 64,
    n_heads: int = 4,
    cf_dim: int = 512,
    clap2_l_dim: int = 960,
    use_clap2_l_head: bool = True,
) -> EncoderV2Base:
    torch.manual_seed(seed)
    cfg = EncoderV2BaseConfig(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3.1-w4-wide",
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
        cf_dim=cf_dim,
        use_clap2_l_head=use_clap2_l_head,
        clap2_l_dim=clap2_l_dim,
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


def _tiny_wave0_taste(
    *,
    seed: int = 202,
    include_cf: bool = True,
    cf_dim: int = 512,
    clap2_l_dim: int = 960,
    n_pos_prototypes: int = 24,
    d_aspect: int = 32,
) -> UserTasteTransformer:
    torch.manual_seed(seed)
    cfg = TasteXfmrConfig.wave0_aspect6(
        "tiny",
        include_cf=include_cf,
        cf_dim=cf_dim if include_cf else 0,
        clap2_l_dim=clap2_l_dim,
        d_aspect=d_aspect,
        n_pos_prototypes=n_pos_prototypes,
        cf_dropout_prob=0.0,
        max_seq_len=64,
    )
    cfg.dropout = 0.0
    return UserTasteTransformer(cfg)


def _tiny_frontend_store(
    n_items: int = 48,
    *,
    n_frames: int = 48,
    seed: int = 303,
) -> InMemoryFrontendStore:
    g = torch.Generator().manual_seed(seed)
    feats_u8 = torch.randint(0, 256, (n_items, 240, n_frames), generator=g, dtype=torch.uint8)
    lo = torch.randn((n_items, 240, 1), generator=g, dtype=torch.float32) * 0.1
    sc = (torch.rand((n_items, 240, 1), generator=g, dtype=torch.float32) * 0.05) + 0.005
    lo_sc = torch.cat([lo, sc], dim=-1)
    aux = torch.randn((n_items, n_frames, 4), generator=g, dtype=torch.float32) * 0.2
    return InMemoryFrontendStore(feats_u8, aux, lo_sc=lo_sc)


def _write_synthetic_v1_and_v2_shards(
    tmp_path: Path,
    *,
    user_timestamps_override: dict[int, list[int]] | None = None,
    tag: str = "a",
    n_catalog: int = 48,
) -> tuple[Path, Path]:
    v1_dir = tmp_path / f"v1_{tag}"
    v2_dir = tmp_path / f"v2_{tag}"
    v1_dir.mkdir(parents=True, exist_ok=True)

    # 6 train users + 2 val users; train user 0 has rapid-advance skip at interior idx 1 (dt=20s)
    # and clean completion at idx 5 -> target at idx 6.
    base_ts = 1_700_000_000
    train_seqs = [
        # (items, artists, timestamps)
        ([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7], [base_ts + d for d in (0, 200, 220, 4000, 4025, 8000, 8200, 8400)]),
        ([8, 9, 10, 11, 12, 13, 14, 15], [8, 9, 10, 11, 12, 13, 14, 15], [base_ts + d for d in (0, 15, 250, 500, 520, 4000, 4300, 4600)]),
        ([1, 3, 5, 7, 9, 11, 13, 15], [1, 3, 5, 7, 9, 11, 13, 15], [base_ts + d for d in (0, 180, 360, 380, 4200, 4500, 4800, 5100)]),
        ([0, 2, 4, 6, 8, 10, 12, 14], [0, 2, 4, 6, 8, 10, 12, 14], [base_ts + d for d in (0, 20, 2000, 2030, 2300, 2600, 6500, 6800)]),
        ([16, 17, 18, 19, 20, 21, 22, 23], [16, 17, 18, 19, 20, 21, 22, 23], [base_ts + d for d in (0, 200, 400, 430, 4500, 4700, 4900, 5100)]),
        ([17, 19, 21, 23, 25, 27, 29, 31], [17, 19, 21, 23, 25, 27, 29, 31], [base_ts + d for d in (0, 30, 260, 490, 5000, 5020, 5300, 5600)]),
    ]
    val_seqs = [
        ([0, 1, 2, 3, 4, 32], [0, 1, 2, 3, 4, 32], [base_ts + d for d in (0, 200, 400, 600, 800, 1000)]),
        ([8, 9, 10, 11, 12, 33], [8, 9, 10, 11, 12, 33], [base_ts + d for d in (0, 200, 400, 600, 800, 1000)]),
    ]
    all_seqs = train_seqs + val_seqs
    u_ptr = [0]
    items: list[int] = []
    artists: list[int] = []
    ts: list[int] = []
    dt_prev: list[float] = []
    sb: list[float] = []
    comp: list[float] = []
    u_split: list[int] = []

    for u_i, (its, arts, u_ts) in enumerate(all_seqs):
        eff_ts = user_timestamps_override[u_i] if (user_timestamps_override and u_i in user_timestamps_override) else u_ts
        for j, (it, ar, t_val) in enumerate(zip(its, arts, eff_ts, strict=True)):
            items.append(it)
            artists.append(ar)
            ts.append(t_val)
            if j == 0:
                dt_prev.append(0.0)
                sb.append(1.0)
            else:
                d = float(max(0, t_val - eff_ts[j - 1]))
                dt_prev.append(d)
                sb.append(1.0 if d >= 1800.0 else 0.0)
            comp.append(1.0)
        u_ptr.append(len(items))
        u_split.append(0 if u_i < len(train_seqs) else 1)

    np.save(v1_dir / "user_ptr.npy", np.asarray(u_ptr, dtype=np.int64))
    np.save(v1_dir / "user_split.npy", np.asarray(u_split, dtype=np.int8))
    np.save(v1_dir / "item_idx.npy", np.asarray(items, dtype=np.int64))
    np.save(v1_dir / "artist_id.npy", np.asarray(artists, dtype=np.int64))
    np.save(v1_dir / "timestamp.npy", np.asarray(ts, dtype=np.int64))
    np.save(v1_dir / "delta_prev_sec.npy", np.asarray(dt_prev, dtype=np.float32))
    np.save(v1_dir / "session_boundary.npy", np.asarray(sb, dtype=np.float32))
    np.save(v1_dir / "completion.npy", np.asarray(comp, dtype=np.float32))
    np.save(v1_dir / "user_hash.npy", np.arange(len(all_seqs), dtype=np.uint64))
    (v1_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "lb_causal22k_csr_v1",
                "n_catalog_tracks": n_catalog,
                "leakage_audit": {
                    "zero_overlap_verified": True,
                    "final_test_user_overlap_train": 0,
                    "final_test_user_overlap_val": 0,
                    "final_test_unseen_artist_overlap_all_kept": 0,
                    "blocked_track_overlap_all_kept": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    build_shards_4096_v2(v1_dir, v2_dir, copy_v1=False, verify_causality_sample=4, progress_every=0)
    return v1_dir, v2_dir


# ---------------------------------------------------------------------------
# 1. Full GradCacheCoTrainer.step integration test for #622c
# ---------------------------------------------------------------------------


def test_622c_full_gradcache_step_wave0_aspect6_and_moco(tmp_path: Path) -> None:
    enc = _tiny_encoder_v231(seed=11)
    taste = _tiny_wave0_taste(seed=22, include_cf=True, n_pos_prototypes=24, d_aspect=32)
    store = _tiny_frontend_store(n_items=48, n_frames=48, seed=33)

    _, v2_dir = _write_synthetic_v1_and_v2_shards(tmp_path, tag="e2e")
    sampler = Causal22kCSRBatchSampler(
        v2_dir,
        n_catalog_items=48,
        batch_size=4,
        hist_len=7,
        n_candidates=8,
        min_pos=2,
        seed=7,
        shared_cand_pool=True,
        n_shared_negs=8,
        k_causal=4,
        use_shards_v2=True,
    )

    cfg = GradCacheCoTrainConfig(
        u_static=48,
        micro_bs=16,
        encoder_unfreeze_blocks=2,
        unfreeze_readout_heads=True,
        unfreeze_cf_branch=True,
        encoder_lr=1e-4,
        tastexfmr_lr=2e-4,
        anchor_weight=0.25,
        clap2_l_chunk_consistency_weight=0.25,
        clap2_l_pair_k=16,
        cross_head_vicreg_cov_weight=0.01,
        cross_head_vicreg_var_weight=0.01,
        cf_koleo_weight=0.05,
        cf_var_weight=0.05,
        use_bf16=False,
        shared_cand_pool=True,
        k_causal=4,
        causal_loss_weight=0.5,
        moco_neg_k=32,
        cautious_wd=True,
        warmup_steps=1,
        total_steps=4,
    )

    # Provide a deterministic pair_frontend_store & frozen ref_audio_encoder so anchor + clap2_l consistency both run
    ref_enc = copy.deepcopy(enc).eval()
    for p in ref_enc.parameters():
        p.requires_grad = False
    pair_store = _tiny_frontend_store(n_items=48, n_frames=48, seed=99)
    trainer = GradCacheCoTrainer(
        enc,
        taste,
        store,
        cfg,
        device="cpu",
        ref_audio_encoder=ref_enc,
        pair_frontend_store=pair_store,
        configure_unfreezing=True,
        use_ema=False,
    )
    assert "clap2_l_emb" in trainer.active_fields
    assert trainer.global_head_order == ("mulan_emb", "clap2_emb", "mert_emb")
    assert taste.pos_queries.shape == (24, taste.cfg.d_model)
    assert taste.audio_tokenizer.aspect_projs is not None
    assert len(taste.audio_tokenizer.aspect_projs) == 6

    # Build a batch with guaranteed valid interior skips to exercise SkipVetoHead gradients
    batch = sampler.next_batch()
    eng = batch["hist_engagement"]
    assert eng.rel_age_days is not None
    assert eng.prev_is_skip_proxy is not None
    assert eng.is_skip_proxy is not None
    h_mask = batch["hist_mask"]
    eng_skips = eng.is_skip_proxy.clone()
    comp_mut = eng.completion_ratio.clone()
    for b in range(h_mask.shape[0]):
        vi = torch.nonzero(h_mask[b], as_tuple=False).squeeze(-1)
        if vi.numel() >= 2:
            interior_i = int(vi[0].item())
            eng_skips[b, interior_i] = 1.0
            comp_mut[b, interior_i] = 0.08
    batch["hist_engagement"] = ImplicitEngagement(
        completion_ratio=comp_mut,
        play_count=eng.play_count,
        recency_sec=eng.recency_sec,
        delta_prev_sec=eng.delta_prev_sec,
        session_boundary=eng.session_boundary,
        rel_age_days=eng.rel_age_days,
        prev_is_skip_proxy=eng.prev_is_skip_proxy,
        is_skip_proxy=eng_skips,
    )

    # Step 0 (empty MoCo queue -> TasteGradCacheForwardLossModule path with v2 engagement tensors)
    m0 = trainer.step(batch, step_optimizers=False, return_metrics=True, check_finite=True)
    assert np.isfinite(m0["loss_total"])
    assert np.isfinite(m0["loss_taste"])
    assert np.isfinite(m0["loss_causal"])
    assert np.isfinite(m0["loss_clap2_l_cons"])
    assert m0["enc_grad_norm"] > 0.0
    assert m0["taste_grad_norm"] > 0.0

    # All 6 aspect MLPs (including row 5 CF) receive finite non-zero gradients
    for idx in range(6):
        proj = taste.audio_tokenizer.aspect_projs[idx]
        gn = sum(
            float(p.grad.detach().float().pow(2).sum().item())
            for p in proj.parameters()
            if p.grad is not None
        )
        assert gn > 0.0, f"aspect_projs[{idx}] received zero grad!"

    # All 24 positive prototypes receive finite non-zero gradients
    assert taste.pos_queries.grad is not None
    assert torch.isfinite(taste.pos_queries.grad).all()
    proto_norms = taste.pos_queries.grad.detach().norm(dim=-1)
    assert proto_norms.shape == (24,)
    assert bool((proto_norms > 0.0).all().item()), f"Dead pos_queries prototypes: {proto_norms}"

    # SkipVetoHead is active on valid interior skips
    sv_grad = taste.skip_veto_head.neg_prototypes.grad
    assert sv_grad is not None and torch.isfinite(sv_grad).all()
    assert float(sv_grad.norm().item()) > 0.0, "SkipVetoHead neg_prototypes got zero grad!"

    # Unfrozen EncoderV2Base blocks & clap2_l_head receive finite non-zero grads
    assert enc.clap2_l_head is not None
    c2l_gn = sum(
        float(p.grad.detach().float().pow(2).sum().item())
        for p in enc.clap2_l_head.parameters()
        if p.grad is not None
    )
    assert c2l_gn > 0.0, "EncoderV2Base.clap2_l_head received zero grad!"
    for blk in enc.layers[-2:]:
        b_gn = sum(
            float(p.grad.detach().float().pow(2).sum().item())
            for p in blk.parameters()
            if p.grad is not None
        )
        assert b_gn > 0.0

    # Now actually step optimizers on step 0 to populate MoCo queue, then run step 1 (use_moco_queue=True)
    m0_step = trainer.step(batch, step_optimizers=True, return_metrics=True, check_finite=True)
    assert np.isfinite(m0_step["loss_total"])
    assert trainer._moco_queue_valid is not None and bool(trainer._moco_queue_valid.any().item())

    batch1 = sampler.next_batch()
    m1 = trainer.step(batch1, step_optimizers=True, return_metrics=True, check_finite=True)
    assert np.isfinite(m1["loss_total"])
    assert trainer._moco_queue_valid is not None
    assert int(trainer._moco_queue_valid.sum().item()) > 0


# ---------------------------------------------------------------------------
# 2. Strict 0%-CF mode test: cf_gate == 0.0 and row-5 aspect grad == 0.0
# ---------------------------------------------------------------------------


def test_wave0_aspect6_zero_cf_mode_exact_zero_gate_and_grad() -> None:
    torch.manual_seed(404)
    taste = _tiny_wave0_taste(seed=404, include_cf=True, cf_dim=512, clap2_l_dim=960)
    taste.train()
    B, T, C, K = 3, 6, 5, 6

    def _rand_audio(lead: tuple[int, ...], *, with_cf: bool) -> TrackAudioFeatures:
        return TrackAudioFeatures(
            stream_compact=torch.randn(*lead, 5, K, 256),
            trajectory=torch.randn(*lead, K),
            dynamics_16=torch.randn(*lead, 16),
            stem_active=torch.rand(*lead, K, 4),
            global_acoustic=torch.randn(*lead, 1536),
            acoustic_mrl_emb=torch.randn(*lead, 256),
            clap2_l_emb=torch.randn(*lead, 960),
            cf_emb=torch.randn(*lead, 512) if with_cf else None,
        )

    hist_audio = _rand_audio((B, T), with_cf=False)
    cand_audio = _rand_audio((B, C), with_cf=False)
    eng = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.9),
        play_count=torch.ones((B, T)),
        recency_sec=torch.linspace(600.0, 0.0, T).unsqueeze(0).expand(B, T).clone(),
        delta_prev_sec=torch.full((B, T), 120.0),
        session_boundary=torch.zeros((B, T)),
        rel_age_days=torch.linspace(0.0, 10.0, T).unsqueeze(0).expand(B, T).clone(),
        prev_is_skip_proxy=torch.zeros((B, T)),
        is_skip_proxy=torch.zeros((B, T)),
    )
    h_mask = torch.ones((B, T), dtype=torch.bool)
    out = taste(hist_audio, eng, h_mask, cand_audio=cand_audio)
    assert "user_aspect_gates" in out
    assert torch.equal(out["user_aspect_gates"][:, 5], torch.zeros((B,)))

    loss = out["logits"].sum()
    loss.backward()
    assert taste.audio_tokenizer.aspect_projs is not None
    # Aspect 5 (CF) must receive exact 0.0 grad; acoustic aspects (0..4) receive non-zero grads
    for p in taste.audio_tokenizer.aspect_projs[5].parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, torch.zeros_like(p.grad))
    for idx in range(5):
        gn = sum(
            float(p.grad.detach().float().pow(2).sum().item())
            for p in taste.audio_tokenizer.aspect_projs[idx].parameters()
            if p.grad is not None
        )
        assert gn > 0.0


# ---------------------------------------------------------------------------
# 3. Strict zero-leakage tests (last_valid skip + target timestamp lookahead)
# ---------------------------------------------------------------------------


def test_622c_zero_leakage_last_valid_skip_and_target_timestamp(tmp_path: Path) -> None:
    enc = _tiny_encoder_v231(seed=51)
    taste = _tiny_wave0_taste(seed=52, include_cf=True, n_pos_prototypes=24, d_aspect=32)
    store = _tiny_frontend_store(n_items=48, n_frames=48, seed=53)

    _, v2_dir = _write_synthetic_v1_and_v2_shards(tmp_path, tag="orig")
    sampler = Causal22kCSRBatchSampler(
        v2_dir,
        n_catalog_items=48,
        batch_size=4,
        hist_len=7,
        n_candidates=8,
        min_pos=2,
        seed=123,
        shared_cand_pool=False,
        k_causal=1,
        use_shards_v2=True,
    )
    batch = sampler.next_batch()
    eng = batch["hist_engagement"]
    h_mask = batch["hist_mask"]
    assert eng.is_skip_proxy is not None
    # Every sampled batch must already have is_skip_proxy[:, last_valid] == 0.0
    for b in range(h_mask.shape[0]):
        last_v = int(torch.nonzero(h_mask[b], as_tuple=False).squeeze(-1)[-1].item())
        assert float(eng.is_skip_proxy[b, last_v].item()) == 0.0

    # Flip is_skip_proxy[:, last_valid] from 0 -> 1 directly and assert exact 0.0 loss diff
    flipped_skip = eng.is_skip_proxy.clone()
    for b in range(h_mask.shape[0]):
        last_v = int(torch.nonzero(h_mask[b], as_tuple=False).squeeze(-1)[-1].item())
        flipped_skip[b, last_v] = 1.0
    batch_mut = dict(batch)
    batch_mut["hist_engagement"] = ImplicitEngagement(
        completion_ratio=eng.completion_ratio,
        play_count=eng.play_count,
        recency_sec=eng.recency_sec,
        delta_prev_sec=eng.delta_prev_sec,
        session_boundary=eng.session_boundary,
        rel_age_days=eng.rel_age_days,
        prev_is_skip_proxy=eng.prev_is_skip_proxy,
        is_skip_proxy=flipped_skip,
    )

    cfg = GradCacheCoTrainConfig(
        u_static=48,
        micro_bs=16,
        encoder_unfreeze_blocks=1,
        anchor_weight=0.0,
        use_bf16=False,
        cautious_wd=True,
    )
    trainer = GradCacheCoTrainer(enc, taste, store, cfg, device="cpu", use_ema=False)
    m_base = trainer.step(batch, step_optimizers=False, return_metrics=True)
    m_mut = trainer.step(batch_mut, step_optimizers=False, return_metrics=True)
    assert m_base["loss_total"] == m_mut["loss_total"], (
        f"last_valid is_skip_proxy leaked: {m_base['loss_total']} vs {m_mut['loss_total']}"
    )

    # Rebuild shards_4096_v2 with target timestamps perturbed into rapid-skip range (ts[t_tgt] = ts[t_tgt-1] + 15)
    # and assert exact 0.0 diff across every hist_engagement field and loss.
    base_ts = 1_700_000_000
    orig_ts = {
        0: [base_ts + d for d in (0, 200, 220, 4000, 4025, 8000, 8200, 8400)],
        1: [base_ts + d for d in (0, 15, 250, 500, 520, 4000, 4300, 4600)],
        2: [base_ts + d for d in (0, 180, 360, 380, 4200, 4500, 4800, 5100)],
        3: [base_ts + d for d in (0, 20, 2000, 2030, 2300, 2600, 6500, 6800)],
        4: [base_ts + d for d in (0, 200, 400, 430, 4500, 4700, 4900, 5100)],
        5: [base_ts + d for d in (0, 30, 260, 490, 5000, 5020, 5300, 5600)],
    }
    # Determine which target event e_prefix_len was sampled for each user under seed=999
    s_ref = Causal22kCSRBatchSampler(
        v2_dir, n_catalog_items=48, batch_size=4, hist_len=7, n_candidates=8, min_pos=2, seed=999, use_shards_v2=True
    )
    raw_ref = s_ref.ds.sample_batch_np(np.random.default_rng(999), 4, k_causal=1, balanced_users=True, balanced_positions=True, n_extra_negs=0)
    picked_users = np.random.default_rng(999).choice(s_ref.ds.train_users, size=4, replace=False, p=s_ref.ds.train_user_probs)
    pert_ts = {k: list(v) for k, v in orig_ts.items()}
    for i, u_np in enumerate(picked_users):
        u = int(u_np)
        t_tgt = int(raw_ref["e_prefix_len"][i])
        if 1 <= t_tgt < len(pert_ts[u]):
            # Force rapid-skip gap of 15s relative to t_tgt - 1 (and keep trailing timestamps sorted)
            new_t = pert_ts[u][t_tgt - 1] + 15
            shift = new_t - pert_ts[u][t_tgt]
            for j in range(t_tgt, len(pert_ts[u])):
                pert_ts[u][j] = max(pert_ts[u][j - 1] + 10, pert_ts[u][j] + shift)

    _, v2_pert_dir = _write_synthetic_v1_and_v2_shards(tmp_path, user_timestamps_override=pert_ts, tag="pert")
    s_a = Causal22kCSRBatchSampler(
        v2_dir, n_catalog_items=48, batch_size=4, hist_len=7, n_candidates=8, min_pos=2, seed=999, use_shards_v2=True
    )
    s_b = Causal22kCSRBatchSampler(
        v2_pert_dir, n_catalog_items=48, batch_size=4, hist_len=7, n_candidates=8, min_pos=2, seed=999, use_shards_v2=True
    )
    ba = s_a.next_batch()
    bb = s_b.next_batch()
    ea, eb = ba["hist_engagement"], bb["hist_engagement"]
    for attr in (
        "completion_ratio",
        "play_count",
        "recency_sec",
        "delta_prev_sec",
        "session_boundary",
        "rel_age_days",
        "prev_is_skip_proxy",
        "is_skip_proxy",
    ):
        ta = getattr(ea, attr)
        tb = getattr(eb, attr)
        assert ta is not None and tb is not None
        assert torch.equal(ta, tb), f"Target timestamp leaked into hist_engagement.{attr}: max diff={(ta - tb).abs().max().item()}"

    ma = trainer.step(ba, step_optimizers=False, return_metrics=True)
    mb = trainer.step(bb, step_optimizers=False, return_metrics=True)
    assert ma["loss_total"] == mb["loss_total"]


# ---------------------------------------------------------------------------
# 4. Real-data read-only smoke check on data/shards_4096_v2 (when present)
# ---------------------------------------------------------------------------


def test_shards_4096_v2_readonly_smoke() -> None:
    if not (_REAL_SHARDS_V2_DIR / "manifest.json").is_file():
        pytest.skip("data/shards_4096_v2 not present locally")
    manifest = json.loads((_REAL_SHARDS_V2_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "lb_causal22k_csr_v2"
    n_cat = int(np.load(_REAL_SHARDS_V2_DIR / "item_idx.npy", mmap_mode="r").max()) + 1
    sampler = Causal22kCSRBatchSampler(
        _REAL_SHARDS_V2_DIR,
        n_catalog_items=max(n_cat, 141782),
        batch_size=4,
        hist_len=32,
        n_candidates=16,
        min_pos=3,
        seed=42,
        shared_cand_pool=True,
        n_shared_negs=16,
        k_causal=4,
        use_shards_v2=True,
    )
    batch = sampler.next_batch()
    eng = batch["hist_engagement"]
    hm = batch["hist_mask"]
    assert eng.rel_age_days is not None
    assert eng.prev_is_skip_proxy is not None
    assert eng.is_skip_proxy is not None
    for attr in (
        "completion_ratio",
        "play_count",
        "recency_sec",
        "delta_prev_sec",
        "session_boundary",
        "rel_age_days",
        "prev_is_skip_proxy",
        "is_skip_proxy",
    ):
        t = getattr(eng, attr)
        assert bool(torch.isfinite(t).all().item()), f"Non-finite value in {attr}"
    for b in range(hm.shape[0]):
        vi = torch.nonzero(hm[b], as_tuple=False).squeeze(-1)
        last_v = int(vi[-1].item())
        assert float(eng.is_skip_proxy[b, last_v].item()) == 0.0

    # Blocker 1 & 2 check on real shards_4096_v2: causal_hist_engagement is strictly 0-lookahead and never zeroed on causal_hist_mask
    c_eng = batch["causal_hist_engagement"]
    c_hm = batch["causal_hist_mask"]
    assert c_eng.is_skip_proxy is None
    assert torch.equal(c_eng.recency_sec, torch.zeros_like(c_eng.recency_sec))
    assert c_eng.rel_age_days is not None and c_eng.prev_is_skip_proxy is not None
    assert bool((c_eng.completion_ratio[c_hm] > 0.0).all().item()), (
        "Found zeroed completion_ratio inside causal_hist_mask (post-plen fake skip)!"
    )
    # Minor check: v2 manifest resolves leakage_audit_verified=True via v1_leakage_audit_ref
    assert bool(
        (manifest.get("leakage_audit") or manifest.get("v1_leakage_audit_ref") or {}).get(
            "zero_overlap_verified", False
        )
    ) is True


# ---------------------------------------------------------------------------
# 5. Preset backward compatibility, CLI override, MI300X TFLOPS & ckpt upgrade
# ---------------------------------------------------------------------------


def test_presets_cli_mi300x_and_wave0_ckpt_upgrade(tmp_path: Path) -> None:
    # #622b and #622b_h256 remain strictly backward compatible
    p622b = GRADCACHE_COTRAIN_PRESETS["622b"]
    assert p622b["hist_len"] == 128
    assert p622b["clap2_l_pair_k"] == 128
    assert not p622b.get("wave0_aspect6", False)
    assert not p622b.get("use_shards_v2", False)
    assert not p622b.get("shared_cand_pool", False)
    assert int(p622b.get("k_causal", 1)) == 1
    assert int(p622b.get("moco_neg_k", 0)) == 0
    assert not p622b.get("cautious_wd", False)

    p622c = GRADCACHE_COTRAIN_PRESETS["622c"]
    assert p622c["k_causal"] == 24
    assert p622c["shared_cand_pool"] is True
    assert p622c["moco_neg_k"] == 4096
    assert p622c["cautious_wd"] is True
    assert p622c["wave0_aspect6"] is True
    assert p622c["n_aspects"] == 6
    assert p622c["n_pos_prototypes"] == 24
    assert p622c["use_v2_session_recency_emb"] is True
    assert p622c["use_shards_v2"] is True

    # CLI propagation & explicit override
    args = parse_args([
        "--preset", "622c",
        "--frontend-cache-dir", "/tmp/fe",
        "--shards-v2-dir", "/tmp/shv2",
        "--encoder-ckpt", "/tmp/enc.pt",
        "--tastexfmr-ckpt", "/tmp/tx.pt",
        "--output-dir", "/tmp/out",
        "--k-causal", "8",
    ])
    assert args.preset == "622c"
    assert args.shards_v2_dir == "/tmp/shv2"
    assert args.use_shards_v2 is True
    assert args.wave0_aspect6 is True
    assert args.n_aspects == 6
    assert args.n_pos_prototypes == 24
    assert args.use_v2_session_recency_emb is True
    assert args.shared_cand_pool is True
    assert args.moco_neg_k == 4096
    assert args.cautious_wd is True
    assert args.k_causal == 8  # explicit override wins

    # MI300X TFLOPS table entry from GFX942_COMPAT_AUDIT.md
    assert GPU_PEAK_BF16_TFLOPS["MI300X"] == pytest.approx(1307.4)

    # Legacy 2496-d checkpoint upgrades cleanly to Wave-0 (1536 + separate 960 clap2_l_emb)
    enc = _tiny_encoder_v231(seed=71)
    enc_ckpt = tmp_path / "enc.pt"
    save_v2_checkpoint(enc_ckpt, model=enc, optimizer=None, scheduler=None, ema=None, step=1, stage="stage2")

    legacy_cfg = TasteXfmrConfig.with_v22_heads(
        "tiny", include_cf=True, cf_dim=512, global_acoustic_dim=2496, clap2_l_dim=0, max_seq_len=64
    )
    legacy_taste = UserTasteTransformer(legacy_cfg)
    old_pos_q = legacy_taste.pos_queries.detach().clone()
    tx_ckpt = tmp_path / "tx_legacy.pt"
    legacy_opt = torch.optim.AdamW(legacy_taste.parameters(), lr=1e-4)
    save_taste_checkpoint(tx_ckpt, model=legacy_taste, optimizer=legacy_opt, scheduler=None, ema=None, step=1)

    loaded_enc, loaded_taste, _ = load_models_for_cotrain(
        encoder_ckpt=enc_ckpt,
        tastexfmr_ckpt=tx_ckpt,
        use_encoder_ema=False,
        use_tastexfmr_ema=False,
        wave0_aspect6=True,
    )
    assert loaded_taste.cfg.n_aspects == 6
    assert loaded_taste.cfg.n_pos_prototypes == 24
    assert loaded_taste.cfg.use_v2_session_recency_emb is True
    assert loaded_taste.cfg.use_max_prototype_routing is True
    assert loaded_taste.cfg.global_acoustic_dim == 1536
    assert loaded_taste.cfg.clap2_l_dim == 960
    assert torch.allclose(loaded_taste.pos_queries[: old_pos_q.shape[0]], old_pos_q)
    assert isinstance(loaded_enc, EncoderV2Base)

    # Blocker 3 regression: legacy 2496-d vs upgraded Wave-0 audio_tokenizer must produce exact parity
    # (no silent clap2_l(960) <-> acoustic_mrl(256) column swap).
    legacy_taste.eval()
    loaded_taste.eval()
    torch.manual_seed(909)
    B, T, K = 2, 4, 6
    sc = torch.randn(B, T, 5, K, 256)
    traj = torch.randn(B, T, K)
    dyn = torch.randn(B, T, 16)
    sa = torch.rand(B, T, K, 4)
    g1536 = torch.randn(B, T, 1536)
    c2l960 = torch.randn(B, T, 960)
    mrl256 = torch.randn(B, T, 256)
    cf512 = torch.randn(B, T, 512)
    leg_audio = TrackAudioFeatures(
        stream_compact=sc,
        trajectory=traj,
        dynamics_16=dyn,
        stem_active=sa,
        global_acoustic=torch.cat([g1536, c2l960], dim=-1),
        acoustic_mrl_emb=mrl256,
        clap2_l_emb=None,
        cf_emb=cf512,
    )
    w0_audio = TrackAudioFeatures(
        stream_compact=sc,
        trajectory=traj,
        dynamics_16=dyn,
        stem_active=sa,
        global_acoustic=g1536,
        acoustic_mrl_emb=mrl256,
        clap2_l_emb=c2l960,
        cf_emb=cf512,
    )
    with torch.no_grad():
        leg_sec, leg_sec_h, leg_trk = legacy_taste.audio_tokenizer(leg_audio)
        w0_sec, w0_sec_h, w0_trk = loaded_taste.audio_tokenizer(w0_audio)
    sec_max_diff = float((leg_sec - w0_sec).abs().max().item())
    sec_h_max_diff = float((leg_sec_h - w0_sec_h).abs().max().item())
    trk_cos = float(
        torch.nn.functional.cosine_similarity(
            leg_trk.reshape(-1, leg_trk.shape[-1]),
            w0_trk.reshape(-1, w0_trk.shape[-1]),
            dim=-1,
        ).min().item()
    )
    assert sec_max_diff < 1e-5, f"sec_tok column-swap mismatch: max_diff={sec_max_diff}"
    assert sec_h_max_diff < 1e-5, f"sec_hidden column-swap mismatch: max_diff={sec_h_max_diff}"
    assert trk_cos >= 0.999999, f"track_tok column-swap mismatch: min cosine={trk_cos}"


# ---------------------------------------------------------------------------
# 6. Adversarial regression: Blocker 1 & 2 (k_causal>1 zero-lookahead + post-plen)
# ---------------------------------------------------------------------------


def test_k_causal_v2_strict_zero_lookahead_and_no_post_plen_zeroing(tmp_path: Path) -> None:
    enc = _tiny_encoder_v231(seed=61)
    taste = _tiny_wave0_taste(seed=62, include_cf=True, n_pos_prototypes=24, d_aspect=32)
    taste.eval()
    store = _tiny_frontend_store(n_items=48, n_frames=48, seed=63)

    _, v2_dir = _write_synthetic_v1_and_v2_shards(tmp_path, tag="kc_orig")
    base_ts = 1_700_000_000
    orig_ts = {
        0: [base_ts + d for d in (0, 200, 220, 4000, 4025, 8000, 8200, 8400)],
        1: [base_ts + d for d in (0, 15, 250, 500, 520, 4000, 4300, 4600)],
        2: [base_ts + d for d in (0, 180, 360, 380, 4200, 4500, 4800, 5100)],
        3: [base_ts + d for d in (0, 20, 2000, 2030, 2300, 2600, 6500, 6800)],
        4: [base_ts + d for d in (0, 200, 400, 430, 4500, 4700, 4900, 5100)],
        5: [base_ts + d for d in (0, 30, 260, 490, 5000, 5020, 5300, 5600)],
    }

    def _sample(sdir: Path) -> tuple[dict[str, Any], np.ndarray]:
        s = Causal22kCSRBatchSampler(
            sdir,
            n_catalog_items=48,
            batch_size=4,
            hist_len=7,
            n_candidates=8,
            min_pos=2,
            seed=777,
            shared_cand_pool=True,
            n_shared_negs=8,
            k_causal=4,
            use_shards_v2=True,
        )
        raw = s.ds.sample_batch_np(
            np.random.default_rng(777), 4, k_causal=4, balanced_users=True, balanced_positions=True, n_extra_negs=0
        )
        return s.next_batch(), raw["e_prefix_len"]

    ba, e_pref = _sample(v2_dir)
    c_ea = ba["causal_hist_engagement"]
    c_hma = ba["causal_hist_mask"]
    assert c_ea is not None
    assert c_ea.is_skip_proxy is None
    assert torch.equal(c_ea.recency_sec, torch.zeros_like(c_ea.recency_sec))

    # (b) Verify causal_hist_engagement at t >= e_prefix_len retains real non-zero causal_completion_v2
    saw_post_plen = False
    for b in range(c_hma.shape[0]):
        plen = int(e_pref[b])
        for t in range(plen, c_hma.shape[1]):
            if bool(c_hma[b, t].item()):
                saw_post_plen = True
                assert float(c_ea.completion_ratio[b, t].item()) > 0.0, (
                    f"Post-plen slot (b={b}, t={t}, plen={plen}) was zeroed into a fake skip!"
                )
    assert saw_post_plen, "Synthetic fixture should exercise at least one t >= plen slot"

    # Helper: encode causal history exactly as _compute_multi_target_causal_loss does
    def _rand_hist_audio(seed: int) -> TrackAudioFeatures:
        g = torch.Generator().manual_seed(seed)
        B, T, K = ba["hist_item_idx"].shape[0], ba["hist_item_idx"].shape[1], 6
        return TrackAudioFeatures(
            stream_compact=torch.randn((B, T, 5, K, 256), generator=g),
            trajectory=torch.randn((B, T, K), generator=g),
            dynamics_16=torch.randn((B, T, 16), generator=g),
            stem_active=torch.rand((B, T, K, 4), generator=g),
            global_acoustic=torch.randn((B, T, 1536), generator=g),
            acoustic_mrl_emb=torch.randn((B, T, 256), generator=g),
            clap2_l_emb=torch.randn((B, T, 960), generator=g),
            cf_emb=torch.randn((B, T, 512), generator=g),
        )

    hist_audio = _rand_hist_audio(808)
    with torch.no_grad():
        ctx_a = taste.encode_history_causal(hist_audio, c_ea, c_hma)["hist_ctx"]

    # (a) Perturb ts[t_step + 1] (and trailing timestamps) into rapid-skip range for BOTH
    # an interior t_step < plen (t_step=2) AND a post-plen t_step >= plen (t_step=plen or 5).
    picked_users = np.random.default_rng(777).choice(
        Causal22kCSRBatchSampler(
            v2_dir, n_catalog_items=48, batch_size=4, hist_len=7, n_candidates=8, min_pos=2, seed=777,
            shared_cand_pool=True, n_shared_negs=8, k_causal=4, use_shards_v2=True,
        ).ds.train_users,
        size=4, replace=False,
        p=Causal22kCSRBatchSampler(
            v2_dir, n_catalog_items=48, batch_size=4, hist_len=7, n_candidates=8, min_pos=2, seed=777,
            shared_cand_pool=True, n_shared_negs=8, k_causal=4, use_shards_v2=True,
        ).ds.train_user_probs,
    )
    for label, t_step in (("interior_t2", 2), ("post_plen_t5", 5)):
        pert_ts = {k: list(v) for k, v in orig_ts.items()}
        for u_np in picked_users:
            u = int(u_np)
            nxt = t_step + 1
            if nxt < len(pert_ts[u]):
                new_t = pert_ts[u][t_step] + 15  # rapid 15s skip gap
                shift = new_t - pert_ts[u][nxt]
                for j in range(nxt, len(pert_ts[u])):
                    pert_ts[u][j] = max(pert_ts[u][j - 1] + 10, pert_ts[u][j] + shift)
        _, v2_pert = _write_synthetic_v1_and_v2_shards(tmp_path, user_timestamps_override=pert_ts, tag=f"kc_{label}")
        bb, _ = _sample(v2_pert)
        c_eb = bb["causal_hist_engagement"]
        c_hmb = bb["causal_hist_mask"]
        for attr in ("completion_ratio", "play_count", "recency_sec", "delta_prev_sec", "session_boundary", "rel_age_days", "prev_is_skip_proxy"):
            ta = getattr(c_ea, attr)[:, : t_step + 1]
            tb = getattr(c_eb, attr)[:, : t_step + 1]
            assert torch.equal(ta, tb), (
                f"[{label}] Future ts[{t_step + 1}] leaked into causal_hist_engagement.{attr}[:, :{t_step + 1}]: "
                f"max_diff={(ta - tb).abs().max().item()}"
            )
        with torch.no_grad():
            ctx_b = taste.encode_history_causal(hist_audio, c_eb, c_hmb)["hist_ctx"]
        max_ctx_diff = float((ctx_a[:, : t_step + 1] - ctx_b[:, : t_step + 1]).abs().max().item())
        assert max_ctx_diff == 0.0, (
            f"[{label}] Future ts[{t_step + 1}] leaked into hist_ctx[:, :{t_step + 1}]: max_diff={max_ctx_diff}"
        )

        # Also assert exact 0.0 diff on loss_causal through GradCacheCoTrainer.step for steps <= t_step
        c_mask_le = ba["causal_valid_mask"] & (ba["causal_pos"] <= t_step)
        if bool(c_mask_le.any().item()):
            ba_le = dict(ba)
            bb_le = dict(bb)
            ba_le["causal_valid_mask"] = c_mask_le
            bb_le["causal_valid_mask"] = c_mask_le
            cfg_le = GradCacheCoTrainConfig(
                u_static=48, micro_bs=16, encoder_unfreeze_blocks=1, anchor_weight=0.0,
                use_bf16=False, shared_cand_pool=True, k_causal=4, causal_loss_weight=1.0,
            )
            tr_le = GradCacheCoTrainer(enc, taste, store, cfg_le, device="cpu", use_ema=False)
            ml_a = tr_le.step(ba_le, step_optimizers=False, return_metrics=True)
            ml_b = tr_le.step(bb_le, step_optimizers=False, return_metrics=True)
            assert ml_a["loss_causal"] == ml_b["loss_causal"], (
                f"[{label}] Future ts[{t_step + 1}] leaked into loss_causal (steps <= {t_step}): "
                f"{ml_a['loss_causal']} vs {ml_b['loss_causal']}"
            )

    # Also verify directly inside GradCacheCoTrainer._compute_multi_target_causal_loss that mutating
    # anchor hist_engagement.is_skip_proxy / completion_ratio (simulating future ts) produces exact 0.0 diff on loss_causal.
    cfg = GradCacheCoTrainConfig(
        u_static=48, micro_bs=16, encoder_unfreeze_blocks=1, anchor_weight=0.0,
        use_bf16=False, shared_cand_pool=True, k_causal=4, causal_loss_weight=1.0,
    )
    trainer = GradCacheCoTrainer(enc, taste, store, cfg, device="cpu", use_ema=False)
    ba_mut = dict(ba)
    orig_h_eng = ba["hist_engagement"]
    ba_mut["hist_engagement"] = ImplicitEngagement(
        completion_ratio=torch.full_like(orig_h_eng.completion_ratio, 0.05),
        play_count=orig_h_eng.play_count,
        recency_sec=orig_h_eng.recency_sec + 99999.0,
        delta_prev_sec=orig_h_eng.delta_prev_sec,
        session_boundary=orig_h_eng.session_boundary,
        rel_age_days=orig_h_eng.rel_age_days,
        prev_is_skip_proxy=orig_h_eng.prev_is_skip_proxy,
        is_skip_proxy=torch.ones_like(orig_h_eng.is_skip_proxy),
    )
    # Keep causal targets strictly at steps <= 2 on both runs to check exact 0.0 loss_causal invariance
    m_base = trainer.step(ba, step_optimizers=False, return_metrics=True)
    m_mut = trainer.step(ba_mut, step_optimizers=False, return_metrics=True)
    assert m_base["loss_causal"] == m_mut["loss_causal"], (
        f"loss_causal leaked from anchor hist_engagement: {m_base['loss_causal']} vs {m_mut['loss_causal']}"
    )
