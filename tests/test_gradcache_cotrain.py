"""CPU-only verification suite for `#622` Exact 3-Pass `GradCache` `TasteXfmr -> AudioEncoder` Co-Training.

Covers:
  1. Mandatory exact gradient equivalence (`atol=1e-5`): naive single-graph end-to-end
     `loss.backward()` vs 3-pass `GradCache` (`micro_bs=2`, `anchor_w=0.0`) on BOTH
     `EncoderV2Base` AND `UserTasteTransformer` parameters, plus exact `0.0` padded-slot
     gradient invariance and dropout RNG parity.
  2. Adversarial mutants: corrupting `G_z` / skipping Pass 3 breaks equivalence; NaN/Inf
     injection triggers `GradCacheNaNError` BEFORE `opt.step()` with zero parameter drift;
     out-of-bounds indices fail closed.
  3. Stage-1 acoustic anchor: exact zero at identity, padded-slot zero invariance, strict
     micro-batch invariance (`micro_bs=2` vs `4` vs `8`), and single-graph equivalence.
  4. Unfrozen-block gradient isolation (`stage2_frozen_trunk` exit, frozen bottom blocks
     have `grad is None`, teacher-only heads stay frozen, layer-wise LR decay ratios,
     `freeze_tastexfmr=True` isolation).
  5. Exact head geometry parity vs `scripts/extract_v2_catalog_embeddings.py` (`_ExtractStepModule`)
     and `U > U_static` overflow handling (`error` vs `fallback_frozen`).
  6. `0` Dynamo graph breaks on BOTH `EncoderMicroBatchForward` and
     `TasteGradCacheForwardLossModule`, plus `backend='tpu'` compile selection.
  7. Checkpoint schema parity (`encoder_cotrain_best.pt` reload via `load_v2_checkpoint`,
     `tastexfmr_cotrain_best.pt` reload via `load_taste_checkpoint`, zero leaked `_cat_*`
     buffers + fail-closed leakage mutant).
  8. CLI `--help`, `--preflight-only`, and full 2-step CPU smoke run with `feats_u8` mmap
     cache and packed `taste_shards`.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, load_v2_checkpoint, save_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.taste_xfmr.data_packer import (
    InteractionEvent,
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    pack_user_sequences,
)
from eigenrhythm.taste_xfmr.gradcache_cotrain import (
    AlignedFrontendStore,
    EncoderMicroBatchForward,
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    GradCacheNaNError,
    InMemoryFrontendStore,
    TasteGradCacheForwardLossModule,
    _maybe_compile_encoder_mb,
    build_encoder_layerwise_param_groups,
    configure_gradcache_encoder_unfreezing,
    pack_unique_track_batch,
    resolve_active_audio_fields,
    save_cotrain_checkpoints,
    stage1_anchor_loss,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    TasteLossConfig,
    TasteModelEMA,
    TasteXfmrLoss,
    load_taste_checkpoint,
    save_taste_checkpoint,
)
from scripts.extract_v2_catalog_embeddings import _ExtractStepModule, extract_catalog_embeddings


# ---------------------------------------------------------------------------
# Tiny Deterministic Fixtures (Fast CPU-Only)
# ---------------------------------------------------------------------------


def _build_tiny_encoder_v2(
    *,
    seed: int = 101,
    n_layers: int = 4,
    dropout: float = 0.0,
    with_teacher_heads: bool = False,
    use_trajectory_delta: bool = False,
) -> EncoderV2Base:
    torch.manual_seed(seed)
    cfg = EncoderV2BaseConfig(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3-w4-wide",
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        d_model=64,
        n_early_layers=0,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        early_ffn_dim=128,
        dropout=float(dropout),
        readout_heads=4,
        use_qk_norm=True,
        drop_ratio=0.0,
        mxu_align_tokens=0,
        attn_impl="sdpa",
        fused_layer_weighting=True,
        use_block_attnres=False,
        loop_upper_repeats=1,
        with_teacher_heads=bool(with_teacher_heads),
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
        use_trajectory_delta=bool(use_trajectory_delta),
        cf_per_group_norm=True,
    )
    return EncoderV2Base(cfg)


def _build_tiny_taste_model(
    *,
    seed: int = 202,
    dropout: float = 0.0,
    cf_dropout_prob: float = 0.0,
    include_cf: bool = True,
) -> UserTasteTransformer:
    torch.manual_seed(seed)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=include_cf)
    cfg.dropout = float(dropout)
    cfg.cf_dropout_prob = float(cf_dropout_prob)
    return UserTasteTransformer(cfg)


def _make_u8_frontend_tensors(
    n_tracks: int,
    *,
    n_channels: int = 240,
    n_frames: int = 48,
    seed: int = 303,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    feats_u8 = torch.randint(0, 256, (n_tracks, n_channels, n_frames), generator=g, dtype=torch.uint8)
    lo = torch.randn((n_tracks, n_channels, 1), generator=g, dtype=torch.float32) * 0.2
    scale = torch.rand((n_tracks, n_channels, 1), generator=g, dtype=torch.float32) * 0.01 + 1e-4
    lo_sc = torch.cat([lo, scale], dim=-1)
    aux_fp16 = (torch.randn((n_tracks, n_frames, 4), generator=g, dtype=torch.float32) * 0.25).to(torch.float16)
    return feats_u8, lo_sc, aux_fp16


def _make_index_taste_batch(
    *,
    batch_size: int = 2,
    hist_len: int = 4,
    n_candidates: int = 4,
    n_tracks: int = 10,
    seed: int = 404,
) -> dict:
    """Build a deterministic index-based batch with skips + positive targets + masked padding."""
    rng = np.random.default_rng(seed)
    # Reference strictly tracks in [1..5] (5 unique tracks) so track 0 is unused dummy pad!
    hist_idx = torch.tensor(
        [
            [1, 2, 3, 0],  # last slot masked out
            [2, 4, 1, 5],
        ][:batch_size],
        dtype=torch.int64,
    )
    if batch_size > 2:
        extra = torch.as_tensor(rng.integers(1, min(n_tracks, 6), size=(batch_size - 2, hist_len)), dtype=torch.int64)
        hist_idx = torch.cat([hist_idx, extra], dim=0)
    hist_idx = hist_idx[:, :hist_len]

    hist_mask = torch.ones((batch_size, hist_len), dtype=torch.bool)
    if hist_len >= 4:
        hist_mask[0, -1] = False

    cand_idx = torch.tensor(
        [
            [4, 5, 2, 1],
            [3, 5, 4, 2],
        ][:batch_size],
        dtype=torch.int64,
    )
    if batch_size > 2:
        extra_c = torch.as_tensor(
            rng.integers(1, min(n_tracks, 6), size=(batch_size - 2, n_candidates)), dtype=torch.int64
        )
        cand_idx = torch.cat([cand_idx, extra_c], dim=0)
    cand_idx = cand_idx[:, :n_candidates]

    # Include both high-completion (>0.8) and skipped (<0.2) history events so SkipVetoHead is active
    comp = torch.full((batch_size, hist_len), 0.9, dtype=torch.float32)
    comp[0, 1] = 0.10  # skip in user 0
    comp[1, 0] = 0.15  # skip in user 1

    eng = ImplicitEngagement(
        completion_ratio=comp,
        play_count=torch.ones((batch_size, hist_len), dtype=torch.float32),
        recency_sec=torch.linspace(3600.0, 60.0, hist_len).unsqueeze(0).expand(batch_size, -1).clone(),
        delta_prev_sec=torch.full((batch_size, hist_len), 210.0, dtype=torch.float32),
        session_boundary=torch.zeros((batch_size, hist_len), dtype=torch.float32),
    )

    pos_mask = torch.zeros((batch_size, n_candidates), dtype=torch.bool)
    pos_mask[:, 0] = True
    cand_valid_mask = torch.ones((batch_size, n_candidates), dtype=torch.bool)
    skip_cand_mask = torch.zeros((batch_size, n_candidates), dtype=torch.bool)
    skip_cand_mask[:, 1] = True

    return {
        "hist_item_idx": hist_idx,
        "cand_item_idx": cand_idx,
        "hist_engagement": eng,
        "hist_mask": hist_mask,
        "pos_mask": pos_mask,
        "cand_valid_mask": cand_valid_mask,
        "skip_cand_mask": skip_cand_mask,
    }


def _write_disk_frontend_u8_cache(
    cache_dir: Path,
    keys: list[str],
    feats_u8: torch.Tensor,
    lo_sc: torch.Tensor,
    aux_fp16: torch.Tensor,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_tracks, n_channels, n_frames = feats_u8.shape
    aux_dim = int(aux_fp16.shape[-1])
    assert len(keys) == n_tracks
    (cache_dir / "frontend_feats_u8.bin").write_bytes(feats_u8.numpy().astype(np.uint8).tobytes())
    (cache_dir / "frontend_scales_f32.bin").write_bytes(lo_sc.numpy().astype(np.float32).tobytes())
    (cache_dir / "frontend_aux_fp16.bin").write_bytes(aux_fp16.numpy().astype(np.float16).tobytes())
    meta = {
        "n_channels": int(n_channels),
        "n_frames": int(n_frames),
        "aux_dim": int(aux_dim),
        "dtype": "uint8_per_channel",
        "scales_dtype": "float32",
        "contiguous_energy_bands": True,
        "keys": list(keys),
        "present_keys": list(keys),
    }
    (cache_dir / "frontend_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return cache_dir


def _run_naive_single_graph_backward(
    audio_encoder: EncoderV2Base,
    taste_model: UserTasteTransformer,
    criterion: TasteXfmrLoss,
    frontend_store: InMemoryFrontendStore,
    batch: dict,
    *,
    active_fields: tuple[str, ...],
    anchor_weight: float = 0.0,
    ref_audio_encoder: EncoderV2Base | None = None,
    anchor_include_cf: bool = False,
) -> float:
    """Reference naive single-graph end-to-end forward + backward over unique tracks."""
    packed = pack_unique_track_batch(
        batch["hist_item_idx"],
        batch["cand_item_idx"],
        u_static=batch["hist_item_idx"].numel() + batch["cand_item_idx"].numel(),
        n_catalog_items=frontend_store.n_items,
        hist_mask=batch["hist_mask"],
        cand_valid_mask=batch["cand_valid_mask"],
        pos_mask=batch["pos_mask"],
    )
    n_valid = packed.n_unique_cached
    valid_ids = packed.unique_track_ids[:n_valid]
    u_feats, u_scales, u_aux = frontend_store.read_batch(valid_ids)

    mb_fwd = EncoderMicroBatchForward(
        audio_encoder,
        active_fields=active_fields,
        use_u8=frontend_store.use_u8,
        use_bf16=False,
        amp_dev="cpu",
    )
    z_valid_tuple = mb_fwd(u_feats, u_scales, u_aux)
    z_by_name = dict(zip(active_fields, z_valid_tuple, strict=True))
    table = TrackAudioFeatures(
        stream_compact=z_by_name["stream_compact"],
        trajectory=z_by_name["trajectory"],
        dynamics_16=z_by_name["dynamics_16"],
        stem_active=z_by_name["stem_active"],
        global_acoustic=z_by_name.get("global_acoustic"),
        acoustic_mrl_emb=z_by_name.get("acoustic_mrl_emb"),
        cf_emb=z_by_name.get("cf_emb"),
    )

    # Remap local indices safely within [0, n_valid)
    h_idx = packed.hist_local_idx.clamp(max=max(n_valid - 1, 0))
    c_idx = packed.cand_local_idx.clamp(max=max(n_valid - 1, 0))
    hist_audio = table.gather_leading(h_idx)
    cand_audio = table.gather_leading(c_idx)

    out = taste_model(hist_audio, batch["hist_engagement"], batch["hist_mask"], cand_audio=cand_audio)
    loss_taste, _ = criterion(
        out,
        batch["pos_mask"],
        cand_valid_mask=batch["cand_valid_mask"],
        skip_cand_mask=batch["skip_cand_mask"],
        return_metrics=False,
    )
    total = loss_taste
    if anchor_weight > 0.0 and ref_audio_encoder is not None:
        ref_fwd = EncoderMicroBatchForward(
            ref_audio_encoder,
            active_fields=active_fields,
            use_u8=frontend_store.use_u8,
            use_bf16=False,
            amp_dev="cpu",
        )
        with torch.no_grad():
            z_ref_tuple = ref_fwd(u_feats, u_scales, u_aux)
        z_ref_map = dict(zip(active_fields, z_ref_tuple, strict=True))
        anc = stage1_anchor_loss(
            z_by_name,
            z_ref_map,
            torch.ones((n_valid,), dtype=torch.bool),
            total_valid_count=torch.tensor(float(n_valid)),
            include_cf=anchor_include_cf,
        )
        total = total + float(anchor_weight) * anc

    total.backward()
    return float(total.detach().item())


# ---------------------------------------------------------------------------
# 1. MANDATORY EXACTNESS PROOF (Single-Graph vs 3-Pass GradCache)
# ---------------------------------------------------------------------------


def test_gradcache_exact_gradient_equivalence_fp32():
    """MANDATORY PROOF: 3-pass GradCache matches naive single-graph end-to-end grads to atol=1e-5."""
    enc_naive = _build_tiny_encoder_v2(seed=11, n_layers=4, dropout=0.0)
    taste_naive = _build_tiny_taste_model(seed=22, dropout=0.0, cf_dropout_prob=0.0)

    enc_gc = copy.deepcopy(enc_naive)
    taste_gc = copy.deepcopy(taste_naive)

    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=10, n_frames=48, seed=33)
    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=10, seed=44)

    active_fields = resolve_active_audio_fields(taste_naive.cfg, enc_naive)
    configure_gradcache_encoder_unfreezing(
        enc_naive,
        unfreeze_blocks=2,
        include_global_heads=True,
        include_acoustic_mrl=True,
        include_cf=True,
        strip_untrained_trajectory=True,
    )
    enc_naive.eval()
    taste_naive.train()

    criterion = TasteXfmrLoss(TasteLossConfig())
    loss_naive = _run_naive_single_graph_backward(
        enc_naive, taste_naive, criterion, store, batch, active_fields=active_fields, anchor_weight=0.0
    )

    gc_cfg = GradCacheCoTrainConfig(
        u_static=8,  # 5 unique valid tracks + 3 padded slots!
        micro_bs=2,
        encoder_unfreeze_blocks=2,
        anchor_weight=0.0,
        use_bf16=False,
        use_compile=False,
        encoder_eval_mode=True,
    )
    trainer = GradCacheCoTrainer(
        enc_gc, taste_gc, store, gc_cfg, loss_cfg=TasteLossConfig(), device="cpu", use_ema=False
    )
    metrics = trainer.step(batch, step_optimizers=False)

    assert metrics["n_unique_cached"] == 5
    assert metrics["loss_taste"] == pytest.approx(loss_naive, abs=1e-5)

    # Compare EVERY unfrozen encoder parameter gradient
    n_enc_checked = 0
    n_enc_nonzero = 0
    for (n1, p1), (n2, p2) in zip(enc_naive.named_parameters(), enc_gc.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.requires_grad == p2.requires_grad, f"requires_grad mismatch on {n1}"
        if not p1.requires_grad:
            assert p1.grad is None and p2.grad is None, f"frozen param {n1} received grad!"
            continue
        assert p1.grad is not None and p2.grad is not None, f"unfrozen param {n1} missing grad"
        n_enc_checked += 1
        if float(p1.grad.abs().max().item()) > 1e-8:
            n_enc_nonzero += 1
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-4), (
            f"Encoder grad mismatch on {n1}: max_diff={(p2.grad - p1.grad).abs().max().item():.3e}"
        )
    assert n_enc_checked > 0
    assert n_enc_nonzero > 0

    # Compare EVERY TasteXfmr parameter gradient
    n_taste_checked = 0
    n_taste_nonzero = 0
    for (n1, p1), (n2, p2) in zip(taste_naive.named_parameters(), taste_gc.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None, f"TasteXfmr grad mismatch (None vs Tensor) on {n1}"
            continue
        assert p2.grad is not None, f"TasteXfmr param {n1} missing grad in GradCache"
        n_taste_checked += 1
        if float(p1.grad.abs().max().item()) > 1e-8:
            n_taste_nonzero += 1
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-4), (
            f"TasteXfmr grad mismatch on {n1}: max_diff={(p2.grad - p1.grad).abs().max().item():.3e}"
        )
    assert n_taste_checked > 0
    assert n_taste_nonzero > 0

    # Verify padded slots (track 0) contribute EXACT 0.0 gradient even when pad track audio changes wildly
    feats_mut = feats_u8.clone()
    feats_mut[0] = 255 - feats_mut[0]
    lo_sc_mut = lo_sc.clone()
    lo_sc_mut[0, :, 0] += 5.0
    aux_mut = aux_fp16.clone()
    aux_mut[0] = -aux_mut[0] + 1.5
    store_mut = InMemoryFrontendStore(feats_mut, aux_mut, lo_sc_mut)

    enc_gc_pad = copy.deepcopy(enc_naive)
    for p in enc_gc_pad.parameters():
        p.grad = None
    taste_gc_pad = copy.deepcopy(taste_naive)
    for p in taste_gc_pad.parameters():
        p.grad = None

    trainer_pad = GradCacheCoTrainer(
        enc_gc_pad, taste_gc_pad, store_mut, gc_cfg, loss_cfg=TasteLossConfig(), device="cpu", use_ema=False
    )
    trainer_pad.step(batch, step_optimizers=False)
    for (n1, p1), (_, p2) in zip(enc_gc.named_parameters(), enc_gc_pad.named_parameters(), strict=True):
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert torch.allclose(p2.grad, p1.grad, atol=1e-7, rtol=0.0), (
                f"Padded slot leaked gradient into {n1}: max_diff={(p2.grad - p1.grad).abs().max().item():.3e}"
            )


def test_gradcache_dropout_rng_restore_exact_parity():
    """When encoder_eval_mode=False with dropout>0, Pass 1 & Pass 3 RNG restore preserves exactness."""
    enc_ref = _build_tiny_encoder_v2(seed=71, n_layers=3, dropout=0.15)
    taste_ref = _build_tiny_taste_model(seed=72, dropout=0.0, cf_dropout_prob=0.0)
    enc_gc = copy.deepcopy(enc_ref)
    taste_gc = copy.deepcopy(taste_ref)

    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=8, n_frames=48, seed=73)
    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=8, seed=74)
    active_fields = resolve_active_audio_fields(taste_ref.cfg, enc_ref)

    configure_gradcache_encoder_unfreezing(enc_ref, unfreeze_blocks=2, strip_untrained_trajectory=True)
    enc_ref.train()
    taste_ref.train()

    # Single-graph forward chunked in identical micro_bs=2 under identical initial RNG seed
    packed = pack_unique_track_batch(
        batch["hist_item_idx"],
        batch["cand_item_idx"],
        u_static=8,
        n_catalog_items=store.n_items,
        hist_mask=batch["hist_mask"],
        cand_valid_mask=batch["cand_valid_mask"],
        pos_mask=batch["pos_mask"],
    )
    u_feats, u_scales, u_aux = store.read_batch(packed.unique_track_ids)
    mb_fwd = EncoderMicroBatchForward(enc_ref, active_fields=active_fields, use_u8=True, use_bf16=False)

    torch.manual_seed(9999)
    chunks: list[list[torch.Tensor]] = [[] for _ in active_fields]
    for mb_i in range(4):
        s = slice(mb_i * 2, (mb_i + 1) * 2)
        outs = mb_fwd(u_feats[s], u_scales[s], u_aux[s])
        for fi, t in enumerate(outs):
            chunks[fi].append(t)
    z_table = tuple(torch.cat(chunks[fi], dim=0) for fi in range(len(active_fields)))
    taste_mod = TasteGradCacheForwardLossModule(taste_ref, TasteXfmrLoss(TasteLossConfig()), active_fields=active_fields)
    eng = batch["hist_engagement"]
    loss_ref = taste_mod(
        packed.hist_local_idx,
        packed.cand_local_idx,
        eng.completion_ratio,
        eng.play_count,
        eng.recency_sec,
        eng.delta_prev_sec,
        eng.session_boundary,
        batch["hist_mask"],
        batch["pos_mask"],
        batch["cand_valid_mask"],
        None,
        batch["skip_cand_mask"],
        *z_table,
    )
    loss_ref.backward()

    gc_cfg = GradCacheCoTrainConfig(
        u_static=8,
        micro_bs=2,
        encoder_unfreeze_blocks=2,
        anchor_weight=0.0,
        use_bf16=False,
        encoder_eval_mode=False,
    )
    trainer = GradCacheCoTrainer(enc_gc, taste_gc, store, gc_cfg, device="cpu", use_ema=False)
    torch.manual_seed(9999)
    m = trainer.step(batch, step_optimizers=False)
    assert m["loss_taste"] == pytest.approx(float(loss_ref.item()), abs=1e-5)

    for (n1, p1), (_, p2) in zip(enc_ref.named_parameters(), enc_gc.named_parameters(), strict=True):
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-4), f"Dropout RNG parity failed on {n1}"


# ---------------------------------------------------------------------------
# 2. Adversarial Mutants (Corrupt G_z, Skip Pass 3, NaN Guard, OOB Indices)
# ---------------------------------------------------------------------------


def test_gradcache_corrupt_gz_skip_pass3_nan_guard_and_oob_mutants():
    """Adversarial mutant checks proving equivalence breaks under corruption and NaN/OOB fail closed."""
    enc_base = _build_tiny_encoder_v2(seed=15, n_layers=4, dropout=0.0)
    taste_base = _build_tiny_taste_model(seed=16, dropout=0.0, cf_dropout_prob=0.0)
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=10, n_frames=48, seed=17)
    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=10, seed=18)

    gc_cfg = GradCacheCoTrainConfig(
        u_static=8,
        micro_bs=2,
        encoder_unfreeze_blocks=2,
        anchor_weight=0.0,
        use_bf16=False,
        encoder_eval_mode=True,
    )

    # Clean reference gradients
    enc_clean = copy.deepcopy(enc_base)
    taste_clean = copy.deepcopy(taste_base)
    tr_clean = GradCacheCoTrainer(enc_clean, taste_clean, store, gc_cfg, device="cpu", use_ema=False)
    tr_clean.step(batch, step_optimizers=False)
    clean_grads = {n: p.grad.clone() for n, p in enc_clean.named_parameters() if p.grad is not None}

    # Mutant A: Corrupt G_z by flipping sign -> MUST fail equivalence!
    enc_corrupt = copy.deepcopy(enc_base)
    taste_corrupt = copy.deepcopy(taste_base)
    tr_corrupt = GradCacheCoTrainer(enc_corrupt, taste_corrupt, store, gc_cfg, device="cpu", use_ema=False)
    tr_corrupt.step(
        batch,
        step_optimizers=False,
        corrupt_gz_hook=lambda gz: {k: -v for k, v in gz.items()},
    )
    max_diff_corrupt = max(
        float((p.grad - clean_grads[n]).abs().max().item())
        for n, p in enc_corrupt.named_parameters()
        if n in clean_grads and p.grad is not None
    )
    assert max_diff_corrupt > 1e-3, "Corrupted G_z mutant failed to break gradient equivalence!"

    # Mutant B: Zero G_z (skipping Pass 3 VJP) -> encoder grads collapse to 0 and break equivalence!
    enc_skip = copy.deepcopy(enc_base)
    taste_skip = copy.deepcopy(taste_base)
    tr_skip = GradCacheCoTrainer(enc_skip, taste_skip, store, gc_cfg, device="cpu", use_ema=False)
    tr_skip.step(
        batch,
        step_optimizers=False,
        corrupt_gz_hook=lambda gz: {k: torch.zeros_like(v) for k, v in gz.items()},
    )
    for n, p in enc_skip.named_parameters():
        if p.grad is not None:
            assert float(p.grad.abs().max().item()) == 0.0
    max_clean_norm = max(float(g.abs().max().item()) for g in clean_grads.values())
    assert max_clean_norm > 1e-4

    # Mutant C: NaN injected into G_z -> GradCacheNaNError BEFORE opt.step(), weights bitwise untouched!
    enc_nan = copy.deepcopy(enc_base)
    taste_nan = copy.deepcopy(taste_base)
    enc_before = {k: v.detach().clone() for k, v in enc_nan.state_dict().items()}
    taste_before = {k: v.detach().clone() for k, v in taste_nan.state_dict().items()}
    tr_nan = GradCacheCoTrainer(enc_nan, taste_nan, store, gc_cfg, device="cpu", use_ema=False)

    def _inject_nan_gz(gz: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = dict(gz)
        k0 = next(iter(out))
        bad = out[k0].clone()
        bad[0] = float("nan")
        out[k0] = bad
        return out

    with pytest.raises(GradCacheNaNError):
        tr_nan.step(batch, step_optimizers=True, corrupt_gz_hook=_inject_nan_gz)

    for k, v in enc_nan.state_dict().items():
        assert torch.equal(v, enc_before[k]), f"Encoder weight {k} mutated despite NaN guard!"
    for k, v in taste_nan.state_dict().items():
        assert torch.equal(v, taste_before[k]), f"TasteXfmr weight {k} mutated despite NaN guard!"
    assert tr_nan.global_step == 0

    # Mutant D: Out-of-bounds track index fails closed immediately
    bad_batch = dict(batch)
    bad_hist = batch["hist_item_idx"].clone()
    bad_hist[0, 0] = 999
    bad_batch["hist_item_idx"] = bad_hist
    with pytest.raises(ValueError, match="out of range"):
        tr_clean.step(bad_batch, step_optimizers=False)


# ---------------------------------------------------------------------------
# 3. Stage-1 Anchor Term & Micro-Batch Invariance
# ---------------------------------------------------------------------------


def test_gradcache_stage1_anchor_exactness_and_microbatch_invariance():
    """Verify Stage-1 anchor is 0 at identity, zero on pad slots, micro_bs-invariant, and matches single-graph."""
    enc_init = _build_tiny_encoder_v2(seed=21, n_layers=4, dropout=0.0)
    ref_enc = copy.deepcopy(enc_init)
    with torch.no_grad():
        for p in ref_enc.parameters():
            if p.ndim >= 2:
                p.add_(torch.randn_like(p) * 0.05)

    taste_init = _build_tiny_taste_model(seed=22, dropout=0.0, cf_dropout_prob=0.0)
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=10, n_frames=48, seed=23)
    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=10, seed=24)
    active_fields = resolve_active_audio_fields(taste_init.cfg, enc_init)

    # Identity anchor == 0.0 & padded slots with garbage contribute exact 0.0
    z_a = {
        "stream_compact": torch.nn.functional.normalize(torch.randn(4, 5, 6, 256), dim=-1),
        "global_acoustic": torch.randn(4, 1536),
        "acoustic_mrl_emb": torch.nn.functional.normalize(torch.randn(4, 256), dim=-1),
        "stem_active": torch.rand(4, 6, 4),
        "dynamics_16": torch.randn(4, 16),
        "trajectory": torch.randn(4, 6),
    }
    z_b = {k: v.clone() for k, v in z_a.items()}
    # Corrupt padded slots [2, 3] wildly
    for k in z_b:
        z_b[k][2:] = z_b[k][2:] + 100.0
    anc_id = stage1_anchor_loss(
        z_a,
        z_b,
        torch.tensor([True, True, False, False]),
        total_valid_count=torch.tensor(2.0),
    )
    assert float(anc_id.item()) == pytest.approx(0.0, abs=1e-6)

    # Reference single-graph with anchor_weight=0.25
    enc_naive = copy.deepcopy(enc_init)
    taste_naive = copy.deepcopy(taste_init)
    configure_gradcache_encoder_unfreezing(enc_naive, unfreeze_blocks=2, strip_untrained_trajectory=True)
    enc_naive.eval()
    taste_naive.train()
    loss_naive_tot = _run_naive_single_graph_backward(
        enc_naive,
        taste_naive,
        TasteXfmrLoss(TasteLossConfig()),
        store,
        batch,
        active_fields=active_fields,
        anchor_weight=0.25,
        ref_audio_encoder=ref_enc,
    )

    # Compare GradCache across micro_bs=2, 4, 8
    for mb in (2, 4, 8):
        enc_m = copy.deepcopy(enc_init)
        taste_m = copy.deepcopy(taste_init)
        cfg_m = GradCacheCoTrainConfig(
            u_static=8,
            micro_bs=mb,
            encoder_unfreeze_blocks=2,
            anchor_weight=0.25,
            use_bf16=False,
            encoder_eval_mode=True,
        )
        tr_m = GradCacheCoTrainer(
            enc_m, taste_m, store, cfg_m, device="cpu", ref_audio_encoder=ref_enc, use_ema=False
        )
        m = tr_m.step(batch, step_optimizers=False)
        assert m["loss_anchor"] > 0.0
        assert m["loss_total"] == pytest.approx(loss_naive_tot, abs=1e-5)
        for (n1, p1), (_, p2) in zip(enc_naive.named_parameters(), enc_m.named_parameters(), strict=True):
            if p1.grad is None:
                assert p2.grad is None
            else:
                assert p2.grad is not None
                assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-4), (
                    f"Anchor micro_bs={mb} grad mismatch on {n1}"
                )


# ---------------------------------------------------------------------------
# 4. Unfrozen-Block Isolation, Layer-Wise LR Decay & Freeze TasteXfmr
# ---------------------------------------------------------------------------


def test_gradcache_unfrozen_block_isolation_layerwise_lr_and_freeze_tastexfmr():
    """Verify Stage-2 trunk exit, bottom block isolation, teacher freeze, LR decay, and freeze_tastexfmr."""
    enc = _build_tiny_encoder_v2(seed=31, n_layers=4, dropout=0.0, with_teacher_heads=True)
    # Simulate a loaded stage2_best.pt checkpoint with frozen Stage-1 trunk + non-zero drop_ratio!
    enc.enter_stage2_frozen_trunk()
    enc.set_drop_ratio(0.45)
    assert enc.stage2_frozen_trunk is True

    report = configure_gradcache_encoder_unfreezing(
        enc,
        unfreeze_blocks=2,
        include_global_heads=True,
        include_acoustic_mrl=True,
        include_cf=True,
        unfreeze_cf_branch=True,
        strip_untrained_trajectory=True,
    )
    assert report["stage2_frozen_trunk"] is False
    assert enc.stage2_frozen_trunk is False
    assert report["drop_ratio"] == 0.0
    assert report["frozen_block_indices"] == [0, 1]
    assert report["unfrozen_block_indices"] == [2, 3]

    # Bottom blocks and stem must be strictly frozen
    for p in enc.stem.parameters():
        assert not p.requires_grad
    for idx in (0, 1):
        for p in enc.layers[idx].parameters():
            assert not p.requires_grad
    for idx in (2, 3):
        assert all(p.requires_grad for p in enc.layers[idx].parameters())
    # Teacher-only heads must stay frozen
    assert enc.teacher_proj is not None
    assert all(not p.requires_grad for p in enc.teacher_proj.parameters())
    assert enc.cf_branch.svd_head is not None
    assert all(not p.requires_grad for p in enc.cf_branch.svd_head.parameters())

    # Verify exact layer-wise LR decay ratios
    groups = build_encoder_layerwise_param_groups(enc, base_lr=1e-4, lr_decay=0.8, weight_decay=0.05)
    depth_to_lr = {g["layer_depth"]: g["lr"] for g in groups}
    assert depth_to_lr[0] == pytest.approx(1e-4, rel=1e-6)  # readout heads
    assert depth_to_lr[1] == pytest.approx(1e-4 * 0.8, rel=1e-6)  # layers[3]
    assert depth_to_lr[2] == pytest.approx(1e-4 * 0.64, rel=1e-6)  # layers[2]

    # Run a full optimizer step with freeze_tastexfmr=True
    taste = _build_tiny_taste_model(seed=32, dropout=0.0, cf_dropout_prob=0.0)
    taste_before = {k: v.detach().clone() for k, v in taste.state_dict().items()}
    enc_blk0_before = {k: v.detach().clone() for k, v in enc.layers[0].state_dict().items()}
    enc_blk3_before = {k: v.detach().clone() for k, v in enc.layers[3].state_dict().items()}

    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=10, n_frames=48, seed=33)
    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=10, seed=34)

    cfg = GradCacheCoTrainConfig(
        u_static=8,
        micro_bs=2,
        encoder_unfreeze_blocks=2,
        encoder_lr=1e-3,
        freeze_tastexfmr=True,
        anchor_weight=0.0,
        use_bf16=False,
    )
    trainer = GradCacheCoTrainer(enc, taste, store, cfg, device="cpu", use_ema=True)
    m = trainer.step(batch, step_optimizers=True)
    assert m["enc_grad_norm"] > 0.0
    assert m["taste_grad_norm"] == 0.0

    # TasteXfmr weights & frozen encoder block 0 MUST be bitwise unchanged
    for k, v in taste.state_dict().items():
        assert torch.equal(v, taste_before[k]), f"Frozen TasteXfmr weight {k} changed!"
    for k, v in enc.layers[0].state_dict().items():
        assert torch.equal(v, enc_blk0_before[k]), f"Frozen encoder layer 0 weight {k} changed!"
    # Unfrozen encoder block 3 MUST have moved
    blk3_moved = any(not torch.equal(v, enc_blk3_before[k]) for k, v in enc.layers[3].state_dict().items())
    assert blk3_moved, "Unfrozen top encoder block 3 failed to update!"


# ---------------------------------------------------------------------------
# 5. Extractor Head Geometry Parity & Overflow Handling
# ---------------------------------------------------------------------------


def test_gradcache_extractor_head_geometry_parity_and_overflow_fallback():
    """Verify EncoderMicroBatchForward matches extract_v2_catalog_embeddings._ExtractStepModule 1:1 and overflow works."""
    enc = _build_tiny_encoder_v2(seed=41, n_layers=3, dropout=0.0, use_trajectory_delta=True)
    # Zero out trajectory_delta output linear so it counts as untrained and gets stripped identically
    with torch.no_grad():
        enc.trajectory_delta[-1].weight.zero_()
        enc.trajectory_delta[-1].bias.zero_()
    assert enc.is_trajectory_delta_untrained()

    enc_ext = copy.deepcopy(enc).eval()
    enc_ext.set_trajectory_delta_enabled(False)

    enc_gc = copy.deepcopy(enc)
    configure_gradcache_encoder_unfreezing(enc_gc, unfreeze_blocks=1, strip_untrained_trajectory=True)
    enc_gc.eval()

    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=10, n_frames=48, seed=42)
    taste = _build_tiny_taste_model(seed=43, dropout=0.0)
    active_fields = resolve_active_audio_fields(taste.cfg, enc_gc)

    ext_mod = _ExtractStepModule(enc_ext, use_u8=True, include_cf=True, use_bf16=False, amp_dev="cpu").eval()
    gc_mod = EncoderMicroBatchForward(enc_gc, active_fields=active_fields, use_u8=True, use_bf16=False, amp_dev="cpu")

    with torch.no_grad():
        ext_outs = ext_mod(feats_u8[:4], lo_sc[:4], aux_fp16[:4])
        gc_outs = gc_mod(feats_u8[:4], lo_sc[:4], aux_fp16[:4])

    ext_map = {
        "stream_compact": ext_outs[0],
        "stem_active": ext_outs[1],
        "dynamics_16": ext_outs[2],
        "trajectory": ext_outs[3],
        "global_acoustic": ext_outs[4],
        "acoustic_mrl_emb": ext_outs[5],
        "cf_emb": ext_outs[6],
    }
    gc_map = dict(zip(active_fields, gc_outs, strict=True))
    for k in active_fields:
        assert torch.allclose(gc_map[k], ext_map[k], atol=1e-6, rtol=1e-6), f"Head geometry mismatch on {k}"

    # Overflow handling: batch has 5 unique tracks, set u_static=4 (micro_bs=2)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=10, seed=44)
    with pytest.raises(ValueError, match="exceeds|u_static"):
        pack_unique_track_batch(
            batch["hist_item_idx"],
            batch["cand_item_idx"],
            u_static=4,
            n_catalog_items=10,
            hist_mask=batch["hist_mask"],
            cand_valid_mask=batch["cand_valid_mask"],
            pos_mask=batch["pos_mask"],
            overflow_policy="error",
        )

    packed_ovf = pack_unique_track_batch(
        batch["hist_item_idx"],
        batch["cand_item_idx"],
        u_static=4,
        n_catalog_items=10,
        hist_mask=batch["hist_mask"],
        cand_valid_mask=batch["cand_valid_mask"],
        pos_mask=batch["pos_mask"],
        overflow_policy="fallback_frozen",
    )
    assert packed_ovf.has_overflow is True
    assert packed_ovf.n_unique_total == 5
    assert packed_ovf.n_unique_cached == 4
    assert packed_ovf.n_overflow_tracks == 1
    # Positive candidate tracks (3 and 4) must be prioritized into the cached subset
    cached_set = set(packed_ovf.unique_track_ids.tolist())
    assert {3, 4}.issubset(cached_set)

    # Full GradCache step with overflow fallback using frozen CatalogAudioStore
    with torch.no_grad():
        all_outs = gc_mod(feats_u8, lo_sc, aux_fp16)
    all_map = dict(zip(active_fields, all_outs, strict=True))
    frozen_cat = CatalogAudioStore(**all_map)

    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    ovf_cfg = GradCacheCoTrainConfig(
        u_static=4,
        micro_bs=2,
        encoder_unfreeze_blocks=1,
        anchor_weight=0.0,
        use_bf16=False,
        overflow_policy="fallback_frozen",
    )
    tr_ovf = GradCacheCoTrainer(
        enc_gc, taste, store, ovf_cfg, device="cpu", frozen_catalog_store=frozen_cat, use_ema=False
    )
    m_ovf = tr_ovf.step(batch, step_optimizers=True)
    assert m_ovf["has_overflow"] is True
    assert m_ovf["n_overflow_tracks"] == 1
    assert tr_ovf.n_overflow_steps == 1
    assert np.isfinite(m_ovf["loss_taste"])
    assert m_ovf["enc_grad_norm"] > 0.0


# ---------------------------------------------------------------------------
# 6. Zero Dynamo Graph Breaks & TPU Compile Selection
# ---------------------------------------------------------------------------


def test_gradcache_zero_dynamo_graph_breaks_and_tpu_compile_selection(monkeypatch: pytest.MonkeyPatch):
    """Verify 0 Dynamo graph breaks on BOTH micro-batch encoder forward and TasteXfmr forward."""
    enc = _build_tiny_encoder_v2(seed=51, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=52, dropout=0.0, cf_dropout_prob=0.0)
    active_fields = resolve_active_audio_fields(taste.cfg, enc)

    enc_mb = EncoderMicroBatchForward(enc, active_fields=active_fields, use_u8=True, use_bf16=False, amp_dev="cpu")
    taste_mod = TasteGradCacheForwardLossModule(taste, TasteXfmrLoss(TasteLossConfig()), active_fields=active_fields)

    # 1. Verify backend='tpu' selected automatically for device.type == 'tpu'
    compile_calls: list[dict] = []

    def _fake_compile(mod, **kwargs):
        compile_calls.append(kwargs)
        return mod

    import eigenrhythm.taste_xfmr.gradcache_cotrain as gc_mod_ns

    monkeypatch.setattr(torch, "compile", _fake_compile)
    monkeypatch.setattr(gc_mod_ns, "is_tpu_device", lambda d: getattr(d, "type", "") == "tpu")
    monkeypatch.setattr(gc_mod_ns, "is_xla_device", lambda d: getattr(d, "type", "") == "xla")
    fake_tpu = SimpleNamespace(type="tpu")
    _maybe_compile_encoder_mb(
        enc_mb,
        enable_compile=True,
        compile_mode="default",
        compile_backend=None,
        device=fake_tpu,  # type: ignore[arg-type]
    )
    assert len(compile_calls) == 1
    assert compile_calls[0]["backend"] == "tpu"
    assert compile_calls[0]["dynamic"] is False
    monkeypatch.undo()

    # 2. 0 Dynamo graph breaks on EncoderMicroBatchForward
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=8, n_frames=48, seed=53)
    torch._dynamo.reset()
    exp_enc = torch._dynamo.explain(enc_mb)(feats_u8[:2], lo_sc[:2], aux_fp16[:2])
    assert exp_enc.graph_break_count == 0, f"EncoderMicroBatchForward Dynamo breaks: {exp_enc.break_reasons}"

    # 3. 0 Dynamo graph breaks on TasteGradCacheForwardLossModule
    with torch.no_grad():
        z_table = enc_mb(feats_u8, lo_sc, aux_fp16)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=8, seed=54)
    packed = pack_unique_track_batch(
        batch["hist_item_idx"],
        batch["cand_item_idx"],
        u_static=8,
        n_catalog_items=8,
        hist_mask=batch["hist_mask"],
        cand_valid_mask=batch["cand_valid_mask"],
        pos_mask=batch["pos_mask"],
    )
    eng = batch["hist_engagement"]
    torch._dynamo.reset()
    exp_taste = torch._dynamo.explain(taste_mod)(
        packed.hist_local_idx,
        packed.cand_local_idx,
        eng.completion_ratio,
        eng.play_count,
        eng.recency_sec,
        eng.delta_prev_sec,
        eng.session_boundary,
        batch["hist_mask"],
        batch["pos_mask"],
        batch["cand_valid_mask"],
        None,
        batch["skip_cand_mask"],
        *z_table,
    )
    assert exp_taste.graph_break_count == 0, f"TasteGradCacheForwardLossModule Dynamo breaks: {exp_taste.break_reasons}"

    # 4. Verify ZERO `.item()` sync calls occur inside Pass 1 and Pass 3 micro-batch forward/backward
    item_calls_inside_mb = 0
    in_mb = False
    orig_item = torch.Tensor.item

    def _counted_item(self_t: torch.Tensor):
        nonlocal item_calls_inside_mb
        if in_mb:
            item_calls_inside_mb += 1
        return orig_item(self_t)

    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    gc_cfg = GradCacheCoTrainConfig(
        u_static=8, micro_bs=2, encoder_unfreeze_blocks=2, anchor_weight=0.0, use_bf16=False
    )
    trainer = GradCacheCoTrainer(enc, taste, store, gc_cfg, device="cpu", use_ema=False)
    orig_mb_mod = trainer.encoder_mb_mod

    def _wrapped_mb(*a, **kw):
        nonlocal in_mb
        in_mb = True
        try:
            return orig_mb_mod(*a, **kw)
        finally:
            in_mb = False

    trainer.encoder_mb_mod = _wrapped_mb  # type: ignore[assignment]
    monkeypatch.setattr(torch.Tensor, "item", _counted_item)
    try:
        trainer.step(batch, step_optimizers=True)
    finally:
        monkeypatch.undo()
    assert item_calls_inside_mb == 0, f"Detected {item_calls_inside_mb} .item() sync calls inside micro-batch loop!"


# ---------------------------------------------------------------------------
# 7. Checkpoint Schema Parity & Zero Catalog Buffer Leakage
# ---------------------------------------------------------------------------


def test_gradcache_checkpoint_schema_parity_and_zero_catalog_leakage(tmp_path: Path):
    """Verify v2.3 encoder & clean TasteXfmr checkpoints reload identically with zero catalog leakage."""
    enc = _build_tiny_encoder_v2(seed=61, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=62, dropout=0.0)
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=8, n_frames=48, seed=63)
    store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)
    batch = _make_index_taste_batch(batch_size=2, hist_len=4, n_candidates=4, n_tracks=8, seed=64)

    cfg = GradCacheCoTrainConfig(u_static=8, micro_bs=2, encoder_unfreeze_blocks=2, anchor_weight=0.0, use_bf16=False)
    trainer = GradCacheCoTrainer(enc, taste, store, cfg, device="cpu", use_ema=True)
    trainer.step(batch, step_optimizers=True)

    enc_p, taste_p = save_cotrain_checkpoints(
        tmp_path,
        audio_encoder=trainer.audio_encoder,
        taste_model=trainer.taste_model,
        enc_optimizer=trainer.enc_optimizer,
        taste_optimizer=trainer.taste_optimizer,
        enc_scheduler=trainer.enc_scheduler,
        taste_scheduler=trainer.taste_scheduler,
        enc_ema=trainer.enc_ema,
        taste_ema=trainer.taste_ema,
        step=1,
        tag="best",
    )
    assert enc_p.name == "encoder_cotrain_best.pt"
    assert taste_p.name == "tastexfmr_cotrain_best.pt"

    # Reload encoder_cotrain_best.pt in v2.3 format
    raw_enc_ckpt = torch.load(enc_p, map_location="cpu", weights_only=False)
    assert raw_enc_ckpt["schema_version"] == "encoder_v2_ckpt_v1"
    loaded_enc_ckpt = load_v2_checkpoint(enc_p, model=None, use_ema=False, restore_rng=False, map_location="cpu")
    assert loaded_enc_ckpt["stage"] == "cotrain_gradcache"
    reloaded_enc = loaded_enc_ckpt["model"]
    for k, v in trainer.audio_encoder.state_dict().items():
        assert torch.allclose(reloaded_enc.state_dict()[k], v, atol=1e-6)

    # Reload tastexfmr_cotrain_best.pt and verify zero catalog buffer leakage
    raw_taste_ckpt = torch.load(taste_p, map_location="cpu", weights_only=False)
    assert raw_taste_ckpt["schema_version"] == "taste_xfmr_ckpt_v1"
    assert not any("_cat_" in k for k in raw_taste_ckpt["model_state"].keys())
    assert not any("_cat_" in k for k in (raw_taste_ckpt.get("ema_state") or {}).get("shadow", {}).keys())

    reloaded_taste = UserTasteTransformer(TasteXfmrConfig(**raw_taste_ckpt["model_cfg"]))
    load_taste_checkpoint(taste_p, model=reloaded_taste, restore_rng=False, map_location="cpu")
    for k, v in trainer.taste_model.state_dict().items():
        assert torch.allclose(reloaded_taste.state_dict()[k], v, atol=1e-6)

    # Mutant: attach a fake persistent catalog buffer onto taste_model -> MUST fail closed!
    taste_bad = copy.deepcopy(trainer.taste_model)
    taste_bad.register_buffer("_cat_stream_compact", torch.zeros(2, 5, 6, 256), persistent=True)
    with pytest.raises(RuntimeError, match="leaked catalog buffers"):
        save_cotrain_checkpoints(
            tmp_path / "bad",
            audio_encoder=trainer.audio_encoder,
            taste_model=taste_bad,
            step=1,
        )


# ---------------------------------------------------------------------------
# 8. CLI `--help`, `--preflight-only`, and 2-Step CPU Smoke Run
# ---------------------------------------------------------------------------


def test_gradcache_cli_help_preflight_and_2step_cpu_smoke(tmp_path: Path):
    """Verify CLI --help, --preflight-only, and full 2-step CPU smoke with feats_u8 + taste_shards."""
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "train_gradcache_cotrain.py"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )

    # 1. CLI --help
    res_help = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    for flag in (
        "--frontend-cache-dir",
        "--shard-dir",
        "--encoder-ckpt",
        "--tastexfmr-ckpt",
        "--u-static",
        "--micro-bs",
        "--encoder-unfreeze-blocks",
        "--encoder-lr-decay",
        "--freeze-tastexfmr",
        "--anchor-weight",
        "--preflight-only",
    ):
        assert flag in res_help.stdout

    # 2. Stage tiny DiskFrontendMmapCache (feats_u8), Catalog embeddings, packed taste_shards, and ckpts
    n_tracks = 12
    keys = [f"trk_{i:04d}" for i in range(n_tracks)]
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=n_tracks, n_frames=48, seed=81)
    fe_dir = _write_disk_frontend_u8_cache(tmp_path / "s1_frontend_mmap", keys, feats_u8, lo_sc, aux_fp16)

    enc = _build_tiny_encoder_v2(seed=82, n_layers=3, dropout=0.0)
    enc.enter_stage2_frozen_trunk()
    enc_ckpt = save_v2_checkpoint(
        tmp_path / "stage2_best.pt",
        model=enc,
        ema=UnwrappedModelEMA(enc, decay=0.99),
        step=50,
        stage="stage2",
    )

    taste = _build_tiny_taste_model(seed=83, dropout=0.0, cf_dropout_prob=0.0)
    taste_opt = torch.optim.AdamW(taste.parameters(), lr=1e-4)
    taste_ckpt = save_taste_checkpoint(
        tmp_path / "sft_best.pt",
        model=taste,
        optimizer=taste_opt,
        ema=TasteModelEMA(taste, decay=0.99),
        step=100,
    )

    # Extract frozen catalog embeddings via canonical extractor (also tests full integration!)
    cat_emb_dir = tmp_path / "catalog_embs"
    extract_catalog_embeddings(
        [fe_dir],
        cat_emb_dir,
        ckpt_path=enc_ckpt,
        device="cpu",
        batch_size=4,
        use_bf16=False,
        use_compile=False,
        storage_format="npy_dir",
        log_every_batches=0,
    )

    # Pack synthetic zero-leakage taste_shards (8 users split train/val)
    records: list[UserSequenceRecord] = []
    for u in range(8):
        base_ts = 1_700_000_000.0 + u * 10_000.0
        evs: list[InteractionEvent] = []
        for step_t in range(8):
            tid_idx = (u + step_t) % n_tracks
            evs.append(
                InteractionEvent(
                    item_idx=tid_idx,
                    play_count=1.0,
                    timestamp=base_ts + step_t * 240.0,
                    completion_ratio=0.15 if step_t == 1 else 0.92,
                    artist_id=tid_idx + 1,
                    artist=f"artist_{tid_idx}",
                    title=f"title_{tid_idx}",
                    track_id=keys[tid_idx],
                    stem=keys[tid_idx],
                )
            )
        records.append(
            UserSequenceRecord(
                user_key=f"user_{u:03d}",
                source_name="smoke",
                catalog="wave34_100k",
                events=evs,
                has_real_timestamps=True,
            )
        )
    shard_dir = tmp_path / "taste_shards"
    pack_user_sequences(
        records,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(
            min_history_len=4,
            max_history_len=16,
            n_targets=2,
            val_user_frac=0.25,
            test_user_frac=0.0,
            shard_size_users=32,
            n_catalog_items=n_tracks,
        ),
    )

    # Verify AlignedFrontendStore alignment & bounds directly
    with AlignedFrontendStore([fe_dir], ordered_track_ids=keys) as aligned:
        assert aligned.n_items == n_tracks
        f_b, s_b, a_b = aligned.read_batch(torch.tensor([0, 3, 7]))
        assert torch.equal(f_b, feats_u8[[0, 3, 7]])
        assert torch.allclose(s_b, lo_sc[[0, 3, 7]])
        assert torch.equal(a_b, aux_fp16[[0, 3, 7]])

    # 3. Run --preflight-only
    out_dir = tmp_path / "cotrain_out"
    base_cmd = [
        sys.executable,
        str(script_path),
        "--frontend-cache-dir",
        str(fe_dir),
        "--shard-dir",
        str(shard_dir),
        "--catalog-audio-path",
        str(cat_emb_dir),
        "--encoder-ckpt",
        str(enc_ckpt),
        "--tastexfmr-ckpt",
        str(taste_ckpt),
        "--output-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--no-bf16",
        "--no-compile",
        "--u-static",
        "12",
        "--micro-bs",
        "4",
        "--batch-size",
        "2",
        "--hist-len",
        "4",
        "--n-candidates",
        "4",
        "--encoder-unfreeze-blocks",
        "2",
        "--anchor-weight",
        "0.05",
        "--log-every",
        "1",
    ]
    res_pre = subprocess.run(
        [*base_cmd, "--preflight-only"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    pre_json = json.loads(res_pre.stdout)
    assert pre_json["mode"] == "preflight_only"
    assert pre_json["status"] == "PASS"
    assert pre_json["unfreeze_report"]["stage2_frozen_trunk"] is False
    assert pre_json["preflight_step"]["enc_grad_norm"] > 0.0

    # 4. Run full 2-step CPU smoke run
    res_train = subprocess.run(
        [*base_cmd, "--steps", "2", "--warmup-steps", "1"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    train_json = json.loads(res_train.stdout)
    assert train_json["mode"] == "train"
    assert train_json["status"] == "PASS"
    assert train_json["steps_completed"] == 2
    assert (out_dir / "encoder_cotrain_best.pt").is_file()
    assert (out_dir / "tastexfmr_cotrain_best.pt").is_file()
    assert (out_dir / "cotrain_summary.json").is_file()

    # Reload saved checkpoints cleanly
    enc_reloaded = load_v2_checkpoint(
        out_dir / "encoder_cotrain_best.pt", model=None, use_ema=True, restore_rng=False, map_location="cpu"
    )
    assert enc_reloaded["stage"] == "cotrain_gradcache"
    raw_t = torch.load(out_dir / "tastexfmr_cotrain_best.pt", map_location="cpu", weights_only=False)
    assert not any("_cat_" in k for k in raw_t["model_state"].keys())
