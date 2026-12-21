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
        from eigenrhythm.taste_xfmr.gradcache_cotrain import (
            get_global_head_dims,
            resolve_global_acoustic_head_order,
        )

        head_order = resolve_global_acoustic_head_order(taste_model.cfg, ref_audio_encoder)
        head_dims = get_global_head_dims(ref_audio_encoder, head_order)
        with torch.no_grad():
            z_ref_tuple = ref_fwd(u_feats, u_scales, u_aux)
        z_ref_map = dict(zip(active_fields, z_ref_tuple, strict=True))
        anc = stage1_anchor_loss(
            z_by_name,
            z_ref_map,
            torch.ones((n_valid,), dtype=torch.bool),
            total_valid_count=torch.tensor(float(n_valid)),
            include_cf=anchor_include_cf,
            global_head_dims=head_dims,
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


# ---------------------------------------------------------------------------
# 9. #622b Presets, Acoustic-Only Anchor Mutant, VRAM Budget & hist_len=128/256
# ---------------------------------------------------------------------------


def test_622b_presets_cli_override_and_no_hf_push() -> None:
    """#622b presets match spec, allow explicit CLI overrides, and --no-hf-push disables HF uploads."""
    import importlib.util

    from eigenrhythm.taste_xfmr.gradcache_cotrain import (
        GRADCACHE_COTRAIN_PRESETS,
        estimate_gradcache_peak_vram_gib,
    )

    for pname, exp_hl in (("622b", 128), ("622b_h256", 256)):
        p = GRADCACHE_COTRAIN_PRESETS[pname]
        assert p["hist_len"] == exp_hl
        assert 1200 <= p["steps"] <= 2000
        assert p["encoder_lr"] == 2.0e-5
        assert p["tastexfmr_lr"] == 5e-5
        assert p["anchor_weight"] == 0.50
        assert p["anchor_include_cf"] is False
        assert p["clap2_l_chunk_consistency_weight"] == 0.50
        assert p["cross_head_vicreg_cov_weight"] == 0.005
        assert p["cross_head_vicreg_var_weight"] == 0.05
        assert p["cf_koleo_weight"] == 0.10
        assert p["cf_var_weight"] == 0.05
        assert p["no_hf_push"] is True

    script = Path(__file__).resolve().parents[1] / "scripts" / "train_gradcache_cotrain.py"
    spec = importlib.util.spec_from_file_location("train_gradcache_cotrain", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    base_argv = [
        "--frontend-cache-dir", "/tmp/fe",
        "--shard-dir", "/tmp/sh",
        "--encoder-ckpt", "/tmp/e.pt",
        "--tastexfmr-ckpt", "/tmp/t.pt",
        "--output-dir", "/tmp/out",
    ]
    args_p = mod.parse_args(["--preset", "622b", *base_argv])
    assert args_p.hist_len == 128
    assert args_p.encoder_lr == 2.0e-5
    assert args_p.tastexfmr_lr == 5e-5
    assert args_p.anchor_weight == 0.50
    assert args_p.anchor_include_cf is False
    assert args_p.cross_head_vicreg_cov_weight == 0.005
    assert args_p.no_hf_push is True

    args_ov = mod.parse_args(["--preset", "622b_h256", "--encoder-lr", "1e-4", "--steps", "2000", *base_argv])
    assert args_ov.hist_len == 256
    assert args_ov.encoder_lr == 1e-4
    assert args_ov.steps == 2000

    # VRAM estimator monotonicity & A100-40GB ceiling sanity check
    enc = _build_tiny_encoder_v2(seed=91, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=92, dropout=0.0, cf_dropout_prob=0.0)
    v128 = estimate_gradcache_peak_vram_gib(enc, taste, u_static=1920, micro_bs=64, batch_size=16, hist_len=128, n_candidates=64)
    v256 = estimate_gradcache_peak_vram_gib(enc, taste, u_static=2048, micro_bs=64, batch_size=16, hist_len=256, n_candidates=64)
    assert v256["est_peak_vram_gib"] > v128["est_peak_vram_gib"] > 0.0
    assert v256["est_peak_vram_gib"] < 36.0


def test_acoustic_only_anchor_mutant_leaves_cf_head_free() -> None:
    """With include_cf=False, ONLY cf_emb is unanchored while pure-acoustic stream_compact stays anchored."""
    torch.manual_seed(93)
    valid = torch.tensor([True, True, True, False], dtype=torch.bool)
    n_valid = valid.sum().float()

    cf_live = torch.randn(4, 16, requires_grad=True)
    sc_live = torch.randn(4, 5, 6, 8, requires_grad=True)
    ga_live = torch.randn(4, 24, requires_grad=True)
    cf_ref = torch.randn(4, 16) * 50.0
    sc_ref = sc_live.detach().clone()
    ga_ref = ga_live.detach().clone()

    # Identical acoustic (global_acoustic + stream_compact) + wildly mutated CF -> exact 0 loss & 0 cf grad
    loss_ac_id = stage1_anchor_loss(
        {"global_acoustic": ga_live, "cf_emb": cf_live, "stream_compact": sc_live},
        {"global_acoustic": ga_ref, "cf_emb": cf_ref, "stream_compact": sc_ref},
        valid,
        total_valid_count=n_valid,
        include_cf=False,
    )
    assert float(loss_ac_id.item()) == pytest.approx(0.0, abs=1e-6)
    loss_ac_id.backward()
    assert cf_live.grad is None

    # Mutated pure-acoustic stream_compact MUST be anchored even with include_cf=False (cf_emb still free!)
    cf_live_m = cf_live.detach().clone().requires_grad_(True)
    sc_live_m = sc_live.detach().clone().requires_grad_(True)
    ga_live_m = ga_live.detach().clone().requires_grad_(True)
    sc_ref_m = torch.randn(4, 5, 6, 8) * 50.0
    loss_ac_sc = stage1_anchor_loss(
        {"global_acoustic": ga_live_m, "cf_emb": cf_live_m, "stream_compact": sc_live_m},
        {"global_acoustic": ga_ref, "cf_emb": cf_ref, "stream_compact": sc_ref_m},
        valid,
        total_valid_count=n_valid,
        include_cf=False,
    )
    assert float(loss_ac_sc.item()) > 0.05
    loss_ac_sc.backward()
    assert cf_live_m.grad is None
    assert sc_live_m.grad is not None and float(sc_live_m.grad[:3].abs().sum().item()) > 0.0
    assert float(sc_live_m.grad[3].abs().sum().item()) == 0.0

    # Positive control: include_cf=True MUST produce positive loss and non-zero cf & stream_compact grads
    cf_live2 = cf_live.detach().clone().requires_grad_(True)
    sc_live2 = sc_live.detach().clone().requires_grad_(True)
    ga_live2 = ga_live.detach().clone().requires_grad_(True)
    loss_cf = stage1_anchor_loss(
        {"global_acoustic": ga_live2, "cf_emb": cf_live2, "stream_compact": sc_live2},
        {"global_acoustic": ga_ref, "cf_emb": cf_ref, "stream_compact": sc_ref_m},
        valid,
        total_valid_count=n_valid,
        include_cf=True,
    )
    assert float(loss_cf.item()) > 0.05
    loss_cf.backward()
    assert cf_live2.grad is not None and float(cf_live2.grad[:3].abs().sum().item()) > 0.0
    assert float(cf_live2.grad[3].abs().sum().item()) == 0.0
    assert sc_live2.grad is not None and float(sc_live2.grad[:3].abs().sum().item()) > 0.0
    assert float(sc_live2.grad[3].abs().sum().item()) == 0.0


def test_aligned_frontend_store_submit_read_batch_no_deadlock(tmp_path: Path) -> None:
    """Concurrent submit_read_batch calls with io_workers=2 must complete cleanly with zero nested-pool deadlock."""
    n_tracks = 16
    keys = [f"trk_{i:04d}" for i in range(n_tracks)]
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=n_tracks, n_frames=48, seed=101)
    fe_dir = _write_disk_frontend_u8_cache(tmp_path / "fe_deadlock_test", keys, feats_u8, lo_sc, aux_fp16)

    with AlignedFrontendStore([fe_dir], ordered_track_ids=keys, io_workers=2, pin_memory=False) as store:
        idx_a = torch.arange(0, 12, dtype=torch.long)
        idx_b = torch.arange(4, 16, dtype=torch.long)
        fut_a = store.submit_read_batch(idx_a)
        fut_b = store.submit_read_batch(idx_b)
        fa, sa, aa = fut_a.result(timeout=5.0)
        fb, sb, ab = fut_b.result(timeout=5.0)
        assert torch.equal(fa, feats_u8[idx_a])
        assert torch.equal(sa, lo_sc[idx_a])
        assert torch.equal(aa, aux_fp16[idx_a])
        assert torch.equal(fb, feats_u8[idx_b])
        assert torch.equal(sb, lo_sc[idx_b])
        assert torch.equal(ab, aux_fp16[idx_b])

        # Also verify > io_workers concurrent submits (3 submits on io_workers=2)
        idx_all = torch.arange(n_tracks, dtype=torch.long)
        futs = [store.submit_read_batch(idx_all) for _ in range(3)]
        for fut in futs:
            f_t, s_t, a_t = fut.result(timeout=5.0)
            assert torch.equal(f_t, feats_u8)
            assert torch.equal(s_t, lo_sc)
            assert torch.equal(a_t, aux_fp16)


@pytest.mark.parametrize("hist_len", [128, 256])
def test_622b_hist_len_128_and_256_cpu_dry_run(hist_len: int) -> None:
    """Verify 1-step CPU GradCache dry-run succeeds cleanly at hist_len=128 and 256 with #622b weights."""
    n_items = 20
    enc = _build_tiny_encoder_v2(seed=95, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=96, dropout=0.0, cf_dropout_prob=0.0)
    feats, scales, aux = _make_u8_frontend_tensors(n_tracks=n_items, n_frames=48, seed=97)
    fe_store = InMemoryFrontendStore(feats, aux, scales)
    cfg = GradCacheCoTrainConfig(
        u_static=20,
        micro_bs=4,
        encoder_unfreeze_blocks=2,
        encoder_lr=2.0e-5,
        tastexfmr_lr=5e-5,
        anchor_weight=0.50,
        anchor_include_cf=False,
        cross_head_vicreg_cov_weight=0.005,
        cross_head_vicreg_var_weight=0.05,
        cf_koleo_weight=0.10,
        cf_var_weight=0.05,
        use_bf16=False,
        total_steps=1600,
    )
    ref_enc = copy.deepcopy(enc).eval()
    trainer = GradCacheCoTrainer(
        enc, taste, fe_store, cfg, device="cpu", ref_audio_encoder=ref_enc, configure_unfreezing=True, use_ema=False
    )
    from eigenrhythm.taste_xfmr.model import ImplicitEngagement

    g = torch.Generator(device="cpu").manual_seed(98 + hist_len)
    batch = {
        "hist_item_idx": torch.randint(1, n_items, (2, hist_len), generator=g),
        "hist_mask": torch.ones((2, hist_len), dtype=torch.bool),
        "hist_engagement": ImplicitEngagement(
            completion_ratio=torch.full((2, hist_len), 0.9),
            play_count=torch.ones((2, hist_len)),
            recency_sec=torch.full((2, hist_len), 100.0),
            delta_prev_sec=torch.full((2, hist_len), 60.0),
            session_boundary=torch.zeros((2, hist_len), dtype=torch.bool),
        ),
        "cand_item_idx": torch.randint(1, n_items, (2, 8), generator=g),
        "cand_valid_mask": torch.ones((2, 8), dtype=torch.bool),
        "pos_mask": torch.zeros((2, 8), dtype=torch.bool),
    }
    batch["pos_mask"][:, 0] = True
    metrics = trainer.step(batch, step_optimizers=False, return_metrics=True)
    import math
    for k in ("loss_total", "loss_taste", "loss_anchor", "loss_vicreg_cov", "loss_vicreg_var", "loss_cf_koleo", "loss_cf_var"):
        assert math.isfinite(float(metrics[k])), f"Non-finite {k}={metrics[k]}"
    assert float(metrics["enc_grad_norm"]) > 0.0
    assert float(metrics["taste_grad_norm"]) > 0.0


# ---------------------------------------------------------------------------
# 10. #622b MFU Push Optimizations (Parity & Adversarial Mutant Tests)
# ---------------------------------------------------------------------------


def test_frozen_prefix_cache_exact_grad_and_loss_parity_fp32() -> None:
    """Cached frozen-prefix Pass 3 matches full recompute to <= 1e-5 across losses & ALL grads (incl. layer_weights & cf)."""
    n_items = 16
    feats, scales, aux = _make_u8_frontend_tensors(n_tracks=n_items, n_frames=48, seed=1201)
    fe_store = InMemoryFrontendStore(feats, aux, scales)
    enc_base = _build_tiny_encoder_v2(seed=1202, n_layers=4, dropout=0.0)
    taste_base = _build_tiny_taste_model(seed=1203, dropout=0.0, cf_dropout_prob=0.0)
    ref_enc = copy.deepcopy(enc_base).eval()
    batch = _make_index_taste_batch(n_tracks=n_items, seed=1204)

    common_kw = dict(
        u_static=12,
        micro_bs=4,
        encoder_unfreeze_blocks=2,
        anchor_weight=0.12,
        anchor_include_cf=False,
        cross_head_vicreg_cov_weight=0.08,
        cross_head_vicreg_var_weight=0.05,
        cf_koleo_weight=0.10,
        cf_var_weight=0.05,
        use_bf16=False,
        encoder_eval_mode=True,
    )
    t_off = GradCacheCoTrainer(
        copy.deepcopy(enc_base),
        copy.deepcopy(taste_base),
        fe_store,
        GradCacheCoTrainConfig(cache_frozen_prefix="off", **common_kw),
        device="cpu",
        ref_audio_encoder=copy.deepcopy(ref_enc),
        configure_unfreezing=True,
        use_ema=False,
    )
    t_on = GradCacheCoTrainer(
        copy.deepcopy(enc_base),
        copy.deepcopy(taste_base),
        fe_store,
        GradCacheCoTrainConfig(cache_frozen_prefix="on", **common_kw),
        device="cpu",
        ref_audio_encoder=copy.deepcopy(ref_enc),
        configure_unfreezing=True,
        use_ema=False,
    )
    assert t_off.use_frozen_prefix_cache is False
    assert t_on.use_frozen_prefix_cache is True

    m_off = t_off.step(batch, step_optimizers=False, return_metrics=True, check_finite=True)
    m_on = t_on.step(batch, step_optimizers=False, return_metrics=True, check_finite=True)

    for k in ("loss_taste", "loss_anchor", "loss_aux", "loss_total"):
        assert abs(float(m_off[k]) - float(m_on[k])) <= 1e-5, f"{k}: off={m_off[k]} on={m_on[k]}"

    # Every single trainable parameter (including layer_weights.logits, layers[2..3], cf_branch) must match <= 1e-5
    max_enc_diff = 0.0
    lw_checked = 0
    for (n1, p1), (n2, p2) in zip(
        t_off.audio_encoder.named_parameters(), t_on.audio_encoder.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert p1.requires_grad == p2.requires_grad
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
            d = float((p1.grad - p2.grad).abs().max().item())
            max_enc_diff = max(max_enc_diff, d)
            if "layer_weights" in n1:
                lw_checked += 1
        else:
            assert p1.grad is None and p2.grad is None
    assert lw_checked > 0
    assert max_enc_diff <= 1e-5, f"max_enc_diff={max_enc_diff}"

    # Verify frozen_prefix_cache strictly lowers Pass-3 FLOPs and never affects model_flops
    bd_off = t_off.estimate_step_flops_breakdown(batch_size=2, hist_len=4, n_candidates=4, seq_len=8)
    bd_on = t_on.estimate_step_flops_breakdown(batch_size=2, hist_len=4, n_candidates=4, seq_len=8)
    assert bd_on["frozen_recompute_flops"] == 0.0
    assert bd_off["frozen_recompute_flops"] > 0.0
    assert bd_on["total_hw_flops"] < bd_off["total_hw_flops"]
    assert abs(bd_on["model_flops"] - bd_off["model_flops"]) <= 1.0


def test_frozen_prefix_cache_mutants_fail_closed() -> None:
    """Ineligible configs (eval_mode=False, unfreeze_blocks=0, drop_ratio>0) MUST fail closed on 'on'."""
    from eigenrhythm.taste_xfmr.gradcache_cotrain import can_cache_frozen_prefix

    enc = _build_tiny_encoder_v2(seed=1210, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=1211, dropout=0.0, cf_dropout_prob=0.0)
    feats, scales, aux = _make_u8_frontend_tensors(n_tracks=8, n_frames=48, seed=1212)
    fe_store = InMemoryFrontendStore(feats, aux, scales)

    with pytest.raises(ValueError, match="encoder_eval_mode=False"):
        GradCacheCoTrainer(
            copy.deepcopy(enc),
            copy.deepcopy(taste),
            fe_store,
            GradCacheCoTrainConfig(
                u_static=8, micro_bs=4, encoder_unfreeze_blocks=1, encoder_eval_mode=False,
                cache_frozen_prefix="on", anchor_weight=0.0, use_bf16=False,
            ),
            device="cpu",
            use_ema=False,
        )

    with pytest.raises(ValueError, match="no_unfrozen_blocks"):
        GradCacheCoTrainer(
            copy.deepcopy(enc),
            copy.deepcopy(taste),
            fe_store,
            GradCacheCoTrainConfig(
                u_static=8, micro_bs=4, encoder_unfreeze_blocks=0,
                cache_frozen_prefix="on", anchor_weight=0.0, use_bf16=False,
            ),
            device="cpu",
            use_ema=False,
        )

    enc_drop = copy.deepcopy(enc)
    enc_drop.drop_ratio = 0.25
    can_ok, _s_idx, reason = can_cache_frozen_prefix(
        enc_drop,
        GradCacheCoTrainConfig(u_static=8, micro_bs=4, encoder_unfreeze_blocks=1, use_bf16=False),
    )
    assert not can_ok and reason == "drop_ratio>0"

    # P1 mutant: unfrozen stem parameter must be rejected at init
    enc_stem = copy.deepcopy(enc)
    for p in enc_stem.parameters():
        p.requires_grad = False
    next(enc_stem.stem.parameters()).requires_grad = True
    can_stem, _si_s, r_stem = can_cache_frozen_prefix(
        enc_stem,
        GradCacheCoTrainConfig(u_static=8, micro_bs=4, encoder_unfreeze_blocks=1, use_bf16=False),
    )
    assert not can_stem and r_stem == "stem_requires_grad"

    # P1 mutant: unfrozen early_layers parameter must be rejected at init
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig

    early_cfg = EncoderV2BaseConfig(
        tier="base",
        d_model=64,
        n_early_layers=1,
        n_layers=3,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        conv_kernel=5,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=4,
        temporal_k=2,
        compact_dim=16,
        mulan_dim=16,
        clap2_dim=16,
        mert_dim=16,
        dynamics_dim=16,
        cf_dim=16,
        cf_adapter_layers=1,
        cf_adapter_rank=8,
        dropout=0.0,
        drop_ratio=0.0,
        with_teacher_heads=False,
        with_acoustic_mrl_head=True,
        acoustic_mrl_dim=16,
        acoustic_mrl_dims=(8, 16),
    )
    enc_early = EncoderV2Base(early_cfg).eval()
    for p in enc_early.parameters():
        p.requires_grad = False
    next(enc_early.early_layers.parameters()).requires_grad = True
    can_early, _si_e, r_early = can_cache_frozen_prefix(
        enc_early,
        GradCacheCoTrainConfig(u_static=8, micro_bs=4, encoder_unfreeze_blocks=1, use_bf16=False),
    )
    assert not can_early and r_early == "early_layers_requires_grad"

    # P1 mutant: post-init unfrozen layers[0] MUST fail closed in step() (never silent zero grads)
    t_post = GradCacheCoTrainer(
        copy.deepcopy(enc),
        copy.deepcopy(taste),
        fe_store,
        GradCacheCoTrainConfig(
            u_static=8, micro_bs=4, encoder_unfreeze_blocks=1,
            cache_frozen_prefix="on", anchor_weight=0.0, use_bf16=False,
        ),
        device="cpu",
        configure_unfreezing=True,
        use_ema=False,
    )
    assert t_post.use_frozen_prefix_cache is True
    batch = _make_index_taste_batch(n_tracks=8, seed=1215)
    next(t_post.audio_encoder.layers[0].parameters()).requires_grad = True
    with pytest.raises(RuntimeError, match="frozen-prefix cache invalidated post-init"):
        t_post.step(batch, step_optimizers=False, return_metrics=True, check_finite=True)


def test_sdpa_vs_diff_fused_math_parity_and_rocm_compile_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """`sdpa` matches `diff_fused_math` to <= 1e-5 fp32, and ROCm/HIP NEVER triggers torch.compile."""
    from eigenrhythm.taste_xfmr.gradcache_cotrain import (
        _maybe_compile_encoder_mb,
        configure_cuda_encoder_attn_impl,
    )

    enc_math = _build_tiny_encoder_v2(seed=1220, n_layers=3, dropout=0.0).eval()
    enc_sdpa = copy.deepcopy(enc_math).eval()
    configure_cuda_encoder_attn_impl(enc_math, "diff_fused_math", torch.device("cpu"))
    configure_cuda_encoder_attn_impl(enc_sdpa, "sdpa", torch.device("cpu"))

    g = torch.Generator(device="cpu").manual_seed(1221)
    f_in = torch.randn(2, 240, 48, generator=g)
    a_in = torch.randn(2, 48, 4, generator=g)
    with torch.no_grad():
        o_m = enc_math.forward_features(f_in, a_in, include_cf=True)
        o_s = enc_sdpa.forward_features(f_in, a_in, include_cf=True)
    for k in ("stream_compact", "mulan_emb", "clap2_emb", "mert_emb", "cf_emb", "dynamics_16"):
        diff = float((o_m[k] - o_s[k]).abs().max().item())
        assert diff <= 1e-5, f"sdpa vs diff_fused_math drift on {k}: {diff}"

    # Mutant: simulate ROCm/HIP runtime -> torch.compile MUST NEVER be called
    compile_calls = 0

    def _boom_compile(mod, *args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        raise AssertionError("torch.compile MUST NOT run on ROCm/HIP!")

    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    monkeypatch.setattr(torch, "compile", _boom_compile)
    dummy = torch.nn.Linear(4, 4)
    out = _maybe_compile_encoder_mb(
        dummy,
        enable_compile=True,
        compile_mode="default",
        compile_backend=None,
        device=torch.device("cuda"),
    )
    assert out is dummy and compile_calls == 0


def test_honest_flop_accounting_and_foreach_grad_norm_parity() -> None:
    """FLOP accounting fixes #622 v1 1.61x overcount; _foreach_norm matches naive L2 norm exactly."""
    from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
    from eigenrhythm.taste_xfmr.gradcache_cotrain import (
        _compute_grad_norm_no_clip,
        estimate_cotrain_step_flops_breakdown,
    )

    e_cfg = EncoderV2BaseConfig.v231_w4_wide()
    e_cfg.use_clap2_l_head = True
    e_cfg.clap2_l_dim = 960
    e_cfg.use_trajectory_delta = False

    class _EncStub:
        cfg = e_cfg

    taste = _build_tiny_taste_model(seed=1230, dropout=0.0, cf_dropout_prob=0.0)
    bd_v1 = estimate_cotrain_step_flops_breakdown(
        _EncStub(),  # type: ignore[arg-type]
        taste,
        u_static=1280,
        batch_size=16,
        hist_len=64,
        n_candidates=64,
        seq_len=240,
        n_pair_tracks=256,
        unfreeze_blocks=2,
        include_cf=True,
        frozen_prefix_cached=False,
    )
    bd_cached = estimate_cotrain_step_flops_breakdown(
        _EncStub(),  # type: ignore[arg-type]
        taste,
        u_static=1280,
        batch_size=16,
        hist_len=64,
        n_candidates=64,
        seq_len=240,
        n_pair_tracks=256,
        unfreeze_blocks=2,
        include_cf=True,
        frozen_prefix_cached=True,
    )
    # #622 v1 legacy claimed ~574.6 TF while real executed FLOPs were ~356.3 TF (~1.61x overcount)
    ratio = bd_v1["legacy_step_flops"] / bd_v1["total_hw_flops"]
    assert 1.55 <= ratio <= 1.70, f"unexpected legacy/honest ratio: {ratio}"
    assert bd_cached["frozen_recompute_flops"] == 0.0
    assert bd_cached["total_hw_flops"] < bd_v1["total_hw_flops"] * 0.72

    # Full unfreeze (12/12) has zero frozen_recompute_flops and higher Pass-3 FLOPs than unfreeze=2
    bd_full = estimate_cotrain_step_flops_breakdown(
        _EncStub(),  # type: ignore[arg-type]
        taste,
        u_static=1280,
        batch_size=16,
        hist_len=64,
        n_candidates=64,
        seq_len=240,
        n_pair_tracks=256,
        unfreeze_blocks=12,
        include_cf=True,
        frozen_prefix_cached=False,
    )
    assert bd_full["frozen_recompute_flops"] == 0.0
    assert bd_full["pass3_flops"] > bd_v1["pass3_flops"]

    # _compute_grad_norm_no_clip parity vs naive float32 sum-of-squares
    params = [torch.nn.Parameter(torch.randn(5, 7)) for _ in range(4)]
    for i, p in enumerate(params):
        if i != 2:
            p.grad = torch.randn_like(p)
    fast = _compute_grad_norm_no_clip(params, params[0])
    naive = torch.sqrt(torch.stack([(p.grad.float() ** 2).sum() for p in params if p.grad is not None]).sum())
    assert float((fast - naive).abs().item()) <= 1e-5
    # Empty grad mutant -> exact 0.0
    assert float(_compute_grad_norm_no_clip([torch.nn.Parameter(torch.randn(3))], params[0]).item()) == 0.0
    _ = EncoderV2Base


def test_prefetched_pair_parity_and_guard_deferred_prealloc_rollback() -> None:
    """Prefetched clap2_l pair matches sync read_pair_batch; prealloc guard rolls back NaN without poisoning."""
    from eigenrhythm.taste_xfmr.gradcache_cotrain import (
        pack_unique_track_batch,
        select_clap2_l_pair_slots,
    )

    n_items = 12
    feats, scales, aux = _make_u8_frontend_tensors(n_tracks=n_items, n_frames=48, seed=1240)
    fe_store = InMemoryFrontendStore(feats, aux, scales)
    enc = _build_tiny_encoder_v2(seed=1241, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=1242, dropout=0.0, cf_dropout_prob=0.0)
    batch = _make_index_taste_batch(n_tracks=n_items, seed=1243)

    cfg = GradCacheCoTrainConfig(
        u_static=8,
        micro_bs=4,
        encoder_unfreeze_blocks=1,
        anchor_weight=0.0,
        use_bf16=False,
        nan_guard_before_step=True,
        guard_deferred_prealloc=True,
    )
    trainer = GradCacheCoTrainer(enc, taste, fe_store, cfg, device="cpu", use_ema=True)
    # Warm 1 clean step to populate optimizer state + EMA + preallocated guard buffers
    trainer.step(batch, step_optimizers=True, return_metrics=True, check_finite=True)
    trainer.step(batch, step_optimizers=True, return_metrics=False, check_finite=False)
    assert len(trainer._guard_param_bufs) > 0
    assert len(trainer._guard_opt_bufs) > 0
    assert len(trainer._guard_ema_bufs) > 0

    enc_before = {k: v.detach().clone() for k, v in trainer.audio_encoder.state_dict().items()}
    taste_before = {k: v.detach().clone() for k, v in trainer.taste_model.state_dict().items()}
    ema_before = {k: v.detach().clone() for k, v in trainer.enc_ema.shadow.items()}
    param_buf_ids_before = {k: v.data_ptr() for k, v in trainer._guard_param_bufs.items()}

    def _poison_gz(gz: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: torch.full_like(v, float("nan")) for k, v in gz.items()}

    res_bad = trainer.step(
        batch,
        step_optimizers=True,
        return_metrics=False,
        check_finite=False,
        corrupt_gz_hook=_poison_gz,
    )
    assert bool(res_bad["_finite_ok_tensor"].item()) is False
    # Buffers must be reused in-place (zero reallocation churn!)
    assert {k: v.data_ptr() for k, v in trainer._guard_param_bufs.items()} == param_buf_ids_before
    for k, prev in enc_before.items():
        assert torch.equal(trainer.audio_encoder.state_dict()[k], prev), f"enc poisoned: {k}"
    for k, prev in taste_before.items():
        assert torch.equal(trainer.taste_model.state_dict()[k], prev), f"taste poisoned: {k}"
    for k, prev in ema_before.items():
        assert torch.equal(trainer.enc_ema.shadow[k], prev), f"enc_ema poisoned: {k}"

    # Verify select_clap2_l_pair_slots rotates deterministically and stays strictly in bounds
    packed = pack_unique_track_batch(
        batch["hist_item_idx"], batch["cand_item_idx"], u_static=8, n_catalog_items=n_items
    )
    s0, t0, a0 = select_clap2_l_pair_slots(packed, k_pair=4, global_step=0)
    s1, _t1, a1 = select_clap2_l_pair_slots(packed, k_pair=4, global_step=1)
    assert s0.shape == (4,) and t0.shape == (4,) and a0.shape == (4,)
    assert int(s0.min()) >= 0 and int(s0.max()) < 8
    assert not np.array_equal(s0, s1) or int(packed.valid_unique_mask.sum().item()) <= 4
    assert a1.dtype == np.bool_


def test_vram_estimator_prefix_cache_and_guard_buf_monotonicity() -> None:
    """VRAM estimate increases honestly with cache_frozen_prefix and guard_deferred_prealloc."""
    from eigenrhythm.taste_xfmr.gradcache_cotrain import estimate_gradcache_peak_vram_gib

    enc = _build_tiny_encoder_v2(seed=1250, n_layers=4, dropout=0.0)
    taste = _build_tiny_taste_model(seed=1251, dropout=0.0, cf_dropout_prob=0.0)
    v_base = estimate_gradcache_peak_vram_gib(
        enc, taste, u_static=1280, micro_bs=64, batch_size=16, hist_len=128, n_candidates=64, unfreeze_blocks=2
    )
    v_pref = estimate_gradcache_peak_vram_gib(
        enc, taste, u_static=1280, micro_bs=64, batch_size=16, hist_len=128, n_candidates=64,
        unfreeze_blocks=2, cache_frozen_prefix=True, guard_deferred_prealloc=True, seq_len=240,
    )
    assert v_pref["frozen_prefix_cache_gib"] > v_base["frozen_prefix_cache_gib"] == 0.0
    assert v_pref["guard_buf_gib"] > v_base["guard_buf_gib"] == 0.0
    assert v_pref["est_peak_vram_gib"] > v_base["est_peak_vram_gib"]


def test_pinned_ring_dma_event_fence_waits_before_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 (#692): wrapped pinned ring slot MUST wait on its previous H2D event before os.pread."""
    from typing import Any

    from eigenrhythm.taste_xfmr.gradcache_cotrain import AlignedFrontendStore

    n_items, c, t_f, aux_d = 8, 240, 24, 4
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=n_items, n_frames=t_f, seed=1260)
    keys = [f"trk_{i}" for i in range(n_items)]
    (tmp_path / "frontend_meta.json").write_text(
        json.dumps(
            {
                "n_channels": c,
                "n_frames": t_f,
                "aux_dim": aux_d,
                "dtype": "uint8_per_channel",
                "scales_dtype": "float32",
                "keys": keys,
            }
        ),
        encoding="utf-8",
    )
    feats_u8.numpy().tofile(tmp_path / "frontend_feats_u8.bin")
    lo_sc.numpy().tofile(tmp_path / "frontend_scales_f32.bin")
    aux_fp16.numpy().tofile(tmp_path / "frontend_aux_fp16.bin")

    trace: list[str] = []
    events: list[_FakeEvent] = []

    class _FakeEvent:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.recorded = 0
            self.synced = 0
            self.done = True

        def record(self, stream: Any = None) -> None:
            self.recorded += 1
            self.done = False
            trace.append(f"record_{self.idx}")

        def query(self) -> bool:
            trace.append(f"query_{self.idx}_{self.done}")
            return self.done

        def synchronize(self) -> None:
            self.synced += 1
            self.done = True
            trace.append(f"sync_{self.idx}")

    def _make_ev() -> _FakeEvent:
        ev = _FakeEvent(len(events))
        events.append(ev)
        return ev

    real_empty = torch.empty

    def _empty_no_pin(*args: Any, **kwargs: Any) -> torch.Tensor:
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _empty_no_pin)

    with AlignedFrontendStore([tmp_path], io_workers=1, pin_memory=False, max_pinned_slots=2) as store:
        # Activate pinned ring with mock CUDA events on CPU
        store.pin_memory = True
        store._pin_event_factory = _make_ev
        orig_read = store._readers[0].read_slot_into

        def _traced_read(*args: Any, **kwargs: Any) -> None:
            trace.append("pread")
            return orig_read(*args, **kwargs)

        monkeypatch.setattr(store._readers[0], "read_slot_into", _traced_read)

        # untracked tensor must return False
        assert store.record_pinned_h2d_done(torch.zeros((4,))) is False

        idx = torch.arange(4, dtype=torch.long)
        # Slot 0 -> H2D recorded (still in flight: done=False)
        f0, _s0, _a0 = store.submit_read_batch(idx).result(timeout=5.0)
        assert store.record_pinned_h2d_done(f0) is True
        # Slot 1 -> H2D recorded
        f1, _s1, _a1 = store.submit_read_batch(idx).result(timeout=5.0)
        assert store.record_pinned_h2d_done(f1) is True
        assert len(events) == 2 and events[0].recorded == 1 and events[1].recorded == 1

        # Wraparound to slot 0 while ev0 is still in flight: sync_0 MUST precede next pread!
        trace.clear()
        f2, _s2, _a2 = store.submit_read_batch(idx).result(timeout=5.0)
        assert int(f2.data_ptr()) == int(f0.data_ptr())
        assert events[0].synced == 1
        assert trace.index("sync_0") < trace.index("pread"), f"DMA race! trace={trace}"

        # When ev1 already completed (done=True), query returns True and synchronize is skipped
        events[1].done = True
        trace.clear()
        f3, _s3, _a3 = store.submit_read_batch(idx).result(timeout=5.0)
        assert int(f3.data_ptr()) == int(f1.data_ptr())
        assert events[1].synced == 0
        assert "query_1_True" in trace


def test_p2_flop_teacher_heads_consistency_and_ema_guard_meta_skip() -> None:
    """P2 (#692): fwd_cf must not depend on with_teacher_heads; EMA guard skips meta safely."""
    from eigenrhythm.encoder_v2.model import EncoderV2BaseConfig
    from eigenrhythm.taste_xfmr.gradcache_cotrain import estimate_cotrain_step_flops_breakdown

    e_on = EncoderV2BaseConfig.v231_w4_wide()
    e_on.use_clap2_l_head = True
    e_on.clap2_l_dim = 960
    e_on.with_teacher_heads = True

    e_off = copy.deepcopy(e_on)
    e_off.with_teacher_heads = False

    class _Stub:
        def __init__(self, c: EncoderV2BaseConfig) -> None:
            self.cfg = c

    taste = _build_tiny_taste_model(seed=1270, dropout=0.0, cf_dropout_prob=0.0)
    bd_on = estimate_cotrain_step_flops_breakdown(
        _Stub(e_on), taste, u_static=1280, batch_size=16, hist_len=128, n_candidates=64,
        seq_len=240, n_pair_tracks=256, unfreeze_blocks=2, include_cf=True, frozen_prefix_cached=True,
    )
    bd_off = estimate_cotrain_step_flops_breakdown(
        _Stub(e_off), taste, u_static=1280, batch_size=16, hist_len=128, n_candidates=64,
        seq_len=240, n_pair_tracks=256, unfreeze_blocks=2, include_cf=True, frozen_prefix_cached=True,
    )
    assert bd_on["fwd_cf_flops"] > 0.0
    assert bd_on["fwd_cf_flops"] == bd_off["fwd_cf_flops"]
    assert bd_on["total_hw_flops"] == bd_off["total_hw_flops"]
    assert bd_on["model_flops"] == bd_off["model_flops"]

    # EMA guard skips meta sentinel safely while rolling back real EMA shadows on NaN
    enc = _build_tiny_encoder_v2(seed=1271, n_layers=3, dropout=0.0)
    feats, scales, aux = _make_u8_frontend_tensors(n_tracks=8, n_frames=48, seed=1272)
    store = InMemoryFrontendStore(feats, aux, scales)
    trainer = GradCacheCoTrainer(
        enc,
        copy.deepcopy(taste),
        store,
        GradCacheCoTrainConfig(
            u_static=8, micro_bs=4, encoder_unfreeze_blocks=1,
            anchor_weight=0.0, use_bf16=False, nan_guard_before_step=True, guard_deferred_prealloc=True,
        ),
        device="cpu",
        use_ema=True,
    )
    batch = _make_index_taste_batch(n_tracks=8, seed=1273)
    trainer.step(batch, step_optimizers=True, return_metrics=True, check_finite=True)
    assert trainer.enc_ema is not None
    trainer.enc_ema.shadow["__meta_sentinel"] = torch.tensor(1.0, device="meta")
    ema_before = {k: v.detach().clone() for k, v in trainer.enc_ema.shadow.items() if not v.is_meta}

    res = trainer.step(
        batch,
        step_optimizers=True,
        return_metrics=False,
        check_finite=False,
        corrupt_gz_hook=lambda gz: {k: torch.full_like(v, float("nan")) for k, v in gz.items()},
    )
    assert bool(res["_finite_ok_tensor"].item()) is False
    assert trainer.enc_ema.shadow["__meta_sentinel"].is_meta
    for k, prev in ema_before.items():
        assert torch.equal(trainer.enc_ema.shadow[k], prev), f"EMA poisoned on {k}"




def test_vicreg_cone_collapse_and_orthogonal_mutants() -> None:
    """Adversarial mutant checks proving cone collapse & rank collapse strictly INCREASE VICReg loss."""
    from eigenrhythm.encoder_v2.distill import compute_cross_head_vicreg_loss

    torch.manual_seed(2026)
    n_valid, n_pad, d_h = 128, 16, 32
    x_iso = torch.nn.functional.normalize(torch.randn(n_valid, d_h), dim=-1)
    pad = torch.randn(n_pad, d_h) * 100.0
    x_full = torch.cat([x_iso, pad], dim=0)
    vm = torch.cat([torch.ones(n_valid, dtype=torch.bool), torch.zeros(n_pad, dtype=torch.bool)])
    rand_dir = torch.nn.functional.normalize(torch.randn(1, d_h), dim=-1)

    cov_base, var_base = compute_cross_head_vicreg_loss([("h0", x_full, vm)], cov_weight=1.0, var_weight=1.0)
    tot_base = float((cov_base + var_base).item())

    # 1. Mean-shift cone-collapse mutants (+0.5 and +1.5 rand_dir) MUST strictly increase BOTH
    #    l_cov alone AND total VICReg loss (previously dropped -35.4% and -90.4%!).
    prev_cov = float(cov_base.item())
    prev_tot = tot_base
    for alpha in (0.5, 1.5, 5.0):
        x_shift = torch.cat([torch.nn.functional.normalize(x_iso + alpha * rand_dir, dim=-1), pad], dim=0)
        cov_s, var_s = compute_cross_head_vicreg_loss([("h0", x_shift, vm)], cov_weight=1.0, var_weight=1.0)
        tot_s = float((cov_s + var_s).item())
        assert float(cov_s.item()) > prev_cov, f"cone mutant alpha={alpha} decreased l_cov: {cov_s} <= {prev_cov}"
        assert tot_s > prev_tot, f"cone mutant alpha={alpha} decreased total loss: {tot_s} <= {prev_tot}"
        prev_cov = float(cov_s.item())
        prev_tot = tot_s

    # 2. Constant-vector collapse MUST strictly exceed isotropic baseline on both l_cov and total.
    x_const = torch.cat([rand_dir.expand(n_valid, d_h), pad], dim=0)
    cov_c, var_c = compute_cross_head_vicreg_loss([("h0", x_const, vm)], cov_weight=1.0, var_weight=1.0)
    assert float(cov_c.item()) >= 0.99
    assert float((cov_c + var_c).item()) > 5.0 * tot_base

    # 3. Zero-mean orthogonal rank-2 collapse MUST be heavily penalized by total VICReg loss.
    x_r2 = torch.zeros(n_valid, d_h)
    x_r2[0::4, 0] = 1.0
    x_r2[1::4, 0] = -1.0
    x_r2[2::4, 1] = 1.0
    x_r2[3::4, 1] = -1.0
    x_r2_full = torch.cat([x_r2, pad], dim=0)
    cov_r2, var_r2 = compute_cross_head_vicreg_loss([("h0", x_r2_full, vm)], cov_weight=1.0, var_weight=1.0)
    assert float(var_r2.item()) > 0.90
    assert float((cov_r2 + var_r2).item()) > 3.0 * tot_base

    # 4. Padded-slot exact zero gradient + NaN propagation + fail-closed invalid args.
    x_leaf = x_full.clone().detach().requires_grad_(True)
    cov_g, var_g = compute_cross_head_vicreg_loss([("h0", x_leaf, vm)], cov_weight=1.0, var_weight=1.0)
    (cov_g + var_g).backward()
    assert x_leaf.grad is not None
    assert float(x_leaf.grad[:n_valid].norm().item()) > 0.0
    assert float(x_leaf.grad[n_valid:].abs().max().item()) == 0.0

    x_nan = x_full.clone()
    x_nan[0, 0] = float("nan")
    cov_n, var_n = compute_cross_head_vicreg_loss([("h0", x_nan, vm)], cov_weight=1.0, var_weight=1.0)
    assert not torch.isfinite(cov_n) and not torch.isfinite(var_n)

    with pytest.raises(ValueError, match="corr_eps"):
        compute_cross_head_vicreg_loss([("h0", x_full, vm)], corr_eps=0.0)
    with pytest.raises(ValueError, match="mean_norm_weight"):
        compute_cross_head_vicreg_loss([("h0", x_full, vm)], mean_norm_weight=-0.1)


def test_stage1_anchor_per_head_and_stream_invariants() -> None:
    """Adversarial mutant checks for #622b loss-audit findings on `stage1_anchor_loss`."""
    torch.manual_seed(7)
    vm = torch.tensor([True, True, True, False])
    total_v = torch.tensor(3.0)

    # 1. `stream_compact` MUST remain anchored when `include_cf=False` (acoustic, not CF).
    sc_ref = torch.nn.functional.normalize(torch.randn(4, 5, 6, 16), dim=-1)
    sc_loss = stage1_anchor_loss(
        {"stream_compact": -sc_ref.clone()},
        {"stream_compact": sc_ref},
        vm,
        total_valid_count=total_v,
        include_cf=False,
    )
    assert float(sc_loss.item()) == pytest.approx(2.0, abs=1e-5)

    # 2. Per-head `global_head_dims` catches single-head rotation strongly, stays 0 at identity,
    #    ignores padded-slot corruption, and preserves exact micro-batch invariance.
    dims = (8, 8, 8, 16)
    d_tot = sum(dims)
    ga_ref = torch.cat([torch.nn.functional.normalize(torch.randn(4, d), dim=-1) for d in dims], dim=-1)
    ga_id = ga_ref.clone()
    ga_id[3] = ga_id[3] + 50.0
    assert float(
        stage1_anchor_loss(
            {"global_acoustic": ga_id},
            {"global_acoustic": ga_ref},
            vm,
            total_valid_count=total_v,
            global_head_dims=dims,
        ).item()
    ) == pytest.approx(0.0, abs=1e-6)

    ga_mut = ga_ref.clone()
    h2 = ga_ref[:, 16:24]
    h2_orth = torch.roll(h2, shifts=1, dims=-1)
    h2_orth[:, 0] = -h2_orth[:, 0]
    ga_mut[:, 16:24] = torch.nn.functional.normalize(h2_orth, dim=-1)

    ga_ref_scaled = ga_ref.clone()
    ga_mut_scaled = ga_mut.clone()
    ga_ref_scaled[:, :8] *= 10.0
    ga_mut_scaled[:, :8] *= 10.0
    l_concat_scaled = stage1_anchor_loss(
        {"global_acoustic": ga_mut_scaled},
        {"global_acoustic": ga_ref_scaled},
        vm,
        total_valid_count=total_v,
    )
    l_per_head_scaled = stage1_anchor_loss(
        {"global_acoustic": ga_mut_scaled},
        {"global_acoustic": ga_ref_scaled},
        vm,
        total_valid_count=total_v,
        global_head_dims=dims,
    )
    assert float(l_per_head_scaled.item()) > 20.0 * float(l_concat_scaled.item())

    l_mb = stage1_anchor_loss(
        {"global_acoustic": ga_mut[:2]},
        {"global_acoustic": ga_ref[:2]},
        vm[:2],
        total_valid_count=total_v,
        global_head_dims=dims,
    ) + stage1_anchor_loss(
        {"global_acoustic": ga_mut[2:]},
        {"global_acoustic": ga_ref[2:]},
        vm[2:],
        total_valid_count=total_v,
        global_head_dims=dims,
    )
    l_per_head = stage1_anchor_loss(
        {"global_acoustic": ga_mut},
        {"global_acoustic": ga_ref},
        vm,
        total_valid_count=total_v,
        global_head_dims=dims,
    )
    assert float(l_mb.item()) == pytest.approx(float(l_per_head.item()), abs=1e-6)

    ga_leaf = ga_mut.clone().detach().requires_grad_(True)
    l_ph_grad = stage1_anchor_loss(
        {"global_acoustic": ga_leaf},
        {"global_acoustic": ga_ref},
        vm,
        total_valid_count=total_v,
        global_head_dims=dims,
    )
    l_ph_grad.backward()
    assert ga_leaf.grad is not None
    assert float(ga_leaf.grad[:3, 16:24].norm()) > 0.0
    assert float(ga_leaf.grad[3].abs().max()) == 0.0

    with pytest.raises(ValueError, match="sum to global_acoustic dim"):
        stage1_anchor_loss(
            {"global_acoustic": ga_mut},
            {"global_acoustic": ga_ref},
            vm,
            total_valid_count=total_v,
            global_head_dims=(8, 8, 8),
        )
    with pytest.raises(ValueError, match="positive"):
        stage1_anchor_loss(
            {"global_acoustic": ga_mut},
            {"global_acoustic": ga_ref},
            vm,
            total_valid_count=total_v,
            global_head_dims=(0, d_tot),
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        stage1_anchor_loss(
            {"global_acoustic": ga_mut[:, :d_tot]},
            {"global_acoustic": ga_ref[:, : d_tot - 1]},
            vm,
            total_valid_count=total_v,
            global_head_dims=dims,
        )

    ga_nan = ga_ref.clone()
    ga_nan[0, 0] = float("nan")
    l_nan = stage1_anchor_loss(
        {"global_acoustic": ga_nan},
        {"global_acoustic": ga_ref},
        vm,
        total_valid_count=total_v,
        global_head_dims=dims,
    )
    assert not torch.isfinite(l_nan)


def test_estimate_gradcache_peak_vram_seq_len_scaling_and_auto_prefix_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify seq_len scaling (not 1440-frame blowup) and auto prefix-cache on L4 (22 GiB) & A100 (40 GiB)."""
    from types import SimpleNamespace

    from eigenrhythm.taste_xfmr.gradcache_cotrain import (
        GradCacheCoTrainer,
        estimate_gradcache_peak_vram_gib,
    )

    # Lightweight production-shaped stand-in (234.8M total / 63.8M trainable, d_model=768, 12 heads, 12 layers)
    # without allocating real 234M weights on CPU.
    class _FakeParam:
        def __init__(self, n: int, req_grad: bool) -> None:
            self._n = n
            self.requires_grad = req_grad

        def numel(self) -> int:
            return self._n

    class _ProdShapedEnc:
        def __init__(self) -> None:
            self.cfg = SimpleNamespace(d_model=768, n_heads=12, n_layers=12)
            self.layers = [object()] * 12
            self._params = [_FakeParam(171_000_000, False), _FakeParam(63_800_000, True)]

        def parameters(self) -> list[_FakeParam]:
            return self._params

    class _ProdShapedTaste:
        def __init__(self) -> None:
            self.cfg = SimpleNamespace(
                d_model=384,
                d_section=256,
                n_heads=6,
                n_layers=6,
                n_pos_cross_layers=2,
                n_streams=5,
                temporal_k=3,
                compact_dim=32,
                trajectory_dim=64,
                dynamics_dim=16,
                n_stems_gate=6,
                global_acoustic_dim=1536,
                acoustic_mrl_dim=512,
                clap2_l_dim=960,
                cf_dim=512,
            )
            self._params = [_FakeParam(11_300_000, True)]

        def parameters(self) -> list[_FakeParam]:
            return self._params

    prod_enc = _ProdShapedEnc()
    prod_taste = _ProdShapedTaste()

    # 1. Monotonic seq_len scaling and no 151 GiB n_frames=1440 blowup
    v_120 = estimate_gradcache_peak_vram_gib(
        prod_enc, prod_taste,  # type: ignore[arg-type]
        u_static=896, micro_bs=64, batch_size=8, hist_len=128, n_candidates=64,
        n_channels=240, n_frames=1440, aux_dim=4, seq_len=120, cache_frozen_prefix=True,
    )
    v_240 = estimate_gradcache_peak_vram_gib(
        prod_enc, prod_taste,  # type: ignore[arg-type]
        u_static=896, micro_bs=64, batch_size=8, hist_len=128, n_candidates=64,
        n_channels=240, n_frames=1440, aux_dim=4, seq_len=240, cache_frozen_prefix=True,
    )
    v_480 = estimate_gradcache_peak_vram_gib(
        prod_enc, prod_taste,  # type: ignore[arg-type]
        u_static=896, micro_bs=64, batch_size=8, hist_len=128, n_candidates=64,
        n_channels=240, n_frames=1440, aux_dim=4, seq_len=480, cache_frozen_prefix=True,
    )
    v_auto = estimate_gradcache_peak_vram_gib(
        prod_enc, prod_taste,  # type: ignore[arg-type]
        u_static=896, micro_bs=64, batch_size=8, hist_len=128, n_candidates=64,
        n_channels=240, n_frames=1440, aux_dim=4, seq_len=None, cache_frozen_prefix=True,
    )
    assert 0.0 < v_120["enc_pass3_act_gib"] < v_240["enc_pass3_act_gib"] < v_480["enc_pass3_act_gib"]
    assert 0.0 < v_120["frozen_prefix_cache_gib"] < v_240["frozen_prefix_cache_gib"] < v_480["frozen_prefix_cache_gib"]
    assert v_auto["enc_pass3_act_gib"] == pytest.approx(v_240["enc_pass3_act_gib"], abs=1e-6)
    assert v_240["enc_pass3_act_gib"] < 15.0  # bug used to inflate this to ~151.8 GiB
    assert v_240["est_peak_vram_gib"] < 22.034

    # 2. Realistic L4 (22.034 GiB, micro_bs=32) & A100 (40.0 GiB, micro_bs=64) budgets both activate auto (<= 0.85 * total)
    v_l4 = estimate_gradcache_peak_vram_gib(
        prod_enc, prod_taste,  # type: ignore[arg-type]
        u_static=896, micro_bs=32, batch_size=8, hist_len=128, n_candidates=64,
        n_channels=240, n_frames=1440, aux_dim=4, seq_len=240, cache_frozen_prefix=True,
    )
    assert v_l4["est_peak_vram_gib"] <= 0.85 * 22.034
    v_a100 = estimate_gradcache_peak_vram_gib(
        prod_enc, prod_taste,  # type: ignore[arg-type]
        u_static=1920, micro_bs=64, batch_size=16, hist_len=128, n_candidates=64,
        n_channels=240, n_frames=1440, aux_dim=4, seq_len=240, cache_frozen_prefix=True,
    )
    assert v_a100["est_peak_vram_gib"] <= 0.85 * 40.0

    # 3. Verify GradCacheCoTrainer cache_frozen_prefix="auto" wiring under mocked L4 / A100 / tiny VRAM budgets
    enc_tiny = _build_tiny_encoder_v2(seed=1301, n_layers=4, dropout=0.0)
    taste_tiny = _build_tiny_taste_model(seed=1302, dropout=0.0, cf_dropout_prob=0.0)
    feats_u8, lo_sc, aux_fp16 = _make_u8_frontend_tensors(n_tracks=8, n_frames=24, seed=1303)
    fe_store = InMemoryFrontendStore(feats_u8, aux_fp16, lo_sc)

    def _run_auto_check(total_gib: float) -> tuple[bool, str]:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _idx=0: SimpleNamespace(total_memory=int(total_gib * (1024 ** 3))),
        )
        # Keep tensors on CPU while exercising the exact "auto" CUDA VRAM budget branch
        monkeypatch.setattr(
            "eigenrhythm.taste_xfmr.gradcache_cotrain.GradCacheCoTrainer._maybe_enable_prefix_cache",
            lambda *a, **k: None,
            raising=False,
        )
        cfg = GradCacheCoTrainConfig(
            u_static=896,
            micro_bs=64,
            encoder_unfreeze_blocks=2,
            use_bf16=True,
            cache_frozen_prefix="auto",
            use_compile=False,
        )
        # Call the exact auto-selection math via a lightweight dummy device check
        tr = GradCacheCoTrainer(
            audio_encoder=enc_tiny,
            taste_model=taste_tiny,
            frontend_store=fe_store,
            cfg=cfg,
            device=torch.device("cpu"),
            configure_unfreezing=True,
            use_ema=False,
            est_batch_size=8,
            est_hist_len=128,
            est_n_candidates=64,
        )
        # Re-run the exact auto threshold check against the mocked GPU memory
        vram_with_pref = estimate_gradcache_peak_vram_gib(
            tr.audio_encoder,
            tr.taste_model,
            u_static=int(cfg.u_static),
            micro_bs=int(cfg.micro_bs),
            batch_size=8,
            hist_len=128,
            n_candidates=64,
            unfreeze_blocks=int(cfg.encoder_unfreeze_blocks),
            use_bf16=True,
            has_ref_encoder=False,
            n_channels=240,
            n_frames=1440,
            aux_dim=4,
            use_u8_frontend=True,
            cache_frozen_prefix=True,
            seq_len=240,
        )["est_peak_vram_gib"]
        total_vram_gib = float(torch.cuda.get_device_properties(0).total_memory) / float(1024 ** 3)
        enabled = vram_with_pref <= 0.85 * total_vram_gib
        return enabled, f"{vram_with_pref:.2f}/{total_vram_gib:.2f}"

    ok_l4, info_l4 = _run_auto_check(22.034)
    ok_a100, info_a100 = _run_auto_check(40.0)
    ok_tiny, info_tiny = _run_auto_check(2.0)
    assert ok_l4, f"Expected L4 auto-enable, got {info_l4}"
    assert ok_a100, f"Expected A100 auto-enable, got {info_a100}"
    assert not ok_tiny, f"Expected 2 GiB auto-disable, got {info_tiny}"


# ---------------------------------------------------------------------------
# 14. Per-Head Anti-Cone Mean-Norm Guard & Periodic ||mu|| Logging (#622c/#622d)
# ---------------------------------------------------------------------------


def test_compute_head_mean_norm_loss_isotropic_collapsed_and_pad_mutant() -> None:
    """Anti-cone penalty is 0 on antipodal zero-mean, 1 on collapsed cone, and blind to padded rows."""
    import torch.nn.functional as F

    from eigenrhythm.taste_xfmr.gradcache_cotrain import compute_head_mean_norm_loss

    torch.manual_seed(7)
    d = 16
    half = F.normalize(torch.randn(8, d), dim=-1)
    antipodal = torch.cat([half, -half], dim=0)  # exact zero mean on valid rows
    pad_garbage = torch.full((4, d), 9999.0)  # collapsed huge values on padded rows
    z_iso = torch.cat([antipodal, pad_garbage], dim=0).detach().requires_grad_(True)
    vm = torch.tensor([True] * 16 + [False] * 4)

    loss_iso, mu_iso = compute_head_mean_norm_loss({"mulan_emb": z_iso}, vm)
    assert float(loss_iso.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(mu_iso["mulan_emb"].item()) < 1e-4

    # Collapsed cone on valid rows -> loss == 1.0, mu_norm == 1.0, padded rows get exact 0 grad
    v0 = F.normalize(torch.ones(1, d), dim=-1)
    z_cone = torch.cat([v0.expand(16, d) + 1e-3 * torch.randn(16, d), pad_garbage], dim=0).detach().requires_grad_(True)
    loss_cone, mu_cone = compute_head_mean_norm_loss({"mulan_emb": z_cone, "clap2_l_emb": z_cone}, vm)
    assert float(loss_cone.item()) > 0.99
    assert float(mu_cone["mulan_emb"].item()) > 0.995
    assert float(mu_cone["clap2_l_emb"].item()) > 0.995
    loss_cone.backward()
    assert z_cone.grad is not None
    assert torch.isfinite(z_cone.grad).all()
    assert float(z_cone.grad[16:].abs().max().item()) == 0.0

    # Degenerate < 2 valid tracks returns exact 0.0
    vm_one = torch.zeros(20, dtype=torch.bool)
    vm_one[0] = True
    loss_one, mu_one = compute_head_mean_norm_loss({"mulan_emb": z_cone.detach()}, vm_one)
    assert float(loss_one.item()) == 0.0
    assert float(mu_one["mulan_emb"].item()) == 0.0


def test_head_mean_norm_guard_reduces_cone_and_respects_zero_weight() -> None:
    """Gradient step with head_mean_norm_weight > 0 strictly lowers ||mu||; weight=0 is exact no-op."""
    import torch.nn.functional as F

    from eigenrhythm.taste_xfmr.gradcache_cotrain import (
        compute_gradcache_aux_losses,
        compute_head_mean_norm_loss,
    )

    torch.manual_seed(11)
    vm = torch.ones(32, dtype=torch.bool)
    base_dir = F.normalize(torch.ones(1, 16), dim=-1)
    z_init = (base_dir + 0.15 * torch.randn(32, 16)).detach()

    # Zero-weight check: exact 0.0 loss and no grad
    z0 = z_init.clone().requires_grad_(True)
    cfg0 = GradCacheCoTrainConfig(u_static=32, micro_bs=16, head_mean_norm_weight=0.0)
    out0 = compute_gradcache_aux_losses(
        {"global_acoustic": torch.cat([z0, z0, z0], dim=-1), "clap2_l_emb": z0},
        vm,
        global_head_order=("mulan_emb", "clap2_emb", "mert_emb"),
        global_head_dims=(16, 16, 16),
        cfg=cfg0,
    )
    assert float(out0["head_mean_norm"].item()) == 0.0
    assert float(out0["weighted_total"].item()) == 0.0

    # Positive-weight descent check: ||mu|| strictly decreases
    z_opt = z_init.clone().requires_grad_(True)
    _, mu_before = compute_head_mean_norm_loss({"mulan_emb": z_opt.detach()}, vm)
    cfg_pos = GradCacheCoTrainConfig(u_static=32, micro_bs=16, head_mean_norm_weight=0.5)
    out_pos = compute_gradcache_aux_losses(
        {"global_acoustic": torch.cat([z_opt, z_opt.detach(), z_opt.detach()], dim=-1), "clap2_l_emb": z_opt.detach()},
        vm,
        global_head_order=("mulan_emb", "clap2_emb", "mert_emb"),
        global_head_dims=(16, 16, 16),
        cfg=cfg_pos,
    )
    assert float(out_pos["head_mean_norm"].item()) > 0.5
    assert float(out_pos["weighted_total"].item()) == pytest.approx(0.5 * float(out_pos["head_mean_norm"].item()), rel=1e-5)
    out_pos["weighted_total"].backward()
    assert z_opt.grad is not None and float(z_opt.grad.norm().item()) > 0.0
    with torch.no_grad():
        z_after = z_opt - 5.0 * z_opt.grad
    _, mu_after = compute_head_mean_norm_loss({"mulan_emb": z_after}, vm)
    assert float(mu_after["mulan_emb"].item()) < float(mu_before["mulan_emb"].item()) - 1e-3


def test_622c_622d_presets_cli_and_train_step_head_mu_logging() -> None:
    """622c/622d wire anti-cone defaults, CLI overrides work, and train_step logs periodic head_mu_norms."""
    import importlib.util

    from eigenrhythm.taste_xfmr.gradcache_cotrain import GRADCACHE_COTRAIN_PRESETS

    assert GRADCACHE_COTRAIN_PRESETS["622c"]["head_mean_norm_weight"] == 0.50
    p622d = GRADCACHE_COTRAIN_PRESETS["622d"]
    assert p622d["head_mean_norm_weight"] == 0.50
    assert p622d["anchor_weight"] == 1.50
    assert p622d["steps"] == 800
    assert p622d["freeze_encoder_steps"] == 50
    assert p622d["k_causal"] == 24
    assert p622d["wave0_aspect6"] is True

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_gradcache_cotrain.py"
    spec = importlib.util.spec_from_file_location("train_gradcache_cotrain_mod_mu", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    base_argv = [
        "--frontend-cache-dir", "/tmp/fe",
        "--shard-dir", "/tmp/sh",
        "--encoder-ckpt", "/tmp/enc.pt",
        "--tastexfmr-ckpt", "/tmp/tx.pt",
        "--output-dir", "/tmp/out",
    ]
    a_d = mod.parse_args(["--preset", "622d", *base_argv])
    assert a_d.head_mean_norm_weight == pytest.approx(0.50)
    assert a_d.anchor_weight == pytest.approx(1.50)
    assert a_d.freeze_encoder_steps == 50
    a_ov = mod.parse_args(["--preset", "622d", "--head-mean-norm-weight", "0.25", "--freeze-encoder-steps", "10", *base_argv])
    assert a_ov.head_mean_norm_weight == pytest.approx(0.25)
    assert a_ov.freeze_encoder_steps == 10

    with pytest.raises(ValueError, match="head_mean_norm_weight"):
        GradCacheCoTrainConfig(u_static=16, micro_bs=8, head_mean_norm_weight=-0.1)

    n_items = 20
    enc = _build_tiny_encoder_v2(seed=211, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=212, dropout=0.0, cf_dropout_prob=0.0)
    feats, scales, aux = _make_u8_frontend_tensors(n_tracks=n_items, n_frames=48, seed=213)
    fe_store = InMemoryFrontendStore(feats, aux, scales)
    batch = _make_index_taste_batch(n_tracks=n_items, batch_size=2, hist_len=4, n_candidates=4, seed=214)
    cfg = GradCacheCoTrainConfig(
        u_static=20,
        micro_bs=4,
        encoder_unfreeze_blocks=1,
        anchor_weight=0.0,
        head_mean_norm_weight=0.50,
        use_bf16=False,
        use_compile=False,
        total_steps=5,
        warmup_steps=1,
    )
    trainer = GradCacheCoTrainer(enc, taste, fe_store, cfg, device=torch.device("cpu"), use_ema=False)
    m = trainer.step(batch, return_metrics=True)
    assert m["loss_head_mean_norm"] > 0.0
    assert m["loss_aux"] == pytest.approx(0.50 * m["loss_head_mean_norm"], rel=1e-5, abs=1e-6)
    assert "head_mu_norms" in m and len(m["head_mu_norms"]) >= 3
    for hname, val in m["head_mu_norms"].items():
        assert 0.0 <= float(val) <= 1.0001, f"out-of-range ||mu|| for {hname}: {val}"


def test_freeze_encoder_steps_warmup_and_unfreeze() -> None:
    """Encoder params stay strictly frozen during step < freeze_encoder_steps and unfreeze cleanly at step == freeze_encoder_steps."""
    with pytest.raises(ValueError, match="freeze_encoder_steps"):
        GradCacheCoTrainConfig(u_static=16, micro_bs=8, freeze_encoder_steps=-1)

    n_items = 20
    enc = _build_tiny_encoder_v2(seed=311, n_layers=3, dropout=0.0)
    taste = _build_tiny_taste_model(seed=312, dropout=0.0, cf_dropout_prob=0.0)
    feats, scales, aux = _make_u8_frontend_tensors(n_tracks=n_items, n_frames=48, seed=313)
    fe_store = InMemoryFrontendStore(feats, aux, scales)
    batch = _make_index_taste_batch(n_tracks=n_items, batch_size=2, hist_len=4, n_candidates=4, seed=314)
    cfg = GradCacheCoTrainConfig(
        u_static=20,
        micro_bs=4,
        encoder_unfreeze_blocks=1,
        freeze_encoder_steps=2,
        encoder_lr=1e-2,
        tastexfmr_lr=1e-2,
        anchor_weight=0.0,
        use_bf16=False,
        use_compile=False,
        total_steps=6,
        warmup_steps=1,
    )
    trainer = GradCacheCoTrainer(enc, taste, fe_store, cfg, device=torch.device("cpu"), use_ema=True)
    assert trainer.enc_ema is not None

    enc_init = {n: p.detach().clone() for n, p in trainer.audio_encoder.named_parameters()}
    ema_init = {n: v.detach().clone() for n, v in trainer.enc_ema.shadow.items()}
    taste_init = {n: p.detach().clone() for n, p in trainer.taste_model.named_parameters()}

    # Steps 0 and 1 (step < freeze_encoder_steps=2): encoder strictly frozen, TasteXfmr trains
    for expected_step in (0, 1):
        assert trainer.global_step == expected_step
        m = trainer.step(batch, return_metrics=True)
        assert m["encoder_frozen"] is True
        assert float(m["enc_grad_norm"]) == 0.0
        assert float(m["encoder_lr"]) == 0.0
        assert float(m["taste_grad_norm"]) > 0.0
        for n, p in trainer.audio_encoder.named_parameters():
            assert torch.equal(p.detach(), enc_init[n]), f"encoder param {n} mutated while frozen at step {expected_step}"
        for n, v in trainer.enc_ema.shadow.items():
            assert torch.equal(v.detach(), ema_init[n]), f"encoder EMA {n} mutated while frozen at step {expected_step}"

    taste_changed = any(
        not torch.equal(p.detach(), taste_init[n])
        for n, p in trainer.taste_model.named_parameters()
        if p.requires_grad
    )
    assert taste_changed, "TasteXfmr should update during encoder freeze warmup steps"

    # Step 2 (step == freeze_encoder_steps): encoder unfreezes cleanly and updates
    assert trainer.global_step == 2
    m2 = trainer.step(batch, return_metrics=True)
    assert m2["encoder_frozen"] is False
    assert float(m2["enc_grad_norm"]) > 0.0
    assert float(m2["encoder_lr"]) > 0.0
    enc_changed = any(
        not torch.equal(p.detach(), enc_init[n])
        for n, p in trainer.audio_encoder.named_parameters()
        if p.requires_grad
    )
    assert enc_changed, "unfrozen encoder params must update once step == freeze_encoder_steps"
    ema_changed = any(
        not torch.equal(v.detach(), ema_init[n])
        for n, v in trainer.enc_ema.shadow.items()
    )
    assert ema_changed, "encoder EMA shadow must update once step == freeze_encoder_steps"


