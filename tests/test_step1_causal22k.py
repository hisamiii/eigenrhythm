"""Regression & adversarial mutant tests for `#654` Step 1 (`v2.3.1-polish` 2496-d GradCache + Step 2 V6E1 losses).

Covers:
  1. `v2.3.1-polish` `2496-d` (`mulan_emb`, `clap2_emb`, `mert_emb`, `clap2_l_emb`) head resolution,
     unfreezing (`pool_clap2_l`, `clap2_l_head`, `head_norms[clap2_l]`, `layer_weights[clap2_l]`),
     exact 3-pass gradient equivalence vs single-graph backward, and finite non-zero gradients.
  2. Legacy `1536-d` backward compatibility (both `use_clap2_l_head=False` encoder and `2496-d`-capable
     encoder paired with legacy `1536-d` `TasteXfmr`, ensuring `clap2_l_head` stays frozen).
  3. Fail-closed dim mismatch check (`ValueError`).
  4. Optional Step 2 V6E1 regularizers (all default 0.0):
     - `clap2_l` cross-chunk consistency hinge (`0.0` at identical, positive + grad at spread `> 0.15`)
     - cross-head VICReg covariance / variance decorrelation (strictly higher on collapsed/duplicate heads)
     - `native_cf512` KoLeo anti-collapse + variance regularization (strictly higher on collapsed vectors)
     - NaN/Inf fail-closed mutant guard (`GradCacheNaNError` before `opt.step()`).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eigenrhythm.encoder_v2.distill import CFOnlyModelEMA, save_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.taste_xfmr.gradcache_cotrain import (
    GLOBAL_ACOUSTIC_HEAD_ORDER,
    LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER,
    AlignedFrontendStore,
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    GradCacheNaNError,
    InMemoryFrontendStore,
    clap2_l_chunk_consistency_loss,
    compute_gradcache_aux_losses,
    configure_gradcache_encoder_unfreezing,
    load_models_for_cotrain,
    resolve_active_audio_fields,
    resolve_global_acoustic_head_order,
    split_global_acoustic_heads,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.train import GPU_PEAK_BF16_TFLOPS, TasteLossConfig, TasteXfmrLoss
from train_gradcache_cotrain import (
    Causal22kCSRBatchSampler,
    check_hf_storage_budget,
    run_mfu_preflight_gate,
    validate_unit_norm_finite_array,
)


def _tiny_v231_encoder(
    *,
    seed: int = 17,
    use_clap2_l_head: bool = True,
    clap2_l_dim: int = 960,
    cf_dim: int = 512,
    n_layers: int = 4,
) -> EncoderV2Base:
    torch.manual_seed(seed)
    cfg = EncoderV2BaseConfig(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3.1-polish" if use_clap2_l_head else "v2.3-w4-wide",
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        d_model=64,
        n_early_layers=0,
        n_layers=n_layers,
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
        use_clap2_l_head=bool(use_clap2_l_head),
        clap2_l_dim=int(clap2_l_dim),
        cf_dim=int(cf_dim),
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
    )
    return EncoderV2Base(cfg)


def _tiny_taste(
    *,
    seed: int = 23,
    global_acoustic_dim: int = 2496,
    cf_dim: int = 512,
) -> UserTasteTransformer:
    torch.manual_seed(seed)
    cfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=cf_dim > 0)
    cfg.global_acoustic_dim = int(global_acoustic_dim)
    cfg.cf_dim = int(cf_dim)
    cfg.dropout = 0.0
    cfg.cf_dropout_prob = 0.0
    return UserTasteTransformer(cfg)


def _make_frontend_store(n_tracks: int = 12, n_channels: int = 240, n_frames: int = 48) -> InMemoryFrontendStore:
    g = torch.Generator().manual_seed(404)
    feats_u8 = torch.randint(0, 256, (n_tracks, n_channels, n_frames), generator=g, dtype=torch.uint8)
    lo = torch.randn((n_tracks, n_channels, 1), generator=g) * 0.2
    sc = (torch.rand((n_tracks, n_channels, 1), generator=g) * 0.05 + 0.01) / 255.0
    lo_sc = torch.cat([lo, sc], dim=-1)
    aux = torch.randn((n_tracks, n_frames, 4), generator=g) * 0.1
    return InMemoryFrontendStore(feats_u8, aux, lo_sc=lo_sc)


def _make_batch(n_tracks: int = 12, B: int = 2, T: int = 4, C: int = 4) -> dict[str, torch.Tensor | ImplicitEngagement]:
    h_idx = torch.tensor([[1, 2, 3, 4], [2, 3, 5, 6]], dtype=torch.long) % n_tracks
    c_idx = torch.tensor([[7, 8, 9, 10], [4, 7, 8, 11]], dtype=torch.long) % n_tracks
    pos_mask = torch.zeros((B, C), dtype=torch.bool)
    pos_mask[:, 0] = True
    hist_mask = torch.ones((B, T), dtype=torch.bool)
    hist_eng = ImplicitEngagement(
        completion_ratio=torch.full((B, T), 0.9),
        play_count=torch.ones((B, T)),
        recency_sec=torch.tensor([[30.0, 20.0, 10.0, 1.0], [40.0, 25.0, 12.0, 2.0]]),
        delta_prev_sec=torch.full((B, T), 180.0),
        session_boundary=torch.zeros((B, T)),
    )
    return {
        "hist_item_idx": h_idx,
        "cand_item_idx": c_idx,
        "hist_engagement": hist_eng,
        "hist_mask": hist_mask,
        "pos_mask": pos_mask,
        "cand_valid_mask": torch.ones((B, C), dtype=torch.bool),
    }


def test_v231_2496d_gradcache_head_order_unfreeze_and_exact_grad_equivalence():
    enc = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
    taste = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)

    assert resolve_global_acoustic_head_order(taste.cfg, enc) == GLOBAL_ACOUSTIC_HEAD_ORDER
    assert "clap2_l_emb" in GLOBAL_ACOUSTIC_HEAD_ORDER
    assert "global_acoustic" in resolve_active_audio_fields(taste.cfg, enc)

    enc_ref = copy.deepcopy(enc)
    taste_ref = copy.deepcopy(taste)
    store = _make_frontend_store(n_tracks=12)
    batch = _make_batch(n_tracks=12)

    # GradCache 3-pass (micro_bs=4, u_static=12)
    cfg = GradCacheCoTrainConfig(
        u_static=12,
        micro_bs=4,
        encoder_unfreeze_blocks=2,
        anchor_weight=0.0,
        use_bf16=False,
        use_compile=False,
    )
    trainer = GradCacheCoTrainer(
        enc, taste, store, cfg, loss_cfg=TasteLossConfig(), device="cpu", use_ema=False
    )
    unfrozen = set(trainer.unfreeze_report["unfrozen_modules"])
    assert {"pool_clap2_l", "clap2_l_head", "head_norms[clap2_l]", "layer_weights[clap2_l]"}.issubset(unfrozen)
    assert trainer.global_head_order == GLOBAL_ACOUSTIC_HEAD_ORDER

    metrics = trainer.step(batch, step_optimizers=False, return_metrics=True)
    assert metrics["global_head_order"] == list(GLOBAL_ACOUSTIC_HEAD_ORDER)
    assert metrics["enc_grad_norm"] > 0.0
    assert metrics["taste_grad_norm"] > 0.0

    # Verify clap2_l_head & pool_clap2_l received finite non-zero gradients and frozen blocks stayed None
    c2l_grads = [p.grad for p in enc.clap2_l_head.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in c2l_grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in c2l_grads)
    assert all(p.grad is None for p in enc_ref.layers[0].parameters())
    assert all(p.grad is None for p in enc.layers[0].parameters())

    # Single-graph exact reference backward
    configure_gradcache_encoder_unfreezing(
        enc_ref,
        unfreeze_blocks=2,
        include_global_heads=True,
        include_clap2_l=True,
        include_acoustic_mrl=True,
        include_cf=True,
    )
    enc_ref.eval()
    taste_ref.train()
    all_ids = torch.arange(12, dtype=torch.long)
    u_f, u_s, u_a = store.read_batch(all_ids)
    f_in = u_f.float() * u_s[..., 1:2].float() + u_s[..., 0:1].float()
    out_all = enc_ref.forward_features(f_in, u_a.float(), return_teacher=False, include_cf=True)
    table = TrackAudioFeatures(
        stream_compact=out_all["stream_compact"].float(),
        trajectory=out_all["trajectory"].float(),
        dynamics_16=out_all["dynamics_16"].float(),
        stem_active=out_all["stem_active"].float(),
        global_acoustic=torch.cat([out_all[k].float() for k in GLOBAL_ACOUSTIC_HEAD_ORDER], dim=-1),
        acoustic_mrl_emb=out_all["acoustic_mrl_emb"].float(),
        cf_emb=out_all["cf_emb"].float(),
    )
    tout = taste_ref(
        table.gather_leading(batch["hist_item_idx"]),
        batch["hist_engagement"],
        batch["hist_mask"],
        cand_audio=table.gather_leading(batch["cand_item_idx"]),
    )
    loss_ref, _ = TasteXfmrLoss(TasteLossConfig())(
        tout, batch["pos_mask"], cand_valid_mask=batch["cand_valid_mask"], return_metrics=False
    )
    loss_ref.backward()

    assert abs(metrics["loss_taste"] - float(loss_ref.item())) < 1e-5
    for (n1, p1), (n2, p2) in zip(enc.named_parameters(), enc_ref.named_parameters(), strict=True):
        assert n1 == n2
        if p2.grad is None:
            assert p1.grad is None, f"unexpected grad on {n1}"
        else:
            assert p1.grad is not None, f"missing grad on {n1}"
            torch.testing.assert_close(p1.grad, p2.grad, atol=2e-4, rtol=2e-3)


def test_legacy_1536d_backward_compatibility_and_mismatch_fail_closed():
    # Case A: legacy encoder (no clap2_l head) + legacy 1536-d TasteXfmr
    enc_leg = _tiny_v231_encoder(use_clap2_l_head=False, cf_dim=256)
    taste_leg = _tiny_taste(global_acoustic_dim=1536, cf_dim=256)
    assert resolve_global_acoustic_head_order(taste_leg.cfg, enc_leg) == LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER

    store = _make_frontend_store(n_tracks=12)
    batch = _make_batch(n_tracks=12)
    cfg = GradCacheCoTrainConfig(u_static=12, micro_bs=4, anchor_weight=0.0, use_bf16=False)
    tr_leg = GradCacheCoTrainer(enc_leg, taste_leg, store, cfg, device="cpu", use_ema=False)
    m_leg = tr_leg.step(batch, step_optimizers=False, return_metrics=True)
    assert m_leg["global_head_order"] == list(LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER)
    assert torch.isfinite(torch.tensor(m_leg["loss_taste"]))
    assert m_leg["enc_grad_norm"] > 0.0

    # Case B: v2.3.1 encoder paired with legacy 1536-d TasteXfmr keeps clap2_l frozen
    enc_v231 = _tiny_v231_encoder(use_clap2_l_head=True, cf_dim=512)
    taste_leg512 = _tiny_taste(global_acoustic_dim=1536, cf_dim=512)
    assert resolve_global_acoustic_head_order(taste_leg512.cfg, enc_v231) == LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER
    tr_mix = GradCacheCoTrainer(enc_v231, taste_leg512, store, cfg, device="cpu", use_ema=False)
    assert "clap2_l_head" not in tr_mix.unfreeze_report["unfrozen_modules"]
    assert all(not p.requires_grad for p in enc_v231.clap2_l_head.parameters())
    m_mix = tr_mix.step(batch, step_optimizers=False, return_metrics=True)
    assert m_mix["global_head_order"] == list(LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER)

    # Case C: fail closed on mismatched global_acoustic_dim
    taste_bad = _tiny_taste(global_acoustic_dim=1999, cf_dim=512)
    with pytest.raises(ValueError, match="global_acoustic_dim=1999"):
        resolve_global_acoustic_head_order(taste_bad.cfg, enc_v231)


def test_step2_aux_regularizers_mutants_and_grad_flow():
    # 1. clap2_l cross-chunk consistency hinge
    torch.manual_seed(0)
    a = F.normalize(torch.randn(8, 960), dim=-1).requires_grad_(True)
    vm = torch.ones(8, dtype=torch.bool)
    l_same = clap2_l_chunk_consistency_loss(a, a.detach(), vm, target_spread=0.15)
    assert float(l_same.item()) == pytest.approx(0.0, abs=1e-6)

    b_far = F.normalize(a.detach() + 0.05 * torch.randn_like(a), dim=-1)
    l_far = clap2_l_chunk_consistency_loss(a, b_far, vm, target_spread=0.15)
    assert float(l_far.item()) > 0.05
    l_far.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all() and float(a.grad.abs().sum().item()) > 0.0

    # 2. VICReg covariance mutant: collapsed/duplicate heads > random isotropic heads
    n_vic = 256
    z_rand = F.normalize(torch.randn(n_vic, 32), dim=-1)
    z_rand_glob = torch.cat([F.normalize(torch.randn(n_vic, 32), dim=-1) for _ in range(4)], dim=-1)
    z_dup_vec = F.normalize(torch.randn(n_vic, 32), dim=-1)
    z_dup_glob = torch.cat([z_dup_vec, z_dup_vec, z_dup_vec, z_dup_vec], dim=-1)
    z_col_cf = F.normalize(torch.randn(1, 512).expand(n_vic, 512) + 1e-3 * torch.randn(n_vic, 512), dim=-1)
    z_iso_cf = F.normalize(torch.randn(n_vic, 512), dim=-1)

    cfg_aux = GradCacheCoTrainConfig(
        u_static=12,
        micro_bs=4,
        anchor_weight=0.0,
        clap2_l_chunk_consistency_weight=0.5,
        clap2_l_chunk_spread_target=0.15,
        cross_head_vicreg_cov_weight=0.2,
        cross_head_vicreg_var_weight=0.2,
        cf_koleo_weight=0.1,
        cf_var_weight=0.2,
    )
    vm_vic = torch.ones(n_vic, dtype=torch.bool)
    tot_vic = torch.tensor(float(n_vic))
    aux_good = compute_gradcache_aux_losses(
        {"global_acoustic": z_rand_glob, "acoustic_mrl_emb": z_rand, "cf_emb": z_iso_cf},
        vm_vic,
        global_head_order=GLOBAL_ACOUSTIC_HEAD_ORDER,
        global_head_dims=(32, 32, 32, 32),
        cfg=cfg_aux,
        total_valid_count=tot_vic,
    )
    aux_bad = compute_gradcache_aux_losses(
        {"global_acoustic": z_dup_glob, "acoustic_mrl_emb": z_rand, "cf_emb": z_col_cf},
        vm_vic,
        global_head_order=GLOBAL_ACOUSTIC_HEAD_ORDER,
        global_head_dims=(32, 32, 32, 32),
        cfg=cfg_aux,
        total_valid_count=tot_vic,
    )
    assert float(aux_bad["vicreg_cov"].item()) > float(aux_good["vicreg_cov"].item()) * 3.0
    assert float(aux_bad["cf_koleo"].item()) > float(aux_good["cf_koleo"].item()) + 1.0
    assert float(aux_bad["cf_var"].item()) > float(aux_good["cf_var"].item())

    # 3. End-to-end GradCacheCoTrainer step with all 3 Step 2 losses active + NaN mutant
    enc = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
    taste = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)
    store = _make_frontend_store(n_tracks=12)
    batch = _make_batch(n_tracks=12)
    pair_ref = F.normalize(torch.randn(12, 960), dim=-1)
    pair_vm = torch.ones(12, dtype=torch.bool)

    trainer = GradCacheCoTrainer(enc, taste, store, cfg_aux, device="cpu", use_ema=False)
    m = trainer.step(
        batch,
        clap2_l_pair_ref=pair_ref,
        pair_valid_mask=pair_vm,
        step_optimizers=True,
        return_metrics=True,
    )
    for k in ("loss_clap2_l_cons", "loss_vicreg_cov", "loss_vicreg_var", "loss_cf_koleo", "loss_cf_var", "loss_aux"):
        assert torch.isfinite(torch.tensor(m[k])), f"non-finite {k}"
        assert m[k] >= 0.0
    assert m["loss_clap2_l_cons"] > 0.0
    assert m["loss_vicreg_cov"] > 0.0
    assert m["loss_aux"] > 0.0
    assert m["loss_total"] == pytest.approx(m["loss_taste"] + m["loss_aux"], rel=1e-5, abs=1e-5)

    # Split helper sanity
    g2496 = torch.randn(4, 2496)
    parts = split_global_acoustic_heads(g2496, GLOBAL_ACOUSTIC_HEAD_ORDER, (512, 512, 512, 960))
    assert parts["clap2_l_emb"].shape == (4, 960)
    torch.testing.assert_close(parts["clap2_l_emb"], g2496[:, 1536:])

    # Fail-closed NaN mutant inside clap2_l_pair_ref
    pair_nan = pair_ref.clone()
    pair_nan[0, 0] = float("nan")
    with pytest.raises(GradCacheNaNError):
        trainer.step(batch, clap2_l_pair_ref=pair_nan, pair_valid_mask=pair_vm, step_optimizers=True)


# ---------------------------------------------------------------------------
# Gate #658 Blocker Regression Tests (1-5)
# ---------------------------------------------------------------------------


def _write_u8_frontend_dir(
    out_dir: Path,
    keys: list[str],
    feats_u8: torch.Tensor,
    lo_sc: torch.Tensor,
    aux_fp16: torch.Tensor,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    n, c, t = feats_u8.shape
    (out_dir / "frontend_feats_u8.bin").write_bytes(feats_u8.numpy().astype(np.uint8).tobytes())
    (out_dir / "frontend_scales_f32.bin").write_bytes(lo_sc.numpy().astype(np.float32).tobytes())
    (out_dir / "frontend_aux_fp16.bin").write_bytes(aux_fp16.numpy().astype(np.float16).tobytes())
    meta = {
        "n_channels": int(c),
        "n_frames": int(t),
        "aux_dim": int(aux_fp16.shape[-1]),
        "dtype": "uint8_per_channel",
        "scales_dtype": "float32",
        "keys": keys,
        "present_keys": keys,
    }
    (out_dir / "frontend_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return out_dir


def test_blocker1_step1_causal22k_ckpt_compat_and_nan_fail_closed(tmp_path: Path):
    enc = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
    enc_path = save_v2_checkpoint(tmp_path / "enc.pt", model=enc, step=12, stage="stage2")

    taste = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)
    # Mock exact Step 1 causal22k schema: `config`, `selected_step`, `selected_source`, `model_state`
    s1_ckpt_path = tmp_path / "causal22k_base_best_ema.pt"
    torch.save(
        {
            "config": taste.cfg.to_dict(),
            "model_state": taste.state_dict(),
            "selected_step": 1190,
            "selected_source": "best_ema",
            "total_steps": 1500,
        },
        s1_ckpt_path,
    )
    _enc_l, taste_l, meta = load_models_for_cotrain(
        encoder_ckpt=enc_path,
        tastexfmr_ckpt=s1_ckpt_path,
        use_encoder_ema=False,
        use_tastexfmr_ema=True,
    )
    assert meta["tastexfmr_step"] == 1190
    assert meta["tastexfmr_cfg_key"] == "config"
    assert meta["tastexfmr_used_ema"] is True
    for k, v in taste.state_dict().items():
        torch.testing.assert_close(taste_l.state_dict()[k], v)

    # Also accept ema_state-only checkpoint (no model_state)
    ema_only_path = tmp_path / "ema_only.pt"
    torch.save(
        {
            "config": taste.cfg.to_dict(),
            "ema_state": {"shadow": {k: v.clone() for k, v in taste.state_dict().items()}},
            "selected_step": 77,
        },
        ema_only_path,
    )
    _enc_e, taste_e, meta_e = load_models_for_cotrain(
        encoder_ckpt=enc_path,
        tastexfmr_ckpt=ema_only_path,
        use_encoder_ema=False,
        use_tastexfmr_ema=True,
    )
    assert meta_e["tastexfmr_step"] == 77
    assert meta_e["tastexfmr_used_ema"] is True
    for k, v in taste.state_dict().items():
        torch.testing.assert_close(taste_e.state_dict()[k], v)

    # Non-finite weight mutant must fail closed
    bad_state = {k: v.clone() for k, v in taste.state_dict().items()}
    first_fp_key = next(k for k, v in bad_state.items() if v.is_floating_point())
    bad_state[first_fp_key].fill_(float("nan"))
    bad_path = tmp_path / "bad_nan.pt"
    torch.save({"config": taste.cfg.to_dict(), "model_state": bad_state, "selected_step": 1}, bad_path)
    with pytest.raises(ValueError, match="non-finite"):
        load_models_for_cotrain(encoder_ckpt=enc_path, tastexfmr_ckpt=bad_path, use_encoder_ema=False)

    # Read-only smoke check against real Step 1 causal22k checkpoint when present
    real_s1 = REPO_ROOT / "outputs/step1_causal22k/train_base_cold22k_15m/causal22k_base_best_ema.pt"
    if real_s1.is_file():
        raw = torch.load(real_s1, map_location="cpu", weights_only=False)
        assert "config" in raw and "selected_step" in raw and "model_state" in raw
        cfg_r = TasteXfmrConfig(**raw["config"])
        m_r = UserTasteTransformer(cfg_r)
        m_r.load_state_dict(raw["model_state"])
        assert cfg_r.global_acoustic_dim == 2496


def test_blocker2_clap2_l_multichunk_pair_live_and_fail_closed(tmp_path: Path):
    n_tracks = 12
    base_keys = [f"t{i:03d}" for i in range(n_tracks)]
    store_c0 = _make_frontend_store(n_tracks=n_tracks)
    # Build genuinely different chunk 1 & chunk 2 tensors
    g = torch.Generator().manual_seed(909)
    f_all = []
    l_all = []
    a_all = []
    all_keys: list[str] = []
    for i, bk in enumerate(base_keys):
        for c_idx in range(3):
            all_keys.append(f"{bk}__c{c_idx}")
            f_all.append(torch.randint(0, 256, (1, 240, 48), generator=g, dtype=torch.uint8))
            lo = torch.randn((1, 240, 1), generator=g) * 0.2
            sc = (torch.rand((1, 240, 1), generator=g) * 0.05 + 0.01) / 255.0
            l_all.append(torch.cat([lo, sc], dim=-1))
            a_all.append(torch.randn((1, 48, 4), generator=g) * 0.1)
    mc_dir = _write_u8_frontend_dir(
        tmp_path / "mc_frontend",
        all_keys,
        torch.cat(f_all, dim=0),
        torch.cat(l_all, dim=0),
        torch.cat(a_all, dim=0),
    )

    with AlignedFrontendStore([mc_dir], ordered_track_ids=base_keys, io_workers=4) as mc_store:
        assert mc_store.has_multichunk
        assert mc_store.n_items_with_pair == n_tracks
        f1, s1, a1 = mc_store.read_batch(torch.arange(n_tracks))
        f2, _s2, _a2, pvm = mc_store.read_pair_batch(torch.arange(n_tracks), seed=0)
        assert bool(pvm.all())
        assert not torch.equal(f1, f2), "second chunk must differ from primary chunk"

        # Verify async submit_read_batch returns identical data with zero race
        futs = [mc_store.submit_read_batch(torch.arange(n_tracks)) for _ in range(3)]
        for fut in futs:
            fa, sa, aa = fut.result()
            torch.testing.assert_close(fa, f1)
            torch.testing.assert_close(sa, s1)
            torch.testing.assert_close(aa, a1)

        enc = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
        taste = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)
        batch = _make_batch(n_tracks=n_tracks)

        # Live 2nd-chunk paired forward using clap2_l_pair_k=8 (< u_static=12 -> exercises padded tail safety!)
        cfg = GradCacheCoTrainConfig(
            u_static=12,
            micro_bs=4,
            anchor_weight=0.0,
            use_bf16=False,
            clap2_l_chunk_consistency_weight=0.5,
            clap2_l_chunk_spread_target=0.01,
            clap2_l_pair_k=8,
        )
        tr_live = GradCacheCoTrainer(enc, taste, mc_store, cfg, device="cpu", use_ema=False)
        m = tr_live.step(batch, step_optimizers=False, return_metrics=True)
        assert m["loss_clap2_l_cons"] > 0.0
        assert torch.isfinite(torch.tensor(m["loss_clap2_l_cons"]))
        assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in enc.clap2_l_head.parameters())

        # Fail-closed: all-False pair_valid_mask must raise ValueError
        with pytest.raises(ValueError, match="0 valid pairs"):
            tr_live.step(
                batch,
                clap2_l_pair_ref=F.normalize(torch.randn(12, 960), dim=-1),
                pair_valid_mask=torch.zeros(12, dtype=torch.bool),
                step_optimizers=False,
            )

    # Fail-closed: clap2_l_chunk_consistency_weight > 0 with NO pair source must raise ValueError
    enc2 = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
    taste2 = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)
    cfg_nopair = GradCacheCoTrainConfig(
        u_static=12, micro_bs=4, anchor_weight=0.0, use_bf16=False, clap2_l_chunk_consistency_weight=0.5
    )
    tr_nopair = GradCacheCoTrainer(enc2, taste2, store_c0, cfg_nopair, device="cpu", use_ema=False)
    with pytest.raises(ValueError, match="second-chunk source"):
        tr_nopair.step(_make_batch(n_tracks=n_tracks), step_optimizers=False)


def test_blocker3_pass2_aux_micro_bs_4_vs_12_exact_grad_equivalence():
    """Exactness test: ALL aux weights enabled (clap2_l_cons, VICReg, CF KoLeo) -> micro_bs=4 == micro_bs=12 == single-graph."""
    enc_base = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
    taste_base = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)
    store = _make_frontend_store(n_tracks=12)
    batch = _make_batch(n_tracks=12)
    torch.manual_seed(777)
    pair_ref = F.normalize(torch.randn(12, 960), dim=-1)
    pair_vm = torch.tensor([True] * 10 + [False, False], dtype=torch.bool)

    common_aux = {
        "u_static": 12,
        "encoder_unfreeze_blocks": 2,
        "anchor_weight": 0.0,
        "use_bf16": False,
        "use_compile": False,
        "clap2_l_chunk_consistency_weight": 0.4,
        "clap2_l_chunk_spread_target": 0.05,
        "cross_head_vicreg_cov_weight": 0.3,
        "cross_head_vicreg_var_weight": 0.2,
        "cf_koleo_weight": 0.15,
        "cf_var_weight": 0.2,
    }

    enc_4, taste_4 = copy.deepcopy(enc_base), copy.deepcopy(taste_base)
    tr_4 = GradCacheCoTrainer(
        enc_4, taste_4, store, GradCacheCoTrainConfig(micro_bs=4, **common_aux), device="cpu", use_ema=False
    )
    m_4 = tr_4.step(batch, clap2_l_pair_ref=pair_ref, pair_valid_mask=pair_vm, step_optimizers=False, return_metrics=True)

    enc_12, taste_12 = copy.deepcopy(enc_base), copy.deepcopy(taste_base)
    tr_12 = GradCacheCoTrainer(
        enc_12, taste_12, store, GradCacheCoTrainConfig(micro_bs=12, **common_aux), device="cpu", use_ema=False
    )
    m_12 = tr_12.step(batch, clap2_l_pair_ref=pair_ref, pair_valid_mask=pair_vm, step_optimizers=False, return_metrics=True)

    for k in ("loss_taste", "loss_clap2_l_cons", "loss_vicreg_cov", "loss_vicreg_var", "loss_cf_koleo", "loss_cf_var", "loss_aux", "loss_total"):
        assert m_4[k] == pytest.approx(m_12[k], rel=1e-5, abs=1e-6), f"mismatch on {k}: {m_4[k]} vs {m_12[k]}"
        if k != "loss_cf_var":
            assert m_4[k] > 0.0, f"expected positive {k}"

    for (n1, p1), (n2, p2) in zip(enc_4.named_parameters(), enc_12.named_parameters(), strict=True):
        assert n1 == n2
        if p2.grad is None:
            assert p1.grad is None, f"unexpected grad on {n1}"
        else:
            assert p1.grad is not None, f"missing grad on {n1}"
            torch.testing.assert_close(p1.grad, p2.grad, atol=2e-5, rtol=2e-4)

    for (n1, p1), (n2, p2) in zip(taste_4.named_parameters(), taste_12.named_parameters(), strict=True):
        assert n1 == n2
        if p2.grad is None:
            assert p1.grad is None
        else:
            assert p1.grad is not None
            torch.testing.assert_close(p1.grad, p2.grad, atol=2e-5, rtol=2e-4)


def test_blocker4_mfu_gate_hf_budget_and_causal22k_csr_loader(tmp_path: Path):
    # 1. GPU_PEAK_BF16_TFLOPS coverage
    for k in ("H100", "A100", "G4", "RTX PRO 6000", "L4", "V6E1"):
        assert k in GPU_PEAK_BF16_TFLOPS and GPU_PEAK_BF16_TFLOPS[k] > 0.0

    # 2. MFU preflight gate stage breakdown + fail-closed min_mfu_pct check
    enc = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
    taste = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)
    store = _make_frontend_store(n_tracks=12)
    batch = _make_batch(n_tracks=12)
    tr = GradCacheCoTrainer(
        enc, taste, store, GradCacheCoTrainConfig(u_static=12, micro_bs=4, anchor_weight=0.0, use_bf16=False), device="cpu", use_ema=True
    )
    rep = run_mfu_preflight_gate(
        tr,
        lambda: batch,
        batch_size=2,
        hist_len=4,
        n_candidates=4,
        warmup_steps=0,
        measure_steps=1,
        min_mfu_pct=0.0,
    )
    assert rep["status"] == "PASS"
    assert set(rep["stage_timings_ms"].keys()) == {"h2d_ms", "pass1_ms", "pass2_ms", "pass3_ms", "opt_ms", "step_ms"}
    assert rep["est_step_flops"] > 0.0
    with pytest.raises(RuntimeError, match="MFU gate FAILED"):
        run_mfu_preflight_gate(
            tr,
            lambda: batch,
            batch_size=2,
            hist_len=4,
            n_candidates=4,
            warmup_steps=0,
            measure_steps=1,
            min_mfu_pct=99.99,
            peak_tflops_override=1000.0,
            enforce_on_cpu=True,
        )

    # 3. HF storage budget check (< 90 GiB ok, >= 90 GiB fail closed)
    ok_api = SimpleNamespace(list_repo_tree=lambda **kw: [SimpleNamespace(size=10 * 1024 ** 3)])
    full_api = SimpleNamespace(list_repo_tree=lambda **kw: [SimpleNamespace(size=89 * 1024 ** 3)])
    assert check_hf_storage_budget("hisamiii/eigenrhythm-cache", max_gib=90.0, extra_bytes=1024, api=ok_api) < 90.0
    with pytest.raises(RuntimeError, match="HF storage guard"):
        check_hf_storage_budget("hisamiii/eigenrhythm-cache", max_gib=90.0, extra_bytes=2 * 1024 ** 3, api=full_api)

    # 4. Synthetic lb_causal22k_csr_v1 shard loader + zero-leakage fail-closed check
    csr_dir = tmp_path / "csr_shards"
    csr_dir.mkdir()
    u_ptr = np.array([0, 6, 12, 18, 24], dtype=np.int64)
    u_split = np.array([0, 0, 0, 1], dtype=np.uint8)
    item_idx = np.array([
        0, 1, 2, 3, 4, 5,
        1, 2, 3, 4, 5, 6,
        2, 3, 4, 5, 6, 7,
        0, 1, 2, 3, 8, 9,
    ], dtype=np.int32)
    artist_id = np.array([
        0, 1, 2, 3, 4, 5,
        1, 2, 3, 4, 5, 6,
        2, 3, 4, 5, 6, 7,
        0, 1, 2, 3, 9, 10,
    ], dtype=np.int32)
    np.save(csr_dir / "user_ptr.npy", u_ptr)
    np.save(csr_dir / "user_split.npy", u_split)
    np.save(csr_dir / "item_idx.npy", item_idx)
    np.save(csr_dir / "artist_id.npy", artist_id)
    np.save(csr_dir / "completion.npy", np.ones(len(item_idx), dtype=np.float16))
    np.save(csr_dir / "delta_prev_sec.npy", np.full(len(item_idx), 180.0, dtype=np.float32))
    np.save(csr_dir / "session_boundary.npy", np.zeros(len(item_idx), dtype=np.uint8))
    np.save(csr_dir / "timestamp.npy", np.arange(len(item_idx), dtype=np.int64) * 200)
    manifest = {
        "schema_version": "lb_causal22k_csr_v1",
        "leakage_audit": {
            "zero_overlap_verified": True,
            "final_test_user_overlap_train": 0,
            "final_test_unseen_artist_overlap_all_kept": 0,
            "blocked_track_overlap_all_kept": 0,
        },
    }
    (csr_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    sampler = Causal22kCSRBatchSampler(csr_dir, n_catalog_items=12, batch_size=2, hist_len=5, n_candidates=4, seed=7)
    assert len(sampler) == 3
    cb = sampler.next_batch()
    assert cb["hist_item_idx"].shape == (2, 5)
    assert cb["cand_item_idx"].shape == (2, 4)
    assert bool(cb["pos_mask"][:, 0].all())
    assert int(cb["cand_item_idx"].max().item()) < 12

    manifest["leakage_audit"]["zero_overlap_verified"] = False
    (csr_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero_overlap_verified"):
        Causal22kCSRBatchSampler(csr_dir, n_catalog_items=12, batch_size=2, hist_len=5, n_candidates=4, seed=7)


def test_blocker5_trainable_only_ema_unit_norm_guard_and_eval_mutant_assert():
    # 1. enc_ema is CFOnlyModelEMA tracking strictly requires_grad=True params
    enc = _tiny_v231_encoder(use_clap2_l_head=True, clap2_l_dim=960, cf_dim=512)
    taste = _tiny_taste(global_acoustic_dim=2496, cf_dim=512)
    store = _make_frontend_store(n_tracks=12)
    tr = GradCacheCoTrainer(
        enc, taste, store, GradCacheCoTrainConfig(u_static=12, micro_bs=4, anchor_weight=0.0, use_bf16=False), device="cpu", use_ema=True
    )
    assert isinstance(tr.enc_ema, CFOnlyModelEMA)
    req_grad_names = {n for n, p in enc.named_parameters() if p.requires_grad}
    assert set(tr.enc_ema.shadow.keys()) == req_grad_names
    assert not any(k.startswith("layers.0.") for k in tr.enc_ema.shadow.keys())

    # 2. clap2_l unit-norm & finiteness guard
    good = F.normalize(torch.randn(16, 960), dim=-1).numpy().astype(np.float16)
    n_min, n_max = validate_unit_norm_finite_array(good, label="good")
    assert 0.99 <= n_min <= n_max <= 1.01

    bad_nan = good.copy()
    bad_nan[3, 5] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_unit_norm_finite_array(bad_nan, label="bad_nan")

    bad_scale = (good.astype(np.float32) * 2.0).astype(np.float16)
    with pytest.raises(ValueError, match="unit-norm"):
        validate_unit_norm_finite_array(bad_scale, label="bad_scale")

    # 3. Verify fail-closed assert & bf16 check exist in eval_causal22k_vs_4t.py
    eval_src = (REPO_ROOT / "scripts/eval_causal22k_vs_4t.py").read_text(encoding="utf-8")
    assert "assert ok_p6 and ok_ug" in eval_src
    assert "torch.cuda.is_bf16_supported()" in eval_src

    # 4. Verify foreach=(not is_xla_device) & cudagraph_mark_step_begin in gradcache_cotrain.py
    gc_src = (REPO_ROOT / "src/eigenrhythm/taste_xfmr/gradcache_cotrain.py").read_text(encoding="utf-8")
    assert "foreach=use_foreach_clip" in gc_src
    assert "use_foreach_clip = not is_xla_device(self.device)" in gc_src
    assert "cudagraph_mark_step_begin" in gc_src
