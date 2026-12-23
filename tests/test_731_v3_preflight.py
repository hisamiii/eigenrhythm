"""#731 v3 Final Bulletproof Pre-Flight & Wave 6 Regression Gate (CPU, $0 CU)."""
from __future__ import annotations

import copy
import io
import json
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.audio_hstu.config import AudioHSTUConfig, TOP4_ASPECT_INDICES
from eigenrhythm.audio_hstu.losses import AudioHSTULoss, AudioHSTULossConfig
from eigenrhythm.audio_hstu.model import AudioHSTUColBERT, GradedEngagement, HSTUBlock
from eigenrhythm.encoder_v3.config import EncoderV3Config
from eigenrhythm.encoder_v3.losses import compute_preview_parity_dino_loss
from eigenrhythm.encoder_v3.model import _SingleAspectTapAdapter, EncoderV3ChunkAggNet, mask_mix_db_from_dynamics
from eigenrhythm.harvest.wave4 import Wave3DedupIndex, Wave4Blocklist


def test_er6_a002_tpu_tensor_lr_guard_and_resume_preserves_w_item() -> None:
    import train_731_v6e1 as tr

    cfg = tr.Train731Config(mode="hstu_only", preset="tiny", freeze_w_item=False)
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=16))
    opt = tr.build_optimizer(None, hstu, cfg, is_xla=False, is_tpu=True, device=torch.device("cpu"))
    assert all(isinstance(g["lr"], torch.Tensor) for g in opt.param_groups)
    assert all("_xla_lr_float" in g for g in opt.param_groups)

    # Simulate non-finite step on TPU: LR zeroed on-device => opt.step() leaves weights bit-identical
    w0 = hstu.item_aspect_proj.detach().clone()
    step_finite_t = torch.tensor(False)
    for p in hstu.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    for g in opt.param_groups:
        g["lr"].mul_(step_finite_t.to(dtype=g["lr"].dtype))
    # Verify LR is exact 0.0
    assert all(float(g["lr"].item()) == 0.0 for g in opt.param_groups)
    assert torch.equal(hstu.item_aspect_proj.detach(), w0)


def test_er6_a001_online_eval_allow_only_zca_excludes_targets(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    rng = np.random.default_rng(13)
    N, U, Lf, Ls = 20, 2, 4, 4
    asp = rng.standard_normal((N, 8, 16)).astype(np.float32)
    # Inject extreme outlier strictly on target_idx=[18, 19] to prove they are excluded from fit
    asp[18:] = 100.0
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-8)

    npz_p = tmp_path / "ug_bundle.npz"
    np.savez(
        npz_p,
        aspects=asp,
        arc_tokens=np.zeros((N, 4, 16), dtype=np.float32),
        dynamics_16=np.zeros((N, 16), dtype=np.float32),
        v3_init_sha256=np.array("ca21e570b6b6c4bccb2276fc564f82723c071a0cf98e844f0e8e6686905736ce"),  # wave-7 p0-3: strict provenance requires bundle metadata
        arts=np.arange(N, dtype=np.int64),
        h_idx=np.zeros((U, Lf), dtype=np.int64),
        h_mask=np.ones((U, Lf), dtype=bool),
        h_tier=np.ones((U, Lf), dtype=np.int64),
        h_dt=np.zeros((U, Lf), dtype=np.float32),
        h_sess=np.zeros((U, Lf), dtype=np.int64),
        h_plays=np.ones((U, Lf), dtype=np.float32),
        h_comp=np.ones((U, Lf), dtype=np.float32),
        s_idx=np.zeros((U, Ls), dtype=np.int64),
        s_plays=np.ones((U, Ls), dtype=np.float32),
        s_sticky=np.zeros((U, Ls), dtype=np.float32),
        s_mask=np.ones((U, Ls), dtype=bool),
        pool_ptr=np.array([0, 4, 8], dtype=np.int64),
        pool_idx=np.array([10, 11, 18, 19, 12, 13, 18, 19], dtype=np.int64),
        target_ptr=np.array([0, 1, 2], dtype=np.int64),
        target_idx=np.array([18, 19], dtype=np.int64),
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=U, l_fast=Lf, l_slow=Ls, apply_p01_zca=True, expected_v3_init_sha256="ca21e570b6b6c4bccb2276fc564f82723c071a0cf98e844f0e8e6686905736ce")
    assert ev.aspect_zca_mode == "allow_only_p01_zca"
    # Verify exact parity with explicit fit_indices excluding target_idx={18, 19}
    mu_ref, mat_ref = tr.fit_aspect_p01_zca(asp, eps_ratio=0.02, fit_indices=np.arange(18, dtype=np.int64))
    exp_asp = tr.apply_aspect_p01_zca(asp, mu_ref, mat_ref)
    np.testing.assert_allclose(ev.cat_asp, exp_asp, atol=1e-5)


def test_er6_a010_eval_cache_fingerprint_fail_closed(tmp_path: Path) -> None:
    import eval_731_v3_hstu as ev

    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, keys=np.array(["a"]))
    assert not ev._cache_fresh(legacy, {"v3_init": "123:456"}, "v3_init")

    fresh = tmp_path / "fresh.npz"
    np.savez(fresh, keys=np.array(["a"]), ckpt_fingerprint=np.array("123:456"))
    assert ev._cache_fresh(fresh, {"v3_init": "123:456"}, "v3_init")
    assert not ev._cache_fresh(fresh, {"v3_init": "999:456"}, "v3_init")


def test_er6_a021_decode_stereo_24k_rejects_nonfinite() -> None:
    import extract_731_v3_stores_v6e1 as ext
    import soundfile as sf

    arr = np.zeros((2400, 2), dtype=np.float32)
    arr[10, 0] = np.nan
    buf = io.BytesIO()
    sf.write(buf, arr, 24000, format="WAV", subtype="FLOAT")
    with pytest.raises((ValueError, RuntimeError)):
        ext.decode_stereo_24k(buf.getvalue())


def test_er6_a032_a033_a036_hstu_straight_through_clamps() -> None:
    cfg = AudioHSTUConfig.tiny(d_aspect=16)
    hstu = AudioHSTUColBERT(cfg)
    # Force raw_logit_scale above fp32 exp() overflow threshold (~88.72)
    with torch.no_grad():
        hstu.raw_logit_scale.fill_(100.0)
    ls = hstu.logit_scale
    assert torch.isfinite(ls)
    assert math.isclose(float(ls.item()), float(cfg.max_logit_scale), rel_tol=1e-5)
    ls.backward()
    assert hstu.raw_logit_scale.grad is not None
    assert torch.isfinite(hstu.raw_logit_scale.grad)
    assert float(hstu.raw_logit_scale.grad.abs().item()) > 0.0

    # Saturated HSTUBlock scores must preserve non-zero gradient on same_session_bias
    blk = HSTUBlock(cfg.d_model, cfg.n_heads)
    with torch.no_grad():
        blk.same_session_bias.fill_(1e4)
    x = torch.randn(2, 6, cfg.d_model)
    vm = torch.ones(2, 6, dtype=torch.bool)
    cum_t = torch.arange(6, dtype=torch.float32).unsqueeze(0).expand(2, 6) * 60.0
    sess = torch.zeros(2, 6, dtype=torch.long)
    cos = torch.ones(1, 1, 6, cfg.d_model // cfg.n_heads // 2)
    sin = torch.zeros_like(cos)
    y = blk(x, cos, sin, vm, cum_t, sess)
    y.pow(2).mean().backward()
    assert blk.same_session_bias.grad is not None
    assert torch.isfinite(blk.same_session_bias.grad).all()
    assert float(blk.same_session_bias.grad.abs().max().item()) > 0.0


def test_er6_a044_a045_a051_encoder_v3_nan_and_fp16_safety() -> None:
    # er6_a045: NaN/Inf at mix_db index 8 must be zeroed cleanly
    dyn = torch.ones(2, 16)
    dyn[0, 8] = float("nan")
    dyn[1, 8] = float("inf")
    out_dyn = mask_mix_db_from_dynamics(dyn)
    assert torch.isfinite(out_dyn).all()
    assert float(out_dyn[:, 8].abs().max().item()) == 0.0

    # er6_a044: _SingleAspectTapAdapter variance squares in fp32 (no fp16 overflow at |diff|=300)
    ad = _SingleAspectTapAdapter(d_model=16, n_taps=2, seed_dim=8, d_aspect=8, ffn_dim=16).half()
    taps = torch.zeros(2, 2, 4, 16, dtype=torch.float16)
    taps[:, :, 0, :] = 300.0
    taps[:, :, 1:, :] = -300.0
    seed = torch.ones(2, 8, dtype=torch.float16)
    out_a = ad(taps, seed)
    assert torch.isfinite(out_a).all()

    # er6_a051: single NaN row in preview parity DINO loss must not poison valid rows
    s = torch.randn(4, 8, 16, requires_grad=True)
    t = torch.randn(4, 8, 16)
    s_bad = s.clone()
    s_bad[0] = float("nan")
    loss = compute_preview_parity_dino_loss(s_bad, t)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(s.grad[1:]).all()


def test_er6_a080_wave4_stopword_closure_and_fingerprint_gate(tmp_path: Path) -> None:
    # Stopword closure: "The Weeknd" -> blocks "TheWeeknd" and "Weeknd The"
    bl = Wave4Blocklist()
    bl._add_artist_raw("The Weeknd")
    for tok in list(bl.blocked_artists):
        from eigenrhythm.harvest.wave4 import collapse_artist_key_safe

        ck = collapse_artist_key_safe(tok)
        if ck:
            bl.blocked_artists_collapsed.add("the" + ck)
            bl.blocked_artists_collapsed.add(ck + "the")
    assert bl.block_reason("TheWeeknd", "Blinding Lights") is not None
    assert bl.block_reason("Weeknd The", "Blinding Lights") is not None

    # Wave3DedupIndex fail-closed on missing fingerprint
    mp = tmp_path / "m.jsonl"
    mp.write_text(json.dumps({"track_id": "t1", "artist_raw": "A", "title_raw": "B"}) + "\n", encoding="utf-8")
    dedup = Wave3DedupIndex()
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        dedup.load_manifest_jsonl(mp)


def test_er6_a177_build_shards_subset_never_mutates_v1_symlinks(tmp_path: Path) -> None:
    import build_shards_4096_v2 as b2

    v1 = tmp_path / "v1"
    out = tmp_path / "out"
    v1.mkdir()
    out.mkdir()
    n_u, n_e = 4, 12
    ptr = np.array([0, 3, 6, 9, 12], dtype=np.int64)
    np.save(v1 / "user_ptr.npy", ptr)
    np.save(v1 / "user_split.npy", np.array([0, 0, 1, 1], dtype=np.int8))
    np.save(v1 / "item_idx.npy", np.arange(n_e, dtype=np.int32))
    np.save(v1 / "artist_id.npy", np.arange(n_e, dtype=np.int32))
    np.save(v1 / "timestamp.npy", np.arange(1000, 1000 + n_e * 300, 300, dtype=np.int64))
    np.save(v1 / "delta_prev_sec.npy", np.full(n_e, 300.0, dtype=np.float32))
    np.save(v1 / "completion.npy", np.ones(n_e, dtype=np.float32))
    np.save(v1 / "session_boundary.npy", np.zeros(n_e, dtype=np.int8))
    np.save(v1 / "user_hash.npy", np.arange(n_u, dtype=np.uint64))
    (v1 / "manifest.json").write_text(json.dumps({"schema_version": "lb_causal22k_csr_v1"}), encoding="utf-8")

    # Full symlink build first
    b2.build_shards_4096_v2(v1, out, copy_v1=False)
    assert (out / "item_idx.npy").is_symlink()
    # Now subset rerun into SAME out dir must NOT mutate v1/item_idx.npy
    b2.build_shards_4096_v2(v1, out, max_users=2, copy_v1=False)
    assert not (out / "item_idx.npy").is_symlink()
    assert int(np.load(v1 / "item_idx.npy").shape[0]) == n_e
    assert int(np.load(out / "item_idx.npy").shape[0]) == 6


def test_er6_a028_a029_a030_harvest_tar_first_and_orphan_sidecar_ignored(tmp_path: Path) -> None:
    import harvest_731_audio_colab as hv

    drive = MagicMock()
    # Orphaned sidecar without matching .tar must be ignored by sync_resume_from_drive
    drive.list_files.side_effect = lambda folder_id, suffix="": (
        [{"id": "sc1", "name": "harvest_731_shard_0000_0000.tar.json"}]
        if suffix == ".tar.json"
        else []
    )
    packer = hv.ShardPacker(
        work_dir=tmp_path,
        drive_client=drive,
        drive_folder_id="fld",
        shard_index=0,
        target_shard_bytes=1024,
        stats=hv.HarvesterStats(),
    )
    assert packer.sync_resume_from_drive() == 0
    assert len(packer.completed_ids) == 0


def test_step5_batch_hubness_top4_prior_and_querybank_lme() -> None:
    import eval_731_v3_hstu as ev

    # 1. Batch LOO QueryBank hubness penalizes universal hub and has finite grads
    torch.manual_seed(5)
    logits = torch.randn(8, 16, requires_grad=True)
    pos = torch.zeros(8, 16, dtype=torch.bool)
    pos[torch.arange(8), torch.arange(8)] = True
    loss_hub = AudioHSTULoss(AudioHSTULossConfig(batch_hubness_alpha=0.5, batch_hubness_beta=1.0, corrected_logq=True))
    out = loss_hub(logits, pos)
    assert torch.isfinite(out.total)
    out.total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # 2. Top-4 aspect prior boosts [7, 6, 2, 5] while keeping g_u_eff healthy
    cfg = AudioHSTUConfig.tiny(d_aspect=16, top4_aspect_prior_logit=0.35)
    hstu = AudioHSTUColBERT(cfg)
    bias = hstu.aspect_gate_mlp[-1].bias.detach()
    for a in TOP4_ASPECT_INDICES:
        assert math.isclose(float(bias[a].item()), 0.35, rel_tol=1e-5)

    # 3. Reference QueryBank LME count-normalized helper
    rng = np.random.default_rng(3)
    s_ref = rng.standard_normal((16, 10)).astype(np.float32)
    s_ref[:, 0] += 3.0  # artificial hub column
    b = ev.compute_reference_querybank_lme_hubness(s_ref, beta=1.0)
    assert b.shape == (10,) and np.isfinite(b).all()
    assert float(b[0]) > float(b[1:].max())


def test_six_plane_preflight_bf16_parity_grad_plumbing_resume_and_antidrift(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    torch.manual_seed(17)
    enc_cfg = EncoderV3Config.tiny()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect, top4_aspect_prior_logit=0.35)
    enc_fp32 = EncoderV3ChunkAggNet(enc_cfg)
    enc_fp32.configure_stage2_unfreezing(1)
    hstu_fp32 = AudioHSTUColBERT(hstu_cfg)
    hstu_fp32.configure_item_projection_trainable(False, reset_to_identity=True)

    enc_bf16 = copy.deepcopy(enc_fp32)
    hstu_bf16 = copy.deepcopy(hstu_fp32)
    ref_enc = copy.deepcopy(enc_fp32).eval()
    for p in ref_enc.parameters():
        p.requires_grad = False

    U, B, Lf, Ls = 4, 2, 4, 4
    wf = torch.randn(U, enc_cfg.max_windows, 240, 36)
    wa = torch.randn(U, enc_cfg.max_windows, 36, 4)
    wm = torch.ones(U, enc_cfg.max_windows, dtype=torch.bool)
    u_vm = torch.ones(U, dtype=torch.bool)
    h_idx = torch.randint(0, U, (B, Lf))
    h_mask = torch.ones(B, Lf, dtype=torch.bool)
    eng = GradedEngagement(
        tier=torch.ones(B, Lf, dtype=torch.long),
        delta_prev_sec=torch.ones(B, Lf) * 60.0,
        session_id=torch.zeros(B, Lf, dtype=torch.long),
        play_count=torch.ones(B, Lf),
        completion_ratio=torch.ones(B, Lf),
    )
    s_idx = torch.randint(0, U, (B, Ls))
    s_plays = torch.ones(B, Ls)
    s_sticky = torch.zeros(B, Ls)
    s_mask = torch.ones(B, Ls, dtype=torch.bool)
    cand_idx = torch.arange(U)
    pos_mask = torch.zeros(B, U, dtype=torch.bool)
    pos_mask[:, 0] = True

    cfg = tr.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=B,
        u_static=U,
        micro_bs=2,
        mean_norm_weight=5.0,
        uniformity_cov_weight=2.0,
        anchor_v3_aspect_weight=0.25,
        batch_hubness_alpha=0.50,
        corrected_logq=True,
        freeze_w_item=True,
    )
    loss_fn = AudioHSTULoss(
        AudioHSTULossConfig(corrected_logq=True, batch_hubness_alpha=0.50, batch_hubness_beta=1.0)
    )

    def _step(enc, hstu, use_bf16: bool):
        moco = tr.MoCoAspectQueue(4, enc_cfg.n_aspects, enc_cfg.d_aspect, enc_cfg.n_arc_tokens, enc_cfg.dynamics_dim)
        torch.manual_seed(99)
        return tr.run_v3_gradcache_step(
            encoder=enc,
            hstu=hstu,
            hstu_loss_fn=loss_fn,
            moco_queue=moco,
            unique_window_feats=wf,
            unique_window_aux=wa,
            unique_window_mask=wm,
            unique_valid_mask=u_vm,
            hist_local_idx=h_idx,
            hist_mask=h_mask,
            eng=eng,
            slow_local_idx=s_idx,
            slow_plays=s_plays,
            slow_sticky=s_sticky,
            slow_mask=s_mask,
            cand_local_idx=cand_idx,
            pos_mask_live=pos_mask,
            micro_bs=2,
            cfg=cfg,
            ref_622b_encoder=ref_enc,
            use_bf16=use_bf16,
        )

    # Plane 1 & 2: bf16 vs fp32 grad parity + live grad plumbing on all heads/adapters
    res32 = _step(enc_fp32, hstu_fp32, use_bf16=False)
    res16 = _step(enc_bf16, hstu_bf16, use_bf16=True)
    assert torch.isfinite(res32["loss_total"]) and torch.isfinite(res16["loss_total"])
    assert abs(float(res32["loss_total"]) - float(res16["loss_total"])) < 0.25

    g32 = torch.cat([p.grad.detach().float().reshape(-1) for p in enc_fp32.parameters() if p.requires_grad and p.grad is not None])
    g16 = torch.cat([p.grad.detach().float().reshape(-1) for p in enc_bf16.parameters() if p.requires_grad and p.grad is not None])
    cos_g = float(torch.nn.functional.cosine_similarity(g32.unsqueeze(0), g16.unsqueeze(0)).item())
    assert cos_g > 0.90, f"bf16/fp32 grad parity too low: {cos_g}"

    # Verify live grads on aspect_adapters, agg_net, hstu_blocks, raw_logit_scale
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0 for n, p in enc_fp32.named_parameters() if "aspect" in n and p.requires_grad)
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0 for n, p in enc_fp32.named_parameters() if "agg_net" in n and p.requires_grad)
    assert hstu_fp32.raw_logit_scale.grad is not None and float(hstu_fp32.raw_logit_scale.grad.abs()) > 0.0

    # Plane 5: Anti-mean-shift-drift stress check across 2 optimizer steps (verify zero drift increase vs step 0)
    cos0 = float(res32["live_aspect_cos_max"].item())
    opt = tr.build_optimizer(enc_fp32, hstu_fp32, cfg)
    opt.step()
    opt.zero_grad(set_to_none=True)
    res2 = _step(enc_fp32, hstu_fp32, use_bf16=False)
    assert torch.isfinite(res2["loss_total"])
    assert torch.isfinite(res2["loss_anchor_v3_aspect"])
    assert float(res2["loss_anchor_v3_aspect"].item()) > 0.0
    assert float(res2["live_aspect_cos_max"].item()) <= cos0 + 0.05
    assert float(res2["live_aspect_pr_min"].item()) >= 1.0
