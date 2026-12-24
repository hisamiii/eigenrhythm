"""Deterministic 0-token CPU regression & adversarial mutant tests for Planes 2-6 P0 Killers.

Covers all 8 P0 items from docs/V6E1_TRAINING_DISASSEMBLY.md:
  1. Killer #1: XLA/TPU Ridge PCG device branch (never calls cholesky), fail-closed residual check,
     A1 learned aspect metric in Gram, exact nominal init lambda=10.0, implicit backward fp64 parity.
  2. Killer #2: Fail-closed synthetic audio fallback (only allowed under --allow-synthetic-smoke).
  3. Killer #5: Online ug1k bundle writes window_feats/aux/mask (bank_stale=False in joint mode),
     signed xcorr mutant, and online collapse gate halts training cleanly.
  4. Killers #6 & #7: Resume round-trip (ref_622b_encoder anchor, RNG, Train731Config, data_hashes,
     fail-closed missing optimizer/ref state) + best_score updated before ckpt_731_latest.pt save.
  5. Killer #8: Drive upload retry/backoff + MD5/size verification + training-loop exception isolation
     + background thread keepalive heartbeat.
  6. Killer #10 & Locked Profile: top-level zero_overlap_verified=True, item_to_slot identity check,
     and --v6e1-locked-profile fail-closed validation.
  7. Killer #11: Plane-4 H2 shared fp32 Stage-1 scoring contract (0.00 train/eval drift, SHA-256
     tamper fail-closed, config/model_cfg checkpoint KeyError fix).
  8. Killer #12 + Stage-2 Coverage & MFU: row_has_pos conditioning on OAD/skip & aux losses,
     AudioCatalogSampler full-catalog coverage, fp16->bf16 host fetch, AsyncBatchPrefetcher,
     and HBM estimator grads_gib/ridge_pcg_gib.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import cat3_build_online_ug1k_bundle as bundle_mod  # noqa: E402
import train_731_v6e1 as t731  # noqa: E402
import train_tastexfmr_causal22k as c22k  # noqa: E402
from eigenrhythm.audio_hstu import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_ONE_AND_DONE,
    ENGAGEMENT_TIER_SKIP,
    ENGAGEMENT_TIER_STICKY,
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
)
from eigenrhythm.audio_hstu.model import (  # noqa: E402
    _should_use_pcg_ridge,
    check_ridge_pcg_status,
    solve_spd_ridge,
)
from eigenrhythm.encoder_v3 import EncoderV3ChunkAggNet, EncoderV3Config  # noqa: E402
from eigenrhythm.encoder_v3.losses import compute_encoder_v3_aux_losses  # noqa: E402
from eigenrhythm.taste_xfmr.eval_bridge import (  # noqa: E402
    load_tastexfmr_from_checkpoint,
    score_user_histories_with_tastexfmr,
)
from eigenrhythm.taste_xfmr.model import (  # noqa: E402
    ImplicitEngagement,
    TasteXfmrConfig,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.stage1_contract import (  # noqa: E402
    extract_checkpoint_model_cfg,
    load_stage1_scores,
    score_user_candidates_fp32,
    serialize_stage1_scores,
)
from eigenrhythm.taste_xfmr.train import CatalogAudioStore  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_verified_mega_shard(shard_dir: Path, *, n_users: int = 12, n_items: int = 40, seed: int = 7, verified: bool = True) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ptrs = [0]
    items_l, arts_l, dt_l, sb_l, comp_l, tier_l = [], [], [], [], [], []
    splits = np.zeros(n_users, dtype=np.int8)
    splits[-4:] = 1
    for u in range(n_users):
        n_ev = 40
        it = rng.integers(0, n_items, size=n_ev, dtype=np.int32)
        ar = (it // 2).astype(np.int32)
        dt = rng.integers(30, 600, size=n_ev).astype(np.float32)
        sb = np.zeros(n_ev, dtype=np.int8)
        sb[0] = 1
        comp = rng.uniform(0.6, 1.0, size=n_ev).astype(np.float32)
        tier = np.where(comp >= 0.85, ENGAGEMENT_TIER_STICKY, ENGAGEMENT_TIER_EXPLORATORY).astype(np.int8)
        items_l.append(it)
        arts_l.append(ar)
        dt_l.append(dt)
        sb_l.append(sb)
        comp_l.append(comp)
        tier_l.append(tier)
        ptrs.append(ptrs[-1] + n_ev)
    np.save(shard_dir / "user_ptr.npy", np.asarray(ptrs, dtype=np.int64))
    np.save(shard_dir / "user_split.npy", splits)
    np.save(shard_dir / "item_idx.npy", np.concatenate(items_l))
    np.save(shard_dir / "artist_id.npy", np.concatenate(arts_l))
    np.save(shard_dir / "delta_prev_sec.npy", np.concatenate(dt_l))
    np.save(shard_dir / "session_boundary.npy", np.concatenate(sb_l))
    np.save(shard_dir / "completion.npy", np.concatenate(comp_l))
    np.save(shard_dir / "tier.npy", np.concatenate(tier_l))
    manifest: dict[str, Any] = {"checks": {"final_test_touched": False}}
    if verified:
        manifest["zero_overlap_verified"] = True
    (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return shard_dir


def _make_raw_audio_shard(shard_dir: Path, *, n_items: int = 40, s_max: int = 2, t_frames: int = 36, dtype=np.float16) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    wf = rng.standard_normal((n_items, s_max, 240, t_frames)).astype(dtype)
    wa = rng.standard_normal((n_items, s_max, t_frames, 4)).astype(dtype)
    wm = np.ones((n_items, s_max), dtype=bool)
    np.save(shard_dir / "window_feats.npy", wf)
    np.save(shard_dir / "window_aux.npy", wa)
    np.save(shard_dir / "window_mask.npy", wm)
    return shard_dir


def _make_tiny_ug1k_bundle(bundle_path: Path, *, enc: EncoderV3ChunkAggNet, v3_sha: str, n_items: int = 32, n_users: int = 4, with_windows: bool = True) -> Path:
    rng = np.random.default_rng(31)
    s_max = 2
    t_frames = 36
    wf = rng.standard_normal((n_items, s_max, 240, t_frames)).astype(np.float16)
    wa = rng.standard_normal((n_items, s_max, t_frames, 4)).astype(np.float16)
    wm = np.ones((n_items, s_max), dtype=bool)
    with torch.no_grad():
        out = enc.forward_windows(
            torch.from_numpy(wf).float(),
            torch.from_numpy(wa).float(),
            torch.from_numpy(wm),
            include_cf=True,
            zero_taste_direct=False,
            return_teacher_preds=False,
        )
    ext = {
        "aspects": out["aspects"].float().numpy().astype(np.float16),
        "arc_tokens": out["arc_tokens"].float().numpy().astype(np.float16),
        "dynamics_16": out["dynamics_16"].float().numpy().astype(np.float16),
    }
    if with_windows:
        ext["window_feats"] = wf
        ext["window_aux"] = wa
        ext["window_mask"] = wm
    arts = np.arange(n_items, dtype=np.int32)
    l_f, l_s = 16, 16
    h_idx = np.zeros((n_users, l_f), dtype=np.int64)
    h_mask = np.zeros((n_users, l_f), dtype=bool)
    h_tier = np.full((n_users, l_f), ENGAGEMENT_TIER_EXPLORATORY, dtype=np.int64)
    s_idx = np.zeros((n_users, l_s), dtype=np.int64)
    s_mask = np.zeros((n_users, l_s), dtype=bool)
    for u in range(n_users):
        h_idx[u, :4] = np.arange(u * 4, u * 4 + 4) % n_items
        h_mask[u, :4] = True
        s_idx[u, :4] = h_idx[u, :4]
        s_mask[u, :4] = True
    pools = [np.arange(n_items, dtype=np.int32) for _ in range(n_users)]
    targets = [np.asarray([(u * 4 + 5) % n_items], dtype=np.int32) for u in range(n_users)]
    pool_ptr = np.cumsum([0] + [len(p) for p in pools], dtype=np.int64)
    target_ptr = np.cumsum([0] + [len(t) for t in targets], dtype=np.int64)
    udata = {
        "arts": arts,
        "h_idx": h_idx,
        "h_mask": h_mask,
        "h_tier": h_tier,
        "h_dt": np.full((n_users, l_f), 60.0, dtype=np.float32),
        "h_sess": np.zeros((n_users, l_f), dtype=np.int64),
        "h_plays": np.ones((n_users, l_f), dtype=np.float32),
        "h_comp": np.ones((n_users, l_f), dtype=np.float32),
        "s_idx": s_idx,
        "s_plays": np.ones((n_users, l_s), dtype=np.float32),
        "s_sticky": np.zeros((n_users, l_s), dtype=np.float32),
        "s_mask": s_mask,
        "pool_ptr": pool_ptr,
        "pool_idx": np.concatenate(pools),
        "target_ptr": target_ptr,
        "target_idx": np.concatenate(targets),
        "n_users_actual": np.asarray(n_users),
    }
    bundle_mod.save_online_ug1k_bundle(bundle_path, ext=ext, udata=udata, v3_init_sha=v3_sha)
    return bundle_path


# ---------------------------------------------------------------------------
# 1. Killer #1: XLA Ridge PCG + A1 Metric + Initial Lambda + Grad Parity
# ---------------------------------------------------------------------------


def test_killer1_xla_ridge_pcg_never_calls_cholesky_and_matches_fp64_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    assert _should_use_pcg_ridge(SimpleNamespace(type="xla")) is True
    assert _should_use_pcg_ridge(SimpleNamespace(type="tpu")) is True
    assert _should_use_pcg_ridge(torch.device("cpu")) is False

    B, M, D = 2, 4, 16
    H = torch.randn(B, 8, M, D, dtype=torch.float64)
    H = F.normalize(H, dim=-1)
    w = torch.rand(B, 8, dtype=torch.float64) + 0.5
    lam = 10.0
    A_ref = torch.einsum("blai,blaj->baij", H * w[:, :, None, None], H) + lam * torch.eye(D, dtype=torch.float64)
    A_ref = 0.5 * (A_ref + A_ref.transpose(-1, -2))
    b_ref = (H * w[:, :, None, None]).sum(dim=1).unsqueeze(-1)

    A_ref.requires_grad_(True)
    b_ref.requires_grad_(True)
    A_ref_sym = 0.5 * (A_ref + A_ref.transpose(-1, -2))
    sol_ref = torch.linalg.solve(A_ref_sym, b_ref)
    g_out = torch.randn_like(sol_ref)
    (sol_ref * g_out).sum().backward()

    # Mock device.type == "xla" and poison torch.linalg.cholesky to prove it is NEVER called!
    def _forbid_cholesky(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("FAIL: torch.linalg.cholesky must NEVER be called on XLA/TPU!")

    monkeypatch.setattr(torch.linalg, "cholesky", _forbid_cholesky)
    A_pcg = A_ref.detach().float().requires_grad_(True)
    b_pcg = b_ref.detach().float().requires_grad_(True)
    sol_pcg = solve_spd_ridge(A_pcg, b_pcg, device=SimpleNamespace(type="xla"))
    (sol_pcg * g_out.float()).sum().backward()

    assert float((sol_pcg.double() - sol_ref.detach()).abs().max().item()) < 1e-5
    assert float((A_pcg.grad.double() - A_ref.grad).abs().max().item()) < 1e-4
    assert float((b_pcg.grad.double() - b_ref.grad).abs().max().item()) < 1e-4


def test_killer1_pcg_ill_conditioned_fails_closed() -> None:
    D = 16
    # Construct severely ill-conditioned SPD matrix (cond ~ 1e10) with only 2 PCG iters ->
    # must fail closed on-device with NaN sentinel + pcg_ok=False (ZERO `.item()` host sync!)
    # and raise RuntimeError at the deferred host check boundary.
    eig = torch.logspace(0, -10, D, dtype=torch.float32)
    q, _ = torch.linalg.qr(torch.randn(D, D))
    A_bad = (q * eig.unsqueeze(0)) @ q.T
    A_bad = 0.5 * (A_bad + A_bad.T)
    rhs = torch.randn(1, 1, D, 1)
    pcg_status: dict[str, torch.Tensor] = {}
    sol_bad = solve_spd_ridge(
        A_bad.view(1, 1, D, D),
        rhs,
        device=SimpleNamespace(type="xla"),
        pcg_max_iter=2,
        pcg_max_rel_res_sq=1e-8,
        status_out=pcg_status,
    )
    assert not bool(torch.isfinite(sol_bad).all().item())
    assert "pcg_ok" in pcg_status and not bool(pcg_status["pcg_ok"].item())
    with pytest.raises(RuntimeError, match="FAIL-CLOSED: Ridge PCG failed to converge"):
        check_ridge_pcg_status(pcg_status, max_rel_res_sq=1e-8)


def test_killer1_nominal_lambda_10_and_a1_metric_live_grad_and_bf16_parity() -> None:
    torch.manual_seed(23)
    cfg = AudioHSTUConfig.tiny(d_aspect=16, in_context_ridge_lam=10.0)
    model = AudioHSTUColBERT(cfg)
    assert model.raw_ridge_lam is not None
    assert model.ridge_aspect_metric_log is not None

    # Nominal initial lambda must be exact 10.0 (not 11.0!)
    lam_init = F.softplus(model.raw_ridge_lam.detach()) + 1.0
    assert torch.allclose(lam_init, torch.full_like(lam_init, 10.0), atol=1e-5)

    B, L, S, C = 2, 8, 6, 10
    hist_audio = TrackV3Features(
        aspects=F.normalize(torch.randn(B, L, 8, 16), dim=-1),
        arc_tokens=F.normalize(torch.randn(B, L, 4, 16), dim=-1),
        dynamics_16=torch.randn(B, L, 16),
    )
    eng = GradedEngagement(
        tier=torch.full((B, L), ENGAGEMENT_TIER_STICKY, dtype=torch.long),
        delta_prev_sec=torch.full((B, L), 120.0),
        session_id=torch.zeros((B, L), dtype=torch.long),
        play_count=torch.full((B, L), 3.0),
        completion_ratio=torch.ones((B, L)),
    )
    slow_mem = SlowMemoryInput(
        aspects=F.normalize(torch.randn(B, S, 8, 16), dim=-1),
        play_count=torch.full((B, S), 4.0),
        sticky_flag=torch.ones((B, S)),
        valid_mask=torch.ones((B, S), dtype=torch.bool),
    )
    cand_audio = TrackV3Features(
        aspects=F.normalize(torch.randn(C, 8, 16), dim=-1),
        arc_tokens=F.normalize(torch.randn(C, 4, 16), dim=-1),
        dynamics_16=torch.randn(C, 16),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    # 2-step gradient plumbing check including bf16 autocast
    for use_bf16 in (False, True):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(hist_audio, eng, torch.ones((B, L), dtype=torch.bool), cand_audio, slow_memory=slow_mem)
            loss = out["logits"].float().pow(2).mean()
        loss.backward()
        assert model.ridge_aspect_metric_log.grad is not None
        assert torch.isfinite(model.ridge_aspect_metric_log.grad).all()
        assert float(model.ridge_aspect_metric_log.grad.abs().max().item()) > 0.0
        assert model.raw_ridge_lam.grad is not None
        assert torch.isfinite(model.raw_ridge_lam.grad).all()
        opt.step()


# ---------------------------------------------------------------------------
# 2. Killer #2: Synthetic Audio Fallback Fail-Closed
# ---------------------------------------------------------------------------


def test_killer2_synthetic_audio_fallback_fails_closed(tmp_path: Path) -> None:
    shard_dir = _make_verified_mega_shard(tmp_path / "mega")
    for mode in ("hstu_only", "stage1_encoder", "joint_cotrain"):
        cfg = t731.Train731Config(
            mode=mode,
            preset="tiny",
            batch_size=4,
            l_fast=16,
            l_slow=16,
            k_causal=4,
            u_static=16,
            micro_bs=8,
            queue_size=8,
            steps=1,
            anchor_622b_weight=0.0,
        )
        with pytest.raises(ValueError, match="FAIL-CLOSED \\(Killer #2\\)"):
            t731.run_mega_training(
                cfg,
                mega_shard_dir=shard_dir,
                out_dir=tmp_path / f"out_{mode}",
                device_spec="cpu",
            )


# ---------------------------------------------------------------------------
# 3. Killer #5: Online Bundle Windows + Collapse Gate Halts Training Cleanly
# ---------------------------------------------------------------------------


def test_killer5_bundle_windows_clear_bank_stale_and_collapse_halts_training(tmp_path: Path) -> None:
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    v3_ckpt = tmp_path / "v3_init.pt"
    torch.save({"encoder_cfg": enc_cfg.to_dict(), "encoder_state": enc.state_dict()}, v3_ckpt)
    v3_sha = hashlib.sha256(v3_ckpt.read_bytes()).hexdigest()

    # Refuses to save bundle without window arrays
    with pytest.raises(ValueError, match="FAIL-CLOSED \\(Killer #5\\)"):
        bundle_mod.save_online_ug1k_bundle(
            tmp_path / "bad.npz",
            ext={"aspects": np.zeros((2, 8, 32)), "arc_tokens": np.zeros((2, 4, 32)), "dynamics_16": np.zeros((2, 16))},
            udata={},
            v3_init_sha=v3_sha,
        )

    # Signed negative xcorr mutant must fail closed
    assert not t731._online_ug1k_guard_ok(
        xcorr=-0.85, g_eff=7.5, aspect_cos_max=0.05, live_pr_ok=True, mean_ndcg=0.20, min_ndcg_gate=0.10, bank_stale=False
    )

    # Bundle WITH window arrays clears bank_stale in joint mode!
    bundle_p = _make_tiny_ug1k_bundle(tmp_path / "ug1k.npz", enc=enc, v3_sha=v3_sha)
    ev = t731.OnlineUG1kEvaluator(bundle_p, n_users=4, l_fast=16, l_slow=16, expected_v3_init_sha256=v3_sha)
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)).eval()
    m = ev.evaluate(hstu, torch.device("cpu"), encoder=enc, min_ndcg_gate=0.0)
    assert m["ug1k_bank_refreshed"] == 1.0
    assert m["ug1k_bank_stale"] == 0.0

    # End-to-end: online collapse gate HALTS training cleanly (min_ndcg=0.99 forces collapse fail at step 1)
    mega_dir = _make_verified_mega_shard(tmp_path / "mega")
    raw_dir = _make_raw_audio_shard(tmp_path / "audio")
    cfg = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=4,
        l_fast=16,
        l_slow=16,
        k_causal=4,
        u_static=16,
        micro_bs=8,
        queue_size=8,
        steps=5,
        anchor_622b_weight=0.05,
        anchor_v3_aspect_weight=0.25,
        online_ug1k_min_ndcg=0.99,
        save_every=1,
        log_every=1,
        halt_on_collapse=True,
    )
    out_dir = tmp_path / "halt_out"
    res = t731.run_mega_training(
        cfg,
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        init_encoder_ckpt=v3_ckpt,
        online_ug1k_npz=bundle_p,
        online_ug1k_users=4,
        eval_every=1,
        out_dir=out_dir,
        device_spec="cpu",
    )
    assert res["status"] == "halted_collapse_guard"
    assert res["steps_completed"] == 1
    assert not (out_dir / "ckpt_731_latest.pt").exists()
    assert not (out_dir / "ckpt_731_best.pt").exists()


# ---------------------------------------------------------------------------
# 4. Killers #6 & #7: Resume Integrity & Best-Score Ordering
# ---------------------------------------------------------------------------


def test_killers6_7_resume_roundtrip_anchor_rng_and_best_score_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mega_dir = _make_verified_mega_shard(tmp_path / "mega")
    raw_dir = _make_raw_audio_shard(tmp_path / "audio")
    enc_cfg = EncoderV3Config.tiny()
    enc0 = EncoderV3ChunkAggNet(enc_cfg).eval()
    v3_ckpt = tmp_path / "v3_init.pt"
    torch.save({"encoder_cfg": enc_cfg.to_dict(), "encoder_state": enc0.state_dict()}, v3_ckpt)

    base_kw = dict(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=4,
        l_fast=16,
        l_slow=16,
        k_causal=4,
        u_static=16,
        micro_bs=8,
        queue_size=8,
        anchor_622b_weight=0.05,
        anchor_v3_aspect_weight=0.25,
        save_every=2,
        log_every=2,
        seed=123,
    )

    # 1. Uninterrupted 4-step run (capture exact step-2 checkpoint copy during the 4-step schedule)
    out_full = tmp_path / "full4"
    step2_copy = tmp_path / "ckpt_step2_snapshot.pt"
    orig_save = t731._save_atomic_checkpoint

    def _capture_step2(path: Path, payload: dict[str, Any]) -> Path:
        res_p = orig_save(path, payload)
        if path.name == "ckpt_731_latest.pt" and int(payload.get("step", 0)) == 2 and not step2_copy.exists():
            orig_save(step2_copy, payload)
        return res_p

    monkeypatch.setattr(t731, "_save_atomic_checkpoint", _capture_step2)
    t731.run_mega_training(
        t731.Train731Config(**base_kw, steps=4),
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        init_encoder_ckpt=v3_ckpt,
        out_dir=out_full,
        val_batches=1,
        eval_every=2,
        device_spec="cpu",
    )
    monkeypatch.setattr(t731, "_save_atomic_checkpoint", orig_save)
    ckpt_full = torch.load(out_full / "ckpt_731_latest.pt", map_location="cpu", weights_only=False)
    ckpt_s2 = torch.load(step2_copy, map_location="cpu", weights_only=False)
    # Killer #7: best_val_loss MUST already be updated inside ckpt_731_latest.pt at step 2!
    assert ckpt_s2["best_val_loss"] is not None
    assert "ref_622b_encoder_state" in ckpt_s2
    assert "rng_state" in ckpt_s2
    assert "data_hashes" in ckpt_s2

    # 2. Resume from exact step-2 snapshot with intentionally altered CLI cfg fields -> must restore
    # saved Train731Config + RNG + exact step-0 ref anchor and match uninterrupted step-4 weights!
    out_split = tmp_path / "split_resume"
    resume_cfg = t731.Train731Config(**base_kw, steps=4)
    resume_cfg.lr_hstu = 9.99e-1  # should be overwritten by saved train_cfg on resume
    t731.run_mega_training(
        resume_cfg,
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        resume_path=step2_copy,
        out_dir=out_split,
        val_batches=1,
        eval_every=2,
        device_spec="cpu",
    )
    ckpt_res = torch.load(out_split / "ckpt_731_latest.pt", map_location="cpu", weights_only=False)
    # Anchor ref must remain bit-equal to step-0 v3_init, NOT step-2 weights!
    for k, v0 in enc0.state_dict().items():
        assert torch.equal(ckpt_res["ref_622b_encoder_state"][k], v0)
    # Resumed weights must match uninterrupted 4-step run
    for k in ckpt_full["hstu_state"]:
        diff = float((ckpt_full["hstu_state"][k].float() - ckpt_res["hstu_state"][k].float()).abs().max().item())
        assert diff < 1e-5, f"Resume weight drift on hstu.{k}: {diff}"

    # Mutants (fail-closed): missing ref_622b_encoder_state, missing optimizer_state, mismatched data_hash
    bad_ref = dict(ckpt_s2)
    bad_ref.pop("ref_622b_encoder_state")
    bad_ref_p = tmp_path / "bad_ref.pt"
    torch.save(bad_ref, bad_ref_p)
    with pytest.raises(RuntimeError, match="ref_622b_encoder_state"):
        t731.run_mega_training(
            t731.Train731Config(**base_kw, steps=4),
            mega_shard_dir=mega_dir,
            audio_shard_dir=raw_dir,
            resume_path=bad_ref_p,
            out_dir=tmp_path / "bad_ref_out",
            device_spec="cpu",
        )

    bad_opt = dict(ckpt_s2)
    bad_opt.pop("optimizer_state")
    bad_opt_p = tmp_path / "bad_opt.pt"
    torch.save(bad_opt, bad_opt_p)
    with pytest.raises(RuntimeError, match="optimizer_state"):
        t731.run_mega_training(
            t731.Train731Config(**base_kw, steps=4),
            mega_shard_dir=mega_dir,
            audio_shard_dir=raw_dir,
            resume_path=bad_opt_p,
            out_dir=tmp_path / "bad_opt_out",
            device_spec="cpu",
        )

    bad_hash = dict(ckpt_s2)
    bad_hash["data_hashes"] = {"manifest_sha256": "0" * 64}
    bad_hash_p = tmp_path / "bad_hash.pt"
    torch.save(bad_hash, bad_hash_p)
    with pytest.raises(ValueError, match="hash mismatch"):
        t731.run_mega_training(
            t731.Train731Config(**base_kw, steps=4),
            mega_shard_dir=mega_dir,
            audio_shard_dir=raw_dir,
            resume_path=bad_hash_p,
            out_dir=tmp_path / "bad_hash_out",
            device_spec="cpu",
        )

    # Also verify compute_encoder_v3_aux_losses fail-closed when require_ref_if_anchor_enabled=True
    with pytest.raises(ValueError, match="FAIL-CLOSED: anchor loss enabled"):
        compute_encoder_v3_aux_losses(
            {"aspects": torch.randn(2, 8, 32)},
            ref_622b_outputs=None,
            anchor_622b_weight=0.05,
            require_ref_if_anchor_enabled=True,
        )


# ---------------------------------------------------------------------------
# 5. Killer #8: Drive Upload Retry/Isolation & Background Heartbeat
# ---------------------------------------------------------------------------


def test_killer8_drive_retry_md5_isolation_and_bg_heartbeat(tmp_path: Path) -> None:
    tok_p = tmp_path / "token.txt"
    tok_p.write_text("fake_token_never_logged", encoding="utf-8")
    f_p = tmp_path / "ckpt.bin"
    payload_bytes = b"eigenrhythm-checkpoint-payload-12345"
    f_p.write_bytes(payload_bytes)
    good_md5 = hashlib.md5(payload_bytes).hexdigest()

    class _FakeResp:
        def __init__(self, body: bytes = b"", headers: dict[str, str] | None = None):
            self._body = body
            self.headers = headers or {}

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    state = {"calls": 0}

    def _flaky_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        state["calls"] += 1
        # Inject transient 429 then 503 before succeeding
        if state["calls"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b""))
        if state["calls"] == 2:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b""))
        if req.get_method() == "GET" and "q=" in req.full_url:
            return _FakeResp(json.dumps({"files": []}).encode("utf-8"))
        if req.get_method() == "POST":
            return _FakeResp(b"", headers={"Location": "https://upload.example/session1"})
        if req.get_method() == "PUT":
            return _FakeResp(
                json.dumps({"id": "file123", "size": str(len(payload_bytes)), "md5Checksum": good_md5}).encode("utf-8")
            )
        raise AssertionError(f"Unexpected request: {req.get_method()} {req.full_url}")

    sleeps: list[float] = []
    up = t731.NativeDriveV3Uploader(
        folder_id="folder1",
        token_file=tok_p,
        urlopen_fn=_flaky_urlopen,
        max_retries=4,
        base_backoff_sec=0.5,
        sleep_fn=sleeps.append,
    )
    res = up.upload_file(f_p)
    assert res["uploaded"] is True
    assert res["attempts"] == 3
    assert res["md5"] == good_md5
    assert sleeps == [0.5, 1.0]

    # Persistent Drive failure inside run_mega_training MUST be isolated (never crash training!)
    def _always_500(req: Any, timeout: float = 10.0) -> Any:
        raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", {}, io.BytesIO(b""))

    bad_up = t731.NativeDriveV3Uploader(
        folder_id="folder1",
        token_file=tok_p,
        urlopen_fn=_always_500,
        max_retries=2,
        base_backoff_sec=0.0,
    )
    mega_dir = _make_verified_mega_shard(tmp_path / "mega")
    raw_dir = _make_raw_audio_shard(tmp_path / "audio")
    out_dir = tmp_path / "iso_out"
    train_res = t731.run_mega_training(
        t731.Train731Config(
            mode="stage1_encoder",
            preset="tiny",
            batch_size=4,
            l_fast=16,
            l_slow=16,
            k_causal=4,
            u_static=16,
            micro_bs=8,
            steps=1,
            anchor_622b_weight=0.0,
            save_every=1,
            log_every=1,
        ),
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        uploader=bad_up,
        out_dir=out_dir,
        device_spec="cpu",
    )
    assert train_res["status"] == "completed"
    assert len(train_res["drive_upload_errors"]) >= 1
    assert (out_dir / "ckpt_731_latest.pt").is_file()

    # Background heartbeat emits while main thread is blocked, and stops cleanly
    hb = t731.ForegroundHeartbeat(interval_sec=0.05, min_interval_sec=0.02)
    hb.update(7, {"loss": 1.23})
    hb.start()
    time.sleep(0.18)
    hb.stop()
    assert hb.emit_count >= 1
    assert not any(t.name == "eigenrhythm-heartbeat" and t.is_alive() for t in threading.enumerate())


# ---------------------------------------------------------------------------
# 6. Killer #10: Certificate Verification + item_to_slot + Locked Profile
# ---------------------------------------------------------------------------


def test_killer10_certificate_item_to_slot_and_locked_profile(tmp_path: Path) -> None:
    unverified_dir = _make_verified_mega_shard(tmp_path / "unverified", verified=False)
    with pytest.raises(RuntimeError, match="zero_overlap_verified"):
        t731.MegaTasteGraphSampler(unverified_dir, batch_size=4, l_fast=16, l_slow=16, k_causal=4)

    # Duplicate non-negative slots in item_to_slot.npy must fail closed
    bad_raw = _make_raw_audio_shard(tmp_path / "bad_slots", n_items=8)
    np.save(bad_raw / "item_to_slot.npy", np.asarray([0, 1, 1, 2, -1, 3, 4, 5], dtype=np.int64))
    with pytest.raises(ValueError, match="duplicate non-negative slot"):
        t731.RawAudioWindowStore(bad_raw)

    # --v6e1-locked-profile fails closed unless ALL mandatory locked flags are set
    default_cfg = t731.Train731Config(mode="joint_cotrain", v6e1_locked_profile=True)
    with pytest.raises(ValueError, match="--v6e1-locked-profile"):
        t731.validate_v6e1_locked_profile(default_cfg, allow_synthetic_smoke=False, online_ug1k_npz="bundle.npz")

    locked_cfg = t731.Train731Config(
        mode="joint_cotrain",
        v6e1_locked_profile=True,
        corrected_logq=True,
        pop_prior_alpha=0.50,
        top4_aspect_prior_logit=0.35,
        batch_hubness_alpha=0.50,
        online_ug1k_min_ndcg=0.14,
        halt_on_collapse=True,
    )
    t731.validate_v6e1_locked_profile(locked_cfg, allow_synthetic_smoke=False, online_ug1k_npz="bundle.npz")
    with pytest.raises(ValueError, match="--allow-synthetic-smoke"):
        t731.validate_v6e1_locked_profile(locked_cfg, allow_synthetic_smoke=True, online_ug1k_npz="bundle.npz")


# ---------------------------------------------------------------------------
# 7. Killer #11: Plane-4 H2 Shared Scoring Contract (0.00 Drift + KeyError Fix)
# ---------------------------------------------------------------------------


def test_killer11_shared_fp32_stage1_contract_zero_drift_and_ckpt_key_parity(tmp_path: Path) -> None:
    torch.manual_seed(41)
    mcfg = TasteXfmrConfig(
        d_model=64,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        d_section=32,
        temporal_k=4,
        trajectory_dim=4,
        n_pos_queries=4,
        n_neg_queries=2,
        n_aspects=6,
        d_aspect=16,
        cf_dim=16,
        global_acoustic_dim=18,
        acoustic_mrl_dim=16,
        dropout=0.0,
    )
    model = UserTasteTransformer(mcfg).eval()
    n_items = 20
    n_sec = 4
    cat_store = CatalogAudioStore(
        stream_compact=F.normalize(torch.randn(n_items, 5, n_sec, 256), dim=-1).numpy().astype(np.float32),
        trajectory=torch.randn(n_items, n_sec).numpy().astype(np.float32),
        dynamics_16=torch.randn(n_items, 16).numpy().astype(np.float32),
        stem_active=torch.rand(n_items, n_sec, 4).numpy().astype(np.float32),
        global_acoustic=F.normalize(torch.randn(n_items, 18), dim=-1).numpy().astype(np.float32),
        acoustic_mrl_emb=F.normalize(torch.randn(n_items, 16), dim=-1).numpy().astype(np.float32),
        cf_emb=F.normalize(torch.randn(n_items, 16), dim=-1).numpy().astype(np.float32),
    )
    # Eval path (same-chunk bit-identical 0.00 drift + chunked fp32 parity < 1e-5)
    histories = [([0, 1, 2, 3], None), ([4, 5, 6, 7], None)]
    eval_scores, _ = score_user_histories_with_tastexfmr(
        model, cat_store, histories, include_cf=True, hist_len=8, batch_size=2, cand_chunk_size=n_items
    )
    eval_scores_chunked, _ = score_user_histories_with_tastexfmr(
        model, cat_store, histories, include_cf=True, hist_len=8, batch_size=2, cand_chunk_size=10
    )
    # Direct shared fp32 contract path (exact same inputs)
    with torch.no_grad():
        c_audio = cat_store.gather(np.arange(n_items), include_cf=True)
        c_sec, c_asp = model.encode_candidates(c_audio, return_aspects=True)
        h_items = np.zeros((2, 8), dtype=np.int64)
        h_mask = np.zeros((2, 8), dtype=bool)
        h_plays = np.zeros((2, 8), dtype=np.float32)
        h_comp = np.zeros((2, 8), dtype=np.float32)
        h_rec = np.zeros((2, 8), dtype=np.float32)
        h_dt = np.zeros((2, 8), dtype=np.float32)
        h_sb = np.zeros((2, 8), dtype=np.float32)
        for i, (its, _) in enumerate(histories):
            n_h = len(its)
            h_items[i, :n_h] = its
            h_mask[i, :n_h] = True
            h_plays[i, :n_h] = 1.0
            h_comp[i, :n_h] = np.clip(0.68 + 0.12 * np.log1p(h_plays[i, :n_h]), 0.70, 1.0)
            h_rec[i, :n_h] = np.arange(n_h, 0, -1, dtype=np.float32) * 240.0
            h_dt[i, :n_h] = 240.0
            h_dt[i, 0] = 0.0
            h_sb[i, 0] = 1.0
        us = model.encode_user_state(
            cat_store.gather(h_items, include_cf=True),
            ImplicitEngagement(
                completion_ratio=torch.from_numpy(h_comp),
                play_count=torch.from_numpy(h_plays),
                recency_sec=torch.from_numpy(h_rec),
                delta_prev_sec=torch.from_numpy(h_dt),
                session_boundary=torch.from_numpy(h_sb),
            ),
            torch.from_numpy(h_mask),
        )
        direct_scores = score_user_candidates_fp32(
            model, us, c_sec, cand_aspects=c_asp, apply_temperature=True
        )["logits"].numpy()

    assert float(np.max(np.abs(eval_scores - direct_scores))) == 0.0
    assert float(np.max(np.abs(eval_scores_chunked - direct_scores))) < 1e-5

    # Serialized Stage-1 score contract round-trip + tamper fail-closed
    contract_p = tmp_path / "stage1_scores.npz"
    meta = serialize_stage1_scores(contract_p, eval_scores, config_dict=mcfg.to_dict(), top_k=10)
    loaded = load_stage1_scores(
        contract_p,
        expected_score_sha256=meta["score_sha256"],
        expected_config_sha256=meta["config_sha256"],
    )
    assert np.array_equal(loaded["scores_fp32"], eval_scores)
    with pytest.raises(ValueError, match="score_sha256"):
        load_stage1_scores(contract_p, expected_score_sha256="f" * 64)

    # Checkpoint key compatibility: causal22k _save_ckpt AND legacy "config"-only checkpoints load in eval_bridge!
    ckpt_p = tmp_path / "causal22k.pt"
    c22k._save_ckpt(
        ckpt_p,
        model,
        mcfg,
        model.state_dict(),
        selected_source="raw",
        selected_step=10,
        total_steps=10,
        val_metrics={},
        run_meta={},
    )
    loaded_m = load_tastexfmr_from_checkpoint(ckpt_p, use_ema=False, device="cpu")
    assert loaded_m.cfg.to_dict() == mcfg.to_dict()

    legacy_p = tmp_path / "legacy_config_only.pt"
    torch.save({"config": mcfg.to_dict(), "model_state": model.state_dict()}, legacy_p)
    loaded_legacy = load_tastexfmr_from_checkpoint(legacy_p, use_ema=False, device="cpu")
    assert loaded_legacy.cfg.to_dict() == mcfg.to_dict()
    with pytest.raises(KeyError):
        extract_checkpoint_model_cfg({"model_state": {}})


# ---------------------------------------------------------------------------
# 8. Killer #12 (row_has_pos) + Stage-2 Coverage + MFU + HBM Estimator
# ---------------------------------------------------------------------------


def test_killer12_no_positive_conditioning_and_stage2_coverage_mfu_hbm(tmp_path: Path) -> None:
    torch.manual_seed(53)
    cfg = AudioHSTUConfig.tiny(d_aspect=16)
    model = AudioHSTUColBERT(cfg)
    B, L, C = 4, 6, 12
    hist_audio = TrackV3Features(
        aspects=F.normalize(torch.randn(B, L, 8, 16), dim=-1),
        arc_tokens=F.normalize(torch.randn(B, L, 4, 16), dim=-1),
        dynamics_16=torch.randn(B, L, 16),
    )
    # Only OAD (-1) and Skip (-2) events, ZERO positive (+1/+2) events!
    tier = torch.full((B, L), ENGAGEMENT_TIER_ONE_AND_DONE, dtype=torch.long)
    tier[:, :2] = ENGAGEMENT_TIER_SKIP
    eng = GradedEngagement(
        tier=tier,
        delta_prev_sec=torch.full((B, L), 60.0),
        session_id=torch.zeros((B, L), dtype=torch.long),
        play_count=torch.ones((B, L)),
        completion_ratio=torch.full((B, L), 0.3),
    )
    us = model.encode_user_state(hist_audio, eng, torch.ones((B, L), dtype=torch.bool), slow_memory=None)
    assert not bool(us["has_pos_history"].any().item())
    assert float(us["q_pos"].abs().max().item()) == 0.0

    # Zero positive targets -> ALL AudioHSTULoss terms MUST be exact 0.0 with zero grad!
    loss_fn = AudioHSTULoss(
        AudioHSTULossConfig(
            proto_balance_weight=0.1,
            xuser_unif_weight=0.25,
            gate_entropy_weight=0.20,
            q_vicreg_weight=0.50,
            hard_neg_weight=0.25,
            oad_margin_weight=0.18,
            skip_veto_weight=0.25,
        )
    )
    logits = torch.randn(B, C, requires_grad=True)
    q_pos = F.normalize(torch.randn(B, 4, 8, 16), dim=-1).requires_grad_(True)
    g_u = torch.softmax(torch.randn(B, 8), dim=-1).requires_grad_(True)
    sim_pm = torch.randn(B, C, 4, 8, requires_grad=True)
    out_l = loss_fn(
        logits,
        pos_mask=torch.zeros((B, C), dtype=torch.bool),
        oad_neg_mask=torch.ones((B, C), dtype=torch.bool),
        skip_neg_mask=torch.ones((B, C), dtype=torch.bool),
        q_pos=q_pos,
        sim_pm=sim_pm,
        g_u=g_u,
    )
    assert float(out_l.total.item()) == 0.0
    out_l.total.backward()
    assert float(logits.grad.abs().max().item()) == 0.0
    assert float(q_pos.grad.abs().max().item()) == 0.0
    assert float(g_u.grad.abs().max().item()) == 0.0

    # Stage-2 AudioCatalogSampler covers tracks outside taste graph (e.g. 700k catalog > taste items)
    cat_sampler = t731.AudioCatalogSampler(n_items=500, seed=7)
    ids, vm = cat_sampler.sample_unique_items(64)
    assert ids.shape == (64,) and vm.all()
    assert int(ids.max()) >= 40  # reaches beyond a 40-item taste graph

    # MFU: RawAudioWindowStore fp16 -> bf16 keeps host gather in fp16 (no fp32 4.25 GB transient copy)
    raw_dir = _make_raw_audio_shard(tmp_path / "raw_fp16", n_items=16, dtype=np.float16)
    store = t731.RawAudioWindowStore(raw_dir)
    wb = store.fetch_windows(
        np.arange(8, dtype=np.int64),
        np.ones(8, dtype=bool),
        device=torch.device("cpu"),
        keep_windows_on_host=True,
        window_dtype=torch.bfloat16,
    )
    assert wb["window_feats"].dtype == torch.bfloat16

    # AsyncBatchPrefetcher prefetches and closes cleanly with zero stray threads
    counter = {"n": 0}

    def _prod() -> int:
        counter["n"] += 1
        return counter["n"]

    pf = t731.AsyncBatchPrefetcher(_prod, maxsize=2)
    vals = [pf.next_item(), pf.next_item(), pf.next_item()]
    pf.close()
    assert vals == [1, 2, 3]
    assert not any(t.name == "eigenrhythm-prefetch" and t.is_alive() for t in threading.enumerate())

    # HBM estimator includes fp32 grads_gib and ridge_pcg_gib
    hbm = t731.estimate_v6e1_hbm_gib(EncoderV3Config.base(), AudioHSTUConfig.base())
    assert hbm["grads_gib"] > 0.0
    assert hbm["ridge_pcg_gib"] > 0.0
