"""Executable adversarial mutant & regression tests for V6E1 Audit #2 Trainer Fixes (B3, B4, B5, B6 + P1s).

Strictly $0 CU CPU-only, zero touches to sealed final_test, zero Colab/Drive network calls.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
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
from eigenrhythm.audio_hstu import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_STICKY,
    AudioHSTUColBERT,
    AudioHSTUConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
)
from eigenrhythm.audio_hstu.model import (  # noqa: E402
    check_ridge_pcg_status,
    solve_spd_ridge,
)
from eigenrhythm.encoder_v3 import EncoderV3ChunkAggNet, EncoderV3Config  # noqa: E402
from eigenrhythm.encoder_v3.losses import (  # noqa: E402
    compute_encoder_v3_aux_losses,
    compute_vocal_lyric_teacher_loss,
)


def _current_rss_mb() -> float:
    """Read exact process resident set size (MiB) from Linux /proc/self/statm."""
    statm = Path("/proc/self/statm").read_text(encoding="utf-8").split()
    rss_pages = int(statm[1])
    return (rss_pages * os.sysconf("SC_PAGE_SIZE")) / float(1024 ** 2)


def _make_mega_shard(
    shard_dir: Path,
    *,
    n_users: int = 12,
    n_items: int = 40,
    seed: int = 17,
    zero_overlap_verified: bool = True,
    causal_signals_verified: bool | None = True,
) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ptrs = [0]
    items_l, arts_l, dt_l, sb_l, comp_l, tier_l = [], [], [], [], [], []
    splits = np.zeros(n_users, dtype=np.int8)
    splits[-4:] = 1
    for _ in range(n_users):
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
    manifest: dict[str, Any] = {
        "checks": {"final_test_touched": False},
        "zero_overlap_verified": bool(zero_overlap_verified),
    }
    if causal_signals_verified is not None:
        manifest["causal_signals_verified"] = bool(causal_signals_verified)
    (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return shard_dir


def _make_raw_audio_shard(
    shard_dir: Path,
    *,
    n_items: int = 40,
    s_max: int = 2,
    t_frames: int = 36,
    vocal_dim: int | None = None,
    vocal_weights: np.ndarray | None = None,
    vocal_mask: np.ndarray | None = None,
) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(29)
    wf = rng.standard_normal((n_items, s_max, 240, t_frames)).astype(np.float16)
    wa = rng.standard_normal((n_items, s_max, t_frames, 4)).astype(np.float16)
    wm = np.ones((n_items, s_max), dtype=bool)
    np.save(shard_dir / "window_feats.npy", wf)
    np.save(shard_dir / "window_aux.npy", wa)
    np.save(shard_dir / "window_mask.npy", wm)
    if vocal_dim is not None:
        ve = rng.standard_normal((n_items, vocal_dim)).astype(np.float32)
        np.save(shard_dir / "vocal_teacher_emb.npy", ve)
        if vocal_mask is not None:
            np.save(shard_dir / "vocal_teacher_mask.npy", np.asarray(vocal_mask, dtype=bool))
        if vocal_weights is not None:
            np.save(shard_dir / "vocal_teacher_weight.npy", np.asarray(vocal_weights, dtype=np.float32))
    return shard_dir


def _make_mmap_ug1k_bundle(
    bundle_dir: Path,
    *,
    enc: EncoderV3ChunkAggNet,
    v3_sha: str,
    n_items: int = 32,
    n_users: int = 4,
    s_max: int = 2,
    t_frames: int = 36,
) -> tuple[Path, str]:
    rng = np.random.default_rng(71)
    wf = rng.standard_normal((n_items, s_max, 240, t_frames)).astype(np.float16)
    wa = rng.standard_normal((n_items, s_max, t_frames, 4)).astype(np.float16)
    wm = np.ones((n_items, s_max), dtype=bool)
    asp_parts, arc_parts, dyn_parts = [], [], []
    with torch.no_grad():
        for i0 in range(0, n_items, 16):
            i1 = min(i0 + 16, n_items)
            out = enc.forward_windows(
                torch.from_numpy(wf[i0:i1]).float(),
                torch.from_numpy(wa[i0:i1]).float(),
                torch.from_numpy(wm[i0:i1]),
                include_cf=True,
                zero_taste_direct=False,
                return_teacher_preds=False,
            )
            asp_parts.append(out["aspects"].float().numpy().astype(np.float16))
            arc_parts.append(out["arc_tokens"].float().numpy().astype(np.float16))
            dyn_parts.append(out["dynamics_16"].float().numpy().astype(np.float16))
    ext = {
        "aspects": np.concatenate(asp_parts, axis=0),
        "arc_tokens": np.concatenate(arc_parts, axis=0),
        "dynamics_16": np.concatenate(dyn_parts, axis=0),
        "window_feats": wf,
        "window_aux": wa,
        "window_mask": wm,
    }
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
    b_sha = bundle_mod.save_online_ug1k_bundle(bundle_dir, ext=ext, udata=udata, v3_init_sha=v3_sha)
    return bundle_dir, b_sha


# ---------------------------------------------------------------------------
# B3: Zero-.item() XLA PCG Probe + P1-MATH Symmetric grad_A (< 1e-6)
# ---------------------------------------------------------------------------


def test_b3_pcg_zero_item_xla_probe_and_fail_closed_nan_sentinel(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(101)
    B, M, D = 2, 4, 16
    H = F.normalize(torch.randn(B, 8, M, D, dtype=torch.float32), dim=-1)
    w = torch.rand(B, 8, dtype=torch.float32) + 0.5
    A_good = torch.einsum("blai,blaj->baij", H * w[:, :, None, None], H) + 10.0 * torch.eye(D)
    A_good = (0.5 * (A_good + A_good.transpose(-1, -2))).detach().requires_grad_(True)
    b_good = (H * w[:, :, None, None]).sum(dim=1).unsqueeze(-1).detach().requires_grad_(True)
    g_out = torch.randn_like(b_good)

    # Severely ill-conditioned mutant (cond ~ 1e10, max_iter=2)
    eig = torch.logspace(0, -10, D, dtype=torch.float32)
    q, _ = torch.linalg.qr(torch.randn(D, D))
    A_bad = (0.5 * (((q * eig.unsqueeze(0)) @ q.T) + ((q * eig.unsqueeze(0)) @ q.T).T)).view(1, 1, D, D)
    A_bad = A_bad.detach().requires_grad_(True)
    b_bad = torch.randn(1, 1, D, 1, requires_grad=True)

    orig_item = torch.Tensor.item
    orig_bool = torch.Tensor.__bool__
    sync_calls = {"item": 0, "bool": 0}

    def _spy_item(self: torch.Tensor) -> Any:
        sync_calls["item"] += 1
        return orig_item(self)

    def _spy_bool(self: torch.Tensor) -> bool:
        sync_calls["bool"] += 1
        return orig_bool(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "__bool__", _spy_bool)
    st_good: dict[str, torch.Tensor] = {}
    st_bad: dict[str, torch.Tensor] = {}
    try:
        sol_good = solve_spd_ridge(A_good, b_good, device=SimpleNamespace(type="xla"), status_out=st_good)
        (sol_good * g_out).sum().backward()

        sol_bad = solve_spd_ridge(
            A_bad,
            b_bad,
            device=SimpleNamespace(type="xla"),
            pcg_max_iter=2,
            pcg_max_rel_res_sq=1e-8,
            status_out=st_bad,
        )
        sol_bad.sum().backward()
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
        monkeypatch.setattr(torch.Tensor, "__bool__", orig_bool)

    # Strictly ZERO host-sync barriers during forward AND backward on BOTH converged and diverged paths!
    assert sync_calls["item"] == 0, f"Unexpected .item() host sync calls in _pcg_spd_solve: {sync_calls}"
    assert sync_calls["bool"] == 0, f"Unexpected Tensor.__bool__() host sync calls in _pcg_spd_solve: {sync_calls}"

    # Converged path is finite and passes host-boundary check
    assert bool(torch.isfinite(sol_good).all().item())
    assert bool(st_good["pcg_ok"].item()) is True
    check_ridge_pcg_status(st_good)

    # Diverged path fails closed on-device with NaN sentinel & pcg_ok=False, raising at host boundary!
    assert not bool(torch.isfinite(sol_bad).all().item())
    assert bool(st_bad["pcg_ok"].item()) is False
    with pytest.raises(RuntimeError, match="FAIL-CLOSED: Ridge PCG failed to converge"):
        check_ridge_pcg_status(st_bad, max_rel_res_sq=1e-8)

    # Verify AudioHSTUColBERT propagates NaN sentinel (NOT silently zeroed by _safe_l2_normalize!)
    cfg = AudioHSTUConfig.tiny(d_aspect=16, in_context_ridge_lam=10.0)
    hstu = AudioHSTUColBERT(cfg)

    def _force_bad_pcg(A_r: torch.Tensor, rhs_r: torch.Tensor, **kw: Any) -> torch.Tensor:
        return solve_spd_ridge(
            A_r, rhs_r, device=SimpleNamespace(type="xla"), pcg_max_iter=1, pcg_max_rel_res_sq=1e-18, status_out=kw.get("status_out")
        )

    import eigenrhythm.audio_hstu.model as hstu_mod

    monkeypatch.setattr(hstu_mod, "solve_spd_ridge", _force_bad_pcg)
    B2, L2, S2, C2 = 2, 6, 4, 8
    hist_a = TrackV3Features(
        aspects=F.normalize(torch.randn(B2, L2, 8, 16), dim=-1),
        arc_tokens=F.normalize(torch.randn(B2, L2, 4, 16), dim=-1),
        dynamics_16=torch.randn(B2, L2, 16),
    )
    eng = GradedEngagement(
        tier=torch.full((B2, L2), ENGAGEMENT_TIER_STICKY, dtype=torch.long),
        delta_prev_sec=torch.full((B2, L2), 60.0),
        session_id=torch.zeros((B2, L2), dtype=torch.long),
        play_count=torch.full((B2, L2), 3.0),
        completion_ratio=torch.ones((B2, L2)),
    )
    slow_m = SlowMemoryInput(
        aspects=F.normalize(torch.randn(B2, S2, 8, 16), dim=-1),
        play_count=torch.full((B2, S2), 4.0),
        sticky_flag=torch.ones((B2, S2)),
        valid_mask=torch.ones((B2, S2), dtype=torch.bool),
    )
    cand_a = TrackV3Features(
        aspects=F.normalize(torch.randn(C2, 8, 16), dim=-1),
        arc_tokens=F.normalize(torch.randn(C2, 4, 16), dim=-1),
        dynamics_16=torch.randn(C2, 16),
    )
    out = hstu(hist_a, eng, torch.ones((B2, L2), dtype=torch.bool), cand_a, slow_memory=slow_m)
    assert not bool(torch.isfinite(out["logits"]).all().item())
    assert bool(hstu.get_ridge_pcg_status()["pcg_ok"].item()) is False


def test_b3_p1_symmetric_grad_a_non_symmetric_input_matches_fp64_under_1e6() -> None:
    torch.manual_seed(102)
    B, M, D = 2, 4, 16
    X = torch.randn(B, M, D, D, dtype=torch.float64)
    A_spd = torch.matmul(X, X.transpose(-1, -2)) / D + 5.0 * torch.eye(D, dtype=torch.float64)
    # Deliberately add a strong skew-symmetric perturbation so A_nonsym != A_nonsym^T
    E = torch.randn(B, M, D, D, dtype=torch.float64)
    A_nonsym_ref = (A_spd + 0.75 * (E - E.transpose(-1, -2))).detach().requires_grad_(True)
    b_ref = torch.randn(B, M, D, 1, dtype=torch.float64, requires_grad=True)
    g_out = torch.randn(B, M, D, 1, dtype=torch.float64)

    A_sym_ref = 0.5 * (A_nonsym_ref + A_nonsym_ref.transpose(-1, -2))
    sol_ref = torch.linalg.solve(A_sym_ref, b_ref)
    (sol_ref * g_out).sum().backward()
    assert A_nonsym_ref.grad is not None and b_ref.grad is not None

    for dev_spec in (torch.device("cpu"), SimpleNamespace(type="xla")):
        A_t = A_nonsym_ref.detach().float().requires_grad_(True)
        b_t = b_ref.detach().float().requires_grad_(True)
        sol_t = solve_spd_ridge(A_t, b_t, device=dev_spec, pcg_max_iter=128, pcg_max_rel_res_sq=1e-12)
        (sol_t * g_out.float()).sum().backward()
        assert A_t.grad is not None and b_t.grad is not None
        # Exact symmetry of grad_A
        assert float((A_t.grad - A_t.grad.transpose(-1, -2)).abs().max().item()) == 0.0
        # < 1e-6 parity against fp64 reference on direct non-symmetric A_r!
        grad_a_err = float((A_t.grad.double() - A_nonsym_ref.grad).abs().max().item())
        grad_b_err = float((b_t.grad.double() - b_ref.grad).abs().max().item())
        assert grad_a_err < 1e-6, f"Non-symmetric A_r grad_A error on {dev_spec}: {grad_a_err:.3e}"
        assert grad_b_err < 1e-6, f"Non-symmetric A_r grad_b error on {dev_spec}: {grad_b_err:.3e}"


# ---------------------------------------------------------------------------
# B4: Mmap Online UG1k Bundle (< 100 MB RSS) + SHA256 Tamper Fail-Closed
# ---------------------------------------------------------------------------


def test_b4_mmap_bundle_low_rss_and_sha256_tamper_fail_closed(tmp_path: Path) -> None:
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    v3_ckpt = tmp_path / "v3_init.pt"
    torch.save({"encoder_cfg": enc_cfg.to_dict(), "encoder_state": enc.state_dict()}, v3_ckpt)
    v3_sha = hashlib.sha256(v3_ckpt.read_bytes()).hexdigest()

    # Build a mmap bundle with a ~92 MB window_feats.npy on disk so non-mmap copies would show large RSS
    bundle_dir = tmp_path / "online_ug1k_bundle"
    n_items = 160
    s_max = 3
    t_frames = 400  # 160 * 3 * 240 * 400 * 2B = 92.16 MB
    bundle_dir, b_sha = _make_mmap_ug1k_bundle(
        bundle_dir, enc=enc, v3_sha=v3_sha, n_items=n_items, n_users=4, s_max=s_max, t_frames=t_frames
    )
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "window_feats.npy").stat().st_size > 80 * 1024 * 1024

    rss_before = _current_rss_mb()
    ev = t731.OnlineUG1kEvaluator(
        bundle_dir,
        n_users=4,
        l_fast=16,
        l_slow=16,
        expected_v3_init_sha256=v3_sha,
        expected_bundle_sha256=b_sha,
    )
    assert ev.bundle_format == "online_ug1k_mmap_v1"
    assert ev.bundle_content_sha256 == b_sha
    assert ev._bank_windows is not None
    assert isinstance(ev._bank_windows["window_feats"], np.memmap)

    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)).eval()
    # Stream-refresh with tiny batch_size=8 so peak host RSS delta stays well under 100 MB
    ev.refresh_item_bank(
        enc,
        window_feats=ev._bank_windows["window_feats"],
        window_aux=ev._bank_windows["window_aux"],
        window_mask=ev._bank_windows["window_mask"],
        batch_size=8,
    )
    rss_after = _current_rss_mb()
    rss_delta_mb = max(0.0, rss_after - rss_before)
    assert rss_delta_mb < 100.0, f"Mmap OnlineUG1kEvaluator RSS delta exceeded 100 MB: {rss_delta_mb:.2f} MB"

    m = ev.evaluate(hstu, torch.device("cpu"), encoder=enc, min_ndcg_gate=0.0)
    assert m["ug1k_bank_refreshed"] == 1.0
    assert m["ug1k_bank_stale"] == 0.0

    # Locked profile accepts valid mmap bundle dir and rejects dir missing manifest.json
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
    t731.validate_v6e1_locked_profile(locked_cfg, allow_synthetic_smoke=False, online_ug1k_npz=bundle_dir)
    empty_dir = tmp_path / "empty_bundle_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="missing manifest.json"):
        t731.validate_v6e1_locked_profile(locked_cfg, allow_synthetic_smoke=False, online_ug1k_npz=empty_dir)

    # Tamper mutant 1: flip 1 byte in aspects.npy -> MUST fail closed on SHA256 mismatch!
    asp_p = bundle_dir / "aspects.npy"
    orig_asp = asp_p.read_bytes()
    tampered_asp = bytearray(orig_asp)
    tampered_asp[-1] ^= 0xFF
    asp_p.write_bytes(bytes(tampered_asp))
    try:
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            t731.OnlineUG1kEvaluator(bundle_dir, n_users=4, l_fast=16, l_slow=16, expected_v3_init_sha256=v3_sha)
    finally:
        asp_p.write_bytes(orig_asp)

    # Tamper mutant 2: flip 1 byte in window_feats.npy -> MUST fail closed on SHA256 mismatch!
    wf_p = bundle_dir / "window_feats.npy"
    with wf_p.open("r+b") as fh:
        fh.seek(-1, os.SEEK_END)
        orig_byte = fh.read(1)
        fh.seek(-1, os.SEEK_END)
        fh.write(bytes([orig_byte[0] ^ 0xFF]))
    try:
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            t731.OnlineUG1kEvaluator(bundle_dir, n_users=4, l_fast=16, l_slow=16, expected_v3_init_sha256=v3_sha)
    finally:
        with wf_p.open("r+b") as fh:
            fh.seek(-1, os.SEEK_END)
            fh.write(orig_byte)

    # Tamper mutant 3: wrong expected_bundle_sha256 -> MUST fail closed!
    with pytest.raises(ValueError, match="bundle content SHA256 mismatch"):
        t731.OnlineUG1kEvaluator(
            bundle_dir,
            n_users=4,
            l_fast=16,
            l_slow=16,
            expected_v3_init_sha256=v3_sha,
            expected_bundle_sha256="0" * 64,
        )


# ---------------------------------------------------------------------------
# B5: Continuous p_vocal Weighting + Absent Returns None + Stage1 Anchor + causal_signals_verified
# ---------------------------------------------------------------------------


def test_b5_continuous_p_vocal_and_absent_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(201)
    # 1. Absent vocal teacher files -> RawAudioWindowStore returns None (disabling want_vocal cleanly!)
    raw_no_voc = _make_raw_audio_shard(tmp_path / "raw_no_voc", n_items=16, vocal_dim=None)
    store_no = t731.RawAudioWindowStore(raw_no_voc, vocal_dim=32)
    assert store_no.has_vocal_teachers is False
    wb_no = store_no.fetch_windows(np.arange(8, dtype=np.int64), np.ones(8, dtype=bool), device=torch.device("cpu"))
    assert wb_no["vocal_teacher_emb"] is None
    assert wb_no["vocal_teacher_mask"] is None
    assert wb_no["vocal_teacher_weight"] is None

    # Spy on encoder.forward_windows to prove return_teacher_preds=False when vocal files are absent
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg)
    seen_flags: list[bool] = []
    orig_fw = enc.forward_windows

    def _spy_fw(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        seen_flags.append(bool(kwargs.get("return_teacher_preds", False)))
        return orig_fw(*args, **kwargs)

    monkeypatch.setattr(enc, "forward_windows", _spy_fw)
    cfg_s1 = t731.Train731Config(mode="stage1_encoder", preset="tiny", anchor_622b_weight=0.0, vocal_teacher_weight=0.5)
    t731.run_stage1_encoder_step(
        encoder=enc,
        unique_window_feats=wb_no["window_feats"],
        unique_window_aux=wb_no["window_aux"],
        unique_window_mask=wb_no["window_mask"],
        unique_valid_mask=torch.ones(8, dtype=torch.bool),
        micro_bs=4,
        cfg=cfg_s1,
        vocal_teacher_emb=wb_no["vocal_teacher_emb"],
        vocal_teacher_mask=wb_no["vocal_teacher_mask"],
        vocal_teacher_weight=wb_no["vocal_teacher_weight"],
        use_bf16=False,
    )
    assert len(seen_flags) > 0 and all(f is False for f in seen_flags)
    monkeypatch.setattr(enc, "forward_windows", orig_fw)

    # 2. Continuous p_vocal weights in losses.py (exact weighted mean + NaN weight fails closed to 0)
    pred = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
    tgt = F.normalize(torch.randn(4, 32), dim=-1)
    mask = torch.tensor([True, True, True, True], dtype=torch.bool)
    p_voc = torch.tensor([0.0, 0.2, 0.8, float("nan")], dtype=torch.float32)
    loss_cont = compute_vocal_lyric_teacher_loss(pred, tgt, mask, vocal_teacher_weight=p_voc)
    per_row = 1.0 - (F.normalize(pred.detach(), dim=-1) * tgt).sum(dim=-1)
    expected = (0.2 * per_row[1] + 0.8 * per_row[2]) / (0.2 + 0.8)
    assert abs(float(loss_cont.item()) - float(expected.item())) < 1e-6
    loss_unweighted = compute_vocal_lyric_teacher_loss(pred, tgt, torch.tensor([False, True, True, False]))
    assert abs(float(loss_cont.item()) - float(loss_unweighted.item())) > 1e-4
    loss_cont.backward()
    assert pred.grad is not None and bool(torch.isfinite(pred.grad).all().item())
    assert float(pred.grad[0].abs().max().item()) == 0.0
    assert float(pred.grad[3].abs().max().item()) == 0.0

    # 3. RawAudioWindowStore loads vocal_teacher_weight.npy and sanitizes NaNs cleanly
    w_arr = np.zeros(16, dtype=np.float32)
    w_arr[0] = 0.0
    w_arr[1] = 0.25
    w_arr[2] = 0.75
    w_arr[3] = float("nan")
    m_arr = np.array([True, True, True, True] + [False] * 12, dtype=bool)
    raw_voc = _make_raw_audio_shard(
        tmp_path / "raw_voc",
        n_items=16,
        vocal_dim=enc_cfg.teacher_vocal_lyric_dim,
        vocal_weights=w_arr,
        vocal_mask=m_arr,
    )
    store_voc = t731.RawAudioWindowStore(raw_voc, vocal_dim=enc_cfg.teacher_vocal_lyric_dim)
    wb_voc = store_voc.fetch_windows(np.arange(8, dtype=np.int64), np.ones(8, dtype=bool), device=torch.device("cpu"))
    assert wb_voc["vocal_teacher_emb"] is not None
    assert wb_voc["vocal_teacher_weight"] is not None
    assert float(wb_voc["vocal_teacher_weight"][0].item()) == 0.0
    assert abs(float(wb_voc["vocal_teacher_weight"][1].item()) - 0.25) < 1e-6
    assert abs(float(wb_voc["vocal_teacher_weight"][2].item()) - 0.75) < 1e-6
    assert float(wb_voc["vocal_teacher_weight"][3].item()) == 0.0
    assert bool(wb_voc["vocal_teacher_mask"][3].item()) is False

    # Verify compute_encoder_v3_aux_losses threads vocal_teacher_weight cleanly
    aux_out = compute_encoder_v3_aux_losses(
        {"aspects": F.normalize(torch.randn(4, 8, 16), dim=-1), "pred_vocal_lyric": pred.detach()},
        vocal_teacher_emb=tgt,
        vocal_teacher_mask=mask,
        vocal_teacher_weight=p_voc,
        uniformity_cov_weight=0.0,
        uniformity_var_weight=0.0,
        cross_aspect_decorr_weight=0.0,
        anchor_622b_weight=0.0,
        optional_teacher_weight=1.0,
    )
    assert abs(float(aux_out.optional_teachers.item()) - float(expected.item())) < 1e-6


def test_b5_p1_stage1_anchor_v3_aspect_and_causal_signals_verified(tmp_path: Path) -> None:
    torch.manual_seed(202)
    # 1. run_stage1_encoder_step gates ref_622b_encoder on anchor_v3_aspect_weight > 0 even when anchor_622b_weight == 0!
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg)
    ref_enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    for p in ref_enc.parameters():
        p.requires_grad = False
    wf = torch.randn(8, 2, 240, 36)
    wa = torch.randn(8, 2, 36, 4)
    wm = torch.ones(8, 2, dtype=torch.bool)
    uvm = torch.ones(8, dtype=torch.bool)

    enc.zero_grad(set_to_none=True)
    cfg = t731.Train731Config(
        mode="stage1_encoder",
        preset="tiny",
        anchor_622b_weight=0.0,
        anchor_v3_aspect_weight=0.50,
        uniformity_cov_weight=0.0,
        uniformity_var_weight=0.0,
        cross_aspect_decorr_weight=0.0,
        preview_crop_prob=0.0,
    )
    res = t731.run_stage1_encoder_step(
        encoder=enc,
        unique_window_feats=wf,
        unique_window_aux=wa,
        unique_window_mask=wm,
        unique_valid_mask=uvm,
        micro_bs=4,
        cfg=cfg,
        ref_622b_encoder=ref_enc,
        use_bf16=False,
    )
    assert "loss_anchor_v3_aspect" in res
    assert float(res["loss_anchor_v3_aspect"].item()) > 1e-4
    assert float(res["loss_total"].item()) > 1e-4
    has_live_grad = any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in enc.parameters())
    assert has_live_grad

    # 2. MegaTasteGraphSampler fails closed if causal_signals_verified is explicitly False
    bad_causal = _make_mega_shard(tmp_path / "bad_causal", causal_signals_verified=False)
    with pytest.raises(RuntimeError, match="causal_signals_verified"):
        t731.MegaTasteGraphSampler(bad_causal, batch_size=4, l_fast=16, l_slow=16, k_causal=4)

    ok_causal = _make_mega_shard(tmp_path / "ok_causal", causal_signals_verified=True)
    samp_ok = t731.MegaTasteGraphSampler(ok_causal, batch_size=4, l_fast=16, l_slow=16, k_causal=4)
    assert samp_ok.train_users.size >= 4


# ---------------------------------------------------------------------------
# B6: Locked-Profile Resume Fail-Closed + AsyncPrefetch 0.00e+00 Parity + Best Preservation + Drive P1s
# ---------------------------------------------------------------------------


def test_b6_locked_profile_resume_unlocked_ckpt_fails_closed(tmp_path: Path) -> None:
    mega_dir = _make_mega_shard(tmp_path / "mega")
    raw_dir = _make_raw_audio_shard(tmp_path / "audio")
    enc_cfg = EncoderV3Config.tiny()
    enc0 = EncoderV3ChunkAggNet(enc_cfg).eval()
    v3_ckpt = tmp_path / "v3_init.pt"
    torch.save({"encoder_cfg": enc_cfg.to_dict(), "encoder_state": enc0.state_dict()}, v3_ckpt)
    v3_sha = hashlib.sha256(v3_ckpt.read_bytes()).hexdigest()
    bundle_dir, _ = _make_mmap_ug1k_bundle(tmp_path / "ug1k_bundle", enc=enc0, v3_sha=v3_sha)

    # Train 1 step UNLOCKED (corrected_logq=False, pop_prior_alpha=0.0)
    unlocked_out = tmp_path / "unlocked_run"
    unlocked_cfg = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=4,
        l_fast=16,
        l_slow=16,
        k_causal=4,
        u_static=16,
        micro_bs=8,
        queue_size=8,
        steps=1,
        save_every=1,
        log_every=1,
        corrected_logq=False,
        pop_prior_alpha=0.0,
        v6e1_locked_profile=False,
    )
    t731.run_mega_training(
        unlocked_cfg,
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        init_encoder_ckpt=v3_ckpt,
        out_dir=unlocked_out,
        device_spec="cpu",
    )
    ckpt_unlocked = unlocked_out / "ckpt_731_latest.pt"
    assert ckpt_unlocked.is_file()

    # Attempt to resume unlocked checkpoint with --v6e1-locked-profile -> MUST FAIL CLOSED!
    locked_resume_cfg = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=4,
        l_fast=16,
        l_slow=16,
        k_causal=4,
        u_static=16,
        micro_bs=8,
        queue_size=8,
        steps=2,
        save_every=1,
        log_every=1,
        v6e1_locked_profile=True,
        corrected_logq=True,
        pop_prior_alpha=0.50,
        top4_aspect_prior_logit=0.35,
        batch_hubness_alpha=0.50,
        online_ug1k_min_ndcg=0.14,
        halt_on_collapse=True,
    )
    with pytest.raises(ValueError, match="FAIL-CLOSED \\(--v6e1-locked-profile\\)"):
        t731.run_mega_training(
            locked_resume_cfg,
            mega_shard_dir=mega_dir,
            audio_shard_dir=raw_dir,
            resume_path=ckpt_unlocked,
            online_ug1k_npz=bundle_dir,
            online_ug1k_expected_sha256=v3_sha,
            out_dir=tmp_path / "locked_resume_out",
            device_spec="cpu",
        )


def test_b6_async_prefetch_cpu_only_and_zero_drift_preemption_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mega_dir = _make_mega_shard(tmp_path / "mega")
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
        seed=313,
    )

    # 1. Sync 4-step reference
    out_sync = tmp_path / "sync4"
    t731.run_mega_training(
        t731.Train731Config(**base_kw, steps=4, async_prefetch=False),
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        init_encoder_ckpt=v3_ckpt,
        out_dir=out_sync,
        device_spec="cpu",
    )
    ckpt_sync = torch.load(out_sync / "ckpt_731_latest.pt", map_location="cpu", weights_only=False)

    # 2. Async 4-step uninterrupted (also capture step-2 snapshot + verify worker thread only produces CPU tensors)
    out_async = tmp_path / "async4"
    step2_snap = tmp_path / "async_step2.pt"
    orig_save = t731._save_atomic_checkpoint
    worker_non_cpu: list[str] = []
    orig_to = torch.Tensor.to

    def _spy_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if threading.current_thread().name == "eigenrhythm-prefetch":
            dev = kwargs.get("device", args[0] if args and isinstance(args[0], (torch.device, str)) else None)
            if dev is not None and str(dev) != "cpu":
                worker_non_cpu.append(str(dev))
        return orig_to(self, *args, **kwargs)

    def _capture_s2(path: Path, payload: dict[str, Any]) -> Path:
        rp = orig_save(path, payload)
        if path.name == "ckpt_731_latest.pt" and int(payload.get("step", 0)) == 2 and not step2_snap.exists():
            orig_save(step2_snap, payload)
        return rp

    monkeypatch.setattr(torch.Tensor, "to", _spy_to)
    monkeypatch.setattr(t731, "_save_atomic_checkpoint", _capture_s2)
    try:
        t731.run_mega_training(
            t731.Train731Config(**base_kw, steps=4, async_prefetch=True),
            mega_shard_dir=mega_dir,
            audio_shard_dir=raw_dir,
            init_encoder_ckpt=v3_ckpt,
            out_dir=out_async,
            device_spec="cpu",
        )
    finally:
        monkeypatch.setattr(torch.Tensor, "to", orig_to)
        monkeypatch.setattr(t731, "_save_atomic_checkpoint", orig_save)

    assert worker_non_cpu == [], f"Worker thread called .to(non-cpu): {worker_non_cpu}"
    assert not any(t.name == "eigenrhythm-prefetch" and t.is_alive() for t in threading.enumerate())
    ckpt_async = torch.load(out_async / "ckpt_731_latest.pt", map_location="cpu", weights_only=False)

    # 3. Preemption resume from step 2 with async_prefetch=True -> MUST achieve exact 0.00e+00 parity!
    out_resume = tmp_path / "async_resume"
    t731.run_mega_training(
        t731.Train731Config(**base_kw, steps=4, async_prefetch=True),
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        resume_path=step2_snap,
        out_dir=out_resume,
        device_spec="cpu",
    )
    ckpt_resume = torch.load(out_resume / "ckpt_731_latest.pt", map_location="cpu", weights_only=False)
    assert not any(t.name == "eigenrhythm-prefetch" and t.is_alive() for t in threading.enumerate())

    max_diff_sync_async = 0.0
    max_diff_sync_resume = 0.0
    for state_key in ("hstu_state", "encoder_state"):
        for k in ckpt_sync[state_key]:
            d1 = float((ckpt_sync[state_key][k].float() - ckpt_async[state_key][k].float()).abs().max().item())
            d2 = float((ckpt_sync[state_key][k].float() - ckpt_resume[state_key][k].float()).abs().max().item())
            max_diff_sync_async = max(max_diff_sync_async, d1)
            max_diff_sync_resume = max(max_diff_sync_resume, d2)
    assert max_diff_sync_async == 0.0, f"Sync vs async weight drift: {max_diff_sync_async:.3e}"
    assert max_diff_sync_resume == 0.0, f"Sync vs async preemption-resume weight drift: {max_diff_sync_resume:.3e}"


def test_b6_best_ckpt_preserved_on_preemption_between_eval_and_save(tmp_path: Path) -> None:
    mega_dir = _make_mega_shard(tmp_path / "mega")
    raw_dir = _make_raw_audio_shard(tmp_path / "audio")
    enc_cfg = EncoderV3Config.tiny()
    enc0 = EncoderV3ChunkAggNet(enc_cfg).eval()
    v3_ckpt = tmp_path / "v3_init.pt"
    torch.save({"encoder_cfg": enc_cfg.to_dict(), "encoder_state": enc0.state_dict()}, v3_ckpt)

    out_dir = tmp_path / "best_guard"
    cfg1 = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=4,
        l_fast=16,
        l_slow=16,
        k_causal=4,
        u_static=16,
        micro_bs=8,
        queue_size=8,
        steps=1,
        save_every=1,
        log_every=1,
        seed=404,
    )
    t731.run_mega_training(
        cfg1,
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        init_encoder_ckpt=v3_ckpt,
        out_dir=out_dir,
        val_batches=1,
        eval_every=1,
        device_spec="cpu",
    )

    # Simulate preemption between eval_every and save_every:
    # ckpt_731_latest.pt has stale best_val_loss=5.0, while ckpt_731_best.pt on disk has superior 0.0001!
    latest_p = out_dir / "ckpt_731_latest.pt"
    best_p = out_dir / "ckpt_731_best.pt"
    latest_obj = torch.load(latest_p, map_location="cpu", weights_only=False)
    latest_obj["best_val_loss"] = 5.0
    torch.save(latest_obj, latest_p)

    best_obj = dict(latest_obj)
    best_obj["best_val_loss"] = 0.0001
    best_obj["sentinel_best_marker"] = "DO_NOT_OVERWRITE"
    torch.save(best_obj, best_p)

    cfg2 = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=4,
        l_fast=16,
        l_slow=16,
        k_causal=4,
        u_static=16,
        micro_bs=8,
        queue_size=8,
        steps=2,
        save_every=1,
        log_every=1,
        seed=404,
    )
    res2 = t731.run_mega_training(
        cfg2,
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        resume_path=latest_p,
        out_dir=out_dir,
        val_batches=1,
        eval_every=1,
        device_spec="cpu",
    )
    assert res2["best_val_loss"] == pytest.approx(0.0001)
    best_after = torch.load(best_p, map_location="cpu", weights_only=False)
    assert best_after.get("sentinel_best_marker") == "DO_NOT_OVERWRITE"
    assert best_after["best_val_loss"] == pytest.approx(0.0001)


def test_b6_p1_optimizer_after_freeze_restore_and_drive_308_range_quota_and_wall_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Resume hstu_only ckpt saved with freeze_w_item=True while CLI requests freeze_w_item=False:
    # restored train_cfg sets freeze_w_item=True and opt is built AFTER restore so load_state_dict succeeds!
    mega_dir = _make_mega_shard(tmp_path / "mega")
    rng = np.random.default_rng(505)
    emb_npz = tmp_path / "emb.npz"
    d_asp = EncoderV3Config.tiny().d_aspect
    asp = rng.standard_normal((40, 8, d_asp)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    np.savez(
        emb_npz,
        aspects=asp,
        arc_tokens=rng.standard_normal((40, 4, d_asp)).astype(np.float32),
        dynamics_16=rng.standard_normal((40, 16)).astype(np.float32),
    )
    out_p1 = tmp_path / "p1_freeze"
    t731.run_mega_training(
        t731.Train731Config(
            mode="hstu_only",
            preset="tiny",
            batch_size=4,
            l_fast=16,
            l_slow=16,
            k_causal=4,
            u_static=16,
            micro_bs=8,
            queue_size=8,
            steps=1,
            save_every=1,
            log_every=1,
            freeze_w_item=True,
        ),
        mega_shard_dir=mega_dir,
        preextracted_emb_path=emb_npz,
        out_dir=out_p1,
        device_spec="cpu",
    )
    res_p1 = t731.run_mega_training(
        t731.Train731Config(
            mode="hstu_only",
            preset="tiny",
            batch_size=4,
            l_fast=16,
            l_slow=16,
            k_causal=4,
            u_static=16,
            micro_bs=8,
            queue_size=8,
            steps=2,
            save_every=1,
            log_every=1,
            freeze_w_item=False,  # intentionally opposite of ckpt's saved freeze_w_item=True
        ),
        mega_shard_dir=mega_dir,
        preextracted_emb_path=emb_npz,
        resume_path=out_p1 / "ckpt_731_latest.pt",
        out_dir=out_p1,
        device_spec="cpu",
    )
    assert res_p1["status"] == "completed" and res_p1["steps_completed"] == 2

    # 2. NativeDriveV3Uploader HTTP 308 partial Range header + 750 GB / 24h rolling quota cap
    tok_p = tmp_path / "tok.txt"
    tok_p.write_text("dummy_tok", encoding="utf-8")
    payload_bytes = bytes(range(256)) * 4096  # 1 MiB
    f_p = tmp_path / "ckpt_1mb.bin"
    f_p.write_bytes(payload_bytes)
    good_md5 = hashlib.md5(payload_bytes).hexdigest()

    received = bytearray()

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

    put_count = {"n": 0}

    def _range_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        if req.get_method() == "GET" and "q=" in req.full_url:
            return _FakeResp(json.dumps({"files": []}).encode("utf-8"))
        if req.get_method() == "POST":
            received.clear()
            return _FakeResp(b"", headers={"Location": "https://upload.example/s308"})
        if req.get_method() == "PUT":
            put_count["n"] += 1
            data = req.data or b""
            cr = req.headers.get("Content-range") or req.headers.get("Content-Range") or ""
            start_b = int(cr.split(" ")[1].split("-")[0])
            assert start_b == len(received), f"Expected resume offset {len(received)}, got {start_b}"
            # On first PUT, simulate Drive accepting only HALF the chunk and returning 308 with Range!
            if put_count["n"] == 1:
                half = len(data) // 2
                received.extend(data[:half])
                raise urllib.error.HTTPError(
                    req.full_url,
                    308,
                    "Resume Incomplete",
                    {"Range": f"bytes=0-{len(received) - 1}"},
                    io.BytesIO(b""),
                )
            received.extend(data)
            if len(received) < len(payload_bytes):
                raise urllib.error.HTTPError(
                    req.full_url,
                    308,
                    "Resume Incomplete",
                    {"Range": f"bytes=0-{len(received) - 1}"},
                    io.BytesIO(b""),
                )
            return _FakeResp(
                json.dumps({"id": "fid308", "size": str(len(received)), "md5Checksum": hashlib.md5(received).hexdigest()}).encode("utf-8")
            )
        raise AssertionError(f"Unexpected request: {req.get_method()} {req.full_url}")

    now_t = {"t": 1000.0}
    up = t731.NativeDriveV3Uploader(
        folder_id="fld",
        token_file=tok_p,
        chunk_bytes=512 * 1024,
        urlopen_fn=_range_urlopen,
        max_retries=2,
        base_backoff_sec=0.0,
        daily_quota_bytes=len(payload_bytes) + 1024,  # allows 1 upload per 24h window
        quota_window_sec=86400.0,
        clock_fn=lambda: now_t["t"],
    )
    r1 = up.upload_file(f_p)
    assert r1["uploaded"] is True
    assert bytes(received) == payload_bytes
    assert r1["md5"] == good_md5
    assert put_count["n"] >= 3  # proves partial 308 Range re-sent the unacknowledged half!

    # Second upload within 24h exceeds daily_quota_bytes -> blocked cleanly without raising!
    r2 = up.upload_file(f_p)
    assert r2["uploaded"] is False
    assert r2["reason"] == "drive_daily_quota_cap_reached"

    # Advancing clock past 24h prunes history and allows upload again
    now_t["t"] += 86401.0
    r3 = up.upload_file(f_p)
    assert r3["uploaded"] is True

    # 3. Wall-clock Drive backup cadence triggers checkpoint+upload even when save_every=999
    uploads_seen: list[str] = []

    class _StubUploader(t731.NativeDriveV3Uploader):
        def upload_file(self, local_path: str | Path, *, remote_name: str | None = None) -> dict[str, Any]:
            uploads_seen.append(Path(local_path).name)
            return {"uploaded": True, "name": Path(local_path).name}

    stub_up = _StubUploader(folder_id="fld", token_file=tok_p)
    raw_dir = _make_raw_audio_shard(tmp_path / "audio_wall")
    # Advance time.monotonic by 2000s between steps so drive_backup_interval_sec=1800 fires at step 1!
    wall_t = {"t": 100.0}

    def _fake_mono() -> float:
        wall_t["t"] += 1000.0
        return wall_t["t"]

    monkeypatch.setattr(t731.time, "monotonic", _fake_mono)
    out_wall = tmp_path / "wall_out"
    t731.run_mega_training(
        t731.Train731Config(
            mode="stage1_encoder",
            preset="tiny",
            batch_size=4,
            l_fast=16,
            l_slow=16,
            k_causal=4,
            u_static=16,
            micro_bs=8,
            steps=2,
            save_every=999,
            log_every=2,
            anchor_622b_weight=0.0,
            drive_backup_interval_sec=1800.0,
        ),
        mega_shard_dir=mega_dir,
        audio_shard_dir=raw_dir,
        uploader=stub_up,
        out_dir=out_wall,
        device_spec="cpu",
    )
    assert "ckpt_731_latest.pt" in uploads_seen
    assert (out_wall / "ckpt_731_latest.pt").is_file()
