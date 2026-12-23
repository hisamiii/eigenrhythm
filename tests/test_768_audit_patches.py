"""Regression tests for #768 Swarm #1/#2 audit patches + #731 v3 anti-drift fixes."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.audio_hstu import (
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
    GradedEngagement,
    TrackV3Features,
)
from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist
from eigenrhythm.encoder_v3 import (
    EncoderV3ChunkAggNet,
    EncoderV3Config,
    TemperedAttentiveStatsPool,
    compute_v3_aspect_anchor_loss,
)
from eigenrhythm.encoder_v1.model import AttentiveStatsPool


def test_w2_er_17_artist_space_alignment_and_jamendo_fail_closed(tmp_path: Path) -> None:
    import build_731_harvest_manifest as bm

    bl = ZeroLeakageBlocklist()
    bl.final_test_track_indices = {1, 3}
    bl.final_test_artist_ids = {999, 1005}  # old wave34 space (> current n_artists=4)
    cat_aids = np.array([0, 2, 1, 3, 2], dtype=np.int32)

    w34_p = tmp_path / "wave34_train_manifest.json"
    w34_p.write_text(
        '[{"orig_idx": 1, "artist_id": 999}, {"orig_idx": 3, "artist_id": 1005}, {"orig_idx": 4, "artist_id": 999}]',
        encoding="utf-8",
    )
    info = bm.align_final_test_artist_ids_to_catalog(bl, cat_aids, wave34_manifest_path=w34_p)
    assert info["aligned_final_test_artist_ids"] == 2
    assert bl.final_test_artist_ids == {2, 3}
    assert max(bl.final_test_artist_ids) < 4

    # Track 4 shares current artist_id=2 with final_test track 1 -> must be blocked!
    blocked_ft, reason_ft = bm._is_candidate_blocked(
        {"candidate_id": "fma:4", "record_type": "track", "catalog_idx": 4, "catalog_artist_id": 2, "artist": "X"},
        bl,
    )
    assert blocked_ft and reason_ft == "final_test_artist_id"

    # Jamendo track with empty artist identity must fail closed
    blocked_jam, reason_jam = bm._is_candidate_blocked(
        {
            "candidate_id": "jamendo_full:900001",
            "record_type": "track",
            "catalog_idx": None,
            "catalog_artist_id": None,
            "artist": "",
            "title": "",
            "norm_artist": "",
            "norm_title": "",
        },
        bl,
    )
    assert blocked_jam and reason_jam == "missing_artist_identity_fail_closed"


def test_w2_er_17_decode_stereo_24k_raises_on_garbage() -> None:
    import extract_731_v3_stores_v6e1 as ex

    with pytest.raises(RuntimeError):
        ex.decode_stereo_24k(b"not-valid-audio-bytes-1234567890" * 32)


def test_w2_er_13_allow_mask_zero_leakage_zca_and_ug1k_dt_sess() -> None:
    import eval_731_v3_hstu as ev

    rng = np.random.default_rng(42)
    N, M, D = 80, 8, 16
    asp = rng.standard_normal((N, M, D)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-8)

    allow_mask = np.ones(N, dtype=bool)
    allow_mask[60:] = False  # held-out test tracks

    z1 = ev.zca_whiten_aspects_preserve_frame(asp, allow_mask=allow_mask)
    asp_perturbed = asp.copy()
    asp_perturbed[60:] = rng.standard_normal((20, M, D)).astype(np.float32) * 50.0
    z2 = ev.zca_whiten_aspects_preserve_frame(asp_perturbed, allow_mask=allow_mask)
    # Allowed rows must be 100% invariant to held-out test tracks (zero transductive leakage)
    np.testing.assert_allclose(z1[:60], z2[:60], atol=1e-6, rtol=1e-6)

    # ug1k fast-window truncation preserves boundary h_dt[0] and cumulative h_sess
    events = [(1000, 0), (5000, 1), (10000, 2), (10100, 3), (20000, 4)]
    sp = SimpleNamespace(train_events=events, seen_artists={0}, test_tracks={5})
    ub = ev.build_hstu_user_batches_ug1k([sp], l_fast=3, l_slow=4)
    # Full events: dt = [0, 4000, 5000, 100, 9900], sess = [0, 1, 2, 2, 3]
    # Last 3 events (indices 2, 3, 4): dt = [5000, 100, 9900], sess = [2, 2, 3]
    assert ub["h_dt"][0, 0] == pytest.approx(5000.0)
    assert ub["h_dt"][0, 1] == pytest.approx(100.0)
    assert ub["h_dt"][0, 2] == pytest.approx(9900.0)
    assert ub["h_sess"][0, :3].tolist() == [2, 2, 3]


def test_w2_er_07_tempered_pool_fp16_overflow_guard() -> None:
    base = AttentiveStatsPool(16)
    pool = TemperedAttentiveStatsPool(base, temperature=3.0).half()
    x = torch.randn(2, 12, 16, dtype=torch.float16) * 10.0
    x[0, 0, 0] = torch.tensor(400.0, dtype=torch.float16)
    out = pool(x)
    assert torch.isfinite(out).all()


def test_w2_er_11_arc_maxsim_masks_zero_tokens() -> None:
    cfg = AudioHSTUConfig.tiny(d_aspect=16, maxsim_temp=0.0)
    model = AudioHSTUColBERT(cfg).eval()
    with torch.no_grad():
        model.arc_bonus_weight.fill_(1.0)
    B, C, M, D, R = 1, 2, 8, 16, 4
    q_pos = torch.zeros(B, cfg.n_pos_prototypes, M, D)
    g_u = torch.full((B, M), 1.0 / M)
    q_arc = torch.zeros(B, D)
    q_arc[0, 0] = 1.0
    user_state = {
        "q_pos": q_pos,
        "g_u": g_u,
        "q_arc": q_arc,
        "q_neg": torch.zeros(B, cfg.n_neg_prototypes, M, D),
        "w_neg": torch.zeros(B, cfg.n_neg_prototypes),
        "has_neg": torch.zeros(B, dtype=torch.bool),
    }
    # Candidate 0: 1 genuine negative-dot token + 3 zero padded tokens
    # Candidate 1: 4 genuine tokens (1 same negative-dot + 3 slightly less negative)
    c_arc = torch.zeros(C, R, D)
    c_arc[0, 0, 0] = -1.0
    c_arc[1, :, 0] = torch.tensor([-1.0, -0.5, -0.5, -0.5])
    cand = TrackV3Features(
        aspects=torch.zeros(C, M, D),
        arc_tokens=c_arc,
        dynamics_16=torch.zeros(C, 16),
    )
    out = model.score_candidates(user_state, cand, apply_csls=False)
    # Candidate 1 (-0.5) MUST strictly beat Candidate 0 (-1.0), never inverted by zero tokens pinning to 0.0!
    assert float(out["logits"][0, 1].detach()) > float(out["logits"][0, 0].detach())


def test_w2_er_12_hstu_loss_empty_batch_no_crash_or_nan() -> None:
    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    out = loss_fn(
        logits=torch.zeros((0, 4)),
        pos_mask=torch.zeros((0, 4), dtype=torch.bool),
        q_pos=torch.zeros((0, 2, 8, 16)),
        g_u=torch.zeros((0, 8)),
    )
    assert torch.isfinite(out.total)
    assert torch.isfinite(out.proto_balance)
    assert out.gate_entropy is not None and torch.isfinite(out.gate_entropy)


def test_w2_er_03_pcg_vs_cholesky_and_nan_guard() -> None:
    # Directly verify masked 32-step Jacobi-PCG matches Cholesky on repeat-heavy low-lam Gram matrix
    torch.manual_seed(0)
    B, M, L, D = 2, 8, 64, 32
    H = torch.randn(B, L, M, D)
    H[:, 10:50] = H[:, 0:1]  # repeat-heavy history
    H = torch.nn.functional.normalize(H, dim=-1)
    eye = torch.eye(D).view(1, 1, D, D)
    A = torch.einsum("blai,blaj->baij", H, H) + 1.0 * eye
    A = 0.5 * (A + A.transpose(-1, -2))
    rhs = H.sum(dim=1).unsqueeze(-1)

    L_chol = torch.linalg.cholesky(A)
    sol_exact = torch.cholesky_solve(rhs, L_chol).squeeze(-1)

    diag_inv = 1.0 / torch.diagonal(A, dim1=-2, dim2=-1).unsqueeze(-1).clamp_min(1e-6)
    x_cg = rhs * diag_inv
    r_cg = rhs - torch.matmul(A, x_cg)
    z_cg = r_cg * diag_inv
    p_cg = z_cg
    rz_cg = (r_cg * z_cg).sum(dim=-2, keepdim=True)
    tol_sq = 1e-12 * (rhs * rhs).sum(dim=-2, keepdim=True).clamp_min(1e-12)
    for _ in range(32):
        r_nsq = (r_cg * r_cg).sum(dim=-2, keepdim=True)
        active = (r_nsq > tol_sq) & (rz_cg > 1e-24)
        Ap = torch.matmul(A, p_cg)
        pAp = (p_cg * Ap).sum(dim=-2, keepdim=True)
        ok = active & (pAp > 1e-24) & torch.isfinite(pAp)
        alpha = torch.where(ok, rz_cg / pAp.clamp_min(1e-24), torch.zeros_like(rz_cg))
        x_cg = x_cg + alpha * p_cg
        r_cg = r_cg - alpha * Ap
        z_cg = r_cg * diag_inv
        rz_new = (r_cg * z_cg).sum(dim=-2, keepdim=True)
        beta = torch.where(ok & (rz_cg > 1e-24), rz_new / rz_cg.clamp_min(1e-24), torch.zeros_like(rz_new))
        p_cg = torch.where(ok, z_cg + beta * p_cg, p_cg)
        rz_cg = torch.where(ok, rz_new, rz_cg)
    sol_pcg = x_cg.squeeze(-1)
    cos = torch.nn.functional.cosine_similarity(sol_exact, sol_pcg, dim=-1)
    assert float(cos.min()) > 0.9999


def test_w2_er_02_preextracted_store_applies_zca_and_no_double_whiten(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    rng = np.random.default_rng(11)
    raw = rng.standard_normal((32, 8, 16)).astype(np.float32) + 2.0
    raw /= np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-8)
    mu, mat = tr.fit_aspect_p01_zca(raw, eps_ratio=0.02)
    expected = tr.apply_aspect_p01_zca(raw, mu, mat)

    # Unbaked store with sidecar zca_mu/zca_mat MUST apply ZCA on load
    p_raw = tmp_path / "unbaked.npz"
    np.savez(p_raw, aspects=raw, zca_mu=mu, zca_mat=mat, aspect_zca_enabled=np.array(False))
    st_raw = tr.PreExtractedV3EmbeddingStore(p_raw, n_aspects=8, d_aspect=16)
    np.testing.assert_allclose(st_raw.aspects, expected, atol=1e-5)

    # Baked store MUST NOT double-whiten even if aspect_zca_state is passed on resume
    p_baked = tmp_path / "baked.npz"
    np.savez(p_baked, aspects=expected, aspect_zca_enabled=np.array(True))
    st_baked = tr.PreExtractedV3EmbeddingStore(
        p_baked,
        n_aspects=8,
        d_aspect=16,
        aspect_zca_state={"mu": torch.from_numpy(mu), "mat": torch.from_numpy(mat), "enabled": True},
    )
    np.testing.assert_allclose(st_baked.aspects, expected, atol=1e-5)


def test_w1_audit12_bf16_window_store_no_fp16_overflow(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    wf = np.full((2, 2, 240, 4), 100000.0, dtype=np.float32)
    wa = np.full((2, 2, 4, 4), 1e-10, dtype=np.float32)
    wm = np.ones((2, 2), dtype=bool)
    np.save(tmp_path / "window_feats.npy", wf)
    np.save(tmp_path / "window_aux.npy", wa)
    np.save(tmp_path / "window_mask.npy", wm)

    store = tr.RawAudioWindowStore(tmp_path)
    out = store.fetch_windows(
        np.array([0, 1]),
        np.array([True, True]),
        device=torch.device("cpu"),
        keep_windows_on_host=True,
        window_dtype=torch.bfloat16,
    )
    assert out["window_feats"].dtype == torch.bfloat16
    assert torch.isfinite(out["window_feats"]).all()
    assert float(out["window_aux"].abs().min()) > 0.0


def test_w2_er_04_and_part2_online_eval_refresh_and_provenance(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    hstu = AudioHSTUColBERT(hstu_cfg).eval()

    N, U, Lf, Ls = 8, 2, 4, 4
    npz_p = tmp_path / "online_bundle.npz"
    np.savez(
        npz_p,
        aspects=np.zeros((N, enc_cfg.n_aspects, enc_cfg.d_aspect), dtype=np.float32),
        arc_tokens=np.zeros((N, enc_cfg.n_arc_tokens, enc_cfg.d_aspect), dtype=np.float32),
        dynamics_16=np.zeros((N, enc_cfg.dynamics_dim), dtype=np.float32),
        v3_init_sha256=np.array("e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6"),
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
        pool_idx=np.array([2, 3, 4, 5, 2, 3, 4, 5], dtype=np.int64),
        target_ptr=np.array([0, 1, 2], dtype=np.int64),
        target_idx=np.array([3, 4], dtype=np.int64),
    )

    # Provenance mismatch MUST fail closed
    with pytest.raises(ValueError, match="provenance mismatch"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=Lf, l_slow=Ls, expected_v3_init_sha256="11773c436328905af3515b45cc71b934fa8f8499f71abdaa06fd4311f98cebde")

    # Matching provenance succeeds and refreshes item bank from live encoder
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=Lf, l_slow=Ls, expected_v3_init_sha256="e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6")
    assert float(np.abs(ev.cat_asp).max()) == 0.0
    bw = {
        "window_feats": torch.randn(N, enc_cfg.max_windows, 240, 36),
        "window_aux": torch.randn(N, enc_cfg.max_windows, 36, 4),
        "window_mask": torch.ones(N, enc_cfg.max_windows, dtype=torch.bool),
    }
    res = ev.evaluate(hstu, torch.device("cpu"), encoder=enc, refresh_bank_windows=bw)
    assert res["ug1k_bank_refreshed"] == 1.0
    assert res["ug1k_bank_stale"] == 0.0
    assert ev.bank_refresh_count == 1
    assert float(np.abs(ev.cat_asp).max()) > 0.1


def test_w2_er_16_harvest_headers_sidecar_and_opus_contract(tmp_path: Path) -> None:
    import harvest_731_audio_colab as hv

    # 1. _request_with_retry preserves caller headers across retries
    seen_headers: list[dict] = []
    calls = {"n": 0}

    def fake_req(method, url, headers=None, **kwargs):
        seen_headers.append(dict(headers or {}))
        calls["n"] += 1
        resp = MagicMock()
        resp.status_code = 503 if calls["n"] == 1 else 200
        return resp

    sess = MagicMock()
    sess.request.side_effect = fake_req
    client = hv.DriveV3Client(lambda: "tok", session=sess, max_retries=3)
    resp = client._request_with_retry("POST", "https://example.com", headers={"X-Upload-Content-Length": "123"})
    assert resp.status_code == 200
    assert len(seen_headers) == 2
    assert seen_headers[0]["X-Upload-Content-Length"] == "123"
    assert seen_headers[1]["X-Upload-Content-Length"] == "123"

    # 2. Non-48kHz Opus request fails closed
    with pytest.raises(ValueError, match="48000 Hz"):
        hv.verify_and_transcode_audio(tmp_path / "x.wav", tmp_path, "stem", preserve_codec=False, samplerate=24000)


def test_part2_phase2_anti_drift_mean_norm_and_v3_aspect_anchor() -> None:
    import train_731_v6e1 as tr

    torch.manual_seed(7)
    enc_cfg = EncoderV3Config.tiny()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    encoder = EncoderV3ChunkAggNet(enc_cfg)
    ref_encoder = copy.deepcopy(encoder).eval()
    for p in ref_encoder.parameters():
        p.requires_grad = False
    hstu = AudioHSTUColBERT(hstu_cfg)
    encoder.configure_stage2_unfreezing(1)

    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    moco = tr.MoCoAspectQueue(
        queue_size=4,
        n_aspects=enc_cfg.n_aspects,
        d_aspect=enc_cfg.d_aspect,
        n_arc=enc_cfg.n_arc_tokens,
        dyn_dim=enc_cfg.dynamics_dim,
    )
    cfg = tr.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=2,
        u_static=4,
        micro_bs=2,
        mean_norm_weight=5.0,
        uniformity_cov_weight=2.0,
        anchor_v3_aspect_weight=0.25,
        lr_hstu=5e-5,
        freeze_w_item=True,
    )
    opt = tr.build_optimizer(encoder, hstu, cfg)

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

    # 2-step Phase-2 run: step 1 has ~0 v3_aspect anchor loss; step 2 has finite >0 anchor loss & grads
    res_list = []
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        res = tr.run_v3_gradcache_step(
            encoder=encoder,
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
            ref_622b_encoder=ref_encoder,
            use_bf16=False,
        )
        assert torch.isfinite(res["loss_total"])
        assert torch.isfinite(res["loss_anchor_v3_aspect"])
        res_list.append(float(res["loss_anchor_v3_aspect"].item()))
        opt.step()

    assert res_list[0] < 1e-4
    # After step 1 update, anchor_v3_aspect actively pulls back against drift
    assert res_list[1] > 0.0
    # Verify direct compute_v3_aspect_anchor_loss gradient flow
    a_pred = torch.randn(4, 8, 16, requires_grad=True)
    a_ref = torch.randn(4, 8, 16)
    l_v3 = compute_v3_aspect_anchor_loss({"aspects": a_pred}, {"aspects": a_ref})
    l_v3.backward()
    assert a_pred.grad is not None and torch.isfinite(a_pred.grad).all() and float(a_pred.grad.abs().max()) > 0.0
