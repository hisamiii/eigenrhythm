#!/usr/bin/env python3
"""Comprehensive regression & adversarial mutant suite closing Eigen Gate R1 P0/P1/P2 blockers.

Verifies:
  - P0-1 / P0-7: v3_init_from_622b.pt alignment (teacher_vocal_lyric_dim=2048, train-only SVD seed,
    SHA-256 sync across launch_commands.sh, cat5_verify_online_ug1k_bundle.py, PRELAUNCH_RUNBOOK.md).
  - P0-2 / P0-3: AuT DEFAULT_TEACHER_DIM=2048, EncoderV3Config backward-compat 1280 loading,
    --vocal-teacher-dir wiring in train_731_v6e1.py (with fail-closed dim/missing checks), and
    strictly single-pass -16 dBFS RMS normalization (never double-RMS).
  - P0-4 / P1-3: #852 V6E1 MFU flags in launch_commands.sh, T=240 HBM estimator across
    hstu_only / stage1_encoder / joint_cotrain (packed vs unpacked, ref_622b_bf16_gib > 0),
    and zero rclone / legacy .npz references.
  - P1-1: XLA safety in sdpo_drpo.py, tapered_whitening_atyp.py, and light_user_bayes.py
    (no dynamic bool indexing, XLA-guarded finite checks, amp_device_type autocast disable).
  - P1-2: use_esc=True parity with #852 prefix-sharing (forward_frozen_prefix /
    forward_features_from_prefix / forward_windows_from_prefix), while keeping use_esc=False default.
  - P1-4: Gate 1 assert_zero_leakage (max_abs_diff == 0.0) with allow_mask in posterior_calib.py
    and oof_features.py (plus mutants proving omitting allow_mask fails closed).
  - P2-1: v5/__init__.py exports all #898 modules & symbols; #869 / #895 / killed mechanisms stay OFF.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extract_731_v3_stores_v6e1 as ext731
import extract_aut_vocal_teachers as aut
import train_731_v6e1 as t731
from eigenrhythm import v5
from eigenrhythm.audio_hstu.config import AudioHSTUConfig
from eigenrhythm.bench.eval_harness import HardGateViolation, assert_zero_leakage
from eigenrhythm.device import amp_device_type
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.encoder_v3.config import EncoderV3Config
from eigenrhythm.encoder_v3.model import EncoderV3ChunkAggNet
from eigenrhythm.stage2_v4.oof_features import (
    _compute_csls_hubness_fast,
    build_oof_stage2_features,
)
from eigenrhythm.stage2_v4.posterior_calib import (
    BiLevelRidgeConfig,
    solve_bilevel_ridge_with_posterior,
    solve_multiaspect_bilevel_ridge,
)
from eigenrhythm.v4.rms_norm import rms_normalize_tanh
from eigenrhythm.v4.sdpo_drpo import (
    V4SDPODRPOConfig,
    compute_drpo_top20_ndcg_loss,
    compute_plackett_luce_sdpo_loss,
    compute_reverse_kl_anchor,
    soft_cap2_rerank_scores,
)
from eigenrhythm.v5.light_user_bayes import AKRRLinBlockSchurLayer
from eigenrhythm.v5.tapered_whitening_atyp import TaperedAspectZCALayer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_outputs_v3_dir() -> Path | None:
    """Resolve gitignored outputs/v3_731_v6e1_v3 across both main repo and git worktrees."""
    direct = REPO_ROOT / "outputs/v3_731_v6e1_v3"
    if direct.is_dir():
        return direct
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        cand = Path(common).resolve().parent / "outputs/v3_731_v6e1_v3"
        if cand.is_dir():
            return cand
    except Exception:
        pass
    return None


# =============================================================================
# P0-2 + P0-3: AuT dim=2048, backward-compat 1280, --vocal-teacher-dir, single-pass RMS
# =============================================================================


def test_p0_2_aut_dim_2048_and_encoder_v3_backward_compat_1280() -> None:
    assert aut.DEFAULT_TEACHER_DIM == 2048
    assert aut.QWEN3_ASR_17B_AUDIO_OUTPUT_DIM == 2048
    assert aut.validate_aut_teacher_dim(requested_dim=aut.DEFAULT_TEACHER_DIM, inferred_dim=2048) == 2048
    # Mutant: wrong dim still fails closed
    with pytest.raises(RuntimeError, match="mismatches --teacher-dim 1280"):
        aut.validate_aut_teacher_dim(requested_dim=1280, inferred_dim=2048)

    assert EncoderV3Config.base().teacher_vocal_lyric_dim == 2048
    assert EncoderV3Config.from_622b_warmstart().teacher_vocal_lyric_dim == 2048

    # Backward-compat 1: explicit 1280 config round-trip & strict state_dict loading
    cfg_1280 = EncoderV3Config.tiny(teacher_vocal_lyric_dim=1280)
    m_1280 = EncoderV3ChunkAggNet(cfg_1280)
    cfg_rt = EncoderV3Config.from_dict(cfg_1280.to_dict())
    assert cfg_rt.teacher_vocal_lyric_dim == 1280
    m_rt = EncoderV3ChunkAggNet(cfg_rt)
    m_rt.load_state_dict(m_1280.state_dict(), strict=True)

    # Backward-compat 2: legacy config dict omitting teacher_vocal_lyric_dim defaults to 1280
    legacy_d = cfg_1280.to_dict()
    legacy_d.pop("teacher_vocal_lyric_dim")
    cfg_legacy = EncoderV3Config.from_dict(legacy_d)
    assert cfg_legacy.teacher_vocal_lyric_dim == 1280
    EncoderV3ChunkAggNet(cfg_legacy).load_state_dict(m_1280.state_dict(), strict=True)


def test_p0_3_aut_single_pass_rms_norm_no_double_distortion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_cli AND direct combined calls invoke rms_normalize_tanh strictly ONCE per track."""
    # High-crest vocal-like 24 kHz stereo waveform where double-RMS causes > 1e-3 distortion
    rng = np.random.default_rng(7)
    t = np.arange(24_000, dtype=np.float32) / 24_000.0
    mono = (0.04 * np.sin(2.0 * np.pi * 440.0 * t) + 0.01 * rng.standard_normal(t.size)).astype(np.float32)
    mono[1200] = 0.95  # sharp transient
    wav_st = np.stack([mono, mono], axis=0)  # (2, 24000)

    # Confirm double-RMS mutant would genuinely distort by > 1e-3
    mono_16k = aut.resample_to_16k_mono(wav_st, src_sr=24_000, target_sr=16_000)
    once_expected = rms_normalize_tanh(mono_16k, target_dbfs=-16.0)
    twice_mutant = rms_normalize_tanh(once_expected, target_dbfs=-16.0)
    assert float(np.max(np.abs(once_expected - twice_mutant))) > 1e-3

    # Write wav into a tar archive + lake manifest for full run_cli execution
    tar_path = tmp_path / "lake_000.tar"
    wav_buf = io.BytesIO()
    sf.write(wav_buf, wav_st.T, 24_000, format="WAV", subtype="FLOAT")
    wav_bytes = wav_buf.getvalue()
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo(name="trk_000.wav")
        info.size = len(wav_bytes)
        tf.addfile(info, io.BytesIO(wav_bytes))

    manifest_path = tmp_path / "lake_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "report": {"zero_overlap_verified": True},
                "tracks": [{"stem": "trk_000", "tar_path": str(tar_path), "archive_member": "trk_000.wav"}],
            }
        ),
        encoding="utf-8",
    )

    seen_proc_audio: list[np.ndarray] = []

    class _FakeQwenTower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(d_model=1024, output_dim=2048)

        def forward(self, input_features: torch.Tensor) -> Any:
            return types.SimpleNamespace(
                last_hidden_state=torch.ones((input_features.shape[0], 8, 2048), dtype=torch.float32)
            )

    class _FakeQwen(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_tower = _FakeQwenTower()

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeProcessor:
            return cls()

        def __call__(self, *, audio: list[np.ndarray], **_kw: Any) -> dict[str, torch.Tensor]:
            seen_proc_audio.extend([np.asarray(a, dtype=np.float32).copy() for a in audio])
            return {"input_features": torch.zeros((len(audio), 8), dtype=torch.float32)}

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeQwen:
            return _FakeQwen()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
    fake_tf.AutoProcessor = _FakeProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    rms_calls = {"count": 0}
    orig_rms = aut.rms_normalize_tanh

    def _spy_rms(w: np.ndarray, *a: Any, **kw: Any) -> np.ndarray:
        rms_calls["count"] += 1
        return orig_rms(w, *a, **kw)

    monkeypatch.setattr(aut, "rms_normalize_tanh", _spy_rms)

    out_dir = tmp_path / "aut_out"
    args = aut.parse_args(
        [
            "--lake-manifest",
            str(manifest_path),
            "--out-dir",
            str(out_dir),
            "--teacher-dim",
            "2048",
            "--batch-size",
            "4",
            "--rms-norm-dbfs",
            "-16.0",
            "--device",
            "cpu",
        ]
    )
    summary = aut.run_cli(args, vad_fn=lambda _w: 0.95)
    assert summary["teacher_dim"] == 2048
    assert summary["rms_norm_dbfs"] == -16.0
    assert summary["n_extracted"] == 1
    assert rms_calls["count"] == 1, f"Expected strictly 1 RMS pass, got {rms_calls['count']}"
    assert len(seen_proc_audio) == 1
    np.testing.assert_allclose(seen_proc_audio[0], once_expected, atol=1e-6)

    # Defense-in-depth: even if caller passes rms_norm_dbfs to BOTH builder and extract loop, still 1 pass!
    rms_calls["count"] = 0
    seen_proc_audio.clear()
    enc_fn = aut._build_qwen3_aut_encoder_fn("Qwen/Qwen3-ASR-1.7B", "cpu", expected_dim=2048, rms_norm_dbfs=-16.0)
    aut.extract_aut_vocal_teachers(
        [(0, wav_st)],
        n_items=1,
        out_dir=tmp_path / "aut_out_direct",
        vad_fn=lambda _w: 0.95,
        encoder_fn=enc_fn,
        teacher_dim=2048,
        batch_size=4,
        rms_norm_dbfs=-16.0,
    )
    assert rms_calls["count"] == 1
    np.testing.assert_allclose(seen_proc_audio[0], once_expected, atol=1e-6)


def test_p0_2_vocal_teacher_dir_cli_store_and_fail_closed_checks(tmp_path: Path) -> None:
    """Verify --vocal-teacher-dir loads AuT arrays from separate $AUT_OUT dir and fails closed on dim/missing errors."""
    # CLI arg exists and defaults to empty string
    ns = t731.parse_args(["--vocal-teacher-dir", "/tmp/aut_teachers"])
    assert ns.vocal_teacher_dir == "/tmp/aut_teachers"
    assert t731.parse_args([]).vocal_teacher_dir == ""

    # Create a memmap_fp16 window dir WITHOUT vocal teachers + a separate aut_dir WITH 2048-d vocal teachers
    n_slots = 6
    win_dir = tmp_path / "v3_windows"
    win_dir.mkdir()
    np.save(win_dir / "window_feats.npy", np.zeros((n_slots, 2, 240, 36), dtype=np.float16))
    np.save(win_dir / "window_aux.npy", np.zeros((n_slots, 2, 36, 4), dtype=np.float16))
    np.save(win_dir / "window_mask.npy", np.ones((n_slots, 2), dtype=bool))

    aut_dir = tmp_path / "aut_vocal_teachers"
    aut_dir.mkdir()
    rng = np.random.default_rng(11)
    emb_2048 = rng.standard_normal((n_slots, 2048)).astype(np.float32)
    emb_2048 /= np.linalg.norm(emb_2048, axis=-1, keepdims=True)
    msk = np.array([True, True, False, True, False, True], dtype=bool)
    wgt = np.array([0.9, 0.4, 0.0, np.nan, 0.0, 1.0], dtype=np.float32)
    np.save(aut_dir / "vocal_teacher_emb.npy", emb_2048.astype(np.float16))
    np.save(aut_dir / "vocal_teacher_mask.npy", msk)
    np.save(aut_dir / "vocal_teacher_weight.npy", wgt)

    # Without vocal_teacher_dir: falls back to win_dir -> has_vocal_teachers=False
    st_none = t731.open_raw_audio_window_store(win_dir, vocal_dim=2048)
    assert st_none.has_vocal_teachers is False

    # With vocal_teacher_dir=aut_dir: loads AuT teachers cleanly (has_vocal_teachers=True) & sanitizes NaN weight!
    st_voc = t731.open_raw_audio_window_store(win_dir, vocal_dim=2048, vocal_teacher_dir=aut_dir)
    assert st_voc.has_vocal_teachers is True
    wb = st_voc.fetch_windows(np.arange(n_slots, dtype=np.int64), np.ones(n_slots, dtype=bool), device=torch.device("cpu"))
    assert wb["vocal_teacher_emb"] is not None and tuple(wb["vocal_teacher_emb"].shape) == (n_slots, 2048)
    assert torch.isfinite(wb["vocal_teacher_emb"]).all()
    assert wb["vocal_teacher_weight"] is not None and float(wb["vocal_teacher_weight"][3].item()) == 0.0
    assert wb["vocal_teacher_mask"] is not None and bool(wb["vocal_teacher_mask"][3].item()) is False
    assert abs(float(wb["vocal_teacher_weight"][0].item()) - 0.9) < 1e-6

    # Mutant: dim mismatch (1280 expected vs 2048 stored) MUST fail closed!
    with pytest.raises(ValueError, match="vocal_teacher_emb dim=2048 != expected vocal_dim=1280"):
        t731.open_raw_audio_window_store(win_dir, vocal_dim=1280, vocal_teacher_dir=aut_dir)


# =============================================================================
# P0-4 + P1-3: T=240 HBM Estimator & Launch Recipe / Runbook / Verifier Audits
# =============================================================================


def test_p1_3_hbm_estimator_t240_modes_packed_and_ref_622b() -> None:
    enc_cfg = EncoderV3Config.from_622b_warmstart()
    hstu_cfg = AudioHSTUConfig.base()

    b_hstu = t731.estimate_v6e1_hbm_gib(
        enc_cfg, hstu_cfg, mode="hstu_only", batch_size=32, u_static=1536, queue_size=512
    )
    b_s1_unp = t731.estimate_v6e1_hbm_gib(
        enc_cfg, hstu_cfg, mode="stage1_encoder", batch_size=32, u_static=1024, micro_bs=16, packed_windows_per_mb=0
    )
    b_s1_p48 = t731.estimate_v6e1_hbm_gib(
        enc_cfg, hstu_cfg, mode="stage1_encoder", batch_size=32, u_static=1024, micro_bs=16, packed_windows_per_mb=48
    )
    b_jc_unp = t731.estimate_v6e1_hbm_gib(
        enc_cfg, hstu_cfg, mode="joint_cotrain", batch_size=32, u_static=1024, micro_bs=16, packed_windows_per_mb=0
    )
    b_jc_p48 = t731.estimate_v6e1_hbm_gib(
        enc_cfg, hstu_cfg, mode="joint_cotrain", batch_size=32, u_static=1024, micro_bs=16, packed_windows_per_mb=48
    )
    b_jc_p96 = t731.estimate_v6e1_hbm_gib(
        enc_cfg, hstu_cfg, mode="joint_cotrain", batch_size=32, u_static=1024, micro_bs=32, packed_windows_per_mb=96
    )

    assert b_jc_unp["t_seq"] == 240.0
    assert b_s1_unp["t_seq"] == 240.0
    assert b_s1_unp["ref_622b_bf16_gib"] > 0.4
    assert b_jc_unp["ref_622b_bf16_gib"] > 0.4
    assert b_hstu["ref_622b_bf16_gib"] == 0.0

    # Distinct accurate mode ordering matching docs/V6E1_MFU_PLAYBOOK.md Section 3
    assert 4.5 <= b_hstu["estimated_peak_gib"] <= 7.5
    assert b_hstu["estimated_peak_gib"] < b_s1_p48["estimated_peak_gib"] < b_s1_unp["estimated_peak_gib"]
    assert b_s1_unp["estimated_peak_gib"] < b_jc_unp["estimated_peak_gib"]
    assert b_jc_p48["estimated_peak_gib"] < b_jc_unp["estimated_peak_gib"]
    assert 16.0 <= b_jc_unp["estimated_peak_gib"] <= 22.0
    assert 13.0 <= b_jc_p48["estimated_peak_gib"] <= 17.5
    assert 16.0 <= b_jc_p96["estimated_peak_gib"] <= 22.0
    assert all(b["headroom_gib"] > 8.0 for b in (b_hstu, b_s1_p48, b_s1_unp, b_jc_p48, b_jc_p96, b_jc_unp))

    # CLI --print-hbm-budget reports ref_622b_bf16_gib > 0 and distinct stage1 vs joint outputs
    out_s1 = subprocess.check_output(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train_731_v6e1.py"),
            "--mode",
            "stage1_encoder",
            "--micro-bs",
            "16",
            "--packed-windows-per-mb",
            "48",
            "--print-hbm-budget",
        ],
        text=True,
    )
    out_jc = subprocess.check_output(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train_731_v6e1.py"),
            "--mode",
            "joint_cotrain",
            "--micro-bs",
            "16",
            "--packed-windows-per-mb",
            "48",
            "--print-hbm-budget",
        ],
        text=True,
    )
    j_s1 = json.loads(out_s1)
    j_jc = json.loads(out_jc)
    assert j_s1["t_seq"] == 240.0 and j_s1["ref_622b_bf16_gib"] > 0.4
    assert j_jc["t_seq"] == 240.0 and j_jc["ref_622b_bf16_gib"] > 0.4
    assert j_jc["estimated_peak_gib"] > j_s1["estimated_peak_gib"] + 3.0


def test_p0_1_p0_4_p0_7_p1_3_launch_artifacts_v3_init_and_zero_rclone() -> None:
    """Read-only check on local outputs/v3_731_v6e1_v3 launch script, runbook, verifier, and rebuilt v3_init."""
    out_dir = _resolve_outputs_v3_dir()
    if out_dir is None:
        pytest.skip("local gitignored outputs/v3_731_v6e1_v3 absent")

    launch_p = out_dir / "launch_commands.sh"
    runbook_p = out_dir / "PRELAUNCH_RUNBOOK.md"
    verify_p = out_dir / "cat5_verify_online_ug1k_bundle.py"
    v3_init_p = out_dir / "v3_init_from_622b.pt"
    summary_p = out_dir / "extract_v3_init_summary.json"

    # 1. Valid bash syntax on launch_commands.sh
    subprocess.run(["bash", "-n", str(launch_p)], check=True)
    launch = launch_p.read_text(encoding="utf-8")
    runbook = runbook_p.read_text(encoding="utf-8")
    verify_src = verify_p.read_text(encoding="utf-8")

    # 2. Zero rclone and zero legacy online_ug1k_bundle.npz across all 3 artifacts
    for name, txt in (("launch_commands.sh", launch), ("PRELAUNCH_RUNBOOK.md", runbook), ("cat5_verify", verify_src)):
        assert "rclone" not in txt.lower(), f"Forbidden rclone reference found in {name}"
        assert "online_ug1k_bundle.npz" not in txt, f"Legacy .npz reference found in {name}"
        assert "02d43874c54e02d74784e57e93bdc2a7276508dad2b27cb1cade673c63030e2c" not in txt, f"Stale SHA in {name}"

    # 3. #852 MFU flags + P0-2/P0-3 AuT flags wired cleanly in launch_commands.sh
    assert "export XLA_PERSISTENT_CACHE_PATH=" in launch
    assert "--xla_tpu_scoped_vmem_limit_kib=98304" in launch
    assert "--teacher-dim 2048" in launch
    assert "--batch-size 64" in launch
    assert "--rms-norm-dbfs -16.0" in launch
    assert "--packed-windows-per-mb 48" in launch
    assert "--packed-windows-per-mb 96" in launch
    assert "--micro-bs 32" in launch
    s2_block = launch.split("# STAGE-2:")[1].split("# STAGE-3 PHASE-1:")[0]
    p2_block = launch.split("# STAGE-3 PHASE-2:")[1]
    assert '--vocal-teacher-dir "$AUT_OUT"' in s2_block
    assert '--vocal-teacher-dir "$AUT_OUT"' in p2_block
    assert "--packed-windows-per-mb 96" in s2_block and "--micro-bs 32" in s2_block
    assert "--packed-windows-per-mb 96" in p2_block and "--micro-bs 32" in p2_block

    # 4. SHA-256 sync across launch_commands.sh, cat5_verify, PRELAUNCH_RUNBOOK, summary, and v3_init_from_622b.pt
    m_sha = re.search(r'V3_INIT_SHA256="([0-9a-f]{64})"', launch)
    assert m_sha is not None
    launch_sha = m_sha.group(1)
    assert launch_sha in verify_src
    assert launch_sha in runbook
    compile(verify_src, str(verify_p), "exec")

    if v3_init_p.is_file():
        actual_sha = _sha256_file(v3_init_p)
        assert actual_sha == launch_sha, f"v3_init sha256={actual_sha} != launch_commands.sh {launch_sha}"
        ckpt = torch.load(v3_init_p, map_location="cpu", weights_only=False)
        assert ckpt["encoder_cfg"]["teacher_vocal_lyric_dim"] == 2048
        assert ckpt["encoder_cfg"]["aspect_seed_layout"] == "unsquashed_v2"
        assert isinstance(ckpt["svd_seed_info"], dict) and len(ckpt["svd_seed_info"]["fitted_aspects"]) == 7
        assert int(ckpt["svd_seed_info"]["n_fit"]) > 1000
    if summary_p.is_file():
        summ = json.loads(summary_p.read_text(encoding="utf-8"))
        assert summ["v3_init_sha256"] == launch_sha
        assert summ["teacher_vocal_lyric_dim"] == 2048
        assert summ["cos_gate_pass"] is True
        assert summ["svd_data_meta"]["val_overlap_in_fit"] == 0
        assert summ["svd_data_meta"]["mega_manifest_zero_overlap_verified"] is True


def test_p0_7_build_v3_init_ckpt_svd_seed_zero_leakage(tmp_path: Path) -> None:
    """Verify build_v3_init_ckpt runs train-only SVD seed fit with zero leakage on held-out rows."""
    rng = np.random.default_rng(7)
    n_tot = 40
    held = np.zeros(n_tot, dtype=bool)
    held[30:] = True
    allow = ~held

    def _make_heads(noise_scale: float) -> dict[str, np.ndarray]:
        r = np.random.default_rng(17)
        h = {
            "mulan_emb": r.standard_normal((n_tot, 32)).astype(np.float32),
            "clap2_l_emb": r.standard_normal((n_tot, 48)).astype(np.float32),
            "clap2_emb": r.standard_normal((n_tot, 32)).astype(np.float32),
            "mert_emb": r.standard_normal((n_tot, 32)).astype(np.float32),
            "acoustic_mrl_emb": r.standard_normal((n_tot, 32)).astype(np.float32),
        }
        if noise_scale > 0.0:
            for k in h:
                h[k][held] = rng.standard_normal(h[k][held].shape).astype(np.float32) * noise_scale
        return h

    p_a = tmp_path / "v3_a.pt"
    p_b = tmp_path / "v3_b.pt"
    enc_a, _ = ext731.build_v3_init_ckpt(
        tmp_path / "unused.pt", p_a, preset="tiny", seed=42, svd_seed_fit_heads=_make_heads(0.0), svd_seed_fit_mask=allow
    )
    enc_b, _ = ext731.build_v3_init_ckpt(
        tmp_path / "unused.pt", p_b, preset="tiny", seed=42, svd_seed_fit_heads=_make_heads(100.0), svd_seed_fit_mask=allow
    )
    ck_a = torch.load(p_a, map_location="cpu", weights_only=False)
    assert isinstance(ck_a["svd_seed_info"], dict) and ck_a["svd_seed_info"]["n_fit"] == int(allow.sum())
    w_a = enc_a.aspect_bank.adapters["v_timbre_inst"].seed_proj.weight.detach().numpy()
    w_b = enc_b.aspect_bank.adapters["v_timbre_inst"].seed_proj.weight.detach().numpy()
    assert float(np.max(np.abs(w_a - w_b))) == 0.0


# =============================================================================
# P1-1: XLA Safety in sdpo_drpo.py, tapered_whitening_atyp.py, light_user_bayes.py
# =============================================================================


def test_p1_1_xla_guards_and_autocast_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    sdpo_src = (REPO_ROOT / "src/eigenrhythm/v4/sdpo_drpo.py").read_text(encoding="utf-8")
    taper_src = (REPO_ROOT / "src/eigenrhythm/v5/tapered_whitening_atyp.py").read_text(encoding="utf-8")
    akrr_src = (REPO_ROOT / "src/eigenrhythm/v5/light_user_bayes.py").read_text(encoding="utf-8")

    # No dynamic boolean indexing p[vm]/r[vm]/g[vm]/s[vm] in sdpo_drpo.py; XLA device guard present
    assert "is_tpu_or_xla_device" in sdpo_src
    assert "p[vm]" not in sdpo_src and "r[vm]" not in sdpo_src and "g[vm]" not in sdpo_src and "s[vm]" not in sdpo_src
    assert "is_tpu_or_xla_device" in taper_src and "amp_device_type" in taper_src
    assert "is_tpu_or_xla_device" in akrr_src and "amp_device_type" in akrr_src
    assert 'device.type if device.type in ("cuda", "cpu") else "cpu"' not in akrr_src

    # Verify amp_device_type maps "xla" -> "xla" (disables outer XLA bf16 autocast!)
    assert amp_device_type("xla") == "xla"
    assert amp_device_type("xla:0") == "xla"

    # Eager CPU NaN fail-closed STILL active when is_tpu_or_xla_device == False
    p_nan = torch.tensor([[float("nan"), 1.0, 0.5, 0.2]])
    r_ok = torch.zeros_like(p_nan)
    vm = torch.tensor([[True, True, True, False]])
    with pytest.raises(ValueError, match="non-finite"):
        compute_reverse_kl_anchor(p_nan, r_ok, vm)
    # NaN on masked-out slot (~vm) does NOT raise!
    p_masked_nan = torch.tensor([[1.0, 0.5, 0.2, float("nan")]])
    assert torch.isfinite(compute_reverse_kl_anchor(p_masked_nan, r_ok, vm))

    # Under mocked XLA device, finite host-sync checks are cleanly bypassed (0 host syncs)
    import eigenrhythm.v4.sdpo_drpo as sdpo_mod
    import eigenrhythm.v5.light_user_bayes as akrr_mod
    import eigenrhythm.v5.tapered_whitening_atyp as taper_mod

    monkeypatch.setattr(sdpo_mod, "is_tpu_or_xla_device", lambda _d: True)
    monkeypatch.setattr(taper_mod, "is_tpu_or_xla_device", lambda _d: True)
    monkeypatch.setattr(akrr_mod, "is_tpu_or_xla_device", lambda _d: True)

    p_ok = torch.randn(2, 6)
    tiers = torch.tensor([[4, 3, 2, 1, 0, 0], [3, 2, 2, 1, 0, 0]], dtype=torch.long)
    vm2 = torch.ones((2, 6), dtype=torch.bool)
    assert torch.isfinite(compute_reverse_kl_anchor(p_ok, p_ok, vm2))
    l_sdpo, _ = compute_plackett_luce_sdpo_loss(p_ok, p_ok, tiers, valid_mask=vm2, cfg=V4SDPODRPOConfig())
    l_drpo, _ = compute_drpo_top20_ndcg_loss(p_ok, (tiers >= 3).float(), valid_mask=vm2, cfg=V4SDPODRPOConfig())
    sc_soft = soft_cap2_rerank_scores(p_ok, torch.arange(6).unsqueeze(0).expand(2, -1), valid_mask=vm2)
    assert torch.isfinite(l_sdpo) and torch.isfinite(l_drpo) and torch.isfinite(sc_soft).all()

    tz = TaperedAspectZCALayer(4, 8).eval()
    ak = AKRRLinBlockSchurLayer(4, 8).eval()
    ha = torch.nn.functional.normalize(torch.randn(2, 4, 4, 8), dim=-1)
    ca = torch.nn.functional.normalize(torch.randn(2, 5, 4, 8), dim=-1)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        w_out, la_out, za_out = tz(ha)
        pm, ps = ak(ha, torch.ones(2, 4), torch.ones(2, 4, dtype=torch.bool), ca)
    assert torch.isfinite(w_out).all() and torch.isfinite(la_out).all() and torch.isfinite(za_out).all()
    assert torch.isfinite(pm).all() and torch.isfinite(ps).all()


# =============================================================================
# P1-2: ESC + #852 Prefix-Sharing Parity (use_esc=False default preserved)
# =============================================================================


def test_p1_2_esc_prefix_sharing_parity_and_default_off() -> None:
    torch.manual_seed(13)
    assert EncoderV3Config.base().use_esc is False
    assert EncoderV3Config.from_622b_warmstart().use_esc is False

    # 1. EncoderV2Base: forward_frozen_prefix + forward_features_from_prefix with active nonzero ESC alpha
    cfg_v2 = EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=0,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        readout_heads=4,
        compact_dim=32,
        mulan_dim=32,
        clap2_dim=32,
        mert_dim=32,
        cf_dim=32,
        drop_ratio=0.0,
        use_esc=True,
        esc_start_layer=1,
        grad_checkpoint=True,
        with_teacher_heads=False,
    )
    m2 = EncoderV2Base(cfg_v2).eval()
    with torch.no_grad():
        for li, blk in enumerate(m2.layers):
            if getattr(blk, "esc_alpha", None) is not None:
                blk.esc_alpha.fill_(0.25 + 0.1 * li)
    feats = torch.randn(2, 240, 72)
    aux = torch.randn(2, 72, 4)
    with torch.no_grad():
        full_v2 = m2.forward_features(feats, aux)
        pref_v2 = m2.forward_frozen_prefix(feats, start_idx=2)
        assert pref_v2.shape[1] == 3  # [x_0_norm, layer_0, layer_1]
        split_v2 = m2.forward_features_from_prefix(pref_v2, aux, start_idx=2)
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "cf_emb"):
        assert float((full_v2[k] - split_v2[k]).abs().max().item()) < 1e-6

    # Mutant: omitting x_0_norm slice MUST fail closed!
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        m2.forward_features_from_prefix(pref_v2[:, 1:], aux, start_idx=2)

    # 2. EncoderV3ChunkAggNet: #852 prefix sharing (unpacked + packed) + _find_shared_frozen_prefix_layers
    cfg_v3 = EncoderV3Config.tiny(d_aspect=16, max_windows=3, use_esc=True, esc_start_layer=1, drop_path_rate=0.0)
    enc = EncoderV3ChunkAggNet(cfg_v3).eval()
    with torch.no_grad():
        for li, blk in enumerate(enc.chunk_encoder.layers):
            if getattr(blk, "esc_alpha", None) is not None:
                blk.esc_alpha.fill_(0.3 + 0.05 * li)
    ref = copy.deepcopy(enc).eval()
    enc.configure_stage2_unfreezing(unfreeze_top_blocks=2)
    assert t731._find_shared_frozen_prefix_layers(enc, ref) == 2

    # Mismatched use_esc between encoder and ref must NOT share prefix
    ref_no_esc = EncoderV3ChunkAggNet(EncoderV3Config.tiny(d_aspect=16, max_windows=3, use_esc=False)).eval()
    assert t731._find_shared_frozen_prefix_layers(enc, ref_no_esc) == 0

    wf = torch.randn(2, 3, 240, 72) * 0.1
    wa = torch.randn(2, 3, 72, 4) * 0.1
    wm = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    with torch.no_grad():
        for packed_cap in (None, 4):
            out_full = ref.forward_windows(wf, wa, wm, include_cf=True, packed_window_cap=packed_cap)
            out_with_pref = enc.forward_windows(
                wf, wa, wm, include_cf=True, packed_window_cap=packed_cap, return_prefix_end=2
            )
            out_from_pref = ref.forward_windows_from_prefix(
                out_with_pref["_frozen_prefix"],
                wa,
                wm,
                start_idx=2,
                include_cf=True,
                packed_sel_idx=out_with_pref.get("_packed_sel_idx"),
                packed_sel_valid=out_with_pref.get("_packed_sel_valid"),
                packed_wm_eff=out_with_pref.get("_packed_wm_eff"),
            )
            assert float((out_full["aspects"] - out_from_pref["aspects"]).abs().max().item()) < 1e-6
            assert float((out_full["mulan_emb"] - out_from_pref["mulan_emb"]).abs().max().item()) < 1e-6


# =============================================================================
# P1-4: Gate 1 assert_zero_leakage (max_abs_diff == 0.0) in stage2_v4
# =============================================================================


def test_p1_4_allow_mask_zero_leakage_in_posterior_calib_and_oof_features() -> None:
    rng = np.random.default_rng(19)
    n_tracks, n_artists, d = 60, 15, 16
    arts = np.repeat(np.arange(n_artists, dtype=np.int64), n_tracks // n_artists)
    emb = rng.standard_normal((n_tracks, d)).astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
    held = arts >= (n_artists - 4)
    allow = ~held
    allow_idx = np.flatnonzero(allow)
    u_items = [(allow_idx[:4], np.array([1.0, 2.0, 1.0, 1.0], dtype=np.float32))]
    cands = [allow_idx[4:14]]

    # 1. solve_bilevel_ridge_with_posterior with allow_mask -> exact 0.0 leakage
    def _post_clean(E_in: np.ndarray) -> dict[str, np.ndarray]:
        return solve_bilevel_ridge_with_posterior(
            E_in, u_items, cands, arts, cfg=BiLevelRidgeConfig(lam=5.0, bg=3.0), allow_mask=allow
        )

    g1_post = assert_zero_leakage(_post_clean, emb, held, atol=1e-6)
    assert g1_post["max_abs_diff"] == 0.0

    # Mutant: omitting allow_mask MUST fail Gate 1 assert_zero_leakage
    def _post_leaky(E_in: np.ndarray) -> np.ndarray:
        return solve_bilevel_ridge_with_posterior(
            E_in, u_items, cands, arts, cfg=BiLevelRidgeConfig(lam=5.0, bg=3.0), allow_mask=None
        )["bayes_t"]

    with pytest.raises(HardGateViolation, match="zero_leakage"):
        assert_zero_leakage(_post_leaky, emb, held, atol=1e-6)

    # 2. solve_multiaspect_bilevel_ridge with allow_mask -> exact 0.0 leakage
    def _multi_clean(E_in: np.ndarray) -> np.ndarray:
        out = solve_multiaspect_bilevel_ridge(
            {"a0": E_in, "a1": E_in}, u_items, cands, arts, cfg=BiLevelRidgeConfig(lam=5.0, bg=3.0), allow_mask=allow
        )
        return out["bayes_t"]

    g1_multi = assert_zero_leakage(_multi_clean, emb, held, atol=1e-6)
    assert g1_multi["max_abs_diff"] == 0.0

    # 3. _compute_csls_hubness_fast with allow_mask -> exact 0.0 leakage
    def _csls_clean(E_in: np.ndarray) -> np.ndarray:
        return _compute_csls_hubness_fast(E_in, k=5, allow_mask=allow)[allow]

    g1_csls = assert_zero_leakage(_csls_clean, emb, held, atol=1e-6)
    assert g1_csls["max_abs_diff"] == 0.0

    # Mutant: omitting allow_mask leaks held-out neighbors into hubness
    def _csls_leaky(E_in: np.ndarray) -> np.ndarray:
        return _compute_csls_hubness_fast(E_in, k=5, allow_mask=None)[allow]

    with pytest.raises(HardGateViolation, match="zero_leakage"):
        assert_zero_leakage(_csls_leaky, emb, held, atol=1e-6)

    # 4. build_oof_stage2_features with allow_mask -> exact 0.0 leakage
    s1_scores = rng.standard_normal((1, n_tracks)).astype(np.float32)

    def _s2_clean(data: dict[str, np.ndarray]) -> np.ndarray:
        feats, _ca, _pa, _fn, _meta = build_oof_stage2_features(
            u_items,
            cands,
            data["s1"],
            oof_cf_emb=data["emb"],
            pure_audio_emb=data["emb"],
            track_artist_id=arts,
            allow_mask=allow,
        )
        return feats

    g1_s2 = assert_zero_leakage(_s2_clean, {"emb": emb, "s1": s1_scores}, held, atol=1e-6)
    assert g1_s2["max_abs_diff"] == 0.0


# =============================================================================
# P2-1 & Scope Guardrails: v5/__init__.py exports + #869/#895/killed OFF
# =============================================================================


def test_p2_1_v5_exports_and_blocked_mechanisms_remain_unwired() -> None:
    expected_v5 = (
        "tapered_whitening_atyp",
        "light_user_bayes",
        "mgu_union_pool",
        "TaperedAspectZCALayer",
        "TaperedWhiteningConfig",
        "fit_tapered_aspect_zca",
        "apply_tapered_aspect_zca",
        "apply_length_adaptive_dual_taper",
        "AKRRLinBlockSchurLayer",
        "AKRRLinConfig",
        "solve_akrr_lin_multiaspect",
        "fit_lifecycle_calibrator",
        "apply_lifecycle_calibration",
        "MGUPoolResult",
        "compute_local_maxsim_scores",
        "select_mgu_union_candidates",
    )
    for sym in expected_v5:
        assert hasattr(v5, sym), f"Missing v5 export: {sym}"
        assert sym in v5.__all__, f"{sym} missing from v5.__all__"

    # Confirm #869 V4SetRankVerifier (P0-5), #895 inference stacking (P0-6), and killed mechanisms remain unwired
    train_src = (REPO_ROOT / "scripts/train_731_v6e1.py").read_text(encoding="utf-8")
    for forbidden in (
        "V4SetRankVerifier",
        "DualGCNRidgeHead",
        "SubManifoldLocalZCA",
        "BayesCal",
        "MAMEXModalityRouter",
        "GatedMIMAMultiInterestResidual",
        "SignedMaxSimVetoHead",
        "soft_cap2_rerank_scores",
        "SEMCoContrastiveLoss",
    ):
        assert forbidden not in train_src, f"Blocked/killed symbol {forbidden!r} found in train_731_v6e1.py"
