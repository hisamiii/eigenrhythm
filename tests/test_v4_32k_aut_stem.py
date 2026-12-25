"""Strict unit and adversarial mutant tests for EigenRhythm V4 Exp 4c acoustic front-end upgrades.

Covers:
  1. `DualRes32kStereoStem` `P7-03` / `V12-02` mono/stereo invariance (`max_abs_diff < 1e-6`),
     even with trained/non-trivial LayerNorm weights & biases.
  2. `C1-C3` adjacent-semitone bass separation (`cos <= 0.76` vs legacy `24k/2048` `0.879`)
     and `12-16 kHz` Mid/Side spectral preservation.
  3. Silence / zero-audio NaN safety (forward + backward) and NaN/Inf/empty fail-closed mutants.
  4. `-16 dBFS` tanh-soft-limited RMS normalization target tolerance, high-crest anti-clipping,
     `[-24, +6] dB` gain invariance (`|r(feat, gain_db)| <= 0.05`), and NumPy/Torch parity.
  5. Gradient finiteness & dead-parameter detection across all stem parameters.
  6. Static-shape XLA/TPU sanity (`torch.jit.trace` + mocked XLA device zero-host-sync check).
  7. `extract_aut_vocal_teachers.py` `--rms-norm-dbfs -16.0` integration and `audio_config.output_dim=2048`
     vs `--teacher-dim 1280` fail-fast discrepancy handling.
  8. Real local preview read-only smoke test when `data/previews/` is present.
"""

from __future__ import annotations

import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import extract_aut_vocal_teachers as aut  # noqa: E402
from eigenrhythm.encoder_v1.frontend import build_mel_filterbank  # noqa: E402
from eigenrhythm.v4.dual_res_stem import (  # noqa: E402
    DEFAULT_SAMPLE_RATE_32K,
    DualRes32kStereoStem,
    DualResStemConfig,
    compute_cqt_adjacent_semitone_cosines,
)
from eigenrhythm.v4.rms_norm import (  # noqa: E402
    DEFAULT_LIMITER_CEILING,
    DEFAULT_RMS_TARGET_DBFS,
    dbfs_to_linear,
    linear_to_dbfs,
    rms_normalize_tanh,
    rms_normalize_tanh_torch,
)


def _make_stereo_audio(B: int = 2, dur_s: float = 2.0, sr: int = DEFAULT_SAMPLE_RATE_32K, seed: int = 7) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(sr * dur_s)), dtype=np.float32) / float(sr)
    batch = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    for b in range(B):
        f0 = 110.0 * (1.0 + 0.25 * b)
        mid = (
            0.35 * np.sin(2.0 * np.pi * f0 * t)
            + 0.20 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
            + 0.15 * np.sin(2.0 * np.pi * 13_800.0 * t)
            + 0.03 * rng.standard_normal(t.size).astype(np.float32)
        )
        side = (
            0.22 * np.sin(2.0 * np.pi * (5.0 * f0 + 40.0) * t)
            + 0.14 * np.sin(2.0 * np.pi * 14_600.0 * t)
            + 0.02 * rng.standard_normal(t.size).astype(np.float32)
        )
        left = (mid + side) * inv_s2
        right = (mid - side) * inv_s2
        batch.append(np.stack([left, right], axis=0))
    return torch.from_numpy(np.stack(batch, axis=0).astype(np.float32))


# ---------------------------------------------------------------------------
# 1. Mono/Stereo P7-03 & V12-02 Invariance
# ---------------------------------------------------------------------------


def test_p703_mono_stereo_invariance_even_with_nontrivial_ln_params() -> None:
    torch.manual_seed(11)
    stem = DualRes32kStereoStem(d_model=256).eval()

    # Adversarial mutant: give EVERY LayerNorm random non-zero weights and biases!
    with torch.no_grad():
        for ln in (
            stem.mid_short_ln,
            stem.mid_long_ln,
            stem.cqt_long_ln,
            stem.mid_energy_ln,
            stem.side_short_ln,
            stem.side_long_ln,
            stem.side_spatial_ln,
        ):
            ln.weight.uniform_(0.5, 2.0)
            ln.bias.uniform_(-1.5, 1.5)

    stereo = _make_stereo_audio(B=2, dur_s=2.0)
    # Build mono with IDENTICAL Mid = (L + R) / sqrt(2) and Side = 0
    mid_lr = 0.5 * (stereo[:, 0:1, :] + stereo[:, 1:2, :])
    mono_2ch = mid_lr.expand(-1, 2, -1).contiguous()
    mono_1ch = mid_lr.contiguous()
    mono_2d = mid_lr.squeeze(1).contiguous()

    with torch.no_grad():
        o_st = stem(stereo)
        o_m2 = stem(mono_2ch)
        o_m1 = stem(mono_1ch)
        o_m2d = stem(mono_2d)

    # Mid branch MUST be invariant to Side (max_abs_diff < 1e-6)
    for key in ("mid_short_mel", "mid_long_mel", "cqt_long", "mid_energy", "mid_feats", "mid_tokens"):
        diff = float((o_st[key] - o_m2[key]).abs().max().item())
        assert diff < 1e-6, f"P7-03 violation on {key}: max_abs_diff={diff}"

    # Side branch on mono MUST be exact 0.0 (zero LN bias leak!)
    for key in ("side_short_mel", "side_long_mel", "side_spatial", "side_feats", "side_tokens"):
        val = float(o_m2[key].abs().max().item())
        assert val == 0.0, f"Mono side leak on {key}: max_abs={val}"

    # Stereo input MUST activate Side branch meaningfully
    assert float(o_st["side_feats"].abs().mean().item()) > 0.1
    assert float(o_st["side_tokens"].abs().mean().item()) > 1e-3

    # Mono 1D/2D/3D shape parity
    for o_other in (o_m1, o_m2d):
        assert float((o_m2["features"] - o_other["features"]).abs().max().item()) < 1e-6
        assert float((o_m2["tokens"] - o_other["tokens"]).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 2. C1-C3 Bass Separation & 12-16 kHz Mid/Side Spectral Preservation
# ---------------------------------------------------------------------------


def test_c1_c3_bass_separation_and_12_16k_spectral_preservation() -> None:
    legacy = compute_cqt_adjacent_semitone_cosines(sr=24_000, n_fft=2048)
    v4 = compute_cqt_adjacent_semitone_cosines(sr=32_000, n_fft=4096)

    assert legacy["c1_c3_mean_adj_cos"] > 0.87, f"Unexpected legacy C1-C3 cos: {legacy}"
    assert v4["c1_c3_mean_adj_cos"] <= 0.76, f"V4 C1-C3 bass separation failed: {v4}"
    assert math.isclose(v4["df_hz"], 7.8125, abs_tol=1e-6)

    # 12-16 kHz Mid + Side preservation
    stem = DualRes32kStereoStem(d_model=128).eval()
    t = np.arange(DEFAULT_SAMPLE_RATE_32K * 2, dtype=np.float32) / float(DEFAULT_SAMPLE_RATE_32K)
    inv_s2 = 1.0 / math.sqrt(2.0)
    m_air = 0.30 * np.sin(2.0 * np.pi * 14_000.0 * t)
    s_air = 0.25 * np.sin(2.0 * np.pi * 15_000.0 * t)
    wav = torch.from_numpy(np.stack([(m_air + s_air) * inv_s2, (m_air - s_air) * inv_s2])).unsqueeze(0)
    with torch.no_grad():
        out = stem(wav)
    mid_b5 = out["mid_band_energy_5"][0].mean(dim=0)
    side_b5 = out["side_band_energy_5"][0].mean(dim=0)
    assert float(mid_b5[4] / mid_b5.sum().clamp_min(1e-12)) > 0.95
    assert float(side_b5[4] / side_b5.sum().clamp_min(1e-12)) > 0.95
    # Verify air side share channel (index 9 in side_spatial) is active
    assert float(out["side_spatial"][0, :, 9].abs().mean().item()) > 0.05


# ---------------------------------------------------------------------------
# 3. Silence / Zero-Audio NaN Safety & Fail-Closed Mutants
# ---------------------------------------------------------------------------


def test_silence_nan_safety_and_fail_closed_mutants() -> None:
    stem = DualRes32kStereoStem(d_model=128)

    # Exact zero silence + sub-floor 1e-10 noise
    sil = torch.zeros((2, 2, 16_000), dtype=torch.float32, requires_grad=True)
    sub = torch.full((1, 2, 16_000), 1e-10, dtype=torch.float32)

    out_sil = stem(sil)
    assert torch.isfinite(out_sil["features"]).all()
    assert torch.isfinite(out_sil["tokens"]).all()
    assert float(out_sil["features"].abs().max().item()) == 0.0
    assert float(out_sil["side_tokens"].abs().max().item()) == 0.0

    # Backward through exact silence MUST NOT produce NaN/Inf gradients!
    loss_sil = out_sil["tokens"].pow(2).mean()
    loss_sil.backward()
    assert sil.grad is not None and torch.isfinite(sil.grad).all()
    for name, p in stem.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on silence for {name}"

    with torch.no_grad():
        out_sub = stem(sub)
    assert torch.isfinite(out_sub["features"]).all()
    assert float(out_sub["features"].abs().max().item()) == 0.0

    # RMS norm silence safety (NumPy + Torch)
    z_np = np.zeros((2, 8000), dtype=np.float32)
    nz_np = np.full((2, 8000), 1e-10, dtype=np.float32)
    assert np.array_equal(rms_normalize_tanh(z_np), z_np)
    assert np.array_equal(rms_normalize_tanh(nz_np), np.zeros_like(nz_np))

    z_t = torch.zeros((2, 8000), dtype=torch.float32, requires_grad=True)
    y_t = rms_normalize_tanh_torch(z_t)
    assert torch.isfinite(y_t).all() and float(y_t.abs().max().item()) == 0.0
    y_t.sum().backward()
    assert z_t.grad is not None and torch.isfinite(z_t.grad).all()

    # Adversarial NaN / Inf / empty mutants MUST fail closed!
    bad_nan = _make_stereo_audio(B=1, dur_s=0.5)
    bad_nan[0, 0, 10] = float("nan")
    bad_inf = _make_stereo_audio(B=1, dur_s=0.5)
    bad_inf[0, 1, 20] = float("inf")

    for bad in (bad_nan, bad_inf):
        with pytest.raises(RuntimeError, match="non-finite"):
            stem(bad)
        with pytest.raises(RuntimeError, match="non-finite"):
            rms_normalize_tanh(bad.numpy())
        with pytest.raises(RuntimeError, match="non-finite"):
            rms_normalize_tanh_torch(bad)

    with pytest.raises(ValueError, match="empty"):
        rms_normalize_tanh(np.array([], dtype=np.float32))
    with pytest.raises(ValueError, match="empty"):
        rms_normalize_tanh_torch(torch.empty((0,), dtype=torch.float32))
    with pytest.raises(ValueError, match="hop_length"):
        stem(torch.zeros((1, 2, 100), dtype=torch.float32))


# ---------------------------------------------------------------------------
# 4. Exact -16 dBFS Target RMS Tolerance, Soft-Limiter & Gain Invariance
# ---------------------------------------------------------------------------


def test_rms_norm_exact_minus16_dbfs_high_crest_and_gain_invariance() -> None:
    sr = 16_000
    t = np.arange(sr * 3, dtype=np.float32) / float(sr)
    # Normal-crest multi-tone vocal-like track
    normal = (
        0.04 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.03 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.02 * np.sin(2.0 * np.pi * 1540.0 * t)
    ).astype(np.float32)

    out_np = rms_normalize_tanh(normal, target_dbfs=DEFAULT_RMS_TARGET_DBFS)
    out_pt = rms_normalize_tanh_torch(torch.from_numpy(normal), target_dbfs=DEFAULT_RMS_TARGET_DBFS).numpy()
    np.testing.assert_allclose(out_np, out_pt, atol=1e-5, rtol=1e-5)

    out_rms = float(np.sqrt(np.mean(out_np.astype(np.float64) ** 2)))
    assert abs(linear_to_dbfs(out_rms) - DEFAULT_RMS_TARGET_DBFS) <= 0.02
    assert abs(out_rms - dbfs_to_linear(-16.0)) <= 5e-4

    # Idempotence on normal-crest audio
    out_np2 = rms_normalize_tanh(out_np, target_dbfs=DEFAULT_RMS_TARGET_DBFS)
    np.testing.assert_allclose(out_np2, out_np, atol=1e-5)

    # High-crest-factor (~26 dB) acoustic/jazz transient track: MUST NOT hard-clip!
    jazz = (0.015 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
    for pos in (4000, 16000, 32000):
        jazz[pos : pos + 32] += 1.0 * np.exp(-np.arange(32, dtype=np.float32) / 6.0)
    jazz_n = rms_normalize_tanh(jazz, target_dbfs=DEFAULT_RMS_TARGET_DBFS)
    assert np.isfinite(jazz_n).all()
    assert float(np.max(np.abs(jazz_n))) < DEFAULT_LIMITER_CEILING + 1e-6
    # Verify smooth monotonic ordering of distinct peak amplitudes above knee (not flat hard-clipped)
    p_hi = rms_normalize_tanh(np.concatenate([jazz, np.array([0.14, 0.24], dtype=np.float32)]))
    assert 0.70 < p_hi[-2] < p_hi[-1] < DEFAULT_LIMITER_CEILING
    # Extreme +35 dBFS spike saturates smoothly <= ceiling with zero NaN/Inf
    p_ext = rms_normalize_tanh(np.concatenate([jazz, np.array([3.0, 6.0], dtype=np.float32)]))
    assert np.isfinite(p_ext).all() and float(np.max(np.abs(p_ext))) <= DEFAULT_LIMITER_CEILING + 1e-6

    # Gain sweep [-24, +6] dB across multiple diverse tracks:
    # verify BOTH per-track exact waveform/feature invariance AND pooled |r(feat, gain_db)| <= 0.05!
    gains_db = np.array([-24.0, -18.0, -12.0, -6.0, 0.0, 3.0, 6.0], dtype=np.float64)
    tracks_diverse = [
        normal,
        (0.05 * np.sin(2.0 * np.pi * 110.0 * t) + 0.02 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
        (0.03 * np.sin(2.0 * np.pi * 880.0 * t) + 0.04 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32),
        jazz,
    ]
    mel_fb = build_mel_filterbank(16_000, 512, 64, f_min=20.0).numpy()
    pooled_raw: list[np.ndarray] = []
    pooled_norm: list[np.ndarray] = []
    pooled_gains: list[float] = []
    for trk in tracks_diverse:
        ref = rms_normalize_tanh(trk, target_dbfs=-16.0)
        t_norm_feats = []
        for gdb in gains_db:
            wg = (trk * float(10.0 ** (gdb / 20.0))).astype(np.float32)
            wn = rms_normalize_tanh(wg, target_dbfs=-16.0)
            assert float(np.max(np.abs(wn - ref))) < 1e-5
            fr_r = np.lib.stride_tricks.sliding_window_view(wg, 512)[::160]
            fr_n = np.lib.stride_tricks.sliding_window_view(wn, 512)[::160]
            feat_r = np.log(np.abs(np.fft.rfft(fr_r, axis=-1)) ** 2 @ mel_fb + 1e-6).mean(axis=0)
            feat_n = np.log(np.abs(np.fft.rfft(fr_n, axis=-1)) ** 2 @ mel_fb + 1e-6).mean(axis=0)
            t_norm_feats.append(feat_n)
            pooled_raw.append(feat_r)
            pooled_norm.append(feat_n)
            pooled_gains.append(float(gdb))
        # Per-track feature peak-to-peak drift across 30 dB gain sweep MUST be < 1e-4
        assert float(np.max(np.ptp(np.stack(t_norm_feats), axis=0))) < 1e-4

    g_vec = np.asarray(pooled_gains, dtype=np.float64)
    g_c = g_vec - g_vec.mean()
    g_n = float(np.linalg.norm(g_c))

    def _pool_max_r(mat: np.ndarray) -> float:
        fc = mat - mat.mean(axis=0, keepdims=True)
        fn = np.linalg.norm(fc, axis=0)
        valid = fn > 1e-8
        return float(np.max(np.abs((fc[:, valid].T @ g_c) / (fn[valid] * g_n)))) if np.any(valid) else 0.0

    raw_max_r = _pool_max_r(np.stack(pooled_raw))
    norm_max_r = _pool_max_r(np.stack(pooled_norm))
    assert raw_max_r > 0.70, f"Baseline raw audio should exhibit strong loudness confound, got {raw_max_r}"
    assert norm_max_r <= 0.05, f"RMS-normalized gain sweep correlation too high: max |r|={norm_max_r}"


# ---------------------------------------------------------------------------
# 5. Gradient Finiteness & Dead-Grad Detection
# ---------------------------------------------------------------------------


def test_dual_res_stem_gradient_finiteness_and_no_dead_params() -> None:
    torch.manual_seed(3)
    stem = DualRes32kStereoStem(d_model=128).train()
    wav = _make_stereo_audio(B=2, dur_s=1.0).requires_grad_(True)
    out = stem(wav)
    # Mix tokens and auxiliary feature statistics so every learnable LN & projection receives grad
    loss = out["tokens"].pow(2).mean() + 0.1 * out["features"].pow(2).mean()
    loss.backward()

    assert wav.grad is not None and torch.isfinite(wav.grad).all()
    dead: list[str] = []
    total = 0
    for name, p in stem.named_parameters():
        if not p.requires_grad:
            continue
        total += 1
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        if float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
    assert total > 0
    assert len(dead) == 0, f"Dead parameters detected: {dead}"


# ---------------------------------------------------------------------------
# 6. Static-Shape XLA/TPU Sanity
# ---------------------------------------------------------------------------


def test_static_shape_xla_sanity_and_jit_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    stem = DualRes32kStereoStem(DualResStemConfig(d_model=128)).eval()
    st = _make_stereo_audio(B=2, dur_s=1.5)
    sil = torch.zeros_like(st)
    mono = st[:, 0:1, :].expand(-1, 2, -1).contiguous()

    with torch.no_grad():
        o_st = stem(st)
        o_sil = stem(sil)
        o_mo = stem(mono)

    assert o_st["features"].shape == o_sil["features"].shape == o_mo["features"].shape
    assert o_st["tokens"].shape == o_sil["tokens"].shape == o_mo["tokens"].shape
    assert o_st["features"].shape[1] == 320  # 224 Mid + 96 Side MXU-128 aligned
    assert o_st["mid_feats"].shape[1] == 224
    assert o_st["side_feats"].shape[1] == 96

    # Verify deterministic static-shape graph via torch.export (no data-dependent branches)
    class _TokensWrapper(torch.nn.Module):
        def __init__(self, mod: DualRes32kStereoStem) -> None:
            super().__init__()
            self.mod = mod

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            res = self.mod(x, check_finite=False)
            return res["tokens"], res["features"]

    exported = torch.export.export(_TokensWrapper(stem), (st,))
    e_tok, e_feat = exported.module()(mono)
    assert torch.allclose(e_tok, o_mo["tokens"], atol=1e-5)
    assert torch.allclose(e_feat, o_mo["features"], atol=1e-5)

    # Verify XLA device mode skips CPU .item() finite checks cleanly
    import eigenrhythm.v4.dual_res_stem as drs_mod
    import eigenrhythm.v4.rms_norm as rn_mod

    monkeypatch.setattr(drs_mod, "is_tpu_or_xla_device", lambda _d: True)
    monkeypatch.setattr(rn_mod, "is_tpu_or_xla_device", lambda _d: True)
    with torch.no_grad():
        o_xla = stem(st)
        y_xla = rms_normalize_tanh_torch(st)
    assert torch.allclose(o_xla["tokens"], o_st["tokens"], atol=1e-6)
    assert torch.isfinite(y_xla).all()


# ---------------------------------------------------------------------------
# 7. extract_aut_vocal_teachers --rms-norm-dbfs & output_dim=2048 Handling
# ---------------------------------------------------------------------------


def test_aut_extractor_rms_norm_dbfs_and_output_dim_2048_discrepancy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 7a. Opt-in --rms-norm-dbfs -16.0 makes AuT inputs invariant across [-24, +6] dB gains
    t = np.arange(24_000 * 2, dtype=np.float32) / 24_000.0
    base = (0.12 * np.sin(2.0 * np.pi * 440.0 * t) + 0.06 * np.sin(2.0 * np.pi * 1320.0 * t)).astype(np.float32)
    base_st = np.stack([base, base], axis=0)

    seen_wavs: list[np.ndarray] = []

    def _enc(ws: list[np.ndarray]) -> np.ndarray:
        seen_wavs.extend(ws)
        # Deterministic feature sensitive to raw waveform amplitude
        return np.stack([np.full((16,), float(np.sqrt(np.mean(w * w))) + 0.5, dtype=np.float32) for w in ws])

    items = [
        (0, (base_st * float(10.0 ** (-24.0 / 20.0))).astype(np.float32)),
        (1, (base_st * float(10.0 ** (6.0 / 20.0))).astype(np.float32)),
    ]
    summary = aut.extract_aut_vocal_teachers(
        items,
        n_items=2,
        out_dir=tmp_path / "aut_rms",
        vad_fn=lambda _w: 0.9,
        encoder_fn=_enc,
        teacher_dim=16,
        batch_size=4,
        rms_norm_dbfs=-16.0,
    )
    assert summary["rms_norm_dbfs"] == -16.0
    assert len(seen_wavs) == 2
    np.testing.assert_allclose(seen_wavs[0], seen_wavs[1], atol=1e-5)
    for w in seen_wavs:
        rms_db = linear_to_dbfs(float(np.sqrt(np.mean(w.astype(np.float64) ** 2))))
        assert abs(rms_db - (-16.0)) <= 0.05

    # 7b. #852 discrepancy: Qwen3-ASR-1.7B audio_config.output_dim=2048 vs --teacher-dim 1280 MUST fail fast!
    class _FakeQwenAudioTower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(d_model=1024, output_dim=2048)

        def forward(self, input_features: torch.Tensor) -> Any:
            B, T = input_features.shape[0], input_features.shape[1]
            return types.SimpleNamespace(last_hidden_state=torch.ones((B, T, 2048), dtype=torch.float32))

    class _FakeQwenModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_tower = _FakeQwenAudioTower()

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeProcessor:
            return cls()

        def __call__(self, *, audio: list[np.ndarray], sampling_rate: int, return_tensors: str, **kwargs: Any) -> dict[str, torch.Tensor]:
            # Verify rms_norm_dbfs normalized 16 kHz mono inputs before processor
            for a in audio:
                rms_db = linear_to_dbfs(float(np.sqrt(np.mean(a.astype(np.float64) ** 2))))
                assert abs(rms_db - (-16.0)) <= 0.1
            return {"input_features": torch.zeros((len(audio), 10), dtype=torch.float32)}

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeQwenModel:
            return _FakeQwenModel()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
    fake_tf.AutoProcessor = _FakeProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    # Mismatch 1280 vs 2048 fails closed immediately on builder creation
    with pytest.raises(RuntimeError, match="output_dim=2048.*mismatches --teacher-dim 1280"):
        aut._build_qwen3_aut_encoder_fn("Qwen/Qwen3-ASR-1.7B", "cpu", expected_dim=1280, rms_norm_dbfs=-16.0)

    # Auto-detect (expected_dim=0) resolves cleanly to 2048 and applies -16 dBFS RMS norm
    enc_auto = aut._build_qwen3_aut_encoder_fn("Qwen/Qwen3-ASR-1.7B", "cpu", expected_dim=0, rms_norm_dbfs=-16.0)
    assert getattr(enc_auto, "inferred_output_dim", None) == 2048
    out_auto = enc_auto([base_st])
    assert out_auto.shape == (1, 2048)

    # Dry-run CLI exposes --rms-norm-dbfs cleanly
    assert aut.main(["--out-dir", str(tmp_path / "dry"), "--rms-norm-dbfs", "-16.0", "--dry-run"]) == 0


# ---------------------------------------------------------------------------
# 8. Real Local Audio Read-Only Smoke Test (AGENTS.md Guardrail #3)
# ---------------------------------------------------------------------------


def test_real_local_previews_read_only_smoke() -> None:
    preview_dirs = (
        _REPO_ROOT / "data" / "previews",
        Path("/home/q/Development/Projects/music-discovery/data/previews"),
    )
    mp3s: list[Path] = []
    for d in preview_dirs:
        if d.is_dir():
            mp3s = sorted(d.glob("*.mp3"))[:2]
            if mp3s:
                break
    if not mp3s:
        pytest.skip("local data/previews not present")

    stem = DualRes32kStereoStem(d_model=128).eval()
    for p in mp3s:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(p), "-t", "5.0", "-ac", "2", "-ar", "32000", "-f", "f32le", "pipe:1"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            continue
        raw = np.frombuffer(proc.stdout, dtype=np.float32)
        n = raw.size // 2
        wav = np.ascontiguousarray(raw[: n * 2].reshape(n, 2).T, dtype=np.float32)

        # RMS norm target check
        wn = rms_normalize_tanh(wav, target_dbfs=-16.0)
        assert np.isfinite(wn).all()
        assert float(np.max(np.abs(wn))) <= DEFAULT_LIMITER_CEILING + 1e-6
        rms_db = linear_to_dbfs(float(np.sqrt(np.mean(wn.astype(np.float64) ** 2))))
        assert abs(rms_db - (-16.0)) <= 0.5

        # Mono-fold P7-03 invariance check on real audio
        st_t = torch.from_numpy(wav).unsqueeze(0)
        mo_t = (0.5 * (st_t[:, 0:1, :] + st_t[:, 1:2, :])).expand(-1, 2, -1).contiguous()
        with torch.no_grad():
            o_st = stem(st_t)
            o_mo = stem(mo_t)
        assert torch.isfinite(o_st["tokens"]).all()
        assert float((o_st["mid_feats"] - o_mo["mid_feats"]).abs().max().item()) < 1e-6
        assert float((o_st["mid_tokens"] - o_mo["mid_tokens"]).abs().max().item()) < 1e-6
        assert float(o_mo["side_feats"].abs().max().item()) == 0.0
