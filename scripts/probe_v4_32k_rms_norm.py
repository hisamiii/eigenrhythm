#!/usr/bin/env python3
"""$0 CU CPU verification probe for EigenRhythm V4 Exp 4c acoustic front-end upgrades.

Verifies on 100% CPU (no GPU/TPU, read-only local audio slice if present):
  1. Loudness invariance across `[-24, +6] dB` gain sweeps (`|r(feat, gain_db)| <= 0.05`)
     comparing raw un-normalized audio vs `-16 dBFS` tanh-soft-limited `rms_normalize_tanh`
     (plus `DualRes32kStereoStem` Mid loudness invariance & raw `mix_db` preservation).
  2. `C1-C3` adjacent-semitone bass separation (`cos <= 0.76` vs legacy `24k/n_fft=2048` `0.879`),
     both analytically on the CQT filterbank and empirically on synthesized `C1..C3` bass tones.
  3. Exact `P7-03` mono-input invariance (`max_abs_diff < 1e-6` on Mid branch when `L == R`,
     exact `0.0` on Side branch).
  4. `12-16 kHz` Mid/Side spectral preservation vs legacy `24 kHz` mono brickwall.
  5. Static-shape XLA/TPU sanity + CPU throughput (`tracks/s`, `MB/s`) and peak RSS (`<= 8 GiB`).
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import signal as sp_signal

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend, build_mel_filterbank  # noqa: E402
from eigenrhythm.v4.dual_res_stem import (  # noqa: E402
    DEFAULT_N_FFT_LONG,
    DEFAULT_SAMPLE_RATE_32K,
    DualRes32kStereoStem,
    compute_cqt_adjacent_semitone_cosines,
)
from eigenrhythm.v4.rms_norm import (  # noqa: E402
    DEFAULT_RMS_TARGET_DBFS,
    linear_to_dbfs,
    rms_normalize_tanh,
)

DEFAULT_PREVIEW_DIRS: tuple[Path, ...] = (
    _REPO_ROOT / "data" / "previews",
    Path("/home/q/Development/Projects/music-discovery/data/previews"),
)


def _peak_rss_gib() -> float:
    # Linux ru_maxrss is in KiB
    kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return kb / (1024.0 * 1024.0)


def _decode_audio_stereo_32k_ro(path: Path, *, max_s: float = 15.0) -> np.ndarray | None:
    """Decode local audio file read-only via ffmpeg pipe into `(2, T)` float32 at 32 kHz."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-t",
        f"{float(max_s):.3f}",
        "-ac",
        "2",
        "-ar",
        str(DEFAULT_SAMPLE_RATE_32K),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = raw.size // 2
    if n_frames < DEFAULT_SAMPLE_RATE_32K:
        return None
    return np.ascontiguousarray(raw[: n_frames * 2].reshape(n_frames, 2).T, dtype=np.float32)


def _load_real_previews(max_files: int = 4, *, max_s: float = 15.0) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    for d in DEFAULT_PREVIEW_DIRS:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.mp3"))[: max_files * 2]:
            wav = _decode_audio_stereo_32k_ro(p, max_s=max_s)
            if wav is not None and np.isfinite(wav).all():
                rms = float(np.sqrt(np.mean(wav * wav)))
                if rms > 1e-4:
                    out.append((p.name, wav))
            if len(out) >= max_files:
                return out
    return out


def _make_synthetic_tracks(sr: int = DEFAULT_SAMPLE_RATE_32K, dur_s: float = 6.0) -> list[tuple[str, np.ndarray]]:
    t = np.arange(int(round(sr * dur_s)), dtype=np.float64) / float(sr)
    tracks: list[tuple[str, np.ndarray]] = []

    # 1. Vocal-like harmonic formants + stereo shimmer (normal crest ~11 dB)
    mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * 4.2 * t)
    mid_v = mod * (
        0.40 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 1540.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 13500.0 * t)
    )
    side_v = 0.25 * np.sin(2.0 * np.pi * 2400.0 * t) + 0.15 * np.sin(2.0 * np.pi * 14400.0 * t)
    inv_s2 = 1.0 / math.sqrt(2.0)
    tracks.append(("synth_vocal_stereo", np.stack([(mid_v + side_v) * inv_s2, (mid_v - side_v) * inv_s2]).astype(np.float32)))

    # 2. High-crest-factor (~24 dB) acoustic/jazz pluck + drum spikes
    rng = np.random.default_rng(42)
    base = 0.03 * np.sin(2.0 * np.pi * 110.0 * t) + 0.02 * np.sin(2.0 * np.pi * 330.0 * t)
    spikes = np.zeros_like(t)
    for pos in range(int(0.25 * sr), t.size - 256, int(0.75 * sr)):
        env = np.exp(-np.arange(256) / 35.0)
        spikes[pos : pos + 256] += 0.95 * env * np.sin(2.0 * np.pi * 900.0 * np.arange(256) / sr)
    jazz_l = base + spikes + 0.008 * rng.standard_normal(t.size)
    jazz_r = base + 0.7 * spikes + 0.012 * np.sin(2.0 * np.pi * 4200.0 * t) + 0.008 * rng.standard_normal(t.size)
    tracks.append(("synth_high_crest_jazz", np.stack([jazz_l, jazz_r]).astype(np.float32)))

    # 3. Electronic bass + 12-16 kHz hi-hat air
    hat_env = np.maximum(0.0, np.sin(2.0 * np.pi * 8.0 * t)) ** 8
    hat_m = 0.25 * hat_env * np.sin(2.0 * np.pi * 14000.0 * t)
    hat_s = 0.22 * hat_env * np.sin(2.0 * np.pi * 15000.0 * t)
    bass = 0.45 * np.sin(2.0 * np.pi * 65.41 * t) + 0.25 * np.sin(2.0 * np.pi * 130.81 * t)
    tracks.append(("synth_electro_air", np.stack([(bass + hat_m + hat_s) * inv_s2, (bass + hat_m - hat_s) * inv_s2]).astype(np.float32)))
    return tracks


def _aut_mel_proxy_features(wav_stereo_32k: np.ndarray, mel_fb_16k: np.ndarray) -> np.ndarray:
    """AuT-style 16 kHz mono log-Mel mean+std feature vector (proxy for Qwen3-ASR processor input)."""
    mono_32k = 0.5 * (wav_stereo_32k[0] + wav_stereo_32k[1])
    mono_16k = sp_signal.resample_poly(mono_32k, up=1, down=2).astype(np.float32)
    _f, _t, zxx = sp_signal.stft(mono_16k, fs=16000.0, nperseg=400, noverlap=240, nfft=512)
    pwr = (zxx.real * zxx.real + zxx.imag * zxx.imag).T  # (Frames, 257)
    log_mel = np.log(np.matmul(pwr, mel_fb_16k) + 1e-6)
    return np.concatenate([log_mel.mean(axis=0), log_mel.std(axis=0)], axis=0).astype(np.float64)


def _max_abs_pearson(feats: np.ndarray, gains_db: np.ndarray) -> float:
    """Compute max |Pearson r(feat_d, gain_db)| across all non-constant feature dims."""
    g = gains_db.astype(np.float64)
    g = g - g.mean()
    g_norm = float(np.linalg.norm(g))
    if g_norm <= 1e-12:
        return 0.0
    f = feats.astype(np.float64)
    f = f - f.mean(axis=0, keepdims=True)
    f_norms = np.linalg.norm(f, axis=0)
    valid = f_norms > 1e-10
    if not np.any(valid):
        return 0.0
    rs = np.abs((f[:, valid].T @ g) / (f_norms[valid] * g_norm))
    return float(rs.max())


def run_loudness_invariance_probe(
    tracks: list[tuple[str, np.ndarray]],
    stem: DualRes32kStereoStem,
) -> dict[str, Any]:
    gains_db = np.array([-24.0, -18.0, -12.0, -6.0, 0.0, 3.0, 6.0], dtype=np.float64)
    mel_fb_16k = build_mel_filterbank(16_000, 512, 64, f_min=20.0).numpy()

    all_gains: list[float] = []
    all_raw_feats: list[np.ndarray] = []
    all_norm_feats: list[np.ndarray] = []
    all_stem_mids: list[np.ndarray] = []
    stem_raw_mixdb_corrs: list[float] = []
    per_track_raw_drift: list[float] = []
    per_track_norm_drift: list[float] = []
    per_track_stem_mid_drift: list[float] = []
    rms_errs_db: list[float] = []
    max_peak_abs = 0.0

    for _name, wav in tracks:
        t_raw = []
        t_norm = []
        t_mid = []
        t_mix = []
        for gdb in gains_db:
            scale = float(10.0 ** (gdb / 20.0))
            w_g = (wav * scale).astype(np.float32)
            rf = _aut_mel_proxy_features(w_g, mel_fb_16k)
            t_raw.append(rf)

            w_n = rms_normalize_tanh(w_g, target_dbfs=DEFAULT_RMS_TARGET_DBFS)
            max_peak_abs = max(max_peak_abs, float(np.max(np.abs(w_n))))
            out_rms = float(np.sqrt(np.mean(w_n.astype(np.float64) ** 2)))
            rms_errs_db.append(abs(linear_to_dbfs(out_rms) - DEFAULT_RMS_TARGET_DBFS))
            nf = _aut_mel_proxy_features(w_n, mel_fb_16k)
            t_norm.append(nf)

            with torch.no_grad():
                out = stem(torch.from_numpy(w_g).unsqueeze(0))
            mf = out["mid_feats"][0].mean(dim=-1).numpy().astype(np.float64)
            t_mid.append(mf)
            t_mix.append(float(out["aux_stats"][0, :, 0].mean().item()))

            all_gains.append(float(gdb))
            all_raw_feats.append(rf)
            all_norm_feats.append(nf)
            all_stem_mids.append(mf)

        r_arr = np.stack(t_raw)
        n_arr = np.stack(t_norm)
        m_arr = np.stack(t_mid)
        per_track_raw_drift.append(float(np.max(np.ptp(r_arr, axis=0))))
        per_track_norm_drift.append(float(np.max(np.ptp(n_arr, axis=0))))
        per_track_stem_mid_drift.append(float(np.max(np.ptp(m_arr, axis=0))))

        g_c = gains_db - gains_db.mean()
        m_c = np.asarray(t_mix) - float(np.mean(t_mix))
        r_mix = float(np.dot(g_c, m_c) / max(float(np.linalg.norm(g_c) * np.linalg.norm(m_c)), 1e-12))
        stem_raw_mixdb_corrs.append(r_mix)

    gains_pool = np.asarray(all_gains, dtype=np.float64)
    raw_max_r = _max_abs_pearson(np.stack(all_raw_feats), gains_pool)
    norm_max_r = _max_abs_pearson(np.stack(all_norm_feats), gains_pool)
    stem_mid_max_r = _max_abs_pearson(np.stack(all_stem_mids), gains_pool)
    max_norm_drift = float(max(per_track_norm_drift))
    max_stem_drift = float(max(per_track_stem_mid_drift))

    return {
        "n_tracks": len(tracks),
        "n_pooled_samples": len(all_gains),
        "gain_sweep_db": gains_db.tolist(),
        "baseline_raw_max_abs_r": round(raw_max_r, 6),
        "rms_norm_max_abs_r": round(norm_max_r, 6),
        "stem_mid_max_abs_r": round(stem_mid_max_r, 6),
        "baseline_raw_max_ptp_drift": round(float(max(per_track_raw_drift)), 5),
        "rms_norm_max_ptp_drift": round(max_norm_drift, 7),
        "stem_mid_max_ptp_drift": round(max_stem_drift, 7),
        "stem_aux_mix_db_min_r": round(min(stem_raw_mixdb_corrs), 6),
        "mean_abs_rms_err_db": round(float(np.mean(rms_errs_db)), 5),
        "max_peak_abs": round(max_peak_abs, 6),
        "pass_loudness_invariance": bool(
            norm_max_r <= 0.05
            and stem_mid_max_r <= 0.05
            and max_norm_drift < 1e-4
            and max_stem_drift < 1e-4
        ),
    }


def run_bass_and_spectral_probes(stem: DualRes32kStereoStem) -> dict[str, Any]:
    # 1. Analytical C1-C3 filterbank cosine separation
    legacy_24k = compute_cqt_adjacent_semitone_cosines(sr=24_000, n_fft=2048)
    trap_32k_2048 = compute_cqt_adjacent_semitone_cosines(sr=32_000, n_fft=2048)
    v4_32k_4096 = compute_cqt_adjacent_semitone_cosines(sr=DEFAULT_SAMPLE_RATE_32K, n_fft=DEFAULT_N_FFT_LONG)

    # 2. Empirical C1-C3 pure-tone cosine overlap on linear CQT power responses (V4 32k/4096 vs legacy 24k/2048)
    legacy_fe = StereoMultiResFrontend(sample_rate=24_000, n_fft=2048).eval()
    cqt_fb_v4 = stem.mid_long_proj_fb[:, stem.config.n_mels_mid_long : stem.config.n_mels_mid_long + stem.config.n_cqt_bins]
    cqt_fb_leg = legacy_fe.mid_proj_fb[:, legacy_fe.n_mels_mid : legacy_fe.n_mels_mid + legacy_fe.n_cqt_bins]
    t32 = np.arange(DEFAULT_SAMPLE_RATE_32K * 1, dtype=np.float32) / float(DEFAULT_SAMPLE_RATE_32K)
    t24 = np.arange(24_000 * 1, dtype=np.float32) / 24_000.0
    v4_vecs: list[np.ndarray] = []
    leg_vecs: list[np.ndarray] = []
    f_c1 = 32.70319566
    with torch.no_grad():
        for semi in range(25):  # C1..C3 inclusive
            freq = f_c1 * (2.0 ** (semi / 12.0))
            m32 = torch.from_numpy(0.25 * np.sin(2.0 * np.pi * freq * t32)).unsqueeze(0)
            _, _, pwr32, _ = stem._batched_ms_stft(m32, torch.zeros_like(m32), n_fft=DEFAULT_N_FFT_LONG, window=stem.window_long)
            v4_vecs.append(torch.matmul(pwr32[0, 5:-5], cqt_fb_v4).mean(dim=0)[:30].numpy())

            m24 = torch.from_numpy(0.25 * np.sin(2.0 * np.pi * freq * t24)).unsqueeze(0)
            pwr24, _ = legacy_fe._fused_stereo_stft_power(m24, torch.zeros_like(m24))
            leg_vecs.append(torch.matmul(pwr24[0, 5:-5], cqt_fb_leg).mean(dim=0)[:30].numpy())

    def _mean_adj_cos(vecs: list[np.ndarray]) -> float:
        cs = []
        for a, b in zip(vecs[:-1], vecs[1:]):
            na = max(float(np.linalg.norm(a)), 1e-12)
            nb = max(float(np.linalg.norm(b)), 1e-12)
            cs.append(float(np.dot(a, b) / (na * nb)))
        return float(np.mean(cs))

    emp_v4_bass_cos = _mean_adj_cos(v4_vecs)
    emp_leg_bass_cos = _mean_adj_cos(leg_vecs)

    # 3. 12-16 kHz Mid & Side spectral preservation check
    t_air = np.arange(DEFAULT_SAMPLE_RATE_32K * 2, dtype=np.float32) / float(DEFAULT_SAMPLE_RATE_32K)
    mid_air = 0.25 * np.sin(2.0 * np.pi * 14_000.0 * t_air)
    side_air = 0.20 * np.sin(2.0 * np.pi * 14_800.0 * t_air)
    inv_s2 = 1.0 / math.sqrt(2.0)
    w_air = torch.from_numpy(np.stack([(mid_air + side_air) * inv_s2, (mid_air - side_air) * inv_s2])).unsqueeze(0)
    with torch.no_grad():
        o_air = stem.extract_features(w_air)
    mid_b5 = o_air["mid_band_energy_5"][0].mean(dim=0).numpy()
    side_b5 = o_air["side_band_energy_5"][0].mean(dim=0).numpy()
    mid_air_frac = float(mid_b5[4] / max(float(mid_b5.sum()), 1e-12))
    side_air_frac = float(side_b5[4] / max(float(side_b5.sum()), 1e-12))

    return {
        "analytical_c1_c3_adj_cos_legacy_24k_2048": round(legacy_24k["c1_c3_mean_adj_cos"], 5),
        "analytical_c1_c3_adj_cos_trap_32k_2048": round(trap_32k_2048["c1_c3_mean_adj_cos"], 5),
        "analytical_c1_c3_adj_cos_v4_32k_4096": round(v4_32k_4096["c1_c3_mean_adj_cos"], 5),
        "empirical_c1_c3_adj_cos_legacy_24k_2048": round(emp_leg_bass_cos, 5),
        "empirical_c1_c3_adj_cos_v4_32k_4096": round(emp_v4_bass_cos, 5),
        "air_12_16k_mid_energy_frac": round(mid_air_frac, 5),
        "air_12_16k_side_energy_frac": round(side_air_frac, 5),
        "pass_bass_separation": bool(v4_32k_4096["c1_c3_mean_adj_cos"] <= 0.76),
        "pass_air_12_16k_preservation": bool(mid_air_frac >= 0.95 and side_air_frac >= 0.95),
    }


def run_mono_invariance_probe(
    tracks: list[tuple[str, np.ndarray]],
    stem: DualRes32kStereoStem,
) -> dict[str, Any]:
    max_mid_feat_diff = 0.0
    max_mid_tok_diff = 0.0
    max_mono_side_abs = 0.0

    with torch.no_grad():
        for _name, wav in tracks:
            st_t = torch.from_numpy(wav).unsqueeze(0)  # (1, 2, T)
            # Construct exact mono signal with IDENTICAL Mid = (L + R) / sqrt(2), Side = 0:
            # L_mono = R_mono = 0.5 * (L + R) => (L_mono + R_mono) / sqrt(2) == (L + R) / sqrt(2)!
            mid_lr = 0.5 * (st_t[:, 0:1, :] + st_t[:, 1:2, :])
            mono_t = mid_lr.expand(1, 2, -1).contiguous()

            o_st = stem(st_t)
            o_mo = stem(mono_t)

            max_mid_feat_diff = max(max_mid_feat_diff, float((o_st["mid_feats"] - o_mo["mid_feats"]).abs().max().item()))
            max_mid_tok_diff = max(max_mid_tok_diff, float((o_st["mid_tokens"] - o_mo["mid_tokens"]).abs().max().item()))
            max_mono_side_abs = max(
                max_mono_side_abs,
                float(o_mo["side_feats"].abs().max().item()),
                float(o_mo["side_tokens"].abs().max().item()),
            )

    return {
        "n_tracks": len(tracks),
        "max_abs_diff_mid_feats": max_mid_feat_diff,
        "max_abs_diff_mid_tokens": max_mid_tok_diff,
        "max_abs_mono_side": max_mono_side_abs,
        "pass_mono_invariance": bool(
            max_mid_feat_diff < 1e-6 and max_mid_tok_diff < 1e-6 and max_mono_side_abs == 0.0
        ),
    }


def run_throughput_and_static_shape_probe(
    stem: DualRes32kStereoStem,
    *,
    batch_size: int = 4,
    iters: int = 4,
    chunk_s: float = 15.0,
) -> dict[str, Any]:
    t_samples = int(round(DEFAULT_SAMPLE_RATE_32K * chunk_s))
    rng = np.random.default_rng(123)
    wav_np = (0.12 * rng.standard_normal((batch_size, 2, t_samples))).astype(np.float32)
    wav_t = torch.from_numpy(wav_np)

    # Warmup + static shape verify across stereo vs silence
    with torch.no_grad():
        o1 = stem(wav_t)
        o_sil = stem(torch.zeros_like(wav_t))
    static_ok = (
        tuple(o1["features"].shape) == tuple(o_sil["features"].shape)
        and tuple(o1["tokens"].shape) == tuple(o_sil["tokens"].shape)
        and bool(torch.isfinite(o_sil["tokens"]).all().item())
    )

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            _ = stem(wav_t)
    dt_stem = max(time.perf_counter() - t0, 1e-9)
    n_tracks = batch_size * iters
    total_mb = (n_tracks * wav_np[0].nbytes) / (1024.0 * 1024.0)

    # RMS norm throughput on same 15s 32k stereo chunks
    t1 = time.perf_counter()
    for _ in range(iters):
        _ = rms_normalize_tanh(wav_np, target_dbfs=DEFAULT_RMS_TARGET_DBFS)
    dt_rms = max(time.perf_counter() - t1, 1e-9)

    return {
        "chunk_seconds": chunk_s,
        "chunk_samples": t_samples,
        "batch_size": batch_size,
        "iters": iters,
        "features_shape": list(o1["features"].shape),
        "tokens_shape": list(o1["tokens"].shape),
        "static_shape_ok": bool(static_ok),
        "stem_tracks_per_s": round(n_tracks / dt_stem, 3),
        "stem_mb_per_s": round(total_mb / dt_stem, 2),
        "rms_norm_tracks_per_s": round(n_tracks / dt_rms, 3),
        "rms_norm_mb_per_s": round(total_mb / dt_rms, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="$0 CU CPU verification probe for V4 32 kHz stereo stem + RMS norm.")
    ap.add_argument("--max-real-previews", type=int, default=4)
    ap.add_argument("--bench-iters", type=int, default=4)
    ap.add_argument("--bench-batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads (avoids OpenMP oversubscription).")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(0)
    stem = DualRes32kStereoStem(d_model=512).eval()

    synth_tracks = _make_synthetic_tracks()
    real_tracks = _load_real_previews(max_files=int(args.max_real_previews), max_s=10.0)
    all_tracks = synth_tracks + real_tracks

    loud = run_loudness_invariance_probe(all_tracks, stem)
    bass_spec = run_bass_and_spectral_probes(stem)
    mono = run_mono_invariance_probe(all_tracks, stem)
    perf = run_throughput_and_static_shape_probe(stem, batch_size=int(args.bench_batch), iters=int(args.bench_iters))
    rss_gib = round(_peak_rss_gib(), 3)

    all_pass = bool(
        loud["pass_loudness_invariance"]
        and bass_spec["pass_bass_separation"]
        and bass_spec["pass_air_12_16k_preservation"]
        and mono["pass_mono_invariance"]
        and perf["static_shape_ok"]
        and rss_gib <= 8.0
    )

    report = {
        "status": "PASS" if all_pass else "FAIL",
        "device": "cpu",
        "n_synth_tracks": len(synth_tracks),
        "n_real_previews_ro": len(real_tracks),
        "real_preview_names": [n for n, _ in real_tracks],
        "loudness_invariance": loud,
        "bass_and_spectral": bass_spec,
        "mono_invariance": mono,
        "throughput_and_static_shape": perf,
        "peak_rss_gib": rss_gib,
    }
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
