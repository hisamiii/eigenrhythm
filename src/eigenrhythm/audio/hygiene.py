"""Deterministic CPU audio DSP hygiene, clip seek offset, and 64-bit shift-invariant fingerprinting.

Single source of truth imported by both `eigenrhythm.harvest.wave4` and `scripts/clean_wave3_data.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

GENERIC_PLACEHOLDER_TITLES: frozenset[str] = frozenset(
    {
        "untitled",
        "intro",
        "outro",
        "interlude",
        "skit",
        "track",
        "track 1",
        "track 01",
        "track 2",
        "track 02",
        "track 3",
        "track 03",
        "part 1",
        "part 2",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
        "vi",
        "vii",
        "viii",
        "ix",
        "x",
        "1",
        "2",
        "3",
        "4",
        "5",
    }
)


@dataclass(frozen=True)
class AudioHygieneConfig:
    min_duration_s: float = 15.0
    min_opus_bytes: int = 25_000
    drop_fma_speech: bool = True
    drop_fma_field_sfx: bool = True
    drop_fma_pure_noise: bool = True
    drop_jamendo_pure_noise: bool = True
    dedup_metadata_duration: bool = True
    # DSP thresholds
    min_rms_dbfs: float = -45.0
    max_silent_window_frac: float = 0.80
    silent_window_dbfs: float = -50.0
    max_clipped_sample_frac: float = 0.05
    clip_threshold: float = 0.999
    post_opus_clip_threshold: float = 1.05
    clip_flat_diff_eps: float = 1e-3
    max_clip_run_ms: float = 5.0
    max_dc_offset: float = 0.05
    broken_ch_dead_rms: float = 1e-4
    broken_ch_live_rms: float = 1e-2
    broken_ch_antiphase_corr: float = -0.95
    white_noise_flatness: float = 0.65
    white_noise_max_rms_cv: float = 0.12
    white_noise_passband_lo_hz: float = 100.0
    white_noise_passband_hi_hz: float = 12000.0
    dedup_spectral_fp: bool = True
    fp_max_hamming_bits: int = 4


def _longest_true_run(mask: np.ndarray) -> int:
    """Return length of longest contiguous True run in a 1D boolean array."""
    if mask.size == 0 or not mask.any():
        return 0
    padded = np.empty(mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask.view(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    if starts.size == 0:
        return 0
    return int(np.max(ends - starts))


def compute_clip_seek_offsets(
    total_duration_s: float,
    clip_duration_s: float = 30.0,
    *,
    long_track_threshold_s: float = 45.0,
    mode: str = "center",
    n_windows: int = 1,
) -> list[float]:
    """Compute `-ss` seek offset(s) for audio transcoding.

    Short previews (`<= long_track_threshold_s`, e.g. 30s Deezer/iTunes/FMA/Jamendo) start at `0.0`.
    Full-length tracks (`> long_track_threshold_s`, e.g. Bandcamp) seek to the interior center
    (`mode="center"`) or `n_windows` evenly spaced interior windows (`mode="multi"`) avoiding
    intro/outro margins instead of slicing `[0, 30s]` intros.
    """
    tot = float(total_duration_s)
    clip = float(clip_duration_s)
    if not np.isfinite(tot) or tot <= float(long_track_threshold_s) or tot <= clip:
        return [0.0]
    max_start = max(0.0, tot - clip)
    nw = max(1, int(n_windows))
    if mode == "center" and nw == 1:
        return [round(0.5 * max_start, 3)]
    # Multi-window interior sampling avoiding first/last 10% intro/outro margins
    lo = min(max_start, max(0.0, 0.10 * tot))
    hi = max(lo, min(max_start, 0.90 * tot - clip))
    if nw == 1:
        return [round(0.5 * (lo + hi), 3)]
    if hi <= lo + 1e-3:
        lo, hi = 0.0, max_start
    return [round(float(x), 3) for x in np.linspace(lo, hi, nw)]


def compute_compact_fingerprint(mono: np.ndarray, sr: int) -> str:
    """Compute a fast deterministic 64-bit shift-tolerant spectral-delta + chroma-energy hash.

    Integrates dense overlapping STFT power across smooth Hann-tapered global and broad
    temporal macro-windows (17 log-spaced spectral bands + 12 pitch-class chroma bins):
      - 16 bits: global tilt-detrended log-spectral adjacent-band deltas
      - 24 bits: global 12-bin chroma semitone (+1) & circle-of-fourths (+5) log-energy deltas
      - 12 bits: broad temporal 6-band spectral evolution across 3 overlapping Hann quarters
      - 12 bits: broad temporal 12-bin chroma evolution (late vs early half)
    Gain-invariant, sample-rate-invariant, and tolerant to >=50 ms priming shifts and 0.5 s trims
    while keeping unrelated tracks well separated (~29-32 bits mean Hamming distance).
    """
    n = mono.size
    if sr <= 0:
        return "0" * 16
    # Scale n_fft with sr (~85 ms window gives sharp chroma pitch resolution & sr invariance)
    n_fft = 1 << max(10, int(round(np.log2(max(1024.0, sr * 0.085)))))
    hop = n_fft // 2
    if n < n_fft * 5:
        return "0" * 16
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    if rms < 1e-6:
        return "0" * 16
    mono_n = (mono / rms).astype(np.float32, copy=False)

    # Dense overlapping STFT frames across the entire clip (capped at 512 frames for fast CPU runtime)
    n_avail = (n - n_fft) // hop + 1
    if n_avail <= 512:
        starts = np.arange(0, n - n_fft + 1, hop, dtype=np.int64)
    else:
        starts = np.linspace(0, n - n_fft, 512, dtype=np.int64)
    idx = starts[:, None] + np.arange(n_fft, dtype=np.int64)[None, :]
    win = np.hanning(n_fft).astype(np.float32)
    pwr = (np.abs(np.fft.rfft(mono_n[idx] * win[None, :], axis=1)) ** 2).astype(np.float32)
    n_frames, half = pwr.shape
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)

    # 1. 12-bin chroma energy per frame (65 Hz .. min(4200 Hz, 0.45*sr))
    c_mask = (freqs >= 65.0) & (freqs <= min(4200.0, 0.45 * sr))
    c_bins = np.flatnonzero(c_mask)
    midi = np.round(69.0 + 12.0 * np.log2(np.maximum(freqs[c_bins], 1e-3) / 440.0)).astype(np.int32) % 12
    chroma_f = np.zeros((n_frames, 12), dtype=np.float32)
    for pc in range(12):
        sel = c_bins[midi == pc]
        if sel.size > 0:
            chroma_f[:, pc] = pwr[:, sel].mean(axis=1)

    # 2. 17 log-spaced spectral bands (80 Hz .. min(6000 Hz, 0.45*sr))
    f_lo = max(1, int(round(80.0 * n_fft / sr)))
    f_hi = min(half - 1, int(round(min(6000.0, 0.45 * sr) * n_fft / sr)))
    edges = np.unique(np.round(np.geomspace(f_lo, max(f_hi, f_lo + 17), 18)).astype(np.int32))
    if edges.size < 18:
        edges = np.linspace(f_lo, max(f_hi, f_lo + 17), 18, dtype=np.int32)
    band_f = np.empty((n_frames, 17), dtype=np.float32)
    for b in range(17):
        b0, b1 = int(edges[b]), max(int(edges[b + 1]), int(edges[b]) + 1)
        band_f[:, b] = pwr[:, b0:b1].mean(axis=1)

    # Smooth Hann-tapered temporal weights so head/tail trims & priming shifts barely perturb boundaries
    t_pos = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    w_glob = (np.sin(np.pi * t_pos) ** 2).astype(np.float32)
    w_glob /= max(float(w_glob.sum()), 1e-8)

    def _window_w(center: float, half_w: float) -> np.ndarray:
        d = np.abs(t_pos - center) / half_w
        w = np.where(d < 1.0, 0.5 * (1.0 + np.cos(np.pi * d)), 0.0).astype(np.float32)
        return w / max(float(w.sum()), 1e-8)

    w_q0 = _window_w(0.25, 0.25)
    w_q1 = _window_w(0.50, 0.25)
    w_q2 = _window_w(0.75, 0.25)

    # Global tilt-detrended spectral-band deltas (16 bits)
    e_glob = np.log(w_glob @ band_f + 1e-8)
    x_idx = np.linspace(-1.0, 1.0, 17, dtype=np.float32)
    slope = float(np.dot(x_idx, e_glob - e_glob.mean()) / np.dot(x_idx, x_idx))
    e_glob_dt = e_glob - slope * x_idx
    b_spec_glob = (e_glob_dt[1:] - e_glob_dt[:-1]) > 0.0

    # Global chroma deltas (12 + 12 = 24 bits)
    c_glob = np.log(w_glob @ chroma_f + 1e-8)
    b_ch_adj = (c_glob - np.roll(c_glob, -1)) > 0.0
    b_ch_5th = (c_glob - np.roll(c_glob, -5)) > 0.0

    # Broad temporal 6-band spectral evolution (6 + 6 = 12 bits)
    coarse_f = np.stack([band_f[:, i * 2 : (i + 1) * 2 + 1].mean(axis=1) for i in range(6)], axis=1)
    cq0 = np.log(w_q0 @ coarse_f + 1e-8)
    cq1 = np.log(w_q1 @ coarse_f + 1e-8)
    cq2 = np.log(w_q2 @ coarse_f + 1e-8)
    cq0 -= cq0.mean()
    cq1 -= cq1.mean()
    cq2 -= cq2.mean()
    b_t_spec1 = (cq1 - cq0) > 0.0
    b_t_spec2 = (cq2 - cq1) > 0.0

    # Broad temporal 12-bin chroma evolution (12 bits)
    ch0 = np.log(w_q0 @ chroma_f + 1e-8)
    ch0 -= ch0.mean()
    ch2 = np.log(w_q2 @ chroma_f + 1e-8)
    ch2 -= ch2.mean()
    b_t_ch = (ch2 - ch0) > 0.0

    bits = np.concatenate([b_spec_glob, b_ch_adj, b_ch_5th, b_t_spec1, b_t_spec2, b_t_ch]).astype(np.uint8)
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def analyze_pcm_dsp(
    pcm: np.ndarray,
    sr: int,
    cfg: AudioHygieneConfig = AudioHygieneConfig(),
    *,
    post_opus: bool = False,
) -> dict[str, Any]:
    """Run fast deterministic CPU DSP quality checks on `(T, C)` float32 PCM.

    Returns dict with `ok: bool`, `reasons: list[str]`, `metrics: dict`, and
    `fingerprint: str`.
    """
    reasons: list[str] = []
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames, n_ch = arr.shape
    duration_s = float(n_frames) / float(max(sr, 1))

    if n_frames == 0 or sr <= 0 or not np.isfinite(arr).all():
        return {
            "ok": False,
            "reasons": ["corrupt_or_nonfinite"],
            "metrics": {"duration_s": round(duration_s, 3)},
            "fingerprint": "",
        }

    if duration_s < cfg.min_duration_s:
        reasons.append("dsp_too_short")

    # DC offset per channel
    ch_means = np.mean(arr, axis=0)
    max_dc = float(np.max(np.abs(ch_means)))
    if max_dc > cfg.max_dc_offset:
        reasons.append("dc_offset")

    # Per-channel RMS (DC-removed)
    centered = arr - ch_means[None, :]
    ch_rms = np.sqrt(np.mean(centered * centered, axis=0) + 1e-12)
    mono = np.mean(centered, axis=1) if n_ch > 1 else centered[:, 0]
    global_rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    rms_dbfs = float(20.0 * np.log10(max(global_rms, 1e-12)))

    # 1-second window RMS distribution (safe for clips shorter than 1.0s)
    win_n = max(int(sr), 1)
    if n_frames >= win_n:
        n_win = n_frames // win_n
        trimmed = mono[: n_win * win_n].reshape(n_win, win_n)
        win_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    else:
        win_rms = np.array([global_rms], dtype=np.float32)
    win_dbfs = 20.0 * np.log10(np.maximum(win_rms, 1e-12))
    silent_frac = float(np.mean(win_dbfs < cfg.silent_window_dbfs))
    rms_cv = float(np.std(win_rms) / max(float(np.mean(win_rms)), 1e-8))

    if rms_dbfs < cfg.min_rms_dbfs or silent_frac > cfg.max_silent_window_frac:
        reasons.append("dead_silence")

    # Broken stereo channel (dead one side or anti-phase cancellation)
    ch_corr = 1.0
    if n_ch >= 2:
        r0, r1 = float(ch_rms[0]), float(ch_rms[1])
        if (min(r0, r1) < cfg.broken_ch_dead_rms) and (max(r0, r1) > cfg.broken_ch_live_rms):
            reasons.append("broken_channel")
        elif r0 > cfg.broken_ch_live_rms and r1 > cfg.broken_ch_live_rms:
            step = max(1, n_frames // 24000)
            c0 = centered[::step, 0]
            c1 = centered[::step, 1]
            denom = float(np.linalg.norm(c0) * np.linalg.norm(c1)) + 1e-12
            ch_corr = float(np.dot(c0, c1) / denom)
            if ch_corr < cfg.broken_ch_antiphase_corr:
                reasons.append("broken_channel")

    # Severe digital clipping (>= 5% clipped samples OR >= max_clip_run_ms continuous rail-clipping).
    abs_arr = np.abs(arr)
    if post_opus:
        if n_frames >= 2:
            adiff = np.abs(np.diff(arr, axis=0))
            flat_adj = np.empty_like(abs_arr, dtype=bool)
            flat_adj[0] = adiff[0] <= cfg.clip_flat_diff_eps
            flat_adj[1:] = adiff <= cfg.clip_flat_diff_eps
        else:
            flat_adj = np.zeros_like(abs_arr, dtype=bool)
        clipped_mask = (abs_arr >= cfg.post_opus_clip_threshold) | (
            (abs_arr >= cfg.clip_threshold) & flat_adj
        )
    else:
        clipped_mask = abs_arr >= cfg.clip_threshold
    clip_frac = float(np.mean(clipped_mask))
    max_clip_run_samples = max(1, int(round(sr * (cfg.max_clip_run_ms / 1000.0))))
    max_run = 0
    if clip_frac > 0.0:
        for c in range(min(n_ch, 2)):
            rlen = _longest_true_run(clipped_mask[:, c])
            if rlen > max_run:
                max_run = rlen
    if clip_frac >= cfg.max_clipped_sample_frac or max_run >= max_clip_run_samples:
        reasons.append("severe_clipping")

    # Spectral flatness (Wiener entropy) on Welch-averaged PSD strictly inside active audio passband
    n_fft = 1 << max(9, int(round(np.log2(max(512.0, sr * 0.0427)))))
    flatness = 0.0
    if n_frames >= n_fft and global_rms >= 1e-5:
        n_win_frames = min(128, max(32, int(n_frames // max(n_fft // 2, 1)) - 1))
        starts = np.linspace(0, n_frames - n_fft, n_win_frames, dtype=np.int64)
        win_fn = np.hanning(n_fft).astype(np.float32)
        lo_bin = max(1, int(round(cfg.white_noise_passband_lo_hz * n_fft / sr)))
        hi_hz = min(cfg.white_noise_passband_hi_hz, 0.45 * sr)
        hi_bin = min(n_fft // 2, max(lo_bin + 8, int(round(hi_hz * n_fft / sr))))
        f_idx = starts[:, None] + np.arange(n_fft, dtype=np.int64)[None, :]
        frames = mono[f_idx] * win_fn[None, :]
        pw = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).astype(np.float64)
        psd = np.mean(pw[:, lo_bin:hi_bin], axis=0)
        mean_pw = float(np.mean(psd))
        if mean_pw > 1e-10:
            geo = float(np.exp(np.mean(np.log(psd + 1e-12))))
            flatness = geo / mean_pw
    if flatness > cfg.white_noise_flatness and rms_cv < cfg.white_noise_max_rms_cv and "dead_silence" not in reasons:
        reasons.append("white_noise_static")

    fp = compute_compact_fingerprint(mono, sr) if not reasons else ""

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "duration_s": round(duration_s, 3),
            "rms_dbfs": round(rms_dbfs, 2),
            "silent_frac": round(silent_frac, 4),
            "rms_cv": round(rms_cv, 4),
            "max_dc": round(max_dc, 5),
            "clip_frac": round(clip_frac, 5),
            "max_clip_run": int(max_run),
            "ch_corr": round(ch_corr, 4),
            "spectral_flatness": round(flatness, 4),
        },
        "fingerprint": fp,
    }


def _fp_pigeonhole_keys(fp_int: int) -> tuple[tuple[int, int], ...]:
    """Split a 64-bit hash into 5 disjoint bit chunks (13,13,13,13,12).

    By pigeonhole principle, any two 64-bit hashes with Hamming distance <= 4
    are guaranteed to share at least one chunk key.
    """
    return (
        (0, (fp_int >> 51) & 0x1FFF),
        (1, (fp_int >> 38) & 0x1FFF),
        (2, (fp_int >> 25) & 0x1FFF),
        (3, (fp_int >> 12) & 0x1FFF),
        (4, fp_int & 0xFFF),
    )
