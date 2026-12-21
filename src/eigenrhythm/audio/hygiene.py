"""Deterministic CPU audio DSP hygiene, clip seek offset, and 64-bit shift-invariant fingerprinting.

Single source of truth imported by both `eigenrhythm.harvest.wave4` and `scripts/clean_wave3_data.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import io
import logging
import os
from pathlib import Path
import tarfile
import time
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import as_strided, sliding_window_view

_hygiene_log = logging.getLogger("wave3_hygiene")
AUDIO_SCAN_EXTS = frozenset({".opus", ".ogg", ".wav", ".flac", ".mp3"})

try:
    from scipy import fft as _sp_fft
except Exception:  # noqa: BLE001
    _sp_fft = None


def _rfft_f32(frames: np.ndarray) -> np.ndarray:
    if _sp_fft is not None:
        return _sp_fft.rfft(frames, axis=1, workers=1)
    return np.fft.rfft(frames, axis=1)


@functools.lru_cache(maxsize=32)
def _hann_window_f32(n_fft: int) -> np.ndarray:
    w = np.hanning(int(n_fft)).astype(np.float32)
    w.setflags(write=False)
    return w


@functools.lru_cache(maxsize=64)
def _fp_static_tables(
    sr: int,
    n_fft: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute immutable filterbank projection matrices and temporal taper weights."""
    win = _hann_window_f32(n_fft)
    half = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)

    # 12-bin chroma mean projection matrix (half, 12)
    c_mask = (freqs >= 65.0) & (freqs <= min(4200.0, 0.45 * sr))
    c_bins = np.flatnonzero(c_mask)
    midi = np.round(69.0 + 12.0 * np.log2(np.maximum(freqs[c_bins], 1e-3) / 440.0)).astype(np.int32) % 12
    chroma_mat = np.zeros((half, 12), dtype=np.float32)
    for pc in range(12):
        sel = c_bins[midi == pc]
        if sel.size > 0:
            chroma_mat[sel, pc] = np.float32(1.0 / float(sel.size))

    # 17 log-spaced spectral band mean projection matrix (half, 17)
    f_lo = max(1, int(round(80.0 * n_fft / sr)))
    f_hi = min(half - 1, int(round(min(6000.0, 0.45 * sr) * n_fft / sr)))
    edges = np.unique(np.round(np.geomspace(f_lo, max(f_hi, f_lo + 17), 18)).astype(np.int32))
    if edges.size < 18:
        edges = np.linspace(f_lo, max(f_hi, f_lo + 17), 18, dtype=np.int32)
    band_mat = np.zeros((half, 17), dtype=np.float32)
    for b in range(17):
        b0, b1 = int(edges[b]), max(int(edges[b + 1]), int(edges[b]) + 1)
        band_mat[b0:b1, b] = np.float32(1.0 / float(b1 - b0))

    # Smooth Hann-tapered temporal weights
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
    x_idx = np.linspace(-1.0, 1.0, 17, dtype=np.float32)
    x_den = float(np.dot(x_idx, x_idx))

    for arr in (chroma_mat, band_mat, w_glob, w_q0, w_q1, w_q2, x_idx):
        arr.setflags(write=False)
    return win, chroma_mat, band_mat, w_glob, w_q0, w_q1, w_q2, x_idx, x_den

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
        frames = as_strided(
            mono_n,
            shape=(n_avail, n_fft),
            strides=(hop * mono_n.strides[0], mono_n.strides[0]),
        )
    else:
        starts = np.linspace(0, n - n_fft, 512, dtype=np.int64)
        frames = sliding_window_view(mono_n, n_fft)[starts]
    n_frames = int(frames.shape[0])
    win, chroma_mat, band_mat, w_glob, w_q0, w_q1, w_q2, x_idx, x_den = _fp_static_tables(sr, n_fft, n_frames)
    spec = _rfft_f32(frames * win[None, :])
    pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)

    # 1 & 2. 12-bin chroma + 17 log-spaced spectral bands via BLAS GEMM
    chroma_f = pwr @ chroma_mat
    band_f = pwr @ band_mat

    # Global tilt-detrended spectral-band deltas (16 bits)
    e_glob = np.log(w_glob @ band_f + 1e-8)
    slope = float(np.dot(x_idx, e_glob - e_glob.mean()) / x_den)
    e_glob_dt = e_glob - slope * x_idx
    b_spec_glob = (e_glob_dt[1:] - e_glob_dt[:-1]) > 0.0

    # Global chroma deltas (12 + 12 = 24 bits)
    c_glob = np.log(w_glob @ chroma_f + 1e-8)
    b_ch_adj = (c_glob - np.roll(c_glob, -1)) > 0.0
    b_ch_5th = (c_glob - np.roll(c_glob, -5)) > 0.0

    # Broad temporal 6-band spectral evolution covering ALL 17 mel bands (0..16, including 2.18-6.0 kHz vocal presence!)
    edges = np.linspace(0, band_f.shape[1], 7, dtype=np.int64)
    coarse_f = np.stack([band_f[:, int(edges[i]) : int(edges[i + 1])].mean(axis=1) for i in range(6)], axis=1)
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

    # Transpose once to contiguous (C, T) so mean/var/mono/corr all hit contiguous SIMD reductions
    ch_t = np.ascontiguousarray(arr.T)
    ch_means = np.mean(ch_t, axis=1, dtype=np.float64).astype(np.float32)
    max_dc = float(np.max(np.abs(ch_means)))
    if max_dc > cfg.max_dc_offset:
        reasons.append("dc_offset")

    # Per-channel RMS (DC-removed) on contiguous channels
    ch_rms = np.sqrt(np.var(ch_t, axis=1, dtype=np.float64) + 1e-12).astype(np.float32)
    if n_ch == 2:
        mono = (ch_t[0] + ch_t[1]) * np.float32(0.5) - np.float32(0.5 * (float(ch_means[0]) + float(ch_means[1])))
    elif n_ch > 1:
        mono = np.mean(ch_t, axis=0) - np.float32(np.mean(ch_means))
    else:
        mono = ch_t[0] - ch_means[0]
    global_rms = float(np.sqrt(np.mean(mono * mono, dtype=np.float64) + 1e-12))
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
            c0 = ch_t[0, ::step] - ch_means[0]
            c1 = ch_t[1, ::step] - ch_means[1]
            denom = float(np.linalg.norm(c0) * np.linalg.norm(c1)) + 1e-12
            ch_corr = float(np.dot(c0, c1) / denom)
            if ch_corr < cfg.broken_ch_antiphase_corr:
                reasons.append("broken_channel")

    # Severe digital clipping (>= 5% clipped samples OR >= max_clip_run_ms continuous rail-clipping).
    # Fast-path: if peak amplitude is strictly below clip threshold, skip all full-array diff/mask allocations.
    min_clip_th = min(cfg.clip_threshold, cfg.post_opus_clip_threshold) if post_opus else cfg.clip_threshold
    peak_abs = max(float(np.max(arr)), -float(np.min(arr)))
    max_clip_run_samples = max(1, int(round(sr * (cfg.max_clip_run_ms / 1000.0))))
    clip_frac = 0.0
    max_run = 0
    if peak_abs >= min_clip_th:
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
        win_fn = _hann_window_f32(n_fft)
        lo_bin = max(1, int(round(cfg.white_noise_passband_lo_hz * n_fft / sr)))
        hi_hz = min(cfg.white_noise_passband_hi_hz, 0.45 * sr)
        hi_bin = min(n_fft // 2, max(lo_bin + 8, int(round(hi_hz * n_fft / sr))))
        frames = sliding_window_view(mono, n_fft)[starts] * win_fn[None, :]
        spec = _rfft_f32(frames)
        pw_slice = spec[:, lo_bin:hi_bin]
        pw = (pw_slice.real.astype(np.float64) ** 2) + (pw_slice.imag.astype(np.float64) ** 2)
        psd = np.mean(pw, axis=0)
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


def scan_tar_entries_chunk_worker(
    args: tuple[str, list[tuple[str, int, int, bool]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Spawn-safe worker: decode & DSP-audit a chunk of uncompressed `.tar` members via `os.pread`."""
    import soundfile as sf

    shard_path_str, entries, cfg_dict = args
    cfg = AudioHygieneConfig(**cfg_dict)
    shard_name = Path(shard_path_str).name
    records: list[dict[str, Any]] = []
    fd = os.open(shard_path_str, os.O_RDONLY)
    try:
        for stem, offset_data, size, is_post_opus in entries:
            err_msg = ""
            try:
                raw = os.pread(fd, size, offset_data)
                pcm, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                res = analyze_pcm_dsp(pcm, int(sr), cfg, post_opus=is_post_opus)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"
                _hygiene_log.warning("DSP decode/audit failed on %s/%s: %s", shard_name, stem, err_msg)
                res = {"ok": False, "reasons": ["corrupt_or_nonfinite"], "metrics": {}, "fingerprint": ""}
            records.append(
                {
                    "stem": stem,
                    "shard": shard_name,
                    "ok": bool(res["ok"]),
                    "reasons": list(res["reasons"]),
                    "metrics": res.get("metrics", {}),
                    "fingerprint": res.get("fingerprint", ""),
                    "error": err_msg,
                }
            )
    finally:
        os.close(fd)
    return records


def scan_one_shard_worker(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Spawn-safe worker: decode & DSP-audit every audio track inside a single `.tar` shard."""
    import soundfile as sf

    shard_path_str, cfg_dict = args
    cfg = AudioHygieneConfig(**cfg_dict)
    sp = Path(shard_path_str)
    t0 = time.time()
    records: list[dict[str, Any]] = []
    with tarfile.open(sp, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = Path(member.name)
            if name.suffix.lower() not in AUDIO_SCAN_EXTS:
                continue
            stem = str(name.with_suffix(""))
            fobj = tf.extractfile(member)
            if fobj is None:
                records.append({"stem": stem, "shard": sp.name, "ok": False, "reasons": ["corrupt_or_nonfinite"], "fingerprint": ""})
                continue
            raw = fobj.read()
            err_msg = ""
            try:
                pcm, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                res = analyze_pcm_dsp(
                    pcm,
                    int(sr),
                    cfg,
                    post_opus=name.suffix.lower() in {".opus", ".ogg"},
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"
                _hygiene_log.warning("DSP decode/audit failed on %s/%s: %s", sp.name, stem, err_msg)
                res = {"ok": False, "reasons": ["corrupt_or_nonfinite"], "metrics": {}, "fingerprint": ""}
            records.append(
                {
                    "stem": stem,
                    "shard": sp.name,
                    "ok": bool(res["ok"]),
                    "reasons": list(res["reasons"]),
                    "metrics": res.get("metrics", {}),
                    "fingerprint": res.get("fingerprint", ""),
                    "error": err_msg,
                }
            )
    return {
        "shard": sp.name,
        "n_tracks": len(records),
        "seconds": round(time.time() - t0, 2),
        "records": records,
    }
