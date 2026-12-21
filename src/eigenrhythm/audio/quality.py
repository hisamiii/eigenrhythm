"""spectral transcode checker.

a lossy encoder low-passes the signal before coding (lame 128 kbps ~16 kHz, 192 kbps ~19 kHz,
320 kbps ~20 kHz; aac/opus similar shelves). a "flac" that was transcoded from such a file keeps the
shelf: a cliff in the long-term spectrum far below nyquist. we average the power spectrum over the
loudest frames, find the highest frequency that still carries real energy and the steepest cliff, and
flag lossless files whose content stops below `quality.lossless_min_cutoff_hz` (default 19 kHz)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LOSSLESS = {".flac", ".wav", ".aiff", ".aif", ".ape", ".wv", ".alac"}

# typical encoder low-pass shelves -> label
SHELVES = [(15_500, 16_500, "~128 kbps mp3 / low-bitrate aac"), (16_500, 17_500, "~160 kbps mp3"),
           (17_500, 19_000, "~192 kbps mp3 / aac"), (19_000, 20_200, "~256-320 kbps mp3 / aac")]


@dataclass
class QualityReport:
    path: str
    sample_rate: int
    cutoff_hz: float
    cliff_hz: float | None
    cliff_db: float
    lossless_container: bool
    verdict: str
    likely_source: str | None


def _decode(path: str | Path, seconds: float = 90.0, offset: float = 30.0) -> tuple[np.ndarray, int]:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    sr = int((probe.stdout.strip() or "44100").split(",")[0])
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(offset), "-t", str(seconds), "-i", str(path),
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    y = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)
    if len(y) < sr * 5:  # short file: analyse from the start
        cmd[cmd.index("-ss") + 1] = "0"
        y = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)
    return y, sr


def spectrum_db(y: np.ndarray, sr: int, n_fft: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    hop = n_fft // 2
    n = 1 + (len(y) - n_fft) // hop
    if n < 4:
        raise ValueError("audio too short for spectral analysis")
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = y[idx] * np.hanning(n_fft)[None, :]
    rms = np.sqrt((frames ** 2).mean(1))
    loud = frames[rms >= np.percentile(rms, 50)]
    P = (np.abs(np.fft.rfft(loud, axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    return f, 10 * np.log10(P + 1e-20)


def analyse_spectrum(f: np.ndarray, S: np.ndarray, floor_drop_db: float = 70.0) -> tuple[float, float | None, float, bool]:
    """returns (cutoff_hz, cliff_hz, cliff_db, is_shelf)."""
    k = max(3, int(len(f) * 200 / f[-1]))  # ~200 hz smoothing
    # Edge-pad S before smoothing so negative dB values near Nyquist are never zero-padded to 0.0 dB.
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    Ss = np.convolve(np.pad(S, (pad_l, pad_r), mode="edge"), np.ones(k) / k, mode="valid")
    ref = np.median(Ss[(f >= 2000) & (f <= 8000)])
    above = np.where((Ss > ref - floor_drop_db) & (f > 1000))[0]
    cutoff = float(f[above[-1]]) if len(above) else 0.0
    # steepest cliff: level drop across a 1 khz window, searched between 10 khz and nyquist - 500 hz
    w = max(1, int(len(f) * 500 / f[-1]))
    best_db, best_f = 0.0, None
    for i in range(w, len(f) - w):
        if f[i] < 10_000 or f[i] > f[-1] - 500:
            continue
        drop = Ss[i - w] - Ss[i + w]
        if drop > best_db:
            best_db, best_f = float(drop), float(f[i])
    # a shelf: a steep cliff after which the spectrum stays well below the level just before it, flat until
    # nyquist. genuine masters roll off gradually; encoders cut abruptly. (dither / decoder noise keeps the
    # post-shelf floor only ~20-30 db down on loud masters, so the test is relative, not absolute)
    shelf = False
    if best_f is not None and best_db >= 15:
        pre = Ss[(f > best_f - 1500) & (f < best_f - 500)]
        post = Ss[(f > best_f + 500) & (f < f[-1] - 300)]
        if len(pre) and len(post):
            shelf = float(np.median(pre) - np.median(post)) >= 15 and float(np.std(post)) < 4.0
    return cutoff, best_f, best_db, shelf


def check_file(path: str | Path, cfg=None) -> QualityReport:
    min_cut = float(cfg.get("quality.lossless_min_cutoff_hz", 19000)) if cfg else 19000.0
    y, sr = _decode(path)
    f, S = spectrum_db(y, sr)
    cutoff, cliff_f, cliff_db, shelf = analyse_spectrum(f, S)
    lossless = Path(path).suffix.lower() in LOSSLESS
    nyq = sr / 2
    edge = cliff_f if shelf else cutoff
    source = None
    for lo, hi, label in SHELVES:
        if lo <= edge < hi:
            source = label
    if lossless:
        if nyq > min_cut and edge < min_cut and (shelf or cutoff < min_cut - 1000):
            verdict = "likely_transcode"
        elif shelf and edge < nyq - 1200:
            verdict = "suspect"  # 19-20.5 khz shelf: possibly a 256-320 kbps transcode
        else:
            verdict = "ok"
    else:
        verdict = "lossy"
    return QualityReport(str(path), sr, round(edge), round(cliff_f) if cliff_f else None, round(cliff_db, 1),
                         lossless, verdict, source if verdict != "ok" else None)


def _safe_check(args):
    path, min_cut = args
    try:
        return check_file(path, _MinCut(min_cut)).__dict__
    except Exception as e:  # noqa: BLE001
        return {"path": path, "verdict": "error", "error": str(e)}


class _MinCut:
    def __init__(self, v):
        self.v = v

    def get(self, key, default=None):
        return self.v


def scan_library_quality(cfg, workers: int = 16) -> dict:
    """check every lossless file in the library; writes data/quality_report.json."""
    import json
    from concurrent.futures import ProcessPoolExecutor

    from eigenrhythm.db import connect
    con = connect(cfg.path("paths.db"))
    paths = [r[0] for r in con.execute("SELECT path FROM tracks") if Path(r[0]).suffix.lower() in LOSSLESS]
    con.close()
    min_cut = float(cfg.get("quality.lossless_min_cutoff_hz", 19000))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_safe_check, [(p, min_cut) for p in paths], chunksize=4))
    flagged = [r for r in res if r["verdict"] == "likely_transcode"]
    out = {"checked": len(res), "flagged": len(flagged), "suspect": sum(r["verdict"] == "suspect" for r in res),
           "errors": sum(r["verdict"] == "error" for r in res),
           "flagged_files": sorted(flagged, key=lambda r: r.get("cutoff_hz", 0))}
    (cfg.path("paths.data_dir") / "quality_report.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return {k: v for k, v in out.items() if k != "flagged_files"} | {
        "examples": [(Path(r["path"]).name, r["cutoff_hz"], r["likely_source"]) for r in flagged[:10]]}
