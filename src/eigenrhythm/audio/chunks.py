"""structural section chunk packer.

every track becomes 3 x 15 s mono 24 kHz opus chunks:
  k=0 early   (verse-ish, ~12% in, past the intro)
  k=1 peak    (15 s window with the highest loudness + onset density: the drop / chorus)
  k=2 late    (~75% in: breakdown / second drop / outro build)
these are the only audio the encoders ever see, so the catalogue never needs re-decoding.
30 s previews use evenly spaced windows (0 / 7.5 / 15 s).
"""

from __future__ import annotations

import logging
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from eigenrhythm.config import Config
from eigenrhythm.db import connect

log = logging.getLogger(__name__)

KINDS = ("early", "peak", "late")


def decode_mono(path: str | Path, sr: int, nice: int = 10, max_seconds: float | None = None) -> np.ndarray:
    cmd = ["nice", "-n", str(nice), "ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def _opus_level(bitrate: str) -> float:
    """libsndfile maps opus bitrate to a 0..1 compression level (measured: 0.9 ~ 32 kbps mono 24 kHz)."""
    kbps = float(str(bitrate).lower().rstrip("k"))
    table = [(32, 0.9), (45, 0.85), (58, 0.8), (82, 0.7), (133, 0.5)]
    for k, lvl in table:
        if kbps <= k:
            return lvl
    return 0.4


def encode_opus(pcm: np.ndarray, sr: int, out: Path, bitrate: str, nice: int = 10) -> None:
    """ogg/opus via libsndfile (bundled with the soundfile wheel), so no libopus-enabled ffmpeg is needed."""
    import soundfile as sf
    sf.write(str(out), np.clip(pcm, -1, 1).astype(np.float32), sr, format="OGG", subtype="OPUS",
             compression_level=_opus_level(bitrate))


def frame_features(y: np.ndarray, sr: int, hop_s: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """per-frame rms (dB) and spectral-flux onset strength at hop_s resolution."""
    import scipy.fft

    hop = int(sr * hop_s)
    n_fft = 2048
    yf = np.asarray(y, dtype=np.float32)
    if len(yf) < n_fft:
        yf = np.pad(yf, (0, n_fft - len(yf)))
    win = np.hanning(n_fft).astype(np.float32)
    # Zero-copy strided window view + single-precision PocketFFT (avoids ~78 MB int64 idx & fp64 upcast)
    frames = np.lib.stride_tricks.sliding_window_view(yf, n_fft)[::hop] * win[None, :]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + np.float32(1e-10))
    mag = np.log1p(np.abs(scipy.fft.rfft(frames, axis=1, workers=1)) * np.float32(10.0))
    flux = np.maximum(np.diff(mag, axis=0, prepend=mag[:1]), np.float32(0.0)).sum(axis=1)
    return 20 * np.log10(rms + 1e-8), flux


def choose_sections(y: np.ndarray, sr: int, chunk_s: float) -> list[tuple[float, str, float]]:
    """return [(start_seconds, kind, energy_score)] for early / peak / late."""
    yf = np.asarray(y, dtype=np.float32)
    if not np.all(np.isfinite(yf)):
        raise ValueError("choose_sections: non-finite audio samples (NaN/Inf) detected")
    dur = len(yf) / sr
    if dur <= chunk_s * 3:
        span = max(dur - chunk_s, 0.0)
        return [(span * f, k, 0.0) for f, k in zip((0.0, 0.5, 1.0), KINDS)]
    hop_s = 0.05
    rms_db, flux = frame_features(yf, sr, hop_s)
    w = int(chunk_s / hop_s)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-6)  # noqa: E731
    score = z(np.maximum(rms_db, rms_db.max() - 60)) + 0.5 * z(np.log1p(flux))
    win = np.convolve(score, np.ones(w) / w, mode="valid")  # win[i] = mean score of window starting at frame i
    last = dur - chunk_s
    early = min(max(0.12 * dur, 8.0), last)
    late = min(0.75 * dur, last - 1.0)
    # peak: best window not overlapping early/late when the track is long enough
    starts = np.arange(len(win)) * hop_s
    valid = (starts >= 0.15 * dur) & (starts <= min(0.88 * dur, last))
    if dur >= chunk_s * 4:
        valid &= (np.abs(starts - early) >= chunk_s) & (np.abs(starts - late) >= chunk_s)
    if not valid.any():
        valid = starts <= last
    cand = np.where(valid, win, -np.inf)
    i = int(np.argmax(cand))
    e = lambda s: float(win[min(int(s / hop_s), len(win) - 1)])  # noqa: E731
    return [(early, "early", e(early)), (float(starts[i]), "peak", float(win[i])), (late, "late", e(late))]


def pack_item(src: str, out_prefix: str, sr: int, chunk_s: float, bitrate: str, nice: int,
              preview: bool = False) -> list[dict]:
    if nice and os.nice(0) < nice:
        os.nice(nice - os.nice(0))
    y = decode_mono(src, sr, nice, max_seconds=40 if preview else None)
    if len(y) < sr:  # < 1 s of audio: unusable
        raise ValueError(f"too short: {src}")
    if preview:
        dur = len(y) / sr
        span = max(dur - chunk_s, 0.0)
        secs = [(span * f, k, 0.0) for f, k in zip((0.0, 0.5, 1.0), KINDS)]
    else:
        secs = choose_sections(y, sr, chunk_s)
    out = []
    n = int(chunk_s * sr)
    for k, (start, kind, energy) in enumerate(secs):
        a = int(start * sr)
        seg = y[a:a + n]
        if len(seg) < n:
            seg = np.pad(seg, (0, n - len(seg)))
        path = Path(f"{out_prefix}_{k}.opus")
        encode_opus(seg, sr, path, bitrate, nice)
        out.append({"k": k, "start": round(start, 2), "kind": kind, "path": str(path), "energy": energy})
    return out


def _pack_many(cfg: Config, items: list[tuple[str, int, str, str]], preview: bool, limit: int | None) -> dict:
    """items: (item_type, item_id, src_path, out_prefix)."""
    sr = int(cfg.get("audio.sample_rate", 24000))
    chunk_s = float(cfg.get("audio.chunk_seconds", 15))
    bitrate = cfg.get("audio.opus_bitrate", "32k")
    nice = int(cfg.get("audio.nice", 10))
    workers = int(cfg.get("audio.workers", 8))
    con = connect(cfg.path("paths.db"))
    done = {(r[0], r[1]) for r in con.execute("SELECT item_type, item_id FROM chunks GROUP BY 1, 2 HAVING COUNT(*)=3")}
    todo = [it for it in items if (it[0], it[1]) not in done]
    if limit:
        todo = todo[:limit]
    ok = fail = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(pack_item, src, pre, sr, chunk_s, bitrate, nice, preview): (t, i) for t, i, src, pre in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            t, i = futs[fut]
            try:
                secs = fut.result()
            except Exception as e:  # noqa: BLE001
                fail += 1
                log.warning("chunking failed for %s %s: %s", t, i, e)
                continue
            for s in secs:
                con.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?)",
                            (t, i, s["k"], s["start"], s["kind"], s["path"], s["energy"]))
            ok += 1
            if n % 200 == 0:
                con.commit()
                log.info("chunked %d/%d", n, len(todo))
    con.commit()
    con.close()
    return {"todo": len(todo), "ok": ok, "failed": fail, "already": len(done)}


def pack_library(cfg: Config, limit: int | None = None) -> dict:
    out_dir = cfg.path("paths.chunks_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.path("paths.db"))
    rows = con.execute("SELECT id, path FROM tracks ORDER BY id").fetchall()
    con.close()
    items = [("track", r["id"], r["path"], str(out_dir / f"t{r['id']:06d}")) for r in rows]
    res = _pack_many(cfg, items, preview=False, limit=limit)
    res["bytes"] = sum(p.stat().st_size for p in out_dir.glob("*.opus"))
    return res


def pack_candidates(cfg: Config) -> dict:
    out_dir = cfg.path("paths.chunks_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.path("paths.db"))
    rows = con.execute("SELECT id, preview_path FROM candidates WHERE preview_path IS NOT NULL").fetchall()
    con.close()
    items = [("candidate", r["id"], r["preview_path"], str(out_dir / f"c{r['id']:06d}")) for r in rows]
    return _pack_many(cfg, items, preview=True, limit=None)
