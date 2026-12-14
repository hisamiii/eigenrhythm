#!/usr/bin/env python3
"""Deterministic, zero-LLM-token data-hygiene scrub for Wave 3 (#550).

Cleans both:
  1. The Wave 3 106k Creative Commons audio pack (metadata/genre/tag filter,
     duration/size filter, metadata+duration dedup, and fast CPU DSP quality
     + compact spectral-fingerprint near-duplicate audit).
  2. The Wave 3 scaled external taste matrices (`external_lb_wave3_p6.npz`
     and `external_lb_wave3_ug1k.npz`) using zero-leakage per-source bot,
     single-artist, sleep-loop/obsession, and sparsity filters.

Hard invariants:
  - 100% CPU (`nice -n 19`), zero GPU / zero Colab usage.
  - Zero leakage: all thresholds and filters are computed strictly on the
    external training matrices / CC audio pack; never inspects test users
    or test artists.
  - Strictly read-only (`mode=ro`) on `data/library.db`, `corpus.sqlite`,
    and `data/bench_p6/results_*.json`; writes outputs only under the
    specified output directory (default: `data/wave3_hygiene/`).
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import logging
import os
import sys
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

log = logging.getLogger("wave3_hygiene")

# ---------------------------------------------------------------------------
# 1. Audio Hygiene Rules & Configuration
# ---------------------------------------------------------------------------

FMA_NON_MUSIC_SPEECH: frozenset[str] = frozenset(
    {
        "Spoken",
        "Spoken Word",
        "Spoken Weird",
        "Poetry",
        "Sound Poetry",
        "Interview",
        "Radio",
        "Radio Art",
        "Radio Theater",
        "Talk Radio",
    }
)

FMA_NON_MUSIC_FIELD_SFX: frozenset[str] = frozenset(
    {
        "Field Recordings",
        "Audio Collage",
        "Sound Collage",
        "Sound Effects",
        "Sound Art",
    }
)

# Genres that do not rescue a pure "Noise" track into a musical subgenre
FMA_NOISE_NON_RESCUE: frozenset[str] = frozenset(
    {
        "Noise",
        "Experimental",
        "Avant-Garde",
        "Unclassifiable",
    }
)

JAMENDO_NON_MUSIC_NOISE_TAGS: frozenset[str] = frozenset(
    {
        "genre---noise",
    }
)

JAMENDO_NATURE_ONLY_TAGS: frozenset[str] = frozenset(
    {
        "mood/theme---rain",
        "mood/theme---nature",
        "mood/theme---soundscape",
        "genre---soundscapes",
    }
)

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
    max_clipped_sample_frac: float = 0.02
    clip_threshold: float = 0.999
    max_clip_run: int = 64
    max_dc_offset: float = 0.05
    broken_ch_dead_rms: float = 1e-4
    broken_ch_live_rms: float = 1e-2
    broken_ch_antiphase_corr: float = -0.95
    white_noise_flatness: float = 0.65
    white_noise_max_rms_cv: float = 0.12
    dedup_spectral_fp: bool = True


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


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


def compute_compact_fingerprint(mono: np.ndarray, sr: int) -> str:
    """Compute a fast deterministic 64-bit 2D time-frequency spectral-delta hash.

    Uses Philips-style 2D log-energy differences `(E[t+1, b] - E[t, b]) -
    (E[t+1, b+1] - E[t, b+1]) > 0` across 9 temporal slices and 9 log-spaced
    frequency bands (8x8 = 64 bits). Subtracting across both time and frequency
    eliminates 1/f spectral tilt and overall gain bias so distinct music tracks
    do not falsely collide while exact/re-encoded duplicates match deterministically.
    """
    n = mono.size
    n_fft = 1024
    if n < n_fft * 9:
        return "0" * 16
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    if rms < 1e-6:
        return "0" * 16
    mono_n = (mono / rms).astype(np.float32, copy=False)
    half = n_fft // 2 + 1
    win = np.hanning(n_fft).astype(np.float32)
    # 9 log-spaced frequency bands between ~80 Hz and ~min(8000 Hz, 0.45*sr)
    f_lo = max(1, int(round(80.0 * n_fft / sr)))
    f_hi = min(half - 1, int(round(min(8000.0, 0.45 * sr) * n_fft / sr)))
    edges = np.unique(np.round(np.geomspace(f_lo, max(f_hi, f_lo + 9), 10)).astype(np.int32))
    while edges.size < 10:
        edges = np.linspace(f_lo, max(f_hi, f_lo + 9), 10, dtype=np.int32)

    # 9 evenly spaced temporal slices, averaging 2 frames per slice
    n_slices = 9
    feats = np.zeros((n_slices, 9), dtype=np.float32)
    slice_len = n // n_slices
    for t_i in range(n_slices):
        s0 = t_i * slice_len
        s1 = min(n, (t_i + 1) * slice_len)
        if s1 - s0 < n_fft:
            continue
        mid_a = s0 + (s1 - s0 - n_fft) // 3
        mid_b = s0 + (2 * (s1 - s0 - n_fft)) // 3
        spec_acc = (
            np.abs(np.fft.rfft(mono_n[mid_a : mid_a + n_fft] * win))
            + np.abs(np.fft.rfft(mono_n[mid_b : mid_b + n_fft] * win))
        ).astype(np.float32) * 0.5
        for b in range(9):
            b0, b1 = int(edges[b]), max(int(edges[b + 1]), int(edges[b]) + 1)
            feats[t_i, b] = float(np.log(np.mean(spec_acc[b0:b1]) + 1e-3))

    # 2D time-frequency difference (8x8 = 64 bits; small deadband avoids rounding-noise flips on silent bands)
    dt = feats[1:, :] - feats[:-1, :]
    d2 = dt[:, :-1] - dt[:, 1:]
    bits = (d2.reshape(-1) > 1e-4).astype(np.uint8)
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def analyze_pcm_dsp(
    pcm: np.ndarray,
    sr: int,
    cfg: AudioHygieneConfig = AudioHygieneConfig(),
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

    # 1-second window RMS distribution
    win_n = max(int(sr), 1)
    n_win = max(1, n_frames // win_n)
    trimmed = mono[: n_win * win_n].reshape(n_win, win_n)
    win_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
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
            # Subsample for ultra-fast correlation
            step = max(1, n_frames // 24000)
            c0 = centered[::step, 0]
            c1 = centered[::step, 1]
            denom = float(np.linalg.norm(c0) * np.linalg.norm(c1)) + 1e-12
            ch_corr = float(np.dot(c0, c1) / denom)
            if ch_corr < cfg.broken_ch_antiphase_corr:
                reasons.append("broken_channel")

    # Severe digital clipping
    abs_arr = np.abs(arr)
    clipped_mask = abs_arr >= cfg.clip_threshold
    clip_frac = float(np.mean(clipped_mask))
    max_run = 0
    if clip_frac > 0.0:
        # Check channel 0 (and channel 1 if stereo)
        for c in range(min(n_ch, 2)):
            rlen = _longest_true_run(clipped_mask[:, c])
            if rlen > max_run:
                max_run = rlen
    if clip_frac > cfg.max_clipped_sample_frac or max_run >= cfg.max_clip_run:
        reasons.append("severe_clipping")

    # Spectral flatness (Wiener entropy) on Welch-averaged PSD over 16 evenly spaced 1024-sample frames
    # (Averaging power across frames before log avoids the single-frame Exp(1) e^-gamma = 0.561 bias.)
    n_fft = 1024
    flatness = 0.0
    if n_frames >= n_fft and global_rms >= 1e-5:
        starts = np.linspace(0, n_frames - n_fft, 16, dtype=np.int64)
        win_fn = np.hanning(n_fft).astype(np.float32)
        psd_acc = np.zeros(n_fft // 2, dtype=np.float64)
        for st in starts:
            fr = mono[st : st + n_fft] * win_fn
            psd_acc += (np.abs(np.fft.rfft(fr)) ** 2).astype(np.float64)[1:]  # skip DC
        psd = psd_acc / float(len(starts))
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


def _scan_one_shard_worker(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Decode and DSP-audit every `.opus` track inside a single `.tar` shard."""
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
            if name.suffix.lower() not in {".opus", ".ogg", ".wav", ".flac", ".mp3"}:
                continue
            stem = str(name.with_suffix(""))
            fobj = tf.extractfile(member)
            if fobj is None:
                records.append({"stem": stem, "shard": sp.name, "ok": False, "reasons": ["corrupt_or_nonfinite"], "fingerprint": ""})
                continue
            raw = fobj.read()
            try:
                pcm, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                res = analyze_pcm_dsp(pcm, int(sr), cfg)
            except Exception:  # noqa: BLE001
                res = {"ok": False, "reasons": ["corrupt_or_nonfinite"], "metrics": {}, "fingerprint": ""}
            records.append(
                {
                    "stem": stem,
                    "shard": sp.name,
                    "ok": bool(res["ok"]),
                    "reasons": list(res["reasons"]),
                    "metrics": res.get("metrics", {}),
                    "fingerprint": res.get("fingerprint", ""),
                }
            )
    return {
        "shard": sp.name,
        "n_tracks": len(records),
        "seconds": round(time.time() - t0, 2),
        "records": records,
    }


def scan_audio_shards_dsp(
    shard_paths: list[Path],
    out_path: Path | None = None,
    *,
    cfg: AudioHygieneConfig = AudioHygieneConfig(),
    workers: int = 8,
) -> dict[str, Any]:
    """Scan `.tar` audio shards in parallel on CPU and report DSP + spectral-fp drops."""
    t0 = time.time()
    cfg_dict = asdict(cfg)
    jobs = [(str(p), cfg_dict) for p in sorted(shard_paths) if p.exists()]
    all_recs: list[dict[str, Any]] = []
    shard_timings: list[dict[str, Any]] = []

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for res in ex.map(_scan_one_shard_worker, jobs):
                shard_timings.append({"shard": res["shard"], "n_tracks": res["n_tracks"], "seconds": res["seconds"]})
                all_recs.extend(res["records"])
    else:
        for job in jobs:
            res = _scan_one_shard_worker(job)
            shard_timings.append({"shard": res["shard"], "n_tracks": res["n_tracks"], "seconds": res["seconds"]})
            all_recs.extend(res["records"])

    # Deterministic order by (shard, stem) for spectral fingerprint dedup
    all_recs.sort(key=lambda r: (r["shard"], r["stem"]))
    reason_counts: Counter[str] = Counter()
    seen_fp: dict[str, str] = {}
    dropped_stems: dict[str, list[str]] = {}
    kept_stems: list[str] = []

    for rec in all_recs:
        stem = rec["stem"]
        reasons = list(rec["reasons"])
        fp = rec.get("fingerprint", "")
        if not reasons and cfg.dedup_spectral_fp and fp and fp != "0" * 16:
            if fp in seen_fp:
                reasons.append("dsp_spectral_duplicate")
            else:
                seen_fp[fp] = stem
        if reasons:
            dropped_stems[stem] = reasons
            for r in reasons:
                reason_counts[r] += 1
        else:
            kept_stems.append(stem)

    wall_s = round(time.time() - t0, 2)
    n_total = len(all_recs)
    n_drop = len(dropped_stems)
    report: dict[str, Any] = {
        "schema_version": "wave3_audio_dsp_audit_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": wall_s,
        "tracks_per_second": round(n_total / max(wall_s, 1e-3), 1),
        "n_shards": len(jobs),
        "n_total": n_total,
        "n_kept": len(kept_stems),
        "n_dropped": n_drop,
        "drop_pct": round(100.0 * n_drop / max(n_total, 1), 3),
        "reason_counts": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
        "reason_pcts": {k: round(100.0 * v / max(n_total, 1), 3) for k, v in sorted(reason_counts.items(), key=lambda kv: -kv[1])},
        "config": cfg_dict,
        "shard_timings": shard_timings,
        "dropped_stems": dropped_stems,
    }
    if out_path is not None:
        _atomic_write_json(out_path, report)
    return report


# ---------------------------------------------------------------------------
# 2. Full 106k Audio Manifest + Metadata Clean Keep-Mask Builder
# ---------------------------------------------------------------------------


def _load_fma_genre_sets(
    tracks_csv: Path,
    genres_csv: Path,
    target_fma_ids: set[str],
) -> dict[str, set[str]]:
    """Map 6-digit FMA track ID -> set of genre titles (top + subgenres)."""
    gid_to_title: dict[int, str] = {}
    with genres_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            gid_to_title[int(r["genre_id"])] = r["title"].strip()

    out: dict[str, set[str]] = {}
    with tracks_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        h0 = next(reader)
        h1 = next(reader)
        _h2 = next(reader)
        cols = [f"{a.strip()}.{b.strip()}".strip(".") for a, b in zip(h0, h1)]
        ci = {n: i for i, n in enumerate(cols)}
        i_gt = ci["track.genre_top"]
        i_gs = ci["track.genres"]
        for row in reader:
            if not row or not row[0].strip().isdigit():
                continue
            tid6 = f"{int(row[0].strip()):06d}"
            if tid6 not in target_fma_ids:
                continue
            gset: set[str] = set()
            gt = row[i_gt].strip() if i_gt < len(row) else ""
            if gt:
                gset.add(gt)
            raw_gs = row[i_gs].strip() if i_gs < len(row) else ""
            if raw_gs:
                try:
                    for g in ast.literal_eval(raw_gs):
                        gset.add(gid_to_title.get(int(g), str(g)))
                except Exception:  # noqa: BLE001
                    pass
            out[tid6] = gset
    return out


def _load_jamendo_tag_sets(tsv_path: Path, target_jam_ids: set[str]) -> dict[str, set[str]]:
    """Map `jamendo:track_...` -> set of lowercase Jamendo tags."""
    out: dict[str, set[str]] = {}
    with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
        _hdr = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            tid = f"jamendo:{parts[0].strip()}"
            if tid not in target_jam_ids:
                continue
            out[tid] = {t.strip().lower() for t in parts[5:] if t.strip()}
    return out


def build_audio_clean_mask(
    manifest_path: Path,
    out_path: Path,
    *,
    fma_tracks_csv: Path | None = None,
    fma_genres_csv: Path | None = None,
    jamendo_tsv: Path | None = None,
    dsp_report_path: Path | None = None,
    cfg: AudioHygieneConfig = AudioHygieneConfig(),
) -> dict[str, Any]:
    """Build deterministic keep-mask (`wave3_audio_clean_mask.json`) for 106k CC audio pack."""
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    fma_ids: set[str] = set()
    jam_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(r)
            if r.get("source") == "fma_large":
                fma_ids.add(str(r["track_id"]).split(":")[1])
            elif r.get("source") == "mtg_jamendo_raw30s":
                jam_ids.add(str(r["track_id"]))

    fma_genres: dict[str, set[str]] = {}
    if fma_tracks_csv and fma_genres_csv and fma_tracks_csv.exists() and fma_genres_csv.exists():
        fma_genres = _load_fma_genre_sets(fma_tracks_csv, fma_genres_csv, fma_ids)

    jam_tags: dict[str, set[str]] = {}
    if jamendo_tsv and jamendo_tsv.exists():
        jam_tags = _load_jamendo_tag_sets(jamendo_tsv, jam_ids)

    dsp_drops: dict[str, list[str]] = {}
    if dsp_report_path and dsp_report_path.exists():
        dsp_data = json.loads(dsp_report_path.read_text(encoding="utf-8"))
        dsp_drops = dsp_data.get("dropped_stems", {})

    # Deterministic order by track_id for deduplication
    rows_sorted = sorted(rows, key=lambda r: (str(r.get("track_id", "")), -int(r.get("opus_bytes", 0))))
    seen_meta_key: dict[tuple[str, str, int], str] = {}

    reason_counts: Counter[str] = Counter()
    source_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "kept": 0, "dropped": 0})
    keep_stems: list[str] = []
    keep_track_ids: list[str] = []
    drop_reasons_by_stem: dict[str, list[str]] = {}

    for r in rows_sorted:
        tid = str(r["track_id"])
        stem = str(r["stem"])
        src = str(r.get("source", "unknown"))
        dur = float(r.get("duration_s", 0.0))
        ob = int(r.get("opus_bytes", 0))
        na = str(r.get("norm_artist", "")).strip()
        nt = str(r.get("norm_title", "")).strip()
        source_stats[src]["total"] += 1

        reasons: list[str] = []

        if dur < cfg.min_duration_s:
            reasons.append("short_duration_lt_15s")
        if ob > 0 and ob < cfg.min_opus_bytes:
            reasons.append("tiny_opus_payload")

        if src == "fma_large" and fma_genres:
            tid6 = tid.split(":")[1]
            gset = fma_genres.get(tid6, set())
            if cfg.drop_fma_speech and (gset & FMA_NON_MUSIC_SPEECH):
                reasons.append("fma_non_music_speech_radio")
            if cfg.drop_fma_field_sfx and (gset & FMA_NON_MUSIC_FIELD_SFX):
                reasons.append("fma_non_music_field_collage_sfx")
            if cfg.drop_fma_pure_noise and ("Noise" in gset) and gset.issubset(FMA_NOISE_NON_RESCUE):
                reasons.append("fma_pure_noise_only")
        elif src == "mtg_jamendo_raw30s" and jam_tags:
            tset = jam_tags.get(tid, set())
            if cfg.drop_jamendo_pure_noise and tset:
                has_noise = bool(tset & JAMENDO_NON_MUSIC_NOISE_TAGS)
                musical_genres = {t for t in tset if t.startswith("genre---") and t not in {"genre---noise", "genre---experimental", "genre---ambient", "genre---darkambient"}}
                has_instrument = any(t.startswith("instrument---") for t in tset)
                if has_noise and not musical_genres and not has_instrument:
                    reasons.append("jamendo_pure_noise_only")
                elif (tset & JAMENDO_NATURE_ONLY_TAGS) and not musical_genres and not has_instrument:
                    reasons.append("jamendo_nature_soundscape_only")

        # Merge optional DSP drop reasons
        if stem in dsp_drops:
            for dr in dsp_drops[stem]:
                if dr not in reasons:
                    reasons.append(dr)

        # Metadata + rounded duration near-duplicate dedup (only among otherwise-kept tracks)
        if not reasons and cfg.dedup_metadata_duration and na and nt:
            if len(nt) > 2 and nt not in GENERIC_PLACEHOLDER_TITLES:
                # 0.5-second duration bucket
                dur_bucket = int(round(dur * 2.0))
                mkey = (na, nt, dur_bucket)
                if mkey in seen_meta_key:
                    reasons.append("near_duplicate_meta_duration")
                else:
                    seen_meta_key[mkey] = stem

        if reasons:
            drop_reasons_by_stem[stem] = reasons
            source_stats[src]["dropped"] += 1
            for rr in reasons:
                reason_counts[rr] += 1
        else:
            keep_stems.append(stem)
            keep_track_ids.append(tid)
            source_stats[src]["kept"] += 1

    n_total = len(rows_sorted)
    n_kept = len(keep_stems)
    n_drop = n_total - n_kept
    summary: dict[str, Any] = {
        "schema_version": "wave3_audio_clean_mask_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 2),
        "n_total": n_total,
        "n_kept": n_kept,
        "n_dropped": n_drop,
        "kept_pct": round(100.0 * n_kept / max(n_total, 1), 3),
        "drop_pct": round(100.0 * n_drop / max(n_total, 1), 3),
        "metadata_coverage": {
            "fma_genres_matched": len(fma_genres),
            "jamendo_tags_matched": len(jam_tags),
            "dsp_drops_merged": len(dsp_drops),
        },
        "by_source": dict(source_stats),
        "reason_counts": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
        "reason_pcts": {k: round(100.0 * v / max(n_total, 1), 3) for k, v in sorted(reason_counts.items(), key=lambda kv: -kv[1])},
        "config": asdict(cfg),
        "keep_stems": sorted(keep_stems),
        "keep_track_ids": sorted(keep_track_ids),
        "drop_reasons_by_stem": drop_reasons_by_stem,
    }
    _atomic_write_json(out_path, summary)
    return summary


# ---------------------------------------------------------------------------
# 3. Zero-Leakage Taste Matrix Hygiene
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TasteHygieneConfig:
    drop_single_artist_track_users: bool = True
    bot_deg_quantile: float | None = 0.995
    bot_plays_quantile: float | None = 0.995
    # Safety floor so low-degree sources (e.g. Spotify MPD playlists) are not over-trimmed
    bot_deg_min_floor: int = 50
    # Optional absolute hard caps (preserves genuine high-degree underground diggers)
    bot_deg_hard_cap: int | None = None
    bot_plays_hard_cap: int | None = None
    loop_top1_share: float | None = 0.90
    loop_min_plays: int = 50
    min_deg_track: int = 2
    min_deg_artist: int = 2
    clip_entry_plays_quantile: float | None = None


def _filter_csr_users(
    ptr: np.ndarray,
    idx: np.ndarray,
    cnt: np.ndarray,
    src: np.ndarray,
    *,
    is_track: bool,
    track_artist_id: np.ndarray | None,
    cfg: TasteHygieneConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Deterministically filter noisy users from a CSR matrix, strictly per-source."""
    u_total = len(ptr) - 1
    if u_total == 0:
        keep_u = np.zeros(0, dtype=bool)
        return ptr, idx, cnt, src, keep_u, {"u_before": 0, "u_after": 0, "nnz_before": 0, "nnz_after": 0, "reasons": {}}

    deg = np.diff(ptr)
    nz = deg > 0
    usum = np.zeros(u_total, dtype=np.float64)
    umax = np.zeros(u_total, dtype=np.float64)
    if np.all(nz):
        usum = np.add.reduceat(cnt.astype(np.float64), ptr[:-1])
        umax = np.maximum.reduceat(cnt.astype(np.float64), ptr[:-1])
    else:
        for u in np.flatnonzero(nz):
            sl = cnt[ptr[u] : ptr[u + 1]]
            usum[u] = float(sl.sum())
            umax[u] = float(sl.max())
    top1_share = np.where(usum > 0.0, umax / np.maximum(usum, 1.0), 0.0)

    min_deg = cfg.min_deg_track if is_track else cfg.min_deg_artist
    drop_sparse = deg < min_deg
    drop_bot_deg = np.zeros(u_total, dtype=bool)
    drop_bot_plays = np.zeros(u_total, dtype=bool)
    drop_loop = np.zeros(u_total, dtype=bool)
    drop_single_art = np.zeros(u_total, dtype=bool)

    per_src_thresholds: dict[str, dict[str, float]] = {}
    for s in sorted(np.unique(src).tolist()):
        m = src == s
        if not m.any():
            continue
        th: dict[str, float] = {}
        if cfg.bot_deg_quantile is not None:
            q_deg = float(np.quantile(deg[m], cfg.bot_deg_quantile))
            cap_deg = max(q_deg, float(cfg.bot_deg_min_floor))
            drop_bot_deg |= m & (deg > cap_deg)
            th["max_deg"] = round(cap_deg, 1)
        if cfg.bot_plays_quantile is not None:
            q_plays = float(np.quantile(usum[m], cfg.bot_plays_quantile))
            # Only apply play-volume bot cap if source has meaningful play counts (> min_floor)
            if q_plays > float(cfg.bot_deg_min_floor):
                drop_bot_plays |= m & (usum > q_plays)
                th["max_plays"] = round(q_plays, 1)
        if cfg.bot_deg_hard_cap is not None:
            drop_bot_deg |= m & (deg > int(cfg.bot_deg_hard_cap))
            th["hard_max_deg"] = float(cfg.bot_deg_hard_cap)
        if cfg.bot_plays_hard_cap is not None:
            drop_bot_plays |= m & (usum > float(cfg.bot_plays_hard_cap))
            th["hard_max_plays"] = float(cfg.bot_plays_hard_cap)
        per_src_thresholds[str(int(s))] = th

    if cfg.loop_top1_share is not None:
        drop_loop = (top1_share >= float(cfg.loop_top1_share)) & (usum >= float(cfg.loop_min_plays))

    if is_track and cfg.drop_single_artist_track_users and track_artist_id is not None:
        for u in range(u_total):
            p0, p1 = int(ptr[u]), int(ptr[u + 1])
            if p1 > p0:
                a0 = track_artist_id[idx[p0]]
                if np.all(track_artist_id[idx[p0:p1]] == a0):
                    drop_single_art[u] = True

    drop_any = drop_sparse | drop_bot_deg | drop_bot_plays | drop_loop | drop_single_art
    keep_u = ~drop_any

    # Rebuild CSR cleanly
    kept_indices = np.flatnonzero(keep_u)
    new_deg = deg[kept_indices]
    new_ptr = np.zeros(len(kept_indices) + 1, dtype=np.int64)
    np.cumsum(new_deg, out=new_ptr[1:])
    # Vectorized slice gather via row membership mask on entries
    entry_keep = np.repeat(keep_u, deg)
    new_idx = idx[entry_keep].astype(np.int32, copy=False)
    new_cnt = cnt[entry_keep].astype(np.int32, copy=True)
    new_src = src[kept_indices].astype(np.int8, copy=False)

    # Optional per-source entry play-count winsorization
    if cfg.clip_entry_plays_quantile is not None and new_cnt.size > 0:
        entry_src = np.repeat(new_src, new_deg)
        for s in sorted(np.unique(new_src).tolist()):
            em = entry_src == s
            if em.any():
                cap_c = max(1, int(round(float(np.quantile(new_cnt[em], cfg.clip_entry_plays_quantile)))))
                new_cnt[em] = np.minimum(new_cnt[em], cap_c)

    stats = {
        "u_before": int(u_total),
        "u_after": int(keep_u.sum()),
        "u_dropped": int(drop_any.sum()),
        "u_drop_pct": round(100.0 * float(drop_any.sum()) / max(u_total, 1), 3),
        "nnz_before": int(len(idx)),
        "nnz_after": int(len(new_idx)),
        "nnz_drop_pct": round(100.0 * float(len(idx) - len(new_idx)) / max(len(idx), 1), 3),
        "reasons": {
            "ultra_sparse_lt_min_deg": int(drop_sparse.sum()),
            "bot_high_degree": int(drop_bot_deg.sum()),
            "bot_high_plays": int(drop_bot_plays.sum()),
            "sleep_loop_single_item_spam": int(drop_loop.sum()),
            "single_artist_track_user": int(drop_single_art.sum()),
        },
        "per_source_thresholds": per_src_thresholds,
    }
    return new_ptr, new_idx, new_cnt, new_src, keep_u, stats


def clean_taste_matrix(
    in_npz: Path,
    out_npz: Path,
    *,
    cfg: TasteHygieneConfig = TasteHygieneConfig(),
) -> dict[str, Any]:
    """Scrub a Wave 3 `.npz` taste matrix with zero leakage and save drop-in `.npz`."""
    t0 = time.time()
    with np.load(in_npz, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        t_src = np.asarray(d["t_source_id"], dtype=np.int8) if "t_source_id" in d else np.zeros(len(t_ptr) - 1, dtype=np.int8)
        a_ptr = np.asarray(d["a_ptr"], dtype=np.int64)
        a_idx = np.asarray(d["a_idx"], dtype=np.int32)
        a_cnt = np.asarray(d["a_cnt"], dtype=np.int32)
        a_src = np.asarray(d["a_source_id"], dtype=np.int8) if "a_source_id" in d else np.zeros(len(a_ptr) - 1, dtype=np.int8)
        track_artist_id = np.asarray(d["track_artist_id"], dtype=np.int32)
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8")) if "meta_json" in d else {}
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64) if "train_orig_ids" in d else None
        eval_orig_ids = np.asarray(d["eval_orig_ids"], dtype=np.int64) if "eval_orig_ids" in d else None

    nt_ptr, nt_idx, nt_cnt, nt_src, keep_tu, t_stats = _filter_csr_users(
        t_ptr, t_idx, t_cnt, t_src, is_track=True, track_artist_id=track_artist_id, cfg=cfg
    )
    na_ptr, na_idx, na_cnt, na_src, _keep_au, a_stats = _filter_csr_users(
        a_ptr, a_idx, a_cnt, a_src, is_track=False, track_artist_id=None, cfg=cfg
    )

    n_tracks = len(track_artist_id)
    train_user_pop = np.zeros(n_tracks, dtype=np.int64)
    train_play_sum = np.zeros(n_tracks, dtype=np.float64)
    if nt_idx.size > 0:
        np.add.at(train_user_pop, nt_idx, 1)
        np.add.at(train_play_sum, nt_idx, nt_cnt.astype(np.float64))

    cov_t_before = int(np.unique(t_idx).size) if t_idx.size else 0
    cov_t_after = int(np.unique(nt_idx).size) if nt_idx.size else 0
    cov_a_before = int(np.unique(a_idx).size) if a_idx.size else 0
    cov_a_after = int(np.unique(na_idx).size) if na_idx.size else 0

    hygiene_meta = {
        "hygiene_version": "wave3_taste_hygiene_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - t0, 2),
        "config": asdict(cfg),
        "track_stats": t_stats,
        "artist_stats": a_stats,
        "coverage": {
            "track_before": cov_t_before,
            "track_after": cov_t_after,
            "track_total": n_tracks,
            "artist_before": cov_a_before,
            "artist_after": cov_a_after,
            "artist_total": int(track_artist_id.max()) + 1 if n_tracks else 0,
        },
    }
    meta_out = dict(meta)
    meta_out["wave3_hygiene"] = hygiene_meta

    save_kwargs: dict[str, Any] = {
        "t_ptr": nt_ptr,
        "t_idx": nt_idx,
        "t_cnt": nt_cnt,
        "t_source_id": nt_src,
        "a_ptr": na_ptr,
        "a_idx": na_idx,
        "a_cnt": na_cnt,
        "a_source_id": na_src,
        "track_artist_id": track_artist_id,
        "train_user_pop": train_user_pop,
        "train_play_sum": train_play_sum,
        "meta_json": np.frombuffer(json.dumps(meta_out).encode("utf-8"), dtype=np.uint8),
    }
    if train_orig_ids is not None:
        src0_mask = t_src == 0
        if int(src0_mask.sum()) == len(train_orig_ids):
            save_kwargs["train_orig_ids"] = train_orig_ids[keep_tu[src0_mask]]
        else:
            save_kwargs["train_orig_ids"] = train_orig_ids
    if eval_orig_ids is not None:
        save_kwargs["eval_orig_ids"] = eval_orig_ids

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(f".tmp_{out_npz.name}")
    np.savez_compressed(tmp_npz, **save_kwargs)
    os.replace(tmp_npz, out_npz)
    return hygiene_meta


# ---------------------------------------------------------------------------
# 4. Zero-Leakage Before-vs-After Inductive CF Benchmark (CPU)
# ---------------------------------------------------------------------------

TASTE_PRESETS: dict[str, TasteHygieneConfig] = {
    "surgical": TasteHygieneConfig(
        drop_single_artist_track_users=True,
        bot_deg_quantile=None,
        bot_plays_quantile=None,
        bot_deg_hard_cap=1500,
        bot_plays_hard_cap=100_000,
        loop_top1_share=0.95,
        loop_min_plays=50,
        min_deg_track=3,
        min_deg_artist=3,
    ),
    "conservative": TasteHygieneConfig(
        drop_single_artist_track_users=True,
        bot_deg_quantile=0.999,
        bot_plays_quantile=0.999,
        bot_deg_min_floor=50,
        loop_top1_share=0.95,
        loop_min_plays=50,
        min_deg_track=2,
        min_deg_artist=2,
    ),
    "moderate": TasteHygieneConfig(
        drop_single_artist_track_users=True,
        bot_deg_quantile=0.995,
        bot_plays_quantile=0.995,
        bot_deg_min_floor=50,
        loop_top1_share=0.90,
        loop_min_plays=50,
        min_deg_track=2,
        min_deg_artist=2,
    ),
    "moderate_min3": TasteHygieneConfig(
        drop_single_artist_track_users=True,
        bot_deg_quantile=0.995,
        bot_plays_quantile=0.995,
        bot_deg_min_floor=50,
        loop_top1_share=0.90,
        loop_min_plays=50,
        min_deg_track=3,
        min_deg_artist=3,
    ),
}


def eval_taste_hygiene_cf(
    data_dir: Path,
    out_dir: Path,
    *,
    presets: list[str] | None = None,
    run_ug1k: bool = True,
    run_p6: bool = True,
    seed: int = 7,
) -> dict[str, Any]:
    """Measure zero-leakage before-vs-after inductive CF on ug1k and bench_p6 (including IPS)."""
    import torch
    from eigenrhythm.bench.bench_1k_p6 import sample_stratified_1k_users
    from eigenrhythm.bench.external_lb_cf import (
        compute_exposure_background_gram,
        fit_debiased_taste_precision,
    )
    from eigenrhythm.bench.fast_eval import fast_rank_subset, ips_debiased_ndcg_at_k, load_fast_pack
    from eigenrhythm.bench.phase6g import make_p6g_v3_config
    from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus
    from eigenrhythm.model.heads_v2 import compute_csls_hubness
    from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedViewSpec

    # Reuse exact leak-free inductive CF fitter from prepare_wave3_pack.py
    scripts_dir = _REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from prepare_wave3_pack import _fit_fast_inductive_cf_embedding  # noqa: E402

    torch.set_num_threads(16)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    w1_dir = data_dir / "phase8_wave1"
    p6_dir = data_dir / "bench_p6"
    ug_dir = data_dir / "bench_underground_1k"
    w3_dir = data_dir / "wave3_dataprep"

    chosen = presets or ["conservative", "moderate", "moderate_min3"]
    results: dict[str, Any] = {
        "schema_version": "wave3_taste_hygiene_cf_v1",
        "seed": seed,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "presets": {k: asdict(TASTE_PRESETS[k]) for k in chosen},
        "clean_stats": {},
    }

    # Build cleaned matrices into out_dir
    ug_paths: dict[str, Path] = {"raw_wave3": w3_dir / "external_lb_wave3_ug1k.npz"}
    p6_paths: dict[str, Path] = {"raw_wave3": w3_dir / "external_lb_wave3_p6.npz"}
    for pname in chosen:
        cfg = TASTE_PRESETS[pname]
        if run_ug1k:
            up = out_dir / f"external_lb_wave3_ug1k_clean_{pname}.npz"
            st = clean_taste_matrix(w3_dir / "external_lb_wave3_ug1k.npz", up, cfg=cfg)
            results["clean_stats"][f"ug1k_{pname}"] = st
            ug_paths[pname] = up
        if run_p6:
            pp = out_dir / f"external_lb_wave3_p6_clean_{pname}.npz"
            st = clean_taste_matrix(w3_dir / "external_lb_wave3_p6.npz", pp, cfg=cfg)
            results["clean_stats"][f"p6_{pname}"] = st
            p6_paths[pname] = pp

    # Part A: bench_underground_1k
    if run_ug1k:
        log.info("[eval-cf] Evaluating ug1k before vs after taste hygiene...")
        corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
        ug_arts = corpus["track_artist_id"]
        n_ug = corpus["N"]
        held_r6_ug = corpus["held_r6_set"]
        held_r6_ug_arr = np.array(sorted(held_r6_ug), dtype=np.int64)
        vug = dict(np.load(w1_dir / "cache_ug1k_views.npz", allow_pickle=False))
        ug_audio_views = [vug["mu_s"], vug["mu_m"], vug["mert_s"], vug["clap2_s"], vug["omar_w"]]
        ug_aud_side = np.concatenate([vug["mu_s"][:, :128], vug["clap2_s"][:, :128]], axis=1).astype(np.float32)
        ug_aud_side /= np.linalg.norm(ug_aud_side, axis=1, keepdims=True) + 1e-8
        ug_tier_ultra = np.asarray(corpus["is_ultra_ug"], dtype=bool)
        ug_tier_indie = ~ug_tier_ultra
        ug_plays = np.asarray(
            corpus["ext_track_plays"] if float(np.sum(corpus["ext_track_plays"])) > 0 else corpus["global_train_plays"],
            dtype=np.float64,
        )

        peb_npz = ug_dir / "external_lb_underground.npz"
        with np.load(peb_npz, allow_pickle=False) as d:
            pop_ug = np.zeros(n_ug, dtype=np.float64)
            np.add.at(pop_ug, np.asarray(d["t_idx"], dtype=np.int64), 1.0)

        p_mu = fit_debiased_taste_precision(vug["mu_s"], peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
        p_mert = fit_debiased_taste_precision(vug["mert_s"], peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
        p_c2 = fit_debiased_taste_precision(vug["clap2_s"], peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
        g_mu = compute_exposure_background_gram(vug["mu_s"], pop_ug, eta=0.45)
        g_mert = compute_exposure_background_gram(vug["mert_s"], pop_ug, eta=0.45)
        g_c2 = compute_exposure_background_gram(vug["clap2_s"], pop_ug, eta=0.45)

        cfg_ug = make_p6g_v3_config(rec_boost=0.45, artist_coherence_beta=0.0)
        cfg_ug_r6 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)
        allow_r6 = np.ones(n_ug, dtype=bool)
        allow_r6[held_r6_ug_arr] = False
        all_idx = np.arange(n_ug, dtype=np.int64)

        ug_out: dict[str, Any] = {}
        for vname, npz_p in ug_paths.items():
            t_v = time.time()
            z_warm, z_ind, fit_info = _fit_fast_inductive_cf_embedding(
                npz_p,
                ug_audio_views,
                ug_aud_side,
                ug_arts,
                use_artist_graph=True,
                artist_graph_weight=0.35,
                ease_l2=25.0,
                woodbury_rank=384,
                svd_dim=256,
                source_balance_ratio=0.15,
                seed=seed,
            )
            z_r6_warm, z_r6_ind, fit_r6_info = _fit_fast_inductive_cf_embedding(
                npz_p,
                ug_audio_views,
                ug_aud_side,
                ug_arts,
                exclude_track_ids=held_r6_ug,
                use_artist_graph=True,
                artist_graph_weight=0.35,
                ease_l2=25.0,
                woodbury_rank=384,
                svd_dim=256,
                source_balance_ratio=0.15,
                seed=seed + 10,
            )

            p_cf = fit_debiased_taste_precision(z_warm, peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
            p_ind = fit_debiased_taste_precision(z_ind, peb_npz, ips_gamma=0.45, cond_max=10.0, seed=seed)
            g_cf = compute_exposure_background_gram(z_warm, pop_ug, eta=0.45)
            g_ind = compute_exposure_background_gram(z_ind, pop_ug, eta=0.45)
            r_w = compute_csls_hubness(z_warm, 20)
            r_i = compute_csls_hubness(z_ind, 20)

            specs_ug = [
                UnifiedViewSpec("cf_s", z_warm, r_w, w_ridge=0.48 * 0.88, w_csls=0.45 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_cf, bg_gram=g_cf),
                UnifiedViewSpec("cf_ind", z_ind, r_i, w_ridge=0.22 * 0.88, w_csls=0.25 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
                UnifiedViewSpec("mu_s", vug["mu_s"], vug["r_mu_s"], w_ridge=0.14 * 0.88, w_csls=0.12 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mu, bg_gram=g_mu),
                UnifiedViewSpec("mert_s", vug["mert_s"], vug["r_mert_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mert, bg_gram=g_mert),
                UnifiedViewSpec("clap2_s", vug["clap2_s"], vug["r_clap2_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_c2, bg_gram=g_c2),
            ]
            sc_ug, _ = EigenRhythmUnifiedV3(specs_ug, cfg_ug).score_components(
                corpus["c_train_items"], ug_arts, user_recs=corpus["c_train_rec"]
            )
            specs_cf_only = [
                UnifiedViewSpec("cf_s", z_warm, r_w, w_ridge=0.65, w_csls=0.05, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_cf, bg_gram=g_cf),
                UnifiedViewSpec("cf_ind", z_ind, r_i, w_ridge=0.30, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
            ]
            sc_ug_cf, _ = EigenRhythmUnifiedV3(specs_cf_only, cfg_ug).score_components(
                corpus["c_train_items"], ug_arts, user_recs=corpus["c_train_rec"]
            )

            p_r6_cf = fit_debiased_taste_precision(z_r6_warm, peb_npz, exclude_track_ids=held_r6_ug, ips_gamma=0.45, cond_max=10.0, seed=seed + 10)
            p_r6_ind = fit_debiased_taste_precision(z_r6_ind, peb_npz, exclude_track_ids=held_r6_ug, ips_gamma=0.45, cond_max=10.0, seed=seed + 10)
            g_r6_cf = compute_exposure_background_gram(z_r6_warm, pop_ug, eta=0.45, allow_mask=allow_r6)
            g_r6_ind = compute_exposure_background_gram(z_r6_ind, pop_ug, eta=0.45, allow_mask=allow_r6)
            specs_r6 = [
                UnifiedViewSpec("cf_s", z_r6_warm, compute_csls_hubness(z_r6_warm, 20), w_ridge=0.48 * 0.88, w_csls=0.45 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_r6_cf, bg_gram=g_r6_cf),
                UnifiedViewSpec("cf_ind", z_r6_ind, compute_csls_hubness(z_r6_ind, 20), w_ridge=0.22 * 0.88, w_csls=0.25 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_r6_ind, bg_gram=g_r6_ind),
                UnifiedViewSpec("mu_s", vug["mu_s"], vug["r_mu_s"], w_ridge=0.14 * 0.88, w_csls=0.12 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mu, bg_gram=g_mu),
                UnifiedViewSpec("mert_s", vug["mert_s"], vug["r_mert_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mert, bg_gram=g_mert),
                UnifiedViewSpec("clap2_s", vug["clap2_s"], vug["r_clap2_s"], w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_c2, bg_gram=g_c2),
            ]
            sc_ug_r6, _ = EigenRhythmUnifiedV3(specs_r6, cfg_ug_r6).score_components(corpus["r6_train_items"], ug_arts)

            nd_all, nd_cf_all, nd_ips, nd_u540, nd_i41500, nd_r6 = [], [], [], [], [], []
            for ui in range(corpus["U"]):
                seen_a = corpus["c_splits"][ui].seen_artists
                cand = all_idx[~np.isin(ug_arts, list(seen_a))]
                tgts = corpus["c_splits"][ui].test_tracks
                top20 = fast_rank_subset(sc_ug[ui], cand, top_k=20)
                nd_all.append(extended_rank_metrics(top20, tgts)["ndcg@20"])
                nd_ips.append(ips_debiased_ndcg_at_k(top20, tgts, ug_plays, k=20))
                top20_cf = fast_rank_subset(sc_ug_cf[ui], cand, top_k=20)
                nd_cf_all.append(extended_rank_metrics(top20_cf, tgts)["ndcg@20"])

                t_ultra = {t for t in tgts if ug_tier_ultra[t]}
                if t_ultra:
                    cand_u = cand[ug_tier_ultra[cand]]
                    nd_u540.append(extended_rank_metrics(fast_rank_subset(sc_ug[ui], cand_u, top_k=20), t_ultra)["ndcg@20"])
                t_indie = {t for t in tgts if ug_tier_indie[t]}
                if t_indie:
                    cand_i = cand[ug_tier_indie[cand]]
                    nd_i41500.append(extended_rank_metrics(fast_rank_subset(sc_ug[ui], cand_i, top_k=20), t_indie)["ndcg@20"])

                rt = corpus["r6_test_tracks"][ui]
                if rt:
                    r6_seen = corpus["r6_seen_artists"][ui]
                    r6_cand = held_r6_ug_arr[~np.isin(ug_arts[held_r6_ug_arr], list(r6_seen))] if r6_seen else held_r6_ug_arr
                    nd_r6.append(extended_rank_metrics(fast_rank_subset(sc_ug_r6[ui], r6_cand, top_k=20), rt)["ndcg@20"])

            ug_out[vname] = {
                "cold_ndcg@20": round(float(np.mean(nd_all)), 5),
                "cf_only_cold_ndcg@20": round(float(np.mean(nd_cf_all)), 5),
                "ips_cold_ndcg@20": round(float(np.mean(nd_ips)), 5),
                "ultra_5_40_ndcg@20": round(float(np.mean(nd_u540)), 5),
                "indie_41_500_ndcg@20": round(float(np.mean(nd_i41500)), 5),
                "strict_r6_ndcg@20": round(float(np.mean(nd_r6)), 5),
                "fit_info": fit_info,
                "fit_r6_info": fit_r6_info,
                "seconds": round(time.time() - t_v, 1),
            }
            log.info("  [ug1k %s] %s", vname, json.dumps({k: v for k, v in ug_out[vname].items() if not k.startswith("fit_")}))
        results["ug1k"] = ug_out

    # Part B: bench_p6 clean strict 5-fold 0-play-artist (including IPS)
    if run_p6:
        log.info("[eval-cf] Evaluating bench_p6 clean strict 5-fold before vs after taste hygiene...")
        pack = load_fast_pack(p6_dir / "fast_pack_p6f.npz")
        p6_arts = pack.track_artist_id
        p6_plays = np.asarray(pack.global_train_plays, dtype=np.float64)
        n_p6 = len(p6_arts)
        held_r6_p6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
        eval_users, _, _ = sample_stratified_1k_users(p6_dir / "external_lb_100k.npz", held_r6_p6, seed=2026)
        vp6 = dict(np.load(w1_dir / "cache_p6_views.npz", allow_pickle=False))
        p6_audio_views = [vp6["mu_s"], vp6["mu_m"], vp6["mert_s"], vp6["clap2_s"], vp6["omar_w"]]
        p6_aud_side = np.concatenate([vp6["mu_s"][:, :128], vp6["clap2_s"][:, :128]], axis=1).astype(np.float32)
        p6_aud_side /= np.linalg.norm(p6_aud_side, axis=1, keepdims=True) + 1e-8

        uniq_a = np.unique(p6_arts)
        perm_a = np.random.default_rng(seed).permutation(uniq_a)
        fold_artists = [set(int(x) for x in perm_a[fi::5].tolist()) for fi in range(5)]

        peb_npz_p6 = p6_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
        with np.load(peb_npz_p6, allow_pickle=False) as d:
            pop_p6 = np.zeros(n_p6, dtype=np.float64)
            np.add.at(pop_p6, np.asarray(d["t_idx"], dtype=np.int64), 1.0)
        cfg_p6 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)

        p6_out: dict[str, Any] = {}
        for vname, npz_p in p6_paths.items():
            t_v = time.time()
            f5_nd_comb: list[float] = []
            f5_nd_cf: list[float] = []
            f5_ips: list[float] = []
            for fi in range(5):
                excl_a = fold_artists[fi]
                allow_fi = ~np.isin(p6_arts, list(excl_a))
                cand_fi = np.flatnonzero(~allow_fi).astype(np.int64)

                _, z_ind_f, _ = _fit_fast_inductive_cf_embedding(
                    npz_p,
                    p6_audio_views,
                    p6_aud_side,
                    p6_arts,
                    exclude_artist_ids=excl_a,
                    use_artist_graph=True,
                    artist_graph_weight=0.35,
                    ease_l2=25.0,
                    woodbury_rank=384,
                    svd_dim=256,
                    source_balance_ratio=0.15,
                    seed=seed + fi,
                )
                p_ind = fit_debiased_taste_precision(z_ind_f, peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
                p_mu = fit_debiased_taste_precision(vp6["mu_s"], peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
                p_mert = fit_debiased_taste_precision(vp6["mert_s"], peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
                p_c2 = fit_debiased_taste_precision(vp6["clap2_s"], peb_npz_p6, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)

                g_ind = compute_exposure_background_gram(z_ind_f, pop_p6, eta=0.50, allow_mask=allow_fi)
                g_mu = compute_exposure_background_gram(vp6["mu_s"], pop_p6, eta=0.50, allow_mask=allow_fi)
                g_mert = compute_exposure_background_gram(vp6["mert_s"], pop_p6, eta=0.50, allow_mask=allow_fi)
                g_c2 = compute_exposure_background_gram(vp6["clap2_s"], pop_p6, eta=0.50, allow_mask=allow_fi)

                u_items_f: list[tuple[np.ndarray, np.ndarray]] = []
                u_tgts_f: list[set[int]] = []
                for u in eval_users:
                    tr_i, tr_w = u["c_train_items"]
                    te_tracks = sorted(u["c_test_tracks"])
                    all_u_i = np.concatenate([tr_i, np.array(te_tracks, dtype=np.int64)])
                    all_u_w = np.concatenate([tr_w, np.array([np.log1p(u["c_test_plays"][t]) for t in te_tracks], dtype=np.float32)])
                    in_fold = ~allow_fi[all_u_i]
                    if int(in_fold.sum()) < 1 or int((~in_fold).sum()) < 5:
                        continue
                    u_items_f.append((all_u_i[~in_fold], all_u_w[~in_fold]))
                    u_tgts_f.append(set(int(x) for x in all_u_i[in_fold].tolist()))

                r_i = compute_csls_hubness(z_ind_f, 20)
                sp_comb = [
                    UnifiedViewSpec("cf_ind", z_ind_f, r_i, w_ridge=0.45, w_csls=0.05, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
                    UnifiedViewSpec("mu_s", vp6["mu_s"], vp6["r_mu_s"], w_ridge=0.22, w_csls=0.03, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mu, bg_gram=g_mu),
                    UnifiedViewSpec("mert_s", vp6["mert_s"], vp6["r_mert_s"], w_ridge=0.14, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_mert, bg_gram=g_mert),
                    UnifiedViewSpec("clap2_s", vp6["clap2_s"], vp6["r_clap2_s"], w_ridge=0.14, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_c2, bg_gram=g_c2),
                ]
                sp_cf = [
                    UnifiedViewSpec("cf_ind", z_ind_f, r_i, w_ridge=0.90, w_csls=0.10, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p_ind, bg_gram=g_ind),
                ]
                sc_comb, _ = EigenRhythmUnifiedV3(sp_comb, cfg_p6).score_components(u_items_f, p6_arts)
                sc_cf, _ = EigenRhythmUnifiedV3(sp_cf, cfg_p6).score_components(u_items_f, p6_arts)
                for ui_f, tgts in enumerate(u_tgts_f):
                    top20 = fast_rank_subset(sc_comb[ui_f], cand_fi, top_k=20)
                    f5_nd_comb.append(extended_rank_metrics(top20, tgts)["ndcg@20"])
                    f5_ips.append(ips_debiased_ndcg_at_k(top20, tgts, p6_plays, k=20))
                    f5_nd_cf.append(extended_rank_metrics(fast_rank_subset(sc_cf[ui_f], cand_fi, top_k=20), tgts)["ndcg@20"])

            p6_out[vname] = {
                "n_user_fold_evals": len(f5_nd_comb),
                "clean_5fold_cold_ndcg@20": round(float(np.mean(f5_nd_comb)), 5),
                "clean_5fold_cf_only_ndcg@20": round(float(np.mean(f5_nd_cf)), 5),
                "clean_5fold_ips_ndcg@20": round(float(np.mean(f5_ips)), 5),
                "seconds": round(time.time() - t_v, 1),
            }
            log.info("  [p6 5-fold %s] %s", vname, json.dumps(p6_out[vname]))
        results["bench_p6_clean_5fold"] = p6_out

    results["total_seconds"] = round(time.time() - t0, 1)
    _atomic_write_json(out_dir / "wave3_taste_hygiene_cf_report.json", results)
    return results


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Wave 3 deterministic data-hygiene scrub (audio + taste)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_am = sub.add_parser("audio-mask", help="Build deterministic wave3_audio_clean_mask.json from manifest + metadata")
    p_am.add_argument("--manifest", type=Path, required=True)
    p_am.add_argument("--out", type=Path, required=True)
    p_am.add_argument("--fma-tracks-csv", type=Path, default=None)
    p_am.add_argument("--fma-genres-csv", type=Path, default=None)
    p_am.add_argument("--jamendo-tsv", type=Path, default=None)
    p_am.add_argument("--dsp-report", type=Path, default=None)
    p_am.add_argument("--min-duration", type=float, default=15.0)

    p_ad = sub.add_parser("audio-dsp", help="Run fast parallel CPU DSP + spectral-fingerprint audit on .tar shards")
    p_ad.add_argument("--shards-dir", type=Path, required=True)
    p_ad.add_argument("--out", type=Path, required=True)
    p_ad.add_argument("--workers", type=int, default=8)
    p_ad.add_argument("--glob", type=str, default="wave3_audio_*.tar")

    p_tc = sub.add_parser("taste-clean", help="Scrub a Wave 3 external taste .npz matrix")
    p_tc.add_argument("--in-npz", type=Path, required=True)
    p_tc.add_argument("--out-npz", type=Path, required=True)
    p_tc.add_argument("--preset", choices=sorted(TASTE_PRESETS.keys()), default="surgical")

    p_ev = sub.add_parser("eval-cf", help="Run zero-leakage before-vs-after inductive CF benchmark on CPU")
    p_ev.add_argument("--data-dir", type=Path, required=True)
    p_ev.add_argument("--out-dir", type=Path, required=True)
    p_ev.add_argument("--presets", type=str, default="conservative,moderate,moderate_min3")
    p_ev.add_argument("--skip-ug1k", action="store_true")
    p_ev.add_argument("--skip-p6", action="store_true")
    p_ev.add_argument("--seed", type=int, default=7)

    args = p.parse_args(argv)
    if args.cmd == "audio-mask":
        cfg = AudioHygieneConfig(min_duration_s=args.min_duration)
        res = build_audio_clean_mask(
            args.manifest,
            args.out,
            fma_tracks_csv=args.fma_tracks_csv,
            fma_genres_csv=args.fma_genres_csv,
            jamendo_tsv=args.jamendo_tsv,
            dsp_report_path=args.dsp_report,
            cfg=cfg,
        )
        log.info("audio-mask done: kept=%d/%d (%.2f%%), dropped=%d", res["n_kept"], res["n_total"], res["kept_pct"], res["n_dropped"])
        return 0

    if args.cmd == "audio-dsp":
        shards = sorted(args.shards_dir.glob(args.glob))
        res = scan_audio_shards_dsp(shards, out_path=args.out, workers=args.workers)
        log.info(
            "audio-dsp done: %d tracks in %.2fs (%.1f trk/s), dropped=%d (%.2f%%)",
            res["n_total"],
            res["wall_seconds"],
            res["tracks_per_second"],
            res["n_dropped"],
            res["drop_pct"],
        )
        return 0

    if args.cmd == "taste-clean":
        cfg = TASTE_PRESETS[args.preset]
        res = clean_taste_matrix(args.in_npz, args.out_npz, cfg=cfg)
        log.info("taste-clean (%s) done: %s", args.preset, json.dumps(res["track_stats"]["reasons"]))
        return 0

    if args.cmd == "eval-cf":
        presets = [s.strip() for s in args.presets.split(",") if s.strip()]
        eval_taste_hygiene_cf(
            args.data_dir,
            args.out_dir,
            presets=presets,
            run_ug1k=not args.skip_ug1k,
            run_p6=not args.skip_p6,
            seed=args.seed,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
