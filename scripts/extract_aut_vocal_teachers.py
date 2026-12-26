#!/usr/bin/env python3
"""Stage-1 vocal-gated Qwen3-ASR-1.7B AuT encoder-only teacher extractor.

Produces static-shape teacher arrays matching `EncoderV3Config`:
  - `vocal_teacher_emb.npy`: `(N_items, teacher_dim)` fp16 (post-cast finiteness checked!)
  - `vocal_teacher_mask.npy`: `(N_items,)` bool (`True` iff continuous gate weight > 0 and finite)
  - `vocal_teacher_weight.npy`: `(N_items,)` float32 continuous `p_vocal` gate in `[0.0, 1.0]`
  - `aut_summary.json`: provenance + coverage + gate distribution stats

Uses a smooth continuous `p_vocal` ramp instead of a brittle binary threshold:
  - `p_vocal <= low`  -> weight `0.0` (instrumental / non-vocal; skip heavy AuT encoder forward!)
  - `p_vocal >= high` -> weight `1.0`
  - `low < p_vocal < high` -> linear ramp `(p_vocal - low) / (high - low)`

Designed with injectable `vad_fn` and `encoder_fn` seams so unit tests run deterministically on CPU.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import glob
import inspect
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np
from scipy import signal as sp_signal

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.v4.rms_norm import DEFAULT_RMS_TARGET_DBFS, rms_normalize_tanh

DEFAULT_AUT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_TEACHER_DIM = 2048
QWEN3_ASR_17B_AUDIO_OUTPUT_DIM = 2048
DEFAULT_P_VOCAL_LOW = 0.20
DEFAULT_P_VOCAL_HIGH = 0.70
AUT_TARGET_SR = 16000
LAKE_AUDIO_SR = 24000


def infer_aut_encoder_output_dim(enc: Any) -> int | None:
    """Inspect a loaded AuT audio encoder's config/projection to detect its true output dim.

    Catches the `#852` schema discrepancy where `Qwen/Qwen3-ASR-1.7B` `audio_config.output_dim=2048`
    (with internal `d_model=1024`) while legacy `EncoderV3Config.teacher_vocal_lyric_dim=1280`.
    """
    cfg = getattr(enc, "config", None)
    if cfg is not None:
        audio_cfg = getattr(cfg, "audio_config", None)
        for src in (cfg, audio_cfg):
            if src is None:
                continue
            for attr in ("output_dim", "proj_dim", "d_model", "hidden_size"):
                val = getattr(src, attr, None)
                if isinstance(val, int) and val > 0:
                    return int(val)
    for proj_name in ("proj2", "proj_out", "output_proj"):
        proj = getattr(enc, proj_name, None)
        out_f = getattr(proj, "out_features", None)
        if isinstance(out_f, int) and out_f > 0:
            return int(out_f)
    return None


def validate_aut_teacher_dim(
    *,
    requested_dim: int,
    inferred_dim: int | None,
    model_id: str = DEFAULT_AUT_MODEL_ID,
) -> int:
    """Resolve or fail-closed verify `--teacher-dim` against an encoder's inferred `output_dim`.

    - If `requested_dim == 0` (auto-detect) and `inferred_dim` is known, returns `inferred_dim`.
    - If both are positive and unequal, fails closed BEFORE allocating memmaps or streaming audio.
    """
    req = int(requested_dim)
    if req < 0:
        raise ValueError(f"FAIL-CLOSED: --teacher-dim must be >= 0 (0=auto), got {req}")
    if req == 0:
        if inferred_dim is None or int(inferred_dim) <= 0:
            raise RuntimeError(
                f"FAIL-CLOSED: --teacher-dim 0 requested auto-detect for {model_id!r}, "
                "but encoder did not expose output_dim/d_model/hidden_size."
            )
        return int(inferred_dim)
    if inferred_dim is not None and int(inferred_dim) > 0 and int(inferred_dim) != req:
        raise RuntimeError(
            f"FAIL-CLOSED: AuT encoder ({model_id}) reports output_dim={int(inferred_dim)}, "
            f"which mismatches --teacher-dim {req}! Pass --teacher-dim {int(inferred_dim)} "
            "(or --teacher-dim 0 to auto-resolve) and align EncoderV3Config.teacher_vocal_lyric_dim."
        )
    return req


def resample_to_16k_mono(
    wav: np.ndarray,
    *,
    src_sr: int = LAKE_AUDIO_SR,
    target_sr: int = AUT_TARGET_SR,
) -> np.ndarray:
    """Convert `(T,)` or `(C, T)` waveform at `src_sr` to finite float32 mono at `target_sr` (16 kHz for Qwen3-AuT)."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("FAIL-CLOSED: empty waveform passed to resample_to_16k_mono")
    if not np.isfinite(arr).all():
        raise RuntimeError("FAIL-CLOSED: non-finite samples before 24k->16k resampling")
    if arr.ndim == 2:
        mono = arr.mean(axis=0, dtype=np.float32)
    elif arr.ndim == 1:
        mono = arr
    else:
        raise ValueError(f"FAIL-CLOSED: expected 1D or 2D waveform, got shape={arr.shape}")
    if int(src_sr) <= 0 or int(target_sr) <= 0:
        raise ValueError(f"FAIL-CLOSED: invalid sample rates src_sr={src_sr}, target_sr={target_sr}")
    if int(src_sr) == int(target_sr):
        return np.ascontiguousarray(mono, dtype=np.float32)
    g = math.gcd(int(target_sr), int(src_sr))
    up = int(target_sr) // g
    down = int(src_sr) // g
    out = sp_signal.resample_poly(mono, up=up, down=down).astype(np.float32, copy=False)
    if not np.isfinite(out).all():
        raise RuntimeError("FAIL-CLOSED: non-finite samples after 24k->16k resampling")
    return np.ascontiguousarray(out, dtype=np.float32)


def estimate_vocal_presence(wav: np.ndarray, *, sr: int = LAKE_AUDIO_SR) -> float:
    """Deterministic spectral + syllabic-modulation vocal-presence scorer returning `p_vocal in [0.0, 1.0]`.

    Distinguishes human vocals (center-panned 300-3400 Hz harmonic formants with 2-8 Hz syllabic
    envelope modulation) from silence, sub-bass, broadband noise, and unmodulated instrumental drones.
    Fails closed on non-finite audio.
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    if not np.isfinite(arr).all():
        raise RuntimeError("FAIL-CLOSED: non-finite samples passed to estimate_vocal_presence")

    if arr.ndim == 2 and arr.shape[0] >= 2:
        mid = 0.5 * (arr[0] + arr[1])
        side = 0.5 * (arr[0] - arr[1])
        mono = mid
        mid_e = float(np.mean(mid * mid))
        side_e = float(np.mean(side * side))
        center_ratio = mid_e / max(mid_e + side_e, 1e-12)
    elif arr.ndim == 2:
        mono = arr[0]
        center_ratio = 0.75
    else:
        mono = arr
        center_ratio = 0.75

    rms = float(np.sqrt(np.mean(mono * mono)))
    if rms < 1e-4 or mono.shape[0] < max(256, int(sr * 0.1)):
        return 0.0

    nperseg = min(1024, mono.shape[0])
    noverlap = nperseg // 2
    freqs, _times, zxx = sp_signal.stft(mono, fs=float(sr), nperseg=nperseg, noverlap=noverlap)
    power = (zxx.real * zxx.real + zxx.imag * zxx.imag).astype(np.float64)
    total_e = float(power.sum())
    if total_e <= 1e-12:
        return 0.0

    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    if not np.any(vocal_mask):
        return 0.0
    vocal_pow = power[vocal_mask]
    band_ratio = float(vocal_pow.sum() / total_e)

    # Harmonicity (inverse spectral flatness) inside vocal band: vocals are harmonic, noise/hats are flat
    eps = 1e-12
    gmean = np.exp(np.mean(np.log(vocal_pow + eps), axis=0))
    amean = np.mean(vocal_pow + eps, axis=0)
    flatness = float(np.mean(gmean / np.maximum(amean, eps)))
    tonality = float(np.clip(1.0 - flatness, 0.0, 1.0))

    # Syllabic amplitude modulation (2..8 Hz) on vocal-band envelope
    env = np.sqrt(np.maximum(np.sum(vocal_pow, axis=0), 0.0))
    frame_rate = float(sr) / max(1, nperseg - noverlap)
    if env.size >= 8 and float(env.mean()) > 1e-8:
        env_ac = env - float(env.mean())
        env_spec = np.abs(np.fft.rfft(env_ac)) ** 2
        mod_freqs = np.fft.rfftfreq(env_ac.size, d=1.0 / frame_rate)
        syll_mask = (mod_freqs >= 2.0) & (mod_freqs <= 8.0)
        dc_e = float(env.size) * float(env.mean() ** 2)
        mod_ratio = float(env_spec[syll_mask].sum() / max(float(env_spec.sum()) + 0.15 * dc_e, 1e-12))
        mod_score = float(np.clip(mod_ratio * 2.2, 0.0, 1.0))
    else:
        mod_score = 0.0

    # Combine physical cues: vocal band presence * tonality * syllabic modulation + gentle center bonus
    raw_score = band_ratio * tonality * (0.20 + 0.80 * mod_score) * (0.75 + 0.35 * center_ratio)
    p_vocal = float(np.clip(raw_score * 1.15, 0.0, 1.0))
    if not math.isfinite(p_vocal):
        raise RuntimeError("FAIL-CLOSED: non-finite vocal presence score")
    return p_vocal


def compute_continuous_vocal_gate(
    p_vocal: np.ndarray | float,
    *,
    low: float = DEFAULT_P_VOCAL_LOW,
    high: float = DEFAULT_P_VOCAL_HIGH,
) -> np.ndarray:
    """Map vocal probability `p_vocal in [0, 1]` to smooth continuous gate weight in `[0, 1]`.

    Fails closed on NaN/Inf or invalid bounds (`low < 0`, `high > 1`, `high <= low`).
    """
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(f"FAIL-CLOSED: invalid vocal gate thresholds low={low}, high={high} (need 0 <= low < high <= 1)")
    arr = np.asarray(p_vocal, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("FAIL-CLOSED: non-finite p_vocal values encountered")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("FAIL-CLOSED: p_vocal values must lie in [0.0, 1.0]")
    w = (arr - float(low)) / float(high - low)
    return np.clip(w, 0.0, 1.0).astype(np.float32)


def safe_cast_fp16(arr: np.ndarray, *, label: str) -> np.ndarray:
    """Cast array to fp16 and verify finiteness AFTER the fp16 cast (fail closed on overflow)."""
    src = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(src).all():
        raise RuntimeError(f"FAIL-CLOSED: non-finite fp32 values in {label} before fp16 cast")
    out = src.astype(np.float16)
    if not np.isfinite(out).all():
        bad = int((~np.isfinite(out)).sum())
        raise RuntimeError(f"FAIL-CLOSED: fp16 overflow produced {bad} non-finite values in {label}")
    return out


def extract_aut_vocal_teachers(
    audio_items: Iterable[tuple[int, np.ndarray]],
    *,
    n_items: int,
    out_dir: Path,
    vad_fn: Callable[[np.ndarray], float],
    encoder_fn: Callable[[list[np.ndarray]], np.ndarray],
    teacher_dim: int = DEFAULT_TEACHER_DIM,
    p_vocal_low: float = DEFAULT_P_VOCAL_LOW,
    p_vocal_high: float = DEFAULT_P_VOCAL_HIGH,
    batch_size: int = 16,
    model_id: str = DEFAULT_AUT_MODEL_ID,
    item_stems: list[str] | None = None,
    rms_norm_dbfs: float | None = None,
    resume_state_path: Path | None = None,
) -> dict[str, Any]:
    """Run vocal-gated AuT extraction in bounded batches and write static-shape memmaps.

    #1020 4.4.1 streaming append/resume: when `resume_state_path` is given and both the state
    file and the memmaps already exist, reopen `r+` without zeroing and skip item ids recorded in
    the state (idempotent resume across per-tar slices). Geometry mismatches fail closed.
    """
    t0 = time.monotonic()
    if n_items <= 0:
        raise ValueError(f"n_items must be > 0, got {n_items}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    inferred_dim = getattr(encoder_fn, "inferred_output_dim", None)
    teacher_dim = validate_aut_teacher_dim(
        requested_dim=int(teacher_dim),
        inferred_dim=inferred_dim if isinstance(inferred_dim, int) else None,
        model_id=model_id,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "vocal_teacher_emb.npy"
    msk_path = out_dir / "vocal_teacher_mask.npy"
    wgt_path = out_dir / "vocal_teacher_weight.npy"

    append_mode = False
    prev_seen: set[int] = set()
    if resume_state_path is not None and Path(resume_state_path).is_file() and emb_path.is_file():
        st = np.load(Path(resume_state_path))
        if int(st["n_items"]) != int(n_items) or int(st["teacher_dim"]) != int(teacher_dim):
            raise RuntimeError(
                f"FAIL-CLOSED: AuT resume state geometry mismatch: state n_items={int(st['n_items'])} "
                f"teacher_dim={int(st['teacher_dim'])} vs requested n_items={int(n_items)} "
                f"teacher_dim={int(teacher_dim)}"
            )
        prev_seen = set(int(x) for x in np.asarray(st["seen_ids"], dtype=np.int64).tolist())
        append_mode = True

    mm_mode = "r+" if append_mode else "w+"
    emb_mm = np.lib.format.open_memmap(emb_path, mode=mm_mode, dtype=np.float16, shape=(n_items, teacher_dim))
    msk_mm = np.lib.format.open_memmap(msk_path, mode=mm_mode, dtype=bool, shape=(n_items,))
    wgt_mm = np.lib.format.open_memmap(wgt_path, mode=mm_mode, dtype=np.float32, shape=(n_items,))
    if not append_mode:
        emb_mm[:] = 0
        msk_mm[:] = False
        wgt_mm[:] = 0.0

    pending_ids: list[int] = []
    pending_wavs: list[np.ndarray] = []
    pending_weights: list[float] = []
    n_gated_skip = 0
    n_extracted = 0

    def _flush() -> None:
        nonlocal n_extracted
        if not pending_ids:
            return
        raw_emb = np.asarray(encoder_fn(pending_wavs), dtype=np.float32)
        if raw_emb.shape != (len(pending_ids), teacher_dim):
            raise RuntimeError(
                f"FAIL-CLOSED: AuT encoder returned shape {raw_emb.shape}, expected {(len(pending_ids), teacher_dim)}"
            )
        # Unit-normalize before fp16 cast to preserve cosine distillation direction & avoid fp16 overflow
        norms = np.linalg.norm(raw_emb, axis=-1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms <= 1e-8):
            raise RuntimeError("FAIL-CLOSED: degenerate/zero-norm AuT teacher embedding detected")
        normed = raw_emb / norms
        emb_f16 = safe_cast_fp16(normed, label="vocal_teacher_emb")
        for j, iid in enumerate(pending_ids):
            emb_mm[iid] = emb_f16[j]
            wgt_mm[iid] = pending_weights[j]
            msk_mm[iid] = True
            n_extracted += 1
        pending_ids.clear()
        pending_wavs.clear()
        pending_weights.clear()

    seen_ids: set[int] = set()
    n_resumed_skip = 0
    # P0-3 guard: apply rms_normalize_tanh strictly ONCE (never both here AND inside encoder_fn).
    enc_handles_rms = bool(getattr(encoder_fn, "handles_rms_norm", False))
    apply_loop_rms = (rms_norm_dbfs is not None) and (not enc_handles_rms)
    for iid, wav in audio_items:
        idx = int(iid)
        if not (0 <= idx < n_items):
            raise ValueError(f"FAIL-CLOSED: item id {idx} out of range [0, {n_items})")
        if idx in seen_ids:
            raise ValueError(f"FAIL-CLOSED: duplicate item id {idx}")
        if idx in prev_seen:
            # already extracted by an earlier streaming slice: idempotent skip
            seen_ids.add(idx)
            n_resumed_skip += 1
            continue
        seen_ids.add(idx)

        wav_f = np.asarray(wav, dtype=np.float32)
        if not np.isfinite(wav_f).all():
            raise RuntimeError(f"FAIL-CLOSED: non-finite audio waveform for item id {idx}")

        p_voc = float(vad_fn(wav_f))
        gate_w = float(compute_continuous_vocal_gate(p_voc, low=p_vocal_low, high=p_vocal_high))
        if gate_w <= 0.0:
            wgt_mm[idx] = 0.0
            msk_mm[idx] = False
            n_gated_skip += 1
            continue

        pending_ids.append(idx)
        wav_for_enc = (
            rms_normalize_tanh(wav_f, target_dbfs=float(rms_norm_dbfs))
            if apply_loop_rms
            else wav_f
        )
        pending_wavs.append(wav_for_enc)
        pending_weights.append(gate_w)
        if len(pending_ids) >= batch_size:
            _flush()

    _flush()
    for mm in (emb_mm, msk_mm, wgt_mm):
        mm.flush()

    # Final readback finiteness check on stored fp16 arrays
    if not np.isfinite(emb_mm[:]).all():
        raise RuntimeError("FAIL-CLOSED: non-finite value detected in stored vocal_teacher_emb.npy")
    if not np.isfinite(wgt_mm[:]).all():
        raise RuntimeError("FAIL-CLOSED: non-finite value detected in stored vocal_teacher_weight.npy")

    active_w = np.asarray(wgt_mm[msk_mm[:]], dtype=np.float32)
    eff_rms_dbfs = (
        float(rms_norm_dbfs)
        if rms_norm_dbfs is not None
        else (
            float(getattr(encoder_fn, "rms_norm_dbfs"))
            if getattr(encoder_fn, "rms_norm_dbfs", None) is not None
            else None
        )
    )
    # #1020 4.4.1: persist resume state (UNION of previous + this slice's seen ids), atomically.
    all_seen = seen_ids | prev_seen
    if resume_state_path is not None:
        p = Path(resume_state_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.parent / (p.name + ".tmp.npz")
        np.savez(
            tmp,
            seen_ids=np.asarray(sorted(all_seen), dtype=np.int64),
            n_items=np.int64(n_items),
            teacher_dim=np.int64(teacher_dim),
        )
        tmp.replace(p)

    summary = {
        "status": "completed",
        "model_id": model_id,
        "teacher_dim": int(teacher_dim),
        "n_items": int(n_items),
        "n_seen": len(all_seen),
        "n_extracted": int(n_extracted),
        "n_gated_skip": int(n_gated_skip),
        "append_mode": bool(append_mode),
        "n_resumed_skip": int(n_resumed_skip),
        "p_vocal_low": float(p_vocal_low),
        "p_vocal_high": float(p_vocal_high),
        "rms_norm_dbfs": eff_rms_dbfs,
        "active_weight_mean": float(active_w.mean()) if active_w.size else 0.0,
        "active_weight_min": float(active_w.min()) if active_w.size else 0.0,
        "active_weight_max": float(active_w.max()) if active_w.size else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    (out_dir / "aut_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if item_stems is not None:
        (out_dir / "item_stems.json").write_text(
            json.dumps({"n_items": int(n_items), "stems": list(item_stems)}, indent=2),
            encoding="utf-8",
        )
    return summary


def _resolve_tar_path(tar_ref: str, local_tar_root: Path | None) -> Path:
    p = Path(tar_ref)
    if p.is_file():
        return p
    if local_tar_root is not None:
        cand = local_tar_root / tar_ref
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"FAIL-CLOSED: tar archive {tar_ref!r} not found locally (local_tar_root={local_tar_root})"
    )


def load_lake_manifest_for_aut(
    lake_manifest_path: Path,
    *,
    max_items: int = 0,
    require_zero_overlap_verified: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load and validate a `build_700k_lake_manifest.py` manifest for AuT streaming."""
    doc = json.loads(lake_manifest_path.read_text(encoding="utf-8"))
    report = doc.get("report") or {}
    zoov = report.get("zero_overlap_verified")
    if zoov is False or (require_zero_overlap_verified and zoov is not True):
        # G1 fail-closed: explicit False always rejects; with require_zero_overlap_verified a
        # MISSING key also rejects (legacy check only rejected explicit False).
        raise RuntimeError(
            f"FAIL-CLOSED: lake manifest {lake_manifest_path} reports zero_overlap_verified={zoov!r}"
        )
    tracks = list(doc.get("tracks") or [])
    if not tracks:
        raise RuntimeError(f"FAIL-CLOSED: lake manifest {lake_manifest_path} contains 0 tracks")
    if max_items > 0:
        tracks = tracks[: int(max_items)]
    stems = [str(t["stem"]) for t in tracks]
    return tracks, stems


def iter_lake_tar_audio(
    tracks: list[dict[str, Any]],
    *,
    local_tar_root: Path | None = None,
    max_decode_s: float | None = 60.0,
    slot_offset: int = 0,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream decoded 24 kHz stereo waveforms from tar archives referenced by `tracks`.

    #1020 4.4.1: `slot_offset` shifts yielded item ids to global store slots (streaming slices).
    """
    from extract_731_v3_stores_v6e1 import decode_stereo_24k

    by_tar: dict[str, list[tuple[int, str, str]]] = {}
    for idx, trk in enumerate(tracks):
        tref = str(trk.get("tar_path") or "").strip()
        if not tref:
            raise ValueError(f"FAIL-CLOSED: track slot {idx} ({trk.get('stem')}) missing tar_path")
        by_tar.setdefault(tref, []).append(
            (idx, str(trk.get("archive_member") or ""), str(trk.get("stem") or ""))
        )

    for tref, members in by_tar.items():
        tar_p = _resolve_tar_path(tref, local_tar_root)
        by_member = {m: idx for idx, m, _s in members if m}
        by_stem = {s: idx for idx, _m, s in members if s}
        with tarfile.open(tar_p, "r") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                idx = by_member.get(mem.name)
                if idx is None:
                    idx = by_stem.get(Path(mem.name).stem)
                if idx is None:
                    continue
                fh = tf.extractfile(mem)
                if fh is None:
                    continue
                raw_bytes = fh.read()
                wav = decode_stereo_24k(raw_bytes, max_s=max_decode_s)
                yield idx + int(slot_offset), wav


def _resolve_qwen3_audio_tower(model: Any) -> Any:
    """Resolve the AuT audio encoder across Qwen3ASRForConditionalGeneration and AutoModel layouts."""
    inner_model = getattr(model, "model", None)
    if inner_model is not None:
        at = getattr(inner_model, "audio_tower", None)
        if at is not None:
            return at
    at = getattr(model, "audio_tower", None)
    if at is not None:
        return at
    thinker = getattr(model, "thinker", None)
    if thinker is not None:
        at = getattr(thinker, "audio_tower", None)
        if at is not None:
            return at
    enc = getattr(model, "encoder", None)
    if enc is not None:
        return enc
    return model


def _load_thinker_audio_tower_weights_from_dir(enc: Any, snap_dir: str | Path) -> int:
    """Load and verify `thinker.audio_tower.*` safetensors weights into `enc` (matches wave2b_remote_worker.py).

    Returns the number of loaded `thinker.audio_tower.*` tensors (0 if no such prefix exists in `snap_dir`).
    Fails closed if `thinker.audio_tower.*` keys exist in the snapshot yet leave any `enc` parameter missing.
    """
    from safetensors.torch import load_file as _st_load

    sf_files = sorted(glob.glob(os.path.join(str(snap_dir), "*.safetensors")))
    if not sf_files:
        return 0
    sd_at: dict[str, Any] = {}
    prefix = "thinker.audio_tower."
    for sf_p in sf_files:
        for k_w, v_w in _st_load(sf_p).items():
            if k_w.startswith(prefix):
                sd_at[k_w[len(prefix) :]] = v_w
    if not sd_at:
        return 0
    miss_at, _ = enc.load_state_dict(sd_at, strict=False)
    if miss_at:
        raise RuntimeError(f"FAIL-CLOSED: Qwen3-ASR audio_tower missing pretrained weights: {miss_at[:5]}")
    return len(sd_at)


def _build_qwen3_aut_encoder_fn(
    model_id: str,
    device: str,
    *,
    src_sr: int = LAKE_AUDIO_SR,
    max_decode_s: float | None = 60.0,
    static_batch_size: int = 16,
    expected_dim: int | None = None,
    rms_norm_dbfs: float | None = None,
) -> Callable[[list[np.ndarray]], np.ndarray]:
    """Load Qwen3-ASR-1.7B encoder-only hidden states (lazy import; XLA/TPU static-padded & decoder-freed)."""
    import torch
    import transformers as _tf

    from eigenrhythm.device import amp_device_type, is_tpu_or_xla_device, is_xla_device, resolve_torch_device, xla_sync

    AutoProcessor = _tf.AutoProcessor
    AutoModel = getattr(_tf, "AutoModel", None)
    Qwen3ASRCls = getattr(_tf, "Qwen3ASRForConditionalGeneration", None)

    dev = resolve_torch_device(device)
    is_accel_tpu = is_tpu_or_xla_device(dev)
    is_xla = is_xla_device(dev)
    amp_dev = amp_device_type(dev)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    # Load on CPU first, extract ONLY audio_tower (~0.59 GiB bf16), and drop the ~1.4B text decoder (~2.6 GiB)
    # before moving to TPU/GPU HBM. Prefer Qwen3ASRForConditionalGeneration (matching wave2b_remote_worker.py).
    model: Any = None
    loaded_via_qwen3_asr = False
    if Qwen3ASRCls is not None:
        try:
            try:
                model = Qwen3ASRCls.from_pretrained(model_id, torch_dtype=torch.bfloat16)
            except TypeError:
                model = Qwen3ASRCls.from_pretrained(model_id, dtype=torch.bfloat16)
            loaded_via_qwen3_asr = True
        except (ValueError, OSError):
            model = None
    if model is None:
        if AutoModel is None:
            raise RuntimeError("FAIL-CLOSED: transformers provides neither Qwen3ASRForConditionalGeneration nor AutoModel")
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)

    enc = _resolve_qwen3_audio_tower(model)
    # Verify / reload thinker.audio_tower.* pretrained safetensors weights when loading real Qwen3-ASR checkpoints
    if loaded_via_qwen3_asr and any(True for _ in enc.parameters()):
        snap_dir: str | Path | None = Path(model_id) if Path(model_id).is_dir() else None
        if snap_dir is None:
            try:
                from huggingface_hub import snapshot_download as _snap_dl

                snap_dir = _snap_dl(model_id, allow_patterns=["*.safetensors"])
            except Exception:
                snap_dir = None
        if snap_dir is not None:
            _load_thinker_audio_tower_weights_from_dir(enc, snap_dir)

    inferred_dim = infer_aut_encoder_output_dim(enc)
    if inferred_dim is None:
        inferred_dim = infer_aut_encoder_output_dim(model)
    resolved_expected_dim: int | None = None
    if expected_dim is not None:
        resolved_expected_dim = validate_aut_teacher_dim(
            requested_dim=int(expected_dim),
            inferred_dim=inferred_dim,
            model_id=model_id,
        )
    enc = enc.to(dev).eval()
    if enc is not model:
        del model

    enc_dtype: torch.dtype | None = next((p.dtype for p in enc.parameters() if p.is_floating_point()), None)
    enc_sig = inspect.signature(enc.forward)
    enc_param_names = set(enc_sig.parameters.keys())
    enc_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in enc_sig.parameters.values())
    accepts_input_features_mask = "input_features_mask" in enc_param_names
    accepts_attention_mask = ("attention_mask" in enc_param_names) or enc_has_varkw
    fe = getattr(processor, "feature_extractor", None)

    max_len_samples = int(round(float(max_decode_s or 60.0) * AUT_TARGET_SR))

    def _encode(wavs: list[np.ndarray]) -> np.ndarray:
        n_real = len(wavs)
        mono_16k = [resample_to_16k_mono(w, src_sr=src_sr, target_sr=AUT_TARGET_SR) for w in wavs]
        if rms_norm_dbfs is not None:
            mono_16k = [rms_normalize_tanh(w, target_dbfs=float(rms_norm_dbfs)) for w in mono_16k]
        orig_lens = [int(w.shape[0]) for w in mono_16k]
        if is_accel_tpu:
            # Static-shape padding on TPU/XLA: prevents per-batch XLA HLO recompiles!
            pad_b = max(0, int(static_batch_size) - n_real)
            if pad_b > 0:
                mono_16k.extend([np.zeros((AUT_TARGET_SR,), dtype=np.float32) for _ in range(pad_b)])
                orig_lens.extend([AUT_TARGET_SR] * pad_b)
            if callable(fe):
                inputs = dict(
                    fe(
                        mono_16k,
                        sampling_rate=AUT_TARGET_SR,
                        return_tensors="pt",
                        return_attention_mask=True,
                        padding="max_length",
                        max_length=max_len_samples,
                        truncation=True,
                    )
                )
            else:
                inputs = dict(
                    processor(
                        audio=mono_16k,
                        sampling_rate=AUT_TARGET_SR,
                        return_tensors="pt",
                        padding="max_length",
                        max_length=max_len_samples,
                        truncation=True,
                    )
                )
        else:
            if callable(fe):
                inputs = dict(
                    fe(
                        mono_16k,
                        sampling_rate=AUT_TARGET_SR,
                        return_tensors="pt",
                        return_attention_mask=True,
                        padding=True,
                        truncation=True,
                    )
                )
            else:
                inputs = dict(processor(audio=mono_16k, sampling_rate=AUT_TARGET_SR, return_tensors="pt", padding=True))

        raw_attn_mask = inputs.get("input_features_mask")
        if raw_attn_mask is None:
            raw_attn_mask = inputs.get("attention_mask")

        # Align attention mask keyword with Qwen3-ASR audio_tower(input_features=..., input_features_mask=...)
        if "attention_mask" in inputs and "input_features_mask" not in inputs:
            if accepts_input_features_mask:
                inputs["input_features_mask"] = inputs.pop("attention_mask")
            elif not accepts_attention_mask:
                inputs.pop("attention_mask")

        # Cast floating-point inputs to match audio_tower weight dtype (e.g. bfloat16) to prevent Float/BFloat16 crash
        cast_inputs: dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if enc_dtype is not None and v.is_floating_point():
                    cast_inputs[k] = v.to(device=dev, dtype=enc_dtype)
                else:
                    cast_inputs[k] = v.to(device=dev)
            else:
                cast_inputs[k] = v

        amp_ctx = (
            torch.amp.autocast(device_type=amp_dev, dtype=enc_dtype)
            if (enc_dtype in (torch.bfloat16, torch.float16) and amp_dev in ("cuda", "xla", "tpu"))
            else nullcontext()
        )
        with torch.no_grad():
            with amp_ctx:
                out = enc(**cast_inputs)
            hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if hs.ndim == 2 and len(orig_lens) == 1:
                hs = hs.unsqueeze(0)
            # Masked mean pooling over valid frames on ALL devices (CPU, CUDA, and TPU/XLA)
            t_hs = int(hs.shape[1])
            if (
                isinstance(raw_attn_mask, torch.Tensor)
                and raw_attn_mask.ndim == 2
                and int(raw_attn_mask.shape[0]) == int(hs.shape[0])
                and int(raw_attn_mask.shape[1]) == t_hs
            ):
                f_mask = (raw_attn_mask.to(device=dev) > 0).to(dtype=torch.float32).unsqueeze(-1)
            else:
                if is_accel_tpu:
                    eff_max = float(max(1, max_len_samples))
                else:
                    eff_max = float(max(1, max(orig_lens)))
                    if max_decode_s is not None:
                        eff_max = min(eff_max, float(max(1, max_len_samples)))
                v_frames = torch.tensor(
                    [max(1, min(t_hs, int(round(t_hs * min(float(ln), eff_max) / eff_max)))) for ln in orig_lens],
                    device=dev,
                    dtype=torch.long,
                )
                t_idx = torch.arange(t_hs, device=dev, dtype=torch.long).unsqueeze(0)
                f_mask = (t_idx < v_frames.unsqueeze(1)).unsqueeze(-1).to(dtype=torch.float32)
            pooled = ((hs.float() * f_mask).sum(dim=1) / f_mask.sum(dim=1).clamp_min(1.0))[:n_real]
        if is_xla:
            xla_sync()
        arr = pooled.cpu().numpy()
        if resolved_expected_dim is not None and int(arr.shape[-1]) != int(resolved_expected_dim):
            raise RuntimeError(
                f"FAIL-CLOSED: AuT encoder runtime output dim={int(arr.shape[-1])} != expected_dim={int(resolved_expected_dim)}"
            )
        return arr

    _encode.inferred_output_dim = inferred_dim  # type: ignore[attr-defined]
    _encode.handles_rms_norm = rms_norm_dbfs is not None  # type: ignore[attr-defined]
    _encode.rms_norm_dbfs = float(rms_norm_dbfs) if rms_norm_dbfs is not None else None  # type: ignore[attr-defined]
    return _encode


def _build_vad_fn(backend: str, *, sr: int = LAKE_AUDIO_SR) -> Callable[[np.ndarray], float]:
    if backend == "spectral":
        return lambda w: estimate_vocal_presence(w, sr=sr)
    if backend == "silero":
        import torch

        model, _utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        model.eval()

        def _silero(wav: np.ndarray) -> float:
            mono_16k = resample_to_16k_mono(wav, src_sr=sr, target_sr=AUT_TARGET_SR)
            t = torch.from_numpy(mono_16k)
            win = 512
            probs = []
            with torch.no_grad():
                model.reset_states()
                for s0 in range(0, max(1, t.numel() - win + 1), win):
                    chunk = t[s0 : s0 + win]
                    if chunk.numel() < win:
                        chunk = torch.nn.functional.pad(chunk, (0, win - chunk.numel()))
                    probs.append(float(model(chunk, AUT_TARGET_SR).item()))
            return float(np.clip(np.mean(probs) if probs else 0.0, 0.0, 1.0))

        return _silero
    raise ValueError(f"FAIL-CLOSED: unsupported --vad-backend {backend!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-1 vocal-gated Qwen3-ASR-1.7B AuT teacher extractor.")
    p.add_argument("--lake-manifest", type=Path, default=None, help="JSON manifest from build_700k_lake_manifest.py.")
    p.add_argument("--local-tar-root", type=Path, default=None, help="Optional root dir for resolving relative tar paths.")
    p.add_argument("--model-id", type=str, default=DEFAULT_AUT_MODEL_ID)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-items", type=int, default=0, help="Override total item slots (0 = len(lake tracks)).")
    p.add_argument("--slot-offset", type=int, default=0, help="#1020 4.4.1: global slot offset of this manifest slice (streaming append).")
    p.add_argument("--resume-state", type=str, default="", help="#1020 4.4.1: resume-state npz path; enables append/resume mode.")
    p.add_argument(
        "--require-zero-overlap-verified",
        action="store_true",
        help="G1 fail-closed: reject manifests whose zero_overlap_verified key is missing (not just explicit False).",
    )
    p.add_argument("--max-items", type=int, default=0, help="Optional cap on lake tracks to process (0 = all).")
    p.add_argument("--max-decode-s", type=float, default=60.0, help="Max seconds decoded per track (0 = full).")
    p.add_argument("--src-sr", type=int, default=LAKE_AUDIO_SR)
    p.add_argument("--vad-backend", choices=("spectral", "silero"), default="spectral")
    p.add_argument(
        "--teacher-dim",
        type=int,
        default=DEFAULT_TEACHER_DIM,
        help="Expected AuT output dim (pass 0 to auto-detect from model config; Qwen3-ASR-1.7B output_dim=2048).",
    )
    p.add_argument(
        "--rms-norm-dbfs",
        type=float,
        default=None,
        help=f"Optional single-pass tanh-soft-limited RMS target in dBFS (e.g. {DEFAULT_RMS_TARGET_DBFS}) before AuT encoding.",
    )
    p.add_argument("--p-vocal-low", type=float, default=DEFAULT_P_VOCAL_LOW)
    p.add_argument("--p-vocal-high", type=float, default=DEFAULT_P_VOCAL_HIGH)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--dry-run", action="store_true", help="Print config and exit without loading model.")
    return p.parse_args(argv)


def run_cli(
    args: argparse.Namespace,
    *,
    vad_fn: Callable[[np.ndarray], float] | None = None,
    encoder_fn: Callable[[list[np.ndarray]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Execute Stage-1 AuT extraction from `--lake-manifest` (fail-closed if no input manifest)."""
    if args.lake_manifest is None:
        raise SystemExit(
            "FAIL-CLOSED: --lake-manifest is required (no synthetic audio fallback allowed)."
        )
    if not Path(args.lake_manifest).is_file():
        raise SystemExit(f"FAIL-CLOSED: --lake-manifest not found: {args.lake_manifest}")

    tracks, stems = load_lake_manifest_for_aut(
        Path(args.lake_manifest),
        max_items=int(args.max_items),
        require_zero_overlap_verified=bool(getattr(args, "require_zero_overlap_verified", False)),
    )
    slot_offset = max(0, int(getattr(args, "slot_offset", 0) or 0))
    resume_state_raw = str(getattr(args, "resume_state", "") or "").strip()
    resume_state_path = Path(resume_state_raw) if resume_state_raw else None
    n_items = int(args.n_items) if int(args.n_items) > 0 else (slot_offset + len(tracks))
    if n_items < slot_offset + len(tracks):
        raise SystemExit(
            f"FAIL-CLOSED: --n-items ({n_items}) < slot_offset ({slot_offset}) + len(tracks) ({len(tracks)})"
        )

    max_decode_s = float(args.max_decode_s) if float(args.max_decode_s) > 0.0 else None
    eff_vad = vad_fn if vad_fn is not None else _build_vad_fn(args.vad_backend, sr=int(args.src_sr))
    stream = iter_lake_tar_audio(
        tracks,
        local_tar_root=Path(args.local_tar_root) if args.local_tar_root is not None else None,
        max_decode_s=max_decode_s,
        slot_offset=slot_offset,
    )
    if encoder_fn is None:
        # Single-pass RMS normalization happens strictly inside _encode on 16 kHz mono right before processor().
        eff_enc = _build_qwen3_aut_encoder_fn(
            args.model_id,
            args.device,
            src_sr=int(args.src_sr),
            max_decode_s=max_decode_s,
            static_batch_size=int(args.batch_size),
            expected_dim=int(args.teacher_dim),
            rms_norm_dbfs=args.rms_norm_dbfs,
        )
        return extract_aut_vocal_teachers(
            stream,
            n_items=n_items,
            out_dir=Path(args.out_dir),
            vad_fn=eff_vad,
            encoder_fn=eff_enc,
            teacher_dim=int(args.teacher_dim),
            p_vocal_low=float(args.p_vocal_low),
            p_vocal_high=float(args.p_vocal_high),
            batch_size=int(args.batch_size),
            model_id=str(args.model_id),
            item_stems=stems,
            resume_state_path=resume_state_path,
        )

    return extract_aut_vocal_teachers(
        stream,
        n_items=n_items,
        out_dir=Path(args.out_dir),
        vad_fn=eff_vad,
        encoder_fn=encoder_fn,
        teacher_dim=int(args.teacher_dim),
        p_vocal_low=float(args.p_vocal_low),
        p_vocal_high=float(args.p_vocal_high),
        batch_size=int(args.batch_size),
        model_id=str(args.model_id),
        item_stems=stems,
        rms_norm_dbfs=args.rms_norm_dbfs,
        resume_state_path=resume_state_path,
    )


def main(
    argv: list[str] | None = None,
    *,
    vad_fn: Callable[[np.ndarray], float] | None = None,
    encoder_fn: Callable[[list[np.ndarray]], np.ndarray] | None = None,
) -> int:
    args = parse_args(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run",
                    "lake_manifest": str(args.lake_manifest) if args.lake_manifest else None,
                    "local_tar_root": str(args.local_tar_root) if args.local_tar_root else None,
                    "model_id": args.model_id,
                    "vad_backend": args.vad_backend,
                    "src_sr": args.src_sr,
                    "target_sr": AUT_TARGET_SR,
                    "teacher_dim": args.teacher_dim,
                    "rms_norm_dbfs": args.rms_norm_dbfs,
                    "p_vocal_low": args.p_vocal_low,
                    "p_vocal_high": args.p_vocal_high,
                    "device": args.device,
                    "out_dir": str(args.out_dir),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    summary = run_cli(args, vad_fn=vad_fn, encoder_fn=encoder_fn)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
