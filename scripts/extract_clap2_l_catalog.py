#!/usr/bin/env python3
"""Standalone Colab-ready extractor for `laion/clap2-large-audioxl-s1B` 960-d text-aligned embeddings (`#626`).

Extracts ONLY the final 960-d L2-normalized text-aligned audio embedding (`model.encode_audio(..., normalize=True)`)
matching `src/eigenrhythm/bench/extract_teachers_p6f_probes.py` and `src/eigenrhythm/bench/underground_1k/extract_colab.py`
preprocessing (`32 kHz` mono, `-16 dBFS` RMS norm + `C1` tanh soft-clip `knee=0.85`, `open_clip` `clap_preproc`)
and Wave-3+4 3-chunk offsets via `eigenrhythm.audio.chunks.choose_sections` (`0.0s / 7.5s / 15.0s` on 30s previews).

Features & Hard Gates:
  1. **Zero-leakage manifest alignment:** validates every track against eval blocklist(s) via
     `scripts.w3_teacher_worker.assert_zero_eval_overlap` before extracting a single batch.
  2. **Mandatory 1-batch ms/track pre-launch MFU/throughput gate:** warms up & times 1 real padded
     batch on the target device, verifying shape `(B, 960)`, finite unit-norm outputs, and `ms_per_track`
     <= `--max-ms-per-track` before running the catalog loop.
  3. **Compact FP16 sidecar shards (`clap2_l_shard_XXXX.npz` + `.json`)**: aligned by exact
     `(track_key, chunk_idx)` + `stems` + `offset_s` + `valid_clap2_l` for direct fail-closed loading
     via `Wave3TeacherShardIndex(..., clap2_l_sidecar_dirs=...)`.
  4. **Incremental HF upload + deterministic resume**: skips verified completed shards locally or on
     HF (`hisamiii/eigenrhythm-cache/<hf_prefix>`) and uploads each shard atomically on completion.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigenrhythm.audio.chunks import choose_sections
from scripts.w3_teacher_worker import ZeroLeakageViolationError, assert_zero_eval_overlap

log = logging.getLogger("extract_clap2_l_catalog")

CLAP2_MODEL_ID = "laion/clap2-large-audioxl-s1B"
CLAP2_L_DIM = 960
CLAP2_SAMPLE_RATE = 32_000
TARGET_RMS_DB = -16.0
TARGET_RMS = 10.0 ** (TARGET_RMS_DB / 20.0)
SOFT_CLIP_KNEE = 0.85
# Approximate forward FLOPs per 15s chunk for CLAP2-Large AudioXL-s1B (~280 GFLOPs)
CLAP2_L_APPROX_GFLOPS_PER_CHUNK = 280.0


class ThroughputGateError(RuntimeError):
    """Raised when the mandatory 1-batch pre-launch throughput/health gate fails."""


@dataclass
class Clap2LCatalogConfig:
    manifest_paths: tuple[str, ...]
    audio_roots: tuple[str, ...]
    out_dir: str
    blocklist_paths: tuple[str, ...] = ()
    chunk_s: float = 15.0
    chunk_indices: tuple[int, ...] = (0, 1, 2)
    batch_size: int = 32
    shard_size: int = 4096
    num_decode_workers: int = 4
    device: str = "auto"
    amp_dtype: str = "bf16"
    max_ms_per_track: float = 250.0
    min_mfu_pct: float = 0.0
    peak_tflops: float | None = None
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_prefix: str = "wave34_clap2_l_sidecar"
    push_to_hf: bool = False
    resume: bool = True
    seed: int = 7

    def __post_init__(self) -> None:
        if float(self.chunk_s) <= 0.0:
            raise ValueError(f"chunk_s must be > 0, got {self.chunk_s}")
        if not self.chunk_indices or any(int(c) not in (0, 1, 2) for c in self.chunk_indices):
            raise ValueError(f"chunk_indices must be non-empty subset of (0, 1, 2), got {self.chunk_indices}")
        if len(set(int(c) for c in self.chunk_indices)) != len(self.chunk_indices):
            raise ValueError(f"chunk_indices must be unique, got {self.chunk_indices}")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if int(self.shard_size) < 1:
            raise ValueError(f"shard_size must be >= 1, got {self.shard_size}")
        if float(self.max_ms_per_track) <= 0.0 or not math.isfinite(float(self.max_ms_per_track)):
            raise ValueError(f"max_ms_per_track must be finite and > 0, got {self.max_ms_per_track}")


def _soft_clip_np(y: np.ndarray, knee: float = SOFT_CLIP_KNEE) -> np.ndarray:
    """Smooth C1 tanh soft-clipper above `knee` matching `extract_teachers_p6f_probes.py`."""
    k = float(knee)
    headroom = max(1.0 - k, 1e-4)
    ay = np.abs(y)
    clipped = np.sign(y) * (k + headroom * np.tanh((ay - k) / headroom))
    return np.where(ay > k, clipped, y).astype(np.float32)


def rms_normalize_32k(
    mono: np.ndarray,
    *,
    target_rms: float = TARGET_RMS,
    knee: float = SOFT_CLIP_KNEE,
) -> tuple[np.ndarray, bool]:
    """Apply exact `-16 dBFS` RMS norm (`gain in [0.05, 20.0]`) + C1 tanh soft-clip; returns `(wav, non_silent)`."""
    y = np.asarray(mono, dtype=np.float32)
    if y.size == 0 or not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms <= 1e-5:
        return y.astype(np.float32), False
    gain = float(np.clip(float(target_rms) / rms, 0.05, 20.0))
    return _soft_clip_np(y * gain, knee=knee), True


def compute_wave_3chunk_offsets(
    mono_32k: np.ndarray,
    *,
    sr: int = CLAP2_SAMPLE_RATE,
    chunk_s: float = 15.0,
) -> list[float]:
    """Compute exact 3-chunk start offsets via `eigenrhythm.audio.chunks.choose_sections`.

    For 30.0s previews with `chunk_s=15.0`, returns `[0.0, 7.5, 15.0]` (early / center / late).
    For 30.0s previews with `chunk_s=10.0`, returns `[0.0, 10.0, 20.0]` (`ug1k` layout).
    """
    sections = choose_sections(np.asarray(mono_32k, dtype=np.float32), int(sr), float(chunk_s))
    return [float(s[0]) for s in sections]


def slice_and_normalize_chunks_32k(
    mono_32k: np.ndarray,
    *,
    chunk_s: float = 15.0,
    chunk_indices: tuple[int, ...] = (0, 1, 2),
    sr: int = CLAP2_SAMPLE_RATE,
    max_s: float | None = 30.0,
) -> list[tuple[int, float, np.ndarray, bool]]:
    """Slice requested chunk indices from mono 32 kHz waveform and apply exact `-16 dBFS` CLAP2 preprocessing.

    Caps audio at `max_s=30.0` by default to match `w3_teacher_worker.py` (`max_seconds=30.0`) so
    3-chunk offsets match `[0.0, 7.5, 15.0]` bit-for-bit even on audio longer than 30s.
    """
    n_want = int(round(int(sr) * float(chunk_s)))
    y = np.asarray(mono_32k, dtype=np.float32)
    if max_s is not None:
        max_samples = int(round(int(sr) * float(max_s)))
        if len(y) > max_samples:
            y = y[:max_samples]
    offsets = compute_wave_3chunk_offsets(y, sr=sr, chunk_s=chunk_s)
    out: list[tuple[int, float, np.ndarray, bool]] = []
    for ci in chunk_indices:
        ci_i = int(ci)
        off_s = float(offsets[ci_i])
        s0 = max(0, int(round(off_s * int(sr))))
        seg = y[s0 : s0 + n_want]
        if len(seg) < n_want:
            seg = np.pad(seg, (0, n_want - len(seg)), mode="constant")
        elif len(seg) > n_want:
            seg = seg[:n_want]
        norm_seg, non_silent = rms_normalize_32k(seg)
        out.append((ci_i, off_s, norm_seg, non_silent))
    return out


def decode_audio_bytes_mono_32k(raw_bytes: bytes, *, max_s: float = 30.0) -> np.ndarray:
    """Decode `.opus`/audio bytes to float32 mono at 32 kHz (up to `max_s` seconds)."""
    import soundfile as sf
    import torchaudio

    target_sr = CLAP2_SAMPLE_RATE
    max_samples = int(round(target_sr * float(max_s)))
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1).astype(np.float32, copy=False)
        if int(sr) != target_sr:
            t = torch.from_numpy(mono).unsqueeze(0)
            mono = torchaudio.functional.resample(t, int(sr), target_sr).squeeze(0).numpy().astype(np.float32)
    except Exception:
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0",
            "-ac", "1", "-ar", str(target_sr), "-t", f"{float(max_s):.3f}", "-f", "f32le", "-",
        ]
        proc = subprocess.run(cmd, input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return np.zeros(max_samples, dtype=np.float32)
        mono = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if len(mono) > max_samples:
        mono = mono[:max_samples]
    return np.ascontiguousarray(mono, dtype=np.float32)


def decode_audio_path_mono_32k(path: Path, *, max_s: float = 30.0) -> np.ndarray:
    """Decode an audio file on disk to float32 mono at 32 kHz."""
    return decode_audio_bytes_mono_32k(Path(path).read_bytes(), max_s=max_s)


def _sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_and_align_manifests(
    manifest_paths: Sequence[str | Path],
    *,
    blocklist_paths: Sequence[str | Path] = (),
    strict_zero_leakage: bool = True,
) -> list[dict[str, Any]]:
    """Load Wave-3+4 manifest JSONL(s), deduplicate by `(track_key, stem)`, and enforce zero eval overlap."""
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    seen_stems: set[str] = set()

    for mp in manifest_paths:
        p = Path(mp)
        if not p.is_file():
            raise FileNotFoundError(f"Manifest not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if not isinstance(rec, dict):
                    raise ValueError(f"Manifest {p}:{lineno} row must be a JSON object")
                tk = str(rec.get("track_key") or rec.get("track_id") or rec.get("stem") or "").strip()
                st = str(rec.get("stem") or tk).strip()
                if not tk or not st:
                    raise ValueError(f"Manifest {p}:{lineno} missing track_key/track_id/stem")
                if tk in seen_keys or st in seen_stems:
                    continue
                seen_keys.add(tk)
                seen_stems.add(st)
                row = dict(rec)
                row["track_key"] = tk
                row["track_id"] = str(rec.get("track_id") or tk)
                row["stem"] = st
                row["pack"] = str(rec.get("pack") or p.stem)
                row["shard"] = str(rec.get("shard") or "")
                row["audio_path"] = str(rec.get("audio_path") or "")
                if not row.get("artist_raw") and row.get("artist"):
                    row["artist_raw"] = str(row["artist"])
                if not row.get("title_raw") and row.get("title"):
                    row["title_raw"] = str(row["title"])
                rows.append(row)

    if not rows:
        raise ValueError("No tracks found across supplied manifest_paths")

    if strict_zero_leakage and blocklist_paths:
        assert_zero_eval_overlap(rows, [Path(b) for b in blocklist_paths])

    rows.sort(key=lambda r: (r["pack"], r["shard"], r["stem"], r["track_key"]))
    return rows


class _TarAudioLookup:
    """Lightweight offset index over audio `.tar` shards or loose `.opus` files."""

    def __init__(self, audio_roots: Sequence[str | Path]):
        self.roots = [Path(r) for r in audio_roots]
        self._tar_paths: list[Path] = []
        self._tar_index: dict[str, tuple[int, int, int]] = {}
        self._file_index: dict[str, Path] = {}
        for root in self.roots:
            if root.is_file() and root.suffix == ".tar":
                self._index_tar(root)
            elif root.is_dir():
                for tp in sorted(root.glob("*.tar")):
                    self._index_tar(tp)
                for fp in sorted(root.glob("*.opus")):
                    self._file_index[fp.stem] = fp

    def _index_tar(self, tar_path: Path) -> None:
        t_idx = len(self._tar_paths)
        self._tar_paths.append(tar_path)
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                stem = Path(member.name).stem
                if stem not in self._tar_index:
                    self._tar_index[stem] = (t_idx, int(member.offset_data), int(member.size))

    def read_bytes(self, row: dict[str, Any]) -> bytes:
        ap = str(row.get("audio_path") or "").strip()
        if ap:
            p = Path(ap)
            if p.is_file():
                return p.read_bytes()
        stem = str(row["stem"])
        if stem in self._tar_index:
            t_idx, off, sz = self._tar_index[stem]
            with self._tar_paths[t_idx].open("rb") as fh:
                fh.seek(off)
                return fh.read(sz)
        if stem in self._file_index:
            return self._file_index[stem].read_bytes()
        raise FileNotFoundError(f"Audio not found for stem={stem!r} (audio_path={ap!r})")


def load_clap2_l_model(
    device: torch.device,
    *,
    model_id: str = CLAP2_MODEL_ID,
) -> tuple[Any, Any]:
    """Load `laion/clap2-large-audioxl-s1B` via `open_clip` (final 960-d text-aligned audio encoder)."""
    import open_clip

    model, pre_raw = open_clip.create_model_from_pretrained(f"hf-hub:{model_id}")
    try:
        preproc = pre_raw()
    except TypeError:
        preproc = pre_raw
    model = model.eval().to(device)
    return model, preproc


def preprocess_clap2_l_batch(
    wavs_32k: Sequence[np.ndarray],
    clap_preproc: Callable[[tuple[torch.Tensor, int]], dict[str, torch.Tensor]],
    *,
    pad_to: int | None = None,
    pool: ThreadPoolExecutor | None = None,
) -> tuple[dict[str, torch.Tensor], int]:
    """Patchify mono 32 kHz chunks with static padding for XLA/TPU zero recompilation."""
    real_n = len(wavs_32k)
    if real_n == 0:
        raise ValueError("preprocess_clap2_l_batch requires non-empty wavs_32k")
    wav_list = list(wavs_32k)
    if pad_to is not None and real_n < int(pad_to):
        wav_list.extend([wav_list[-1]] * (int(pad_to) - real_n))

    def _patchify(w: np.ndarray) -> dict[str, torch.Tensor]:
        return clap_preproc((torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).unsqueeze(0), CLAP2_SAMPLE_RATE))

    items = list(pool.map(_patchify, wav_list)) if pool is not None else [_patchify(w) for w in wav_list]
    batch = {k: pad_sequence([x[k] for x in items], batch_first=True) for k in items[0]}
    return batch, real_n


@torch.no_grad()
def encode_clap2_l_batch(
    model: Any,
    batch_cpu: dict[str, torch.Tensor],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    real_n: int | None = None,
) -> np.ndarray:
    """Run final 960-d text-aligned `model.encode_audio(batch, normalize=True)` and return float32 `(real_n, 960)`."""
    is_xla = device.type == "xla"
    batch = {
        k: v.to(device, non_blocking=(device.type == "cuda")) if isinstance(v, torch.Tensor) else v
        for k, v in batch_cpu.items()
    }
    if amp_dtype is not None and device.type in ("cuda", "xla", "tpu"):
        with torch.amp.autocast(device.type, dtype=amp_dtype):
            out = model.encode_audio(batch, normalize=True)
    else:
        out = model.encode_audio(batch, normalize=True)
    if is_xla:
        import torch_xla.core.xla_model as xm

        xm.mark_step()
    arr = out.detach().float().cpu().numpy()
    if real_n is not None:
        arr = arr[: int(real_n)]
    return np.ascontiguousarray(arr, dtype=np.float32)


def run_clap2_l_throughput_gate(
    model: Any,
    clap_preproc: Callable[[tuple[torch.Tensor, int]], dict[str, torch.Tensor]],
    *,
    device: torch.device,
    batch_size: int,
    chunk_s: float = 15.0,
    n_chunks_per_track: int = 3,
    amp_dtype: torch.dtype | None = None,
    max_ms_per_track: float = 250.0,
    min_mfu_pct: float = 0.0,
    peak_tflops: float | None = None,
    expected_dim: int = CLAP2_L_DIM,
) -> dict[str, Any]:
    """Mandatory 1-batch pre-launch throughput, MFU, shape, and finiteness gate before catalog extraction."""
    bs = max(1, int(batch_size))
    n_samples = int(round(CLAP2_SAMPLE_RATE * float(chunk_s)))
    rng = np.random.default_rng(1234)
    dummy_wavs = [
        rms_normalize_32k(rng.standard_normal(n_samples).astype(np.float32) * 0.05)[0]
        for _ in range(bs)
    ]
    batch_cpu, _ = preprocess_clap2_l_batch(dummy_wavs, clap_preproc, pad_to=bs)

    # 1 warmup batch (compiles/allocates caches), then 1 timed batch
    _ = encode_clap2_l_batch(model, batch_cpu, device=device, amp_dtype=amp_dtype, real_n=bs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    emb = encode_clap2_l_batch(model, batch_cpu, device=device, amp_dtype=amp_dtype, real_n=bs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_s = max(time.perf_counter() - t0, 1e-9)

    if emb.ndim != 2 or emb.shape != (bs, int(expected_dim)):
        raise ThroughputGateError(
            f"CLAP2-L gate shape mismatch: expected ({bs}, {expected_dim}), got {tuple(emb.shape)}"
        )
    if not np.isfinite(emb).all():
        raise ThroughputGateError("CLAP2-L gate produced non-finite embeddings")
    norms = np.linalg.norm(emb, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > 1e-2:
        raise ThroughputGateError(
            f"CLAP2-L gate expected L2-normalized embeddings, max |norm - 1| = {max_norm_err:.4f}"
        )

    ms_per_chunk = 1000.0 * dt_s / float(bs)
    ms_per_track = ms_per_chunk * float(max(1, int(n_chunks_per_track)))
    chunks_per_sec = float(bs) / dt_s
    achieved_tflops = (CLAP2_L_APPROX_GFLOPS_PER_CHUNK * 1e-3 * float(bs)) / dt_s
    mfu_pct = (100.0 * achieved_tflops / float(peak_tflops)) if (peak_tflops and peak_tflops > 0.0) else None

    report: dict[str, Any] = {
        "batch_size": bs,
        "chunk_s": float(chunk_s),
        "n_chunks_per_track": int(n_chunks_per_track),
        "batch_elapsed_ms": round(1000.0 * dt_s, 3),
        "ms_per_chunk": round(ms_per_chunk, 3),
        "ms_per_track": round(ms_per_track, 3),
        "chunks_per_sec": round(chunks_per_sec, 2),
        "achieved_tflops": round(achieved_tflops, 3),
        "mfu_pct": round(mfu_pct, 2) if mfu_pct is not None else None,
        "max_norm_err": round(max_norm_err, 6),
        "dim": int(emb.shape[1]),
        "passed": True,
    }
    if ms_per_track > float(max_ms_per_track):
        report["passed"] = False
        raise ThroughputGateError(
            f"CLAP2-L throughput gate FAILED: {ms_per_track:.2f} ms/track > max {float(max_ms_per_track):.2f} ms/track "
            f"(ms/chunk={ms_per_chunk:.2f}, batch_size={bs})"
        )
    if mfu_pct is not None and float(min_mfu_pct) > 0.0 and mfu_pct < float(min_mfu_pct):
        report["passed"] = False
        raise ThroughputGateError(
            f"CLAP2-L MFU gate FAILED: {mfu_pct:.2f}% < min {float(min_mfu_pct):.2f}%"
        )
    return report


def save_clap2_l_shard(
    out_dir: Path,
    shard_idx: int,
    *,
    embeddings: np.ndarray,
    valid_mask: np.ndarray,
    track_keys: Sequence[str],
    stems: Sequence[str],
    chunk_indices: Sequence[int],
    offsets_s: Sequence[float],
    packs: Sequence[str],
    model_id: str = CLAP2_MODEL_ID,
    chunk_s: float = 15.0,
) -> tuple[Path, Path]:
    """Atomically write fp16 `clap2_l_shard_{shard_idx:04d}.npz` + `.json` sidecar metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(embeddings.shape[0])
    if embeddings.ndim != 2 or int(embeddings.shape[1]) != CLAP2_L_DIM:
        raise ValueError(f"Expected embeddings (N, {CLAP2_L_DIM}), got {tuple(embeddings.shape)}")
    if not (len(valid_mask) == len(track_keys) == len(stems) == len(chunk_indices) == len(offsets_s) == len(packs) == n):
        raise ValueError("All shard metadata arrays must match embedding row count")

    # Scrub any non-finite rows before fp16 cast and mark them invalid
    e32 = np.asarray(embeddings, dtype=np.float32)
    fin = np.isfinite(e32).all(axis=1)
    safe = np.where(np.isfinite(e32), e32, 0.0)
    norms = np.linalg.norm(safe, axis=1)
    vm = np.asarray(valid_mask, dtype=np.bool_) & fin & (norms > 1e-6)
    e16 = np.where(vm[:, None], safe, 0.0).astype(np.float16)

    npz_path = out_dir / f"clap2_l_shard_{int(shard_idx):04d}.npz"
    tmp_npz = out_dir / f".tmp_clap2_l_shard_{int(shard_idx):04d}.npz"
    np.savez_compressed(
        tmp_npz,
        clap2_l=e16,
        valid_clap2_l=vm,
        track_key=np.asarray(list(track_keys), dtype="U128"),
        stems=np.asarray(list(stems), dtype="U128"),
        chunk_idx=np.asarray(list(chunk_indices), dtype=np.int32),
        offset_s=np.asarray(list(offsets_s), dtype=np.float32),
        packs=np.asarray(list(packs), dtype="U64"),
    )
    os.replace(tmp_npz, npz_path)

    meta = {
        "shard_idx": int(shard_idx),
        "model_id": str(model_id),
        "dim": int(CLAP2_L_DIM),
        "dtype": "float16",
        "chunk_s": float(chunk_s),
        "normalize_teacher_loudness": True,
        "target_rms_db": float(TARGET_RMS_DB),
        "n_rows": int(n),
        "n_valid": int(vm.sum()),
        "npz_sha256": _sha256_file(npz_path),
    }
    json_path = npz_path.with_suffix(".json")
    tmp_json = out_dir / f".tmp_clap2_l_shard_{int(shard_idx):04d}.json"
    tmp_json.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_json, json_path)
    return npz_path, json_path


def verify_completed_shard(npz_path: Path, expected_rows: int) -> bool:
    """Validate an existing local shard `.npz` + `.json` for safe deterministic resume."""
    json_path = npz_path.with_suffix(".json")
    if not (npz_path.is_file() and json_path.is_file()):
        return False
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if int(meta.get("n_rows", -1)) != int(expected_rows):
            return False
        if "npz_sha256" in meta and _sha256_file(npz_path) != str(meta["npz_sha256"]):
            return False
        with np.load(npz_path, allow_pickle=False) as d:
            if "clap2_l" not in d.files or "track_key" not in d.files or "chunk_idx" not in d.files:
                return False
            arr = d["clap2_l"]
            if arr.shape != (int(expected_rows), CLAP2_L_DIM) or arr.dtype != np.float16:
                return False
            if not np.isfinite(arr.astype(np.float32)).all():
                return False
        return True
    except Exception:
        return False


def upload_shard_to_hf(
    npz_path: Path,
    json_path: Path,
    *,
    hf_repo: str,
    hf_prefix: str,
    hf_api: Any | None = None,
) -> list[str]:
    """Incrementally upload one completed shard `.npz` + `.json` to Hugging Face dataset repo."""
    if hf_api is None:
        from huggingface_hub import HfApi

        hf_api = HfApi()
    prefix = str(hf_prefix).strip("/")
    uploaded: list[str] = []
    for lp in (npz_path, json_path):
        remote_path = f"{prefix}/{lp.name}" if prefix else lp.name
        hf_api.upload_file(
            path_or_fileobj=str(lp),
            path_in_repo=remote_path,
            repo_id=str(hf_repo),
            repo_type="dataset",
        )
        uploaded.append(remote_path)
    return uploaded


def _resolve_device(device_str: str) -> torch.device:
    ds = str(device_str or "auto").strip().lower()
    if ds == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(ds)


def _resolve_amp_dtype(amp_str: str, device: torch.device) -> torch.dtype | None:
    if device.type == "cpu":
        return None
    s = str(amp_str or "bf16").strip().lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    return None


def run_clap2_l_catalog_extraction(
    cfg: Clap2LCatalogConfig,
    *,
    model: Any | None = None,
    clap_preproc: Callable[[tuple[torch.Tensor, int]], dict[str, torch.Tensor]] | None = None,
    audio_decoder: Callable[[dict[str, Any]], np.ndarray] | None = None,
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """End-to-end zero-leakage 960-d CLAP2-L catalog extraction with pre-launch gate, fp16 shards, and resume."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zero-leakage manifest alignment
    tracks = load_and_align_manifests(
        cfg.manifest_paths,
        blocklist_paths=cfg.blocklist_paths,
        strict_zero_leakage=True,
    )

    # 2. Device & model init
    dev = _resolve_device(cfg.device)
    amp_dt = _resolve_amp_dtype(cfg.amp_dtype, dev)
    if model is None or clap_preproc is None:
        model, clap_preproc = load_clap2_l_model(dev)

    # 3. Mandatory 1-batch ms/track pre-launch MFU/throughput gate
    gate_report = run_clap2_l_throughput_gate(
        model,
        clap_preproc,
        device=dev,
        batch_size=cfg.batch_size,
        chunk_s=cfg.chunk_s,
        n_chunks_per_track=len(cfg.chunk_indices),
        amp_dtype=amp_dt,
        max_ms_per_track=cfg.max_ms_per_track,
        min_mfu_pct=cfg.min_mfu_pct,
        peak_tflops=cfg.peak_tflops,
    )
    log.info("CLAP2-L pre-launch throughput gate PASS: %s", json.dumps(gate_report))

    if audio_decoder is None:
        lookup = _TarAudioLookup(cfg.audio_roots)

        def _default_decoder(row: dict[str, Any]) -> np.ndarray:
            raw = lookup.read_bytes(row)
            return decode_audio_bytes_mono_32k(raw, max_s=30.0)

        audio_decoder = _default_decoder

    # 4. Build deterministic shard plan (grouped by tracks so shards align cleanly)
    n_c = len(cfg.chunk_indices)
    tracks_per_shard = max(1, int(cfg.shard_size) // n_c)
    single_center_only = tuple(int(c) for c in cfg.chunk_indices) == (1,)

    n_shards_total = math.ceil(len(tracks) / tracks_per_shard)
    shards_written: list[str] = []
    shards_resumed: list[str] = []
    hf_uploads: list[str] = []
    total_rows_written = 0
    total_valid_rows = 0

    with ThreadPoolExecutor(max_workers=max(1, int(cfg.num_decode_workers))) as pool:
        for shard_idx in range(n_shards_total):
            t_slice = tracks[shard_idx * tracks_per_shard : (shard_idx + 1) * tracks_per_shard]
            expected_rows = len(t_slice) * n_c
            npz_path = out_dir / f"clap2_l_shard_{shard_idx:04d}.npz"
            if cfg.resume and verify_completed_shard(npz_path, expected_rows):
                shards_resumed.append(npz_path.name)
                total_rows_written += expected_rows
                with np.load(npz_path, allow_pickle=False) as d_res:
                    total_valid_rows += int(np.asarray(d_res["valid_clap2_l"], dtype=np.bool_).sum())
                continue

            # Decode & slice all chunks for this shard
            chunk_wavs: list[np.ndarray] = []
            chunk_valid: list[bool] = []
            chunk_tks: list[str] = []
            chunk_stems: list[str] = []
            chunk_cidxs: list[int] = []
            chunk_offs: list[float] = []
            chunk_packs: list[str] = []

            for row in t_slice:
                try:
                    mono_32k = audio_decoder(row)
                    pieces = slice_and_normalize_chunks_32k(
                        mono_32k,
                        chunk_s=cfg.chunk_s,
                        chunk_indices=cfg.chunk_indices,
                    )
                except Exception as exc:
                    log.warning("Audio decode failed for track_key=%s: %s", row["track_key"], exc)
                    n_want = int(round(CLAP2_SAMPLE_RATE * float(cfg.chunk_s)))
                    pieces = [(int(ci), 0.0, np.zeros(n_want, dtype=np.float32), False) for ci in cfg.chunk_indices]

                for ci_i, off_s, wav_c, ok_c in pieces:
                    chunk_wavs.append(wav_c)
                    chunk_valid.append(bool(ok_c))
                    chunk_tks.append(str(row["track_key"]))
                    chunk_stems.append(str(row["stem"]) if single_center_only else f"{row['stem']}_c{ci_i}")
                    chunk_cidxs.append(int(ci_i))
                    chunk_offs.append(float(off_s))
                    chunk_packs.append(str(row["pack"]))

            # Batched CLAP2-L forward with static padding
            embs_list: list[np.ndarray] = []
            bs = int(cfg.batch_size)
            for b0 in range(0, len(chunk_wavs), bs):
                sub_wavs = chunk_wavs[b0 : b0 + bs]
                batch_cpu, real_n = preprocess_clap2_l_batch(
                    sub_wavs, clap_preproc, pad_to=(bs if dev.type == "xla" else None), pool=pool
                )
                emb_b = encode_clap2_l_batch(model, batch_cpu, device=dev, amp_dtype=amp_dt, real_n=real_n)
                embs_list.append(emb_b)

            shard_embs = np.concatenate(embs_list, axis=0)
            shard_vm = np.asarray(chunk_valid, dtype=np.bool_)
            written_npz, written_json = save_clap2_l_shard(
                out_dir,
                shard_idx,
                embeddings=shard_embs,
                valid_mask=shard_vm,
                track_keys=chunk_tks,
                stems=chunk_stems,
                chunk_indices=chunk_cidxs,
                offsets_s=chunk_offs,
                packs=chunk_packs,
                chunk_s=cfg.chunk_s,
            )
            shards_written.append(written_npz.name)
            total_rows_written += len(chunk_tks)
            total_valid_rows += int(np.load(written_npz, allow_pickle=False)["valid_clap2_l"].sum())

            if cfg.push_to_hf:
                uploaded = upload_shard_to_hf(
                    written_npz,
                    written_json,
                    hf_repo=cfg.hf_repo,
                    hf_prefix=cfg.hf_prefix,
                    hf_api=hf_api,
                )
                hf_uploads.extend(uploaded)

    summary = {
        "model_id": CLAP2_MODEL_ID,
        "dim": CLAP2_L_DIM,
        "n_tracks": len(tracks),
        "n_chunks_per_track": n_c,
        "chunk_indices": list(cfg.chunk_indices),
        "n_shards_total": n_shards_total,
        "shards_written": shards_written,
        "shards_resumed": shards_resumed,
        "total_rows": total_rows_written,
        "total_valid_rows": total_valid_rows,
        "hf_uploads": hf_uploads,
        "gate": gate_report,
        "config": asdict(cfg),
    }
    summary_p = out_dir / "clap2_l_catalog_summary.json"
    summary_p.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract 960-d text-aligned CLAP2-L catalog sidecar shards (#626).")
    p.add_argument("--manifest", action="append", required=True, help="Wave-3/Wave-4 manifest JSONL path(s)")
    p.add_argument("--audio-root", action="append", required=True, help="Audio tar shard dir(s) or opus dir(s)")
    p.add_argument("--out-dir", required=True, help="Output directory for fp16 clap2_l_shard_*.npz files")
    p.add_argument("--blocklist", action="append", default=[], help="Zero-leakage eval blocklist JSON path(s)")
    p.add_argument("--chunk-s", type=float, default=15.0)
    p.add_argument("--chunk-indices", type=int, nargs="+", default=[0, 1, 2], choices=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--shard-size", type=int, default=4096)
    p.add_argument("--num-decode-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--max-ms-per-track", type=float, default=250.0)
    p.add_argument("--min-mfu-pct", type=float, default=0.0)
    p.add_argument("--peak-tflops", type=float, default=None)
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-prefix", default="wave34_clap2_l_sidecar")
    p.add_argument("--push-to-hf", action="store_true", default=False)
    p.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = Clap2LCatalogConfig(
        manifest_paths=tuple(args.manifest),
        audio_roots=tuple(args.audio_root),
        out_dir=str(args.out_dir),
        blocklist_paths=tuple(args.blocklist or ()),
        chunk_s=float(args.chunk_s),
        chunk_indices=tuple(int(c) for c in args.chunk_indices),
        batch_size=int(args.batch_size),
        shard_size=int(args.shard_size),
        num_decode_workers=int(args.num_decode_workers),
        device=str(args.device),
        amp_dtype=str(args.amp_dtype),
        max_ms_per_track=float(args.max_ms_per_track),
        min_mfu_pct=float(args.min_mfu_pct),
        peak_tflops=args.peak_tflops,
        hf_repo=str(args.hf_repo),
        hf_prefix=str(args.hf_prefix),
        push_to_hf=bool(args.push_to_hf),
        resume=bool(args.resume),
        seed=int(args.seed),
    )
    summary = run_clap2_l_catalog_extraction(cfg)
    log.info(
        "CLAP2-L catalog extraction done: tracks=%d rows=%d valid=%d written=%d resumed=%d",
        summary["n_tracks"],
        summary["total_rows"],
        summary["total_valid_rows"],
        len(summary["shards_written"]),
        len(summary["shards_resumed"]),
    )
    return 0


__all__ = [
    "CLAP2_L_DIM",
    "CLAP2_MODEL_ID",
    "CLAP2_SAMPLE_RATE",
    "SOFT_CLIP_KNEE",
    "TARGET_RMS",
    "TARGET_RMS_DB",
    "Clap2LCatalogConfig",
    "ThroughputGateError",
    "ZeroLeakageViolationError",
    "compute_wave_3chunk_offsets",
    "decode_audio_bytes_mono_32k",
    "decode_audio_path_mono_32k",
    "encode_clap2_l_batch",
    "load_and_align_manifests",
    "load_clap2_l_model",
    "preprocess_clap2_l_batch",
    "rms_normalize_32k",
    "run_clap2_l_catalog_extraction",
    "run_clap2_l_throughput_gate",
    "save_clap2_l_shard",
    "slice_and_normalize_chunks_32k",
    "upload_shard_to_hf",
    "verify_completed_shard",
]

if __name__ == "__main__":
    raise SystemExit(main())
