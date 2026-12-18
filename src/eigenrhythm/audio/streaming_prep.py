"""Spawn-safe streaming audio -> DiskFrontendMmapCache (`feats_u8`) builder with atomic shard resume.

Single source of truth imported by `scripts/prepare_wave3_pack.py` so `ProcessPoolExecutor`
with `mp_context=multiprocessing.get_context("spawn")` works cleanly from any entrypoint
without Linux `fork()`-after-PyTorch deadlocks.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import json
import multiprocessing
import os
import shutil
import subprocess
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eigenrhythm.audio.center_decode import _LibOpusCenterDecoder, _fast_resample_2d

_STREAM_AUDIO_EXTS = frozenset({".opus", ".ogg", ".wav", ".flac", ".mp3", ".m4a"})
SHARD_SCHEMA_VERSION = "wave3_feats_u8_shard_v2"
_U8_WORKER_STATE: dict[str, Any] = {}


def _is_hidden_or_macosx_member(name: str) -> bool:
    """Return True for AppleDouble (`._*`) or `__MACOSX` archive/directory entries."""
    norm = str(name).replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    if any(p == "__MACOSX" for p in parts):
        return True
    return parts[-1].startswith("._")


def _is_tar_archive(path: Path) -> bool:
    sufs = [s.lower() for s in path.suffixes]
    if not sufs:
        return False
    if sufs[-1] in {".tar", ".tgz", ".tbz2", ".txz"}:
        return True
    return len(sufs) >= 2 and sufs[-2] == ".tar" and sufs[-1] in {".gz", ".bz2", ".xz"}


def _make_shard_build_config(
    *,
    frontend_backend: str,
    int16_roundtrip: bool,
    run_dsp: bool,
    target_sr: int,
    n_samples: int,
    hop_length: int,
    max_seconds: float,
    contiguous_energy_bands: bool,
) -> dict[str, Any]:
    return {
        "schema_version": SHARD_SCHEMA_VERSION,
        "frontend_backend": str(frontend_backend),
        "int16_roundtrip": bool(int16_roundtrip),
        "run_dsp": bool(run_dsp),
        "target_sr": int(target_sr),
        "n_samples": int(n_samples),
        "hop_length": int(hop_length),
        "max_seconds": float(max_seconds),
        "contiguous_energy_bands": bool(contiguous_energy_bands),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file_fast(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _probe_duration_s(src_path: str | Path) -> float:
    p = Path(src_path)
    try:
        info = sf.info(str(p))
        if info.duration > 0:
            return float(info.duration)
    except Exception:  # noqa: BLE001
        pass
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if r.returncode == 0 and r.stdout:
            val = float(r.stdout.decode("utf-8", errors="replace").strip())
            if np.isfinite(val) and val > 0.0:
                return val
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def quantize_frontend_u8(
    feats_f32: np.ndarray,
    aux_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `(240, T)` frontend features + `(T, 4)` aux identically to `DiskFrontendMmapCache`.

    Delegates to `eigenrhythm.harvest.wave4.quantize_feats_u8` for standard 15s (`1440` frames)
    and runs the identical float32 per-channel min/max affine formula for arbitrary `T`.
    """
    f = np.asarray(feats_f32, dtype=np.float32)
    a = np.asarray(aux_f32, dtype=np.float32)
    if f.ndim == 3 and f.shape[0] == 1:
        f = f[0]
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if f.ndim != 2 or f.shape[0] != 240:
        raise ValueError(f"Expected feats shape (240, T), got {f.shape}")
    if a.ndim != 2 or a.shape != (f.shape[1], 4):
        raise ValueError(f"Expected aux shape {(f.shape[1], 4)}, got {a.shape}")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(a))):
        raise ValueError("Non-finite frontend feats or aux_stats before u8 quantization")
    if f.shape == (240, 1440):
        from eigenrhythm.harvest.wave4 import quantize_feats_u8

        return quantize_feats_u8(f, a)

    lo = np.min(f, axis=-1, keepdims=True)
    hi = np.max(f, axis=-1, keepdims=True)
    span = hi - lo
    scale = np.maximum(span, np.float32(1e-6)) / np.float32(255.0)
    pos_span = span > np.float32(0.0)
    scale_out = np.where(pos_span, scale, np.float32(0.0)).astype(np.float32)
    q_raw = np.where(
        pos_span,
        np.clip(np.rint((f - lo) / scale), 0.0, 255.0),
        np.float32(0.0),
    )
    feats_u8 = np.ascontiguousarray(q_raw.astype(np.uint8))
    scales_f32 = np.ascontiguousarray(np.concatenate([lo.astype(np.float32), scale_out], axis=-1))
    aux_fp16 = np.ascontiguousarray(np.clip(a, -65504.0, 65504.0).astype(np.float16))
    return feats_u8, scales_f32, aux_fp16


def _decode_center_window_pcm_stereo(
    raw_or_path: bytes | str | Path,
    *,
    target_sr: int = 24_000,
    n_samples: int = 360_000,
    max_seconds: float = 30.0,
    int16_roundtrip: bool = True,
    source_duration_s: float = 0.0,
    opus_dec: _LibOpusCenterDecoder | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode center window (`n_samples` @ `target_sr`) -> `(padded_ch_first, unpadded_pcm_2d)`.

    - `padded_ch_first`: `(2, n_samples)` float32 matching `DiskFrontendMmapCache` bit-for-bit
      (using direct 24 kHz `libopus` center seek when available for Ogg/Opus, plus `int16_roundtrip`).
    - `unpadded_pcm_2d`: `(valid_t, 2)` float32 BEFORE zero-padding to `n_samples`, preserving
      true clip duration for inline `analyze_pcm_dsp` (so short clips still trip `dsp_too_short`).
    """
    raw_bytes: bytes | None = None
    if isinstance(raw_or_path, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw_or_path)
    elif opus_dec is not None and opus_dec.available:
        p = Path(raw_or_path)
        if p.suffix.lower() in {".opus", ".ogg"}:
            raw_bytes = p.read_bytes()

    # 1. Direct 24 kHz libopus center-window decode (bit-exact with DiskFrontendMmapCache!)
    if (
        opus_dec is not None
        and opus_dec.available
        and raw_bytes is not None
        and len(raw_bytes) >= 64
        and raw_bytes[:4] == b"OggS"
    ):
        fast_res = opus_dec.decode_center_with_len(
            raw_bytes,
            target_samples=int(n_samples),
            max_seconds=float(max_seconds),
            as_int16=bool(int16_roundtrip),
        )
        if fast_res is not None:
            wav_arr, valid_t = fast_res
            if int16_roundtrip:
                ch_first = wav_arr.astype(np.float32) * np.float32(1.0 / 32768.0)
            else:
                ch_first = np.ascontiguousarray(wav_arr, dtype=np.float32)
                if not np.all(np.isfinite(ch_first)):
                    raise ValueError("Decoded PCM contains non-finite values")
            unpadded_2d = np.ascontiguousarray(ch_first[:, :valid_t].T, dtype=np.float32)
            return ch_first, unpadded_2d

    pcm: np.ndarray | None = None
    sr: int = int(target_sr)

    # 2. Fast in-process libsndfile path (WAV/FLAC/OGG/fallback-OPUS; exact center seek)
    try:
        src_obj: Any = io.BytesIO(raw_bytes) if raw_bytes is not None else str(raw_or_path)
        with sf.SoundFile(src_obj) as s:
            sr = int(s.samplerate)
            total_frames = min(int(s.frames), int(round(max_seconds * sr)))
            want_frames = int(round((float(n_samples) / float(target_sr)) * sr))
            if total_frames >= want_frames and total_frames > 0:
                s0 = (total_frames - want_frames) // 2
                if s0 > 0:
                    s.seek(s0)
                pcm = s.read(frames=want_frames, dtype="float32", always_2d=True)
            else:
                pcm = s.read(frames=max(total_frames, want_frames), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001
        pcm = None

    # 3. Fallback: single-pass ffmpeg pipe (MP3/M4A/exotic formats) seeking directly to the center window
    if pcm is None:
        clip_s = float(n_samples) / float(target_sr)
        seek_s = 0.0
        if raw_bytes is None and isinstance(raw_or_path, (str, Path)):
            dur = float(source_duration_s) if source_duration_s > 0.0 else _probe_duration_s(raw_or_path)
            eff_dur = min(dur, float(max_seconds)) if dur > 0.0 else 0.0
            if eff_dur > clip_s:
                seek_s = max(0.0, 0.5 * (eff_dur - clip_s))
            cmd = ["nice", "-n", "19", "ffmpeg", "-nostdin", "-v", "error"]
            if seek_s > 0.0:
                cmd.extend(["-ss", f"{seek_s:.3f}"])
            cmd.extend(["-i", str(raw_or_path), "-t", f"{clip_s:.3f}", "-vn", "-ac", "2", "-ar", str(target_sr), "-f", "f32le", "-"])
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=False)
        else:
            payload = raw_bytes if raw_bytes is not None else Path(raw_or_path).read_bytes()
            cmd = [
                "nice", "-n", "19", "ffmpeg", "-nostdin", "-v", "error",
                "-i", "pipe:0", "-t", f"{max_seconds:.3f}",
                "-vn", "-ac", "2", "-ar", str(target_sr), "-f", "f32le", "-",
            ]
            r = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=False)
        if r.returncode != 0 or not r.stdout:
            raise ValueError("ffmpeg decode failed")
        n_f = (len(r.stdout) // 4) // 2
        if n_f <= 0:
            raise ValueError("ffmpeg produced 0 frames")
        full_pcm = np.frombuffer(r.stdout[: n_f * 8], dtype=np.float32).reshape(n_f, 2)
        sr = int(target_sr)
        if n_f >= n_samples:
            s0 = (n_f - n_samples) // 2
            pcm = full_pcm[s0 : s0 + n_samples]
        else:
            pcm = full_pcm

    if pcm.ndim == 1:
        pcm = np.stack([pcm, pcm], axis=1)
    elif pcm.shape[1] == 1:
        pcm = np.repeat(pcm, 2, axis=1)
    elif pcm.shape[1] > 2:
        pcm = pcm[:, :2]

    if not np.all(np.isfinite(pcm)):
        raise ValueError("Decoded PCM contains non-finite values")

    if sr != int(target_sr):
        pcm = _fast_resample_2d(pcm, sr, int(target_sr))

    t = int(pcm.shape[0])
    unpadded_2d = np.ascontiguousarray(pcm[:n_samples], dtype=np.float32)
    if t >= n_samples:
        seg = pcm[:n_samples]
    else:
        seg = np.pad(pcm, ((0, n_samples - t), (0, 0)))

    ch_first = np.ascontiguousarray(seg.T, dtype=np.float32)  # (2, n_samples)
    if int16_roundtrip:
        wav_i16 = np.clip(np.rint(ch_first * 32767.0), -32768.0, 32767.0).astype(np.int16)
        ch_first = wav_i16.astype(np.float32) * np.float32(1.0 / 32768.0)
    return ch_first, unpadded_2d


def _u8_worker_cleanup() -> None:
    for fd in list(_U8_WORKER_STATE.get("tar_fds", {}).values()):
        try:
            os.close(fd)
        except OSError:
            pass
    for tf, _members in list(_U8_WORKER_STATE.get("compressed_tars", {}).values()):
        try:
            tf.close()
        except Exception:  # noqa: BLE001
            pass
    for zf in list(_U8_WORKER_STATE.get("zip_objs", {}).values()):
        try:
            zf.close()
        except Exception:  # noqa: BLE001
            pass
    opus_dec = _U8_WORKER_STATE.get("opus_dec")
    if opus_dec is not None:
        try:
            opus_dec.close()
        except Exception:  # noqa: BLE001
            pass
    _U8_WORKER_STATE.clear()


def _u8_worker_init(
    target_sr: int,
    n_samples: int,
    contiguous_energy_bands: bool,
    frontend_backend: str,
    run_dsp: bool,
) -> None:
    """Initialize per-process single-threaded frontend once per spawned worker."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _u8_worker_cleanup()
    _U8_WORKER_STATE["target_sr"] = int(target_sr)
    _U8_WORKER_STATE["contiguous_energy_bands"] = bool(contiguous_energy_bands)
    _U8_WORKER_STATE["frontend_backend"] = str(frontend_backend)
    _U8_WORKER_STATE["run_dsp"] = bool(run_dsp)
    _U8_WORKER_STATE["tar_fds"] = {}
    _U8_WORKER_STATE["compressed_tars"] = {}
    _U8_WORKER_STATE["zip_objs"] = {}
    _U8_WORKER_STATE["opus_dec"] = _LibOpusCenterDecoder(
        target_sr=int(target_sr),
        max_samples=max(360_000, int(n_samples)),
    )
    atexit.register(_u8_worker_cleanup)

    if frontend_backend == "torch":
        import torch
        from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend

        torch.set_num_threads(1)
        fe = StereoMultiResFrontend(
            sample_rate=int(target_sr),
            contiguous_energy_bands=bool(contiguous_energy_bands),
        ).eval()
        _U8_WORKER_STATE["torch"] = torch
        _U8_WORKER_STATE["fe"] = fe
    elif frontend_backend == "numpy":
        from eigenrhythm.encoder_v1.frontend import extract_stft_features_numpy

        _U8_WORKER_STATE["fe_np"] = extract_stft_features_numpy
    else:
        raise ValueError(f"Unsupported frontend_backend: {frontend_backend!r} (expected 'torch' or 'numpy')")

    if run_dsp:
        from eigenrhythm.audio.hygiene import AudioHygieneConfig, analyze_pcm_dsp

        _U8_WORKER_STATE["dsp_fn"] = analyze_pcm_dsp
        _U8_WORKER_STATE["dsp_cfg"] = AudioHygieneConfig()


def _u8_worker_process_item(item: dict[str, Any]) -> dict[str, Any]:
    """Decode one audio item (file/tar/zip) -> frontend -> quantized `feats_u8`, `scales_f32`, `aux_fp16`."""
    key = str(item["key"])
    kind = str(item["kind"])
    src = str(item["src"])
    n_samples = int(item["n_samples"])
    target_sr = int(_U8_WORKER_STATE["target_sr"])
    int16_rt = bool(item.get("int16_roundtrip", True))
    max_s = float(item.get("max_seconds", 30.0))
    src_dur = float(item.get("source_duration_s", 0.0))
    ext = str(item.get("ext", "")).lower()

    try:
        if kind == "tar":
            tar_fds: dict[str, int] = _U8_WORKER_STATE["tar_fds"]
            fd = tar_fds.get(src)
            if fd is None:
                fd = os.open(src, os.O_RDONLY)
                tar_fds[src] = fd
            raw: bytes | str = os.pread(fd, int(item["size"]), int(item["offset"]))
        elif kind == "tar_compressed":
            comp_tars: dict[str, tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]] = _U8_WORKER_STATE["compressed_tars"]
            entry = comp_tars.get(src)
            if entry is None:
                tf = tarfile.open(src, "r:*")
                members_map = {m.name: m for m in tf.getmembers() if m.isfile()}
                entry = (tf, members_map)
                comp_tars[src] = entry
            tf, members_map = entry
            member = members_map.get(str(item["member"]))
            if member is None:
                raise FileNotFoundError(f"Tar member not found: {item['member']}")
            fobj = tf.extractfile(member)
            if fobj is None:
                raise ValueError(f"Tar member is not readable: {item['member']}")
            raw = fobj.read()
        elif kind == "zip":
            zip_objs: dict[str, zipfile.ZipFile] = _U8_WORKER_STATE["zip_objs"]
            zf = zip_objs.get(src)
            if zf is None:
                zf = zipfile.ZipFile(src, "r")
                zip_objs[src] = zf
            raw = zf.read(str(item["member"]))
        elif kind == "file":
            raw = src
        else:
            raise ValueError(f"Unknown audio source kind: {kind!r}")

        wav_ch, unpadded_pcm_2d = _decode_center_window_pcm_stereo(
            raw,
            target_sr=target_sr,
            n_samples=n_samples,
            max_seconds=max_s,
            int16_roundtrip=int16_rt,
            source_duration_s=src_dur,
            opus_dec=_U8_WORKER_STATE.get("opus_dec"),
        )

        dsp_res: dict[str, Any] | None = None
        if _U8_WORKER_STATE.get("run_dsp"):
            dsp_res = _U8_WORKER_STATE["dsp_fn"](
                unpadded_pcm_2d,
                target_sr,
                _U8_WORKER_STATE["dsp_cfg"],
                post_opus=ext in {".opus", ".ogg"},
            )

        if _U8_WORKER_STATE["frontend_backend"] == "torch":
            torch = _U8_WORKER_STATE["torch"]
            fe = _U8_WORKER_STATE["fe"]
            with torch.no_grad():
                f_t, a_t = fe(torch.from_numpy(wav_ch[None, :, :]))
            f_np = f_t[0].cpu().numpy()
            a_np = a_t[0].cpu().numpy()
        else:
            f_b, a_b = _U8_WORKER_STATE["fe_np"](
                wav_ch[None, :, :],
                sample_rate=target_sr,
                contiguous_energy_bands=bool(_U8_WORKER_STATE["contiguous_energy_bands"]),
            )
            f_np = f_b[0]
            a_np = a_b[0]

        q_u8, sc_f32, aux_f16 = quantize_frontend_u8(f_np, a_np)
        return {
            "ok": True,
            "key": key,
            "feats_u8_bytes": q_u8.tobytes(),
            "scales_f32_bytes": sc_f32.tobytes(),
            "aux_fp16_bytes": aux_f16.tobytes(),
            "dsp": dsp_res,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "key": key, "error": f"{type(exc).__name__}: {exc}"}


def _validate_feats_u8_shard(
    shard_dir: Path,
    *,
    expected_requested_keys: list[str] | None,
    n_frames: int,
    contiguous_energy_bands: bool,
    expected_build_config: dict[str, Any] | None = None,
    verify_checksums: bool = True,
) -> dict[str, Any] | None:
    """Validate an existing committed `feats_u8` shard directory (config, unique keys, sizes, SHA-256)."""
    meta_p = shard_dir / "frontend_meta.json"
    f_p = shard_dir / "frontend_feats_u8.bin"
    s_p = shard_dir / "frontend_scales_f32.bin"
    a_p = shard_dir / "frontend_aux_fp16.bin"
    if not (meta_p.is_file() and f_p.is_file() and s_p.is_file() and a_p.is_file()):
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return None
        if meta.get("schema_version") != SHARD_SCHEMA_VERSION:
            return None
        build_cfg = meta.get("build_config")
        if not isinstance(build_cfg, dict):
            return None
        if expected_build_config is not None and build_cfg != expected_build_config:
            return None

        if meta.get("dtype") != "uint8_per_channel" or meta.get("scales_dtype") != "float32":
            return None
        if int(meta.get("n_channels", -1)) != 240 or int(meta.get("aux_dim", -1)) != 4:
            return None
        if int(meta.get("n_frames", -1)) != int(n_frames):
            return None
        if bool(meta.get("contiguous_energy_bands", False)) != bool(contiguous_energy_bands):
            return None
        if expected_requested_keys is not None and meta.get("requested_keys") != expected_requested_keys:
            return None

        keys = meta.get("keys")
        if (
            not isinstance(keys, list)
            or len(keys) == 0
            or not all(isinstance(k, str) and len(k) > 0 for k in keys)
            or len(set(keys)) != len(keys)
        ):
            return None
        n_written = int(meta.get("n_written", -1))
        if n_written != len(keys) or meta.get("present_keys") != keys:
            return None

        req_keys = meta.get("requested_keys")
        if req_keys is not None:
            if (
                not isinstance(req_keys, list)
                or not all(isinstance(k, str) and len(k) > 0 for k in req_keys)
                or len(set(req_keys)) != len(req_keys)
            ):
                return None
        failed_keys = meta.get("failed_keys")
        if failed_keys is not None and (
            not isinstance(failed_keys, dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in failed_keys.items())
        ):
            return None
        dsp_dropped = meta.get("dsp_dropped")
        if dsp_dropped is not None and (
            not isinstance(dsp_dropped, dict)
            or not all(
                isinstance(k, str) and isinstance(v, list) and all(isinstance(r, str) for r in v)
                for k, v in dsp_dropped.items()
            )
        ):
            return None

        exp_f = n_written * 240 * int(n_frames)
        exp_s = n_written * 240 * 2 * 4
        exp_a = n_written * int(n_frames) * 4 * 2
        if f_p.stat().st_size != exp_f or s_p.stat().st_size != exp_s or a_p.stat().st_size != exp_a:
            return None

        if verify_checksums:
            cs = meta.get("checksums_sha256")
            if not isinstance(cs, dict):
                return None
            for fname, fp in (
                ("frontend_feats_u8.bin", f_p),
                ("frontend_scales_f32.bin", s_p),
                ("frontend_aux_fp16.bin", a_p),
            ):
                want_sha = cs.get(fname)
                if not isinstance(want_sha, str) or not want_sha or _sha256_file_fast(fp) != want_sha:
                    return None
        return meta
    except (TypeError, ValueError, OSError):
        return None


def _collect_streaming_audio_items(
    inputs: list[Path],
    *,
    n_samples: int,
    int16_roundtrip: bool,
    max_seconds: float,
    key_mode: str = "stem",
) -> list[dict[str, Any]]:
    """Index audio files, `.tar` (uncompressed or compressed) shards, or `.zip` archives deterministically."""
    items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add(entry: dict[str, Any]) -> None:
        k = str(entry["key"])
        if k in seen_keys:
            return
        seen_keys.add(k)
        items.append(entry)

    for inp in sorted(Path(p) for p in inputs):
        if not inp.exists():
            continue
        if inp.is_dir():
            for f in sorted(inp.rglob("*")):
                if not f.is_file():
                    continue
                rel = f.relative_to(inp).as_posix()
                if _is_hidden_or_macosx_member(rel) or f.suffix.lower() not in _STREAM_AUDIO_EXTS:
                    continue
                k = f.name if key_mode == "arcname" else f.stem
                _add(
                    {
                        "key": k,
                        "kind": "file",
                        "src": str(f),
                        "ext": f.suffix.lower(),
                        "n_samples": int(n_samples),
                        "int16_roundtrip": bool(int16_roundtrip),
                        "max_seconds": float(max_seconds),
                    }
                )
        elif _is_tar_archive(inp):
            # Strict `"r:"` fast path for uncompressed tar (`os.pread` offsets are ONLY valid uncompressed!).
            try:
                with tarfile.open(inp, "r:") as tf:
                    members = sorted(
                        (
                            m
                            for m in tf
                            if m.isfile()
                            and not _is_hidden_or_macosx_member(m.name)
                            and Path(m.name).suffix.lower() in _STREAM_AUDIO_EXTS
                        ),
                        key=lambda m: m.name,
                    )
                    for m in members:
                        k = m.name if key_mode == "arcname" else Path(m.name).stem
                        _add(
                            {
                                "key": k,
                                "kind": "tar",
                                "src": str(inp),
                                "offset": int(m.offset_data),
                                "size": int(m.size),
                                "ext": Path(m.name).suffix.lower(),
                                "n_samples": int(n_samples),
                                "int16_roundtrip": bool(int16_roundtrip),
                                "max_seconds": float(max_seconds),
                            }
                        )
            except tarfile.ReadError:
                # Compressed tar (.tar with gz/bz2/xz, .tar.gz, .tgz, etc.): fall back cleanly to `"r:*"`.
                with tarfile.open(inp, "r:*") as tf:
                    members = sorted(
                        (
                            m
                            for m in tf
                            if m.isfile()
                            and not _is_hidden_or_macosx_member(m.name)
                            and Path(m.name).suffix.lower() in _STREAM_AUDIO_EXTS
                        ),
                        key=lambda m: m.name,
                    )
                    for m in members:
                        k = m.name if key_mode == "arcname" else Path(m.name).stem
                        _add(
                            {
                                "key": k,
                                "kind": "tar_compressed",
                                "src": str(inp),
                                "member": m.name,
                                "ext": Path(m.name).suffix.lower(),
                                "n_samples": int(n_samples),
                                "int16_roundtrip": bool(int16_roundtrip),
                                "max_seconds": float(max_seconds),
                            }
                        )
        elif inp.suffix.lower() == ".zip":
            with zipfile.ZipFile(inp, "r") as zf:
                for mname in sorted(zf.namelist()):
                    p_m = Path(mname)
                    if _is_hidden_or_macosx_member(mname) or p_m.suffix.lower() not in _STREAM_AUDIO_EXTS:
                        continue
                    k = mname if key_mode == "arcname" else p_m.stem
                    _add(
                        {
                            "key": k,
                            "kind": "zip",
                            "src": str(inp),
                            "member": mname,
                            "ext": p_m.suffix.lower(),
                            "n_samples": int(n_samples),
                            "int16_roundtrip": bool(int16_roundtrip),
                            "max_seconds": float(max_seconds),
                        }
                    )
        elif inp.suffix.lower() in _STREAM_AUDIO_EXTS and not _is_hidden_or_macosx_member(inp.name):
            k = inp.name if key_mode == "arcname" else inp.stem
            _add(
                {
                    "key": k,
                    "kind": "file",
                    "src": str(inp),
                    "ext": inp.suffix.lower(),
                    "n_samples": int(n_samples),
                    "int16_roundtrip": bool(int16_roundtrip),
                    "max_seconds": float(max_seconds),
                }
            )
    return items


def assemble_feats_u8_shards_to_cache(
    shard_dirs: list[Path],
    cache_dir: Path,
    *,
    n_samples: int = 360_000,
    target_sr: int = 24_000,
    hop_length: int = 250,
    contiguous_energy_bands: bool = True,
    expected_build_config: dict[str, Any] | None = None,
    verify_checksums: bool = True,
    build_s: float = 0.0,
) -> dict[str, Any]:
    """Atomically assemble validated per-shard `feats_u8` dirs into one `DiskFrontendMmapCache` directory."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_frames = int(n_samples) // int(hop_length)
    for stale in cache_dir.glob("*.tmp"):
        stale.unlink(missing_ok=True)

    valid_metas: list[tuple[Path, dict[str, Any]]] = []
    for sd in sorted(shard_dirs):
        m = _validate_feats_u8_shard(
            sd,
            expected_requested_keys=None,
            n_frames=n_frames,
            contiguous_energy_bands=contiguous_energy_bands,
            expected_build_config=expected_build_config,
            verify_checksums=verify_checksums,
        )
        if m is None:
            raise ValueError(f"Corrupt or incomplete feats_u8 shard cannot be assembled: {sd}")
        valid_metas.append((sd, m))

    if not valid_metas:
        raise ValueError("assemble_feats_u8_shards_to_cache received 0 valid shards")

    tmp_f = cache_dir / "frontend_feats_u8.bin.tmp"
    tmp_s = cache_dir / "frontend_scales_f32.bin.tmp"
    tmp_a = cache_dir / "frontend_aux_fp16.bin.tmp"
    tmp_m = cache_dir / "frontend_meta.json.tmp"

    all_keys: list[str] = []
    total_requested = 0
    hf, hs, ha = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()

    def _copy_with_hash(src_p: Path, dst_fh: Any, hasher: Any) -> int:
        total = 0
        with src_p.open("rb") as sfh:
            while True:
                buf = sfh.read(1 << 20)
                if not buf:
                    break
                dst_fh.write(buf)
                hasher.update(buf)
                total += len(buf)
        return total

    bytes_f = bytes_s = bytes_a = 0
    try:
        with tmp_f.open("wb") as ff, tmp_s.open("wb") as fs, tmp_a.open("wb") as fa:
            for sd, m in valid_metas:
                all_keys.extend(m["keys"])
                total_requested += int(m.get("n_requested", len(m["keys"])))
                bytes_f += _copy_with_hash(sd / "frontend_feats_u8.bin", ff, hf)
                bytes_s += _copy_with_hash(sd / "frontend_scales_f32.bin", fs, hs)
                bytes_a += _copy_with_hash(sd / "frontend_aux_fp16.bin", fa, ha)

        n_written = len(all_keys)
        if len(set(all_keys)) != n_written:
            raise ValueError("Duplicate keys detected across assembled feats_u8 shards!")
        if bytes_f != n_written * 240 * n_frames:
            raise ValueError(f"Assembled feats_u8 byte size mismatch: got {bytes_f}, expected {n_written * 240 * n_frames}")
        if bytes_s != n_written * 240 * 2 * 4:
            raise ValueError(f"Assembled scales_f32 byte size mismatch: got {bytes_s}, expected {n_written * 240 * 2 * 4}")
        if bytes_a != n_written * n_frames * 4 * 2:
            raise ValueError(f"Assembled aux_fp16 byte size mismatch: got {bytes_a}, expected {n_written * n_frames * 4 * 2}")

        meta = {
            "n_tracks": n_written,
            "n_requested": total_requested,
            "n_written": n_written,
            "n_missing": max(0, total_requested - n_written),
            "n_channels": 240,
            "n_frames": n_frames,
            "aux_dim": 4,
            "n_samples": int(n_samples),
            "target_sr": int(target_sr),
            "contiguous_energy_bands": bool(contiguous_energy_bands),
            "dtype": "uint8_per_channel",
            "scales_dtype": "float32",
            "keys": all_keys,
            "present_keys": all_keys,
            "disk_bytes": bytes_f + bytes_s + bytes_a,
            "tars_unlinked": 0,
            "build_s": round(float(build_s), 3),
            "checksums_sha256": {
                "frontend_feats_u8.bin": hf.hexdigest(),
                "frontend_scales_f32.bin": hs.hexdigest(),
                "frontend_aux_fp16.bin": ha.hexdigest(),
            },
        }
        tmp_m.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp_f, cache_dir / "frontend_feats_u8.bin")
        os.replace(tmp_s, cache_dir / "frontend_scales_f32.bin")
        os.replace(tmp_a, cache_dir / "frontend_aux_fp16.bin")
        os.replace(tmp_m, cache_dir / "frontend_meta.json")
        return meta
    except Exception:
        for tp in (tmp_f, tmp_s, tmp_a, tmp_m):
            tp.unlink(missing_ok=True)
        raise


def stream_audio_to_feats_u8_shards(
    inputs: list[Path],
    out_dir: Path,
    *,
    tracks_per_shard: int = 1000,
    workers: int = 16,
    n_samples: int = 360_000,
    target_sr: int = 24_000,
    hop_length: int = 250,
    max_seconds: float = 30.0,
    contiguous_energy_bands: bool = True,
    frontend_backend: str = "torch",
    int16_roundtrip: bool = True,
    run_dsp: bool = False,
    assemble_flat_cache: bool = True,
    verify_checksums: bool = True,
    key_mode: str = "stem",
) -> dict[str, Any]:
    """Decode audio directly to `DiskFrontendMmapCache` (`feats_u8` + `scales_f32` + `aux_fp16`) in one pass."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    shards_root = out_dir / "u8_shards"
    shards_root.mkdir(parents=True, exist_ok=True)
    n_frames = int(n_samples) // int(hop_length)
    if n_frames <= 0:
        raise ValueError(f"Invalid n_samples={n_samples} for hop_length={hop_length}")

    cleaned_tmp = 0
    for stale in list(shards_root.glob("*.tmp")):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        else:
            stale.unlink(missing_ok=True)
        cleaned_tmp += 1

    items = _collect_streaming_audio_items(
        inputs,
        n_samples=n_samples,
        int16_roundtrip=int16_roundtrip,
        max_seconds=max_seconds,
        key_mode=key_mode,
    )
    if not items:
        raise ValueError(f"No audio inputs discovered from {inputs}")

    tps = max(1, int(tracks_per_shard))
    shard_slices = [items[i : i + tps] for i in range(0, len(items), tps)]
    nw = max(1, int(workers))
    build_config = _make_shard_build_config(
        frontend_backend=frontend_backend,
        int16_roundtrip=int16_roundtrip,
        run_dsp=run_dsp,
        target_sr=target_sr,
        n_samples=n_samples,
        hop_length=hop_length,
        max_seconds=max_seconds,
        contiguous_energy_bands=contiguous_energy_bands,
    )

    shard_dirs: list[Path] = []
    reused_shards = 0
    built_shards = 0
    total_written = 0
    total_failed = 0
    failed_keys: dict[str, str] = {}
    dsp_dropped: dict[str, list[str]] = {}

    todo_indices: list[int] = []
    for s_idx, sl in enumerate(shard_slices):
        s_dir = shards_root / f"shard_{s_idx:04d}"
        req_keys = [it["key"] for it in sl]
        valid_meta = _validate_feats_u8_shard(
            s_dir,
            expected_requested_keys=req_keys,
            n_frames=n_frames,
            contiguous_energy_bands=contiguous_energy_bands,
            expected_build_config=build_config,
            verify_checksums=verify_checksums,
        )
        if valid_meta is not None:
            reused_shards += 1
            total_written += int(valid_meta["n_written"])
            total_failed += int(valid_meta.get("n_failed", 0))
            shard_dirs.append(s_dir)
            if isinstance(valid_meta.get("failed_keys"), dict):
                failed_keys.update(valid_meta["failed_keys"])
            if isinstance(valid_meta.get("dsp_dropped"), dict):
                dsp_dropped.update(valid_meta["dsp_dropped"])
        else:
            if s_dir.exists():
                shutil.rmtree(s_dir, ignore_errors=True)
            todo_indices.append(s_idx)

    def _run_shard_build(s_idx: int, results_iter: Any) -> Path | None:
        nonlocal built_shards, total_written, total_failed
        sl = shard_slices[s_idx]
        req_keys = [it["key"] for it in sl]
        s_dir = shards_root / f"shard_{s_idx:04d}"
        tmp_dir = shards_root / f"shard_{s_idx:04d}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        f_p = tmp_dir / "frontend_feats_u8.bin"
        s_p = tmp_dir / "frontend_scales_f32.bin"
        a_p = tmp_dir / "frontend_aux_fp16.bin"
        m_p = tmp_dir / "frontend_meta.json"

        hf, hs, ha = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        s_keys: list[str] = []
        s_failed: dict[str, str] = {}
        s_dsp_dropped: dict[str, list[str]] = {}
        st0 = time.perf_counter()

        try:
            with f_p.open("wb") as ff, s_p.open("wb") as fs, a_p.open("wb") as fa:
                for res in results_iter:
                    if not res.get("ok"):
                        s_failed[str(res["key"])] = str(res.get("error", "decode_error"))
                        continue
                    fb = res["feats_u8_bytes"]
                    sb = res["scales_f32_bytes"]
                    ab = res["aux_fp16_bytes"]
                    ff.write(fb)
                    fs.write(sb)
                    fa.write(ab)
                    hf.update(fb)
                    hs.update(sb)
                    ha.update(ab)
                    s_keys.append(str(res["key"]))
                    dsp_r = res.get("dsp")
                    if isinstance(dsp_r, dict) and not dsp_r.get("ok", True):
                        s_dsp_dropped[str(res["key"])] = list(dsp_r.get("reasons", []))

            n_w = len(s_keys)
            if n_w == 0:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                total_failed += len(s_failed)
                failed_keys.update(s_failed)
                return None

            s_meta = {
                "schema_version": SHARD_SCHEMA_VERSION,
                "build_config": build_config,
                "shard_id": f"shard_{s_idx:04d}",
                "n_tracks": n_w,
                "n_requested": len(req_keys),
                "n_written": n_w,
                "n_missing": len(req_keys) - n_w,
                "n_failed": len(s_failed),
                "n_channels": 240,
                "n_frames": n_frames,
                "aux_dim": 4,
                "n_samples": int(n_samples),
                "target_sr": int(target_sr),
                "contiguous_energy_bands": bool(contiguous_energy_bands),
                "dtype": "uint8_per_channel",
                "scales_dtype": "float32",
                "keys": s_keys,
                "present_keys": s_keys,
                "requested_keys": req_keys,
                "failed_keys": s_failed,
                "dsp_dropped": s_dsp_dropped,
                "disk_bytes": f_p.stat().st_size + s_p.stat().st_size + a_p.stat().st_size,
                "tars_unlinked": 0,
                "build_s": round(time.perf_counter() - st0, 3),
                "checksums_sha256": {
                    "frontend_feats_u8.bin": hf.hexdigest(),
                    "frontend_scales_f32.bin": hs.hexdigest(),
                    "frontend_aux_fp16.bin": ha.hexdigest(),
                },
            }
            m_p.write_text(json.dumps(s_meta), encoding="utf-8")
            if s_dir.exists():
                shutil.rmtree(s_dir, ignore_errors=True)
            os.replace(tmp_dir, s_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        built_shards += 1
        total_written += n_w
        total_failed += len(s_failed)
        failed_keys.update(s_failed)
        dsp_dropped.update(s_dsp_dropped)
        return s_dir

    if todo_indices:
        if nw <= 1:
            _u8_worker_init(target_sr, n_samples, contiguous_energy_bands, frontend_backend, run_dsp)
            try:
                for s_idx in todo_indices:
                    sd = _run_shard_build(s_idx, (_u8_worker_process_item(it) for it in shard_slices[s_idx]))
                    if sd is not None:
                        shard_dirs.append(sd)
            finally:
                _u8_worker_cleanup()
        else:
            max_items = max(len(shard_slices[i]) for i in todo_indices)
            pool_workers = min(nw, max(1, max_items))
            spawn_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=pool_workers,
                mp_context=spawn_ctx,
                initializer=_u8_worker_init,
                initargs=(target_sr, n_samples, contiguous_energy_bands, frontend_backend, run_dsp),
            ) as ex:
                for s_idx in todo_indices:
                    sl = shard_slices[s_idx]
                    chunk = max(1, min(8, len(sl) // max(1, pool_workers * 2)))
                    sd = _run_shard_build(s_idx, ex.map(_u8_worker_process_item, sl, chunksize=chunk))
                    if sd is not None:
                        shard_dirs.append(sd)

    shard_dirs = sorted(shard_dirs)
    wall_s = time.perf_counter() - t0
    flat_meta: dict[str, Any] | None = None
    cache_dir = out_dir / "frontend_cache"
    if assemble_flat_cache and shard_dirs:
        flat_meta = assemble_feats_u8_shards_to_cache(
            shard_dirs,
            cache_dir,
            n_samples=n_samples,
            target_sr=target_sr,
            hop_length=hop_length,
            contiguous_energy_bands=contiguous_energy_bands,
            expected_build_config=build_config,
            verify_checksums=verify_checksums,
            build_s=wall_s,
        )

    summary = {
        "schema_version": "wave3_streaming_feats_u8_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(wall_s, 3),
        "tracks_per_second": round(total_written / max(wall_s, 1e-6), 2),
        "n_inputs": len(items),
        "n_written": total_written,
        "n_failed": total_failed,
        "n_shards_total": len(shard_dirs),
        "n_shards_reused": reused_shards,
        "n_shards_built": built_shards,
        "cleaned_stale_tmp": cleaned_tmp,
        "frontend_backend": frontend_backend,
        "contiguous_energy_bands": bool(contiguous_energy_bands),
        "n_samples": int(n_samples),
        "n_frames": n_frames,
        "shards_dir": str(shards_root),
        "frontend_cache_dir": str(cache_dir) if flat_meta is not None else None,
        "failed_keys": failed_keys,
        "dsp_dropped": dsp_dropped,
    }
    _atomic_write_json(out_dir / "wave3_feats_u8_summary.json", summary)
    return summary
