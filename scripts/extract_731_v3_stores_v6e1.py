#!/usr/bin/env python3
"""Stream HF audio tars on V6E1 TPU (or GPU/CPU) to build #731 V3 stores:
  1. `v3_init_from_622b.pt`: deterministic `EncoderV3ChunkAggNet` initialized from `#622b`.
  2. `v3_windows/`: compact `(N_mega, 2, 240, 1440)` fp16 `RawAudioWindowStore` + `item_to_slot.npy`.
  3. `v3_aspects/`: `(N_catalog, 8, 256)` fp16 `PreExtractedV3EmbeddingStore` aligned 1:1 with `v3_init_from_622b.pt`.

Deletes each HF audio tar immediately after decoding to keep disk usage bounded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.device import amp_device_type, is_tpu_device, is_xla_device, resolve_torch_device, tpu_sync, xla_sync
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, StereoMultiResFrontend
from eigenrhythm.encoder_v3 import EncoderV3ChunkAggNet, EncoderV3Config

HF_REPO = "hisamiii/eigenrhythm-cache"
TAR_PREFIXES = (
    "raw_audio_731",
    "raw_audio_788_netlabels",
    "wave3_pack/audio_shards",
    "wave3_vocal_boost/audio_shards",
    "wave4_expansion/audio_shards",
    "wave0_previews",
)
DEFAULT_MAX_WINDOWS = 8


def safe_cast_fp16(arr: np.ndarray, *, label: str) -> np.ndarray:
    """Cast to float16 and assert finiteness AFTER the fp16 cast (fail-closed on Inf/NaN overflow)."""
    src = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(src).all():
        raise RuntimeError(f"Non-finite fp32 values in {label} before fp16 cast")
    with np.errstate(over="ignore"):
        out = src.astype(np.float16)
    if not np.isfinite(out).all():
        bad = int((~np.isfinite(out)).sum())
        raise RuntimeError(f"fp16 overflow produced {bad} non-finite values in {label}")
    return out


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def decode_stereo_24k(raw_bytes: bytes, *, max_s: float | None = None) -> np.ndarray:
    """Decode audio bytes to `(2, T)` float32 stereo at 24 kHz (full-length by default; no silent 30s cap)."""
    max_samples = int(round(max_s * SAMPLE_RATE)) if (max_s is not None and max_s > 0.0) else None
    try:
        import soundfile as sf

        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        if wav.shape[1] == 1:
            wav = np.repeat(wav, 2, axis=1)
        elif wav.shape[1] > 2:
            wav = wav[:, :2]
        if sr != SAMPLE_RATE:
            raise ValueError(f"resample needed: {sr} != {SAMPLE_RATE}")
        if max_samples is not None:
            wav = wav[:max_samples]
        wav = wav.T  # (2, T)
        if not np.isfinite(wav).all():
            raise ValueError("non-finite samples in decoded audio")
        return np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            str(SAMPLE_RATE),
        ]
        if max_s is not None and max_s > 0.0:
            cmd.extend(["-t", f"{max_s:.2f}"])
        cmd.append("pipe:1")
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="replace").strip()[:200] if proc.stderr else "empty stdout"
            raise RuntimeError(f"Audio decode failed (ffmpeg rc={proc.returncode}): {err}")
        arr = np.frombuffer(proc.stdout, dtype=np.float32)
        n = (arr.size // 2) * 2
        if n == 0:
            raise RuntimeError("Audio decode produced 0 stereo samples")
        wav = arr[:n].reshape(-1, 2)
        if max_samples is not None:
            wav = wav[:max_samples]
        wav = wav.T
        if not np.isfinite(wav).all():
            raise RuntimeError("non-finite samples in decoded audio")
        return np.ascontiguousarray(wav, dtype=np.float32)


def slice_multi_windows(wav: np.ndarray, *, max_windows: int = DEFAULT_MAX_WINDOWS) -> tuple[np.ndarray, np.ndarray]:
    """Slice `(2, T)` 24 kHz waveform into `(W, 2, CHUNK_SAMPLES)` + `(W,)` bool mask spanning full track."""
    W = max(1, int(max_windows))
    T = int(wav.shape[1])
    out = np.zeros((W, 2, CHUNK_SAMPLES), dtype=np.float32)
    mask = np.zeros((W,), dtype=bool)
    if T <= 0:
        return out, mask
    if T <= CHUNK_SAMPLES:
        out[0, :, :T] = wav[:, :T]
        mask[0] = True
        return out, mask
    if W == 1:
        out[0, :, :CHUNK_SAMPLES] = wav[:, :CHUNK_SAMPLES]
        mask[0] = True
        return out, mask

    # Preserve exact 2-window layout for short/preview tracks (<= 2 chunks) and evenly cover full tracks.
    max_start = T - CHUNK_SAMPLES
    n_fit = max(2, min(W, int(np.ceil(T / float(CHUNK_SAMPLES)))))
    if T < int(18.0 * SAMPLE_RATE):
        n_fit = 1
    if n_fit == 1:
        out[0, :, :CHUNK_SAMPLES] = wav[:, :CHUNK_SAMPLES]
        mask[0] = True
        return out, mask
    starts = np.linspace(0, max_start, num=n_fit, dtype=np.int64)
    for j, s0 in enumerate(starts.tolist()):
        out[j, :, :CHUNK_SAMPLES] = wav[:, s0 : s0 + CHUNK_SAMPLES]
        mask[j] = True
    return out, mask


def slice_two_windows(wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible 2-window helper (prefer `slice_multi_windows` for full-length tracks)."""
    return slice_multi_windows(wav, max_windows=2)


def build_v3_init_ckpt(
    ckpt_622b: Path,
    out_path: Path,
    *,
    preset: str = "base",
    pool_cf_temperature: float = 3.0,
    seed: int = 42,
) -> tuple[EncoderV3ChunkAggNet, dict[str, Any]]:
    torch.manual_seed(int(seed))
    if preset == "base":
        enc_cfg = EncoderV3Config.from_622b_warmstart(
            pool_cf_temperature=float(pool_cf_temperature),
            grad_checkpoint=False,
        )
    else:
        enc_cfg = EncoderV3Config.tiny(pool_cf_temperature=float(pool_cf_temperature))
    encoder = EncoderV3ChunkAggNet(enc_cfg).eval()
    ws_info: dict[str, Any] | None = None
    if preset == "base":
        ws_info = encoder.load_from_encoder_v2_622b(str(ckpt_622b))
        if int(ws_info["loaded_tensors"]) < 450:
            raise RuntimeError(f"Expected ~460 loaded tensors from #622b, got {ws_info}")
    payload = {
        "encoder_state": encoder.state_dict(),
        "encoder_cfg": enc_cfg.to_dict(),
        "warmstart_info": ws_info,
        "source_622b": str(ckpt_622b),
        "seed": int(seed),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return encoder, ws_info or {}


def run_extraction(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    out_root = Path(args.out_dir)
    win_dir = out_root / "v3_windows"
    asp_dir = out_root / "v3_aspects"
    win_dir.mkdir(parents=True, exist_ok=True)
    asp_dir.mkdir(parents=True, exist_ok=True)

    v3_init_path = out_root / "v3_init_from_622b.pt"
    encoder, ws_info = build_v3_init_ckpt(
        Path(args.ckpt_622b),
        v3_init_path,
        preset=args.preset,
        pool_cf_temperature=args.pool_cf_temperature,
        seed=args.seed,
    )
    print(f"[extract_731] saved {v3_init_path} ws_info={ws_info}", flush=True)

    # Step-0 unit-norm fidelity gate: verify v_taste_direct preserves #622b cf_emb[:256] (cos >= 0.995)
    step0_td_cos = 1.0
    if args.preset == "base" and not args.synthetic_smoke:
        with torch.no_grad():
            g_probe = torch.Generator().manual_seed(int(args.seed) + 731)
            p_wf = torch.randn((4, 2, 240, 1440), generator=g_probe, dtype=torch.float32) * 0.1
            p_wa = torch.randn((4, 2, 1440, 4), generator=g_probe, dtype=torch.float32) * 0.1
            p_wm = torch.ones((4, 2), dtype=torch.bool)
            p_out = encoder.forward_windows(p_wf, p_wa, p_wm, include_cf=True)
            v_td = torch.nn.functional.normalize(p_out["aspects"][:, 7, :].float(), dim=-1)
            cf_ref = torch.nn.functional.normalize(p_out["cf_emb"].float()[:, : encoder.cfg.d_aspect], dim=-1)
            step0_td_cos = float((v_td * cf_ref).sum(dim=-1).mean().item())
        print(f"[extract_731] step0_taste_direct_cos(#622b, v3_init)={step0_td_cos:.6f}", flush=True)
        if not np.isfinite(step0_td_cos) or step0_td_cos < 0.995:
            raise RuntimeError(
                f"FAIL-CLOSED: step-0 v_taste_direct cosine {step0_td_cos:.6f} < 0.995 (EncoderV3 unit-norm regression!)"
            )

    dev = resolve_torch_device(args.device)
    is_xla = is_xla_device(dev)
    is_tpu = is_tpu_device(dev)
    amp_dev = amp_device_type(dev)
    use_bf16 = dev.type != "cpu"
    print(f"[extract_731] device={dev} is_xla={is_xla} use_bf16={use_bf16}", flush=True)

    encoder = encoder.to(dev).eval()
    frontend = StereoMultiResFrontend().eval()  # CPU fp32 (fast STFT/mel/CQT, avoids XLA complex STFT issues)

    if args.synthetic_smoke:
        n_catalog = 64
        unique_ids = np.arange(0, 32, dtype=np.int64)
        n_mega = int(unique_ids.size)
        item_to_slot = np.full((n_catalog,), -1, dtype=np.int32)
        item_to_slot[unique_ids] = np.arange(n_mega, dtype=np.int32)
        np.save(win_dir / "item_to_slot.npy", item_to_slot)

        wf_mm = np.lib.format.open_memmap(win_dir / "window_feats.npy", mode="w+", dtype=np.float16, shape=(n_mega, 2, 240, 1440))
        wa_mm = np.lib.format.open_memmap(win_dir / "window_aux.npy", mode="w+", dtype=np.float16, shape=(n_mega, 2, 1440, 4))
        wm_mm = np.lib.format.open_memmap(win_dir / "window_mask.npy", mode="w+", dtype=bool, shape=(n_mega, 2))
        asp_mm = np.lib.format.open_memmap(asp_dir / "aspects.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 8, encoder.cfg.d_aspect))
        arc_mm = np.lib.format.open_memmap(asp_dir / "arc_tokens.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 4, encoder.cfg.d_aspect))
        dyn_mm = np.lib.format.open_memmap(asp_dir / "dynamics_16.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 16))
        asp_mm[:] = 0
        arc_mm[:] = 0
        dyn_mm[:] = 0

        rng = np.random.default_rng(args.seed)
        bsz = max(1, int(args.batch_size))
        for s0 in range(0, n_mega, bsz):
            s1 = min(s0 + bsz, n_mega)
            n = s1 - s0
            wavs = torch.from_numpy((rng.standard_normal((n * 2, 2, CHUNK_SAMPLES)) * 0.1).astype(np.float32))
            with torch.no_grad():
                f_out, a_out = frontend(wavs)
            f_np = f_out.reshape(n, 2, 240, 1440).numpy()
            a_np = a_out.reshape(n, 2, 1440, 4).numpy()
            m_np = np.ones((n, 2), dtype=bool)
            wf_mm[s0:s1] = f_np.astype(np.float16)
            wa_mm[s0:s1] = a_np.astype(np.float16)
            wm_mm[s0:s1] = m_np

            wf_t = torch.from_numpy(f_np).to(dev)
            wa_t = torch.from_numpy(a_np).to(dev)
            wm_t = torch.from_numpy(m_np).to(dev)
            with torch.no_grad():
                out = encoder.forward_windows(wf_t, wa_t, wm_t, include_cf=True)
            ids = unique_ids[s0:s1]
            asp_mm[ids] = out["aspects"].float().cpu().numpy().astype(np.float16)
            arc_mm[ids] = out["arc_tokens"].float().cpu().numpy().astype(np.float16)
            dyn_mm[ids] = out["dynamics_16"].float().cpu().numpy().astype(np.float16)
        for mm in (wf_mm, wa_mm, wm_mm, asp_mm, arc_mm, dyn_mm):
            mm.flush()
        assert np.isfinite(asp_mm[unique_ids]).all()
        assert np.isfinite(wf_mm[:]).all()
        return {
            "status": "synthetic_smoke_ok",
            "n_mega": n_mega,
            "v3_init_ckpt": str(v3_init_path),
            "win_dir": str(win_dir),
            "asp_dir": str(asp_dir),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    # Real mode: load 141k track_ids + mega unique item_idx
    manifest = json.loads(Path(args.catalog_manifest).read_text(encoding="utf-8"))
    track_ids: list[str] = [str(x) for x in manifest["track_ids"]]
    n_catalog = len(track_ids)

    item_idx_arr = np.load(Path(args.mega_shard_dir) / "item_idx.npy", mmap_mode="r")
    unique_ids = np.unique(item_idx_arr).astype(np.int64)
    n_mega = int(unique_ids.size)
    print(f"[extract_731] catalog={n_catalog} mega_unique_items={n_mega}", flush=True)

    stem_to_item: dict[str, int] = {}
    item_to_slot = np.full((n_catalog,), -1, dtype=np.int32)
    for slot, iid in enumerate(unique_ids.tolist()):
        item_to_slot[iid] = slot
        stem_to_item[track_ids[iid]] = iid
    np.save(win_dir / "item_to_slot.npy", item_to_slot)

    max_windows = max(1, int(getattr(args, "max_windows", DEFAULT_MAX_WINDOWS)))
    max_decode_s_raw = float(getattr(args, "max_decode_s", 0.0))
    max_decode_s: float | None = max_decode_s_raw if max_decode_s_raw > 0.0 else None
    stream_batch = max(1, int(getattr(args, "stream_batch_size", 32)))

    # Preallocate memmaps
    wf_mm = np.lib.format.open_memmap(win_dir / "window_feats.npy", mode="w+", dtype=np.float16, shape=(n_mega, max_windows, 240, 1440))
    wa_mm = np.lib.format.open_memmap(win_dir / "window_aux.npy", mode="w+", dtype=np.float16, shape=(n_mega, max_windows, 1440, 4))
    wm_mm = np.lib.format.open_memmap(win_dir / "window_mask.npy", mode="w+", dtype=bool, shape=(n_mega, max_windows))
    asp_mm = np.lib.format.open_memmap(asp_dir / "aspects.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 8, encoder.cfg.d_aspect))
    arc_mm = np.lib.format.open_memmap(asp_dir / "arc_tokens.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 4, encoder.cfg.d_aspect))
    dyn_mm = np.lib.format.open_memmap(asp_dir / "dynamics_16.npy", mode="w+", dtype=np.float16, shape=(n_catalog, 16))
    asp_mm[:] = 0
    arc_mm[:] = 0
    dyn_mm[:] = 0

    lake_manifest = getattr(args, "lake_manifest", "")
    if lake_manifest:
        lm_doc = json.loads(Path(lake_manifest).read_text(encoding="utf-8"))
        tar_files = [str(t["tar_path"]) for t in lm_doc.get("tars", [])]
    else:
        from huggingface_hub import HfApi

        api = HfApi()
        all_files = api.list_repo_files(args.hf_repo, repo_type="dataset")
        tar_files = sorted(
            f for f in all_files if f.endswith(".tar") and any(f.startswith(p + "/") for p in TAR_PREFIXES)
        )
    from huggingface_hub import hf_hub_download
    if args.max_tars > 0:
        tar_files = tar_files[: int(args.max_tars)]
    print(f"[extract_731] streaming {len(tar_files)} HF audio tars from {args.hf_repo} (max_windows={max_windows}, max_decode_s={max_decode_s})", flush=True)

    bsz = max(1, int(args.batch_size))
    # Static-shape host buffers for zero-recompilation XLA forward
    wf_buf = np.zeros((bsz, max_windows, 240, 1440), dtype=np.float32)
    wa_buf = np.zeros((bsz, max_windows, 1440, 4), dtype=np.float32)
    wm_buf = np.zeros((bsz, max_windows), dtype=bool)
    pending_iids: list[int] = []
    seen_slots = np.zeros((n_mega,), dtype=bool)
    nonfinite_count = 0
    decode_errors = 0
    t_last_log = time.monotonic()

    def flush_batch() -> None:
        nonlocal nonfinite_count
        n = len(pending_iids)
        if n == 0:
            return
        if n < bsz:
            wf_buf[n:] = wf_buf[n - 1]
            wa_buf[n:] = wa_buf[n - 1]
            wm_buf[n:] = wm_buf[n - 1]

        wf_t = torch.from_numpy(wf_buf).to(dev)
        wa_t = torch.from_numpy(wa_buf).to(dev)
        wm_t = torch.from_numpy(wm_buf).to(dev)
        if use_bf16:
            wf_t = wf_t.to(dtype=torch.bfloat16)
            wa_t = wa_t.to(dtype=torch.bfloat16)
        ctx = torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16) if use_bf16 else torch.no_grad()
        with torch.no_grad(), ctx:
            out = encoder.forward_windows(wf_t, wa_t, wm_t, include_cf=True)
        if is_xla:
            xla_sync(wait=True)
        elif is_tpu:
            tpu_sync(wait=True)
        asp_np = out["aspects"][:n].float().cpu().numpy()
        arc_np = out["arc_tokens"][:n].float().cpu().numpy()
        dyn_np = out["dynamics_16"][:n].float().cpu().numpy()
        try:
            wf_f16 = safe_cast_fp16(wf_buf[:n], label=f"window_feats@{pending_iids[0]}")
            wa_f16 = safe_cast_fp16(wa_buf[:n], label=f"window_aux@{pending_iids[0]}")
            asp_f16 = safe_cast_fp16(asp_np, label=f"aspects@{pending_iids[0]}")
            arc_f16 = safe_cast_fp16(arc_np, label=f"arc_tokens@{pending_iids[0]}")
            dyn_f16 = safe_cast_fp16(dyn_np, label=f"dynamics_16@{pending_iids[0]}")
        except RuntimeError:
            nonfinite_count += 1
            raise

        for idx, iid in enumerate(pending_iids):
            slot = int(item_to_slot[iid])
            wf_mm[slot] = wf_f16[idx]
            wa_mm[slot] = wa_f16[idx]
            wm_mm[slot] = wm_buf[idx]
            asp_mm[iid] = asp_f16[idx]
            arc_mm[iid] = arc_f16[idx]
            dyn_mm[iid] = dyn_f16[idx]
            seen_slots[slot] = True
        pending_iids.clear()

    tmp_tar_dir = out_root / "_tmp_tars"
    tmp_tar_dir.mkdir(parents=True, exist_ok=True)
    decode_pool = ThreadPoolExecutor(max_workers=max(2, int(args.decode_workers)))
    dl_pool = ThreadPoolExecutor(max_workers=2)

    def _dl_one(rel: str) -> Path:
        local = hf_hub_download(
            args.hf_repo,
            rel,
            repo_type="dataset",
            local_dir=str(tmp_tar_dir),
            local_dir_use_symlinks=False,
        )
        return Path(local)

    # Prefetch next tar while processing current tar
    next_fut = dl_pool.submit(_dl_one, tar_files[0]) if tar_files else None
    try:
        for ti, rel in enumerate(tar_files):
            assert next_fut is not None
            tar_path = next_fut.result()
            next_fut = dl_pool.submit(_dl_one, tar_files[ti + 1]) if (ti + 1) < len(tar_files) else None

            def _decode_one(kv: tuple[int, bytes]) -> tuple[int, tuple[np.ndarray, np.ndarray] | None]:
                try:
                    return (kv[0], slice_multi_windows(decode_stereo_24k(kv[1], max_s=max_decode_s), max_windows=max_windows))
                except Exception:
                    return (kv[0], None)

            def _process_stream_batch(batch_items: list[tuple[int, bytes]]) -> None:
                nonlocal decode_errors
                if not batch_items:
                    return
                decoded_all = list(decode_pool.map(_decode_one, batch_items))
                decoded = []
                for iid_d, sl_d in decoded_all:
                    if sl_d is None or not bool(sl_d[1].any()):
                        decode_errors += 1
                        continue
                    decoded.append((iid_d, sl_d))
                if not decoded:
                    return
                wav_t = torch.from_numpy(np.concatenate([c[1][0] for c in decoded], axis=0))
                with torch.no_grad():
                    f_t, a_t = frontend(wav_t)
                f_np = f_t.reshape(len(decoded), max_windows, 240, 1440).numpy()
                a_np = a_t.reshape(len(decoded), max_windows, 1440, 4).numpy()
                for j, (iid, (_w, wm)) in enumerate(decoded):
                    pos = len(pending_iids)
                    wf_buf[pos] = f_np[j]
                    wa_buf[pos] = a_np[j]
                    wm_buf[pos] = wm
                    pending_iids.append(iid)
                    if len(pending_iids) == bsz:
                        flush_batch()

            # Stream tar members in bounded batches so host RAM never holds an entire tar + decoded audio.
            raw_batch: list[tuple[int, bytes]] = []
            with tarfile.open(tar_path, "r") as tf:
                for mem in tf:
                    if not mem.isfile():
                        continue
                    stem = Path(mem.name).stem
                    iid = stem_to_item.get(stem)
                    if iid is None:
                        continue
                    slot = int(item_to_slot[iid])
                    if seen_slots[slot]:
                        continue
                    fh = tf.extractfile(mem)
                    if fh is None:
                        continue
                    raw_batch.append((iid, fh.read()))
                    if len(raw_batch) >= stream_batch:
                        _process_stream_batch(raw_batch)
                        raw_batch.clear()
            if raw_batch:
                _process_stream_batch(raw_batch)
                raw_batch.clear()

            # Delete tar immediately after streaming all matching members
            try:
                tar_path.unlink(missing_ok=True)
            except OSError:
                pass

            now = time.monotonic()
            done_n = int(seen_slots.sum())
            if (now - t_last_log) >= 30.0 or (ti + 1) == len(tar_files):
                elapsed = max(1e-3, now - t0)
                print(
                    f"[extract_731] tar {ti + 1}/{len(tar_files)} done={done_n}/{n_mega} "
                    f"({100.0 * done_n / max(1, n_mega):.1f}%) rate={done_n / elapsed:.1f} trk/s elapsed={elapsed:.1f}s",
                    flush=True,
                )
                t_last_log = now

        flush_batch()
    finally:
        decode_pool.shutdown(wait=False)
        dl_pool.shutdown(wait=False)

    for mm in (wf_mm, wa_mm, wm_mm, asp_mm, arc_mm, dyn_mm):
        mm.flush()

    covered = int(seen_slots.sum())
    # Verify finite & nonzero on covered items
    cov_ids = unique_ids[seen_slots]
    asp_norms = np.linalg.norm(asp_mm[cov_ids].astype(np.float32), axis=-1) if cov_ids.size else np.zeros((0, 8))
    summary = {
        "status": "completed",
        "v3_init_ckpt": str(v3_init_path),
        "v3_init_sha256": sha256_file(v3_init_path),
        "win_dir": str(win_dir),
        "asp_dir": str(asp_dir),
        "n_catalog": n_catalog,
        "n_mega": n_mega,
        "covered": covered,
        "coverage_pct": round(100.0 * covered / max(1, n_mega), 4),
        "nonfinite_batches": nonfinite_count,
        "decode_errors": decode_errors,
        "max_windows": max_windows,
        "max_decode_s": max_decode_s,
        "stream_batch_size": stream_batch,
        "step0_taste_direct_cos": round(step0_td_cos, 6),
        "aspect_norm_min": float(asp_norms.min()) if asp_norms.size else 0.0,
        "aspect_norm_mean": float(asp_norms.mean()) if asp_norms.size else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_root / "extract_731_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if args.max_tars <= 0 and covered < n_mega:
        raise RuntimeError(f"Incomplete coverage: {covered}/{n_mega}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract #731 V3 aspects + compact windows on V6E1 TPU")
    ap.add_argument("--ckpt-622b", type=str, default="encoder_622b_best.pt")
    ap.add_argument("--catalog-manifest", type=str, default="embeddings_622b/manifest.json")
    ap.add_argument("--mega-shard-dir", type=str, default="wave0_mega_shards")
    ap.add_argument("--out-dir", type=str, default="v3_stores")
    ap.add_argument("--hf-repo", type=str, default=HF_REPO)
    ap.add_argument("--lake-manifest", type=str, default="", help="Optional JSON manifest from build_700k_lake_manifest.py")
    ap.add_argument("--max-windows", type=int, default=DEFAULT_MAX_WINDOWS, help="Number of 15s windows per full-length track")
    ap.add_argument("--max-decode-s", type=float, default=0.0, help="Optional max decode seconds (0 = full-length, no cap)")
    ap.add_argument("--stream-batch-size", type=int, default=32, help="Bounded tar-member streaming batch size")
    ap.add_argument("--preset", choices=("base", "tiny"), default="base")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--decode-workers", type=int, default=8)
    ap.add_argument("--pool-cf-temperature", type=float, default=3.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--max-tars", type=int, default=0)
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_extraction(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
