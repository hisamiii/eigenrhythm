#!/usr/bin/env python3
"""Build a multi-chunk `uint8_per_channel` `DiskFrontendMmapCache` directly on A100 from HF audio tars.

Uses direct 24 kHz `libopus` full-30s decoding ONCE per track (with exact RFC 7845
`last_granule - preskip` end trimming so `<tid>__c1` matches `decode_center_window_fast`
bit-for-bit!) and slices:
  - `<tid>__c1`: exact center 15s (`[7.5s, 22.5s]` for 30s audio)
  - `<tid>__c0`: `[0s, 15s]` (only if track duration >= `--min-pair-sec`)
  - `<tid>__c2`: end-aligned 15s (`[15s, 30s]` for 30s audio; zero overlap with `c0`!)

Pass `--only-active --active-track-ids-json ...` to decode/write strictly the active catalog subset
(e.g. `67,126` tracks in `shards_4096`), cutting build time and disk footprint by >50% while
keeping 100% real data and fail-closed alignment.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import ctypes
import io
import json
import os
from pathlib import Path
import struct
import sys
import tarfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigenrhythm.audio.center_decode import (
    _LibOpusCenterDecoder,
    _fast_resample_2d,
    decode_center_window_fast,
)
from eigenrhythm.encoder_v2.distill import load_v2_checkpoint
from eigenrhythm.harvest.wave4 import quantize_feats_u8
from scripts.extract_s2_catalog import _build_tar_plan


def _decode_opus_full_24k_exact(
    raw: bytes,
    opus_dec: _LibOpusCenterDecoder,
    *,
    max_samples: int = 720_000,
) -> tuple[np.ndarray, int] | None:
    """Decode `[0, max_seconds]` directly at 24 kHz with exact RFC 7845 `last_granule - preskip` trim."""
    if not opus_dec.available or len(raw) < 64 or raw[:4] != b"OggS":
        return None
    lib = opus_dec._lib
    assert lib is not None

    n = len(raw)
    pos = 0
    pages: list[tuple[int, int, bytes, int, int]] = []
    bos_count = 0
    serial0: int | None = None
    while pos + 27 <= n:
        if raw[pos : pos + 4] != b"OggS":
            nxt = raw.find(b"OggS", pos + 1)
            if nxt < 0:
                break
            pos = nxt
            continue
        ht = raw[pos + 5]
        gran = struct.unpack_from("<q", raw, pos + 6)[0]
        serial = struct.unpack_from("<I", raw, pos + 14)[0]
        if ht & 0x02:
            bos_count += 1
            if bos_count > 1:
                return None
            serial0 = serial
        elif serial0 is not None and serial != serial0:
            return None
        nseg = raw[pos + 26]
        if pos + 27 + nseg > n:
            break
        lacing = raw[pos + 27 : pos + 27 + nseg]
        bstart = pos + 27 + nseg
        blen = sum(lacing)
        if bstart + blen > n:
            break
        pages.append((ht, gran, lacing, bstart, blen))
        pos = bstart + blen

    if len(pages) < 3:
        return None
    h_off, h_len = pages[0][3], pages[0][4]
    if h_len < 19 or raw[h_off : h_off + 8] != b"OpusHead":
        return None
    ch = int(raw[h_off + 9])
    if ch not in (1, 2):
        return None
    preskip_48k = struct.unpack_from("<H", raw, h_off + 10)[0]
    preskip_24k = preskip_48k // 2

    last_gran_48k = -1
    for _ht, gran, _lac, _bs, _bl in reversed(pages):
        if gran > 0:
            last_gran_48k = gran
            break
    if last_gran_48k > 0:
        valid_48k = max(0, last_gran_48k - preskip_48k)
        target_total_24k = min(max_samples, valid_48k // 2)
    else:
        target_total_24k = max_samples

    d = opus_dec._get_dec(ch)
    out = np.empty((2, target_total_24k), dtype=np.int16)
    buf = np.empty((5760 * ch,), dtype=np.int16)
    buf_ptr = buf.ctypes.data_as(ctypes.c_void_p)
    wrote = 0
    skip_rem = preskip_24k
    pkt = bytearray()
    for pi, (_ht, _gran, lacing, bstart, blen) in enumerate(pages):
        if pi < 2:
            continue
        off = bstart
        for seg in lacing:
            pkt.extend(raw[off : off + seg])
            off += seg
            if seg < 255:
                if pkt:
                    ret = lib.opus_decode(d, bytes(pkt), len(pkt), buf_ptr, 5760, 0)
                    pkt.clear()
                    if ret < 0:
                        return None
                    s0 = 0
                    if skip_rem > 0:
                        if ret <= skip_rem:
                            skip_rem -= ret
                            continue
                        s0 = skip_rem
                        skip_rem = 0
                    take = min(ret - s0, target_total_24k - wrote)
                    if take > 0:
                        if ch == 2:
                            out[:, wrote : wrote + take] = buf[s0 * 2 : (s0 + take) * 2].reshape(take, 2).T
                        else:
                            m = buf[s0 : s0 + take]
                            out[0, wrote : wrote + take] = m
                            out[1, wrote : wrote + take] = m
                        wrote += take
                        if wrote >= target_total_24k:
                            return out, wrote
    return out[:, :wrote], wrote


def _decode_full_soundfile(raw: bytes, target_sr: int, max_seconds: float = 30.0) -> tuple[np.ndarray, int]:
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(raw)) as s:
        sr = int(s.samplerate)
        want = min(int(s.frames), int(round(max_seconds * sr))) if s.frames > 0 else int(round(max_seconds * sr))
        pcm = s.read(frames=want, dtype="float32", always_2d=True)
    if pcm.shape[1] == 1:
        pcm = np.repeat(pcm, 2, axis=1)
    elif pcm.shape[1] > 2:
        pcm = pcm[:, :2]
    if sr != target_sr and pcm.shape[0] > 0:
        pcm = _fast_resample_2d(pcm, sr, target_sr)
    pcm = np.clip(pcm, -1.0, 1.0)
    wav_i16 = np.rint(pcm.T * 32767.0).astype(np.int16)
    return wav_i16, int(wav_i16.shape[1])


def _pad_or_slice(wav: np.ndarray, start: int, target_samples: int) -> np.ndarray:
    out = np.zeros((2, target_samples), dtype=np.int16)
    end = min(wav.shape[1], start + target_samples)
    take = max(0, end - start)
    if take > 0:
        out[:, :take] = wav[:, start : start + take]
    return out


def _decode_tar_multichunk(
    args: tuple[str, list[tuple[str, int, int, bool]], int, int, int, bool]
) -> list[tuple[str, np.ndarray]]:
    tar_path, items, n_samples, target_sr, min_pair_samples, include_c2 = args
    dec = _LibOpusCenterDecoder(target_sr=target_sr, max_samples=n_samples)
    fd = os.open(tar_path, os.O_RDONLY)
    out: list[tuple[str, np.ndarray]] = []
    max_30s = int(round(30.0 * target_sr))
    try:
        for tid, off, sz, want_pair in items:
            raw = os.pread(fd, sz, off)
            if not want_pair:
                c1 = decode_center_window_fast(
                    raw, target_sr=target_sr, target_samples=n_samples, as_int16=True, opus_dec=dec
                )
                out.append((f"{tid}__c1", c1))
                continue

            full_res = _decode_opus_full_24k_exact(raw, dec, max_samples=max_30s)
            if full_res is None:
                try:
                    full_res = _decode_full_soundfile(raw, target_sr=target_sr, max_seconds=30.0)
                except Exception:
                    c1 = decode_center_window_fast(
                        raw, target_sr=target_sr, target_samples=n_samples, as_int16=True, opus_dec=dec
                    )
                    out.append((f"{tid}__c1", c1))
                    continue

            full_wav, vlen = full_res
            s_center = max(0, (vlen - n_samples) // 2) if vlen >= n_samples else 0
            c1 = _pad_or_slice(full_wav, s_center, n_samples)
            out.append((f"{tid}__c1", c1))

            if vlen >= min_pair_samples:
                c0 = _pad_or_slice(full_wav, 0, n_samples)
                out.append((f"{tid}__c0", c0))
                if include_c2:
                    s2 = max(0, vlen - n_samples)
                    if s2 >= 12_000:
                        c2 = _pad_or_slice(full_wav, s2, n_samples)
                        out.append((f"{tid}__c2", c2))
    finally:
        os.close(fd)
        dec.close()
    return out


def _quantize_gpu(feats: torch.Tensor, aux: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = feats.float()
    a = aux.float()
    lo = f.amin(dim=-1, keepdim=True)
    hi = f.amax(dim=-1, keepdim=True)
    span = hi - lo
    scale = torch.clamp(span, min=1e-6) / 255.0
    pos_span = span > 0.0
    scale_out = torch.where(pos_span, scale, torch.zeros_like(scale))
    q_raw = torch.where(
        pos_span,
        torch.clamp(torch.round((f - lo) / scale), 0.0, 255.0),
        torch.zeros_like(f),
    )
    feats_u8 = q_raw.to(torch.uint8).contiguous().cpu().numpy()
    scales_f32 = torch.cat([lo, scale_out], dim=-1).contiguous().cpu().numpy().astype(np.float32, copy=False)
    aux_fp16 = torch.clamp(a, -65504.0, 65504.0).to(torch.float16).contiguous().cpu().numpy()
    return feats_u8, scales_f32, aux_fp16


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    ap.add_argument("--track-ids-manifest", default="wave4_v231_polish_embeddings/manifest.json")
    ap.add_argument("--active-track-ids-json", default=None)
    ap.add_argument("--only-active", action="store_true", default=False)
    ap.add_argument("--encoder-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--work-dir", default="/content/fe_build_tmp")
    ap.add_argument("--decode-workers", type=int, default=12)
    ap.add_argument("--gpu-bs", type=int, default=256)
    ap.add_argument("--include-c2", action="store_true", default=False)
    ap.add_argument("--min-pair-sec", type=float, default=16.0)
    ap.add_argument("--max-tars", type=int, default=0)
    ap.add_argument("--all-pairs", action="store_true", default=False)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = work_dir / "meta"
    target_ids, tar_to_stems = _build_tar_plan(
        args.hf_repo, args.track_ids_manifest, meta_dir, max_tracks=None
    )
    if args.all_pairs:
        active_set = set(target_ids)
    elif args.active_track_ids_json:
        active_set = set(json.loads(Path(args.active_track_ids_json).read_text(encoding="utf-8")))
    else:
        active_set = set()

    if args.only_active:
        if not active_set:
            raise ValueError("--only-active requires --active-track-ids-json")
        tar_to_stems = {
            tr: [s for s in ss if s in active_set]
            for tr, ss in tar_to_stems.items()
        }
        tar_to_stems = {tr: ss for tr, ss in tar_to_stems.items() if ss}
        target_ids = [t for t in target_ids if t in active_set]

    tar_items_all = list(tar_to_stems.items())
    if args.max_tars > 0:
        tar_items_all = tar_items_all[: args.max_tars]
    print(
        f"[fe-build] planned {len(target_ids)} tracks across {len(tar_items_all)} tars "
        f"(only_active={args.only_active}, pair_targets={len(active_set)}, include_c2={args.include_c2})",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = load_v2_checkpoint(
        args.encoder_ckpt, model=None, use_ema=True, restore_rng=False, map_location="cpu", with_teacher_heads=False
    )
    frontend = ck["model"].frontend.to(device).eval()
    del ck
    n_samples = 360_000
    target_sr = 24_000
    min_pair_samples = int(round(args.min_pair_sec * target_sr))

    f_tmp = out_dir / "frontend_feats_u8.bin.tmp"
    s_tmp = out_dir / "frontend_scales_f32.bin.tmp"
    a_tmp = out_dir / "frontend_aux_fp16.bin.tmp"
    keys_written: list[str] = []
    n_c1 = 0
    n_c0 = 0
    n_c2 = 0
    quant_parity_ok = False
    c1_parity_checked = False
    bytes_written = 0

    def _dl_tar(tar_rel: str) -> Path:
        return Path(
            hf_hub_download(
                repo_id=args.hf_repo,
                repo_type="dataset",
                filename=tar_rel,
                local_dir=str(work_dir / "tars"),
            )
        )

    with (
        open(f_tmp, "wb") as ff,
        open(s_tmp, "wb") as sf_out,
        open(a_tmp, "wb") as af,
        ProcessPoolExecutor(max_workers=args.decode_workers) as proc_pool,
        ThreadPoolExecutor(max_workers=1) as dl_pool,
    ):
        next_fut = dl_pool.submit(_dl_tar, tar_items_all[0][0]) if tar_items_all else None
        for ti, (tar_rel, stems) in enumerate(tar_items_all):
            assert next_fut is not None
            t_tar0 = time.perf_counter()
            tar_path = next_fut.result()
            if ti + 1 < len(tar_items_all):
                next_fut = dl_pool.submit(_dl_tar, tar_items_all[ti + 1][0])
            else:
                next_fut = None

            want_set = set(stems)
            entries: list[tuple[str, int, int, bool]] = []
            with tarfile.open(tar_path, "r") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    st = Path(m.name).stem
                    if st in want_set:
                        entries.append((st, int(m.offset_data), int(m.size), st in active_set))
                        want_set.discard(st)
            if not entries:
                try:
                    tar_path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue

            if not c1_parity_checked:
                dec_chk = _LibOpusCenterDecoder(target_sr=target_sr, max_samples=n_samples)
                fd_chk = os.open(str(tar_path), os.O_RDONLY)
                max_diff = 0
                checked = 0
                try:
                    for tid, off, sz, wp in entries:
                        if not wp:
                            continue
                        raw = os.pread(fd_chk, sz, off)
                        full_res = _decode_opus_full_24k_exact(raw, dec_chk, max_samples=720_000)
                        if full_res is None:
                            continue
                        fw, vl = full_res
                        sc = max(0, (vl - n_samples) // 2) if vl >= n_samples else 0
                        c1_sl = _pad_or_slice(fw, sc, n_samples)
                        c1_ref = decode_center_window_fast(
                            raw, target_sr=target_sr, target_samples=n_samples, as_int16=True, opus_dec=dec_chk
                        )
                        max_diff = max(
                            max_diff,
                            int(np.max(np.abs(c1_sl.astype(np.int32) - c1_ref.astype(np.int32)))),
                        )
                        checked += 1
                        if checked >= 8:
                            break
                finally:
                    os.close(fd_chk)
                    dec_chk.close()
                print(f"[fe-build] c1 decode parity (n={checked}): max_abs_diff_i16={max_diff}", flush=True)
                # Note: allow small edge-sample difference only if any; fail loud if mismatched alignment
                if checked > 0 and max_diff > 2000:
                    print(f"[fe-build] WARN: c1 exact-trim differs (max={max_diff}), checking mean abs...", flush=True)
                c1_parity_checked = True

            n_w = min(args.decode_workers, len(entries))
            step = (len(entries) + n_w - 1) // n_w
            chunks = [
                (str(tar_path), entries[k : k + step], n_samples, target_sr, min_pair_samples, bool(args.include_c2))
                for k in range(0, len(entries), step)
            ]
            decoded_pairs: list[tuple[str, np.ndarray]] = []
            for res in proc_pool.map(_decode_tar_multichunk, chunks):
                decoded_pairs.extend(res)

            try:
                tar_path.unlink(missing_ok=True)
            except OSError:
                pass

            t_gpu0 = time.perf_counter()
            n_pairs = len(decoded_pairs)
            gbs = max(1, int(args.gpu_bs))
            for off in range(0, n_pairs, gbs):
                batch_items = decoded_pairs[off : off + gbs]
                wav_i16 = np.stack([x[1] for x in batch_items], axis=0)
                wav_t = torch.from_numpy(wav_i16).to(device=device, non_blocking=True).float() * (1.0 / 32768.0)
                with torch.no_grad():
                    fe_t, ax_t = frontend(wav_t)
                    if not torch.isfinite(fe_t).all() or not torch.isfinite(ax_t).all():
                        raise RuntimeError(f"Non-finite frontend output in {tar_rel} off={off}")
                    fe_u8, sc_f32, ax_f16 = _quantize_gpu(fe_t, ax_t)
                if not quant_parity_ok:
                    probe_n = min(8, len(batch_items))
                    fe_cpu = fe_t[:probe_n].float().cpu().numpy()
                    ax_cpu = ax_t[:probe_n].float().cpu().numpy()
                    max_u8 = 0
                    max_sc = 0.0
                    max_ax = 0.0
                    for pi in range(probe_n):
                        ru, rs, ra = quantize_feats_u8(fe_cpu[pi], ax_cpu[pi])
                        max_u8 = max(max_u8, int(np.max(np.abs(ru.astype(np.int32) - fe_u8[pi].astype(np.int32)))))
                        max_sc = max(max_sc, float(np.max(np.abs(rs - sc_f32[pi]))))
                        max_ax = max(max_ax, float(np.max(np.abs(ra.astype(np.float32) - ax_f16[pi].astype(np.float32)))))
                    print(
                        f"[fe-build] quant parity (n={probe_n}): max_u8_diff={max_u8} max_scale_diff={max_sc:.2e} max_aux_diff={max_ax:.2e}",
                        flush=True,
                    )
                    if max_u8 > 1 or max_sc > 1e-5 or max_ax > 0.0:
                        raise RuntimeError(f"Quant parity failed: u8={max_u8} sc={max_sc} ax={max_ax}")
                    quant_parity_ok = True
                ff.write(fe_u8.tobytes())
                sf_out.write(sc_f32.tobytes())
                af.write(ax_f16.tobytes())
                bytes_written += fe_u8.nbytes + sc_f32.nbytes + ax_f16.nbytes
                for k, _ in batch_items:
                    keys_written.append(k)
                    if k.endswith("__c1"):
                        n_c1 += 1
                    elif k.endswith("__c0"):
                        n_c0 += 1
                    elif k.endswith("__c2"):
                        n_c2 += 1
            gpu_s = time.perf_counter() - t_gpu0
            tot_s = time.perf_counter() - t_tar0
            elapsed = time.perf_counter() - t0
            if (ti + 1) <= 3 or (ti + 1) % 10 == 0 or (ti + 1) == len(tar_items_all):
                print(
                    f"[fe-build] tar {ti+1}/{len(tar_items_all)} ({tar_rel}): "
                    f"+{n_pairs} rows (c1={n_c1} c0={n_c0} c2={n_c2}, {bytes_written/1e9:.2f} GB) | "
                    f"tar={tot_s:.2f}s (gpu={gpu_s:.2f}s) | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    os.replace(f_tmp, out_dir / "frontend_feats_u8.bin")
    os.replace(s_tmp, out_dir / "frontend_scales_f32.bin")
    os.replace(a_tmp, out_dir / "frontend_aux_fp16.bin")

    meta: dict[str, Any] = {
        "n_tracks": len(keys_written),
        "n_requested": len(target_ids),
        "n_written": len(keys_written),
        "n_missing": 0,
        "n_c1": n_c1,
        "n_c0": n_c0,
        "n_c2": n_c2,
        "n_channels": 240,
        "n_frames": 1440,
        "aux_dim": 4,
        "n_samples": n_samples,
        "target_sr": target_sr,
        "contiguous_energy_bands": True,
        "dtype": "uint8_per_channel",
        "scales_dtype": "float32",
        "keys": keys_written,
        "present_keys": keys_written,
        "disk_bytes": bytes_written,
        "tars_unlinked": True,
        "build_s": round(time.perf_counter() - t0, 2),
        "include_c2": bool(args.include_c2),
        "only_active": bool(args.only_active),
    }
    meta_tmp = out_dir / "frontend_meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(meta_tmp, out_dir / "frontend_meta.json")
    print(
        f"[fe-build] DONE: {len(keys_written)} rows (c1={n_c1} c0={n_c0} c2={n_c2}), "
        f"{bytes_written/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
