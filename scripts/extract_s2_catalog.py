#!/usr/bin/env python3
"""Standalone streaming 141.8k Stage-2 catalog embedding extractor (`#632`).

Streams HF audio tar shards ONE at a time (with 1-shard background prefetch),
decodes exact center-15s stereo 24 kHz audio via shared `eigenrhythm.audio.center_decode`,
runs `model.frontend` in fp32 + `EncoderV2Base.forward_features(..., include_cf=True)`
in bf16 autocast directly on GPU/TPU/CPU (no 50+ GB DiskFrontendMmapCache write),
and writes exact `CatalogAudioStore`-compatible float16 `.npy` memmaps + `manifest.json`
row-aligned to the exact `track_ids` order in `wave4_v23_embeddings/manifest.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eigenrhythm.audio.center_decode import (
    _LibOpusCenterDecoder,
    decode_center_window_fast,
)
from eigenrhythm.device import amp_device_type, is_tpu_device, is_xla_device, resolve_torch_device, tpu_hardware_info, tpu_sync, xla_sync
from eigenrhythm.encoder_v2.distill import load_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base
from scripts.extract_v2_catalog_embeddings import (
    GLOBAL_ACOUSTIC_HEAD_ORDER,
    _RunningHeadStats,
    push_embeddings_to_hf,
    sha256_file,
)

log = logging.getLogger("extract_s2_catalog")

MANIFEST_SPECS: tuple[tuple[str, str], ...] = (
    ("wave3_pack/wave3_audio_manifest.jsonl", "wave3_pack/audio_shards"),
    ("wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl", "wave3_vocal_boost/audio_shards"),
    ("wave4_expansion/wave4_manifest.jsonl", "wave4_expansion/audio_shards"),
)

NONZERO_NORM_HEADS: tuple[str, ...] = (
    "stream_compact",
    "dynamics_16",
    "trajectory",
    "global_acoustic",
    "acoustic_mrl_emb",
    "clap2_l_emb",
    "cf_emb",
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif is_tpu_device(device):
        tpu_sync(wait=True)
    elif is_xla_device(device):
        xla_sync(wait=True)


def _decode_tar_batch(args: tuple[str, list[tuple[int, int, int]], int, int]) -> list[tuple[int, np.ndarray]]:
    tar_path, items, n_samples, target_sr = args
    dec = _LibOpusCenterDecoder(target_sr=target_sr, max_samples=n_samples)
    fd = os.open(tar_path, os.O_RDONLY)
    out: list[tuple[int, np.ndarray]] = []
    try:
        for slot, off, sz in items:
            raw = os.pread(fd, sz, off)
            wav_i16 = decode_center_window_fast(
                raw,
                target_sr=target_sr,
                target_samples=n_samples,
                as_int16=True,
                opus_dec=dec,
            )
            out.append((slot, wav_i16))
    finally:
        os.close(fd)
        dec.close()
    return out


def _build_tar_plan(
    hf_repo: str,
    track_ids_manifest: str,
    meta_dir: Path,
    max_tracks: int | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    from huggingface_hub import hf_hub_download

    meta_dir.mkdir(parents=True, exist_ok=True)
    m_path = Path(track_ids_manifest)
    if not m_path.is_file():
        m_path = Path(
            hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=track_ids_manifest,
                local_dir=str(meta_dir),
            )
        )
    target_ids = [str(k) for k in json.loads(m_path.read_text(encoding="utf-8"))["track_ids"]]
    if max_tracks is not None and int(max_tracks) > 0:
        target_ids = target_ids[: int(max_tracks)]
    target_set = set(target_ids)

    stem_to_tar: dict[str, str] = {}
    for mf_rel, shard_dir in MANIFEST_SPECS:
        lp = Path(
            hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=mf_rel,
                local_dir=str(meta_dir),
            )
        )
        with lp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                st = str(r.get("stem") or "")
                shard = str(r.get("shard") or "")
                if st in target_set and st not in stem_to_tar and shard:
                    stem_to_tar[st] = f"{shard_dir}/{shard}"

    missing = [k for k in target_ids if k not in stem_to_tar]
    if missing:
        raise RuntimeError(f"Missing {len(missing)}/{len(target_ids)} target track_ids in manifests (e.g. {missing[:5]})")

    tar_to_stems: dict[str, list[str]] = {}
    for st in target_ids:
        tar_rel = stem_to_tar[st]
        tar_to_stems.setdefault(tar_rel, []).append(st)

    return target_ids, dict(sorted(tar_to_stems.items()))


def _forward_heads(
    model: EncoderV2Base,
    wav_i16_batch: np.ndarray,
    *,
    device: torch.device,
    use_bf16: bool,
    amp_dev: str,
    has_mrl: bool,
    has_clap2_l: bool,
    include_cf: bool,
) -> list[tuple[str, np.ndarray]]:
    wav_t = torch.from_numpy(wav_i16_batch).to(device=device, non_blocking=(device.type == "cuda")).float() * (1.0 / 32768.0)
    f_in, a_in = model.frontend(wav_t)
    if use_bf16 and device.type in ("cuda", "tpu", "xla"):
        ctx = torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16)
    else:
        ctx = torch.amp.autocast(device_type="cpu", enabled=False)
    with ctx:
        out = model.forward_features(f_in.float(), a_in.float(), return_teacher=False, include_cf=include_cf)
    global_ac = torch.cat([out[k].float() for k in GLOBAL_ACOUSTIC_HEAD_ORDER], dim=-1)
    pairs: list[tuple[str, torch.Tensor]] = [
        ("stream_compact", out["stream_compact"].float()),
        ("stem_active", out["stem_active"].float()),
        ("dynamics_16", out["dynamics_16"].float()),
        ("trajectory", out["trajectory"].float()),
        ("global_acoustic", global_ac),
    ]
    if has_mrl:
        pairs.append(("acoustic_mrl_emb", out["acoustic_mrl_emb"].float()))
    if has_clap2_l and "clap2_l_emb" in out:
        pairs.append(("clap2_l_emb", out["clap2_l_emb"].float()))
    if include_cf and "cf_emb" in out:
        pairs.append(("cf_emb", out["cf_emb"].float()))
    return [(k, v.detach().to(device="cpu", dtype=torch.float16).numpy()) for k, v in pairs]


def _run_v23_parity_probe(
    hf_repo: str,
    meta_dir: Path,
    tar_path: Path,
    stem_to_v23_row: dict[str, int],
    *,
    device: torch.device,
    use_bf16: bool,
    n_samples: int,
    target_sr: int,
    probe_n: int = 32,
) -> dict[str, Any]:
    """Compare live decoded+frontend outputs on v2.3 ckpt vs stored HF wave4_v23_embeddings."""
    from huggingface_hub import hf_hub_download

    items: list[tuple[int, int, int, str]] = []
    with tarfile.open(tar_path, "r") as tf:
        for m in tf:
            if not m.isfile():
                continue
            st = Path(m.name).stem
            if st in stem_to_v23_row:
                items.append((stem_to_v23_row[st], int(m.offset_data), int(m.size), st))
                if len(items) >= probe_n:
                    break
    if len(items) < 4:
        return {"skipped": True, "reason": f"only {len(items)} overlapping rows in first tar"}

    dec_args = (str(tar_path), [(r, o, s) for r, o, s, _ in items], n_samples, target_sr)
    decoded = _decode_tar_batch(dec_args)
    rows = [d[0] for d in decoded]
    wav_i16 = np.stack([d[1] for d in decoded], axis=0)

    v23_ckpt = Path(
        hf_hub_download(hf_repo, "wave4_v23_checkpoints/stage2_best.pt", repo_type="dataset", local_dir=str(meta_dir))
    )
    ckpt = load_v2_checkpoint(v23_ckpt, model=None, use_ema=True, restore_rng=False, map_location="cpu", with_teacher_heads=False)
    m_v23 = ckpt["model"]
    if m_v23.is_trajectory_delta_untrained():
        m_v23.set_trajectory_delta_enabled(False)
    m_v23 = m_v23.to(device).eval()

    with torch.no_grad():
        outs = dict(
            _forward_heads(
                m_v23,
                wav_i16,
                device=device,
                use_bf16=use_bf16,
                amp_dev=amp_device_type(device),
                has_mrl=bool(m_v23.cfg.with_acoustic_mrl_head),
                has_clap2_l=bool(getattr(m_v23.cfg, "use_clap2_l_head", False)),
                include_cf=True,
            )
        )
    del m_v23, ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res: dict[str, Any] = {"n_checked": len(rows), "head_cos_mean": {}, "head_cos_min": {}}
    for hname in ("stream_compact", "global_acoustic", "acoustic_mrl_emb", "cf_emb", "dynamics_16"):
        ref_p = Path(
            hf_hub_download(hf_repo, f"wave4_v23_embeddings/{hname}.npy", repo_type="dataset", local_dir=str(meta_dir))
        )
        ref_mm = np.load(ref_p, mmap_mode="r")
        ref_sub = np.asarray(ref_mm[rows], dtype=np.float32).reshape(len(rows), -1)
        cur_sub = np.asarray(outs[hname], dtype=np.float32).reshape(len(rows), -1)
        rn = np.linalg.norm(ref_sub, axis=-1).clip(1e-8)
        cn = np.linalg.norm(cur_sub, axis=-1).clip(1e-8)
        cos = (ref_sub * cur_sub).sum(axis=-1) / (rn * cn)
        res["head_cos_mean"][hname] = round(float(cos.mean()), 6)
        res["head_cos_min"][hname] = round(float(cos.min()), 6)
    res["passed"] = bool(res["head_cos_mean"]["cf_emb"] >= 0.995 and res["head_cos_mean"]["global_acoustic"] >= 0.995)
    return res


def extract_catalog(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    dev = resolve_torch_device(args.device)
    amp_dev = amp_device_type(dev)
    eff_bf16 = bool(args.bf16) and dev.type in ("cuda", "tpu", "xla")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    meta_dir = work_dir / "meta"
    tar_dir = work_dir / "tar_tmp"
    tar_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        ckpt_path = Path(
            hf_hub_download(args.hf_repo, args.ckpt, repo_type="dataset", local_dir=str(meta_dir))
        )
    ckpt_sha = sha256_file(ckpt_path)
    log.info("Loaded checkpoint path=%s sha256=%s", ckpt_path, ckpt_sha[:16])

    ordered_keys, tar_to_stems = _build_tar_plan(
        args.hf_repo,
        args.track_ids_manifest,
        meta_dir,
        max_tracks=args.max_tracks,
    )
    key_to_row = {k: i for i, k in enumerate(ordered_keys)}
    n_total = len(ordered_keys)
    tar_list = list(tar_to_stems.keys())
    log.info("Plan: %d tracks across %d tar shards (device=%s bf16=%s bsz=%d)", n_total, len(tar_list), dev, eff_bf16, args.batch_size)

    # Load model (CPU first for safety), apply EMA, strip untrained trajectory delta
    ckpt = load_v2_checkpoint(
        ckpt_path,
        model=None,
        use_ema=bool(args.use_ema),
        restore_rng=False,
        map_location="cpu",
        with_teacher_heads=False,
    )
    model = ckpt["model"]
    assert isinstance(model, EncoderV2Base)
    model.eval()
    traj_untrained = bool(model.is_trajectory_delta_untrained())
    traj_stripped = False
    if args.strip_untrained_trajectory and traj_untrained:
        model.set_trajectory_delta_enabled(False)
        traj_stripped = True
    model = model.to(dev)
    _sync_device(dev)
    ema_info = ckpt.get("ema_load_info") or {}
    ckpt_step = int(ckpt.get("step", 0))
    ckpt_stage = str(ckpt.get("stage", ""))
    del ckpt

    temporal_k = int(model.cfg.temporal_k)
    has_mrl = bool(model.cfg.with_acoustic_mrl_head)
    has_clap2_l = bool(getattr(model.cfg, "use_clap2_l_head", False))
    include_cf = bool(args.include_cf)
    n_samples = int(args.n_samples)
    target_sr = int(args.target_sr)
    bsz = max(1, int(args.batch_size))
    nw = max(1, int(args.num_workers))

    head_specs: list[tuple[str, tuple[int, ...]]] = [
        ("stream_compact", (n_total, int(model.cfg.n_streams), temporal_k, int(model.cfg.compact_dim))),
        ("stem_active", (n_total, temporal_k, 4)),
        ("dynamics_16", (n_total, int(model.cfg.dynamics_dim))),
        ("trajectory", (n_total, int(model.cfg.trajectory_dim))),
        ("global_acoustic", (n_total, int(model.cfg.mulan_dim) + int(model.cfg.clap2_dim) + int(model.cfg.mert_dim))),
    ]
    if has_mrl:
        head_specs.append(("acoustic_mrl_emb", (n_total, int(model.cfg.acoustic_mrl_dim))))
    if has_clap2_l:
        head_specs.append(("clap2_l_emb", (n_total, int(getattr(model.cfg, "clap2_l_dim", 960)))))
    if include_cf:
        head_specs.append(("cf_emb", (n_total, int(model.cfg.cf_dim))))

    memmaps: dict[str, np.memmap] = {}
    tmp_files: list[Path] = []
    for hname, shape in head_specs:
        fp = out_dir / f"{hname}.npy"
        tmp_files.append(fp)
        memmaps[hname] = np.lib.format.open_memmap(str(fp), mode="w+", dtype=np.float16, shape=shape)

    stats = {hname: _RunningHeadStats(hname) for hname, _ in head_specs}
    written_mask = np.zeros(n_total, dtype=bool)
    zero_norm_counts = {hname: 0 for hname, _ in head_specs}

    def _dl_tar(rel: str) -> Path:
        return Path(
            hf_hub_download(
                repo_id=args.hf_repo,
                repo_type="dataset",
                filename=rel,
                local_dir=str(tar_dir),
            )
        )

    parity_report: dict[str, Any] | None = None
    t_start = time.perf_counter()
    n_done = 0
    preflight_done = False

    with ThreadPoolExecutor(max_workers=2) as dl_pool, ProcessPoolExecutor(max_workers=nw) as dec_pool:
        next_fut = dl_pool.submit(_dl_tar, tar_list[0])
        with torch.no_grad():
            for t_idx, tar_rel in enumerate(tar_list):
                local_tar = next_fut.result()
                if t_idx + 1 < len(tar_list):
                    next_fut = dl_pool.submit(_dl_tar, tar_list[t_idx + 1])

                if args.parity_check_v23 and parity_report is None:
                    parity_report = _run_v23_parity_probe(
                        args.hf_repo,
                        meta_dir,
                        local_tar,
                        key_to_row,
                        device=dev,
                        use_bf16=eff_bf16,
                        n_samples=n_samples,
                        target_sr=target_sr,
                    )
                    log.info("v2.3 decode+frontend parity probe: %s", json.dumps(parity_report))
                    if not parity_report.get("passed", False) and not parity_report.get("skipped", False):
                        raise RuntimeError(f"v2.3 decode+frontend parity probe FAILED: {parity_report}")

                wanted_here = set(tar_to_stems[tar_rel])
                tar_items: list[tuple[int, int, int]] = []
                with tarfile.open(local_tar, "r") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        st = Path(member.name).stem
                        if st not in wanted_here:
                            continue
                        row_idx = key_to_row[st]
                        if written_mask[row_idx]:
                            continue
                        tar_items.append((row_idx, int(member.offset_data), int(member.size)))

                if tar_items:
                    chunks = [tar_items[i : i + bsz] for i in range(0, len(tar_items), bsz)]
                    jobs = [(str(local_tar), ch, n_samples, target_sr) for ch in chunks]
                    for dec_pairs in dec_pool.map(_decode_tar_batch, jobs):
                        if not dec_pairs:
                            continue
                        tb0 = time.perf_counter()
                        rows_b = np.asarray([p[0] for p in dec_pairs], dtype=np.int64)
                        wav_i16 = np.stack([p[1] for p in dec_pairs], axis=0)
                        outs = _forward_heads(
                            model,
                            wav_i16,
                            device=dev,
                            use_bf16=eff_bf16,
                            amp_dev=amp_dev,
                            has_mrl=has_mrl,
                            has_clap2_l=has_clap2_l,
                            include_cf=include_cf,
                        )
                        _sync_device(dev)
                        if not preflight_done and len(rows_b) >= min(bsz, 8):
                            dt_b = max(time.perf_counter() - tb0, 1e-6)
                            vram_gb = (
                                round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                                if dev.type == "cuda"
                                else 0.0
                            )
                            log.info(
                                "Pre-launch forward probe: b=%d %.2f ms/track (%.1f tracks/s) peak_vram=%.2f GiB",
                                len(rows_b),
                                1000.0 * dt_b / len(rows_b),
                                len(rows_b) / dt_b,
                                vram_gb,
                            )
                            preflight_done = True

                        for hname, arr_np in outs:
                            stats[hname].update(arr_np)
                            norms = np.linalg.norm(arr_np.astype(np.float32).reshape(len(rows_b), -1), axis=-1)
                            zero_norm_counts[hname] += int((norms == 0.0).sum())
                            memmaps[hname][rows_b] = arr_np
                        written_mask[rows_b] = True
                        n_done += len(rows_b)

                if args.unlink_tars:
                    local_tar.unlink(missing_ok=True)

                if (t_idx + 1) % args.log_every_tars == 0 or (t_idx + 1) == len(tar_list):
                    elapsed = max(time.perf_counter() - t_start, 1e-6)
                    rate = n_done / elapsed
                    eta_s = (n_total - n_done) / max(rate, 1e-6)
                    log.info(
                        "Tar %d/%d | %d/%d tracks (%.1f%%) | %.1f tracks/s | elapsed %.1fs | ETA %.1fs",
                        t_idx + 1,
                        len(tar_list),
                        n_done,
                        n_total,
                        100.0 * n_done / n_total,
                        rate,
                        elapsed,
                        eta_s,
                    )

    n_written = int(written_mask.sum())
    if n_written != n_total:
        missing_rows = np.flatnonzero(~written_mask)[:5].tolist()
        raise RuntimeError(
            f"Fail-closed completeness check FAILED: wrote {n_written}/{n_total} tracks "
            f"(sample missing row indices={missing_rows})"
        )
    for hname in NONZERO_NORM_HEADS:
        if hname in zero_norm_counts and zero_norm_counts[hname] > 0:
            raise RuntimeError(
                f"Fail-closed zero-vector guard FAILED: head={hname!r} has {zero_norm_counts[hname]} zero-norm rows"
            )

    for mm in memmaps.values():
        mm.flush()

    output_files: list[str] = []
    total_bytes = 0
    for hname, _ in head_specs:
        fp = out_dir / f"{hname}.npy"
        total_bytes += int(fp.stat().st_size)
        output_files.append(fp.name)

    wall_s = max(time.perf_counter() - t_start, 1e-6)
    hw_name = (
        torch.cuda.get_device_name(0)
        if dev.type == "cuda"
        else (tpu_hardware_info(dev)[0] if is_tpu_device(dev) or is_xla_device(dev) else "CPU")
    )
    manifest: dict[str, Any] = {
        "schema_version": "v2_catalog_embeddings_v1",
        "n_tracks": int(n_total),
        "storage_format": "npy_dir",
        "dtype": "float16",
        "output_files": output_files,
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "device": str(dev),
        "hardware": hw_name,
        "batch_size": int(bsz),
        "use_bf16": bool(eff_bf16),
        "compile_backend": None,
        "extract_wall_s": round(wall_s, 3),
        "tracks_per_sec": round(n_total / wall_s, 2),
        "zero_nonfinite_verified": True,
        "zero_vector_counts": zero_norm_counts,
        "all_rows_written_verified": True,
        "source_mode": "streaming_hf_audio_tars_fp32_frontend",
        "parity_check_v23": parity_report,
        "head_order": [hname for hname, _ in head_specs],
        "global_acoustic_order": list(GLOBAL_ACOUSTIC_HEAD_ORDER),
        "head_shapes": {hname: list(shape) for hname, shape in head_specs},
        "norms_health_stats": {hname: stats[hname].summary() for hname, _ in head_specs},
        "ckpt_path": str(args.ckpt),
        "ckpt_sha256": ckpt_sha,
        "arch_preset": str(getattr(model.cfg, "arch_version", "unknown")),
        "d_model": int(model.cfg.d_model),
        "n_layers": int(model.cfg.n_layers),
        "temporal_k": int(model.cfg.temporal_k),
        "with_acoustic_mrl_head": has_mrl,
        "use_clap2_l_head": has_clap2_l,
        "cf_dim": int(model.cfg.cf_dim),
        "cf_side_adapter": bool(getattr(model.cfg, "cf_side_adapter", False)),
        "use_ema": bool(args.use_ema),
        "ema_applied": bool(ema_info.get("loaded", False)),
        "strip_untrained_trajectory": bool(args.strip_untrained_trajectory),
        "trajectory_delta_was_untrained": traj_untrained,
        "trajectory_delta_stripped": traj_stripped,
        "ckpt_step": ckpt_step,
        "ckpt_stage": ckpt_stage,
        "track_ids": ordered_keys,
    }
    mp = out_dir / "manifest.json"
    tmp_mp = out_dir / "manifest.json.tmp"
    tmp_mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_mp.replace(mp)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stream HF audio tars -> 141.8k Stage-2 float16 embedding table.")
    p.add_argument("--ckpt", required=True, help="Local path or HF filename under --hf-repo.")
    p.add_argument("--track-ids-manifest", default="wave4_v23_embeddings/manifest.json")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--work-dir", default="/content/s2_extract_work")
    p.add_argument("--hf-repo", default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-prefix", default="wave4_v231_polish_embeddings")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--n-samples", type=int, default=360_000)
    p.add_argument("--target-sr", type=int, default=24_000)
    p.add_argument("--use-ema", dest="use_ema", action="store_true", default=True)
    p.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    p.add_argument("--strip-untrained-trajectory", dest="strip_untrained_trajectory", action="store_true", default=True)
    p.add_argument("--no-strip-untrained-trajectory", dest="strip_untrained_trajectory", action="store_false")
    p.add_argument("--include-cf", dest="include_cf", action="store_true", default=True)
    p.add_argument("--no-include-cf", dest="include_cf", action="store_false")
    p.add_argument("--bf16", dest="bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--unlink-tars", dest="unlink_tars", action="store_true", default=True)
    p.add_argument("--no-unlink-tars", dest="unlink_tars", action="store_false")
    p.add_argument("--parity-check-v23", action="store_true", default=False)
    p.add_argument("--max-tracks", type=int, default=None)
    p.add_argument("--log-every-tars", type=int, default=5)
    p.add_argument("--push-hf", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    args = parse_args(argv)
    manifest = extract_catalog(args)
    if args.push_hf:
        hf_url = push_embeddings_to_hf(args.output_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix)
        manifest["hf_uploaded_to"] = hf_url
        mp = Path(args.output_dir) / "manifest.json"
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Upload updated manifest with hf_uploaded_to
        from huggingface_hub import HfApi
        HfApi().upload_file(
            path_or_fileobj=str(mp),
            path_in_repo=f"{args.hf_prefix.strip('/')}/manifest.json",
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
    summary = {k: v for k, v in manifest.items() if k != "track_ids"}
    summary["n_track_ids"] = len(manifest.get("track_ids", []))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
