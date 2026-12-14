#!/usr/bin/env python3
"""CLI for the Tier-2 sealed external academic and cold-start benchmark suite (#546).

Supports:
  - `prepare-mpd`: build sealed disjoint Spotify MPD cold-start split
  - `extract-mtt`: extract frozen embeddings on official MagnaTagATune 12/1/3 audio
    (`clap2`, `mulan`, or any `--encoder-onnx` model for `encoder_v1`/`encoder_v2`)
  - `probe-audio`: run frozen-embedding linear probes (ROC-AUC / PR-AUC + hard gates)
    on MagnaTagATune or MTG-Jamendo split-0, with `--embeddings-npz` / `--encoder-onnx`
  - `eval-coldstart`: run the sealed Spotify MPD cold-start discovery ruler wired
    through `eval_harness.py` hard gates, with optional `--embeddings-npz` plugin
  - `run-all`: run both Axis 1 and Axis 2 and save a consolidated JSON summary

Local CPU (`nice -n 19`) and local ROCm GPU (`.venv-rocm`) only. Zero Colab usage.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Allow direct execution without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from eigenrhythm.bench.academic_suite import (  # noqa: E402
    AudioProbeDataset,
    DEFAULT_MPD_DISJOINT_REPO,
    build_sealed_spotify_mpd_split,
    evaluate_audio_linear_probe,
    extract_embeddings_from_onnx,
    load_embeddings_npz,
    load_jamendo_excluded_ids,
    load_jamendo_split0,
    load_mtt_official_split,
    load_wave3_blocklist_ro,
    run_external_coldstart_suite,
)
from eigenrhythm.model.phase8_wave2 import pick_torch_device, resolve_data_dir  # noqa: E402

log = logging.getLogger("academic_suite_cli")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _decode_mono_windows(
    audio_path: Path,
    *,
    sample_rate: int,
    window_sec: float,
    n_windows: int,
    target_rms_dbfs: float = -16.0,
) -> np.ndarray:
    """Decode mono float32 windows `(n_windows, int(sample_rate * window_sec))` via ffmpeg."""
    win_samples = int(round(float(sample_rate) * float(window_sec)))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        wav = np.frombuffer(raw, dtype=np.float32).copy()
    except Exception:  # noqa: BLE001
        wav = np.zeros(win_samples, dtype=np.float32)

    if wav.size < 16:
        return np.zeros((max(int(n_windows), 1), win_samples), dtype=np.float32)

    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    target_rms = 10.0 ** (float(target_rms_dbfs) / 20.0)
    if rms > 1e-6:
        wav = np.clip(wav * min(target_rms / rms, 10.0), -1.0, 1.0)

    k = max(int(n_windows), 1)
    if wav.size <= win_samples:
        padded = np.zeros(win_samples, dtype=np.float32)
        padded[: wav.size] = wav
        return np.repeat(padded[None, :], k, axis=0)

    if k == 1:
        s0 = max(0, (wav.size - win_samples) // 2)
        return wav[s0 : s0 + win_samples][None, :].astype(np.float32)

    starts = np.linspace(0, wav.size - win_samples, k, dtype=np.int64)
    return np.stack([wav[int(s) : int(s) + win_samples] for s in starts], axis=0).astype(np.float32)


def _extract_mtt_teacher_gpu(
    ds: AudioProbeDataset,
    mtt_dir: Path,
    out_npz: Path,
    *,
    encoder: str,
    batch_size: int = 32,
    n_windows: int = 2,
    workers: int = 8,
) -> dict[str, Any]:
    """Extract frozen `clap2` or `mulan` embeddings on local ROCm/CUDA GPU or CPU."""
    from torch.nn.utils.rnn import pad_sequence

    dev = pick_torch_device(prefer_gpu=True)
    use_amp = dev.type == "cuda"
    t0 = time.perf_counter()
    mp3_root = mtt_dir / "mp3"
    paths = [mp3_root / rp for rp in ds.rel_paths]
    n_total = len(paths)

    if encoder == "clap2":
        import open_clip

        sr, win_sec = 32_000, 10.0
        model_id = "laion/clap2-large-audioxl-s1B"
        model, pre_raw = open_clip.create_model_from_pretrained(f"hf-hub:{model_id}")
        pre = pre_raw() if callable(pre_raw) else pre_raw
        model = model.to(dev).eval()
    elif encoder == "mulan":
        from muq import MuQMuLan

        sr, win_sec = 24_000, 10.0
        model_id = "OpenMuQ/MuQ-MuLan-large"
        model = MuQMuLan.from_pretrained(model_id).to(dev).eval()
        pre = None
    else:
        raise ValueError(f"Unsupported teacher encoder '{encoder}'; expected 'clap2' or 'mulan'")

    embs_chunks: list[np.ndarray] = []
    log.info(
        "Extracting %s (%s) on %s for %d MTT clips (bs=%d, windows=%d)...",
        encoder,
        model_id,
        dev,
        n_total,
        batch_size,
        n_windows,
    )

    def _prep_clip(p: Path) -> Any:
        wins = _decode_mono_windows(p, sample_rate=sr, window_sec=win_sec, n_windows=n_windows)
        if encoder == "clap2":
            return [pre((torch.from_numpy(w).unsqueeze(0), sr)) for w in wins]
        return wins

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for b0 in range(0, n_total, max(1, int(batch_size))):
            b_paths = paths[b0 : b0 + batch_size]
            nb = len(b_paths)
            decoded = list(pool.map(_prep_clip, b_paths))
            with torch.no_grad():
                if encoder == "clap2":
                    flat_items = [it for clip_items in decoded for it in clip_items]
                    batch_dict = {
                        k: pad_sequence([x[k] for x in flat_items], batch_first=True).to(dev, non_blocking=True)
                        for k in flat_items[0]
                    }
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            z = model.encode_audio(batch_dict, normalize=True).float()
                    else:
                        z = model.encode_audio(batch_dict, normalize=True).float()
                else:
                    flat_w = np.concatenate(decoded, axis=0)  # (nb * n_windows, T)
                    wt = torch.from_numpy(flat_w).to(dev, non_blocking=True)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            z = model(wavs=wt).float()
                    else:
                        z = model(wavs=wt).float()

            z_np = z.detach().cpu().numpy().reshape(nb, n_windows, -1).mean(axis=1)
            norms = np.linalg.norm(z_np, axis=1, keepdims=True)
            z_np = (z_np / np.maximum(norms, 1e-8)).astype(np.float32)
            embs_chunks.append(z_np)

            done = min(b0 + nb, n_total)
            if done % (batch_size * 25) == 0 or done == n_total:
                elapsed = time.perf_counter() - t0
                log.info(
                    "  [%s] %d/%d clips (%.1f%%) | %.1f clips/s | elapsed %.1fs",
                    encoder,
                    done,
                    n_total,
                    100.0 * done / max(n_total, 1),
                    done / max(elapsed, 1e-6),
                    elapsed,
                )

    embs = np.vstack(embs_chunks).astype(np.float32)
    assert np.all(np.isfinite(embs)), f"Non-finite embeddings produced by {encoder}"
    wall_s = time.perf_counter() - t0
    meta = {
        "encoder": encoder,
        "model_id": model_id,
        "device": str(dev),
        "n_clips": int(n_total),
        "dim": int(embs.shape[1]),
        "n_windows": int(n_windows),
        "window_sec": float(win_sec),
        "sample_rate": int(sr),
        "wall_seconds": round(wall_s, 2),
        "clips_per_sec": round(n_total / max(wall_s, 1e-6), 2),
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(f".tmp_{out_npz.name}")
    np.savez(
        tmp,
        clip_ids=np.asarray(ds.clip_ids),
        embeddings=embs.astype(np.float16),
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    os.replace(tmp, out_npz)
    return meta


def _load_audio_dataset(args: argparse.Namespace, data_dir: Path) -> tuple[AudioProbeDataset, Path]:
    bl = load_wave3_blocklist_ro(data_dir)
    if args.dataset == "magnatagatune":
        mtt_dir = Path(args.mtt_dir) if args.mtt_dir else (data_dir / "academic_suite" / "mtt")
        ds = load_mtt_official_split(mtt_dir, check_audio_exists=not args.skip_audio_check, blocklist=bl)
        return ds, mtt_dir / "mp3"
    if args.dataset == "jamendo_top50":
        jdir = Path(args.jamendo_dir) if args.jamendo_dir else (data_dir / "academic_suite" / "jamendo")
        excl_t, excl_a = load_jamendo_excluded_ids(data_dir)
        ds = load_jamendo_split0(
            jdir,
            exclude_track_ids=excl_t,
            exclude_artist_ids=excl_a,
            check_audio_exists=not args.skip_audio_check,
        )
        return ds, jdir / "audio"
    raise ValueError(f"Unknown dataset: {args.dataset}")


def cmd_prepare_mpd(args: argparse.Namespace) -> dict[str, Any]:
    dd = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (dd / "academic_suite" / "spotify_mpd_sealed")
    rep = build_sealed_spotify_mpd_split(
        dd,
        out_dir,
        n_slices=args.n_slices,
        min_artists=args.min_artists,
        min_tracks=args.min_tracks,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        hf_repo=args.hf_repo,
    )
    print(json.dumps(rep, indent=2))
    return rep


def cmd_extract_mtt(args: argparse.Namespace) -> dict[str, Any]:
    dd = resolve_data_dir(args.data_dir)
    mtt_dir = Path(args.mtt_dir) if args.mtt_dir else (dd / "academic_suite" / "mtt")
    bl = load_wave3_blocklist_ro(dd)
    ds = load_mtt_official_split(mtt_dir, check_audio_exists=True, blocklist=bl)
    emb_dir = dd / "academic_suite" / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"dataset_audit": ds.audit, "split_hashes": ds.split_hashes, "extracted": {}}
    if args.encoder_onnx:
        name = args.model_name or Path(args.encoder_onnx).stem
        out_npz = Path(args.out_npz) if args.out_npz else (emb_dir / f"mtt_{name}_{args.onnx_output}.npz")
        n_lim = int(args.max_clips) if args.max_clips and args.max_clips > 0 else len(ds.clip_ids)
        _, meta = extract_embeddings_from_onnx(
            args.encoder_onnx,
            mtt_dir / "mp3",
            ds.rel_paths[:n_lim],
            ds.clip_ids[:n_lim],
            out_npz,
            output_name=args.onnx_output,
            n_chunks=args.n_windows,
            batch_size=args.batch_size,
            frontend_ckpt=args.frontend_ckpt,
            allow_untrained_frontend=args.allow_untrained_frontend,
        )
        summary["extracted"][name] = meta
    else:
        for enc in args.encoders:
            out_npz = emb_dir / f"mtt_{enc}.npz"
            if out_npz.exists() and not args.force:
                log.info("Skipping existing %s (use --force to overwrite)", out_npz)
                summary["extracted"][enc] = {"cached": str(out_npz)}
                continue
            summary["extracted"][enc] = _extract_mtt_teacher_gpu(
                ds,
                mtt_dir,
                out_npz,
                encoder=enc,
                batch_size=args.batch_size,
                n_windows=args.n_windows,
                workers=args.workers,
            )

    _atomic_write_json(dd / "academic_suite" / "mtt_extract_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def cmd_probe_audio(args: argparse.Namespace) -> dict[str, Any]:
    dd = resolve_data_dir(args.data_dir)
    ds, audio_dir = _load_audio_dataset(args, dd)
    emb_dir = dd / "academic_suite" / "embeddings"
    dev = str(pick_torch_device(prefer_gpu=not args.cpu_only))

    targets: list[tuple[str, Path, str | None]] = []
    if args.encoder_onnx:
        name = args.model_name or Path(args.encoder_onnx).stem
        out_npz = emb_dir / f"{ds.name}_{name}_{args.onnx_output}.npz"
        extract_embeddings_from_onnx(
            args.encoder_onnx,
            audio_dir,
            ds.rel_paths,
            ds.clip_ids,
            out_npz,
            output_name=args.onnx_output,
            n_chunks=args.n_windows,
            batch_size=args.batch_size,
            frontend_ckpt=args.frontend_ckpt,
            allow_untrained_frontend=args.allow_untrained_frontend,
        )
        targets.append((f"{name}:{args.onnx_output}", out_npz, "embeddings"))
    if args.embeddings_npz:
        for spec in args.embeddings_npz:
            if "=" in spec:
                label, pstr = spec.split("=", 1)
            else:
                pstr = spec
                label = Path(pstr).stem
            targets.append((label, Path(pstr), args.emb_key))

    if not targets:
        # Auto-discover cached baseline embeddings for this dataset
        for name, fname in (
            ("clap2_l", "mtt_clap2.npz"),
            ("mulan_large", "mtt_mulan.npz"),
            ("mert_330m", "mtt_mert.npz"),
        ):
            fp = emb_dir / fname
            if fp.exists():
                targets.append((name, fp, None))

    if not targets:
        raise FileNotFoundError(
            f"No embeddings found under {emb_dir}. Run `extract-mtt` or pass --embeddings-npz / --encoder-onnx."
        )

    probe_results: list[dict[str, Any]] = []
    for label, npz_p, ekey in targets:
        X, keep, meta = load_embeddings_npz(npz_p, ds.clip_ids, emb_key=ekey, allow_subset=args.allow_subset)
        if np.all(keep):
            tr, va, te, Y, art_ids_eff = ds.train_idx, ds.val_idx, ds.test_idx, ds.labels, ds.artist_ids
        else:
            old_to_new = np.full(len(ds.clip_ids), -1, dtype=np.int64)
            old_to_new[np.flatnonzero(keep)] = np.arange(int(keep.sum()), dtype=np.int64)
            tr = old_to_new[ds.train_idx]
            va = old_to_new[ds.val_idx]
            te = old_to_new[ds.test_idx]
            tr, va, te = tr[tr >= 0], va[va >= 0], te[te >= 0]
            Y = ds.labels[keep]
            art_ids_eff = [ds.artist_ids[i] for i in np.flatnonzero(keep)]

        res = evaluate_audio_linear_probe(
            X,
            Y,
            tr,
            va,
            te,
            model_name=label,
            artist_ids=art_ids_eff,
            probe_type=args.probe_type,
            n_boot=args.n_boot,
            n_null=args.n_null,
            device=dev,
            enforce_gates=True,
        )
        res["embedding_meta"] = meta
        probe_results.append(res)

    # Optional multi-encoder concatenation probe when >=2 cached teachers exist
    if len(targets) >= 2 and not args.no_concat and not args.embeddings_npz and not args.encoder_onnx:
        mats = []
        ok_all = True
        for _, npz_p, ekey in targets:
            Xm, km, _ = load_embeddings_npz(npz_p, ds.clip_ids, emb_key=ekey, allow_subset=False)
            if not np.all(km):
                ok_all = False
                break
            mats.append(Xm)
        if ok_all:
            X_cat = np.concatenate(mats, axis=1)
            cat_name = "+".join(lbl for lbl, _, _ in targets)
            res_cat = evaluate_audio_linear_probe(
                X_cat,
                ds.labels,
                ds.train_idx,
                ds.val_idx,
                ds.test_idx,
                model_name=cat_name,
                artist_ids=ds.artist_ids,
                probe_type=args.probe_type,
                n_boot=args.n_boot,
                n_null=args.n_null,
                device=dev,
                enforce_gates=True,
            )
            probe_results.append(res_cat)

    out_payload = {
        "benchmark": ds.name,
        "audit": ds.audit,
        "split_hashes": ds.split_hashes,
        "results": probe_results,
    }
    out_json = Path(args.out_json) if args.out_json else (dd / "academic_suite" / f"results_probe_{ds.name}.json")
    _atomic_write_json(out_json, out_payload)
    print(json.dumps(out_payload, indent=2))
    return out_payload


def cmd_eval_coldstart(args: argparse.Namespace) -> dict[str, Any]:
    dd = resolve_data_dir(args.data_dir)
    sdir = Path(args.split_dir) if args.split_dir else (dd / "academic_suite" / "spotify_mpd_sealed")
    dev = "cpu" if args.cpu_only else str(pick_torch_device(prefer_gpu=True))
    res = run_external_coldstart_suite(
        sdir,
        dd,
        device=dev,
        extra_embeddings_npz=args.embeddings_npz,
        extra_emb_key=args.emb_key,
        extra_name=args.model_name or "plugin_emb",
        include_train_pop=not args.no_train_pop,
        epochs=args.epochs,
        n_boot=args.n_boot,
    )
    out_json = Path(args.out_json) if args.out_json else (dd / "academic_suite" / "results_coldstart_mpd.json")
    _atomic_write_json(out_json, res)
    print(json.dumps(res, indent=2))
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="EigenRhythm Tier-2 Academic & Cold-Start Benchmark Suite (#546)")
    ap.add_argument("--data-dir", default=None, help="Explicit data directory override (default: auto-resolved)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mpd = sub.add_parser("prepare-mpd", help="Build sealed disjoint Spotify MPD cold-start split")
    p_mpd.add_argument("--out-dir", default=None)
    p_mpd.add_argument("--hf-repo", default=DEFAULT_MPD_DISJOINT_REPO)
    p_mpd.add_argument("--n-slices", type=int, default=40)
    p_mpd.add_argument("--min-artists", type=int, default=8)
    p_mpd.add_argument("--min-tracks", type=int, default=10)
    p_mpd.add_argument("--n-train", type=int, default=1500)
    p_mpd.add_argument("--n-val", type=int, default=500)
    p_mpd.add_argument("--n-test", type=int, default=1000)

    p_ext = sub.add_parser("extract-mtt", help="Extract frozen embeddings on MagnaTagATune audio")
    p_ext.add_argument("--mtt-dir", default=None)
    p_ext.add_argument("--encoders", nargs="+", default=["clap2", "mulan"])
    p_ext.add_argument("--encoder-onnx", default=None, help="Plugin ONNX path for encoder_v1/encoder_v2")
    p_ext.add_argument("--onnx-output", default="mulan_emb", help="ONNX output tensor (mulan_emb/cf_emb/stream_compact/concat)")
    p_ext.add_argument("--frontend-ckpt", default=None, help="Checkpoint/.npz with trained frontend.feat_norm weights for (feats, aux_stats) ONNX")
    p_ext.add_argument("--allow-untrained-frontend", action="store_true", help="Allow untrained StereoMultiResFrontend (smoke tests only)")
    p_ext.add_argument("--model-name", default=None)
    p_ext.add_argument("--out-npz", default=None)
    p_ext.add_argument("--batch-size", type=int, default=32)
    p_ext.add_argument("--n-windows", type=int, default=1)
    p_ext.add_argument("--workers", type=int, default=8)
    p_ext.add_argument("--max-clips", type=int, default=0, help="Optional cap for smoke checks (0 = all)")
    p_ext.add_argument("--force", action="store_true")

    p_pr = sub.add_parser("probe-audio", help="Run frozen-embedding audio linear probes")
    p_pr.add_argument("--dataset", choices=["magnatagatune", "jamendo_top50"], default="magnatagatune")
    p_pr.add_argument("--mtt-dir", default=None)
    p_pr.add_argument("--jamendo-dir", default=None)
    p_pr.add_argument("--skip-audio-check", action="store_true")
    p_pr.add_argument("--embeddings-npz", nargs="*", default=None, help="Plugin NPZ paths (optional name=path)")
    p_pr.add_argument("--emb-key", default=None, help="Explicit key inside --embeddings-npz (or 'concat')")
    p_pr.add_argument("--encoder-onnx", default=None, help="Plugin ONNX path for encoder_v1/encoder_v2")
    p_pr.add_argument("--onnx-output", default="mulan_emb")
    p_pr.add_argument("--frontend-ckpt", default=None, help="Checkpoint/.npz with trained frontend.feat_norm weights for (feats, aux_stats) ONNX")
    p_pr.add_argument("--allow-untrained-frontend", action="store_true", help="Allow untrained StereoMultiResFrontend (smoke tests only)")
    p_pr.add_argument("--model-name", default=None)
    p_pr.add_argument("--n-windows", type=int, default=1)
    p_pr.add_argument("--batch-size", type=int, default=16)
    p_pr.add_argument("--probe-type", choices=["logistic", "ridge"], default="logistic")
    p_pr.add_argument("--n-boot", type=int, default=200)
    p_pr.add_argument("--n-null", type=int, default=3)
    p_pr.add_argument("--allow-subset", action="store_true")
    p_pr.add_argument("--no-concat", action="store_true")
    p_pr.add_argument("--cpu-only", action="store_true")
    p_pr.add_argument("--out-json", default=None)

    p_cs = sub.add_parser("eval-coldstart", help="Run sealed Spotify MPD external cold-start ruler")
    p_cs.add_argument("--split-dir", default=None)
    p_cs.add_argument("--embeddings-npz", default=None, help="Optional catalog plugin embeddings NPZ")
    p_cs.add_argument("--emb-key", default=None)
    p_cs.add_argument("--model-name", default="plugin_emb")
    p_cs.add_argument("--epochs", type=int, default=24)
    p_cs.add_argument("--n-boot", type=int, default=200)
    p_cs.add_argument("--no-train-pop", action="store_true", help="Ablate Stage-2 without external-train popularity")
    p_cs.add_argument("--cpu-only", action="store_true")
    p_cs.add_argument("--out-json", default=None)

    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare-mpd":
        cmd_prepare_mpd(args)
    elif args.cmd == "extract-mtt":
        cmd_extract_mtt(args)
    elif args.cmd == "probe-audio":
        cmd_probe_audio(args)
    elif args.cmd == "eval-coldstart":
        cmd_eval_coldstart(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
