#!/usr/bin/env python3
"""One-command unified honest evaluation runner for `encoder_v2` and `encoder_v1` checkpoints (`#578`).

Evaluates a Stage-1 and/or Stage-2 checkpoint end-to-end across:
  - `bench_p6` (Pure-Audio 0%-CF, Stage-1 Cold, STRM Stage-2, strict 5-fold 0-play-artist)
  - `ug1k` (Cold, Ultra 5-40, Indie 41-500, Warm/R6, exact MBID/NFKD zero-leakage audit)
  - `MTT` (MagnaTagATune official 12/1/3 + unseen-artist ROC-AUC & PR-AUC)
  - `Spotify MPD` (strictly separated 0%-CF pure audio vs LB-CF cross-platform transfer)
  - `library.db` (strictly read-only `mode=ro`)
  - Disjoint-val calibrated `bits_per_play`, `bits_saved_vs_uniform`, `bits_saved_vs_pop`
  - Stage-1 vs Stage-2 non-forgetting check (`max_abs_diff == 0.0` on acoustic heads)

Usage:
  # Run on encoder_v1_base (using pre-extracted ROCm caches):
  PYTHONPATH=src .venv-rocm/bin/python scripts/eval_encoder_v2_suite.py \\
    --model-name encoder_v1_base_v12 \\
    --data-dir /home/q/Development/Projects/music-discovery/data \\
    --out-dir /home/q/Development/Projects/music-discovery/data/w3_interp_eval \\
    --stage1-ckpt /home/q/Development/Projects/music-discovery/data/phase7_v12/checkpoints/base_v12_s1.pt \\
    --stage2-ckpt /home/q/Development/Projects/music-discovery/data/phase7_v12/checkpoints/base_v12_s2.pt \\
    --p6-s1-emb-npz /home/q/Development/Projects/music-discovery/data/phase7_v12/emb_bench_p6_base_s1_rocm.npz \\
    --p6-s2-emb-npz /home/q/Development/Projects/music-discovery/data/phase7_v12/emb_bench_p6_base_s2_rocm.npz \\
    --ug1k-emb-npz /home/q/Development/Projects/music-discovery/data/phase7_v12/emb_ug1k_base_s2_rocm.npz \\
    --mtt-emb-npz /home/q/Development/Projects/music-discovery/data/phase7_v12/emb_mtt_base_s2_rocm.npz \\
    --personal-emb-npz /home/q/Development/Projects/music-discovery/data/phase7_v12/emb_personal_base_s2_rocm.npz

  # Run one-command on a new encoder_v2 checkpoint (auto-extracting missing caches on GPU):
  PYTHONPATH=src .venv-rocm/bin/python scripts/eval_encoder_v2_suite.py \\
    --model-name encoder_v2_base \\
    --stage1-ckpt /path/to/stage1_final.pt \\
    --stage2-ckpt /path/to/stage2_final.pt \\
    --extract-missing --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.academic_suite import load_mtt_official_split
from eigenrhythm.bench.v2_suite import (
    extract_catalog_embeddings_torch,
    load_encoder_checkpoint,
    run_encoder_v2_eval_suite,
)
from eigenrhythm.device import configure_cpu_threads
from eigenrhythm.model.data import load_store
from eigenrhythm.model.phase8_wave2 import resolve_data_dir

log = logging.getLogger("eval_encoder_v2_suite")


def _extract_catalog_from_sqlite_chunks(
    model,
    sqlite_path: Path,
    chunks_dir: Path,
    out_npz: Path,
    *,
    prefix: str,
    device: str,
    batch_size: int,
    short_pad_mode: str = "tile",
) -> Path:
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT track_id FROM catalog_tracks WHERE chunk_status = 'ok' ORDER BY track_id"
        ).fetchall()
    finally:
        con.close()
    keys = [f"track:{int(r[0])}" for r in rows]
    chunk_paths = [[chunks_dir / f"{prefix}{int(r[0]):06d}_{c}.opus" for c in range(3)] for r in rows]
    extract_catalog_embeddings_torch(
        model,
        keys,
        chunk_paths,
        out_npz=out_npz,
        device=device,
        batch_size=batch_size,
        short_pad_mode=short_pad_mode,
    )
    return out_npz


def _extract_mtt_cache(model, data_root: Path, out_npz: Path, *, device: str, batch_size: int) -> Path:
    mtt_dir = data_root / "academic_suite" / "mtt"
    ds = load_mtt_official_split(mtt_dir)
    chunk_paths = [[mtt_dir / "mp3" / rp] for rp in ds.rel_paths]
    raw = extract_catalog_embeddings_torch(model, ds.clip_ids, chunk_paths, out_npz=None, device=device, batch_size=batch_size)
    parts = [
        np.asarray(raw["mulan_emb"], dtype=np.float32)[:, 0],
        np.asarray(raw["clap2_emb"], dtype=np.float32)[:, 0],
        np.asarray(raw["cf_emb"], dtype=np.float32)[:, 0],
        np.asarray(raw["stream_mix"], dtype=np.float32)[:, 0],
    ]
    payload = {
        "clip_ids": np.asarray(ds.clip_ids),
        "mulan_emb": raw["mulan_emb"][:, 0],
        "clap2_emb": raw["clap2_emb"][:, 0],
        "cf_emb": raw["cf_emb"][:, 0],
        "stream_mix": raw["stream_mix"][:, 0],
        "stream_stems": raw["stream_stems"][:, 0].reshape(len(ds.clip_ids), -1),
    }
    if "mert_emb" in raw:
        parts.append(np.asarray(raw["mert_emb"], dtype=np.float32)[:, 0])
        payload["mert_emb"] = raw["mert_emb"][:, 0]
    cat = np.concatenate(parts, axis=1)
    cat = cat / np.maximum(np.linalg.norm(cat, axis=1, keepdims=True), 1e-8)
    payload["embeddings"] = cat.astype(np.float16)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    return out_npz


def _personal_chunk_stem(key: str) -> str:
    if ":" in key:
        kind, tail = key.split(":", 1)
        if tail.isdigit():
            prefix = {"candidate": "c", "track": "t"}.get(kind)
            if prefix is not None:
                return f"{prefix}{int(tail):06d}"
    return key


def _extract_personal_cache(model, data_root: Path, out_npz: Path, *, device: str, batch_size: int) -> Path:
    store = load_store(data_root / "embeddings")
    chunks_dir = data_root / "chunks"
    keys = [str(k) for k in store.keys]
    chunk_paths = [[chunks_dir / f"{_personal_chunk_stem(k)}_{c}.opus" for c in range(3)] for k in keys]
    extract_catalog_embeddings_torch(model, keys, chunk_paths, out_npz=out_npz, device=device, batch_size=batch_size)
    return out_npz


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified honest evaluation runner for encoder_v2 / encoder_v1 (#578)")
    p.add_argument("--model-name", default="encoder_v2_base")
    p.add_argument("--data-dir", default=None, help="Path to EigenRhythm data/ directory (defaults to resolved data dir)")
    p.add_argument("--out-dir", required=True, help="Output directory for JSON + markdown reports (never mutates data/bench_p6)")
    p.add_argument("--stage1-ckpt", default=None, help="Optional Stage-1 checkpoint (.pt)")
    p.add_argument("--stage2-ckpt", default=None, help="Optional Stage-2 checkpoint (.pt)")
    p.add_argument("--strict-non-forgetting", action="store_true", default=None, help="Fail loudly if Stage-1 vs Stage-2 acoustic max_abs_diff != 0.0")
    p.add_argument("--no-strict-non-forgetting", dest="strict_non_forgetting", action="store_false")
    p.add_argument("--use-ema", dest="use_ema", action="store_true", default=True, help="Load ema_state weights when available (default: True)")
    p.add_argument("--no-use-ema", dest="use_ema", action="store_false", help="Disable ema_state loading (use raw model_state)")
    p.add_argument("--strip-untrained-trajectory-delta", dest="strip_untrained_trajectory_delta", action="store_true", default=True, help="Zero untrained trajectory_delta noise at eval (default: True)")
    p.add_argument("--no-strip-untrained-trajectory-delta", dest="strip_untrained_trajectory_delta", action="store_false")
    p.add_argument("--short-pad-mode", default="tile", choices=("tile", "reflect", "zero"), help="Short-chunk (<15s) padding mode (default: tile)")
    p.add_argument("--p6-s1-emb-npz", default=None)
    p.add_argument("--p6-s2-emb-npz", default=None)
    p.add_argument("--ug1k-emb-npz", default=None)
    p.add_argument("--mtt-emb-npz", default=None)
    p.add_argument("--personal-emb-npz", default=None)
    p.add_argument("--extract-missing", action="store_true", help="Auto-extract missing catalog embedding caches from checkpoint(s)")
    p.add_argument("--suites", default="bench_p6,ug1k,mtt,spotify_mpd,personal", help="Comma-separated subset of suites")
    p.add_argument("--merge-existing", action="store_true", help="Merge updated suites into an existing eval JSON report")
    p.add_argument("--no-strm", action="store_true", help="Skip STRM Stage-2 reranker training/eval (fast Stage-1 check)")
    p.add_argument("--no-5fold", action="store_true", help="Skip strict 5-fold 0-play-artist eval")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    configure_cpu_threads()
    args = parse_args(argv)
    data_root = Path(args.data_dir) if args.data_dir else resolve_data_dir()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    s1_ckpt = Path(args.stage1_ckpt) if args.stage1_ckpt else None
    s2_ckpt = Path(args.stage2_ckpt) if args.stage2_ckpt else None
    p6_s1 = Path(args.p6_s1_emb_npz) if args.p6_s1_emb_npz else None
    p6_s2 = Path(args.p6_s2_emb_npz) if args.p6_s2_emb_npz else None
    ug_npz = Path(args.ug1k_emb_npz) if args.ug1k_emb_npz else None
    mtt_npz = Path(args.mtt_emb_npz) if args.mtt_emb_npz else None
    pers_npz = Path(args.personal_emb_npz) if args.personal_emb_npz else None

    if args.extract_missing:
        cache_dir = out_dir / "emb_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if p6_s1 is None and s1_ckpt is not None and ("bench_p6" in suites or "spotify_mpd" in suites):
            cand_p6_s1 = cache_dir / f"{args.model_name}_p6_s1.npz"
            if cand_p6_s1.exists():
                log.info("Reusing existing cache %s", cand_p6_s1)
                p6_s1 = cand_p6_s1
            else:
                m1, _ = load_encoder_checkpoint(
                    s1_ckpt,
                    device=device,
                    with_teacher_heads=False,
                    use_ema=args.use_ema,
                    strip_untrained_trajectory_delta=args.strip_untrained_trajectory_delta,
                )
                p6_s1 = _extract_catalog_from_sqlite_chunks(
                    m1, data_root / "bench_p6/corpus.sqlite", data_root / "bench_p6/chunks",
                    cand_p6_s1, prefix="b", device=device, batch_size=args.batch_size,
                    short_pad_mode=args.short_pad_mode,
                )
                del m1
        primary_ckpt = s2_ckpt or s1_ckpt
        if primary_ckpt is not None:
            cand_p6_s2 = cache_dir / f"{args.model_name}_p6_s2.npz"
            cand_ug = cache_dir / f"{args.model_name}_ug1k.npz"
            cand_mtt = cache_dir / f"{args.model_name}_mtt.npz"
            cand_pers = cache_dir / f"{args.model_name}_personal.npz"
            need_p6_s2 = p6_s2 is None and ("bench_p6" in suites or "spotify_mpd" in suites) and not cand_p6_s2.exists()
            need_ug = ug_npz is None and "ug1k" in suites and not cand_ug.exists()
            need_mtt = mtt_npz is None and "mtt" in suites and not cand_mtt.exists()
            need_pers = pers_npz is None and "personal" in suites and not cand_pers.exists()
            if p6_s2 is None and ("bench_p6" in suites or "spotify_mpd" in suites) and cand_p6_s2.exists():
                log.info("Reusing existing cache %s", cand_p6_s2)
                p6_s2 = cand_p6_s2
            if ug_npz is None and "ug1k" in suites and cand_ug.exists():
                log.info("Reusing existing cache %s", cand_ug)
                ug_npz = cand_ug
            if mtt_npz is None and "mtt" in suites and cand_mtt.exists():
                log.info("Reusing existing cache %s", cand_mtt)
                mtt_npz = cand_mtt
            if pers_npz is None and "personal" in suites and cand_pers.exists():
                log.info("Reusing existing cache %s", cand_pers)
                pers_npz = cand_pers
            if need_p6_s2 or need_ug or need_mtt or need_pers:
                mp, _ = load_encoder_checkpoint(
                    primary_ckpt,
                    device=device,
                    with_teacher_heads=False,
                    use_ema=args.use_ema,
                    strip_untrained_trajectory_delta=args.strip_untrained_trajectory_delta,
                )
                if need_p6_s2:
                    p6_s2 = _extract_catalog_from_sqlite_chunks(
                        mp, data_root / "bench_p6/corpus.sqlite", data_root / "bench_p6/chunks",
                        cand_p6_s2, prefix="b", device=device, batch_size=args.batch_size,
                        short_pad_mode=args.short_pad_mode,
                    )
                if need_ug:
                    ug_npz = _extract_catalog_from_sqlite_chunks(
                        mp, data_root / "bench_underground_1k/corpus.sqlite", data_root / "bench_underground_1k/chunks",
                        cand_ug, prefix="u", device=device, batch_size=args.batch_size,
                        short_pad_mode=args.short_pad_mode,
                    )
                if need_mtt:
                    mtt_npz = _extract_mtt_cache(mp, data_root, cand_mtt, device=device, batch_size=args.batch_size)
                if need_pers:
                    pers_npz = _extract_personal_cache(mp, data_root, cand_pers, device=device, batch_size=args.batch_size)
                del mp

    report = run_encoder_v2_eval_suite(
        data_root,
        out_dir,
        model_name=args.model_name,
        stage1_ckpt=s1_ckpt,
        stage2_ckpt=s2_ckpt,
        strict_non_forgetting=args.strict_non_forgetting,
        use_ema=args.use_ema,
        strip_untrained_trajectory_delta=args.strip_untrained_trajectory_delta,
        p6_s2_emb_npz=p6_s2,
        p6_s1_emb_npz=p6_s1,
        ug1k_emb_npz=ug_npz,
        mtt_emb_npz=mtt_npz,
        personal_emb_npz=pers_npz,
        suites=suites,
        run_strm=not args.no_strm,
        run_5fold=not args.no_5fold,
        n_boot=args.n_boot,
        device=device,
        seed=args.seed,
        merge_existing=args.merge_existing,
    )
    print(json.dumps({"artifacts": report["artifacts"], "elapsed_s": report["elapsed_s"], "non_forgetting": report["non_forgetting"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
