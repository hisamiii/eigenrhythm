#!/usr/bin/env python3
"""Run Phase 7c (#545) 10k-100k-Track / 1k-User Needle-in-a-Haystack Benchmark.

Reuses all already-cached embeddings for `encoder_v2_base` and `encoder_v1_base`
(`v1.2`), optionally extracts missing distractor shards (`wave3_vocal_boost` +
read-only downloaded clean `wave3_pack` audio shards) on local GPU, enforces
Hard Gate 1 (zero leakage) and Hard Gate 2 (zero non-finite embeddings), and
writes structured JSON to `data/needle_100k/needle_100k_benchmark.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from eigenrhythm.bench.needle_100k import (
    TrackRecord,
    assert_needle_zero_leakage,
    evaluate_model_needle_scaling,
    extract_tar_shards_embeddings_torch,
    filter_clean_distractors,
    load_bench_p6_splits,
    load_blocklist_sets,
    load_jsonl_manifest_records,
    load_mtt_records,
    load_personal_records,
    load_source_embeddings,
    load_sqlite_catalog_records,
    load_ug1k_splits,
)
from eigenrhythm.bench.v2_suite import load_encoder_checkpoint


def resolve_data_dir(explicit: str | None = None) -> Path:
    """Resolve `data/` directory (supports git worktrees sharing main repo `data/`)."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    local_data = REPO_ROOT / "data"
    if (local_data / "bench_p6").exists():
        return local_data
    main_data = Path("/home/q/Development/Projects/music-discovery/data")
    if main_data.exists():
        return main_data
    return local_data


def _download_wave3_audio_shards_ro(
    *,
    cache_dir: Path,
    n_shards: int,
    repo_id: str = "hisamiii/eigenrhythm-cache",
) -> list[Path]:
    """Read-only download of `wave3_pack/audio_shards/wave3_audio_XXX.tar` from HF."""
    from huggingface_hub import hf_hub_download

    out_paths: list[Path] = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(int(n_shards)):
        fname = f"wave3_audio_{idx:03d}.tar"
        local_dst = cache_dir / fname
        if local_dst.exists() and local_dst.stat().st_size > 0:
            out_paths.append(local_dst)
            continue
        remote_path = f"wave3_pack/audio_shards/{fname}"
        print(f"[hf-ro] downloading {remote_path} -> {cache_dir}", flush=True)
        dl = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=remote_path,
            local_dir=str(cache_dir.parent.parent),
        )
        p = Path(dl)
        out_paths.append(local_dst if local_dst.exists() else p)
    return out_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 7c (#545) 10k-100k Needle-in-a-Haystack Benchmark")
    p.add_argument("--data-dir", default=None, help="Path to data/ root (auto-detects main repo data/)")
    p.add_argument("--out-dir", default=None, help="Output directory (default: <data-dir>/needle_100k)")
    p.add_argument("--benchmarks", default="bench_p6,ug1k", help="Comma-separated benchmarks: bench_p6,ug1k")
    p.add_argument("--scales", default="10247,25000,50000,75000,100000", help="Comma-separated haystack sizes")
    p.add_argument("--coarse-k", default="500,1000,2000", help="Comma-separated MRL-64 coarse shortlist sizes")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device for extraction & scoring")
    p.add_argument("--batch-size", type=int, default=64, help="Chunk batch size for GPU extraction")
    p.add_argument("--n-chunks", type=int, default=3, help="10s chunks per 30s tar-shard track (1 or 3)")
    p.add_argument("--num-workers", type=int, default=8, help="Decode worker threads for tar extraction")
    p.add_argument("--extract-vocal-boost", action="store_true", help="Extract wave3_vocal_boost shards if missing")
    p.add_argument("--wave3-shards", type=int, default=0, help="Number of wave3_audio shards (0..106) to fetch RO & extract")
    p.add_argument("--extract-only", action="store_true", help="Only extract missing distractor caches, then exit")
    p.add_argument("--n-latency-users", type=int, default=100, help="Users timed for CPU single-query latency")
    p.add_argument("--seed", type=int, default=7, help="Random seed")
    return p.parse_args(argv)


def _extract_distractor_cache_if_needed(
    *,
    ckpt_path: Path,
    tar_paths: list[Path],
    manifest_jsonl: Path,
    out_npz: Path,
    device: str,
    batch_size: int,
    n_chunks: int,
    num_workers: int,
    label: str,
) -> dict[str, Any]:
    if out_npz.exists() and out_npz.stat().st_size > 0:
        print(f"[cache] reusing existing {label}: {out_npz}", flush=True)
        return {"out_npz": str(out_npz), "reused": True}
    print(f"[extract] loading {ckpt_path.name} for {label} ({len(tar_paths)} shards, n_chunks={n_chunks})...", flush=True)
    model, meta = load_encoder_checkpoint(ckpt_path, device=device, with_teacher_heads=False)
    res = extract_tar_shards_embeddings_torch(
        model,
        tar_paths,
        manifest_jsonl,
        out_npz=out_npz,
        device=device,
        batch_size=batch_size,
        n_chunks=n_chunks,
        num_workers=num_workers,
        use_amp=(device == "cuda"),
    )
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"[extract] finished {label}: {res}", flush=True)
    res["reused"] = False
    res["ckpt_meta"] = {"family": meta["family"], "stage": meta["stage"], "step": meta["step"]}
    return res


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()
    data_root = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (data_root / "needle_100k")
    emb_dir = out_dir / "emb_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False

    v2_ckpt = data_root / "wave3_v2_checkpoints" / "stage2_final.pt"
    v1_ckpt = data_root / "phase7_v12" / "checkpoints" / "base_v12_s2.pt"

    extraction_log: dict[str, Any] = {}

    # 1. Optional GPU extraction of wave3_vocal_boost (10 local shards, 9,462 clean tracks)
    vb_dir = data_root / "wave3_vocal_boost"
    vb_manifest = vb_dir / "wave3_vocal_boost_manifest.jsonl"
    vb_tars = sorted((vb_dir / "audio_shards").glob("wave3_vocal_boost_*.tar"))
    vb_v2_npz = emb_dir / f"encoder_v2_base_vocal_boost_c{args.n_chunks}.npz"
    vb_v1_npz = emb_dir / f"encoder_v1_base_v12_vocal_boost_c{args.n_chunks}.npz"

    if args.extract_vocal_boost and vb_tars and vb_manifest.exists():
        extraction_log["v2_vocal_boost"] = _extract_distractor_cache_if_needed(
            ckpt_path=v2_ckpt,
            tar_paths=vb_tars,
            manifest_jsonl=vb_manifest,
            out_npz=vb_v2_npz,
            device=device,
            batch_size=args.batch_size,
            n_chunks=args.n_chunks,
            num_workers=args.num_workers,
            label="encoder_v2_base vocal_boost",
        )
        extraction_log["v1_vocal_boost"] = _extract_distractor_cache_if_needed(
            ckpt_path=v1_ckpt,
            tar_paths=vb_tars,
            manifest_jsonl=vb_manifest,
            out_npz=vb_v1_npz,
            device=device,
            batch_size=args.batch_size,
            n_chunks=args.n_chunks,
            num_workers=args.num_workers,
            label="encoder_v1_base v1.2 vocal_boost",
        )

    # 2. Optional read-only HF download & GPU extraction of wave3_audio shards (to hit 100,000 tracks)
    w3_manifest = data_root / "wave3_dataprep" / "wave3_audio_manifest.jsonl"
    w3_v2_npz = emb_dir / f"encoder_v2_base_wave3_s{args.wave3_shards}_c{args.n_chunks}.npz"
    w3_v1_npz = emb_dir / f"encoder_v1_base_v12_wave3_s{args.wave3_shards}_c{args.n_chunks}.npz"
    if args.wave3_shards > 0 and w3_manifest.exists():
        w3_shard_dir = out_dir / "wave3_pack" / "audio_shards"
        w3_tars = _download_wave3_audio_shards_ro(cache_dir=w3_shard_dir, n_shards=args.wave3_shards)
        extraction_log["v2_wave3_audio"] = _extract_distractor_cache_if_needed(
            ckpt_path=v2_ckpt,
            tar_paths=w3_tars,
            manifest_jsonl=w3_manifest,
            out_npz=w3_v2_npz,
            device=device,
            batch_size=args.batch_size,
            n_chunks=args.n_chunks,
            num_workers=args.num_workers,
            label=f"encoder_v2_base wave3 ({args.wave3_shards} shards)",
        )
        extraction_log["v1_wave3_audio"] = _extract_distractor_cache_if_needed(
            ckpt_path=v1_ckpt,
            tar_paths=w3_tars,
            manifest_jsonl=w3_manifest,
            out_npz=w3_v1_npz,
            device=device,
            batch_size=args.batch_size,
            n_chunks=args.n_chunks,
            num_workers=args.num_workers,
            label=f"encoder_v1_base v1.2 wave3 ({args.wave3_shards} shards)",
        )

    if args.extract_only:
        print(json.dumps({"extraction_log": extraction_log}, indent=2), flush=True)
        return 0

    # 3. Load all cached source embeddings for BOTH models (with Gate 2 finite checks)
    print("[load] loading cached source embeddings for encoder_v2_base and v1.2...", flush=True)
    v2_sources: dict[str, dict[str, Any]] = {
        "bench_p6": load_source_embeddings(data_root / "eval_v2_base" / "emb_cache" / "encoder_v2_base_p6_s2.npz", label="v2:bench_p6"),
        "ug1k": load_source_embeddings(data_root / "eval_v2_base" / "emb_cache" / "encoder_v2_base_ug1k.npz", label="v2:ug1k"),
        "personal": load_source_embeddings(data_root / "eval_v2_base" / "emb_cache" / "encoder_v2_base_personal.npz", label="v2:personal"),
        "mtt": load_source_embeddings(data_root / "eval_v2_base" / "emb_cache" / "encoder_v2_base_mtt.npz", label="v2:mtt"),
    }
    v1_sources: dict[str, dict[str, Any]] = {
        "bench_p6": load_source_embeddings(data_root / "phase7_v12" / "emb_bench_p6_base_s2_rocm.npz", label="v1:bench_p6"),
        "ug1k": load_source_embeddings(data_root / "phase7_v12" / "emb_ug1k_base_s2_rocm.npz", label="v1:ug1k"),
        "personal": load_source_embeddings(data_root / "phase7_v12" / "emb_personal_base_s2_rocm.npz", label="v1:personal"),
        "mtt": load_source_embeddings(data_root / "phase7_v12" / "emb_mtt_base_s2_rocm.npz", label="v1:mtt"),
    }

    if vb_v2_npz.exists() and vb_v1_npz.exists():
        v2_sources["vocal_boost"] = load_source_embeddings(vb_v2_npz, label="v2:vocal_boost")
        v1_sources["vocal_boost"] = load_source_embeddings(vb_v1_npz, label="v1:vocal_boost")
    if args.wave3_shards > 0 and w3_v2_npz.exists() and w3_v1_npz.exists():
        v2_sources["wave3_audio"] = load_source_embeddings(w3_v2_npz, label="v2:wave3_audio")
        v1_sources["wave3_audio"] = load_source_embeddings(w3_v1_npz, label="v1:wave3_audio")

    # Verify exact apples-to-apples key alignment across every source
    for src_name in v2_sources:
        if v2_sources[src_name]["keys"] != v1_sources[src_name]["keys"]:
            raise RuntimeError(f"Key mismatch between encoder_v2_base and v1.2 on source {src_name!r}")

    # 4. Load read-only metadata records for zero-leakage Gate 1 auditing
    print("[meta] loading read-only catalog metadata & wave3_blocklist.json...", flush=True)
    records_by_source: dict[str, list[TrackRecord]] = {
        "bench_p6": load_sqlite_catalog_records(data_root / "bench_p6" / "corpus.sqlite", "bench_p6"),
        "ug1k": load_sqlite_catalog_records(data_root / "bench_underground_1k" / "corpus.sqlite", "ug1k"),
        "personal": load_personal_records(data_root / "library.db", v2_sources["personal"]["keys"]),
        "mtt": load_mtt_records(data_root / "academic_suite" / "mtt" / "clip_info_final.csv", v2_sources["mtt"]["keys"]),
    }
    if "vocal_boost" in v2_sources:
        records_by_source["vocal_boost"] = load_jsonl_manifest_records(
            vb_manifest, "vocal_boost", keys_order=v2_sources["vocal_boost"]["keys"]
        )
    if "wave3_audio" in v2_sources:
        records_by_source["wave3_audio"] = load_jsonl_manifest_records(
            w3_manifest, "wave3_audio", keys_order=v2_sources["wave3_audio"]["keys"]
        )

    for src_name, recs in records_by_source.items():
        if len(recs) != len(v2_sources[src_name]["keys"]):
            raise RuntimeError(f"Record/embedding length mismatch for {src_name}: {len(recs)} vs {len(v2_sources[src_name]['keys'])}")

    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    coarse_k_list = [int(x.strip()) for x in args.coarse_k.split(",") if x.strip()]
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    w3_blocklist_path = data_root / "wave3_dataprep" / "wave3_blocklist.json"

    report: dict[str, Any] = {
        "schema_version": "needle_100k_v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "seed": args.seed,
        "scales_requested": scales,
        "coarse_k_list": coarse_k_list,
        "sources_available": {k: len(v["keys"]) for k, v in v2_sources.items()},
        "checkpoints": {
            "encoder_v2_base": str(v2_ckpt),
            "encoder_v1_base_v12": str(v1_ckpt),
        },
        "extraction_log": extraction_log,
        "benchmarks": {},
    }

    for bench_name in benchmarks:
        print(f"\n=== Running Needle-in-a-Haystack Benchmark: {bench_name} ===", flush=True)
        if bench_name == "bench_p6":
            split = load_bench_p6_splits(data_root)
            dist_order = [s for s in ("ug1k", "personal", "vocal_boost", "wave3_audio", "mtt") if s in v2_sources]
        elif bench_name == "ug1k":
            split = load_ug1k_splits(data_root, seed=args.seed)
            dist_order = [s for s in ("bench_p6", "personal", "vocal_boost", "wave3_audio", "mtt") if s in v2_sources]
        else:
            raise ValueError(f"Unsupported benchmark {bench_name!r}")

        base_records = records_by_source[bench_name]
        # Deterministic interleaved/source-ordered candidate list (preserve source diversity across scales!)
        flat_dist_records: list[TrackRecord] = []
        flat_dist_loc: list[tuple[str, int]] = []
        for src in dist_order:
            for li, rec in enumerate(records_by_source[src]):
                flat_dist_records.append(rec)
                flat_dist_loc.append((src, li))

        blocklist = load_blocklist_sets([w3_blocklist_path], target_benchmark=bench_name)
        kept_flat, filter_audit = filter_clean_distractors(base_records, flat_dist_records, blocklist=blocklist)

        # Deterministic permutation of clean distractors so every haystack scale (25k, 50k, 75k, 100k)
        # has a uniform genre/source mix rather than one source per scale tier.
        import numpy as np

        rng = np.random.default_rng(args.seed + (101 if bench_name == "bench_p6" else 202))
        perm = rng.permutation(len(kept_flat))
        kept_shuffled = [kept_flat[int(i)] for i in perm]

        max_target_scale = max(scales)
        max_dist_needed = max(0, max_target_scale - len(base_records))
        selected_flat = kept_shuffled[:max_dist_needed]
        accepted_records = [flat_dist_records[i] for i in selected_flat]

        # Hard Gate 1: Zero artist/track/MBID leakage verification
        gate1 = assert_needle_zero_leakage(base_records, accepted_records, blocklist=blocklist)
        print(
            f"[{bench_name}] Gate 1 PASSED: n_base={len(base_records)}, "
            f"n_clean_distractors={len(accepted_records)}, total={len(base_records) + len(accepted_records)}, "
            f"dropped={filter_audit['dropped_artist_leak']} artist / {filter_audit['dropped_mbid_leak']} mbid / "
            f"{filter_audit['dropped_duplicate_track']} dup",
            flush=True,
        )

        # Group selected distractor indices cleanly while preserving exact shuffled order
        def _build_pool_for_model(sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
            has_mert = sources[bench_name].get("mert_emb") is not None
            fields = ["mulan_emb", "clap2_emb", "stream_mix", "stream_stems", "cf_d64", "cf_d256"]
            if has_mert:
                fields.append("mert_emb")
            # Gather per source in exact selected_flat order via contiguous pre-allocated arrays
            n_base = len(base_records)
            n_tot = n_base + len(selected_flat)
            pool: dict[str, Any] = {}
            # Build source -> (out_positions, src_indices)
            by_src_pos: dict[str, tuple[list[int], list[int]]] = {}
            for pos, flat_i in enumerate(selected_flat):
                src, li = flat_dist_loc[flat_i]
                if src not in by_src_pos:
                    by_src_pos[src] = ([], [])
                by_src_pos[src][0].append(n_base + pos)
                by_src_pos[src][1].append(li)
            for f in fields:
                base_arr = sources[bench_name][f]
                out_arr = np.empty((n_tot, base_arr.shape[1]), dtype=np.float32)
                out_arr[:n_base] = base_arr
                for src, (out_pos, src_idx) in by_src_pos.items():
                    out_arr[np.asarray(out_pos, dtype=np.int64)] = sources[src][f][np.asarray(src_idx, dtype=np.int64)]
                pool[f] = out_arr
            if not has_mert:
                pool["mert_emb"] = None
            return pool

        v2_pool = _build_pool_for_model(v2_sources)
        v1_pool = _build_pool_for_model(v1_sources)
        # Keep assemble_embedding_pool referenced cleanly; verify identical shapes
        assert v2_pool["cf_d64"].shape == v1_pool["cf_d64"].shape

        print(f"[{bench_name}] evaluating encoder_v2_base across scales={scales}...", flush=True)
        res_v2 = evaluate_model_needle_scaling(
            model_label="encoder_v2_base",
            raw_pool=v2_pool,
            base_arts=split["arts"],
            test_train_items=split["test_train_items"],
            test_seen_base=split["test_seen_base"],
            test_targets=split["test_targets"],
            val_train_items=split["val_train_items"],
            val_seen_base=split["val_seen_base"],
            val_targets=split["val_targets"],
            scales=scales,
            coarse_k_list=coarse_k_list,
            device=device,
            seed=args.seed,
            n_latency_users=args.n_latency_users,
        )

        print(f"[{bench_name}] evaluating encoder_v1_base (v1.2) across scales={scales}...", flush=True)
        res_v1 = evaluate_model_needle_scaling(
            model_label="encoder_v1_base_v12",
            raw_pool=v1_pool,
            base_arts=split["arts"],
            test_train_items=split["test_train_items"],
            test_seen_base=split["test_seen_base"],
            test_targets=split["test_targets"],
            val_train_items=split["val_train_items"],
            val_seen_base=split["val_seen_base"],
            val_targets=split["val_targets"],
            scales=scales,
            coarse_k_list=coarse_k_list,
            device=device,
            seed=args.seed,
            n_latency_users=args.n_latency_users,
        )

        # Source breakdown of selected distractors
        sel_counts: dict[str, int] = {}
        for rec in accepted_records:
            sel_counts[rec.source] = sel_counts.get(rec.source, 0) + 1

        report["benchmarks"][bench_name] = {
            "n_test_users": split["n_test_users"],
            "n_val_users": split["n_val_users"],
            "n_base": len(base_records),
            "n_total_catalog": len(base_records) + len(accepted_records),
            "selected_distractor_sources": sel_counts,
            "filter_audit": filter_audit,
            "gate1_zero_leakage": gate1,
            "models": {
                "encoder_v2_base": res_v2,
                "encoder_v1_base_v12": res_v1,
            },
        }

    report["total_wall_s"] = round(time.perf_counter() - t_all, 2)
    out_json = out_dir / "needle_100k_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[done] wrote {out_json} (wall={report['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
