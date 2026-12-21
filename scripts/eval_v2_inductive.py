#!/usr/bin/env python3
"""One-command 100% audio-inductive zero-retraining eval runner for `encoder_v2` (`v2.1` / `v2.2`).

Runs all eval bugfixes end-to-end with strictly ZERO transductive `Z_tgt` lookup:
  1. Non-zero-pad `10s -> 15s` short-chunk extension (`--short-pad-mode tile|reflect|zero`, default `tile`).
  2. `--use-ema` checkpoint loading (default `True` when `ema_state` exists).
  3. Strip untrained `trajectory_delta` noise (default `True` when RMSNorm weights untouched).
  4. Non-constant random-unit-dot neural health Gate 4 (`check_encoder_neural_health`).
  5. Full `W2A`-parity 100% audio-inductive `512-d` `AttentiveStatsCFProjector` + multi-chunk /
     `K=6` / `dynamics` / `stem_active` / 3-chunk MaxSim + clean 5-fold OOF `r6` Stage-2 ensemble
     (`STRM + MiniWHALE + MiniTastePFN` on `p6`, `STRM + MiniWHALE + DealRank16x32` on `ug1k`).
  6. Separate Wave-2 LB vs Wave-3 LB evaluation + random-noise-audio mutant verification.

Example 1-command invocation (reusable identically for `v2.1` and `v2.2`):
  PYTHONPATH=src .venv-rocm/bin/python scripts/eval_v2_inductive.py \\
    --model-name encoder_v2_2_base \\
    --stage1-ckpt /path/to/stage1_final.pt \\
    --stage2-ckpt /path/to/stage2_final.pt \\
    --out-dir data/eval_v22_inductive \\
    --lb-regimes wave2,wave3 \\
    --device cuda
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import torch

from eigenrhythm.bench.eval_emb_cache import default_shared_emb_cache_dir, file_sha256
from eigenrhythm.bench.v2_inductive_eval import (
    evaluate_bench_p6_inductive_w2a,
    evaluate_ug1k_inductive_w2a,
    evaluate_ug1k_padding_fidelity,
)
from eigenrhythm.bench.v2_suite import (
    check_encoder_neural_health,
    extract_or_load_catalog_embeddings_torch,
    load_encoder_checkpoint,
    load_sqlite_catalog_keys_and_chunks,
    verify_stage1_vs_stage2_non_forgetting,
)
from eigenrhythm.device import configure_cpu_threads
from eigenrhythm.model.phase8_wave2 import resolve_data_dir

log = logging.getLogger("eval_v2_inductive")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _extract_catalog(
    model,
    sqlite_path: Path,
    chunks_dir: Path,
    *,
    catalog_id: str,
    ckpt_path: Path,
    ckpt_sha256: str,
    model_meta: dict[str, Any] | None,
    emb_cache_dir: Path,
    use_emb_cache: bool,
    fallback_out_npz: Path,
    prefix: str,
    device: str,
    batch_size: int,
    short_pad_mode: str,
    use_ema: bool,
    strip_untrained_trajectory_delta: bool,
    amp_dtype: str = "bf16",
    storage_dtype: str = "float16",
    num_workers: int = 4,
) -> tuple[Path, bool]:
    keys, chunk_paths = load_sqlite_catalog_keys_and_chunks(sqlite_path, chunks_dir, prefix=prefix)
    _, npz_path, hit = extract_or_load_catalog_embeddings_torch(
        model,
        keys,
        chunk_paths,
        ckpt_path=ckpt_path,
        ckpt_sha256_override=ckpt_sha256,
        catalog_id=catalog_id,
        emb_cache_dir=emb_cache_dir,
        model_meta=model_meta,
        use_ema=use_ema,
        strip_untrained_trajectory_delta=strip_untrained_trajectory_delta,
        short_pad_mode=short_pad_mode,
        save_subtokens=True,
        storage_dtype=storage_dtype,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=(amp_dtype != "fp32"),
        amp_dtype=amp_dtype,
        use_emb_cache=use_emb_cache,
        fallback_out_npz=fallback_out_npz,
    )
    assert npz_path is not None
    return npz_path, hit


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="100% Audio-Inductive Zero-Retraining Eval for encoder_v2 (v2.1 / v2.2)")
    p.add_argument("--model-name", default="encoder_v2_base")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--stage1-ckpt", default=None, help="Stage-1 checkpoint (.pt); preferred for acoustic EMA heads if stage2 lacks ema_state")
    p.add_argument("--stage2-ckpt", default=None, help="Optional Stage-2 checkpoint (.pt)")
    p.add_argument("--p6-emb-npz", default=None, help="Optional pre-extracted bench_p6 embeddings .npz")
    p.add_argument("--ug1k-emb-npz", default=None, help="Optional pre-extracted ug1k embeddings .npz")
    p.add_argument("--emb-cache-dir", default=None, help="Shared content-addressed embedding cache directory (default: <data-dir>/eval_emb_cache)")
    p.add_argument("--no-emb-cache", action="store_true", help="Bypass shared content-addressed embedding cache and extract fresh")
    p.add_argument("--amp-dtype", default="bf16", choices=("bf16", "fp16", "fp32"), help="GPU/TPU autocast precision for encoder extraction (CPU stays fp32)")
    p.add_argument("--storage-dtype", default="float16", choices=("float16", "float32"), help="Embedding cache storage dtype")
    p.add_argument("--use-ema", dest="use_ema", action="store_true", default=True)
    p.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    p.add_argument("--strip-untrained-trajectory-delta", dest="strip_untrained_trajectory_delta", action="store_true", default=True)
    p.add_argument("--no-strip-untrained-trajectory-delta", dest="strip_untrained_trajectory_delta", action="store_false")
    p.add_argument("--short-pad-mode", default="tile", choices=("tile", "reflect", "zero"))
    p.add_argument("--lb-regimes", default="wave2,wave3", help="Comma-separated LB CF regimes: wave2,wave3")
    p.add_argument("--suites", default="bench_p6,ug1k", help="Comma-separated suites: bench_p6,ug1k")
    p.add_argument("--proj-dim", type=int, default=512)
    p.add_argument("--proj-steps", type=int, default=1400)
    p.add_argument("--oof-steps", type=int, default=900)
    p.add_argument(
        "--include-clap2-l",
        dest="include_clap2_l",
        action="store_true",
        default=False,
        help="Include clap2_l_emb (960-d -> 512-d whitened) in Pure-Audio, CF-projector & Stage-1 views (auto-falls back if absent).",
    )
    p.add_argument("--no-include-clap2-l", dest="include_clap2_l", action="store_false")
    p.add_argument(
        "--include-cf-enc",
        dest="include_cf_enc",
        action="store_true",
        default=False,
        help="Include native encoder cf_emb (512-d whitened) in CF-projector & Stage-1 views (NEVER in Pure-Audio 0%%-CF; auto-falls back if absent).",
    )
    p.add_argument("--no-include-cf-enc", dest="include_cf_enc", action="store_false")
    p.add_argument("--clap2-l-weight", type=float, default=0.10, help="Stage-1/Pure-Audio weight for clap2_l_s when --include-clap2-l is set.")
    p.add_argument("--cf-enc-weight", type=float, default=0.12, help="Stage-1 weight for native cf_enc_s when --include-cf-enc is set.")
    p.add_argument("--no-stage2", action="store_true")
    p.add_argument("--no-noise-mutant", action="store_true")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--save-scores-dir", default=None, help="Optional directory to save Stage-2 val/test score matrices (.npz)")
    p.add_argument("--num-workers", type=int, default=4, help="Audio decode thread workers (0=inline, bounded prefetch <=2 batches)")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    configure_cpu_threads()
    args = parse_args(argv)

    t0 = time.perf_counter()
    data_root = Path(args.data_dir) if args.data_dir else resolve_data_dir()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if str(device).startswith("cuda") and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False

    s1_ckpt = Path(args.stage1_ckpt) if args.stage1_ckpt else None
    s2_ckpt = Path(args.stage2_ckpt) if args.stage2_ckpt else None
    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    lb_regimes = [r.strip().lower() for r in args.lb_regimes.split(",") if r.strip()]

    report: dict[str, Any] = {
        "schema_version": "encoder_v2_inductive_eval_v1",
        "model_name": args.model_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transductive_z_tgt_used": False,
        "flags": {
            "use_ema": bool(args.use_ema),
            "strip_untrained_trajectory_delta": bool(args.strip_untrained_trajectory_delta),
            "short_pad_mode": args.short_pad_mode,
            "proj_dim": int(args.proj_dim),
            "proj_steps": int(args.proj_steps),
            "oof_steps": int(args.oof_steps),
            "include_clap2_l": bool(args.include_clap2_l),
            "include_cf_enc": bool(args.include_cf_enc),
            "clap2_l_weight": float(args.clap2_l_weight),
            "cf_enc_weight": float(args.cf_enc_weight),
            "lb_regimes": lb_regimes,
            "suites": suites,
            "seed": int(args.seed),
        },
        "checkpoints": {
            "stage1": str(s1_ckpt) if s1_ckpt else None,
            "stage2": str(s2_ckpt) if s2_ckpt else None,
        },
    }

    # Load checkpoints, verify Gate 4 neural health & non-forgetting, and extract missing caches
    m1 = m2 = None
    meta1 = meta2 = None
    if s1_ckpt is not None:
        m1, meta1 = load_encoder_checkpoint(
            s1_ckpt,
            device=device,
            with_teacher_heads=False,
            use_ema=args.use_ema,
            strip_untrained_trajectory_delta=args.strip_untrained_trajectory_delta,
        )
        report["stage1_meta"] = meta1
        report["stage1_neural_health"] = check_encoder_neural_health(m1, device=device, seed=args.seed)
    if s2_ckpt is not None:
        m2, meta2 = load_encoder_checkpoint(
            s2_ckpt,
            device=device,
            with_teacher_heads=False,
            use_ema=args.use_ema,
            strip_untrained_trajectory_delta=args.strip_untrained_trajectory_delta,
        )
        report["stage2_meta"] = meta2
        report["stage2_neural_health"] = check_encoder_neural_health(m2, device=device, seed=args.seed + 1)

    if s1_ckpt is not None and s2_ckpt is not None:
        s2_init_ema = bool(meta2 and meta2.get("stage2_init_from_ema", False))
        ema_mismatch = bool(meta1 and meta2 and meta1["loaded_from_ema"] != meta2["loaded_from_ema"])
        if s2_init_ema and m1 is not None and m2 is not None and meta1 and meta1.get("loaded_from_ema", False):
            nf_rep = verify_stage1_vs_stage2_non_forgetting(
                m1, m2, strict=True, device=device, seed=args.seed
            )
            nf_rep["checked_on"] = "stage1_ema_vs_stage2_ema_init"
            report["non_forgetting"] = nf_rep
        elif s2_init_ema:
            nf_rep = verify_stage1_vs_stage2_non_forgetting(
                s1_ckpt, s2_ckpt, strict=True, device=device, seed=args.seed, use_ema=True
            )
            nf_rep["checked_on"] = "stage1_ema_vs_stage2_ema_init"
            report["non_forgetting"] = nf_rep
        elif ema_mismatch:
            nf_rep = verify_stage1_vs_stage2_non_forgetting(
                s1_ckpt, s2_ckpt, strict=True, device=device, seed=args.seed, use_ema=False
            )
            nf_rep["checked_on"] = "raw_model_state (stage1 has ema_state while stage2 has ema_state=None)"
            report["non_forgetting"] = nf_rep
        else:
            report["non_forgetting"] = verify_stage1_vs_stage2_non_forgetting(
                s1_ckpt, s2_ckpt, strict=True, device=device, seed=args.seed, use_ema=bool(args.use_ema)
            )

    # Prefer checkpoint with EMA acoustic weights loaded (in v2.1 stage1 has EMA; in v2.2 stage2 may also have EMA)
    if m2 is not None and meta2 and meta2.get("loaded_from_ema"):
        acoustic_model = m2
        acoustic_meta = meta2
        acoustic_ckpt = s2_ckpt
        acoustic_source = "stage2_ema"
    elif m1 is not None:
        acoustic_model = m1
        acoustic_meta = meta1
        acoustic_ckpt = s1_ckpt
        acoustic_source = "stage1_ema" if (meta1 and meta1.get("loaded_from_ema")) else "stage1_raw"
    else:
        acoustic_model = m2
        acoustic_meta = meta2
        acoustic_ckpt = s2_ckpt
        acoustic_source = "stage2_raw"
    report["acoustic_extraction_source"] = acoustic_source

    emb_cache_dir = Path(args.emb_cache_dir) if args.emb_cache_dir else default_shared_emb_cache_dir(data_root)
    use_emb_cache = not bool(args.no_emb_cache)
    report["flags"]["use_emb_cache"] = use_emb_cache
    report["flags"]["emb_cache_dir"] = str(emb_cache_dir) if use_emb_cache else None
    report["flags"]["amp_dtype"] = args.amp_dtype
    report["flags"]["storage_dtype"] = args.storage_dtype

    fallback_cache_dir = out_dir / "emb_cache"
    tag = f"{args.model_name}_{acoustic_source}_{args.short_pad_mode}_{'notraj' if args.strip_untrained_trajectory_delta else 'rawtraj'}"
    p6_npz = Path(args.p6_emb_npz) if args.p6_emb_npz else None
    ug_npz = Path(args.ug1k_emb_npz) if args.ug1k_emb_npz else None
    acoustic_ckpt_sha = file_sha256(acoustic_ckpt) if acoustic_ckpt is not None else None
    cache_hits: dict[str, bool] = {}

    if "bench_p6" in suites and p6_npz is None:
        if acoustic_model is None or acoustic_ckpt is None or acoustic_ckpt_sha is None:
            raise ValueError("Need --stage1-ckpt/--stage2-ckpt or existing --p6-emb-npz for bench_p6")
        p6_npz, cache_hits["bench_p6"] = _extract_catalog(
            acoustic_model,
            data_root / "bench_p6/corpus.sqlite",
            data_root / "bench_p6/chunks",
            catalog_id="bench_p6",
            ckpt_path=acoustic_ckpt,
            ckpt_sha256=acoustic_ckpt_sha,
            model_meta=acoustic_meta,
            emb_cache_dir=emb_cache_dir,
            use_emb_cache=use_emb_cache,
            fallback_out_npz=fallback_cache_dir / f"{tag}_p6.npz",
            prefix="b",
            device=device,
            batch_size=args.batch_size,
            short_pad_mode=args.short_pad_mode,
            use_ema=args.use_ema,
            strip_untrained_trajectory_delta=args.strip_untrained_trajectory_delta,
            amp_dtype=args.amp_dtype,
            storage_dtype=args.storage_dtype,
            num_workers=args.num_workers,
        )

    if "ug1k" in suites and ug_npz is None:
        if acoustic_model is None or acoustic_ckpt is None or acoustic_ckpt_sha is None:
            raise ValueError("Need --stage1-ckpt/--stage2-ckpt or existing --ug1k-emb-npz for ug1k")
        ug_npz, cache_hits["ug1k"] = _extract_catalog(
            acoustic_model,
            data_root / "bench_underground_1k/corpus.sqlite",
            data_root / "bench_underground_1k/chunks",
            catalog_id="ug1k",
            ckpt_path=acoustic_ckpt,
            ckpt_sha256=acoustic_ckpt_sha,
            model_meta=acoustic_meta,
            emb_cache_dir=emb_cache_dir,
            use_emb_cache=use_emb_cache,
            fallback_out_npz=fallback_cache_dir / f"{tag}_ug1k.npz",
            prefix="u",
            device=device,
            batch_size=args.batch_size,
            short_pad_mode=args.short_pad_mode,
            use_ema=args.use_ema,
            strip_untrained_trajectory_delta=args.strip_untrained_trajectory_delta,
            amp_dtype=args.amp_dtype,
            storage_dtype=args.storage_dtype,
            num_workers=args.num_workers,
        )
    report["emb_cache_hits"] = cache_hits

    del m1, m2, acoustic_model
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    if "ug1k" in suites:
        report["ug1k_fidelity"] = evaluate_ug1k_padding_fidelity(
            data_root,
            ug_npz,
            stage1_ckpt=s1_ckpt,
            use_ema=args.use_ema,
            device=device,
            seed=args.seed,
        )

    report["bench_p6"] = {}
    report["ug1k"] = {}
    json_path = out_dir / f"{args.model_name}_inductive_eval.json"

    for reg in lb_regimes:
        if "bench_p6" in suites:
            log.info("=== bench_p6 [%s LB, 100%% audio-inductive] ===", reg)
            report["bench_p6"][reg] = evaluate_bench_p6_inductive_w2a(
                data_root,
                emb_npz=p6_npz,
                lb_regime=reg,
                use_trajectory=True,
                proj_dim=args.proj_dim,
                proj_steps=args.proj_steps,
                oof_steps=args.oof_steps,
                run_stage2=not args.no_stage2,
                run_noise_mutant=not args.no_noise_mutant,
                n_boot=args.n_boot,
                device=device,
                seed=args.seed,
                cache_dir=out_dir / "cf_cache",
                save_scores_dir=Path(args.save_scores_dir) if args.save_scores_dir else None,
                include_clap2_l=bool(args.include_clap2_l),
                include_cf_enc=bool(args.include_cf_enc),
                clap2_l_weight=float(args.clap2_l_weight),
                cf_enc_weight=float(args.cf_enc_weight),
            )
            _atomic_write_json(json_path, report)
            gc.collect()
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        if "ug1k" in suites:
            log.info("=== ug1k [%s LB, 100%% audio-inductive] ===", reg)
            report["ug1k"][reg] = evaluate_ug1k_inductive_w2a(
                data_root,
                emb_npz=ug_npz,
                lb_regime=reg,
                use_trajectory=True,
                proj_dim=args.proj_dim,
                proj_steps=args.proj_steps,
                oof_steps=args.oof_steps,
                run_stage2=not args.no_stage2,
                run_noise_mutant=not args.no_noise_mutant,
                n_boot=args.n_boot,
                device=device,
                seed=args.seed,
                cache_dir=out_dir / "cf_cache",
                save_scores_dir=Path(args.save_scores_dir) if args.save_scores_dir else None,
                include_clap2_l=bool(args.include_clap2_l),
                include_cf_enc=bool(args.include_cf_enc),
                clap2_l_weight=float(args.clap2_l_weight),
                cf_enc_weight=float(args.cf_enc_weight),
            )
            _atomic_write_json(json_path, report)
            gc.collect()
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _atomic_write_json(json_path, report)
    print(json.dumps({"json": str(json_path), "elapsed_s": report["elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
