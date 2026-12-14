#!/usr/bin/env python3
"""CLI runner for the Lightweight Mechanistic Interpretability Suite (`#578`).

Runs all 3 pillars on a local GPU (Radeon 8060S `.venv-rocm`) or CPU:
  1. Top-k SAE shortcut auditor (reconstruction R^2, L0, dead-latent %, shortcut correlations)
  2. Layer-wise linear CKA & disjoint-artist depth probes (acoustic tags, loudness, popularity, vocals)
  3. Causal head & temporal segment ablation (`bench_p6` 1k NDCG@20 & `bits_per_play` deltas)

Usage:
  PYTHONPATH=src .venv-rocm/bin/python scripts/run_mech_interp.py \\
    --model-name encoder_v1_base_v12 \\
    --data-dir /home/q/Development/Projects/music-discovery/data \\
    --out-dir /home/q/Development/Projects/music-discovery/data/w3_interp_eval \\
    --ckpt /home/q/Development/Projects/music-discovery/data/phase7_v12/checkpoints/base_v12_s2.pt \\
    --stage1-ckpt /home/q/Development/Projects/music-discovery/data/phase7_v12/checkpoints/base_v12_s1.pt \\
    --emb-npz /home/q/Development/Projects/music-discovery/data/phase7_v12/emb_bench_p6_base_s2_rocm.npz \\
    --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from eigenrhythm.bench.mech_interp import run_mech_interp_suite
from eigenrhythm.model.phase8_wave2 import resolve_data_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lightweight mechanistic interpretability suite (#578)")
    p.add_argument("--model-name", default="encoder_v1_base_v12")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ckpt", required=True, help="Primary checkpoint (.pt) to audit")
    p.add_argument("--stage1-ckpt", default=None, help="Optional Stage-1 checkpoint for S1-vs-S2 cross-CKA")
    p.add_argument("--emb-npz", required=True, help="Catalog 3-chunk embeddings cache (.npz) for bench_p6")
    p.add_argument("--sae-heads", default="cf_emb,mulan_emb,clap2_emb,stream_mix,concat")
    p.add_argument("--sae-latents", type=int, default=2048)
    p.add_argument("--sae-k", type=int, default=32)
    p.add_argument("--sae-epochs", type=int, default=40)
    p.add_argument("--cka-tracks", type=int, default=512)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    data_root = Path(args.data_dir) if args.data_dir else resolve_data_dir()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    sae_heads = [h.strip() for h in args.sae_heads.split(",") if h.strip()]

    res = run_mech_interp_suite(
        data_root,
        Path(args.out_dir),
        model_name=args.model_name,
        ckpt_path=Path(args.ckpt),
        emb_npz=Path(args.emb_npz),
        stage1_ckpt_path=Path(args.stage1_ckpt) if args.stage1_ckpt else None,
        sae_heads=sae_heads,
        sae_n_latents=args.sae_latents,
        sae_k=args.sae_k,
        sae_epochs=args.sae_epochs,
        cka_n_tracks=args.cka_tracks,
        device=device,
        seed=args.seed,
    )
    summary = {
        "artifact_json": res["artifact_json"],
        "wall_seconds": res["wall_seconds"],
        "sae_recon_r2": {k: v["recon_r2"] for k, v in res["sae_shortcut_audit"].items()},
        "sae_dead_frac": {k: v["dead_latent_frac"] for k, v in res["sae_shortcut_audit"].items()},
        "ablation_baseline": res["causal_ablation"]["baseline"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
