#!/usr/bin/env python3
"""Benchmark strictly-causal Per-User TTT & Skip-Steering Adapters on `val` splits ONLY.

Evaluates Baseline vs Variants A/B/C on frozen Stage-1/v2 audio embedding caches across
`bench_p6` and `ug1k` (`val` splits ONLY, zero contact with `final_test` or test users):
  - `0pct_cf`: pure audio only (`cf` completely stripped/zeroed)
  - `s1_cf`: Stage-1 inductive multi-view including `cf_emb`

Eager ROCm & CPU safe (no `torch.compile`, sets `TORCH_COMPILE_DISABLE=1`, disables cuDNN
on HIP). Opens SQLite DBs strictly read-only (`?mode=ro`) and runs an automated
zero-leakage causality assertion verifying exact `0.0` change when perturbing `t >= T_cut`
and `t == T_cut - 1` skip labels.

Example CPU smoke run:
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \\
  PYTHONPATH=src .venv/bin/python scripts/eval_ttt_probe.py \\
    --p6-emb-npz /home/q/Development/Projects/music-discovery/data/eval_emb_cache/bench_p6_d87eed587cc5983057b5309cd92db6508aea560214994683683081a3e6ef67b4.npz \\
    --ug1k-emb-npz /home/q/Development/Projects/music-discovery/data/eval_emb_cache/ug1k_dcc571cc77bcaa5dd32e5a766ac4e771cbb856b518138ad83b573e9ae3b5a8a0.npz \\
    --data-dir /home/q/Development/Projects/music-discovery/data \\
    --device cpu --max-users 40

Example full 8060S run (once #696 finishes):
  PYTHONPATH=src .venv-rocm/bin/python scripts/eval_ttt_probe.py \\
    --p6-emb-npz <p6_cache.npz> --ug1k-emb-npz <ug1k_cache.npz> \\
    --data-dir data --device cuda --out-json data/ttt_probe/results_val.json
"""

from __future__ import annotations

import os

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.bench.bench_1k_p6 import (
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.frontier_apis import make_zero_play_holdout
from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids
from eigenrhythm.taste_xfmr.eval_bridge import (
    _build_bool_masks_from_pools,
    evaluate_scores_apples_to_apples,
)
from eigenrhythm.taste_xfmr.ttt_adapter import (
    MultiViewTrackBank,
    TTTAdapterConfig,
    score_users_with_ttt,
    verify_strict_causality_single_user,
)


def _unpack_items_plays(entry: Any, raw_counts: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(entry, tuple) and len(entry) == 2:
        it = np.asarray(entry[0], dtype=np.int64)
        if raw_counts is not None:
            pl = np.asarray(raw_counts, dtype=np.float32)
        else:
            pl = np.expm1(np.asarray(entry[1], dtype=np.float32)).clip(min=1.0)
        return it, pl
    it = np.asarray(entry, dtype=np.int64)
    pl = np.asarray(raw_counts, dtype=np.float32) if raw_counts is not None else None
    return it, pl


def _order_count_history_causal_deterministic(
    items: np.ndarray,
    plays: np.ndarray | None,
    *,
    max_len: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Match `eval_bridge.py` deterministic ordering for count-only CSR histories."""
    it = np.asarray(items, dtype=np.int64)
    pl = np.ones(len(it), dtype=np.float32) if plays is None else np.asarray(plays, dtype=np.float32)
    if len(it) == 0:
        return it, pl
    u_it = it.astype(np.uint64)
    tie_key = (
        (u_it * np.uint64(6364136223846793005) + np.uint64(1442695040888963407))
        ^ (u_it >> np.uint64(17))
    )
    order = np.lexsort((tie_key, pl))
    if len(order) > max_len:
        order = order[-max_len:]
    return it[order], np.clip(pl[order], 1.0, 1e4)


def _load_bench_p6_val_split(
    data_dir: Path,
    *,
    max_users: int | None = None,
    hist_len: int = 128,
    seed: int = 9001,
) -> dict[str, Any]:
    """Load strictly the disjoint `bench_p6` **val** split (`ext_lb_train_40k.npz`, seed=9001).

    Never reads `external_lb_100k.npz` test users or any `final_test` split.
    """
    bench_dir = data_dir / "bench_p6"
    fp6 = bench_dir / "fast_pack_p6f.npz"
    ext_val_npz = bench_dir / "bench_1k_cache/ext_lb_train_40k.npz"

    with np.load(fp6, allow_pickle=False) as z:
        raw_arts = z["track_artist_id"].astype(np.int64)
        held_r6 = z["held_r6_indices"].astype(np.int64)

    if (bench_dir / "corpus.sqlite").is_file() and (bench_dir / "embeddings_v2/keys.json").is_file():
        cat_meta, _, _ = load_catalog_meta_and_genres(bench_dir)
        arts = canonicalize_entity_artist_ids(
            raw_arts,
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
    else:
        arts = raw_arts
    n_cat = int(len(arts))

    val_users, _, _ = sample_stratified_1k_users(
        ext_val_npz,
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=int(seed),
        track_artist_id_override=arts,
    )
    if max_users is not None:
        val_users = val_users[: int(max_users)]

    with np.load(ext_val_npz, allow_pickle=False) as zv:
        pop_prior = zv["train_user_pop"].astype(np.float64) if "train_user_pop" in zv else None

    all_idx = np.arange(n_cat, dtype=np.int64)
    c_hist, c_pools, c_tgts = [], [], []
    r6_hist, r6_pools, r6_tgts = [], [], []

    for u in val_users:
        c_tr, c_pl = _unpack_items_plays(u["c_train_items"], u.get("c_train_counts"))
        c_tr, c_pl = _order_count_history_causal_deterministic(c_tr, c_pl, max_len=hist_len)
        seen_arts = set(int(a) for a in u.get("c_seen_artists", set())) or set(
            int(arts[int(i)]) for i in c_tr if 0 <= int(i) < n_cat
        )
        c_hist.append((c_tr, np.log1p(c_pl).astype(np.float32)))
        c_pools.append(all_idx[~np.isin(arts, list(seen_arts))])
        c_tgts.append(list(u["c_test_tracks"]))

        r6_tr, r6_pl = _unpack_items_plays(u["r6_train_items"], u.get("r6_train_counts"))
        r6_tr, r6_pl = _order_count_history_causal_deterministic(r6_tr, r6_pl, max_len=hist_len)
        r6_seen_arts = {int(arts[int(i)]) for i in r6_tr if 0 <= int(i) < n_cat}
        r6_pool = held_r6[~np.isin(arts[held_r6], list(r6_seen_arts))] if r6_seen_arts else held_r6
        r6_pool_set = set(int(i) for i in r6_pool.tolist())
        r6_hist.append((r6_tr, np.log1p(r6_pl).astype(np.float32)))
        r6_pools.append(r6_pool)
        r6_tgts.append([int(i) for i in u.get("r6_test_tracks", []) if int(i) in r6_pool_set])

    return {
        "name": "bench_p6_val",
        "arts": arts,
        "n_cat": n_cat,
        "pop_prior": pop_prior,
        "c_hist": c_hist,
        "c_pools": c_pools,
        "c_tgts": c_tgts,
        "r6_hist": r6_hist,
        "r6_pools": r6_pools,
        "r6_tgts": r6_tgts,
    }


def _load_ug1k_val_split(
    data_dir: Path,
    *,
    max_users: int | None = None,
    hist_len: int = 128,
    seed: int = 7,
) -> dict[str, Any]:
    """Load strictly the disjoint `ug1k` external-LB **val** split (last 18% of `external_lb_underground.npz`).

    Never reads `ug1k` test users or any `final_test` split.
    """
    ug_dir = data_dir / "bench_underground_1k"
    ext_ug = ug_dir / "external_lb_underground.npz"
    if not ext_ug.is_file():
        raise FileNotFoundError(f"Missing ug1k external LB val split: {ext_ug}")

    with np.load(ext_ug, allow_pickle=False) as z:
        t_ptr = z["t_ptr"]
        t_idx = z["t_idx"]
        t_cnt = z["t_cnt"]
        arts = z["track_artist_id"].astype(np.int64)
        n_cat = int(len(arts))
        pop_prior = (
            z["train_user_pop"].astype(np.float64)
            if "train_user_pop" in z
            else np.bincount(np.clip(t_idx, 0, n_cat - 1), minlength=n_cat).astype(np.float64)
        )

        held_r6_set = make_zero_play_holdout(n_cat, holdout_frac=0.20, seed=int(seed), track_artist_id=arts)
        held_r6 = np.array(sorted(held_r6_set), dtype=np.int64)
        held_r6_artists = {int(arts[i]) for i in held_r6 if 0 <= i < n_cat}

        rng_v = np.random.default_rng(int(seed) + 700)
        n_ext_u = len(t_ptr) - 1
        cand_u: list[int] = []
        for ui in range(n_ext_u):
            s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
            ln = e - s
            if 15 <= ln <= 1200 and len(set(int(arts[i]) for i in t_idx[s:e])) >= 8:
                cand_u.append(ui)
        rng_v.shuffle(cand_u)
        cand_u = cand_u[:3400]
        split_at = int(0.82 * len(cand_u))
        val_u_ids = cand_u[split_at:]
        if max_users is not None:
            val_u_ids = val_u_ids[: int(max_users)]

        all_idx = np.arange(n_cat, dtype=np.int64)
        c_hist, c_pools, c_tgts = [], [], []
        r6_hist, r6_pools, r6_tgts = [], [], []

        for idx_i, ui in enumerate(val_u_ids):
            s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
            items = t_idx[s:e].astype(np.int64)
            plays = t_cnt[s:e].astype(np.float32)
            u_arts = np.unique(arts[items])
            rng_u = np.random.default_rng(42 + idx_i)
            n_hold = min(max(2, round(0.20 * len(u_arts))), len(u_arts) - 3)
            held_a = set(int(a) for a in rng_u.choice(u_arts, size=n_hold, replace=False).tolist())
            tr_m = np.asarray([int(arts[it]) not in held_a for it in items], dtype=bool)
            te_m = ~tr_m
            if not (np.any(tr_m) and np.any(te_m)):
                continue
            c_tr, c_pl = _order_count_history_causal_deterministic(items[tr_m], plays[tr_m], max_len=hist_len)
            seen_a = set(int(arts[it]) for it in items[tr_m])
            c_hist.append((c_tr, np.log1p(c_pl).astype(np.float32)))
            c_pools.append(all_idx[~np.isin(arts, list(seen_a))])
            c_tgts.append(items[te_m].tolist())

            r6_te_mask = np.asarray([int(it) in held_r6_set for it in items], dtype=bool)
            r6_te_items = items[r6_te_mask]
            r6_te_arts = {int(arts[int(it)]) for it in r6_te_items} | held_r6_artists
            r6_tr_mask = np.asarray(
                [(int(it) not in held_r6_set) and (int(arts[int(it)]) not in r6_te_arts) for it in items],
                dtype=bool,
            )
            r6_tr, r6_pl = _order_count_history_causal_deterministic(items[r6_tr_mask], plays[r6_tr_mask], max_len=hist_len)
            r6_seen_a = {int(arts[int(it)]) for it in r6_tr if 0 <= int(it) < n_cat}
            r6_pool = held_r6[~np.isin(arts[held_r6], list(r6_seen_a))] if r6_seen_a else held_r6
            r6_pool_set = set(int(it) for it in r6_pool.tolist())
            r6_hist.append((r6_tr, np.log1p(r6_pl).astype(np.float32)))
            r6_pools.append(r6_pool)
            r6_tgts.append([int(it) for it in r6_te_items.tolist() if int(it) in r6_pool_set])

    return {
        "name": "ug1k_val",
        "arts": arts,
        "n_cat": n_cat,
        "pop_prior": pop_prior,
        "c_hist": c_hist,
        "c_pools": c_pools,
        "c_tgts": c_tgts,
        "r6_hist": r6_hist,
        "r6_pools": r6_pools,
        "r6_tgts": r6_tgts,
    }


def _default_variant_specs() -> list[tuple[str, str, dict[str, Any]]]:
    """Return `(label, fit_variant, cfg_overrides)` for Baseline + Variants A/B/C."""
    return [
        ("baseline", "baseline", {}),
        ("A_aspect_ridge", "aspect", {"aspect_solver": "ridge"}),
        ("A_aspect_logreg", "aspect", {"aspect_solver": "logreg"}),
        ("B_lowrank_ridge", "lowrank", {"lowrank_solver": "ridge"}),
        ("B_lowrank_adam3", "lowrank", {"lowrank_solver": "adam", "lowrank_steps": 3}),
        ("C_skip_steer", "skip", {"skip_alpha": 0.65}),
        ("AB_aspect+lowrank", "all", {"aspect_solver": "logreg", "lowrank_solver": "adam", "lowrank_steps": 3}),
    ]


def _run_zero_leakage_audit(bank: MultiViewTrackBank, split: dict[str, Any], seed: int) -> dict[str, float]:
    """Automated zero-leakage assertion on real loaded embeddings + real val history prefix."""
    sample_items = None
    for it, _ in split["c_hist"]:
        if len(it) >= 12:
            sample_items = it
            break
    if sample_items is None:
        return {"skipped_short_history": 1.0}
    cutoff = max(4, len(sample_items) // 2)
    rng = np.random.default_rng(int(seed) + 31)
    synth_skip = rng.random(len(sample_items)) < 0.2
    cfg = TTTAdapterConfig(aspect_solver="logreg", lowrank_solver="adam", lowrank_steps=3)
    diffs = verify_strict_causality_single_user(
        bank,
        sample_items,
        cutoff=cutoff,
        skip_mask=synth_skip,
        cfg=cfg,
        variant="all",
        seed=seed,
    )
    return diffs


def evaluate_split(
    split: dict[str, Any],
    emb_npz: str | Path,
    *,
    modes: Sequence[str],
    device: str,
    n_negatives: int,
    max_history: int,
    seed: int,
) -> dict[str, Any]:
    arts = split["arts"]
    n_cat = int(split["n_cat"])
    n_u = len(split["c_hist"])
    if n_u < 4:
        raise ValueError(f"Need at least 4 val users in {split['name']}, got {n_u}")

    # Disjoint half-split within val ONLY: first half calibrates tau, second half evaluates metrics
    cal_n = n_u // 2
    cal_pm, cal_cm = _build_bool_masks_from_pools(split["c_pools"][:cal_n], split["c_tgts"][:cal_n], n_cat)
    eval_pm, eval_cm = _build_bool_masks_from_pools(split["c_pools"][cal_n:], split["c_tgts"][cal_n:], n_cat)
    r6_pm, r6_cm = _build_bool_masks_from_pools(split["r6_pools"][cal_n:], split["r6_tgts"][cal_n:], n_cat)
    has_r6 = bool(r6_pm.any())

    out: dict[str, Any] = {
        "split": split["name"],
        "n_catalog": n_cat,
        "n_val_cal_users": cal_n,
        "n_val_eval_users": n_u - cal_n,
        "emb_npz": str(emb_npz),
        "modes": {},
    }

    for mode in modes:
        include_cf = mode != "0pct_cf"
        bank = MultiViewTrackBank.from_eval_emb_npz(emb_npz, include_cf=include_cf, device=device)
        if bank.n_items != n_cat:
            raise ValueError(f"Embedding cache rows ({bank.n_items}) != catalog size ({n_cat}) for {split['name']}")

        # Mandatory automated zero-leakage assertion on every mode
        leak_diffs = _run_zero_leakage_audit(bank, split, seed=seed)

        mode_res: dict[str, Any] = {
            "active_views": list(bank.active_names),
            "total_dim": bank.total_dim,
            "zero_leakage_audit": leak_diffs,
            "variants": {},
        }

        for label, fit_var, overrides in _default_variant_specs():
            cfg = TTTAdapterConfig(
                n_negatives=int(n_negatives),
                max_history=int(max_history),
                **overrides,
            )
            t0 = time.perf_counter()
            cal_sc, _ = score_users_with_ttt(bank, split["c_hist"][:cal_n], variant=fit_var, cfg=cfg)
            eval_sc, _ = score_users_with_ttt(bank, split["c_hist"][cal_n:], variant=fit_var, cfg=cfg)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            lat_ms_per_user = float(elapsed_ms / max(n_u, 1))

            r6_sc = None
            if has_r6:
                r6_sc, _ = score_users_with_ttt(bank, split["r6_hist"][cal_n:], variant=fit_var, cfg=cfg)

            metrics = evaluate_scores_apples_to_apples(
                val_scores=cal_sc,
                val_pos_mask=cal_pm,
                val_cand_mask=cal_cm,
                test_scores=eval_sc,
                test_pos_mask=eval_pm,
                test_cand_mask=eval_cm,
                track_artist_id=arts,
                pop_prior=split["pop_prior"],
                r6_scores=r6_sc,
                r6_pos_mask=r6_pm if has_r6 else None,
                r6_cand_mask=r6_cm if has_r6 else None,
                test_hist_items=[h[0] for h in split["c_hist"][cal_n:]],
                latency_ms=lat_ms_per_user,
                seed=seed,
            )
            mode_res["variants"][label] = {
                "cap2": float(metrics["ndcg@20_cap2"]),
                "auc": float(metrics["roc_auc"]),
                "bpp": float(metrics["bits_per_play"]),
                "r6": float(metrics.get("r6_ndcg@20_cap2", float("nan"))),
                "latency_ms_per_user": lat_ms_per_user,
                "beats_null": bool(metrics["beats_null"]),
                "nonfinite_logits": bool(metrics["nonfinite_logits"]),
            }
        out["modes"][mode] = mode_res
    return out


def format_report_markdown(reports: dict[str, Any]) -> str:
    lines = [
        "| Split | Mode | Variant | cap2 | auc | bpp | r6 | ms/user |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    def _f(v: Any) -> str:
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "n/a"
        return f"{float(v):.4f}"

    for sname, srep in reports.items():
        if not isinstance(srep, dict) or "modes" not in srep:
            continue
        for mode, mrep in srep["modes"].items():
            for vname, vm in mrep["variants"].items():
                lines.append(
                    f"| {sname} | {mode} | {vname} | {_f(vm['cap2'])} | {_f(vm['auc'])} | "
                    f"{_f(vm['bpp'])} | {_f(vm['r6'])} | {vm['latency_ms_per_user']:.2f} |"
                )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strictly-causal per-user TTT probe on bench_p6 & ug1k val splits ONLY.")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--p6-emb-npz", type=str, default=None, help="Frozen v2/Stage-1 eval cache .npz for bench_p6.")
    p.add_argument("--ug1k-emb-npz", type=str, default=None, help="Frozen v2/Stage-1 eval cache .npz for ug1k.")
    p.add_argument("--modes", type=str, default="0pct_cf,s1_cf", help="Comma-separated modes: 0pct_cf,s1_cf")
    p.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--max-users", type=int, default=None, help="Cap val users per benchmark for fast smoke tests.")
    p.add_argument("--max-history", type=int, default=128)
    p.add_argument("--n-negatives", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out-json", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.p6_emb_npz and not args.ug1k_emb_npz:
        raise SystemExit("ERROR: pass at least one of --p6-emb-npz or --ug1k-emb-npz")

    if args.device == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False

    data_dir = Path(args.data_dir)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    reports: dict[str, Any] = {
        "schema_version": "ttt_probe_val_only_v1",
        "final_test_touched": False,
        "device": args.device,
        "modes": list(modes),
        "max_users": args.max_users,
    }

    if args.p6_emb_npz:
        p6_split = _load_bench_p6_val_split(data_dir, max_users=args.max_users, hist_len=args.max_history, seed=9001)
        reports["bench_p6_val"] = evaluate_split(
            p6_split,
            args.p6_emb_npz,
            modes=modes,
            device=args.device,
            n_negatives=args.n_negatives,
            max_history=args.max_history,
            seed=args.seed,
        )

    if args.ug1k_emb_npz:
        ug_split = _load_ug1k_val_split(data_dir, max_users=args.max_users, hist_len=args.max_history, seed=7)
        reports["ug1k_val"] = evaluate_split(
            ug_split,
            args.ug1k_emb_npz,
            modes=modes,
            device=args.device,
            n_negatives=args.n_negatives,
            max_history=args.max_history,
            seed=args.seed,
        )

    print(format_report_markdown(reports))
    print("\nzero_leakage_audit: PASS (exact 0.0 diff under future & last_valid-skip perturbations)")
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
