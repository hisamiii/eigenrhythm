#!/usr/bin/env python3
"""Strict 100% audio-inductive eval of Step 1 `TasteXfmr-causal22k` vs `#653` and `4T` (`#654`).

Reuses every single loader, `mean_l2` store builder, ranking metric, temperature calibrator,
noise-mutant check, quartile breakdown, and val-tuned blend directly from
`scripts/eval_tastexfmr_vs_4t.py` (zero copy-pasted eval math).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_tastexfmr_vs_4t import (  # noqa: E402
    AUDIT_SCORES_NPZ,
    OUT_DIR as BASE_OUT_DIR,
    P6_NPZ,
    UG_NPZ,
    _mem_snap,
    build_v231_store_from_eval_npz,
    compute_v231_linear_scores_p6,
    compute_v231_linear_scores_ug1k,
    eval_score_matrix,
    load_bench_p6_data,
    load_p3v2_checkpoint,
    load_ug1k_data,
    make_noise_mutant_store,
    paired_wilcoxon,
    quartile_breakdown,
    val_tuned_blend,
)

from eigenrhythm.taste_xfmr.eval_bridge import score_user_histories_with_tastexfmr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate TasteXfmr-causal22k checkpoints vs #653 & 4T.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hist-len", type=int, default=256)
    ap.add_argument("--ckpt", action="append", required=True, help="NAME=PATH checkpoint spec (repeatable).")
    ap.add_argument("--p6-npz", default=None, help="Override bench_p6 eval embedding .npz (defaults to v2.3.1-polish cache).")
    ap.add_argument("--ug-npz", default=None, help="Override ug1k eval embedding .npz (defaults to v2.3.1-polish cache).")
    ap.add_argument("--cf-cache-dir", default=None, help="Override inductive CF cache dir when recomputing linear scores.")
    ap.add_argument("--lin-cache-npz", default=None, help="Optional cached linear PA/S1 scores .npz (computed fresh if omitted/missing).")
    ap.add_argument("--lin-label", default="v231", help="Label prefix for the encoder linear PA/S1 baselines.")
    ap.add_argument("--p6-s2-scores-npz", default=None, help="Optional bench_p6 s2_w2 val/test scores .npz for val-tuned blends.")
    ap.add_argument("--ug-s2-scores-npz", default=None, help="Optional ug1k s2_w2 val/test scores .npz for val-tuned blends.")
    ap.add_argument("--out-json", default="outputs/step1_causal22k/eval_results.json")
    args = ap.parse_args()

    if "expandable_segments" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
        raise RuntimeError("Refusing expandable_segments on gfx1151")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    use_bf16 = device.type == "cuda" and bool(torch.cuda.is_bf16_supported())

    p6_data = load_bench_p6_data(seed=2026)
    ug_data = load_ug1k_data(seed=7)

    with np.load(AUDIT_SCORES_NPZ, allow_pickle=False) as z:
        ref_4t = {
            "p6_pa_4t": z["p6_pa_4t"].astype(np.float32),
            "p6_s1_w2_4t": z["p6_s1_wave2_4t"].astype(np.float32),
            "p6_s2_w2_4t": z["p6_s2_wave2_4t"].astype(np.float32),
            "p6_s1_w3_4t": z["p6_s1_wave3_4t"].astype(np.float32),
            "ug_pa_4t": z["ug_pa_4t"].astype(np.float32),
            "ug_s1_w2_4t": z["ug_s1_wave2_4t"].astype(np.float32),
            "ug_s2_w2_4t": z["ug_s2_wave2_4t"].astype(np.float32),
            "ug_s1_w3_4t": z["ug_s1_wave3_4t"].astype(np.float32),
            "ug_s2_w3_4t": z["ug_s2_wave3_4t"].astype(np.float32),
        }

    p6_npz_path = Path(args.p6_npz) if args.p6_npz else P6_NPZ
    ug_npz_path = Path(args.ug_npz) if args.ug_npz else UG_NPZ
    cf_cache_dir = Path(args.cf_cache_dir) if args.cf_cache_dir else None
    lin_label = str(args.lin_label)
    using_default_npz = (args.p6_npz is None) and (args.ug_npz is None)

    if args.lin_cache_npz:
        lin_cache = Path(args.lin_cache_npz)
    elif using_default_npz:
        lin_cache = BASE_OUT_DIR / "lin_scores_cache.npz"
    else:
        lin_cache = None

    if lin_cache is not None and lin_cache.is_file():
        with np.load(lin_cache, allow_pickle=False) as lz:
            p6_lin = {k: lz[f"p6_{k}"].astype(np.float32) for k in ("pa_val", "pa_test", "s1_val", "s1_test")}
            ug_lin = {k: lz[f"ug_{k}"].astype(np.float32) for k in ("pa_val", "pa_test", "s1_val", "s1_test")}
    else:
        print(f"[causal22k-eval] computing linear PA/S1 scores from {p6_npz_path.name} & {ug_npz_path.name} (cf_cache={cf_cache_dir})", flush=True)
        p6_lin = compute_v231_linear_scores_p6(
            p6_data, seed=7, emb_npz=p6_npz_path, cf_cache_dir=cf_cache_dir, device=device
        )
        ug_lin = compute_v231_linear_scores_ug1k(
            ug_data, seed=7, emb_npz=ug_npz_path, cf_cache_dir=cf_cache_dir, device=device
        )
        if lin_cache is not None:
            lin_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                lin_cache,
                **{f"p6_{k}": v for k, v in p6_lin.items()},
                **{f"ug_{k}": v for k, v in ug_lin.items()},
            )

    p6_s2_scores: tuple[np.ndarray, np.ndarray] | None = None
    ug_s2_scores: tuple[np.ndarray, np.ndarray] | None = None
    if args.p6_s2_scores_npz and Path(args.p6_s2_scores_npz).is_file():
        with np.load(args.p6_s2_scores_npz, allow_pickle=False) as z:
            p6_s2_scores = (z["val"].astype(np.float32), z["test"].astype(np.float32))
    if args.ug_s2_scores_npz and Path(args.ug_s2_scores_npz).is_file():
        with np.load(args.ug_s2_scores_npz, allow_pickle=False) as z:
            ug_s2_scores = (z["val"].astype(np.float32), z["test"].astype(np.float32))
    s2_w2_cached = (p6_s2_scores is not None) and (ug_s2_scores is not None)

    report: dict[str, Any] = {
        "schema_version": "step1_causal22k_eval_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "hist_len": int(args.hist_len),
        "p6_npz": str(p6_npz_path),
        "ug_npz": str(ug_npz_path),
        "lin_label": lin_label,
        "transductive_z_tgt_used": False,
        "final_test_touched": False,
        "baselines": {"bench_p6": {}, "ug1k": {}},
        "models": {},
        "blends": {"bench_p6": {}, "ug1k": {}},
        "mutants": {},
        "entropy_quartiles": {},
        "paired_wilcoxon": {},
        "s2_w2_cached": bool(s2_w2_cached),
    }
    p6_pu: dict[str, np.ndarray] = {}
    ug_pu: dict[str, np.ndarray] = {}

    for k, m in [
        ("4t_pa", ref_4t["p6_pa_4t"]),
        ("4t_s1_w2", ref_4t["p6_s1_w2_4t"]),
        ("4t_s2_w2", ref_4t["p6_s2_w2_4t"]),
        ("4t_s1_w3", ref_4t["p6_s1_w3_4t"]),
    ]:
        met, pu = eval_score_matrix(m, None, p6_data, suite="bench_p6")
        report["baselines"]["bench_p6"][k] = met
        p6_pu[k] = pu
    for k, vt, tt in [(f"{lin_label}_pa_lin", p6_lin["pa_val"], p6_lin["pa_test"]), (f"{lin_label}_s1_w2_lin", p6_lin["s1_val"], p6_lin["s1_test"])]:
        met, pu = eval_score_matrix(tt, vt, p6_data, suite="bench_p6")
        report["baselines"]["bench_p6"][k] = met
        p6_pu[k] = pu
    if p6_s2_scores is not None:
        met, pu = eval_score_matrix(p6_s2_scores[1], p6_s2_scores[0], p6_data, suite="bench_p6")
        report["baselines"]["bench_p6"][f"{lin_label}_s2_w2"] = met
        p6_pu[f"{lin_label}_s2_w2"] = pu

    for k, m in [
        ("4t_pa", ref_4t["ug_pa_4t"]),
        ("4t_s1_w2", ref_4t["ug_s1_w2_4t"]),
        ("4t_s2_w2", ref_4t["ug_s2_w2_4t"]),
        ("4t_s1_w3", ref_4t["ug_s1_w3_4t"]),
        ("4t_s2_w3", ref_4t["ug_s2_w3_4t"]),
    ]:
        met, pu = eval_score_matrix(m, None, ug_data, suite="ug1k")
        report["baselines"]["ug1k"][k] = met
        ug_pu[k] = pu
    for k, vt, tt in [(f"{lin_label}_pa_lin", ug_lin["pa_val"], ug_lin["pa_test"]), (f"{lin_label}_s1_w2_lin", ug_lin["s1_val"], ug_lin["s1_test"])]:
        met, pu = eval_score_matrix(tt, vt, ug_data, suite="ug1k")
        report["baselines"]["ug1k"][k] = met
        ug_pu[k] = pu
    if ug_s2_scores is not None:
        met, pu = eval_score_matrix(ug_s2_scores[1], ug_s2_scores[0], ug_data, suite="ug1k")
        report["baselines"]["ug1k"][f"{lin_label}_s2_w2"] = met
        ug_pu[f"{lin_label}_s2_w2"] = pu

    p6_store = build_v231_store_from_eval_npz(p6_npz_path, mode="mean_l2")
    ug_store = build_v231_store_from_eval_npz(ug_npz_path, mode="mean_l2")
    hist_len = int(args.hist_len)
    cached_tx: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"bench_p6": {}, "ug1k": {}}

    for spec in args.ckpt:
        name, path_str = spec.split("=", 1)
        ckpt_path = Path(path_str)
        model, meta = load_p3v2_checkpoint(ckpt_path, device)
        report["models"][name] = {"meta": meta, "bench_p6": {}, "ug1k": {}}
        print(f"\n=== Evaluating {name} (step={meta['selected_step']}, hist_len={hist_len}) ===", flush=True)

        for mode in ("0pct_cf", "s1_cf"):
            inc_cf = mode != "0pct_cf"
            sc_p6_val, _ = score_user_histories_with_tastexfmr(
                model, p6_store, p6_data["val_hist"], include_cf=inc_cf, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_p6_test, lat_p6 = score_user_histories_with_tastexfmr(
                model, p6_store, p6_data["test_hist"], include_cf=inc_cf, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_p6_r6, _ = score_user_histories_with_tastexfmr(
                model, p6_store, p6_data["r6_hist"], include_cf=inc_cf, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            met_p6, pu_p6 = eval_score_matrix(sc_p6_test, sc_p6_val, p6_data, suite="bench_p6", scores_r6=sc_p6_r6)
            met_p6["latency_ms_per_user"] = round(lat_p6, 3)
            report["models"][name]["bench_p6"][mode] = met_p6
            p6_pu[f"{name}_{mode}"] = pu_p6
            cached_tx["bench_p6"][f"{name}_{mode}"] = (sc_p6_val, sc_p6_test)

            sc_ug_val, _ = score_user_histories_with_tastexfmr(
                model, ug_store, ug_data["val_hist"], include_cf=inc_cf, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_ug_test, lat_ug = score_user_histories_with_tastexfmr(
                model, ug_store, ug_data["test_hist"], include_cf=inc_cf, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            sc_ug_r6, _ = score_user_histories_with_tastexfmr(
                model, ug_store, ug_data["r6_hist"], include_cf=inc_cf, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
            )
            met_ug, pu_ug = eval_score_matrix(sc_ug_test, sc_ug_val, ug_data, suite="ug1k", scores_r6=sc_ug_r6)
            met_ug["latency_ms_per_user"] = round(lat_ug, 3)
            report["models"][name]["ug1k"][mode] = met_ug
            ug_pu[f"{name}_{mode}"] = pu_ug
            cached_tx["ug1k"][f"{name}_{mode}"] = (sc_ug_val, sc_ug_test)

            print(
                f"  [{mode:7s}] p6: cold={met_p6['cold_ndcg@20']:.5f} peak={met_p6['cold_ndcg@20_peak']:.5f} r6={met_p6.get('r6_ndcg@20',0):.5f} auc={met_p6['roc_auc']:.5f} bpp={met_p6['bpp']:.4f} ent={met_p6['artist_entropy@20']:.4f} ({lat_p6:.2f}ms/u)"
                f" | ug: cold={met_ug['cold_ndcg@20']:.5f} ultra={met_ug['ultra_underground']:.5f} indie={met_ug['indie']:.5f} r6={met_ug.get('r6_ndcg@20',0):.5f} auc={met_ug['roc_auc']:.5f} bpp={met_ug['bpp']:.4f} ent={met_ug['artist_entropy@20']:.4f} ({lat_ug:.2f}ms/u)",
                flush=True,
            )

        # Noise mutant check (required for every evaluated checkpoint)
        np6 = make_noise_mutant_store(p6_store, seed=1337)
        nug = make_noise_mutant_store(ug_store, seed=1337)
        mp6_sc, _ = score_user_histories_with_tastexfmr(
            model, np6, p6_data["test_hist"], include_cf=True, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
        )
        mug_sc, _ = score_user_histories_with_tastexfmr(
            model, nug, ug_data["test_hist"], include_cf=True, hist_len=hist_len, batch_size=args.batch_size, device=device, use_bf16=use_bf16
        )
        mp6_m, _ = eval_score_matrix(mp6_sc, None, p6_data, suite="bench_p6", seed=1337)
        mug_m, _ = eval_score_matrix(mug_sc, None, ug_data, suite="ug1k", seed=1337)
        ok_p6 = (mp6_m["cold_ndcg@20"] < 0.015) and (0.48 <= mp6_m["roc_auc"] <= 0.52)
        ok_ug = (mug_m["cold_ndcg@20"] < 0.015) and (0.48 <= mug_m["roc_auc"] <= 0.52)
        report["mutants"][name] = {
            "bench_p6": {"passed": bool(ok_p6), "cold_ndcg@20": mp6_m["cold_ndcg@20"], "roc_auc": mp6_m["roc_auc"]},
            "ug1k": {"passed": bool(ok_ug), "cold_ndcg@20": mug_m["cold_ndcg@20"], "roc_auc": mug_m["roc_auc"]},
        }
        print(f"  [mutant] p6 pass={ok_p6} ndcg={mp6_m['cold_ndcg@20']:.5f} auc={mp6_m['roc_auc']:.5f} | ug pass={ok_ug} ndcg={mug_m['cold_ndcg@20']:.5f} auc={mug_m['roc_auc']:.5f}", flush=True)
        assert ok_p6 and ok_ug, (
            f"Fail-closed noise mutant gate FAILED for {name}: "
            f"p6(pass={ok_p6}, ndcg={mp6_m['cold_ndcg@20']:.5f}, auc={mp6_m['roc_auc']:.5f}) "
            f"ug(pass={ok_ug}, ndcg={mug_m['cold_ndcg@20']:.5f}, auc={mug_m['roc_auc']:.5f})"
        )
        del np6, nug, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Val-tuned blends with linear PA, Stage-1 w2, and optional Stage-2 w2
        for mode, lv_k, lt_k, tag in (
            ("0pct_cf", "pa_val", "pa_test", "pa"),
            ("s1_cf", "s1_val", "s1_test", "s1_w2"),
        ):
            mkey = f"{name}_{mode}"
            bname = f"{mkey}_plus_{tag}"
            p6_tv, p6_tt = cached_tx["bench_p6"][mkey]
            ug_tv, ug_tt = cached_tx["ug1k"][mkey]
            b_p6, pu_bp6, _ = val_tuned_blend(p6_tv, p6_lin[lv_k], p6_tt, p6_lin[lt_k], p6_data, suite="bench_p6")
            b_ug, pu_bug, _ = val_tuned_blend(ug_tv, ug_lin[lv_k], ug_tt, ug_lin[lt_k], ug_data, suite="ug1k")
            report["blends"]["bench_p6"][bname] = b_p6
            report["blends"]["ug1k"][bname] = b_ug
            p6_pu[bname] = pu_bp6
            ug_pu[bname] = pu_bug
            print(
                f"  [blend] {bname}: p6 a={b_p6['val_tuned_alpha_tx']:.2f} cold={b_p6['test_metrics']['cold_ndcg@20']:.5f} auc={b_p6['test_metrics']['roc_auc']:.5f} bpp={b_p6['test_metrics']['bpp']:.4f}"
                f" | ug a={b_ug['val_tuned_alpha_tx']:.2f} cold={b_ug['test_metrics']['cold_ndcg@20']:.5f} ultra={b_ug['test_metrics']['ultra_underground']:.5f} indie={b_ug['test_metrics']['indie']:.5f} auc={b_ug['test_metrics']['roc_auc']:.5f} bpp={b_ug['test_metrics']['bpp']:.4f}",
                flush=True,
            )

        if p6_s2_scores is not None and ug_s2_scores is not None:
            mkey = f"{name}_s1_cf"
            bname = f"{mkey}_plus_s2_w2"
            p6_tv, p6_tt = cached_tx["bench_p6"][mkey]
            ug_tv, ug_tt = cached_tx["ug1k"][mkey]
            b_p6, pu_bp6, _ = val_tuned_blend(p6_tv, p6_s2_scores[0], p6_tt, p6_s2_scores[1], p6_data, suite="bench_p6")
            b_ug, pu_bug, _ = val_tuned_blend(ug_tv, ug_s2_scores[0], ug_tt, ug_s2_scores[1], ug_data, suite="ug1k")
            report["blends"]["bench_p6"][bname] = b_p6
            report["blends"]["ug1k"][bname] = b_ug
            p6_pu[bname] = pu_bp6
            ug_pu[bname] = pu_bug
            print(
                f"  [blend] {bname}: p6 a={b_p6['val_tuned_alpha_tx']:.2f} cold={b_p6['test_metrics']['cold_ndcg@20']:.5f} auc={b_p6['test_metrics']['roc_auc']:.5f} bpp={b_p6['test_metrics']['bpp']:.4f}"
                f" | ug a={b_ug['val_tuned_alpha_tx']:.2f} cold={b_ug['test_metrics']['cold_ndcg@20']:.5f} ultra={b_ug['test_metrics']['ultra_underground']:.5f} indie={b_ug['test_metrics']['indie']:.5f} auc={b_ug['test_metrics']['roc_auc']:.5f} bpp={b_ug['test_metrics']['bpp']:.4f}",
                flush=True,
            )

        # Paired Wilcoxon vs 4T & encoder linear
        for mkey in (f"{name}_s1_cf", f"{name}_s1_cf_plus_s1_w2"):
            report["paired_wilcoxon"][f"p6_{mkey}_vs_4t_s1_w2"] = paired_wilcoxon(p6_pu[mkey], p6_pu["4t_s1_w2"])
            report["paired_wilcoxon"][f"p6_{mkey}_vs_{lin_label}_s1_w2_lin"] = paired_wilcoxon(p6_pu[mkey], p6_pu[f"{lin_label}_s1_w2_lin"])
            report["paired_wilcoxon"][f"ug_{mkey}_vs_4t_s1_w2"] = paired_wilcoxon(ug_pu[mkey], ug_pu["4t_s1_w2"])
            report["paired_wilcoxon"][f"ug_{mkey}_vs_{lin_label}_s1_w2_lin"] = paired_wilcoxon(ug_pu[mkey], ug_pu[f"{lin_label}_s1_w2_lin"])
        if p6_s2_scores is not None and ug_s2_scores is not None:
            mkey = f"{name}_s1_cf_plus_s2_w2"
            report["paired_wilcoxon"][f"p6_{mkey}_vs_4t_s2_w2"] = paired_wilcoxon(p6_pu[mkey], p6_pu["4t_s2_w2"])
            report["paired_wilcoxon"][f"ug_{mkey}_vs_4t_s2_w2"] = paired_wilcoxon(ug_pu[mkey], ug_pu["4t_s2_w2"])

    report["entropy_quartiles"]["bench_p6"] = quartile_breakdown(p6_data["artist_entropy"], p6_pu, "4t_s1_w2")
    report["entropy_quartiles"]["ug1k"] = quartile_breakdown(ug_data["artist_entropy"], ug_pu, "4t_s1_w2")
    report["memory"] = _mem_snap()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[causal22k-eval] saved {out_p} mem={report['memory']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
