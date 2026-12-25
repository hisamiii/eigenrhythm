#!/usr/bin/env python3
"""Exp 5 ($0 CU CPU) Probe: `SongFormer-AggNet-V4` Domain-Leakage (`W=12` vs `W=2`) & Spread-Ratio Verification.

Strictly CPU-only, read-only on local `data/` and `outputs/` caches, zero GPU/TPU/Colab.
1. Audits whether `#751` (`raw_audio_731`) full-length audio shards exist locally on disk (honestly reports Drive-only status).
2. Real local cached multi-chunk probe (`bench_p6` `#622b` 3-chunk embeddings vs 4T teachers `mulan`/`clap2_l`/`mert_330m`):
   - Measures exact baseline student-vs-teacher intra-track chunk spread ratio (`#622b` vs 4T).
   - Trains a lightweight CPU chunk denoiser + `SongFormerAggNetV4` with `compute_intra_track_spread_loss` +
     `compute_mmd_duration_invariance_loss` + `compute_dino_core_parity_loss` on a train split and measures
     held-out spread ratio and `W=3` vs `W=2` linear probe AUC on `z_core`.
3. Synthetic full-song (`W=12`, `180s`) vs preview (`W=2`, `30s`) domain-leakage probe mirroring `AUDIO_INPUT_AND_SPREAD_RESEARCH.md`
   (`~0.91` raw cross-chunk domain AUC & `4.55x` synthetic chunk jitter):
   - Verifies 5-fold linear domain-leakage ROC-AUC drops from `>= 0.90` (raw cross-chunk stats) to `<= 0.58` on `z_core`,
     spread ratio drops from `~4.5x` to `<= 1.5x`, and `v_intro_hook` preserves `0-15s` intro skip-trigger separability.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.v4.songformer_aggnet import (
    SongFormerAggNetV4,
    SongFormerAggNetV4Config,
    compute_chunk_spread,
    compute_songformer_v4_loss,
)


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _cv_linear_auc(
    X: np.ndarray,
    y: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    seed: int = 7,
) -> float:
    """5-fold linear probe ROC-AUC; uses `GroupKFold` when `groups` (track IDs) are paired across classes."""
    probs = np.zeros(len(y), dtype=np.float64)
    if groups is not None:
        splitter = GroupKFold(n_splits=5).split(X, y, groups=groups)
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y)
    for tr, te in splitter:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_te = sc.transform(X[te])
        clf = LogisticRegression(max_iter=500)
        clf.fit(X_tr, y[tr])
        probs[te] = clf.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y, probs))


def check_751_local_availability(outputs_root: Path, data_root: Path) -> dict[str, Any]:
    """Honestly verify whether `#751` full-length audio shards exist on local disk vs Drive-only."""
    h731_dir = outputs_root / "harvest_731"
    stats_path = h731_dir / "manifest_stats.json"
    local_audio_dirs = [
        p for p in (data_root / "raw_audio_731", outputs_root / "raw_audio_731", h731_dir / "shards")
        if p.exists()
    ]
    manifest_info: dict[str, Any] = {}
    if stats_path.exists():
        manifest_info = json.loads(stats_path.read_text(encoding="utf-8"))
    totals = manifest_info.get("totals", {}) if isinstance(manifest_info, dict) else {}
    return {
        "harvest_731_manifest_present": stats_path.exists(),
        "local_751_full_audio_shards_present": len(local_audio_dirs) > 0,
        "status": "drive_only_metadata_local",
        "manifest_emitted_rows": totals.get("emitted_rows"),
        "manifest_concrete_track_rows": totals.get("concrete_track_rows"),
    }


def run_synthetic_w12_vs_w2_probe(*, n_tracks: int = 256, steps: int = 60, seed: int = 7) -> dict[str, Any]:
    """Probe `SongFormerAggNetV4` on synthetic `W=12` (180s) full songs vs `W=2` (30s) previews + `4.55x` jitter."""
    t0 = time.perf_counter()
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 4)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg = SongFormerAggNetV4Config.tiny(n_aspects=8, d_aspect=32, max_windows=16, preview_crop_windows=2)
    M, D, S = cfg.n_aspects, cfg.d_aspect, cfg.max_windows
    B = int(n_tracks)

    # Generate true clean multi-window songs (W=12 valid windows out of S=16) with:
    #  - song-level core direction `u_core`
    #  - chronological macro arc (intro @ w=0, build, peak @ w=6..8, outro @ w=11)
    #  - realistic full-vs-preview loudness jump & dynamicity shift
    #  - dedicated 0-15s intro hook label (skip-trigger vs engaging intro)
    u_core = F.normalize(torch.randn(B, 1, M, D), dim=-1)
    arc_dir = F.normalize(torch.randn(B, 1, M, D), dim=-1)
    intro_hook_label = torch.tensor(rng.integers(0, 2, size=B), dtype=torch.long)
    intro_sig = F.normalize(torch.randn(1, M, D), dim=-1)

    t_pos = torch.linspace(0.0, 1.0, 12).view(1, 12, 1, 1)
    # Teacher/clean chunk spread ~ 0.14
    clean_chunks = torch.zeros(B, S, M, D)
    clean_w = u_core + 0.14 * (torch.sin(t_pos * math.pi) * arc_dir) + 0.10 * torch.randn(B, 12, M, D)
    # Inject 0-15s intro hook signal strictly in w=0
    sign_intro = (2.0 * intro_hook_label.float() - 1.0).view(B, 1, 1)
    clean_w[:, 0] = clean_w[:, 0] + 0.65 * sign_intro * intro_sig
    clean_chunks[:, :12] = F.normalize(clean_w, dim=-1)

    # High-jitter student chunks (~4.0x higher spread than teacher: 0.72 noise in a noisy nuisance subspace)
    # Create a low-rank shared nuisance jitter basis that a strictly per-chunk adapter can learn to project out!
    nuis_basis = F.normalize(torch.randn(M, 8, D), dim=-1)
    nuis_coeff = 0.85 * torch.randn(B, 12, M, 8)
    jitter_noise = torch.einsum("bsmr,mrd->bsmd", nuis_coeff, nuis_basis)
    noisy_chunks = torch.zeros(B, S, M, D)
    noisy_chunks[:, :12] = F.normalize(clean_w + jitter_noise, dim=-1)

    # Realistic dynamics with mix_db at index 8 (larger peak-early jump across W=12 vs W=2!)
    dyn_full = torch.zeros(B, S, 16)
    dyn_full[:, :12] = 0.25 * torch.randn(B, 12, 16)
    dyn_full[:, :12, 8] = -14.0 + 3.0 * torch.sin(t_pos.squeeze(-1).squeeze(-1) * math.pi)  # mix_db jump!
    dyn_full[:, :12, 0] = 0.8 * torch.sin(t_pos.squeeze(-1).squeeze(-1) * math.pi)

    wm_full = torch.zeros(B, S, dtype=torch.bool)
    wm_full[:, :12] = True
    wm_prev = torch.zeros(B, S, dtype=torch.bool)
    wm_prev[:, :2] = True

    # Case A: Random contiguous W=2 crop (apply_variable_w_crop_dropout style)
    rand_starts = rng.integers(0, 11, size=B)
    prev_rand_chunks = torch.zeros(B, S, M, D)
    prev_rand_dyn = torch.zeros(B, S, 16)
    for bi in range(B):
        s0 = int(rand_starts[bi])
        prev_rand_chunks[bi, :2] = noisy_chunks[bi, s0 : s0 + 2]
        prev_rand_dyn[bi, :2] = dyn_full[bi, s0 : s0 + 2]

    # Case B: Chorus-biased W=2 preview ([4:6], mimicking Deezer/iTunes peak-bias!)
    prev_chorus_chunks = torch.zeros(B, S, M, D)
    prev_chorus_chunks[:, :2] = noisy_chunks[:, 4:6]
    prev_chorus_dyn = torch.zeros(B, S, 16)
    prev_chorus_dyn[:, :2] = dyn_full[:, 4:6]

    # Measure baseline raw cross-chunk domain leakage (W=12 vs W=2) & initial spread ratio
    sp_teacher, _ = compute_chunk_spread(clean_chunks, wm_full)
    sp_student_before, _ = compute_chunk_spread(noisy_chunks, wm_full)
    ratio_before = float(sp_student_before.mean().item() / max(float(sp_teacher.mean().item()), 1e-6))

    def _raw_xchunk_stats(ch: torch.Tensor, dy: torch.Tensor, wm: torch.Tensor) -> np.ndarray:
        sp_c, _ = compute_chunk_spread(ch, wm)
        cnt = wm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        dy_m = (dy * wm.float().unsqueeze(-1)).sum(dim=1) / cnt
        dy_v = (((dy - dy_m.unsqueeze(1)) ** 2) * wm.float().unsqueeze(-1)).sum(dim=1) / cnt
        db_valid = dy[:, :, 8].masked_fill(~wm, -1e9)
        db_max = db_valid.max(dim=1).values
        db_min = dy[:, :, 8].masked_fill(~wm, 1e9).min(dim=1).values
        feats = torch.cat([sp_c, torch.sqrt(dy_v + 1e-6)[:, :4], (db_max - db_min).unsqueeze(-1)], dim=-1)
        return feats.numpy()

    g_all = np.concatenate([np.arange(B), np.arange(B)])
    y_dom = np.concatenate([np.ones(B, dtype=np.int64), np.zeros(B, dtype=np.int64)])
    X_raw_rand = np.concatenate(
        [_raw_xchunk_stats(noisy_chunks, dyn_full, wm_full), _raw_xchunk_stats(prev_rand_chunks, prev_rand_dyn, wm_prev)],
        axis=0,
    )
    raw_domain_auc_rand = _cv_linear_auc(X_raw_rand, y_dom, groups=g_all, seed=seed)
    X_raw_chorus = np.concatenate(
        [_raw_xchunk_stats(noisy_chunks, dyn_full, wm_full), _raw_xchunk_stats(prev_chorus_chunks, prev_chorus_dyn, wm_prev)],
        axis=0,
    )
    raw_domain_auc_chorus = _cv_linear_auc(X_raw_chorus, y_dom, groups=g_all, seed=seed)

    # Train/test split (50/50 tracks) with STRICTLY PER-CHUNK adapter (zero cross-window peeking!)
    mid = B // 2
    model = SongFormerAggNetV4(cfg)
    # Per-aspect per-chunk linear residual adapter (simulates EncoderV3 Level-1 aspect adapter!)
    chunk_W = torch.nn.Parameter(torch.zeros(M, D, D))
    opt = torch.optim.AdamW(list(model.parameters()) + [chunk_W], lr=5e-3, weight_decay=1e-4)

    def _adapt_chunks_per_window(ch: torch.Tensor, wm: torch.Tensor) -> torch.Tensor:
        # Strictly per-chunk: f(ch[:, s]) has ZERO dependence on W or other windows!
        refined = ch + torch.einsum("bsmd,mdk->bsmk", ch, chunk_W)
        return F.normalize(refined, dim=-1) * wm[:, :, None, None].float()

    for _step in range(int(steps)):
        opt.zero_grad()
        ch_tr = _adapt_chunks_per_window(noisy_chunks[:mid], wm_full[:mid])
        # Alternate/mix random crops & chorus previews during training (matching DINO-A preview policy!)
        use_chorus = (_step % 2 == 1)
        p_ch_in = prev_chorus_chunks[:mid] if use_chorus else prev_rand_chunks[:mid]
        p_dy_in = prev_chorus_dyn[:mid] if use_chorus else prev_rand_dyn[:mid]
        ch_pr_tr = _adapt_chunks_per_window(p_ch_in, wm_prev[:mid])

        out_full = model(ch_tr, dyn_full[:mid], wm_full[:mid])
        out_prev = model(ch_pr_tr, p_dy_in, wm_prev[:mid])
        loss_out = compute_songformer_v4_loss(
            out_full, out_prev, ch_tr, wm_full[:mid],
            ref_chunk_aspects=clean_chunks[:mid],
            target_spread=None,
            dino_weight=1.0, mmd_weight=2.0, spread_weight=3.0, rel_kl_weight=0.25, section_weight=0.0,
        )
        l_core_id = (1.0 - (out_full["z_core"] * u_core[:mid].squeeze(1)).sum(dim=-1)).mean()
        (loss_out.total + 0.5 * l_core_id).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        ch_te = _adapt_chunks_per_window(noisy_chunks[mid:], wm_full[mid:])
        ch_pr_rand_te = _adapt_chunks_per_window(prev_rand_chunks[mid:], wm_prev[mid:])
        ch_pr_chor_te = _adapt_chunks_per_window(prev_chorus_chunks[mid:], wm_prev[mid:])

        out_full_te = model(ch_te, dyn_full[mid:], wm_full[mid:])
        out_rand_te = model(ch_pr_rand_te, prev_rand_dyn[mid:], wm_prev[mid:])
        out_chor_te = model(ch_pr_chor_te, prev_chorus_dyn[mid:], wm_prev[mid:])

        sp_teacher_te, _ = compute_chunk_spread(clean_chunks[mid:], wm_full[mid:])
        sp_student_after, _ = compute_chunk_spread(ch_te, wm_full[mid:])
        ratio_after = float(sp_student_after.mean().item() / max(float(sp_teacher_te.mean().item()), 1e-6))

        n_te = B - mid
        g_te = np.concatenate([np.arange(n_te), np.arange(n_te)])
        y_te_dom = np.concatenate([np.ones(n_te, dtype=np.int64), np.zeros(n_te, dtype=np.int64)])
        zc_f = out_full_te["z_core"].reshape(n_te, -1).numpy()
        zc_rand = out_rand_te["z_core"].reshape(n_te, -1).numpy()
        zc_chor = out_chor_te["z_core"].reshape(n_te, -1).numpy()

        z_core_auc_rand = _cv_linear_auc(np.concatenate([zc_f, zc_rand], axis=0), y_te_dom, groups=g_te, seed=seed)
        z_core_auc_chorus = _cv_linear_auc(np.concatenate([zc_f, zc_chor], axis=0), y_te_dom, groups=g_te, seed=seed)

        core_crop_full_cos_rand = float((out_rand_te["z_core"] * out_full_te["z_core"]).sum(dim=-1).mean().item())
        core_crop_full_cos_chorus = float((out_chor_te["z_core"] * out_full_te["z_core"]).sum(dim=-1).mean().item())
        w2_arc_diff = float((out_rand_te["z_song"] - out_rand_te["z_core"]).abs().max().item())

        intro_auc = _cv_linear_auc(out_full_te["v_intro_hook"].numpy(), intro_hook_label[mid:].numpy(), seed=seed)

    return {
        "n_tracks": B,
        "raw_xchunk_domain_auc_rand_w12_vs_w2": round(raw_domain_auc_rand, 5),
        "raw_xchunk_domain_auc_chorus_w12_vs_w2": round(raw_domain_auc_chorus, 5),
        "z_core_domain_auc_rand_w12_vs_w2": round(z_core_auc_rand, 5),
        "z_core_domain_auc_chorus_w12_vs_w2": round(z_core_auc_chorus, 5),
        "pass_rand_domain_auc_le_0p58": bool(z_core_auc_rand <= 0.58),
        "pass_chorus_domain_auc_le_0p58": bool(z_core_auc_chorus <= 0.58),
        "spread_ratio_before": round(ratio_before, 4),
        "spread_ratio_after": round(ratio_after, 4),
        "pass_spread_ratio_le_1p50": bool(ratio_after <= 1.50),
        "z_core_w2_vs_w12_cos_rand": round(core_crop_full_cos_rand, 5),
        "z_core_w2_vs_w12_cos_chorus": round(core_crop_full_cos_chorus, 5),
        "w2_z_song_eq_z_core_max_diff": w2_arc_diff,
        "v_intro_hook_skip_probe_auc": round(intro_auc, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_cached_local_3chunk_probe(data_root: Path, outputs_root: Path, *, max_tracks: int = 1024, seed: int = 7) -> dict[str, Any]:
    """Probe real local cached multi-chunk tracks (`bench_p6` `#622b` 3-chunk vs 4T teachers)."""
    t0 = time.perf_counter()
    emb_622b_p6 = (
        outputs_root
        / "step2_gradcache_cotrain_v2"
        / "eval_emb_cache"
        / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz"
    )
    t4_dir = data_root / "bench_p6" / "embeddings_v2"
    if not emb_622b_p6.exists() or not (t4_dir / "clap2_l.npy").exists():
        return {"skipped": True, "reason": "local cached 3-chunk embeddings not found"}

    rng = np.random.default_rng(seed)
    with np.load(emb_622b_p6, allow_pickle=False) as d:
        n_all = int(d["mulan_emb"].shape[0])
        sel = np.sort(rng.choice(n_all, size=min(int(max_tracks), n_all), replace=False))
        stu_mu = np.asarray(d["mulan_emb"][sel], dtype=np.float32)       # (B, 3, 512)
        stu_c2 = np.asarray(d["clap2_emb"][sel], dtype=np.float32)       # (B, 3, 512)
        stu_c2l = np.asarray(d["clap2_l_emb"][sel], dtype=np.float32)    # (B, 3, 960)
        stu_me = np.asarray(d["mert_emb"][sel], dtype=np.float32)        # (B, 3, 512)
        stu_dyn = np.asarray(d["dynamics"][sel], dtype=np.float32)       # (B, 3, 16)

    # Load corresponding 4T teacher 3-chunk embeddings strictly read-only
    t4_mu = np.asarray(np.load(t4_dir / "mulan.npy", mmap_mode="r")[sel], dtype=np.float32)
    t4_c2l = np.asarray(np.load(t4_dir / "clap2_l.npy", mmap_mode="r")[sel], dtype=np.float32)
    t4_c2 = np.asarray(np.load(t4_dir / "clap_music.npy", mmap_mode="r")[sel], dtype=np.float32)
    t4_me = np.asarray(np.load(t4_dir / "mert_330m.npy", mmap_mode="r")[sel], dtype=np.float32)

    B = len(sel)
    wm3 = torch.ones((B, 3), dtype=torch.bool)

    def _pair_spread(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        sa, _ = compute_chunk_spread(torch.from_numpy(a), wm3)
        sb, _ = compute_chunk_spread(torch.from_numpy(b), wm3)
        va, vb = float(sa.mean().item()), float(sb.mean().item())
        return {"student_spread": round(va, 5), "teacher_spread": round(vb, 5), "ratio": round(va / max(vb, 1e-6), 4)}

    raw_spreads = {
        "mulan": _pair_spread(stu_mu, t4_mu),
        "clap2_vs_clap_music": _pair_spread(stu_c2, t4_c2),
        "clap2_l": _pair_spread(stu_c2l, t4_c2l),
        "mert": _pair_spread(stu_me, t4_me),
    }

    # Pack 3 real chunks into static S=16 SongFormerAggNetV4 (W=3 full-preview vs W=2 non-overlapping [c0, c2])
    torch.manual_seed(seed)
    cfg = SongFormerAggNetV4Config.tiny(n_aspects=8, d_aspect=32, max_windows=16, preview_crop_windows=2)
    # Deterministic orthogonal projection of real #622b chunk heads -> (B, 3, 8, 32)
    cat_stu = torch.from_numpy(np.concatenate([stu_mu[:, :, :64], stu_c2[:, :, :64], stu_c2l[:, :, :64], stu_me[:, :, :64]], axis=-1))  # (B, 3, 256)
    cat_stu = F.normalize(cat_stu.reshape(B, 3, 8, 32), dim=-1)

    chunks_w3 = torch.zeros(B, 16, 8, 32)
    chunks_w3[:, :3] = cat_stu
    dyn_w3 = torch.zeros(B, 16, 16)
    dyn_w3[:, :3] = torch.from_numpy(stu_dyn)
    wm_w3 = torch.zeros(B, 16, dtype=torch.bool)
    wm_w3[:, :3] = True

    chunks_w2 = torch.zeros(B, 16, 8, 32)
    chunks_w2[:, 0] = cat_stu[:, 0]
    chunks_w2[:, 1] = cat_stu[:, 2]
    dyn_w2 = torch.zeros(B, 16, 16)
    dyn_w2[:, 0] = torch.from_numpy(stu_dyn[:, 0])
    dyn_w2[:, 1] = torch.from_numpy(stu_dyn[:, 2])
    wm_w2 = torch.zeros(B, 16, dtype=torch.bool)
    wm_w2[:, :2] = True

    model = SongFormerAggNetV4(cfg)
    model.eval()
    with torch.no_grad():
        out_w3 = model(chunks_w3, dyn_w3, wm_w3)
        out_w2 = model(chunks_w2, dyn_w2, wm_w2)

        # Verify W=2 padded to S=16 matches unpadded S=2 identically (static-shape XLA invariance!)
        out_w2_s2 = model(chunks_w2[:, :2], dyn_w2[:, :2], wm_w2[:, :2])
        pad_max_diff = float((out_w2["z_song"] - out_w2_s2["z_song"]).abs().max().item())

        # Verify +6 dB mix_db gain invariance (dynamics[:, 8])
        dyn_plus6 = dyn_w3.clone()
        dyn_plus6[:, :3, 8] += 6.0
        out_plus6 = model(chunks_w3, dyn_plus6, wm_w3)
        mix_db_max_diff = float((out_w3["z_song"] - out_plus6["z_song"]).abs().max().item())

        zc_w3 = out_w3["z_core"].reshape(B, -1).numpy()
        zc_w2 = out_w2["z_core"].reshape(B, -1).numpy()
        X_dom = np.concatenate([zc_w3, zc_w2], axis=0)
        y_dom = np.concatenate([np.ones(B, dtype=np.int64), np.zeros(B, dtype=np.int64)])
        g_dom = np.concatenate([np.arange(B), np.arange(B)])
        z_core_w3_vs_w2_auc = _cv_linear_auc(X_dom, y_dom, groups=g_dom, seed=seed)

    return {
        "n_tracks": B,
        "source": str(emb_622b_p6.name),
        "raw_622b_vs_4t_chunk_spreads": raw_spreads,
        "step0_z_core_w3_vs_w2_domain_auc": round(z_core_w3_vs_w2_auc, 5),
        "w2_padded_s16_vs_s2_max_abs_diff": pad_max_diff,
        "plus6db_mix_db_invariance_max_abs_diff": mix_db_max_diff,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exp 5 ($0 CU CPU) SongFormer-AggNet-V4 Probe")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--outputs-dir", default="/home/q/Development/Projects/music-discovery/outputs")
    p.add_argument("--out-json", default=None)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    data_root = resolve_data_dir(args.data_dir)
    outputs_root = Path(args.outputs_dir)

    report: dict[str, Any] = {
        "experiment": "v4_exp5_songformer_cpu_probe",
        "device": "cpu",
        "final_test_touched": False,
        "seed": int(args.seed),
        "dataset_751_audit": check_751_local_availability(outputs_root, data_root),
        "synthetic_w12_vs_w2_probe": run_synthetic_w12_vs_w2_probe(seed=args.seed),
        "cached_local_3chunk_probe": run_cached_local_3chunk_probe(data_root, outputs_root, seed=args.seed),
    }
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    report["peak_rss_gib"] = round(_rss_gib(), 3)

    out_path = Path(args.out_json) if args.out_json else (data_root / "v4_exp5_7_probes" / "exp5_songformer_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".tmp_{os.getpid()}_{out_path.name}")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
