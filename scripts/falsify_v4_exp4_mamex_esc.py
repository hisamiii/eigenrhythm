#!/usr/bin/env python3
"""$0 CU CPU-only falsification probe for V4 Experiments 4a (ESC) & 4b (MAMEX).

Hard invariants:
  - 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), read-only (`?mode=ro`).
  - Zero access to sealed `final_test`, zero mutation of `data/` or `outputs/`.
  - Single source of truth: imports `v2_inductive_eval`, `eval_bet12_stage2_w2a`, and `v4.mamex_router`.
  - All router weights/hyperparameters fit strictly on disjoint external users (`overlap_with_bench_users == 0`),
    evaluated zero-shot on `ug1k` cold unseen-artist test users.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/q/Development/Projects/music-discovery")
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT), str(MAIN_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig  # noqa: E402
from eigenrhythm.encoder_v3.config import EncoderV3Config  # noqa: E402
from eigenrhythm.encoder_v3.model import EncoderV3ChunkAggNet  # noqa: E402
from eigenrhythm.v4.mamex_router import (  # noqa: E402
    MAMEXModalityRouter,
    MAMEXRouterConfig,
    build_candidate_modality_features_np,
    build_user_modality_features_np,
)


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _resolve_main_path(rel: str, root: Path) -> Path:
    p = root / rel
    if p.exists():
        return p
    alt = MAIN_REPO / rel
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Missing artifact {rel} under {root} or {MAIN_REPO}")


def run_exp4a_esc_parity(ckpt_path: Path) -> dict[str, Any]:
    """Verify exact step-0 parity (max_abs_diff < 1e-6) and live esc_alpha grads on real #622b checkpoint."""
    t0 = time.perf_counter()
    torch.manual_seed(7)

    # 1. Load #622b checkpoint once into CPU RAM
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = payload.get("model_state", payload)
    ema_obj = payload.get("ema_state")
    merged_sd = dict(raw_sd)
    if isinstance(ema_obj, dict) and isinstance(ema_obj.get("shadow"), dict):
        merged_sd.update(ema_obj["shadow"])
    cleaned = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in merged_sd.items()
        if isinstance(v, torch.Tensor)
    }

    # Build EncoderV2Base (v2.3.1-polish = exact #622b geometry) with use_esc=False vs use_esc=True
    cfg_base = EncoderV2BaseConfig.v231_polish(with_teacher_heads=False, drop_ratio=0.0, attn_impl="sdpa")
    cfg_esc = EncoderV2BaseConfig.v231_polish(with_teacher_heads=False, drop_ratio=0.0, attn_impl="sdpa")
    cfg_esc.use_esc = True
    cfg_esc.esc_start_layer = 4

    m_base = EncoderV2Base(cfg_base).eval()
    m_esc = EncoderV2Base(cfg_esc).eval()

    base_keys = set(m_base.state_dict().keys())
    loadable = {k: v for k, v in cleaned.items() if k in base_keys and tuple(v.shape) == tuple(m_base.state_dict()[k].shape)}
    m_base.load_state_dict(loadable, strict=False)
    res_esc = m_esc.load_state_dict(loadable, strict=False)

    # Deterministic synthetic STFT features (B=2, 240, 360 -> 60 tokens; fast on CPU, exact op parity)
    g = torch.Generator().manual_seed(42)
    feats = torch.randn(2, 240, 360, generator=g)
    aux_stats = torch.randn(2, 360, 4, generator=g)

    with torch.no_grad():
        out_base = m_base.forward_features(feats, aux_stats, return_teacher=False)
        out_esc = m_esc.forward_features(feats, aux_stats, return_teacher=False)

    head_diffs: dict[str, float] = {}
    for k in ("mulan_emb", "clap2_emb", "clap2_l_emb", "mert_emb", "cf_emb", "stream_compact", "stem_active", "dynamics_16", "trajectory"):
        if k in out_base and k in out_esc:
            head_diffs[k] = float((out_base[k].float() - out_esc[k].float()).abs().max().item())
    max_diff_v2 = max(head_diffs.values())

    # 2. Verify live gradients on esc_alpha (blocks 4..11) using directional cosine loss + non-zero shift
    m_esc.train()
    out_tr = m_esc.forward_features(feats, aux_stats, return_teacher=False)
    tg = torch.Generator().manual_seed(99)
    t_mu = torch.randn(out_tr["mulan_emb"].shape, generator=tg)
    t_cf = torch.randn(out_tr["cf_emb"].shape, generator=tg)
    t_c2l = torch.randn(out_tr["clap2_l_emb"].shape, generator=tg)
    loss = -(out_tr["mulan_emb"] * t_mu).mean() - (out_tr["cf_emb"] * t_cf).mean() - (out_tr["clap2_l_emb"] * t_c2l).mean()
    loss.backward()
    alpha_grads: dict[str, float] = {}
    n_live = 0
    for li, blk in enumerate(m_esc.layers):
        if blk.esc_alpha is not None:
            gv = float(blk.esc_alpha.grad.abs().max().item()) if blk.esc_alpha.grad is not None else 0.0
            alpha_grads[f"L{li}"] = gv
            if math.isfinite(gv) and gv > 0.0:
                n_live += 1

    # Perturb alpha_l = 0.05 and verify output responds cleanly
    m_esc.eval()
    with torch.no_grad():
        for blk in m_esc.layers:
            if blk.esc_alpha is not None:
                blk.esc_alpha.fill_(0.05)
        out_pert = m_esc.forward_features(feats, aux_stats, return_teacher=False)
    pert_shift = float((out_pert["mulan_emb"].float() - out_base["mulan_emb"].float()).abs().max().item())

    # 3. Also verify EncoderV3ChunkAggNet.from_622b_warmstart(..., use_esc=True) tiny parity
    v3_cfg_0 = EncoderV3Config.tiny(use_esc=False, esc_start_layer=2)
    v3_cfg_1 = EncoderV3Config.tiny(use_esc=True, esc_start_layer=2)
    v3_0 = EncoderV3ChunkAggNet(v3_cfg_0).eval()
    v3_1 = EncoderV3ChunkAggNet(v3_cfg_1).eval()
    v3_1.load_state_dict(v3_0.state_dict(), strict=False)
    with torch.no_grad():
        o3_0 = v3_0.forward_chunk(feats, aux_stats)
        o3_1 = v3_1.forward_chunk(feats, aux_stats)
    v3_max_diff = float((o3_0["chunk_aspects"].float() - o3_1["chunk_aspects"].float()).abs().max().item())

    n_loaded_tensors = len(loadable)
    del m_base, m_esc, v3_0, v3_1, payload, cleaned, loadable
    gc.collect()

    passed = (max_diff_v2 < 1e-6) and (v3_max_diff < 1e-6) and (n_live == 8) and (pert_shift > 1e-4)
    return {
        "gate_passed": bool(passed),
        "ckpt_path": str(ckpt_path),
        "loaded_tensors": n_loaded_tensors,
        "esc_missing_keys": [k for k in res_esc.missing_keys if "esc_alpha" in k],
        "max_abs_diff_622b_step0": max_diff_v2,
        "per_head_max_abs_diff": head_diffs,
        "v3_tiny_max_abs_diff": v3_max_diff,
        "esc_alpha_live_grad_layers": n_live,
        "esc_alpha_grad_norms": alpha_grads,
        "perturbed_alpha005_mulan_shift": pert_shift,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rss_gib": round(_rss_gib(), 3),
    }


def _zscore_cols_per_user(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=1, keepdims=True)
    sd = np.maximum(mat.std(axis=1, keepdims=True), 1e-6)
    return ((mat - mu) / sd).astype(np.float32)


def run_exp4b_prep_base(data_root: Path, cache_dir: Path, *, seed: int = 7) -> Path:
    """Stage 1 of Exp 4b: build & save trimmed pure-audio #622b ug1k views, then exit to release RAM."""
    from eigenrhythm.bench.v2_inductive_eval import build_rich_encoder_views

    t0 = time.perf_counter()
    ug_dir = _resolve_main_path("data/bench_underground_1k", data_root)
    emb_npz = _resolve_main_path(
        "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
        "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz",
        data_root,
    )
    dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

    views, _, _ = build_rich_encoder_views(
        emb_npz, raw_loudness=mix_db_ug, include_cf_enc=False, use_trajectory=True, device="cpu", seed=seed
    )
    keep_vkeys = (
        "mu_s", "r_mu_s", "mu_st", "r_mu_st",
        "clap2_s", "r_clap2_s", "clap2_st", "r_clap2_st",
        "mert_s", "r_mert_s", "mert_std", "r_mert_std",
        "stems_w", "r_stems_w", "omar_k_st", "r_omar_k_st",
        "clap2_l_s", "r_clap2_l_s",
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_p = cache_dir / "exp4b_base_views.npz"
    payload = {k: np.asarray(views[k], dtype=np.float32) for k in keep_vkeys}
    payload["mix_db_ug"] = mix_db_ug.astype(np.float32)
    np.savez(out_p, **payload)
    print(f"[exp4b:prep_base] saved {out_p} in {time.perf_counter()-t0:.1f}s (rss={_rss_gib():.2f} GiB)", flush=True)
    return out_p


def run_exp4b_prep_vocal(data_root: Path, cache_dir: Path, *, seed: int = 7) -> Path:
    """Stage 2 of Exp 4b: build & save Qwen3-ASR AuT vocal_orth + noise_vocal in a fresh process."""
    from scripts.eval_bet12_stage2_w2a import _build_vocal_views

    t0 = time.perf_counter()
    emb_npz = _resolve_main_path(
        "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
        "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz",
        data_root,
    )
    aut_npz = _resolve_main_path("outputs/bet12_vocal_shootout/ug1k_v_qwen3_asr.npz", data_root)
    base_p = cache_dir / "exp4b_base_views.npz"
    with np.load(base_p, allow_pickle=False) as db:
        mix_db_ug = np.asarray(db["mix_db_ug"], dtype=np.float32)
        X_base_concat = np.concatenate(
            [db["mu_s"][:, :256], db["clap2_s"][:, :256], db["mert_s"][:, :256], db["clap2_l_s"][:, :256]],
            axis=1,
        ).astype(np.float32)
    with np.load(emb_npz, allow_pickle=False) as d_emb:
        voc_act = np.asarray(d_emb["stem_active"], dtype=np.float32).mean(axis=1)[:, 3]

    v_views, v_health, r2_v = _build_vocal_views(aut_npz, X_base_concat, mix_db_ug, voc_act, device="cpu", seed=seed)
    out_p = cache_dir / "exp4b_vocal_views.npz"
    meta_bytes = np.frombuffer(
        json.dumps({"r2_v": float(r2_v), "vocal_health_ok": bool(v_health["vocal_orth"]["ok"])}).encode("utf-8"),
        dtype=np.uint8,
    )
    np.savez(
        out_p,
        vocal_orth_emb=np.asarray(v_views["vocal_orth"]["emb"], dtype=np.float32),
        vocal_orth_rhub=np.asarray(v_views["vocal_orth"]["rhub"], dtype=np.float32),
        noise_vocal_emb=np.asarray(v_views["noise_vocal"]["emb"], dtype=np.float32),
        noise_vocal_rhub=np.asarray(v_views["noise_vocal"]["rhub"], dtype=np.float32),
        meta_json=meta_bytes,
    )
    print(f"[exp4b:prep_vocal] saved {out_p} in {time.perf_counter()-t0:.1f}s (rss={_rss_gib():.2f} GiB)", flush=True)
    return out_p


def run_exp4b_mamex_probe(data_root: Path, *, seed: int = 7, cache_dir: Path | None = None) -> dict[str, Any]:
    """$0 CU CPU falsification probe of Exp 4b MAMEX routing on cached ug1k Qwen3-ASR AuT + #622b."""
    from eigenrhythm.bench.eval_harness import CallableRankerPlugin
    from eigenrhythm.bench.v2_inductive_eval import (
        EigenRhythmUnifiedV3,
        UnifiedViewSpec,
        _make_pure_audio_rich_specs,
        build_rich_encoder_views,
        combine_track_and_artist_coherence,
        eval_bench_ug1k,
        extended_rank_metrics,
        fast_rank_subset,
        load_ug1k_corpus,
        make_p6g_v3_config,
        sample_ug1k_ext_users,
        zscore_rows,
    )
    from scripts.eval_bet12_stage2_w2a import (
        _add_native_vocal_spec,
        _build_vocal_views,
        _compute_cohort_metrics,
        _compute_low_vocal_fp_rate,
        _has_non_ascii,
        apply_vocal_score_gate,
    )

    t0 = time.perf_counter()
    ug_dir = _resolve_main_path("data/bench_underground_1k", data_root)
    emb_npz = _resolve_main_path(
        "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
        "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz",
        data_root,
    )
    aut_npz = _resolve_main_path("outputs/bet12_vocal_shootout/ug1k_v_qwen3_asr.npz", data_root)
    neutral_npz = _resolve_main_path("data/phase8_wave1/cache_ug1k_views.npz", data_root)

    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_tracks = len(arts)

    with sqlite3.connect(f"file:{ug_dir / 'corpus.sqlite'}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT track_id, artist, title, macro_genre FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id"
        ).fetchall()
    assert len(rows) == n_tracks
    non_ascii_mask = np.array([_has_non_ascii(r[1]) or _has_non_ascii(r[2]) for r in rows], dtype=bool)
    elec_mask = np.array([r[3] == "electronic_idm_dnb" for r in rows], dtype=bool)
    jazz_mask = np.array([r[3] == "jazz_ambient_exp" for r in rows], dtype=bool)
    elec_jazz_mask = elec_mask | jazz_mask

    with np.load(neutral_npz, allow_pickle=False) as vug:
        neutral = np.asarray(vug["neutral_emb"], dtype=np.float32)

    dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

    with np.load(emb_npz, allow_pickle=False) as d_emb:
        stem_act_622b = np.asarray(d_emb["stem_active"], dtype=np.float32).mean(axis=1)  # (N, 4)
        dyn_622b = np.asarray(d_emb["dynamics"], dtype=np.float32).mean(axis=1)  # (N, 16)
    voc_act = stem_act_622b[:, 3]
    low_vocal_mask = voc_act < np.percentile(voc_act, 25)

    # Audio-inductive MAMEX candidate features: [p_vocal, stem_act(4), tonal_flat] (mix_db masked!)
    cand_mod = build_candidate_modality_features_np(stem_act_622b, dyn_622b)

    # Disjoint external LB train & val users (zero overlap with ug1k bench users!)
    ext_w2_npz = ug_dir / "external_lb_underground.npz"
    with np.load(ext_w2_npz, allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0, "FAIL-CLOSED: external LB user overlap!"
    ug_tr_u, ug_val_u = sample_ug1k_ext_users(
        t_ptr_u, t_idx_u, t_cnt_u, arts, exclude_track_ids=None, max_users=3400, sample_seed=seed + 700
    )
    # Keep training fast & RSS <= 4 GiB on CPU: use 600 disjoint train users (150k cand pairs) + full val users
    tr_users = ug_tr_u[:600]
    val_users = ug_val_u

    tr_items = [u["train_items"] for u in tr_users]
    val_items = [u["train_items"] for u in val_users]
    c_items = corpus["c_train_items"]
    # Runtime disjointness check (Guardrail #5: never rely solely on cached meta_json boolean!)
    bench_hist_sigs = {tuple(sorted(int(x) for x in idxs)) for idxs, _ in c_items if len(idxs) >= 5}
    ext_hist_sigs = {tuple(sorted(int(x) for x in idxs)) for idxs, _ in (tr_items + val_items) if len(idxs) >= 5}
    exact_hist_overlap = len(bench_hist_sigs & ext_hist_sigs)
    assert exact_hist_overlap == 0, f"FAIL-CLOSED: {exact_hist_overlap} exact history overlaps with bench users!"

    tr_pools = [
        np.where(~np.isin(arts, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0]
        for u in tr_users
    ]
    tr_targets = [u["test_tracks"] for u in tr_users]

    val_pools = [
        np.where(~np.isin(arts, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0]
        for u in val_users
    ]
    val_targets = [u["test_tracks"] for u in val_users]

    test_pools = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]
    test_targets = [sp.test_tracks for sp in corpus["c_splits"]]

    cfg_ug = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    if cache_dir is not None and (cache_dir / "exp4b_base_views.npz").is_file() and (cache_dir / "exp4b_vocal_views.npz").is_file():
        with np.load(cache_dir / "exp4b_base_views.npz", allow_pickle=False) as db:
            views = {k: np.asarray(db[k], dtype=np.float32) for k in db.files if k != "mix_db_ug"}
        with np.load(cache_dir / "exp4b_vocal_views.npz", allow_pickle=False) as dv:
            v_views = {
                "vocal_orth": {"emb": np.asarray(dv["vocal_orth_emb"], dtype=np.float32), "rhub": np.asarray(dv["vocal_orth_rhub"], dtype=np.float32)},
                "noise_vocal": {"emb": np.asarray(dv["noise_vocal_emb"], dtype=np.float32), "rhub": np.asarray(dv["noise_vocal_rhub"], dtype=np.float32)},
            }
            v_meta = json.loads(bytes(dv["meta_json"]).decode("utf-8"))
            r2_v = float(v_meta["r2_v"])
            v_health = {"vocal_orth": {"ok": bool(v_meta["vocal_health_ok"])}}
        print(f"[exp4b] loaded cached base+vocal views ({time.perf_counter()-t0:.1f}s, rss={_rss_gib():.2f} GiB)", flush=True)
    else:
        views, _, _ = build_rich_encoder_views(
            emb_npz, raw_loudness=mix_db_ug, include_cf_enc=False, use_trajectory=True, device="cpu", seed=seed
        )
        keep_vkeys = {
            "mu_s", "r_mu_s", "mu_st", "r_mu_st",
            "clap2_s", "r_clap2_s", "clap2_st", "r_clap2_st",
            "mert_s", "r_mert_s", "mert_std", "r_mert_std",
            "stems_w", "r_stems_w", "omar_k_st", "r_omar_k_st",
            "clap2_l_s", "r_clap2_l_s",
        }
        for k in list(views.keys()):
            if k not in keep_vkeys:
                del views[k]
        gc.collect()
        print(f"[exp4b] rich views built & trimmed ({time.perf_counter()-t0:.1f}s, rss={_rss_gib():.2f} GiB)", flush=True)
        X_base_concat = np.concatenate(
            [views["mu_s"][:, :256], views["clap2_s"][:, :256], views["mert_s"][:, :256], views["clap2_l_s"][:, :256]],
            axis=1,
        ).astype(np.float32)
        v_views, v_health, r2_v = _build_vocal_views(aut_npz, X_base_concat, mix_db_ug, voc_act, device="cpu", seed=seed)
        v_views = {"vocal_orth": v_views["vocal_orth"], "noise_vocal": v_views["noise_vocal"]}
        del X_base_concat
        gc.collect()
        print(f"[exp4b] vocal views built & trimmed ({time.perf_counter()-t0:.1f}s, rss={_rss_gib():.2f} GiB)", flush=True)

    loo_cache: dict[tuple[str, int, bytes], np.ndarray] = {}
    loo_rhub_cache: dict[tuple[str, int, bytes], np.ndarray] = {}

    def _score_specs(
        specs: list[UnifiedViewSpec],
        items: list[tuple[np.ndarray, np.ndarray]],
        *,
        chunk_u: int = 128,
    ) -> np.ndarray:
        # Row-independent user chunking keeps total_refs < N in unified_v3 so the 1.2 GiB
        # (N, N) S_full matrix is never allocated while producing identical float32 scores.
        u = EigenRhythmUnifiedV3(
            specs, cfg_ug, device="cpu", precomputed_loo_cache=loo_cache, precomputed_loo_rhub_cache=loo_rhub_cache
        )
        n_u = len(items)
        out = np.empty((n_u, n_tracks), dtype=np.float32)
        for i0 in range(0, n_u, chunk_u):
            i1 = min(n_u, i0 + chunk_u)
            tr_c, ar_c = u.score_components(items[i0:i1], arts, compute_artist_coherence=True)
            out[i0:i1] = combine_track_and_artist_coherence(
                tr_c,
                ar_c,
                arts,
                beta=0.35,
                tau=2.0,
                variance_preserve=True,
            ).astype(np.float32)
        return out

    def _eval_cold(name: str, cold_scores: np.ndarray) -> dict[str, Any]:
        if not np.all(np.isfinite(cold_scores)):
            raise ValueError(f"FAIL-CLOSED: non-finite scores in {name}")
        z0 = np.zeros_like(cold_scores)
        pl = CallableRankerPlugin(name, lambda c: c["base_scores"])
        res = eval_bench_ug1k(
            pl,
            {
                "corpus": corpus,
                "arts": arts,
                "neutral_emb": neutral,
                "temporal_ctx": {"base_scores": z0},
                "cold_ctx": {"base_scores": cold_scores},
                "r6_ctx": {"base_scores": z0},
            },
            cap=None,
            n_boot=100,
            enforce_depth_gate=True,
        )
        elec_m = _compute_cohort_metrics(cold_scores, test_pools, test_targets, elec_mask)
        jazz_m = _compute_cohort_metrics(cold_scores, test_pools, test_targets, jazz_mask)
        ej_m = _compute_cohort_metrics(cold_scores, test_pools, test_targets, elec_jazz_mask)
        na_m = _compute_cohort_metrics(cold_scores, test_pools, test_targets, non_ascii_mask)
        lv_m = _compute_low_vocal_fp_rate(cold_scores, test_pools, test_targets, low_vocal_mask)
        return {
            "cold_ndcg@20": round(float(res["cold_ndcg@20"]), 5),
            "ultra_ndcg@20": round(float(res["ultra_underground_ndcg@20"]), 5),
            "indie_ndcg@20": round(float(res["indie_underground_ndcg@20"]), 5),
            "roc_auc": round(float(res["roc_auc"]), 5),
            "low_voc_fp": round(float(lv_m["low_vocal_fp_rate"]), 4),
            "electronic_ndcg@20": round(float(elec_m["ndcg@20"]), 5),
            "electronic_auc": round(float(elec_m["auc"]), 5),
            "jazz_ambient_exp_ndcg@20": round(float(jazz_m["ndcg@20"]), 5),
            "jazz_ambient_exp_auc": round(float(jazz_m["auc"]), 5),
            "elec_plus_jazz_ndcg@20": round(float(ej_m["ndcg@20"]), 5),
            "elec_plus_jazz_mean_ndcg@20": round(0.5 * (float(elec_m["ndcg@20"]) + float(jazz_m["ndcg@20"])), 5),
            "non_ascii_ndcg@20": round(float(na_m["ndcg@20"]), 5),
            "non_ascii_auc": round(float(na_m["auc"]), 5),
        }

    def _val_ndcg(sc: np.ndarray) -> float:
        return float(
            np.mean([
                extended_rank_metrics(fast_rank_subset(sc[i], val_pools[i], top_k=20), val_targets[i])["ndcg@20"]
                for i in range(len(val_users))
            ])
        )

    # 1. Exact baselines from Bet 1.2 shootout + disjoint train candidate pools
    pa_base_specs = _make_pure_audio_rich_specs(views, clap2_l_weight=0.10)
    z_base_val = zscore_rows(_score_specs(pa_base_specs, val_items))
    sc_base_cold = _score_specs(pa_base_specs, c_items)
    res_base_cold = _eval_cold("622b_PA_base", sc_base_cold)
    z_base_cold = zscore_rows(sc_base_cold)
    del sc_base_cold

    # Top-250 unseen-artist candidate pools strictly on disjoint external tr_users
    K_pool = 250
    tr_base_scores = _score_specs(pa_base_specs, tr_items)
    tr_cands = np.zeros((len(tr_users), K_pool), dtype=np.int64)
    tr_pos_mask = np.zeros((len(tr_users), K_pool), dtype=bool)
    for i in range(len(tr_users)):
        top_c = fast_rank_subset(tr_base_scores[i], tr_pools[i], top_k=K_pool)
        # Ensure at least positive targets in pool are included if pool had them (strictly on train users!)
        tgts = [t for t in tr_targets[i] if t in set(tr_pools[i].tolist())]
        top_set = set(top_c.tolist())
        miss = [t for t in tgts if t not in top_set]
        if miss:
            n_rep = min(len(miss), K_pool // 5)
            top_c[-n_rep:] = miss[:n_rep]
        tr_cands[i] = top_c
        tr_pos_mask[i] = np.isin(top_c, tgts)
    del tr_base_scores
    gc.collect()

    ungated_specs = _add_native_vocal_spec(
        pa_base_specs, "vocal_orth", v_views["vocal_orth"]["emb"], v_views["vocal_orth"]["rhub"], 0.15
    )
    sc_ungated_cold = _score_specs(ungated_specs, c_items)
    res_ungated_cold = _eval_cold("static_ungated_auT_w015", sc_ungated_cold)
    del sc_ungated_cold, pa_base_specs, ungated_specs
    gc.collect()
    print(f"[exp4b] baselines + train pools ready ({time.perf_counter()-t0:.1f}s, rss={_rss_gib():.2f} GiB)", flush=True)

    # 2. Per-expert pure-audio score matrices (6 experts, 0%-CF!)
    # Expert 0: MuLan (mu_s + mu_st)
    # Expert 1: CLAP2 (clap2_s + clap2_st)
    # Expert 2: Qwen3-ASR AuT Vocal (vocal_orth)  <-- vocal_aspect_idx = 2
    # Expert 3: MERT (mert_s + mert_std)
    # Expert 4: Craft/Stems (stems_w + omar_k_st)
    # Expert 5: CLAP2-L aesthetics/craft (clap2_l_s)
    expert_specs: list[tuple[str, list[UnifiedViewSpec]]] = [
        (
            "mulan",
            [
                UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.80 * 0.88, w_csls=0.80 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("mu_st", views["mu_st"], views["r_mu_st"], w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
        ),
        (
            "clap2",
            [
                UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.80 * 0.88, w_csls=0.80 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("clap2_st", views["clap2_st"], views["r_clap2_st"], w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
        ),
        (
            "vocal_orth",
            [
                UnifiedViewSpec("vocal_orth", v_views["vocal_orth"]["emb"], v_views["vocal_orth"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
        ),
        (
            "mert",
            [
                UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.80 * 0.88, w_csls=0.80 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("mert_std", views["mert_std"], views["r_mert_std"], w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
        ),
        (
            "craft_stems",
            [
                UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_ridge=0.50 * 0.88, w_csls=0.50 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("omar_k_st", views["omar_k_st"], views["r_omar_k_st"], w_ridge=0.50 * 0.88, w_csls=0.50 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
        ),
        (
            "clap2_l",
            [
                UnifiedViewSpec("clap2_l_s", views["clap2_l_s"], views["r_clap2_l_s"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
        ),
    ]
    n_exp = len(expert_specs)
    g_clip = np.clip(voc_act, 0.0, 1.0).astype(np.float32)
    voc_mask_cand = g_clip >= 0.05

    def _voc_pos_z(raw_v: np.ndarray) -> np.ndarray:
        mu = raw_v[:, voc_mask_cand].mean(axis=1, keepdims=True)
        sd = np.maximum(raw_v[:, voc_mask_cand].std(axis=1, keepdims=True), 1e-6)
        return np.maximum((raw_v - mu) / sd, 0.0).astype(np.float32)

    exp_val = np.empty((len(val_users), n_tracks, n_exp), dtype=np.float32)
    exp_cold = np.empty((len(c_items), n_tracks, n_exp), dtype=np.float32)
    exp_tr_k = np.empty((len(tr_users), K_pool, n_exp), dtype=np.float32)
    rows_tr = np.arange(len(tr_users))[:, None]
    for ai, (ename, sp) in enumerate(expert_specs):
        exp_val[:, :, ai] = zscore_rows(_score_specs(sp, val_items))
        exp_cold[:, :, ai] = zscore_rows(_score_specs(sp, c_items))
        sc_tr_full = zscore_rows(_score_specs(sp, tr_items))
        if ai == 2:
            sc_tr_full = _voc_pos_z(sc_tr_full)
        exp_tr_k[:, :, ai] = sc_tr_full[rows_tr, tr_cands]
        del sc_tr_full
        print(f"[exp4b] scored expert {ai+1}/{n_exp} ({ename}) ({time.perf_counter()-t0:.1f}s, rss={_rss_gib():.2f} GiB)", flush=True)

    # Pre-score adversarial noise vocal view now, then drop all raw views + LOO caches before training!
    sc_noise_voc_cold = zscore_rows(
        _score_specs(
            [UnifiedViewSpec("noise_vocal", v_views["noise_vocal"]["emb"], v_views["noise_vocal"]["rhub"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0)],
            c_items,
        )
    )
    expert_names = [name for name, _ in expert_specs]
    del expert_specs, views, v_views
    loo_cache.clear()
    loo_rhub_cache.clear()
    gc.collect()
    print(f"[exp4b] freed views & LOO cache ({time.perf_counter()-t0:.1f}s, rss={_rss_gib():.2f} GiB)", flush=True)

    # Also build Bet 1.2 score_gate_cand reference (val-tuned w)
    sg_val = apply_vocal_score_gate(exp_val[:, :, 2], g_clip)
    sg_cold = apply_vocal_score_gate(exp_cold[:, :, 2], g_clip)
    best_sg_w, best_sg_vn = 0.0, -1.0
    for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        vn = _val_ndcg((1.0 - w) * z_base_val + w * sg_val)
        if vn > best_sg_vn:
            best_sg_vn, best_sg_w = vn, w
    res_sg_cold = _eval_cold("score_gate_cand_ref", ((1.0 - best_sg_w) * z_base_cold + best_sg_w * sg_cold).astype(np.float32))
    del sg_val, sg_cold, z_base_val, z_base_cold
    gc.collect()

    # 3. Analytical MAMEX (zero-train candidate+user modality redistribution tuned strictly on val_users)
    u_mod_val = build_user_modality_features_np(val_items, cand_mod)
    u_mod_cold = build_user_modality_features_np(c_items, cand_mod)
    u_mod_tr = build_user_modality_features_np(tr_items, cand_mod)

    w_base_6 = np.array([0.315, 0.315, 0.0, 0.180, 0.090, 0.100], dtype=np.float32)
    w_inst_6 = np.array([0.22, 0.26, 0.0, 0.20, 0.14, 0.18], dtype=np.float32)

    best_ana_cfg = None
    best_ana_vn = -1.0
    vpz_val = _voc_pos_z(exp_val[:, :, 2])
    vpz_cold = _voc_pos_z(exp_cold[:, :, 2])

    def _analytical_mamex_score(
        exp_m: np.ndarray,
        vpz: np.ndarray,
        u_mod: np.ndarray,
        *,
        w_voc: float,
        inst_tilt: float,
        user_gamma: float,
        flat_boost: float,
    ) -> np.ndarray:
        pv_c = cand_mod[:, 0]  # (N,)
        flat_c = cand_mod[:, 5]  # (N,)
        pv_u = u_mod[:, 0]  # (U,)
        u_factor = (1.0 - user_gamma) + user_gamma * pv_u[:, None]  # (U, 1)
        g_voc = (w_voc * u_factor * pv_c[None, :]).astype(np.float32)  # (U, N)
        inst_frac = np.clip((1.0 - pv_c) + flat_boost * flat_c, 0.0, 1.0).astype(np.float32)  # (N,)
        w_ac = (1.0 - inst_tilt * inst_frac[:, None]) * w_base_6[None, :] + (inst_tilt * inst_frac[:, None]) * w_inst_6[None, :]  # (N, 6)
        ac_score = np.einsum("una,na->un", exp_m, w_ac, optimize=True)
        return ((1.0 - g_voc) * ac_score + g_voc * vpz).astype(np.float32)

    for w_voc in (0.18, 0.24, 0.30, 0.36):
        for inst_tilt in (0.0, 0.35, 0.70):
            for user_gamma in (0.0, 0.35, 0.70):
                for flat_boost in (0.0, 0.25):
                    sc_v = _analytical_mamex_score(
                        exp_val, vpz_val, u_mod_val,
                        w_voc=w_voc, inst_tilt=inst_tilt, user_gamma=user_gamma, flat_boost=flat_boost,
                    )
                    vn = _val_ndcg(sc_v)
                    if vn > best_ana_vn:
                        best_ana_vn = vn
                        best_ana_cfg = dict(w_voc=w_voc, inst_tilt=inst_tilt, user_gamma=user_gamma, flat_boost=flat_boost)

    assert best_ana_cfg is not None
    res_ana_cold = _eval_cold("mamex_analytical", _analytical_mamex_score(exp_cold, vpz_cold, u_mod_cold, **best_ana_cfg))

    # 4. Learned MAMEXModalityRouter trained strictly on disjoint external tr_users (Top-250 unseen-artist pools!)
    # Replace vocal slot in-place with positive-clipped vocal expert (saves ~550 MB vs copying exp_val/exp_cold!)
    exp_val[:, :, 2] = vpz_val
    exp_cold[:, :, 2] = vpz_cold
    del vpz_val, vpz_cold
    exp_val_m = exp_val
    exp_cold_m = exp_cold

    # Filter train users with >=1 positive in pool
    keep_tr = tr_pos_mask.any(axis=1)
    tr_exp_t = torch.from_numpy(exp_tr_k[keep_tr])
    tr_cands_t = torch.from_numpy(tr_cands[keep_tr])
    tr_pos_t = torch.from_numpy(tr_pos_mask[keep_tr])
    tr_umod_t = torch.from_numpy(u_mod_tr[keep_tr])
    cand_mod_t = torch.from_numpy(cand_mod)

    # First fit a learned STATIC (non-conditioned) 6-expert logit vector on the exact same tr_users
    # so we have an apples-to-apples ablation isolating candidate+user MAMEX conditioning!
    torch.manual_seed(seed)
    static_logits = torch.nn.Parameter(torch.log(torch.tensor([0.28, 0.28, 0.16, 0.14, 0.06, 0.08], dtype=torch.float32)))
    static_temp = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    opt_s = torch.optim.AdamW([static_logits, static_temp], lr=0.05, weight_decay=1e-3)
    for _ in range(120):
        opt_s.zero_grad()
        w_s = torch.softmax(static_logits, dim=0)
        sc = (tr_exp_t * w_s.view(1, 1, -1)).sum(dim=-1) * F.softplus(static_temp)
        log_p = F.log_softmax(sc, dim=-1)
        t_dist = tr_pos_t.float() / tr_pos_t.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        loss_s = -(t_dist * log_p).sum(dim=-1).mean()
        loss_s.backward()
        opt_s.step()
    w_static_opt = torch.softmax(static_logits.detach(), dim=0).numpy()
    # P0-7: Evaluate static ablation on exact same `exp_cold_m` inputs as `mamex_learned` (apples-to-apples!)
    sc_static_opt_cold = np.einsum("una,a->un", exp_cold_m, w_static_opt, optimize=True).astype(np.float32)

    # Now train MAMEXModalityRouter initialized from static_logits with zero-init candidate+user routing!
    torch.manual_seed(seed)
    mamex_cfg = MAMEXRouterConfig(
        n_aspects=n_exp,
        mod_dim=cand_mod.shape[1],
        hidden_dim=24,
        vocal_aspect_idx=2,
        taste_direct_idx=None,
        temp=1.0,
        gate_floor=0.0,
        zero_init=True,
        use_user_mod_interaction=True,
        vocal_suppress_init=1.5,
    )
    router = MAMEXModalityRouter(mamex_cfg)
    base_user_logits = torch.nn.Parameter(static_logits.detach().clone())
    score_scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    opt_m = torch.optim.AdamW(
        [
            {"params": router.parameters(), "lr": 1.5e-2, "weight_decay": 2e-2},
            {"params": [base_user_logits, score_scale], "lr": 1.5e-2, "weight_decay": 1e-3},
        ]
    )

    def _score_router_chunked(
        exp_arr: np.ndarray,
        u_mod_arr: np.ndarray,
        c_mod_tensor: torch.Tensor,
        *,
        chunk_u: int = 128,
        return_mean_gates: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        n_u = exp_arr.shape[0]
        out_sc = np.empty((n_u, exp_arr.shape[1]), dtype=np.float32)
        g_low_sum = np.zeros(n_exp, dtype=np.float64)
        g_hi_sum = np.zeros(n_exp, dtype=np.float64)
        with torch.no_grad():
            for i0 in range(0, n_u, chunk_u):
                i1 = min(n_u, i0 + chunk_u)
                u_log_b = base_user_logits.unsqueeze(0).expand(i1 - i0, -1)
                sc_b, g_b = router.score_aspects(
                    torch.from_numpy(exp_arr[i0:i1]),
                    u_log_b,
                    c_mod_tensor,
                    user_mod_feats=torch.from_numpy(u_mod_arr[i0:i1]),
                    check_finite=True,
                )
                out_sc[i0:i1] = sc_b.numpy()
                if return_mean_gates:
                    gn = g_b.numpy()
                    g_low_sum += gn[:, low_vocal_mask, :].mean(axis=1).sum(axis=0)
                    g_hi_sum += gn[:, ~low_vocal_mask, :].mean(axis=1).sum(axis=0)
        if return_mean_gates:
            return out_sc, (g_low_sum / n_u).astype(np.float32), (g_hi_sum / n_u).astype(np.float32)
        return out_sc, None, None

    best_val_ndcg_m = -1.0
    best_state = None
    print(f"[exp4b] training MAMEXModalityRouter on {tr_exp_t.shape[0]} disjoint users ({time.perf_counter()-t0:.1f}s, rss={_rss_gib():.2f} GiB)", flush=True)

    n_tr_k = tr_exp_t.shape[0]
    bs = 128
    for ep in range(35):
        router.train()
        perm = torch.randperm(n_tr_k)
        for i0 in range(0, n_tr_k, bs):
            idx_b = perm[i0 : i0 + bs]
            opt_m.zero_grad()
            u_log_b = base_user_logits.unsqueeze(0).expand(len(idx_b), -1)
            c_mod_b = cand_mod_t[tr_cands_t[idx_b]]  # (B, K, 6)
            sc_b, _ = router.score_aspects(
                tr_exp_t[idx_b], u_log_b, c_mod_b, user_mod_feats=tr_umod_t[idx_b]
            )
            log_p = F.log_softmax(sc_b * F.softplus(score_scale), dim=-1)
            pm_b = tr_pos_t[idx_b].float()
            t_dist = pm_b / pm_b.sum(dim=-1, keepdim=True).clamp_min(1.0)
            loss_m = -(t_dist * log_p).sum(dim=-1).mean()
            loss_m.backward()
            opt_m.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            router.eval()
            sc_v_np, _, _ = _score_router_chunked(exp_val_m, u_mod_val, cand_mod_t)
            vn = _val_ndcg(sc_v_np)
            if vn > best_val_ndcg_m:
                best_val_ndcg_m = vn
                best_state = (
                    {k: v.detach().clone() for k, v in router.state_dict().items()},
                    base_user_logits.detach().clone(),
                )

    assert best_state is not None
    router.load_state_dict(best_state[0])
    base_user_logits.data.copy_(best_state[1])
    router.eval()
    sc_mamex_cold, mean_g_low_voc, mean_g_high_voc = _score_router_chunked(
        exp_cold_m, u_mod_cold, cand_mod_t, return_mean_gates=True
    )
    assert mean_g_low_voc is not None and mean_g_high_voc is not None

    # 5. Adversarial noise mutant: replace vocal_orth with Gaussian noise + random cand_mod (in-place to save RAM)
    res_static_opt_cold = _eval_cold("static_val_tuned_6exp", sc_static_opt_cold)
    res_mamex_cold = _eval_cold("mamex_learned", sc_mamex_cold)
    del sc_static_opt_cold, sc_mamex_cold, exp_val_m, exp_val, exp_tr_k
    gc.collect()

    rng = np.random.default_rng(seed + 1337)
    exp_cold_m[:, :, 2] = _voc_pos_z(sc_noise_voc_cold)
    del sc_noise_voc_cold
    rand_mod = torch.from_numpy(rng.uniform(0.0, 1.0, size=cand_mod.shape).astype(np.float32))
    sc_noise_cold, _, _ = _score_router_chunked(exp_cold_m, u_mod_cold, rand_mod)
    res_noise_cold = _eval_cold("mamex_noise_mutant", sc_noise_cold)
    del exp_cold_m, exp_cold, sc_noise_cold
    gc.collect()

    # Evaluate all models on ug1k cold unseen-artist test set
    results = {
        "622b_PA_base": res_base_cold,
        "static_ungated_auT_w015": res_ungated_cold,
        "static_val_tuned_6exp": res_static_opt_cold,
        "score_gate_cand_ref": res_sg_cold,
        "mamex_analytical": res_ana_cold,
        "mamex_learned": res_mamex_cold,
        "mamex_noise_mutant": res_noise_cold,
    }

    # Gate evaluation vs static_ungated_auT_w015 AND vs 622b_PA_base
    ref_ung = results["static_ungated_auT_w015"]
    ref_base = results["622b_PA_base"]

    def _gate_summary(cand_key: str) -> dict[str, Any]:
        c = results[cand_key]
        d_pa_vs_ung_bps = round((c["cold_ndcg@20"] - ref_ung["cold_ndcg@20"]) * 1e4, 2)
        d_pa_vs_base_bps = round((c["cold_ndcg@20"] - ref_base["cold_ndcg@20"]) * 1e4, 2)
        d_ej_vs_ung_bps = round((c["elec_plus_jazz_ndcg@20"] - ref_ung["elec_plus_jazz_ndcg@20"]) * 1e4, 2)
        d_ej_vs_base_bps = round((c["elec_plus_jazz_ndcg@20"] - ref_base["elec_plus_jazz_ndcg@20"]) * 1e4, 2)
        d_elec_vs_ung_bps = round((c["electronic_ndcg@20"] - ref_ung["electronic_ndcg@20"]) * 1e4, 2)
        d_jazz_vs_ung_bps = round((c["jazz_ambient_exp_ndcg@20"] - ref_ung["jazz_ambient_exp_ndcg@20"]) * 1e4, 2)
        d_na_vs_ung_bps = round((c["non_ascii_ndcg@20"] - ref_ung["non_ascii_ndcg@20"]) * 1e4, 2)
        g_pa = d_pa_vs_ung_bps >= 30.0
        g_lv = c["low_voc_fp"] <= 0.19
        g_ej = d_ej_vs_ung_bps >= 40.0
        return {
            "delta_pa_vs_ungated_bps": d_pa_vs_ung_bps,
            "delta_pa_vs_622b_base_bps": d_pa_vs_base_bps,
            "low_voc_fp": c["low_voc_fp"],
            "delta_elec_plus_jazz_vs_ungated_bps": d_ej_vs_ung_bps,
            "delta_elec_plus_jazz_vs_622b_base_bps": d_ej_vs_base_bps,
            "delta_electronic_vs_ungated_bps": d_elec_vs_ung_bps,
            "delta_jazz_vs_ungated_bps": d_jazz_vs_ung_bps,
            "delta_non_ascii_vs_ungated_bps": d_na_vs_ung_bps,
            "pass_pa_ge_30bps": bool(g_pa),
            "pass_low_voc_fp_le_019": bool(g_lv),
            "pass_elec_jazz_ge_40bps": bool(g_ej),
            "ALL_GATES_PASSED": bool(g_pa and g_lv and g_ej),
        }

    elapsed = time.perf_counter() - t0
    return {
        "n_tracks": n_tracks,
        "n_train_users_disjoint": int(keep_tr.sum()),
        "n_val_users_disjoint": len(val_users),
        "n_test_users": len(c_items),
        "overlap_with_bench_users": int(meta_u["overlap_with_bench_users"]),
        "vocal_orth_r2": round(float(r2_v), 4),
        "vocal_health_ok": bool(v_health["vocal_orth"]["ok"]),
        "score_gate_val_w": best_sg_w,
        "analytical_val_cfg": best_ana_cfg,
        "static_opt_weights": {name: round(float(w), 4) for name, w in zip(expert_names, w_static_opt)},
        "mamex_learned_routing_weights": {
            "low_vocal_tracks": {name: round(float(w), 4) for name, w in zip(expert_names, mean_g_low_voc)},
            "high_vocal_tracks": {name: round(float(w), 4) for name, w in zip(expert_names, mean_g_high_voc)},
        },
        "metrics": results,
        "gates": {
            "mamex_analytical": _gate_summary("mamex_analytical"),
            "mamex_learned": _gate_summary("mamex_learned"),
            "score_gate_cand_ref": _gate_summary("score_gate_cand_ref"),
        },
        "elapsed_s": round(elapsed, 2),
        "tracks_per_s": round(n_tracks / max(elapsed, 1e-6), 1),
        "rss_gib": round(_rss_gib(), 3),
    }


def main() -> int:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=MAIN_REPO)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--skip-esc", action="store_true")
    ap.add_argument("--only-esc", action="store_true")
    ap.add_argument("--stage", choices=("all", "prep_base", "prep_vocal", "eval"), default="all")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.stage == "prep_base":
        assert args.cache_dir is not None, "--cache-dir required for --stage prep_base"
        run_exp4b_prep_base(args.data_root, args.cache_dir, seed=args.seed)
        return 0
    if args.stage == "prep_vocal":
        assert args.cache_dir is not None, "--cache-dir required for --stage prep_vocal"
        run_exp4b_prep_vocal(args.data_root, args.cache_dir, seed=args.seed)
        return 0

    out: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_only": True,
        "final_test_touched": False,
    }
    if not args.skip_esc and args.stage == "all":
        ckpt_p = _resolve_main_path("outputs/step2_gradcache_cotrain_v2/encoder_cotrain_best.pt", args.data_root)
        print("[exp4a] running real #622b ESC step-0 parity check...", flush=True)
        out["exp4a_esc"] = run_exp4a_esc_parity(ckpt_p)
        print("[exp4a] done:", json.dumps(out["exp4a_esc"], indent=2), flush=True)

    if not args.only_esc:
        print("[exp4b] running $0 CU CPU MAMEX falsification probe on ug1k...", flush=True)
        out["exp4b_mamex"] = run_exp4b_mamex_probe(args.data_root, seed=args.seed, cache_dir=args.cache_dir)
        print("[exp4b] done:", json.dumps(out["exp4b_mamex"], indent=2), flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
