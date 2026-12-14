"""Phase 7 End-to-End Local CPU Benchmark & Warm-Paper Editorial Chart (`results_phase7_v1.json`).

Evaluates single-pass external-STFT ONNX INT8 `eigenrhythm-encoder-v1` (`base` ~112.7M, `nano` ~17.9M)
with ZERO frozen teachers and ZERO HTDemucs at inference time head-to-head against:
  1. 4-teacher `Phase 6g` (`0.1614` cap=2 / `0.1837` Peak on `bench_p6` 1k)
  2. Warm `EASE^R` (`0.1552`), `Tidal v2` (`0.1155`), `YTM Radio` (`0.1070`), `Deezer` (`0.0550`)
  3. MRL prefix comparison: `MRL-64` vs `MRL-128` vs `MRL-256`
  4. Strict 0-Play `Regime 6` (`2,049` tracks strictly excluded from Stage 1, Stage 2, and Stage 3!)
  5. Strict 5-Fold 0-Play Artists (258-user corpus)
  6. 100% Zero-Shot `bench_underground_1k` (`17,303` tracks, `1,000` users — completely unseen!)

Strictly READ-ONLY on `data/library.db`, `data/bench_p6/results_*.json`, and `data/bench_underground_1k/`.
All Phase 7 caches & outputs live strictly under `data/phase7_v12/`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy import signal as sp_signal
from scipy import sparse

from eigenrhythm.bench.api_cache import map_deezer_scores
from eigenrhythm.bench.bench_1k_p6 import (
    compute_win_rates,
    evaluate_model_1k,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
    select_stratified_commercial_subset,
    supplement_commercial_caches_for_subset,
)
from eigenrhythm.bench.eval_suite import (
    bootstrap_ci,
    fast_roc_auc,
    fit_catalog_taste_clusters,
    rank_metrics_from_top,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
)
from eigenrhythm.bench.fast_eval import (
    evaluate_scores,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_apis import (
    CatalogMatcher,
    map_tidal_scores,
    map_ytm_plus_related_scores,
    map_ytm_scores,
)
from eigenrhythm.bench.phase6g import (
    _build_setrank_dataset_chunked,
    _tune_splice_alpha_internal,
    make_p6g_stage1_specs,
    make_p6g_v3_config,
    sample_disjoint_external_users,
)
from eigenrhythm.encoder_v1.export_onnx import (
    ONNX_OUTPUT_NAMES,
    _make_ort_session,
    benchmark_onnx_cpu,
    export_and_benchmark_tier,
)
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, extract_stft_features_numpy
from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, EncoderV1Config
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.reranker_v1 import (
    predict_listnet_reranker,
    splice_top_k_scores,
    train_listnet_mlp_reranker,
)
from eigenrhythm.model.setrank_v2 import build_setrank_features, precompute_catalog_setrank_aux
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    train_attentive_stats_cf_projector,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=axis, keepdims=True), eps)


def _pca_whiten_safe(
    x: np.ndarray,
    *,
    k: int,
    eps_ratio: float = 0.01,
    power: float = 0.50,
    drop_pc1: bool = False,
    seed: int = 7,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    xc = arr - arr.mean(axis=0, keepdims=True)
    mean_eig = float(np.sum(xc * xc) / max((arr.shape[0] - 1) * arr.shape[1], 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    k_eff = min(int(k), arr.shape[1] - (1 if drop_pc1 else 0), arr.shape[0] - 2)
    wh = PCAWhitener.fit(arr, k=k_eff, lam=lam, power=power, drop_pc1=drop_pc1, seed=seed)
    return wh.transform(arr, l2_norm=True)


# ---------------------------------------------------------------------------
# 1. Load Trained v1.2 Checkpoint & Export External-STFT ONNX (FP32 / FP16 / INT8)
# ---------------------------------------------------------------------------


def load_v12_checkpoint(ckpt_path: str | Path, *, tier: str | None = None) -> tuple[EigenRhythmEncoderV1, dict]:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(st.get("cfg") or {})
    if cfg_dict:
        if "mrl_dims" in cfg_dict:
            cfg_dict["mrl_dims"] = tuple(int(x) for x in cfg_dict["mrl_dims"])
        cfg_dict["with_teacher_heads"] = False
        valid_fields = set(EncoderV1Config.__dataclass_fields__.keys())
        cfg = EncoderV1Config(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
    else:
        t = tier or str(st.get("tier", "base"))
        cfg = EncoderV1Config.base(with_teacher_heads=False) if t == "base" else EncoderV1Config.nano(with_teacher_heads=False)
    model = EigenRhythmEncoderV1(cfg).eval()
    model.load_state_dict(st["model"], strict=False)
    return model, st


def export_trained_v12_onnx_pair(
    base_ckpt: Path,
    nano_ckpt: Path,
    onnx_dir: Path,
    *,
    threads_bench: int = 16,
) -> dict:
    """Export trained `base` & `nano` checkpoints to external-STFT ONNX (FP32/FP16/INT8) + CPU benchmarks."""
    onnx_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for tier, ckpt_p in (("base", base_ckpt), ("nano", nano_ckpt)):
        model, meta_st = load_v12_checkpoint(ckpt_p, tier=tier)
        info = export_and_benchmark_tier(
            tier,
            onnx_dir,
            model=model,
            warmup=2,
            runs=6,
            intra_threads=threads_bench,
            include_fp16=True,
        )
        # Also record optimal single-CCD CPU thread latency (4 for nano, 12 for base)
        opt_th = 4 if tier == "nano" else 12
        info["int8"]["bench_optimal_threads"] = benchmark_onnx_cpu(
            info["int8"]["path"], warmup=2, runs=6, intra_threads=opt_th, fft_workers=4
        )
        info["train_step"] = int(meta_st.get("step", 0))
        info["layer_weights"] = model.get_layer_weights()
        out[tier] = info
        log.info(
            "Exported %s INT8: %.2f MB | min_cos=%.6f | 15s=%.1f ms (th=%d) / %.1f ms (th=%d)",
            tier,
            info["int8"]["size_mb"],
            info["int8"]["min_cosine"],
            info["int8"]["bench"]["chunk_15s_median_ms"],
            threads_bench,
            info["int8"]["bench_optimal_threads"]["chunk_15s_median_ms"],
            opt_th,
        )
    return out


# ---------------------------------------------------------------------------
# 2. Fast Pipelined Single-Pass ONNX INT8 Catalog Embedding (Zero Teachers!)
# ---------------------------------------------------------------------------


def _decode_and_stft_track(paths_3: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Decode stereo/mono .opus chunks for one track, resample via PocketFFT/scipy, and extract STFT `(S, 240, 1440)`.

    Fixes UG1K-04:
      - Handles 48 kHz (e.g. `bench_underground_1k`) -> 24 kHz via `scipy.signal.resample_poly` with ZERO torchaudio dep.
      - Reflect-pads shorter chunks (e.g. 10.0s ug1k chunks) to 15.0s (`CHUNK_SAMPLES`) so frames 960..1440 never collapse
        into `-13.82` digital silence while keeping static-shape ONNX / Hexagon HTP compatibility.
      - Never swallows audio decode errors into silent all-zero arrays.
    """
    wavs = np.zeros((len(paths_3), 2, CHUNK_SAMPLES), dtype=np.float32)
    for si, p in enumerate(paths_3):
        y, sr = sf.read(p, dtype="float32", always_2d=True)
        if y.shape[0] == 0:
            raise ValueError(f"empty audio file: {p}")
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        else:
            y = y[:, :2]
        w = np.ascontiguousarray(y.T, dtype=np.float32)
        if int(sr) != SAMPLE_RATE:
            g = math.gcd(int(sr), int(SAMPLE_RATE))
            w = sp_signal.resample_poly(w, int(SAMPLE_RATE) // g, int(sr) // g, axis=-1).astype(np.float32)
        n_s = w.shape[-1]
        if n_s >= CHUNK_SAMPLES:
            wavs[si] = w[:, :CHUNK_SAMPLES]
        elif n_s >= 2:
            # Reflect-pad shorter chunks (e.g. 10.0s ug1k -> 15.0s) seamlessly instead of 33% digital silence!
            wavs[si] = np.pad(w, ((0, 0), (0, CHUNK_SAMPLES - n_s)), mode="reflect")[:, :CHUNK_SAMPLES]
        else:
            wavs[si, :, :n_s] = w
    return extract_stft_features_numpy(wavs, fft_workers=1)


def embed_catalog_onnx_int8(
    onnx_int8_path: str | Path,
    keys: list[str],
    chunk_paths_per_track: list[list[str]],
    out_npz: Path,
    *,
    tier: str = "base",
    tracks_per_batch: int = 8,
    decode_workers: int = 12,
    intra_threads: int | None = None,
) -> dict:
    """Single-pass ONNX INT8 embedding of an entire catalog (ZERO teachers, ZERO HTDemucs!)."""
    if out_npz.exists() and out_npz.stat().st_size > 1_000_000:
        with np.load(out_npz, allow_pickle=False) as d:
            if d["cf_emb"].shape[0] == len(keys):
                log.info("Reusing cached ONNX INT8 embeddings: %s (%d tracks)", out_npz.name, len(keys))
                return {"reused": True, "n_tracks": len(keys), "path": str(out_npz)}

    N = len(keys)
    S = len(chunk_paths_per_track[0])
    if intra_threads is None:
        intra_threads = 4 if tier == "nano" else 12
    sess = _make_ort_session(onnx_int8_path, intra_threads=intra_threads)

    cf_arr = np.zeros((N, S, 256), dtype=np.float16)
    c2_arr = np.zeros((N, S, 512), dtype=np.float16)
    mu_arr = np.zeros((N, S, 512), dtype=np.float16)
    mix_arr = np.zeros((N, S, 256), dtype=np.float16)
    stems_arr = np.zeros((N, S, 4, 256), dtype=np.float16)
    sact_arr = np.zeros((N, S, 4), dtype=np.float16)
    dyn_arr = np.zeros((N, S, 16), dtype=np.float16)
    traj_arr = np.zeros((N, S, 6), dtype=np.float16)

    t0 = time.time()
    # Pipeline: prefetch next batch of STFT features on threadpool while ORT runs current batch!
    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        batch_ranges = [(i, min(N, i + tracks_per_batch)) for i in range(0, N, tracks_per_batch)]
        fut = pool.submit(lambda r: list(pool.map(_decode_and_stft_track, chunk_paths_per_track[r[0]:r[1]])), batch_ranges[0])

        for bi, (i0, i1) in enumerate(batch_ranges):
            pairs = fut.result()
            if bi + 1 < len(batch_ranges):
                nxt = batch_ranges[bi + 1]
                fut = pool.submit(lambda r: list(pool.map(_decode_and_stft_track, chunk_paths_per_track[r[0]:r[1]])), nxt)

            feats_b = np.concatenate([p[0] for p in pairs], axis=0)  # (B*S, 240, 1440)
            aux_b = np.concatenate([p[1] for p in pairs], axis=0)    # (B*S, 1440, 4)
            outs = dict(zip(ONNX_OUTPUT_NAMES, sess.run(ONNX_OUTPUT_NAMES, {"feats": feats_b, "aux_stats": aux_b})))

            nb = i1 - i0
            sc = outs["stream_compact"].reshape(nb, S, 5, 6, 256)
            sa = outs["stem_active"].reshape(nb, S, 6, 4)

            mix_p = _l2_norm(sc[:, :, 0].mean(axis=2), axis=-1)  # (nb, S, 256)
            # Active-weighted stem pooling across K=6 tokens
            w_st = np.transpose(sa, (0, 1, 3, 2))[..., None]  # (nb, S, 4, 6, 1)
            st_p = (sc[:, :, 1:5] * w_st).sum(axis=3) / np.maximum(w_st.sum(axis=3), 1e-5)
            st_p = _l2_norm(st_p, axis=-1)

            cf_arr[i0:i1] = outs["cf_emb"].reshape(nb, S, 256).astype(np.float16)
            c2_arr[i0:i1] = outs["clap2_emb"].reshape(nb, S, 512).astype(np.float16)
            mu_arr[i0:i1] = outs["mulan_emb"].reshape(nb, S, 512).astype(np.float16)
            mix_arr[i0:i1] = mix_p.astype(np.float16)
            stems_arr[i0:i1] = st_p.astype(np.float16)
            sact_arr[i0:i1] = sa.mean(axis=2).astype(np.float16)
            dyn_arr[i0:i1] = outs["dynamics_16"].reshape(nb, S, 16).astype(np.float16)
            traj_arr[i0:i1] = outs["trajectory"].reshape(nb, S, 6).astype(np.float16)

            if (bi + 1) % 200 == 0 or i1 == N:
                dt = time.time() - t0
                rate = i1 / max(dt, 1e-3)
                log.info(
                    "[embed %s INT8] %d/%d tracks (%.1f tracks/s, %.1f ms/track, elapsed %.1fm)",
                    tier, i1, N, rate, 1000.0 / max(rate, 1e-3), dt / 60.0,
                )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(".tmp_" + out_npz.name)
    np.savez(
        tmp,
        keys=np.array(keys),
        cf_emb=cf_arr,
        clap2_emb=c2_arr,
        mulan_emb=mu_arr,
        stream_mix=mix_arr,
        stream_stems=stems_arr,
        stem_active=sact_arr,
        dynamics=dyn_arr,
        trajectory=traj_arr,
    )
    os.replace(tmp, out_npz)
    wall = time.time() - t0
    return {
        "reused": False,
        "n_tracks": N,
        "wall_seconds": round(wall, 1),
        "ms_per_track_3x15s": round(1000.0 * wall / max(N, 1), 2),
        "path": str(out_npz),
    }


# ---------------------------------------------------------------------------
# 3. Single-Pass `encoder_v1` View Builder + Embedding Health Audit
# ---------------------------------------------------------------------------


def build_encoder_v1_views(
    emb_npz: Path,
    raw_loudness: np.ndarray | None = None,
    *,
    mrl_dim: int = 256,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Build Phase 6g-compatible multi-view dict strictly from ONE single-pass `encoder_v1` INT8 cache."""
    with np.load(emb_npz, allow_pickle=False) as d:
        cf3 = np.asarray(d["cf_emb"], dtype=np.float32)[:, :, : int(mrl_dim)]  # (N, 3, D_mrl)
        c23 = np.asarray(d["clap2_emb"], dtype=np.float32)                     # (N, 3, 512)
        mu3 = np.asarray(d["mulan_emb"], dtype=np.float32)                     # (N, 3, 512)
        mx3 = np.asarray(d["stream_mix"], dtype=np.float32)                    # (N, 3, 256)
        st3 = np.asarray(d["stream_stems"], dtype=np.float32)                  # (N, 3, 4, 256)
        dyn3 = np.asarray(d["dynamics"], dtype=np.float32)                     # (N, 3, 16)

    cf3 = _l2_norm(cf3, axis=-1)
    cf_mean = _l2_norm(cf3.mean(axis=1), axis=-1)
    cf_std = cf3.std(axis=1)
    cf_delta = cf3[:, -1] - cf3[:, 0]
    cf_cat = np.concatenate([cf_mean, 0.45 * _l2_norm(cf_std, axis=-1), 0.30 * _l2_norm(cf_delta, axis=-1)], axis=1)
    cf_m = _pca_whiten_safe(cf_cat, k=min(256, cf_cat.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed)

    mu_mean = _l2_norm(mu3.mean(axis=1), axis=-1)
    mu_s = _pca_whiten_safe(mu_mean, k=min(384, mu_mean.shape[1]), eps_ratio=0.005, power=0.50, drop_pc1=False, seed=seed)
    mu_m = _pca_whiten_safe(mu_mean, k=min(384, mu_mean.shape[1]), eps_ratio=0.05, power=0.50, drop_pc1=False, seed=seed + 1)

    c2_mean = _l2_norm(c23.mean(axis=1), axis=-1)
    clap2_s = _pca_whiten_safe(c2_mean, k=min(384, c2_mean.shape[1]), eps_ratio=0.005, power=0.50, drop_pc1=False, seed=seed + 2)

    mx_mean = _l2_norm(mx3.mean(axis=1), axis=-1)
    omar_w = _pca_whiten_safe(mx_mean, k=min(256, mx_mean.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 3)

    st_mean = st3.mean(axis=1).reshape(st3.shape[0], -1)  # (N, 1024)
    stems_w = _pca_whiten_safe(st_mean, k=256, eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 4)

    # Combine stream_mix + stems as single-pass acoustic texture view (analog of mert_s slot in Phase 6g)
    mert_s = _l2_norm(np.concatenate([0.65 * omar_w, 0.55 * stems_w], axis=1), axis=-1)
    mert_s = _pca_whiten_safe(mert_s, k=256, eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 5)

    loud = raw_loudness if raw_loudness is not None else dyn3.mean(axis=1)[:, 8]
    health = {
        f"cf_emb_d{mrl_dim}": check_embedding_health(cf_mean, raw_loudness=loud, seed=seed),
        "clap2_emb": check_embedding_health(c2_mean, raw_loudness=loud, seed=seed),
        "mulan_emb": check_embedding_health(mu_mean, raw_loudness=loud, seed=seed),
        "stream_mix": check_embedding_health(mx_mean, raw_loudness=loud, seed=seed),
    }

    views = {
        "cf_s": cf_mean,
        "r_cf_s": compute_csls_hubness(cf_mean, 20),
        "cf_m": cf_m,
        "r_cf_m": compute_csls_hubness(cf_m, 20),
        "mu_s": mu_s,
        "r_mu_s": compute_csls_hubness(mu_s, 20),
        "mu_m": mu_m,
        "r_mu_m": compute_csls_hubness(mu_m, 20),
        "clap2_s": clap2_s,
        "r_clap2_s": compute_csls_hubness(clap2_s, 20),
        "mert_s": mert_s,
        "r_mert_s": compute_csls_hubness(mert_s, 20),
        "omar_w": omar_w,
        "r_omar_w": compute_csls_hubness(omar_w, 20),
        "stems_w": stems_w,
        "r_stems_w": compute_csls_hubness(stems_w, 20),
    }
    return views, health


# ---------------------------------------------------------------------------
# 4. Zero-Leakage `bench_p6` 1,000-User & 258-User Evaluation
# ---------------------------------------------------------------------------


def evaluate_tier_on_bench_p6(
    tier: str,
    emb_npz: Path,
    bench_dir: Path,
    cache_dir: Path,
    *,
    stage1_audio_emb_npz: Path | None = None,
    n_mlp_train_main: int = 10000,
    n_mlp_train_r6: int = 5000,
    top_k: int = 500,
    seed: int = 7,
) -> dict:
    """Evaluate one ONNX INT8 tier (`base` or `nano`) on `bench_p6` (1k users + MRL + Strict R6 + Leak-Free 5-Fold)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ext_npz = bench_dir / "external_lb_100k.npz"
    train_npz = bench_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    cache_1k = bench_dir / "bench_1k_cache"

    pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6_indices = np.asarray(pack.held_r6_indices, dtype=np.int64)
    held_r6_set = {int(x) for x in held_r6_indices}
    # AUD-01 fix: col 8 is mix_db (col 0 is drums_db!)
    mix_db = pack.dynamics[:, 8]

    # Exact same 1,000 test users + 600 internal val users + strictly disjoint MLP train users
    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(ext_npz, held_r6_indices, seed=2026)
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        saved_eval_ids = np.asarray(d["eval_orig_ids"], dtype=np.int64)
        train_user_pop = np.asarray(d["train_user_pop"], dtype=np.int64)
        train_play_sum = np.asarray(d["train_play_sum"], dtype=np.float64)
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert train_meta["zero_overlap_verified"] is True
    assert np.array_equal(np.sort(eval_orig_ids), np.sort(saved_eval_ids))
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))
    n_train_users = int(train_meta["n_train_track_users"])

    val_users_int, val_local_ids, _ = sample_stratified_1k_users(
        train_npz, held_r6_indices, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100, seed=9001
    )
    val_local_set = {int(x) for x in val_local_ids}
    tr_users_m, tr_ids_m = sample_disjoint_external_users(
        train_npz, arts, n_users=n_mlp_train_main, exclude_local_user_ids=val_local_set, seed=seed + 2027
    )
    tr_users_r, _ = sample_disjoint_external_users(
        train_npz, arts, n_users=n_mlp_train_r6, exclude_local_user_ids=val_local_set,
        exclude_track_ids=held_r6_set, seed=seed + 3037
    )
    assert set(train_orig_ids[tr_ids_m].tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    pop_score_tr = train_user_pop.astype(np.float64) + 0.01 * np.log1p(train_play_sum)
    long_tail_mask = pop_score_tr <= float(np.median(pop_score_tr))
    cat_meta, track_genre_probs, _ = load_catalog_meta_and_genres(bench_dir)
    neutral_emb = _l2_norm(np.asarray(pack.mu_mid, dtype=np.float32), axis=1)
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=16, seed=seed)

    user_cluster_dists, user_genre_dists = [], []
    for u in eval_users:
        idxs, w = u["c_train_items"]
        p_cl = np.zeros(16, dtype=np.float64)
        for ti, wi in zip(idxs, w):
            p_cl[int(cluster_ids[int(ti)])] += float(wi)
        p_cl /= max(p_cl.sum(), 1e-12)
        user_cluster_dists.append(p_cl)
        w_n = w / (w.sum() + 1e-8)
        p_gn = (track_genre_probs[idxs] * w_n[:, None]).sum(axis=0).astype(np.float64)
        p_gn /= max(p_gn.sum(), 1e-12)
        user_genre_dists.append(p_gn)

    c_train_items = [u["c_train_items"] for u in eval_users]
    r6_train_items = [u["r6_train_items"] for u in eval_users]
    val_c_items = [u["c_train_items"] for u in val_users_int]
    val_r6_items = [u["r6_train_items"] for u in val_users_int]
    cfg_p6g = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.55, artist_coherence_tau=2.0)

    def _eval_scores(s_c: np.ndarray, s_r: np.ndarray | None, cap: int | None = None, *, n_boot: int = 1000) -> tuple[dict, dict[str, np.ndarray]]:
        return evaluate_model_1k(
            eval_users,
            s_c,
            s_r,
            track_artist_id=arts,
            neutral_emb=neutral_emb,
            train_user_pop=train_user_pop,
            train_play_sum=train_play_sum,
            n_train_users=n_train_users,
            long_tail_mask=long_tail_mask,
            held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids,
            user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs,
            user_genre_dists=user_genre_dists,
            max_per_artist=cap,
            n_boot=n_boot,
            seed=seed,
        )

    # 1. MRL prefix comparison (64 vs 128 vs 256) using Stage-1 EB-Ridge + LOO directly on single-pass encoder_v1!
    mrl_results: dict[str, dict] = {}
    views_256 = None
    health_256 = None
    precs_m_256 = None
    precs_r_256 = None

    for d_mrl in (64, 128, 256):
        views, health = build_encoder_v1_views(emb_npz, raw_loudness=mix_db, mrl_dim=d_mrl, seed=seed)
        prec_m = {
            k: fit_external_taste_precision(views[k], train_npz, max_users=20000, seed=seed)
            for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")
        }
        prec_r = {
            k: fit_external_taste_precision(views[k], train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10)
            for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")
        }

        # Pure cf_emb-only EB-Ridge (tests standalone MRL indexing at 64/128/256 bytes!)
        spec_cf_only_m = [UnifiedViewSpec("cf_s", views["cf_s"], views["r_cf_s"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=prec_m["cf_s"])]
        spec_cf_only_r = [UnifiedViewSpec("cf_s", views["cf_s"], views["r_cf_s"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=prec_r["cf_s"])]
        u_cf_m = EigenRhythmUnifiedV3(spec_cf_only_m, cfg_p6g)
        u_cf_r = EigenRhythmUnifiedV3(spec_cf_only_r, cfg_p6g)
        s_cf1_c, s_cfa_c = u_cf_m.score_components(c_train_items, arts, compute_artist_coherence=True)
        s_cf1_r, s_cfa_r = u_cf_r.score_components(r6_train_items, arts, compute_artist_coherence=True)
        s_cf_loo_c = combine_track_and_artist_coherence(s_cf1_c, s_cfa_c, arts, beta=0.55, tau=2.0, scale_preserve=False)
        s_cf_loo_r = combine_track_and_artist_coherence(s_cf1_r, s_cfa_r, arts, beta=0.55, tau=2.0, scale_preserve=False)

        # Full single-pass multi-head Stage-1 (cf_emb[:d] + clap2_emb + mulan_emb + stream_compact)
        specs_m = make_p6g_stage1_specs(views["cf_s"], views["r_cf_s"], views["cf_m"], views["r_cf_m"], views, prec_m)
        specs_r = make_p6g_stage1_specs(views["cf_s"], views["r_cf_s"], views["cf_m"], views["r_cf_m"], views, prec_r)
        u_m = EigenRhythmUnifiedV3(specs_m, cfg_p6g)
        u_r = EigenRhythmUnifiedV3(specs_r, cfg_p6g)
        s1_c, sa_c = u_m.score_components(c_train_items, arts, compute_artist_coherence=True)
        s1_r, sa_r = u_r.score_components(r6_train_items, arts, compute_artist_coherence=True)
        s_loo_c = combine_track_and_artist_coherence(s1_c, sa_c, arts, beta=0.55, tau=2.0, scale_preserve=False)
        s_loo_r = combine_track_and_artist_coherence(s1_r, sa_r, arts, beta=0.55, tau=2.0, scale_preserve=False)

        mrl_results[f"d{d_mrl}"] = {
            "cf_only_eb_ridge_peak": _eval_scores(s_cf_loo_c, s_cf_loo_r, cap=None, n_boot=400)[0],
            "cf_only_eb_ridge_cap2": _eval_scores(s_cf_loo_c, s_cf_loo_r, cap=2, n_boot=400)[0],
            "multihead_eb_ridge_peak": _eval_scores(s_loo_c, s_loo_r, cap=None, n_boot=400)[0],
            "multihead_eb_ridge_cap2": _eval_scores(s_loo_c, s_loo_r, cap=2, n_boot=400)[0],
            "health_cf": health[f"cf_emb_d{d_mrl}"],
        }
        if d_mrl == 256:
            views_256 = views
            health_256 = health
            precs_m_256 = prec_m
            precs_r_256 = prec_r
            s_base_c_256, s_base_r_256 = s_loo_c, s_loo_r
            val_1t_c, val_ar_c = u_m.score_components(val_c_items, arts, compute_artist_coherence=True)
            val_1t_r, val_ar_r = u_r.score_components(val_r6_items, arts, compute_artist_coherence=True)
            val_loo_c = combine_track_and_artist_coherence(val_1t_c, val_ar_c, arts, beta=0.55, tau=2.0, scale_preserve=False)
            val_loo_r = combine_track_and_artist_coherence(val_1t_r, val_ar_r, arts, beta=0.55, tau=2.0, scale_preserve=False)

    assert views_256 is not None and precs_m_256 is not None and precs_r_256 is not None

    # 2. Refit Phase 6g Top-500 ListNet MLP500 directly on single-pass encoder_v1 outputs (strict zero-leakage!)
    views_rr = {
        "cf_s": views_256["cf_s"], "r_cf_s": views_256["r_cf_s"],
        "cf_m": views_256["cf_m"],
        "mu_s": views_256["mu_s"], "r_mu_s": views_256["r_mu_s"],
        "mert_s": views_256["mert_s"], "r_mert_s": views_256["r_mert_s"],
        "clap2_s": views_256["clap2_s"], "r_clap2_s": views_256["r_clap2_s"],
        "omar_w": views_256["omar_w"], "r_omar": views_256["r_omar_w"],
        "stems_w": views_256["stems_w"], "r_stems": views_256["r_stems_w"],
    }
    aux_cat = precompute_catalog_setrank_aux(views_rr, arts)

    X_tr_m, Y_tr_m, _ = _build_setrank_dataset_chunked(
        tr_users_m, views_rr, precs_m_256, arts, cfg_p6g, top_k=top_k, use_art_coh_base=True, chunk_size=1000
    )
    X_tr_r, Y_tr_r, _ = _build_setrank_dataset_chunked(
        tr_users_r, views_rr, precs_r_256, arts, cfg_p6g, top_k=top_k, use_art_coh_base=True,
        exclude_track_ids=held_r6_set, chunk_size=1000
    )

    mlp_m = train_listnet_mlp_reranker(X_tr_m, Y_tr_m, hidden_dim=64, epochs=14, batch_size=128, seed=seed)
    mlp_r = train_listnet_mlp_reranker(X_tr_r, Y_tr_r, hidden_dim=64, epochs=14, batch_size=128, seed=seed + 10)

    def _cands_for(users_list, sc, sr):
        cc, rc = [], []
        for ui, u in enumerate(users_list):
            seen_arr = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
            cc.append(fast_rank_subset(sc[ui], np.where(~np.isin(arts, seen_arr))[0], top_k=top_k))
            rc.append(fast_rank_subset(sr[ui], held_r6_indices, top_k=top_k))
        return cc, rc

    v_cc, v_rc = _cands_for(val_users_int, val_loo_c, val_loo_r)
    X_vc, _, _ = build_setrank_features(val_c_items, v_cc, val_loo_c, views_rr, arts, precs=precs_m_256, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_cat)
    X_vr, _, _ = build_setrank_features(val_r6_items, v_rc, val_loo_r, views_rr, arts, precs=precs_r_256, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_cat)
    v_pred_c = predict_listnet_reranker(mlp_m, X_vc)
    v_pred_r = predict_listnet_reranker(mlp_r, X_vr)
    alpha_c, _ = _tune_splice_alpha_internal(val_loo_c, v_cc, v_pred_c, val_users_int, arts, is_r6=False)
    alpha_r, _ = _tune_splice_alpha_internal(val_loo_r, v_rc, v_pred_r, val_users_int, arts, is_r6=True)

    e_cc, e_rc = _cands_for(eval_users, s_base_c_256, s_base_r_256)
    X_ec, _, _ = build_setrank_features(c_train_items, e_cc, s_base_c_256, views_rr, arts, precs=precs_m_256, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_cat)
    X_er, _, _ = build_setrank_features(r6_train_items, e_rc, s_base_r_256, views_rr, arts, precs=precs_r_256, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_cat)
    s_mlp_c = splice_top_k_scores(s_base_c_256, e_cc, predict_listnet_reranker(mlp_m, X_ec), alpha=alpha_c)
    s_mlp_r = splice_top_k_scores(s_base_r_256, e_rc, predict_listnet_reranker(mlp_r, X_er), alpha=alpha_r)

    res_flag_cap2, pu_flag_cap2 = _eval_scores(s_mlp_c, s_mlp_r, cap=2, n_boot=1000)
    res_peak, pu_peak = _eval_scores(s_mlp_c, s_mlp_r, cap=None, n_boot=1000)

    # 3. 300-user commercial win rates vs Tidal v2, YTM Radio, YTM+Related, Deezer (strictly cached, zero network!)
    sub300_idx = select_stratified_commercial_subset(eval_users, n_per_tier=100)
    dz_cache, ytm_cache, tidal_cache, _ = supplement_commercial_caches_for_subset(
        bench_dir, cache_1k, eval_users, sub300_idx, cat_meta, top_k_seeds=5, max_wall_seconds=1.0, fetch_missing=False
    )
    ytm_matcher = CatalogMatcher(cat_meta)
    tidal_matcher = CatalogMatcher(cat_meta, isrc_by_track_id=tidal_cache.get("isrc_by_track_id") or {})
    comm_scores: dict[str, np.ndarray] = {
        k: np.zeros((len(eval_users), pack.N), dtype=np.float32)
        for k in ("deezer_radio", "ytm_radio", "ytm_radio_plus_related", "tidal_v2")
    }
    for ui, u in enumerate(eval_users):
        wt_c = {int(i): float(w) for i, w in zip(*u["c_train_items"])}
        for ti, s in map_deezer_scores(wt_c, cat_meta, dz_cache).items():
            comm_scores["deezer_radio"][ui, ti] = s
        for ti, s in map_ytm_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_scores["ytm_radio"][ui, ti] = s
        for ti, s in map_ytm_plus_related_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_scores["ytm_radio_plus_related"][ui, ti] = s
        for ti, s in map_tidal_scores(wt_c, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            comm_scores["tidal_v2"][ui, ti] = s

    pu_comm: dict[str, dict[str, np.ndarray]] = {}
    for ck, c_mat in comm_scores.items():
        _, pu_c = evaluate_model_1k(
            eval_users, c_mat, None,
            track_artist_id=arts, neutral_emb=neutral_emb,
            train_user_pop=train_user_pop, train_play_sum=train_play_sum, n_train_users=n_train_users,
            long_tail_mask=long_tail_mask, held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids, user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs, user_genre_dists=user_genre_dists,
            max_per_artist=None, tiebreak_zeros=True, n_boot=200, seed=seed,
        )
        pu_comm[ck] = pu_c

    win_rates_cap2 = {
        ck: compute_win_rates(pu_flag_cap2, pu_comm[ck], subset_indices=sub300_idx, n_boot=1000, seed=seed)
        for ck in ("tidal_v2", "ytm_radio", "ytm_radio_plus_related", "deezer_radio")
    }
    win_rates_peak = {
        ck: compute_win_rates(pu_peak, pu_comm[ck], subset_indices=sub300_idx, n_boot=1000, seed=seed)
        for ck in ("tidal_v2", "ytm_radio", "ytm_radio_plus_related", "deezer_radio")
    }

    # 4. Strict 5-Fold 0-Play Artist Audit on 258-user corpus:
    # ONLY run strictly leak-free 5-fold CF-projector audit on Stage-1 pure-audio embeddings (0.0% CF overlap!)
    # so we NEVER claim a single Stage-2 checkpoint (whose global CF pairs saw 88.1% of 5-fold artists) as 0-play!
    strict_5fold: dict[str, Any] = {"zero_play_artist_verified": False}
    if stage1_audio_emb_npz is not None and stage1_audio_emb_npz.exists():
        s1_views, _ = build_encoder_v1_views(stage1_audio_emb_npz, raw_loudness=mix_db, mrl_dim=256, seed=seed)
        U258 = len(pack.c_train_items)
        f_s1_loo = np.zeros((U258, pack.N), dtype=np.float32)
        f_s2_mlp = np.zeros((U258, pack.N), dtype=np.float32)
        cfg258 = make_p6g_v3_config(rec_boost=0.45, artist_coherence_beta=0.55, artist_coherence_tau=2.0)
        # Pass all 5 pure Stage-1 audio serving views (ZERO CF labels ever seen; anchor_indices=(0, 1) = MuLan + CLAP2)
        s1_audio_views = [
            s1_views["mu_s"],
            s1_views["clap2_s"],
            s1_views["mert_s"],
            s1_views["omar_w"],
            s1_views["stems_w"],
        ]
        for fi in range(5):
            f_users = [ui for ui in range(U258) if int(pack.user_folds[ui]) == fi]
            held_a = {int(arts[int(t)]) for ui in f_users for t in pack.c_test_tracks[ui]}
            # Strictly exclude ALL held_a artists from RDLAE CF pairs, fold CF projector, EB precision & MLP!
            cf_fold = build_external_rdlae_fease_cf_pairs_and_svd(
                train_npz, exclude_artist_ids=held_a, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
                top_k_per_track=35, svd_dim=256, seed=seed + fi,
            )
            assert set(int(arts[x]) for x in cf_fold["pairs"].ravel()).isdisjoint(held_a), "LEAKAGE in 5-fold CF pairs!"
            _, cf_f_emb = train_attentive_stats_cf_projector(
                s1_audio_views,
                cf_fold["pairs"],
                cf_fold["weights"],
                arts,
                anchor_indices=(0, 1),
                svd_target=cf_fold["svd_target"],
                svd_mask=cf_fold["svd_mask"],
                proj_dim=256,
                steps=600,
                seed=seed + fi,
            )
            cf_fs = _pca_whiten_safe(cf_f_emb, k=256, eps_ratio=0.005, power=0.50, drop_pc1=False, seed=seed + fi)
            cf_fm = _pca_whiten_safe(cf_f_emb, k=256, eps_ratio=0.05, power=0.50, drop_pc1=False, seed=seed + fi)
            r_fs = compute_csls_hubness(cf_fs, 20)
            r_fm = compute_csls_hubness(cf_fm, 20)
            pm_f = {
                "cf_s": fit_external_taste_precision(cf_fs, train_npz, exclude_artist_ids=held_a, max_users=15000, seed=seed + 100 + fi),
                "cf_m": fit_external_taste_precision(cf_fm, train_npz, exclude_artist_ids=held_a, max_users=15000, seed=seed + 100 + fi),
                "mu_s": fit_external_taste_precision(s1_views["mu_s"], train_npz, exclude_artist_ids=held_a, max_users=15000, seed=seed + 100 + fi),
                "mu_m": fit_external_taste_precision(s1_views["mu_m"], train_npz, exclude_artist_ids=held_a, max_users=15000, seed=seed + 100 + fi),
                "mert_s": fit_external_taste_precision(s1_views["mert_s"], train_npz, exclude_artist_ids=held_a, max_users=15000, seed=seed + 100 + fi),
                "clap2_s": fit_external_taste_precision(s1_views["clap2_s"], train_npz, exclude_artist_ids=held_a, max_users=15000, seed=seed + 100 + fi),
            }
            sub_items = [pack.c_train_items[ui] for ui in f_users]
            sub_recs = [pack.c_train_rec[ui] for ui in f_users]
            specs_f = make_p6g_stage1_specs(cf_fs, r_fs, cf_fm, r_fm, s1_views, pm_f)
            u_f = EigenRhythmUnifiedV3(specs_f, cfg258)
            sub_1t, sub_ar = u_f.score_components(sub_items, arts, user_recs=sub_recs, compute_artist_coherence=True)
            sub_loo = combine_track_and_artist_coherence(sub_1t, sub_ar, arts, beta=0.55, tau=2.0, scale_preserve=False)

            vd_f = {
                "cf_s": cf_fs, "r_cf_s": r_fs, "cf_m": cf_fm,
                "mu_s": s1_views["mu_s"], "r_mu_s": s1_views["r_mu_s"],
                "mert_s": s1_views["mert_s"], "r_mert_s": s1_views["r_mert_s"],
                "clap2_s": s1_views["clap2_s"], "r_clap2_s": s1_views["r_clap2_s"],
                "omar_w": s1_views["omar_w"], "r_omar": s1_views["r_omar_w"],
                "stems_w": s1_views["stems_w"], "r_stems": s1_views["r_stems_w"],
            }
            aux_f = precompute_catalog_setrank_aux(vd_f, arts)
            f_tr_u, _ = sample_disjoint_external_users(train_npz, arts, n_users=2500, exclude_artist_ids=held_a, seed=seed + 500 + fi)
            Xf_tr, Yf_tr, _ = _build_setrank_dataset_chunked(
                f_tr_u, vd_f, pm_f, arts, cfg_p6g, top_k=top_k, use_art_coh_base=True, exclude_artist_ids=held_a, chunk_size=1000
            )
            m_f = train_listnet_mlp_reranker(Xf_tr, Yf_tr, hidden_dim=64, epochs=14, batch_size=128, seed=seed + 100 + fi)
            fcands = [
                fast_rank_subset(
                    sub_loo[ki],
                    np.where(~np.isin(arts, np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))))[0],
                    top_k=top_k,
                )
                for ki, ui in enumerate(f_users)
            ]
            Xf_ev, _, _ = build_setrank_features(
                sub_items, fcands, sub_loo, vd_f, arts, user_recs=sub_recs, rec_boost=0.45,
                precs=pm_f, v3_cfg=cfg258, include_artist_features=True, catalog_aux=aux_f,
            )
            sub_s2 = splice_top_k_scores(sub_loo, fcands, predict_listnet_reranker(m_f, Xf_ev), alpha=alpha_c)
            for ki, ui in enumerate(f_users):
                f_s1_loo[ui] = sub_loo[ki]
                f_s2_mlp[ui] = sub_s2[ki]

        strict_5fold = {
            "zero_play_artist_verified": True,
            "source_checkpoint": str(stage1_audio_emb_npz.name),
            "eb_ridge_cap2": evaluate_scores(pack, cold_scores=f_s1_loo, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
            "flagship_cap2": evaluate_scores(pack, cold_scores=f_s2_mlp, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
            "peak": evaluate_scores(pack, cold_scores=f_s2_mlp, diversity_emb=neutral_emb, n_boot=500, seed=seed),
        }

    return {
        "tier": tier,
        "health_256": health_256,
        "alpha_c": round(float(alpha_c), 3),
        "alpha_r": round(float(alpha_r), 3),
        "flagship_cap2": res_flag_cap2,
        "peak": res_peak,
        "mrl_comparison": mrl_results,
        "win_rates_cap2_300_commercial": win_rates_cap2,
        "win_rates_peak_300_commercial": win_rates_peak,
        "strict_5fold_zero_play_artist_258": strict_5fold,
    }


# ---------------------------------------------------------------------------
# 5. 100% Unseen Zero-Shot Evaluation on `bench_underground_1k` (17,303 tracks, 1,000 users)
# ---------------------------------------------------------------------------


def evaluate_zero_shot_underground_1k(
    ug_dir: Path,
    base_emb_npz: Path,
    nano_emb_npz: Path,
    *,
    seed: int = 7,
) -> dict:
    """Evaluate single-pass ONNX INT8 `base` & `nano` (0% seen tracks/artists!) vs 4-teacher & EASE^R on ug1k."""
    v2_dir = ug_dir / "embeddings_v2"
    keys: list[str] = json.loads((v2_dir / "keys.json").read_text())
    N = len(keys)
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}

    # Load strictly read-only metadata and 1,000 stratified underground eval users
    con = sqlite3.connect(f"file:{(ug_dir / 'corpus.sqlite').resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    art_map: dict[str, int] = {}
    arts = np.zeros(N, dtype=np.int64)
    for r in con.execute("SELECT track_id, norm_artist FROM catalog_tracks WHERE chunk_status='ok'"):
        idx = tid_to_idx.get(int(r["track_id"]))
        if idx is None:
            continue
        na = str(r["norm_artist"] or "")
        if na not in art_map:
            art_map[na] = len(art_map)
        arts[idx] = art_map[na]

    user_rows = con.execute("SELECT user_name FROM users ORDER BY user_name").fetchall()
    user_names = [str(r["user_name"]) for r in user_rows]
    user_listens: dict[str, dict[int, int]] = {u: {} for u in user_names}
    for r in con.execute("SELECT user_name, track_id FROM user_listens"):
        un = str(r["user_name"])
        idx = tid_to_idx.get(int(r["track_id"]))
        if un in user_listens and idx is not None:
            user_listens[un][idx] = user_listens[un].get(idx, 0) + 1
    con.close()

    # Deterministic 80/20 unseen-artist split per underground user (matching bench_1k_p6 protocol!)
    ug_eval_users: list[dict] = []
    for ui, un in enumerate(user_names):
        tc = user_listens[un]
        if len(tc) < 20:
            continue
        idxs = np.array(sorted(tc.keys()), dtype=np.int64)
        cnts = np.array([tc[int(i)] for i in idxs], dtype=np.float32)
        u_arts = arts[idxs]
        uniq_a = np.unique(u_arts)
        if len(uniq_a) < 10:
            continue
        u_rng = np.random.default_rng(1000 + ui)
        n_hold = min(max(2, round(0.20 * len(uniq_a))), len(uniq_a) - 3)
        hold_a = {int(a) for a in u_rng.choice(uniq_a, size=n_hold, replace=False)}
        is_hold = np.array([int(a) in hold_a for a in u_arts], dtype=bool)
        if int(is_hold.sum()) < 2 or int((~is_hold).sum()) < 10:
            continue
        tr_idx = idxs[~is_hold]
        tr_w = np.log1p(cnts[~is_hold]).astype(np.float32)
        te_idx = idxs[is_hold]
        te_cnt = cnts[is_hold]
        seen_a = {int(a) for a in arts[tr_idx]}
        assert seen_a.isdisjoint(hold_a)
        ug_eval_users.append({
            "train_items": (tr_idx, tr_w),
            "seen_artists": seen_a,
            "test_tracks": {int(x) for x in te_idx},
            "test_sticky": {int(x) for x, c in zip(te_idx, te_cnt) if c >= 3.0},
        })

    ext_ug = ug_dir / "external_lb_underground.npz"
    with np.load(ext_ug, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        meta_ug = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert int(meta_ug.get("overlap_with_bench_users", -1)) == 0, "LEAKAGE in external_lb_underground.npz!"

    # Build sparse external user-track matrix for EASE^R warm CF reference + raw play/user counts for IPS
    U_ext = len(t_ptr) - 1
    row_t = np.repeat(np.arange(U_ext, dtype=np.int32), np.diff(t_ptr))
    X_t = sparse.csr_matrix((np.log1p(t_cnt.astype(np.float32)), (row_t, t_idx)), shape=(U_ext, N), dtype=np.float32)
    pop_cnt = np.asarray(X_t.getnnz(axis=0), dtype=np.int64)
    # UG1K-04 fix: ug1k dynamics.npy has shape (17303, 3, 8) with mix_db at col 0 (whereas bench_p6 is 16-d col 8)
    dyn_ug_raw = np.asarray(np.load(v2_dir / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    dyn_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

    def _eval_ug_scores(scores: np.ndarray, *, cap: int | None = None) -> dict:
        ndcgs, stickys, ipss, aucs, hits = [], [], [], [], []
        ua20s, cov_set = [], set()
        for ui, u in enumerate(ug_eval_users):
            seen_arr = np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))
            cands = np.where(~np.isin(arts, seen_arr))[0]
            sc = scores[ui]
            top20 = (
                fast_rank_subset_artist_capped(sc, cands, arts, top_k=20, max_per_artist=cap)
                if cap is not None
                else fast_rank_subset(sc, cands, top_k=20)
            )
            rm = rank_metrics_from_top(top20, u["test_tracks"], k_ndcg=20, k_rec=20)
            ndcgs.append(rm["ndcg"])
            hits.append(1.0 if any(int(t) in u["test_tracks"] for t in top20) else 0.0)
            # P7-08 #7 fix: pass raw integer pop counts (NOT probabilities!) to ips_debiased_ndcg_at_k
            ipss.append(ips_debiased_ndcg_at_k(top20, u["test_tracks"], pop_cnt, k=20))
            if u["test_sticky"]:
                stickys.append(rank_metrics_from_top(top20, u["test_sticky"], k_ndcg=20, k_rec=20)["ndcg"])
            y_bin = np.isin(cands, list(u["test_tracks"])).astype(bool)
            # P7-08 #6 fix: fast_roc_auc(scores, pos_mask) — scores FIRST, boolean labels SECOND!
            aucs.append(fast_roc_auc(sc[cands], y_bin))
            ua20s.append(len({int(arts[t]) for t in top20}))
            cov_set.update(int(t) for t in top20)
        return {
            "ndcg@20": bootstrap_ci(ndcgs, seed=seed),
            "sticky_ndcg@20": round(float(np.mean(stickys)), 4) if stickys else 0.0,
            "ips_ndcg@20": round(float(np.mean(ipss)), 4),
            "roc_auc": round(float(np.mean(aucs)), 4),
            "hit@20": round(float(np.mean(hits)), 4),
            "unique_artists@20": round(float(np.mean(ua20s)), 2),
            "coverage@20_pct": round(100.0 * len(cov_set) / float(N), 2),
        }

    train_items_ug = [u["train_items"] for u in ug_eval_users]
    cfg_ug = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.55, artist_coherence_tau=2.0)

    # 1. Exact Woodbury EASE^R baseline on external_lb_underground.npz:
    # P = (I - Z K) / lam, diag(lam * P) = 1 - sum_r Z_jr * K_rj, B_ij = -P_ij / P_jj (with diag(B) = 0).
    # For unseen-artist candidates j not in history x_u, (x_u @ B)_j = ((x_u @ Z) @ K)_j / (lam * P_jj)!
    nnz = np.diff(X_t.indptr)
    X_u = X_t[(nnz >= 2) & (nnz <= 1500)]
    u_sc = 1.0 / np.sqrt(np.maximum(np.diff(X_u.indptr), 1).astype(np.float32))
    X_un = sparse.diags(u_sc) @ X_u
    from scipy.sparse.linalg import svds
    _, s_sv, vt_sv = svds(X_un, k=256, random_state=seed)
    Z = torch.from_numpy((vt_sv.T * s_sv[None, :]).astype(np.float32))
    lam_e = 100.0
    M = Z.T @ Z
    M[torch.arange(256), torch.arange(256)] += lam_e
    K_mat = torch.cholesky_solve(Z.T, torch.linalg.cholesky(M))  # (256, N)
    Z_np = Z.numpy()
    K_np = K_mat.numpy()
    lam_p_diag = np.maximum(1.0 - np.sum(Z_np * K_np.T, axis=1), 1e-4).astype(np.float32)  # (N,)
    U_sp = np.zeros((len(ug_eval_users), 256), dtype=np.float32)
    for ui, (idxs, w) in enumerate(train_items_ug):
        U_sp[ui] = w @ Z_np[idxs]
    ease_scores = ((U_sp @ K_np) / lam_p_diag[None, :]).astype(np.float32)
    for ui, (idxs, _) in enumerate(train_items_ug):
        ease_scores[ui, idxs] = -1e9
    res_ug: dict[str, Any] = {
        "n_tracks": N,
        "n_eval_users": len(ug_eval_users),
        "n_external_lb_users": U_ext,
        "overlap_with_bench_users": 0,
        "ease_r_warm": _eval_ug_scores(ease_scores, cap=None),
    }
    del Z, K_mat, ease_scores

    # 2. 4-Teacher Zero-Shot Pure Audio + EB-Ridge reference on ug1k (`mulan + clap2_l + mert_330m + omar`)
    mu_t = _pca_whiten_safe(np.asarray(np.load(v2_dir / "mulan.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=384, eps_ratio=0.005, drop_pc1=True, seed=seed)
    c2_t = _pca_whiten_safe(np.asarray(np.load(v2_dir / "clap2_l.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1), k=384, eps_ratio=0.005, drop_pc1=True, seed=seed)
    me_t = _pca_whiten_safe(np.asarray(np.load(v2_dir / "mert_330m.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2)), k=384, eps_ratio=0.005, drop_pc1=True, seed=seed)
    om_t = _pca_whiten_safe(np.asarray(np.load(v2_dir / "omar.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2)), k=256, eps_ratio=0.01, drop_pc1=True, seed=seed)
    specs_4t = [
        UnifiedViewSpec("mu", mu_t, compute_csls_hubness(mu_t, 20), w_ridge=0.35 * 0.88, w_csls=0.35 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
        UnifiedViewSpec("c2", c2_t, compute_csls_hubness(c2_t, 20), w_ridge=0.35 * 0.88, w_csls=0.35 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
        UnifiedViewSpec("me", me_t, compute_csls_hubness(me_t, 20), w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
        UnifiedViewSpec("om", om_t, compute_csls_hubness(om_t, 20), w_ridge=0.10 * 0.88, w_csls=0.10 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
    ]
    u_4t = EigenRhythmUnifiedV3(specs_4t, cfg_ug)
    s4_1, s4_a = u_4t.score_components(train_items_ug, arts, compute_artist_coherence=True)
    s4_loo = combine_track_and_artist_coherence(s4_1, s4_a, arts, beta=0.55, tau=2.0, scale_preserve=False)
    res_ug["four_teacher_audio_ridge_cap2"] = _eval_ug_scores(s4_loo, cap=2)
    res_ug["four_teacher_audio_ridge_peak"] = _eval_ug_scores(s4_loo, cap=None)

    # 3. Single-pass ONNX INT8 `base` & `nano` (100% zero-shot — NEVER trained on ug1k!)
    for tier, ep in (("base", base_emb_npz), ("nano", nano_emb_npz)):
        for d_mrl in (64, 256):
            views, health = build_encoder_v1_views(ep, raw_loudness=dyn_ug, mrl_dim=d_mrl, seed=seed)
            specs_e = [
                UnifiedViewSpec("cf_s", views["cf_s"], views["r_cf_s"], w_ridge=0.50 * 0.88, w_csls=0.50 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("c2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("mx_s", views["mert_s"], views["r_mert_s"], w_ridge=0.10 * 0.88, w_csls=0.10 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
            ]
            u_e = EigenRhythmUnifiedV3(specs_e, cfg_ug)
            se_1, se_a = u_e.score_components(train_items_ug, arts, compute_artist_coherence=True)
            se_loo = combine_track_and_artist_coherence(se_1, se_a, arts, beta=0.55, tau=2.0, scale_preserve=False)
            key_p = f"encoder_v1_{tier}_int8_d{d_mrl}"
            res_ug[f"{key_p}_cap2"] = _eval_ug_scores(se_loo, cap=2)
            res_ug[f"{key_p}_peak"] = _eval_ug_scores(se_loo, cap=None)
            if d_mrl == 256:
                res_ug[f"health_{tier}"] = health

    return res_ug


# ---------------------------------------------------------------------------
# 6. Minimalist Warm-Paper Editorial Chart (Matching bench_1k_p6g_leaderboard.png)
# ---------------------------------------------------------------------------


def make_phase7_editorial_chart(
    results_p7: dict,
    results_p6g: dict,
    results_1k_ref: dict,
    out_png: str | Path,
) -> Path:
    """Render minimalist warm-paper editorial 2x3 chart matching `bench_1k_p6g_leaderboard.png`."""
    BG = "#faf9f5"
    INK = "#161618"
    SUB = "#6e6c66"
    RULE = "#e5e3dc"
    GRID = "#eceae3"
    GRAY_LIGHT = "#cfcdc6"
    GRAY_MID = "#9e9b93"
    CHARCOAL = "#23252a"
    VERMILION = "#d94e2a"

    def _g(d: dict, *ks: str) -> float:
        cur: Any = d
        for k in ks:
            cur = cur[k]
        return float(cur["mean"] if isinstance(cur, dict) and "mean" in cur else cur)

    m_ref = results_1k_ref["models_1k"]
    m_6g = results_p6g["models_1k"]
    k_6g_peak = results_p6g["promoted_models"]["peak_key"]
    b_peak = results_p7["bench_p6"]["base"]["peak"]
    b_cap2 = results_p7["bench_p6"]["base"]["flagship_cap2"]
    n_peak = results_p7["bench_p6"]["nano"]["peak"]

    def _row(m: dict, label: str, color: str, bold: bool = False, val_color: str | None = None) -> dict:
        return {
            "label": label,
            "color": color,
            "bold": bold,
            "val_color": val_color or (color if bold else SUB),
            "cold": _g(m, "cold_unseen_artist", "ndcg@20"),
            "sticky": _g(m, "sticky_p3", "ndcg@20"),
            "ips": _g(m, "ips_cold", "ndcg@20"),
            "auc": _g(m, "cold_unseen_artist", "roc_auc"),
            "ap": _g(m, "cold_unseen_artist", "pr_auc"),
            "r6": _g(m, "zero_play_r6", "ndcg@20"),
        }

    rows = [
        _row(m_ref["deezer_radio"], "Deezer", GRAY_LIGHT),
        _row(m_ref["ytm_radio"], "YouTube Music", GRAY_LIGHT),
        _row(m_ref["tidal_v2"], "Tidal v2", GRAY_LIGHT),
        _row(m_ref["ease_r"], "EASE^R (40k CF)", GRAY_MID),
        _row(m_6g[k_6g_peak], "4-Teacher p6g", GRAY_MID),
        _row(n_peak, "encoder_v1 nano", CHARCOAL, bold=True, val_color=CHARCOAL),
        _row(b_cap2, "encoder_v1 base (cap=2)", CHARCOAL, bold=True, val_color=CHARCOAL),
        _row(b_peak, "encoder_v1 base", VERMILION, bold=True, val_color=VERMILION),
    ]

    W, H = 1600, 920
    FONT = "'Inter', 'DejaVu Sans', 'Liberation Sans', sans-serif"
    MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"

    def _xmax(k: str, lo: float, fl: float, step: float) -> float:
        mv = max(r[k] for r in rows)
        raw = max(fl, mv * 1.15)
        return round(math.ceil((raw - lo) / step) * step + lo, 3)

    def _ticks(lo: float, hi: float, step: float) -> list[float]:
        out, v = [], lo
        while v <= hi + 1e-6:
            out.append(round(v, 3))
            v += step
        return out

    c_hi = _xmax("cold", 0.0, 0.20, 0.05)
    s_hi = _xmax("sticky", 0.0, 0.20, 0.05)
    i_hi = _xmax("ips", 0.0, 0.12, 0.03)
    ap_hi = _xmax("ap", 0.0, 0.12, 0.04)
    r6_hi = _xmax("r6", 0.0, 0.35, 0.10)

    panels = [
        ("cold", "Cold Discovery (NDCG@20)", 0.0, c_hi, _ticks(0.0, c_hi, 0.05)),
        ("sticky", "Sticky >=3 Plays (NDCG@20)", 0.0, s_hi, _ticks(0.0, s_hi, 0.05)),
        ("ips", "IPS Debiased Cold (NDCG@20)", 0.0, i_hi, _ticks(0.0, i_hi, 0.03)),
        ("auc", "Cold ROC-AUC", 0.50, 0.92, [0.50, 0.65, 0.80, 0.90]),
        ("ap", "Cold PR-AUC", 0.0, ap_hi, _ticks(0.0, ap_hi, 0.04)),
        ("r6", "0-Play Tracks (Regime 6 NDCG@20)", 0.0, r6_hi, _ticks(0.0, r6_hi, 0.10)),
    ]

    b_sz = results_p7["onnx"]["base"]["int8"]["size_mb"]
    n_sz = results_p7["onnx"]["nano"]["int8"]["size_mb"]
    b_ms = results_p7["onnx"]["base"]["int8"]["bench_optimal_threads"]["chunk_15s_median_ms"]
    n_ms = results_p7["onnx"]["nano"]["int8"]["bench_optimal_threads"]["chunk_15s_median_ms"]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<text x="64" y="68" fill="{INK}" font-family="{FONT}" font-size="30" font-weight="700" letter-spacing="-0.5">EigenRhythm encoder_v1 (v1.2)</text>',
        (
            f'<text x="64" y="98" fill="{SUB}" font-family="{FONT}" font-size="14.5">'
            f'Single-pass ONNX INT8 (zero teachers, zero Demucs) · base {b_sz:.0f} MB ({b_ms:.0f} ms/15s) · '
            f'nano {n_sz:.0f} MB ({n_ms:.0f} ms/15s) · 1,000 held-out users</text>'
        ),
    ]

    pad_x = 64.0
    gap_x = 46.0
    gap_y = 54.0
    col_w = (W - 2 * pad_x - 2 * gap_x) / 3.0
    row_h = 335.0
    top_y = 148.0

    for idx, (mkey, title, x_lo, x_hi, ticks) in enumerate(panels):
        col = idx % 3
        row = idx // 3
        cx = pad_x + col * (col_w + gap_x)
        cy = top_y + row * (row_h + gap_y)

        # Minimalist editorial header + hairline rule (zero rounded SaaS cards!)
        svg.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" fill="{INK}" font-family="{FONT}" font-size="15.5" font-weight="700">{escape(title)}</text>'
        )
        svg.append(f'<line x1="{cx:.1f}" y1="{cy + 12:.1f}" x2="{cx + col_w:.1f}" y2="{cy + 12:.1f}" stroke="{RULE}" stroke-width="1"/>')

        lbl_w = 166.0
        px0 = cx + lbl_w
        px1 = cx + col_w - 58.0
        pw = px1 - px0
        py0 = cy + 28.0
        py1 = cy + row_h - 32.0
        ph = py1 - py0
        span = x_hi - x_lo

        for tv in ticks:
            if tv < x_lo - 1e-6 or tv > x_hi + 1e-6:
                continue
            tx = px0 + ((tv - x_lo) / span) * pw
            svg.append(f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" stroke="{GRID}" stroke-width="1"/>')
            svg.append(
                f'<text x="{tx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" fill="{SUB}" font-family="{MONO}" font-size="11">{tv:.2f}</text>'
            )

        slot = ph / len(rows)
        bh = min(21.0, slot * 0.64)
        for ri, r in enumerate(rows):
            val = float(r[mkey])
            by = py0 + ri * slot + (slot - bh) / 2.0
            bw = max(2.0, min((val - x_lo) / span, 1.0) * pw)
            my = by + bh / 2.0 + 4.0
            lcol = INK if r["bold"] else SUB
            lwt = "700" if r["bold"] else "400"
            vwt = "700" if r["bold"] else "400"

            svg.append(
                f'<text x="{px0 - 12:.1f}" y="{my:.1f}" text-anchor="end" fill="{lcol}" '
                f'font-family="{FONT}" font-size="12.2" font-weight="{lwt}">{escape(r["label"])}</text>'
            )
            # Zero background bar tracks — crisp editorial flat bars with subtle 2px radius
            svg.append(
                f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{r["color"]}"/>'
            )
            svg.append(
                f'<text x="{px0 + bw + 8:.1f}" y="{my:.1f}" fill="{r["val_color"]}" '
                f'font-family="{MONO}" font-size="11.5" font-weight="{vwt}">{val:.3f}</text>'
            )

    svg.append("</svg>")
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = out_p.with_suffix(".tmp.svg")
    tmp_svg.write_text("\n".join(svg), encoding="utf-8")
    try:
        subprocess.run(["rsvg-convert", "-w", "2400", "-o", str(out_p), str(tmp_svg)], check=True)
    finally:
        tmp_svg.unlink(missing_ok=True)
    return out_p


def run_phase7_local_eval(
    data_root: Path,
    repo_root: Path,
    *,
    threads: int = 16,
    seed: int = 7,
) -> dict:
    """Full Step 4 local CPU pipeline: ONNX INT8 export -> embed catalogs -> head-to-head eval -> chart."""
    torch.set_num_threads(threads)
    p7_dir = data_root / "phase7_v12"
    ckpt_dir = p7_dir / "checkpoints"
    onnx_dir = p7_dir / "onnx"
    bench_p6 = data_root / "bench_p6"
    bench_ug = data_root / "bench_underground_1k"

    base_ckpt = ckpt_dir / "base_v12_s2.pt"
    nano_ckpt = ckpt_dir / "nano_v12.pt"
    assert base_ckpt.exists() and nano_ckpt.exists(), f"Missing checkpoints in {ckpt_dir}"

    t0 = time.time()
    onnx_info = export_trained_v12_onnx_pair(base_ckpt, nano_ckpt, onnx_dir, threads_bench=threads)

    # Embed bench_p6 (10,247 tracks) with ONLY single-pass ONNX INT8 (base & nano)
    p6_keys = json.loads((bench_p6 / "embeddings_v2" / "keys.json").read_text())
    p6_chunks = [[str(bench_p6 / "chunks" / f"b{int(k.split(':')[1]):06d}_{s}.opus") for s in range(3)] for k in p6_keys]

    emb_stats: dict[str, Any] = {"bench_p6": {}, "bench_underground_1k": {}}
    p6_emb_paths: dict[str, Path] = {}
    for tier in ("nano", "base"):
        ep = p7_dir / f"emb_bench_p6_{tier}_int8.npz"
        emb_stats["bench_p6"][tier] = embed_catalog_onnx_int8(
            onnx_info[tier]["int8"]["path"], p6_keys, p6_chunks, ep, tier=tier
        )
        p6_emb_paths[tier] = ep

    # Embed bench_underground_1k (17,303 tracks, 100% unseen zero-shot!) with ONNX INT8 (base & nano)
    ug_keys = json.loads((bench_ug / "embeddings_v2" / "keys.json").read_text())
    ug_chunks_dir = bench_ug / "chunks"
    # Detect exact chunk filename pattern in bench_underground_1k/chunks/
    sample_ug = sorted(ug_chunks_dir.glob("*.opus"))[:3]
    ug_prefix = sample_ug[0].name[0] if sample_ug else "u"
    ug_chunks = [[str(ug_chunks_dir / f"{ug_prefix}{int(k.split(':')[1]):06d}_{s}.opus") for s in range(3)] for k in ug_keys]
    if not Path(ug_chunks[0][0]).exists():
        # Fallback: match exact prefix from disk
        by_tid: dict[int, list[str]] = {}
        for p in sorted(ug_chunks_dir.glob("*.opus")):
            stem = p.stem
            tid_s, _ = stem.rsplit("_", 1)
            tid_i = int("".join(ch for ch in tid_s if ch.isdigit()))
            by_tid.setdefault(tid_i, []).append(str(p))
        ug_chunks = [by_tid[int(k.split(":")[1])][:3] for k in ug_keys]

    ug_emb_paths: dict[str, Path] = {}
    for tier in ("nano", "base"):
        ep = p7_dir / f"emb_ug1k_{tier}_int8.npz"
        emb_stats["bench_underground_1k"][tier] = embed_catalog_onnx_int8(
            onnx_info[tier]["int8"]["path"], ug_keys, ug_chunks, ep, tier=tier
        )
        ug_emb_paths[tier] = ep

    # Also export & embed Stage-1 pure-audio base checkpoint (0% CF labels -> leak-free 5-fold 0-play artist audit!)
    base_s1_ckpt = ckpt_dir / "base_v12_s1.pt"
    p6_base_s1_emb: Path | None = None
    if base_s1_ckpt.exists():
        s1_model, _ = load_v12_checkpoint(base_s1_ckpt, tier="base")
        s1_info = export_and_benchmark_tier(
            "base_s1", onnx_dir, model=s1_model, warmup=1, runs=2, intra_threads=threads, include_fp16=False
        )
        p6_base_s1_emb = p7_dir / "emb_bench_p6_base_s1_int8.npz"
        embed_catalog_onnx_int8(s1_info["int8"]["path"], p6_keys, p6_chunks, p6_base_s1_emb, tier="base")

    # Head-to-head zero-leakage evaluation on bench_p6
    p6_res = {}
    for tier in ("nano", "base"):
        p6_res[tier] = evaluate_tier_on_bench_p6(
            tier,
            p6_emb_paths[tier],
            bench_p6,
            p7_dir / f"eval_cache_{tier}",
            stage1_audio_emb_npz=(p6_base_s1_emb if tier == "base" else None),
            seed=seed,
        )

    # 100% Zero-Shot evaluation on bench_underground_1k
    ug_res = evaluate_zero_shot_underground_1k(
        bench_ug, ug_emb_paths["base"], ug_emb_paths["nano"], seed=seed
    )

    colab_run = json.loads((p7_dir / "colab_p7_run.json").read_text()) if (p7_dir / "colab_p7_run.json").exists() else {}
    colab_sum = json.loads((ckpt_dir / "p7_colab_summary.json").read_text()) if (ckpt_dir / "p7_colab_summary.json").exists() else {}

    results = {
        "meta": {
            "arch_version": "v1.2",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "local_eval_wall_seconds": round(time.time() - t0, 1),
            "zero_teachers_at_inference": True,
            "zero_demucs_at_inference": True,
            "zero_leakage_verified": True,
        },
        "colab_run": colab_run,
        "colab_summary": colab_sum,
        "onnx": onnx_info,
        "catalog_embedding_stats": emb_stats,
        "bench_p6": p6_res,
        "bench_underground_1k_zeroshot": ug_res,
    }
    _atomic_write_json(p7_dir / "results_phase7_v1.json", results)

    # Generate minimalist warm-paper editorial comparison chart
    res_p6g = json.loads((bench_p6 / "results_p6g.json").read_text())
    res_1k_ref = json.loads((bench_p6 / "results_1k_p6.json").read_text())
    chart_p = make_phase7_editorial_chart(
        results, res_p6g, res_1k_ref, repo_root / "docs" / "charts" / "phase7_encoder_v1_benchmark.png"
    )
    results["chart_path"] = str(chart_p)
    _atomic_write_json(p7_dir / "results_phase7_v1.json", results)
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    data_root = Path("/home/q/Development/Projects/music-discovery/data")
    repo_root = Path(__file__).resolve().parents[3]
    res = run_phase7_local_eval(data_root, repo_root, threads=16, seed=7)
    b = res["bench_p6"]["base"]
    n = res["bench_p6"]["nano"]
    print(
        f"DONE Phase 7 Local Eval | base cap2={b['flagship_cap2']['cold_unseen_artist']['ndcg@20']['mean']:.4f} "
        f"peak={b['peak']['cold_unseen_artist']['ndcg@20']['mean']:.4f} | "
        f"nano cap2={n['flagship_cap2']['cold_unseen_artist']['ndcg@20']['mean']:.4f} "
        f"peak={n['peak']['cold_unseen_artist']['ndcg@20']['mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
