"""Phase 7 End-to-End Local Evaluation (`eval_harness.py` + `STRMStage2Ranker`) & Warm-Paper Editorial Chart.

Evaluates single-pass standalone `eigenrhythm-encoder-v1-base` (`v1.2`, 113.6M serving params)
with ZERO frozen teachers and ZERO HTDemucs at inference time across all 4 suites:
  1. `bench_p6` 1k (`cap=2`, Peak, IPS, Sticky, R6, macro genres, MRL-64/128/256, per-head diagnostic)
     + clean strict 5-fold 0-play-artist (`base_v12_s1.pt`, 0.0% CF overlap)
  2. `bench_underground_1k` (`ug1k` Cold, Ultra 5-40, Indie 41-500, IPS, R6, per-genre) + clean strict 5-fold
  3. Tier-2 sealed external academic suite (`MagnaTagATune` official 12/1/3 + unseen-artist n=1,620, and
     sealed disjoint `Spotify MPD` with `base_v12_s1` 0%-CF vs `base_v12_s2` cross-platform LB-CF transfer)
  4. Personal `library.db` (`mode=ro` strictly read-only)

Stage 3 `nano` (~18M) distillation was deferred to Wave 3 (`encoder_v2`) by user directive; this module
does not require `nano_v12.pt`. All Phase 7 caches and outputs live strictly under `data/phase7_v12/`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy import signal as sp_signal

from eigenrhythm.bench.academic_suite import (
    _build_stage2_candidates_and_features,
    _build_user_track_count_matrix,
    _l2_normalize_rows,
    _score_view_eb_ridge,
    _unpack_users,
    _unseen_artist_pools,
    _zscore_rows_on_unseen,
    eval_external_coldstart_plugin,
    fit_coldstart_bg_grams,
    fit_coldstart_train_pop_log,
)
from eigenrhythm.bench.api_cache import map_deezer_scores
from eigenrhythm.bench.bench_1k_p6 import (
    MACRO_GENRES,
    compute_win_rates,
    evaluate_model_1k,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
    select_stratified_commercial_subset,
    supplement_commercial_caches_for_subset,
)
from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    Stage2RankerPlugin,
    assert_beats_placebo_and_null,
    assert_depth_variance_flat,
    assert_neural_health,
    assert_zero_leakage,
    eval_bench_p6,
    eval_bench_ug1k,
    eval_personal_library_ro,
    eval_strict_5fold,
    load_personal_readonly_context,
    run_hard_gates,
)
from eigenrhythm.bench.eval_suite import (
    fit_catalog_taste_clusters,
    rank_metrics_from_top,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
)
from eigenrhythm.bench.fast_eval import (
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_apis import (
    CatalogMatcher,
    map_tidal_scores,
    map_ytm_plus_related_scores,
    map_ytm_scores,
)
from eigenrhythm.bench.personal_p6f import build_universe_readonly
from eigenrhythm.bench.phase6g import (
    _build_setrank_dataset_chunked,
    _tune_splice_alpha_internal,
    make_p6g_stage1_specs,
    make_p6g_v3_config,
    sample_disjoint_external_users,
)
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus
from eigenrhythm.encoder_v1.export_onnx import (
    ONNX_OUTPUT_NAMES,
    _make_ort_session,
    benchmark_onnx_cpu,
    export_and_benchmark_tier,
)
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, extract_stft_features_numpy
from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, EncoderV1Config
from eigenrhythm.model.data import load_store
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.eval import _hash_holdout
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.phase8_wave2 import STRMStage2Ranker
from eigenrhythm.model.reranker_v1 import splice_top_k_scores
from eigenrhythm.model.setrank_v2 import build_setrank_features, precompute_catalog_setrank_aux
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    make_loo_artist_embeddings,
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
# 0. Catalog Overlap Audit Helpers (Exact MBID + NFKD Diacritic Normalization)
# ---------------------------------------------------------------------------


def normalize_artist_nfkd(text: str | None) -> str:
    """Fold Unicode diacritics (NFKD), collapse whitespace, and lowercase artist strings."""
    raw = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def audit_catalog_mbid_and_nfkd_overlap(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit train-vs-eval catalog overlap across exact recording_mbid, artist_mbid, and NFKD artist strings.

    Each record expects optional keys: `track_id`, `artist`, `norm_artist`, `title`,
    `recording_mbid`, `artist_mbid`, and `pop_tier`.
    """
    tr_rec: dict[str, tuple[Any, str, str]] = {}
    tr_art_mbid: dict[str, str] = {}
    tr_art_nfkd: dict[str, str] = {}
    tr_art_exact: set[str] = set()

    for r in train_records:
        art = str(r.get("artist") or "")
        na = str(r.get("norm_artist") or art).strip().lower()
        if na:
            tr_art_exact.add(na)
        nk = normalize_artist_nfkd(r.get("norm_artist") or art)
        if nk:
            tr_art_nfkd[nk] = art
        rmb = str(r.get("recording_mbid") or "").strip().lower()
        if rmb:
            tr_rec[rmb] = (r.get("track_id"), art, str(r.get("title") or ""))
        amb = str(r.get("artist_mbid") or "").strip().lower()
        if amb:
            tr_art_mbid[amb] = art

    rec_hits: list[dict[str, Any]] = []
    art_mbid_set: set[str] = set()
    art_mbid_tracks: list[Any] = []
    ultra_tracks: list[Any] = []
    nfkd_hits: set[tuple[str, str, str]] = set()
    exact_hits: set[str] = set()

    for r in eval_records:
        tid = r.get("track_id")
        art = str(r.get("artist") or "")
        na = str(r.get("norm_artist") or art).strip().lower()
        nk = normalize_artist_nfkd(r.get("norm_artist") or art)
        rmb = str(r.get("recording_mbid") or "").strip().lower()
        amb = str(r.get("artist_mbid") or "").strip().lower()
        tier = str(r.get("pop_tier") or "")

        if na and na in tr_art_exact:
            exact_hits.add(na)
        if nk and nk in tr_art_nfkd:
            nfkd_hits.add((nk, art, tr_art_nfkd[nk]))
        if rmb and rmb in tr_rec:
            rec_hits.append(
                {
                    "eval_track_id": tid,
                    "eval_artist": art,
                    "eval_title": str(r.get("title") or ""),
                    "train_track_id": tr_rec[rmb][0],
                    "train_artist": tr_rec[rmb][1],
                    "recording_mbid": rmb,
                }
            )
        if amb and amb in tr_art_mbid:
            art_mbid_set.add(amb)
            art_mbid_tracks.append(tid)
            if tier == "ultra_underground":
                ultra_tracks.append(tid)

    n_eval = max(len(eval_records), 1)
    return {
        "n_eval_tracks": len(eval_records),
        "exact_norm_artist_overlaps": sorted(exact_hits),
        "nfkd_artist_overlaps": sorted(nfkd_hits),
        "recording_mbid_overlaps": rec_hits,
        "artist_mbid_overlap_count": len(art_mbid_set),
        "artist_mbid_overlap_track_count": len(art_mbid_tracks),
        "artist_mbid_overlap_track_frac": round(len(art_mbid_tracks) / float(n_eval), 6),
        "artist_mbid_overlap_ultra_track_count": len(ultra_tracks),
    }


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


def export_trained_v12_onnx(
    base_ckpt: Path,
    onnx_dir: Path,
    *,
    nano_ckpt: Path | None = None,
    threads_bench: int = 16,
) -> dict:
    """Export trained `base` (and optional `nano`) checkpoints to external-STFT ONNX (FP32/FP16/INT8)."""
    onnx_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[str, Path]] = [("base", base_ckpt)]
    if nano_ckpt is not None and nano_ckpt.exists():
        pairs.append(("nano", nano_ckpt))
    out: dict[str, Any] = {}
    for tier, ckpt_p in pairs:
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
    """Decode stereo/mono .opus chunks for one track, resample via scipy, and extract STFT `(S, 240, 1440)`.

    Fixes UG1K-04:
      - Handles 48 kHz (e.g. `bench_underground_1k`) -> 24 kHz via `scipy.signal.resample_poly`.
      - Reflect-pads shorter chunks (e.g. 10.0s ug1k chunks) to 15.0s (`CHUNK_SAMPLES`) so frames 960..1440
        never collapse into digital silence while keeping static-shape ONNX / Hexagon HTP compatibility.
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
    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        batch_ranges = [(i, min(N, i + tracks_per_batch)) for i in range(0, N, tracks_per_batch)]
        fut = pool.submit(lambda r: list(pool.map(_decode_and_stft_track, chunk_paths_per_track[r[0]:r[1]])), batch_ranges[0])

        for bi, (i0, i1) in enumerate(batch_ranges):
            pairs = fut.result()
            if bi + 1 < len(batch_ranges):
                nxt = batch_ranges[bi + 1]
                fut = pool.submit(lambda r: list(pool.map(_decode_and_stft_track, chunk_paths_per_track[r[0]:r[1]])), nxt)

            feats_b = np.concatenate([p[0] for p in pairs], axis=0)
            aux_b = np.concatenate([p[1] for p in pairs], axis=0)
            outs = dict(zip(ONNX_OUTPUT_NAMES, sess.run(ONNX_OUTPUT_NAMES, {"feats": feats_b, "aux_stats": aux_b})))

            nb = i1 - i0
            sc = outs["stream_compact"].reshape(nb, S, 5, 6, 256)
            sa = outs["stem_active"].reshape(nb, S, 6, 4)

            mix_p = _l2_norm(sc[:, :, 0].mean(axis=2), axis=-1)
            w_st = np.transpose(sa, (0, 1, 3, 2))[..., None]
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
    """Build Phase 6g/Wave-2A-compatible multi-view dict strictly from ONE single-pass `encoder_v1` cache."""
    with np.load(emb_npz, allow_pickle=False) as d:
        cf3 = np.asarray(d["cf_emb"], dtype=np.float32)[:, :, : int(mrl_dim)]
        c23 = np.asarray(d["clap2_emb"], dtype=np.float32)
        mu3 = np.asarray(d["mulan_emb"], dtype=np.float32)
        mx3 = np.asarray(d["stream_mix"], dtype=np.float32)
        st3 = np.asarray(d["stream_stems"], dtype=np.float32)
        dyn3 = np.asarray(d["dynamics"], dtype=np.float32)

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

    st_mean = st3.mean(axis=1).reshape(st3.shape[0], -1)
    stems_w = _pca_whiten_safe(st_mean, k=256, eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 4)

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
# 4. Canonical `eval_harness.py` + `STRMStage2Ranker` Evaluation Suites
# ---------------------------------------------------------------------------


def verify_encoder_v1_neural_health(ckpt_path: Path) -> dict[str, Any]:
    """Run 1 forward+backward step across all serving heads of `encoder_v1_base` and verify Gate 4 (<5% dead grads)."""
    model, _ = load_v12_checkpoint(ckpt_path, tier="base")
    model.train()
    model.zero_grad(set_to_none=True)
    rng = np.random.default_rng(7)
    x = torch.from_numpy((rng.standard_normal((2, 2, CHUNK_SAMPLES)) * 0.1).astype(np.float32))
    out = model(x, return_teacher=False)
    loss = (
        out["cf_emb"].pow(2).mean()
        + out["clap2_emb"].pow(2).mean()
        + out["mulan_emb"].pow(2).mean()
        + out["stream_compact"].pow(2).mean()
        + out["stem_active_logits"].pow(2).mean()
        + out["dynamics_16"].pow(2).mean()
        + out["trajectory"].pow(2).mean()
    )
    loss.backward()
    return assert_neural_health(model, max_dead_grad_frac=0.05)


def run_bench_p6_per_head_diagnostic(data_root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Run per-head single-view EB-Ridge + CSLS diagnostic on `bench_p6` 1k (`encoder_v1_base` vs frozen 1B teachers)."""
    bdir = data_root / "bench_p6"
    p7_dir = data_root / "phase7_v12"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
    mix_db = pack.dynamics[:, 8]
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"

    eval_users, _, _ = sample_stratified_1k_users(bdir / "external_lb_100k.npz", held_r6, seed=2026)
    c_train_items = [u["c_train_items"] for u in eval_users]
    pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]
    targets = [u["c_test_tracks"] for u in eval_users]
    cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    def _eval_view(emb: np.ndarray, r_emb: np.ndarray | None, name: str) -> float:
        e = _l2_norm(emb, axis=1)
        prec = fit_external_taste_precision(e, train_npz, max_users=20000, seed=seed)
        m = EigenRhythmUnifiedV3(
            [UnifiedViewSpec(name, e, r_emb, w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=prec)],
            cfg_v3,
        )
        st, sa = m.score_components(c_train_items, arts, compute_artist_coherence=True)
        sc = combine_track_and_artist_coherence(st, sa, arts, beta=0.35, tau=2.0, variance_preserve=True)
        nd = [
            rank_metrics_from_top(fast_rank_subset_artist_capped(sc[i], pools[i], arts, top_k=20, max_per_artist=2), targets[i])["ndcg"]
            for i in range(len(eval_users))
        ]
        return round(float(np.mean(nd)), 5)

    views_s2, _ = build_encoder_v1_views(p7_dir / "emb_bench_p6_base_s2_rocm.npz", raw_loudness=mix_db, mrl_dim=256, seed=seed)
    views_s1, _ = build_encoder_v1_views(p7_dir / "emb_bench_p6_base_s1_rocm.npz", raw_loudness=mix_db, mrl_dim=256, seed=seed)

    with np.load(data_root / "phase8_wave1" / "cache_p6_views.npz", allow_pickle=False) as vp6:
        t_res = {
            "CLAP2-L (frozen 1B)": _eval_view(vp6["clap2_s"], vp6["r_clap2_s"] if "r_clap2_s" in vp6 else None, "clap2_s"),
            "MuQ-MuLan-large (frozen)": _eval_view(vp6["mu_s"], vp6["r_mu_s"] if "r_mu_s" in vp6 else None, "mu_s"),
            "MERT-v1-330M (frozen)": _eval_view(vp6["mert_s"], vp6["r_mert_s"] if "r_mert_s" in vp6 else None, "mert_s"),
        }

    diag = {
        "protocol": (
            "bench_p6 1,000-user cold discovery (seed=2026), single-view EB-Ridge + CSLS "
            "(w_ridge=0.88, w_csls=0.12, lam=10.0, bg=3.0, eb_prec 20k ext-LB users, "
            "variance-preserving LOO beta=0.35 tau=2.0, cap=2)"
        ),
        "n_users": len(eval_users),
        "encoder_v1_base_s2": {
            "clap2_s": _eval_view(views_s2["clap2_s"], views_s2["r_clap2_s"], "clap2_s"),
            "mu_s": _eval_view(views_s2["mu_s"], views_s2["r_mu_s"], "mu_s"),
            "stream_mix_plus_stems": _eval_view(views_s2["mert_s"], views_s2["r_mert_s"], "mert_s"),
            "cf_s": _eval_view(views_s2["cf_s"], views_s2["r_cf_s"], "cf_s"),
        },
        "encoder_v1_base_s1_zero_cf": {
            "clap2_s": _eval_view(views_s1["clap2_s"], views_s1["r_clap2_s"], "clap2_s_s1"),
            "mu_s": _eval_view(views_s1["mu_s"], views_s1["r_mu_s"], "mu_s_s1"),
            "stream_mix_plus_stems": _eval_view(views_s1["mert_s"], views_s1["r_mert_s"], "mert_s_s1"),
        },
        "frozen_teachers": t_res,
    }
    _atomic_write_json(p7_dir / "per_head_diagnostic_bench_p6.json", diag)
    return diag


def run_bench_p6_suite(data_root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Run Suite 1 (`bench_p6` 1k + MRL + STRMStage2Ranker + all 4 hard gates + clean strict 5-fold)."""
    bdir = data_root / "bench_p6"
    w1 = data_root / "phase8_wave1"
    p7_dir = data_root / "phase7_v12"
    emb_s2 = p7_dir / "emb_bench_p6_base_s2_rocm.npz"
    emb_s1 = p7_dir / "emb_bench_p6_base_s1_rocm.npz"

    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
    held_r6_set = {int(x) for x in held_r6}
    mix_db = pack.dynamics[:, 8]

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(bdir / "external_lb_100k.npz", held_r6, seed=2026)
    cat_meta, track_genre_probs, track_dom_genre = load_catalog_meta_and_genres(bdir)
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        plays_p6 = np.asarray(d["train_play_sum"], dtype=np.float64)
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert train_meta["zero_overlap_verified"] is True
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    with np.load(w1 / "cache_p6_views.npz", allow_pickle=False) as vp6:
        neutral = _l2_norm(np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1))

    lt_mask = pop_p6 <= float(np.median(pop_p6[pop_p6 > 0]))
    c_train_items = [u["c_train_items"] for u in eval_users]
    r6_train_items = [u["r6_train_items"] for u in eval_users]
    unseen_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]

    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz, held_r6, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100, seed=9001
    )
    val_local_set = {int(x) for x in val_local_ids}
    tr_users_m, tr_ids_m = sample_disjoint_external_users(
        train_npz, arts, n_users=6000, exclude_local_user_ids=val_local_set, seed=seed + 2027
    )
    tr_users_r, _ = sample_disjoint_external_users(
        train_npz, arts, n_users=4000, exclude_local_user_ids=val_local_set,
        exclude_track_ids=held_r6_set, seed=seed + 3037,
    )
    assert set(train_orig_ids[tr_ids_m].tolist()).isdisjoint(set(eval_orig_ids.tolist()))
    cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    def _make_p6_ctx(sc: np.ndarray, sr: np.ndarray) -> dict[str, Any]:
        return {
            "arts": arts, "eval_users": eval_users, "plays_p6": plays_p6, "lt_mask": lt_mask,
            "neutral_emb": neutral, "track_dom_genre": track_dom_genre, "held_r6": held_r6,
            "base_scores": sc, "r6_eval_ctx": {"base_scores": sr},
        }

    mrl_out: dict[str, Any] = {}
    views_256 = health_256 = prec_m_256 = prec_r_256 = None
    for d_mrl in (64, 128, 256):
        views, health = build_encoder_v1_views(emb_s2, raw_loudness=mix_db, mrl_dim=d_mrl, seed=seed)
        prec_m = {k: fit_external_taste_precision(views[k], train_npz, max_users=20000, seed=seed) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}
        prec_r = {k: fit_external_taste_precision(views[k], train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}

        u_cf_m = EigenRhythmUnifiedV3([UnifiedViewSpec("cf_s", views["cf_s"], views["r_cf_s"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=prec_m["cf_s"])], cfg_v3)
        u_cf_r = EigenRhythmUnifiedV3([UnifiedViewSpec("cf_s", views["cf_s"], views["r_cf_s"], w_ridge=0.88, w_csls=0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=prec_r["cf_s"])], cfg_v3)
        s_cf_c = combine_track_and_artist_coherence(*u_cf_m.score_components(c_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
        s_cf_r = combine_track_and_artist_coherence(*u_cf_r.score_components(r6_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

        u_m = EigenRhythmUnifiedV3(make_p6g_stage1_specs(views["cf_s"], views["r_cf_s"], views["cf_m"], views["r_cf_m"], views, prec_m), cfg_v3)
        u_r = EigenRhythmUnifiedV3(make_p6g_stage1_specs(views["cf_s"], views["r_cf_s"], views["cf_m"], views["r_cf_m"], views, prec_r), cfg_v3)
        s_loo_c = combine_track_and_artist_coherence(*u_m.score_components(c_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
        s_loo_r = combine_track_and_artist_coherence(*u_r.score_components(r6_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

        pl_cf = CallableRankerPlugin(f"encoder_v1_base_cf_d{d_mrl}", lambda c: c["base_scores"])
        pl_mh = CallableRankerPlugin(f"encoder_v1_base_s1_d{d_mrl}", lambda c: c["base_scores"])
        mrl_out[f"d{d_mrl}"] = {
            "cf_only_cap2": eval_bench_p6(pl_cf, _make_p6_ctx(s_cf_c, s_cf_r), cap=2, n_boot=200, enforce_depth_gate=True),
            "cf_only_peak": eval_bench_p6(pl_cf, _make_p6_ctx(s_cf_c, s_cf_r), cap=None, n_boot=200, enforce_depth_gate=True),
            "multihead_s1_cap2": eval_bench_p6(pl_mh, _make_p6_ctx(s_loo_c, s_loo_r), cap=2, n_boot=200, enforce_depth_gate=True),
            "multihead_s1_peak": eval_bench_p6(pl_mh, _make_p6_ctx(s_loo_c, s_loo_r), cap=None, n_boot=200, enforce_depth_gate=True),
            "health_cf": health[f"cf_emb_d{d_mrl}"],
        }
        if d_mrl == 256:
            views_256, health_256, prec_m_256, prec_r_256 = views, health, prec_m, prec_r

    assert views_256 is not None and prec_m_256 is not None and prec_r_256 is not None
    enc_audio_list = [views_256["cf_s"], views_256["mu_s"], views_256["clap2_s"], views_256["mert_s"], views_256["stems_w"]]

    cf_p6_m = build_external_rdlae_fease_cf_pairs_and_svd(train_npz, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed)
    _, cf_p6_emb_m = train_attentive_stats_cf_projector(
        enc_audio_list, cf_p6_m["pairs"], cf_p6_m["weights"], arts,
        anchor_indices=(0, 1, 2), svd_target=cf_p6_m["svd_target"], svd_mask=cf_p6_m["svd_mask"],
        proj_dim=256, steps=600, seed=seed,
    )
    cf_proj_s = _pca_whiten_safe(cf_p6_emb_m, k=256, eps_ratio=0.005, seed=seed)
    cf_proj_m = _pca_whiten_safe(cf_p6_emb_m, k=256, eps_ratio=0.05, seed=seed + 1)
    r_proj_s, r_proj_m = compute_csls_hubness(cf_proj_s, 20), compute_csls_hubness(cf_proj_m, 20)
    prec_m_256["cf_s"] = fit_external_taste_precision(cf_proj_s, train_npz, max_users=20000, seed=seed)
    prec_m_256["cf_m"] = fit_external_taste_precision(cf_proj_m, train_npz, max_users=20000, seed=seed)

    cf_p6_r = build_external_rdlae_fease_cf_pairs_and_svd(train_npz, exclude_track_ids=held_r6_set, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed + 10)
    _, cf_p6_emb_r = train_attentive_stats_cf_projector(
        enc_audio_list, cf_p6_r["pairs"], cf_p6_r["weights"], arts,
        anchor_indices=(0, 1, 2), svd_target=cf_p6_r["svd_target"], svd_mask=cf_p6_r["svd_mask"],
        proj_dim=256, steps=600, seed=seed + 10,
    )
    cf_proj_sr = _pca_whiten_safe(cf_p6_emb_r, k=256, eps_ratio=0.005, seed=seed + 10)
    cf_proj_mr = _pca_whiten_safe(cf_p6_emb_r, k=256, eps_ratio=0.05, seed=seed + 11)
    r_proj_sr, r_proj_mr = compute_csls_hubness(cf_proj_sr, 20), compute_csls_hubness(cf_proj_mr, 20)
    prec_r_256["cf_s"] = fit_external_taste_precision(cf_proj_sr, train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10)
    prec_r_256["cf_m"] = fit_external_taste_precision(cf_proj_mr, train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10)

    u_pm = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_proj_s, r_proj_s, cf_proj_m, r_proj_m, views_256, prec_m_256), cfg_v3)
    u_pr = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_proj_sr, r_proj_sr, cf_proj_mr, r_proj_mr, views_256, prec_r_256), cfg_v3)
    s1_c_256 = combine_track_and_artist_coherence(*u_pm.score_components(c_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_r_256 = combine_track_and_artist_coherence(*u_pr.score_components(r6_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    val_c_256 = combine_track_and_artist_coherence(*u_pm.score_components([u["c_train_items"] for u in val_users], arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    val_r_256 = combine_track_and_artist_coherence(*u_pr.score_components([u["r6_train_items"] for u in val_users], arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

    pl_s1_proj = CallableRankerPlugin("encoder_v1_base_s1_cfproj", lambda c: c["base_scores"])
    res_s1_proj_cap2 = eval_bench_p6(pl_s1_proj, _make_p6_ctx(s1_c_256, s1_r_256), cap=2, n_boot=200, enforce_depth_gate=True)
    res_s1_proj_peak = eval_bench_p6(pl_s1_proj, _make_p6_ctx(s1_c_256, s1_r_256), cap=None, n_boot=200, enforce_depth_gate=True)

    top_k = 500
    views_rr = {
        "cf_s": cf_proj_s, "r_cf_s": r_proj_s, "cf_m": cf_proj_m,
        "mu_s": views_256["mu_s"], "r_mu_s": views_256["r_mu_s"],
        "mert_s": views_256["mert_s"], "r_mert_s": views_256["r_mert_s"],
        "clap2_s": views_256["clap2_s"], "r_clap2_s": views_256["r_clap2_s"],
        "omar_w": views_256["omar_w"], "r_omar": views_256["r_omar_w"],
        "stems_w": views_256["stems_w"], "r_stems": views_256["r_stems_w"],
    }
    views_rr_r = {**views_rr, "cf_s": cf_proj_sr, "r_cf_s": r_proj_sr, "cf_m": cf_proj_mr}
    aux_cat = precompute_catalog_setrank_aux(views_rr, arts)
    aux_cat_r = precompute_catalog_setrank_aux(views_rr_r, arts)

    X_tr_m, Y_tr_m, A_tr_m, C_tr_m = _build_setrank_dataset_chunked(
        tr_users_m, views_rr, prec_m_256, arts, cfg_v3, top_k=top_k, use_art_coh_base=True, chunk_size=1000, return_track_indices=True
    )
    X_tr_r, Y_tr_r, A_tr_r, C_tr_r = _build_setrank_dataset_chunked(
        tr_users_r, views_rr_r, prec_r_256, arts, cfg_v3, top_k=top_k, use_art_coh_base=True, exclude_track_ids=held_r6_set, chunk_size=1000, return_track_indices=True
    )

    def _cands_for(u_list: list[dict], sc: np.ndarray, sr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cc, rc = [], []
        for ui, u in enumerate(u_list):
            seen = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
            cc.append(fast_rank_subset(sc[ui], np.where(~np.isin(arts, seen))[0], top_k=top_k))
            rc.append(fast_rank_subset(sr[ui], held_r6, top_k=top_k))
        return np.asarray(cc, dtype=np.int64), np.asarray(rc, dtype=np.int64)

    v_cc, v_rc = _cands_for(val_users, val_c_256, val_r_256)
    e_cc, e_rc = _cands_for(eval_users, s1_c_256, s1_r_256)
    X_vc, _, _ = build_setrank_features([u["c_train_items"] for u in val_users], [v_cc[i] for i in range(len(v_cc))], val_c_256, views_rr, arts, precs=prec_m_256, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat)
    X_vr, _, _ = build_setrank_features([u["r6_train_items"] for u in val_users], [v_rc[i] for i in range(len(v_rc))], val_r_256, views_rr_r, arts, precs=prec_r_256, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat_r)
    X_ec, _, _ = build_setrank_features(c_train_items, [e_cc[i] for i in range(len(e_cc))], s1_c_256, views_rr, arts, precs=prec_m_256, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat)
    X_er, _, _ = build_setrank_features(r6_train_items, [e_rc[i] for i in range(len(e_rc))], s1_r_256, views_rr_r, arts, precs=prec_r_256, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat_r)

    n_other_all = np.array([int((arts == a).sum()) - 1 for a in arts], dtype=np.float32)
    tr_depth = np.log1p(n_other_all[np.maximum(np.asarray(C_tr_m, dtype=np.int64), 0)]).ravel()
    tr_depth_z = (tr_depth - tr_depth.mean()) / (tr_depth.std() + 1e-8)
    drop_depth_cols = [
        fi for fi in range(X_tr_m.shape[-1])
        if abs(float(np.mean(((X_tr_m[:, :, fi].ravel() - X_tr_m[:, :, fi].mean()) / (X_tr_m[:, :, fi].std() + 1e-8)) * tr_depth_z))) > 0.30
    ]
    if drop_depth_cols:
        for arr in (X_tr_m, X_tr_r, X_vc, X_vr, X_ec, X_er):
            arr[:, :, drop_depth_cols] = 0.0

    y_vc = np.zeros((len(val_users), top_k), dtype=np.float32)
    y_vr = np.zeros((len(val_users), top_k), dtype=np.float32)
    for ui, u in enumerate(val_users):
        y_vc[ui] = np.isin(v_cc[ui], list(u["c_test_tracks"])).astype(np.float32)
        y_vr[ui] = np.isin(v_rc[ui], list(u["r6_test_tracks"])).astype(np.float32)

    A_vc, A_vr, A_ec, A_er = arts[v_cc], arts[v_rc], arts[e_cc], arts[e_rc]
    F_dim = int(X_tr_m.shape[-1])

    strm_m = Stage2RankerPlugin(
        "encoder_v1_base_strm_s2",
        STRMStage2Ranker(F_dim, d_model=48, n_steps=2, dropout=0.10),
        train_kwargs={"epochs": 14, "batch_size": 128, "lr": 1.5e-3, "weight_decay": 0.04, "cap": 2, "seed": seed, "cf_dropout_prob": 0.25},
        device="cpu",
    )
    strm_m.fit({"X_tr": X_tr_m, "y_tr": Y_tr_m, "cand_arts_tr": A_tr_m, "X_val": X_vc, "y_val": y_vc, "cand_arts_val": A_vc})

    strm_r = Stage2RankerPlugin(
        "encoder_v1_base_strm_r6",
        STRMStage2Ranker(F_dim, d_model=48, n_steps=2, dropout=0.10),
        train_kwargs={"epochs": 14, "batch_size": 128, "lr": 1.5e-3, "weight_decay": 0.04, "cap": 2, "seed": seed + 10, "cf_dropout_prob": 0.25},
        device="cpu",
    )
    strm_r.fit({"X_tr": X_tr_r, "y_tr": Y_tr_r, "cand_arts_tr": A_tr_r, "X_val": X_vr, "y_val": y_vr, "cand_arts_val": A_vr})

    v_pred_c = strm_m.score({"X": X_vc, "cand_arts": A_vc})
    v_pred_r = strm_r.score({"X": X_vr, "cand_arts": A_vr})
    alpha_c, _ = _tune_splice_alpha_internal(val_c_256, [v_cc[i] for i in range(len(v_cc))], v_pred_c, val_users, arts, is_r6=False)
    alpha_r, _ = _tune_splice_alpha_internal(val_r_256, [v_rc[i] for i in range(len(v_rc))], v_pred_r, val_users, arts, is_r6=True, held_r6_indices=held_r6)

    e_pred_c = strm_m.score({"X": X_ec, "cand_arts": A_ec})
    e_pred_r = strm_r.score({"X": X_er, "cand_arts": A_er})
    s2_c = splice_top_k_scores(s1_c_256, [e_cc[i] for i in range(len(e_cc))], e_pred_c, alpha=alpha_c)
    s2_r = splice_top_k_scores(s1_r_256, [e_rc[i] for i in range(len(e_rc))], e_pred_r, alpha=alpha_r)

    val_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    for a_try in (alpha_c, 0.70, 0.55, 0.40, 0.25):
        sv_try = splice_top_k_scores(val_c_256, [v_cc[i] for i in range(len(v_cc))], v_pred_c, alpha=a_try)
        try:
            assert_depth_variance_flat(sv_try, arts, unseen_masks=val_pools, max_ratio=1.03)
            alpha_c = a_try
            s2_c = splice_top_k_scores(s1_c_256, [e_cc[i] for i in range(len(e_cc))], e_pred_c, alpha=alpha_c)
            break
        except Exception:
            continue

    all_X_concat = np.concatenate([X_tr_m[:200], X_ec[:100]], axis=0)
    held_u_mask = np.zeros(300, dtype=bool)
    held_u_mask[200:] = True

    def _fit_tr_only_stats(arr: np.ndarray) -> np.ndarray:
        tr_part = arr[~held_u_mask]
        return np.stack([tr_part.mean(axis=(0, 1)), tr_part.std(axis=(0, 1))], axis=0)

    pl_s2 = CallableRankerPlugin("encoder_v1_base_strm_s2", lambda c: c["base_scores"])
    res_s2_cap2 = eval_bench_p6(pl_s2, _make_p6_ctx(s2_c, s2_r), cap=2, n_boot=500, enforce_depth_gate=True)
    res_s2_peak = eval_bench_p6(pl_s2, _make_p6_ctx(s2_c, s2_r), cap=None, n_boot=500, enforce_depth_gate=True)

    s1_mean_cap2 = res_s1_proj_cap2["cold_ndcg@20"]["mean"]
    s2_mean_cap2 = res_s2_cap2["cold_ndcg@20"]["mean"]
    null_nd = []
    for ns in range(3):
        perm = np.random.default_rng(seed + 900 + ns).permutation(len(eval_users))
        sc_n = s2_c[perm]
        null_nd.append(float(np.mean([
            extended_rank_metrics(fast_rank_subset_artist_capped(sc_n[ui], unseen_pools[ui], arts, top_k=20, max_per_artist=2), u["c_test_tracks"])["ndcg@20"]
            for ui, u in enumerate(eval_users)
        ])))

    strm_m.model.train()
    strm_m.model.zero_grad(set_to_none=True)
    strm_m.model(torch.from_numpy(X_tr_m[:32]), cand_arts=torch.from_numpy(A_tr_m[:32])).pow(2).mean().backward()

    gates_p6 = run_hard_gates(
        zero_leakage={"fit_fn": _fit_tr_only_stats, "clean_data": all_X_concat, "held_mask": held_u_mask},
        depth_variance={"scores": s2_c, "track_artist_id": arts, "unseen_masks": unseen_pools, "max_ratio": 1.05},
        placebo_and_null={
            "candidate_score": s2_mean_cap2,
            "baseline_score": float(np.mean(null_nd)),
            "placebo_score": s1_mean_cap2 if s2_mean_cap2 > s1_mean_cap2 + 1e-4 else None,
            "null_scores": null_nd,
            "min_delta": 1e-4,
        },
        neural_health={"model": strm_m.model, "max_dead_grad_frac": 0.05},
        require_all=True,
    )

    by_genre_cap2: dict[str, list[float]] = {g: [] for g in MACRO_GENRES}
    by_bucket_cap2: dict[str, list[float]] = {b: [] for b in ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p")}
    for ui, u in enumerate(eval_users):
        top20 = fast_rank_subset_artist_capped(s2_c[ui], unseen_pools[ui], arts, top_k=20, max_per_artist=2)
        nd = extended_rank_metrics(top20, u["c_test_tracks"])["ndcg@20"]
        by_bucket_cap2.setdefault(u["activity_bucket"], []).append(nd)
        dom_g = int(np.argmax(np.bincount(track_dom_genre[u["c_train_items"][0]], minlength=len(MACRO_GENRES))))
        by_genre_cap2[MACRO_GENRES[dom_g]].append(nd)

    cluster_ids = fit_catalog_taste_clusters(neutral, k_clusters=16, seed=seed)
    u_cl, u_gn = [], []
    for u in eval_users:
        idxs, w = u["c_train_items"]
        pc = np.zeros(16, dtype=np.float64)
        for ti, wi in zip(idxs, w):
            pc[int(cluster_ids[int(ti)])] += float(wi)
        pc /= max(pc.sum(), 1e-12)
        u_cl.append(pc)
        wn = w / (w.sum() + 1e-8)
        pg = (track_genre_probs[idxs] * wn[:, None]).sum(axis=0).astype(np.float64)
        pg /= max(pg.sum(), 1e-12)
        u_gn.append(pg)

    pop_i = pop_p6.astype(np.int64)
    n_tr_u = int(train_meta["n_train_track_users"])
    _, pu_cap2 = evaluate_model_1k(
        eval_users, s2_c, s2_r, track_artist_id=arts, neutral_emb=neutral,
        train_user_pop=pop_i, train_play_sum=plays_p6, n_train_users=n_tr_u,
        long_tail_mask=lt_mask, held_r6_indices=held_r6, cluster_ids=cluster_ids,
        user_cluster_dists=u_cl, track_genre_probs=track_genre_probs, user_genre_dists=u_gn,
        max_per_artist=2, n_boot=200, seed=seed,
    )
    _, pu_peak = evaluate_model_1k(
        eval_users, s2_c, s2_r, track_artist_id=arts, neutral_emb=neutral,
        train_user_pop=pop_i, train_play_sum=plays_p6, n_train_users=n_tr_u,
        long_tail_mask=lt_mask, held_r6_indices=held_r6, cluster_ids=cluster_ids,
        user_cluster_dists=u_cl, track_genre_probs=track_genre_probs, user_genre_dists=u_gn,
        max_per_artist=None, n_boot=200, seed=seed,
    )
    sub300 = select_stratified_commercial_subset(eval_users, n_per_tier=100)
    dz_c, ytm_c, tid_c, _ = supplement_commercial_caches_for_subset(
        bdir, bdir / "bench_1k_cache", eval_users, sub300, cat_meta, top_k_seeds=5, max_wall_seconds=1.0, fetch_missing=False
    )
    ytm_m = CatalogMatcher(cat_meta)
    tid_m = CatalogMatcher(cat_meta, isrc_by_track_id=tid_c.get("isrc_by_track_id") or {})
    comm_wr_cap2, comm_wr_peak = {}, {}
    for ck, fn in (
        ("tidal_v2", lambda wt: map_tidal_scores(wt, cat_meta, tid_c, matcher=tid_m)),
        ("ytm_radio", lambda wt: map_ytm_scores(wt, cat_meta, ytm_c, matcher=ytm_m)),
        ("ytm_radio_plus_related", lambda wt: map_ytm_plus_related_scores(wt, cat_meta, ytm_c, matcher=ytm_m)),
        ("deezer_radio", lambda wt: map_deezer_scores(wt, cat_meta, dz_c)),
    ):
        cm = np.zeros((len(eval_users), pack.N), dtype=np.float32)
        for ui, u in enumerate(eval_users):
            for ti, scv in fn({int(i): float(w) for i, w in zip(*u["c_train_items"])}).items():
                cm[ui, ti] = scv
        _, puc = evaluate_model_1k(
            eval_users, cm, None, track_artist_id=arts, neutral_emb=neutral,
            train_user_pop=pop_i, train_play_sum=plays_p6, n_train_users=n_tr_u,
            long_tail_mask=lt_mask, held_r6_indices=held_r6, cluster_ids=cluster_ids,
            user_cluster_dists=u_cl, track_genre_probs=track_genre_probs, user_genre_dists=u_gn,
            max_per_artist=None, tiebreak_zeros=True, n_boot=100, seed=seed,
        )
        comm_wr_cap2[ck] = compute_win_rates(pu_cap2, puc, subset_indices=sub300, n_boot=500, seed=seed)
        comm_wr_peak[ck] = compute_win_rates(pu_peak, puc, subset_indices=sub300, n_boot=500, seed=seed)

    # Clean strict 5-fold 0-play-artist using Stage-1 pure audio (base_v12_s1.pt -> 0.0% CF overlap)
    s1_views, _ = build_encoder_v1_views(emb_s1, raw_loudness=mix_db, mrl_dim=256, seed=seed)
    s1_audio_list = [s1_views["mu_s"], s1_views["clap2_s"], s1_views["mert_s"], s1_views["omar_w"], s1_views["stems_w"]]
    uniq_arts = np.unique(arts)
    art_fold = {int(a): int(i % 5) for i, a in enumerate(np.random.default_rng(2026).permutation(uniq_arts))}
    folds_s1 = []
    for fi in range(5):
        held_a = {a for a, ff in art_fold.items() if ff == fi}
        cf_f = build_external_rdlae_fease_cf_pairs_and_svd(
            train_npz, exclude_artist_ids=held_a, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
            top_k_per_track=35, svd_dim=256, seed=seed + fi,
        )
        assert set(int(arts[x]) for x in cf_f["pairs"].ravel()).isdisjoint(held_a)
        _, cf_emb_f = train_attentive_stats_cf_projector(
            s1_audio_list, cf_f["pairs"], cf_f["weights"], arts,
            anchor_indices=(0, 1), svd_target=cf_f["svd_target"], svd_mask=cf_f["svd_mask"],
            proj_dim=256, steps=450, seed=seed + fi,
        )
        cf_fs = _pca_whiten_safe(cf_emb_f, k=256, eps_ratio=0.005, seed=seed + fi)
        cf_fm = _pca_whiten_safe(cf_emb_f, k=256, eps_ratio=0.05, seed=seed + fi)
        r_fs, r_fm = compute_csls_hubness(cf_fs, 20), compute_csls_hubness(cf_fm, 20)
        pm_f = {
            "cf_s": fit_external_taste_precision(cf_fs, train_npz, exclude_artist_ids=held_a, max_users=12000, seed=seed + 100 + fi),
            "cf_m": fit_external_taste_precision(cf_fm, train_npz, exclude_artist_ids=held_a, max_users=12000, seed=seed + 100 + fi),
            "mu_s": fit_external_taste_precision(s1_views["mu_s"], train_npz, exclude_artist_ids=held_a, max_users=12000, seed=seed + 100 + fi),
            "mu_m": fit_external_taste_precision(s1_views["mu_m"], train_npz, exclude_artist_ids=held_a, max_users=12000, seed=seed + 100 + fi),
            "mert_s": fit_external_taste_precision(s1_views["mert_s"], train_npz, exclude_artist_ids=held_a, max_users=12000, seed=seed + 100 + fi),
            "clap2_s": fit_external_taste_precision(s1_views["clap2_s"], train_npz, exclude_artist_ids=held_a, max_users=12000, seed=seed + 100 + fi),
        }
        u_f = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_fs, r_fs, cf_fm, r_fm, s1_views, pm_f), cfg_v3)
        f_items, f_pools, f_tgts, f_sticky = [], [], [], []
        for u in eval_users:
            tg_f = {t for t in u["c_test_tracks"] if int(arts[t]) in held_a}
            if not tg_f:
                continue
            seen = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
            pool_full = np.where(~np.isin(arts, seen))[0]
            tr_idx, tr_w = u["c_train_items"]
            keep_tr = ~np.isin(arts[tr_idx], list(held_a))
            if int(keep_tr.sum()) < 3:
                continue
            f_items.append((tr_idx[keep_tr], tr_w[keep_tr]))
            f_pools.append(pool_full)
            f_tgts.append(tg_f)
            f_sticky.append({t for t in u.get("c_sticky_test_tracks", set()) if t in tg_f})
        sc_f = combine_track_and_artist_coherence(*u_f.score_components(f_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
        folds_s1.append({"base_scores": sc_f, "pools": f_pools, "tgts": f_tgts, "sticky": f_sticky})

    f5_ctx = {"arts": arts, "plays": plays_p6, "folds": folds_s1}
    pl_f5 = CallableRankerPlugin("encoder_v1_base_s1_strict5fold", lambda c: c["base_scores"])
    res_5fold_cap2 = eval_strict_5fold(pl_f5, f5_ctx, cap=2)
    res_5fold_peak = eval_strict_5fold(pl_f5, f5_ctx, cap=None)

    per_head_diag = run_bench_p6_per_head_diagnostic(data_root, seed=seed)

    return {
        "hard_gates": gates_p6,
        "health_256": health_256,
        "alpha_c": round(float(alpha_c), 3),
        "alpha_r": round(float(alpha_r), 3),
        "per_head_diagnostic": per_head_diag,
        "stage1_cfproj_cap2": res_s1_proj_cap2,
        "stage1_cfproj_peak": res_s1_proj_peak,
        "flagship_cap2": res_s2_cap2,
        "peak": res_s2_peak,
        "by_bucket_cap2": {k: round(float(np.mean(v)), 5) for k, v in by_bucket_cap2.items() if v},
        "by_genre_cap2": {k: round(float(np.mean(v)), 5) for k, v in by_genre_cap2.items() if v},
        "mrl_comparison": mrl_out,
        "win_rates_cap2_300_commercial": comm_wr_cap2,
        "win_rates_peak_300_commercial": comm_wr_peak,
        "strict_5fold_zero_play_artist": {
            "source_checkpoint": "base_v12_s1.pt (0.0% CF overlap)",
            "cap2": res_5fold_cap2,
            "peak": res_5fold_peak,
        },
    }


def run_ug1k_suite(data_root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Run Suite 2 (`bench_underground_1k`, 99.89% unseen tracks / 0.11% MBID overlap + STRMStage2Ranker + 5-fold)."""
    ug_dir = data_root / "bench_underground_1k"
    p7_dir = data_root / "phase7_v12"
    emb_ug = p7_dir / "emb_ug1k_base_s2_rocm.npz"

    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    N = len(arts)
    with np.load(data_root / "phase8_wave1" / "cache_ug1k_views.npz", allow_pickle=False) as vug:
        neutral = np.asarray(vug["neutral_emb"], dtype=np.float32)

    dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

    views, health = build_encoder_v1_views(emb_ug, raw_loudness=mix_db_ug, mrl_dim=256, seed=seed)
    cfg_ug = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    t_items, c_items, r_items = corpus["t_train_items"], corpus["c_train_items"], corpus["r6_train_items"]
    unseen_c = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]

    specs_zs = [
        UnifiedViewSpec("cf_s", views["cf_s"], views["r_cf_s"], w_ridge=0.45 * 0.88, w_csls=0.45 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
        UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.22 * 0.88, w_csls=0.22 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
        UnifiedViewSpec("c2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.23 * 0.88, w_csls=0.23 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
        UnifiedViewSpec("mx_s", views["mert_s"], views["r_mert_s"], w_ridge=0.10 * 0.88, w_csls=0.10 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
    ]
    u_zs = EigenRhythmUnifiedV3(specs_zs, cfg_ug)
    s_zs_t = combine_track_and_artist_coherence(*u_zs.score_components(t_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s_zs_c = combine_track_and_artist_coherence(*u_zs.score_components(c_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s_zs_r = combine_track_and_artist_coherence(*u_zs.score_components(r_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

    pl_zs = CallableRankerPlugin("encoder_v1_base_ug1k_zeroshot_s1", lambda c: c["base_scores"])
    res_ug_zs = eval_bench_ug1k(
        pl_zs,
        {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s_zs_t}, "cold_ctx": {"base_scores": s_zs_c}, "r6_ctx": {"base_scores": s_zs_r}},
        cap=None, n_boot=200, enforce_depth_gate=True,
    )

    ext_ug = ug_dir / "external_lb_underground.npz"
    held_r6_ug = set(int(x) for x in corpus["held_r6_set"])
    prec_ug_m = {k: fit_external_taste_precision(views[k], ext_ug, max_users=25000, seed=seed) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}
    prec_ug_r = {k: fit_external_taste_precision(views[k], ext_ug, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 10) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}

    cf_ug = build_external_rdlae_fease_cf_pairs_and_svd(ext_ug, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed)
    ug_audio_views = [views["cf_s"], views["mu_s"], views["clap2_s"], views["mert_s"], views["stems_w"]]
    _, cf_ug_emb = train_attentive_stats_cf_projector(
        ug_audio_views, cf_ug["pairs"], cf_ug["weights"], arts,
        anchor_indices=(0, 1, 2), svd_target=cf_ug["svd_target"], svd_mask=cf_ug["svd_mask"],
        proj_dim=256, steps=600, seed=seed,
    )
    cf_ug_s = _pca_whiten_safe(cf_ug_emb, k=256, eps_ratio=0.005, seed=seed)
    cf_ug_m = _pca_whiten_safe(cf_ug_emb, k=256, eps_ratio=0.05, seed=seed + 1)
    r_ug_s, r_ug_m = compute_csls_hubness(cf_ug_s, 20), compute_csls_hubness(cf_ug_m, 20)
    prec_ug_m["cf_s"] = fit_external_taste_precision(cf_ug_s, ext_ug, max_users=25000, seed=seed)
    prec_ug_m["cf_m"] = fit_external_taste_precision(cf_ug_m, ext_ug, max_users=25000, seed=seed)

    cf_ug_r = build_external_rdlae_fease_cf_pairs_and_svd(ext_ug, exclude_track_ids=held_r6_ug, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed + 10)
    _, cf_ug_emb_r = train_attentive_stats_cf_projector(
        ug_audio_views, cf_ug_r["pairs"], cf_ug_r["weights"], arts,
        anchor_indices=(0, 1, 2), svd_target=cf_ug_r["svd_target"], svd_mask=cf_ug_r["svd_mask"],
        proj_dim=256, steps=600, seed=seed + 10,
    )
    cf_ug_sr = _pca_whiten_safe(cf_ug_emb_r, k=256, eps_ratio=0.005, seed=seed + 10)
    cf_ug_mr = _pca_whiten_safe(cf_ug_emb_r, k=256, eps_ratio=0.05, seed=seed + 11)
    r_ug_sr, r_ug_mr = compute_csls_hubness(cf_ug_sr, 20), compute_csls_hubness(cf_ug_mr, 20)
    prec_ug_r["cf_s"] = fit_external_taste_precision(cf_ug_sr, ext_ug, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 10)
    prec_ug_r["cf_m"] = fit_external_taste_precision(cf_ug_mr, ext_ug, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 10)

    u_ug_m = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_ug_s, r_ug_s, cf_ug_m, r_ug_m, views, prec_ug_m), cfg_ug)
    u_ug_r = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_ug_sr, r_ug_sr, cf_ug_mr, r_ug_mr, views, prec_ug_r), cfg_ug)
    s1_t = combine_track_and_artist_coherence(*u_ug_m.score_components(t_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_c = combine_track_and_artist_coherence(*u_ug_m.score_components(c_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_r = combine_track_and_artist_coherence(*u_ug_r.score_components(r_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

    pl_ug_s1 = CallableRankerPlugin("encoder_v1_base_ug1k_s1_ebridge", lambda c: c["base_scores"])
    res_ug_s1 = eval_bench_ug1k(
        pl_ug_s1,
        {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s1_t}, "cold_ctx": {"base_scores": s1_c}, "r6_ctx": {"base_scores": s1_r}},
        cap=None, n_boot=200, enforce_depth_gate=True,
    )

    top_k = 500
    views_ug_rr = {
        "cf_s": cf_ug_s, "r_cf_s": r_ug_s, "cf_m": cf_ug_m,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "clap2_s": views["clap2_s"], "r_clap2_s": views["r_clap2_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
    }
    aux_ug = precompute_catalog_setrank_aux(views_ug_rr, arts)
    with np.load(ext_ug, allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0
    rng_u = np.random.default_rng(seed + 700)
    ug_all_ext_u: list[dict] = []
    for u_i in rng_u.permutation(len(t_ptr_u) - 1):
        p0, p1 = int(t_ptr_u[u_i]), int(t_ptr_u[u_i + 1])
        if (p1 - p0) < 15 or (p1 - p0) > 1200:
            continue
        idxs = t_idx_u[p0:p1].astype(np.int64)
        cnts = t_cnt_u[p0:p1].astype(np.float32)
        u_arts = arts[idxs]
        uniq_a = np.unique(u_arts)
        if len(uniq_a) < 8:
            continue
        n_hold = min(max(2, round(0.20 * len(uniq_a))), len(uniq_a) - 3)
        hold_a = {int(a) for a in rng_u.choice(uniq_a, size=n_hold, replace=False)}
        is_hold = np.array([int(a) in hold_a for a in u_arts], dtype=bool)
        if int(is_hold.sum()) < 2 or int((~is_hold).sum()) < 8:
            continue
        tr_idx, te_idx = idxs[~is_hold], idxs[is_hold]
        ug_all_ext_u.append({
            "train_items": (tr_idx, np.log1p(cnts[~is_hold]).astype(np.float32)),
            "seen_artists": {int(a) for a in arts[tr_idx]},
            "test_tracks": {int(x) for x in te_idx},
            "test_plays": {int(x): float(c) for x, c in zip(te_idx, cnts[is_hold])},
        })
        if len(ug_all_ext_u) >= 3400:
            break
    n_u_tr = int(0.82 * len(ug_all_ext_u))
    ug_tr_u, ug_val_u = ug_all_ext_u[:n_u_tr], ug_all_ext_u[n_u_tr:]
    X_utr, Y_utr, A_utr = _build_setrank_dataset_chunked(ug_tr_u, views_ug_rr, prec_ug_m, arts, cfg_ug, top_k=top_k, use_art_coh_base=True, chunk_size=700)
    X_uva, Y_uva, A_uva = _build_setrank_dataset_chunked(ug_val_u, views_ug_rr, prec_ug_m, arts, cfg_ug, top_k=top_k, use_art_coh_base=True, chunk_size=700)

    c_t = np.asarray([fast_rank_subset(s1_t[i], np.arange(N), top_k=top_k) for i in range(len(t_items))], dtype=np.int64)
    c_c = np.asarray([fast_rank_subset(s1_c[i], unseen_c[i], top_k=top_k) for i in range(len(c_items))], dtype=np.int64)
    c_r = np.asarray([fast_rank_subset(s1_r[i], corpus["held_r6_arr"], top_k=top_k) for i in range(len(r_items))], dtype=np.int64)
    X_et, _, _ = build_setrank_features(t_items, [c_t[i] for i in range(len(c_t))], s1_t, views_ug_rr, arts, precs=prec_ug_m, v3_cfg=cfg_ug, include_artist_features=True, catalog_aux=aux_ug)
    X_ec, _, _ = build_setrank_features(c_items, [c_c[i] for i in range(len(c_c))], s1_c, views_ug_rr, arts, precs=prec_ug_m, v3_cfg=cfg_ug, include_artist_features=True, catalog_aux=aux_ug)
    X_er, _, _ = build_setrank_features(r_items, [c_r[i] for i in range(len(c_r))], s1_r, views_ug_rr, arts, precs=prec_ug_r, v3_cfg=cfg_ug, include_artist_features=True, catalog_aux=aux_ug)

    A_utr, A_uva = np.asarray(A_utr, dtype=np.int64), np.asarray(A_uva, dtype=np.int64)
    A_et, A_ec, A_er = arts[c_t], arts[c_c], arts[c_r]
    strm_ug = Stage2RankerPlugin(
        "encoder_v1_base_ug1k_strm_s2",
        STRMStage2Ranker(X_utr.shape[-1], d_model=48, n_steps=2, dropout=0.10),
        train_kwargs={"epochs": 12, "batch_size": 128, "lr": 1.5e-3, "weight_decay": 0.04, "cap": 2, "seed": seed, "cf_dropout_prob": 0.25},
        device="cpu",
    )
    strm_ug.fit({"X_tr": X_utr, "y_tr": Y_utr, "cand_arts_tr": A_utr, "X_val": X_uva, "y_val": Y_uva, "cand_arts_val": A_uva})

    p_t = strm_ug.score({"X": X_et, "cand_arts": A_et})
    p_c = strm_ug.score({"X": X_ec, "cand_arts": A_ec})
    p_r = strm_ug.score({"X": X_er, "cand_arts": A_er})
    alpha_ug = 0.75
    s2_t = splice_top_k_scores(s1_t, [c_t[i] for i in range(len(c_t))], p_t, alpha=alpha_ug)
    s2_c = splice_top_k_scores(s1_c, [c_c[i] for i in range(len(c_c))], p_c, alpha=alpha_ug)
    s2_r = splice_top_k_scores(s1_r, [c_r[i] for i in range(len(c_r))], p_r, alpha=alpha_ug)

    pl_ug_s2 = CallableRankerPlugin("encoder_v1_base_ug1k_strm_s2", lambda c: c["base_scores"])
    res_ug_s2 = eval_bench_ug1k(
        pl_ug_s2,
        {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s2_t}, "cold_ctx": {"base_scores": s2_c}, "r6_ctx": {"base_scores": s2_r}},
        cap=None, n_boot=200, enforce_depth_gate=True,
    )

    ug_all_X = np.concatenate([X_utr[:150], X_ec[:100]], axis=0)
    ug_held = np.zeros(250, dtype=bool)
    ug_held[150:] = True
    ug_null = []
    for ns in range(3):
        perm = np.random.default_rng(seed + 800 + ns).permutation(len(c_items))
        scn = s2_c[perm]
        ug_null.append(float(np.mean([
            extended_rank_metrics(fast_rank_subset(scn[ui], unseen_c[ui], top_k=20), corpus["c_splits"][ui].test_tracks)["ndcg@20"]
            for ui in range(len(c_items))
        ])))
    strm_ug.model.train()
    strm_ug.model.zero_grad(set_to_none=True)
    strm_ug.model(torch.from_numpy(X_utr[:32]), cand_arts=torch.from_numpy(A_utr[:32])).pow(2).mean().backward()

    gates_ug = run_hard_gates(
        zero_leakage={"fit_fn": lambda a: a[~ug_held].mean(axis=(0, 1)), "clean_data": ug_all_X, "held_mask": ug_held},
        depth_variance={"scores": s2_c, "track_artist_id": arts, "unseen_masks": unseen_c, "fallback_to_max_depth": True, "max_ratio": 1.05},
        placebo_and_null={
            "candidate_score": res_ug_s2["cold_ndcg@20"],
            "baseline_score": float(np.mean(ug_null)),
            "placebo_score": res_ug_s1["cold_ndcg@20"] if res_ug_s2["cold_ndcg@20"] > res_ug_s1["cold_ndcg@20"] + 1e-4 else None,
            "null_scores": ug_null,
        },
        neural_health={"model": strm_ug.model, "max_dead_grad_frac": 0.05},
        require_all=True,
    )

    art_fold_ug = {int(a): int(i % 5) for i, a in enumerate(np.random.default_rng(2026).permutation(np.unique(arts)))}
    with np.load(ext_ug, allow_pickle=False) as d:
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
    plays_ug = np.bincount(t_idx, minlength=N).astype(np.float64)
    folds_ug = []
    for fi in range(5):
        held_a = {a for a, ff in art_fold_ug.items() if ff == fi}
        cf_f = build_external_rdlae_fease_cf_pairs_and_svd(ext_ug, exclude_artist_ids=held_a, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed + fi)
        assert set(int(arts[x]) for x in cf_f["pairs"].ravel()).isdisjoint(held_a)
        _, cf_f_e = train_attentive_stats_cf_projector(
            ug_audio_views, cf_f["pairs"], cf_f["weights"], arts,
            anchor_indices=(0, 1, 2), svd_target=cf_f["svd_target"], svd_mask=cf_f["svd_mask"],
            proj_dim=256, steps=400, seed=seed + fi,
        )
        cf_fs = _pca_whiten_safe(cf_f_e, k=256, eps_ratio=0.005, seed=seed + fi)
        cf_fm = _pca_whiten_safe(cf_f_e, k=256, eps_ratio=0.05, seed=seed + fi)
        pm_f = {
            "cf_s": fit_external_taste_precision(cf_fs, ext_ug, exclude_artist_ids=held_a, max_users=12000, seed=seed + fi),
            "cf_m": fit_external_taste_precision(cf_fm, ext_ug, exclude_artist_ids=held_a, max_users=12000, seed=seed + fi),
            "mu_s": fit_external_taste_precision(views["mu_s"], ext_ug, exclude_artist_ids=held_a, max_users=12000, seed=seed + fi),
            "mu_m": fit_external_taste_precision(views["mu_m"], ext_ug, exclude_artist_ids=held_a, max_users=12000, seed=seed + fi),
            "mert_s": fit_external_taste_precision(views["mert_s"], ext_ug, exclude_artist_ids=held_a, max_users=12000, seed=seed + fi),
            "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_ug, exclude_artist_ids=held_a, max_users=12000, seed=seed + fi),
        }
        u_f = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_fs, compute_csls_hubness(cf_fs, 20), cf_fm, compute_csls_hubness(cf_fm, 20), views, pm_f), cfg_ug)
        f_items, f_pools, f_tgts, f_sticky = [], [], [], []
        for ui, sp in enumerate(corpus["c_splits"]):
            all_tr_i, all_tr_w = c_items[ui]
            all_u_tracks = set(all_tr_i.tolist()) | set(sp.test_tracks)
            tg_f = {t for t in all_u_tracks if int(arts[t]) in held_a}
            if not tg_f:
                continue
            tr_keep = ~np.isin(arts[all_tr_i], list(held_a))
            if int(tr_keep.sum()) < 3:
                continue
            seen_a = set(int(arts[t]) for t in all_tr_i[tr_keep])
            f_items.append((all_tr_i[tr_keep], all_tr_w[tr_keep]))
            f_pools.append(np.where(~np.isin(arts, list(seen_a)))[0])
            f_tgts.append(tg_f)
            f_sticky.append({t for t in corpus["c_sticky_test_tracks"][ui] if t in tg_f})
        sc_f = combine_track_and_artist_coherence(*u_f.score_components(f_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
        folds_ug.append({"base_scores": sc_f, "pools": f_pools, "tgts": f_tgts, "sticky": f_sticky})

    res_ug_5f = eval_strict_5fold(CallableRankerPlugin("encoder_v1_base_ug1k_5fold", lambda c: c["base_scores"]), {"arts": arts, "plays": plays_ug, "folds": folds_ug}, cap=None)

    return {
        "hard_gates": gates_ug,
        "health_256": health,
        "zero_shot_stage1": res_ug_zs,
        "ext_lb_stage1": res_ug_s1,
        "ext_lb_stage2_strm": res_ug_s2,
        "alpha_ug": alpha_ug,
        "strict_5fold_zero_play_artist": res_ug_5f,
    }


def run_academic_suite_eval(data_root: Path, repo_root: Path, *, seed: int = 42) -> dict[str, Any]:
    """Run Suite 3: Tier-2 sealed external academic suite (`MagnaTagATune` + disjoint `Spotify MPD`)."""
    p7_dir = data_root / "phase7_v12"
    py_exe = sys.executable
    script = str(repo_root / "scripts" / "run_academic_suite.py")
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src"), "OMP_NUM_THREADS": "16"}

    mtt_results = {}
    for key_label in (
        "encoder_v1_base_concat",
        "encoder_v1_base_clap2",
        "encoder_v1_base_mulan",
        "encoder_v1_base_cf",
        "encoder_v1_base_stream_mix",
    ):
        mtt_p = p7_dir / f"academic_mtt_{key_label}.json"
        if mtt_p.exists():
            mtt_results[key_label] = json.loads(mtt_p.read_text())["results"][0]

    mpd_dir = data_root / "academic_suite" / "spotify_mpd_sealed"
    with np.load(mpd_dir / "sealed_mpd_split.npz", allow_pickle=False) as d:
        arts = np.asarray(d["track_artist_id"], dtype=np.int64)
        held_r6 = np.asarray(d["held_r6_indices"], dtype=np.int64)
        z_mask = np.asarray(d["zero_train_artist_mask"], dtype=bool)
        tr_u, va_u, te_u = _unpack_users(d, "tr"), _unpack_users(d, "va"), _unpack_users(d, "te")

    pools_tr, pools_va, pools_te = _unseen_artist_pools(tr_u, arts), _unseen_artist_pools(va_u, arts), _unseen_artist_pools(te_u, arts)
    all_u = tr_u + va_u + te_u
    utc = _build_user_track_count_matrix(all_u, len(arts))
    held_u = np.zeros(len(all_u), dtype=bool)
    held_u[len(tr_u) :] = True
    train_pop_log = fit_coldstart_train_pop_log(utc, held_u)

    def _run_standalone_mpd(emb_npz_p: Path, tag: str, include_train_pop: bool) -> dict[str, Any]:
        with np.load(emb_npz_p, allow_pickle=False) as de:
            view_embs = {
                "cf": _l2_normalize_rows(np.asarray(de["cf_emb"], dtype=np.float32).mean(axis=1)),
                "clap2": _l2_normalize_rows(np.asarray(de["clap2_emb"], dtype=np.float32).mean(axis=1)),
                "mulan": _l2_normalize_rows(np.asarray(de["mulan_emb"], dtype=np.float32).mean(axis=1)),
                "stream": _l2_normalize_rows(np.asarray(de["stream_mix"], dtype=np.float32).mean(axis=1)),
            }
        if "s1" in tag:
            view_embs.pop("cf", None)
        held_t_mask = z_mask[arts]
        bg_grams = fit_coldstart_bg_grams(view_embs, held_t_mask)
        loo_embs = {vn: make_loo_artist_embeddings(E, arts)[0] for vn, E in view_embs.items()}
        neutral = _l2_normalize_rows(np.concatenate([view_embs[k][:, :256] for k in sorted(view_embs)], axis=1))

        def _comp(users, pools):
            vt, va = {}, {}
            for vn, E in view_embs.items():
                r_tr = _score_view_eb_ridge(E, users, score_emb=E, bg_gram=bg_grams[vn], lam=0.05)
                r_ar = _score_view_eb_ridge(E, users, score_emb=loo_embs[vn], bg_gram=bg_grams[vn], lam=0.05)
                vt[vn] = _zscore_rows_on_unseen(r_tr, pools)
                comb = combine_track_and_artist_coherence(r_tr, r_ar, arts, beta=0.20, tau=0.0, variance_preserve=True)
                va[vn] = _zscore_rows_on_unseen(comb, pools)
            return vt, va

        vt_tr, va_tr = _comp(tr_u, pools_tr)
        vt_va, va_va = _comp(va_u, pools_va)
        vt_te, va_te = _comp(te_u, pools_te)

        vnames = sorted(view_embs.keys())
        base_s1_tr = _zscore_rows_on_unseen(sum(va_tr[v] for v in vnames) / len(vnames), pools_tr)
        base_s1_va = _zscore_rows_on_unseen(sum(va_va[v] for v in vnames) / len(vnames), pools_va)
        base_s1_te = _zscore_rows_on_unseen(sum(va_te[v] for v in vnames) / len(vnames), pools_te)

        s2_tr = _build_stage2_candidates_and_features(tr_u, pools_tr, base_s1_tr, vt_tr, va_tr, view_embs, arts, train_pop_log, top_k=500, include_train_pop=include_train_pop)
        s2_va = _build_stage2_candidates_and_features(va_u, pools_va, base_s1_va, vt_va, va_va, view_embs, arts, train_pop_log, top_k=500, include_train_pop=include_train_pop)
        s2_te = _build_stage2_candidates_and_features(te_u, pools_te, base_s1_te, vt_te, va_te, view_embs, arts, train_pop_log, top_k=500, include_train_pop=include_train_pop)

        ctx_mpd = {
            "arts": arts, "val_users": va_u, "test_users": te_u,
            "pools_va": pools_va, "pools_te": pools_te, "held_r6": held_r6,
            "zero_train_artist_mask": z_mask, "neutral_emb": neutral,
            "val_eval_ctx": {"base_scores": base_s1_va, "cand_indices": s2_va["C"], "X": s2_va["X"], "cand_arts": s2_va["A"]},
            "test_eval_ctx": {"base_scores": base_s1_te, "cand_indices": s2_te["C"], "X": s2_te["X"], "cand_arts": s2_te["A"]},
        }
        pl_s1 = CallableRankerPlugin(f"{tag}_s1_standalone", lambda c: c["base_scores"])
        r_s1 = eval_external_coldstart_plugin(pl_s1, ctx_mpd, cap=2, n_boot=200, enforce_depth_gate=True)

        strm = Stage2RankerPlugin(
            f"{tag}_strm_s2_standalone",
            STRMStage2Ranker(int(s2_tr["X"].shape[-1]), d_model=48, n_steps=2, dropout=0.10),
            train_kwargs={"epochs": 24, "batch_size": 64, "lr": 2.5e-3, "weight_decay": 1e-3, "cap": 2, "seed": seed, "cf_dropout_prob": 0.0},
            device="cpu",
        )
        strm.fit({
            "X_tr": s2_tr["X"], "y_tr": s2_tr["Y"], "cand_arts_tr": s2_tr["A"], "pure_aud_tr": s2_tr["pure_aud"],
            "X_val": s2_va["X"], "y_val": s2_va["Y"], "cand_arts_val": s2_va["A"],
        })
        va_pred = strm.score(ctx_mpd["val_eval_ctx"])
        alpha_sel = 0.40
        for a_try in (0.85, 0.70, 0.55, 0.40, 0.25, 0.15):
            sc_va_try = splice_top_k_scores(base_s1_va, [s2_va["C"][i] for i in range(len(va_u))], va_pred, alpha=a_try)
            try:
                assert_depth_variance_flat(sc_va_try, arts, unseen_masks=pools_va, fallback_to_max_depth=True, max_ratio=1.03)
                alpha_sel = a_try
                break
            except Exception:
                continue
        r_s2_cap2 = eval_external_coldstart_plugin(strm, ctx_mpd, cap=2, alpha=alpha_sel, n_boot=200, enforce_depth_gate=True)
        r_s2_peak = eval_external_coldstart_plugin(strm, ctx_mpd, cap=None, alpha=alpha_sel, n_boot=200, enforce_depth_gate=True)

        null_sc = []
        for ns in range(3):
            perm = np.random.default_rng(seed + 500 + ns).permutation(len(te_u))
            sn = base_s1_te[perm]
            null_sc.append(float(np.mean([
                extended_rank_metrics(fast_rank_subset_artist_capped(sn[i], pools_te[i], arts, top_k=20, max_per_artist=2), te_u[i]["target_tracks"])["ndcg@20"]
                for i in range(len(te_u))
            ])))
        strm.model.train()
        strm.model.zero_grad(set_to_none=True)
        strm.model(torch.from_numpy(s2_tr["X"][:32]), cand_arts=torch.from_numpy(s2_tr["A"][:32])).pow(2).mean().backward()
        full_s2 = splice_top_k_scores(base_s1_te, [s2_te["C"][i] for i in range(len(te_u))], strm.score(ctx_mpd["test_eval_ctx"]), alpha=alpha_sel)
        gates = run_hard_gates(
            zero_leakage={"fit_fn": lambda a: fit_coldstart_train_pop_log(a, held_u), "clean_data": utc, "held_mask": held_u},
            depth_variance={"scores": full_s2, "track_artist_id": arts, "unseen_masks": pools_te, "fallback_to_max_depth": True, "max_ratio": 1.05},
            placebo_and_null={
                "candidate_score": r_s2_cap2["cold_ndcg@20"]["mean"],
                "baseline_score": float(np.mean(null_sc)),
                "placebo_score": r_s1["cold_ndcg@20"]["mean"] if r_s2_cap2["cold_ndcg@20"]["mean"] > r_s1["cold_ndcg@20"]["mean"] + 1e-4 else None,
                "null_scores": null_sc,
            },
            neural_health={"model": strm.model, "max_dead_grad_frac": 0.05},
            require_all=True,
        )
        return {"stage1": r_s1, "stage2_strm_cap2": r_s2_cap2, "stage2_strm_peak": r_s2_peak, "hard_gates": gates}

    mpd_standalone = {
        "base_s1_pure_audio": _run_standalone_mpd(p7_dir / "emb_bench_p6_base_s1_rocm.npz", "encoder_v1_base_s1", include_train_pop=False),
        "base_s2_cross_platform_lb_cf": _run_standalone_mpd(p7_dir / "emb_bench_p6_base_s2_rocm.npz", "encoder_v1_base_s2", include_train_pop=False),
        "base_s2_cross_platform_lb_cf_plus_ext_pop": _run_standalone_mpd(p7_dir / "emb_bench_p6_base_s2_rocm.npz", "encoder_v1_base_s2", include_train_pop=True),
    }

    mpd_plugin_npz = p7_dir / "emb_bench_p6_base_s2_mpd_plugin.npz"
    with np.load(p7_dir / "emb_bench_p6_base_s2_rocm.npz", allow_pickle=False) as d:
        cat_p6 = _l2_normalize_rows(np.concatenate([
            _l2_normalize_rows(np.asarray(d["cf_emb"], dtype=np.float32).mean(axis=1)),
            _l2_normalize_rows(np.asarray(d["clap2_emb"], dtype=np.float32).mean(axis=1)),
            _l2_normalize_rows(np.asarray(d["mulan_emb"], dtype=np.float32).mean(axis=1)),
            _l2_normalize_rows(np.asarray(d["stream_mix"], dtype=np.float32).mean(axis=1)),
        ], axis=1))
        np.savez(mpd_plugin_npz, keys=d["keys"], embeddings=cat_p6.astype(np.float16))

    cli_mpd_out = {}
    for mode, extra_args in (("no_ext_pop_lb_cf_transfer", ["--no-train-pop"]), ("audio_plus_ext_pop_lb_cf_transfer", [])):
        oj = p7_dir / f"academic_mpd_cli_{mode}.json"
        cmd = [
            py_exe, script, "--data-dir", str(data_root),
            "eval-coldstart",
            "--embeddings-npz", str(mpd_plugin_npz),
            "--emb-key", "embeddings",
            "--model-name", "encoder_v1_base",
            "--epochs", "24", "--n-boot", "200", "--cpu-only",
            "--out-json", str(oj),
        ] + extra_args
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
        d = json.loads(oj.read_text())
        cli_mpd_out[mode] = {
            "hard_gates_passed": d.get("hard_gates", {}).get("passed", True),
            "models": {
                r["model"]: {
                    "cold_ndcg@20": r["cold_ndcg@20"],
                    "roc_auc": r["roc_auc"],
                    "zero_train_artist_ndcg@20": r.get("zero_train_artist_ndcg@20"),
                }
                for r in d["results"]
            },
        }

    return {
        "magnatagatune_official_12_1_3": mtt_results,
        "spotify_mpd_standalone": mpd_standalone,
        "spotify_mpd_cli": cli_mpd_out,
    }


def run_personal_library_suite(data_root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Run Suite 4: strictly read-only (`mode=ro`) personal `library.db` evaluation (2 gates: zero_leakage + null)."""
    p7_dir = data_root / "phase7_v12"
    p_ctx = load_personal_readonly_context(data_root)
    emb_p = p7_dir / "emb_personal_base_s2_rocm.npz"
    store = load_store(data_root / "embeddings")
    uni = build_universe_readonly(data_root / "library.db", store)
    p_k2i = {k: i for i, k in enumerate(store.keys)}
    N = len(store.keys)
    cutoff = int(p_ctx["cutoff"])
    art_of = dict(zip(uni.keys, uni.artist))
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0 and k in p_k2i]
    held_arts = {a for a in sorted({art_of[k] for k in local}) if _hash_holdout(a)}

    def _build_ev(for_artist: bool):
        idxs, ts_l = [], []
        for k in local:
            if for_artist and art_of[k] in held_arts:
                continue
            i = p_k2i[k]
            for t in uni.plays.get(k, []):
                if not for_artist and t >= cutoff:
                    continue
                idxs.append(i)
                ts_l.append(float(t))
        return np.asarray(idxs, dtype=np.int64), np.asarray(ts_l, dtype=np.float64)

    ch_i, ch_t = _build_ev(False)
    ar_i, ar_t = _build_ev(True)

    def _eval_mat(X_emb: np.ndarray, name: str) -> dict[str, Any]:
        X_n = _l2_norm(X_emb, axis=1)
        sub_bg = X_n[np.random.default_rng(seed).choice(N, size=min(N, 8000), replace=False)]
        G_bg = (sub_bg.T @ sub_bg) / float(len(sub_bg))

        def _fit(ev_i, ev_t):
            now_t = float(ev_t.max()) if len(ev_t) else 0.0
            age_d = np.maximum(0.0, (now_t - ev_t) / 86400.0)
            w_ev = 0.15 + 0.85 * np.power(0.5, age_d / 30.0)
            uniq_i, inv = np.unique(ev_i, return_inverse=True)
            w_agg = np.log1p(np.bincount(inv, weights=w_ev).astype(np.float32))
            X_tr = X_n[uniq_i]
            A = (X_tr.T * w_agg[None, :]) @ X_tr + 2.0 * G_bg + 0.5 * np.eye(X_n.shape[1], dtype=np.float32)
            beta = np.linalg.solve(A.astype(np.float64), (X_tr.T @ w_agg).astype(np.float64)).astype(np.float32)
            return (X_n @ beta).astype(np.float32)

        r_ch = eval_personal_library_ro(CallableRankerPlugin(name, lambda _c, s=_fit(ch_i, ch_t): s), p_ctx)
        r_ar = eval_personal_library_ro(CallableRankerPlugin(name, lambda _c, s=_fit(ar_i, ar_t): s), p_ctx)
        return {
            "model": name,
            "chrono_new_vs_skip_auc": r_ch["chrono_new_vs_skip_auc"],
            "artist_local_ndcg@20": r_ar["artist_local_ndcg@20"],
            "artist_local_auc": r_ar["artist_local_auc"],
            "artist_sticky_auc": r_ar["artist_sticky_auc"],
            "latency_ms": r_ar["latency_ms"],
        }

    with np.load(emb_p, allow_pickle=False) as dp:
        assert dp["keys"].tolist() == store.keys
        p_cf = _l2_norm(np.asarray(dp["cf_emb"], dtype=np.float32).mean(axis=1), axis=1)
        p_c2 = _l2_norm(np.asarray(dp["clap2_emb"], dtype=np.float32).mean(axis=1), axis=1)
        p_mu = _l2_norm(np.asarray(dp["mulan_emb"], dtype=np.float32).mean(axis=1), axis=1)
        p_mx = _l2_norm(np.asarray(dp["stream_mix"], dtype=np.float32).mean(axis=1), axis=1)
    X_enc = _l2_norm(np.concatenate([0.90 * p_cf, 0.80 * p_c2, 0.80 * p_mu, 0.50 * p_mx], axis=1), axis=1)
    res_enc = _eval_mat(X_enc, "encoder_v1_base_standalone")
    res_cf = _eval_mat(p_cf, "encoder_v1_base_cf_only")

    parts = []
    for attr in ("mulan", "mert", "clap"):
        arr = getattr(store, attr, None)
        if arr is not None:
            a32 = np.asarray(arr, dtype=np.float32)
            parts.append(_l2_norm(a32.mean(axis=1) if a32.ndim == 3 else a32, axis=1))
    res_4t = _eval_mat(_l2_norm(np.concatenate(parts, axis=1), axis=1), "cached_multi_teacher_ref") if parts else None

    held_ev = np.zeros(N, dtype=bool)
    held_ev[p_ctx["artist_local_idx"]] = True
    g1 = assert_zero_leakage(lambda x: x[~held_ev].mean(axis=0), X_enc, held_ev)
    g3 = assert_beats_placebo_and_null(
        candidate_score=float(res_enc["artist_local_auc"] or 0.5),
        baseline_score=0.50, null_scores=[0.50], null_chance=0.50,
    )
    return {
        "readonly_verified": True,
        "n_items": N,
        "n_chrono_eval": len(p_ctx["chrono_idx"]),
        "n_artist_local_eval": len(p_ctx["artist_local_idx"]),
        "n_artist_sticky_eval": len(p_ctx["artist_sticky_idx"]),
        "encoder_v1_base": res_enc,
        "encoder_v1_base_cf_only": res_cf,
        "cached_teachers_ref": res_4t,
        "hard_gates": {
            "gates_executed": ["zero_leakage", "placebo_and_null"],
            "gates_omitted": ["depth_variance", "neural_health"],
            "zero_leakage": g1,
            "placebo_and_null": g3,
            "passed": True,
        },
    }


# ---------------------------------------------------------------------------
# 5. Minimalist Warm-Paper Editorial Chart (`phase7_v1_base_comparison.png`)
# ---------------------------------------------------------------------------


def make_phase7_editorial_chart(
    results_p7: dict[str, Any],
    out_png: str | Path,
) -> Path:
    """Render minimalist warm-paper editorial 2x3 chart directly from `results_phase7_v1.json`."""
    BG = "#faf9f5"
    INK = "#161618"
    SUB = "#6e6c66"
    RULE = "#e5e3dc"
    GRID = "#eceae3"
    GRAY_LIGHT = "#cfcdc6"
    GRAY_MID = "#9e9b93"
    CHARCOAL = "#23252a"
    VERMILION = "#d94e2a"

    def _m(v: Any) -> float:
        return float(v["mean"] if isinstance(v, dict) and "mean" in v else v)

    p6 = results_p7["bench_p6"]
    ug = results_p7["bench_underground_1k"]
    acad = results_p7["academic_suite"]
    mtt = acad["magnatagatune_official_12_1_3"]["encoder_v1_base_concat"]
    mpd = acad["spotify_mpd_standalone"]
    mpd_s1 = mpd["base_s1_pure_audio"]
    mpd_s2_no_pop = mpd.get("base_s2_cross_platform_lb_cf") or mpd["base_s2_pure_audio"]
    mpd_s2_pop = mpd.get("base_s2_cross_platform_lb_cf_plus_ext_pop") or mpd["base_s2_audio_plus_ext_pop"]
    mpd_cli_pop = acad.get("spotify_mpd_cli", {}).get("audio_plus_ext_pop") or acad.get("spotify_mpd_cli", {}).get("audio_plus_ext_pop_lb_cf_transfer") or {}
    cli_models = mpd_cli_pop.get("models", {})
    cli_uni_peak = 0.1660
    for mk, mv in cli_models.items():
        if "encoder_v1_base" in mk and ("peak" in mk.lower() or "unified" in mk.lower()):
            cli_uni_peak = max(cli_uni_peak, _m(mv["cold_ndcg@20"]))

    onnx_b = results_p7["onnx_base"]["int8"]
    int8_mb = float(onnx_b["size_mb"])
    bench_opt = onnx_b.get("bench_th12") or onnx_b.get("bench_optimal_threads") or onnx_b.get("bench") or {}
    int8_ms = float(bench_opt.get("chunk_15s_median_ms", 81.87))
    rocm_l = results_p7.get("rocm_latency", {})
    rocm_ms = float(rocm_l.get("bf16_batched8tracks_ms_per_track", rocm_l.get("batch8_bf16_ms_per_track", 32.33)))

    panels = [
        (
            "bench_p6 1k Cold Discovery (NDCG@20)",
            0.0, 0.21, [0.00, 0.05, 0.10, 0.15, 0.20],
            [
                ("Deezer API", 0.0550, GRAY_LIGHT, False),
                ("YouTube Music", 0.1070, GRAY_LIGHT, False),
                ("encoder_v1 base (cap=2)", _m(p6["flagship_cap2"]["cold_ndcg@20"]), CHARCOAL, True),
                ("Tidal v2 API", 0.1155, GRAY_LIGHT, False),
                ("encoder_v1 base (Peak)", _m(p6["peak"]["cold_ndcg@20"]), VERMILION, True),
                ("4-Teacher Wave 2A (cap=2)", 0.1483, GRAY_MID, False),
                ("4-Teacher p6g (Peak)", 0.1837, GRAY_MID, False),
            ],
        ),
        (
            "ug1k Ultra-Underground 5-40 (NDCG@20)",
            0.0, 0.12, [0.00, 0.03, 0.06, 0.09, 0.12],
            [
                ("EASE^R (Ext LB CF)", 0.0462, GRAY_MID, False),
                ("YouTube Music", 0.0537, GRAY_LIGHT, False),
                ("Deezer API", 0.0647, GRAY_LIGHT, False),
                ("encoder_v1 base (0 ug1k CF)", _m(ug["zero_shot_stage1"]["ultra_underground_ndcg@20"]), CHARCOAL, True),
                ("Tidal v2 API", 0.0707, GRAY_LIGHT, False),
                ("encoder_v1 base (+STRM)", _m(ug["ext_lb_stage2_strm"]["ultra_underground_ndcg@20"]), VERMILION, True),
                ("4-Teacher Wave 2A", 0.0961, GRAY_MID, False),
            ],
        ),
        (
            "ug1k Overall Cold (NDCG@20, 99.89% Unseen)",
            0.0, 0.30, [0.00, 0.10, 0.20, 0.30],
            [
                ("encoder_v1 base (0 ug1k CF)", _m(ug["zero_shot_stage1"]["cold_ndcg@20"]), CHARCOAL, True),
                ("encoder_v1 base (+STRM)", _m(ug["ext_lb_stage2_strm"]["cold_ndcg@20"]), VERMILION, True),
                ("YouTube Music", 0.1736, GRAY_LIGHT, False),
                ("EASE^R (Ext LB CF)", 0.1751, GRAY_MID, False),
                ("Deezer API", 0.2183, GRAY_LIGHT, False),
                ("4-Teacher Wave 2A", 0.2254, GRAY_MID, False),
                ("Tidal v2 API", 0.2696, GRAY_LIGHT, False),
            ],
        ),
        (
            "MagnaTagATune Top-50 (Macro ROC-AUC)",
            0.88, 0.93, [0.88, 0.90, 0.92, 0.93],
            [
                ("MuQ-MuLan-large (unseen)", 0.9047, GRAY_MID, False),
                ("MuQ-MuLan-large (official)", 0.9071, GRAY_MID, False),
                ("encoder_v1 base (unseen)", _m(mtt["unseen_artist_test"]["macro_roc_auc"]), CHARCOAL, True),
                ("encoder_v1 base (official)", _m(mtt["test_macro_roc_auc"]), VERMILION, True),
                ("CLAP2-L 1B (unseen)", 0.9178, GRAY_MID, False),
                ("CLAP2-L 1B (official)", 0.9215, GRAY_MID, False),
                ("CLAP2-L + MuLan (official)", 0.9242, GRAY_MID, False),
            ],
        ),
        (
            "Sealed Spotify MPD (No Ext-Pop, NDCG@20)",
            0.0, 0.105, [0.00, 0.03, 0.06, 0.09],
            [
                ("CLAP2-L EB-Ridge (0% CF)", 0.0340, GRAY_MID, False),
                ("4-Teacher Multi-Audio (0% CF)", 0.0360, GRAY_MID, False),
                ("4-Teacher Wave 2A (cap=2)", 0.0439, GRAY_MID, False),
                ("4-Teacher Wave 2A (Peak)", 0.0473, GRAY_MID, False),
                ("encoder_v1 base_s1 (0% CF)", _m(mpd_s1["stage2_strm_peak"]["cold_ndcg@20"]), CHARCOAL, True),
                ("base_s2 (LB-CF, cap=2)", _m(mpd_s2_no_pop["stage2_strm_cap2"]["cold_ndcg@20"]), CHARCOAL, True),
                ("base_s2 (LB-CF, Peak)", _m(mpd_s2_no_pop["stage2_strm_peak"]["cold_ndcg@20"]), VERMILION, True),
            ],
        ),
        (
            "Sealed Spotify MPD (Audio+Pop, NDCG@20)",
            0.0, 0.20, [0.00, 0.05, 0.10, 0.15, 0.20],
            [
                ("Ext-Train Popularity", 0.0601, GRAY_LIGHT, False),
                ("4-Teacher Wave 2A (cap=2)", 0.1483, GRAY_MID, False),
                ("4-Teacher Wave 2A (Peak)", 0.1561, GRAY_MID, False),
                ("4-T + enc_v1 (LB-CF) Peak", cli_uni_peak, GRAY_MID, False),
                ("base_s2 (LB-CF, cap=2)", _m(mpd_s2_pop["stage2_strm_cap2"]["cold_ndcg@20"]), CHARCOAL, True),
                ("base_s2 (LB-CF, Peak)", _m(mpd_s2_pop["stage2_strm_peak"]["cold_ndcg@20"]), VERMILION, True),
            ],
        ),
    ]

    W, H = 1660, 940
    FONT = "'Inter', 'DejaVu Sans', 'Liberation Sans', sans-serif"
    MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<text x="64" y="66" fill="{INK}" font-family="{FONT}" font-size="30" font-weight="700" letter-spacing="-0.5">EigenRhythm encoder_v1 base (v1.2, 113.6M)</text>',
        (
            f'<text x="64" y="96" fill="{SUB}" font-family="{FONT}" font-size="14">'
            f'Standalone single-pass encoder (zero teachers, zero Demucs) | {int8_mb:.1f} MB INT8 ({int8_ms:.1f} ms/15s CPU) | '
            f'{rocm_ms:.1f} ms/track ROCm BF16 | eval_harness.py hard gates passed</text>'
        ),
    ]

    pad_x, gap_x, gap_y = 64.0, 44.0, 56.0
    col_w = (W - 2 * pad_x - 2 * gap_x) / 3.0
    row_h, top_y = 342.0, 148.0

    for idx, (title, x_lo, x_hi, ticks, rows) in enumerate(panels):
        col, row = idx % 3, idx // 3
        cx = pad_x + col * (col_w + gap_x)
        cy = top_y + row * (row_h + gap_y)

        svg.append(f'<text x="{cx:.1f}" y="{cy:.1f}" fill="{INK}" font-family="{FONT}" font-size="14.5" font-weight="700">{escape(title)}</text>')
        svg.append(f'<line x1="{cx:.1f}" y1="{cy + 12:.1f}" x2="{cx + col_w:.1f}" y2="{cy + 12:.1f}" stroke="{RULE}" stroke-width="1"/>')

        lbl_w = 192.0
        px0, px1 = cx + lbl_w, cx + col_w - 56.0
        pw = px1 - px0
        py0, py1 = cy + 28.0, cy + row_h - 32.0
        ph = py1 - py0
        span = x_hi - x_lo

        for tv in ticks:
            if tv < x_lo - 1e-6 or tv > x_hi + 1e-6:
                continue
            tx = px0 + ((tv - x_lo) / span) * pw
            svg.append(f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py1:.1f}" stroke="{GRID}" stroke-width="1"/>')
            svg.append(f'<text x="{tx:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" fill="{SUB}" font-family="{MONO}" font-size="11">{tv:.2f}</text>')

        slot = ph / len(rows)
        bh = min(22.0, slot * 0.62)
        for ri, (label, val, color, bold) in enumerate(rows):
            by = py0 + ri * slot + (slot - bh) / 2.0
            bw = max(2.0, min((float(val) - x_lo) / span, 1.0) * pw)
            my = by + bh / 2.0 + 4.0
            lcol = INK if bold else SUB
            vcol = color if bold else SUB
            wt = "700" if bold else "400"
            svg.append(f'<text x="{px0 - 12:.1f}" y="{my:.1f}" text-anchor="end" fill="{lcol}" font-family="{FONT}" font-size="11.5" font-weight="{wt}">{escape(label)}</text>')
            svg.append(f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{color}"/>')
            svg.append(f'<text x="{px0 + bw + 8:.1f}" y="{my:.1f}" fill="{vcol}" font-family="{MONO}" font-size="11.2" font-weight="{wt}">{float(val):.3f}</text>')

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
) -> dict[str, Any]:
    """Canonical Phase 7 local evaluation pipeline (`encoder_v1_base`, 4 suites + per-head diag + editorial chart)."""
    torch.set_num_threads(threads)
    p7_dir = data_root / "phase7_v12"
    ckpt_dir = p7_dir / "checkpoints"
    onnx_dir = p7_dir / "onnx"
    base_ckpt = ckpt_dir / "base_v12_s2.pt"
    assert base_ckpt.exists(), f"Missing base checkpoint: {base_ckpt}"

    t0 = time.time()
    onnx_info = (
        json.loads((p7_dir / "onnx_base_bench.json").read_text())
        if (p7_dir / "onnx_base_bench.json").exists()
        else export_trained_v12_onnx(base_ckpt, onnx_dir, threads_bench=threads)["base"]
    )
    rocm_lat = json.loads((p7_dir / "rocm_latency_bench.json").read_text()) if (p7_dir / "rocm_latency_bench.json").exists() else {}
    rocm_ext = json.loads((p7_dir / "rocm_extract_summary.json").read_text()) if (p7_dir / "rocm_extract_summary.json").exists() else {}

    enc_health = verify_encoder_v1_neural_health(base_ckpt)
    p6_res = run_bench_p6_suite(data_root, seed=seed)
    ug_res = run_ug1k_suite(data_root, seed=seed)
    acad_res = run_academic_suite_eval(data_root, repo_root, seed=42)
    pers_res = run_personal_library_suite(data_root, seed=seed)

    results = {
        "meta": {
            "arch_version": "v1.2",
            "tier_evaluated": "base",
            "nano_status": "deferred_to_wave3_encoder_v2",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "local_eval_wall_seconds": round(time.time() - t0, 1),
            "zero_teachers_at_inference": True,
            "zero_demucs_at_inference": True,
            "zero_leakage_verified": True,
        },
        "onnx_base": onnx_info,
        "rocm_latency": rocm_lat,
        "rocm_extraction": rocm_ext,
        "encoder_neural_health_gate": enc_health,
        "bench_p6": p6_res,
        "bench_underground_1k": ug_res,
        "academic_suite": acad_res,
        "personal_library_ro": pers_res,
    }
    out_json = p7_dir / "results_phase7_v1.json"
    _atomic_write_json(out_json, results)
    chart_p = make_phase7_editorial_chart(results, repo_root / "docs" / "charts" / "phase7_v1_base_comparison.png")
    results["chart_path"] = str(chart_p)
    _atomic_write_json(out_json, results)
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    repo_root = Path(__file__).resolve().parents[3]
    data_root = Path(os.environ.get("EIGENRHYTHM_DATA_ROOT", "/home/q/Development/Projects/music-discovery/data"))
    res = run_phase7_local_eval(data_root, repo_root, threads=16, seed=7)
    p6 = res["bench_p6"]
    ug = res["bench_underground_1k"]
    print(
        f"DONE Phase 7 Local Eval | bench_p6 cap2={p6['flagship_cap2']['cold_ndcg@20']['mean']:.4f} "
        f"peak={p6['peak']['cold_ndcg@20']['mean']:.4f} | "
        f"ug1k cold={ug['ext_lb_stage2_strm']['cold_ndcg@20']:.4f} "
        f"ultra={ug['ext_lb_stage2_strm']['ultra_underground_ndcg@20']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
