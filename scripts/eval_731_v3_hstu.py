#!/usr/bin/env python3
"""Apples-to-apples 100% audio-inductive zero-leakage offline eval for #731 V6E1 checkpoints.

Evaluates `v3_init_from_622b.pt`, `phase1_hstu_best.pt`, and `phase2_joint_best.pt` on:
  - `bench_p6` (full 1,000 users, cap2 + peak, unseen-artist cold-start)
  - `ug1k` (full 1,000 users, unseen-artist cold-start, ultra_underground + indie_underground)

Hard invariants:
  - `final_test` is NEVER touched.
  - 100% audio-inductive on unseen target items (ZERO CF / item-ID / artist-ID leakage).
  - Eager ROCm only on local Flow Z13 (`gfx1151`, peak memory <= 18 GiB, no torch.compile).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.audio_hstu import (  # noqa: E402
    AudioHSTUColBERT,
    AudioHSTUConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
    compute_catalog_bg_gram,
    compute_emb_norm_vs_playcount_corr,
)
from eigenrhythm.audio_hstu.config import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_PAD,
    ENGAGEMENT_TIER_STICKY,
)
from eigenrhythm.bench.bench_1k_p6 import (  # noqa: E402
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.fast_eval import (  # noqa: E402
    canonicalize_entity_artist_ids,
    fast_rank_subset_artist_capped,
    load_fast_pack,
)
from eigenrhythm.bench.id_validation import validate_integer_ids  # noqa: E402
from eigenrhythm.bench.phase6g import make_p6g_v3_config  # noqa: E402
from eigenrhythm.bench.underground_1k.evaluate import (  # noqa: E402
    extended_rank_metrics,
    fast_roc_auc,
    load_ug1k_corpus,
)
from eigenrhythm.bench.v2_inductive_eval import (  # noqa: E402
    _make_pure_audio_rich_specs,
    build_rich_encoder_views,
    fit_whiten_allow_only,
)
from eigenrhythm.bench.v2_suite import (  # noqa: E402
    _decode_chunk_to_stft,
    load_sqlite_catalog_keys_and_chunks,
)
from eigenrhythm.encoder_v3 import (  # noqa: E402
    ASPECT_NAMES_8,
    EncoderV3ChunkAggNet,
    EncoderV3Config,
    apply_aspect_p01_zca,
    zca_transform_fingerprint,
)
from eigenrhythm.model.unified_v3 import (  # noqa: E402
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
)

DEFAULT_CKPT_DIR = _REPO_ROOT / "outputs" / "v3_731_v6e1"
DEFAULT_622B_P6_NPZ = (
    _REPO_ROOT
    / "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
    / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz"
)
DEFAULT_622B_UG1K_NPZ = (
    _REPO_ROOT
    / "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
    / "ug1k_a47d218ceb68c33c79b1f71b3a3fa6c4a3f90f5cccbde6505c2f306839898bc8.npz"
)


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def participation_ratio(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    xc = arr - arr.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(arr.shape[0] - 1, 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s1 = float(eig.sum())
    s2 = float(np.sum(eig * eig))
    return float((s1 * s1) / max(s2, 1e-18))


def assert_finite_array(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"FAIL-CLOSED: non-finite values in {name} (count={bad}, shape={arr.shape})")


def assert_zero_artist_leakage(
    pool: np.ndarray,
    seen_artists: set[int] | np.ndarray,
    arts: np.ndarray,
    *,
    train_items: np.ndarray | set[int] | None = None,
) -> None:
    """Verify candidate pool has zero seen-artist overlap and zero train-item overlap."""
    arts = validate_integer_ids(arts, label="artist leakage arts")
    pool = validate_integer_ids(pool, label="artist leakage pool", n_items=int(arts.shape[0]))
    seen_arr = validate_integer_ids(seen_artists, label="artist leakage seen_artists")
    if pool.size == 0:
        return
    pool_arts = arts[pool]
    if np.any(np.isin(pool_arts, seen_arr)):
        raise AssertionError("FAIL-CLOSED: seen artist leaked into unseen-artist candidate pool!")
    if train_items is not None:
        tr_arr = validate_integer_ids(
            train_items,
            label="artist leakage train_items",
            n_items=int(arts.shape[0]),
        )
        if np.any(np.isin(pool, tr_arr)):
            raise AssertionError("FAIL-CLOSED: train item leaked into candidate pool!")


def load_v3_encoder(ckpt_path: Path, device: torch.device) -> EncoderV3ChunkAggNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = EncoderV3Config.from_dict(ck["encoder_cfg"])
    model = EncoderV3ChunkAggNet(cfg)
    missing, unexpected = model.load_state_dict(ck["encoder_state"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Unexpected state_dict mismatch loading {ckpt_path}: {missing}, {unexpected}")
    model.to(device).eval()
    return model


def load_hstu_model(ckpt_path: Path, device: torch.device) -> tuple[AudioHSTUColBERT, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = AudioHSTUConfig.from_dict(ck["hstu_cfg"])
    model = AudioHSTUColBERT(cfg)
    missing, unexpected = model.load_state_dict(ck["hstu_state"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Unexpected hstu_state mismatch loading {ckpt_path}: {missing}, {unexpected}")
    model.assert_no_item_id_tables()
    model.to(device).eval()
    return model, ck


def compute_reference_querybank_lme_hubness(
    scores_ref: np.ndarray,
    mask_ref: np.ndarray | None = None,
    *,
    beta: float = 1.0,
) -> np.ndarray:
    """Inductive count-normalized QueryBank LogMeanExp hubness bias `b_j` (`#774`).

    Given reference-user scores `scores_ref (U_ref, N)` from disjoint users, computes
    `b_j = beta * logmeanexp_{u' in ref}(scores_ref[u', j] / beta)` with zero count bias.
    Subtract `alpha * b_j` from any new user's score vector inductively at inference.
    """
    sc = np.asarray(scores_ref, dtype=np.float32)
    b = max(float(beta), 1e-6)
    if mask_ref is None:
        mask = np.ones(sc.shape, dtype=bool)
    else:
        mask = np.asarray(mask_ref, dtype=bool)
    m_scaled = np.where(mask, sc / np.float32(b), -np.inf).astype(np.float32)
    col_max = m_scaled.max(axis=0)
    finite = np.isfinite(col_max)
    max_safe = np.where(finite, col_max, 0.0).astype(np.float32)
    ex = np.where(mask, np.exp(m_scaled - max_safe[None, :]), 0.0).astype(np.float32)
    cnt = np.maximum(mask.sum(axis=0).astype(np.float32), 1.0)
    lme = max_safe + np.log(np.maximum(ex.sum(axis=0) / cnt, 1e-30))
    return np.where(finite, np.float32(b) * lme, 0.0).astype(np.float32)


@torch.no_grad()
def _forward_encoder_v3_full_for_eval(
    encoder: EncoderV3ChunkAggNet,
    wf: torch.Tensor,
    wa: torch.Tensor,
    wm: torch.Tensor,
    *,
    use_bf16: bool,
) -> dict[str, torch.Tensor]:
    """Run EncoderV3 on `(B, S, 240, T)` returning BOTH per-chunk `#622b` heads and song-level V3 outputs.

    Also captures pre-L2Norm aspect norms (`pre_l2_aspect_norms`) for the arXiv:2611.03456 norm-growth diagnostic.
    """
    B, S, C, Tf = wf.shape
    flat_f = wf.reshape(B * S, C, Tf)
    flat_a = wa.reshape(B * S, *wa.shape[2:])

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and wf.device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )
    with amp_ctx:
        chunk_out = encoder.forward_chunk(flat_f, flat_a, include_cf=True, zero_taste_direct=False)
        chunk_aspects = chunk_out["chunk_aspects"].reshape(B, S, encoder.cfg.n_aspects, encoder.cfg.d_aspect)
        chunk_dyn = chunk_out["dynamics_16"].reshape(B, S, encoder.cfg.dynamics_dim)
        agg = encoder.agg_net(
            chunk_aspects,
            chunk_dyn,
            wm,
            rel_pos=None,
            duration_sec=None,
            zero_taste_direct=False,
        )

    # P1-1: Use exact EncoderV3 SongStructureAggNet pre-L2Norm aspect norms (single source of truth, zero drift!)
    w_norm = agg["window_weights"].float()  # (B, S)
    pre_l2_norms = agg["pre_l2_aspect_norms"].float()  # (B, 8)

    # Per-chunk #622b heads in fp32 (re-normalized for unit-sphere heads outside autocast)
    def _rs(t: torch.Tensor, norm: bool = False) -> torch.Tensor:
        tf = t.float()
        if norm:
            tf = F.normalize(tf, dim=-1)
        return tf.reshape(B, S, *tf.shape[1:])

    sc = _rs(chunk_out["stream_compact"], norm=True)  # (B, S, 5, K, 256)
    sa = chunk_out["stem_active"].float().reshape(B, S, *chunk_out["stem_active"].shape[1:])  # (B, S, K, 4)

    stream_mix = F.normalize(sc[:, :, 0].mean(dim=2), dim=-1)  # (B, S, 256)
    stream_stems = F.normalize(sc[:, :, 1:].mean(dim=3), dim=-1)  # (B, S, 4, 256)
    stream_mix_k = sc[:, :, 0]  # (B, S, K, 256)
    stream_stems_k_std = sc[:, :, 1:].std(dim=3, unbiased=False)  # (B, S, 4, 256)
    stem_active = sa.mean(dim=2)  # (B, S, 4)

    return {
        # Song-level EncoderV3 outputs
        "aspects": F.normalize(agg["aspects"].float(), dim=-1),
        "arc_tokens": F.normalize(agg["arc_tokens"].float(), dim=-1),
        "dynamics_16": agg["dynamics_16"].float(),
        "window_weights": w_norm,
        "pre_l2_aspect_norms": pre_l2_norms,
        # Per-chunk #622b heads (exact build_rich_encoder_views schema)
        "cf_emb": _rs(chunk_out["cf_emb"], norm=True),
        "clap2_emb": _rs(chunk_out["clap2_emb"], norm=True),
        "mulan_emb": _rs(chunk_out["mulan_emb"], norm=True),
        "mert_emb": _rs(chunk_out["mert_emb"], norm=True),
        "clap2_l_emb": _rs(chunk_out["clap2_l_emb"], norm=False),
        "acoustic_mrl_emb": _rs(chunk_out["acoustic_mrl_emb"], norm=True),
        "stream_mix": stream_mix,
        "stream_stems": stream_stems,
        "stream_mix_k": stream_mix_k,
        "stream_stems_k_std": stream_stems_k_std,
        "stem_active": stem_active,
        "stem_active_k": sa,
        "dynamics": _rs(chunk_out["dynamics_16"], norm=False),
        "trajectory": _rs(chunk_out["trajectory"], norm=False),
    }


def _ckpt_fingerprint(path: Path) -> str:
    """Content-addressed SHA-256 fingerprint for fail-closed eval cache reuse (kills mtime:size collisions)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _cache_fresh(p: Path, ckpt_fingerprints: dict[str, str] | None, name: str) -> bool:
    """Reuse an eval cache `.npz` only when it exists and matches `ckpt_fingerprint` (er6_a010)."""
    if not p.is_file():
        return False
    if not ckpt_fingerprints:
        return True
    try:
        with np.load(p, allow_pickle=False) as z:
            return "ckpt_fingerprint" in z.files and str(z["ckpt_fingerprint"].item()) == ckpt_fingerprints.get(name, "")
    except Exception:
        return False


def extract_dual_v3_caches(
    suite: str,
    encoders: dict[str, EncoderV3ChunkAggNet],
    out_paths: dict[str, Path],
    *,
    device: torch.device,
    batch_tracks: int = 16,
    num_workers: int = 3,
    ckpt_fingerprints: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Decode each suite's audio chunks ONCE and extract all needed EncoderV3 caches in one pass."""
    needed = {name: p for name, p in out_paths.items() if not _cache_fresh(p, ckpt_fingerprints, name)}
    if not needed:
        print(f"[extract:{suite}] all caches already exist, skipping extraction.", flush=True)
        return out_paths

    if suite == "bench_p6":
        db_p = _REPO_ROOT / "data/bench_p6/corpus.sqlite"
        ch_dir = _REPO_ROOT / "data/bench_p6/chunks"
        pfx = "b"
    else:
        db_p = _REPO_ROOT / "data/bench_underground_1k/corpus.sqlite"
        ch_dir = _REPO_ROOT / "data/bench_underground_1k/chunks"
        pfx = "u"

    keys, cpaths = load_sqlite_catalog_keys_and_chunks(db_p, ch_dir, prefix=pfx, n_chunks=3)
    N = len(keys)
    S = len(cpaths[0])
    print(
        f"[extract:{suite}] N={N} tracks x {S} chunks for models={list(needed.keys())} "
        f"(bs={batch_tracks}, nw={num_workers}, dev={device})",
        flush=True,
    )

    buffers: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()

    def _decode_track(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        fe_list, au_list = [], []
        for cp in paths:
            fe, au = _decode_chunk_to_stft(cp, short_pad_mode="tile", contiguous_energy_bands=False)
            fe_list.append(fe)
            au_list.append(au)
        return np.stack(fe_list, axis=0), np.stack(au_list, axis=0)

    def _decode_batch(i0: int, i1: int, pool: ThreadPoolExecutor) -> tuple[np.ndarray, np.ndarray]:
        res = list(pool.map(_decode_track, cpaths[i0:i1]))
        wf = np.stack([r[0] for r in res], axis=0)  # (B, S, 240, T)
        wa = np.stack([r[1] for r in res], axis=0)  # (B, S, T, 4)
        return wf, wa

    use_bf16 = device.type == "cuda"
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for i0 in range(0, N, batch_tracks):
            i1 = min(i0 + batch_tracks, N)
            B = i1 - i0
            wf_np, wa_np = _decode_batch(i0, i1, pool)
            wf_t = torch.from_numpy(wf_np).to(device=device, dtype=torch.float32)
            wa_t = torch.from_numpy(wa_np).to(device=device, dtype=torch.float32)
            wm_t = torch.ones((B, S), device=device, dtype=torch.bool)

            for mname in needed:
                out = _forward_encoder_v3_full_for_eval(
                    encoders[mname], wf_t, wa_t, wm_t, use_bf16=use_bf16
                )
                if mname not in buffers:
                    buffers[mname] = {
                        "keys": np.asarray(keys),
                        "aspect_zca_enabled": np.asarray(bool(encoders[mname].has_aspect_zca()), dtype=np.bool_),
                        "ckpt_fingerprint": np.asarray(
                            str((ckpt_fingerprints or {}).get(mname, "")), dtype=object
                        ).astype(str),
                    }
                    # Wave-7 p0-4 follow-up (cat2 residual gap): when the encoder has ZCA baked
                    # in, store the transform material + its fingerprint in the bundle so
                    # OnlineUG1kEvaluator.refresh_item_bank can verify transform IDENTITY
                    # (whitened-to-whitened refreshes with a different mu/mat must fail closed).
                    if encoders[mname].has_aspect_zca():
                        zca_state = encoders[mname].get_aspect_zca_state()
                        if zca_state is not None:
                            zca_mu_np = np.asarray(zca_state["mu"], dtype=np.float32)
                            zca_mat_np = np.asarray(zca_state["mat"], dtype=np.float32)
                            buffers[mname]["zca_mu"] = zca_mu_np
                            buffers[mname]["zca_mat"] = zca_mat_np
                            buffers[mname]["zca_transform_sha256"] = np.asarray(
                                zca_transform_fingerprint(zca_mu_np, zca_mat_np)
                            )
                    for k, v in out.items():
                        dt = np.float32 if k in ("pre_l2_aspect_norms", "window_weights") else np.float16
                        buffers[mname][k] = np.empty((N, *v.shape[1:]), dtype=dt)
                for k, v in out.items():
                    arr = v.detach().cpu().numpy()
                    assert_finite_array(arr, f"{suite}.{mname}.{k}[{i0}:{i1}]")
                    buffers[mname][k][i0:i1] = arr.astype(buffers[mname][k].dtype, copy=False)

            if (i1 == N) or ((i0 // batch_tracks) % 100 == 0):
                dt_s = time.perf_counter() - t0
                rate = i1 / max(dt_s, 1e-6)
                print(
                    f"  [extract:{suite}] {i1}/{N} ({100.0 * i1 / N:.1f}%) "
                    f"rate={rate:.1f} trk/s elapsed={dt_s:.1f}s rss={rss_gib():.2f} GiB",
                    flush=True,
                )

    for mname, out_p in needed.items():
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(f".tmp_{os.getpid()}_{out_p.name}")
        np.savez(tmp, **buffers[mname])
        os.replace(tmp, out_p)
        print(f"[extract:{suite}] saved {out_p} ({out_p.stat().st_size / 1e6:.1f} MB)", flush=True)

    del buffers
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_paths


def _ckpt_has_baked_encoder_zca(ck: dict[str, Any] | None) -> bool:
    """Return True if an EncoderV3 checkpoint has aspect ZCA already baked into `agg_net`."""
    if not isinstance(ck, dict):
        return False
    enc_sd = ck.get("encoder_state")
    if isinstance(enc_sd, dict) and "agg_net.aspect_zca_enabled" in enc_sd:
        val = enc_sd["agg_net.aspect_zca_enabled"]
        if isinstance(val, torch.Tensor):
            return bool(val.detach().cpu().item())
        return bool(val)
    return False


def prepare_eval_aspects_for_hstu(
    asp: np.ndarray,
    ck: dict[str, Any] | None,
    *,
    is_phase2_encoder_npz: bool = False,
    npz_aspect_zca_enabled: bool = False,
    fallback_apply_p01_zca: bool = False,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str, bool]:
    """Prepare aspects for AudioHSTU eval without raw-vs-ZCA mismatch or double-ZCA (Audit-8 P0-2).

    Returns `(prepared_aspects, zca_mode, zca_already_applied)`:
      - Phase-2 checkpoints whose `EncoderV3.agg_net` already has ZCA baked in (`npz_aspect_zca_enabled`
        or `agg_net.aspect_zca_enabled`) MUST NEVER receive a second ZCA pass.
      - Phase-1 checkpoints with saved `ck["aspect_zca_state"]` MUST apply that EXACT saved `(mu, mat)`
        to raw `v3_init` aspects before scoring `hstu_p1`.
      - Legacy checkpoints without `aspect_zca_state` optionally fall back to `zca_whiten_aspects_preserve_frame`.
    """
    asp_f = np.asarray(asp, dtype=np.float32)
    baked_in_enc = bool(npz_aspect_zca_enabled) or (bool(is_phase2_encoder_npz) and _ckpt_has_baked_encoder_zca(ck))
    if baked_in_enc:
        return asp_f, "encoder_baked_zca", True

    zca_state = ck.get("aspect_zca_state") if isinstance(ck, dict) else None
    if (
        isinstance(zca_state, dict)
        and zca_state.get("enabled", True)
        and "mu" in zca_state
        and "mat" in zca_state
    ):
        mu_np = torch.as_tensor(zca_state["mu"], dtype=torch.float32).detach().cpu().numpy()
        mat_np = torch.as_tensor(zca_state["mat"], dtype=torch.float32).detach().cpu().numpy()
        return apply_aspect_p01_zca(asp_f, mu_np, mat_np), "ckpt_aspect_zca_state", True

    if fallback_apply_p01_zca:
        if allow_mask is None:
            raise ValueError(
                "FAIL-CLOSED: fallback_apply_p01_zca=True requires an explicit allow_mask "
                "excluding held-out targets and artist siblings (killer #9)."
            )
        return (
            zca_whiten_aspects_preserve_frame(asp_f, eps_ratio=0.02, power=0.5, allow_mask=allow_mask),
            "eval_refit_p01_zca",
            True,
        )

    return asp_f, "raw", False


def eval_scores_bench_p6(
    scores: np.ndarray,
    eval_users: list[dict[str, Any]],
    arts: np.ndarray,
    *,
    long_tail_mask: np.ndarray | None = None,
    verify_leakage: bool = True,
) -> dict[str, Any]:
    """Compute exact apples-to-apples bench_p6 metrics (cap2 + peak: ndcg@20, recall@50, roc_auc, cov@20, head/tail)."""
    assert_finite_array(scores, "bench_p6.scores")
    arts = validate_integer_ids(arts, label="bench_p6 eval arts")
    N = int(arts.shape[0])
    nd_c2, r50_c2, h20_c2, auc_c2 = [], [], [], []
    nd_pk, r50_pk, h20_pk = [], [], []
    nd_tail, nd_head = [], []
    cov_c2_set: set[int] = set()
    cov_pk_set: set[int] = set()

    for i, u in enumerate(eval_users):
        seen = validate_integer_ids(u["c_seen_artists"], label=f"bench_p6 user {i} seen_artists")
        train_items = validate_integer_ids(
            u["c_train_items"][0],
            label=f"bench_p6 user {i} train_items",
            n_items=N,
        )
        pool = np.where(~np.isin(arts, seen))[0]
        if verify_leakage and i < 16:
            assert_zero_artist_leakage(pool, seen, arts, train_items=train_items)

        sc_u = scores[i]
        tgts = validate_integer_ids(
            u["c_test_tracks"],
            label=f"bench_p6 user {i} c_test_tracks",
            n_items=N,
        ).tolist()
        top_c2 = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=50, max_per_artist=2)
        m_c2 = extended_rank_metrics(top_c2, tgts)
        nd_c2.append(float(m_c2["ndcg@20"]))
        h20_c2.append(float(m_c2["hit@20"]))
        r50_c2.append(float(m_c2["recall@50"]))
        cov_c2_set.update(int(x) for x in top_c2[:20])

        top_pk = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=50, max_per_artist=None)
        m_pk = extended_rank_metrics(top_pk, tgts)
        nd_pk.append(float(m_pk["ndcg@20"]))
        h20_pk.append(float(m_pk["hit@20"]))
        r50_pk.append(float(m_pk["recall@50"]))
        cov_pk_set.update(int(x) for x in top_pk[:20])

        pool_sc = sc_u[pool]
        pos_mask = np.isin(pool, tgts)
        auc_c2.append(float(fast_roc_auc(pool_sc, pos_mask)))

        if long_tail_mask is not None:
            tg_tail = {t for t in tgts if bool(long_tail_mask[t])}
            tg_head = {t for t in tgts if not bool(long_tail_mask[t])}
            if tg_tail:
                nd_tail.append(float(extended_rank_metrics(top_c2, tg_tail)["ndcg@20"]))
            if tg_head:
                nd_head.append(float(extended_rank_metrics(top_c2, tg_head)["ndcg@20"]))

    out: dict[str, Any] = {
        "cap2_ndcg@20": round(float(np.mean(nd_c2)), 5),
        "cap2_hit@20": round(float(np.mean(h20_c2)), 5),
        "cap2_recall@50": round(float(np.mean(r50_c2)), 5),
        "cap2_cov@20_pct": round(100.0 * len(cov_c2_set) / float(N), 3),
        "peak_ndcg@20": round(float(np.mean(nd_pk)), 5),
        "peak_hit@20": round(float(np.mean(h20_pk)), 5),
        "peak_recall@50": round(float(np.mean(r50_pk)), 5),
        "peak_cov@20_pct": round(100.0 * len(cov_pk_set) / float(N), 3),
        "cold_roc_auc": round(float(np.mean(auc_c2)), 5),
    }
    if long_tail_mask is not None:
        out["cap2_tail_ndcg@20"] = round(float(np.mean(nd_tail)), 5) if nd_tail else 0.0
        out["cap2_head_ndcg@20"] = round(float(np.mean(nd_head)), 5) if nd_head else 0.0
    return out


def eval_scores_ug1k(
    scores: np.ndarray,
    corpus: dict[str, Any],
    arts: np.ndarray,
    *,
    verify_leakage: bool = True,
) -> dict[str, Any]:
    """Compute exact apples-to-apples ug1k metrics (cold, uug subpool + fullpool, indie, cov@20, roc_auc)."""
    assert_finite_array(scores, "ug1k.scores")
    arts = validate_integer_ids(arts, label="ug1k eval arts")
    c_splits = corpus["c_splits"]
    is_ultra = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    ext_plays = np.asarray(corpus["ext_track_plays"], dtype=np.float64)
    N = int(arts.shape[0])

    nd_all, h20_all, r50_all, auc_all = [], [], [], []
    nd_uug_full, nd_uug_sub, auc_uug = [], [], []
    nd_indie_sub, auc_indie = [], []
    cov20_set: set[int] = set()
    rec_top20_plays: list[float] = []

    for i, sp in enumerate(c_splits):
        seen = validate_integer_ids(sp.seen_artists, label=f"ug1k split {i} seen_artists")
        pool = np.where(~np.isin(arts, seen))[0]
        if verify_leakage and i < 16:
            # Preserve the original scalar types for the leakage validator; never pre-cast them here.
            tr_ids = [tid for _, tid in sp.train_events]
            assert_zero_artist_leakage(pool, seen, arts, train_items=tr_ids)

        sc_u = scores[i]
        tgts = validate_integer_ids(
            sp.test_tracks,
            label=f"ug1k split {i} test_tracks",
            n_items=N,
        ).tolist()
        top = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=50, max_per_artist=None)
        m = extended_rank_metrics(top, tgts)
        nd_all.append(float(m["ndcg@20"]))
        h20_all.append(float(m["hit@20"]))
        r50_all.append(float(m["recall@50"]))
        cov20_set.update(int(x) for x in top[:20])
        rec_top20_plays.append(float(np.mean(ext_plays[top[:20]])))

        pool_sc = sc_u[pool]
        pos_mask = np.isin(pool, tgts)
        auc_all.append(float(fast_roc_auc(pool_sc, pos_mask)))

        tg_u = {t for t in tgts if bool(is_ultra[t])}
        if tg_u:
            nd_uug_full.append(float(extended_rank_metrics(top, tg_u)["ndcg@20"]))
            pool_u = pool[is_ultra[pool]]
            top_u = fast_rank_subset_artist_capped(sc_u, pool_u, arts, top_k=50, max_per_artist=None)
            nd_uug_sub.append(float(extended_rank_metrics(top_u, tg_u)["ndcg@20"]))
            pos_u = np.isin(pool_u, list(tg_u))
            auc_uug.append(float(fast_roc_auc(sc_u[pool_u], pos_u)))

        tg_in = {t for t in tgts if not bool(is_ultra[t])}
        if tg_in:
            pool_in = pool[~is_ultra[pool]]
            top_in = fast_rank_subset_artist_capped(sc_u, pool_in, arts, top_k=50, max_per_artist=None)
            nd_indie_sub.append(float(extended_rank_metrics(top_in, tg_in)["ndcg@20"]))
            pos_in = np.isin(pool_in, list(tg_in))
            auc_indie.append(float(fast_roc_auc(sc_u[pool_in], pos_in)))

    return {
        "cold_ndcg@20": round(float(np.mean(nd_all)), 5),
        "cold_hit@20": round(float(np.mean(h20_all)), 5),
        "cold_recall@50": round(float(np.mean(r50_all)), 5),
        "cold_roc_auc": round(float(np.mean(auc_all)), 5),
        "cov@20_pct": round(100.0 * len(cov20_set) / float(N), 3),
        "uug_ndcg@20_subpool": round(float(np.mean(nd_uug_sub)), 5) if nd_uug_sub else 0.0,
        "uug_ndcg@20_fullpool": round(float(np.mean(nd_uug_full)), 5) if nd_uug_full else 0.0,
        "uug_roc_auc": round(float(np.mean(auc_uug)), 5) if auc_uug else 0.0,
        "indie_ndcg@20_subpool": round(float(np.mean(nd_indie_sub)), 5) if nd_indie_sub else 0.0,
        "indie_roc_auc": round(float(np.mean(auc_indie)), 5) if auc_indie else 0.0,
        "rec_top20_mean_ext_plays": round(float(np.mean(rec_top20_plays)), 2),
        "catalog_mean_ext_plays": round(float(np.mean(ext_plays)), 2),
        "catalog_median_ext_plays": round(float(np.median(ext_plays)), 2),
    }


def _score_pure_audio_unified_v3(
    specs: list[UnifiedViewSpec],
    c_items: list[tuple[np.ndarray, np.ndarray]],
    arts: np.ndarray,
) -> np.ndarray:
    cfg = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)
    u = EigenRhythmUnifiedV3(specs, cfg, device="cpu")
    s_tr, s_ar = u.score_components(c_items, arts, compute_artist_coherence=True)
    return combine_track_and_artist_coherence(
        s_tr, s_ar, arts, beta=0.35, tau=2.0, variance_preserve=True
    ).astype(np.float32)


def loo_artist_centroid_scores(scores: np.ndarray, arts: np.ndarray) -> np.ndarray:
    """LOO artist-centroid scores from a `(U, N)` track-score matrix (unseen-artist safe):
    `s_ar[u, i] = mean(scores[u, j])` over `j != i` with `arts[j] == arts[i]`, falling back to
    `scores[u, i]` for 1-track artists. Single shared implementation for the legacy
    `artist_coherence_035` block and the #1026 matched-protocol helpers (AGENTS.md single-source rule).
    """
    sc = np.asarray(scores, dtype=np.float32)
    arts_arr = np.asarray(arts, dtype=np.int64)
    uniq_a, inv_a, cnt_a = np.unique(arts_arr, return_inverse=True, return_counts=True)
    a_sum = np.zeros((sc.shape[0], len(uniq_a)), dtype=np.float32)
    np.add.at(a_sum.T, inv_a, sc.T)
    denom_a = np.maximum(cnt_a[inv_a] - 1, 1).astype(np.float32)[None, :]
    return np.where((cnt_a[inv_a] > 1)[None, :], (a_sum[:, inv_a] - sc) / denom_a, sc).astype(np.float32)


def zscore_excl_seen_rows(mat: np.ndarray, user_seen: list[np.ndarray]) -> np.ndarray:
    """Per-user z-score strictly on items outside the user's seen history (matches
    `EigenRhythmUnifiedV3.score_components._zscore_excl_seen`, Audit #5 P1-7)."""
    arr = np.asarray(mat, dtype=np.float32)
    U, N = arr.shape
    out = np.empty_like(arr)
    for ui in range(U):
        row = arr[ui]
        seen = np.asarray(user_seen[ui], dtype=np.int64) if ui < len(user_seen) else np.zeros((0,), dtype=np.int64)
        seen = seen[(seen >= 0) & (seen < N)]
        if 0 < seen.size < N:
            m = np.ones(N, dtype=bool)
            m[seen] = False
            ref = row[m]
        else:
            ref = row
        mu = float(ref.mean()) if ref.size > 0 else 0.0
        sd = float(ref.std()) if ref.size > 0 else 1.0
        if sd < 1e-8:
            sd = 1.0
        out[ui] = (row - mu) / sd
    return out


def matched_protocol_hstu_scores(
    scores_raw: np.ndarray,
    user_seen: list[np.ndarray],
    arts: np.ndarray,
    *,
    beta: float = 0.35,
    tau: float = 2.0,
) -> np.ndarray:
    """#1026 matched protocol for an AudioHSTU checkpoint, apples-to-apples with #622b `0.14411`:
    per-user z-score excl seen (the unified_v3 per-view fusion semantics) + LOO artist coherence
    `combine_track_and_artist_coherence(beta=0.35, tau=2.0, variance_preserve=True)`.
    Pass CSLS-ON scores (`score_hstu_catalog`'s `scores_csls`) for the full matched protocol.
    """
    s_tr = zscore_excl_seen_rows(scores_raw, user_seen)
    s_ar = zscore_excl_seen_rows(loo_artist_centroid_scores(scores_raw, arts), user_seen)
    return combine_track_and_artist_coherence(
        s_tr, s_ar, arts, beta=beta, tau=tau, variance_preserve=True
    ).astype(np.float32)


def fuse_hstu_sixth_view(
    s_tr_5v: np.ndarray,
    s_ar_5v: np.ndarray | None,
    hstu_scores: np.ndarray,
    user_seen: list[np.ndarray],
    arts: np.ndarray,
    *,
    w_hstu: float = 1.0,
    w_sum_5v: float = 5.0,
    beta: float = 0.35,
    tau: float = 2.0,
) -> np.ndarray:
    """#1026 P2: run the generational AudioHSTU as a SIXTH fused view inside the
    `EigenRhythmUnifiedV3` protocol instead of a standalone scorer. The 5-view fused track/artist
    scores (what `score_components` returns, already divided by its weight sum) are re-weighted with
    the HSTU view's zscore_excl_seen track + LOO-artist scores, then artist-coherence combined
    exactly like #622b. `w_sum_5v` is the 5-view weight sum (5 heads x (0.88 ridge + 0.12 csls) = 5.0).
    """
    w5 = float(w_sum_5v)
    wh = float(w_hstu)
    w_sum = w5 + wh
    if w_sum <= 0.0:
        raise ValueError(f"w_sum_5v + w_hstu must be > 0, got {w_sum}")
    z_h = zscore_excl_seen_rows(hstu_scores, user_seen)
    z_h_ar = zscore_excl_seen_rows(loo_artist_centroid_scores(hstu_scores, arts), user_seen)
    s_tr = (np.asarray(s_tr_5v, dtype=np.float32) * w5 + wh * z_h) / w_sum
    if s_ar_5v is not None:
        s_ar = (np.asarray(s_ar_5v, dtype=np.float32) * w5 + wh * z_h_ar) / w_sum
    else:
        s_ar = z_h_ar
    return combine_track_and_artist_coherence(
        s_tr, s_ar, arts, beta=beta, tau=tau, variance_preserve=True
    ).astype(np.float32)


def _compute_csls_r_cpu(
    x: np.ndarray,
    k: int = 5,
    *,
    allow_mask: np.ndarray | None = None,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Exact top-k CSLS hubness on unit-norm rows `(N, D)` in float32 chunks.

    When `allow_mask` is provided (bool `(N,)`), reference neighbors are restricted STRICTLY
    to `allow_mask` rows so held-out test tracks never influence hubness statistics.
    """
    xf = np.asarray(x, dtype=np.float32)
    n = int(xf.shape[0])
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (n,):
            raise ValueError(f"FAIL-CLOSED: allow_mask shape {am.shape} != ({n},)")
        ref_idx = np.flatnonzero(am)
        if int(ref_idx.size) <= int(k):
            raise ValueError(
                f"FAIL-CLOSED: allow_mask has {int(ref_idx.size)} allowed rows <= k={k} for CSLS"
            )
        x_ref = xf[ref_idx]
        ref_pos = np.full((n,), -1, dtype=np.int64)
        ref_pos[ref_idx] = np.arange(ref_idx.size, dtype=np.int64)
    else:
        x_ref = xf
        ref_pos = np.arange(n, dtype=np.int64)

    r = np.zeros((n,), dtype=np.float32)
    bs = max(1, int(chunk_size))
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        sim = xf[i0:i1] @ x_ref.T  # (B, N_ref)
        for off in range(i1 - i0):
            rp = int(ref_pos[i0 + off])
            if rp >= 0:
                sim[off, rp] = -1e9
        topk = np.partition(sim, -k, axis=1)[:, -k:]
        r[i0:i1] = topk.mean(axis=1)
    return r


def eval_pure_audio_encoder_npz(
    emb_npz: Path,
    suite: str,
    *,
    c_items: list[tuple[np.ndarray, np.ndarray]],
    arts: np.ndarray,
    mix_db: np.ndarray,
    eval_users: list[dict[str, Any]] | None = None,
    corpus: dict[str, Any] | None = None,
    long_tail_mask: np.ndarray | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Evaluate `#622b`-protocol pure-audio 5-head (raw + P0-1 whitening) and V3 8-aspect pure-audio ridge/CSLS."""
    out: dict[str, Any] = {}

    def _eval_sc(sc: np.ndarray) -> dict[str, Any]:
        if suite == "bench_p6":
            assert eval_users is not None
            return eval_scores_bench_p6(sc, eval_users, arts, long_tail_mask=long_tail_mask)
        assert corpus is not None
        return eval_scores_ug1k(sc, corpus, arts)

    # 1. Exact #622b 5-head protocol under P0-1 whitening (`build_rich_encoder_views` uses P0-1 by default on master)
    # er6_a011: exclude all held-out test tracks from whitening/scaling/hubness fit (zero target leakage)
    with np.load(emb_npz, allow_pickle=False) as _z:
        _n_items = int(_z["clap2_emb"].shape[0])
    _allow_mask = build_eval_allow_mask(
        _n_items, suite=suite, eval_users=eval_users, corpus=corpus, track_artist_ids=arts
    )
    views_p01, _, whiteners = build_rich_encoder_views(
        emb_npz,
        raw_loudness=mix_db,
        include_cf_enc=True,
        use_trajectory=True,
        device="cpu",
        seed=seed,
        allow_mask=_allow_mask,
    )
    specs_5h_p01 = _make_pure_audio_rich_specs(views_p01, clap2_l_weight=0.10)
    sc_5h_p01 = _score_pure_audio_unified_v3(specs_5h_p01, c_items, arts)
    out["5head_p01"] = _eval_sc(sc_5h_p01)
    out["5head_p01_pr"] = {
        h: round(participation_ratio(views_p01[h]), 2)
        for h in ("mu_s", "clap2_s", "mert_s", "clap2_l_s", "cf_enc_s")
        if h in views_p01
    }
    del views_p01, whiteners, sc_5h_p01

    # 2. Raw (unwhitened) 5-head pure audio (chunk-averaged + L2-normalized)
    with np.load(emb_npz, allow_pickle=False) as z:
        def _mean_l2(key: str) -> np.ndarray:
            arr = np.asarray(z[key], dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
            return (arr / np.maximum(nrm, 1e-8)).astype(np.float32)

        raw_heads = {
            "mu_s": _mean_l2("mulan_emb"),
            "clap2_s": _mean_l2("clap2_emb"),
            "mert_s": _mean_l2("mert_emb"),
            "clap2_l_s": _mean_l2("clap2_l_emb"),
        }
        has_v3_aspects = "aspects" in z.files
        v3_aspects = np.asarray(z["aspects"], dtype=np.float32) if has_v3_aspects else None

    raw_specs = [
        UnifiedViewSpec(
            h,
            emb,
            _compute_csls_r_cpu(emb, k=5, allow_mask=_allow_mask),
            w_ridge=0.88,
            w_csls=0.12,
            ridge_lam=10.0,
            ridge_bg=3.0,
        )
        for h, emb in raw_heads.items()
    ]
    sc_raw = _score_pure_audio_unified_v3(raw_specs, c_items, arts)
    out["4head_raw_unwhitened"] = _eval_sc(sc_raw)
    del sc_raw, raw_heads, raw_specs

    # 3. Direct EncoderV3 aspects (if present): raw & P0-1 whitened, all-8 and 0%-CF acoustic-7
    if v3_aspects is not None:
        allow_mask = _allow_mask
        for tag, asp_slice in (("v3_aspects_8", slice(0, 8)), ("v3_aspects_7_0cf", slice(0, 7))):
            specs_raw_v3: list[UnifiedViewSpec] = []
            specs_p01_v3: list[UnifiedViewSpec] = []
            for a_idx in range(asp_slice.start, asp_slice.stop):
                a_vec = v3_aspects[:, a_idx, :]
                a_vec = a_vec / np.maximum(np.linalg.norm(a_vec, axis=-1, keepdims=True), 1e-8)
                specs_raw_v3.append(
                    UnifiedViewSpec(
                        f"a{a_idx}",
                        a_vec,
                        _compute_csls_r_cpu(a_vec, k=5, allow_mask=allow_mask),
                        w_ridge=0.88,
                        w_csls=0.12,
                        ridge_lam=10.0,
                        ridge_bg=3.0,
                    )
                )
                a_w, _ = fit_whiten_allow_only(
                    a_vec,
                    allow_mask=allow_mask,
                    k=min(256, a_vec.shape[1]),
                    eps_ratio=0.02,
                    power=0.5,
                    seed=seed,
                )
                specs_p01_v3.append(
                    UnifiedViewSpec(
                        f"a{a_idx}_w",
                        a_w,
                        _compute_csls_r_cpu(a_w, k=5, allow_mask=allow_mask),
                        w_ridge=0.88,
                        w_csls=0.12,
                        ridge_lam=10.0,
                        ridge_bg=3.0,
                    )
                )
            out[f"{tag}_raw_ridge"] = _eval_sc(_score_pure_audio_unified_v3(specs_raw_v3, c_items, arts))
            out[f"{tag}_p01_ridge"] = _eval_sc(_score_pure_audio_unified_v3(specs_p01_v3, c_items, arts))

    gc.collect()
    return out


def build_eval_allow_mask(
    n_items: int,
    *,
    suite: str,
    eval_users: list[dict[str, Any]] | None = None,
    corpus: dict[str, Any] | None = None,
    track_artist_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Build zero-leakage `allow_mask` excluding ALL held-out eval tracks AND their artist siblings.

    w2_audit_er_13 fix: ensures `fit_whiten_allow_only` and `zca_whiten_aspects_preserve_frame`
    never fit statistics on held-out test target tracks.
    Wave-7 p1-5: also excludes every track sharing an artist with a held-out test track
    (artist-sibling leakage), so whitening statistics stay artist-disjoint from eval targets.
    `track_artist_ids` (per-track artist ids, shape `(n_items,)`) is REQUIRED: without it sibling
    exclusion cannot be verified, so the mask fails closed instead of silently fitting on siblings.
    """
    n_items = int(n_items)
    held_out: list[int] = []

    if suite == "bench_p6" and eval_users is not None:
        for u in eval_users:
            # Union ALL held-out fields (`c_test_tracks`, `test_tracks`, `r6_test_tracks`) so none can leak.
            for field_name in ("c_test_tracks", "test_tracks", "r6_test_tracks"):
                raw_tracks = u.get(field_name)
                if raw_tracks is None:
                    continue
                if isinstance(raw_tracks, np.ndarray) and raw_tracks.ndim == 0:
                    # A single held-out track id may legitimately be given as a 0-d scalar array.
                    # Normalize EXPLICITLY here: the shared validator refuses non-1-D ndarrays.
                    raw_tracks = raw_tracks.reshape(1)
                held_out.extend(
                    validate_integer_ids(
                        raw_tracks,
                        label=f"bench_p6 eval_users {field_name} held-out track ids",
                        n_items=n_items,
                    ).tolist()
                )
    elif corpus is not None and "c_splits" in corpus:
        for sp in corpus["c_splits"]:
            for field_name in ("test_tracks", "c_test_tracks", "r6_test_tracks"):
                raw_tracks = sp.get(field_name) if isinstance(sp, dict) else getattr(sp, field_name, None)
                if raw_tracks is None:
                    continue
                if isinstance(raw_tracks, np.ndarray) and raw_tracks.ndim == 0:
                    raw_tracks = raw_tracks.reshape(1)
                held_out.extend(
                    validate_integer_ids(
                        raw_tracks,
                        label=f"corpus c_splits {field_name} held-out track ids",
                        n_items=n_items,
                    ).tolist()
                )
    if track_artist_ids is None:
        raise ValueError(
            "FAIL-CLOSED: build_eval_allow_mask requires track_artist_ids to exclude held-out artist "
            "siblings (wave-7 p1-5); refusing to build a target-only mask that leaks siblings into fits."
        )
    arts_arr = validate_integer_ids(track_artist_ids, label="track_artist_ids")
    if arts_arr.shape[0] != n_items:
        raise ValueError(
            f"FAIL-CLOSED: track_artist_ids has {arts_arr.shape[0]} rows != n_items {n_items}; "
            "cannot verify artist-sibling exclusion."
        )

    # Validate every input before creating or mutating the returned mask.
    mask = np.ones((n_items,), dtype=bool)
    if held_out:
        held_idx = np.asarray(held_out, dtype=np.int64)
        mask[held_idx] = False
        held_artists = np.unique(arts_arr[held_idx])
        mask[np.isin(arts_arr, held_artists)] = False
    if int(mask.sum()) < 2:
        raise ValueError(f"FAIL-CLOSED: allow_mask for suite={suite} has <2 allowed tracks ({int(mask.sum())}/{n_items})")
    return mask


def zca_whiten_aspects_preserve_frame(
    aspects: np.ndarray,
    *,
    eps_ratio: float = 0.02,
    power: float = 0.5,
    allow_mask: np.ndarray | None = None,
) -> np.ndarray:
    """ZCA whitening per aspect (`V @ diag((eig + lam)^-p) @ V^T`), preserving the coordinate frame of HSTU queries.

    When `allow_mask` is provided (bool `(N,)`), `mu` and `cov` are fit STRICTLY on `aspects[allow_mask]`
    (zero held-out test-track leakage) and applied to all `N` rows.
    """
    N, M, D = aspects.shape
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (N,):
            raise ValueError(f"allow_mask shape {am.shape} != ({N},)")
        n_fit = int(am.sum())
        if n_fit < 2:
            raise ValueError(f"allow_mask must have >= 2 True entries, got {n_fit}")
    else:
        am = None
        n_fit = N
    out = np.empty((N, M, D), dtype=np.float32)
    for a in range(M):
        x = np.asarray(aspects[:, a, :], dtype=np.float64)
        x_fit = x[am] if am is not None else x
        mu = x_fit.mean(axis=0, keepdims=True)
        xc_fit = x_fit - mu
        cov = (xc_fit.T @ xc_fit) / max(n_fit - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        lam = max(float(eps_ratio) * float(eigvals.mean()), 1e-7)
        inv_scale = np.power(eigvals + lam, -float(power))
        zca = (eigvecs * inv_scale[None, :]) @ eigvecs.T
        xw = ((x - mu) @ zca).astype(np.float32)
        nrm = np.linalg.norm(xw, axis=-1, keepdims=True)
        out[:, a, :] = xw / np.maximum(nrm, 1e-8)
    return out


def build_hstu_user_batches_ug1k(
    c_splits: list[Any],
    *,
    l_fast: int = 256,
    l_slow: int = 256,
) -> dict[str, np.ndarray]:
    """Build strictly causal `GradedEngagement` and `SlowMemoryInput` arrays for ug1k users."""
    U = len(c_splits)
    h_idx = np.zeros((U, l_fast), dtype=np.int64)
    h_mask = np.zeros((U, l_fast), dtype=bool)
    h_tier = np.full((U, l_fast), ENGAGEMENT_TIER_PAD, dtype=np.int64)
    h_dt = np.zeros((U, l_fast), dtype=np.float32)
    h_sess = np.zeros((U, l_fast), dtype=np.int64)
    h_plays = np.zeros((U, l_fast), dtype=np.float32)
    h_comp = np.ones((U, l_fast), dtype=np.float32)

    s_idx = np.zeros((U, l_slow), dtype=np.int64)
    s_plays = np.zeros((U, l_slow), dtype=np.float32)
    s_sticky = np.zeros((U, l_slow), dtype=np.float32)
    s_rec = np.zeros((U, l_slow), dtype=np.float32)
    s_mask = np.zeros((U, l_slow), dtype=bool)

    for u_i, sp in enumerate(c_splits):
        ev = sp.train_events  # chronologically sorted [(ts, track_idx), ...]
        if not ev:
            continue
        # Track cumulative causal play counts, last-listen position, true inter-event dt, and true session IDs
        # over full train history (w2_audit_er_13: never re-anchor dt/sess after fast-window truncation!)
        cum_counts: dict[int, int] = {}
        last_pos: dict[int, int] = {}
        ev_plays = np.empty(len(ev), dtype=np.float32)
        ev_dt = np.empty(len(ev), dtype=np.float32)
        ev_sess = np.empty(len(ev), dtype=np.int64)
        sess = 0
        prev_ts = int(ev[0][0])
        for j, (ts, tid) in enumerate(ev):
            t_int = int(tid)
            c = cum_counts.get(t_int, 0) + 1
            cum_counts[t_int] = c
            last_pos[t_int] = j
            ev_plays[j] = float(c)
            dt = max(0, int(ts) - prev_ts) if j > 0 else 0
            if j > 0 and dt >= 1800:
                sess += 1
            prev_ts = int(ts)
            ev_dt[j] = float(dt)
            ev_sess[j] = sess

        # Fast window: most recent l_fast events (preserving true boundary dt and cumulative session IDs)
        start = max(0, len(ev) - l_fast)
        ev_f = ev[start:]
        pl_f = ev_plays[start:]
        dt_f = ev_dt[start:]
        sess_f = ev_sess[start:]
        for j, (_ts, tid) in enumerate(ev_f):
            h_idx[u_i, j] = int(tid)
            h_mask[u_i, j] = True
            h_dt[u_i, j] = dt_f[j]
            h_sess[u_i, j] = sess_f[j]
            h_plays[u_i, j] = pl_f[j]
            h_tier[u_i, j] = ENGAGEMENT_TIER_STICKY if pl_f[j] >= 3.0 else ENGAGEMENT_TIER_EXPLORATORY

        # Slow memory: top-l_slow unique tracks by play count (with causal normalized recency in (0, 1])
        n_ev_tot = float(max(len(ev), 1))
        items_sorted = sorted(cum_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:l_slow]
        for j, (tid, cnt) in enumerate(items_sorted):
            s_idx[u_i, j] = int(tid)
            s_plays[u_i, j] = float(cnt)
            s_sticky[u_i, j] = 1.0 if cnt >= 3 else 0.0
            s_rec[u_i, j] = float(last_pos[tid] + 1) / n_ev_tot
            s_mask[u_i, j] = True

    return {
        "h_idx": h_idx,
        "h_mask": h_mask,
        "h_tier": h_tier,
        "h_dt": h_dt,
        "h_sess": h_sess,
        "h_plays": h_plays,
        "h_comp": h_comp,
        "s_idx": s_idx,
        "s_plays": s_plays,
        "s_sticky": s_sticky,
        "s_rec": s_rec,
        "s_mask": s_mask,
    }


def build_hstu_user_batches_bench_p6(
    eval_users: list[dict[str, Any]],
    *,
    l_fast: int = 256,
    l_slow: int = 256,
) -> dict[str, np.ndarray]:
    """Build deterministic `GradedEngagement` and `SlowMemoryInput` arrays for bench_p6 bag-of-tracks users."""
    U = len(eval_users)
    h_idx = np.zeros((U, l_fast), dtype=np.int64)
    h_mask = np.zeros((U, l_fast), dtype=bool)
    h_tier = np.full((U, l_fast), ENGAGEMENT_TIER_PAD, dtype=np.int64)
    h_dt = np.zeros((U, l_fast), dtype=np.float32)
    h_sess = np.zeros((U, l_fast), dtype=np.int64)
    h_plays = np.zeros((U, l_fast), dtype=np.float32)
    h_comp = np.ones((U, l_fast), dtype=np.float32)

    s_idx = np.zeros((U, l_slow), dtype=np.int64)
    s_plays = np.zeros((U, l_slow), dtype=np.float32)
    s_sticky = np.zeros((U, l_slow), dtype=np.float32)
    s_mask = np.zeros((U, l_slow), dtype=bool)

    for u_i, u in enumerate(eval_users):
        t_ids = np.asarray(u["c_train_items"][0], dtype=np.int64)
        t_cnts = np.asarray(u["c_train_counts"], dtype=np.float32)
        if t_ids.size == 0:
            continue
        # Order ascending by play count (highest-affinity sticky tracks most recent)
        order = np.lexsort((t_ids, t_cnts))
        t_ids_ord = t_ids[order]
        t_cnts_ord = t_cnts[order]

        # Fast window: most recent (highest affinity) l_fast tracks
        t_f = t_ids_ord[-l_fast:]
        c_f = t_cnts_ord[-l_fast:]
        nf = int(t_f.size)
        h_idx[u_i, :nf] = t_f
        h_mask[u_i, :nf] = True
        h_dt[u_i, 1:nf] = 240.0
        h_sess[u_i, :nf] = np.arange(nf, dtype=np.int64) // 8
        h_plays[u_i, :nf] = c_f
        h_tier[u_i, :nf] = np.where(c_f >= 3.0, ENGAGEMENT_TIER_STICKY, ENGAGEMENT_TIER_EXPLORATORY)

        # Slow memory: top-l_slow tracks by play count
        t_s = t_ids_ord[::-1][:l_slow]
        c_s = t_cnts_ord[::-1][:l_slow]
        ns = int(t_s.size)
        s_idx[u_i, :ns] = t_s
        s_plays[u_i, :ns] = c_s
        s_sticky[u_i, :ns] = (c_s >= 3.0).astype(np.float32)
        s_mask[u_i, :ns] = True

    return {
        "h_idx": h_idx,
        "h_mask": h_mask,
        "h_tier": h_tier,
        "h_dt": h_dt,
        "h_sess": h_sess,
        "h_plays": h_plays,
        "h_comp": h_comp,
        "s_idx": s_idx,
        "s_plays": s_plays,
        "s_sticky": s_sticky,
        "s_mask": s_mask,
    }


@torch.no_grad()
def score_hstu_catalog(
    hstu: AudioHSTUColBERT,
    cat_aspects: np.ndarray,
    cat_arc: np.ndarray,
    cat_dyn: np.ndarray,
    user_batches: dict[str, np.ndarray],
    *,
    device: torch.device,
    user_bs: int = 32,
    cand_chunk: int = 4096,
    pure_audio_only: bool = False,
    allow_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score all users against the full catalog with AudioHSTU-ColBERT (raw MaxSim + top5_csls + per-aspect).

    When `allow_mask` is provided (bool `(N,)`), CSLS reference neighbors are restricted strictly
    to `allow_mask` rows so held-out test targets never influence hubness corrections.
    Candidate scoring stays chunked over `cand_chunk` to keep accelerator memory bounded at 700k scale.
    """
    N = int(cat_aspects.shape[0])
    U = int(user_batches["h_idx"].shape[0])

    cat_asp_t = torch.from_numpy(np.asarray(cat_aspects, dtype=np.float32)).to(device)
    cat_arc_t = torch.from_numpy(np.asarray(cat_arc, dtype=np.float32)).to(device)
    cat_dyn_t = torch.from_numpy(np.asarray(cat_dyn, dtype=np.float32)).to(device)
    cat_feat = TrackV3Features(aspects=cat_asp_t, arc_tokens=cat_arc_t, dynamics_16=cat_dyn_t)

    # Precompute exact catalog top5_csls hubness on projected candidate aspects (chunked for 700k scale)
    c_asp_proj = hstu.project_item_aspects(cat_asp_t, pure_audio_only=pure_audio_only).float()
    M, Da = c_asp_proj.shape[1], c_asp_proj.shape[2]
    c_flat = F.normalize(c_asp_proj.reshape(N, M * Da), dim=-1)
    csls_k = int(hstu.cfg.csls_k)

    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool)
        if am.shape != (N,):
            raise ValueError(f"FAIL-CLOSED: allow_mask shape {am.shape} != ({N},)")
        ref_idx_np = np.flatnonzero(am)
        if int(ref_idx_np.size) <= csls_k:
            raise ValueError(
                f"FAIL-CLOSED: allow_mask has {int(ref_idx_np.size)} allowed rows <= csls_k={csls_k}"
            )
        ref_idx_t = torch.from_numpy(ref_idx_np).to(device=device, dtype=torch.long)
        c_ref = c_flat.index_select(0, ref_idx_t)
        ref_pos = np.full((N,), -1, dtype=np.int64)
        ref_pos[ref_idx_np] = np.arange(ref_idx_np.size, dtype=np.int64)
    else:
        c_ref = c_flat
        ref_pos = np.arange(N, dtype=np.int64)

    r_top5_cat = torch.zeros((N,), device=device, dtype=torch.float32)
    csls_bs = min(2048, max(256, int(cand_chunk)))
    for c0 in range(0, N, csls_bs):
        c1 = min(c0 + csls_bs, N)
        # Keep matmul chunked on reference columns too when N is very large (700k)
        n_ref = int(c_ref.shape[0])
        if n_ref <= 65536:
            sim_cc = c_flat[c0:c1] @ c_ref.T  # (B_c, N_ref)
            for off in range(c1 - c0):
                rp = int(ref_pos[c0 + off])
                if rp >= 0:
                    sim_cc[off, rp] = float("-inf")
            r_top5_cat[c0:c1] = torch.topk(sim_cc, k=csls_k, dim=-1, largest=True).values.mean(dim=-1)
        else:
            top_vals = torch.full((c1 - c0, csls_k), float("-inf"), device=device, dtype=torch.float32)
            for r0 in range(0, n_ref, 32768):
                r1 = min(r0 + 32768, n_ref)
                sim_part = c_flat[c0:c1] @ c_ref[r0:r1].T
                for off in range(c1 - c0):
                    rp = int(ref_pos[c0 + off])
                    if r0 <= rp < r1:
                        sim_part[off, rp - r0] = float("-inf")
                part_top = torch.topk(sim_part, k=min(csls_k, r1 - r0), dim=-1, largest=True).values
                top_vals = torch.topk(torch.cat([top_vals, part_top], dim=-1), k=csls_k, dim=-1, largest=True).values
            r_top5_cat[c0:c1] = top_vals.mean(dim=-1)

    scores_raw = np.empty((U, N), dtype=np.float32)
    scores_csls = np.empty((U, N), dtype=np.float32)
    g_u_all = np.empty((U, M), dtype=np.float32)
    q_pos_all = np.empty((U, int(hstu.cfg.n_pos_prototypes), M, Da), dtype=np.float16)

    # Install exact allow-only catalog background Gram G_all (zero target/sibling leakage) and restore after scoring
    saved_bg_gram = hstu.catalog_bg_gram.detach().clone()
    saved_bg_init = hstu.catalog_bg_gram_initialized.detach().clone()
    try:
        bg_mask_t = (
            torch.from_numpy(np.asarray(allow_mask, dtype=bool)).to(device=device, dtype=torch.bool)
            if allow_mask is not None
            else None
        )
        g_cat, _ = compute_catalog_bg_gram(c_asp_proj, valid_mask=bg_mask_t)
        hstu.set_catalog_bg_gram(g_cat)
        del g_cat, bg_mask_t

        s_rec_arr = user_batches.get("s_rec")
        for u0 in range(0, U, user_bs):
            u1 = min(u0 + user_bs, U)
            h_idx = torch.from_numpy(user_batches["h_idx"][u0:u1]).to(device=device, dtype=torch.long)
            h_mask = torch.from_numpy(user_batches["h_mask"][u0:u1]).to(device=device, dtype=torch.bool)
            eng = GradedEngagement(
                tier=torch.from_numpy(user_batches["h_tier"][u0:u1]).to(device=device, dtype=torch.long),
                delta_prev_sec=torch.from_numpy(user_batches["h_dt"][u0:u1]).to(device=device, dtype=torch.float32),
                session_id=torch.from_numpy(user_batches["h_sess"][u0:u1]).to(device=device, dtype=torch.long),
                play_count=torch.from_numpy(user_batches["h_plays"][u0:u1]).to(device=device, dtype=torch.float32),
                completion_ratio=torch.from_numpy(user_batches["h_comp"][u0:u1]).to(device=device, dtype=torch.float32),
                is_skip_proxy=None,
            )
            hist_audio = cat_feat.gather_leading(h_idx)

            s_idx = torch.from_numpy(user_batches["s_idx"][u0:u1]).to(device=device, dtype=torch.long)
            s_mask = torch.from_numpy(user_batches["s_mask"][u0:u1]).to(device=device, dtype=torch.bool)
            slow_mem = SlowMemoryInput(
                aspects=cat_feat.gather_leading(s_idx).aspects,
                play_count=torch.from_numpy(user_batches["s_plays"][u0:u1]).to(device=device, dtype=torch.float32),
                sticky_flag=torch.from_numpy(user_batches["s_sticky"][u0:u1]).to(device=device, dtype=torch.float32),
                valid_mask=s_mask,
                recency=(
                    torch.from_numpy(s_rec_arr[u0:u1]).to(device=device, dtype=torch.float32)
                    if s_rec_arr is not None
                    else None
                ),
            )

            user_state = hstu.encode_user_state(
                hist_audio,
                eng,
                h_mask,
                slow_memory=slow_mem,
                pure_audio_only=pure_audio_only,
            )
            g_u_all[u0:u1] = user_state["g_u"].float().cpu().numpy()
            q_pos_all[u0:u1] = user_state["q_pos"].float().cpu().numpy().astype(np.float16)

            for c0 in range(0, N, cand_chunk):
                c1 = min(c0 + cand_chunk, N)
                cand_sub = TrackV3Features(
                    aspects=cat_asp_t[c0:c1],
                    arc_tokens=cat_arc_t[c0:c1],
                    dynamics_16=cat_dyn_t[c0:c1],
                )
                out_raw = hstu.score_candidates(
                    user_state,
                    cand_sub,
                    cand_r_top5=r_top5_cat[c0:c1],
                    apply_csls=False,
                    pure_audio_only=pure_audio_only,
                )
                out_csls = hstu.score_candidates(
                    user_state,
                    cand_sub,
                    cand_r_top5=r_top5_cat[c0:c1],
                    apply_csls=True,
                    pure_audio_only=pure_audio_only,
                )
                scores_raw[u0:u1, c0:c1] = out_raw["logits"].float().cpu().numpy()
                scores_csls[u0:u1, c0:c1] = out_csls["logits"].float().cpu().numpy()
    finally:
        hstu.catalog_bg_gram.copy_(saved_bg_gram)
        hstu.catalog_bg_gram_initialized.copy_(saved_bg_init)

    assert_finite_array(scores_raw, "hstu.scores_raw")
    assert_finite_array(scores_csls, "hstu.scores_csls")

    c_asp_proj_np = c_asp_proj.cpu().numpy()
    del cat_asp_t, cat_arc_t, cat_dyn_t, cat_feat, c_asp_proj, c_flat, r_top5_cat
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "scores_raw": scores_raw,
        "scores_csls": scores_csls,
        "g_u": g_u_all,
        "q_pos": q_pos_all,
        "c_asp_proj": c_asp_proj_np,
    }


def compute_hstu_collapse_geometry(
    scores_raw: np.ndarray,
    q_pos: np.ndarray,
    g_u: np.ndarray,
    c_asp_proj: np.ndarray,
    *,
    n_probe_users: int = 128,
) -> dict[str, Any]:
    """Compute exact cross-user score correlation, query prototype collapse, and aspect-gate health."""
    u_n = min(int(n_probe_users), int(scores_raw.shape[0]))
    sc = np.asarray(scores_raw[:u_n], dtype=np.float64)
    sc_z = (sc - sc.mean(axis=1, keepdims=True)) / np.maximum(sc.std(axis=1, keepdims=True), 1e-8)
    corr_m = (sc_z @ sc_z.T) / float(max(1, sc.shape[1]))
    off_u = ~np.eye(u_n, dtype=bool)
    xuser_score_corr = float(corr_m[off_u].mean()) if u_n > 1 else 0.0

    qp = np.asarray(q_pos[:u_n], dtype=np.float32)  # (U, K, 8, Da)
    K_u = int(qp.shape[1])
    M = int(qp.shape[2])
    if K_u > 1:
        gp = np.einsum("ukad,ulad->uakl", qp, qp)
        off_k = ~np.eye(K_u, dtype=bool)
        within_cos = float(gp[:, :, off_k].mean())
    else:
        within_cos = 0.0

    qm = qp.mean(axis=1)  # (U, 8, Da)
    qm /= np.maximum(np.linalg.norm(qm, axis=-1, keepdims=True), 1e-8)
    xuser_q_per_asp = []
    for a in range(M):
        gm = qm[:, a, :] @ qm[:, a, :].T
        xuser_q_per_asp.append(round(float(gm[off_u].mean()) if u_n > 1 else 0.0, 4))

    gu = np.asarray(g_u, dtype=np.float64)
    g_eff = float(np.mean(1.0 / np.maximum(np.sum(gu * gu, axis=-1), 1e-8)))
    g_mean = gu.mean(axis=0)
    g_min = float(np.min(g_mean))

    n_s = min(2048, int(c_asp_proj.shape[0]))
    cp = np.asarray(c_asp_proj[:n_s], dtype=np.float32)
    off_s = ~np.eye(n_s, dtype=bool)
    asp_cos = []
    for a in range(M):
        gm = cp[:, a, :] @ cp[:, a, :].T
        asp_cos.append(round(float(gm[off_s].mean()), 4))

    return {
        "n_probe_users": u_n,
        "cross_user_score_corr": round(xuser_score_corr, 4),
        "within_user_proto_cos": round(within_cos, 4),
        "cross_user_qmean_cos_per_aspect": xuser_q_per_asp,
        "cross_user_qmean_cos_mean": round(float(np.mean(xuser_q_per_asp)), 4),
        "g_u_eff": round(g_eff, 3),
        "g_u_min": round(g_min, 4),
        "g_u_mean_per_aspect": [round(float(x), 4) for x in g_mean],
        "aspect_mean_pairwise_cos_per_aspect": asp_cos,
        "aspect_mean_pairwise_cos_max": round(float(max(asp_cos)), 4),
    }


def compute_aspect_diagnostics(
    c_asp_proj: np.ndarray,
    g_u: np.ndarray,
    q_pos: np.ndarray,
    *,
    suite: str,
    arts: np.ndarray,
    eval_users: list[dict[str, Any]] | None = None,
    corpus: dict[str, Any] | None = None,
    maxsim_temp: float = 0.089,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Compute per-aspect PR, pairwise cosine, cross-aspect correlation, g_u stats, and solo-aspect ndcg@20."""
    N, M, D = c_asp_proj.shape
    U = g_u.shape[0]
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(N, size=min(2048, N), replace=False)

    per_aspect: dict[str, Any] = {}
    mean_vecs = np.zeros((M, D), dtype=np.float64)
    for a in range(M):
        name = ASPECT_NAMES_8[a] if a < len(ASPECT_NAMES_8) else f"aspect_{a}"
        xa = np.asarray(c_asp_proj[:, a, :], dtype=np.float32)
        xa_n = xa / np.maximum(np.linalg.norm(xa, axis=-1, keepdims=True), 1e-8)
        pr = participation_ratio(xa_n)
        xsub = xa_n[sub_idx]
        sim = xsub @ xsub.T
        np.fill_diagonal(sim, np.nan)
        mean_cos = float(np.nanmean(sim))
        std_cos = float(np.nanstd(sim))
        var_sum = float(np.var(xa_n, axis=0).sum())
        mean_vecs[a] = xa_n.mean(axis=0)

        # Solo-aspect MaxSim retrieval score
        q_a = torch.from_numpy(q_pos[:, :, a, :].astype(np.float32)).to(device)  # (U, K, D)
        c_a = torch.from_numpy(xa_n).to(device)  # (N, D)
        sc_a = np.empty((U, N), dtype=np.float32)
        for u0 in range(0, U, 64):
            u1 = min(u0 + 64, U)
            sim_pm = torch.einsum("bkd,nd->bnk", q_a[u0:u1], c_a)  # (B, N, K)
            if maxsim_temp > 0.0:
                s_bn = float(maxsim_temp) * torch.logsumexp(sim_pm / float(maxsim_temp), dim=-1)
            else:
                s_bn = sim_pm.max(dim=-1).values
            sc_a[u0:u1] = s_bn.cpu().numpy()

        if suite == "bench_p6":
            assert eval_users is not None
            solo_m = eval_scores_bench_p6(sc_a, eval_users, arts, verify_leakage=False)
            solo_headliner = solo_m["cap2_ndcg@20"]
            solo_auc = solo_m["cold_roc_auc"]
        else:
            assert corpus is not None
            solo_m = eval_scores_ug1k(sc_a, corpus, arts, verify_leakage=False)
            solo_headliner = solo_m["cold_ndcg@20"]
            solo_auc = solo_m["cold_roc_auc"]

        per_aspect[name] = {
            "index": a,
            "g_u_mean": round(float(g_u[:, a].mean()), 5),
            "g_u_std": round(float(g_u[:, a].std()), 5),
            "g_u_min": round(float(g_u[:, a].min()), 5),
            "g_u_max": round(float(g_u[:, a].max()), 5),
            "pr": round(pr, 2),
            "mean_pairwise_cos": round(mean_cos, 4),
            "std_pairwise_cos": round(std_cos, 4),
            "total_var": round(var_sum, 4),
            "solo_ndcg@20": solo_headliner,
            "solo_roc_auc": solo_auc,
        }

    # Cross-aspect similarity across tracks (mean |cos(v_{i,a}, v_{i,b})|)
    x_sub_all = c_asp_proj[sub_idx].astype(np.float32)
    x_sub_all = x_sub_all / np.maximum(np.linalg.norm(x_sub_all, axis=-1, keepdims=True), 1e-8)
    cross_cos = np.einsum("nad,nbd->nab", x_sub_all, x_sub_all)  # (S, M, M)
    cross_abs_mean = np.abs(cross_cos).mean(axis=0)
    off_mask = ~np.eye(M, dtype=bool)
    g_entropy = -np.sum(g_u * np.log(np.clip(g_u, 1e-8, 1.0)), axis=-1)

    return {
        "per_aspect": per_aspect,
        "g_u_entropy_mean": round(float(g_entropy.mean()), 4),
        "g_u_entropy_max_log8": round(math.log(M), 4),
        "g_u_effective_aspects": round(float(np.exp(g_entropy.mean())), 3),
        "cross_aspect_offdiag_abs_cos_mean": round(float(cross_abs_mean[off_mask].mean()), 4),
        "cross_aspect_offdiag_abs_cos_max": round(float(cross_abs_mean[off_mask].max()), 4),
    }


def load_suite_context(suite: str, seed: int = 7) -> dict[str, Any]:
    data_root = _REPO_ROOT / "data"
    if suite == "bench_p6":
        bdir = data_root / "bench_p6"
        pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
        cat_meta, _, _ = load_catalog_meta_and_genres(bdir)
        pack_arts = validate_integer_ids(pack.track_artist_id, label="bench_p6 pack track_artist_id")
        arts = canonicalize_entity_artist_ids(
            pack_arts,
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
        held_r6_arr = np.asarray(pack.held_r6_indices, dtype=np.int64)
        mix_db = pack.dynamics[:, 8].astype(np.float32)
        eval_users, _, _ = sample_stratified_1k_users(
            bdir / "external_lb_100k.npz", held_r6_arr, seed=2026, track_artist_id_override=arts
        )
        c_items = [u["c_train_items"] for u in eval_users]
        # Track play counts strictly restricted to allow_mask (exclude held-out targets + artist siblings)
        p6_allow = build_eval_allow_mask(
            len(arts), suite="bench_p6", eval_users=eval_users, track_artist_ids=arts
        )
        with np.load(bdir / "external_lb_100k.npz", allow_pickle=False) as zext:
            t_idx = np.asarray(zext["t_idx"], dtype=np.int64)
            t_cnt = np.asarray(zext["t_cnt"], dtype=np.float64)
            play_counts_raw = np.bincount(t_idx, weights=t_cnt, minlength=len(arts)).astype(np.float32)
        play_counts = np.where(p6_allow, play_counts_raw, 0.0).astype(np.float32)
        allowed_pos = play_counts_raw[p6_allow]
        allowed_pos = allowed_pos[allowed_pos > 0]
        med_plays = float(np.median(allowed_pos)) if allowed_pos.size > 0 else 1.0
        long_tail_mask = play_counts_raw <= med_plays
        return {
            "suite": "bench_p6",
            "arts": arts,
            "mix_db": mix_db,
            "eval_users": eval_users,
            "corpus": None,
            "c_items": c_items,
            "play_counts": play_counts,
            "allow_mask": p6_allow,
            "long_tail_mask": long_tail_mask,
            "ref_622b_npz": DEFAULT_622B_P6_NPZ,
        }

    ug_dir = data_root / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = validate_integer_ids(corpus["track_artist_id"], label="ug1k corpus track_artist_id")
    dyn_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db = dyn_raw[:, 0] if dyn_raw.shape[-1] == 8 else dyn_raw[:, 8]
    ug_allow = build_eval_allow_mask(
        len(arts), suite="ug1k", corpus=corpus, track_artist_ids=arts
    )
    play_counts = np.where(ug_allow, np.asarray(corpus["ext_track_plays"], dtype=np.float32), 0.0).astype(np.float32)
    return {
        "suite": "ug1k",
        "arts": arts,
        "mix_db": mix_db,
        "eval_users": None,
        "corpus": corpus,
        "c_items": corpus["c_train_items"],
        "play_counts": play_counts,
        "allow_mask": ug_allow,
        "long_tail_mask": np.asarray(corpus["is_ultra_ug"], dtype=bool),
        "ref_622b_npz": DEFAULT_622B_UG1K_NPZ,
    }


def run_full_eval(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    ckpt_dir = Path(args.ckpt_dir)
    cache_dir = ckpt_dir / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False

    v3_init_ckpt = ckpt_dir / "v3_init_from_622b.pt"
    p1_ckpt = ckpt_dir / "phase1_hstu_best.pt"
    p2_name = str(getattr(args, "p2_ckpt_name", "") or "phase2_joint_best.pt")
    p2_ckpt = ckpt_dir / p2_name
    for p in (v3_init_ckpt, p1_ckpt, p2_ckpt):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required checkpoint: {p}")

    # Step 1: Extract or load cached V3 embeddings for both suites
    suites = ("bench_p6", "ug1k")
    p2_cache_tag = "phase2_joint" if p2_name == "phase2_joint_best.pt" else Path(p2_name).stem
    cache_paths: dict[str, dict[str, Path]] = {
        s: {
            "v3_init": cache_dir / f"v3_init_{s}.npz",
            "phase2_joint": cache_dir / f"{p2_cache_tag}_{s}.npz",
        }
        for s in suites
    }
    ckpt_fps = {
        "v3_init": _ckpt_fingerprint(v3_init_ckpt),
        "phase2_joint": _ckpt_fingerprint(p2_ckpt),
    }
    need_any = any(
        not _cache_fresh(p, ckpt_fps, name) for s in suites for name, p in cache_paths[s].items()
    )
    if need_any:
        encoders = {
            "v3_init": load_v3_encoder(v3_init_ckpt, device),
            "phase2_joint": load_v3_encoder(p2_ckpt, device),
        }
        for s in suites:
            extract_dual_v3_caches(
                s,
                encoders,
                cache_paths[s],
                device=device,
                batch_tracks=args.batch_tracks,
                num_workers=args.num_workers,
                ckpt_fingerprints=ckpt_fps,
            )
        del encoders
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Load HSTU models
    hstu_p1, ck_p1 = load_hstu_model(p1_ckpt, device)
    hstu_p2, ck_p2 = load_hstu_model(p2_ckpt, device)

    results: dict[str, Any] = {
        "provenance": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": str(device),
            "torch_version": torch.__version__,
            "hip_version": getattr(torch.version, "hip", None),
            "final_test_touched": False,
            "audio_inductive_zero_leakage": True,
            "checkpoints": {
                "v3_init": str(v3_init_ckpt),
                "phase1_hstu": str(p1_ckpt),
                "phase2_joint": str(p2_ckpt),
            },
            "phase1_step": int(ck_p1.get("step", -1)),
            "phase2_step": int(ck_p2.get("step", -1)),
            "phase1_csls_alpha": float(hstu_p1.csls_alpha.item()),
            "phase2_csls_alpha": float(hstu_p2.csls_alpha.item()),
            "phase1_maxsim_temp": float(hstu_p1.maxsim_temp_buf.item()),
            "phase2_maxsim_temp": float(hstu_p2.maxsim_temp_buf.item()),
            "phase1_logit_scale": float(hstu_p1.logit_scale.item()),
            "phase2_logit_scale": float(hstu_p2.logit_scale.item()),
        },
        "suites": {},
    }

    for suite in suites:
        t_s = time.perf_counter()
        print(f"\n================ {suite.upper()} ================", flush=True)
        ctx = load_suite_context(suite, seed=args.seed)
        arts = ctx["arts"]
        eval_users = ctx["eval_users"]
        corpus = ctx["corpus"]
        c_items = ctx["c_items"]
        mix_db = ctx["mix_db"]
        play_counts = ctx["play_counts"]
        lt_mask = ctx["long_tail_mask"]

        suite_res: dict[str, Any] = {
            "pure_audio": {},
            "hstu_colbert": {},
            "diagnostics": {},
        }

        # --- A. Pure-Audio Encoder Eval: #622b ref (if present), v3_init_from_622b, phase2_joint ---
        pa_targets: list[tuple[str, Path]] = [
            ("v3_init_from_622b", cache_paths[suite]["v3_init"]),
            ("phase2_joint_best", cache_paths[suite]["phase2_joint"]),
        ]
        if ctx["ref_622b_npz"].is_file():
            pa_targets.insert(0, ("ref_622b_cached", ctx["ref_622b_npz"]))

        for label, npz_p in pa_targets:
            print(f"[{suite}] pure-audio eval: {label} ...", flush=True)
            suite_res["pure_audio"][label] = eval_pure_audio_encoder_npz(
                npz_p,
                suite,
                c_items=c_items,
                arts=arts,
                mix_db=mix_db,
                eval_users=eval_users,
                corpus=corpus,
                long_tail_mask=lt_mask,
                seed=args.seed,
            )

        # Sanity check: v3_init_from_622b pure-audio 5-head P0-1 matches ref_622b_cached closely
        if "ref_622b_cached" in suite_res["pure_audio"]:
            key_m = "cap2_ndcg@20" if suite == "bench_p6" else "cold_ndcg@20"
            ref_v = suite_res["pure_audio"]["ref_622b_cached"]["5head_p01"][key_m]
            v3i_v = suite_res["pure_audio"]["v3_init_from_622b"]["5head_p01"][key_m]
            diff = abs(ref_v - v3i_v)
            suite_res["sanity_v3_init_vs_622b"] = {
                "metric": key_m,
                "ref_622b": ref_v,
                "v3_init": v3i_v,
                "abs_diff": round(diff, 5),
                "passed": bool(diff <= 0.005),
            }
            print(f"[{suite}] sanity v3_init vs 622b ({key_m}): {v3i_v:.5f} vs {ref_v:.5f} (diff={diff:.5f})", flush=True)

        # --- B. End-to-End AudioHSTU-ColBERT Eval ---
        user_batches = (
            build_hstu_user_batches_bench_p6(eval_users, l_fast=int(getattr(args, "l_fast", 256)), l_slow=int(getattr(args, "l_slow", 256)))
            if suite == "bench_p6"
            else build_hstu_user_batches_ug1k(corpus["c_splits"], l_fast=int(getattr(args, "l_fast", 256)), l_slow=int(getattr(args, "l_slow", 256)))
        )

        def _eval_sc_hstu(sc: np.ndarray) -> dict[str, Any]:
            if suite == "bench_p6":
                return eval_scores_bench_p6(sc, eval_users, arts, long_tail_mask=lt_mask)
            return eval_scores_ug1k(sc, corpus, arts)

        for model_name, hstu_m, ck_m, emb_p, is_p2_enc in (
            ("phase1_hstu_best", hstu_p1, ck_p1, cache_paths[suite]["v3_init"], False),
            ("phase2_joint_best", hstu_p2, ck_p2, cache_paths[suite]["phase2_joint"], True),
        ):
            print(f"[{suite}] AudioHSTU-ColBERT eval: {model_name} ...", flush=True)
            with np.load(emb_p, allow_pickle=False) as z:
                asp_raw = np.asarray(z["aspects"], dtype=np.float32)
                arc = np.asarray(z["arc_tokens"], dtype=np.float32)
                dyn = np.asarray(z["dynamics_16"], dtype=np.float32)
                pre_l2_norms = np.asarray(z["pre_l2_aspect_norms"], dtype=np.float32)
                npz_zca_flag = (
                    bool(np.asarray(z["aspect_zca_enabled"]).item()) if "aspect_zca_enabled" in z.files else False
                )

            # Audit-8 P0-2: apply exact saved Phase-1 aspect_zca_state (eliminating raw-vs-ZCA mismatch)
            # and NEVER double-ZCA Phase-2 when ZCA is already baked into EncoderV3.agg_net!
            suite_allow_mask = build_eval_allow_mask(
                int(asp_raw.shape[0]), suite=suite, eval_users=eval_users, corpus=corpus, track_artist_ids=arts
            )
            asp, zca_mode, zca_already_applied = prepare_eval_aspects_for_hstu(
                asp_raw,
                ck_m,
                is_phase2_encoder_npz=is_p2_enc,
                npz_aspect_zca_enabled=npz_zca_flag,
                fallback_apply_p01_zca=False,
                allow_mask=suite_allow_mask,
            )

            # 1. Standard 8-aspect AudioHSTU-ColBERT (raw MaxSim + post-hoc top5_csls + LOO unseen-artist coherence)
            sc_out = score_hstu_catalog(
                hstu_m,
                asp,
                arc,
                dyn,
                user_batches,
                device=device,
                user_bs=32,
                cand_chunk=4096,
                pure_audio_only=False,
                allow_mask=suite_allow_mask,
            )
            sc_raw_m = sc_out["scores_raw"]
            uniq_a, inv_a, cnt_a = np.unique(arts, return_inverse=True, return_counts=True)
            a_sum = np.zeros((sc_raw_m.shape[0], len(uniq_a)), dtype=np.float32)
            np.add.at(a_sum.T, inv_a, sc_raw_m.T)
            denom_a = np.maximum(cnt_a[inv_a] - 1, 1).astype(np.float32)[None, :]
            s_ar = np.where((cnt_a[inv_a] > 1)[None, :], (a_sum[:, inv_a] - sc_raw_m) / denom_a, sc_raw_m)
            sc_ac = combine_track_and_artist_coherence(sc_raw_m, s_ar, arts, beta=0.35, tau=2.0, variance_preserve=True)

            m_res: dict[str, Any] = {
                "aspect_zca_mode": zca_mode,
                "raw_maxsim": _eval_sc_hstu(sc_out["scores_raw"]),
                "top5_csls": _eval_sc_hstu(sc_out["scores_csls"]),
                "artist_coherence_035": _eval_sc_hstu(sc_ac),
            }
            del sc_ac, s_ar, a_sum

            # 2. Pure-audio 0%-CF mode (`pure_audio_only=True`, zeros aspect 7 v_taste_direct)
            sc_pa = score_hstu_catalog(
                hstu_m,
                asp,
                arc,
                dyn,
                user_batches,
                device=device,
                user_bs=32,
                cand_chunk=4096,
                pure_audio_only=True,
                allow_mask=suite_allow_mask,
            )
            m_res["pure_audio_0cf_raw_maxsim"] = _eval_sc_hstu(sc_pa["scores_raw"])
            m_res["pure_audio_0cf_top5_csls"] = _eval_sc_hstu(sc_pa["scores_csls"])
            del sc_pa

            # 3. Frame-preserving ZCA P0-1 whitening ONLY when not already applied/baked (zero double-ZCA!)
            if zca_already_applied:
                m_res["zca_p01_skipped_already_applied"] = True
                m_res["zca_p01_raw_maxsim"] = m_res["raw_maxsim"]
                m_res["zca_p01_top5_csls"] = m_res["top5_csls"]
                # Diagnostic for Phase-1 train-ZCA domain shift: compare train-fitted ZCA vs zero-leakage allow-only suite-refit ZCA on raw asp_raw (never double-ZCA)
                if zca_mode == "ckpt_aspect_zca_state" and not is_p2_enc:
                    asp_refit = zca_whiten_aspects_preserve_frame(
                        asp_raw, eps_ratio=0.02, power=0.5, allow_mask=suite_allow_mask
                    )
                    sc_refit = score_hstu_catalog(
                        hstu_m,
                        asp_refit,
                        arc,
                        dyn,
                        user_batches,
                        device=device,
                        user_bs=32,
                        cand_chunk=4096,
                        pure_audio_only=False,
                        allow_mask=suite_allow_mask,
                    )
                    sr_m = sc_refit["scores_raw"]
                    a_sum_r = np.zeros((sr_m.shape[0], len(uniq_a)), dtype=np.float32)
                    np.add.at(a_sum_r.T, inv_a, sr_m.T)
                    s_ar_r = np.where((cnt_a[inv_a] > 1)[None, :], (a_sum_r[:, inv_a] - sr_m) / denom_a, sr_m)
                    sc_ac_r = combine_track_and_artist_coherence(sr_m, s_ar_r, arts, beta=0.35, tau=2.0, variance_preserve=True)
                    m_res["eval_refit_p01_zca_diagnostic"] = {
                        "raw_maxsim": _eval_sc_hstu(sc_refit["scores_raw"]),
                        "top5_csls": _eval_sc_hstu(sc_refit["scores_csls"]),
                        "artist_coherence_035": _eval_sc_hstu(sc_ac_r),
                        "collapse_geometry": compute_hstu_collapse_geometry(
                            sc_refit["scores_raw"], sc_refit["q_pos"], sc_refit["g_u"], sc_refit["c_asp_proj"]
                        ),
                    }
                    del sc_refit, asp_refit, sc_ac_r, s_ar_r, a_sum_r
            else:
                asp_zca = zca_whiten_aspects_preserve_frame(
                    asp, eps_ratio=0.02, power=0.5, allow_mask=suite_allow_mask
                )
                sc_zca = score_hstu_catalog(
                    hstu_m,
                    asp_zca,
                    arc,
                    dyn,
                    user_batches,
                    device=device,
                    user_bs=32,
                    cand_chunk=4096,
                    pure_audio_only=False,
                    allow_mask=suite_allow_mask,
                )
                m_res["zca_p01_skipped_already_applied"] = False
                m_res["zca_p01_raw_maxsim"] = _eval_sc_hstu(sc_zca["scores_raw"])
                m_res["zca_p01_top5_csls"] = _eval_sc_hstu(sc_zca["scores_csls"])
                del sc_zca, asp_zca

            suite_res["hstu_colbert"][model_name] = m_res

            # --- C. Diagnostics: per-aspect utilization/variance + norm-vs-playcount ---
            print(f"[{suite}] diagnostics: {model_name} ...", flush=True)
            asp_diag = compute_aspect_diagnostics(
                sc_out["c_asp_proj"],
                sc_out["g_u"],
                sc_out["q_pos"],
                suite=suite,
                arts=arts,
                eval_users=eval_users,
                corpus=corpus,
                maxsim_temp=float(hstu_m.maxsim_temp_buf.item()),
                device=device,
            )

            # Norm vs playcount (arXiv:2611.03456) on:
            # (a) final L2-normalized aspects, (b) pre-L2Norm projected aspects (before final L2 norm)
            pc_t = torch.from_numpy(play_counts)
            norm_final = compute_emb_norm_vs_playcount_corr(
                torch.from_numpy(sc_out["c_asp_proj"]), pc_t
            )
            # For pre-L2Norm, construct dummy vectors whose norms equal pre_l2_norms (N, 8, 1)
            # and for phase1 also apply W_item_a before L2Norm to detect W_item_a norm growth!
            if model_name == "phase1_hstu_best":
                w_item = hstu_m.item_aspect_proj.detach().cpu().float()  # (8, D, D)
                raw_proj = torch.einsum("mad,nmd->nma", w_item, torch.from_numpy(asp))
                norm_pre_l2 = compute_emb_norm_vs_playcount_corr(raw_proj, pc_t)
            else:
                # EncoderV3 pre-L2Norm norms already captured in pre_l2_norms (N, 8)
                norm_pre_l2 = compute_emb_norm_vs_playcount_corr(
                    torch.from_numpy(pre_l2_norms).unsqueeze(-1), pc_t
                )

            collapse_geom = compute_hstu_collapse_geometry(
                sc_out["scores_raw"], sc_out["q_pos"], sc_out["g_u"], sc_out["c_asp_proj"]
            )
            suite_res["diagnostics"][model_name] = {
                "collapse_geometry": collapse_geom,
                "aspect_utilization": asp_diag,
                "emb_norm_vs_playcount_final_l2": norm_final,
                "emb_norm_vs_playcount_pre_l2": norm_pre_l2,
            }
            del sc_out
            gc.collect()

        suite_res["elapsed_s"] = round(time.perf_counter() - t_s, 2)
        results["suites"][suite] = suite_res
        print(f"[{suite}] DONE in {suite_res['elapsed_s']}s | rss={rss_gib():.2f} GiB", flush=True)

    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    results["rss_peak_gib"] = round(rss_gib(), 3)

    out_json = Path(args.out_json) if getattr(args, "out_json", "") else (ckpt_dir / "eval_731_metrics.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_name(f".tmp_{os.getpid()}_{out_json.name}")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    os.replace(tmp, out_json)
    print(f"\nWrote {out_json} (total={results['total_elapsed_s']}s, peak_rss={results['rss_peak_gib']:.2f} GiB)", flush=True)
    return results


def run_single_hstu_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Fast full 1,000-user zero-leakage eval of one Phase-1 AudioHSTU checkpoint on cached v3_init npz files."""
    t_start = time.perf_counter()
    hstu_ckpt = Path(args.single_hstu_ckpt)
    cache_dir = Path(args.v3_cache_dir)
    device = torch.device(args.device)
    if device.type == "cuda" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False

    hstu_m, ck_single = load_hstu_model(hstu_ckpt, device)
    out: dict[str, Any] = {
        "hstu_ckpt": str(hstu_ckpt),
        "v3_cache_dir": str(cache_dir),
        "final_test_touched": False,
        "suites": {},
    }
    for suite in ("bench_p6", "ug1k"):
        ctx = load_suite_context(suite, seed=int(args.seed))
        arts = ctx["arts"]
        eval_users = ctx["eval_users"]
        corpus = ctx["corpus"]
        play_counts = ctx["play_counts"]
        long_tail_mask = ctx["long_tail_mask"]

        npz_p = cache_dir / f"v3_init_{suite}.npz"
        with np.load(npz_p, allow_pickle=False) as z:
            asp_raw = np.asarray(z["aspects"], dtype=np.float32)
            arc = np.asarray(z["arc_tokens"], dtype=np.float32)
            dyn = np.asarray(z["dynamics_16"], dtype=np.float32)
            npz_zca_flag = (
                bool(np.asarray(z["aspect_zca_enabled"]).item()) if "aspect_zca_enabled" in z.files else False
            )
        suite_allow_mask = build_eval_allow_mask(
            int(asp_raw.shape[0]), suite=suite, eval_users=eval_users, corpus=corpus, track_artist_ids=arts
        )
        asp, zca_mode, _ = prepare_eval_aspects_for_hstu(
            asp_raw,
            ck_single,
            is_phase2_encoder_npz=False,
            npz_aspect_zca_enabled=npz_zca_flag,
            fallback_apply_p01_zca=bool(getattr(args, "apply_p01_zca", False)),
            allow_mask=suite_allow_mask,
        )

        ub = (
            build_hstu_user_batches_bench_p6(eval_users, l_fast=int(getattr(args, "l_fast", 256)), l_slow=int(getattr(args, "l_slow", 256)))
            if suite == "bench_p6"
            else build_hstu_user_batches_ug1k(corpus["c_splits"], l_fast=int(getattr(args, "l_fast", 256)), l_slow=int(getattr(args, "l_slow", 256)))
        )
        sc_out = score_hstu_catalog(
            hstu_m, asp, arc, dyn, ub, device=device, pure_audio_only=False, allow_mask=suite_allow_mask
        )
        if suite == "bench_p6":
            m_raw = eval_scores_bench_p6(sc_out["scores_raw"], eval_users, arts, long_tail_mask=long_tail_mask)
            m_csls = eval_scores_bench_p6(sc_out["scores_csls"], eval_users, arts, long_tail_mask=long_tail_mask)
        else:
            m_raw = eval_scores_ug1k(sc_out["scores_raw"], corpus, arts)
            m_csls = eval_scores_ug1k(sc_out["scores_csls"], corpus, arts)

        # Also compute apples-to-apples LOO unseen-artist coherence (beta=0.35, tau=2.0, variance_preserve=True)
        # matching the exact #622b PA & v3_init ridge protocol in _score_pure_audio_unified_v3 (100% unseen artists!).
        sc_raw_m = sc_out["scores_raw"]
        s_ar = loo_artist_centroid_scores(sc_raw_m, arts)
        sc_ac = combine_track_and_artist_coherence(sc_raw_m, s_ar, arts, beta=0.35, tau=2.0, variance_preserve=True)
        m_ac = (
            eval_scores_bench_p6(sc_ac, eval_users, arts, long_tail_mask=long_tail_mask)
            if suite == "bench_p6"
            else eval_scores_ug1k(sc_ac, corpus, arts)
        )

        # #1026 matched protocol: CSLS-ON scores + zscore_excl_seen + artist_coherence(beta=0.35),
        # the exact #622b 0.14411 / 0.05606 protocol, so #835 and generational checkpoints compare
        # apples-to-apples against the 5-head baseline.
        user_seen = [
            ub["h_idx"][ui][ub["h_mask"][ui]].astype(np.int64)
            for ui in range(int(ub["h_idx"].shape[0]))
        ]
        sc_matched = matched_protocol_hstu_scores(sc_out["scores_csls"], user_seen, arts, beta=0.35, tau=2.0)
        m_matched = (
            eval_scores_bench_p6(sc_matched, eval_users, arts, long_tail_mask=long_tail_mask)
            if suite == "bench_p6"
            else eval_scores_ug1k(sc_matched, corpus, arts)
        )

        cgeom = compute_hstu_collapse_geometry(
            sc_out["scores_raw"], sc_out["q_pos"], sc_out["g_u"], sc_out["c_asp_proj"]
        )
        w_item = hstu_m.item_aspect_proj.detach().cpu().float()
        raw_proj = torch.einsum("mad,nmd->nma", w_item, torch.from_numpy(asp))
        norm_pre = compute_emb_norm_vs_playcount_corr(raw_proj, torch.from_numpy(play_counts))
        out["suites"][suite] = {
            "raw_maxsim": m_raw,
            "top5_csls": m_csls,
            "artist_coherence_035": m_ac,
            "matched_protocol_csls_ac035": m_matched,
            "collapse_geometry": cgeom,
            "emb_norm_vs_playcount_pre_l2": norm_pre,
        }
        print(
            f"[{suite}] raw={m_raw} | csls_ndcg={m_csls.get('cold_ndcg@20', m_csls.get('cap2_ndcg@20'))} "
            f"| art_coh_ndcg={m_ac.get('cold_ndcg@20', m_ac.get('cap2_ndcg@20'))} "
            f"| matched_ndcg={m_matched.get('cold_ndcg@20', m_matched.get('cap2_ndcg@20'))} "
            f"| xcorr={cgeom['cross_user_score_corr']} g_eff={cgeom['g_u_eff']} "
            f"within_cos={cgeom['within_user_proto_cos']} pre_l2_pc_corr={norm_pre['corr_log_playcount']:.4f}",
            flush=True,
        )
        del sc_out
        gc.collect()

    out["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out["rss_peak_gib"] = round(rss_gib(), 3)
    if args.out_json:
        op = Path(args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Wrote {op}", flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Offline zero-leakage eval for #731 V6E1 checkpoints.")
    p.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--p2-ckpt-name", default="phase2_joint_best.pt", help="Filename of Phase-2 checkpoint inside --ckpt-dir")
    p.add_argument("--single-hstu-ckpt", default="", help="Optional single Phase-1 HSTU checkpoint to eval against cached v3_init npz")
    p.add_argument("--v3-cache-dir", default=str(DEFAULT_CKPT_DIR / "eval_cache"))
    p.add_argument("--apply-p01-zca", action="store_true", help="Apply unsupervised audio-only P0-1 ZCA to cached aspects")
    p.add_argument("--out-json", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-tracks", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=3)
    p.add_argument("--l-fast", type=int, default=256, help="Fast history length for HSTU eval batches")
    p.add_argument("--l-slow", type=int, default=256, help="Slow memory length (#1026 P0-2: pass 4096 for full-history generational eval)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    if args.single_hstu_ckpt:
        run_single_hstu_eval(args)
    else:
        run_full_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
